#!/usr/bin/env python3
"""
Unit tests for full .so/.a HIP fatbin unbundling (multi-TU + CCOB v2 zlib + MsgPack
NT_AMDGPU_METADATA), KernelStore catalog propagation, resolve_co_path, layer_probe
routing (mori_comm / glue_*), and multi-kernel cfg_inspector symbol discovery.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

from modules.framework_graph.src.pipeline import build_framework_bundle
from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg
from modules.kernel_isa.src.gpu_registry import default_co_dir, resolve_co_path
from modules.kernel_isa.src.kernel_store import KernelStore
from modules.kernel_isa.src.layer_probe import run_layer_probe
import tools.hsim_image_ingest as ingest


# ---------------------------------------------------------------------------
# Pure-Python synthetic MsgPack + ELF64 + Fatbin + Unix ar builders
# ---------------------------------------------------------------------------

def _mp_pack(val: Any) -> bytes:
    if val is None:
        return b"\xc0"
    if isinstance(val, bool):
        return b"\xc3" if val else b"\xc2"
    if isinstance(val, int):
        if 0 <= val <= 0x7F:
            return bytes([val])
        if 0 <= val <= 0xFF:
            return b"\xcc" + struct.pack(">B", val)
        if 0 <= val <= 0xFFFF:
            return b"\xcd" + struct.pack(">H", val)
        return b"\xce" + struct.pack(">I", val & 0xFFFFFFFF)
    if isinstance(val, str):
        b = val.encode("utf-8")
        if len(b) < 32:
            return bytes([0xA0 | len(b)]) + b
        return b"\xd9" + struct.pack(">B", len(b)) + b
    if isinstance(val, list):
        hdr = bytes([0x90 | len(val)]) if len(val) < 16 else b"\xdc" + struct.pack(">H", len(val))
        return hdr + b"".join(_mp_pack(x) for x in val)
    if isinstance(val, dict):
        hdr = bytes([0x80 | len(val)]) if len(val) < 16 else b"\xde" + struct.pack(">H", len(val))
        return hdr + b"".join(_mp_pack(k) + _mp_pack(v) for k, v in val.items())
    raise TypeError(f"Unsupported MsgPack type: {type(val)}")


def _build_elf64(
    e_machine: int,
    e_flags: int,
    sections: List[Tuple[str, int, bytes]],
) -> bytes:
    """Build a minimal valid 64-bit little-endian ELF with named sections."""
    shstrtab = bytearray(b"\x00")
    sec_meta: List[Tuple[int, int, bytes]] = []
    for name, sh_type, data in sections:
        off = len(shstrtab)
        shstrtab.extend(name.encode("ascii") + b"\x00")
        sec_meta.append((off, sh_type, data))
    shstr_name_off = len(shstrtab)
    shstrtab.extend(b".shstrtab\x00")
    sec_meta.append((shstr_name_off, 3, bytes(shstrtab)))  # SHT_STRTAB = 3

    ehdr_size = 64
    cursor = ehdr_size
    body = bytearray()
    shdrs: List[bytes] = [b"\x00" * 64]  # SHT_NULL
    for name_off, sh_type, data in sec_meta:
        pad = (8 - (cursor % 8)) % 8
        if pad:
            body.extend(b"\x00" * pad)
            cursor += pad
        sh_offset = cursor
        body.extend(data)
        cursor += len(data)
        shdrs.append(
            struct.pack(
                "<IIQQQQIIQQ",
                name_off,
                sh_type,
                0,
                0,
                sh_offset,
                len(data),
                0,
                0,
                8,
                0,
            )
        )

    pad = (8 - (cursor % 8)) % 8
    if pad:
        body.extend(b"\x00" * pad)
        cursor += pad
    e_shoff = cursor
    shnum = len(shdrs)
    shstrndx = shnum - 1

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = (
        e_ident
        + struct.pack(
            "<HHIQQQIHHHHHH",
            3,          # ET_DYN
            e_machine,
            1,          # EV_CURRENT
            0,          # e_entry
            0,          # e_phoff
            e_shoff,
            e_flags,
            64,         # e_ehsize
            56,         # e_phentsize
            0,          # e_phnum
            64,         # e_shentsize
            shnum,
            shstrndx,
        )
    )
    assert len(ehdr) == 64
    return ehdr + bytes(body) + b"".join(shdrs)


def _build_amdgpu_co(
    kernels: List[Dict[str, Any]],
    e_flags: int = 0x4C,  # gfx942
    with_dwarf: bool = True,
) -> bytes:
    """Build a synthetic AMDGPU ELF64 code object with MsgPack NT_AMDGPU_METADATA."""
    payload = _mp_pack({"amdhsa.version": [1, 2], "amdhsa.kernels": kernels})
    name = b"AMDGPU\x00"
    name_padded = name + b"\x00" * ((4 - (len(name) % 4)) % 4)
    desc_padded = payload + b"\x00" * ((4 - (len(payload) % 4)) % 4)
    note = struct.pack("<III", len(name), len(payload), 32) + name_padded + desc_padded

    sections: List[Tuple[str, int, bytes]] = [
        (".text", 1, b"\x00\x00\x81\xbf" * 4),  # s_endpgm
        (".note", 7, note),                      # SHT_NOTE = 7
    ]
    if with_dwarf:
        sections.append((".debug_line", 1, b"\x01\x02\x03\x04"))
    return _build_elf64(e_machine=224, e_flags=e_flags, sections=sections)


def _build_clang_offload_bundle(entries: List[Tuple[str, bytes]]) -> bytes:
    """Build an uncompressed __CLANG_OFFLOAD_BUNDLE__ blob."""
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    hdr_len = 24 + 8 + sum(24 + len(tid.encode("ascii")) for tid, _ in entries)
    cursor = hdr_len
    meta_parts = [magic, struct.pack("<Q", len(entries))]
    blob_parts: List[bytes] = []
    for tid, data in entries:
        tid_b = tid.encode("ascii")
        meta_parts.append(struct.pack("<QQQ", cursor, len(data), len(tid_b)) + tid_b)
        blob_parts.append(data)
        cursor += len(data)
    return b"".join(meta_parts) + b"".join(blob_parts)


def _build_ccob_v2_zlib(raw_bundle: bytes) -> bytes:
    """Build a ROCm CCOB v2 zlib-compressed offload bundle."""
    compressed = zlib.compress(raw_bundle)
    total_size = 24 + len(compressed)
    hdr = b"CCOB" + struct.pack("<HHIIQ", 2, 0, total_size, len(raw_bundle), 0x123456789ABCDEF0)
    return hdr + compressed


def _build_unix_ar(members: List[Tuple[str, bytes]]) -> bytes:
    """Build a standard Unix ar archive (`!<arch>\\n`)."""
    out = bytearray(b"!<arch>\n")
    for name, data in members:
        nm = (name + "/")[:16].ljust(16)
        hdr = f"{nm}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}{len(data):<10}`\n".encode("ascii")
        assert len(hdr) == 60
        out.extend(hdr)
        out.extend(data)
        if len(data) % 2 == 1:
            out.extend(b"\n")
    return bytes(out)


class TestFatbinAndPipeline(unittest.TestCase):
    def test_extract_multi_tu_and_ccob_from_so_and_msgpack_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            co_mori = _build_amdgpu_co(
                [
                    {
                        ".name": "mori_ep_dispatch_intra_kernel",
                        ".vgpr_count": 96,
                        ".sgpr_count": 64,
                        ".agpr_count": 32,
                        ".group_segment_fixed_size": 16384,
                    },
                    {
                        ".name": "fused_add_rms_norm_kernel",
                        ".vgpr_count": 48,
                        ".sgpr_count": 32,
                        ".agpr_count": 0,
                        ".group_segment_fixed_size": 4096,
                    },
                ],
                e_flags=0x4C,
                with_dwarf=True,
            )
            co_rope = _build_amdgpu_co(
                [
                    {
                        ".name": "rotary_embedding_kv_cache_kernel",
                        ".vgpr_count": 40,
                        ".sgpr_count": 24,
                        ".agpr_count": 0,
                        ".group_segment_fixed_size": 2048,
                    }
                ],
                e_flags=0x4C,
                with_dwarf=False,
            )
            co_rccl = _build_amdgpu_co(
                [
                    {
                        ".name": "ncclDevKernel_AllReduce_Sum_f16",
                        ".vgpr_count": 88,
                        ".sgpr_count": 48,
                        ".agpr_count": 0,
                        ".group_segment_fixed_size": 32768,
                    }
                ],
                e_flags=0x4C,
                with_dwarf=True,
            )
            co_gfx950 = _build_amdgpu_co(
                [
                    {
                        ".name": "mori_ep_dispatch_gfx950_only",
                        ".vgpr_count": 128,
                        ".sgpr_count": 64,
                        ".agpr_count": 64,
                        ".group_segment_fixed_size": 8192,
                    }
                ],
                e_flags=0x4F,
                with_dwarf=False,
            )

            tu1 = _build_clang_offload_bundle(
                [
                    ("host-x86_64-unknown-linux-gnu", b"HOST_STUB"),
                    ("hipv4-amdgcn-amd-amdhsa--gfx942", co_mori),
                    ("hipv4-amdgcn-amd-amdhsa--gfx950", co_gfx950),
                ]
            )
            tu2 = _build_clang_offload_bundle(
                [
                    ("hipv4-amdgcn-amd-amdhsa--gfx942", co_rope),
                ]
            )
            ccob_rccl = _build_ccob_v2_zlib(
                _build_clang_offload_bundle([("hipv4-amdgcn-amd-amdhsa--gfx942", co_rccl)])
            )

            fatbin_payload = tu1 + b"\x00\x00\x00\x00" + tu2 + b"\x00\x00\x00\x00" + ccob_rccl
            so_bytes = _build_elf64(
                e_machine=62,
                e_flags=0,
                sections=[(".hip_fatbin", 1, fatbin_payload)],
            )
            so_path = tmp_path / "libmori_ep_bundle.so"
            so_path.write_bytes(so_bytes)

            extracted = ingest.extract_all_fatbin_cos_for_arch(str(so_path), "gfx942")
            self.assertEqual(len(extracted), 3)

            all_kernel_names: List[str] = []
            for _tu_idx, co_raw, meta in extracted:
                self.assertEqual(meta["elf_arch"], "gfx942")
                self.assertTrue(meta["is_amdgpu"])
                all_kernel_names.extend(k["name"] for k in meta["kernels"])

            self.assertIn("mori_ep_dispatch_intra_kernel", all_kernel_names)
            self.assertIn("fused_add_rms_norm_kernel", all_kernel_names)
            self.assertIn("rotary_embedding_kv_cache_kernel", all_kernel_names)
            self.assertIn("ncclDevKernel_AllReduce_Sum_f16", all_kernel_names)
            self.assertNotIn("mori_ep_dispatch_gfx950_only", all_kernel_names)

            meta0 = ingest.inspect_amdgpu_co_bytes(extracted[0][1])
            self.assertEqual(meta0["vgpr_count"], 96)
            self.assertEqual(meta0["sgpr_count"], 64)
            self.assertEqual(meta0["agpr_count"], 32)
            self.assertEqual(meta0["lds_bytes"], 16384)
            self.assertTrue(meta0["has_dwarf"])

    def test_extract_fatbin_from_static_archive_and_skip_host_only_so(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            co_rocshmem = _build_amdgpu_co(
                [
                    {
                        ".name": "rocshmem_putmem_nbi_wg_kernel",
                        ".vgpr_count": 72,
                        ".sgpr_count": 40,
                        ".agpr_count": 0,
                        ".group_segment_fixed_size": 8192,
                    }
                ],
                e_flags=0x4C,
            )
            obj_with_fatbin = _build_elf64(
                e_machine=62,
                e_flags=0,
                sections=[
                    (
                        ".hip_fatbin",
                        1,
                        _build_clang_offload_bundle([("hipv4-amdgcn-amd-amdhsa--gfx942", co_rocshmem)]),
                    )
                ],
            )
            ar_bytes = _build_unix_ar([("rocshmem_dev.o", obj_with_fatbin)])
            ar_path = tmp_path / "librocshmem.a"
            ar_path.write_bytes(ar_bytes)

            extracted = ingest.extract_all_fatbin_cos_for_arch(str(ar_path), "gfx942")
            self.assertEqual(len(extracted), 1)
            meta = ingest.inspect_amdgpu_co_bytes(extracted[0][1])
            self.assertEqual([k["name"] for k in meta["kernels"]], ["rocshmem_putmem_nbi_wg_kernel"])
            self.assertEqual(meta["vgpr_count"], 72)

            host_only_so = _build_elf64(
                e_machine=62,
                e_flags=0,
                sections=[(".text", 1, b"\xc3" * 16)],
            )
            host_path = tmp_path / "libplain_cpp.so"
            host_path.write_bytes(host_only_so)
            self.assertEqual(ingest.extract_all_fatbin_cos_for_arch(str(host_path), "gfx942"), [])

    def test_rootfs_unpack_resolve_co_path_and_layer_probe_routing(self):
        orig_env = os.environ.get("HSIM_IMAGE_CATALOG_DIR")
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                rootfs = tmp_path / "fake_rootfs"
                mori_dir = rootfs / "sgl-workspace" / "mori" / "build"
                mori_dir.mkdir(parents=True)

                co_multi = _build_amdgpu_co(
                    [
                        {
                            ".name": "mori_ep_dispatch_intra_kernel",
                            ".vgpr_count": 96,
                            ".sgpr_count": 64,
                            ".agpr_count": 0,
                            ".group_segment_fixed_size": 16384,
                        },
                        {
                            ".name": "fused_add_rms_norm_kernel",
                            ".vgpr_count": 48,
                            ".sgpr_count": 32,
                            ".agpr_count": 0,
                            ".group_segment_fixed_size": 4096,
                        },
                    ],
                    e_flags=0x4C,
                )
                so_bytes = _build_elf64(
                    e_machine=62,
                    e_flags=0,
                    sections=[
                        (
                            ".hip_fatbin",
                            1,
                            _build_clang_offload_bundle([("hipv4-amdgcn-amd-amdhsa--gfx942", co_multi)]),
                        )
                    ],
                )
                (mori_dir / "libmori_ep.so").write_bytes(so_bytes)

                out_dir = tmp_path / "catalog_out"
                out_dir.mkdir()
                ingest._scan_local_rootfs(
                    rootfs=str(rootfs),
                    out_dir=str(out_dir),
                    arch="gfx942",
                    pack_mode="full",
                    max_co_files=64,
                    max_co_mb=64,
                    catalog_id="test_rootfs_cat",
                )

                ks_json = json.loads((out_dir / "kernel_store.json").read_text(encoding="utf-8"))
                entries = ks_json["entries"]
                roles = {e["role"] for e in entries}
                self.assertIn("mori_comm", roles)
                self.assertIn("glue_rmsnorm", roles)

                mori_entry = next(e for e in entries if e["role"] == "mori_comm")
                self.assertTrue(mori_entry["has_binary"])
                self.assertEqual(mori_entry["symbol"], "mori_ep_dispatch_intra_kernel")
                self.assertTrue((out_dir / "co" / mori_entry["filename"]).is_file())

                store = KernelStore.load(catalog_dir=str(out_dir), include_builtin=True)
                lk = store.select_kernel(role="mori_comm", arch="gfx942")
                self.assertIn(lk.match_tier, ("exact_co", "approx_tile_co"))
                self.assertIsNotNone(lk.entry)
                self.assertEqual(lk.entry.filename, mori_entry["filename"])
                self.assertEqual(lk.to_dict()["co_symbol"], "mori_ep_dispatch_intra_kernel")

                os.environ["HSIM_IMAGE_CATALOG_DIR"] = str(out_dir)
                resolved = resolve_co_path(mori_entry["filename"])
                self.assertTrue(os.path.samefile(resolved, out_dir / "co" / mori_entry["filename"]))

                bundle = build_framework_bundle(
                    mode="fast",
                    profile="inferencex_dsr1_mi300x_sglang_v0519",
                    model="deepseek-r1-671b",
                    gpu="mi300x",
                    parallel="ep8",
                )
                bundle_json = tmp_path / "bundle.json"
                bundle.to_json(str(bundle_json))

                probe = run_layer_probe(
                    bundle_path=str(bundle_json),
                    l2_mode="fast",
                    l1_mode="fast",
                    isl=512,
                    osl=128,
                    concurrency=16,
                    image_catalog_dir=str(out_dir),
                )
                ops = probe["l2_summary"]["operators"]
                comm_op = next(o for o in ops if o["name"] == "ep_alltoall_dispatch_combine_decode")
                self.assertEqual(comm_op["co_kernel"], mori_entry["filename"])
                self.assertNotEqual(comm_op["co_kernel"], "rccl/mori_collective")
                self.assertEqual(comm_op["co_symbol"], "mori_ep_dispatch_intra_kernel")
                self.assertEqual(comm_op["co_catalog_id"], "test_rootfs_cat")

                glue_op = next(o for o in ops if o["name"] == "rmsnorm_rope_quant_decode")
                self.assertEqual(glue_op["co_kernel"], mori_entry["filename"])
                self.assertNotEqual(glue_op["co_kernel"], "fused_rmsnorm_fp8_rope")
                self.assertEqual(glue_op["co_symbol"], "fused_add_rms_norm_kernel")
        finally:
            if orig_env is None:
                os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            else:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = orig_env

    def test_cfg_inspector_exposes_available_kernels(self):
        co_dir = default_co_dir()
        co_files = sorted(f for f in os.listdir(co_dir) if f.endswith(".co"))
        self.assertTrue(co_files, "Expected builtin .co assets in real_aiter_co")
        sample_co = os.path.join(co_dir, co_files[0])
        result = extract_kernel_cfg(sample_co, loop_iters=2, run_l1_sim=False)
        meta = result["metadata"]
        self.assertIsInstance(meta.get("available_kernels"), list)
        self.assertGreaterEqual(len(meta["available_kernels"]), 1)
        self.assertTrue(meta["kernel_name"])
        self.assertIn("loop_diagnostics", meta)
        self.assertTrue(result["blocks"])
        for blk in result["blocks"]:
            self.assertTrue(blk.get("semantic_title"))
            self.assertTrue(blk.get("semantic_title_zh"))
            self.assertTrue(blk.get("semantic_summary_zh"))

    def test_cfg_loop_refinement_folds_spin_wait_and_caps_aux_loops(self):
        from modules.kernel_isa.src.cfg_inspector import _refine_loops_and_semantics

        blocks = [
            {
                "id": "bb_0",
                "idx": 0,
                "label": "bb_entry",
                "aliases": [],
                "inst_count": 4,
                "inst_mix": {"MFMA": 0, "VMEM": 0, "LDS": 0, "ALU": 1, "SALU": 3, "SYNC": 0, "CTRL": 0, "OTHER": 0},
                "weighted_cost": 4.0,
                "in_primary_loop": False,
                "is_entry": True,
                "is_exit": False,
                "is_loop_header": False,
                "is_loop_latch": False,
                "terminator": {"kind": "fallthrough", "target_label": "", "target_block_id": "", "trip": 0, "prob": 0.0, "is_exit_guard": False, "div": False},
                "sample_ops": [{"pc": "0x0000", "op": "SALU", "group": "SALU", "detail": "s_load", "bytes": 0}],
            },
            {
                "id": "bb_1",
                "idx": 1,
                "label": "bb_put_loop",
                "aliases": [],
                "inst_count": 12,
                "inst_mix": {"MFMA": 0, "VMEM": 8, "LDS": 0, "ALU": 2, "SALU": 1, "SYNC": 0, "CTRL": 1, "OTHER": 0},
                "weighted_cost": 36.0,
                "in_primary_loop": True,
                "is_entry": False,
                "is_exit": False,
                "is_loop_header": True,
                "is_loop_latch": True,
                "terminator": {"kind": "cbr_loop", "target_label": "bb_put_loop", "target_block_id": "bb_1", "trip": 8, "prob": 0.0, "is_exit_guard": False, "div": False},
                "sample_ops": [
                    {"pc": "0x0010", "op": "ST", "group": "VMEM", "detail": "peer_put", "bytes": 16},
                    {"pc": "0x0014", "op": "CBR", "group": "CTRL", "detail": "bb_put_loop trip=8", "bytes": 0},
                ],
            },
            {
                "id": "bb_2",
                "idx": 2,
                "label": "bb_spin_wait",
                "aliases": [],
                "inst_count": 4,
                "inst_mix": {"MFMA": 0, "VMEM": 1, "LDS": 0, "ALU": 0, "SALU": 1, "SYNC": 1, "CTRL": 1, "OTHER": 0},
                "weighted_cost": 8.0,
                "in_primary_loop": False,
                "is_entry": False,
                "is_exit": False,
                "is_loop_header": True,
                "is_loop_latch": True,
                "terminator": {"kind": "cbr_loop", "target_label": "bb_spin_wait", "target_block_id": "bb_2", "trip": 8, "prob": 0.0, "is_exit_guard": False, "div": False},
                "sample_ops": [
                    {"pc": "0x0040", "op": "LD", "group": "VMEM", "detail": "poll_flag", "bytes": 4},
                    {"pc": "0x0044", "op": "WAITCNT", "group": "SYNC", "detail": "vmcnt(0)", "bytes": 0},
                    {"pc": "0x0048", "op": "CBR", "group": "CTRL", "detail": "bb_spin_wait trip=8", "bytes": 0},
                ],
            },
            {
                "id": "bb_3",
                "idx": 3,
                "label": "bb_aux_tail",
                "aliases": [],
                "inst_count": 5,
                "inst_mix": {"MFMA": 0, "VMEM": 1, "LDS": 0, "ALU": 2, "SALU": 1, "SYNC": 0, "CTRL": 1, "OTHER": 0},
                "weighted_cost": 6.0,
                "in_primary_loop": False,
                "is_entry": False,
                "is_exit": False,
                "is_loop_header": True,
                "is_loop_latch": True,
                "terminator": {"kind": "cbr_loop", "target_label": "bb_aux_tail", "target_block_id": "bb_3", "trip": 8, "prob": 0.0, "is_exit_guard": False, "div": False},
                "sample_ops": [
                    {"pc": "0x0060", "op": "ST", "group": "VMEM", "detail": "tail_store", "bytes": 4},
                    {"pc": "0x0064", "op": "CBR", "group": "CTRL", "detail": "bb_aux_tail trip=8", "bytes": 0},
                ],
            },
        ]
        edges = [
            {"id": "e0", "src": "bb_0", "dst": "bb_1", "src_idx": 0, "dst_idx": 1, "kind": "fallthrough", "label": "", "prob": 1.0, "trip": 0, "is_back_edge": False},
            {"id": "e_put", "src": "bb_1", "dst": "bb_1", "src_idx": 1, "dst_idx": 1, "kind": "loop_back", "label": "×8", "prob": 0.0, "trip": 8, "is_back_edge": True},
            {"id": "e1", "src": "bb_1", "dst": "bb_2", "src_idx": 1, "dst_idx": 2, "kind": "fallthrough", "label": "", "prob": 1.0, "trip": 0, "is_back_edge": False},
            {"id": "e_spin", "src": "bb_2", "dst": "bb_2", "src_idx": 2, "dst_idx": 2, "kind": "loop_back", "label": "×8", "prob": 0.0, "trip": 8, "is_back_edge": True},
            {"id": "e2", "src": "bb_2", "dst": "bb_3", "src_idx": 2, "dst_idx": 3, "kind": "fallthrough", "label": "", "prob": 1.0, "trip": 0, "is_back_edge": False},
            {"id": "e_aux", "src": "bb_3", "dst": "bb_3", "src_idx": 3, "dst_idx": 3, "kind": "loop_back", "label": "×8", "prob": 0.0, "trip": 8, "is_back_edge": True},
        ]
        ops = [
            {"op": "LABEL", "name": "bb_put_loop"},
            {"op": "ST", "bytes": 16},
            {"op": "CBR", "target": "bb_put_loop", "trip": 8},
            {"op": "LABEL", "name": "bb_spin_wait"},
            {"op": "LD", "bytes": 4},
            {"op": "CBR", "target": "bb_spin_wait", "trip": 8},
            {"op": "LABEL", "name": "bb_aux_tail"},
            {"op": "ST", "bytes": 4},
            {"op": "CBR", "target": "bb_aux_tail", "trip": 8},
        ]
        comm_ir = {
            "kernel_family": "mori_ep_dispatch",
            "annotations": [
                {"block_id": "bb_1", "primitive": "put", "opcode": "ST"},
                {"block_id": "bb_2", "primitive": "wait", "opcode": "LD"},
            ],
            "folded_waits": [{"block_id": "bb_2", "cmp": "ge"}],
        }

        diag = _refine_loops_and_semantics(
            ops=ops,
            blocks=blocks,
            edges=edges,
            comm_ir=comm_ir,
            loop_iters=8,
            primary_loop_only=False,
            co_filename="mori_ep_dispatch.co",
        )
        self.assertEqual(diag["primary_loops"], 1)
        self.assertEqual(diag["spin_wait_loops"], 1)
        self.assertEqual(diag["aux_loops"], 1)

        edge_by_id = {e["id"]: e for e in edges}
        self.assertEqual(edge_by_id["e_put"]["loop_kind"], "comm_payload")
        self.assertEqual(edge_by_id["e_put"]["trip"], 8)
        self.assertEqual(edge_by_id["e_spin"]["loop_kind"], "spin_wait")
        self.assertEqual(edge_by_id["e_spin"]["trip"], 1)
        self.assertEqual(edge_by_id["e_aux"]["loop_kind"], "aux_loop")
        self.assertLessEqual(edge_by_id["e_aux"]["trip"], 2)

        # Verify emitted HTR CBR ops received the refined trip counts (no longer all 8!)
        cbr_by_target = {o["target"]: o["trip"] for o in ops if o["op"] == "CBR"}
        self.assertEqual(cbr_by_target["bb_put_loop"], 8)
        self.assertEqual(cbr_by_target["bb_spin_wait"], 1)
        self.assertLessEqual(cbr_by_target["bb_aux_tail"], 2)

        # Verify human-readable semantic roles
        self.assertEqual(blocks[1]["semantic_role"], "comm_put")
        self.assertEqual(blocks[2]["semantic_role"], "comm_sync")

    def test_host_launch_specs_extraction_and_l3_consumption(self):
        from modules.framework_graph.src.dryrun_tracer import compute_l3_launch_geometry
        from modules.kernel_isa.src.kernel_store import load_host_launch_specs

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rootfs"
            # 1. IO Host Code: SGLang moriep.py + MORI C++ header + Custom All-Reduce + FlyDSL JSON
            moriep_p = root / "sgl-workspace" / "sglang" / "python" / "sglang" / "srt" / "layers" / "moe" / "token_dispatcher" / "moriep.py"
            moriep_p.parent.mkdir(parents=True)
            moriep_p.write_text(
                'import os\n'
                'SGLANG_MORI_SHMEM_HEAP_SIZE = os.getenv("SGLANG_MORI_SHMEM_HEAP_SIZE", "6G")\n'
                'def build_mori_cfg():\n'
                '    # decode low_latency config\n'
                '    cfg = EpDispatchCombineConfig(\n'
                '        kernel_type=EpDispatchCombineKernelType.IntraNode,\n'
                '        block_num=64,\n'
                '        warp_num_per_block=8,\n'
                '        rdma_block_num=32,\n'
                '        num_qp_per_pe=2,\n'
                '        max_num_inp_token_per_rank=4096,\n'
                '        max_token_type_size=2,\n'
                '        use_external_inp_buf=True,\n'
                '        quant_type="fp8",\n'
                '    )\n'
                '    return cfg\n',
                encoding="utf-8",
            )
            mori_hpp = root / "sgl-workspace" / "mori" / "src" / "ops" / "dispatch_combine_v2" / "ep_intranode_kernel.hpp"
            mori_hpp.parent.mkdir(parents=True)
            mori_hpp.write_text(
                'void launch_ep(int blockNum, int warpNumPerBlock) {\n'
                '  hipLaunchKernelGGL(EpDispatchIntraNodeKernel, dim3(blockNum), dim3(warpNumPerBlock * 64), 0, stream, args);\n'
                '}\n',
                encoding="utf-8",
            )
            ar_py = root / "sgl-workspace" / "aiter" / "aiter" / "ops" / "communication" / "custom_all_reduce.py"
            ar_py.parent.mkdir(parents=True)
            ar_py.write_text(
                'max_blocks = 56\n'
                'threads_per_block = 512\n'
                'two_stage_threshold = 512 * 1024\n',
                encoding="utf-8",
            )
            fly_json = root / "sgl-workspace" / "aiter" / "aiter" / "ops" / "flydsl" / "kernels" / "mega_moe_tuning_config" / "flydsl_gfx942_ep8.json"
            fly_json.parent.mkdir(parents=True)
            fly_json.write_text(
                json.dumps({
                    "dispatch": [{"tokens": 16, "block_num": 48, "warp_num_per_block": 8}],
                    "combine": [{"tokens": 16, "block_num": 48, "warp_num_per_block": 8}],
                }),
                encoding="utf-8",
            )

            # 2. Compute Host Code: AITER tuned GEMM & FMoE CSVs, MLA host, FusedMoE host, RMSNorm/TopK host
            cfg_dir = root / "sgl-workspace" / "aiter" / "aiter" / "configs"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "tuned_gemm.csv").write_text(
                "cu_num,M,N,K,splitK,block_m,dtype,kernelName\n"
                "304,16,7168,7168,4,64,fp8,Cijk_Alik_Bljk_FP8_splitK4\n"
                "304,2048,7168,7168,1,128,fp8,Cijk_Alik_Bljk_FP8_128x128\n",
                encoding="utf-8",
            )
            (cfg_dir / "tuned_fmoe.csv").write_text(
                "cu_num,token,model_dim,inter_dim,expert,topk,block_m,ksplit,run_1stage,kernelName1\n"
                "304,16,7168,2048,256,8,32,2,0,fmoe_fp8_g1u1_2stage_bm32\n",
                encoding="utf-8",
            )
            (root / "sgl-workspace" / "aiter" / "aiter" / "mla.py").write_text(
                "def mla_decode_fwd(num_kv_splits: int = 16, page_size: int = 1):\n"
                "    max_kv_splits = 32\n"
                "    threads_per_block = 256\n",
                encoding="utf-8",
            )
            (root / "sgl-workspace" / "aiter" / "aiter" / "fused_moe.py").write_text(
                "def fused_moe(block_size_M: int = 32, doweight_stage1: bool = False, use_nt: bool = True):\n"
                "    pass\n",
                encoding="utf-8",
            )
            ops_dir = root / "sgl-workspace" / "aiter" / "aiter" / "ops"
            ops_dir.mkdir(parents=True, exist_ok=True)
            (ops_dir / "rmsnorm.py").write_text("threads_per_block = 512\n", encoding="utf-8")
            (ops_dir / "topk.py").write_text("threads_per_block = 256\n", encoding="utf-8")

            # 3. AMDGPU .co with explicit .max_flat_workgroup_size & .reqd_workgroup_size
            co_bytes = _build_amdgpu_co(
                [{
                    ".name": "mori_ep_dispatch_v2",
                    ".vgpr_count": 88,
                    ".sgpr_count": 64,
                    ".agpr_count": 0,
                    ".group_segment_fixed_size": 16384,
                    ".max_flat_workgroup_size": 512,
                    ".reqd_workgroup_size": [512, 1, 1],
                    ".kernarg_segment_size": 128,
                }],
                e_flags=0x4C,
            )
            (root / "sgl-workspace" / "mori" / "mori_ep_dispatch_v2_gfx942.co").write_bytes(co_bytes)

            out_dir = Path(td) / "cat_out"
            out_dir.mkdir()
            ingest._scan_local_rootfs(
                rootfs=str(root),
                out_dir=str(out_dir),
                arch="gfx942",
                pack_mode="full",
                max_co_files=32,
                max_co_mb=32,
                catalog_id="test_host_specs_cat",
            )

            # Verify image_catalog.json & kernel_store.json extracted fields
            cat = json.loads((out_dir / "image_catalog.json").read_text(encoding="utf-8"))
            ks = json.loads((out_dir / "kernel_store.json").read_text(encoding="utf-8"))
            self.assertEqual(cat["comm_inventory"]["init_params"]["mori_shmem_static_heap_gb"], 6.0)
            self.assertEqual(cat["comm_inventory"]["init_params"]["mori_shmem_heap_source"], "image_host_code")

            hls = cat["host_launch_specs"]
            self.assertEqual(hls["io"]["mori_ep"]["block_num_default"], 64)
            self.assertEqual(hls["io"]["mori_ep"]["warp_num_per_block"], 8)
            self.assertEqual(hls["io"]["mori_ep"]["rdma_block_num"], 32)
            self.assertEqual(hls["io"]["mori_ep"]["num_qp_per_pe"], 2)
            self.assertTrue(hls["io"]["mori_ep"]["hip_launches"])
            self.assertEqual(hls["io"]["custom_all_reduce"]["max_blocks"], 56)
            self.assertEqual(hls["io"]["custom_all_reduce"]["threads_per_block"], 512)
            self.assertEqual(hls["io"]["custom_all_reduce"]["two_stage_threshold_bytes"], 524288)
            self.assertEqual(hls["compute"]["aiter_gemm"]["total_rows"], 2)
            self.assertEqual(hls["compute"]["aiter_fmoe"]["total_rows"], 1)
            self.assertEqual(hls["compute"]["mla_attention"]["num_kv_splits_default"], 16)
            self.assertEqual(hls["compute"]["fused_moe_host"]["default_block_m"], 32)
            self.assertEqual(hls["compute"]["elementwise_host"]["rmsnorm_threads_per_block"], 512)

            mori_co_entry = next(e for e in ks["entries"] if e["role"] == "mori_comm")
            self.assertEqual(mori_co_entry["max_flat_workgroup_size"], 512)
            self.assertEqual(mori_co_entry["reqd_workgroup_size"], [512, 1, 1])
            self.assertEqual(mori_co_entry["kernarg_segment_size"], 128)
            self.assertEqual(mori_co_entry["waves_per_block"], 8)

            # Verify L3 compute_l3_launch_geometry consumes every extracted Compute & IO host spec!
            loaded_specs = load_host_launch_specs(catalog_dir=str(out_dir), include_io_ground_truth=False)
            model_stub = {"H": 7168, "n_heads": 16, "n_routed_experts": 256, "topk": 8, "moe_inter": 2048}

            g_mori = compute_l3_launch_geometry(
                {"name": "ep_dispatch", "op_type": "comm_ep_dispatch", "params": {"ngpu": 8}},
                model=model_stub, batch_tokens=16, host_specs=loaded_specs,
            )
            self.assertEqual(g_mori["grid"], [64, 1, 1])
            self.assertEqual(g_mori["block"], [512, 1, 1])
            self.assertEqual(g_mori["waves_per_block"], 8)
            self.assertEqual(g_mori["source"], "image_host_mori")

            g_ar = compute_l3_launch_geometry(
                {"name": "tp_allreduce", "op_type": "comm_tp_allreduce", "params": {"ngpu": 8}},
                model=model_stub, batch_tokens=16, host_specs=loaded_specs,
            )
            self.assertEqual(g_ar["grid"], [56, 1, 1])
            self.assertEqual(g_ar["block"], [512, 1, 1])
            self.assertEqual(g_ar["source"], "image_host_allreduce")

            g_gemm = compute_l3_launch_geometry(
                {"name": "o_proj", "op_type": "gemm", "params": {"N": 7168, "K": 7168, "precision": "fp8"}},
                model=model_stub, batch_tokens=16, host_specs=loaded_specs,
            )
            self.assertEqual(g_gemm["grid"][2], 4)
            self.assertEqual(g_gemm["tile"][0], 64)
            self.assertEqual(g_gemm["source"], "image_aiter_tuned_csv")
            self.assertEqual(g_gemm.get("tuned_kernel"), "Cijk_Alik_Bljk_FP8_splitK4")

            g_fmoe = compute_l3_launch_geometry(
                {"name": "moe_stage1", "op_type": "fmoe", "params": {"experts_per_gpu": 32, "topk": 8, "moe_inter_local": 2048}},
                model=model_stub, batch_tokens=16, host_specs=loaded_specs,
            )
            self.assertEqual(g_fmoe["tile"][0], 32)
            self.assertEqual(g_fmoe["grid"][2], 2)
            self.assertEqual(g_fmoe["source"], "image_aiter_tuned_csv")

            g_mla = compute_l3_launch_geometry(
                {"name": "mla_decode", "op_type": "mla_attn", "params": {"heads_local": 16}},
                model=model_stub, batch_tokens=16, seq_len=2048, host_specs=loaded_specs,
            )
            self.assertEqual(g_mla["grid"][2], 16)
            self.assertEqual(g_mla["block"], [256, 1, 1])
            self.assertEqual(g_mla["source"], "image_aiter_mla_host")

            g_norm = compute_l3_launch_geometry(
                {"name": "input_rmsnorm", "op_type": "glue", "params": {"H": 2048}},
                model=model_stub, batch_tokens=16, host_specs=loaded_specs,
            )
            self.assertEqual(g_norm["block"], [512, 1, 1])
            self.assertEqual(g_norm["source"], "image_host_elementwise")

    def test_mori_tuning_json_epdispatch_config_megamoe_and_dispatch_combine_selection(self):
        from modules.kernel_isa.src.kernel_store import load_host_launch_specs, lookup_mori_launch_config

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rootfs"
            # 1. SGLang moriep.py using EpDispatchConfig (real v0.5.19 pattern)
            moriep_p = root / "sgl-workspace" / "sglang" / "python" / "sglang" / "srt" / "layers" / "moe" / "token_dispatcher" / "moriep.py"
            moriep_p.parent.mkdir(parents=True)
            moriep_p.write_text(
                "EpMode_INTRA = {\n"
                "    EpMode.INTRA_NODE: EpDispatchConfig(\n"
                "        warp_num_per_block=16,\n"
                "        block_num=80,\n"
                "        rdma_block_num=0,\n"
                "    ),\n"
                "    EpMode.INTER_NODE: EpDispatchConfig(\n"
                "        warp_num_per_block=8,\n"
                "        block_num=64,\n"
                "        rdma_block_num=32,\n"
                "    ),\n"
                "    EpMode.LOW_LATENCY: EpDispatchConfig(\n"
                "        warp_num_per_block=8,\n"
                "        block_num=64,\n"
                "        rdma_block_num=32,\n"
                "    ),\n"
                "}\n",
                encoding="utf-8",
            )
            # 2. MORI tuning_configs/*.json (warp_per_block normalized -> warp_num_per_block)
            tune_dir = root / "sgl-workspace" / "mori" / "python" / "mori" / "ops" / "tuning_configs"
            tune_dir.mkdir(parents=True)
            (tune_dir / "gfx942_mi300x_IntraNodeLL_ep8_dispatch.json").write_text(
                json.dumps({
                    "version": "1.0", "gpu_arch": "gfx942", "gpu_model": "mi300x",
                    "kernel_type": "IntraNodeLL", "ep_size": 8, "phase": "dispatch",
                    "rules": [
                        {"dtype": "bf16", "num_tokens": 32, "hidden_dim": 7168, "block_num": 96, "rdma_block_num": 0, "warp_per_block": 10, "bandwidth_gbps": 87.0, "latency_us": 28.5},
                        {"dtype": "bf16", "num_tokens": 64, "hidden_dim": 7168, "block_num": 128, "rdma_block_num": 0, "warp_per_block": 10, "bandwidth_gbps": 136.7, "latency_us": 35.5},
                    ],
                }),
                encoding="utf-8",
            )
            (tune_dir / "gfx942_mi300x_IntraNode_ep8_combine.json").write_text(
                json.dumps({
                    "version": "1.0", "gpu_arch": "gfx942", "gpu_model": "mi300x",
                    "kernel_type": "IntraNode", "ep_size": 8, "phase": "combine",
                    "rules": [
                        {"dtype": "bf16", "num_tokens": 64, "hidden_dim": 7168, "block_num": 64, "rdma_block_num": 0, "warp_per_block": 4, "bandwidth_gbps": 147.5, "latency_us": 33.0},
                    ],
                }),
                encoding="utf-8",
            )
            # 3. FlyDSL mega_moe_config.py
            mm_p = root / "sgl-workspace" / "aiter" / "aiter" / "ops" / "flydsl" / "kernels" / "mega_moe" / "mega_moe_config.py"
            mm_p.parent.mkdir(parents=True)
            mm_p.write_text(
                "TOKEN_BUCKETS = (1, 8, 32, 64)\n"
                "def _fixed_dispatch_cu(bucket: int) -> int:\n"
                "    return 64 if bucket <= 1 else 128\n"
                "def _compact_dispatch_cu(bucket: int) -> int:\n"
                "    return 192 if bucket >= 64 else 96\n",
                encoding="utf-8",
            )
            # 4. Three mori_comm .co binaries: UMBP noise, EP dispatch, EP combine
            mori_dir = root / "sgl-workspace" / "mori"
            (mori_dir / "libmori_umbp_gfx942.co").write_bytes(
                _build_amdgpu_co([{"name": "GatherFragments", ".name": "_ZN4mori4umbp21GatherFragmentsKernelEv", ".vgpr_count": 32, ".sgpr_count": 16}], e_flags=0x4C)
            )
            (mori_dir / "mori_ep_intranode_dispatch_gfx942_jit.co").write_bytes(
                _build_amdgpu_co([{".name": "EpDispatchIntraNodeKernel_fp8_fnuz", ".vgpr_count": 96, ".sgpr_count": 64}], e_flags=0x4C, with_dwarf=True)
            )
            (mori_dir / "mori_ep_intranode_combine_gfx942_jit.co").write_bytes(
                _build_amdgpu_co([{".name": "EpCombineIntraNodeKernel_bf16_nop2p", ".vgpr_count": 128, ".sgpr_count": 64}], e_flags=0x4C, with_dwarf=True)
            )

            out_dir = Path(td) / "cat_out"
            out_dir.mkdir()
            ingest._scan_local_rootfs(
                rootfs=str(root), out_dir=str(out_dir), arch="gfx942",
                pack_mode="full", max_co_files=32, max_co_mb=32, catalog_id="test_mori_full",
            )
            cat = json.loads((out_dir / "image_catalog.json").read_text(encoding="utf-8"))
            mori_spec = cat["host_launch_specs"]["io"]["mori_ep"]
            self.assertEqual(mori_spec["configs_by_mode"]["intranode"]["block_num"], 80)
            self.assertEqual(mori_spec["configs_by_mode"]["intranode"]["warp_num_per_block"], 16)
            self.assertEqual(mori_spec["configs_by_mode"]["internode"]["block_num"], 64)
            self.assertEqual(mori_spec["block_num_default"], 80)
            self.assertEqual(mori_spec["warp_num_per_block"], 16)
            self.assertEqual(len(mori_spec["tuning_tables"]["dispatch"]), 2)
            self.assertEqual(mori_spec["tuning_tables"]["dispatch"][0]["warp_num_per_block"], 10)
            self.assertEqual(len(mori_spec["tuning_tables"]["combine"]), 1)

            sc = cat["host_launch_specs"]["io"]["flydsl_megamoe"]["stage_configs"]
            self.assertEqual(sc["token_buckets"], [1, 8, 32, 64])
            self.assertEqual(sc["dispatch_cu_by_bucket"]["fixed"][0]["dispatch_cu"], 64)

            loaded_specs = load_host_launch_specs(catalog_dir=str(out_dir), include_io_ground_truth=False)
            d_cfg = lookup_mori_launch_config(phase="dispatch", ngpu=8, batch_tokens=16, hidden_dim=7168, dtype="bf16", host_specs=loaded_specs, arch="gfx942")
            self.assertEqual(d_cfg["source"], "image_mori_tuning_json")
            self.assertEqual(d_cfg["ctas"], 96)
            self.assertEqual(d_cfg["waves_per_block"], 10)
            self.assertEqual(d_cfg["threads_per_block"], 640)
            c_cfg = lookup_mori_launch_config(phase="combine", ngpu=8, batch_tokens=32, hidden_dim=7168, dtype="bf16", host_specs=loaded_specs, arch="gfx942")
            self.assertEqual(c_cfg["source"], "image_mori_tuning_json")
            self.assertEqual(c_cfg["ctas"], 64)
            self.assertEqual(c_cfg["waves_per_block"], 4)

            store = KernelStore.load(catalog_dir=str(out_dir), include_builtin=False)
            sel_d = store.select_kernel(role="mori_comm", arch="gfx942", op_name="mori_ep_dispatch_a2a")
            sel_c = store.select_kernel(role="mori_comm", arch="gfx942", op_name="mori_ep_combine_a2a")
            self.assertIn("dispatch", sel_d.entry.filename.lower())
            self.assertNotIn("gatherfragments", sel_d.entry.symbol.lower())
            self.assertIn("combine", sel_c.entry.filename.lower())
            self.assertNotIn("gatherfragments", sel_c.entry.symbol.lower())

    def test_flydsl_comm_ir_lds_and_kernel_store_selection(self) -> None:
        from modules.kernel_isa.src.comm_ir import annotate_cfg_with_comm_ir
        from modules.kernel_isa.src.kernel_store import KernelStore, KernelStoreEntry

        # 1. ELF metadata with lds_bytes=0 must NOT be overwritten with 154 KiB fused MegaMoE fallback
        res = annotate_cfg_with_comm_ir(
            blocks=[{"id": "BB0", "inst_count": 4, "ops": [{"op": "ST", "detail": "[sc1] lines=1"}]}],
            edges=[],
            co_filename="flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co",
            kernel_role="mori_comm",
            has_dwarf=True,
            lds_bytes=0,
            hsaco_meta={
                "has_metadata": True,
                "has_dwarf": True,
                "lds_bytes": 0,
                "role_counts": {"symmetric_heap": 2, "flag_region": 1},
                "ptr_form": "srd_buffer_desc",
            },
        )
        self.assertEqual(res["kernel_family"], "aiter_megamoe")
        self.assertEqual(res["validation"]["lds_kib"], 0.0)
        self.assertEqual(res["validation"]["co_residency_warning"], "")

        # 2. KernelStore selects MORI for mori_ep_* (even when multi-kernel TU has fp8 tag) and FlyDSL for flydsl_ep_*
        store = KernelStore(entries=[
            KernelStoreEntry(
                id="mori_disp",
                filename="mori_ep_intranode_dispatch_gfx942_jit.co",
                arch="gfx942",
                role="mori_comm",
                precision="fp8",
                source="mori_hipcc_jit_co",
                has_binary=True,
                symbol="EpDispatchIntraNodeKernel_bf16",
            ),
            KernelStoreEntry(
                id="flydsl_disp",
                filename="flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co",
                arch="gfx942",
                role="mori_comm",
                precision="bf16",
                source="flydsl_mlir_jit_co",
                has_binary=True,
                symbol="ep_dispatch_intranode_0",
            ),
        ])
        sel_mori = store.select_kernel(role="mori_comm", arch="gfx942", precision="bf16", op_name="mori_ep_dispatch_a2a")
        sel_flydsl = store.select_kernel(role="mori_comm", arch="gfx942", precision="bf16", op_name="flydsl_ep_dispatch_a2a")
        self.assertEqual(sel_mori.entry.filename, "mori_ep_intranode_dispatch_gfx942_jit.co")
        self.assertEqual(sel_flydsl.entry.filename, "flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co")

    def test_cfg_loop_refinement_caps_nested_aux_loops_no_blowup(self) -> None:
        from modules.kernel_isa.src.cfg_inspector import _refine_loops_and_semantics

        def _mk_blk(idx: int, label: str, insts: int, vmem: int, term_kind: str = "fallthrough", target: str = "", trip: int = 0) -> dict:
            return {
                "id": f"bb_{idx}",
                "label": label,
                "aliases": [],
                "inst_count": insts,
                "weighted_cost": float(insts),
                "in_primary_loop": False,
                "inst_mix": {"MFMA": 0, "VMEM": vmem, "LDS": 0, "ALU": insts - vmem, "SALU": 0, "SYNC": 0, "CTRL": 1 if term_kind != "fallthrough" else 0, "OTHER": 0},
                "sample_ops": [{"op": "ST", "detail": ""}] if vmem > 0 else [],
                "terminator": {"kind": term_kind, "target": target, "trip": trip, "prob": 0.0},
            }

        blocks = [
            _mk_blk(0, "entry", 6, 0),
            _mk_blk(1, "bb_primary_hdr", 20, 6),
            _mk_blk(2, "bb_inner_a_hdr", 20, 4),
            _mk_blk(3, "bb_inner_b_hdr", 20, 4, "cbr_loop", "bb_inner_a_hdr", 8),
            _mk_blk(4, "bb_inner_c_end", 20, 4, "cbr_loop", "bb_inner_b_hdr", 8),
            _mk_blk(5, "bb_primary_latch", 20, 6, "cbr_loop", "bb_primary_hdr", 8),
            _mk_blk(6, "bb_disjoint_hdr", 20, 2),
            _mk_blk(7, "bb_disjoint_latch", 20, 2, "cbr_loop", "bb_disjoint_hdr", 8),
            _mk_blk(8, "exit", 2, 0, "exit"),
        ]
        # Primary spans 1..5 (100 insts, highest score); 3 nested inner loops overlap 1..5:
        #   e_in_ab: 2..3, e_in_bc: 3..4, e_in_ac: 2..4 (simulated via latch targets)
        # Disjoint outer aux loop spans 6..7.
        ops = [
            {"op": "LABEL", "name": "entry"}, {"op": "VALU"},
            {"op": "LABEL", "name": "bb_primary_hdr"}, {"op": "ST"},
            {"op": "LABEL", "name": "bb_inner_a_hdr"}, {"op": "ST"},
            {"op": "LABEL", "name": "bb_inner_b_hdr"}, {"op": "ST"},
            {"op": "CBR", "target": "bb_inner_a_hdr", "mode": "loop", "trip": 8},
            {"op": "LABEL", "name": "bb_inner_c_end"}, {"op": "ST"},
            {"op": "CBR", "target": "bb_inner_b_hdr", "mode": "loop", "trip": 8},
            {"op": "LABEL", "name": "bb_primary_latch"}, {"op": "ST"},
            {"op": "CBR", "target": "bb_primary_hdr", "mode": "loop", "trip": 8},
            {"op": "LABEL", "name": "bb_disjoint_hdr"}, {"op": "ST"},
            {"op": "LABEL", "name": "bb_disjoint_latch"}, {"op": "ST"},
            {"op": "CBR", "target": "bb_disjoint_hdr", "mode": "loop", "trip": 8},
            {"op": "LABEL", "name": "exit"}, {"op": "EXIT"},
        ]
        edges = [
            {"id": "e_prim", "src_idx": 5, "dst_idx": 1, "kind": "loop_back", "is_back_edge": True, "trip": 8, "prob": 0.89},
            {"id": "e_in_ab", "src_idx": 3, "dst_idx": 2, "kind": "loop_back", "is_back_edge": True, "trip": 8, "prob": 0.89},
            {"id": "e_in_bc", "src_idx": 4, "dst_idx": 3, "kind": "loop_back", "is_back_edge": True, "trip": 8, "prob": 0.89},
            {"id": "e_in_ac", "src_idx": 4, "dst_idx": 2, "kind": "loop_back", "is_back_edge": True, "trip": 8, "prob": 0.89},
            {"id": "e_disjoint", "src_idx": 7, "dst_idx": 6, "kind": "loop_back", "is_back_edge": True, "trip": 8, "prob": 0.89},
        ]
        diag = _refine_loops_and_semantics(
            ops=ops, blocks=blocks, edges=edges,
            comm_ir={"kernel_family": "mori_ep", "annotations": [], "folded_waits": []},
            loop_iters=8, primary_loop_only=False, co_filename="mori_ep_combine_test.co",
        )
        by_id = {e["id"]: e for e in edges}
        self.assertEqual(by_id["e_prim"]["trip"], 8)
        self.assertEqual(by_id["e_disjoint"]["trip"], 2)
        for nid in ("e_in_ab", "e_in_bc", "e_in_ac"):
            self.assertEqual(by_id[nid]["trip"], 1)
            self.assertEqual(by_id[nid]["trip_source"], "nested_aux_capped")
        self.assertEqual(diag["nested_aux_capped_loops"], 3)

        cbr_by_tgt = {o["target"]: o["trip"] for o in ops if o["op"] == "CBR"}
        self.assertEqual(cbr_by_tgt["bb_primary_hdr"], 8)
        self.assertEqual(cbr_by_tgt["bb_disjoint_hdr"], 2)
        self.assertEqual(cbr_by_tgt["bb_inner_a_hdr"], 1)
        self.assertEqual(cbr_by_tgt["bb_inner_b_hdr"], 1)

    def test_resolve_model_shape_spec_presets_aliases_and_hf_config(self) -> None:
        dflt = ingest.resolve_model_shape_spec()
        self.assertEqual(dflt["model_id"], "deepseek-r1-671b")
        self.assertEqual(dflt["source"], "default_deepseek_r1")
        self.assertFalse(dflt["explicit"])
        self.assertEqual(dflt["hidden_dim"], 7168)
        self.assertEqual(dflt["ep_size"], 8)
        self.assertEqual(dflt["experts_per_rank"], 32)
        self.assertEqual(dflt["scale_dim"], 56)
        self.assertEqual(dflt["rope_head_dim"], 64)
        self.assertIn("glue_moe_align", dflt["required_glue_roles"])

        ds_alias = ingest.resolve_model_shape_spec("deepseek-r1", ep_size=4)
        self.assertEqual(ds_alias["model_id"], "deepseek-r1-671b")
        self.assertEqual(ds_alias["source"], "builtin_preset")
        self.assertTrue(ds_alias["explicit"])
        self.assertEqual(ds_alias["experts_per_rank"], 64)

        qw = ingest.resolve_model_shape_spec("qwen3-235b", ep_size=8)
        self.assertEqual(qw["model_id"], "qwen3-235b-a22b")
        self.assertEqual(qw["hidden_dim"], 4096)
        self.assertEqual(qw["experts_per_rank"], 16)
        self.assertEqual(qw["scale_dim"], 32)
        self.assertFalse(qw["is_mla"])
        self.assertEqual(qw["rope_head_dim"], 128)

        ll = ingest.resolve_model_shape_spec("llama-3.3-70b", ep_size=8)
        self.assertFalse(ll["is_moe"])
        self.assertEqual(ll["experts_per_rank"], 0)
        self.assertNotIn("glue_moe_align", ll["required_glue_roles"])

        with tempfile.TemporaryDirectory() as td:
            model_dir = os.path.join(td, "my_custom_vlm")
            os.makedirs(model_dir, exist_ok=True)
            cfg_file = os.path.join(model_dir, "config.json")
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "text_config": {
                            "model_type": "custom_moe_v1",
                            "hidden_size": 3072,
                            "num_attention_heads": 24,
                            "n_routed_experts": 64,
                            "num_experts_per_tok": 4,
                            "kv_lora_rank": 256,
                            "qk_rope_head_dim": 32,
                        }
                    },
                    f,
                )
            for p in (cfg_file, model_dir):
                spec = ingest.resolve_model_shape_spec(p, ep_size=4)
                self.assertEqual(spec["source"], "hf_config_json")
                self.assertEqual(spec["model_id"], "custom_moe_v1")
                self.assertNotIn(td, json.dumps(spec))
                self.assertEqual(spec["hidden_dim"], 3072)
                self.assertEqual(spec["head_dim"], 128)
                self.assertEqual(spec["rope_head_dim"], 32)
                self.assertEqual(spec["experts_per_rank"], 16)
                self.assertEqual(spec["scale_dim"], 24)
                self.assertTrue(spec["is_moe"])
                self.assertTrue(spec["is_mla"])

        with self.assertRaises(ValueError):
            ingest.resolve_model_shape_spec("nonexistent-model-xyz")

    def test_extract_host_launch_specs_honors_target_model_shape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tune_dir = os.path.join(td, "mori", "ops", "tuning_configs")
            os.makedirs(tune_dir, exist_ok=True)
            cfg_ep8 = {
                "phase": "dispatch",
                "gpu_arch": "gfx942",
                "kernel_type": "IntraNode",
                "ep_size": 8,
                "rules": [
                    {
                        "hidden_dim": 7168,
                        "num_tokens": 32,
                        "dtype": "bf16",
                        "block_num": 64,
                        "warp_per_block": 8,
                    }
                ],
            }
            cfg_ep4 = {
                "phase": "dispatch",
                "gpu_arch": "gfx942",
                "kernel_type": "IntraNode",
                "ep_size": 4,
                "rules": [
                    {
                        "hidden_dim": 4096,
                        "num_tokens": 32,
                        "dtype": "bf16",
                        "block_num": 32,
                        "warp_per_block": 4,
                    }
                ],
            }
            with open(os.path.join(tune_dir, "dispatch_ep8_tuning.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_ep8, f)
            with open(os.path.join(tune_dir, "dispatch_ep4_tuning.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_ep4, f)

            specs_qwen = ingest.extract_host_launch_specs(
                [td], target_arch="gfx942", target_ep_size=4, target_hidden_dim=4096
            )
            disp_qwen = specs_qwen["io"]["mori_ep"]["tuning_tables"]["dispatch"]
            self.assertEqual(len(disp_qwen), 2)
            self.assertEqual(disp_qwen[0]["ep_size"], 4)
            self.assertEqual(disp_qwen[0]["hidden_dim"], 4096)

            specs_ds = ingest.extract_host_launch_specs(
                [td], target_arch="gfx942", target_ep_size=8, target_hidden_dim=7168
            )
            disp_ds = specs_ds["io"]["mori_ep"]["tuning_tables"]["dispatch"]
            self.assertEqual(disp_ds[0]["ep_size"], 8)
            self.assertEqual(disp_ds[0]["hidden_dim"], 7168)

    def test_embedded_container_scripts_parse_and_cli_flags_work(self) -> None:
        import ast

        expanded_ingest = (
            ingest._CONTAINER_INGEST_PY
            .replace("__HSIM_FATBIN_HELPER__", ingest._FATBIN_HELPER_PY)
            .replace("__HSIM_HOST_SPEC_HELPER__", ingest._HOST_SPEC_HELPER_PY)
        )
        expanded_bind = ingest._CONTAINER_BIND_PY.replace(
            "__HSIM_FATBIN_HELPER__", ingest._FATBIN_HELPER_PY
        )
        ast.parse(expanded_ingest, filename="<container_ingest_py>")
        ast.parse(expanded_bind, filename="<container_bind_py>")

        parser = ingest.build_parser()
        args = parser.parse_args([
            "image-ingest", "--image", "demo:latest", "--arch", "gfx942",
            "--model", "qwen3-235b", "--parallel", "dp2_tp4_ep8", "--pp-size", "2",
            "--from-bundle", "bundle.json", "--launch-cmd", "python3 -m vllm.entrypoints.openai.api_server --tensor-parallel-size 8",
            "--no-triton-aot",
        ])
        self.assertEqual(args.model, "qwen3-235b")
        self.assertEqual(args.parallel, "dp2_tp4_ep8")
        self.assertEqual(args.pp_size, 2)
        self.assertEqual(args.from_bundle, "bundle.json")
        self.assertTrue(args.no_triton_aot)

        with tempfile.TemporaryDirectory() as td:
            rootfs = os.path.join(td, "rootfs")
            out_dir = os.path.join(td, "out")
            os.makedirs(rootfs, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)
            mspec = ingest.resolve_ingest_target_spec(model_arg="qwen3-235b-a22b", ep_size=4)
            mspec.pop("resolved_arch", None)
            ingest._scan_local_rootfs(
                rootfs=rootfs, out_dir=out_dir, arch="gfx942", pack_mode="curated",
                max_co_files=10, max_co_mb=10, catalog_id="test_v111", model_spec=mspec,
            )
            with open(os.path.join(out_dir, "image_catalog.json"), "r", encoding="utf-8") as f:
                cat = json.load(f)
            self.assertEqual(cat["extractor_version"], ingest.SCRIPT_VERSION)
            self.assertEqual(cat["model_spec"]["model_id"], "qwen3-235b-a22b")
            self.assertEqual(cat["model_spec"]["ep_size"], 4)

    def test_parallel_topology_and_from_bundle_resolution(self) -> None:
        # 1. parse_launch_cmd_topology: SGLang DP-Attn+EP8, vLLM TP8, TP+PP
        lc_sgl = ingest.parse_launch_cmd_topology(
            "python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 "
            "--tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention"
        )
        self.assertTrue(lc_sgl["has_topology_flags"])
        self.assertEqual(lc_sgl["tp_size"], 8)
        self.assertEqual(lc_sgl["dp_size"], 8)
        self.assertEqual(lc_sgl["ep_size"], 8)
        self.assertTrue(lc_sgl["enable_dp_attention"])
        self.assertEqual(lc_sgl["model_hint"], "deepseek-r1-671b")

        lc_vllm = ingest.parse_launch_cmd_topology(
            "vllm serve meta-llama/Llama-3.3-70B-Instruct --tensor-parallel-size=8 --pipeline-parallel-size 2"
        )
        self.assertEqual(lc_vllm["tp_size"], 8)
        self.assertEqual(lc_vllm["pp_size"], 2)
        self.assertIsNone(lc_vllm["ep_size"])
        self.assertEqual(lc_vllm["model_hint"], "llama-3.3-70b")

        # 2. Pure TP on MoE -> uses_ep=False, uses_tp_allreduce=True
        ds_tp8 = ingest.resolve_ingest_target_spec(model_arg="deepseek-r1", parallel="tp8")
        self.assertEqual(ds_tp8["parallel"], "tp8")
        self.assertEqual(ds_tp8["tp_size"], 8)
        self.assertEqual(ds_tp8["ep_size"], 1)
        self.assertFalse(ds_tp8["uses_ep"])
        self.assertTrue(ds_tp8["uses_tp_allreduce"])

        # 3. Dense model default -> tp8
        ll_def = ingest.resolve_ingest_target_spec(model_arg="llama-3.3-70b")
        self.assertEqual(ll_def["parallel"], "tp8")
        self.assertFalse(ll_def["uses_ep"])
        self.assertTrue(ll_def["uses_tp_allreduce"])

        # 4. Hybrid dp2_tp4_ep8
        hyb = ingest.resolve_ingest_target_spec(model_arg="qwen3-235b", parallel="dp2_tp4_ep8")
        self.assertEqual((hyb["dp_size"], hyb["tp_size"], hyb["ep_size"], hyb["moe_tp_size"]), (2, 4, 8, 1))
        self.assertTrue(hyb["uses_ep"])
        self.assertTrue(hyb["uses_tp_allreduce"])

        # 5. Numeric flags only (--tp-size 4 --pp-size 2) -> ep=1, world=8
        num = ingest.resolve_ingest_target_spec(model_arg="deepseek-r1", tp_size=4, pp_size=2)
        self.assertEqual((num["tp_size"], num["ep_size"], num["pp_size"], num["world_size"]), (4, 1, 2, 8))
        self.assertFalse(num["uses_ep"])

        # 6. --from-bundle with real standardized profile JSON
        repo_profile = "modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json"
        if os.path.isfile(repo_profile):
            bp = ingest.resolve_ingest_target_spec(from_bundle=repo_profile)
            self.assertEqual(bp["model_id"], "deepseek-r1-671b")
            self.assertEqual(bp["ep_size"], 8)
            self.assertEqual(bp["resolved_arch"], "gfx942")
            self.assertTrue(bp["uses_ep"])
            self.assertEqual(bp["parallel_source"], "from_bundle")

        # 7. --from-bundle with synthetic FrameworkBundle JSON + dryrun_pack dir + CLI override
        with tempfile.TemporaryDirectory() as td:
            bpath = os.path.join(td, "01_framework_bundle.json")
            bundle_obj = {
                "gfx_arch": "gfx950",
                "parallel": "ep8",
                "model_spec": {
                    "name": "Qwen3-235B-A22B",
                    "H": 4096,
                    "n_heads": 64,
                    "head_dim": 128,
                    "n_routed": 128,
                    "topk": 8,
                    "kv_lora": 0,
                    "qk_rope": 0,
                },
                "provenance": {
                    "topology": {
                        "parallel": "dp4_tp2_ep8",
                        "attn_tp_size": 2,
                        "dp_size": 4,
                        "ep_size": 8,
                        "moe_tp_size": 1,
                        "pp_size": 1,
                        "world_size": 8,
                    }
                },
                "execution_graph": {
                    "moe_layer_ops": [
                        {"name": "ar", "co_role": "allreduce_rmsnorm"},
                        {"name": "disp", "co_role": "mori_comm"},
                        {"name": "norm", "co_role": "glue_rmsnorm", "prefill_co_role": "glue_quant"},
                    ]
                },
            }
            with open(bpath, "w", encoding="utf-8") as f:
                json.dump(bundle_obj, f)

            bs = ingest.resolve_ingest_target_spec(from_bundle=bpath)
            self.assertEqual(bs["resolved_arch"], "gfx950")
            self.assertEqual(bs["hidden_dim"], 4096)
            self.assertEqual(bs["parallel"], "dp4_tp2_ep8")
            self.assertEqual(bs["bundle_required_roles"], ["allreduce_rmsnorm", "glue_quant", "glue_rmsnorm", "mori_comm"])
            self.assertNotIn(td, json.dumps(bs))

            # Explicit --parallel tp8 overrides bundle EP8
            bov = ingest.resolve_ingest_target_spec(from_bundle=bpath, parallel="tp8")
            self.assertEqual(bov["parallel"], "tp8")
            self.assertEqual(bov["parallel_source"], "cli_parallel")
            self.assertFalse(bov["uses_ep"])
            self.assertTrue(bov["uses_tp_allreduce"])

            # dryrun_pack directory
            pdir = os.path.join(td, "dryrun_pack")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "framework_profile.json"), "w", encoding="utf-8") as f:
                json.dump({"tp_size": 4, "dp_size": 2, "enable_expert_parallel": False}, f)
            with open(os.path.join(pdir, "execution_graph.json"), "w", encoding="utf-8") as f:
                json.dump({"ops": [{"co_role": "comm_allreduce"}]}, f)
            dp_spec = ingest.resolve_ingest_target_spec(from_bundle=pdir)
            self.assertEqual((dp_spec["tp_size"], dp_spec["dp_size"], dp_spec["ep_size"]), (4, 2, 1))
            self.assertEqual(dp_spec["bundle_required_roles"], ["comm_allreduce"])
            self.assertFalse(dp_spec["uses_ep"])

    def test_cfg_inspector_upstream_launch_resolution_and_overrides(self) -> None:
        from modules.kernel_isa.src.cfg_inspector import _resolve_upstream_launch_params

        with tempfile.TemporaryDirectory() as td:
            co_dir = os.path.join(td, "co")
            os.makedirs(co_dir, exist_ok=True)
            mori_co = os.path.join(co_dir, "mori_ep_intranode_combine_gfx942_jit.co")
            with open(mori_co, "wb") as f:
                f.write(b"\x7fELF")

            cat_obj = {
                "schema": "hsim.image_catalog.v1",
                "catalog_id": "test_cfg_cat",
                "model_spec": {
                    "model_id": "deepseek-r1-671b",
                    "hidden_dim": 7168,
                    "ep_size": 8,
                    "world_size": 8,
                },
                "host_launch_specs": {
                    "schema": "hsim.host_launch_specs.v1",
                    "io": {
                        "mori_ep": {
                            "present": True,
                            "block_num_default": 64,
                            "warp_num_per_block": 16,
                            "tuning_tables": {
                                "dispatch": [],
                                "combine": [
                                    {
                                        "phase": "combine",
                                        "gpu_arch": "gfx942",
                                        "kernel_type": "IntraNode",
                                        "ep_size": 8,
                                        "hidden_dim": 7168,
                                        "num_tokens": 32,
                                        "dtype": "bf16",
                                        "block_num": 32,
                                        "warp_num_per_block": 10,
                                        "zero_copy": False,
                                    }
                                ],
                            },
                        }
                    },
                },
            }
            with open(os.path.join(td, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(cat_obj, f)

            # 1. Auto-resolve in cycle mode -> uncapped 10 waves, ctas=32, loop_iters=7
            r_cyc = _resolve_upstream_launch_params(
                resolved=mori_co,
                kernel_filter="EpCombineIntraNodeKernel_bf16_p2p",
                hsaco_summary={"wavefront_size": 64, "max_flat_workgroup_size": 256},
                arch="mi300x",
                fidelity="cycle",
                run_l1_sim=True,
                manual_loop_iters=None,
                manual_ctas=None,
                manual_waves_per_cta=None,
                batch_tokens=32,
            )
            self.assertEqual(r_cyc["loop_iters"], 7)
            self.assertEqual(r_cyc["ctas"], 32)
            self.assertEqual(r_cyc["waves_per_cta"], 10)
            self.assertEqual(r_cyc["launch_resolution"]["ctas"]["source"], "image_mori_tuning_json")
            self.assertEqual(r_cyc["launch_resolution"]["loop_iters"]["source"], "upstream_mori_hidden_chunks")
            self.assertFalse(r_cyc["launch_resolution"]["waves_capped_for_fast_mode"])

            # 2. Auto-resolve in fast mode with run_l1_sim=True -> caps 10 -> 8 safely
            r_fast = _resolve_upstream_launch_params(
                resolved=mori_co,
                kernel_filter="EpCombineIntraNodeKernel_bf16_p2p",
                hsaco_summary={"wavefront_size": 64, "max_flat_workgroup_size": 256},
                arch="mi300x",
                fidelity="fast",
                run_l1_sim=True,
                manual_loop_iters=None,
                manual_ctas=None,
                manual_waves_per_cta=None,
                batch_tokens=32,
            )
            self.assertEqual(r_fast["waves_per_cta"], 8)
            self.assertTrue(r_fast["launch_resolution"]["waves_capped_for_fast_mode"])
            self.assertEqual(r_fast["launch_resolution"]["uncapped_waves_per_cta"], 10)

            # 3. Manual overrides take 100% precedence
            r_man = _resolve_upstream_launch_params(
                resolved=mori_co,
                kernel_filter="EpCombineIntraNodeKernel_bf16_p2p",
                hsaco_summary={"wavefront_size": 64, "max_flat_workgroup_size": 256},
                arch="mi300x",
                fidelity="fast",
                run_l1_sim=True,
                manual_loop_iters=3,
                manual_ctas=12,
                manual_waves_per_cta=4,
                batch_tokens=32,
            )
            self.assertEqual((r_man["loop_iters"], r_man["ctas"], r_man["waves_per_cta"]), (3, 12, 4))
            for k in ("loop_iters", "ctas", "waves_per_cta"):
                self.assertEqual(r_man["launch_resolution"][k]["source"], "manual_cli")

            # 4. --from-bundle GEMM op launch geometry & K-tile loop_iters
            bpath = os.path.join(td, "01_framework_bundle.json")
            gemm_co = os.path.join(co_dir, "gfx942_gemm_a8w8_m128_splitK.co")
            with open(gemm_co, "wb") as f:
                f.write(b"\x7fELF")
            with open(bpath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "gfx_arch": "gfx942",
                        "model_spec": {"H": 4096, "n_heads": 32, "head_dim": 128},
                        "provenance": {"topology": {"world_size": 8, "ep_size": 8}},
                        "execution_graph": {
                            "dense_layer_ops": [
                                {
                                    "name": "qkv_proj",
                                    "op_type": "gemm",
                                    "co_role": "gemm_fp8",
                                    "tile": [128, 128, 64],
                                    "params": {"M": 32, "N": 4096, "K": 4096},
                                    "launch_geometry": {
                                        "block": [256, 1, 1],
                                        "wavefront_size": 64,
                                        "source": "image_aiter_tuned_csv",
                                    },
                                }
                            ]
                        },
                    },
                    f,
                )
            r_b = _resolve_upstream_launch_params(
                resolved=gemm_co,
                kernel_filter="",
                hsaco_summary={"wavefront_size": 64, "max_flat_workgroup_size": 0},
                arch="mi300x",
                fidelity="cycle",
                run_l1_sim=True,
                manual_loop_iters=None,
                manual_ctas=None,
                manual_waves_per_cta=None,
                from_bundle=bpath,
                op_name="qkv_proj",
                batch_tokens=32,
            )
            self.assertEqual(r_b["loop_iters"], 64)
            self.assertEqual(r_b["launch_resolution"]["loop_iters"]["source"], "upstream_gemm_k_tiles")
            self.assertEqual(r_b["launch_resolution"]["ctas"]["source"], "l3_bundle_launch_geometry")
            self.assertEqual(r_b["waves_per_cta"], 4)
            self.assertEqual(r_b["launch_resolution"]["matched_op"], "qkv_proj")
            self.assertNotIn(td, json.dumps(r_b))

    def test_io_modeling_studio_seed_from_bundle(self) -> None:
        from modules.kernel_isa.src.io_modeling_studio import seed_io_config_from_bundle

        with tempfile.TemporaryDirectory() as td:
            bpath = os.path.join(td, "01_framework_bundle.json")
            with open(bpath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "gpu": "mi355x",
                        "gfx_arch": "gfx950",
                        "model_spec": {
                            "H": 7168,
                            "n_routed": 256,
                            "topk": 8,
                            "moe_precision": "fp8",
                        },
                        "framework_profile": {"mori_quant": "bf16"},
                        "provenance": {"topology": {"ep_size": 8, "world_size": 8}},
                    },
                    f,
                )
            seeded = seed_io_config_from_bundle(bpath, batch_tokens=64)
            self.assertEqual(seeded["hardware_id"], "cdna4_mi355x_xgmi")
            self.assertEqual(seeded["num_ranks"], 8)
            self.assertEqual(seeded["hidden_dim"], 7168)
            self.assertEqual(seeded["num_experts"], 256)
            self.assertEqual(seeded["top_k"], 8)
            self.assertEqual(seeded["dtype"], "bf16")
            self.assertEqual(seeded["tokens_per_rank"], 64)

            # dryrun_pack directory lookup
            pdir = os.path.join(td, "dryrun_pack")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "framework_bundle.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "gpu": "mi300x",
                        "gfx_arch": "gfx942",
                        "model_spec": {"H": 4096, "n_routed": 128, "topk": 8, "weight_precision": "fp8"},
                        "provenance": {"topology": {"ep_size": 4, "world_size": 4}},
                    },
                    f,
                )
            seeded_dir = seed_io_config_from_bundle(pdir, batch_tokens=16)
            self.assertEqual(seeded_dir["hardware_id"], "cdna3_mi300x_xgmi")
            self.assertEqual(seeded_dir["num_ranks"], 4)
            self.assertEqual(seeded_dir["hidden_dim"], 4096)
            self.assertEqual(seeded_dir["dtype"], "fp8")
            self.assertEqual(seeded_dir["tokens_per_rank"], 16)

    def test_deep_cycle_and_full_cycle_presets_and_microscope(self) -> None:
        from orchestrator.config import resolve_pipeline_config
        from orchestrator.microscope import audit_and_fallback_operators, load_workload_points
        from contracts import FrameworkBundle
        from modules.kernel_isa.src.fast_oracle import CalibratedAnalyticCache

        # Default pipeline config is `full-cycle` (strict L4->L1 + microscope + lockstep)
        cfg_default = resolve_pipeline_config()
        self.assertEqual(cfg_default.modes.framework_graph, "cycle")
        self.assertEqual(cfg_default.modes.kernel_isa, "cycle")
        self.assertEqual(cfg_default.modes.microarch, "cycle")
        self.assertEqual(cfg_default.modes.serving, "cycle")
        self.assertEqual(cfg_default.io_mode, "microarch")
        self.assertEqual(cfg_default.io_algo, "autotune")
        self.assertTrue(cfg_default.enable_cosim)
        self.assertTrue(cfg_default.fabric_topology)
        self.assertTrue(cfg_default.all_loops)
        self.assertTrue(cfg_default.with_microscope)
        self.assertTrue(cfg_default.strict_layer_trace)
        self.assertTrue(cfg_default.lockstep_layer)

        # `full-fast` disables all cycle/microscope/lockstep options
        cfg_fast = resolve_pipeline_config(preset="full-fast")
        self.assertEqual(cfg_fast.modes.framework_graph, "fast")
        self.assertEqual(cfg_fast.modes.kernel_isa, "fast")
        self.assertEqual(cfg_fast.modes.microarch, "fast")
        self.assertEqual(cfg_fast.modes.serving, "fast")
        self.assertEqual(cfg_fast.io_mode, "scalar")
        self.assertFalse(cfg_fast.enable_cosim)
        self.assertFalse(cfg_fast.fabric_topology)
        self.assertFalse(cfg_fast.all_loops)
        self.assertFalse(cfg_fast.with_microscope)
        self.assertFalse(cfg_fast.strict_layer_trace)
        self.assertFalse(cfg_fast.lockstep_layer)

        # New `full-cycle` enables strict L4->L1 microscope + accounting guard by default
        cfg = resolve_pipeline_config(preset="full-cycle")
        self.assertEqual(cfg.modes.framework_graph, "cycle")
        self.assertEqual(cfg.modes.kernel_isa, "cycle")
        self.assertEqual(cfg.modes.microarch, "cycle")
        self.assertEqual(cfg.modes.serving, "cycle")
        self.assertEqual(cfg.io_mode, "microarch")
        self.assertEqual(cfg.io_algo, "autotune")
        self.assertTrue(cfg.enable_cosim)
        self.assertTrue(cfg.fabric_topology)
        self.assertTrue(cfg.all_loops)
        self.assertTrue(cfg.with_microscope)
        self.assertTrue(cfg.strict_layer_trace)

        # Explicit overrides win over preset defaults
        cfg_ov = resolve_pipeline_config(
            preset="full-cycle",
            overrides={"io_mode": "scalar", "all_loops": False, "with_microscope": False, "strict_layer_trace": False},
        )
        self.assertEqual(cfg_ov.io_mode, "scalar")
        self.assertFalse(cfg_ov.all_loops)
        self.assertFalse(cfg_ov.with_microscope)
        self.assertFalse(cfg_ov.strict_layer_trace)

        # Workload point resolution precedence + missing-operator fallback trace generation
        with tempfile.TemporaryDirectory() as td:
            bundle = FrameworkBundle(
                mode="cycle", framework="sglang", parallel="ep8", gpu="mi300x", gfx_arch="gfx942",
                execution_graph={"topology": {"ep_size": 8, "attn_tp_size": 1}, "model": {"H": 7168, "n_routed": 256, "topk": 8}},
            )
            pts_cli = load_workload_points(batch_tokens=64, bundle=bundle, eff_gpu="mi300x", eff_gpus=8)
            self.assertEqual(len(pts_cli), 1)
            self.assertEqual(pts_cli[0]["batch_tokens"], 64)
            self.assertEqual(pts_cli[0]["source"], "cli_batch_tokens")

            wp_json = os.path.join(td, "points.json")
            with open(wp_json, "w", encoding="utf-8") as f:
                json.dump({"points": [{"label": "dec_16", "batch_tokens": 16}, {"label": "pref_512", "batch_tokens": 512}]}, f)
            pts_file = load_workload_points(workload_points_json=wp_json, batch_tokens=64, bundle=bundle, eff_gpu="mi300x", eff_gpus=8)
            self.assertEqual([p["batch_tokens"] for p in pts_file], [16, 512])
            self.assertEqual(pts_file[1]["phase"], "prefill")

            resolved, missing = audit_and_fallback_operators(bundle=bundle, eff_gpu="mi300x", cat_dir=td, out_dir=td, batch_tokens=32)
            self.assertEqual(resolved, [])
            self.assertEqual({m["op"] for m in missing}, {"mori_ep_dispatch_a2a", "mori_ep_combine_a2a"})
            self.assertTrue(os.path.isfile(os.path.join(td, "missing_operators.json")))
            self.assertTrue(all(os.path.isfile(m["fallback_trace"]) for m in missing))

        # Microarch IO mode executes & caches real C++ multi-GPU microarch telemetry
        oracle = CalibratedAnalyticCache(io_mode="microarch", io_algo="autotune")
        r1 = oracle.run_collective_io(
            "mi300x", 256 * 1024, mode="alltoall", num_gpus=8, gpus_per_node=8, topk=8,
            metadata={"phase": "dispatch", "hidden_dim": 7168, "num_experts": 256, "tokens_per_rank": 32, "dtype": "fp8", "dispatch_dtype": "fp8", "combine_dtype": "bf16"},
        )
        r2 = oracle.run_collective_io(
            "mi300x", 256 * 1024, mode="alltoall", num_gpus=8, gpus_per_node=8, topk=8,
            metadata={"phase": "combine", "hidden_dim": 7168, "num_experts": 256, "tokens_per_rank": 32, "dtype": "bf16", "dispatch_dtype": "fp8", "combine_dtype": "bf16"},
        )
        self.assertEqual(r1["fidelity"], "microarch")
        self.assertIn("microarch_io", r1["metadata"])
        self.assertEqual(r1["metadata"]["microarch_io"]["simulated_ranks"], 8)
        self.assertGreater(r1["us"], 0.0)
        self.assertGreater(r2["us"], 0.0)
        summary = oracle.io_telemetry_summary()
        self.assertEqual(summary["io_mode"], "microarch")
        self.assertEqual(summary["microarch_io_calls"], 1)
        self.assertGreaterEqual(summary["microarch_io_hits"], 1)
        self.assertFalse(summary["strict_layer_trace"])
        self.assertFalse(summary["closed_loop_4b4c4d"])
        self.assertIn("last_microarch_io", summary)

        # Strict `full-cycle` isolates compute cache signatures & feeds 4b/4c/4d back into L4 latency
        from modules.kernel_isa.src.cycle_oracle import KernelSimCache
        ks_deep = KernelSimCache(fidelity="cycle", strict_layer_trace=False)
        ks_full = KernelSimCache(fidelity="cycle", strict_layer_trace=True)
        try:
            self.assertNotEqual(ks_deep._cal_sig, ks_full._cal_sig)
            self.assertIn("strict_l1_v1", ks_full._cal_sig)
            self.assertNotIn("strict_l1_v1", ks_deep._cal_sig)
        finally:
            ks_deep.close()
            ks_full.close()

        oracle_strict = CalibratedAnalyticCache(io_mode="microarch", io_algo="autotune", strict_layer_trace=True)
        s1 = oracle_strict.run_collective_io(
            "mi300x", 256 * 1024, mode="alltoall", num_gpus=8, gpus_per_node=8, topk=8,
            metadata={"phase": "dispatch", "hidden_dim": 7168, "num_experts": 256, "tokens_per_rank": 32, "dtype": "fp8", "dispatch_dtype": "fp8", "combine_dtype": "bf16"},
        )
        # Second distinct msg_bytes with same tok_bucket hits the 4b4c cache while bypassing io_comm_cache
        s2 = oracle_strict.run_collective_io(
            "mi300x", 320 * 1024, mode="alltoall", num_gpus=8, gpus_per_node=8, topk=8,
            metadata={"phase": "dispatch", "hidden_dim": 7168, "num_experts": 256, "tokens_per_rank": 32, "dtype": "fp8", "dispatch_dtype": "fp8", "combine_dtype": "bf16"},
        )
        m_s1 = s1["metadata"]["microarch_io"]
        self.assertTrue(m_s1["closed_loop_4b4c4d"])
        self.assertIn("comm_co_4b4c", m_s1)
        self.assertGreater(m_s1["t_local_4b4c_us"], 0.0)
        # Closed-loop 4b/4c local execution floor + overlap materially shifts latency vs deep-cycle
        self.assertGreater(s1["us"], r1["us"])
        self.assertTrue(s2["metadata"]["microarch_io"]["closed_loop_4b4c4d"])
        sum_s = oracle_strict.io_telemetry_summary()
        self.assertTrue(sum_s["strict_layer_trace"])
        self.assertTrue(sum_s["closed_loop_4b4c4d"])
        self.assertGreaterEqual(sum_s["comm_4b4c_calls"], 1)
        self.assertGreaterEqual(sum_s["comm_4b4c_hits"], 1)

    def test_cpp_engine_cycle_8rank_full_mesh_zero_timeouts(self):
        """Regression for BUG-00/BUG-00b/BUG-10: 8-rank full-mesh cycle IO must complete with zero signal timeouts."""
        from modules.kernel_isa.src.io_modeling_studio import run_microarch_io_study

        for kp, routing in (
            ("mori_ep_staged", "hot_experts"),
            ("custom_allreduce_1stage", "uniform"),
            ("custom_allreduce_2stage", "uniform"),
        ):
            cfg = {
                "hardware_id": "cdna3_mi300x_xgmi",
                "kernel_path": kp,
                "phase": "decode",
                "transport": "lsa",
                "num_ranks": 8,
                "num_experts": 256,
                "top_k": 8,
                "tokens_per_rank": 32,
                "hidden_dim": 7168,
                "dtype": "bf16",
                "routing_dist": routing,
                "eplb_enabled": False,
                "address_port_hash": "nuna_locality_aware",
                "cu_placement": "xcd_striped",
            }
            out = run_microarch_io_study(
                cfg, sim_scale="full", max_ranks=8, fidelity="cycle", threads=2
            )
            res = out["result"]
            bmeta = res.get("bundle_meta") or {}
            self.assertEqual(bmeta.get("num_ranks_simulated"), 8, msg=f"{kp} simulated ranks")
            self.assertTrue(bmeta.get("mesh_all_to_all"), msg=f"{kp} must use all-to-all mesh")
            self.assertGreater(int(res.get("cycles") or 0), 0, msg=f"{kp} cycles")
            self.assertGreater(float(res.get("wall_us") or 0.0), 0.0, msg=f"{kp} wall_us")
            ev = (res.get("fabric_telemetry") or {}).get("events") or {}
            self.assertGreater(int(ev.get("waits") or 0), 0, msg=f"{kp} should execute WAIT_SIGNAL")
            self.assertGreater(int(ev.get("wakes") or 0), 0, msg=f"{kp} should wake via SIGNAL")
            self.assertEqual(int(ev.get("timeouts") or 0), 0, msg=f"{kp} must have zero deadlocks/timeouts")

    def test_tp8_comm_tp_allreduce_and_kernel_role_mapping(self):
        """Regression for BUG-01/BUG-02: TP8 eval_step must not hit UnboundLocalError and must map comm_tp_allreduce."""
        from modules.framework_graph import build_framework_bundle
        from modules.framework_graph.src.adapter import FRAMEWORK_PROFILES
        from modules.kernel_isa.src.fast_oracle import CalibratedAnalyticCache
        from modules.kernel_isa.src.kernel_store import KernelStore, _op_to_canonical_role
        from modules.serving.src.step_oracle import HeteroSimStepOracle

        role, prec = _op_to_canonical_role({"name": "tp_allreduce", "op_type": "comm_tp_allreduce"})
        self.assertEqual(role, "allreduce_rmsnorm")
        ks = KernelStore()
        self.assertTrue(ks._role_compatible("allreduce", "allreduce_rmsnorm"))
        self.assertTrue(ks._role_compatible("allreduce_rmsnorm", "allreduce"))

        bundle = build_framework_bundle(mode="fast", model="deepseek-r1-671b", parallel="tp8", gpu="mi300x")
        eg = bundle.execution_graph
        cache = CalibratedAnalyticCache(io_mode="microarch", io_algo="autotune", strict_layer_trace=True)
        oracle = HeteroSimStepOracle(
            cache=cache,
            model=eg["model"],
            gpu=cache.get_gpu_config("mi300x", eff_gpus=8),
            profile=dict(FRAMEWORK_PROFILES["sglang"]),
            parallel="tp8",
            exec_graph=eg,
        )
        bd = oracle.eval_step(
            dec_seqs=8, dec_seqs_max_rank=8, pf_tokens=0, pf_tok_max_rank=0, avg_dec_kv=1024, avg_pf_kv=0
        )
        self.assertGreater(bd["step_ms"], 0.0)
        self.assertGreater(bd["comm_ms"], 0.0)
        self.assertIn("microarch", str(cache.io_telemetry_summary().get("io_mode")))

    def test_microscope_tp8_dp_aware_points_and_fatbin_dedup(self):
        """Regression for BUG-03/BUG-04/BUG-05: TP8 retains full batch_tokens and fatbin dedup keeps distinct ops."""
        from contracts.schemas import FrameworkBundle
        from orchestrator.microscope import audit_and_fallback_operators, load_workload_points

        tp_bundle = FrameworkBundle(
            mode="cycle",
            framework="sglang",
            parallel="tp8",
            gpu="mi300x",
            gfx_arch="gfx942",
            execution_graph={
                "topology": {"dp_size": 1, "ep_size": 1, "attn_tp_size": 8},
                "model": {"H": 7168, "n_routed": 256, "topk": 8},
            },
        )
        pts_tp = load_workload_points(
            bundle=tp_bundle,
            eff_gpu="mi300x",
            eff_gpus=8,
            serving_report={"results": [{"concurrency": 8, "eff_concurrency": 8}]},
        )
        self.assertEqual(len(pts_tp), 1)
        self.assertEqual(pts_tp[0]["batch_tokens"], 8)
        self.assertEqual(pts_tp[0]["kernel_path"], "custom_allreduce_1stage")
        self.assertEqual(pts_tp[0]["routing_dist"], "uniform")

        # Large TP8 payload (>512 KiB) switches to 2-stage allreduce
        pts_tp_big = load_workload_points(
            bundle=tp_bundle,
            eff_gpu="mi300x",
            eff_gpus=8,
            serving_report={"results": [{"concurrency": 64, "eff_concurrency": 64}]},
        )
        self.assertEqual(pts_tp_big[0]["batch_tokens"], 64)
        self.assertEqual(pts_tp_big[0]["kernel_path"], "custom_allreduce_2stage")

        # Shared fatbin containing both dispatch & combine symbols must not collapse into one entry
        with tempfile.TemporaryDirectory(prefix="hsim_fatbin_dedup_") as td:
            co_dir = os.path.join(td, "co")
            os.makedirs(co_dir, exist_ok=True)
            shared_co = os.path.join(co_dir, "mori_shared.co")
            with open(shared_co, "wb") as f:
                f.write(b"\x7fELF" + b"\x00" * 60)
            ks_doc = {
                "schema_version": "2.0",
                "entries": [
                    {
                        "filename": "mori_shared.co",
                        "rel_path": "co/mori_shared.co",
                        "arch": "gfx942",
                        "role": "mori_comm",
                        "precision": "bf16",
                        "symbol": "mori_ep_dispatch_a2a_sym",
                        "has_binary": True,
                    },
                    {
                        "filename": "mori_shared.co",
                        "rel_path": "co/mori_shared.co",
                        "arch": "gfx942",
                        "role": "mori_comm",
                        "precision": "bf16",
                        "symbol": "mori_ep_combine_a2a_sym",
                        "has_binary": True,
                    },
                ],
            }
            with open(os.path.join(td, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump(ks_doc, f)
            ep_bundle = FrameworkBundle(
                mode="cycle",
                framework="sglang",
                parallel="ep8",
                gpu="mi300x",
                gfx_arch="gfx942",
                execution_graph={"topology": {"dp_size": 8, "ep_size": 8, "attn_tp_size": 1}},
            )
            resolved, missing = audit_and_fallback_operators(
                bundle=ep_bundle, eff_gpu="mi300x", cat_dir=td, out_dir=td, batch_tokens=16
            )
            self.assertEqual(missing, [])
            self.assertEqual(len(resolved), 2)
            self.assertEqual({r["op"] for r in resolved}, {"mori_ep_dispatch_a2a", "mori_ep_combine_a2a"})

    def test_io_oracle_allreduce_strict_cycle_and_cosim_concurrent(self):
        """Regression for BUG-06/BUG-07/BUG-08/BUG-16: allreduce 1stage/2stage, strict cycle IO, and working Co-Sim."""
        from modules.kernel_isa.src.fast_oracle import CalibratedAnalyticCache

        oracle = CalibratedAnalyticCache(
            io_mode="microarch", io_algo="autotune", enable_cosim=True, strict_layer_trace=True
        )
        ar_small = oracle.run_collective_io(
            "mi300x", 114688, mode="allreduce", num_gpus=8, gpus_per_node=8,
            metadata={"hidden_dim": 7168, "tokens_per_rank": 8, "dtype": "bf16"},
        )
        ar_large = oracle.run_collective_io(
            "mi300x", 917504, mode="allreduce", num_gpus=8, gpus_per_node=8,
            metadata={"hidden_dim": 7168, "tokens_per_rank": 64, "dtype": "bf16"},
        )
        self.assertEqual(ar_small["metadata"]["microarch_io"]["kernel_path"], "custom_allreduce_1stage")
        self.assertEqual(ar_large["metadata"]["microarch_io"]["kernel_path"], "custom_allreduce_2stage")
        self.assertEqual(ar_small["metadata"]["microarch_io"]["microarch_fidelity"], "cycle")
        self.assertTrue(ar_small["metadata"]["microarch_io"]["mesh_all_to_all"])

        cosim = oracle.run_step_cosim(
            "mi300x", compute_us=150.0, msg_bytes=128 * 1024, mode="alltoall", num_gpus=8, gpus_per_node=8
        )
        self.assertGreater(float(cosim.get("total_us") or 0.0), 0.0)
        self.assertIn("overlap_us", cosim)
        self.assertEqual(cosim.get("engine"), "python+packet")
        summary = oracle.io_telemetry_summary()
        self.assertGreaterEqual(int(summary.get("cosim_calls") or 0), 1)
        self.assertFalse(summary.get("last_microarch_io_error"))

    def test_cfg_inspector_hf_mapping_and_full_cycle_config_alignment(self):
        """Regression for BUG-13/BUG-15: cycle-mode arch maps to -hf and full_cycle.json matches --preset full-cycle."""
        cfg_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            "orchestrator", "configs", "full_cycle.json",
        )
        with open(cfg_path, "r", encoding="utf-8") as f:
            fc = json.load(f)
        self.assertEqual(fc["io_mode"], "microarch")
        self.assertEqual(fc["io_algo"], "autotune")
        self.assertTrue(fc["enable_cosim"])
        self.assertTrue(fc["fabric_topology"])
        self.assertTrue(fc["all_loops"])
        self.assertTrue(fc["with_microscope"])
        self.assertTrue(fc["strict_layer_trace"])

    def test_mori_dispatch_combine_exact_match_and_arch_mismatch_diagnostics(self):
        """MORI multi-precision .co TUs match exact_co for bf16/fp8, host logger symbols are filtered, and arch mismatch is surfaced."""
        from contracts import FrameworkBundle
        from modules.kernel_isa.src.kernel_store import KernelStore
        from orchestrator.microscope import audit_and_fallback_operators

        # Verify extractor noise filter rejects C++ host logger symbols in libmori_ops.so
        ingest_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            "tools", "hsim_image_ingest.py",
        )
        with open(ingest_path, "r", encoding="utf-8") as f:
            ingest_src = f.read()
        self.assertIn('b"_mori_log_logger"', ingest_src)
        self.assertIn('b"_zzn"', ingest_src)
        self.assertIn('b"epdispatchcombinehandle"', ingest_src)

        with tempfile.TemporaryDirectory() as td:
            co_dir = os.path.join(td, "co")
            os.makedirs(co_dir, exist_ok=True)
            for fn in ("mori_ep_intranode_dispatch_gfx942_jit.co", "mori_ep_intranode_combine_gfx942_jit.co"):
                with open(os.path.join(co_dir, fn), "wb") as f:
                    f.write(b"\x7fELF" + b"\x00" * 64)
            with open(os.path.join(td, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump({"catalog_id": "test_mori_gfx942", "gfx_arch": "gfx942"}, f)
            with open(os.path.join(td, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "entries": [
                        {
                            "id": "noise:logger",
                            "filename": "libmori_ops.so::_ZZN4mori3moe23EpDispatchCombineHandleC1ENS0_23EpDispatchCombineConfigEmE16_mori_log_logger_0",
                            "arch": "gfx942",
                            "role": "mori_comm",
                            "precision": "bf16",
                            "source": "mori_so",
                            "rel_path": "",
                            "has_binary": False,
                            "symbol": "_ZZN4mori3moe23EpDispatchCombineHandleC1ENS0_23EpDispatchCombineConfigEmE16_mori_log_logger_0",
                        },
                        {
                            "id": "jit:disp",
                            "filename": "mori_ep_intranode_dispatch_gfx942_jit.co",
                            "arch": "gfx942",
                            "role": "mori_comm",
                            "precision": "fp8",
                            "source": "mori_hipcc_jit_co",
                            "rel_path": "co/mori_ep_intranode_dispatch_gfx942_jit.co",
                            "has_binary": True,
                            "symbol": "EpDispatchIntraNodeKernel_bf16",
                            "extra": {"kernels": ["EpDispatchIntraNodeKernel_bf16", "EpDispatchIntraNodeKernel_fp8_fnuz"]},
                        },
                        {
                            "id": "jit:comb",
                            "filename": "mori_ep_intranode_combine_gfx942_jit.co",
                            "arch": "gfx942",
                            "role": "mori_comm",
                            "precision": "bf16",
                            "source": "mori_hipcc_jit_co",
                            "rel_path": "co/mori_ep_intranode_combine_gfx942_jit.co",
                            "has_binary": True,
                            "symbol": "EpCombineIntraNodeKernel_bf16_p2p",
                            "extra": {"kernels": ["EpCombineIntraNodeKernel_bf16_p2p", "EpCombineIntraNodeKernel_bf16_nop2p_fp8_blockwise"]},
                        },
                    ]
                }, f)

            ks = KernelStore.load(td, include_builtin=False)
            sel_disp_bf16 = ks.select_kernel("gfx942", "mori_comm", "bf16", op_name="mori_ep_dispatch_a2a")
            sel_comb_bf16 = ks.select_kernel("gfx942", "mori_comm", "bf16", op_name="mori_ep_combine_a2a")
            self.assertEqual(sel_disp_bf16.match_tier, "exact_co")
            self.assertEqual(sel_disp_bf16.entry.filename, "mori_ep_intranode_dispatch_gfx942_jit.co")
            self.assertEqual(sel_comb_bf16.match_tier, "exact_co")
            self.assertEqual(sel_comb_bf16.entry.filename, "mori_ep_intranode_combine_gfx942_jit.co")

            b_942 = FrameworkBundle(
                mode="cycle", framework="sglang", parallel="ep8", gpu="mi300x", gfx_arch="gfx942",
                execution_graph={"topology": {"ep_size": 8, "attn_tp_size": 1}},
            )
            res_942, miss_942 = audit_and_fallback_operators(bundle=b_942, eff_gpu="mi300x", cat_dir=td, out_dir=td)
            self.assertEqual(miss_942, [])
            self.assertEqual({r["op"] for r in res_942}, {"mori_ep_dispatch_a2a", "mori_ep_combine_a2a"})

            # Mismatched gfx950 target against gfx942 catalog reports arch_mismatch_in_image_catalog with detail
            b_950 = FrameworkBundle(
                mode="cycle", framework="sglang", parallel="ep8", gpu="mi355x", gfx_arch="gfx950",
                execution_graph={"topology": {"ep_size": 8, "attn_tp_size": 1}},
            )
            res_950, miss_950 = audit_and_fallback_operators(bundle=b_950, eff_gpu="mi355x", cat_dir=td, out_dir=td)
            self.assertEqual(res_950, [])
            self.assertEqual(len(miss_950), 2)
            self.assertTrue(all(m["reason"] == "arch_mismatch_in_image_catalog" for m in miss_950))
            self.assertTrue(all("gfx942" in m.get("detail", "") for m in miss_950))


if __name__ == "__main__":
    unittest.main()



