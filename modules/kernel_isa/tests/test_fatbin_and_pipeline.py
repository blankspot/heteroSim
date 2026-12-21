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


if __name__ == "__main__":
    unittest.main()
