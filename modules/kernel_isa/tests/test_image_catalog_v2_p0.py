"""
Round 3 P0 tests for `image_catalog v2`, `safe_catalog_unpack`, `hsaco_meta`,
`atomic_if_supported`, `REGION` domain -> `vc=bulk`, `SDMA` `sdma_src` local
contention, and `build_region_headers()`.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SIM_BIN = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")


def _make_tar_with_members(tar_path: str, members: list[tuple[str, bytes, str]]) -> None:
    """Create a tar.gz with (arcname, payload, kind) where kind in {'file', 'symlink'}."""
    with tarfile.open(tar_path, "w:gz") as tf:
        for arcname, payload, kind in members:
            ti = tarfile.TarInfo(name=arcname)
            if kind == "symlink":
                ti.type = tarfile.SYMTYPE
                ti.linkname = payload.decode("utf-8")
                ti.size = 0
                tf.addfile(ti)
            else:
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))


def _run_sim(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [SIM_BIN] + args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _parse_cycles(stdout: str) -> int:
    m = re.search(r"cycles[=:\s]+(\d+)", stdout)
    if m:
        return int(m.group(1))
    m2 = re.search(r"Total cycles\s*:\s*(\d+)", stdout)
    if m2:
        return int(m2.group(1))
    raise AssertionError(f"Could not parse cycles from stdout:\n{stdout[-800:]}")


class TestImageCatalogV2P0(unittest.TestCase):
    def test_01_safe_catalog_unpack_allow_and_reject(self) -> None:
        from tools.safe_catalog_unpack import UnsafeArchiveError, safe_extract_archive

        with tempfile.TemporaryDirectory() as tmp:
            # Allowed: .htrb and dryrun/sglang_srt_src.tar.gz + image_catalog.json (v2)
            good_tar = os.path.join(tmp, "good_v2.tar.gz")
            cat_bytes = json.dumps({
                "schema": "hsim.image_catalog.v2",
                "compat_schemas": ["hsim.image_catalog.v1"],
                "catalog_id": "test_v2",
                "gfx_arch": "gfx942",
            }).encode("utf-8")
            _make_tar_with_members(good_tar, [
                ("image_catalog.json", cat_bytes, "file"),
                ("co/sample.htrb", b"HTRB\x01\x00\x00\x00", "file"),
                ("dryrun/sglang_srt_src.tar.gz", b"\x1f\x8b\x08\x00fakegz", "file"),
                ("dryrun/unified_probe_raw/unified_cpp.jsonl", b'{"event":"hipLaunchKernel","kernel":"k0"}\n', "file"),
            ])
            dest_ok = os.path.join(tmp, "ok")
            extracted = safe_extract_archive(good_tar, dest_ok)
            self.assertGreaterEqual(len(extracted), 4)
            self.assertTrue(os.path.isfile(os.path.join(dest_ok, "co", "sample.htrb")))
            self.assertTrue(os.path.isfile(os.path.join(dest_ok, "dryrun", "sglang_srt_src.tar.gz")))
            self.assertTrue(os.path.isfile(os.path.join(dest_ok, "dryrun", "unified_probe_raw", "unified_cpp.jsonl")))

            # Rejected cases: .., absolute path, symlink, .sh, .so, .py, .gz outside dryrun/
            bad_cases = [
                ("dotdot", [("../escape.json", b"{}", "file")]),
                ("abs", [("/etc/passwd.json", b"{}", "file")]),
                ("symlink", [("co/link.co", b"/tmp/target", "symlink")]),
                ("shell", [("run.sh", b"#!/bin/sh\n", "file")]),
                ("python", [("dryrun/probe.py", b"print(1)\n", "file")]),
                ("shared_obj", [("co/evil.so", b"\x7fELF", "file")]),
                ("gz_outside_dryrun", [("co/archive.tar.gz", b"\x1f\x8b", "file")]),
            ]
            for label, members in bad_cases:
                with self.subTest(case=label):
                    bad_tar = os.path.join(tmp, f"bad_{label}.tar.gz")
                    _make_tar_with_members(bad_tar, members)
                    with self.assertRaises(UnsafeArchiveError):
                        safe_extract_archive(bad_tar, os.path.join(tmp, f"out_{label}"))

    def test_02_kernel_store_loads_v2_and_v1_with_disclosure(self) -> None:
        from modules.kernel_isa.src.kernel_store import CATALOG_SCHEMA, KernelStore

        with tempfile.TemporaryDirectory() as tmp:
            v2_dir = os.path.join(tmp, "cat_v2")
            os.makedirs(v2_dir, exist_ok=True)
            v2_cat = {
                "schema": "hsim.image_catalog.v2",
                "compat_schemas": [CATALOG_SCHEMA],
                "catalog_id": "unit_v2",
                "gfx_arch": "gfx942",
                "memory_topology": {
                    "gpu_shift": 40,
                    "regions": [
                        {"region_id": "weights", "base": "0x0100000000", "size": "0x0100000000", "domain": "local"},
                        {"region_id": "rdma_mr", "base": "0x0c00000000", "size": "0x0100000000", "domain": "rdma"},
                    ],
                },
                "comm_micro_mechanisms": {
                    "sdma": {"enabled_default": True, "min_bytes_threshold": 16384},
                },
                "stream_event_graph": {
                    "schema": "hsim.stream_event_graph.v1",
                    "streams": [{"name": "main", "priority": 0}],
                    "nodes": [],
                },
                "memory_patterns": {
                    "entries": [{"kernel_id": "fmoe_s1", "global_load_pattern": "gather(16)"}],
                },
                "graph_capture_and_jit": {
                    "capture_buckets": [1, 2, 4, 8, 16],
                },
            }
            with open(os.path.join(v2_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(v2_cat, f)
            with open(os.path.join(v2_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": "hsim.kernel_store.v1", "entries": []}, f)

            ks_v2 = KernelStore.load(v2_dir, include_builtin=False)
            self.assertEqual(len(ks_v2.lookup_memory_regions()), 2)
            self.assertEqual(ks_v2.lookup_comm_micro_mechanisms()["sdma"]["min_bytes_threshold"], 16384)
            self.assertEqual(ks_v2.lookup_stream_event_graph()["streams"][0]["name"], "main")
            self.assertEqual(ks_v2.lookup_kernel_memory_pattern("fmoe_s1")["global_load_pattern"], "gather(16)")
            self.assertIsNone(ks_v2.lookup_kernel_memory_pattern("nonexistent_kernel"))
            self.assertEqual(ks_v2.lookup_capture_buckets(), [1, 2, 4, 8, 16])

            # Backward-compatible v1 catalog load records a disclosure
            v1_dir = os.path.join(tmp, "cat_v1")
            os.makedirs(v1_dir, exist_ok=True)
            v1_cat = {
                "schema": CATALOG_SCHEMA,
                "catalog_id": "unit_v1",
                "gfx_arch": "gfx942",
            }
            with open(os.path.join(v1_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(v1_cat, f)
            with open(os.path.join(v1_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": "hsim.kernel_store.v1", "entries": []}, f)

            ks_v1 = KernelStore.load(v1_dir, include_builtin=False)
            self.assertEqual(ks_v1.lookup_memory_regions(), [])
            self.assertIsInstance(ks_v1.lookup_comm_micro_mechanisms(), dict)
            self.assertIsInstance(ks_v1.lookup_stream_event_graph(), dict)
            self.assertEqual(ks_v1.lookup_capture_buckets(), [])
            # Check disclosure was recorded on the store
            disc = (
                getattr(ks_v1, "compat_disclosures", None)
                or (
                    ks_v1.catalog_meta.get("extraction_disclosures")
                    if hasattr(ks_v1, "catalog_meta") and isinstance(ks_v1.catalog_meta, dict)
                    else None
                )
            )
            self.assertTrue(bool(disc), "Expected backward-compat v1 load to record a disclosure")

    def test_03_hsaco_meta_occupancy_and_wave_binding_groups(self) -> None:
        from modules.kernel_isa.src.hsaco_meta import (
            suggest_wave_binding_groups,
            theoretical_waves_per_cu,
        )

        # 64 KiB LDS per WG: gfx942 (64 KiB LDS/CU) => 1 WG => 4 waves; gfx950 (160 KiB) => 2 WGs => 8 waves
        occ_942 = theoretical_waves_per_cu(
            "gfx942", vgpr_count=64, sgpr_count=32, lds_bytes=65536,
            wavefront_size=64, max_flat_workgroup_size=256,
        )
        occ_950 = theoretical_waves_per_cu(
            "gfx950", vgpr_count=64, sgpr_count=32, lds_bytes=65536,
            wavefront_size=64, max_flat_workgroup_size=256,
        )
        w_942 = int(occ_942.get("waves_per_cu") or occ_942.get("theoretical_waves_per_cu") or 0)
        w_950 = int(occ_950.get("waves_per_cu") or occ_950.get("theoretical_waves_per_cu") or 0)
        self.assertEqual(w_942, 4)
        self.assertEqual(w_950, 8)
        self.assertEqual(occ_942.get("limiting_factor"), "lds")

        # 154 KiB LDS MegaMoE: fits on gfx950 (160 KiB) but exceeds gfx942 (64 KiB)
        mm_950 = theoretical_waves_per_cu(
            "gfx950", vgpr_count=128, sgpr_count=64, lds_bytes=154 * 1024,
            wavefront_size=64, max_flat_workgroup_size=256,
        )
        mm_w_950 = int(mm_950.get("waves_per_cu") or mm_950.get("theoretical_waves_per_cu") or 0)
        self.assertEqual(mm_w_950, 4)

        args = [
            {"name": "weight_ptr", "role": "weights"},
            {"name": "input_act", "role": "activations"},
            {"name": "symm_heap", "role": "symmetric_heap"},
            {"name": "kv_cache", "role": "kv_pool"},
            {"name": "weight_scale", "role": "scales"},
            {"name": "ring_buf", "role": "ring_buffer"},
            {"name": "rdma_mr", "role": "rdma_buffer"},
            {"name": "sync_flag", "role": "flag_region"},
        ]
        groups = suggest_wave_binding_groups(args)
        self.assertIsInstance(groups, dict)
        self.assertGreater(len(groups), 0)
        for k, v in groups.items():
            self.assertIsInstance(v, int, f"slot for {k} must be int")
            self.assertTrue(0 <= v <= 7, f"slot {v} for {k} out of range 0..7")
        # Ensure canonical fixed slot mapping for key roles
        self.assertEqual(groups.get("sync_flag"), 7)
        self.assertEqual(groups.get("symm_heap"), 2)

    def test_04_atomic_if_supported_and_contract_hooks(self) -> None:
        from modules.kernel_isa.src.comm_ir import (
            CommIrAnnotation,
            check_comm_ir_atomics,
            classify_comm_vc,
        )
        from modules.kernel_isa.src.execution_binding import (
            BindingContractError,
            atomic_if_supported,
            validate_binding_contract,
        )

        # Mirror hsim_model.h:473-482 exactly
        int_ops = ("add", "min", "max", "cas", "swap", "inc", "dec", "and", "or", "xor")
        for dt in ("i32", "i64"):
            for op in int_ops:
                res = atomic_if_supported(op, dt, arch="gfx942")
                self.assertTrue(res["supported"], f"{op} {dt} should be supported")
                self.assertEqual(res["fallback"], "none")

        self.assertTrue(atomic_if_supported("add", "f32")["supported"])
        for op in ("min", "max", "cas", "xor"):
            r = atomic_if_supported(op, "f32")
            self.assertFalse(r["supported"])
            self.assertTrue(bool(r["fallback"]))

        for dt in ("f16x2", "bf16x2"):
            self.assertTrue(atomic_if_supported("add", dt)["supported"])
            self.assertFalse(atomic_if_supported("min", dt)["supported"])

        for op in ("add", "min", "max"):
            self.assertTrue(atomic_if_supported(op, "f64")["supported"])
        for op in ("cas", "swap", "and", "or", "xor"):
            self.assertFalse(atomic_if_supported(op, "f64")["supported"])

        # Unsupported scalar f16/bf16
        self.assertFalse(atomic_if_supported("add", "f16")["supported"])
        self.assertFalse(atomic_if_supported("add", "bf16")["supported"])

        # validate_binding_contract hooks: atomic_if_supported, SDMA src, REGION overlap
        bad_lines = [
            "REGION 0x100000000 0x100000000 domain=local",
            "REGION 0x100000000 0x100000000 domain=rdma",
            "SDMA 0x0 0x800000000 4096 peer=1 vc=bulk",
            "ATOMIC 0x1000 1 sc1 op=min dtype=f32 scope=system signal=1",
        ]
        c = validate_binding_contract(bad_lines, strict=False)
        self.assertFalse(c.ok)
        self.assertFalse(c.checks["region_domain_consistency"])
        self.assertFalse(c.checks["sdma_src_explicit"])
        self.assertFalse(c.checks["atomic_if_supported"])
        self.assertGreaterEqual(len(c.warnings), 2)
        with self.assertRaises(BindingContractError):
            validate_binding_contract(bad_lines, strict=True)

        good_lines = [
            "REGION 0x100000000 0x100000000 domain=local",
            "REGION 0x800000000 0x400000000 domain=rdma",
            "SDMA 0x100000000 0x800000000 4096 peer=1 vc=bulk",
            "ATOMIC 0xfc0000000 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1",
        ]
        c_ok = validate_binding_contract(good_lines, strict=True)
        self.assertTrue(c_ok.ok)

        # comm_ir helpers
        self.assertEqual(classify_comm_vc(domain="rdma", transport="lsa", primitive="put"), "bulk")
        self.assertEqual(classify_comm_vc(domain="rdma", opcode="SDMA_ATOMIC"), "lat")
        self.assertEqual(classify_comm_vc(transport="sdma", primitive="put"), "bulk")
        self.assertEqual(classify_comm_vc(transport="sdma", primitive="put_signal", is_signal=True), "lat")
        ann_ok = CommIrAnnotation(
            block_id="BB0", op_index=0, opcode="ATOMIC", primitive="put_signal",
            buffer_id="flag_region", addr_class="sync_var", atomic_op="add", atomic_dtype="i32",
            vc="lat", sdma_src="",
        )
        ann_bad = CommIrAnnotation(
            block_id="BB1", op_index=1, opcode="ATOMIC", primitive="atomic_ret",
            buffer_id="flag_region", addr_class="sync_var", atomic_op="max", atomic_dtype="f32",
            vc="lat", sdma_src="",
        )
        chk = check_comm_ir_atomics([ann_ok, ann_bad])
        self.assertEqual(chk["checked"], 2)
        self.assertEqual(chk["supported"], 1)
        self.assertEqual(len(chk["unsupported"]), 1)
        self.assertFalse(chk["ok"])

    @unittest.skipUnless(os.path.isfile(SIM_BIN) and os.access(SIM_BIN, os.X_OK), "heterosim_cpu not built")
    def test_05_region_domain_rdma_auto_classifies_vc_bulk(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import write_lockstep_fabric_routes

        with tempfile.TemporaryDirectory() as tmp:
            topo_path = os.path.join(tmp, "routes.json")
            write_lockstep_fabric_routes(
                topo_path, gpu_arch="mi300x", num_gpus=2, gpus_per_node=2, qos_vc_isolation=True,
            )
            htr_path = os.path.join(tmp, "rdma_vc.htr")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write("HEADER schema_ver=2 arch=gfx942 gpus=2 grid=4 block=64 name=rdma_vc_test\n")
                f.write("REGION 0x0c00000000 0x0100000000 domain=rdma\n")
                for g in (0, 1):
                    peer = 1 - g
                    for u in range(2):
                        f.write(f"WG gpu={g} xcd=0 vgprs=32 sgprs=16 lds=0\n")
                        f.write("  WAVE\n")
                        for i in range(8):
                            off = 0x0c00000000 + (u * 8 + i) * 128
                            f.write(f"    ST 0x{off:x} 16 sc0 peer={peer}\n")
                        f.write("    WAITCNT 0 -1\n")
                        f.write("    EXIT\n")
                        f.write("  ENDWAVE\n")
                        f.write("ENDWG\n")

            proc = _run_sim([
                "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2", "--sym", "0",
                "--fidelity", "fast", "--no-cal", "--fabric-topology", topo_path,
                "--trace", htr_path,
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            out = proc.stdout
            m_dom = re.search(r"\[Domains\].*rdma=(\d+).*rdma_bytes=(\d+)", out)
            self.assertIsNotNone(m_dom, f"Expected [Domains] rdma=... line in output:\n{out}")
            self.assertGreater(int(m_dom.group(1)), 0)
            self.assertGreater(int(m_dom.group(2)), 0)
            m_qos = re.search(r"\[FabricQoS\]\s+isolation=\d+\s+vc0_queue_cycles=(\d+)\s+vc1_queue_cycles=(\d+)", out)
            self.assertIsNotNone(m_qos, f"Expected [FabricQoS] line confirming vc=bulk queueing:\n{out}")
            self.assertEqual(int(m_qos.group(1)), 0, f"RDMA ops should auto-classify to vc=bulk (vc1), got vc0={m_qos.group(1)}")
            self.assertGreater(int(m_qos.group(2)), 0, f"Expected vc1_queue_cycles > 0:\n{out}")

    @unittest.skipUnless(os.path.isfile(SIM_BIN) and os.access(SIM_BIN, os.X_OK), "heterosim_cpu not built")
    def test_06_sdma_explicit_src_vs_omitted_src_local_contention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def _write_sdma_trace(path: str, src_addr: str) -> None:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("HEADER schema_ver=2 arch=gfx942 gpus=2 grid=16 block=64 name=sdma_src_test\n")
                    f.write("REGION 0x0200000000 0x0200000000 domain=local\n")
                    f.write("REGION 0x0800000000 0x0400000000 domain=xgmi\n")
                    for u in range(4):
                        f.write(f"WG gpu=0 xcd=0 vgprs=32 sgprs=16 lds=0\n")
                        f.write("  WAVE\n")
                        for i in range(4):
                            dst = 0x0800000000 + (u * 4 + i) * 65536
                            f.write(f"    SDMA {src_addr} 0x{dst:x} 65536 peer=1 vc=bulk\n")
                        f.write("    SDMA_QUIET\n")
                        f.write("    EXIT\n")
                        f.write("  ENDWAVE\n")
                        f.write("ENDWG\n")
                    # Concurrent local memory-bound compute on the same XCD
                    for u in range(4):
                        f.write("WG gpu=0 xcd=0 vgprs=32 sgprs=16 lds=0\n")
                        f.write("  WAVE\n")
                        for i in range(16):
                            va = 0x0200000000 + (u * 64 + i) * 2048
                            f.write(f"    LD 0x{va:x} 4 0 -1 -1 nt\n")
                        f.write("    WAITCNT 0 -1\n")
                        f.write("    EXIT\n")
                        f.write("  ENDWAVE\n")
                        f.write("ENDWG\n")

            with_src = os.path.join(tmp, "sdma_with_src.htr")
            no_src = os.path.join(tmp, "sdma_no_src.htr")
            _write_sdma_trace(with_src, "0x0200000000")
            _write_sdma_trace(no_src, "0x0")

            p_with = _run_sim([
                "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2", "--sym", "0",
                "--fidelity", "cycle", "--no-cal", "--trace", with_src,
            ])
            p_no = _run_sim([
                "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2", "--sym", "0",
                "--fidelity", "cycle", "--no-cal", "--trace", no_src,
            ])
            self.assertEqual(p_with.returncode, 0, p_with.stderr or p_with.stdout)
            self.assertEqual(p_no.returncode, 0, p_no.stderr or p_no.stdout)

            m_with = re.search(r"\[SDMA\].*src_read_lines=(\d+)", p_with.stdout)
            m_no = re.search(r"\[SDMA\].*src_read_lines=(\d+)", p_no.stdout)
            self.assertIsNotNone(m_with, p_with.stdout)
            self.assertIsNotNone(m_no, p_no.stdout)
            self.assertGreater(int(m_with.group(1)), 0)
            self.assertEqual(int(m_no.group(1)), 0)

            cyc_with = _parse_cycles(p_with.stdout)
            cyc_no = _parse_cycles(p_no.stdout)
            self.assertNotEqual(
                cyc_with, cyc_no,
                f"Expected measurable cycle difference from SDMA src local contention: with={cyc_with} vs no={cyc_no}",
            )
            self.assertGreater(cyc_with, cyc_no)

    @unittest.skipUnless(os.path.isfile(SIM_BIN) and os.access(SIM_BIN, os.X_OK), "heterosim_cpu not built")
    def test_07_build_region_headers_accepted_by_heterosim_cpu(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import build_region_headers

        disclosures: list[dict] = []
        default_lines = build_region_headers(None, disclosures=disclosures)
        self.assertGreaterEqual(len(default_lines), 4)
        self.assertTrue(any("domain=local" in ln for ln in default_lines))
        self.assertTrue(any("domain=xgmi" in ln for ln in default_lines))
        self.assertEqual(len(disclosures), 1)
        self.assertEqual(disclosures[0]["code"], "l2.region_headers_canonical_default")

        # Lookup via KernelStore-compatible object
        class _FakeKS:
            def lookup_memory_regions(self) -> list[dict]:
                return [
                    {"base": "0x0100000000", "size": "0x0100000000", "domain": "local"},
                    {"base": "0x0c00000000", "size": "0x0100000000", "domain": "rdma", "gpu": 1},
                ]

        ks_disc: list[dict] = []
        ks_lines = build_region_headers(None, kernel_store=_FakeKS(), disclosures=ks_disc)
        self.assertEqual(len(ks_lines), 2)
        self.assertEqual(len(ks_disc), 0)
        self.assertIn("domain=rdma gpu=1", ks_lines[1])

        with tempfile.TemporaryDirectory() as tmp:
            htr_path = os.path.join(tmp, "regions_check.htr")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write("HEADER schema_ver=2 arch=gfx942 gpus=2 grid=1 block=64 name=region_hdr_ok\n")
                for ln in default_lines:
                    f.write(ln + "\n")
                f.write("WG gpu=0 xcd=0 vgprs=16 sgprs=16 lds=0\n")
                f.write("  WAVE\n")
                f.write("    LD 0x0200000000 1 0 -1 -1\n")
                f.write("    WAITCNT 0 -1\n")
                f.write("    EXIT\n")
                f.write("  ENDWAVE\n")
                f.write("ENDWG\n")
            proc = _run_sim([
                "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2", "--sym", "0",
                "--fidelity", "fast", "--no-cal", "--trace", htr_path,
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
            self.assertGreater(_parse_cycles(proc.stdout), 0)


if __name__ == "__main__":
    unittest.main()
