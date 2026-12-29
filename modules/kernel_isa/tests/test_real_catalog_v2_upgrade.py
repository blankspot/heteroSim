"""Tests for KernelStore v2 lookups and full SGLang image_catalog v2 upgrade."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.kernel_store import (
    CATALOG_SCHEMA,
    CATALOG_SCHEMA_V2,
    STORE_SCHEMA,
    KernelStore,
)
from tools.safe_catalog_unpack import install_or_merge_catalog

INGEST_SCRIPT = os.path.join(REPO_ROOT, "tools", "hsim_image_ingest.py")
REAL_CATALOG_DIR = os.path.join(
    REPO_ROOT,
    "runs",
    "image_catalogs",
    "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
)
REAL_SGLANG_SRC = os.path.join(REAL_CATALOG_DIR, "dryrun", "sglang_srt_src.tar.gz")

_FORBIDDEN_SUBSTRINGS = (
    "/home/" + "work01",
    "Anti" + "gravity",
)


def _assert_no_path_leaks(text: str, label: str = "payload") -> None:
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in text:
            raise AssertionError(f"Path leak detected ({bad!r}) in {label}")


class TestRealCatalogV2Upgrade(unittest.TestCase):
    def test_01_synthetic_rootfs_ingest_unpack_and_all_v2_domains(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_r9_synth_") as tmp:
            rootfs = os.path.join(tmp, "fake_sglang_rootfs")
            sgl_root = os.path.join(rootfs, "opt", "sglang", "python", "sglang", "srt")
            mori_dir = os.path.join(sgl_root, "layers", "moe", "token_dispatcher")
            runner_dir = os.path.join(sgl_root, "model_executor", "runner")
            models_dir = os.path.join(sgl_root, "models")
            os.makedirs(mori_dir, exist_ok=True)
            os.makedirs(runner_dir, exist_ok=True)
            os.makedirs(models_dir, exist_ok=True)

            with open(os.path.join(mori_dir, "moriep.py"), "w", encoding="utf-8") as f:
                f.write(
                    "class MoriEPDispatcher:\n"
                    "    num_blocks = 24\n"
                    "    warp_num_per_block = 8\n"
                    "    def dispatch(self, x):\n"
                    "        self._comm_stream = True\n"
                    "        return x\n"
                )

            with open(os.path.join(runner_dir, "cuda_graph_runner.py"), "w", encoding="utf-8") as f:
                f.write(
                    "capture_bs = [1, 2, 4, 8, 16, 32, 64, 128]\n"
                    "class CudaGraphRunner:\n"
                    "    def capture(self):\n"
                    "        self.capture_hidden_mode = 'full'\n"
                )

            with open(os.path.join(models_dir, "deepseek_v2.py"), "w", encoding="utf-8") as f:
                f.write(
                    "class DeepseekV3ForCausalLM:\n"
                    "    def forward(self):\n"
                    "        # fused_qkv_a_proj_with_mqa fused_decode_mla\n"
                    "        alt_stream = self.alt_stream\n"
                    "        return alt_stream\n"
                )

            # Synthetic .co binaries spanning compute/MoE/attention roles
            co_names = [
                "gfx942_fp8gemm_128x128_BpreShuffle.co",
                "gfx942_fmoe_fp8_stage1_64x128.co",
                "gfx942_mla_a8w8_qh16_qseqlen1_hd576_ps.co",
            ]
            for name in co_names:
                with open(os.path.join(rootfs, name), "wb") as f:
                    f.write(b"\x7fELF" + b"\x02" * 256)

            tar_out = os.path.join(tmp, "synth_sglang_v2.tar.gz")
            proc = subprocess.run(
                [
                    sys.executable,
                    INGEST_SCRIPT,
                    "image-ingest",
                    "--rootfs",
                    rootfs,
                    "--arch",
                    "gfx942",
                    "--pack-mode",
                    "curated",
                    "--catalog-id",
                    "sglang_synth_v2",
                    "--out",
                    tar_out,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, f"ingest failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(os.path.isfile(tar_out))

            catalogs_root = os.path.join(tmp, "catalogs")
            installed = install_or_merge_catalog(tar_out, "synth_sglang_v2.tar.gz", catalogs_root)
            cat_dir = os.path.join(catalogs_root, installed["catalog_id"])
            cat_json_path = os.path.join(cat_dir, "image_catalog.json")
            self.assertTrue(os.path.isfile(cat_json_path))

            with open(cat_json_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            _assert_no_path_leaks(raw_text, "synthetic image_catalog.json")
            cat = json.loads(raw_text)
            self.assertEqual(cat.get("schema"), CATALOG_SCHEMA_V2)

            store = KernelStore.load(cat_dir, include_builtin=False)
            self.assertTrue(store.is_v2_catalog)

            # Domain 1: memory_topology.regions
            regions = store.lookup_memory_regions()
            self.assertGreater(len(regions), 0, "Expected populated memory_topology.regions")

            # Domain 2: comm_micro_mechanisms
            comm = store.lookup_comm_micro_mechanisms()
            self.assertIsInstance(comm, dict)
            self.assertGreater(len(comm), 0, "Expected populated comm_micro_mechanisms")

            # Domain 3: stream_event_graph
            seg = store.lookup_stream_event_graph()
            self.assertTrue(seg.get("streams"), "Expected stream_event_graph.streams")
            self.assertTrue(seg.get("nodes"), "Expected stream_event_graph.nodes")
            self.assertIs(seg.get("dag_acyclic"), True)

            # Domain 4: kernel_geometry_v2
            geom_entries = (store.catalog_meta.get("kernel_geometry_v2") or {}).get("entries") or []
            self.assertGreater(len(geom_entries), 0, "Expected kernel_geometry_v2.entries")
            first_geom_id = geom_entries[0].get("kernel_id", "")
            self.assertTrue(first_geom_id)
            geom = store.lookup_kernel_geometry(first_geom_id)
            self.assertIsNotNone(geom)
            self.assertGreater(float(geom.get("theoretical_waves_per_cu") or 0), 0.0)

            # Domain 5: memory_patterns
            mp_entries = (store.catalog_meta.get("memory_patterns") or {}).get("entries") or []
            self.assertGreater(len(mp_entries), 0, "Expected memory_patterns.entries")
            first_mp_id = mp_entries[0].get("kernel_id", "")
            self.assertTrue(first_mp_id)
            mp = store.lookup_kernel_memory_pattern(first_mp_id)
            self.assertIsNotNone(mp)

            # Domain 6: graph_capture_and_jit
            gcj = store.lookup_graph_capture_and_jit()
            self.assertIsInstance(gcj, dict)
            self.assertGreater(len(gcj), 0, "Expected populated graph_capture_and_jit")
            buckets = store.lookup_capture_buckets()
            self.assertEqual(buckets, [1, 2, 4, 8, 16, 32, 64, 128], "Expected extracted capture_buckets")

    @unittest.skipUnless(
        os.path.exists(REAL_CATALOG_DIR) and os.path.exists(REAL_SGLANG_SRC),
        "Real SGLang catalog fixture or import_image/full_src.tar.gz not present",
    )
    def test_02_real_5285_catalog_v2_upgrade(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_r9_real_") as tmp:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    INGEST_SCRIPT,
                    "--upgrade-catalog",
                    REAL_CATALOG_DIR,
                    "--sglang-src",
                    REAL_SGLANG_SRC,
                    "--out-dir",
                    tmp,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=300,
            )
            upgrade_s = time.perf_counter() - t0
            self.assertEqual(proc.returncode, 0, f"upgrade failed:\n{proc.stdout}\n{proc.stderr}")

            cat_json_path = os.path.join(tmp, "image_catalog.json")
            self.assertTrue(os.path.isfile(cat_json_path))
            cat_bytes = os.path.getsize(cat_json_path)

            with open(cat_json_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            _assert_no_path_leaks(raw_text, "upgraded image_catalog.json")
            cat = json.loads(raw_text)

            # Schema
            self.assertEqual(cat.get("schema"), CATALOG_SCHEMA_V2)

            # 1. memory_topology.regions covers local, xgmi, rdma, host
            regions = (cat.get("memory_topology") or {}).get("regions") or []
            region_domains = {str(r.get("domain") or "").lower() for r in regions if isinstance(r, dict)}
            for dom in ("local", "xgmi", "rdma", "host"):
                self.assertIn(dom, region_domains, f"Missing memory_topology domain: {dom}")

            # 2. comm_micro_mechanisms has real MORI / AllReduce / QuickReduce thresholds
            comm = cat.get("comm_micro_mechanisms") or {}
            comm_dump = json.dumps(comm).lower()
            self.assertTrue(any(k in comm_dump for k in ("mori", "shmem", "all_reduce", "allreduce")), "Missing MORI/AllReduce in comm_micro_mechanisms")
            self.assertTrue(any(k in comm_dump for k in ("threshold", "quick_reduce", "quickreduce")), "Missing thresholds/QuickReduce in comm_micro_mechanisms")

            # 3. graph_capture_and_jit: 67 buckets (1..512) and real fusion_passes
            gcj = cat.get("graph_capture_and_jit") or {}
            buckets = gcj.get("capture_buckets") or []
            self.assertEqual(len(buckets), 67, f"Expected 67 capture buckets, got {len(buckets)}: {buckets[:10]}...")
            self.assertEqual(min(buckets), 1)
            self.assertEqual(max(buckets), 512)
            fusion_passes = gcj.get("fusion_passes") or {}
            self.assertGreater(len(fusion_passes), 0, "Expected real fusion_passes")
            if isinstance(fusion_passes, dict):
                self.assertTrue(any(fusion_passes.values()), f"Expected at least one enabled fusion pass: {fusion_passes}")

            # 4. stream_event_graph: streams, nodes, dag_acyclic is True
            seg = cat.get("stream_event_graph") or {}
            self.assertGreater(len(seg.get("streams") or []), 0)
            self.assertGreater(len(seg.get("nodes") or []), 0)
            self.assertIs(seg.get("dag_acyclic"), True)

            # 5. kernel_geometry_v2: > 1000 real kernel geometries with theoretical_waves_per_cu > 0
            geom_entries = (cat.get("kernel_geometry_v2") or {}).get("entries") or []
            self.assertGreater(len(geom_entries), 1000, f"Expected >1000 geometry entries, got {len(geom_entries)}")
            waves_pos = [
                e for e in geom_entries
                if isinstance(e, dict) and float(e.get("theoretical_waves_per_cu") or 0) > 0.0
            ]
            self.assertGreater(len(waves_pos), 1000, f"Expected >1000 entries with theoretical_waves_per_cu > 0, got {len(waves_pos)}")

            # 6. memory_patterns: real preshuffle / MoE gather / KV entries
            mp_entries = (cat.get("memory_patterns") or {}).get("entries") or []
            self.assertGreater(len(mp_entries), 0)
            mp_flags_preshuffle = sum(1 for e in mp_entries if isinstance(e, dict) and e.get("weight_preshuffle"))
            mp_flags_gather = sum(
                1 for e in mp_entries
                if isinstance(e, dict) and (
                    "gather" in str(e.get("global_load_pattern") or "").lower()
                    or "moe" in str(e.get("kernel_id") or "").lower()
                )
            )
            mp_flags_kv = sum(
                1 for e in mp_entries
                if isinstance(e, dict) and (
                    e.get("kv_layout")
                    or "kv" in str(e.get("kernel_id") or "").lower()
                    or "mla" in str(e.get("kernel_id") or "").lower()
                )
            )
            self.assertGreater(mp_flags_preshuffle, 0, "Expected preshuffle entries in memory_patterns")
            self.assertGreater(mp_flags_gather, 0, "Expected MoE/gather entries in memory_patterns")
            self.assertGreater(mp_flags_kv, 0, "Expected KV/MLA entries in memory_patterns")

            # Load via KernelStore and exercise v2 lookups
            t_load = time.perf_counter()
            store = KernelStore.load(tmp, include_builtin=False)
            load_s = time.perf_counter() - t_load
            self.assertTrue(store.is_v2_catalog)
            self.assertGreaterEqual(len(store.entries), 5000)

            sample_geom_id = str(waves_pos[0]["kernel_id"])
            g_hit = store.lookup_kernel_geometry(sample_geom_id)
            self.assertIsNotNone(g_hit)
            self.assertEqual(g_hit["kernel_id"], sample_geom_id)
            # Basename / stem fallback lookup works too
            g_base = store.lookup_kernel_geometry(os.path.basename(sample_geom_id))
            self.assertIsNotNone(g_base)

            sample_mp_id = str(mp_entries[0]["kernel_id"])
            mp_hit = store.lookup_kernel_memory_pattern(sample_mp_id)
            self.assertIsNotNone(mp_hit)
            self.assertEqual(mp_hit["kernel_id"], sample_mp_id)

            # Fast repeated O(1) lookups over 1,000 queries
            t_q = time.perf_counter()
            q_ids = [str(e["kernel_id"]) for e in geom_entries[:1000] if isinstance(e, dict) and e.get("kernel_id")]
            for kid in q_ids:
                self.assertIsNotNone(store.lookup_kernel_geometry(kid))
            geom_q_s = time.perf_counter() - t_q

            gcj_hit = store.lookup_graph_capture_and_jit()
            self.assertEqual(len(gcj_hit.get("capture_buckets") or []), 67)
            self.assertEqual(store.lookup_capture_buckets(), sorted(set(int(x) for x in buckets)))

            print(
                f"\n[r9_real_upgrade_stats] upgrade_s={upgrade_s:.2f}s load_s={load_s:.3f}s "
                f"catalog_json_mb={cat_bytes / (1024 * 1024):.2f} store_entries={len(store.entries)} "
                f"regions={len(regions)} domains={sorted(region_domains)} "
                f"capture_buckets={len(buckets)} fusion_passes={len(fusion_passes)} "
                f"streams={len(seg.get('streams') or [])} seg_nodes={len(seg.get('nodes') or [])} "
                f"geom_entries={len(geom_entries)} geom_waves_pos={len(waves_pos)} "
                f"mem_patterns={len(mp_entries)} preshuffle={mp_flags_preshuffle} "
                f"gather_or_moe={mp_flags_gather} kv_or_mla={mp_flags_kv} "
                f"geom_1k_lookup_s={geom_q_s:.4f}s"
            )

    def test_03_kernel_store_fast_indexing_and_v1_compat(self) -> None:
        # Build 6,000 synthetic entries to verify O(1) lazy indexing + fallback semantics
        geom_entries = [
            {
                "kernel_id": f"aiter/gfx942/kernel_dir/op_{i:04d}_fp8.co",
                "arch": "gfx942",
                "theoretical_waves_per_cu": float(1 + (i % 8)),
                "vgpr_count": 64 + (i % 32),
            }
            for i in range(6000)
        ]
        mp_entries = [
            {
                "kernel_id": f"aiter/gfx942/kernel_dir/op_{i:04d}_fp8.co",
                "global_load_pattern": "coalesced" if i % 2 == 0 else "gather",
                "weight_preshuffle": (i % 3 == 0),
            }
            for i in range(6000)
        ]
        meta_v2 = {
            "schema": CATALOG_SCHEMA_V2,
            "catalog_id": "idx_perf_test",
            "kernel_geometry_v2": {"entries": geom_entries},
            "memory_patterns": {"entries": mp_entries},
            "graph_capture_and_jit": {
                "capture_mode": "full_decode_only",
                "capture_buckets": [16, 1, 4, 4, 8, -1, 0, "bad"],
                "fusion_passes": ["fused_decode_mla"],
            },
        }
        store = KernelStore(entries=[], catalog_meta=meta_v2)

        # Exact, case-insensitive, basename, and stripped-suffix fallbacks
        exact = store.lookup_kernel_geometry("aiter/gfx942/kernel_dir/op_5999_fp8.co")
        self.assertIsNotNone(exact)
        self.assertEqual(exact["kernel_id"], "aiter/gfx942/kernel_dir/op_5999_fp8.co")
        # Returned value is a deep copy (mutating it must not corrupt cache)
        exact["vgpr_count"] = -999
        self.assertNotEqual(
            store.lookup_kernel_geometry("aiter/gfx942/kernel_dir/op_5999_fp8.co")["vgpr_count"],
            -999,
        )

        self.assertIsNotNone(store.lookup_kernel_geometry("AITER/GFX942/KERNEL_DIR/OP_0042_FP8.CO"))
        self.assertIsNotNone(store.lookup_kernel_geometry("op_0123_fp8.co"))
        self.assertIsNotNone(store.lookup_kernel_geometry("op_0123_fp8"))
        self.assertIsNotNone(store.lookup_kernel_geometry("op_0123_fp8.hsaco"))
        self.assertIsNotNone(store.lookup_kernel_geometry("op_0123_fp8.co::sym_entry"))
        self.assertIsNone(store.lookup_kernel_geometry("nonexistent_kernel_xyz.co"))
        self.assertIsNone(store.lookup_kernel_geometry(""))

        self.assertIsNotNone(store.lookup_kernel_memory_pattern("op_5555_fp8.co"))
        self.assertIsNotNone(store.lookup_kernel_memory_pattern("op_5555_fp8"))
        self.assertIsNone(store.lookup_kernel_memory_pattern("missing_kernel.co"))

        # Verify cache invalidation when entries list grows
        geom_entries.append({
            "kernel_id": "aiter/gfx942/new_kernel_6000.co",
            "theoretical_waves_per_cu": 4.0,
        })
        self.assertIsNotNone(store.lookup_kernel_geometry("new_kernel_6000"))

        # Benchmark 2,000 O(1) lookups across 6,000 entries
        t0 = time.perf_counter()
        for i in range(2000):
            idx = (i * 3) % 6000
            self.assertIsNotNone(store.lookup_kernel_geometry(f"op_{idx:04d}_fp8"))
            self.assertIsNotNone(store.lookup_kernel_memory_pattern(f"op_{idx:04d}_fp8.co"))
        elapsed_s = time.perf_counter() - t0
        self.assertLess(elapsed_s, 1.0, f"Expected fast O(1) indexed lookups, took {elapsed_s:.3f}s")

        # lookup_graph_capture_and_jit & lookup_capture_buckets
        gcj = store.lookup_graph_capture_and_jit()
        self.assertEqual(gcj.get("capture_mode"), "full_decode_only")
        self.assertEqual(gcj.get("fusion_passes"), ["fused_decode_mla"])
        self.assertEqual(store.lookup_capture_buckets(), [1, 4, 8, 16])

        # Mutating returned graph_capture_and_jit dict does not corrupt store
        gcj["capture_mode"] = "mutated"
        self.assertEqual(store.lookup_graph_capture_and_jit().get("capture_mode"), "full_decode_only")

        # v1 compat fallback via KernelStore.load
        with tempfile.TemporaryDirectory(prefix="hsim_r9_v1_") as tmp:
            with open(os.path.join(tmp, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "schema": CATALOG_SCHEMA,
                        "catalog_id": "legacy_v1",
                        "gfx_arch": "gfx942",
                    },
                    f,
                )
            with open(os.path.join(tmp, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": STORE_SCHEMA, "entries": []}, f)
            v1_store = KernelStore.load(tmp, include_builtin=False)
            self.assertFalse(v1_store.is_v2_catalog)
            self.assertGreater(len(v1_store.compat_disclosures), 0)
            self.assertIsNone(v1_store.lookup_kernel_geometry("anything.co"))
            self.assertIsNone(v1_store.lookup_kernel_memory_pattern("anything.co"))
            self.assertEqual(v1_store.lookup_graph_capture_and_jit(), {"capture_buckets": []})
            self.assertEqual(v1_store.lookup_capture_buckets(), [])

        # Empty store with no metadata at all
        empty_store = KernelStore()
        self.assertIsNone(empty_store.lookup_kernel_geometry("x"))
        self.assertIsNone(empty_store.lookup_kernel_memory_pattern("x"))
        self.assertEqual(empty_store.lookup_graph_capture_and_jit(), {})
        self.assertEqual(empty_store.lookup_capture_buckets(), [])


if __name__ == "__main__":
    unittest.main()
