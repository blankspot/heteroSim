"""Unit tests for the Unified Call-Stack Memory & Kernel Attribution Engine."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

from modules.kernel_isa.src.ptr_taint import analyze_co_mem_attribution, summarize_attribution_for_report
from modules.kernel_isa.src.unified_attribution import (
    get_unified_seeds_for_co,
    load_catalog_unified_attribution,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = REPO_ROOT / "runs/image_catalogs/sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d"
UNIFIED_JSON = CATALOG_DIR / "dryrun/unified_mem_attribution.json"


class TestUnifiedAttribution(unittest.TestCase):
    @unittest.skipUnless(UNIFIED_JSON.is_file(), "Unified attribution catalog artifact not present")
    def test_catalog_contract_schema_and_memory_layout(self) -> None:
        data = load_catalog_unified_attribution(CATALOG_DIR)
        self.assertIsNotNone(data)
        assert data is not None
        self.assertEqual(data["schema"], "hsim.unified_mem_attribution.v2")
        cov = data.get("coverage_summary") or {}
        self.assertGreaterEqual(int(cov.get("comm_cos", 0)), 14)
        self.assertGreaterEqual(int(cov.get("compute_cos", 0)), 100)
        self.assertGreaterEqual(int(cov.get("compute_t1_seeded_cos", 0)), 50)
        self.assertGreater(int(cov.get("stream_events_captured", 0)), 0)
        ml = data["memory_layout"]
        self.assertAlmostEqual(ml["gpu_hbm_total_gib"], 192.0, places=1)
        by_comp = ml["by_component"]
        # Must unify Python framework memory (weights + KV) AND real C++ comm heaps (MoRI + CAR + QAR + RCCL)
        for comp in ("sglang_framework_memory", "mori_shmem_init", "custom_all_reduce", "quick_all_reduce", "rccl"):
            self.assertIn(comp, by_comp, f"Missing component {comp} in unified memory layout")
        self.assertGreater(by_comp["sglang_framework_memory"]["owned_gpu_gib"], 100.0)
        self.assertAlmostEqual(by_comp["mori_shmem_init"]["owned_gpu_gib"], 4.0, places=1)
        self.assertEqual(by_comp["mori_shmem_init"]["mtypes_owned"].get("uc"), 1)
        self.assertEqual(by_comp["custom_all_reduce"]["mtypes_owned"].get("nc"), 1)
        self.assertEqual(by_comp["custom_all_reduce"]["mtypes_owned"].get("uc"), 1)
        self.assertEqual(by_comp["quick_all_reduce"]["mtypes_owned"].get("uc"), 1)
        # Module global _ZN4mori5shmem15globalGpuStatesE captured with 4 GiB uc heap pointer
        self.assertGreaterEqual(len(data.get("module_global_seeds") or []), 1)
        self.assertEqual(data["module_global_seeds"][0]["mtype"], "uc")
        self.assertEqual(data["module_global_seeds"][0]["domain"], "xgmi")

    @unittest.skipUnless(UNIFIED_JSON.is_file(), "Unified attribution catalog artifact not present")
    def test_ptr_taint_auto_loads_t1_callstack_seeds_and_corrects_mtypes(self) -> None:
        co_dir = CATALOG_DIR / "co"

        # 1. MoRI Dispatch: T1_callstack_va >= 95%, peer_data mtype = uc (NOT static nc!)
        d_co = co_dir / "mori_ep_intranode_dispatch_gfx942_jit.co"
        ka_d, mg_d = get_unified_seeds_for_co(d_co)
        self.assertTrue(ka_d and len(ka_d) >= 30)
        self.assertTrue(mg_d)
        d_res = analyze_co_mem_attribution(str(d_co), comm_pattern="ep_dispatch", is_comm_kernel=True)
        d_sm = summarize_attribution_for_report(d_res)
        self.assertGreaterEqual(d_sm["high_confidence_pct"], 95.0)
        d_peer_data = [a for a in d_res["by_pc"].values() if a.is_peer_data]
        self.assertTrue(d_peer_data)
        self.assertTrue(all(a.pte_mtype == "uc" for a in d_peer_data))

        # 2. MoRI Combine: T1_callstack_va + T2_scratch_stack >= 80%, T1 peer_data mtype = uc
        c_co = co_dir / "mori_ep_intranode_combine_gfx942_jit.co"
        c_res = analyze_co_mem_attribution(str(c_co), comm_pattern="ep_combine", is_comm_kernel=True)
        c_sm = summarize_attribution_for_report(c_res)
        self.assertGreaterEqual(c_sm["high_confidence_pct"], 80.0)
        c_t1_peer = [a for a in c_res["by_pc"].values() if a.is_peer_data and a.tier == "T1_callstack_va"]
        self.assertGreaterEqual(len(c_t1_peer), 80)
        self.assertTrue(all(a.pte_mtype == "uc" for a in c_t1_peer))

        # 3. Hand-assembled allreduce_layernorm_N8192: 100% T1_callstack_va with real mtype=nc (plain hipMalloc+IPC)
        ar_co = co_dir / "allreduce_layernorm_N8192.co"
        ar_res = analyze_co_mem_attribution(str(ar_co), comm_pattern="allreduce_1stage", is_comm_kernel=True)
        ar_sm = summarize_attribution_for_report(ar_res)
        self.assertEqual(ar_sm["high_confidence_pct"], 100.0)
        ar_peer = [a for a in ar_res["by_pc"].values() if a.is_peer_data]
        self.assertGreaterEqual(len(ar_peer), 90)
        self.assertTrue(all(a.pte_mtype == "nc" for a in ar_peer))

        # 4. Stripped CustomAllreduce & QuickAllReduce now get T1_callstack_va high confidence
        car_co = co_dir / "module_custom_all_reduce_gfx942_fb.co"
        car_res = analyze_co_mem_attribution(
            str(car_co),
            kernel_filter="_ZN5aiter32cross_device_reduce_2stage_naiveIDF16bLi8ELb0EEEvPNS_8RankDataES2_NS_11RankSignalsEPNS_6SignalEPT_ii",
            comm_pattern="allreduce_2stage",
            is_comm_kernel=True,
        )
        car_sm = summarize_attribution_for_report(car_res)
        self.assertGreaterEqual(car_sm["high_confidence_pct"], 80.0)
        self.assertEqual(car_sm["primary_tier"], "T1_callstack_va")

        qr_co = co_dir / "_C_ZN11quickreduceL27allreduce_tu19_gfx942_fb.co"
        qr_res = analyze_co_mem_attribution(
            str(qr_co),
            kernel_filter="_ZN5aiterL27allreduce_prototype_twoshotINS_16AllReduceTwoshotI6__halfNS_7CodecFPIS2_Li8EEELb0EEES2_EEvPKT0_PS6_jjiPPhjPjl",
            comm_pattern="allreduce",
            is_comm_kernel=True,
        )
        qr_sm = summarize_attribution_for_report(qr_res)
        self.assertGreaterEqual(qr_sm["high_confidence_pct"], 95.0)
        self.assertEqual(qr_sm["primary_tier"], "T1_callstack_va")

        # 5. All 4 FlyDSL EP JIT kernels: 100% T1_callstack_va, xgmi/uc P2P + local/uc Stage-3 HBM
        for fn, pat, exp_min_local_uc in (
            ("flydsl_ep_intranode_dispatch_fp8_gfx942_jit.co", "ep_dispatch", 2),
            ("flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co", "ep_dispatch", 2),
            ("flydsl_ep_intranode_combine_bf16_gfx942_jit.co", "ep_combine", 70),
            ("flydsl_ep_intranode_combine_bf16_fp8bw_gfx942_jit.co", "ep_combine", 130),
        ):
            f_co = co_dir / fn
            ka_f, _ = get_unified_seeds_for_co(f_co)
            self.assertTrue(ka_f and len(ka_f) >= 15, f"Missing FlyDSL T1 seeds for {fn}")
            f_res = analyze_co_mem_attribution(str(f_co), comm_pattern=pat, is_comm_kernel=True)
            f_sm = summarize_attribution_for_report(f_res)
            self.assertEqual(f_sm["high_confidence_pct"], 100.0, f"{fn} expected 100% T1")
            self.assertEqual(f_sm["primary_tier"], "T1_callstack_va")
            f_peer = [a for a in f_res["by_pc"].values() if a.is_peer]
            self.assertTrue(f_peer and all(a.pte_mtype == "uc" for a in f_peer))
            f_loc_uc = [a for a in f_res["by_pc"].values() if (not a.is_peer) and a.pte_mtype == "uc"]
            self.assertGreaterEqual(len(f_loc_uc), exp_min_local_uc, f"{fn} local/uc Stage-3 ops mismatch")

        # 6. Compute kernels: verify 7-class mem_class attribution across GEMM, FMoE, MLA, and stripped fatbins
        gemm_co = co_dir / "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co"
        if gemm_co.is_file():
            g_res = analyze_co_mem_attribution(str(gemm_co), comm_pattern="gemm", is_comm_kernel=False)
            g_sm = summarize_attribution_for_report(g_res)
            self.assertEqual(g_sm["high_confidence_pct"], 100.0)
            self.assertGreater(g_sm["mem_class_counts"].get("weight", 0), 0)
            self.assertGreater(g_sm["mem_class_counts"].get("act", 0), 0)
            self.assertGreater(g_sm["mem_class_counts"].get("meta_scale", 0), 0)

        fmoe_co = co_dir / "fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_64x256.co"
        if fmoe_co.is_file():
            m_res = analyze_co_mem_attribution(str(fmoe_co), comm_pattern="moe", is_comm_kernel=False)
            m_sm = summarize_attribution_for_report(m_res)
            self.assertEqual(m_sm["high_confidence_pct"], 100.0)
            self.assertGreater(m_sm["mem_class_counts"].get("moe_weight", 0), 0)
            self.assertGreater(m_sm["mem_class_counts"].get("meta_scale", 0), 0)

        mla_co = co_dir / "mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co"
        if mla_co.is_file():
            a_res = analyze_co_mem_attribution(str(mla_co), comm_pattern="mla", is_comm_kernel=False)
            a_sm = summarize_attribution_for_report(a_res)
            self.assertEqual(a_sm["high_confidence_pct"], 100.0)
            self.assertGreater(a_sm["mem_class_counts"].get("kv_cache", 0), 0)
            self.assertGreater(a_sm["mem_class_counts"].get("meta_scale", 0), 0)


if __name__ == "__main__":
    unittest.main()
