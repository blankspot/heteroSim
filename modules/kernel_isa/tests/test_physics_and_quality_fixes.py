"""Regression tests for critical physics, configuration, and efficiency fixes:
1. Embedded image catalog dryrun/framework_profile.json must NOT silently clobber
   profile/launch-command overrides (`enable_dp_attention`, `moe_a2a_backend`).
2. `estimate_dynamic_peer_bytes_per_wave` must be CFG branch-aware (honoring BR,
   CBR(prob/loop/wait), LOOP/ENDLOOP, EXIT) so multi-branch comm kernels do not
   lose wire bytes or break xGMI3 speed-of-light limits.
3. Compute lockstep kernels use disjoint per-kernel weight VA bases + payload-scaled
   strides, and `extract_lockstep_layer_feedback` excludes comm remote MALL hits from
   compute layers' L2/MALL hit rate.
4. `moe-decode` cache key bucketing collapses consecutive `x=` values while keeping
   small `x <= 8` exact.
5. `MicroarchServerPool.evict_idle()` cleanly closes idle workers without shutting
   down the pool for reuse.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.cycle_oracle import _bucket_moe_grid_x, _normalize_gdim_key
from modules.kernel_isa.src.execution_binding import (
    estimate_dynamic_peer_bytes_per_wave,
    resolve_template_payload_policy,
)
from modules.kernel_isa.src.lockstep_layer import (
    extract_lockstep_layer_feedback,
    lift_real_co_for_lockstep,
    summarize_lockstep_engine_output,
)
from modules.microarch.python.runner import MicroarchServerPool


class TestPhysicsAndQualityFixes(unittest.TestCase):
    def test_cfg_branch_aware_dynamic_peer_bytes(self):
        # Synthetic multi-branch comm CFG:
        #   entry -> CBR(prob=0.5) to branch_b
        #   branch_a: 1 peer ST (128B) -> BR exit
        #   branch_b: 3 peer STs (384B) -> exit
        #   dead_block: 10 peer STs (1280B) (unreachable!)
        # Expected dynamic bytes/wave ~= 0.5 * 128 + 0.5 * 384 = 256B (NOT 1792B static!)
        ops = [
            {"op": "CBR", "mode": "prob", "prob": 0.5, "target": "branch_b"},
            {"op": "ST", "nlines": 1, "mods": ["sc1"]},
            {"op": "BR", "target": "done"},
            {"op": "LABEL", "name": "branch_b"},
            {"op": "ST", "nlines": 1, "mods": ["sc1"]},
            {"op": "ST", "nlines": 1, "mods": ["sc1"]},
            {"op": "ST", "nlines": 1, "mods": ["sc1"]},
            {"op": "BR", "target": "done"},
            {"op": "LABEL", "name": "dead_block"},
            *[{"op": "ST", "nlines": 1, "mods": ["sc1"]} for _ in range(10)],
            {"op": "LABEL", "name": "done"},
            {"op": "EXIT"},
        ]
        res = estimate_dynamic_peer_bytes_per_wave(ops, line_bytes=128, num_samples=128)
        self.assertTrue(res["cfg_branch_aware"])
        self.assertEqual(res["static_peer_data_ops"], 14)
        self.assertEqual(res["static_peer_data_bytes_per_wave"], 14 * 128)
        # Dynamic average must be ~256B (well below 1792B static, within Monte Carlo band)
        self.assertGreaterEqual(res["dynamic_peer_data_bytes_per_wave"], 192)
        self.assertLessEqual(res["dynamic_peer_data_bytes_per_wave"], 320)

        # Verify resolve_template_payload_policy uses CFG-aware denominator
        tp = resolve_template_payload_policy(
            payload_bytes_per_rank=256 * 1024,
            num_peers=7,
            grid_ctas_per_rank=8,
            waves_per_cta=4,
            policy="parametric_real_co",
            ops=ops,
        )
        self.assertTrue(tp["cfg_branch_aware"])
        # Expected peer_scale_factor ~= (256*1024) / (256 * 8 * 4) = 32.0 (NOT 4.57!)
        self.assertGreater(tp["peer_scale_factor"], 22.0)
        self.assertLess(tp["peer_scale_factor"], 45.0)

    def test_cfg_loop_cbr_and_wait_fallthrough(self):
        # Spin wait CBR in wait_op_indices must fall through (not loop infinitely),
        # while a real loop CBR(trip=4) must execute its peer LD 4 times.
        ops = [
            {"op": "LABEL", "name": "spin"},
            {"op": "CBR", "mode": "prob", "prob": 0.99, "target": "spin"},
            {"op": "LABEL", "name": "loop_hdr"},
            {"op": "LD", "nlines": 2, "mods": ["sc0"]},
            {"op": "CBR", "mode": "loop", "trip": 4, "target": "loop_hdr"},
            {"op": "EXIT"},
        ]
        res = estimate_dynamic_peer_bytes_per_wave(ops, line_bytes=128, wait_op_indices={1})
        self.assertEqual(res["dynamic_peer_data_bytes_per_wave"], 4 * 2 * 128)

    def test_moe_decode_gdim_bucketing(self):
        # Small grid_x <= 8 stays exact
        for gx in range(1, 9):
            self.assertEqual(_bucket_moe_grid_x(gx), gx)
            self.assertEqual(_normalize_gdim_key("moe-decode", (gx, 32, 1)), f"x={gx}")
        # Consecutive large grid_x values (e.g. 60..75) collapse cleanly
        keys_86 = {_normalize_gdim_key("moe-decode", (gx, 32, 1)) for gx in range(1, 87)}
        self.assertLessEqual(len(keys_86), 16)
        self.assertEqual(
            _normalize_gdim_key("moe-decode", (65, 32, 1)),
            _normalize_gdim_key("moe-decode", (68, 32, 1)),
        )

    def test_disjoint_compute_weight_va_and_comm_cache_exclusion(self):
        # Feedback extraction must exclude comm remote MALL hits from compute layer hit rate
        rep = {
            "cross_kernel_cache_hit_rate_pct": 95.0,
            "kernels": [
                {
                    "index": 0, "name": "moe_gemm", "role": "compute",
                    "layer_idx": 3, "layer_kind": "moe",
                    "max_dur_us": 100.0, "median_dur_us": 98.0, "arrival_skew_us": 0.0,
                    "l2_hit": 500, "ic_hit": 0, "hbm": 500,
                },
                {
                    "index": 1, "name": "mori_ep_combine", "role": "comm",
                    "layer_idx": 3, "layer_kind": "moe",
                    "max_dur_us": 200.0, "median_dur_us": 180.0, "arrival_skew_us": 5.0,
                    "l2_hit": 10000, "ic_hit": 400000, "hbm": 5000,
                },
            ],
        }
        fb = extract_lockstep_layer_feedback(rep)
        self.assertTrue(fb["valid"])
        # Must reflect compute kernel's 50.0%, NOT comm's 98.8%!
        self.assertAlmostEqual(fb["by_kind"]["moe"]["mean_l2_mall_hit_rate_pct"], 50.0, places=1)

    def test_wire_conservation_drift_disclosure(self):
        engine_out = {
            "num_gpus": 8,
            "fidelity": "fast",
            "freq_ghz": 2.1,
            "total_cycles": 100000,
            "total_us": 100.0,
            "host_ms": 10.0,
            "l2_hit": 100,
            "ic_hit": 100,
            "hbm": 100,
            "remote_lines": 100,
            "kernels": [
                {"name": "bad_comm", "role": "comm", "co_source": "x.co", "binding_mode": "real_co_static_peer"}
            ],
            "records": [
                {"kernel_idx": 0, "gpu_id": r, "start_us": 0.0, "end_us": 50.0, "tx_bytes": 100000}
                for r in range(8)
            ],
        }
        lifted_meta = [{
            "name": "bad_comm", "role": "comm", "layer_idx": 3, "layer_kind": "moe",
            "payload_bytes_per_rank": 1000000,  # expected 8MB, actual 0.8MB -> ratio 0.1
        }]
        summary = summarize_lockstep_engine_output(
            engine_out, lifted_meta, {"gpus_per_node": 8, "num_nodes": 1, "multi_node": False},
            phase="prefill", batch_tokens=1024, hidden_dim=7168, gpu_arch="mi300x",
        )
        k0 = summary["kernels"][0]
        self.assertAlmostEqual(k0["wire_conservation_ratio"], 0.1, places=3)
        disc_entries = summary["disclosures"].get("entries", []) if isinstance(summary["disclosures"], dict) else summary["disclosures"]
        drift_codes = [d.get("code") for d in disc_entries if isinstance(d, dict) and "comm_payload_conservation_drift" in str(d.get("code", ""))]
        self.assertTrue(drift_codes, "Expected l1.comm_payload_conservation_drift disclosure")

    def test_profile_launch_overrides_not_clobbered_by_embedded_dryrun(self):
        cat_dir = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
        )
        if not os.path.isdir(cat_dir):
            self.skipTest("MI300X unpacked image catalog not present")
        old_cat = os.environ.get("HSIM_IMAGE_CATALOG_DIR")
        old_co = os.environ.get("HSIM_CO_DIR")
        try:
            os.environ["HSIM_IMAGE_CATALOG_DIR"] = cat_dir
            os.environ["HSIM_CO_DIR"] = os.path.join(cat_dir, "co")
            from modules.framework_graph.src.pipeline import build_framework_bundle
            b = build_framework_bundle(
                profile="inferencex_dsr1_mi300x_sglang_v0519",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="dp8ep8",
                mode="cycle",
            ).to_dict()
            self.assertTrue(b["framework_profile"].get("enable_dp_attention"))
            self.assertEqual(b["framework_profile"].get("moe_a2a_backend"), "mori")
            self.assertTrue(b["sim_overrides"].get("enable_dp_attention"))
            self.assertEqual(b["sim_overrides"].get("moe_a2a_backend"), "mori")
            raw_rows = b["execution_graph"]["image_graph"]["symbolic_trace"]["raw_rows"]
            kv_rows = [r for r in raw_rows if "kv_pool" in str(r.get("op", "")) or "mla_decode_fwd" in str(r.get("op", ""))]
            self.assertTrue(kv_rows)
            for r in kv_rows:
                self.assertIn("fp8", (str(r.get("inputs", "")) + str(r.get("outputs", ""))).lower())
        finally:
            if old_cat is None:
                os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            else:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
            if old_co is None:
                os.environ.pop("HSIM_CO_DIR", None)
            else:
                os.environ["HSIM_CO_DIR"] = old_co

    def test_server_pool_evict_idle(self):
        pool = MicroarchServerPool(max_per_key=2, max_total=4)
        self.assertEqual(pool.evict_idle(), 0)
        self.assertFalse(pool._shutdown)

    def test_ptr_taint_orthogonal_dual_tagging_on_real_comm_cos(self):
        cat_co = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co",
        )
        if not os.path.isdir(cat_co):
            self.skipTest("MI300X unpacked image catalog not present")
        from modules.kernel_isa.src.ptr_taint import analyze_co_mem_attribution

        # 1) mori_ep_dispatch: local dispatchGridBarrier (with sc0/sc1!) MUST be local_meta (mtype=cc),
        #    NEVER misclassified as cross-GPU peer traffic!
        d_res = analyze_co_mem_attribution(
            os.path.join(cat_co, "mori_ep_intranode_dispatch_gfx942_jit.co"),
            comm_pattern="ep_dispatch", is_comm_kernel=True,
        )
        d_by_pc = d_res["by_pc"]
        grid_bar_ops = [a for a in d_by_pc.values() if "dispatchGridBarrier" in a.source_arg]
        self.assertTrue(grid_bar_ops, "Expected DWARF taint for dispatchGridBarrier")
        for a in grid_bar_ops:
            self.assertEqual(a.mem_domain, "local")
            self.assertEqual(a.region_role, "local_meta")
            self.assertIn(a.pte_mtype, ("rw", "cc"))
            self.assertFalse(a.is_peer)

        # 2) mori_ep_combine: pure nt P2P loads/stores MUST be symm_data preserving untouched ("nt",)
        c_res = analyze_co_mem_attribution(
            os.path.join(cat_co, "mori_ep_intranode_combine_gfx942_jit.co"),
            comm_pattern="ep_combine", is_comm_kernel=True,
        )
        c_by_pc = c_res["by_pc"]
        pure_nt_peer_ops = [a for a in c_by_pc.values() if a.is_peer_data and a.isa_mods == ("nt",)]
        self.assertGreaterEqual(len(pure_nt_peer_ops), 40, "Expected MoRI combine pure-nt P2P ops attributed as peer_data")
        for a in pure_nt_peer_ops:
            self.assertEqual(a.isa_mods, ("nt",))
            self.assertEqual(a.vc, "bulk")

        # 3) allreduce_layernorm_N8192: 0 sc0/sc1 in binary, yet GPU_DATA_ADDR MUST be peer_data
        #    with untouched plain isa_mods=() and mtype=uc, while RESI_IN/WEIGHT_IN stay local!
        ar_path = os.path.join(cat_co, "allreduce_layernorm_N8192.co")
        ar_res = analyze_co_mem_attribution(ar_path, comm_pattern="allreduce_1stage", is_comm_kernel=True)
        ar_by_pc = ar_res["by_pc"]
        ar_peer = [a for a in ar_by_pc.values() if a.is_peer_data]
        ar_local = [a for a in ar_by_pc.values() if not a.is_peer]
        self.assertGreaterEqual(len(ar_peer), 50)
        self.assertGreaterEqual(len(ar_local), 8)
        self.assertTrue(all(a.isa_mods == () for a in ar_peer), "AllReduce plain peer ops must keep empty isa_mods")

        # Verify lifted .htr preserves real nt/plain without fabricating sc0 and emits orthogonal mtype=
        with tempfile.TemporaryDirectory(prefix="hsim_taint_htr_") as td:
            htr_ar = os.path.join(td, "ar.htr")
            meta_ar = lift_real_co_for_lockstep(
                co_path=ar_path, out_htr_path=htr_ar, kernel_name="allreduce_test",
                role="comm", num_gpus=8, per_rank_ctas=[8] * 8, waves_per_cta=4,
                comm_pattern="allreduce_1stage", payload_bytes_per_rank=2 * 1024 * 1024,
                strict_binding=False,
            )
            self.assertEqual(meta_ar["binding_check"]["template_policy"]["mode"], "parametric_real_co")
            with open(htr_ar, "r", encoding="utf-8") as f:
                htr_text = f.read()
            peer_ld_lines = [l for l in htr_text.splitlines() if l.startswith("LD ") and "peer=" in l and "domain=xgmi" in l]
            self.assertTrue(peer_ld_lines)
            # With unified call-stack attribution (real plain hipMalloc+IPC = nc) or static fallback (uc),
            # never fabricate fake sc0 on plain AllReduce peer loads!
            self.assertTrue(
                all(("mtype=nc" in l or "mtype=uc" in l) and " sc0 " not in l for l in peer_ld_lines)
            )

    def test_cpp_pte_mtype_uc_vs_nc_remote_mall_semantics(self):
        sim_bin = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")
        if not os.path.isfile(sim_bin):
            self.skipTest("heterosim_cpu not built")
        import json as _json
        import subprocess
        with tempfile.TemporaryDirectory(prefix="hsim_mtype_cpp_") as td:
            counts = {}
            cases = (
                ("nc_plain", "nc", ""),       # plain + NC: hits local L1 after cold miss (hbm=4, ic_hit=0)
                ("nc_sc0",   "nc", " sc0"),   # sc0 + NC: bypasses L1, hits remote MALL (ic_hit=28, hbm=4)
                ("uc_plain", "uc", ""),       # plain + UC: bypasses L1 AND remote MALL (ic_hit=0, hbm=32)
            )
            for tag, mt, mod_str in cases:
                htr = os.path.join(td, f"remote_{tag}.htr")
                mf = os.path.join(td, f"mf_{tag}.json")
                eo = os.path.join(td, f"eo_{tag}.json")
                with open(htr, "w", encoding="utf-8") as f:
                    f.write("HEADER version=2 arch=gfx942 gpus=2 grid=2 block=64\n")
                    f.write(f"REGION 0x1000000 0x1000000 domain=xgmi mtype={mt} role=symm_data\n")
                    f.write("TEMPLATE w_r0\n")
                    f.write("LOOP 8 0\n")
                    f.write(f"LD 0x1000000 4 0 -1 -1{mod_str} peer=1 domain=xgmi mtype={mt} vc=bulk\n")
                    f.write("WAITCNT 0 -1\n")
                    f.write("ENDLOOP\n")
                    f.write("EXIT\n")
                    f.write("ENDTEMPLATE\n")
                    f.write("WG gpu=0 xcd=0 vgprs=32 sgprs=32 lds=0\n")
                    f.write("  WAVE_FROM w_r0\n")
                    f.write("ENDWG\n")
                with open(mf, "w", encoding="utf-8") as f:
                    _json.dump({"gpus": 2, "kernels": [{"name": f"k_{tag}", "role": "comm", "trace": htr}]}, f)
                subprocess.run(
                    [sim_bin, "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                     "--fidelity", "fast", "--lockstep-manifest", mf, "--lockstep-out", eo, "--no-cal"],
                    capture_output=True, text=True, check=True,
                )
                with open(eo, "r", encoding="utf-8") as ef:
                    d = _json.load(ef)
                counts[tag] = (int(d.get("ic_hit", 0)), int(d.get("hbm", 0)))
            # Orthogonal CDNA3 PTE MTYPE x ISA matrix:
            self.assertEqual(counts["nc_plain"], (0, 4), f"Expected plain+NC to cache in L1, got {counts}")
            self.assertEqual(counts["nc_sc0"], (28, 4), f"Expected sc0+NC to bypass L1 and hit remote MALL, got {counts}")
            self.assertEqual(counts["uc_plain"], (0, 32), f"Expected plain+UC to bypass L1 AND remote MALL, got {counts}")

    def test_feedback_skew_does_not_multiply_inherited_comm_skew_by_symmetric_compute_cta_scale(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import extract_lockstep_layer_feedback

        # Layer 0 ends with an asymmetric comm kernel (finish skew = 120 us), followed by
        # a symmetric compute kernel with cta_scale = 256 (max_dur == median_dur == 10 us),
        # followed by a comm kernel inheriting arrival_skew_us = 120 us.
        report = {
            "layer_plan": [{"layer_idx": 0, "kind": "dense"}],
            "kernels": [
                {
                    "name": "L0_comm_a",
                    "role": "comm",
                    "layer_idx": 0,
                    "layer_kind": "dense",
                    "arrival_skew_us": 10.0,
                    "finish_skew_us": 120.0,
                    "max_dur_us": 300.0,
                    "median_dur_us": 200.0,
                    "cta_scale": 1.0,
                    "comm_payload_scale": 1.0,
                    "wall_us": 300.0,
                },
                {
                    "name": "L0_gemm_sym",
                    "role": "compute",
                    "layer_idx": 0,
                    "layer_kind": "dense",
                    "arrival_skew_us": 120.0,
                    "finish_skew_us": 120.0,
                    "max_dur_us": 10.0,
                    "median_dur_us": 10.0,
                    "cta_scale": 256.0,
                    "wall_us": 10.0,
                },
                {
                    "name": "L0_comm_b",
                    "role": "comm",
                    "layer_idx": 0,
                    "layer_kind": "dense",
                    "arrival_skew_us": 120.0,
                    "finish_skew_us": 120.0,
                    "max_dur_us": 250.0,
                    "median_dur_us": 240.0,
                    "cta_scale": 1.0,
                    "comm_payload_scale": 1.0,
                    "wall_us": 250.0,
                },
            ],
        }
        fb = extract_lockstep_layer_feedback(report)
        dense_skew = float(((fb.get("by_kind") or {}).get("dense") or {}).get("mean_comm_arrival_skew_us") or 0.0)
        # Must stay at 10 + 120 = 130 us, NOT blow up to 120 * 256 = 30,720 us!
        self.assertLess(dense_skew, 200.0, f"Inherited comm skew blown up by symmetric compute cta_scale: {fb}")
        self.assertGreater(dense_skew, 100.0, f"Expected preserved inherited comm skew (~130 us), got {fb}")

    def test_intranode_xgmi_no_roce_ecn_pfc_and_mem_class_xgmi_tx_populated(self) -> None:
        import json as _json
        import subprocess
        import tempfile
        from contracts import build_system_topology
        from modules.microarch.python.fabric_topology import write_fabric_topology

        sim_bin = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "microarch", "heterosim_cpu")
        )
        if not os.path.isfile(sim_bin):
            self.skipTest("heterosim_cpu binary not built")
        topo = build_system_topology("mi300x", gpus=2, gpus_per_node=2, include_scale_out=False)
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            htr = os.path.join(td, "xgmi_burst.htr")
            mf = os.path.join(td, "mf.json")
            eo = os.path.join(td, "eo.json")
            with open(htr, "w", encoding="utf-8") as f:
                f.write("HEADER version=2 arch=gfx942 gpus=2 grid=4 block=64\n")
                f.write("REGION 0x800000000 0x100000000 domain=xgmi mtype=uc role=symm_data\n")
                f.write("TEMPLATE w_tx\n")
                f.write("LOOP 16 4096\n")
                f.write("ST 0x800000000 32 -1 -1 sc0 peer=1 vc=bulk domain=xgmi mtype=uc mclass=symm_data grp=2\n")
                f.write("ENDLOOP\n")
                f.write("WAITCNT 0 -1\n")
                f.write("EXIT\n")
                f.write("ENDTEMPLATE\n")
                for g in range(2):
                    f.write(f"WG gpu={g} xcd=0 vgprs=32 sgprs=32 lds=0\n")
                    f.write("  WAVE_FROM w_tx\n")
                    f.write("ENDWG\n")
            with open(mf, "w", encoding="utf-8") as f:
                _json.dump({"gpus": 2, "kernels": [{"name": "xgmi_burst", "role": "comm", "trace": htr}]}, f)
            subprocess.run(
                [
                    sim_bin, "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                    "--fidelity", "cycle", "--fabric-topology", routes,
                    "--nuna-iods", "4", "--nuna-port-hash", "2", "--nuna-iod-queue", "1",
                    "--lockstep-manifest", mf, "--lockstep-out", eo, "--no-cal",
                ],
                capture_output=True, text=True, check=True,
            )
            with open(eo, "r", encoding="utf-8") as ef:
                d = _json.load(ef)
            fab = d.get("fabric") or {}
            self.assertGreater(int(fab.get("tx_bytes", 0)), 0)
            self.assertEqual(int(fab.get("ecn_marks", -1)), 0, f"Intranode XGMI must not trigger RoCE ECN: {fab}")
            self.assertEqual(int(fab.get("pfc_frames", -1)), 0, f"Intranode XGMI must not trigger RoCE PFC: {fab}")
            mct = d.get("mem_class_telemetry") or {}
            symm = (mct.get("per_class") or {}).get("symm_data") or {}
            self.assertEqual(int(symm.get("xgmi_tx_bytes", 0)), int(fab.get("tx_bytes", 0)), f"Expected symm_data xgmi_tx_bytes == fabric.tx_bytes, got {mct}")

    def test_gemm_weight_classification_and_real_co_cache_misses(self) -> None:
        import json as _json
        import subprocess
        from types import SimpleNamespace
        from modules.kernel_isa.src.lockstep_layer import _classify_compute_mem_class

        # Low-confidence T4 local_act must NOT hijack GEMM/MoE loads into "act"
        t4_attr = SimpleNamespace(region_role="local_act", tier="T4_pattern_inferred", is_peer=False)
        classes = [
            _classify_compute_mem_class(
                op="LD", sid=0, act_srd=0, attr=t4_attr,
                op_type="gemm", kernel_name="L3_o_proj",
                ld_ordinal=i, weight_frac=0.80, nlines=4, dw=4, has_multi_srd=False,
            )[0]
            for i in range(10)
        ]
        self.assertGreaterEqual(classes.count("weight"), 7, f"Expected >=70% weight loads, got {classes}")
        self.assertGreaterEqual(classes.count("act"), 1, f"Expected >=10% act loads, got {classes}")

        # Real .co FP8 GEMM run in cycle mode must produce nonzero HBM traffic (never fake 100% L2+MALL / hbm=0)
        sim_bin = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")
        gemm_co = os.path.join(
            REPO_ROOT, "modules", "kernel_isa", "assets", "real_aiter_co",
            "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
        )
        if not (os.path.isfile(sim_bin) and os.path.isfile(gemm_co)):
            self.skipTest("heterosim_cpu or real FP8 GEMM .co not present")
        with tempfile.TemporaryDirectory(prefix="hsim_wt_cache_") as td:
            htr0 = os.path.join(td, "k0.htr")
            htr1 = os.path.join(td, "k1.htr")
            m0 = lift_real_co_for_lockstep(
                co_path=gemm_co, out_htr_path=htr0, kernel_name="L0_o_proj",
                role="compute", num_gpus=2, per_rank_ctas=[16, 16], waves_per_cta=2,
                op_type="gemm", layer_idx=0, batch_tokens=64, hidden_dim=7168,
                weight_bytes_per_rank=117 * 1024 * 1024, strict_binding=False,
            )
            m1 = lift_real_co_for_lockstep(
                co_path=gemm_co, out_htr_path=htr1, kernel_name="L1_o_proj",
                role="compute", num_gpus=2, per_rank_ctas=[16, 16], waves_per_cta=2,
                op_type="gemm", layer_idx=1, batch_tokens=64, hidden_dim=7168,
                weight_bytes_per_rank=117 * 1024 * 1024, strict_binding=False,
            )
            self.assertGreater(int((m0.get("mem_class_inst_counts") or {}).get("weight", 0)), 0)
            self.assertGreater(int((m1.get("mem_class_inst_counts") or {}).get("weight", 0)), 0)
            mf = os.path.join(td, "mf.json")
            eo = os.path.join(td, "eo.json")
            with open(mf, "w", encoding="utf-8") as f:
                _json.dump({
                    "gpus": 2,
                    "kernels": [
                        {"name": "L0_o_proj", "role": "compute", "trace": htr0},
                        {"name": "L1_o_proj", "role": "compute", "trace": htr1},
                    ],
                }, f)
            subprocess.run(
                [sim_bin, "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2", "--threads", "2",
                 "--fidelity", "cycle", "--lockstep-manifest", mf, "--lockstep-out", eo, "--no-cal"],
                capture_output=True, text=True, check=True,
            )
            with open(eo, "r", encoding="utf-8") as ef:
                d = _json.load(ef)
            hbm_tot = int(d.get("hbm", 0))
            l2_tot = int(d.get("l2_hit", 0))
            ic_tot = int(d.get("ic_hit", 0))
            hit_pct = 100.0 * float(l2_tot + ic_tot) / float(max(1, l2_tot + ic_tot + hbm_tot))
            self.assertGreater(hbm_tot, 0, f"Real FP8 GEMM must hit HBM for cold weights: {d}")
            self.assertLess(hit_pct, 95.0, f"Expected realistic <95% L2+MALL hit rate on cold 117MB weights, got {hit_pct:.2f}%")

    def test_comm_payload_scale_warps_gantt_records_without_blank_tail(self) -> None:
        engine_out = {
            "num_gpus": 2,
            "fidelity": "cycle",
            "freq_ghz": 2.1,
            "total_cycles": 1000000,
            "total_us": 600.0,
            "host_ms": 5.0,
            "l2_hit": 100,
            "ic_hit": 50,
            "hbm": 200,
            "remote_lines": 500,
            "kernels": [
                {"name": "L3_mori_ep_dispatch_a2a", "role": "comm", "co_source": "d.co", "binding_mode": "real_co_static_peer"},
                {"name": "L3_shared_expert_gate_up_proj", "role": "compute", "co_source": "g.co", "binding_mode": "real_co_static"},
                {"name": "L3_aiter_fmoe_fp8_stage1", "role": "compute", "co_source": "f.co", "binding_mode": "real_co_static"},
            ],
            "records": [
                # k0 comm: GPU 0 arrives 10us early; post-arrival xfer = 190us (flr=25 + 165*10 = 1675 -> delta=1485)
                {"kernel_idx": 0, "gpu_id": 0, "stream": "main", "start_us": 100.0, "end_us": 300.0, "ev_wait_start_us": 100.0, "ev_wait_end_us": 110.0, "tx_bytes": 100000},
                {"kernel_idx": 0, "gpu_id": 1, "stream": "main", "start_us": 110.0, "end_us": 300.0, "ev_wait_start_us": 110.0, "ev_wait_end_us": 110.0, "tx_bytes": 100000},
                # k1 concurrent alt_shared compute: starts at 105, ends at 185 (dur 80us must stay 80us!)
                {"kernel_idx": 1, "gpu_id": 0, "stream": "alt_shared", "start_us": 105.0, "end_us": 185.0},
                {"kernel_idx": 1, "gpu_id": 1, "stream": "alt_shared", "start_us": 112.0, "end_us": 192.0},
                # k2 downstream compute: starts at 305, ends at 600 (dur 295us, shifted by +1485)
                {"kernel_idx": 2, "gpu_id": 0, "stream": "main", "start_us": 305.0, "end_us": 600.0},
                {"kernel_idx": 2, "gpu_id": 1, "stream": "main", "start_us": 305.0, "end_us": 600.0},
            ],
            "wake_flows": [
                {"src_gpu": 1, "dst_gpu": 0, "signal_us": 112.0, "wake_us": 115.0},
            ],
        }
        lifted_meta = [
            {"name": "L3_mori_ep_dispatch_a2a", "role": "comm", "layer_idx": 3, "layer_kind": "moe", "payload_bytes_per_rank": 1000000, "comm_payload_scale": 10.0},
            {"name": "L3_shared_expert_gate_up_proj", "role": "compute", "layer_idx": 3, "layer_kind": "moe", "stream": "alt_shared"},
            {"name": "L3_aiter_fmoe_fp8_stage1", "role": "compute", "layer_idx": 3, "layer_kind": "moe", "stream": "main"},
        ]
        summary = summarize_lockstep_engine_output(
            engine_out, lifted_meta, {"gpus_per_node": 2, "num_nodes": 1, "multi_node": False},
            phase="prefill", batch_tokens=8192, hidden_dim=7168, gpu_arch="mi300x",
        )
        max_rec_end = max(r["end_us"] for r in summary["records"])
        self.assertAlmostEqual(max_rec_end, summary["total_us"], delta=1.0)
        # Concurrent alt_shared compute duration must stay 80 us (not stretched by comm_payload_scale)
        k1_recs = [r for r in summary["records"] if r["kernel_idx"] == 1]
        for r in k1_recs:
            self.assertAlmostEqual(r["end_us"] - r["start_us"], 80.0, delta=0.1)
        # Downstream compute must start after scaled comm finishes (no overlap!)
        k0_end = summary["kernels"][0]["max_end_us"]
        k2_start = summary["kernels"][2]["min_start_us"]
        self.assertGreaterEqual(k2_start, k0_end)

    def test_reconstruct_kernel_dur_us_hbm_floor_and_layer_probe_cache_projection(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import reconstruct_kernel_dur_us
        from modules.kernel_isa.src.layer_probe import _summarize_lockstep_phase_for_probe

        # 939 MB MoE stage1 weights on MI300X (4505 GB/s eff) with sim_ctas=64 < tgt_ctas=599:
        # Must NEVER reconstruct faster than 939MB / 4505 GB/s = 208.4 us!
        ke = {
            "name": "L3_aiter_fmoe_fp8_stage1",
            "role": "compute",
            "op_type": "fmoe",
            "layer_idx": 3,
            "layer_kind": "moe",
            "max_dur_us": 113.66,
            "median_dur_us": 110.0,
            "cta_scale": 9.36,
            "k_tile_scale": 1.0,
            "sim_ctas_per_rank": 64,
            "target_ctas_per_rank": 599,
            "waves_per_cta": 2,
            "weight_bytes_per_rank": 939 * 1024 * 1024,
            "l2_hit": 2000,
            "ic_hit": 1000,
            "hbm": 7000,
            "l2_mall_hit_rate_pct": 30.0,
        }
        rec_us = reconstruct_kernel_dur_us(ke, gpu_arch="mi300x", phase="decode")
        self.assertGreaterEqual(rec_us, 215.0, f"Expected HBM3 speed-of-light floor >= 215 us, got {rec_us}")
        implied_hbm_gbs = (939 * 1024 * 1024 / (rec_us * 1e-6)) / 1e9
        self.assertLessEqual(implied_hbm_gbs, 4510.0)

        # _summarize_lockstep_phase_for_probe must use reconstructed duration AND real L2/MALL counters
        rep = {
            "phase": "decode",
            "gpu_arch": "mi300x",
            "batch_tokens": 128,
            "kv_len": 4096,
            "kernels": [ke],
        }
        layer_d, _, _ = _summarize_lockstep_phase_for_probe(
            rep, rep_layer_kind="moe", dense_layers=3, moe_layers=58, profile={},
        )
        self.assertAlmostEqual(layer_d["fmoe_s1"], rec_us, places=2)
        cat_cache = layer_d["cat_cache"]["fmoe_s1"]
        self.assertAlmostEqual(cat_cache["l2_hit_pct"], 20.0, places=1)
        self.assertAlmostEqual(cat_cache["mall_hit_pct"], 12.5, places=1)

    def test_cpp_symm_flag_not_amplified_by_io_scale_and_weighted_ev_wait(self) -> None:
        import json as _json
        import subprocess
        from contracts import build_system_topology
        from modules.microarch.python.fabric_topology import write_fabric_topology

        sim_bin = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")
        if not os.path.isfile(sim_bin):
            self.skipTest("heterosim_cpu not built")
        topo = build_system_topology("mi300x", gpus=2, gpus_per_node=2, include_scale_out=False)
        with tempfile.TemporaryDirectory(prefix="hsim_flag_ev_") as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            # 1) Verify MC_SYMM_FLAG is NOT scaled by io_scale=16 (stays 1x = 64B per 1-line st)
            htr_flag = os.path.join(td, "flag.htr")
            mf = os.path.join(td, "mf.json")
            eo = os.path.join(td, "eo.json")
            with open(htr_flag, "w", encoding="utf-8") as f:
                f.write("HEADER version=2 arch=gfx942 gpus=2 grid=2 block=64\n")
                f.write("REGION 0x800000000 0x100000000 domain=xgmi mtype=uc role=symm_flag\n")
                f.write("TEMPLATE w_f\n")
                f.write("ST 0x800000000 1 -1 -1 sc0 peer=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag\n")
                f.write("WAITCNT 0 -1\n")
                f.write("EXIT\n")
                f.write("ENDTEMPLATE\n")
                for g in range(2):
                    f.write(f"WG gpu={g} xcd=0 vgprs=16 sgprs=16 lds=0\n")
                    f.write("  WAVE_FROM w_f\n")
                    f.write("ENDWG\n")
            with open(mf, "w", encoding="utf-8") as f:
                _json.dump({
                    "gpus": 2,
                    "kernels": [{"name": "flag_only", "role": "comm", "trace": htr_flag, "io_scale": 16.0}],
                }, f)
            subprocess.run(
                [sim_bin, "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2", "--threads", "2",
                 "--fidelity", "cycle", "--fabric-topology", routes,
                 "--lockstep-manifest", mf, "--lockstep-out", eo, "--no-cal"],
                capture_output=True, text=True, check=True,
            )
            with open(eo, "r", encoding="utf-8") as ef:
                d = _json.load(ef)
            # 2 GPUs * 1 wave * 1 line * 64B = 128B (NOT 128 * 16 = 2048B!)
            tot_tx = sum(int(r.get("tx_bytes", 0)) for r in (d.get("records") or []))
            self.assertEqual(tot_tx, 128, f"MC_SYMM_FLAG must not be scaled by io_scale=16, got tx_bytes={tot_tx}")

    def test_triton_fp8_gemm_wide_srd_weight_split_and_prefill_kv_ws(self) -> None:
        triton_co = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co",
            "triton_gemm_a8w8_bs_m128_n128_k128_w4_s2_ks1_gfx942_aot.co",
        )
        if not os.path.isfile(triton_co):
            self.skipTest("MI300X Triton FP8 GEMM .co not present in image catalog")
        with tempfile.TemporaryDirectory(prefix="hsim_triton_wt_") as td:
            htr = os.path.join(td, "triton_o_proj.htr")
            meta = lift_real_co_for_lockstep(
                co_path=triton_co, out_htr_path=htr, kernel_name="L3_o_proj",
                role="compute", num_gpus=2, per_rank_ctas=[8, 8], waves_per_cta=2,
                op_type="gemm", layer_idx=3, batch_tokens=8192, kv_len=8192,
                hidden_dim=7168, weight_bytes_per_rank=117 * 1024 * 1024,
                phase="prefill", strict_binding=False,
            )
            mc = meta.get("mem_class_inst_counts") or {}
            self.assertGreater(int(mc.get("weight", 0)), 40, f"Triton FP8 GEMM must classify wide B loads as weight: {mc}")
            self.assertGreater(int(mc.get("act", 0)), 10, f"Triton FP8 GEMM must keep wide A loads as act: {mc}")
            self.assertGreater(int(mc.get("meta_scale", 0)), 10, f"Triton FP8 GEMM must keep narrow scale loads as meta_scale: {mc}")
            # Prefill kv_ws_bytes must NOT square 8192 * 8192 * 594 (=39.86 GB)
            kv_ws = int(meta.get("kv_ws_bytes_per_rank", 0))
            self.assertLess(kv_ws, 100 * 1024 * 1024, f"Prefill kv_ws_bytes blew up to {kv_ws}")

    def test_mla_decode_qseqlen2_outer_loop_k_scale_and_kv_buckets(self) -> None:
        from modules.kernel_isa.src.isa_extractor import inspect_co_primary_loop
        from modules.kernel_isa.src.lockstep_layer import _resolve_image_op_geometry
        from modules.kernel_isa.src import io_oracle_mixin as iom

        cls = [getattr(iom, a) for a in dir(iom) if hasattr(getattr(iom, a), "_bucket_lockstep_kv_len")][0]
        # 8K+1K decode (kv=8193..9216) must map to 10240 instead of jumping straight to 16384
        self.assertEqual(cls._bucket_lockstep_kv_len(8192), 8192)
        self.assertEqual(cls._bucket_lockstep_kv_len(8704), 10240)
        self.assertEqual(cls._bucket_lockstep_kv_len(9216), 10240)
        self.assertEqual(cls._bucket_lockstep_kv_len(12288), 12288)

        mla_co = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co",
            "mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co",
        )
        if not os.path.isfile(mla_co):
            self.skipTest("MI300X MLA decode qseqlen2 .co not present in image catalog")
        geom = inspect_co_primary_loop(mla_co)
        # Persistent outer loop holds 3x inner-loop MFMAs (408 vs 136)
        self.assertGreater(int(geom.get("norm_outer_mfma_count", 0)), int(geom.get("prim_mfma_count", 0)))
        self.assertGreater(float(geom.get("norm_outer_k_per_dst", 0.0)), 600.0)

        raw_ctas, sim_iters, k_scale, kv_ws = _resolve_image_op_geometry(
            {
                "name": "L3_mla_core_attention",
                "op_type": "mla_attn",
                "params": {"heads_local": 128, "kv_lora": 512, "qk_rope": 64, "kv_bpe": 1.03125},
            },
            co_path=mla_co,
            batch_tokens=256,
            hidden_dim=7168,
            top_k=8,
            kv_len=10240,
            elem_b=1,
            waves_per_cta=2,
            full_grid=False,
            fallback_loop_iters=8,
            phase="decode",
        )
        # qseqlen2 -> 128 concurrent sequences (NOT 256), 1024 CTAs (NOT 2048), k_scale ~1.76 (NOT 8.47)
        self.assertEqual(raw_ctas, 1024)
        self.assertEqual(sim_iters, 8)
        self.assertLess(k_scale, 2.5)
        self.assertLess(kv_ws, 900 * 1024 * 1024)

    def test_mori_ep_wire_conservation_and_pipelined_peer_ld_no_waw(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import run_lockstep_layer_simulation

        co_dir = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co",
        )
        disp_co = os.path.join(co_dir, "mori_ep_intranode_dispatch_gfx942_jit.co")
        comb_co = os.path.join(co_dir, "mori_ep_intranode_combine_gfx942_jit.co")
        sim_bin = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")
        if not (os.path.isfile(disp_co) and os.path.isfile(comb_co) and os.path.isfile(sim_bin)):
            self.skipTest("MI300X MoRI EP .co or heterosim_cpu not present")
        with tempfile.TemporaryDirectory(prefix="hsim_mori_wire_") as td:
            res = run_lockstep_layer_simulation(
                out_dir=td,
                num_gpus=8,
                gpus_per_node=8,
                gpu_arch="mi300x",
                batch_tokens=256,
                kv_len=10240,
                phase="decode",
                full_grid=False,
                kernel_specs=[
                    {
                        "name": "L3_mori_ep_dispatch",
                        "role": "comm",
                        "comm_pattern": "ep_dispatch",
                        "co_path": disp_co,
                        "payload_bytes_per_rank": 12845056,
                        "per_rank_ctas": [304] * 8,
                        "waves_per_cta": 4,
                        "loop_iters": 1,
                    },
                    {
                        "name": "L3_mori_ep_combine",
                        "role": "comm",
                        "comm_pattern": "ep_combine",
                        "co_path": comb_co,
                        "payload_bytes_per_rank": 25690112,
                        "per_rank_ctas": [64] * 8,
                        "waves_per_cta": 4,
                        "loop_iters": 1,
                    },
                ],
            )
            by_name = {k["name"]: k for k in res.get("kernels", [])}
            for nm in ("L3_mori_ep_dispatch", "L3_mori_ep_combine"):
                k = by_name[nm]
                wr = float(k.get("wire_conservation_ratio") or 0.0)
                bw = float(k.get("implied_per_rank_bw_gbps") or 0.0)
                self.assertGreaterEqual(wr, 0.90, f"{nm} wireR too low: {wr}")
                self.assertLessEqual(wr, 1.12, f"{nm} wireR drifted high: {wr}")
                self.assertGreaterEqual(bw, 130.0, f"{nm} implied per-rank BW too low: {bw} GB/s")

    def test_prefill_fmoe_and_mla_physics_scaling(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import _resolve_image_op_geometry

        fmoe_op = {
            "name": "aiter_fmoe_fp8_stage1",
            "op_type": "fmoe",
            "params": {"experts_per_gpu": 32, "n_routed": 256, "moe_inter_local": 2048, "H": 7168},
        }
        fmoe_co = "/tmp/fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_64x256.co"
        c512, _, _, wt512 = _resolve_image_op_geometry(
            fmoe_op, co_path=fmoe_co, batch_tokens=512, hidden_dim=7168, top_k=8,
            kv_len=10240, elem_b=1, waves_per_cta=2, full_grid=False, fallback_loop_iters=8, phase="prefill",
        )
        c2048, _, _, _ = _resolve_image_op_geometry(
            fmoe_op, co_path=fmoe_co, batch_tokens=2048, hidden_dim=7168, top_k=8,
            kv_len=10240, elem_b=1, waves_per_cta=2, full_grid=False, fallback_loop_iters=8, phase="prefill",
        )
        c8192, _, _, _ = _resolve_image_op_geometry(
            fmoe_op, co_path=fmoe_co, batch_tokens=8192, hidden_dim=7168, top_k=8,
            kv_len=8192, elem_b=1, waves_per_cta=2, full_grid=False, fallback_loop_iters=8, phase="prefill",
        )
        # EP conservation: M=512->128 tok/exp (2 m_tiles), M=2048->512 (8 m_tiles), M=8192->2048 (32 m_tiles)
        # Fused g1u1 tiles inter=2048 by 256 -> 8 N-tiles; 32 experts -> 512 / 2048 / 8192 CTAs (exact 4x steps!)
        self.assertEqual(c512, 512)
        self.assertEqual(c2048, 2048)
        self.assertEqual(c8192, 8192)
        # Fused 1-stage g1u1 loads gate+up+down = 32 * 3 * 2048 * 7168 = 1.409 GB
        self.assertGreater(wt512, 1300 * 1024 * 1024)

        mla_op = {
            "name": "mla_core_attention",
            "op_type": "mla_attn",
            "params": {"heads_local": 128, "kv_lora": 512, "qk_rope": 64, "kv_bpe": 1.03125},
        }
        mla_co = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co",
            "fwd_hd192x128_bf16_rtz.co",
        )
        m8192, sim_it, k_sc, _ = _resolve_image_op_geometry(
            mla_op, co_path=mla_co if os.path.isfile(mla_co) else "/tmp/fwd_hd192x128_bf16_rtz.co",
            batch_tokens=8192, hidden_dim=7168, top_k=8, kv_len=8192, elem_b=2,
            waves_per_cta=2, full_grid=False, fallback_loop_iters=8, phase="prefill",
        )
        # Full MHA Prefill FMHA: ceil(8192/128) * 128 = 8192 CTAs (NOT 1024), BLOCK_N=128 -> eff_iters=32 -> k_sc=4.0
        self.assertEqual(m8192, 8192)
        self.assertEqual(sim_it, 8)
        self.assertAlmostEqual(k_sc, 4.0, places=2)


if __name__ == "__main__":
    unittest.main()




