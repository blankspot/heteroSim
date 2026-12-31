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


if __name__ == "__main__":
    unittest.main()

