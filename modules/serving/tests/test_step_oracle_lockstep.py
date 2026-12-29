"""Regression tests for Direction B unified Stage 4e HeteroSimStepOracle integration."""

import unittest

from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle
from modules.kernel_isa.src.lockstep_layer import apply_lockstep_closed_loop_to_step
from modules.serving.src.step_oracle import HeteroSimStepOracle


class _StubCycleCache:
    """Minimal stub implementing the CycleOracle interface exercised by HeteroSimStepOracle."""

    def __init__(self, *, lockstep_ok: bool = True, megamoe_fused: bool = False) -> None:
        self.oracle_mode = "cycle"
        self.lockstep_layer = True
        self.lockstep_scope = "decode"
        self.lockstep_full_grid = False
        self.io_mode = "microarch"
        self.max_concurrent_sims = 1
        self._last_lockstep_error = "" if lockstep_ok else "simulated_cpp_timeout"
        self._lockstep_ok = lockstep_ok
        self._megamoe_fused = megamoe_fused
        self.strict_comm_calls = 0
        self.stage4e_calls = 0
        self.recorded_telemetry = []

    def run_real_co(self, *args, **kwargs):
        return {"us": 5.0}

    def run_operator(self, *args, **kwargs):
        return {"us": 2.0}

    def run_synthetic_stream(self, *args, **kwargs):
        return {"us": 1.5}

    def run_glue_stream(self, *args, **kwargs):
        return 1.5

    def run_mla_stage1_stage2_persistent(self, *args, **kwargs):
        return 8.0

    def run_paged_mla_decode(self, *args, **kwargs):
        return {"us": 8.0}

    def run_xgmi_comm(self, *args, **kwargs):
        self.strict_comm_calls += 1
        return 12.0

    def run_collective_io(self, *args, **kwargs):
        self.strict_comm_calls += 1
        return {"us": 15.0}

    def eval_lockstep_layer_closed_loop(self, **kwargs):
        self.stage4e_calls += 1
        if not self._lockstep_ok:
            return {"valid": False, "error": self._last_lockstep_error}
        moe_entry = {
            "simulated_layers": 1,
            "mean_l2_mall_hit_rate_pct": 40.0,
            "mean_comm_arrival_skew_us": 2.0,
            "mean_comm_finish_tail_us": 1.0,
            "total_comm_arrival_skew_us": 2.0,
            "total_comm_finish_tail_us": 1.0,
            "mean_comm_max_dur_us": 30.0,
            "total_comm_max_dur_us": 30.0,
        }
        if self._megamoe_fused:
            moe_entry["megamoe_fused_active"] = True
            moe_entry["mean_megamoe_fused_ffn_comm_us"] = 85.0
        return {
            "valid": True,
            "cross_kernel_cache_hit_rate_pct": 40.0,
            "by_kind": {
                "dense": {
                    "simulated_layers": 1,
                    "mean_l2_mall_hit_rate_pct": 40.0,
                    "mean_comm_arrival_skew_us": 1.0,
                    "mean_comm_finish_tail_us": 0.0,
                    "total_comm_arrival_skew_us": 1.0,
                    "total_comm_finish_tail_us": 0.0,
                    "mean_comm_max_dur_us": 18.0,
                    "total_comm_max_dur_us": 18.0,
                },
                "moe": moe_entry,
            },
        }

    def apply_lockstep_closed_loop(self, **kwargs):
        return apply_lockstep_closed_loop_to_step(**kwargs)

    def record_lockstep_step_telemetry(self, adj):
        self.recorded_telemetry.append(adj)


def _make_oracle(cache, *, parallel="ep8", quick_reduce_quant="none", with_graph=False):
    bundle = build_framework_bundle(
        mode="fast",
        profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel=parallel,
    )
    gpu_cfg = create_operator_oracle(mode="fast").get_gpu_config("mi300x", eff_gpus=8)
    gpu_cfg["num_gpus"] = 8
    model = dict(bundle.model_spec, dense_layers=1, moe_layers=2, num_layers=3)
    profile = dict(bundle.framework_profile)
    profile.update({
        "quick_reduce_quant": quick_reduce_quant,
        "quick_reduce_threshold_bytes": 1024,
        "tbo_enabled": False,
        "dbo_enabled": False,
        "hip_graph_mode": "none",
    })
    return HeteroSimStepOracle(
        cache=cache,
        model=model,
        gpu=gpu_cfg,
        profile=profile,
        parallel=parallel,
        exec_graph=bundle.execution_graph if with_graph else None,
    )


class TestStepOracleDirectionBLockstep(unittest.TestCase):
    def test_skips_redundant_strict_comm_when_stage4e_covers_decode(self) -> None:
        for with_graph in (False, True):
            cache = _StubCycleCache(lockstep_ok=True)
            oracle = _make_oracle(cache, parallel="ep8", with_graph=with_graph)
            res = oracle.eval_step(
                dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
                avg_dec_kv=512, avg_pf_kv=0,
            )
            self.assertTrue(res["lockstep_applied"], f"with_graph={with_graph}")
            self.assertTrue(res["lockstep_applied"])
            self.assertEqual(res["lockstep_fallback_reason"], "")
            self.assertEqual(cache.stage4e_calls, 1)
            self.assertEqual(
                cache.strict_comm_calls, 0,
                f"Strict per-op comm must be skipped when Stage 4e covers phase (with_graph={with_graph})",
            )
            # 2 MoE layers * 30.0 us direct Stage 4e comm = 60 us = 0.06 ms (no TP on pure ep8)
            self.assertAlmostEqual(res["comm_ms"], 0.06, places=4)

    def test_quick_reduce_uncovered_overhead_preserved_under_stage4e(self) -> None:
        cache_no_qr = _StubCycleCache(lockstep_ok=True)
        oracle_no_qr = _make_oracle(cache_no_qr, parallel="tp8", quick_reduce_quant="none")
        res_no_qr = oracle_no_qr.eval_step(
            dec_seqs=32, dec_seqs_max_rank=32, pf_tokens=0, pf_tok_max_rank=0,
            avg_dec_kv=512, avg_pf_kv=0,
        )

        cache_qr = _StubCycleCache(lockstep_ok=True)
        oracle_qr = _make_oracle(cache_qr, parallel="tp8", quick_reduce_quant="int4")
        res_qr = oracle_qr.eval_step(
            dec_seqs=32, dec_seqs_max_rank=32, pf_tokens=0, pf_tok_max_rank=0,
            avg_dec_kv=512, avg_pf_kv=0,
        )
        self.assertTrue(res_qr["lockstep_applied"])
        self.assertGreater(
            res_qr["comm_ms"], res_no_qr["comm_ms"],
            "QuickReduce codec_us + barrier_us must be preserved when Stage 4e replaces wire comm",
        )
        self.assertGreater(
            cache_qr.recorded_telemetry[-1]["uncovered_comm_preserved_us"], 0.0,
        )

    def test_on_demand_strict_fallback_when_stage4e_fails(self) -> None:
        cache = _StubCycleCache(lockstep_ok=False)
        oracle = _make_oracle(cache, parallel="ep8")
        res = oracle.eval_step(
            dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
            avg_dec_kv=512, avg_pf_kv=0,
        )
        self.assertFalse(res["lockstep_applied"])
        self.assertEqual(res["lockstep_fallback_reason"], "simulated_cpp_timeout")
        self.assertGreater(cache.strict_comm_calls, 0, "Failed Stage 4e must trigger on-demand strict fallback")
        self.assertGreater(res["comm_ms"], 0.0)

    def test_megamoe_fused_zero_double_counting(self) -> None:
        cache = _StubCycleCache(lockstep_ok=True, megamoe_fused=True)
        oracle = _make_oracle(cache, parallel="ep8")
        res = oracle.eval_step(
            dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
            avg_dec_kv=512, avg_pf_kv=0,
        )
        self.assertTrue(res["lockstep_applied"])
        self.assertEqual(cache.strict_comm_calls, 0)
        # Pure EP8 + MegaMoE fused -> MoE comm folded into FFN, dense has no TP -> comm_ms == 0.0
        self.assertAlmostEqual(res["comm_ms"], 0.0, places=5)
        self.assertEqual(cache.recorded_telemetry[-1]["moe_ffn_comm_source"], "cpp_megamoe_v2_fused_direct")

    def test_co_override_priority_beats_mtp_and_skinny_defaults(self) -> None:
        cache = _StubCycleCache(lockstep_ok=False)
        called_cos = []
        orig_real = cache.run_real_co
        orig_mla = cache.run_mla_stage1_stage2_persistent

        def _rec_real(arch, co_name, *a, **kw):
            called_cos.append(co_name)
            return orig_real(arch, co_name, *a, **kw)

        def _rec_mla(arch, co_name, *a, **kw):
            called_cos.append(co_name)
            return orig_mla(arch, co_name, *a, **kw)

        cache.run_real_co = _rec_real
        cache.run_mla_stage1_stage2_persistent = _rec_mla
        oracle = _make_oracle(cache, parallel="ep8")
        # 1) _select_gemm_co_and_tile must honor co_override even at M <= 16 (never fall back to gemm_fp8_skinny)
        co_m4, _ = oracle._select_gemm_co_and_tile(4, "fp8", co_override="/locked/triton_m16_aot.co")
        self.assertEqual(co_m4, "/locked/triton_m16_aot.co")
        # 2) _sim_mla_decode_op must honor co_override even when dec_q_len > 1 (never bypass to builtin mla_decode_mtp)
        oracle._sim_mla_decode_op(
            dec_seqs_rank=8, dec_q_len=2, hl=128, local_dec_kv=4096,
            kv_lora=512, qk_rope=64, v_dim=128, kv_bpe=1.0, fused_mla=True,
            co_override="/locked/mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co",
        )
        self.assertIn("/locked/mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co", called_cos)
        self.assertFalse(any("qseqlen4" in str(c) for c in called_cos), f"Unexpected qseqlen4 bypass: {called_cos}")

    def test_des_drain_tail_default_off_avoids_concurrency_drop_tail(self) -> None:
        from contracts import WorkloadSpec
        from modules.framework_graph import build_framework_bundle
        from modules.kernel_isa import create_operator_oracle
        from modules.serving import run_serving_simulation

        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        oracle = create_operator_oracle(mode="fast", microarch_mode="fast")
        wl_no_drain = WorkloadSpec(
            concurrencies=[16], isl=1024, osl=64, num_requests=64, warmup_reqs=None, drain_tail=False,
        )
        wl_drain = WorkloadSpec(
            concurrencies=[16], isl=1024, osl=64, num_requests=64, warmup_reqs=None, drain_tail=True,
        )
        r_no = run_serving_simulation(bundle, wl_no_drain, oracle, mode="cycle").results[0]
        r_dr = run_serving_simulation(bundle, wl_drain, oracle, mode="cycle").results[0]
        self.assertFalse(r_no["drain_tail"])
        self.assertTrue(r_dr["drain_tail"])
        self.assertLess(r_no["steps"], r_dr["steps"], "drain_tail=False must stop before draining tail requests")
        self.assertGreaterEqual(r_no["measured_reqs"], 16)
        self.assertAlmostEqual(r_no["eff_concurrency"], r_dr["eff_concurrency"], delta=1.5)

    def test_des_fine_grained_progress_and_cycle_oracle_context(self) -> None:
        import io
        import json
        import os
        from contextlib import redirect_stderr
        from unittest.mock import patch
        from contracts import WorkloadSpec
        from modules.framework_graph import build_framework_bundle
        from modules.kernel_isa import create_operator_oracle
        from modules.serving import run_serving_simulation

        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        oracle = create_operator_oracle(mode="fast", microarch_mode="fast")
        wl = WorkloadSpec(concurrencies=[8], isl=512, osl=32, num_requests=24, warmup_reqs=8, drain_tail=False)
        err_buf = io.StringIO()
        with patch.dict(os.environ, {"HETEROSIM_PROGRESS": "1"}):
            with redirect_stderr(err_buf):
                run_serving_simulation(bundle, wl, oracle, mode="cycle")
        events = [
            json.loads(line[len("__HSIM_PROGRESS__ "):])
            for line in err_buf.getvalue().splitlines()
            if line.startswith("__HSIM_PROGRESS__ ")
        ]
        des_events = [e for e in events if "步 " in str(e.get("graph_region", ""))]
        self.assertTrue(des_events, f"Expected fine-grained DES progress events, got: {events[:5]}")
        self.assertTrue(all("L4 Serving (cycle)" in str(e.get("stage", "")) for e in des_events))
        self.assertTrue(any("请求 " in str(e.get("graph_region", "")) for e in des_events))

        # Cycle oracle _emit_progress enriches graph_region with active DES step context + op category
        co_oracle = create_operator_oracle(mode="cycle", microarch_mode="fast")
        co_oracle._progress_enabled = True
        co_oracle.set_progress_context("稳态 · 步 42 · Decode (64 seqs, 8 seq/卡) · 请求 10/24")
        co_buf = io.StringIO()
        with redirect_stderr(co_buf):
            co_oracle._emit_progress("mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co")
        co_ev = json.loads(co_buf.getvalue().strip()[len("__HSIM_PROGRESS__ "):])
        self.assertIn("Attention / MLA", co_ev.get("graph_region", ""))
        self.assertIn("稳态 · 步 42", co_ev.get("graph_region", ""))

    def test_l4_to_l1_sim_tuning_overrides_apply_end_to_end(self) -> None:
        from contracts import ModuleModes, PipelineConfig, WorkloadSpec
        from orchestrator.pipeline import HeteroSimOrchestrator

        base_cfg = PipelineConfig(
            modes=ModuleModes(framework_graph="fast", kernel_isa="fast", microarch="fast", serving="cycle"),
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
            with_microscope=False,
            strict_layer_trace=False,
            lockstep_layer=False,
            workload=WorkloadSpec(concurrencies=[8], isl=512, osl=32, num_requests=16, warmup_reqs=4, drain_tail=False),
            sim_tuning={
                "moe_routing_model": "fixed_skew",
                "skew_prefill_mean": 1.05,
                "skew_decode_mean": 1.05,
                "skew_decode_std": 0.0,
                "l2_warm_residency_bonus": 0.25,
                "multi_stream_overlap_factor": 0.90,
            },
        )
        heavy_skew_cfg = PipelineConfig(
            modes=ModuleModes(framework_graph="fast", kernel_isa="fast", microarch="fast", serving="cycle"),
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
            with_microscope=False,
            strict_layer_trace=False,
            lockstep_layer=False,
            workload=WorkloadSpec(concurrencies=[8], isl=512, osl=32, num_requests=16, warmup_reqs=4, drain_tail=False),
            sim_tuning={
                "moe_routing_model": "fixed_skew",
                "skew_prefill_mean": 2.50,
                "skew_decode_mean": 2.50,
                "skew_decode_std": 0.0,
                "l2_warm_residency_bonus": 0.0,
                "multi_stream_overlap_factor": 0.0,
            },
        )
        r_low = HeteroSimOrchestrator(base_cfg).run().serving_report["results"][0]
        r_high = HeteroSimOrchestrator(heavy_skew_cfg).run().serving_report["results"][0]
        self.assertLess(r_low["moe_straggler_skew"], r_high["moe_straggler_skew"])
        self.assertLess(r_low["itl_mean_ms"], r_high["itl_mean_ms"])


if __name__ == "__main__":
    unittest.main()
