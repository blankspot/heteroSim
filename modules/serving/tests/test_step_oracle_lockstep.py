"""Regression tests for Direction B unified Stage 4e HeteroSimStepOracle integration."""

import unittest

from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle
from modules.kernel_isa.src.lockstep_layer import apply_lockstep_closed_loop_to_step
from modules.serving.src.step_oracle import HeteroSimStepOracle


class _StubCycleCache:
    """Minimal stub implementing the single-truth full-lockstep CycleOracle interface."""

    def __init__(self, *, lockstep_ok: bool = True) -> None:
        self.oracle_mode = "cycle"
        self.lockstep_layer = True
        self.lockstep_scope = "decode"
        self.lockstep_full_grid = True
        self.lockstep_precision = "exhaustive"
        self.io_mode = "microarch"
        self.max_concurrent_sims = 1
        self._last_lockstep_error = "" if lockstep_ok else "simulated_cpp_timeout"
        self._lockstep_ok = lockstep_ok
        self.single_op_calls = 0
        self.strict_comm_calls = 0
        self.full_lockstep_calls = 0
        self.last_full_ls_kwargs = {}
        self.recorded_telemetry = []

    def run_real_co(self, *args, **kwargs):
        self.single_op_calls += 1
        return {"us": 5.0}

    def run_operator(self, *args, **kwargs):
        self.single_op_calls += 1
        return {"us": 2.0}

    def run_synthetic_stream(self, *args, **kwargs):
        self.single_op_calls += 1
        return {"us": 1.5}

    def run_glue_stream(self, *args, **kwargs):
        self.single_op_calls += 1
        return 1.5

    def run_mla_stage1_stage2_persistent(self, *args, **kwargs):
        self.single_op_calls += 1
        return 8.0

    def run_paged_mla_decode(self, *args, **kwargs):
        self.single_op_calls += 1
        return {"us": 8.0}

    def run_xgmi_comm(self, *args, **kwargs):
        self.strict_comm_calls += 1
        return 12.0

    def run_collective_io(self, *args, **kwargs):
        self.strict_comm_calls += 1
        return {"us": 15.0}

    def eval_full_lockstep_step(self, **kwargs):
        self.full_lockstep_calls += 1
        self.last_full_ls_kwargs = dict(kwargs)
        if not self._lockstep_ok:
            return None
        n_d = int(kwargs.get("n_d", 1))
        n_m = int(kwargs.get("n_m", 2))
        kv_act = float(kwargs.get("kv_len_actual", 2048.0) or 2048.0)
        kv_scale = 0.15 + 0.85 * (kv_act / 2048.0)
        return {
            "valid": True,
            "tot_proj": 10.0 * (n_d + n_m),
            "tot_attn": 20.0 * (n_d + n_m) * kv_scale,
            "tot_ffn": 35.0 * (n_d + n_m),
            "tot_glue": 5.0 * (n_d + n_m),
            "tot_comm": 30.0 * n_m,
            "lm_head_us": 12.0,
            "sample_us": 3.0,
            "mtp_draft_us": 0.0,
            "multi_stream_saved_us": 8.0 * n_m,
            "lockstep_skew_us": 2.5 * n_m,
            "cross_kernel_hit_rate_pct": 36.5,
            "source": "unified_full_lockstep_single_truth",
        }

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
    def test_single_truth_full_lockstep_skips_all_single_op_sims(self) -> None:
        for with_graph in (False, True):
            cache = _StubCycleCache(lockstep_ok=True)
            oracle = _make_oracle(cache, parallel="ep8", with_graph=with_graph)
            res = oracle.eval_step(
                dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
                avg_dec_kv=2048, avg_pf_kv=0,
            )
            self.assertTrue(res["lockstep_applied"], f"with_graph={with_graph}")
            self.assertEqual(res["lockstep_fallback_reason"], "")
            self.assertEqual(cache.full_lockstep_calls, 1)
            self.assertEqual(
                cache.single_op_calls, 0,
                f"Single-GPU per-op sims must NEVER run in cycle full-lockstep mode (with_graph={with_graph})",
            )
            self.assertEqual(
                cache.strict_comm_calls, 0,
                f"Strict per-op comm must NEVER run in cycle full-lockstep mode (with_graph={with_graph})",
            )
            # 2 MoE layers * 30.0 us direct full-lockstep comm = 60 us = 0.06 ms
            self.assertAlmostEqual(res["comm_ms"], 0.06, places=4)
            self.assertAlmostEqual(res["lockstep_l2_hit_pct"], 36.5, places=2)
            self.assertGreater(res["multi_stream_saved_ms"], 0.0)

    def test_full_lockstep_kv_length_sensitivity(self) -> None:
        cache = _StubCycleCache(lockstep_ok=True)
        oracle = _make_oracle(cache, parallel="ep8")
        r_short = oracle.eval_step(
            dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
            avg_dec_kv=1024, avg_pf_kv=0,
        )
        r_long = oracle.eval_step(
            dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
            avg_dec_kv=8192, avg_pf_kv=0,
        )
        self.assertGreater(r_long["gpu_ms"], r_short["gpu_ms"])
        self.assertEqual(cache.single_op_calls, 0)

    def test_fail_fast_when_full_lockstep_fails(self) -> None:
        cache = _StubCycleCache(lockstep_ok=False)
        oracle = _make_oracle(cache, parallel="ep8")
        with self.assertRaises(RuntimeError) as ctx:
            oracle.eval_step(
                dec_seqs=16, dec_seqs_max_rank=16, pf_tokens=0, pf_tok_max_rank=0,
                avg_dec_kv=512, avg_pf_kv=0,
            )
        self.assertIn("simulated_cpp_timeout", str(ctx.exception))
        self.assertEqual(cache.single_op_calls, 0)
        self.assertEqual(cache.strict_comm_calls, 0)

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
