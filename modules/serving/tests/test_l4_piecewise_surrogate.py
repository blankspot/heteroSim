#!/usr/bin/env python3
"""Tests for Layer 4 M3 PiecewiseStepSurrogate with discontinuity knots & 5% exact audit."""
from __future__ import annotations

import os
import sys
import time
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts.execution_disclosure import SCHEMA as DISCLOSURE_SCHEMA
from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle
from modules.serving.src.des_engine import SingleNodeServingDES
from modules.serving.src.step_oracle import HeteroSimStepOracle
from modules.serving.src.step_surrogate import (
    CODE_L4_M3_PIECEWISE_SURROGATE,
    PiecewiseStepSurrogate,
    extract_discontinuity_knots,
)
from orchestrator import cli as orch_cli


def _make_stub_result(step_ms: float, *, proj_ms: float = 0.0, attn_ms: float = 0.0,
                      ffn_ms: float = 0.0, glue_ms: float = 0.0, comm_ms: float = 0.0) -> dict:
    if proj_ms + attn_ms + ffn_ms + glue_ms + comm_ms == 0.0:
        proj_ms = step_ms * 0.30
        attn_ms = step_ms * 0.25
        ffn_ms = step_ms * 0.25
        glue_ms = step_ms * 0.10
        comm_ms = step_ms * 0.10
    gpu_ms = proj_ms + attn_ms + ffn_ms + glue_ms + comm_ms
    return {
        "proj_ms": proj_ms,
        "attn_ms": attn_ms,
        "ffn_ms": ffn_ms,
        "glue_ms": glue_ms,
        "comm_ms": comm_ms,
        "gpu_ms": gpu_ms,
        "step_ms": step_ms,
    }


def _rel_err_pct(a: float, b: float) -> float:
    denom = max(1e-12, abs(b))
    return 100.0 * abs(a - b) / denom


class TestPiecewiseStepSurrogate(unittest.TestCase):
    def test_knot_extraction_and_isolation(self):
        profile = {
            "hip_graph_buckets": [16, 32, 64, 128],
            "tbo_enabled": True,
            "mori_overlap_mode": "tbo-sdma",
            "tbo_min_batch_size": 8,
            "quick_reduce_threshold_bytes": 1048576,
            "one_to_two_stage_threshold_bytes": 524288,
            "spec_disable_by_batch_size": 12,
        }
        exec_graph = {
            "graph_capture_and_jit": {"capture_buckets": [8, 16, 32, 64, 128]},
            "comm_micro_mechanisms": {
                "custom_all_reduce": {
                    "one_to_two_stage_threshold_bytes": 524288,
                    "quick_reduce_threshold_bytes": 1048576,
                }
            },
        }
        gpu = {"cus": 304, "mla_qh": 16, "gemm_tile": (64, 128, 128), "fmoe_tile": (32, 256, 128)}
        model = {"H": 4096, "n_heads": 64, "attn_type": "mla"}
        topo = {"attn_tp_size": 1}

        knots = extract_discontinuity_knots(profile, exec_graph, gpu, model, topo)
        self.assertEqual(knots["hip_graph_buckets"], (8, 16, 32, 64, 128))
        self.assertEqual(knots["tbo_min_batch_size"], 8)
        self.assertEqual(knots["quick_reduce_threshold_bytes"], 1048576)
        self.assertEqual(knots["one_to_two_stage_threshold_bytes"], 524288)
        self.assertEqual(knots["spec_disable_by_batch_size"], 12)
        self.assertIn(262144, knots["oneshot_p2p_thresholds_bytes"])
        self.assertIn(524288, knots["oneshot_p2p_thresholds_bytes"])
        self.assertEqual(knots["cu_wave_step"], 304)

        sur = PiecewiseStepSurrogate(
            profile=profile, exec_graph=exec_graph, gpu=gpu, model=model, topology=topo,
            audit_rate=0.0, seed=7,
        )

        base = {
            "dec_seqs": 10,
            "dec_seqs_rank": 10,
            "pf_tokens": 0,
            "pf_tok_rank": 0,
            "avg_dec_kv": 4096.0,
            "avg_pf_kv": 0.0,
            "dec_q_len": 1,
            "raw_tokens_rank": 10,
            "padded_tokens_rank": 16,
            "graph_mode": "full_graph",
            "use_mtp": False,
            "is_pure_decode": True,
            "is_mixed": False,
            "comm_bytes": 400000,
        }

        # 1. hip_graph_buckets boundary (16 vs 32)
        f_b1 = dict(base, raw_tokens_rank=16, padded_tokens_rank=16)
        f_b2 = dict(base, raw_tokens_rank=17, padded_tokens_rank=32)
        self.assertNotEqual(sur.regime_key(f_b1), sur.regime_key(f_b2))

        # 2. tbo_min_batch_size boundary (7 vs 8)
        f_t1 = dict(base, dec_seqs=7, dec_seqs_rank=7, raw_tokens_rank=7, padded_tokens_rank=8)
        f_t2 = dict(base, dec_seqs=8, dec_seqs_rank=8, raw_tokens_rank=8, padded_tokens_rank=8)
        self.assertNotEqual(sur.regime_key(f_t1), sur.regime_key(f_t2))
        self.assertNotEqual(sur.regime_key(f_t1)[2], sur.regime_key(f_t2)[2])

        # 3. quick_reduce_threshold_bytes boundary (< 1 MiB vs >= 1 MiB)
        f_q1 = dict(base, comm_bytes=1048575)
        f_q2 = dict(base, comm_bytes=1048576)
        self.assertNotEqual(sur.regime_key(f_q1), sur.regime_key(f_q2))
        self.assertNotEqual(sur.regime_key(f_q1)[3], sur.regime_key(f_q2)[3])

        # 4. one_to_two_stage_threshold_bytes boundary (< 512 KiB vs >= 512 KiB)
        f_o1 = dict(base, comm_bytes=524287)
        f_o2 = dict(base, comm_bytes=524288)
        self.assertNotEqual(sur.regime_key(f_o1), sur.regime_key(f_o2))
        self.assertNotEqual(sur.regime_key(f_o1)[3], sur.regime_key(f_o2)[3])

        # 5. spec_disable_by_batch_size boundary (12 vs 13)
        f_s1 = dict(base, dec_seqs=12, dec_seqs_rank=12, raw_tokens_rank=12, padded_tokens_rank=16, use_mtp=True)
        f_s2 = dict(base, dec_seqs=13, dec_seqs_rank=13, raw_tokens_rank=13, padded_tokens_rank=16, use_mtp=False)
        self.assertNotEqual(sur.regime_key(f_s1), sur.regime_key(f_s2))
        self.assertNotEqual(sur.regime_key(f_s1)[4], sur.regime_key(f_s2)[4])
        # Even with same use_mtp flag, crossing spec_disable_by_batch_size splits cells
        f_s2_same_flag = dict(f_s2, use_mtp=True)
        self.assertNotEqual(sur.regime_key(f_s1)[4], sur.regime_key(f_s2_same_flag)[4])

        # 6. OneShot P2P threshold (256 KiB vs 256 KiB + 1)
        f_p1 = dict(base, comm_bytes=262144)
        f_p2 = dict(base, comm_bytes=262145)
        self.assertNotEqual(sur.regime_key(f_p1)[5], sur.regime_key(f_p2)[5])

        # 7. CU wave quantization step (76*4=304 vs 77*4=308)
        f_w1 = dict(base, dec_seqs=76, dec_seqs_rank=76, raw_tokens_rank=76, padded_tokens_rank=128)
        f_w2 = dict(base, dec_seqs=77, dec_seqs_rank=77, raw_tokens_rank=77, padded_tokens_rank=128)
        self.assertNotEqual(sur.regime_key(f_w1)[6], sur.regime_key(f_w2)[6])

        # Confirm NO interpolation occurs across ANY knot boundary: exact_fn called twice per pair!
        for pair in ((f_b1, f_b2), (f_t1, f_t2), (f_q1, f_q2), (f_o1, f_o2), (f_s1, f_s2), (f_p1, f_p2), (f_w1, f_w2)):
            s_pair = PiecewiseStepSurrogate(
                profile=profile, exec_graph=exec_graph, gpu=gpu, model=model, topology=topo,
                audit_rate=0.0, seed=1,
            )
            calls = [0]

            def _exact_lo():
                calls[0] += 1
                return _make_stub_result(10.0)

            def _exact_hi():
                calls[0] += 1
                return _make_stub_result(50.0)

            r_lo = s_pair.query(pair[0], _exact_lo)
            r_hi = s_pair.query(pair[1], _exact_hi)
            self.assertEqual(calls[0], 2, f"Expected exact call on both sides of knot, got {calls[0]}")
            self.assertEqual(r_lo["step_ms"], 10.0)
            self.assertEqual(r_hi["step_ms"], 50.0)
            self.assertEqual(s_pair.get_stats()["surrogate_hits"], 0)
            self.assertEqual(s_pair.get_stats()["cell_count"], 2)

    def test_bounded_interpolation_and_extrapolation_rejection(self):
        sur = PiecewiseStepSurrogate(
            profile={"hip_graph_buckets": [64]},
            gpu={"cus": 304, "mla_qh": 16},
            model={"H": 4096, "n_heads": 64, "attn_type": "mla"},
            audit_rate=0.0,
            max_interp_radius=0.30,
            max_extrap_radius=0.05,
        )
        calls = [0]

        def _linear_eval(kv: float):
            def _fn():
                calls[0] += 1
                return _make_stub_result(
                    10.0 + 0.001 * kv,
                    proj_ms=3.0,
                    attn_ms=0.001 * kv,
                    ffn_ms=4.0,
                    glue_ms=1.5,
                    comm_ms=1.5,
                )
            return _fn

        def _feat(kv: float) -> dict:
            return {
                "dec_seqs": 32,
                "dec_seqs_rank": 32,
                "pf_tokens": 0,
                "pf_tok_rank": 0,
                "avg_dec_kv": kv,
                "avg_pf_kv": 0.0,
                "dec_q_len": 1,
                "raw_tokens_rank": 32,
                "padded_tokens_rank": 64,
                "graph_mode": "full_graph",
                "use_mtp": False,
                "is_pure_decode": True,
                "is_mixed": False,
            }

        # Seed two anchors spanning [8000, 10000]
        r0 = sur.query(_feat(8000.0), _linear_eval(8000.0))
        r1 = sur.query(_feat(10000.0), _linear_eval(10000.0))
        self.assertEqual(calls[0], 2)
        self.assertAlmostEqual(r0["step_ms"], 18.0, places=6)
        self.assertAlmostEqual(r1["step_ms"], 20.0, places=6)

        # Interior query: MUST hit surrogate and match 1D linear interpolation exactly!
        rm = sur.query(_feat(9000.0), _linear_eval(9000.0))
        self.assertEqual(calls[0], 2)
        self.assertAlmostEqual(rm["step_ms"], 19.0, places=6)
        self.assertAlmostEqual(rm["attn_ms"], 9.0, places=6)
        self.assertAlmostEqual(rm["proj_ms"], 3.0, places=6)

        # Out-of-range extrapolation (15000 is 33% beyond hi=10000 > max_extrap_radius=5%):
        # MUST reject extrapolation, invoke exact oracle, and add a new anchor!
        ro = sur.query(_feat(15000.0), _linear_eval(15000.0))
        self.assertEqual(calls[0], 3)
        self.assertAlmostEqual(ro["step_ms"], 25.0, places=6)
        self.assertEqual(sur.get_stats()["anchor_count"], 3)

    def test_circuit_breaker_trips_on_injected_discontinuity(self):
        sur = PiecewiseStepSurrogate(
            profile={"hip_graph_buckets": [64]},
            gpu={"cus": 304, "mla_qh": 16},
            model={"H": 4096, "n_heads": 64, "attn_type": "mla"},
            audit_rate=0.05,
            error_budget=0.01,
            seed=123,
        )

        def _feat(kv: float) -> dict:
            return {
                "dec_seqs": 32,
                "dec_seqs_rank": 32,
                "pf_tokens": 0,
                "pf_tok_rank": 0,
                "avg_dec_kv": kv,
                "avg_pf_kv": 0.0,
                "dec_q_len": 1,
                "raw_tokens_rank": 32,
                "padded_tokens_rank": 64,
                "graph_mode": "full_graph",
                "use_mtp": False,
                "is_pure_decode": True,
                "is_mixed": False,
            }

        # Seed smooth anchors at 8000 and 10000 (~10.0 ms)
        sur.query(_feat(8000.0), lambda: _make_stub_result(10.0))
        sur.query(_feat(10000.0), lambda: _make_stub_result(10.0))

        # Inject a sharp +15% hidden discontinuity inside [8000, 10000]
        def _spiked_exact(kv: float):
            def _fn():
                val = 11.5 if 8500.0 <= kv <= 9500.0 else 10.0
                return _make_stub_result(val)
            return _fn

        # Query 250 interior points with 5% deterministic random audit -> catches spike with >99.999% prob
        for i in range(250):
            kv = 8600.0 + (i % 50) * 16.0  # all inside [8600, 9384]
            res = sur.query(_feat(kv), _spiked_exact(kv))
            if sur.auto_fallback_count >= 1:
                # Once tripped, every subsequent call must hit exact oracle and return 11.5
                self.assertAlmostEqual(res["step_ms"], 11.5, places=6)

        stats = sur.get_stats()
        self.assertGreaterEqual(stats["auto_fallback_count"], 1, f"Circuit breaker failed to trip: {stats}")
        self.assertGreaterEqual(stats["tripped_cell_count"], 1)
        self.assertGreater(stats["audit_count"], 0)
        self.assertGreater(stats["audit_max_err_pct"], 1.0)

        # Verify subsequent query on the tripped cell strictly uses exact oracle
        calls_before = sur.exact_calls
        res_after = sur.query(_feat(9000.0), _spiked_exact(9000.0))
        self.assertEqual(sur.exact_calls, calls_before + 1)
        self.assertAlmostEqual(res_after["step_ms"], 11.5, places=6)

        disc = sur.build_disclosure()
        self.assertEqual(disc["schema"], DISCLOSURE_SCHEMA)
        self.assertEqual(disc["layer"], "L4")
        self.assertEqual(disc["stage"], "L4")
        self.assertEqual(disc["code"], CODE_L4_M3_PIECEWISE_SURROGATE)
        self.assertEqual(disc["kind"], "approximation")
        self.assertGreaterEqual(disc["quantification"]["auto_fallback_count"], 1)

    def test_default_off_identical_and_no_disclosure(self):
        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        oracle_a = create_operator_oracle(mode="fast")
        oracle_b = create_operator_oracle(mode="fast")
        gpu_a = oracle_a.get_gpu_config(bundle.gpu, eff_gpus=8)
        gpu_b = oracle_b.get_gpu_config(bundle.gpu, eff_gpus=8)
        gpu_a["num_gpus"] = 8
        gpu_b["num_gpus"] = 8

        so_default = HeteroSimStepOracle(
            oracle_a, bundle.model_spec, gpu_a, bundle.framework_profile, parallel="ep8", mtp_k=0
        )
        so_off = HeteroSimStepOracle(
            oracle_b, bundle.model_spec, gpu_b, bundle.framework_profile, parallel="ep8", mtp_k=0,
            enable_l4_surrogate=False,
        )
        self.assertFalse(so_default.enable_l4_surrogate)
        self.assertIsNone(so_default.surrogate)
        self.assertFalse(so_off.enable_l4_surrogate)
        self.assertIsNone(so_off.surrogate)

        des_default = SingleNodeServingDES(
            so_default, bundle.model_spec, gpu_a, bundle.framework_profile, parallel="ep8", seed=42
        )
        des_off = SingleNodeServingDES(
            so_off, bundle.model_spec, gpu_b, bundle.framework_profile, parallel="ep8", seed=42,
            enable_l4_surrogate=False,
        )

        r_def = des_default.run(concurrency=16, num_requests=32, isl=1024, osl=64)
        r_off = des_off.run(concurrency=16, num_requests=32, isl=1024, osl=64)
        self.assertEqual(r_def, r_off)
        self.assertNotIn("execution_disclosures", r_def)
        self.assertNotIn("execution_disclosures", r_off)
        self.assertFalse(
            any(d.get("code") == CODE_L4_M3_PIECEWISE_SURROGATE for d in so_default.get_execution_disclosures())
        )

    def test_1024_concurrency_des_accuracy_disclosure_and_speedup(self):
        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        # Ensure clean 1024-concurrency run on 8x MI300X with realistic token budget
        prof = dict(bundle.framework_profile)
        prof["max_running_requests"] = 1024
        prof["hip_graph_buckets"] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

        oracle_base = create_operator_oracle(mode="fast")
        oracle_sur = create_operator_oracle(mode="fast")
        # Use strict_layer_trace=True so step_memo doesn't mask continuous surrogate benefits
        oracle_base.strict_layer_trace = True
        oracle_sur.strict_layer_trace = True

        gpu_base = oracle_base.get_gpu_config(bundle.gpu, eff_gpus=8)
        gpu_sur = oracle_sur.get_gpu_config(bundle.gpu, eff_gpus=8)
        gpu_base["num_gpus"] = 8
        gpu_sur["num_gpus"] = 8

        so_base = HeteroSimStepOracle(
            oracle_base, bundle.model_spec, gpu_base, prof, parallel="ep8", mtp_k=0,
            enable_l4_surrogate=False,
        )
        so_sur = HeteroSimStepOracle(
            oracle_sur, bundle.model_spec, gpu_sur, prof, parallel="ep8", mtp_k=0,
            enable_l4_surrogate=True,
            surrogate_audit_rate=0.05,
            surrogate_error_budget=0.01,
            surrogate_seed=42,
        )

        # Explicitly supply ample KV budget for 1024 concurrent seqs (isl=128, osl=32)
        hbm_1024 = {
            "dp_ranks": 1,
            "max_tokens_per_gpu": 512000,
            "total_cluster_kv_tokens": 512000,
        }

        des_base = SingleNodeServingDES(
            so_base, bundle.model_spec, gpu_base, prof, parallel="ep8", seed=42, hbm_budget=hbm_1024
        )
        des_sur = SingleNodeServingDES(
            so_sur, bundle.model_spec, gpu_sur, prof, parallel="ep8", seed=42, hbm_budget=hbm_1024
        )

        # Measure exact baseline vs surrogate on 1024-concurrency closed-loop DES
        t0 = time.perf_counter()
        res_base = des_base.run(
            mode="closed-loop", concurrency=1024, num_requests=1280, isl=128, osl=32, warmup_reqs=128,
        )
        t_base = time.perf_counter() - t0

        t1 = time.perf_counter()
        res_sur = des_sur.run(
            mode="closed-loop", concurrency=1024, num_requests=1280, isl=128, osl=32, warmup_reqs=128,
        )
        t_sur = time.perf_counter() - t1

        # Verify TTFT, TPOT (itl_mean_ms), and Throughput (out_tok_s_gpu, tot_tok_s_gpu) error <= 1.0%
        ttft_err = _rel_err_pct(res_sur["ttft_p50_ms"], res_base["ttft_p50_ms"])
        tpot_err = _rel_err_pct(res_sur["itl_mean_ms"], res_base["itl_mean_ms"])
        tput_out_err = _rel_err_pct(res_sur["out_tok_s_gpu"], res_base["out_tok_s_gpu"])
        tput_tot_err = _rel_err_pct(res_sur["tot_tok_s_gpu"], res_base["tot_tok_s_gpu"])

        self.assertIn("execution_disclosures", res_sur)
        m3_entries = [
            d for d in res_sur["execution_disclosures"]
            if d.get("code") == CODE_L4_M3_PIECEWISE_SURROGATE
        ]
        self.assertEqual(len(m3_entries), 1)
        m3 = m3_entries[0]
        self.assertEqual(m3["schema"], "hsim.execution_disclosure.v1")
        self.assertEqual(m3["layer"], "L4")
        self.assertEqual(m3["stage"], "L4")
        self.assertEqual(m3["kind"], "approximation")

        q = m3["quantification"]
        for req_key in (
            "policy",
            "error_budget_pct",
            "total_queries",
            "surrogate_hits",
            "exact_calls",
            "audit_count",
            "audit_rate",
            "audit_p95_err_pct",
            "audit_max_err_pct",
            "auto_fallback_count",
            "knot_count",
        ):
            self.assertIn(req_key, q)
        self.assertEqual(q["policy"], "M3")
        self.assertEqual(q["error_budget_pct"], 1.0)
        self.assertEqual(q["audit_rate"], 0.05)
        self.assertGreater(q["knot_count"], 0)
        self.assertGreater(q["total_queries"], 0)

        speedup = t_base / max(1e-9, t_sur)
        print(
            f"[M3 1024-conc DES] ttft_err={ttft_err:.4f}% tpot_err={tpot_err:.4f}% "
            f"out_tput_err={tput_out_err:.4f}% tot_tput_err={tput_tot_err:.4f}% | "
            f"hit_rate={q['hit_rate_pct']:.2f}% ({q['surrogate_hits']}/{q['total_queries']}) "
            f"audits={q['audit_count']} p95_err={q['audit_p95_err_pct']:.4f}% "
            f"max_err={q['audit_max_err_pct']:.4f}% fallbacks={q['auto_fallback_count']} | "
            f"base={t_base:.4f}s sur={t_sur:.4f}s speedup={speedup:.2f}x"
        )

        self.assertLessEqual(ttft_err, 1.0, f"TTFT error {ttft_err:.4f}% > 1.0%")
        self.assertLessEqual(tpot_err, 1.0, f"TPOT error {tpot_err:.4f}% > 1.0%")
        self.assertLessEqual(tput_out_err, 1.0, f"Output throughput error {tput_out_err:.4f}% > 1.0%")
        self.assertLessEqual(tput_tot_err, 1.0, f"Total throughput error {tput_tot_err:.4f}% > 1.0%")
        self.assertGreaterEqual(q["hit_rate_pct"], 75.0, f"Hit rate {q['hit_rate_pct']}% < 75.0%")

    def test_4096_concurrency_des_accuracy_disclosure_and_hot_path_speed(self):
        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        prof = dict(bundle.framework_profile)
        prof["max_running_requests"] = 4096
        prof["hip_graph_buckets"] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

        oracle_base = create_operator_oracle(mode="fast")
        oracle_sur = create_operator_oracle(mode="fast")
        oracle_base.strict_layer_trace = True
        oracle_sur.strict_layer_trace = True

        gpu_base = oracle_base.get_gpu_config(bundle.gpu, eff_gpus=8)
        gpu_sur = oracle_sur.get_gpu_config(bundle.gpu, eff_gpus=8)
        gpu_base["num_gpus"] = 8
        gpu_sur["num_gpus"] = 8

        so_base = HeteroSimStepOracle(
            oracle_base, bundle.model_spec, gpu_base, prof, parallel="ep8", mtp_k=0,
            enable_l4_surrogate=False,
        )
        so_sur = HeteroSimStepOracle(
            oracle_sur, bundle.model_spec, gpu_sur, prof, parallel="ep8", mtp_k=0,
            enable_l4_surrogate=True,
            surrogate_audit_rate=0.05,
            surrogate_error_budget=0.01,
            surrogate_seed=42,
        )
        hbm_4096 = {
            "dp_ranks": 1,
            "max_tokens_per_gpu": 4096 * 144 * 2,
            "total_cluster_kv_tokens": 4096 * 144 * 2,
        }

        des_base = SingleNodeServingDES(
            so_base, bundle.model_spec, gpu_base, prof, parallel="ep8", seed=42, hbm_budget=hbm_4096
        )
        des_sur = SingleNodeServingDES(
            so_sur, bundle.model_spec, gpu_sur, prof, parallel="ep8", seed=42, hbm_budget=hbm_4096
        )

        # Time exact oracle calls vs surrogate queries inside the real C=4096 run.
        orig_q = so_sur.surrogate.query
        t_q = [0.0]
        t_ex = [0.0]
        n_q = [0]
        n_ex = [0]

        def _timed_q(features, exact_fn, components_fn=None):
            n_q[0] += 1

            def _timed_ex():
                n_ex[0] += 1
                te0 = time.perf_counter()
                r = exact_fn()
                t_ex[0] += time.perf_counter() - te0
                return r

            tq0 = time.perf_counter()
            r = orig_q(features, _timed_ex, components_fn=components_fn)
            t_q[0] += time.perf_counter() - tq0
            return r

        so_sur.surrogate.query = _timed_q

        t0 = time.perf_counter()
        res_base = des_base.run(
            mode="closed-loop", concurrency=4096, num_requests=4352, isl=128, osl=16, warmup_reqs=256,
        )
        t_base = time.perf_counter() - t0

        t1 = time.perf_counter()
        res_sur = des_sur.run(
            mode="closed-loop", concurrency=4096, num_requests=4352, isl=128, osl=16, warmup_reqs=256,
        )
        t_sur = time.perf_counter() - t1

        ttft_err = _rel_err_pct(res_sur["ttft_p50_ms"], res_base["ttft_p50_ms"])
        tpot_err = _rel_err_pct(res_sur["itl_mean_ms"], res_base["itl_mean_ms"])
        tput_out_err = _rel_err_pct(res_sur["out_tok_s_gpu"], res_base["out_tok_s_gpu"])
        tput_tot_err = _rel_err_pct(res_sur["tot_tok_s_gpu"], res_base["tot_tok_s_gpu"])

        self.assertIn("execution_disclosures", res_sur)
        m3_entries = [
            d for d in res_sur["execution_disclosures"]
            if d.get("code") == CODE_L4_M3_PIECEWISE_SURROGATE
        ]
        self.assertEqual(len(m3_entries), 1)
        q = m3_entries[0]["quantification"]

        avg_sur_us = ((t_q[0] - t_ex[0]) / max(1, n_q[0])) * 1e6
        avg_exact_us = (t_ex[0] / max(1, n_ex[0])) * 1e6

        # Isolated 2D (20-anchor) surrogate query latency check
        sur_iso = PiecewiseStepSurrogate(
            profile=prof, gpu=gpu_sur, model=bundle.model_spec, audit_rate=0.0, seed=42,
        )
        stub = _make_stub_result(7.5)
        for i in range(20):
            sur_iso.query({
                "dec_seqs": 0, "dec_seqs_rank": 0,
                "pf_tokens": 2000 + i * 20, "pf_tok_rank": 2000 + i * 20,
                "avg_dec_kv": 0.0, "avg_pf_kv": 128.0 + (i % 5) * 4.0,
                "dec_q_len": 1, "raw_tokens_rank": 2000 + i * 20, "padded_tokens_rank": 4096,
                "graph_mode": "eager", "use_mtp": False,
                "is_pure_decode": False, "is_mixed": False,
            }, lambda: stub)
        qf = {
            "dec_seqs": 0, "dec_seqs_rank": 0,
            "pf_tokens": 2190, "pf_tok_rank": 2190,
            "avg_dec_kv": 0.0, "avg_pf_kv": 134.0,
            "dec_q_len": 1, "raw_tokens_rank": 2190, "padded_tokens_rank": 4096,
            "graph_mode": "eager", "use_mtp": False,
            "is_pure_decode": False, "is_mixed": False,
        }
        iso_n = 5000
        ti0 = time.perf_counter()
        for _ in range(iso_n):
            sur_iso.query(qf, lambda: stub)
        iso_us = ((time.perf_counter() - ti0) / iso_n) * 1e6

        print(
            f"[M3 4096-conc DES] ttft_err={ttft_err:.4f}% tpot_err={tpot_err:.4f}% "
            f"out_tput_err={tput_out_err:.4f}% tot_tput_err={tput_tot_err:.4f}% | "
            f"hit_rate={q['hit_rate_pct']:.2f}% ({q['surrogate_hits']}/{q['total_queries']}) "
            f"audits={q['audit_count']} fallbacks={q['auto_fallback_count']} | "
            f"avg_sur={avg_sur_us:.2f}us/q avg_exact={avg_exact_us:.2f}us/call iso_2d={iso_us:.2f}us/q | "
            f"base={t_base:.4f}s sur={t_sur:.4f}s ({t_base / max(1e-9, t_sur):.2f}x)"
        )

        self.assertLessEqual(ttft_err, 1.0, f"TTFT error {ttft_err:.4f}% > 1.0%")
        self.assertLessEqual(tpot_err, 1.0, f"TPOT error {tpot_err:.4f}% > 1.0%")
        self.assertLessEqual(tput_out_err, 1.0, f"Output throughput error {tput_out_err:.4f}% > 1.0%")
        self.assertLessEqual(tput_tot_err, 1.0, f"Total throughput error {tput_tot_err:.4f}% > 1.0%")
        self.assertGreaterEqual(q["hit_rate_pct"], 75.0, f"Hit rate {q['hit_rate_pct']}% < 75.0%")
        self.assertLess(avg_sur_us, avg_exact_us, f"Surrogate overhead {avg_sur_us:.2f}us >= exact {avg_exact_us:.2f}us")
        self.assertLess(iso_us, 15.0, f"Isolated 2D surrogate query {iso_us:.2f}us/q >= 15.0us/q")

    def test_cli_accel_tier_argument(self):
        # Verify --accel-tier defaults to zero_loss and accepts near_lossless
        import argparse
        import contextlib
        import io

        ap = argparse.ArgumentParser()
        orch_cli._add_common_pipeline_args(ap)
        args_def = ap.parse_args([])
        self.assertEqual(args_def.accel_tier, "zero_loss")
        args_nl = ap.parse_args(["--accel-tier", "near_lossless"])
        self.assertEqual(args_nl.accel_tier, "near_lossless")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                ap.parse_args(["--accel-tier", "invalid_tier"])

        # Verify HSIM_ACCEL_TIER env propagation works cleanly and defaults back to OFF
        prev_tier = os.environ.get("HSIM_ACCEL_TIER")
        prev_en = os.environ.get("HSIM_ENABLE_L4_SURROGATE")
        try:
            bundle = build_framework_bundle(
                mode="fast",
                profile="inferencex_dsr1_mi300x_sglang_v0519",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
            )
            oracle = create_operator_oracle(mode="fast")
            gpu = oracle.get_gpu_config(bundle.gpu, eff_gpus=8)
            gpu["num_gpus"] = 8

            os.environ["HSIM_ACCEL_TIER"] = "near_lossless"
            os.environ.pop("HSIM_ENABLE_L4_SURROGATE", None)
            so_nl = HeteroSimStepOracle(oracle, bundle.model_spec, gpu, bundle.framework_profile, parallel="ep8")
            self.assertTrue(so_nl.enable_l4_surrogate)
            self.assertEqual(so_nl.accel_tier, "near_lossless")
            self.assertIsNotNone(so_nl.surrogate)

            os.environ["HSIM_ACCEL_TIER"] = "zero_loss"
            so_zl = HeteroSimStepOracle(oracle, bundle.model_spec, gpu, bundle.framework_profile, parallel="ep8")
            self.assertFalse(so_zl.enable_l4_surrogate)
            self.assertEqual(so_zl.accel_tier, "zero_loss")
            self.assertIsNone(so_zl.surrogate)
        finally:
            if prev_tier is None:
                os.environ.pop("HSIM_ACCEL_TIER", None)
            else:
                os.environ["HSIM_ACCEL_TIER"] = prev_tier
            if prev_en is None:
                os.environ.pop("HSIM_ENABLE_L4_SURROGATE", None)
            else:
                os.environ["HSIM_ENABLE_L4_SURROGATE"] = prev_en


if __name__ == "__main__":
    unittest.main(verbosity=2)
