"""Regression tests for prefill tail token explosion, exhaustive OOM sizing, and live C++ lockstep progress."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.io_oracle_mixin import L2IoCoSimMixin
from modules.kernel_isa.src.lockstep_layer import (
    build_default_layer_kernels,
    run_lockstep_layer_simulation,
)
from modules.kernel_isa.src.resource_planner import (
    MULTI_GPU_EXHAUSTIVE_PREFILL_MEM_GB,
    MULTI_GPU_EXHAUSTIVE_WORKER_MEM_GB,
    plan_simulation_resources,
)
from modules.serving.src.des_engine import SingleNodeServingDES


class TestLockstepPrefillOomAndProgressFixes(unittest.TestCase):
    def test_prefill_tail_ops_only_project_last_token_fallback_path(self) -> None:
        specs_pf = build_default_layer_kernels(
            num_gpus=8,
            batch_tokens=8192,
            hidden_dim=7168,
            phase="prefill",
            full_grid=True,
            include_tail=True,
            layer_plan=[{"index": 0, "kind": "dense"}],
        )
        lm_pf = next(s for s in specs_pf if s["name"] == "tail_lm_head_proj")
        sm_pf = next(s for s in specs_pf if s["name"] == "tail_sampler_verify")
        self.assertEqual(lm_pf["batch_tokens"], 1)
        self.assertEqual(sm_pf["batch_tokens"], 1)
        # M=1, N=129280 -> ~1010-2020 CTAs/rank (vs 129,280+ CTAs/rank when M=8192)
        self.assertLessEqual(max(lm_pf["per_rank_ctas"]), 2048)
        self.assertEqual(sm_pf["payload_bytes_per_rank"], 129280 * 2)

        # Explicit tail_num_seqs=4 projects 4 tokens in prefill
        specs_pf4 = build_default_layer_kernels(
            num_gpus=8,
            batch_tokens=8192,
            hidden_dim=7168,
            phase="prefill",
            full_grid=True,
            include_tail=True,
            tail_num_seqs=4,
            layer_plan=[{"index": 0, "kind": "dense"}],
        )
        lm_pf4 = next(s for s in specs_pf4 if s["name"] == "tail_lm_head_proj")
        sm_pf4 = next(s for s in specs_pf4 if s["name"] == "tail_sampler_verify")
        self.assertEqual(lm_pf4["batch_tokens"], 4)
        self.assertEqual(sm_pf4["payload_bytes_per_rank"], 4 * 129280 * 2)

        # Decode keeps full batch_tokens for tail ops (256 > tile_bm=128 => 2x M-tiles)
        specs_dec = build_default_layer_kernels(
            num_gpus=8,
            batch_tokens=256,
            hidden_dim=7168,
            phase="decode",
            full_grid=True,
            include_tail=True,
            layer_plan=[{"index": 0, "kind": "dense"}],
        )
        lm_dec = next(s for s in specs_dec if s["name"] == "tail_lm_head_proj")
        sm_dec = next(s for s in specs_dec if s["name"] == "tail_sampler_verify")
        self.assertEqual(lm_dec["batch_tokens"], 256)
        self.assertEqual(sm_dec["batch_tokens"], 256)
        self.assertGreater(max(lm_dec["per_rank_ctas"]), max(lm_pf["per_rank_ctas"]))

    def test_prefill_tail_ops_only_project_last_token_image_graph_path(self) -> None:
        comm_hints = {
            "layer_op_plan": {
                "source": "image_source_dag",
                "layers": {
                    "dense": [
                        {"name": "qkv_proj", "op_type": "gemm", "params": {"N": 2112, "K": 7168, "weight_bpe": 1.0}},
                    ],
                    "tail": [
                        {"name": "lm_head_proj", "op_type": "gemm", "params": {"N": 129280, "K": 7168, "weight_bpe": 2.0}},
                        {"name": "sampler_verify", "op_type": "glue", "params": {"bytes_per_tok": 129280 * 2}},
                    ],
                },
            }
        }
        specs = build_default_layer_kernels(
            num_gpus=8,
            batch_tokens=8192,
            hidden_dim=7168,
            phase="prefill",
            full_grid=True,
            include_tail=True,
            comm_hints=comm_hints,
            layer_plan=[{"index": 0, "kind": "dense"}],
        )
        tail_specs = [s for s in specs if s.get("layer_kind") == "tail"]
        self.assertGreaterEqual(len(tail_specs), 2)
        for ts in tail_specs:
            self.assertEqual(ts["batch_tokens"], 1)
        lm_sp = next(s for s in tail_specs if "lm_head_proj" in s["name"])
        self.assertLessEqual(max(lm_sp["per_rank_ctas"]), 2048)

    def test_scale_prefill_lockstep_feedback_preserves_tail_unscaled(self) -> None:
        fb = {
            "by_kind": {
                "moe": {"mean_comm_max_dur_us": 400.0, "total_comm_max_dur_us": 400.0, "simulated_layers": 1},
                "tail": {"mean_comm_max_dur_us": 120.0, "total_comm_max_dur_us": 120.0, "simulated_layers": 1},
            },
            "full_step_profile": {
                "by_kind": {
                    "moe": {"proj": 1000.0, "layer_total_us": 1000.0},
                    "tail": {"lm_head": 350.0, "sample": 45.0, "layer_total_us": 395.0},
                }
            },
        }
        scaled = L2IoCoSimMixin._scale_prefill_lockstep_feedback(fb, raw_tokens=2048, tok_bucket=8192)
        self.assertEqual(scaled["by_kind"]["tail"]["mean_comm_max_dur_us"], 120.0)
        self.assertEqual(scaled["full_step_profile"]["by_kind"]["tail"]["lm_head"], 350.0)
        self.assertEqual(scaled["full_step_profile"]["by_kind"]["tail"]["sample"], 45.0)
        self.assertLess(scaled["full_step_profile"]["by_kind"]["moe"]["proj"], 400.0)

    def test_resource_planner_exhaustive_memory_budgeting(self) -> None:
        self.assertGreaterEqual(MULTI_GPU_EXHAUSTIVE_WORKER_MEM_GB, 5.0)
        self.assertGreaterEqual(MULTI_GPU_EXHAUSTIVE_PREFILL_MEM_GB, MULTI_GPU_EXHAUSTIVE_WORKER_MEM_GB)

        # Standard mode on 14c / 15.3 GB host stays backward-compatible (3 workers)
        p_std = plan_simulation_resources(
            cpus_override=14,
            avail_mem_gb_override=13.7,
            total_mem_gb_override=15.3,
            lockstep_precision="standard",
        )
        self.assertEqual(p_std.lockstep_workers, 3)
        self.assertEqual(p_std.lockstep_exhaustive_workers, 1)
        self.assertEqual(p_std.lockstep_exhaustive_prefill_workers, 1)

        # Exhaustive mode on 14c / 15.3 GB host serializes to 1 worker with full threads
        p_exh = plan_simulation_resources(
            cpus_override=14,
            avail_mem_gb_override=13.7,
            total_mem_gb_override=15.3,
            lockstep_precision="exhaustive",
        )
        self.assertEqual(p_exh.lockstep_workers, 1)
        self.assertEqual(p_exh.lockstep_exhaustive_workers, 1)
        self.assertEqual(p_exh.lockstep_threads, 8)
        self.assertEqual(p_exh.lockstep_precision, "exhaustive")

        # High-RAM 128c / 220 GB server can still run multiple exhaustive workers safely
        p_big = plan_simulation_resources(
            cpus_override=128,
            avail_mem_gb_override=200.0,
            total_mem_gb_override=220.0,
            lockstep_precision="exhaustive",
        )
        self.assertGreaterEqual(p_big.lockstep_workers, 2)
        self.assertLessEqual(p_big.lockstep_workers, 4)

    def test_des_prewarm_serializes_exhaustive_prefill_and_forwards_kernel_progress(self) -> None:
        from modules.framework_graph import build_framework_bundle
        from modules.kernel_isa import create_operator_oracle
        from modules.serving.src.step_oracle import HeteroSimStepOracle

        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        fast_oracle = create_operator_oracle(mode="fast", microarch_mode="fast")
        gpu = fast_oracle.get_gpu_config("mi300x", eff_gpus=8)

        active_lock = threading.Lock()
        active_now = [0]
        max_active = [0]
        seen_threads = []
        seen_buckets = []

        # Simulate a big server where plan.lockstep_workers=3, yet exhaustive prefill tok>=512
        # MUST still serialize to 1 worker using solo threads.
        big_plan = plan_simulation_resources(
            cpus_override=128,
            avail_mem_gb_override=200.0,
            total_mem_gb_override=220.0,
            lockstep_precision="exhaustive",
        )
        self.assertGreaterEqual(big_plan.lockstep_workers, 2)

        class _StubCycleCache:
            oracle_mode = "cycle"
            lockstep_layer = True
            lockstep_scope = "both"
            lockstep_precision = "exhaustive"
            lockstep_full_grid = True
            lockstep_gpus = 8
            resource_plan = big_plan
            comm_threads = big_plan.lockstep_threads
            max_concurrent_sims = 1

            def make_analytic_shadow(self):
                return fast_oracle

            def _bucket_lockstep_tokens(self, raw_tok: int, phase: str) -> int:
                return 2048 if raw_tok >= 1024 else (512 if phase == "prefill" else 16)

            def _bucket_lockstep_kv_len(self, kv_len: int) -> int:
                return 2048

            def eval_lockstep_layer_closed_loop(self, *, threads_override=None, progress_cb=None, **kw):
                seen_threads.append(threads_override)
                seen_buckets.append((kw.get("phase"), kw.get("batch_tokens")))
                with active_lock:
                    active_now[0] += 1
                    max_active[0] = max(max_active[0], active_now[0])
                try:
                    for k_i in range(1, 4):
                        time.sleep(0.015)
                        if progress_cb is not None:
                            progress_cb(k_i, 3, f"k{k_i}_op", k_i * 1000)
                finally:
                    with active_lock:
                        active_now[0] -= 1
                return {"valid": True}

            def __getattr__(self, item):
                return getattr(fast_oracle, item)

        step_oracle = HeteroSimStepOracle(
            _StubCycleCache(),
            bundle.model_spec,
            gpu,
            bundle.framework_profile,
            parallel="ep8",
        )
        # Skip Phase B2 single-op prewarm by marking surrogate active for this focused Phase B1 test
        step_oracle.enable_l4_surrogate = True

        des = SingleNodeServingDES(
            step_oracle,
            bundle.model_spec,
            gpu,
            bundle.framework_profile,
            parallel="ep8",
        )
        progress_events = []

        def _prog_cb(frac, step_idx, info):
            progress_events.append((frac, dict(info)))

        des._prewarm_steady_state_caches(
            mode="closed-loop",
            concurrency=2,
            qps=1.0,
            num_requests=2,
            isl=2048,
            osl=2,
            prefix_hit_rate=0.0,
            warmup_reqs=0,
            workload_dist="fixed",
            drain_tail=False,
            progress_cb=_prog_cb,
        )

        self.assertGreaterEqual(len(seen_buckets), 2, f"Expected prefill+decode lockstep jobs, got {seen_buckets}")
        self.assertEqual(max_active[0], 1, "Exhaustive prefill tok>=512 must serialize to 1 worker")
        self.assertTrue(all(t == big_plan.lockstep_solo_threads for t in seen_threads))
        kernel_msgs = [
            info.get("custom_ctx", "")
            for _, info in progress_events
            if "k1_op" in str(info.get("custom_ctx", ""))
        ]
        self.assertTrue(len(kernel_msgs) >= 1, f"Expected incremental kernel progress events, got: {progress_events}")

    def test_real_heterosim_cpu_emits_incremental_lockstep_progress(self) -> None:
        events = []

        def _on_prog(k_done: int, k_tot: int, k_nm: str, k_cyc: int) -> None:
            events.append((k_done, k_tot, k_nm, k_cyc))

        with tempfile.TemporaryDirectory(prefix="hsim_ls_prog_test_") as td:
            rep = run_lockstep_layer_simulation(
                out_dir=td,
                num_gpus=2,
                gpus_per_node=2,
                gpu_arch="mi300x",
                batch_tokens=4,
                hidden_dim=7168,
                phase="prefill",
                fidelity="fast",
                layers_spec="0",
                include_tail=True,
                max_ctas_per_rank=4,
                threads=2,
                progress_cb=_on_prog,
            )
        self.assertGreater(rep.get("total_us", 0.0), 0.0)
        n_kernels = len(rep.get("kernels") or [])
        self.assertGreaterEqual(n_kernels, 3)
        self.assertEqual(len(events), n_kernels, f"Expected {n_kernels} progress events, got {len(events)}: {events}")
        self.assertEqual([e[0] for e in events], list(range(1, n_kernels + 1)))
        self.assertTrue(all(e[1] == n_kernels for e in events))
        self.assertTrue(any("tail_lm_head_proj" in e[2] for e in events))


if __name__ == "__main__":
    unittest.main()
