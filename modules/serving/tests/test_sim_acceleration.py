"""Unit tests for simulation acceleration & warmup statistical isolation."""
from __future__ import annotations

import os
import tempfile
import unittest


class TestSimAccelerationAndWarmupIsolation(unittest.TestCase):
    def test_warmup_excluded_from_stats_while_preserving_kv_cache_state(self) -> None:
        from modules.framework_graph import build_framework_bundle
        from modules.kernel_isa import create_operator_oracle
        from modules.serving.src.des_engine import SingleNodeServingDES
        from modules.serving.src.step_oracle import HeteroSimStepOracle

        bundle = build_framework_bundle(
            mode="fast",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
        )
        oracle = create_operator_oracle(mode="fast", microarch_mode="fast")
        gpu = oracle.get_gpu_config("mi300x", eff_gpus=8)
        step_oracle = HeteroSimStepOracle(
            oracle, bundle.model_spec, gpu, bundle.framework_profile, parallel="ep8"
        )

        # Wrap eval_step so warmup steps return an extreme sentinel comm_ms (99% comm)
        # while steady-state steps return a clean 10% comm share. If warmup leaks into
        # final stats, avg_comm_share_pct will be polluted far above 10%.
        orig_eval = step_oracle.eval_step
        calls_warmup = [0]
        calls_steady = [0]

        def _sentinel_eval(*args, is_warmup=False, **kwargs):
            res = dict(orig_eval(*args, **kwargs))
            if is_warmup:
                calls_warmup[0] += 1
                res["gpu_ms"] = 100.0
                res["comm_ms"] = 99.0
                res["host_bound"] = True
                res["graph_mode"] = "eager"
            else:
                calls_steady[0] += 1
                res["gpu_ms"] = 100.0
                res["comm_ms"] = 10.0
                res["host_bound"] = False
                res["graph_mode"] = "full_graph"
            return res

        step_oracle.eval_step = _sentinel_eval  # type: ignore[method-assign]
        des = SingleNodeServingDES(
            step_oracle, bundle.model_spec, gpu, bundle.framework_profile, parallel="ep8", seed=42
        )
        res = des.run(
            mode="closed-loop",
            concurrency=8,
            num_requests=24,
            isl=1024,
            osl=32,
            prefix_hit_rate=0.5,
            warmup_reqs=8,
            drain_tail=False,
        )
        self.assertGreater(calls_warmup[0], 0, "Expected warmup steps to execute")
        self.assertGreater(calls_steady[0], 0, "Expected steady-state steps to execute")
        self.assertEqual(res["warmup_steps"], calls_warmup[0])
        self.assertEqual(res["steady_steps"], calls_steady[0])
        self.assertEqual(res["steps"], calls_warmup[0] + calls_steady[0])
        # Strict warmup exclusion: steady-state metrics must match steady sentinels exactly!
        self.assertAlmostEqual(res["avg_comm_share_pct"], 10.0, delta=0.05)
        self.assertAlmostEqual(res["host_bound_pct"], 0.0, delta=0.01)
        self.assertAlmostEqual(res["graph_hit_pct"], 100.0, delta=0.01)
        # Warmup MUST still have populated shared prefix cache & live KV occupancy!
        self.assertGreater(res["peak_kv_pct"], 0.0)
        self.assertGreater(res["prefix_shared_blocks_peak"], 0)

    def test_kv_cache_reset_stats_preserves_live_blocks_and_prefixes(self) -> None:
        from modules.serving.src.kv_cache import DPClusterKVCache, Request

        kv = DPClusterKVCache(dp_ranks=2, max_tokens_per_rank=2048, block_size=16, enable_prefix_sharing=True)
        r0 = Request(req_id=0, arrival_ms=0.0, isl=512, osl=64, prefix_hit_tokens=256, dp_rank=0, prefix_group=0)
        self.assertTrue(kv.ensure_request_blocks(r0, 512))
        kv.record_preemption(r0)
        self.assertEqual(kv.preemptions, 1)
        used_before = kv.pool(0).used_blocks
        shared_before = kv.pool(0).shared_blocks
        self.assertGreater(used_before, 0)
        self.assertGreater(shared_before, 0)

        kv.reset_stats_for_window()
        # Live KV blocks & prefix entries stay completely intact
        self.assertEqual(kv.pool(0).used_blocks, used_before)
        self.assertEqual(kv.pool(0).shared_blocks, shared_before)
        self.assertTrue(kv.pool(0).has_cached_prefix(0))
        # Reporting counters reset cleanly to steady-state baseline
        self.assertEqual(kv.preemptions, 0)
        self.assertEqual(kv.evictions, 0)
        self.assertEqual(kv.pool(0).peak_used_blocks, used_before)
        self.assertEqual(kv.peak_shared_blocks, shared_before)

    def test_prefill_lockstep_bucketing_and_sub_anchor_scaling(self) -> None:
        from modules.kernel_isa.src.io_oracle_mixin import L2IoCoSimMixin

        # Power-of-4 prefill anchor buckets
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(64, "prefill"), 512)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(512, "prefill"), 512)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(1024, "prefill"), 2048)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(4096, "prefill"), 8192)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(5120, "prefill"), 8192)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(8192, "prefill"), 8192)
        # Fine decode buckets preserved
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(1, "decode"), 1)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(128, "decode"), 128)
        self.assertEqual(L2IoCoSimMixin._bucket_lockstep_tokens(256, "decode"), 256)

        anchor_fb = {
            "valid": True,
            "cross_kernel_cache_hit_rate_pct": 55.0,
            "by_kind": {
                "moe": {
                    "simulated_layers": 1,
                    "mean_comm_max_dur_us": 2040.0,
                    "total_comm_max_dur_us": 2040.0,
                    "mean_comm_arrival_skew_us": 100.0,
                    "total_comm_arrival_skew_us": 100.0,
                    "mean_comm_finish_tail_us": 40.0,
                    "total_comm_finish_tail_us": 40.0,
                    "mean_l2_mall_hit_rate_pct": 55.0,
                }
            },
        }
        # Exact anchor returns unscaled values
        exact = L2IoCoSimMixin._scale_prefill_lockstep_feedback(anchor_fb, 8192, 8192)
        self.assertAlmostEqual(exact["by_kind"]["moe"]["mean_comm_max_dur_us"], 2040.0, places=3)
        # Half anchor (4096 of 8192) scales bandwidth part linearly above 40 us latency floor: 40 + 2000*0.5 = 1040
        half = L2IoCoSimMixin._scale_prefill_lockstep_feedback(anchor_fb, 4096, 8192)
        self.assertAlmostEqual(half["by_kind"]["moe"]["mean_comm_max_dur_us"], 1040.0, places=3)
        self.assertAlmostEqual(half["by_kind"]["moe"]["mean_comm_arrival_skew_us"], 50.0, places=3)
        self.assertEqual(half["by_kind"]["moe"]["mean_l2_mall_hit_rate_pct"], 55.0)

    def test_persistent_cache_attribution_invalidation_and_lockstep_envelope(self) -> None:
        from modules.kernel_isa.src.persistent_cache import PersistentSimCache, catalog_content_sig

        with tempfile.TemporaryDirectory() as td:
            cat_dir = os.path.join(td, "cat1")
            dry_dir = os.path.join(cat_dir, "dryrun")
            os.makedirs(dry_dir, exist_ok=True)
            with open(os.path.join(cat_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                f.write('{"version": 1}')
            attr_p = os.path.join(dry_dir, "unified_mem_attribution.json")
            with open(attr_p, "w", encoding="utf-8") as f:
                f.write('{"a": 1}')
            sig1 = catalog_content_sig(cat_dir)
            with open(attr_p, "w", encoding="utf-8") as f:
                f.write('{"a": 2, "extra": true}')
            sig2 = catalog_content_sig(cat_dir)
            self.assertNotEqual(sig1, sig2, "Updating unified_mem_attribution.json must invalidate catalog sig")

            pc = PersistentSimCache(cache_dir=os.path.join(td, "pc"))
            self.assertTrue(pc.enabled)
            pc.put("lockstep_4e", {"job_key": ["k1"]}, {"__envelope": "lockstep_4e_v2", "fb": {"valid": True}, "rep": {"kernels": [{"name": "x"}]}})
            hit = pc.get("lockstep_4e", {"job_key": ["k1"]})
            self.assertIsInstance(hit, dict)
            self.assertEqual(hit["__envelope"], "lockstep_4e_v2")
            self.assertEqual(hit["rep"]["kernels"][0]["name"], "x")
            pc.close()

    def test_tail_ctas_quantization_preserves_small_exact_and_caps(self) -> None:
        from modules.kernel_isa.src.cycle_oracle import _quantize_tail_ctas

        for small in (1, 2, 4, 8, 12, 16):
            self.assertEqual(_quantize_tail_ctas(small, 304), small)
        self.assertEqual(_quantize_tail_ctas(17, 304), 16)
        self.assertEqual(_quantize_tail_ctas(36, 304), 48)
        self.assertEqual(_quantize_tail_ctas(80, 304), 96)
        self.assertEqual(_quantize_tail_ctas(224, 304), 240)
        self.assertEqual(_quantize_tail_ctas(304, 304), 304)


if __name__ == "__main__":
    unittest.main()
