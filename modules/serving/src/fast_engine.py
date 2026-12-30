"""
modules/serving/src/fast_engine.py — Layer 4 `fast` mode: Steady-State Analytical Serving Model.

Measurement-aligned mean-field serving engine aligned with real SGLang / vLLM V1 mechanics:
  - Evaluates only 2-3 representative steps via `HeteroSimStepOracle`
  - Inherits Layer 3 framework-aware `hbm_budget` and 3D `topology`
  - Accounts for per-DP-rank `max_running_requests`, parallel DP-rank prefill duty cycle,
    shared prefix KV deduplication, QuickReduce/MoRI/TBO/DBO, HIP Graph bucketing, and
    real multi-iteration Little's Law fixed point for open-loop arrivals.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

from contracts import (
    compute_model_hbm_budget,
    estimate_hip_graph_workspace_gb,
    estimate_spec_draft_weight_gb,
    resolve_parallel_topology,
)


class SteadyStateServingModel:
    """Layer 4 fast-mode serving simulator (analytical steady-state + optional empirical calibration)."""

    serving_mode = "fast"

    def __init__(
        self,
        oracle,
        model: Dict[str, Any],
        gpu: Dict[str, Any],
        profile: Dict[str, Any],
        parallel: str = "ep8",
        seed: int = 42,
        cal_overrides: Optional[Dict[str, float]] = None,
        hbm_budget: Optional[Dict[str, Any]] = None,
        topology: Optional[Dict[str, Any]] = None,
    ):
        self.oracle = oracle
        self.model = model
        self.gpu = gpu
        self.profile = profile
        self.topology = topology or getattr(oracle, "topology", None) or resolve_parallel_topology(
            parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model
        )
        self.parallel = self.topology["parallel"]
        self.seed = seed
        self.cal = {
            "itl_scale": 1.0,
            "ttft_scale": 1.0,
            "throughput_scale": 1.0,
            "dp_straggler_extra": 0.12,
        }
        prof_cal = profile.get("serving_fast_cal", {})
        if isinstance(prof_cal, dict):
            for k, v in prof_cal.items():
                if k in self.cal:
                    self.cal[k] = float(v)
        if cal_overrides:
            for k, v in cal_overrides.items():
                if k in self.cal:
                    self.cal[k] = float(v)

        if hbm_budget:
            self.hbm_budget = dict(hbm_budget)
        else:
            eplb_extra = (
                int(profile.get("eplb_num_redundant_experts", 0))
                if profile.get("eplb_enabled", False)
                else 0
            )
            kv_scale_ov = float(profile.get("kv_scale_overhead_ratio", 0.0) or 0.0)
            if kv_scale_ov == 0.0 and float(model.get("kv_dtype_bytes", 2.0)) <= 1.0:
                kv_scale_ov = 0.03125
            self.hbm_budget = compute_model_hbm_budget(
                model,
                gpu["name_key"],
                parallel=self.parallel,
                num_gpus=self.topology["world_size"],
                gpu_mem_util=profile.get("gpu_mem_utilization", 0.90),
                eplb_num_redundant_experts=eplb_extra,
                activation_headroom_gb=profile.get("activation_headroom_gb", 14.0),
                kv_scale_overhead_ratio=kv_scale_ov,
                spec_draft_weight_gb=estimate_spec_draft_weight_gb(model, profile, topology=self.topology),
                topology=self.topology,
                hip_graph_workspace_gb=estimate_hip_graph_workspace_gb(profile),
                framework=profile.get("framework", ""),
            )

    def _effective_skew(self, is_prefill: bool) -> Optional[float]:
        # Default first-principles Zipf + EPLB + Multinomial order-statistics routing inside step_oracle
        if str(self.profile.get("moe_routing_model", "zipf_eplb")).lower() != "fixed_skew":
            return None
        raw = float(
            self.profile.get("skew_prefill_mean", 1.15)
            if is_prefill
            else self.profile.get("skew_decode_mean", 1.25)
        )
        if self.profile.get("eplb_enabled", False):
            red = float(self.profile.get("eplb_skew_reduction_factor", 0.45))
            raw = 1.0 + (raw - 1.0) * max(0.1, min(1.0, red))
        return max(1.0, raw)

    def _expected_mtp_accepted(self, use_mtp: bool) -> float:
        if not use_mtp or self.oracle.mtp_k <= 0:
            return 1.0
        # Explicit --mtp-k overrides profile spec_num_steps (Review M-02).
        steps = max(1, int(self.oracle.mtp_k))
        topk = max(1, int(self.profile.get("spec_eagle_topk", 1)))
        eff_alpha = min(0.97, 1.0 - math.pow(1.0 - self.oracle.mtp_alpha, math.sqrt(topk)))
        if eff_alpha >= 0.9999:
            return float(steps + 1)
        return (1.0 - math.pow(eff_alpha, steps + 1)) / (1.0 - eff_alpha)

    def _eval_cohort(
        self,
        target_conc: int,
        isl: int,
        osl: int,
        prefix_hit_rate: float,
        num_requests: int,
        workload_dist: str = "inferencex",
    ) -> Dict[str, Any]:
        p = self.profile
        dp_ranks = max(1, int(self.hbm_budget["dp_ranks"]))
        ngpu = max(1, int(self.topology["world_size"]))
        block_size = max(1, int(p.get("kv_block_size", 1)))
        high_wm = float(p.get("kv_high_watermark", 0.95))
        max_running_cluster = max(1, int(p.get("max_running_requests", 256))) * dp_ranks
        chunk_budget = max(64, int(p.get("chunked_prefill_size", 4096)))
        enable_mixed = bool(
            p.get("enable_mixed_chunk", p.get("scheduler_policy", "") == "unified_chunked")
        )

        # Exact mathematical expectation of DES request length distribution:
        #   inferencex: Uniform(0.80, 1.00) -> E[X] = 0.90
        #   default:    Uniform(0.92, 1.08) / Uniform(0.90, 1.10) -> E[X] = 1.00
        len_scale = 0.90 if str(workload_dist).lower() == "inferencex" else 1.0
        mean_isl = max(64, int(round(isl * len_scale)))
        mean_osl = max(1, int(round(osl * len_scale)))

        # Prefix cache reduces both prefill compute AND per-request private KV memory (shared prefix!)
        prefix_hit_tokens = (
            int((int(mean_isl * prefix_hit_rate) // block_size) * block_size)
            if p.get("prefix_cache_enabled", True) and prefix_hit_rate > 0
            else 0
        )
        eff_isl = max(1, mean_isl - prefix_hit_tokens)
        avg_dec_kv = max(1, int(mean_isl + 0.5 * mean_osl))

        # Account for shared prefix deduplication (up to 2 shared prompts per DP rank)
        n_shared_prompts_per_rank = 2 if prefix_hit_tokens > 0 else 0
        shared_prefix_tok_per_rank = n_shared_prompts_per_rank * prefix_hit_tokens
        priv_avg_kv = max(1, int(math.ceil((eff_isl + 0.5 * mean_osl) / float(block_size)) * block_size))
        priv_peak_kv = max(1, int(math.ceil((eff_isl + mean_osl) / float(block_size)) * block_size))

        usable_kv_tok_rank = max(1, int(self.hbm_budget["max_tokens_per_gpu"] * high_wm) - shared_prefix_tok_per_rank)
        max_seqs_rank_kv = max(1, usable_kv_tok_rank // max(1, priv_avg_kv))
        max_seqs_cluster_kv = max_seqs_rank_kv * dp_ranks

        eff_conc = max(1, min(target_conc, max_running_cluster, max_seqs_cluster_kv))

        pp_size = max(1, int(self.topology.get("pp_size", 1)))
        pp_mb = min(pp_size, max(1, eff_conc)) if pp_size > 1 else 1
        dec_conc_mb = max(1, int(math.ceil(eff_conc / float(pp_mb)))) if pp_size > 1 else eff_conc
        if dp_ranks > 1:
            mean_per_rank = dec_conc_mb / float(dp_ranks)
            imbalance = 1.0 + self.cal["dp_straggler_extra"] * (1.0 / math.sqrt(max(1.0, mean_per_rank)))
            dec_seqs_max_rank = max(1, min(dec_conc_mb, int(math.ceil(mean_per_rank * imbalance))))
            dp_imbalance_ratio = dec_seqs_max_rank / max(1e-6, mean_per_rank)
        else:
            dec_seqs_max_rank = dec_conc_mb
            dp_imbalance_ratio = 1.0

        skew_dec = self._effective_skew(is_prefill=False)
        skew_pf = self._effective_skew(is_prefill=True)

        # 1. Representative pure Decode step (per PP microbatch)
        dec_eval = self.oracle.eval_step(
            dec_seqs=dec_conc_mb,
            dec_seqs_max_rank=dec_seqs_max_rank,
            pf_tokens=0,
            pf_tok_max_rank=0,
            avg_dec_kv=avg_dec_kv,
            avg_pf_kv=0,
            skew_factor=skew_dec,
        )
        use_mtp = bool(dec_eval["use_mtp"])
        exp_accepted = self._expected_mtp_accepted(use_mtp)

        # 2. Representative Prefill chunk step (with queueing-theoretic DP parallel prefill width)
        pf_chunk = min(eff_isl, chunk_budget)
        num_pf_chunks = max(1, int(math.ceil(eff_isl / float(pf_chunk))))
        dec_step_ms = float(dec_eval["step_ms"])
        # Token #1 is emitted at the end of prefill; remaining (mean_osl - 1) tokens are emitted during decode
        decode_tokens_per_req = max(0.0, float(mean_osl - 1))
        decode_steps_per_req = (decode_tokens_per_req / exp_accepted) if decode_tokens_per_req > 0.0 else 0.0

        # Probe single-rank prefill step to estimate duty cycle & concurrent DP prefill overlap
        probe_pf = self.oracle.eval_step(
            dec_seqs=(max(1, dec_conc_mb - 1) if (enable_mixed and dec_conc_mb > 1) else 0),
            dec_seqs_max_rank=(max(1, dec_seqs_max_rank) if (enable_mixed and dec_conc_mb > 1) else 0),
            pf_tokens=pf_chunk,
            pf_tok_max_rank=pf_chunk,
            avg_dec_kv=(avg_dec_kv if (enable_mixed and dec_conc_mb > 1) else 0),
            avg_pf_kv=max(1, int(prefix_hit_tokens + 0.5 * eff_isl)),
            skew_factor=skew_pf,
        )
        if dp_ranks > 1 and eff_conc > 1:
            pf_req_ms = num_pf_chunks * float(probe_pf["step_ms"])
            dec_req_ms = decode_steps_per_req * dec_step_ms
            avg_par_pf_ranks = min(float(dp_ranks), float(eff_conc), max(1.0, (eff_conc * pf_req_ms) / max(1e-6, dec_req_ms + pf_req_ms)))
        else:
            avg_par_pf_ranks = 1.0

        pf_tokens_step = max(pf_chunk, int(round(pf_chunk * avg_par_pf_ranks)))
        if avg_par_pf_ranks > 1.15:
            pf_eval = self.oracle.eval_step(
                dec_seqs=(max(0, dec_conc_mb - int(round(avg_par_pf_ranks))) if enable_mixed else 0),
                dec_seqs_max_rank=(max(0, dec_seqs_max_rank - 1) if enable_mixed else 0),
                pf_tokens=pf_tokens_step,
                pf_tok_max_rank=pf_chunk,
                avg_dec_kv=(avg_dec_kv if enable_mixed else 0),
                avg_pf_kv=max(1, int(prefix_hit_tokens + 0.5 * eff_isl)),
                skew_factor=skew_pf,
            )
        else:
            pf_eval = probe_pf

        pf_step_ms = float(pf_eval["step_ms"])
        raw_cohort_pf_steps = (eff_conc * num_pf_chunks) / max(1.0, avg_par_pf_ranks)
        # Under PP > 1, prefill chunks pipeline across pp_size stages with exact (pp_size - 1) stage bubble
        cohort_pf_steps = (
            ((raw_cohort_pf_steps + float(pp_size - 1)) / float(pp_size))
            if pp_size > 1
            else raw_cohort_pf_steps
        )
        total_pf_ms = cohort_pf_steps * pf_step_ms

        if enable_mixed and eff_conc > 1:
            # Exact decode token-step conservation under unified mixed chunking:
            # each mixed step serves `eff_conc - avg_par_pf_ranks` decoding requests concurrently with prefill.
            dec_frac_per_mixed = max(0.0, 1.0 - (avg_par_pf_ranks / float(eff_conc)))
            dec_steps_covered_by_mixed = cohort_pf_steps * dec_frac_per_mixed
            pure_dec_steps = max(0.0, decode_steps_per_req - dec_steps_covered_by_mixed)
            cohort_wall_ms = cohort_pf_steps * pf_step_ms + pure_dec_steps * dec_step_ms
            mixed_step_pct = 100.0 * cohort_pf_steps / max(1.0, cohort_pf_steps + pure_dec_steps)
        else:
            pure_dec_steps = decode_steps_per_req
            cohort_wall_ms = total_pf_ms + pure_dec_steps * dec_step_ms
            mixed_step_pct = 0.0

        kv_peak_util = min(
            1.0,
            (eff_conc * priv_peak_kv + dp_ranks * shared_prefix_tok_per_rank)
            / max(1.0, dp_ranks * self.hbm_budget["max_tokens_per_gpu"]),
        )
        est_preemptions = 0
        est_recomputed = 0
        if target_conc > max_seqs_cluster_kv:
            overload = (target_conc - max_seqs_cluster_kv) / float(max(1, max_seqs_cluster_kv))
            est_preemptions = max(1, int(round(overload * max(1, num_requests or target_conc) * 0.25)))
            est_recomputed = int(est_preemptions * (eff_isl + 0.5 * mean_osl))
            cohort_wall_ms *= 1.0 + min(0.40, 0.12 * overload)

        cohort_wall_s = max(1e-6, cohort_wall_ms / 1000.0)
        out_tok_s_gpu = ((eff_conc * mean_osl) / cohort_wall_s) / float(ngpu) * self.cal["throughput_scale"]
        tot_tok_s_gpu = ((eff_conc * (mean_isl + mean_osl)) / cohort_wall_s) / float(ngpu) * self.cal["throughput_scale"]

        # Little's Law steady-state E2E decomposition: E[E2E] = E[TTFT_own] + (mean_osl - 1) * E[ITL]
        # Subtract own prefill duration before dividing by (mean_osl - 1) decode intervals.
        own_pf_ms = num_pf_chunks * pf_step_ms
        base_itl_ms = dec_step_ms / exp_accepted
        if decode_tokens_per_req > 0.0:
            decode_window_ms = max(decode_steps_per_req * dec_step_ms, cohort_wall_ms - own_pf_ms)
            mean_itl_ms = (decode_window_ms / decode_tokens_per_req) * self.cal["itl_scale"]
        else:
            mean_itl_ms = base_itl_ms * self.cal["itl_scale"]
        interactivity = (1000.0 / mean_itl_ms) if mean_itl_ms > 0 else 0.0

        queue_wait_ms = 0.0
        if target_conc > eff_conc:
            queue_wait_ms = ((target_conc - eff_conc) / float(eff_conc)) * (cohort_wall_ms * 0.5)
        ttft_p50_ms = (own_pf_ms + queue_wait_ms) * self.cal["ttft_scale"]
        e2e_p50_s = (ttft_p50_ms + decode_tokens_per_req * mean_itl_ms) / 1000.0
        goodput_req_s = eff_conc / cohort_wall_s

        tot_gpu_ms = pure_dec_steps * dec_eval["gpu_ms"] + cohort_pf_steps * pf_eval["gpu_ms"]
        tot_comm_ms = pure_dec_steps * dec_eval["comm_ms"] + cohort_pf_steps * pf_eval["comm_ms"]
        tot_dp_sync_ms = pure_dec_steps * dec_eval.get("dp_sync_ms", 0.0) + cohort_pf_steps * pf_eval.get("dp_sync_ms", 0.0)
        dec_frac = pure_dec_steps / max(1.0, pure_dec_steps + cohort_pf_steps)
        graph_hit_pct = 100.0 * dec_frac if dec_eval["graph_mode"] == "full_graph" else 0.0
        piecewise_pct = 100.0 * dec_frac if dec_eval["graph_mode"] == "piecewise" else 0.0
        host_bound_pct = 100.0 * dec_frac if dec_eval["host_bound"] else 0.0
        spec_disabled_pct = 100.0 if dec_eval["spec_disabled_by_bs"] else 0.0
        tbo_active_pct = 100.0 * dec_frac if dec_eval.get("tbo_active") else 0.0

        return {
            "framework": p["framework"],
            "workload_mode": "closed-loop",
            "point_label": f"C={target_conc}",
            "concurrency": target_conc,
            "qps": None,
            "requested_concurrency": int(target_conc),
            "eff_concurrency": float(eff_conc),
            "measured_reqs": num_requests if num_requests > 0 else target_conc * 2,
            "steps": int(round(pure_dec_steps + cohort_pf_steps)),
            "steady_steps": int(round(pure_dec_steps + cohort_pf_steps)),
            "warmup_steps": 0,
            "drain_steps": 0,
            "ttft_p50_ms": round(ttft_p50_ms, 3),
            "ttft_p90_ms": round(ttft_p50_ms * 1.15, 3),
            "ttft_p99_ms": round(ttft_p50_ms * 1.30, 3),
            "itl_mean_ms": round(mean_itl_ms, 3),
            "itl_p50_ms": round(base_itl_ms * self.cal["itl_scale"], 3),
            "itl_p90_ms": round(max(mean_itl_ms * 1.2, pf_step_ms * (1.2 if est_preemptions > 0 else 0.7)), 3),
            "itl_p99_ms": round(max(mean_itl_ms * 1.5, pf_step_ms * (1.5 if est_preemptions > 0 else 1.0)), 3),
            "e2e_p50_s": round(e2e_p50_s, 3),
            "e2e_p99_s": round(e2e_p50_s * 1.25, 3),
            "goodput_req_s": round(goodput_req_s, 3),
            "interactivity": round(interactivity, 3),
            "out_tok_s_gpu": round(out_tok_s_gpu, 3),
            "tot_tok_s_gpu": round(tot_tok_s_gpu, 3),
            "graph_hit_pct": round(graph_hit_pct, 2),
            "piecewise_pct": round(piecewise_pct, 2),
            "mixed_step_pct": round(mixed_step_pct, 2),
            "host_bound_pct": round(host_bound_pct, 2),
            "spec_disabled_pct": round(spec_disabled_pct, 2),
            "tbo_active_pct": round(tbo_active_pct, 2),
            "preemptions": est_preemptions,
            "recomputed_tokens": est_recomputed,
            "kv_evictions": 0,
            "prefix_eviction_misses": 0,
            "prefix_shared_blocks_peak": int((dp_ranks * shared_prefix_tok_per_rank) // block_size),
            "new_token_ratio_final": float(p.get("init_new_token_ratio", 0.70)),
            "peak_kv_pct": round(100.0 * kv_peak_util, 2),
            "avg_peak_kv_pct": round(100.0 * kv_peak_util * 0.92, 2),
            "dp_imbalance_ratio": round(dp_imbalance_ratio, 3),
            "dp_sync_ms": round(tot_dp_sync_ms, 3),
            "eplb_rebalances": 0,
            "avg_active_exp": float(dec_eval.get("active_exp_local", 0.0)),
            "moe_straggler_skew": float(dec_eval.get("moe_straggler_skew", 1.0)),
            "avg_comm_share_pct": round(100.0 * tot_comm_ms / max(1e-6, tot_gpu_ms), 2),
            "hbm_budget": self.hbm_budget,
            "serving_mode": "fast",
            "exp_mtp_accepted": round(exp_accepted, 3),
        }

    def run(
        self,
        mode: str = "closed-loop",
        concurrency: int = 16,
        qps: float = 2.0,
        num_requests: int = 48,
        isl: int = 8192,
        osl: int = 1024,
        prefix_hit_rate: float = 0.0,
        warmup_reqs: Optional[int] = None,
        workload_dist: str = "inferencex",
        drain_tail: bool = False,
    ) -> Dict[str, Any]:
        if mode != "open-loop":
            out = self._eval_cohort(
                max(1, int(concurrency)), isl, osl, prefix_hit_rate, num_requests, workload_dist=workload_dist
            )
            out["drain_tail"] = bool(drain_tail)
            return out

        # Authentic 4-iteration Little's Law fixed-point solver for open-loop Poisson arrivals: L = lambda * W
        dp_ranks = max(1, int(self.hbm_budget["dp_ranks"]))
        max_cap = max(1, int(self.profile.get("max_running_requests", 256))) * dp_ranks
        est_conc = max(1, min(max_cap, int(round(max(1e-4, qps) * max(0.5, osl / 40.0)))))
        res = None
        converged = False
        iterations = 0
        for iterations in range(1, 5):
            res = self._eval_cohort(est_conc, isl, osl, prefix_hit_rate, num_requests, workload_dist=workload_dist)
            next_conc = max(1, min(max_cap * 2, int(round(max(1e-4, qps) * max(0.05, res["e2e_p50_s"])))))
            if next_conc == est_conc:
                converged = True
                break
            est_conc = next_conc
        if res is None:
            # Explicit failure instead of `assert` (stripped under `python -O`, review M-7).
            raise RuntimeError("open-loop QPS sizing failed to evaluate any concurrency point")
        # Add M/G/1-style queueing delay if offered QPS approaches or exceeds server goodput
        cap_qps = max(1e-6, res["goodput_req_s"])
        rho = min(0.98, max(0.0, qps / cap_qps))
        if rho > 0.70:
            q_extra_ms = (rho / (1.0 - rho)) * (res["e2e_p50_s"] * 1000.0) * 0.15
            res["ttft_p50_ms"] = round(res["ttft_p50_ms"] + q_extra_ms, 3)
            res["ttft_p90_ms"] = round(res["ttft_p90_ms"] + q_extra_ms * 1.4, 3)
            res["ttft_p99_ms"] = round(res["ttft_p99_ms"] + q_extra_ms * 2.0, 3)
            res["e2e_p50_s"] = round(res["e2e_p50_s"] + q_extra_ms / 1000.0, 3)
        # Open-loop point identity is QPS; solved internal concurrency is reported separately
        # (Review H-04): never substitute the fixed-point concurrency for the requested point.
        res["workload_mode"] = "open-loop"
        res["qps"] = float(qps)
        res["point_label"] = f"QPS={float(qps):g}"
        res["requested_concurrency"] = int(concurrency)
        res["fixed_point_concurrency"] = float(res.get("eff_concurrency", res.get("concurrency", 0.0)))
        res["fixed_point_iterations"] = iterations
        res["fixed_point_converged"] = bool(converged)
        res["queue_rho"] = round(rho, 4)
        res["concurrency"] = None
        res["drain_tail"] = bool(drain_tail)
        return res
