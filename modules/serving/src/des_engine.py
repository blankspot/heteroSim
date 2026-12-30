"""
modules/serving/src/des_engine.py — Layer 4 `cycle` mode: Event-driven Single-Node Serving DES.

Faithfully models real SGLang & vLLM V1 serving runtime mechanics:
  - Per-DP-rank independent schedulers (`chunked_prefill_size` & `max_running_requests` per rank)
  - vLLM V1 decode-first unified token budget vs SGLang prefill-first + dynamic `new_token_ratio`
  - Authentic recompute preemption (preserves already-emitted `generated_tokens`, recomputes
    `isl + generated_tokens`, no throughput double-counting, captures real ITL P99 spikes)
  - Refcounted RadixCache / Paged APC shared prefix blocks & LRU prefix eviction
  - True steady-state measurement window `[win_start_ms, win_end_ms]` (zero drain-tail bias).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import heapq
import inspect
import math
import os
import random
import threading
import time
from array import array
from typing import Any, Dict

from contracts import (
    compute_model_hbm_budget,
    estimate_hip_graph_workspace_gb,
    estimate_spec_draft_weight_gb,
    resolve_parallel_topology,
)
from .kv_cache import DPClusterKVCache, Request


def _percentile(vals, pct):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return s[idx]


class SingleNodeServingDES:
    def __init__(
        self,
        oracle,
        model,
        gpu,
        profile,
        parallel="ep8",
        seed=42,
        hbm_budget=None,
        topology=None,
        enable_l4_surrogate=None,
        accel_tier=None,
    ):
        self.oracle = oracle
        self.model = model
        self.gpu = gpu
        self.profile = profile
        if (enable_l4_surrogate is not None or accel_tier is not None) and hasattr(oracle, "configure_surrogate"):
            oracle.configure_surrogate(enabled=enable_l4_surrogate, accel_tier=accel_tier)
        self.enable_l4_surrogate = bool(getattr(oracle, "enable_l4_surrogate", False))
        self.accel_tier = str(getattr(oracle, "accel_tier", "zero_loss"))
        self.topology = topology or getattr(oracle, "topology", None) or resolve_parallel_topology(
            parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model
        )
        self.parallel = self.topology["parallel"]
        self.seed = seed
        self.rng = random.Random(seed)
        if hbm_budget:
            self.hbm_budget = dict(hbm_budget)
        else:
            eplb_extra = int(profile.get("eplb_num_redundant_experts", 0)) if profile.get("eplb_enabled", False) else 0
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

    def _sample_mtp_accepted(self, use_mtp):
        if not use_mtp or self.oracle.mtp_k <= 0:
            return 1
        # Explicit --mtp-k overrides profile spec_num_steps (Review M-02).
        steps = max(1, int(self.oracle.mtp_k))
        topk = max(1, int(self.profile.get("spec_eagle_topk", 1)))
        eff_alpha = min(0.97, 1.0 - math.pow(1.0 - self.oracle.mtp_alpha, math.sqrt(topk)))
        acc = 1
        for _ in range(steps):
            if self.rng.random() < eff_alpha:
                acc += 1
            else:
                break
        return acc

    def _sample_skew(self, is_prefill_dominant):
        # Default first-principles Zipf + EPLB + Multinomial order-statistics routing inside step_oracle
        if str(self.profile.get("moe_routing_model", "zipf_eplb")).lower() != "fixed_skew":
            return None
        if is_prefill_dominant:
            raw = max(1.0, self.profile.get("skew_prefill_mean", 1.15))
        else:
            mu = self.profile.get("skew_decode_mean", 1.25)
            sd = self.profile.get("skew_decode_std", 0.15)
            raw = max(1.0, min(3.5, self.rng.gauss(mu, sd)))
        if self.profile.get("eplb_enabled", False):
            red = float(self.profile.get("eplb_skew_reduction_factor", 0.45))
            raw = 1.0 + (raw - 1.0) * max(0.1, min(1.0, red))
        return raw

    def _select_dp_rank(self, req, dp_ranks, running, waiting, rr_counter):
        if dp_ranks <= 1:
            return 0
        lb = self.profile.get("dp_lb_policy", "round_robin")
        if lb == "round_robin":
            return rr_counter % dp_ranks

        req_counts = [0] * dp_ranks
        tok_loads = [0] * dp_ranks
        for r in running:
            req_counts[r.dp_rank] += 1
            tok_loads[r.dp_rank] += r.current_kv_len + r.remaining_prefill
        for r in waiting:
            req_counts[r.dp_rank] += 1
            tok_loads[r.dp_rank] += r.remaining_prefill

        if lb == "shortest_queue":
            return min(range(dp_ranks), key=lambda d: (req_counts[d], tok_loads[d]))
        if lb == "minimum_tokens":
            return min(range(dp_ranks), key=lambda d: (tok_loads[d], req_counts[d]))
        if lb == "cache_aware":
            aff = req.prefix_group % dp_ranks
            min_q = min(req_counts)
            if req.prefix_hit_tokens > 0 and req_counts[aff] <= max(min_q + 2, int(min_q * 1.5)):
                return aff
            return min(range(dp_ranks), key=lambda d: (req_counts[d], tok_loads[d]))
        return rr_counter % dp_ranks

    @staticmethod
    def _preempt_request(req, kv_cluster, running, waiting):
        """
        Authentic SGLang / vLLM recompute preemption:
          - Frees held KV blocks & decrements shared prefix refcount.
          - Preserves already-streamed `generated_tokens` and `first_token_ms`.
          - Sets `recompute_target_tokens = isl + generated_tokens` and rewinds `prefilled_tokens`
            to cached prefix (or 0 if prefix was evicted) so the next admission faithfully pays
            KV recompute compute without discarding or double-counting emitted output tokens.
        """
        kv_cluster.release_request(req)
        kv_cluster.record_preemption(req)
        req.preempt_count += 1
        req.recompute_target_tokens = req.isl + req.generated_tokens
        pool = kv_cluster.pool(req.dp_rank)
        kept_prefix = req.prefix_hit_tokens if (req.prefix_hit_tokens > 0 and pool.has_cached_prefix(req.prefix_group)) else 0
        req.prefilled_tokens = min(kept_prefix, req.recompute_target_tokens)
        if isinstance(running, dict):
            running.pop(req.req_id, None)
        elif req in running:
            running.remove(req)
        waiting.insert(0, req)

    def _prewarm_steady_state_caches(
        self,
        *,
        mode,
        concurrency,
        qps,
        num_requests,
        isl,
        osl,
        prefix_hit_rate,
        warmup_reqs,
        workload_dist,
        drain_tail,
        progress_cb=None,
    ):
        """Run a fast (~40ms) analytic scout DES to discover steady-state lockstep buckets & step shapes,
        then pre-warm both 8-GPU lockstep and single-GPU cycle caches in parallel using all host CPU/RAM.

        Also attaches a calibrated analytic shadow oracle for throwaway warmup-only transient shapes
        so warmup still warms KV/Prefix caches authentically without burning minutes on discarded shapes.
        """
        cache = getattr(self.oracle, "cache", None)
        if (
            cache is None
            or getattr(cache, "oracle_mode", "fast") != "cycle"
            or not hasattr(cache, "make_analytic_shadow")
            or not hasattr(self.oracle, "peek_step_prewarm_spec")
            or os.environ.get("HSIM_DISABLE_SCOUT_PREWARM", "") == "1"
        ):
            return

        try:
            shadow_cache = cache.make_analytic_shadow()
            oracle_cls = type(self.oracle)
            shadow_oracle = oracle_cls(
                shadow_cache,
                self.model,
                self.gpu,
                self.profile,
                parallel=self.parallel,
                mtp_k=getattr(self.oracle, "mtp_k", 0),
                mtp_alpha=getattr(self.oracle, "mtp_alpha", 0.80),
                exec_graph=getattr(self.oracle, "exec_graph", None),
                topology=self.topology,
                l2_warm_residency=bool(getattr(self.oracle, "l2_warm_residency", True)),
                multi_stream_overlap=bool(getattr(self.oracle, "multi_stream_overlap", True)),
                enable_l4_surrogate=False,
            )
        except Exception:
            return

        steady_step_jobs = {}   # memo_key -> (step_kwargs, shadow_step_ms)
        steady_ls_jobs = {}     # (phase, tok_bucket) -> ls_kwargs
        real_oracle = self.oracle

        class _ScoutProxyOracle:
            mtp_k = getattr(real_oracle, "mtp_k", 0)
            mtp_alpha = getattr(real_oracle, "mtp_alpha", 0.80)
            topology = getattr(real_oracle, "topology", None)
            enable_l4_surrogate = False
            accel_tier = "zero_loss"

            @staticmethod
            def eval_step(
                dec_seqs,
                dec_seqs_max_rank,
                pf_tokens,
                pf_tok_max_rank,
                avg_dec_kv,
                avg_pf_kv,
                skew_factor=None,
                rank_pf=None,
                rank_dec=None,
                is_warmup=False,
            ):
                res = shadow_oracle.eval_step(
                    dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
                    avg_dec_kv, avg_pf_kv, skew_factor=skew_factor, rank_pf=rank_pf, rank_dec=rank_dec,
                )
                if not is_warmup:
                    mk, ls_job = real_oracle.peek_step_prewarm_spec(
                        dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
                        avg_dec_kv, avg_pf_kv, skew_factor=skew_factor, rank_pf=rank_pf, rank_dec=rank_dec,
                    )
                    if mk not in steady_step_jobs:
                        steady_step_jobs[mk] = (
                            {
                                "dec_seqs": dec_seqs,
                                "dec_seqs_max_rank": dec_seqs_max_rank,
                                "pf_tokens": pf_tokens,
                                "pf_tok_max_rank": pf_tok_max_rank,
                                "avg_dec_kv": avg_dec_kv,
                                "avg_pf_kv": avg_pf_kv,
                                "skew_factor": skew_factor,
                                "rank_pf": list(rank_pf) if rank_pf is not None else None,
                                "rank_dec": list(rank_dec) if rank_dec is not None else None,
                            },
                            float(res.get("step_ms", 0.0) or 0.0),
                        )
                    if ls_job is not None:
                        bkey = ls_job["bucket_key"]
                        if bkey not in steady_ls_jobs:
                            steady_ls_jobs[bkey] = ls_job["kwargs"]
                return res

        try:
            scout_des = SingleNodeServingDES(
                _ScoutProxyOracle(),
                self.model,
                self.gpu,
                self.profile,
                parallel=self.parallel,
                seed=self.seed,
                hbm_budget=self.hbm_budget,
                topology=self.topology,
            )
            scout_des.run(
                mode=mode,
                concurrency=concurrency,
                qps=qps,
                num_requests=num_requests,
                isl=isl,
                osl=osl,
                prefix_hit_rate=prefix_hit_rate,
                warmup_reqs=warmup_reqs,
                workload_dist=workload_dist,
                progress_cb=None,
                drain_tail=drain_tail,
                _is_scout=True,
            )
        except Exception:
            return

        plan = getattr(cache, "resource_plan", None)
        ls_workers = max(1, int(getattr(plan, "lockstep_workers", 1) or 1))
        ls_threads_conc = max(1, int(getattr(plan, "lockstep_threads", getattr(cache, "comm_threads", 4)) or 4))
        ls_threads_solo = max(ls_threads_conc, int(getattr(plan, "lockstep_solo_threads", ls_threads_conc) or ls_threads_conc))
        batch_workers = max(1, int(getattr(plan, "batch_worker_concurrency", getattr(cache, "max_concurrent_sims", 1)) or 1))

        def _notify_prewarm(
            phase_stage: str,
            done_n: int,
            tot_n: int,
            step_kind: str = "Decode",
            *,
            sub_frac: float = 0.0,
            detail: str = "",
        ):
            if progress_cb is None:
                return
            eff_done = min(float(tot_n), float(done_n) + max(0.0, min(0.99, float(sub_frac))))
            frac = 0.01 + 0.04 * (eff_done / float(max(1, tot_n)))
            ctx_str = f"{phase_stage} · {int(done_n)}/{int(tot_n)}"
            if detail:
                ctx_str = f"{ctx_str} · {detail}"
            try:
                progress_cb(
                    frac,
                    0,
                    {
                        "phase_stage": phase_stage,
                        "step_kind": step_kind,
                        "custom_ctx": ctx_str,
                        "pf_tok_max_rank": 0,
                        "pf_tokens_step": 0,
                        "dec_seqs_step": 0,
                        "dec_seqs_max_rank": 0,
                        "completed": int(done_n),
                        "target_completed": int(tot_n),
                        "running": int(concurrency),
                    },
                )
            except Exception:
                pass

        # Phase B1: N-GPU full-lockstep pre-warming (largest token & KV buckets first = LPT schedule).
        # Exhaustive mode (especially prefill tok>=512) uses multi-GB per process and MUST serialize
        # heavy prefill buckets to 1 worker (full solo threads) to avoid OOM / swap thrashing.
        if steady_ls_jobs and hasattr(cache, "eval_lockstep_layer_closed_loop"):
            ls_list = sorted(
                steady_ls_jobs.items(),
                key=lambda kv: (
                    -int(kv[0][1]),
                    -(int(kv[0][2]) if len(kv[0]) > 2 else 0),
                    0 if kv[0][0] == "prefill" else 1,
                ),
            )
            is_exhaustive_ls = (
                str(getattr(cache, "lockstep_precision", "") or "").strip().lower() == "exhaustive"
                or bool(getattr(cache, "lockstep_full_grid", False))
            )
            has_heavy_exh_prefill = is_exhaustive_ls and any(
                str(bkey[0]).lower() == "prefill" and int(bkey[1] or 0) >= 512
                for bkey, _ in ls_list
            )
            if is_exhaustive_ls:
                exh_cap = max(1, int(getattr(plan, "lockstep_exhaustive_workers", 1) or 1))
                eff_ls_workers = 1 if has_heavy_exh_prefill else min(ls_workers, exh_cap, len(ls_list))
            else:
                eff_ls_workers = min(ls_workers, len(ls_list))
            eff_ls_threads = ls_threads_solo if eff_ls_workers <= 1 else ls_threads_conc
            tot_ls = len(ls_list)
            stage_lbl = (
                f"并行预热多卡锁步 ({eff_ls_workers}路×{eff_ls_threads}线程)"
                if eff_ls_workers > 1
                else f"串行预热多卡锁步 ({eff_ls_threads}线程)"
            )
            _notify_prewarm(stage_lbl, 0, tot_ls, "Prefill")
            _ls_prog_lock = threading.Lock()
            _ls_done_count = 0
            _ls_sub_fracs: Dict[int, float] = {}

            def _make_ls_cb(job_idx: int, bkey: Any):
                ph_lbl = str(bkey[0]) if isinstance(bkey, (list, tuple)) and len(bkey) > 0 else "lockstep"
                tok_lbl = int(bkey[1]) if isinstance(bkey, (list, tuple)) and len(bkey) > 1 else 0
                step_k = "Prefill" if ph_lbl == "prefill" else "Decode"

                def _cb(k_done: int, k_tot: int, k_nm: str, _k_cyc: int) -> None:
                    nonlocal _ls_done_count
                    with _ls_prog_lock:
                        _ls_sub_fracs[job_idx] = float(k_done) / float(max(1, k_tot))
                        cur_done = _ls_done_count
                        cur_sub = sum(_ls_sub_fracs.values())
                    _notify_prewarm(
                        stage_lbl,
                        cur_done,
                        tot_ls,
                        step_k,
                        sub_frac=min(0.99, cur_sub),
                        detail=f"{ph_lbl} tok={tok_lbl} · {k_done}/{k_tot} {k_nm}",
                    )
                return _cb

            def _run_one_ls(job_idx: int, bkey: Any, kw: Dict[str, Any]):
                try:
                    return cache.eval_lockstep_layer_closed_loop(
                        threads_override=eff_ls_threads,
                        progress_cb=_make_ls_cb(job_idx, bkey),
                        **kw,
                    )
                except TypeError:
                    # Backward-compatible fallback for custom test mocks without progress_cb kwarg
                    return cache.eval_lockstep_layer_closed_loop(
                        threads_override=eff_ls_threads,
                        **kw,
                    )

            if eff_ls_workers > 1:
                with ThreadPoolExecutor(max_workers=eff_ls_workers) as pool:
                    fut_map = {
                        pool.submit(_run_one_ls, idx_j, bkey, kw): idx_j
                        for idx_j, (bkey, kw) in enumerate(ls_list)
                    }
                    for fut in as_completed(fut_map):
                        idx_j = fut_map[fut]
                        fut.result()
                        with _ls_prog_lock:
                            _ls_sub_fracs.pop(idx_j, None)
                            _ls_done_count += 1
                            cur_done = _ls_done_count
                            cur_sub = sum(_ls_sub_fracs.values())
                        _notify_prewarm(stage_lbl, cur_done, tot_ls, "Prefill", sub_frac=min(0.99, cur_sub))
            else:
                for idx_j, (bkey, kw) in enumerate(ls_list):
                    _run_one_ls(idx_j, bkey, kw)
                    with _ls_prog_lock:
                        _ls_sub_fracs.pop(idx_j, None)
                        _ls_done_count = idx_j + 1
                    _notify_prewarm(stage_lbl, idx_j + 1, tot_ls, "Prefill")

        # Phase B2: Parallel single-GPU steady-state step & `.co` pre-warming (T=1 across batch_workers)
        # Skip step pre-warm when L4 surrogate is active so surrogate maintains its own audit budget.
        ratios = []
        if steady_step_jobs and not bool(getattr(self.oracle, "enable_l4_surrogate", False)):
            with self.oracle._memo_lock:
                uncached_steps = [
                    (mk, kw, sh_ms)
                    for mk, (kw, sh_ms) in steady_step_jobs.items()
                    if mk not in self.oracle.step_memo
                ]
            # Longest-Processing-Time first: prefill & largest batch shapes start immediately
            uncached_steps.sort(
                key=lambda item: (
                    -int(item[1].get("pf_tokens", 0) or 0),
                    -int(item[1].get("dec_seqs", 0) or 0),
                    -float(item[1].get("avg_dec_kv", 0.0) or 0.0),
                )
            )
            eff_bw = min(batch_workers, len(uncached_steps)) if uncached_steps else 0
            if eff_bw > 0:
                _notify_prewarm(f"并行预热稳态算子 ({eff_bw}路)", 0, len(uncached_steps), "Decode")

                def _eval_one_step(item):
                    _mk, kw, sh_ms = item
                    if hasattr(cache, "batch_prewarm_context"):
                        with cache.batch_prewarm_context(threads_override=1):
                            res = self.oracle.eval_step(**kw)
                    else:
                        res = self.oracle.eval_step(**kw)
                    c_ms = float(res.get("step_ms", 0.0) or 0.0)
                    if c_ms > 0.0 and sh_ms > 0.0:
                        return c_ms / sh_ms
                    return None

                if eff_bw > 1:
                    done_st = 0
                    with ThreadPoolExecutor(max_workers=eff_bw) as pool:
                        futs = [pool.submit(_eval_one_step, it) for it in uncached_steps]
                        for fut in as_completed(futs):
                            r_val = fut.result()
                            if r_val is not None:
                                ratios.append(r_val)
                            done_st += 1
                            if done_st == len(uncached_steps) or (done_st % max(1, len(uncached_steps) // 8) == 0):
                                _notify_prewarm(f"并行预热稳态算子 ({eff_bw}路)", done_st, len(uncached_steps), "Decode")
                else:
                    for idx_s, it in enumerate(uncached_steps, 1):
                        r_val = _eval_one_step(it)
                        if r_val is not None:
                            ratios.append(r_val)
                        _notify_prewarm("预热稳态算子", idx_s, len(uncached_steps), "Decode")

        # Calibrate warmup analytic shadow from pre-warmed steady-state cycle/analytic ratio
        if hasattr(self.oracle, "set_warmup_shadow"):
            if ratios:
                ratios.sort()
                med_ratio = ratios[len(ratios) // 2]
            else:
                med_ratio = 1.0
            self.oracle.set_warmup_shadow(shadow_oracle, time_scale=med_ratio)

        if hasattr(cache, "save_cache"):
            try:
                cache.save_cache()
            except Exception:
                pass

    def run(self, mode="closed-loop", concurrency=16, qps=2.0, num_requests=48,
            isl=8192, osl=1024, prefix_hit_rate=0.0, warmup_reqs=None, workload_dist="inferencex",
            progress_cb=None, drain_tail=False, _is_scout=False):
        """
        Run single-node serving DES and return detailed framework-level metrics.
        """
        if not _is_scout:
            self._prewarm_steady_state_caches(
                mode=mode,
                concurrency=concurrency,
                qps=qps,
                num_requests=num_requests,
                isl=isl,
                osl=osl,
                prefix_hit_rate=prefix_hit_rate,
                warmup_reqs=warmup_reqs,
                workload_dist=workload_dist,
                drain_tail=drain_tail,
                progress_cb=progress_cb,
            )
        dp_ranks = max(1, int(self.hbm_budget["dp_ranks"]))
        block_size = max(1, int(self.profile.get("kv_block_size", 1)))
        high_watermark = float(self.profile.get("kv_high_watermark", 0.95))
        max_tokens_per_gpu = int(self.hbm_budget["max_tokens_per_gpu"])
        extra_spec_slots_base = 1 + int(self.oracle.mtp_k)
        extra_spec_slots_base += int(self.profile.get("spec_extra_kv_slots", 0))

        # Entry capacity validation (Review H-03): fail fast with a clear error instead of spinning
        # forever when even the smallest request can never fit into a single rank's KV capacity.
        dist_key = str(workload_dist or "inferencex").strip().lower()
        if dist_key == "inferencex":
            min_req_isl = max(64, int(isl * 0.80))
        elif dist_key == "gamma":
            min_req_isl = max(64, int(isl * 0.25))
        else:
            min_req_isl = max(64, int(isl * 0.92))
        effective_kv_cap = int(max_tokens_per_gpu * high_watermark)
        min_req_kv = min_req_isl + 1 + extra_spec_slots_base
        if min_req_kv > effective_kv_cap:
            raise ValueError(
                "DES cannot admit any request: minimum request needs ~"
                f"{min_req_kv:,} KV tokens (isl>={min_req_isl:,} + 1 output token + "
                f"{extra_spec_slots_base} speculative slot(s)), but per-rank effective KV capacity is "
                f"{effective_kv_cap:,} tokens (max_tokens_per_gpu={max_tokens_per_gpu:,}, "
                f"high_watermark={high_watermark}). Reduce isl or increase KV budget / DP ranks."
            )

        prefix_cache_enabled = bool(self.profile.get("prefix_cache_enabled", True))
        kv_cluster = DPClusterKVCache(
            dp_ranks=dp_ranks,
            max_tokens_per_rank=max_tokens_per_gpu,
            block_size=block_size,
            high_watermark=high_watermark,
            enable_prefix_sharing=prefix_cache_enabled,
        )
        chunk_budget = max(64, int(self.profile.get("chunked_prefill_size", 4096)))
        max_prefill_tokens = int(self.profile.get("max_prefill_tokens", max(chunk_budget, 16384)))
        long_pf_thresh = int(self.profile.get("long_prefill_token_threshold", 0) or 0)
        max_running_per_rank = max(1, int(self.profile.get("max_running_requests", 256)))
        policy = self.profile.get("scheduler_policy", "prefill_prioritized_chunked")
        queue_policy = self.profile.get("queue_policy", "lpm")
        enable_mixed_chunk = bool(self.profile.get("enable_mixed_chunk", policy == "unified_chunked"))
        dp_sync_mode = str(self.profile.get("dp_attn_sync_mode", "mode_align") or "mode_align").lower()
        preemption_mode = self.profile.get("preemption_mode", "recompute_lifo")
        retract_fraction = float(self.profile.get("retract_fraction", 0.25))
        init_new_tok_ratio = float(self.profile.get("init_new_token_ratio", 0.70 if policy != "unified_chunked" else 1.0))
        min_new_tok_ratio = float(self.profile.get("min_new_token_ratio", 0.20))
        cur_new_tok_ratio = init_new_tok_ratio
        conservativeness = float(self.profile.get("schedule_conservativeness", 1.0))
        eplb_enabled = bool(self.profile.get("eplb_enabled", False))
        eplb_interval = max(1, int(self.profile.get("eplb_rebalance_interval", 1000)))
        eplb_overhead_ms = float(self.profile.get("eplb_rebalance_overhead_ms", 12.0))

        if warmup_reqs is None:
            warmup_reqs = (concurrency * 2) if (mode == "closed-loop" and num_requests >= concurrency * 4) else min(concurrency, num_requests // 4)
        drain_tail = bool(drain_tail)
        drain_reqs = min(concurrency, num_requests // 4) if (mode == "closed-loop" and num_requests >= concurrency * 3 and warmup_reqs > 0) else 0
        steady_end_completed = max(warmup_reqs + 1, num_requests - drain_reqs) if warmup_reqs > 0 else num_requests
        target_completed = num_requests if (drain_tail or mode != "closed-loop") else steady_end_completed

        future_arrivals = []
        next_req_id = 0
        rr_counter = 0

        def make_req(arr_ms):
            nonlocal next_req_id
            rid = next_req_id
            next_req_id += 1
            if dist_key == "inferencex":
                r_isl = max(64, int(isl * self.rng.uniform(0.80, 1.00)))
                r_osl = max(1, int(round(osl * self.rng.uniform(0.80, 1.00))))
            elif dist_key == "gamma":
                shape = 4.0
                r_isl = max(64, min(int(isl * 2.5), int(round(self.rng.gammavariate(shape, max(1.0, isl / shape))))))
                r_osl = max(1, min(int(osl * 2.5), int(round(self.rng.gammavariate(shape, max(0.25, osl / shape))))))
            else:
                # "fixed" / "uniform10": mean 1.0*isl / 1.0*osl with mild anti-convoy jitter
                r_isl = max(64, int(isl * self.rng.uniform(0.92, 1.08)))
                r_osl = max(1, int(round(osl * self.rng.uniform(0.90, 1.10))))
            if prefix_cache_enabled and prefix_hit_rate > 0.0:
                raw_hit = int(r_isl * max(0.0, min(0.95, prefix_hit_rate)))
                hit_tok = (raw_hit // block_size) * block_size
            else:
                hit_tok = 0
            # Group concurrent requests into shared prefix buckets (up to 4 system prompts per rank)
            n_prompt_groups = max(1, dp_ranks * 2)
            return Request(
                req_id=rid, arrival_ms=arr_ms, isl=r_isl, osl=r_osl,
                prefix_hit_tokens=hit_tok, prefilled_tokens=hit_tok,
                recompute_target_tokens=r_isl,
                prefix_group=(rid % n_prompt_groups),
            )

        waiting = []
        running_map = {}
        waiting_dirty = False
        completed = []

        if mode == "closed-loop":
            for i in range(min(concurrency, num_requests)):
                req = make_req(i * 15.0)
                heapq.heappush(future_arrivals, (req.arrival_ms, req.req_id, req))
            total_to_spawn = num_requests
        else:
            t_arr = 0.0
            for _ in range(num_requests):
                t_arr += self.rng.expovariate(max(1e-4, qps)) * 1000.0
                req = make_req(t_arr)
                heapq.heappush(future_arrivals, (req.arrival_ms, req.req_id, req))
            total_to_spawn = num_requests

        # SGLang dynamic `new_token_ratio` is only authentic for prefill-prioritized scheduling;
        # vLLM V1 unified chunked keeps a fixed ratio unless the profile explicitly opts in (Review M-07).
        dynamic_new_tok_ratio = (policy != "unified_chunked") or bool(
            self.profile.get("dynamic_new_token_ratio", False)
        )

        t_now = 0.0
        steps = 0
        warmup_steps = 0
        steady_steps = 0
        drain_steps = 0
        graph_steps = 0
        piecewise_steps = 0
        mixed_steps = 0
        host_bound_steps = 0
        spec_disabled_steps = 0
        tbo_active_steps = 0
        max_active_seqs = 0
        graph_replay_steps = 0
        eager_fallback_steps = 0
        has_graph_launch_stats = False
        eplb_rebalances = 0
        dp_imbalance_sum = 0.0
        total_step_gpu_ms = 0.0
        total_step_comm_ms = 0.0
        total_dp_sync_ms = 0.0
        active_exp_sum = 0.0
        moe_skew_sum = 0.0

        # Check once whether oracle.eval_step accepts `is_warmup` (preserves compatibility with mocks)
        try:
            _eval_supports_warmup = "is_warmup" in inspect.signature(self.oracle.eval_step).parameters
        except (TypeError, ValueError):
            _eval_supports_warmup = False

        # True steady-state measurement window [win_start_ms, win_end_ms]
        win_start_ms = 0.0 if warmup_reqs <= 0 else None
        win_end_ms = None
        steady_kv_stats = None
        win_out_tokens = 0
        win_in_tokens = 0
        win_completed = []
        steady_conc_time_sum = 0.0
        steady_time_sum = 0.0
        total_recomputed_tokens = 0
        completed_work_tokens = 0
        no_progress_steps = 0
        max_no_progress_steps = 100
        _last_prog_ts = time.monotonic()
        _last_prog_frac = 0.0

        def _compute_progress_frac() -> float:
            if target_completed <= 0:
                return 0.0
            if len(completed) >= target_completed:
                return 1.0
            req_frac = float(len(completed)) / float(target_completed)
            inflight_tok = sum(r.prefilled_tokens + r.generated_tokens for r in running_map.values())
            work_total = max(1, target_completed * max(1, int(isl) + int(osl)))
            tok_frac = min(0.99, float(completed_work_tokens + inflight_tok) / float(work_total))
            return min(0.99, max(req_frac, tok_frac))

        def _emit_des_progress(
            *,
            pf_tok_max: int,
            pf_tok_sum: int,
            dec_seqs: int,
            dec_max_r: int,
            force: bool = False,
        ) -> None:
            nonlocal _last_prog_ts, _last_prog_frac
            if progress_cb is None or target_completed <= 0:
                return
            _frac = _compute_progress_frac()
            _now_mono = time.monotonic()
            if not force and not ((_frac - _last_prog_frac >= 0.02 or _now_mono - _last_prog_ts >= 0.5) and _frac < 1.0):
                return
            _last_prog_ts = _now_mono
            _last_prog_frac = _frac
            if win_start_ms is None:
                phase_stage = "预热"
            elif win_end_ms is None:
                phase_stage = "稳态"
            else:
                phase_stage = "排空"
            if pf_tok_sum > 0 and dec_seqs > 0:
                step_kind = "Mixed"
            elif pf_tok_sum > 0:
                step_kind = "Prefill"
            else:
                step_kind = "Decode"
            detail = {
                "phase_stage": phase_stage,
                "step_kind": step_kind,
                "pf_tok_max_rank": int(pf_tok_max),
                "pf_tokens_step": int(pf_tok_sum),
                "dec_seqs_step": int(dec_seqs),
                "dec_seqs_max_rank": int(dec_max_r),
                "completed": int(len(completed)),
                "target_completed": int(target_completed),
                "running": int(len(running_map)),
            }
            try:
                progress_cb(_frac, steps, detail)
            except TypeError:
                try:
                    progress_cb(_frac, steps)
                except Exception:
                    pass
            except Exception:
                pass

        while len(completed) < target_completed:
            # 1. Admit newly arrived requests up to t_now and assign DP rank via dp_lb_policy
            while future_arrivals and future_arrivals[0][0] <= t_now:
                _, _, req = heapq.heappop(future_arrivals)
                req.dp_rank = self._select_dp_rank(req, dp_ranks, running_map.values(), waiting, rr_counter)
                rr_counter += 1
                if prefix_cache_enabled and req.prefix_hit_tokens > 0:
                    if kv_cluster.pool(req.dp_rank).consume_eviction_miss(req.prefix_group):
                        req.prefilled_tokens = 0
                waiting.append(req)
                waiting_dirty = True

            if not waiting and not running_map:
                if future_arrivals:
                    t_now = future_arrivals[0][0]
                    continue
                else:
                    break

            # Open steady-state measurement window once warmup completions have settled.
            # Snapshot KV reporting counters/peaks here so warmup is excluded from final metrics
            # while 100% of live KV/Prefix cache residency & eviction state stays intact!
            if win_start_ms is None and len(completed) >= warmup_reqs:
                win_start_ms = t_now
                kv_cluster.reset_stats_for_window()

            # Order waiting queue (LPM vs FCFS; preempted requests keep priority at front)
            if waiting_dirty and queue_policy == "lpm" and len(waiting) > 1:
                waiting.sort(key=lambda r: (0 if r.preempt_count > 0 else 1, -r.prefix_hit_tokens, r.arrival_ms))
                waiting_dirty = False

            # 2. Per-DP-Rank Scheduling (authentic independent per-rank schedulers!)
            rank_running_cnt = [0] * dp_ranks
            rank_decode_reqs = [[] for _ in range(dp_ranks)]
            rank_prefill_reqs = [[] for _ in range(dp_ranks)]
            for r in running_map.values():
                rank_running_cnt[r.dp_rank] += 1
                if r.is_prefill_done:
                    rank_decode_reqs[r.dp_rank].append(r)
                else:
                    rank_prefill_reqs[r.dp_rank].append(r)

            per_rank_budget = [min(chunk_budget, max_prefill_tokens) for _ in range(dp_ranks)]
            rank_active_decodes = [[] for _ in range(dp_ranks)]
            rank_scheduled_prefills = [[] for _ in range(dp_ranks)]
            any_retract_this_step = False

            if policy == "unified_chunked":
                # --- vLLM V1 Unified Chunked Scheduler: DECODE-FIRST protects ITL ---
                for d in range(dp_ranks):
                    for req in list(rank_decode_reqs[d]):
                        if per_rank_budget[d] <= 0:
                            break
                        if kv_cluster.ensure_request_blocks(req, req.current_kv_len + extra_spec_slots_base):
                            rank_active_decodes[d].append(req)
                            per_rank_budget[d] = max(0, per_rank_budget[d] - 1)
                        else:
                            self._preempt_request(req, kv_cluster, running_map, waiting)
                            waiting_dirty = True
                            rank_running_cnt[d] = max(0, rank_running_cnt[d] - 1)
                            any_retract_this_step = True

                    # Running chunked prefills get next slice of remaining budget
                    for req in list(rank_prefill_reqs[d]):
                        if per_rank_budget[d] <= 0:
                            break
                        chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            chunk = min(chunk, long_pf_thresh)
                        if kv_cluster.ensure_request_blocks(req, req.prefilled_tokens + chunk):
                            rank_scheduled_prefills[d].append((req, chunk))
                            per_rank_budget[d] -= chunk
                        else:
                            self._preempt_request(req, kv_cluster, running_map, waiting)
                            waiting_dirty = True
                            rank_running_cnt[d] = max(0, rank_running_cnt[d] - 1)
                            any_retract_this_step = True

                # Admit waiting requests per rank with leftover token budget
                still_waiting = []
                for req in waiting:
                    d = req.dp_rank
                    if rank_running_cnt[d] < max_running_per_rank and per_rank_budget[d] > 0:
                        first_chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            first_chunk = min(first_chunk, long_pf_thresh)
                        target_kv = req.prefilled_tokens + first_chunk
                        if (
                            kv_cluster.can_admit(d, req, target_kv, conservativeness, cur_new_tok_ratio)
                            and kv_cluster.ensure_request_blocks(req, target_kv)
                        ):
                            running_map[req.req_id] = req
                            rank_running_cnt[d] += 1
                            rank_scheduled_prefills[d].append((req, first_chunk))
                            per_rank_budget[d] -= first_chunk
                            continue
                    still_waiting.append(req)
                waiting = still_waiting
            else:
                # --- SGLang Prefill-Prioritized Scheduler: PREFILL-FIRST protects TTFT ---
                still_waiting = []
                for req in waiting:
                    d = req.dp_rank
                    if rank_running_cnt[d] < max_running_per_rank and per_rank_budget[d] > 0:
                        first_chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            first_chunk = min(first_chunk, long_pf_thresh)
                        target_kv = req.prefilled_tokens + first_chunk
                        if (
                            kv_cluster.can_admit(d, req, target_kv, conservativeness, cur_new_tok_ratio)
                            and kv_cluster.ensure_request_blocks(req, target_kv)
                        ):
                            running_map[req.req_id] = req
                            rank_running_cnt[d] += 1
                            rank_scheduled_prefills[d].append((req, first_chunk))
                            per_rank_budget[d] -= first_chunk
                            continue
                    still_waiting.append(req)
                waiting = still_waiting

                for d in range(dp_ranks):
                    already_ids = {r.req_id for r, _ in rank_scheduled_prefills[d]}
                    for req in rank_prefill_reqs[d]:
                        if req.req_id in already_ids or per_rank_budget[d] <= 0:
                            continue
                        chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            chunk = min(chunk, long_pf_thresh)
                        if kv_cluster.ensure_request_blocks(req, req.prefilled_tokens + chunk):
                            rank_scheduled_prefills[d].append((req, chunk))
                            per_rank_budget[d] -= chunk

                any_pf_cluster = any(len(rank_scheduled_prefills[d]) > 0 for d in range(dp_ranks))
                for d in range(dp_ranks):
                    rank_has_pf = len(rank_scheduled_prefills[d]) > 0
                    # SGLang DP-Attention `mode_align`: if any rank runs prefill and mixed-chunk is off,
                    # all ranks align on the prefill step so pure-decode steps remain 100% Full HIP Graph.
                    if enable_mixed_chunk:
                        run_dec_d = True
                    elif dp_sync_mode == "mode_align":
                        run_dec_d = not any_pf_cluster
                    else:
                        run_dec_d = not rank_has_pf
                    if not run_dec_d:
                        continue

                    retracted_rank = False
                    for req in list(rank_decode_reqs[d]):
                        if retracted_rank:
                            break
                        if kv_cluster.ensure_request_blocks(req, req.current_kv_len + extra_spec_slots_base):
                            rank_active_decodes[d].append(req)
                        else:
                            any_retract_this_step = True
                            if preemption_mode == "retract_batch":
                                rank_decs = [r for r in rank_decode_reqs[d] if r.req_id in running_map]
                                n_retract = max(1, int(math.ceil(len(rank_decs) * retract_fraction)))
                                victims = rank_decs[-n_retract:]
                                for v in victims:
                                    if v in rank_active_decodes[d]:
                                        rank_active_decodes[d].remove(v)
                                    self._preempt_request(v, kv_cluster, running_map, waiting)
                                    waiting_dirty = True
                                retracted_rank = True
                            else:
                                self._preempt_request(req, kv_cluster, running_map, waiting)
                                waiting_dirty = True

            # SGLang dynamic `new_token_ratio` control: decay when healthy, snap up on retraction.
            # vLLM V1 unified chunked does not use this heuristic (Review M-07).
            if dynamic_new_tok_ratio:
                if any_retract_this_step:
                    cur_new_tok_ratio = min(1.0, max(init_new_tok_ratio, cur_new_tok_ratio + 0.15))
                else:
                    cur_new_tok_ratio = max(min_new_tok_ratio, cur_new_tok_ratio - 0.005)

            scheduled_prefills = [item for d in range(dp_ranks) for item in rank_scheduled_prefills[d]]
            active_decodes = [r for d in range(dp_ranks) for r in rank_active_decodes[d]]
            pf_tokens_step = sum(ch for _, ch in scheduled_prefills)
            dec_seqs_step = len(active_decodes)

            rank_pf = [sum(ch for _, ch in rank_scheduled_prefills[d]) for d in range(dp_ranks)]
            pf_tok_max_rank = max(rank_pf) if scheduled_prefills else 0
            rank_dec = [len(rank_active_decodes[d]) for d in range(dp_ranks)]
            dec_seqs_max_rank = max(rank_dec) if active_decodes else 0

            if pf_tokens_step == 0 and dec_seqs_step == 0:
                # No schedulable work this iteration (Review H-03). Preempt a running request
                # if possible; otherwise either jump to the next arrival or fail loudly instead
                # of spinning forever with a frozen event clock.
                no_progress_steps += 1
                if running_map:
                    _, victim = running_map.popitem()
                    self._preempt_request(victim, kv_cluster, running_map, waiting)
                    waiting_dirty = True
                    if no_progress_steps <= max_no_progress_steps:
                        continue
                    raise RuntimeError(
                        f"DES made no progress for {max_no_progress_steps} consecutive iterations after "
                        f"preempting running requests (waiting={len(waiting)}, running={len(running_map)}, "
                        f"isl={isl}, osl={osl}, max_tokens_per_gpu={max_tokens_per_gpu}, "
                        f"high_watermark={high_watermark})."
                    )
                if waiting:
                    # Nothing is running, yet waiting requests cannot be admitted. With no
                    # executable step the KV pool can never change -> genuine deadlock.
                    raise RuntimeError(
                        "DES deadlock: no request can be admitted and no step can run "
                        f"(waiting={len(waiting)}, running=0, isl={isl}, osl={osl}, "
                        f"prefix_hit_rate={prefix_hit_rate}, max_tokens_per_gpu={max_tokens_per_gpu}, "
                        f"high_watermark={high_watermark}, "
                        f"kv_pool_used_blocks={sum(p.used_blocks for p in kv_cluster.pools)})."
                    )
                if future_arrivals:
                    t_now = max(t_now, future_arrivals[0][0])
                    continue
                break

            in_steady_window = (win_start_ms is not None and win_end_ms is None)

            if in_steady_window and dp_ranks > 1:
                rank_tot = [rank_pf[d] + rank_dec[d] for d in range(dp_ranks)]
                avg_r = sum(rank_tot) / float(dp_ranks)
                if avg_r > 0:
                    dp_imbalance_sum += max(rank_tot) / avg_r

            avg_dec_kv = (
                sum(r.current_kv_len for r in active_decodes) / float(dec_seqs_step)
                if dec_seqs_step > 0 else 0.0
            )
            avg_pf_kv = (
                sum(r.prefilled_tokens + ch for r, ch in scheduled_prefills) / float(len(scheduled_prefills))
                if scheduled_prefills else 0.0
            )

            skew = self._sample_skew(is_prefill_dominant=(pf_tokens_step > dec_seqs_step * 4))
            _emit_des_progress(
                pf_tok_max=pf_tok_max_rank,
                pf_tok_sum=pf_tokens_step,
                dec_seqs=dec_seqs_step,
                dec_max_r=dec_seqs_max_rank,
                force=(steps == 0),
            )
            if _eval_supports_warmup:
                step_info = self.oracle.eval_step(
                    dec_seqs=dec_seqs_step,
                    dec_seqs_max_rank=dec_seqs_max_rank,
                    pf_tokens=pf_tokens_step,
                    pf_tok_max_rank=pf_tok_max_rank,
                    avg_dec_kv=avg_dec_kv,
                    avg_pf_kv=avg_pf_kv,
                    skew_factor=skew,
                    rank_pf=rank_pf,
                    rank_dec=rank_dec,
                    is_warmup=(not in_steady_window),
                )
            else:
                step_info = self.oracle.eval_step(
                    dec_seqs=dec_seqs_step,
                    dec_seqs_max_rank=dec_seqs_max_rank,
                    pf_tokens=pf_tokens_step,
                    pf_tok_max_rank=pf_tok_max_rank,
                    avg_dec_kv=avg_dec_kv,
                    avg_pf_kv=avg_pf_kv,
                    skew_factor=skew,
                    rank_pf=rank_pf,
                    rank_dec=rank_dec,
                )

            dt_ms = step_info["step_ms"]
            if eplb_enabled and steps > 0 and (steps % eplb_interval == 0):
                dt_ms += eplb_overhead_ms
                if in_steady_window:
                    eplb_rebalances += 1

            t_now += dt_ms
            no_progress_steps = 0
            steps += 1
            if win_start_ms is None:
                warmup_steps += 1
            elif win_end_ms is None:
                steady_steps += 1
            else:
                drain_steps += 1

            # Accumulate all statistical step metrics strictly inside the steady-state window
            # (warmup and drain-tail steps still evolve live KV/Prefix caches & queues).
            if in_steady_window:
                steady_conc_time_sum += len(running_map) * dt_ms
                steady_time_sum += dt_ms
                if len(running_map) > max_active_seqs:
                    max_active_seqs = len(running_map)
                total_step_gpu_ms += step_info["gpu_ms"]
                total_step_comm_ms += step_info["comm_ms"]
                total_dp_sync_ms += step_info.get("dp_sync_ms", 0.0)
                active_exp_sum += step_info["active_exp_local"]
                moe_skew_sum += float(step_info.get("moe_straggler_skew", 1.0))
                if step_info["graph_mode"] == "full_graph":
                    graph_steps += 1
                elif step_info["graph_mode"] == "piecewise":
                    piecewise_steps += 1
                if "graph_replay" in step_info or "eager_fallback" in step_info:
                    has_graph_launch_stats = True
                    if step_info.get("graph_replay"):
                        graph_replay_steps += 1
                    if step_info.get("eager_fallback"):
                        eager_fallback_steps += 1
                if dec_seqs_step > 0 and pf_tokens_step > 0:
                    mixed_steps += 1
                if step_info["host_bound"]:
                    host_bound_steps += 1
                if step_info.get("spec_disabled_by_bs"):
                    spec_disabled_steps += 1
                if step_info.get("tbo_active"):
                    tbo_active_steps += 1

            # 3. Advance prefill / recompute requests
            for req, ch in scheduled_prefills:
                is_recompute = req.input_counted
                req.prefilled_tokens += ch
                if is_recompute:
                    req.recomputed_tokens += ch
                    if in_steady_window:
                        total_recomputed_tokens += ch
                if req.is_prefill_done:
                    if not req.input_counted:
                        # First-time prefill completion: emits token #1 & records TTFT
                        req.input_counted = True
                        req.generated_tokens = 1
                        if req.first_token_ms < 0:
                            req.first_token_ms = t_now
                        req.last_token_ms = t_now
                        if in_steady_window:
                            win_in_tokens += req.isl
                            win_out_tokens += 1
                    else:
                        # Recompute finished: resume decode from existing generated_tokens!
                        # Do NOT touch last_token_ms so the next emitted token reflects the real preemption ITL spike.
                        pass

            # 4. Advance decode requests (with stochastic MTP/EAGLE acceptance)
            finished_this_step = []
            for req in active_decodes:
                acc = self._sample_mtp_accepted(step_info["use_mtp"])
                rem = req.osl - req.generated_tokens
                emit = min(acc, rem)
                if in_steady_window and emit > 0 and req.last_token_ms >= 0:
                    per_tok_itl = (t_now - req.last_token_ms) / float(emit)
                    for _ in range(emit):
                        req.itl_samples_ms.append(per_tok_itl)
                req.generated_tokens += emit
                req.last_token_ms = t_now
                if in_steady_window:
                    win_out_tokens += emit
                if req.generated_tokens >= req.osl:
                    finished_this_step.append(req)

            for req, _ in scheduled_prefills:
                if req.is_prefill_done and req.generated_tokens >= req.osl and req not in finished_this_step:
                    finished_this_step.append(req)

            # 5. Retire completed requests & spawn replacements in closed-loop mode
            for req in finished_this_step:
                req.finish_ms = t_now
                kv_cluster.release_request(req)
                running_map.pop(req.req_id, None)
                completed.append(req)
                completed_work_tokens += req.isl + req.osl
                if in_steady_window:
                    win_completed.append(req)
                elif req.req_id < warmup_reqs:
                    del req.itl_samples_ms[:]
                if mode == "closed-loop" and (
                    (not drain_tail and len(completed) < target_completed)
                    or (drain_tail and next_req_id < total_to_spawn)
                ):
                    new_req = make_req(t_now)
                    new_req.dp_rank = self._select_dp_rank(new_req, dp_ranks, running_map.values(), waiting, rr_counter)
                    rr_counter += 1
                    if prefix_cache_enabled and new_req.prefix_hit_tokens > 0:
                        if kv_cluster.pool(new_req.dp_rank).consume_eviction_miss(new_req.prefix_group):
                            new_req.prefilled_tokens = 0
                    waiting.append(new_req)
                    waiting_dirty = True
                # Close steady-state window before drain tail begins (or immediately when drain_tail=False)
                if (
                    win_start_ms is not None
                    and win_end_ms is None
                    and (
                        (warmup_reqs > 0 and len(completed) >= steady_end_completed)
                        or (not drain_tail and mode == "closed-loop" and len(completed) >= target_completed)
                        or (drain_tail and warmup_reqs > 0 and mode == "closed-loop" and next_req_id >= total_to_spawn and t_now > win_start_ms)
                    )
                ):
                    win_end_ms = t_now
                    steady_kv_stats = kv_cluster.snapshot_stats()

            if not drain_tail and mode == "closed-loop" and len(completed) >= target_completed:
                if win_end_ms is None:
                    win_end_ms = t_now
                    steady_kv_stats = kv_cluster.snapshot_stats()
                break

            _emit_des_progress(
                pf_tok_max=pf_tok_max_rank,
                pf_tok_sum=pf_tokens_step,
                dec_seqs=dec_seqs_step,
                dec_max_r=dec_seqs_max_rank,
            )

        # Finalize true steady-state window metrics
        if win_start_ms is None:
            win_start_ms = 0.0
        if win_end_ms is None:
            win_end_ms = t_now

        meas = win_completed if win_completed else [r for r in completed if r.req_id >= warmup_reqs]
        if not meas:
            meas = completed

        ttfts_steady = [r.first_token_ms - r.arrival_ms for r in meas if r.first_token_ms >= win_start_ms]
        ttfts = ttfts_steady if ttfts_steady else [r.first_token_ms - r.arrival_ms for r in meas if r.first_token_ms >= 0]
        _max_itl_samples = 2_000_000
        itl_sum = 0.0
        itl_count = 0
        for r in meas:
            buf = r.itl_samples_ms
            if buf:
                itl_sum += sum(buf)
                itl_count += len(buf)
        stride = max(1, (itl_count + _max_itl_samples - 1) // _max_itl_samples)
        all_itls = array("f")
        if stride == 1:
            for r in meas:
                if r.itl_samples_ms:
                    all_itls.extend(r.itl_samples_ms)
        else:
            pos = 0
            for r in meas:
                buf = r.itl_samples_ms
                n = len(buf)
                if not n:
                    continue
                start_off = (-pos) % stride
                if start_off < n:
                    all_itls.extend(buf[start_off::stride])
                pos += n
        e2es_steady = [r.finish_ms - r.arrival_ms for r in meas if r.finish_ms >= 0 and r.arrival_ms >= win_start_ms]
        e2es = e2es_steady if e2es_steady else [r.finish_ms - r.arrival_ms for r in meas if r.finish_ms >= 0]
        stat_steps = max(1, steady_steps)

        mean_itl = (itl_sum / itl_count) if itl_count else 0.0
        interactivity = (1000.0 / mean_itl) if mean_itl > 0 else 0.0

        wall_s = max(1e-6, (win_end_ms - win_start_ms) / 1000.0)
        eff_conc = steady_conc_time_sum / max(1e-6, steady_time_sum)
        ngpu = max(1, int(self.topology["world_size"]))

        # When warmup==0 and win_in_tokens was 0 (degenerate tiny run), fall back to completed totals
        if win_out_tokens == 0 and meas:
            win_out_tokens = sum(r.generated_tokens for r in meas)
            win_in_tokens = sum(r.isl for r in meas)

        out_tok_s_gpu = (win_out_tokens / wall_s) / float(ngpu)
        tot_tok_s_gpu = ((win_in_tokens + win_out_tokens) / wall_s) / float(ngpu)
        goodput_req_s = len(meas) / wall_s

        workload_mode = "open-loop" if str(mode).lower() == "open-loop" else "closed-loop"
        point_label = f"QPS={float(qps):g}" if workload_mode == "open-loop" else f"C={int(concurrency)}"
        exp_mtp = 1.0
        if self.oracle.mtp_k > 0:
            steps_mtp = max(1, int(self.oracle.mtp_k))
            topk_mtp = max(1, int(self.profile.get("spec_eagle_topk", 1)))
            eff_a = min(0.97, 1.0 - math.pow(1.0 - self.oracle.mtp_alpha, math.sqrt(topk_mtp)))
            p_stay = 1.0
            for _ in range(steps_mtp):
                p_stay *= eff_a
                exp_mtp += p_stay
        kv_stats = steady_kv_stats if steady_kv_stats is not None else kv_cluster.snapshot_stats()
        out = {
            "framework": self.profile["framework"],
            "workload_mode": workload_mode,
            "drain_tail": bool(drain_tail),
            "point_label": point_label,
            # Closed-loop: requested request concurrency. Open-loop: not applicable (None);
            # the solved internal concurrency is reported separately as eff_concurrency.
            "concurrency": None if workload_mode == "open-loop" else int(concurrency),
            "qps": float(qps) if workload_mode == "open-loop" else None,
            "requested_concurrency": int(concurrency),
            "eff_concurrency": round(eff_conc, 3),
            "measured_reqs": len(meas),
            "steps": steps,
            "steady_steps": steady_steps,
            "warmup_steps": warmup_steps,
            "drain_steps": drain_steps,
            "ttft_p50_ms": _percentile(ttfts, 50),
            "ttft_p90_ms": _percentile(ttfts, 90),
            "ttft_p99_ms": _percentile(ttfts, 99),
            "itl_mean_ms": mean_itl,
            "itl_p50_ms": _percentile(all_itls, 50),
            "itl_p90_ms": _percentile(all_itls, 90),
            "itl_p99_ms": _percentile(all_itls, 99),
            "e2e_p50_s": _percentile(e2es, 50) / 1000.0,
            "e2e_p99_s": _percentile(e2es, 99) / 1000.0,
            "goodput_req_s": round(goodput_req_s, 3),
            "interactivity": interactivity,
            "out_tok_s_gpu": out_tok_s_gpu,
            "tot_tok_s_gpu": tot_tok_s_gpu,
            "graph_hit_pct": 100.0 * graph_steps / stat_steps,
            "piecewise_pct": 100.0 * piecewise_steps / stat_steps,
            "mixed_step_pct": 100.0 * mixed_steps / stat_steps,
            "host_bound_pct": 100.0 * host_bound_steps / stat_steps,
            "spec_disabled_pct": 100.0 * spec_disabled_steps / stat_steps,
            "tbo_active_pct": 100.0 * tbo_active_steps / stat_steps,
            "preemptions": kv_stats["preemptions"],
            "recomputed_tokens": total_recomputed_tokens,
            "kv_evictions": kv_stats["evictions"],
            "prefix_eviction_misses": kv_stats["eviction_misses"],
            "prefix_shared_blocks_peak": kv_stats["peak_shared_blocks"],
            "new_token_ratio_final": round(cur_new_tok_ratio, 3),
            "peak_kv_pct": 100.0 * kv_stats["peak_utilization"],
            "avg_peak_kv_pct": 100.0 * kv_stats["avg_peak_utilization"],
            "dp_imbalance_ratio": (dp_imbalance_sum / stat_steps) if dp_ranks > 1 else 1.0,
            "dp_sync_ms": round(total_dp_sync_ms, 3),
            "eplb_rebalances": eplb_rebalances,
            "avg_active_exp": active_exp_sum / stat_steps,
            "moe_straggler_skew": round(moe_skew_sum / stat_steps, 4),
            "avg_comm_share_pct": 100.0 * total_step_comm_ms / max(1e-6, total_step_gpu_ms),
            "hbm_budget": self.hbm_budget,
            "serving_mode": "cycle",
            "exp_mtp_accepted": round(exp_mtp, 3),
        }
        if has_graph_launch_stats:
            out["max_active_seqs"] = max_active_seqs
            out["graph_replay_steps"] = graph_replay_steps
            out["eager_fallback_steps"] = eager_fallback_steps
        if bool(getattr(self.oracle, "enable_l4_surrogate", False)) and hasattr(self.oracle, "get_execution_disclosures"):
            out["execution_disclosures"] = self.oracle.get_execution_disclosures()
        return out
