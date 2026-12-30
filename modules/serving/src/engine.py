"""
modules/serving/src/engine.py — Unified dual-mode runner for Layer 4 (serving).

Consumes:
  - Contract 3: `FrameworkBundle` (from Layer 3)
  - Contract 2: `OperatorOracle` (from Layer 2)
  - Contract 4: `WorkloadSpec`
Produces:
  - Contract 4: `ServingMetricsReport`
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from contracts import (
    FrameworkBundle,
    ServingMetricsReport,
    WorkloadSpec,
    match_inferencex_reference,
    resolve_parallel_topology,
    validate_mode,
)
from .des_engine import SingleNodeServingDES
from .fast_engine import SteadyStateServingModel
from .pd_disagg import DisaggregatedPDServingModel
from .step_oracle import HeteroSimStepOracle


def _emit_serving_progress(**fields: Any) -> None:
    if os.environ.get("HETEROSIM_PROGRESS") != "1":
        return
    try:
        payload = {k: v for k, v in fields.items() if v is not None}
        sys.stderr.write(f"__HSIM_PROGRESS__ {json.dumps(payload, ensure_ascii=False)}\n")
        sys.stderr.flush()
    except OSError:
        pass


def run_serving_simulation(
    bundle: FrameworkBundle,
    workload: WorkloadSpec,
    oracle,
    mode: str = "cycle",
    gpu_cfg: Optional[Dict[str, Any]] = None,
    fast_cal_overrides: Optional[Dict[str, float]] = None,
    l2_warm_residency: bool = True,
    multi_stream_overlap: bool = True,
    deployment_mode: str = "colocated",
    prefill_instances: int = 1,
    decode_instances: int = 2,
    prefill_parallel: str = "",
    decode_parallel: str = "",
    kv_transfer_mode: str = "layer_pipelined",
    progress_meta: Optional[Dict[str, Any]] = None,
) -> ServingMetricsReport:
    m = validate_mode(mode, "serving")
    dep_mode = str(deployment_mode or "colocated").lower().strip()
    if dep_mode not in ("colocated", "pd_disaggregated"):
        dep_mode = "colocated"
    t0 = time.perf_counter()

    topology = (
        (bundle.execution_graph or {}).get("topology")
        or (bundle.provenance or {}).get("topology")
        or resolve_parallel_topology(parallel=bundle.parallel, profile=bundle.framework_profile, model=bundle.model_spec)
    )
    parallel = topology["parallel"]
    eff_gpus = max(1, int(topology["world_size"]))
    if gpu_cfg is not None:
        gpu = dict(gpu_cfg)
    elif hasattr(oracle, "get_gpu_config"):
        gpu = oracle.get_gpu_config(bundle.gpu, eff_gpus=eff_gpus)
    else:
        raise ValueError("gpu_cfg must be supplied when oracle does not implement get_gpu_config()")
    gpu["num_gpus"] = eff_gpus

    oracle_mode = getattr(oracle, "oracle_mode", "fast")
    concurrencies = workload.concurrencies if workload.concurrencies else [16]
    is_open_loop = str(workload.workload_mode).lower() == "open-loop"

    if dep_mode == "pd_disaggregated":
        p_par = str(prefill_parallel or parallel)
        d_par = str(decode_parallel or parallel)
        pd_model = DisaggregatedPDServingModel(
            oracle,
            bundle.model_spec,
            gpu,
            bundle.framework_profile,
            num_prefill_instances=max(1, int(prefill_instances)),
            num_decode_instances=max(1, int(decode_instances)),
            prefill_parallel=p_par,
            decode_parallel=d_par,
            mtp_k=workload.mtp_k,
            mtp_alpha=workload.mtp_alpha,
            kv_transfer_mode=str(kv_transfer_mode or "layer_pipelined"),
        )
        pd_model.p_oracle.l2_warm_residency = bool(l2_warm_residency)
        pd_model.p_oracle.multi_stream_overlap = bool(multi_stream_overlap)
        pd_model.d_oracle.l2_warm_residency = bool(l2_warm_residency)
        pd_model.d_oracle.multi_stream_overlap = bool(multi_stream_overlap)

        eval_concs = [max(1, int(round(max(1.0, float(workload.qps)) * 8)))] if is_open_loop else concurrencies
        pmeta = progress_meta or {}
        point_offset = int(pmeta.get("point_offset", 0))
        total_points = max(1, int(pmeta.get("total_points", len(eval_concs))))
        bucket_tag = str(pmeta.get("bucket_label") or f"ISL {workload.isl} / OSL {workload.osl}")
        results: List[Dict[str, Any]] = []
        for idx, conc in enumerate(eval_concs):
            pt_idx = point_offset + idx + 1
            pt_cfg = f"{bucket_tag} · " + (f"QPS={float(workload.qps):g}" if is_open_loop else f"C={int(conc)}")
            pt_t0 = time.perf_counter()
            base_pct = 15.0 + 73.0 * ((pt_idx - 1) / float(total_points))
            _emit_serving_progress(
                stage=f"L4 PD-Disagg · {pt_cfg}",
                graph_region="Prefill 实例 + KV RDMA 传输 + Decode 实例计算图评估",
                point_index=pt_idx,
                total_points=total_points,
                completed_points=pt_idx - 1,
                point_config=pt_cfg,
                point_pct=10.0,
                overall_pct=round(base_pct, 1),
            )
            per_inst_conc = max(1, int(round(float(conc) / float(pd_model.num_d_inst))))
            pd_res = pd_model.run(
                decode_concurrency_per_inst=per_inst_conc,
                isl=workload.isl,
                osl=workload.osl,
                prefix_hit_rate=workload.prefix_hit_rate,
                include_network_detail=(idx == 0),
            )
            _emit_serving_progress(
                graph_region="PD 分离扫描点汇总完成",
                point_index=pt_idx,
                total_points=total_points,
                completed_points=pt_idx,
                point_config=pt_cfg,
                point_pct=100.0,
                point_elapsed_s=round(time.perf_counter() - pt_t0, 2),
                overall_pct=round(15.0 + 73.0 * (pt_idx / float(total_points)), 1),
            )
            itl_ms = float(pd_res["tpot_ms"])
            ttft_ms = float(pd_res["ttft_ms"])
            e2e_s = (ttft_ms + max(0, workload.osl - 1) * itl_ms) / 1000.0
            row = {
                "framework": bundle.framework,
                "workload_mode": "open-loop" if is_open_loop else "closed-loop",
                "point_label": f"QPS={float(workload.qps):g}" if is_open_loop else f"C={int(conc)}",
                "concurrency": None if is_open_loop else int(conc),
                "qps": float(workload.qps) if is_open_loop else None,
                "requested_concurrency": int(conc),
                "eff_concurrency": float(pd_res["total_decode_concurrency"]),
                "measured_reqs": max(1, int(workload.num_requests or conc * 2)),
                "steps": max(1, int(workload.osl)),
                "ttft_p50_ms": round(ttft_ms, 3),
                "ttft_p90_ms": round(ttft_ms * 1.15, 3),
                "ttft_p99_ms": round(ttft_ms * 1.30, 3),
                "itl_mean_ms": round(itl_ms, 3),
                "itl_p50_ms": round(itl_ms, 3),
                "itl_p90_ms": round(itl_ms * 1.12, 3),
                "itl_p99_ms": round(itl_ms * 1.25, 3),
                "e2e_p50_s": round(e2e_s, 3),
                "e2e_p99_s": round(e2e_s * 1.25, 3),
                "goodput_req_s": round(float(pd_res["goodput_req_s"]), 3),
                "interactivity": round(float(pd_res["interactivity"]), 3),
                "out_tok_s_gpu": round(float(pd_res["out_tok_s_gpu"]), 3),
                "tot_tok_s_gpu": round(float(pd_res["tot_tok_s_gpu"]), 3),
                "output_tok_s": round(float(pd_res["cluster_out_tok_s"]), 3),
                "graph_hit_pct": 100.0,
                "piecewise_pct": 0.0,
                "mixed_step_pct": 0.0,
                "host_bound_pct": 0.0,
                "spec_disabled_pct": 0.0,
                "tbo_active_pct": 0.0,
                "preemptions": 0,
                "recomputed_tokens": 0,
                "peak_kv_pct": round(
                    min(
                        100.0,
                        100.0
                        * (pd_res["decode_concurrency_per_inst"] * (workload.isl + workload.osl))
                        / max(1.0, float(pd_model.d_hbm_budget["total_cluster_kv_tokens"])),
                    ),
                    2,
                ),
                "avg_comm_share_pct": float(pd_res["decode_comm_share_pct"]),
                "moe_straggler_skew": float(pd_res["decode_moe_straggler_skew"]),
                "serving_mode": f"pd_disaggregated/{m}",
                "deployment_mode": "pd_disaggregated",
                "prefill_instances": pd_model.num_p_inst,
                "decode_instances": pd_model.num_d_inst,
                "prefill_parallel": p_par,
                "decode_parallel": d_par,
                "total_prefill_gpus": pd_res["total_prefill_gpus"],
                "total_decode_gpus": pd_res["total_decode_gpus"],
                "total_gpus": pd_res["total_gpus"],
                "prefill_util": pd_res["prefill_util"],
                "kv_rdma_util": pd_res["kv_rdma_util"],
                "decode_util": pd_res["decode_util"],
                "bottleneck_stage": pd_res["bottleneck_stage"],
                "kv_transfer_mode": pd_res["kv_transfer_mode"],
                "kv_bytes_per_req_mb": pd_res["kv_bytes_per_req_mb"],
                "kv_exposed_ms": pd_res["kv_exposed_ms"],
                "kv_full_transfer_ms": pd_res["kv_full_transfer_ms"],
                "cluster_kv_bw_gbs": pd_res["cluster_kv_bw_gbs"],
                "kv_network": pd_res.get("kv_network", {}),
            }
            results.append(row)

        hbm_budget = dict(pd_model.d_hbm_budget)
        oracle_calls = pd_model.p_oracle.oracle_calls + pd_model.d_oracle.oracle_calls
        oracle_hits = pd_model.p_oracle.oracle_hits + pd_model.d_oracle.oracle_hits
    else:
        step_oracle = HeteroSimStepOracle(
            oracle,
            bundle.model_spec,
            gpu,
            bundle.framework_profile,
            parallel=parallel,
            mtp_k=workload.mtp_k,
            mtp_alpha=workload.mtp_alpha,
            exec_graph=bundle.execution_graph or None,
            topology=topology,
            l2_warm_residency=l2_warm_residency,
            multi_stream_overlap=multi_stream_overlap,
        )

        inherited_hbm = bundle.hbm_budget if (bundle.hbm_budget and bundle.hbm_budget.get("max_tokens_per_gpu")) else None

        def _make_engine():
            if m == "cycle":
                return SingleNodeServingDES(
                    step_oracle,
                    bundle.model_spec,
                    gpu,
                    bundle.framework_profile,
                    parallel=parallel,
                    seed=workload.seed,
                    hbm_budget=inherited_hbm,
                    topology=topology,
                )
            return SteadyStateServingModel(
                step_oracle,
                bundle.model_spec,
                gpu,
                bundle.framework_profile,
                parallel=parallel,
                seed=workload.seed,
                cal_overrides=fast_cal_overrides,
                hbm_budget=inherited_hbm,
                topology=topology,
            )

        pmeta = progress_meta or {}
        point_offset = int(pmeta.get("point_offset", 0))
        local_points = 1 if is_open_loop else max(1, len(concurrencies))
        total_points = max(1, int(pmeta.get("total_points", local_points)))
        bucket_tag = str(pmeta.get("bucket_label") or f"ISL {workload.isl} / OSL {workload.osl}")
        completed_counter = [point_offset]

        def _eval_point(args_tuple):
            local_idx, conc = args_tuple
            pt_idx = point_offset + local_idx + 1
            pt_cfg = f"{bucket_tag} · " + (f"QPS={float(workload.qps):g}" if is_open_loop else f"C={int(conc)}")
            pt_t0 = time.perf_counter()
            base_pct = 15.0 + 73.0 * (min(completed_counter[0], total_points - 1) / float(total_points))
            has_moe = int((bundle.model_spec or {}).get("num_routed_experts", 0) or 0) > 1
            graph_desc = (
                "Prefill/Decode 全层计算图（MLA 注意力 → MoE 路由 + MORI EP 通信）"
                if has_moe
                else "Prefill/Decode 全层计算图（Attention → FFN + All-Reduce 通信）"
            )
            _emit_serving_progress(
                stage=f"L4 Serving ({m}) · {pt_cfg}",
                graph_region=graph_desc,
                point_index=pt_idx,
                total_points=total_points,
                completed_points=completed_counter[0],
                point_config=pt_cfg,
                point_pct=12.0,
                overall_pct=round(base_pct, 1),
            )
            eng = _make_engine()
            if is_open_loop and workload.num_requests <= 0:
                n_req = max(64, min(1024, int(round(max(1.0, float(workload.qps)) * 16))))
            elif workload.num_requests > 0:
                n_req = workload.num_requests
            elif workload.workload_dist == "inferencex":
                n_req = max(conc * 4, min(conc * 5, 160))
            else:
                n_req = max(conc * 4, min(conc * 5, 128))

            def _des_progress_cb(
                frac: float,
                cur_steps: int,
                detail: Optional[Dict[str, Any]] = None,
            ) -> None:
                f_clamped = max(0.0, min(0.99, float(frac)))
                pt_pct = round(12.0 + 83.0 * f_clamped, 1)
                ov_pct = round(15.0 + 73.0 * ((completed_counter[0] + f_clamped) / float(total_points)), 1)
                if isinstance(detail, dict):
                    custom_ctx = str(detail.get("custom_ctx") or "").strip()
                    if custom_ctx:
                        ctx_str = custom_ctx
                    else:
                        ph_stage = str(detail.get("phase_stage") or "稳态")
                        sk = str(detail.get("step_kind") or "Decode")
                        pf_max = int(detail.get("pf_tok_max_rank", 0) or 0)
                        dec_seqs = int(detail.get("dec_seqs_step", 0) or 0)
                        dec_max = int(detail.get("dec_seqs_max_rank", 0) or 0)
                        comp = int(detail.get("completed", 0) or 0)
                        tgt = int(detail.get("target_completed", 0) or 0)
                        if sk == "Prefill":
                            step_tag = f"Prefill ({pf_max} tok/卡)"
                        elif sk == "Mixed":
                            step_tag = f"Mixed (pf={pf_max}, dec={dec_max}/卡)"
                        else:
                            step_tag = f"Decode ({dec_seqs} seqs, {dec_max} seq/卡)"
                        ctx_str = f"{ph_stage} · 步 {int(cur_steps)} · {step_tag} · 请求 {comp}/{tgt}"
                else:
                    ctx_str = f"{graph_desc} · 步数 {int(cur_steps)}"
                if hasattr(oracle, "set_progress_context") and callable(oracle.set_progress_context):
                    try:
                        oracle.set_progress_context(ctx_str)
                    except Exception:
                        pass
                _emit_serving_progress(
                    stage=f"L4 Serving ({m}) · {pt_cfg}",
                    graph_region=ctx_str,
                    point_index=pt_idx,
                    total_points=total_points,
                    completed_points=completed_counter[0],
                    point_config=pt_cfg,
                    point_pct=pt_pct,
                    overall_pct=ov_pct,
                )

            run_kwargs = dict(
                mode=workload.workload_mode,
                concurrency=conc,
                qps=workload.qps,
                num_requests=n_req,
                isl=workload.isl,
                osl=workload.osl,
                prefix_hit_rate=workload.prefix_hit_rate,
                warmup_reqs=workload.warmup_reqs,
                workload_dist=workload.workload_dist,
                drain_tail=bool(getattr(workload, "drain_tail", False)),
            )
            if m == "cycle":
                run_kwargs["progress_cb"] = _des_progress_cb
            try:
                res = eng.run(**run_kwargs)
            finally:
                if hasattr(oracle, "set_progress_context") and callable(oracle.set_progress_context):
                    try:
                        oracle.set_progress_context("")
                    except Exception:
                        pass
            res["output_tok_s"] = round(res["out_tok_s_gpu"] * eff_gpus, 3)
            res["serving_mode"] = m
            res["deployment_mode"] = "colocated"
            completed_counter[0] = min(total_points, completed_counter[0] + 1)
            done_pct = 15.0 + 73.0 * (completed_counter[0] / float(total_points))
            _emit_serving_progress(
                graph_region=f"扫描点 {pt_idx}/{total_points} 调度收敛（已完成 {int(res.get('steps', 0))} 步）",
                point_index=pt_idx,
                total_points=total_points,
                completed_points=completed_counter[0],
                point_config=pt_cfg,
                point_pct=100.0,
                point_elapsed_s=round(time.perf_counter() - pt_t0, 2),
                overall_pct=round(done_pct, 1),
            )
            return res, eng.hbm_budget

        plan = getattr(oracle, "resource_plan", None)
        sweep_workers = int(getattr(plan, "sweep_workers", getattr(oracle, "max_concurrent_sims", 1)))

        if is_open_loop:
            qps_hint = max(1, int(round(max(1.0, float(workload.qps)) * 8)))
            pairs = [_eval_point((0, qps_hint))]
        elif oracle_mode == "cycle" and len(concurrencies) > 1 and sweep_workers > 1:
            indexed = list(enumerate(concurrencies))
            with ThreadPoolExecutor(max_workers=min(sweep_workers, len(concurrencies))) as pool:
                pairs = list(pool.map(_eval_point, indexed))
        else:
            pairs = [_eval_point((i, conc)) for i, conc in enumerate(concurrencies)]

        results = [p[0] for p in pairs]
        hbm_budget = pairs[0][1] if pairs else _make_engine().hbm_budget
        oracle_calls = step_oracle.oracle_calls
        oracle_hits = step_oracle.oracle_hits

    if hasattr(oracle, "save_cache"):
        try:
            oracle.save_cache()
        except Exception:
            pass

    elapsed = time.perf_counter() - t0

    # Strict InferenceX reference comparison (R-04)
    ref_cmp = match_inferencex_reference(
        gpu=bundle.gpu,
        model_name=bundle.model_spec.get("name", ""),
        parallel=parallel,
        isl=workload.isl,
        osl=workload.osl,
        workload_mode=workload.workload_mode,
        prefix_hit_rate=workload.prefix_hit_rate,
        deployment_mode=dep_mode,
        results=results,
    )

    return ServingMetricsReport(
        mode=m,
        framework=bundle.framework,
        model=bundle.model_spec.get("name", "unknown"),
        gpu=bundle.gpu,
        parallel=parallel,
        oracle_mode=oracle_mode,
        results=results,
        hbm_budget=hbm_budget,
        oracle_calls=oracle_calls,
        oracle_hits=oracle_hits,
        elapsed_s=round(elapsed, 4),
        reference_comparison=ref_cmp,
    )
