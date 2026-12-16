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
import time
from typing import Any, Dict, List, Optional

from contracts import FrameworkBundle, ServingMetricsReport, WorkloadSpec, validate_mode
from modules.framework_graph.src.adapter import resolve_parallel_topology
from modules.kernel_isa.src.gpu_registry import INFERENCEX_REF, get_gpu_config
from .des_engine import SingleNodeServingDES
from .fast_engine import SteadyStateServingModel
from .step_oracle import HeteroSimStepOracle


def run_serving_simulation(
    bundle: FrameworkBundle,
    workload: WorkloadSpec,
    oracle,
    mode: str = "cycle",
    gpu_cfg: Optional[Dict[str, Any]] = None,
    fast_cal_overrides: Optional[Dict[str, float]] = None,
) -> ServingMetricsReport:
    m = validate_mode(mode, "serving")
    t0 = time.perf_counter()

    topology = (
        (bundle.execution_graph or {}).get("topology")
        or (bundle.provenance or {}).get("topology")
        or resolve_parallel_topology(parallel=bundle.parallel, profile=bundle.framework_profile, model=bundle.model_spec)
    )
    parallel = topology["parallel"]
    eff_gpus = max(1, int(topology["world_size"]))
    gpu = dict(gpu_cfg) if gpu_cfg is not None else get_gpu_config(bundle.gpu, eff_gpus=eff_gpus)
    gpu["num_gpus"] = eff_gpus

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

    def _eval_point(conc: int):
        eng = _make_engine()
        if is_open_loop and workload.num_requests <= 0:
            n_req = max(64, min(1024, int(round(max(1.0, float(workload.qps)) * 16))))
        elif workload.num_requests > 0:
            n_req = workload.num_requests
        elif workload.workload_dist == "inferencex":
            n_req = max(conc * 4, min(conc * 5, 160))
        else:
            n_req = max(conc * 4, min(conc * 5, 128))

        res = eng.run(
            mode=workload.workload_mode,
            concurrency=conc,
            qps=workload.qps,
            num_requests=n_req,
            isl=workload.isl,
            osl=workload.osl,
            prefix_hit_rate=workload.prefix_hit_rate,
            warmup_reqs=workload.warmup_reqs if workload.warmup_reqs >= 0 else None,
            workload_dist=workload.workload_dist,
        )
        res["output_tok_s"] = round(res["out_tok_s_gpu"] * eff_gpus, 3)
        res["serving_mode"] = m
        return res, eng.hbm_budget

    is_open_loop = str(workload.workload_mode).lower() == "open-loop"
    concurrencies = workload.concurrencies if workload.concurrencies else [16]
    oracle_mode = getattr(oracle, "oracle_mode", "fast")
    plan = getattr(oracle, "resource_plan", None)
    sweep_workers = int(getattr(plan, "sweep_workers", getattr(oracle, "max_concurrent_sims", 1)))

    # Open-loop evaluates a single offered-load point (qps); `concurrencies` is NOT a sweep axis
    # in open-loop mode (Review H-04).
    if is_open_loop:
        qps_hint = max(1, int(round(max(1.0, float(workload.qps)) * 8)))
        pairs = [_eval_point(qps_hint)]
    elif oracle_mode == "cycle" and len(concurrencies) > 1 and sweep_workers > 1:
        with ThreadPoolExecutor(max_workers=min(sweep_workers, len(concurrencies))) as pool:
            pairs = list(pool.map(_eval_point, concurrencies))
    else:
        pairs = [_eval_point(conc) for conc in concurrencies]

    results: List[Dict[str, Any]] = [p[0] for p in pairs]
    hbm_budget = pairs[0][1] if pairs else _make_engine().hbm_budget

    elapsed = time.perf_counter() - t0

    # Optional reference comparison against InferenceX when DeepSeek-R1 + 8K/1K matches
    ref_cmp: Dict[str, Any] = {}
    if bundle.gpu in INFERENCEX_REF and "deepseek" in str(bundle.model_spec.get("name", "")).lower():
        ref_by_c = {r["concurrency"]: r for r in INFERENCEX_REF[bundle.gpu]}
        matched = []
        for r in results:
            c = r["concurrency"]
            if c in ref_by_c:
                ref = ref_by_c[c]
                inter_err = round(((r["interactivity"] - ref["interactivity"]) / ref["interactivity"]) * 100.0, 2)
                tot_err = round(((r["tot_tok_s_gpu"] - ref["tok_s_chip"]) / ref["tok_s_chip"]) * 100.0, 2)
                matched.append({
                    "concurrency": c,
                    "ref_interactivity": ref["interactivity"],
                    "sim_interactivity": round(r["interactivity"], 2),
                    "inter_err_pct": inter_err,
                    "ref_tot_tok_s_gpu": ref["tok_s_chip"],
                    "sim_tot_tok_s_gpu": round(r["tot_tok_s_gpu"], 2),
                    "tot_err_pct": tot_err,
                })
        if matched:
            ref_cmp = {
                "reference": f"InferenceX_{bundle.gpu}",
                "points": matched,
                "inter_mape_pct": round(sum(abs(x["inter_err_pct"]) for x in matched) / len(matched), 2),
                "tot_mape_pct": round(sum(abs(x["tot_err_pct"]) for x in matched) / len(matched), 2),
            }

    return ServingMetricsReport(
        mode=m,
        framework=bundle.framework,
        model=bundle.model_spec.get("name", "unknown"),
        gpu=bundle.gpu,
        parallel=parallel,
        oracle_mode=oracle_mode,
        results=results,
        hbm_budget=hbm_budget,
        oracle_calls=step_oracle.oracle_calls,
        oracle_hits=step_oracle.oracle_hits,
        elapsed_s=round(elapsed, 4),
        reference_comparison=ref_cmp,
    )
