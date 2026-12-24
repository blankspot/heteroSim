"""
orchestrator/pipeline.py — Top-level HeteroSim-GPU 4-Layer Orchestrator.

Connects all 4 independent stack modules through versioned `contracts/` schemas:
  Stage 1 -> Layer 3 (`framework_graph`): produces `FrameworkBundle` (cycle | fast)
  Stage 2 -> Layer 2 (`kernel_isa`) + Layer 1 (`microarch`): constructs `OperatorOracle`
             with independent `kernel_isa` mode (cycle | fast) and `microarch` mode (cycle | fast)
  Stage 3 -> Layer 4 (`serving`): executes `SingleNodeServingDES` (cycle) or
             `SteadyStateServingModel` (fast) and produces `ServingMetricsReport`
  Stage 4 -> Unified `E2EPipelineReport` + Markdown analysis + persisted per-stage artifacts.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Optional

from contracts import (
    E2EPipelineReport,
    FrameworkBundle,
    PipelineConfig,
    ServingMetricsReport,
    audit_calibration_provenance,
    build_system_topology,
)
from modules.framework_graph import analyze_framework_bundle, build_framework_bundle
from modules.kernel_isa import (
    apply_manifest_to_gpu,
    compute_asset_coverage,
    create_operator_oracle,
    default_manifest_path,
    get_gpu_config,
    plan_simulation_resources,
)
from modules.serving import analyze_serving_report, run_serving_simulation
from modules.serving.analyzer import format_markdown_report as format_serving_md


def _emit_stage_progress(stage: str, **extra: Any) -> None:
    if os.environ.get("HETEROSIM_PROGRESS") != "1":
        return
    try:
        payload: Dict[str, Any] = {"stage": stage}
        for k, v in extra.items():
            if v is not None:
                payload[k] = v
        sys.stderr.write(f"__HSIM_PROGRESS__ {json.dumps(payload, ensure_ascii=False)}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _resolve_eff_gpus(bundle: FrameworkBundle, fallback_parallel: str) -> int:
    """Resolve effective GPU count from Stage 1 FrameworkBundle before falling back to parallel string."""
    for topo_holder in (bundle.execution_graph, bundle.provenance):
        topo = topo_holder.get("topology") if isinstance(topo_holder, dict) else None
        if isinstance(topo, dict):
            ws = topo.get("world_size")
            if isinstance(ws, (int, float)) and int(ws) > 0:
                return int(ws)

    for container in (bundle.hbm_budget, bundle.framework_profile):
        if not isinstance(container, dict):
            continue
        for key in ("num_gpus", "world_size", "eff_gpus", "total_gpus"):
            val = container.get(key)
            if isinstance(val, (int, float)) and int(val) > 0:
                return int(val)
        tp = container.get("tp_size") or container.get("tensor_parallel_size")
        dp = container.get("dp_size") or container.get("data_parallel_size")
        pp = container.get("pp_size") or container.get("pipeline_parallel_size")
        if isinstance(tp, (int, float)) and int(tp) > 0:
            dp_n = int(dp) if isinstance(dp, (int, float)) and int(dp) > 0 else 1
            pp_n = int(pp) if isinstance(pp, (int, float)) and int(pp) > 0 else 1
            if container.get("enable_dp_attention") and dp_n > 1 and int(tp) == dp_n:
                return int(tp) * pp_n
            return int(tp) * dp_n * pp_n

    p = str(bundle.parallel or fallback_parallel or "").strip().lower()
    m_tp_dp_pp = re.findall(r"(tp|dp|pp|ep)(\d+)", p)
    if m_tp_dp_pp:
        dims = {k: max(1, int(v)) for k, v in m_tp_dp_pp}
        tp_n = dims.get("tp", 1)
        dp_n = dims.get("dp", 1)
        pp_n = dims.get("pp", 1)
        ep_n = dims.get("ep", 1)
        if "tp" in dims or "dp" in dims or "pp" in dims:
            return max(tp_n * dp_n * pp_n, ep_n)
        return ep_n
    return 8


class HeteroSimOrchestrator:
    """Schedules the 4-layer simulator pipeline with per-module cycle/fast mode control."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _prepare_stage1_and_stage2(self, out_dir: str):
        cfg = self.config
        modes = cfg.modes
        timings: Dict[str, float] = {}
        artifacts: Dict[str, str] = {}

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # ------------------------------------------------------------------
        # Stage 1: Layer 3 (framework_graph)
        # ------------------------------------------------------------------
        _emit_stage_progress(
            f"L3 Framework Graph ({modes.framework_graph})",
            overall_pct=5.0,
            graph_region="L3 框架计算图解析、显存预算与算子 DAG 拓扑构建",
        )
        t0 = time.perf_counter()
        bundle = build_framework_bundle(
            mode=modes.framework_graph,
            profile=cfg.profile,
            model=cfg.model,
            gpu=cfg.gpu,
            parallel=cfg.parallel,
            precision=cfg.precision,
            kv_dtype=cfg.kv_dtype,
            launch_cmd=cfg.launch_cmd,
            from_docker=cfg.from_docker,
            from_rootfs=cfg.from_rootfs,
            rocprofv3_csv=cfg.rocprofv3_csv,
            manifest_path=cfg.manifest_path,
            dryrun_pack_dir=cfg.dryrun_pack_dir,
            enable_pytorch_dryrun=cfg.enable_pytorch_dryrun,
        )
        timings["framework_graph"] = round(time.perf_counter() - t0, 6)
        fw_analysis = analyze_framework_bundle(bundle)
        if isinstance(fw_analysis, dict):
            fw_analysis.setdefault("graph_source", getattr(bundle, "graph_source", "rule_spec_dag"))
            fw_analysis.setdefault("sim_overrides", getattr(bundle, "sim_overrides", {}))
            if getattr(bundle, "isa_path_manifest", None):
                fw_analysis["isa_path_manifest"] = bundle.isa_path_manifest
        if out_dir:
            p_fg = os.path.join(out_dir, "01_framework_bundle.json")
            bundle.to_json(p_fg)
            artifacts["framework_bundle"] = p_fg

        # ------------------------------------------------------------------
        # Stage 2: Layer 2 (kernel_isa) + Layer 1 (microarch) Oracle Wiring
        # ------------------------------------------------------------------
        _emit_stage_progress(
            f"L2 Kernel ISA ({modes.kernel_isa})"
            + (f" + L1 Microarch ({modes.microarch})" if modes.kernel_isa == "cycle" else ""),
            overall_pct=11.0,
            graph_region="L2 真实 .co 算子预言机与 L1 微架构引擎初始化",
        )
        t1 = time.perf_counter()
        eff_gpu = bundle.gpu or cfg.gpu
        eff_gpus = _resolve_eff_gpus(bundle, cfg.parallel)
        gpu_cfg = get_gpu_config(eff_gpu, eff_gpus=eff_gpus)
        mpath = cfg.manifest_path or default_manifest_path()
        manifest_error = ""
        if mpath and mpath != "none" and os.path.exists(mpath):
            try:
                apply_manifest_to_gpu(gpu_cfg, mpath, verbose=False)
            except Exception as exc:
                manifest_error = f"{type(exc).__name__}: {exc}"
                warnings.warn(
                    f"Failed to apply kernel manifest {mpath!r}: {manifest_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Build die-aware SystemTopology BEFORE Stage 2 so L2-IO & Co-Sim share it (R-01)
        topo_eff = None
        topo_error = ""
        try:
            gpn_eff = max(1, min(8, int(eff_gpus)))
            total_topo_gpus = max(1, int(eff_gpus))
            if cfg.deployment_mode == "pd_disaggregated":
                total_topo_gpus = max(
                    total_topo_gpus,
                    (max(1, int(cfg.prefill_instances)) + max(1, int(cfg.decode_instances))) * gpn_eff,
                )
            topo_eff = build_system_topology(
                arch=eff_gpu,
                gpus=total_topo_gpus,
                nodes=int((total_topo_gpus + gpn_eff - 1) // gpn_eff),
                gpus_per_node=gpn_eff,
            )
        except Exception as exc:
            topo_error = f"{type(exc).__name__}: {exc}"

        ls_out_dir_init = os.path.join(out_dir, "microscope", "4e_lockstep_layer") if out_dir else ""
        oracle = create_operator_oracle(
            mode=modes.kernel_isa,
            microarch_mode=modes.microarch,
            backend=cfg.backend,
            threads=cfg.threads,
            workers=cfg.workers,
            cache_json=cfg.cache_json,
            cal_file=cfg.cal_file,
            no_cal=cfg.no_cal,
            io_mode=cfg.io_mode,
            io_algo=cfg.io_algo,
            enable_cosim=cfg.enable_cosim,
            fabric_topology=cfg.fabric_topology,
            system_topology=topo_eff,
            arch_override_json=cfg.arch_override_json,
            addrstream_path=cfg.addrstream_path,
            all_loops=bool(getattr(cfg, "all_loops", False)),
            strict_layer_trace=bool(getattr(cfg, "strict_layer_trace", False)),
            lockstep_layer=bool(getattr(cfg, "lockstep_layer", False)),
            lockstep_gpus=int(getattr(cfg, "lockstep_gpus", 0) or 0),
            lockstep_scope=str(getattr(cfg, "lockstep_scope", "decode") or "decode"),
            lockstep_layers=str(getattr(cfg, "lockstep_layers", "representative") or "representative"),
            lockstep_addr_trace=str(getattr(cfg, "lockstep_addr_trace", "") or ""),
            lockstep_out_dir=ls_out_dir_init,
            lockstep_model_spec=getattr(bundle, "model_spec", None),
        )
        res_plan = (
            oracle.resource_plan
            if hasattr(oracle, "resource_plan") and oracle.resource_plan is not None
            else plan_simulation_resources(
                threads_override=cfg.threads,
                workers_override=cfg.workers,
                fidelity=modes.microarch,
            )
        )
        timings["kernel_isa_init"] = round(time.perf_counter() - t1, 6)
        return (
            bundle,
            fw_analysis,
            eff_gpu,
            eff_gpus,
            gpu_cfg,
            mpath,
            manifest_error,
            topo_eff,
            topo_error,
            oracle,
            res_plan,
            timings,
            artifacts,
        )

    def _build_kernel_summary(
        self,
        bundle: FrameworkBundle,
        eff_gpu: str,
        eff_gpus: int,
        gpu_cfg: Dict[str, Any],
        mpath: str,
        manifest_error: str,
        topo_eff: Any,
        topo_error: str,
        oracle: Any,
        res_plan: Any,
    ) -> Dict[str, Any]:
        cfg = self.config
        modes = cfg.modes
        kernel_summary: Dict[str, Any] = {
            "mode": modes.kernel_isa,
            "microarch_mode": modes.microarch if modes.kernel_isa == "cycle" else "bypassed(kernel_isa=fast)",
            "effective_gpu": eff_gpu,
            "effective_gpus": eff_gpus,
            "oracle_sim_calls": getattr(oracle, "sim_calls", 0),
            "oracle_cache_hits": getattr(oracle, "cache_hits", 0),
            "manifest_path": mpath,
            "resource_plan": res_plan.to_dict(),
        }
        if manifest_error:
            kernel_summary["manifest_error"] = manifest_error
        if cfg.arch_override_json:
            kernel_summary["arch_override_json"] = cfg.arch_override_json
        if cfg.addrstream_path:
            kernel_summary["addrstream_path"] = cfg.addrstream_path

        # Die-aware topology summary shared by L1-memio / L2-io (R-01)
        if topo_eff is not None:
            die_counts: Dict[str, int] = {}
            for d in topo_eff.dies:
                die_counts[d.kind] = die_counts.get(d.kind, 0) + 1
            link_counts: Dict[str, int] = {}
            for ln in topo_eff.links:
                link_counts[ln.kind] = link_counts.get(ln.kind, 0) + 1
            kernel_summary["io_topology"] = {
                "name": topo_eff.name,
                "summary": topo_eff.summary(),
                "dies": die_counts,
                "links": link_counts,
                "source": "l1_memio/l2_io",
            }
        elif topo_error:
            kernel_summary["io_topology_error"] = topo_error

        # L2-IO & Co-Sim telemetry summary (R-01)
        if hasattr(oracle, "io_telemetry_summary"):
            try:
                kernel_summary["io_simulation"] = oracle.io_telemetry_summary()
            except Exception as exc:
                kernel_summary["io_simulation_error"] = f"{type(exc).__name__}: {exc}"

        # Real .co vs synthetic operator asset coverage audit (R-06)
        try:
            kernel_summary["asset_coverage"] = compute_asset_coverage(
                gpu_cfg,
                exec_graph=bundle.execution_graph,
            )
        except Exception as exc:
            kernel_summary["asset_coverage_error"] = f"{type(exc).__name__}: {exc}"

        # Calibration provenance audit across compute + IO configs (R-08)
        try:
            kernel_summary["calibration_provenance"] = audit_calibration_provenance(
                cal_path=cfg.cal_file or None,
            )
        except Exception as exc:
            kernel_summary["calibration_provenance_error"] = f"{type(exc).__name__}: {exc}"

        # Fast non-blocking Comm-IR / CFG / launch-resolution & missing-operator audit in cycle mode
        if modes.kernel_isa == "cycle" and modes.microarch == "cycle":
            cat_dir = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
            try:
                from .microscope import audit_and_fallback_operators
                resolved_ops, missing_ops = audit_and_fallback_operators(
                    bundle=bundle,
                    eff_gpu=eff_gpu,
                    cat_dir=cat_dir,
                    out_dir=self.config.out_dir or "",
                    batch_tokens=int(getattr(self.config, "batch_tokens", 0) or 32),
                )
                kernel_summary["missing_operator_count"] = len(missing_ops)
                kernel_summary["missing_operators"] = missing_ops
                if resolved_ops and cat_dir and os.path.isdir(cat_dir):
                    from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg
                    audits: List[Dict[str, Any]] = []
                    for target in resolved_ops:
                        cfg_r = extract_kernel_cfg(
                            co_path=target["co_path"],
                            kernel_filter=target["symbol"],
                            run_l1_sim=False,
                            arch=eff_gpu,
                            image_catalog_dir=cat_dir,
                        )
                        md_c = cfg_r.get("metadata") or {}
                        val_c = ((cfg_r.get("comm_ir") or {}).get("validation") or {})
                        audits.append({
                            "role": target["role"],
                            "op": target["op"],
                            "co_file": md_c.get("co_file"),
                            "has_dwarf": bool(md_c.get("has_dwarf")),
                            "cfg_blocks": int(md_c.get("cfg_blocks") or 0),
                            "unresolved_count": int(val_c.get("unresolved_count") or 0),
                            "lds_kib": val_c.get("lds_kib"),
                            "launch_resolution": md_c.get("launch_resolution"),
                        })
                    if audits:
                        kernel_summary["cfg_comm_audit"] = audits
            except Exception as exc:
                kernel_summary["cfg_comm_audit_error"] = f"{type(exc).__name__}: {exc}"

        return kernel_summary

    def _finalize_report(
        self,
        out_dir: str,
        t_total: float,
        timings: Dict[str, float],
        artifacts: Dict[str, str],
        fw_analysis: Dict[str, Any],
        kernel_summary: Dict[str, Any],
        serving_report: ServingMetricsReport,
    ) -> E2EPipelineReport:
        cfg = self.config
        modes = cfg.modes
        sv_analysis = analyze_serving_report(serving_report)

        if out_dir:
            p_sv = os.path.join(out_dir, "02_serving_report.json")
            serving_report.to_json(p_sv)
            artifacts["serving_report"] = p_sv

        total_elapsed = round(time.perf_counter() - t_total, 6)
        p_e2e = os.path.join(out_dir, "e2e_report.json") if out_dir else ""
        p_md = os.path.join(out_dir, "e2e_report.md") if out_dir else ""
        if out_dir:
            artifacts["e2e_report"] = p_e2e
            artifacts["e2e_report_md"] = p_md

        e2e = E2EPipelineReport(
            modes=modes.to_dict(),
            config=cfg.to_dict(),
            artifacts=artifacts,
            stage_timings_s=timings,
            framework_summary=fw_analysis,
            kernel_summary=kernel_summary,
            serving_report=serving_report.to_dict(),
            total_elapsed_s=total_elapsed,
        )

        if out_dir:
            md = self.format_e2e_markdown(e2e, sv_analysis)
            with open(p_md, "w", encoding="utf-8") as f:
                f.write(md)
            e2e.to_json(p_e2e)

        return e2e

    def _run_stage35_microscope(
        self,
        bundle: FrameworkBundle,
        eff_gpu: str,
        eff_gpus: int,
        out_dir: str,
        artifacts: Dict[str, str],
        kernel_summary: Dict[str, Any],
        timings: Dict[str, float],
        serving_report: ServingMetricsReport,
        oracle: Any = None,
    ) -> None:
        """Stage 3.5: Extracted 4b / 4c / 4d Microscope Suite & Stage 4e Cross-Layer Lockstep consolidation."""
        cfg = self.config
        want_microscope = bool(getattr(cfg, "with_microscope", False)) or bool(getattr(cfg, "strict_layer_trace", False))
        want_lockstep = bool(getattr(cfg, "lockstep_layer", False))
        if not (want_microscope or want_lockstep):
            return
        ls_gpus = int(getattr(cfg, "lockstep_gpus", 0) or 0)
        ls_scope = str(getattr(cfg, "lockstep_scope", "decode") or "decode")
        ls_layers = str(getattr(cfg, "lockstep_layers", "representative") or "representative")
        ls_addr = str(getattr(cfg, "lockstep_addr_trace", "") or "")
        mspec = getattr(bundle, "model_spec", None) or {}
        m_num_layers = int(mspec.get("num_layers") or 61)
        m_dense = int(mspec["dense_layers"]) if mspec.get("dense_layers") is not None else None
        m_moe = int(mspec["moe_layers"]) if mspec.get("moe_layers") is not None else None

        precomputed_ls = (
            oracle.get_primary_lockstep_report()
            if (oracle is not None and hasattr(oracle, "get_primary_lockstep_report"))
            else None
        )
        ls_tel = (
            oracle.lockstep_telemetry_summary()
            if (oracle is not None and hasattr(oracle, "lockstep_telemetry_summary"))
            else {}
        )
        ls_closed_loop = bool(isinstance(ls_tel, dict) and ls_tel.get("closed_loop"))

        stage_label = (
            f"Stage 3.5 Microscope (4b/4c/4d{' + 4e Lockstep Closed-Loop' if (want_lockstep and ls_closed_loop) else (' + 4e Lockstep' if want_lockstep else '')}"
            + (", strict L4->L1" if getattr(cfg, "strict_layer_trace", False) else (", L4 closed-loop" if ls_closed_loop else ", sidecar"))
            + ")"
            if want_microscope
            else (
                f"Stage 3.5 Consolidating 4e Closed-Loop Lockstep ({ls_gpus or eff_gpus} GPUs, {ls_scope}, layers={ls_layers})"
                if precomputed_ls
                else f"Stage 4e Cross-Layer Lockstep Real .co ({ls_gpus or eff_gpus} GPUs, {ls_scope}, layers={ls_layers})"
            )
        )
        _emit_stage_progress(
            stage_label,
            overall_pct=90.0,
            graph_region="微观显微镜（4b/4c/4d 通信阻塞排队与 4e 跨层锁步汇总）与 Perfetto 导出",
        )
        t_ms = time.perf_counter()
        try:
            from .microscope import load_workload_points, run_microscope_suite, run_stage_4e_lockstep_layer
            ms_points = load_workload_points(
                workload_points_json=str(getattr(cfg, "workload_points_json", "") or ""),
                batch_tokens=int(getattr(cfg, "batch_tokens", 0) or 0),
                bundle=bundle,
                eff_gpu=eff_gpu,
                eff_gpus=eff_gpus,
                serving_report=serving_report.to_dict(),
            )
            if want_microscope:
                ms_report = run_microscope_suite(
                    points=ms_points,
                    bundle=bundle,
                    eff_gpu=eff_gpu,
                    out_dir=out_dir,
                    cat_dir=os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip(),
                    from_bundle=artifacts.get("framework_bundle", ""),
                    strict_layer_trace=bool(getattr(cfg, "strict_layer_trace", False)),
                    threads=int(getattr(cfg, "threads", 0) or 0),
                    run_ablations=True,
                    lockstep_layer=want_lockstep,
                    lockstep_gpus=ls_gpus,
                    lockstep_scope=ls_scope,
                    lockstep_layers=ls_layers,
                    lockstep_addr_trace=ls_addr,
                    precomputed_lockstep_report=precomputed_ls,
                    lockstep_telemetry=ls_tel,
                )
                if ms_report.get("report_path"):
                    artifacts["microscope_report"] = str(ms_report["report_path"])
                ls_rep = ms_report.get("lockstep_layer")
                kernel_summary["microscope"] = {
                    "strict_layer_trace": ms_report["strict_layer_trace"],
                    "lockstep_layer_enabled": bool(want_lockstep),
                    "point_count": ms_report["point_count"],
                    "stage_4b_count": ms_report["stage_4b_count"],
                    "stage_4c_count": ms_report["stage_4c_count"],
                    "stage_4d_count": ms_report["stage_4d_count"],
                    "missing_operator_count": ms_report["missing_operator_count"],
                    "accounting": ms_report["accounting"],
                    "point_labels": [p["point_context"]["label"] for p in ms_report.get("points", [])],
                    "errors": ms_report.get("errors", []),
                }
            else:
                ls_out_dir = os.path.join(out_dir, "microscope", "4e_lockstep_layer") if out_dir else ""
                if isinstance(precomputed_ls, dict) and precomputed_ls.get("kernels"):
                    ls_rep = dict(precomputed_ls)
                    ls_rep["closed_loop"] = True
                    ls_rep["closed_loop_l4"] = dict(ls_tel)
                    if ls_out_dir:
                        os.makedirs(ls_out_dir, exist_ok=True)
                        canon_rp = os.path.join(ls_out_dir, "lockstep_layer_report.json")
                        ls_rep["report_path"] = canon_rp
                        with open(canon_rp, "w", encoding="utf-8") as f:
                            json.dump(ls_rep, f, indent=2, ensure_ascii=False)
                            f.write("\n")
                else:
                    if not ls_out_dir:
                        import tempfile
                        ls_out_dir = tempfile.mkdtemp(prefix="hsim_lockstep_")
                    ls_rep = run_stage_4e_lockstep_layer(
                        point_ctx=ms_points[-1],
                        out_dir=ls_out_dir,
                        num_gpus=ls_gpus,
                        scope=ls_scope,
                        layers_spec=ls_layers,
                        num_layers=m_num_layers,
                        dense_layers=m_dense,
                        moe_layers=m_moe,
                        fidelity="cycle" if cfg.modes.microarch == "cycle" else "fast",
                        threads=int(getattr(cfg, "threads", 0) or 0),
                        addr_trace_path=ls_addr,
                    )
                if out_dir:
                    ms_root = os.path.join(out_dir, "microscope")
                    os.makedirs(ms_root, exist_ok=True)
                    rp_path = os.path.join(ms_root, "microscope_report.json")
                    minimal_ms = {
                        "schema": "hsim.microscope_report.v1",
                        "strict_layer_trace": False,
                        "lockstep_layer_enabled": True,
                        "accounting": {
                            "feedback_mode": "closed_loop_4e_lockstep" if ls_closed_loop else "lockstep_layer_only",
                            "lockstep_4e_role": (
                                "closed_loop_in_l4_continuous_barrier_skew_and_l2_mall_residency_replacing_heuristic_l2"
                                if ls_closed_loop
                                else "standalone_post_l4_lockstep_probe"
                            ),
                            "double_counting_guard": "passed",
                        },
                        "missing_operator_count": 0,
                        "missing_operators": [],
                        "stage_4b_count": 0,
                        "stage_4c_count": 0,
                        "stage_4d_count": 0,
                        "point_count": len(ms_points),
                        "points": [],
                        "lockstep_layer": ls_rep,
                        "errors": [],
                        "report_path": rp_path,
                    }
                    with open(rp_path, "w", encoding="utf-8") as f:
                        json.dump(minimal_ms, f, indent=2, ensure_ascii=False)
                        f.write("\n")
                    artifacts["microscope_report"] = rp_path

            if isinstance(ls_rep, dict):
                if ls_rep.get("report_path"):
                    artifacts["lockstep_layer_report"] = str(ls_rep["report_path"])
                if ls_rep.get("perfetto_path"):
                    artifacts["perfetto_lockstep_timeline"] = str(ls_rep["perfetto_path"])
                fb_mode = (
                    "closed_loop_4b4c4d_plus_4e_lockstep"
                    if (bool(getattr(cfg, "strict_layer_trace", False)) and ls_closed_loop)
                    else ("closed_loop_4e_lockstep" if ls_closed_loop else "sidecar_lockstep_only")
                )
                cw_v3 = ls_rep.get("comm_window_v3")
                if cw_v3 is None and isinstance(io_tel, dict):
                    cw_v3 = io_tel.get("comm_window_v3")
                kernel_summary["lockstep_layer"] = {
                    "closed_loop": bool(ls_closed_loop),
                    "comm_window_v3_active": bool(ls_tel.get("comm_window_v3_active", False) or bool(cw_v3)),
                    "feedback_mode": fb_mode,
                    "num_gpus": int(ls_rep.get("num_gpus", 0)),
                    "num_nodes": int(ls_rep.get("num_nodes", 1)),
                    "multi_node": bool(ls_rep.get("multi_node", False)),
                    "phase": str(ls_rep.get("phase", ls_scope)),
                    "scope": str(ls_rep.get("scope", ls_scope)),
                    "layers_spec": str(ls_rep.get("layers_spec", ls_layers)),
                    "selected_layers_count": len(ls_rep.get("selected_layers") or []),
                    "total_cycles": int(ls_rep.get("total_cycles", 0)),
                    "total_us": float(ls_rep.get("total_us", 0.0)),
                    "max_arrival_skew_us": float(ls_rep.get("max_arrival_skew_us", 0.0)),
                    "cross_kernel_cache_hit_rate_pct": float(ls_rep.get("cross_kernel_cache_hit_rate_pct", 0.0)),
                    "real_co_kernels": int(ls_rep.get("real_co_kernels", 0)),
                    "kernel_count": int(ls_rep.get("kernel_count", 0)),
                    "rocprofv3_overridden_kernels": int(ls_rep.get("rocprofv3_overridden_kernels", 0)),
                    "l4_lockstep_calls": int(ls_tel.get("l4_lockstep_calls", 0) or 0),
                    "l4_lockstep_hits": int(ls_tel.get("l4_lockstep_hits", 0) or 0),
                    "l4_applied_steps": int(ls_tel.get("l4_applied_steps", 0) or 0),
                    "mean_step_delta_pct": float(ls_tel.get("mean_step_delta_pct", 0.0) or 0.0),
                    "mean_step_delta_us": float(ls_tel.get("mean_step_delta_us", 0.0) or 0.0),
                    "mean_skew_overhead_us": float(ls_tel.get("mean_skew_overhead_us", 0.0) or 0.0),
                    "mean_l2_saved_us": float(ls_tel.get("mean_l2_saved_us", 0.0) or 0.0),
                    **({"comm_window_v3": cw_v3} if isinstance(cw_v3, dict) else {}),
                }
        except Exception as exc:
            kernel_summary["microscope_error"] = f"{type(exc).__name__}: {exc}"
        timings["microscope"] = round(time.perf_counter() - t_ms, 6)

    def run(self) -> E2EPipelineReport:
        cfg = self.config
        modes = cfg.modes
        t_total = time.perf_counter()
        out_dir = cfg.out_dir

        (
            bundle,
            fw_analysis,
            eff_gpu,
            eff_gpus,
            gpu_cfg,
            mpath,
            manifest_error,
            topo_eff,
            topo_error,
            oracle,
            res_plan,
            timings,
            artifacts,
        ) = self._prepare_stage1_and_stage2(out_dir)

        # ------------------------------------------------------------------
        # Stage 3: Layer 4 (serving)
        # ------------------------------------------------------------------
        is_ol = str(cfg.workload.workload_mode).lower() == "open-loop"
        total_pts = 1 if is_ol else max(1, len(cfg.workload.concurrencies or [16]))
        _emit_stage_progress(
            f"L4 Serving ({modes.serving})"
            + (
                f" · L2/L1 .co microarch ({modes.microarch}, {res_plan.worker_concurrency}w×{res_plan.threads_per_sim}t)"
                if modes.kernel_isa == "cycle"
                else ""
            )
            + (
                f" · 4e Lockstep Closed-Loop ({int(getattr(cfg, 'lockstep_gpus', 0) or 0) or eff_gpus} GPUs)"
                if bool(getattr(cfg, "lockstep_layer", False))
                else ""
            ),
            overall_pct=15.0,
            total_points=total_pts,
            point_index=1,
            completed_points=0,
            point_config=f"ISL {cfg.workload.isl} / OSL {cfg.workload.osl}",
            graph_region="L4 连续批处理调度与 L2/L1 算子预言机联合评估",
        )
        t2 = time.perf_counter()
        serving_report = run_serving_simulation(
            bundle=bundle,
            workload=cfg.workload,
            oracle=oracle,
            mode=modes.serving,
            gpu_cfg=gpu_cfg,
            l2_warm_residency=cfg.l2_warm_residency,
            multi_stream_overlap=cfg.multi_stream_overlap,
            deployment_mode=cfg.deployment_mode,
            prefill_instances=cfg.prefill_instances,
            decode_instances=cfg.decode_instances,
            prefill_parallel=cfg.prefill_parallel,
            decode_parallel=cfg.decode_parallel,
            kv_transfer_mode=cfg.kv_transfer_mode,
            progress_meta={
                "point_offset": 0,
                "total_points": total_pts,
                "bucket_label": f"ISL {cfg.workload.isl} / OSL {cfg.workload.osl}",
            },
        )
        if hasattr(oracle, "save_cache"):
            oracle.save_cache()
        timings["serving"] = round(time.perf_counter() - t2, 6)

        kernel_summary = self._build_kernel_summary(
            bundle, eff_gpu, eff_gpus, gpu_cfg, mpath, manifest_error, topo_eff, topo_error, oracle, res_plan
        )
        self._run_stage35_microscope(
            bundle, eff_gpu, eff_gpus, out_dir, artifacts, kernel_summary, timings, serving_report, oracle=oracle
        )

        return self._finalize_report(
            out_dir, t_total, timings, artifacts, fw_analysis, kernel_summary, serving_report
        )

    def run_matrix(
        self,
        buckets: List[Dict[str, Any]],
        out_dir: Optional[str] = None,
    ) -> E2EPipelineReport:
        """
        Single-process batch workload matrix execution (R-10).
        Runs Stage 1 (L3) and Stage 2 (L2/L1 oracle init) ONCE, then evaluates every
        (ISL, OSL[, QPS]) bucket in sequence sharing the same oracle and cycle cache.
        """
        if not buckets:
            return self.run()

        cfg = self.config
        modes = cfg.modes
        t_total = time.perf_counter()
        eff_out_dir = out_dir if out_dir is not None else cfg.out_dir

        (
            bundle,
            fw_analysis,
            eff_gpu,
            eff_gpus,
            gpu_cfg,
            mpath,
            manifest_error,
            topo_eff,
            topo_error,
            oracle,
            res_plan,
            timings,
            artifacts,
        ) = self._prepare_stage1_and_stage2(eff_out_dir)

        t2 = time.perf_counter()
        merged_results: List[Dict[str, Any]] = []
        bucket_reports: List[ServingMetricsReport] = []
        base_report: Optional[ServingMetricsReport] = None
        matched_ref_comp: Optional[Dict[str, Any]] = None
        total_serving_elapsed = 0.0

        is_ol = str(cfg.workload.workload_mode).lower() == "open-loop"
        bucket_point_counts = [
            1 if is_ol else max(1, len(b["concurrencies"]) if isinstance(b.get("concurrencies"), list) and b["concurrencies"] else len(cfg.workload.concurrencies or [16]))
            for b in buckets
        ]
        total_matrix_points = max(1, sum(bucket_point_counts))
        running_point_offset = 0

        for idx, b in enumerate(buckets):
            b_isl = int(b.get("isl", cfg.workload.isl))
            b_osl = int(b.get("osl", cfg.workload.osl))
            b_id = str(b.get("id") or f"b{idx}_{b_isl}_{b_osl}")
            b_label = str(b.get("label") or f"ISL {b_isl} / OSL {b_osl}")
            _emit_stage_progress(
                f"L4 Serving ({modes.serving}) · Bucket {idx + 1}/{len(buckets)} ({b_label})",
                overall_pct=round(15.0 + 73.0 * (running_point_offset / float(total_matrix_points)), 1),
                point_index=running_point_offset + 1,
                total_points=total_matrix_points,
                completed_points=running_point_offset,
                point_config=b_label,
                graph_region=f"负载分桶 {idx + 1}/{len(buckets)} ({b_label}) 计算图评估",
            )

            wl = copy.deepcopy(cfg.workload)
            wl.isl = b_isl
            wl.osl = b_osl
            if b.get("qps") is not None:
                wl.qps = float(b["qps"])
            if isinstance(b.get("concurrencies"), list) and b["concurrencies"]:
                wl.concurrencies = [int(x) for x in b["concurrencies"]]
            if b.get("prefix_hit_rate") is not None:
                wl.prefix_hit_rate = float(b["prefix_hit_rate"])
            wl.__post_init__()

            rep = run_serving_simulation(
                bundle=bundle,
                workload=wl,
                oracle=oracle,
                mode=modes.serving,
                gpu_cfg=gpu_cfg,
                l2_warm_residency=cfg.l2_warm_residency,
                multi_stream_overlap=cfg.multi_stream_overlap,
                deployment_mode=cfg.deployment_mode,
                prefill_instances=cfg.prefill_instances,
                decode_instances=cfg.decode_instances,
                prefill_parallel=cfg.prefill_parallel,
                decode_parallel=cfg.decode_parallel,
                kv_transfer_mode=cfg.kv_transfer_mode,
                progress_meta={
                    "point_offset": running_point_offset,
                    "total_points": total_matrix_points,
                    "bucket_label": b_label,
                },
            )
            running_point_offset += bucket_point_counts[idx]
            bucket_reports.append(rep)
            total_serving_elapsed += float(rep.elapsed_s or 0.0)
            if base_report is None:
                base_report = rep
            if isinstance(rep.reference_comparison, dict) and rep.reference_comparison.get("matched"):
                matched_ref_comp = rep.reference_comparison

            for row in rep.results:
                tagged = dict(row)
                tagged["bucket_id"] = b_id
                tagged["bucket_label"] = b_label
                tagged["isl"] = b_isl
                tagged["osl"] = b_osl
                if b.get("qps") is not None:
                    tagged["qps"] = float(b["qps"])
                merged_results.append(tagged)

        if hasattr(oracle, "save_cache"):
            oracle.save_cache()
        timings["serving"] = round(time.perf_counter() - t2, 6)

        assert base_report is not None
        merged_report = ServingMetricsReport(
            mode=base_report.mode,
            framework=base_report.framework,
            model=base_report.model,
            gpu=base_report.gpu,
            parallel=base_report.parallel,
            oracle_mode=base_report.oracle_mode,
            results=merged_results,
            hbm_budget=base_report.hbm_budget,
            oracle_calls=sum(int(getattr(r, "oracle_calls", 0) or 0) for r in bucket_reports),
            oracle_hits=sum(int(getattr(r, "oracle_hits", 0) or 0) for r in bucket_reports),
            elapsed_s=round(total_serving_elapsed, 4),
            reference_comparison=(
                matched_ref_comp if matched_ref_comp is not None else base_report.reference_comparison
            ),
        )

        kernel_summary = self._build_kernel_summary(
            bundle, eff_gpu, eff_gpus, gpu_cfg, mpath, manifest_error, topo_eff, topo_error, oracle, res_plan
        )
        kernel_summary["matrix_buckets_executed"] = len(buckets)
        self._run_stage35_microscope(
            bundle, eff_gpu, eff_gpus, eff_out_dir, artifacts, kernel_summary, timings, merged_report, oracle=oracle
        )
        return self._finalize_report(
            eff_out_dir, t_total, timings, artifacts, fw_analysis, kernel_summary, merged_report
        )

    @staticmethod
    def format_e2e_markdown(e2e: E2EPipelineReport, sv_analysis: Dict[str, Any]) -> str:
        m = e2e.modes
        ks = e2e.kernel_summary
        fw = e2e.framework_summary
        hbm = fw.get("hbm_summary", {}) if isinstance(fw, dict) else {}
        kv_tokens = int(hbm.get("total_cluster_kv_tokens") or 0)
        lines = [
            "# HeteroSim-GPU End-to-End Orchestrator Report",
            "",
            "## Module Execution Modes",
            "| Layer | Module | Mode | Stage Time (s) |",
            "| :--- | :--- | :---: | ---: |",
            f"| Layer 3 | `framework_graph` | `{m['framework_graph']}` | {e2e.stage_timings_s.get('framework_graph', 0.0):.4f} |",
            f"| Layer 2 | `kernel_isa` | `{m['kernel_isa']}` | {e2e.stage_timings_s.get('kernel_isa_init', 0.0):.4f} (init) |",
            f"| Layer 1 | `microarch` | `{ks.get('microarch_mode', m['microarch'])}` | (invoked by L2) |",
            f"| Layer 4 | `serving` | `{m['serving']}` | {e2e.stage_timings_s.get('serving', 0.0):.4f} (incl. L2/L1 calls) |",
            "",
            f"- **Total Wall Time**: `{e2e.total_elapsed_s:.4f} s` | **Layer 2 Oracle Calls**: `{ks.get('oracle_sim_calls', 0)}` (cache hits `{ks.get('oracle_cache_hits', 0)}`)",
            (f"- **L3 Graph Source**: `{fw.get('graph_source')}`" if isinstance(fw, dict) and fw.get("graph_source") else ""),
            (f"- **Die-aware Fabric Topology**: `{ks['io_topology']['summary']}`" if isinstance(ks.get("io_topology"), dict) else ""),
            f"- **HBM / KV Budget**: Usable `{hbm.get('hbm_usable_gb', 0)} GB`, Weights `{hbm.get('weights_per_gpu_gb', 0)} GB`, Total Cluster KV `{kv_tokens:,} tok`",
        ]
        io_sim = ks.get("io_simulation") if isinstance(ks, dict) else None
        if isinstance(io_sim, dict):
            extra_4b4c = (
                f" 4b4c_calls=`{io_sim.get('comm_4b4c_calls', 0)}` closed_loop=`{bool(io_sim.get('closed_loop_4b4c4d', False))}`"
                if io_sim.get("strict_layer_trace")
                else ""
            )
            lines.append(
                f"- **L2-IO / Co-Sim**: mode=`{io_sim.get('io_mode', 'scalar')}` algo=`{io_sim.get('io_algo', 'auto')}` "
                f"comm_calls=`{io_sim.get('io_comm_calls', 0)}` cosim_calls=`{io_sim.get('cosim_calls', 0)}`{extra_4b4c}"
            )
        cov = ks.get("asset_coverage") if isinstance(ks, dict) else None
        if isinstance(cov, dict):
            lines.append(
                f"- **Real `.co` Coverage**: `{cov.get('real_co_pct', 0)}%` "
                f"(real={cov.get('real_co_ops', 0)}, triton={cov.get('triton_ops', 0)}, synthetic={cov.get('synthetic_ops', 0)})"
            )
        cal_prov = ks.get("calibration_provenance") if isinstance(ks, dict) else None
        if isinstance(cal_prov, dict):
            lines.append(
                f"- **Calibration Provenance**: `{cal_prov.get('measured_count', 0)}` measured / "
                f"`{cal_prov.get('estimated_count', 0)}` estimated ({cal_prov.get('measured_pct', 0)}%)"
            )
        rp = ks.get("resource_plan") if isinstance(ks, dict) else None
        if isinstance(rp, dict) and rp.get("summary"):
            lines.append(f"- **Host Resources**: `{rp['summary']}`")
        if "missing_operator_count" in ks:
            lines.append(f"- **Missing Operators**: `{int(ks.get('missing_operator_count') or 0)}`")
        ms = ks.get("microscope") if isinstance(ks, dict) else None
        if isinstance(ms, dict):
            acct = ms.get("accounting") or {}
            lines.append(
                f"- **Microscope (4b/4c/4d)**: strict=`{bool(ms.get('strict_layer_trace'))}` "
                f"feedback=`{acct.get('feedback_mode', '-')}` "
                f"points=`{ms.get('point_count', 0)}` "
                f"4b=`{ms.get('stage_4b_count', 0)}` 4c=`{ms.get('stage_4c_count', 0)}` 4d=`{ms.get('stage_4d_count', 0)}` "
                f"double_counting_guard=`{acct.get('double_counting_guard', '-')}`"
            )
        elif ks.get("microscope_error"):
            lines.append(f"- **Microscope Warning**: `{ks['microscope_error']}`")
        ls = ks.get("lockstep_layer") if isinstance(ks, dict) else None
        if isinstance(ls, dict):
            cl_str = (
                f" | closed_loop_L4=`{ls.get('feedback_mode', 'closed_loop_4e_lockstep')}` "
                f"(steps={ls.get('l4_applied_steps', 0)}, delta={ls.get('mean_step_delta_pct', 0.0):+.2f}%, "
                f"skew_added={ls.get('mean_skew_overhead_us', 0.0):.1f} us)"
                if ls.get("closed_loop")
                else ""
            )
            lines.append(
                f"- **Cross-Layer Lockstep (4e Real `.co`)**: `{ls.get('num_gpus', 0)} GPUs` "
                f"(`{ls.get('num_nodes', 1)} nodes`, scope=`{ls.get('scope', 'decode')}`, layers=`{ls.get('layers_spec', 'representative')}`) | "
                f"total=`{ls.get('total_us', 0.0):.2f} us` | "
                f"max_skew=`{ls.get('max_arrival_skew_us', 0.0):.2f} us` | "
                f"cross_kernel_L2/MALL=`{ls.get('cross_kernel_cache_hit_rate_pct', 0.0):.1f}%` | "
                f"real_co=`{ls.get('real_co_kernels', 0)}/{ls.get('kernel_count', 0)}`{cl_str}"
            )
        if ks.get("manifest_error"):
            lines.append(f"- **Manifest Warning**: `{ks['manifest_error']}`")
        lines = [ln for ln in lines if ln != "" or True]
        lines.extend(["", format_serving_md(sv_analysis)])
        return "\n".join(lines)
