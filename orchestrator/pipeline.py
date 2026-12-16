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

import json
import os
import re
import sys
import time
import warnings
from typing import Any, Dict

from contracts import E2EPipelineReport, FrameworkBundle, PipelineConfig, build_system_topology
from modules.framework_graph import analyze_framework_bundle, build_framework_bundle
from modules.kernel_isa import (
    apply_manifest_to_gpu,
    create_operator_oracle,
    default_manifest_path,
    get_gpu_config,
    plan_simulation_resources,
)
from modules.serving import analyze_serving_report, run_serving_simulation
from modules.serving.analyzer import format_markdown_report as format_serving_md


def _emit_stage_progress(stage: str) -> None:
    if os.environ.get("HETEROSIM_PROGRESS") != "1":
        return
    try:
        sys.stderr.write(f"__HSIM_PROGRESS__ {json.dumps({'stage': stage})}\n")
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
        # Note: in MoE topologies like dp8ep8, ep8 spans the 8 dp ranks (8 GPUs total, not 64),
        # whereas tp * dp * pp represent orthogonal world-size axes.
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

    def run(self) -> E2EPipelineReport:
        cfg = self.config
        modes = cfg.modes
        t_total = time.perf_counter()
        timings: Dict[str, float] = {}
        artifacts: Dict[str, str] = {}

        if cfg.out_dir:
            os.makedirs(cfg.out_dir, exist_ok=True)

        # ------------------------------------------------------------------
        # Stage 1: Layer 3 (framework_graph)
        # ------------------------------------------------------------------
        _emit_stage_progress(f"L3 Framework Graph ({modes.framework_graph})")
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
        )
        timings["framework_graph"] = round(time.perf_counter() - t0, 6)
        fw_analysis = analyze_framework_bundle(bundle)
        if cfg.out_dir:
            p_fg = os.path.join(cfg.out_dir, "01_framework_bundle.json")
            bundle.to_json(p_fg)
            artifacts["framework_bundle"] = p_fg

        # ------------------------------------------------------------------
        # Stage 2: Layer 2 (kernel_isa) + Layer 1 (microarch) Oracle Wiring
        # ------------------------------------------------------------------
        _emit_stage_progress(
            f"L2 Kernel ISA ({modes.kernel_isa})"
            + (f" + L1 Microarch ({modes.microarch})" if modes.kernel_isa == "cycle" else "")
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

        oracle = create_operator_oracle(
            mode=modes.kernel_isa,
            microarch_mode=modes.microarch,
            backend=cfg.backend,
            threads=cfg.threads,
            workers=cfg.workers,
            cache_json=cfg.cache_json,
            cal_file=cfg.cal_file,
            no_cal=cfg.no_cal,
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

        # ------------------------------------------------------------------
        # Stage 3: Layer 4 (serving)
        # ------------------------------------------------------------------
        _emit_stage_progress(
            f"L4 Serving ({modes.serving})"
            + (
                f" · L2/L1 .co microarch ({modes.microarch}, {res_plan.worker_concurrency}w×{res_plan.threads_per_sim}t)"
                if modes.kernel_isa == "cycle"
                else ""
            )
        )
        t2 = time.perf_counter()
        serving_report = run_serving_simulation(
            bundle=bundle,
            workload=cfg.workload,
            oracle=oracle,
            mode=modes.serving,
            gpu_cfg=gpu_cfg,
        )
        if hasattr(oracle, "save_cache"):
            oracle.save_cache()
        timings["serving"] = round(time.perf_counter() - t2, 6)
        sv_analysis = analyze_serving_report(serving_report)

        if cfg.out_dir:
            p_sv = os.path.join(cfg.out_dir, "02_serving_report.json")
            serving_report.to_json(p_sv)
            artifacts["serving_report"] = p_sv

        total_elapsed = round(time.perf_counter() - t_total, 6)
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
        # Die-aware topology summary shared by L1-memio / L2-io (P0-P3 integration).
        try:
            gpn_eff = max(1, min(8, int(eff_gpus)))
            topo_eff = build_system_topology(
                arch=eff_gpu, gpus=max(1, int(eff_gpus)), nodes=int((int(eff_gpus) + gpn_eff - 1) // gpn_eff),
                gpus_per_node=gpn_eff,
            )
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
        except Exception as exc:
            kernel_summary["io_topology_error"] = f"{type(exc).__name__}: {exc}"

        p_e2e = os.path.join(cfg.out_dir, "e2e_report.json") if cfg.out_dir else ""
        p_md = os.path.join(cfg.out_dir, "e2e_report.md") if cfg.out_dir else ""
        if cfg.out_dir:
            # Register final report paths BEFORE persisting e2e_report.json so on-disk JSON is complete.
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

        if cfg.out_dir:
            md = self.format_e2e_markdown(e2e, sv_analysis)
            with open(p_md, "w", encoding="utf-8") as f:
                f.write(md)
            e2e.to_json(p_e2e)

        return e2e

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
            (f"- **Die-aware Fabric Topology**: `{ks['io_topology']['summary']}`" if isinstance(ks.get("io_topology"), dict) else ""),
            f"- **HBM / KV Budget**: Usable `{hbm.get('hbm_usable_gb', 0)} GB`, Weights `{hbm.get('weights_per_gpu_gb', 0)} GB`, Total Cluster KV `{kv_tokens:,} tok`",
        ]
        rp = ks.get("resource_plan") if isinstance(ks, dict) else None
        if isinstance(rp, dict) and rp.get("summary"):
            lines.append(f"- **Host Resources**: `{rp['summary']}`")
        if ks.get("manifest_error"):
            lines.append(f"- **Manifest Warning**: `{ks['manifest_error']}`")
        lines.extend(["", format_serving_md(sv_analysis)])
        return "\n".join(lines)
