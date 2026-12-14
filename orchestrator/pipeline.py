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

import os
import time
from typing import Any, Dict

from contracts import E2EPipelineReport, PipelineConfig
from modules.framework_graph import analyze_framework_bundle, build_framework_bundle
from modules.kernel_isa import (
    apply_manifest_to_gpu,
    create_operator_oracle,
    default_manifest_path,
    get_gpu_config,
)
from modules.serving import analyze_serving_report, run_serving_simulation
from modules.serving.analyzer import format_markdown_report as format_serving_md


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
        timings["framework_graph"] = round(time.perf_counter() - t0, 4)
        fw_analysis = analyze_framework_bundle(bundle)
        if cfg.out_dir:
            p_fg = os.path.join(cfg.out_dir, "01_framework_bundle.json")
            bundle.to_json(p_fg)
            artifacts["framework_bundle"] = p_fg

        # ------------------------------------------------------------------
        # Stage 2: Layer 2 (kernel_isa) + Layer 1 (microarch) Oracle Wiring
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        is_tp = str(cfg.parallel).lower().startswith("tp")
        eff_gpus = int(cfg.parallel[2:]) if (is_tp and str(cfg.parallel)[2:].isdigit()) else 8
        gpu_cfg = get_gpu_config(cfg.gpu, eff_gpus=eff_gpus)
        mpath = cfg.manifest_path or default_manifest_path()
        if mpath and mpath != "none" and os.path.exists(mpath):
            try:
                apply_manifest_to_gpu(gpu_cfg, mpath, verbose=False)
            except Exception:
                pass

        oracle = create_operator_oracle(
            mode=modes.kernel_isa,
            microarch_mode=modes.microarch,
            backend=cfg.backend,
            threads=cfg.threads,
            cache_json=cfg.cache_json,
            cal_file=cfg.cal_file,
            no_cal=cfg.no_cal,
        )
        timings["kernel_isa_init"] = round(time.perf_counter() - t1, 4)

        # ------------------------------------------------------------------
        # Stage 3: Layer 4 (serving)
        # ------------------------------------------------------------------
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
        timings["serving"] = round(time.perf_counter() - t2, 4)
        sv_analysis = analyze_serving_report(serving_report)

        if cfg.out_dir:
            p_sv = os.path.join(cfg.out_dir, "02_serving_report.json")
            serving_report.to_json(p_sv)
            artifacts["serving_report"] = p_sv

        total_elapsed = round(time.perf_counter() - t_total, 4)
        kernel_summary = {
            "mode": modes.kernel_isa,
            "microarch_mode": modes.microarch if modes.kernel_isa == "cycle" else "bypassed(kernel_isa=fast)",
            "oracle_sim_calls": getattr(oracle, "sim_calls", 0),
            "oracle_cache_hits": getattr(oracle, "cache_hits", 0),
            "manifest_path": mpath,
        }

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
            p_e2e = os.path.join(cfg.out_dir, "e2e_report.json")
            e2e.to_json(p_e2e)
            artifacts["e2e_report"] = p_e2e

            md = self.format_e2e_markdown(e2e, sv_analysis)
            p_md = os.path.join(cfg.out_dir, "e2e_report.md")
            with open(p_md, "w", encoding="utf-8") as f:
                f.write(md)
            artifacts["e2e_report_md"] = p_md

        return e2e

    @staticmethod
    def format_e2e_markdown(e2e: E2EPipelineReport, sv_analysis: Dict[str, Any]) -> str:
        m = e2e.modes
        ks = e2e.kernel_summary
        fw = e2e.framework_summary
        hbm = fw.get("hbm_summary", {})
        lines = [
            "# HeteroSim-GPU End-to-End Orchestrator Report",
            "",
            "## Module Execution Modes",
            "| Layer | Module | Mode | Stage Time (s) |",
            "| :--- | :--- | :---: | ---: |",
            f"| Layer 3 | `framework_graph` | `{m['framework_graph']}` | {e2e.stage_timings_s.get('framework_graph', 0.0):.4f} |",
            f"| Layer 2 | `kernel_isa` | `{m['kernel_isa']}` | {e2e.stage_timings_s.get('kernel_isa_init', 0.0):.4f} (init) |",
            f"| Layer 1 | `microarch` | `{ks.get('microarch_mode', m['microarch'])}` | (invoked by L2) |",
            f"| Layer 4 | `serving` | `{m['serving']}` | {e2e.stage_timings_s.get('serving', 0.0):.4f} |",
            "",
            f"- **Total Wall Time**: `{e2e.total_elapsed_s:.4f} s` | **Layer 2 Oracle Calls**: `{ks.get('oracle_sim_calls', 0)}` (cache hits `{ks.get('oracle_cache_hits', 0)}`)",
            f"- **HBM / KV Budget**: Usable `{hbm.get('hbm_usable_gb', 0)} GB`, Weights `{hbm.get('weights_per_gpu_gb', 0)} GB`, Total Cluster KV `{hbm.get('total_cluster_kv_tokens', 0):,} tok`",
            "",
            format_serving_md(sv_analysis),
        ]
        return "\n".join(lines)
