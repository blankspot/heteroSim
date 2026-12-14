#!/usr/bin/env python3
"""
orchestrator/cli.py — Top-level CLI for HeteroSim-GPU 4-Layer Orchestrator.

Subcommands:
  - run       : Execute 4-layer E2E pipeline with per-module cycle/fast mode control
  - compare   : Compare two per-module mode combinations side-by-side
  - benchmark : Run 5-axis alignment benchmark suite under selected module modes
  - inspect   : Summarize an existing e2e_report.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

from contracts import E2EPipelineReport, ServingMetricsReport, WorkloadSpec
from modules.serving.analyzer import analyze_serving_report
from .comparator import compare_pipeline_runs, format_comparison_markdown
from .config import MODE_PRESETS, parse_modes_string, resolve_pipeline_config
from .pipeline import HeteroSimOrchestrator


def _add_common_pipeline_args(p: argparse.ArgumentParser):
    p.add_argument("--config", default="", help="Path to PipelineConfig JSON file")
    p.add_argument("--preset", default="", choices=[""] + sorted(MODE_PRESETS.keys()))
    p.add_argument("--modes", default="", help="Comma-separated per-module modes, e.g. kernel_isa=cycle,serving=fast")
    p.add_argument("--framework-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--kernel-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--microarch-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--serving-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--profile", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--parallel", default=None)
    p.add_argument("--precision", default=None)
    p.add_argument("--kv-dtype", default=None)
    p.add_argument("--launch-cmd", default=None)
    p.add_argument("--from-docker", default=None)
    p.add_argument("--from-rootfs", default=None)
    p.add_argument("--rocprofv3-csv", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--cal-file", default=None)
    p.add_argument("--no-cal", action="store_true", default=False)
    p.add_argument("--backend", default=None, choices=["cpu", "gpu"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--cache-json", default=None)
    p.add_argument("--concurrencies", type=int, nargs="+", default=None)
    p.add_argument("--isl", type=int, default=None)
    p.add_argument("--osl", type=int, default=None)
    p.add_argument("--num-requests", type=int, default=None)
    p.add_argument("--mtp-k", type=int, default=None)
    p.add_argument("--mtp-alpha", type=float, default=None)
    p.add_argument("--prefix-hit-rate", type=float, default=None)
    p.add_argument("--workload-mode", default=None, choices=["closed-loop", "open-loop"])
    p.add_argument("--qps", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out-dir", default="")


def _build_cfg_from_args(args):
    overrides = {
        "profile": args.profile,
        "model": args.model,
        "gpu": args.gpu,
        "parallel": args.parallel,
        "precision": args.precision,
        "kv_dtype": args.kv_dtype,
        "launch_cmd": args.launch_cmd,
        "from_docker": args.from_docker,
        "from_rootfs": args.from_rootfs,
        "rocprofv3_csv": args.rocprofv3_csv,
        "manifest_path": args.manifest,
        "cal_file": args.cal_file,
        "backend": args.backend,
        "threads": args.threads,
        "cache_json": args.cache_json,
        "out_dir": args.out_dir or None,
    }
    cfg = resolve_pipeline_config(
        config_path=args.config,
        preset=args.preset,
        modes_str=args.modes,
        framework_mode=args.framework_mode,
        kernel_mode=args.kernel_mode,
        microarch_mode=args.microarch_mode,
        serving_mode=args.serving_mode,
        overrides=overrides,
    )
    if args.no_cal:
        cfg.no_cal = True
    wl = cfg.workload
    if args.concurrencies is not None:
        wl.concurrencies = args.concurrencies
    if args.isl is not None:
        wl.isl = args.isl
    if args.osl is not None:
        wl.osl = args.osl
    if args.num_requests is not None:
        wl.num_requests = args.num_requests
    if args.mtp_k is not None:
        wl.mtp_k = args.mtp_k
    if args.mtp_alpha is not None:
        wl.mtp_alpha = args.mtp_alpha
    if args.prefix_hit_rate is not None:
        wl.prefix_hit_rate = args.prefix_hit_rate
    if args.workload_mode is not None:
        wl.workload_mode = args.workload_mode
    if args.qps is not None:
        wl.qps = args.qps
    if args.seed is not None:
        wl.seed = args.seed
    return cfg


def cmd_run(args) -> int:
    cfg = _build_cfg_from_args(args)
    e2e = HeteroSimOrchestrator(cfg).run()
    sv_rep = ServingMetricsReport.from_dict(e2e.serving_report)
    sv_analysis = analyze_serving_report(sv_rep)
    print(HeteroSimOrchestrator.format_e2e_markdown(e2e, sv_analysis))
    if cfg.out_dir:
        print(f"Artifacts saved to: {cfg.out_dir}")
    return 0


def cmd_compare(args) -> int:
    base_cfg = _build_cfg_from_args(args)
    cfg_a = copy.deepcopy(base_cfg)
    cfg_b = copy.deepcopy(base_cfg)
    cfg_a.modes = parse_modes_string(args.modes_a, base=cfg_a.modes)
    cfg_b.modes = parse_modes_string(args.modes_b, base=cfg_b.modes)
    if args.out_dir:
        cfg_a.out_dir = os.path.join(args.out_dir, "run_a")
        cfg_b.out_dir = os.path.join(args.out_dir, "run_b")
    else:
        cfg_a.out_dir = ""
        cfg_b.out_dir = ""

    rep_a = HeteroSimOrchestrator(cfg_a).run()
    rep_b = HeteroSimOrchestrator(cfg_b).run()
    comp = compare_pipeline_runs(rep_a, rep_b, label_a=args.label_a, label_b=args.label_b)
    md = format_comparison_markdown(comp)
    print(md)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "comparison.json"), "w", encoding="utf-8") as f:
            json.dump(comp, f, indent=2)
            f.write("\n")
        with open(os.path.join(args.out_dir, "comparison.md"), "w", encoding="utf-8") as f:
            f.write(md)
    return 0


def cmd_benchmark(args) -> int:
    from modules.serving.src import alignment_suite

    suite_argv = [
        "--mode", "heterosim" if args.kernel_mode == "cycle" else "analytic",
        "--fidelity", args.microarch_mode,
        "--serving-mode", args.serving_mode,
        "--axes", args.axes,
        "--threads", str(args.threads),
        "--out-dir", args.out_dir,
    ]
    if args.no_cal:
        suite_argv.append("--no-cal")
    if args.cache_json:
        suite_argv += ["--cache-json", args.cache_json]
    old_argv = sys.argv
    try:
        sys.argv = ["alignment_suite"] + suite_argv
        alignment_suite.main()
    finally:
        sys.argv = old_argv
    return 0


def cmd_inspect(args) -> int:
    e2e = E2EPipelineReport.from_json(args.report)
    sv_rep = ServingMetricsReport.from_dict(e2e.serving_report)
    sv_analysis = analyze_serving_report(sv_rep)
    print(HeteroSimOrchestrator.format_e2e_markdown(e2e, sv_analysis))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="HeteroSim-GPU 4-Layer Top-Level Orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run end-to-end 4-layer simulation with per-module modes")
    _add_common_pipeline_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="Compare two per-module mode combinations")
    _add_common_pipeline_args(p_cmp)
    p_cmp.add_argument("--modes-a", required=True, help="Modes for Run A (e.g. serving=cycle,kernel_isa=fast)")
    p_cmp.add_argument("--modes-b", required=True, help="Modes for Run B (e.g. serving=fast,kernel_isa=fast)")
    p_cmp.add_argument("--label-a", default="Run-A")
    p_cmp.add_argument("--label-b", default="Run-B")
    p_cmp.set_defaults(func=cmd_compare)

    p_bm = sub.add_parser("benchmark", help="Run 5-axis alignment suite under selected module modes")
    p_bm.add_argument("--kernel-mode", default="fast", choices=["cycle", "fast"])
    p_bm.add_argument("--microarch-mode", default="fast", choices=["cycle", "fast"])
    p_bm.add_argument("--serving-mode", default="cycle", choices=["cycle", "fast"])
    p_bm.add_argument("--axes", default="0,1,2,3,4,5")
    p_bm.add_argument("--threads", type=int, default=4)
    p_bm.add_argument("--no-cal", action="store_true")
    p_bm.add_argument("--cache-json", default="")
    p_bm.add_argument("--out-dir", default="runs/alignment_out")
    p_bm.set_defaults(func=cmd_benchmark)

    p_ins = sub.add_parser("inspect", help="Inspect an existing e2e_report.json")
    p_ins.add_argument("report", help="Path to e2e_report.json")
    p_ins.set_defaults(func=cmd_inspect)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
