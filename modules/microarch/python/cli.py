#!/usr/bin/env python3
"""
modules/microarch/python/cli.py — Standalone CLI for Layer 1 (microarch).

Allows running, analyzing, and comparing cycle vs fast microarchitecture simulations
independently from upper layers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

if __package__ in (None, ""):
    _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from contracts import TraceJob
    from modules.microarch.python.analyzer import (
        analyze_microarch_metrics,
        compare_microarch_modes,
        format_markdown_report,
    )
    from modules.microarch.python.runner import MicroarchRunner
else:
    from contracts import TraceJob
    from .analyzer import analyze_microarch_metrics, compare_microarch_modes, format_markdown_report
    from .runner import MicroarchRunner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Layer 1 (microarch) standalone runner & analyzer")
    ap.add_argument("--mode", default="cycle", choices=["cycle", "fast"], help="Simulation mode")
    ap.add_argument("--arch", default="mi300x-hf", help="Architecture preset")
    ap.add_argument("--workload", default="moe-decode", help="Synthetic workload (when --trace omitted)")
    ap.add_argument("--trace", default="", help="Path to .htr trace file")
    ap.add_argument("--backend", default="cpu", choices=["cpu"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bin", default="", help="Explicit path to heterosim_cpu binary")
    ap.add_argument("--cal-file", default="", help="Path to calibration.json")
    ap.add_argument("--no-cal", action="store_true", help="Disable empirical calibration")
    ap.add_argument("--fabric-topology-arch", default="", help="Auto-build SystemTopology fabric_routes.json for this GPU arch (e.g. mi355x)")
    ap.add_argument("--fabric-topology-gpus", type=int, default=8, help="GPU count for auto-built fabric_routes.json")
    ap.add_argument("--fabric-gpus-per-node", type=int, default=8, help="GPUs per node for auto-built fabric_routes.json")
    ap.add_argument("--no-fabric-topology", action="store_true", help="Disable automatic --fabric-topology routing for multi-GPU runs")
    ap.add_argument("--htr-memio-out", default="", help="Optional JSON path to write htr_memio_bridge coherence/atomic analysis")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra flags forwarded to C++ binary")
    ap.add_argument("--out", default="", help="Write MicroarchMetrics JSON to this path")
    ap.add_argument("--analyze", action="store_true", help="Run bottleneck analyzer and print/save summary")
    ap.add_argument("--compare-modes", action="store_true", help="Run both cycle and fast modes and compare")
    ap.add_argument("--report-md", default="", help="Optional Markdown report output path")
    args, unknown = ap.parse_known_args(argv)

    extra_args = list(args.extra) + list(unknown)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    extra_gpus = 0
    for idx, tok in enumerate(extra_args):
        if tok == "--gpus" and idx + 1 < len(extra_args):
            try:
                extra_gpus = int(extra_args[idx + 1])
            except ValueError:
                pass
    is_multi_gpu_arch = "-8g" in str(args.arch).lower()
    auto_topo = (not args.no_fabric_topology) and (
        bool(args.fabric_topology_arch) or is_multi_gpu_arch or extra_gpus > 1
    )

    topo = None
    if auto_topo and "--fabric-topology" not in extra_args:
        from contracts import build_system_topology
        from modules.microarch.python.fabric_topology import write_fabric_topology
        topo_arch = str(args.fabric_topology_arch or "").strip().lower()
        if not topo_arch:
            inferred_arch = str(args.arch).split("-")[0].lower()
            topo_arch = inferred_arch if inferred_arch in ("mi300x", "mi325x", "mi350x", "mi355x", "h100", "h200", "b200") else "mi300x"
        topo_gpus = int(args.fabric_topology_gpus) if args.fabric_topology_arch else (
            extra_gpus if extra_gpus > 1 else (8 if is_multi_gpu_arch else max(1, int(args.fabric_topology_gpus)))
        )
        topo_gpus = max(2, topo_gpus)
        topo = build_system_topology(
            topo_arch,
            gpus=topo_gpus,
            gpus_per_node=min(topo_gpus, max(1, int(args.fabric_gpus_per_node))),
        )
        out_dir = os.path.dirname(os.path.abspath(args.out)) if args.out else os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        routes_path = os.path.join(out_dir, "fabric_routes.json")
        write_fabric_topology(routes_path, topo)
        extra_args = ["--fabric-topology", routes_path] + extra_args

    runner = MicroarchRunner(
        bin_path=args.bin,
        backend=args.backend,
        threads=args.threads,
        cal_file=args.cal_file,
        no_cal=args.no_cal,
    )

    base_job = TraceJob(
        arch=args.arch,
        mode=args.mode,
        htr_path=args.trace,
        workload="" if args.trace else args.workload,
        backend=args.backend,
        threads=args.threads,
        cal_file=args.cal_file,
        no_cal=True if args.no_cal else None,
        extra_args=extra_args,
    )

    metrics = runner.run(base_job)
    if args.out:
        metrics.to_json(args.out)

    if args.htr_memio_out and args.trace:
        from contracts import build_system_topology
        from modules.microarch.python.htr_memio_bridge import evaluate_htr_memio
        if topo is None:
            inferred_arch = args.arch.split("-")[0]
            if inferred_arch not in ("mi300x", "mi325x", "mi350x", "mi355x", "h100", "h200", "b200"):
                inferred_arch = "mi355x"
            topo = build_system_topology(
                inferred_arch,
                gpus=max(1, int(args.fabric_topology_gpus)),
                gpus_per_node=max(1, int(args.fabric_gpus_per_node)),
            )
        memio_rep = evaluate_htr_memio(args.trace, topo, fidelity="flow")
        parent = os.path.dirname(os.path.abspath(args.htr_memio_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.htr_memio_out, "w", encoding="utf-8") as mf:
            json.dump(memio_rep, mf, indent=2)
            mf.write("\n")

    comparison = None
    if args.compare_modes:
        other_mode = "fast" if args.mode == "cycle" else "cycle"
        other_job = TraceJob(**{**base_job.to_dict(), "mode": other_mode})
        other_metrics = runner.run(other_job)
        cycle_m = metrics if args.mode == "cycle" else other_metrics
        fast_m = other_metrics if args.mode == "cycle" else metrics
        comparison = compare_microarch_modes(cycle_m, fast_m)

    if args.analyze or args.compare_modes:
        analysis = analyze_microarch_metrics(metrics)
        payload = {"metrics": metrics.to_dict(), "analysis": analysis}
        if comparison:
            payload["mode_comparison"] = comparison
        md = format_markdown_report(analysis, comparison)
        if args.report_md:
            parent = os.path.dirname(os.path.abspath(args.report_md))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(args.report_md, "w", encoding="utf-8") as f:
                f.write(md)
        print(md)
        if args.out:
            analysis_path = os.path.splitext(args.out)[0] + "_analysis.json"
            with open(analysis_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
    else:
        print(json.dumps(metrics.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
