#!/usr/bin/env python3
"""
modules/kernel_isa/cli.py — Standalone CLI for Layer 2 (kernel_isa).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

if __package__ in (None, ""):
    _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from modules.kernel_isa.analyzer import (
        analyze_kernel_cost_report,
        compare_kernel_modes,
        format_markdown_report,
    )
    from modules.kernel_isa.src.operator_engine import evaluate_operator_suite
else:
    from .analyzer import analyze_kernel_cost_report, compare_kernel_modes, format_markdown_report
    from .src.operator_engine import evaluate_operator_suite


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Layer 2 (kernel_isa) standalone operator simulator & analyzer")
    ap.add_argument("--mode", default="cycle", choices=["cycle", "fast"], help="Layer 2 mode")
    ap.add_argument("--microarch-mode", default="cycle", choices=["cycle", "fast"], help="Layer 1 mode (used when --mode cycle)")
    ap.add_argument("--gpu", default="mi300x", choices=["mi300x", "mi325x", "mi350x", "mi355x"])
    ap.add_argument("--ops-json", default="", help="Optional JSON file listing operators to evaluate")
    ap.add_argument("--suite", default="default", choices=["default", "extended", "full"],
                    help="Operator suite to evaluate: default (7 core ops), extended (9 supply-chain ops), or full (default + extended)")
    ap.add_argument("--operator-backend", default="",
                    help="Preferred operator backend: auto | atom | aiter | mori | rccl | hip | tilelang | hipblaslt | flash_attn_rocm | triton_amd | pytorch")
    ap.add_argument("--profile-json", default="", help="Optional framework profile JSON supplying ATOM/TileLang/library backend switches")
    ap.add_argument("--catalog", default="", help="Optional operator_catalog.json path")
    ap.add_argument("--list-operators", action="store_true", help="List available catalog operators and backends, then exit")
    ap.add_argument("--list-backends", action="store_true", help="List catalog operator backends, then exit")
    ap.add_argument("--manifest", default="", help="Optional kernel_manifest.json path")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"], help="Layer 1 backend (used when --mode cycle)")
    ap.add_argument("--bin", default="", help="Optional explicit path to heterosim_cpu/heterosim_gpu")
    ap.add_argument("--cache-json", default="", help="Optional persistent kernel simulation cache JSON")
    ap.add_argument("--threads", type=int, default=0, help="OpenMP threads per worker (0 = auto-tune via resource_planner)")
    ap.add_argument("--workers", type=int, default=0, help="Concurrent microarch workers (0 = auto-tune via resource_planner)")
    ap.add_argument("--cal-file", default="", help="Optional calibration.json")
    ap.add_argument("--no-cal", action="store_true")
    ap.add_argument("--out", default="", help="Write KernelCostReport JSON")
    ap.add_argument("--analyze", action="store_true", help="Print structured analysis report")
    ap.add_argument("--compare-modes", action="store_true", help="Run both cycle and fast modes and compare")
    ap.add_argument("--report-md", default="", help="Optional Markdown report path")
    args = ap.parse_args(argv)

    ops = None
    if args.ops_json:
        with open(args.ops_json, "r", encoding="utf-8") as f:
            ops = json.load(f)
    profile = None
    if args.profile_json:
        with open(args.profile_json, "r", encoding="utf-8") as f:
            profile = json.load(f)

    if args.list_operators or args.list_backends:
        try:
            from .src.op_catalog import list_available_operators, list_backends
        except ImportError:
            from modules.kernel_isa.src.op_catalog import list_available_operators, list_backends
        raw_argv = argv if argv is not None else sys.argv[1:]
        explicit_gpu = any(tok == "--gpu" or tok.startswith("--gpu=") for tok in raw_argv)
        arch_filter = args.gpu if explicit_gpu else None
        if args.list_operators and args.list_backends:
            print(json.dumps({
                "operators": list_available_operators(arch=arch_filter, catalog_path=args.catalog),
                "backends": list_backends(catalog_path=args.catalog),
            }, indent=2))
        elif args.list_operators:
            print(json.dumps(list_available_operators(arch=arch_filter, catalog_path=args.catalog), indent=2))
        else:
            print(json.dumps(list_backends(catalog_path=args.catalog), indent=2))
        return 0

    report = evaluate_operator_suite(
        gpu_key=args.gpu,
        mode=args.mode,
        microarch_mode=args.microarch_mode,
        ops=ops,
        manifest_path=args.manifest,
        backend=args.backend,
        bin_path=args.bin,
        cache_json=args.cache_json,
        threads=args.threads,
        workers=args.workers,
        cal_file=args.cal_file,
        no_cal=args.no_cal,
        suite=args.suite,
        operator_backend=args.operator_backend,
        profile=profile,
        catalog_path=args.catalog,
    )
    if args.out:
        report.to_json(args.out)

    comparison = None
    if args.compare_modes:
        other_mode = "fast" if args.mode == "cycle" else "cycle"
        other_rep = evaluate_operator_suite(
            gpu_key=args.gpu,
            mode=other_mode,
            microarch_mode=args.microarch_mode,
            ops=ops,
            manifest_path=args.manifest,
            backend=args.backend,
            bin_path=args.bin,
            cache_json=args.cache_json,
            threads=args.threads,
            workers=args.workers,
            cal_file=args.cal_file,
            no_cal=args.no_cal,
            suite=args.suite,
            operator_backend=args.operator_backend,
            profile=profile,
            catalog_path=args.catalog,
        )
        cycle_r = report if args.mode == "cycle" else other_rep
        fast_r = other_rep if args.mode == "cycle" else report
        comparison = compare_kernel_modes(cycle_r, fast_r)

    if args.analyze or args.compare_modes:
        analysis = analyze_kernel_cost_report(report)
        md = format_markdown_report(analysis, comparison)
        if args.report_md:
            parent = os.path.dirname(os.path.abspath(args.report_md))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(args.report_md, "w", encoding="utf-8") as f:
                f.write(md)
        print(md)
        if args.out:
            ap_path = os.path.splitext(args.out)[0] + "_analysis.json"
            payload = {"report": report.to_dict(), "analysis": analysis}
            if comparison:
                payload["mode_comparison"] = comparison
            with open(ap_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
    else:
        print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
