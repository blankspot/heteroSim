#!/usr/bin/env python3
"""
modules/serving/cli.py — Standalone CLI for Layer 4 (serving).

Consumes a FrameworkBundle JSON (produced by Layer 3) or builds a default bundle on the fly,
uses a selected Layer 2 OperatorOracle (`fast` or `cycle`), runs Layer 4 in `cycle` (DES) or
`fast` (steady-state) mode, and runs the independent result analyzer.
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
    from contracts import FrameworkBundle, WorkloadSpec
    from modules.framework_graph import build_framework_bundle
    from modules.kernel_isa import create_operator_oracle
    from modules.serving.analyzer import (
        analyze_serving_report,
        compare_serving_modes,
        format_markdown_report,
    )
    from modules.serving.src.engine import run_serving_simulation
else:
    from contracts import FrameworkBundle, WorkloadSpec
    from modules.framework_graph import build_framework_bundle
    from modules.kernel_isa import create_operator_oracle
    from .analyzer import analyze_serving_report, compare_serving_modes, format_markdown_report
    from .src.engine import run_serving_simulation


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Layer 4 (serving) standalone simulator & analyzer")
    ap.add_argument("--mode", default="cycle", choices=["cycle", "fast"], help="Layer 4 mode (cycle=DES, fast=steady-state)")
    ap.add_argument("--oracle-mode", default="cycle", choices=["cycle", "fast"], help="Layer 2 operator oracle mode")
    ap.add_argument("--microarch-mode", default="cycle", choices=["cycle", "fast"], help="Layer 1 microarch mode (when oracle-mode=cycle)")
    ap.add_argument("--io-mode", default="microarch", choices=["microarch", "scalar"], help="Collective IO fidelity (microarch|scalar)")
    ap.add_argument("--io-algo", default="auto", help="Collective algorithm (auto, ring, tree, rhd, oneshot, twoshot, hierarchical, autotune)")
    ap.add_argument("--enable-cosim", action="store_true", help="Enable L1 compute+IO co-simulation overlap")
    ft_grp = ap.add_mutually_exclusive_group()
    ft_grp.add_argument("--fabric-topology", dest="fabric_topology", action="store_true", default=True, help="Enable multi-hop fabric topology routing in L1-memio (default: on)")
    ft_grp.add_argument("--no-fabric-topology", dest="fabric_topology", action="store_false", help="Disable multi-hop fabric topology routing in L1-memio")
    ap.add_argument("--all-loops", action="store_true", help="Expand all loops in L2 cycle CFG extraction")
    ap.add_argument("--cache-json", default="", help="Optional persistent kernel simulation cache JSON")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads per microarch worker (0=auto)")
    ap.add_argument("--workers", type=int, default=0, help="Concurrent microarch workers (0=auto)")
    ap.add_argument("--bundle", default="", help="Path to FrameworkBundle JSON from Layer 3")
    ap.add_argument("--profile", default="inferencex_dsr1_mi300x_sglang_v0519", help="Fallback profile if --bundle omitted")
    ap.add_argument("--model", default="deepseek-r1-671b")
    ap.add_argument("--gpu", default="mi300x")
    ap.add_argument("--parallel", default="ep8")
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[9, 17, 28])
    ap.add_argument("--isl", type=int, default=8192)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--num-requests", type=int, default=0)
    dt_grp = ap.add_mutually_exclusive_group()
    dt_grp.add_argument("--drain-tail", dest="drain_tail", action="store_true", default=False, help="Enable closed-loop tail drain after steady-state window (default: off)")
    dt_grp.add_argument("--no-drain-tail", dest="drain_tail", action="store_false", help="Disable closed-loop tail drain (default)")
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--mtp-alpha", type=float, default=0.80)
    ap.add_argument("--prefix-hit-rate", type=float, default=0.0)
    ap.add_argument("--workload-mode", default="closed-loop", choices=["closed-loop", "open-loop"])
    ap.add_argument("--qps", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Write ServingMetricsReport JSON")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--compare-modes", action="store_true", help="Run both cycle (DES) and fast (steady-state) and compare")
    ap.add_argument("--report-md", default="")
    args = ap.parse_args(argv)

    if args.bundle:
        bundle = FrameworkBundle.from_json(args.bundle)
    else:
        bundle = build_framework_bundle(
            mode=args.mode,
            profile=args.profile,
            model=args.model,
            gpu=args.gpu,
            parallel=args.parallel,
        )

    workload = WorkloadSpec(
        workload_mode=args.workload_mode,
        concurrencies=args.concurrencies,
        qps=args.qps,
        isl=args.isl,
        osl=args.osl,
        num_requests=args.num_requests,
        drain_tail=args.drain_tail,
        prefix_hit_rate=args.prefix_hit_rate,
        mtp_k=args.mtp_k,
        mtp_alpha=args.mtp_alpha,
        seed=args.seed,
    )

    oracle = create_operator_oracle(
        mode=args.oracle_mode,
        microarch_mode=args.microarch_mode,
        threads=args.threads,
        workers=args.workers,
        cache_json=args.cache_json,
        io_mode=args.io_mode,
        io_algo=args.io_algo,
        enable_cosim=args.enable_cosim,
        fabric_topology=args.fabric_topology,
        all_loops=args.all_loops,
    )
    report = run_serving_simulation(bundle, workload, oracle, mode=args.mode)
    if args.out:
        report.to_json(args.out)

    comparison = None
    if args.compare_modes:
        other_mode = "fast" if args.mode == "cycle" else "cycle"
        other_rep = run_serving_simulation(bundle, workload, oracle, mode=other_mode)
        cycle_r = report if args.mode == "cycle" else other_rep
        fast_r = other_rep if args.mode == "cycle" else report
        comparison = compare_serving_modes(cycle_r, fast_r)

    if args.analyze or args.compare_modes:
        analysis = analyze_serving_report(report)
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
            payload = {"analysis": analysis}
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
