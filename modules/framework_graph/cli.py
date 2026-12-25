#!/usr/bin/env python3
"""
modules/framework_graph/cli.py — Standalone CLI for Layer 3 (framework_graph).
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
    from modules.framework_graph.analyzer import (
        analyze_framework_bundle,
        audit_all_profiles,
        compare_framework_modes,
        format_markdown_report,
    )
    from modules.framework_graph.src.pipeline import build_framework_bundle
else:
    from .analyzer import (
        analyze_framework_bundle,
        audit_all_profiles,
        compare_framework_modes,
        format_markdown_report,
    )
    from .src.pipeline import build_framework_bundle


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Layer 3 (framework_graph) standalone extractor, tracer & analyzer")
    ap.add_argument("--mode", default="cycle", choices=["cycle", "fast"])
    ap.add_argument("--profile", default="inferencex_dsr1_mi300x_sglang_v0519", help="Profile name, preset, or JSON path")
    ap.add_argument("--model", default="deepseek-r1-671b", help="Model preset or HF config.json")
    ap.add_argument("--gpu", default="mi300x", choices=["mi300x", "mi325x", "mi350x", "mi355x"])
    ap.add_argument("--parallel", default="ep8")
    ap.add_argument("--precision", default=None)
    ap.add_argument("--kv-dtype", default=None)
    ap.add_argument("--launch-cmd", default="")
    ap.add_argument("--from-docker", default="")
    ap.add_argument("--from-rootfs", default="")
    ap.add_argument("--rocprofv3-csv", default="")
    ap.add_argument("--enable-pytorch-dryrun", action="store_true", help="Enable PyTorch meta-tensor dry-run")
    ap.add_argument("--dryrun-pack-dir", default="", help="Ingest offline dryrun_pack directory (framework_profile, exec_probe, isa_path)")
    ap.add_argument("--sglang-src", default="", help="Extracted SGLang srt source archive (.tar.gz) or directory for symbolic L3 tracing")
    ap.add_argument("--batch-tokens", type=int, default=0, help="L4 decode batch tokens per DP rank for symbolic tracing (0=default)")
    ap.add_argument("--capture", type=int, choices=[0, 1], default=None, help="L4 CUDA/HIP graph capture mode for symbolic tracing")
    ap.add_argument("--moe-dense-tp-size", type=int, default=None, help="Override Dense MLP TP size for symbolic tracing")
    ap.add_argument("--symbolic-csv", default="", help="Optional CSV output path for raw symbolic trace rows")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", default="", help="Write FrameworkBundle JSON")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--compare-modes", action="store_true")
    ap.add_argument("--audit-profiles", action="store_true", help="Run CLI/Env round-trip audit on all assets/profiles/*.json")
    ap.add_argument("--report-md", default="")
    args = ap.parse_args(argv)

    if args.audit_profiles:
        audit = audit_all_profiles()
        print(json.dumps(audit, indent=2))
        return 0 if audit["passed"] else 1

    l4_context = {}
    if args.batch_tokens > 0:
        l4_context["batch_tokens"] = int(args.batch_tokens)
    if args.capture is not None:
        l4_context["capture"] = bool(args.capture)
    if args.moe_dense_tp_size is not None:
        l4_context["moe_dense_tp_size"] = int(args.moe_dense_tp_size)

    bundle = build_framework_bundle(
        mode=args.mode,
        profile=args.profile,
        model=args.model,
        gpu=args.gpu,
        parallel=args.parallel,
        precision=args.precision,
        kv_dtype=args.kv_dtype,
        launch_cmd=args.launch_cmd,
        from_docker=args.from_docker,
        from_rootfs=args.from_rootfs,
        rocprofv3_csv=args.rocprofv3_csv,
        manifest_path=args.manifest,
        enable_pytorch_dryrun=args.enable_pytorch_dryrun,
        dryrun_pack_dir=args.dryrun_pack_dir,
        sglang_src=args.sglang_src,
        l4_context=l4_context or None,
    )
    if args.symbolic_csv:
        sym_rows = (((bundle.execution_graph or {}).get("image_graph") or {}).get("symbolic_trace") or {}).get("raw_rows") or []
        if sym_rows:
            from .src.symbolic_tracer import write_symbolic_trace_csv
            write_symbolic_trace_csv(sym_rows, args.symbolic_csv)
    if args.out:
        bundle.to_json(args.out)

    comparison = None
    if args.compare_modes:
        other_mode = "fast" if args.mode == "cycle" else "cycle"
        other_b = build_framework_bundle(
            mode=other_mode,
            profile=args.profile,
            model=args.model,
            gpu=args.gpu,
            parallel=args.parallel,
            precision=args.precision,
            kv_dtype=args.kv_dtype,
            launch_cmd=args.launch_cmd,
            from_docker=args.from_docker,
            from_rootfs=args.from_rootfs,
            rocprofv3_csv=args.rocprofv3_csv,
            manifest_path=args.manifest,
            enable_pytorch_dryrun=args.enable_pytorch_dryrun,
            dryrun_pack_dir=args.dryrun_pack_dir,
        )
        cycle_b = bundle if args.mode == "cycle" else other_b
        fast_b = other_b if args.mode == "cycle" else bundle
        comparison = compare_framework_modes(cycle_b, fast_b)

    if args.analyze or args.compare_modes:
        analysis = analyze_framework_bundle(bundle)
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
        print(json.dumps(bundle.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
