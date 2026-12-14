"""
modules/kernel_isa/analyzer.py — Independent result analyzer for Layer 2 (kernel_isa).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from contracts import KernelCostReport


def analyze_kernel_cost_report(report: KernelCostReport) -> Dict[str, Any]:
    by_type: Dict[str, float] = {}
    total_us = 0.0
    for rec in report.records:
        lat = float(rec["latency_us"])
        total_us += lat
        t = rec["op_type"]
        by_type[t] = round(by_type.get(t, 0.0) + lat, 3)

    comm_us = by_type.get("allreduce", 0.0) + by_type.get("alltoall", 0.0)
    compute_us = max(0.0, total_us - comm_us)
    ranked = sorted(report.records, key=lambda r: float(r["latency_us"]), reverse=True)

    return {
        "gpu": report.gpu,
        "gfx_arch": report.gfx_arch,
        "mode": report.mode,
        "microarch_mode": report.microarch_mode,
        "num_operators": len(report.records),
        "total_latency_us": round(total_us, 3),
        "compute_share_pct": round(100.0 * compute_us / total_us, 2) if total_us > 0 else 0.0,
        "comm_share_pct": round(100.0 * comm_us / total_us, 2) if total_us > 0 else 0.0,
        "latency_by_type_us": by_type,
        "top_operators": [
            {"name": r["name"], "op_type": r["op_type"], "latency_us": r["latency_us"]}
            for r in ranked[:5]
        ],
        "sim_calls": report.sim_calls,
        "cache_hits": report.cache_hits,
        "elapsed_s": report.elapsed_s,
    }


def compare_kernel_modes(cycle_rep: KernelCostReport, fast_rep: KernelCostReport) -> Dict[str, Any]:
    fast_map = {r["name"]: float(r["latency_us"]) for r in fast_rep.records}
    rows: List[Dict[str, Any]] = []
    abs_errs: List[float] = []
    missing_in_fast: List[str] = []
    for r in cycle_rep.records:
        name = r["name"]
        if name not in fast_map:
            missing_in_fast.append(name)
            continue
        c_us = float(r["latency_us"])
        f_us = fast_map[name]
        err_pct = round(((f_us - c_us) / c_us) * 100.0, 2) if c_us > 0 else 0.0
        abs_errs.append(abs(err_pct))
        rows.append({
            "name": name,
            "op_type": r["op_type"],
            "cycle_us": c_us,
            "fast_us": f_us,
            "err_pct": err_pct,
        })
    mape = round(sum(abs_errs) / len(abs_errs), 2) if abs_errs else 0.0
    speedup = round(cycle_rep.elapsed_s / fast_rep.elapsed_s, 2) if fast_rep.elapsed_s > 0 else 0.0
    return {
        "gpu": cycle_rep.gpu,
        "mape_pct": mape,
        "cycle_elapsed_s": cycle_rep.elapsed_s,
        "fast_elapsed_s": fast_rep.elapsed_s,
        "fast_speedup_x": speedup,
        "missing_in_fast": missing_in_fast,
        "operators": rows,
    }


def format_markdown_report(analysis: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    lines = [
        f"# Kernel & ISA Analysis Report ({analysis['gpu']} / {analysis['gfx_arch']} | mode={analysis['mode']})",
        "",
        f"- **Microarch Mode**: `{analysis['microarch_mode']}` | **Operators**: {analysis['num_operators']} | **Sim Calls**: {analysis['sim_calls']} (hits={analysis['cache_hits']}) | **Host Time**: {analysis['elapsed_s']:.4f} s",
        f"- **Total Latency**: `{analysis['total_latency_us']:.3f} us` (Compute `{analysis['compute_share_pct']:.1f}%` vs Comm `{analysis['comm_share_pct']:.1f}%`)",
        "",
        "## Top Operators by Latency",
        "| Operator | Type | Latency (us) |",
        "| :--- | :--- | ---: |",
    ]
    for op in analysis["top_operators"]:
        lines.append(f"| `{op['name']}` | {op['op_type']} | {op['latency_us']:.3f} |")

    if comparison:
        lines += [
            "",
            f"## Mode Comparison (`cycle` vs `fast` | MAPE={comparison['mape_pct']:.2f}% | speedup={comparison['fast_speedup_x']:.1f}x)",
            "| Operator | Type | cycle (us) | fast (us) | Delta (%) |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
        for row in comparison["operators"]:
            lines.append(
                f"| `{row['name']}` | {row['op_type']} | {row['cycle_us']:.3f} | {row['fast_us']:.3f} | {row['err_pct']:+.2f}% |"
            )
    return "\n".join(lines) + "\n"
