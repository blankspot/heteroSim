"""
modules/serving/analyzer.py — Independent result analyzer for Layer 4 (serving).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from contracts import ServingMetricsReport


def result_point_key(row: Dict[str, Any]) -> tuple:
    """Stable result key: (workload_mode, qps) for open-loop, (workload_mode, concurrency) otherwise."""
    mode = str(row.get("workload_mode") or "closed-loop").lower()
    if mode == "open-loop":
        return ("open-loop", round(float(row.get("qps", 0.0)), 6))
    return ("closed-loop", int(row.get("concurrency", 0)))


def result_point_label(row: Dict[str, Any]) -> str:
    """Human-readable point label shared by analyzer / comparator / reports."""
    if row.get("point_label"):
        return str(row["point_label"])
    mode = str(row.get("workload_mode") or "closed-loop").lower()
    if mode == "open-loop" and row.get("qps") is not None:
        return f"QPS={float(row['qps']):g}"
    if row.get("concurrency") is not None:
        return f"C={int(row['concurrency'])}"
    return "?"


def analyze_serving_report(report: ServingMetricsReport) -> Dict[str, Any]:
    rows = report.results or []
    alerts: List[str] = []
    for r in rows:
        c = result_point_label(r)
        if r.get("preemptions", 0) > 0:
            alerts.append(f"{c}: KV cache preemptions detected ({r['preemptions']})")
        if r.get("peak_kv_pct", 0.0) >= 90.0:
            alerts.append(f"{c}: High KV utilization ({r['peak_kv_pct']:.1f}%)")
        if r.get("host_bound_pct", 0.0) >= 30.0:
            alerts.append(f"{c}: Host CPU scheduler bound ({r['host_bound_pct']:.1f}% of steps)")

    best_tput = max(rows, key=lambda r: r["tot_tok_s_gpu"]) if rows else {}
    best_inter = max(rows, key=lambda r: r["interactivity"]) if rows else {}

    return {
        "mode": report.mode,
        "oracle_mode": report.oracle_mode,
        "framework": report.framework,
        "model": report.model,
        "gpu": report.gpu,
        "parallel": report.parallel,
        "points": len(rows),
        "peak_tot_tok_s_gpu": round(best_tput.get("tot_tok_s_gpu", 0.0), 2),
        "peak_tput_concurrency": best_tput.get("concurrency"),
        "peak_tput_point": result_point_label(best_tput) if best_tput else "-",
        "peak_interactivity": round(best_inter.get("interactivity", 0.0), 2),
        "oracle_calls": report.oracle_calls,
        "oracle_hits": report.oracle_hits,
        "elapsed_s": report.elapsed_s,
        "alerts": alerts,
        "reference_comparison": report.reference_comparison,
        "table": [
            {
                "point_label": result_point_label(r),
                "workload_mode": r.get("workload_mode"),
                "concurrency": r.get("concurrency"),
                "qps": r.get("qps"),
                "eff_concurrency": r.get("eff_concurrency"),
                "ttft_p50_ms": round(r["ttft_p50_ms"], 2),
                "itl_mean_ms": round(r["itl_mean_ms"], 2),
                "interactivity": round(r["interactivity"], 2),
                "out_tok_s_gpu": round(r["out_tok_s_gpu"], 2),
                "tot_tok_s_gpu": round(r["tot_tok_s_gpu"], 2),
                "peak_kv_pct": round(r["peak_kv_pct"], 1),
                "preemptions": r["preemptions"],
                "comm_share_pct": round(r["avg_comm_share_pct"], 1),
            }
            for r in rows
        ],
    }


def compare_serving_modes(cycle_rep: ServingMetricsReport, fast_rep: ServingMetricsReport) -> Dict[str, Any]:
    fast_by_c = {result_point_key(r): r for r in fast_rep.results}
    rows = []
    inter_errs = []
    tput_errs = []
    for r in cycle_rep.results:
        key = result_point_key(r)
        fr = fast_by_c.get(key)
        if not fr:
            continue
        label = result_point_label(r)
        ie = round(((fr["interactivity"] - r["interactivity"]) / max(1e-6, r["interactivity"])) * 100.0, 2)
        te = round(((fr["tot_tok_s_gpu"] - r["tot_tok_s_gpu"]) / max(1e-6, r["tot_tok_s_gpu"])) * 100.0, 2)
        inter_errs.append(abs(ie))
        tput_errs.append(abs(te))
        rows.append({
            "point_label": label,
            "workload_mode": r.get("workload_mode"),
            "concurrency": r.get("concurrency"),
            "qps": r.get("qps"),
            "eff_concurrency": r.get("eff_concurrency"),
            "cycle_inter": round(r["interactivity"], 2),
            "fast_inter": round(fr["interactivity"], 2),
            "inter_diff_pct": ie,
            "cycle_tot_gpu": round(r["tot_tok_s_gpu"], 2),
            "fast_tot_gpu": round(fr["tot_tok_s_gpu"], 2),
            "tot_diff_pct": te,
        })
    speedup = round(cycle_rep.elapsed_s / fast_rep.elapsed_s, 2) if fast_rep.elapsed_s > 0 else 0.0
    return {
        "inter_mape_pct": round(sum(inter_errs) / len(inter_errs), 2) if inter_errs else 0.0,
        "tot_mape_pct": round(sum(tput_errs) / len(tput_errs), 2) if tput_errs else 0.0,
        "cycle_elapsed_s": cycle_rep.elapsed_s,
        "fast_elapsed_s": fast_rep.elapsed_s,
        "fast_speedup_x": speedup,
        "matched_points": len(rows),
        "rows": rows,
    }


def format_markdown_report(analysis: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    lines = [
        f"# Serving Simulation Analysis Report ({analysis['framework']} | {analysis['model']} | {analysis['gpu']} {analysis['parallel']})",
        "",
        f"- **Serving Mode**: `{analysis['mode']}` | **Kernel Oracle Mode**: `{analysis['oracle_mode']}` | **Host Time**: {analysis['elapsed_s']:.4f} s (oracle calls={analysis['oracle_calls']}, hits={analysis['oracle_hits']})",
        f"- **Peak Total Throughput / GPU**: `{analysis['peak_tot_tok_s_gpu']:.2f} tok/s` (@ {analysis.get('peak_tput_point') or analysis['peak_tput_concurrency']}) | **Peak Interactivity**: `{analysis['peak_interactivity']:.2f} tok/s/user`",
        "",
        "## Serving Workload Points",
        "| Point | TTFT P50 (ms) | Mean ITL (ms) | Interactivity | Out/GPU | Tot/GPU | Peak KV% | Preempt | Comm% |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in analysis["table"]:
        lines.append(
            f"| {r.get('point_label', r.get('concurrency'))} | {r['ttft_p50_ms']:.2f} | {r['itl_mean_ms']:.2f} | "
            f"{r['interactivity']:.2f} | {r['out_tok_s_gpu']:.2f} | {r['tot_tok_s_gpu']:.2f} | "
            f"{r['peak_kv_pct']:.1f}% | {r['preemptions']} | {r['comm_share_pct']:.1f}% |"
        )
    if analysis["alerts"]:
        lines += ["", "## Bottleneck & Capacity Alerts"]
        for a in analysis["alerts"]:
            lines.append(f"- {a}")
    if analysis.get("reference_comparison"):
        rc = analysis["reference_comparison"]
        if rc.get("matched", True) and rc.get("inter_mape_pct") is not None and rc.get("points"):
            lines += [
                "",
                f"## Measured Reference Alignment (`{rc['reference']}` | Inter MAPE={rc['inter_mape_pct']:.1f}%, Tot MAPE={rc['tot_mape_pct']:.1f}%)",
                "| Concurrency | Ref Inter | Sim Inter | Err% | Ref Tot/GPU | Sim Tot/GPU | Err% |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for pt in rc["points"]:
                lines.append(
                    f"| {pt['concurrency']} | {pt['ref_interactivity']:.1f} | {pt['sim_interactivity']:.2f} | {pt['inter_err_pct']:+.1f}% | "
                    f"{pt['ref_tot_tok_s_gpu']} | {pt['sim_tot_tok_s_gpu']:.2f} | {pt['tot_err_pct']:+.1f}% |"
                )
        elif rc.get("ref_mismatch_reason"):
            lines += [
                "",
                f"## Measured Reference Alignment (Unmatched)",
                f"- Skipped reference alignment: {rc['ref_mismatch_reason']}",
            ]
    if comparison:
        lines += [
            "",
            f"## Serving Mode Comparison (`cycle` DES vs `fast` Steady-State | Inter MAPE={comparison['inter_mape_pct']:.1f}% | Tot MAPE={comparison['tot_mape_pct']:.1f}% | speedup={comparison['fast_speedup_x']:.1f}x)",
            "| Point | cycle Inter | fast Inter | Diff% | cycle Tot/GPU | fast Tot/GPU | Diff% |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in comparison["rows"]:
            lines.append(
                f"| {row.get('point_label', row.get('concurrency'))} | {row['cycle_inter']:.2f} | {row['fast_inter']:.2f} | {row['inter_diff_pct']:+.1f}% | "
                f"{row['cycle_tot_gpu']:.2f} | {row['fast_tot_gpu']:.2f} | {row['tot_diff_pct']:+.1f}% |"
            )
    return "\n".join(lines) + "\n"
