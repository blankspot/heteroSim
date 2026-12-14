"""
orchestrator/comparator.py — Cross-mode comparison between any two per-module mode combinations.
"""
from __future__ import annotations

from typing import Any, Dict, List

from contracts import E2EPipelineReport


def compare_pipeline_runs(
    report_a: E2EPipelineReport,
    report_b: E2EPipelineReport,
    label_a: str = "Config A",
    label_b: str = "Config B",
) -> Dict[str, Any]:
    res_a = {r["concurrency"]: r for r in report_a.serving_report.get("results", [])}
    res_b = {r["concurrency"]: r for r in report_b.serving_report.get("results", [])}
    concs = sorted(set(res_a.keys()) & set(res_b.keys()))

    rows: List[Dict[str, Any]] = []
    inter_errs = []
    tput_errs = []
    for c in concs:
        ra, rb = res_a[c], res_b[c]
        ie = round(((rb["interactivity"] - ra["interactivity"]) / max(1e-6, ra["interactivity"])) * 100.0, 2)
        te = round(((rb["tot_tok_s_gpu"] - ra["tot_tok_s_gpu"]) / max(1e-6, ra["tot_tok_s_gpu"])) * 100.0, 2)
        inter_errs.append(abs(ie))
        tput_errs.append(abs(te))
        rows.append({
            "concurrency": c,
            "a_interactivity": round(ra["interactivity"], 2),
            "b_interactivity": round(rb["interactivity"], 2),
            "inter_diff_pct": ie,
            "a_tot_tok_s_gpu": round(ra["tot_tok_s_gpu"], 2),
            "b_tot_tok_s_gpu": round(rb["tot_tok_s_gpu"], 2),
            "tot_diff_pct": te,
            "a_ttft_p50_ms": round(ra["ttft_p50_ms"], 2),
            "b_ttft_p50_ms": round(rb["ttft_p50_ms"], 2),
        })

    speedup_b_over_a = (
        round(report_a.total_elapsed_s / report_b.total_elapsed_s, 2)
        if report_b.total_elapsed_s > 0
        else 0.0
    )
    return {
        "label_a": label_a,
        "label_b": label_b,
        "modes_a": report_a.modes,
        "modes_b": report_b.modes,
        "elapsed_a_s": report_a.total_elapsed_s,
        "elapsed_b_s": report_b.total_elapsed_s,
        "speedup_b_over_a_x": speedup_b_over_a,
        "inter_mape_pct": round(sum(inter_errs) / len(inter_errs), 2) if inter_errs else 0.0,
        "tot_mape_pct": round(sum(tput_errs) / len(tput_errs), 2) if tput_errs else 0.0,
        "rows": rows,
    }


def format_comparison_markdown(comp: Dict[str, Any]) -> str:
    lines = [
        f"# Cross-Mode Orchestrator Comparison ({comp['label_a']} vs {comp['label_b']})",
        "",
        f"- **{comp['label_a']} modes**: `{comp['modes_a']}` (`{comp['elapsed_a_s']:.4f} s`)",
        f"- **{comp['label_b']} modes**: `{comp['modes_b']}` (`{comp['elapsed_b_s']:.4f} s`, speedup `{comp['speedup_b_over_a_x']:.2f}x`)",
        f"- **Divergence Summary**: Interactivity MAPE = `{comp['inter_mape_pct']:.2f}%`, Tot/GPU MAPE = `{comp['tot_mape_pct']:.2f}%`",
        "",
        "| Concurrency | A Inter | B Inter | Inter Diff% | A Tot/GPU | B Tot/GPU | Tot Diff% |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comp["rows"]:
        lines.append(
            f"| {r['concurrency']} | {r['a_interactivity']:.2f} | {r['b_interactivity']:.2f} | {r['inter_diff_pct']:+.2f}% | "
            f"{r['a_tot_tok_s_gpu']:.2f} | {r['b_tot_tok_s_gpu']:.2f} | {r['tot_diff_pct']:+.2f}% |"
        )
    return "\n".join(lines) + "\n"
