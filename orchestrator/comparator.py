"""
orchestrator/comparator.py — Cross-mode comparison between any two per-module mode combinations.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from contracts import E2EPipelineReport


def _extract_result_key(row: Dict[str, Any], idx: int) -> Tuple[str, Any]:
    """Build a stable join key.

    - Open-loop points are joined by offered load `qps` only (never by internal concurrency).
    - Closed-loop points are joined by requested `concurrency`.
    """
    mode = str(row.get("workload_mode") or "").lower()
    qps = row.get("qps")
    conc = row.get("concurrency")
    if mode == "open-loop":
        if qps is not None:
            return ("qps", round(float(qps), 6))
        return ("index", idx)
    if mode == "closed-loop":
        if conc is not None:
            return ("concurrency", int(conc))
        return ("index", idx)
    # Legacy rows without `workload_mode`
    if qps is not None and conc is None:
        return ("qps", round(float(qps), 6))
    if conc is not None:
        return ("concurrency", int(conc))
    if qps is not None:
        return ("qps", round(float(qps), 6))
    return ("index", idx)


def _format_key_label(key_kind: str, key_val: Any) -> str:
    if key_kind == "qps":
        return f"QPS={key_val:g}"
    if key_kind == "qps_conc":
        return f"QPS={key_val[0]:g}, C={key_val[1]}"
    if key_kind == "index":
        return f"idx={key_val}"
    return str(key_val)


def _safe_rel_diff_pct(a_val: Optional[float], b_val: Optional[float]) -> Optional[float]:
    """Return raw relative percentage difference (b - a) / a * 100, or None if baseline is non-positive/missing."""
    if a_val is None or b_val is None:
        return None
    if a_val == 0.0 and b_val == 0.0:
        return 0.0
    if a_val <= 0.0:
        return None
    return ((b_val - a_val) / a_val) * 100.0


def compare_pipeline_runs(
    report_a: E2EPipelineReport,
    report_b: E2EPipelineReport,
    label_a: str = "Config A",
    label_b: str = "Config B",
) -> Dict[str, Any]:
    raw_a = report_a.serving_report.get("results", []) or []
    raw_b = report_b.serving_report.get("results", []) or []
    res_a = {_extract_result_key(r, i): r for i, r in enumerate(raw_a)}
    res_b = {_extract_result_key(r, i): r for i, r in enumerate(raw_b)}
    common_keys = sorted(set(res_a.keys()) & set(res_b.keys()))
    unmatched_a = [_format_key_label(k[0], k[1]) for k in sorted(set(res_a.keys()) - set(res_b.keys()))]
    unmatched_b = [_format_key_label(k[0], k[1]) for k in sorted(set(res_b.keys()) - set(res_a.keys()))]

    rows: List[Dict[str, Any]] = []
    inter_raw_errs: List[float] = []
    tput_raw_errs: List[float] = []
    for k in common_keys:
        ra, rb = res_a[k], res_b[k]
        a_inter = float(ra.get("interactivity", 0.0))
        b_inter = float(rb.get("interactivity", 0.0))
        a_tot = float(ra.get("tot_tok_s_gpu", 0.0))
        b_tot = float(rb.get("tot_tok_s_gpu", 0.0))
        a_ttft = ra.get("ttft_p50_ms", ra.get("ttft_mean_ms"))
        b_ttft = rb.get("ttft_p50_ms", rb.get("ttft_mean_ms"))

        ie_raw = _safe_rel_diff_pct(a_inter, b_inter)
        te_raw = _safe_rel_diff_pct(a_tot, b_tot)
        if ie_raw is not None:
            inter_raw_errs.append(abs(ie_raw))
        if te_raw is not None:
            tput_raw_errs.append(abs(te_raw))

        rows.append({
            "point_label": _format_key_label(k[0], k[1]),
            "workload_mode": ra.get("workload_mode", rb.get("workload_mode")),
            "concurrency": ra.get("concurrency", rb.get("concurrency")),
            "qps": ra.get("qps", rb.get("qps")),
            "eff_concurrency": ra.get("eff_concurrency", rb.get("eff_concurrency")),
            "a_interactivity": round(a_inter, 2),
            "b_interactivity": round(b_inter, 2),
            "inter_diff_pct": round(ie_raw, 2) if ie_raw is not None else None,
            "a_tot_tok_s_gpu": round(a_tot, 2),
            "b_tot_tok_s_gpu": round(b_tot, 2),
            "tot_diff_pct": round(te_raw, 2) if te_raw is not None else None,
            "a_ttft_p50_ms": round(float(a_ttft), 2) if a_ttft is not None else None,
            "b_ttft_p50_ms": round(float(b_ttft), 2) if b_ttft is not None else None,
        })

    speedup_b_over_a = (
        round(report_a.total_elapsed_s / report_b.total_elapsed_s, 2)
        if report_b.total_elapsed_s > 0
        else None
    )
    return {
        "label_a": label_a,
        "label_b": label_b,
        "modes_a": report_a.modes,
        "modes_b": report_b.modes,
        "elapsed_a_s": report_a.total_elapsed_s,
        "elapsed_b_s": report_b.total_elapsed_s,
        "speedup_b_over_a_x": speedup_b_over_a,
        "matched_points": len(rows),
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "inter_mape_pct": round(sum(inter_raw_errs) / len(inter_raw_errs), 2) if inter_raw_errs else None,
        "tot_mape_pct": round(sum(tput_raw_errs) / len(tput_raw_errs), 2) if tput_raw_errs else None,
        "rows": rows,
    }


def _fmt_opt(val: Optional[float], suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt = f"{val:+.2f}" if signed else f"{val:.2f}"
    return f"{fmt}{suffix}"


def format_comparison_markdown(comp: Dict[str, Any]) -> str:
    sp = _fmt_opt(comp.get("speedup_b_over_a_x"), "x")
    im = _fmt_opt(comp.get("inter_mape_pct"), "%")
    tm = _fmt_opt(comp.get("tot_mape_pct"), "%")
    lines = [
        f"# Cross-Mode Orchestrator Comparison ({comp['label_a']} vs {comp['label_b']})",
        "",
        f"- **{comp['label_a']} modes**: `{comp['modes_a']}` (`{comp['elapsed_a_s']:.4f} s`)",
        f"- **{comp['label_b']} modes**: `{comp['modes_b']}` (`{comp['elapsed_b_s']:.4f} s`, speedup `{sp}`)",
        f"- **Divergence Summary**: Matched Points = `{comp.get('matched_points', len(comp['rows']))}`, Interactivity MAPE = `{im}`, Tot/GPU MAPE = `{tm}`",
    ]
    if comp.get("unmatched_a") or comp.get("unmatched_b"):
        lines.append(
            f"- **Unmatched Points**: A-only=`{comp.get('unmatched_a', [])}`, B-only=`{comp.get('unmatched_b', [])}`"
        )
    lines.extend([
        "",
        "| Point | A Inter | B Inter | Inter Diff% | A Tot/GPU | B Tot/GPU | Tot Diff% | A TTFT P50 (ms) | B TTFT P50 (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in comp["rows"]:
        pt = r.get("point_label", r.get("concurrency", "-"))
        lines.append(
            f"| {pt} | {r['a_interactivity']:.2f} | {r['b_interactivity']:.2f} | {_fmt_opt(r['inter_diff_pct'], '%', signed=True)} | "
            f"{r['a_tot_tok_s_gpu']:.2f} | {r['b_tot_tok_s_gpu']:.2f} | {_fmt_opt(r['tot_diff_pct'], '%', signed=True)} | "
            f"{_fmt_opt(r.get('a_ttft_p50_ms'))} | {_fmt_opt(r.get('b_ttft_p50_ms'))} |"
        )
    return "\n".join(lines) + "\n"
