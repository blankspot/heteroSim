"""
modules/microarch/python/analyzer.py — Independent result analyzer for Layer 1 (microarch).

Produces structured bottleneck diagnostics (compute vs memory vs stall breakdown,
cache hierarchy efficiency, and cycle vs fast mode discrepancy analysis).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from contracts import MicroarchMetrics


def _safe_ratio(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def analyze_microarch_metrics(metrics: MicroarchMetrics) -> Dict[str, Any]:
    l1_total = metrics.l1_hit + metrics.l1_merge + metrics.l1_miss
    l2_total = metrics.l2_hit + metrics.l2_merge + metrics.ic_hit + metrics.hbm
    ic_hbm_total = metrics.ic_hit + metrics.hbm

    top_stall = ("none", 0.0)
    if metrics.stalls:
        top_stall = max(metrics.stalls.items(), key=lambda kv: kv[1])

    total_inst_mix = sum(metrics.inst_mix.values()) if metrics.inst_mix else 0.0
    mfma_share = _safe_ratio(metrics.inst_mix.get("MFMA", 0.0), total_inst_mix)
    vmem_share = _safe_ratio(metrics.inst_mix.get("VMEM", 0.0), total_inst_mix)

    # Primary bottleneck classification across all C++ cycle & fast stall categories
    if top_stall[0] in ("vmcnt", "vscnt", "mshr", "vmemq", "lgkm") and top_stall[1] >= 35.0:
        bottleneck = "memory_latency_or_bandwidth"
    elif top_stall[0] in ("raw", "dep", "waw") and top_stall[1] >= 35.0:
        bottleneck = "data_dependency_raw_waw"
    elif top_stall[0] in ("pipe", "rf_bank", "oc_full") and top_stall[1] >= 30.0:
        bottleneck = "compute_or_register_pipeline"
    elif top_stall[0] == "ifetch" and top_stall[1] >= 25.0:
        bottleneck = "instruction_fetch_frontend"
    elif top_stall[0] in ("bar", "barrier") and top_stall[1] >= 25.0:
        bottleneck = "barrier_synchronization"
    elif mfma_share >= 0.30:
        bottleneck = "compute_mfma_heavy"
    else:
        bottleneck = "balanced_or_mixed"

    return {
        "arch": metrics.arch,
        "mode": metrics.mode,
        "summary": {
            "cycles": metrics.cycles,
            "wall_us": metrics.wall_us,
            "dvfs_freq_ghz": metrics.dvfs_freq_ghz,
            "insts": metrics.insts,
            "ctas": metrics.ctas,
            "ipc": metrics.ipc,
            "host_engine_ms": metrics.host_engine_ms,
            "host_sim_time_s": metrics.elapsed_host_s,
        },
        "cache_efficiency": {
            "l1_hit_rate": _safe_ratio(metrics.l1_hit + metrics.l1_merge, l1_total),
            "l1_bypass_reqs": metrics.l1_bypass,
            "l2_hit_rate": _safe_ratio(metrics.l2_hit + metrics.l2_merge, l2_total),
            "ic_hit_rate_on_l2_miss": _safe_ratio(metrics.ic_hit, ic_hbm_total),
            "hbm_reqs": metrics.hbm,
            "remote_reqs": metrics.remote,
            "utcl1_hit_pct": metrics.utcl1_hit_pct,
            "utcl2_hit_pct": metrics.utcl2_hit_pct,
            "sqc_hit_pct": metrics.sqc_hit_pct,
            "sl1_hit_pct": metrics.sl1_hit_pct,
        },
        "pipeline_telemetry": {
            "simt_div": metrics.simt_div,
            "oc_dispatched": metrics.oc_dispatched,
            "rf_rd_bank_conflicts": metrics.rf_rd_bank_conflicts,
            "rf_wb_bank_conflicts": metrics.rf_wb_bank_conflicts,
        },
        "instruction_profile": {
            "mfma_share": mfma_share,
            "vmem_share": vmem_share,
            "counts": dict(metrics.inst_mix),
        },
        "stall_profile": {
            "dominant_stall": top_stall[0],
            "dominant_stall_pct": top_stall[1],
            "breakdown_pct": dict(metrics.stalls),
        },
        "roofline": metrics.roofline,
        "diagnosis": {
            "primary_bottleneck": bottleneck,
        },
    }


def compare_microarch_modes(cycle_m: MicroarchMetrics, fast_m: MicroarchMetrics) -> Dict[str, Any]:
    def pct_diff(a: float, b: float) -> float:
        if a == 0:
            return 0.0
        return round(((b - a) / abs(a)) * 100.0, 2)

    speedup = (
        round(cycle_m.elapsed_host_s / fast_m.elapsed_host_s, 2)
        if fast_m.elapsed_host_s > 0
        else 0.0
    )
    engine_speedup = (
        round(cycle_m.host_engine_ms / fast_m.host_engine_ms, 2)
        if fast_m.host_engine_ms > 0
        else 0.0
    )
    return {
        "arch": cycle_m.arch,
        "cycle_cycles": cycle_m.cycles,
        "fast_cycles": fast_m.cycles,
        "cycles_diff_pct": pct_diff(cycle_m.cycles, fast_m.cycles),
        "cycle_us": cycle_m.wall_us,
        "fast_us": fast_m.wall_us,
        "us_diff_pct": pct_diff(cycle_m.wall_us, fast_m.wall_us),
        "hbm_diff_pct": pct_diff(cycle_m.hbm, fast_m.hbm),
        "cycle_engine_ms": cycle_m.host_engine_ms,
        "fast_engine_ms": fast_m.host_engine_ms,
        "fast_engine_speedup_x": engine_speedup,
        "cycle_host_s": cycle_m.elapsed_host_s,
        "fast_host_s": fast_m.elapsed_host_s,
        "fast_host_speedup_x": speedup,
    }


def format_markdown_report(analysis: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    s = analysis["summary"]
    c = analysis["cache_efficiency"]
    st = analysis["stall_profile"]
    lines = [
        f"# Microarch Analysis Report ({analysis['arch']} | mode={analysis['mode']})",
        "",
        "## Core Metrics",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Cycles | {s['cycles']} |",
        f"| Wall Time (us) | {s['wall_us']:.3f} |",
        f"| Effective Freq (GHz) | {s['dvfs_freq_ghz']:.3f} |",
        f"| Instructions | {s['insts']} |",
        f"| IPC | {s['ipc']:.4f} |",
        f"| Engine Time (ms) | {s['host_engine_ms']:.2f} |",
        f"| Subprocess Wall Time (s) | {s['host_sim_time_s']:.4f} |",
        "",
        "## Cache & Bottleneck Diagnosis",
        f"- **Primary Bottleneck**: `{analysis['diagnosis']['primary_bottleneck']}`",
        f"- **Dominant Stall**: `{st['dominant_stall']}` ({st['dominant_stall_pct']:.1f}%)",
        f"- **L1 Hit+Merge Rate**: {c['l1_hit_rate']*100:.1f}% (bypass={c['l1_bypass_reqs']})",
        f"- **L2 Hit+Merge Rate**: {c['l2_hit_rate']*100:.1f}% | **IC Hit on L2 Miss**: {c['ic_hit_rate_on_l2_miss']*100:.1f}% | **HBM Reqs**: {c['hbm_reqs']} (remote={c['remote_reqs']})",
        f"- **TLB / Frontend**: UTCL1 {c['utcl1_hit_pct']:.2f}% | UTCL2 {c['utcl2_hit_pct']:.2f}% | SQC {c['sqc_hit_pct']:.2f}% | sL1 {c['sl1_hit_pct']:.2f}%",
        f"- **Roofline**: {analysis['roofline']}",
    ]
    if comparison:
        lines += [
            "",
            "## Mode Comparison (`cycle` vs `fast`)",
            "| Metric | cycle | fast | Delta (%) |",
            "| :--- | ---: | ---: | ---: |",
            f"| Cycles | {comparison['cycle_cycles']} | {comparison['fast_cycles']} | {comparison['cycles_diff_pct']:+.2f}% |",
            f"| Wall Time (us) | {comparison['cycle_us']:.3f} | {comparison['fast_us']:.3f} | {comparison['us_diff_pct']:+.2f}% |",
            f"| Engine Time (ms) | {comparison['cycle_engine_ms']:.2f} | {comparison['fast_engine_ms']:.2f} | speedup {comparison['fast_engine_speedup_x']:.2f}x |",
            f"| Subprocess Wall (s) | {comparison['cycle_host_s']:.4f} | {comparison['fast_host_s']:.4f} | speedup {comparison['fast_host_speedup_x']:.2f}x |",
        ]
    return "\n".join(lines) + "\n"
