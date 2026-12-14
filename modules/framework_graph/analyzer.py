"""
modules/framework_graph/analyzer.py — Independent result analyzer for Layer 3 (framework_graph).

Analyzes:
  1. HBM memory breakdown (weights vs activation/workspace vs KV cache token capacity)
  2. Execution Graph DAG composition (op counts by type, bound `.co` coverage %, fusions)
  3. Launch command round-trip audit across all standardized profiles (`audit_all_profiles`)
  4. `cycle` vs `fast` mode bundle comparison
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional

from contracts import FrameworkBundle
from .src.adapter import default_profiles_dir, load_framework_profile
from .src.image_extractor import parse_launch_command


def _vals_match(extracted: Any, profile_val: Any) -> bool:
    if isinstance(extracted, bool) or isinstance(profile_val, bool):
        return bool(extracted) is bool(profile_val)
    if isinstance(extracted, (int, float)) and isinstance(profile_val, (int, float)):
        return math.isclose(float(extracted), float(profile_val), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(extracted, list) and isinstance(profile_val, list):
        return [str(x).strip().lower() for x in extracted] == [str(x).strip().lower() for x in profile_val]
    return str(extracted).strip().lower() == str(profile_val).strip().lower()


def _validate_dag_list(ops: List[Dict[str, Any]], label: str) -> List[str]:
    issues: List[str] = []
    seen: set = set()
    for op in ops:
        oid = op.get("op_id")
        if not oid:
            continue
        if oid in seen:
            issues.append(f"{label}: duplicate op_id {oid}")
        for dep in (op.get("deps") or []):
            if dep not in seen:
                issues.append(f"{label}: op {oid} depends on unknown/future op {dep}")
        seen.add(oid)
    return issues


def analyze_framework_bundle(bundle: FrameworkBundle) -> Dict[str, Any]:
    g = bundle.execution_graph or {}
    dense_ops = g.get("dense_layer_ops", []) or []
    moe_ops = g.get("moe_layer_ops", []) or []
    all_ops = dense_ops + moe_ops

    op_types: Dict[str, int] = {}
    graph_capture_counts: Dict[str, int] = {}
    bound_co_count = 0
    overlap_ops = 0
    for op in all_ops:
        t = op.get("op_type", "unknown")
        op_types[t] = op_types.get(t, 0) + 1
        gc = op.get("graph_capture", "unspecified")
        graph_capture_counts[gc] = graph_capture_counts.get(gc, 0) + 1
        if op.get("bound_co"):
            bound_co_count += 1
        if op.get("overlap_group"):
            overlap_ops += 1
    dag_issues = _validate_dag_list(dense_ops, "dense") + _validate_dag_list(moe_ops, "moe")

    hbm = bundle.hbm_budget or {}
    prof = bundle.framework_profile or {}

    return {
        "mode": bundle.mode,
        "framework": bundle.framework,
        "model": bundle.model_spec.get("name", "unknown"),
        "gpu": bundle.gpu,
        "gfx_arch": bundle.gfx_arch,
        "parallel": bundle.parallel,
        "provenance": bundle.provenance,
        "hbm_summary": {
            "hbm_usable_gb": hbm.get("hbm_usable_gb", 0.0),
            "weights_per_gpu_gb": hbm.get("weights_per_gpu_gb", 0.0),
            "kv_pool_per_gpu_gb": hbm.get("kv_pool_per_gpu_gb", 0.0),
            "max_tokens_per_gpu": hbm.get("max_tokens_per_gpu", 0),
            "total_cluster_kv_tokens": hbm.get("total_cluster_kv_tokens", 0),
        },
        "graph_summary": {
            "dense_layers": g.get("dense_layers", 0),
            "moe_layers": g.get("moe_layers", 0),
            "dense_layer_op_count": len(dense_ops),
            "moe_layer_op_count": len(moe_ops),
            "bound_co_ops": bound_co_count,
            "bound_co_coverage_pct": round(100.0 * bound_co_count / len(all_ops), 1) if all_ops else 0.0,
            "op_type_counts": op_types,
            "graph_capture_counts": graph_capture_counts,
            "overlap_ops": overlap_ops,
            "dag_valid": len(dag_issues) == 0,
            "dag_issues": dag_issues,
            "topology": g.get("topology", {}),
            "topology_warnings": bundle.provenance.get("topology_warnings", []),
            },
        "key_framework_features": {
            "hip_graph_mode": prof.get("hip_graph_mode"),
            "kv_block_size": prof.get("kv_block_size"),
            "enable_mixed_chunk": prof.get("enable_mixed_chunk"),
            "quick_reduce_quant": prof.get("quick_reduce_quant", "none"),
            "mori_overlap_mode": prof.get("mori_overlap_mode", "serial"),
            "spec_algorithm": prof.get("spec_algorithm", "none"),
            "fused_decode_mla": prof.get("fused_decode_mla", True),
        },
        "elapsed_s": bundle.elapsed_s,
    }


def audit_all_profiles(profiles_dir: str = "") -> Dict[str, Any]:
    pdir = profiles_dir or default_profiles_dir()
    rows: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(pdir)):
        if not fname.endswith(".json"):
            continue
        p = os.path.join(pdir, fname)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        effective = load_framework_profile(p)
        lcmd = data.get("provenance", {}).get("launch_command", "")
        overrides, _, env_map = parse_launch_command(lcmd)
        mismatches = []
        matched_explicit = 0
        matched_inherited = 0
        for k, v in overrides.items():
            if k in data:
                if _vals_match(v, data[k]):
                    matched_explicit += 1
                else:
                    mismatches.append(f"{k}: parsed={v!r} vs profile={data[k]!r}")
            elif k in effective and _vals_match(v, effective[k]):
                matched_inherited += 1
        rows.append({
            "profile": fname,
            "framework": data.get("framework"),
            "parsed_overrides": len(overrides),
            "parsed_envs": len(env_map),
            "matched_fields": matched_explicit,
            "matched_inherited_fields": matched_inherited,
            "mismatches": mismatches,
            "ok": len(overrides) > 0 and len(mismatches) == 0,
        })
    passed = all(r["ok"] for r in rows) if rows else False
    return {"passed": passed, "total_profiles": len(rows), "profiles": rows}


def compare_framework_modes(cycle_b: FrameworkBundle, fast_b: FrameworkBundle) -> Dict[str, Any]:
    prof_diffs = {}
    keys = sorted(set(cycle_b.framework_profile.keys()) | set(fast_b.framework_profile.keys()))
    for k in keys:
        if k in ("provenance", "measured_reference"):
            continue
        cv = cycle_b.framework_profile.get(k)
        fv = fast_b.framework_profile.get(k)
        if cv != fv:
            prof_diffs[k] = {"cycle": cv, "fast": fv}

    c_ops = len(cycle_b.execution_graph.get("dense_layer_ops", [])) + len(cycle_b.execution_graph.get("moe_layer_ops", []))
    f_ops = len(fast_b.execution_graph.get("dense_layer_ops", [])) + len(fast_b.execution_graph.get("moe_layer_ops", []))

    return {
        "profile_field_diffs": prof_diffs,
        "cycle_graph_ops": c_ops,
        "fast_graph_ops": f_ops,
        "cycle_kv_tokens": cycle_b.hbm_budget.get("total_cluster_kv_tokens", 0),
        "fast_kv_tokens": fast_b.hbm_budget.get("total_cluster_kv_tokens", 0),
        "cycle_elapsed_s": cycle_b.elapsed_s,
        "fast_elapsed_s": fast_b.elapsed_s,
    }


def format_markdown_report(analysis: Dict[str, Any], comparison: Optional[Dict[str, Any]] = None) -> str:
    h = analysis["hbm_summary"]
    g = analysis["graph_summary"]
    f = analysis["key_framework_features"]
    lines = [
        f"# Framework & Graph Analysis Report ({analysis['framework']} | {analysis['model']} | mode={analysis['mode']})",
        "",
        f"- **Target**: `{analysis['gpu']}` (`{analysis['gfx_arch']}`) | **Parallel**: `{analysis['parallel']}` | **Host Time**: {analysis['elapsed_s']:.4f} s",
        f"- **Extraction / Graph Method**: `{analysis['provenance'].get('extraction_method')}` / `{analysis['provenance'].get('graph_method')}`",
        "",
        "## HBM & KV Cache Budget",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| HBM Usable / GPU (GB) | {h['hbm_usable_gb']:.2f} |",
        f"| Weights / GPU (GB) | {h['weights_per_gpu_gb']:.2f} |",
        f"| KV Pool / GPU (GB) | {h['kv_pool_per_gpu_gb']:.2f} |",
        f"| Max KV Tokens / GPU | {h['max_tokens_per_gpu']:,} |",
        f"| Total Cluster KV Tokens | {h['total_cluster_kv_tokens']:,} |",
        "",
        "## Execution Graph & Framework Features",
        f"- **Layers**: {g['dense_layers']} dense + {g['moe_layers']} MoE | **Ops per Template**: {g['dense_layer_op_count']} dense / {g['moe_layer_op_count']} MoE",
        f"- **Bound `.co` Coverage**: {g['bound_co_ops']} ops ({g['bound_co_coverage_pct']:.1f}%)",
        f"- **Features**: HIP Graph=`{f['hip_graph_mode']}`, block_size=`{f['kv_block_size']}`, mixed_chunk=`{f['enable_mixed_chunk']}`, QuickReduce=`{f['quick_reduce_quant']}`, MoRI=`{f['mori_overlap_mode']}`, Spec=`{f['spec_algorithm']}`",
    ]
    if comparison:
        lines += [
            "",
            "## Mode Comparison (`cycle` vs `fast`)",
            f"- **Profile Field Diffs**: {len(comparison['profile_field_diffs'])} fields",
            f"- **Graph Op Count**: cycle={comparison['cycle_graph_ops']} vs fast={comparison['fast_graph_ops']}",
            f"- **Total Cluster KV Tokens**: cycle={comparison['cycle_kv_tokens']:,} vs fast={comparison['fast_kv_tokens']:,}",
        ]
    return "\n".join(lines) + "\n"
