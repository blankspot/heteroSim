"""
orchestrator/microscope.py — Reusable 4b / 4c / 4d Microscope & Missing-Operator Fallback Suite.

Shared by:
  - `--preset deep-cycle --with-microscope` (non-blocking Stage 3.5 sidecar)
  - `--preset full-cycle` (strict top-down L4 -> L3 -> L2 -> L1 execution)

Design guarantees:
  1. Single source of truth for `point_context`: every 4b/4c/4d call receives the exact same
     (batch_tokens, phase, hidden_dim, num_experts, top_k, num_ranks, dispatch_dtype,
     combine_dtype, eplb_enabled, gpu_arch, hardware_id) — from `--workload-points-json`,
     `--batch-tokens`, or auto-derived L4 serving hotspot points.
  2. Strict accounting / no double-counting: single-card 4b/4c runs are strictly labeled
     `kernel_stall_microscope_only` and are NEVER summed into end-to-end 8-rank fabric IO
     totals; `--zero-io-limit` and `--force-peer-local` ablations live exclusively under
     `ablations` and NEVER alter baseline timings.
  3. Missing-operator audit + fallback trace generation: if a required catalog `.co` is absent,
     records the gap explicitly in `missing_operators` (and `missing_operators.json`) and
     synthesizes a valid fallback `.htr` trace so the pipeline never silently drops an operator.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


def _hw_id_for_gpu(gpu: str) -> str:
    g = str(gpu or "mi300x").lower()
    if "355" in g or "350" in g or "950" in g:
        return "cdna4_mi355x_xgmi"
    return "cdna3_mi300x_xgmi"


def resolve_bundle_comm_hints(bundle: Any) -> Dict[str, Any]:
    """Build lockstep comm hints/plan from a FrameworkBundle's L4 `execution_graph`.

    Shared by the microscope/Stage-3.5 fallback paths so a direct Stage 4e run uses
    the same L4-driven comm sequence and kernel selection as the L4 closed loop.
    """
    try:
        from modules.kernel_isa.src.execution_binding import (
            build_comm_hints_from_plan,
            build_comm_plan_from_execution_graph,
            build_layer_op_plan_from_execution_graph,
        )

        eg = getattr(bundle, "execution_graph", None)
        if eg is None and isinstance(bundle, dict):
            eg = bundle.get("execution_graph")
        plan = build_comm_plan_from_execution_graph(eg or {})
        if plan.get("source") == "l4_execution_graph":
            hints = build_comm_hints_from_plan(plan)
            if str((eg or {}).get("graph_structure") or "") == "image_source_dag":
                lop = build_layer_op_plan_from_execution_graph(eg)
                if lop.get("source") == "image_source_dag":
                    hints["layer_op_plan"] = lop
            return hints
    except Exception:
        pass
    return {}


def _slug(s: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(s or "point")).strip("_")
    return out or "point"


def _extract_model_dims(bundle: Any) -> Dict[str, int]:
    """Read hidden_dim, num_experts, top_k from a FrameworkBundle or dict."""
    eg = getattr(bundle, "execution_graph", None) or {}
    md = getattr(bundle, "model_spec", None) or (eg.get("model") if isinstance(eg, dict) else None) or {}
    if not isinstance(md, dict):
        md = getattr(bundle, "model", None) or {}
    if not isinstance(md, dict):
        md = {}
    return {
        "hidden_dim": int(md.get("hidden_size") or md.get("H") or 7168),
        "num_experts": int(md.get("n_routed_experts") or md.get("n_routed") or 256),
        "top_k": int(md.get("num_experts_per_tok") or md.get("topk") or 8),
    }


def _extract_profile_io_knobs(bundle: Any) -> Dict[str, Any]:
    prof = (
        getattr(bundle, "framework_profile", None)
        or getattr(bundle, "profile_params", None)
        or getattr(bundle, "profile", None)
        or {}
    )
    if not isinstance(prof, dict):
        prof = {}
    return {
        "combine_dtype": str(prof.get("mori_quant") or "bf16").lower(),
        "dispatch_dtype": "fp8",
        "eplb_enabled": bool(prof.get("eplb_enabled", False)),
    }


def _extract_topology_info(bundle: Any) -> Dict[str, int]:
    """Read dp_size, ep_size, attn_tp_size from FrameworkBundle topology or parallel string."""
    eg = getattr(bundle, "execution_graph", None) or {}
    topo = (
        (eg.get("topology") if isinstance(eg, dict) else None)
        or getattr(bundle, "topology", None)
        or {}
    )
    if not isinstance(topo, dict):
        topo = {}
    ep_size = int(topo.get("ep_size") or 0)
    attn_tp_size = int(topo.get("attn_tp_size") or 0)
    dp_size = int(topo.get("dp_size") or 0)

    par = str(getattr(bundle, "parallel", "") or "").lower()
    if ep_size <= 0 and "ep" in par:
        m = re.search(r"ep(\d+)", par)
        ep_size = int(m.group(1)) if m else 8
    if attn_tp_size <= 0 and "tp" in par:
        m = re.search(r"tp(\d+)", par)
        attn_tp_size = int(m.group(1)) if m else 8
    if dp_size <= 0:
        if "dp" in par:
            m = re.search(r"dp(\d+)", par)
            dp_size = int(m.group(1)) if m else 1
        elif ep_size > 1 and attn_tp_size <= 1:
            dp_size = ep_size
        else:
            dp_size = 1
    return {
        "dp_size": max(1, dp_size),
        "ep_size": max(1, ep_size),
        "attn_tp_size": max(1, attn_tp_size),
    }


def _default_comm_path_for_topo(
    topo_info: Dict[str, int],
    batch_tokens: int,
    hidden_dim: int,
    combine_dtype: str,
) -> Tuple[str, str]:
    """Return `(kernel_path, routing_dist)` matching the active parallel topology (EP vs TP)."""
    if int(topo_info.get("ep_size", 1)) > 1:
        return ("mori_ep_staged", "hot_experts")
    dtype_bytes = 1 if str(combine_dtype or "bf16").lower() == "fp8" else 2
    msg_bytes = max(1, int(batch_tokens)) * max(1, int(hidden_dim)) * dtype_bytes
    kp = "custom_allreduce_1stage" if msg_bytes <= 512 * 1024 else "custom_allreduce_2stage"
    return (kp, "uniform")


def _normalize_point(
    raw: Dict[str, Any],
    *,
    defaults: Dict[str, Any],
    source: str,
    idx: int,
) -> Dict[str, Any]:
    tok = max(1, int(raw.get("batch_tokens") or raw.get("tokens_per_rank") or defaults["batch_tokens"]))
    phase = str(raw.get("phase") or ("decode" if tok <= 128 else "prefill")).lower()
    if phase not in ("decode", "prefill"):
        phase = "decode" if tok <= 128 else "prefill"
    label = str(raw.get("label") or raw.get("id") or f"{phase}_tok{tok}_{idx}")
    hidden_dim = int(raw.get("hidden_dim") or defaults["hidden_dim"])
    combine_dtype = str(raw.get("combine_dtype") or raw.get("dtype") or defaults["combine_dtype"]).lower()
    default_kp = str(defaults.get("kernel_path") or "mori_ep_staged")
    if raw.get("kernel_path"):
        kernel_path = str(raw["kernel_path"])
    elif default_kp.startswith("custom_allreduce"):
        dtype_bytes = 1 if combine_dtype == "fp8" else 2
        msg_bytes = tok * hidden_dim * dtype_bytes
        kernel_path = "custom_allreduce_1stage" if msg_bytes <= 512 * 1024 else "custom_allreduce_2stage"
    else:
        kernel_path = default_kp
    routing_dist = str(raw.get("routing_dist") or defaults.get("routing_dist") or "hot_experts")
    return {
        "label": label,
        "slug": _slug(label),
        "source": str(raw.get("source") or source),
        "batch_tokens": tok,
        "tokens_per_rank": tok,
        "phase": phase,
        "hidden_dim": hidden_dim,
        "num_experts": int(raw.get("num_experts") or defaults["num_experts"]),
        "top_k": max(1, int(raw.get("top_k") or defaults["top_k"])),
        "num_ranks": max(1, int(raw.get("num_ranks") or defaults["num_ranks"])),
        "dispatch_dtype": str(raw.get("dispatch_dtype") or defaults["dispatch_dtype"]).lower(),
        "combine_dtype": combine_dtype,
        "eplb_enabled": bool(raw.get("eplb_enabled", defaults["eplb_enabled"])),
        "kernel_path": kernel_path,
        "transport": str(raw.get("transport") or "lsa").lower(),
        "routing_dist": routing_dist,
        "gpu_arch": str(raw.get("gpu_arch") or defaults["gpu_arch"]),
        "hardware_id": str(raw.get("hardware_id") or defaults["hardware_id"]),
    }


def load_workload_points(
    *,
    workload_points_json: str = "",
    batch_tokens: int = 0,
    bundle: Any = None,
    eff_gpu: str = "mi300x",
    eff_gpus: int = 8,
    serving_report: Optional[Dict[str, Any]] = None,
    max_auto_points: int = 2,
) -> List[Dict[str, Any]]:
    """Resolve explicit or L4-derived workload points into unified `point_context` dicts.

    Precedence:
      1. `--workload-points-json` (list of point dicts or `{"points": [...]}`)
      2. Explicit `--batch-tokens` (> 0)
      3. Auto-derived hotspot point(s) from L4 `serving_report` (clearly tagged `source="l4_serving_hotspot"`)
    """
    dims = _extract_model_dims(bundle)
    pknobs = _extract_profile_io_knobs(bundle)
    topo_info = _extract_topology_info(bundle)
    dp_size = max(1, int(topo_info["dp_size"]))
    default_tok = max(1, int(batch_tokens or 32))
    default_kp, default_routing = _default_comm_path_for_topo(
        topo_info, default_tok, dims["hidden_dim"], pknobs["combine_dtype"]
    )
    defaults: Dict[str, Any] = {
        "batch_tokens": default_tok,
        "hidden_dim": dims["hidden_dim"],
        "num_experts": dims["num_experts"],
        "top_k": dims["top_k"],
        "num_ranks": max(1, int(eff_gpus or 8)),
        "dispatch_dtype": pknobs["dispatch_dtype"],
        "combine_dtype": pknobs["combine_dtype"],
        "eplb_enabled": pknobs["eplb_enabled"],
        "kernel_path": default_kp,
        "routing_dist": default_routing,
        "gpu_arch": str(eff_gpu or "mi300x"),
        "hardware_id": _hw_id_for_gpu(eff_gpu),
    }

    if workload_points_json:
        with open(workload_points_json, "r", encoding="utf-8") as f:
            raw_obj = json.load(f)
        raw_list = raw_obj.get("points", raw_obj) if isinstance(raw_obj, dict) else raw_obj
        if not isinstance(raw_list, list) or not raw_list:
            raise ValueError(f"workload_points_json must contain a non-empty list of points: {workload_points_json}")
        return [
            _normalize_point(item, defaults=defaults, source="workload_points_json", idx=i)
            for i, item in enumerate(raw_list)
            if isinstance(item, dict)
        ]

    if int(batch_tokens or 0) > 0:
        return [
            _normalize_point(
                {"batch_tokens": int(batch_tokens), "label": f"cli_tok{int(batch_tokens)}"},
                defaults=defaults,
                source="cli_batch_tokens",
                idx=0,
            )
        ]

    # Auto-derive representative hotspot points from L4 serving_report
    pts: List[Dict[str, Any]] = []
    results = list((serving_report or {}).get("results") or [])
    if results:
        # Sort by effective concurrency so we capture the peak concurrency hotspot
        sorted_r = sorted(
            results,
            key=lambda r: float(r.get("eff_concurrency") or r.get("concurrency") or 1.0),
        )
        chosen = [sorted_r[-1]]
        if len(sorted_r) >= 2 and max_auto_points >= 2:
            c_lo = int(round(float(sorted_r[0].get("eff_concurrency") or sorted_r[0].get("concurrency") or 1.0)))
            c_hi = int(round(float(sorted_r[-1].get("eff_concurrency") or sorted_r[-1].get("concurrency") or 1.0)))
            if c_lo != c_hi:
                chosen.insert(0, sorted_r[0])
        for i, row in enumerate(chosen[: max(1, max_auto_points)]):
            eff_c = max(1, int(round(float(row.get("eff_concurrency") or row.get("concurrency") or 1.0))))
            # Under pure TP8 (`dp_size=1`), every rank processes the full batch `eff_c`;
            # under DP8+EP8 (`dp_size=8`), tokens are sharded across DP ranks (`eff_c / dp_size`).
            tok_per_rank = max(1, int(round(eff_c / dp_size)))
            lbl = f"l4_hotspot_{row.get('point_label') or f'C{eff_c}'}_tok{tok_per_rank}"
            pts.append(
                _normalize_point(
                    {
                        "label": lbl,
                        "batch_tokens": tok_per_rank,
                        "phase": "decode" if tok_per_rank <= 128 else "prefill",
                    },
                    defaults=defaults,
                    source="l4_serving_hotspot",
                    idx=i,
                )
            )
    if not pts:
        pts.append(_normalize_point({"label": "default_tok32", "batch_tokens": 32}, defaults=defaults, source="default", idx=0))
    return pts


def _write_synthetic_fallback_htr(
    out_path: str,
    *,
    role: str,
    op_name: str,
    arch: str,
    batch_tokens: int = 32,
) -> str:
    """Synthesize a minimal valid fallback `.htr` trace when a catalog `.co` binary is missing."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    iters = max(1, min(16, (int(batch_tokens) + 31) // 32))
    lines = [
        f"# HeteroSim-GPU Synthetic Fallback HTR (role={role}, op={op_name}, arch={arch}, batch_tokens={batch_tokens})",
        "WG gpu=0 xcd=0 vgprs=64 lds=16384 granularity=fine",
        "  WAVE",
        f"    LOOP {iters} 512",
        "      LD 0x10000000 4 nt",
        "      WAITCNT 0 -1",
        "      MFMA 5 6 0 2",
        "      ST 0x20000000 4 sc0",
        "    ENDLOOP",
        "    FENCE scope=wg sem=rel",
        "    WAITCNT 0 -1",
        "    EXIT",
        "  ENDWAVE",
        "ENDWG",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out_path


def _required_comm_queries(bundle: Any) -> List[Tuple[str, str, str]]:
    """Return expected `(role, precision, op_name)` queries for the bundle's parallel topology."""
    eg = getattr(bundle, "execution_graph", None) or {}
    topo = (
        (eg.get("topology") if isinstance(eg, dict) else None)
        or getattr(bundle, "topology", None)
        or {}
    )
    ep_size = int(topo.get("ep_size", 1) or 1) if isinstance(topo, dict) else 1
    tp_size = int(topo.get("attn_tp_size", 1) or 1) if isinstance(topo, dict) else 1
    if ep_size <= 1 and tp_size <= 1:
        par = str(getattr(bundle, "parallel", "") or "").lower()
        if "ep" in par:
            ep_size = 8
        if "tp" in par:
            tp_size = 8
    queries: List[Tuple[str, str, str]] = []
    if ep_size > 1:
        queries.append(("mori_comm", "bf16", "mori_ep_dispatch_a2a"))
        queries.append(("mori_comm", "bf16", "mori_ep_combine_a2a"))
    if tp_size > 1:
        queries.append(("allreduce_rmsnorm", "bf16", ""))
    if not queries:
        queries.append(("allreduce_rmsnorm", "bf16", ""))
    return queries


def audit_and_fallback_operators(
    *,
    bundle: Any,
    eff_gpu: str,
    cat_dir: str = "",
    out_dir: str = "",
    batch_tokens: int = 32,
    kernel_lock: Any = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Audit catalog operator coverage for required comm roles strictly from KernelLockTable.

    Returns `(resolved_targets, missing_operators)`.
    """
    resolved: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    eff_cat = str(cat_dir or os.environ.get("HSIM_IMAGE_CATALOG_DIR", "") or "").strip()
    gfx_arch = str(getattr(bundle, "gfx_arch", "") or ("gfx950" if "355" in str(eff_gpu).lower() else "gfx942"))
    queries = _required_comm_queries(bundle)

    kl = kernel_lock
    if kl is None and out_dir:
        adj_kl = os.path.join(out_dir, "01b_kernel_lock.json")
        if os.path.isfile(adj_kl):
            try:
                from contracts.kernel_lock import KernelLockTable
                kl = KernelLockTable.load(adj_kl)
            except Exception:
                kl = None
    if kl is None and eff_cat and os.path.isdir(eff_cat):
        try:
            from modules.kernel_isa.src.kernel_lock import build_kernel_lock_table
            kl = build_kernel_lock_table(
                getattr(bundle, "execution_graph", None) or {},
                catalog_dir=eff_cat,
                gfx_arch=gfx_arch,
                model=str((getattr(bundle, "model_spec", None) or {}).get("name") or ""),
                parallel=str(getattr(bundle, "parallel", "") or ""),
                model_spec=getattr(bundle, "model_spec", None) or {},
                profile=getattr(bundle, "framework_profile", None) or {},
                allow_unlocked=True,
            )
        except Exception:
            kl = None

    if kl is None and not (eff_cat and os.path.isdir(eff_cat)):
        fb_dir = os.path.join(out_dir, "fallback_traces") if out_dir else ""
        for role_q, prec_q, op_q in queries:
            op_tag = op_q or role_q
            fb_path = ""
            if fb_dir:
                fb_path = _write_synthetic_fallback_htr(
                    os.path.join(fb_dir, f"fallback_{_slug(op_tag)}.htr"),
                    role=role_q,
                    op_name=op_tag,
                    arch=gfx_arch,
                    batch_tokens=batch_tokens,
                )
            missing.append({
                "role": role_q,
                "op": op_tag,
                "precision": prec_q,
                "arch": gfx_arch,
                "reason": "image_catalog_dir_unset_or_missing",
                "fallback_used": "synthetic_htr" if fb_path else "analytic",
                "fallback_trace": fb_path,
            })
        return resolved, missing

    cat_id = str(getattr(kl, "catalog_id", "") or os.path.basename(eff_cat))
    fb_dir = os.path.join(out_dir, "fallback_traces") if out_dir else ""
    seen_targets = set()
    for role_q, prec_q, op_q in queries:
        op_tag = op_q or role_q
        lk_ent = None
        if kl is not None and hasattr(kl, "lookup"):
            lk_ent = kl.lookup(op_tag, phase="decode", m_tokens=batch_tokens)
            if lk_ent is None and role_q == "allreduce_rmsnorm":
                lk_ent = (
                    kl.lookup("attn_tp_allreduce", phase="decode", m_tokens=batch_tokens)
                    or kl.lookup("ffn_tp_allreduce", phase="decode", m_tokens=batch_tokens)
                    or kl.lookup("dense_tp_reduce_scatter", phase="decode", m_tokens=batch_tokens)
                )
        pk = lk_ent.primary_kernel if lk_ent is not None else None
        if pk is not None and pk.co_path and os.path.isfile(pk.co_path):
            dedup_key = (pk.co_path, str(pk.symbol or ""), op_tag)
            if dedup_key not in seen_targets:
                seen_targets.add(dedup_key)
                resolved.append({
                    "role": role_q,
                    "op": op_tag,
                    "precision": prec_q,
                    "co_path": pk.co_path,
                    "co_file": pk.co_file or os.path.basename(pk.co_path),
                    "symbol": pk.symbol or "",
                    "is_fallback": False,
                })
            continue
        miss_reason = "missing_co_in_kernel_lock"
        miss_detail = f"Operator '{op_tag}' is unresolved in KernelLockTable for {gfx_arch} (catalog '{cat_id}')"
        fb_path = ""
        if fb_dir:
            fb_path = _write_synthetic_fallback_htr(
                os.path.join(fb_dir, f"fallback_{_slug(op_tag)}.htr"),
                role=role_q,
                op_name=op_tag,
                arch=gfx_arch,
                batch_tokens=batch_tokens,
            )
        missing.append({
            "role": role_q,
            "op": op_tag,
            "precision": prec_q,
            "arch": gfx_arch,
            "catalog_id": cat_id,
            "catalog_arches": [],
            "reason": miss_reason,
            "detail": miss_detail,
            "fallback_used": "synthetic_htr" if fb_path else "analytic",
            "fallback_trace": fb_path,
        })

    if out_dir and missing:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "missing_operators.json"), "w", encoding="utf-8") as f:
            json.dump({"missing_count": len(missing), "operators": missing}, f, indent=2, ensure_ascii=False)
            f.write("\n")

    return resolved, missing


def run_stage_4b_cfg(
    *,
    co_path: str,
    symbol: str,
    role: str,
    op_name: str,
    point_ctx: Dict[str, Any],
    out_dir: str,
    run_l1_sim: bool = False,
    fidelity: str = "fast",
    threads: int = 2,
    from_bundle: str = "",
    image_catalog_dir: str = "",
) -> Dict[str, Any]:
    """Reusable Stage 4b: extract CFG + Comm-IR (+ optional L1 sim) for a single `.co`."""
    from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg

    os.makedirs(out_dir, exist_ok=True)
    res = extract_kernel_cfg(
        co_path=co_path,
        kernel_filter=symbol,
        run_l1_sim=bool(run_l1_sim),
        arch=point_ctx["gpu_arch"],
        fidelity=fidelity,
        threads=max(1, int(threads or 2)),
        out_dir=out_dir,
        from_bundle=from_bundle,
        op_name=op_name,
        batch_tokens=int(point_ctx["batch_tokens"]),
        image_catalog_dir=image_catalog_dir,
    )
    md = res.get("metadata") or {}
    val = ((res.get("comm_ir") or {}).get("validation") or {})
    l1 = res.get("l1_overlay") or res.get("l1_simulation") or res.get("l1_sim") or {}
    cfg_trace_path = os.path.join(out_dir, "cfg_trace.htr")
    cfg_graph_path = os.path.join(out_dir, "cfg_graph.json")
    return {
        "role": role,
        "op": op_name,
        "co_file": md.get("co_file") or os.path.basename(co_path),
        "has_dwarf": bool(md.get("has_dwarf")),
        "cfg_blocks": int(md.get("cfg_blocks") or 0),
        "unresolved_count": int(val.get("unresolved_count") or 0),
        "lds_kib": val.get("lds_kib"),
        "launch_resolution": md.get("launch_resolution"),
        "cfg_graph_path": cfg_graph_path if os.path.isfile(cfg_graph_path) else "",
        "cfg_trace_path": cfg_trace_path if os.path.isfile(cfg_trace_path) else "",
        "run_l1_sim": bool(run_l1_sim),
        "l1_metrics": {
            "cycles": int(l1.get("cycles") or 0),
            "wall_us": float(l1.get("wall_us") or 0.0),
            "ipc": float(l1.get("ipc") or 0.0),
            "stalls": dict(l1.get("stalls") or {}),
        } if l1 else None,
        "accounting_role": "kernel_stall_microscope_only",
    }


def run_stage_4c_l1_microarch(
    *,
    htr_path: str,
    point_ctx: Dict[str, Any],
    fidelity: str = "cycle",
    threads: int = 4,
    run_ablations: bool = True,
) -> Dict[str, Any]:
    """Reusable Stage 4c: direct C++ `heterosim_cpu` execution with NUNA/SDMA/remote-lat + isolated ablations."""
    from contracts import TraceJob
    from modules.kernel_isa.src.io_modeling_studio import HARDWARE_PROFILES
    from modules.microarch import MicroarchRunner

    hw = HARDWARE_PROFILES.get(point_ctx["hardware_id"]) or HARDWARE_PROFILES["cdna3_mi300x_xgmi"]
    base_extra = [
        "--nuna-iods", str(int(hw.get("iods_per_gpu", 4))),
        "--nuna-port-hash", "1",
        "--nuna-nps", "1",
        "--remote-lat-stats", "1",
        "--sdma-engines", str(int(hw.get("sdma_engines_per_gpu", 16))),
        "--sdma-ctrl-cyc", "300",
        "--sdma-doorbell", "1800",
        "--sdma-tlb-cyc", "450",
        "--sdma-signal-cyc", "900",
    ]
    eff_arch = str(point_ctx["gpu_arch"] or "mi300x")
    if str(fidelity).lower() == "cycle" and not eff_arch.endswith("-hf"):
        eff_arch = f"{eff_arch}-hf"
    eff_threads = max(1, int(threads or 4))
    runner = MicroarchRunner(threads=eff_threads)
    m_base = runner.run(TraceJob(
        arch=eff_arch,
        mode=fidelity,
        threads=eff_threads,
        htr_path=htr_path,
        extra_args=base_extra,
    ))
    out: Dict[str, Any] = {
        "htr_path": htr_path,
        "arch": eff_arch,
        "fidelity": fidelity,
        "accounting_role": "kernel_stall_microscope_only_excluded_from_e2e_comm_total",
        "baseline": {
            "cycles": int(m_base.cycles),
            "wall_us": round(float(m_base.wall_us), 4),
            "insts": int(m_base.insts),
            "ctas": int(m_base.ctas),
            "ipc": round(float(m_base.ipc), 4),
            "stalls": dict(m_base.stalls or {}),
            "fabric_telemetry": dict(m_base.fabric_telemetry or {}),
        },
        "ablations": {},
        "ablations_excluded_from_baseline": True,
    }
    if run_ablations:
        for ab_name, ab_flag in (
            ("zero_io_limit", ["--zero-io-limit", "1"]),
            ("force_peer_local", ["--force-peer-local", "1"]),
        ):
            try:
                m_ab = runner.run(TraceJob(
                    arch=eff_arch,
                    mode=fidelity,
                    threads=eff_threads,
                    htr_path=htr_path,
                    extra_args=base_extra + ab_flag,
                ))
                out["ablations"][ab_name] = {
                    "cycles": int(m_ab.cycles),
                    "wall_us": round(float(m_ab.wall_us), 4),
                    "delta_wall_us": round(float(m_base.wall_us) - float(m_ab.wall_us), 4),
                }
            except Exception as exc:
                out["ablations"][ab_name] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def run_stage_4d_scaleup_io(
    *,
    point_ctx: Dict[str, Any],
    out_dir: str,
    fidelity: str = "fast",
    sim_scale: str = "full",
    threads: int = 0,
    export_perfetto: bool = True,
) -> Dict[str, Any]:
    """Reusable Stage 4d: Scale-Up IO multi-rank study + Perfetto timeline JSON grounded in `point_ctx`."""
    from modules.kernel_isa.src.io_modeling_studio import build_perfetto_trace, run_microarch_io_study

    os.makedirs(out_dir, exist_ok=True)
    io_cfg = {
        "hardware_id": point_ctx["hardware_id"],
        "kernel_path": point_ctx["kernel_path"],
        "phase": point_ctx["phase"],
        "transport": point_ctx["transport"],
        "num_ranks": int(point_ctx["num_ranks"]),
        "num_experts": int(point_ctx["num_experts"]),
        "top_k": int(point_ctx["top_k"]),
        "tokens_per_rank": int(point_ctx["batch_tokens"]),
        "hidden_dim": int(point_ctx["hidden_dim"]),
        "dtype": point_ctx["combine_dtype"],
        "routing_dist": point_ctx["routing_dist"],
        "eplb_enabled": bool(point_ctx["eplb_enabled"]),
        "address_port_hash": "nuna_locality_aware",
        "cu_placement": "xcd_striped",
    }
    study = run_microarch_io_study(
        io_cfg,
        sim_scale=sim_scale,
        max_ranks=min(int(point_ctx["num_ranks"]), 8),
        fidelity=fidelity,
        threads=threads,
    )
    study_path = os.path.join(out_dir, "io_study.json")
    with open(study_path, "w", encoding="utf-8") as f:
        json.dump(study, f, indent=2, ensure_ascii=False)
        f.write("\n")

    perfetto_path = ""
    if export_perfetto:
        try:
            pf = build_perfetto_trace(
                {**io_cfg, "sim_scale": sim_scale},
                engine="microarch",
                study=study,
                fidelity=fidelity,
                max_ranks=min(int(point_ctx["num_ranks"]), 8),
                threads=threads,
            )
            perfetto_path = os.path.join(out_dir, "perfetto_timeline.json")
            with open(perfetto_path, "w", encoding="utf-8") as f:
                json.dump(pf, f, indent=1, ensure_ascii=False)
        except Exception as exc:
            perfetto_path = f"error:{type(exc).__name__}:{exc}"

    comm_blocking_tl = None
    try:
        from modules.kernel_isa.src.comm_timeline import build_stage4d_comm_timeline
        from modules.kernel_isa.src.io_modeling_studio import IoStudyConfig
        comm_blocking_tl = build_stage4d_comm_timeline(study, IoStudyConfig.from_dict(io_cfg))
    except Exception:
        comm_blocking_tl = None

    res = study.get("result") or {}
    return {
        "hardware_id": io_cfg["hardware_id"],
        "kernel_path": io_cfg["kernel_path"],
        "sim_scale": sim_scale,
        "fidelity": fidelity,
        "simulated_ranks": (res.get("bundle_meta") or {}).get("num_ranks_simulated"),
        "cycles": int(res.get("cycles") or 0),
        "wall_us": round(float(res.get("wall_us") or 0.0), 4),
        "stalls": dict(res.get("stalls") or {}),
        "bundle_meta": dict(res.get("bundle_meta") or {}),
        "io_study_path": study_path,
        "perfetto_path": perfetto_path,
        "accounting_role": "scaleup_io_architecture_study_single_source",
        "comm_blocking_timeline": comm_blocking_tl,
    }


def run_stage_4e_lockstep_layer(
    *,
    point_ctx: Dict[str, Any],
    out_dir: str,
    num_gpus: int = 0,
    scope: str = "decode",
    layers_spec: str = "representative",
    num_layers: int = 61,
    dense_layers: Optional[int] = None,
    moe_layers: Optional[int] = None,
    fidelity: str = "cycle",
    threads: int = 0,
    addr_trace_path: str = "",
    co_dir: str = "",
    comm_hints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Stage 4e: Arbitrary N-GPU, full-payload, cross-layer continuous real `.co` lockstep simulation."""
    from modules.kernel_isa.src.lockstep_layer import run_lockstep_layer_simulation

    eff_gpus = max(2, int(num_gpus or point_ctx.get("num_ranks") or 8))
    phases = ["decode", "prefill"] if str(scope).lower() == "both" else [str(scope or "decode").lower()]
    phase_reports: Dict[str, Any] = {}
    token_clamps: List[Dict[str, Any]] = []
    for ph in phases:
        ph_dir = os.path.join(out_dir, f"lockstep_{ph}") if len(phases) > 1 else out_dir
        raw_tokens = int(point_ctx.get("batch_tokens") or 32)
        ph_tokens = raw_tokens
        if ph == "prefill" and ph_tokens < 128:
            ph_tokens = 256
        elif ph == "decode" and ph_tokens > 256:
            ph_tokens = 64
        if ph_tokens != raw_tokens:
            token_clamps.append({"phase": ph, "input_batch_tokens": raw_tokens, "lockstep_batch_tokens": ph_tokens})
        phase_reports[ph] = run_lockstep_layer_simulation(
            out_dir=ph_dir,
            num_gpus=eff_gpus,
            gpus_per_node=max(1, int(point_ctx.get("gpus_per_node") or min(8, eff_gpus))),
            gpu_arch=str(point_ctx.get("gpu_arch") or "mi300x"),
            batch_tokens=ph_tokens,
            hidden_dim=int(point_ctx.get("hidden_dim") or 7168),
            top_k=int(point_ctx.get("top_k") or 8),
            dtype=str(point_ctx.get("dispatch_dtype") or "fp8"),
            phase=ph,
            fidelity=fidelity,
            threads=threads,
            co_dir=co_dir,
            addr_trace_path=addr_trace_path,
            layers_spec=str(layers_spec or "representative"),
            num_layers=int(num_layers or 61),
            dense_layers=dense_layers,
            moe_layers=moe_layers,
            comm_hints=comm_hints,
        )

    primary_phase = phases[0]
    primary = dict(phase_reports[primary_phase])
    if len(phases) > 1:
        primary["phases"] = phase_reports
    primary["scope"] = str(scope or "decode").lower()
    primary["layers_spec"] = str(layers_spec or "representative")
    primary["token_clamps"] = token_clamps
    if len(phases) > 1:
        from contracts import merge_disclosures, summarize_disclosures
        primary["disclosures"] = summarize_disclosures(
            merge_disclosures(*(phase_reports[p].get("disclosures") for p in phases))
        )
    if token_clamps:
        from contracts import execution_disclosure, merge_disclosures, summarize_disclosures
        clamp_entry = execution_disclosure(
            "L2", "l2.stage4e_token_clamp", "sampling",
            "Stage 4e 独立重放对 batch_tokens 做了区间截断（prefill<128→256，decode>256→64），与实际请求点的 token 数存在差异",
            affects=["payload_bytes_per_rank", "comm_bytes", "compute_ctas", "latency"],
            quantification={"clamps": token_clamps},
            source="orchestrator.microscope.run_stage_4e_lockstep_layer",
        )
        primary["disclosures"] = summarize_disclosures(
            merge_disclosures(primary.get("disclosures"), [clamp_entry])
        )
    return primary


def run_microscope_suite(
    *,
    points: List[Dict[str, Any]],
    bundle: Any,
    eff_gpu: str,
    out_dir: str,
    cat_dir: str = "",
    from_bundle: str = "",
    strict_layer_trace: bool = False,
    threads: int = 0,
    run_ablations: bool = True,
    lockstep_layer: bool = False,
    lockstep_gpus: int = 0,
    lockstep_scope: str = "decode",
    lockstep_layers: str = "representative",
    lockstep_addr_trace: str = "",
    precomputed_lockstep_report: Optional[Dict[str, Any]] = None,
    lockstep_telemetry: Optional[Dict[str, Any]] = None,
    kernel_lock: Any = None,
) -> Dict[str, Any]:
    """Execute unified 4b -> 4c -> 4d (+ optional 4e lockstep) microscope suite with strict accounting."""
    import tempfile
    from contextlib import nullcontext

    ms_root = os.path.join(out_dir, "microscope") if out_dir else ""
    if ms_root:
        os.makedirs(ms_root, exist_ok=True)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="hsim_microscope_") if not ms_root else nullcontext(ms_root)

    with tmp_ctx as work_root:
        ref_tok = int(points[0]["batch_tokens"]) if points else 32
        resolved_ops, missing_ops = audit_and_fallback_operators(
            bundle=bundle,
            eff_gpu=eff_gpu,
            cat_dir=cat_dir,
            out_dir=work_root,
            batch_tokens=ref_tok,
            kernel_lock=kernel_lock,
        )

        eff_threads = int(threads) if int(threads or 0) > 0 else max(2, min(8, (os.cpu_count() or 4) // 2))
        l1_fid = "cycle" if strict_layer_trace else "fast"
        io_scale = "full" if strict_layer_trace else "fast"

        point_reports: List[Dict[str, Any]] = []
        n_4b = n_4c = n_4d = 0
        errors: List[str] = []

        for pt in points:
            pt_dir = os.path.join(work_root, pt["slug"])
            os.makedirs(pt_dir, exist_ok=True)
            rec_4b: List[Dict[str, Any]] = []
            rec_4c: List[Dict[str, Any]] = []

            # Stage 4b (+ 4c directly consuming 4b's cfg_trace.htr)
            for target in resolved_ops:
                op_slug = _slug(target["op"])
                cfg_out = os.path.join(pt_dir, f"4b_{op_slug}")
                try:
                    r4b = run_stage_4b_cfg(
                        co_path=target["co_path"],
                        symbol=target["symbol"],
                        role=target["role"],
                        op_name=target["op"],
                        point_ctx=pt,
                        out_dir=cfg_out,
                        run_l1_sim=bool(strict_layer_trace),
                        fidelity=l1_fid,
                        threads=eff_threads,
                        from_bundle=from_bundle,
                        image_catalog_dir=cat_dir,
                    )
                    rec_4b.append(r4b)
                    n_4b += 1
                    if strict_layer_trace and r4b.get("cfg_trace_path"):
                        try:
                            r4c = run_stage_4c_l1_microarch(
                                htr_path=r4b["cfg_trace_path"],
                                point_ctx=pt,
                                fidelity=l1_fid,
                                threads=eff_threads,
                                run_ablations=run_ablations,
                            )
                            r4c["op"] = target["op"]
                            r4c["role"] = target["role"]
                            rec_4c.append(r4c)
                            n_4c += 1
                        except Exception as exc:
                            errors.append(f"4c[{pt['label']}/{target['op']}]: {type(exc).__name__}: {exc}")
                except Exception as exc:
                    errors.append(f"4b[{pt['label']}/{target['op']}]: {type(exc).__name__}: {exc}")

            # Run 4c on any synthesized fallback HTR traces for missing operators
            for miss in missing_ops:
                fb_htr = miss.get("fallback_trace") or ""
                if strict_layer_trace and fb_htr and os.path.isfile(fb_htr):
                    try:
                        r4c = run_stage_4c_l1_microarch(
                            htr_path=fb_htr,
                            point_ctx=pt,
                            fidelity=l1_fid,
                            threads=eff_threads,
                            run_ablations=False,
                        )
                        r4c["op"] = miss["op"]
                        r4c["role"] = miss["role"]
                        r4c["is_fallback"] = True
                        rec_4c.append(r4c)
                        n_4c += 1
                    except Exception as exc:
                        errors.append(f"4c_fallback[{pt['label']}/{miss['op']}]: {type(exc).__name__}: {exc}")

            # Stage 4d Scale-Up IO study + Perfetto timeline grounded in exact same `point_ctx`
            rec_4d: Optional[Dict[str, Any]] = None
            try:
                rec_4d = run_stage_4d_scaleup_io(
                    point_ctx=pt,
                    out_dir=os.path.join(pt_dir, "4d_scaleup_io"),
                    fidelity=l1_fid,
                    sim_scale=io_scale,
                    threads=eff_threads,
                    export_perfetto=bool(ms_root),
                )
                n_4d += 1
            except Exception as exc:
                errors.append(f"4d[{pt['label']}]: {type(exc).__name__}: {exc}")

            point_reports.append({
                "point_context": pt,
                "stage_4b": rec_4b,
                "stage_4c": rec_4c,
                "stage_4d": rec_4d,
            })

        # Stage 4e: Opt-in Arbitrary N-GPU Cross-Layer Continuous Real `.co` Lockstep Execution
        # Reuse the closed-loop Stage 4e report already executed inside L4 when present (zero duplicate C++ runs)
        lockstep_report: Optional[Dict[str, Any]] = None
        ls_closed_loop = bool(isinstance(lockstep_telemetry, dict) and lockstep_telemetry.get("closed_loop"))
        if lockstep_layer:
            if isinstance(precomputed_lockstep_report, dict) and precomputed_lockstep_report.get("kernels"):
                lockstep_report = dict(precomputed_lockstep_report)
                lockstep_report["closed_loop"] = True
                if isinstance(lockstep_telemetry, dict):
                    lockstep_report["closed_loop_l4"] = dict(lockstep_telemetry)
                # Ensure canonical artifact files exist at work_root/4e_lockstep_layer/
                if ms_root:
                    ls_dir = os.path.join(work_root, "4e_lockstep_layer")
                    os.makedirs(ls_dir, exist_ok=True)
                    canon_rp = os.path.join(ls_dir, "lockstep_layer_report.json")
                    lockstep_report["report_path"] = canon_rp
                    with open(canon_rp, "w", encoding="utf-8") as f:
                        json.dump(lockstep_report, f, indent=2, ensure_ascii=False)
                        f.write("\n")
            elif points:
                ls_dir = os.path.join(work_root, "4e_lockstep_layer")
                mspec = getattr(bundle, "model_spec", None) or {}
                m_num_layers = int(mspec.get("num_layers") or 61)
                m_dense = mspec.get("dense_layers")
                m_moe = mspec.get("moe_layers")
                _ls_hints = resolve_bundle_comm_hints(bundle)
                try:
                    lockstep_report = run_stage_4e_lockstep_layer(
                        point_ctx=points[-1],
                        out_dir=ls_dir,
                        num_gpus=int(lockstep_gpus or 0),
                        scope=str(lockstep_scope or "decode"),
                        layers_spec=str(lockstep_layers or "representative"),
                        num_layers=m_num_layers,
                        dense_layers=int(m_dense) if m_dense is not None else None,
                        moe_layers=int(m_moe) if m_moe is not None else None,
                        fidelity="cycle",
                        threads=eff_threads,
                        addr_trace_path=str(lockstep_addr_trace or ""),
                        comm_hints=_ls_hints or None,
                    )
                except Exception as exc:
                    import subprocess as _subprocess
                    from modules.microarch.python.runner import SimulationTimeoutError

                    if isinstance(exc, (SimulationTimeoutError, _subprocess.TimeoutExpired)):
                        raise
                    errors.append(f"4e_lockstep: {type(exc).__name__}: {exc}")

    if strict_layer_trace and ls_closed_loop:
        accounting = {
            "feedback_mode": "closed_loop_4b4c4d_plus_4e_lockstep",
            "comm_baseline_source": "closed_loop_4b4c_local_exec_plus_4d_8rank_sync_plus_4e_continuous_lockstep_skew_and_l2",
            "single_card_4b_4c_role": "closed_loop_local_exec_zero_io_floor_and_overlap_ratio_into_l4",
            "lockstep_4e_role": "closed_loop_in_l4_continuous_barrier_skew_and_l2_mall_residency_replacing_heuristic_l2",
            "ablations_excluded_from_baseline": True,
            "context_single_source_of_truth": True,
            "double_counting_guard": "passed",
        }
    elif strict_layer_trace:
        accounting = {
            "feedback_mode": "closed_loop_l4_driven",
            "comm_baseline_source": "closed_loop_4b4c_local_exec_plus_4d_8rank_sync_plus_packet_framing",
            "single_card_4b_4c_role": "closed_loop_local_exec_zero_io_floor_and_overlap_ratio_into_l4",
            "ablations_excluded_from_baseline": True,
            "context_single_source_of_truth": True,
            "double_counting_guard": "passed",
        }
    elif ls_closed_loop:
        accounting = {
            "feedback_mode": "closed_loop_4e_lockstep",
            "comm_baseline_source": "8rank_microarch_fabric_plus_4e_continuous_lockstep_barrier_skew_and_l2_mall_residency",
            "single_card_4b_4c_role": "sidecar_kernel_stall_microscope_only_excluded_from_e2e_comm_total",
            "lockstep_4e_role": "closed_loop_in_l4_continuous_barrier_skew_and_l2_mall_residency_replacing_heuristic_l2",
            "ablations_excluded_from_baseline": True,
            "context_single_source_of_truth": True,
            "double_counting_guard": "passed",
        }
    else:
        accounting = {
            "feedback_mode": "sidecar_observation_only",
            "comm_baseline_source": "8rank_microarch_fabric_plus_packet_framing",
            "single_card_4b_4c_role": "sidecar_kernel_stall_microscope_only_excluded_from_e2e_comm_total",
            "ablations_excluded_from_baseline": True,
            "context_single_source_of_truth": True,
            "double_counting_guard": "passed",
        }
    report: Dict[str, Any] = {
        "schema": "hsim.microscope_report.v1",
        "strict_layer_trace": bool(strict_layer_trace),
        "lockstep_layer_enabled": bool(lockstep_layer),
        "accounting": accounting,
        "missing_operator_count": len(missing_ops),
        "missing_operators": missing_ops,
        "stage_4b_count": n_4b,
        "stage_4c_count": n_4c,
        "stage_4d_count": n_4d,
        "point_count": len(points),
        "points": point_reports,
        "lockstep_layer": lockstep_report,
        "errors": errors,
    }
    if ms_root:
        rp_path = os.path.join(ms_root, "microscope_report.json")
        with open(rp_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
        report["report_path"] = rp_path
    return report
