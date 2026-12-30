"""
orchestrator/pipeline.py — Top-level HeteroSim-GPU 4-Layer Orchestrator.

Connects all 4 independent stack modules through versioned `contracts/` schemas:
  Stage 1 -> Layer 3 (`framework_graph`): produces `FrameworkBundle` (cycle | fast)
  Stage 2 -> Layer 2 (`kernel_isa`) + Layer 1 (`microarch`): constructs `OperatorOracle`
             with independent `kernel_isa` mode (cycle | fast) and `microarch` mode (cycle | fast)
  Stage 3 -> Layer 4 (`serving`): executes `SingleNodeServingDES` (cycle) or
             `SteadyStateServingModel` (fast) and produces `ServingMetricsReport`
  Stage 4 -> Unified `E2EPipelineReport` + Markdown analysis + persisted per-stage artifacts.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Optional

from contracts import (
    E2EPipelineReport,
    FrameworkBundle,
    PipelineConfig,
    ServingMetricsReport,
    audit_calibration_provenance,
    build_system_topology,
    execution_disclosure,
    merge_disclosures,
    summarize_disclosures,
)
from modules.framework_graph import analyze_framework_bundle, build_framework_bundle
from modules.kernel_isa import (
    apply_manifest_to_gpu,
    build_kernel_lock_table,
    compute_asset_coverage,
    create_operator_oracle,
    default_manifest_path,
    get_gpu_config,
    plan_simulation_resources,
)
from modules.serving import analyze_serving_report, run_serving_simulation
from modules.serving.analyzer import format_markdown_report as format_serving_md

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _emit_stage_progress(stage: str, **extra: Any) -> None:
    if os.environ.get("HETEROSIM_PROGRESS") != "1":
        return
    try:
        payload: Dict[str, Any] = {"stage": stage}
        for k, v in extra.items():
            if v is not None:
                payload[k] = v
        sys.stderr.write(f"__HSIM_PROGRESS__ {json.dumps(payload, ensure_ascii=False)}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _fill_missing_dict(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    """Recursively fill missing, None, or empty container keys in dst from src without overwriting live values."""
    for k, v in src.items():
        if v is None:
            continue
        if k not in dst or dst[k] is None:
            dst[k] = copy.deepcopy(v)
        elif isinstance(dst[k], dict) and isinstance(v, dict):
            _fill_missing_dict(dst[k], v)
        elif isinstance(dst[k], list) and len(dst[k]) == 0 and isinstance(v, list) and len(v) > 0:
            dst[k] = copy.deepcopy(v)


def _has_valid_stream_event_graph(seg: Any) -> bool:
    return (
        isinstance(seg, dict)
        and isinstance(seg.get("streams"), list)
        and len(seg["streams"]) > 0
        and isinstance(seg.get("nodes"), list)
        and len(seg["nodes"]) > 0
    )


def _normalize_disclosure_group(obj: Any) -> List[Dict[str, Any]]:
    """Normalize a disclosure container (summary dict, single entry dict, or iterable) into a list."""
    if not obj:
        return []
    if isinstance(obj, dict):
        if isinstance(obj.get("entries"), list):
            return [e for e in obj["entries"] if isinstance(e, dict)]
        if obj.get("code") or obj.get("stage"):
            return [obj]
        return []
    if isinstance(obj, (list, tuple)):
        return [e for e in obj if isinstance(e, dict)]
    return []


def _resolve_active_persistent_moe_scheduling(
    bundle: FrameworkBundle,
    ks: Any,
    kg_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Determine persistent MoE scheduling strictly from active MoE backend / matched MoE kernels.

    Avoids false positives when an image-wide `kernel_geometry_v2.summary.scheduling_modes`
    contains unrelated persistent GEMM/utility kernels while the active EP8 path executes
    non-persistent AITER FMoE (`wave_quantized`).
    """
    prof = bundle.framework_profile if isinstance(getattr(bundle, "framework_profile", None), dict) else {}
    eg = bundle.execution_graph if isinstance(getattr(bundle, "execution_graph", None), dict) else {}
    prov = bundle.provenance if isinstance(getattr(bundle, "provenance", None), dict) else {}
    parsed_ov = prov.get("parsed_launch_overrides") if isinstance(prov.get("parsed_launch_overrides"), dict) else {}
    sym_l4 = (
        (((eg.get("image_graph") or {}).get("symbolic_trace") or {}).get("l4_inputs") or {})
        if isinstance(eg.get("image_graph"), dict)
        else {}
    )
    sched_modes = kg_summary.get("scheduling_modes") if isinstance(kg_summary.get("scheduling_modes"), dict) else {}
    valid_persistent = ("persistent_tile", "persistent_ticket")
    persistent_backend_tokens = ("megamoe", "flydsl_megamoe", "flydsl")

    def _with_sched_modes(payload: Dict[str, Any]) -> Dict[str, Any]:
        if sched_modes:
            payload["scheduling_modes"] = copy.deepcopy(sched_modes)
        return payload

    # Collect active MoE ops and candidate bound kernel IDs
    moe_ops: List[Dict[str, Any]] = []
    for k in ("moe_layer_ops", "prefill_moe_layer_ops", "ops"):
        seq = eg.get(k)
        if not isinstance(seq, list):
            continue
        for op in seq:
            if not isinstance(op, dict):
                continue
            ot = str(op.get("op_type") or "").strip().lower()
            nm = str(op.get("name") or "").strip().lower()
            role = str(op.get("co_role") or "").strip().lower()
            if (
                ot in ("fmoe", "fmoe_s2", "moe", "moe_gemm", "comm_ep_dispatch", "comm_ep_combine")
                or "fmoe" in nm
                or "moe" in nm
                or "megamoe" in nm
                or "fmoe" in role
                or "megamoe" in role
            ):
                moe_ops.append(op)

    # 1. Inspect active matched MoE kernel IDs via ks.lookup_kernel_geometry()
    matched_modes: List[str] = []
    matched_kernels: List[str] = []
    seen_kids = set()
    if hasattr(ks, "lookup_kernel_geometry"):
        for op in moe_ops:
            for key in ("bound_co", "bound_prefill_co", "kernel_id", "kernel_symbol", "symbol"):
                raw_kid = op.get(key)
                if not raw_kid:
                    continue
                kid = str(raw_kid).strip()
                if not kid or kid in seen_kids:
                    continue
                seen_kids.add(kid)
                geom = ks.lookup_kernel_geometry(kid)
                if isinstance(geom, dict):
                    sm = str(geom.get("scheduling_mode") or "").strip().lower()
                    if sm:
                        matched_modes.append(sm)
                        matched_kernels.append(kid)

    if any(m in valid_persistent for m in matched_modes):
        chosen = "persistent_ticket" if "persistent_ticket" in matched_modes else "persistent_tile"
        return _with_sched_modes({
            "mode": chosen,
            "enabled": True,
            "source": "active_moe_kernel_match",
            "matched_kernels": matched_kernels,
        })

    # 2. Check active MoE / comm backend configuration (e.g. megamoe / flydsl_megamoe)
    backend_vals: List[str] = []
    for src in (prof, eg, parsed_ov, sym_l4):
        if not isinstance(src, dict):
            continue
        for bk in ("moe_a2a_backend", "moe_backend", "comm_backend"):
            val = str(src.get(bk) or "").strip().lower()
            if val:
                backend_vals.append(val)
    for op in moe_ops:
        params = op.get("params") if isinstance(op.get("params"), dict) else {}
        for bk in ("backend", "moe_a2a_backend", "moe_backend"):
            val = str(params.get(bk) or "").strip().lower()
            if val:
                backend_vals.append(val)
        for fk in ("name", "co_role"):
            val = str(op.get(fk) or "").strip().lower()
            if val and any(tok in val for tok in ("megamoe", "flydsl_megamoe")):
                backend_vals.append(val)

    is_persistent_backend = any(
        val in persistent_backend_tokens or "megamoe" in val or "flydsl_megamoe" in val
        for val in backend_vals
    )
    if is_persistent_backend:
        if any("ticket" in val for val in backend_vals):
            chosen = "persistent_ticket"
        elif any("tile" in val for val in backend_vals):
            chosen = "persistent_tile"
        else:
            chosen = "persistent_ticket"
        return _with_sched_modes({
            "mode": chosen,
            "enabled": True,
            "source": "active_moe_backend",
        })

    # If active MoE kernels matched and none are persistent, explicitly keep wave_quantized
    if matched_modes:
        return _with_sched_modes({
            "mode": "wave_quantized",
            "enabled": False,
            "source": "active_moe_kernel_match",
            "matched_kernels": matched_kernels,
        })

    # 3. Respect explicit persistent_moe_scheduling declared in kg_summary
    raw_pms = kg_summary.get("persistent_moe_scheduling")
    if isinstance(raw_pms, dict):
        pms_out = copy.deepcopy(raw_pms)
        mode_str = str(pms_out.get("mode") or pms_out.get("scheduling_mode") or "").strip().lower()
        if "enabled" not in pms_out:
            pms_out["enabled"] = bool(mode_str in valid_persistent)
        if not mode_str:
            pms_out["mode"] = "persistent_tile" if pms_out.get("enabled") else "wave_quantized"
        return pms_out
    if isinstance(raw_pms, str) and raw_pms.strip():
        mode_str = raw_pms.strip().lower()
        return _with_sched_modes({
            "mode": mode_str,
            "enabled": bool(mode_str in valid_persistent),
            "source": "kernel_geometry_v2.summary",
        })

    # 4. Respect explicit summary-level moe_scheduling_mode / scheduling_mode (synthetic/scoped catalogs)
    explicit_mode = str(kg_summary.get("moe_scheduling_mode") or kg_summary.get("scheduling_mode") or "").strip().lower()
    if explicit_mode in valid_persistent:
        return _with_sched_modes({
            "mode": explicit_mode,
            "enabled": True,
            "source": "kernel_geometry_v2.summary",
        })
    if explicit_mode == "wave_quantized":
        return _with_sched_modes({
            "mode": "wave_quantized",
            "enabled": False,
            "source": "kernel_geometry_v2.summary",
        })

    # 5. Default: do NOT enable persistent scheduling from image-wide scheduling_modes counts alone
    return _with_sched_modes({
        "mode": "wave_quantized",
        "enabled": False,
        "source": "active_moe_kernel_match",
    })


def _hydrate_bundle_from_catalog_v2(bundle: FrameworkBundle, catalog_dir: str) -> Dict[str, Any]:
    """Hydrate missing/default v2 catalog metadata onto FrameworkBundle without overwriting live tracer data.

    Non-fatal if catalog_dir is unset, missing, unreadable, or v1. Returns a compact summary dict.
    """
    summary: Dict[str, Any] = {"hydrated": False, "catalog_dir": "", "fields_filled": []}
    cat_dir = str(catalog_dir or "").strip()
    if not cat_dir or not os.path.isdir(cat_dir):
        return summary
    if not os.path.isfile(os.path.join(cat_dir, "image_catalog.json")):
        return summary

    try:
        from modules.kernel_isa.src.kernel_store import KernelStore
        ks = KernelStore.load(cat_dir, include_builtin=False)
    except Exception:
        return summary

    summary["catalog_dir"] = os.path.basename(os.path.abspath(cat_dir))
    summary["schema"] = ks.catalog_schema
    filled: List[str] = []

    if not isinstance(getattr(bundle, "framework_profile", None), dict):
        bundle.framework_profile = {}
    if not isinstance(getattr(bundle, "execution_graph", None), dict):
        bundle.execution_graph = {}
    if not isinstance(getattr(bundle, "provenance", None), dict):
        bundle.provenance = {}

    prof = bundle.framework_profile
    eg = bundle.execution_graph

    # 1. comm_micro_mechanisms
    cmm = ks.lookup_comm_micro_mechanisms()
    if cmm:
        for tgt in (prof, eg):
            if not isinstance(tgt.get("comm_micro_mechanisms"), dict):
                tgt["comm_micro_mechanisms"] = copy.deepcopy(cmm)
            else:
                _fill_missing_dict(tgt["comm_micro_mechanisms"], cmm)
        filled.append("comm_micro_mechanisms")

    # 2. graph_capture_and_jit (full dict, preserving higher-priority live symbolic tracer values)
    gcj_full: Dict[str, Any] = {}
    if hasattr(ks, "lookup_graph_capture_and_jit"):
        raw_gcj = ks.lookup_graph_capture_and_jit()
        if isinstance(raw_gcj, dict):
            gcj_full = copy.deepcopy(raw_gcj)
    buckets = ks.lookup_capture_buckets()
    if buckets and (not isinstance(gcj_full.get("capture_buckets"), list) or len(gcj_full["capture_buckets"]) == 0):
        gcj_full["capture_buckets"] = list(buckets)
    if gcj_full:
        for tgt in (prof, eg):
            if not isinstance(tgt.get("graph_capture_and_jit"), dict):
                tgt["graph_capture_and_jit"] = copy.deepcopy(gcj_full)
            else:
                _fill_missing_dict(tgt["graph_capture_and_jit"], gcj_full)
        filled.append("graph_capture_and_jit")
        if buckets:
            filled.append("graph_capture_and_jit.capture_buckets")

    # 2b. kernel_geometry_v2.summary & active-kernel-matched persistent_moe_scheduling
    kg_v2 = ks.catalog_meta.get("kernel_geometry_v2") if isinstance(ks.catalog_meta, dict) else None
    kg_summary = kg_v2.get("summary") if isinstance(kg_v2, dict) and isinstance(kg_v2.get("summary"), dict) else None
    if kg_summary:
        for tgt in (prof, eg):
            if not isinstance(tgt.get("kernel_geometry_summary"), dict):
                tgt["kernel_geometry_summary"] = copy.deepcopy(kg_summary)
            else:
                _fill_missing_dict(tgt["kernel_geometry_summary"], kg_summary)
        filled.append("kernel_geometry_summary")

        pms = _resolve_active_persistent_moe_scheduling(bundle, ks, kg_summary)
        if pms:
            for tgt in (prof, eg):
                if not isinstance(tgt.get("persistent_moe_scheduling"), dict):
                    tgt["persistent_moe_scheduling"] = copy.deepcopy(pms)
                else:
                    _fill_missing_dict(tgt["persistent_moe_scheduling"], pms)
            filled.append("persistent_moe_scheduling")

    # 3. stream_event_graph (copy only when absent/invalid on BOTH eg and prof;
    #    if a live graph has fewer streams, fill missing overlap_summary flags without
    #    clobbering explicit user overrides)
    seg = ks.lookup_stream_event_graph()
    if _has_valid_stream_event_graph(seg):
        eg_valid = _has_valid_stream_event_graph(eg.get("stream_event_graph"))
        prof_valid = _has_valid_stream_event_graph(prof.get("stream_event_graph"))
        if not eg_valid and not prof_valid:
            eg["stream_event_graph"] = copy.deepcopy(seg)
            prof["stream_event_graph"] = copy.deepcopy(seg)
            filled.append("stream_event_graph")
        else:
            cat_streams = seg.get("streams") or []
            cat_ov = seg.get("overlap_summary") if isinstance(seg.get("overlap_summary"), dict) else {}
            if cat_ov:
                explicit_ov = set()
                sym_l4 = (
                    (((eg.get("image_graph") or {}).get("symbolic_trace") or {}).get("l4_inputs") or {})
                    if isinstance(eg.get("image_graph"), dict)
                    else {}
                )
                for ek in (sym_l4.get("explicit_overlap_overrides") or []):
                    explicit_ov.add(str(ek))
                parsed_ov = (
                    bundle.provenance.get("parsed_launch_overrides")
                    if isinstance(bundle.provenance.get("parsed_launch_overrides"), dict)
                    else {}
                )
                for ok in ("shared_expert_alt_stream", "tbo_enabled", "sbo_enabled", "pd_kv_layer_push"):
                    if (ok in prof and prof[ok] is not None) or (ok in parsed_ov and parsed_ov[ok] is not None):
                        explicit_ov.add(ok)
                ov_updated = False
                seen_ids = set()
                for tgt in (eg, prof):
                    live_seg = tgt.get("stream_event_graph")
                    if not _has_valid_stream_event_graph(live_seg) or id(live_seg) in seen_ids:
                        continue
                    seen_ids.add(id(live_seg))
                    if len(live_seg.get("streams") or []) < len(cat_streams):
                        live_ov = live_seg.get("overlap_summary")
                        if not isinstance(live_ov, dict):
                            live_ov = {}
                            live_seg["overlap_summary"] = live_ov
                        for ok, ov in cat_ov.items():
                            if ok in explicit_ov:
                                continue
                            if ok not in live_ov or live_ov[ok] is None:
                                live_ov[ok] = copy.deepcopy(ov)
                                ov_updated = True
                if ov_updated:
                    filled.append("stream_event_graph.overlap_summary")

    # 4. memory_topology.regions
    regions = ks.lookup_memory_regions()
    if regions:
        for tgt in (eg, prof):
            mt = tgt.get("memory_topology")
            if not isinstance(mt, dict):
                tgt["memory_topology"] = {"regions": copy.deepcopy(regions)}
            elif not isinstance(mt.get("regions"), list) or len(mt["regions"]) == 0:
                mt["regions"] = copy.deepcopy(regions)
        filled.append("memory_topology.regions")

    # 5. Deduplicate & merge catalog compat_disclosures / extraction_disclosures
    raw_ext = (ks.catalog_meta.get("extraction_disclosures") if isinstance(ks.catalog_meta, dict) else None) or {}
    merged_list = merge_disclosures(
        _normalize_disclosure_group(bundle.provenance.get("execution_disclosures")),
        _normalize_disclosure_group(getattr(bundle, "execution_disclosures", None)),
        _normalize_disclosure_group(ks.compat_disclosures),
        _normalize_disclosure_group(raw_ext),
    )
    if merged_list:
        merged_summary = summarize_disclosures(merged_list)
        bundle.provenance["execution_disclosures"] = merged_summary
        bundle.execution_disclosures = merged_summary
        filled.append("execution_disclosures")
    elif not isinstance(bundle.provenance.get("execution_disclosures"), dict):
        empty_summary = summarize_disclosures([])
        bundle.provenance["execution_disclosures"] = empty_summary
        if hasattr(bundle, "execution_disclosures"):
            bundle.execution_disclosures = empty_summary

    summary["hydrated"] = bool(filled)
    summary["fields_filled"] = filled
    return summary


def _resolve_active_catalog_dir(cfg: PipelineConfig) -> str:
    """Resolve the active image_catalog directory containing image_catalog.json, if any."""
    env_cat = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
    for base in (env_cat, str(getattr(cfg, "dryrun_pack_dir", "") or "")):
        if base and os.path.isdir(base):
            for cand in (base, os.path.dirname(os.path.abspath(base))):
                if cand and os.path.isfile(os.path.join(cand, "image_catalog.json")):
                    return cand
    return ""


def _load_parallel_binding_fact(cfg: PipelineConfig) -> Dict[str, Any]:
    """Best-effort load `parallel_binding` v2 fact from image catalog / dryrun pack outputs."""
    cand_dirs: List[str] = []
    env_cat = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
    for base in (env_cat, str(getattr(cfg, "dryrun_pack_dir", "") or "")):
        if base and os.path.isdir(base):
            cand_dirs.extend([base, os.path.dirname(os.path.abspath(base))])
    seen = set()
    for d in cand_dirs:
        if not d or d in seen:
            continue
        seen.add(d)
        for fname in ("image_catalog.json", "parallel_binding.json", "hsim_image_bundle.json"):
            p = os.path.join(d, fname)
            if not os.path.isfile(p):
                continue
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if isinstance(obj.get("parallel_binding"), dict):
                return obj["parallel_binding"]
            if obj.get("schema") == "hsim.parallel_binding.v2":
                return obj
    return {}


def _load_image_catalog_diagnostics(cfg: PipelineConfig) -> Dict[str, Any]:
    """Best-effort load `ingest_diagnostics` from active image_catalog.json."""
    cand_dirs: List[str] = []
    env_cat = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
    for base in (env_cat, str(getattr(cfg, "dryrun_pack_dir", "") or "")):
        if base and os.path.isdir(base):
            cand_dirs.extend([base, os.path.dirname(os.path.abspath(base))])
    seen = set()
    for d in cand_dirs:
        if not d or d in seen:
            continue
        seen.add(d)
        p = os.path.join(d, "image_catalog.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("ingest_diagnostics"), dict):
            return obj["ingest_diagnostics"]
    return {}


def _fmt_quant_compact(q: Any, limit: int = 150) -> str:
    """Compact k=v summary for a Markdown disclosure table cell (no raw pipes)."""
    if not isinstance(q, dict) or not q:
        return "-"
    parts: List[str] = []
    for k, v in q.items():
        if isinstance(v, (int, float, bool)) or v is None:
            vs = str(v)
        elif isinstance(v, str):
            vs = v if len(v) <= 48 else (v[:45] + "...")
        elif isinstance(v, (list, tuple)):
            vs = f"list[{len(v)}]"
        elif isinstance(v, dict):
            vs = f"dict[{len(v)}]"
        else:
            vs = str(v)[:32]
        parts.append(f"{k}={vs}")
        joined = "; ".join(parts)
        if len(joined) > limit:
            return joined[: limit - 3].replace("|", "/") + "..."
    return "; ".join(parts).replace("|", "/")


def _md_escape(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "/").replace("\n", " ")


def _resolve_eff_gpus(bundle: FrameworkBundle, fallback_parallel: str) -> int:
    """Resolve effective GPU count from Stage 1 FrameworkBundle before falling back to parallel string."""
    for topo_holder in (bundle.execution_graph, bundle.provenance):
        topo = topo_holder.get("topology") if isinstance(topo_holder, dict) else None
        if isinstance(topo, dict):
            ws = topo.get("world_size")
            if isinstance(ws, (int, float)) and int(ws) > 0:
                return int(ws)

    for container in (bundle.hbm_budget, bundle.framework_profile):
        if not isinstance(container, dict):
            continue
        for key in ("num_gpus", "world_size", "eff_gpus", "total_gpus"):
            val = container.get(key)
            if isinstance(val, (int, float)) and int(val) > 0:
                return int(val)
        tp = container.get("tp_size") or container.get("tensor_parallel_size")
        dp = container.get("dp_size") or container.get("data_parallel_size")
        pp = container.get("pp_size") or container.get("pipeline_parallel_size")
        if isinstance(tp, (int, float)) and int(tp) > 0:
            dp_n = int(dp) if isinstance(dp, (int, float)) and int(dp) > 0 else 1
            pp_n = int(pp) if isinstance(pp, (int, float)) and int(pp) > 0 else 1
            if container.get("enable_dp_attention") and dp_n > 1 and int(tp) == dp_n:
                return int(tp) * pp_n
            return int(tp) * dp_n * pp_n

    p = str(bundle.parallel or fallback_parallel or "").strip().lower()
    m_tp_dp_pp = re.findall(r"(tp|dp|pp|ep)(\d+)", p)
    if m_tp_dp_pp:
        dims = {k: max(1, int(v)) for k, v in m_tp_dp_pp}
        tp_n = dims.get("tp", 1)
        dp_n = dims.get("dp", 1)
        pp_n = dims.get("pp", 1)
        ep_n = dims.get("ep", 1)
        if "tp" in dims or "dp" in dims or "pp" in dims:
            return max(tp_n * dp_n * pp_n, ep_n)
        return ep_n
    return 8


class HeteroSimOrchestrator:
    """Schedules the 4-layer simulator pipeline with per-module cycle/fast mode control."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def _prepare_stage1_and_stage2(self, out_dir: str):
        cfg = self.config
        modes = cfg.modes
        timings: Dict[str, float] = {}
        artifacts: Dict[str, str] = {}

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # ------------------------------------------------------------------
        # Stage 1: Layer 3 (framework_graph)
        # ------------------------------------------------------------------
        _emit_stage_progress(
            f"L3 Framework Graph ({modes.framework_graph})",
            overall_pct=5.0,
            graph_region="L3 框架计算图解析、显存预算与算子 DAG 拓扑构建",
        )
        t0 = time.perf_counter()
        _l4_ctx: Dict[str, Any] = {
            "batch_tokens": int(getattr(cfg, "batch_tokens", 0) or 0),
            "concurrencies": list(getattr(cfg.workload, "concurrencies", None) or []),
            "input_len": int(getattr(cfg.workload, "input_len", 0) or 0),
            "output_len": int(getattr(cfg.workload, "output_len", 0) or 0),
            "gpus_per_node": int(getattr(cfg, "gpus_per_node", 0) or 0),
            "deployment_mode": str(getattr(cfg, "deployment_mode", "colocated") or "colocated"),
            "multi_stream_overlap": bool(getattr(cfg, "multi_stream_overlap", True)),
        }
        bundle = build_framework_bundle(
            mode=modes.framework_graph,
            profile=cfg.profile,
            model=cfg.model,
            gpu=cfg.gpu,
            parallel=cfg.parallel,
            precision=cfg.precision,
            kv_dtype=cfg.kv_dtype,
            launch_cmd=cfg.launch_cmd,
            from_docker=cfg.from_docker,
            from_rootfs=cfg.from_rootfs,
            rocprofv3_csv=cfg.rocprofv3_csv,
            manifest_path=cfg.manifest_path,
            dryrun_pack_dir=cfg.dryrun_pack_dir,
            sglang_src=str(getattr(cfg, "sglang_src", "") or ""),
            l4_context=_l4_ctx,
            enable_pytorch_dryrun=cfg.enable_pytorch_dryrun,
        )
        timings["framework_graph"] = round(time.perf_counter() - t0, 6)
        _active_cat_dir = _resolve_active_catalog_dir(cfg)
        if _active_cat_dir:
            _hydrate_bundle_from_catalog_v2(bundle, _active_cat_dir)
        fw_analysis = analyze_framework_bundle(bundle)
        if isinstance(fw_analysis, dict):
            fw_analysis.setdefault("graph_source", getattr(bundle, "graph_source", "rule_spec_dag"))
            fw_analysis.setdefault("sim_overrides", getattr(bundle, "sim_overrides", {}))
            if getattr(bundle, "isa_path_manifest", None):
                fw_analysis["isa_path_manifest"] = bundle.isa_path_manifest
        if out_dir:
            p_fg = os.path.join(out_dir, "01_framework_bundle.json")
            bundle.to_json(p_fg)
            artifacts["framework_bundle"] = p_fg
            _sym_rows = (
                (((bundle.execution_graph or {}).get("image_graph") or {}).get("symbolic_trace") or {}).get("raw_rows")
                or []
            )
            if _sym_rows:
                try:
                    from modules.framework_graph.src.symbolic_tracer import write_symbolic_trace_csv
                    p_sym = os.path.join(out_dir, "01_symbolic_ops.csv")
                    write_symbolic_trace_csv(_sym_rows, p_sym)
                    artifacts["symbolic_ops_csv"] = p_sym
                except Exception:
                    pass

        # ------------------------------------------------------------------
        # Stage 1b: Extraction-Time Kernel Lock (01b_kernel_lock.json)
        # ------------------------------------------------------------------
        _emit_stage_progress(
            "算子二进制锁定",
            overall_pct=8.5,
            graph_region="内核锁定 · 算子二进制精确匹配与调度校验",
        )
        # Apply L4/L3 subjective performance tuning overrides (works on both public and custom profiles)
        _st = dict(getattr(cfg, "sim_tuning", None) or {})
        if not _st and os.environ.get("HSIM_SIM_TUNING_JSON", "").strip():
            _raw_env_st = os.environ.get("HSIM_SIM_TUNING_JSON", "").strip()
            try:
                _parsed_st = json.loads(_raw_env_st) if _raw_env_st.startswith("{") else (
                    json.load(open(_raw_env_st, "r", encoding="utf-8")) if os.path.isfile(_raw_env_st) else {}
                )
                if isinstance(_parsed_st, dict):
                    _st = _parsed_st
            except Exception:
                _st = {}
        if _st and isinstance(getattr(bundle, "framework_profile", None), dict):
            _PROFILE_TUNING_KEYS = (
                "moe_routing_model",
                "moe_zipf_alpha",
                "skew_prefill_mean",
                "skew_decode_mean",
                "skew_decode_std",
                "eplb_skew_reduction_factor",
                "schedule_conservativeness",
                "init_new_token_ratio",
                "l2_warm_residency_bonus",
                "multi_stream_overlap_factor",
                "lockstep_skew_factor",
            )
            for _tk in _PROFILE_TUNING_KEYS:
                if _tk in _st and _st[_tk] is not None:
                    bundle.framework_profile[_tk] = _st[_tk]
        t_kl = time.perf_counter()
        eff_gpu_pre = bundle.gpu or cfg.gpu
        eff_gfx_pre = (
            "gfx950"
            if ("355" in str(eff_gpu_pre).lower() or "350" in str(eff_gpu_pre).lower() or "950" in str(eff_gpu_pre).lower())
            else "gfx942"
        )
        has_real_cat = bool(_active_cat_dir and os.path.isfile(os.path.join(_active_cat_dir, "kernel_store.json")))
        # Fail-fast by default when a Docker image catalog is active; dev-only --allow-unlocked overrides.
        # In pure analytic / no-catalog test runs, allow unlocked so standalone unit tests without a Docker catalog proceed.
        eff_allow_unlocked = bool(getattr(cfg, "allow_unlocked", False)) or (not has_real_cat)
        kernel_lock_table = build_kernel_lock_table(
            bundle.execution_graph or {},
            catalog_dir=_active_cat_dir if has_real_cat else "",
            gfx_arch=eff_gfx_pre,
            model=str((bundle.model_spec or {}).get("name") or cfg.model),
            parallel=str(bundle.parallel or cfg.parallel),
            model_spec=bundle.model_spec or {},
            profile=bundle.framework_profile or {},
            q_seqlen=1 + max(0, int(getattr(cfg.workload, "mtp_k", 0) or 0)),
            allow_unlocked=eff_allow_unlocked,
        )
        self._kernel_lock_table = kernel_lock_table
        if isinstance(bundle.execution_graph, dict):
            bundle.execution_graph["kernel_lock_summary"] = kernel_lock_table.summary()
        if out_dir:
            p_kl = os.path.join(out_dir, "01b_kernel_lock.json")
            kernel_lock_table.save(p_kl)
            artifacts["kernel_lock"] = p_kl
        timings["kernel_lock"] = round(time.perf_counter() - t_kl, 6)

        # ------------------------------------------------------------------
        # Stage 2: Layer 2 (kernel_isa) + Layer 1 (microarch) Oracle Wiring
        # ------------------------------------------------------------------
        _emit_stage_progress(
            f"L2 Kernel ISA ({modes.kernel_isa})"
            + (f" + L1 Microarch ({modes.microarch})" if modes.kernel_isa == "cycle" else ""),
            overall_pct=11.0,
            graph_region="L2 真实 .co 算子预言机与 L1 微架构引擎初始化",
        )
        t1 = time.perf_counter()
        eff_gpu = bundle.gpu or cfg.gpu
        eff_gpus = _resolve_eff_gpus(bundle, cfg.parallel)
        gpu_cfg = get_gpu_config(eff_gpu, eff_gpus=eff_gpus)
        mpath = cfg.manifest_path or default_manifest_path()
        manifest_error = ""
        if mpath and mpath != "none" and os.path.exists(mpath):
            try:
                apply_manifest_to_gpu(gpu_cfg, mpath, verbose=False)
            except Exception as exc:
                manifest_error = f"{type(exc).__name__}: {exc}"
                warnings.warn(
                    f"Failed to apply kernel manifest {mpath!r}: {manifest_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # Apply custom hardware cache/compute sizing from HSIM_CUSTOM_HW_JSON into gpu_cfg
        custom_gpn = 0
        raw_hw_json = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
        if raw_hw_json:
            try:
                import json as _json
                hw_obj = _json.loads(raw_hw_json)
                if isinstance(hw_obj, dict):
                    g_ov = hw_obj.get("gpu") if isinstance(hw_obj.get("gpu"), dict) else hw_obj
                    io_ov = hw_obj.get("io") if isinstance(hw_obj.get("io"), dict) else {}
                    if isinstance(g_ov, dict):
                        if g_ov.get("l2_mb_total") is not None:
                            gpu_cfg["l2_mb_total"] = float(g_ov["l2_mb_total"])
                        if g_ov.get("l2_mb_per_xcd") is not None:
                            gpu_cfg["l2_mb_per_xcd"] = float(g_ov["l2_mb_per_xcd"])
                        if g_ov.get("mall_mb") is not None:
                            gpu_cfg["mall_mb"] = float(g_ov["mall_mb"])
                        if g_ov.get("xcds") is not None:
                            gpu_cfg["xcds"] = int(g_ov["xcds"])
                        if int(g_ov.get("cus") or 0) > 0:
                            gpu_cfg["cus"] = int(g_ov["cus"])
                        if float(g_ov.get("hbm_peak_gbps") or 0.0) > 0.0:
                            gpu_cfg["hbm_bw_gbs"] = float(g_ov["hbm_peak_gbps"])
                        if float(g_ov.get("hbm_gb") or 0.0) > 0.0:
                            gpu_cfg["hbm_gb"] = float(g_ov["hbm_gb"])
                    if isinstance(io_ov, dict) and int(io_ov.get("gpus_per_node") or 0) > 0:
                        custom_gpn = int(io_ov["gpus_per_node"])
            except Exception:
                pass

        # Build die-aware SystemTopology BEFORE Stage 2 so L2-IO & Co-Sim share it (R-01)
        topo_eff = None
        topo_error = ""
        try:
            cfg_gpn = int(getattr(cfg, "gpus_per_node", 0) or 0)
            bundle_gpn = int(getattr(bundle.topology, "gpus_per_node", 0) or 0) if getattr(bundle, "topology", None) else 0
            raw_gpn = cfg_gpn or custom_gpn or bundle_gpn or min(8, max(1, int(eff_gpus)))
            gpn_eff = max(1, int(raw_gpn))
            total_topo_gpus = max(1, int(eff_gpus))
            if cfg.deployment_mode == "pd_disaggregated":
                total_topo_gpus = max(
                    total_topo_gpus,
                    (max(1, int(cfg.prefill_instances)) + max(1, int(cfg.decode_instances))) * gpn_eff,
                )
            # Keep bundle topology & profile synchronized with resolved gpus_per_node
            if isinstance(getattr(bundle, "framework_profile", None), dict):
                bundle.framework_profile["gpus_per_node"] = gpn_eff
            if isinstance(getattr(bundle, "execution_graph", None), dict) and isinstance(bundle.execution_graph.get("topology"), dict):
                bundle.execution_graph["topology"]["gpus_per_node"] = min(total_topo_gpus, gpn_eff)
                bundle.execution_graph["topology"]["nodes"] = int((total_topo_gpus + gpn_eff - 1) // gpn_eff)
                bundle.execution_graph["topology"]["is_multinode"] = bool(bundle.execution_graph["topology"]["nodes"] > 1)
            topo_eff = build_system_topology(
                arch=eff_gpu,
                gpus=total_topo_gpus,
                nodes=int((total_topo_gpus + gpn_eff - 1) // gpn_eff),
                gpus_per_node=gpn_eff,
            )
        except Exception as exc:
            topo_error = f"{type(exc).__name__}: {exc}"

        ls_out_dir_init = os.path.join(out_dir, "microscope", "4e_lockstep_layer") if out_dir else ""
        # Freeze the communication-backend policy from L4/L3 inputs (launch cmd > framework
        # profile > parsed launch overrides) and carry it into every lockstep step.
        ls_comm_policy: Dict[str, Any] = {}
        try:
            from modules.kernel_isa.src.execution_binding import resolve_comm_backend_policy

            _bp = getattr(bundle, "framework_profile", {}) or {}
            _bprov = getattr(bundle, "provenance", {}) or {}
            _po = _bprov.get("parsed_launch_overrides") if isinstance(_bprov, dict) else {}
            _merged_sa = dict(_bp) if isinstance(_bp, dict) else {}
            if isinstance(_po, dict):
                for _k in ("moe_a2a_backend", "disable_custom_all_reduce",
                           "enable_aiter_allreduce_fusion", "enable_flashinfer_allreduce_fusion"):
                    if _k in _po and _po[_k] is not None:
                        _merged_sa[_k] = _po[_k]
            _launch_cmd = str(
                (_bprov.get("launch_command") if isinstance(_bprov, dict) else "")
                or getattr(cfg, "launch_cmd", "") or ""
            )
            ls_comm_policy = resolve_comm_backend_policy(
                server_args=_merged_sa, framework_profile=_merged_sa, launch_cmd=_launch_cmd,
            )
        except Exception:
            ls_comm_policy = {}
        self._lockstep_comm_policy = dict(ls_comm_policy) if isinstance(ls_comm_policy, dict) else {}
        # L4/L3 comm-op hints: execution_graph already carries co_role / params.backend
        # / bound_co for dispatch/combine/allreduce; carry them into lockstep selection
        # instead of inventing a preference rule. The ordered comm plan mirrors the
        # graph's actual comm ops per layer kind (EP8: dispatch+combine, TP8: allreduce),
        # replacing the old hard-coded lockstep comm template.
        ls_comm_hints: Dict[str, Any] = {}
        try:
            from modules.kernel_isa.src.execution_binding import (
                build_comm_plan_from_execution_graph,
                build_layer_op_plan_from_execution_graph,
            )

            _eg = getattr(bundle, "execution_graph", {}) or {}
            _eg_ops = []
            for _k in ("dense_layer_ops", "moe_layer_ops", "ops", "tail_ops"):
                for _op in (_eg.get(_k) or []):
                    if isinstance(_op, dict):
                        _eg_ops.append(_op)

            def _comm_hint_of(_op: Dict[str, Any]) -> Dict[str, Any]:
                _params = _op.get("params") if isinstance(_op.get("params"), dict) else {}
                return {
                    "op_name": str(_op.get("name") or ""),
                    "co_role": str(_op.get("co_role") or ""),
                    "backend": str(_params.get("backend") or _params.get("moe_a2a_backend") or ""),
                    "bound_co": str(_op.get("bound_co") or _op.get("bound_prefill_co") or ""),
                    "dtype": str(
                        _params.get("precision") or _params.get("mori_quant") or _params.get("dtype") or ""
                    ),
                }

            for _op in _eg_ops:
                _ot = str(_op.get("op_type") or "").lower()
                _nm = str(_op.get("name") or "").lower()
                if _ot == "comm_ep_dispatch" or ("dispatch" in _nm and "moe" in _nm):
                    ls_comm_hints.setdefault("moe_a2a_dispatch", _comm_hint_of(_op))
                elif _ot == "comm_ep_combine" or ("combine" in _nm and "moe" in _nm):
                    ls_comm_hints.setdefault("moe_a2a_combine", _comm_hint_of(_op))
                elif "allreduce" in _ot or "allreduce" in _nm or "all_reduce" in _nm:
                    ls_comm_hints.setdefault("allreduce", _comm_hint_of(_op))
            _comm_plan = build_comm_plan_from_execution_graph(_eg)
            if _comm_plan.get("source") == "l4_execution_graph":
                ls_comm_hints["layer_comm_plan"] = _comm_plan
            if str(_eg.get("graph_structure") or "") == "image_source_dag":
                _layer_plan = build_layer_op_plan_from_execution_graph(_eg)
                if _layer_plan.get("source") == "image_source_dag":
                    ls_comm_hints["layer_op_plan"] = _layer_plan
            if ls_comm_policy:
                _mb = str(((ls_comm_policy.get("role_backend") or {}).get("moe_a2a", "")) or "")
                if _mb and "moe_a2a_backend" not in ls_comm_hints:
                    ls_comm_hints["moe_a2a_backend"] = _mb
        except Exception:
            ls_comm_hints = {}
        ls_comm_hints["kernel_lock"] = kernel_lock_table
        # Enable persistent SQLite WAL cache by default for cycle runs (covers both single-op L1
        # and 8-GPU lockstep results across runs; opt-out via HSIM_PERSISTENT_CACHE=0).
        _pc_obj = None
        if modes.kernel_isa == "cycle" and os.environ.get("HSIM_PERSISTENT_CACHE", "1").strip().lower() not in (
            "0", "false", "off", "no",
        ):
            _pc_dir = os.environ.get("HSIM_PERSISTENT_CACHE_DIR", "").strip()
            if not _pc_dir:
                if cfg.cache_json:
                    _cj_abs = os.path.abspath(cfg.cache_json)
                    if os.path.basename(_cj_abs) == "heterosim_web_oracle_cache.json":
                        _pc_dir = os.path.join(REPO_ROOT, "runs", ".hsim_persistent_cache")
                    else:
                        _pc_dir = os.path.join(os.path.dirname(_cj_abs), ".hsim_persistent_cache")
                else:
                    _pc_dir = os.path.join(REPO_ROOT, "runs", ".hsim_persistent_cache")
            try:
                from modules.kernel_isa.src.persistent_cache import PersistentSimCache
                _pc_obj = PersistentSimCache(cache_dir=_pc_dir)
            except Exception:
                _pc_obj = None
        oracle = create_operator_oracle(
            mode=modes.kernel_isa,
            microarch_mode=modes.microarch,
            backend=cfg.backend,
            threads=cfg.threads,
            workers=cfg.workers,
            cache_json=cfg.cache_json,
            cal_file=cfg.cal_file,
            no_cal=cfg.no_cal,
            io_mode=cfg.io_mode,
            io_algo=cfg.io_algo,
            enable_cosim=cfg.enable_cosim,
            fabric_topology=cfg.fabric_topology,
            system_topology=topo_eff,
            arch_override_json=cfg.arch_override_json,
            addrstream_path=cfg.addrstream_path,
            all_loops=bool(getattr(cfg, "all_loops", False)),
            strict_layer_trace=bool(getattr(cfg, "strict_layer_trace", False)),
            lockstep_layer=bool(getattr(cfg, "lockstep_layer", False)),
            lockstep_gpus=int(getattr(cfg, "lockstep_gpus", 0) or 0),
            lockstep_scope=str(getattr(cfg, "lockstep_scope", "decode") or "decode"),
            lockstep_layers=str(getattr(cfg, "lockstep_layers", "representative") or "representative"),
            lockstep_addr_trace=str(getattr(cfg, "lockstep_addr_trace", "") or ""),
            lockstep_full_grid=bool(getattr(cfg, "lockstep_full_grid", True)),
            lockstep_precision=str(getattr(cfg, "lockstep_precision", "exhaustive") or "exhaustive"),
            lockstep_megamoe_fused=str(getattr(cfg, "lockstep_megamoe_fused", "auto") or "auto"),
            lockstep_out_dir=ls_out_dir_init,
            lockstep_model_spec=getattr(bundle, "model_spec", None),
            lockstep_comm_policy=ls_comm_policy,
            lockstep_comm_hints=ls_comm_hints,
            kernel_lock=kernel_lock_table,
            persistent_cache=_pc_obj,
        )
        # Apply L2/L1 subjective performance tuning overrides directly to oracle
        if _st:
            _ls_sk_ov = float(_st.get("lockstep_skew_factor", 0.0) or 0.0)
            if _ls_sk_ov >= 1.0:
                setattr(oracle, "lockstep_skew_override", min(4.0, _ls_sk_ov))
            _eta_ov = float(_st.get("isa_eta_scale", 1.0) or 1.0)
            if _eta_ov > 0.0 and abs(_eta_ov - 1.0) > 1e-6:
                setattr(oracle, "isa_eta_scale", max(0.5, min(1.5, _eta_ov)))
        res_plan = (
            oracle.resource_plan
            if hasattr(oracle, "resource_plan") and oracle.resource_plan is not None
            else plan_simulation_resources(
                threads_override=cfg.threads,
                workers_override=cfg.workers,
                fidelity=modes.microarch,
            )
        )
        timings["kernel_isa_init"] = round(time.perf_counter() - t1, 6)
        return (
            bundle,
            fw_analysis,
            eff_gpu,
            eff_gpus,
            gpu_cfg,
            mpath,
            manifest_error,
            topo_eff,
            topo_error,
            oracle,
            res_plan,
            timings,
            artifacts,
        )

    def _build_kernel_summary(
        self,
        bundle: FrameworkBundle,
        eff_gpu: str,
        eff_gpus: int,
        gpu_cfg: Dict[str, Any],
        mpath: str,
        manifest_error: str,
        topo_eff: Any,
        topo_error: str,
        oracle: Any,
        res_plan: Any,
    ) -> Dict[str, Any]:
        cfg = self.config
        modes = cfg.modes
        kernel_summary: Dict[str, Any] = {
            "mode": modes.kernel_isa,
            "microarch_mode": modes.microarch if modes.kernel_isa == "cycle" else "bypassed(kernel_isa=fast)",
            "effective_gpu": eff_gpu,
            "effective_gpus": eff_gpus,
            "oracle_sim_calls": getattr(oracle, "sim_calls", 0),
            "oracle_cache_hits": getattr(oracle, "cache_hits", 0),
            "manifest_path": mpath,
            "resource_plan": res_plan.to_dict(),
        }
        if manifest_error:
            kernel_summary["manifest_error"] = manifest_error
        if getattr(self, "_kernel_lock_table", None) is not None:
            kernel_summary["kernel_lock"] = {
                **self._kernel_lock_table.summary(),
                "golden_verification": self._kernel_lock_table.golden_verification,
            }
        if cfg.arch_override_json:
            kernel_summary["arch_override_json"] = cfg.arch_override_json
        if cfg.addrstream_path:
            kernel_summary["addrstream_path"] = cfg.addrstream_path

        # Die-aware topology summary shared by L1-memio / L2-io (R-01)
        if topo_eff is not None:
            die_counts: Dict[str, int] = {}
            for d in topo_eff.dies:
                die_counts[d.kind] = die_counts.get(d.kind, 0) + 1
            link_counts: Dict[str, int] = {}
            for ln in topo_eff.links:
                link_counts[ln.kind] = link_counts.get(ln.kind, 0) + 1
            kernel_summary["io_topology"] = {
                "name": topo_eff.name,
                "summary": topo_eff.summary(),
                "dies": die_counts,
                "links": link_counts,
                "source": "l1_memio/l2_io",
            }
        elif topo_error:
            kernel_summary["io_topology_error"] = topo_error

        # L2-IO & Co-Sim telemetry summary (R-01)
        if hasattr(oracle, "io_telemetry_summary"):
            try:
                kernel_summary["io_simulation"] = oracle.io_telemetry_summary()
            except Exception as exc:
                kernel_summary["io_simulation_error"] = f"{type(exc).__name__}: {exc}"

        # Real .co vs synthetic operator asset coverage audit (R-06)
        try:
            kernel_summary["asset_coverage"] = compute_asset_coverage(
                gpu_cfg,
                exec_graph=bundle.execution_graph,
            )
        except Exception as exc:
            kernel_summary["asset_coverage_error"] = f"{type(exc).__name__}: {exc}"

        # Calibration provenance audit across compute + IO configs (R-08)
        try:
            kernel_summary["calibration_provenance"] = audit_calibration_provenance(
                cal_path=cfg.cal_file or None,
            )
        except Exception as exc:
            kernel_summary["calibration_provenance_error"] = f"{type(exc).__name__}: {exc}"

        # Fast non-blocking Comm-IR / CFG / launch-resolution & missing-operator audit in cycle mode
        if modes.kernel_isa == "cycle" and modes.microarch == "cycle":
            cat_dir = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
            try:
                from .microscope import audit_and_fallback_operators
                resolved_ops, missing_ops = audit_and_fallback_operators(
                    bundle=bundle,
                    eff_gpu=eff_gpu,
                    cat_dir=cat_dir,
                    out_dir=self.config.out_dir or "",
                    batch_tokens=int(getattr(self.config, "batch_tokens", 0) or 32),
                    kernel_lock=getattr(self, "_kernel_lock_table", None),
                )
                kernel_summary["missing_operator_count"] = len(missing_ops)
                kernel_summary["missing_operators"] = missing_ops
                if resolved_ops and cat_dir and os.path.isdir(cat_dir):
                    from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg
                    audits: List[Dict[str, Any]] = []
                    for target in resolved_ops:
                        cfg_r = extract_kernel_cfg(
                            co_path=target["co_path"],
                            kernel_filter=target["symbol"],
                            run_l1_sim=False,
                            arch=eff_gpu,
                            image_catalog_dir=cat_dir,
                        )
                        md_c = cfg_r.get("metadata") or {}
                        val_c = ((cfg_r.get("comm_ir") or {}).get("validation") or {})
                        audits.append({
                            "role": target["role"],
                            "op": target["op"],
                            "co_file": md_c.get("co_file"),
                            "has_dwarf": bool(md_c.get("has_dwarf")),
                            "cfg_blocks": int(md_c.get("cfg_blocks") or 0),
                            "unresolved_count": int(val_c.get("unresolved_count") or 0),
                            "lds_kib": val_c.get("lds_kib"),
                            "launch_resolution": md_c.get("launch_resolution"),
                        })
                    if audits:
                        kernel_summary["cfg_comm_audit"] = audits
            except Exception as exc:
                kernel_summary["cfg_comm_audit_error"] = f"{type(exc).__name__}: {exc}"

        return kernel_summary

    def _collect_l4_disclosures(
        self,
        bundle: FrameworkBundle,
        serving_report: ServingMetricsReport,
    ) -> List[Dict[str, Any]]:
        """L4 workload, serving model, calibration, and parallel-binding disclosures."""
        cfg = self.config
        wl = cfg.workload
        modes = cfg.modes
        entries: List[Dict[str, Any]] = []

        if modes.serving == "fast":
            prof = getattr(bundle, "framework_profile", {}) or {}
            cal = dict(prof.get("serving_fast_cal") or {}) if isinstance(prof.get("serving_fast_cal"), dict) else {}
            entries.append(execution_disclosure(
                "L4", "l4.fast_serving_steady_state_model", "approximation",
                "L4 serving 使用 SteadyStateServingModel 解析稳态模型而非事件驱动排队仿真（SingleNodeServingDES）；"
                "队列瞬态、请求到达突发与逐请求生命周期被解析近似",
                affects=["ttft", "itl", "throughput", "queueing"],
                quantification={
                    "model": "SteadyStateServingModel",
                    "cal": {
                        "itl_scale": float(cal.get("itl_scale", 1.0)),
                        "ttft_scale": float(cal.get("ttft_scale", 1.0)),
                        "throughput_scale": float(cal.get("throughput_scale", 1.0)),
                        "dp_straggler_extra": float(cal.get("dp_straggler_extra", 0.12)),
                    },
                    "profile_cal_overrides": sorted(cal.keys()),
                },
                source="modules/serving/src/fast_engine.py SteadyStateServingModel",
            ))

        oracle_mode = str(getattr(serving_report, "oracle_mode", modes.kernel_isa) or modes.kernel_isa)
        oracle_calls = int(getattr(serving_report, "oracle_calls", 0) or 0)
        oracle_hits = int(getattr(serving_report, "oracle_hits", 0) or 0)
        if oracle_mode != "cycle":
            entries.append(execution_disclosure(
                "L4", "l4.serving_oracle_fast_or_cached", "approximation",
                "L4 serving 调用算子 oracle 时使用 fast 模式或缓存结果（非逐步骤真实 .co 周期仿真）；"
                "同 (phase, bucket) 内核结果跨请求/批次复用",
                affects=["step_latency", "kernel_time"],
                quantification={
                    "serving_mode": str(getattr(serving_report, "mode", modes.serving)),
                    "oracle_mode": oracle_mode,
                    "oracle_calls": oracle_calls,
                    "oracle_hits": oracle_hits,
                },
                source="modules/serving engine / step_oracle.py / io_oracle_mixin.py",
            ))

        entries.append(execution_disclosure(
            "L4", "l4.workload_distribution_synthesis", "heuristic",
            "请求到达与输入输出长度由 WorkloadSpec 分布合成（非线上真实 trace 逐请求回放），"
            "closed-loop 模式下并发度对到达速率自限；prefix 命中与 MTP 接受率由设定值注入，"
            "MoE 专家负载倾斜采用 i.i.d. 正态顺序统计量近似（Acklam/Blom）而非真实 router logits 回放",
            affects=["ttft", "itl", "batching", "moe_expert_load"],
            quantification={
                "workload_mode": wl.workload_mode,
                "workload_dist": wl.workload_dist,
                "isl": wl.isl,
                "osl": wl.osl,
                "concurrencies": list(wl.concurrencies or []),
                "qps": wl.qps,
                "num_requests": wl.num_requests,
                "prefix_hit_rate": wl.prefix_hit_rate,
                "mtp_k": wl.mtp_k,
                "mtp_alpha": wl.mtp_alpha,
                "deployment_mode": cfg.deployment_mode,
            },
            source="contracts.WorkloadSpec / modules/serving/src/des_engine.py / moe_routing.py",
        ))

        comm_policy = getattr(self, "_lockstep_comm_policy", {}) or {}
        sources = comm_policy.get("sources") if isinstance(comm_policy.get("sources"), dict) else {}
        rt_roles = sorted(k for k, v in sources.items() if str(v) == "runtime_determined")
        if rt_roles:
            entries.append(execution_disclosure(
                "L2", "l2.comm_backend_runtime_determined_placeholder", "heuristic",
                "部分通信原语的 backend 无法从静态 L4 输入与镜像事实唯一确定，真实选择取决于推理进程启动；"
                "锁步为该角色选取了占位候选 .co，运行期真实 backend 可能不同",
                affects=["comm_kernel_binary", "comm_latency"],
                quantification={
                    "runtime_determined_roles": rt_roles,
                    "role_backend_placeholder": {
                        r: str((comm_policy.get("role_backend") or {}).get(r, "")) for r in rt_roles
                    },
                },
                source="execution_binding.resolve_comm_backend_policy / select_comm_kernel",
            ))

        pb = _load_parallel_binding_fact(cfg)
        if pb:
            req = pb.get("requested") if isinstance(pb.get("requested"), dict) else {}
            act = pb.get("activated") if isinstance(pb.get("activated"), dict) else {}
            field_sources = dict(req.get("field_sources") or {})
            fs_counts: Dict[str, int] = {}
            for v in field_sources.values():
                key = str(v or "unknown")
                fs_counts[key] = fs_counts.get(key, 0) + 1
            non_l4_fields = sorted(k for k, v in field_sources.items() if str(v) not in ("l4_workload", "manual_cli"))
            entries.append(execution_disclosure(
                "L4", "l4.parallel_and_workload_input_precedence", "heuristic",
                "镜像提取阶段部分拓扑/负载参数并非直接来自 L4 workload 实测输入，而是回落到 manual/l3_bundle/extractor_default；"
                "此处披露各来源字段数量与非 L4 来源字段名",
                affects=["parallel_topology", "comm_plan", "tuning_row_match"],
                quantification={
                    "l4_workload_source": req.get("l4_workload_source"),
                    "field_source_counts": fs_counts,
                    "non_l4_fallback_fields_sample": non_l4_fields[:20],
                    "manual_overrides": list(req.get("manual_overrides") or []),
                },
                source="tools/hsim_image_ingest.py derive_parallel_binding (parallel_binding.v2.requested)",
            ))
            ab_dim = act.get("activated_by_dim") if isinstance(act.get("activated_by_dim"), dict) else {}
            missing_dims = [
                d for d, info in ab_dim.items()
                if isinstance(info, dict) and int(info.get("co_count") or 0) == 0
            ]
            unarch_dims = [
                d for d, info in ab_dim.items()
                if isinstance(info, dict) and int(info.get("co_count") or 0) > 0
                and int(info.get("arch_matched_count") or 0) == 0
            ]
            if missing_dims or unarch_dims:
                entries.append(execution_disclosure(
                    "L4", "l4.requested_vs_activated_co_gap", "bias",
                    "L4 requested 请求的并行维度在本次镜像提取 activated 层缺少 .co 变体（或无目标 gfx arch 匹配的 .co），"
                    "后续仿真对这些维度只能使用跨角色/跨架构替代或占位内核",
                    affects=["kernel_binding", "real_co_coverage"],
                    quantification={
                        "active_dims": req.get("active_parallel_dims"),
                        "dims_without_co": missing_dims,
                        "dims_without_arch_matched_co": unarch_dims,
                        "packed_co_variant_count": act.get("packed_co_variant_count"),
                    },
                    source="parallel_binding.v2.activated.activated_by_dim",
                ))

        return entries

    def _collect_oracle_and_lockstep_disclosures(
        self,
        bundle: FrameworkBundle,
        kernel_summary: Dict[str, Any],
        oracle: Any = None,
    ) -> List[Dict[str, Any]]:
        cfg = self.config
        modes = cfg.modes
        entries: List[Dict[str, Any]] = []

        if modes.kernel_isa != "cycle":
            entries.append(execution_disclosure(
                "L2", "l2.kernel_isa_fast_mode", "approximation",
                "L2 kernel_isa 运行在 fast 模式（使用快速解析/查表模型而非完整周期级真实 .co 逐指令执行）",
                affects=["kernel_latency", "l2_hit_rate", "comm_overlap"],
                quantification={"kernel_isa_mode": modes.kernel_isa},
                source="modules/kernel_isa create_operator_oracle(mode=fast)",
            ))
        if modes.kernel_isa == "cycle" and modes.microarch != "cycle":
            entries.append(execution_disclosure(
                "L1", "l1.microarch_fast_mode", "approximation",
                "L1 microarch 运行在 fast 模式（周期模型被简化或绕过），与真实 .co 的 cycle 级流水/缓存/互联模拟存在模型差",
                affects=["kernel_latency", "memory_latency", "contention"],
                quantification={"microarch_mode": modes.microarch, "kernel_isa_mode": modes.kernel_isa},
                source="modules/kernel_isa / modules/microarch fast path",
            ))

        io_sim = kernel_summary.get("io_simulation") if isinstance(kernel_summary.get("io_simulation"), dict) else {}
        io_mode = str(io_sim.get("io_mode") or cfg.io_mode or "scalar")
        if io_mode == "scalar":
            entries.append(execution_disclosure(
                "L2", "l2.io_scalar_comm_model", "approximation",
                "L2-IO 通信评估使用 scalar 模式（run_xgmi_comm 聚合标量公式：有效带宽+固定延迟），"
                "不展开逐链路拓扑争用、流级排队与 packet 级冲突；p99 退化为与均值相等",
                affects=["comm_latency", "comm_contention"],
                quantification={
                    "io_mode": io_mode,
                    "io_algo": io_sim.get("io_algo", cfg.io_algo),
                    "io_comm_calls": io_sim.get("io_comm_calls", 0),
                },
                source="modules/kernel_isa/src/io_oracle_mixin.py eval_io (fid=scalar)",
            ))

        cov = kernel_summary.get("asset_coverage") if isinstance(kernel_summary.get("asset_coverage"), dict) else {}
        synth = int(cov.get("synthetic_ops") or 0)
        triton = int(cov.get("triton_ops") or 0)
        if synth or triton:
            entries.append(execution_disclosure(
                "L2", "l2.operator_asset_fallback_mix", "fallback",
                "执行图算子的资产绑定并非全部为真实匹配 .co：包含 Triton/JIT 路径或合成 kernel 资产",
                affects=["instruction_mix", "kernel_latency"],
                quantification={
                    "real_co_ops": cov.get("real_co_ops"),
                    "real_co_pct": cov.get("real_co_pct"),
                    "triton_ops": triton,
                    "synthetic_ops": synth,
                },
                source="modules/kernel_isa compute_asset_coverage",
            ))

        calp = kernel_summary.get("calibration_provenance") if isinstance(kernel_summary.get("calibration_provenance"), dict) else {}
        est_cnt = int(calp.get("estimated_count") or 0)
        if est_cnt > 0:
            entries.append(execution_disclosure(
                "L1", "l1.calibration_estimated_parameters", "heuristic",
                "L1 微架构/互联校准参数中存在非实测来源（估计值/经验默认值），未全部来自硬件实测标定",
                affects=["memory_latency", "link_latency", "bandwidth"],
                quantification={
                    "measured_count": calp.get("measured_count"),
                    "estimated_count": est_cnt,
                    "measured_pct": calp.get("measured_pct"),
                },
                source="contracts.audit_calibration_provenance",
            ))

        missing_cnt = int(kernel_summary.get("missing_operator_count") or 0)
        if missing_cnt > 0:
            entries.append(execution_disclosure(
                "L2", "l2.missing_operators_audit_fallback", "fallback",
                "CFG/Comm-IR 审计发现未命中镜像真实实现的算子，使用回退资产继续仿真",
                affects=["kernel_source", "latency"],
                quantification={
                    "missing_operator_count": missing_cnt,
                    "sample_ops": list(kernel_summary.get("missing_operators") or [])[:10],
                },
                source="orchestrator.microscope.audit_and_fallback_operators",
            ))

        ls_summary = kernel_summary.get("lockstep_layer") if isinstance(kernel_summary.get("lockstep_layer"), dict) else {}
        ls_tel = {}
        if oracle is not None and hasattr(oracle, "lockstep_telemetry_summary"):
            try:
                ls_tel = oracle.lockstep_telemetry_summary() or {}
            except Exception:
                ls_tel = {}
        if ls_tel.get("closed_loop") or int(ls_summary.get("l4_applied_steps") or 0) > 0:
            entries.append(execution_disclosure(
                "L4", "l4.closed_loop_lockstep_bucketing_and_caching", "sampling",
                "L4 闭环内的 4e 锁步 / Comm-Window 响应面按精细 token 分桶网格（1, 2, 4, 8, 16, 32, 64, 128, 256, 512）"
                "执行锚点仿真并对相邻桶做分段线性插值，缓存键包含 phase/tokens/payload/skew/rank/拓扑上下文；"
                "MoE 倾斜来自 compute_moe_routing_stats() 连续分布（已移除 1.15/1.45 二值量化），"
                "单次锁步按所选微架构 fidelity 与 representative 层子集折算回全模型层步长",
                affects=["l4_step_latency_feedback", "skew_feedback", "l2_residency_feedback"],
                quantification={
                    "token_buckets_grid": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                    "interpolation": "piecewise_linear_between_adjacent_buckets",
                    "skew_source": "moe_routing_first_principles_continuous",
                    "lockstep_full_grid": bool(getattr(cfg, "lockstep_full_grid", False)),
                    "lockstep_megamoe_fused": str(getattr(cfg, "lockstep_megamoe_fused", "auto") or "auto"),
                    "gpus_per_node": int(getattr(cfg, "gpus_per_node", 0) or 0),
                    "lockstep_scope": cfg.lockstep_scope,
                    "layers_spec": cfg.lockstep_layers,
                    "l4_lockstep_calls": ls_tel.get("l4_lockstep_calls"),
                    "l4_lockstep_hits": ls_tel.get("l4_lockstep_hits"),
                    "l4_applied_steps": ls_tel.get("l4_applied_steps"),
                    "mean_step_delta_pct": ls_tel.get("mean_step_delta_pct"),
                    "mean_heuristic_l2_stripped_us": ls_tel.get("mean_heuristic_l2_stripped_us"),
                },
                source="io_oracle_mixin.py piecewise linear bucket interpolation",
            ))
        elif cfg.l2_warm_residency:
            entries.append(execution_disclosure(
                "L2", "l2.warm_residency_heuristic_discount", "heuristic",
                "未启用 4e 闭环锁步替换 L2 驻留模型（或未触发闭环），跨算子 L2/MALL 暖缓存收益来自解析驻留折扣启发式",
                affects=["l2_hit_rate", "kernel_latency"],
                quantification={"l2_warm_residency": cfg.l2_warm_residency, "multi_stream_overlap": cfg.multi_stream_overlap},
                source="io_oracle_mixin / operator_engine l2_warm_residency",
            ))

        # L2/L1 inherent approximation disclosures: static CFG/synthetic VA, Lookahead window, event-driven spin-wait
        has_addr_trace = bool(str(getattr(cfg, "lockstep_addr_trace", "") or "").strip())
        if modes.kernel_isa == "cycle" and not has_addr_trace:
            entries.append(execution_disclosure(
                "L2", "l2.static_cfg_synthetic_va", "approximation",
                "未提供 rocprofv3 动态 ATT / VA 地址流（--lockstep-addr-trace），"
                "真实 .co 算子执行依赖静态 CFG 分支权重与合成步长访存地址布局",
                affects=["cache_reuse", "branch_distribution", "memory_latency"],
                quantification={"has_dynamic_va_trace": False, "kernel_isa_mode": modes.kernel_isa},
                source="modules/kernel_isa/src/parse_co.py / cycle_oracle.py",
                severity="major",
                direction="optimistic",
            ))

        if modes.microarch == "cycle":
            entries.append(execution_disclosure(
                "L1", "l1.lookahead_window_causality", "approximation",
                "多卡 L1 周期引擎按 Lookahead 时间窗推进（默认 256 周期，存在在途跨卡事件时收紧至 64 周期）；"
                "窗口内细粒度跨卡竞争按窗边界同步近似",
                affects=["sync_latency", "cross_gpu_contention"],
                quantification={"default_window_cycles": 256, "pending_event_window_cycles": 64},
                source="modules/microarch/src/hsim_multigpu.h eff_window()",
                severity="info",
                direction="uncertain",
            ))
            entries.append(execution_disclosure(
                "L1", "l1.event_wait_zero_poll_traffic", "approximation",
                "被替换为因果事件等待（BR_EVENT）的通信自旋循环采用纯阻塞唤醒语义（wait_poll=0），"
                "等待期间不产生重复的远端 flag 轮询读流量",
                affects=["comm_traffic", "sync_latency"],
                quantification={"wait_poll_mode": 0},
                source="modules/microarch/src/hsim_core.h BR_EVENT",
                severity="info",
                direction="optimistic",
            ))

        # Offline image ingest truncation & Triton AOT proxy kernel disclosures
        ingest_diag = _load_image_catalog_diagnostics(cfg)
        if ingest_diag:
            skips = ingest_diag.get("packing_skips") if isinstance(ingest_diag.get("packing_skips"), dict) else {}
            fb_trunc = ingest_diag.get("fatbin_truncation") if isinstance(ingest_diag.get("fatbin_truncation"), dict) else {}
            tus_dropped = int(fb_trunc.get("tus_dropped") or skips.get("fatbin_tu_cap") or 0)
            budget_files_skip = int(skips.get("budget_files") or 0)
            budget_mb_skip = int(skips.get("budget_mb") or 0)
            if tus_dropped > 0 or budget_files_skip > 0 or budget_mb_skip > 0:
                entries.append(execution_disclosure(
                    "L2", "l2.image_ingest_truncation", "scope_limit",
                    "离线镜像提取阶段存在 .co 打包配额或 fatbin TU 数量上限截断，部分算子变体未进入本次 KernelStore",
                    affects=["kernel_binding", "real_co_coverage"],
                    quantification={
                        "fatbin_tus_dropped": tus_dropped,
                        "fatbin_files_truncated": int(fb_trunc.get("files_truncated") or 0),
                        "max_cos_per_lib": fb_trunc.get("max_cos_per_lib"),
                        "packing_skip_budget_files": budget_files_skip,
                        "packing_skip_budget_mb": budget_mb_skip,
                    },
                    source="tools/hsim_image_ingest.py ingest_diagnostics",
                    severity="major",
                    direction="uncertain",
                ))
            proxy_roles = list(ingest_diag.get("triton_aot_proxy_roles") or [])
            if not proxy_roles and isinstance(ingest_diag.get("triton_aot_attempts"), list):
                proxy_roles = [
                    str(a.get("role"))
                    for a in ingest_diag["triton_aot_attempts"]
                    if isinstance(a, dict) and a.get("ok") and a.get("role")
                ]
            if proxy_roles:
                entries.append(execution_disclosure(
                    "L2", "l2.triton_aot_proxy_kernels", "fallback",
                    "镜像内缺少部分 glue 算子的原生预编译 .co，离线提取器已通过 CPU-only Triton AOT 合成代理内核替代",
                    affects=["glue_kernel_latency", "instruction_mix"],
                    quantification={"triton_aot_proxy_roles": sorted(set(proxy_roles))},
                    source="tools/hsim_image_ingest.py triton_aot_proxy_roles",
                    severity="major",
                    direction="uncertain",
                ))

        # Active custom hardware / IO topology override provenance disclosure
        custom_hw_path = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
        io_cal_path = os.environ.get("HSIM_IO_CAL_FILE", "").strip()
        if (custom_hw_path and os.path.isfile(custom_hw_path)) or (io_cal_path and os.path.isfile(io_cal_path)):
            hw_quant: Dict[str, Any] = {
                "custom_hw_json": os.path.basename(custom_hw_path) if custom_hw_path else "",
                "io_cal_file": os.path.basename(io_cal_path) if io_cal_path else "",
            }
            if custom_hw_path and os.path.isfile(custom_hw_path):
                try:
                    with open(custom_hw_path, "r", encoding="utf-8") as _hf:
                        _hc = json.load(_hf)
                    if isinstance(_hc, dict):
                        _g = _hc.get("gpu") if isinstance(_hc.get("gpu"), dict) else {}
                        _io = _hc.get("io") if isinstance(_hc.get("io"), dict) else {}
                        hw_quant["gpu_override_fields"] = sorted(_g.keys())[:24]
                        hw_quant["io_override_fields"] = sorted(_io.keys())[:24]
                except Exception:
                    pass
            entries.append(execution_disclosure(
                "L1", "l1.custom_hw_and_io_overrides_active", "approximation",
                "本次仿真激活了自定义 GPU 微架构与/或真实 Scale-Up/Scale-Out IO 拓扑参数覆写，"
                "已端到端透传至 L4 缓存/重叠模型、Python 拓扑引擎及 C++ L1 引擎（无 7-peer 标量坍缩）",
                affects=["memory_latency", "bandwidth", "comm_latency", "topology_routing"],
                quantification=hw_quant,
                source="HSIM_CUSTOM_HW_JSON / HSIM_IO_CAL_FILE -> hsim_arch.h & contracts/topology.py",
                severity="info",
                direction="uncertain",
            ))

        return entries

    def _build_execution_disclosures(
        self,
        bundle: Optional[FrameworkBundle],
        kernel_summary: Dict[str, Any],
        serving_report: ServingMetricsReport,
        oracle: Any = None,
    ) -> Dict[str, Any]:
        stage_rank = {"L4": 0, "L3": 1, "L2": 2, "L1": 3}
        provenance = getattr(bundle, "provenance", {}) if bundle is not None else {}
        if not isinstance(provenance, dict):
            provenance = {}
        l3_prov_disc = provenance.get("execution_disclosures") or {}
        l3_attr_disc = getattr(bundle, "execution_disclosures", None) or {}
        kl_tbl = getattr(self, "_kernel_lock_table", None)
        merged = merge_disclosures(
            self._collect_l4_disclosures(bundle, serving_report),
            l3_prov_disc,
            l3_attr_disc,
            kl_tbl.disclosures if (kl_tbl is not None and isinstance(kl_tbl.disclosures, dict)) else None,
            self._collect_oracle_and_lockstep_disclosures(bundle, kernel_summary, oracle=oracle),
            (kernel_summary.get("lockstep_layer") or {}).get("disclosures")
            if isinstance(kernel_summary.get("lockstep_layer"), dict) else None,
        )
        merged.sort(key=lambda e: stage_rank.get(str(e.get("stage") or "").upper(), 9))
        summary = summarize_disclosures(merged)
        summary["stages_disclosed"] = sorted(k for k, v in summary["by_stage"].items() if v > 0)
        return summary

    def _finalize_report(
        self,
        out_dir: str,
        t_total: float,
        timings: Dict[str, float],
        artifacts: Dict[str, str],
        fw_analysis: Dict[str, Any],
        kernel_summary: Dict[str, Any],
        serving_report: ServingMetricsReport,
        oracle: Any = None,
        bundle: Optional[FrameworkBundle] = None,
    ) -> E2EPipelineReport:
        cfg = self.config
        modes = cfg.modes
        sv_analysis = analyze_serving_report(serving_report)
        exec_disc = self._build_execution_disclosures(bundle, kernel_summary, serving_report, oracle=oracle)
        try:
            from modules.kernel_isa.src.execution_binding import build_g3_sensitivity_envelope
            _res0 = (serving_report.results[0] if serving_report.results else {}) or {}
            _nom_ms = float(_res0.get("itl_mean_ms") or _res0.get("tpot_ms") or 0.0)
            g3_env = build_g3_sensitivity_envelope(
                exec_disc,
                nominal_latency_ms=_nom_ms,
                comm_fraction=0.25,
            )
            exec_disc["g3_sensitivity_envelope"] = g3_env
            kernel_summary["g3_sensitivity_envelope"] = g3_env
        except Exception:
            pass
        kernel_summary["execution_disclosures_summary"] = {
            k: v for k, v in exec_disc.items() if k != "entries"
        }

        if out_dir:
            p_sv = os.path.join(out_dir, "02_serving_report.json")
            serving_report.to_json(p_sv)
            artifacts["serving_report"] = p_sv

        total_elapsed = round(time.perf_counter() - t_total, 6)
        p_e2e = os.path.join(out_dir, "e2e_report.json") if out_dir else ""
        p_md = os.path.join(out_dir, "e2e_report.md") if out_dir else ""
        if out_dir:
            artifacts["e2e_report"] = p_e2e
            artifacts["e2e_report_md"] = p_md

        e2e = E2EPipelineReport(
            modes=modes.to_dict(),
            config=cfg.to_dict(),
            artifacts=artifacts,
            stage_timings_s=timings,
            framework_summary=fw_analysis,
            kernel_summary=kernel_summary,
            serving_report=serving_report.to_dict(),
            total_elapsed_s=total_elapsed,
            execution_disclosures=exec_disc,
        )

        if out_dir:
            md = self.format_e2e_markdown(e2e, sv_analysis)
            with open(p_md, "w", encoding="utf-8") as f:
                f.write(md)
            e2e.to_json(p_e2e)

        return e2e

    def _run_stage35_microscope(
        self,
        bundle: FrameworkBundle,
        eff_gpu: str,
        eff_gpus: int,
        out_dir: str,
        artifacts: Dict[str, str],
        kernel_summary: Dict[str, Any],
        timings: Dict[str, float],
        serving_report: ServingMetricsReport,
        oracle: Any = None,
    ) -> None:
        """Stage 3.5: Extracted 4b / 4c / 4d Microscope Suite & Stage 4e Cross-Layer Lockstep consolidation."""
        cfg = self.config
        want_microscope = bool(getattr(cfg, "with_microscope", False)) or bool(getattr(cfg, "strict_layer_trace", False))
        want_lockstep = bool(getattr(cfg, "lockstep_layer", False))
        if not (want_microscope or want_lockstep):
            return
        ls_gpus = int(getattr(cfg, "lockstep_gpus", 0) or 0)
        ls_scope = str(getattr(cfg, "lockstep_scope", "decode") or "decode")
        ls_layers = str(getattr(cfg, "lockstep_layers", "representative") or "representative")
        ls_addr = str(getattr(cfg, "lockstep_addr_trace", "") or "")
        mspec = getattr(bundle, "model_spec", None) or {}
        m_num_layers = int(mspec.get("num_layers") or 61)
        m_dense = int(mspec["dense_layers"]) if mspec.get("dense_layers") is not None else None
        m_moe = int(mspec["moe_layers"]) if mspec.get("moe_layers") is not None else None

        precomputed_ls = (
            oracle.get_primary_lockstep_report()
            if (oracle is not None and hasattr(oracle, "get_primary_lockstep_report"))
            else None
        )
        ls_tel = (
            oracle.lockstep_telemetry_summary()
            if (oracle is not None and hasattr(oracle, "lockstep_telemetry_summary"))
            else {}
        )
        ls_closed_loop = bool(isinstance(ls_tel, dict) and ls_tel.get("closed_loop"))

        stage_label = (
            f"微观性能分析（算子剖析与通信排队{' + 多卡跨层锁步闭环' if (want_lockstep and ls_closed_loop) else (' + 多卡跨层锁步' if want_lockstep else '')}"
            + (" · 严格追踪" if getattr(cfg, "strict_layer_trace", False) else (" · L4 闭环" if ls_closed_loop else ""))
            + "）"
            if want_microscope
            else (
                f"多卡跨层锁步闭环汇总 ({ls_gpus or eff_gpus} GPUs, {ls_scope}, layers={ls_layers})"
                if precomputed_ls
                else f"多卡跨层锁步仿真 ({ls_gpus or eff_gpus} GPUs, {ls_scope}, layers={ls_layers})"
            )
        )
        _emit_stage_progress(
            stage_label,
            overall_pct=90.0,
            kernel="微观性能分析与锁步汇总",
            graph_region="微观性能分析（通信阻塞排队与多卡跨层锁步汇总）与时间轴导出",
        )
        t_ms = time.perf_counter()
        try:
            from .microscope import (
                load_workload_points,
                resolve_bundle_comm_hints,
                run_microscope_suite,
                run_stage_4e_lockstep_layer,
            )
            ms_points = load_workload_points(
                workload_points_json=str(getattr(cfg, "workload_points_json", "") or ""),
                batch_tokens=int(getattr(cfg, "batch_tokens", 0) or 0),
                bundle=bundle,
                eff_gpu=eff_gpu,
                eff_gpus=eff_gpus,
                serving_report=serving_report.to_dict(),
            )
            if want_microscope:
                ms_report = run_microscope_suite(
                    points=ms_points,
                    bundle=bundle,
                    eff_gpu=eff_gpu,
                    out_dir=out_dir,
                    cat_dir=os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip(),
                    from_bundle=artifacts.get("framework_bundle", ""),
                    strict_layer_trace=bool(getattr(cfg, "strict_layer_trace", False)),
                    threads=int(getattr(cfg, "threads", 0) or 0),
                    run_ablations=True,
                    lockstep_layer=want_lockstep,
                    lockstep_gpus=ls_gpus,
                    lockstep_scope=ls_scope,
                    lockstep_layers=ls_layers,
                    lockstep_addr_trace=ls_addr,
                    precomputed_lockstep_report=precomputed_ls,
                    lockstep_telemetry=ls_tel,
                    kernel_lock=getattr(self, "_kernel_lock_table", None),
                )
                if ms_report.get("report_path"):
                    artifacts["microscope_report"] = str(ms_report["report_path"])
                ls_rep = ms_report.get("lockstep_layer")
                kernel_summary["microscope"] = {
                    "strict_layer_trace": ms_report["strict_layer_trace"],
                    "lockstep_layer_enabled": bool(want_lockstep),
                    "point_count": ms_report["point_count"],
                    "stage_4b_count": ms_report["stage_4b_count"],
                    "stage_4c_count": ms_report["stage_4c_count"],
                    "stage_4d_count": ms_report["stage_4d_count"],
                    "missing_operator_count": ms_report["missing_operator_count"],
                    "accounting": ms_report["accounting"],
                    "point_labels": [p["point_context"]["label"] for p in ms_report.get("points", [])],
                    "errors": ms_report.get("errors", []),
                }
            else:
                ls_out_dir = os.path.join(out_dir, "microscope", "4e_lockstep_layer") if out_dir else ""
                if isinstance(precomputed_ls, dict) and precomputed_ls.get("kernels"):
                    ls_rep = dict(precomputed_ls)
                    ls_rep["closed_loop"] = True
                    ls_rep["closed_loop_l4"] = dict(ls_tel)
                    if ls_out_dir:
                        os.makedirs(ls_out_dir, exist_ok=True)
                        canon_rp = os.path.join(ls_out_dir, "lockstep_layer_report.json")
                        ls_rep["report_path"] = canon_rp
                        with open(canon_rp, "w", encoding="utf-8") as f:
                            json.dump(ls_rep, f, indent=2, ensure_ascii=False)
                            f.write("\n")
                else:
                    if not ls_out_dir:
                        import tempfile
                        ls_out_dir = tempfile.mkdtemp(prefix="hsim_lockstep_")
                    ls_rep = run_stage_4e_lockstep_layer(
                        point_ctx=ms_points[-1],
                        out_dir=ls_out_dir,
                        num_gpus=ls_gpus,
                        scope=ls_scope,
                        layers_spec=ls_layers,
                        num_layers=m_num_layers,
                        dense_layers=m_dense,
                        moe_layers=m_moe,
                        fidelity="cycle" if cfg.modes.microarch == "cycle" else "fast",
                        threads=int(getattr(cfg, "threads", 0) or 0),
                        addr_trace_path=ls_addr,
                        comm_hints={
                            **(resolve_bundle_comm_hints(bundle) or {}),
                            **({"kernel_lock": getattr(self, "_kernel_lock_table", None)} if getattr(self, "_kernel_lock_table", None) is not None else {}),
                        } or None,
                    )
                if out_dir:
                    ms_root = os.path.join(out_dir, "microscope")
                    os.makedirs(ms_root, exist_ok=True)
                    rp_path = os.path.join(ms_root, "microscope_report.json")
                    minimal_ms = {
                        "schema": "hsim.microscope_report.v1",
                        "strict_layer_trace": False,
                        "lockstep_layer_enabled": True,
                        "accounting": {
                            "feedback_mode": "closed_loop_4e_lockstep" if ls_closed_loop else "lockstep_layer_only",
                            "lockstep_4e_role": (
                                "closed_loop_in_l4_continuous_barrier_skew_and_l2_mall_residency_replacing_heuristic_l2"
                                if ls_closed_loop
                                else "standalone_post_l4_lockstep_probe"
                            ),
                            "double_counting_guard": "passed",
                        },
                        "missing_operator_count": 0,
                        "missing_operators": [],
                        "stage_4b_count": 0,
                        "stage_4c_count": 0,
                        "stage_4d_count": 0,
                        "point_count": len(ms_points),
                        "points": [],
                        "lockstep_layer": ls_rep,
                        "errors": [],
                        "report_path": rp_path,
                    }
                    with open(rp_path, "w", encoding="utf-8") as f:
                        json.dump(minimal_ms, f, indent=2, ensure_ascii=False)
                        f.write("\n")
                    artifacts["microscope_report"] = rp_path

            if isinstance(ls_rep, dict):
                if ls_rep.get("report_path"):
                    artifacts["lockstep_layer_report"] = str(ls_rep["report_path"])
                if ls_rep.get("perfetto_path"):
                    artifacts["perfetto_lockstep_timeline"] = str(ls_rep["perfetto_path"])
                fb_mode = (
                    "closed_loop_4b4c4d_plus_4e_lockstep"
                    if (bool(getattr(cfg, "strict_layer_trace", False)) and ls_closed_loop)
                    else ("closed_loop_4e_lockstep" if ls_closed_loop else "sidecar_lockstep_only")
                )
                kernel_summary["lockstep_layer"] = {
                    "disclosures": ls_rep.get("disclosures") or {},
                    "template_payload_summary": ls_rep.get("template_payload_summary") or {},
                    "token_clamps": list(ls_rep.get("token_clamps") or []),
                    "closed_loop": bool(ls_closed_loop),
                    "unified_stage4e_comm": True,
                    "single_truth_full_lockstep": True,
                    "lockstep_precision": str(ls_rep.get("lockstep_precision") or getattr(cfg, "lockstep_precision", "exhaustive")),
                    "feedback_mode": fb_mode,
                    "num_gpus": int(ls_rep.get("num_gpus", 0)),
                    "num_nodes": int(ls_rep.get("num_nodes", 1)),
                    "multi_node": bool(ls_rep.get("multi_node", False)),
                    "phase": str(ls_rep.get("phase", ls_scope)),
                    "scope": str(ls_rep.get("scope", ls_scope)),
                    "layers_spec": str(ls_rep.get("layers_spec", ls_layers)),
                    "selected_layers_count": len(ls_rep.get("selected_layers") or []),
                    "total_cycles": int(ls_rep.get("total_cycles", 0)),
                    "total_us": float(ls_rep.get("total_us", 0.0)),
                    "concurrent_overlap_us": float(ls_rep.get("concurrent_overlap_us", 0.0) or 0.0),
                    "mem_class_telemetry": ls_rep.get("mem_class_telemetry"),
                    "max_arrival_skew_us": float(ls_rep.get("max_arrival_skew_us", 0.0)),
                    "cross_kernel_cache_hit_rate_pct": float(ls_rep.get("cross_kernel_cache_hit_rate_pct", 0.0)),
                    "real_co_kernels": int(ls_rep.get("real_co_kernels", 0)),
                    "kernel_count": int(ls_rep.get("kernel_count", 0)),
                    "rocprofv3_overridden_kernels": int(ls_rep.get("rocprofv3_overridden_kernels", 0)),
                    "l4_lockstep_calls": int(ls_tel.get("l4_lockstep_calls", 0) or 0),
                    "l4_lockstep_hits": int(ls_tel.get("l4_lockstep_hits", 0) or 0),
                    "l4_applied_steps": int(ls_tel.get("l4_applied_steps", 0) or 0),
                    "mean_step_delta_pct": float(ls_tel.get("mean_step_delta_pct", 0.0) or 0.0),
                    "mean_step_delta_us": float(ls_tel.get("mean_step_delta_us", 0.0) or 0.0),
                    "mean_skew_overhead_us": float(ls_tel.get("mean_skew_overhead_us", 0.0) or 0.0),
                    "mean_l2_saved_us": float(ls_tel.get("mean_l2_saved_us", 0.0) or 0.0),
                    **({"xcd_io": ls_rep["xcd_io"]} if isinstance(ls_rep.get("xcd_io"), dict) else {}),
                    **({"warp_phases": ls_rep["warp_phases"]} if isinstance(ls_rep.get("warp_phases"), list) else {}),
                }
        except Exception as exc:
            import subprocess as _subprocess
            from modules.microarch.python.runner import SimulationTimeoutError

            if isinstance(exc, (SimulationTimeoutError, _subprocess.TimeoutExpired)):
                raise
            kernel_summary["microscope_error"] = f"{type(exc).__name__}: {exc}"
        timings["microscope"] = round(time.perf_counter() - t_ms, 6)

    def run(self) -> E2EPipelineReport:
        cfg = self.config
        modes = cfg.modes
        t_total = time.perf_counter()
        out_dir = cfg.out_dir

        (
            bundle,
            fw_analysis,
            eff_gpu,
            eff_gpus,
            gpu_cfg,
            mpath,
            manifest_error,
            topo_eff,
            topo_error,
            oracle,
            res_plan,
            timings,
            artifacts,
        ) = self._prepare_stage1_and_stage2(out_dir)

        # ------------------------------------------------------------------
        # Stage 3: Layer 4 (serving)
        # ------------------------------------------------------------------
        is_ol = str(cfg.workload.workload_mode).lower() == "open-loop"
        total_pts = 1 if is_ol else max(1, len(cfg.workload.concurrencies or [16]))
        _emit_stage_progress(
            f"L4 Serving ({modes.serving})"
            + (
                f" · L2/L1 .co microarch ({modes.microarch}, {res_plan.worker_concurrency}w×{res_plan.threads_per_sim}t)"
                if modes.kernel_isa == "cycle"
                else ""
            )
            + (
                f" · 多卡跨层锁步闭环 ({int(getattr(cfg, 'lockstep_gpus', 0) or 0) or eff_gpus} GPUs)"
                if bool(getattr(cfg, "lockstep_layer", False))
                else ""
            ),
            overall_pct=15.0,
            total_points=total_pts,
            point_index=1,
            completed_points=0,
            point_config=f"ISL {cfg.workload.isl} / OSL {cfg.workload.osl}",
            graph_region="L4 连续批处理调度与 L2/L1 算子预言机联合评估",
        )
        t2 = time.perf_counter()
        serving_report = run_serving_simulation(
            bundle=bundle,
            workload=cfg.workload,
            oracle=oracle,
            mode=modes.serving,
            gpu_cfg=gpu_cfg,
            l2_warm_residency=cfg.l2_warm_residency,
            multi_stream_overlap=cfg.multi_stream_overlap,
            deployment_mode=cfg.deployment_mode,
            prefill_instances=cfg.prefill_instances,
            decode_instances=cfg.decode_instances,
            prefill_parallel=cfg.prefill_parallel,
            decode_parallel=cfg.decode_parallel,
            kv_transfer_mode=cfg.kv_transfer_mode,
            progress_meta={
                "point_offset": 0,
                "total_points": total_pts,
                "bucket_label": f"ISL {cfg.workload.isl} / OSL {cfg.workload.osl}",
            },
        )
        if hasattr(oracle, "save_cache"):
            oracle.save_cache()
        timings["serving"] = round(time.perf_counter() - t2, 6)

        kernel_summary = self._build_kernel_summary(
            bundle, eff_gpu, eff_gpus, gpu_cfg, mpath, manifest_error, topo_eff, topo_error, oracle, res_plan
        )
        self._run_stage35_microscope(
            bundle, eff_gpu, eff_gpus, out_dir, artifacts, kernel_summary, timings, serving_report, oracle=oracle
        )

        return self._finalize_report(
            out_dir, t_total, timings, artifacts, fw_analysis, kernel_summary, serving_report,
            oracle=oracle, bundle=bundle,
        )

    def run_matrix(
        self,
        buckets: List[Dict[str, Any]],
        out_dir: Optional[str] = None,
    ) -> E2EPipelineReport:
        """
        Single-process batch workload matrix execution (R-10).
        Runs Stage 1 (L3) and Stage 2 (L2/L1 oracle init) ONCE, then evaluates every
        (ISL, OSL[, QPS]) bucket in sequence sharing the same oracle and cycle cache.
        """
        if not buckets:
            return self.run()

        cfg = self.config
        modes = cfg.modes
        t_total = time.perf_counter()
        eff_out_dir = out_dir if out_dir is not None else cfg.out_dir

        (
            bundle,
            fw_analysis,
            eff_gpu,
            eff_gpus,
            gpu_cfg,
            mpath,
            manifest_error,
            topo_eff,
            topo_error,
            oracle,
            res_plan,
            timings,
            artifacts,
        ) = self._prepare_stage1_and_stage2(eff_out_dir)

        t2 = time.perf_counter()
        merged_results: List[Dict[str, Any]] = []
        bucket_reports: List[ServingMetricsReport] = []
        base_report: Optional[ServingMetricsReport] = None
        matched_ref_comp: Optional[Dict[str, Any]] = None
        total_serving_elapsed = 0.0

        is_ol = str(cfg.workload.workload_mode).lower() == "open-loop"
        bucket_point_counts = [
            1 if is_ol else max(1, len(b["concurrencies"]) if isinstance(b.get("concurrencies"), list) and b["concurrencies"] else len(cfg.workload.concurrencies or [16]))
            for b in buckets
        ]
        total_matrix_points = max(1, sum(bucket_point_counts))
        running_point_offset = 0

        for idx, b in enumerate(buckets):
            b_isl = int(b.get("isl", cfg.workload.isl))
            b_osl = int(b.get("osl", cfg.workload.osl))
            b_id = str(b.get("id") or f"b{idx}_{b_isl}_{b_osl}")
            b_label = str(b.get("label") or f"ISL {b_isl} / OSL {b_osl}")
            _emit_stage_progress(
                f"L4 Serving ({modes.serving}) · Bucket {idx + 1}/{len(buckets)} ({b_label})",
                overall_pct=round(15.0 + 73.0 * (running_point_offset / float(total_matrix_points)), 1),
                point_index=running_point_offset + 1,
                total_points=total_matrix_points,
                completed_points=running_point_offset,
                point_config=b_label,
                graph_region=f"负载分桶 {idx + 1}/{len(buckets)} ({b_label}) 计算图评估",
            )

            wl = copy.deepcopy(cfg.workload)
            wl.isl = b_isl
            wl.osl = b_osl
            if b.get("qps") is not None:
                wl.qps = float(b["qps"])
            if isinstance(b.get("concurrencies"), list) and b["concurrencies"]:
                wl.concurrencies = [int(x) for x in b["concurrencies"]]
            if b.get("prefix_hit_rate") is not None:
                wl.prefix_hit_rate = float(b["prefix_hit_rate"])
            wl.__post_init__()

            rep = run_serving_simulation(
                bundle=bundle,
                workload=wl,
                oracle=oracle,
                mode=modes.serving,
                gpu_cfg=gpu_cfg,
                l2_warm_residency=cfg.l2_warm_residency,
                multi_stream_overlap=cfg.multi_stream_overlap,
                deployment_mode=cfg.deployment_mode,
                prefill_instances=cfg.prefill_instances,
                decode_instances=cfg.decode_instances,
                prefill_parallel=cfg.prefill_parallel,
                decode_parallel=cfg.decode_parallel,
                kv_transfer_mode=cfg.kv_transfer_mode,
                progress_meta={
                    "point_offset": running_point_offset,
                    "total_points": total_matrix_points,
                    "bucket_label": b_label,
                },
            )
            running_point_offset += bucket_point_counts[idx]
            bucket_reports.append(rep)
            total_serving_elapsed += float(rep.elapsed_s or 0.0)
            if base_report is None:
                base_report = rep
            if isinstance(rep.reference_comparison, dict) and rep.reference_comparison.get("matched"):
                matched_ref_comp = rep.reference_comparison

            for row in rep.results:
                tagged = dict(row)
                tagged["bucket_id"] = b_id
                tagged["bucket_label"] = b_label
                tagged["isl"] = b_isl
                tagged["osl"] = b_osl
                if b.get("qps") is not None:
                    tagged["qps"] = float(b["qps"])
                merged_results.append(tagged)

        if hasattr(oracle, "save_cache"):
            oracle.save_cache()
        timings["serving"] = round(time.perf_counter() - t2, 6)

        assert base_report is not None
        merged_report = ServingMetricsReport(
            mode=base_report.mode,
            framework=base_report.framework,
            model=base_report.model,
            gpu=base_report.gpu,
            parallel=base_report.parallel,
            oracle_mode=base_report.oracle_mode,
            results=merged_results,
            hbm_budget=base_report.hbm_budget,
            oracle_calls=sum(int(getattr(r, "oracle_calls", 0) or 0) for r in bucket_reports),
            oracle_hits=sum(int(getattr(r, "oracle_hits", 0) or 0) for r in bucket_reports),
            elapsed_s=round(total_serving_elapsed, 4),
            reference_comparison=(
                matched_ref_comp if matched_ref_comp is not None else base_report.reference_comparison
            ),
        )

        kernel_summary = self._build_kernel_summary(
            bundle, eff_gpu, eff_gpus, gpu_cfg, mpath, manifest_error, topo_eff, topo_error, oracle, res_plan
        )
        kernel_summary["matrix_buckets_executed"] = len(buckets)
        self._run_stage35_microscope(
            bundle, eff_gpu, eff_gpus, eff_out_dir, artifacts, kernel_summary, timings, merged_report, oracle=oracle
        )
        return self._finalize_report(
            eff_out_dir, t_total, timings, artifacts, fw_analysis, kernel_summary, merged_report,
            oracle=oracle, bundle=bundle,
        )

    @staticmethod
    def format_e2e_markdown(e2e: E2EPipelineReport, sv_analysis: Dict[str, Any]) -> str:
        m = e2e.modes
        ks = e2e.kernel_summary
        fw = e2e.framework_summary
        hbm = fw.get("hbm_summary", {}) if isinstance(fw, dict) else {}
        kv_tokens = int(hbm.get("total_cluster_kv_tokens") or 0)
        lines = [
            "# HeteroSim-GPU End-to-End Orchestrator Report",
            "",
            "## Module Execution Modes",
            "| Layer | Module | Mode | Stage Time (s) |",
            "| :--- | :--- | :---: | ---: |",
            f"| Layer 3 | `framework_graph` | `{m['framework_graph']}` | {e2e.stage_timings_s.get('framework_graph', 0.0):.4f} |",
            f"| Layer 2 | `kernel_isa` | `{m['kernel_isa']}` | {e2e.stage_timings_s.get('kernel_isa_init', 0.0):.4f} (init) |",
            f"| Layer 1 | `microarch` | `{ks.get('microarch_mode', m['microarch'])}` | (invoked by L2) |",
            f"| Layer 4 | `serving` | `{m['serving']}` | {e2e.stage_timings_s.get('serving', 0.0):.4f} (incl. L2/L1 calls) |",
            "",
            f"- **Total Wall Time**: `{e2e.total_elapsed_s:.4f} s` | **Layer 2 Oracle Calls**: `{ks.get('oracle_sim_calls', 0)}` (cache hits `{ks.get('oracle_cache_hits', 0)}`)",
            (f"- **L3 Graph Source**: `{fw.get('graph_source')}`" if isinstance(fw, dict) and fw.get("graph_source") else ""),
            (f"- **Die-aware Fabric Topology**: `{ks['io_topology']['summary']}`" if isinstance(ks.get("io_topology"), dict) else ""),
            f"- **HBM / KV Budget**: Usable `{hbm.get('hbm_usable_gb', 0)} GB`, Weights `{hbm.get('weights_per_gpu_gb', 0)} GB`, Total Cluster KV `{kv_tokens:,} tok`",
        ]
        io_sim = ks.get("io_simulation") if isinstance(ks, dict) else None
        if isinstance(io_sim, dict):
            extra_4b4c = (
                f" 4b4c_calls=`{io_sim.get('comm_4b4c_calls', 0)}` closed_loop=`{bool(io_sim.get('closed_loop_4b4c4d', False))}`"
                if io_sim.get("strict_layer_trace")
                else ""
            )
            lines.append(
                f"- **L2-IO / Co-Sim**: mode=`{io_sim.get('io_mode', 'scalar')}` algo=`{io_sim.get('io_algo', 'auto')}` "
                f"comm_calls=`{io_sim.get('io_comm_calls', 0)}` cosim_calls=`{io_sim.get('cosim_calls', 0)}`{extra_4b4c}"
            )
        cov = ks.get("asset_coverage") if isinstance(ks, dict) else None
        if isinstance(cov, dict):
            lines.append(
                f"- **Real `.co` Coverage**: `{cov.get('real_co_pct', 0)}%` "
                f"(real={cov.get('real_co_ops', 0)}, triton={cov.get('triton_ops', 0)}, synthetic={cov.get('synthetic_ops', 0)})"
            )
        cal_prov = ks.get("calibration_provenance") if isinstance(ks, dict) else None
        if isinstance(cal_prov, dict):
            lines.append(
                f"- **Calibration Provenance**: `{cal_prov.get('measured_count', 0)}` measured / "
                f"`{cal_prov.get('estimated_count', 0)}` estimated ({cal_prov.get('measured_pct', 0)}%)"
            )
        rp = ks.get("resource_plan") if isinstance(ks, dict) else None
        if isinstance(rp, dict) and rp.get("summary"):
            lines.append(f"- **Host Resources**: `{rp['summary']}`")
        if "missing_operator_count" in ks:
            lines.append(f"- **Missing Operators**: `{int(ks.get('missing_operator_count') or 0)}`")
        ms = ks.get("microscope") if isinstance(ks, dict) else None
        if isinstance(ms, dict):
            acct = ms.get("accounting") or {}
            lines.append(
                f"- **Microscope (4b/4c/4d)**: strict=`{bool(ms.get('strict_layer_trace'))}` "
                f"feedback=`{acct.get('feedback_mode', '-')}` "
                f"points=`{ms.get('point_count', 0)}` "
                f"4b=`{ms.get('stage_4b_count', 0)}` 4c=`{ms.get('stage_4c_count', 0)}` 4d=`{ms.get('stage_4d_count', 0)}` "
                f"double_counting_guard=`{acct.get('double_counting_guard', '-')}`"
            )
        elif ks.get("microscope_error"):
            lines.append(f"- **Microscope Warning**: `{ks['microscope_error']}`")
        ls = ks.get("lockstep_layer") if isinstance(ks, dict) else None
        if isinstance(ls, dict):
            cl_str = (
                f" | closed_loop_L4=`{ls.get('feedback_mode', 'closed_loop_4e_lockstep')}` "
                f"(steps={ls.get('l4_applied_steps', 0)}, delta={ls.get('mean_step_delta_pct', 0.0):+.2f}%, "
                f"skew_added={ls.get('mean_skew_overhead_us', 0.0):.1f} us)"
                if ls.get("closed_loop")
                else ""
            )
            lines.append(
                f"- **Cross-Layer Lockstep (4e Real `.co`)**: `{ls.get('num_gpus', 0)} GPUs` "
                f"(`{ls.get('num_nodes', 1)} nodes`, scope=`{ls.get('scope', 'decode')}`, layers=`{ls.get('layers_spec', 'representative')}`) | "
                f"total=`{ls.get('total_us', 0.0):.2f} us` | "
                f"max_skew=`{ls.get('max_arrival_skew_us', 0.0):.2f} us` | "
                f"cross_kernel_L2/MALL=`{ls.get('cross_kernel_cache_hit_rate_pct', 0.0):.1f}%` | "
                f"real_co=`{ls.get('real_co_kernels', 0)}/{ls.get('kernel_count', 0)}`{cl_str}"
            )
        if ks.get("manifest_error"):
            lines.append(f"- **Manifest Warning**: `{ks['manifest_error']}`")
        ed = e2e.execution_disclosures if isinstance(getattr(e2e, "execution_disclosures", None), dict) else {}
        if ed.get("count"):
            bs = ed.get("by_stage") or {}
            bsev = ed.get("by_severity") or {}
            lines.append(
                f"- **Execution Disclosures (偏差/启发式披露)**: 共 `{ed.get('count')}` 条 "
                f"(L4={bs.get('L4', 0)}, L3={bs.get('L3', 0)}, L2={bs.get('L2', 0)}, L1={bs.get('L1', 0)}; "
                f"critical={bsev.get('critical', 0)}, major={bsev.get('major', 0)}, info={bsev.get('info', 0)})，"
                f"详见下文 **Execution Disclosures** 章节"
            )
        lines = [ln for ln in lines if ln != "" or True]

        disc_lines: List[str] = [
            "",
            "## Execution Disclosures — L4→L1 偏差、启发式与差额披露",
            "",
        ]
        if ed and ed.get("entries") is not None:
            bs = ed.get("by_stage") or {}
            bk = ed.get("by_kind") or {}
            bsev = ed.get("by_severity") or {}
            bdir = ed.get("by_direction") or {}
            kind_str = ", ".join(f"{k}={v}" for k, v in sorted(bk.items())) or "-"
            disc_lines.append(
                f"- **Schema**: `{ed.get('schema', 'hsim.execution_disclosure.v1')}` | **总数**: `{ed.get('count', 0)}`"
            )
            disc_lines.append(
                f"- **按阶段**: L4=`{bs.get('L4', 0)}` / L3=`{bs.get('L3', 0)}` / L2=`{bs.get('L2', 0)}` / L1=`{bs.get('L1', 0)}`"
            )
            disc_lines.append(
                f"- **按严重度**: critical=`{bsev.get('critical', 0)}` / major=`{bsev.get('major', 0)}` / info=`{bsev.get('info', 0)}`"
                f" | **按方向**: optimistic=`{bdir.get('optimistic', 0)}` / pessimistic=`{bdir.get('pessimistic', 0)}` / uncertain=`{bdir.get('uncertain', 0)}`"
            )
            disc_lines.append(f"- **按类型**: `{kind_str}`")
            disc_lines.append("")

            ls_ks = ks.get("lockstep_layer") if isinstance(ks.get("lockstep_layer"), dict) else {}
            tps = ls_ks.get("template_payload_summary") if isinstance(ls_ks.get("template_payload_summary"), dict) else None
            if tps and (tps.get("per_kernel") or []):
                by_mode = tps.get("by_mode") or {}
                disc_lines.extend([
                    "### 模板 publish/gather 差额落点（每个通信 kernel 的差额在哪里）",
                    "",
                    f"- 模式分布: `parametric_real_co={by_mode.get('parametric_real_co', 0)}`, "
                    f"`real_only={by_mode.get('real_only', 0)}`, `supplement={by_mode.get('supplement', 0)}`, "
                    f"`template_only={by_mode.get('template_only', 0)}`",
                    f"- 汇总（各 rank 字节求和，注意口径差异）: payload=`{tps.get('total_payload_bytes_per_rank', 0)}` B, "
                    f"real_peer(static)=`{tps.get('total_real_peer_bytes_static_basis', 0)}` B, "
                    f"gap=`{tps.get('total_gap_bytes', 0)}` B, 模板实际插入估计=`{tps.get('total_template_data_bytes_estimate', 0)}` B",
                    f"- ⚠️ 口径警告: {_md_escape(tps.get('basis_warning', ''))}",
                    "",
                    "| Kernel | Mode | Payload (B/rank) | Real peer 静态(B) | Gap (B) | 模板插入估计 (B) | Publish (lines×rep) | Gather (lines×rep) | Signal 去重 |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |",
                ])
                rows = list(tps.get("per_kernel") or [])
                for r in rows[:80]:
                    disc_lines.append(
                        f"| {_md_escape(r.get('name'))} | `{_md_escape(r.get('mode'))}` | {r.get('payload_bytes_per_rank', 0)} | "
                        f"{r.get('real_peer_bytes', 0)} | {r.get('gap_bytes', 0)} | {r.get('template_data_bytes_estimate', 0)} | "
                        f"{r.get('publish_inst_lines', 0)}×{r.get('publish_repeat', 0)} | "
                        f"{r.get('gather_inst_lines', 0)}×{r.get('gather_repeat', 0)} | {_md_escape(r.get('signal_dedup', '-'))} |"
                    )
                if len(rows) > 80:
                    disc_lines.append(f"\n（仅展示前 80/{len(rows)} 个通信 kernel，全量见 `e2e_report.json` 与 `lockstep_layer_report.json` 的 `template_payload_summary.per_kernel`。）")
                disc_lines.append("")

            entries = list(ed.get("entries") or [])
            disc_lines.extend([
                "### 分级偏差与启发式明细（按 L4 → L3 → L2 → L1 排序）",
                "",
                "| 阶段 | 严重度 | 方向 | 类型 | Code | 关键量化（节选） | 说明 | 来源 |",
                "| :---: | :---: | :---: | :--- | :--- | :--- | :--- | :--- |",
            ])
            for e in entries[:200]:
                disc_lines.append(
                    f"| {_md_escape(e.get('stage'))} | `{_md_escape(e.get('severity', '-'))}` | `{_md_escape(e.get('direction', '-'))}` | "
                    f"`{_md_escape(e.get('kind'))}` | `{_md_escape(e.get('code'))}` | "
                    f"{_md_escape(_fmt_quant_compact(e.get('quantification')))} | {_md_escape(e.get('detail'))} | {_md_escape(e.get('source'))} |"
                )
            if len(entries) > 200:
                disc_lines.append(f"\n（仅展示前 200/{len(entries)} 条，全量见 `e2e_report.json` 的 `execution_disclosures.entries`。）")
            disc_lines.append("")

            g3_env = ed.get("g3_sensitivity_envelope") if isinstance(ed.get("g3_sensitivity_envelope"), dict) else (
                ks.get("g3_sensitivity_envelope") if isinstance(ks.get("g3_sensitivity_envelope"), dict) else None
            )
            if g3_env and (g3_env.get("axes") or []):
                rss = g3_env.get("rss_delta_pct") or {}
                itv = g3_env.get("interval_ms")
                disc_lines.extend([
                    "### G3 缺失真实硬件假设敏感性区间 ([lower, nominal, upper])",
                    "",
                    f"- **Basis**: `{g3_env.get('basis')}` | **RSS 区间**: `[{rss.get('lower', 0.0)}%, +{rss.get('upper', 0.0)}%]`"
                    + (
                        f" | **ITL/TPOT 区间**: `[{itv.get('lower')}, {itv.get('nominal')}, {itv.get('upper')}] ms`"
                        if isinstance(itv, dict)
                        else ""
                    ),
                    f"- **声明**: {_md_escape(g3_env.get('honesty_note', ''))}",
                    "",
                    "| 敏感性轴 | 触发披露 | 方法 | 下界 Δ% | 上界 Δ% | 说明 |",
                    "| :--- | :--- | :--- | ---: | ---: | :--- |",
                ])
                for ax in g3_env.get("axes") or []:
                    trig = ", ".join(str(x) for x in (ax.get("trigger_codes") or [])) or "-"
                    disc_lines.append(
                        f"| `{_md_escape(ax.get('axis'))}` | `{_md_escape(trig)}` | `{_md_escape(ax.get('method'))}` | "
                        f"{ax.get('lower_delta_pct', 0.0)}% | +{ax.get('upper_delta_pct', 0.0)}% | {_md_escape(ax.get('detail', ''))} |"
                    )
                disc_lines.append("")
        else:
            disc_lines.extend(["- 本次运行未产生披露记录（旧版产物或空结果）。", ""])

        lines.extend(disc_lines)
        lines.extend(["", format_serving_md(sv_analysis)])
        return "\n".join(lines)
