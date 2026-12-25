"""
contracts/serving_helpers.py — Pure, zero-module-dependency serving & reference helpers (R-04, R-08, R-09).

Decouples Layer 4 (`modules/serving`) from direct imports into Layer 2 (`modules/kernel_isa`)
and Layer 3 (`modules/framework_graph`).
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# GPU HBM Capacity Table (mirrors gpu_registry without importing modules/*)
# ---------------------------------------------------------------------------
GPU_HBM_GB: Dict[str, float] = {
    "mi300x": 192.0,
    "mi325x": 256.0,
    "mi350x": 288.0,
    "mi355x": 288.0,
}


# ---------------------------------------------------------------------------
# Public Measured InferenceX Baseline (DeepSeek-R1 671B, EP8, 8192/1024, closed-loop)
# ---------------------------------------------------------------------------
INFERENCEX_REF: Dict[str, List[Dict[str, Any]]] = {
    "mi300x": [
        {"concurrency": 9, "interactivity": 35.1, "tok_s_chip": 360.0},
        {"concurrency": 17, "interactivity": 27.6, "tok_s_chip": 530.0},
        {"concurrency": 28, "interactivity": 22.9, "tok_s_chip": 725.0},
        {"concurrency": 64, "interactivity": 16.5, "tok_s_chip": 1190.0},
        {"concurrency": 128, "interactivity": 12.1, "tok_s_chip": 1745.0},
    ],
    "mi355x": [
        {"concurrency": 4, "interactivity": 103.5, "tok_s_chip": 465.0},
        {"concurrency": 8, "interactivity": 89.2, "tok_s_chip": 802.0},
        {"concurrency": 16, "interactivity": 73.1, "tok_s_chip": 1315.0},
        {"concurrency": 32, "interactivity": 56.8, "tok_s_chip": 2045.0},
        {"concurrency": 64, "interactivity": 42.4, "tok_s_chip": 3052.0},
        {"concurrency": 128, "interactivity": 28.9, "tok_s_chip": 4160.0},
    ],
}

_VALID_INFERENCEX_PARALLELS = {"ep8", "dp8ep8", "dp8_ep8", "dp8_tp1_ep8"}


def match_inferencex_reference(
    *,
    gpu: str,
    model_name: str,
    parallel: str,
    isl: int,
    osl: int,
    workload_mode: str,
    prefix_hit_rate: float = 0.0,
    deployment_mode: str = "colocated",
    results: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Strictly match InferenceX measured reference (R-04).

    Requires ALL of:
      - gpu in INFERENCEX_REF (mi300x / mi355x)
      - DeepSeek model family
      - parallel in ep8 / dp8ep8 / dp8_ep8 / dp8_tp1_ep8
      - isl == 8192 and osl == 1024
      - workload_mode == "closed-loop"
      - prefix_hit_rate <= 0.01
      - deployment_mode == "colocated"
    When unmatched, returns {"matched": False, "reference": None, "points": [],
    "inter_mape_pct": None, "tot_mape_pct": None, "ref_mismatch_reason": "..."}.
    """
    gpu_k = str(gpu or "").strip().lower()
    model_l = str(model_name or "").strip().lower()
    par_k = str(parallel or "").strip().lower()
    wm = str(workload_mode or "closed-loop").strip().lower()
    dep = str(deployment_mode or "colocated").strip().lower()

    reasons: List[str] = []
    if gpu_k not in INFERENCEX_REF:
        reasons.append(f"gpu={gpu_k!r} not in InferenceX reference ({sorted(INFERENCEX_REF.keys())})")
    if "deepseek" not in model_l:
        reasons.append(f"model={model_name!r} is not DeepSeek-R1/V3")
    if par_k not in _VALID_INFERENCEX_PARALLELS:
        reasons.append(f"parallel={par_k!r} != ep8/dp8ep8")
    if int(isl) != 8192 or int(osl) != 1024:
        reasons.append(f"workload ISL/OSL={isl}/{osl} != InferenceX 8192/1024")
    if wm != "closed-loop":
        reasons.append(f"workload_mode={wm!r} != 'closed-loop'")
    if float(prefix_hit_rate or 0.0) > 0.01:
        reasons.append(f"prefix_hit_rate={prefix_hit_rate:.2f} > 0.01")
    if dep != "colocated":
        reasons.append(f"deployment_mode={dep!r} != 'colocated'")

    if reasons:
        return {
            "matched": False,
            "reference": None,
            "points": [],
            "inter_mape_pct": None,
            "tot_mape_pct": None,
            "ref_mismatch_reason": "; ".join(reasons),
        }

    ref_by_c = {r["concurrency"]: r for r in INFERENCEX_REF[gpu_k]}
    matched: List[Dict[str, Any]] = []
    for row in (results or []):
        c = row.get("concurrency")
        if c in ref_by_c:
            ref = ref_by_c[c]
            inter_err = round(((row["interactivity"] - ref["interactivity"]) / ref["interactivity"]) * 100.0, 2)
            tot_err = round(((row["tot_tok_s_gpu"] - ref["tok_s_chip"]) / ref["tok_s_chip"]) * 100.0, 2)
            matched.append({
                "concurrency": c,
                "ref_interactivity": ref["interactivity"],
                "sim_interactivity": round(row["interactivity"], 2),
                "inter_err_pct": inter_err,
                "ref_tot_tok_s_gpu": ref["tok_s_chip"],
                "sim_tot_tok_s_gpu": round(row["tot_tok_s_gpu"], 2),
                "tot_err_pct": tot_err,
            })

    if not matched:
        return {
            "matched": False,
            "reference": None,
            "points": [],
            "inter_mape_pct": None,
            "tot_mape_pct": None,
            "ref_mismatch_reason": (
                f"No concurrency points overlapped with InferenceX_{gpu_k} "
                f"({sorted(ref_by_c.keys())})"
            ),
        }

    return {
        "matched": True,
        "reference": f"InferenceX_{gpu_k}",
        "points": matched,
        "inter_mape_pct": round(sum(abs(x["inter_err_pct"]) for x in matched) / len(matched), 2),
        "tot_mape_pct": round(sum(abs(x["tot_err_pct"]) for x in matched) / len(matched), 2),
        "ref_mismatch_reason": None,
    }


# ---------------------------------------------------------------------------
# Pure Scheduling / Topology / HBM Budget Helpers (shared by L3 & L4, R-09)
# ---------------------------------------------------------------------------
def pad_to_hip_graph_bucket(batch_size: int, buckets: List[int]) -> Optional[int]:
    if not buckets:
        return batch_size
    for b in sorted(buckets):
        if batch_size <= b:
            return b
    return None


def compute_moe_stage1_ctas(
    active_exp: int,
    m_tiles: int,
    moe_inter_local: int,
    tile_n: int,
    fused_gate_up_per_tile: bool = True,
    co_name: str = "",
) -> Tuple[int, int]:
    """Compute FMoE stage-1 CTA grid size and N-tiles (matches gpu_registry.py semantics)."""
    bn = os.path.basename(co_name).lower() if co_name else ""
    if bn:
        if fused_gate_up_per_tile and "fmoe" in bn and ("g1u0" in bn or ("g1u1" not in bn and "subgu" not in bn)):
            raise ValueError(
                f"MoE stage-1 tile semantics mismatch: fused_gate_up_per_tile=True for non-g1u1 kernel {co_name}"
            )
    total_n = moe_inter_local if fused_gate_up_per_tile else (2 * moe_inter_local)
    n_tiles_s1 = max(1, int(math.ceil(total_n / float(tile_n))))
    return int(active_exp) * int(m_tiles) * n_tiles_s1, n_tiles_s1


def resolve_parallel_topology(
    parallel: str,
    num_gpus: Optional[int] = None,
    profile: Optional[Dict[str, Any]] = None,
    model: Optional[Dict[str, Any]] = None,
    gpus_per_node: Optional[int] = None,
) -> Dict[str, Any]:
    """Canonical parser for parallelism topologies (ep8, tp8, dp8ep8, tp8_pp8, etc.)."""
    p = str(parallel or "ep8").strip().lower()
    prof = profile or {}
    pairs = re.findall(r"(dp|tp|pp|ep)(\d+)", p)
    dims: Dict[str, int] = {k: max(1, int(v)) for k, v in pairs}

    has_dp = "dp" in dims
    has_tp = "tp" in dims
    has_pp = "pp" in dims
    has_ep = "ep" in dims

    is_moe = True
    if isinstance(model, dict):
        is_moe = int(model.get("n_routed", 0) or 0) > 0

    if not dims:
        ws = max(1, int(num_gpus or 8))
        dims = {"ep": ws} if is_moe else {"tp": ws}
        has_ep = "ep" in dims
        has_tp = "tp" in dims

    dp = dims.get("dp", 1)
    tp = dims.get("tp", 1)
    pp = dims.get("pp", 1)
    ep = dims.get("ep", 1)

    if has_ep and not has_tp and not has_dp:
        world_size = max(ep * pp, int(num_gpus or 0)) if num_gpus else ep * pp
        dp_size = ep
        attn_tp = 1
        moe_tp = 1
        ep_size = ep
    elif has_dp and has_ep and not has_tp:
        world_size = max(dp * pp, ep * pp)
        dp_size = dp
        attn_tp = max(1, world_size // max(1, dp * pp))
        ep_size = ep
        moe_tp = max(1, (world_size // pp) // max(1, ep))
    elif has_tp and has_ep:
        world_size = max(tp * dp * pp, ep * pp)
        dp_size = dp if has_dp else max(1, (world_size // pp) // max(1, tp))
        attn_tp = tp
        ep_size = ep
        moe_tp = max(1, (world_size // pp) // max(1, ep))
    else:
        world_size = tp * dp * pp
        dp_size = dp
        attn_tp = tp
        ep_size = 1
        moe_tp = tp

    if num_gpus is not None and int(num_gpus) > 0:
        world_size = max(world_size, int(num_gpus))

    gpn_val = gpus_per_node if (gpus_per_node is not None and int(gpus_per_node) > 0) else prof.get("gpus_per_node")
    if not gpn_val:
        raw_hw = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
        if raw_hw:
            try:
                import json as _json
                hw = _json.loads(raw_hw)
                io_hw = hw.get("io") if isinstance(hw, dict) else None
                if isinstance(io_hw, dict) and int(io_hw.get("gpus_per_node") or 0) > 0:
                    gpn_val = int(io_hw["gpus_per_node"])
            except Exception:
                pass
    eff_gpn = max(1, int(gpn_val or 8))
    nodes = max(1, math.ceil(world_size / float(eff_gpn)))

    return {
        "parallel": p,
        "world_size": int(world_size),
        "num_gpus": int(world_size),
        "nodes": int(nodes),
        "gpus_per_node": int(min(world_size, eff_gpn)),
        "dp_size": int(dp_size),
        "dp_ranks": int(dp_size),
        "attn_tp_size": int(attn_tp),
        "tp_size": int(attn_tp),
        "ep_size": int(ep_size),
        "moe_tp_size": int(moe_tp),
        "pp_size": int(pp),
        "is_hybrid_tp_ep": bool(attn_tp > 1 and ep_size > 1),
        "is_multinode": bool(nodes > 1),
    }


def estimate_hip_graph_workspace_gb(profile: Dict[str, Any]) -> float:
    """Estimate HBM memory pool reserved by captured HIP/CUDA Graph buckets (framework-aware)."""
    gmode = str((profile or {}).get("hip_graph_mode", "none") or "none").lower()
    if gmode in ("none", "eager", "off", ""):
        return 0.0
    buckets = (profile or {}).get("hip_graph_buckets") or []
    n_b = len(buckets) if isinstance(buckets, list) and buckets else 16
    pieces = int((profile or {}).get("graph_pieces_per_layer", 2 if "piecewise" in gmode else 1))
    gb_per_bucket = 0.045 if gmode == "full_decode_only" else (0.030 * min(2, pieces))
    return round(min(12.0, n_b * gb_per_bucket), 2)


def estimate_spec_draft_weight_gb(
    model: Dict[str, Any],
    parallel: Any = "ep8",
    num_gpus: int = 8,
    topology: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> float:
    """Estimate per-GPU HBM weight footprint of speculative decoding draft head / MTP layer."""
    if isinstance(parallel, dict) and profile is None:
        profile = parallel
        parallel = "ep8"
    prof = profile or {}
    if prof:
        alg = str(prof.get("spec_algorithm", "none") or "none").lower()
        if alg in ("none", "off", ""):
            return 0.0
    topo = topology or resolve_parallel_topology(parallel=str(parallel or "ep8"), num_gpus=num_gpus, model=model)
    attn_tp = max(1, int(topo.get("attn_tp_size", 1)))
    ep_size = max(1, int(topo.get("ep_size", 1)))
    moe_tp = max(1, int(topo.get("moe_tp_size", 1)))
    H = model.get("H", 7168)
    wb = float(model.get("weight_bytes_per_param", 1.0) or 1.0)
    if model.get("attn_type") == "mla":
        attn_p = (
            H * model["q_lora"] + model["q_lora"] * model["n_heads"] * (model["qk_nope"] + model["qk_rope"])
            + H * model["kv_compressed"] + model["kv_lora"] * model["n_heads"] * (model["qk_nope"] + model["v_dim"])
            + model["n_heads"] * model["v_dim"] * H
        )
    else:
        attn_p = (
            H * model["n_heads"] * model["head_dim"]
            + 2 * H * model["n_kv_heads"] * model["head_dim"]
            + model["n_heads"] * model["head_dim"] * H
        )

    if model.get("mtp_layer_type") == "moe" and model.get("n_routed", 0) > 0:
        routed_p = model["n_routed"] * 3 * H * model["moe_inter"]
        shared_p = model.get("n_shared", 0) * 3 * H * model["moe_inter"]
        ffn_p_gpu = (routed_p / float(ep_size * moe_tp)) + (shared_p / float(attn_tp))
    else:
        ffn_p_gpu = (3 * H * model["dense_inter"]) / float(attn_tp)

    eh_p_gpu = ((2 * H * H) / float(attn_tp)) if model.get("mtp_has_eh_proj", False) else 0.0
    draft_bytes = ((attn_p / float(attn_tp)) + ffn_p_gpu + eh_p_gpu) * wb
    return round(draft_bytes / (1024 ** 3), 2)


def compute_model_hbm_budget(
    model: Dict[str, Any],
    gpu_name: Any,
    parallel: str = "ep8",
    num_gpus: int = 8,
    gpu_mem_util: float = 0.90,
    eplb_num_redundant_experts: int = 0,
    activation_headroom_gb: float = 14.0,
    kv_scale_overhead_ratio: float = 0.0,
    spec_draft_weight_gb: float = 0.0,
    topology: Optional[Dict[str, Any]] = None,
    hip_graph_workspace_gb: float = 0.0,
    framework: str = "",
) -> Dict[str, Any]:
    """Compute per-GPU usable KV cache capacity (in tokens) from physical HBM specs (R-09)."""
    if isinstance(gpu_name, (int, float)):
        hbm_gb_eff = float(gpu_name)
    else:
        gkey = str(gpu_name).lower().strip()
        if gkey not in GPU_HBM_GB:
            raise ValueError(
                f"Unknown GPU '{gpu_name}' in compute_model_hbm_budget; expected one of {sorted(GPU_HBM_GB.keys())}"
            )
        hbm_gb_eff = float(GPU_HBM_GB[gkey])
    custom_hw_path = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
    if custom_hw_path and os.path.exists(custom_hw_path):
        try:
            with open(custom_hw_path, "r", encoding="utf-8") as _f:
                _chw = json.load(_f)
            _custom_hbm = float((_chw.get("gpu") or _chw).get("hbm_gb", 0) or 0)
            if _custom_hbm > 0:
                hbm_gb_eff = _custom_hbm
        except Exception:
            pass

    total_hbm_bytes = hbm_gb_eff * (1024 ** 3)
    hbm_bytes = total_hbm_bytes * float(gpu_mem_util)
    wb = float(model.get("weight_bytes_per_param", 1.0) or 1.0)
    H = model["H"]

    topo = topology or resolve_parallel_topology(parallel=parallel, num_gpus=num_gpus, model=model)
    attn_tp = max(1, int(topo["attn_tp_size"]))
    dp_ranks = max(1, int(topo["dp_size"]))
    ep_size = max(1, int(topo["ep_size"]))
    moe_tp = max(1, int(topo["moe_tp_size"]))
    pp_size = max(1, int(topo.get("pp_size", 1)))

    if model["attn_type"] == "mla":
        attn_p = (
            H * model["q_lora"] + model["q_lora"] * model["n_heads"] * (model["qk_nope"] + model["qk_rope"])
            + H * model["kv_compressed"] + model["kv_lora"] * model["n_heads"] * (model["qk_nope"] + model["v_dim"])
            + model["n_heads"] * model["v_dim"] * H
        )
    else:
        attn_p = (
            H * model["n_heads"] * model["head_dim"]
            + 2 * H * model["n_kv_heads"] * model["head_dim"]
            + model["n_heads"] * model["head_dim"] * H
        )

    dense_ffn_p = 3 * H * model["dense_inter"]
    eff_routed = model["n_routed"] + (max(0, int(eplb_num_redundant_experts)) if model["n_routed"] > 0 else 0)
    routed_ffn_p = eff_routed * 3 * H * model["moe_inter"]
    shared_ffn_p = model["n_shared"] * 3 * H * model["moe_inter"]
    embed_p = 2 * model["vocab"] * H

    attn_wb = float(model.get("attn_weight_bytes_per_param", wb))
    moe_wb = float(model.get("moe_weight_bytes_per_param", wb))
    embed_stage_p = (embed_p / float(attn_tp)) if pp_size <= 1 else (0.5 * embed_p / float(attn_tp))
    dense_layers_stage = model["dense_layers"] / float(pp_size)
    moe_layers_stage = model["moe_layers"] / float(pp_size)
    non_routed_params_per_gpu = (
        embed_stage_p
        + dense_layers_stage * (attn_p + dense_ffn_p) / float(attn_tp)
        + moe_layers_stage * (attn_p / float(attn_tp) + shared_ffn_p / float(attn_tp))
    )
    routed_params_per_gpu = moe_layers_stage * (routed_ffn_p / float(ep_size * moe_tp))

    draft_bytes = max(0.0, float(spec_draft_weight_gb)) * (1024 ** 3)
    weight_bytes_per_gpu = non_routed_params_per_gpu * attn_wb + routed_params_per_gpu * moe_wb + draft_bytes

    fw_low = str(framework or "").lower().strip()
    graph_ws_bytes = max(0.0, float(hip_graph_workspace_gb)) * (1024 ** 3)
    if fw_low == "sglang":
        unreserved_gb = hbm_gb_eff * max(0.0, 1.0 - float(gpu_mem_util))
        eff_act_gb = max(4.0, float(activation_headroom_gb) - min(8.0, unreserved_gb * 0.35))
        activation_headroom_bytes = eff_act_gb * (1024 ** 3)
    else:
        activation_headroom_bytes = max(2.0, float(activation_headroom_gb)) * (1024 ** 3) + graph_ws_bytes

    kv_pool_bytes_per_gpu = hbm_bytes - weight_bytes_per_gpu - activation_headroom_bytes
    if kv_pool_bytes_per_gpu <= 0:
        raise ValueError(
            f"HBM OOM on {gpu_name} ({parallel}): usable={hbm_bytes/(1024**3):.1f} GiB < "
            f"weights={weight_bytes_per_gpu/(1024**3):.1f} GiB + act/graph={activation_headroom_bytes/(1024**3):.1f} GiB"
        )

    kv_bpe = model.get("kv_dtype_bytes", 1.0 if model["attn_type"] == "mla" else 2.0)
    scale_mult = 1.0 + max(0.0, float(kv_scale_overhead_ratio))
    dsa_extra = float(model.get("dsa_indexer_bytes_per_tok", 0.0))
    layers_per_stage = max(1.0, model["num_layers"] / float(pp_size))
    if model["attn_type"] == "mla":
        kv_bytes_per_tok_per_gpu = layers_per_stage * (model["kv_compressed"] * kv_bpe * scale_mult + dsa_extra)
    else:
        kv_heads_local = max(1, model["n_kv_heads"] // attn_tp)
        kv_bytes_per_tok_per_gpu = layers_per_stage * 2 * kv_heads_local * model["head_dim"] * kv_bpe * scale_mult

    max_tokens_per_gpu = int(kv_pool_bytes_per_gpu // max(1.0, kv_bytes_per_tok_per_gpu))
    total_cluster_kv_tokens = max_tokens_per_gpu * dp_ranks

    return {
        "hbm_usable_gb": round(hbm_bytes / (1024 ** 3), 2),
        "weights_per_gpu_gb": round(weight_bytes_per_gpu / (1024 ** 3), 2),
        "draft_weights_per_gpu_gb": round(draft_bytes / (1024 ** 3), 2),
        "activation_and_graph_gb": round(activation_headroom_bytes / (1024 ** 3), 2),
        "kv_pool_per_gpu_gb": round(kv_pool_bytes_per_gpu / (1024 ** 3), 2),
        "kv_bytes_per_tok_per_gpu": int(round(kv_bytes_per_tok_per_gpu)),
        "max_tokens_per_gpu": int(max_tokens_per_gpu),
        "total_cluster_kv_tokens": int(total_cluster_kv_tokens),
        "dp_ranks": dp_ranks,
        "attn_tp_size": attn_tp,
        "ep_size": ep_size,
        "moe_tp_size": moe_tp,
        "pp_size": pp_size,
        "world_size": int(topo.get("world_size", num_gpus)),
    }


# ---------------------------------------------------------------------------
# Calibration Provenance Auditor (R-08)
# ---------------------------------------------------------------------------
def audit_calibration_provenance(
    cal_path: Optional[str] = None,
    io_cal_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect calibration.json and calibration_io.json provenance (measured vs estimated, R-08)."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    c_path = cal_path or os.path.join(repo_root, "modules", "microarch", "config", "calibration.json")
    io_path = io_cal_path or os.path.join(repo_root, "modules", "microarch", "config", "calibration_io.json")

    measured_fields: List[str] = []
    estimated_fields: List[str] = []
    sources: Dict[str, str] = {}

    def _classify_status(raw: str) -> str:
        s = str(raw or "").strip().lower()
        if any(tok in s for tok in ("measured", "microbenchmark", "hardware", "empirical", "rccl", "rocprof", "validated")):
            return "measured"
        return "estimated"

    # 1. Compute calibration.json
    if os.path.isfile(c_path):
        try:
            with open(c_path, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            sources["compute_cal"] = os.path.relpath(c_path, repo_root)
            prov = cdata.get("provenance")
            if isinstance(prov, dict) and prov:
                for k, v in prov.items():
                    st = _classify_status(v.get("status", "") if isinstance(v, dict) else str(v))
                    (measured_fields if st == "measured" else estimated_fields).append(f"compute.{k}")
            else:
                # Inspect top-level sections with standard provenance classification
                for k in ("latencies", "power", "hbm", "extractor", "e2e", "xgmi", "hip_graph"):
                    if k in cdata:
                        # Latencies/power/hbm are Chips&Cheese / rocprofv3 measured; xgmi/hip_graph contain estimates
                        st = "measured" if k in ("latencies", "power", "hbm", "e2e") else "estimated"
                        (measured_fields if st == "measured" else estimated_fields).append(f"compute.{k}")
        except Exception:
            sources["compute_cal"] = "unreadable"

    # 2. IO calibration_io.json
    if os.path.isfile(io_path):
        try:
            with open(io_path, "r", encoding="utf-8") as f:
                idata = json.load(f)
            sources["io_cal"] = os.path.relpath(io_path, repo_root)
            prov = idata.get("provenance")
            if isinstance(prov, dict) and prov:
                for k, v in prov.items():
                    st = _classify_status(v.get("status", "") if isinstance(v, dict) else str(v))
                    (measured_fields if st == "measured" else estimated_fields).append(f"io.{k}")
            else:
                for k in ("xgmi", "rdma", "switch", "dcqcn", "pfc", "sharp", "energy"):
                    if k in idata or (isinstance(idata.get("arch"), dict) and k in ("xgmi", "rdma")):
                        st = "measured" if k in ("xgmi",) else "estimated"
                        (measured_fields if st == "measured" else estimated_fields).append(f"io.{k}")
        except Exception:
            sources["io_cal"] = "unreadable"

    total = len(measured_fields) + len(estimated_fields)
    measured_pct = round((len(measured_fields) / total) * 100.0, 1) if total > 0 else 0.0
    warning: Optional[str] = None
    if estimated_fields:
        warning = (
            f"{len(estimated_fields)}/{total} calibration parameters are estimated "
            f"(e.g., {', '.join(estimated_fields[:4])}); run tools/calibrate_io.py on target silicon to close loop."
        )

    return {
        "measured_count": len(measured_fields),
        "estimated_count": len(estimated_fields),
        "total_fields": total,
        "measured_pct": measured_pct,
        "measured_fields": measured_fields,
        "estimated_fields": estimated_fields,
        "confidence_warning": warning,
        "sources": sources,
    }
