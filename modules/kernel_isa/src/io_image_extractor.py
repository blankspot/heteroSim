"""
modules/kernel_isa/src/io_image_extractor.py — Unified Inference Image Ground-Truth Extractor
(M0 Inventory + MORI EPv2 / AITER FlyDSL MegaMoE + all_reduce.co & -g DWARF Comm-IR).

Consolidates the former `mori_megamoe_extractor.py` and `dwarf_comm_extractor.py` against a
single cached JSON file: `modules/kernel_isa/config/io_image_ground_truth.json` (so runtime
simulation never requires Docker).

Provides:
  - `load_io_image_ground_truth()`, `load_m0_inventory()`,
    `load_extracted_image_profiles()`, `load_extracted_real_comm_ir()`
  - `lookup_flydsl_megamoe_tuning(...)` (bucket round-up matching FlyDSL EP8 JSON semantics)
  - `MODEL_TEMPLATES`, `build_model_layer_graph(...)` (S2 static DAG & validation)
  - `lower_comm_ir_to_htr(...)` (lowers extracted `all_reduce_co` / `mori_epv2_dwarf` to `.htr`)
  - `extract_all_from_docker_image(...)` & CLI `--extract-from-image <tag>`
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_IMAGE = "lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915"
DEFAULT_GROUND_TRUTH_PATH = os.path.join(
    REPO_ROOT, "modules", "kernel_isa", "config", "io_image_ground_truth.json"
)

# ---------------------------------------------------------------------------
# S2 Model Layer Templates (HF config.json-aligned defaults)
# ---------------------------------------------------------------------------
MODEL_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "deepseek-v3-r1": {
        "model_id": "deepseek-v3-r1",
        "label": "DeepSeek-V3 / R1 (671B MoE)",
        "hidden_size": 7168,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hidden_layers": 61,
        "dtype": "fp8",
        "source": "public HF config.json defaults",
    },
    "deepseek-v4-flash": {
        "model_id": "deepseek-v4-flash",
        "label": "DeepSeek-V4 Flash (FlyDSL EP8)",
        "hidden_size": 7168,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hidden_layers": 48,
        "dtype": "fp8_ocp",
        "source": "aligned with FlyDSL gfx950 EP8 local_expert_num=48 topk=6",
    },
    "kimi-k2.5": {
        "model_id": "kimi-k2.5",
        "label": "Kimi-K2.5 / K2.6 (MoE)",
        "hidden_size": 7168,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hidden_layers": 61,
        "dtype": "fp8",
        "source": "public MoE architecture template",
    },
    "qwen3-235b": {
        "model_id": "qwen3-235b",
        "label": "Qwen3-235B-A22B (MoE)",
        "hidden_size": 4096,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "n_shared_experts": 0,
        "num_hidden_layers": 94,
        "dtype": "bf16",
        "source": "public HF config.json defaults",
    },
}

_CACHE: Dict[str, Dict[str, Any]] = {}


def load_io_image_ground_truth(path: str = DEFAULT_GROUND_TRUTH_PATH) -> Dict[str, Any]:
    """Load the unified cached Docker-image ground-truth JSON (zero Docker required)."""
    if path in _CACHE:
        return _CACHE[path]
    if not os.path.exists(path):
        return {
            "schema": "hsim.io_image_ground_truth.v1",
            "present": False,
            "source_image": "",
            "source_commits": {},
            "m0_inventory": {},
            "flydsl_megamoe_tuning": {"dispatch": [], "combine": []},
            "flydsl_kernel_signatures": {"present": False},
            "mori_epv2_signatures": {"present": False},
            "mori_sdma_signatures": {},
            "dwarf_probe": {},
            "all_reduce_co": {},
            "mori_epv2_dwarf": {},
            "sglang_mori_audit": {},
        }
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("present", True)
    _CACHE[path] = data
    return data


def load_m0_inventory(path: str = DEFAULT_GROUND_TRUTH_PATH) -> Dict[str, Any]:
    gt = load_io_image_ground_truth(path)
    inv = dict(gt.get("m0_inventory") or {})
    inv.setdefault("present", bool(inv))
    return inv


def load_extracted_image_profiles(path: str = DEFAULT_GROUND_TRUTH_PATH) -> Dict[str, Any]:
    """Backward-compatible view exposing FlyDSL/MORI signatures & tuning tables."""
    gt = load_io_image_ground_truth(path)
    return {
        "schema": gt.get("schema", "hsim.io_image_ground_truth.v1"),
        "present": gt.get("present", True),
        "extracted_at": gt.get("extracted_at", ""),
        "source_image": gt.get("source_image", ""),
        "source_commits": gt.get("source_commits") or {},
        "flydsl_megamoe_tuning": gt.get("flydsl_megamoe_tuning") or {"dispatch": [], "combine": []},
        "flydsl_kernel_signatures": gt.get("flydsl_kernel_signatures") or {"present": False},
        "mori_epv2_signatures": gt.get("mori_epv2_signatures") or {"present": False},
        "mori_cco_present": bool(gt.get("mori_cco_present", False)),
        "mori_sdma_signatures": gt.get("mori_sdma_signatures") or {},
        "dwarf_probe": gt.get("dwarf_probe") or {},
    }


def load_extracted_real_comm_ir(path: str = DEFAULT_GROUND_TRUTH_PATH) -> Dict[str, Any]:
    """Backward-compatible view exposing extracted `all_reduce.co` + MORI EPv2 DWARF Comm-IR."""
    gt = load_io_image_ground_truth(path)
    return {
        "schema": gt.get("schema", "hsim.io_image_ground_truth.v1"),
        "present": gt.get("present", True),
        "extracted_at": gt.get("extracted_at", ""),
        "source_image": gt.get("source_image", ""),
        "all_reduce_co": gt.get("all_reduce_co") or {},
        "mori_epv2_dwarf": gt.get("mori_epv2_dwarf") or {},
        "sglang_mori_audit": gt.get("sglang_mori_audit") or {},
    }


# ---------------------------------------------------------------------------
# FlyDSL Tuning Lookup & S2 Model Layer Templates
# ---------------------------------------------------------------------------
def _normalize_flydsl_dtype(dtype: str, phase: str) -> str:
    if phase == "combine":
        return "bf16"
    d = str(dtype or "").lower().strip()
    return "fp8_ocp" if d == "fp8" else d


def lookup_flydsl_megamoe_tuning(
    phase: str,
    dtype: str,
    hidden_dim: int,
    topk: int,
    num_tokens: int,
    local_expert_num: int = 48,
    zero_copy: bool = False,
    profiles_path: str = DEFAULT_GROUND_TRUTH_PATH,
) -> Dict[str, Any]:
    """Lookup best (block_num, warp_num_per_block) from extracted MI355X EP8 FlyDSL table."""
    prof = load_extracted_image_profiles(profiles_path)
    tuning = prof.get("flydsl_megamoe_tuning") or {}
    phase_norm = "combine" if str(phase).lower() == "combine" else "dispatch"
    rules: List[Dict[str, Any]] = list(tuning.get(phase_norm) or [])
    dtype_norm = _normalize_flydsl_dtype(dtype, phase_norm)

    def _matches_shape(row: Dict[str, Any], req_exp: bool, req_zc: bool) -> bool:
        if str(row.get("dtype", "")).lower() != dtype_norm:
            return False
        if int(row.get("hidden_dim", -1)) != int(hidden_dim):
            return False
        if int(row.get("topk", -1)) != int(topk):
            return False
        if req_exp and int(row.get("local_expert_num", -1)) != int(local_expert_num):
            return False
        if phase_norm == "combine" and req_zc and bool(row.get("zero_copy", False)) != bool(zero_copy):
            return False
        return True

    candidates = [r for r in rules if _matches_shape(r, True, True)]
    match_tier = "exact_shape"
    if not candidates:
        candidates = [r for r in rules if _matches_shape(r, False, True)]
        match_tier = "shape_relaxed_experts"
    if not candidates:
        candidates = [r for r in rules if _matches_shape(r, False, False)]
        match_tier = "shape_relaxed_experts_zc"

    if candidates:
        candidates.sort(key=lambda r: int(r.get("num_tokens", 0)))
        picked = next((r for r in candidates if int(r.get("num_tokens", 0)) >= int(num_tokens)), candidates[-1])
        bucket = int(picked.get("num_tokens", 0))
        return {
            "source": "flydsl_gfx950_mi355x_IntraNode_ep8.json",
            "phase": phase_norm,
            "requested_dtype": dtype,
            "resolved_dtype": dtype_norm,
            "requested_num_tokens": int(num_tokens),
            "bucket_num_tokens": bucket,
            "block_num": int(picked["block_num"]),
            "warp_num_per_block": int(picked["warp_num_per_block"]),
            "local_expert_num": int(picked.get("local_expert_num", local_expert_num)),
            "zero_copy": bool(picked.get("zero_copy", zero_copy)),
            "matched_exact": (match_tier == "exact_shape" and bucket >= int(num_tokens)),
            "match_tier": match_tier,
        }

    return {
        "source": "heuristic_fallback",
        "phase": phase_norm,
        "requested_dtype": dtype,
        "resolved_dtype": dtype_norm,
        "requested_num_tokens": int(num_tokens),
        "bucket_num_tokens": int(num_tokens),
        "block_num": 80 if int(num_tokens) <= 64 else 128,
        "warp_num_per_block": 4,
        "local_expert_num": int(local_expert_num),
        "zero_copy": bool(zero_copy),
        "matched_exact": False,
        "match_tier": "fallback_unmatched",
    }


def build_model_layer_graph(
    model_id: str,
    hf_config: Optional[Dict[str, Any]] = None,
    ep_size: int = 8,
    tp_size: int = 1,
    tokens_per_rank: int = 32,
    fused_megamoe: bool = True,
    profiles_path: str = DEFAULT_GROUND_TRUTH_PATH,
) -> Dict[str, Any]:
    """Build a statically validated S2 MoE transformer layer graph from template or HF config."""
    base = dict(MODEL_TEMPLATES.get(model_id, MODEL_TEMPLATES["deepseek-v3-r1"]))
    if hf_config:
        for dst, keys in (
            ("hidden_size", ("hidden_size", "hidden_dim")),
            ("n_routed_experts", ("n_routed_experts", "num_routed_experts", "num_experts")),
            ("num_experts_per_tok", ("num_experts_per_tok", "top_k", "topk")),
            ("moe_intermediate_size", ("moe_intermediate_size", "moe_inter_dim", "intermediate_size")),
            ("n_shared_experts", ("n_shared_experts", "num_shared_experts")),
            ("num_hidden_layers", ("num_hidden_layers",)),
        ):
            for k in keys:
                if k in hf_config and hf_config[k] is not None:
                    base[dst] = int(hf_config[k])
                    break
        if hf_config.get("dtype"):
            base["dtype"] = str(hf_config["dtype"])
        if model_id not in MODEL_TEMPLATES:
            base["model_id"] = model_id
            base["label"] = f"Custom HF Config ({model_id})"
            base["source"] = "user hf_config"

    ep = max(1, int(ep_size))
    tp = max(1, int(tp_size))
    hidden = int(base["hidden_size"])
    experts = int(base["n_routed_experts"])
    topk = int(base["num_experts_per_tok"])
    local_experts = max(1, experts // ep)
    dtype = str(base.get("dtype", "fp8"))

    disp_tuning = lookup_flydsl_megamoe_tuning(
        "dispatch", dtype, hidden, topk, tokens_per_rank, local_expert_num=local_experts, profiles_path=profiles_path
    )
    comb_tuning = lookup_flydsl_megamoe_tuning(
        "combine", dtype, hidden, topk, tokens_per_rank, local_expert_num=local_experts, profiles_path=profiles_path
    )

    nodes: List[Dict[str, Any]] = [
        {"id": "attention", "kind": "compute", "op": "mla_or_gqa_attention", "is_comm": False},
    ]
    if tp > 1:
        nodes.append({
            "id": "tp_allreduce_attn",
            "kind": "comm",
            "op": "custom_allreduce_1stage",
            "is_comm": True,
            "ranks": tp,
            "bytes_per_rank": int(tokens_per_rank * hidden * (2 if dtype == "bf16" else 1)),
        })
    nodes.append({"id": "router", "kind": "compute", "op": "moe_topk_router", "is_comm": False, "topk": topk})

    if fused_megamoe:
        nodes.append({
            "id": "megamoe_persistent_dispatch_gemm_combine",
            "kind": "fused_compute_comm",
            "op": "aiter_megamoe_fused",
            "is_comm": True,
            "ranks": ep,
            "block_num": disp_tuning["block_num"],
            "warps_per_block": disp_tuning["warp_num_per_block"],
            "local_experts": local_experts,
            "shared_experts": int(base.get("n_shared_experts", 0)),
        })
    else:
        nodes.extend([
            {
                "id": "ep_dispatch",
                "kind": "comm",
                "op": "mori_ep_dispatch",
                "is_comm": True,
                "ranks": ep,
                "block_num": disp_tuning["block_num"],
                "warps_per_block": disp_tuning["warp_num_per_block"],
            },
            {
                "id": "expert_gemm",
                "kind": "compute",
                "op": "grouped_moe_gemm1_gemm2",
                "is_comm": False,
                "local_experts": local_experts,
                "moe_intermediate_size": int(base["moe_intermediate_size"]),
            },
            {
                "id": "ep_combine",
                "kind": "comm",
                "op": "mori_ep_combine",
                "is_comm": True,
                "ranks": ep,
                "block_num": comb_tuning["block_num"],
                "warps_per_block": comb_tuning["warp_num_per_block"],
            },
        ])
    nodes.append({"id": "residual", "kind": "compute", "op": "residual_rmsnorm", "is_comm": False})

    edges = [[nodes[i]["id"], nodes[i + 1]["id"]] for i in range(len(nodes) - 1)]
    comm_nodes = [n for n in nodes if n["is_comm"]]
    expected_comm = (1 if tp > 1 else 0) + (1 if fused_megamoe else 2)
    expected_waves = disp_tuning["block_num"] * disp_tuning["warp_num_per_block"]
    validation_passed = (
        len(comm_nodes) == expected_comm
        and expected_waves > 0
        and experts >= ep
        and topk <= experts
    )

    return {
        "schema": "hsim.model_layer_graph.v1",
        "model": base,
        "parallelism": {"ep_size": ep, "tp_size": tp, "local_experts_per_rank": local_experts},
        "tokens_per_rank": int(tokens_per_rank),
        "fused_megamoe": bool(fused_megamoe),
        "nodes": nodes,
        "edges": edges,
        "tuning_match": {"dispatch": disp_tuning, "combine": comb_tuning},
        "validation": {
            "comm_node_count": len(comm_nodes),
            "expected_comm_nodes": expected_comm,
            "expected_waves_per_rank": expected_waves,
            "validation_passed": validation_passed,
        },
    }


# ---------------------------------------------------------------------------
# Comm-IR Lowering to Executable Multi-Rank `.htr`
# ---------------------------------------------------------------------------
def lower_comm_ir_to_htr(
    kernel_key: str,
    out_dir: str,
    *,
    num_ranks: int = 4,
    wgs_per_rank: int = 2,
    waves_per_wg: int = 4,
    hw_id: str = "cdna4_mi355x_xgmi",
    ir_path: str = DEFAULT_GROUND_TRUTH_PATH,
) -> Dict[str, Any]:
    """Lower real container-extracted Comm-IR (`all_reduce_co` or `mori_epv2_dwarf`) to `.htr`."""
    from contracts import build_scaleup_switch_topology, build_system_topology
    from modules.microarch.python.fabric_topology import write_fabric_topology

    os.makedirs(out_dir, exist_ok=True)
    data = load_extracted_real_comm_ir(ir_path)
    if kernel_key not in ("all_reduce_co", "mori_epv2_dwarf"):
        raise ValueError(f"Unsupported kernel_key: {kernel_key!r}")

    R = max(2, int(num_ranks))
    topo_arch = "mi300x" if hw_id == "cdna3_mi300x_xgmi" else "mi355x"
    cpu_arch = "mi300x-8g" if topo_arch == "mi300x" else "mi355x-8g"
    topo = (
        build_scaleup_switch_topology(arch=topo_arch, gpus=R)
        if hw_id == "scaleup_nvlink_switch"
        else build_system_topology(arch=topo_arch, gpus=R, nodes=1, gpus_per_node=R, include_scale_out=False)
    )
    routes_path = os.path.join(out_dir, "fabric_routes.json")
    write_fabric_topology(routes_path, topo)

    htr_path = os.path.join(out_dir, f"{kernel_key}.htr")

    # Unified CO-Backbone frontend: lift real `.co` binary directly when available.
    try:
        from modules.kernel_isa.src.gpu_registry import REPO_ROOT as _REPO_ROOT
        from modules.kernel_isa.src.lockstep_layer import (
            lift_real_co_for_lockstep,
            resolve_real_co_for_role,
        )

        real_co_path = ""
        if kernel_key == "all_reduce_co":
            cand = os.path.join(_REPO_ROOT, "modules", "kernel_isa", "assets", "real_aiter_co", "all_reduce.co")
            if os.path.isfile(cand):
                real_co_path = cand
            else:
                p, _ = resolve_real_co_for_role("allreduce_rmsnorm", topo_arch)
                if p and os.path.isfile(p):
                    real_co_path = p
        elif kernel_key == "mori_epv2_dwarf":
            p, _ = resolve_real_co_for_role("mori_dispatch", topo_arch)
            if p and os.path.isfile(p):
                real_co_path = p

        if real_co_path:
            lifted = lift_real_co_for_lockstep(
                co_path=real_co_path,
                out_htr_path=htr_path,
                kernel_name=kernel_key,
                role="comm",
                num_gpus=R,
                per_rank_ctas=[max(1, int(wgs_per_rank))] * R,
                waves_per_cta=max(1, int(waves_per_wg)),
                xcds_per_gpu=1,
                loop_iters=2,
                comm_pattern="allreduce_1stage" if kernel_key == "all_reduce_co" else "ep_dispatch",
                payload_bytes_per_rank=65536,
                gfx_arch="gfx942" if topo_arch == "mi300x" else "gfx950",
                strict_binding=True,
                template_policy="parametric_real_co",
            )
            return {
                "kernel_key": kernel_key,
                "htr_path": htr_path,
                "routes_path": routes_path,
                "cpu_arch": cpu_arch,
                "num_ranks": R,
                "source_schema": data.get("schema", ""),
                "frontend": str(lifted.get("frontend") or "unified_co_backbone_v1"),
                "co_source": lifted.get("co_source", ""),
                "binding_check": lifted.get("binding_check"),
            }
    except Exception:
        pass

    GPU_SHIFT = 40
    DATA_OFF = 0x0800000000
    FLAG_OFF = 0x0FC0000000
    LINE = 128

    lines: List[str] = [
        f"# Lowered from real extracted Comm-IR: {kernel_key} ({data.get('source_image', '')})",
        f"# ranks={R} wgs_per_rank={wgs_per_rank} waves_per_wg={waves_per_wg}",
    ]

    if kernel_key == "all_reduce_co":
        cnt = ((data.get("all_reduce_co") or {}).get("counts") or {})
        n_ld = max(2, min(16, int(cnt.get("buffer_or_global_load", 8))))
        n_st = max(1, min(8, int(cnt.get("buffer_or_global_store", 4))))
        n_alu = max(2, min(16, int(cnt.get("valu_add_reduce", 8))))
        for r in range(R):
            for u in range(wgs_per_rank):
                lines.append(f"WG gpu={r} vgprs=96 sgprs=64 lds=16384")
                for w in range(waves_per_wg):
                    lines.append("  WAVE")
                    base_off = DATA_OFF + (u * waves_per_wg + w) * n_ld * LINE
                    lines.append(f"    SMEM 0x{DATA_OFF + w * 16:x}")
                    for i in range(n_ld):
                        peer_r = (r + 1 + (i % (R - 1))) % R
                        lines.append(f"    LD 0x{base_off + i * LINE:x} 2 sc0 peer={peer_r} vc=lat")
                    lines.append("    WAITCNT 0 -1")
                    for _ in range(n_alu):
                        lines.append("    ALU 4")
                    for i in range(n_st):
                        peer_r = (r + 1) % R
                        lines.append(f"    ST 0x{base_off + i * LINE:x} 2 sc0 peer={peer_r} vc=lat")
                    if u == 0 and w == 0:
                        sig_peer = (r + 1) % R
                        sig_self = ((r << GPU_SHIFT) | (FLAG_OFF + 0x100))
                        lines.append(f"    ST 0x{FLAG_OFF + 0x100:x} 1 sc0 peer={sig_peer} signal=1 vc=lat")
                        lines.append("    FENCE scope=wg sem=rel")
                        lines.append(f"    LABEL wait_ar_{r}")
                        lines.append(f"    CBR wait_ar_{r} wait=0x{sig_self:x} until=1 op=ge timeout=50000")
                    else:
                        lines.append("    BARRIER")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")
    else:
        for r in range(R):
            next_r = (r + 1) % R
            for u in range(wgs_per_rank):
                lines.append(f"WG gpu={r} vgprs=96 sgprs=64 lds=32768")
                for w in range(waves_per_wg):
                    lines.append("  WAVE")
                    if w == 0 and u == 0:
                        lines.append(f"    ATOMIC 0x{FLAG_OFF + 0x40:x} peer={next_r} op=add dtype=i32 scope=sys vc=lat")
                    disp_off = DATA_OFF + (u * waves_per_wg + w) * 4 * LINE
                    lines.append(f"    ST 0x{disp_off:x} 4 sc0 peer={next_r} vc=lat")
                    lines.append("    WAITCNT 0 -1")
                    if w == 0 and u == 0:
                        sig_self = (r << GPU_SHIFT) | (FLAG_OFF + 0x200)
                        lines.append(f"    ST 0x{FLAG_OFF + 0x200:x} 1 sc0 peer={next_r} signal=1 vc=lat")
                        lines.append("    FENCE scope=wg sem=rel")
                        lines.append(f"    LABEL wait_ep2_{r}")
                        lines.append(f"    CBR wait_ep2_{r} wait=0x{sig_self:x} until=1 op=ge timeout=50000")
                    else:
                        lines.append("    BARRIER")
                    lines.append(f"    LD 0x{disp_off + 2 * LINE:x} 4 sc0 peer={next_r} vc=lat")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    ALU 4")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")

    with open(htr_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    from modules.kernel_isa.src.execution_binding import audit_comm_htr_contract
    _contract = audit_comm_htr_contract(lines, strict=False)
    return {
        "kernel_key": kernel_key,
        "htr_path": htr_path,
        "routes_path": routes_path,
        "cpu_arch": cpu_arch,
        "num_ranks": R,
        "source_schema": data.get("schema", ""),
        "frontend": "legacy_count_fallback",
        "co_source": "synthetic_count_ir",
        "binding_check": _contract.to_dict(),
    }


# ---------------------------------------------------------------------------
# Unified Docker Container Extraction (M0 + FlyDSL/MORI + all_reduce.co/DWARF)
# ---------------------------------------------------------------------------
_UNIFIED_CONTAINER_PROBE_PY = r"""
import glob, importlib.metadata as md, importlib.util, json, os, re, shutil, subprocess, tempfile

def sh(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except Exception as exc:
        return -1, "", str(exc)

def read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def git_rev(path):
    rc, txt, _ = sh(["git", "-C", path, "rev-parse", "--short", "HEAD"])
    return txt if rc == 0 else ""

# --- M0 inventory ---
m0 = {
    "packages": {},
    "git_commits": {},
    "tools": {},
    "comm_components": [],
    "sglang_mori_hip_graph_refs": [],
    "aiter_comm_co_files": [],
    "mori_so_files": [],
    "mori_ep_versions": [],
    "megamoe_files": [],
    "offline_dwarf_test": {},
}
for pkg in ["sglang", "aiter", "mori", "deep_ep", "triton", "torch"]:
    spec = importlib.util.find_spec(pkg)
    loc = (list(spec.submodule_search_locations)[0] if spec.submodule_search_locations else spec.origin) if spec else None
    ver = None
    try:
        ver = md.version(pkg)
    except Exception:
        pass
    m0["packages"][pkg] = {"installed": spec is not None, "version": ver, "location": loc}

for name, path in [("sglang", "/sgl-workspace/sglang"), ("aiter", "/sgl-workspace/aiter"), ("mori", "/sgl-workspace/mori")]:
    if os.path.isdir(path):
        rc, txt, _ = sh(["git", "-C", path, "log", "-1", "--format=%H %cs %s"])
        m0["git_commits"][name] = txt if rc == 0 else "unknown"

for t in ["hipcc", "llvm-objdump", "llvm-readobj", "llvm-dwarfdump", "clang-offload-bundler", "roc-obj-ls"]:
    m0["tools"][t] = shutil.which(t) is not None

if os.path.isdir("/sgl-workspace/mori"):
    m0["mori_so_files"] = sorted(glob.glob("/sgl-workspace/mori/build/**/*.so", recursive=True))[:40]
    ep_tags = set()
    for p in glob.glob("/sgl-workspace/mori/src/**/*", recursive=True):
        bn = os.path.basename(p).lower()
        if "dispatch_combine_v2" in p.lower() or "ep_v2" in bn:
            ep_tags.add("EPv2 (dispatch_combine_v2)")
        elif "dispatch_combine" in p.lower():
            ep_tags.add("EPv1 (dispatch_combine)")
        if "sdma" in bn: ep_tags.add("SDMA")
        if "cco" in p.lower(): ep_tags.add("MORI-CCO")
        if "shmem" in p.lower(): ep_tags.add("MORI-SHMEM")
    m0["mori_ep_versions"] = sorted(ep_tags)

if os.path.isdir("/sgl-workspace/aiter"):
    m0["aiter_comm_co_files"] = sorted(
        p for p in glob.glob("/sgl-workspace/aiter/hsa/**/*.co", recursive=True)
        if any(k in os.path.basename(p).lower() for k in ("all_reduce", "allreduce", "megamoe", "quick"))
    )
    m0["megamoe_files"] = sorted(
        p for p in glob.glob("/sgl-workspace/aiter/aiter/ops/flydsl/**/*", recursive=True)
        if any(k in p.lower() for k in ("mega_moe", "megamoe", "dispatch_combine"))
    )[:40]

if os.path.isdir("/sgl-workspace/sglang/python/sglang/srt"):
    rc, txt, _ = sh([
        "grep", "-rn", "-E",
        "is_mori|moe_a2a_backend.*mori|cuda_graph.*mori|mori.*graph|megamoe",
        "/sgl-workspace/sglang/python/sglang/srt/layers/moe",
        "/sgl-workspace/sglang/python/sglang/srt/model_executor",
    ])
    if rc == 0 and txt:
        m0["sglang_mori_hip_graph_refs"] = txt.splitlines()[:30]

cco_so = "/sgl-workspace/mori/build/src/cco/libmori_cco.so"
cco_has_dwarf = False
if os.path.isfile(cco_so):
    rc, txt, _ = sh(["llvm-objdump", "--section-headers", cco_so])
    cco_has_dwarf = (rc == 0 and ".debug_info" in txt)

with tempfile.TemporaryDirectory() as td:
    src = os.path.join(td, "t_comm.hip")
    co = os.path.join(td, "t_comm.co")
    elf = os.path.join(td, "t_comm_gfx942.elf")
    with open(src, "w") as f:
        f.write(
            "#include <hip/hip_runtime.h>\n"
            "__device__ __forceinline__ void my_put_signal(int* dst, int* flag, int v) {\n"
            "  *dst = v;\n  __threadfence_system();\n  atomicAdd(flag, 1);\n}\n"
            "__global__ void test_k(int* dst, int* flag, int v) { my_put_signal(dst, flag, v); }\n"
        )
    rc, _, err = sh(["hipcc", "-g", "-O2", "--genco", "--offload-arch=gfx942", src, "-o", co])
    unb, dbg_cnt, has_dbg, has_inl, inl_name = False, 0, False, False, False
    if rc == 0 and os.path.isfile(co):
        tgt = co
        rc_u, _, _ = sh([
            "clang-offload-bundler", "--unbundle", "--type=o",
            "--targets=hipv4-amdgcn-amd-amdhsa--gfx942", f"--input={co}", f"--output={elf}"
        ])
        if rc_u == 0 and os.path.isfile(elf):
            tgt, unb = elf, True
        rc2, sh_txt, _ = sh(["llvm-objdump", "--section-headers", tgt])
        if rc2 == 0:
            dbg_cnt = sum(1 for ln in sh_txt.splitlines() if ".debug_" in ln)
            has_dbg = (".debug_info" in sh_txt and ".debug_line" in sh_txt)
        rc3, dw_txt, _ = sh(["llvm-dwarfdump", tgt])
        if rc3 == 0:
            has_inl = "DW_TAG_inlined_subroutine" in dw_txt
            inl_name = "my_put_signal" in dw_txt
    m0["offline_dwarf_test"] = {
        "compile_rc": rc, "compile_err": err[:400] if rc != 0 else "",
        "unbundled_elf": unb, "debug_section_count": dbg_cnt,
        "has_debug_sections": has_dbg, "has_inlined_subroutine": has_inl,
        "inlined_fn_name_found": inl_name, "cco_so_has_dwarf": cco_has_dwarf,
    }

m0["comm_components"] = [
    {"component": "MORI-EP (EPv1 / EPv2)", "form": "source + .so (build/src/ops)", "version": m0["git_commits"].get("mori", "unknown"), "tags": m0["mori_ep_versions"], "comm_involved": True, "extraction_method": "source API + hipcc -g offline / HSACO metadata", "confidence": "high"},
    {"component": "MORI-CCO", "form": "source + .so (with DWARF)" if cco_has_dwarf else "source + .so", "version": m0["git_commits"].get("mori", "unknown"), "comm_involved": True, "extraction_method": "source API + DWARF/HSACO metadata", "confidence": "high"},
    {"component": "ROCm DeepEP", "form": "absent" if not m0["packages"]["deep_ep"]["installed"] else "installed", "version": str(m0["packages"]["deep_ep"]["version"]), "comm_involved": bool(m0["packages"]["deep_ep"]["installed"]), "extraction_method": "N/A (not present in image)" if not m0["packages"]["deep_ep"]["installed"] else "source API", "confidence": "high"},
    {"component": "AITER MegaMoE (FlyDSL)", "form": "Python/FlyDSL JIT source + tuning JSON", "version": m0["git_commits"].get("aiter", "unknown"), "file_count": len(m0["megamoe_files"]), "comm_involved": len(m0["megamoe_files"]) > 0, "extraction_method": "FlyDSL source + tuning config + persistent-kernel HTR primitives", "confidence": "medium"},
    {"component": "AITER Custom All-Reduce", "form": "source (.cu) + precompiled .co + JIT .so", "version": m0["git_commits"].get("aiter", "unknown"), "co_count": len(m0["aiter_comm_co_files"]), "comm_involved": True, "extraction_method": "HSACO NT_AMDGPU_METADATA + source + ISA CFG", "confidence": "high"},
]

# --- FlyDSL & MORI signatures ---
flydsl_tuning_path = "/sgl-workspace/aiter/aiter/ops/flydsl/kernels/mega_moe_tuning_config/flydsl_gfx950_mi355x_IntraNode_ep8.json"
flydsl_tuning = json.loads(read_text(flydsl_tuning_path)) if os.path.exists(flydsl_tuning_path) else {"dispatch": [], "combine": []}
fk = read_text("/sgl-workspace/aiter/aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py")
ep2_path = "/sgl-workspace/mori/src/ops/dispatch_combine_v2/ep_intranode_kernel.hpp"
ep2 = read_text(ep2_path)
cco_text = read_text("/sgl-workspace/mori/include/mori/cco/cco.hpp")
sdma_dir = "/sgl-workspace/mori/examples/sdma"
sdma_coll_dir = "/sgl-workspace/mori/examples/collective"

# --- all_reduce.co ---
ar_path = "/sgl-workspace/aiter/hsa/gfx942/all_reduce.co"
ar_info = {"source_path": ar_path, "present": os.path.exists(ar_path)}
if os.path.exists(ar_path):
    rc, dis, _ = sh(["/opt/rocm/llvm/bin/llvm-objdump", "-d", ar_path])
    counts = {k: 0 for k in ("total_insts", "s_load_dwordx2", "s_load_other", "buffer_or_global_load", "buffer_or_global_store", "atomic", "waitcnt", "barrier", "valu_add_reduce", "valu_other", "cbranch_spin", "srd_const_setup")}
    kernels = []
    if rc == 0:
        for ln in dis.splitlines():
            m_k = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", ln.strip())
            if m_k:
                kernels.append(m_k.group(1))
                continue
            s = ln.strip()
            parts = s.split(None, 1)
            if not parts: continue
            op = parts[0].lower()
            if not re.match(r"^[sv]_?[a-z0-9_]+$|^(global|buffer|flat|ds)_", op): continue
            counts["total_insts"] += 1
            if op == "s_load_dwordx2": counts["s_load_dwordx2"] += 1
            elif op.startswith("s_load_"): counts["s_load_other"] += 1
            elif "atomic" in op: counts["atomic"] += 1
            elif op.startswith(("buffer_load", "global_load", "flat_load")): counts["buffer_or_global_load"] += 1
            elif op.startswith(("buffer_store", "global_store", "flat_store")): counts["buffer_or_global_store"] += 1
            elif op.startswith("s_waitcnt"): counts["waitcnt"] += 1
            elif op.startswith("s_barrier"): counts["barrier"] += 1
            elif op.startswith(("v_add", "v_pk_add", "v_fmac", "v_fma")): counts["valu_add_reduce"] += 1
            elif op.startswith("v_"): counts["valu_other"] += 1
            elif op.startswith("s_cbranch"): counts["cbranch_spin"] += 1
            if "0x80000000" in s or "0x20000" in s: counts["srd_const_setup"] += 1
    ar_info.update({
        "kernels": kernels[:8], "counts": counts,
        "pointer_forms_detected": [f for f, c in (("pointer_table", counts["s_load_dwordx2"] >= 8), ("srd_buffer_desc", counts["srd_const_setup"] >= 2)) if c],
        "est_peer_ops_per_wave": counts["buffer_or_global_load"] + counts["buffer_or_global_store"] + counts["atomic"],
        "est_peer_bytes_per_wave_128b": (counts["buffer_or_global_load"] + counts["buffer_or_global_store"]) * 128,
        "provenance": "real_precompiled_co_isa", "confidence": "medium_high",
    })

# --- MORI EPv2 -g DWARF inline anchors ---
dwarf_ir = {"source_path": ep2_path, "source_present": bool(ep2), "compile_mode": "mirrored_inline_device_wrapper", "unbundled": False, "dwarf_anchor_count": 0, "isa_match_count": 0, "cross_check_agreement_pct": 0.0, "unresolved_mem_ops": [], "anchors": [], "counts": {}}
wrapper_hip = '''#include <hip/hip_runtime.h>
#include <stdint.h>
template <typename T> __device__ __forceinline__ T* EpPeer(uint64_t win, int peer, uint64_t off) { return reinterpret_cast<T*>(win + (static_cast<uint64_t>(peer) << 40) + off); }
template <typename T> __device__ __forceinline__ T* EpLocal(uint64_t win, uint64_t off) { return reinterpret_cast<T*>(win + off); }
template <typename T> __device__ __forceinline__ void EpWaitEq(T* addr, T val) { while (__hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != val) {} }
template <typename T> __device__ __forceinline__ T EpWaitGt(T* addr, T val) { T got; do { got = __hip_atomic_load(addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM); } while (got <= val); return got; }
extern "C" __global__ void mori_epv2_probe_kernel(uint64_t win, int myPe, int destPe, uint64_t offTokOff, uint64_t offDispOut, uint64_t offRecvNum, uint64_t offOutTok, float* localBuf, int n) {
  if (threadIdx.x == 0) {
    int slot = __hip_atomic_fetch_add(EpPeer<int>(win, destPe, offTokOff), 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    EpPeer<float>(win, destPe, offDispOut)[slot] = localBuf[0];
    __hip_atomic_store(EpPeer<int>(win, destPe, offRecvNum) + myPe, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    EpWaitEq(EpLocal<int>(win, offRecvNum) + destPe, 1);
    int r = EpWaitGt(EpLocal<int>(win, offRecvNum) + myPe, 0);
    if (r > 0) localBuf[1] = EpPeer<float>(win, destPe, offOutTok)[0];
  }
}
'''
with tempfile.TemporaryDirectory() as td:
    sp, cp, ep = os.path.join(td, "m.hip"), os.path.join(td, "m.co"), os.path.join(td, "m.elf")
    open(sp, "w").write(wrapper_hip)
    rc, _, _ = sh(["/opt/rocm/bin/hipcc", "-g", "-O2", "--genco", "--offload-arch=gfx942", sp, "-o", cp], timeout=45)
    if rc == 0:
        rcu, _, _ = sh(["/opt/rocm/llvm/bin/clang-offload-bundler", "--unbundle", "--type=o", "--targets=hipv4-amdgcn-amd-amdhsa--gfx942", f"--input={cp}", f"--output={ep}"])
        if rcu == 0:
            dwarf_ir["unbundled"] = True
            rcd, dis_l, _ = sh(["/opt/rocm/llvm/bin/llvm-objdump", "-d", "-l", ep])
            if rcd == 0:
                line_tags = {
                    5: ("spin_wait_eq", "sync_flag", "load"),
                    6: ("spin_wait_gt", "sync_flag", "load"),
                    9: ("atomic_slot_claim", "peer", "atomic"),
                    10: ("peer_dispatch_put", "peer", "load_store"),
                    11: ("signal_release", "peer", "store"),
                    14: ("peer_combine_get", "peer", "load_store"),
                }
                cur_line, anchors, unresolved, agree, checked = None, [], [], 0, 0
                mc = {"global_load": 0, "global_store": 0, "atomic": 0, "waitcnt": 0, "cbranch": 0, "total_insts": 0}
                for ln in dis_l.splitlines():
                    ms = re.search(r"m\.hip:(\d+)", ln)
                    if ms:
                        cur_line = int(ms.group(1)); continue
                    parts = ln.strip().split(None, 1)
                    if not parts: continue
                    op = parts[0].lower()
                    if not re.match(r"^[sv]_?[a-z0-9_]+$|^(global|buffer|flat|ds)_", op): continue
                    mc["total_insts"] += 1
                    is_mem, kind = False, None
                    if "atomic" in op: mc["atomic"] += 1; is_mem = True; kind = "atomic"
                    elif op.startswith(("global_load", "flat_load", "buffer_load")): mc["global_load"] += 1; is_mem = True; kind = "load"
                    elif op.startswith(("global_store", "flat_store", "buffer_store")): mc["global_store"] += 1; is_mem = True; kind = "store"
                    elif op.startswith("s_waitcnt"): mc["waitcnt"] += 1
                    elif op.startswith("s_cbranch"): mc["cbranch"] += 1
                    if is_mem:
                        tag = line_tags.get(cur_line)
                        if tag:
                            sem, ac, ek = tag; checked += 1
                            if kind in ek: agree += 1
                            anchors.append({"src_line": cur_line, "isa_op": op, "semantic": sem, "addr_class": ac, "provenance": "dwarf_inline_anchor"})
                        else:
                            unresolved.append({"src_line": cur_line, "isa_op": op})
                dwarf_ir.update({"counts": mc, "anchors": anchors[:24], "dwarf_anchor_count": len(anchors), "isa_match_count": agree, "cross_check_agreement_pct": round(100.0 * agree / max(1, checked), 1) if checked else 0.0, "unresolved_mem_ops": unresolved[:10]})

moriep_text = read_text("/sgl-workspace/sglang/python/sglang/srt/layers/moe/token_dispatcher/moriep.py")
mori_py_dc = read_text("/sgl-workspace/mori/python/mori/ops/dispatch_combine.py")
ar_py = read_text("/sgl-workspace/aiter/aiter/ops/communication/custom_all_reduce.py") or read_text("/sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py")
ar_cu = read_text("/sgl-workspace/aiter/csrc/kernels/custom_all_reduce.cu")

def _rx_ints(txt, pats):
    out = []
    for p in pats:
        for m in re.finditer(p, txt or ""):
            try:
                v = int(m.group(1))
                if v > 0:
                    out.append(v)
            except Exception:
                pass
    return out

mori_combined = (moriep_text or "") + "\n" + (mori_py_dc or "") + "\n" + (ep2 or "")
mori_block_nums = _rx_ints(mori_combined, [r"\bblock_num\s*(?::\s*int\s*)?=\s*(\d+)", r"\bblockNum\s*=\s*(\d+)"])
mori_warps = _rx_ints(mori_combined, [r"\bwarp_num_per_block\s*(?::\s*int\s*)?=\s*(\d+)", r"\bwarpNumPerBlock\s*=\s*(\d+)"])
mori_rdma_blocks = _rx_ints(mori_combined, [r"\brdma_block_num\s*(?::\s*int\s*)?=\s*(\d+)", r"\brdmaBlockNum\s*=\s*(\d+)"])
mori_qps = _rx_ints(mori_combined, [r"\bnum_qp_per_pe\s*(?::\s*int\s*)?=\s*(\d+)", r"\bnumQpPerPe\s*=\s*(\d+)"])
mori_max_tok = _rx_ints(mori_combined, [r"\bmax_num_inp_token_per_rank\s*(?::\s*int\s*)?=\s*(\d+)", r"\bmaxNumInpTokenPerRank\s*=\s*(\d+)"])
ar_combined = (ar_py or "") + "\n" + (ar_cu or "")
ar_blocks = _rx_ints(ar_combined, [r"\bmax_blocks\s*=\s*(\d+)", r"\bkMaxBlocks\s*=\s*(\d+)", r"\bblocks\s*=\s*min\s*\([^,\n]+,\s*(\d+)\)", r"\bblocks\s*=\s*(\d+)"])
ar_threads = [t for t in _rx_ints(ar_combined, [r"\bthreads_per_block\s*=\s*(\d+)", r"\bthreads\s*=\s*(\d+)", r"\bkThreads\s*=\s*(\d+)"]) if 64 <= t <= 1024 and t % 64 == 0]

print(json.dumps({
    "source_commits": {"sglang": git_rev("/sgl-workspace/sglang"), "aiter": git_rev("/sgl-workspace/aiter"), "mori": git_rev("/sgl-workspace/mori")},
    "m0_inventory": m0,
    "flydsl_megamoe_tuning": flydsl_tuning,
    "flydsl_kernel_signatures": {
        "source_path": "/sgl-workspace/aiter/aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py",
        "present": bool(fk),
        "uses_atomic_add_grid_barrier": "atomic_add_global_at" in fk and "addr_disp_grid_bar" in fk,
        "uses_epoch_formula": bool(re.search(r"epoch\s*\+\s*1.*block_num|\(\s*epoch\s*\+\s*1\s*\)\s*\*\s*block_num", fk)),
        "has_release_fence": "release" in fk.lower() and "fence" in fk.lower(),
        "has_acquire_fence": "acquire" in fk.lower() and "fence" in fk.lower(),
        "barrier_symbols": sorted(set(re.findall(r"addr_[a-zA-Z0-9_]*bar[a-zA-Z0-9_]*", fk)))[:12],
    },
    "mori_epv2_signatures": {
        "source_path": ep2_path, "present": bool(ep2),
        "uses_cco_window": "ccoWindow_t" in ep2, "peer_helper": "EpPeer" in ep2, "local_helper": "EpLocal" in ep2,
        "spin_wait_helpers": sorted(set(re.findall(r"\b(EpWait[A-Za-z0-9_]+)\b", ep2))),
        "uses_system_scope_relaxed_wait": "__HIP_MEMORY_SCOPE_SYSTEM" in ep2 and "__ATOMIC_RELAXED" in ep2,
        "uses_warp_copy": "WarpCopy" in ep2,
        "window_offset_fields": sorted(set(re.findall(r"args\.(off[A-Za-z0-9_]+)", ep2))),
        "has_grid_barrier": "gridBarrier" in ep2,
        "has_fetch_add_token_slot": "__hip_atomic_fetch_add" in ep2 and "offTokOff" in ep2,
    },
    "mori_cco_present": bool(cco_text),
    "mori_sdma_signatures": {
        "sdma_examples_dir": sdma_dir,
        "sdma_example_files": sorted(os.listdir(sdma_dir))[:20] if os.path.isdir(sdma_dir) else [],
        "sdma_collective_files": sorted(f for f in os.listdir(sdma_coll_dir) if "sdma" in f.lower())[:20] if os.path.isdir(sdma_coll_dir) else [],
    },
    "all_reduce_co": ar_info,
    "mori_epv2_dwarf": dwarf_ir,
    "host_launch_params": {
        "mori_ep": {
            "block_num_default": mori_block_nums[0] if mori_block_nums else 0,
            "block_num_candidates": sorted(set(mori_block_nums))[:12],
            "warp_num_per_block": mori_warps[0] if mori_warps else 0,
            "rdma_block_num": mori_rdma_blocks[0] if mori_rdma_blocks else 0,
            "num_qp_per_pe": mori_qps[0] if mori_qps else 0,
            "max_num_inp_token_per_rank": mori_max_tok[0] if mori_max_tok else 0,
        },
        "custom_all_reduce": {
            "max_blocks": ar_blocks[0] if ar_blocks else 0,
            "threads_per_block": ar_threads[0] if ar_threads else 0,
        },
    },
    "sglang_mori_audit": {
        "source_path": "/sgl-workspace/sglang/python/sglang/srt/layers/moe/token_dispatcher/moriep.py",
        "present": bool(moriep_text),
        "active_mori_generation": "EPv1_shmem" if "shmem_torch_process_group_init" in moriep_text else "unknown",
        "kernel_types_referenced": sorted(set(re.findall(r"EpDispatchCombineKernelType\.([A-Za-z0-9_]+)", moriep_text))),
        "uses_async_comm_stream_events": "_capture_event_if_async" in moriep_text,
        "cuda_graph_capture_note": "moriep.py uses _capture_event_if_async() on _comm_stream; no explicit HIP-graph-only restriction found in file." if "_capture_event_if_async" in moriep_text else "unknown",
        "mori_epv2_combine_mode": "p2p_read_gather" if ("srcPtrs[j] =" in ep2 and "EpPeer" in ep2 and "offOutTok" in ep2) else "unknown",
        "mori_epv2_combine_evidence": "ep_intranode_kernel.hpp:399-400 (EpPeer<T>(win, destPe, args.offOutTok))",
    },
}))
"""


def extract_all_from_docker_image(
    image: str = DEFAULT_IMAGE,
    out_path: str = DEFAULT_GROUND_TRUTH_PATH,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    """Run one unified container probe capturing M0, FlyDSL tuning, MORI signatures, all_reduce.co, and DWARF anchors."""
    from modules.kernel_isa.src.hsaco_meta import parse_hsaco_metadata, summarize_hsaco_meta

    ins = subprocess.run(["docker", "image", "inspect", image, "--format", "{{json .}}"], capture_output=True, text=True, check=True)
    meta = json.loads(ins.stdout)
    digests = meta.get("RepoDigests") or []
    probe = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "bash", "-e", "HIP_VISIBLE_DEVICES=", "-e", "ROCR_VISIBLE_DEVICES=",
         image, "-lc", "export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH\npython3 - <<'PYEOF'\n" + _UNIFIED_CONTAINER_PROBE_PY + "\nPYEOF"],
        capture_output=True, text=True, check=True, timeout=timeout_s,
    )
    payload = json.loads(probe.stdout.strip().splitlines()[-1])

    co_dir = os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "real_aiter_co")
    bundled_audit: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(co_dir, "*.co"))):
        bn = os.path.basename(p).lower()
        if any(k in bn for k in ("all_reduce", "allreduce", "quickreduce")):
            s = summarize_hsaco_meta(parse_hsaco_metadata(p))
            s["co_file"] = os.path.basename(p)
            bundled_audit.append(s)

    now_iso = datetime.now(timezone.utc).isoformat()
    payload["m0_inventory"].update({
        "schema": "hsim.io_m0_inventory.v1",
        "generated_at": now_iso,
        "image": image,
        "image_id": meta.get("Id", ""),
        "image_digest": digests[0] if digests else meta.get("Id", ""),
        "image_created": meta.get("Created", ""),
        "bundled_comm_co_audit": bundled_audit,
    })

    result = {
        "schema": "hsim.io_image_ground_truth.v1",
        "extracted_at": now_iso,
        "source_image": image,
        "source_commits": payload.get("source_commits") or {},
        "m0_inventory": payload["m0_inventory"],
        "flydsl_megamoe_tuning": payload.get("flydsl_megamoe_tuning") or {"dispatch": [], "combine": []},
        "flydsl_kernel_signatures": payload.get("flydsl_kernel_signatures") or {},
        "mori_epv2_signatures": payload.get("mori_epv2_signatures") or {},
        "mori_cco_present": bool(payload.get("mori_cco_present", False)),
        "mori_sdma_signatures": payload.get("mori_sdma_signatures") or {},
        "dwarf_probe": {
            "device_dwarf_unbundle_note": (
                f"Code object (unbundled) contains {payload['m0_inventory']['offline_dwarf_test'].get('debug_section_count', 0)} .debug_* sections."
                if payload["m0_inventory"]["offline_dwarf_test"].get("unbundled_elf") else "Code object was not unbundled."
            ),
            **payload["m0_inventory"]["offline_dwarf_test"],
        },
        "all_reduce_co": payload.get("all_reduce_co") or {},
        "mori_epv2_dwarf": payload.get("mori_epv2_dwarf") or {},
        "sglang_mori_audit": payload.get("sglang_mori_audit") or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    _CACHE.pop(out_path, None)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Unified IO inference image ground-truth extractor")
    ap.add_argument("--extract-from-image", default="", help="Docker image tag to extract from")
    ap.add_argument("--out", default=DEFAULT_GROUND_TRUTH_PATH, help="Output JSON path")
    ap.add_argument("--lookup", action="store_true")
    ap.add_argument("--model-graph", default="")
    args = ap.parse_args(argv)
    if args.extract_from_image:
        res = extract_all_from_docker_image(args.extract_from_image, args.out)
        print(json.dumps({"ok": True, "out": args.out, "source_commits": res.get("source_commits"), "dispatch_rules": len(res["flydsl_megamoe_tuning"].get("dispatch") or []), "combine_rules": len(res["flydsl_megamoe_tuning"].get("combine") or [])}, indent=2))
        return 0
    if args.model_graph:
        print(json.dumps(build_model_layer_graph(args.model_graph), indent=2))
        return 0
    if args.lookup:
        print(json.dumps(lookup_flydsl_megamoe_tuning("dispatch", "fp8", 7168, 8, 32, local_expert_num=32), indent=2))
        return 0
    gt = load_io_image_ground_truth(args.out)
    print(json.dumps({"present": gt.get("present", True), "source_image": gt.get("source_image"), "source_commits": gt.get("source_commits")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
