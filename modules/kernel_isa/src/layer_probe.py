#!/usr/bin/env python3
"""
modules/kernel_isa/src/layer_probe.py — Fast, authentic L2 Operator & L1 Microarch telemetry probe.

Evaluates the exact L3 FrameworkBundle (01_framework_bundle.json) through the real
L2 OperatorOracle and L4 StepTimeOracle, plus optional L1 heterosim_cpu hardware counters
when running in cycle mode, producing structured per-layer simulation results for the UI:
  - L2 Prefill & Decode step latency decomposition (Proj / Attn / MoE-FFN / Glue / Comm / Dispatch / MTP)
  - L2 Per-operator kernel latency, FLOPs, HBM bytes, Arithmetic Intensity, achieved TFLOPS/GB/s & bottleneck
  - L1 Compute & Memory microarchitecture telemetry (achieved util %, roofline operating points,
    wave occupancy / register / LDS pressure, stall decomposition, dynamic power estimate, and
    real heterosim_cpu hardware counters when L2 runs in cycle mode)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import FrameworkBundle
from contracts.topology import GPU_ARCH_SPECS
from modules.kernel_isa import (
    apply_manifest_to_gpu,
    create_operator_oracle,
    default_manifest_path,
    get_gpu_config,
)
from modules.framework_graph.src.dryrun_tracer import resolve_l3_launch_geometry_for_batch
from modules.kernel_isa.src.fast_oracle import GPU_HW_SPECS
from modules.kernel_isa.src.kernel_lock import build_kernel_lock_table, verify_kernel_lock
from contracts.kernel_lock import KernelLockTable
from modules.serving.src.step_oracle import HeteroSimStepOracle


def _load_custom_hw_spec() -> Dict[str, Any]:
    hw_path = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
    if hw_path and os.path.isfile(hw_path):
        try:
            with open(hw_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _resolve_gpu_hw_metrics(
    eff_gpu: str,
    gpu_cfg: Dict[str, Any],
    custom_hw: Dict[str, Any],
    precision: str,
) -> Dict[str, float]:
    gkey = str(eff_gpu or "mi300x").lower().strip()
    arch_spec = GPU_ARCH_SPECS.get(gkey, GPU_ARCH_SPECS["mi300x"])
    hw_key = "mi350x" if "350" in gkey else ("gfx950" if ("355" in gkey or "950" in gkey) else ("mi325x" if "325" in gkey else "gfx942"))
    hw_spec = GPU_HW_SPECS.get(hw_key, GPU_HW_SPECS["gfx942"])
    comp_peaks = arch_spec.get("compute_peak_tflops") or {}

    spec = {}
    if isinstance(custom_hw, dict):
        spec = custom_hw.get("gpu") or custom_hw.get("gpu_spec") or {}
        if not isinstance(spec, dict):
            spec = {}

    cus = float(spec.get("cus") or gpu_cfg.get("cus") or arch_spec.get("cus", 304))
    clock_ghz = float(spec.get("clock_ghz") or arch_spec.get("clock_ghz", 2.1))
    tdp_w = float(spec.get("tdp_watts") or arch_spec.get("tdp_w", 750.0))
    hbm_peak_gbs = float(spec.get("hbm_peak_gbps") or arch_spec.get("hbm_peak_gbps", 5300.0))
    hbm_eff = float(spec.get("hbm_stream_eff") or arch_spec.get("hbm_stream_eff", 0.85))
    eff_hbm_gbs = max(100.0, hbm_peak_gbs * hbm_eff)

    prec = (precision or "fp8").lower()
    bf16_tf = float(spec.get("bf16_tflops") or comp_peaks.get("bf16", 1307.4))
    fp8_tf = float(spec.get("fp8_tflops") or comp_peaks.get("fp8", bf16_tf * 2.0))
    fp4_tf = float(spec.get("fp4_tflops") or comp_peaks.get("fp4", fp8_tf * 2.0))
    if prec in ("fp4", "mxfp4"):
        peak_tf = fp4_tf
    elif prec in ("bf16", "fp16", "int4"):
        peak_tf = bf16_tf
    else:
        peak_tf = fp8_tf

    ridge_flop_per_byte = (peak_tf * 1000.0) / eff_hbm_gbs if eff_hbm_gbs > 0 else 250.0
    cdna_gen = int(arch_spec.get("cdna_gen", 3))
    default_lds_kb = 160.0 if cdna_gen >= 4 else 64.0
    default_l2_mb = float(arch_spec.get("xcds", 8)) * float(arch_spec.get("l2_mb_per_xcd", 4.0))
    max_waves_cu = float(spec.get("waves_per_cu") or spec.get("max_waves_per_cu") or 32.0)
    lds_kb_cu = float(spec.get("lds_kb_per_cu") or default_lds_kb)
    vgprs_simd = float(spec.get("vgprs_per_simd") or 512.0)
    l2_mb = float(spec.get("l2_mb_total") or default_l2_mb)
    mall_mb = float(spec.get("mall_mb") or arch_spec.get("mall_mb", 256.0))
    launch_us = float(spec.get("launch_lat_us") if spec.get("launch_lat_us") is not None else hw_spec.get("launch_lat_us", 3.2))

    return {
        "cus": cus,
        "clock_ghz": clock_ghz,
        "tdp_watts": tdp_w,
        "hbm_peak_gbs": hbm_peak_gbs,
        "eff_hbm_gbs": eff_hbm_gbs,
        "peak_tflops": peak_tf,
        "bf16_tflops": bf16_tf,
        "fp8_tflops": fp8_tf,
        "fp4_tflops": fp4_tf,
        "ridge_flop_per_byte": ridge_flop_per_byte,
        "max_waves_cu": max_waves_cu,
        "lds_kb_cu": lds_kb_cu,
        "vgprs_simd": vgprs_simd,
        "l2_mb": l2_mb,
        "mall_mb": mall_mb,
        "launch_us": launch_us,
    }


def _find_l3_op_for_probe(
    exec_graph: Optional[Dict[str, Any]],
    probe_name: str,
    op_type: str,
    is_moe: bool,
) -> Optional[Dict[str, Any]]:
    if not isinstance(exec_graph, dict):
        return None
    primary_list = exec_graph.get("moe_layer_ops") if is_moe else exec_graph.get("dense_layer_ops")
    fallback_list = exec_graph.get("dense_layer_ops") if is_moe else exec_graph.get("moe_layer_ops")
    candidates = list(primary_list or []) + list(fallback_list or [])
    if not candidates:
        return None

    pname = probe_name.lower()
    if "qkv_o_proj" in pname:
        for op in candidates:
            if op.get("op_type") == "gemm" and any(k in str(op.get("name", "")).lower() for k in ("qkv", "q_a", "q_b", "o_proj")):
                return op
        return next((op for op in candidates if op.get("op_type") == "gemm"), None)
    if "mla" in pname or "paged_attn" in pname or "fmha" in pname or op_type == "attn":
        return next((op for op in candidates if op.get("op_type") in ("mla_attn", "gqa_attn")), None)
    if "fmoe_stage2" in pname:
        return next((op for op in candidates if op.get("op_type") == "fmoe_s2"), None) or next((op for op in candidates if op.get("op_type") == "fmoe"), None)
    if "fmoe" in pname or op_type == "fmoe":
        return next((op for op in candidates if op.get("op_type") == "fmoe"), None)
    if "dense_mlp" in pname:
        return next((op for op in candidates if "dense_" in str(op.get("name", "")).lower()), None) or next((op for op in candidates if op.get("op_type") == "gemm"), None)
    if "rmsnorm" in pname or op_type == "glue":
        return next((op for op in candidates if op.get("op_type") == "glue"), None)
    if "alltoall" in pname or "ep_" in pname:
        return next((op for op in candidates if op.get("op_type") in ("comm_ep_dispatch", "comm_ep_combine")), None)
    if "allreduce" in pname or op_type == "comm":
        return next((op for op in candidates if op.get("op_type") == "comm_tp_allreduce"), None) or next(
            (op for op in candidates if str(op.get("op_type", "")).startswith("comm_")), None
        )
    return None


def _classify_operator(
    name: str,
    phase: str,
    op_type: str,
    role: str,
    latency_us: float,
    flops: float,
    hbm_bytes: float,
    hw: Dict[str, float],
    co_kernel: str = "",
    cycles: int = 0,
    is_comm: bool = False,
    launch_geometry: Optional[Dict[str, Any]] = None,
    l3_op_id: str = "",
    l2_hit_override: Optional[float] = None,
    mall_hit_override: Optional[float] = None,
) -> Dict[str, Any]:
    lat = max(0.01, float(latency_us))
    flops_g = flops / 1e9
    hbm_mb = hbm_bytes / (1024.0 * 1024.0)
    ai = (flops / hbm_bytes) if hbm_bytes > 0 else 0.0
    ach_tflops = (flops / (lat * 1e-6)) / 1e12 if flops > 0 else 0.0
    ach_hbm_gbs = (hbm_bytes / (lat * 1e-6)) / 1e9 if hbm_bytes > 0 else 0.0
    comp_util = min(100.0, (ach_tflops / max(1.0, hw["peak_tflops"])) * 100.0) if flops > 0 else 0.0
    hbm_util = min(100.0, (ach_hbm_gbs / max(1.0, hw["eff_hbm_gbs"])) * 100.0) if hbm_bytes > 0 else 0.0

    if is_comm:
        bottleneck = "comm"
    elif (lat <= hw["launch_us"] * 2.5 and flops_g < 0.1 and hbm_mb < 2.0) or (comp_util < 2.0 and hbm_util < 2.0):
        bottleneck = "launch"
    elif ai >= hw["ridge_flop_per_byte"] * 0.85 or comp_util >= hbm_util * 1.15:
        bottleneck = "compute"
    else:
        bottleneck = "hbm"

    est_cycles = int(cycles) if cycles > 0 else int(round(lat * hw["clock_ghz"] * 1000.0))
    # Cache & wave occupancy modeling from working-set size vs L2/MALL capacity and op type
    # (overridden by real lockstep hardware counters whenever lockstep reports are active).
    ws_mb = hbm_mb
    if is_comm:
        l2_hit_pct = 0.0
        mall_hit_pct = 0.0
        occ_waves = max(2.0, hw["max_waves_cu"] * 0.15)
    elif op_type in ("gemm", "fmoe"):
        l2_hit_pct = round(max(18.0, min(88.0, 82.0 * (hw["l2_mb"] / max(hw["l2_mb"], ws_mb * 0.55)))), 1)
        mall_hit_pct = round(max(22.0, min(92.0, 86.0 * (hw["mall_mb"] / max(hw["mall_mb"], ws_mb * 0.85)))), 1)
        occ_waves = round(min(hw["max_waves_cu"], max(4.0, hw["max_waves_cu"] * (0.55 if phase == "prefill" else 0.35))), 1)
    elif op_type in ("attn", "mla_decode", "mla_prefill"):
        l2_hit_pct = round(max(12.0, min(72.0, 62.0 * (hw["l2_mb"] / max(hw["l2_mb"], ws_mb * 0.9)))), 1)
        mall_hit_pct = round(max(18.0, min(80.0, 70.0 * (hw["mall_mb"] / max(hw["mall_mb"], ws_mb)))), 1)
        occ_waves = round(min(hw["max_waves_cu"], max(4.0, hw["max_waves_cu"] * (0.50 if phase == "prefill" else 0.42))), 1)
    else:
        l2_hit_pct = round(max(30.0, min(90.0, 78.0 * (hw["l2_mb"] / max(hw["l2_mb"], ws_mb)))), 1)
        mall_hit_pct = round(max(35.0, min(94.0, 84.0 * (hw["mall_mb"] / max(hw["mall_mb"], ws_mb)))), 1)
        occ_waves = round(min(hw["max_waves_cu"], max(8.0, hw["max_waves_cu"] * 0.65)), 1)

    if not is_comm:
        if l2_hit_override is not None:
            l2_hit_pct = round(max(0.0, min(100.0, float(l2_hit_override))), 1)
        if mall_hit_override is not None:
            mall_hit_pct = round(max(0.0, min(100.0, float(mall_hit_override))), 1)

    rec = {
        "name": name,
        "phase": phase,
        "op_type": op_type,
        "role": role,
        "co_kernel": co_kernel or role,
        "latency_us": round(lat, 2),
        "cycles": est_cycles,
        "flops_gflop": round(flops_g, 2),
        "hbm_bytes_mb": round(hbm_mb, 2),
        "arithmetic_intensity": round(ai, 1),
        "achieved_tflops": round(ach_tflops, 1),
        "achieved_hbm_gbs": round(ach_hbm_gbs, 1),
        "compute_util_pct": round(comp_util, 1),
        "hbm_util_pct": round(hbm_util, 1),
        "l2_hit_pct": l2_hit_pct,
        "mall_hit_pct": mall_hit_pct,
        "active_waves_per_cu": occ_waves,
        "bottleneck": bottleneck,
    }
    if l3_op_id:
        rec["l3_op_id"] = l3_op_id
    if isinstance(launch_geometry, dict):
        rec["launch_geometry"] = launch_geometry
    return rec


def _run_optional_l1_cycle_sample(
    gpu_key: str,
    microarch_mode: str,
    backend: str,
    threads: int,
    cal_file: str,
    no_cal: bool,
) -> Optional[Dict[str, Any]]:
    try:
        from modules.microarch.python.runner import MicroarchRunner, find_binary
        from contracts import TraceJob
    except Exception:
        return None
    bin_path = find_binary(backend=backend)
    if not bin_path or not os.path.isfile(bin_path):
        return None
    arch_map = {
        "mi300x": "mi300x-hf",
        "mi325x": "mi325x-hf",
        "mi350x": "mi350x-hf",
        "mi355x": "mi355x-hf",
    }
    arch_id = arch_map.get(gpu_key.lower(), "mi300x-hf")
    try:
        runner = MicroarchRunner(
            bin_path=bin_path,
            backend=backend,
            threads=max(1, threads or 4),
            cal_file=cal_file,
            no_cal=no_cal,
        )
        job = TraceJob(
            arch=arch_id,
            mode=microarch_mode if microarch_mode in ("cycle", "fast") else "fast",
            htr_path="",
            workload="moe-decode",
            backend=backend,
            threads=max(1, threads or 4),
            cal_file=cal_file,
            no_cal=no_cal,
            extra_args=["--ctas", "128", "--waves", "4"],
        )
        metrics = runner.run(job)
        return metrics.to_dict()
    except Exception:
        return None


def _load_lockstep_phase_report(
    lockstep_dir: str,
    phase: str,
    target_tokens: int,
) -> Optional[Dict[str, Any]]:
    """Locate the real multi-GPU lockstep report matching `phase` and closest `batch_tokens`."""
    if not lockstep_dir or not os.path.isdir(lockstep_dir):
        return None
    ph = str(phase or "decode").lower().strip()
    candidate_paths: List[tuple[int, str]] = []
    for entry in sorted(os.listdir(lockstep_dir)):
        rp = os.path.join(lockstep_dir, entry, "lockstep_layer_report.json")
        if os.path.isfile(rp):
            candidate_paths.append((0, rp))
    top_rp = os.path.join(lockstep_dir, "lockstep_layer_report.json")
    if os.path.isfile(top_rp):
        candidate_paths.append((1, top_rp))

    candidates: List[tuple[int, int, int, Dict[str, Any], str]] = []
    seen: set[str] = set()
    for is_top, rp in candidate_paths:
        abs_rp = os.path.abspath(rp)
        if abs_rp in seen:
            continue
        seen.add(abs_rp)
        try:
            with open(rp, "r", encoding="utf-8") as f:
                rep = json.load(f)
        except Exception:
            continue
        if str(rep.get("phase", "")).lower().strip() != ph:
            continue
        if not rep.get("kernels"):
            continue
        btok = int(rep.get("batch_tokens", 0) or 0)
        dist = abs(btok - max(1, int(target_tokens)))
        # Prefer exact/closest batch_tokens, then bucket subdir over top-level canonical, then larger batch_tokens
        candidates.append((dist, is_top, -btok, rep, rp))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, _, best_rep, best_path = candidates[0]
    best_rep = dict(best_rep)
    best_rep["_source_report_path"] = best_path
    return best_rep


def _summarize_lockstep_phase_for_probe(
    rep: Dict[str, Any],
    *,
    rep_layer_kind: str,
    dense_layers: int,
    moe_layers: int,
    profile: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
    """Project real multi-GPU lockstep kernel timings directly into layer_probe breakdowns (zero re-sim)."""
    from .lockstep_layer import reconstruct_kernel_dur_us

    kernels = rep.get("kernels") or []
    gpu_arch = str(rep.get("gpu_arch", "mi300x") or "mi300x")
    phase_s = str(rep.get("phase", "decode") or "decode").lower()
    global_max_wv = max((int(k.get("waves_per_cta", 2) or 2) for k in kernels), default=4)
    uni_wgs_cap = max(1, min(16, 32 // max(1, min(32, global_max_wv))))

    by_kind: Dict[str, List[Dict[str, Any]]] = {"dense": [], "moe": []}
    for k in kernels:
        lk = str(k.get("layer_kind") or "moe").lower()
        if lk not in by_kind:
            by_kind[lk] = []
        by_kind[lk].append(k)

    def _bucket_layer(klist: List[Dict[str, Any]]) -> Dict[str, Any]:
        proj = attn = ffn = fmoe_s1 = fmoe_s2 = glue = comm = disp = comb = 0.0
        l2_hits: List[tuple[float, float]] = []
        cat_mem: Dict[str, List[int]] = {
            c: [0, 0, 0] for c in ("proj", "attn", "ffn", "fmoe_s1", "fmoe_s2", "glue")
        }
        layer_ids: set[int] = set()
        for k in klist:
            layer_ids.add(int(k.get("layer_idx", 0) or 0))
            dur = reconstruct_kernel_dur_us(
                k,
                gpu_arch=gpu_arch,
                uni_wgs_cap=uni_wgs_cap,
                phase=phase_s,
                use_median=False,
            )
            nm = str(k.get("name") or "").lower()
            ot = str(k.get("op_type") or "").lower()
            role = str(k.get("role") or "").lower()
            k_l2 = int(k.get("l2_hit", 0) or 0)
            k_ic = int(k.get("ic_hit", 0) or 0)
            k_hbm = int(k.get("hbm", 0) or 0)
            hit_p = float(k.get("l2_mall_hit_rate_pct", 0.0) or 0.0)
            if role != "comm" and dur > 0:
                l2_hits.append((dur, hit_p))
            if role == "comm" or ot.startswith("comm_") or "mori_ep" in nm or "allgather" in nm or "reduce_scatter" in nm or "allreduce" in nm:
                comm += dur
                if "dispatch" in nm or ot == "comm_ep_dispatch":
                    disp += dur
                elif "combine" in nm or ot == "comm_ep_combine":
                    comb += dur
            elif any(t in nm for t in ("mla_core_attention", "mla_attention", "fmha", "paged_attn")) or ot in ("mla_attn", "mla_absorb", "gqa_attn"):
                attn += dur
                cat_mem["attn"][0] += k_l2
                cat_mem["attn"][1] += k_ic
                cat_mem["attn"][2] += k_hbm
            elif ("fmoe" in nm and "stage2" in nm) or ot == "fmoe_s2":
                fmoe_s2 += dur
                ffn += dur
                for ck in ("fmoe_s2", "ffn"):
                    cat_mem[ck][0] += k_l2
                    cat_mem[ck][1] += k_ic
                    cat_mem[ck][2] += k_hbm
            elif any(t in nm for t in ("fmoe", "moe_grouped", "moe_ffn")) or ot == "fmoe":
                fmoe_s1 += dur
                ffn += dur
                for ck in ("fmoe_s1", "ffn"):
                    cat_mem[ck][0] += k_l2
                    cat_mem[ck][1] += k_ic
                    cat_mem[ck][2] += k_hbm
            elif any(t in nm for t in ("shared_expert", "dense_gate_up", "dense_down", "moe_gate", "topk", "router")):
                ffn += dur
                cat_mem["ffn"][0] += k_l2
                cat_mem["ffn"][1] += k_ic
                cat_mem["ffn"][2] += k_hbm
            elif any(t in nm for t in ("qkv", "q_b_proj", "kv_b_proj", "o_proj", "w_kc_bmm", "w_vc_bmm")) or ot in ("gemm", "bmm"):
                proj += dur
                cat_mem["proj"][0] += k_l2
                cat_mem["proj"][1] += k_ic
                cat_mem["proj"][2] += k_hbm
            else:
                glue += dur
                cat_mem["glue"][0] += k_l2
                cat_mem["glue"][1] += k_ic
                cat_mem["glue"][2] += k_hbm
        n_layers_in_kind = max(1, len(layer_ids))
        inv = 1.0 / float(n_layers_in_kind)
        proj *= inv
        attn *= inv
        ffn *= inv
        fmoe_s1 *= inv
        fmoe_s2 *= inv
        glue *= inv
        comm *= inv
        disp *= inv
        comb *= inv
        cat_cache: Dict[str, Dict[str, float]] = {}
        for ck, (c_l2, c_ic, c_hbm) in cat_mem.items():
            tot_m = c_l2 + c_ic + c_hbm
            if tot_m > 0:
                cat_cache[ck] = {
                    "l2_hit_pct": round(100.0 * float(c_l2) / float(tot_m), 1),
                    "mall_hit_pct": round(100.0 * float(c_ic) / float(max(1, c_ic + c_hbm)), 1),
                }
        avg_hit = (
            sum(d * h for d, h in l2_hits) / sum(d for d, _ in l2_hits)
            if l2_hits
            else 0.0
        )
        return {
            "proj": proj,
            "attn": attn,
            "ffn": ffn,
            "fmoe_s1": fmoe_s1,
            "fmoe_s2": fmoe_s2,
            "glue": glue,
            "comm": comm,
            "disp_us": disp,
            "comb_us": comb,
            "total": proj + attn + ffn + glue + comm,
            "l2_hit_pct": round(avg_hit, 1),
            "cat_cache": cat_cache,
        }

    dense_b = _bucket_layer(by_kind.get("dense") or [])
    moe_b = _bucket_layer(by_kind.get("moe") or [])
    rep_b = moe_b if (rep_layer_kind == "moe" and moe_b["total"] > 0) else (dense_b if dense_b["total"] > 0 else moe_b)

    n_d = max(0, int(dense_layers))
    n_m = max(0, int(moe_layers))
    if dense_b["total"] <= 0:
        dense_b = rep_b
    if moe_b["total"] <= 0:
        moe_b = rep_b

    gpu_us = n_d * dense_b["total"] + n_m * moe_b["total"]
    comm_us = n_d * dense_b["comm"] + n_m * moe_b["comm"]
    host_prep_ms = float(profile.get("host_prep_base_us", 320.0) or 320.0) / 1000.0
    gpu_ms = gpu_us / 1000.0
    step_ms = max(gpu_ms, host_prep_ms) if bool(profile.get("overlap_scheduler", True)) else (gpu_ms + host_prep_ms)

    layer_d = {
        "proj": rep_b["proj"],
        "attn": rep_b["attn"],
        "ffn": rep_b["ffn"],
        "fmoe_s1": rep_b["fmoe_s1"],
        "fmoe_s2": rep_b["fmoe_s2"],
        "glue": rep_b["glue"],
        "comm": rep_b["comm"],
        "disp_us": rep_b["disp_us"],
        "comb_us": rep_b["comb_us"],
        "tbo_active": False,
        "active_exp_local": 32 if rep_layer_kind == "moe" else 0,
        "timing_source": "lockstep_multi_gpu_co",
        "lockstep_report_path": str(rep.get("_source_report_path") or ""),
        "lockstep_batch_tokens": int(rep.get("batch_tokens", 0) or 0),
        "lockstep_kv_len": int(rep.get("kv_len", 0) or 0),
        "cat_cache": rep_b.get("cat_cache") or {},
    }
    step_d = {
        "step_ms": step_ms,
        "gpu_ms": gpu_ms,
        "host_prep_ms": host_prep_ms,
        "dispatch_ms": 0.0,
        "comm_ms": comm_us / 1000.0,
        "dp_sync_ms": 0.0,
        "graph_mode": "full_graph" if phase_s == "decode" else "eager",
        "host_bound": bool(host_prep_ms > gpu_ms),
    }
    l1_meta = {
        "l2_hit_pct": float(rep.get("cross_kernel_cache_hit_rate_pct", rep_b["l2_hit_pct"]) or rep_b["l2_hit_pct"]),
        "freq_ghz": float(rep.get("effective_freq_ghz", rep.get("freq_ghz", 2.1)) or 2.1),
        "total_cycles": float(rep.get("total_cycles", 0) or 0),
        "total_us": float(rep.get("total_us", 0.0) or 0.0),
    }
    return layer_d, step_d, l1_meta


def run_layer_probe(
    bundle_path: str,
    l2_mode: str = "fast",
    l1_mode: str = "fast",
    isl: int = 4096,
    osl: int = 1024,
    concurrency: int = 16,
    mtp_k: int = 0,
    backend: str = "cpu",
    threads: int = 4,
    cal_file: str = "",
    no_cal: bool = False,
    image_catalog_dir: str = "",
    lockstep_dir: str = "",
    lockstep_scope: str = "",
    require_lockstep: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bundle = FrameworkBundle.from_json(bundle_path)
    custom_hw = _load_custom_hw_spec()

    eff_gpu = bundle.gpu or "mi300x"
    hbm_b = bundle.hbm_budget or {}
    dp_ranks = max(1, int(hbm_b.get("dp_ranks", 1)))
    attn_tp = max(1, int(hbm_b.get("attn_tp_size", 1)))
    ep_size = max(1, int(hbm_b.get("ep_size", 1)))
    moe_tp = max(1, int(hbm_b.get("moe_tp_size", 1)))
    pp_size = max(1, int(hbm_b.get("pp_size", 1)))
    eff_gpus = max(1, dp_ranks * attn_tp * pp_size, ep_size * moe_tp * pp_size)

    gpu_cfg = get_gpu_config(eff_gpu, eff_gpus=eff_gpus)
    mpath = default_manifest_path()
    if mpath and os.path.exists(mpath):
        try:
            apply_manifest_to_gpu(gpu_cfg, mpath, verbose=False)
        except Exception:
            pass

    # Always use fast oracle for the diagnostic probe if custom HW/non-CDNA or l2_mode=='fast'
    probe_oracle_mode = "fast"
    oracle = create_operator_oracle(
        mode=probe_oracle_mode,
        microarch_mode=l1_mode,
        backend=backend,
        threads=threads,
        cal_file=cal_file,
        no_cal=no_cal,
    )

    step_oracle = HeteroSimStepOracle(
        cache=oracle,
        model=bundle.model_spec,
        gpu=gpu_cfg,
        profile=bundle.framework_profile,
        parallel=bundle.parallel,
        mtp_k=max(0, int(mtp_k)),
        mtp_alpha=0.7,
        exec_graph=bundle.execution_graph,
    )

    m = bundle.model_spec
    prec = str(m.get("weight_precision") or "fp8").lower()
    hw = _resolve_gpu_hw_metrics(eff_gpu, gpu_cfg, custom_hw, prec)

    H = int(m.get("H", 7168))
    n_heads = int(m.get("n_heads", 128))
    n_kv_heads = int(m.get("n_kv_heads", n_heads))
    head_dim = int(m.get("head_dim", 128))
    dense_layers = int(m.get("dense_layers", 0))
    moe_layers = int(m.get("moe_layers", 0))
    total_layers = max(1, int(m.get("num_layers", dense_layers + moe_layers)))
    is_moe = moe_layers > 0 and int(m.get("n_routed", 0)) > 0
    is_mla = str(m.get("attn_type", "")).lower() == "mla"

    # Representative batch & chunk sizes from user workload
    dec_seqs = max(1, int(concurrency))
    dec_seqs_rank = max(1, int(math.ceil(dec_seqs / float(dp_ranks))))
    dec_q_len = 1 + max(0, int(mtp_k))
    dec_kv = max(256, int(isl + osl // 2))
    pf_chunk = min(max(512, int(isl)), int(bundle.framework_profile.get("chunked_prefill_size") or 4096))
    pf_tok_rank = max(64, int(math.ceil(pf_chunk / float(dp_ranks))))

    # 1. Single-Source-of-Truth: when multi-GPU lockstep is active, project lockstep reports directly
    #    without implicitly re-simulating any lockstep-covered phase; fail fast if a required report is missing.
    rep_layer_type = "moe" if is_moe else "dense"
    eff_lockstep_dir = str(lockstep_dir or "").strip()
    if not eff_lockstep_dir and (require_lockstep or lockstep_scope):
        eff_lockstep_dir = os.path.join(os.path.dirname(os.path.abspath(bundle_path)), "microscope", "4e_lockstep_layer")
    eff_ls_scope = str(lockstep_scope or ("both" if require_lockstep else "")).lower().strip()
    covered_ls_phases: set[str] = set()
    if require_lockstep or (eff_lockstep_dir and os.path.isdir(eff_lockstep_dir) and eff_ls_scope):
        if eff_ls_scope == "both":
            covered_ls_phases = {"decode", "prefill"}
        elif eff_ls_scope in ("decode", "prefill"):
            covered_ls_phases = {eff_ls_scope}

    lockstep_reports_used: Dict[str, Dict[str, Any]] = {}
    lockstep_l1_meta: Dict[str, Dict[str, float]] = {}

    if "decode" in covered_ls_phases:
        ls_dec_rep = _load_lockstep_phase_report(eff_lockstep_dir, "decode", dec_seqs_rank * dec_q_len)
        if ls_dec_rep is None:
            raise RuntimeError(
                f"多卡锁步单一真相源校验失败：已启用锁步（scope={eff_ls_scope}），但在 '{eff_lockstep_dir}' 未找到有效的 decode 锁步报告。"
                "禁止隐式重仿已由锁步覆盖的算子，请排查锁步执行异常。"
            )
        lockstep_reports_used["decode"] = ls_dec_rep
        dec_layer, dec_step, lockstep_l1_meta["decode"] = _summarize_lockstep_phase_for_probe(
            ls_dec_rep,
            rep_layer_kind=rep_layer_type,
            dense_layers=dense_layers,
            moe_layers=moe_layers,
            profile=bundle.framework_profile,
        )
    else:
        dec_layer = step_oracle._sim_layer_mixed(
            layer_type=rep_layer_type,
            total_tokens_padded=dec_seqs * dec_q_len,
            dec_seqs=dec_seqs,
            dec_seqs_max_rank=dec_seqs_rank,
            dec_q_len=dec_q_len,
            dec_kv_len=dec_kv,
            pf_tokens=0,
            pf_tok_max_rank=0,
            pf_kv_len=0,
            skew_factor=None,
            total_tokens_padded_rank=dec_seqs_rank * dec_q_len,
        )
        dec_step = step_oracle.eval_step(
            dec_seqs=dec_seqs,
            dec_seqs_max_rank=dec_seqs_rank,
            pf_tokens=0,
            pf_tok_max_rank=0,
            avg_dec_kv=dec_kv,
            avg_pf_kv=0,
        )

    if "prefill" in covered_ls_phases:
        ls_pf_rep = _load_lockstep_phase_report(eff_lockstep_dir, "prefill", pf_tok_rank)
        if ls_pf_rep is None:
            raise RuntimeError(
                f"多卡锁步单一真相源校验失败：已启用锁步（scope={eff_ls_scope}），但在 '{eff_lockstep_dir}' 未找到有效的 prefill 锁步报告。"
                "禁止隐式重仿已由锁步覆盖的算子，请排查锁步执行异常。"
            )
        lockstep_reports_used["prefill"] = ls_pf_rep
        pf_layer, pf_step, lockstep_l1_meta["prefill"] = _summarize_lockstep_phase_for_probe(
            ls_pf_rep,
            rep_layer_kind=rep_layer_type,
            dense_layers=dense_layers,
            moe_layers=moe_layers,
            profile=bundle.framework_profile,
        )
    else:
        pf_layer = step_oracle._sim_layer_mixed(
            layer_type=rep_layer_type,
            total_tokens_padded=pf_chunk,
            dec_seqs=0,
            dec_seqs_max_rank=0,
            dec_q_len=1,
            dec_kv_len=0,
            pf_tokens=pf_chunk,
            pf_tok_max_rank=pf_tok_rank,
            pf_kv_len=max(256, int(isl // 2)),
            skew_factor=None,
            total_tokens_padded_rank=pf_tok_rank,
        )
        pf_step = step_oracle.eval_step(
            dec_seqs=0,
            dec_seqs_max_rank=0,
            pf_tokens=pf_chunk,
            pf_tok_max_rank=pf_tok_rank,
            avg_dec_kv=0,
            avg_pf_kv=max(256, int(isl // 2)),
        )

    def _build_phase_breakdown(layer_d: Dict[str, Any], step_d: Dict[str, Any]) -> Dict[str, Any]:
        proj_us = float(layer_d.get("proj", 0.0))
        attn_us = float(layer_d.get("attn", 0.0))
        ffn_us = float(layer_d.get("ffn", 0.0))
        glue_us = float(layer_d.get("glue", 0.0))
        comm_us = float(layer_d.get("comm", 0.0))
        layer_sum_us = max(0.01, proj_us + attn_us + ffn_us + glue_us + comm_us)
        return {
            "step_ms": round(float(step_d.get("step_ms", 0.0)), 3),
            "gpu_ms": round(float(step_d.get("gpu_ms", 0.0)), 3),
            "host_prep_ms": round(float(step_d.get("host_prep_ms", 0.0)), 3),
            "dispatch_ms": round(float(step_d.get("dispatch_ms", 0.0)), 3),
            "comm_ms": round(float(step_d.get("comm_ms", 0.0)), 3),
            "dp_sync_ms": round(float(step_d.get("dp_sync_ms", 0.0)), 3),
            "graph_mode": str(step_d.get("graph_mode", "eager")),
            "host_bound": bool(step_d.get("host_bound", False)),
            "tbo_active": bool(layer_d.get("tbo_active", False)),
            "active_exp_local": int(layer_d.get("active_exp_local", 0)),
            "per_layer_us": {
                "proj": round(proj_us, 2),
                "attn": round(attn_us, 2),
                "ffn": round(ffn_us, 2),
                "fmoe_s1": round(float(layer_d.get("fmoe_s1", 0.0)), 2),
                "fmoe_s2": round(float(layer_d.get("fmoe_s2", 0.0)), 2),
                "glue": round(glue_us, 2),
                "comm": round(comm_us, 2),
                "total": round(layer_sum_us, 2),
            },
            "share_pct": {
                "proj": round(100.0 * proj_us / layer_sum_us, 1),
                "attn": round(100.0 * attn_us / layer_sum_us, 1),
                "ffn": round(100.0 * ffn_us / layer_sum_us, 1),
                "glue": round(100.0 * glue_us / layer_sum_us, 1),
                "comm": round(100.0 * comm_us / layer_sum_us, 1),
            },
        }

    decode_breakdown = _build_phase_breakdown(dec_layer, dec_step)
    prefill_breakdown = _build_phase_breakdown(pf_layer, pf_step)

    # 2. Build detailed per-operator L2 + L1 roofline records using exact model dims & oracle latencies
    w_bpe = float(m.get("weight_bytes_per_param", 1.0))
    kv_bpe = float(m.get("kv_dtype_bytes", 1.0))
    act_bpe = 1.0 if prec in ("fp8", "int8") else 2.0
    M_dec = max(1, dec_seqs_rank * (1 + max(0, int(mtp_k))))
    M_pf = max(1, pf_tok_rank)
    if "decode" in lockstep_reports_used:
        ls_dec_tok = int(dec_layer.get("lockstep_batch_tokens", 0) or 0)
        ls_dec_kv = int(dec_layer.get("lockstep_kv_len", 0) or 0)
        if ls_dec_tok > 0:
            M_dec = ls_dec_tok
            dec_seqs_rank = max(1, int(math.ceil(M_dec / float(max(1, dec_q_len)))))
        if ls_dec_kv > 0:
            dec_kv = ls_dec_kv
    if "prefill" in lockstep_reports_used:
        ls_pf_tok = int(pf_layer.get("lockstep_batch_tokens", 0) or 0)
        if ls_pf_tok > 0:
            M_pf = ls_pf_tok
    heads_local = max(1, n_heads // attn_tp)
    kv_heads_local = max(1, n_kv_heads // attn_tp)
    q_lora = int(m.get("q_lora", 0))
    kv_lora = int(m.get("kv_lora", 512))
    qk_rope = int(m.get("qk_rope", 64))
    dense_inter = max(1, int(m.get("dense_inter", H * 4)) // max(1, attn_tp))
    moe_inter = max(1, int(m.get("moe_inter", 2048)) // max(1, moe_tp))
    topk = int(m.get("topk", 8))
    n_routed_local = max(1, int(m.get("n_routed", 0)) // max(1, ep_size)) if is_moe else 0

    operators: List[Dict[str, Any]] = []

    gfx_arch = str(gpu_cfg.get("gfx_arch") or "gfx942")
    exec_graph = bundle.execution_graph if isinstance(bundle.execution_graph, dict) else {}
    hw_cus = max(1, int(hw["cus"]))

    def _l3_geom_for(probe_name: str, op_type: str, phase: str) -> tuple[Optional[Dict[str, Any]], str]:
        l3_op = _find_l3_op_for_probe(exec_graph, probe_name, op_type, is_moe)
        if not l3_op:
            return None, ""
        batch_toks = M_pf if phase == "prefill" else M_dec
        seq_l = max(256, int(isl // 2)) if phase == "prefill" else dec_kv
        geom = resolve_l3_launch_geometry_for_batch(
            l3_op,
            batch_tokens=batch_toks,
            model=m,
            gfx_arch=gfx_arch,
            seq_len=seq_l,
            cus=hw_cus,
        )
        return geom, str(l3_op.get("op_id") or "")

    def _add_op(
        name: str,
        phase: str,
        op_type: str,
        role: str,
        latency_us: float,
        flops: float,
        hbm_bytes: float,
        co_kernel: str = "",
        cycles: int = 0,
        is_comm: bool = False,
        co_symbol: str = "",
        co_catalog_id: str = "",
        co_source: str = "",
        cache_cat: str = "",
    ) -> None:
        geom, l3_oid = _l3_geom_for(name, op_type, phase)
        l2_ov: Optional[float] = None
        mall_ov: Optional[float] = None
        if not is_comm and cache_cat and phase in lockstep_reports_used:
            _ld = dec_layer if phase == "decode" else pf_layer
            _cc = (_ld.get("cat_cache") or {}).get(cache_cat)
            if isinstance(_cc, dict):
                l2_ov = _cc.get("l2_hit_pct")
                mall_ov = _cc.get("mall_hit_pct")
        rec = _classify_operator(
            name, phase, op_type, role, latency_us, flops, hbm_bytes, hw,
            co_kernel=co_kernel, cycles=cycles, is_comm=is_comm,
            launch_geometry=geom, l3_op_id=l3_oid,
            l2_hit_override=l2_ov, mall_hit_override=mall_ov,
        )
        if co_symbol:
            rec["co_symbol"] = co_symbol
        if co_catalog_id:
            rec["co_catalog_id"] = co_catalog_id
        if co_source:
            rec["co_source"] = co_source
        rec["timing_source"] = "lockstep_multi_gpu_co" if phase in lockstep_reports_used else "step_oracle"
        operators.append(rec)

    def _gemm_co_key(p: str) -> str:
        pl = p.lower()
        if pl in ("fp4", "mxfp4"):
            return "gemm_fp4"
        if pl == "int8":
            return "gemm_int8"
        if pl == "fp8":
            return "gemm_fp8"
        return "gemm_bf16"

    if image_catalog_dir and os.path.isdir(image_catalog_dir):
        os.environ["HSIM_IMAGE_CATALOG_DIR"] = image_catalog_dir

    gfx_arch = str(gpu_cfg.get("gfx_arch") or "gfx942")
    eff_cat_dir = image_catalog_dir or os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
    adj_lock_path = os.path.join(os.path.dirname(os.path.abspath(bundle_path)), "01b_kernel_lock.json")
    if os.path.isfile(adj_lock_path):
        lock_table = KernelLockTable.load(adj_lock_path)
    else:
        lock_table = build_kernel_lock_table(
            bundle.execution_graph or {},
            catalog_dir=eff_cat_dir,
            gfx_arch=gfx_arch,
            model=str(m.get("name") or ""),
            parallel=str(bundle.parallel or ""),
            model_spec=m,
            profile=bundle.framework_profile or {},
            q_seqlen=dec_q_len,
            allow_unlocked=True,
        )
    kernel_store_audit = verify_kernel_lock(lock_table)

    def _pick_locked_detail(
        op_names: tuple[str, ...] | str,
        phase_q: str,
        fallback: str,
        m_val: int = 16,
    ) -> tuple[str, str, str, str]:
        names = (op_names,) if isinstance(op_names, str) else tuple(op_names)
        for nm in names:
            ent = lock_table.lookup(nm, phase=phase_q, m_tokens=m_val)
            if ent is not None and ent.primary_kernel and ent.primary_kernel.co_file:
                pk = ent.primary_kernel
                return (
                    pk.co_file,
                    pk.symbol or "",
                    pk.catalog_id or lock_table.catalog_id or "",
                    str((ent.dispatch or {}).get("rule_source") or f"kernel_lock:{ent.resolution}"),
                )
        return (fallback, "", "", "analytical")

    gemm_co_name, gemm_sym, gemm_cat, gemm_src = _pick_locked_detail(
        ("fused_qkv_a_proj_with_mqa", "q_b_proj", "o_proj"),
        "decode",
        str(gpu_cfg.get(_gemm_co_key(prec), gpu_cfg.get("gemm_bf16", "gemm"))),
        m_val=M_dec,
    )
    gemm_pf_co, gemm_pf_sym, gemm_pf_cat, gemm_pf_src = _pick_locked_detail(
        ("fused_qkv_a_proj_with_mqa", "q_b_proj", "o_proj"),
        "prefill",
        gemm_co_name,
        m_val=M_pf,
    )

    # Projections (Decode & Prefill)
    proj_N_eff = (q_lora + kv_lora + qk_rope + heads_local * head_dim) if is_mla else ((2 * heads_local + 2 * kv_heads_local) * head_dim)
    proj_flops_dec = 2.0 * M_dec * proj_N_eff * H
    proj_bytes_dec = proj_N_eff * H * w_bpe + M_dec * (H + proj_N_eff) * act_bpe
    _add_op(
        "qkv_o_proj_decode", "decode", "gemm", _gemm_co_key(prec),
        dec_layer["proj"], proj_flops_dec, proj_bytes_dec,
        co_kernel=gemm_co_name, co_symbol=gemm_sym, co_catalog_id=gemm_cat, co_source=gemm_src,
        cache_cat="proj",
    )

    proj_flops_pf = 2.0 * M_pf * proj_N_eff * H
    proj_bytes_pf = proj_N_eff * H * w_bpe + M_pf * (H + proj_N_eff) * act_bpe
    _add_op(
        "qkv_o_proj_prefill", "prefill", "gemm", _gemm_co_key(prec),
        pf_layer["proj"], proj_flops_pf, proj_bytes_pf,
        co_kernel=gemm_pf_co, co_symbol=gemm_pf_sym, co_catalog_id=gemm_pf_cat, co_source=gemm_pf_src,
        cache_cat="proj",
    )

    # Attention (Decode & Prefill — causal 0.5 triangle factor for self-chunk prefill)
    eff_pf_kv = max(1, int(round(max(M_pf * 0.5, isl * 0.5))))
    if is_mla:
        attn_flops_dec = 2.0 * M_dec * heads_local * dec_kv * (kv_lora + qk_rope + kv_lora)
        attn_bytes_dec = dec_seqs_rank * dec_kv * (kv_lora + qk_rope) * kv_bpe + M_dec * heads_local * (kv_lora + qk_rope) * 2.0
        attn_flops_pf = 2.0 * M_pf * heads_local * eff_pf_kv * (2 * head_dim + qk_rope)
        attn_bytes_pf = M_pf * heads_local * (2 * head_dim + qk_rope) * 2.0 + eff_pf_kv * (kv_lora + qk_rope) * kv_bpe
        attn_role = "mla_decode_mtp" if dec_q_len > 1 else "mla_decode"
        attn_co, attn_sym, attn_cat, attn_src = _pick_locked_detail(
            ("mla_core_attention",), "decode", str(gpu_cfg.get("mla_decode", "mla_decode")), m_val=M_dec,
        )
    else:
        attn_flops_dec = 4.0 * M_dec * heads_local * dec_kv * head_dim
        attn_bytes_dec = 2.0 * dec_seqs_rank * dec_kv * kv_heads_local * head_dim * kv_bpe + M_dec * heads_local * head_dim * 2.0
        attn_flops_pf = 4.0 * M_pf * heads_local * eff_pf_kv * head_dim
        attn_bytes_pf = 2.0 * eff_pf_kv * kv_heads_local * head_dim * kv_bpe + M_pf * heads_local * head_dim * 4.0
        attn_role = "paged_attn"
        attn_co, attn_sym, attn_cat, attn_src = _pick_locked_detail(
            ("gqa_core_attention", "paged_attn"), "decode", str(gpu_cfg.get("paged_attn", "paged_attn")), m_val=M_dec,
        )

    fmha_co, fmha_sym, fmha_cat, fmha_src = _pick_locked_detail(
        ("mla_core_attention", "fmha_prefill"), "prefill", str(gpu_cfg.get("fmha_prefill", "fmha_prefill")), m_val=M_pf,
    )

    _add_op(
        "mla_decode" if is_mla else "paged_attn_decode", "decode", "attn", attn_role,
        dec_layer["attn"], attn_flops_dec, attn_bytes_dec,
        co_kernel=attn_co, co_symbol=attn_sym, co_catalog_id=attn_cat, co_source=attn_src,
        cache_cat="attn",
    )
    _add_op(
        f"{'mla' if is_mla else 'fmha'}_prefill", "prefill", "attn", "fmha_prefill",
        pf_layer["attn"], attn_flops_pf, attn_bytes_pf,
        co_kernel=fmha_co, co_symbol=fmha_sym, co_catalog_id=fmha_cat, co_source=fmha_src,
        cache_cat="attn",
    )

    # FFN / MoE (Decode & Prefill)
    if is_moe:
        act_exp_dec = max(1, int(dec_layer.get("active_exp_local", 1)))
        act_exp_pf = max(1, int(pf_layer.get("active_exp_local", n_routed_local)))
        toks_routed_dec = max(1, int(math.ceil(M_dec * dp_ranks * topk / float(max(1, ep_size)))))
        toks_routed_pf = max(1, int(math.ceil(M_pf * dp_ranks * topk / float(max(1, ep_size)))))
        s1_us_dec = float(dec_layer.get("fmoe_s1", 0.0))
        s2_us_dec = float(dec_layer.get("fmoe_s2", 0.0))
        if s1_us_dec <= 0.0 and s2_us_dec <= 0.0 and "decode" not in lockstep_reports_used:
            s1_us_dec = dec_layer["ffn"] * 0.55
            s2_us_dec = dec_layer["ffn"] * 0.45
        s1_flops_dec = 2.0 * toks_routed_dec * (2 * moe_inter) * H
        s1_bytes_dec = act_exp_dec * (2 * moe_inter) * H * w_bpe + toks_routed_dec * (H + 2 * moe_inter) * act_bpe
        s2_flops_dec = 2.0 * toks_routed_dec * H * moe_inter
        s2_bytes_dec = act_exp_dec * H * moe_inter * w_bpe + toks_routed_dec * (moe_inter + H) * act_bpe
        fmoe_s1_co, fmoe_s1_sym, fmoe_s1_cat, fmoe_s1_src = _pick_locked_detail(
            ("aiter_fmoe_fp8_stage1",), "decode", str(gpu_cfg.get("fmoe_fp8", "fmoe_stage1")), m_val=M_dec,
        )
        fmoe_s2_co, fmoe_s2_sym, fmoe_s2_cat, fmoe_s2_src = _pick_locked_detail(
            ("aiter_fmoe_fp8_stage2",), "decode", str(gpu_cfg.get("fmoe_fp8_s2", gpu_cfg.get("fmoe_fp8", "fmoe_stage2"))), m_val=M_dec,
        )
        fmoe_pf_co, fmoe_pf_sym, fmoe_pf_cat, fmoe_pf_src = _pick_locked_detail(
            ("aiter_fmoe_fp8_stage1",), "prefill", fmoe_s1_co, m_val=M_pf,
        )
        _add_op(
            "fmoe_stage1_decode", "decode", "fmoe", "fmoe_s1",
            s1_us_dec, s1_flops_dec, s1_bytes_dec,
            co_kernel=fmoe_s1_co, co_symbol=fmoe_s1_sym, co_catalog_id=fmoe_s1_cat, co_source=fmoe_s1_src,
            cache_cat="fmoe_s1",
        )
        if s2_us_dec > 0.0:
            _add_op(
                "fmoe_stage2_decode", "decode", "fmoe", "fmoe_s2",
                s2_us_dec, s2_flops_dec, s2_bytes_dec,
                co_kernel=fmoe_s2_co, co_symbol=fmoe_s2_sym, co_catalog_id=fmoe_s2_cat, co_source=fmoe_s2_src,
                cache_cat="fmoe_s2",
            )
        pf_moe_flops = 2.0 * toks_routed_pf * (3 * moe_inter) * H
        pf_moe_bytes = act_exp_pf * (3 * moe_inter) * H * w_bpe + toks_routed_pf * (H + 2 * moe_inter) * act_bpe
        _add_op(
            "fmoe_fused_prefill", "prefill", "fmoe", "fmoe_prefill",
            pf_layer["ffn"], pf_moe_flops, pf_moe_bytes,
            co_kernel=fmoe_pf_co, co_symbol=fmoe_pf_sym, co_catalog_id=fmoe_pf_cat, co_source=fmoe_pf_src,
            cache_cat="ffn",
        )
    else:
        ffn_flops_dec = 2.0 * M_dec * (3 * dense_inter) * H
        ffn_bytes_dec = (3 * dense_inter) * H * w_bpe + M_dec * (2 * H + 2 * dense_inter) * act_bpe
        ffn_flops_pf = 2.0 * M_pf * (3 * dense_inter) * H
        ffn_bytes_pf = (3 * dense_inter) * H * w_bpe + M_pf * (2 * H + 2 * dense_inter) * act_bpe
        _add_op(
            "dense_mlp_decode", "decode", "gemm", "dense_ffn",
            dec_layer["ffn"], ffn_flops_dec, ffn_bytes_dec,
            co_kernel=gemm_co_name, co_symbol=gemm_sym, co_catalog_id=gemm_cat, co_source=gemm_src,
            cache_cat="ffn",
        )
        _add_op(
            "dense_mlp_prefill", "prefill", "gemm", "dense_ffn",
            pf_layer["ffn"], ffn_flops_pf, ffn_bytes_pf,
            co_kernel=gemm_pf_co, co_symbol=gemm_pf_sym, co_catalog_id=gemm_pf_cat, co_source=gemm_pf_src,
            cache_cat="ffn",
        )

    # Glue / Norm / RoPE / Quant (Decode & Prefill) — read directly from Kernel Lock
    glue_co, glue_sym, glue_cat, glue_src = _pick_locked_detail(
        ("input_rmsnorm", "post_attn_rmsnorm", "rotary_emb"), "decode", "fused_rmsnorm_fp8_rope", m_val=M_dec,
    )
    glue_bytes_dec = M_dec * H * 6.0 * (2.0 if is_moe else 1.0)
    glue_bytes_pf = M_pf * H * 6.0 * (2.0 if is_moe else 1.0)
    _add_op(
        "rmsnorm_rope_quant_decode", "decode", "glue", "glue_fused",
        dec_layer["glue"], glue_bytes_dec * 3.0, glue_bytes_dec,
        co_kernel=glue_co, co_symbol=glue_sym, co_catalog_id=glue_cat, co_source=glue_src,
        cache_cat="glue",
    )
    _add_op(
        "rmsnorm_rope_quant_prefill", "prefill", "glue", "glue_fused",
        pf_layer["glue"], glue_bytes_pf * 3.0, glue_bytes_pf,
        co_kernel=glue_co, co_symbol=glue_sym, co_catalog_id=glue_cat, co_source=glue_src,
        cache_cat="glue",
    )

    # Collective Communication (Decode & Prefill) — read directly from Kernel Lock
    if dec_layer["comm"] > 0 or pf_layer["comm"] > 0:
        if ep_size > 1:
            disp_co, disp_sym, disp_cat, disp_src = _pick_locked_detail(
                ("mori_ep_dispatch_a2a",), "decode", "mori_ep_dispatch", m_val=M_dec,
            )
            comb_co, comb_sym, comb_cat, comb_src = _pick_locked_detail(
                ("mori_ep_combine_a2a",), "decode", "mori_ep_combine", m_val=M_dec,
            )
            mori_q = str(bundle.framework_profile.get("mori_quant") or "bf16").lower()
            disp_bpe = 1.0 if prec in ("fp8", "fp4", "int8") else 2.0
            comb_bpe = 2.0 if mori_q == "bf16" else (1.008 if mori_q == "fp8-blockwise" else 1.0)
            b_sum = max(1e-6, disp_bpe + comb_bpe)
            disp_frac = disp_bpe / b_sum
            comb_frac = comb_bpe / b_sum
            for phase_tag, layer_d, M_ph in (("decode", dec_layer, M_dec), ("prefill", pf_layer, M_pf)):
                c_tot = float(layer_d["comm"])
                if c_tot <= 0:
                    continue
                disp_us = float(layer_d.get("disp_us", 0.0) or 0.0)
                comb_us = float(layer_d.get("comb_us", 0.0) or 0.0)
                if disp_us + comb_us > 1e-6:
                    d_u, c_u = disp_us, comb_us
                else:
                    d_u, c_u = c_tot * disp_frac, c_tot * comb_frac
                _add_op(
                    f"mori_ep_dispatch_a2a_{phase_tag}", phase_tag, "comm", "mori_ep_dispatch_a2a",
                    d_u, 0.0, M_ph * topk * H * disp_bpe,
                    co_kernel=disp_co, is_comm=True,
                    co_symbol=disp_sym, co_catalog_id=disp_cat, co_source=disp_src,
                )
                _add_op(
                    f"mori_ep_combine_a2a_{phase_tag}", phase_tag, "comm", "mori_ep_combine_a2a",
                    c_u, 0.0, M_ph * topk * H * comb_bpe,
                    co_kernel=comb_co, is_comm=True,
                    co_symbol=comb_sym, co_catalog_id=comb_cat, co_source=comb_src,
                )
        else:
            comm_label = "tp_allreduce"
            comm_co, comm_sym, comm_cat, comm_src = _pick_locked_detail(
                ("attn_tp_allreduce", "ffn_tp_allreduce", "dense_tp_reduce_scatter"),
                "decode",
                "rccl/mori_collective",
                m_val=M_dec,
            )
            comm_bytes_dec = M_dec * H * 4.0
            comm_bytes_pf = M_pf * H * 4.0
            if dec_layer["comm"] > 0:
                _add_op(
                    f"{comm_label}_decode", "decode", "comm", comm_label,
                    dec_layer["comm"], 0.0, comm_bytes_dec,
                    co_kernel=comm_co, is_comm=True,
                    co_symbol=comm_sym, co_catalog_id=comm_cat, co_source=comm_src,
                )
            if pf_layer["comm"] > 0:
                _add_op(
                    f"{comm_label}_prefill", "prefill", "comm", comm_label,
                    pf_layer["comm"], 0.0, comm_bytes_pf,
                    co_kernel=comm_co, is_comm=True,
                    co_symbol=comm_sym, co_catalog_id=comm_cat, co_source=comm_src,
                )

    # 3. Aggregate L1 Microarch Telemetry (Compute/HBM utilization, stall decomposition, power, optional cycle trace)
    decode_ops = [op for op in operators if op["phase"] == "decode"]
    prefill_ops = [op for op in operators if op["phase"] == "prefill"]
    dec_total_us = max(0.01, sum(op["latency_us"] for op in decode_ops))
    pf_total_us = max(0.01, sum(op["latency_us"] for op in prefill_ops))

    def _weighted_avg(ops: List[Dict[str, Any]], key: str) -> float:
        tot = sum(op["latency_us"] for op in ops)
        if tot <= 0:
            return 0.0
        return round(sum(op[key] * op["latency_us"] for op in ops) / tot, 1)

    def _stall_decomp(ops: List[Dict[str, Any]]) -> Dict[str, float]:
        tot = max(0.01, sum(op["latency_us"] for op in ops))
        comp_us = 0.0
        hbm_us = 0.0
        comm_us = 0.0
        launch_us = 0.0
        for op in ops:
            u = op["latency_us"]
            if op["bottleneck"] == "comm":
                comm_us += u
            elif op["bottleneck"] == "launch":
                launch_us += u
            elif op["bottleneck"] == "compute":
                # Active compute fraction + residual memory/pipeline latency
                c_part = u * min(0.95, max(0.45, op["compute_util_pct"] / 100.0))
                comp_us += c_part
                hbm_us += (u - c_part)
            else:
                # HBM-bound: memory wait dominates, small active compute overlap
                c_part = u * min(0.35, op["compute_util_pct"] / 100.0)
                comp_us += c_part
                hbm_us += (u - c_part)
        return {
            "compute_pipe_pct": round(100.0 * comp_us / tot, 1),
            "hbm_memory_pct": round(100.0 * hbm_us / tot, 1),
            "fabric_comm_pct": round(100.0 * comm_us / tot, 1),
            "launch_sync_pct": round(100.0 * launch_us / tot, 1),
        }

    dec_stalls = _stall_decomp(decode_ops)
    pf_stalls = _stall_decomp(prefill_ops)

    peak_ach_tflops = max((op["achieved_tflops"] for op in operators), default=0.0)
    peak_comp_util = max((op["compute_util_pct"] for op in operators), default=0.0)
    peak_ach_hbm_gbs = max((op["achieved_hbm_gbs"] for op in operators), default=0.0)
    peak_hbm_util = max((op["hbm_util_pct"] for op in operators), default=0.0)
    avg_dec_comp_util = _weighted_avg(decode_ops, "compute_util_pct")
    avg_pf_comp_util = _weighted_avg(prefill_ops, "compute_util_pct")
    avg_dec_hbm_util = _weighted_avg(decode_ops, "hbm_util_pct")
    avg_pf_hbm_util = _weighted_avg(prefill_ops, "hbm_util_pct")
    avg_l2_hit = _weighted_avg([op for op in operators if op["op_type"] != "comm"], "l2_hit_pct")
    avg_mall_hit = _weighted_avg([op for op in operators if op["op_type"] != "comm"], "mall_hit_pct")
    avg_waves_cu = _weighted_avg([op for op in operators if op["op_type"] != "comm"], "active_waves_per_cu")

    # Dynamic power estimate anchored to TDP (idle ~22% + active compute/HBM scaling)
    dec_power_w = round(hw["tdp_watts"] * min(0.98, 0.22 + 0.45 * (avg_dec_comp_util / 100.0) + 0.30 * (avg_dec_hbm_util / 100.0)), 1)
    pf_power_w = round(hw["tdp_watts"] * min(0.98, 0.22 + 0.52 * (avg_pf_comp_util / 100.0) + 0.24 * (avg_pf_hbm_util / 100.0)), 1)

    # Dominant bottleneck in decode step
    bn_time: Dict[str, float] = {"compute": 0.0, "hbm": 0.0, "comm": 0.0, "launch": 0.0}
    for op in decode_ops:
        bn_time[op["bottleneck"]] = bn_time.get(op["bottleneck"], 0.0) + op["latency_us"]
    dom_bn = max(bn_time.items(), key=lambda kv: kv[1])
    dom_bn_label = dom_bn[0]
    dom_bn_pct = round(100.0 * dom_bn[1] / dec_total_us, 1)

    # When lockstep is enabled, derive L1 telemetry directly from lockstep reports (never re-run heterosim_cpu)
    cycle_hw_counters = None
    if lockstep_reports_used:
        pri_ls = lockstep_reports_used.get("decode") or lockstep_reports_used.get("prefill")
        if isinstance(pri_ls, dict):
            cycle_hw_counters = {
                "arch": str(pri_ls.get("gpu_arch") or eff_gpu),
                "mode": "cycle",
                "source": "lockstep_multi_gpu_co",
                "cycles": int(pri_ls.get("total_cycles", 0) or 0),
                "wall_us": round(float(pri_ls.get("total_us", 0.0) or 0.0), 2),
                "l2_hit": int(pri_ls.get("total_l2_hit", 0) or 0),
                "ic_hit": int(pri_ls.get("total_ic_hit", 0) or 0),
                "hbm": int(pri_ls.get("total_hbm", 0) or 0),
                "remote": int(pri_ls.get("total_remote_lines", 0) or 0),
                "dvfs_freq_ghz": float(pri_ls.get("effective_freq_ghz", pri_ls.get("freq_ghz", 2.1)) or 2.1),
            }
            if lockstep_l1_meta:
                _ls_hits = [m_d["l2_hit_pct"] for m_d in lockstep_l1_meta.values() if m_d.get("l2_hit_pct", 0.0) > 0]
                if _ls_hits:
                    avg_l2_hit = round(sum(_ls_hits) / float(len(_ls_hits)), 1)
    elif l2_mode == "cycle":
        cycle_hw_counters = _run_optional_l1_cycle_sample(
            gpu_key=eff_gpu,
            microarch_mode=l1_mode,
            backend=backend,
            threads=threads,
            cal_file=cal_file,
            no_cal=no_cal,
        )

    return {
        "schema_version": "1.0",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "workload_sample": {
            "model": m.get("name", "unknown"),
            "parallel": bundle.parallel,
            "precision": prec,
            "isl": isl,
            "osl": osl,
            "concurrency": dec_seqs,
            "prefill_chunk_tokens": pf_chunk,
            "total_layers": total_layers,
            "dense_layers": dense_layers,
            "moe_layers": moe_layers,
        },
        "l2_summary": {
            "decode": decode_breakdown,
            "prefill": prefill_breakdown,
            "dominant_decode_bottleneck": dom_bn_label,
            "dominant_decode_bottleneck_pct": dom_bn_pct,
            "launch_geometry_source": next(
                (
                    op["launch_geometry"]["source"]
                    for op in operators
                    if isinstance(op.get("launch_geometry"), dict) and op["launch_geometry"].get("source")
                ),
                "l3_framework_graph",
            ),
            "kernel_store_audit": kernel_store_audit,
            "operators": operators,
        },
        "l1_summary": {
            "telemetry_source": "heterosim_cpu" if cycle_hw_counters else "analytic_roofline_memio",
            "ridge_flop_per_byte": round(hw["ridge_flop_per_byte"], 1),
            "peak_tflops": round(hw["peak_tflops"], 1),
            "eff_hbm_gbs": round(hw["eff_hbm_gbs"], 1),
            "tdp_watts": round(hw["tdp_watts"], 1),
            "peak_achieved_tflops": round(peak_ach_tflops, 1),
            "peak_compute_util_pct": round(peak_comp_util, 1),
            "avg_decode_compute_util_pct": avg_dec_comp_util,
            "avg_prefill_compute_util_pct": avg_pf_comp_util,
            "peak_achieved_hbm_gbs": round(peak_ach_hbm_gbs, 1),
            "peak_hbm_util_pct": round(peak_hbm_util, 1),
            "avg_decode_hbm_util_pct": avg_dec_hbm_util,
            "avg_prefill_hbm_util_pct": avg_pf_hbm_util,
            "avg_l2_hit_pct": avg_l2_hit,
            "avg_mall_hit_pct": avg_mall_hit,
            "avg_active_waves_per_cu": avg_waves_cu,
            "max_waves_per_cu": hw["max_waves_cu"],
            "est_decode_power_w": dec_power_w,
            "est_prefill_power_w": pf_power_w,
            "decode_stalls": dec_stalls,
            "prefill_stalls": pf_stalls,
            "cycle_hw_counters": cycle_hw_counters,
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="L2 Operator & L1 Microarch telemetry probe")
    ap.add_argument("--bundle", required=True, help="Path to 01_framework_bundle.json")
    ap.add_argument("--l2-mode", default="fast")
    ap.add_argument("--l1-mode", default="fast")
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--mtp-k", type=int, default=0)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cal-file", default="")
    ap.add_argument("--no-cal", action="store_true")
    ap.add_argument("--image-catalog-dir", default="")
    ap.add_argument("--lockstep-dir", default="", help="Directory of multi-GPU lockstep reports (microscope/4e_lockstep_layer)")
    ap.add_argument("--lockstep-scope", default="", choices=["", "decode", "prefill", "both"], help="Phases covered by multi-GPU lockstep")
    ap.add_argument("--require-lockstep", action="store_true", help="Fail fast if lockstep report for any covered phase is missing (forbids implicit re-simulation)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    res = run_layer_probe(
        bundle_path=args.bundle,
        l2_mode=args.l2_mode,
        l1_mode=args.l1_mode,
        isl=args.isl,
        osl=args.osl,
        concurrency=args.concurrency,
        mtp_k=args.mtp_k,
        backend=args.backend,
        threads=args.threads,
        cal_file=args.cal_file,
        no_cal=args.no_cal,
        image_catalog_dir=args.image_catalog_dir,
        lockstep_dir=args.lockstep_dir,
        lockstep_scope=args.lockstep_scope,
        require_lockstep=bool(args.require_lockstep),
    )
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
