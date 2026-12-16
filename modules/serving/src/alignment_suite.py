#!/usr/bin/env python3
"""
alignment_benchmark_suite.py — 8-Axis Comprehensive Simulator Alignment & Regression Suite
for HeteroSim-GPU (v2.9).

Validates end-to-end serving simulation and zero-GPU framework parameter extraction against
published AMD MI300X / MI350X / MI355X ground-truth benchmarks for SGLang and vLLM:
  Axis 0: Launch-Command -> Profile Round-Trip Extraction Audit (all 7 profiles)
  Axis 1: InferenceX DeepSeek-R1-0528 (SGLang v0.5.19, 8x MI300X / MI355X, 8K/1K)
  Axis 2: Topology Crossover DP8+EP8 vs TP=8 (vLLM v0.28.0, 8x MI300X, GLM-5.3-FP8, 96K/32K vs 8K/1K)
  Axis 3: QuickReduce Comm Compression Ablation (vLLM v0.20.2rc1, 2x MI355X, NONE/INT4/INT3)
  Axis 4: Speculative Decoding NEXTN/MTP Ablation (SGLang v0.5.0rc0, 8x MI300X, DeepSeek-V3, 3200/800)
  Axis 5: Unfused MLA & Concurrency Scaling (SGLang v0.5.9, 4x MI350X, Kimi-K2.5, TP=4, C=1 vs C=16)
  Axis 6: Blind Validation — InferenceX Llama-3.3-70B (MI300X/MI355X, FP8/FP4, 8K/1K)
  Axis 7: Blind Validation — MI355X DeepSeek-R1 FP4/FP8, 72-GPU PD Disaggregation, FlyDSL W4A16

Gate semantics (v2.9 review H-05):
  - `accuracy_ok` now enforces worst-point error ceilings in addition to MAPE/trend gates.
  - Axis 2 runs the measured workload (C=128, ISL/OSL taken from `measured_reference`); the
    `--fast-axis2` truncation is labelled SMOKE and can never report accuracy PASS.
  - Unselected axes are reported as `SKIPPED`, never as PASS with 0.0% error.
  - Markdown/JSON report worst-point errors and `overall_accuracy_ok` (true only when all 8 axes
    are selected and every axis passes accuracy).

Usage:
  python3 tools/alignment_benchmark_suite.py --mode analytic --out-dir tools/alignment_out
  python3 tools/alignment_benchmark_suite.py --mode heterosim --bin ./heterosim_cpu --out-dir tools/alignment_out
"""
import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa import CalibratedAnalyticCache, GPU_REGISTRY, INFERENCEX_REF, KernelSimCache
from modules.kernel_isa.src.gpu_registry import default_manifest_path
from modules.framework_graph import (
    build_graph_from_model_spec,
    default_profiles_dir,
    load_framework_profile,
    load_model_spec,
    parse_launch_command,
)
from modules.framework_graph.src.adapter import BUILTIN_MODELS, resolve_parallel_topology
from modules.serving.src.des_engine import SingleNodeServingDES
from modules.serving.src.fast_engine import SteadyStateServingModel
from modules.serving.src.pd_disagg import DisaggregatedPDServingModel
from modules.serving.src.step_oracle import HeteroSimStepOracle

PROFILES_DIR = default_profiles_dir()
_ACTIVE_SERVING_MODE = "cycle"


def _gpu_cfg(name_key, eff_gpus=8):
    g = copy.deepcopy(GPU_REGISTRY[name_key])
    g["name_key"] = name_key
    if name_key == "mi350x":
        g["name"] = "AMD Instinct MI350X"
    g["num_gpus"] = eff_gpus
    return g


def _run_des(cache, model_key, gpu_key, profile, parallel, concurrency, isl, osl,
             num_reqs=None, mtp_k=0, mtp_alpha=0.80, precision=None, kv_dtype=None,
             exact_reqs=False):
    model = load_model_spec(model_key, precision=precision, kv_dtype=kv_dtype)
    eff_gpus = int(parallel[2:]) if (parallel.startswith("tp") and parallel[2:].isdigit()) else 8
    gpu = _gpu_cfg(gpu_key, eff_gpus=eff_gpus)
    topo = resolve_parallel_topology(parallel=parallel, num_gpus=eff_gpus, profile=profile, model=model)
    exec_graph = build_graph_from_model_spec(
        model,
        framework=profile.get("framework", "sglang"),
        parallel=parallel,
        tp_size=topo["attn_tp_size"],
        dp_size=topo["dp_size"],
        ep_size=topo["ep_size"],
        gfx_arch=gpu["gfx_arch"],
        manifest_path=default_manifest_path(),
        profile=profile,
        topology=topo,
    )
    oracle = HeteroSimStepOracle(
        cache, model, gpu, profile, parallel=parallel, mtp_k=mtp_k, mtp_alpha=mtp_alpha,
        exec_graph=exec_graph, topology=topo,
    )
    engine_cls = SingleNodeServingDES if _ACTIVE_SERVING_MODE == "cycle" else SteadyStateServingModel
    des = engine_cls(oracle, model, gpu, profile, parallel=parallel, seed=42, topology=topo)
    # Run enough requests (>= 4*concurrency, 5*concurrency for C<=48) so DES completes a full
    # 2*C warmup phase before opening the stationary steady-state measurement window.
    base_reqs = num_reqs if num_reqs is not None else max(concurrency * 4, 24)
    mult = 5 if concurrency <= 48 else 4
    n_req = base_reqs if (exact_reqs and num_reqs is not None) else max(base_reqs, concurrency * mult)
    res = des.run(mode="closed-loop", concurrency=concurrency, num_requests=n_req, isl=isl, osl=osl, warmup_reqs=None)
    res["output_tok_s"] = res["out_tok_s_gpu"] * eff_gpus
    res["interactivity_tok_s"] = res["interactivity"]
    res["total_tok_s_per_gpu"] = res["tot_tok_s_gpu"]
    return res, des.hbm_budget


def _pct_err(sim, ref):
    if ref == 0:
        return 0.0
    return round(((sim - ref) / abs(ref)) * 100.0, 2)


def _vals_match(extracted, profile_val):
    if isinstance(extracted, bool) or isinstance(profile_val, bool):
        return bool(extracted) is bool(profile_val)
    if isinstance(extracted, (int, float)) and isinstance(profile_val, (int, float)):
        return math.isclose(float(extracted), float(profile_val), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(extracted, list) and isinstance(profile_val, list):
        return [str(x).strip().lower() for x in extracted] == [str(x).strip().lower() for x in profile_val]
    return str(extracted).strip().lower() == str(profile_val).strip().lower()


def run_axis0_launch_audit():
    """Verify all profiles' provenance launch_command parse cleanly AND match profile fields."""
    rows = []
    for fname in sorted(os.listdir(PROFILES_DIR)):
        if not fname.endswith(".json"):
            continue
        p = os.path.join(PROFILES_DIR, fname)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        lcmd = data.get("provenance", {}).get("launch_command", "")
        overrides, prov, env_map = parse_launch_command(lcmd)
        mismatches = []
        matched_fields = 0
        for k, v in overrides.items():
            if k in data:
                if _vals_match(v, data[k]):
                    matched_fields += 1
                else:
                    mismatches.append({"field": k, "extracted": v, "profile": data[k]})
        rows.append({
            "profile_id": data.get("profile_id", fname),
            "framework": data.get("framework", ""),
            "parsed_env_count": len(env_map),
            "parsed_override_count": len(overrides),
            "matched_profile_fields": matched_fields,
            "mismatches": mismatches,
            "key_overrides": {k: overrides[k] for k in sorted(overrides.keys())[:8]},
            "passed": len(overrides) >= 3 and len(mismatches) == 0,
        })
    return {
        "axis": "Axis 0: Launch Command Extraction Audit",
        "all_passed": all(r["passed"] for r in rows),
        "accuracy_ok": all(r["passed"] for r in rows),
        "cases": rows,
    }


def run_axis1_inferencex(cache):
    """Axis 1: InferenceX DeepSeek-R1-0528 (MI300X & MI355X, SGLang v0.5.19, 8K/1K)."""
    prof = load_framework_profile(os.path.join(PROFILES_DIR, "inferencex_dsr1_mi300x_sglang_v0519.json"))
    cases = []
    for gpu_key, concs in [("mi300x", [9, 17, 28]), ("mi355x", [44])]:
        for c in concs:
            ref = next(x for x in INFERENCEX_REF[gpu_key] if x["concurrency"] == c)
            res, _ = _run_des(cache, "deepseek-r1-671b", gpu_key, prof, "ep8",
                              concurrency=c, isl=8192, osl=1024, num_reqs=max(c, 16), mtp_k=1, mtp_alpha=0.80)
            sim_inter = round(res["interactivity_tok_s"], 2)
            sim_tot_chip = round(res["total_tok_s_per_gpu"], 1)
            cases.append({
                "gpu": gpu_key, "concurrency": c,
                "ref_interactivity": ref["interactivity"], "sim_interactivity": sim_inter,
                "interactivity_err_pct": _pct_err(sim_inter, ref["interactivity"]),
                "ref_tot_per_chip": ref["tok_s_chip"], "sim_tot_per_chip": sim_tot_chip,
                "tot_per_chip_err_pct": _pct_err(sim_tot_chip, ref["tok_s_chip"]),
            })
    mi300 = [x for x in cases if x["gpu"] == "mi300x"]
    mi355 = [x for x in cases if x["gpu"] == "mi355x"]
    mono_ok = (
        mi300[0]["sim_interactivity"] > mi300[1]["sim_interactivity"] > mi300[2]["sim_interactivity"]
        and mi300[0]["sim_tot_per_chip"] < mi300[1]["sim_tot_per_chip"] < mi300[2]["sim_tot_per_chip"]
        and mi355[0]["sim_tot_per_chip"] > mi300[-1]["sim_tot_per_chip"]
    )
    inter_mape = round(sum(abs(x["interactivity_err_pct"]) for x in cases) / len(cases), 2)
    tot_mape = round(sum(abs(x["tot_per_chip_err_pct"]) for x in cases) / len(cases), 2)
    worst_inter = round(max(abs(x["interactivity_err_pct"]) for x in cases), 2)
    worst_tot = round(max(abs(x["tot_per_chip_err_pct"]) for x in cases), 2)
    worst_point = max(worst_inter, worst_tot)
    point_limit = 25.0
    point_errors_ok = worst_point <= point_limit
    for x in cases:
        x["worst_point_err_pct"] = round(max(abs(x["interactivity_err_pct"]), abs(x["tot_per_chip_err_pct"])), 2)
        x["point_ok"] = x["worst_point_err_pct"] <= point_limit
    accuracy_ok = mono_ok and inter_mape <= 25.0 and tot_mape <= 25.0 and point_errors_ok
    return {
        "axis": "Axis 1: InferenceX DeepSeek-R1 (MI300X/MI355X)",
        "monotonic_scaling_ok": mono_ok,
        "interactivity_mape_pct": inter_mape,
        "tot_per_chip_mape_pct": tot_mape,
        "worst_interactivity_err_pct": worst_inter,
        "worst_tot_err_pct": worst_tot,
        "worst_point_err_pct": worst_point,
        "point_error_limit_pct": point_limit,
        "point_errors_ok": point_errors_ok,
        "accuracy_ok": accuracy_ok,
        "cases": cases,
    }


def run_axis2_glm53_topology(cache, fast_smoke=False):
    """Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 Crossover on 8x MI300X (vLLM v0.28.0).

    Runs the measured workload from `measured_reference` (C=128, ISL=98304/8192,
    OSL=32768/1024). `fast_smoke=True` truncates C/OSL for quick smoke checks only and is
    explicitly labelled SMOKE; it never claims accuracy alignment.
    """
    prof = load_framework_profile(os.path.join(PROFILES_DIR, "vllm_mi300x_glm53_dp8ep8_v028.json"))
    ref_map = prof["measured_reference"]
    cases = []
    for label, ref_key in [
        ("96K/32K (Long Context)", "96k_32k_c128"),
        ("8K/1K (Short Context)", "8k_1k_c128"),
    ]:
        ref = ref_map[ref_key]
        if fast_smoke:
            c, isl, osl = 64, int(ref["isl"]), 4096
            workload_matches_reference = False
            run_label = f"SMOKE (truncated OSL=4096, C=64) {label}"
        else:
            c, isl, osl = int(ref["concurrency"]), int(ref["isl"]), int(ref["osl"])
            workload_matches_reference = True
            run_label = label
        res_tp8, hbm_tp8 = _run_des(
            cache, "glm-5.3-fp8", "mi300x", prof, "tp8", concurrency=c, isl=isl, osl=osl,
            num_reqs=c, kv_dtype="fp8", exact_reqs=True,
        )
        res_dep, hbm_dep = _run_des(
            cache, "glm-5.3-fp8", "mi300x", prof, "ep8", concurrency=c, isl=isl, osl=osl,
            num_reqs=c, kv_dtype="fp8", exact_reqs=True,
        )
        tp8_out = round(res_tp8["output_tok_s"], 1)
        dep_out = round(res_dep["output_tok_s"], 1)
        sim_delta_pct = round(((dep_out - tp8_out) / max(1e-6, tp8_out)) * 100.0, 1)
        ref_pct = float(ref["dp8ep8_vs_tp8_pct"])
        abs_err_pp = round(abs(sim_delta_pct - ref_pct), 1) if workload_matches_reference else None
        cases.append({
            "workload": run_label,
            "run_concurrency": c,
            "run_isl": isl,
            "run_osl": osl,
            "ref_concurrency": int(ref["concurrency"]),
            "ref_isl": int(ref["isl"]),
            "ref_osl": int(ref["osl"]),
            "workload_matches_reference": workload_matches_reference,
            "ref_dp8ep8_vs_tp8_pct": ref_pct,
            "sim_dp8ep8_vs_tp8_pct": sim_delta_pct,
            "abs_err_pp": abs_err_pp,
            "sign_match": (sim_delta_pct > 0.0) == (ref_pct > 0.0),
            "sim_tp8_output_tok_s": tp8_out,
            "sim_dp8ep8_output_tok_s": dep_out,
            "hbm_tp8_cluster_kv_toks": hbm_tp8["total_cluster_kv_tokens"],
            "hbm_dep_cluster_kv_toks": hbm_dep["total_cluster_kv_tokens"],
            "tp8_preemptions": res_tp8["preemptions"],
            "dep_preemptions": res_dep["preemptions"],
        })
    long_better = cases[0]["sim_dp8ep8_vs_tp8_pct"] > cases[1]["sim_dp8ep8_vs_tp8_pct"]
    sign_ok = all(x["sign_match"] for x in cases)
    if fast_smoke:
        return {
            "axis": "Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 Crossover (MI300X)",
            "status": "SMOKE",
            "smoke_only": True,
            "crossover_trend_ok": long_better,
            "sign_match_ok": sign_ok,
            "worst_abs_err_pp": None,
            "abs_err_limit_pp": 50.0,
            "point_errors_ok": None,
            "accuracy_ok": False,
            "accuracy_note": "SMOKE run truncated OSL/C; not comparable to measured_reference",
            "cases": cases,
        }
    worst_abs_err_pp = round(max(x["abs_err_pp"] for x in cases), 1)
    abs_limit_pp = 50.0
    point_errors_ok = worst_abs_err_pp <= abs_limit_pp
    for x in cases:
        x["point_ok"] = bool(x["sign_match"] and x["abs_err_pp"] <= abs_limit_pp)
    return {
        "axis": "Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 Crossover (MI300X)",
        "status": "PASS" if (long_better and sign_ok and point_errors_ok) else "FAIL",
        "smoke_only": False,
        "crossover_trend_ok": long_better,
        "sign_match_ok": sign_ok,
        "worst_abs_err_pp": worst_abs_err_pp,
        "abs_err_limit_pp": abs_limit_pp,
        "point_errors_ok": point_errors_ok,
        "accuracy_ok": long_better and sign_ok and point_errors_ok,
        "cases": cases,
    }


def run_axis3_quickreduce(cache):
    """Axis 3: QuickReduce NONE vs INT4 vs INT3 Comm Compression on 2x MI355X (vLLM 0.20.2rc1)."""
    base_prof = load_framework_profile(os.path.join(PROFILES_DIR, "vllm_mi355x_quickreduce_v0202.json"))
    ref_map = base_prof["measured_reference"]
    cases = []
    tested_models = []
    skipped_models = []
    # Measured workload: vllm bench serve, random 4096-in / 10-out, num-prompts=500,
    # max-concurrency=128 (from profile provenance.workload).
    run_c, run_isl, run_osl, run_prompts = 128, 4096, 10, 500
    for model_key in ref_map:
        if model_key not in BUILTIN_MODELS:
            skipped_models.append(model_key)
            continue
        tested_models.append(model_key)
        prec = "bf16"
        out_by_mode = {}
        for mode in ["NONE", "INT4", "INT3"]:
            p = copy.deepcopy(base_prof)
            p["quick_reduce_quant"] = mode.lower()
            res, _ = _run_des(cache, model_key, "mi355x", p, "tp2",
                              concurrency=run_c, isl=run_isl, osl=run_osl,
                              num_reqs=run_prompts, precision=prec, kv_dtype="bf16", exact_reqs=True)
            out_by_mode[mode] = res["output_tok_s"]
        sim_int4_sp = round(out_by_mode["INT4"] / max(1e-6, out_by_mode["NONE"]), 3)
        sim_int3_sp = round(out_by_mode["INT3"] / max(1e-6, out_by_mode["NONE"]), 3)
        ref_int4_sp = ref_map[model_key]["INT4"]["speedup"]
        ref_int3_sp = ref_map[model_key]["INT3"]["speedup"]
        cases.append({
            "model": model_key,
            "ref_int4_speedup": ref_int4_sp, "sim_int4_speedup": sim_int4_sp,
            "int4_err_pct": _pct_err(sim_int4_sp, ref_int4_sp),
            "ref_int3_speedup": ref_int3_sp, "sim_int3_speedup": sim_int3_sp,
            "int3_err_pct": _pct_err(sim_int3_sp, ref_int3_sp),
            "monotonic_ok": sim_int3_sp > sim_int4_sp > 1.0,
        })
    mono_ok = all(c["monotonic_ok"] for c in cases)
    int4_mape = round(sum(abs(c["int4_err_pct"]) for c in cases) / len(cases), 2)
    int3_mape = round(sum(abs(c["int3_err_pct"]) for c in cases) / len(cases), 2)
    max_err = max((max(abs(c["int4_err_pct"]), abs(c["int3_err_pct"])) for c in cases), default=0.0)
    total_ref_models = len(ref_map)
    coverage_pct = round(100.0 * len(tested_models) / max(1, total_ref_models), 1)
    return {
        "axis": "Axis 3: QuickReduce Comm Compression (2x MI355X, TP=2)",
        "all_monotonic_ok": mono_ok,
        "int4_mape_pct": int4_mape,
        "int3_mape_pct": int3_mape,
        "worst_point_err_pct": round(max_err, 2),
        "tested_models": tested_models,
        "skipped_models": skipped_models,
        "total_reference_models": total_ref_models,
        "coverage_pct": coverage_pct,
        "workload": {"concurrency": run_c, "isl": run_isl, "osl": run_osl, "num_requests": run_prompts},
        "accuracy_ok": bool(cases) and mono_ok and max_err <= 20.0,
        "full_coverage": len(skipped_models) == 0,
        "cases": cases,
    }


def run_axis4_mtp_speculative(cache):
    """Axis 4: DeepSeek-V3 NEXTN MTP (steps=2, draft=3) vs Baseline on 8x MI300X (SGLang v0.5.0rc0)."""
    prof_mtp = load_framework_profile(os.path.join(PROFILES_DIR, "sglang_mi300x_dsv3_mtp_v050.json"))
    prof_base = copy.deepcopy(prof_mtp)
    prof_base["spec_algorithm"] = "none"
    ref_band = list(prof_mtp.get("measured_reference", {}).get("3200_800_mtp_speedup_range", [1.2, 2.1]))
    band_lo, band_hi = float(ref_band[0]), float(ref_band[1])
    cases = []
    for c in [1, 8, 32]:
        r_base, _ = _run_des(cache, "deepseek-r1-671b", "mi300x", prof_base, "tp8", concurrency=c, isl=3200, osl=256, num_reqs=max(c, 8), mtp_k=0)
        r_mtp, _ = _run_des(cache, "deepseek-r1-671b", "mi300x", prof_mtp, "tp8", concurrency=c, isl=3200, osl=256, num_reqs=max(c, 8), mtp_k=2, mtp_alpha=0.80)
        sp = round(r_mtp["output_tok_s"] / max(1e-6, r_base["output_tok_s"]), 2)
        cases.append({
            "concurrency": c,
            "base_output_tok_s": round(r_base["output_tok_s"], 1),
            "mtp_output_tok_s": round(r_mtp["output_tok_s"], 1),
            "sim_speedup": sp,
            "ref_speedup_band": [band_lo, band_hi],
            "in_band": band_lo <= sp <= band_hi,
        })
    in_band = all(c["in_band"] for c in cases)
    return {
        "axis": "Axis 4: DeepSeek-V3 NEXTN MTP Speculative Ablation (8x MI300X)",
        "all_in_band": in_band,
        "ref_speedup_band": [band_lo, band_hi],
        "workload": {"isl": 3200, "osl": 256, "ref_isl": 3200, "ref_osl": 800, "concurrencies": [1, 8, 32]},
        "accuracy_ok": in_band,
        "cases": cases,
    }


def run_axis5_kimi_mi350x(cache):
    """Axis 5: Kimi-K2.5 TP=4 on 4x MI350X (SGLang v0.5.9, SGLANG_ROCM_FUSED_DECODE_MLA=0)."""
    prof_unfused = load_framework_profile(os.path.join(PROFILES_DIR, "sglang_mi350x_kimi_k25_v059.json"))
    prof_fused = copy.deepcopy(prof_unfused)
    prof_fused["fused_decode_mla"] = True
    ref = prof_unfused["measured_reference"]

    c1_ref, c16_ref = ref["1k_1k_c1"], ref["1k_1k_c16"]
    c1_prompts = int(c1_ref.get("num_prompts", 10))
    c16_prompts = int(c16_ref.get("num_prompts", 80))
    r_c1, _ = _run_des(cache, "kimi-k2.5", "mi350x", prof_unfused, "tp4", concurrency=int(c1_ref["concurrency"]),
                       isl=int(c1_ref["isl"]), osl=int(c1_ref["osl"]), num_reqs=c1_prompts, exact_reqs=True)
    r_c16, _ = _run_des(cache, "kimi-k2.5", "mi350x", prof_unfused, "tp4", concurrency=int(c16_ref["concurrency"]),
                        isl=int(c16_ref["isl"]), osl=int(c16_ref["osl"]), num_reqs=c16_prompts, exact_reqs=True)
    r_c1_fused, _ = _run_des(cache, "kimi-k2.5", "mi350x", prof_fused, "tp4", concurrency=int(c1_ref["concurrency"]),
                             isl=int(c1_ref["isl"]), osl=int(c1_ref["osl"]), num_reqs=c1_prompts, exact_reqs=True)

    ref_scale = round(c16_ref["output_tok_s"] / c1_ref["output_tok_s"], 2)
    sim_scale = round(r_c16["output_tok_s"] / max(1e-6, r_c1["output_tok_s"]), 2)
    unfused_penalty_pct = round(((r_c1_fused["output_tok_s"] - r_c1["output_tok_s"]) / max(1e-6, r_c1["output_tok_s"])) * 100.0, 1)
    c1_err = _pct_err(r_c1["output_tok_s"], ref["1k_1k_c1"]["output_tok_s"])
    c16_err = _pct_err(r_c16["output_tok_s"], ref["1k_1k_c16"]["output_tok_s"])
    scale_err = _pct_err(sim_scale, ref_scale)

    smoke_ok = sim_scale > 1.5 and unfused_penalty_pct > 0.0
    accuracy_ok = smoke_ok and abs(c1_err) <= 35.0 and abs(scale_err) <= 35.0
    return {
        "axis": "Axis 5: Kimi-K2.5 Unfused Decode MLA & Scaling (4x MI350X, TP=4)",
        "scaling_ok": smoke_ok,
        "c1_err_pct": c1_err,
        "c16_err_pct": c16_err,
        "scale_err_pct": scale_err,
        "accuracy_ok": accuracy_ok,
        "cases": [
            {
                "metric": "C=1 -> C=16 Output Throughput Scaling",
                "ref_ratio": ref_scale,
                "sim_ratio": sim_scale,
                "scale_err_pct": scale_err,
                "sim_c1_out": round(r_c1["output_tok_s"], 2),
                "sim_c16_out": round(r_c16["output_tok_s"], 2),
                "ref_c1_out": ref["1k_1k_c1"]["output_tok_s"],
                "ref_c16_out": ref["1k_1k_c16"]["output_tok_s"],
                "c1_err_pct": c1_err,
                "c16_err_pct": c16_err,
            },
            {
                "metric": "SGLANG_ROCM_FUSED_DECODE_MLA=0 vs 1 Sensitivity (C=1)",
                "sim_unfused_out": round(r_c1["output_tok_s"], 2),
                "sim_fused_out": round(r_c1_fused["output_tok_s"], 2),
                "fused_gain_pct": unfused_penalty_pct,
            },
        ],
    }


def _interp_pareto_at_interactivity(points, target_inter):
    """
    Linearly interpolate (interactivity -> tot_tok_s_gpu) along a monotonically decreasing
    (interactivity, throughput) Pareto sweep without any fitting parameters.
    """
    pts = sorted(points, key=lambda x: x[0], reverse=True)  # high interactivity -> low
    if target_inter >= pts[0][0]:
        return pts[0][1]
    if target_inter <= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        i_hi, t_hi = pts[i]
        i_lo, t_lo = pts[i + 1]
        if i_hi >= target_inter >= i_lo:
            frac = (i_hi - target_inter) / max(1e-6, i_hi - i_lo)
            return t_hi + frac * (t_lo - t_hi)
    return pts[-1][1]


def _sweep_fast_pareto(cache, model_key, gpu_key, profile, parallel, concs, isl=8192, osl=1024,
                       mtp_k=0, precision=None, kv_dtype="fp8"):
    model = load_model_spec(model_key, precision=precision, kv_dtype=kv_dtype)
    eff_gpus = int(parallel[2:]) if (parallel.startswith("tp") and parallel[2:].isdigit()) else 8
    gpu = _gpu_cfg(gpu_key, eff_gpus=eff_gpus)
    topo = resolve_parallel_topology(parallel=parallel, num_gpus=eff_gpus, profile=profile, model=model)
    exec_graph = build_graph_from_model_spec(
        model,
        framework=profile.get("framework", "vllm"),
        parallel=parallel,
        tp_size=topo["attn_tp_size"],
        dp_size=topo["dp_size"],
        ep_size=topo["ep_size"],
        gfx_arch=gpu["gfx_arch"],
        manifest_path=default_manifest_path(),
        profile=profile,
        topology=topo,
    )
    oracle = HeteroSimStepOracle(
        cache, model, gpu, profile, parallel=parallel, mtp_k=mtp_k, mtp_alpha=0.80,
        exec_graph=exec_graph, topology=topo,
    )
    eng = SteadyStateServingModel(oracle, model, gpu, profile, parallel=parallel, topology=topo)
    pts = []
    for c in concs:
        r = eng.run(concurrency=c, isl=isl, osl=osl)
        pts.append((float(r["interactivity"]), float(r["tot_tok_s_gpu"])))
    return pts


def run_axis6_llama33_blind(cache):
    """
    Axis 6 (Blind Validation): SemiAnalysis InferenceX Llama-3.3-70B on MI300X & MI355X
    (vLLM, 8K/1K, FP8 & FP4) — unseen dense model with zero calibration fitting.
    Published Ground Truth (SemiAnalysis InferenceX):
      - MI300X FP8 @ ~50 tok/s/user: 1,482 tok/s/chip
      - MI355X FP8 @ ~50 tok/s/user: 2,613 tok/s/chip
      - MI355X FP4 @ ~50 tok/s/user: 2,878 tok/s/chip
      - MI355X FP4 @ ~30 tok/s/user: 5,337 tok/s/chip
    """
    prof = load_framework_profile("vllm")
    prof["kv_cache_dtype"] = "fp8"
    prof["hip_graph_mode"] = "full_and_piecewise"
    prof["chunked_prefill_size"] = 16384
    prof["max_prefill_tokens"] = 16384

    pts_300_fp8 = _sweep_fast_pareto(cache, "llama-3.3-70b", "mi300x", prof, "tp4", [8, 16, 24, 32, 48, 64], precision="fp8")
    pts_355_fp8 = _sweep_fast_pareto(cache, "llama-3.3-70b", "mi355x", prof, "tp4", [8, 16, 24, 32, 48, 64], precision="fp8")
    pts_355_fp4 = _sweep_fast_pareto(cache, "llama-3.3-70b", "mi355x", prof, "tp4", [8, 16, 32, 48, 64, 96], precision="fp4")

    specs = [
        ("MI300X FP8 (TP=4) @ 50u", pts_300_fp8, 50.0, 1482.0),
        ("MI355X FP8 (TP=4) @ 50u", pts_355_fp8, 50.0, 2613.0),
        ("MI355X FP4 (TP=4) @ 50u", pts_355_fp4, 50.0, 2878.0),
        ("MI355X FP4 (TP=4) @ 30u", pts_355_fp4, 30.0, 5337.0),
    ]
    cases = []
    for label, pts, tgt_u, ref_tok in specs:
        sim_tok = round(_interp_pareto_at_interactivity(pts, tgt_u), 1)
        cases.append({
            "case": label,
            "target_interactivity": tgt_u,
            "ref_tot_per_chip": ref_tok,
            "sim_tot_per_chip": sim_tok,
            "err_pct": _pct_err(sim_tok, ref_tok),
        })
    mape = round(sum(abs(c["err_pct"]) for c in cases) / len(cases), 2)
    trend_ok = (
        cases[1]["sim_tot_per_chip"] > cases[0]["sim_tot_per_chip"]  # MI355X FP8 > MI300X FP8
        and cases[2]["sim_tot_per_chip"] > cases[1]["sim_tot_per_chip"]  # MI355X FP4 > MI355X FP8
        and cases[3]["sim_tot_per_chip"] > cases[2]["sim_tot_per_chip"]  # 30u > 50u throughput
    )
    return {
        "axis": "Axis 6: Blind Validation — InferenceX Llama-3.3-70B (MI300X/MI355X FP8/FP4)",
        "trend_ok": trend_ok,
        "mape_pct": mape,
        "accuracy_ok": trend_ok and mape <= 20.0,
        "cases": cases,
    }


def run_axis7_mi355x_fp4_pd_flydsl(cache):
    """
    Axis 7 (Blind Validation): SemiAnalysis InferenceX MI355X DeepSeek-R1 FP4 vs FP8,
    Multi-Node PD Disaggregation (4P+5D, 72 GPUs), & AMD ROCm FlyDSL W4A16 on Kimi-K2.5.
    Published Ground Truth:
      - InferenceX MI355X DeepSeek-R1 @ 66 tok/s/user: FP8=807 vs FP4=1,848 tok/s/chip (+129%)
      - InferenceX MI355X DeepSeek-R1 Disaggregated FP8 @ 44-50 tok/s/user: ~2,306-2,873 tok/s/chip
      - AMD ROCm Blog Kimi-K2.5 FlyDSL vs Triton W4A16: -69% TPOT, -65% TTFT
    """
    sg_prof = load_framework_profile(os.path.join(PROFILES_DIR, "inferencex_dsr1_mi300x_sglang_v0519.json"))
    pts_fp8 = _sweep_fast_pareto(cache, "deepseek-r1-671b", "mi355x", sg_prof, "ep8", [4, 8, 16, 32, 64], mtp_k=1, precision="fp8")
    pts_fp4 = _sweep_fast_pareto(cache, "deepseek-r1-671b", "mi355x", sg_prof, "ep8", [4, 8, 16, 32, 64], mtp_k=1, precision="fp4")
    sim_fp8_66 = round(_interp_pareto_at_interactivity(pts_fp8, 66.0), 1)
    sim_fp4_66 = round(_interp_pareto_at_interactivity(pts_fp4, 66.0), 1)
    fp4_gain_pct = round(((sim_fp4_66 - sim_fp8_66) / max(1e-6, sim_fp8_66)) * 100.0, 1)

    # Multi-Node Disaggregated PD (4P+5D = 72x MI355X) at ~50 tok/s/user vs Colocated 8x MI355X
    m_dsr1 = load_model_spec("deepseek-r1-671b", precision="fp8", kv_dtype="fp8")
    g355 = _gpu_cfg("mi355x", eff_gpus=8)
    pd_sim = DisaggregatedPDServingModel(
        cache, m_dsr1, g355, sg_prof,
        num_prefill_instances=4, num_decode_instances=5,
        prefill_parallel="ep8", decode_parallel="ep8", mtp_k=1, mtp_alpha=0.80,
    )
    pd_res = pd_sim.run(decode_concurrency_per_inst=96, isl=8192, osl=1024)
    coloc_at_50 = round(_interp_pareto_at_interactivity(pts_fp8, 50.0), 1)

    # AMD ROCm Blog Kimi-K2.5 FlyDSL vs Triton W4A16 ablation (4x MI350X TP=4, C=1)
    kimi_triton = load_framework_profile(os.path.join(PROFILES_DIR, "sglang_mi350x_kimi_k25_v059.json"))
    kimi_flydsl = copy.deepcopy(kimi_triton)
    kimi_flydsl["moe_kernel_backend"] = "flydsl"
    m_kimi = load_model_spec("kimi-k2.5")
    g350 = _gpu_cfg("mi350x", eff_gpus=4)
    t_k = resolve_parallel_topology("tp4", 4, kimi_triton, m_kimi)
    o_trit = HeteroSimStepOracle(cache, m_kimi, g350, kimi_triton, parallel="tp4", mtp_k=0, topology=t_k)
    o_fly = HeteroSimStepOracle(cache, m_kimi, g350, kimi_flydsl, parallel="tp4", mtp_k=0, topology=t_k)
    tpot_trit = o_trit.eval_step(1, 1, 0, 0, 1500, 0)["step_ms"]
    tpot_fly = o_fly.eval_step(1, 1, 0, 0, 1500, 0)["step_ms"]
    ttft_trit = o_trit.eval_step(0, 0, 1000, 1000, 0, 500)["step_ms"]
    ttft_fly = o_fly.eval_step(0, 0, 1000, 1000, 0, 500)["step_ms"]
    tpot_red_pct = round((1.0 - tpot_fly / max(1e-6, tpot_trit)) * 100.0, 1)
    ttft_red_pct = round((1.0 - ttft_fly / max(1e-6, ttft_trit)) * 100.0, 1)

    fp8_err = _pct_err(sim_fp8_66, 807.0)
    fp4_err = _pct_err(sim_fp4_66, 1848.0)
    pd_err = _pct_err(pd_res["tot_tok_s_gpu"], 2306.0)
    fp_mape = round((abs(fp8_err) + abs(fp4_err)) / 2.0, 2)
    trend_ok = (
        sim_fp4_66 > sim_fp8_66 * 1.5
        and pd_res["tot_tok_s_gpu"] > coloc_at_50 * 1.5
        and tpot_red_pct >= 45.0
        and ttft_red_pct >= 45.0
    )
    return {
        "axis": "Axis 7: Blind Validation — MI355X FP4/FP8, PD Disagg (72g) & FlyDSL W4A16",
        "trend_ok": trend_ok,
        "fp4_fp8_mape_pct": fp_mape,
        "accuracy_ok": trend_ok and fp_mape <= 20.0 and abs(pd_err) <= 35.0,
        "cases": [
            {
                "metric": "MI355X DeepSeek-R1 FP8 @ 66u (tok/s/chip)",
                "ref": 807.0, "sim": sim_fp8_66, "err_pct": fp8_err,
            },
            {
                "metric": "MI355X DeepSeek-R1 FP4 @ 66u (tok/s/chip)",
                "ref": 1848.0, "sim": sim_fp4_66, "err_pct": fp4_err,
                "fp4_vs_fp8_gain_pct": fp4_gain_pct, "ref_gain_pct": 129.0,
            },
            {
                "metric": "MI355X DeepSeek-R1 4P+5D Disagg (72g) vs Coloc @ ~50u",
                "ref": 2306.0, "sim": pd_res["tot_tok_s_gpu"], "err_pct": pd_err,
                "pd_interactivity": pd_res["interactivity"], "coloc_at_50u": coloc_at_50,
            },
            {
                "metric": "Kimi-K2.5 FlyDSL vs Triton W4A16 Latency Reduction (4x MI350X)",
                "sim_tpot_reduction_pct": tpot_red_pct, "ref_tpot_reduction_pct": 69.0,
                "sim_ttft_reduction_pct": ttft_red_pct, "ref_ttft_reduction_pct": 65.0,
            },
        ],
    }


def write_markdown_report(report, out_md):
    def _skipped(rep):
        return (not rep) or rep.get("status") == "SKIPPED"

    def _status(rep):
        if _skipped(rep):
            return "SKIPPED"
        if rep.get("status") == "SMOKE":
            return "SMOKE"
        return "PASS" if rep.get("accuracy_ok") else "FAIL"

    def _trend(rep, key):
        if _skipped(rep):
            return "SKIPPED"
        if rep.get("status") == "SMOKE":
            return "SMOKE"
        v = rep.get(key)
        return "PASS" if v else ("FAIL" if v is False else "WARN")

    a0 = report.get("axis0")
    a1 = report.get("axis1")
    a2 = report.get("axis2")
    a3 = report.get("axis3")
    a4 = report.get("axis4")
    a5 = report.get("axis5")
    a6 = report.get("axis6")
    a7 = report.get("axis7")

    selected = report.get("selected_axes")
    all_selected = bool(selected is not None and sorted(selected) == list(range(8)))
    overall = "ALL PASS" if (all_selected and report.get("overall_accuracy_ok")) else (
        "FAIL" if any(_status(x) == "FAIL" for x in (a0, a1, a2, a3, a4, a5, a6, a7)) else
        ("SKIPPED AXES" if not all_selected else "INCOMPLETE")
    )

    def d0(x):
        if _skipped(x): return "—"
        return f"{len(x.get('cases', []))} 份实测 Profile CLI/Env 提取与字段一致"

    def d1(x):
        if _skipped(x): return "—"
        return (f"MI300X/MI355X 单调性 & MAPE<=25% (Inter={x['interactivity_mape_pct']}%, Tot={x['tot_per_chip_mape_pct']}%), "
                f"单点上限±{x.get('point_error_limit_pct', 25)}% (worst={x.get('worst_point_err_pct')}%)")

    def d2(x):
        if _skipped(x): return "—"
        w = x.get("worst_abs_err_pp")
        note = f"最差绝对偏差={w}pp (上限 {x.get('abs_err_limit_pp', 50)}pp)" if w is not None else "SMOKE 截断负载，不做精度结论"
        if x.get("smoke_only"):
            c = x["cases"][0]
            note += f" (run C={c['run_concurrency']}, OSL={c['run_osl']})"
        return f"按实测口径 C=128/96K-32K vs 8K-1K 反转与符号一致; {note}"

    def d3(x):
        if _skipped(x): return "—"
        tested = len(x.get("tested_models", []))
        total = x.get("total_reference_models", tested)
        skipped = x.get("skipped_models", [])
        extra = f", skipped={skipped}" if skipped else ""
        return (f"INT3 > INT4 > NONE & 每点误差<=20% (coverage {tested}/{total} models{extra}; "
                f"INT4 MAPE={x['int4_mape_pct']}%, INT3 MAPE={x['int3_mape_pct']}%)")

    def d4(x):
        if _skipped(x): return "—"
        band = x.get("ref_speedup_band", [1.2, 2.1])
        wl = x.get("workload") or {}
        run_isl, run_osl = wl.get("isl", 3200), wl.get("osl", 256)
        return f"{run_isl}/{run_osl} 加速比落入实测 3200/800 {band[0]}x-{band[1]}x 区间"

    def d5(x):
        if _skipped(x): return "—"
        return f"C=1->C=16 扩展性 & 精度门控 (C1 err={x['c1_err_pct']:+.1f}%, scale err={x['scale_err_pct']:+.1f}%)"

    def d6(x):
        if _skipped(x): return "—"
        return f"MI300X/MI355X FP8/FP4 8K/1K 帕累托盲测 (MAPE={x.get('mape_pct', 0.0)}%)"

    def d7(x):
        if _skipped(x): return "—"
        return f"DeepSeek-R1 FP4/FP8 (MAPE={x.get('fp4_fp8_mape_pct', 0.0)}%), 72卡 PD分离 & FlyDSL 加速"

    lines = [
        "# HeteroSim-GPU v2.9 全维度对齐回归报告",
        "",
        f"- 运行模式: `{report['mode']}`",
        f"- 总耗时: `{report['elapsed_s']:.2f} s`",
        f"- 物理 Oracle 调用: `{report['oracle_sim_calls']}` 次",
        f"- 已选轴: `{selected if selected is not None else '0..7'}` | **总体精度结论: `{overall}`**",
        "",
        "## 汇总状态",
        "",
        "| 对齐维度 | 校验指标 | 趋势/烟雾测试 | 精度对齐门控 |",
        "| :--- | :--- | :--- | :--- |",
        f"| Axis 0: 启动命令解析审计 | {d0(a0)} | {_trend(a0, 'all_passed') if not _skipped(a0) else 'SKIPPED'} | {_status(a0)} |",
        f"| Axis 1: InferenceX DeepSeek-R1 | {d1(a1)} | {_trend(a1, 'monotonic_scaling_ok')} | {_status(a1)} |",
        f"| Axis 2: GLM-5.3 拓扑拐点 | {d2(a2)} | {_trend(a2, 'crossover_trend_ok')} | {_status(a2)} |",
        f"| Axis 3: QuickReduce 通信压缩 | {d3(a3)} | {_trend(a3, 'all_monotonic_ok')} | {_status(a3)} |",
        f"| Axis 4: NEXTN MTP 投机解码 | {d4(a4)} | {_trend(a4, 'all_in_band')} | {_status(a4)} |",
        f"| Axis 5: Kimi-K2.5 MI350X TP=4 | {d5(a5)} | {_trend(a5, 'scaling_ok')} | {_status(a5)} |",
        f"| Axis 6: 盲测 Llama-3.3-70B (InferenceX) | {d6(a6)} | {_trend(a6, 'trend_ok')} | {_status(a6)} |",
        f"| Axis 7: 盲测 MI355X FP4/PD分离/FlyDSL | {d7(a7)} | {_trend(a7, 'trend_ok')} | {_status(a7)} |",
        "",
        "> 说明：`精度对齐门控` 同时检查逐点误差上限与 MAPE/趋势；`SKIPPED` 表示该轴未选中运行，不代表通过。"
        "仅当 8 轴全部选中且全部 PASS 时，总体结论才可能为 `ALL PASS`。",
    ]

    if a1 and a1.get("cases"):
        lines += [
            "",
            "### Axis 1: InferenceX DeepSeek-R1 (SGLang v0.5.19, 8K/1K)",
            "| GPU | 并发 | 实测 Interactivity | 仿真 Interactivity | 误差% | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% | 单点最差误差% |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in a1["cases"]:
            lines.append(
                f"| {c['gpu'].upper()} | {c['concurrency']} | {c['ref_interactivity']} | {c['sim_interactivity']} | {c['interactivity_err_pct']:+.1f}% | {c['ref_tot_per_chip']} | {c['sim_tot_per_chip']} | {c['tot_per_chip_err_pct']:+.1f}% | {c.get('worst_point_err_pct', 0.0):.1f}% |"
            )
    if a2 and a2.get("cases"):
        lines += [
            "",
            "### Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 (vLLM v0.28.0, 8x MI300X)",
            "| 负载 | 运行口径 (C/ISL/OSL) | 参考口径 (C/ISL/OSL) | 实测 DP8+EP8 vs TP=8 | 仿真 DP8+EP8 vs TP=8 | 绝对偏差pp | 符号一致 | TP=8 KV容量(tok) | DP8+EP8 KV容量(tok) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
        for c in a2["cases"]:
            err = f"{c['abs_err_pp']:.1f}" if c.get("abs_err_pp") is not None else "N/A"
            lines.append(
                f"| {c['workload']} | C={c['run_concurrency']}/{c['run_isl']}/{c['run_osl']} | C={c['ref_concurrency']}/{c['ref_isl']}/{c['ref_osl']} | {c['ref_dp8ep8_vs_tp8_pct']:+.1f}% | {c['sim_dp8ep8_vs_tp8_pct']:+.1f}% | {err} | {'YES' if c['sign_match'] else 'NO'} | {c['hbm_tp8_cluster_kv_toks']:,} | {c['hbm_dep_cluster_kv_toks']:,} |"
            )
        if a2.get("smoke_only"):
            lines.append("")
            lines.append(f"> `SMOKE`：{a2.get('accuracy_note', '')}")
    if a3 and a3.get("cases"):
        lines += [
            "",
            "### Axis 3: QuickReduce NONE / INT4 / INT3 (vLLM 0.20.2rc1, 2x MI355X, TP=2)",
            f"运行口径: concurrency={a3.get('workload', {}).get('concurrency', 128)}, isl={a3.get('workload', {}).get('isl', 4096)}, osl={a3.get('workload', {}).get('osl', 10)}, prompts={a3.get('workload', {}).get('num_requests', 500)}; "
            f"覆盖模型 {len(a3.get('tested_models', []))}/{a3.get('total_reference_models', len(a3.get('tested_models', [])))}"
            + (f"，未覆盖（无内置模型规格）: {a3.get('skipped_models')}" if a3.get("skipped_models") else ""),
            "| 模型 | 实测 INT4 加速 | 仿真 INT4 加速 | 误差% | 实测 INT3 加速 | 仿真 INT3 加速 | 误差% |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in a3["cases"]:
            lines.append(
                f"| {c['model']} | {c['ref_int4_speedup']:.3f}x | {c['sim_int4_speedup']:.3f}x | {c['int4_err_pct']:+.1f}% | {c['ref_int3_speedup']:.3f}x | {c['sim_int3_speedup']:.3f}x | {c['int3_err_pct']:+.1f}% |"
            )
    if a4 and a4.get("cases"):
        wl4 = a4.get("workload") or {}
        lines += [
            "",
            f"### Axis 4: DeepSeek-V3 NEXTN MTP (SGLang v0.5.0rc0, 8x MI300X, 运行 {wl4.get('isl', 3200)}/{wl4.get('osl', 256)} vs 实测 3200/800)",
            "| 并发 | 基线吞吐 (tok/s) | MTP 吞吐 (tok/s) | 仿真加速比 | 实测加速区间 |",
            "| ---: | ---: | ---: | ---: | :--- |",
        ]
        for c in a4["cases"]:
            lines.append(
                f"| {c['concurrency']} | {c['base_output_tok_s']} | {c['mtp_output_tok_s']} | {c['sim_speedup']:.2f}x | {c['ref_speedup_band'][0]}x - {c['ref_speedup_band'][1]}x |"
            )
    if a5 and a5.get("cases") and len(a5["cases"]) >= 2:
        lines += [
            "",
            "### Axis 5: Kimi-K2.5 TP=4 (SGLang v0.5.9, 4x MI350X)",
        ]
        c0, c1 = a5["cases"][0], a5["cases"][1]
        lines.append(
            f"- C=1 -> C=16 输出吞吐扩展倍率: 实测 `{c0['ref_ratio']}x` vs 仿真 `{c0['sim_ratio']}x` "
            f"(误差 `{c0['scale_err_pct']:+.1f}%`; 仿真 C=1 `{c0['sim_c1_out']}` [ref `{c0['ref_c1_out']}`, `{c0['c1_err_pct']:+.1f}%`] "
            f"-> C=16 `{c0['sim_c16_out']}` [ref `{c0['ref_c16_out']}`, `{c0['c16_err_pct']:+.1f}%`] tok/s)"
        )
        lines.append(
            f"- `SGLANG_ROCM_FUSED_DECODE_MLA=0` 关闭融合 MLA Decode 导致的单请求性能损失: `{c1['fused_gain_pct']}%` "
            f"（Unfused `{c1['sim_unfused_out']}` vs Fused `{c1['sim_fused_out']}` tok/s）"
        )

    if a6 and a6.get("cases"):
        lines += [
            "",
            "### Axis 6: 盲测 — SemiAnalysis InferenceX Llama-3.3-70B (vLLM, 8K/1K)",
            "| 配置与目标交互速度 | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for c in a6["cases"]:
            lines.append(f"| {c['case']} | {c['ref_tot_per_chip']:.0f} | {c['sim_tot_per_chip']:.1f} | {c['err_pct']:+.1f}% |")

    if a7 and a7.get("cases"):
        lines += [
            "",
            "### Axis 7: 盲测 — MI355X DeepSeek-R1 FP4 vs FP8, 72卡 PD分离 & FlyDSL W4A16",
        ]
        for c in a7["cases"]:
            if "sim_tpot_reduction_pct" in c:
                lines.append(
                    f"- {c['metric']}: 仿真 TPOT 降低 `{c['sim_tpot_reduction_pct']}%` (AMD实测 `{c['ref_tpot_reduction_pct']}%`), "
                    f"TTFT 降低 `{c['sim_ttft_reduction_pct']}%` (AMD实测 `{c['ref_ttft_reduction_pct']}%`)"
                )
            elif "pd_interactivity" in c:
                lines.append(
                    f"- {c['metric']}: 仿真 PD分离 `{c['sim']:.1f}` tok/s/chip @ `{c['pd_interactivity']:.1f}` tok/s/user "
                    f"(vs 混布 `{c['coloc_at_50u']:.1f}`, InferenceX实测 `{c['ref']:.0f}`, 误差 `{c['err_pct']:+.1f}%`)"
                )
            else:
                extra = f" (FP4增益 `{c['fp4_vs_fp8_gain_pct']:+.1f}%` vs 实测 `+{c['ref_gain_pct']:.0f}%`)" if "fp4_vs_fp8_gain_pct" in c else ""
                lines.append(f"- {c['metric']}: 实测 `{c['ref']:.0f}` vs 仿真 `{c['sim']:.1f}` (误差 `{c['err_pct']:+.1f}%`){extra}")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="HeteroSim-GPU v2.9 8-Axis Alignment Suite (Axis 0..7)")
    ap.add_argument("--mode", choices=["analytic", "heterosim"], default="analytic")
    default_bin = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")
    if not os.path.exists(default_bin):
        default_bin = os.path.join(REPO_ROOT, "heterosim_cpu")
    default_cal = os.path.join(REPO_ROOT, "modules", "microarch", "config", "calibration.json")
    ap.add_argument("--bin", default=default_bin,
                    help="Path to compiled heterosim binary (used in --mode heterosim)")
    ap.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--fidelity", choices=["fast", "cycle"], default="fast")
    ap.add_argument("--threads", type=int, default=0,
                    help="Microarch threads per sim (0=auto resource planner)")
    ap.add_argument("--cal-file", default=default_cal)
    ap.add_argument("--serving-mode", default="cycle", choices=["cycle", "fast"],
                    help="Layer 4 serving mode for Axes 1-5 (cycle=DES, fast=steady-state; Axes 6-7 use steady-state/PD/step models)")
    ap.add_argument("--no-cal", action="store_true")
    ap.add_argument("--fast-axis2", action="store_true",
                    help="SMOKE only: truncate Axis 2 to C=64/OSL=4096 (never reports accuracy PASS)")
    ap.add_argument("--cache-json", default="", help="Optional persistent kernel simulation cache JSON")
    ap.add_argument("--axes", default="0,1,2,3,4,5,6,7", help="Comma-separated axes to run (default: 0,1,2,3,4,5,6,7 = all 8 axes)")
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "tools", "alignment_out"))
    args = ap.parse_args()
    global _ACTIVE_SERVING_MODE
    _ACTIVE_SERVING_MODE = args.serving_mode

    t0 = time.time()
    tmp_ctx = None
    try:
        if args.mode == "analytic":
            cache = CalibratedAnalyticCache()
        else:
            if not os.path.exists(args.bin):
                raise FileNotFoundError(
                    f"HeteroSim binary not found at '{args.bin}'. Build it with `make cpu` or pass --bin."
                )
            tmp_ctx = tempfile.TemporaryDirectory(prefix="hsim_align_")
            cal_path = args.cal_file if (not args.no_cal and args.cal_file and os.path.exists(args.cal_file)) else ""
            cache = KernelSimCache(
                REPO_ROOT,
                args.bin,
                backend=args.backend,
                threads=args.threads,
                tmp_dir=tmp_ctx.name,
                fidelity=args.fidelity,
                cache_json=args.cache_json,
                cal_file=cal_path,
                no_cal=args.no_cal,
            )

        selected = sorted({int(x.strip()) for x in args.axes.split(",") if x.strip().isdigit()})

        def skipped():
            return {"status": "SKIPPED", "accuracy_ok": None, "cases": []}

        axis_reports = {
            "axis0": run_axis0_launch_audit() if 0 in selected else skipped(),
            "axis1": run_axis1_inferencex(cache) if 1 in selected else skipped(),
            "axis2": run_axis2_glm53_topology(cache, fast_smoke=args.fast_axis2) if 2 in selected else skipped(),
            "axis3": run_axis3_quickreduce(cache) if 3 in selected else skipped(),
            "axis4": run_axis4_mtp_speculative(cache) if 4 in selected else skipped(),
            "axis5": run_axis5_kimi_mi350x(cache) if 5 in selected else skipped(),
            "axis6": run_axis6_llama33_blind(cache) if 6 in selected else skipped(),
            "axis7": run_axis7_mi355x_fp4_pd_flydsl(cache) if 7 in selected else skipped(),
        }
        all_selected = selected == list(range(8))
        overall_accuracy_ok = bool(
            all_selected
            and all(
                bool(axis_reports[f"axis{i}"].get("accuracy_ok"))
                for i in range(8)
            )
        )
        report = {
            "mode": args.mode,
            **axis_reports,
            "selected_axes": selected,
            "all_axes_selected": all_selected,
            "fast_axis2_smoke": bool(args.fast_axis2),
            "overall_accuracy_ok": overall_accuracy_ok,
            "elapsed_s": round(time.time() - t0, 2),
            "oracle_sim_calls": getattr(cache, "sim_calls", 0),
        }
        if hasattr(cache, "save_cache"):
            cache.save_cache()
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "alignment_report.json")
    out_md = os.path.join(args.out_dir, "alignment_report.md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    write_markdown_report(report, out_md)

    print(open(out_md, "r", encoding="utf-8").read())
    print(f"Saved: {out_json} and {out_md}")


if __name__ == "__main__":
    main()
