"""
modules/framework_graph/src/pipeline.py — Dual-mode Layer 3 builder producing FrameworkBundle.

Modes:
  - cycle : Mechanism-strict framework extraction:
            1) Extracts framework behavior via AST inspection of Docker image / rootfs
               (or validates & applies `launch_cmd` / provenance launch_command via full
               CLI/Env parser).
            2) Builds the rule-synthesized spec DAG from HF config. Optional PyTorch meta
               operator probe or `rocprofv3` kernel-summary CSV only annotate metadata on that
               DAG (provenance: `graph_structure=rule_spec_dag`, `trace_metadata_only=true`);
               they are NOT claimed to capture the framework's real operator/fusion sequence.
  - fast  : Measurement-aligned rapid synthesis:
            Loads pre-extracted standardized profile (`assets/profiles/*.json` or preset),
            materializes `provenance.launch_command` overrides identically to cycle mode,
            computes HBM budget, synthesizes DAG from HF config, and applies optional
            `rocprofv3` empirical host/glue calibration (written back into framework_profile).
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

from contracts import FrameworkBundle, validate_mode
from .adapter import (
    calibrate_profile_from_rocprofv3_with_diag,
    compute_model_hbm_budget,
    estimate_hip_graph_workspace_gb,
    estimate_spec_draft_weight_gb,
    resolve_parallel_topology,
    load_framework_profile,
    load_model_spec,
)
from .dryrun_tracer import (
    build_graph_from_model_spec,
    trace_from_rocprofv3_csv,
    trace_via_pytorch_meta_dryrun,
)
from .image_extractor import extract_framework_profile, parse_launch_command

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))

GPU_GFX_MAP = {
    "mi300x": ("gfx942", 8),
    "mi325x": ("gfx942", 8),
    "mi350x": ("gfx950", 8),
    "mi355x": ("gfx950", 8),
}


def _default_manifest_path() -> str:
    for p in (
        os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "kernel_manifest.json"),
        os.path.join(REPO_ROOT, "tools", "kernel_manifest.json"),
    ):
        if os.path.exists(p):
            return p
    return ""


def build_framework_bundle(
    mode: str = "fast",
    profile: str = "inferencex_dsr1_mi300x_sglang_v0519",
    model: str = "deepseek-r1-671b",
    gpu: str = "mi300x",
    parallel: str = "ep8",
    precision: Optional[str] = None,
    kv_dtype: Optional[str] = None,
    launch_cmd: str = "",
    from_docker: str = "",
    from_rootfs: str = "",
    rocprofv3_csv: str = "",
    manifest_path: str = "",
    enable_pytorch_dryrun: bool = False,
    precomputed_profile: Optional[Dict[str, Any]] = None,
) -> FrameworkBundle:
    m = validate_mode(mode, "framework_graph")
    t0 = time.perf_counter()

    gpu_key = gpu.lower().strip()
    gfx_arch, default_gpus = GPU_GFX_MAP.get(gpu_key, ("gfx942", 8))
    import re
    p_low = str(parallel or "").strip().lower()
    p_parts = re.findall(r"(tp|dp|pp|ep)(\d+)", p_low)
    if p_parts:
        dims = {k: max(1, int(v)) for k, v in p_parts}
        if "tp" in dims or "dp" in dims or "pp" in dims:
            eff_gpus = max(dims.get("tp", 1) * dims.get("dp", 1) * dims.get("pp", 1), dims.get("ep", 1))
        else:
            eff_gpus = dims.get("ep", default_gpus)
    else:
        eff_gpus = default_gpus

    mpath = manifest_path or _default_manifest_path()
    model_spec = load_model_spec(model, precision=precision, kv_dtype=kv_dtype)
    prov: Dict[str, Any] = {
        "layer_mode": m,
        "profile_source": profile,
        "extraction_method": "",
        "graph_method": "",
    }

    # --- 1. Resolve Framework Profile ---
    if precomputed_profile:
        # Reuse a profile already extracted in this process (e.g. by dryrun_pack, which also
        # ran the CPU-only container probe) instead of copying the docker image a second time.
        fw_profile = dict(precomputed_profile)
        prov["extraction_method"] = "precomputed_profile"
    elif from_docker or from_rootfs:
        fw_profile = extract_framework_profile(
            from_docker=from_docker,
            from_rootfs=from_rootfs,
            launch_cmd=launch_cmd,
        )
        prov["extraction_method"] = "docker_ast" if from_docker else "rootfs_ast"
    else:
        fw_profile = load_framework_profile(profile)
        # Both modes must materialize the same canonical profile: the JSON top-level
        # fields are not exhaustive, `provenance.launch_command` carries topology /
        # quantization / attention overrides. Materializing it is pure string parsing
        # (sub-millisecond) and keeps fast/cycle results comparable.
        effective_cmd = launch_cmd or fw_profile.get("provenance", {}).get("launch_command", "")
        if effective_cmd:
            overrides, cmd_prov, env_map = parse_launch_command(effective_cmd)
            for k, v in overrides.items():
                if k != "framework":
                    fw_profile[k] = v
            prov["parsed_launch_overrides"] = overrides
            prov["parsed_env_count"] = len(env_map)
            prov["extraction_method"] = (
                "profile_plus_strict_launch_parse"
                if m == "cycle"
                else "standardized_profile_plus_launch_parse"
            )
        else:
            prov["extraction_method"] = "standardized_profile"
    
    # Sync extracted KV cache dtype & weight quantization into model_spec unless explicitly overridden
    if kv_dtype is None:
        prof_kv = str(fw_profile.get("kv_cache_dtype", "auto") or "auto").lower().strip()
        if prof_kv.startswith("fp8") or prof_kv in ("int8", "uint8"):
            model_spec["kv_dtype_bytes"] = 1.0
        elif prof_kv in ("bf16", "fp16", "float16", "bfloat16"):
            model_spec["kv_dtype_bytes"] = 2.0
    if precision is None and fw_profile.get("quantization"):
        q_str = str(fw_profile["quantization"]).lower().strip()
        _q_map = {
            "int4": 0.5625, "fp4": 0.53125, "mxfp4": 0.53125, "fp6": 0.78125,
            "fp8": 1.0, "int8": 1.0, "bf16": 2.0, "fp16": 2.0,
        }
        if q_str in _q_map:
            bpe = _q_map[q_str]
            model_spec["weight_bytes_per_param"] = bpe
            model_spec["attn_weight_bytes_per_param"] = bpe
            model_spec["moe_weight_bytes_per_param"] = bpe
            model_spec["weight_precision"] = q_str
            model_spec["attn_precision"] = q_str
            model_spec["moe_precision"] = q_str

    framework_name = str(fw_profile.get("framework", "sglang")).lower()

    # Optional empirical rocprofv3 host/glue calibration (result MUST be written back)
    if rocprofv3_csv:
        if os.path.isfile(rocprofv3_csv):
            fw_profile, cal_diag = calibrate_profile_from_rocprofv3_with_diag(fw_profile, rocprofv3_csv)
            if cal_diag.get("applied"):
                prov["rocprofv3_calibrated"] = True
                prov["rocprofv3_calibrated_from"] = os.path.basename(rocprofv3_csv)
                prov["rocprofv3_calibration"] = cal_diag
            else:
                prov["rocprofv3_calibrated"] = False
                prov["rocprofv3_calibration_skipped_reason"] = cal_diag.get("reason", "unknown")
                prov["rocprofv3_calibration"] = cal_diag
        else:
            prov["rocprofv3_calibrated"] = False
            prov["rocprofv3_calibration_skipped_reason"] = f"file not found: {rocprofv3_csv}"

    # --- 2. Resolve 3D Topology & Compute Framework-Aware HBM Budget ---
    topology = resolve_parallel_topology(
        parallel=parallel,
        num_gpus=eff_gpus,
        profile=fw_profile,
        model=model_spec,
    )
    if topology.get("warnings"):
        prov["topology_warnings"] = list(topology["warnings"])
    prov["topology"] = {k: v for k, v in topology.items() if k != "warnings"}
    
    kv_scale_ov = float(fw_profile.get("kv_scale_overhead_ratio", 0.0) or 0.0)
    if kv_scale_ov == 0.0 and float(model_spec.get("kv_dtype_bytes", 2.0)) <= 1.0:
        kv_scale_ov = 0.03125  # 1x FP32 scale per 128 FP8 KV elements
    
    eplb_extra = (
        int(fw_profile.get("eplb_num_redundant_experts", 0))
        if fw_profile.get("eplb_enabled", False)
        else 0
    )
    hbm_budget = compute_model_hbm_budget(
        model_spec,
        gpu_key,
        parallel=topology["parallel"],
        num_gpus=topology["world_size"],
        gpu_mem_util=fw_profile.get("gpu_mem_utilization", 0.90),
        eplb_num_redundant_experts=eplb_extra,
        activation_headroom_gb=fw_profile.get("activation_headroom_gb", 14.0),
        kv_scale_overhead_ratio=kv_scale_ov,
        spec_draft_weight_gb=estimate_spec_draft_weight_gb(model_spec, fw_profile, topology=topology),
        topology=topology,
        hip_graph_workspace_gb=estimate_hip_graph_workspace_gb(fw_profile),
        framework=framework_name,
    )

    # --- 3. Build Execution Graph DAG ---
    exec_graph: Dict[str, Any] = {}
    if m == "cycle":
        if rocprofv3_csv and os.path.isfile(rocprofv3_csv):
            exec_graph = trace_from_rocprofv3_csv(
                rocprofv3_csv,
                model,
                framework=framework_name,
                parallel=topology["parallel"],
                gfx_arch=gfx_arch,
                manifest_path=mpath,
                profile=fw_profile,
            )
            # Honest provenance: the DAG structure is still the rule-synthesized spec DAG;
            # the rocprof CSV only contributes per-op call/duration metadata annotations.
            prov["graph_method"] = "rule_dag_with_rocprof_summary"
            prov["graph_structure"] = "rule_spec_dag"
            prov["trace_metadata_only"] = True
        elif enable_pytorch_dryrun:
            try:
                exec_graph = trace_via_pytorch_meta_dryrun(
                    framework=framework_name,
                    model_path_or_config=model,
                    parallel=topology["parallel"],
                    gfx_arch=gfx_arch,
                    manifest_path=mpath,
                    profile=fw_profile,
                    launch_cmd=launch_cmd,
                )
                prov["graph_method"] = "rule_dag_with_aten_probe"
                prov["graph_structure"] = "rule_spec_dag"
                prov["trace_metadata_only"] = True
            except Exception as exc:
                prov["graph_fallback_reason"] = str(exc)
                exec_graph = build_graph_from_model_spec(
                    model_spec,
                    framework=framework_name,
                    parallel=topology["parallel"],
                    gfx_arch=gfx_arch,
                    manifest_path=mpath,
                    profile=fw_profile,
                    topology=topology,
                )
                prov["graph_method"] = "rule_dag_from_model_spec_dryrun_unavailable"
                prov["graph_structure"] = "rule_spec_dag"
        else:
            exec_graph = build_graph_from_model_spec(
                model_spec,
                framework=framework_name,
                parallel=topology["parallel"],
                gfx_arch=gfx_arch,
                manifest_path=mpath,
                profile=fw_profile,
                topology=topology,
            )
            prov["graph_method"] = "rule_dag_from_model_spec"
            prov["graph_structure"] = "rule_spec_dag"
    else:
        exec_graph = build_graph_from_model_spec(
            model_spec,
            framework=framework_name,
            parallel=topology["parallel"],
            gfx_arch=gfx_arch,
            manifest_path=mpath,
            profile=fw_profile,
            topology=topology,
        )
        prov["graph_method"] = "fast_hf_config_synthesis"
        prov["graph_structure"] = "rule_spec_dag"

    elapsed = time.perf_counter() - t0
    return FrameworkBundle(
        mode=m,
        framework=framework_name,
        parallel=parallel,
        gpu=gpu_key,
        gfx_arch=gfx_arch,
        model_spec=model_spec,
        framework_profile=fw_profile,
        hbm_budget=hbm_budget,
        execution_graph=exec_graph,
        provenance=prov,
        elapsed_s=round(elapsed, 4),
    )
