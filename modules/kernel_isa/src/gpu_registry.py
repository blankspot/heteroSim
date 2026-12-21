"""
modules/kernel_isa/src/gpu_registry.py — GPU hardware/kernel registry, asset path resolution,
kernel_manifest.json application, and MoE stage-1 CTA geometry helpers.
"""
from __future__ import annotations

import copy
import json
import math
import os

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))

GPU_SHIFT = 40
LINE_BYTES = 128

GPU_REGISTRY = {
    "mi300x": {
        "name": "AMD Instinct MI300X",
        "gfx_arch": "gfx942",
        "single_arch": "mi300x-hf",
        "multi_arch": "mi300x-8g",
        "num_gpus": 8,
        "cus": 304,
        "gemm_fp8": "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
        "gemm_fp8_skinny": "gfx942_gemm_a8w8_m128_splitK.co",
        "gemm_bf16": "gfx942_bf16gemm_bf16gemm_fp32bf16_tn_80x64_bshuffle_splitk_clean.co",
        "gemm_int8": "gfx942_i8gemm_I8gemm_bf16_perTokenI8_BpreShuffle_80x128.co",
        "gemm_fp4": "f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co",
        "gemm_tile": (128, 128, 128),
        "gemm_bf16_tile": (80, 64, 128),
        "mla_decode": "gfx942_mla_a8w8_qh16_qseqlen1_gqaratio16_ps.co",
        "mla_decode_mtp": "gfx942_mla_a8w8_qh16_qseqlen4_gqaratio16_ps.co",
        "mla_qh": 16,
        "mla_base_kv": 64,
        "fmha_prefill": "fwd_hd128_bf16_causal_rtna.co",
        "fmoe_fp8": "fmoe_fp8_blockscale_g1u1_subGU_256.co",
        "fmoe_fp8_s2": "fmoe_stage1_fp8_128x128_pf3.co",
        "fmoe_bf16": "gfx942_fmoe_b16.co",
        "fmoe_int4": "fmoe_int4fp8_subGU_256_gelu.co",
        "fmoe_int8": "gfx942_fmoe_int8_g1u0.co",
        "fmoe_tile": (32, 256, 128),
        "fmoe_s2_tile": (32, 128, 128),
        "fmoe_s1_fused_gu": True,
        "fmoe_2stage": True,
        "fmoe_s2_extrapolated": True,
        "topk": "gfx942_topk_per_row_decode_asm_top_k_per_row_decode.co",
        "paged_attn": "pa_bf16_gqa8_mtp_msk1.co",
        "paged_attn_precision": "bf16",
        "allreduce_rmsnorm": "allreduce_rmsnorm_N8192.co",
        "allreduce_rmsnorm_qnt": "allreduce_rmsnorm_qnt_N8192.co",
    },
    "mi325x": {
        "name": "AMD Instinct MI325X",
        "gfx_arch": "gfx942",
        "single_arch": "mi325x-hf",
        "multi_arch": "mi325x-8g",
        "num_gpus": 8,
        "cus": 304,
        "gemm_fp8": "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
        "gemm_fp8_skinny": "gfx942_gemm_a8w8_m128_splitK.co",
        "gemm_bf16": "gfx942_bf16gemm_bf16gemm_fp32bf16_tn_80x64_bshuffle_splitk_clean.co",
        "gemm_int8": "gfx942_i8gemm_I8gemm_bf16_perTokenI8_BpreShuffle_80x128.co",
        "gemm_fp4": "f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co",
        "gemm_tile": (128, 128, 128),
        "gemm_bf16_tile": (80, 64, 128),
        "mla_decode": "gfx942_mla_a8w8_qh16_qseqlen1_gqaratio16_ps.co",
        "mla_decode_mtp": "gfx942_mla_a8w8_qh16_qseqlen4_gqaratio16_ps.co",
        "mla_qh": 16,
        "mla_base_kv": 64,
        "fmha_prefill": "fwd_hd128_bf16_causal_rtna.co",
        "fmoe_fp8": "fmoe_fp8_blockscale_g1u1_subGU_256.co",
        "fmoe_fp8_s2": "fmoe_stage1_fp8_128x128_pf3.co",
        "fmoe_bf16": "gfx942_fmoe_b16.co",
        "fmoe_int4": "fmoe_int4fp8_subGU_256_gelu.co",
        "fmoe_int8": "gfx942_fmoe_int8_g1u0.co",
        "fmoe_tile": (32, 256, 128),
        "fmoe_s2_tile": (32, 128, 128),
        "fmoe_s1_fused_gu": True,
        "fmoe_2stage": True,
        "fmoe_s2_extrapolated": True,
        "topk": "gfx942_topk_per_row_decode_asm_top_k_per_row_decode.co",
        "paged_attn": "pa_bf16_gqa8_mtp_msk1.co",
        "paged_attn_precision": "bf16",
        "allreduce_rmsnorm": "allreduce_rmsnorm_N8192.co",
        "allreduce_rmsnorm_qnt": "allreduce_rmsnorm_qnt_N8192.co",
    },
    "mi355x": {
        "name": "AMD Instinct MI355X",
        "gfx_arch": "gfx950",
        "single_arch": "mi355x-hf",
        "multi_arch": "mi355x-8g",
        "num_gpus": 8,
        "cus": 256,
        "gemm_fp8": "gfx950_fp8gemm_blockscale_fp8gemm_bf16_blockscale_BpreShuffle_80x128.co",
        "gemm_bf16": "gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co",
        "gemm_int8": "gfx950_i8gemm_I8gemm_bf16_perTokenI8_BpreShuffle_80x128.co",
        "gemm_fp4": "gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co",
        "gemm_tile": (80, 128, 128),
        "gemm_bf16_tile": (64, 64, 128),
        "mla_decode": "mla_v4_a8w8_qh64_ps_gfx950.co",
        "mla_decode_mtp": "gfx950_mla_mla_a8w8_qh16_qseqlen4_gqaratio16_lse_v3_ps.co",
        "mla_qh": 64,
        "mla_base_kv": 64,
        "fmha_prefill": "gfx950_fmha_v3_fwd_fwd_hd256_fp8_causal_group.co",
        "fmoe_fp8": "gfx950_fmoe_fp8_blockscale_g1u1_subGU_256.co",
        "fmoe_fp8_s2": "gfx950_fmoe_2stages_tokenFp8_doweight_g1u1_96x128_pf2.co",
        "fmoe_bf16": "gfx950_fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_64x256.co",
        "fmoe_int4": "fmoe_int4fp8_subGU_256_gelu.co",
        "fmoe_tile": (32, 256, 128),
        "fmoe_s2_tile": (96, 128, 128),
        "fmoe_s1_fused_gu": True,
        "fmoe_2stage": True,
        "fmoe_s2_extrapolated": False,
        "topk": "gfx950_topksoftmax_topksoftmax_4x384x8.co",
        "paged_attn": "gfx950_pa_pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk1_ps.co",
        "paged_attn_precision": "int8",
        "allreduce_rmsnorm": "allreduce_rmsnorm_N8192.co",
        "allreduce_rmsnorm_qnt": "allreduce_rmsnorm_qnt_N8192.co",
    },
    "mi350x": {
        "name": "AMD Instinct MI350X",
        "gfx_arch": "gfx950",
        "single_arch": "mi350x-hf",
        "multi_arch": "mi350x-8g",
        "num_gpus": 8,
        "cus": 256,
        "gemm_fp8": "gfx950_fp8gemm_blockscale_fp8gemm_bf16_blockscale_BpreShuffle_80x128.co",
        "gemm_bf16": "gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co",
        "gemm_int8": "gfx950_i8gemm_I8gemm_bf16_perTokenI8_BpreShuffle_80x128.co",
        "gemm_fp4": "gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co",
        "gemm_tile": (80, 128, 128),
        "gemm_bf16_tile": (64, 64, 128),
        "mla_decode": "mla_v4_a8w8_qh64_ps_gfx950.co",
        "mla_decode_mtp": "gfx950_mla_mla_a8w8_qh16_qseqlen4_gqaratio16_lse_v3_ps.co",
        "mla_qh": 64,
        "mla_base_kv": 64,
        "fmha_prefill": "gfx950_fmha_v3_fwd_fwd_hd256_fp8_causal_group.co",
        "fmoe_fp8": "gfx950_fmoe_fp8_blockscale_g1u1_subGU_256.co",
        "fmoe_fp8_s2": "gfx950_fmoe_2stages_tokenFp8_doweight_g1u1_96x128_pf2.co",
        "fmoe_bf16": "gfx950_fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_64x256.co",
        "fmoe_int4": "fmoe_int4fp8_subGU_256_gelu.co",
        "fmoe_tile": (32, 256, 128),
        "fmoe_s2_tile": (96, 128, 128),
        "fmoe_s1_fused_gu": True,
        "fmoe_2stage": True,
        "fmoe_s2_extrapolated": False,
        "topk": "gfx950_topksoftmax_topksoftmax_4x384x8.co",
        "paged_attn": "gfx950_pa_pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk1_ps.co",
        "paged_attn_precision": "int8",
        "allreduce_rmsnorm": "allreduce_rmsnorm_N8192.co",
        "allreduce_rmsnorm_qnt": "allreduce_rmsnorm_qnt_N8192.co",
    },
}

INFERENCEX_REF = {
    "mi300x": [
        {"interactivity": 44.0, "tok_s_chip": 407, "concurrency": 9},
        {"interactivity": 33.0, "tok_s_chip": 592, "concurrency": 17},
        {"interactivity": 23.0, "tok_s_chip": 706, "concurrency": 28},
    ],
    "mi355x": [
        {"interactivity": 44.0, "tok_s_chip": 2319, "concurrency": 44},
        {"interactivity": 33.0, "tok_s_chip": 2873, "concurrency": 623},
        {"interactivity": 23.0, "tok_s_chip": 3489, "concurrency": 2048},
    ],
}

DEFAULT_E2E_CAL = {
    "enabled": True,
    "skew_decode": 1.25,
    "skew_prefill": 1.15,
    "host_hip_graph_us": 0.35,
    "host_eager_us": 6.0,
    "kernels_per_layer": 14,
    "kernels_fixed": 4,
    "draft_kernels": 18,
}

ARCH_E2E_KERNEL_COUNTS = {
    "kernels_per_layer": 12,
    "kernels_fixed": 2,
    "draft_kernels": 14,
}


def default_co_dir() -> str:
    p = os.path.join(MODULE_DIR, "assets", "real_aiter_co")
    if os.path.isdir(p):
        return p
    return os.path.join(REPO_ROOT, "tools", "real_aiter_co")


def default_manifest_path() -> str:
    p = os.path.join(MODULE_DIR, "assets", "kernel_manifest.json")
    if os.path.exists(p):
        return p
    return os.path.join(REPO_ROOT, "tools", "kernel_manifest.json")


def resolve_co_path(co_name: str, co_dir: str = "", repo_root: str = "") -> str:
    if os.path.isabs(co_name) and os.path.exists(co_name):
        return co_name
    root = repo_root or REPO_ROOT
    cdir = co_dir or default_co_dir()
    base = os.path.basename(co_name)
    candidates: list[str] = []
    # Highest priority: explicit co_dir if caller passed a non-default directory
    if co_dir:
        candidates.append(os.path.join(co_dir, co_name))
        candidates.append(os.path.join(co_dir, base))
    # Next priority: active uploaded Image Catalog directory via HSIM_IMAGE_CATALOG_DIR
    cat_env = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
    if cat_env and os.path.isdir(cat_env):
        candidates.append(os.path.join(cat_env, "co", base))
        candidates.append(os.path.join(cat_env, "co", co_name))
        candidates.append(os.path.join(cat_env, co_name))
    candidates.extend([
        os.path.join(cdir, co_name),
        os.path.join(cdir, base),
        os.path.join(root, co_name),
        os.path.join(MODULE_DIR, co_name),
    ])
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def get_gpu_config(name_key: str, eff_gpus: int | None = None) -> dict:
    key = name_key.lower().strip()
    if key not in GPU_REGISTRY:
        raise KeyError(f"Unknown GPU preset {name_key!r}; available: {sorted(GPU_REGISTRY.keys())}")
    g = copy.deepcopy(GPU_REGISTRY[key])
    g["name_key"] = key
    if eff_gpus is not None:
        g["num_gpus"] = int(eff_gpus)
    return g


def load_e2e_cal(cal_file: str, no_cal: bool = False) -> dict:
    cal = dict(DEFAULT_E2E_CAL)
    if cal_file and os.path.exists(cal_file):
        with open(cal_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("enabled", 1) == 0:
            no_cal = True
        ec = data.get("e2e", {})
        for k in cal:
            if k != "enabled" and k in ec:
                cal[k] = float(ec[k])
    if no_cal:
        cal["enabled"] = False
        cal["skew_decode"] = 1.0
        cal["skew_prefill"] = 1.0
        cal["host_hip_graph_us"] = 0.0
        cal["host_eager_us"] = 0.0
        cal["kernels_per_layer"] = ARCH_E2E_KERNEL_COUNTS["kernels_per_layer"]
        cal["kernels_fixed"] = ARCH_E2E_KERNEL_COUNTS["kernels_fixed"]
        cal["draft_kernels"] = ARCH_E2E_KERNEL_COUNTS["draft_kernels"]
    return cal


def compute_moe_stage1_ctas(
    active_exp,
    m_tiles,
    moe_inter_local,
    tile_n,
    fused_gate_up_per_tile=True,
    co_name="",
):
    bn = os.path.basename(co_name).lower() if co_name else ""
    if bn:
        if fused_gate_up_per_tile and "fmoe" in bn and ("g1u0" in bn or ("g1u1" not in bn and "subgu" not in bn)):
            raise ValueError(
                f"MoE stage-1 tile semantics mismatch: fused_gate_up_per_tile=True for non-g1u1 kernel {co_name}"
            )
    total_n = moe_inter_local if fused_gate_up_per_tile else (2 * moe_inter_local)
    n_tiles_s1 = max(1, int(math.ceil(total_n / float(tile_n))))
    return active_exp * m_tiles * n_tiles_s1, n_tiles_s1


def _infer_co_precision(filename: str) -> str:
    bn = os.path.basename(filename).lower()
    if any(k in bn for k in ("f4", "fp4", "mxfp4")):
        return "fp4"
    if any(k in bn for k in ("f6", "fp6")):
        return "fp6"
    if any(k in bn for k in ("fp8", "f8_", "a8w8", "i8fp8")):
        return "fp8"
    if any(k in bn for k in ("i8", "int8", "int4")):
        return "int8"
    return "bf16"


def apply_manifest_to_gpu(gpu, manifest_path, roles=None, allow_mismatch=False, verbose=True):
    with open(manifest_path, "r", encoding="utf-8") as mf:
        mdata = json.load(mf)
    arch = gpu["gfx_arch"]
    best = mdata.get("best_by_arch", {}).get(arch, {})
    target_roles = roles or (
        "gemm_fp8",
        "gemm_fp8_skinny",
        "mla_decode",
        "mla_decode_mtp",
        "fmha_prefill",
        "fmoe_fp8",
        "topk",
        "paged_attn",
    )
    diffs = []
    for role in target_roles:
        if role not in best:
            continue
        cand = best[role]
        cand_path = cand["path"]
        cand_fn = cand.get("filename", os.path.basename(cand_path))
        cand_prec = cand.get("precision") or _infer_co_precision(cand_fn)
        prev_path = gpu.get(role, "")
        prev_fn = os.path.basename(prev_path) if prev_path else "(none)"
        prev_prec = _infer_co_precision(prev_fn) if prev_path else None

        errs = []
        if not cand.get("role_match", True):
            errs.append("manifest role_match=False")
        if prev_path and prev_prec and cand_prec != prev_prec and role != "fmha_prefill":
            errs.append(f"precision mismatch ({prev_prec} -> {cand_prec})")
        if role == "mla_decode_mtp" and cand.get("q_seqlen") is not None and cand.get("q_seqlen") <= 1:
            errs.append(f"q_seqlen={cand.get('q_seqlen')} is not MTP (>1)")
        if role == "fmha_prefill" and cand.get("is_sparse"):
            errs.append("sparse variant cannot silently replace dense fmha_prefill")
        if role == "fmoe_fp8" and cand.get("is_stage1_only"):
            errs.append("stage1-only kernel cannot silently replace fused fmoe_fp8")
        if errs and not allow_mismatch:
            raise ValueError(
                f"Manifest override rejected for {arch}/{role} ({prev_fn} -> {cand_fn}): {'; '.join(errs)}"
            )

        gpu[role] = cand_path
        if role == "gemm_fp8" and cand.get("tile_bm") and cand.get("tile_bn"):
            gpu["gemm_tile"] = (cand["tile_bm"], cand["tile_bn"], cand.get("tile_bk", 128))
        elif role == "mla_decode" and cand.get("mla_qh"):
            gpu["mla_qh"] = cand["mla_qh"]
        elif role == "fmoe_fp8" and cand.get("tile_bm") and cand.get("tile_bn"):
            gpu["fmoe_tile"] = (cand["tile_bm"], cand["tile_bn"], cand.get("tile_bk", 128))
        elif role == "paged_attn":
            gpu["paged_attn_precision"] = cand_prec

        if prev_fn != cand_fn:
            diffs.append(f"  {role:<16}: {prev_fn} ({prev_prec or '-'}) -> {cand_fn} ({cand_prec})")
    if verbose and diffs:
        print(f"[Manifest Override] {manifest_path} ({arch}):")
        for d in diffs:
            print(d)
    return diffs


_AUDIT_CO_ROLES = (
    "gemm_fp8",
    "gemm_fp8_skinny",
    "gemm_bf16",
    "gemm_int8",
    "gemm_fp4",
    "mla_decode",
    "mla_decode_mtp",
    "fmha_prefill",
    "fmoe_fp8",
    "fmoe_fp8_s2",
    "fmoe_bf16",
    "fmoe_int4",
    "fmoe_int8",
    "topk",
    "paged_attn",
    "allreduce_rmsnorm",
    "allreduce_rmsnorm_qnt",
)


def compute_asset_coverage(gpu_cfg: dict | str, exec_graph: dict | None = None, co_dir: str = "") -> dict:
    """
    Audit real `.co` binary coverage across GPU registry roles and optional L3 execution DAG (R-06).
    Transparently distinguishes real compiled `.co` binaries, Triton/JIT kernels, and synthetic HTR ops.
    """
    if isinstance(gpu_cfg, str):
        gpu_cfg = get_gpu_config(gpu_cfg)
    cdir = co_dir or default_co_dir()
    bound_real_roles: list[str] = []
    missing_roles: list[str] = []
    per_role_source: dict[str, dict] = {}

    for role in _AUDIT_CO_ROLES:
        co_name = str(gpu_cfg.get(role, "") or "").strip()
        if not co_name:
            continue
        resolved = resolve_co_path(co_name, co_dir=cdir)
        exists = os.path.isfile(resolved)
        if exists:
            bound_real_roles.append(role)
            per_role_source[role] = {
                "source": "real_co",
                "file": os.path.basename(resolved),
                "exists": True,
            }
        else:
            missing_roles.append(role)
            per_role_source[role] = {
                "source": "synthetic",
                "file": os.path.basename(co_name),
                "exists": False,
            }

    real_co_ops = 0
    triton_ops = 0
    synthetic_ops = 0
    synthetic_roles: list[str] = []

    dag_ops = []
    if isinstance(exec_graph, dict):
        if isinstance(exec_graph.get("ops"), list):
            dag_ops = exec_graph["ops"]
        elif isinstance(exec_graph.get("layers"), list):
            for lyr in exec_graph["layers"]:
                if isinstance(lyr, dict) and isinstance(lyr.get("ops"), list):
                    dag_ops.extend(lyr["ops"])

    if dag_ops:
        for op in dag_ops:
            if not isinstance(op, dict):
                continue
            co_ref = str(op.get("co_kernel") or op.get("co_name") or op.get("co_path") or "").strip()
            backend = str(op.get("backend") or op.get("kernel_backend") or "").lower()
            op_name = str(op.get("name") or op.get("role") or op.get("op_type") or "op")
            if co_ref and os.path.isfile(resolve_co_path(co_ref, co_dir=cdir)):
                real_co_ops += 1
            elif "triton" in backend or "flydsl" in backend or "tilelang" in backend:
                triton_ops += 1
            else:
                synthetic_ops += 1
                if op_name not in synthetic_roles:
                    synthetic_roles.append(op_name)
    else:
        real_co_ops = len(bound_real_roles)
        synthetic_ops = len(missing_roles)
        synthetic_roles = list(missing_roles)

    total_ops = max(1, real_co_ops + triton_ops + synthetic_ops)
    return {
        "gfx_arch": str(gpu_cfg.get("gfx_arch", "")),
        "real_co_ops": int(real_co_ops),
        "triton_ops": int(triton_ops),
        "synthetic_ops": int(synthetic_ops),
        "total_ops": int(real_co_ops + triton_ops + synthetic_ops),
        "real_co_pct": round(100.0 * real_co_ops / float(total_ops), 1),
        "bound_real_roles": bound_real_roles,
        "missing_roles": missing_roles,
        "synthetic_roles": synthetic_roles[:24],
        "per_role_source": per_role_source,
    }

