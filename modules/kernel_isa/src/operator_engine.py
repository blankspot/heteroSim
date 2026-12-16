"""
modules/kernel_isa/src/operator_engine.py — Dual-mode OperatorOracle factory & standalone suite evaluator.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional

from contracts import KernelCostReport, OperatorCostRecord, validate_mode
from .cycle_oracle import KernelSimCache
from .fast_oracle import CalibratedAnalyticCache
from .gpu_registry import apply_manifest_to_gpu, default_manifest_path, get_gpu_config


def create_operator_oracle(
    mode: str = "fast",
    microarch_mode: str = "fast",
    bin_path: str = "",
    backend: str = "cpu",
    threads: int = 0,
    workers: int = 0,
    cache_json: str = "",
    cal_file: str = "",
    no_cal: bool = False,
    fast_cal_params: Optional[Dict[str, Any]] = None,
):
    """Instantiate Layer 2 OperatorOracle in either `cycle` or `fast` mode."""
    m = validate_mode(mode, "kernel_isa")
    ma_mode = validate_mode(microarch_mode, "microarch")
    if m == "fast":
        return CalibratedAnalyticCache(cal_params=fast_cal_params, cal_file=cal_file)
    return KernelSimCache(
        bin_path=bin_path,
        backend=backend,
        threads=threads,
        workers=workers,
        fidelity=ma_mode,
        cache_json=cache_json,
        cal_file=cal_file,
        no_cal=no_cal,
    )


def default_operator_benchmark_spec(gpu: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Representative LLM operator + collective communication suite for standalone Layer 2 evaluation."""
    return [
        {"name": "gemm_q_proj_decode", "op_type": "gemm", "M": 32, "N": 1536, "K": 7168},
        {"name": "gemm_o_proj_prefill", "op_type": "gemm", "M": 512, "N": 7168, "K": 16384},
        {"name": "mla_decode_kv8k", "op_type": "mla_decode", "seqs": 16, "q_len": 1, "kv_len": 8192, "n_heads": 128},
        {"name": "fmoe_stage1_ep8", "op_type": "fmoe", "active_exp": 24, "m_tiles": 2, "n_local": 2048, "K": 7168},
        {"name": "glue_rmsnorm_fp8", "op_type": "glue", "nbytes": 32 * 7168 * 2, "valu_per_line": 6},
        {"name": "xgmi_allreduce_2mb", "op_type": "allreduce", "nbytes": 2 * 1024 * 1024},
        {"name": "xgmi_alltoall_4mb", "op_type": "alltoall", "nbytes": 4 * 1024 * 1024},
    ]


def evaluate_operator_suite(
    gpu_key: str = "mi300x",
    mode: str = "fast",
    microarch_mode: str = "fast",
    ops: Optional[List[Dict[str, Any]]] = None,
    manifest_path: str = "",
    oracle=None,
    **oracle_kwargs,
) -> KernelCostReport:
    """Evaluate a suite of operators and emit a canonical KernelCostReport contract."""
    m = validate_mode(mode, "kernel_isa")
    ma_mode = validate_mode(microarch_mode, "microarch")
    gpu = get_gpu_config(gpu_key)
    mpath = manifest_path or default_manifest_path()
    if mpath and mpath != "none":
        if manifest_path:
            apply_manifest_to_gpu(gpu, mpath, verbose=False)
        elif os.path.exists(mpath):
            apply_manifest_to_gpu(gpu, mpath, verbose=False)

    if oracle is None:
        oracle = create_operator_oracle(mode=m, microarch_mode=ma_mode, **oracle_kwargs)

    op_list = ops if ops is not None else default_operator_benchmark_spec(gpu)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    arch = gpu["single_arch"]
    multi_arch = gpu["multi_arch"]
    cus = int(gpu["cus"])
    BM, BN, BK = gpu["gemm_tile"]

    for spec in op_list:
        op_type = spec["op_type"]
        name = spec["name"]
        co_name = ""
        cycles = 0

        if op_type == "gemm":
            M, N, K = int(spec["M"]), int(spec["N"]), int(spec["K"])
            prec = str(spec.get("precision", "fp8")).lower()
            if prec in ("bf16", "fp16"):
                g_bm, g_bn, g_bk = gpu.get("gemm_bf16_tile", (BM, BN, BK))
                co_name = gpu.get("gemm_bf16", gpu["gemm_fp8"])
            elif prec in ("fp4", "mxfp4"):
                g_bm, g_bn, g_bk = (128, 128, 128)
                co_name = gpu.get("gemm_fp4", gpu["gemm_fp8"])
            elif prec == "int8":
                g_bm, g_bn, g_bk = (BM, BN, BK)
                co_name = gpu.get("gemm_int8", gpu["gemm_fp8"])
            else:
                g_bm, g_bn, g_bk = (BM, BN, BK)
                co_name = gpu["gemm_fp8"]
            m_tiles = max(1, math.ceil(M / g_bm))
            n_tiles = max(1, math.ceil(N / g_bn))
            ctas = m_tiles * n_tiles
            k_iters = max(1, math.ceil(K / g_bk))
            res = oracle.run_real_co(
                arch, co_name, ctas, 4, k_iters, scale_ctas_cap=cus,
                sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1),
                op_meta={
                    "op_type": "gemm", "B_heads": 1, "M": M, "N": N, "K": K,
                    "tile_bm": g_bm, "tile_bn": g_bn, "precision": prec,
                },
            )
            us = float(res["us"])
            cycles = int(res.get("cycles", 0))
        elif op_type == "mla_decode":
            seqs = int(spec.get("seqs", 16))
            q_len = max(1, int(spec.get("q_len", 1)))
            kv_len = int(spec.get("kv_len", 4096))
            n_heads = int(spec.get("n_heads", 128))
            use_mtp = (q_len > 1 and gpu.get("mla_decode_mtp", gpu["mla_decode"]) != gpu["mla_decode"])
            co_name = gpu["mla_decode_mtp"] if use_mtp else gpu["mla_decode"]
            qh = 16 if use_mtp else int(gpu.get("mla_qh", 16))
            base_kv = int(gpu.get("mla_base_kv", 64))
            q_tile_mult = max(1, math.ceil(q_len / 4.0))
            head_grps = max(1, math.ceil(n_heads / float(qh)))
            splits = max(1, min(8, cus // max(1, seqs * q_tile_mult * head_grps)))
            ctas = seqs * q_tile_mult * head_grps * splits
            kv_iters = max(1, math.ceil(kv_len / float(base_kv * splits)))
            reduce_bytes = seqs * q_len * n_heads * 512 * 2 * splits
            us = float(oracle.run_mla_stage1_stage2_persistent(
                arch, co_name, ctas, 4, kv_iters, reduce_bytes, cus=cus,
                grid_dim=(seqs * q_tile_mult, head_grps, splits),
                op_meta={
                    "op_type": "mla_decode", "seqs": seqs, "q_len": q_len,
                    "heads_local": n_heads, "head_groups": head_grps,
                    "kv_len": kv_len, "kv_lora": 512, "qk_rope": 64, "kv_bpe": 1.0, "precision": "fp8",
                },
            ))
        elif op_type == "fmoe":
            active_exp = int(spec.get("active_exp", 16))
            m_tiles = int(spec.get("m_tiles", 2))
            n_local = int(spec.get("n_local", 2048))
            K = int(spec.get("K", 7168))
            fbm, fbn, fbk = gpu["fmoe_tile"]
            n_tiles = max(1, math.ceil(n_local / float(fbn)))
            ctas = max(1, active_exp * m_tiles * n_tiles)
            k_iters = max(1, math.ceil(K / float(fbk)))
            prec = str(spec.get("precision", "fp8")).lower()
            if prec in ("bf16", "fp16"):
                co_name = gpu.get("fmoe_bf16", gpu["fmoe_fp8"])
            elif prec in ("int4", "fp4", "mxfp4"):
                co_name = gpu.get("fmoe_int4", gpu["fmoe_fp8"])
            elif prec == "int8":
                co_name = gpu.get("fmoe_int8", gpu["fmoe_fp8"])
            else:
                co_name = gpu["fmoe_fp8"]
            res = oracle.run_real_co(
                arch, co_name, ctas, 4, k_iters, scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles, active_exp, 1),
                op_meta={
                    "op_type": "fmoe", "stage": 1, "active_exp": active_exp,
                    "eff_tok_per_exp": max(1, m_tiles * fbm), "moe_inter_local": n_local,
                    "H": K, "tile_bm": fbm, "precision": prec,
                },
            )
            us = float(res["us"])
            cycles = int(res.get("cycles", 0))
        elif op_type == "glue":
            nbytes = int(spec.get("nbytes", 65536))
            vpl = int(spec.get("valu_per_line", 4))
            us = float(oracle.run_glue_stream(arch, nbytes, valu_per_line=vpl, cus=cus, tag=name))
        elif op_type in ("allreduce", "alltoall"):
            nbytes = int(spec.get("nbytes", 1048576))
            us = float(oracle.run_xgmi_comm(multi_arch, nbytes, mode=op_type, num_gpus=int(gpu.get("num_gpus", 8))))
        else:
            raise ValueError(f"Unsupported op_type {op_type!r} in operator suite")

        rec = OperatorCostRecord(
            name=name,
            op_type=op_type,
            arch=multi_arch if op_type in ("allreduce", "alltoall") else arch,
            mode=m,
            latency_us=round(us, 3),
            co_name=co_name,
            params={k: v for k, v in spec.items() if k not in ("name", "op_type")},
            microarch_cycles=cycles,
            microarch_mode=ma_mode if m == "cycle" else "none",
        )
        records.append(rec.to_dict())

    if hasattr(oracle, "save_cache"):
        oracle.save_cache()
    elapsed = time.perf_counter() - t0
    return KernelCostReport(
        gpu=gpu_key,
        gfx_arch=gpu["gfx_arch"],
        mode=m,
        microarch_mode=ma_mode if m == "cycle" else "none",
        records=records,
        sim_calls=getattr(oracle, "sim_calls", 0),
        cache_hits=getattr(oracle, "cache_hits", 0),
        elapsed_s=round(elapsed, 4),
        manifest_path=mpath,
    )
