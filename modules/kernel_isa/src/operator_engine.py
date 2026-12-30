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
from .op_catalog import (
    infer_role,
    normalize_precision,
    resolve_operator_backend,
    resolve_tag_role,
)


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
    io_mode: str = "scalar",
    io_algo: str = "auto",
    enable_cosim: bool = False,
    fabric_topology: bool = False,
    system_topology: Any = None,
    arch_override_json: str = "",
    addrstream_path: str = "",
    all_loops: bool = False,
    strict_layer_trace: bool = False,
    lockstep_layer: bool = False,
    lockstep_gpus: int = 0,
    lockstep_scope: str = "decode",
    lockstep_layers: str = "representative",
    lockstep_addr_trace: str = "",
    lockstep_full_grid: bool = False,
    lockstep_precision: str = "",
    lockstep_megamoe_fused: str = "auto",
    lockstep_out_dir: str = "",
    lockstep_model_spec: Optional[Dict[str, Any]] = None,
    lockstep_comm_policy: Optional[Dict[str, Any]] = None,
    lockstep_comm_hints: Optional[Dict[str, Any]] = None,
    kernel_lock: Any = None,
    persistent_cache: Any = None,
):
    """Instantiate Layer 2 OperatorOracle in either `cycle` or `fast` mode."""
    m = validate_mode(mode, "kernel_isa")
    ma_mode = validate_mode(microarch_mode, "microarch")
    if m == "fast":
        return CalibratedAnalyticCache(
            cal_params=fast_cal_params,
            cal_file=cal_file,
            io_mode=io_mode,
            io_algo=io_algo,
            enable_cosim=enable_cosim,
            fabric_topology=fabric_topology,
            system_topology=system_topology,
            arch_override_json=arch_override_json,
            addrstream_path=addrstream_path,
            strict_layer_trace=bool(strict_layer_trace),
            lockstep_layer=bool(lockstep_layer),
            lockstep_gpus=int(lockstep_gpus or 0),
            lockstep_scope=str(lockstep_scope or "decode"),
            lockstep_layers=str(lockstep_layers or "representative"),
            lockstep_addr_trace=str(lockstep_addr_trace or ""),
            lockstep_full_grid=bool(lockstep_full_grid),
            lockstep_precision=str(lockstep_precision or ""),
            lockstep_megamoe_fused=str(lockstep_megamoe_fused or "auto"),
            lockstep_out_dir=str(lockstep_out_dir or ""),
            lockstep_model_spec=lockstep_model_spec,
            lockstep_fidelity="cycle" if ma_mode == "cycle" else "fast",
            lockstep_comm_policy=lockstep_comm_policy,
            lockstep_comm_hints=lockstep_comm_hints,
            kernel_lock=kernel_lock,
        )
    return KernelSimCache(
        bin_path=bin_path,
        backend=backend,
        threads=threads,
        workers=workers,
        fidelity=ma_mode,
        cache_json=cache_json,
        cal_file=cal_file,
        no_cal=no_cal,
        fabric_topology=fabric_topology,
        io_mode=io_mode,
        io_algo=io_algo,
        enable_cosim=enable_cosim,
        system_topology=system_topology,
        arch_override_json=arch_override_json,
        addrstream_path=addrstream_path,
        all_loops=bool(all_loops),
        strict_layer_trace=bool(strict_layer_trace),
        lockstep_layer=bool(lockstep_layer),
        lockstep_gpus=int(lockstep_gpus or 0),
        lockstep_scope=str(lockstep_scope or "decode"),
        lockstep_layers=str(lockstep_layers or "representative"),
        lockstep_addr_trace=str(lockstep_addr_trace or ""),
        lockstep_full_grid=bool(lockstep_full_grid),
        lockstep_precision=str(lockstep_precision or ""),
        lockstep_megamoe_fused=str(lockstep_megamoe_fused or "auto"),
        lockstep_out_dir=str(lockstep_out_dir or ""),
        lockstep_model_spec=lockstep_model_spec,
        lockstep_comm_policy=lockstep_comm_policy,
        lockstep_comm_hints=lockstep_comm_hints,
        kernel_lock=kernel_lock,
        persistent_cache=persistent_cache,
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


def extended_operator_benchmark_spec(gpu: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Extended 9-operator benchmark suite covering the L1/L2 operator supply chain:
    activations, norms, RoPE, paged KV cache, quant/dequant, DSA indexer, sampling,
    MoE align/permute, and embedding gather (use suite='full' to combine with the default 7-op suite).
    """
    return [
        {"name": "activation_swiglu_bf16", "op_type": "activation", "M": 512, "H": 7168, "kind": "swiglu", "precision": "bf16"},
        {"name": "norm_rmsnorm_bf16", "op_type": "norm", "M": 512, "H": 7168, "kind": "rmsnorm", "precision": "bf16"},
        {"name": "rope_qk_bf16", "op_type": "rope", "tokens": 512, "n_heads": 128, "head_dim": 128, "precision": "bf16"},
        {"name": "kv_cache_append_paged", "op_type": "kv_cache", "seqs": 16, "q_len": 1, "kv_heads": 8, "head_dim": 128, "kv_len": 4096, "kv_bpe": 2.0, "mode": "append"},
        {"name": "quant_fp8_blockwise", "op_type": "quant", "M": 512, "K": 7168, "in_precision": "bf16", "out_precision": "fp8", "scheme": "blockwise"},
        {"name": "dsa_indexer_fp8", "op_type": "dsa_indexer", "M": 256, "H": 7168, "indexer_dim": 128, "kv_len": 4096, "topk": 2048, "precision": "fp8"},
        {"name": "sampling_top_p", "op_type": "sampling", "M": 16, "vocab": 129280, "kind": "top_p", "precision": "fp32"},
        {"name": "moe_align_bf16", "op_type": "moe_align", "M": 512, "topk": 8, "H": 7168, "precision": "bf16"},
        {"name": "embedding_gather_bf16", "op_type": "embedding", "tokens": 512, "vocab": 129280, "H": 7168, "precision": "bf16"},
    ]


def _resolve_spec_backend(spec: Dict[str, Any], gpu: Dict[str, Any], profile: Optional[Dict[str, Any]],
                          operator_backend: str = "", catalog_path: str = "") -> Dict[str, Any]:
    op_type = str(spec.get("op_type", "")).lower()
    if op_type == "gemm":
        prec = spec.get("precision", "fp8")
    elif op_type in ("fmoe", "fmoe_s2"):
        prec = spec.get("precision", "fp8")
    elif op_type in ("mla_decode", "mla_attn"):
        prec = spec.get("precision", "fp8")
    elif op_type == "glue":
        prec = spec.get("precision", "bf16")
    else:
        prec = spec.get("precision") or spec.get("in_precision") or "bf16"
    role = str(spec.get("role") or spec.get("co_role") or "").strip()
    if not role:
        if op_type == "glue":
            role, _ = resolve_tag_role(spec.get("tag", spec.get("name", "")))
        else:
            role = infer_role(op_type, normalize_precision(prec, "bf16"), spec)
    return resolve_operator_backend(
        role or op_type,
        arch=gpu["gfx_arch"],
        precision=normalize_precision(prec, "bf16"),
        profile=profile,
        backend=spec.get("backend") or operator_backend,
        params=spec,
        catalog_path=catalog_path,
    )


def _backend_metadata(res: Dict[str, Any]) -> Dict[str, Any]:
    if not res:
        return {}
    return {
        "selected_backend": res.get("backend", ""),
        "backend": res.get("backend", ""),
        "backend_role": res.get("role", ""),
        "provider": res.get("provider", ""),
        "plugin": res.get("plugin", ""),
        "kernel": res.get("kernel_name", ""),
        "via_atom": bool(res.get("via_atom", False)),
        "selected_by": res.get("selected_by", ""),
        "fallback_used": bool(res.get("fallback_used", False)),
        "fallback_chain": list(res.get("fallback_chain") or []),
        "supported": bool(res.get("supported", False)),
    }


def evaluate_operator_suite(
    gpu_key: str = "mi300x",
    mode: str = "fast",
    microarch_mode: str = "fast",
    ops: Optional[List[Dict[str, Any]]] = None,
    manifest_path: str = "",
    oracle=None,
    suite: str = "default",
    operator_backend: str = "",
    profile: Optional[Dict[str, Any]] = None,
    catalog_path: str = "",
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

    suite_low = str(suite).lower()
    if ops is not None:
        op_list = ops
    elif suite_low == "full":
        op_list = default_operator_benchmark_spec(gpu) + extended_operator_benchmark_spec(gpu)
    elif suite_low in ("extended", "catalog"):
        op_list = extended_operator_benchmark_spec(gpu)
    else:
        op_list = default_operator_benchmark_spec(gpu)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    arch = gpu["single_arch"]
    multi_arch = gpu["multi_arch"]
    cus = int(gpu["cus"])
    BM, BN, BK = gpu["gemm_tile"]

    wf_size = 32 if str(gpu.get("gfx_arch", "")).lower().startswith(("sm_", "h100", "h200", "b200")) else 64

    def _mk_standalone_geom(gx: int, gy: int, gz: int, bx: int = 256, by: int = 1, bz: int = 1,
                            tile: Optional[List[int]] = None, smem: int = 32768) -> Dict[str, Any]:
        gx_i, gy_i, gz_i = max(1, int(gx)), max(1, int(gy)), max(1, int(gz))
        bx_i, by_i, bz_i = max(1, int(bx)), max(1, int(by)), max(1, int(bz))
        tpb = bx_i * by_i * bz_i
        tblocks = gx_i * gy_i * gz_i
        out: Dict[str, Any] = {
            "grid": [gx_i, gy_i, gz_i],
            "block": [bx_i, by_i, bz_i],
            "threads_per_block": tpb,
            "total_blocks": tblocks,
            "total_threads": tblocks * tpb,
            "wavefront_size": wf_size,
            "waves_per_block": max(1, math.ceil(tpb / float(wf_size))),
            "shared_mem_bytes": int(smem),
            "source": "l2_standalone_fallback",
        }
        if tile:
            out["tile"] = tile
        return out

    for spec in op_list:
        op_type = spec["op_type"]
        name = spec["name"]
        co_name = ""
        cycles = 0
        res_backend = _resolve_spec_backend(spec, gpu, profile, operator_backend=operator_backend, catalog_path=catalog_path)
        eff_backend = res_backend.get("backend", "") if res_backend.get("supported") else ""
        b_meta = {"backend": eff_backend} if eff_backend else {}
        l3_geom = spec.get("launch_geometry") if isinstance(spec.get("launch_geometry"), dict) else None
        op_launch_geom: Optional[Dict[str, Any]] = dict(l3_geom) if l3_geom else None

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
            _explicit_b = bool(spec.get("backend") or operator_backend or profile)
            if _explicit_b and res_backend.get("tile") and not spec.get("tile"):
                try:
                    g_bm, g_bn, g_bk = (int(res_backend["tile"][0]), int(res_backend["tile"][1]), int(res_backend["tile"][2]))
                except (TypeError, ValueError, IndexError):
                    pass
            m_tiles = max(1, math.ceil(M / g_bm))
            n_tiles = max(1, math.ceil(N / g_bn))
            ctas = m_tiles * n_tiles
            k_iters = max(1, math.ceil(K / g_bk))
            waves = int(op_launch_geom.get("waves_per_block", 4)) if op_launch_geom else 4
            if op_launch_geom is None:
                op_launch_geom = _mk_standalone_geom(m_tiles, n_tiles, 1, bx=256, tile=[g_bm, g_bn, g_bk], smem=65536 if prec in ("fp8", "fp4") else 32768)
            res = oracle.run_real_co(
                arch, co_name, ctas, waves, k_iters, scale_ctas_cap=cus,
                sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1),
                op_meta={
                    "op_type": "gemm", "B_heads": 1, "M": M, "N": N, "K": K,
                    "tile_bm": g_bm, "tile_bn": g_bn, "precision": prec, **b_meta,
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
            if op_launch_geom is None:
                op_launch_geom = _mk_standalone_geom(seqs * q_tile_mult, head_grps, splits, bx=256, tile=[16, 64, 512], smem=32768)
            us = float(oracle.run_mla_stage1_stage2_persistent(
                arch, co_name, ctas, 4, kv_iters, reduce_bytes, cus=cus,
                grid_dim=(seqs * q_tile_mult, head_grps, splits),
                op_meta={
                    "op_type": "mla_decode", "seqs": seqs, "q_len": q_len,
                    "heads_local": n_heads, "head_groups": head_grps,
                    "kv_len": kv_len, "kv_lora": 512, "qk_rope": 64, "kv_bpe": 1.0, "precision": "fp8",
                    **b_meta,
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
            if op_launch_geom is None:
                op_launch_geom = _mk_standalone_geom(active_exp * m_tiles, n_tiles, 1, bx=256, tile=[fbm, fbn, fbk], smem=65536)
            res = oracle.run_real_co(
                arch, co_name, ctas, 4, k_iters, scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles, active_exp, 1),
                op_meta={
                    "op_type": "fmoe", "stage": 1, "active_exp": active_exp,
                    "eff_tok_per_exp": max(1, m_tiles * fbm), "moe_inter_local": n_local,
                    "H": K, "tile_bm": fbm, "precision": prec, **b_meta,
                },
            )
            us = float(res["us"])
            cycles = int(res.get("cycles", 0))
        elif op_type == "glue":
            nbytes = int(spec.get("nbytes", 65536))
            vpl = int(spec.get("valu_per_line", 4))
            glue_backend = eff_backend if (spec.get("backend") or operator_backend or profile) else ""
            if op_launch_geom is None:
                op_launch_geom = _mk_standalone_geom(max(1, math.ceil(nbytes / 8192.0)), 1, 1, bx=256, smem=8192)
            try:
                us = float(oracle.run_glue_stream(
                    arch, nbytes, valu_per_line=vpl, cus=cus, tag=name,
                    backend=glue_backend,
                    op_meta={"precision": str(spec.get("precision", "bf16"))},
                ))
            except TypeError:
                us = float(oracle.run_glue_stream(arch, nbytes, valu_per_line=vpl, cus=cus, tag=name))
        elif op_type in ("allreduce", "alltoall"):
            nbytes = int(spec.get("nbytes", 1048576))
            ng = int(gpu.get("num_gpus", 8))
            if op_launch_geom is None:
                op_launch_geom = _mk_standalone_geom(min(64, max(8, ng * 4)), 1, 1, bx=256, smem=16384)
            us = float(oracle.run_xgmi_comm(multi_arch, nbytes, mode=op_type, num_gpus=ng))
        else:
            # Catalog/JIT/glue-style operators (activation, norm, rope, kv_cache, quant,
            # dequant, dsa_indexer, sampling, moe_align, embedding, attention variants...)
            if op_launch_geom is None:
                m_est = int(spec.get("M") or spec.get("tokens") or spec.get("seqs") or 64)
                op_launch_geom = _mk_standalone_geom(max(1, m_est), 1, 1, bx=256, smem=8192)
            if hasattr(oracle, "run_operator"):
                try:
                    res_op = oracle.run_operator(
                        arch, op_type, params=spec, backend=eff_backend, cus=cus, catalog_path=catalog_path,
                    )
                except TypeError:
                    res_op = oracle.run_operator(arch, op_type, params=spec, backend=eff_backend, cus=cus)
                us = float(res_op.get("us", 0.0))
                cycles = int(res_op.get("cycles", 0))
            else:
                raise ValueError(f"Unsupported op_type {op_type!r} in operator suite")

        rec_meta = _backend_metadata(res_backend)
        if op_launch_geom is not None:
            rec_meta["launch_geometry"] = op_launch_geom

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
            metadata=rec_meta,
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


def evaluate_extended_operator_suite(
    gpu_key: str = "mi300x",
    mode: str = "fast",
    microarch_mode: str = "fast",
    **kwargs,
) -> KernelCostReport:
    """Evaluate the extended catalog operator suite (activations/norm/RoPE/KV/quant/indexer/sampling/...)."""
    return evaluate_operator_suite(
        gpu_key=gpu_key,
        mode=mode,
        microarch_mode=microarch_mode,
        suite="extended",
        **kwargs,
    )
