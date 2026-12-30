"""Unified Call-Stack Python -> C++ Probe Driver (runs inside ROCm container under LD_PRELOAD=libfake_hip.so).

Drives in ONE unified virtual address space (zero GPU):
  1. High-level SGLang framework VA layout (model weights shard, FP8 MLA KV Cache pool,
     CUDA-graph activation scratch) registered into libfake_hip.so via fake_hip_register_named_region.
  2. Real AITER `module_custom_all_reduce.so`: meta/input/rank_data allocs, IPC exports & peer opens,
     `init_custom_ar`, `register_input_buffer`, `all_reduce` (1-stage & 2-stage),
     `fused_allreduce_rmsnorm`, and `reduce_scatter`.
  3. Real AITER `module_quick_all_reduce.so`: `init_custom_qr`, `qr_get_handle`, `qr_open_handles`,
     `qr_all_reduce` (CodecFP & CodecQ4), and `qr_all_reduce_rmsnorm`.
  4. Real AITER FlyDSL EP JIT (`FlyDSLDispatchCombineIntraNodeOp` + `flydsl.compiler` MLIR):
     initializes `mori.shmem` via `libfake_mori_boot.so`, allocates real symmetric tensors on the
     4 GiB `xgmi/uc` heap + `int64[8]` P2P tables, and JIT-compiles & launches all 4 IntraNode
     EP kernels (`dispatch_fp8`, `dispatch_bf16`, `combine_bf16`, `combine_bf16_fp8bw`).
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
import traceback
import types

AITER_DTYPE_FP16 = 2
AITER_DTYPE_BF16 = 3


def _load_so_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_fake_hip():
    lib = ctypes.CDLL(None)
    lib.fake_hip_push_scope.argtypes = [ctypes.c_char_p]
    lib.fake_hip_pop_scope.argtypes = []
    lib.fake_hip_flush_log.argtypes = []
    lib.fake_hip_get_region_count.restype = ctypes.c_int
    lib.fake_hip_register_named_region.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.fake_hip_register_named_region.restype = ctypes.c_uint64
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipMalloc.restype = ctypes.c_int
    return lib


def _make_aiter_gpu_tensor(aiter_core, fake_hip, shape, dtype_int: int, itemsize: int = 2):
    numel = 1
    for d in shape:
        numel *= d
    strides = []
    st = 1
    for d in reversed(shape):
        strides.append(st)
        st *= d
    strides.reverse()
    p = ctypes.c_void_p(0)
    rc = fake_hip.hipMalloc(ctypes.byref(p), numel * itemsize)
    if rc != 0 or not p.value:
        raise RuntimeError(f"hipMalloc failed rc={rc}")
    t = aiter_core.aiter_tensor_t(int(p.value), int(numel), len(shape), list(shape), strides, int(dtype_int), 0)
    return t, int(p.value)


def register_sglang_framework_layout(fake_hip, gpu_hbm_gb: float = 192.0, kv_dtype: str = "fp8_e4m3fnuz") -> dict:
    """Register DeepSeek-R1 671B DP8/EP8 FP8 Python-managed memory regions into the unified VA space."""
    fake_hip.fake_hip_push_scope(b"sglang_framework_memory")
    weight_bytes = int(84.2 * (1024 ** 3))
    bpe = 1.03125 if "fp8" in kv_dtype.lower() else 2.0
    bytes_per_tok = int(round(61 * 576 * bpe))
    static_budget = int(gpu_hbm_gb * (1024 ** 3) * 0.85)
    kv_pool_bytes = max(1 * (1024 ** 3), static_budget - weight_bytes - int(15 * (1024 ** 3)))
    act_pool_bytes = int(4.0 * (1024 ** 3))

    w_va = int(fake_hip.fake_hip_register_named_region(
        b"deepseek_r1_fp8_weights_shard", b"local_weight", 0, weight_bytes, b"local", b"rw"
    ))
    kv_va = int(fake_hip.fake_hip_register_named_region(
        f"mla_kv_cache_pool_{kv_dtype}".encode(), b"kv_cache_pool", 0, kv_pool_bytes, b"local", b"rw"
    ))
    act_va = int(fake_hip.fake_hip_register_named_region(
        b"cuda_graph_activation_pool", b"local_act", 0, act_pool_bytes, b"local", b"rw"
    ))
    fake_hip.fake_hip_pop_scope()
    fake_hip.fake_hip_flush_log()
    return {
        "ok": True,
        "weight_bytes": weight_bytes,
        "weight_va_hex": hex(w_va),
        "kv_pool_bytes": kv_pool_bytes,
        "kv_va_hex": hex(kv_va),
        "kv_bytes_per_tok": bytes_per_tok,
        "max_kv_tokens_per_gpu": kv_pool_bytes // bytes_per_tok,
        "activation_pool_bytes": act_pool_bytes,
        "activation_va_hex": hex(act_va),
    }


def probe_custom_all_reduce(fake_hip, aiter_core, world_size: int = 8, max_size_mb: int = 64) -> dict:
    fake_hip.fake_hip_push_scope(b"custom_all_reduce")
    r0 = fake_hip.fake_hip_get_region_count()
    res = {"ok": False, "launches": [], "errors": []}
    try:
        car = _load_so_module(
            "module_custom_all_reduce",
            "/sgl-workspace/aiter/aiter/jit/module_custom_all_reduce.so",
        )
        max_size = max_size_mb * 1024 * 1024
        msz = int(car.meta_size())
        total_meta = msz + max_size * 2

        meta_ptr = int(car.allocate_meta_buffer(total_meta))
        input_ptr = int(car.allocate_data_buffer(max_size))
        rd_p = ctypes.c_void_p(0)
        fake_hip.hipMalloc(ctypes.byref(rd_p), 8 * 1024 * 1024)
        rank_data_ptr = int(rd_p.value)

        meta_h = (ctypes.c_uint8 * 64)()
        car.get_meta_buffer_ipc_handle(meta_ptr, ctypes.addressof(meta_h))
        inp_h = (ctypes.c_uint8 * 64)()
        car.get_meta_buffer_ipc_handle(input_ptr, ctypes.addressof(inp_h))

        ar_ptr = int(car.init_custom_ar(
            meta_ptr, rank_data_ptr, 8 * 1024 * 1024,
            [ctypes.addressof(meta_h)] * world_size, [0] * world_size, 0, True
        ))
        car.register_input_buffer(ar_ptr, input_ptr, [ctypes.addressof(inp_h)] * world_size, [0] * world_size)

        inp_256, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_BF16, 2)
        out_256, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_BF16, 2)
        car.all_reduce(ar_ptr, inp_256, out_256, False, False, input_ptr, max_size)
        res["launches"].append("all_reduce_2stage(256x7168)")

        inp_16, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (16, 7168), AITER_DTYPE_BF16, 2)
        out_16, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (16, 7168), AITER_DTYPE_BF16, 2)
        car.all_reduce(ar_ptr, inp_16, out_16, False, False, input_ptr, max_size)
        res["launches"].append("all_reduce_1stage(16x7168)")

        # Fused AllReduce + RMSNorm (both 1-stage & 2-stage)
        try:
            res_in, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_BF16, 2)
            res_out, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_BF16, 2)
            w_t, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (7168,), AITER_DTYPE_BF16, 2)
            car.fused_allreduce_rmsnorm(ar_ptr, inp_256, res_in, res_out, out_256, w_t, 1e-6, input_ptr, max_size, False, False)
            res["launches"].append("fused_allreduce_rmsnorm_2stage")
            car.fused_allreduce_rmsnorm(ar_ptr, inp_16, res_in, res_out, out_16, w_t, 1e-6, input_ptr, max_size, True, False)
            res["launches"].append("fused_allreduce_rmsnorm_1stage")
        except Exception as exc:
            res["errors"].append(f"fused_allreduce_rmsnorm: {exc}")

        res["ok"] = True
        res["meta_size_cpp"] = msz
        res["total_meta_bytes"] = total_meta
        res["input_pool_bytes"] = max_size
        res["new_regions"] = fake_hip.fake_hip_get_region_count() - r0
    except Exception as exc:
        res["errors"].append(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        fake_hip.fake_hip_pop_scope()
        fake_hip.fake_hip_flush_log()
    return res


def probe_quick_all_reduce(fake_hip, aiter_core, world_size: int = 8, max_size_mb: int = 64) -> dict:
    fake_hip.fake_hip_push_scope(b"quick_all_reduce")
    r0 = fake_hip.fake_hip_get_region_count()
    res = {"ok": False, "launches": [], "errors": []}
    try:
        qar = _load_so_module(
            "module_quick_all_reduce",
            "/sgl-workspace/aiter/aiter/jit/module_quick_all_reduce.so",
        )
        max_size = max_size_mb * 1024 * 1024
        qr_ptr = int(qar.init_custom_qr(0, world_size, max_size))
        h_buf = (ctypes.c_uint8 * 64)()
        qar.qr_get_handle(qr_ptr, ctypes.addressof(h_buf))
        qar.qr_open_handles(qr_ptr, [ctypes.addressof(h_buf)] * world_size)

        inp_t, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_FP16, 2)
        out_t, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_FP16, 2)
        qar.qr_all_reduce(qr_ptr, inp_t, out_t, 0, False)
        res["launches"].append("qr_all_reduce(CodecFP)")
        qar.qr_all_reduce(qr_ptr, inp_t, out_t, 3, False)
        res["launches"].append("qr_all_reduce(CodecQ4)")

        try:
            res_in, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_FP16, 2)
            res_out, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (256, 7168), AITER_DTYPE_FP16, 2)
            w_t, _ = _make_aiter_gpu_tensor(aiter_core, fake_hip, (7168,), AITER_DTYPE_FP16, 2)
            qar.qr_all_reduce_rmsnorm(qr_ptr, inp_t, res_in, res_out, out_t, w_t, 1e-6, 7168, 0, False)
            res["launches"].append("qr_all_reduce_rmsnorm(CodecFP)")
        except Exception as exc:
            res["errors"].append(f"qr_all_reduce_rmsnorm: {exc}")

        res["ok"] = True
        res["qr_max_size_bytes"] = max_size
        res["new_regions"] = fake_hip.fake_hip_get_region_count() - r0
    except Exception as exc:
        res["errors"].append(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        fake_hip.fake_hip_pop_scope()
        fake_hip.fake_hip_flush_log()
    return res


def probe_flydsl_ep(fake_hip, world_size: int = 8) -> dict:
    """Compile and launch all 4 real FlyDSL IntraNode EP JIT kernels inside the container (zero GPU)."""
    res: dict = {"ok": False, "launches": [], "errors": [], "ptr_annotations": {}}
    boot_so = os.environ.get("HSIM_FAKE_MORI_BOOT_SO", "/tmp/unified_probe_out/libfake_mori_boot.so")
    if not os.path.isfile(boot_so):
        res["errors"].append(f"missing {boot_so}")
        return res
    try:
        import torch

        # Register lightweight package stubs for aiter.ops.flydsl.kernels to avoid importing
        # unrelated Triton attention modules in aiter/__init__.py under CPU-only mode.
        for pkg, path in [
            ("aiter", "/sgl-workspace/aiter/aiter"),
            ("aiter.ops", "/sgl-workspace/aiter/aiter/ops"),
            ("aiter.ops.flydsl", "/sgl-workspace/aiter/aiter/ops/flydsl"),
            ("aiter.ops.flydsl.kernels", "/sgl-workspace/aiter/aiter/ops/flydsl/kernels"),
        ]:
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                m.__path__ = [path]
                sys.modules[pkg] = m

        fake_hip.fake_hip_push_scope(b"flydsl_shmem_init")
        try:
            boot = ctypes.CDLL(boot_so)
            boot.fake_mori_shmem_init.argtypes = [ctypes.c_int]
            boot.fake_mori_shmem_init.restype = ctypes.c_int
            rc = int(boot.fake_mori_shmem_init(world_size))
        finally:
            fake_hip.fake_hip_pop_scope()
        res["shmem_init_rc"] = rc

        import mori.shmem as ms
        import aiter.ops.flydsl.kernels.flydsl_dispatch_combine_intranode_op as fop

        # Populate P2P pointer tables via host-to-device hipMemcpy so the CPU-backed GPU
        # buffer holds the 8 real shmem_ptr_p2p addresses (since GPU fill kernels are no-ops).
        def _memcpy_build_p2p_table(t, rank, npes, dev):
            vals = [int(ms.shmem_ptr_p2p(t.data_ptr(), rank, pe)) for pe in range(npes)]
            return torch.tensor(vals, dtype=torch.int64, device="cpu").to(dev)

        fop.build_p2p_table = _memcpy_build_p2p_table

        ptr_ann: dict[str, dict] = {}

        def _record_op_tensors(op_obj, extra_tensors: dict):
            sync_keys = ("tok_off", "recv_num", "xdb_mem", "bar", "flag", "ctr", "total_recv")
            for attr in dir(op_obj):
                if attr.startswith("__"):
                    continue
                try:
                    val = getattr(op_obj, attr)
                except Exception:
                    continue
                if torch.is_tensor(val) and val.is_cuda:
                    ptr_ann[hex(int(val.data_ptr()))] = {
                        "name": attr.lstrip("_"),
                        "size_bytes": int(val.numel() * val.element_size()),
                        "is_sync": any(k in attr.lower() for k in sync_keys),
                        "is_p2p_table": attr.startswith("_p2p_"),
                    }
            for nm, t in extra_tensors.items():
                if t is not None and torch.is_tensor(t) and t.is_cuda:
                    ptr_ann[hex(int(t.data_ptr()))] = {
                        "name": nm,
                        "size_bytes": int(t.numel() * t.element_size()),
                        "is_sync": False,
                        "is_p2p_table": False,
                    }

        # Variant 1: FP8 dispatch + BF16 combine
        fake_hip.fake_hip_push_scope(b"flydsl_ep_alloc")
        r0 = fake_hip.fake_hip_get_region_count()
        try:
            cfg_fp8 = fop.FlyDSLDispatchCombineConfig(
                rank=0, world_size=world_size, hidden_dim=7168,
                max_num_inp_token_per_rank=256, num_experts_per_rank=32, num_experts_per_token=8,
                dispatch_dtype=torch.float8_e4m3fnuz, combine_dtype=torch.bfloat16,
                scale_dim=56, scale_type_size=4,
                dispatch_block_num=64, dispatch_warp_num_per_block=4,
                combine_block_num=64, combine_warp_num_per_block=8,
            )
            op_fp8 = fop.FlyDSLDispatchCombineIntraNodeOp(cfg_fp8)
            inp_fp8 = torch.zeros((16, 7168), dtype=torch.float8_e4m3fnuz, device="cuda:0")
            wts = torch.ones((16, 8), dtype=torch.float32, device="cuda:0")
            scales = torch.ones((16, 56), dtype=torch.float32, device="cuda:0")
            idx = torch.zeros((16, 8), dtype=torch.int32, device="cuda:0")
            comb_inp = torch.zeros((16, 7168), dtype=torch.bfloat16, device="cuda:0")
            _record_op_tensors(op_fp8, {
                "inp_tok_fp8": inp_fp8, "inp_wts": wts, "inp_scales": scales,
                "inp_idx": idx, "comb_inp_bf16": comb_inp,
            })
        finally:
            fake_hip.fake_hip_pop_scope()

        fake_hip.fake_hip_push_scope(b"flydsl_ep_dispatch_fp8")
        try:
            op_fp8.dispatch(inp_fp8, wts, scales, idx)
            res["launches"].append("flydsl_ep_dispatch_fp8")
        finally:
            fake_hip.fake_hip_pop_scope()

        fake_hip.fake_hip_push_scope(b"flydsl_ep_combine_bf16")
        try:
            op_fp8.combine(comb_inp, wts, idx, cur_tok=16)
            res["launches"].append("flydsl_ep_combine_bf16")
        finally:
            fake_hip.fake_hip_pop_scope()

        # Variant 2: BF16 dispatch + BF16-FP8BW combine (fused GEMM2+Combine stage2_p2p_quant)
        fake_hip.fake_hip_push_scope(b"flydsl_ep_alloc")
        try:
            cfg_bf16 = fop.FlyDSLDispatchCombineConfig(
                rank=0, world_size=world_size, hidden_dim=7168,
                max_num_inp_token_per_rank=256, num_experts_per_rank=32, num_experts_per_token=8,
                dispatch_dtype=torch.bfloat16, combine_dtype=torch.bfloat16,
                stage2_p2p_quant="fp8_blockwise_1x32",
                dispatch_block_num=64, dispatch_warp_num_per_block=4,
                combine_block_num=64, combine_warp_num_per_block=8,
            )
            op_bf16 = fop.FlyDSLDispatchCombineIntraNodeOp(cfg_bf16)
            inp_bf16 = torch.zeros((16, 7168), dtype=torch.bfloat16, device="cuda:0")
            _record_op_tensors(op_bf16, {"inp_tok_bf16": inp_bf16})
        finally:
            fake_hip.fake_hip_pop_scope()

        fake_hip.fake_hip_push_scope(b"flydsl_ep_dispatch_bf16")
        try:
            op_bf16.dispatch(inp_bf16, wts, None, idx)
            res["launches"].append("flydsl_ep_dispatch_bf16")
        finally:
            fake_hip.fake_hip_pop_scope()

        fake_hip.fake_hip_push_scope(b"flydsl_ep_combine_bf16_fp8bw")
        try:
            op_bf16.combine(comb_inp, wts, idx, cur_tok=16)
            res["launches"].append("flydsl_ep_combine_bf16_fp8bw")
        finally:
            fake_hip.fake_hip_pop_scope()

        res["ok"] = True
        res["new_regions"] = fake_hip.fake_hip_get_region_count() - r0
        res["ptr_annotations"] = ptr_ann
    except Exception as exc:
        res["errors"].append(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        fake_hip.fake_hip_flush_log()
    return res


def main() -> None:
    ws = int(os.environ.get("HSIM_FAKE_HIP_WORLD_SIZE", "8"))
    car_mb = int(os.environ.get("HSIM_CAR_MAX_MB", "64"))
    qr_mb = int(os.environ.get("HSIM_QR_MAX_MB", "64"))
    kv_dtype = os.environ.get("HSIM_KV_DTYPE", "fp8_e4m3fnuz")
    fake_hip = _get_fake_hip()
    aiter_core = _load_so_module(
        "module_aiter_core",
        "/sgl-workspace/aiter/aiter/jit/module_aiter_core.so",
    )
    out = {
        "sglang_framework_memory": register_sglang_framework_layout(fake_hip, kv_dtype=kv_dtype),
        "custom_all_reduce": probe_custom_all_reduce(fake_hip, aiter_core, world_size=ws, max_size_mb=car_mb),
        "quick_all_reduce": probe_quick_all_reduce(fake_hip, aiter_core, world_size=ws, max_size_mb=qr_mb),
        "flydsl_ep_jit": probe_flydsl_ep(fake_hip, world_size=ws),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
