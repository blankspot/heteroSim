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
    lib.fake_hip_tag_tensor_range.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.fake_hip_clear_tensor_tags.argtypes = []
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipMalloc.restype = ctypes.c_int
    return lib


def _tag_torch_tensor(fake_hip, t, role: str, name: str, domain: str = "local", mtype: str = "rw"):
    """Register fine-grained semantic tensor range inside libfake_hip.so (overrides PyTorch slab)."""
    if t is not None and hasattr(t, "data_ptr"):
        sz = max(64, int(t.numel() * t.element_size()))
        fake_hip.fake_hip_tag_tensor_range(
            int(t.data_ptr()), sz,
            role.encode(), name.encode(), domain.encode(), mtype.encode(),
        )
    return t


def _make_aiter_gpu_tensor(aiter_core, fake_hip, shape, dtype_int: int, itemsize: int = 2,
                           role: str = "", name: str = "", domain: str = "local", mtype: str = "rw"):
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
    rc = fake_hip.hipMalloc(ctypes.byref(p), max(64, numel * itemsize))
    if rc != 0 or not p.value:
        raise RuntimeError(f"hipMalloc failed rc={rc}")
    if role:
        fake_hip.fake_hip_tag_tensor_range(
            int(p.value), max(64, numel * itemsize),
            role.encode(), (name or role).encode(), domain.encode(), mtype.encode(),
        )
    t = aiter_core.aiter_tensor_t(int(p.value), int(numel), len(shape), list(shape), strides, int(dtype_int), 0)
    return t, int(p.value)


def register_sglang_framework_layout(fake_hip, gpu_hbm_gb: float = 192.0, kv_dtype: str = "fp8_e4m3fnuz") -> dict:
    """Register DeepSeek-R1 671B DP8/EP8 FP8 Python-managed memory regions into the unified VA space."""
    fake_hip.fake_hip_push_scope(b"sglang_framework_memory")
    dense_weight_bytes = int(16.2 * (1024 ** 3))
    moe_w_bytes = int(68.0 * (1024 ** 3))
    weight_bytes = dense_weight_bytes + moe_w_bytes
    bpe = 1.03125 if "fp8" in kv_dtype.lower() else 2.0
    bytes_per_tok = int(round(61 * 576 * bpe))
    static_budget = int(gpu_hbm_gb * (1024 ** 3) * 0.85)
    kv_pool_bytes = max(1 * (1024 ** 3), static_budget - weight_bytes - int(15 * (1024 ** 3)))
    act_pool_bytes = int(4.0 * (1024 ** 3))

    w_va = int(fake_hip.fake_hip_register_named_region(
        b"deepseek_r1_fp8_dense_weights_shard", b"local_weight", 0, dense_weight_bytes, b"local", b"rw"
    ))
    moe_w_va = int(fake_hip.fake_hip_register_named_region(
        b"deepseek_r1_fp8_moe_expert_weights_shard", b"moe_weight", 0, moe_w_bytes, b"local", b"rw"
    ))
    kv_va = int(fake_hip.fake_hip_register_named_region(
        f"mla_kv_cache_pool_{kv_dtype}".encode(), b"kv_cache", 0, kv_pool_bytes, b"local", b"rw"
    ))
    act_va = int(fake_hip.fake_hip_register_named_region(
        b"cuda_graph_activation_pool", b"local_act", 0, act_pool_bytes, b"local", b"rw"
    ))
    meta_bytes = int(512 * 1024 * 1024)
    meta_va = int(fake_hip.fake_hip_register_named_region(
        b"scales_page_table_routing_meta_pool", b"meta_scale", 0, meta_bytes, b"local", b"cc"
    ))
    fake_hip.fake_hip_pop_scope()
    fake_hip.fake_hip_flush_log()
    return {
        "ok": True,
        "weight_bytes": weight_bytes,
        "weight_va_hex": hex(w_va),
        "moe_weight_bytes": moe_w_bytes,
        "moe_weight_va_hex": hex(moe_w_va),
        "kv_pool_bytes": kv_pool_bytes,
        "kv_va_hex": hex(kv_va),
        "kv_bytes_per_tok": bytes_per_tok,
        "max_kv_tokens_per_gpu": kv_pool_bytes // bytes_per_tok,
        "activation_pool_bytes": act_pool_bytes,
        "activation_va_hex": hex(act_va),
        "meta_scale_bytes": meta_bytes,
        "meta_scale_va_hex": hex(meta_va),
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


def probe_compute_operators(fake_hip, aiter_core) -> dict:
    """Exercise real AITER compute .so modules + multi-stream CUDA events (0 GPU, fine-grained tensor tags).

    Produces authoritative T1_callstack_va kernarg provenance covering all local memory classes:
      `local_act`, `local_weight`, `moe_weight`, `kv_cache`, `meta_scale`
    plus real runtime `stream_create`, `event_record`, and `stream_wait_event` edges across
    `main`, `comm`, and `alt_shared` streams.
    """
    res: dict = {"ok": False, "launches": [], "errors": [], "streams_recorded": []}
    try:
        import torch

        # Build torch.dtype -> aiter_dtype integer map directly from aiter/utility/aiter_types.py
        dtype_map: dict = {}
        try:
            spec_dt = importlib.util.spec_from_file_location(
                "aiter_types_local",
                "/sgl-workspace/aiter/aiter/utility/aiter_types.py",
            )
            mod_dt = importlib.util.module_from_spec(spec_dt)
            spec_dt.loader.exec_module(mod_dt)
            ad = getattr(mod_dt, "aiter_dtypes", {}) or {}
            dtype_map = {
                torch.float32: int(ad.get("FP32", ad.get("FLOAT32", 0))),
                torch.float16: int(ad.get("FP16", ad.get("FLOAT16", 2))),
                torch.bfloat16: int(ad.get("BF16", ad.get("BFLOAT16", 3))),
                torch.float8_e4m3fnuz: int(ad.get("FP8_E4M3FNUZ", ad.get("FP8", 5))),
                torch.int32: int(ad.get("INT32", ad.get("I32", 8))),
                torch.int64: int(ad.get("INT64", ad.get("I64", 9))),
                torch.uint8: int(ad.get("UINT8", ad.get("U8", 6))),
                torch.int8: int(ad.get("INT8", ad.get("I8", 7))),
            }
        except Exception:
            dtype_map = {
                torch.float32: 0,
                torch.float16: 2,
                torch.bfloat16: 3,
                torch.float8_e4m3fnuz: 5,
                torch.int32: 8,
                torch.int64: 9,
            }

        def _t2a(t: torch.Tensor):
            dt_id = dtype_map.get(t.dtype, 3)
            return aiter_core.aiter_tensor_t(
                int(t.data_ptr()), int(t.numel()), int(t.ndim),
                [int(x) for x in t.shape], [int(x) for x in t.stride()],
                int(dt_id), 0,
            )

        def _alloc(shape, dtype, role: str, name: str, mtype: str = "rw"):
            t = torch.empty(shape, dtype=dtype, device="cuda:0")
            _tag_torch_tensor(fake_hip, t, role, name, "local", mtype)
            return t

        def _run_op(scope: str, fn_call):
            fake_hip.fake_hip_push_scope(scope.encode())
            try:
                fn_call()
                res["launches"].append(scope)
            except Exception as exc:
                res["errors"].append(f"{scope}: {type(exc).__name__}: {exc}")
            finally:
                fake_hip.fake_hip_pop_scope()
                fake_hip.fake_hip_flush_log()

        # Real multi-stream topology matching DeepSeek-R1 MoE layer (main / alt_shared / comm)
        fake_hip.fake_hip_push_scope(b"stream_topology_setup")
        s_main = torch.cuda.Stream()
        s_shared = torch.cuda.Stream()
        s_comm = torch.cuda.Stream()
        ev_pre_moe = torch.cuda.Event()
        ev_shared_done = torch.cuda.Event()
        ev_comm_done = torch.cuda.Event()
        res["streams_recorded"] = ["main", "alt_shared", "comm"]
        fake_hip.fake_hip_pop_scope()

        # 1. LayerNorm / RMSNorm (module_norm.so)
        def _op_norm():
            mod = _load_so_module("module_norm", "/sgl-workspace/aiter/aiter/jit/module_norm.so")
            x = _alloc((128, 7168), torch.bfloat16, "local_act", "hidden_in")
            w = _alloc((7168,), torch.bfloat16, "local_weight", "norm_gamma")
            b = _alloc((7168,), torch.bfloat16, "local_weight", "norm_beta")
            res_in = _alloc((128, 7168), torch.bfloat16, "local_act", "residual_in")
            res_out = _alloc((128, 7168), torch.bfloat16, "local_act", "residual_out")
            out = _alloc((128, 7168), torch.bfloat16, "local_act", "norm_out")
            mod.layernorm2d_fwd_with_add(out, x, res_in, res_out, w, b, 1e-6)

        with torch.cuda.stream(s_main):
            _run_op("compute_layernorm_add", _op_norm)

        # 2. DeepGEMM Opus FP8 Blockscale & BF16 GEMM (module_deepgemm_opus.so; 3D [batch, M, K])
        def _op_deepgemm_fp8():
            mod = _load_so_module("module_deepgemm_opus", "/sgl-workspace/aiter/aiter/jit/module_deepgemm_opus.so")
            xq = _alloc((1, 128, 7168), torch.float8_e4m3fnuz, "local_act", "gemm_a_fp8")
            wq = _alloc((1, 2048, 7168), torch.float8_e4m3fnuz, "local_weight", "gemm_w_fp8")
            xs = _alloc((1, 128, 56), torch.float32, "meta_scale", "gemm_x_scale", mtype="cc")
            ws = _alloc((1, 16, 56), torch.float32, "meta_scale", "gemm_w_scale", mtype="cc")
            y = _alloc((1, 128, 2048), torch.bfloat16, "local_act", "gemm_out_bf16")
            mod.opus_gemm(_t2a(xq), _t2a(wq), _t2a(y), None, _t2a(xs), _t2a(ws))

        def _op_deepgemm_bf16():
            mod = _load_so_module("module_deepgemm_opus", "/sgl-workspace/aiter/aiter/jit/module_deepgemm_opus.so")
            xq = _alloc((1, 128, 7168), torch.bfloat16, "local_act", "gemm_a_bf16")
            wq = _alloc((1, 2048, 7168), torch.bfloat16, "local_weight", "gemm_w_bf16")
            y = _alloc((1, 128, 2048), torch.bfloat16, "local_act", "gemm_out_bf16")
            mod.opus_gemm_a16w16_tune(_t2a(xq), _t2a(wq), _t2a(y), None, None, 0)

        with torch.cuda.stream(s_main):
            _run_op("compute_deepgemm_fp8_blockscale", _op_deepgemm_fp8)
            _run_op("compute_deepgemm_bf16", _op_deepgemm_bf16)

        # 3. RoPE + MLA KV Cache Write (module_pos_encoding.so + module_cache.so)
        def _op_rope():
            mod = _load_so_module("module_pos_encoding", "/sgl-workspace/aiter/aiter/jit/module_pos_encoding.so")
            pos = _alloc((128,), torch.int64, "meta_scale", "positions", mtype="cc")
            q = _alloc((128, 16, 64), torch.bfloat16, "local_act", "q_rope")
            k = _alloc((128, 1, 64), torch.bfloat16, "local_act", "k_rope")
            cs = _alloc((4096, 64), torch.bfloat16, "meta_scale", "cos_sin_cache", mtype="cc")
            mod.rotary_embedding_fwd(_t2a(pos), _t2a(q), _t2a(k), 64, _t2a(cs), True)

        def _op_mla_kv_cache():
            mod = _load_so_module("module_cache", "/sgl-workspace/aiter/aiter/jit/module_cache.so")
            kv_c = _alloc((128, 512), torch.bfloat16, "local_act", "kv_c_latent")
            k_pe = _alloc((128, 64), torch.bfloat16, "local_act", "k_pe")
            kv_pool = _alloc((64, 16, 576), torch.bfloat16, "kv_cache", "mla_kv_cache_pool")
            slot_map = _alloc((128,), torch.int64, "meta_scale", "slot_mapping", mtype="cc")
            sc = _alloc((1,), torch.float32, "meta_scale", "kv_scale", mtype="cc")
            mod.concat_and_cache_mla(_t2a(kv_c), _t2a(k_pe), _t2a(kv_pool), _t2a(slot_map), "auto", _t2a(sc))

        with torch.cuda.stream(s_main):
            _run_op("compute_rope_fwd", _op_rope)
            _run_op("compute_concat_and_cache_mla", _op_mla_kv_cache)

        # 4. Attention: FMHA Prefill + MLA Metadata + MLA Reduce
        def _op_fmha():
            mod = _load_so_module("module_fmha_v3_fwd", "/sgl-workspace/aiter/aiter/jit/module_fmha_v3_fwd.so")
            q = _alloc((1, 512, 16, 192), torch.bfloat16, "local_act", "attn_q")
            k = _alloc((1, 512, 16, 192), torch.bfloat16, "kv_cache", "attn_k_cache")
            v = _alloc((1, 512, 16, 128), torch.bfloat16, "kv_cache", "attn_v_cache")
            mod.fmha_v3_fwd(q, k, v, 0.0, 0.088, True, -1, -1, False, False, None, None)

        def _op_mla_reduce():
            mod = _load_so_module("module_mla_reduce", "/sgl-workspace/aiter/aiter/jit/module_mla_reduce.so")
            part_o = _alloc((256, 16, 512), torch.bfloat16, "local_act", "mla_partial_o")
            part_lse = _alloc((256, 16), torch.float32, "meta_scale", "mla_partial_lse", mtype="cc")
            indptr = _alloc((129,), torch.int32, "meta_scale", "mla_reduce_indptr", mtype="cc")
            final_o = _alloc((128, 16, 512), torch.bfloat16, "local_act", "mla_final_o")
            final_lse = _alloc((128, 16), torch.float32, "meta_scale", "mla_final_lse", mtype="cc")
            mod.mla_reduce_v1(_t2a(part_o), _t2a(part_lse), _t2a(indptr), None, _t2a(final_o), _t2a(final_lse))

        with torch.cuda.stream(s_main):
            _run_op("compute_fmha_v3_fwd", _op_fmha)
            _run_op("compute_mla_reduce_v1", _op_mla_reduce)

        # Record fork event on main -> alt_shared & comm streams (real MoE multi-stream concurrency)
        fake_hip.fake_hip_push_scope(b"moe_multistream_fork")
        ev_pre_moe.record(s_main)
        s_shared.wait_event(ev_pre_moe)
        s_comm.wait_event(ev_pre_moe)
        fake_hip.fake_hip_pop_scope()

        # 5. MoE Gate + Sorting + CK 2-Stage FP8 Blockscale MoE (main) & Shared Expert Activation (alt_shared)
        def _op_moe_gate_sort():
            mod_g = _load_so_module("module_moe_asm", "/sgl-workspace/aiter/aiter/jit/module_moe_asm.so")
            g_inp = _alloc((128, 256), torch.bfloat16, "local_act", "router_logits")
            g_bias = _alloc((256,), torch.bfloat16, "local_weight", "router_e_score_bias")
            tw = _alloc((128, 8), torch.float32, "meta_scale", "topk_weights", mtype="cc")
            ti = _alloc((128, 8), torch.int32, "meta_scale", "topk_ids", mtype="cc")
            mod_g.moe_fused_gate(_t2a(g_inp), _t2a(g_bias), _t2a(tw), _t2a(ti), 8, 4, 8, 0, 2.5)
            mod_s = _load_so_module("module_moe_sorting", "/sgl-workspace/aiter/aiter/jit/module_moe_sorting.so")
            s_tok = _alloc((4096,), torch.int32, "meta_scale", "sorted_token_ids", mtype="cc")
            s_wt = _alloc((4096,), torch.float32, "meta_scale", "sorted_weights", mtype="cc")
            s_exp = _alloc((128,), torch.int32, "meta_scale", "sorted_expert_ids", mtype="cc")
            n_val = _alloc((2,), torch.int32, "meta_scale", "num_valid_ids", mtype="cc")
            moe_buf = _alloc((128, 7168), torch.bfloat16, "local_act", "moe_out_buf")
            mod_s.moe_sorting_fwd(ti, tw, s_tok, s_wt, s_exp, n_val, moe_buf, 32, 32, None, None, 0)

        def _op_moe_ck2stages():
            mod1 = _load_so_module(
                "module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage1",
                "/sgl-workspace/aiter/aiter/jit/module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage1.so",
            )
            mod2 = _load_so_module(
                "module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage2",
                "/sgl-workspace/aiter/aiter/jit/module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage2.so",
            )
            hs = _alloc((128, 7168), torch.float8_e4m3fnuz, "local_act", "moe_a1_fp8")
            w1 = _alloc((32, 4096, 7168), torch.float8_e4m3fnuz, "moe_weight", "moe_w1_gate_up_fp8")
            w2 = _alloc((32, 7168, 2048), torch.float8_e4m3fnuz, "moe_weight", "moe_w2_down_fp8")
            s_tok = _alloc((2048,), torch.int32, "meta_scale", "sorted_token_ids", mtype="cc")
            s_exp = _alloc((64,), torch.int32, "meta_scale", "sorted_expert_ids", mtype="cc")
            n_val = _alloc((2,), torch.int32, "meta_scale", "num_valid_ids", mtype="cc")
            s_wt = _alloc((2048,), torch.float32, "meta_scale", "sorted_weights", mtype="cc")
            inter = _alloc((128, 8, 2048), torch.float8_e4m3fnuz, "local_act", "moe_inter_fp8")
            out = _alloc((128, 7168), torch.bfloat16, "local_act", "moe_out_bf16")
            a1s = _alloc((128, 56), torch.float32, "meta_scale", "moe_a1_scale", mtype="cc")
            w1s = _alloc((32, 32, 56), torch.float32, "meta_scale", "moe_w1_scale", mtype="cc")
            a2s = _alloc((128 * 8, 16), torch.float32, "meta_scale", "moe_a2_scale", mtype="cc")
            w2s = _alloc((32, 56, 16), torch.float32, "meta_scale", "moe_w2_scale", mtype="cc")
            mod1.ck_moe_stage1(hs, w1, w2, s_tok, s_exp, n_val, inter, 8, "", w1s, a1s, 32, None, 0, 1, False)
            mod2.ck_moe_stage2(inter, w1, w2, s_tok, s_exp, n_val, out, 8, "", w2s, a2s, 32, s_wt, 0, 1, False)

        def _op_shared_expert_act_quant():
            mod_a = _load_so_module("module_activation", "/sgl-workspace/aiter/aiter/jit/module_activation.so")
            inp = _alloc((128, 4096), torch.bfloat16, "local_act", "shared_gate_up_out")
            out = _alloc((128, 2048), torch.bfloat16, "local_act", "shared_silu_out")
            mod_a.silu_and_mul(_t2a(out), _t2a(inp), 0.0)
            mod_q = _load_so_module("module_quant", "/sgl-workspace/aiter/aiter/jit/module_quant.so")
            qout = _alloc((128, 2048), torch.float8_e4m3fnuz, "local_act", "shared_act_fp8")
            qsc = _alloc((128, 16), torch.float32, "meta_scale", "shared_act_scale", mtype="cc")
            mod_q.dynamic_per_group_scaled_quant(_t2a(qout), _t2a(out), _t2a(qsc), 128)

        with torch.cuda.stream(s_main):
            _run_op("compute_moe_gate_and_sort", _op_moe_gate_sort)
            _run_op("compute_moe_ck2stages_fp8", _op_moe_ck2stages)

        with torch.cuda.stream(s_shared):
            _run_op("compute_shared_expert_silu_quant", _op_shared_expert_act_quant)
            ev_shared_done.record(s_shared)

        with torch.cuda.stream(s_comm):
            ev_comm_done.record(s_comm)

        fake_hip.fake_hip_push_scope(b"moe_multistream_join")
        s_main.wait_event(ev_shared_done)
        s_main.wait_event(ev_comm_done)
        fake_hip.fake_hip_pop_scope()

        # 6. Tail Sampler (module_sample.so)
        def _op_sample():
            mod = _load_so_module("module_sample", "/sgl-workspace/aiter/aiter/jit/module_sample.so")
            logits = _alloc((128, 129280), torch.float32, "local_act", "lm_head_logits")
            tok_out = _alloc((128,), torch.int64, "meta_scale", "sampled_token_ids", mtype="cc")
            mod.greedy_sample(_t2a(tok_out), _t2a(logits))

        with torch.cuda.stream(s_main):
            _run_op("compute_tail_greedy_sample", _op_sample)

        res["ok"] = len(res["launches"]) > 0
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
    mode = os.environ.get("HSIM_PROBE_PY_MODE", "all").strip().lower()
    fake_hip = _get_fake_hip()
    aiter_core = _load_so_module(
        "module_aiter_core",
        "/sgl-workspace/aiter/aiter/jit/module_aiter_core.so",
    )
    out: dict = {}
    if mode in ("all", "comm"):
        out["sglang_framework_memory"] = register_sglang_framework_layout(fake_hip, kv_dtype=kv_dtype)
        out["custom_all_reduce"] = probe_custom_all_reduce(fake_hip, aiter_core, world_size=ws, max_size_mb=car_mb)
        out["quick_all_reduce"] = probe_quick_all_reduce(fake_hip, aiter_core, world_size=ws, max_size_mb=qr_mb)
        out["flydsl_ep_jit"] = probe_flydsl_ep(fake_hip, world_size=ws)
    if mode in ("all", "compute"):
        out["compute_operators"] = probe_compute_operators(fake_hip, aiter_core)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
