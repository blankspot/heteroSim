"""
modules/serving/src/step_oracle.py — Single-step GPU + xGMI3/MoRI-EP timing oracle.
Consumes any Layer 2 OperatorOracle implementation (cycle KernelSimCache or fast CalibratedAnalyticCache).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading

from contracts import (
    compute_moe_stage1_ctas,
    execution_disclosure,
    pad_to_hip_graph_bucket,
    resolve_parallel_topology,
)
from contracts.execution_disclosure import CODE_TBO_HEURISTIC_OVERLAP_065
from .moe_routing import compute_moe_routing_stats


_TOKEN_GRID = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
_PF_GRID    = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
_KV_GRID    = [64, 128, 256, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608]
_COMM_GRID  = [16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432, 67108864, 134217728]

_PREC_DEFAULT_BPE = {
    "fp4": 0.53125,
    "mxfp4": 0.53125,
    "int4": 0.5625,
    "fp6": 0.78125,
    "fp8": 1.03125,
    "int8": 1.03125,
    "bf16": 2.0,
    "fp16": 2.0,
}


def _snap_grid(val, grid):
    v = int(val)
    for g in grid:
        if v <= g:
            return g
    return grid[-1]


def _quantize_bucket(val, step=8, lo=1):
    """Quantize integer dimensions onto a clean logarithmic grid for fast HeteroSim oracle caching."""
    v = max(lo, int(val))
    if step >= 1024:
        return _snap_grid(v, _KV_GRID)
    return _snap_grid(v, _TOKEN_GRID)


def _is_valid_stream_event_graph(stream_event_graph) -> bool:
    """Return True iff `stream_event_graph` carries non-empty `streams` and `nodes`."""
    return (
        isinstance(stream_event_graph, dict)
        and isinstance(stream_event_graph.get("streams"), list)
        and len(stream_event_graph["streams"]) > 0
        and isinstance(stream_event_graph.get("nodes"), list)
        and len(stream_event_graph["nodes"]) > 0
    )


def _classify_stream_graph_node(node: dict) -> str:
    """Classify a `hsim.stream_event_graph.v1` node into `shared|comm|routed|other`."""
    kid = str(node.get("kernel_id") or node.get("name") or "").lower()
    stream = str(node.get("stream") or "").lower()
    role = str(node.get("role") or "").lower()
    if stream == "alt_shared" or "shared" in kid:
        return "shared"
    if (
        role == "comm"
        or stream in ("comm", "kv_xfer")
        or any(tok in kid for tok in ("dispatch", "combine", "allreduce", "all_reduce", "alltoall", "all_to_all", "ep_", "kv_push", "kv_xfer", "sdma"))
    ):
        return "comm"
    if any(tok in kid for tok in ("routed", "fmoe", "moe_s1", "moe_s2", "gemm1", "gemm2", "expert")):
        return "routed"
    return "other"


def _compute_stream_graph_overlap_us(
    stream_event_graph: dict,
    shared_ffn_us: float,
    routed_us: float,
    comm_us: float = 0.0,
) -> float:
    """Compute real multi-stream overlap savings (us) from a `hsim.stream_event_graph.v1` DAG.

    Uses Kahn's topological sort over both:
      1) same-stream program-order edges, and
      2) cross-stream `record_events` -> `wait_events` edges,
    returning `max(0.0, serial_sum_us - critical_path_us)`.
    Returns 0.0 if the graph is invalid, empty, or contains a cycle.
    """
    if not _is_valid_stream_event_graph(stream_event_graph):
        return 0.0
    nodes = [n for n in stream_event_graph["nodes"] if isinstance(n, dict)]
    if not nodes:
        return 0.0

    # Assign durations per node (explicit node `duration_us`/`dur_us` wins when supplied).
    shared_idxs = []
    comm_idxs = []
    routed_idxs = []
    other_main_idxs = []
    durs = [0.0] * len(nodes)
    has_explicit = [False] * len(nodes)

    for i, node in enumerate(nodes):
        exp_val = node.get("duration_us", node.get("dur_us"))
        if exp_val is not None and not isinstance(exp_val, bool):
            try:
                durs[i] = max(0.0, float(exp_val))
                has_explicit[i] = True
                continue
            except (TypeError, ValueError):
                pass
        cls = _classify_stream_graph_node(node)
        if cls == "shared":
            shared_idxs.append(i)
        elif cls == "comm":
            comm_idxs.append(i)
        elif cls == "routed":
            routed_idxs.append(i)
        elif str(node.get("stream") or "main").lower() == "main":
            kid = str(node.get("kernel_id") or node.get("name") or "").lower()
            if not any(tok in kid for tok in ("router", "topk", "norm", "residual", "attn", "mla", "qkv")):
                other_main_idxs.append(i)

    s_us = max(0.0, float(shared_ffn_us or 0.0))
    r_us = max(0.0, float(routed_us or 0.0))
    c_us = max(0.0, float(comm_us or 0.0))

    if shared_idxs and s_us > 0.0:
        per = s_us / float(len(shared_idxs))
        for i in shared_idxs:
            durs[i] = per
    if comm_idxs and c_us > 0.0:
        per = c_us / float(len(comm_idxs))
        for i in comm_idxs:
            durs[i] = per
    if routed_idxs and r_us > 0.0:
        per = r_us / float(len(routed_idxs))
        for i in routed_idxs:
            durs[i] = per
    elif other_main_idxs and r_us > 0.0:
        per = r_us / float(len(other_main_idxs))
        for i in other_main_idxs:
            durs[i] = per

    serial_sum = sum(durs)
    if serial_sum <= 0.0:
        return 0.0

    # Build DAG edges: same-stream FIFO order + cross-stream event dependencies.
    adj = [set() for _ in range(len(nodes))]
    indeg = [0] * len(nodes)
    last_on_stream = {}
    event_recorders = {}

    def _add_edge(u: int, v: int) -> None:
        if u == v or v in adj[u]:
            return
        adj[u].add(v)
        indeg[v] += 1

    for i, node in enumerate(nodes):
        st = str(node.get("stream") or "main")
        if st in last_on_stream:
            _add_edge(last_on_stream[st], i)
        last_on_stream[st] = i
        for ev in (node.get("record_events") or []):
            ev_s = str(ev or "").strip()
            if ev_s:
                event_recorders.setdefault(ev_s, []).append(i)

    for i, node in enumerate(nodes):
        for ev in (node.get("wait_events") or []):
            ev_s = str(ev or "").strip()
            if not ev_s:
                continue
            for prod in event_recorders.get(ev_s, ()):
                _add_edge(prod, i)

    # Kahn topological sort & longest-path makespan.
    queue = [i for i in range(len(nodes)) if indeg[i] == 0]
    start_t = [0.0] * len(nodes)
    end_t = [0.0] * len(nodes)
    visited = 0
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        visited += 1
        end_t[u] = start_t[u] + durs[u]
        for v in adj[u]:
            if end_t[u] > start_t[v]:
                start_t[v] = end_t[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if visited != len(nodes):
        # Cycle detected — refuse to fabricate overlap savings.
        return 0.0

    critical_path = max(end_t) if end_t else 0.0
    return max(0.0, serial_sum - critical_path)


class HeteroSimStepOracle:
    """
    Physical GPU + xGMI3/MoRI-EP step timing oracle backed by Layer 2 (`KernelSimCache` or `CalibratedAnalyticCache`).
    Evaluates real mixed-batch or pure-phase steps (Prefill chunks + Decode sequences),
    supporting both MLA (DeepSeek-R1/GLM-5.3/Kimi-K2.5) and GQA (Qwen3/Llama) models,
    per-component quantization precision, and Layer 3 extracted execution graphs.
    """

    def __init__(
        self,
        cache,
        model,
        gpu,
        profile,
        parallel="ep8",
        mtp_k=0,
        mtp_alpha=0.80,
        exec_graph=None,
        topology=None,
        l2_warm_residency: bool = True,
        multi_stream_overlap: bool = True,
        enable_l4_surrogate: bool | None = None,
        accel_tier: str | None = None,
        surrogate_audit_rate: float = 0.05,
        surrogate_error_budget: float = 0.01,
        surrogate_seed: int = 42,
    ):
        self.cache = cache
        self.model = model
        self.gpu = gpu
        self.profile = profile
        self.topology = topology or (exec_graph.get("topology") if isinstance(exec_graph, dict) else None) or resolve_parallel_topology(
            parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model
        )
        self.parallel = self.topology["parallel"]
        self.attn_tp = max(1, int(self.topology["attn_tp_size"]))
        self.dp_size = max(1, int(self.topology["dp_size"]))
        self.ep_size = max(1, int(self.topology["ep_size"]))
        self.moe_tp = max(1, int(self.topology["moe_tp_size"]))
        self.pp_size = max(1, int(self.topology.get("pp_size", 1)))
        self.gpus_per_node = max(1, int(self.topology.get("gpus_per_node", profile.get("gpus_per_node", 8) or 8)))
        self.num_nodes = max(1, int(self.topology.get("num_nodes", math.ceil(int(self.topology["world_size"]) / float(self.gpus_per_node)))))
        self.is_multi_node = self.num_nodes > 1
        self.is_tp = self.attn_tp > 1
        self.is_ep = self.ep_size > 1
        self.active_gpus = max(1, int(self.topology["world_size"]))
        self.mtp_k = mtp_k
        self.mtp_alpha = mtp_alpha
        self.exec_graph = exec_graph
        self.l2_warm_residency = bool(l2_warm_residency)
        self.multi_stream_overlap = bool(multi_stream_overlap)
        self._used_tbo_065_fallback = False
        self.disclosures = []
        self._disclosure_codes_seen = set()
        self.step_memo = {}
        self._memo_components = {}
        self._memo_lock = threading.Lock()
        self._memo_inflight = {}
        self.oracle_calls = 0
        self.oracle_hits = 0
        self.warmup_shadow_hits = 0
        self._warmup_shadow_oracle = None
        self._warmup_time_scale = 1.0
        self._backend_resolution_cache = {}
        self.enable_l4_surrogate = False
        self.accel_tier = "zero_loss"
        self.surrogate = None
        self._surrogate_defaults = (
            float(surrogate_audit_rate),
            float(surrogate_error_budget),
            int(surrogate_seed),
        )
        self.configure_surrogate(
            enabled=enable_l4_surrogate,
            accel_tier=accel_tier,
            audit_rate=surrogate_audit_rate,
            error_budget=surrogate_error_budget,
            seed=surrogate_seed,
        )

        if "paged_attn" not in self.gpu:
            self.gpu["paged_attn"] = (
                "gfx950_pa_pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk1_ps.co"
                if self.gpu["gfx_arch"] == "gfx950"
                else "pa_bf16_gqa8_mtp_msk1.co"
            )

    def _infer_role(self, op_type, precision="bf16", params=None):
        if hasattr(self.cache, "infer_role"):
            try:
                return self.cache.infer_role(op_type, precision, params)
            except Exception:
                pass
        ot = str(op_type or "glue").lower()
        p = str(precision or "bf16").lower()
        if ot == "gemm":
            return f"gemm_{p}"
        return ot

    def _resolve_tag_role(self, tag):
        if hasattr(self.cache, "resolve_tag_role"):
            try:
                return self.cache.resolve_tag_role(tag)
            except Exception:
                pass
        return ("glue_stream", "glue")

    def _resolve_operator_backend(self, role, op_type="", precision="bf16", params=None):
        """Resolve ATOM/TileLang/ROCm-library backend via injected Layer 2 Oracle (cached)."""
        p = params or {}
        r = str(role or "").strip()
        if not r:
            r = self._infer_role(op_type or "glue", precision, p)
        key = (r, str(op_type or ""), str(precision))
        if key in self._backend_resolution_cache:
            return self._backend_resolution_cache[key]
        try:
            if hasattr(self.cache, "resolve_operator_backend"):
                res = self.cache.resolve_operator_backend(
                    r, arch=self.gpu["gfx_arch"], precision=precision,
                    profile=self.profile, params=p,
                )
            else:
                res = {"supported": False, "backend": "", "role": r}
        except Exception:
            res = {"supported": False, "backend": "", "role": r}
        self._backend_resolution_cache[key] = res
        return res

    def _glue_stream(self, arch, total_bytes, valu_per_line=4, cus=304, tag="glue"):
        """
        Profile-aware wrapper around oracle.run_glue_stream.  Legacy neutral AITER/MORI/RCCL
        paths keep exact prior results; TileLang/Triton/HIP overrides only activate when the
        profile explicitly chooses them (prefer_tilelang_roles / operator_backends / etc.).
        """
        role, op_type = self._resolve_tag_role(tag)
        prec = "fp8" if op_type == "quant" else "bf16"
        res = self._resolve_operator_backend(role, op_type, prec, {"tag": tag})
        b = res.get("backend", "") if res.get("supported") else ""
        prof = self.profile or {}
        ob_map = prof.get("operator_backends") or {}
        explicit = bool(
            prof.get("operator_backend")
            or (isinstance(ob_map, dict) and (role in ob_map or tag in ob_map or op_type in ob_map))
            or role in set(prof.get("prefer_tilelang_roles") or [])
            or role in set(prof.get("tilelang_kernels") or [])
        )
        if role == "glue_stream" and not explicit:
            b = ""
        try:
            return self.cache.run_glue_stream(
                arch, total_bytes, valu_per_line=valu_per_line, cus=cus,
                tag=tag, backend=b, op_meta={"precision": prec},
            )
        except TypeError:
            return self.cache.run_glue_stream(arch, total_bytes, valu_per_line=valu_per_line, cus=cus, tag=tag)

    def _resolve_precision(self, component="attn", prec_override=None, bpe_override=None):
        m = self.model
        wb_default = float(m.get("weight_bytes_per_param", 1.0))
        if component == "moe":
            comp_prec = m.get("moe_precision") or m.get("weight_precision")
            raw_p = prec_override or comp_prec
            raw_bpe = bpe_override if bpe_override is not None else m.get("moe_weight_bytes_per_param", wb_default)
        else:
            comp_prec = m.get("attn_precision") or m.get("weight_precision")
            raw_p = prec_override or comp_prec
            raw_bpe = bpe_override if bpe_override is not None else m.get("attn_weight_bytes_per_param", wb_default)

        if raw_p:
            prec = str(raw_p).lower().strip()
            if prec == "mxfp4":
                prec = "fp4"
        else:
            b = float(raw_bpe)
            prec = "fp4" if b <= 0.54 else ("int4" if b <= 0.60 else ("fp6" if b <= 0.80 else ("bf16" if b >= 1.8 else "fp8")))

        if bpe_override is not None:
            w_bpe = float(bpe_override)
        elif prec in _PREC_DEFAULT_BPE:
            comp_p_norm = str(comp_prec or "").lower().strip()
            if comp_p_norm == "mxfp4":
                comp_p_norm = "fp4"
            raw_b = float(raw_bpe) if raw_bpe is not None else 0.0
            default_b = _PREC_DEFAULT_BPE[prec]
            if prec_override is not None and comp_p_norm and prec != comp_p_norm:
                w_bpe = default_b
            elif prec in ("fp8", "int8") and raw_b <= 1.05:
                w_bpe = default_b  # Include 128-elem blockscale overhead (1.03125 B/elem)
            elif raw_b <= 0.0 or abs(raw_b - default_b) > 0.25 * default_b:
                w_bpe = default_b
            else:
                w_bpe = raw_b
        else:
            w_bpe = float(raw_bpe) if float(raw_bpe) > 0 else _PREC_DEFAULT_BPE.get(prec, 1.03125)
        return prec, w_bpe

    def _resolve_dispatch_quant(self, pr=None):
        """Resolve EP dispatch activation dtype & bytes/elem from op/model/profile (no FP8 hardcoding)."""
        if isinstance(pr, str):
            p_dict = {"dispatch_precision": pr}
        elif isinstance(pr, dict):
            p_dict = pr
        else:
            p_dict = {}
        m = self.model
        disp_override = str(
            p_dict.get("dispatch_precision")
            or p_dict.get("dispatch_dtype")
            or self.profile.get("dispatch_dtype")
            or ""
        ).strip().lower()
        mori_q = str(p_dict.get("mori_quant") or self.profile.get("mori_quant") or "").strip().lower()
        raw_p = str(
            disp_override
            or p_dict.get("precision")
            or m.get("moe_precision")
            or m.get("weight_precision")
            or ""
        ).strip().lower()
        if raw_p in ("bf16", "fp16", "int4"):
            return ("fp16" if raw_p == "fp16" else "bf16"), 2.0
        if raw_p in ("fp8-blockwise", "fp8_blockwise") or (raw_p in ("fp8", "int8") and mori_q == "fp8-blockwise"):
            return "fp8-blockwise", 1.008
        if raw_p in ("fp8", "int8"):
            return ("int8" if raw_p == "int8" else "fp8"), 1.0
        if raw_p in ("fp4", "mxfp4"):
            return "fp4", 0.53125
        if mori_q in ("bf16", "fp16"):
            return mori_q, 2.0
        if mori_q == "fp8-blockwise":
            return "fp8-blockwise", 1.008
        return "fp8", 1.0

    def _resolve_l2_mall_bytes(self):
        """Resolve total shared on-chip L2 + MALL cache bytes from GPU config or custom HW override."""
        l2_mb = self.gpu.get("l2_mb_total")
        if l2_mb is None:
            l2_per_xcd = self.gpu.get("l2_mb_per_xcd")
            xcds = self.gpu.get("xcds")
            if l2_per_xcd is not None and xcds is not None:
                l2_mb = float(l2_per_xcd) * float(xcds)
            elif self.gpu.get("l2_mb") is not None:
                l2_mb = float(self.gpu.get("l2_mb"))
        mall_mb = self.gpu.get("mall_mb")
        if l2_mb is None or mall_mb is None:
            raw_hw = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
            if raw_hw:
                try:
                    import json as _json
                    hw = _json.loads(raw_hw)
                    g_hw = hw.get("gpu") if isinstance(hw, dict) and isinstance(hw.get("gpu"), dict) else hw
                    if isinstance(g_hw, dict):
                        if l2_mb is None and g_hw.get("l2_mb_total") is not None:
                            l2_mb = float(g_hw["l2_mb_total"])
                        elif l2_mb is None and g_hw.get("l2_mb_per_xcd") is not None and g_hw.get("xcds") is not None:
                            l2_mb = float(g_hw["l2_mb_per_xcd"]) * float(g_hw["xcds"])
                        if mall_mb is None and g_hw.get("mall_mb") is not None:
                            mall_mb = float(g_hw["mall_mb"])
                except Exception:
                    pass
        if l2_mb is None or mall_mb is None:
            try:
                from contracts import GPU_ARCH_SPECS
                key = str(self.gpu.get("name_key") or "").lower()
                if key not in GPU_ARCH_SPECS:
                    key = "mi355x" if str(self.gpu.get("gfx_arch", "")) == "gfx950" else "mi300x"
                spec = GPU_ARCH_SPECS.get(key, {})
                if l2_mb is None:
                    l2_mb = float(spec.get("l2_mb_per_xcd", 4.0)) * float(spec.get("xcds", 8))
                if mall_mb is None:
                    mall_mb = float(spec.get("mall_mb", 256.0))
            except Exception:
                if l2_mb is None:
                    l2_mb = 32.0
                if mall_mb is None:
                    mall_mb = 256.0
        total_mb = max(1.0, float(l2_mb or 0.0) + float(mall_mb or 0.0))
        return total_mb * 1024.0 * 1024.0

    def _select_gemm_co_and_tile(self, M, prec, co_override=""):
        g = self.gpu
        p = str(prec).lower()
        if p in ("bf16", "fp16"):
            tile = g.get("gemm_bf16_tile", g["gemm_tile"])
            co = co_override or g.get("gemm_bf16", g["gemm_fp8"])
            return co, tile
        if p == "fp4":
            tile = (128, 128, 128)
            co = co_override or g.get("gemm_fp4", g["gemm_fp8"])
            return co, tile
        if p == "int8":
            tile = (80, 128, 128)
            co = co_override or g.get("gemm_int8", g["gemm_fp8"])
            return co, tile
        tile = g["gemm_tile"]
        if co_override:
            co = co_override
        elif M <= 16:
            co = g.get("gemm_fp8_skinny", g["gemm_fp8"])
        else:
            co = g["gemm_fp8"]
        return co, tile

    def _select_fmoe_co(self, prec, stage=1, co_override=""):
        g = self.gpu
        if co_override:
            return co_override
        p = str(prec).lower()
        if stage == 2:
            if p == "int4":
                return g.get("fmoe_int4", g["fmoe_fp8"])
            if p in ("bf16", "fp16"):
                return g.get("fmoe_bf16", g["fmoe_fp8"])
            if p == "int8":
                return g.get("fmoe_int8", g["fmoe_fp8"])
            return g.get("fmoe_fp8_s2", g["fmoe_fp8"])
        if p == "int4":
            return g.get("fmoe_int4", g["fmoe_fp8"])
        if p in ("bf16", "fp16"):
            return g.get("fmoe_bf16", g["fmoe_fp8"])
        if p == "int8":
            return g.get("fmoe_int8", g["fmoe_fp8"])
        return g["fmoe_fp8"]

    def _resolve_moe_backend(self, moe_prec: str) -> str:
        """
        Determine physical MoE kernel backend:
          - Explicit profile `moe_kernel_backend`: 'aiter_asm' | 'flydsl' | 'triton_w4a16' | 'triton_bf16'
          - Auto mode: ROCm SGLang/vLLM uses AITER ASM for native FP8/FP4/BF16 kernels when a matching
            native .co binary exists, Triton W4A16 for compressed-tensors INT4 (unless FlyDSL is enabled),
            and Triton BF16 when the GPU manifest lacks a native BF16-weight ASM FMoE .co (e.g. gfx950).
        """
        cfg = str(self.profile.get("moe_kernel_backend", "auto") or "auto").lower()
        if cfg in ("aiter_asm", "flydsl", "triton_w4a16", "triton_bf16"):
            return cfg
        if self.profile.get("use_flydsl_moe", False):
            return "flydsl"
        p = str(moe_prec).lower()
        if p == "int4":
            return "triton_w4a16"
        if p in ("bf16", "fp16"):
            fmoe_bf16_co = str(self.gpu.get("fmoe_bf16", "")).lower()
            if not fmoe_bf16_co or "fp8" in fmoe_bf16_co:
                return "triton_bf16"
        return "aiter_asm"

    def _sim_gemm(self, M, N, K, co_override="", precision=None, weight_bpe=None, l3_launch_geom=None):
        arch = self.gpu["single_arch"]
        prec, w_bpe = self._resolve_precision("attn", prec_override=precision, bpe_override=weight_bpe)
        gemm_co, (BM, BN, BK) = self._select_gemm_co_and_tile(M, prec, co_override=co_override)
        cus = self.gpu["cus"]
        res_b = self._resolve_operator_backend(
            self._infer_role("gemm", prec, {"M": M, "N": N, "K": K, "precision": prec}),
            "gemm", prec, {"M": M, "N": N, "K": K, "precision": prec},
        )
        b_backend = res_b.get("backend", "") if res_b.get("supported") else ""
        if b_backend and b_backend not in ("aiter", "mori", "rccl", "atom") and res_b.get("tile"):
            try:
                BM, BN, BK = int(res_b["tile"][0]), int(res_b["tile"][1]), int(res_b["tile"][2])
            except (TypeError, ValueError, IndexError):
                pass
        # Consume L3-exported tile & block/wave geometry when available (Req #6)
        waves_per_cta = 4
        geom_source = "l2_standalone_fallback"
        if isinstance(l3_launch_geom, dict):
            geom_source = str(l3_launch_geom.get("source") or "l3_framework_graph")
            if isinstance(l3_launch_geom.get("tile"), (list, tuple)) and len(l3_launch_geom["tile"]) >= 3:
                BM = max(1, int(l3_launch_geom["tile"][0]))
                BN = max(1, int(l3_launch_geom["tile"][1]))
                BK = max(1, int(l3_launch_geom["tile"][2]))
            if int(l3_launch_geom.get("waves_per_block") or 0) > 0:
                waves_per_cta = int(l3_launch_geom["waves_per_block"])

        m_tiles = max(1, math.ceil(M / BM))
        n_tiles = max(1, math.ceil(N / BN))
        base_ctas = m_tiles * n_tiles
        base_k = max(1, math.ceil(K / BK))
        if M <= 16 and base_ctas < cus and base_k >= 8:
            split_k = min(8, max(1, cus // base_ctas), max(1, base_k // 2))
            ctas = base_ctas * split_k
            k_iters = max(1, math.ceil(base_k / float(split_k)))
        else:
            split_k = 1
            ctas = base_ctas
            k_iters = base_k
        meta = {
            "op_type": "gemm",
            "B_heads": 1,
            "M": int(M),
            "N": int(N),
            "K": int(K),
            "tile_bm": int(BM),
            "tile_bn": int(BN),
            "precision": prec,
            "weight_bpe": w_bpe,
            "act_bpe": 1.0 if prec in ("fp8", "int8") else 2.0,
            "out_bpe": 2.0,
            "split_k": int(split_k),
            "launch_geometry_source": geom_source,
            "grid": [int(m_tiles), int(n_tiles), int(split_k)],
            "waves_per_cta": int(waves_per_cta),
        }
        if b_backend:
            meta["backend"] = b_backend
        return self.cache.run_real_co(
            arch, gemm_co, ctas, waves_per_cta, k_iters, scale_ctas_cap=cus,
            sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, split_k), op_meta=meta
        )["us"]

    def _sim_bmm(self, B_heads, M, N, K, co_override="", precision=None, weight_bpe=None):
        arch = self.gpu["single_arch"]
        prec, w_bpe = self._resolve_precision("attn", prec_override=precision, bpe_override=weight_bpe)
        gemm_co, (BM, BN, BK) = self._select_gemm_co_and_tile(M, prec, co_override=co_override)
        cus = self.gpu["cus"]
        res_b = self._resolve_operator_backend("bmm", "bmm", prec, {"B_heads": B_heads, "M": M, "N": N, "K": K, "precision": prec})
        b_backend = res_b.get("backend", "") if res_b.get("supported") else ""
        m_tiles = max(1, math.ceil(M / BM))
        n_tiles = max(1, math.ceil(N / BN))
        ctas = max(1, B_heads * m_tiles * n_tiles)
        k_iters = max(1, math.ceil(K / BK))
        meta = {
            "op_type": "bmm",
            "B_heads": int(B_heads),
            "M": int(M),
            "N": int(N),
            "K": int(K),
            "tile_bm": int(BM),
            "tile_bn": int(BN),
            "precision": prec,
            "weight_bpe": w_bpe,
            "act_bpe": 1.0 if prec in ("fp8", "int8") else 2.0,
            "out_bpe": 2.0,
            "split_k": 1,
        }
        if b_backend:
            meta["backend"] = b_backend
        return self.cache.run_real_co(
            arch, gemm_co, ctas, 4, k_iters, scale_ctas_cap=cus,
            sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1), op_meta=meta
        )["us"]

    def _call_xgmi_comm(self, multi_arch, nbytes, mode, num_gpus, topk=8, metadata=None):
        """Invoke Layer 2 collective IO (scalar xGMI/RDMA or die-aware L2-io flow/packet/microarch, R-01)."""
        rdma_gbps = self.profile.get("inter_node_nic_gbps")
        rdma_lat = self.profile.get("inter_node_rdma_lat_us")
        if getattr(self.cache, "io_mode", "scalar") == "microarch" and hasattr(self.cache, "run_collective_io"):
            try:
                res = self.cache.run_collective_io(
                    multi_arch,
                    int(nbytes),
                    mode=mode,
                    num_gpus=int(num_gpus),
                    gpus_per_node=self.gpus_per_node,
                    rdma_bw_gbps=rdma_gbps,
                    rdma_lat_us=rdma_lat,
                    topk=int(topk),
                    metadata=metadata,
                )
                return float(res["us"])
            except Exception:
                pass
        try:
            if num_gpus > self.gpus_per_node or mode == "p2p":
                return self.cache.run_xgmi_comm(
                    multi_arch, nbytes, mode=mode, num_gpus=num_gpus,
                    gpus_per_node=self.gpus_per_node,
                    rdma_bw_gbps=rdma_gbps,
                    rdma_lat_us=rdma_lat,
                    topk=topk,
                )
            return self.cache.run_xgmi_comm(multi_arch, nbytes, mode=mode, num_gpus=num_gpus)
        except TypeError:
            return self.cache.run_xgmi_comm(multi_arch, nbytes, mode=mode)

    def _record_disclosure(self, code, kind, message, *, severity="major", direction="uncertain", affects=None, quantification=None, source="step_oracle"):
        if code in self._disclosure_codes_seen:
            return
        self._disclosure_codes_seen.add(code)
        self.disclosures.append(execution_disclosure(
            "L4",
            code,
            kind,
            message,
            severity=severity,
            direction=direction,
            affects=list(affects or []),
            quantification=dict(quantification or {}),
            source=source,
        ))

    def configure_surrogate(
        self,
        enabled: bool | None = None,
        accel_tier: str | None = None,
        audit_rate: float | None = None,
        error_budget: float | None = None,
        seed: int | None = None,
    ) -> None:
        """Enable or disable the opt-in Layer 4 M3 piecewise surrogate (default OFF / zero_loss)."""
        def_rate, def_budget, def_seed = self._surrogate_defaults
        eff_rate = def_rate if audit_rate is None else float(audit_rate)
        eff_budget = def_budget if error_budget is None else float(error_budget)
        eff_seed = def_seed if seed is None else int(seed)

        if enabled is not None:
            on = bool(enabled)
            tier = "near_lossless" if on else "zero_loss"
        elif accel_tier is not None:
            tier_norm = str(accel_tier).strip().lower()
            if tier_norm not in ("zero_loss", "near_lossless"):
                raise ValueError(f"Invalid accel_tier {accel_tier!r}; expected 'zero_loss' or 'near_lossless'")
            on = (tier_norm == "near_lossless")
            tier = tier_norm
        else:
            env_tier = os.environ.get("HSIM_ACCEL_TIER", "").strip().lower()
            env_en = os.environ.get("HSIM_ENABLE_L4_SURROGATE", "").strip().lower()
            if env_en in ("1", "true", "yes", "on"):
                on = True
                tier = "near_lossless"
            elif env_tier == "near_lossless":
                on = True
                tier = "near_lossless"
            else:
                on = False
                tier = "zero_loss"

        self.enable_l4_surrogate = on
        self.accel_tier = tier
        if on:
            from .step_surrogate import PiecewiseStepSurrogate

            self.surrogate = PiecewiseStepSurrogate(
                profile=self.profile,
                exec_graph=self.exec_graph,
                gpu=self.gpu,
                model=self.model,
                topology=self.topology,
                audit_rate=eff_rate,
                error_budget=eff_budget,
                seed=eff_seed,
            )
        else:
            self.surrogate = None

    def get_surrogate_disclosure(self):
        if self.surrogate is None:
            return None
        return self.surrogate.build_disclosure()

    def get_execution_disclosures(self):
        out = list(self.disclosures)
        if self.surrogate is not None:
            out.append(self.surrogate.build_disclosure())
        return out

    def _get_stream_event_graph(self):
        if isinstance(self.exec_graph, dict):
            seg = self.exec_graph.get("stream_event_graph")
            if isinstance(seg, dict):
                return seg
        if isinstance(self.profile, dict):
            seg = self.profile.get("stream_event_graph")
            if isinstance(seg, dict):
                return seg
        return None

    def _resolve_gpu_clock_ghz(self) -> float:
        """Resolve nominal GPU clock in GHz for cycle <-> us conversion."""
        clk = self.gpu.get("clock_ghz") if isinstance(self.gpu, dict) else None
        if clk is not None and not isinstance(clk, bool):
            try:
                val = float(clk)
                if val > 0.0:
                    return val
            except (TypeError, ValueError):
                pass
        try:
            from contracts import GPU_ARCH_SPECS
            key = str((self.gpu or {}).get("name_key") or "").lower()
            if key not in GPU_ARCH_SPECS:
                key = "mi355x" if str((self.gpu or {}).get("gfx_arch", "")) == "gfx950" else "mi300x"
            spec = GPU_ARCH_SPECS.get(key, {})
            val = float(spec.get("clock_ghz", 2.10))
            if val > 0.0:
                return val
        except Exception:
            pass
        return 2.10

    def _resolve_graph_capture_policy(self):
        """Resolve graph capture policy & launch overhead cycles from exec_graph/profile.

        Returns a dict with:
          - capture_mode
          - capture_buckets (sorted unique positive ints)
          - pad_strategy
          - replay_launch_overhead_cyc (int or None)
          - eager_fallback_launch_overhead_cyc (int or None)
          - has_graph_capture_spec (bool)
          - has_explicit_launch_overhead (bool)
          - source ('exec_graph'|'profile'|'default')
        Emits disclosure `l4.graph_capture_default_fallback` when `graph_capture_and_jit`
        is absent from both `exec_graph` and `profile`.
        """
        merged = {}
        sources = []
        for name, src in (("exec_graph", self.exec_graph), ("profile", self.profile)):
            if isinstance(src, dict) and isinstance(src.get("graph_capture_and_jit"), dict):
                sources.append(name)
                for k, v in src["graph_capture_and_jit"].items():
                    if k not in merged or merged[k] is None:
                        if v is not None:
                            merged[k] = v
                    elif isinstance(merged[k], list) and len(merged[k]) == 0 and isinstance(v, list) and len(v) > 0:
                        merged[k] = v

        has_spec = bool(sources)
        if not has_spec:
            self._record_disclosure(
                "l4.graph_capture_default_fallback",
                "fallback",
                "缺少 graph_capture_and_jit 元数据，回退到 profile 默认 hip_graph_mode/hip_graph_buckets 且不额外叠加周期级 launch overhead",
                severity="info",
                direction="uncertain",
                affects=["graph_mode", "dispatch_overhead"],
                quantification={"default_capture_mode": str(self.profile.get("hip_graph_mode", "full_decode_only") or "none").lower()},
                source="step_oracle._resolve_graph_capture_policy",
            )

        raw_buckets = merged.get("capture_buckets")
        buckets = []
        if isinstance(raw_buckets, (list, tuple)):
            seen = set()
            for x in raw_buckets:
                try:
                    iv = int(x)
                except (TypeError, ValueError):
                    continue
                if iv > 0 and iv not in seen:
                    seen.add(iv)
                    buckets.append(iv)
            buckets.sort()
        if not buckets and isinstance(self.profile, dict):
            seen = set()
            for x in (self.profile.get("hip_graph_buckets") or []):
                try:
                    iv = int(x)
                except (TypeError, ValueError):
                    continue
                if iv > 0 and iv not in seen:
                    seen.add(iv)
                    buckets.append(iv)
            buckets.sort()

        raw_mode = merged.get("capture_mode")
        if raw_mode is None or str(raw_mode).strip().lower() in ("", "unknown"):
            capture_mode = str(self.profile.get("hip_graph_mode", "full_decode_only") or "none").lower()
        else:
            capture_mode = str(raw_mode).strip().lower()

        raw_pad = merged.get("pad_strategy")
        if raw_pad is None or str(raw_pad).strip() == "":
            pad_strategy = "pad_to_next_bucket" if buckets else "none"
        else:
            pad_strategy = str(raw_pad).strip().lower()

        def _opt_int(val):
            if val is None or isinstance(val, bool):
                return None
            try:
                iv = int(round(float(val)))
                return iv if iv >= 0 else None
            except (TypeError, ValueError):
                return None

        replay_cyc = _opt_int(merged.get("replay_launch_overhead_cyc"))
        eager_cyc = _opt_int(merged.get("eager_fallback_launch_overhead_cyc"))

        return {
            "capture_mode": capture_mode,
            "capture_buckets": buckets,
            "pad_strategy": pad_strategy,
            "replay_launch_overhead_cyc": replay_cyc,
            "eager_fallback_launch_overhead_cyc": eager_cyc,
            "has_graph_capture_spec": has_spec,
            "has_explicit_launch_overhead": (replay_cyc is not None or eager_cyc is not None),
            "source": sources[0] if sources else "default",
        }

    def _resolve_capture_buckets(self):
        return self._resolve_graph_capture_policy()["capture_buckets"]

    def _resolve_moe_scheduling_mode(self):
        """Resolve MoE scheduling mode and bounded excess-straggler mitigation factor.

        Supports `persistent_tile` and `persistent_ticket` (e.g. FlyDSL MegaMoE persistent kernels)
        read from `persistent_moe_scheduling`, `kernel_geometry_v2.summary`,
        `kernel_geometry_summary`, or `profile['moe_scheduling_mode']`.
        Default static `wave_quantized` uses factor `1.0` (no mitigation).
        """
        valid_persistent = ("persistent_tile", "persistent_ticket")
        mode = ""

        def _extract_mode(container):
            if not isinstance(container, dict):
                return ""
            pms = container.get("persistent_moe_scheduling")
            if isinstance(pms, str) and pms.strip():
                return pms.strip().lower()
            if isinstance(pms, dict):
                m = str(pms.get("mode") or pms.get("scheduling_mode") or "").strip().lower()
                if m in valid_persistent or m == "wave_quantized":
                    return m
                if pms.get("enabled"):
                    return "persistent_tile"
            for key in ("kernel_geometry_v2", "kernel_geometry_summary"):
                obj = container.get(key)
                if not isinstance(obj, dict):
                    continue
                summary = obj.get("summary") if isinstance(obj.get("summary"), dict) else obj
                m = str(summary.get("moe_scheduling_mode") or summary.get("scheduling_mode") or "").strip().lower()
                if m in valid_persistent:
                    return m
                sm = summary.get("scheduling_modes")
                if isinstance(sm, dict):
                    if int(sm.get("persistent_ticket", 0) or 0) > 0:
                        return "persistent_ticket"
                    if int(sm.get("persistent_tile", 0) or 0) > 0:
                        return "persistent_tile"
                if int(summary.get("persistent_ticket_count", 0) or 0) > 0:
                    return "persistent_ticket"
                if int(summary.get("persistent_tile_count", 0) or 0) > 0 or bool(summary.get("has_persistent_moe")):
                    return "persistent_tile"
                if m == "wave_quantized":
                    return m
            direct = str(container.get("moe_scheduling_mode") or "").strip().lower()
            if direct in valid_persistent or direct == "wave_quantized":
                return direct
            return ""

        for src in (self.exec_graph, self.profile):
            mode = _extract_mode(src)
            if mode:
                break

        if mode == "persistent_tile":
            factor = 0.65
        elif mode == "persistent_ticket":
            factor = 0.55
        else:
            mode = "wave_quantized"
            factor = 1.0
        return mode, factor

    def _resolve_custom_ar_thresholds(self):
        one_to_two = None
        qr_thresh = None
        for src in (self.exec_graph, self.profile):
            if isinstance(src, dict):
                cmm = src.get("comm_micro_mechanisms")
                if isinstance(cmm, dict):
                    car = cmm.get("custom_all_reduce")
                    if isinstance(car, dict):
                        if one_to_two is None and car.get("one_to_two_stage_threshold_bytes") is not None:
                            one_to_two = int(car["one_to_two_stage_threshold_bytes"])
                        if qr_thresh is None and car.get("quick_reduce_threshold_bytes") is not None:
                            qr_thresh = int(car["quick_reduce_threshold_bytes"])
        if isinstance(self.profile, dict):
            if one_to_two is None and self.profile.get("one_to_two_stage_threshold_bytes") is not None:
                one_to_two = int(self.profile["one_to_two_stage_threshold_bytes"])
            if qr_thresh is None and self.profile.get("quick_reduce_threshold_bytes") is not None:
                qr_thresh = int(self.profile["quick_reduce_threshold_bytes"])
        return (
            524288 if one_to_two is None else int(one_to_two),
            1048576 if qr_thresh is None else int(qr_thresh),
        )

    def _apply_layer_micro_overlap(self, M_a, H, glue_us, ffn_us, shared_ffn_us, routed_us, comm_us=0.0, stream_event_graph=None):
        """
        Cross-operator L2/MALL warm activation residency & multi-stream overlap (R-05 / P1):
          1) Warm L2/MALL activation residency: sequential layer glue/norm/residual ops reuse
             producer activations resident in L2 + MALL when working set fits.
          2) Multi-stream overlap: when a valid `hsim.stream_event_graph.v1` DAG is present on
             `exec_graph` / `profile` (or passed directly), computes real critical-path savings
             via `_compute_stream_graph_overlap_us()` with zero hardcoded `0.65`.
             Only when absent/empty does it fall back to `0.65`, flagging
             `self._used_tbo_065_fallback = True` and recording disclosure
             `l4.tbo_heuristic_overlap_065`.
        """
        l2_saved_us = 0.0
        ms_saved_us = 0.0
        if self.l2_warm_residency and glue_us > 0.0:
            # L2 + MALL shared on-chip cache capacity derived dynamically from GPU spec / custom HW
            l2_mall_bytes = self._resolve_l2_mall_bytes()
            act_ws = max(1.0, float(M_a) * float(H) * 2.0 * 4.0)
            warm_hit = min(1.0, (0.35 * l2_mall_bytes) / act_ws)
            l2_bonus = max(0.0, min(0.5, float(self.profile.get("l2_warm_residency_bonus", 0.10))))
            l2_saved_us = glue_us * (l2_bonus * warm_hit)
            glue_us = max(0.0, glue_us - l2_saved_us)
        if self.multi_stream_overlap and shared_ffn_us > 0.0 and routed_us > 0.0:
            seg = stream_event_graph if stream_event_graph is not None else self._get_stream_event_graph()
            if _is_valid_stream_event_graph(seg):
                dag_saved = _compute_stream_graph_overlap_us(seg, shared_ffn_us, routed_us, comm_us=comm_us)
                ms_saved_us = min(dag_saved, max(0.0, ffn_us))
                self._used_tbo_065_fallback = False
            else:
                # Fallback heuristic when stream_event_graph is absent/empty (configurable via multi_stream_overlap_factor)
                ov_factor = max(0.0, min(1.0, float(self.profile.get("multi_stream_overlap_factor", 0.65))))
                ms_saved_us = min(shared_ffn_us, routed_us) * ov_factor
                self._used_tbo_065_fallback = True
                self._record_disclosure(
                    CODE_TBO_HEURISTIC_OVERLAP_065,
                    "heuristic",
                    f"缺少有效 stream_event_graph，多流共享专家/路由重叠使用可调重叠系数 {ov_factor:.2f}",
                    severity="major",
                    direction="uncertain",
                    affects=["moe_ffn_latency", "multi_stream_overlap"],
                    quantification={"fallback_factor": ov_factor, "ms_saved_us": round(ms_saved_us, 4)},
                    source="step_oracle._apply_layer_micro_overlap",
                )
            ffn_us = max(0.0, ffn_us - ms_saved_us)
        return glue_us, ffn_us, l2_saved_us, ms_saved_us

    def _eval_tbo_overlap_us(self, multi_arch, disp_us, comb_us, t_attn_shared, t_routed,
                             dispatch_bytes=0, combine_bytes=0, ep_n=8, topk=8):
        """Compute exposed MoE TBO communication time using analytic overlap or L1 Co-Sim (R-01)."""
        raw = disp_us + comb_us
        if getattr(self.cache, "enable_cosim", False) and hasattr(self.cache, "run_step_cosim") and (dispatch_bytes > 0 or combine_bytes > 0):
            try:
                rdma_gbps = self.profile.get("inter_node_nic_gbps")
                rdma_lat = self.profile.get("inter_node_rdma_lat_us")
                c_disp = self.cache.run_step_cosim(
                    multi_arch, compute_us=max(0.0, t_attn_shared * 0.5),
                    msg_bytes=max(4096, int(dispatch_bytes * 0.5)), mode="alltoall",
                    num_gpus=max(2, int(ep_n)), gpus_per_node=self.gpus_per_node,
                    topk=int(topk), rdma_bw_gbps=rdma_gbps, rdma_lat_us=rdma_lat,
                )
                c_comb = self.cache.run_step_cosim(
                    multi_arch, compute_us=max(0.0, t_routed * 0.5),
                    msg_bytes=max(4096, int(combine_bytes * 0.5)), mode="alltoall",
                    num_gpus=max(2, int(ep_n)), gpus_per_node=self.gpus_per_node,
                    topk=int(topk), rdma_bw_gbps=rdma_gbps, rdma_lat_us=rdma_lat,
                )
                d_active = float(c_disp.get("comm_active_us") or 0.0)
                c_active = float(c_comb.get("comm_active_us") or 0.0)
                d_ov_frac = min(1.0, max(0.0, float(c_disp.get("overlap_us") or 0.0) / d_active)) if d_active > 1e-6 else 0.0
                c_ov_frac = min(1.0, max(0.0, float(c_comb.get("overlap_us") or 0.0) / c_active)) if c_active > 1e-6 else 0.0
                d_hidden = min(disp_us * 0.5 * d_ov_frac, max(0.0, t_attn_shared * 0.5))
                c_hidden = min(comb_us * 0.5 * c_ov_frac, max(0.0, t_routed * 0.5))
                exposed_scaled = max(0.0, disp_us * 0.5 - d_hidden) + max(0.0, comb_us * 0.5 - c_hidden) + 0.25 * raw
                exposed_raw = float(c_disp["comm_exposed_us"]) + float(c_comb["comm_exposed_us"]) + 0.25 * raw
                return min(raw, max(exposed_raw, exposed_scaled))
            except Exception as exc:
                import warnings
                warnings.warn(f"[step_oracle] TBO Co-Sim failed (falling back to analytic overlap): {exc}", RuntimeWarning, stacklevel=2)
        exp_d = max(0.0, disp_us * 0.5 - t_attn_shared * 0.5) + disp_us * 0.25
        exp_c = max(0.0, comb_us * 0.5 - t_routed * 0.5) + comb_us * 0.25
        return min(raw, exp_d + exp_c)

    def _apply_persistent_straggler_mitigation(self, raw_skew: float):
        """Apply bounded dynamic-load-balancing mitigation under persistent MoE scheduling."""
        mode, excess_factor = self._resolve_moe_scheduling_mode()
        sk = float(raw_skew)
        if mode in ("persistent_tile", "persistent_ticket") and sk > 1.0:
            bounded_factor = max(0.35, min(1.0, float(excess_factor)))
            mitigated = max(1.0, 1.0 + (sk - 1.0) * bounded_factor)
            self._record_disclosure(
                "l4.moe_persistent_straggler_mitigation",
                "approximation",
                f"MoE 使用 {mode} 动态负载均衡调度，对 EP 路由偏斜超出 1.0 的 straggler 尾部按 bounded 系数 {bounded_factor:.2f} 缓解",
                severity="info",
                direction="optimistic",
                affects=["moe_straggler_skew", "moe_ffn_latency"],
                quantification={
                    "scheduling_mode": mode,
                    "excess_tail_factor": bounded_factor,
                    "sample_raw_skew": round(sk, 4),
                    "sample_mitigated_skew": round(mitigated, 4),
                },
                source="step_oracle._resolve_moe_routing",
            )
            return mitigated
        return sk

    def _resolve_moe_routing(self, total_tokens_padded, n_routed, topk, experts_per_gpu, skew_factor):
        """
        Resolve (active_exp_local, eff_tok_per_exp, straggler_skew) on the bottleneck EP rank.
        Uses first-principles Zipf + EPLB replica/LPT + Multinomial order statistics by default
        (when skew_factor is None), while honoring explicit numeric skew_factor overrides.
        """
        eplb_on = bool(self.profile.get("eplb_enabled", False))
        eplb_extra = int(self.profile.get("eplb_num_redundant_experts", 0)) if eplb_on else 0
        if skew_factor is None:
            zipf_alpha = float(self.profile.get("moe_zipf_alpha", 0.45))
            stats = compute_moe_routing_stats(
                num_tokens=int(total_tokens_padded),
                n_routed=int(n_routed),
                topk=int(topk),
                ep_size=max(1, int(self.ep_size)),
                zipf_alpha=zipf_alpha,
                eplb_enabled=eplb_on,
                eplb_redundant_experts=eplb_extra,
                experts_per_gpu_override=int(experts_per_gpu) if not eplb_on else 0,
            )
            raw_skew = float(stats["straggler_skew"])
            mit_skew = self._apply_persistent_straggler_mitigation(raw_skew)
            eff_tok = int(stats["eff_tok_per_exp"])
            if mit_skew < raw_skew and raw_skew > 0.0:
                eff_tok = max(1, int(math.ceil(eff_tok * (mit_skew / raw_skew))))
            return stats["active_exp_local"], eff_tok, mit_skew

        eff_routed = n_routed + max(0, eplb_extra)
        tot_routed = total_tokens_padded * topk
        avg_tok = tot_routed / float(eff_routed)
        p_act = 1.0 - math.pow(1.0 - topk / float(eff_routed), total_tokens_padded)
        active_exp_local = max(1, int(math.ceil(experts_per_gpu * p_act - 1e-9)))
        mit_skew = self._apply_persistent_straggler_mitigation(float(skew_factor))
        eff_tok = max(1, int(math.ceil((avg_tok / max(p_act, 1e-6)) * mit_skew)))
        return active_exp_local, eff_tok, mit_skew

    def _resolve_moe_rank_ratios(self, total_tokens_padded, n_routed, topk, ep_ranks, skew_factor):
        """Return descending per-rank MoE load ratios (len=ep_ranks, max=1.0) for Hybrid-Clock Ledger."""
        r_n = max(1, int(ep_ranks))
        if r_n == 1 or int(n_routed or 0) <= 0:
            return [1.0] * r_n
        eplb_on = bool(self.profile.get("eplb_enabled", False))
        eplb_extra = int(self.profile.get("eplb_num_redundant_experts", 0)) if eplb_on else 0
        if skew_factor is None:
            zipf_alpha = float(self.profile.get("moe_zipf_alpha", 0.45))
            stats = compute_moe_routing_stats(
                num_tokens=int(max(1, total_tokens_padded)),
                n_routed=int(n_routed),
                topk=int(max(1, topk)),
                ep_size=r_n,
                zipf_alpha=zipf_alpha,
                eplb_enabled=eplb_on,
                eplb_redundant_experts=eplb_extra,
            )
            ratios = list(stats.get("per_rank_load_ratios") or [])
            if len(ratios) == r_n:
                return [float(x) for x in ratios]
        sk = max(1.0, float(skew_factor or 1.25))
        # Bottleneck rank = 1.0; remaining ranks share (R - sk) / (R - 1) linearly tapered
        mean_rem = max(0.2, (float(r_n) - sk) / float(max(1, r_n - 1))) / sk
        mean_rem = min(0.98, mean_rem)
        if r_n == 2:
            return [1.0, mean_rem]
        spread = min(0.25 * mean_rem, max(0.0, 1.0 - mean_rem) * 0.4)
        out = [1.0]
        for idx in range(r_n - 1):
            u = 1.0 - 2.0 * (float(idx) / float(max(1, r_n - 2)))
            out.append(max(0.15, min(1.0, mean_rem + spread * u)))
        return out

    def _sim_tp_allreduce(self, multi_arch, ar_bytes, tokens_per_rank=0, hidden_dim=0):
        """
        Simulate TP AllReduce with QuickReduce inline quantization (NONE / INT4 / FP4 / INT3)
        and activation threshold (default 1 MB per AMD ROCm QuickReduce specification),
        passing exact `num_gpus=tp_gpus` directly to Layer 2's xGMI3 / multi-node RDMA model.
        """
        qr_quant = str(self.profile.get("quick_reduce_quant", "none") or "none").lower()
        one_to_two_thresh, qr_thresh = self._resolve_custom_ar_thresholds()
        tp_gpus = max(2, self.attn_tp if self.attn_tp > 1 else self.active_gpus)
        arch = self.gpu["single_arch"]
        cus = self.gpu["cus"]
        io_meta = {
            "phase": "allreduce",
            "hidden_dim": int(hidden_dim or self.model.get("H", 7168)),
            "tokens_per_rank": int(tokens_per_rank or 0),
            "dtype": "bf16",
            "one_to_two_stage_threshold_bytes": int(one_to_two_thresh),
            "quick_reduce_threshold_bytes": int(qr_thresh),
        }

        if qr_quant in ("int4", "fp4", "int3") and ar_bytes >= qr_thresh:
            if qr_quant == "int3":
                comp_ratio = 4.0 / 16.0
                codec_valu = 10
            else:
                comp_ratio = 5.0 / 16.0
                codec_valu = 6
            eff_bytes = max(16384, int(round(ar_bytes * comp_ratio)))
            # TwoShot QuickReduce compresses only the xGMI wire payload (`eff_bytes`);
            # local HBM still streams uncompressed input/output and the inline block-32 codec
            # quantizes/dequantizes all `(1 + 1/tp_gpus) * ar_bytes` elements across RS + AG phases.
            codec_bytes = max(16384, int(round(ar_bytes * (1.0 + 1.0 / float(tp_gpus)))))
            codec_us = self._glue_stream(
                arch, codec_bytes, valu_per_line=codec_valu * 2, cus=cus, tag=f"qr_{qr_quant}_codec"
            )
            barrier_us = self._call_xgmi_comm(multi_arch, 64, mode="xgpu_barrier", num_gpus=tp_gpus)
            comm_us = self._call_xgmi_comm(multi_arch, eff_bytes, mode="allreduce", num_gpus=tp_gpus, metadata=io_meta)
            return comm_us + codec_us + barrier_us
        return self._call_xgmi_comm(multi_arch, max(16384, int(ar_bytes)), mode="allreduce", num_gpus=tp_gpus, metadata=io_meta)

    def _sim_tp_allreduce_uncovered_only(self, multi_arch, ar_bytes):
        """Return ONLY QuickReduce auxiliary overhead (codec + 64B barrier) when wire AllReduce is owned by Stage 4e."""
        qr_quant = str(self.profile.get("quick_reduce_quant", "none") or "none").lower()
        _, qr_thresh = self._resolve_custom_ar_thresholds()
        if qr_quant not in ("int4", "fp4", "int3") or ar_bytes < qr_thresh:
            return 0.0
        tp_gpus = max(2, self.attn_tp if self.attn_tp > 1 else self.active_gpus)
        arch = self.gpu["single_arch"]
        cus = self.gpu["cus"]
        codec_valu = 10 if qr_quant == "int3" else 6
        codec_bytes = max(16384, int(round(ar_bytes * (1.0 + 1.0 / float(tp_gpus)))))
        codec_us = self._glue_stream(
            arch, codec_bytes, valu_per_line=codec_valu * 2, cus=cus, tag=f"qr_{qr_quant}_codec"
        )
        barrier_us = self._call_xgmi_comm(multi_arch, 64, mode="xgpu_barrier", num_gpus=tp_gpus)
        return codec_us + barrier_us

    def _sim_ep_alltoall(self, multi_arch, payload_bytes, ep_n, topk=8, phase="dispatch", tokens_per_rank=0, hidden_dim=0, dtype="bf16"):
        b = max(16384, int(payload_bytes))
        io_meta = {
            "phase": str(phase or "dispatch"),
            "hidden_dim": int(hidden_dim or self.model.get("H", 7168)),
            "num_experts": int(self.model.get("n_routed", 256) or 256),
            "tokens_per_rank": int(tokens_per_rank or 0),
            "dtype": str(dtype or "bf16"),
            "dispatch_dtype": str(dtype) if str(phase or "dispatch") == "dispatch" else self._resolve_dispatch_quant()[0],
            "combine_dtype": str(self.profile.get("mori_quant", "bf16") or "bf16"),
            "eplb_enabled": bool(self.profile.get("eplb_enabled", False)),
        }
        io_mode = getattr(self.cache, "io_mode", "scalar")
        if getattr(self.cache, "oracle_mode", "") == "fast" or io_mode == "microarch":
            return self._call_xgmi_comm(multi_arch, b, mode="alltoall", num_gpus=ep_n, topk=topk, metadata=io_meta)
        bq = _snap_grid(b, _COMM_GRID)
        return self._call_xgmi_comm(multi_arch, bq, mode="alltoall", num_gpus=ep_n, topk=topk, metadata=io_meta) * (0.25 + 0.75 * (b / float(bq)))

    def _sim_mla_decode_op(self, dec_seqs_rank, dec_q_len, hl, local_dec_kv, kv_lora, qk_rope, v_dim, kv_bpe, fused_mla, co_override=""):
        g = self.gpu
        arch = g["single_arch"]
        cus = g["cus"]
        use_mtp_co = (dec_q_len > 1 and g["mla_decode_mtp"] != g["mla_decode"])
        mla_co = co_override or (g["mla_decode_mtp"] if use_mtp_co else g["mla_decode"])
        qh = 16 if ("qh16" in os.path.basename(str(mla_co)).lower() or use_mtp_co) else g["mla_qh"]
        q_tile_mult = max(1, int(math.ceil(dec_q_len / 4.0)))
        head_groups = max(1, hl // qh)
        base_ctas = max(1, dec_seqs_rank * q_tile_mult * head_groups)
        tot_kv = max(1, int(math.ceil(local_dec_kv / float(g["mla_base_kv"]))))
        kv_splits = min(32, max(1, cus // base_ctas), max(1, tot_kv // 2))
        if not fused_mla:
            # Unfused Triton split-KV decode cannot keep stage1->stage2 persistent in LDS;
            # splits KV across CUs and materializes full FP32 partial outputs + LSE to HBM.
            kv_splits = max(kv_splits, min(8, max(2, cus // max(1, base_ctas))))
        kv_iters = max(1, int(math.ceil(tot_kv / float(kv_splits))))
        gdim = (dec_seqs_rank * q_tile_mult, head_groups, kv_splits)
        kv_prec = "fp8" if kv_bpe <= 1.05 else "bf16"
        meta = {
            "op_type": "mla_decode",
            "seqs": int(dec_seqs_rank),
            "q_len": int(dec_q_len),
            "heads_local": int(hl),
            "head_groups": int(head_groups),
            "kv_len": int(local_dec_kv),
            "kv_lora": int(kv_lora),
            "qk_rope": int(qk_rope),
            "kv_bpe": float(kv_bpe),
            "precision": kv_prec,
        }
        _role_mla = "mla_decode_mtp" if use_mtp_co else "mla_decode"
        res_b = self._resolve_operator_backend(_role_mla, "mla_decode", kv_prec, meta)
        if res_b.get("supported") and res_b.get("backend"):
            meta["backend"] = res_b["backend"]
        if kv_splits > 1:
            # Fused persistent MLA stores BF16 partial V (v_dim*2 B); unfused Triton stores FP32 partial latent (kv_lora*4 B)
            partial_bytes = (
                dec_seqs_rank * dec_q_len * hl * kv_lora * 4 * kv_splits
                if not fused_mla
                else dec_seqs_rank * dec_q_len * hl * v_dim * 2 * kv_splits
            )
            return self.cache.run_mla_stage1_stage2_persistent(
                arch, mla_co, base_ctas * kv_splits, 4, kv_iters,
                partial_bytes, cus=cus, grid_dim=gdim, op_meta=meta
            )
        return self.cache.run_real_co(
            arch, mla_co, base_ctas, 4, kv_iters, scale_ctas_cap=cus,
            sharing_mode="mla-stage1", grid_dim=gdim, op_meta=meta
        )["us"]

    def _sim_fmha_prefill_op(self, pf_tok_rank, pf_kv_len, hl, kvl, qk_dim, v_dim, kv_bpe, prefill_co):
        g = self.gpu
        arch = g["single_arch"]
        cus = g["cus"]
        q_blocks = max(1, int(math.ceil(pf_tok_rank / 128.0)))
        fmha_ctas = max(1, q_blocks * hl)
        eff_pf_kv = max(pf_kv_len, pf_tok_rank)
        kv_iters = max(1, int(math.ceil((eff_pf_kv * 0.5) / 64.0)))
        co_l = os.path.basename(str(prefill_co)).lower()
        fmha_prec = "fp8" if ("fp8" in co_l or "f8" in co_l or "i8fp8" in co_l) else "bf16"
        meta = {
            "op_type": "fmha_prefill",
            "pf_tokens": int(pf_tok_rank),
            "pf_kv_len": int(eff_pf_kv),
            "heads_local": int(hl),
            "kv_heads_local": int(kvl),
            "qk_dim": int(qk_dim),
            "v_dim": int(v_dim),
            "kv_bpe": float(kv_bpe),
            "precision": fmha_prec,
        }
        res_b = self._resolve_operator_backend("fmha_prefill", "fmha_prefill", fmha_prec, meta)
        if res_b.get("supported") and res_b.get("backend"):
            meta["backend"] = res_b["backend"]
        return self.cache.run_real_co(
            arch, prefill_co, fmha_ctas, 4, kv_iters, scale_ctas_cap=cus, op_meta=meta
        )["us"]

    def _can_use_tbo(self, dec_seqs_rank, pf_tok_rank, dec_q_len=1):
        p = self.profile
        dbo_on = bool(p.get("dbo_enabled", False))
        tbo_on = bool(p.get("tbo_enabled", False)) and (p.get("mori_overlap_mode", "serial") == "tbo-sdma")
        if not (tbo_on or dbo_on):
            return False
        if dbo_on and not tbo_on:
            thresh = int(p.get("dbo_decode_token_threshold", 32) or 32)
            return (dec_seqs_rank * max(1, dec_q_len) + pf_tok_rank) >= thresh
        min_bs = int(p.get("tbo_min_batch_size", 2))
        return (dec_seqs_rank + (1 if pf_tok_rank > 0 else 0)) >= min_bs

    def _eval_graph_layer(self, ops, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                          pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor,
                          total_tokens_padded_rank=None,
                          skip_strict_comm_for_lockstep=False):
        """
        Execute a layer's traced operator DAG (schema v1.1/v1.2) node by node, honoring
        orthogonal 3D parallelism (attn_tp x dp x ep x moe_tp), exact `.co` bindings (decode + prefill),
        per-component weight precision, unfused custom_ops, aiter_fp8bmm, fused_decode_mla,
        EPLB redundant experts, and TBO/DBO overlap.
        """
        g = self.gpu
        m = self.model
        arch = g["single_arch"]
        multi_arch = g["multi_arch"]
        cus = g["cus"]
        dp_ranks = self.dp_size
        ep_size = self.ep_size
        H_model = int(m.get("H", 7168))
        mori_quant = self.profile.get("mori_quant", "bf16")

        if dp_ranks <= 1:
            dec_seqs_rank = dec_seqs
            pf_tok_rank = pf_tokens
            M_a = max(1, total_tokens_padded)
        else:
            dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else (max(1, int(math.ceil(dec_seqs / float(dp_ranks)))) if dec_seqs > 0 else 0)
            pf_tok_rank = pf_tok_max_rank
            # DP>1: use the per-rank HIP Graph bucket-padded token count when provided
            # (Review M-01); fall back to unpadded per-rank tokens otherwise.
            if total_tokens_padded_rank is not None:
                M_a = max(1, int(total_tokens_padded_rank))
            else:
                M_a = max(1, dec_seqs_rank * dec_q_len + pf_tok_rank)

        proj_us = attn_us = ffn_us = glue_us = comm_us = 0.0
        uncovered_comm_us = 0.0
        disp_us = comb_us = shared_ffn_us = routed_us = 0.0
        fmoe_s1_us = fmoe_s2_us = 0.0
        active_exp_local = 0
        moe_straggler_skew = 1.0
        tbo_active = False
        comm_skipped_for_lockstep = bool(skip_strict_comm_for_lockstep)
        has_collective_comm = any(
            o.get("op_type") in (
                "comm_ep_dispatch", "comm_ep_combine",
                "comm_tp_allreduce", "comm_dp_allgather", "comm_tp_reduce_scatter",
            )
            for o in ops
        )

        has_explicit_s2 = any(o.get("op_type") == "fmoe_s2" for o in ops)
        has_mori_quant_glue = any("mori_fp8" in o.get("name", "") for o in ops)
        has_unfused_mla_glue = any(o.get("name", "").startswith("mla_unfused_") for o in ops)
        dsa_topk = int(m.get("dsa_topk_tokens", 0) or 0)
        eff_dec_kv_len = min(dec_kv_len, dsa_topk) if (dsa_topk > 0 and dec_kv_len > dsa_topk) else dec_kv_len
        default_kv_bpe = float(m.get("kv_dtype_bytes", 1.0 if m["attn_type"] == "mla" else 2.0))

        def _eval_one_op(op):
            otype = op["op_type"]
            pr = op.get("params", {})
            op_name = str(op.get("name") or "")
            co_override = op.get("bound_co", "")
            prefill_co = op.get("bound_prefill_co") or g["fmha_prefill"]
            # Read-only lookup from Extraction-Time Kernel Lock (R-09 safe: accesses injected oracle attribute)
            kl_tbl = getattr(self.cache, "kernel_lock", None)
            lk_ent = None
            if kl_tbl is not None and hasattr(kl_tbl, "lookup") and op_name:
                lk_phase = "prefill" if (pf_tok_rank > 0 and dec_seqs_rank == 0) else "decode"
                lk_ent = kl_tbl.lookup(op_name, phase=lk_phase, m_tokens=max(1, int(M_a)))
                if lk_ent is not None:
                    pk = lk_ent.primary_kernel
                    if pk is not None and pk.co_path:
                        if lk_phase == "prefill" and otype in ("mla_attn", "gqa_attn"):
                            prefill_co = pk.co_path
                        else:
                            co_override = pk.co_path
                    if lk_phase == "decode" and otype in ("mla_attn", "gqa_attn"):
                        lk_pf = kl_tbl.lookup(op_name, phase="prefill", m_tokens=max(1, int(pf_tok_rank or M_a)))
                        if lk_pf is not None and lk_pf.primary_kernel and lk_pf.primary_kernel.co_path:
                            prefill_co = lk_pf.primary_kernel.co_path

            d_proj = d_attn = d_ffn = d_glue = d_comm = d_uncovered_comm = 0.0
            d_disp = d_comb = d_shared_ffn = d_routed = 0.0
            d_s1 = d_s2 = 0.0
            d_active_exp = None
            d_skew = None

            l3_geom = op.get("prefill_launch_geometry") if (pf_tok_rank > 0 and dec_seqs_rank == 0 and op.get("prefill_launch_geometry")) else op.get("launch_geometry")
            if lk_ent is not None and lk_ent.primary_kernel is not None:
                _pk_tile = getattr(lk_ent.primary_kernel, "tile", None)
                if isinstance(_pk_tile, (list, tuple)) and len(_pk_tile) >= 3 and all(int(x) > 0 for x in _pk_tile[:3]):
                    l3_geom = dict(l3_geom) if isinstance(l3_geom, dict) else {}
                    l3_geom["tile"] = [int(_pk_tile[0]), int(_pk_tile[1]), int(_pk_tile[2])]
                    if int(getattr(lk_ent.primary_kernel, "num_warps", 0) or 0) > 0:
                        l3_geom["waves_per_block"] = int(lk_ent.primary_kernel.num_warps)
                    l3_geom["source"] = "kernel_lock"
            m_mult = float(pr.get("m_multiplier", 1.0) or 1.0)
            M_op = max(1, int(round(M_a * m_mult))) if m_mult != 1.0 else M_a
            if otype == "gemm":
                t = self._sim_gemm(
                    M_op, pr["N"], pr["K"], co_override=co_override,
                    precision=pr.get("precision"), weight_bpe=pr.get("weight_bpe"),
                    l3_launch_geom=l3_geom,
                )
                if "shared_expert" in op["name"]:
                    d_shared_ffn += t
                    d_ffn += t
                elif any(k in op["name"] for k in ("dense_", "moe_router")):
                    d_ffn += t
                else:
                    d_proj += t
            elif otype == "bmm":
                d_proj += self._sim_bmm(
                    pr.get("B_heads", 1), M_op, pr["N"], pr["K"], co_override=co_override,
                    precision=pr.get("precision"), weight_bpe=pr.get("weight_bpe")
                )
            elif otype == "mla_absorb":
                hl = pr["heads_local"]
                fp8bmm_on = pr.get("aiter_fp8bmm", self.profile.get("aiter_fp8bmm", True))
                op_prec = pr.get("precision")
                op_wbpe = pr.get("weight_bpe")
                if pf_tok_rank > 0 and dec_seqs_rank == 0:
                    d_proj += self._sim_gemm(
                        M_a, hl * (pr["qk_nope"] + pr["v_dim"]), pr["kv_lora"],
                        co_override=co_override, precision=op_prec, weight_bpe=op_wbpe,
                        l3_launch_geom=l3_geom,
                    )
                else:
                    # When aiter_fp8bmm is disabled, W_UK/W_UV absorb BMMs fall back to BF16 (prefer locked BF16 BMM)
                    bmm_prec = op_prec if fp8bmm_on else "bf16"
                    bmm_wbpe = op_wbpe if fp8bmm_on else 2.0
                    if fp8bmm_on:
                        bmm_co = co_override
                    else:
                        _bf16_bmm = (
                            kl_tbl.lookup("mla_w_vc_bmm", phase="decode", m_tokens=max(1, int(M_a)))
                            if (kl_tbl is not None and hasattr(kl_tbl, "lookup"))
                            else None
                        )
                        bmm_co = (_bf16_bmm.primary_kernel.co_path if (_bf16_bmm is not None and _bf16_bmm.primary_kernel and _bf16_bmm.primary_kernel.co_path) else "")
                    d_proj += (
                        self._sim_bmm(hl, M_a, pr["kv_lora"], pr["qk_nope"], co_override=bmm_co, precision=bmm_prec, weight_bpe=bmm_wbpe)
                        + self._sim_bmm(hl, M_a, pr["v_dim"], pr["kv_lora"], co_override=bmm_co, precision=bmm_prec, weight_bpe=bmm_wbpe)
                    )
            elif otype == "mla_attn":
                hl = pr["heads_local"]
                kv_lora = int(pr.get("kv_lora", m.get("kv_lora", 512)))
                qk_nope = int(pr.get("qk_nope", m.get("qk_nope", 128)))
                qk_rope = int(pr.get("qk_rope", m.get("qk_rope", 64)))
                v_dim = int(pr.get("v_dim", m.get("v_dim", 128)))
                kv_bpe = float(pr.get("kv_bpe", default_kv_bpe))
                op_dsa = int(pr.get("dsa_topk_tokens", dsa_topk) or 0)
                local_dec_kv = min(dec_kv_len, op_dsa) if (op_dsa > 0 and dec_kv_len > op_dsa) else eff_dec_kv_len
                if dec_seqs_rank > 0:
                    fused_mla = bool(pr.get("fused_decode_mla", self.profile.get("fused_decode_mla", True)))
                    dec_t = self._sim_mla_decode_op(
                        dec_seqs_rank, dec_q_len, hl, local_dec_kv, kv_lora, qk_rope, v_dim, kv_bpe,
                        fused_mla=fused_mla, co_override=co_override
                    )
                    if (not fused_mla) and (not has_unfused_mla_glue):
                        dec_tok_rank = dec_seqs_rank * dec_q_len
                        d_glue += self._glue_stream(
                            arch, dec_tok_rank * hl * (kv_lora + qk_rope) * 4, valu_per_line=4, cus=cus, tag="mla_unfused_q_concat"
                        )
                        d_glue += self._glue_stream(
                            arch, dec_tok_rank * hl * kv_lora * 4, valu_per_line=4, cus=cus, tag="mla_unfused_out_transpose"
                        )
                    d_attn += dec_t
                if pf_tok_rank > 0:
                    d_attn += self._sim_fmha_prefill_op(
                        pf_tok_rank, pf_kv_len, hl, hl, qk_nope + qk_rope, v_dim, kv_bpe, prefill_co
                    )
            elif otype == "gqa_attn":
                hl = pr["heads_local"]
                kvl = pr["kv_heads_local"]
                hd = int(pr.get("head_dim", m.get("head_dim", 128)))
                kv_bpe = float(pr.get("kv_bpe", default_kv_bpe))
                if dec_seqs_rank > 0:
                    pa_ctas = max(1, dec_seqs_rank * kvl * max(1, dec_q_len))
                    kv_iters = max(1, int(math.ceil(dec_kv_len / 16.0)))
                    pa_meta = {
                        "op_type": "gqa_decode",
                        "seqs": int(dec_seqs_rank),
                        "q_len": int(dec_q_len),
                        "heads_local": int(hl),
                        "kv_heads_local": int(kvl),
                        "head_dim": hd,
                        "kv_len": int(dec_kv_len),
                        "kv_bpe": kv_bpe,
                        "precision": "fp8" if kv_bpe <= 1.05 else "bf16",
                    }
                    _res_pa = self._resolve_operator_backend("paged_attn", "gqa_decode", pa_meta["precision"], pa_meta)
                    if _res_pa.get("supported") and _res_pa.get("backend"):
                        pa_meta["backend"] = _res_pa["backend"]
                    d_attn += self.cache.run_real_co(
                        arch, co_override or g["paged_attn"], pa_ctas, 4, kv_iters, scale_ctas_cap=cus, op_meta=pa_meta
                    )["us"]
                if pf_tok_rank > 0:
                    d_attn += self._sim_fmha_prefill_op(
                        pf_tok_rank, pf_kv_len, hl, kvl, hd, hd, kv_bpe, prefill_co
                    )
            elif otype == "topk":
                topk_ctas = max(1, int(math.ceil(M_a / 12.0)))
                topk_meta = {"op_type": "topk", "M": int(M_a), "n_routed": int(pr.get("n_routed", m["n_routed"])), "topk": int(pr.get("topk", m["topk"]))}
                _res_tk = self._resolve_operator_backend("topk", "topk", "bf16", topk_meta)
                if _res_tk.get("supported") and _res_tk.get("backend"):
                    topk_meta["backend"] = _res_tk["backend"]
                d_ffn += self.cache.run_real_co(
                    arch, co_override or g["topk"], topk_ctas, 4, 1, scale_ctas_cap=cus, op_meta=topk_meta
                )["us"]
            elif otype == "fmoe":
                n_r, topk, exp_gpu, inter_l, H = pr["n_routed"], pr["topk"], pr["experts_per_gpu"], pr["moe_inter_local"], pr["H"]
                moe_prec, moe_wb = self._resolve_precision("moe", prec_override=pr.get("precision"), bpe_override=pr.get("weight_bpe"))
                d_active_exp, eff_tok, d_skew = self._resolve_moe_routing(
                    total_tokens_padded, n_r, topk, exp_gpu, skew_factor
                )
                fm, fgu, fk = g.get("fmoe_tile", (32, 256, 128))
                if lk_ent is not None and isinstance(lk_ent.dispatch, dict) and int(lk_ent.dispatch.get("block_m") or 0) > 0:
                    fm = int(lk_ent.dispatch["block_m"])
                elif pr.get("aiter_fmoe_block_m"):
                    fm = int(pr["aiter_fmoe_block_m"])
                m_tiles = max(1, int(math.ceil(eff_tok / float(fm))))
                fmoe_co = self._select_fmoe_co(moe_prec, stage=1, co_override=co_override)
                bn_co = os.path.basename(fmoe_co).lower()
                fused_gu = bool(g.get("fmoe_s1_fused_gu", True)) and ("g1u0" not in bn_co) and ("g1u1" in bn_co or "subgu" in bn_co)
                fmoe_ctas_s1, _ = compute_moe_stage1_ctas(
                    d_active_exp, m_tiles, inter_l, fgu,
                    fused_gate_up_per_tile=fused_gu,
                    co_name=fmoe_co,
                )
                moe_backend = self._resolve_moe_backend(moe_prec)
                s1_meta = {
                    "op_type": "fmoe",
                    "stage": 1,
                    "active_exp": int(d_active_exp),
                    "eff_tok_per_exp": int(eff_tok),
                    "moe_inter_local": int(inter_l),
                    "H": int(H),
                    "tile_bm": int(fm),
                    "precision": moe_prec,
                    "moe_backend": moe_backend,
                    "weight_bpe": moe_wb,
                    "act_bpe": 1.0 if moe_prec in ("fp8", "int8") else 2.0,
                }
                _res_moe = self._resolve_operator_backend("", "fmoe", moe_prec, s1_meta)
                if _res_moe.get("supported") and _res_moe.get("backend"):
                    s1_meta["backend"] = _res_moe["backend"]
                t_moe_s1 = self.cache.run_real_co(
                    arch, fmoe_co, fmoe_ctas_s1, 4,
                    max(1, int(math.ceil(H / float(fk)))), scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles, d_active_exp, 1), op_meta=s1_meta
                )["us"]
                t_moe_s2 = 0.0
                _locked_1stage = bool(lk_ent is not None and isinstance(lk_ent.dispatch, dict) and lk_ent.dispatch.get("run_1stage"))
                if (not has_explicit_s2) and (not _locked_1stage) and self.profile.get("aiter_fmoe_2stage", g.get("fmoe_2stage", True)):
                    s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                    m_tiles_s2 = max(1, int(math.ceil(eff_tok / float(s2m))))
                    n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                    s2_lk = (
                        kl_tbl.lookup("aiter_fmoe_fp8_stage2", phase=lk_phase, m_tokens=max(1, int(M_a)))
                        if (kl_tbl is not None and hasattr(kl_tbl, "lookup"))
                        else None
                    )
                    s2_co_ov = (
                        s2_lk.primary_kernel.co_path
                        if (s2_lk is not None and s2_lk.primary_kernel and s2_lk.primary_kernel.co_path)
                        else ""
                    )
                    s2_co = self._select_fmoe_co(moe_prec, stage=2, co_override=s2_co_ov)
                    s2_meta = {
                        "op_type": "fmoe",
                        "stage": 2,
                        "active_exp": int(d_active_exp),
                        "eff_tok_per_exp": int(eff_tok),
                        "moe_inter_local": int(inter_l),
                        "H": int(H),
                        "tile_bm": int(s2m),
                        "precision": moe_prec,
                        "moe_backend": moe_backend,
                        "weight_bpe": moe_wb,
                        "act_bpe": 1.0 if moe_prec in ("fp8", "int8") else 2.0,
                    }
                    _res_moe2 = self._resolve_operator_backend("", "fmoe", moe_prec, s2_meta)
                    if _res_moe2.get("supported") and _res_moe2.get("backend"):
                        s2_meta["backend"] = _res_moe2["backend"]
                    t_moe_s2 = self.cache.run_real_co(
                        arch, s2_co, d_active_exp * m_tiles_s2 * n_tiles_s2, 4,
                        max(1, int(math.ceil(inter_l / float(s2k)))), scale_ctas_cap=cus,
                        sharing_mode="moe-decode", grid_dim=(m_tiles_s2, d_active_exp, 1), op_meta=s2_meta
                    )["us"]
                d_s1 += t_moe_s1
                d_s2 += t_moe_s2
                d_routed += (t_moe_s1 + t_moe_s2)
                d_ffn += (t_moe_s1 + t_moe_s2)
                if not has_mori_quant_glue and self.is_ep:
                    if mori_quant == "fp8-blockwise":
                        d_glue += self._glue_stream(arch, M_a * topk * H * 2, valu_per_line=12, cus=cus, tag="mori_fp8_blockwise")
                    elif mori_quant == "fp8-direct-cast":
                        d_glue += self._glue_stream(arch, M_a * topk * H * 2, valu_per_line=3, cus=cus, tag="mori_fp8_direct_cast")
            elif otype == "fmoe_s2":
                # When AITER get_2stage_cfgs selects 1-stage fused MoE (e.g. M>=64), stage2 is already fused into stage1
                if lk_ent is not None and isinstance(lk_ent.dispatch, dict) and lk_ent.dispatch.get("fused_into_1stage"):
                    return (
                        d_proj, d_attn, d_ffn, d_glue, d_comm, d_uncovered_comm,
                        d_disp, d_comb, d_shared_ffn, d_routed, d_s1, d_s2, d_active_exp, d_skew,
                    )
                n_r, topk, exp_gpu, inter_l, H = pr["n_routed"], pr["topk"], pr["experts_per_gpu"], pr["moe_inter_local"], pr["H"]
                moe_prec, moe_wb = self._resolve_precision("moe", prec_override=pr.get("precision"), bpe_override=pr.get("weight_bpe"))
                moe_backend = self._resolve_moe_backend(moe_prec)
                d_active_exp, eff_tok, d_skew = self._resolve_moe_routing(
                    total_tokens_padded, n_r, topk, exp_gpu, skew_factor
                )
                s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                m_tiles_s2 = max(1, int(math.ceil(eff_tok / float(s2m))))
                n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                s2_co = self._select_fmoe_co(moe_prec, stage=2, co_override=co_override)
                s2_meta = {
                    "op_type": "fmoe",
                    "stage": 2,
                    "active_exp": int(d_active_exp),
                    "eff_tok_per_exp": int(eff_tok),
                    "moe_inter_local": int(inter_l),
                    "H": int(H),
                    "tile_bm": int(s2m),
                    "precision": moe_prec,
                    "moe_backend": moe_backend,
                    "weight_bpe": moe_wb,
                    "act_bpe": 1.0 if moe_prec in ("fp8", "int8") else 2.0,
                }
                _res_moe2 = self._resolve_operator_backend("", "fmoe", moe_prec, s2_meta)
                if _res_moe2.get("supported") and _res_moe2.get("backend"):
                    s2_meta["backend"] = _res_moe2["backend"]
                t_moe_s2 = self.cache.run_real_co(
                    arch, s2_co,
                    d_active_exp * m_tiles_s2 * n_tiles_s2, 4,
                    max(1, int(math.ceil(inter_l / float(s2k)))), scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles_s2, d_active_exp, 1), op_meta=s2_meta
                )["us"]
                d_s2 += t_moe_s2
                d_routed += t_moe_s2
                d_ffn += t_moe_s2
            elif otype == "glue":
                phase = pr.get("phase", "all")
                if phase == "decode_only":
                    if dec_seqs_rank > 0:
                        glue_toks = dec_seqs_rank * dec_q_len
                        d_glue += self._glue_stream(
                            arch, glue_toks * pr["bytes_per_tok"], valu_per_line=pr.get("valu_per_line", 4), cus=cus, tag=pr.get("tag", op["name"])
                        )
                else:
                    glue_toks = M_op
                    d_glue += self._glue_stream(
                        arch, glue_toks * pr["bytes_per_tok"], valu_per_line=pr.get("valu_per_line", 4), cus=cus, tag=pr.get("tag", op["name"])
                    )
            elif otype == "comm_ep_dispatch":
                if not comm_skipped_for_lockstep:
                    ep_n = max(2, int(pr.get("ngpu", ep_size)))
                    disp_dtype, disp_bpe = self._resolve_dispatch_quant(pr)
                    b = int(M_a * pr["topk"] * pr["H"] * disp_bpe * ((ep_n - 1.0) / float(ep_n)))
                    d_disp += self._sim_ep_alltoall(
                        multi_arch, b, ep_n, topk=int(pr.get("topk", m.get("topk", 8))),
                        phase="dispatch", tokens_per_rank=int(M_a), hidden_dim=int(pr["H"]), dtype=disp_dtype,
                    )
            elif otype == "comm_ep_combine":
                if not comm_skipped_for_lockstep:
                    ep_n = max(2, int(pr.get("ngpu", ep_size)))
                    bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
                    b = int(M_a * pr["topk"] * pr["H"] * bpe * ((ep_n - 1.0) / float(ep_n)))
                    d_comb += self._sim_ep_alltoall(
                        multi_arch, b, ep_n, topk=int(pr.get("topk", m.get("topk", 8))),
                        phase="combine", tokens_per_rank=int(M_a), hidden_dim=int(pr["H"]), dtype=mori_quant,
                    )
            elif otype == "comm_tp_allreduce":
                b = M_a * pr["bytes_per_tok"]
                if comm_skipped_for_lockstep:
                    u_ar = self._sim_tp_allreduce_uncovered_only(multi_arch, b)
                    d_uncovered_comm += u_ar
                    d_comm += u_ar
                else:
                    d_comm += self._sim_tp_allreduce(multi_arch, b, tokens_per_rank=int(M_a), hidden_dim=int(pr.get("H", H_model)))
            elif otype in ("comm_dp_allgather", "comm_tp_reduce_scatter"):
                if not comm_skipped_for_lockstep:
                    ngpu = max(2, int(pr.get("ngpu", self.active_gpus)))
                    b = max(16384, int(M_a * pr.get("bytes_per_tok", H_model * 2) * ((ngpu - 1.0) / float(ngpu))))
                    d_comm += 0.5 * self._call_xgmi_comm(
                        multi_arch, b, mode="allreduce", num_gpus=ngpu,
                        metadata={
                            "phase": "allgather" if otype == "comm_dp_allgather" else "reduce_scatter",
                            "tokens_per_rank": int(M_a),
                            "hidden_dim": int(pr.get("H", H_model)),
                            "dtype": "bf16",
                        },
                    )
            elif otype in (
                "activation", "norm", "rope", "kv_cache", "quant", "dequant",
                "sampling", "dsa_indexer", "indexer", "moe_align", "moe_permute",
                "embedding", "attention", "flash_attention",
            ):
                # Extended catalog operators (TileLang/ATOM/ROCm libs) from traced DAGs
                cp = dict(pr)
                if otype in ("activation", "norm", "quant", "dequant", "moe_align", "moe_permute"):
                    cp.setdefault("M", int(M_a))
                elif otype == "rope":
                    cp.setdefault("tokens", int(M_a))
                    cp.setdefault("n_heads", int(pr.get("n_heads", m.get("n_heads", 64))))
                elif otype == "kv_cache":
                    cp.setdefault("seqs", int(dec_seqs_rank if dec_seqs_rank > 0 else M_a))
                    cp.setdefault("q_len", int(dec_q_len))
                elif otype in ("dsa_indexer", "indexer"):
                    cp.setdefault("M", int(M_a))
                    cp.setdefault("H", int(m.get("H", 7168)))
                elif otype == "embedding":
                    cp.setdefault("tokens", int(M_a))
                    cp.setdefault("H", int(m.get("H", 7168)))
                elif otype == "sampling":
                    cp.setdefault("M", int(max(1, dec_seqs_rank if dec_seqs_rank > 0 else M_a)))
                elif otype in ("attention", "flash_attention"):
                    cp.setdefault("pf_tokens", int(max(1, pf_tok_rank if pf_tok_rank > 0 else M_a)))
                    cp.setdefault("pf_kv_len", int(max(pf_kv_len, cp["pf_tokens"])))
                    cp.setdefault("heads_local", int(m.get("n_heads", 64) // max(1, self.attn_tp)))
                op_prec = str(cp.get("precision") or cp.get("in_precision") or m.get("attn_precision") or m.get("weight_precision") or "bf16")
                cp.setdefault("precision", op_prec)
                role = str(op.get("co_role") or "").strip() or self._infer_role(otype, op_prec, cp)
                res_op_b = self._resolve_operator_backend(role, otype, op_prec, cp)
                backend = res_op_b.get("backend", "") if res_op_b.get("supported") else ""
                if hasattr(self.cache, "run_operator"):
                    r_op = self.cache.run_operator(arch, otype, params=cp, backend=backend, cus=cus)
                    t_op = float(r_op.get("us", 0.0))
                else:
                    nbytes = int(cp.get("nbytes", 0) or 0)
                    t_op = float(self._glue_stream(arch, max(128, nbytes), valu_per_line=int(cp.get("valu_per_line", 4)), cus=cus, tag=op["name"])) if nbytes else 0.0
                if otype in ("dsa_indexer", "indexer", "attention", "flash_attention"):
                    d_attn += t_op
                elif otype == "embedding":
                    d_proj += t_op
                elif otype == "activation":
                    d_ffn += t_op
                else:
                    d_glue += t_op

            return (
                d_proj, d_attn, d_ffn, d_glue, d_comm, d_uncovered_comm,
                d_disp, d_comb, d_shared_ffn, d_routed,
                d_s1, d_s2, d_active_exp, d_skew,
            )

        plan = getattr(self.cache, "resource_plan", None)
        op_workers = int(getattr(plan, "op_workers", getattr(self.cache, "max_concurrent_sims", 1)))
        use_parallel_ops = (
            getattr(self.cache, "oracle_mode", "fast") == "cycle"
            and op_workers > 1
            and len(ops) > 1
        )
        if use_parallel_ops:
            with ThreadPoolExecutor(max_workers=min(op_workers, len(ops))) as pool:
                op_results = list(pool.map(_eval_one_op, ops))
        else:
            op_results = [_eval_one_op(op) for op in ops]

        # Accumulate in exact original DAG op order for bit-exact determinism
        for (
            d_proj, d_attn, d_ffn, d_glue, d_comm, d_uncovered_comm,
            d_disp, d_comb, d_shared_ffn, d_routed,
            d_s1, d_s2, d_active_exp, d_skew,
        ) in op_results:
            proj_us += d_proj
            attn_us += d_attn
            ffn_us += d_ffn
            glue_us += d_glue
            comm_us += d_comm
            uncovered_comm_us += d_uncovered_comm
            disp_us += d_disp
            comb_us += d_comb
            shared_ffn_us += d_shared_ffn
            routed_us += d_routed
            fmoe_s1_us += d_s1
            fmoe_s2_us += d_s2
            if d_active_exp is not None:
                active_exp_local = d_active_exp
            if d_skew is not None:
                moe_straggler_skew = d_skew

        has_ep_ops = any(o.get("op_type") in ("comm_ep_dispatch", "comm_ep_combine") for o in ops)
        if has_ep_ops and self._can_use_tbo(dec_seqs_rank, pf_tok_rank, dec_q_len=dec_q_len):
            tbo_active = True
        if disp_us + comb_us > 0.0:
            raw = disp_us + comb_us
            if tbo_active:
                ep_n = max(2, ep_size)
                H = int(m.get("H", 7168))
                topk_m = int(m.get("topk", 8) or 8)
                _, disp_bpe = self._resolve_dispatch_quant()
                disp_b = int(M_a * topk_m * H * disp_bpe * ((ep_n - 1.0) / float(ep_n)))
                comb_bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
                comb_b = int(M_a * topk_m * H * comb_bpe * ((ep_n - 1.0) / float(ep_n)))
                comm_us += self._eval_tbo_overlap_us(
                    multi_arch, disp_us, comb_us, attn_us + shared_ffn_us, routed_us,
                    dispatch_bytes=disp_b, combine_bytes=comb_b, ep_n=ep_n, topk=topk_m,
                )
            else:
                comm_us += raw

        glue_us, ffn_us, l2_saved_us, ms_saved_us = self._apply_layer_micro_overlap(
            M_a, int(m.get("H", 7168)), glue_us, ffn_us, shared_ffn_us, routed_us,
            comm_us=(0.0 if tbo_active else comm_us),
        )

        return {
            "proj": proj_us, "attn": attn_us, "ffn": ffn_us,
            "shared_ffn": shared_ffn_us, "routed_ffn": routed_us,
            "fmoe_s1": fmoe_s1_us, "fmoe_s2": fmoe_s2_us,
            "glue": glue_us, "synthetic": glue_us, "comm": comm_us,
            "uncovered_comm_us": uncovered_comm_us,
            "comm_skipped_for_lockstep": comm_skipped_for_lockstep,
            "has_collective_comm": has_collective_comm,
            "active_exp_local": active_exp_local, "moe_straggler_skew": moe_straggler_skew,
            "tbo_active": tbo_active,
            "l2_warm_saved_us": l2_saved_us,
            "multi_stream_saved_us": ms_saved_us,
        }

    def _sim_layer_mixed(self, layer_type, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                         pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor,
                         total_tokens_padded_rank=None,
                         skip_strict_comm_for_lockstep=False):
        """
        Simulate 1 Transformer layer for a potentially mixed (Prefill + Decode) step:
          - Projections, FFN/MoE, Glue, MoRI-EP/AllReduce run on `total_tokens_padded`
          - Core Attention runs decode kernel on `dec_seqs` + prefill FMHA on `pf_tokens`
        """
        if self.exec_graph is not None:
            _key = "dense_layer_ops" if layer_type == "dense" else "moe_layer_ops"
            # Image-source graphs carry phase-specific prefill ops; use them for pure prefill.
            if int(dec_seqs or 0) <= 0 and isinstance(self.exec_graph.get("prefill_" + _key), list):
                _key = "prefill_" + _key
            ops = self.exec_graph[_key]
            return self._eval_graph_layer(ops, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                                          pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor,
                                          total_tokens_padded_rank=total_tokens_padded_rank,
                                          skip_strict_comm_for_lockstep=skip_strict_comm_for_lockstep)
        m = self.model
        g = self.gpu
        arch = g["single_arch"]
        multi_arch = g["multi_arch"]
        cus = g["cus"]
        H = m["H"]

        eplb_extra = int(self.profile.get("eplb_num_redundant_experts", 0)) if self.profile.get("eplb_enabled", False) else 0
        eff_routed = m["n_routed"] + (max(0, eplb_extra) if m["n_routed"] > 0 else 0)

        attn_tp = self.attn_tp
        dp_ranks = self.dp_size
        ep_size = self.ep_size
        moe_tp = self.moe_tp
        if dp_ranks <= 1:
            M_a = max(1, total_tokens_padded)
            dec_seqs_rank = dec_seqs
            pf_tok_rank = pf_tokens
        else:
            dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else (max(1, int(math.ceil(dec_seqs / float(dp_ranks)))) if dec_seqs > 0 else 0)
            pf_tok_rank = pf_tok_max_rank
            # DP>1: honor per-rank bucket padding from HIP Graph capture (Review M-01).
            if total_tokens_padded_rank is not None:
                M_a = max(1, int(total_tokens_padded_rank))
            else:
                M_a = max(1, dec_seqs_rank * dec_q_len + pf_tok_rank)
        experts_per_gpu = max(1, eff_routed // ep_size) if (eff_routed and self.is_ep) else eff_routed
        moe_inter_local = max(1, m["moe_inter"] // moe_tp) if m["moe_inter"] else 0
        shared_inter_local = (m["n_shared"] * m["moe_inter"] // attn_tp) if m["moe_inter"] else 0

        heads_local = max(1, m["n_heads"] // attn_tp)
        kv_bpe = float(m.get("kv_dtype_bytes", 1.0 if m["attn_type"] == "mla" else 2.0))
        moe_prec, moe_wb = self._resolve_precision("moe")

        # A. Projections (MLA vs GQA)
        if m["attn_type"] == "mla":
            if self.profile.get("fused_qkv_a_proj", False):
                t_qa = self._sim_gemm(M_a, m["q_lora"] + m["kv_compressed"], H)
                t_kva = 0.0
            else:
                t_qa = self._sim_gemm(M_a, m["q_lora"], H)
                t_kva = self._sim_gemm(M_a, m["kv_compressed"], H)
            t_qb = self._sim_gemm(M_a, heads_local * (m["qk_nope"] + m["qk_rope"]), m["q_lora"])
            if pf_tok_rank > 0 and dec_seqs_rank == 0:
                t_kvb = self._sim_gemm(M_a, heads_local * (m["qk_nope"] + m["v_dim"]), m["kv_lora"])
            else:
                fp8bmm_on = self.profile.get("aiter_fp8bmm", True)
                bmm_prec = None if fp8bmm_on else "bf16"
                bmm_wb = None if fp8bmm_on else 2.0
                t_kvb = (
                    self._sim_bmm(heads_local, M_a, m["kv_lora"], m["qk_nope"], precision=bmm_prec, weight_bpe=bmm_wb)
                    + self._sim_bmm(heads_local, M_a, m["v_dim"], m["kv_lora"], precision=bmm_prec, weight_bpe=bmm_wb)
                )
            t_oproj = self._sim_gemm(M_a, H, heads_local * m["v_dim"])
            proj_us = t_qa + t_qb + t_kva + t_kvb + t_oproj
        else:
            kv_heads_local = max(1, m["n_kv_heads"] // attn_tp)
            qkv_out = (heads_local + 2 * kv_heads_local) * m["head_dim"]
            proj_us = self._sim_gemm(M_a, qkv_out, H) + self._sim_gemm(M_a, H, heads_local * m["head_dim"])

        # B. Core Attention (Decode subset + Prefill chunk subset)
        attn_us = 0.0
        unfused_mla_glue_us = 0.0
        eff_dec_kv = min(dec_kv_len, int(m["dsa_topk_tokens"])) if m.get("dsa_topk_tokens", 0) > 0 else dec_kv_len
        if dec_seqs_rank > 0:
            if m["attn_type"] == "mla":
                fused_mla = bool(self.profile.get("fused_decode_mla", True))
                attn_us += self._sim_mla_decode_op(
                    dec_seqs_rank, dec_q_len, heads_local, eff_dec_kv,
                    m["kv_lora"], m["qk_rope"], m["v_dim"], kv_bpe, fused_mla=fused_mla
                )
                if not fused_mla:
                    dec_tok_rank = dec_seqs_rank * dec_q_len
                    unfused_mla_glue_us += self._glue_stream(
                        arch, dec_tok_rank * heads_local * (m["kv_lora"] + m["qk_rope"]) * 4,
                        valu_per_line=4, cus=cus, tag="mla_unfused_q_concat"
                    )
                    unfused_mla_glue_us += self._glue_stream(
                        arch, dec_tok_rank * heads_local * m["kv_lora"] * 4,
                        valu_per_line=4, cus=cus, tag="mla_unfused_out_transpose"
                    )
            else:
                kv_heads_local = max(1, m["n_kv_heads"] // attn_tp)
                pa_ctas = max(1, dec_seqs_rank * kv_heads_local * max(1, dec_q_len))
                kv_iters = max(1, int(math.ceil(dec_kv_len / 16.0)))
                pa_meta = {
                    "op_type": "gqa_decode",
                    "seqs": int(dec_seqs_rank),
                    "q_len": int(dec_q_len),
                    "heads_local": int(heads_local),
                    "kv_heads_local": int(kv_heads_local),
                    "head_dim": int(m["head_dim"]),
                    "kv_len": int(dec_kv_len),
                    "kv_bpe": kv_bpe,
                    "precision": "fp8" if kv_bpe <= 1.05 else "bf16",
                }
                _res_pa = self._resolve_operator_backend("paged_attn", "gqa_decode", pa_meta["precision"], pa_meta)
                if _res_pa.get("supported") and _res_pa.get("backend"):
                    pa_meta["backend"] = _res_pa["backend"]
                attn_us += self.cache.run_real_co(
                    arch, g["paged_attn"], pa_ctas, 4, kv_iters, scale_ctas_cap=cus, op_meta=pa_meta
                )["us"]

        if pf_tok_rank > 0:
            if m["attn_type"] == "mla":
                kvl_pf = heads_local
                qk_dim = m["qk_nope"] + m["qk_rope"]
                v_dim = m["v_dim"]
            else:
                kvl_pf = max(1, m["n_kv_heads"] // attn_tp)
                qk_dim = m["head_dim"]
                v_dim = m["head_dim"]
            attn_us += self._sim_fmha_prefill_op(
                pf_tok_rank, pf_kv_len, heads_local, kvl_pf, qk_dim, v_dim, kv_bpe, g["fmha_prefill"]
            )

        # C. FFN (Dense vs MoE)
        active_exp_local = 0
        moe_straggler_skew = 1.0
        shared_ffn_us = 0.0
        fmoe_s1_us = 0.0
        fmoe_s2_us = 0.0
        if layer_type == "dense" or m["n_routed"] <= 0:
            dense_inter_local = max(1, m["dense_inter"] // attn_tp)
            ffn_us = self._sim_gemm(M_a, 2 * dense_inter_local, H) + self._sim_gemm(M_a, H, dense_inter_local)
        else:
            router_gemm_us = self._sim_gemm(M_a, m["n_routed"], H)
            topk_ctas = max(1, int(math.ceil(M_a / 12.0)))
            topk_meta = {"op_type": "topk", "M": int(M_a), "n_routed": int(m["n_routed"]), "topk": int(m["topk"])}
            _res_tk = self._resolve_operator_backend("topk", "topk", "bf16", topk_meta)
            if _res_tk.get("supported") and _res_tk.get("backend"):
                topk_meta["backend"] = _res_tk["backend"]
            topk_us = self.cache.run_real_co(arch, g["topk"], topk_ctas, 4, 1, scale_ctas_cap=cus, op_meta=topk_meta)["us"]

            active_exp_local, eff_tok_per_exp, moe_straggler_skew = self._resolve_moe_routing(
                total_tokens_padded, m["n_routed"], m["topk"], experts_per_gpu, skew_factor
            )

            fm, fgu, fk = g.get("fmoe_tile", (32, 256, 128))
            if self.profile.get("aiter_fmoe_block_m"):
                fm = int(self.profile["aiter_fmoe_block_m"])
            m_tiles_exp = max(1, int(math.ceil(eff_tok_per_exp / float(fm))))
            kl_tbl = getattr(self.cache, "kernel_lock", None)
            lk_phase = "prefill" if (pf_tok_rank > 0 and dec_seqs_rank == 0) else "decode"
            s1_lk = (
                kl_tbl.lookup("aiter_fmoe_fp8_stage1", phase=lk_phase, m_tokens=max(1, int(M_a)))
                if (kl_tbl is not None and hasattr(kl_tbl, "lookup"))
                else None
            )
            s1_co_ov = (
                s1_lk.primary_kernel.co_path
                if (s1_lk is not None and s1_lk.primary_kernel and s1_lk.primary_kernel.co_path)
                else ""
            )
            fmoe_co = self._select_fmoe_co(moe_prec, stage=1, co_override=s1_co_ov)
            bn_co = os.path.basename(fmoe_co).lower()
            fused_gu = bool(g.get("fmoe_s1_fused_gu", True)) and ("g1u0" not in bn_co) and ("g1u1" in bn_co or "subgu" in bn_co)
            fmoe_ctas_s1, _ = compute_moe_stage1_ctas(
                active_exp_local, m_tiles_exp, moe_inter_local, fgu,
                fused_gate_up_per_tile=fused_gu,
                co_name=fmoe_co
            )
            moe_backend = self._resolve_moe_backend(moe_prec)
            fmoe_k_s1 = max(1, int(math.ceil(H / float(fk))))
            s1_meta = {
                "op_type": "fmoe",
                "stage": 1,
                "active_exp": int(active_exp_local),
                "eff_tok_per_exp": int(eff_tok_per_exp),
                "moe_inter_local": int(moe_inter_local),
                "H": int(H),
                "tile_bm": int(fm),
                "precision": moe_prec,
                "moe_backend": moe_backend,
                "weight_bpe": moe_wb,
                "act_bpe": 1.0 if moe_prec in ("fp8", "int8") else 2.0,
            }
            _res_moe1 = self._resolve_operator_backend("", "fmoe", moe_prec, s1_meta)
            if _res_moe1.get("supported") and _res_moe1.get("backend"):
                s1_meta["backend"] = _res_moe1["backend"]
            fmoe_s1_us = self.cache.run_real_co(
                arch, fmoe_co, fmoe_ctas_s1, 4, fmoe_k_s1, scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles_exp, active_exp_local, 1), op_meta=s1_meta
            )["us"]

            _locked_1stage_mix = bool(
                s1_lk is not None and isinstance(s1_lk.dispatch, dict) and s1_lk.dispatch.get("run_1stage")
            )
            if (not _locked_1stage_mix) and self.profile.get("aiter_fmoe_2stage", g.get("fmoe_2stage", True)):
                s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                m_tiles_s2 = max(1, int(math.ceil(eff_tok_per_exp / float(s2m))))
                n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                fmoe_ctas_s2 = active_exp_local * m_tiles_s2 * n_tiles_s2
                fmoe_k_s2 = max(1, int(math.ceil(moe_inter_local / float(s2k))))
                s2_lk = (
                    kl_tbl.lookup("aiter_fmoe_fp8_stage2", phase=lk_phase, m_tokens=max(1, int(M_a)))
                    if (kl_tbl is not None and hasattr(kl_tbl, "lookup"))
                    else None
                )
                s2_co_ov = (
                    s2_lk.primary_kernel.co_path
                    if (s2_lk is not None and s2_lk.primary_kernel and s2_lk.primary_kernel.co_path)
                    else ""
                )
                s2_co = self._select_fmoe_co(moe_prec, stage=2, co_override=s2_co_ov)
                s2_meta = {
                    "op_type": "fmoe",
                    "stage": 2,
                    "active_exp": int(active_exp_local),
                    "eff_tok_per_exp": int(eff_tok_per_exp),
                    "moe_inter_local": int(moe_inter_local),
                    "H": int(H),
                    "tile_bm": int(s2m),
                    "precision": moe_prec,
                    "moe_backend": moe_backend,
                    "weight_bpe": moe_wb,
                    "act_bpe": 1.0 if moe_prec in ("fp8", "int8") else 2.0,
                }
                _res_moe2 = self._resolve_operator_backend("", "fmoe", moe_prec, s2_meta)
                if _res_moe2.get("supported") and _res_moe2.get("backend"):
                    s2_meta["backend"] = _res_moe2["backend"]
                fmoe_s2_us = self.cache.run_real_co(
                    arch, s2_co, fmoe_ctas_s2, 4, fmoe_k_s2, scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1), op_meta=s2_meta
                )["us"]

            if shared_inter_local > 0:
                shared_ffn_us = self._sim_gemm(M_a, 2 * shared_inter_local, H) + self._sim_gemm(M_a, H, shared_inter_local)
            ffn_us = router_gemm_us + topk_us + fmoe_s1_us + fmoe_s2_us + shared_ffn_us

        # D. Glue Kernels (RMSNorm/Quant, RoPE+KVAppend, MoE Align, MoRI Quant)
        mori_quant = self.profile.get("mori_quant", "fp8-blockwise")
        act_bytes = M_a * H * 2
        kv_vec = m["kv_compressed"] if m["attn_type"] == "mla" else (2 * max(1, m["n_kv_heads"] // attn_tp) * m["head_dim"])
        kv_append_bytes = int(round(M_a * kv_vec * kv_bpe))
        disabled_ops = {str(x).strip().lower() for x in (self.profile.get("disabled_custom_ops") or [])}
        unfused_nq = ("-rms_norm" in disabled_ops) or ("-quant_fp8" in disabled_ops) or (self.profile.get("custom_quant_fp8") is False)
        rmsnorm_mult = 1.0 if (self.is_tp and self.profile.get("fused_allreduce_rmsnorm", False) and "-rms_norm" not in disabled_ops) else 2.0
        if unfused_nq:
            nq_us = rmsnorm_mult * (
                self._glue_stream(arch, act_bytes * 2, valu_per_line=4, cus=cus, tag="rmsnorm_unfused")
                + self._glue_stream(arch, int(act_bytes * 1.5), valu_per_line=4, cus=cus, tag="fp8_quant_unfused")
            )
        else:
            nq_us = rmsnorm_mult * self._glue_stream(arch, act_bytes, valu_per_line=6, cus=cus, tag="rmsnorm_qnt")
        glue_us = unfused_mla_glue_us + nq_us + self._glue_stream(arch, kv_append_bytes + act_bytes // 4, valu_per_line=8, cus=cus, tag="rope_kv")
        if layer_type == "moe" and m["n_routed"] > 0:
            glue_us += self._glue_stream(arch, M_a * m["topk"] * H, valu_per_line=3, cus=cus, tag="moe_align")
            glue_us += self._glue_stream(arch, M_a * m["topk"] * H * 2, valu_per_line=1, cus=cus, tag="aten_copy_layout")
            if self.is_ep:
                if mori_quant == "fp8-blockwise":
                    glue_us += self._glue_stream(arch, M_a * m["topk"] * H * 2, valu_per_line=12, cus=cus, tag="mori_fp8_blockwise")
                elif mori_quant == "fp8-direct-cast":
                    glue_us += self._glue_stream(arch, M_a * m["topk"] * H * 2, valu_per_line=3, cus=cus, tag="mori_fp8_direct_cast")

        # E. Intra-Node xGMI3 / QuickReduce / MoRI-EP Communication (3D topology-aware)
        #    Under Direction B unified Stage 4e, skip redundant strict per-op microarch comm when
        #    Stage 4e will supply C++-measured collective timings, keeping only uncovered overhead
        #    (QuickReduce inline codec + 64B barrier) so full-cycle does not pay double comm cost.
        comm_us = 0.0
        disp_us = 0.0
        comb_us = 0.0
        uncovered_comm_us = 0.0
        tbo_active = False
        has_collective_comm = False
        comm_skipped_for_lockstep = bool(skip_strict_comm_for_lockstep)
        if self.is_tp:
            has_collective_comm = True
            ar_bytes = M_a * H * 2
            n_ar = 2.0 if (layer_type == "dense" or m["n_routed"] <= 0 or not self.is_ep or self.moe_tp > 1) else 1.0
            if comm_skipped_for_lockstep:
                uncovered_comm_us += n_ar * self._sim_tp_allreduce_uncovered_only(multi_arch, ar_bytes)
                comm_us += uncovered_comm_us
            else:
                comm_us += n_ar * self._sim_tp_allreduce(multi_arch, ar_bytes, tokens_per_rank=int(M_a), hidden_dim=int(H))
        if self.is_ep and layer_type == "moe" and m["n_routed"] > 0:
            has_collective_comm = True
            ep_n = max(2, ep_size)
            disp_dtype, disp_bpe = self._resolve_dispatch_quant()
            dispatch_bytes = int(M_a * m["topk"] * H * disp_bpe * ((ep_n - 1.0) / float(ep_n)))
            comb_bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
            combine_bytes = int(M_a * m["topk"] * H * comb_bpe * ((ep_n - 1.0) / float(ep_n)))
            if self._can_use_tbo(dec_seqs_rank, pf_tok_rank, dec_q_len=dec_q_len):
                tbo_active = True
            if not comm_skipped_for_lockstep:
                disp_us = self._sim_ep_alltoall(
                    multi_arch, dispatch_bytes, ep_n, topk=int(m["topk"]),
                    phase="dispatch", tokens_per_rank=int(M_a), hidden_dim=int(H), dtype=disp_dtype,
                )
                comb_us = self._sim_ep_alltoall(
                    multi_arch, combine_bytes, ep_n, topk=int(m["topk"]),
                    phase="combine", tokens_per_rank=int(M_a), hidden_dim=int(H), dtype=mori_quant,
                )
                raw_comm_us = disp_us + comb_us
                if tbo_active:
                    t_attn_shared = attn_us + shared_ffn_us
                    t_routed = fmoe_s1_us + fmoe_s2_us
                    comm_us += self._eval_tbo_overlap_us(
                        multi_arch, disp_us, comb_us, t_attn_shared, t_routed,
                        dispatch_bytes=dispatch_bytes, combine_bytes=combine_bytes, ep_n=ep_n, topk=int(m["topk"]),
                    )
                else:
                    comm_us += raw_comm_us

        glue_us, ffn_us, l2_saved_us, ms_saved_us = self._apply_layer_micro_overlap(
            M_a, H, glue_us, ffn_us, shared_ffn_us, fmoe_s1_us + fmoe_s2_us,
            comm_us=(0.0 if tbo_active else comm_us),
        )

        return {
            "proj": proj_us,
            "attn": attn_us,
            "ffn": ffn_us,
            "shared_ffn": shared_ffn_us,
            "routed_ffn": fmoe_s1_us + fmoe_s2_us,
            "fmoe_s1": fmoe_s1_us,
            "fmoe_s2": fmoe_s2_us,
            "glue": glue_us,
            "synthetic": glue_us,
            "comm": comm_us,
            "disp_us": disp_us,
            "comb_us": comb_us,
            "uncovered_comm_us": uncovered_comm_us,
            "comm_skipped_for_lockstep": comm_skipped_for_lockstep,
            "has_collective_comm": has_collective_comm,
            "active_exp_local": active_exp_local,
            "moe_straggler_skew": moe_straggler_skew,
            "tbo_active": tbo_active,
            "l2_warm_saved_us": l2_saved_us,
            "multi_stream_saved_us": ms_saved_us,
        }

    def set_warmup_shadow(self, shadow_oracle, time_scale: float = 1.0) -> None:
        """Attach an analytic shadow oracle for throwaway warmup-only shapes not in steady-state cache."""
        self._warmup_shadow_oracle = shadow_oracle
        try:
            sc = float(time_scale)
            self._warmup_time_scale = max(0.5, min(2.0, sc)) if (sc > 0.0 and math.isfinite(sc)) else 1.0
        except (TypeError, ValueError):
            self._warmup_time_scale = 1.0

    def _compute_step_memo_key(
        self,
        *,
        dec_seqs,
        dec_seqs_max_rank,
        pf_tokens,
        pf_tok_max_rank,
        avg_dec_kv,
        avg_pf_kv,
        skew_factor,
        dec_q_len,
        graph_mode,
        padded_tokens,
        padded_tokens_rank,
        q_rank_spread,
        use_mtp,
    ):
        strict_trace = bool(getattr(self.cache, "strict_layer_trace", False))
        if strict_trace:
            def _round_to(x: int, step: int) -> int:
                return max(step, int(round(x / float(step))) * step)

            def _fine_tok(n: int) -> int:
                if n <= 16:
                    return int(n)
                if n <= 64:
                    return _round_to(n, 4)
                if n <= 256:
                    return _round_to(n, 16)
                if n <= 1024:
                    return _round_to(n, 64)
                return _round_to(n, 128)

            def _fine_pf(n: int) -> int:
                if n <= 0:
                    return 0
                if n <= 64:
                    return _round_to(n, 16)
                if n <= 512:
                    return _round_to(n, 64)
                if n <= 2048:
                    return _round_to(n, 256)
                return _round_to(n, 512)

            def _fine_kv(n: int) -> int:
                n = max(64, int(n))
                if n <= 4096:
                    return _round_to(n, 512)
                if n <= 16384:
                    return _round_to(n, 1024)
                return _round_to(n, 2048)

            q_tot = _fine_tok(padded_tokens)
            q_tot_rank = _fine_tok(padded_tokens_rank)
            q_dec = _fine_tok(dec_seqs)
            q_dec_max = _fine_tok(dec_seqs_max_rank)
            q_pf = _fine_pf(pf_tokens)
            q_pf_rank = _fine_pf(pf_tok_max_rank)
            q_dkv = 0 if dec_seqs == 0 else _fine_kv(int(avg_dec_kv))
            q_pkv = 0 if pf_tokens == 0 else _fine_kv(int(avg_pf_kv))
            q_skew = None if skew_factor is None else round(float(skew_factor) * 10.0) / 10.0
        else:
            q_tot = padded_tokens if padded_tokens <= 64 else _snap_grid(padded_tokens, _TOKEN_GRID)
            q_tot_rank = padded_tokens_rank if padded_tokens_rank <= 64 else _snap_grid(padded_tokens_rank, _TOKEN_GRID)
            q_dec = dec_seqs if dec_seqs <= 32 else _snap_grid(dec_seqs, _TOKEN_GRID)
            q_dec_max = dec_seqs_max_rank if dec_seqs_max_rank <= 32 else _snap_grid(dec_seqs_max_rank, _TOKEN_GRID)
            q_pf = 0 if pf_tokens == 0 else _snap_grid(pf_tokens, _PF_GRID)
            q_pf_rank = 0 if pf_tok_max_rank == 0 else _snap_grid(pf_tok_max_rank, _PF_GRID)
            q_dkv = 0 if dec_seqs == 0 else _snap_grid(max(64, int(avg_dec_kv)), _KV_GRID)
            q_pkv = 0 if pf_tokens == 0 else _snap_grid(max(64, int(avg_pf_kv)), _KV_GRID)
            if skew_factor is None:
                q_skew = None
            else:
                sf = float(skew_factor)
                q_skew = 1.05 if sf < 1.12 else (1.15 if sf < 1.22 else (1.25 if sf < 1.35 else 1.45))
        memo_key = (q_tot, q_tot_rank, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew, q_rank_spread, graph_mode, use_mtp)
        return memo_key, (q_tot, q_tot_rank, q_dec, q_dec_max, q_pf, q_pf_rank, q_dkv, q_pkv, q_skew)

    def _prepare_step_inputs(
        self,
        dec_seqs,
        dec_seqs_max_rank,
        pf_tokens,
        pf_tok_max_rank,
        avg_dec_kv,
        avg_pf_kv,
        skew_factor=None,
        rank_pf=None,
        rank_dec=None,
    ):
        p = self.profile
        is_pure_decode = (dec_seqs > 0 and pf_tokens == 0)
        is_mixed = (dec_seqs > 0 and pf_tokens > 0)

        spec_disable_bs = int(p.get("spec_disable_by_batch_size", 0) or 0)
        dec_bs_local = dec_seqs if self.dp_size <= 1 else (dec_seqs_max_rank if dec_seqs_max_rank > 0 else max(1, int(math.ceil(dec_seqs / float(self.dp_size)))) if dec_seqs > 0 else 0)
        spec_disabled_by_bs = (self.mtp_k > 0 and spec_disable_bs > 0 and dec_bs_local > spec_disable_bs)
        use_mtp = (
            (self.mtp_k > 0)
            and (not spec_disabled_by_bs)
            and (is_pure_decode or (is_mixed and p.get("mtp_on_mixed_step", False)))
        )

        spec_steps = int(self.mtp_k) if use_mtp else 0
        spec_topk = max(1, int(p.get("spec_eagle_topk", 1)))
        dec_q_len = (1 + int(self.mtp_k)) if use_mtp else 1

        raw_tokens = dec_seqs * dec_q_len + pf_tokens
        raw_tokens_rank = (dec_bs_local * dec_q_len + pf_tok_max_rank) if self.dp_size > 1 else raw_tokens

        gc_policy = self._resolve_graph_capture_policy()
        cfg_gmode = str(p.get("hip_graph_mode", "full_decode_only") or "none").lower()
        no_graph_pad = bool(p.get("disable_cuda_graph_padding", False))
        buckets = gc_policy["capture_buckets"]
        graph_mode = "eager"
        padded_tokens = raw_tokens
        padded_tokens_rank = raw_tokens_rank
        if cfg_gmode not in ("none", "eager", ""):
            if is_pure_decode:
                if no_graph_pad:
                    pb_rank = raw_tokens_rank if (not buckets or raw_tokens_rank in buckets) else None
                else:
                    pb_rank = pad_to_hip_graph_bucket(raw_tokens_rank, buckets)
                if pb_rank is not None:
                    graph_mode = "full_graph" if cfg_gmode in ("full_decode_only", "full_and_piecewise") else "piecewise"
                    padded_tokens_rank = pb_rank
                    if self.dp_size > 1:
                        pad_ratio = pb_rank / float(max(1, raw_tokens_rank))
                        padded_tokens = max(raw_tokens, int(math.ceil(raw_tokens * pad_ratio)))
                    else:
                        padded_tokens = pb_rank
            elif is_mixed and cfg_gmode in ("piecewise", "full_and_piecewise"):
                graph_mode = "piecewise"
                padded_tokens = raw_tokens

        q_rank_spread = 0
        if self.dp_size > 1 and (rank_pf or rank_dec):
            dp_n = max(1, len(rank_pf or rank_dec))
            rt = [
                (rank_pf[i] if (rank_pf and i < len(rank_pf)) else 0)
                + (rank_dec[i] if (rank_dec and i < len(rank_dec)) else 0) * dec_q_len
                for i in range(dp_n)
            ]
            rmax = max(1, max(rt))
            rmin = min(rt)
            q_rank_spread = int(round(4.0 * (1.0 - float(rmin) / float(rmax))))

        memo_key, q_dims = self._compute_step_memo_key(
            dec_seqs=dec_seqs,
            dec_seqs_max_rank=dec_seqs_max_rank,
            pf_tokens=pf_tokens,
            pf_tok_max_rank=pf_tok_max_rank,
            avg_dec_kv=avg_dec_kv,
            avg_pf_kv=avg_pf_kv,
            skew_factor=skew_factor,
            dec_q_len=dec_q_len,
            graph_mode=graph_mode,
            padded_tokens=padded_tokens,
            padded_tokens_rank=padded_tokens_rank,
            q_rank_spread=q_rank_spread,
            use_mtp=use_mtp,
        )
        return {
            "is_pure_decode": is_pure_decode,
            "is_mixed": is_mixed,
            "dec_bs_local": dec_bs_local,
            "spec_disabled_by_bs": spec_disabled_by_bs,
            "use_mtp": use_mtp,
            "spec_steps": spec_steps,
            "spec_topk": spec_topk,
            "dec_q_len": dec_q_len,
            "raw_tokens": raw_tokens,
            "raw_tokens_rank": raw_tokens_rank,
            "graph_mode": graph_mode,
            "padded_tokens": padded_tokens,
            "padded_tokens_rank": padded_tokens_rank,
            "q_rank_spread": q_rank_spread,
            "memo_key": memo_key,
            "q_dims": q_dims,
        }

    def peek_step_prewarm_spec(
        self,
        dec_seqs,
        dec_seqs_max_rank,
        pf_tokens,
        pf_tok_max_rank,
        avg_dec_kv,
        avg_pf_kv,
        skew_factor=None,
        rank_pf=None,
        rank_dec=None,
    ):
        """Return `(memo_key, lockstep_job_or_None)` for a step without executing any simulation."""
        ctx = self._prepare_step_inputs(
            dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
            avg_dec_kv, avg_pf_kv, skew_factor=skew_factor, rank_pf=rank_pf, rank_dec=rank_dec,
        )
        q_tot, q_tot_rank = ctx["q_dims"][0], ctx["q_dims"][1]
        ls_phase = "decode" if (ctx["is_pure_decode"] or (ctx["is_mixed"] and pf_tokens <= dec_seqs * ctx["dec_q_len"])) else "prefill"
        ls_scope = str(getattr(self.cache, "lockstep_scope", "decode") or "decode").lower()
        ls_job = None
        if (
            bool(getattr(self.cache, "lockstep_layer", False))
            and hasattr(self.cache, "eval_lockstep_layer_closed_loop")
            and self.active_gpus >= 2
            and (ls_scope == "both" or ls_scope == ls_phase)
            and getattr(self.cache, "oracle_mode", "fast") == "cycle"
        ):
            m = self.model
            g = self.gpu
            ls_tok = int(q_tot_rank if self.dp_size > 1 else q_tot)
            tok_bucket = (
                self.cache._bucket_lockstep_tokens(ls_tok, ls_phase)
                if hasattr(self.cache, "_bucket_lockstep_tokens")
                else ls_tok
            )
            kv_act = float(avg_dec_kv if ls_phase == "decode" else max(avg_pf_kv, avg_dec_kv))
            if kv_act <= 0.0:
                kv_act = 2048.0
            kv_bucket = (
                self.cache._bucket_lockstep_kv_len(kv_act)
                if hasattr(self.cache, "_bucket_lockstep_kv_len")
                else max(64, int(round(kv_act)))
            )
            kv_bpt = max(
                64,
                int(round(
                    float(m.get("kv_bytes_per_tok_per_layer") or 0.0)
                    or (
                        float(int(m.get("kv_lora_rank", 512)) + int(m.get("qk_rope_head_dim", 64)))
                        * (1.03125 if "fp8" in str(m.get("kv_cache_dtype") or "fp8").lower() else 2.0)
                    )
                )),
            )
            use_mtp_step = bool(ctx["use_mtp"] and int(ctx["spec_steps"] or 0) > 0)
            _ls_sk_cfg = float(self.profile.get("lockstep_skew_factor", 0.0) or 0.0)
            qr_quant = str(self.profile.get("quick_reduce_quant", "none") or "none").lower()
            _, qr_thresh = self._resolve_custom_ar_thresholds()
            ls_job = {
                "bucket_key": (ls_phase, int(tok_bucket), int(kv_bucket), use_mtp_step),
                "kwargs": {
                    "gpu_arch": str(g.get("multi_arch") or g.get("name") or "mi300x"),
                    "num_gpus": int(self.active_gpus),
                    "phase": ls_phase,
                    "batch_tokens": int(tok_bucket),
                    "hidden_dim": int(m["H"]),
                    "top_k": max(1, int(m.get("topk") or 8)),
                    "dtype": str(m.get("moe_precision") or m.get("weight_precision") or "fp8"),
                    "skew_factor": _ls_sk_cfg if _ls_sk_cfg >= 1.0 else 0.0,
                    "gpus_per_node": int(self.gpus_per_node),
                    "num_layers": int(m.get("num_layers") or (m["dense_layers"] + m["moe_layers"])),
                    "dense_layers": int(m["dense_layers"]),
                    "moe_layers": int(m["moe_layers"]),
                    "quick_reduce_quant": qr_quant,
                    "quick_reduce_threshold_bytes": qr_thresh,
                    "kv_len": int(kv_bucket),
                    "kv_bytes_per_tok_per_layer": kv_bpt,
                    "include_tail": True,
                    "include_mtp_draft": use_mtp_step,
                    "mtp_layer_type": str(m.get("mtp_layer_type") or "moe"),
                    "multistream_moe": bool(self.multi_stream_overlap),
                },
            }
        return ctx["memo_key"], ls_job

    def eval_step(self, dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank, avg_dec_kv, avg_pf_kv, skew_factor=None, rank_pf=None, rank_dec=None, is_warmup=False):
        """
        Evaluate 1 full forward iteration (all layers + LM Head + optional Speculative/MTP draft +
        Framework HIP Graph / Piecewise / Eager dispatch + Overlap Host CPU scheduling).
        """
        ctx = self._prepare_step_inputs(
            dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
            avg_dec_kv, avg_pf_kv, skew_factor=skew_factor, rank_pf=rank_pf, rank_dec=rank_dec,
        )
        is_pure_decode = ctx["is_pure_decode"]
        is_mixed = ctx["is_mixed"]
        dec_bs_local = ctx["dec_bs_local"]
        spec_disabled_by_bs = ctx["spec_disabled_by_bs"]
        use_mtp = ctx["use_mtp"]
        spec_steps = ctx["spec_steps"]
        spec_topk = ctx["spec_topk"]
        dec_q_len = ctx["dec_q_len"]
        raw_tokens_rank = ctx["raw_tokens_rank"]
        graph_mode = ctx["graph_mode"]
        padded_tokens = ctx["padded_tokens"]
        padded_tokens_rank = ctx["padded_tokens_rank"]
        q_rank_spread = ctx["q_rank_spread"]
        memo_key = ctx["memo_key"]

        # Warmup cache-aware fast path: hit exact cycle-accurate `step_memo` when warmed,
        # and only fall back to the calibrated analytic shadow for throwaway warmup-only shapes
        # (never polluting `step_memo`, so steady-state steps remain 100% cycle-accurate).
        if (
            is_warmup
            and self._warmup_shadow_oracle is not None
            and getattr(self.cache, "oracle_mode", "fast") == "cycle"
        ):
            with self._memo_lock:
                hit = self.step_memo.get(memo_key)
                if hit is not None:
                    self.oracle_hits += 1
                    return hit
            sh_res = dict(self._warmup_shadow_oracle.eval_step(
                dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
                avg_dec_kv, avg_pf_kv, skew_factor=skew_factor, rank_pf=rank_pf, rank_dec=rank_dec,
            ))
            sc = self._warmup_time_scale
            if abs(sc - 1.0) > 1e-3:
                for k_ms in ("step_ms", "gpu_ms", "comm_ms"):
                    if k_ms in sh_res:
                        sh_res[k_ms] = float(sh_res[k_ms]) * sc
            sh_res["warmup_shadow_fallback"] = True
            with self._memo_lock:
                self.warmup_shadow_hits += 1
            return sh_res

        if self.surrogate is not None:
            features = {
                "dec_seqs": dec_seqs,
                "dec_seqs_rank": dec_bs_local,
                "pf_tokens": pf_tokens,
                "pf_tok_rank": pf_tok_max_rank if self.dp_size > 1 else pf_tokens,
                "avg_dec_kv": avg_dec_kv,
                "avg_pf_kv": avg_pf_kv,
                "skew_factor": skew_factor,
                "dec_q_len": dec_q_len,
                "raw_tokens_rank": raw_tokens_rank,
                "padded_tokens_rank": padded_tokens_rank,
                "graph_mode": graph_mode,
                "use_mtp": use_mtp,
                "is_pure_decode": is_pure_decode,
                "is_mixed": is_mixed,
                "rank_spread": q_rank_spread,
            }
            comp_holder = {}

            def _run_exact():
                return self._eval_step_exact(
                    dec_seqs=dec_seqs,
                    dec_seqs_max_rank=dec_seqs_max_rank,
                    pf_tokens=pf_tokens,
                    pf_tok_max_rank=pf_tok_max_rank,
                    avg_dec_kv=avg_dec_kv,
                    avg_pf_kv=avg_pf_kv,
                    skew_factor=skew_factor,
                    is_pure_decode=is_pure_decode,
                    is_mixed=is_mixed,
                    dec_bs_local=dec_bs_local,
                    spec_disabled_by_bs=spec_disabled_by_bs,
                    use_mtp=use_mtp,
                    spec_steps=spec_steps,
                    spec_topk=spec_topk,
                    dec_q_len=dec_q_len,
                    raw_tokens_rank=raw_tokens_rank,
                    graph_mode=graph_mode,
                    padded_tokens=padded_tokens,
                    padded_tokens_rank=padded_tokens_rank,
                    q_rank_spread=q_rank_spread,
                    comp_out=comp_holder,
                )

            return self.surrogate.query(
                features,
                exact_fn=_run_exact,
                components_fn=lambda res: comp_holder if comp_holder else res,
            )

        return self._eval_step_exact(
            dec_seqs=dec_seqs,
            dec_seqs_max_rank=dec_seqs_max_rank,
            pf_tokens=pf_tokens,
            pf_tok_max_rank=pf_tok_max_rank,
            avg_dec_kv=avg_dec_kv,
            avg_pf_kv=avg_pf_kv,
            skew_factor=skew_factor,
            is_pure_decode=is_pure_decode,
            is_mixed=is_mixed,
            dec_bs_local=dec_bs_local,
            spec_disabled_by_bs=spec_disabled_by_bs,
            use_mtp=use_mtp,
            spec_steps=spec_steps,
            spec_topk=spec_topk,
            dec_q_len=dec_q_len,
            raw_tokens_rank=raw_tokens_rank,
            graph_mode=graph_mode,
            padded_tokens=padded_tokens,
            padded_tokens_rank=padded_tokens_rank,
            q_rank_spread=q_rank_spread,
            comp_out=None,
        )

    def _eval_step_exact(
        self,
        *,
        dec_seqs,
        dec_seqs_max_rank,
        pf_tokens,
        pf_tok_max_rank,
        avg_dec_kv,
        avg_pf_kv,
        skew_factor,
        is_pure_decode,
        is_mixed,
        dec_bs_local,
        spec_disabled_by_bs,
        use_mtp,
        spec_steps,
        spec_topk,
        dec_q_len,
        raw_tokens_rank,
        graph_mode,
        padded_tokens,
        padded_tokens_rank,
        q_rank_spread,
        comp_out=None,
    ):
        p = self.profile
        m = self.model
        g = self.gpu
        cus = g["cus"]
        H = m["H"]
        memo_key, (q_tot, q_tot_rank, q_dec, q_dec_max, q_pf, q_pf_rank, q_dkv, q_pkv, q_skew) = self._compute_step_memo_key(
            dec_seqs=dec_seqs,
            dec_seqs_max_rank=dec_seqs_max_rank,
            pf_tokens=pf_tokens,
            pf_tok_max_rank=pf_tok_max_rank,
            avg_dec_kv=avg_dec_kv,
            avg_pf_kv=avg_pf_kv,
            skew_factor=skew_factor,
            dec_q_len=dec_q_len,
            graph_mode=graph_mode,
            padded_tokens=padded_tokens,
            padded_tokens_rank=padded_tokens_rank,
            q_rank_spread=q_rank_spread,
            use_mtp=use_mtp,
        )
        with self._memo_lock:
            if memo_key in self.step_memo:
                self.oracle_hits += 1
                if comp_out is not None and memo_key in self._memo_components:
                    comp_out.update(self._memo_components[memo_key])
                return self.step_memo[memo_key]
            inflight = self._memo_inflight.get(memo_key)
            if inflight is None:
                ev = threading.Event()
                holder = {"val": None, "err": None, "comps": None}
                self._memo_inflight[memo_key] = (ev, holder)
                self.oracle_calls += 1
                is_owner = True
            else:
                ev, holder = inflight
                is_owner = False

        if not is_owner:
            ev.wait()
            if holder["err"] is not None:
                raise holder["err"]
            with self._memo_lock:
                self.oracle_hits += 1
            if comp_out is not None and holder.get("comps"):
                comp_out.update(holder["comps"])
            return holder["val"]

        try:
            empty_layer = {"proj": 0, "attn": 0, "ffn": 0, "glue": 0, "comm": 0, "active_exp_local": 0, "moe_straggler_skew": 1.0}
            lm_tokens = max(1, q_dec * dec_q_len + (1 if q_pf > 0 else 0))
            lm_tok_rank = lm_tokens if self.dp_size <= 1 else max(1, q_dec_max * dec_q_len + (1 if q_pf_rank > 0 else 0))
            if is_pure_decode and graph_mode == "full_graph":
                # Full HIP Graph captures LM-head/sampling on the bucket-padded batch as well.
                lm_tok_rank = max(1, q_tot if self.dp_size <= 1 else q_tot_rank)
            vocab_local = max(1, m["vocab"] // self.attn_tp)

            plan = getattr(self.cache, "resource_plan", None)
            op_workers = int(getattr(plan, "op_workers", getattr(self.cache, "max_concurrent_sims", 1)))
            parallel_step = (getattr(self.cache, "oracle_mode", "fast") == "cycle" and op_workers > 1)

            ls_phase = "decode" if (is_pure_decode or (is_mixed and pf_tokens <= dec_seqs * dec_q_len)) else "prefill"
            ls_scope = str(getattr(self.cache, "lockstep_scope", "decode") or "decode").lower()
            lockstep_covers_phase = (
                bool(getattr(self.cache, "lockstep_layer", False))
                and hasattr(self.cache, "eval_full_lockstep_step")
                and self.active_gpus >= 2
                and (ls_scope == "both" or ls_scope == ls_phase)
            )

            n_d = m["dense_layers"]
            n_m = m["moe_layers"]
            ls_tok = int(q_tot_rank if self.dp_size > 1 else q_tot)
            ls_dtype = str(m.get("moe_precision") or m.get("weight_precision") or "fp8")
            _ls_sk_cfg = float(self.profile.get("lockstep_skew_factor", 0.0) or 0.0)
            qr_quant = str(self.profile.get("quick_reduce_quant", "none") or "none").lower()
            _, qr_thresh = self._resolve_custom_ar_thresholds()

            lockstep_applied = False
            lockstep_delta_us = 0.0
            lockstep_skew_us = 0.0
            lockstep_l2_hit_pct = 0.0
            lockstep_fallback_reason = ""
            tot_l2_saved_us = 0.0
            tot_ms_saved_us = 0.0
            mtp_draft_us = 0.0
            d_layer = empty_layer
            m_layer = empty_layer

            if lockstep_covers_phase:
                # Single-truth multi-stream full-lockstep execution in `cycle` mode:
                # ZERO isolated single-GPU `_sim_layer_mixed`, ZERO post-hoc `apply_lockstep_closed_loop`
                # stitching, ZERO heuristic L2/TBO overlap discounts.
                kv_actual = float(avg_dec_kv if ls_phase == "decode" else max(avg_pf_kv, avg_dec_kv))
                if kv_actual <= 0.0:
                    kv_actual = 2048.0
                kv_bpt = max(
                    64,
                    int(round(
                        float(m.get("kv_bytes_per_tok_per_layer") or 0.0)
                        or (
                            float(int(m.get("kv_lora_rank", 512)) + int(m.get("qk_rope_head_dim", 64)))
                            * (1.03125 if "fp8" in str(m.get("kv_cache_dtype") or "fp8").lower() else 2.0)
                        )
                    )),
                )
                full_ls = self.cache.eval_full_lockstep_step(
                    gpu_arch=str(g.get("multi_arch") or g.get("name") or "mi300x"),
                    num_gpus=int(self.active_gpus),
                    phase=ls_phase,
                    batch_tokens=ls_tok,
                    kv_len_actual=kv_actual,
                    n_d=int(n_d),
                    n_m=int(n_m),
                    hidden_dim=int(H),
                    top_k=max(1, int(m.get("topk") or 8)),
                    dtype=ls_dtype,
                    skew_factor=_ls_sk_cfg if _ls_sk_cfg >= 1.0 else 0.0,
                    gpus_per_node=int(self.gpus_per_node),
                    num_layers=int(m.get("num_layers") or (n_d + n_m)),
                    quick_reduce_quant=qr_quant,
                    quick_reduce_threshold_bytes=qr_thresh,
                    kv_bytes_per_tok_per_layer=kv_bpt,
                    include_tail=True,
                    use_mtp=bool(use_mtp and spec_steps > 0),
                    mtp_k=int(spec_steps if use_mtp else 0),
                    mtp_layer_type=str(m.get("mtp_layer_type") or "moe"),
                    multistream_moe=bool(self.multi_stream_overlap),
                )
                if not isinstance(full_ls, dict) or not full_ls.get("valid"):
                    err_detail = str(getattr(self.cache, "_last_lockstep_error", "") or "full_lockstep_report_missing")
                    raise RuntimeError(
                        f"全锁步 cycle 仿真失败 (phase={ls_phase}, tok={ls_tok}, kv={int(round(kv_actual))}): "
                        f"{err_detail}（已按架构约束中止，拒绝回退至单卡孤立拼接）"
                    )
                tot_proj = float(full_ls.get("tot_proj", 0.0) or 0.0)
                tot_attn = float(full_ls.get("tot_attn", 0.0) or 0.0)
                tot_ffn = float(full_ls.get("tot_ffn", 0.0) or 0.0)
                tot_glue = float(full_ls.get("tot_glue", 0.0) or 0.0)
                tot_comm = float(full_ls.get("tot_comm", 0.0) or 0.0)
                lm_head_us = float(full_ls.get("lm_head_us", 0.0) or 0.0)
                sample_us = float(full_ls.get("sample_us", 0.0) or 0.0)
                mtp_draft_us = float(full_ls.get("mtp_draft_us", 0.0) or 0.0)
                if use_mtp and spec_steps > 0:
                    draft_in_graph = (graph_mode == "full_graph" and p.get("spec_draft_graph_enabled", True))
                    draft_disp_us = p["draft_kernels"] * (
                        p["host_hip_graph_us_per_kernel"] if draft_in_graph else p["host_eager_us_per_kernel"]
                    )
                    mtp_draft_us += spec_steps * draft_disp_us
                tot_ms_saved_us = float(full_ls.get("multi_stream_saved_us", 0.0) or 0.0)
                lockstep_applied = True
                lockstep_skew_us = float(full_ls.get("lockstep_skew_us", 0.0) or 0.0)
                lockstep_l2_hit_pct = float(full_ls.get("cross_kernel_hit_rate_pct", 0.0) or 0.0)
                if hasattr(self.cache, "record_lockstep_step_telemetry"):
                    self.cache.record_lockstep_step_telemetry({
                        "applied": True,
                        "lockstep_delta_pct": 0.0,
                        "lockstep_delta_us": 0.0,
                        "lockstep_skew_added_us": lockstep_skew_us,
                        "lockstep_l2_saved_us": 0.0,
                        "heuristic_l2_stripped_us": 0.0,
                        "cross_kernel_hit_rate_pct": lockstep_l2_hit_pct,
                    })
                # Cheap O(1) active-expert summary for DES telemetry without running any single-op C++ sim
                n_routed = max(1, int(m.get("n_routed_experts") or 256))
                exp_local = max(1, n_routed // max(1, int(self.ep_size)))
                pairs = max(1, int(ls_tok) * max(1, int(m.get("topk") or 8)))
                act_exp_est = max(1.0, float(exp_local) * (1.0 - (1.0 - 1.0 / float(n_routed)) ** float(pairs)))
                m_layer = {
                    "active_exp_local": int(round(act_exp_est)),
                    "moe_straggler_skew": float(_ls_sk_cfg if _ls_sk_cfg >= 1.0 else (q_skew or 1.45)),
                    "tbo_active": bool(self.multi_stream_overlap and tot_ms_saved_us > 0.0),
                }
            else:
                _kl_t = getattr(self.cache, "kernel_lock", None)
                _lm_lk = _kl_t.lookup("lm_head_proj", phase="tail", m_tokens=max(1, int(lm_tok_rank))) if (_kl_t is not None and hasattr(_kl_t, "lookup")) else None
                _lm_co = (_lm_lk.primary_kernel.co_path if (_lm_lk is not None and _lm_lk.primary_kernel and _lm_lk.primary_kernel.co_path) else "")
                if parallel_step:
                    with ThreadPoolExecutor(max_workers=min(4, max(op_workers, 4))) as pool:
                        f_d = (
                            pool.submit(
                                self._sim_layer_mixed, "dense", q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew,
                                total_tokens_padded_rank=q_tot_rank,
                                skip_strict_comm_for_lockstep=False,
                            )
                            if n_d > 0 else None
                        )
                        f_m = (
                            pool.submit(
                                self._sim_layer_mixed, "moe", q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew,
                                total_tokens_padded_rank=q_tot_rank,
                                skip_strict_comm_for_lockstep=False,
                            )
                            if n_m > 0 else None
                        )
                        f_lm = pool.submit(self._sim_gemm, lm_tok_rank, vocab_local, H, _lm_co, "bf16", 2.0)
                        f_samp = pool.submit(
                            self._glue_stream, g["single_arch"], lm_tok_rank * vocab_local * 2, 4, cus, "sample_verify"
                        )
                        d_layer = f_d.result() if f_d is not None else empty_layer
                        m_layer = f_m.result() if f_m is not None else d_layer
                        lm_head_us = f_lm.result()
                        sample_us = f_samp.result()
                else:
                    d_layer = (
                        self._sim_layer_mixed("dense", q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew,
                                              total_tokens_padded_rank=q_tot_rank,
                                              skip_strict_comm_for_lockstep=False)
                        if n_d > 0 else empty_layer
                    )
                    m_layer = (
                        self._sim_layer_mixed("moe", q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew,
                                              total_tokens_padded_rank=q_tot_rank,
                                              skip_strict_comm_for_lockstep=False)
                        if n_m > 0 else d_layer
                    )
                    lm_head_us = self._sim_gemm(lm_tok_rank, vocab_local, H, co_override=_lm_co, precision="bf16", weight_bpe=2.0)
                    sample_us = self._glue_stream(g["single_arch"], lm_tok_rank * vocab_local * 2, valu_per_line=4, cus=cus, tag="sample_verify")

                tot_proj = n_d * d_layer["proj"] + n_m * m_layer["proj"]
                tot_attn = n_d * d_layer["attn"] + n_m * m_layer["attn"]
                tot_ffn = n_d * d_layer["ffn"] + n_m * m_layer["ffn"]
                tot_glue = n_d * d_layer["glue"] + n_m * m_layer["glue"]
                tot_comm = n_d * d_layer["comm"] + n_m * m_layer["comm"]
                tot_l2_saved_us = n_d * d_layer.get("l2_warm_saved_us", 0.0) + n_m * m_layer.get("l2_warm_saved_us", 0.0)
                tot_ms_saved_us = n_d * d_layer.get("multi_stream_saved_us", 0.0) + n_m * m_layer.get("multi_stream_saved_us", 0.0)

            tot_glue += lm_head_us + sample_us

            # Kernel dispatch overhead depends on Full HIP Graph vs Piecewise vs Eager
            kernels_target = m["num_layers"] * p["kernels_per_layer"] + p["kernels_fixed"]
            if graph_mode == "full_graph":
                per_k_us = p["host_hip_graph_us_per_kernel"]
            elif graph_mode == "piecewise":
                pieces_mult = max(1.0, float(p.get("graph_pieces_per_layer", 2)) / 2.0)
                per_k_us = p.get("host_piecewise_us_per_kernel", 1.8) * pieces_mult
            else:
                per_k_us = p["host_eager_us_per_kernel"]
            dispatch_us = kernels_target * per_k_us

            # Cycle-accurate graph-replay vs eager-fallback launch overhead when graph_capture_and_jit
            # specifies launch overheads OR when batch tokens exceed max(capture_buckets).
            gc_policy = self._resolve_graph_capture_policy()
            gc_buckets = gc_policy["capture_buckets"]
            gc_max_bucket = max(gc_buckets) if gc_buckets else 0
            gc_bucket_overflow = bool(gc_buckets and raw_tokens_rank > gc_max_bucket)
            gc_replay_cyc = gc_policy["replay_launch_overhead_cyc"]
            gc_eager_cyc = gc_policy["eager_fallback_launch_overhead_cyc"]
            gpu_clk_ghz = self._resolve_gpu_clock_ghz()
            launch_overhead_cyc = 0
            launch_overhead_us = 0.0
            is_graph_replay = False
            is_eager_fallback = False
            apply_gc_launch = gc_policy["has_graph_capture_spec"] and (
                gc_policy["has_explicit_launch_overhead"] or gc_bucket_overflow
            )
            if apply_gc_launch:
                if graph_mode == "full_graph":
                    is_graph_replay = True
                    if gc_replay_cyc is not None:
                        launch_overhead_cyc = int(gc_replay_cyc)
                elif graph_mode == "eager":
                    is_eager_fallback = True
                    if gc_eager_cyc is not None:
                        launch_overhead_cyc = int(gc_eager_cyc)
                    elif gc_bucket_overflow:
                        launch_overhead_cyc = 6000
                elif graph_mode == "piecewise":
                    if gc_bucket_overflow and gc_eager_cyc is not None:
                        is_eager_fallback = True
                        launch_overhead_cyc = int(gc_eager_cyc)
                    elif gc_replay_cyc is not None:
                        is_graph_replay = True
                        launch_overhead_cyc = int(gc_replay_cyc)
                if launch_overhead_cyc > 0:
                    launch_overhead_us = launch_overhead_cyc / (gpu_clk_ghz * 1000.0)
                    dispatch_us += launch_overhead_us

            # Optional MTP / EAGLE / NEXTN Draft steps (non-lockstep path only; lockstep already includes MTP)
            if use_mtp and not lockstep_covers_phase:
                draft_tok_per_seq = max(1, spec_topk)
                draft_layer = self._sim_layer_mixed(
                    m["mtp_layer_type"], max(1, q_dec * draft_tok_per_seq), q_dec, q_dec_max, draft_tok_per_seq, q_dkv, 0, 0, 0, q_skew,
                    skip_strict_comm_for_lockstep=False,
                )
                d_proj = float(draft_layer["proj"])
                d_attn = float(draft_layer["attn"])
                d_ffn = float(draft_layer["ffn"])
                d_glue = float(draft_layer["glue"])
                d_comm = float(draft_layer["comm"])
                seqs_rank = (q_dec * draft_tok_per_seq) if self.dp_size <= 1 else max(1, q_dec_max * draft_tok_per_seq)
                _kl_m = getattr(self.cache, "kernel_lock", None)
                _eh_lk = _kl_m.lookup("mtp_eh_proj", phase="mtp", m_tokens=max(1, int(seqs_rank))) if (_kl_m is not None and hasattr(_kl_m, "lookup")) else None
                _eh_co = (_eh_lk.primary_kernel.co_path if (_eh_lk is not None and _eh_lk.primary_kernel and _eh_lk.primary_kernel.co_path) else "")
                _dlm_lk = _kl_m.lookup("mtp_shared_head_lm_head", phase="mtp", m_tokens=max(1, int(seqs_rank))) if (_kl_m is not None and hasattr(_kl_m, "lookup")) else None
                _dlm_co = (_dlm_lk.primary_kernel.co_path if (_dlm_lk is not None and _dlm_lk.primary_kernel and _dlm_lk.primary_kernel.co_path) else "")
                eh_proj_us = self._sim_gemm(seqs_rank, H, 2 * H, co_override=_eh_co, precision="bf16", weight_bpe=2.0) if m.get("mtp_has_eh_proj") else 0.0
                eh_norm_us = self._glue_stream(g["single_arch"], seqs_rank * 2 * H * 2, valu_per_line=6, cus=cus, tag="mtp_eh_norm")
                draft_lm_us = self._sim_gemm(seqs_rank, vocab_local, H, co_override=_dlm_co, precision="bf16", weight_bpe=2.0)
                draft_sample_us = self._glue_stream(g["single_arch"], seqs_rank * vocab_local * 2, valu_per_line=4, cus=cus, tag="mtp_sample")
                draft_in_graph = (graph_mode == "full_graph" and p.get("spec_draft_graph_enabled", True))
                draft_disp_us = p["draft_kernels"] * (p["host_hip_graph_us_per_kernel"] if draft_in_graph else p["host_eager_us_per_kernel"])
                one_draft_us = (
                    eh_norm_us + eh_proj_us
                    + d_proj + d_attn + d_ffn
                    + d_glue + d_comm
                    + draft_lm_us + draft_sample_us + draft_disp_us
                )
                mtp_draft_us = spec_steps * one_draft_us

            # Pipeline Parallelism (PP > 1): inter-stage RDMA P2P activation handoffs
            if self.pp_size > 1:
                pp_act_bytes = max(16384, int(max(1, raw_tokens_rank) * H * 2))
                p2p_us = self._call_xgmi_comm(g["multi_arch"], pp_act_bytes, mode="p2p", num_gpus=self.active_gpus)
                tot_comm += (self.pp_size - 1) * p2p_us

            # DP-Attention cross-rank metadata synchronization (all-gather batch phase/token counts)
            dp_sync_mode = str(p.get("dp_attn_sync_mode", "mode_align") or "mode_align").lower()
            dp_sync_us = 0.0
            if self.dp_size > 1 and dp_sync_mode != "independent":
                base_sync = 18.0 if dp_sync_mode == "mode_align" else 12.0
                if self.is_multi_node:
                    base_sync += 4.5 * math.ceil(math.log2(float(self.num_nodes)))
                dp_sync_us = base_sync
            gpu_us = tot_proj + tot_attn + tot_ffn + tot_glue + tot_comm + dispatch_us + mtp_draft_us + dp_sync_us

            # Host CPU scheduler/input preparation overhead (per-DP-rank worker!) & Overlap Scheduler
            num_active_seqs_rank = (dec_bs_local if self.dp_size > 1 else dec_seqs) + (1 if (pf_tok_max_rank if self.dp_size > 1 else pf_tokens) > 0 else 0)
            host_prep_us = p["host_prep_base_us"] + p["host_prep_per_seq_us"] * num_active_seqs_rank
            if is_mixed or pf_tokens > 0:
                host_prep_us += 180.0
            host_sync_us = p["host_sync_us"] + (dp_sync_us * 0.5 if self.dp_size > 1 else 0.0)

            if p.get("overlap_scheduler", True):
                step_us = max(gpu_us, host_prep_us) + host_sync_us
                host_bound = (host_prep_us > gpu_us)
            else:
                step_us = gpu_us + host_prep_us + host_sync_us
                host_bound = True

            comps = None
            if comp_out is not None or self.surrogate is not None:
                comps = {
                    "proj_ms": tot_proj / 1000.0,
                    "attn_ms": tot_attn / 1000.0,
                    "ffn_ms": tot_ffn / 1000.0,
                    "glue_ms": tot_glue / 1000.0,
                    "comm_ms": tot_comm / 1000.0,
                    "gpu_ms": gpu_us / 1000.0,
                    "host_prep_ms": host_prep_us / 1000.0,
                    "dispatch_ms": dispatch_us / 1000.0,
                    "dp_sync_ms": dp_sync_us / 1000.0,
                    "step_ms": step_us / 1000.0,
                }
            res = {
                "step_ms": step_us / 1000.0,
                "gpu_ms": gpu_us / 1000.0,
                "host_prep_ms": host_prep_us / 1000.0,
                "dispatch_ms": dispatch_us / 1000.0,
                "comm_ms": tot_comm / 1000.0,
                "graph_mode": graph_mode,
                "host_bound": host_bound,
                "use_mtp": use_mtp,
                "spec_disabled_by_bs": spec_disabled_by_bs,
                "active_exp_local": m_layer["active_exp_local"],
                "moe_straggler_skew": round(float(m_layer.get("moe_straggler_skew", 1.0)), 4),
                "tbo_active": bool(m_layer.get("tbo_active", False)),
                "dp_sync_ms": dp_sync_us / 1000.0,
                "l2_warm_residency": self.l2_warm_residency,
                "multi_stream_overlap": self.multi_stream_overlap,
                "l2_warm_saved_ms": round(tot_l2_saved_us / 1000.0, 4),
                "multi_stream_saved_ms": round(tot_ms_saved_us / 1000.0, 4),
                "lockstep_applied": lockstep_applied,
                "lockstep_fallback_reason": lockstep_fallback_reason,
                "lockstep_delta_ms": round(lockstep_delta_us / 1000.0, 4),
                "lockstep_skew_ms": round(lockstep_skew_us / 1000.0, 4),
                "lockstep_l2_hit_pct": round(lockstep_l2_hit_pct, 2),
            }
            if gc_policy["has_graph_capture_spec"]:
                res["graph_replay"] = is_graph_replay
                res["eager_fallback"] = is_eager_fallback
                res["graph_bucket_overflow"] = gc_bucket_overflow
                res["graph_max_bucket"] = gc_max_bucket
                res["graph_launch_overhead_cyc"] = launch_overhead_cyc
                res["graph_launch_overhead_ms"] = launch_overhead_us / 1000.0
                res["gpu_clock_ghz"] = gpu_clk_ghz
        except BaseException as exc:
            with self._memo_lock:
                holder["err"] = exc
                self._memo_inflight.pop(memo_key, None)
                ev.set()
            raise

        with self._memo_lock:
            self.step_memo[memo_key] = res
            if comps is not None:
                self._memo_components[memo_key] = comps
            holder["val"] = res
            holder["comps"] = comps
            self._memo_inflight.pop(memo_key, None)
            ev.set()
        if comp_out is not None and comps is not None:
            comp_out.update(comps)
        return res
