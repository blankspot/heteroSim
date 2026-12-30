"""Zero-dependency symbolic execution tracer for SGLang DeepSeek models (L3).

Executes real SGLang `srt` Python forward methods from an extracted source tree or tarball
(`sglang_srt_src.tar.gz` / `full_src.tar.gz`) using shape+dtype-only symbolic tensors and
kernel/collective stubs. Parameters (`batch`, `ep`, `tp`, `dp`, `moe_dense_tp_size`,
`capture`, `fused_decode_mla`, `gfx_arch`, `model_spec`) are derived directly from L4
workload/deployment inputs and L3 framework profile/probe metadata.

No torch, GPU, or Docker is required.
"""
from __future__ import annotations

import __future__
import ast
import builtins
import csv
import os
import re
import statistics
import sys
import tarfile
import tempfile
import types
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, IntEnum, auto
from functools import partial
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Zero-dependency symbolic CUDA/HIP Stream & Event primitives (L3)
# ---------------------------------------------------------------------------
class SymEvent:
    """Zero-dependency symbolic CUDA/HIP event for multi-stream DAG tracing."""

    def __init__(
        self,
        name: str = "",
        enable_timing: bool = False,
        _runtime: Optional["_SymCudaRuntime"] = None,
    ) -> None:
        self._runtime = _runtime
        if not name:
            name = _runtime._next_event_name("ev") if _runtime is not None else "ev_0"
        self.name = str(name)
        self.enable_timing = bool(enable_timing)
        self.recorded = False
        self.recorded_stream = ""
        self.recorded_seq = 0

    def record(self, stream: Optional["SymStream"] = None) -> "SymEvent":
        s = stream
        if s is None and self._runtime is not None:
            s = self._runtime.current_stream()
        s_name = s.name if s is not None else "main"
        self.recorded = True
        self.recorded_stream = s_name
        if s is not None and self.name not in s.record_events:
            s.record_events.append(self.name)
        if self._runtime is not None:
            self.recorded_seq = self._runtime.on_event_record(self.name, s_name)
        return self

    def synchronize(self) -> None:
        return None

    def query(self) -> bool:
        return self.recorded

    def elapsed_time(self, end_event: "SymEvent") -> float:
        return 0.0

    def __repr__(self) -> str:
        return f"SymEvent({self.name!r}, recorded={self.recorded}, stream={self.recorded_stream!r})"


class SymStream:
    """Zero-dependency symbolic CUDA/HIP stream with wait/record semantics."""

    def __init__(
        self,
        name: str = "",
        priority: int = 0,
        _runtime: Optional["_SymCudaRuntime"] = None,
    ) -> None:
        self._runtime = _runtime
        if not name:
            name = _runtime._next_stream_name("stream") if _runtime is not None else "main"
        self.name = str(name)
        self.priority = int(priority)
        self.wait_events: List[str] = []
        self.record_events: List[str] = []
        self.waited_streams: List[str] = []
        if _runtime is not None:
            _runtime.register_stream(self)

    @property
    def cuda_stream(self) -> int:
        return abs(hash(self.name)) % (1 << 31)

    def wait_event(self, event: Any) -> None:
        ev_name = event.name if isinstance(event, SymEvent) else str(event)
        if ev_name not in self.wait_events:
            self.wait_events.append(ev_name)
        if self._runtime is not None:
            self._runtime.on_stream_wait_event(self.name, ev_name)

    def wait_stream(self, other: "SymStream") -> None:
        if other is None or other is self:
            return
        if other.name not in self.waited_streams:
            self.waited_streams.append(other.name)
        if self._runtime is not None:
            ev_name = self._runtime._next_event_name(f"ev_sync_{other.name}_to_{self.name}")
            ev = SymEvent(ev_name, _runtime=self._runtime)
            ev.record(other)
            self.wait_event(ev)
        else:
            ev_name = f"ev_sync_{other.name}_to_{self.name}"
            if ev_name not in other.record_events:
                other.record_events.append(ev_name)
            if ev_name not in self.wait_events:
                self.wait_events.append(ev_name)

    def record_event(self, event: Optional[SymEvent] = None) -> SymEvent:
        ev = event if isinstance(event, SymEvent) else SymEvent(_runtime=self._runtime)
        return ev.record(self)

    def synchronize(self) -> None:
        return None

    def __enter__(self) -> "SymStream":
        if self._runtime is not None:
            self._runtime.push_stream(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._runtime is not None:
            self._runtime.pop_stream()

    def __repr__(self) -> str:
        return f"SymStream({self.name!r}, priority={self.priority})"


class _SymCudaRuntime:
    """Tracks symbolic streams, events, and launch contexts for `torch.cuda.*` stubs."""

    def __init__(self, rows_ref: Optional[List[Dict[str, Any]]] = None) -> None:
        self._rows_ref = rows_ref
        self._stream_seq = 0
        self._event_seq = 0
        self.streams: Dict[str, SymStream] = {}
        self._pending_waits: Dict[str, List[str]] = {}
        self._pending_records: Dict[str, List[str]] = {}
        self._last_row_idx: Dict[str, int] = {}
        self.event_log: List[Dict[str, Any]] = []
        self._launch_ctx_stack: List[str] = []
        self.main_stream = SymStream("main", priority=0, _runtime=self)
        self._stack: List[SymStream] = [self.main_stream]

    def _next_stream_name(self, prefix: str = "stream") -> str:
        self._stream_seq += 1
        return f"{prefix}_{self._stream_seq}"

    def _next_event_name(self, prefix: str = "ev") -> str:
        self._event_seq += 1
        return f"{prefix}_{self._event_seq}"

    def register_stream(self, s: SymStream) -> None:
        self.streams[s.name] = s

    def Stream(self, name: str = "", priority: int = 0, **kw: Any) -> SymStream:
        if name and name in self.streams:
            return self.streams[name]
        return SymStream(name=name, priority=priority, _runtime=self)

    def Event(self, name: str = "", enable_timing: bool = False, **kw: Any) -> SymEvent:
        return SymEvent(name=name, enable_timing=enable_timing, _runtime=self)

    def current_stream(self, device: Any = None) -> SymStream:
        return self._stack[-1]

    def default_stream(self, device: Any = None) -> SymStream:
        return self.main_stream

    def push_stream(self, s: SymStream) -> None:
        if s.name not in self.streams:
            self.register_stream(s)
        self._stack.append(s)

    def pop_stream(self) -> None:
        if len(self._stack) > 1:
            self._stack.pop()

    @contextmanager
    def stream(self, s: Optional[SymStream]):
        if s is None:
            yield self.current_stream()
            return
        self.push_stream(s)
        try:
            yield s
        finally:
            self.pop_stream()

    @contextmanager
    def launch_context(self, name: str):
        self._launch_ctx_stack.append(str(name or ""))
        try:
            yield
        finally:
            self._launch_ctx_stack.pop()

    def current_launch_context(self) -> str:
        return self._launch_ctx_stack[-1] if self._launch_ctx_stack else ""

    def synchronize(self, device: Any = None) -> None:
        return None

    def on_event_record(self, ev_name: str, stream_name: str) -> int:
        seq = len(self.event_log) + 1
        self.event_log.append({"seq": seq, "kind": "record", "event": ev_name, "stream": stream_name})
        idx = self._last_row_idx.get(stream_name)
        if self._rows_ref is not None and idx is not None and 0 <= idx < len(self._rows_ref):
            recs = self._rows_ref[idx].setdefault("record_events", [])
            if ev_name not in recs:
                recs.append(ev_name)
        else:
            lst = self._pending_records.setdefault(stream_name, [])
            if ev_name not in lst:
                lst.append(ev_name)
        return seq

    def on_stream_wait_event(self, stream_name: str, ev_name: str) -> None:
        seq = len(self.event_log) + 1
        self.event_log.append({"seq": seq, "kind": "wait", "event": ev_name, "stream": stream_name})
        lst = self._pending_waits.setdefault(stream_name, [])
        if ev_name not in lst:
            lst.append(ev_name)

    def consume_op_sync_state(self) -> Tuple[str, int, List[str], List[str], str]:
        cur = self.current_stream()
        waits = self._pending_waits.pop(cur.name, [])
        recs = self._pending_records.pop(cur.name, [])
        return cur.name, int(cur.priority), list(waits), list(recs), self.current_launch_context()

    def on_op_logged(self, stream_name: str, row_idx: int) -> None:
        self._last_row_idx[stream_name] = int(row_idx)

_DTYPE_BYTES: Dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
    "int32": 4.0,
    "int64": 8.0,
    "uint8": 1.0,
    "fp8_e4m3fn": 1.0,
    "fp8_e4m3fnuz": 1.0,
    "fp8_e5m2": 1.0,
    "fp8_e8m0fnu": 1.0,
    "fp4_e2m1fn_x2": 0.5,
}

_SRT_TAR_PREFIXES = ("sglang_srt/", "sglang/srt/", "srt/", "")
_SRT_SUBDIRS = ("", "srt", os.path.join("sglang", "srt"))
_ROOTFS_SRT_CANDIDATES = (
    os.path.join("sgl-workspace", "sglang", "python", "sglang", "srt"),
    os.path.join("opt", "venv", "lib", "python3.10", "site-packages", "sglang", "srt"),
    os.path.join("opt", "venv", "lib", "python3.12", "site-packages", "sglang", "srt"),
    os.path.join("usr", "local", "lib", "python3.10", "dist-packages", "sglang", "srt"),
    os.path.join("usr", "local", "lib", "python3.12", "dist-packages", "sglang", "srt"),
)


def _norm_precision_from_dtype(dtype: str, default: str = "fp8") -> str:
    d = str(dtype or "").lower().strip()
    if "fp8" in d or "float8" in d:
        return "fp8"
    if "fp4" in d or "float4" in d:
        return "fp4"
    if "bf16" in d or "bfloat16" in d:
        return "bf16"
    if "fp16" in d or "float16" in d:
        return "fp16"
    if "int8" in d:
        return "int8"
    if "fp32" in d or "float32" in d:
        return "fp32"
    return default


def _dtype_bpe(dtype: str, default: float = 2.0) -> float:
    return float(_DTYPE_BYTES.get(str(dtype or "").lower().strip(), default))


def _tensor_bytes(info: Dict[str, Any]) -> int:
    shape = info.get("shape") or ()
    n = 1
    for d in shape:
        n *= max(1, int(d))
    return int(round(n * _dtype_bpe(str(info.get("dtype") or "bf16"))))


def _is_srt_dir(path: str) -> bool:
    return bool(path and os.path.isdir(path) and os.path.isfile(os.path.join(path, "models", "deepseek_v2.py")))


def _is_srt_tar(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    low = path.lower()
    if not (low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".tar")):
        return False
    return True


def discover_sglang_src(
    *,
    sglang_src: str = "",
    dryrun_pack_dir: str = "",
    from_rootfs: str = "",
    catalog_dir: str = "",
) -> str:
    """Locate an SGLang `srt` source archive or directory without touching demo folders."""
    explicit = [str(sglang_src or "").strip(), os.environ.get("HSIM_SGLANG_SRC", "").strip()]
    for cand in explicit:
        if not cand:
            continue
        if _is_srt_tar(cand) or _is_srt_dir(cand):
            return cand
        for sub in _SRT_SUBDIRS:
            p = os.path.join(cand, sub) if sub else cand
            if _is_srt_dir(p):
                return p

    cat = str(catalog_dir or os.environ.get("HSIM_IMAGE_CATALOG_DIR", "")).strip()
    if cat and os.path.isdir(cat):
        for rel in (
            os.path.join("dryrun", "sglang_srt_src.tar.gz"),
            "sglang_srt_src.tar.gz",
            os.path.join("dryrun", "sglang_srt"),
            "sglang_srt",
        ):
            p = os.path.join(cat, rel)
            if _is_srt_tar(p) or _is_srt_dir(p):
                return p

    if dryrun_pack_dir and os.path.isdir(dryrun_pack_dir):
        for rel in ("sglang_srt_src.tar.gz", "sglang_srt"):
            p = os.path.join(dryrun_pack_dir, rel)
            if _is_srt_tar(p) or _is_srt_dir(p):
                return p

    if from_rootfs and os.path.isdir(from_rootfs):
        for rel in _ROOTFS_SRT_CANDIDATES:
            p = os.path.join(from_rootfs, rel)
            if _is_srt_dir(p):
                return p
    return ""


class _SourceLoader:
    """Loads individual AST nodes from an SGLang `srt` tarball or directory, keeping line numbers."""

    def __init__(self, src_path: str, ns: Dict[str, Any]):
        self.src_path = src_path
        self.ns = ns
        self.trees: Dict[str, ast.Module] = {}
        self.loaded_files: set = set()
        self._tar: Optional[tarfile.TarFile] = None
        self._prefix = ""
        self._members: Dict[str, tarfile.TarInfo] = {}
        if os.path.isdir(src_path):
            self._dir = ""
            for sub in _SRT_SUBDIRS:
                cand = os.path.join(src_path, sub) if sub else src_path
                if _is_srt_dir(cand):
                    self._dir = cand
                    break
            if not self._dir:
                raise FileNotFoundError(f"sglang/srt/models/deepseek_v2.py not found under {src_path}")
        else:
            self._dir = ""
            self._tar = tarfile.open(src_path, "r:*")
            names = {}
            for m in self._tar.getmembers():
                nm = m.name.lstrip("./")
                names[nm] = m
            self._members = names
            for pfx in _SRT_TAR_PREFIXES:
                if f"{pfx}models/deepseek_v2.py" in names:
                    self._prefix = pfx
                    break
            else:
                self._tar.close()
                self._tar = None
                raise FileNotFoundError(f"models/deepseek_v2.py not found inside archive {src_path}")

    def close(self) -> None:
        if self._tar is not None:
            try:
                self._tar.close()
            finally:
                self._tar = None

    def __enter__(self) -> "_SourceLoader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def read_text(self, rel: str) -> str:
        rel_n = rel.replace("\\", "/").lstrip("/")
        if self._tar is not None:
            mi = self._members.get(self._prefix + rel_n)
            if mi is None:
                raise FileNotFoundError(f"{rel_n} not found in {self.src_path}")
            fobj = self._tar.extractfile(mi)
            if fobj is None:
                raise FileNotFoundError(f"cannot extract {rel_n} from {self.src_path}")
            return fobj.read().decode("utf-8", errors="replace")
        full = os.path.join(self._dir, rel_n)
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _tree(self, rel: str) -> ast.Module:
        if rel not in self.trees:
            self.trees[rel] = ast.parse(self.read_text(rel))
            self.loaded_files.add(rel)
        return self.trees[rel]

    def get(self, rel: str, name: str) -> Any:
        tree = self._tree(rel)
        cls, _, func = name.rpartition(".")
        body: Sequence[ast.stmt] = tree.body
        if cls:
            body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body
        for node in body:
            targets = [getattr(t, "id", None) for t in getattr(node, "targets", [])]
            if getattr(node, "name", None) == func or func in targets:
                if hasattr(node, "decorator_list") and not isinstance(node, ast.ClassDef):
                    node.decorator_list = []
                code = compile(
                    ast.Module(body=[node], type_ignores=[]),
                    rel,
                    "exec",
                    flags=__future__.annotations.compiler_flag,
                )
                exec(code, self.ns)
                return self.ns[func]
        raise LookupError(f"{rel} does not define {name}")

    def method_name(self, rel: str, func: str) -> str:
        tree = self._tree(rel)
        for c in tree.body:
            if isinstance(c, ast.ClassDef) and any(getattr(n, "name", "") == func for n in c.body):
                return f"{c.name}.{func}"
        raise LookupError(f"{rel} does not define method {func}")

    def extract_srt_to_dir(self, dest_dir: str) -> str:
        if self._dir:
            return self._dir
        assert self._tar is not None
        out = os.path.join(dest_dir, "srt")
        os.makedirs(out, exist_ok=True)
        for nm, mi in self._members.items():
            if not mi.isfile() or not nm.startswith(self._prefix):
                continue
            rel = nm[len(self._prefix):]
            if not rel or ".." in rel.split("/") or not rel.endswith(".py"):
                continue
            dst = os.path.join(out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            fobj = self._tar.extractfile(mi)
            if fobj is not None:
                with open(dst, "wb") as wf:
                    wf.write(fobj.read())
        return out


def _as_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(int(v))
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return default


def resolve_l4_symbolic_params(
    *,
    model_spec: Dict[str, Any],
    topology: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
    runtime_probe: Optional[Dict[str, Any]] = None,
    l4_context: Optional[Dict[str, Any]] = None,
    gfx_arch: str = "gfx942",
) -> Dict[str, Any]:
    """Derive symbolic execution parameters strictly from L4 inputs + L3 profile/topology."""
    ms = model_spec or {}
    topo = topology or {}
    prof = profile or {}
    rt = runtime_probe or {}
    sa = dict(rt.get("server_args") or {})
    env = dict(rt.get("env_vars") or {})
    l4 = dict(l4_context or {})

    ep = max(1, int(topo.get("ep_size") or prof.get("ep_size") or 1))
    attn_tp = max(1, int(topo.get("attn_tp_size") or 1))
    tp_size = max(1, int(topo.get("tp_size") or (ep if topo.get("enable_dp_attention") else attn_tp)))
    dp_size = max(1, int(topo.get("dp_size") or (ep if topo.get("enable_dp_attention") else 1)))
    enable_dp_attn = bool(topo.get("enable_dp_attention", dp_size > 1 and attn_tp == 1))

    # Derive decode batch size per DP rank from L4 context
    batch_source = "default_32"
    batch_tokens = int(l4.get("batch_tokens") or 0)
    if batch_tokens > 0:
        batch = batch_tokens
        batch_source = "l4.batch_tokens"
    elif l4.get("concurrencies"):
        concs = [max(1, int(c)) for c in l4["concurrencies"] if int(c or 0) > 0]
        if concs:
            med = int(round(statistics.median(concs)))
            batch = max(1, int(round(med / float(max(1, dp_size)))))
            batch_source = "l4.concurrencies_median_per_dp"
        else:
            batch = 32
    else:
        batch = 32

    # Capture mode from L4 override or L3 hip_graph_mode
    if l4.get("capture") is not None:
        capture = _as_bool(l4.get("capture"), True)
        capture_source = "l4.capture"
    else:
        hg = str(prof.get("hip_graph_mode") or "full_decode_only").strip().lower()
        capture = hg not in ("none", "disabled", "off", "0", "false")
        capture_source = "profile.hip_graph_mode"

    # Dense MLP TP override (None => SGLang default: follow tp_size)
    moe_dense_tp_size: Optional[int] = None
    for src in (l4, prof, sa):
        if "moe_dense_tp_size" in src and src["moe_dense_tp_size"] is not None:
            try:
                v = int(src["moe_dense_tp_size"])
                moe_dense_tp_size = v if v > 0 else None
                break
            except (TypeError, ValueError):
                pass

    # MoE A2A backend
    a2a = ""
    a2a_inferred = False
    for src in (l4, prof, sa):
        cand = str(src.get("moe_a2a_backend") or "").strip().lower()
        if cand and cand != "none":
            a2a = cand
            break
    if not a2a:
        if ep > 1 and enable_dp_attn:
            a2a = "mori"
            a2a_inferred = True
        else:
            a2a = "none"

    gfx_low = str(gfx_arch or "gfx942").lower()
    is_gfx95 = any(k in gfx_low for k in ("gfx950", "mi350", "mi355"))
    fp8_dtype = "fp8_e4m3fn" if is_gfx95 else "fp8_e4m3fnuz"

    if l4.get("fused_decode_mla") is not None:
        fused_decode_mla = _as_bool(l4.get("fused_decode_mla"), False)
    elif prof.get("fused_decode_mla") is not None:
        fused_decode_mla = _as_bool(prof.get("fused_decode_mla"), False)
    elif "SGLANG_ROCM_FUSED_DECODE_MLA" in env:
        fused_decode_mla = _as_bool(env.get("SGLANG_ROCM_FUSED_DECODE_MLA"), False)
    else:
        fused_decode_mla = False

    use_aiter = _as_bool(
        l4.get("use_aiter", prof.get("use_aiter", env.get("SGLANG_USE_AITER", True))),
        True,
    )
    aiter_fmoe_2stage = _as_bool(prof.get("aiter_fmoe_2stage", True), True)
    tbo_enabled = _as_bool(l4.get("tbo_enabled", prof.get("tbo_enabled", False)), False)
    sbo_enabled = _as_bool(l4.get("sbo_enabled", prof.get("sbo_enabled", False)), False)
    shared_expert_alt_stream = _as_bool(
        l4.get("shared_expert_alt_stream", prof.get("shared_expert_alt_stream", False)), False
    )
    pd_kv_layer_push = _as_bool(
        l4.get("pd_kv_layer_push", prof.get("pd_kv_layer_push", False)), False
    )
    eplb_enabled = _as_bool(l4.get("eplb_enabled", prof.get("eplb_enabled", False)), False)
    kv_cache_dtype = str(prof.get("kv_cache_dtype") or "").lower().strip()
    weight_prec = str(ms.get("weight_precision") or "fp8").lower().strip()
    attn_prec = str(ms.get("attn_precision") or weight_prec).lower().strip()
    moe_prec = str(ms.get("moe_precision") or weight_prec).lower().strip()
    if weight_prec == "mxfp4":
        weight_prec = "fp4"
    if attn_prec == "mxfp4":
        attn_prec = "fp4"
    if moe_prec == "mxfp4":
        moe_prec = "fp4"

    cfg = {
        "hidden_size": int(ms.get("H") or 7168),
        "num_attention_heads": int(ms.get("n_heads") or 128),
        "q_lora_rank": int(ms.get("q_lora") or 1536),
        "kv_lora_rank": int(ms.get("kv_lora") or 512),
        "qk_nope_head_dim": int(ms.get("qk_nope") or 128),
        "qk_rope_head_dim": int(ms.get("qk_rope") or 64),
        "v_head_dim": int(ms.get("v_dim") or 128),
        "intermediate_size": int(ms.get("dense_inter") or 18432),
        "moe_intermediate_size": int(ms.get("moe_inter") or 2048),
        "n_routed_experts": int(ms.get("n_routed") or 256),
        "n_shared_experts": int(ms.get("n_shared") or 1),
        "num_experts_per_tok": int(ms.get("topk") or 8),
        "first_k_dense_replace": int(ms.get("dense_layers") if ms.get("dense_layers") is not None else 3),
        "num_hidden_layers": int(ms.get("num_layers") or 61),
        "routed_scaling_factor": float(ms.get("routed_scaling_factor") or 2.5),
    }

    return {
        "cfg": cfg,
        "batch": int(max(1, batch)),
        "batch_source": batch_source,
        "capture": bool(capture),
        "capture_source": capture_source,
        "ep": int(ep),
        "attn_tp": int(attn_tp),
        "tp_size": int(tp_size),
        "dp_size": int(dp_size),
        "enable_dp_attention": bool(enable_dp_attn),
        "moe_dense_tp_size": moe_dense_tp_size,
        "moe_a2a_backend": a2a,
        "moe_a2a_backend_inferred": a2a_inferred,
        "gfx_arch": str(gfx_arch or "gfx942"),
        "is_gfx95": is_gfx95,
        "fp8_dtype": fp8_dtype,
        "fused_decode_mla": bool(fused_decode_mla),
        "use_aiter": bool(use_aiter),
        "aiter_fmoe_2stage": bool(aiter_fmoe_2stage),
        "tbo_enabled": bool(tbo_enabled),
        "sbo_enabled": bool(sbo_enabled),
        "shared_expert_alt_stream": bool(shared_expert_alt_stream),
        "pd_kv_layer_push": bool(pd_kv_layer_push),
        "eplb_enabled": bool(eplb_enabled),
        "kv_cache_dtype": kv_cache_dtype,
        "weight_precision": weight_prec,
        "attn_precision": attn_prec,
        "moe_precision": moe_prec,
        "kv_bpe": float(ms.get("kv_dtype_bytes") or 1.0),
    }


def run_sglang_deepseek_symbolic_trace(
    src_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute SGLang DeepSeek dense + MoE decoder layers symbolically with shape/dtype tensors."""
    cfg = dict(params["cfg"])
    batch = int(params["batch"])
    capture = bool(params["capture"])
    ep = int(params["ep"])
    attn_tp = int(params["attn_tp"])
    tp_size = int(params["tp_size"])
    dp_size = int(params["dp_size"])
    enable_dp_attn = bool(params["enable_dp_attention"])
    moe_dense_tp_size = params.get("moe_dense_tp_size")
    is_gfx95 = bool(params.get("is_gfx95", False))
    fp8_dtype = str(params.get("fp8_dtype") or "fp8_e4m3fnuz")
    use_aiter = bool(params.get("use_aiter", True))
    fused_decode_mla = bool(params.get("fused_decode_mla", False))
    tbo_enabled = bool(params.get("tbo_enabled", False))
    sbo_enabled = bool(params.get("sbo_enabled", False))
    shared_expert_alt_stream = bool(params.get("shared_expert_alt_stream", False))
    eplb_enabled = bool(params.get("eplb_enabled", False))
    a2a_name = str(params.get("moe_a2a_backend") or "none").lower()
    kv_cache_dtype_str = str(params.get("kv_cache_dtype") or "auto").lower().strip()
    kv_bpe = float(params.get("kv_bpe") or 1.0)

    if ep > 1 and cfg["n_routed_experts"] % ep != 0:
        raise ValueError(f"n_routed_experts={cfg['n_routed_experts']} not divisible by ep={ep}")
    if attn_tp > 1 and cfg["num_attention_heads"] % attn_tp != 0:
        raise ValueError(f"num_attention_heads={cfg['num_attention_heads']} not divisible by attn_tp={attn_tp}")

    BF16, FP32, FNUZ = "bf16", "fp32", fp8_dtype
    use_fp8_kv = kv_cache_dtype_str.startswith("fp8") or (
        kv_cache_dtype_str in ("", "auto") and kv_bpe <= 1.0
    )
    kv_sym_dtype = FNUZ if use_fp8_kv else BF16
    H = cfg["hidden_size"]
    heads_local = cfg["num_attention_heads"] // max(1, attn_tp)
    q_lora, kv_lora = cfg["q_lora_rank"], cfg["kv_lora_rank"]
    nope, rope, vdim = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]

    rows: List[Dict[str, Any]] = []
    prefill_rows: List[Dict[str, Any]] = []
    tail_rows: List[Dict[str, Any]] = []
    mtp_rows: List[Dict[str, Any]] = []
    active_rows_box: List[List[Dict[str, Any]]] = [rows]
    cuda_rt = _SymCudaRuntime(rows_ref=rows)
    scope: List[str] = []
    cur_layer_ctx: Dict[str, Any] = {"layer_id": 0, "layer_kind": "dense", "phase": "decode"}
    loaded_files: set = set()
    NS = types.SimpleNamespace

    def _desc(x: Any) -> str:
        if isinstance(x, T):
            return "x".join(map(str, x.shape)) + ":" + x.dtype
        if isinstance(x, (tuple, list)):
            return " ".join(_desc(i) for i in x)
        return ""

    def _tlist(x: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if isinstance(x, T):
            out.append({"shape": list(x.shape), "dtype": str(x.dtype)})
        elif isinstance(x, (tuple, list)):
            for item in x:
                out.extend(_tlist(item))
        return out

    def _log(kind: str, op: str, inputs: Any, outputs: Any) -> None:
        f = sys._getframe(1)
        where_file = ""
        where_line = 0
        while f is not None:
            fn = f.f_code.co_filename
            if fn in loaded_files:
                where_file = fn
                where_line = int(f.f_lineno)
                break
            f = f.f_back
        where = f"{where_file.split('/')[-1]}:{where_line}" if where_file else ""
        s_name, s_prio, w_evs, r_evs, l_ctx = cuda_rt.consume_op_sync_state()
        target_rows = active_rows_box[0]
        row_idx = len(target_rows)
        target_rows.append({
            "seq": row_idx + 1,
            "layer_id": int(cur_layer_ctx["layer_id"]),
            "layer_kind": str(cur_layer_ctx["layer_kind"]),
            "phase": str(cur_layer_ctx.get("phase") or "decode"),
            "module": "/".join(scope),
            "kind": kind,
            "op": op,
            "inputs": _desc(inputs),
            "outputs": _desc(outputs),
            "input_tensors": _tlist(inputs),
            "output_tensors": _tlist(outputs),
            "source": where,
            "source_file": where_file,
            "source_line": where_line,
            "stream": s_name,
            "stream_priority": s_prio,
            "wait_events": w_evs,
            "record_events": r_evs,
            "launch_context": l_ctx,
        })
        if target_rows is rows:
            cuda_rt.on_op_logged(s_name, row_idx)

    class T:
        device = "cuda"

        def __init__(self, *shape: int, dtype: str = BF16):
            self.shape = tuple(int(d) for d in shape)
            self.dtype = dtype

        def like(self, *shape: int) -> "T":
            return T(*shape, dtype=self.dtype)

        ndim = property(lambda s: len(s.shape))
        data = property(lambda s: s)

        def dim(self) -> int:
            return self.ndim

        def size(self, i: Optional[int] = None):
            return self.shape if i is None else self.shape[i]

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def view(self, *s: Any) -> "T":
            sv = list(s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s)
            if -1 in sv:
                known = 1
                for d in sv:
                    known *= d if d != -1 else 1
                sv[sv.index(-1)] = self.numel() // known
            out = self.like(*sv)
            assert out.numel() == self.numel(), f"view {self.shape} -> {sv}"
            return out

        reshape = view

        def split(self, sizes: Sequence[int], dim: int = -1):
            d = dim % self.ndim
            assert sum(sizes) == self.shape[d], f"split {self.shape} {sizes}"
            return tuple(self.like(*self.shape[:d], n, *self.shape[d + 1:]) for n in sizes)

        def unsqueeze(self, d: int) -> "T":
            d = d if d >= 0 else self.ndim + 1 + d
            return self.like(*self.shape[:d], 1, *self.shape[d:])

        def transpose(self, a: int, b: int) -> "T":
            s = list(self.shape)
            s[a], s[b] = s[b], s[a]
            return self.like(*s)

        def flatten(self, a: int = 0, b: int = -1) -> "T":
            b %= self.ndim
            n = 1
            for d in self.shape[a:b + 1]:
                n *= d
            return self.like(*self.shape[:a], n, *self.shape[b + 1:])

        def __getitem__(self, key: Any) -> "T":
            key = key if isinstance(key, tuple) else (key,)
            if key[0] is Ellipsis:
                key = (slice(None),) * (self.ndim - len(key) + 1) + key[1:]
            shape = []
            for i, d in enumerate(self.shape):
                k = key[i] if i < len(key) else slice(None)
                if isinstance(k, slice):
                    shape.append(len(range(*k.indices(d))))
            return self.like(*shape)

        def __setitem__(self, key: Any, value: Any) -> None:
            _log("data", "slice_assign", [value], [self[key]])

        def contiguous(self) -> "T":
            return self

        def is_contiguous(self) -> bool:
            return True

        def clone(self) -> "T":
            return self.like(*self.shape)

        def squeeze(self, d: Optional[int] = None) -> "T":
            if d is None:
                return self.like(*[x for x in self.shape if x != 1])
            dd = d if d >= 0 else self.ndim + d
            if 0 <= dd < self.ndim and self.shape[dd] == 1:
                return self.like(*self.shape[:dd], *self.shape[dd + 1:])
            return self

        def expand(self, *s: Any) -> "T":
            sv = list(s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s)
            out_s = [self.shape[i] if sv[i] == -1 else int(sv[i]) for i in range(len(sv))]
            return self.like(*out_s)

        def long(self) -> "T":
            return self.to("int64")

        def float(self) -> "T":
            return self.to(FP32)

        def bfloat16(self) -> "T":
            return self.to(BF16)

        def record_stream(self, stream: Any) -> None:
            s_name = stream.name if isinstance(stream, SymStream) else str(stream or "main")
            lst = getattr(self, "_recorded_streams", None)
            if lst is None:
                lst = []
                self._recorded_streams = lst
            if s_name not in lst:
                lst.append(s_name)

        def to(self, dtype: Any = None, **kw: Any) -> "T":
            dtype = kw.get("dtype", dtype)
            if dtype == self.dtype or not isinstance(dtype, str):
                return self
            out = T(*self.shape, dtype=dtype)
            _log("torch", "to", [self], [out])
            return out

        def new_empty(self, *s: Any, dtype: Any = None, **kw: Any) -> "T":
            sv = s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s
            return T(*sv, dtype=dtype or self.dtype)

        def _binary(self, op: str, other: Any) -> "T":
            _log("torch", op, [self, other], [self])
            return self

        def __add__(self, o: Any) -> "T":
            return self._binary("add", o)

        def __mul__(self, o: Any) -> "T":
            return self._binary("mul", o)

        def add_(self, o: Any, alpha: float = 1) -> "T":
            _log("torch", "add_", [self, o], [self])
            return self

        __iadd__ = __add__
        __imul__ = __mul__

    def _shape_of(args: Any):
        return args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args

    def _cat(tensors: Sequence[T], dim: int = -1) -> T:
        first = tensors[0]
        d = dim % first.ndim
        out = first.like(*first.shape[:d], sum(t.shape[d] for t in tensors), *first.shape[d + 1:])
        _log("torch", "cat", list(tensors), [out])
        return out

    def _bmm(a: T, b: T, out: Optional[T] = None) -> T:
        assert a.shape[0] == b.shape[0] and a.shape[2] == b.shape[1], f"bmm {a.shape} {b.shape}"
        if out is None:
            out = a.like(a.shape[0], a.shape[1], b.shape[2])
        assert out.shape == (a.shape[0], a.shape[1], b.shape[2]), f"bmm out {out.shape}"
        _log("torch", "bmm", [a, b], [out])
        return out

    torch_ns = NS(
        empty=lambda *s, dtype=BF16, **kw: T(*_shape_of(s), dtype=dtype),
        empty_like=lambda t, **kw: T(*t.shape, dtype=kw.get("dtype") or t.dtype),
        cat=_cat,
        bmm=_bmm,
        cuda=cuda_rt,
        compiler=NS(is_compiling=lambda: False),
        bfloat16=BF16,
        float32=FP32,
        int32="int32",
        int64="int64",
        uint8="uint8",
        float8_e4m3fn="fp8_e4m3fn",
        float8_e4m3fnuz="fp8_e4m3fnuz",
        float8_e5m2="fp8_e5m2",
        float8_e8m0fnu="fp8_e8m0fnu",
        float4_e2m1fn_x2="fp4_e2m1fn_x2",
        Tensor=T,
    )

    class Module:
        def __init__(self, name: str, **attrs: Any):
            self.name = name
            self.__dict__.update(attrs)

        def bind(self, attr: str, fn: Any) -> None:
            setattr(self, attr, types.MethodType(fn, self))

        def __call__(self, *a: Any, **kw: Any):
            scope.append(self.name)
            try:
                return self.forward(*a, **kw)
            finally:
                scope.pop()

    class DeepseekV2MLP(Module):
        pass

    class DeepseekV2MoE(Module):
        pass

    def _kernel(name: str, out_fn: Any, kind: str = "kernel", inp_fn: Any = None):
        def fn(*args: Any, **kw: Any):
            result = out_fn(args, kw)
            flat = inp_fn(args, kw) if inp_fn is not None else [
                a for a in list(args) + list(kw.values()) if isinstance(a, T)
            ]
            _log(kind, name, flat, result if isinstance(result, (tuple, list)) else [result])
            return result
        return fn

    def _fp8_linear(name: str, out_dim: int) -> Module:
        quant = _kernel("aiter_per1x128_quant", lambda a, k: T(*a[0].shape, dtype=FNUZ))
        gemm = _kernel("triton_gemm_a8w8_blockscale", lambda a, k: T(a[0].shape[0], out_dim))

        def forward(x: T):
            x2d = x.view(-1, x.shape[-1])
            w = T(out_dim, x.shape[-1], dtype=FNUZ)
            return gemm(quant(x2d), w), None

        return Module(name, forward=forward, reduce_results=False, weight=NS(dtype=FNUZ))

    real_import = builtins.__import__
    overrides = {"should_use_mega_moe": lambda *a: False}

    def fake_import(name: str, g: Any = None, l: Any = None, fromlist: Tuple[str, ...] = (), level: int = 0):
        if not name.startswith(("sglang", "aiter")):
            return real_import(name, g, l, fromlist, level)
        return NS(**{n: overrides.get(n, G.get(n, type(n, (), {}))) for n in (fromlist or ())})

    def _get_bool_env(key: str, default: str = "false") -> bool:
        if key == "SGLANG_ROCM_FUSED_DECODE_MLA":
            return fused_decode_mla
        if key == "SGLANG_USE_AITER":
            return use_aiter
        return str(default).lower() == "true"

    mod_name = f"_hsim_sym_trace_{id(rows)}"
    G: Dict[str, Any] = {
        "__builtins__": dict(vars(builtins), __import__=fake_import),
        "__name__": mod_name,
        "torch": torch_ns,
        "nullcontext": nullcontext,
        "Enum": Enum,
        "IntEnum": IntEnum,
        "auto": auto,
        "dataclass": dataclass,
        "partial": partial,
        "NamedTuple": NamedTuple,
        "get_int_env_var": lambda k, d=0: d,
        "get_bool_env_var": _get_bool_env,
    }
    sys.modules[mod_name] = NS(__dict__=G)  # type: ignore[assignment]
    try:
        with _SourceLoader(src_path, G) as src:
            exec_cfg = NS(
                deterministic=NS(enable_deterministic_inference=False),
                moe=NS(enable_eplb=eplb_enabled),
                overlap=NS(enable_two_batch_overlap=tbo_enabled),
                comm=NS(enable_aiter_allreduce_fusion=False, enable_quant_communications=False),
                kernel=NS(),
            )
            parallel_ns = NS(
                dcp_enabled=False,
                dcp_replicate_q_proj=False,
                tp_size=tp_size,
                tp_rank=0,
                attn_dp_size=dp_size,
                attn_tp_size=attn_tp,
                attn_tp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_ep_size=ep,
                moe_ep_rank=0,
                moe_tp_size=1,
                dwdp_size=1,
                moe_dense_tp_size=moe_dense_tp_size,
            )

            missing_sentinel = object()
            fwd_ctx = NS(sp_active=False, fuse_mlp_allreduce=False, mlp_reduce_scatter=False)

            @contextmanager
            def _fwd_scoped(**kw: Any):
                old = {k: getattr(fwd_ctx, k, missing_sentinel) for k in kw}
                for k, v in kw.items():
                    setattr(fwd_ctx, k, v)
                try:
                    yield fwd_ctx
                finally:
                    for k, v in old.items():
                        if v is missing_sentinel:
                            delattr(fwd_ctx, k)
                        else:
                            setattr(fwd_ctx, k, v)

            fwd_ctx.scoped = _fwd_scoped
            attn_inputs: Dict[str, Any] = {}
            tp_ctx = NS(
                input_scattered=False,
                is_dsa=False,
                clear_attn_inputs=attn_inputs.clear,
                set_attn_inputs=lambda x: attn_inputs.update(v=x),
                fetch_qkv_latent=lambda: attn_inputs["v"](),
            )
            no = lambda *a, **k: False
            ar_stub = _kernel(
                f"nccl.all_reduce(TP{max(2, attn_tp)})",
                lambda a, k: a[0],
                kind="comm",
                inp_fn=lambda a, k: [a[0]],
            )
            G.update(
                get_exec=lambda: exec_cfg,
                get_parallel=lambda: parallel_ns,
                get_attn_tp_context=lambda: tp_ctx,
                get_forward=lambda: fwd_ctx,
                _is_hip=True,
                _is_cuda=False,
                _is_npu=False,
                _is_musa=False,
                _is_xpu=False,
                _IS_CUDA=False,
                _DEVICE_SM=95 if is_gfx95 else 94,
                _use_aiter=use_aiter,
                _use_aiter_gfx95=is_gfx95 and use_aiter,
                _is_gfx95_supported=is_gfx95,
                _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
                get_is_capture_mode=lambda: capture,
                is_in_tc_piecewise_cuda_graph=no,
                is_in_breakable_cuda_graph=no,
                is_dcp_mla_decode_phase=no,
                is_kv_b_lora_active=no,
                is_batch_invariant_mode_enabled=no,
                get_tc_piecewise_forward_context=lambda: None,
                _force_eager_attn=None,
                maybe_prefetch_next_full_attention_kv=lambda *a: None,
                attention_backends=lambda: ("aiter", "aiter"),
                DeepseekV2MLP=DeepseekV2MLP,
                DeepseekV2MoE=DeepseekV2MoE,
                AttentionInputs=lambda h, fb, fn: (lambda: fn(h, fb)),
                KTEPWrapperMethod=type("KTEP", (), {}),
                Mxfp4FlashinferTrtllmMoEMethod=type("Fp4", (), {}),
                should_skip_post_experts_all_reduce=lambda **k: (ep > 1 and enable_dp_attn),
                use_intel_amx_backend=no,
                is_dp_attention_enabled=lambda: enable_dp_attn,
                get_moe_cp_size=lambda: 1,
                is_dsa_enable_prefill_cp=no,
                is_mla_cp_enabled=no,
                is_enable_moe_cp_allgather=no,
                dsa_use_prefill_cp=no,
                is_mla_cp_active=no,
                should_use_flashinfer_cutlass_moe_fp4_allgather=no,
                apply_aiter_all_reduce_fusion=no,
                apply_flashinfer_allreduce_fusion=no,
                use_symmetric_memory=lambda *a, **k: nullcontext(),
                is_allocation_symmetric=no,
                get_tp_group=lambda: NS(all_reduce=ar_stub),
                tensor_model_parallel_all_reduce=ar_stub,
                get_global_dp_buffer=lambda g: T(dp_size * batch, H),
                get_local_dp_buffer=lambda g: T(batch, H),
                dp_gather_replicate=_kernel(
                    f"nccl.all_gather(DP{dp_size}, dp_gather_replicate)",
                    lambda a, k: a[0],
                    kind="comm",
                    inp_fn=lambda a, k: [a[1]],
                ),
                dp_reduce_scatter_tensor=_kernel(
                    f"nccl.reduce_scatter(TP{tp_size}, dp_reduce_scatter)",
                    lambda a, k: a[0],
                    kind="comm",
                    inp_fn=lambda a, k: [a[1]],
                ),
            )

            moe_utils = "layers/moe/utils.py"
            for n in ("MoeA2ABackend", "DeepEPMode", "should_use_dp_reduce_scatterv"):
                src.get(moe_utils, n)
            use_mori_ep = ep > 1 and enable_dp_attn and a2a_name not in ("none",)
            a2a_backend = G["MoeA2ABackend"].MORI if use_mori_ep else G["MoeA2ABackend"].NONE
            G["get_moe_a2a_backend"] = lambda: a2a_backend

            comm_file = "layers/communicator.py"
            for n in (
                "ScatterMode", "_LayerModeComputationContext", "LayerScatterModes",
                "enable_moe_dense_fully_dp", "_generic_prefill_cp_shards_tokens",
                "enable_dwdp", "CommunicateContext", "CommunicateSimpleFn",
                "CommunicateWithAllReduceAndLayerNormFn", "CommunicateSummableTensorPairFn",
            ):
                src.get(comm_file, n)

            ds_common = "models/deepseek_common/"
            attn_methods = ds_common + "attention_forward_methods/"
            ds_model = "models/deepseek_v2.py"
            src.get(attn_methods + "forward_methods.py", "AttnForwardMethod")
            for n in ("_ROCM_FORWARD_METHODS", "resolve_rocm_forward_method",
                      "handle_attention_aiter", "_support_mha_one_shot"):
                src.get(ds_common + "attention_backend_handler.py", n)
            handler = G["handle_attention_aiter"]
            G["AttentionBackendRegistry"] = NS(get_handler=lambda name: handler)
            for _u_name in ("FORWARD_ABSORB_CORE_ATTENTION_BACKENDS", "MHA_ONE_SHOT_SUPPORTED_BACKENDS", "_is_block_scale_fp8"):
                try:
                    src.get(ds_common + "utils.py", _u_name)
                except Exception:
                    G.setdefault(_u_name, ())
            G["fused_a_gemm_weight_eligible"] = no
            src.get(attn_methods + "forward_mla_rocm.py", "_absorb_weight_bf16")
            src.get(attn_methods + "forward_mla_rocm.py", "rocm_absorb_q_bmm")
            src.get(attn_methods + "forward_mla_rocm.py", "rocm_absorb_v_bmm")

            def _a8w8_bmm(a: Any, k: Dict[str, Any]) -> T:
                x, w = k["X"], k["WQ"]
                if k["YQ"] is not None:
                    return k["YQ"]
                return T(x.shape[1], x.shape[0], w.shape[1])

            G.update(
                fused_qk_rmsnorm_bf16=_kernel("fused_qk_rmsnorm_bf16", lambda a, k: (a[0], a[3])),
                batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant=_kernel(
                    "batched_gemm_a8w8(triton fp8)", _a8w8_bmm
                ),
                aiter_dsv3_router_gemm=_kernel(
                    "aiter_dsv3_router_gemm", lambda a, k: T(a[0].shape[0], a[1].shape[0], dtype=FP32)
                ),
                silu_and_mul=_kernel("silu_and_mul", lambda a, k: a[1]),
                rms_norm=_kernel("aiter.rmsnorm2d_fwd", lambda a, k: T(*a[0].shape)),
                fused_add_rms_norm=_kernel("aiter.rmsnorm2d_fwd_with_add", lambda a, k: (a[0], a[3])),
                mla_decode_fwd=_kernel("aiter.mla_decode_fwd", lambda a, k: a[2]),
                decode_attention_fwd_grouped_rope=_kernel(
                    "decode_attention_fwd_grouped_rope", lambda a, k: a[2]
                ),
                flash_attn_varlen_func=_kernel(
                    "aiter.flash_attn_varlen_func",
                    lambda a, k: T(a[0].shape[0], a[0].shape[1], a[2].shape[-1], dtype=a[0].dtype),
                ),
                concat_and_cast_mha_k_triton=_kernel(
                    "concat_and_cast_mha_k_triton",
                    lambda a, k: a[0],
                ),
                _use_fp8_prefill_attn=False,
                TboAttnBackend=type("TboAttnBackend", (), {}),
                prefer_mla_gluon_decode=no,
                intra_batch_mode=False,
                fp8_dtype=FNUZ,
            )

            fb = NS(
                forward_mode=NS(
                    is_decode=lambda: True,
                    is_decode_or_idle=lambda: True,
                    is_extend=no,
                    is_target_verify=no,
                    is_draft_extend_v2=no,
                    is_extend_without_speculative=no,
                ),
                dp_padding_mode=NS(is_max_len=lambda: True),
                num_token_non_padded=None,
                out_cache_loc=T(batch, dtype="int64"),
                batch_size=batch,
            )

            def _make_norm(name: str, dim: int = 0) -> Module:
                n = Module(name, weight=T(dim or H), variance_epsilon=1e-6, _fused_pad_kernel=None, x_pad_to_multiple=0)
                n.bind("forward", src.get("layers/layernorm.py", "RMSNorm.forward_aiter"))
                return n

            def _make_attention(layer_id: int) -> Module:
                cls = "DeepseekV2AttentionMLA."
                at = Module(
                    "self_attn",
                    layer_id=layer_id,
                    num_local_heads=heads_local,
                    q_lora_rank=q_lora,
                    kv_lora_rank=kv_lora,
                    qk_nope_head_dim=nope,
                    qk_rope_head_dim=rope,
                    qk_head_dim=nope + rope,
                    v_head_dim=vdim,
                    alt_stream=None,
                    use_dsa=False,
                    use_deep_gemm_bmm=False,
                    w_kc_qrep=None,
                    q_b_proj_qrep_weight=None,
                    next_skip_topk=None,
                    has_fused_proj=True,
                    is_packed_weight=False,
                    _use_min_latency_fused_a_gemm=None,
                    _use_min_latency_q_b_gemm=None,
                    _q_b_proj_verified_shape=False,
                    w_kc=T(heads_local, nope, kv_lora, dtype=FNUZ),
                    w_vc=T(heads_local, kv_lora, vdim, dtype=FNUZ),
                    w_scale=T(1, dtype=FP32),
                    fused_qkv_a_proj_with_mqa=_fp8_linear("fused_qkv_a_proj", q_lora + kv_lora + rope),
                    q_b_proj=_fp8_linear("q_b_proj", heads_local * (nope + rope)),
                    o_proj=_fp8_linear("o_proj", H),
                    rotary_emb=Module(
                        "rotary_emb", forward=_kernel("rotary_embedding", lambda a, k: (a[1], a[2]))
                    ),
                    maybe_use_decode_attn_tp=lambda fb_arg: nullcontext(),
                    q_a_layernorm=_make_norm("q_a_layernorm", q_lora),
                    kv_a_layernorm=_make_norm("kv_a_layernorm", kv_lora),
                    kv_b_proj=_fp8_linear("kv_b_proj", heads_local * (nope + vdim)),
                    current_attention_backend="aiter",
                    kv_cache_dtype=("fp8_e4m3" if use_fp8_kv else "auto"),
                    should_run_indexer=no,
                )
                for fn_name in (
                    "forward", "forward_prepare", "forward_core", "dispatch_attn_forward_method",
                    "prepare_qkv_latent", "q_b_proj_forward",
                ):
                    at.bind(fn_name, src.get(ds_model, cls + fn_name))
                rocm_f = attn_methods + "forward_mla_rocm.py"
                for fn_name in (
                    "forward_absorb_rocm_prepare", "forward_absorb_rocm_core",
                    "_skip_rope_for_dsa_tilelang_fused", "_skip_rope_for_aiter_fused_mla",
                ):
                    at.bind(fn_name, src.get(rocm_f, src.method_name(rocm_f, fn_name)))
                base_f = attn_methods + "forward_mla.py"
                for fn_name in ("_split_q_nope_pe", "_fuse_rope_for_trtllm_mla"):
                    at.bind(fn_name, src.get(base_f, src.method_name(base_f, fn_name)))
                mha_rocm_f = attn_methods + "forward_mha_rocm.py"
                mha_base_f = attn_methods + "forward_mha.py"
                try:
                    for _h in ("resolve_attn_backend", "use_dense_prefix_kv", "use_packed_prefix_chunks", "use_fused_prefix_extend"):
                        try:
                            src.get(mha_base_f, _h)
                        except Exception:
                            pass
                    for fn_name in (
                        "forward_normal_rocm_prepare", "forward_normal_one_shot_rocm_prepare",
                        "forward_normal_chunked_kv_rocm_prepare", "_set_mla_kv_buffer_rocm",
                        "_concat_and_cast_mha_k_rocm", "_get_mla_kv_buffer_rocm",
                    ):
                        try:
                            at.bind(fn_name, src.get(mha_rocm_f, src.method_name(mha_rocm_f, fn_name)))
                        except Exception:
                            pass
                    for fn_name in (
                        "forward_normal_core", "forward_normal_chunked_kv_core",
                        "forward_normal_one_shot_core", "_fused_prefix_extend_attn_mha",
                        "_chunked_prefix_attn_mha", "_concat_and_cast_mha_k",
                    ):
                        try:
                            at.bind(fn_name, src.get(mha_base_f, src.method_name(mha_base_f, fn_name)))
                        except Exception:
                            pass
                except Exception:
                    pass

                mqa = Module(
                    "attn_mqa",
                    layer_id=layer_id,
                    tp_q_head_num=heads_local,
                    tp_k_head_num=1,
                    tp_v_head_num=1,
                    qk_head_dim=kv_lora + rope,
                    v_head_dim=kv_lora,
                    scaling=(nope + rope) ** -0.5,
                    logit_cap=0,
                    k_scale=None,
                    v_scale=None,
                )
                mqa.bind("forward", src.get("layers/radix_attention.py", "RadixAttention.forward"))
                mha = Module(
                    "attn_mha",
                    layer_id=layer_id,
                    tp_q_head_num=heads_local,
                    tp_k_head_num=heads_local,
                    tp_v_head_num=heads_local,
                    qk_head_dim=nope + rope,
                    v_head_dim=vdim,
                    scaling=(nope + rope) ** -0.5,
                    logit_cap=0,
                    k_scale=None,
                    v_scale=None,
                    is_cross_attention=False,
                    sliding_window_size=-1,
                    kv_b_proj=at.kv_b_proj,
                )
                mha.bind("forward", src.get("layers/radix_attention.py", "RadixAttention.forward"))
                at.attn_mqa, at.attn_mha = mqa, mha
                return at

            def _set_kv(*a: Any) -> None:
                kv_t = a[2]
                if isinstance(kv_t, T) and use_fp8_kv and kv_t.dtype != kv_sym_dtype:
                    kv_t = T(*kv_t.shape, dtype=kv_sym_dtype)
                _log("data", "kv_pool.set_kv_buffer(index_put)", [kv_t], [kv_t])

            meta = {
                n: None
                for n in (
                    "qo_indptr", "kv_indptr", "kv_indices", "kv_last_page_len", "work_metadata",
                    "work_indptr", "work_info_set", "reduce_indptr", "reduce_final_map",
                    "reduce_partial_map", "num_kv_splits",
                )
            }
            attn_backend = NS(
                prefill_attention_backend_str=None,
                decode_attention_backend_str=None,
                kv_cache_dtype=kv_sym_dtype,
                kv_cache_is_vectorized_5d=False,
                use_triton_unified_attention=False,
                use_mla=True,
                use_fp8_prefill_attn=False,
                dcp_world_size=1,
                head_pad_mode="none",
                num_head=heads_local,
                num_head_padded=heads_local,
                input_dtype=BF16,
                page_size=1,
                k_scale=(T(1, dtype=FP32) if use_fp8_kv else None),
                v_scale=(T(1, dtype=FP32) if use_fp8_kv else None),
                _use_fused_fp8_kv_write=(lambda *a, **kw: use_fp8_kv),
                forward_metadata=NS(max_q_len=1, max_kv_len=1, **meta),
                token_to_kv_pool=NS(
                    set_kv_buffer=_set_kv,
                    set_mla_kv_buffer=_set_kv,
                    get_key_buffer=lambda i: T(1 << 16, kv_lora + rope, dtype=kv_sym_dtype),
                    get_value_buffer=lambda i: T(1 << 16, kv_lora, dtype=kv_sym_dtype),
                ),
            )
            ab_file, ab_cls = "layers/attention/aiter_backend.py", "AiterAttnBackend."
            for fn_name in ("forward_decode", "_forward_mla_decode", "_mla_decode_fwd_with_head_pad"):
                setattr(attn_backend, fn_name, types.MethodType(src.get(ab_file, ab_cls + fn_name), attn_backend))
            try:
                setattr(attn_backend, "forward_extend", types.MethodType(src.get(ab_file, ab_cls + "forward_extend"), attn_backend))
            except Exception:
                pass
            attn_backend.forward = attn_backend.forward_decode
            G["get_attn_backend"] = lambda: attn_backend
            G["get_token_to_kv_pool"] = lambda: attn_backend.token_to_kv_pool

            def _make_layer(layer_id: int) -> Module:
                at = _make_attention(layer_id)
                is_sparse = layer_id >= cfg["first_k_dense_replace"]
                is_prev_sparse = None if layer_id == 0 else (layer_id - 1 >= cfg["first_k_dense_replace"])
                is_next_sparse = (layer_id + 1 >= cfg["first_k_dense_replace"])
                scatter_modes = G["LayerScatterModes"].init_new(
                    num_layers=cfg["num_hidden_layers"],
                    layer_id=layer_id,
                    is_layer_sparse=is_sparse,
                    is_previous_layer_sparse=is_prev_sparse,
                    is_next_layer_sparse=is_next_sparse,
                )
                comm_ctx = G["CommunicateContext"].init_new()
                comm = Module(
                    "communicator",
                    layer_scatter_modes=scatter_modes,
                    input_layernorm=_make_norm("input_layernorm"),
                    post_attention_layernorm=_make_norm("post_attention_layernorm"),
                    allow_reduce_scatter=True,
                    is_last_layer=False,
                    _speculative_algo=None,
                    _sp_variant=None,
                    _context=comm_ctx,
                    qkv_latent_func=at.prepare_qkv_latent,
                    enable_fused_ar_quant=False,
                    fused_ar_quant_keep_bf16=False,
                    force_layernorm_before_dp_gather=False,
                )
                for fn_name in (
                    "_post_init_communicate", "prepare_attn_and_capture_last_layer_outputs",
                    "prepare_attn", "prepare_mlp", "postprocess_layer",
                    "should_use_reduce_scatter", "should_fuse_mlp_allreduce_with_next_layer",
                ):
                    comm.bind(fn_name, src.get(comm_file, "LayerCommunicator." + fn_name))
                comm._post_init_communicate()

                if not is_sparse:
                    if ep == 1 and attn_tp == 1:
                        mlp_tp_size = 1
                    elif moe_dense_tp_size == 1:
                        mlp_tp_size = 1
                    else:
                        mlp_tp_size = max(1, tp_size if enable_dp_attn else attn_tp)
                    act = Module("act_fn")
                    act.bind("forward", src.get("layers/activation.py", "SiluAndMul.forward_cuda"))
                    mlp = DeepseekV2MLP(
                        "mlp",
                        tp_size=mlp_tp_size,
                        swiglu_limit=None,
                        use_fused_clamp_act_mul=False,
                        gate_up_proj=_fp8_linear("gate_up_proj", 2 * cfg["intermediate_size"] // mlp_tp_size),
                        down_proj=_fp8_linear("down_proj", H),
                        act_fn=act,
                    )
                    mlp.bind("forward", src.get(ds_model, "DeepseekV2MLP.forward"))
                else:
                    n_exp, k = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
                    gate = Module("gate", weight=T(n_exp, H), tiny_router_gemm_max_tokens=-1)
                    gate.bind("forward", src.get(ds_model, "MoEGate.forward"))
                    if not use_mori_ep:
                        shared = cfg["n_shared_experts"]
                        topk = Module(
                            "topk",
                            forward=_kernel(
                                "aiter.biased_grouped_topk",
                                lambda a, kw: (
                                    T(batch, k + shared, dtype="int32"),
                                    T(batch, k + shared, dtype=FP32),
                                ),
                            ),
                        )
                        n_local_non_ep = max(1, n_exp // max(1, ep))
                        experts_lbl = (
                            f"aiter.fused_moe(FP8, {n_local_non_ep}本地路由专家)"
                            if ep > 1
                            else f"aiter.fused_moe(FP8, {k}路由+{shared}共享)"
                        )
                        experts = Module(
                            "experts",
                            quant_method=None,
                            moe_runner_config=NS(inplace=True),
                            forward=lambda x, tk: _kernel(
                                experts_lbl, lambda a, kw: T(*x.shape)
                            )(x, *tk),
                        )
                        mlp = DeepseekV2MoE(
                            "mlp",
                            layer_id=layer_id,
                            is_nextn=False,
                            alt_stream=(
                                cuda_rt.Stream("alt_shared", priority=0)
                                if shared_expert_alt_stream
                                else None
                            ),
                            is_hash=False,
                            tp_size=max(1, attn_tp if not enable_dp_attn else tp_size),
                            num_fused_shared_experts=shared,
                            _enable_a2a_moe=False,
                            _fuse_shared_experts_inside_sbo=False,
                            _shared_expert_tp1=False,
                            routed_scaling_factor=cfg["routed_scaling_factor"],
                            gate=gate,
                            topk=topk,
                            experts=experts,
                            _can_dual_stream_graph=no,
                            _maybe_quant_moe_input_once=lambda x: None,
                        )
                    else:
                        n_local = n_exp // ep
                        moe_inter = cfg["moe_intermediate_size"]
                        n_shared = cfg["n_shared_experts"]
                        recv_tokens = ep * batch

                        src.get("layers/moe/topk.py", "StandardTopKOutput")
                        for n in ("DispatchOutputFormat", "CombineInputFormat"):
                            src.get("layers/moe/token_dispatcher/base.py", n)
                        mori_f = "layers/moe/token_dispatcher/moriep.py"
                        for n in ("DispatchDtype", "CombineDtype", "_Stage",
                                  "MoriEPNormalDispatchOutput", "MoriEPNormalCombineInput"):
                            src.get(mori_f, n)
                        ar_f = "layers/moe/moe_runner/aiter.py"
                        G["MoeQuantInfo"] = object
                        G["RunnerInput"] = object
                        G["RunnerOutput"] = object
                        G["MoeRunnerCore"] = object
                        G["register_pre_permute"] = lambda *a, **kw: (lambda fn: fn)
                        G["register_post_permute"] = lambda *a, **kw: (lambda fn: fn)
                        for n in (
                            "AiterQuantType", "AiterRunnerInput", "AiterRunnerOutput",
                            "_is_mori_dispatch_output", "_resolve_mori_quant_type",
                            "_pre_permute_deepep_to_aiter", "_post_permute_aiter_to_deepep",
                            "post_permute_aiter_to_deepep_normal",
                        ):
                            src.get(ar_f, n)

                        G.update(
                            SboFlags=NS(
                                enable_dispatch_shared_one_stream_overlap=(
                                    (lambda: True) if sbo_enabled else no
                                ),
                                enable_combine_shared_two_stream_overlap=(
                                    (lambda: True) if (sbo_enabled and shared_expert_alt_stream) else no
                                ),
                                fuse_shared_experts_inside_sbo=(
                                    (lambda: True) if (sbo_enabled and shared_expert_alt_stream) else no
                                ),
                            ),
                            ExpertLocationDispatchInfo=NS(init_new=lambda **kw: None),
                            envs=NS(
                                SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO=NS(get=no),
                                SGLANG_USE_AITER_MOE_GU_ITLV=NS(get=lambda: True),
                            ),
                            get_is_extend_in_batch=no,
                            _should_record_expert_distribution=no,
                            _aiter_fused_moe_supports_no_combine=no,
                            _aiter_quant_type=lambda q: q.value,
                            _aiter_activation=lambda a: a,
                            _mori_decode_recv_bound=lambda recv_rows, topk: 0,
                            fused_moe=_kernel(
                                f"aiter.fused_moe(FP8, {n_local}本地路由专家)",
                                lambda a, kw: T(*kw["hidden_states"].shape, dtype=kw.get("dtype") or BF16),
                            ),
                        )

                        shared_act = Module("act_fn")
                        shared_act.bind("forward", src.get("layers/activation.py", "SiluAndMul.forward_cuda"))
                        shared_mlp = DeepseekV2MLP(
                            "shared_experts",
                            tp_size=1,
                            swiglu_limit=None,
                            use_fused_clamp_act_mul=False,
                            gate_up_proj=_fp8_linear("gate_up_proj", 2 * moe_inter * n_shared),
                            down_proj=_fp8_linear("down_proj", H),
                            act_fn=shared_act,
                        )
                        shared_mlp.bind("forward", src.get(ds_model, "DeepseekV2MLP.forward"))

                        topk = Module(
                            "topk",
                            forward=_kernel(
                                "aiter.biased_grouped_topk",
                                lambda a, kw: G["StandardTopKOutput"](
                                    topk_weights=T(batch, k, dtype=FP32),
                                    topk_ids=T(batch, k, dtype="int32"),
                                    router_logits=None,
                                ),
                            ),
                        )
                        mori_op = NS(
                            dispatch=_kernel(
                                f"mori.ep_dispatch(intranode, EP{ep}, FP8)",
                                lambda a, kw: (
                                    T(recv_tokens, H, dtype=FNUZ),
                                    T(recv_tokens, k, dtype=FP32),
                                    T(recv_tokens, H // 128, dtype=FP32),
                                    T(recv_tokens, k, dtype="int32"),
                                    T(1, dtype="int32"),
                                ),
                                kind="comm",
                            ),
                            combine=_kernel(
                                f"mori.ep_combine(intranode, EP{ep}, BF16)",
                                lambda a, kw: (T(batch, H, dtype=BF16),),
                                kind="comm",
                            ),
                        )
                        impl = Module(
                            "mori_normal",
                            dispatch_dtype=G["DispatchDtype"].fp8,
                            combine_dtype=G["CombineDtype"].bf16,
                            hidden_size=H,
                            async_finish=bool(shared_expert_alt_stream or tbo_enabled),
                            enable_dual_stream=bool(shared_expert_alt_stream or tbo_enabled),
                            enable_sdma=False,
                            _comm_stream=(
                                cuda_rt.Stream("comm", priority=-1)
                                if (shared_expert_alt_stream or tbo_enabled)
                                else None
                            ),
                            mori_op=mori_op,
                            fp8_quant_func=_kernel(
                                "aiter_per1x128_quant",
                                lambda a, kw: (
                                    T(*a[0].shape, dtype=FNUZ),
                                    T(a[0].shape[0], a[0].shape[-1] // 128, dtype=FP32),
                                ),
                            ),
                        )
                        for fn_name in (
                            "dispatch_a", "dispatch_b", "_dispatch_core",
                            "combine_a", "combine_b", "_combine_core",
                            "_capture_event_if_async",
                        ):
                            impl.bind(fn_name, src.get(mori_f, "_MoriEPDispatcherImplNormal." + fn_name))
                        impl.bind("_combine_kwargs", src.get(mori_f, "_MoriEPDispatcherImplBase._combine_kwargs"))

                        dispatcher = Module(
                            "mori_dispatcher",
                            deepep_mode=G["DeepEPMode"].NORMAL,
                            _stage=G["_Stage"].INITIAL,
                            _deepep_dispatch_hooks=None,
                            _normal_dispatcher=impl,
                        )
                        for fn_name in (
                            "dispatch", "dispatch_a", "dispatch_b",
                            "combine", "combine_a", "combine_b",
                            "_get_impl", "_update_stage",
                        ):
                            dispatcher.bind(fn_name, src.get(mori_f, "MoriEPDispatcher." + fn_name))

                        runner_cfg = NS(
                            inplace=True,
                            num_local_experts=n_local,
                            no_combine=False,
                            activation="silu",
                            gemm1_alpha=None,
                            gemm1_clamp_limit=None,
                        )
                        runner_core = Module("aiter_runner", config=runner_cfg)
                        runner_core.bind("run", src.get(ar_f, "AiterRunnerCore.run"))

                        quant_info = NS(
                            quant_type=G["AiterQuantType"].PER_128X128,
                            w13_weight=T(n_local, 2 * moe_inter, H, dtype=FNUZ),
                            w2_weight=T(n_local, H, moe_inter, dtype=FNUZ),
                            w13_scale=None, w2_scale=None, a13_scale=None, a2_scale=None,
                            b13=None, b2=None, expert_mask=None, doweight_stage1=False,
                            hidden_pad=0, intermediate_pad=0, swiglu_limit=0, fused_moe_kwargs=None,
                        )

                        def _apply_aiter_moe(layer: Any, dispatch_output: Any):
                            running_state: Dict[str, Any] = {}
                            inp = G["_pre_permute_deepep_to_aiter"](
                                dispatch_output, quant_info, runner_cfg, running_state
                            )
                            out = runner_core.run(inp, quant_info, running_state)
                            return G["post_permute_aiter_to_deepep_normal"](
                                out, quant_info, runner_cfg, running_state
                            )

                        experts = Module(
                            "experts",
                            dispatcher=dispatcher,
                            quant_method=NS(apply=_apply_aiter_moe),
                            moe_runner_config=runner_cfg,
                            _use_ascend_fuseep=False,
                            _dwdp_bound=False,
                            reduce_results=False,
                            moe_tp_size=1,
                            moe_ep_size=ep,
                            should_fuse_routed_scaling_factor_in_topk=True,
                        )
                        fm_f = "layers/moe/fused_moe_triton/layer.py"
                        for fn_name in ("forward", "forward_impl", "run_moe_core"):
                            experts.bind(fn_name, src.get(fm_f, "FusedMoE." + fn_name))

                        mlp = DeepseekV2MoE(
                            "mlp",
                            layer_id=layer_id,
                            is_nextn=False,
                            alt_stream=(
                                cuda_rt.Stream("alt_shared", priority=0)
                                if shared_expert_alt_stream
                                else None
                            ),
                            is_hash=False,
                            tp_size=tp_size,
                            num_fused_shared_experts=0,
                            _enable_a2a_moe=True,
                            _fuse_shared_experts_inside_sbo=False,
                            _shared_expert_tp1=True,
                            routed_scaling_factor=cfg["routed_scaling_factor"],
                            gate=gate,
                            topk=topk,
                            experts=experts,
                            shared_experts=shared_mlp,
                            _can_dual_stream_graph=no,
                            _maybe_quant_moe_input_once=lambda x: None,
                        )
                        mlp.bind("forward_deepep", src.get(ds_model, "DeepseekV2MoE.forward_deepep"))

                    for fn_name in ("forward", "forward_normal", "_forward_shared_experts"):
                        mlp.bind(fn_name, src.get(ds_model, "DeepseekV2MoE." + fn_name))
                    src.get(
                        "layers/quantization/mxfp4_flashinfer_trtllm_moe.py",
                        "maybe_fuse_routed_scale_and_shared_add",
                    )

                dl = Module(
                    f"layer{layer_id}",
                    self_attn=at,
                    mlp=mlp,
                    layer_communicator=comm,
                    layer_scatter_modes=scatter_modes,
                    _resolve_gfx95_quant_format=lambda: "",
                )
                dl.bind("forward", src.get(ds_model, "DeepseekV2DecoderLayer.forward"))
                return dl

            # Keep loaded_files synced dynamically during execution so stack frames resolve accurately.
            loaded_files = src.loaded_files

            dense_id = 0
            moe_id = cfg["first_k_dense_replace"]
            for lid, lkind in ((dense_id, "dense"), (moe_id, "moe")):
                cur_layer_ctx["layer_id"] = lid
                cur_layer_ctx["layer_kind"] = lkind
                cur_layer_ctx["phase"] = "decode"
                dl = _make_layer(lid)
                residual = None if lid == 0 else T(batch, H)
                out, _, _ = dl(T(batch, dtype="int64"), T(batch, H), fb, residual, None)
                assert out.shape == (batch, H), f"layer{lid} output shape mismatch: {out.shape} != {(batch, H)}"

            phase_trace_errors: Dict[str, str] = {}

            # --- Phase 2: Prefill (real DeepseekV2DecoderLayer.forward with EXTEND ForwardBatch) ---
            if hasattr(attn_backend, "forward_extend"):
                try:
                    active_rows_box[0] = prefill_rows
                    G["get_is_capture_mode"] = no
                    G["get_is_extend_in_batch"] = lambda: True
                    attn_backend.forward = attn_backend.forward_extend
                    attn_backend.forward_metadata.max_q_len = batch
                    attn_backend.forward_metadata.max_kv_len = batch
                    attn_backend.forward_metadata.qo_indptr = T(2, dtype="int32")
                    attn_backend.forward_metadata.kv_indices = T(0, dtype="int32")
                    fb_prefill = NS(
                        forward_mode=NS(
                            is_decode=no,
                            is_decode_or_idle=no,
                            is_idle=no,
                            is_extend=lambda: True,
                            is_target_verify=no,
                            is_draft_extend_v2=no,
                            is_extend_without_speculative=lambda: True,
                        ),
                        dp_padding_mode=NS(is_max_len=lambda: True),
                        num_token_non_padded=None,
                        out_cache_loc=T(batch, dtype="int64"),
                        batch_size=batch,
                        extend_prefix_lens_cpu=[0],
                        extend_seq_lens_cpu=[batch],
                        seq_lens_cpu=[batch],
                        seq_lens=T(1, dtype="int32"),
                        extend_seq_lens=T(1, dtype="int32"),
                        extend_prefix_lens=T(1, dtype="int32"),
                        mha_one_shot=False,
                        mha_return_lse=False,
                        attn_attend_prefix_cache=False,
                    )
                    fb_prefill.set_attn_attend_prefix_cache = lambda v: setattr(fb_prefill, "attn_attend_prefix_cache", bool(v))
                    for lid, lkind in ((dense_id, "dense"), (moe_id, "moe")):
                        cur_layer_ctx["layer_id"] = lid
                        cur_layer_ctx["layer_kind"] = lkind
                        cur_layer_ctx["phase"] = "prefill"
                        dl_pf = _make_layer(lid)
                        residual = None if lid == 0 else T(batch, H)
                        out_pf, _, _ = dl_pf(T(batch, dtype="int64"), T(batch, H), fb_prefill, residual, None)
                        assert out_pf.shape == (batch, H), f"prefill layer{lid} mismatch: {out_pf.shape}"
                except Exception as exc:
                    prefill_rows.clear()
                    phase_trace_errors["prefill"] = f"{type(exc).__name__}: {exc}"
                finally:
                    G["get_is_capture_mode"] = lambda: capture
                    G["get_is_extend_in_batch"] = no
                    attn_backend.forward = attn_backend.forward_decode

            # --- Phase 3: Tail (final RMSNorm + DeepseekV2ForCausalLM -> LogitsProcessor._get_logits + Sampler) ---
            vocab_size = int(cfg.get("vocab_size") or 129280)
            try:
                active_rows_box[0] = tail_rows
                cur_layer_ctx["layer_id"] = int(cfg["num_hidden_layers"])
                cur_layer_ctx["layer_kind"] = "tail"
                cur_layer_ctx["phase"] = "tail"
                G["_trace_e2e_logits"] = lambda *a, **k: None
                G["_trace_e2e_sampler"] = lambda *a, **k: None
                G["envs"] = NS(
                    SGLANG_TRACE_LOGITS_E2E_SYNC=NS(get=no),
                    SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO=NS(get=no),
                    SGLANG_USE_AITER_MOE_GU_ITLV=NS(get=lambda: True),
                )
                final_norm = _make_norm("final_norm", H)
                lm_head_gemm = _kernel(
                    "lm_head_matmul",
                    lambda a, k: T(a[0].shape[0], vocab_size, dtype=BF16),
                )
                lm_head_mod = Module("lm_head", weight=T(vocab_size, H, dtype=BF16))
                lp_mod = Module(
                    "logits_processor",
                    logit_scale=None,
                    softcap=0,
                    final_logit_softcapping=None,
                    do_tensor_parallel_all_gather_dp_attn=False,
                    do_tensor_parallel_all_gather=False,
                    _gather_dp_attn_hidden_states=lambda h, lm: (h, h),
                    _compute_lm_head=lambda h, lmh, bias=None: lm_head_gemm(h, lmh.weight),
                    _scatter_dp_attn_logits=lambda *a, **k: a[0],
                    _gather_attn_tp_logits=lambda *a, **k: a[0],
                    _copy_logits_to_buffer=lambda *a, **k: a[0],
                )
                try:
                    lp_mod.bind("_get_logits", src.get("layers/logits_processor.py", "LogitsProcessor._get_logits"))
                except Exception:
                    lp_mod._get_logits = lambda h, lmh, lm, bias=None, use_logits_buffer=True: lm_head_gemm(h, lmh.weight)
                lp_mod.forward = lambda ids, h, lmh, fb_arg, aux=None: lp_mod._get_logits(h, lmh, NS())

                model_tail = Module(
                    "model",
                    norm=final_norm,
                    forward=lambda ids, pos, fb_arg, embeds=None, pp=None: final_norm(T(batch, H), T(batch, H))[0],
                )
                tp_ctx.maybe_input_scattered = lambda fb_arg: nullcontext()
                causal_lm = Module(
                    "causal_lm",
                    model=model_tail,
                    lm_head=lm_head_mod,
                    logits_processor=lp_mod,
                    capture_aux_hidden_states=False,
                    pp_group=NS(is_last_rank=True),
                )
                causal_lm.bind("forward", src.get(ds_model, "DeepseekV2ForCausalLM.forward"))
                logits_out = causal_lm(T(batch, dtype="int64"), T(batch, dtype="int64"), fb)
                sampler_kernel = _kernel(
                    "sglang.sampler_verify",
                    lambda a, k: T(a[0].shape[0], dtype="int64"),
                )
                sampler_mod = Module(
                    "sampler",
                    forward=lambda l_out: sampler_kernel(l_out),
                )
                sampler_mod(logits_out)
            except Exception as exc:
                phase_trace_errors["tail"] = f"{type(exc).__name__}: {exc}"

            # --- Phase 4: MTP NextN (real models/deepseek_nextn.py::DeepseekModelNextN.forward) ---
            try:
                active_rows_box[0] = mtp_rows
                cur_layer_ctx["layer_id"] = int(cfg["num_hidden_layers"]) + 1
                cur_layer_ctx["layer_kind"] = "mtp"
                cur_layer_ctx["phase"] = "mtp"
                from contextlib import ExitStack as _ExitStack

                class _SymReplicatedLinear(Module):
                    pass

                G["ExitStack"] = _ExitStack
                G["ReplicatedLinear"] = _SymReplicatedLinear
                G["BumpAllocator"] = lambda *a, **k: NS()
                G["IndexTopKShareState"] = NS(
                    from_mtp_carry=lambda fb_arg: NS(topk_indices=None, update=lambda *a: None, publish=lambda: None)
                )
                G["get_global_expert_distribution_recorder"] = lambda: NS(disable_this_region=lambda: nullcontext())
                G["get_model"] = lambda: NS(quantization="fp8")

                embed_mod = Module(
                    "embed_tokens",
                    forward=_kernel("embed_tokens", lambda a, k: T(a[0].shape[0], H, dtype=BF16)),
                )
                eh_gemm = _kernel("eh_proj_linear", lambda a, k: T(a[0].shape[0], H, dtype=BF16))
                eh_proj_mod = _SymReplicatedLinear(
                    "eh_proj",
                    forward=lambda x: (eh_gemm(x, T(H, 2 * H, dtype=BF16)), None),
                )
                decoder_proxy_k = _kernel(
                    "mtp_decoder_layer_proxy",
                    lambda a, k: (T(batch, H, dtype=BF16), T(batch, H, dtype=BF16), None),
                )
                decoder_proxy_mod = Module(
                    "decoder",
                    forward=lambda pos, h, fb_arg, res, za, prev_topk_indices=None: decoder_proxy_k(h),
                )
                shared_head_mod = Module("shared_head", norm=_make_norm("shared_head_norm", H))
                nextn = Module(
                    "mtp_nextn",
                    quant_config=NS(),
                    rot_weight=None,
                    embed_tokens=embed_mod,
                    enorm=_make_norm("enorm", H),
                    hnorm=_make_norm("hnorm", H),
                    eh_proj=eh_proj_mod,
                    decoder=decoder_proxy_mod,
                    shared_head=shared_head_mod,
                )
                nextn.bind("forward", src.get("models/deepseek_nextn.py", "DeepseekModelNextN.forward"))
                fb_mtp = NS(
                    forward_mode=NS(
                        is_decode=lambda: True,
                        is_decode_or_idle=lambda: True,
                        is_idle=no,
                        is_extend=no,
                        is_target_verify=no,
                        is_draft_extend_v2=no,
                    ),
                    mm_input_embeds=None,
                    contains_mm_inputs=no,
                    spec_info=NS(hidden_states=T(batch, H, dtype=BF16)),
                )
                mtp_h = nextn(T(batch, dtype="int64"), T(batch, dtype="int64"), fb_mtp)
                mtp_lm_gemm = _kernel(
                    "mtp_lm_head_matmul",
                    lambda a, k: T(a[0].shape[0], vocab_size, dtype=BF16),
                )
                mtp_lp = Module(
                    "shared_head_lm_head",
                    logit_scale=None,
                    softcap=0,
                    final_logit_softcapping=None,
                    do_tensor_parallel_all_gather_dp_attn=False,
                    do_tensor_parallel_all_gather=False,
                    _gather_dp_attn_hidden_states=lambda h, lm: (h, h),
                    _compute_lm_head=lambda h, lmh, bias=None: mtp_lm_gemm(h, lmh.weight),
                    _scatter_dp_attn_logits=lambda *a, **k: a[0],
                    _gather_attn_tp_logits=lambda *a, **k: a[0],
                    _copy_logits_to_buffer=lambda *a, **k: a[0],
                )
                try:
                    mtp_lp.bind("_get_logits", src.get("layers/logits_processor.py", "LogitsProcessor._get_logits"))
                    mtp_lp._get_logits(mtp_h, Module("lm_head", weight=T(vocab_size, H, dtype=BF16)), NS())
                except Exception:
                    mtp_lm_gemm(mtp_h, T(vocab_size, H, dtype=BF16))
            except Exception as exc:
                phase_trace_errors["mtp"] = f"{type(exc).__name__}: {exc}"
            finally:
                active_rows_box[0] = rows

            return {
                "rows": rows,
                "prefill_rows": prefill_rows,
                "tail_rows": tail_rows,
                "mtp_rows": mtp_rows,
                "phase_trace_errors": phase_trace_errors,
                "source_files": sorted(src.loaded_files),
                "params": params,
            }
    finally:
        sys.modules.pop(mod_name, None)


def _gemm_role(prec: str) -> str:
    p = str(prec or "fp8").lower()
    return {"fp8": "gemm_fp8", "bf16": "gemm_bf16", "fp16": "gemm_bf16",
            "int8": "gemm_int8", "fp4": "gemm_fp4"}.get(p, "gemm_fp8")


def _fmoe_roles(prec: str) -> Tuple[str, str]:
    p = str(prec or "fp8").lower()
    if p == "bf16":
        return "fmoe_bf16", "fmoe_bf16_s2"
    if p == "int8":
        return "fmoe_int8_s1", "fmoe_int8_s2"
    return "fmoe_fp8_s1", "fmoe_fp8_s2"


def translate_symbolic_rows_to_ops(
    rows: Sequence[Dict[str, Any]],
    *,
    params: Dict[str, Any],
    model_spec: Dict[str, Any],
    topology: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Translate raw symbolic execution rows into canonical `execution_graph.json` op lists."""
    batch = max(1, int(params["batch"]))
    cfg = params["cfg"]
    H = int(cfg["hidden_size"])
    ep = max(1, int(params["ep"]))
    attn_tp = max(1, int(params["attn_tp"]))
    dp_size = max(1, int(params["dp_size"]))
    tp_size = max(1, int(params["tp_size"]))
    attn_scope = "tp_rank" if attn_tp > 1 else "dp_rank"
    two_stage = bool(params.get("aiter_fmoe_2stage", True))
    kv_bpe = float(params.get("kv_bpe") or model_spec.get("kv_dtype_bytes") or 1.0)
    a2a_be = str(params.get("moe_a2a_backend") or "mori").lower()

    def _row_to_ops(row: Dict[str, Any]) -> List[Dict[str, Any]]:
        op_name = str(row.get("op") or "")
        mod = str(row.get("module") or "")
        in_t = list(row.get("input_tensors") or [])
        out_t = list(row.get("output_tensors") or [])
        src_ref = {
            "file": str(row.get("source_file") or ""),
            "method": mod,
            "call": op_name,
            "line": int(row.get("source_line") or 0),
        }
        base_extra = {"image_source": src_ref, "symbolic_trace_seq": int(row.get("seq") or 0)}

        def _mk_op(name: str, op_type: str, scope: str, co_role: str, pr: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "name": name,
                "op_type": op_type,
                "parallel_scope": scope,
                "co_role": co_role,
                "params": pr,
                **base_extra,
            }

        def _bpt_from_tensors(tlist: Sequence[Dict[str, Any]], fallback_bpt: int) -> int:
            tot = sum(_tensor_bytes(t) for t in tlist)
            return max(1, int(round(tot / float(batch)))) if tot > 0 else int(max(1, fallback_bpt))

        if op_name in ("aiter.rmsnorm2d_fwd", "aiter.rmsnorm2d_fwd_with_add", "fused_qk_rmsnorm_bf16"):
            if "input_layernorm" in mod:
                nm = "input_rmsnorm"
            elif "post_attention_layernorm" in mod:
                nm = "post_attn_rmsnorm"
            elif "q_a_layernorm" in mod:
                nm = "q_a_layernorm"
            elif "kv_a_layernorm" in mod:
                nm = "kv_a_layernorm"
            elif "final_norm" in mod:
                nm = "final_rmsnorm"
            elif "shared_head_norm" in mod:
                nm = "mtp_shared_head_norm"
            elif "enorm" in mod:
                nm = "mtp_enorm"
            elif "hnorm" in mod:
                nm = "mtp_hnorm"
            elif op_name == "fused_qk_rmsnorm_bf16":
                nm = "fused_qk_rmsnorm_bf16"
            else:
                nm = op_name.split(".")[-1]
            return [_mk_op(nm, "glue", attn_scope, "glue_rmsnorm", {
                "bytes_per_tok": _bpt_from_tensors(in_t + out_t, H * 4),
                "valu_per_line": 6 if "with_add" in op_name else 4,
                "tag": nm,
            })]

        if op_name == "aiter_per1x128_quant":
            x_shape = in_t[0]["shape"] if in_t else [batch, H]
            m_mult = max(1.0, float(x_shape[0]) / float(batch)) if len(x_shape) >= 2 else 1.0
            tag = "mori_fp8_quant" if "mori" in mod or "experts" in mod else "fp8_quant"
            nm = f"{mod.split('/')[-1]}_fp8_quant" if mod else tag
            return [_mk_op(nm, "glue", attn_scope, "glue_quant", {
                "bytes_per_tok": _bpt_from_tensors(in_t[:1] + out_t[:1], H * 3),
                "valu_per_line": 4,
                "tag": tag,
                "m_multiplier": m_mult,
            })]

        if op_name == "triton_gemm_a8w8_blockscale":
            x_t = in_t[0] if len(in_t) >= 1 else {"shape": [batch, H], "dtype": "fp8_e4m3fnuz"}
            w_t = in_t[1] if len(in_t) >= 2 else {"shape": [H, H], "dtype": "fp8_e4m3fnuz"}
            m_traced = int(x_t["shape"][0]) if x_t.get("shape") else batch
            m_mult = max(1.0, float(m_traced) / float(batch))
            N = int(w_t["shape"][0]) if len(w_t.get("shape") or ()) >= 1 else H
            K = int(w_t["shape"][1]) if len(w_t.get("shape") or ()) >= 2 else H
            prec = _norm_precision_from_dtype(w_t.get("dtype", "fp8"), "fp8")
            if "fused_qkv_a_proj" in mod:
                nm = "fused_qkv_a_proj_with_mqa"
            elif "q_b_proj" in mod:
                nm = "q_b_proj"
            elif "kv_b_proj" in mod:
                nm = "kv_b_proj"
            elif "o_proj" in mod:
                nm = "o_proj"
            elif "shared_experts/gate_up_proj" in mod:
                nm = "shared_expert_gate_up_proj"
            elif "shared_experts/down_proj" in mod:
                nm = "shared_expert_down_proj"
            elif "mlp/gate_up_proj" in mod:
                nm = "dense_gate_up_proj"
            elif "mlp/down_proj" in mod:
                nm = "dense_down_proj"
            else:
                nm = mod.split("/")[-1] or "gemm_proj"
            pr: Dict[str, Any] = {"N": N, "K": K, "precision": prec, "m_multiplier": m_mult}
            if nm == "fused_qkv_a_proj_with_mqa":
                pr["fused_qkv_a"] = True
            return [_mk_op(nm, "gemm", attn_scope, _gemm_role(prec), pr)]

        if op_name == "batched_gemm_a8w8(triton fp8)":
            # X: (M, B, K), WQ: (B, N, K)
            wq = in_t[1] if len(in_t) >= 2 else {"shape": [cfg["num_attention_heads"], cfg["kv_lora_rank"], cfg["qk_nope_head_dim"]], "dtype": "fp8_e4m3fnuz"}
            b_h, n_d, k_d = int(wq["shape"][0]), int(wq["shape"][1]), int(wq["shape"][2])
            return [_mk_op("mla_w_kc_bmm", "bmm", attn_scope, _gemm_role("fp8"), {
                "B_heads": b_h, "N": n_d, "K": k_d, "precision": "fp8",
            })]

        if op_name == "bmm":
            a_t = in_t[0] if len(in_t) >= 1 else {"shape": [128, batch, 512], "dtype": "bf16"}
            b_t = in_t[1] if len(in_t) >= 2 else {"shape": [128, 512, 128], "dtype": "bf16"}
            b_h = int(a_t["shape"][0])
            k_d = int(b_t["shape"][1])
            n_d = int(b_t["shape"][2])
            prec = _norm_precision_from_dtype(a_t.get("dtype", "bf16"), "bf16")
            return [_mk_op("mla_w_vc_bmm", "bmm", attn_scope, _gemm_role(prec), {
                "B_heads": b_h, "N": n_d, "K": k_d, "precision": prec,
            })]

        if op_name == "rotary_embedding":
            return [_mk_op("rotary_emb", "glue", attn_scope, "glue_rope_kv", {
                "bytes_per_tok": _bpt_from_tensors(in_t + out_t, cfg["qk_rope_head_dim"] * (cfg["num_attention_heads"] + 1) * 2),
                "valu_per_line": 8,
                "tag": "rope_kv",
            })]

        if op_name == "kv_pool.set_kv_buffer(index_put)":
            return [_mk_op("kv_cache_append", "glue", attn_scope, "glue_rope_kv", {
                "bytes_per_tok": _bpt_from_tensors(in_t, (cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]) * 2),
                "valu_per_line": 4,
                "tag": "rope_kv",
            })]

        if op_name in ("aiter.mla_decode_fwd", "decode_attention_fwd_grouped_rope"):
            heads_local = max(1, cfg["num_attention_heads"] // max(1, attn_tp))
            fused_flag = (op_name == "decode_attention_fwd_grouped_rope") or bool(params.get("fused_decode_mla"))
            return [_mk_op("mla_core_attention", "mla_attn", attn_scope, "mla_decode", {
                "heads_local": heads_local,
                "v_dim": int(cfg["v_head_dim"]),
                "kv_lora": int(cfg["kv_lora_rank"]),
                "qk_nope": int(cfg["qk_nope_head_dim"]),
                "qk_rope": int(cfg["qk_rope_head_dim"]),
                "kv_bpe": kv_bpe,
                "fused_decode_mla": fused_flag,
                "rope_fused": op_name == "decode_attention_fwd_grouped_rope",
            })]

        if op_name in ("aiter.flash_attn_varlen_func", "mla_fp8_prefill_attn"):
            heads_local = max(1, cfg["num_attention_heads"] // max(1, attn_tp))
            qk_dim = int(cfg["qk_nope_head_dim"]) + int(cfg["qk_rope_head_dim"])
            v_dim = int(cfg["v_head_dim"])
            return [_mk_op("mla_core_attention", "mla_attn", attn_scope, "fmha_prefill", {
                "heads_local": heads_local,
                "qk_head_dim": qk_dim,
                "v_dim": v_dim,
                "kv_lora": int(cfg["kv_lora_rank"]),
                "qk_nope": int(cfg["qk_nope_head_dim"]),
                "qk_rope": int(cfg["qk_rope_head_dim"]),
                "kv_bpe": kv_bpe,
                "fused_decode_mla": False,
                "causal": True,
            })]

        if op_name == "concat_and_cast_mha_k_triton":
            return [_mk_op("concat_and_cast_mha_k", "glue", attn_scope, "glue_rope_kv", {
                "bytes_per_tok": _bpt_from_tensors(in_t + out_t, (cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"]) * cfg["num_attention_heads"] * 2),
                "valu_per_line": 4,
                "tag": "concat_mha_k",
            })]

        if op_name in ("lm_head_matmul", "mtp_lm_head_matmul"):
            w_t = in_t[1] if len(in_t) >= 2 else {"shape": [int(cfg.get("vocab_size") or 129280), H], "dtype": "bf16"}
            prec = _norm_precision_from_dtype(w_t.get("dtype", "bf16"), "bf16")
            nm = "mtp_shared_head_lm_head" if op_name == "mtp_lm_head_matmul" else "lm_head_proj"
            return [_mk_op(nm, "gemm", attn_scope, _gemm_role(prec), {
                "N": int(w_t["shape"][0]), "K": int(w_t["shape"][1]),
                "precision": prec, "weight_bpe": 2.0 if prec == "bf16" else 1.0,
            })]

        if op_name == "eh_proj_linear":
            w_t = in_t[1] if len(in_t) >= 2 else {"shape": [H, 2 * H], "dtype": "bf16"}
            prec = _norm_precision_from_dtype(w_t.get("dtype", "bf16"), "bf16")
            return [_mk_op("mtp_eh_proj", "gemm", attn_scope, _gemm_role(prec), {
                "N": int(w_t["shape"][0]), "K": int(w_t["shape"][1]),
                "precision": prec, "weight_bpe": 2.0 if prec == "bf16" else 1.0,
            })]

        if op_name == "embed_tokens":
            return [_mk_op("mtp_embed_tokens", "glue", attn_scope, "glue_stream", {
                "bytes_per_tok": _bpt_from_tensors(out_t, H * 2),
                "valu_per_line": 2,
                "tag": "embed_tokens",
            })]

        if op_name == "mtp_decoder_layer_proxy":
            op_p = _mk_op("mtp_decoder_layer_proxy", "glue", attn_scope, "", {
                "bytes_per_tok": H * 2,
                "tag": "mtp_decoder",
            })
            op_p["is_composite_layer"] = True
            op_p["reuses_layer_kind"] = "moe"
            return [op_p]

        if op_name == "sglang.sampler_verify":
            return [_mk_op("sampler_verify", "glue", attn_scope, "glue_sampler", {
                "bytes_per_tok": _bpt_from_tensors(in_t[:1], int(cfg.get("vocab_size") or 129280) * 2),
                "valu_per_line": 8,
                "tag": "sampler",
            })]

        if op_name == "silu_and_mul":
            x_shape = in_t[0]["shape"] if in_t else [batch, cfg["intermediate_size"] * 2]
            m_mult = max(1.0, float(x_shape[0]) / float(batch)) if len(x_shape) >= 2 else 1.0
            nm = "shared_expert_act_swiglu" if "shared_experts" in mod else "dense_act_swiglu"
            return [_mk_op(nm, "glue", attn_scope, "glue_activation", {
                "bytes_per_tok": _bpt_from_tensors(in_t + out_t, H * 3),
                "valu_per_line": 4,
                "tag": "swiglu",
                "m_multiplier": m_mult,
            })]

        if op_name == "aiter_dsv3_router_gemm":
            w_t = in_t[1] if len(in_t) >= 2 else {"shape": [cfg["n_routed_experts"], H], "dtype": "bf16"}
            return [_mk_op("moe_router_gemm", "gemm", attn_scope, _gemm_role("bf16"), {
                "N": int(w_t["shape"][0]), "K": int(w_t["shape"][1]),
                "precision": "bf16", "weight_bpe": 2.0,
            })]

        if op_name == "aiter.biased_grouped_topk":
            return [_mk_op("aiter_biased_grouped_topk", "topk", attn_scope, "topk", {
                "n_routed": int(cfg["n_routed_experts"]),
                "topk": int(cfg["num_experts_per_tok"]),
            })]

        if op_name.startswith("nccl.all_gather"):
            bpt = _bpt_from_tensors(in_t[:1], H * 2)
            return [_mk_op("dense_dp_allgather", "comm_dp_allgather", "dp_rank", "allgather", {
                "bytes_per_tok": bpt,
                "H": H,
                "ngpu": dp_size,
            })]

        if op_name.startswith("nccl.reduce_scatter"):
            bpt = _bpt_from_tensors(out_t[:1], H * 2)
            return [_mk_op("dense_tp_reduce_scatter", "comm_tp_reduce_scatter", "tp_rank", "reduce_scatter", {
                "bytes_per_tok": bpt,
                "H": H,
                "ngpu": tp_size,
            })]

        if op_name.startswith("nccl.all_reduce"):
            nm = "attn_tp_allreduce" if "self_attn" in mod else "ffn_tp_allreduce"
            return [_mk_op(nm, "comm_tp_allreduce", "tp_rank", "allreduce", {
                "bytes_per_tok": _bpt_from_tensors(in_t[:1], H * 2),
                "H": H,
                "ngpu": max(2, attn_tp),
            })]

        if op_name.startswith("mori.ep_dispatch"):
            disp_prec = _norm_precision_from_dtype(in_t[0].get("dtype", "fp8") if in_t else "fp8", "fp8")
            be = "flydsl" if a2a_be == "megamoe" else "mori"
            return [_mk_op("mori_ep_dispatch_a2a", "comm_ep_dispatch", "ep_cluster", "mori_comm", {
                "topk": int(cfg["num_experts_per_tok"]),
                "H": H,
                "ngpu": ep,
                "backend": be,
                "precision": disp_prec,
                "mori_quant": disp_prec,
            })]

        if op_name.startswith("mori.ep_combine"):
            comb_prec = _norm_precision_from_dtype(in_t[0].get("dtype", "bf16") if in_t else "bf16", "bf16")
            be = "flydsl" if a2a_be == "megamoe" else "mori"
            return [_mk_op("mori_ep_combine_a2a", "comm_ep_combine", "ep_cluster", "mori_comm", {
                "topk": int(cfg["num_experts_per_tok"]),
                "H": H,
                "ngpu": ep,
                "backend": be,
                "precision": comb_prec,
                "mori_quant": comb_prec,
            })]

        if op_name.startswith("aiter.fused_moe"):
            w13 = in_t[1] if len(in_t) >= 2 else None
            w2 = in_t[2] if len(in_t) >= 3 else None
            if w13 and len(w13.get("shape") or ()) >= 3:
                exp_gpu = int(w13["shape"][0])
                inter_local = int(w13["shape"][1]) // 2
                prec = _norm_precision_from_dtype(w13.get("dtype", "fp8"), "fp8")
            else:
                exp_gpu = max(1, int(cfg["n_routed_experts"]) // max(1, ep))
                inter_local = int(cfg["moe_intermediate_size"])
                prec = "fp8" if "FP8" in op_name else str(params.get("moe_precision") or "fp8")
            if w2 and len(w2.get("shape") or ()) >= 3:
                inter_local = int(w2["shape"][2])
            s1_role, s2_role = _fmoe_roles(prec)
            fmoe_scope = "ep_cluster" if ep > 1 else attn_scope
            base_pr = {
                "n_routed": int(cfg["n_routed_experts"]),
                "topk": int(cfg["num_experts_per_tok"]),
                "experts_per_gpu": exp_gpu,
                "moe_inter_local": inter_local,
                "H": H,
                "is_2stage": two_stage,
                "precision": prec,
            }
            out_ops = [_mk_op(f"aiter_fmoe_{prec}_stage1", "fmoe", fmoe_scope, s1_role, dict(base_pr))]
            if two_stage:
                out_ops.append(_mk_op(f"aiter_fmoe_{prec}_stage2", "fmoe_s2", fmoe_scope, s2_role, dict(base_pr)))
            return out_ops

        # Lightweight torch ops (cat, to, mul, add_, add, slice_assign)
        return [_mk_op(f"torch_{op_name}", "glue", attn_scope, "glue_stream", {
            "bytes_per_tok": _bpt_from_tensors(in_t[:1] + out_t[:1], H * 2),
            "valu_per_line": 2,
            "tag": op_name,
        })]

    dense_ops: List[Dict[str, Any]] = []
    moe_ops: List[Dict[str, Any]] = []
    for r in rows:
        ops = _row_to_ops(r)
        if str(r.get("layer_kind")) == "dense":
            dense_ops.extend(ops)
        else:
            moe_ops.extend(ops)
    return dense_ops, moe_ops


def _validate_stream_event_dag(nodes: Sequence[Dict[str, Any]]) -> bool:
    """Return True iff the stream + event dependency graph is acyclic (no deadlock)."""
    if not nodes:
        return True
    ids = [str(n.get("kernel_id") or f"n{i}") for i, n in enumerate(nodes)]
    id_set = set(ids)
    # Build adjacency and indegree from (a) same-stream program order and (b) record->wait events
    adj: Dict[str, List[str]] = {nid: [] for nid in ids}
    indeg: Dict[str, int] = {nid: 0 for nid in ids}

    def _add_edge(u: str, v: str) -> None:
        if u == v or u not in id_set or v not in id_set:
            return
        if v not in adj[u]:
            adj[u].append(v)
            indeg[v] += 1

    last_on_stream: Dict[str, str] = {}
    recorder: Dict[str, str] = {}
    for i, n in enumerate(nodes):
        nid = ids[i]
        sname = str(n.get("stream") or "main")
        if sname in last_on_stream:
            _add_edge(last_on_stream[sname], nid)
        last_on_stream[sname] = nid
        for ev in (n.get("record_events") or []):
            recorder[str(ev)] = nid

    for i, n in enumerate(nodes):
        nid = ids[i]
        for ev in (n.get("wait_events") or []):
            rec_id = recorder.get(str(ev))
            if rec_id is None:
                return False
            _add_edge(rec_id, nid)

    queue = [nid for nid in ids if indeg[nid] == 0]
    visited = 0
    while queue:
        u = queue.pop(0)
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return visited == len(ids)


def _classify_row_stream_role(row: Dict[str, Any]) -> Tuple[str, str, str]:
    """Return `(canonical_group, role, vc)` for a symbolic trace row."""
    op = str(row.get("op") or "").lower()
    mod = str(row.get("module") or "").lower()
    kind = str(row.get("kind") or "").lower()
    if "shared_experts" in mod:
        return "shared_expert_mlp", "compute", "lat"
    if "ep_dispatch" in op or "mori.ep_dispatch" in op:
        return "moe_dispatch", "comm", "lat"
    if "ep_combine" in op or "mori.ep_combine" in op:
        return "moe_combine", "comm", "lat"
    if "fused_moe" in op or "fmoe" in op:
        return "moe_fmoe", "compute", "lat"
    if "router_gemm" in op or "biased_grouped_topk" in op or "topk" in op or "/gate" in mod:
        return "router_topk", "compute", "lat"
    if "mla_decode" in op or "decode_attention_fwd" in op or "set_kv_buffer" in op:
        return "qkv_mla_attn", "compute", "lat"
    if "kv_push" in op or "kv_xfer" in op:
        return "kv_push_sdma", "comm", "bulk"
    if kind == "comm" or op.startswith("nccl."):
        return "collective_comm", "comm", "lat"
    return "layer_compute", "compute", "lat"


def _add_unique(lst: List[str], item: str) -> None:
    if item and item not in lst:
        lst.append(item)


def build_stream_event_graph(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    shared_expert_alt_stream: bool = False,
    tbo_enabled: bool = False,
    sbo_enabled: bool = False,
    pd_kv_layer_push: bool = False,
) -> Dict[str, Any]:
    """Build an `hsim.stream_event_graph.v1` DAG from symbolic trace rows and overlap flags."""
    rows = list(raw_rows or [])
    has_moe_comm = any(
        "ep_dispatch" in str(r.get("op") or "").lower()
        or "ep_combine" in str(r.get("op") or "").lower()
        or str(r.get("kind") or "").lower() == "comm"
        for r in rows
    )
    has_shared = any("shared_experts" in str(r.get("module") or "").lower() for r in rows)
    has_explicit_streams = any(str(r.get("stream") or "main") not in ("", "main") for r in rows)

    stream_priorities: Dict[str, int] = {"main": 0}
    if has_moe_comm or shared_expert_alt_stream or tbo_enabled or sbo_enabled:
        stream_priorities["comm"] = -1
    if shared_expert_alt_stream:
        stream_priorities["alt_shared"] = 0
    if pd_kv_layer_push:
        stream_priorities["kv_xfer"] = 1
    for r in rows:
        sn = str(r.get("stream") or "").strip()
        if sn and sn not in stream_priorities:
            stream_priorities[sn] = int(r.get("stream_priority") or 0)

    nodes: List[Dict[str, Any]] = []
    concurrent_pairs: List[Dict[str, Any]] = []

    if tbo_enabled:
        # Two-batch overlap (microbatch 0 & microbatch 1) interleaving main compute & comm streams
        tbo_nodes: List[Dict[str, Any]] = [
            {
                "kernel_id": "tbo_mb0_qkv_attn",
                "stream": "main",
                "role": "compute",
                "wait_events": [],
                "record_events": ["ev_tbo_mb0_attn_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_0",
            },
            {
                "kernel_id": "tbo_mb0_dispatch",
                "stream": "comm",
                "role": "comm",
                "wait_events": ["ev_tbo_mb0_attn_done"],
                "record_events": ["ev_tbo_mb0_disp_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_0",
            },
            {
                "kernel_id": "tbo_mb1_qkv_attn",
                "stream": "main",
                "role": "compute",
                "wait_events": [],
                "record_events": ["ev_tbo_mb1_attn_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_1",
            },
            {
                "kernel_id": "tbo_mb0_fmoe",
                "stream": "main",
                "role": "compute",
                "wait_events": ["ev_tbo_mb0_disp_done"],
                "record_events": ["ev_tbo_mb0_moe_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_0",
            },
            {
                "kernel_id": "tbo_mb1_dispatch",
                "stream": "comm",
                "role": "comm",
                "wait_events": ["ev_tbo_mb1_attn_done"],
                "record_events": ["ev_tbo_mb1_disp_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_1",
            },
            {
                "kernel_id": "tbo_mb0_combine",
                "stream": "comm",
                "role": "comm",
                "wait_events": ["ev_tbo_mb0_moe_done"],
                "record_events": ["ev_tbo_mb0_comb_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_0",
            },
            {
                "kernel_id": "tbo_mb1_fmoe",
                "stream": "main",
                "role": "compute",
                "wait_events": ["ev_tbo_mb1_disp_done"],
                "record_events": ["ev_tbo_mb1_moe_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_1",
            },
            {
                "kernel_id": "tbo_mb1_combine",
                "stream": "comm",
                "role": "comm",
                "wait_events": ["ev_tbo_mb1_moe_done"],
                "record_events": ["ev_tbo_mb1_comb_done"],
                "vc": "lat",
                "launch_context": "tbo_microbatch_1",
            },
        ]
        if shared_expert_alt_stream:
            _add_unique(tbo_nodes[0]["record_events"], "ev_shared_start")
            tbo_nodes.append({
                "kernel_id": "shared_expert_mlp",
                "stream": "alt_shared",
                "role": "compute",
                "wait_events": ["ev_shared_start"],
                "record_events": ["ev_shared_done"],
                "vc": "lat",
                "launch_context": "alt_shared",
            })
            concurrent_pairs.append({
                "a": "shared_expert_mlp",
                "stream_a": "alt_shared",
                "b": "tbo_mb0_dispatch",
                "stream_b": "comm",
                "reason": "shared_expert_alt_stream",
            })
        if pd_kv_layer_push:
            _add_unique(tbo_nodes[0]["record_events"], "ev_kv_ready_L")
            tbo_nodes.append({
                "kernel_id": "kv_push_sdma",
                "stream": "kv_xfer",
                "role": "comm",
                "wait_events": ["ev_kv_ready_L"],
                "record_events": ["ev_kv_done_L"],
                "vc": "bulk",
                "launch_context": "pd_kv_xfer",
            })
            concurrent_pairs.append({
                "a": "kv_push_sdma",
                "stream_a": "kv_xfer",
                "b": "tbo_mb0_fmoe",
                "stream_b": "main",
                "reason": "pd_kv_layer_push",
            })
        end_waits = ["ev_tbo_mb0_comb_done", "ev_tbo_mb1_comb_done"]
        if shared_expert_alt_stream:
            end_waits.append("ev_shared_done")
        tbo_nodes.append({
            "kernel_id": "residual_add_norm",
            "stream": "main",
            "role": "compute",
            "wait_events": end_waits,
            "record_events": [],
            "vc": "lat",
            "launch_context": "",
        })
        nodes = tbo_nodes
        concurrent_pairs.extend([
            {
                "a": "tbo_mb1_qkv_attn",
                "stream_a": "main",
                "b": "tbo_mb0_dispatch",
                "stream_b": "comm",
                "reason": "tbo_two_batch_overlap",
            },
            {
                "a": "tbo_mb0_fmoe",
                "stream_a": "main",
                "b": "tbo_mb1_dispatch",
                "stream_b": "comm",
                "reason": "tbo_two_batch_overlap",
            },
            {
                "a": "tbo_mb1_fmoe",
                "stream_a": "main",
                "b": "tbo_mb0_combine",
                "stream_b": "comm",
                "reason": "tbo_two_batch_overlap",
            },
        ])
    elif shared_expert_alt_stream or pd_kv_layer_push or sbo_enabled or has_moe_comm:
        # Canonical MoE multi-stream event graph grounded in observed trace rows
        attn_node: Dict[str, Any] = {
            "kernel_id": "qkv_mla_attn",
            "stream": "main",
            "role": "compute",
            "wait_events": [],
            "record_events": [],
            "vc": "lat",
        }
        router_node: Dict[str, Any] = {
            "kernel_id": "router_topk",
            "stream": "main",
            "role": "compute",
            "wait_events": [],
            "record_events": [],
            "vc": "lat",
        }
        nodes.append(attn_node)
        if pd_kv_layer_push:
            _add_unique(attn_node["record_events"], "ev_kv_ready_L")
            nodes.append({
                "kernel_id": "kv_push_sdma",
                "stream": "kv_xfer",
                "role": "comm",
                "wait_events": ["ev_kv_ready_L"],
                "record_events": ["ev_kv_done_L"],
                "vc": "bulk",
                "launch_context": "pd_kv_xfer",
            })
        nodes.append(router_node)

        use_comm_stream = has_moe_comm or shared_expert_alt_stream or sbo_enabled
        if use_comm_stream:
            _add_unique(router_node["record_events"], "ev_route_done")
        if shared_expert_alt_stream:
            _add_unique(router_node["record_events"], "ev_shared_start")

        if use_comm_stream:
            nodes.append({
                "kernel_id": "moe_dispatch",
                "stream": "comm",
                "role": "comm",
                "wait_events": ["ev_route_done"],
                "record_events": ["ev_disp_done"],
                "vc": "lat",
            })
        if shared_expert_alt_stream:
            nodes.append({
                "kernel_id": "shared_expert_mlp",
                "stream": "alt_shared",
                "role": "compute",
                "wait_events": ["ev_shared_start"],
                "record_events": ["ev_shared_done"],
                "vc": "lat",
            })
        elif has_shared:
            nodes.append({
                "kernel_id": "shared_expert_mlp",
                "stream": "main",
                "role": "compute",
                "wait_events": [],
                "record_events": [],
                "vc": "lat",
            })

        fmoe_node: Dict[str, Any] = {
            "kernel_id": "moe_fmoe",
            "stream": "main",
            "role": "compute",
            "wait_events": ["ev_disp_done"] if use_comm_stream else [],
            "record_events": ["ev_moe_done"] if use_comm_stream else [],
            "vc": "lat",
        }
        nodes.append(fmoe_node)

        res_waits: List[str] = []
        if use_comm_stream:
            nodes.append({
                "kernel_id": "moe_combine",
                "stream": "comm",
                "role": "comm",
                "wait_events": ["ev_moe_done"],
                "record_events": ["ev_comb_done"],
                "vc": "lat",
            })
            _add_unique(res_waits, "ev_comb_done")
        if shared_expert_alt_stream:
            _add_unique(res_waits, "ev_shared_done")
        nodes.append({
            "kernel_id": "residual_add_norm",
            "stream": "main",
            "role": "compute",
            "wait_events": res_waits,
            "record_events": [],
            "vc": "lat",
        })

        if shared_expert_alt_stream:
            if use_comm_stream:
                concurrent_pairs.append({
                    "a": "shared_expert_mlp",
                    "stream_a": "alt_shared",
                    "b": "moe_dispatch",
                    "stream_b": "comm",
                    "reason": "shared_expert_alt_stream",
                })
            concurrent_pairs.append({
                "a": "shared_expert_mlp",
                "stream_a": "alt_shared",
                "b": "moe_fmoe",
                "stream_b": "main",
                "reason": "shared_expert_alt_stream",
            })
            if use_comm_stream:
                concurrent_pairs.append({
                    "a": "shared_expert_mlp",
                    "stream_a": "alt_shared",
                    "b": "moe_combine",
                    "stream_b": "comm",
                    "reason": "shared_expert_alt_stream",
                })
        if pd_kv_layer_push:
            concurrent_pairs.append({
                "a": "kv_push_sdma",
                "stream_a": "kv_xfer",
                "b": "router_topk",
                "stream_b": "main",
                "reason": "pd_kv_layer_push",
            })
            concurrent_pairs.append({
                "a": "kv_push_sdma",
                "stream_a": "kv_xfer",
                "b": "moe_fmoe",
                "stream_b": "main",
                "reason": "pd_kv_layer_push",
            })
    elif has_explicit_streams:
        # Preserve custom stream/event annotations logged via SymStream / SymEvent
        used_ids: Dict[str, int] = {}
        for idx, r in enumerate(rows):
            grp, role, vc = _classify_row_stream_role(r)
            base_id = grp if grp != "layer_compute" else str(r.get("op") or f"op_{idx + 1}").replace(".", "_")
            cnt = used_ids.get(base_id, 0) + 1
            used_ids[base_id] = cnt
            kid = base_id if cnt == 1 else f"{base_id}_{cnt}"
            nodes.append({
                "kernel_id": kid,
                "stream": str(r.get("stream") or "main"),
                "role": role,
                "wait_events": [str(e) for e in (r.get("wait_events") or [])],
                "record_events": [str(e) for e in (r.get("record_events") or [])],
                "vc": vc,
                "launch_context": str(r.get("launch_context") or ""),
            })
    else:
        # Single-stream sequential trace summary (compact, grouped by canonical op role)
        prev_grp = ""
        used_ids = {}
        for r in rows:
            grp, role, vc = _classify_row_stream_role(r)
            if grp == prev_grp and nodes:
                continue
            prev_grp = grp
            cnt = used_ids.get(grp, 0) + 1
            used_ids[grp] = cnt
            kid = grp if cnt == 1 else f"{grp}_{cnt}"
            nodes.append({
                "kernel_id": kid,
                "stream": str(r.get("stream") or "main"),
                "role": role,
                "wait_events": [str(e) for e in (r.get("wait_events") or [])],
                "record_events": [str(e) for e in (r.get("record_events") or [])],
                "vc": vc,
            })

    # Attach launch_context="pd_kv_xfer" metadata check & validate DAG acyclicity
    is_acyclic = _validate_stream_event_dag(nodes)
    streams = [
        {"name": s_name, "priority": int(prio)}
        for s_name, prio in stream_priorities.items()
    ]
    return {
        "schema": "hsim.stream_event_graph.v1",
        "source": "symbolic_tracer_stream_intercept",
        "streams": streams,
        "nodes": nodes,
        "overlap_summary": {
            "shared_expert_alt_stream": bool(shared_expert_alt_stream),
            "tbo_enabled": bool(tbo_enabled),
            "sbo_enabled": bool(sbo_enabled),
            "pd_kv_layer_push": bool(pd_kv_layer_push),
        },
        "concurrent_pairs": concurrent_pairs,
        "dag_acyclic": bool(is_acyclic),
    }


def _safe_eval_int_or_list_ast(
    node: ast.AST,
    env: Dict[str, Any],
    *,
    max_len: int = 4096,
) -> Any:
    """Safely evaluate integer / list-of-int AST literals and expressions without `eval()`."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return int(node.value)
        return None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _safe_eval_int_or_list_ast(node.operand, env, max_len=max_len)
        if isinstance(v, int):
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
        return None
    if isinstance(node, (ast.List, ast.Tuple)):
        out: List[int] = []
        for el in node.elts:
            v = _safe_eval_int_or_list_ast(el, env, max_len=max_len)
            if isinstance(v, int):
                out.append(v)
            elif isinstance(v, list):
                out.extend(v)
            else:
                return None
            if len(out) > max_len:
                return None
        return out
    if isinstance(node, ast.BinOp):
        left = _safe_eval_int_or_list_ast(node.left, env, max_len=max_len)
        right = _safe_eval_int_or_list_ast(node.right, env, max_len=max_len)
        if isinstance(left, list) and isinstance(right, list) and isinstance(node.op, ast.Add):
            if len(left) + len(right) <= max_len:
                return left + right
            return None
        if isinstance(left, int) and isinstance(right, int):
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if fn == "range":
            args = [_safe_eval_int_or_list_ast(a, env, max_len=max_len) for a in node.args]
            if not args or not all(isinstance(a, int) for a in args):
                return None
            try:
                r = range(*args)
            except ValueError:
                return None
            if len(r) > max_len:
                return None
            return list(r)
        if fn in ("list", "sorted", "set") and len(node.args) == 1:
            inner = _safe_eval_int_or_list_ast(node.args[0], env, max_len=max_len)
            if isinstance(inner, list):
                if fn == "sorted":
                    return sorted(inner)
                if fn == "set":
                    return sorted(set(inner))
                return list(inner)
    return None


def _read_source_files_safe(sglang_src: str, rel_candidates: Sequence[str]) -> Dict[str, str]:
    """Read matching `.py` source files from an SGLang tarball or directory (read-only, no exec)."""
    out: Dict[str, str] = {}
    src = str(sglang_src or "").strip()
    if not src or not os.path.exists(src):
        return out
    cand_set = {c.replace("\\", "/").lstrip("/") for c in rel_candidates}

    def _matches(rel: str) -> bool:
        rn = rel.replace("\\", "/").lstrip("./")
        if rn in cand_set:
            return True
        for pfx in _SRT_TAR_PREFIXES:
            if pfx and rn.startswith(pfx) and rn[len(pfx):] in cand_set:
                return True
        base = os.path.basename(rn)
        return base in ("cuda_graph_runner.py", "decode_cuda_graph_runner.py", "base_cuda_graph_runner.py", "server_args.py")

    def _canon(rel: str) -> str:
        rn = rel.replace("\\", "/").lstrip("./")
        for pfx in _SRT_TAR_PREFIXES:
            if pfx and rn.startswith(pfx):
                return rn[len(pfx):]
        return rn

    if os.path.isdir(src):
        for root, _, files in os.walk(src):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, src).replace(os.sep, "/")
                if _matches(rel):
                    try:
                        with open(full, "r", encoding="utf-8", errors="replace") as f:
                            out[_canon(rel)] = f.read()
                    except OSError:
                        pass
        return out

    if _is_srt_tar(src):
        try:
            with tarfile.open(src, "r:*") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".py"):
                        continue
                    if _matches(m.name):
                        fobj = tf.extractfile(m)
                        if fobj is not None:
                            out[_canon(m.name)] = fobj.read().decode("utf-8", errors="replace")
        except (tarfile.TarError, OSError):
            pass
    return out


def extract_graph_capture_and_jit(sglang_src: str) -> Dict[str, Any]:
    """Extract HIP/CUDA graph capture buckets, fusion passes, and JIT inventory via stdlib AST.

    Strictly static analysis (zero `eval()` / `exec()`). Returns a clean default dict with
    disclosure metadata if `sglang_src` is absent or lacks matching source files.
    """
    default_fusions = {
        "fused_qkv_a_proj_with_mqa": False,
        "fused_decode_mla": False,
        "fused_mla_rope": False,
        "aiter_allreduce_fusion": False,
    }
    target_files = (
        "cuda_graph_runner.py",
        "model_executor/cuda_graph_runner.py",
        "model_executor/runner/base_cuda_graph_runner.py",
        "model_executor/runner/decode_cuda_graph_runner.py",
        "arg_groups/cuda_graph_hook.py",
        "arg_groups/fields/exec_.py",
        "server_args.py",
        "models/deepseek_v2.py",
        "models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_rocm.py",
    )
    texts = _read_source_files_safe(sglang_src, target_files)
    if not texts:
        return {
            "capture_mode": "unknown",
            "capture_buckets": [],
            "pad_strategy": "none",
            "replay_launch_overhead_cyc": None,
            "eager_fallback_launch_overhead_cyc": None,
            "fusion_passes": dict(default_fusions),
            "jit_inventory": [],
            "source_available": False,
            "source_files": [],
            "disclosure": {
                "layer": "L3",
                "code": "l3.graph_capture_source_unavailable",
                "kind": "fallback",
                "severity": "info",
                "direction": "uncertain",
                "message": "SGLang cuda_graph_runner.py / server_args.py unavailable for static AST extraction.",
            },
        }

    bucket_var_tokens = (
        "capture_bs",
        "cuda_graph_bs",
        "batch_sizes_to_capture",
        "cudagraph_capture_sizes",
        "capture_sizes",
        "default_bs",
    )
    capture_buckets: List[int] = []
    capture_mode = ""
    pad_strategy = ""
    fusions = dict(default_fusions)
    jit_inventory: List[Dict[str, Any]] = []
    seen_jit: set = set()

    for rel, code in sorted(texts.items()):
        # Regex-assisted detection of fusion pass identifiers / env defaults
        if "fused_qkv_a_proj_with_mqa" in code:
            fusions["fused_qkv_a_proj_with_mqa"] = True
        if "SGLANG_ROCM_FUSED_DECODE_MLA" in code or "fused_decode_mla" in code:
            fusions["fused_decode_mla"] = True
        if "SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION" in code or "forward_absorb_fused_mla_rope" in code:
            fusions["fused_mla_rope"] = True
        if re.search(r"enable_aiter_allreduce_fusion\s*(?::\s*[^=]+)?=\s*True", code):
            fusions["aiter_allreduce_fusion"] = True

        low = code.lower()
        if not pad_strategy:
            if "pad_to_next_bucket" in low or "bisect_left" in low or "cuda_graph_bs" in low or "capture_bs" in low:
                pad_strategy = "pad_to_next_bucket"
            elif "pad_to_multiple" in low:
                pad_strategy = "pad_to_multiple"

        try:
            tree = ast.parse(code, filename=rel)
        except SyntaxError:
            continue

        env: Dict[str, Any] = {}
        # Track AST-assigned capture mode separately from fallback text match
        ast_capture_mode = ""
        # Collect function body statement IDs so outer loop skips local AugAssigns
        fn_body_ids: set = set()
        for n_fn in ast.walk(tree):
            if isinstance(n_fn, ast.FunctionDef):
                for ch in ast.walk(n_fn):
                    if ch is not n_fn:
                        fn_body_ids.add(id(ch))

        for node in ast.walk(tree):
            # Capture simple module/local int or list assignments for safe AST resolution
            target_name = ""
            value_node: Optional[ast.AST] = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if isinstance(tgt, ast.Name):
                    target_name = tgt.id
                    value_node = node.value
                elif isinstance(tgt, ast.Attribute):
                    target_name = tgt.attr
                    value_node = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                tgt = node.target
                if isinstance(tgt, ast.Name):
                    target_name = tgt.id
                    value_node = node.value
                elif isinstance(tgt, ast.Attribute):
                    target_name = tgt.attr
                    value_node = node.value
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and id(node) not in fn_body_ids:
                tgt = node.target
                nm = tgt.id if isinstance(tgt, ast.Name) else (tgt.attr if isinstance(tgt, ast.Attribute) else "")
                if nm and nm in env:
                    rhs = _safe_eval_int_or_list_ast(node.value, env)
                    if isinstance(env[nm], list) and isinstance(rhs, list):
                        merged = env[nm] + rhs
                        if len(merged) <= 4096:
                            env[nm] = merged
                            if any(tok in nm.lower() for tok in bucket_var_tokens):
                                capture_buckets.extend(x for x in merged if x > 0)

            if target_name and value_node is not None and id(node) not in fn_body_ids:
                val = _safe_eval_int_or_list_ast(value_node, env)
                if val is not None:
                    env[target_name] = val
                    if isinstance(val, list) and any(tok in target_name.lower() for tok in bucket_var_tokens):
                        is_dense = len(val) > 32 and val == list(range(val[0], val[0] + len(val)))
                        if not is_dense:
                            capture_buckets.extend(x for x in val if x > 0)
                if not ast_capture_mode and "capture_mode" in target_name.lower():
                    if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                        cand = value_node.value.strip().lower()
                        if cand in ("full_decode_only", "piecewise", "breakable", "none", "full"):
                            ast_capture_mode = cand
            elif target_name and value_node is not None and "capture_mode" in target_name.lower() and not ast_capture_mode:
                if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                    cand = value_node.value.strip().lower()
                    if cand in ("full_decode_only", "piecewise", "breakable", "none", "full"):
                        ast_capture_mode = cand

            # Capture explicit return of bucket literals inside _get_capture_bs / generate_decode_cuda_graph_batch_sizes
            if isinstance(node, ast.FunctionDef):
                fn_low = node.name.lower()
                if any(tok in fn_low for tok in ("capture_bs", "batch_sizes_to_capture", "decode_cuda_graph_batch_sizes")):
                    fn_env = dict(env)
                    for default_arg, arg_node in zip(
                        node.args.defaults,
                        node.args.args[-len(node.args.defaults):] if node.args.defaults else [],
                    ):
                        dv = _safe_eval_int_or_list_ast(default_arg, fn_env)
                        if dv is not None:
                            fn_env[arg_node.arg] = dv
                    fn_env.setdefault("max_bs", 512)
                    for stmt in ast.walk(node):
                        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                            nm = stmt.targets[0].id
                            is_unpadded_range = (
                                isinstance(stmt.value, ast.Call)
                                and isinstance(stmt.value.func, ast.Name)
                                and stmt.value.func.id == "list"
                                and len(stmt.value.args) == 1
                                and isinstance(stmt.value.args[0], ast.Call)
                                and isinstance(stmt.value.args[0].func, ast.Name)
                                and stmt.value.args[0].func.id == "range"
                                and len(stmt.value.args[0].args) == 2
                            )
                            sv = None if is_unpadded_range else _safe_eval_int_or_list_ast(stmt.value, fn_env)
                            if sv is not None:
                                fn_env[nm] = sv
                                if isinstance(sv, list) and any(tok in nm.lower() for tok in bucket_var_tokens):
                                    is_dense = len(sv) > 32 and sv == list(range(sv[0], sv[0] + len(sv)))
                                    if not is_dense and "spec" not in ast.dump(stmt.value).lower():
                                        capture_buckets.extend(x for x in sv if x > 0)
                        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add) and isinstance(stmt.target, ast.Name):
                            rhs = _safe_eval_int_or_list_ast(stmt.value, fn_env)
                            lhs = fn_env.get(stmt.target.id)
                            if isinstance(lhs, list) and isinstance(rhs, list):
                                fn_env[stmt.target.id] = lhs + rhs
                        elif isinstance(stmt, ast.Return) and stmt.value is not None:
                            rv = _safe_eval_int_or_list_ast(stmt.value, fn_env)
                            if isinstance(rv, list) and rv:
                                is_dense = len(rv) > 32 and rv == list(range(rv[0], rv[0] + len(rv)))
                                if not is_dense:
                                    capture_buckets.extend(x for x in rv if x > 0)

                # JIT / compile decorators
                for dec in node.decorator_list:
                    dec_txt = ""
                    if isinstance(dec, ast.Attribute):
                        dec_txt = f"{getattr(dec.value, 'id', '')}.{dec.attr}"
                    elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                        dec_txt = f"{getattr(dec.func.value, 'id', '')}.{dec.func.attr}"
                    elif isinstance(dec, ast.Name):
                        dec_txt = dec.id
                    if dec_txt in ("triton.jit", "tl.jit", "torch.compile", "jit"):
                        key = (rel, node.name, dec_txt)
                        if key not in seen_jit:
                            seen_jit.add(key)
                            jit_inventory.append({
                                "kind": dec_txt,
                                "name": node.name,
                                "file": rel,
                                "line": int(getattr(node, "lineno", 0)),
                            })

            # Inline torch.compile / load_inline calls
            if isinstance(node, ast.Call):
                call_txt = ""
                if isinstance(node.func, ast.Attribute):
                    call_txt = f"{getattr(node.func.value, 'id', '')}.{node.func.attr}"
                elif isinstance(node.func, ast.Name):
                    call_txt = node.func.id
                if call_txt in ("torch.compile", "load_inline"):
                    key = (rel, call_txt, int(getattr(node, "lineno", 0)))
                    if key not in seen_jit:
                        seen_jit.add(key)
                        jit_inventory.append({
                            "kind": call_txt,
                            "name": call_txt,
                            "file": rel,
                            "line": int(getattr(node, "lineno", 0)),
                        })

        if ast_capture_mode and not capture_mode:
            capture_mode = ast_capture_mode
        elif not capture_mode:
            if "full_decode_only" in code:
                capture_mode = "full_decode_only"
            elif "piecewise" in code and "cuda_graph_hook" in rel:
                capture_mode = "piecewise"
            elif "breakable" in code and "cuda_graph" in rel and "not implemented" not in low:
                capture_mode = "breakable"

    buckets = sorted({int(b) for b in capture_buckets if isinstance(b, int) and b > 0})
    if not capture_mode:
        capture_mode = "full_decode_only" if buckets else "unknown"
    if not pad_strategy:
        pad_strategy = "pad_to_next_bucket" if buckets else "none"

    return {
        "capture_mode": capture_mode,
        "capture_buckets": buckets,
        "pad_strategy": pad_strategy,
        "replay_launch_overhead_cyc": 800 if capture_mode != "none" else None,
        "eager_fallback_launch_overhead_cyc": 6000,
        "fusion_passes": fusions,
        "jit_inventory": jit_inventory,
        "source_available": True,
        "source_files": sorted(texts.keys()),
        "disclosure": None,
    }


def write_symbolic_trace_csv(raw_rows: Sequence[Dict[str, Any]], out_path: str) -> str:
    """Write symbolic trace rows in the exact `seq,module,kind,op,inputs,outputs,source` CSV format."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    header = ["seq", "module", "kind", "op", "inputs", "outputs", "source"]
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in raw_rows:
            w.writerow([r.get(k, "") for k in header])
    return out_path


def _detect_source_shared_expert_alt_stream(src_path: str) -> bool:
    """Detect whether SGLang `models/deepseek_v2.py` supports overlapping shared experts on `alt_stream`."""
    try:
        with _SourceLoader(src_path, {}) as loader:
            ds_text = loader.read_text("models/deepseek_v2.py")
    except Exception:
        return False
    return "alt_stream" in ds_text and "torch.cuda.stream(self.alt_stream)" in ds_text


def build_symbolic_execution_graph(
    src_path: str,
    *,
    model_spec: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
    runtime_probe: Optional[Dict[str, Any]] = None,
    parallel: str = "ep8",
    gfx_arch: str = "gfx942",
    topology: Optional[Dict[str, Any]] = None,
    l4_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run symbolic execution of SGLang `forward()` and emit a schema-complete `execution_graph.json`."""
    from .image_graph import (
        _GraphCtx,
        _layer_ops,
        _mtp_draft_ops,
        _resolve_topology,
        _tail_ops,
        extract_source_graph_plans,
    )

    prof = dict(profile or {})
    rt = dict(runtime_probe or {})
    l4_ctx = dict(l4_context or {})
    topo = _resolve_topology(model_spec, prof, parallel, topology)
    params = resolve_l4_symbolic_params(
        model_spec=model_spec,
        topology=topo,
        profile=prof,
        runtime_probe=rt,
        l4_context=l4_ctx,
        gfx_arch=gfx_arch,
    )
    trace = run_sglang_deepseek_symbolic_trace(src_path, params)
    raw_rows = trace["rows"]
    pf_raw_rows = trace.get("prefill_rows") or []
    tail_raw_rows = trace.get("tail_rows") or []
    mtp_raw_rows = trace.get("mtp_rows") or []
    phase_trace_errors = dict(trace.get("phase_trace_errors") or {})
    dense_ops, moe_ops = translate_symbolic_rows_to_ops(
        raw_rows, params=params, model_spec=model_spec, topology=topo
    )
    pf_dense_sym, pf_moe_sym = translate_symbolic_rows_to_ops(
        pf_raw_rows, params=params, model_spec=model_spec, topology=topo
    ) if pf_raw_rows else ([], [])
    _, tail_ops_sym = translate_symbolic_rows_to_ops(
        tail_raw_rows, params=params, model_spec=model_spec, topology=topo
    ) if tail_raw_rows else ([], [])
    _, mtp_ops_sym = translate_symbolic_rows_to_ops(
        mtp_raw_rows, params=params, model_spec=model_spec, topology=topo
    ) if mtp_raw_rows else ([], [])

    # Detect real `alt_stream` support for stream_event_graph WITHOUT altering the 55-op CSV trace.
    has_explicit_alt_override = (
        ("shared_expert_alt_stream" in l4_ctx and l4_ctx["shared_expert_alt_stream"] is not None)
        or ("shared_expert_alt_stream" in prof and prof["shared_expert_alt_stream"] is not None)
    )
    shared_experts_fused = _as_bool(
        l4_ctx.get("shared_experts_fusion", prof.get("shared_experts_fusion", False)),
        False,
    )
    has_shared_experts_model = int((params.get("cfg") or {}).get("n_shared_experts") or 0) > 0
    has_shared_experts_in_trace = any("shared_experts" in str(r.get("module") or "").lower() for r in raw_rows)
    if has_explicit_alt_override:
        eff_shared_alt_stream = bool(params.get("shared_expert_alt_stream", False))
    elif shared_experts_fused:
        eff_shared_alt_stream = False
    elif has_shared_experts_model and has_shared_experts_in_trace and _detect_source_shared_expert_alt_stream(src_path):
        eff_shared_alt_stream = True
    else:
        eff_shared_alt_stream = bool(params.get("shared_expert_alt_stream", False))

    explicit_overlap_overrides = [
        k for k in ("shared_expert_alt_stream", "tbo_enabled", "sbo_enabled", "pd_kv_layer_push")
        if (k in l4_ctx and l4_ctx[k] is not None) or (k in prof and prof[k] is not None)
    ]
    if shared_experts_fused and "shared_expert_alt_stream" not in explicit_overlap_overrides:
        explicit_overlap_overrides.append("shared_expert_alt_stream")

    stream_event_graph = build_stream_event_graph(
        raw_rows,
        shared_expert_alt_stream=eff_shared_alt_stream,
        tbo_enabled=bool(params.get("tbo_enabled", False)),
        sbo_enabled=bool(params.get("sbo_enabled", False)),
        pd_kv_layer_push=bool(params.get("pd_kv_layer_push", False)),
    )
    graph_capture_and_jit = extract_graph_capture_and_jit(src_path)

    # Only supplement any phase that failed symbolic execution via AST call plans from the same source package
    ast_facts: Dict[str, Any] = {"available": False, "call_plans": {}, "call_plan_files": {}, "files": []}
    need_ast = not (pf_dense_sym and pf_moe_sym and tail_ops_sym and mtp_ops_sym)
    if need_ast:
        try:
            with tempfile.TemporaryDirectory(prefix="hsim_sym_ast_") as td:
                with _SourceLoader(src_path, {}) as loader:
                    srt_dir = loader.extract_srt_to_dir(td)
                ast_facts = extract_source_graph_plans(srt_dir)
        except Exception:
            pass

    plans = ast_facts.get("call_plans") or {}
    ctx = _GraphCtx(
        model_spec=model_spec,
        profile=prof,
        runtime_probe=rt,
        image_info=ast_facts,
        parallel=parallel,
        gfx_arch=gfx_arch,
        topology=topo,
    ) if plans else None
    pf_dense, pf_dense_refs = (pf_dense_sym, []) if pf_dense_sym else ((_layer_ops(ctx, plans, kind="dense", phase="prefill")[:2]) if ctx else ([], []))
    pf_moe, pf_moe_refs = (pf_moe_sym, []) if pf_moe_sym else ((_layer_ops(ctx, plans, kind="moe", phase="prefill")[:2]) if ctx else ([], []))
    tail_ops, tail_refs = (tail_ops_sym, []) if tail_ops_sym else (_tail_ops(ctx, plans) if ctx else ([], []))
    mtp_ops, mtp_refs = (mtp_ops_sym, []) if mtp_ops_sym else (_mtp_draft_ops(ctx, plans) if ctx else ([], []))
    phase_methods = {
        "decode": "symbolic_exec",
        "prefill": "symbolic_exec" if (pf_dense_sym and pf_moe_sym) else "ast_fallback",
        "tail": "symbolic_exec" if tail_ops_sym else "ast_fallback",
        "mtp": "symbolic_exec" if mtp_ops_sym else "ast_fallback",
    }

    fw_ver = str((rt.get("versions") or {}).get("sglang") or prof.get("framework_version") or "")
    l4_inputs_summary = {
        "batch": params["batch"],
        "batch_source": params["batch_source"],
        "capture": params["capture"],
        "capture_source": params["capture_source"],
        "ep": params["ep"],
        "attn_tp": params["attn_tp"],
        "tp_size": params["tp_size"],
        "dp_size": params["dp_size"],
        "moe_dense_tp_size": params["moe_dense_tp_size"],
        "moe_a2a_backend": params["moe_a2a_backend"],
        "moe_a2a_backend_inferred": params["moe_a2a_backend_inferred"],
        "fused_decode_mla": params["fused_decode_mla"],
        "gfx_arch": params["gfx_arch"],
        "explicit_overlap_overrides": explicit_overlap_overrides,
    }
    graph: Dict[str, Any] = {
        "schema_version": "1.3",
        "source": f"image_source_symbolic_exec:sglang@{fw_ver}",
        "graph_structure": "image_source_dag",
        "trace_metadata_only": False,
        "image_ref": str(rt.get("image_ref") or ""),
        "image_digest": str(rt.get("image_digest") or ""),
        "framework": str(rt.get("framework") or "sglang"),
        "framework_features": dict(prof),
        "gfx_arch": str(gfx_arch or ""),
        "parallel": str(topo.get("parallel") or parallel or ""),
        "topology": dict(topo),
        "model": dict(model_spec),
        "dense_layer_ops": dense_ops,
        "moe_layer_ops": moe_ops,
        "tail_ops": tail_ops,
        "mtp_draft_ops": mtp_ops,
        "stream_event_graph": stream_event_graph,
        "graph_capture_and_jit": graph_capture_and_jit,
    }
    if pf_dense:
        graph["prefill_dense_layer_ops"] = pf_dense
    if pf_moe:
        graph["prefill_moe_layer_ops"] = pf_moe
    graph["image_graph"] = {
        "adapter": "sglang_deepseek_symbolic",
        "method": "symbolic_exec",
        "source_files": list(trace["source_files"]),
        "call_plan_files": dict(ast_facts.get("call_plan_files") or {}),
        "mixed_batch_supported": bool(dense_ops and moe_ops and pf_dense and pf_moe),
        "mtp_nextn_available": bool(mtp_ops),
        "symbolic_trace": {
            "l4_inputs": l4_inputs_summary,
            "phase_methods": phase_methods,
            "phase_trace_errors": phase_trace_errors,
            "row_count": len(raw_rows),
            "dense_row_count": sum(1 for r in raw_rows if r.get("layer_kind") == "dense"),
            "moe_row_count": sum(1 for r in raw_rows if r.get("layer_kind") == "moe"),
            "prefill_row_count": len(pf_raw_rows),
            "tail_row_count": len(tail_raw_rows),
            "mtp_row_count": len(mtp_raw_rows),
            "raw_rows": raw_rows,
        },
        "op_sources": {
            "prefill_dense": pf_dense_refs,
            "prefill_moe": pf_moe_refs,
            "tail": tail_refs,
            "mtp_draft": mtp_refs,
        },
        "branch_decisions": [
            {
                "branch": f"symbolic_exec.{ph}",
                "resolved": "executed_real_sglang_forward" if meth == "symbolic_exec" else "ast_fallback",
                "conditions": l4_inputs_summary,
                "rule": "symbolic_tracer.run_sglang_deepseek_symbolic_trace",
            }
            for ph, meth in phase_methods.items()
        ],
        "branch_policy": (
            "All 4 phases (decode/prefill/tail/MTP) executed symbolically on real SGLang forward() with L4 inputs."
            if all(m == "symbolic_exec" for m in phase_methods.values())
            else f"Symbolic execution phases={phase_methods}; AST call plans used only for fallback phases."
        ),
    }
    return graph
