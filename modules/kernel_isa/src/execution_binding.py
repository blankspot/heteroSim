"""
modules/kernel_isa/src/execution_binding.py — Universal, fact-driven execution binding interfaces.

Purpose:
  Provide pluggable, backend-agnostic interfaces for reconstructing physical execution
  facts from real AMDGPU `.co` binaries + G1 configuration, without hardcoding one
  backend, one parallel dimension, or one image.

Interfaces (all stdlib-only; no GPU / HIP required):
  - `select_comm_kernel`: explicit backend/dtype/arch `.co` selection with provenance,
    replacing accidental alphabetical `sorted(os.listdir(...))` luck.
  - `classify_sync_structure`: decode-derived CFG synchronization classification
    (single spin-CBR / multi spin-CBR / grid-barrier epoch / no-spin atomic / no-sync),
    so binding decisions follow the real binary rather than an assumed shape.
  - `resolve_launch_geometry`: arch-aware geometry resolution with explicit provenance
    (`exact_arch_co` > `exact_arch_tuning` > `extrapolated_arch_tuning` > `model_default`).
  - `validate_binding_contract`: optional `comm_ir` / VA / conservation contract check;
    `strict=True` refuses to emit the HTR on violation.

Fact discipline:
  No interface here claims equivalence with real-machine measurements. Every result
  carries `provenance` / `reasons` so callers can report G0/G1/G2/G3 boundaries.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Default backend priority is a *policy*, not a claim about every image. Callers may
# override it from `parallel_binding.image_supported` / `server_args_default_probe`.
DEFAULT_BACKEND_PRIORITY: Dict[str, int] = {
    "flydsl": 100,
    "mori": 80,
    "aiter_custom_ar": 60,
    "aiter_quick_ar": 55,
    "rccl": 40,
    "unknown": 0,
}
GEOMETRY_PRECEDENCE = (
    "exact_arch_co",
    "exact_arch_tuning",
    "grid_lambda_ast",
    "extrapolated_arch_tuning",
    "model_default",
)

# Role families covered by the policy. Deliberately spans more than all-reduce /
# all-to-all so TP / EP / DP / PP / CP-SP communication shapes all resolve through
# the same interface instead of a two-primitive shortcut.
COMM_ROLE_FAMILIES = (
    "moe_a2a", "allreduce", "allgather", "reduce_scatter", "broadcast",
    "p2p", "alltoall", "ring_transfer",
)
DEFAULT_ROLE_BACKEND_PREFERENCE: Dict[str, str] = {
    "moe_a2a": "flydsl",          # image-selected default when launch args do not pin a backend
    "allreduce": "aiter_custom_ar",
    "allgather": "rccl",
    "reduce_scatter": "rccl",
    "broadcast": "rccl",
    "p2p": "rccl",
    "alltoall": "rccl",
    "ring_transfer": "rccl",
}


class BindingContractError(ValueError):
    """Raised in strict mode when a reconstructed binding violates its contract."""


@dataclass
class CommKernelSelection:
    chosen: Optional[Dict[str, Any]]
    backend: str
    dtype: str
    arch: str
    provenance: str
    reasons: List[str] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    runtime_determined: bool = False
    needs_runtime_choice: bool = False
    candidate_count: int = 0
    unresolved_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SyncStructure:
    kind: str
    spin_cbrs: Dict[int, str] = field(default_factory=dict)
    atomics: List[int] = field(default_factory=list)
    fences: List[int] = field(default_factory=list)
    labels: Dict[str, int] = field(default_factory=dict)
    first_spin_idx: int = -1
    first_atomic_idx: int = -1
    recommended_split_idx: int = -1
    split_rationale: str = ""
    atomic_before_split: int = 0
    atomic_after_split: int = 0
    cbr_target_missing: int = 0
    epoch_wait_hits: int = 0
    probe_source: str = "decoded_co_ops"
    wait_op_indices: List[int] = field(default_factory=list)
    unmatched_spin_cbrs: List[int] = field(default_factory=list)
    unmatched_spin_classifications: Dict[int, str] = field(default_factory=dict)
    wait_source: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["spin_cbrs"] = {str(k): v for k, v in self.spin_cbrs.items()}
        d["unmatched_spin_classifications"] = {str(k): v for k, v in self.unmatched_spin_classifications.items()}
        return d


@dataclass
class LaunchGeometry:
    ctas_per_gpu: int = 1
    waves_per_cta: int = 1
    loop_iters: int = 1
    provenance: str = "model_default"
    source_detail: str = ""
    arch: str = ""
    backend: str = ""
    dtype: str = ""
    block_provenance: str = ""
    grid_provenance: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BindingContract:
    ok: bool
    strict: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)
    comm_ir_consumed: bool = False
    provenance: str = "hsim.binding_contract.v1"
    warnings: List[str] = field(default_factory=list)
    atomic_checks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 0. Infinity Fabric hardware atomic capability (mirrors hsim_model.h:473-482)
# ---------------------------------------------------------------------------
_ATOMIC_OP_ALIASES: Dict[str, str] = {
    "add": "add", "fadd": "add", "atomic_add": "add", "fetch_add": "add",
    "min": "min", "fmin": "min", "atomic_min": "min", "fetch_min": "min",
    "max": "max", "fmax": "max", "atomic_max": "max", "fetch_max": "max",
    "cas": "cas", "cmpswap": "cas", "atomic_cas": "cas", "compare_exchange": "cas",
    "swap": "swap", "xchg": "swap", "atomic_swap": "swap", "exch": "swap",
    "inc": "inc", "atomic_inc": "inc",
    "dec": "dec", "atomic_dec": "dec",
    "and": "and", "atomic_and": "and", "fetch_and": "and",
    "or": "or", "atomic_or": "or", "fetch_or": "or",
    "xor": "xor", "atomic_xor": "xor", "fetch_xor": "xor",
}
_ATOMIC_INT_OPS = frozenset({"add", "min", "max", "cas", "swap", "inc", "dec", "and", "or", "xor"})
_ATOMIC_F64_OPS = frozenset({"add", "min", "max"})
_ATOMIC_DTYPE_ALIASES: Dict[str, str] = {
    "i32": "i32", "int32": "i32", "u32": "i32", "uint32": "i32", "b32": "i32",
    "i64": "i64", "int64": "i64", "u64": "i64", "uint64": "i64", "b64": "i64",
    "f32": "f32", "fp32": "f32", "float32": "f32", "float": "f32",
    "f64": "f64", "fp64": "f64", "float64": "f64", "double": "f64",
    "f16x2": "f16x2", "fp16x2": "f16x2", "half2": "f16x2", "pk_f16": "f16x2",
    "bf16x2": "bf16x2", "bfloat16x2": "bf16x2", "pk_bf16": "bf16x2",
}
VALID_MEM_DOMAINS = frozenset({"local", "xgmi", "rdma", "host"})


def atomic_if_supported(op: str, dtype: str, arch: str = "gfx942") -> Dict[str, Any]:
    """Mirror C++ `atomic_if_supported()` (`modules/microarch/src/hsim_model.h:473-482`).

    MI300/MI350 Infinity Fabric hardware atomic rules:
      - `i32` / `i64`: add, min, max, cas, swap, inc, dec, and, or, xor
      - `f32`: add only
      - `f16x2` / `bf16x2`: add only
      - `f64`: add, min, max
      - all other `(op, dtype)` pairs: unsupported in hardware IF atomics
    """
    raw_op = str(op or "").strip().lower()
    raw_dt = str(dtype or "").strip().lower()
    norm_arch = str(arch or "gfx942").strip().lower() or "gfx942"
    op_norm = _ATOMIC_OP_ALIASES.get(raw_op, raw_op)
    dt_norm = _ATOMIC_DTYPE_ALIASES.get(raw_dt, raw_dt)

    if dt_norm in ("i32", "i64"):
        if op_norm in _ATOMIC_INT_OPS:
            return {
                "supported": True, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
                "reason": f"{norm_arch} IF hardware supports {dt_norm} atomic {op_norm}",
                "fallback": "none",
            }
        return {
            "supported": False, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
            "reason": f"unknown or unsupported integer atomic op '{op_norm}' for {dt_norm}",
            "fallback": "software_cas_loop",
        }
    if dt_norm == "f32":
        if op_norm == "add":
            return {
                "supported": True, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
                "reason": f"{norm_arch} IF hardware supports f32 atomic add",
                "fallback": "none",
            }
        return {
            "supported": False, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
            "reason": f"{norm_arch} IF hardware only supports f32 atomic add (not {op_norm})",
            "fallback": "software_cas_loop",
        }
    if dt_norm in ("f16x2", "bf16x2"):
        if op_norm == "add":
            return {
                "supported": True, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
                "reason": f"{norm_arch} IF hardware supports packed {dt_norm} atomic add",
                "fallback": "none",
            }
        return {
            "supported": False, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
            "reason": f"{norm_arch} IF hardware only supports packed {dt_norm} atomic add (not {op_norm})",
            "fallback": "software_cas_loop",
        }
    if dt_norm == "f64":
        if op_norm in _ATOMIC_F64_OPS:
            return {
                "supported": True, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
                "reason": f"{norm_arch} IF hardware supports f64 atomic {op_norm}",
                "fallback": "none",
            }
        return {
            "supported": False, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
            "reason": f"{norm_arch} IF hardware only supports f64 atomic add/min/max (not {op_norm})",
            "fallback": "software_cas_loop",
        }
    return {
        "supported": False, "op": op_norm, "dtype": dt_norm, "arch": norm_arch,
        "reason": f"{norm_arch} IF hardware does not support atomic dtype '{dt_norm}'",
        "fallback": "local_reduce_then_f32_add" if dt_norm in ("f16", "fp16", "bf16", "bfloat16") else "software_cas_loop",
    }


# ---------------------------------------------------------------------------
# 1. Explicit `.co` selection policy (replaces alphabetical coincidence)
# ---------------------------------------------------------------------------
_BACKEND_ALIASES = {
    "mori": "mori", "deepep": "deepep", "deep_ep": "deepep", "flydsl": "flydsl",
    "megamoe": "flydsl", "aiter_megamoe": "flydsl", "mori_ep": "mori",
    "rccl": "rccl", "aiter_custom_ar": "aiter_custom_ar", "aiter_quick_ar": "aiter_quick_ar",
    "flashinfer": "flashinfer", "none": "", "": "",
}


def _parse_backend_launch_flags(launch_cmd: str) -> Dict[str, Any]:
    """Extract communication-backend flags from a launch command (stdlib only)."""
    out: Dict[str, Any] = {}
    raw = str(launch_cmd or "").strip()
    if not raw:
        return out
    try:
        toks = raw.replace("=", " ").split()
    except Exception:
        toks = []
    i = 0
    while i < len(toks):
        t = toks[i].lstrip("-").replace("_", "-").lower()
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if t in ("moe-a2a-backend", "moe-backend") and nxt and not nxt.startswith("--"):
            out["moe_a2a_backend"] = nxt.lower()
            i += 2
            continue
        if t in ("enable-aiter-allreduce-fusion", "enable-aiter-all-reduce-fusion"):
            out["enable_aiter_allreduce_fusion"] = True
        if t in ("disable-custom-all-reduce", "disable-custom-allreduce"):
            out["disable_custom_all_reduce"] = True
        if t in ("enable-flashinfer-allreduce-fusion", "enable-flashinfer-all-reduce-fusion"):
            out["enable_flashinfer_allreduce_fusion"] = True
        i += 1
    return out


def resolve_comm_backend_policy(
    *,
    server_args: Optional[Dict[str, Any]] = None,
    framework_profile: Optional[Dict[str, Any]] = None,
    launch_cmd: str = "",
    comm_inventory: Optional[Dict[str, Any]] = None,
    available_backends: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Derive per-role communication backend preferences from L4 inputs + image facts.

    Priority: launch_cmd > framework_profile > server_args > image implementation.
    Covers MoE A2A plus collective families (allreduce / allgather / reduce_scatter /
    broadcast / p2p / alltoall) so TP, EP, DP, PP and CP-SP traffic all resolve
    through one policy instead of special-casing two primitives.

    No built-in default backend is invented: when L4/server_args do not select a
    backend and the image exposes more than one implementation, the role stays ""
    with source `runtime_determined` (the real inference process decides at launch).
    `sources` always records where each choice came from, so an image probe default
    (`moe_a2a_backend="none"`) is never mistaken for a runtime launch choice.
    """
    sa = dict(server_args or {})
    fp = dict(framework_profile or {})
    cmd = _parse_backend_launch_flags(launch_cmd)
    merged: Dict[str, Any] = {}
    flag_src: Dict[str, str] = {}
    for src, d in (("launch_cmd", cmd), ("framework_profile", fp), ("server_args", sa)):
        for k, v in d.items():
            if v is not None and (k not in merged or merged[k] in (None, "")):
                if k not in merged or src == "launch_cmd":
                    merged[k] = v
                    flag_src[k] = src
    avail = set()
    for c in ((comm_inventory or {}).get("components") or []):
        if isinstance(c, dict) and c.get("form") != "absent":
            avail.add(str(c.get("component") or "").lower())
    impl_avail: Dict[str, set] = {}
    for b in (available_backends or []):
        bl = str(b or "").lower().strip()
        if not bl:
            continue
        if bl in ("mori", "deepep", "flydsl", "megamoe", "mori_ep"):
            impl_avail.setdefault("moe_a2a", set()).add(_BACKEND_ALIASES.get(bl, bl))
        elif bl in ("aiter_custom_ar", "aiter_quick_ar", "rccl"):
            impl_avail.setdefault("allreduce", set()).add(bl)
        elif bl in ("rccl",):
            impl_avail.setdefault("allgather", set()).add(bl)

    roles: Dict[str, str] = {}
    sources: Dict[str, str] = {}

    a2a_raw = str(merged.get("moe_a2a_backend") or "").lower().strip()
    if a2a_raw in ("none", ""):
        uniq = sorted(impl_avail.get("moe_a2a") or [])
        if not a2a_raw and len(uniq) == 1:
            roles["moe_a2a"] = uniq[0]
            sources["moe_a2a"] = "image_unique_implementation"
        else:
            roles["moe_a2a"] = ""
            sources["moe_a2a"] = (
                "runtime_determined" if not a2a_raw else
                f"explicit_none({flag_src.get('moe_a2a_backend', '')})"
            )
    else:
        roles["moe_a2a"] = _BACKEND_ALIASES.get(a2a_raw, a2a_raw)
        sources["moe_a2a"] = flag_src.get("moe_a2a_backend", "server_args")

    ar_backend = ""
    ar_src = "runtime_determined"
    if bool(merged.get("disable_custom_all_reduce")):
        ar_backend, ar_src = "rccl", "server_args:disable_custom_all_reduce"
    elif bool(merged.get("enable_flashinfer_allreduce_fusion")):
        ar_backend, ar_src = "flashinfer", "server_args:enable_flashinfer_allreduce_fusion"
    elif bool(merged.get("enable_aiter_allreduce_fusion")):
        ar_backend, ar_src = "aiter_custom_ar", "server_args:enable_aiter_allreduce_fusion"
    else:
        uniq = sorted(impl_avail.get("allreduce") or [])
        if len(uniq) == 1:
            ar_backend, ar_src = uniq[0], "image_unique_implementation"
    roles["allreduce"] = ar_backend
    sources["allreduce"] = ar_src

    for role in ("allgather", "reduce_scatter", "broadcast", "p2p", "alltoall", "ring_transfer"):
        # No L4/server_args field selects these backends. Use the image's own
        # implementation only when it is unambiguous (e.g. RCCL is the sole
        # transport component); otherwise leave it for inference launch to decide.
        if "rccl" in avail:
            roles[role] = "rccl"
            sources[role] = "image_implementation(rccl_component)"
        else:
            roles[role] = ""
            sources[role] = "runtime_determined"

    return {
        "schema": "hsim.comm_backend_policy.v1",
        "role_backend": roles,
        "sources": sources,
        "raw": {
            "moe_a2a_backend": a2a_raw,
            "disable_custom_all_reduce": bool(merged.get("disable_custom_all_reduce")),
            "enable_aiter_allreduce_fusion": bool(merged.get("enable_aiter_allreduce_fusion")),
            "enable_flashinfer_allreduce_fusion": bool(merged.get("enable_flashinfer_allreduce_fusion")),
        },
        "roles_covered": list(COMM_ROLE_FAMILIES),
    }


def role_of_hint(role_hint: str) -> str:
    """Map a loose role/file hint onto a canonical communication role family."""
    rh = str(role_hint or "").lower()
    if any(k in rh for k in ("dispatch", "combine", "moe_a2a", "moe_comm", "ep_comm", "deepep", "mori", "megamoe", "flydsl")):
        if "allreduce" in rh or "all_reduce" in rh:
            return "allreduce"
        return "moe_a2a"
    if "reduce_scatter" in rh or "reducescatter" in rh:
        return "reduce_scatter"
    if "allgather" in rh or "all_gather" in rh or "gather" in rh:
        return "allgather"
    if "alltoall" in rh or "all_to_all" in rh:
        return "alltoall"
    if "broadcast" in rh:
        return "broadcast"
    if any(k in rh for k in ("p2p", "send", "recv", "pipeline", "pp_")):
        return "p2p"
    if "ring" in rh:
        return "ring_transfer"
    if "allreduce" in rh or "all_reduce" in rh or "rmsnorm" in rh or "reduce" in rh:
        return "allreduce"
    return ""


# ---------------------------------------------------------------------------
# L4 execution_graph -> ordered lockstep communication plan
# ---------------------------------------------------------------------------
_COMM_OP_PATTERN: Dict[str, Dict[str, str]] = {
    "comm_ep_dispatch": {"role": "moe_a2a", "stage": "dispatch", "pattern": "ep_dispatch"},
    "comm_ep_combine": {"role": "moe_a2a", "stage": "combine", "pattern": "ep_combine"},
    "comm_tp_allreduce": {"role": "allreduce", "stage": "", "pattern": "allreduce"},
    "comm_allreduce": {"role": "allreduce", "stage": "", "pattern": "allreduce"},
    "comm_allgather": {"role": "allgather", "stage": "", "pattern": "allgather"},
    "comm_reduce_scatter": {"role": "reduce_scatter", "stage": "", "pattern": "reduce_scatter"},
    "comm_broadcast": {"role": "broadcast", "stage": "", "pattern": "broadcast"},
    "comm_alltoall": {"role": "alltoall", "stage": "", "pattern": "alltoall"},
    "comm_p2p": {"role": "p2p", "stage": "", "pattern": "p2p"},
    "comm_ring": {"role": "ring_transfer", "stage": "", "pattern": "ring_transfer"},
    "comm_dp_allgather": {"role": "allgather", "stage": "", "pattern": "allgather"},
    "comm_tp_reduce_scatter": {"role": "reduce_scatter", "stage": "", "pattern": "reduce_scatter"},
}


def _classify_comm_op(op_type: str, name: str) -> Optional[Dict[str, str]]:
    """Classify one L4 execution_graph op into a communication role/stage/pattern."""
    ot = str(op_type or "").lower().strip()
    nm = str(name or "").lower().strip()
    if ot in _COMM_OP_PATTERN:
        return dict(_COMM_OP_PATTERN[ot])
    is_comm = ot.startswith("comm") or any(
        k in nm for k in (
            "dispatch", "combine", "allreduce", "all_reduce", "alltoall",
            "allgather", "all_gather", "reduce_scatter", "reducescatter", "broadcast",
        )
    )
    if not is_comm:
        return None
    if "dispatch" in nm and ("moe" in nm or "ep" in nm):
        return {"role": "moe_a2a", "stage": "dispatch", "pattern": "ep_dispatch"}
    if "combine" in nm and ("moe" in nm or "ep" in nm):
        return {"role": "moe_a2a", "stage": "combine", "pattern": "ep_combine"}
    if "alltoall" in nm or "all_to_all" in nm:
        return {"role": "alltoall", "stage": "", "pattern": "alltoall"}
    if "allgather" in nm or "all_gather" in nm:
        return {"role": "allgather", "stage": "", "pattern": "allgather"}
    if "reduce_scatter" in nm or "reducescatter" in nm:
        return {"role": "reduce_scatter", "stage": "", "pattern": "reduce_scatter"}
    if "broadcast" in nm:
        return {"role": "broadcast", "stage": "", "pattern": "broadcast"}
    if "allreduce" in nm or "all_reduce" in nm or ot.endswith("allreduce"):
        return {"role": "allreduce", "stage": "", "pattern": "allreduce"}
    if ot in ("comm", "collective"):
        role = role_of_hint(nm)
        if role:
            stage = "dispatch" if "dispatch" in nm else ("combine" if "combine" in nm else "")
            return {"role": role, "stage": stage, "pattern": (f"ep_{stage}" if stage else role)}
    return None


def _comm_anchor_for_index(ops: Sequence[Dict[str, Any]], idx: int) -> str:
    """Anchor a communication op relative to lockstep compute stages.

    Returns one of `after_attn` (attention allreduce), `before_ffn` (EP dispatch,
    before MoE FFN) or `after_ffn` (FFN/MoE allreduce or EP combine).
    """
    def _ot(o: Dict[str, Any]) -> str:
        return str(o.get("op_type") or "").lower()

    def _nm(o: Dict[str, Any]) -> str:
        return str(o.get("name") or "").lower()

    prev = [o for o in ops[:idx] if isinstance(o, dict)]
    ffn_types = ("fmoe", "fmoe_s2", "fmoe_stage1", "fmoe_stage2")
    ffn_names = ("dense_gate_up_proj", "dense_down_proj", "shared_expert_gate_up", "shared_expert_down")
    prep_tokens = ("router", "topk", "align_block", "layout_copy")
    if any(
        (_ot(o) in ffn_types) or (_nm(o) in ffn_names)
        or ("down_proj" in _nm(o)) or ("gate_up" in _nm(o)) or ("fmoe" in _ot(o))
        for o in prev
    ):
        return "after_ffn"
    if any((_ot(o) == "topk") or any(k in _nm(o) for k in prep_tokens) for o in prev):
        return "before_ffn"
    if any(
        (_ot(o) in ("mla_attn", "mla_absorb")) or ("attention" in _nm(o)) or (_nm(o) == "o_proj")
        for o in prev
    ):
        return "after_attn"
    return "after_ffn"


def _comm_hint_from_op(op: Dict[str, Any]) -> Dict[str, Any]:
    """Build a kernel-selection hint from one L4 execution_graph op (no invented values)."""
    params = op.get("params") if isinstance(op.get("params"), dict) else {}
    dtype = params.get("precision") or params.get("mori_quant") or params.get("dtype") or ""
    return {
        "op_name": str(op.get("name") or ""),
        "op_type": str(op.get("op_type") or ""),
        "co_role": str(op.get("co_role") or ""),
        "backend": str(params.get("backend") or params.get("moe_a2a_backend") or ""),
        "bound_co": str(op.get("bound_co") or op.get("bound_prefill_co") or ""),
        "dtype": str(dtype),
    }


def build_comm_plan_from_execution_graph(
    execution_graph: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract an ordered per-layer-kind communication plan from L4 `execution_graph`.

    Replaces the hard-coded lockstep template (allreduce + combine for every layer)
    with the actual communication ops the L4 graph contains, preserving their order
    relative to attention / FFN compute stages. Each entry carries a selection hint
    (`co_role` / `backend` / `bound_co` / `dtype`) so kernel choice stays driven by
    L4 + image facts.

    `source == "l4_execution_graph"` means the graph had recognisable per-layer ops
    (possibly zero comm ops, e.g. EP8 dense layers). Callers must then NOT fall back
    to the legacy hard-coded comm sequence for that layer kind.
    """
    eg = execution_graph if isinstance(execution_graph, dict) else {}
    has_layer_ops = isinstance(eg.get("dense_layer_ops"), list) or isinstance(eg.get("moe_layer_ops"), list)
    layers: Dict[str, List[Dict[str, Any]]] = {"dense": [], "moe": []}
    if has_layer_ops:
        for kind in ("dense", "moe"):
            ops = eg.get(f"{kind}_layer_ops")
            if not isinstance(ops, list):
                ops = []
            entries: List[Dict[str, Any]] = []
            for idx, op in enumerate(ops):
                if not isinstance(op, dict):
                    continue
                info = _classify_comm_op(str(op.get("op_type") or ""), str(op.get("name") or ""))
                if not info:
                    continue
                hint = _comm_hint_from_op(op)
                if info.get("stage"):
                    hint["stage"] = info["stage"]
                params = op.get("params") if isinstance(op.get("params"), dict) else {}
                entries.append({
                    "op_type": str(op.get("op_type") or ""),
                    "op_name": str(op.get("name") or ""),
                    "role": info["role"],
                    "stage": info.get("stage", ""),
                    "pattern": info["pattern"],
                    "anchor": _comm_anchor_for_index(ops, idx),
                    "parallel_scope": str(op.get("parallel_scope") or ""),
                    "hint": hint,
                    "params": dict(params),
                })
            layers[kind] = entries
    return {
        "schema": "hsim.lockstep_comm_plan.v1",
        "source": "l4_execution_graph" if has_layer_ops else "unavailable",
        "parallel": str(eg.get("parallel") or ""),
        "layers": layers,
        "comm_op_counts": {k: len(v) for k, v in layers.items()},
    }


def build_layer_op_plan_from_execution_graph(
    execution_graph: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract the full ordered per-layer op plan from an image-source execution graph.

    Only `graph_structure == "image_source_dag"` graphs qualify; rule-synthesized or
    lockstep-template graphs return `source="unavailable"` so callers keep the legacy
    path with explicit provenance instead of mislabelling presets as image facts.
    """
    eg = execution_graph if isinstance(execution_graph, dict) else {}
    is_img = str(eg.get("graph_structure") or "") == "image_source_dag"
    layers: Dict[str, List[Dict[str, Any]]] = {"dense": [], "moe": []}
    if is_img:
        def _compact(ops: Any) -> List[Dict[str, Any]]:
            out_l: List[Dict[str, Any]] = []
            for op in (ops or []):
                if not isinstance(op, dict):
                    continue
                out_l.append({
                    "name": str(op.get("name") or ""),
                    "op_type": str(op.get("op_type") or ""),
                    "co_role": str(op.get("co_role") or ""),
                    "bound_co": str(op.get("bound_co") or ""),
                    "parallel_scope": str(op.get("parallel_scope") or ""),
                    "params": dict(op.get("params") or {}) if isinstance(op.get("params"), dict) else {},
                    "image_source": dict(op.get("image_source") or {}) if isinstance(op.get("image_source"), dict) else {},
                })
            return out_l

        for kind in ("dense", "moe"):
            layers[kind] = _compact(eg.get(f"{kind}_layer_ops"))
            pf = _compact(eg.get(f"prefill_{kind}_layer_ops"))
            if pf:
                layers[f"prefill_{kind}"] = pf
        tail_ops = _compact(eg.get("tail_ops"))
        if tail_ops:
            layers["tail"] = tail_ops
        mtp_ops = _compact(eg.get("mtp_ops"))
        if mtp_ops:
            layers["mtp"] = mtp_ops
    return {
        "schema": "hsim.lockstep_layer_op_plan.v1",
        "source": "image_source_dag" if is_img else "unavailable",
        "graph_source": str(eg.get("source") or ""),
        "graph_structure": str(eg.get("graph_structure") or ""),
        "layers": layers,
        "op_counts": {k: len(v) for k, v in layers.items()},
    }


def build_comm_hints_from_plan(
    comm_plan: Optional[Dict[str, Any]],
    base_hints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Derive per-role selection hints from a lockstep comm plan.

    Embeds the plan under `layer_comm_plan` so downstream lockstep builders can both
    pick kernels from L4 facts and follow the graph's real comm-op sequence.
    """
    hints: Dict[str, Any] = dict(base_hints or {})
    if not isinstance(comm_plan, dict):
        return hints
    if comm_plan.get("source") == "l4_execution_graph":
        hints["layer_comm_plan"] = comm_plan
    for kind in ("dense", "moe"):
        for entry in (comm_plan.get("layers") or {}).get(kind) or []:
            if not isinstance(entry, dict):
                continue
            hint = dict(entry.get("hint") or {}) if isinstance(entry.get("hint"), dict) else {}
            role = str(entry.get("role") or "").lower()
            stage = str(entry.get("stage") or "").lower()
            if role == "moe_a2a" and stage == "dispatch":
                hints.setdefault("moe_a2a_dispatch", hint)
            elif role == "moe_a2a" and stage == "combine":
                hints.setdefault("moe_a2a_combine", hint)
            elif role == "moe_a2a":
                hints.setdefault("moe_a2a", hint)
            elif role:
                hints.setdefault(role, hint)
            if role == "moe_a2a" and hint.get("backend"):
                hints.setdefault("moe_a2a_backend", hint["backend"])
    return hints


def _infer_candidate_backend(cand: Dict[str, Any]) -> str:
    raw = " ".join(str(cand.get(k) or "") for k in ("backend", "source", "filename", "path", "origin_path")).lower()
    if "flydsl" in raw or "megamoe" in raw:
        return "flydsl"
    if "mori" in raw:
        return "mori"
    if "deepep" in raw or "deep_ep" in raw:
        return "deepep"
    if "quick" in raw or "quickreduce" in raw:
        return "aiter_quick_ar"
    if "allreduce" in raw or "all_reduce" in raw or "custom_all_reduce" in raw:
        return "aiter_custom_ar"
    if "rccl" in raw:
        return "rccl"
    return "unknown"


def _infer_candidate_dtype(cand: Dict[str, Any]) -> str:
    raw = " ".join(str(cand.get(k) or "") for k in ("dtype", "precision", "filename", "path", "symbol")).lower()
    if "fp8" in raw or "fp4" in raw or "fp6" in raw:
        return "fp8"
    if "bf16" in raw:
        return "bf16"
    return ""


def _infer_candidate_stage(cand: Dict[str, Any]) -> str:
    raw = " ".join(str(cand.get(k) or "") for k in ("stage", "role", "filename", "path", "symbol")).lower()
    if "combine" in raw:
        return "combine"
    if "dispatch" in raw:
        return "dispatch"
    if "allreduce" in raw or "all_reduce" in raw:
        return "allreduce"
    return ""


def select_comm_kernel(
    candidates: Sequence[Dict[str, Any]],
    *,
    backend: Optional[str] = None,
    dtype: Optional[str] = None,
    arch: Optional[str] = None,
    stage: Optional[str] = None,
    role: Optional[str] = None,
    backend_priority: Optional[Dict[str, int]] = None,
    scorer: Optional[Callable[[Dict[str, Any]], float]] = None,
) -> CommKernelSelection:
    """Select a real `.co` candidate from L4 inputs + image implementation facts.

    No built-in preference table is applied by default: `backend` / `dtype` /
    `arch` / `stage` / `role` must come from L4 launch/bundle inputs or from the
    image implementation (catalog entries, `server_args`, `comm_inventory`).
    `backend_priority` / `scorer` are honoured only when a caller passes them
    explicitly.

    When the image has multiple candidates and neither L4 nor the image selects
    one backend (`backend` empty), the result is flagged `runtime_determined=True`
    (the real inference process would decide at launch); a stable placeholder is
    still returned so callers can proceed, with the choice recorded explicitly.
    A requested backend absent from this image is reported as
    `backend_unavailable_fallback` and flagged runtime-determined.
    """
    prio = {str(k).lower(): int(v) for k, v in (backend_priority or {}).items()}
    raw_backend = str(backend or "").lower().strip()
    want_backend = _BACKEND_ALIASES.get(raw_backend, raw_backend)
    want_dtype = str(dtype or "").lower().strip()
    want_arch = str(arch or "").lower().strip()
    want_stage = str(stage or "").lower().strip()
    want_role = str(role or "").lower().strip() or role_of_hint(str(stage or ""))
    avail_backends = {
        _infer_candidate_backend(c) for c in candidates if isinstance(c, dict)
    }
    backend_fallback = bool(want_backend and want_backend not in avail_backends)
    eff_backend = "" if backend_fallback else want_backend
    rejected: List[Dict[str, Any]] = []
    scored: List[Tuple[float, Dict[str, Any], List[str]]] = []

    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        c_backend = _infer_candidate_backend(cand)
        c_dtype = _infer_candidate_dtype(cand)
        c_arch = str(cand.get("arch") or "").lower().strip()
        c_stage = _infer_candidate_stage(cand)
        c_role = role_of_hint(" ".join(str(cand.get(k) or "") for k in ("role", "filename", "path", "stage")))
        reasons: List[str] = []
        if scorer is not None:
            score = float(scorer(cand))
        else:
            score = float(prio.get(c_backend, 0)) if backend_priority else 0.0
        reasons.append(f"backend={c_backend}")
        if backend_fallback and scorer is None:
            reasons.append(f"backend_unavailable_fallback({want_backend})")

        if eff_backend and c_backend != eff_backend:
            score -= 1000.0
            reasons.append(f"backend_mismatch({eff_backend})")
        if want_role and c_role and c_role != want_role:
            score -= 350.0
            reasons.append(f"role_mismatch({want_role})")
        elif want_role and c_role == want_role:
            score += 30.0
            reasons.append("role_exact")
        if want_dtype and c_dtype and c_dtype != want_dtype:
            score -= 500.0
            reasons.append(f"dtype_mismatch({want_dtype})")
        elif want_dtype and c_dtype == want_dtype:
            score += 60.0
            reasons.append("dtype_exact")
        if want_arch and c_arch:
            if c_arch == want_arch:
                score += 80.0
                reasons.append("arch_exact")
            elif ("gfx" in c_arch and "gfx" in want_arch):
                score -= 300.0
                reasons.append("arch_mismatch")
        if want_stage and c_stage and c_stage != want_stage:
            score -= 400.0
            reasons.append(f"stage_mismatch({want_stage})")
        elif want_stage and c_stage == want_stage:
            score += 40.0
            reasons.append("stage_exact")
        if cand.get("has_binary") is False:
            score -= 1000.0
            reasons.append("index_only_no_binary")
        scored.append((score, cand, reasons))

    if not scored:
        return CommKernelSelection(
            None, want_backend, want_dtype, want_arch, "no_candidates",
            runtime_determined=True, needs_runtime_choice=True,
            candidate_count=0, unresolved_reason="no_candidates",
        )
    scored.sort(key=lambda x: (-x[0], str(x[1].get("filename") or x[1].get("path") or "")))
    best_score, best, best_reasons = scored[0]
    for sc, c, _ in scored[1:]:
        rejected.append({"filename": c.get("filename") or c.get("path"), "score": round(sc, 1)})

    runtime_determined = False
    unresolved_reason = ""
    if backend_fallback:
        runtime_determined = True
        unresolved_reason = f"backend_unavailable_in_image:{want_backend}"
    elif not want_backend and len(scored) > 1 and scorer is None and not backend_priority:
        runtime_determined = True
        unresolved_reason = "backend_not_specified_by_l4_or_image"
        best_reasons.append("runtime_determined: backend choice deferred to inference launch")
    provenance = (
        "explicit_l4_selection" if (want_backend and not runtime_determined) else
        ("image_unique_implementation" if (len(scored) == 1 and not runtime_determined) else
         ("runtime_determined_placeholder" if runtime_determined else "constraint_filtered_selection"))
    )
    return CommKernelSelection(
        chosen=best,
        backend=_infer_candidate_backend(best),
        dtype=_infer_candidate_dtype(best),
        arch=str(best.get("arch") or want_arch),
        provenance=provenance,
        reasons=best_reasons,
        rejected=rejected[:16],
        runtime_determined=runtime_determined,
        needs_runtime_choice=runtime_determined,
        candidate_count=len(scored),
        unresolved_reason=unresolved_reason,
    )


# ---------------------------------------------------------------------------
# 2. Decode-derived synchronization structure classifier
# ---------------------------------------------------------------------------
def detect_spin_wait_backedges(ops: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    """Detect spin-wait polling loops in real `.co` IR (short back-edge CBR polling sc0/sc1/SMEM/ATOMIC)."""
    label_pos: Dict[str, int] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") == "LABEL":
            label_pos[str(ins.get("name", ""))] = idx
    spin_cbrs: Dict[int, str] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") != "CBR":
            continue
        tgt = str(ins.get("target", ""))
        if tgt not in label_pos:
            continue
        start = label_pos[tgt]
        if start >= idx or (idx - start) > 28:
            continue
        body = ops[start:idx]
        has_poll_mem = any(
            (b.get("op") in ("LD", "ATOMIC", "SMEM"))
            and (
                any(m in ("sc0", "sc1", "glc") for m in (b.get("mods") or []))
                or b.get("op") == "ATOMIC"
            )
            for b in body
        )
        has_heavy_compute = any(b.get("op") == "MFMA" for b in body)
        if has_poll_mem and not has_heavy_compute:
            spin_cbrs[idx] = tgt
    return spin_cbrs


_EPOCH_WAIT_RE = re.compile(r"wait_until_equals|fence_system_acquire|grid_barrier|epoch", re.IGNORECASE)


def classify_sync_structure(
    ops: Sequence[Dict[str, Any]],
    comm_ir: Optional[Dict[str, Any]] = None,
) -> SyncStructure:
    """Classify synchronization structure from decoded `.co` ops + optional `comm_ir`.

    Does not assume a single spin-CBR. When `comm_ir` carries `binding_meta.
    wait_op_indices` (mapped from `folded_waits`), only those CBRs are treated as
    genuine waits; the remaining spin-CBRs are reported as `unmatched_spin_cbrs`
    and are not turned into flag waits by the binder.
    """
    labels = {
        str(ins.get("name", "")): idx
        for idx, ins in enumerate(ops)
        if ins.get("op") == "LABEL"
    }
    spin_cbrs = detect_spin_wait_backedges(ops)
    atomics = [i for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC"]
    fences = [i for i, ins in enumerate(ops) if ins.get("op") == "FENCE"]
    cbr_missing = sum(
        1 for ins in ops
        if ins.get("op") in ("BR", "CBR") and str(ins.get("target", "")) not in labels
    )
    epoch_hits = sum(
        1 for ins in ops
        if _EPOCH_WAIT_RE.search(str(ins.get("symbol") or ins.get("detail") or ""))
    )
    wait_op_indices: List[int] = []
    unmatched: List[int] = []
    unmatched_cls: Dict[int, str] = {}
    wait_source = "none"
    if isinstance(comm_ir, dict):
        bm = comm_ir.get("binding_meta") if isinstance(comm_ir.get("binding_meta"), dict) else {}
        raw_wait = bm.get("wait_op_indices")
        if isinstance(raw_wait, list):
            wait_op_indices = sorted({int(x) for x in raw_wait if isinstance(x, (int, float)) or str(x).isdigit()})
            wait_source = str(bm.get("wait_op_indices_source") or "comm_ir.folded_waits")
        else:
            wait_source = "comm_ir_folded_wait_unmapped"
        fw = comm_ir.get("folded_waits") or []
        epoch_hits = max(epoch_hits, sum(1 for x in fw if isinstance(x, dict) and x.get("epoch_enabled")))
        if wait_op_indices:
            _wait_set = set(wait_op_indices)
            unmatched = sorted(i for i in spin_cbrs if i not in _wait_set)
            for idx in unmatched:
                start = labels.get(spin_cbrs[idx], -1)
                body = ops[start:idx] if 0 <= start < idx else []
                if any(b.get("op") == "ST" for b in body):
                    unmatched_cls[idx] = "data_copy_loop"
                elif any(
                    b.get("op") == "ATOMIC"
                    or (b.get("op") == "LD" and any(str(m).lower() == "sc1" for m in (b.get("mods") or ())))
                    for b in body
                ):
                    unmatched_cls[idx] = "flag_or_credit_poll"
                else:
                    unmatched_cls[idx] = "unknown_spin"
    first_spin = min(spin_cbrs.keys()) if spin_cbrs else -1
    first_atomic = atomics[0] if atomics else -1
    n_spin = len(spin_cbrs)

    if n_spin == 0 and not atomics and not fences:
        kind = "no_sync"
    elif n_spin == 0 and atomics:
        kind = "no_spin_atomic"
    elif epoch_hits > 0:
        kind = "grid_barrier_epoch"
    elif n_spin >= 2:
        kind = "multi_spin_cbr"
    else:
        kind = "single_spin_cbr"

    # Keep first_spin_idx as the default split for backward compatibility, but make
    # its rationale and cross-split atomic footprint explicit for CFG-aware binding.
    split = first_spin if first_spin >= 0 else (first_atomic if first_atomic >= 0 else len(ops))
    rationale = (
        "first_spin_backedge" if first_spin >= 0 else
        ("first_atomic_signal" if first_atomic >= 0 else "no_sync_full_pre")
    )
    return SyncStructure(
        kind=kind,
        spin_cbrs=spin_cbrs,
        atomics=atomics,
        fences=fences,
        labels=labels,
        first_spin_idx=first_spin,
        first_atomic_idx=first_atomic,
        recommended_split_idx=split,
        split_rationale=rationale,
        atomic_before_split=sum(1 for i in atomics if i < split),
        atomic_after_split=sum(1 for i in atomics if i >= split),
        cbr_target_missing=cbr_missing,
        epoch_wait_hits=epoch_hits,
        wait_op_indices=wait_op_indices,
        unmatched_spin_cbrs=unmatched,
        unmatched_spin_classifications=unmatched_cls,
        wait_source=wait_source,
    )


# ---------------------------------------------------------------------------
# 3. Arch-aware launch geometry resolver (extensible tuning adapter)
# ---------------------------------------------------------------------------
def resolve_launch_geometry(
    *,
    co_meta: Optional[Dict[str, Any]] = None,
    tuning_rows: Sequence[Dict[str, Any]] = (),
    arch: str = "",
    backend: str = "",
    dtype: str = "",
    fallback_ctas: int = 1,
    fallback_waves: int = 1,
    fallback_loop_iters: int = 1,
) -> LaunchGeometry:
    """Resolve (ctas, waves, loop_iters) with independent blockDim vs gridDim provenance.

    A compiled `.co` ELF knows only `blockDim` (`waves_per_block` / `reqd_workgroup_size[0]` /
    `max_flat_workgroup_size` divided by wavefront size), NEVER `gridDim` (`ctas_per_gpu`).
    `ctas_per_gpu` must come from host tuning tables (`exact_arch_tuning` >
    `extrapolated_arch_tuning`) or `fallback_ctas` (`model_default`).
    """
    cm = co_meta or {}
    tgt_arch = str(arch or "").lower().strip()
    c_arch = str(cm.get("arch") or cm.get("elf_arch") or "").lower().strip()
    wave_size = max(32, int(cm.get("wavefront_size") or 64))
    wg = list(cm.get("reqd_workgroup_size") or [])
    raw_waves = int(cm.get("waves_per_block") or 0)
    max_flat_wg = int(cm.get("max_flat_workgroup_size") or 0)

    co_waves = 0
    if c_arch and (not tgt_arch or c_arch == tgt_arch):
        if raw_waves > 0:
            co_waves = raw_waves
        elif wg and int(wg[0]) > 0:
            co_waves = max(1, int(math.ceil(int(wg[0]) / float(wave_size))))
        elif max_flat_wg > 0:
            co_waves = max(1, min(16, max_flat_wg // wave_size))

    exact: List[Dict[str, Any]] = []
    extrap: List[Dict[str, Any]] = []
    for row in tuning_rows:
        if not isinstance(row, dict):
            continue
        r_arch = str(row.get("gpu_arch") or row.get("arch") or "").lower().strip()
        if not r_arch:
            extrap.append(row)
        elif tgt_arch and r_arch == tgt_arch:
            exact.append(row)
        else:
            extrap.append(row)

    grid_ctas = max(1, int(fallback_ctas))
    grid_prov = "model_default"
    tuning_waves = 0
    grid_detail = "model_default"
    for rows, prov in ((exact, "exact_arch_tuning"), (extrap, "extrapolated_arch_tuning")):
        if not rows:
            continue
        best = max(rows, key=lambda r: int(r.get("block_num") or r.get("ctas") or 0))
        grid_ctas = max(1, int(best.get("block_num") or best.get("ctas") or fallback_ctas))
        tuning_waves = int(best.get("warp_num_per_block") or best.get("waves_per_cta") or 0)
        grid_prov = prov
        grid_detail = f"tuning_row(arch={best.get('gpu_arch') or best.get('arch') or 'unknown'}, ctas={grid_ctas})"
        break

    if co_waves > 0:
        final_waves = co_waves
        block_prov = "exact_arch_co"
        block_detail = f"co_compile_attr(arch={c_arch}, waves={co_waves}, reqd_wg={wg})"
    elif tuning_waves > 0:
        final_waves = tuning_waves
        block_prov = grid_prov
        block_detail = f"tuning_waves({tuning_waves})"
    else:
        final_waves = max(1, int(fallback_waves))
        block_prov = "model_default"
        block_detail = "fallback_waves"

    if block_prov == "exact_arch_co" and grid_prov in ("exact_arch_tuning", "model_default"):
        overall_prov = "exact_arch_co"
    elif grid_prov != "model_default":
        overall_prov = grid_prov
    else:
        overall_prov = "model_default"

    return LaunchGeometry(
        ctas_per_gpu=grid_ctas,
        waves_per_cta=final_waves,
        loop_iters=max(1, int(cm.get("loop_iters") or fallback_loop_iters)),
        provenance=overall_prov,
        source_detail=f"{block_detail}; {grid_detail}",
        arch=tgt_arch,
        backend=backend,
        dtype=dtype,
        block_provenance=block_prov,
        grid_provenance=grid_prov,
    )


# ---------------------------------------------------------------------------
# 3b. O(N) CFG dominator signal anchor & dynamic peer byte estimator
# ---------------------------------------------------------------------------
def find_causal_signal_anchor(
    ops: Sequence[Dict[str, Any]],
    wait_op_indices: Sequence[int],
    signal_op_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Find the latest execute-once CFG dominator before `first_wait` in O(N) time.

    Uses difference-array sweeps so even 100k-op `.co` binaries stay fast. Never
    places a causal barrier signal inside a conditional forward-branch span, a
    backward-branch loop body, or a `LOOP`/`ENDLOOP` region.
    """
    n = len(ops)
    first_wait = min((int(w) for w in wait_op_indices), default=n)
    first_wait = max(0, min(first_wait, n))
    pre_wait_signals = sorted({int(s) for s in (signal_op_indices or ()) if 0 <= int(s) < first_wait})
    if n == 0:
        return {
            "anchor_idx": 0,
            "first_wait_idx": 0,
            "ops_before_signal": 0,
            "placement": "pre_body_hoisted_fallback",
            "pre_wait_signals": [],
            "signals_before_anchor": [],
        }

    label_pos: Dict[str, int] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") == "LABEL":
            label_pos[str(ins.get("name", ""))] = idx

    # Difference array for strictly-spanning forward jumps (s < idx < d)
    # and inclusive backward-jump loop bodies (d <= idx <= s).
    cov_diff = [0] * (n + 2)
    for idx, ins in enumerate(ops):
        if ins.get("op") not in ("BR", "CBR"):
            continue
        tgt = label_pos.get(str(ins.get("target", "")), -1)
        if tgt < 0:
            continue
        if tgt > idx:
            lo = idx + 1
            hi = min(tgt, n + 1)
            if lo < hi:
                cov_diff[lo] += 1
                cov_diff[hi] -= 1
        else:
            lo = tgt
            hi = min(idx + 1, n + 1)
            if lo < hi:
                cov_diff[lo] += 1
                cov_diff[hi] -= 1

    loop_depth_before = [0] * (n + 1)
    depth = 0
    for idx, ins in enumerate(ops):
        op = ins.get("op")
        if op == "ENDLOOP":
            depth = max(0, depth - 1)
        loop_depth_before[idx] = depth
        if op == "LOOP":
            depth += 1
    loop_depth_before[n] = depth

    # Build exact directed instruction CFG (0..n-1 plus synthetic SINK = n for EXIT / fall-off)
    # so anchor_idx is mathematically proven to:
    #   (1) strictly post-dominate entry 0 (100% of paths to any EXIT pass through anchor_idx),
    #   (2) strictly dominate every wait_op_index, and
    #   (3) lie outside every CFG cycle (execute-once, never 0x and never 2+x).
    sink = n
    succs: List[List[int]] = [[] for _ in range(n + 1)]
    first_exit = n
    for idx, ins in enumerate(ops):
        op = ins.get("op")
        if op == "EXIT":
            if idx < first_exit:
                first_exit = idx
            succs[idx].append(sink)
        elif op == "BR":
            tgt = label_pos.get(str(ins.get("target", "")), -1)
            if 0 <= tgt < n:
                succs[idx].append(tgt)
            else:
                succs[idx].append(sink)
        elif op == "CBR":
            succs[idx].append(idx + 1 if (idx + 1) < n else sink)
            tgt = label_pos.get(str(ins.get("target", "")), -1)
            if 0 <= tgt < n and tgt != idx + 1:
                succs[idx].append(tgt)
        else:
            succs[idx].append(idx + 1 if (idx + 1) < n else sink)

    wait_set = {int(w) for w in wait_op_indices if 0 <= int(w) < n}

    def _is_verified_execute_once_dominator(cand: int) -> bool:
        if cand <= 0 or cand > first_exit:
            return False
        # (1) & (2): BFS from entry=0 with `cand` blocked; neither SINK nor any wait may be reachable.
        vis = bytearray(n + 1)
        vis[0] = 1
        stack = [0]
        while stack:
            u = stack.pop()
            if u == sink or u in wait_set:
                return False
            for v in succs[u]:
                if v == cand or vis[v]:
                    continue
                vis[v] = 1
                stack.append(v)
        # (3): `cand` must not lie inside any CFG cycle (cannot reach `cand` from `succs[cand]`).
        if cand < n:
            vis2 = bytearray(n + 1)
            st2: List[int] = []
            for v in succs[cand]:
                if v == cand:
                    return False
                if not vis2[v]:
                    vis2[v] = 1
                    st2.append(v)
            while st2:
                u = st2.pop()
                for v in succs[u]:
                    if v == cand:
                        return False
                    if not vis2[v]:
                        vis2[v] = 1
                        st2.append(v)
        return True

    max_candidate = min(first_wait, first_exit)
    cov = 0
    candidates: List[int] = []
    for idx in range(0, max_candidate + 1):
        cov += cov_diff[idx]
        if idx > 0 and cov == 0 and loop_depth_before[idx] == 0:
            candidates.append(idx)

    anchor_idx = 0
    for cand in reversed(candidates):
        if _is_verified_execute_once_dominator(cand):
            anchor_idx = cand
            break

    return {
        "anchor_idx": int(anchor_idx),
        "first_wait_idx": int(first_wait),
        "ops_before_signal": int(anchor_idx),
        "placement": "cfg_dominator_in_place" if anchor_idx > 0 else "pre_body_hoisted_fallback",
        "pre_wait_signals": pre_wait_signals,
        "signals_before_anchor": [s for s in pre_wait_signals if s < anchor_idx],
    }


DEFAULT_MAX_NESTED_LOOP_ITERS = 8


def normalize_nested_loop_cbrs(
    ops: Sequence[Dict[str, Any]],
    max_effective_iters: int = DEFAULT_MAX_NESTED_LOOP_ITERS,
) -> Dict[int, int]:
    """Deduplicate multi-latch headers and cap nested `CBR(mode='loop')` trips.

    Without normalization, assigning `trip=loop_iters` to every back-edge causes
    `k^d` combinatorial instruction blowup (e.g. `4^6 = 4096x` on `flydsl_combine`)
    and multiple latches sharing one header reset each other repeatedly.

    Returns `{cbr_op_idx: effective_trip}` for every back-edge `CBR(mode='loop')`
    whose original `trip > 1`. Runs in O(N + L log L).
    """
    budget = max(1, int(max_effective_iters or DEFAULT_MAX_NESTED_LOOP_ITERS))
    label_pos: Dict[str, int] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") == "LABEL":
            label_pos[str(ins.get("name", ""))] = idx

    by_header: Dict[int, List[Tuple[int, int]]] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") != "CBR" or ins.get("mode") != "loop":
            continue
        trip = int(ins.get("trip", 1) or 1)
        if trip <= 1:
            continue
        tgt = label_pos.get(str(ins.get("target", "")), -1)
        if 0 <= tgt <= idx:
            by_header.setdefault(tgt, []).append((idx, trip))

    result: Dict[int, int] = {}
    unique_loops: List[Tuple[int, int, int]] = []
    for tgt, latches in by_header.items():
        latches.sort(key=lambda x: x[0])
        for earlier_idx, _ in latches[:-1]:
            result[earlier_idx] = 1
        closing_idx, closing_trip = latches[-1]
        unique_loops.append((tgt, closing_idx, closing_trip))

    # Outermost first: ascending header, descending latch.
    unique_loops.sort(key=lambda x: (x[0], -x[1]))
    stack: List[Tuple[int, int, int]] = []
    for tgt, idx, orig_trip in unique_loops:
        # Retain EVERY active loop whose latch extends into or past `tgt`
        # (both properly nested `o_idx >= idx` and interleaved/irreducible `tgt <= o_idx < idx`).
        stack = [entry for entry in stack if entry[1] >= tgt]
        has_irreducible_overlap = any(o_tgt < tgt <= o_idx < idx for o_tgt, o_idx, _ in stack)
        if has_irreducible_overlap:
            # Interleaved ping-pong back-edge (common in hand-ASM software-pipelined MLA/GEMM loops):
            # cap to 1 so two mutually resetting latches cannot multiply into 4^k exponential blowup.
            eff_trip = 1
        else:
            enclosing_prod = 1
            for _o_tgt, _o_idx, o_trip in stack:
                enclosing_prod = min(budget * 4, enclosing_prod * o_trip)
            eff_trip = max(1, min(orig_trip, max(1, budget // max(1, enclosing_prod))))
        result[idx] = eff_trip
        if eff_trip > 1:
            stack.append((tgt, idx, eff_trip))
    return result


def find_barrier_spanning_prob_cbrs(ops: Sequence[Dict[str, Any]]) -> List[int]:
    """Find probabilistic `CBR` branches that can diverge across a `BARRIER` in the exact CFG.

    Combines 1D interval checks with exact graph-theoretic backward reachability so
    forward skips, backward loops over a barrier, multi-hop `BR` trampolines, diamond
    `if/else` divergences, and early-`EXIT` barrier bypasses are ALL caught in O(N + E).
    """
    n = len(ops)
    if n == 0:
        return []
    label_pos: Dict[str, int] = {}
    bar_prefix = [0] * (n + 1)
    bars: List[int] = []
    exits: List[int] = []
    for idx, ins in enumerate(ops):
        op = ins.get("op")
        if op == "LABEL":
            label_pos[str(ins.get("name", ""))] = idx
        elif op == "BARRIER":
            bars.append(idx)
        elif op == "EXIT":
            exits.append(idx)
        bar_prefix[idx + 1] = bar_prefix[idx] + (1 if op == "BARRIER" else 0)

    if not bars:
        return []

    # Build exact CFG & reverse CFG
    preds: List[List[int]] = [[] for _ in range(n)]
    succs: List[List[int]] = [[] for _ in range(n)]
    for idx, ins in enumerate(ops):
        op = ins.get("op")
        if op == "EXIT":
            continue
        elif op == "BR":
            t = label_pos.get(str(ins.get("target", "")), -1)
            if 0 <= t < n:
                succs[idx].append(t)
                preds[t].append(idx)
        elif op == "CBR":
            if idx + 1 < n:
                succs[idx].append(idx + 1)
                preds[idx + 1].append(idx)
            t = label_pos.get(str(ins.get("target", "")), -1)
            if 0 <= t < n and t != idx + 1:
                succs[idx].append(t)
                preds[t].append(idx)
        else:
            if idx + 1 < n:
                succs[idx].append(idx + 1)
                preds[idx + 1].append(idx)

    # Backward BFS 1: can_bar[u] == True iff u can reach at least one BARRIER
    can_bar = [False] * n
    q = list(bars)
    for b in q:
        can_bar[b] = True
    while q:
        u = q.pop()
        for pr in preds[u]:
            if not can_bar[pr]:
                can_bar[pr] = True
                q.append(pr)

    # Backward BFS 2: can_ex_nobar[u] == True iff u can reach EXIT (or end of trace) without hitting any BARRIER
    bar_set = set(bars)
    can_ex_nobar = [False] * n
    term_nodes = set(exits)
    if (n - 1) not in bar_set:
        term_nodes.add(n - 1)
    q2 = [u for u in term_nodes if u not in bar_set]
    for u in q2:
        can_ex_nobar[u] = True
    while q2:
        u = q2.pop()
        for pr in preds[u]:
            if pr not in bar_set and not can_ex_nobar[pr]:
                can_ex_nobar[pr] = True
                q2.append(pr)

    out: List[int] = []
    for idx, ins in enumerate(ops):
        if ins.get("op") != "CBR":
            continue
        if ins.get("mode", "prob") != "prob":
            continue
        if float(ins.get("prob", 0.5) or 0.0) <= 0.0:
            continue
        tgt = label_pos.get(str(ins.get("target", "")), -1)
        if tgt < 0 or tgt >= n:
            continue
        fall = idx + 1
        # Case 1: direct forward skip over a barrier
        if tgt > idx and (bar_prefix[tgt] - bar_prefix[idx + 1]) > 0:
            out.append(idx)
            continue
        # Case 2: backward jump over a barrier (would re-execute a barrier on some waves only)
        if tgt < idx and (bar_prefix[idx] - bar_prefix[tgt]) > 0:
            out.append(idx)
            continue
        # Case 3: CFG asymmetry where one arm reaches a barrier while the other skips/exits without one
        if fall < n:
            if (can_bar[fall] != can_bar[tgt]) or (
                can_bar[fall] and can_ex_nobar[tgt] and not can_ex_nobar[fall]
            ) or (
                can_bar[tgt] and can_ex_nobar[fall] and not can_ex_nobar[tgt]
            ):
                out.append(idx)
    return out


def _splitmix64_py(x: int) -> int:
    """Bit-exact Python mirror of `hsim_core.h::splitmix64`."""
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def estimate_dynamic_peer_bytes_per_wave(
    ops: Sequence[Dict[str, Any]],
    line_bytes: int = 128,
    max_effective_iters: int = DEFAULT_MAX_NESTED_LOOP_ITERS,
    uniformized_barrier_cbrs: Optional[Iterable[int]] = None,
    wait_op_indices: Optional[Iterable[int]] = None,
    num_samples: int = 64,
    mem_attribution: Optional[Dict[int, Any]] = None,
    peer_scale_quant: Optional[float] = None,
) -> Dict[str, Any]:
    """Estimate static and CFG-branch-aware dynamic peer data bytes per wave.

    Mirrors `hsim_core.h` control-flow execution (`BR`, `CBR(loop/prob/mask/wait)`,
    `LOOP/ENDLOOP`, `EXIT`) across `num_samples` deterministic wave seeds so mutually
    exclusive branches and dead paths do not inflate the denominator of `peer_scale_factor`.

    When `mem_attribution` (`by_pc` from `ptr_taint.analyze_co_mem_attribution`) is provided,
    ONLY instructions proven/attributed as data-plane peer traffic (`is_peer_data == True`,
    i.e. `region_role in ("symm_data", "ring_buf")` and `mem_domain in ("xgmi", "rdma")`)
    are counted — regardless of whether their real ISA cache modifier is `plain`, `nt`,
    `sc0`, or `sc1` — while `flag_sync` and local `sc0/sc1` ops are strictly excluded.
    """
    n = len(ops)
    line = max(1, int(line_bytes))
    if n == 0:
        return {
            "static_peer_data_ops": 0,
            "static_peer_data_bytes_per_wave": 0,
            "dynamic_peer_data_bytes_per_wave": 0,
            "avg_loop_mult": 1.0,
            "cfg_branch_aware": True,
            "cfg_reach_ratio": 1.0,
            "cfg_samples": 0,
            "attribution_driven": bool(mem_attribution),
        }

    label_pos: Dict[str, int] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") == "LABEL":
            label_pos[str(ins.get("name", ""))] = idx

    loop_trip_overrides = normalize_nested_loop_cbrs(ops, max_effective_iters=max_effective_iters)
    barrier_set = set(int(i) for i in (uniformized_barrier_cbrs or ()))
    wait_set = set(int(i) for i in (wait_op_indices or ()))
    use_attr = isinstance(mem_attribution, dict) and len(mem_attribution) > 0

    # Pre-decode compact instruction table for fast multi-seed CFG stepping
    OP_OTHER = 0
    OP_PEER = 1
    OP_BR = 2
    OP_CBR_LOOP = 3
    OP_CBR_PROB = 4
    OP_CBR_MASK = 5
    OP_LOOP = 6
    OP_ENDLOOP = 7
    OP_EXIT = 8

    kinds: List[int] = [OP_OTHER] * n
    arg0: List[int] = [0] * n
    arg1: List[int] = [0] * n
    cbr_pc_key: List[int] = [0] * n
    has_any_barrier = any(ins.get("op") == "BARRIER" for ins in ops)
    has_wg_uniform = False

    static_ops = 0
    static_bytes = 0
    has_cfg_branch = False

    for idx, ins in enumerate(ops):
        op = ins.get("op")
        if op in ("LD", "ST", "ASYNC"):
            is_peer_data = False
            if use_attr:
                pc_v = ins.get("pc")
                a_obj = mem_attribution.get(int(pc_v)) if pc_v is not None else None
                if a_obj is not None:
                    is_peer_data = bool(
                        a_obj.is_peer_data
                        if hasattr(a_obj, "is_peer_data")
                        else (a_obj.get("is_peer_data") if isinstance(a_obj, dict) else False)
                    )
            else:
                # Legacy synthetic-op fallback (only when no real .co attribution map is supplied)
                if op in ("LD", "ST"):
                    mods_set = {str(m).lower() for m in (ins.get("mods") or ())}
                    is_peer_data = bool(mods_set & {"sc0", "sc1"})
            if is_peer_data:
                nl_raw = max(1, int(ins.get("nlines", 1) or 1))
                if peer_scale_quant is not None and float(peer_scale_quant) > 0.0:
                    scaled_l = max(1, int(round(float(nl_raw) * float(peer_scale_quant))))
                    if scaled_l > 32:
                        rep = int(math.ceil(scaled_l / 32.0))
                        eff_l = max(1, min(32, int(round(scaled_l / float(rep))))) * rep
                    else:
                        eff_l = scaled_l
                    b = eff_l * line
                else:
                    b = nl_raw * line
                kinds[idx] = OP_PEER
                arg0[idx] = b
                static_ops += 1
                static_bytes += b
        elif op == "BR":
            tgt = label_pos.get(str(ins.get("target", "")), -1)
            if tgt >= 0:
                kinds[idx] = OP_BR
                arg0[idx] = tgt
                has_cfg_branch = True
        elif op == "CBR":
            if idx in wait_set:
                # Causal event wait falls through once satisfied
                continue
            tgt = label_pos.get(str(ins.get("target", "")), -1)
            if tgt < 0:
                continue
            mode = str(ins.get("mode", "prob") or "prob").lower()
            if mode == "loop":
                trip = int(loop_trip_overrides.get(idx, int(ins.get("trip", 1) or 1)))
                kinds[idx] = OP_CBR_LOOP
                arg0[idx] = tgt
                arg1[idx] = max(1, min(64, trip))
                has_cfg_branch = True
            elif mode == "mask":
                kinds[idx] = OP_CBR_MASK
                arg0[idx] = tgt
                arg1[idx] = int(ins.get("mask", 0) or 0)
                has_cfg_branch = True
            elif mode != "event":
                p = 0.0 if (idx in barrier_set) else float(ins.get("prob", 0.5) or 0.0)
                thresh = int(round(max(0.0, min(1.0, p)) * 10000.0))
                kinds[idx] = OP_CBR_PROB
                arg0[idx] = tgt
                arg1[idx] = thresh
                wg_uni = bool(ins.get("uniform")) or (has_any_barrier and thresh > 0)
                byte_pc = int(ins.get("pc") or 0)
                if wg_uni and byte_pc != 0:
                    cbr_pc_key[idx] = byte_pc
                    has_wg_uniform = True
                else:
                    cbr_pc_key[idx] = idx
                has_cfg_branch = True
        elif op == "LOOP":
            kinds[idx] = OP_LOOP
            arg0[idx] = max(1, min(64, int(ins.get("count", 1) or 1)))
        elif op == "ENDLOOP":
            kinds[idx] = OP_ENDLOOP
        elif op == "EXIT":
            kinds[idx] = OP_EXIT
            has_cfg_branch = True

    if static_bytes == 0:
        return {
            "static_peer_data_ops": 0,
            "static_peer_data_bytes_per_wave": 0,
            "dynamic_peer_data_bytes_per_wave": 0,
            "avg_loop_mult": 1.0,
            "cfg_branch_aware": True,
            "cfg_reach_ratio": 1.0,
            "cfg_samples": 0,
        }

    # Exact deterministic CFG walk mirroring hsim_core.h across `eff_samples` seeds.
    # For WG-uniform binaries (`uniform=1`), hsim_core.h hashes `(cta_id << 32) ^ (byte_pc << 16) ^ execs`
    # over `cta_id = 0..n_wgs-1`; mirroring that exact hash eliminates wire-conservation drift.
    eff_samples = 1 if (not has_cfg_branch) else max(1, int(num_samples))
    max_dyn_branches = 100000
    max_steps = max(200000, n * 64)
    total_bytes_acc = 0.0

    seed_iter = range(0, eff_samples) if has_wg_uniform else range(1, eff_samples + 1)
    for seed in seed_iter:
        pc = 0
        steps = 0
        total_br = 0
        wave_bytes = 0
        loop_stack: List[List[int]] = []
        br_iters: Dict[int, int] = {}
        br_execs: Dict[int, int] = {}
        seed_hi = (seed & 0xFFFFFFFF) << 32

        while 0 <= pc < n and steps < max_steps:
            steps += 1
            k = kinds[pc]
            if k == OP_OTHER:
                pc += 1
            elif k == OP_PEER:
                wave_bytes += arg0[pc]
                pc += 1
            elif k == OP_BR:
                if total_br < max_dyn_branches:
                    total_br += 1
                    pc = arg0[pc]
                else:
                    pc += 1
            elif k == OP_CBR_LOOP:
                trip = arg1[pc]
                it = br_iters.get(pc, 0)
                if total_br < max_dyn_branches and trip > 1 and (it + 1) < trip:
                    br_iters[pc] = it + 1
                    total_br += 1
                    pc = arg0[pc]
                else:
                    br_iters[pc] = 0
                    pc += 1
            elif k == OP_CBR_PROB:
                ex = br_execs.get(pc, 0)
                br_execs[pc] = ex + 1
                thresh = arg1[pc]
                if thresh <= 0 or total_br >= max_dyn_branches:
                    pc += 1
                elif thresh >= 10000:
                    total_br += 1
                    pc = arg0[pc]
                else:
                    h = _splitmix64_py(seed_hi ^ (cbr_pc_key[pc] << 16) ^ ex)
                    if (h % 10000) < thresh:
                        total_br += 1
                        pc = arg0[pc]
                    else:
                        pc += 1
            elif k == OP_CBR_MASK:
                ex = br_execs.get(pc, 0)
                br_execs[pc] = ex + 1
                if total_br < max_dyn_branches and (((arg1[pc] >> (ex & 63)) & 1) != 0):
                    total_br += 1
                    pc = arg0[pc]
                else:
                    pc += 1
            elif k == OP_LOOP:
                loop_stack.append([pc + 1, arg0[pc]])
                pc += 1
            elif k == OP_ENDLOOP:
                if loop_stack:
                    top = loop_stack[-1]
                    top[1] -= 1
                    if top[1] > 0:
                        pc = top[0]
                    else:
                        loop_stack.pop()
                        pc += 1
                else:
                    pc += 1
            elif k == OP_EXIT:
                break
            else:
                pc += 1

        total_bytes_acc += float(wave_bytes)

    mean_dyn_bytes = total_bytes_acc / float(eff_samples)
    cfg_zero_fallback = False
    if mean_dyn_bytes < 1.0 and static_bytes > 0:
        # Pathological disconnected CFG where entry never reaches any peer op:
        # fall back to static bytes so caller never divides by zero.
        mean_dyn_bytes = float(static_bytes)
        cfg_zero_fallback = True

    dyn_bytes_int = max(1, int(round(mean_dyn_bytes)))
    avg_mult = float(dyn_bytes_int) / float(static_bytes)
    return {
        "static_peer_data_ops": int(static_ops),
        "static_peer_data_bytes_per_wave": int(static_bytes),
        "dynamic_peer_data_bytes_per_wave": int(dyn_bytes_int),
        "avg_loop_mult": float(avg_mult),
        "cfg_branch_aware": True,
        "cfg_reach_ratio": round(avg_mult, 4),
        "cfg_samples": int(eff_samples),
        "cfg_zero_fallback": bool(cfg_zero_fallback),
        "attribution_driven": bool(use_attr),
    }


# ---------------------------------------------------------------------------
# 4. Binding contract validation (optional comm_ir / strict refusal to emit)
# ---------------------------------------------------------------------------
def _parse_va(s: str) -> Optional[int]:
    m = re.search(r"0x[0-9a-fA-F_]+", str(s or ""))
    if not m:
        return None
    try:
        return int(m.group(0).replace("_", ""), 16)
    except ValueError:
        return None


def _parse_int_or_hex(s: str) -> Optional[int]:
    tok = str(s or "").strip().replace("_", "")
    if not tok:
        return None
    try:
        return int(tok, 0)
    except ValueError:
        return None


def validate_binding_contract(
    emitted_lines: Sequence[str],
    *,
    va_bind: Optional[Dict[str, Any]] = None,
    comm_ir: Optional[Dict[str, Any]] = None,
    dropped_branch_ops: int = 0,
    replaced_spin_cbrs: int = 0,
    strict: bool = False,
    template_policy: Optional[Dict[str, Any]] = None,
    whole_binary: bool = False,
    signal_anchor: Optional[Dict[str, Any]] = None,
    arch: str = "gfx942",
) -> BindingContract:
    """Validate reconstructed HTR against VA / optional `comm_ir` / conservation contracts.

    `comm_ir` is optional so legacy callers keep working; when supplied, its
    `annotations` (`addr_class`, `buffer_id`, `unresolved_mem_ops`) gate binding.
    Also validates:
      - Infinity Fabric hardware atomics via `atomic_if_supported()` for `ATOMIC`/`SDMA_ATOMIC`
        lines specifying `op=`/`dtype=` (and optional `comm_ir` atomic annotations);
      - explicit non-zero `sdma_src` operand on `SDMA` and `SDMA_BCST` lines;
      - `REGION` domain validity, positive size, alignment, and non-conflicting overlaps.
    In strict mode any violation raises `BindingContractError` before HTR emission.
    """
    checks: Dict[str, bool] = {}
    violations: List[str] = []
    warnings: List[str] = []
    atomic_checks: List[Dict[str, Any]] = []
    vb = va_bind or {}
    flag_base = int(vb.get("flag_base", 0))
    symm_base = int(vb.get("symmetric_heap_base", 0))
    text = "\n".join(emitted_lines)

    checks["instruction_conservation"] = (dropped_branch_ops == 0)
    if dropped_branch_ops:
        violations.append(f"dropped_branch_ops={dropped_branch_ops} (non-conservative CFG split)")

    # Every peer LD/ST/ATOMIC must stay inside the VA window defined by the VA layout.
    peer_addrs = [
        _parse_va(line)
        for line in emitted_lines
        if re.search(r"\bpeer=\d+", line) and line.lstrip().startswith(("LD ", "ST ", "ATOMIC "))
    ]
    peer_addrs = [a for a in peer_addrs if a is not None]
    va_mask = (1 << 40) - 1
    if va_mask and symm_base:
        bad_symm = [a for a in peer_addrs if (a & va_mask) < symm_base and (a & va_mask) >= flag_base]
        checks["peer_va_region"] = (len(bad_symm) == 0)
        if bad_symm:
            violations.append(f"{len(bad_symm)} peer insts outside symmetric_heap/flag VA window")
    else:
        checks["peer_va_region"] = True

    signal_count = len(re.findall(r"\bsignal=1\b", text))
    wait_count = len(re.findall(r"\bwait=0x[0-9a-fA-F_]+\b", text))
    checks["signal_wait_pairing"] = (wait_count == 0 or signal_count > 0)
    if not checks["signal_wait_pairing"]:
        violations.append("CBR wait= present without any ATOMIC signal=1")

    # P0-Liveness: Causal barrier flag addresses (ATOMIC signal=1 / CBR wait=) must be strictly
    # disjoint from all non-signal ST/LD/ATOMIC addresses (even after max per-WG off0..off4 offsets).
    causal_addrs: List[int] = []
    non_sig_flag_addrs: List[int] = []
    max_off4 = 0
    max_flag_off = 0
    for raw_ln in emitted_lines:
        ln = raw_ln.split("#", 1)[0].strip()
        if ln.startswith("WAVE_FROM "):
            m_o4 = re.search(r"\boff4=(0x[0-9a-fA-F_]+|\d+)", ln)
            if m_o4:
                v4 = _parse_int_or_hex(m_o4.group(1))
                if v4 is not None and v4 > max_off4:
                    max_off4 = v4
            m_fo = re.search(r"\bflag_off=(0x[0-9a-fA-F_]+|\d+)", ln)
            if m_fo:
                vf = _parse_int_or_hex(m_fo.group(1))
                if vf is not None and vf > max_flag_off:
                    max_flag_off = vf
        elif ln.startswith("CBR ") and "wait=" in ln:
            m_w = re.search(r"\bwait=(0x[0-9a-fA-F_]+)", ln)
            if m_w:
                va_w = _parse_int_or_hex(m_w.group(1))
                if va_w is not None:
                    causal_addrs.append(va_w & va_mask)
        elif ln.startswith("ATOMIC ") and "signal=" in ln:
            va_s = _parse_va(ln)
            if va_s is not None:
                causal_addrs.append(va_s & va_mask)
        elif ln.startswith(("LD ", "ST ", "ATOMIC ")) and "signal=" not in ln and "mclass=symm_flag" in ln:
            va_n = _parse_va(ln)
            if va_n is not None:
                non_sig_flag_addrs.append(va_n & va_mask)
    if causal_addrs and non_sig_flag_addrs:
        c_lo = min(causal_addrs)
        c_hi = max(causal_addrs) + max_flag_off + 128
        n_lo = min(non_sig_flag_addrs)
        n_hi = max(non_sig_flag_addrs) + max_off4 + 128
        disjoint_ok = (n_hi <= c_lo) or (c_hi <= n_lo)
        checks["causal_flag_disjoint"] = disjoint_ok
        if not disjoint_ok:
            violations.append(
                f"non-signal symm_flag range [0x{n_lo:x},0x{n_hi:x}) overlaps causal sync flags [0x{c_lo:x},0x{c_hi:x})"
            )
    else:
        checks["causal_flag_disjoint"] = True

    # P0: REGION domain validity, alignment, and non-conflicting overlap check.
    parsed_regions: List[Tuple[int, int, str, int]] = []
    region_errors: List[str] = []
    for raw_ln in emitted_lines:
        ln = raw_ln.split("#", 1)[0].strip()
        if not ln.startswith("REGION "):
            continue
        toks = ln.split()
        base = _parse_int_or_hex(toks[1]) if len(toks) >= 2 else None
        size = _parse_int_or_hex(toks[2]) if len(toks) >= 3 else None
        dom = ""
        gpu = -1
        for kv in toks[3:]:
            if kv.startswith("domain="):
                dom = kv[7:].strip().lower()
            elif kv.startswith("gpu="):
                gv = _parse_int_or_hex(kv[4:])
                if gv is not None:
                    gpu = gv
        if base is None or size is None or size <= 0:
            region_errors.append(f"REGION invalid base/size: {ln}")
            continue
        if dom not in VALID_MEM_DOMAINS:
            region_errors.append(f"REGION invalid domain='{dom}': {ln}")
            continue
        if (base % 4096) != 0 or (size % 4096) != 0:
            warnings.append(f"REGION unaligned (<4 KiB): {ln}")
        end = base + size
        for p_base, p_end, p_dom, p_gpu in parsed_regions:
            same_gpu_scope = (gpu < 0 or p_gpu < 0 or gpu == p_gpu)
            if same_gpu_scope and base < p_end and p_base < end and p_dom != dom:
                region_errors.append(
                    f"REGION overlap domain conflict: [0x{base:x},0x{end:x}) domain={dom} "
                    f"vs [0x{p_base:x},0x{p_end:x}) domain={p_dom}"
                )
        parsed_regions.append((base, end, dom, gpu))
    checks["region_domain_consistency"] = (len(region_errors) == 0)
    violations.extend(region_errors)

    # P0: SDMA / SDMA_BCST explicit sdma_src check + RDMA vc=lat override warning.
    sdma_missing_src: List[str] = []
    atomic_violations: List[str] = []
    for raw_ln in emitted_lines:
        ln = raw_ln.split("#", 1)[0].strip()
        if not ln:
            continue
        toks = ln.split()
        head = toks[0]
        if head in ("SDMA", "SDMA_BCST"):
            src_val = _parse_int_or_hex(toks[1]) if len(toks) >= 2 else None
            if src_val is None or src_val == 0:
                sdma_missing_src.append(ln)
            # Check RDMA region vc alignment
            dst_idx = 2
            dst_val = _parse_int_or_hex(toks[dst_idx]) if len(toks) > dst_idx else None
            has_vc_lat = "vc=lat" in toks[3:]
            has_sig = any(t.startswith("signal=") for t in toks[3:])
            if dst_val is not None and has_vc_lat and not has_sig and parsed_regions:
                local_dst = dst_val & va_mask
                for p_base, p_end, p_dom, _p_gpu in parsed_regions:
                    if p_dom == "rdma" and p_base <= local_dst < p_end:
                        warnings.append(f"RDMA {head} overrides default vc=bulk with vc=lat: {ln}")
                        break
        elif head in ("ATOMIC", "SDMA_ATOMIC"):
            m_op = re.search(r"\bop=([a-zA-Z0-9_]+)", ln)
            m_dt = re.search(r"\bdtype=([a-zA-Z0-9_]+)", ln)
            if m_op or m_dt:
                a_op = m_op.group(1) if m_op else "add"
                a_dt = m_dt.group(1) if m_dt else "i32"
                res = atomic_if_supported(a_op, a_dt, arch=arch)
                atomic_checks.append(res)
                if not res["supported"]:
                    msg = f"unsupported IF atomic ({a_op}, {a_dt}) on {arch}: {res['reason']} (fallback={res['fallback']})"
                    atomic_violations.append(msg)
                    warnings.append(msg)
    checks["sdma_src_explicit"] = (len(sdma_missing_src) == 0)
    if sdma_missing_src:
        msg = f"{len(sdma_missing_src)} SDMA/SDMA_BCST instruction(s) missing non-zero sdma_src"
        violations.append(msg)
        warnings.append(msg)

    comm_ir_consumed = False
    if isinstance(comm_ir, dict):
        unresolved = comm_ir.get("unresolved_mem_ops") or []
        anns = comm_ir.get("annotations") or []
        checks["comm_ir_unresolved_zero"] = (len(unresolved) == 0)
        if unresolved:
            violations.append(f"comm_ir unresolved_mem_ops={len(unresolved)}")
        bad_ann = 0
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            addr_class = str(ann.get("addr_class") or "")
            if addr_class in ("peer", "sync_var", "unresolved"):
                if addr_class == "unresolved":
                    bad_ann += 1
                else:
                    buf = str(ann.get("buffer_id") or "")
                    if addr_class == "sync_var" and buf not in ("flag_region", "ring_buffer"):
                        # `quiet` (WAITCNT scoreboard drain) is tagged sync_var for the
                        # symmetric-heap write queue, not for a flag-region address.
                        if str(ann.get("primitive") or "").lower() != "quiet":
                            bad_ann += 1
                    if addr_class == "peer" and buf not in ("symmetric_heap", "ring_buffer", "flag_region"):
                        bad_ann += 1
            a_op = ann.get("atomic_op")
            a_dt = ann.get("atomic_dtype") or ann.get("dtype")
            if a_op and a_dt:
                res = atomic_if_supported(str(a_op), str(a_dt), arch=arch)
                atomic_checks.append(res)
                if not res["supported"]:
                    msg = f"comm_ir unsupported IF atomic ({a_op}, {a_dt}) on {arch}: {res['reason']}"
                    atomic_violations.append(msg)
                    warnings.append(msg)
        checks["comm_ir_addr_class"] = (bad_ann == 0)
        if bad_ann:
            violations.append(f"comm_ir addr_class/buffer_id mismatch={bad_ann}")
        comm_ir_consumed = True

    checks["atomic_if_supported"] = (len(atomic_violations) == 0)
    violations.extend(atomic_violations)

    if isinstance(template_policy, dict):
        tp_mode = str(template_policy.get("mode") or "")
        p_inst = int(template_policy.get("publish_inst_lines") or 0)
        g_inst = int(template_policy.get("gather_inst_lines") or 0)
        tp_gap = int(template_policy.get("gap_bytes") or 0)
        if tp_mode in ("real_only", "parametric_real_co"):
            tp_ok = (p_inst == 0 and g_inst == 0 and tp_gap == 0)
        elif tp_mode == "supplement":
            tp_ok = (p_inst > 0 and g_inst > 0 and tp_gap > 0)
        elif tp_mode == "template_only":
            tp_ok = (p_inst > 0 and g_inst > 0)
        else:
            tp_ok = False
        checks["template_policy_consistent"] = tp_ok
        if not tp_ok:
            violations.append(
                f"template_policy inconsistent: mode={tp_mode!r} publish_inst={p_inst} "
                f"gather_inst={g_inst} gap_bytes={tp_gap}"
            )

    if whole_binary and isinstance(signal_anchor, dict) and int(signal_anchor.get("anchor_idx") or 0) > 0:
        in_lead = False
        saw_real_inst = False
        found_pre_signal_real_inst = False
        saw_signal = False
        for raw_ln in emitted_lines:
            ln = raw_ln.strip()
            if ln.startswith("TEMPLATE comm_r0_lead"):
                in_lead = True
                continue
            if in_lead and ln == "ENDTEMPLATE":
                break
            if not in_lead or not ln or ln.startswith("#"):
                continue
            if "signal=1" in ln and ln.startswith("ATOMIC"):
                saw_signal = True
                found_pre_signal_real_inst = saw_real_inst
                break
            if not ln.startswith(("FENCE", "WAITCNT")):
                saw_real_inst = True
        causal_ok = (saw_signal and found_pre_signal_real_inst)
        checks["causal_signal_placement"] = causal_ok
        if not causal_ok:
            violations.append(
                f"causal_signal_placement failed: saw_signal={saw_signal} "
                f"found_pre_signal_real_inst={found_pre_signal_real_inst} "
                f"anchor_idx={signal_anchor.get('anchor_idx')}"
            )

    ok = all(checks.values())
    contract = BindingContract(
        ok=ok, strict=strict, checks=checks, violations=violations,
        comm_ir_consumed=comm_ir_consumed,
        warnings=warnings,
        atomic_checks=atomic_checks,
    )
    if strict and not ok:
        raise BindingContractError("; ".join(violations))
    return contract


def geometry_precedence() -> List[str]:
    """Expose the geometry precedence order for catalog/report consumers."""
    return list(GEOMETRY_PRECEDENCE)


# ---------------------------------------------------------------------------
# 4a. Safe AST-based grid launch expression evaluator (NO eval/exec)
# ---------------------------------------------------------------------------
def _cdiv_int(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"cdiv divisor must be positive, got {b}")
    if a <= 0:
        return 0
    return (a + b - 1) // b


def _as_strict_int(val: Any, context: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected integer for {context}, got {val!r}")
    return int(val)


def _lookup_var(vars_map: Dict[str, int], *names: str) -> int:
    for nm in names:
        if nm in vars_map:
            return _as_strict_int(vars_map[nm], f"var[{nm!r}]")
    raise ValueError(f"Missing required grid variable (tried {names})")


def _eval_scalar_ast(node: Any, vars_map: Dict[str, int]) -> int:
    """Safely evaluate a scalar integer AST node using only allowlisted ops."""
    if isinstance(node, bool):
        raise ValueError(f"Boolean not allowed in grid AST: {node!r}")
    if isinstance(node, int):
        return int(node)
    if isinstance(node, str):
        if node not in vars_map:
            raise ValueError(f"Unknown grid AST variable: {node!r}")
        return _as_strict_int(vars_map[node], f"var[{node!r}]")
    if not isinstance(node, dict):
        raise ValueError(f"Unsupported grid AST node type: {type(node).__name__}")

    op = str(node.get("op") or node.get("kind") or "").strip().lower()
    if op == "const":
        return _as_strict_int(node.get("value"), "const.value")
    if op == "var":
        name = str(node.get("name") or "").strip()
        if not name or name not in vars_map:
            raise ValueError(f"Unknown grid AST variable: {name!r}")
        return _as_strict_int(vars_map[name], f"var[{name!r}]")

    def _binary_or_args(min_args: int = 2) -> List[int]:
        if isinstance(node.get("args"), (list, tuple)):
            vals = [_eval_scalar_ast(a, vars_map) for a in node["args"]]
        elif "left" in node and "right" in node:
            vals = [_eval_scalar_ast(node["left"], vars_map), _eval_scalar_ast(node["right"], vars_map)]
        elif "a" in node and "b" in node:
            vals = [_eval_scalar_ast(node["a"], vars_map), _eval_scalar_ast(node["b"], vars_map)]
        else:
            raise ValueError(f"Grid AST op {op!r} missing operands ('args', 'left'/'right', or 'a'/'b')")
        if len(vals) < min_args:
            raise ValueError(f"Grid AST op {op!r} requires at least {min_args} operands, got {len(vals)}")
        return vals

    if op == "add":
        return sum(_binary_or_args(2))
    if op == "sub":
        vals = _binary_or_args(2)
        if len(vals) != 2:
            raise ValueError("Grid AST op 'sub' requires exactly 2 operands")
        return vals[0] - vals[1]
    if op == "mul":
        acc = 1
        for v in _binary_or_args(2):
            acc *= v
        return acc
    if op == "cdiv":
        vals = _binary_or_args(2)
        if len(vals) != 2:
            raise ValueError("Grid AST op 'cdiv' requires exactly 2 operands")
        return _cdiv_int(vals[0], vals[1])
    if op == "min":
        return min(_binary_or_args(1))
    if op == "max":
        return max(_binary_or_args(1))
    raise ValueError(f"Unsupported grid AST op: {op!r}")


def eval_grid_expr_ast(expr_ast: Dict[str, Any], vars_map: Dict[str, int]) -> Tuple[int, int, int]:
    """Safely evaluate a grid launch AST dict into `(grid_x, grid_y, grid_z)`.

    Strictly NO `eval()`/`exec()`. Supports:
      - `cdiv_1d`, `cdiv_2d`, `cdiv_3d`
      - `const` (scalar int or 1..3-element list/tuple)
      - `tuple` / `grid_3d` (`dims` or `x`/`y`/`z`)
      - Safe scalar arithmetic nodes: `add`, `sub`, `mul`, `cdiv`, `min`, `max`, `var`, `const`
    """
    if not isinstance(expr_ast, dict):
        raise ValueError(f"grid_expr_ast must be a dict, got {type(expr_ast).__name__}")
    if not isinstance(vars_map, dict):
        raise ValueError(f"vars_map must be a dict, got {type(vars_map).__name__}")

    kind = str(expr_ast.get("kind") or expr_ast.get("op") or "").strip().lower()

    if kind == "const":
        val = expr_ast.get("value")
        if isinstance(val, (list, tuple)):
            if not (1 <= len(val) <= 3):
                raise ValueError(f"const grid tuple must have 1..3 dims, got {len(val)}")
            dims = [_as_strict_int(v, "const.value[]") for v in val]
            while len(dims) < 3:
                dims.append(1)
            return (max(1, dims[0]), max(1, dims[1]), max(1, dims[2]))
        gx = _as_strict_int(val, "const.value")
        return (max(1, gx), 1, 1)

    if kind == "cdiv_1d":
        n_val = (
            _eval_scalar_ast(expr_ast["n"], vars_map) if "n" in expr_ast
            else (_eval_scalar_ast(expr_ast["m"], vars_map) if "m" in expr_ast
                  else _lookup_var(vars_map, "N", "n", "M", "m"))
        )
        tile_node = expr_ast.get("tile", expr_ast.get("tile_n", expr_ast.get("tile_m", expr_ast.get("block_size"))))
        if tile_node is None:
            raise ValueError("cdiv_1d requires 'tile' (or 'tile_n'/'tile_m'/'block_size')")
        tile_val = _eval_scalar_ast(tile_node, vars_map)
        return (max(1, _cdiv_int(n_val, tile_val)), 1, 1)

    if kind == "cdiv_2d":
        m_val = _eval_scalar_ast(expr_ast["m"], vars_map) if "m" in expr_ast else _lookup_var(vars_map, "M", "m")
        n_val = _eval_scalar_ast(expr_ast["n"], vars_map) if "n" in expr_ast else _lookup_var(vars_map, "N", "n")
        tm_node = expr_ast.get("tile_m", expr_ast.get("block_m"))
        tn_node = expr_ast.get("tile_n", expr_ast.get("block_n"))
        if tm_node is None or tn_node is None:
            raise ValueError("cdiv_2d requires 'tile_m' and 'tile_n'")
        tm_val = _eval_scalar_ast(tm_node, vars_map)
        tn_val = _eval_scalar_ast(tn_node, vars_map)
        gz = _eval_scalar_ast(expr_ast["split_k"], vars_map) if "split_k" in expr_ast else (
            int(vars_map["split_k"]) if "split_k" in vars_map else 1
        )
        return (max(1, _cdiv_int(m_val, tm_val)), max(1, _cdiv_int(n_val, tn_val)), max(1, gz))

    if kind == "cdiv_3d":
        m_val = _eval_scalar_ast(expr_ast["m"], vars_map) if "m" in expr_ast else _lookup_var(vars_map, "M", "m")
        n_val = _eval_scalar_ast(expr_ast["n"], vars_map) if "n" in expr_ast else _lookup_var(vars_map, "N", "n")
        k_val = _eval_scalar_ast(expr_ast["k"], vars_map) if "k" in expr_ast else _lookup_var(vars_map, "K", "k", "B", "batch")
        tm_node = expr_ast.get("tile_m", expr_ast.get("block_m"))
        tn_node = expr_ast.get("tile_n", expr_ast.get("block_n"))
        tk_node = expr_ast.get("tile_k", expr_ast.get("block_k"))
        if tm_node is None or tn_node is None or tk_node is None:
            raise ValueError("cdiv_3d requires 'tile_m', 'tile_n', and 'tile_k'")
        tm_val = _eval_scalar_ast(tm_node, vars_map)
        tn_val = _eval_scalar_ast(tn_node, vars_map)
        tk_val = _eval_scalar_ast(tk_node, vars_map)
        return (
            max(1, _cdiv_int(m_val, tm_val)),
            max(1, _cdiv_int(n_val, tn_val)),
            max(1, _cdiv_int(k_val, tk_val)),
        )

    if kind in ("tuple", "grid_3d"):
        if isinstance(expr_ast.get("dims"), (list, tuple)):
            raw_dims = list(expr_ast["dims"])
            if not (1 <= len(raw_dims) <= 3):
                raise ValueError(f"{kind} dims must have 1..3 entries, got {len(raw_dims)}")
            vals = [_eval_scalar_ast(d, vars_map) for d in raw_dims]
            while len(vals) < 3:
                vals.append(1)
            return (max(1, vals[0]), max(1, vals[1]), max(1, vals[2]))
        gx = _eval_scalar_ast(expr_ast["x"], vars_map) if "x" in expr_ast else 1
        gy = _eval_scalar_ast(expr_ast["y"], vars_map) if "y" in expr_ast else 1
        gz = _eval_scalar_ast(expr_ast["z"], vars_map) if "z" in expr_ast else 1
        return (max(1, gx), max(1, gy), max(1, gz))

    # Fallback: treat as safe scalar expression mapped to (val, 1, 1).
    return (max(1, _eval_scalar_ast(expr_ast, vars_map)), 1, 1)


# ---------------------------------------------------------------------------
# 4b. Shared XCD->IOD affinity ordering & standardized comm HTR contract gate
# ---------------------------------------------------------------------------
def _xgmi_port_iod(local_gpu: int, peer_gpu: int, n_iods: int = 4) -> int:
    """Map an xGMI link `(local_gpu -> peer_gpu)` to its egress IOD (matches `hsim_model.h`)."""
    if n_iods <= 1 or peer_gpu == local_gpu:
        return 0
    pidx = (peer_gpu - 1) if peer_gpu > local_gpu else peer_gpu
    return (pidx // 2) % int(n_iods)


def _iod_hop_dist(src_iod: int, dst_iod: int, n_iods: int = 4) -> int:
    """Unified IOD hop distance matching `hsim_model.h iod_hop_dist_n` (2x2 Manhattan for 4 IODs)."""
    if src_iod == dst_iod or n_iods <= 1:
        return 0
    if n_iods == 4:
        return (1 if (src_iod & 1) != (dst_iod & 1) else 0) + (
            1 if ((src_iod >> 1) & 1) != ((dst_iod >> 1) & 1) else 0
        )
    diff = abs(src_iod - dst_iod)
    return min(diff, int(n_iods) - diff)


def order_peers_by_xcd_affinity(
    rank_r: int,
    num_gpus: int,
    src_iod: int = 0,
    n_iods: int = 4,
) -> List[int]:
    """Order peer GPUs so local-IOD direct xGMI peers come first, then nearest IOD hops."""
    peers = [p for p in range(num_gpus) if p != rank_r]

    def _key(peer: int) -> Tuple[int, int, int]:
        egress_iod = _xgmi_port_iod(rank_r, peer, n_iods)
        hops = _iod_hop_dist(src_iod, egress_iod, n_iods)
        return (hops, egress_iod, peer)

    return sorted(peers, key=_key)


def audit_comm_htr_contract(
    emitted_lines: Sequence[str],
    *,
    va_bind: Optional[Dict[str, Any]] = None,
    comm_ir: Optional[Dict[str, Any]] = None,
    dropped_branch_ops: int = 0,
    replaced_spin_cbrs: int = 0,
    template_policy: Optional[Dict[str, Any]] = None,
    whole_binary: bool = False,
    signal_anchor: Optional[Dict[str, Any]] = None,
    strict: bool = False,
    arch: str = "gfx942",
) -> BindingContract:
    """Standardized contract audit gate shared across all communication HTR frontends."""
    return validate_binding_contract(
        emitted_lines,
        va_bind=va_bind,
        comm_ir=comm_ir,
        dropped_branch_ops=dropped_branch_ops,
        replaced_spin_cbrs=replaced_spin_cbrs,
        strict=strict,
        template_policy=template_policy,
        whole_binary=whole_binary,
        signal_anchor=signal_anchor,
        arch=arch,
    )


# ---------------------------------------------------------------------------
# Template scaffold gap policy (data plane dedup driven by comm_ir facts)
# ---------------------------------------------------------------------------
def resolve_template_payload_policy(
    *,
    comm_ir: Optional[Dict[str, Any]] = None,
    payload_bytes_per_rank: int = 65536,
    num_peers: int = 7,
    grid_ctas_per_rank: int = 1,
    sample_ctas_per_rank: int = 0,
    waves_per_cta: int = 1,
    legacy_inst_lines: int = 1,
    legacy_repeat: int = 1,
    line_bytes: int = 128,
    policy: str = "comm_ir_gap",
    ops: Optional[Sequence[Dict[str, Any]]] = None,
    default_loop_iters: int = 1,
    uniformized_barrier_cbrs: Optional[Iterable[int]] = None,
    wait_op_indices: Optional[Iterable[int]] = None,
    mem_attribution: Optional[Dict[int, Any]] = None,
) -> Dict[str, Any]:
    """Decide how much of the template publish/gather scaffold is still needed.

    Modes:
      - `parametric_real_co`: unit-consistent dynamic estimation (loop_mult * ctas * waves)
        parameterizes the real `.co` peer LD/ST ops in-place with 0 external scaffold bytes.
      - `real_only`     : (comm_ir_gap) real peer bytes >= payload -> no publish/gather lines inserted.
      - `supplement`    : (comm_ir_gap) 0 < real < payload -> insert only the gap lines (legacy basis).
      - `template_only` : no usable peer facts (or legacy policy) -> full legacy scaffold.
    """
    line = max(1, int(line_bytes))
    payload = max(line, int(payload_bytes_per_rank))
    peers = max(1, int(num_peers))
    ctas = max(1, int(grid_ctas_per_rank))
    sample_ctas = max(1, int(sample_ctas_per_rank)) if int(sample_ctas_per_rank or 0) > 0 else ctas
    waves = max(1, int(waves_per_cta))
    req = str(policy or "comm_ir_gap").lower().strip()

    val = comm_ir.get("validation") if isinstance(comm_ir, dict) else None
    prim = (comm_ir.get("primitive_counts") if isinstance(comm_ir, dict) else None) or {}
    has_ir = isinstance(val, dict) and bool(val)
    real_bytes = max(0, int(val.get("peer_bytes_per_wave") or 0)) if has_ir else 0
    real_ops = max(0, int(val.get("peer_mem_ops_per_wave") or 0)) if has_ir else 0
    real_signals = (
        max(0, int(prim.get("put_signal") or 0)) + max(0, int(prim.get("atomic_ret") or 0))
        if isinstance(prim, dict)
        else 0
    )
    real_wait_until = max(0, int(prim.get("wait_until") or 0)) if isinstance(prim, dict) else 0
    has_real_comm = has_ir and (real_bytes > 0 or real_ops > 0 or real_signals > 0)

    if req == "parametric_real_co":
        cfg_branch_aware = False
        cfg_reach_ratio = 1.0
        if ops is not None:
            dyn = estimate_dynamic_peer_bytes_per_wave(
                ops,
                line_bytes=line,
                uniformized_barrier_cbrs=uniformized_barrier_cbrs,
                wait_op_indices=wait_op_indices,
                num_samples=sample_ctas,
                mem_attribution=mem_attribution,
            )
            dyn_ops = int(dyn["static_peer_data_ops"])
            dyn_bytes_per_wave = int(dyn["dynamic_peer_data_bytes_per_wave"])
            avg_loop_mult = float(dyn["avg_loop_mult"])
            cfg_branch_aware = bool(dyn.get("cfg_branch_aware", False))
            cfg_reach_ratio = float(dyn.get("cfg_reach_ratio", avg_loop_mult))
        elif has_real_comm:
            dyn_ops = int(real_ops)
            lm = max(1, int(default_loop_iters))
            dyn_bytes_per_wave = int(real_bytes) * lm
            avg_loop_mult = float(lm)
        else:
            dyn_ops = 0
            dyn_bytes_per_wave = 0
            avg_loop_mult = 1.0

        real_dynamic_per_rank = int(dyn_bytes_per_wave) * ctas * waves
        if dyn_ops > 0 and real_dynamic_per_rank > 0:
            peer_scale_factor = float(payload) / float(real_dynamic_per_rank)
            # One-step integer cache-line quantization refinement: accounts for `max(1, round(nlines * scale))`
            # and `LOOP` cap-32 chunking across the exact simulated `sample_ctas` seeds so wire conservation stays near 1.00.
            if ops is not None and peer_scale_factor > 0.0:
                q_dyn = estimate_dynamic_peer_bytes_per_wave(
                    ops,
                    line_bytes=line,
                    uniformized_barrier_cbrs=uniformized_barrier_cbrs,
                    wait_op_indices=wait_op_indices,
                    num_samples=sample_ctas,
                    mem_attribution=mem_attribution,
                    peer_scale_quant=peer_scale_factor,
                )
                q_per_rank = int(q_dyn.get("dynamic_peer_data_bytes_per_wave") or 0) * ctas * waves
                if q_per_rank > 0 and abs(float(q_per_rank) / float(payload) - 1.0) > 0.02:
                    cand_scale = peer_scale_factor * (float(payload) / float(q_per_rank))
                    q2_dyn = estimate_dynamic_peer_bytes_per_wave(
                        ops,
                        line_bytes=line,
                        uniformized_barrier_cbrs=uniformized_barrier_cbrs,
                        wait_op_indices=wait_op_indices,
                        num_samples=sample_ctas,
                        mem_attribution=mem_attribution,
                        peer_scale_quant=cand_scale,
                    )
                    q2_per_rank = int(q2_dyn.get("dynamic_peer_data_bytes_per_wave") or 0) * ctas * waves
                    if q2_per_rank > 0 and abs(float(q2_per_rank) - float(payload)) < abs(float(q_per_rank) - float(payload)):
                        peer_scale_factor = cand_scale
            unit_note = (
                f"UNIT CONSISTENT (CFG branch-aware={cfg_branch_aware}, reach={cfg_reach_ratio:.3f}): "
                f"real_dynamic_peer_bytes_per_rank={real_dynamic_per_rank}B "
                f"(dynamic_peer_bytes_per_wave={dyn_bytes_per_wave}B x ctas={ctas} x waves={waves}, "
                f"avg_loop_mult={avg_loop_mult:.3f}) matched against target_bytes={payload}B via in-place "
                f"peer_scale_factor={peer_scale_factor:.4f} on real .co peer LD/ST ops (0 external scaffold bytes)."
            )
            return {
                "schema": "hsim.template_payload_policy.v1",
                "policy": req,
                "mode": "parametric_real_co",
                "reason": "real_co_peer_ops_parameterized_to_payload",
                "payload_bytes_per_rank": int(payload),
                "target_bytes": int(payload),
                "real_peer_bytes": int(real_bytes),
                "real_peer_ops": int(dyn_ops),
                "real_dynamic_peer_bytes_per_rank": int(real_dynamic_per_rank),
                "dynamic_peer_bytes_per_wave": int(dyn_bytes_per_wave),
                "peer_scale_factor": round(peer_scale_factor, 6),
                "avg_loop_mult": round(avg_loop_mult, 4),
                "cfg_branch_aware": bool(cfg_branch_aware),
                "cfg_reach_ratio": round(cfg_reach_ratio, 4),
                "scale_clamped_floor": bool(peer_scale_factor < 1.0),
                "real_signal_ops": int(real_signals),
                "real_wait_until_ops": int(real_wait_until),
                "gap_bytes": 0,
                "gap_lines_total": 0,
                "grid_ctas_per_rank": int(ctas),
                "waves_per_cta": int(waves),
                "num_peers": int(peers),
                "line_bytes": int(line),
                "publish_inst_lines": 0,
                "publish_repeat": 0,
                "gather_inst_lines": 0,
                "gather_repeat": 0,
                "template_data_bytes_estimate": 0,
                "template_signal_ops_per_lead": int(peers),
                "signal_gap_ops_per_lead": int(peers),
                "signal_dedup": "pending_anchor_binding",
                "signal_note": (
                    "real .co flag ATOMIC targets its own kernarg-derived VA; barrier signal placement "
                    "is resolved by CFG dominator analysis before wait_op_indices."
                ),
                "real_bytes_basis": "dynamic_per_rank_ops_x_ctas_x_waves",
                "basis_mismatch": False,
                "unit_note": unit_note,
                "notes": [
                    "real .co peer LD/ST ops parameterized in-place to match payload_bytes_per_rank; "
                    "0 external publish/gather scaffold lines emitted"
                ],
            }
        # No real peer data ops in .co (synthetic fallback or metadata-only kernel)
        pub_inst = max(1, int(legacy_inst_lines))
        pub_rep = max(1, int(legacy_repeat))
        inserted_bytes = (pub_inst * pub_rep * ctas * peers + pub_inst * pub_rep * ctas * waves * peers) * line
        return {
            "schema": "hsim.template_payload_policy.v1",
            "policy": req,
            "mode": "template_only",
            "reason": "no_real_co_peer_data_ops",
            "payload_bytes_per_rank": int(payload),
            "target_bytes": int(payload),
            "real_peer_bytes": int(real_bytes),
            "real_peer_ops": 0,
            "real_dynamic_peer_bytes_per_rank": 0,
            "dynamic_peer_bytes_per_wave": 0,
            "peer_scale_factor": 1.0,
            "avg_loop_mult": 1.0,
            "scale_clamped_floor": False,
            "real_signal_ops": int(real_signals),
            "real_wait_until_ops": int(real_wait_until),
            "gap_bytes": int(payload),
            "gap_lines_total": int(math.ceil(float(payload) / float(line))),
            "grid_ctas_per_rank": int(ctas),
            "waves_per_cta": int(waves),
            "num_peers": int(peers),
            "line_bytes": int(line),
            "publish_inst_lines": int(pub_inst),
            "publish_repeat": int(pub_rep),
            "gather_inst_lines": int(pub_inst),
            "gather_repeat": int(pub_rep),
            "template_data_bytes_estimate": int(inserted_bytes),
            "template_signal_ops_per_lead": int(peers),
            "signal_gap_ops_per_lead": int(peers),
            "signal_dedup": "not_applied_no_real_signal",
            "signal_note": "no real .co peer data ops present; full publish/gather scaffold emitted",
            "real_bytes_basis": "none_template_only",
            "basis_mismatch": False,
            "unit_note": "no real .co peer data ops; template-only payload budget emitted.",
            "notes": ["no real .co peer LD/ST ops found; falling back to template_only scaffold"],
        }

    notes: List[str] = []
    reason = ""
    if req == "legacy":
        mode = "template_only"
        reason = "legacy_policy_requested"
    elif not has_real_comm:
        mode = "template_only"
        reason = "no_comm_ir_peer_facts"
    elif real_bytes >= payload:
        mode = "real_only"
        reason = "real_peer_bytes_ge_payload"
    else:
        mode = "supplement"
        reason = "real_peer_bytes_lt_payload"

    gap_bytes = max(0, payload - real_bytes) if has_real_comm else payload
    pub_inst, pub_rep = 0, 0
    gat_inst, gat_rep = 0, 0
    gap_lines_total = 0
    inserted_bytes = 0

    if mode == "template_only":
        pub_inst = max(1, int(legacy_inst_lines))
        pub_rep = max(1, int(legacy_repeat))
        gat_inst = pub_inst
        gat_rep = pub_rep
        inserted_bytes = (pub_inst * pub_rep * ctas * peers + gat_inst * gat_rep * ctas * waves * peers) * line
        notes.append(
            "full legacy publish+gather scaffold retained (payload lines per WG-wave per peer, LOOP repeat for >32)"
        )
    elif mode == "real_only":
        notes.append(
            "real .co peer data volume already covers the payload budget; template publish/gather data lines removed"
        )
    else:  # supplement
        gap_lines_total = int(math.ceil(float(gap_bytes) / float(line)))
        total_weight = max(1, ctas * peers + ctas * waves * peers)
        per_inst_total = max(1, int(math.ceil(float(gap_lines_total) / float(total_weight))))
        pub_inst = min(32, per_inst_total)
        pub_rep = max(1, int(math.ceil(float(per_inst_total) / float(pub_inst))))
        gat_inst = pub_inst
        gat_rep = pub_rep
        inserted_bytes = per_inst_total * (ctas * peers + ctas * waves * peers) * line
        notes.append(
            "only the payload gap is inserted; gap lines distributed over lead-publish (ctas*peers) "
            "and wave-gather (ctas*waves*peers) instances"
        )

    if has_real_comm and mode != "real_only":
        notes.append(
            "real peer bytes are taken from comm_ir.validation.peer_bytes_per_wave (decoded ops, both directions)"
        )

    return {
        "schema": "hsim.template_payload_policy.v1",
        "policy": req,
        "mode": mode,
        "reason": reason,
        "payload_bytes_per_rank": int(payload),
        "target_bytes": int(payload),
        "real_peer_bytes": int(real_bytes),
        "real_peer_ops": int(real_ops),
        "real_signal_ops": int(real_signals),
        "real_wait_until_ops": int(real_wait_until),
        "gap_bytes": int(gap_bytes),
        "gap_lines_total": int(gap_lines_total),
        "grid_ctas_per_rank": int(ctas),
        "waves_per_cta": int(waves),
        "num_peers": int(peers),
        "line_bytes": int(line),
        "publish_inst_lines": int(pub_inst),
        "publish_repeat": int(pub_rep),
        "gather_inst_lines": int(gat_inst),
        "gather_repeat": int(gat_rep),
        "template_data_bytes_estimate": int(inserted_bytes),
        "template_signal_ops_per_lead": int(peers),
        "signal_gap_ops_per_lead": int(peers),
        "signal_dedup": "not_applied_flag_va_unmapped",
        "signal_note": (
            "real .co flag ATOMIC targets its own kernarg-derived VA, not template flag_self_va; "
            "template per-peer signal is kept so replaced wait CBRs are satisfiable, and the "
            "duplicate signal count is reported here instead of silently dropped"
        ),
        "real_bytes_basis": "comm_ir.validation.peer_bytes_per_wave",
        "basis_mismatch": True,
        "unit_note": (
            "BASIS MISMATCH: real_peer_bytes is comm_ir.validation.peer_bytes_per_wave = sum over STATIC decoded "
            "peer instructions of nlines*128 (128B lines per static instruction, not multiplied by loop trip count, "
            "CTA count, or active wave lanes), whereas target_bytes/payload_bytes_per_rank is the per-rank message "
            "byte budget. gap_bytes is a budget-balancing proxy, not exact byte conservation. "
            "template_data_bytes_estimate = inserted lines * (ctas*peers + ctas*waves*peers) * line_bytes, which "
            "likewise does not include per-rank CTA multiplicity normalization of real_peer_bytes."
        ),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 6. G3 Sensitivity Envelope (disclosure-bounded or C++ lockstep sweep)
# ---------------------------------------------------------------------------
def build_g3_sensitivity_envelope(
    disclosures: Optional[Dict[str, Any]],
    *,
    nominal_latency_ms: float = 0.0,
    comm_fraction: float = 0.25,
    sweep_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an honest `[lower, nominal, upper]` G3 sensitivity envelope for missing-HW unknowns."""
    entries = list((disclosures or {}).get("entries") or []) if isinstance(disclosures, dict) else []
    codes = [str(e.get("code") or "") for e in entries if isinstance(e, dict)]
    cf = max(0.05, min(0.8, float(comm_fraction or 0.25)))
    sw = dict(sweep_results or {})
    nom_us = float(sw.get("nominal_us") or 0.0)

    axes: List[Dict[str, Any]] = []

    def _pct(val_us: float) -> float:
        return round(100.0 * (float(val_us) - nom_us) / max(1e-9, nom_us), 2)

    va_triggers = [
        c for c in codes
        if any(t in c for t in ("canonical_flat_va", "compute_srd_va_anchor", "no_dynamic_va_trace"))
    ]
    if va_triggers or ("flush_l2_true_us" in sw and nom_us > 0.0):
        if "flush_l2_true_us" in sw and nom_us > 0.0:
            d_hi = max(0.0, _pct(float(sw["flush_l2_true_us"])))
            axes.append({
                "axis": "va_l2_residency",
                "trigger_codes": va_triggers[:4],
                "method": "cpp_lockstep_sweep",
                "lower_delta_pct": 0.0,
                "upper_delta_pct": d_hi,
                "detail": f"C++ flush_l2=True vs canonical warm L2: +{d_hi}%",
            })
        else:
            axes.append({
                "axis": "va_l2_residency",
                "trigger_codes": va_triggers[:4],
                "method": "disclosure_bounded_analytic",
                "lower_delta_pct": -3.0,
                "upper_delta_pct": 12.0,
                "detail": "canonical flat VA / SRD anchor heuristic may overestimate L2/MALL residency",
            })

    skew_triggers = [
        c for c in codes
        if any(t in c for t in ("lockstep_cta_loop_and_skew_model", "peer_binding_uniform"))
    ]
    if skew_triggers or ("skew_low_us" in sw and "skew_high_us" in sw and nom_us > 0.0):
        if "skew_low_us" in sw and "skew_high_us" in sw and nom_us > 0.0:
            d_lo = min(0.0, _pct(float(sw["skew_low_us"])))
            d_hi = max(0.0, _pct(float(sw["skew_high_us"])))
            axes.append({
                "axis": "routing_skew",
                "trigger_codes": skew_triggers[:4],
                "method": "cpp_lockstep_sweep",
                "lower_delta_pct": d_lo,
                "upper_delta_pct": d_hi,
                "detail": f"C++ skew sweep vs nominal: [{d_lo}%, +{d_hi}%]",
            })
        else:
            axes.append({
                "axis": "routing_skew",
                "trigger_codes": skew_triggers[:4],
                "method": "disclosure_bounded_analytic",
                "lower_delta_pct": round(-18.0 * cf, 2),
                "upper_delta_pct": round(30.0 * cf, 2),
                "detail": f"analytic routing-skew sensitivity scaled by comm_fraction={cf:.2f}",
            })

    backend_triggers = [
        c for c in codes
        if any(t in c for t in ("runtime_determined", "flydsl_persistent_split", "internode_co_missing"))
        or (
            "template_scaffold" in c
            and any(
                e.get("code") == c and str(e.get("kind") or "") == "fallback"
                for e in entries if isinstance(e, dict)
            )
        )
    ]
    if backend_triggers or ("alt_backend_us" in sw and nom_us > 0.0):
        if "alt_backend_us" in sw and nom_us > 0.0:
            d_alt = _pct(float(sw["alt_backend_us"]))
            axes.append({
                "axis": "comm_backend_choice",
                "trigger_codes": backend_triggers[:4],
                "method": "cpp_lockstep_sweep",
                "lower_delta_pct": min(0.0, d_alt),
                "upper_delta_pct": max(0.0, d_alt),
                "detail": f"C++ alternate comm backend delta: {d_alt:+.2f}%",
            })
        else:
            axes.append({
                "axis": "comm_backend_choice",
                "trigger_codes": backend_triggers[:4],
                "method": "disclosure_bounded_analytic",
                "lower_delta_pct": round(-20.0 * cf, 2),
                "upper_delta_pct": round(25.0 * cf, 2),
                "detail": f"backend/persistent-overlap/internode uncertainty scaled by comm_fraction={cf:.2f}",
            })

    geom_triggers = [
        c for c in codes
        if any(t in c for t in ("launch_geometry", "rule_spec_dag_fallback"))
    ]
    if geom_triggers or ("cta_low_us" in sw and "cta_high_us" in sw and nom_us > 0.0):
        if "cta_low_us" in sw and "cta_high_us" in sw and nom_us > 0.0:
            d_lo = min(0.0, _pct(float(sw["cta_low_us"])))
            d_hi = max(0.0, _pct(float(sw["cta_high_us"])))
            axes.append({
                "axis": "launch_geometry_cta",
                "trigger_codes": geom_triggers[:4],
                "method": "cpp_lockstep_sweep",
                "lower_delta_pct": d_lo,
                "upper_delta_pct": d_hi,
                "detail": f"C++ CTA geometry sweep: [{d_lo}%, +{d_hi}%]",
            })
        else:
            axes.append({
                "axis": "launch_geometry_cta",
                "trigger_codes": geom_triggers[:4],
                "method": "disclosure_bounded_analytic",
                "lower_delta_pct": -6.0,
                "upper_delta_pct": 10.0,
                "detail": "launch geometry / rule-spec DAG fallback uncertainty",
            })

    rss_lower_pct = -round(math.sqrt(sum(min(0.0, float(a["lower_delta_pct"])) ** 2 for a in axes)), 2) if axes else 0.0
    rss_upper_pct = round(math.sqrt(sum(max(0.0, float(a["upper_delta_pct"])) ** 2 for a in axes)), 2) if axes else 0.0
    worst_lower_pct = round(sum(min(0.0, float(a["lower_delta_pct"])) for a in axes), 2)
    worst_upper_pct = round(sum(max(0.0, float(a["upper_delta_pct"])) for a in axes), 2)

    nom_ms = float(nominal_latency_ms or 0.0)
    interval_ms = (
        {
            "lower": round(nom_ms * (1.0 + rss_lower_pct / 100.0), 4),
            "nominal": round(nom_ms, 4),
            "upper": round(nom_ms * (1.0 + rss_upper_pct / 100.0), 4),
        }
        if nom_ms > 0.0
        else None
    )

    return {
        "schema": "hsim.g3_sensitivity_envelope.v1",
        "status": "uncalibrated_g3_sensitivity_envelope",
        "basis": "cpp_lockstep_sweep" if any(a["method"] == "cpp_lockstep_sweep" for a in axes) else "disclosure_bounded_analytic",
        "active_axes_count": len(axes),
        "axes": axes,
        "rss_delta_pct": {"lower": rss_lower_pct, "upper": rss_upper_pct},
        "worst_case_delta_pct": {"lower": worst_lower_pct, "upper": worst_upper_pct},
        "interval_ms": interval_ms,
        "honesty_note": (
            "Sensitivity bounds reflect missing real-hardware G3 unknowns "
            "(VA/L2, routing skew, backend/CTA); NOT calibrated against real GPU measurements."
        ),
    }
