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
    wait_source: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["spin_cbrs"] = {str(k): v for k, v in self.spin_cbrs.items()}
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
    """Resolve (ctas, waves, loop_iters) from real `.co` compile attrs or tuning rows.

    Tuning rows may carry `gpu_arch` / `arch` plus `block_num` / `ctas` and
    `warp_num_per_block` / `waves_per_cta`. Rows whose `gpu_arch` differs from
    `arch` are marked `extrapolated_arch_tuning`, never `exact_arch_tuning`.
    """
    cm = co_meta or {}
    tgt_arch = str(arch or "").lower().strip()
    c_arch = str(cm.get("arch") or cm.get("elf_arch") or "").lower().strip()
    wg = list(cm.get("reqd_workgroup_size") or [])
    waves = int(cm.get("waves_per_block") or 0)
    if (c_arch and c_arch == tgt_arch) and (waves > 0 or (wg and wg[0] > 0)):
        return LaunchGeometry(
            ctas_per_gpu=max(1, int(wg[0]) if wg else fallback_ctas),
            waves_per_cta=max(1, waves or fallback_waves),
            loop_iters=max(1, int(cm.get("loop_iters") or fallback_loop_iters)),
            provenance="exact_arch_co",
            source_detail=f"co_compile_attr(arch={c_arch}, waves_per_block={waves}, reqd_wg={wg})",
            arch=tgt_arch, backend=backend, dtype=dtype,
        )

    exact: List[Dict[str, Any]] = []
    extrap: List[Dict[str, Any]] = []
    for row in tuning_rows:
        if not isinstance(row, dict):
            continue
        r_arch = str(row.get("gpu_arch") or row.get("arch") or "").lower().strip()
        if not r_arch:
            extrap.append(row)
        elif r_arch == tgt_arch:
            exact.append(row)
        else:
            extrap.append(row)
    for rows, prov in ((exact, "exact_arch_tuning"), (extrap, "extrapolated_arch_tuning")):
        if not rows:
            continue
        best = max(rows, key=lambda r: int(r.get("block_num") or r.get("ctas") or 0))
        return LaunchGeometry(
            ctas_per_gpu=max(1, int(best.get("block_num") or best.get("ctas") or fallback_ctas)),
            waves_per_cta=max(1, int(best.get("warp_num_per_block") or best.get("waves_per_cta") or fallback_waves)),
            loop_iters=fallback_loop_iters,
            provenance=prov,
            source_detail=f"tuning_row(arch={best.get('gpu_arch') or best.get('arch') or 'unknown'})",
            arch=tgt_arch, backend=backend, dtype=dtype,
        )
    return LaunchGeometry(
        ctas_per_gpu=fallback_ctas, waves_per_cta=fallback_waves,
        loop_iters=fallback_loop_iters, provenance="model_default",
        source_detail="no_arch_matched_co_or_tuning",
        arch=tgt_arch, backend=backend, dtype=dtype,
    )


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


def validate_binding_contract(
    emitted_lines: Sequence[str],
    *,
    va_bind: Optional[Dict[str, Any]] = None,
    comm_ir: Optional[Dict[str, Any]] = None,
    dropped_branch_ops: int = 0,
    replaced_spin_cbrs: int = 0,
    strict: bool = False,
    template_policy: Optional[Dict[str, Any]] = None,
) -> BindingContract:
    """Validate reconstructed HTR against VA / optional `comm_ir` / conservation contracts.

    `comm_ir` is optional so legacy callers keep working; when supplied, its
    `annotations` (`addr_class`, `buffer_id`, `unresolved_mem_ops`) gate binding.
    In strict mode any violation raises `BindingContractError` before HTR emission.
    """
    checks: Dict[str, bool] = {}
    violations: List[str] = []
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
            if addr_class not in ("peer", "sync_var", "unresolved"):
                continue
            if addr_class == "unresolved":
                bad_ann += 1
                continue
            buf = str(ann.get("buffer_id") or "")
            if addr_class == "sync_var" and buf not in ("flag_region", "ring_buffer"):
                # `quiet` (WAITCNT scoreboard drain) is tagged sync_var for the
                # symmetric-heap write queue, not for a flag-region address.
                if str(ann.get("primitive") or "").lower() != "quiet":
                    bad_ann += 1
            if addr_class == "peer" and buf not in ("symmetric_heap", "ring_buffer", "flag_region"):
                bad_ann += 1
        checks["comm_ir_addr_class"] = (bad_ann == 0)
        if bad_ann:
            violations.append(f"comm_ir addr_class/buffer_id mismatch={bad_ann}")
        comm_ir_consumed = True

    if isinstance(template_policy, dict):
        tp_mode = str(template_policy.get("mode") or "")
        p_inst = int(template_policy.get("publish_inst_lines") or 0)
        g_inst = int(template_policy.get("gather_inst_lines") or 0)
        tp_gap = int(template_policy.get("gap_bytes") or 0)
        if tp_mode == "real_only":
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

    ok = all(checks.values())
    contract = BindingContract(
        ok=ok, strict=strict, checks=checks, violations=violations,
        comm_ir_consumed=comm_ir_consumed,
    )
    if strict and not ok:
        raise BindingContractError("; ".join(violations))
    return contract


def geometry_precedence() -> List[str]:
    """Expose the geometry precedence order for catalog/report consumers."""
    return list(GEOMETRY_PRECEDENCE)


# ---------------------------------------------------------------------------
# Template scaffold gap policy (data plane dedup driven by comm_ir facts)
# ---------------------------------------------------------------------------
def resolve_template_payload_policy(
    *,
    comm_ir: Optional[Dict[str, Any]] = None,
    payload_bytes_per_rank: int = 65536,
    num_peers: int = 7,
    grid_ctas_per_rank: int = 1,
    waves_per_cta: int = 1,
    legacy_inst_lines: int = 1,
    legacy_repeat: int = 1,
    line_bytes: int = 128,
    policy: str = "comm_ir_gap",
) -> Dict[str, Any]:
    """Decide how much of the template publish/gather scaffold is still needed.

    The template scaffold (publish ST -> FENCE -> ATOMIC signal -> wait -> gather LD)
    always existed on top of the real `.co` body. When the real binary already moves
    peer data itself (fact from `comm_ir.validation`), inserting the full scaffold
    double-counts peer traffic. This policy compares the decoded real peer volume with
    the payload budget and emits only the *gap*:

      - `real_only`     : real peer bytes >= payload -> no publish/gather lines inserted
      - `supplement`    : 0 < real < payload -> insert only the gap lines
      - `template_only` : no usable `comm_ir` facts (or legacy policy) -> full legacy scaffold

    Signal (`ATOMIC signal=1`) is *not* deduplicated yet: the real `.co` writes its flag
    at its own kernarg-derived VA while the template wait reads `flag_self_va`, so real
    signals cannot be proven to satisfy the template wait. The gap is reported instead of
    silently dropped. Every unit and heuristic is recorded in the returned dict.
    """
    line = max(1, int(line_bytes))
    payload = max(line, int(payload_bytes_per_rank))
    peers = max(1, int(num_peers))
    ctas = max(1, int(grid_ctas_per_rank))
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
