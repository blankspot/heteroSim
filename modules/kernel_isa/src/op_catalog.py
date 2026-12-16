"""
modules/kernel_isa/src/op_catalog.py — Operator supply-chain catalog & backend dispatcher.

Models how an operator reaches AMD hardware in a real SGLang/vLLM ROCm stack:

  1. SGLang-ATOM plugin architecture
     ATOM is the ROCm native acceleration layer.  Frameworks call registered ATOM backend
     paths (aiter / mori / rccl / optimized HIP / Triton) instead of calling AITER directly.
     When AITER has no matching precision/variant, ATOM dispatches another optimized HIP
     or Triton kernel.
  2. TileLang custom kernels
     DSL-generated HIP kernels tuned for AMD Wave64 + LDS layout, filling gaps for
     non-standard precision (e.g. MI300X BF16 FlashAttention variants) and activations.
  3. ROCm base library fallback
     hipBLASLt (GEMM), FlashAttention-ROCm (attention), Triton-AMD (generic elementwise /
     reduction / MoE) provide broad coverage when custom kernels are unavailable.

The catalog also exposes:
  - `resolve_operator_backend()` / `OperatorBackendCatalog.resolve()`: deterministic
    dispatch + fallback chain resolution with provenance metadata;
  - `estimate_operator_work()`: shared first-principles workload metrics consumed by both
    Layer 2 fast oracle and Layer 1 synthetic trace generator;
  - `ATOMPluginRegistry`: runtime extensibility for new ATOM-registered backends.
"""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
DEFAULT_CATALOG_PATH = os.path.join(MODULE_DIR, "assets", "operator_catalog.json")
ENV_CATALOG_PATH = "HSIM_OPERATOR_CATALOG"

LINE_BYTES = 128

ARCH_ALIASES = {
    "mi300x": "gfx942",
    "mi325x": "gfx942",
    "mi350x": "gfx950",
    "mi355x": "gfx950",
}
ARCH_FAMILY = {"gfx942": "cdna3", "gfx950": "cdna4"}

PRECISION_BPE = {
    "fp4": 0.53125,
    "mxfp4": 0.53125,
    "int4": 0.5625,
    "fp6": 0.78125,
    "fp8": 1.03125,
    "int8": 1.03125,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
}

BACKEND_PROFILE_FLAGS = {
    "aiter": "use_aiter",
    "mori": "use_mori",
    "rccl": "use_rccl",
    "hip": "use_hip",
    "tilelang": "use_tilelang",
    "hipblaslt": "use_hipblaslt",
    "flash_attn_rocm": "use_flash_attn_rocm",
    "triton_amd": "use_triton_amd",
    "pytorch": "use_pytorch",
}

BACKEND_ALIASES = {
    "aiter_asm": "aiter",
    "aten": "pytorch",
    "pytorch_eager": "pytorch",
    "hipblas": "hipblaslt",
    "flash_attn": "flash_attn_rocm",
    "flashattn": "flash_attn_rocm",
    "fa_rocm": "flash_attn_rocm",
    "triton": "triton_amd",
    "triton_rocm": "triton_amd",
    "tilelang_custom": "tilelang",
    "custom_tilelang": "tilelang",
    "custom_hip": "hip",
    "atom_hip": "hip",
}

ATOM_INTEGRATED_BACKENDS = ("aiter", "mori", "rccl")
ATOM_DISPATCH_BACKENDS = ("hip", "triton_amd")
ALL_ATOM_BACKENDS = ATOM_INTEGRATED_BACKENDS + ATOM_DISPATCH_BACKENDS


def normalize_arch(arch: str) -> str:
    a = str(arch or "gfx942").lower().strip()
    if a.endswith("-hf"):
        a = a[:-3]
    if a.endswith("-8g"):
        a = a[:-3]
    for k in ("mi300x", "mi325x", "mi350x", "mi355x"):
        if k in a:
            return ARCH_ALIASES[k]
    if a in ARCH_ALIASES:
        return ARCH_ALIASES[a]
    return a if a.startswith("gfx") else "gfx942"


def normalize_precision(prec: Any, default: str = "fp8") -> str:
    p = str(prec or default).lower().strip()
    if p in ("mxfp4",):
        return "fp4"
    if p in ("float16",):
        return "fp16"
    if p in ("bfloat16",):
        return "bf16"
    if p in ("float8", "fp8_e4m3", "fp8_e5m2"):
        return "fp8"
    if p in ("float32", "float"):
        return "fp32"
    if p in ("i8", "int8_t"):
        return "int8"
    if p in ("i4", "int4_t"):
        return "int4"
    if p in ("f16", "half"):
        return "fp16"
    return p


def normalize_backend(backend: Any) -> str:
    b = str(backend or "").lower().strip()
    if not b or b in ("auto", "catalog", "default"):
        return ""
    if b in BACKEND_ALIASES:
        return BACKEND_ALIASES[b]
    return b


def precision_bpe(prec: Any, default: float = 1.03125) -> float:
    p = normalize_precision(prec, "fp8")
    return float(PRECISION_BPE.get(p, default))


# ---------------------------------------------------------------------------
# 1. Catalog Loading & Backend Traits
# ---------------------------------------------------------------------------
_CATALOG_CACHE: Dict[str, Dict[str, Any]] = {}


def _catalog_path(catalog_path: str = "") -> str:
    if catalog_path:
        return catalog_path
    env_p = os.environ.get(ENV_CATALOG_PATH, "").strip()
    if env_p:
        return env_p
    return DEFAULT_CATALOG_PATH


def load_operator_catalog(catalog_path: str = "") -> Dict[str, Any]:
    path = _catalog_path(catalog_path)
    key = os.path.abspath(path)
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    with open(key, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("operators"), list):
        raise ValueError(f"Malformed operator catalog: {path}")
    _CATALOG_CACHE[key] = data
    return data


def get_backend_traits(backend: str, catalog_path: str = "") -> Dict[str, Any]:
    """Return physics traits for a backend (falls back to AITER-like defaults)."""
    b = normalize_backend(backend)
    if ":" in b:
        b = b.split(":", 1)[-1]
    try:
        cat = load_operator_catalog(catalog_path)
        traits = cat.get("backends", {}).get(b) or cat.get("backends", {}).get("aiter", {})
    except Exception:
        traits = {}
    out = {
        "backend": b or "aiter",
        "kind": "atom_plugin",
        "family": "vendor_tuned_asm",
        "wavefront": 64,
        "isa_eta": 0.85,
        "valu_scale": 1.0,
        "overlap_p": 3.0,
        "waves_per_cu": 4,
        "use_lds": False,
        "lds_bytes": 0,
        "lds_swizzle": False,
        "launch_multiplier": 1.0,
        "atom_plugin": False,
        "atom_dispatch": False,
        "comm_optimized": False,
        "comm_library": False,
    }
    out.update({k: v for k, v in traits.items() if k != "description"})
    return out


# ---------------------------------------------------------------------------
# 2. ATOM Plugin Registry (runtime extensible)
# ---------------------------------------------------------------------------
class ATOMPluginRegistry:
    """Registry mimicking SGLang-ATOM's backend path registration/dispatch."""

    def __init__(self):
        self._plugins: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        backend: str,
        roles: Optional[List[str]] = None,
        op_types: Optional[List[str]] = None,
        precisions: Optional[List[str]] = None,
        arches: Optional[List[str]] = None,
        kernel: str = "",
        priority: int = 50,
        description: str = "",
    ) -> None:
        self._plugins[name] = {
            "name": name,
            "backend": normalize_backend(backend) or str(backend).lower(),
            "roles": list(roles or []),
            "op_types": list(op_types or []),
            "precisions": [normalize_precision(p) for p in (precisions or [])],
            "arches": [normalize_arch(a) for a in (arches or [])],
            "kernel": kernel or f"atom_{name}",
            "priority": int(priority),
            "description": description,
            "enabled": True,
        }

    def unregister(self, name: str) -> None:
        self._plugins.pop(name, None)

    def clear(self) -> None:
        self._plugins.clear()

    def plugins(self) -> List[Dict[str, Any]]:
        return [copy.deepcopy(v) for v in self._plugins.values() if v.get("enabled", True)]

    def plugins_for(self, role: str, op_type: str, arch: str, precision: str) -> List[Dict[str, Any]]:
        a = normalize_arch(arch)
        p = normalize_precision(precision)
        out = []
        for desc in self._plugins.values():
            if not desc.get("enabled", True):
                continue
            if desc["arches"] and a not in desc["arches"]:
                continue
            if desc["precisions"] and p not in desc["precisions"]:
                continue
            if desc["roles"] and role not in desc["roles"]:
                continue
            if desc["op_types"] and op_type not in desc["op_types"]:
                continue
            out.append(copy.deepcopy(desc))
        out.sort(key=lambda d: -int(d.get("priority", 0)))
        return out


GLOBAL_ATOM_REGISTRY = ATOMPluginRegistry()
_CUSTOM_PLUGINS: Dict[str, Dict[str, Any]] = {}


def register_atom_plugin(
    name: str,
    backend: str,
    roles: Optional[List[str]] = None,
    op_types: Optional[List[str]] = None,
    precisions: Optional[List[str]] = None,
    arches: Optional[List[str]] = None,
    kernel: str = "",
    priority: int = 50,
    description: str = "",
) -> None:
    """Register a custom ATOM backend path at runtime (global, thread-safe enough for config)."""
    GLOBAL_ATOM_REGISTRY.register(
        name=name, backend=backend, roles=roles, op_types=op_types,
        precisions=precisions, arches=arches, kernel=kernel,
        priority=priority, description=description,
    )
    _CUSTOM_PLUGINS[name] = {
        "backend": normalize_backend(backend) or str(backend).lower(),
        "roles": list(roles or []),
        "op_types": list(op_types or []),
        "precisions": [normalize_precision(p) for p in (precisions or [])],
        "arches": [normalize_arch(a) for a in (arches or [])],
        "kernel": kernel or f"atom_{name}",
        "priority": int(priority),
        "description": description,
    }


def clear_custom_atom_plugins() -> None:
    for name in list(_CUSTOM_PLUGINS.keys()):
        GLOBAL_ATOM_REGISTRY.unregister(name)
    _CUSTOM_PLUGINS.clear()


def list_atom_plugins(catalog_path: str = "") -> List[Dict[str, Any]]:
    cat = load_operator_catalog(catalog_path)
    out = []
    for pname, pdesc in (cat.get("atom_plugins") or {}).items():
        out.append({"name": pname, **copy.deepcopy(pdesc), "source": "builtin"})
    out.extend({**copy.deepcopy(v), "name": k, "source": "custom"} for k, v in _CUSTOM_PLUGINS.items())
    return out


# ---------------------------------------------------------------------------
# 3. Role Inference from Op Type / Params
# ---------------------------------------------------------------------------
def infer_role(op_type: str, precision: Any = "", params: Optional[Dict[str, Any]] = None) -> str:
    """Map an op_type + precision/params onto a catalog role id."""
    params = params or {}
    ot = str(op_type or "").lower().strip()
    p = normalize_precision(precision or params.get("precision") or params.get("in_precision") or "fp8")
    kind = str(params.get("kind") or params.get("tag") or "").lower()

    if ot in ("gemm",):
        if "skinny" in str(params.get("name", "")).lower():
            return "gemm_fp8_skinny"
        if p in ("fp4", "mxfp4"):
            return "gemm_fp4"
        if p == "fp6":
            return "gemm_fp6"
        if p in ("bf16", "fp16"):
            return "gemm_bf16"
        if p == "int8":
            return "gemm_int8"
        if p == "int4":
            return "gemm_bf16"
        return "gemm_fp8_skinny" if int(params.get("M", 0) or 0) <= 16 else "gemm_fp8"
    if ot == "bmm":
        return "bmm"
    if ot == "mla_decode":
        q_len = int(params.get("q_len", 1) or 1)
        return "mla_decode_mtp" if (q_len > 1 or "mtp" in kind) else "mla_decode"
    if ot == "mla_attn":
        return "mla_decode"
    if ot in ("fmha_prefill", "attention", "flash_attention", "sparse_attention", "sliding_attention"):
        return "fmha_prefill"
    if ot in ("gqa_decode", "gqa_attn", "paged_attn"):
        return "paged_attn"
    if ot in ("fmoe", "fmoe_s1", "fmoe_s2"):
        stage = int(params.get("stage", 2 if ot == "fmoe_s2" else 1) or 1)
        if p in ("bf16", "fp16"):
            return "fmoe_bf16"
        if p == "int4":
            return "fmoe_int4"
        if p == "int8":
            return "fmoe_int8"
        if stage == 2:
            return "fmoe_fp8_s2"
        return "fmoe_fp8"
    if ot in ("topk",):
        return "topk"
    if ot in ("glue_rmsnorm",):
        return "glue_rmsnorm"
    if ot in ("glue_layernorm",):
        return "glue_layernorm"
    if ot in ("norm",):
        return "glue_layernorm" if "layer" in kind else "glue_rmsnorm"
    if ot in ("activation", "act"):
        return "activation"
    if ot in ("rope", "glue_rope_kv"):
        return "glue_rope_kv"
    if ot in ("kv_cache", "kv_append", "cache_copy"):
        return "kv_cache"
    if ot in ("quant", "quantize"):
        return "quant_fp8"
    if ot in ("dequant", "dequantize"):
        return "dequant"
    if ot in ("moe_align", "moe_permute", "glue_moe_align"):
        return "glue_moe_align"
    if ot in ("dsa_indexer", "indexer", "topk_per_row"):
        return "dsa_indexer"
    if ot in ("sampling", "sampler", "sample"):
        return "sampling"
    if ot in ("embedding", "embed"):
        return "embedding"
    if ot in ("allreduce", "all_reduce"):
        return "allreduce"
    if ot in ("alltoall", "all_to_all"):
        return "alltoall"
    if ot in ("glue",):
        if "rmsnorm" in kind:
            return "glue_rmsnorm"
        if "rope" in kind:
            return "glue_rope_kv"
        if "moe_align" in kind or "copy_layout" in kind or "align" in kind:
            return "glue_moe_align"
        if "quant" in kind or "mori_fp8" in kind:
            return "quant_fp8"
        if "sample" in kind:
            return "sampling"
        return "glue_stream"
    return ot or "glue_stream"


# ---------------------------------------------------------------------------
# 4. Backend Resolution Catalog
# ---------------------------------------------------------------------------
class OperatorBackendCatalog:
    """Searchable operator/backend catalog with ATOM dispatch and fallback resolution."""

    def __init__(self, catalog_path: str = ""):
        self.catalog_path = _catalog_path(catalog_path)
        self.data = load_operator_catalog(self.catalog_path)
        self.backends = self.data.get("backends", {})
        self.operators = self.data.get("operators", [])
        self._by_role: Dict[str, List[Dict[str, Any]]] = {}
        self._by_op_type: Dict[str, List[Dict[str, Any]]] = {}
        for entry in self.operators:
            role = str(entry.get("role", ""))
            if role:
                self._by_role.setdefault(role, []).append(entry)
            ot = str(entry.get("op_type", ""))
            if ot:
                self._by_op_type.setdefault(ot, []).append(entry)

    # -- introspection -----------------------------------------------------
    def get_entries(self, role_or_op_type: str) -> List[Dict[str, Any]]:
        key = str(role_or_op_type or "").lower().strip()
        if key in self._by_role:
            return self._by_role[key]
        return self._by_op_type.get(key, [])

    def get_entry(self, role_or_op_type: str) -> Optional[Dict[str, Any]]:
        entries = self.get_entries(role_or_op_type)
        return entries[0] if entries else None

    def list_operators(
        self,
        arch: Optional[str] = None,
        op_type: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        a = normalize_arch(arch) if arch else ""
        ot_filter = str(op_type or "").lower().strip()
        cat_filter = str(category or "").lower().strip()
        out = []
        for entry in self.operators:
            arches = [normalize_arch(x) for x in (entry.get("arches") or [])]
            if a and arches and a not in arches:
                continue
            if ot_filter and str(entry.get("op_type", "")).lower() != ot_filter:
                continue
            if cat_filter and str(entry.get("category", "")).lower() != cat_filter:
                continue
            item = copy.deepcopy(entry)
            item["available_backends"] = [
                {
                    "backend": c.get("backend", ""),
                    "kernel": c.get("kernel", ""),
                    "tile": c.get("tile"),
                    "arches": c.get("arches") or arches,
                    "prio": c.get("priority", 50),
                    "gap_fill": bool(c.get("gap_fill", False)),
                }
                for c in (entry.get("backends") or [])
            ]
            out.append(item)
        return out

    def available_operators(
        self, arches: Optional[List[str]] = None, **kwargs
    ) -> List[Dict[str, Any]]:
        if arches:
            merged, seen = [], set()
            for a in arches:
                for item in self.list_operators(arch=a, **kwargs):
                    if item["role"] not in seen:
                        seen.add(item["role"])
                        merged.append(item)
            return merged
        return self.list_operators(arch=kwargs.pop("arch", None), **kwargs)

    # -- candidate eligibility --------------------------------------------
    @staticmethod
    def _candidate_enabled(backend: str, role: str, op_type: str, precision: str, cand: Dict[str, Any], profile: Dict[str, Any]) -> Tuple[bool, str]:
        b = normalize_backend(backend)
        prof = profile or {}
        raw_disabled = {str(x).lower().strip() for x in (prof.get("disabled_backends") or []) if str(x).strip()}
        disabled = {normalize_backend(x) for x in raw_disabled} | raw_disabled
        if b in disabled or ("atom" in disabled and b in ATOM_INTEGRATED_BACKENDS):
            return False, "disabled_backends"
        use_atom = prof.get("use_atom", None)
        if use_atom is False and b in ATOM_DISPATCH_BACKENDS:
            # HIP/Triton remain usable as direct library fallbacks even without ATOM.
            pass
        flag = BACKEND_PROFILE_FLAGS.get(b)
        if flag and prof.get(flag) is False:
            return False, f"{flag}=false"
        if b in ATOM_INTEGRATED_BACKENDS:
            # ATOM plugin availability can also be restricted via profile.atom_plugins
            atom_plugins = prof.get("atom_plugins")
            if isinstance(atom_plugins, list) and atom_plugins and b not in {normalize_backend(x) for x in atom_plugins}:
                return False, "not_in_atom_plugins"
        if b == "tilelang":
            tl_flag = prof.get("use_tilelang", None)
            if tl_flag is False:
                return False, "use_tilelang=false"
            pref_roles = {str(x).lower() for x in (prof.get("prefer_tilelang_roles") or [])}
            tuned = {str(x).lower() for x in (prof.get("tilelang_kernels") or [])}
            if tl_flag is not True:
                eligible = bool(cand.get("gap_fill")) or role.lower() in pref_roles or role.lower() in tuned or op_type.lower() in pref_roles
                if not eligible:
                    return False, "tilelang_not_enabled_for_role"
        # Explicitly disabled custom op keywords (e.g. -rms_norm, -quant_fp8, rms_norm)
        disabled_ops = set()
        for x in (prof.get("disabled_custom_ops") or []):
            s = str(x).lower().strip().lstrip("-")
            if s:
                disabled_ops.add(s)
                disabled_ops.add(s.replace("_", ""))
        if disabled_ops and b in ("aiter", "hip", "tilelang", "mori"):
            raw_tokens = {role.lower(), op_type.lower(), str(cand.get("kernel", "")).lower()}
            tokens = set(raw_tokens)
            for t in raw_tokens:
                tokens.add(t.replace("_", ""))
            if (tokens & disabled_ops) or any(
                d in t or d in t.replace("_", "")
                for d in disabled_ops
                for t in raw_tokens
                if len(d) >= 4
            ):
                return False, "disabled_custom_ops"
        return True, ""

    @staticmethod
    def _score_candidate(backend: str, role: str, op_type: str, precision: str, cand: Dict[str, Any], profile: Dict[str, Any], explicit: str) -> Tuple[int, int]:
        b = normalize_backend(backend)
        prof = profile or {}
        use_atom = prof.get("use_atom", None)
        if use_atom is None and explicit.startswith("atom"):
            use_atom = True
        pref_roles = {str(x).lower() for x in (prof.get("prefer_tilelang_roles") or [])}
        tuned = {str(x).lower() for x in (prof.get("tilelang_kernels") or [])}

        if explicit:
            if explicit == "atom":
                matches_explicit = b in ALL_ATOM_BACKENDS
            elif explicit.startswith("atom:"):
                matches_explicit = b == normalize_backend(explicit.split(":", 1)[1])
            else:
                matches_explicit = b == explicit
            if matches_explicit:
                return (0, -int(cand.get("priority", 50)))
            # explicit preference does not hard-fail: fall through as normal fallback

        if b == "tilelang" and (
            role.lower() in pref_roles
            or role.lower() in tuned
            or op_type.lower() in pref_roles
        ):
            return (0, -int(cand.get("priority", 50)))

        if bool(use_atom):
            if b in ATOM_INTEGRATED_BACKENDS:
                group = 1
            elif b in ("hip", "tilelang") or (b == "triton_amd" and bool(cand.get("atom_dispatch", True))):
                group = 2
            elif b == "pytorch":
                group = 5
            else:
                group = 3
        else:
            if b in ATOM_INTEGRATED_BACKENDS:
                group = 1
            elif b in ("hip", "tilelang"):
                group = 2
            elif b == "pytorch":
                group = 4
            else:
                group = 3
        return (group, -int(cand.get("priority", 50)))

    @staticmethod
    def _is_via_atom(backend: str, cand: Dict[str, Any], profile: Dict[str, Any], explicit: str) -> bool:
        b = normalize_backend(backend)
        use_atom = (profile or {}).get("use_atom", None)
        if use_atom is None:
            use_atom = explicit.startswith("atom")
        if not use_atom:
            return False
        if b in ATOM_INTEGRATED_BACKENDS:
            return True
        if b in ATOM_DISPATCH_BACKENDS and (bool(cand.get("atom_dispatch", True)) or b == "hip"):
            return True
        return False

    def _plugin_name(self, backend: str, kernel: str = "") -> str:
        b = normalize_backend(backend)
        for p in GLOBAL_ATOM_REGISTRY.plugins():
            if normalize_backend(p.get("backend", "")) == b and kernel and p.get("kernel", "") == kernel:
                return p.get("name", b)
        for pname, pdesc in (self.data.get("atom_plugins") or {}).items():
            if normalize_backend(pdesc.get("backend", "")) == b:
                return pname
        for p in GLOBAL_ATOM_REGISTRY.plugins():
            if normalize_backend(p.get("backend", "")) == b:
                return p.get("name", b)
        return b

    # -- resolution --------------------------------------------------------
    def resolve(
        self,
        role_or_op_type: str,
        arch: str = "mi300x",
        precision: str = "fp8",
        profile: Optional[Dict[str, Any]] = None,
        backend: str = "",
        params: Optional[Dict[str, Any]] = None,
        catalog_path: str = "",
    ) -> Dict[str, Any]:
        if catalog_path and os.path.abspath(catalog_path) != os.path.abspath(self.catalog_path):
            return get_operator_catalog(catalog_path).resolve(
                role_or_op_type,
                arch=arch,
                precision=precision,
                profile=profile,
                backend=backend,
                params=params,
            )
        prof = profile or {}
        arch_n = normalize_arch(arch)
        prec_n = normalize_precision(precision, "fp8")
        role = str(role_or_op_type or "").strip()
        if role not in self._by_role and role.lower() not in self._by_role:
            role = infer_role(role, prec_n, params)
        else:
            role = role if role in self._by_role else role.lower()

        entries = self.get_entries(role)
        if not entries:
            return {
                "supported": False,
                "role": role,
                "op_type": str(role_or_op_type or ""),
                "arch": arch_n,
                "precision": prec_n,
                "selected_backend": "",
                "backend": "",
                "provider": "",
                "plugin": "",
                "kernel_name": "",
                "gpu_role": "",
                "tile": None,
                "traits": {},
                "via_atom": False,
                "selected_by": "none",
                "fallback_used": False,
                "fallback_chain": [],
                "attempts": [],
                "reason": f"unknown operator role/op_type {role_or_op_type!r}",
            }

        explicit_raw = backend
        if not explicit_raw:
            op_map = prof.get("operator_backends") or {}
            if isinstance(op_map, dict):
                explicit_raw = op_map.get(role) or op_map.get(str(role_or_op_type)) or ""
            if not explicit_raw:
                explicit_raw = prof.get("operator_backend", "") or ""
        explicit_low = str(explicit_raw or "").lower().strip()
        explicit = normalize_backend(explicit_raw)
        if explicit_low in ("atom", "sglang-atom", "sglang_atom"):
            explicit = "atom"
        elif explicit_low.startswith("atom:") and ":" in explicit_low:
            explicit = "atom:" + normalize_backend(explicit_low.split(":", 1)[1])

        evaluated = []
        eligible = []
        for entry in entries:
            entry_arches = [normalize_arch(x) for x in (entry.get("arches") or [])]
            if entry_arches and arch_n not in entry_arches:
                evaluated.append({
                    "backend": "", "kernel": "", "eligible": False,
                    "reason": f"arch_not_supported({arch_n})", "priority": 0,
                })
                continue
            defaults = entry.get("defaults") or {}
            eff_prec = prec_n
            entry_precs = [normalize_precision(x) for x in (entry.get("precisions") or [])]
            if entry_precs and eff_prec not in entry_precs:
                # allow bf16/fp16 family match
                fam = {"bf16": {"bf16", "fp16"}, "fp16": {"bf16", "fp16"}}.get(eff_prec, {eff_prec})
                if not (fam & set(entry_precs)):
                    evaluated.append({
                        "backend": "", "kernel": "", "eligible": False,
                        "reason": f"precision_not_supported({eff_prec})", "priority": 0,
                    })
                    continue

            for cand in (entry.get("backends") or []):
                b = normalize_backend(cand.get("backend", ""))
                cand_arches = [normalize_arch(x) for x in (cand.get("arches") or entry_arches)]
                if cand_arches and arch_n not in cand_arches:
                    evaluated.append({
                        "backend": b, "kernel": cand.get("kernel", ""), "eligible": False,
                        "reason": f"arch_not_supported({arch_n})",
                        "priority": int(cand.get("priority", 50)),
                    })
                    continue
                enabled, why = self._candidate_enabled(b, role, entry.get("op_type", ""), eff_prec, cand, prof)
                if not enabled:
                    evaluated.append({
                        "backend": b, "kernel": cand.get("kernel", ""), "eligible": False,
                        "reason": why, "priority": int(cand.get("priority", 50)),
                    })
                    continue
                score = self._score_candidate(b, role, entry.get("op_type", ""), eff_prec, cand, prof, explicit)
                item = {
                    "backend": b,
                    "kernel": cand.get("kernel", ""),
                    "tile": cand.get("tile"),
                    "priority": int(cand.get("priority", 50)),
                    "score": score,
                    "eligible": True,
                    "reason": "",
                    "cand": cand,
                    "entry": entry,
                    "explicit_match": bool(
                        explicit and (
                            (explicit == "atom" and b in ALL_ATOM_BACKENDS)
                            or (explicit.startswith("atom:") and b == normalize_backend(explicit.split(":", 1)[1]))
                            or (not explicit.startswith("atom") and b == explicit)
                        )
                    ),
                }
                eligible.append(item)
                evaluated.append({k: v for k, v in item.items() if k in ("backend", "kernel", "eligible", "reason", "priority", "explicit_match")})

        # Custom runtime ATOM plugin overrides registered via register_atom_plugin
        for pdesc in GLOBAL_ATOM_REGISTRY.plugins_for(role, entries[0].get("op_type", ""), arch_n, prec_n):
            b = normalize_backend(pdesc["backend"])
            enabled, why = self._candidate_enabled(b, role, entries[0].get("op_type", ""), prec_n, pdesc, prof)
            if not enabled:
                evaluated.append({
                    "backend": b, "kernel": pdesc.get("kernel", ""), "eligible": False,
                    "reason": why, "priority": int(pdesc.get("priority", 50)),
                })
                continue
            cand = {
                "backend": b, "kernel": pdesc.get("kernel", ""),
                "priority": pdesc.get("priority", 50),
                "source": "custom_atom_plugin",
            }
            pname_low = str(pdesc.get("name", "")).lower()
            is_explicit = bool(
                explicit and (
                    explicit == "atom"
                    or explicit == b
                    or (explicit.startswith("atom:") and explicit.split(":", 1)[1] in (b, pname_low))
                )
            )
            if is_explicit:
                score = (0, -int(cand["priority"]))
            elif prof.get("use_atom") or explicit.startswith("atom"):
                score = (1, -int(cand["priority"]))
            else:
                score = (2, -int(cand["priority"]))
            item = {
                "backend": b, "kernel": cand["kernel"], "tile": None,
                "priority": cand["priority"], "score": score, "eligible": True,
                "reason": "", "cand": cand, "entry": entries[0],
                "explicit_match": is_explicit,
                "custom_plugin": pdesc,
            }
            eligible.append(item)
            evaluated.append({k: v for k, v in item.items() if k in ("backend", "kernel", "eligible", "reason", "priority", "explicit_match")})

        if not eligible:
            return {
                "supported": False,
                "role": role,
                "op_type": entries[0].get("op_type", role),
                "arch": arch_n,
                "precision": prec_n,
                "selected_backend": "",
                "backend": "",
                "provider": "",
                "plugin": "",
                "kernel_name": "",
                "gpu_role": entries[0].get("gpu_role", ""),
                "tile": None,
                "traits": {},
                "via_atom": False,
                "selected_by": "none",
                "fallback_used": False,
                "fallback_chain": [],
                "attempts": evaluated,
                "reason": "no eligible backend for role/arch/precision/profile",
            }

        eligible.sort(key=lambda c: (c["score"][0], c["score"][1], c["backend"]))
        winner = eligible[0]
        b = winner["backend"]
        via_atom = self._is_via_atom(b, winner["cand"], prof, explicit)
        if winner.get("explicit_match"):
            selected_by = "explicit"
        elif winner["score"][0] == 0:
            selected_by = "profile_preference"
        elif via_atom:
            selected_by = "atom"
        else:
            selected_by = "auto"
        if not winner.get("explicit_match") and explicit:
            selected_by = "fallback_from_" + explicit
        fallback_used = bool(explicit and not winner.get("explicit_match"))

        entry = winner["entry"]
        traits = get_backend_traits(b, self.catalog_path)
        # backend trait fallback chain for metadata
        fallback_chain = [c["backend"] for c in eligible]
        res = {
            "supported": True,
            "role": role,
            "op_type": entry.get("op_type", role),
            "category": entry.get("category", ""),
            "display_name": entry.get("display_name", role),
            "arch": arch_n,
            "precision": prec_n,
            "selected_backend": b,
            "backend": b,
            "provider": "atom" if via_atom else b,
            "plugin": self._plugin_name(b, winner.get("kernel", "")) if via_atom else b,
            "kernel_name": winner.get("kernel", ""),
            "gpu_role": entry.get("gpu_role", ""),
            "tile": winner.get("tile"),
            "traits": traits,
            "via_atom": via_atom,
            "selected_by": selected_by,
            "fallback_used": fallback_used,
            "requested_backend": explicit_raw,
            "fallback_chain": fallback_chain,
            "attempts": evaluated,
            "reason": "",
        }
        return res

    def resolve_many(
        self,
        roles: List[str],
        arch: str = "mi300x",
        precision: str = "fp8",
        profile: Optional[Dict[str, Any]] = None,
        backend: str = "",
    ) -> Dict[str, Dict[str, Any]]:
        return {
            r: self.resolve(r, arch=arch, precision=precision, profile=profile, backend=backend)
            for r in roles
        }


_CATALOG_OBJ_CACHE: Dict[str, OperatorBackendCatalog] = {}


def get_operator_catalog(catalog_path: str = "") -> OperatorBackendCatalog:
    path = os.path.abspath(_catalog_path(catalog_path))
    if path not in _CATALOG_OBJ_CACHE:
        _CATALOG_OBJ_CACHE[path] = OperatorBackendCatalog(path)
    return _CATALOG_OBJ_CACHE[path]


def resolve_operator_backend(
    role_or_op_type: str,
    arch: str = "mi300x",
    precision: str = "fp8",
    profile: Optional[Dict[str, Any]] = None,
    backend: str = "",
    params: Optional[Dict[str, Any]] = None,
    catalog_path: str = "",
) -> Dict[str, Any]:
    return get_operator_catalog(catalog_path).resolve(
        role_or_op_type, arch=arch, precision=precision,
        profile=profile, backend=backend, params=params,
    )


def list_available_operators(
    arch: Optional[str] = None,
    op_type: Optional[str] = None,
    category: Optional[str] = None,
    catalog_path: str = "",
) -> List[Dict[str, Any]]:
    return get_operator_catalog(catalog_path).list_operators(
        arch=arch, op_type=op_type, category=category,
    )


def list_backends(catalog_path: str = "") -> List[Dict[str, Any]]:
    cat = load_operator_catalog(catalog_path)
    return [
        {"backend": k, **{kk: vv for kk, vv in v.items() if kk != "description"}, "description": v.get("description", "")}
        for k, v in (cat.get("backends") or {}).items()
    ]


# ---------------------------------------------------------------------------
# 5. Shared Operator Workload Estimator (used by L1 trace gen & L2 fast model)
# ---------------------------------------------------------------------------
def _get(params: Dict[str, Any], *keys, default=None):
    for k in keys:
        if k in params and params[k] is not None:
            return params[k]
    return default


def _tile_of(params: Dict[str, Any], default=(128, 128, 128)):
    t = params.get("tile")
    if isinstance(t, (list, tuple)) and len(t) >= 2:
        return (int(t[0]), int(t[1]), int(t[2]) if len(t) > 2 else 128)
    return (
        int(_get(params, "tile_bm", "BM", default=default[0])),
        int(_get(params, "tile_bn", "BN", default=default[1])),
        int(_get(params, "tile_bk", "BK", default=default[2])),
    )


def estimate_operator_work(op_type: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    First-principles workload metrics for an operator (hardware independent).

    Returns dict with: flops, hbm_bytes, cache_bytes, valu_ops, sfu_ops, scattered,
    precision, weight_bpe, act_bpe, out_bpe, tile, ctas_hint, waves_hint, valu_per_line,
    sfu_per_line, nbytes, and any op-specific hint fields.
    """
    p = dict(params or {})
    ot = str(op_type or "glue").lower().strip()

    prec = normalize_precision(_get(p, "precision", "out_precision", "in_precision", default="bf16"), "bf16")
    w_bpe = float(_get(p, "weight_bpe", default=precision_bpe(prec)))
    a_bpe = float(_get(p, "act_bpe", default=precision_bpe(prec)))
    o_bpe = float(_get(p, "out_bpe", default=precision_bpe(prec)))
    out = {
        "op_type": ot,
        "precision": prec,
        "weight_bpe": w_bpe,
        "act_bpe": a_bpe,
        "out_bpe": o_bpe,
        "flops": 0.0,
        "hbm_bytes": 0.0,
        "cache_bytes": 0.0,
        "valu_ops": 0.0,
        "sfu_ops": 0.0,
        "scattered": False,
        "tile": None,
        "ctas_hint": 0,
        "waves_hint": 4,
        "valu_per_line": int(p.get("valu_per_line", 4) or 4),
        "sfu_per_line": int(p.get("sfu_per_line", 0) or 0),
        "nbytes": 0.0,
        "n_elems": 0.0,
    }

    if ot in ("gemm", "bmm"):
        B = max(1, int(p.get("B_heads", 1)))
        M = max(1, int(p.get("M", 1)))
        N = max(1, int(p.get("N", 128)))
        K = max(1, int(p.get("K", 128)))
        BM, BN, BK = _tile_of(p)
        m_pad = math.ceil(M / float(max(16, min(BM, 64 if M <= 64 else BM)))) * max(16, min(BM, 64 if M <= 64 else BM))
        n_pad = math.ceil(N / float(max(16, min(BN, 64)))) * max(16, min(BN, 64))
        out.update({
            "flops": 2.0 * B * m_pad * n_pad * K,
            "hbm_bytes": B * (M * K * a_bpe + K * N * w_bpe + M * N * o_bpe),
            "tile": (BM, BN, BK),
            "ctas_hint": max(1, B * math.ceil(M / float(BM)) * math.ceil(N / float(BN))),
            "valu_ops": 2.0 * B * m_pad * n_pad * max(1.0, K / 128.0) if prec == "fp8" else 0.0,
        })
        return out

    if ot in ("mla_decode", "mla_attn"):
        seqs = max(1, int(p.get("seqs", 1)))
        q_len = max(1, int(p.get("q_len", 1)))
        hl = max(1, int(p.get("heads_local", p.get("n_heads", 16))))
        kv_len = max(1, int(p.get("kv_len", 4096)))
        kv_lora = max(64, int(p.get("kv_lora", 512)))
        qk_rope = max(0, int(p.get("qk_rope", 64)))
        kv_bpe = float(p.get("kv_bpe", 1.0 if prec == "fp8" else 2.0))
        kv_dim = kv_lora + qk_rope
        out.update({
            "flops": 2.0 * seqs * q_len * hl * kv_len * (kv_dim + kv_lora),
            "hbm_bytes": seqs * kv_len * kv_dim * kv_bpe + seqs * q_len * hl * (kv_dim + kv_lora) * 2.0,
            "valu_ops": 2.0 * seqs * q_len * hl * kv_len * 0.5,
            "sfu_ops": 2.0 * seqs * q_len * hl * kv_len,
            "scattered": True,
            "ctas_hint": max(1, seqs * max(1, math.ceil(q_len / 4.0)) * max(1, math.ceil(hl / 16.0))),
        })
        return out

    if ot in ("fmha_prefill", "attention", "flash_attention", "sparse_attention", "sliding_attention"):
        pf_tok = max(1, int(p.get("pf_tokens", p.get("M", 512))))
        pf_kv = max(pf_tok, int(p.get("pf_kv_len", p.get("kv_len", 4096))))
        hl = max(1, int(p.get("heads_local", p.get("n_heads", 16))))
        kvl = max(1, int(p.get("kv_heads_local", hl)))
        qk_dim = max(32, int(p.get("qk_dim", p.get("head_dim", 128))))
        v_dim = max(32, int(p.get("v_dim", qk_dim)))
        kv_bpe = float(p.get("kv_bpe", 2.0))
        eff_kv = max(1.0, (pf_kv - pf_tok) + 0.5 * pf_tok)
        window = p.get("window_size") or p.get("sliding_window")
        if window:
            eff_kv = min(eff_kv, float(window))
        sparse_k = p.get("dsa_topk_tokens") or p.get("topk_tokens")
        if sparse_k and "sparse" in ot or (sparse_k and p.get("sparse", False)):
            eff_kv = min(eff_kv, float(sparse_k))
        out.update({
            "flops": 2.0 * pf_tok * eff_kv * hl * (qk_dim + v_dim),
            "hbm_bytes": pf_tok * hl * (qk_dim + v_dim) * 2.0 + pf_kv * (qk_dim + v_dim) * kv_bpe * kvl,
            "sfu_ops": 2.0 * pf_tok * eff_kv * hl,
            "valu_ops": 0.0,
            "scattered": False,
            "ctas_hint": max(1, math.ceil(pf_tok / 128.0) * hl),
        })
        return out

    if ot == "gqa_decode":
        seqs = max(1, int(p.get("seqs", 1)))
        q_len = max(1, int(p.get("q_len", 1)))
        hl = max(1, int(p.get("heads_local", 8)))
        kvl = max(1, int(p.get("kv_heads_local", 1)))
        hd = max(32, int(p.get("head_dim", 128)))
        kv_len = max(1, int(p.get("kv_len", 1024)))
        kv_bpe = float(p.get("kv_bpe", 2.0))
        out.update({
            "flops": 4.0 * seqs * q_len * hl * kv_len * hd,
            "hbm_bytes": seqs * kv_len * 2 * kvl * hd * kv_bpe + seqs * q_len * hl * 2 * hd * 2.0,
            "sfu_ops": 2.0 * seqs * q_len * hl * kv_len,
            "scattered": True,
            "ctas_hint": max(1, seqs * kvl * max(1, q_len)),
        })
        return out

    if ot in ("fmoe", "fmoe_s1", "fmoe_s2"):
        active_exp = max(1, int(p.get("active_exp", 1)))
        eff_tok = max(1, int(p.get("eff_tok_per_exp", p.get("m_tiles", 1) * int(_get(p, "tile_bm", default=32)))))
        inter_l = max(1, int(p.get("moe_inter_local", p.get("n_local", 2048))))
        H = max(1, int(p.get("H", p.get("K", 7168))))
        stage = int(p.get("stage", 2 if ot == "fmoe_s2" else 1))
        if stage == 1:
            N_eff, K_eff, out_cols = 2 * inter_l, H, inter_l
        else:
            N_eff, K_eff, out_cols = H, inter_l, H
        fm = max(16, int(p.get("tile_bm", 32)))
        m_pad = math.ceil(eff_tok / float(fm)) * fm
        out.update({
            "flops": 2.0 * active_exp * m_pad * N_eff * K_eff,
            "hbm_bytes": active_exp * (N_eff * K_eff * w_bpe + eff_tok * (K_eff * a_bpe + out_cols * o_bpe)),
            "valu_ops": (2.0 * active_exp * m_pad * N_eff * max(1.0, K_eff / 128.0) if prec == "fp8" else 0.0)
                        + (4.0 * active_exp * eff_tok * inter_l if stage == 1 else 0.0),
            "scattered": True,
            "ctas_hint": max(1, active_exp * math.ceil(eff_tok / float(fm)) * math.ceil(N_eff / float(max(1, int(p.get("tile_bn", 256)))))),
            "stage": stage,
        })
        return out

    if ot == "topk":
        M = max(1, int(p.get("M", 1)))
        n_routed = max(2, int(p.get("n_routed", 256)))
        topk = max(1, int(p.get("topk", 8)))
        out.update({
            "hbm_bytes": M * n_routed * 4.0 + M * topk * 8.0,
            "valu_ops": M * n_routed * (6.0 + math.log2(max(2, n_routed))),
            "sfu_ops": M * n_routed * 2.0,
            "ctas_hint": max(1, int(math.ceil(M / 12.0))),
        })
        return out

    if ot in ("norm", "rmsnorm", "layernorm", "glue_rmsnorm", "glue_layernorm"):
        M = max(1, int(p.get("M", p.get("tokens", 512))))
        H = max(1, int(p.get("H", p.get("hidden", 7168))))
        kind = str(p.get("kind", "layernorm" if "layer" in ot.lower() else "rmsnorm")).lower()
        in_bpe = float(_get(p, "in_bpe", default=precision_bpe(_get(p, "precision", "in_precision", default="bf16"), 2.0)))
        out_bpe = 1.03125 if p.get("fused_quant") else float(_get(p, "out_bpe", default=in_bpe))
        affine = bool(p.get("affine", True))
        out.update({
            "hbm_bytes": M * H * (in_bpe + out_bpe) + (H * in_bpe if affine else 0.0),
            "valu_ops": M * H * (8.0 if "layer" in kind else 7.0),
            "sfu_ops": M * (2.0 if "layer" in kind else 1.0),
            "ctas_hint": max(1, min(304, int(math.ceil(M / 4.0)))),
            "n_elems": float(M * H),
            "kind": kind,
        })
        return out

    if ot in ("activation", "act"):
        M = max(1, int(p.get("M", p.get("tokens", 512))))
        H = max(1, int(p.get("H", p.get("hidden", 7168))))
        kind = str(p.get("kind", "silu")).lower()
        gated = kind in ("swiglu", "silu_and_mul", "geglu", "gelu_and_mul", "glu") or bool(p.get("gated", False))
        in_bpe = float(_get(p, "in_bpe", default=precision_bpe(_get(p, "precision", "in_precision", default="bf16"), 2.0)))
        out_bpe = float(_get(p, "out_bpe", default=precision_bpe(p.get("precision", "bf16"), 2.0)))
        elems_out = float(M * H)
        if kind in ("relu", "relu2", "leaky_relu"):
            v_per, s_per = 1.0, 0.0
        elif kind in ("silu", "swish", "sigmoid"):
            v_per, s_per = 5.0, 2.0
        elif kind in ("gelu", "quick_gelu", "tanh", "erf"):
            v_per, s_per = 8.0, 4.0
        elif gated:
            v_per, s_per = 6.0, 2.0
        else:
            v_per, s_per = 4.0, 2.0
        out.update({
            "hbm_bytes": elems_out * ((2.0 if gated else 1.0) * in_bpe + out_bpe),
            "valu_ops": elems_out * v_per,
            "sfu_ops": elems_out * s_per,
            "n_elems": elems_out,
            "ctas_hint": max(1, min(304, int(math.ceil(elems_out / 8192.0)))),
            "kind": kind,
            "gated": gated,
        })
        return out

    if ot in ("rope", "glue_rope_kv"):
        tokens = max(1, int(p.get("tokens", p.get("M", 512))))
        n_heads = max(1, int(p.get("n_heads", p.get("heads_local", 64))))
        head_dim = max(16, int(p.get("head_dim", 128)))
        rotary_dim = max(16, int(p.get("rotary_dim", head_dim)))
        bpe = float(_get(p, "out_bpe", "act_bpe", default=precision_bpe(p.get("precision", "bf16"), 2.0)))
        kv_mult = float(p.get("kv_tensors", 2.0)) if p.get("kv_append", False) else 1.0
        elems = float(tokens * n_heads * head_dim)
        out.update({
            "hbm_bytes": elems * (1.0 + kv_mult) * 2.0 * bpe,
            "valu_ops": elems * 6.0,
            "sfu_ops": tokens * n_heads * rotary_dim * 1.0,
            "n_elems": elems,
            "ctas_hint": max(1, min(304, int(math.ceil(elems / 8192.0)))),
            "rotary_dim": rotary_dim,
        })
        return out

    if ot in ("kv_cache", "kv_append", "cache_copy"):
        seqs = max(1, int(p.get("seqs", p.get("M", 16))))
        q_len = max(1, int(p.get("q_len", 1)))
        kv_heads = max(1, int(p.get("kv_heads", p.get("kv_heads_local", 8))))
        head_dim = max(16, int(p.get("head_dim", 128)))
        kv_len = max(1, int(p.get("kv_len", 4096)))
        kv_bpe = float(p.get("kv_bpe", p.get("bpe", 2.0)))
        mode = str(p.get("mode", "append")).lower()
        if mode in ("gather", "paged_read", "read", "swap", "copy"):
            elems = float(seqs * kv_len * kv_heads * head_dim)
            # read/gather reads K+V (2x); swap/copy reads K+V and writes K+V (4x)
            hbm = elems * kv_bpe * (2.0 if mode in ("read", "gather", "paged_read") else 4.0)
        else:  # append writes new K/V tokens + page-table lookup
            elems = float(seqs * q_len * kv_heads * head_dim)
            hbm = elems * kv_bpe * 2.0 + seqs * q_len * 8.0
        out.update({
            "hbm_bytes": float(p.get("nbytes", 0) or hbm),
            "valu_ops": elems * 2.0,
            "sfu_ops": 0.0,
            "n_elems": elems,
            "scattered": True,
            "ctas_hint": max(1, min(304, int(math.ceil(elems / 4096.0)))),
            "mode": mode,
        })
        return out

    if ot in ("quant", "quantize", "dequant", "dequantize"):
        M = max(1, int(p.get("M", p.get("tokens", 512))))
        K = max(1, int(p.get("K", p.get("H", 7168))))
        scheme = str(p.get("scheme", "blockwise")).lower()
        if ot in ("quant", "quantize"):
            in_p = normalize_precision(_get(p, "in_precision", "precision", default="bf16"), "bf16")
            out_p = normalize_precision(_get(p, "out_precision", default="fp8"), "fp8")
        else:
            in_p = normalize_precision(_get(p, "in_precision", "precision", default="fp8"), "fp8")
            out_p = normalize_precision(_get(p, "out_precision", default="bf16"), "bf16")
        in_bpe = precision_bpe(in_p, 2.0)
        out_bpe = precision_bpe(out_p, 2.0)
        elems = float(M * K)
        scale_bytes = 0.0
        if scheme in ("blockwise", "block_scale", "128x128", "group128"):
            scale_bytes = math.ceil(M / 128.0) * math.ceil(K / 128.0) * 4.0
        elif scheme == "per_token":
            scale_bytes = M * 4.0
        elif scheme == "per_tensor":
            scale_bytes = 4.0
        v_per = 2.0 if out_p not in ("fp4", "int4") else 6.0
        if ot in ("dequant", "dequantize"):
            v_per = 3.0 if in_p not in ("fp4", "int4") else 8.0
        out.update({
            "hbm_bytes": elems * (in_bpe + out_bpe) + scale_bytes,
            "valu_ops": elems * v_per,
            "sfu_ops": 0.0,
            "n_elems": elems,
            "ctas_hint": max(1, min(304, int(math.ceil(elems / 16384.0)))),
            "scheme": scheme,
            "in_precision": in_p,
            "out_precision": out_p,
        })
        return out

    if ot in ("sampling", "sampler", "sample"):
        M = max(1, int(p.get("M", p.get("tokens", 16))))
        vocab = max(1, int(p.get("vocab", 129280)))
        bpe = 4.0 if normalize_precision(p.get("precision", "fp32"), "fp32") == "fp32" else 2.0
        elems = float(M * vocab)
        out.update({
            "hbm_bytes": elems * bpe + M * 8.0,
            "valu_ops": elems * 5.0 + M * float(math.log2(max(2, vocab))),
            "sfu_ops": elems * 1.0,
            "n_elems": elems,
            "ctas_hint": max(1, min(304, M)),
        })
        return out

    if ot in ("dsa_indexer", "indexer", "topk_per_row"):
        M = max(1, int(p.get("M", 512)))
        H = max(1, int(p.get("H", 7168)))
        indexer_dim = max(16, int(p.get("indexer_dim", 128)))
        kv_len = max(16, int(p.get("kv_len", p.get("score_len", 4096))))
        topk = max(1, int(p.get("topk", 2048)))
        in_bpe = float(_get(p, "in_bpe", "act_bpe", default=precision_bpe(p.get("precision", "fp8"), 1.03125)))
        out.update({
            "flops": 2.0 * M * H * indexer_dim + 2.0 * M * kv_len * indexer_dim,
            "hbm_bytes": M * (H * in_bpe + indexer_dim * 2.0) + kv_len * indexer_dim * 2.0 + M * kv_len * 4.0 + M * topk * 8.0,
            "valu_ops": M * kv_len * (6.0 + math.log2(max(2, kv_len))),
            "sfu_ops": M * kv_len * 0.5,
            "scattered": True,
            "ctas_hint": max(1, min(304, M)),
        })
        return out

    if ot in ("moe_align", "moe_permute", "glue_moe_align", "permute"):
        M = max(1, int(p.get("M", p.get("tokens", 512))))
        topk = max(1, int(p.get("topk", 8)))
        H = max(1, int(p.get("H", 7168)))
        bpe = float(_get(p, "act_bpe", default=precision_bpe(p.get("precision", "bf16"), 2.0)))
        elems = float(M * topk * H)
        out.update({
            "hbm_bytes": elems * bpe * 2.0,
            "valu_ops": elems * 1.0,
            "sfu_ops": 0.0,
            "n_elems": elems,
            "scattered": True,
            "ctas_hint": max(1, min(304, int(math.ceil(elems / 16384.0)))),
        })
        return out

    if ot in ("embedding", "embed"):
        tokens = max(1, int(p.get("tokens", p.get("M", 512))))
        H = max(1, int(p.get("H", 7168)))
        bpe = float(_get(p, "act_bpe", "out_bpe", default=precision_bpe(p.get("precision", "bf16"), 2.0)))
        elems = float(tokens * H)
        out.update({
            "hbm_bytes": elems * bpe * 2.0,
            "valu_ops": elems * 1.0,
            "sfu_ops": 0.0,
            "n_elems": elems,
            "scattered": True,
            "ctas_hint": max(1, min(304, int(math.ceil(tokens / 4.0)))),
        })
        return out

    # Generic glue / memory-bound stream kernel
    nbytes = float(_get(p, "nbytes", default=0) or 0)
    if nbytes <= 0.0:
        if "bytes_per_tok" in p and _get(p, "M", "tokens") is not None:
            nbytes = float(p["bytes_per_tok"]) * int(_get(p, "M", "tokens"))
        else:
            M = int(_get(p, "M", "tokens", default=1) or 1)
            B = float(_get(p, "bpe", "out_bpe", default=precision_bpe(prec, 2.0)))
            nbytes = float(M * 128 * B)
    vpl = max(1, int(p.get("valu_per_line", 4) or 4))
    sfl = max(0, int(p.get("sfu_per_line", 0) or 0))
    out.update({
        "hbm_bytes": nbytes,
        "nbytes": nbytes,
        "valu_per_line": vpl,
        "sfu_per_line": sfl,
        # 64-lane wavefront: each 128B line = 16 x 32-bit lanes, VALU work scales with lines
        "valu_ops": (nbytes / float(LINE_BYTES)) * float(vpl) * 64.0,
        "sfu_ops": (nbytes / float(LINE_BYTES)) * float(sfl) * 64.0,
    })
    return out


def resolve_tag_role(tag: str) -> Tuple[str, str]:
    """Map a glue-kernel tag from Layer 4 onto (role, op_type)."""
    t = str(tag or "").lower()
    if "rmsnorm" in t or "layernorm" in t or "eh_norm" in t:
        return ("glue_layernorm" if "layernorm" in t else "glue_rmsnorm"), "norm"
    if "quant" in t or "codec" in t or "mori_fp8" in t or "cast" in t:
        return "quant_fp8", "quant"
    if "rope" in t or "kv" in t:
        return "glue_rope_kv", "rope"
    if "sample" in t:
        return "sampling", "sampling"
    if "align" in t or "layout" in t or "copy" in t:
        return "glue_moe_align", "moe_align"
    if "mla_unfused" in t:
        return "glue_stream", "glue"
    return "glue_stream", "glue"
