"""
modules/kernel_isa/src/kernel_store.py — Decoupled Tier-1/Tier-2 KernelStore & Shape-Aware Lookup.

Decouples offline Docker image asset ingestion (`hsim_image_ingest.py`) from online L2/L3/L4
simulation so simulations never block waiting on Docker or JIT compilation:
  - Loads built-in 50 AITER `.co` binaries + `kernel_manifest.json` as baseline entries.
  - Merges any uploaded Image Catalog (`image_catalog.json` + `kernel_store.json` + local `.co`s)
    with higher priority when real binaries are present.
  - Performs fast local shape-aware lookup `(arch, role, precision, M, N, K, q_seqlen, head_dim)`
    returning `exact_co` | `approx_tile_co` | `index_only` | `missing_co`.
  - Produces a structured `missing_requests` audit for asynchronous Tier-2 `model-bind` backfill.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from contracts.execution_disclosure import (
    CODE_CATALOG_V1_COMPAT_UPGRADE,
    SCHEMA as DISCLOSURE_SCHEMA,
    disclosure as _make_disclosure,
    merge_disclosures as _merge_disclosures,
)

from .gpu_registry import (
    GPU_REGISTRY,
    MODULE_DIR,
    REPO_ROOT,
    default_co_dir,
    default_manifest_path,
    resolve_co_path,
)

CATALOG_SCHEMA = "hsim.image_catalog.v1"
CATALOG_SCHEMA_V2 = "hsim.image_catalog.v2"
STORE_SCHEMA = "hsim.kernel_store.v1"


@dataclass
class KernelStoreEntry:
    id: str
    filename: str
    arch: str
    role: str
    precision: str = "fp8"
    source: str = "aiter_co"  # aiter_co | aiter_so | sgl_kernel_so | triton_aot | hipcc | rocblas | torch_aten
    rel_path: str = ""
    abs_path: str = ""
    has_binary: bool = False
    tile_m: int = 0
    tile_n: int = 0
    tile_k: int = 0
    split_k: bool = False
    head_dim: int = 0
    q_seqlen: int = 0
    gqa_ratio: int = 0
    size_bytes: int = 0
    sha256: str = ""
    symbol: str = ""
    catalog_id: str = "builtin"
    max_flat_workgroup_size: int = 0
    reqd_workgroup_size: List[int] = field(default_factory=list)
    kernarg_segment_size: int = 0
    waves_per_block: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KernelLookupResult:
    op_name: str
    role: str
    arch: str
    precision: str
    match_tier: str  # exact_co | approx_tile_co | index_only | missing_co
    score: float
    entry: Optional[KernelStoreEntry] = None
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": self.op_name,
            "role": self.role,
            "arch": self.arch,
            "precision": self.precision,
            "match_tier": self.match_tier,
            "score": round(self.score, 2),
            "co_filename": self.entry.filename if self.entry else "",
            "co_path": self.entry.abs_path if (self.entry and self.entry.has_binary) else "",
            "co_symbol": self.entry.symbol if self.entry else "",
            "source": self.entry.source if self.entry else "",
            "catalog_id": self.entry.catalog_id if self.entry else "",
            "has_binary": bool(self.entry and self.entry.has_binary),
            "tile": [self.entry.tile_m, self.entry.tile_n, self.entry.tile_k] if self.entry else [0, 0, 0],
            "reason": self.reason,
        }


def infer_kernel_metadata(filename: str, symbol: str = "", default_arch: str = "") -> Dict[str, Any]:
    """Infer role, arch, precision, tile_m/n/k, split_k, head_dim, q_seqlen from filename/symbol."""
    raw = f"{os.path.basename(filename)} {symbol}".lower()

    # Architecture
    arch = default_arch.lower().strip()
    m_gfx = re.search(r"gfx[0-9][0-9a-f]{2,3}", raw)
    if m_gfx:
        arch = m_gfx.group(0)
    elif "mi350" in raw or "mi355" in raw:
        arch = "gfx950"
    elif "mi300" in raw or "mi325" in raw:
        arch = "gfx942"
    elif not arch:
        arch = "shared"

    # Precision (use word-boundary for i4/int4 so C++ mangled `Li4E` never mislabels FP8 CK2Stages as int4)
    if any(k in raw for k in ("mxfp4", "fp4", "f4gemm", "f4f6")):
        precision = "fp4"
    elif any(k in raw for k in ("fp6", "f6gemm", "f6f4")):
        precision = "fp6"
    elif re.search(r"(?:^|[^a-z0-9])(int4|i4)(?:$|[^a-z0-9])", raw):
        precision = "int4"
    elif any(k in raw for k in ("fp8", "f8_", "a8w8", "i8fp8", "fp8gemm", "f8f8")):
        precision = "fp8"
    elif any(k in raw for k in ("int8", "i8gemm", "pertokeni8")):
        precision = "int8"
    elif any(k in raw for k in ("bf16", "b16", "fp16", "f16")):
        precision = "bf16"
    else:
        precision = "fp8"

    # Role classification (check comm/collective before generic norm/quant/moe)
    role = "other"
    if any(
        k in raw
        for k in (
            "allgather",
            "all_gather",
            "nccldevkernel_allgather",
            "nccldevfunc_allgather",
            "allgather6",
        )
    ):
        role = "allgather"
    elif any(
        k in raw
        for k in (
            "reducescatter",
            "reduce_scatter",
            "nccldevkernel_reducescatter",
            "nccldevfunc_reducescatter",
        )
    ):
        role = "reduce_scatter"
    elif any(
        k in raw
        for k in (
            "allreduce",
            "all_reduce",
            "fused_ar_",
            "qr_all_reduce",
            "nccldevkernel_allreduce",
            "nccldevfunc_allreduce",
            "cross_device_reduce",
            "rccl_allreduce",
        )
    ):
        if "qnt" in raw or "quant" in raw:
            role = "allreduce_rmsnorm_qnt"
        elif "rmsnorm" in raw or "layernorm" in raw:
            role = "allreduce_rmsnorm"
        else:
            role = "comm_allreduce"
    elif any(
        k in raw
        for k in (
            "mori",
            "deepep",
            "deep_ep",
            "megamoe",
            "alltoall",
            "all_to_all",
            "ep_dispatch",
            "ep_combine",
            "dispatch_intra",
            "dispatch_inter",
            "combine_intra",
            "combine_inter",
            "rocshmem",
            "shmem_put",
            "shmem_get",
            "nccldevkernel_sendrecv",
            "nccldevkernel_broadcast",
        )
    ):
        role = "mori_comm"
    elif "rccl" in raw or "nccldevkernel" in raw or "nccldevfunc" in raw:
        role = "comm_allreduce"
    elif (
        "concat_and_cache" in raw
        or "reshape_and_cache" in raw
        or "kv_cache" in raw
        or "module_cache" in raw
    ):
        role = "glue_rope_kv"
    elif any(
        k in raw
        for k in (
            "mla_metadata",
            "get_mla_metadata",
            "pa_metadata",
            "ps_metadata",
            "mla_reduce",
            "parsephilox",
        )
    ):
        role = "other"
    elif "mla" in raw:
        m_qs = re.search(r"qseqlen(\d+)", raw)
        qsl = int(m_qs.group(1)) if m_qs else 1
        role = "mla_decode_mtp" if qsl > 1 else "mla_decode"
    elif ("fmha" in raw or "fwd_hd" in raw or "flash_attn" in raw) and not re.search(r"(?:^|[^a-z0-9])bwd(?:$|[^a-z0-9])", raw):
        role = "fmha_prefill"
    elif re.search(r"(?:^|[^a-z])pa_", raw) or "paged_attn" in raw or "paged_attention" in raw or "reduce_pa" in raw:
        role = "paged_attn"
    elif any(k in raw for k in ("fmoe", "fused_moe", "moe_stage", "moe_ck2stages", "kernel_moe_gemm")):
        if "stage2" in raw or "s2" in raw:
            role = f"fmoe_{precision}_s2" if precision in ("fp8", "bf16", "int4", "int8", "fp4") else "fmoe_fp8_s2"
        elif "stage1" in raw:
            role = f"fmoe_{precision}_s1" if precision in ("fp8", "bf16", "int4", "int8", "fp4") else "fmoe_fp8_s1"
        else:
            role = f"fmoe_{precision}" if precision in ("fp8", "bf16", "int4", "int8", "fp4") else "fmoe_fp8"
    elif "topk" in raw or "biased_grouped_topk" in raw:
        role = "topk"
    elif "rmsnorm" in raw or "rms_norm" in raw or "layernorm" in raw or "fused_add_rms" in raw:
        role = "glue_rmsnorm"
    elif (
        re.search(r"(?:^|[^a-z])rope(?:[^a-z]|$)|_rope|rope_", raw)
        or "rotary" in raw
        or "kv_cache" in raw
        or "reshape_and_cache" in raw
        or "concat_and_cache" in raw
    ):
        role = "glue_rope_kv"
    elif "moe_align" in raw or "align_block_size" in raw or "moe_sum" in raw or "moe_permute" in raw or "moe_sort" in raw:
        role = "glue_moe_align"
    elif (
        any(k in raw for k in ("swiglu", "silu_and_mul", "gelu_and_mul", "act_and_mul", "module_activation", "activation_kernel"))
        and "quant" not in raw
    ):
        role = "glue_activation"
    elif any(k in raw for k in ("quant", "dequant", "per_token_group_quant", "scaled_fp8")):
        role = "glue_quant"
    elif any(
        k in raw
        for k in (
            "catarraybatchedcopy",
            "vectorized_elementwise_kernel",
            "unrolled_elementwise_kernel",
            "direct_copy_kernel",
            "copy_kernel",
            "mulfunctor",
            "cudafunctor_add",
        )
    ):
        role = "glue_stream"
    elif any(k in raw for k in ("sampler", "verify_tree", "greedy", "top_k_top_p", "rejection_sample", "spec_decode")):
        role = "glue_sampler"
    elif any(k in raw for k in ("gemm", "flatmm", "tensile", "cijk_", "bpreshuffle", "f8_block_scale", "a8w8_", "a16w8_", "w8a8")):
        if "splitk" in raw or "m128_splitk" in raw:
            role = f"gemm_{precision}_skinny" if precision == "fp8" else f"gemm_{precision}"
        else:
            role = f"gemm_{precision}"

    # Tile dimensions (e.g., 128x128, 80x128, 64x256, 128x256x128, subGU_256)
    tile_m = tile_n = tile_k = 0
    m_3d = re.search(r"(?:_|^)(\d{2,3})x(\d{2,3})x(\d{2,3})(?:_|\.|$)", raw)
    if m_3d:
        tile_m, tile_n, tile_k = int(m_3d.group(1)), int(m_3d.group(2)), int(m_3d.group(3))
    else:
        m_2d = re.search(r"(?:_|^)(\d{2,3})x(\d{2,3})(?:_|\.|$)", raw)
        if m_2d:
            tile_m, tile_n = int(m_2d.group(1)), int(m_2d.group(2))
            tile_k = 128
        else:
            m_subgu = re.search(r"subgu_(\d{2,3})", raw)
            if m_subgu:
                tile_m, tile_n, tile_k = 32, int(m_subgu.group(1)), 128

    split_k = "splitk" in raw or "split_k" in raw
    m_hd = re.search(r"hd(\d{2,3})", raw)
    head_dim = int(m_hd.group(1)) if m_hd else 0
    m_qs = re.search(r"qseqlen(\d+)", raw)
    q_seqlen = int(m_qs.group(1)) if m_qs else (1 if "mla" in raw else 0)
    m_gqa = re.search(r"gqaratio(\d+)|gqa(\d+)", raw)
    gqa_ratio = int(m_gqa.group(1) or m_gqa.group(2)) if m_gqa else 0

    return {
        "arch": arch,
        "role": role,
        "precision": precision,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "split_k": split_k,
        "head_dim": head_dim,
        "q_seqlen": q_seqlen,
        "gqa_ratio": gqa_ratio,
    }


def _op_to_canonical_role(op: Dict[str, Any], default_precision: str = "fp8") -> Tuple[str, str]:
    """Map an L3 DAG operator to (canonical_role, precision)."""
    name = str(op.get("name") or "").lower()
    otype = str(op.get("op_type") or "").lower()
    co_role = str(op.get("co_role") or "").lower()
    params = op.get("params") or {}
    prec = str(params.get("precision") or default_precision or "fp8").lower()
    if prec in ("mxfp4", "fp4"):
        prec = "fp4"
    elif prec in ("bf16", "fp16"):
        prec = "bf16"
    elif prec in ("int4",):
        prec = "int4"
    elif prec in ("int8",):
        prec = "int8"
    else:
        prec = "fp8"

    if co_role:
        return co_role, prec
    if otype in ("gemm", "mla_absorb"):
        return f"gemm_{prec}", prec
    if otype == "mla_attn":
        return "mla_decode", prec
    if otype in ("fmha", "gqa_attn"):
        return "fmha_prefill", prec
    if otype == "fmoe":
        return f"fmoe_{prec}", prec
    if otype == "fmoe_s2":
        return f"fmoe_{prec}_s2", prec
    if otype == "topk":
        return "topk", "bf16"
    if otype in ("comm_ep_dispatch", "comm_ep_combine"):
        return "mori_comm", prec
    if otype in ("comm_allreduce", "comm_tp_allreduce"):
        return "allreduce_rmsnorm", prec
    if "rmsnorm" in name or "norm" in name:
        return "glue_rmsnorm", prec
    if "rope" in name or "kv_append" in name:
        return "glue_rope_kv", prec
    if "align" in name or "layout" in name:
        return "glue_moe_align", prec
    if "sampler" in name or "verify" in name:
        return "glue_sampler", "bf16"
    return "glue_other", prec


def _ensure_v2_catalog_defaults(meta: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Ensure a loaded image_catalog (v1 or v2) has all v2 containers populated.

    Returns (normalized_meta, compat_disclosures).
    """
    out = dict(meta or {})
    loaded_schema = str(out.get("schema") or "")
    compat_disclosures: List[Dict[str, Any]] = []

    if loaded_schema != CATALOG_SCHEMA_V2:
        out.setdefault("compat_schemas", [CATALOG_SCHEMA])
        if loaded_schema == CATALOG_SCHEMA or (out and not loaded_schema):
            compat_disclosures.append(
                _make_disclosure(
                    "L2",
                    CODE_CATALOG_V1_COMPAT_UPGRADE,
                    "fallback",
                    f"Loaded {loaded_schema or 'legacy'} catalog; populated default empty v2 containers for backward compatibility.",
                    affects=["memory_topology", "comm_micro_mechanisms", "stream_event_graph", "memory_patterns", "graph_capture_and_jit"],
                    source="kernel_store.load",
                    severity="info",
                    direction="uncertain",
                )
            )

    if not isinstance(out.get("memory_topology"), dict):
        out["memory_topology"] = {
            "gpu_shift": 40,
            "page_shift_default": 12,
            "channel_interleave_bytes": 256,
            "regions": [],
        }
    else:
        mt = dict(out["memory_topology"])
        mt.setdefault("gpu_shift", 40)
        mt.setdefault("page_shift_default", 12)
        mt.setdefault("channel_interleave_bytes", 256)
        if not isinstance(mt.get("regions"), list):
            mt["regions"] = []
        out["memory_topology"] = mt

    if not isinstance(out.get("comm_micro_mechanisms"), dict):
        out["comm_micro_mechanisms"] = {}
    if not isinstance(out.get("stream_event_graph"), dict):
        out["stream_event_graph"] = {}
    if not isinstance(out.get("kernel_geometry_v2"), dict):
        out["kernel_geometry_v2"] = {"source_precedence": [], "entries": []}
    if not isinstance(out.get("memory_patterns"), dict):
        out["memory_patterns"] = {"entries": []}
    if not isinstance(out.get("graph_capture_and_jit"), dict):
        out["graph_capture_and_jit"] = {"capture_buckets": []}

    raw_disc = out.get("extraction_disclosures")
    existing_entries = raw_disc.get("entries") if isinstance(raw_disc, dict) and isinstance(raw_disc.get("entries"), list) else []
    merged_entries = _merge_disclosures(existing_entries, compat_disclosures)
    out["extraction_disclosures"] = {
        "schema": DISCLOSURE_SCHEMA,
        "count": len(merged_entries),
        "entries": merged_entries,
    }
    return out, compat_disclosures


def _strip_kernel_suffix(name: str) -> str:
    """Strip common binary/container extensions for fallback kernel_id matching."""
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    if not base:
        return ""
    if "::" in base:
        base = base.split("::", 1)[0].strip()
    return re.sub(r"\.(?:co|hsaco|htrb?|cubin|ptx)$", "", base, flags=re.IGNORECASE)


def _index_section_entries(entries: List[Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Build tiered O(1) lookup dictionaries over a catalog section's entries[] list."""
    exact_map: Dict[str, Dict[str, Any]] = {}
    lower_map: Dict[str, Dict[str, Any]] = {}
    base_lower_map: Dict[str, Dict[str, Any]] = {}
    stem_lower_map: Dict[str, Dict[str, Any]] = {}

    for item in entries:
        if not isinstance(item, dict):
            continue
        kid = str(item.get("kernel_id") or "").strip()
        if not kid:
            continue
        exact_map.setdefault(kid, item)
        low = kid.lower()
        lower_map.setdefault(low, item)
        base_low = os.path.basename(kid.replace("\\", "/")).strip().lower()
        if base_low:
            base_lower_map.setdefault(base_low, item)
        stem_low = _strip_kernel_suffix(kid).lower()
        if stem_low:
            stem_lower_map.setdefault(stem_low, item)

    return {
        "exact": exact_map,
        "lower": lower_map,
        "base_lower": base_lower_map,
        "stem_lower": stem_lower_map,
    }


def _lookup_indexed_entry(idx: Dict[str, Dict[str, Dict[str, Any]]], kernel_id: str) -> Optional[Dict[str, Any]]:
    """Look up a kernel entry across exact, case-insensitive, basename, and stripped-suffix tiers."""
    target = str(kernel_id or "").strip()
    if not target:
        return None
    hit = idx["exact"].get(target)
    if hit is None:
        low = target.lower()
        hit = idx["lower"].get(low)
    if hit is None:
        base_low = os.path.basename(target.replace("\\", "/")).strip().lower()
        if base_low:
            hit = idx["base_lower"].get(base_low)
    if hit is None:
        stem_low = _strip_kernel_suffix(target).lower()
        if stem_low:
            hit = idx["stem_lower"].get(stem_low)
    return copy.deepcopy(hit) if hit is not None else None


class KernelStore:
    """In-memory queryable store merging built-in .co assets and uploaded Image Catalog packs."""

    def __init__(
        self,
        entries: Optional[List[KernelStoreEntry]] = None,
        catalog_meta: Optional[Dict[str, Any]] = None,
        compat_disclosures: Optional[List[Dict[str, Any]]] = None,
    ):
        self.entries: List[KernelStoreEntry] = list(entries or [])
        self.catalog_meta: Dict[str, Any] = dict(catalog_meta or {})
        self.compat_disclosures: List[Dict[str, Any]] = list(compat_disclosures or [])
        self._section_index_cache: Dict[str, Tuple[int, int, Dict[str, Dict[str, Dict[str, Any]]]]] = {}

    def _get_section_index(self, section_name: str) -> Optional[Dict[str, Dict[str, Dict[str, Any]]]]:
        sec = self.catalog_meta.get(section_name)
        if not isinstance(sec, dict):
            return None
        entries = sec.get("entries")
        if not isinstance(entries, list):
            return None
        ent_id = id(entries)
        ent_len = len(entries)
        cached = self._section_index_cache.get(section_name)
        if cached is not None and cached[0] == ent_id and cached[1] == ent_len:
            return cached[2]
        idx = _index_section_entries(entries)
        self._section_index_cache[section_name] = (ent_id, ent_len, idx)
        return idx

    @property
    def catalog_schema(self) -> str:
        return str(self.catalog_meta.get("schema") or "")

    @property
    def is_v2_catalog(self) -> bool:
        return self.catalog_schema == CATALOG_SCHEMA_V2

    def lookup_memory_regions(self) -> List[Dict[str, Any]]:
        """Return memory_topology.regions[] from the loaded catalog (empty list if unavailable)."""
        mt = self.catalog_meta.get("memory_topology")
        if not isinstance(mt, dict):
            return []
        regions = mt.get("regions")
        if not isinstance(regions, list):
            return []
        return [copy.deepcopy(r) for r in regions if isinstance(r, dict)]

    def lookup_comm_micro_mechanisms(self) -> Dict[str, Any]:
        """Return comm_micro_mechanisms dict from the loaded catalog (empty dict if unavailable)."""
        cm = self.catalog_meta.get("comm_micro_mechanisms")
        if not isinstance(cm, dict):
            return {}
        return copy.deepcopy(cm)

    def lookup_stream_event_graph(self) -> Dict[str, Any]:
        """Return stream_event_graph dict from the loaded catalog (empty dict if unavailable)."""
        seg = self.catalog_meta.get("stream_event_graph")
        if not isinstance(seg, dict):
            return {}
        return copy.deepcopy(seg)

    def lookup_kernel_geometry(self, kernel_id: str) -> Optional[Dict[str, Any]]:
        """Look up kernel_geometry_v2.entries[] by kernel_id using lazy O(1) index (exact, basename, suffix fallback)."""
        idx = self._get_section_index("kernel_geometry_v2")
        if idx is None:
            return None
        return _lookup_indexed_entry(idx, kernel_id)

    def lookup_kernel_memory_pattern(self, kernel_id: str) -> Optional[Dict[str, Any]]:
        """Look up memory_patterns.entries[] by kernel_id using lazy O(1) index (exact, basename, suffix fallback)."""
        idx = self._get_section_index("memory_patterns")
        if idx is None:
            return None
        return _lookup_indexed_entry(idx, kernel_id)

    def lookup_graph_capture_and_jit(self) -> Dict[str, Any]:
        """Return the full graph_capture_and_jit dict from the loaded catalog (empty dict if absent)."""
        gcj = self.catalog_meta.get("graph_capture_and_jit")
        if not isinstance(gcj, dict):
            return {}
        return copy.deepcopy(gcj)

    def lookup_capture_buckets(self) -> List[int]:
        """Return graph_capture_and_jit.capture_buckets as sorted unique positive ints."""
        gcj = self.catalog_meta.get("graph_capture_and_jit")
        if not isinstance(gcj, dict):
            return []
        buckets = gcj.get("capture_buckets")
        if not isinstance(buckets, list):
            return []
        out: List[int] = []
        for val in buckets:
            try:
                iv = int(val)
            except (TypeError, ValueError):
                continue
            if iv > 0 and iv not in out:
                out.append(iv)
        return sorted(out)

    @classmethod
    def load(cls, catalog_dir: str = "", include_builtin: bool = True) -> "KernelStore":
        entries: List[KernelStoreEntry] = []
        meta: Dict[str, Any] = {}
        compat_disclosures: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Load uploaded Image Catalog first (takes precedence when binaries exist)
        if catalog_dir and os.path.isdir(catalog_dir):
            cat_json = os.path.join(catalog_dir, "image_catalog.json")
            if os.path.isfile(cat_json):
                try:
                    with open(cat_json, "r", encoding="utf-8") as f:
                        loaded_meta = json.load(f)
                    if isinstance(loaded_meta, dict):
                        meta, compat_disclosures = _ensure_v2_catalog_defaults(loaded_meta)
                except Exception:
                    meta = {}
            ks_json = os.path.join(catalog_dir, "kernel_store.json")
            if os.path.isfile(ks_json):
                try:
                    with open(ks_json, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    cid = str(meta.get("catalog_id") or os.path.basename(catalog_dir))
                    raw_entries = raw.get("entries") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                    for item in raw_entries:
                        if not isinstance(item, dict):
                            continue
                        rel_p = str(item.get("rel_path") or "")
                        fn = str(item.get("filename") or os.path.basename(rel_p) or item.get("symbol") or "kernel.co")
                        abs_p = ""
                        has_bin = False
                        for cand_rel in (rel_p, os.path.join("co", fn), fn):
                            if not cand_rel:
                                continue
                            cand_abs = os.path.realpath(os.path.join(catalog_dir, cand_rel))
                            base_real = os.path.realpath(catalog_dir)
                            if cand_abs.startswith(base_real + os.sep) and os.path.isfile(cand_abs):
                                abs_p = cand_abs
                                has_bin = True
                                break
                        inferred = infer_kernel_metadata(fn, str(item.get("symbol") or ""), str(item.get("arch") or meta.get("gfx_arch") or ""))
                        eid = str(item.get("id") or f"{cid}:{fn}:{item.get('symbol', '')}")
                        if eid in seen_ids:
                            continue
                        seen_ids.add(eid)
                        stored_role = str(item.get("role") or "")
                        # Heal legacy catalog entries where cache/metadata/bwd/Philox helpers were misclassified as MLA/FMHA
                        eff_role = stored_role or inferred["role"]
                        if stored_role in ("mla_decode", "mla_decode_mtp") and inferred["role"] in ("glue_rope_kv", "other"):
                            eff_role = inferred["role"]
                        elif stored_role == "fmha_prefill" and inferred["role"] == "other":
                            eff_role = "other"
                        entries.append(
                            KernelStoreEntry(
                                id=eid,
                                filename=fn,
                                arch=str(item.get("arch") or inferred["arch"]),
                                role=eff_role,
                                precision=str(item.get("precision") or inferred["precision"]),
                                source=str(item.get("source") or "aiter_co"),
                                rel_path=rel_p,
                                abs_path=abs_p,
                                has_binary=has_bin,
                                tile_m=int(item.get("tile_m") or inferred["tile_m"]),
                                tile_n=int(item.get("tile_n") or inferred["tile_n"]),
                                tile_k=int(item.get("tile_k") or inferred["tile_k"]),
                                split_k=bool(item.get("split_k", inferred["split_k"])),
                                head_dim=int(item.get("head_dim") or inferred["head_dim"]),
                                q_seqlen=int(item.get("q_seqlen") or inferred["q_seqlen"]),
                                gqa_ratio=int(item.get("gqa_ratio") or inferred["gqa_ratio"]),
                                size_bytes=int(item.get("size_bytes") or (os.path.getsize(abs_p) if has_bin else 0)),
                                sha256=str(item.get("sha256") or ""),
                                symbol=str(item.get("symbol") or ""),
                                catalog_id=cid,
                                max_flat_workgroup_size=int(item.get("max_flat_workgroup_size") or 0),
                                reqd_workgroup_size=[int(x) for x in (item.get("reqd_workgroup_size") or []) if isinstance(x, (int, float))],
                                kernarg_segment_size=int(item.get("kernarg_segment_size") or 0),
                                waves_per_block=int(item.get("waves_per_block") or 0),
                                extra=dict(item.get("extra") or {}) if isinstance(item.get("extra"), dict) else {},
                            )
                        )
                except Exception:
                    pass

        # 2. Load built-in 50 real AITER .co files as baseline fallback
        if include_builtin:
            cdir = default_co_dir()
            if os.path.isdir(cdir):
                for fn in sorted(os.listdir(cdir)):
                    if not fn.endswith((".co", ".hsaco")):
                        continue
                    abs_p = os.path.join(cdir, fn)
                    if not os.path.isfile(abs_p):
                        continue
                    eid = f"builtin:{fn}"
                    if eid in seen_ids:
                        continue
                    seen_ids.add(eid)
                    inferred = infer_kernel_metadata(fn)
                    entries.append(
                        KernelStoreEntry(
                            id=eid,
                            filename=fn,
                            arch=inferred["arch"],
                            role=inferred["role"],
                            precision=inferred["precision"],
                            source="builtin_co",
                            rel_path=fn,
                            abs_path=abs_p,
                            has_binary=True,
                            tile_m=inferred["tile_m"],
                            tile_n=inferred["tile_n"],
                            tile_k=inferred["tile_k"],
                            split_k=inferred["split_k"],
                            head_dim=inferred["head_dim"],
                            q_seqlen=inferred["q_seqlen"],
                            gqa_ratio=inferred["gqa_ratio"],
                            size_bytes=os.path.getsize(abs_p),
                            catalog_id="builtin",
                        )
                    )

        return cls(entries=entries, catalog_meta=meta, compat_disclosures=compat_disclosures)

    def _role_compatible(self, entry_role: str, target_role: str) -> float:
        er = entry_role.lower()
        tr = target_role.lower()
        if er == tr:
            return 1.0
        # fmoe stage1 / fused compatibility
        if tr == "fmoe_fp8" and er in ("fmoe_fp8_s1", "fmoe_fp8"):
            return 0.85
        if tr == "fmoe_fp8_s2" and er in ("fmoe_fp8_s1", "fmoe_fp8"):
            return 0.65
        # gemm skinny vs standard
        if tr.startswith("gemm_") and er.startswith("gemm_"):
            if tr.split("_")[1] == er.split("_")[1]:
                return 0.80
            return 0.30
        if tr == "mla_decode_mtp" and er == "mla_decode":
            return 0.70
        if tr == "allreduce_rmsnorm" and er in ("allreduce_rmsnorm_qnt", "comm_allreduce", "allreduce"):
            return 0.75
        if tr in ("allreduce", "comm_allreduce") and er in ("allreduce_rmsnorm", "allreduce_rmsnorm_qnt", "comm_allreduce", "allreduce"):
            return 0.80
        if tr == "allgather" and er in ("allgather",):
            return 1.0
        if tr == "reduce_scatter" and er in ("reduce_scatter",):
            return 1.0
        if tr == "glue_activation" and er in ("glue_activation",):
            return 1.0
        if tr == "glue_stream" and er in ("glue_stream",):
            return 1.0
        return 0.0

    def _is_stub_entry(self, e: KernelStoreEntry) -> bool:
        """Detect empty/0-VGPR stub binaries (e.g. _gfx950 stubs compiled empty in gfx942 fatbins)."""
        sym_low = str(e.symbol or "").lower()
        fn_low = str(e.filename or "").lower()
        if any(t in sym_low for t in ("flush_icache", "flush_cache")) and (
            "flush_icache" in fn_low or "flush_cache" in fn_low or sym_low.endswith("flush_cacheev") or sym_low.endswith("flush_icacheev")
        ):
            return True
        if isinstance(e.extra, dict) and e.extra.get("is_zero_vgpr_stub"):
            return True
        if e.has_binary and e.abs_path and os.path.isfile(e.abs_path):
            stub_cache = getattr(self, "_stub_path_cache", None)
            if stub_cache is None:
                stub_cache = {}
                self._stub_path_cache = stub_cache
            if e.abs_path not in stub_cache:
                is_stub = False
                try:
                    from .isa_extractor import _extract_all_co_metadata, is_stub_co_metadata
                    ents = _extract_all_co_metadata(e.abs_path)
                    is_stub = is_stub_co_metadata(ents)
                except Exception:
                    is_stub = False
                stub_cache[e.abs_path] = is_stub
            if stub_cache[e.abs_path]:
                return True
        return False

    def select_kernel(
        self,
        arch: str,
        role: str,
        precision: str = "fp8",
        M: int = 16,
        N: int = 0,
        K: int = 0,
        q_seqlen: int = 1,
        head_dim: int = 0,
        op_name: str = "",
    ) -> KernelLookupResult:
        """Shape-aware non-blocking local lookup across built-in and uploaded catalog entries."""
        target_arch = arch.lower().strip()
        target_role = role.lower().strip()
        target_prec = precision.lower().strip() or "fp8"

        best_entry: Optional[KernelStoreEntry] = None
        best_score = -1.0
        best_reason = ""

        for e in self.entries:
            # Architecture gate
            if e.arch != target_arch and e.arch != "shared":
                continue
            r_compat = self._role_compatible(e.role, target_role)
            if r_compat <= 0.0:
                continue
            if self._is_stub_entry(e):
                continue

            score = r_compat * 50.0
            # Exact arch bonus over shared
            score += 12.0 if e.arch == target_arch else 4.0
            # Real local binary bonus vs index-only metadata
            score += 25.0 if e.has_binary else 0.0
            # Uploaded image catalog preferred slightly over builtin when binary exists
            if e.catalog_id != "builtin" and e.has_binary:
                score += 6.0
            # Precision match (also check multi-kernel MORI/FlyDSL TUs containing both bf16 & fp8 kernels)
            extra_kernels_low = " ".join(str(x) for x in ((e.extra or {}).get("kernels") or [])).lower()
            prec_matched = (e.precision == target_prec) or (
                e.source in ("mori_hipcc_jit_co", "flydsl_mlir_jit_co")
                and target_prec in extra_kernels_low
            )
            if prec_matched:
                score += 15.0
            elif target_role.startswith("glue_") or target_role == "topk":
                score += 8.0

            # Shape-aware tile fit for GEMM / FMoE
            reason_parts = [f"role={e.role}"]
            if target_role.startswith("gemm_") or target_role.startswith("fmoe_"):
                if M > 0 and M <= 32:
                    if e.split_k:
                        score += 8.0
                        reason_parts.append("splitK-smallM")
                    if e.tile_m > 0 and e.tile_m <= 80:
                        score += 6.0
                        reason_parts.append(f"tileM={e.tile_m}")
                elif M >= 128:
                    if e.tile_m >= 96:
                        score += 6.0
                        reason_parts.append(f"tileM={e.tile_m}")
                    if not e.split_k:
                        score += 3.0
                if N > 0 and e.tile_n > 0:
                    waste = (math.ceil(N / float(e.tile_n)) * e.tile_n - N) / float(max(N, e.tile_n))
                    score += max(0.0, 5.0 * (1.0 - waste))
            elif target_role.startswith("mla_"):
                hay_mla = f"{e.filename} {e.symbol}".lower()
                if any(
                    bad in hay_mla
                    for bad in (
                        "module_cache", "concat_and_cache", "reshape_and_cache",
                        "mla_metadata", "get_mla_metadata", "pa_metadata", "ps_metadata", "mla_reduce",
                    )
                ):
                    continue
                if any(good in hay_mla for good in ("mla_a8w8", "mla_dec_stage1", "mla_opus", "mla_v4", "mla_a16w16")):
                    score += 15.0
                    reason_parts.append("mla_core")
                if q_seqlen > 1 and e.q_seqlen >= q_seqlen:
                    score += 10.0
                    reason_parts.append(f"qsl={e.q_seqlen}")
                elif q_seqlen <= 1 and e.q_seqlen == 1:
                    score += 8.0
            elif target_role == "fmha_prefill":
                hay_fmha = f"{e.filename} {e.symbol}".lower()
                if "parsephilox" in hay_fmha or re.search(r"(?:^|[^a-z0-9])bwd(?:$|[^a-z0-9])", hay_fmha):
                    continue
                if any(good in hay_fmha for good in ("fwd_hd192", "fwd_hd128", "fmha_fwd", "fmha_v4_fwd", "fmhafwdkernel")):
                    score += 15.0
                    reason_parts.append("fmha_fwd")
                if head_dim > 0 and e.head_dim == head_dim:
                    score += 8.0
                    reason_parts.append(f"hd={e.head_dim}")
            elif target_role == "glue_stream":
                hay = f"{e.filename} {e.symbol}".lower()
                op_low = str(op_name or "").lower()
                if "cat" in op_low and ("catarray" in hay or "_cat" in hay):
                    score += 25.0
                    reason_parts.append("aten=cat")
                elif ("_to" in op_low or "copy" in op_low) and ("copy_kernel" in hay or "direct_copy" in hay):
                    score += 25.0
                    reason_parts.append("aten=copy")
                elif "mul" in op_low and "mulfunctor" in hay:
                    score += 25.0
                    reason_parts.append("aten=mul")
                elif "add" in op_low and "cudafunctor_add" in hay:
                    score += 25.0
                    reason_parts.append("aten=add")
            elif target_role == "glue_activation":
                hay = f"{e.filename} {e.symbol}".lower()
                op_low = str(op_name or "").lower()
                if "swiglu" in op_low and "swiglu" in hay:
                    score += 25.0
                    reason_parts.append("act=swiglu")
                elif "silu" in op_low and "silu" in hay:
                    score += 20.0
                    reason_parts.append("act=silu")
                if "module_activation" in hay or "swiglu_act_and_mul" in hay:
                    score += 10.0
                    reason_parts.append("aiter=swiglu_act_and_mul")
                if "kernelidev" in hay:
                    score -= 10.0
                    reason_parts.append("fp64-penalty")
            elif target_role == "mori_comm":
                extra_ks = " ".join(str(x) for x in ((e.extra or {}).get("kernels") or []))
                hay = f"{e.filename} {e.symbol} {extra_ks}".lower()
                op_low = str(op_name or "").lower()
                is_umbp = "gatherfragments" in hay or "umbp" in hay
                is_host_noise = (not e.has_binary) and any(
                    k in hay
                    for k in ("_mori_log_logger", "log_logger", "_zzn", "epdispatchcombinehandle", "epdispatchcombineconfig")
                )
                is_flydsl_entry = (e.source == "flydsl_mlir_jit_co") or ("flydsl" in hay)
                is_flydsl_op = ("flydsl" in op_low) or ("megamoe" in op_low)
                is_ep_disp = any(k in hay for k in ("epdispatch", "ep_dispatch", "dispatch_intra", "dispatch_inter"))
                is_ep_comb = any(k in hay for k in ("epcombine", "ep_combine", "combine_intra", "combine_inter"))
                if is_umbp:
                    score -= 35.0
                    reason_parts.append("umbp-penalty")
                if is_host_noise:
                    score -= 60.0
                    reason_parts.append("host-noise-penalty")
                if is_ep_disp or is_ep_comb:
                    score += 18.0
                    reason_parts.append("mori-ep-kernel")
                if "dispatch" in op_low:
                    if is_ep_disp or "dispatch" in hay:
                        score += 30.0
                        reason_parts.append("phase=dispatch")
                    elif is_ep_comb and not is_ep_disp:
                        score -= 20.0
                elif "combine" in op_low:
                    if is_ep_comb or "combine" in hay:
                        score += 30.0
                        reason_parts.append("phase=combine")
                    elif is_ep_disp and not is_ep_comb:
                        score -= 20.0
                if is_flydsl_op:
                    if is_flydsl_entry:
                        score += 28.0
                        reason_parts.append("flydsl-mlir-jit")
                    else:
                        score -= 10.0
                        reason_parts.append("non-flydsl-penalty")
                elif "mori" in op_low:
                    if e.source == "mori_hipcc_jit_co":
                        score += 20.0
                        reason_parts.append("hipcc-jit-dwarf")
                    elif is_flydsl_entry:
                        score -= 10.0
                        reason_parts.append("flydsl-deprioritized")
                else:
                    if e.source == "mori_hipcc_jit_co":
                        score += 12.0
                        reason_parts.append("hipcc-jit-dwarf")
                    elif is_flydsl_entry:
                        score += 4.0
                        reason_parts.append("flydsl-alt")

            if score > best_score:
                best_score = score
                best_entry = e
                best_reason = ", ".join(reason_parts)

        if best_entry is None:
            return KernelLookupResult(
                op_name=op_name or target_role,
                role=target_role,
                arch=target_arch,
                precision=target_prec,
                match_tier="missing_co",
                score=0.0,
                entry=None,
                reason="No matching kernel in local KernelStore; using synthetic/analytical fallback",
            )

        if not best_entry.has_binary:
            tier = "index_only"
            reason = f"Indexed in {best_entry.catalog_id} ({best_entry.source}) without local .co binary; backfill via Tier-2"
        else:
            # Exact vs approx tile distinction
            is_exact_role = best_entry.role == target_role
            best_extra_ks_low = " ".join(str(x) for x in ((best_entry.extra or {}).get("kernels") or [])).lower()
            is_exact_prec = (
                best_entry.precision == target_prec
                or (
                    best_entry.source in ("mori_hipcc_jit_co", "flydsl_mlir_jit_co")
                    and target_prec in best_extra_ks_low
                )
                or target_role.startswith("glue_")
                or target_role == "topk"
            )
            tile_mismatch = (
                target_role.startswith("gemm_")
                and M > 0
                and M <= 16
                and best_entry.tile_m >= 128
                and not best_entry.split_k
            )
            if is_exact_role and is_exact_prec and not tile_mismatch:
                tier = "exact_co"
                reason = f"Exact binary match ({best_reason})"
            else:
                tier = "approx_tile_co"
                reason = f"Approx template .co ({best_reason}); extrapolated across shape"

        return KernelLookupResult(
            op_name=op_name or target_role,
            role=target_role,
            arch=target_arch,
            precision=target_prec,
            match_tier=tier,
            score=best_score,
            entry=best_entry,
            reason=reason,
        )

    def audit_execution_graph(
        self,
        exec_graph: Dict[str, Any],
        arch: str = "gfx942",
        M_sample: int = 16,
        default_precision: str = "fp8",
    ) -> Dict[str, Any]:
        """Audit every unique operator in an L3 execution graph against the local KernelStore."""
        seen_names: set[str] = set()
        unique_ops: List[Dict[str, Any]] = []
        for bucket in ("moe_layer_ops", "dense_layer_ops", "tail_ops", "mtp_draft_ops"):
            for op in exec_graph.get(bucket, []) or []:
                if not isinstance(op, dict):
                    continue
                nm = str(op.get("name") or op.get("op_id") or "")
                if not nm or nm in seen_names:
                    continue
                seen_names.add(nm)
                unique_ops.append(op)

        matches: List[Dict[str, Any]] = []
        missing_requests: List[Dict[str, Any]] = []
        counts = {"exact_co": 0, "approx_tile_co": 0, "index_only": 0, "missing_co": 0}

        for op in unique_ops:
            # Composite sub-layer proxy (e.g. MTP decoder layer reusing the full MoE decoder layer)
            # is covered by the referenced layer's bound kernels, not a single standalone `.co`.
            if op.get("is_composite_layer") or str(op.get("name") or "") == "mtp_decoder_layer_proxy":
                counts["exact_co"] = counts.get("exact_co", 0) + 1
                matches.append(
                    {
                        "op_name": str(op.get("name") or "mtp_decoder_layer_proxy"),
                        "role": str(op.get("co_role") or "composite_layer"),
                        "arch": arch,
                        "precision": default_precision,
                        "match_tier": "exact_co",
                        "score": 100.0,
                        "co_filename": f"composite:{op.get('reuses_layer_kind') or 'moe'}_layer",
                        "co_path": "",
                        "co_symbol": "",
                        "source": "composite_layer_reuse",
                        "catalog_id": str(self.catalog_meta.get("catalog_id") or "builtin"),
                        "has_binary": True,
                        "tile": [0, 0, 0],
                        "reason": f"Composite layer reusing {op.get('reuses_layer_kind') or 'moe'} layer kernels",
                    }
                )
                continue
            role, prec = _op_to_canonical_role(op, default_precision=default_precision)
            params = op.get("params") or {}
            N = int(params.get("N") or params.get("moe_inter_local") or 0)
            K = int(params.get("K") or params.get("H") or 0)
            hd = int(params.get("qk_nope", 0) or 0) + int(params.get("qk_rope", 0) or 0)
            res = self.select_kernel(
                arch=arch,
                role=role,
                precision=prec,
                M=M_sample,
                N=N,
                K=K,
                head_dim=hd,
                op_name=str(op.get("name") or role),
            )
            counts[res.match_tier] = counts.get(res.match_tier, 0) + 1
            matches.append(res.to_dict())
            if res.match_tier in ("missing_co", "index_only", "approx_tile_co"):
                missing_requests.append(
                    {
                        "op_name": res.op_name,
                        "op_type": str(op.get("op_type") or ""),
                        "role": role,
                        "precision": prec,
                        "arch": arch,
                        "match_tier": res.match_tier,
                        "sample_shape": {"M": M_sample, "N": N, "K": K, "head_dim": hd},
                        "current_fallback": res.entry.filename if res.entry else "synthetic_htr",
                        "suggested_source": (
                            "triton_aot"
                            if role.startswith("glue_")
                            else ("hipcc" if role == "mori_comm" else "aiter_co")
                        ),
                    }
                )

        total = max(1, len(unique_ops))
        return {
            "arch": arch,
            "catalog_id": str(self.catalog_meta.get("catalog_id") or "builtin"),
            "image_ref": str(self.catalog_meta.get("image_ref") or "builtin-50-aiter-co"),
            "store_total_entries": len(self.entries),
            "store_binary_entries": sum(1 for e in self.entries if e.has_binary),
            "unique_dag_ops": len(unique_ops),
            "counts": counts,
            "real_binary_coverage_pct": round(
                100.0 * (counts["exact_co"] + counts["approx_tile_co"]) / float(total), 1
            ),
            "exact_coverage_pct": round(100.0 * counts["exact_co"] / float(total), 1),
            "matches": matches,
            "missing_requests": missing_requests,
        }


# ---------------------------------------------------------------------------
# Unified Host-Launch Spec Loader & Lookup Helpers (Compute + IO)
# Consumed by L3 dryrun_tracer (`compute_l3_launch_geometry`) & L2 cfg_inspector.
# ---------------------------------------------------------------------------
_HOST_SPECS_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _load_io_ground_truth_fallback() -> Dict[str, Any]:
    gt_path = os.path.join(MODULE_DIR, "config", "io_image_ground_truth.json")
    if not os.path.isfile(gt_path):
        return {}
    try:
        with open(gt_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_host_launch_specs(catalog_dir: str = "", include_io_ground_truth: bool = True) -> Dict[str, Any]:
    """Load extracted Compute + IO `host_launch_specs` from the active Image Catalog (with optional IO ground-truth merge)."""
    eff_dir = (catalog_dir or os.environ.get("HSIM_IMAGE_CATALOG_DIR") or "").strip()
    cache_key = f"{eff_dir}|gt={int(include_io_ground_truth)}"
    cat_path = os.path.join(eff_dir, "image_catalog.json") if (eff_dir and os.path.isdir(eff_dir)) else ""
    mtime = os.path.getmtime(cat_path) if (cat_path and os.path.isfile(cat_path)) else -1.0

    cached = _HOST_SPECS_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    specs: Dict[str, Any] = {"schema": "hsim.host_launch_specs.v1", "io": {}, "compute": {}, "catalog_id": ""}
    if cat_path and os.path.isfile(cat_path):
        try:
            with open(cat_path, "r", encoding="utf-8") as f:
                cat = json.load(f)
            if isinstance(cat, dict):
                specs["catalog_id"] = str(cat.get("catalog_id") or os.path.basename(eff_dir))
                hls = cat.get("host_launch_specs")
                if isinstance(hls, dict):
                    specs["io"] = dict(hls.get("io") or {})
                    specs["compute"] = dict(hls.get("compute") or {})
        except Exception:
            pass

    if include_io_ground_truth:
        gt = _load_io_ground_truth_fallback()
        if isinstance(gt, dict):
            io_sec = specs.setdefault("io", {})
            if not (isinstance(io_sec.get("flydsl_megamoe"), dict) and (io_sec["flydsl_megamoe"].get("dispatch") or io_sec["flydsl_megamoe"].get("combine"))):
                ft = gt.get("flydsl_megamoe_tuning")
                if isinstance(ft, dict) and (ft.get("dispatch") or ft.get("combine")):
                    io_sec["flydsl_megamoe"] = {
                        "present": True,
                        "files": ["io_image_ground_truth.json"],
                        "dispatch": list(ft.get("dispatch") or []),
                        "combine": list(ft.get("combine") or []),
                    }
            hlp = gt.get("host_launch_params")
            if isinstance(hlp, dict):
                if not (isinstance(io_sec.get("mori_ep"), dict) and io_sec["mori_ep"].get("block_num_default")):
                    gt_mori = hlp.get("mori_ep")
                    if isinstance(gt_mori, dict) and gt_mori.get("block_num_default"):
                        merged = dict(io_sec.get("mori_ep") or {})
                        merged.update({k: v for k, v in gt_mori.items() if v})
                        merged["present"] = True
                        io_sec["mori_ep"] = merged
                if not (isinstance(io_sec.get("custom_all_reduce"), dict) and io_sec["custom_all_reduce"].get("max_blocks")):
                    gt_ar = hlp.get("custom_all_reduce")
                    if isinstance(gt_ar, dict) and (gt_ar.get("max_blocks") or gt_ar.get("threads_per_block")):
                        merged = dict(io_sec.get("custom_all_reduce") or {})
                        merged.update({k: v for k, v in gt_ar.items() if v})
                        merged["present"] = True
                        io_sec["custom_all_reduce"] = merged

    _HOST_SPECS_CACHE[cache_key] = (mtime, specs)
    return specs


def lookup_mori_launch_config(
    phase: str = "dispatch",
    ngpu: int = 8,
    batch_tokens: int = 16,
    catalog_dir: str = "",
    host_specs: Optional[Dict[str, Any]] = None,
    hidden_dim: int = 7168,
    dtype: str = "bf16",
    kernel_type: str = "",
    arch: str = "",
) -> Optional[Dict[str, Any]]:
    """Resolve real MORI-EP / FlyDSL MegaMoE launch geometry (CTAs, warps/block, threads/block) from extracted host specs."""
    specs = host_specs if isinstance(host_specs, dict) else load_host_launch_specs(catalog_dir)
    io_sec = specs.get("io") if isinstance(specs, dict) else {}
    if not isinstance(io_sec, dict):
        return None

    mori = io_sec.get("mori_ep") if isinstance(io_sec.get("mori_ep"), dict) else {}
    is_combine = "combine" in str(phase or "").lower()
    phase_key = "combine" if is_combine else "dispatch"
    is_prefill = batch_tokens > 128
    dt_norm = str(dtype or "bf16").lower().strip()
    if dt_norm in ("float8", "fp8_e4m3", "fp8_fnuz", "fp8_ocp"):
        dt_norm = "fp8"
    elif dt_norm in ("bfloat16", "fp16", "float16"):
        dt_norm = "bf16"
    elif dt_norm in ("mxfp4", "nvfp4"):
        dt_norm = "fp4"
    arch_norm = str(arch or "").lower().strip()

    # Priority 1: Real extracted MORI tuning_configs/*.json tables (measured per-arch/EP/token-bucket optima)
    tt = mori.get("tuning_tables") if isinstance(mori.get("tuning_tables"), dict) else {}
    t_rows = tt.get(phase_key) if isinstance(tt, dict) else None
    if isinstance(t_rows, list) and t_rows:
        want_kt = str(kernel_type or "").strip()
        if not want_kt:
            if ngpu <= 8:
                want_kt = "IntraNodeLL" if batch_tokens <= 128 else "IntraNode"
            else:
                want_kt = "InterNodeV1LL" if batch_tokens <= 128 else "InterNodeV1"
        cands = []
        for r in t_rows:
            if not isinstance(r, dict):
                continue
            bn = int(r.get("block_num") or 0)
            wpb = int(r.get("warp_num_per_block") or r.get("warp_per_block") or 0)
            if bn <= 0 or wpb <= 0:
                continue
            r_arch = str(r.get("gpu_arch") or "").lower()
            r_ep = int(r.get("ep_size") or 0)
            r_h = int(r.get("hidden_dim") or 0)
            r_kt = str(r.get("kernel_type") or "")
            r_dt = str(r.get("dtype") or "").lower()
            r_tok = int(r.get("num_tokens") or 0)
            # Match preference score (lower sort key is better)
            arch_pen = 0 if (not arch_norm or r_arch == arch_norm) else 1
            ep_pen = 0 if (r_ep == ngpu) else (1 if (r_ep > 0 and ngpu <= 8 and r_ep <= 8) else 2)
            h_pen = 0 if (hidden_dim <= 0 or r_h == hidden_dim) else 1
            kt_pen = 0 if r_kt == want_kt else (1 if (ngpu <= 8 and r_kt in ("IntraNode", "IntraNodeLL")) else 2)
            dt_pen = 0 if (r_dt == dt_norm or (dt_norm == "fp8" and r_dt.startswith("fp8"))) else 1
            # Prefer smallest bucket >= batch_tokens, otherwise largest bucket below
            tok_under_pen = 0 if (r_tok >= batch_tokens) else 1
            tok_dist = abs(r_tok - int(batch_tokens))
            cands.append(((arch_pen, ep_pen, kt_pen, h_pen, dt_pen, tok_under_pen, tok_dist), r))
        if cands:
            cands.sort(key=lambda pair: pair[0])
            best = cands[0][1]
            ctas = int(best["block_num"])
            eff_warps = max(1, min(16, int(best.get("warp_num_per_block") or best.get("warp_per_block") or 4)))
            return {
                "ctas": ctas,
                "waves_per_block": eff_warps,
                "threads_per_block": eff_warps * 64,
                "shmem_heap_gb": float(mori.get("shmem_heap_gb") or 0.0),
                "rdma_block_num": int(best.get("rdma_block_num") or 0),
                "kernel_type": str(best.get("kernel_type") or ""),
                "matched_tokens": int(best.get("num_tokens") or 0),
                "matched_dtype": str(best.get("dtype") or ""),
                "matched_hidden_dim": int(best.get("hidden_dim") or 0),
                "matched_ep_size": int(best.get("ep_size") or 0),
                "measured_latency_us": float(best.get("latency_us") or 0.0),
                "measured_bandwidth_gbps": float(best.get("bandwidth_gbps") or 0.0),
                "source": "image_mori_tuning_json",
                "detail": (
                    f"mori_tuning({best.get('gpu_arch')}/{best.get('gpu_model') or ''}/{best.get('kernel_type')} "
                    f"ep{best.get('ep_size')} {best.get('dtype')} H={best.get('hidden_dim')} "
                    f"tok={best.get('num_tokens')}: block_num={ctas}, warps={eff_warps})"
                ),
            }

    # Priority 2: Direct MORI host-code config (`moriep.py` / `dispatch_combine.py` / C++ headers)
    if mori.get("present"):
        ctas = 0
        warps = int(mori.get("warp_num_per_block") or 0)
        cfg_mode = mori.get("configs_by_mode") if isinstance(mori.get("configs_by_mode"), dict) else {}
        if ngpu <= 8:
            mode_order = ("intranode", "prefill", "default", "low_latency", "internode") if is_prefill else ("intranode", "decode", "low_latency", "default", "internode")
        else:
            mode_order = ("internode", "prefill", "low_latency", "default", "intranode") if is_prefill else ("low_latency", "internode", "decode", "default", "intranode")
        picked_mode = ""
        for mk in mode_order:
            mc = cfg_mode.get(mk)
            if isinstance(mc, dict) and int(mc.get("block_num") or 0) > 0:
                ctas = int(mc["block_num"])
                if int(mc.get("warp_num_per_block") or 0) > 0:
                    warps = int(mc["warp_num_per_block"])
                picked_mode = mk
                break
        if ctas <= 0:
            ctas = int((mori.get("block_num_combine") if is_combine else mori.get("block_num_dispatch")) or mori.get("block_num_default") or 0)
        if ctas > 0:
            eff_warps = max(1, min(16, warps if warps > 0 else 4))
            return {
                "ctas": ctas,
                "waves_per_block": eff_warps,
                "threads_per_block": eff_warps * 64,
                "shmem_heap_gb": float(mori.get("shmem_heap_gb") or 0.0),
                "rdma_block_num": int(mori.get("rdma_block_num") or 0),
                "source": "image_host_mori",
                "detail": f"mori_ep({picked_mode or 'default'}: block_num={ctas}, warps={eff_warps})",
            }

    # Priority 3: MORI v2 Python schedules
    v2s = mori.get("v2_schedules") if isinstance(mori.get("v2_schedules"), dict) else {}
    scheds = v2s.get("schedules") if isinstance(v2s.get("schedules"), dict) else {}
    if scheds:
        pref_keys = ("_MI355X_SCHEDULE", "_MI325X_SCHEDULE", "_MI308X_SCHEDULE") if "950" in arch_norm else ("_MI325X_SCHEDULE", "_MI308X_SCHEDULE", "_MI355X_SCHEDULE")
        for sk in (*pref_keys, *sorted(scheds.keys())):
            rows = scheds.get(sk)
            if isinstance(rows, list) and rows:
                picked = next((r for r in rows if r.get("max_tokens") is None or int(r["max_tokens"]) >= batch_tokens), rows[-1])
                ctas = int(picked["combine_block_num"] if is_combine else picked["dispatch_block_num"])
                eff_warps = max(1, min(16, int(picked["combine_warp_num_per_block"] if is_combine else picked["dispatch_warp_num_per_block"])))
                return {
                    "ctas": ctas,
                    "waves_per_block": eff_warps,
                    "threads_per_block": eff_warps * 64,
                    "source": "image_mori_v2_schedule",
                    "detail": f"mori_v2({sk}, max_tok={picked.get('max_tokens')}: block_num={ctas}, warps={eff_warps})",
                }

    # Priority 4: FlyDSL MegaMoE tuning JSON bucket (exact token-bucket match)
    flydsl = io_sec.get("flydsl_megamoe") if isinstance(io_sec.get("flydsl_megamoe"), dict) else {}
    rows = flydsl.get("combine" if is_combine else "dispatch") if isinstance(flydsl, dict) else None
    if isinstance(rows, list) and rows:
        best_row = None
        best_dist = 10**12
        for r in rows:
            if not isinstance(r, dict):
                continue
            bn = int(r.get("block_num") or r.get("num_blocks") or r.get("ctas") or 0)
            if bn <= 0:
                continue
            tok_bucket = int(r.get("tokens") or r.get("num_tokens") or r.get("max_tokens") or r.get("bs") or 0)
            dist = abs(tok_bucket - int(batch_tokens)) if tok_bucket > 0 else 10**6
            if dist < best_dist:
                best_dist = dist
                best_row = r
        if best_row is not None:
            ctas = int(best_row.get("block_num") or best_row.get("num_blocks") or best_row.get("ctas"))
            warps = int(best_row.get("warp_num_per_block") or best_row.get("warps") or 4)
            eff_warps = max(1, min(16, warps))
            return {
                "ctas": ctas,
                "waves_per_block": eff_warps,
                "threads_per_block": eff_warps * 64,
                "source": "image_flydsl_tuning",
                "detail": f"flydsl_tuning(block_num={ctas}, warps={eff_warps}, tokens={best_row.get('tokens', best_row.get('num_tokens', '?'))})",
            }

    return None


def lookup_allreduce_launch_config(
    msg_bytes: int = 0,
    ngpu: int = 8,
    catalog_dir: str = "",
    host_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve real AITER/SGLang Custom All-Reduce launch geometry (blocks, threads, 1-stage vs 2-stage)."""
    specs = host_specs if isinstance(host_specs, dict) else load_host_launch_specs(catalog_dir)
    io_sec = specs.get("io") if isinstance(specs, dict) else {}
    ar = io_sec.get("custom_all_reduce") if isinstance(io_sec, dict) else None
    if not isinstance(ar, dict) or not ar.get("present"):
        return None
    max_b = int(ar.get("max_blocks") or 0)
    thrs = int(ar.get("threads_per_block") or 0)
    if max_b <= 0 and thrs <= 0:
        return None
    ctas = max_b if max_b > 0 else min(64, max(8, ngpu * 4))
    tpb = thrs if thrs > 0 else 512
    thresh = int(ar.get("two_stage_threshold_bytes") or 0)
    stage_mode = "2stage" if (thresh > 0 and msg_bytes > thresh) else ("1stage" if thresh > 0 else "auto")
    return {
        "ctas": ctas,
        "threads_per_block": tpb,
        "waves_per_block": max(1, tpb // 64),
        "stage_mode": stage_mode,
        "two_stage_threshold_bytes": thresh,
        "source": "image_host_allreduce",
        "detail": f"custom_all_reduce(blocks={ctas}, threads={tpb}, stage={stage_mode})",
    }


def lookup_aiter_gemm_rule(
    M: int,
    N: int,
    K: int,
    catalog_dir: str = "",
    host_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Find best matching AITER tuned GEMM CSV rule `(splitK, block_m, kernel_name)` for `(M, N, K)`."""
    specs = host_specs if isinstance(host_specs, dict) else load_host_launch_specs(catalog_dir)
    comp = specs.get("compute") if isinstance(specs, dict) else {}
    ag = comp.get("aiter_gemm") if isinstance(comp, dict) else None
    rules = ag.get("rules") if isinstance(ag, dict) else None
    if not isinstance(rules, list) or not rules:
        return None

    best = None
    best_score = -1.0
    for r in rules:
        if not isinstance(r, dict):
            continue
        rn, rk, rm = int(r.get("n") or 0), int(r.get("k") or 0), int(r.get("m") or 0)
        if rn != N or rk != K:
            continue
        dist = abs(rm - M)
        score = 1000.0 - float(dist)
        if rm == M:
            score += 500.0
        if score > best_score:
            best_score = score
            best = r
    if best is None:
        return None
    sk = int(best.get("splitk") or 0)
    bm = int(best.get("block_m") or 0)
    kname = str(best.get("kernel_name") or "")
    if sk <= 0 and bm <= 0 and not kname:
        return None
    return {
        "split_k": max(1, sk) if sk > 0 else 0,
        "block_m": bm,
        "kernel_name": kname,
        "matched_m": int(best.get("m") or 0),
        "source": "image_aiter_tuned_csv",
        "detail": f"tuned_gemm(M={best.get('m')},N={N},K={K},splitK={sk or 1})",
    }


def lookup_aiter_fmoe_rule(
    M: int,
    H: int,
    inter_dim: int,
    experts: int = 0,
    topk: int = 0,
    catalog_dir: str = "",
    host_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Find best matching AITER tuned FMoE CSV / host rule `(block_m, ksplit, run_1stage, kernel_name)`."""
    specs = host_specs if isinstance(host_specs, dict) else load_host_launch_specs(catalog_dir)
    comp = specs.get("compute") if isinstance(specs, dict) else {}
    af = comp.get("aiter_fmoe") if isinstance(comp, dict) else {}
    fmh = comp.get("fused_moe_host") if isinstance(comp, dict) else {}

    rules = af.get("rules") if isinstance(af, dict) else None
    if isinstance(rules, list) and rules:
        best = None
        best_score = -1.0
        for r in rules:
            if not isinstance(r, dict):
                continue
            rmd = int(r.get("model_dim") or 0)
            rid = int(r.get("inter_dim") or 0)
            rtok = int(r.get("token") or 0)
            score = 0.0
            if rmd > 0 and rmd == H:
                score += 400.0
            elif rmd > 0:
                continue
            if rid > 0 and rid == inter_dim:
                score += 400.0
            elif rid > 0:
                continue
            if experts > 0 and int(r.get("expert") or 0) == experts:
                score += 100.0
            if topk > 0 and int(r.get("topk") or 0) == topk:
                score += 50.0
            score -= min(300.0, float(abs(rtok - M)))
            if score > best_score:
                best_score = score
                best = r
        if best is not None:
            return {
                "block_m": int(best.get("block_m") or af.get("median_block_m") or 0),
                "ksplit": int(best.get("ksplit") or 0),
                "run_1stage": best.get("run_1stage"),
                "kernel_name": str(best.get("kernel_name") or ""),
                "source": "image_aiter_tuned_csv",
                "detail": f"tuned_fmoe(tok={best.get('token')},block_m={best.get('block_m')},ksplit={best.get('ksplit')})",
            }

    # Fallback to CSV median_block_m or FusedMoE Python host default
    med_bm = int(af.get("median_block_m") or 0) if isinstance(af, dict) else 0
    if med_bm > 0:
        return {
            "block_m": med_bm,
            "ksplit": 0,
            "run_1stage": 0 if af.get("default_2stage") else None,
            "kernel_name": "",
            "source": "image_aiter_tuned_csv",
            "detail": f"tuned_fmoe_median(block_m={med_bm})",
        }
    if isinstance(fmh, dict) and fmh.get("present") and int(fmh.get("default_block_m") or 0) > 0:
        return {
            "block_m": int(fmh["default_block_m"]),
            "ksplit": int(fmh.get("ksplit_default") or 0),
            "run_1stage": None,
            "kernel_name": "",
            "source": "image_host_fmoe",
            "detail": f"fused_moe_host(block_m={fmh['default_block_m']})",
        }
    return None


def lookup_mla_launch_config(
    M: int = 16,
    seq_len: int = 2048,
    catalog_dir: str = "",
    host_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve real MLA / FlashAttention host launch config (`num_kv_splits`, `page_size`, `threads_per_block`)."""
    specs = host_specs if isinstance(host_specs, dict) else load_host_launch_specs(catalog_dir)
    comp = specs.get("compute") if isinstance(specs, dict) else {}
    mla = comp.get("mla_attention") if isinstance(comp, dict) else None
    if not isinstance(mla, dict) or not mla.get("present"):
        return None
    kv_s = int(mla.get("num_kv_splits_default") or 0)
    max_s = int(mla.get("max_kv_splits") or 0)
    tpb = int(mla.get("threads_per_block") or 0)
    ps = int(mla.get("page_size") or 0)
    if kv_s <= 0 and max_s <= 0 and tpb <= 0:
        return None
    eff_splits = kv_s if kv_s > 0 else max(1, min(max_s or 16, math.ceil(seq_len / 512.0)))
    if M > 64:
        eff_splits = 1
    elif max_s > 0:
        eff_splits = min(eff_splits, max_s)
    return {
        "num_kv_splits": eff_splits,
        "page_size": ps,
        "threads_per_block": tpb,
        "source": "image_aiter_mla_host",
        "detail": f"mla_host(num_kv_splits={eff_splits}, threads={tpb or 'auto'}, page_size={ps or 'auto'})",
    }


def lookup_elementwise_threads(
    op_name: str = "",
    op_type: str = "",
    catalog_dir: str = "",
    host_specs: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[int, str]]:
    """Resolve real threads_per_block for RMSNorm / RoPE / TopK / Quant from extracted host code."""
    specs = host_specs if isinstance(host_specs, dict) else load_host_launch_specs(catalog_dir)
    comp = specs.get("compute") if isinstance(specs, dict) else {}
    ew = comp.get("elementwise_host") if isinstance(comp, dict) else None
    if not isinstance(ew, dict):
        return None
    low = f"{op_name} {op_type}".lower()
    if "topk" in low and int(ew.get("topk_threads_per_block") or 0) > 0:
        t = int(ew["topk_threads_per_block"])
        return t, f"elementwise_host(topk_threads={t})"
    if ("rmsnorm" in low or "norm" in low) and int(ew.get("rmsnorm_threads_per_block") or 0) > 0:
        t = int(ew["rmsnorm_threads_per_block"])
        return t, f"elementwise_host(rmsnorm_threads={t})"
    if ("rope" in low or "rotary" in low) and int(ew.get("rope_threads_per_block") or 0) > 0:
        t = int(ew["rope_threads_per_block"])
        return t, f"elementwise_host(rope_threads={t})"
    if "quant" in low and int(ew.get("quant_threads_per_block") or 0) > 0:
        t = int(ew["quant_threads_per_block"])
        return t, f"elementwise_host(quant_threads={t})"
    return None

