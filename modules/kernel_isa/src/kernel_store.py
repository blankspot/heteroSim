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

import json
import math
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .gpu_registry import (
    GPU_REGISTRY,
    MODULE_DIR,
    REPO_ROOT,
    default_co_dir,
    default_manifest_path,
    resolve_co_path,
)

CATALOG_SCHEMA = "hsim.image_catalog.v1"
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

    # Precision
    if any(k in raw for k in ("mxfp4", "fp4", "f4gemm", "f4f6")):
        precision = "fp4"
    elif any(k in raw for k in ("fp6", "f6gemm", "f6f4")):
        precision = "fp6"
    elif any(k in raw for k in ("int4", "i4")):
        precision = "int4"
    elif any(k in raw for k in ("fp8", "f8_", "a8w8", "i8fp8", "fp8gemm")):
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
            "allreduce",
            "all_reduce",
            "fused_ar_",
            "qr_all_reduce",
            "nccldevkernel_allreduce",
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
            "nccldevkernel_allgather",
            "nccldevkernel_reducescatter",
            "nccldevkernel_broadcast",
        )
    ):
        role = "mori_comm"
    elif "rccl" in raw or "nccldevkernel" in raw:
        role = "comm_allreduce"
    elif "mla" in raw:
        m_qs = re.search(r"qseqlen(\d+)", raw)
        qsl = int(m_qs.group(1)) if m_qs else 1
        role = "mla_decode_mtp" if qsl > 1 else "mla_decode"
    elif "fmha" in raw or "fwd_hd" in raw or "flash_attn" in raw:
        role = "fmha_prefill"
    elif re.search(r"(?:^|[^a-z])pa_", raw) or "paged_attn" in raw or "paged_attention" in raw or "reduce_pa" in raw:
        role = "paged_attn"
    elif "fmoe" in raw or "fused_moe" in raw or "moe_stage" in raw:
        if "stage2" in raw or "2stages" in raw or "s2" in raw:
            role = f"fmoe_{precision}_s2" if precision in ("fp8", "bf16", "int4", "int8") else "fmoe_fp8_s2"
        elif "stage1" in raw:
            role = f"fmoe_{precision}_s1"
        else:
            role = f"fmoe_{precision}" if precision in ("fp8", "bf16", "int4", "int8") else "fmoe_fp8"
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
    elif any(k in raw for k in ("quant", "dequant", "per_token_group_quant", "scaled_fp8", "silu_and_mul", "gelu_and_mul")):
        role = "glue_quant"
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
    if otype == "comm_allreduce":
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


class KernelStore:
    """In-memory queryable store merging built-in .co assets and uploaded Image Catalog packs."""

    def __init__(self, entries: Optional[List[KernelStoreEntry]] = None, catalog_meta: Optional[Dict[str, Any]] = None):
        self.entries: List[KernelStoreEntry] = list(entries or [])
        self.catalog_meta: Dict[str, Any] = dict(catalog_meta or {})

    @classmethod
    def load(cls, catalog_dir: str = "", include_builtin: bool = True) -> "KernelStore":
        entries: List[KernelStoreEntry] = []
        meta: Dict[str, Any] = {}
        seen_ids: set[str] = set()

        # 1. Load uploaded Image Catalog first (takes precedence when binaries exist)
        if catalog_dir and os.path.isdir(catalog_dir):
            cat_json = os.path.join(catalog_dir, "image_catalog.json")
            if os.path.isfile(cat_json):
                try:
                    with open(cat_json, "r", encoding="utf-8") as f:
                        meta = json.load(f)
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
                        entries.append(
                            KernelStoreEntry(
                                id=eid,
                                filename=fn,
                                arch=str(item.get("arch") or inferred["arch"]),
                                role=str(item.get("role") or inferred["role"]),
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

        return cls(entries=entries, catalog_meta=meta)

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
        if tr == "allreduce_rmsnorm" and er in ("allreduce_rmsnorm_qnt", "comm_allreduce"):
            return 0.75
        return 0.0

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

            score = r_compat * 50.0
            # Exact arch bonus over shared
            score += 12.0 if e.arch == target_arch else 4.0
            # Real local binary bonus vs index-only metadata
            score += 25.0 if e.has_binary else 0.0
            # Uploaded image catalog preferred slightly over builtin when binary exists
            if e.catalog_id != "builtin" and e.has_binary:
                score += 6.0
            # Precision match
            if e.precision == target_prec:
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
                if q_seqlen > 1 and e.q_seqlen >= q_seqlen:
                    score += 10.0
                    reason_parts.append(f"qsl={e.q_seqlen}")
                elif q_seqlen <= 1 and e.q_seqlen == 1:
                    score += 8.0
            elif target_role == "fmha_prefill" and head_dim > 0 and e.head_dim == head_dim:
                score += 8.0
                reason_parts.append(f"hd={e.head_dim}")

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
            is_exact_prec = (best_entry.precision == target_prec) or target_role.startswith("glue_") or target_role == "topk"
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
