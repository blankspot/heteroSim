"""
modules/kernel_isa/src/kernel_lock.py — Extraction-Time Deterministic Kernel Lock Resolver.

Consumes:
  - L3 `execution_graph` (all 4 symbolic phases: decode, prefill, tail, mtp)
  - Image Catalog artifacts: `dispatch_tables.json`, `golden_dispatch.json`,
    `kernel_store.json`, `image_catalog.json`, and `co/*.co`

Produces:
  - `KernelLockTable` (`contracts/kernel_lock.py`, persisted as `01b_kernel_lock.json`)

Every `(op_name, phase, m_bucket)` is deterministically locked to an ordered sequence of
real `.co` binaries + device kernel symbols (`kernels: list[LockedKernelStep]`) using the
Docker image's own dispatch tables and symbolic call-sites. Simulation stages only look up
from this table — no simulation-time role-scoring heuristics.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from contracts import execution_disclosure, summarize_disclosures
from contracts.kernel_lock import (
    CANONICAL_M_BUCKETS,
    KERNEL_LOCK_SCHEMA,
    KernelLockEntry,
    KernelLockError,
    KernelLockTable,
    LockedKernelStep,
    bucket_m_for_lock,
)
from modules.kernel_isa.src.kernel_store import KernelStore, KernelStoreEntry as KernelEntry

_M_SENSITIVE_OP_TYPES = frozenset({"gemm", "bmm", "fmoe", "fmoe_s2"})

# Bucket mapping from execution_graph list keys -> canonical phase name
_GRAPH_BUCKETS: Tuple[Tuple[str, str], ...] = (
    ("dense_layer_ops", "decode"),
    ("moe_layer_ops", "decode"),
    ("prefill_dense_layer_ops", "prefill"),
    ("prefill_moe_layer_ops", "prefill"),
    ("tail_ops", "tail"),
    ("mtp_draft_ops", "mtp"),
)


def _sha256_file(path: str, cache: Dict[str, str]) -> str:
    if not path:
        return ""
    if path in cache:
        return cache[path]
    if not os.path.isfile(path):
        cache[path] = ""
        return ""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()
    except OSError:
        digest = ""
    cache[path] = digest
    return digest


def _normalize_arch(gfx_arch: str) -> str:
    g = str(gfx_arch or "gfx942").strip().lower()
    if "950" in g or "355" in g or "350" in g:
        return "gfx950"
    if "942" in g or "300" in g or "325" in g:
        return "gfx942"
    return g or "gfx942"


class _CatalogBinaryIndex:
    """Fast exact & predicate index over packed binary entries in a KernelStore."""

    def __init__(self, kstore: KernelStore, arch: str, catalog_dir: str = "") -> None:
        self.kstore = kstore
        self.arch = _normalize_arch(arch)
        self.catalog_dir = catalog_dir
        self._sha_cache: Dict[str, str] = {}
        self.binaries: List[KernelEntry] = []
        self.by_filename: Dict[str, List[KernelEntry]] = {}
        for e in kstore.entries:
            if not e.has_binary:
                continue
            p = self._abs_path_of(e)
            if not p or not os.path.isfile(p):
                continue
            self.binaries.append(e)
            self.by_filename.setdefault(e.filename, []).append(e)
            self.by_filename.setdefault(e.filename.lower(), []).append(e)
        # Prefer catalog entries over builtin, exact arch over other arch
        self.binaries.sort(
            key=lambda e: (
                0 if e.catalog_id != "builtin" else 1,
                0 if _normalize_arch(e.arch) == self.arch else 1,
                e.filename,
                e.symbol,
            )
        )

    def _abs_path_of(self, e: KernelEntry) -> str:
        if e.abs_path and os.path.isfile(e.abs_path):
            return e.abs_path
        if self.catalog_dir and e.rel_path:
            cand = os.path.join(self.catalog_dir, e.rel_path)
            if os.path.isfile(cand):
                return cand
        if self.catalog_dir and e.filename:
            cand = os.path.join(self.catalog_dir, "co", e.filename)
            if os.path.isfile(cand):
                return cand
        return ""

    def find_exact_filename(self, filename: str, symbol_substr: str = "") -> Optional[KernelEntry]:
        if not filename:
            return None
        cands = self.by_filename.get(filename) or self.by_filename.get(filename.lower()) or []
        if not cands:
            # Also check direct file in catalog_dir/co/ even if not in kernel_store.json
            if self.catalog_dir:
                cand_p = os.path.join(self.catalog_dir, "co", filename)
                if os.path.isfile(cand_p):
                    return KernelEntry(
                        id=f"direct:{filename}",
                        filename=filename,
                        arch=self.arch,
                        role="other",
                        precision="fp8",
                        symbol=symbol_substr,
                        rel_path=f"co/{filename}",
                        abs_path=cand_p,
                        has_binary=True,
                        catalog_id=str(self.kstore.catalog_meta.get("catalog_id") or os.path.basename(self.catalog_dir)),
                        source="catalog_direct",
                    )
            return None
        # Prefer arch-matched, non-builtin, matching symbol_substr
        def _rank(e: KernelEntry) -> Tuple[int, int, int, str]:
            sym_ok = 0 if (not symbol_substr or symbol_substr.lower() in (e.symbol or "").lower()) else 1
            cat_ok = 0 if e.catalog_id != "builtin" else 1
            arch_ok = 0 if _normalize_arch(e.arch) == self.arch else 1
            return (sym_ok, cat_ok, arch_ok, e.symbol or "")

        return min(cands, key=_rank)

    def find_first(
        self,
        *,
        fn_all: Sequence[str] = (),
        fn_any: Sequence[str] = (),
        fn_exclude: Sequence[str] = (),
        sym_any: Sequence[str] = (),
        sym_exclude: Sequence[str] = (),
        roles: Sequence[str] = (),
        sources: Sequence[str] = (),
        arch_strict: bool = True,
    ) -> Optional[KernelEntry]:
        role_set = {r.lower() for r in roles}
        src_set = {s.lower() for s in sources}
        for e in self.binaries:
            if arch_strict and _normalize_arch(e.arch) != self.arch:
                continue
            fn_l = (e.filename or "").lower()
            sym_l = (e.symbol or "").lower()
            if role_set and (e.role or "").lower() not in role_set:
                continue
            if src_set and (e.source or "").lower() not in src_set:
                continue
            if fn_all and not all(tok.lower() in fn_l for tok in fn_all):
                continue
            if fn_any and not any(tok.lower() in fn_l for tok in fn_any):
                continue
            if fn_exclude and any(tok.lower() in fn_l for tok in fn_exclude):
                continue
            if sym_any and not any(tok.lower() in sym_l for tok in sym_any):
                continue
            if sym_exclude and any(tok.lower() in sym_l for tok in sym_exclude):
                continue
            return e
        return None

    def to_step(
        self,
        entry: KernelEntry,
        *,
        order: int = 0,
        stage: str = "main",
        symbol_override: str = "",
        tile_override: Optional[Sequence[int]] = None,
        num_warps: int = 0,
        num_stages: int = 0,
    ) -> LockedKernelStep:
        abs_p = self._abs_path_of(entry)
        tile = (
            [int(tile_override[i]) if i < len(tile_override) else 0 for i in range(3)]
            if tile_override
            else [int(entry.tile_m or 0), int(entry.tile_n or 0), int(entry.tile_k or 0)]
        )
        return LockedKernelStep(
            order=int(order),
            stage=str(stage or "main"),
            co_file=entry.filename,
            co_path=abs_p,
            symbol=str(symbol_override or entry.symbol or ""),
            sha256=_sha256_file(abs_p, self._sha_cache),
            catalog_id=str(entry.catalog_id or ""),
            tile=tile,
            num_warps=int(num_warps or 0),
            num_stages=int(num_stages or 0),
        )


def _load_json_if_exists(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _extract_op_dims(op: Dict[str, Any], model_spec: Dict[str, Any]) -> Tuple[int, int, str]:
    pr = op.get("params") if isinstance(op.get("params"), dict) else {}
    N = int(pr.get("N") or pr.get("out_features") or 0)
    K = int(pr.get("K") or pr.get("in_features") or 0)
    prec = str(pr.get("precision") or pr.get("dtype") or "").strip().lower()
    if not prec:
        cr = str(op.get("co_role") or "").lower()
        if "bf16" in cr:
            prec = "bf16"
        elif "fp4" in cr or "mxfp4" in cr:
            prec = "fp4"
        elif "fp8" in cr:
            prec = "fp8"
        else:
            prec = str(model_spec.get("weight_precision") or "fp8").lower()
    return N, K, prec


def _resolve_triton_or_ck_fp8_gemm(
    idx: _CatalogBinaryIndex,
    dispatch_tables: Dict[str, Any],
    *,
    op_name: str,
    M: int,
    N: int,
    K: int,
    precision: str,
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    triton_tbl = dispatch_tables.get("triton_gemm_a8w8_blockscale") or {}
    exact_key = f"{M}:{N}:{K}"
    rule = triton_tbl.get(exact_key)
    resolution = "exact"
    rule_source = "triton_gemm_a8w8_blockscale_exact"

    if not isinstance(rule, dict) and N > 0 and K > 0 and triton_tbl:
        # Try nearest M bucket for the exact same (N, K)
        same_nk = [
            (abs(int(v.get("M", 0)) - M), k, v)
            for k, v in triton_tbl.items()
            if isinstance(v, dict) and int(v.get("N", 0)) == N and int(v.get("K", 0)) == K
        ]
        if same_nk:
            same_nk.sort(key=lambda x: x[0])
            _, matched_key, rule = same_nk[0]
            resolution = "nearest_bucket"
            rule_source = f"triton_gemm_a8w8_blockscale_nearest_m:{matched_key}"

    if isinstance(rule, dict):
        co_fn = str(rule.get("co_filename") or "")
        sym = str(rule.get("symbol") or "")
        ent = idx.find_exact_filename(co_fn, symbol_substr=sym)
        if ent is not None:
            tile = [int(rule.get("block_m", 0)), int(rule.get("block_n", 0)), int(rule.get("block_k", 0))]
            step = idx.to_step(
                ent,
                order=0,
                stage="main",
                symbol_override=sym,
                tile_override=tile,
                num_warps=int(rule.get("num_warps", 0)),
                num_stages=int(rule.get("num_stages", 0)),
            )
            return (
                [step],
                resolution,
                {
                    "family": "triton_gemm_a8w8_blockscale",
                    "rule_source": rule_source,
                    "M": M,
                    "N": N,
                    "K": K,
                    "block_m": tile[0],
                    "block_n": tile[1],
                    "block_k": tile[2],
                    "num_warps": int(rule.get("num_warps", 0)),
                    "num_stages": int(rule.get("num_stages", 0)),
                    "num_ksplit": int(rule.get("num_ksplit", 1)),
                },
                "",
            )

    # Fallback within image catalog: CK/Opus A8W8 blockscale or preshuffle GEMM (never I8/BF16)
    ent = (
        idx.find_first(fn_any=("triton_gemm_a8w8_bs_",), arch_strict=True)
        or idx.find_first(fn_any=("gemm_a8w8_blockscale", "deepgemm_opus"), sym_any=("a8w8_blockscale", "blockscale"), arch_strict=True)
        or idx.find_first(fn_any=("gemm_a8w8_bpreshuffle", "a8w8_blockscale"), arch_strict=True)
        or idx.find_first(roles=("gemm_fp8",), fn_exclude=("i8gemm",), arch_strict=True)
    )
    if ent is not None:
        return (
            [idx.to_step(ent, order=0, stage="main")],
            "nearest_bucket",
            {
                "family": "ck_a8w8_blockscale_gemm",
                "rule_source": "catalog_a8w8_blockscale_co",
                "M": M,
                "N": N,
                "K": K,
            },
            f"No exact Triton dispatch entry for ({M},{N},{K}); locked to catalog FP8 blockscale GEMM {ent.filename}",
        )
    return ([], "unresolved", {"family": "triton_gemm_a8w8_blockscale", "M": M, "N": N, "K": K}, f"Missing FP8 blockscale GEMM .co for {op_name} ({M},{N},{K})")


def _resolve_bf16_gemm(
    idx: _CatalogBinaryIndex,
    dispatch_tables: Dict[str, Any],
    *,
    op_name: str,
    M: int,
    N: int,
    K: int,
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    # Prefer native a16w16 / bf16 GEMM (Opus / CK / AITER) and NEVER pick I8gemm
    ent = (
        idx.find_first(fn_any=("gemm_a16w16", "deepgemm_opus"), sym_any=("a16w16", "bf16"), fn_exclude=("i8gemm", "a8w8"), arch_strict=True)
        or idx.find_first(fn_any=("gemm_bf16", "gemm_a16w16", "bf16gemm"), fn_exclude=("i8gemm", "batched"), arch_strict=True)
        or idx.find_first(roles=("gemm_bf16",), fn_exclude=("i8gemm", "batched"), arch_strict=True)
    )
    if ent is not None:
        return (
            [idx.to_step(ent, order=0, stage="main")],
            "exact",
            {
                "family": "aiter_bf16_gemm",
                "rule_source": "catalog_a16w16_gemm",
                "M": M,
                "N": N,
                "K": K,
            },
            "",
        )
    return ([], "unresolved", {"family": "aiter_bf16_gemm", "M": M, "N": N, "K": K}, f"Missing BF16 GEMM .co for {op_name}")


def _resolve_bmm(
    idx: _CatalogBinaryIndex,
    dispatch_tables: Dict[str, Any],
    *,
    op_name: str,
    M: int,
    N: int,
    K: int,
    precision: str,
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    if precision == "bf16" or "vc_bmm" in op_name.lower():
        ent = (
            idx.find_first(fn_any=("module_batched_gemm_bf16", "batched_gemm_bf16"), arch_strict=True)
            or idx.find_first(fn_any=("gemm_a16w16", "deepgemm_opus"), sym_any=("a16w16",), fn_exclude=("i8gemm",), arch_strict=True)
            or idx.find_first(roles=("gemm_bf16",), fn_exclude=("i8gemm",), arch_strict=True)
        )
        if ent is not None:
            return (
                [idx.to_step(ent, order=0, stage="main")],
                "exact",
                {
                    "family": "aiter_bf16_batched_gemm",
                    "rule_source": "bf16_tuned_batched_gemm",
                    "M": M,
                    "N": N,
                    "K": K,
                },
                "",
            )
        return ([], "unresolved", {"family": "aiter_bf16_batched_gemm"}, f"Missing BF16 batched GEMM .co for {op_name}")

    # FP8 BMM (e.g. mla_w_kc_bmm): prefer batched fp8 or blockscale a8w8 GEMM
    ent = (
        idx.find_first(fn_any=("batched_gemm_a8w8", "batched_gemm_fp8"), arch_strict=True)
        or idx.find_first(fn_any=("module_gemm_a8w8_blockscale", "deepgemm_opus"), sym_any=("a8w8_blockscale", "blockscale"), arch_strict=True)
        or idx.find_first(fn_any=("triton_gemm_a8w8_bs_",), arch_strict=True)
        or idx.find_first(roles=("gemm_fp8",), fn_exclude=("i8gemm",), arch_strict=True)
    )
    if ent is not None:
        return (
            [idx.to_step(ent, order=0, stage="main")],
            "exact",
            {
                "family": "aiter_fp8_batched_gemm",
                "rule_source": "catalog_fp8_bmm_or_blockscale",
                "M": M,
                "N": N,
                "K": K,
            },
            "",
        )
    return ([], "unresolved", {"family": "aiter_fp8_batched_gemm"}, f"Missing FP8 batched GEMM .co for {op_name}")


def _resolve_fmoe(
    idx: _CatalogBinaryIndex,
    dispatch_tables: Dict[str, Any],
    *,
    op_name: str,
    op_type: str,
    M: int,
    model_spec: Dict[str, Any],
    ep_size: int,
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    H = int(model_spec.get("H") or model_spec.get("hidden_size") or 7168)
    inter = int(model_spec.get("moe_inter") or model_spec.get("moe_intermediate_size") or 2048)
    n_routed = int(model_spec.get("n_routed") or model_spec.get("n_routed_experts") or 256)
    e_loc = max(1, n_routed // max(1, ep_size))
    topk = int(model_spec.get("topk") or model_spec.get("num_experts_per_tok") or 8)

    fmoe_tbl = dispatch_tables.get("aiter_fmoe") or {}
    exact_key = f"{M}:{H}:{inter}:{e_loc}:{topk}:fp8_per1x128"
    rule = fmoe_tbl.get(exact_key)
    resolution = "exact"
    rule_source = "aiter_fused_moe.get_2stage_cfgs"
    if not isinstance(rule, dict):
        # Try total experts key or nearest token bucket
        alt_key = f"{M}:{H}:{inter}:{n_routed}:{topk}:fp8_per1x128"
        rule = fmoe_tbl.get(alt_key)
        if not isinstance(rule, dict) and fmoe_tbl:
            cands = [
                (abs(int(v.get("token", 0)) - M), k, v)
                for k, v in fmoe_tbl.items()
                if isinstance(v, dict) and int(v.get("expert", 0)) in (e_loc, n_routed)
            ]
            if cands:
                cands.sort(key=lambda x: x[0])
                _, matched_k, rule = cands[0]
                resolution = "nearest_bucket"
                rule_source = f"aiter_fused_moe.get_2stage_cfgs_nearest:{matched_k}"

    run_1stage = bool(rule.get("run_1stage", False)) if isinstance(rule, dict) else (M >= 64)
    block_m = int(rule.get("block_m", 32 if run_1stage else 16)) if isinstance(rule, dict) else (32 if run_1stage else 16)
    ksplit = int(rule.get("ksplit", 0)) if isinstance(rule, dict) else 0
    is_stage2_op = (op_type == "fmoe_s2") or ("stage2" in op_name.lower())

    disp_meta: Dict[str, Any] = {
        "family": "aiter_fmoe",
        "rule_source": rule_source,
        "token": M,
        "model_dim": H,
        "inter_dim": inter,
        "expert": e_loc,
        "topk": topk,
        "block_m": block_m,
        "ksplit": ksplit,
        "run_1stage": run_1stage,
        "stage1_func": str((rule or {}).get("stage1_func") or ("fused_moe_1stage" if run_1stage else "ck_moe_stage1")),
        "stage2_func": str((rule or {}).get("stage2_func") or ("" if run_1stage else "ck_moe_stage2_fwd")),
    }

    if run_1stage:
        # 1-stage fused MoE (blockscale FP8 g1u1 silu)
        ent_1s = (
            idx.find_first(fn_all=("fmoe", "blockscalefp8", "g1u1", "silu", "64x"), arch_strict=True)
            or idx.find_first(fn_all=("fmoe", "blockscalefp8", "g1u1", "silu"), arch_strict=True)
            or idx.find_first(fn_all=("fmoe", "fp8", "g1u1"), arch_strict=True)
            or idx.find_first(roles=("fmoe_fp8",), arch_strict=True)
        )
        if ent_1s is None:
            return ([], "unresolved", disp_meta, f"Missing 1-stage FP8 blockscale FMoE .co for {op_name} (M={M})")
        if is_stage2_op:
            # Stage2 is fused into stage1 in 1-stage execution; mark explicitly to prevent double-counting
            disp_meta["fused_into_1stage"] = True
            return (
                [idx.to_step(ent_1s, order=0, stage="fused_into_1stage", tile_override=[block_m, 256, 128])],
                resolution,
                disp_meta,
                f"At M={M}, AITER get_2stage_cfgs selects 1-stage fused MoE (stage2 fused into stage1).",
            )
        return (
            [idx.to_step(ent_1s, order=0, stage="1stage", tile_override=[block_m, 256, 128])],
            resolution,
            disp_meta,
            "",
        )

    # 2-stage CK2Stages FP8 preshuffle Silu (per_1x128 preferred)
    if is_stage2_op:
        ent_s2 = (
            idx.find_first(fn_all=("ck2stages_f8_f8", "silu", "per_1x128", "stage2"), arch_strict=True)
            or idx.find_first(fn_all=("ck2stages_f8_f8", "silu", "stage2"), arch_strict=True)
            or idx.find_first(fn_all=("ck2stages_f8_f8", "stage2"), arch_strict=True)
            or idx.find_first(roles=("fmoe_fp8_s2",), arch_strict=True)
        )
        if ent_s2 is None:
            return ([], "unresolved", disp_meta, f"Missing CK2Stages Stage2 FP8 .co for {op_name} (M={M})")
        return (
            [idx.to_step(ent_s2, order=0, stage="stage2", tile_override=[block_m, 128, 128])],
            resolution,
            disp_meta,
            "",
        )

    ent_s1 = (
        idx.find_first(fn_all=("ck2stages_f8_f8", "silu", "per_1x128", "stage1"), arch_strict=True)
        or idx.find_first(fn_all=("ck2stages_f8_f8", "silu", "stage1"), arch_strict=True)
        or idx.find_first(fn_all=("ck2stages_f8_f8", "stage1"), arch_strict=True)
        or idx.find_first(roles=("fmoe_fp8",), arch_strict=True)
    )
    if ent_s1 is None:
        return ([], "unresolved", disp_meta, f"Missing CK2Stages Stage1 FP8 .co for {op_name} (M={M})")
    return (
        [idx.to_step(ent_s1, order=0, stage="stage1", tile_override=[block_m, 128, 128])],
        resolution,
        disp_meta,
        "",
    )


def _resolve_mla_decode(
    idx: _CatalogBinaryIndex,
    dispatch_tables: Dict[str, Any],
    *,
    kv_dtype: str,
    q_seqlen: int = 1,
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    mla_tbl = dispatch_tables.get("mla_decode") or {}
    kv_prec = "bf16" if "bf16" in str(kv_dtype or "fp8").lower() or "fp16" in str(kv_dtype or "").lower() else "fp8"
    qsl = max(1, int(q_seqlen or 1))
    qsl_key = "qsl4" if qsl >= 4 else ("qsl2" if qsl >= 2 else "qsl1")
    tbl_key = f"{kv_prec}:{qsl_key}"
    seq_names = list(mla_tbl.get(tbl_key) or [])

    # Step 0: metadata
    meta_ent = (
        (idx.find_exact_filename(seq_names[0]) if len(seq_names) >= 1 else None)
        or idx.find_first(fn_any=("module_mla_metadata",), arch_strict=True)
    )
    # Step 1: stage1 main MLA kernel
    main_ent = idx.find_exact_filename(seq_names[1]) if len(seq_names) >= 2 else None
    if main_ent is None:
        if kv_prec == "fp8":
            if qsl >= 4:
                main_ent = idx.find_first(fn_all=("mla_a8w8", "qseqlen4"), arch_strict=True)
            elif qsl >= 2:
                main_ent = idx.find_first(fn_all=("mla_a8w8", "qseqlen2"), arch_strict=True)
            else:
                main_ent = (
                    idx.find_first(fn_all=("mla_a8w8", "qseqlen1", "qh16"), arch_strict=True)
                    or idx.find_first(fn_all=("mla_a8w8", "qseqlen1"), arch_strict=True)
                    or idx.find_first(fn_all=("mla_a8w8",), arch_strict=True)
                )
        if main_ent is None:
            main_ent = idx.find_first(fn_all=("mla_dec_stage1",), arch_strict=True) or idx.find_first(
                roles=("mla_decode",), fn_exclude=("metadata", "reduce", "cache", "fuse_qk_norm"), arch_strict=True
            )
    # Step 2: reduce
    red_ent = (
        (idx.find_exact_filename(seq_names[2]) if len(seq_names) >= 3 else None)
        or idx.find_first(fn_any=("module_mla_reduce",), arch_strict=True)
    )

    if main_ent is None:
        return ([], "unresolved", {"family": "mla_decode", "kv_dtype": kv_prec, "q_seqlen": qsl}, "Missing MLA decode stage1 .co in catalog")

    steps: List[LockedKernelStep] = []
    if meta_ent is not None:
        steps.append(idx.to_step(meta_ent, order=len(steps), stage="metadata"))
    steps.append(idx.to_step(main_ent, order=len(steps), stage="main"))
    if red_ent is not None:
        steps.append(idx.to_step(red_ent, order=len(steps), stage="reduce"))

    return (
        steps,
        "exact",
        {
            "family": "mla_decode",
            "rule_source": f"dispatch_tables.mla_decode[{tbl_key}]",
            "kv_dtype": kv_prec,
            "q_seqlen": qsl,
            "kernel_sequence_len": len(steps),
        },
        "",
    )


def _resolve_fmha_prefill(
    idx: _CatalogBinaryIndex,
    dispatch_tables: Dict[str, Any],
    *,
    model_spec: Dict[str, Any],
    profile: Dict[str, Any],
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    fmha_tbl = dispatch_tables.get("fmha_prefill") or {}
    is_mla = str(model_spec.get("attn_type") or "mla").lower() == "mla"
    qk_hd = int(model_spec.get("qk_nope", 128) or 128) + int(model_spec.get("qk_rope", 64) or 64) if is_mla else int(model_spec.get("head_dim", 128) or 128)
    v_hd = int(model_spec.get("v_head_dim") or model_spec.get("head_dim") or 128)
    # DeepSeek-R1 SGLang aiter_backend.py::forward_extend calls flash_attn_varlen_func(qk=192, v=128, bf16)
    attn_prec = "bf16" if qk_hd == 192 else ("fp8" if str(profile.get("attn_fp8_prefill") or "").lower() in ("1", "true", "fp8") else "bf16")
    tbl_key = f"{qk_hd}:{v_hd}:{attn_prec}"
    target_fn = str(fmha_tbl.get(tbl_key) or "")

    ent = idx.find_exact_filename(target_fn) if target_fn else None
    if ent is None:
        if qk_hd == 192:
            ent = idx.find_first(fn_all=("fwd_hd192x128", "bf16"), arch_strict=True) or idx.find_first(fn_any=("fwd_hd192", "mha_varlen_fwd_bf16"), arch_strict=True)
        else:
            ent = idx.find_first(fn_all=("fwd_hd128", attn_prec), fn_exclude=("bwd",), arch_strict=True) or idx.find_first(roles=("fmha_prefill",), fn_exclude=("bwd",), arch_strict=True)
    if ent is None:
        return ([], "unresolved", {"family": "fmha_prefill", "qk_head_dim": qk_hd, "v_head_dim": v_hd, "precision": attn_prec}, f"Missing FMHA prefill .co for {tbl_key}")

    return (
        [idx.to_step(ent, order=0, stage="main")],
        "exact",
        {
            "family": "fmha_prefill",
            "rule_source": f"dispatch_tables.fmha_prefill[{tbl_key}]",
            "qk_head_dim": qk_hd,
            "v_head_dim": v_hd,
            "precision": attn_prec,
        },
        "",
    )


def _resolve_glue_or_aten(
    idx: _CatalogBinaryIndex,
    *,
    op_name: str,
    op_type: str,
    co_role: str,
    precision: str,
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    nm = op_name.lower()
    cr = co_role.lower()

    # 1. RMSNorm
    if "fused_qk_rmsnorm" in nm:
        ent = (
            idx.find_first(fn_any=("fused_qk_rmsnorm",), arch_strict=True)
            or idx.find_first(fn_any=("module_norm", "module_gated_rmsnorm"), arch_strict=True)
        )
        fam = "aiter_fused_qk_rmsnorm"
    elif "rmsnorm" in nm or "enorm" in nm or "hnorm" in nm or "head_norm" in nm or cr == "glue_rmsnorm":
        ent = (
            idx.find_first(fn_any=("module_norm_", "module_rmsnorm"), fn_exclude=("allreduce",), arch_strict=True)
            or idx.find_first(fn_any=("module_gated_rmsnorm_quant",), arch_strict=True)
            or idx.find_first(roles=("glue_rmsnorm",), fn_exclude=("allreduce",), arch_strict=True)
        )
        fam = "aiter_rmsnorm"
    # 2. FP8 Quantization
    elif "quant" in nm or cr == "glue_quant":
        ent = (
            idx.find_first(fn_any=("module_smoothquant",), arch_strict=True)
            or idx.find_first(fn_any=("module_quant",), sym_exclude=("mxfp4", "mxfp6"), arch_strict=True)
            or idx.find_first(fn_any=("module_gated_rmsnorm_quant", "module_quant"), arch_strict=True)
            or idx.find_first(roles=("glue_quant",), arch_strict=True)
        )
        fam = "aiter_fp8_quant"
    # 3. RoPE
    elif "rotary" in nm or "rope" in nm:
        ent = (
            idx.find_first(fn_any=("module_pos_encoding",), arch_strict=True)
            or idx.find_first(fn_any=("rope",), fn_exclude=("dsv4", "fp4"), arch_strict=True)
            or idx.find_first(roles=("glue_rope_kv",), fn_exclude=("dsv4", "fp4", "cache"), arch_strict=True)
        )
        fam = "aiter_rotary_embedding"
    # 4. KV Cache / Concat & Cast MHA K
    elif "kv_cache" in nm or "concat_and_cast" in nm or cr == "glue_rope_kv":
        ent = (
            idx.find_first(fn_any=("module_cache",), arch_strict=True)
            or idx.find_first(roles=("glue_rope_kv",), fn_exclude=("dsv4", "fp4"), arch_strict=True)
        )
        fam = "aiter_kv_cache"
    # 5. SwiGLU / Silu-and-Mul Activation (NEVER vLLM _C_)
    elif "swiglu" in nm or "silu" in nm or cr == "glue_activation":
        ent = (
            idx.find_first(fn_any=("module_activation",), fn_exclude=("_c_", "vllm"), arch_strict=True)
            or idx.find_first(fn_any=("common_ops",), sym_any=("act_and_mul", "silu"), arch_strict=True)
            or idx.find_first(roles=("glue_activation",), fn_exclude=("_c_", "vllm"), arch_strict=True)
        )
        fam = "aiter_silu_and_mul"
    # 6. Biased Grouped TopK
    elif op_type == "topk" or "topk" in nm or cr == "topk":
        ent = (
            idx.find_first(fn_any=("moe_fused_gate",), arch_strict=True)
            or idx.find_first(fn_any=("module_moe_topk_ck", "topksoftmax"), arch_strict=True)
            or idx.find_first(roles=("topk",), arch_strict=True)
        )
        fam = "aiter_biased_grouped_topk"
    # 7. Sampler / Greedy Verify
    elif "sampler" in nm or cr == "glue_sampler":
        ent = (
            idx.find_first(fn_any=("verifytreegreedy", "module_sample"), arch_strict=True)
            or idx.find_first(roles=("glue_sampler",), arch_strict=True)
        )
        fam = "sglang_sampler"
    # 8. PyTorch ATen elementwise / cat / copy / embedding (NEVER _fft_conjugat)
    elif nm.startswith("torch_") or "embed_tokens" in nm or cr == "glue_stream":
        if "cat" in nm:
            ent = idx.find_first(fn_any=("libtorch_hip",), sym_any=("catarray", "cat"), sym_exclude=("fft",), arch_strict=True)
        elif "add" in nm:
            ent = idx.find_first(fn_any=("libtorch_hip",), sym_any=("cudafunctor_add", "add"), sym_exclude=("fft", "catarray"), arch_strict=True)
        elif "mul" in nm:
            ent = idx.find_first(fn_any=("libtorch_hip",), sym_any=("binaryfunctor", "mul"), sym_exclude=("fft", "catarray", "bunary"), arch_strict=True)
        else:
            ent = (
                idx.find_first(fn_any=("libtorch_hip",), sym_any=("float16_copy", "bunaryfunctor", "index"), sym_exclude=("fft", "catarray"), arch_strict=True)
                or idx.find_first(fn_any=("libtorch_hip",), sym_exclude=("fft", "catarray"), arch_strict=True)
                or idx.find_first(fn_any=("libtorch_hip",), sym_exclude=("fft",), arch_strict=True)
            )
        fam = f"torch_aten_{nm}"
    else:
        ent = idx.find_first(roles=(cr,) if cr else (), fn_exclude=("fft",), arch_strict=True)
        fam = f"glue_{cr or nm}"

    if ent is None:
        return ([], "unresolved", {"family": fam}, f"Missing image .co binary for glue/ATen op '{op_name}' (role={co_role})")

    return (
        [idx.to_step(ent, order=0, stage="main")],
        "exact",
        {"family": fam, "rule_source": "call_site_image_fatbin"},
        "",
    )


def _resolve_comm_op(
    idx: _CatalogBinaryIndex,
    *,
    op_name: str,
    op_type: str,
    profile: Dict[str, Any],
) -> Tuple[List[LockedKernelStep], str, Dict[str, Any], str]:
    nm = op_name.lower()
    ot = op_type.lower()
    moe_a2a_backend = str(profile.get("moe_a2a_backend") or "mori").strip().lower()
    mori_quant = str(profile.get("mori_quant") or "bf16").strip().lower()
    disable_custom_ar = bool(profile.get("disable_custom_all_reduce", False))

    # 1. EP Dispatch
    if ot == "comm_ep_dispatch" or ("dispatch" in nm and ("mori" in nm or "ep" in nm or "flydsl" in nm)):
        if "flydsl" in moe_a2a_backend or "megamoe" in moe_a2a_backend:
            ent = idx.find_first(fn_all=("flydsl", "dispatch"), arch_strict=True) or idx.find_first(fn_all=("mori", "dispatch"), arch_strict=True)
        else:
            ent = idx.find_first(fn_all=("mori", "dispatch"), arch_strict=True) or idx.find_first(fn_all=("flydsl", "dispatch"), arch_strict=True)
        if ent is None:
            return ([], "unresolved", {"family": "mori_ep_dispatch", "backend": moe_a2a_backend}, f"Missing EP dispatch .co for {op_name}")
        return (
            [idx.to_step(ent, order=0, stage="main")],
            "exact",
            {"family": "mori_ep_dispatch", "backend": moe_a2a_backend, "rule_source": "mori_launch_config"},
            "",
        )

    # 2. EP Combine
    if ot == "comm_ep_combine" or ("combine" in nm and ("mori" in nm or "ep" in nm or "flydsl" in nm)):
        want_fp8bw = "fp8" in mori_quant
        if "flydsl" in moe_a2a_backend or "megamoe" in moe_a2a_backend:
            ent = (
                (idx.find_first(fn_all=("flydsl", "combine", "fp8bw"), arch_strict=True) if want_fp8bw else idx.find_first(fn_all=("flydsl", "combine"), fn_exclude=("fp8bw",), arch_strict=True))
                or idx.find_first(fn_all=("mori", "combine"), arch_strict=True)
            )
            sym_ov = ""
        else:
            ent = idx.find_first(fn_all=("mori", "combine"), arch_strict=True) or idx.find_first(fn_all=("flydsl", "combine"), arch_strict=True)
            sym_ov = "EpCombineIntraNodeKernel_fp8_blockwise" if want_fp8bw else "EpCombineIntraNodeKernel_bf16_p2p"
        if ent is None:
            return ([], "unresolved", {"family": "mori_ep_combine", "backend": moe_a2a_backend}, f"Missing EP combine .co for {op_name}")
        return (
            [idx.to_step(ent, order=0, stage="main", symbol_override=sym_ov if (ent.filename.startswith("mori_")) else "")],
            "exact",
            {"family": "mori_ep_combine", "backend": moe_a2a_backend, "mori_quant": mori_quant, "rule_source": "mori_launch_config"},
            "",
        )

    # 3. DP AllGather (RCCL by default, custom AR allgather if present)
    if ot == "comm_dp_allgather" or "allgather" in nm:
        ent = (
            idx.find_first(fn_any=("librccl",), sym_any=("allgather",), arch_strict=True)
            or idx.find_first(roles=("allgather",), arch_strict=True)
        )
        if ent is None:
            return ([], "unresolved", {"family": "rccl_allgather"}, f"Missing allgather .co for {op_name}")
        is_rccl = "rccl" in ent.filename.lower()
        return (
            [idx.to_step(ent, order=0, stage="main")],
            "policy" if is_rccl else "exact",
            {"family": "rccl_allgather" if is_rccl else "custom_allgather", "rule_source": "comm_backend_policy"},
            "RCCL collective algorithm (ring/tree/mscclpp) is runtime-selected; locked to image RCCL allgather kernel." if is_rccl else "",
        )

    # 4. TP ReduceScatter
    if ot == "comm_tp_reduce_scatter" or "reduce_scatter" in nm:
        ent = (
            idx.find_first(fn_any=("reduce_scatter",), arch_strict=True)
            or idx.find_first(roles=("reduce_scatter",), arch_strict=True)
            or idx.find_first(fn_any=("module_custom_all_reduce",), arch_strict=True)
        )
        if ent is None:
            return ([], "unresolved", {"family": "reduce_scatter"}, f"Missing reduce_scatter .co for {op_name}")
        return (
            [idx.to_step(ent, order=0, stage="main")],
            "policy",
            {"family": "aiter_reduce_scatter", "rule_source": "comm_backend_policy"},
            "Reduce-scatter path locked to image AITER/RCCL collective binary per parallel topology policy.",
        )

    # 5. TP AllReduce (Custom AR vs Quick AR vs RCCL)
    if not disable_custom_ar:
        ent = (
            idx.find_first(fn_any=("module_custom_all_reduce",), sym_any=("cross_device_reduce", "allreduce"), arch_strict=True)
            or idx.find_first(fn_any=("module_quick_all_reduce", "common_ops"), sym_any=("cross_device_reduce", "allreduce"), arch_strict=True)
            or idx.find_first(roles=("allreduce_rmsnorm", "comm_allreduce"), arch_strict=True)
        )
        res_mode = "exact"
        disc = ""
    else:
        ent = (
            idx.find_first(fn_any=("librccl",), sym_any=("allreduce",), arch_strict=True)
            or idx.find_first(roles=("comm_allreduce", "allreduce_rmsnorm"), arch_strict=True)
        )
        res_mode = "policy"
        disc = "Custom AllReduce disabled; locked to image RCCL allreduce kernel."
    if ent is None:
        return ([], "unresolved", {"family": "tp_allreduce"}, f"Missing allreduce .co for {op_name}")
    return (
        [idx.to_step(ent, order=0, stage="main")],
        res_mode,
        {"family": "aiter_custom_allreduce" if res_mode == "exact" else "rccl_allreduce", "rule_source": "comm_backend_policy"},
        disc,
    )


def verify_against_golden_dispatch(
    lock_table: KernelLockTable,
    golden_dispatch_path: str,
) -> Dict[str, Any]:
    """Verify KernelLockTable entries against container-recorded `golden_dispatch.json`."""
    raw = _load_json_if_exists(golden_dispatch_path)
    samples = raw.get("samples") if isinstance(raw.get("samples"), list) else []
    if not samples:
        return {"present": False, "checked": 0, "passed": 0, "failed": 0, "mismatches": []}

    # Index locked entries by (family, key)
    locked_triton: Dict[str, KernelLockEntry] = {}
    locked_fmoe: Dict[Tuple[int, str], KernelLockEntry] = {}
    for e in lock_table.entries:
        fam = str((e.dispatch or {}).get("family") or "")
        if fam == "triton_gemm_a8w8_blockscale":
            d = e.dispatch
            k = f"{d.get('M')}:{d.get('N')}:{d.get('K')}"
            locked_triton[k] = e
        elif fam == "aiter_fmoe":
            d = e.dispatch
            tok = int(d.get("token") or e.m_bucket or 0)
            locked_fmoe[(tok, e.op_name)] = e

    checked = 0
    passed = 0
    mismatches: List[Dict[str, Any]] = []
    for s in samples:
        if not isinstance(s, dict):
            continue
        fam = str(s.get("family") or "")
        key = str(s.get("key") or "")
        exp = s.get("expected") if isinstance(s.get("expected"), dict) else {}
        if fam == "triton_gemm_a8w8_blockscale":
            ent = locked_triton.get(key)
            if ent is None:
                continue  # shape not used in active parallel topology (e.g. TP1 dense vs TP8 dense)
            checked += 1
            pk = ent.primary_kernel
            exp_co = str(exp.get("co_filename") or "")
            exp_tile = [int(exp.get("block_m", 0)), int(exp.get("block_n", 0)), int(exp.get("block_k", 0))]
            got_co = pk.co_file if pk else ""
            got_tile = pk.tile if pk else [0, 0, 0]
            if got_co == exp_co and got_tile == exp_tile:
                passed += 1
            else:
                mismatches.append({
                    "family": fam,
                    "key": key,
                    "expected_co": exp_co,
                    "got_co": got_co,
                    "expected_tile": exp_tile,
                    "got_tile": got_tile,
                })
        elif fam == "aiter_fmoe":
            tok = int(exp.get("token") or 0)
            ent = locked_fmoe.get((tok, "aiter_fmoe_fp8_stage1"))
            if ent is None:
                continue
            # Only verify against matching local expert count
            if int(exp.get("expert") or 0) != int((ent.dispatch or {}).get("expert") or 0):
                continue
            checked += 1
            exp_1s = bool(exp.get("run_1stage", False))
            exp_bm = int(exp.get("block_m", 0))
            got_1s = bool((ent.dispatch or {}).get("run_1stage", False))
            got_bm = int((ent.dispatch or {}).get("block_m", 0))
            if got_1s == exp_1s and got_bm == exp_bm:
                passed += 1
            else:
                mismatches.append({
                    "family": fam,
                    "key": key,
                    "expected_run_1stage": exp_1s,
                    "got_run_1stage": got_1s,
                    "expected_block_m": exp_bm,
                    "got_block_m": got_bm,
                })

    return {
        "present": True,
        "total_samples": len(samples),
        "checked": checked,
        "passed": passed,
        "failed": len(mismatches),
        "pass_rate_pct": round(100.0 * passed / float(checked), 2) if checked else 100.0,
        "mismatches": mismatches[:20],
    }


def build_kernel_lock_table(
    execution_graph: Dict[str, Any],
    catalog_dir: str = "",
    *,
    gfx_arch: str = "gfx942",
    model: str = "",
    parallel: str = "",
    model_spec: Optional[Dict[str, Any]] = None,
    profile: Optional[Dict[str, Any]] = None,
    m_buckets: Sequence[int] = CANONICAL_M_BUCKETS,
    q_seqlen: int = 1,
    allow_unlocked: bool = False,
    include_builtin: Optional[bool] = None,
) -> KernelLockTable:
    """Deterministically lock every operator across all 4 phases in `execution_graph`."""
    norm_arch = _normalize_arch(gfx_arch)
    eff_cat = str(catalog_dir or os.environ.get("HSIM_IMAGE_CATALOG_DIR", "") or "").strip()
    has_cat = bool(eff_cat and os.path.isdir(eff_cat) and os.path.isfile(os.path.join(eff_cat, "kernel_store.json")))
    use_builtin = (not has_cat) if include_builtin is None else bool(include_builtin)

    kstore = KernelStore.load(catalog_dir=eff_cat if has_cat else "", include_builtin=use_builtin)
    cat_meta = kstore.catalog_meta if isinstance(kstore.catalog_meta, dict) else {}
    dispatch_tables = _load_json_if_exists(os.path.join(eff_cat, "dispatch_tables.json")) if has_cat else {}
    idx = _CatalogBinaryIndex(kstore, norm_arch, catalog_dir=eff_cat if has_cat else "")

    mspec = dict(model_spec or execution_graph.get("model") or {})
    prof = dict(profile or {})
    topo = execution_graph.get("topology") if isinstance(execution_graph.get("topology"), dict) else {}
    ep_size = max(1, int(topo.get("ep_size") or mspec.get("ep_size") or 8))
    kv_dtype = str(mspec.get("kv_dtype") or prof.get("kv_cache_dtype") or "fp8").lower()
    ordered_buckets = sorted({max(1, int(b)) for b in (m_buckets or CANONICAL_M_BUCKETS)})

    # Deduplicate ops per phase while preserving symbolic order
    phase_ops: Dict[str, List[Dict[str, Any]]] = {"decode": [], "prefill": [], "tail": [], "mtp": []}
    seen_per_phase: Dict[str, set[str]] = {p: set() for p in phase_ops}
    for bucket_key, phase_name in _GRAPH_BUCKETS:
        seq = execution_graph.get(bucket_key) or []
        if not isinstance(seq, list):
            continue
        for op in seq:
            if not isinstance(op, dict):
                continue
            nm = str(op.get("name") or op.get("op_id") or "").strip()
            if not nm or nm in seen_per_phase[phase_name]:
                continue
            seen_per_phase[phase_name].add(nm)
            phase_ops[phase_name].append(op)

    entries: List[KernelLockEntry] = []
    for phase_name in ("decode", "prefill", "tail", "mtp"):
        for op in phase_ops[phase_name]:
            op_name = str(op.get("name") or op.get("op_id") or "").strip()
            op_type = str(op.get("op_type") or "glue").strip().lower()
            co_role = str(op.get("co_role") or "").strip()
            call_site = dict(op.get("image_source") or {})
            N, K, prec = _extract_op_dims(op, mspec)

            # 0. Composite layer proxy (e.g., mtp_decoder_layer_proxy)
            if op.get("is_composite_layer") or op_name == "mtp_decoder_layer_proxy":
                reuses = str(op.get("reuses_layer_kind") or "moe")
                entries.append(
                    KernelLockEntry(
                        op_name=op_name,
                        phase=phase_name,
                        m_bucket=0,
                        op_type=op_type,
                        shape_sig="composite",
                        call_site=call_site,
                        dispatch={"family": "composite_layer", "reuses_layer_kind": reuses},
                        kernels=[],
                        resolution="composite",
                        disclosure=f"Composite layer proxy reusing locked {reuses} decoder layer kernels.",
                        is_composite_layer=True,
                        reuses_layer_kind=reuses,
                    )
                )
                continue

            # M-sensitive compute ops lock per M bucket; others lock once at m_bucket=0
            if op_type in _M_SENSITIVE_OP_TYPES:
                target_buckets = ordered_buckets
            else:
                target_buckets = [0]

            for mb in target_buckets:
                shape_sig = f"M={mb},N={N},K={K},prec={prec}" if mb > 0 else f"prec={prec}"
                if op_type == "gemm":
                    if prec == "bf16":
                        steps, res, disp, disc = _resolve_bf16_gemm(idx, dispatch_tables, op_name=op_name, M=mb, N=N, K=K)
                    else:
                        steps, res, disp, disc = _resolve_triton_or_ck_fp8_gemm(
                            idx, dispatch_tables, op_name=op_name, M=mb, N=N, K=K, precision=prec
                        )
                elif op_type == "bmm":
                    steps, res, disp, disc = _resolve_bmm(
                        idx, dispatch_tables, op_name=op_name, M=mb, N=N, K=K, precision=prec
                    )
                elif op_type in ("fmoe", "fmoe_s2"):
                    steps, res, disp, disc = _resolve_fmoe(
                        idx, dispatch_tables, op_name=op_name, op_type=op_type, M=mb, model_spec=mspec, ep_size=ep_size
                    )
                elif op_type in ("mla_attn", "mla_absorb", "gqa_attn"):
                    if phase_name == "prefill" or co_role == "fmha_prefill":
                        steps, res, disp, disc = _resolve_fmha_prefill(
                            idx, dispatch_tables, model_spec=mspec, profile=prof
                        )
                    else:
                        steps, res, disp, disc = _resolve_mla_decode(
                            idx, dispatch_tables, kv_dtype=kv_dtype, q_seqlen=q_seqlen
                        )
                elif op_type.startswith("comm_"):
                    steps, res, disp, disc = _resolve_comm_op(
                        idx, op_name=op_name, op_type=op_type, profile=prof
                    )
                else:
                    steps, res, disp, disc = _resolve_glue_or_aten(
                        idx, op_name=op_name, op_type=op_type, co_role=co_role, precision=prec
                    )

                entries.append(
                    KernelLockEntry(
                        op_name=op_name,
                        phase=phase_name,
                        m_bucket=int(mb),
                        op_type=op_type,
                        shape_sig=shape_sig,
                        call_site=call_site,
                        dispatch=disp,
                        kernels=steps,
                        resolution=res,
                        disclosure=disc,
                    )
                )

    table = KernelLockTable(
        schema=KERNEL_LOCK_SCHEMA,
        catalog_id=str(cat_meta.get("catalog_id") or ("builtin" if not has_cat else os.path.basename(eff_cat))),
        image_ref=str(cat_meta.get("image_ref") or ""),
        image_digest=str(cat_meta.get("image_digest") or ""),
        gfx_arch=norm_arch,
        model=str(model or mspec.get("name") or ""),
        parallel=str(parallel or ""),
        allow_unlocked=bool(allow_unlocked),
        m_buckets=ordered_buckets,
        entries=entries,
    )

    # Verify against container-recorded golden_dispatch.json if present
    golden_path = os.path.join(eff_cat, "golden_dispatch.json") if has_cat else ""
    table.golden_verification = verify_against_golden_dispatch(table, golden_path)

    # Collect disclosures (policy ops, allow_unlocked critical warning, golden mismatches)
    disc_list: List[Dict[str, Any]] = []
    summ = table.summary()
    if summ["policy_ops"]:
        disc_list.append(
            execution_disclosure(
                "L2",
                "l2.kernel_lock_policy_ops",
                "approximation",
                f"Kernel Lock 中有 {len(summ['policy_ops'])} 个通信算子采用策略绑定（如 RCCL/ReduceScatter 运行期决定算法）："
                + ", ".join(summ["policy_ops"][:8]),
                affects=["comm_kernel_binary", "comm_latency"],
                quantification={"policy_ops": summ["policy_ops"]},
                source="modules/kernel_isa/src/kernel_lock.py",
                severity="info",
            )
        )
    if table.golden_verification.get("failed", 0) > 0:
        disc_list.append(
            execution_disclosure(
                "L2",
                "l2.kernel_lock_golden_mismatch",
                "bias",
                f"Kernel Lock 与容器实录 golden_dispatch.json 存在 {table.golden_verification['failed']} 处不一致",
                affects=["kernel_binding"],
                quantification=table.golden_verification,
                source="modules/kernel_isa/src/kernel_lock.py verify_against_golden_dispatch",
                severity="major",
            )
        )
    if summ["unresolved_ops"] and allow_unlocked:
        disc_list.append(
            execution_disclosure(
                "L2",
                "l2.kernel_lock_allow_unlocked_active",
                "fallback",
                f"开发模式 --allow-unlocked 已开启：{len(summ['unresolved_ops'])} 个算子未在镜像中锁定真实 .co，"
                "结果包含未锁定算子回退，严禁用于正式性能评测",
                affects=["kernel_binding", "real_co_coverage", "step_latency"],
                quantification={"unresolved_ops": summ["unresolved_ops"], "allow_unlocked": True},
                source="modules/kernel_isa/src/kernel_lock.py",
                severity="critical",
            )
        )
    table.disclosures = summarize_disclosures(disc_list)

    # Strict fail-fast unless --allow-unlocked is explicitly set
    table.validate(allow_unlocked=allow_unlocked)
    return table


def verify_kernel_lock(lock_table: KernelLockTable) -> Dict[str, Any]:
    """Produce a compact UI/API-compatible audit summary strictly from an existing KernelLockTable."""
    summ = lock_table.summary()
    # One representative entry per unique (phase, op_name) — prefer decode/M=16 or M=0
    by_op: Dict[Tuple[str, str], KernelLockEntry] = {}
    for e in lock_table.entries:
        k = (e.phase, e.op_name)
        if k not in by_op or e.m_bucket in (0, 16):
            by_op[k] = e

    matches: List[Dict[str, Any]] = []
    counts = {"exact_co": 0, "policy_co": 0, "approx_tile_co": 0, "index_only": 0, "missing_co": 0}
    for (ph, nm), e in sorted(by_op.items()):
        pk = e.primary_kernel
        if e.resolution in ("exact", "composite"):
            tier = "exact_co"
        elif e.resolution == "policy":
            tier = "policy_co"
        elif e.resolution == "nearest_bucket":
            tier = "approx_tile_co"
        else:
            tier = "missing_co"
        counts[tier] += 1
        matches.append({
            "op_name": nm,
            "phase": ph,
            "role": str((e.dispatch or {}).get("family") or e.op_type),
            "arch": lock_table.gfx_arch,
            "precision": str(e.shape_sig),
            "match_tier": tier,
            "resolution": e.resolution,
            "score": 100.0 if tier in ("exact_co", "policy_co") else (85.0 if tier == "approx_tile_co" else 0.0),
            "co_filename": (
                f"composite:{e.reuses_layer_kind}_layer"
                if e.is_composite_layer
                else (pk.co_file if pk else "")
            ),
            "co_path": pk.co_path if pk else "",
            "co_symbol": pk.symbol if pk else "",
            "kernels": [k.to_dict() for k in e.kernels],
            "source": str((e.dispatch or {}).get("rule_source") or "kernel_lock"),
            "catalog_id": pk.catalog_id if pk else lock_table.catalog_id,
            "has_binary": bool(e.is_composite_layer or (pk and pk.co_file)),
            "tile": list(pk.tile) if pk else [0, 0, 0],
            "reason": e.disclosure or f"Locked ({e.resolution}) via {(e.dispatch or {}).get('rule_source', 'kernel_lock')}",
        })

    tot = max(1, len(by_op))
    return {
        "schema": lock_table.schema,
        "arch": lock_table.gfx_arch,
        "catalog_id": lock_table.catalog_id,
        "image_ref": lock_table.image_ref,
        "unique_dag_ops": len(by_op),
        "counts": counts,
        "real_binary_coverage_pct": round(100.0 * (counts["exact_co"] + counts["policy_co"] + counts["approx_tile_co"]) / float(tot), 1),
        "exact_coverage_pct": round(100.0 * counts["exact_co"] / float(tot), 1),
        "locked_ok": summ["locked_ok"],
        "allow_unlocked": summ["allow_unlocked"],
        "unresolved_ops": summ["unresolved_ops"],
        "policy_ops": summ["policy_ops"],
        "golden_verification": lock_table.golden_verification,
        "matches": matches,
        "missing_requests": [],
    }
