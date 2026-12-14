#!/usr/bin/env python3
"""
apply_l4_serving_fixes.py — Atomic patch generator & applier for Layer 4 (modules/serving).

Fixes all P0/P1/P2 bugs and brings Layer 4 to production SGLang / vLLM V1 serving parity:
  [L4-P0-1] kv_cache.py, des_engine.py :
              True steady-state window throughput accounting (fixes ~25-35% drain undercount)
              + authentic recompute preemption (preserves generated_tokens, recomputes isl+generated,
              no double-counting, captures real ITL P99 preemption spikes).
  [L4-P0-2] des_engine.py, fast_engine.py :
              Per-DP-rank scheduler budgets (chunked_prefill_size & max_running_requests per DP rank),
              vLLM V1 decode-first unified budget vs SGLang prefill-first + dynamic new_token_ratio,
              DP-Attention sync modes (`mode_align` / `pad_to_max_rank` / `independent`),
              and queueing-theoretic DP parallel prefill width in fast_engine.
  [L4-P0-3] step_oracle.py :
              Per-rank HIP Graph bucketing (fixes false Eager fallback on DP8 high concurrency),
              orthogonal 3D topology (`attn_tp_size x dp_size x ep_size x moe_tp_size`),
              unified `_eval_graph_layer` vs `_sim_layer_mixed` (`co_override`, `bound_prefill_co`,
              `fused_decode_mla`, `aiter_fp8bmm`, `disabled_custom_ops`, `EPLB eff_routed`,
              `compute_moe_stage1_ctas`, `dbo_enabled`, `graph_pieces_per_layer`, `dp_sync_us`).
  [L4-P0-4] engine.py, des_engine.py, fast_engine.py :
              Inherit Layer 3 FrameworkBundle `hbm_budget` and 3D `topology` instead of discarding them.
  [L4-P1-1] kv_cache.py :
              Refcounted per-DP-rank shared prefix block pool (RadixCache / Paged APC) with LRU
              eviction of unreferenced prefix blocks before triggering preemption.
  [L4-P1-2/3] fast_engine.py, des_engine.py :
              Real 4-iteration Little's Law fixed-point for open-loop mode + production telemetry
              (`ttft_p99_ms`, `e2e_p99_s`, `goodput_req_s`, `recomputed_tokens`, `kv_evictions`,
              `prefix_shared_blocks_peak`, `dp_sync_ms`, `tbo_active_pct`).
  [L4-P2-1] alignment_suite.py, legacy_des_cli.py, legacy_e2e_sim.py, test_serving.py :
              Module-first binary/calibration path lookup, list-aware Axis 0 audit,
              and comprehensive serving-mechanism regression tests.

Usage (from repository root):
  python3 apply_l4_serving_fixes.py --repo . --apply --emit-patch l4_serving_fixes.patch
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import sys
from typing import Callable, Dict, List, Tuple


def _sub_exact(
    text: str,
    pattern: str,
    repl: str | Callable[[re.Match], str],
    expected: int,
    label: str,
) -> str:
    matches = list(re.finditer(pattern, text, flags=re.MULTILINE))
    if len(matches) != expected:
        raise RuntimeError(
            f"Patch hunk [{label}] expected {expected} match(es), found {len(matches)}.\n"
            f"Pattern: {pattern[:160]}..."
        )
    out, n = re.subn(pattern, repl, text, flags=re.MULTILINE)
    assert n == expected
    return out


# ==============================================================================
# 1. modules/serving/src/kv_cache.py  [L4-P0-1, L4-P1-1]
# ==============================================================================
NEW_KV_CACHE_PY = r'''"""
modules/serving/src/kv_cache.py — Request state machine and per-DP-rank KV-cache block pool
with authentic RadixCache / Paged APC shared-prefix refcounting, LRU eviction, and recompute preemption.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Request:
    req_id: int
    arrival_ms: float
    isl: int
    osl: int
    prefix_hit_tokens: int = 0
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    recompute_target_tokens: int = 0  # >= isl; set to isl + generated_tokens on recompute preemption
    input_counted: bool = False
    first_token_ms: float = -1.0
    finish_ms: float = -1.0
    last_token_ms: float = -1.0
    kv_blocks_held: int = 0           # private (non-shared) KV blocks currently held
    shared_prefix_group: int = -1     # active refcounted prefix_group ID (-1 = none)
    shared_prefix_blocks: int = 0     # shared blocks pinned via refcount
    preempt_count: int = 0
    recomputed_tokens: int = 0
    dp_rank: int = 0
    prefix_group: int = 0
    itl_samples_ms: list = field(default_factory=list)

    def __post_init__(self):
        if self.recompute_target_tokens <= 0:
            self.recompute_target_tokens = self.isl

    @property
    def is_prefill_done(self):
        return self.prefilled_tokens >= self.recompute_target_tokens

    @property
    def remaining_prefill(self):
        return max(0, self.recompute_target_tokens - self.prefilled_tokens)

    @property
    def current_kv_len(self):
        if not self.is_prefill_done:
            return self.prefilled_tokens
        return self.isl + self.generated_tokens


class KVCachePool:
    """
    Physical HBM KV-cache block manager for a single DP rank (or TP group).
    Supports SGLang RadixAttention / vLLM Paged APC shared prefix block deduplication,
    reference counting, and LRU eviction of unreferenced cached prefixes under memory pressure.
    """

    def __init__(self, max_tokens, block_size=1, high_watermark=0.95, enable_prefix_sharing=True):
        self.block_size = max(1, int(block_size))
        self.total_blocks = max(1, int(max_tokens // self.block_size))
        self.high_watermark = float(high_watermark)
        self.enable_prefix_sharing = bool(enable_prefix_sharing)
        self.used_blocks = 0           # private + shared resident blocks
        self.shared_blocks = 0         # subset of used_blocks belonging to shared prefix cache
        self.peak_used_blocks = 0
        self.peak_shared_blocks = 0
        self.preemptions = 0
        self.evictions = 0
        self._touch_seq = 0
        # prefix_group -> {"blocks": int, "refcount": int, "last_touch": int}
        self._prefix_entries: Dict[int, Dict[str, int]] = {}

    def blocks_needed(self, tokens):
        if tokens <= 0:
            return 0
        return int(math.ceil(tokens / float(self.block_size)))

    @property
    def utilization(self):
        return self.used_blocks / float(self.total_blocks)

    @property
    def peak_utilization(self):
        return self.peak_used_blocks / float(self.total_blocks)

    def _evictable_blocks(self):
        return sum(e["blocks"] for e in self._prefix_entries.values() if e["refcount"] == 0)

    def _evict_lru_prefix_blocks(self, needed_blocks):
        if needed_blocks <= 0:
            return 0
        freed = 0
        cands = sorted(
            ((e["last_touch"], pg) for pg, e in self._prefix_entries.items() if e["refcount"] == 0),
            key=lambda x: x[0],
        )
        for _, pg in cands:
            if freed >= needed_blocks:
                break
            entry = self._prefix_entries.pop(pg)
            b = entry["blocks"]
            self.used_blocks = max(0, self.used_blocks - b)
            self.shared_blocks = max(0, self.shared_blocks - b)
            self.evictions += 1
            freed += b
        return freed

    def can_allocate(self, extra_blocks):
        cap = int(self.total_blocks * self.high_watermark)
        return (self.used_blocks - self._evictable_blocks() + extra_blocks) <= cap

    def _reserve_capacity(self, extra_blocks):
        if extra_blocks <= 0:
            return True
        cap = int(self.total_blocks * self.high_watermark)
        deficit = (self.used_blocks + extra_blocks) - cap
        if deficit > 0:
            self._evict_lru_prefix_blocks(deficit)
            if (self.used_blocks + extra_blocks) > cap:
                return False
        return True

    def _pin_shared_prefix(self, req):
        if not self.enable_prefix_sharing or req.prefix_hit_tokens <= 0:
            return 0, True
        if req.shared_prefix_group >= 0:
            entry = self._prefix_entries.get(req.shared_prefix_group)
            if entry is not None:
                self._touch_seq += 1
                entry["last_touch"] = self._touch_seq
            return req.shared_prefix_blocks, True

        pg = req.prefix_group
        sh_blocks = req.prefix_hit_tokens // self.block_size
        if sh_blocks <= 0:
            return 0, True

        entry = self._prefix_entries.get(pg)
        self._touch_seq += 1
        if entry is not None:
            grow = max(0, sh_blocks - entry["blocks"])
            if grow > 0:
                if not self._reserve_capacity(grow):
                    return 0, False
                entry["blocks"] += grow
                self.used_blocks += grow
                self.shared_blocks += grow
            entry["refcount"] += 1
            entry["last_touch"] = self._touch_seq
            req.shared_prefix_group = pg
            req.shared_prefix_blocks = sh_blocks
            if self.used_blocks > self.peak_used_blocks:
                self.peak_used_blocks = self.used_blocks
            if self.shared_blocks > self.peak_shared_blocks:
                self.peak_shared_blocks = self.shared_blocks
            return sh_blocks, True

        if not self._reserve_capacity(sh_blocks):
            return 0, False
        self._prefix_entries[pg] = {
            "blocks": sh_blocks,
            "refcount": 1,
            "last_touch": self._touch_seq,
        }
        self.used_blocks += sh_blocks
        self.shared_blocks += sh_blocks
        req.shared_prefix_group = pg
        req.shared_prefix_blocks = sh_blocks
        if self.used_blocks > self.peak_used_blocks:
            self.peak_used_blocks = self.used_blocks
        if self.shared_blocks > self.peak_shared_blocks:
            self.peak_shared_blocks = self.shared_blocks
        return sh_blocks, True

    def ensure_request_blocks(self, req, target_kv_tokens):
        sh_blocks, ok = self._pin_shared_prefix(req)
        if not ok:
            return False
        shared_tokens = sh_blocks * self.block_size
        private_tokens = max(0, target_kv_tokens - shared_tokens)
        need_priv = self.blocks_needed(private_tokens)
        delta = need_priv - req.kv_blocks_held
        if delta <= 0:
            return True
        if not self._reserve_capacity(delta):
            return False
        req.kv_blocks_held = need_priv
        self.used_blocks += delta
        if self.used_blocks > self.peak_used_blocks:
            self.peak_used_blocks = self.used_blocks
        return True

    def release_request(self, req):
        if req.kv_blocks_held > 0:
            self.used_blocks = max(0, self.used_blocks - req.kv_blocks_held)
            req.kv_blocks_held = 0
        if req.shared_prefix_group >= 0:
            entry = self._prefix_entries.get(req.shared_prefix_group)
            if entry is not None:
                entry["refcount"] = max(0, entry["refcount"] - 1)
                self._touch_seq += 1
                entry["last_touch"] = self._touch_seq
            req.shared_prefix_group = -1
            req.shared_prefix_blocks = 0

    def has_cached_prefix(self, prefix_group):
        return prefix_group in self._prefix_entries


class DPClusterKVCache:
    """Manages per-DP-rank KVCachePools so per-rank fragmentation, shared prefixes & imbalance are faithfully captured."""

    def __init__(self, dp_ranks, max_tokens_per_rank, block_size=1, high_watermark=0.95, enable_prefix_sharing=True):
        self.dp_ranks = max(1, int(dp_ranks))
        self.block_size = max(1, int(block_size))
        self.pools = [
            KVCachePool(
                max_tokens_per_rank,
                block_size=block_size,
                high_watermark=high_watermark,
                enable_prefix_sharing=enable_prefix_sharing,
            )
            for _ in range(self.dp_ranks)
        ]

    def pool(self, rank):
        return self.pools[rank % self.dp_ranks]

    def can_admit(self, rank, req, target_kv_tokens, conservativeness=1.0, new_token_ratio=1.0):
        p = self.pool(rank)
        rem_gen = max(0, req.osl - req.generated_tokens)
        # SGLang conservative admission reserves extra headroom proportional to dynamic new_token_ratio
        est_tokens = target_kv_tokens + int(rem_gen * max(0.0, new_token_ratio) * 0.15 * conservativeness)
        sh_tok = 0
        extra_sh_blocks = 0
        if p.enable_prefix_sharing and req.prefix_hit_tokens > 0:
            sh_blocks = req.prefix_hit_tokens // p.block_size
            sh_tok = sh_blocks * p.block_size
            if req.shared_prefix_group < 0 and not p.has_cached_prefix(req.prefix_group):
                extra_sh_blocks = sh_blocks
        need_priv = p.blocks_needed(max(0, est_tokens - sh_tok))
        delta = max(0, need_priv - req.kv_blocks_held) + extra_sh_blocks
        return p.can_allocate(delta)

    def ensure_request_blocks(self, req, target_kv_tokens):
        return self.pool(req.dp_rank).ensure_request_blocks(req, target_kv_tokens)

    def release_request(self, req):
        self.pool(req.dp_rank).release_request(req)

    def record_preemption(self, req):
        self.pool(req.dp_rank).preemptions += 1

    @property
    def preemptions(self):
        return sum(p.preemptions for p in self.pools)

    @property
    def evictions(self):
        return sum(p.evictions for p in self.pools)

    @property
    def peak_utilization(self):
        return max(p.peak_utilization for p in self.pools)

    @property
    def avg_peak_utilization(self):
        return sum(p.peak_utilization for p in self.pools) / float(self.dp_ranks)

    @property
    def peak_shared_blocks(self):
        return sum(p.peak_shared_blocks for p in self.pools)
'''


def patch_kv_cache(src: str) -> str:
    assert "class DPClusterKVCache" in src and "class Request" in src
    return NEW_KV_CACHE_PY


# ==============================================================================
# 2. modules/serving/src/step_oracle.py  [L4-P0-3, L4-P1-4]
# ==============================================================================
def patch_step_oracle(src: str) -> str:
    src = _sub_exact(
        src,
        r'from modules\.framework_graph\.src\.adapter import pad_to_hip_graph_bucket',
        'from modules.framework_graph.src.adapter import pad_to_hip_graph_bucket, resolve_parallel_topology',
        1,
        "L4-P0-3a import resolve_parallel_topology in step_oracle.py",
    )

    # Upgrade __init__ to accept & resolve orthogonal 3D topology
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)def __init__\(self, cache, model, gpu, profile, parallel="ep8", mtp_k=0, mtp_alpha=0\.80, exec_graph=None\):\r?\n'
        r'[ \t]*self\.cache = cache\r?\n'
        r'[ \t]*self\.model = model\r?\n'
        r'[ \t]*self\.gpu = gpu\r?\n'
        r'[ \t]*self\.profile = profile\r?\n'
        r'[ \t]*self\.parallel = parallel\r?\n'
        r'[ \t]*self\.is_tp = str\(parallel\)\.lower\(\)\.startswith\("tp"\)\r?\n'
        r'[ \t]*self\.active_gpus = int\(parallel\[2:\]\) if \(self\.is_tp and parallel\[2:\]\.isdigit\(\)\) else int\(gpu\["num_gpus"\]\)',
        r'\g<ind>def __init__(self, cache, model, gpu, profile, parallel="ep8", mtp_k=0, mtp_alpha=0.80, exec_graph=None, topology=None):\n'
        r'\g<ind>    self.cache = cache\n'
        r'\g<ind>    self.model = model\n'
        r'\g<ind>    self.gpu = gpu\n'
        r'\g<ind>    self.profile = profile\n'
        r'\g<ind>    self.topology = topology or (exec_graph.get("topology") if isinstance(exec_graph, dict) else None) or resolve_parallel_topology(\n'
        r'\g<ind>        parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model\n'
        r'\g<ind>    )\n'
        r'\g<ind>    self.parallel = self.topology["parallel"]\n'
        r'\g<ind>    self.attn_tp = max(1, int(self.topology["attn_tp_size"]))\n'
        r'\g<ind>    self.dp_size = max(1, int(self.topology["dp_size"]))\n'
        r'\g<ind>    self.ep_size = max(1, int(self.topology["ep_size"]))\n'
        r'\g<ind>    self.moe_tp = max(1, int(self.topology["moe_tp_size"]))\n'
        r'\g<ind>    self.is_tp = self.attn_tp > 1\n'
        r'\g<ind>    self.is_ep = self.ep_size > 1\n'
        r'\g<ind>    self.active_gpus = max(1, int(self.topology["world_size"]))',
        1,
        "L4-P0-3b 3D topology in HeteroSimStepOracle.__init__",
    )

    # Forward co_override in _sim_gemm and _sim_bmm
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)def _sim_gemm\(self, M, N, K\):\r?\n'
        r'[\s\S]*?'
        r'[ \t]*gemm_co = self\.gpu\.get\("gemm_fp8_skinny", self\.gpu\["gemm_fp8"\]\) if M <= 16 else self\.gpu\["gemm_fp8"\]',
        lambda m: m.group(0)
        .replace("def _sim_gemm(self, M, N, K):", 'def _sim_gemm(self, M, N, K, co_override=""):')
        .replace(
            'gemm_co = self.gpu.get("gemm_fp8_skinny", self.gpu["gemm_fp8"]) if M <= 16 else self.gpu["gemm_fp8"]',
            'gemm_co = co_override if (co_override and M > 16) else (self.gpu.get("gemm_fp8_skinny", co_override or self.gpu["gemm_fp8"]) if M <= 16 else self.gpu["gemm_fp8"])',
        ),
        1,
        "L4-P0-3c co_override in _sim_gemm",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)def _sim_bmm\(self, B_heads, M, N, K\):\r?\n'
        r'[\s\S]*?'
        r'[ \t]*gemm_co = self\.gpu\.get\("gemm_fp8_skinny", self\.gpu\["gemm_fp8"\]\) if M <= 16 else self\.gpu\["gemm_fp8"\]',
        lambda m: m.group(0)
        .replace("def _sim_bmm(self, B_heads, M, N, K):", 'def _sim_bmm(self, B_heads, M, N, K, co_override=""):')
        .replace(
            'gemm_co = self.gpu.get("gemm_fp8_skinny", self.gpu["gemm_fp8"]) if M <= 16 else self.gpu["gemm_fp8"]',
            'gemm_co = co_override if (co_override and M > 16) else (self.gpu.get("gemm_fp8_skinny", co_override or self.gpu["gemm_fp8"]) if M <= 16 else self.gpu["gemm_fp8"])',
        ),
        1,
        "L4-P0-3d co_override in _sim_bmm",
    )

    # Use attn_tp in _sim_tp_allreduce & support both SGLang TBO and vLLM DBO in _can_use_tbo
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)tp_gpus = max\(2, self\.active_gpus\)',
        r'\g<ind>tp_gpus = max(2, self.attn_tp if self.attn_tp > 1 else self.active_gpus)',
        1,
        "L4-P0-3e attn_tp in _sim_tp_allreduce",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)def _can_use_tbo\(self, dec_seqs_rank, pf_tok_rank\):\r?\n'
        r'[ \t]*p = self\.profile\r?\n'
        r'[ \t]*if not p\.get\("tbo_enabled", True\):\r?\n'
        r'[ \t]*return False\r?\n'
        r'[ \t]*if p\.get\("mori_overlap_mode", "serial"\) != "tbo-sdma":\r?\n'
        r'[ \t]*return False\r?\n'
        r'[ \t]*min_bs = int\(p\.get\("tbo_min_batch_size", 2\)\)\r?\n'
        r'[ \t]*return \(dec_seqs_rank \+ \(1 if pf_tok_rank > 0 else 0\)\) >= min_bs',
        r'\g<ind>def _can_use_tbo(self, dec_seqs_rank, pf_tok_rank, dec_q_len=1):\n'
        r'\g<ind>    p = self.profile\n'
        r'\g<ind>    dbo_on = bool(p.get("dbo_enabled", False))\n'
        r'\g<ind>    tbo_on = bool(p.get("tbo_enabled", False)) and (p.get("mori_overlap_mode", "serial") == "tbo-sdma")\n'
        r'\g<ind>    if not (tbo_on or dbo_on):\n'
        r'\g<ind>        return False\n'
        r'\g<ind>    if dbo_on and not tbo_on:\n'
        r'\g<ind>        thresh = int(p.get("dbo_decode_token_threshold", 32) or 32)\n'
        r'\g<ind>        return (dec_seqs_rank * max(1, dec_q_len) + pf_tok_rank) >= thresh\n'
        r'\g<ind>    min_bs = int(p.get("tbo_min_batch_size", 2))\n'
        r'\g<ind>    return (dec_seqs_rank + (1 if pf_tok_rank > 0 else 0)) >= min_bs',
        1,
        "L4-P0-3f support both SGLang TBO & vLLM DBO in _can_use_tbo",
    )

    # Unify & upgrade _eval_graph_layer() to consume DAG IR v1.2, 3D topology, co_override,
    # bound_prefill_co, fused_decode_mla, aiter_fp8bmm, EPLB eff_routed, compute_moe_stage1_ctas
    old_eval_graph = (
        r'(?P<ind>[ \t]*)def _eval_graph_layer\(self, ops, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,\r?\n'
        r'[ \t]*pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor\):\r?\n'
        r'[\s\S]*?'
        r'[ \t]*return \{"proj": proj_us, "attn": attn_us, "ffn": ffn_us, "glue": glue_us, "comm": comm_us, "active_exp_local": active_exp_local\}'
    )
    new_eval_graph = r'''def _eval_graph_layer(self, ops, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                      pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor):
    """
    Execute a layer's traced operator DAG (schema v1.1/v1.2) node by node, honoring
    orthogonal 3D parallelism (attn_tp x dp x ep x moe_tp), exact `.co` bindings (decode + prefill),
    unfused custom_ops, aiter_fp8bmm, fused_decode_mla, EPLB redundant experts, and TBO/DBO overlap.
    """
    g = self.gpu
    arch = g["single_arch"]
    multi_arch = g["multi_arch"]
    cus = g["cus"]
    dp_ranks = self.dp_size
    ep_size = self.ep_size
    mori_quant = self.profile.get("mori_quant", "bf16")
    eplb_extra = int(self.profile.get("eplb_num_redundant_experts", 0)) if self.profile.get("eplb_enabled", False) else 0

    if dp_ranks <= 1:
        dec_seqs_rank = dec_seqs
        pf_tok_rank = pf_tokens
        M_a = max(1, total_tokens_padded)
    else:
        dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else (max(1, int(math.ceil(dec_seqs / float(dp_ranks)))) if dec_seqs > 0 else 0)
        pf_tok_rank = pf_tok_max_rank
        M_a = max(1, dec_seqs_rank * dec_q_len + pf_tok_rank)

    proj_us = attn_us = ffn_us = glue_us = comm_us = 0.0
    disp_us = comb_us = shared_ffn_us = routed_us = 0.0
    fmoe_s1_us = fmoe_s2_us = 0.0
    active_exp_local = 0
    tbo_active = False

    has_explicit_s2 = any(o.get("op_type") == "fmoe_s2" for o in ops)
    has_mori_quant_glue = any("mori_fp8" in o.get("name", "") for o in ops)
    dsa_topk = int(self.model.get("dsa_topk_tokens", 0) or 0)
    eff_dec_kv_len = min(dec_kv_len, dsa_topk) if (dsa_topk > 0 and dec_kv_len > dsa_topk) else dec_kv_len

    for op in ops:
        otype = op["op_type"]
        pr = op.get("params", {})
        co_override = op.get("bound_co", "")
        prefill_co = op.get("bound_prefill_co") or g["fmha_prefill"]

        if otype == "gemm":
            t = self._sim_gemm(M_a, pr["N"], pr["K"], co_override=co_override)
            if "shared_expert" in op["name"]:
                shared_ffn_us += t
                ffn_us += t
            elif any(k in op["name"] for k in ("dense_", "moe_router")):
                ffn_us += t
            else:
                proj_us += t
        elif otype == "bmm":
            proj_us += self._sim_bmm(pr.get("B_heads", 1), M_a, pr["N"], pr["K"], co_override=co_override)
        elif otype == "mla_absorb":
            hl = pr["heads_local"]
            fp8bmm_on = pr.get("aiter_fp8bmm", self.profile.get("aiter_fp8bmm", True))
            bmm_mult = 1.0 if fp8bmm_on else 1.15
            if pf_tok_rank > 0 and dec_seqs_rank == 0:
                proj_us += self._sim_gemm(M_a, hl * (pr["qk_nope"] + pr["v_dim"]), pr["kv_lora"], co_override=co_override)
            else:
                proj_us += bmm_mult * (
                    self._sim_bmm(hl, M_a, pr["kv_lora"], pr["qk_nope"], co_override=co_override)
                    + self._sim_bmm(hl, M_a, pr["v_dim"], pr["kv_lora"], co_override=co_override)
                )
        elif otype == "mla_attn":
            hl = pr["heads_local"]
            op_dsa = int(pr.get("dsa_topk_tokens", dsa_topk) or 0)
            local_dec_kv = min(dec_kv_len, op_dsa) if (op_dsa > 0 and dec_kv_len > op_dsa) else eff_dec_kv_len
            if dec_seqs_rank > 0:
                use_mtp_co = (dec_q_len > 1 and g["mla_decode_mtp"] != g["mla_decode"])
                mla_co = g["mla_decode_mtp"] if use_mtp_co else (co_override or g["mla_decode"])
                qh = 16 if use_mtp_co else g["mla_qh"]
                q_tile_mult = max(1, int(math.ceil(dec_q_len / 4.0)))
                head_groups = max(1, hl // qh)
                base_ctas = max(1, dec_seqs_rank * q_tile_mult * head_groups)
                tot_kv = max(1, int(math.ceil(local_dec_kv / float(g["mla_base_kv"]))))
                kv_splits = min(32, max(1, cus // base_ctas), max(1, tot_kv // 2))
                kv_iters = max(1, int(math.ceil(tot_kv / float(kv_splits))))
                gdim = (dec_seqs_rank * q_tile_mult, head_groups, kv_splits)
                if kv_splits > 1:
                    dec_t = self.cache.run_mla_stage1_stage2_persistent(
                        arch, mla_co, base_ctas * kv_splits, 4, kv_iters,
                        dec_seqs_rank * dec_q_len * hl * pr["v_dim"] * 2 * kv_splits, cus=cus, grid_dim=gdim
                    )
                else:
                    dec_t = self.cache.run_real_co(
                        arch, mla_co, base_ctas, 4, kv_iters, scale_ctas_cap=cus, sharing_mode="mla-stage1", grid_dim=gdim
                    )["us"]
                fused_mla = pr.get("fused_decode_mla", self.profile.get("fused_decode_mla", True))
                if not fused_mla:
                    dec_t *= 1.35
                attn_us += dec_t
            if pf_tok_rank > 0:
                q_blocks = max(1, int(math.ceil(pf_tok_rank / 128.0)))
                kv_iters = max(1, int(math.ceil((max(pf_kv_len, pf_tok_rank) * 0.5) / 64.0)))
                attn_us += self.cache.run_real_co(arch, prefill_co, max(1, q_blocks * hl), 4, kv_iters, scale_ctas_cap=cus)["us"]
        elif otype == "gqa_attn":
            hl = pr["heads_local"]
            kvl = pr["kv_heads_local"]
            if dec_seqs_rank > 0:
                pa_ctas = max(1, dec_seqs_rank * kvl * max(1, dec_q_len))
                kv_iters = max(1, int(math.ceil(dec_kv_len / 16.0)))
                attn_us += self.cache.run_real_co(arch, co_override or g["paged_attn"], pa_ctas, 4, kv_iters, scale_ctas_cap=cus)["us"]
            if pf_tok_rank > 0:
                q_blocks = max(1, int(math.ceil(pf_tok_rank / 128.0)))
                kv_iters = max(1, int(math.ceil((max(pf_kv_len, pf_tok_rank) * 0.5) / 64.0)))
                attn_us += self.cache.run_real_co(arch, prefill_co, max(1, q_blocks * hl), 4, kv_iters, scale_ctas_cap=cus)["us"]
        elif otype == "topk":
            topk_ctas = max(1, int(math.ceil(M_a / 12.0)))
            ffn_us += self.cache.run_real_co(arch, co_override or g["topk"], topk_ctas, 4, 1, scale_ctas_cap=cus)["us"]
        elif otype == "fmoe":
            n_r, topk, exp_gpu, inter_l, H = pr["n_routed"], pr["topk"], pr["experts_per_gpu"], pr["moe_inter_local"], pr["H"]
            eff_routed = n_r + max(0, eplb_extra)
            tot_routed = total_tokens_padded * topk
            avg_tok = tot_routed / float(eff_routed)
            p_act = 1.0 - math.pow(1.0 - topk / float(eff_routed), total_tokens_padded)
            active_exp_local = max(1, int(math.ceil(exp_gpu * p_act)))
            eff_tok = max(1, int(math.ceil((avg_tok / max(p_act, 1e-6)) * skew_factor)))
            fm, fgu, fk = g.get("fmoe_tile", (32, 256, 128))
            if pr.get("aiter_fmoe_block_m"):
                fm = int(pr["aiter_fmoe_block_m"])
            m_tiles = max(1, int(math.ceil(eff_tok / float(fm))))
            fmoe_co = co_override or g["fmoe_fp8"]
            fmoe_ctas_s1, _ = compute_moe_stage1_ctas(
                active_exp_local, m_tiles, inter_l, fgu,
                fused_gate_up_per_tile=g.get("fmoe_s1_fused_gu", True),
                co_name=fmoe_co,
            )
            t_moe_s1 = self.cache.run_real_co(
                arch, fmoe_co, fmoe_ctas_s1, 4,
                max(1, int(math.ceil(H / float(fk)))), scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles, active_exp_local, 1)
            )["us"]
            t_moe_s2 = 0.0
            if (not has_explicit_s2) and self.profile.get("aiter_fmoe_2stage", g.get("fmoe_2stage", True)):
                s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                m_tiles_s2 = max(1, int(math.ceil(eff_tok / float(s2m))))
                n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                s2_co = g.get("fmoe_fp8_s2", g["fmoe_fp8"])
                t_moe_s2 = self.cache.run_real_co(
                    arch, s2_co, active_exp_local * m_tiles_s2 * n_tiles_s2, 4,
                    max(1, int(math.ceil(inter_l / float(s2k)))), scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1)
                )["us"]
            fmoe_s1_us += t_moe_s1
            fmoe_s2_us += t_moe_s2
            routed_us += (t_moe_s1 + t_moe_s2)
            ffn_us += (t_moe_s1 + t_moe_s2)
            if not has_mori_quant_glue and self.is_ep:
                if mori_quant == "fp8-blockwise":
                    glue_us += self.cache.run_glue_stream(arch, M_a * topk * H * 2, valu_per_line=12, cus=cus, tag="mori_fp8_blockwise")
                elif mori_quant == "fp8-direct-cast":
                    glue_us += self.cache.run_glue_stream(arch, M_a * topk * H * 2, valu_per_line=3, cus=cus, tag="mori_fp8_direct_cast")
        elif otype == "fmoe_s2":
            n_r, topk, exp_gpu, inter_l, H = pr["n_routed"], pr["topk"], pr["experts_per_gpu"], pr["moe_inter_local"], pr["H"]
            eff_routed = n_r + max(0, eplb_extra)
            tot_routed = total_tokens_padded * topk
            avg_tok = tot_routed / float(eff_routed)
            p_act = 1.0 - math.pow(1.0 - topk / float(eff_routed), total_tokens_padded)
            active_exp_local = max(1, int(math.ceil(exp_gpu * p_act)))
            eff_tok = max(1, int(math.ceil((avg_tok / max(p_act, 1e-6)) * skew_factor)))
            s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
            m_tiles_s2 = max(1, int(math.ceil(eff_tok / float(s2m))))
            n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
            t_moe_s2 = self.cache.run_real_co(
                arch, co_override or g.get("fmoe_fp8_s2", g["fmoe_fp8"]),
                active_exp_local * m_tiles_s2 * n_tiles_s2, 4,
                max(1, int(math.ceil(inter_l / float(s2k)))), scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1)
            )["us"]
            fmoe_s2_us += t_moe_s2
            routed_us += t_moe_s2
            ffn_us += t_moe_s2
        elif otype == "glue":
            glue_us += self.cache.run_glue_stream(
                arch, M_a * pr["bytes_per_tok"], valu_per_line=pr.get("valu_per_line", 4), cus=cus, tag=pr.get("tag", op["name"])
            )
        elif otype == "comm_ep_dispatch":
            ep_n = max(2, int(pr.get("ngpu", ep_size)))
            b = int(M_a * pr["topk"] * pr["H"] * 1.0 * ((ep_n - 1.0) / float(ep_n)))
            bq = _snap_grid(max(16384, b), _COMM_GRID)
            disp_us += self.cache.run_xgmi_comm(multi_arch, bq, mode="alltoall") * (0.25 + 0.75 * (b / float(bq)))
        elif otype == "comm_ep_combine":
            ep_n = max(2, int(pr.get("ngpu", ep_size)))
            bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
            b = int(M_a * pr["topk"] * pr["H"] * bpe * ((ep_n - 1.0) / float(ep_n)))
            bq = _snap_grid(max(16384, b), _COMM_GRID)
            comb_us += self.cache.run_xgmi_comm(multi_arch, bq, mode="alltoall") * (0.25 + 0.75 * (b / float(bq)))
        elif otype == "comm_tp_allreduce":
            b = M_a * pr["bytes_per_tok"]
            comm_us += self._sim_tp_allreduce(multi_arch, b)

    if disp_us + comb_us > 0.0:
        raw = disp_us + comb_us
        if self._can_use_tbo(dec_seqs_rank, pf_tok_rank, dec_q_len=dec_q_len):
            tbo_active = True
            exp_d = max(0.0, disp_us * 0.5 - (attn_us + shared_ffn_us) * 0.5) + disp_us * 0.25
            exp_c = max(0.0, comb_us * 0.5 - routed_us * 0.5) + comb_us * 0.25
            comm_us += min(raw, exp_d + exp_c)
        else:
            comm_us += raw

    return {
        "proj": proj_us, "attn": attn_us, "ffn": ffn_us,
        "fmoe_s1": fmoe_s1_us, "fmoe_s2": fmoe_s2_us,
        "glue": glue_us, "synthetic": glue_us, "comm": comm_us,
        "active_exp_local": active_exp_local, "tbo_active": tbo_active,
    }'''
    src = _sub_exact(
        src,
        old_eval_graph,
        lambda m: "\n".join(m.group("ind") + ln for ln in new_eval_graph.splitlines()),
        1,
        "L4-P0-3g unify _eval_graph_layer with DAG IR v1.2 & 3D topology",
    )

    # Upgrade _sim_layer_mixed to use orthogonal 3D topology, aiter_fp8bmm, disabled_custom_ops, and tbo_active
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)eff_gpus = self\.active_gpus\r?\n'
        r'[ \t]*if self\.is_tp:\r?\n'
        r'[ \t]*attn_tp = eff_gpus\r?\n'
        r'[ \t]*M_a = max\(1, total_tokens_padded\)\r?\n'
        r'[ \t]*dec_seqs_rank = dec_seqs\r?\n'
        r'[ \t]*pf_tok_rank = pf_tokens\r?\n'
        r'[ \t]*experts_per_gpu = eff_routed\r?\n'
        r'[ \t]*moe_inter_local = m\["moe_inter"\] // eff_gpus if m\["moe_inter"\] else 0\r?\n'
        r'[ \t]*shared_inter_local = \(m\["n_shared"\] \* m\["moe_inter"\] // eff_gpus\) if m\["moe_inter"\] else 0\r?\n'
        r'[ \t]*else:[^\n]*\r?\n'
        r'[ \t]*attn_tp = 1\r?\n'
        r'[ \t]*dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else \(max\(1, int\(math\.ceil\(dec_seqs / float\(ngpu\)\)\)\) if dec_seqs > 0 else 0\)\r?\n'
        r'[ \t]*pf_tok_rank = pf_tok_max_rank\r?\n'
        r'[ \t]*M_a = max\(1, dec_seqs_rank \* dec_q_len \+ pf_tok_rank\)\r?\n'
        r'[ \t]*experts_per_gpu = max\(1, eff_routed // ngpu\) if eff_routed else 0\r?\n'
        r'[ \t]*moe_inter_local = m\["moe_inter"\]\r?\n'
        r'[ \t]*shared_inter_local = m\["n_shared"\] \* m\["moe_inter"\]',
        r'\g<ind>attn_tp = self.attn_tp\n'
        r'\g<ind>dp_ranks = self.dp_size\n'
        r'\g<ind>ep_size = self.ep_size\n'
        r'\g<ind>moe_tp = self.moe_tp\n'
        r'\g<ind>if dp_ranks <= 1:\n'
        r'\g<ind>    M_a = max(1, total_tokens_padded)\n'
        r'\g<ind>    dec_seqs_rank = dec_seqs\n'
        r'\g<ind>    pf_tok_rank = pf_tokens\n'
        r'\g<ind>else:\n'
        r'\g<ind>    dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else (max(1, int(math.ceil(dec_seqs / float(dp_ranks)))) if dec_seqs > 0 else 0)\n'
        r'\g<ind>    pf_tok_rank = pf_tok_max_rank\n'
        r'\g<ind>    M_a = max(1, dec_seqs_rank * dec_q_len + pf_tok_rank)\n'
        r'\g<ind>experts_per_gpu = max(1, eff_routed // ep_size) if (eff_routed and self.is_ep) else eff_routed\n'
        r'\g<ind>moe_inter_local = max(1, m["moe_inter"] // moe_tp) if m["moe_inter"] else 0\n'
        r'\g<ind>shared_inter_local = (m["n_shared"] * m["moe_inter"] // attn_tp) if m["moe_inter"] else 0',
        1,
        "L4-P0-3h 3D topology in _sim_layer_mixed",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)t_kvb = \(\r?\n'
        r'[ \t]*self\._sim_bmm\(heads_local, M_a, m\["kv_lora"\], m\["qk_nope"\]\)\r?\n'
        r'[ \t]*\+ self\._sim_bmm\(heads_local, M_a, m\["v_dim"\], m\["kv_lora"\]\)\r?\n'
        r'[ \t]*\)',
        r'\g<ind>bmm_mult = 1.0 if self.profile.get("aiter_fp8bmm", True) else 1.15\n'
        r'\g<ind>t_kvb = bmm_mult * (\n'
        r'\g<ind>    self._sim_bmm(heads_local, M_a, m["kv_lora"], m["qk_nope"])\n'
        r'\g<ind>    + self._sim_bmm(heads_local, M_a, m["v_dim"], m["kv_lora"])\n'
        r'\g<ind>)',
        1,
        "L4-P1-4a aiter_fp8bmm in _sim_layer_mixed",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)dense_inter_local = m\["dense_inter"\] // \(eff_gpus if self\.is_tp else 1\)',
        r'\g<ind>dense_inter_local = max(1, m["dense_inter"] // attn_tp)',
        1,
        "L4-P0-3i dense_inter_local uses attn_tp",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)rmsnorm_mult = 1\.0 if \(self\.is_tp and self\.profile\.get\("fused_allreduce_rmsnorm", False\)\) else 2\.0\r?\n'
        r'[ \t]*glue_us = \(\r?\n'
        r'[ \t]*rmsnorm_mult \* self\.cache\.run_glue_stream\(arch, act_bytes, valu_per_line=6, cus=cus, tag="rmsnorm_qnt"\)\r?\n'
        r'[ \t]*\+ self\.cache\.run_glue_stream\(arch, kv_append_bytes \+ act_bytes // 4, valu_per_line=8, cus=cus, tag="rope_kv"\)\r?\n'
        r'[ \t]*\)',
        r'\g<ind>disabled_ops = {str(x).strip().lower() for x in (self.profile.get("disabled_custom_ops") or [])}\n'
        r'\g<ind>unfused_nq = ("-rms_norm" in disabled_ops) or ("-quant_fp8" in disabled_ops) or (self.profile.get("custom_quant_fp8") is False)\n'
        r'\g<ind>rmsnorm_mult = 1.0 if (self.is_tp and self.profile.get("fused_allreduce_rmsnorm", False) and "-rms_norm" not in disabled_ops) else 2.0\n'
        r'\g<ind>if unfused_nq:\n'
        r'\g<ind>    nq_us = rmsnorm_mult * (\n'
        r'\g<ind>        self.cache.run_glue_stream(arch, act_bytes * 2, valu_per_line=4, cus=cus, tag="rmsnorm_unfused")\n'
        r'\g<ind>        + self.cache.run_glue_stream(arch, int(act_bytes * 1.5), valu_per_line=4, cus=cus, tag="fp8_quant_unfused")\n'
        r'\g<ind>    )\n'
        r'\g<ind>else:\n'
        r'\g<ind>    nq_us = rmsnorm_mult * self.cache.run_glue_stream(arch, act_bytes, valu_per_line=6, cus=cus, tag="rmsnorm_qnt")\n'
        r'\g<ind>glue_us = nq_us + self.cache.run_glue_stream(arch, kv_append_bytes + act_bytes // 4, valu_per_line=8, cus=cus, tag="rope_kv")',
        1,
        "L4-P1-4b unfused norm+quant in _sim_layer_mixed",
    )

    # 3D hybrid comm in _sim_layer_mixed (supports pure TP, pure EP, TP+EP hybrid, and DP+TP+EP)
    old_comm_block = (
        r'(?P<ind>[ \t]*)# E\. Intra-Node xGMI3 / QuickReduce / MoRI-EP Communication\r?\n'
        r'[ \t]*if self\.is_tp:\r?\n'
        r'[ \t]*ar_bytes = total_tokens_padded \* H \* 2\r?\n'
        r'[ \t]*comm_us = 2\.0 \* self\._sim_tp_allreduce\(multi_arch, ar_bytes\)\r?\n'
        r'[ \t]*else:\r?\n'
        r'[ \t]*if layer_type == "dense" or m\["n_routed"\] <= 0:\r?\n'
        r'[ \t]*comm_us = 0\.0\r?\n'
        r'[ \t]*else:\r?\n'
        r'[ \t]*dispatch_bytes = int\(M_a \* m\["topk"\] \* H \* 1\.0 \* \(\(ngpu - 1\.0\) / ngpu\)\)\r?\n'
        r'[ \t]*comb_bpe = 2\.0 if mori_quant == "bf16" else \(1\.008 if mori_quant == "fp8-blockwise" else 1\.0\)\r?\n'
        r'[ \t]*combine_bytes = int\(M_a \* m\["topk"\] \* H \* comb_bpe \* \(\(ngpu - 1\.0\) / ngpu\)\)\r?\n'
        r'[ \t]*disp_b_q = _snap_grid\(max\(16384, dispatch_bytes\), _COMM_GRID\)\r?\n'
        r'[ \t]*comb_b_q = _snap_grid\(max\(16384, combine_bytes\), _COMM_GRID\)\r?\n'
        r'[ \t]*disp_us = self\.cache\.run_xgmi_comm\(multi_arch, disp_b_q, mode="alltoall"\) \* \(0\.25 \+ 0\.75 \* \(dispatch_bytes / float\(disp_b_q\)\)\)\r?\n'
        r'[ \t]*comb_us = self\.cache\.run_xgmi_comm\(multi_arch, comb_b_q, mode="alltoall"\) \* \(0\.25 \+ 0\.75 \* \(combine_bytes / float\(comb_b_q\)\)\)\r?\n'
        r'[ \t]*raw_comm_us = disp_us \+ comb_us\r?\n'
        r'[ \t]*if self\._can_use_tbo\(dec_seqs_rank, pf_tok_rank\):\r?\n'
        r'[ \t]*t_attn_shared = attn_us \+ shared_ffn_us\r?\n'
        r'[ \t]*t_routed = fmoe_s1_us \+ fmoe_s2_us\r?\n'
        r'[ \t]*exposed_disp = max\(0\.0, disp_us \* 0\.5 - t_attn_shared \* 0\.5\) \+ disp_us \* 0\.25\r?\n'
        r'[ \t]*exposed_comb = max\(0\.0, comb_us \* 0\.5 - t_routed \* 0\.5\) \+ comb_us \* 0\.25\r?\n'
        r'[ \t]*comm_us = min\(raw_comm_us, exposed_disp \+ exposed_comb\)\r?\n'
        r'[ \t]*else:\r?\n'
        r'[ \t]*comm_us = raw_comm_us'
    )
    new_comm_block = r"""# E. Intra-Node xGMI3 / QuickReduce / MoRI-EP Communication (3D topology-aware)
comm_us = 0.0
tbo_active = False
if self.is_tp:
    ar_bytes = M_a * H * 2
    n_ar = 2.0 if (layer_type == "dense" or m["n_routed"] <= 0 or not self.is_ep or self.moe_tp > 1) else 1.0
    comm_us += n_ar * self._sim_tp_allreduce(multi_arch, ar_bytes)
if self.is_ep and layer_type == "moe" and m["n_routed"] > 0:
    ep_n = max(2, ep_size)
    dispatch_bytes = int(M_a * m["topk"] * H * 1.0 * ((ep_n - 1.0) / float(ep_n)))
    comb_bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
    combine_bytes = int(M_a * m["topk"] * H * comb_bpe * ((ep_n - 1.0) / float(ep_n)))
    disp_b_q = _snap_grid(max(16384, dispatch_bytes), _COMM_GRID)
    comb_b_q = _snap_grid(max(16384, combine_bytes), _COMM_GRID)
    disp_us = self.cache.run_xgmi_comm(multi_arch, disp_b_q, mode="alltoall") * (0.25 + 0.75 * (dispatch_bytes / float(disp_b_q)))
    comb_us = self.cache.run_xgmi_comm(multi_arch, comb_b_q, mode="alltoall") * (0.25 + 0.75 * (combine_bytes / float(comb_b_q)))
    raw_comm_us = disp_us + comb_us
    if self._can_use_tbo(dec_seqs_rank, pf_tok_rank, dec_q_len=dec_q_len):
        tbo_active = True
        t_attn_shared = attn_us + shared_ffn_us
        t_routed = fmoe_s1_us + fmoe_s2_us
        exposed_disp = max(0.0, disp_us * 0.5 - t_attn_shared * 0.5) + disp_us * 0.25
        exposed_comb = max(0.0, comb_us * 0.5 - t_routed * 0.5) + comb_us * 0.25
        comm_us += min(raw_comm_us, exposed_disp + exposed_comb)
    else:
        comm_us += raw_comm_us"""
    src = _sub_exact(
        src,
        old_comm_block,
        lambda m: "\n".join(m.group("ind") + ln for ln in new_comm_block.splitlines()),
        1,
        "L4-P0-3j 3D hybrid comm & tbo_active in _sim_layer_mixed",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)"active_exp_local": active_exp_local,\r?\n'
        r'[ \t]*\}',
        r'\g<ind>"active_exp_local": active_exp_local,\n'
        r'\g<ind>"tbo_active": tbo_active,\n'
        r'\g<ind>}',
        1,
        "L4-P0-3k return tbo_active in _sim_layer_mixed",
    )

    # [L4-P0-3l] Per-rank HIP Graph bucketing, graph_pieces_per_layer, dp_sync_us & 3D vocab sharding in eval_step()
    old_eval_step_top = (
        r'(?P<ind>[ \t]*)raw_tokens = dec_seqs \* dec_q_len \+ pf_tokens\r?\n'
        r'\r?\n'
        r'[ \t]*# Determine HIP Graph mode & bucket padding\r?\n'
        r'[ \t]*cfg_gmode = p\.get\("hip_graph_mode", "full_decode_only"\)\r?\n'
        r'[ \t]*graph_mode = "eager"\r?\n'
        r'[ \t]*padded_tokens = raw_tokens\r?\n'
        r'[ \t]*if cfg_gmode != "none":\r?\n'
        r'[ \t]*if is_pure_decode:\r?\n'
        r'[ \t]*pb = pad_to_hip_graph_bucket\(raw_tokens, p\.get\("hip_graph_buckets", \[\]\)\)\r?\n'
        r'[ \t]*if pb is not None:\r?\n'
        r'[ \t]*graph_mode = "full_graph" if cfg_gmode in \("full_decode_only", "full_and_piecewise"\) else "piecewise"\r?\n'
        r'[ \t]*padded_tokens = pb\r?\n'
        r'[ \t]*elif is_mixed and cfg_gmode in \("piecewise", "full_and_piecewise"\):\r?\n'
        r'[ \t]*graph_mode = "piecewise"\r?\n'
        r'[ \t]*padded_tokens = raw_tokens'
    )
    new_eval_step_top = r"""raw_tokens = dec_seqs * dec_q_len + pf_tokens
raw_tokens_rank = (dec_bs_local * dec_q_len + pf_tok_max_rank) if self.dp_size > 1 else raw_tokens

# Determine per-GPU HIP Graph mode & bucket padding (graph capture is per GPU / per DP rank!)
cfg_gmode = str(p.get("hip_graph_mode", "full_decode_only") or "none").lower()
no_graph_pad = bool(p.get("disable_cuda_graph_padding", False))
graph_mode = "eager"
padded_tokens = raw_tokens
if cfg_gmode not in ("none", "eager", ""):
    if is_pure_decode:
        buckets = p.get("hip_graph_buckets", [])
        if no_graph_pad:
            pb_rank = raw_tokens_rank if (not buckets or raw_tokens_rank in buckets) else None
        else:
            pb_rank = pad_to_hip_graph_bucket(raw_tokens_rank, buckets)
        if pb_rank is not None:
            graph_mode = "full_graph" if cfg_gmode in ("full_decode_only", "full_and_piecewise") else "piecewise"
            if self.dp_size > 1:
                pad_ratio = pb_rank / float(max(1, raw_tokens_rank))
                padded_tokens = max(raw_tokens, int(math.ceil(raw_tokens * pad_ratio)))
            else:
                padded_tokens = pb_rank
    elif is_mixed and cfg_gmode in ("piecewise", "full_and_piecewise"):
        graph_mode = "piecewise"
        padded_tokens = raw_tokens"""
    src = _sub_exact(
        src,
        old_eval_step_top,
        lambda m: "\n".join(m.group("ind") + ln for ln in new_eval_step_top.splitlines()),
        1,
        "L4-P0-3l per-rank HIP Graph bucketing in eval_step",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)dec_bs_local = dec_seqs if self\.is_tp else \(dec_seqs_max_rank if dec_seqs_max_rank > 0 else dec_seqs\)',
        r'\g<ind>dec_bs_local = dec_seqs if self.dp_size <= 1 else (dec_seqs_max_rank if dec_seqs_max_rank > 0 else max(1, int(math.ceil(dec_seqs / float(self.dp_size)))) if dec_seqs > 0 else 0)',
        1,
        "L4-P0-3m 3D dec_bs_local in eval_step",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)lm_tok_rank = lm_tokens if self\.is_tp else max\(1, q_dec_max \* dec_q_len \+ \(1 if q_pf_rank > 0 else 0\)\)\r?\n'
        r'[ \t]*vocab_local = m\["vocab"\] // \(self\.active_gpus if self\.is_tp else 1\)',
        r'\g<ind>lm_tok_rank = lm_tokens if self.dp_size <= 1 else max(1, q_dec_max * dec_q_len + (1 if q_pf_rank > 0 else 0))\n'
        r'\g<ind>vocab_local = max(1, m["vocab"] // self.attn_tp)',
        1,
        "L4-P0-3n 3D lm_tok_rank & vocab_local",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)elif graph_mode == "piecewise":\r?\n'
        r'[ \t]*per_k_us = p\.get\("host_piecewise_us_per_kernel", 1\.8\)',
        r'\g<ind>elif graph_mode == "piecewise":\n'
        r'\g<ind>    pieces_mult = max(1.0, float(p.get("graph_pieces_per_layer", 2)) / 2.0)\n'
        r'\g<ind>    per_k_us = p.get("host_piecewise_us_per_kernel", 1.8) * pieces_mult',
        1,
        "L4-P0-3o graph_pieces_per_layer in piecewise dispatch",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)seqs_rank = \(q_dec \* draft_tok_per_seq\) if self\.is_tp else max\(1, q_dec_max \* draft_tok_per_seq\)',
        r'\g<ind>seqs_rank = (q_dec * draft_tok_per_seq) if self.dp_size <= 1 else max(1, q_dec_max * draft_tok_per_seq)',
        1,
        "L4-P0-3p 3D seqs_rank in MTP draft",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)gpu_us = tot_proj \+ tot_attn \+ tot_ffn \+ tot_glue \+ tot_comm \+ dispatch_us \+ mtp_draft_us\r?\n'
        r'\r?\n'
        r'[ \t]*# Host CPU scheduler/input preparation overhead & Overlap Scheduler\r?\n'
        r'[ \t]*num_active_seqs = dec_seqs \+ \(1 if pf_tokens > 0 else 0\)\r?\n'
        r'[ \t]*host_prep_us = p\["host_prep_base_us"\] \+ p\["host_prep_per_seq_us"\] \* num_active_seqs\r?\n'
        r'[ \t]*if is_mixed or pf_tokens > 0:\r?\n'
        r'[ \t]*host_prep_us \+= 180\.0\r?\n'
        r'[ \t]*host_sync_us = p\["host_sync_us"\]',
        r'\g<ind># DP-Attention cross-rank metadata synchronization (all-gather batch phase/token counts)\n'
        r'\g<ind>dp_sync_mode = str(p.get("dp_attn_sync_mode", "mode_align") or "mode_align").lower()\n'
        r'\g<ind>dp_sync_us = 0.0\n'
        r'\g<ind>if self.dp_size > 1 and dp_sync_mode != "independent":\n'
        r'\g<ind>    dp_sync_us = 18.0 if dp_sync_mode == "mode_align" else 12.0\n'
        r'\g<ind>gpu_us = tot_proj + tot_attn + tot_ffn + tot_glue + tot_comm + dispatch_us + mtp_draft_us + dp_sync_us\n\n'
        r'\g<ind># Host CPU scheduler/input preparation overhead (per-DP-rank worker!) & Overlap Scheduler\n'
        r'\g<ind>num_active_seqs_rank = (dec_bs_local if self.dp_size > 1 else dec_seqs) + (1 if (pf_tok_max_rank if self.dp_size > 1 else pf_tokens) > 0 else 0)\n'
        r'\g<ind>host_prep_us = p["host_prep_base_us"] + p["host_prep_per_seq_us"] * num_active_seqs_rank\n'
        r'\g<ind>if is_mixed or pf_tokens > 0:\n'
        r'\g<ind>    host_prep_us += 180.0\n'
        r'\g<ind>host_sync_us = p["host_sync_us"] + (dp_sync_us * 0.5 if self.dp_size > 1 else 0.0)',
        1,
        "L4-P0-3q dp_sync_us & per-rank host_prep_us",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)"active_exp_local": m_layer\["active_exp_local"\],\r?\n'
        r'[ \t]*\}',
        r'\g<ind>"active_exp_local": m_layer["active_exp_local"],\n'
        r'\g<ind>"tbo_active": bool(m_layer.get("tbo_active", False)),\n'
        r'\g<ind>"dp_sync_ms": dp_sync_us / 1000.0,\n'
        r'\g<ind>}',
        1,
        "L4-P1-3a expose tbo_active & dp_sync_ms from eval_step",
    )
    return src


# ==============================================================================
# 3. modules/serving/src/des_engine.py  [L4-P0-1, L4-P0-2, L4-P0-4, L4-P1-1, L4-P1-3]
# ==============================================================================
NEW_DES_ENGINE_PY = r'''"""
modules/serving/src/des_engine.py — Layer 4 `cycle` mode: Event-driven Single-Node Serving DES.

Faithfully models real SGLang & vLLM V1 serving runtime mechanics:
  - Per-DP-rank independent schedulers (`chunked_prefill_size` & `max_running_requests` per rank)
  - vLLM V1 decode-first unified token budget vs SGLang prefill-first + dynamic `new_token_ratio`
  - Authentic recompute preemption (preserves already-emitted `generated_tokens`, recomputes
    `isl + generated_tokens`, no throughput double-counting, captures real ITL P99 spikes)
  - Refcounted RadixCache / Paged APC shared prefix blocks & LRU prefix eviction
  - True steady-state measurement window `[win_start_ms, win_end_ms]` (zero drain-tail bias).
"""
from __future__ import annotations

import heapq
import math
import random

from modules.framework_graph.src.adapter import (
    compute_model_hbm_budget,
    estimate_hip_graph_workspace_gb,
    estimate_spec_draft_weight_gb,
    resolve_parallel_topology,
)
from .kv_cache import DPClusterKVCache, Request


def _percentile(vals, pct):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return s[idx]


class SingleNodeServingDES:
    def __init__(self, oracle, model, gpu, profile, parallel="ep8", seed=42, hbm_budget=None, topology=None):
        self.oracle = oracle
        self.model = model
        self.gpu = gpu
        self.profile = profile
        self.topology = topology or getattr(oracle, "topology", None) or resolve_parallel_topology(
            parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model
        )
        self.parallel = self.topology["parallel"]
        self.rng = random.Random(seed)
        if hbm_budget:
            self.hbm_budget = dict(hbm_budget)
        else:
            eplb_extra = int(profile.get("eplb_num_redundant_experts", 0)) if profile.get("eplb_enabled", False) else 0
            kv_scale_ov = float(profile.get("kv_scale_overhead_ratio", 0.0) or 0.0)
            if kv_scale_ov == 0.0 and float(model.get("kv_dtype_bytes", 2.0)) <= 1.0:
                kv_scale_ov = 0.03125
            self.hbm_budget = compute_model_hbm_budget(
                model,
                gpu["name_key"],
                parallel=self.parallel,
                num_gpus=self.topology["world_size"],
                gpu_mem_util=profile.get("gpu_mem_utilization", 0.90),
                eplb_num_redundant_experts=eplb_extra,
                activation_headroom_gb=profile.get("activation_headroom_gb", 14.0),
                kv_scale_overhead_ratio=kv_scale_ov,
                spec_draft_weight_gb=estimate_spec_draft_weight_gb(model, profile, topology=self.topology),
                topology=self.topology,
                hip_graph_workspace_gb=estimate_hip_graph_workspace_gb(profile),
                framework=profile.get("framework", ""),
            )

    def _sample_mtp_accepted(self, use_mtp):
        if not use_mtp or self.oracle.mtp_k <= 0:
            return 1
        steps = max(self.oracle.mtp_k, int(self.profile.get("spec_num_steps", self.oracle.mtp_k)))
        topk = max(1, int(self.profile.get("spec_eagle_topk", 1)))
        eff_alpha = min(0.97, 1.0 - math.pow(1.0 - self.oracle.mtp_alpha, math.sqrt(topk)))
        acc = 1
        for _ in range(steps):
            if self.rng.random() < eff_alpha:
                acc += 1
            else:
                break
        return acc

    def _sample_skew(self, is_prefill_dominant):
        if is_prefill_dominant:
            raw = max(1.0, self.profile.get("skew_prefill_mean", 1.15))
        else:
            mu = self.profile.get("skew_decode_mean", 1.25)
            sd = self.profile.get("skew_decode_std", 0.15)
            raw = max(1.0, min(3.5, self.rng.gauss(mu, sd)))
        if self.profile.get("eplb_enabled", False):
            red = float(self.profile.get("eplb_skew_reduction_factor", 0.45))
            raw = 1.0 + (raw - 1.0) * max(0.1, min(1.0, red))
        return raw

    def _select_dp_rank(self, req, dp_ranks, running, waiting, rr_counter):
        if dp_ranks <= 1:
            return 0
        lb = self.profile.get("dp_lb_policy", "round_robin")
        if lb == "round_robin":
            return rr_counter % dp_ranks

        req_counts = [0] * dp_ranks
        tok_loads = [0] * dp_ranks
        for r in running:
            req_counts[r.dp_rank] += 1
            tok_loads[r.dp_rank] += r.current_kv_len + r.remaining_prefill
        for r in waiting:
            req_counts[r.dp_rank] += 1
            tok_loads[r.dp_rank] += r.remaining_prefill

        if lb == "shortest_queue":
            return min(range(dp_ranks), key=lambda d: (req_counts[d], tok_loads[d]))
        if lb == "minimum_tokens":
            return min(range(dp_ranks), key=lambda d: (tok_loads[d], req_counts[d]))
        if lb == "cache_aware":
            aff = req.prefix_group % dp_ranks
            min_q = min(req_counts)
            if req.prefix_hit_tokens > 0 and req_counts[aff] <= max(min_q + 2, int(min_q * 1.5)):
                return aff
            return min(range(dp_ranks), key=lambda d: (req_counts[d], tok_loads[d]))
        return rr_counter % dp_ranks

    @staticmethod
    def _preempt_request(req, kv_cluster, running, waiting):
        """
        Authentic SGLang / vLLM recompute preemption:
          - Frees held KV blocks & decrements shared prefix refcount.
          - Preserves already-streamed `generated_tokens` and `first_token_ms`.
          - Sets `recompute_target_tokens = isl + generated_tokens` and rewinds `prefilled_tokens`
            to cached prefix (or 0 if prefix was evicted) so the next admission faithfully pays
            KV recompute compute without discarding or double-counting emitted output tokens.
        """
        kv_cluster.release_request(req)
        kv_cluster.record_preemption(req)
        req.preempt_count += 1
        req.recompute_target_tokens = req.isl + req.generated_tokens
        pool = kv_cluster.pool(req.dp_rank)
        kept_prefix = req.prefix_hit_tokens if (req.prefix_hit_tokens > 0 and pool.has_cached_prefix(req.prefix_group)) else 0
        req.prefilled_tokens = min(kept_prefix, req.recompute_target_tokens)
        if req in running:
            running.remove(req)
        waiting.insert(0, req)

    def run(self, mode="closed-loop", concurrency=16, qps=2.0, num_requests=48,
            isl=8192, osl=1024, prefix_hit_rate=0.0, warmup_reqs=None, workload_dist="inferencex"):
        """
        Run single-node serving DES and return detailed framework-level metrics.
        """
        dp_ranks = max(1, int(self.hbm_budget["dp_ranks"]))
        block_size = max(1, int(self.profile.get("kv_block_size", 1)))
        prefix_cache_enabled = bool(self.profile.get("prefix_cache_enabled", True))
        kv_cluster = DPClusterKVCache(
            dp_ranks=dp_ranks,
            max_tokens_per_rank=self.hbm_budget["max_tokens_per_gpu"],
            block_size=block_size,
            high_watermark=self.profile.get("kv_high_watermark", 0.95),
            enable_prefix_sharing=prefix_cache_enabled,
        )
        chunk_budget = max(64, int(self.profile.get("chunked_prefill_size", 4096)))
        max_prefill_tokens = int(self.profile.get("max_prefill_tokens", max(chunk_budget, 16384)))
        long_pf_thresh = int(self.profile.get("long_prefill_token_threshold", 0) or 0)
        max_running_per_rank = max(1, int(self.profile.get("max_running_requests", 256)))
        policy = self.profile.get("scheduler_policy", "prefill_prioritized_chunked")
        queue_policy = self.profile.get("queue_policy", "lpm")
        enable_mixed_chunk = bool(self.profile.get("enable_mixed_chunk", policy == "unified_chunked"))
        dp_sync_mode = str(self.profile.get("dp_attn_sync_mode", "mode_align") or "mode_align").lower()
        preemption_mode = self.profile.get("preemption_mode", "recompute_lifo")
        retract_fraction = float(self.profile.get("retract_fraction", 0.25))
        init_new_tok_ratio = float(self.profile.get("init_new_token_ratio", 0.70 if policy != "unified_chunked" else 1.0))
        min_new_tok_ratio = float(self.profile.get("min_new_token_ratio", 0.20))
        cur_new_tok_ratio = init_new_tok_ratio
        conservativeness = float(self.profile.get("schedule_conservativeness", 1.0))
        eplb_enabled = bool(self.profile.get("eplb_enabled", False))
        eplb_interval = max(1, int(self.profile.get("eplb_rebalance_interval", 1000)))
        eplb_overhead_ms = float(self.profile.get("eplb_rebalance_overhead_ms", 12.0))

        if warmup_reqs is None:
            warmup_reqs = (concurrency * 2) if (mode == "closed-loop" and num_requests >= concurrency * 4) else min(concurrency, num_requests // 4)
        drain_reqs = min(concurrency, num_requests // 4) if (mode == "closed-loop" and num_requests >= concurrency * 3 and warmup_reqs > 0) else 0
        steady_end_completed = max(warmup_reqs + 1, num_requests - drain_reqs)

        future_arrivals = []
        next_req_id = 0
        rr_counter = 0

        def make_req(arr_ms):
            nonlocal next_req_id
            rid = next_req_id
            next_req_id += 1
            if workload_dist == "inferencex":
                r_isl = max(64, int(isl * self.rng.uniform(0.80, 1.00)))
                r_osl = max(1, int(round(osl * self.rng.uniform(0.80, 1.00))))
            else:
                r_isl = max(64, int(isl * self.rng.uniform(0.92, 1.08)))
                r_osl = max(1, int(round(osl * self.rng.uniform(0.90, 1.10))))
            if prefix_cache_enabled and prefix_hit_rate > 0.0:
                raw_hit = int(r_isl * max(0.0, min(0.95, prefix_hit_rate)))
                hit_tok = (raw_hit // block_size) * block_size
            else:
                hit_tok = 0
            # Group concurrent requests into shared prefix buckets (up to 4 system prompts per rank)
            n_prompt_groups = max(1, dp_ranks * 2)
            return Request(
                req_id=rid, arrival_ms=arr_ms, isl=r_isl, osl=r_osl,
                prefix_hit_tokens=hit_tok, prefilled_tokens=hit_tok,
                recompute_target_tokens=r_isl,
                prefix_group=(rid % n_prompt_groups),
            )

        waiting = []
        running = []
        completed = []

        if mode == "closed-loop":
            for i in range(min(concurrency, num_requests)):
                req = make_req(i * 15.0)
                heapq.heappush(future_arrivals, (req.arrival_ms, req.req_id, req))
            total_to_spawn = num_requests
        else:
            t_arr = 0.0
            for _ in range(num_requests):
                t_arr += self.rng.expovariate(max(1e-4, qps)) * 1000.0
                req = make_req(t_arr)
                heapq.heappush(future_arrivals, (req.arrival_ms, req.req_id, req))
            total_to_spawn = num_requests

        t_now = 0.0
        steps = 0
        graph_steps = 0
        piecewise_steps = 0
        mixed_steps = 0
        host_bound_steps = 0
        spec_disabled_steps = 0
        tbo_active_steps = 0
        eplb_rebalances = 0
        dp_imbalance_sum = 0.0
        total_step_gpu_ms = 0.0
        total_step_comm_ms = 0.0
        total_dp_sync_ms = 0.0
        active_exp_sum = 0.0

        # True steady-state measurement window [win_start_ms, win_end_ms]
        win_start_ms = 0.0 if warmup_reqs <= 0 else None
        win_end_ms = None
        win_out_tokens = 0
        win_in_tokens = 0
        win_completed = []
        steady_conc_time_sum = 0.0
        steady_time_sum = 0.0
        total_recomputed_tokens = 0

        extra_spec_slots_base = max(1, 1 + self.oracle.mtp_k, int(self.profile.get("spec_num_draft_tokens", 1 + self.oracle.mtp_k)))
        extra_spec_slots_base += int(self.profile.get("spec_extra_kv_slots", 0))

        while len(completed) < num_requests:
            # 1. Admit newly arrived requests up to t_now and assign DP rank via dp_lb_policy
            while future_arrivals and future_arrivals[0][0] <= t_now:
                _, _, req = heapq.heappop(future_arrivals)
                req.dp_rank = self._select_dp_rank(req, dp_ranks, running, waiting, rr_counter)
                rr_counter += 1
                waiting.append(req)

            if not waiting and not running:
                if future_arrivals:
                    t_now = future_arrivals[0][0]
                    continue
                else:
                    break

            # Open steady-state measurement window once warmup completions have settled
            if win_start_ms is None and len(completed) >= warmup_reqs:
                win_start_ms = t_now

            # Order waiting queue (LPM vs FCFS; preempted requests keep priority at front)
            if queue_policy == "lpm" and len(waiting) > 1:
                waiting.sort(key=lambda r: (0 if r.preempt_count > 0 else 1, -r.prefix_hit_tokens, r.arrival_ms))

            # 2. Per-DP-Rank Scheduling (authentic independent per-rank schedulers!)
            rank_running_cnt = [0] * dp_ranks
            rank_decode_reqs = [[] for _ in range(dp_ranks)]
            rank_prefill_reqs = [[] for _ in range(dp_ranks)]
            for r in running:
                rank_running_cnt[r.dp_rank] += 1
                if r.is_prefill_done:
                    rank_decode_reqs[r.dp_rank].append(r)
                else:
                    rank_prefill_reqs[r.dp_rank].append(r)

            per_rank_budget = [min(chunk_budget, max_prefill_tokens) for _ in range(dp_ranks)]
            rank_active_decodes = [[] for _ in range(dp_ranks)]
            rank_scheduled_prefills = [[] for _ in range(dp_ranks)]
            any_retract_this_step = False

            if policy == "unified_chunked":
                # --- vLLM V1 Unified Chunked Scheduler: DECODE-FIRST protects ITL ---
                for d in range(dp_ranks):
                    for req in list(rank_decode_reqs[d]):
                        if per_rank_budget[d] <= 0:
                            break
                        if kv_cluster.ensure_request_blocks(req, req.current_kv_len + extra_spec_slots_base):
                            rank_active_decodes[d].append(req)
                            per_rank_budget[d] = max(0, per_rank_budget[d] - 1)
                        else:
                            self._preempt_request(req, kv_cluster, running, waiting)
                            rank_running_cnt[d] = max(0, rank_running_cnt[d] - 1)
                            any_retract_this_step = True

                    # Running chunked prefills get next slice of remaining budget
                    for req in list(rank_prefill_reqs[d]):
                        if per_rank_budget[d] <= 0:
                            break
                        chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            chunk = min(chunk, long_pf_thresh)
                        if kv_cluster.ensure_request_blocks(req, req.prefilled_tokens + chunk):
                            rank_scheduled_prefills[d].append((req, chunk))
                            per_rank_budget[d] -= chunk
                        else:
                            self._preempt_request(req, kv_cluster, running, waiting)
                            rank_running_cnt[d] = max(0, rank_running_cnt[d] - 1)
                            any_retract_this_step = True

                # Admit waiting requests per rank with leftover token budget
                still_waiting = []
                for req in waiting:
                    d = req.dp_rank
                    if rank_running_cnt[d] < max_running_per_rank and per_rank_budget[d] > 0:
                        first_chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            first_chunk = min(first_chunk, long_pf_thresh)
                        target_kv = req.prefilled_tokens + first_chunk
                        if (
                            kv_cluster.can_admit(d, req, target_kv, conservativeness, cur_new_tok_ratio)
                            and kv_cluster.ensure_request_blocks(req, target_kv)
                        ):
                            running.append(req)
                            rank_running_cnt[d] += 1
                            rank_scheduled_prefills[d].append((req, first_chunk))
                            per_rank_budget[d] -= first_chunk
                            continue
                    still_waiting.append(req)
                waiting = still_waiting
            else:
                # --- SGLang Prefill-Prioritized Scheduler: PREFILL-FIRST protects TTFT ---
                still_waiting = []
                for req in waiting:
                    d = req.dp_rank
                    if rank_running_cnt[d] < max_running_per_rank and per_rank_budget[d] > 0:
                        first_chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            first_chunk = min(first_chunk, long_pf_thresh)
                        target_kv = req.prefilled_tokens + first_chunk
                        if (
                            kv_cluster.can_admit(d, req, target_kv, conservativeness, cur_new_tok_ratio)
                            and kv_cluster.ensure_request_blocks(req, target_kv)
                        ):
                            running.append(req)
                            rank_running_cnt[d] += 1
                            rank_scheduled_prefills[d].append((req, first_chunk))
                            per_rank_budget[d] -= first_chunk
                            continue
                    still_waiting.append(req)
                waiting = still_waiting

                for d in range(dp_ranks):
                    already_ids = {r.req_id for r, _ in rank_scheduled_prefills[d]}
                    for req in rank_prefill_reqs[d]:
                        if req.req_id in already_ids or per_rank_budget[d] <= 0:
                            continue
                        chunk = min(req.remaining_prefill, per_rank_budget[d])
                        if long_pf_thresh > 0 and req.remaining_prefill > long_pf_thresh:
                            chunk = min(chunk, long_pf_thresh)
                        if kv_cluster.ensure_request_blocks(req, req.prefilled_tokens + chunk):
                            rank_scheduled_prefills[d].append((req, chunk))
                            per_rank_budget[d] -= chunk

                any_pf_cluster = any(len(rank_scheduled_prefills[d]) > 0 for d in range(dp_ranks))
                for d in range(dp_ranks):
                    rank_has_pf = len(rank_scheduled_prefills[d]) > 0
                    # SGLang DP-Attention `mode_align`: if any rank runs prefill and mixed-chunk is off,
                    # all ranks align on the prefill step so pure-decode steps remain 100% Full HIP Graph.
                    if enable_mixed_chunk:
                        run_dec_d = True
                    elif dp_sync_mode == "mode_align":
                        run_dec_d = not any_pf_cluster
                    else:
                        run_dec_d = not rank_has_pf
                    if not run_dec_d:
                        continue

                    retracted_rank = False
                    for req in list(rank_decode_reqs[d]):
                        if retracted_rank:
                            break
                        if kv_cluster.ensure_request_blocks(req, req.current_kv_len + extra_spec_slots_base):
                            rank_active_decodes[d].append(req)
                        else:
                            any_retract_this_step = True
                            if preemption_mode == "retract_batch":
                                rank_decs = [r for r in rank_decode_reqs[d] if r in running]
                                n_retract = max(1, int(math.ceil(len(rank_decs) * retract_fraction)))
                                victims = rank_decs[-n_retract:]
                                for v in victims:
                                    if v in rank_active_decodes[d]:
                                        rank_active_decodes[d].remove(v)
                                    self._preempt_request(v, kv_cluster, running, waiting)
                                retracted_rank = True
                            else:
                                self._preempt_request(req, kv_cluster, running, waiting)

            # SGLang dynamic `new_token_ratio` control: decay when healthy, snap up on retraction
            if any_retract_this_step:
                cur_new_tok_ratio = min(1.0, max(init_new_tok_ratio, cur_new_tok_ratio + 0.15))
            else:
                cur_new_tok_ratio = max(min_new_tok_ratio, cur_new_tok_ratio - 0.005)

            scheduled_prefills = [item for d in range(dp_ranks) for item in rank_scheduled_prefills[d]]
            active_decodes = [r for d in range(dp_ranks) for r in rank_active_decodes[d]]
            pf_tokens_step = sum(ch for _, ch in scheduled_prefills)
            dec_seqs_step = len(active_decodes)

            rank_pf = [sum(ch for _, ch in rank_scheduled_prefills[d]) for d in range(dp_ranks)]
            pf_tok_max_rank = max(rank_pf) if scheduled_prefills else 0
            rank_dec = [len(rank_active_decodes[d]) for d in range(dp_ranks)]
            dec_seqs_max_rank = max(rank_dec) if active_decodes else 0

            if pf_tokens_step == 0 and dec_seqs_step == 0:
                if running:
                    victim = running.pop()
                    self._preempt_request(victim, kv_cluster, running, waiting)
                continue

            if dp_ranks > 1:
                rank_tot = [rank_pf[d] + rank_dec[d] for d in range(dp_ranks)]
                avg_r = sum(rank_tot) / float(dp_ranks)
                if avg_r > 0:
                    dp_imbalance_sum += max(rank_tot) / avg_r

            avg_dec_kv = (
                sum(r.current_kv_len for r in active_decodes) / float(dec_seqs_step)
                if dec_seqs_step > 0 else 0.0
            )
            avg_pf_kv = (
                sum(r.prefilled_tokens + ch for r, ch in scheduled_prefills) / float(len(scheduled_prefills))
                if scheduled_prefills else 0.0
            )

            skew = self._sample_skew(is_prefill_dominant=(pf_tokens_step > dec_seqs_step * 4))
            step_info = self.oracle.eval_step(
                dec_seqs=dec_seqs_step,
                dec_seqs_max_rank=dec_seqs_max_rank,
                pf_tokens=pf_tokens_step,
                pf_tok_max_rank=pf_tok_max_rank,
                avg_dec_kv=avg_dec_kv,
                avg_pf_kv=avg_pf_kv,
                skew_factor=skew,
            )

            dt_ms = step_info["step_ms"]
            if eplb_enabled and steps > 0 and (steps % eplb_interval == 0):
                dt_ms += eplb_overhead_ms
                eplb_rebalances += 1

            t_now += dt_ms
            in_steady_window = (win_start_ms is not None and win_end_ms is None)
            if in_steady_window:
                steady_conc_time_sum += len(running) * dt_ms
                steady_time_sum += dt_ms
            steps += 1
            total_step_gpu_ms += step_info["gpu_ms"]
            total_step_comm_ms += step_info["comm_ms"]
            total_dp_sync_ms += step_info.get("dp_sync_ms", 0.0)
            active_exp_sum += step_info["active_exp_local"]
            if step_info["graph_mode"] == "full_graph":
                graph_steps += 1
            elif step_info["graph_mode"] == "piecewise":
                piecewise_steps += 1
            if dec_seqs_step > 0 and pf_tokens_step > 0:
                mixed_steps += 1
            if step_info["host_bound"]:
                host_bound_steps += 1
            if step_info.get("spec_disabled_by_bs"):
                spec_disabled_steps += 1
            if step_info.get("tbo_active"):
                tbo_active_steps += 1

            # 3. Advance prefill / recompute requests
            for req, ch in scheduled_prefills:
                is_recompute = req.input_counted
                req.prefilled_tokens += ch
                if is_recompute:
                    req.recomputed_tokens += ch
                    total_recomputed_tokens += ch
                if req.is_prefill_done:
                    if not req.input_counted:
                        # First-time prefill completion: emits token #1 & records TTFT
                        req.input_counted = True
                        req.generated_tokens = 1
                        if req.first_token_ms < 0:
                            req.first_token_ms = t_now
                        req.last_token_ms = t_now
                        if in_steady_window:
                            win_in_tokens += req.isl
                            win_out_tokens += 1
                    else:
                        # Recompute finished: resume decode from existing generated_tokens!
                        # Do NOT touch last_token_ms so the next emitted token reflects the real preemption ITL spike.
                        pass

            # 4. Advance decode requests (with stochastic MTP/EAGLE acceptance)
            finished_this_step = []
            for req in active_decodes:
                acc = self._sample_mtp_accepted(step_info["use_mtp"])
                rem = req.osl - req.generated_tokens
                emit = min(acc, rem)
                if emit > 0 and req.last_token_ms >= 0:
                    per_tok_itl = (t_now - req.last_token_ms) / float(emit)
                    for _ in range(emit):
                        req.itl_samples_ms.append(per_tok_itl)
                req.generated_tokens += emit
                req.last_token_ms = t_now
                if in_steady_window:
                    win_out_tokens += emit
                if req.generated_tokens >= req.osl:
                    finished_this_step.append(req)

            for req, _ in scheduled_prefills:
                if req.is_prefill_done and req.generated_tokens >= req.osl and req not in finished_this_step:
                    finished_this_step.append(req)

            # 5. Retire completed requests & spawn replacements in closed-loop mode
            for req in finished_this_step:
                req.finish_ms = t_now
                kv_cluster.release_request(req)
                if req in running:
                    running.remove(req)
                completed.append(req)
                if in_steady_window:
                    win_completed.append(req)
                if mode == "closed-loop" and next_req_id < total_to_spawn:
                    new_req = make_req(t_now)
                    new_req.dp_rank = self._select_dp_rank(new_req, dp_ranks, running, waiting, rr_counter)
                    rr_counter += 1
                    waiting.append(new_req)
                # Close steady-state window before drain tail begins (when warmup > 0)
                if (
                    win_start_ms is not None
                    and win_end_ms is None
                    and warmup_reqs > 0
                    and (
                        len(completed) >= steady_end_completed
                        or (mode == "closed-loop" and next_req_id >= total_to_spawn and t_now > win_start_ms)
                    )
                ):
                    win_end_ms = t_now

        # Finalize true steady-state window metrics
        if win_start_ms is None:
            win_start_ms = 0.0
        if win_end_ms is None:
            win_end_ms = t_now

        meas = win_completed if win_completed else [r for r in completed if r.req_id >= warmup_reqs]
        if not meas:
            meas = completed

        ttfts = [r.first_token_ms - r.arrival_ms for r in meas if r.first_token_ms >= 0]
        all_itls = [x for r in meas for x in r.itl_samples_ms]
        e2es = [r.finish_ms - r.arrival_ms for r in meas if r.finish_ms >= 0]

        mean_itl = (sum(all_itls) / len(all_itls)) if all_itls else 0.0
        interactivity = (1000.0 / mean_itl) if mean_itl > 0 else 0.0

        wall_s = max(1e-6, (win_end_ms - win_start_ms) / 1000.0)
        eff_conc = steady_conc_time_sum / max(1e-6, steady_time_sum)
        ngpu = max(1, int(self.topology["world_size"]))

        # When warmup==0 and win_in_tokens was 0 (degenerate tiny run), fall back to completed totals
        if win_out_tokens == 0 and meas:
            win_out_tokens = sum(r.generated_tokens for r in meas)
            win_in_tokens = sum(r.isl for r in meas)

        out_tok_s_gpu = (win_out_tokens / wall_s) / float(ngpu)
        tot_tok_s_gpu = ((win_in_tokens + win_out_tokens) / wall_s) / float(ngpu)
        goodput_req_s = len(meas) / wall_s

        return {
            "framework": self.profile["framework"],
            "concurrency": concurrency,
            "eff_concurrency": round(eff_conc, 3),
            "measured_reqs": len(meas),
            "steps": steps,
            "ttft_p50_ms": _percentile(ttfts, 50),
            "ttft_p90_ms": _percentile(ttfts, 90),
            "ttft_p99_ms": _percentile(ttfts, 99),
            "itl_mean_ms": mean_itl,
            "itl_p50_ms": _percentile(all_itls, 50),
            "itl_p99_ms": _percentile(all_itls, 99),
            "e2e_p50_s": _percentile(e2es, 50) / 1000.0,
            "e2e_p99_s": _percentile(e2es, 99) / 1000.0,
            "goodput_req_s": round(goodput_req_s, 3),
            "interactivity": interactivity,
            "out_tok_s_gpu": out_tok_s_gpu,
            "tot_tok_s_gpu": tot_tok_s_gpu,
            "graph_hit_pct": 100.0 * graph_steps / max(1, steps),
            "piecewise_pct": 100.0 * piecewise_steps / max(1, steps),
            "mixed_step_pct": 100.0 * mixed_steps / max(1, steps),
            "host_bound_pct": 100.0 * host_bound_steps / max(1, steps),
            "spec_disabled_pct": 100.0 * spec_disabled_steps / max(1, steps),
            "tbo_active_pct": 100.0 * tbo_active_steps / max(1, steps),
            "preemptions": kv_cluster.preemptions,
            "recomputed_tokens": total_recomputed_tokens,
            "kv_evictions": kv_cluster.evictions,
            "prefix_shared_blocks_peak": kv_cluster.peak_shared_blocks,
            "new_token_ratio_final": round(cur_new_tok_ratio, 3),
            "peak_kv_pct": 100.0 * kv_cluster.peak_utilization,
            "avg_peak_kv_pct": 100.0 * kv_cluster.avg_peak_utilization,
            "dp_imbalance_ratio": (dp_imbalance_sum / max(1, steps)) if dp_ranks > 1 else 1.0,
            "dp_sync_ms": round(total_dp_sync_ms, 3),
            "eplb_rebalances": eplb_rebalances,
            "avg_active_exp": active_exp_sum / max(1, steps),
            "avg_comm_share_pct": 100.0 * total_step_comm_ms / max(1e-6, total_step_gpu_ms),
            "hbm_budget": self.hbm_budget,
        }
'''


def patch_des_engine(src: str) -> str:
    assert "class SingleNodeServingDES" in src
    return NEW_DES_ENGINE_PY


# ==============================================================================
# 4. modules/serving/src/fast_engine.py  [L4-P0-2, L4-P0-4, L4-P1-1, L4-P1-2, L4-P1-3]
# ==============================================================================
NEW_FAST_ENGINE_PY = r'''"""
modules/serving/src/fast_engine.py — Layer 4 `fast` mode: Steady-State Analytical Serving Model.

Measurement-aligned mean-field serving engine aligned with real SGLang / vLLM V1 mechanics:
  - Evaluates only 2-3 representative steps via `HeteroSimStepOracle`
  - Inherits Layer 3 framework-aware `hbm_budget` and 3D `topology`
  - Accounts for per-DP-rank `max_running_requests`, parallel DP-rank prefill duty cycle,
    shared prefix KV deduplication, QuickReduce/MoRI/TBO/DBO, HIP Graph bucketing, and
    real multi-iteration Little's Law fixed point for open-loop arrivals.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

from modules.framework_graph.src.adapter import (
    compute_model_hbm_budget,
    estimate_hip_graph_workspace_gb,
    estimate_spec_draft_weight_gb,
    resolve_parallel_topology,
)


class SteadyStateServingModel:
    """Layer 4 fast-mode serving simulator (analytical steady-state + optional empirical calibration)."""

    serving_mode = "fast"

    def __init__(
        self,
        oracle,
        model: Dict[str, Any],
        gpu: Dict[str, Any],
        profile: Dict[str, Any],
        parallel: str = "ep8",
        seed: int = 42,
        cal_overrides: Optional[Dict[str, float]] = None,
        hbm_budget: Optional[Dict[str, Any]] = None,
        topology: Optional[Dict[str, Any]] = None,
    ):
        self.oracle = oracle
        self.model = model
        self.gpu = gpu
        self.profile = profile
        self.topology = topology or getattr(oracle, "topology", None) or resolve_parallel_topology(
            parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model
        )
        self.parallel = self.topology["parallel"]
        self.seed = seed
        self.cal = {
            "itl_scale": 1.0,
            "ttft_scale": 1.0,
            "throughput_scale": 1.0,
            "dp_straggler_extra": 0.12,
        }
        prof_cal = profile.get("serving_fast_cal", {})
        if isinstance(prof_cal, dict):
            for k, v in prof_cal.items():
                if k in self.cal:
                    self.cal[k] = float(v)
        if cal_overrides:
            for k, v in cal_overrides.items():
                if k in self.cal:
                    self.cal[k] = float(v)

        if hbm_budget:
            self.hbm_budget = dict(hbm_budget)
        else:
            eplb_extra = (
                int(profile.get("eplb_num_redundant_experts", 0))
                if profile.get("eplb_enabled", False)
                else 0
            )
            kv_scale_ov = float(profile.get("kv_scale_overhead_ratio", 0.0) or 0.0)
            if kv_scale_ov == 0.0 and float(model.get("kv_dtype_bytes", 2.0)) <= 1.0:
                kv_scale_ov = 0.03125
            self.hbm_budget = compute_model_hbm_budget(
                model,
                gpu["name_key"],
                parallel=self.parallel,
                num_gpus=self.topology["world_size"],
                gpu_mem_util=profile.get("gpu_mem_utilization", 0.90),
                eplb_num_redundant_experts=eplb_extra,
                activation_headroom_gb=profile.get("activation_headroom_gb", 14.0),
                kv_scale_overhead_ratio=kv_scale_ov,
                spec_draft_weight_gb=estimate_spec_draft_weight_gb(model, profile, topology=self.topology),
                topology=self.topology,
                hip_graph_workspace_gb=estimate_hip_graph_workspace_gb(profile),
                framework=profile.get("framework", ""),
            )

    def _effective_skew(self, is_prefill: bool) -> float:
        raw = float(
            self.profile.get("skew_prefill_mean", 1.15)
            if is_prefill
            else self.profile.get("skew_decode_mean", 1.25)
        )
        if self.profile.get("eplb_enabled", False):
            red = float(self.profile.get("eplb_skew_reduction_factor", 0.45))
            raw = 1.0 + (raw - 1.0) * max(0.1, min(1.0, red))
        return max(1.0, raw)

    def _expected_mtp_accepted(self, use_mtp: bool) -> float:
        if not use_mtp or self.oracle.mtp_k <= 0:
            return 1.0
        steps = max(self.oracle.mtp_k, int(self.profile.get("spec_num_steps", self.oracle.mtp_k)))
        topk = max(1, int(self.profile.get("spec_eagle_topk", 1)))
        eff_alpha = min(0.97, 1.0 - math.pow(1.0 - self.oracle.mtp_alpha, math.sqrt(topk)))
        if eff_alpha >= 0.9999:
            return float(steps + 1)
        return (1.0 - math.pow(eff_alpha, steps + 1)) / (1.0 - eff_alpha)

    def _eval_cohort(self, target_conc: int, isl: int, osl: int, prefix_hit_rate: float, num_requests: int) -> Dict[str, Any]:
        p = self.profile
        dp_ranks = max(1, int(self.hbm_budget["dp_ranks"]))
        ngpu = max(1, int(self.topology["world_size"]))
        block_size = max(1, int(p.get("kv_block_size", 1)))
        high_wm = float(p.get("kv_high_watermark", 0.95))
        max_running_cluster = max(1, int(p.get("max_running_requests", 256))) * dp_ranks
        chunk_budget = max(64, int(p.get("chunked_prefill_size", 4096)))
        enable_mixed = bool(
            p.get("enable_mixed_chunk", p.get("scheduler_policy", "") == "unified_chunked")
        )

        # Prefix cache reduces both prefill compute AND per-request private KV memory (shared prefix!)
        prefix_hit_tokens = (
            int((int(isl * prefix_hit_rate) // block_size) * block_size)
            if p.get("prefix_cache_enabled", True) and prefix_hit_rate > 0
            else 0
        )
        eff_isl = max(1, isl - prefix_hit_tokens)
        avg_dec_kv = max(1, int(isl + 0.5 * osl))

        # Account for shared prefix deduplication (up to 2 shared prompts per DP rank)
        n_shared_prompts_per_rank = 2 if prefix_hit_tokens > 0 else 0
        shared_prefix_tok_per_rank = n_shared_prompts_per_rank * prefix_hit_tokens
        priv_avg_kv = max(1, int(math.ceil((eff_isl + 0.5 * osl) / float(block_size)) * block_size))
        priv_peak_kv = max(1, int(math.ceil((eff_isl + osl) / float(block_size)) * block_size))

        usable_kv_tok_rank = max(1, int(self.hbm_budget["max_tokens_per_gpu"] * high_wm) - shared_prefix_tok_per_rank)
        max_seqs_rank_kv = max(1, usable_kv_tok_rank // max(1, priv_avg_kv))
        max_seqs_cluster_kv = max_seqs_rank_kv * dp_ranks

        eff_conc = max(1, min(target_conc, max_running_cluster, max_seqs_cluster_kv))

        if dp_ranks > 1:
            mean_per_rank = eff_conc / float(dp_ranks)
            imbalance = 1.0 + self.cal["dp_straggler_extra"] * (1.0 / math.sqrt(max(1.0, mean_per_rank)))
            dec_seqs_max_rank = max(1, min(eff_conc, int(math.ceil(mean_per_rank * imbalance))))
            dp_imbalance_ratio = dec_seqs_max_rank / max(1e-6, mean_per_rank)
        else:
            dec_seqs_max_rank = eff_conc
            dp_imbalance_ratio = 1.0

        skew_dec = self._effective_skew(is_prefill=False)
        skew_pf = self._effective_skew(is_prefill=True)

        # 1. Representative pure Decode step
        dec_eval = self.oracle.eval_step(
            dec_seqs=eff_conc,
            dec_seqs_max_rank=dec_seqs_max_rank,
            pf_tokens=0,
            pf_tok_max_rank=0,
            avg_dec_kv=avg_dec_kv,
            avg_pf_kv=0,
            skew_factor=skew_dec,
        )
        use_mtp = bool(dec_eval["use_mtp"])
        exp_accepted = self._expected_mtp_accepted(use_mtp)

        # 2. Representative Prefill chunk step (with queueing-theoretic DP parallel prefill width)
        pf_chunk = min(eff_isl, chunk_budget)
        num_pf_chunks = max(1, int(math.ceil(eff_isl / float(pf_chunk))))
        dec_step_ms = float(dec_eval["step_ms"])
        decode_steps_per_req = max(1.0, osl / exp_accepted)

        # Probe single-rank prefill step to estimate duty cycle & concurrent DP prefill overlap
        probe_pf = self.oracle.eval_step(
            dec_seqs=(max(1, eff_conc - 1) if (enable_mixed and eff_conc > 1) else 0),
            dec_seqs_max_rank=(max(1, dec_seqs_max_rank) if (enable_mixed and eff_conc > 1) else 0),
            pf_tokens=pf_chunk,
            pf_tok_max_rank=pf_chunk,
            avg_dec_kv=(avg_dec_kv if (enable_mixed and eff_conc > 1) else 0),
            avg_pf_kv=max(1, int(prefix_hit_tokens + 0.5 * eff_isl)),
            skew_factor=skew_pf,
        )
        if dp_ranks > 1 and eff_conc > 1:
            pf_req_ms = num_pf_chunks * float(probe_pf["step_ms"])
            dec_req_ms = decode_steps_per_req * dec_step_ms
            avg_par_pf_ranks = min(float(dp_ranks), float(eff_conc), max(1.0, (eff_conc * pf_req_ms) / max(1e-6, dec_req_ms + pf_req_ms)))
        else:
            avg_par_pf_ranks = 1.0

        pf_tokens_step = max(pf_chunk, int(round(pf_chunk * avg_par_pf_ranks)))
        if avg_par_pf_ranks > 1.15:
            pf_eval = self.oracle.eval_step(
                dec_seqs=(max(0, eff_conc - int(round(avg_par_pf_ranks))) if enable_mixed else 0),
                dec_seqs_max_rank=(max(0, dec_seqs_max_rank - 1) if enable_mixed else 0),
                pf_tokens=pf_tokens_step,
                pf_tok_max_rank=pf_chunk,
                avg_dec_kv=(avg_dec_kv if enable_mixed else 0),
                avg_pf_kv=max(1, int(prefix_hit_tokens + 0.5 * eff_isl)),
                skew_factor=skew_pf,
            )
        else:
            pf_eval = probe_pf

        pf_step_ms = float(pf_eval["step_ms"])
        cohort_pf_steps = (eff_conc * num_pf_chunks) / max(1.0, avg_par_pf_ranks)
        total_pf_ms = cohort_pf_steps * pf_step_ms

        if enable_mixed and eff_conc > 1:
            mixed_steps_count = min(decode_steps_per_req, cohort_pf_steps)
            pure_dec_steps = max(0.0, decode_steps_per_req - mixed_steps_count)
            rem_pf_steps = max(0.0, cohort_pf_steps - mixed_steps_count)
            cohort_wall_ms = (
                mixed_steps_count * pf_step_ms
                + pure_dec_steps * dec_step_ms
                + rem_pf_steps * pf_step_ms
            )
            mixed_step_pct = 100.0 * mixed_steps_count / max(1.0, mixed_steps_count + pure_dec_steps + rem_pf_steps)
        else:
            cohort_wall_ms = total_pf_ms + decode_steps_per_req * dec_step_ms
            mixed_step_pct = 0.0

        kv_peak_util = min(
            1.0,
            (eff_conc * priv_peak_kv + dp_ranks * shared_prefix_tok_per_rank)
            / max(1.0, dp_ranks * self.hbm_budget["max_tokens_per_gpu"]),
        )
        est_preemptions = 0
        est_recomputed = 0
        if target_conc > max_seqs_cluster_kv:
            overload = (target_conc - max_seqs_cluster_kv) / float(max(1, max_seqs_cluster_kv))
            est_preemptions = max(1, int(round(overload * max(1, num_requests or target_conc) * 0.25)))
            est_recomputed = int(est_preemptions * (eff_isl + 0.5 * osl))
            cohort_wall_ms *= 1.0 + min(0.40, 0.12 * overload)

        cohort_wall_s = max(1e-6, cohort_wall_ms / 1000.0)
        out_tok_s_gpu = ((eff_conc * osl) / cohort_wall_s) / float(ngpu) * self.cal["throughput_scale"]
        tot_tok_s_gpu = ((eff_conc * (isl + osl)) / cohort_wall_s) / float(ngpu) * self.cal["throughput_scale"]

        base_itl_ms = dec_step_ms / exp_accepted
        mean_itl_ms = (cohort_wall_ms / max(1.0, float(osl))) * self.cal["itl_scale"]
        interactivity = (1000.0 / mean_itl_ms) if mean_itl_ms > 0 else 0.0

        queue_wait_ms = 0.0
        if target_conc > eff_conc:
            queue_wait_ms = ((target_conc - eff_conc) / float(eff_conc)) * (cohort_wall_ms * 0.5)
        ttft_p50_ms = (num_pf_chunks * pf_step_ms + queue_wait_ms) * self.cal["ttft_scale"]
        e2e_p50_s = (ttft_p50_ms + osl * mean_itl_ms) / 1000.0
        goodput_req_s = eff_conc / cohort_wall_s

        tot_gpu_ms = decode_steps_per_req * dec_eval["gpu_ms"] + cohort_pf_steps * pf_eval["gpu_ms"]
        tot_comm_ms = decode_steps_per_req * dec_eval["comm_ms"] + cohort_pf_steps * pf_eval["comm_ms"]
        tot_dp_sync_ms = decode_steps_per_req * dec_eval.get("dp_sync_ms", 0.0) + cohort_pf_steps * pf_eval.get("dp_sync_ms", 0.0)
        dec_frac = decode_steps_per_req / max(1.0, decode_steps_per_req + cohort_pf_steps)
        graph_hit_pct = 100.0 * dec_frac if dec_eval["graph_mode"] == "full_graph" else 0.0
        piecewise_pct = 100.0 * dec_frac if dec_eval["graph_mode"] == "piecewise" else 0.0
        host_bound_pct = 100.0 * dec_frac if dec_eval["host_bound"] else 0.0
        spec_disabled_pct = 100.0 if dec_eval["spec_disabled_by_bs"] else 0.0
        tbo_active_pct = 100.0 * dec_frac if dec_eval.get("tbo_active") else 0.0

        return {
            "framework": p["framework"],
            "concurrency": target_conc,
            "eff_concurrency": float(eff_conc),
            "measured_reqs": num_requests if num_requests > 0 else target_conc * 2,
            "steps": int(round(decode_steps_per_req + cohort_pf_steps)),
            "ttft_p50_ms": round(ttft_p50_ms, 3),
            "ttft_p90_ms": round(ttft_p50_ms * 1.15, 3),
            "ttft_p99_ms": round(ttft_p50_ms * 1.30, 3),
            "itl_mean_ms": round(mean_itl_ms, 3),
            "itl_p50_ms": round(base_itl_ms * self.cal["itl_scale"], 3),
            "itl_p99_ms": round(max(mean_itl_ms * 1.5, pf_step_ms * (1.5 if est_preemptions > 0 else 1.0)), 3),
            "e2e_p50_s": round(e2e_p50_s, 3),
            "e2e_p99_s": round(e2e_p50_s * 1.25, 3),
            "goodput_req_s": round(goodput_req_s, 3),
            "interactivity": round(interactivity, 3),
            "out_tok_s_gpu": round(out_tok_s_gpu, 3),
            "tot_tok_s_gpu": round(tot_tok_s_gpu, 3),
            "graph_hit_pct": round(graph_hit_pct, 2),
            "piecewise_pct": round(piecewise_pct, 2),
            "mixed_step_pct": round(mixed_step_pct, 2),
            "host_bound_pct": round(host_bound_pct, 2),
            "spec_disabled_pct": round(spec_disabled_pct, 2),
            "tbo_active_pct": round(tbo_active_pct, 2),
            "preemptions": est_preemptions,
            "recomputed_tokens": est_recomputed,
            "kv_evictions": 0,
            "prefix_shared_blocks_peak": int((dp_ranks * shared_prefix_tok_per_rank) // block_size),
            "new_token_ratio_final": float(p.get("init_new_token_ratio", 0.70)),
            "peak_kv_pct": round(100.0 * kv_peak_util, 2),
            "avg_peak_kv_pct": round(100.0 * kv_peak_util * 0.92, 2),
            "dp_imbalance_ratio": round(dp_imbalance_ratio, 3),
            "dp_sync_ms": round(tot_dp_sync_ms, 3),
            "eplb_rebalances": 0,
            "avg_active_exp": float(dec_eval.get("active_exp_local", 0.0)),
            "avg_comm_share_pct": round(100.0 * tot_comm_ms / max(1e-6, tot_gpu_ms), 2),
            "hbm_budget": self.hbm_budget,
            "serving_mode": "fast",
            "exp_mtp_accepted": round(exp_accepted, 3),
        }

    def run(
        self,
        mode: str = "closed-loop",
        concurrency: int = 16,
        qps: float = 2.0,
        num_requests: int = 48,
        isl: int = 8192,
        osl: int = 1024,
        prefix_hit_rate: float = 0.0,
        warmup_reqs: Optional[int] = None,
        workload_dist: str = "inferencex",
    ) -> Dict[str, Any]:
        if mode != "open-loop":
            return self._eval_cohort(max(1, int(concurrency)), isl, osl, prefix_hit_rate, num_requests)

        # Authentic 4-iteration Little's Law fixed-point solver for open-loop Poisson arrivals: L = lambda * W
        dp_ranks = max(1, int(self.hbm_budget["dp_ranks"]))
        max_cap = max(1, int(self.profile.get("max_running_requests", 256))) * dp_ranks
        est_conc = max(1, min(max_cap, int(round(max(1e-4, qps) * max(0.5, osl / 40.0)))))
        res = None
        for _ in range(4):
            res = self._eval_cohort(est_conc, isl, osl, prefix_hit_rate, num_requests)
            next_conc = max(1, min(max_cap * 2, int(round(max(1e-4, qps) * max(0.05, res["e2e_p50_s"])))))
            if next_conc == est_conc:
                break
            est_conc = next_conc
        assert res is not None
        # Add M/G/1-style queueing delay if offered QPS approaches or exceeds server goodput
        cap_qps = max(1e-6, res["goodput_req_s"])
        rho = min(0.98, max(0.0, qps / cap_qps))
        if rho > 0.70:
            q_extra_ms = (rho / (1.0 - rho)) * (res["e2e_p50_s"] * 1000.0) * 0.15
            res["ttft_p50_ms"] = round(res["ttft_p50_ms"] + q_extra_ms, 3)
            res["ttft_p90_ms"] = round(res["ttft_p90_ms"] + q_extra_ms * 1.4, 3)
            res["ttft_p99_ms"] = round(res["ttft_p99_ms"] + q_extra_ms * 2.0, 3)
            res["e2e_p50_s"] = round(res["e2e_p50_s"] + q_extra_ms / 1000.0, 3)
        return res
'''


def patch_fast_engine(src: str) -> str:
    assert "class SteadyStateServingModel" in src
    return NEW_FAST_ENGINE_PY


# ==============================================================================
# 5. modules/serving/src/engine.py  [L4-P0-4]
# ==============================================================================
def patch_engine(src: str) -> str:
    src = _sub_exact(
        src,
        r'from modules\.kernel_isa\.src\.gpu_registry import INFERENCEX_REF, get_gpu_config',
        'from modules.framework_graph.src.adapter import resolve_parallel_topology\n'
        'from modules.kernel_isa.src.gpu_registry import INFERENCEX_REF, get_gpu_config',
        1,
        "L4-P0-4a import resolve_parallel_topology in engine.py",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)parallel = bundle\.parallel\r?\n'
        r'[ \t]*is_tp = str\(parallel\)\.lower\(\)\.startswith\("tp"\)\r?\n'
        r'[ \t]*eff_gpus = int\(parallel\[2:\]\) if \(is_tp and str\(parallel\)\[2:\]\.isdigit\(\)\) else 8\r?\n'
        r'[ \t]*gpu = dict\(gpu_cfg\) if gpu_cfg is not None else get_gpu_config\(bundle\.gpu, eff_gpus=eff_gpus\)\r?\n'
        r'\r?\n'
        r'[ \t]*step_oracle = HeteroSimStepOracle\(\r?\n'
        r'[ \t]*oracle,\r?\n'
        r'[ \t]*bundle\.model_spec,\r?\n'
        r'[ \t]*gpu,\r?\n'
        r'[ \t]*bundle\.framework_profile,\r?\n'
        r'[ \t]*parallel=parallel,\r?\n'
        r'[ \t]*mtp_k=workload\.mtp_k,\r?\n'
        r'[ \t]*mtp_alpha=workload\.mtp_alpha,\r?\n'
        r'[ \t]*exec_graph=bundle\.execution_graph or None,\r?\n'
        r'[ \t]*\)\r?\n'
        r'\r?\n'
        r'[ \t]*if m == "cycle":\r?\n'
        r'[ \t]*engine = SingleNodeServingDES\(\r?\n'
        r'[ \t]*step_oracle,\r?\n'
        r'[ \t]*bundle\.model_spec,\r?\n'
        r'[ \t]*gpu,\r?\n'
        r'[ \t]*bundle\.framework_profile,\r?\n'
        r'[ \t]*parallel=parallel,\r?\n'
        r'[ \t]*seed=workload\.seed,\r?\n'
        r'[ \t]*\)\r?\n'
        r'[ \t]*else:\r?\n'
        r'[ \t]*engine = SteadyStateServingModel\(\r?\n'
        r'[ \t]*step_oracle,\r?\n'
        r'[ \t]*bundle\.model_spec,\r?\n'
        r'[ \t]*gpu,\r?\n'
        r'[ \t]*bundle\.framework_profile,\r?\n'
        r'[ \t]*parallel=parallel,\r?\n'
        r'[ \t]*seed=workload\.seed,\r?\n'
        r'[ \t]*cal_overrides=fast_cal_overrides,\r?\n'
        r'[ \t]*\)',
        r'\g<ind>topology = (\n'
        r'\g<ind>    (bundle.execution_graph or {}).get("topology")\n'
        r'\g<ind>    or (bundle.provenance or {}).get("topology")\n'
        r'\g<ind>    or resolve_parallel_topology(parallel=bundle.parallel, profile=bundle.framework_profile, model=bundle.model_spec)\n'
        r'\g<ind>)\n'
        r'\g<ind>parallel = topology["parallel"]\n'
        r'\g<ind>eff_gpus = max(1, int(topology["world_size"]))\n'
        r'\g<ind>gpu = dict(gpu_cfg) if gpu_cfg is not None else get_gpu_config(bundle.gpu, eff_gpus=eff_gpus)\n'
        r'\g<ind>gpu["num_gpus"] = eff_gpus\n\n'
        r'\g<ind>step_oracle = HeteroSimStepOracle(\n'
        r'\g<ind>    oracle,\n'
        r'\g<ind>    bundle.model_spec,\n'
        r'\g<ind>    gpu,\n'
        r'\g<ind>    bundle.framework_profile,\n'
        r'\g<ind>    parallel=parallel,\n'
        r'\g<ind>    mtp_k=workload.mtp_k,\n'
        r'\g<ind>    mtp_alpha=workload.mtp_alpha,\n'
        r'\g<ind>    exec_graph=bundle.execution_graph or None,\n'
        r'\g<ind>    topology=topology,\n'
        r'\g<ind>)\n\n'
        r'\g<ind>inherited_hbm = bundle.hbm_budget if (bundle.hbm_budget and bundle.hbm_budget.get("max_tokens_per_gpu")) else None\n'
        r'\g<ind>if m == "cycle":\n'
        r'\g<ind>    engine = SingleNodeServingDES(\n'
        r'\g<ind>        step_oracle,\n'
        r'\g<ind>        bundle.model_spec,\n'
        r'\g<ind>        gpu,\n'
        r'\g<ind>        bundle.framework_profile,\n'
        r'\g<ind>        parallel=parallel,\n'
        r'\g<ind>        seed=workload.seed,\n'
        r'\g<ind>        hbm_budget=inherited_hbm,\n'
        r'\g<ind>        topology=topology,\n'
        r'\g<ind>    )\n'
        r'\g<ind>else:\n'
        r'\g<ind>    engine = SteadyStateServingModel(\n'
        r'\g<ind>        step_oracle,\n'
        r'\g<ind>        bundle.model_spec,\n'
        r'\g<ind>        gpu,\n'
        r'\g<ind>        bundle.framework_profile,\n'
        r'\g<ind>        parallel=parallel,\n'
        r'\g<ind>        seed=workload.seed,\n'
        r'\g<ind>        cal_overrides=fast_cal_overrides,\n'
        r'\g<ind>        hbm_budget=inherited_hbm,\n'
        r'\g<ind>        topology=topology,\n'
        r'\g<ind>    )',
        1,
        "L4-P0-4b inherit bundle.hbm_budget & 3D topology in engine.py",
    )
    return src


# ==============================================================================
# 6. alignment_suite.py, legacy_des_cli.py, legacy_e2e_sim.py  [L4-P2-1]
# ==============================================================================
def patch_alignment_suite(src: str) -> str:
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)return str\(extracted\)\.strip\(\)\.lower\(\) == str\(profile_val\)\.strip\(\)\.lower\(\)',
        r'\g<ind>if isinstance(extracted, list) and isinstance(profile_val, list):\n'
        r'\g<ind>    return [str(x).strip().lower() for x in extracted] == [str(x).strip().lower() for x in profile_val]\n'
        r'\g<ind>return str(extracted).strip().lower() == str(profile_val).strip().lower()',
        1,
        "L4-P2-1a list-aware _vals_match in alignment_suite.py",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)ap\.add_argument\("--bin", default=os\.path\.join\(REPO_ROOT, "heterosim_cpu"\),\r?\n'
        r'[ \t]*help="Path to compiled heterosim binary \(used in --mode heterosim\)"\)\r?\n'
        r'[ \t]*ap\.add_argument\("--backend", choices=\["cpu", "gpu"\], default="cpu"\)\r?\n'
        r'[ \t]*ap\.add_argument\("--fidelity", choices=\["fast", "cycle"\], default="fast"\)\r?\n'
        r'[ \t]*ap\.add_argument\("--threads", type=int, default=4\)\r?\n'
        r'[ \t]*ap\.add_argument\("--cal-file", default=os\.path\.join\(REPO_ROOT, "calibration\.json"\)\)',
        r'\g<ind>default_bin = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")\n'
        r'\g<ind>if not os.path.exists(default_bin):\n'
        r'\g<ind>    default_bin = os.path.join(REPO_ROOT, "heterosim_cpu")\n'
        r'\g<ind>default_cal = os.path.join(REPO_ROOT, "modules", "microarch", "config", "calibration.json")\n'
        r'\g<ind>if not os.path.exists(default_cal):\n'
        r'\g<ind>    default_cal = os.path.join(REPO_ROOT, "calibration.json")\n'
        r'\g<ind>ap.add_argument("--bin", default=default_bin,\n'
        r'\g<ind>                help="Path to compiled heterosim binary (used in --mode heterosim)")\n'
        r'\g<ind>ap.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")\n'
        r'\g<ind>ap.add_argument("--fidelity", choices=["fast", "cycle"], default="fast")\n'
        r'\g<ind>ap.add_argument("--threads", type=int, default=4)\n'
        r'\g<ind>ap.add_argument("--cal-file", default=default_cal)',
        1,
        "L4-P2-1b module-first bin/cal defaults in alignment_suite.py",
    )
    return src


def patch_legacy_des_cli(src: str) -> str:
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)bin_path = os\.path\.join\(repo_root, "heterosim_gpu" if args\.backend == "gpu" else "heterosim_cpu"\)\r?\n'
        r'[ \t]*if not os\.path\.exists\(bin_path\):\r?\n'
        r'[ \t]*raise FileNotFoundError\(f"Binary not found: \{bin_path\}\. Run `make heterosim_cpu` first\."\)',
        r'\g<ind>bname = "heterosim_gpu" if args.backend == "gpu" else "heterosim_cpu"\n'
        r'\g<ind>bin_path = os.path.join(repo_root, "modules", "microarch", bname)\n'
        r'\g<ind>if not os.path.exists(bin_path):\n'
        r'\g<ind>    bin_path = os.path.join(repo_root, bname)\n'
        r'\g<ind>if not os.path.exists(bin_path):\n'
        r'\g<ind>    raise FileNotFoundError(f"Binary not found: {bin_path}. Run `make heterosim_cpu` first.")',
        1,
        "L4-P2-1c module-first binary lookup in legacy_des_cli.py",
    )

    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)default_cal = os\.path\.join\(repo_root, "calibration\.json"\)\r?\n'
        r'[ \t]*cal_file = args\.cal_file if args\.cal_file else \(default_cal if os\.path\.exists\(default_cal\) else ""\)',
        r'\g<ind>default_cal = os.path.join(repo_root, "modules", "microarch", "config", "calibration.json")\n'
        r'\g<ind>if not os.path.exists(default_cal):\n'
        r'\g<ind>    default_cal = os.path.join(repo_root, "calibration.json")\n'
        r'\g<ind>cal_file = args.cal_file if args.cal_file else (default_cal if os.path.exists(default_cal) else "")',
        1,
        "L4-P2-1d module-first cal_file lookup in legacy_des_cli.py",
    )
    return src


def patch_legacy_e2e_sim(src: str) -> str:
    src = _sub_exact(
        src,
        r'(?P<ind>[ \t]*)bin_path = os\.path\.join\(repo_root, "heterosim_gpu" if args\.backend == "gpu" else "heterosim_cpu"\)\r?\n'
        r'[ \t]*if not os\.path\.exists\(bin_path\):\r?\n'
        r'[ \t]*raise FileNotFoundError\(f"Binary not found: \{bin_path\}\. Run `make heterosim_cpu` first\."\)\r?\n'
        r'\r?\n'
        r'[ \t]*default_cal = os\.path\.join\(repo_root, "calibration\.json"\)\r?\n'
        r'[ \t]*cal_file = args\.cal_file if args\.cal_file else \(default_cal if os\.path\.exists\(default_cal\) else ""\)',
        r'\g<ind>bname = "heterosim_gpu" if args.backend == "gpu" else "heterosim_cpu"\n'
        r'\g<ind>bin_path = os.path.join(repo_root, "modules", "microarch", bname)\n'
        r'\g<ind>if not os.path.exists(bin_path):\n'
        r'\g<ind>    bin_path = os.path.join(repo_root, bname)\n'
        r'\g<ind>if not os.path.exists(bin_path):\n'
        r'\g<ind>    raise FileNotFoundError(f"Binary not found: {bin_path}. Run `make heterosim_cpu` first.")\n\n'
        r'\g<ind>default_cal = os.path.join(repo_root, "modules", "microarch", "config", "calibration.json")\n'
        r'\g<ind>if not os.path.exists(default_cal):\n'
        r'\g<ind>    default_cal = os.path.join(repo_root, "calibration.json")\n'
        r'\g<ind>cal_file = args.cal_file if args.cal_file else (default_cal if os.path.exists(default_cal) else "")',
        1,
        "L4-P2-1e module-first bin/cal lookup in legacy_e2e_sim.py",
    )
    return src


# ==============================================================================
# 7. modules/serving/tests/test_serving.py  [L4-TEST]
# ==============================================================================
def patch_test_serving(src: str) -> str:
    extra_tests = r'''

def test_production_serving_mechanisms():
    from modules.serving.src.kv_cache import KVCachePool, Request

    # 1. Refcounted RadixCache / Paged APC shared prefix deduplication & LRU eviction
    pool = KVCachePool(max_tokens=1024, block_size=16, high_watermark=1.0, enable_prefix_sharing=True)
    r1 = Request(req_id=0, arrival_ms=0.0, isl=512, osl=64, prefix_hit_tokens=384, prefilled_tokens=384, prefix_group=0)
    r2 = Request(req_id=1, arrival_ms=1.0, isl=512, osl=64, prefix_hit_tokens=384, prefilled_tokens=384, prefix_group=0)
    assert pool.ensure_request_blocks(r1, 512)
    used_after_r1 = pool.used_blocks
    assert pool.ensure_request_blocks(r2, 512)
    # r2 reuses r1's 24 shared prefix blocks and only allocates 8 private blocks!
    assert pool.used_blocks == used_after_r1 + 8, f"Expected shared prefix dedup (+8 blocks), got {pool.used_blocks - used_after_r1}"
    pool.release_request(r1)
    pool.release_request(r2)
    assert pool.shared_blocks == 24 and pool.used_blocks == 24, "Unreferenced shared prefix should remain cached"
    # Allocate a large non-sharing request -> must evict cached unreferenced prefix blocks via LRU
    r3 = Request(req_id=2, arrival_ms=2.0, isl=960, osl=32, prefix_hit_tokens=0, prefilled_tokens=0, prefix_group=1)
    assert pool.ensure_request_blocks(r3, 960) and pool.evictions == 1

    # 2. Per-rank HIP Graph bucketing on DP8+EP8 high concurrency (conc=160 -> 20 seqs/rank <= 256!)
    oracle = create_operator_oracle(mode="fast")
    bundle_sg = build_framework_bundle(
        mode="fast",
        profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="ep8",
    )
    rep_hi = run_serving_simulation(
        bundle_sg,
        WorkloadSpec(concurrencies=[160], isl=2048, osl=128, num_requests=160, mtp_k=1, warmup_reqs=0),
        oracle,
        mode="cycle",
    )
    assert rep_hi.results[0]["graph_hit_pct"] > 50.0, f"DP8 conc=160 (20/rank) should stay in HIP Graph, got {rep_hi.results[0]['graph_hit_pct']}%"
    assert rep_hi.hbm_budget["draft_weights_per_gpu_gb"] == bundle_sg.hbm_budget["draft_weights_per_gpu_gb"]

    # 3. Hybrid 3D topology tp8_ep8 + vLLM V1 vs SGLang scheduling & open-loop fixed-point
    bundle_hyb = build_framework_bundle(
        mode="cycle",
        profile="vllm_mi300x_glm53_dp8ep8_v028",
        model="glm-5.3-fp8",
        gpu="mi300x",
        parallel="tp8_ep8",
    )
    rep_hyb_c = run_serving_simulation(
        bundle_hyb, WorkloadSpec(concurrencies=[16], isl=4096, osl=64, num_requests=16, warmup_reqs=0), oracle, mode="cycle"
    )
    rep_hyb_f = run_serving_simulation(
        bundle_hyb, WorkloadSpec(concurrencies=[16], isl=4096, osl=64, num_requests=16, warmup_reqs=0), oracle, mode="fast"
    )
    assert rep_hyb_c.results[0]["tot_tok_s_gpu"] > 0 and rep_hyb_f.results[0]["tot_tok_s_gpu"] > 0

    rep_ol_f = run_serving_simulation(
        bundle_sg,
        WorkloadSpec(workload_mode="open-loop", qps=4.0, concurrencies=[16], isl=4096, osl=256, num_requests=24),
        oracle,
        mode="fast",
    )
    assert rep_ol_f.results[0]["ttft_p99_ms"] >= rep_ol_f.results[0]["ttft_p50_ms"] > 0

    # 4. Recompute preemption preserves generated tokens & records recomputed_tokens (forced small KV pool)
    tight_bundle = copy.deepcopy(bundle_sg)
    tight_bundle.hbm_budget = dict(bundle_sg.hbm_budget)
    tight_bundle.hbm_budget["max_tokens_per_gpu"] = 5000
    tight_bundle.hbm_budget["total_cluster_kv_tokens"] = 5000 * tight_bundle.hbm_budget["dp_ranks"]
    rep_preempt = run_serving_simulation(
        tight_bundle,
        WorkloadSpec(concurrencies=[16], isl=2048, osl=256, num_requests=20, warmup_reqs=0),
        oracle,
        mode="cycle",
    )
    r0 = rep_preempt.results[0]
    assert r0["measured_reqs"] == 20 and r0["out_tok_s_gpu"] > 0 and r0["itl_p99_ms"] >= r0["itl_p50_ms"]
    print(
        f"PASS [production_serving_mechanisms]: prefix_dedup+LRU, DP8_hi_conc_graph={rep_hi.results[0]['graph_hit_pct']:.1f}%, "
        f"tp8_ep8_hybrid, open_loop_FP, recompute_preempt(n={r0['preemptions']}, recomp_tok={r0['recomputed_tokens']})"
    )
'''
    src = _sub_exact(
        src,
        r'(if __name__ == "__main__":\r?\n'
        r'    test_cycle_and_fast_serving_consistency\(\)\r?\n'
        r'    test_mtp_and_quickreduce_in_both_modes\(\)\r?\n'
        r'    print\("ALL serving standalone tests PASSED"\))',
        lambda m: (
            extra_tests
            + '\n\nif __name__ == "__main__":\n'
            '    test_cycle_and_fast_serving_consistency()\n'
            '    test_mtp_and_quickreduce_in_both_modes()\n'
            '    test_production_serving_mechanisms()\n'
            '    print("ALL serving standalone tests PASSED")'
        ),
        1,
        "L4-TEST add production serving mechanism tests in test_serving.py",
    )
    return src


PATCH_PLAN: List[Tuple[str, Callable[[str], str]]] = [
    ("modules/serving/src/kv_cache.py", patch_kv_cache),
    ("modules/serving/src/step_oracle.py", patch_step_oracle),
    ("modules/serving/src/des_engine.py", patch_des_engine),
    ("modules/serving/src/fast_engine.py", patch_fast_engine),
    ("modules/serving/src/engine.py", patch_engine),
    ("modules/serving/src/alignment_suite.py", patch_alignment_suite),
    ("modules/serving/src/legacy_des_cli.py", patch_legacy_des_cli),
    ("modules/serving/src/legacy_e2e_sim.py", patch_legacy_e2e_sim),
    ("modules/serving/tests/test_serving.py", patch_test_serving),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate & apply Layer 4 (serving) review fix patch")
    ap.add_argument("--repo", default=".", help="Path to HeteroSim-GPU repository root")
    ap.add_argument("--emit-patch", default="l4_serving_fixes.patch", help="Output unified diff .patch file path")
    ap.add_argument("--apply", action="store_true", help="Write patched files in-place (otherwise dry-run + emit .patch only)")
    args = ap.parse_args(argv)

    repo = os.path.abspath(args.repo)
    if not os.path.isfile(os.path.join(repo, "modules", "serving", "src", "des_engine.py")):
        print(f"ERROR: {repo} does not look like HeteroSim-GPU repo root", file=sys.stderr)
        return 1

    staged: Dict[str, Tuple[str, str]] = {}
    all_diffs: List[str] = []

    for rel_path, fn in PATCH_PLAN:
        full_path = os.path.join(repo, rel_path)
        if not os.path.isfile(full_path):
            print(f"ERROR: missing expected file {full_path}", file=sys.stderr)
            return 1
        with open(full_path, "r", encoding="utf-8", newline="") as f:
            orig = f.read()
        updated = fn(orig)
        if updated == orig:
            print(f"WARN: no changes produced for {rel_path}")
            continue
        staged[full_path] = (orig, updated)
        a_lbl = f"a/{rel_path}"
        b_lbl = f"b/{rel_path}"
        diff_lines = list(
            difflib.unified_diff(
                orig.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=a_lbl,
                tofile=b_lbl,
                n=3,
            )
        )
        all_diffs.append(f"diff --git {a_lbl} {b_lbl}\n" + "".join(diff_lines))
        print(f"OK   [{rel_path}] -> staged ({len(diff_lines)} diff lines)")

    if args.emit_patch:
        patch_text = "".join(all_diffs)
        parent = os.path.dirname(os.path.abspath(args.emit_patch))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.emit_patch, "w", encoding="utf-8", newline="\n") as pf:
            pf.write(patch_text)
        print(f"\nWrote unified patch: {args.emit_patch} ({len(staged)} files, {len(patch_text)} bytes)")

    if args.apply:
        for full_path, (_, updated) in staged.items():
            with open(full_path, "w", encoding="utf-8", newline="") as f:
                f.write(updated)
        print(f"Applied all fixes in-place to {len(staged)} files under {repo}.")
    else:
        print("Dry-run complete (no source files modified). Apply with:")
        print(f"  python3 {sys.argv[0]} --repo {args.repo} --apply --emit-patch {args.emit_patch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())