"""
modules/serving/src/kv_cache.py — Request state machine and per-DP-rank KV-cache block pool
with authentic RadixCache / Paged APC shared-prefix refcounting, LRU eviction, and recompute preemption.
"""
from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field
from typing import Dict


@dataclass(eq=False)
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
    itl_samples_ms: array = field(default_factory=lambda: array('f'))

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
        self.eviction_misses = 0
        self._touch_seq = 0
        # prefix_group -> {"blocks": int, "refcount": int, "last_touch": int}
        self._prefix_entries: Dict[int, Dict[str, int]] = {}
        self._evicted_prefix_groups: set = set()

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
            self._evicted_prefix_groups.add(pg)
            freed += b
        return freed

    def consume_eviction_miss(self, prefix_group: int) -> bool:
        """
        Return True (and clear the eviction flag) if `prefix_group` was previously evicted
        from this pool by LRU under memory pressure and has not yet been re-populated.
        """
        if prefix_group in self._evicted_prefix_groups and prefix_group not in self._prefix_entries:
            self._evicted_prefix_groups.discard(prefix_group)
            self.eviction_misses += 1
            return True
        return False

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
        self._evicted_prefix_groups.discard(pg)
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

    def reset_stats_for_window(self):
        """Reset reporting counters/peaks at steady-state window open while keeping live cache intact."""
        self.preemptions = 0
        self.evictions = 0
        self.eviction_misses = 0
        self.peak_used_blocks = self.used_blocks
        self.peak_shared_blocks = self.shared_blocks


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

    def reset_stats_for_window(self):
        """Reset reporting counters/peaks at steady-state window open while preserving live KV/prefix state."""
        for p in self.pools:
            p.reset_stats_for_window()

    def snapshot_stats(self):
        """Capture reporting counters/peaks at steady-state window close so drain-tail never pollutes them."""
        return {
            "preemptions": self.preemptions,
            "evictions": self.evictions,
            "eviction_misses": self.eviction_misses,
            "peak_utilization": self.peak_utilization,
            "avg_peak_utilization": self.avg_peak_utilization,
            "peak_shared_blocks": self.peak_shared_blocks,
        }

    @property
    def preemptions(self):
        return sum(p.preemptions for p in self.pools)

    @property
    def evictions(self):
        return sum(p.evictions for p in self.pools)

    @property
    def eviction_misses(self):
        return sum(p.eviction_misses for p in self.pools)

    @property
    def peak_utilization(self):
        return max(p.peak_utilization for p in self.pools)

    @property
    def avg_peak_utilization(self):
        return sum(p.peak_utilization for p in self.pools) / float(self.dp_ranks)

    @property
    def peak_shared_blocks(self):
        return sum(p.peak_shared_blocks for p in self.pools)
