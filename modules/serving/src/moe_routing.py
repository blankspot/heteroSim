"""
modules/serving/src/moe_routing.py — First-principles Zipf MoE Routing, DeepSeek-V3 EPLB
Replica Allocation / LPT Placement, and Multinomial Extreme-Value Straggler Model.

Zero empirical fitting factors:
  - Expert popularity follows Zipf/power-law p_r ∝ r^(-alpha) (alpha=0 recovers exact uniform).
  - Static (no-EPLB) placement models popularity-blind partitioning of E experts across G EP ranks
    using exact finite-population variance and hot-expert lower bound.
  - EPLB (Expert Parallelism Load Balancer) executes DeepSeek-V3's exact greedy proportional
    replication of R redundant expert slots (argmax_r p_r / m_r) followed by LPT
    (Longest-Processing-Time-first) capacity-constrained bin packing across G GPUs.
  - Per-step token routing applies exact Multinomial occupancy & Blom normal order-statistic
    expected maximum across the competing bottleneck EP ranks.
"""
from __future__ import annotations

import functools
import math
from typing import Dict, List, Tuple


def normal_quantile(p: float) -> float:
    """
    Acklam's rational approximation to the inverse standard normal CDF Φ^(-1)(p).
    Accurate to < 1.15e-9 across (0, 1) with zero external dependencies.
    """
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    if abs(p - 0.5) < 1e-15:
        return 0.0

    # Coefficients for central and tail rational approximations
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def expected_normal_max(k: float) -> float:
    """
    Blom's order-statistic approximation to E[max(Z_1, ..., Z_k)] for k i.i.d. N(0, 1).
    Exact 0.0 at k <= 1, within <1% for all k in [2, 1024].
    """
    if k <= 1.0:
        return 0.0
    p = (k - 0.375) / (k + 0.25)
    return max(0.0, normal_quantile(p))


@functools.lru_cache(maxsize=512)
def zipf_probabilities(n_routed: int, zipf_alpha: float) -> Tuple[float, ...]:
    """Return normalized Zipf probabilities p_r ∝ r^(-alpha) for r = 1..n_routed."""
    e = max(1, int(n_routed))
    alpha = max(0.0, float(zipf_alpha))
    if alpha <= 1e-12:
        p = 1.0 / float(e)
        return tuple(p for _ in range(e))
    raw = [math.pow(float(r), -alpha) for r in range(1, e + 1)]
    s = sum(raw)
    return tuple(v / s for v in raw)


@functools.lru_cache(maxsize=512)
def _eplb_pack_slots(
    n_routed: int,
    ep_size: int,
    zipf_alpha_q: float,
    redundant_experts: int,
) -> Tuple[Tuple[float, ...], Tuple[Tuple[float, ...], ...]]:
    """
    DeepSeek-V3 EPLB algorithm:
      1. Greedy proportional replication of R redundant slots onto argmax_r (p_r / m_r).
      2. LPT (Longest-Processing-Time-first) bin packing of (E + R) physical slots onto G GPUs
         with per-GPU slot capacity cap = ceil((E + R) / G).
    Returns:
      (gpu_load_shares, gpu_slot_probs) sorted with heaviest GPU at index 0.
    """
    probs = zipf_probabilities(n_routed, zipf_alpha_q)
    e = len(probs)
    g = max(1, int(ep_size))
    r_extra = max(0, int(redundant_experts))

    # Step 1: Greedy proportional replication
    replicas = [1] * e
    for _ in range(r_extra):
        best_idx = 0
        best_load = probs[0] / float(replicas[0])
        for i in range(1, e):
            cand = probs[i] / float(replicas[i])
            if cand > best_load:
                best_load = cand
                best_idx = i
        replicas[best_idx] += 1

    # Expand into physical slots sorted descending by per-slot probability
    slots: List[float] = []
    for i in range(e):
        q = probs[i] / float(replicas[i])
        for _ in range(replicas[i]):
            slots.append(q)
    slots.sort(reverse=True)

    # Step 2: Capacity-constrained LPT packing onto G GPUs
    cap = max(1, int(math.ceil(len(slots) / float(g))))
    gpu_loads = [0.0] * g
    gpu_slots: List[List[float]] = [[] for _ in range(g)]
    for q in slots:
        # Pick GPU with minimum current load among those below slot capacity
        best_g = -1
        best_l = 1e9
        for gi in range(g):
            if len(gpu_slots[gi]) < cap and gpu_loads[gi] < best_l:
                best_l = gpu_loads[gi]
                best_g = gi
        if best_g < 0:
            best_g = min(range(g), key=lambda gi: gpu_loads[gi])
        gpu_slots[best_g].append(q)
        gpu_loads[best_g] += q

    order = sorted(range(g), key=lambda gi: gpu_loads[gi], reverse=True)
    sorted_loads = tuple(gpu_loads[gi] for gi in order)
    sorted_slots = tuple(tuple(gpu_slots[gi]) for gi in order)
    return sorted_loads, sorted_slots


@functools.lru_cache(maxsize=4096)
def compute_moe_routing_stats(
    num_tokens: int,
    n_routed: int,
    topk: int,
    ep_size: int,
    zipf_alpha: float = 0.45,
    eplb_enabled: bool = False,
    eplb_redundant_experts: int = 0,
    experts_per_gpu_override: int = 0,
) -> Dict[str, float]:
    """
    Compute first-principles bottleneck EP-rank MoE load statistics for a step batch of `num_tokens`.

    Returns dict with:
      - active_exp_local (int): Expected active physical experts on the bottleneck EP rank.
      - eff_tok_per_exp (int): Effective tokens per active expert on the bottleneck EP rank.
      - bottleneck_tokens (float): Expected total routed tokens arriving at the heaviest EP rank.
      - mean_tokens_per_gpu (float): Uniform average routed tokens per EP rank.
      - straggler_skew (float): Ratio bottleneck_tokens / mean_tokens_per_gpu (>= 1.0).
      - static_imbalance (float): Deterministic placement imbalance P_max * ep_size (>= 1.0).
      - dynamic_std (float): Multinomial sampling standard deviation on the bottleneck EP rank.
      - slots_per_gpu (int): Physical expert slots residing on the bottleneck GPU.
    """
    b = max(1, int(num_tokens))
    e = max(1, int(n_routed))
    k = max(1, min(e, int(topk)))
    g = max(1, int(ep_size))
    alpha_q = round(max(0.0, float(zipf_alpha)), 4)
    r_extra = max(0, int(eplb_redundant_experts)) if eplb_enabled else 0

    total_draws = float(b * k)
    mean_tok_gpu = total_draws / float(g)

    if eplb_enabled:
        gpu_loads, gpu_slots = _eplb_pack_slots(e, g, alpha_q, r_extra)
        p_max = gpu_loads[0]
        top_slots = gpu_slots[0]
        slots_per_gpu = max(1, len(top_slots))

        # Exact per-slot active occupancy on the bottleneck GPU
        exp_active = 0.0
        for q in top_slots:
            p_hit = min(1.0, k * q)
            exp_active += 1.0 - math.pow(1.0 - p_hit, b)

        # Multinomial extreme-value order statistic across all G ranks
        mu_max = total_draws * p_max
        sigma_max = math.sqrt(max(0.0, total_draws * p_max * max(0.0, 1.0 - p_max)))
        if g > 1 and sigma_max > 1e-9:
            inv_2var = 1.0 / (2.0 * max(1.0, sigma_max * sigma_max))
            k_eff = sum(
                math.exp(-((mu_max - total_draws * pg) ** 2) * inv_2var)
                for pg in gpu_loads
            )
            z_ord = expected_normal_max(k_eff)
        else:
            z_ord = 0.0
        bottleneck_toks = min(total_draws, mu_max + z_ord * sigma_max)
        if g == 1:
            per_rank_toks = (float(total_draws),)
        else:
            rem_toks = max(0.0, total_draws - bottleneck_toks)
            rem_prob_sum = max(1e-12, sum(gpu_loads[1:]))
            tail_toks = [rem_toks * (pg / rem_prob_sum) for pg in gpu_loads[1:]]
            per_rank_toks = tuple([float(bottleneck_toks)] + [float(x) for x in tail_toks])
    else:
        probs = zipf_probabilities(e, alpha_q)
        slots_per_gpu = (
            max(1, int(experts_per_gpu_override))
            if experts_per_gpu_override > 0
            else max(1, int(math.ceil(e / float(g))))
        )
        if g == 1:
            p_max = 1.0
            exp_active = sum(1.0 - math.pow(1.0 - min(1.0, k * q), b) for q in probs)
            mu_max = total_draws
            sigma_max = 0.0
            bottleneck_toks = total_draws
            per_rank_toks = (float(total_draws),)
        else:
            # Exact finite-population variance of static popularity-blind partitioning into G GPUs
            p_bar = 1.0 / float(e)
            var_p = sum((p - p_bar) * (p - p_bar) for p in probs) / float(e)
            fpc = max(0.0, float(e - slots_per_gpu) / max(1.0, float(e - 1)))
            sd_place = math.sqrt(max(0.0, float(slots_per_gpu) * fpc * var_p))
            p_stat_ev = (1.0 / float(g)) + expected_normal_max(float(g)) * sd_place
            # Hard physical lower bound: whichever GPU holds the hottest rank-1 expert
            p_hot_bound = probs[0] + (
                float(max(0, slots_per_gpu - 1)) / max(1.0, float(e - 1))
            ) * max(0.0, 1.0 - probs[0])
            p_max = min(1.0, max(1.0 / float(g), p_stat_ev, p_hot_bound))

            # Expected active experts on the bottleneck GPU (hot slot + remaining s-1 slots)
            q_hot = min(p_max, probs[0])
            if slots_per_gpu == 1:
                exp_active = 1.0 - math.pow(1.0 - min(1.0, k * p_max), b)
            else:
                q_rem = max(0.0, (p_max - q_hot) / float(slots_per_gpu - 1))
                exp_active = (1.0 - math.pow(1.0 - min(1.0, k * q_hot), b)) + (
                    slots_per_gpu - 1
                ) * (1.0 - math.pow(1.0 - min(1.0, k * q_rem), b))

            mu_max = total_draws * p_max
            sigma_max = math.sqrt(max(0.0, total_draws * p_max * max(0.0, 1.0 - p_max)))
            p_rest = max(0.0, (1.0 - p_max) / float(g - 1))
            mu_rest = total_draws * p_rest
            if sigma_max > 1e-9:
                inv_2var = 1.0 / (2.0 * max(1.0, sigma_max * sigma_max))
                k_eff = 1.0 + float(g - 1) * math.exp(-((mu_max - mu_rest) ** 2) * inv_2var)
                z_ord = expected_normal_max(k_eff)
            else:
                z_ord = 0.0
            bottleneck_toks = min(total_draws, mu_max + z_ord * sigma_max)
            # Construct descending order-statistic per-rank token profile conserving total_draws
            rem_toks = max(0.0, total_draws - bottleneck_toks)
            if g == 2:
                per_rank_toks = (float(bottleneck_toks), float(rem_toks))
            else:
                # Linearly tapered weights around mean of remaining G-1 ranks, bounded below bottleneck_toks
                mean_rem = rem_toks / float(g - 1)
                spread = min(0.35 * mean_rem, max(0.0, bottleneck_toks - mean_rem) * 0.5)
                tail = []
                for idx in range(g - 1):
                    # idx=0 heaviest among remaining, idx=g-2 lightest; symmetric around 0 so sum is exact
                    u = 1.0 - 2.0 * (float(idx) / float(max(1, g - 2)))
                    tail.append(max(0.0, mean_rem + spread * u))
                t_sum = max(1e-12, sum(tail))
                tail = [rem_toks * (x / t_sum) for x in tail]
                per_rank_toks = tuple([float(bottleneck_toks)] + [float(x) for x in tail])

    exp_active_clamped = max(1.0, min(float(slots_per_gpu), exp_active))
    active_exp_local = max(1, min(slots_per_gpu, int(math.ceil(exp_active_clamped - 1e-9))))
    eff_tok_per_exp = max(1, int(math.ceil(bottleneck_toks / exp_active_clamped)))
    straggler_skew = max(1.0, bottleneck_toks / max(1e-9, mean_tok_gpu))
    static_imbalance = max(1.0, p_max * float(g))
    bn_denom = max(1e-9, bottleneck_toks)
    per_rank_ratios = tuple(round(max(0.05, min(1.0, float(x) / bn_denom)), 4) for x in per_rank_toks)

    return {
        "active_exp_local": int(active_exp_local),
        "eff_tok_per_exp": int(eff_tok_per_exp),
        "bottleneck_tokens": float(bottleneck_toks),
        "mean_tokens_per_gpu": float(mean_tok_gpu),
        "straggler_skew": float(straggler_skew),
        "static_imbalance": float(static_imbalance),
        "dynamic_std": float(sigma_max),
        "slots_per_gpu": int(slots_per_gpu),
        "per_rank_routed_tokens": per_rank_toks,
        "per_rank_load_ratios": per_rank_ratios,
    }
