"""
modules/serving/src/step_surrogate.py — Layer 4 M3 Piecewise Surrogate Model.

Provides controlled <= 1.0% micro-loss acceleration for high-concurrency serving
simulations by partitioning the step feature space along explicit hardware and
framework discontinuity knots, interpolating component timings only within smooth
cells (never across knots and never extrapolating beyond configured bounds), and
continuously verifying accuracy via a deterministic 5% random exact audit with a
dynamic circuit breaker.
"""
from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass, field
import math
import random
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from contracts import execution_disclosure

CODE_L4_M3_PIECEWISE_SURROGATE = "l4.accel.m3_piecewise_surrogate"

_DEFAULT_HIP_GRAPH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512)
_DEFAULT_ONESHOT_THRESHOLDS_BYTES = (262144, 524288)  # 256 KiB / 512 KiB
_COMPONENT_KEYS = (
    "proj_ms",
    "attn_ms",
    "ffn_ms",
    "glue_ms",
    "comm_ms",
    "gpu_ms",
    "host_prep_ms",
    "dispatch_ms",
    "dp_sync_ms",
    "step_ms",
)
_CONTINUOUS_KEYS = ("dec_seqs_rank", "pf_tok_rank", "avg_dec_kv", "avg_pf_kv", "skew_num")


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return float(s[idx])


def _extract_capture_buckets(profile: Optional[dict], exec_graph: Optional[dict]) -> Tuple[int, ...]:
    for src in (exec_graph, profile):
        if isinstance(src, dict):
            gcj = src.get("graph_capture_and_jit")
            if isinstance(gcj, dict):
                cb = gcj.get("capture_buckets")
                if isinstance(cb, (list, tuple)) and len(cb) > 0:
                    vals = sorted({max(1, int(x)) for x in cb if x is not None and int(x) > 0})
                    if vals:
                        return tuple(vals)
    if isinstance(profile, dict):
        hb = profile.get("hip_graph_buckets")
        if isinstance(hb, (list, tuple)) and len(hb) > 0:
            vals = sorted({max(1, int(x)) for x in hb if x is not None and int(x) > 0})
            if vals:
                return tuple(vals)
    return _DEFAULT_HIP_GRAPH_BUCKETS


def _extract_custom_ar_thresholds(profile: Optional[dict], exec_graph: Optional[dict]) -> Tuple[int, int]:
    one_to_two: Optional[int] = None
    qr_thresh: Optional[int] = None
    for src in (exec_graph, profile):
        if isinstance(src, dict):
            cmm = src.get("comm_micro_mechanisms")
            if isinstance(cmm, dict):
                car = cmm.get("custom_all_reduce")
                if isinstance(car, dict):
                    if one_to_two is None and car.get("one_to_two_stage_threshold_bytes") is not None:
                        one_to_two = int(car["one_to_two_stage_threshold_bytes"])
                    if qr_thresh is None and car.get("quick_reduce_threshold_bytes") is not None:
                        qr_thresh = int(car["quick_reduce_threshold_bytes"])
    if isinstance(profile, dict):
        if one_to_two is None and profile.get("one_to_two_stage_threshold_bytes") is not None:
            one_to_two = int(profile["one_to_two_stage_threshold_bytes"])
        if qr_thresh is None and profile.get("quick_reduce_threshold_bytes") is not None:
            qr_thresh = int(profile["quick_reduce_threshold_bytes"])
    return (
        524288 if one_to_two is None else max(1, int(one_to_two)),
        1048576 if qr_thresh is None else max(1, int(qr_thresh)),
    )


def _extract_oneshot_thresholds(profile: Optional[dict], exec_graph: Optional[dict]) -> Tuple[int, ...]:
    thresh = set(_DEFAULT_ONESHOT_THRESHOLDS_BYTES)
    for src in (exec_graph, profile):
        if isinstance(src, dict):
            cmm = src.get("comm_micro_mechanisms")
            if isinstance(cmm, dict):
                for key in ("oneshot_p2p_thresholds_bytes", "oneshot_thresholds_bytes"):
                    vals = cmm.get(key)
                    if isinstance(vals, (list, tuple)):
                        for x in vals:
                            if x is not None and int(x) > 0:
                                thresh.add(int(x))
                car = cmm.get("custom_all_reduce")
                if isinstance(car, dict):
                    for key in ("oneshot_threshold_bytes", "p2p_oneshot_threshold_bytes"):
                        if car.get(key) is not None and int(car[key]) > 0:
                            thresh.add(int(car[key]))
    return tuple(sorted(thresh))


def extract_discontinuity_knots(
    profile: Optional[dict] = None,
    exec_graph: Optional[dict] = None,
    gpu: Optional[dict] = None,
    model: Optional[dict] = None,
    topology: Optional[dict] = None,
) -> Dict[str, Any]:
    """Extract explicit discontinuity knot definitions from `(profile, exec_graph, gpu, model, topology)`."""
    prof = profile if isinstance(profile, dict) else {}
    eg = exec_graph if isinstance(exec_graph, dict) else {}
    g = gpu if isinstance(gpu, dict) else {}
    m = model if isinstance(model, dict) else {}
    topo = topology if isinstance(topology, dict) else {}

    hip_graph_buckets = _extract_capture_buckets(prof, eg)
    tbo_enabled = bool(prof.get("tbo_enabled", False)) and (
        str(prof.get("mori_overlap_mode", "serial") or "serial") == "tbo-sdma"
    )
    dbo_enabled = bool(prof.get("dbo_enabled", False))
    tbo_min_batch_size = max(0, int(prof.get("tbo_min_batch_size", 2) or 0))
    dbo_decode_token_threshold = max(0, int(prof.get("dbo_decode_token_threshold", 32) or 0))
    one_to_two_thresh, qr_thresh = _extract_custom_ar_thresholds(prof, eg)
    spec_disable_bs = max(0, int(prof.get("spec_disable_by_batch_size", 0) or 0))
    oneshot_thresholds = _extract_oneshot_thresholds(prof, eg)

    cus = max(1, int(g.get("cus", 304) or 304))
    hidden_dim = max(1, int(m.get("H", 7168) or 7168))
    n_heads = max(1, int(m.get("n_heads", 64) or 64))
    attn_tp = max(1, int(topo.get("attn_tp_size", 1) or 1))
    heads_local = max(1, n_heads // attn_tp)
    mla_qh = max(1, int(g.get("mla_qh", 16) or 16))
    attn_type = str(m.get("attn_type", "mla") or "mla").lower()
    if attn_type == "mla":
        head_groups = max(1, heads_local // mla_qh)
    else:
        kv_heads = max(1, int(m.get("n_kv_heads", 8) or 8))
        head_groups = max(1, kv_heads // attn_tp)

    gemm_tile = g.get("gemm_tile", (64, 128, 128))
    fmoe_tile = g.get("fmoe_tile", (32, 256, 128))
    gemm_bm = max(1, int(gemm_tile[0])) if isinstance(gemm_tile, (list, tuple)) and len(gemm_tile) >= 1 else 64
    fmoe_bm = max(1, int(fmoe_tile[0])) if isinstance(fmoe_tile, (list, tuple)) and len(fmoe_tile) >= 1 else 32

    knot_count = (
        len(hip_graph_buckets)
        + (1 if tbo_min_batch_size > 0 else 0)
        + (1 if dbo_decode_token_threshold > 0 and dbo_enabled and not tbo_enabled else 0)
        + 1  # quick_reduce_threshold_bytes
        + 1  # one_to_two_stage_threshold_bytes
        + (1 if spec_disable_bs > 0 else 0)
        + len(oneshot_thresholds)
        + 1  # cu_wave_step
    )

    return {
        "hip_graph_buckets": hip_graph_buckets,
        "tbo_enabled": tbo_enabled,
        "dbo_enabled": dbo_enabled,
        "tbo_min_batch_size": tbo_min_batch_size,
        "dbo_decode_token_threshold": dbo_decode_token_threshold,
        "quick_reduce_threshold_bytes": qr_thresh,
        "one_to_two_stage_threshold_bytes": one_to_two_thresh,
        "spec_disable_by_batch_size": spec_disable_bs,
        "oneshot_p2p_thresholds_bytes": oneshot_thresholds,
        "cu_wave_step": cus,
        "head_groups": head_groups,
        "hidden_dim": hidden_dim,
        "gemm_bm": gemm_bm,
        "fmoe_bm": fmoe_bm,
        "knot_count": knot_count,
    }


@dataclass
class _Anchor:
    coords: Tuple[float, ...]
    components: Dict[str, float]
    result: Dict[str, Any]


@dataclass
class _SmoothCell:
    key: Tuple[Any, ...]
    anchors: List[_Anchor] = field(default_factory=list)
    lo: List[float] = field(default_factory=list)
    hi: List[float] = field(default_factory=list)
    recent_errors: deque = field(default_factory=lambda: deque(maxlen=20))
    tripped: bool = False
    trip_reason: str = ""
    hits: int = 0
    audits: int = 0

    def add_anchor(self, coords: Tuple[float, ...], components: Dict[str, float], result: Dict[str, Any]) -> None:
        # Update existing exact-coordinate anchor if present so audited corrections take effect.
        for idx, existing in enumerate(self.anchors):
            if all(abs(existing.coords[i] - coords[i]) <= 1e-9 for i in range(len(coords))):
                self.anchors[idx] = _Anchor(coords=coords, components=components, result=result)
                return
        self.anchors.append(_Anchor(coords=coords, components=components, result=result))
        if not self.lo:
            self.lo = list(coords)
            self.hi = list(coords)
        else:
            for i, val in enumerate(coords):
                if val < self.lo[i]:
                    self.lo[i] = val
                if val > self.hi[i]:
                    self.hi[i] = val


class PiecewiseStepSurrogate:
    """Piecewise smooth surrogate over L4 `eval_step()` queries with knot isolation & 5% exact audit.

    Queries are partitioned into disjoint smooth cells keyed by the discrete regime tuple:
      `(mode, bucket_id, tbo_on, qr_on, spec_on, oneshot_bucket, wave_tier)`
    (plus an auxiliary `skew_is_explicit` flag inside `mode` so explicit numeric skew overrides
    never blend with Zipf/EPLB auto-routing).

    Within a smooth cell, interpolation is strictly bounded: extrapolation beyond
    `max_extrap_radius` and queries beyond `max_interp_radius` from the nearest anchor always
    fall back to the exact oracle and register a new anchor.
    """

    def __init__(
        self,
        profile: Optional[dict] = None,
        exec_graph: Optional[dict] = None,
        gpu: Optional[dict] = None,
        model: Optional[dict] = None,
        topology: Optional[dict] = None,
        *,
        audit_rate: float = 0.05,
        error_budget: float = 0.01,
        audit_window: int = 20,
        max_interp_radius: float = 0.12,
        max_extrap_radius: float = 0.02,
        max_single_anchor_radius: float = 0.01,
        max_neighbors: int = 8,
        seed: int = 42,
    ):
        self.profile = profile if isinstance(profile, dict) else {}
        self.exec_graph = exec_graph if isinstance(exec_graph, dict) else {}
        self.gpu = gpu if isinstance(gpu, dict) else {}
        self.model = model if isinstance(model, dict) else {}
        self.topology = topology if isinstance(topology, dict) else {}

        self.knots = extract_discontinuity_knots(
            profile=self.profile,
            exec_graph=self.exec_graph,
            gpu=self.gpu,
            model=self.model,
            topology=self.topology,
        )
        self.knot_count = int(self.knots["knot_count"])

        self.audit_rate = max(0.0, min(1.0, float(audit_rate)))
        self.error_budget = max(1e-6, float(error_budget))
        self.audit_window = max(1, int(audit_window))
        self.max_interp_radius = max(0.0, float(max_interp_radius))
        self.max_extrap_radius = max(0.0, float(max_extrap_radius))
        self.max_single_anchor_radius = max(0.0, float(max_single_anchor_radius))
        self.max_neighbors = max(1, int(max_neighbors))
        self.seed = int(seed)

        self._audit_rng = random.Random(self.seed)
        self._lock = threading.Lock()
        self._cells: Dict[Tuple[Any, ...], _SmoothCell] = {}

        # Accounting & audit telemetry
        self.total_queries = 0
        self.surrogate_hits = 0
        self.exact_calls = 0
        self.audit_count = 0
        self.auto_fallback_count = 0
        self._audit_errors: List[float] = []
        self.fallback_events: List[Dict[str, Any]] = []

    def regime_key(self, features: Dict[str, Any]) -> Tuple[Any, ...]:
        """Compute discrete regime cell key `(mode, bucket_id, tbo_on, qr_on, spec_on, oneshot_bucket, wave_tier)`.

        Queries on opposite sides of any discontinuity knot are guaranteed to map to
        different keys and can never share anchors or interpolate across boundaries.
        """
        dec_seqs = max(0, int(features.get("dec_seqs", 0) or 0))
        dec_seqs_rank = max(0, int(features.get("dec_seqs_rank", dec_seqs) or 0))
        pf_tokens = max(0, int(features.get("pf_tokens", 0) or 0))
        pf_tok_rank = max(0, int(features.get("pf_tok_rank", pf_tokens) or 0))
        dec_q_len = max(1, int(features.get("dec_q_len", 1) or 1))
        raw_tokens_rank = int(
            features.get("raw_tokens_rank", dec_seqs_rank * dec_q_len + pf_tok_rank) or 0
        )
        padded_tokens_rank = int(features.get("padded_tokens_rank", raw_tokens_rank) or 0)
        graph_mode = str(features.get("graph_mode", "eager") or "eager").lower()
        use_mtp = bool(features.get("use_mtp", False))
        skew_explicit = features.get("skew_factor") is not None
        rank_spread = int(features.get("rank_spread", 0) or 0)

        is_pure_decode = bool(features.get("is_pure_decode", dec_seqs > 0 and pf_tokens == 0))
        is_mixed = bool(features.get("is_mixed", dec_seqs > 0 and pf_tokens > 0))
        phase = "decode" if is_pure_decode else ("mixed" if is_mixed else "prefill")
        skew_tag = "xs" if skew_explicit else "as"
        mode = f"{phase}:{graph_mode}:{skew_tag}:r{rank_spread}"

        # 1. HIP Graph / Capture Bucket knot isolation
        buckets: Tuple[int, ...] = self.knots["hip_graph_buckets"]
        if graph_mode in ("full_graph", "piecewise") and padded_tokens_rank > 0:
            if padded_tokens_rank in buckets:
                bucket_id = int(padded_tokens_rank)
            else:
                bucket_id = int(bisect.bisect_left(buckets, max(1, raw_tokens_rank)))
                # Distinguish above-max-bucket eager/unpadded queries using negative sentinel
                if raw_tokens_rank > buckets[-1]:
                    bucket_id = -1
        else:
            # Even in eager mode, partition by capture bucket interval so opposite sides never mix
            if raw_tokens_rank <= 0:
                bucket_id = 0
            elif raw_tokens_rank > buckets[-1]:
                bucket_id = -(len(buckets) + 1)
            else:
                idx = bisect.bisect_left(buckets, raw_tokens_rank)
                bucket_id = -(idx + 1)

        # 2. TBO / DBO activation threshold knot isolation
        tbo_on_cfg = bool(self.knots["tbo_enabled"])
        dbo_on_cfg = bool(self.knots["dbo_enabled"])
        tbo_min_bs = int(self.knots["tbo_min_batch_size"])
        dbo_tok_thresh = int(self.knots["dbo_decode_token_threshold"])
        if dbo_on_cfg and not tbo_on_cfg:
            tbo_on = bool(raw_tokens_rank >= dbo_tok_thresh)
        elif tbo_min_bs > 0:
            tbo_on = bool((dec_seqs_rank + (1 if pf_tok_rank > 0 else 0)) >= tbo_min_bs)
        else:
            tbo_on = False

        # 3. QuickReduce & One-to-Two stage byte threshold knot isolation
        hidden_dim = int(self.knots["hidden_dim"])
        if "comm_bytes" in features and features["comm_bytes"] is not None:
            ar_bytes = max(0, int(features["comm_bytes"]))
        else:
            ar_bytes = max(0, int(max(1, padded_tokens_rank) * hidden_dim * 2))
        one_to_two_thresh = int(self.knots["one_to_two_stage_threshold_bytes"])
        qr_thresh = int(self.knots["quick_reduce_threshold_bytes"])
        qr_on = (1 if ar_bytes >= one_to_two_thresh else 0) | (2 if ar_bytes >= qr_thresh else 0)

        # 4. Speculative decoding disable_by_batch_size knot isolation
        spec_disable_bs = int(self.knots["spec_disable_by_batch_size"])
        over_spec_disable = bool(spec_disable_bs > 0 and dec_seqs_rank > spec_disable_bs)
        spec_on = (1 if use_mtp else 0) | (2 if over_spec_disable else 0)

        # 5. OneShot P2P byte/CU threshold buckets (e.g. 256 KiB / 512 KiB)
        oneshot_thresholds: Tuple[int, ...] = self.knots["oneshot_p2p_thresholds_bytes"]
        # Use bisect_left so value == threshold stays in lower `<=` bucket, matching cycle_oracle.py
        oneshot_bucket = int(bisect.bisect_left(oneshot_thresholds, ar_bytes))

        # 6. CU wave quantization step tier (both attention & GEMM/FFN CTA wave boundaries)
        cus = int(self.knots["cu_wave_step"])
        head_groups = int(self.knots["head_groups"])
        gemm_bm = int(self.knots["gemm_bm"])
        if dec_seqs_rank > 0:
            q_tile_mult = max(1, int(math.ceil(dec_q_len / 4.0)))
            est_attn_ctas = max(1, dec_seqs_rank * q_tile_mult * head_groups)
        elif pf_tok_rank > 0:
            est_attn_ctas = max(1, int(math.ceil(pf_tok_rank / 128.0)) * head_groups)
        else:
            est_attn_ctas = 1
        attn_wave = int((est_attn_ctas - 1) // cus)
        est_gemm_ctas = max(1, int(math.ceil(max(1, raw_tokens_rank) / float(gemm_bm))) * max(1, int(math.ceil(hidden_dim / 128.0))))
        gemm_wave = int((est_gemm_ctas - 1) // cus)
        wave_tier = attn_wave * 1024 + gemm_wave

        return (mode, bucket_id, tbo_on, qr_on, spec_on, oneshot_bucket, wave_tier)

    @staticmethod
    def _feature_coords(features: Dict[str, Any]) -> Tuple[float, ...]:
        dec_seqs_rank = float(max(0, int(features.get("dec_seqs_rank", features.get("dec_seqs", 0)) or 0)))
        pf_tok_rank = float(max(0, int(features.get("pf_tok_rank", features.get("pf_tokens", 0)) or 0)))
        avg_dec_kv = float(max(0.0, float(features.get("avg_dec_kv", 0.0) or 0.0)))
        avg_pf_kv = float(max(0.0, float(features.get("avg_pf_kv", 0.0) or 0.0)))
        skew_raw = features.get("skew_factor")
        skew_num = 0.0 if skew_raw is None else float(skew_raw)
        return (dec_seqs_rank, pf_tok_rank, avg_dec_kv, avg_pf_kv, skew_num)

    @staticmethod
    def _extract_components(result: Dict[str, Any]) -> Dict[str, float]:
        comps: Dict[str, float] = {}
        for k in _COMPONENT_KEYS:
            val = result.get(k, 0.0)
            comps[k] = float(val) if val is not None else 0.0
        # Ensure gpu_ms and step_ms are populated consistently even for minimal stub dicts.
        if comps["gpu_ms"] == 0.0:
            sum_parts = comps["proj_ms"] + comps["attn_ms"] + comps["ffn_ms"] + comps["glue_ms"] + comps["comm_ms"]
            if sum_parts > 0.0:
                comps["gpu_ms"] = sum_parts
        if comps["step_ms"] == 0.0 and comps["gpu_ms"] > 0.0:
            comps["step_ms"] = comps["gpu_ms"]
        return comps

    @staticmethod
    def _rel_diff(a: float, b: float) -> float:
        denom = max(abs(a), abs(b), 1e-9)
        return abs(a - b) / denom

    def _predict_from_cell(
        self, cell: _SmoothCell, coords: Tuple[float, ...]
    ) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, Any]], bool]:
        """Return `(predicted_components, template_result, exact_anchor_match)`.

        Returns `(None, None, False)` when query is outside interpolation radius or would
        extrapolate beyond `max_extrap_radius`.
        """
        anchors = cell.anchors
        if not anchors:
            return None, None, False

        ndim = len(coords)
        best_dist = float("inf")
        dists: List[Tuple[float, _Anchor]] = []

        for anc in anchors:
            # L_inf relative distance guarantees strict bounding along every active axis
            d_inf = 0.0
            d_l2_sq = 0.0
            for i in range(ndim):
                q_i = coords[i]
                a_i = anc.coords[i]
                if q_i == 0.0 and a_i == 0.0:
                    continue
                rd = self._rel_diff(q_i, a_i)
                if rd > d_inf:
                    d_inf = rd
                d_l2_sq += rd * rd
            if d_inf <= 1e-9:
                return dict(anc.components), anc.result, True
            if d_inf < best_dist:
                best_dist = d_inf
            dists.append((math.sqrt(d_l2_sq), anc))

        # Single-anchor cell: allow only tightly local neighborhood; otherwise acquire exact anchor.
        if len(anchors) == 1:
            if best_dist <= self.max_single_anchor_radius:
                anc = anchors[0]
                return dict(anc.components), anc.result, False
            return None, None, False

        # Reject out-of-range extrapolation beyond configured radius
        for i in range(ndim):
            q_i = coords[i]
            lo_i = cell.lo[i]
            hi_i = cell.hi[i]
            if q_i < lo_i:
                overshoot = self._rel_diff(q_i, lo_i)
                if overshoot > self.max_extrap_radius:
                    return None, None, False
            elif q_i > hi_i:
                overshoot = self._rel_diff(q_i, hi_i)
                if overshoot > self.max_extrap_radius:
                    return None, None, False

        # Reject queries too far from any exact anchor
        if best_dist > self.max_interp_radius:
            return None, None, False

        # Fast path: exact 1D piecewise linear interpolation when only 1 axis varies
        varying_axes = [i for i in range(ndim) if abs(cell.hi[i] - cell.lo[i]) > 1e-9]
        if len(varying_axes) == 1:
            ax = varying_axes[0]
            qv = coords[ax]
            lo_anc: Optional[_Anchor] = None
            hi_anc: Optional[_Anchor] = None
            for anc in anchors:
                av = anc.coords[ax]
                if av <= qv and (lo_anc is None or av > lo_anc.coords[ax]):
                    lo_anc = anc
                if av >= qv and (hi_anc is None or av < hi_anc.coords[ax]):
                    hi_anc = anc
            if lo_anc is not None and hi_anc is not None and hi_anc.coords[ax] > lo_anc.coords[ax]:
                alpha = (qv - lo_anc.coords[ax]) / (hi_anc.coords[ax] - lo_anc.coords[ax])
                pred = {
                    k: (1.0 - alpha) * lo_anc.components[k] + alpha * hi_anc.components[k]
                    for k in _COMPONENT_KEYS
                }
                tpl = lo_anc.result if alpha <= 0.5 else hi_anc.result
                return pred, tpl, False

        # Multi-dimensional smooth cell: bounded IDW strictly over anchors within max_interp_radius
        eligible = []
        for d_l2, anc in dists:
            d_inf = 0.0
            for i in range(ndim):
                q_i = coords[i]
                a_i = anc.coords[i]
                if q_i == 0.0 and a_i == 0.0:
                    continue
                rd = self._rel_diff(q_i, a_i)
                if rd > d_inf:
                    d_inf = rd
            if d_inf <= self.max_interp_radius:
                eligible.append((d_l2, anc))
        if not eligible:
            return None, None, False
        eligible.sort(key=lambda pair: pair[0])
        chosen = eligible[: self.max_neighbors]
        eps = 1e-12
        weights = [1.0 / (d * d + eps) for d, _ in chosen]
        w_sum = sum(weights)
        pred = {}
        for k in _COMPONENT_KEYS:
            pred[k] = sum(w * anc.components[k] for w, (_, anc) in zip(weights, chosen)) / w_sum
        return pred, chosen[0][1].result, False

    @staticmethod
    def _assemble_prediction(template: Dict[str, Any], pred_components: Dict[str, float]) -> Dict[str, Any]:
        out = dict(template)
        # Update only keys that already existed in the exact result (preserving caller schema).
        for k in _COMPONENT_KEYS:
            if k in out:
                out[k] = float(pred_components[k])
        # Always keep step_ms and gpu_ms synchronized if present.
        if "step_ms" in out:
            out["step_ms"] = max(0.0, float(pred_components["step_ms"]))
        if "gpu_ms" in out:
            out["gpu_ms"] = max(0.0, float(pred_components["gpu_ms"]))
        return out

    def query(
        self,
        features: Dict[str, Any],
        exact_fn: Callable[[], Dict[str, Any]],
        components_fn: Optional[Callable[[Dict[str, Any]], Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """Evaluate step via piecewise surrogate, auditing `audit_rate` of hits against `exact_fn`."""
        key = self.regime_key(features)
        coords = self._feature_coords(features)

        with self._lock:
            self.total_queries += 1
            cell = self._cells.get(key)
            if cell is None:
                cell = _SmoothCell(key=key, recent_errors=deque(maxlen=self.audit_window))
                self._cells[key] = cell

            if not cell.tripped:
                pred_comps, template, _is_exact_match = self._predict_from_cell(cell, coords)
            else:
                pred_comps, template = None, None

            if pred_comps is not None and template is not None:
                self.surrogate_hits += 1
                cell.hits += 1
                do_audit = self.audit_rate > 0.0 and (self._audit_rng.random() < self.audit_rate)
                if not do_audit:
                    return self._assemble_prediction(template, pred_comps)
                # Audited surrogate hit: fall through outside lock to run exact_fn.
                self.audit_count += 1
                cell.audits += 1
                self.exact_calls += 1
                is_audit = True
            else:
                self.exact_calls += 1
                is_audit = False

        # Run exact oracle outside lock so concurrent evaluations stay parallel.
        exact_res = exact_fn()
        raw_comps = components_fn(exact_res) if components_fn is not None else exact_res
        exact_comps = self._extract_components(raw_comps)

        with self._lock:
            cell.add_anchor(coords, exact_comps, dict(exact_res))
            if is_audit and pred_comps is not None:
                exact_step = exact_comps["step_ms"]
                pred_step = float(pred_comps["step_ms"])
                if abs(exact_step) > 1e-12:
                    rel_err = abs(pred_step - exact_step) / abs(exact_step)
                else:
                    rel_err = 0.0 if abs(pred_step) <= 1e-12 else 1.0
                self._audit_errors.append(rel_err)
                cell.recent_errors.append(rel_err)
                win_p95 = _percentile(list(cell.recent_errors), 95.0)
                if rel_err > self.error_budget or win_p95 > self.error_budget:
                    if not cell.tripped:
                        cell.tripped = True
                        reason = (
                            f"single_err_pct={rel_err * 100.0:.4f}"
                            if rel_err > self.error_budget
                            else f"window_p95_pct={win_p95 * 100.0:.4f}"
                        )
                        cell.trip_reason = reason
                        self.auto_fallback_count += 1
                        self.fallback_events.append({
                            "cell_key": [str(x) for x in key],
                            "reason": reason,
                            "rel_err_pct": round(rel_err * 100.0, 4),
                            "window_p95_pct": round(win_p95 * 100.0, 4),
                            "coords": [round(x, 4) for x in coords],
                        })
        return exact_res

    def get_cell_for_features(self, features: Dict[str, Any]) -> Optional[_SmoothCell]:
        key = self.regime_key(features)
        with self._lock:
            return self._cells.get(key)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            p95_err_pct = _percentile(self._audit_errors, 95.0) * 100.0 if self._audit_errors else 0.0
            max_err_pct = max(self._audit_errors) * 100.0 if self._audit_errors else 0.0
            return {
                "total_queries": int(self.total_queries),
                "surrogate_hits": int(self.surrogate_hits),
                "exact_calls": int(self.exact_calls),
                "audit_count": int(self.audit_count),
                "audit_rate": float(self.audit_rate),
                "audit_p95_err_pct": round(p95_err_pct, 4),
                "audit_max_err_pct": round(max_err_pct, 4),
                "auto_fallback_count": int(self.auto_fallback_count),
                "knot_count": int(self.knot_count),
                "cell_count": len(self._cells),
                "tripped_cell_count": sum(1 for c in self._cells.values() if c.tripped),
                "anchor_count": sum(len(c.anchors) for c in self._cells.values()),
                "hit_rate_pct": round(100.0 * self.surrogate_hits / max(1, self.total_queries), 2),
                "fallback_events": list(self.fallback_events),
            }

    def build_disclosure(self) -> Dict[str, Any]:
        """Build structured `hsim.execution_disclosure.v1` record for M3 surrogate execution."""
        stats = self.get_stats()
        err_budget_pct = round(self.error_budget * 100.0, 4)
        severity = (
            "major"
            if (stats["auto_fallback_count"] > 0 or stats["audit_max_err_pct"] > err_budget_pct)
            else "info"
        )
        summary = (
            f"L4 分段代理模型（M3）已启用：隔离 {stats['knot_count']} 个不连续拐点，"
            f"命中 {stats['surrogate_hits']}/{stats['total_queries']} ({stats['hit_rate_pct']}%)，"
            f"精确审计 {stats['audit_count']} 次（P95={stats['audit_p95_err_pct']}% / "
            f"Max={stats['audit_max_err_pct']}%），熔断回退 {stats['auto_fallback_count']} 次"
        )
        entry = execution_disclosure(
            "L4",
            CODE_L4_M3_PIECEWISE_SURROGATE,
            "approximation",
            summary,
            severity=severity,
            direction="uncertain",
            affects=["step_latency", "ttft", "tpot", "throughput"],
            quantification={
                "policy": "M3",
                "error_budget_pct": err_budget_pct,
                "total_queries": stats["total_queries"],
                "surrogate_hits": stats["surrogate_hits"],
                "exact_calls": stats["exact_calls"],
                "audit_count": stats["audit_count"],
                "audit_rate": stats["audit_rate"],
                "audit_p95_err_pct": stats["audit_p95_err_pct"],
                "audit_max_err_pct": stats["audit_max_err_pct"],
                "auto_fallback_count": stats["auto_fallback_count"],
                "knot_count": stats["knot_count"],
                "cell_count": stats["cell_count"],
                "tripped_cell_count": stats["tripped_cell_count"],
                "anchor_count": stats["anchor_count"],
                "hit_rate_pct": stats["hit_rate_pct"],
            },
            source="modules/serving/src/step_surrogate.py PiecewiseStepSurrogate",
        )
        # Attach `layer` and `summary` aliases alongside canonical `stage` and `detail`.
        entry["layer"] = "L4"
        entry["summary"] = summary
        return entry
