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
_N_COMPS = len(_COMPONENT_KEYS)
_IDX_PROJ = 0
_IDX_ATTN = 1
_IDX_FFN = 2
_IDX_GLUE = 3
_IDX_COMM = 4
_IDX_GPU = 5
_IDX_HOST_PREP = 6
_IDX_DISPATCH = 7
_IDX_DP_SYNC = 8
_IDX_STEP = 9
_CONTINUOUS_KEYS = ("dec_seqs_rank", "pf_tok_rank", "avg_dec_kv", "avg_pf_kv", "skew_num")
_bisect_left = bisect.bisect_left
_EPS_EXACT = 1e-9
_IDW_EPS = 1e-12


def _build_exact_out(
    result: Dict[str, Any], comps: Tuple[float, ...]
) -> Tuple[Dict[str, Any], Tuple[Tuple[str, int], ...]]:
    out = result.copy()
    present: List[Tuple[str, int]] = []
    for idx, k in enumerate(_COMPONENT_KEYS):
        if k in out:
            v = comps[idx]
            if idx == _IDX_STEP or idx == _IDX_GPU:
                if v < 0.0:
                    v = 0.0
            out[k] = v
            present.append((k, idx))
    return out, tuple(present)


def _write_pred_to_template(
    template: Dict[str, Any],
    present_keys: Tuple[Tuple[str, int], ...],
    comps: Tuple[float, ...],
) -> Dict[str, Any]:
    out = template.copy()
    for k, idx in present_keys:
        v = comps[idx]
        if (idx == _IDX_STEP or idx == _IDX_GPU) and v < 0.0:
            v = 0.0
        out[k] = v
    return out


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


@dataclass(slots=True)
class _Anchor:
    coords: Tuple[float, ...]
    components: Tuple[float, ...]
    result: Dict[str, Any]
    exact_out: Dict[str, Any]
    present_keys: Tuple[Tuple[str, int], ...]
    c0: float
    c1: float
    c2: float
    c3: float
    c4: float


class _SmoothCell:
    __slots__ = (
        "key",
        "anchors",
        "exact_map",
        "rows_1d",
        "rows_2d",
        "lo",
        "hi",
        "lo0", "lo1", "lo2", "lo3", "lo4",
        "hi0", "hi1", "hi2", "hi3", "hi4",
        "varying_axis",
        "var_ax_a",
        "var_ax_b",
        "recent_errors",
        "tripped",
        "trip_reason",
        "hits",
        "audits",
    )

    def __init__(self, key: Tuple[Any, ...], recent_errors: deque) -> None:
        self.key = key
        self.anchors: List[_Anchor] = []
        self.exact_map: Dict[Tuple[float, ...], _Anchor] = {}
        self.rows_1d: List[Tuple[float, Tuple[float, ...], _Anchor]] = []
        self.rows_2d: List[Tuple[float, float, int, Tuple[float, ...], _Anchor]] = []
        self.lo: List[float] = []
        self.hi: List[float] = []
        self.lo0 = self.lo1 = self.lo2 = self.lo3 = self.lo4 = 0.0
        self.hi0 = self.hi1 = self.hi2 = self.hi3 = self.hi4 = 0.0
        self.varying_axis: int = -1  # -1: none, 0..4: single varying axis, -2: 2D/multi-axis
        self.var_ax_a: int = -1
        self.var_ax_b: int = -1
        self.recent_errors = recent_errors
        self.tripped = False
        self.trip_reason = ""
        self.hits = 0
        self.audits = 0

    def _rebuild_fast_rows(self) -> None:
        lo0, lo1, lo2, lo3, lo4 = self.lo0, self.lo1, self.lo2, self.lo3, self.lo4
        hi0, hi1, hi2, hi3, hi4 = self.hi0, self.hi1, self.hi2, self.hi3, self.hi4
        v_axes: List[int] = []
        if hi0 - lo0 > _EPS_EXACT: v_axes.append(0)
        if hi1 - lo1 > _EPS_EXACT: v_axes.append(1)
        if hi2 - lo2 > _EPS_EXACT: v_axes.append(2)
        if hi3 - lo3 > _EPS_EXACT: v_axes.append(3)
        if hi4 - lo4 > _EPS_EXACT: v_axes.append(4)
        nv = len(v_axes)
        if nv == 0:
            self.varying_axis = -1
            self.var_ax_a = -1
            self.var_ax_b = -1
            self.rows_1d = []
            self.rows_2d = []
        elif nv == 1:
            ax = v_axes[0]
            self.varying_axis = ax
            self.var_ax_a = ax
            self.var_ax_b = -1
            self.rows_1d = [(anc.coords[ax], anc.components, anc) for anc in self.anchors]
            self.rows_2d = []
        elif nv == 2:
            a, b = v_axes[0], v_axes[1]
            self.varying_axis = -2
            self.var_ax_a = a
            self.var_ax_b = b
            self.rows_1d = []
            self.rows_2d = [
                (anc.coords[a], anc.coords[b], idx, anc.components, anc)
                for idx, anc in enumerate(self.anchors)
            ]
        else:
            self.varying_axis = -2
            self.var_ax_a = -1
            self.var_ax_b = -1
            self.rows_1d = []
            self.rows_2d = []

    def add_anchor(
        self,
        coords: Tuple[float, ...],
        components: Tuple[float, ...],
        result: Dict[str, Any],
    ) -> None:
        c0, c1, c2, c3, c4 = coords
        exact_out, present_keys = _build_exact_out(result, components)
        new_anc = _Anchor(
            coords=coords,
            components=components,
            result=result,
            exact_out=exact_out,
            present_keys=present_keys,
            c0=c0, c1=c1, c2=c2, c3=c3, c4=c4,
        )
        # Fast O(1) update on exact coordinate match.
        if coords in self.exact_map:
            old_anc = self.exact_map[coords]
            self.exact_map[coords] = new_anc
            anchors = self.anchors
            for idx in range(len(anchors)):
                if anchors[idx] is old_anc:
                    anchors[idx] = new_anc
                    self._rebuild_fast_rows()
                    return
        # Check near-exact coordinate match so audited corrections take effect.
        anchors = self.anchors
        for idx, existing in enumerate(anchors):
            if (
                abs(existing.c0 - c0) <= _EPS_EXACT
                and abs(existing.c1 - c1) <= _EPS_EXACT
                and abs(existing.c2 - c2) <= _EPS_EXACT
                and abs(existing.c3 - c3) <= _EPS_EXACT
                and abs(existing.c4 - c4) <= _EPS_EXACT
            ):
                self.exact_map.pop(existing.coords, None)
                self.exact_map[coords] = new_anc
                anchors[idx] = new_anc
                self._rebuild_fast_rows()
                return

        anchors.append(new_anc)
        self.exact_map[coords] = new_anc
        if not self.lo:
            self.lo = [c0, c1, c2, c3, c4]
            self.hi = [c0, c1, c2, c3, c4]
            self.lo0 = self.hi0 = c0
            self.lo1 = self.hi1 = c1
            self.lo2 = self.hi2 = c2
            self.lo3 = self.hi3 = c3
            self.lo4 = self.hi4 = c4
            self.varying_axis = -1
            self.var_ax_a = -1
            self.var_ax_b = -1
        else:
            prev_lo0, prev_lo1, prev_lo2, prev_lo3, prev_lo4 = self.lo0, self.lo1, self.lo2, self.lo3, self.lo4
            prev_hi0, prev_hi1, prev_hi2, prev_hi3, prev_hi4 = self.hi0, self.hi1, self.hi2, self.hi3, self.hi4
            if c0 < self.lo0: self.lo0 = c0
            elif c0 > self.hi0: self.hi0 = c0
            if c1 < self.lo1: self.lo1 = c1
            elif c1 > self.hi1: self.hi1 = c1
            if c2 < self.lo2: self.lo2 = c2
            elif c2 > self.hi2: self.hi2 = c2
            if c3 < self.lo3: self.lo3 = c3
            elif c3 > self.hi3: self.hi3 = c3
            if c4 < self.lo4: self.lo4 = c4
            elif c4 > self.hi4: self.hi4 = c4
            lo_hi_changed = (
                self.lo0 != prev_lo0 or self.hi0 != prev_hi0
                or self.lo1 != prev_lo1 or self.hi1 != prev_hi1
                or self.lo2 != prev_lo2 or self.hi2 != prev_hi2
                or self.lo3 != prev_lo3 or self.hi3 != prev_hi3
                or self.lo4 != prev_lo4 or self.hi4 != prev_hi4
            )
            if lo_hi_changed:
                self.lo[0], self.hi[0] = self.lo0, self.hi0
                self.lo[1], self.hi[1] = self.lo1, self.hi1
                self.lo[2], self.hi[2] = self.lo2, self.hi2
                self.lo[3], self.hi[3] = self.lo3, self.hi3
                self.lo[4], self.hi[4] = self.lo4, self.hi4
                self._rebuild_fast_rows()
            elif self.varying_axis >= 0:
                self.rows_1d.append((coords[self.varying_axis], components, new_anc))
            elif self.var_ax_b >= 0:
                self.rows_2d.append((coords[self.var_ax_a], coords[self.var_ax_b], len(anchors) - 1, components, new_anc))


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

        # Precompute hot-path knot constants to avoid repeated dict lookups per query.
        self._buckets: Tuple[int, ...] = self.knots["hip_graph_buckets"]
        self._buckets_set = frozenset(self._buckets)
        self._n_buckets = len(self._buckets)
        self._max_bucket = self._buckets[-1]
        self._tbo_on_cfg = bool(self.knots["tbo_enabled"])
        self._dbo_on_cfg = bool(self.knots["dbo_enabled"])
        self._tbo_min_bs = int(self.knots["tbo_min_batch_size"])
        self._dbo_tok_thresh = int(self.knots["dbo_decode_token_threshold"])
        self._hidden_dim = int(self.knots["hidden_dim"])
        self._one_to_two_thresh = int(self.knots["one_to_two_stage_threshold_bytes"])
        self._qr_thresh = int(self.knots["quick_reduce_threshold_bytes"])
        self._spec_disable_bs = int(self.knots["spec_disable_by_batch_size"])
        self._oneshot_thresholds: Tuple[int, ...] = self.knots["oneshot_p2p_thresholds_bytes"]
        self._cus = int(self.knots["cu_wave_step"])
        self._head_groups = int(self.knots["head_groups"])
        self._gemm_bm = int(self.knots["gemm_bm"])
        self._gemm_n_blocks = max(1, (self._hidden_dim + 127) // 128)
        self._max_bucket_neg = -(self._n_buckets + 1)
        self._dbo_mode = self._dbo_on_cfg and not self._tbo_on_cfg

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
        fget = features.get
        dec_seqs = fget("dec_seqs") or 0
        if dec_seqs < 0: dec_seqs = 0
        dec_seqs_rank = fget("dec_seqs_rank")
        if dec_seqs_rank is None:
            dec_seqs_rank = dec_seqs
        elif dec_seqs_rank < 0:
            dec_seqs_rank = 0
        pf_tokens = fget("pf_tokens") or 0
        if pf_tokens < 0: pf_tokens = 0
        pf_tok_rank = fget("pf_tok_rank")
        if pf_tok_rank is None:
            pf_tok_rank = pf_tokens
        elif pf_tok_rank < 0:
            pf_tok_rank = 0
        dec_q_len = fget("dec_q_len") or 1
        if dec_q_len < 1: dec_q_len = 1

        raw_tokens_rank = fget("raw_tokens_rank")
        if raw_tokens_rank is None:
            raw_tokens_rank = dec_seqs_rank * dec_q_len + pf_tok_rank
        padded_tokens_rank = fget("padded_tokens_rank")
        if padded_tokens_rank is None:
            padded_tokens_rank = raw_tokens_rank

        graph_mode_raw = fget("graph_mode")
        if graph_mode_raw is None or graph_mode_raw == "":
            graph_mode = "eager"
        elif graph_mode_raw == "full_graph" or graph_mode_raw == "piecewise" or graph_mode_raw == "eager":
            graph_mode = graph_mode_raw
        else:
            graph_mode = str(graph_mode_raw).lower()

        use_mtp = bool(fget("use_mtp", False))
        skew_explicit = fget("skew_factor") is not None
        rank_spread = int(fget("rank_spread") or 0)

        is_pure_decode = fget("is_pure_decode")
        if is_pure_decode is None:
            is_pure_decode = dec_seqs > 0 and pf_tokens == 0
        if is_pure_decode:
            phase = 0
        else:
            is_mixed = fget("is_mixed")
            if is_mixed is None:
                is_mixed = dec_seqs > 0 and pf_tokens > 0
            phase = 1 if is_mixed else 2
        mode = (phase, graph_mode, skew_explicit, rank_spread)

        # 1. HIP Graph / Capture Bucket knot isolation
        buckets = self._buckets
        if (graph_mode == "full_graph" or graph_mode == "piecewise") and padded_tokens_rank > 0:
            if padded_tokens_rank in self._buckets_set:
                bucket_id = int(padded_tokens_rank)
            elif raw_tokens_rank > self._max_bucket:
                bucket_id = -1
            else:
                bucket_id = _bisect_left(buckets, raw_tokens_rank if raw_tokens_rank > 1 else 1)
        else:
            if raw_tokens_rank <= 0:
                bucket_id = 0
            elif raw_tokens_rank > self._max_bucket:
                bucket_id = self._max_bucket_neg
            else:
                bucket_id = -(_bisect_left(buckets, raw_tokens_rank) + 1)

        # 2. TBO / DBO activation threshold knot isolation
        if self._dbo_mode:
            tbo_on = raw_tokens_rank >= self._dbo_tok_thresh
        elif self._tbo_min_bs > 0:
            tbo_on = (dec_seqs_rank + (1 if pf_tok_rank > 0 else 0)) >= self._tbo_min_bs
        else:
            tbo_on = False

        # 3. QuickReduce & One-to-Two stage byte threshold knot isolation
        hidden_dim = self._hidden_dim
        cb = fget("comm_bytes")
        if cb is not None:
            ar_bytes = cb if cb > 0 else 0
        else:
            pt = padded_tokens_rank if padded_tokens_rank > 1 else 1
            ar_bytes = pt * hidden_dim * 2
        qr_on = (1 if ar_bytes >= self._one_to_two_thresh else 0) | (2 if ar_bytes >= self._qr_thresh else 0)

        # 4. Speculative decoding disable_by_batch_size knot isolation
        spec_disable_bs = self._spec_disable_bs
        over_spec_disable = spec_disable_bs > 0 and dec_seqs_rank > spec_disable_bs
        spec_on = (1 if use_mtp else 0) | (2 if over_spec_disable else 0)

        # 5. OneShot P2P byte/CU threshold buckets (e.g. 256 KiB / 512 KiB)
        # Use bisect_left so value == threshold stays in lower `<=` bucket, matching cycle_oracle.py
        oneshot_bucket = _bisect_left(self._oneshot_thresholds, ar_bytes)

        # 6. CU wave quantization step tier (both attention & GEMM/FFN CTA wave boundaries)
        cus = self._cus
        if dec_seqs_rank > 0:
            q_tile_mult = (dec_q_len + 3) // 4
            est_attn_ctas = dec_seqs_rank * q_tile_mult * self._head_groups
            if est_attn_ctas < 1: est_attn_ctas = 1
        elif pf_tok_rank > 0:
            est_attn_ctas = ((pf_tok_rank + 127) // 128) * self._head_groups
            if est_attn_ctas < 1: est_attn_ctas = 1
        else:
            est_attn_ctas = 1
        attn_wave = (est_attn_ctas - 1) // cus
        rt = raw_tokens_rank if raw_tokens_rank > 1 else 1
        gemm_bm = self._gemm_bm
        est_gemm_ctas = ((rt + gemm_bm - 1) // gemm_bm) * self._gemm_n_blocks
        gemm_wave = (est_gemm_ctas - 1) // cus
        wave_tier = attn_wave * 1024 + gemm_wave

        return (mode, bucket_id, tbo_on, qr_on, spec_on, oneshot_bucket, wave_tier)

    @staticmethod
    def _feature_coords(features: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
        fget = features.get
        dsr = fget("dec_seqs_rank")
        if dsr is None:
            dsr = fget("dec_seqs") or 0
        ptr = fget("pf_tok_rank")
        if ptr is None:
            ptr = fget("pf_tokens") or 0
        adk = fget("avg_dec_kv") or 0.0
        apk = fget("avg_pf_kv") or 0.0
        sk = fget("skew_factor")
        return (
            float(dsr) if dsr > 0 else 0.0,
            float(ptr) if ptr > 0 else 0.0,
            float(adk) if adk > 0.0 else 0.0,
            float(apk) if apk > 0.0 else 0.0,
            0.0 if sk is None else float(sk),
        )

    @staticmethod
    def _extract_components(result: Dict[str, Any]) -> Tuple[float, ...]:
        rget = result.get
        p = float(rget("proj_ms") or 0.0)
        a = float(rget("attn_ms") or 0.0)
        f = float(rget("ffn_ms") or 0.0)
        gl = float(rget("glue_ms") or 0.0)
        cm = float(rget("comm_ms") or 0.0)
        gp = float(rget("gpu_ms") or 0.0)
        hp = float(rget("host_prep_ms") or 0.0)
        dp = float(rget("dispatch_ms") or 0.0)
        ds = float(rget("dp_sync_ms") or 0.0)
        st = float(rget("step_ms") or 0.0)
        if gp == 0.0:
            sum_parts = p + a + f + gl + cm
            if sum_parts > 0.0:
                gp = sum_parts
        if st == 0.0 and gp > 0.0:
            st = gp
        return (p, a, f, gl, cm, gp, hp, dp, ds, st)

    @staticmethod
    def _rel_diff(a: float, b: float) -> float:
        denom = abs(a)
        ab = abs(b)
        if ab > denom:
            denom = ab
        if denom < 1e-9:
            denom = 1e-9
        return abs(a - b) / denom

    def _predict_from_cell(
        self, cell: _SmoothCell, coords: Tuple[float, float, float, float, float]
    ) -> Tuple[Optional[Tuple[float, ...]], Optional[_Anchor], bool]:
        """Return `(predicted_components_tuple, template_anchor, exact_anchor_match)`.

        Returns `(None, None, False)` when query is outside interpolation radius or would
        extrapolate beyond `max_extrap_radius`.
        """
        anchors = cell.anchors
        n_anchors = len(anchors)
        if n_anchors == 0:
            return None, None, False

        # O(1) fast path: exact coordinate match
        ex = cell.exact_map.get(coords)
        if ex is not None:
            return ex.components, ex, True

        q0, q1, q2, q3, q4 = coords
        max_interp = self.max_interp_radius
        max_extrap = self.max_extrap_radius

        # Fast single-anchor path
        if n_anchors == 1:
            anc = anchors[0]
            max_single = self.max_single_anchor_radius
            d_inf = 0.0
            a0, a1, a2, a3, a4 = anc.c0, anc.c1, anc.c2, anc.c3, anc.c4
            if q0 != a0:
                den = q0 if q0 >= a0 else a0
                if den < 1e-9: den = 1e-9
                rd = (q0 - a0 if q0 > a0 else a0 - q0) / den
                if rd > d_inf: d_inf = rd
            if q1 != a1:
                den = q1 if q1 >= a1 else a1
                if den < 1e-9: den = 1e-9
                rd = (q1 - a1 if q1 > a1 else a1 - q1) / den
                if rd > d_inf: d_inf = rd
            if q2 != a2:
                den = q2 if q2 >= a2 else a2
                if den < 1e-9: den = 1e-9
                rd = (q2 - a2 if q2 > a2 else a2 - q2) / den
                if rd > d_inf: d_inf = rd
            if q3 != a3:
                den = q3 if q3 >= a3 else a3
                if den < 1e-9: den = 1e-9
                rd = (q3 - a3 if q3 > a3 else a3 - q3) / den
                if rd > d_inf: d_inf = rd
            if q4 != a4:
                aq = q4 if q4 >= 0.0 else -q4
                aa = a4 if a4 >= 0.0 else -a4
                den = aq if aq >= aa else aa
                if den < 1e-9: den = 1e-9
                rd = (q4 - a4 if q4 > a4 else a4 - q4) / den
                if rd > d_inf: d_inf = rd
            if d_inf <= _EPS_EXACT:
                return anc.components, anc, True
            if d_inf <= max_single:
                return anc.components, anc, False
            return None, None, False

        # O(1) out-of-range extrapolation rejection before scanning anchors
        lo0, lo1, lo2, lo3, lo4 = cell.lo0, cell.lo1, cell.lo2, cell.lo3, cell.lo4
        hi0, hi1, hi2, hi3, hi4 = cell.hi0, cell.hi1, cell.hi2, cell.hi3, cell.hi4
        if q0 < lo0:
            den = lo0 if lo0 > 1e-9 else 1e-9
            ov = (lo0 - q0) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        elif q0 > hi0:
            den = q0 if q0 > 1e-9 else 1e-9
            ov = (q0 - hi0) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        if q1 < lo1:
            den = lo1 if lo1 > 1e-9 else 1e-9
            ov = (lo1 - q1) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        elif q1 > hi1:
            den = q1 if q1 > 1e-9 else 1e-9
            ov = (q1 - hi1) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        if q2 < lo2:
            den = lo2 if lo2 > 1e-9 else 1e-9
            ov = (lo2 - q2) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        elif q2 > hi2:
            den = q2 if q2 > 1e-9 else 1e-9
            ov = (q2 - hi2) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        if q3 < lo3:
            den = lo3 if lo3 > 1e-9 else 1e-9
            ov = (lo3 - q3) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        elif q3 > hi3:
            den = q3 if q3 > 1e-9 else 1e-9
            ov = (q3 - hi3) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        if q4 < lo4:
            aq = -q4 if q4 < 0.0 else q4
            al = -lo4 if lo4 < 0.0 else lo4
            den = aq if aq >= al else al
            if den < 1e-9: den = 1e-9
            ov = (lo4 - q4) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False
        elif q4 > hi4:
            aq = -q4 if q4 < 0.0 else q4
            ah = -hi4 if hi4 < 0.0 else hi4
            den = aq if aq >= ah else ah
            if den < 1e-9: den = 1e-9
            ov = (q4 - hi4) / den
            if ov > _EPS_EXACT and ov > max_extrap: return None, None, False

        # Ultra-fast 1D piecewise linear interpolation when only 1 axis varies
        ax = cell.varying_axis
        if ax >= 0:
            aligned = (
                (ax == 0 or abs(q0 - lo0) <= _EPS_EXACT)
                and (ax == 1 or abs(q1 - lo1) <= _EPS_EXACT)
                and (ax == 2 or abs(q2 - lo2) <= _EPS_EXACT)
                and (ax == 3 or abs(q3 - lo3) <= _EPS_EXACT)
                and (ax == 4 or abs(q4 - lo4) <= _EPS_EXACT)
            )
            if aligned:
                qv = coords[ax]
                aq = -qv if qv < 0.0 else qv
                lo_anc: Optional[_Anchor] = None
                hi_anc: Optional[_Anchor] = None
                lo_c: Optional[Tuple[float, ...]] = None
                hi_c: Optional[Tuple[float, ...]] = None
                lo_v = 0.0
                hi_v = 0.0
                best_rd = float("inf")
                for av, comps, anc in cell.rows_1d:
                    if av == qv:
                        return comps, anc, True
                    aa = -av if av < 0.0 else av
                    den = aq if aq >= aa else aa
                    if den < 1e-9: den = 1e-9
                    rd = (qv - av if qv > av else av - qv) / den
                    if rd <= _EPS_EXACT:
                        return comps, anc, True
                    if rd < best_rd:
                        best_rd = rd
                    if av < qv:
                        if lo_anc is None or av > lo_v:
                            lo_anc = anc
                            lo_c = comps
                            lo_v = av
                    else:
                        if hi_anc is None or av < hi_v:
                            hi_anc = anc
                            hi_c = comps
                            hi_v = av
                if best_rd > max_interp:
                    return None, None, False
                if lo_anc is not None and hi_anc is not None and lo_c is not None and hi_c is not None and hi_v > lo_v:
                    alpha = (qv - lo_v) / (hi_v - lo_v)
                    oma = 1.0 - alpha
                    pred = (
                        oma * lo_c[0] + alpha * hi_c[0],
                        oma * lo_c[1] + alpha * hi_c[1],
                        oma * lo_c[2] + alpha * hi_c[2],
                        oma * lo_c[3] + alpha * hi_c[3],
                        oma * lo_c[4] + alpha * hi_c[4],
                        oma * lo_c[5] + alpha * hi_c[5],
                        oma * lo_c[6] + alpha * hi_c[6],
                        oma * lo_c[7] + alpha * hi_c[7],
                        oma * lo_c[8] + alpha * hi_c[8],
                        oma * lo_c[9] + alpha * hi_c[9],
                    )
                    tpl_anc = lo_anc if alpha <= 0.5 else hi_anc
                    return pred, tpl_anc, False

        # Fast 2D bounded IDW path when exactly 2 axes vary (common decode/prefill cell)
        ax_a = cell.var_ax_a
        ax_b = cell.var_ax_b
        eligible: List[Tuple[float, int, Tuple[float, ...], _Anchor]] = []
        if ax_b >= 0 and (
            (ax_a == 0 or ax_b == 0 or abs(q0 - lo0) <= _EPS_EXACT)
            and (ax_a == 1 or ax_b == 1 or abs(q1 - lo1) <= _EPS_EXACT)
            and (ax_a == 2 or ax_b == 2 or abs(q2 - lo2) <= _EPS_EXACT)
            and (ax_a == 3 or ax_b == 3 or abs(q3 - lo3) <= _EPS_EXACT)
            and (ax_a == 4 or ax_b == 4 or abs(q4 - lo4) <= _EPS_EXACT)
        ):
            qa = coords[ax_a]
            qb = coords[ax_b]
            aqa = -qa if qa < 0.0 else qa
            aqb = -qb if qb < 0.0 else qb
            for va, vb, tie_id, comps, anc in cell.rows_2d:
                if qa == va:
                    da = 0.0
                else:
                    ava = -va if va < 0.0 else va
                    den = aqa if aqa >= ava else ava
                    if den < 1e-9: den = 1e-9
                    da = (qa - va if qa > va else va - qa) / den
                    if da > max_interp:
                        continue
                if qb == vb:
                    db = 0.0
                else:
                    avb = -vb if vb < 0.0 else vb
                    den = aqb if aqb >= avb else avb
                    if den < 1e-9: den = 1e-9
                    db = (qb - vb if qb > vb else vb - qb) / den
                    if db > max_interp:
                        continue
                if da <= _EPS_EXACT and db <= _EPS_EXACT:
                    return comps, anc, True
                eligible.append((da * da + db * db, tie_id, comps, anc))
        else:
            # General multi-dimensional smooth cell: single-pass L_inf filter + bounded IDW
            for tie_id, anc in enumerate(anchors):
                d_l2_sq = 0.0
                a0 = anc.c0
                if q0 != a0:
                    den = q0 if q0 >= a0 else a0
                    if den < 1e-9: den = 1e-9
                    rd = (q0 - a0 if q0 > a0 else a0 - q0) / den
                    if rd > max_interp: continue
                    d_inf = rd
                    d_l2_sq = rd * rd
                else:
                    d_inf = 0.0
                a1 = anc.c1
                if q1 != a1:
                    den = q1 if q1 >= a1 else a1
                    if den < 1e-9: den = 1e-9
                    rd = (q1 - a1 if q1 > a1 else a1 - q1) / den
                    if rd > max_interp: continue
                    if rd > d_inf: d_inf = rd
                    d_l2_sq += rd * rd
                a2 = anc.c2
                if q2 != a2:
                    den = q2 if q2 >= a2 else a2
                    if den < 1e-9: den = 1e-9
                    rd = (q2 - a2 if q2 > a2 else a2 - q2) / den
                    if rd > max_interp: continue
                    if rd > d_inf: d_inf = rd
                    d_l2_sq += rd * rd
                a3 = anc.c3
                if q3 != a3:
                    den = q3 if q3 >= a3 else a3
                    if den < 1e-9: den = 1e-9
                    rd = (q3 - a3 if q3 > a3 else a3 - q3) / den
                    if rd > max_interp: continue
                    if rd > d_inf: d_inf = rd
                    d_l2_sq += rd * rd
                a4 = anc.c4
                if q4 != a4:
                    aq = q4 if q4 >= 0.0 else -q4
                    aa = a4 if a4 >= 0.0 else -a4
                    den = aq if aq >= aa else aa
                    if den < 1e-9: den = 1e-9
                    rd = (q4 - a4 if q4 > a4 else a4 - q4) / den
                    if rd > max_interp: continue
                    if rd > d_inf: d_inf = rd
                    d_l2_sq += rd * rd
                if d_inf <= _EPS_EXACT:
                    return anc.components, anc, True
                eligible.append((d_l2_sq, tie_id, anc.components, anc))

        if not eligible:
            return None, None, False

        n_el = len(eligible)
        if n_el == 1:
            return eligible[0][2], eligible[0][3], False

        if n_el > 2:
            eligible.sort()
        elif eligible[1][0] < eligible[0][0]:
            eligible[0], eligible[1] = eligible[1], eligible[0]

        max_nb = self.max_neighbors
        chosen = eligible[:max_nb] if n_el > max_nb else eligible

        s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = s8 = s9 = 0.0
        w_sum = 0.0
        for d_l2_sq, _tid, c, _anc in chosen:
            w = 1.0 / (d_l2_sq + _IDW_EPS)
            w_sum += w
            s0 += w * c[0]
            s1 += w * c[1]
            s2 += w * c[2]
            s3 += w * c[3]
            s4 += w * c[4]
            s5 += w * c[5]
            s6 += w * c[6]
            s7 += w * c[7]
            s8 += w * c[8]
            s9 += w * c[9]
        inv_w = 1.0 / w_sum
        pred = (
            s0 * inv_w,
            s1 * inv_w,
            s2 * inv_w,
            s3 * inv_w,
            s4 * inv_w,
            s5 * inv_w,
            s6 * inv_w,
            s7 * inv_w,
            s8 * inv_w,
            s9 * inv_w,
        )
        return pred, chosen[0][3], False

    @staticmethod
    def _assemble_prediction(template: Dict[str, Any], pred_components: Any) -> Dict[str, Any]:
        out = template.copy()
        if isinstance(pred_components, tuple):
            for idx, k in enumerate(_COMPONENT_KEYS):
                if k in out:
                    v = pred_components[idx]
                    if (idx == _IDX_STEP or idx == _IDX_GPU) and v < 0.0:
                        v = 0.0
                    out[k] = v
        else:
            for k in _COMPONENT_KEYS:
                if k in out:
                    out[k] = float(pred_components[k])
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
                pred_comps = None
                tpl_anc = None
                is_exact_match = False
            elif not cell.tripped:
                pred_comps, tpl_anc, is_exact_match = self._predict_from_cell(cell, coords)
            else:
                pred_comps = None
                tpl_anc = None
                is_exact_match = False

            if pred_comps is not None and tpl_anc is not None:
                self.surrogate_hits += 1
                cell.hits += 1
                do_audit = self.audit_rate > 0.0 and (self._audit_rng.random() < self.audit_rate)
                if not do_audit:
                    if is_exact_match:
                        return tpl_anc.exact_out.copy()
                    return _write_pred_to_template(tpl_anc.result, tpl_anc.present_keys, pred_comps)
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
            cell.add_anchor(coords, exact_comps, exact_res.copy())
            if is_audit and pred_comps is not None:
                exact_step = exact_comps[_IDX_STEP]
                pred_step = pred_comps[_IDX_STEP]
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
