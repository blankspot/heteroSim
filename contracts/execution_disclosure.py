"""Unified disclosure record of biases, heuristics, fallbacks and gap compensations
introduced anywhere in the L4 -> L3 -> L2 -> L1 simulation chain.

Every stage appends entries with the same shape so the final E2E report (and each
stage report) can state *what* was approximated, *how much* was compensated, and
*where* the decision came from. Purely data; zero imports from other modules.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

SCHEMA = "hsim.execution_disclosure.v1"
VALID_STAGES = ("L4", "L3", "L2", "L1")
VALID_KINDS = (
    "bias",  # a real fidelity deviation with direction/magnitude (e.g. dropped ops, duplicate traffic)
    "heuristic",  # rule-of-thumb mapping not derived from a real run
    "fallback",  # real source missing, substituted by lower-fidelity source
    "approximation",  # simplified physical/semantic model
    "sampling",  # discrete sampling of a continuous workload space
    "gap_compensation",  # explicit difference filled to match a target budget
    "scope_limit",  # coverage boundary (e.g. decode-only)
)
VALID_SEVERITIES = ("critical", "major", "info")
VALID_DIRECTIONS = ("optimistic", "pessimistic", "uncertain")

_CRITICAL_CODE_TOKENS = (
    "synthetic_fallback",
    "internode_co_missing",
    "signal_pre_body_hoisted",
    "dropped_branch_ops",
    "rule_spec_dag_fallback",
    "backend_runtime_determined",
    "basis_mismatch",
)
_MAJOR_CODE_TOKENS = (
    "canonical_flat_va",
    "compute_srd_va_anchor",
    "launch_geometry",
    "flydsl_persistent_split",
    "tbo_heuristic",
    "no_dynamic_va_trace",
)
_OPTIMISTIC_CODE_TOKENS = (
    "signal_pre_body_hoisted",
    "canonical_flat_va",
    "compute_srd_va_anchor",
    "peer_binding_uniform",
    "no_dynamic_va_trace",
)
_PESSIMISTIC_CODE_TOKENS = (
    "flydsl_persistent_split",
    "signal_not_deduped",
    "dropped_branch_ops",
)


def infer_severity(kind: str, code: str = "") -> str:
    kd = str(kind or "").lower().strip()
    cl = str(code or "").lower()
    if kd == "bias" or any(tok in cl for tok in _CRITICAL_CODE_TOKENS):
        return "critical"
    if kd in ("fallback", "heuristic", "gap_compensation") or any(tok in cl for tok in _MAJOR_CODE_TOKENS):
        return "major"
    return "info"


def infer_direction(kind: str, code: str = "") -> str:
    cl = str(code or "").lower()
    if any(tok in cl for tok in _OPTIMISTIC_CODE_TOKENS):
        return "optimistic"
    if any(tok in cl for tok in _PESSIMISTIC_CODE_TOKENS):
        return "pessimistic"
    return "uncertain"


def disclosure(
    stage: str,
    code: str,
    kind: str,
    detail: str,
    *,
    affects: Optional[Iterable[str]] = None,
    quantification: Optional[Dict[str, Any]] = None,
    source: str = "",
    severity: str = "",
    direction: str = "",
) -> Dict[str, Any]:
    """Build one disclosure entry (schema-validated, no silent coercion)."""
    st = str(stage or "").upper().strip()
    if st not in VALID_STAGES:
        raise ValueError(f"invalid disclosure stage {stage!r}; expected one of {VALID_STAGES}")
    kd = str(kind or "").lower().strip()
    if kd not in VALID_KINDS:
        raise ValueError(f"invalid disclosure kind {kind!r}; expected one of {VALID_KINDS}")
    sev_raw = str(severity or "").lower().strip()
    if sev_raw:
        if sev_raw not in VALID_SEVERITIES:
            raise ValueError(f"invalid disclosure severity {severity!r}; expected one of {VALID_SEVERITIES}")
        sev = sev_raw
    else:
        sev = infer_severity(kd, str(code))
    dir_raw = str(direction or "").lower().strip()
    if dir_raw:
        if dir_raw not in VALID_DIRECTIONS:
            raise ValueError(f"invalid disclosure direction {direction!r}; expected one of {VALID_DIRECTIONS}")
        dirn = dir_raw
    else:
        dirn = infer_direction(kd, str(code))
    return {
        "schema": SCHEMA,
        "stage": st,
        "code": str(code),
        "kind": kd,
        "severity": sev,
        "direction": dirn,
        "detail": str(detail),
        "affects": [str(a) for a in (affects or [])],
        "quantification": dict(quantification or {}),
        "source": str(source),
    }


def merge_disclosures(*groups: Optional[Iterable[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Concatenate disclosure groups, keeping the first entry for duplicate codes."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for group in groups:
        if not group:
            continue
        if isinstance(group, dict) and isinstance(group.get("entries"), list):
            group = group["entries"]  # accept a summarized dict directly
        for entry in group:
            if not isinstance(entry, dict):
                continue
            key = (str(entry.get("stage") or ""), str(entry.get("code") or ""))
            if key in seen:
                continue
            seen.add(key)
            out.append(entry)
    return out


def summarize_disclosures(entries: Optional[Iterable[Dict[str, Any]]]) -> Dict[str, Any]:
    """Return a report-ready summary grouped by stage, kind, severity, and direction."""
    merged_raw = merge_disclosures(entries)
    merged: List[Dict[str, Any]] = []
    by_stage: Dict[str, int] = {s: 0 for s in VALID_STAGES}
    by_kind: Dict[str, int] = {}
    by_severity: Dict[str, int] = {s: 0 for s in VALID_SEVERITIES}
    by_direction: Dict[str, int] = {d: 0 for d in VALID_DIRECTIONS}
    for e in merged_raw:
        ec = dict(e)
        if not ec.get("severity"):
            ec["severity"] = infer_severity(str(ec.get("kind") or ""), str(ec.get("code") or ""))
        if not ec.get("direction"):
            ec["direction"] = infer_direction(str(ec.get("kind") or ""), str(ec.get("code") or ""))
        st = str(ec.get("stage") or "").upper()
        if st in by_stage:
            by_stage[st] += 1
        kd = str(ec.get("kind") or "")
        if kd:
            by_kind[kd] = by_kind.get(kd, 0) + 1
        sv = str(ec.get("severity") or "")
        if sv in by_severity:
            by_severity[sv] += 1
        dr = str(ec.get("direction") or "")
        if dr in by_direction:
            by_direction[dr] += 1
        merged.append(ec)
    return {
        "schema": SCHEMA,
        "count": len(merged),
        "by_stage": by_stage,
        "by_kind": by_kind,
        "by_severity": by_severity,
        "by_direction": by_direction,
        "entries": merged,
    }
