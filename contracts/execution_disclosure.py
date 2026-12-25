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


def disclosure(
    stage: str,
    code: str,
    kind: str,
    detail: str,
    *,
    affects: Optional[Iterable[str]] = None,
    quantification: Optional[Dict[str, Any]] = None,
    source: str = "",
) -> Dict[str, Any]:
    """Build one disclosure entry (schema-validated, no silent coercion)."""
    st = str(stage or "").upper().strip()
    if st not in VALID_STAGES:
        raise ValueError(f"invalid disclosure stage {stage!r}; expected one of {VALID_STAGES}")
    kd = str(kind or "").lower().strip()
    if kd not in VALID_KINDS:
        raise ValueError(f"invalid disclosure kind {kind!r}; expected one of {VALID_KINDS}")
    return {
        "schema": SCHEMA,
        "stage": st,
        "code": str(code),
        "kind": kd,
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
    """Return a report-ready summary grouped by stage and kind."""
    merged = merge_disclosures(entries)
    by_stage: Dict[str, int] = {s: 0 for s in VALID_STAGES}
    by_kind: Dict[str, int] = {}
    for e in merged:
        st = str(e.get("stage") or "").upper()
        if st in by_stage:
            by_stage[st] += 1
        kd = str(e.get("kind") or "")
        if kd:
            by_kind[kd] = by_kind.get(kd, 0) + 1
    return {
        "schema": SCHEMA,
        "count": len(merged),
        "by_stage": by_stage,
        "by_kind": by_kind,
        "entries": merged,
    }
