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
    "static_routing_distribution",
    "nic_switch_firmware_opaque",
    "kv_block_fragmentation_sampled",
)
_OPTIMISTIC_CODE_TOKENS = (
    "signal_pre_body_hoisted",
    "canonical_flat_va",
    "compute_srd_va_anchor",
    "peer_binding_uniform",
    "no_dynamic_va_trace",
    "steady_clock_no_thermal_throttle",
    "isolated_fabric_no_bg_traffic",
)
_PESSIMISTIC_CODE_TOKENS = (
    "flydsl_persistent_split",
    "signal_not_deduped",
    "dropped_branch_ops",
)

# P0 static offline image-extraction boundary disclosure codes (design §2.7)
CODE_STATIC_ROUTING_DISTRIBUTION = "l4.static_routing_distribution"
CODE_STEADY_CLOCK_NO_THERMAL_THROTTLE = "l1.steady_clock_no_thermal_throttle"
CODE_ISOLATED_FABRIC_NO_BG_TRAFFIC = "l1.isolated_fabric_no_bg_traffic"
CODE_NIC_SWITCH_FIRMWARE_OPAQUE = "l1.nic_switch_firmware_opaque"
CODE_JIT_SPECIALIZATION_RUNTIME = "l2.jit_specialization_runtime_determined"
CODE_KV_BLOCK_FRAGMENTATION_SAMPLED = "l4.kv_block_fragmentation_sampled"
CODE_TBO_HEURISTIC_OVERLAP_065 = "l4.tbo_heuristic_overlap_065"
CODE_CATALOG_V1_COMPAT_UPGRADE = "l2.catalog_v1_compat_upgrade"

STATIC_BOUNDARY_CODES = (
    CODE_STATIC_ROUTING_DISTRIBUTION,
    CODE_STEADY_CLOCK_NO_THERMAL_THROTTLE,
    CODE_ISOLATED_FABRIC_NO_BG_TRAFFIC,
    CODE_NIC_SWITCH_FIRMWARE_OPAQUE,
    CODE_JIT_SPECIALIZATION_RUNTIME,
    CODE_KV_BLOCK_FRAGMENTATION_SAMPLED,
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


def build_static_boundary_disclosures(
    source: str = "image_ingest",
    *,
    include_tbo_065: bool = False,
) -> List[Dict[str, Any]]:
    """Build the standard P0 static offline image-extraction boundary disclosures (design §2.7)."""
    entries = [
        disclosure(
            "L4",
            CODE_STATIC_ROUTING_DISTRIBUTION,
            "approximation",
            "Dynamic MoE token routing skew and EPLB rebalancing depend on live traffic; static image extraction cannot capture runtime routing.",
            affects=["moe_dispatch", "moe_combine", "moe_fmoe"],
            source=source,
            severity="major",
            direction="uncertain",
        ),
        disclosure(
            "L1",
            CODE_STEADY_CLOCK_NO_THERMAL_THROTTLE,
            "scope_limit",
            "Simulation assumes steady nominal clock without transient SMU DVFS/TDP thermal throttling or power noise.",
            affects=["all_kernels", "latency", "throughput"],
            source=source,
            severity="info",
            direction="optimistic",
        ),
        disclosure(
            "L1",
            CODE_ISOLATED_FABRIC_NO_BG_TRAFFIC,
            "scope_limit",
            "Simulation models an isolated interconnect fabric without multi-tenant background congestion, ECMP hash collisions, or transient PFC/ECN.",
            affects=["xgmi", "rdma", "p99_latency"],
            source=source,
            severity="info",
            direction="optimistic",
        ),
        disclosure(
            "L1",
            CODE_NIC_SWITCH_FIRMWARE_OPAQUE,
            "approximation",
            "Closed NIC/switch firmware behaviors (ACK coalescing, adaptive routing, buffer thresholds) are not recoverable from container images.",
            affects=["rdma", "sharp", "collective_tail_latency"],
            source=source,
            severity="major",
            direction="uncertain",
        ),
        disclosure(
            "L2",
            CODE_JIT_SPECIALIZATION_RUNTIME,
            "fallback",
            "Runtime-triggered JIT kernel specializations depend on live input shapes and driver state; untriggered kernels require Tier-2 backfill.",
            affects=["jit_kernels", "kernel_binding"],
            source=source,
            severity="critical",
            direction="uncertain",
        ),
        disclosure(
            "L4",
            CODE_KV_BLOCK_FRAGMENTATION_SAMPLED,
            "sampling",
            "Dynamic KV cache block fragmentation and prefix-cache hit rates depend on live request lifetimes and eviction order.",
            affects=["paged_attention", "mla_decode", "kv_xfer"],
            source=source,
            severity="major",
            direction="uncertain",
        ),
    ]
    if include_tbo_065:
        entries.append(
            disclosure(
                "L4",
                CODE_TBO_HEURISTIC_OVERLAP_065,
                "heuristic",
                "Stream/event overlap graph unavailable; falling back to heuristic 0.65 micro-overlap factor.",
                affects=["shared_expert_overlap", "tbo_sbo"],
                quantification={"fallback_overlap_factor": 0.65},
                source=source,
                severity="major",
                direction="uncertain",
            )
        )
    return entries
