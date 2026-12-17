"""
modules/microarch/python/fabric_topology.py — SystemTopology -> L1 C++ fabric route table.

Bridges the die-aware L1-memio router (`memio._RouteCache`, shared with `simulate_memio`) into the
kernel-level microarchitecture engine: `heterosim_cpu --fabric-topology <json>` consumes the exported
route table so that every *remote* `LD/ST/ATOMIC` issued by a `.htr` kernel is evaluated on its real
per-(src_gpu, dst_gpu) path (xGMI3 peer link, or IOD -> PCIe -> NIC -> Leaf -> (Spine) -> Leaf -> NIC
-> PCIe -> IOD) with per-link FIFO queueing, credit windows, ECN marking, DCQCN rate control and PFC
pause, and the resulting completion cycle is fed back into the kernel memory scoreboard.

This replaces the scalar `--fabric-feedback <bw,lat,credit,mtu>` approximation, which applied one
aggregate link to every remote request regardless of its target GPU.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from contracts import SystemTopology

from .memio import _RouteCache, _dcqcn_params

SCHEMA = "hsim.fabric_routes.v1"


def _hop(edge: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(edge.get("link_id", "")),
        "kind": str(edge.get("kind", "")),
        "src": str(edge.get("src", "")),
        "dst": str(edge.get("dst", "")),
        "bw_gbps": float(edge.get("bandwidth_gbps", 0.0) or 0.0),
        "latency_us": float(edge.get("latency_us", 0.0) or 0.0),
        "credit_bytes": int(edge.get("credit_bytes", 0) or 0),
        "mtu_bytes": int(edge.get("mtu_bytes", 4096) or 4096),
        "count": int(edge.get("count", 1) or 1),
    }


def fabric_params(topology: Optional[SystemTopology] = None,
                  dcqcn: Optional[bool] = None,
                  pfc: Optional[bool] = None,
                  ecn_delay_us: float = 5.0) -> Dict[str, Any]:
    """Map the calibrated L1-memio DCQCN/PFC knobs onto `TopologyFabricParams` (C++ side)."""
    use_dcqcn, cfg = _dcqcn_params(topology, dcqcn)
    emin = float(cfg.get("ecn_min_us", 0.0) or 0.0)
    if emin <= 0.0:
        emin = float(ecn_delay_us)
    emax = float(cfg.get("ecn_max_us", 0.0) or 0.0)
    if emax <= emin:
        emax = emin + max(1e-6, abs(emin) * 3.0)
    use_pfc = bool(cfg.get("pfc_enable", 1)) if pfc is None else bool(pfc)
    return {
        "dcqcn": bool(use_dcqcn),
        "pfc": bool(use_pfc),
        "ecn_min_us": emin,
        "ecn_max_us": emax,
        "ecn_max_prob": float(cfg.get("ecn_max_prob", 0.5) or 0.5),
        "cnp_interval_us": float(cfg.get("cnp_interval_us", 1.0) or 1.0),
        "ai_rate_frac": float(cfg.get("ai_rate_frac", 0.02) or 0.02),
        "min_rate_frac": float(cfg.get("min_rate_frac", 0.15) or 0.15),
        "alpha": float(cfg.get("alpha", 0.5) or 0.5),
        "pfc_quantum_us": float(cfg.get("pfc_quantum_us", 0.5) or 0.5),
        "pfc_headroom_frac": 0.25,
    }


def build_route_table(topology: SystemTopology,
                      gpus: Optional[int] = None,
                      protocol: str = "auto",
                      params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Route every ordered (src_gpu, dst_gpu) pair with the L1-memio router and emit a route table."""
    rc = _RouteCache(topology)
    n = int(gpus if gpus is not None else topology.gpus)
    routes: List[Dict[str, Any]] = []
    for s in range(n):
        for d in range(n):
            if s == d:
                continue
            edges = rc.route(s, d, protocol=protocol, msg_id=f"fabric-{s}-{d}")
            hops = [_hop(e) for e in (edges or []) if float(e.get("bandwidth_gbps", 0.0) or 0.0) > 0.0]
            if hops:
                routes.append({"src": s, "dst": d, "hops": hops})
    return {
        "schema": SCHEMA,
        "gpus": n,
        "arch": str((topology.metadata or {}).get("arch", "")) or str(getattr(topology, "arch", "")),
        "params": params if params is not None else fabric_params(topology),
        "routes": routes,
    }


def write_fabric_topology(path: str, topology: SystemTopology, **kwargs: Any) -> Dict[str, Any]:
    """Materialize the route table JSON consumed by `heterosim_cpu --fabric-topology`."""
    table = build_route_table(topology, **kwargs)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    return table
