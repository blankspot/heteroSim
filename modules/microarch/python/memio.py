"""
modules/microarch/python/memio.py — L1-memio submodule (per-Die memory + fabric/network).

Consumes `SystemTopology` plus `MemRequestStream` / `FabricMessageStream` and evaluates:
  - Per-XCD L2 slice bandwidth and per-IOD HBM stack/channel bandwidth (mem requests)
  - Die-to-die SDF, xGMI3 scale-up and NIC/leaf/spine RDMA scale-out paths
  - Flow-level FIFO/processor-sharing model (default) and packet-level store-and-forward
    model with link credit flow control, ECN/PFC-style congestion metrics
  - Per-link utilization / queueing / credit stalls / ECN marks and per-Die traffic

The module is intentionally free of operator/collective semantics: L2-io decides *what*
messages to send; L1-memio only decides *how long* they take on the die-aware fabric.
"""
from __future__ import annotations

import heapq
import math
import zlib
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

from contracts import (
    FabricMessageStream,
    IoPerfReport,
    MemRequestStream,
    SystemTopology,
)
from contracts.schemas import SCHEMA_VERSION

_ALL_KINDS = ("noc", "die", "xgmi", "pcie", "rdma")
_XGMI_KINDS = ("die", "noc", "xgmi")
_RDMA_KINDS = ("die", "noc", "pcie", "rdma")


def _percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return float(s[idx])


def _same_node(topology: SystemTopology, a: int, b: int) -> bool:
    gpn = max(1, int(topology.gpus_per_node))
    return (int(a) // gpn) == (int(b) // gpn)


class _RouteCache:
    """Shortest-path router over the directed die graph (protocol-aware)."""

    def __init__(self, topology: SystemTopology):
        self.topology = topology
        self.edges = topology.directed_edges()
        self.by_id: Dict[str, Dict[str, Any]] = {e["link_id"]: e for e in self.edges}
        self.adj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in self.edges:
            self.adj[e["src"]].append(e)
        for src in self.adj:
            self.adj[src].sort(key=lambda x: x["link_id"])
        self._cache: Dict[Tuple[str, str, Tuple[str, ...]], Optional[List[Dict[str, Any]]]] = {}
        self.die_kind = {d.id: d.kind for d in topology.dies}
        self.die_gpu = {d.id: int(d.gpu_index) for d in topology.dies}
        self.nics_by_gpu: Dict[int, List[int]] = defaultdict(list)
        for d in topology.dies_by_kind("nic"):
            self.nics_by_gpu[int(d.gpu_index)].append(int(d.metadata.get("rail", 0)))
        for g in self.nics_by_gpu:
            self.nics_by_gpu[g] = sorted(set(self.nics_by_gpu[g]))
        self.xcd_to_iod: Dict[str, str] = {}
        for ln in topology.links:
            if ln.kind == "die" and self.die_kind.get(ln.src) == "xcd":
                self.xcd_to_iod[ln.src] = ln.dst

    def direct_edge(self, src: str, dst: str, kind: str = "") -> Optional[Dict[str, Any]]:
        for e in self.adj.get(src, []):
            if e["dst"] == dst and (not kind or e["kind"] == kind):
                return e
        return None

    def dijkstra(self, start: str, goal: str, allowed: Tuple[str, ...]) -> Optional[List[Dict[str, Any]]]:
        key = (start, goal, allowed)
        if key in self._cache:
            return self._cache[key]
        if start == goal:
            self._cache[key] = []
            return []
        # cost tuple = (latency_us, hops) deterministic tie-break
        dist: Dict[str, Tuple[float, int]] = {start: (0.0, 0)}
        prev: Dict[str, Dict[str, Any]] = {}
        heap: List[Tuple[float, int, str]] = [(0.0, 0, start)]
        while heap:
            cost, hops, u = heapq.heappop(heap)
            if (cost, hops) > dist.get(u, (1e30, 1 << 30)):
                continue
            if u == goal:
                break
            for e in self.adj.get(u, []):
                if e["kind"] not in allowed:
                    continue
                nd = (cost + float(e["latency_us"]) + 1e-7, hops + 1)
                if nd < dist.get(e["dst"], (1e30, 1 << 30)):
                    dist[e["dst"]] = nd
                    prev[e["dst"]] = e
                    heapq.heappush(heap, (nd[0], nd[1], e["dst"]))
        if goal not in prev:
            self._cache[key] = None
            return None
        path: List[Dict[str, Any]] = []
        cur = goal
        while cur != start:
            e = prev[cur]
            path.append(e)
            cur = e["src"]
        path.reverse()
        self._cache[key] = path
        return path

    def _rail_for(self, msg_id: str, nics: List[int]) -> int:
        n = len(nics)
        if n <= 1:
            return nics[0] if nics else 0
        h = sum(ord(c) for c in str(msg_id)) if msg_id else 0
        return nics[h % n]

    def route(
        self,
        src_gpu: int,
        dst_gpu: int,
        protocol: str = "auto",
        msg_id: str = "",
        src_die: str = "",
        dst_die: str = "",
        rail_hint: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if src_die and dst_die:
            allowed = _ALL_KINDS if protocol in ("auto", "hybrid") else (
                _XGMI_KINDS if protocol == "xgmi" else _RDMA_KINDS
            )
            return self.dijkstra(src_die, dst_die, allowed) or []
        if int(src_gpu) == int(dst_gpu) and not src_die and not dst_die:
            return []
        src_iod = src_die or self.topology.gpu_iod_die(int(src_gpu))
        dst_iod = dst_die or self.topology.gpu_iod_die(int(dst_gpu))
        same = _same_node(self.topology, src_gpu, dst_gpu)
        want_rdma = (protocol == "rdma") or (protocol in ("auto", "hybrid") and not same)

        if not want_rdma:
            p = self.dijkstra(src_iod, dst_iod, _XGMI_KINDS)
            if p is not None:
                return p

        # RDMA path: IOD -> PCIe -> NIC(rail) -> leaf/spine -> NIC(rail) -> PCIe -> IOD
        nics_src = self.nics_by_gpu.get(int(src_gpu), [])
        nics_dst = self.nics_by_gpu.get(int(dst_gpu), [])
        if nics_src and nics_dst:
            rail = int(rail_hint) if (rail_hint is not None and int(rail_hint) in nics_src) else self._rail_for(msg_id, nics_src)
            if rail not in nics_dst:
                rail = nics_dst[0] if len(nics_dst) == 1 else self._rail_for(msg_id, nics_src)
            try:
                src_nic = self.topology.gpu_nic_die(int(src_gpu), rail)
                dst_nic = self.topology.gpu_nic_die(int(dst_gpu), rail)
                in_e = self.direct_edge(src_iod, src_nic, "pcie")
                out_e = self.direct_edge(dst_nic, dst_iod, "pcie")
                mid = self.dijkstra(src_nic, dst_nic, ("rdma",)) if src_nic != dst_nic else []
                if in_e and out_e and mid is not None:
                    return [in_e] + mid + [out_e]
            except KeyError:
                pass
        # Final fallback: generic route if protocol isn't strictly rdma
        if protocol != "rdma":
            p2 = self.dijkstra(src_iod, dst_iod, _ALL_KINDS)
            if p2 is not None:
                return p2
        return []


# ---------------------------------------------------------------------------
# Flow construction (memory + fabric)
# ---------------------------------------------------------------------------
def _virt_edge(link_id: str, kind: str, src: str, dst: str, bw_gbps: float, latency_us: float,
               mtu_bytes: int = 4096, credit_bytes: int = 0, **extra) -> Dict[str, Any]:
    d = {
        "link_id": link_id, "kind": kind, "src": src, "dst": dst,
        "bandwidth_gbps": float(bw_gbps), "raw_bandwidth_gbps": float(bw_gbps),
        "latency_us": float(latency_us), "wire_efficiency": 1.0, "mtu_bytes": int(mtu_bytes),
        "credit_bytes": int(credit_bytes), "count": 1, "protocol": kind,
    }
    d.update(extra)
    return d


def _build_flows(
    topology: SystemTopology,
    mem_stream: Optional[MemRequestStream],
    fabric_stream: Optional[FabricMessageStream],
    rc: _RouteCache,
) -> List[Dict[str, Any]]:
    flows: List[Dict[str, Any]] = []
    arch = (topology.metadata or {}).get("arch_spec", {}) or {}
    clock = float(arch.get("clock_ghz", 2.1) or 2.1)
    l2_bw_total = float(arch.get("l2_bw_gbps", 34406.0) or 34406.0)
    hbm_peak = float(arch.get("hbm_peak_gbps", 5300.0) or 5300.0)
    hbm_eff = float(arch.get("hbm_stream_eff", 0.85) or 0.85)
    hbm_lat_us = float(arch.get("hbm_lat_ns", 360.0) or 360.0) / 1000.0
    xcds = topology.dies_by_kind("xcd")
    iods_by_gpu: Dict[int, List[Any]] = defaultdict(list)
    xcds_by_gpu: Dict[int, List[Any]] = defaultdict(list)
    for d in xcds:
        xcds_by_gpu[int(d.gpu_index)].append(d)
    for d in topology.dies_by_kind("iod"):
        iods_by_gpu[int(d.gpu_index)].append(d)
    xcd_per_gpu = max(1, len(xcds_by_gpu.get(0, [])))
    iod_per_gpu = max(1, len(iods_by_gpu.get(0, [])))
    l2_bw_per_xcd = l2_bw_total / float(xcd_per_gpu)
    l2_lat_us = 65.0 / (clock * 1000.0)  # 65 clk @ clock
    hbm_bw_per_iod = hbm_peak * hbm_eff / float(iod_per_gpu)

    if fabric_stream is not None:
        for m in fabric_stream.messages:
            if m.size_bytes <= 0:
                continue
            if int(m.src_gpu) == int(m.dst_gpu) and not m.src_die and not m.dst_die:
                continue
            rail_hint = m.metadata.get("rail")
            edges = rc.route(
                int(m.src_gpu), int(m.dst_gpu), protocol=m.protocol or "auto",
                msg_id=m.msg_id, src_die=m.src_die, dst_die=m.dst_die,
                rail_hint=int(rail_hint) if rail_hint is not None else None,
            )
            if not edges:
                continue
            extra_us = 0.0
            if m.metadata.get("in_network_reduce"):
                arch = (topology.metadata or {}).get("arch_spec", {}) or {}
                extra_us += float(arch.get("switch_lat_us", 0.7) or 0.7)
            flows.append({
                "flow_id": f"msg:{m.msg_id}", "kind": "fabric", "msg_kind": m.kind,
                "size_bytes": int(m.size_bytes), "ready_us": float(m.ready_us),
                "edges": edges, "src_gpu": int(m.src_gpu), "dst_gpu": int(m.dst_gpu),
                "protocol": m.protocol, "phase": int(m.phase), "comm_id": m.comm_id,
                "metadata": dict(m.metadata), "extra_us": extra_us,
                "in_network_reduce": bool(m.metadata.get("in_network_reduce")),
                "rail": int(m.metadata.get("rail")) if m.metadata.get("rail") is not None else None,
            })

    if mem_stream is not None:
        for r in mem_stream.requests:
            total_bytes = int(r.bytes) * int(r.count)
            if total_bytes <= 0:
                continue
            src_gpu = int(r.source_gpu)
            src_die = r.source_die or (f"gpu{src_gpu}-xcd0" if xcds_by_gpu.get(src_gpu) else "")
            edges: List[Dict[str, Any]] = []
            virt_die_id = ""
            if r.target == "l2":
                xcd_die = src_die if src_die in rc.die_kind and rc.die_kind[src_die] == "xcd" else (
                    xcds_by_gpu.get(src_gpu, [None])[0].id if xcds_by_gpu.get(src_gpu) else ""
                )
                if not xcd_die:
                    continue
                edges = [_virt_edge(f"virt:l2:{xcd_die}", "l2", xcd_die, xcd_die, l2_bw_per_xcd, l2_lat_us,
                                    mtu_bytes=128, die_id=xcd_die, gpu_index=src_gpu)]
                virt_die_id = xcd_die
            elif r.target == "hbm":
                iod_die = ""
                if src_die in rc.die_kind and rc.die_kind[src_die] == "iod":
                    iod_die = src_die
                elif src_die in rc.xcd_to_iod:
                    iod_die = rc.xcd_to_iod[src_die]
                if not iod_die:
                    cand = iods_by_gpu.get(src_gpu, [])
                    if not cand:
                        continue
                    iod_die = cand[0].id
                # XCD -> home IOD die link carries the request traffic if source is an XCD.
                if src_die in rc.die_kind and rc.die_kind[src_die] == "xcd":
                    de = rc.direct_edge(src_die, iod_die, "die")
                    if de is not None:
                        edges.append(de)
                edges.append(_virt_edge(f"virt:hbm:{iod_die}", "hbm", iod_die, iod_die,
                                        hbm_bw_per_iod, hbm_lat_us, mtu_bytes=256,
                                        die_id=iod_die, gpu_index=src_gpu))
                virt_die_id = iod_die
            else:  # remote_gpu / remote_node
                dst_gpu = int(r.target_gpu)
                if dst_gpu < 0:
                    raise ValueError(f"MemRequest {r.req_id}: remote target requires target_gpu >= 0")
                protocol = str(r.metadata.get("protocol", "auto") or "auto")
                if dst_gpu != src_gpu:
                    src_iod = topology.gpu_iod_die(src_gpu)
                    pre: List[Dict[str, Any]] = []
                    if src_die and src_die in rc.die_kind and src_die != src_iod:
                        de = rc.direct_edge(src_die, src_iod, "die")
                        if de is not None:
                            pre.append(de)
                    if protocol == "auto":
                        same = _same_node(topology, src_gpu, dst_gpu)
                        protocol = "xgmi" if same else "rdma"
                    mid = rc.route(src_gpu, dst_gpu, protocol=protocol, msg_id=r.req_id,
                                   src_die=src_iod, dst_die=topology.gpu_iod_die(dst_gpu))
                    edges = pre + mid
            if not edges and r.target in ("remote_gpu", "remote_node"):
                continue
            flows.append({
                "flow_id": f"mem:{r.req_id}", "kind": "memory", "msg_kind": r.kind,
                "size_bytes": total_bytes, "ready_us": float(r.ready_us),
                "edges": edges, "src_gpu": src_gpu,
                "dst_gpu": int(r.target_gpu) if r.target_gpu >= 0 else src_gpu,
                "protocol": r.target, "phase": 0, "comm_id": r.op_id,
                "op_id": r.op_id, "virt_die_id": virt_die_id,
                "metadata": dict(r.metadata), "extra_us": 0.0,
            })
    flows.sort(key=lambda f: (f["ready_us"], f["flow_id"]))
    return flows


# ---------------------------------------------------------------------------
# Coherence & remote-atomic semantics (directory / snoop)
# ---------------------------------------------------------------------------
_COH_DEFAULTS = {
    "line_bytes": 128,
    "dir_lookup_lat_us": 0.030,
    "snoop_lat_us": 0.45,
    "inval_lat_us": 0.100,
    "dirty_recall_lat_us": 0.550,
    "atomic_local_lat_us": 0.120,
    "atomic_remote_lat_us": 0.650,
    "max_tracked_lines": 4096,
}


def _coherence_params(topology: SystemTopology) -> Dict[str, Any]:
    raw = ((topology.metadata or {}).get("io_calibration", {}) or {}).get("coherence", {}) or {}
    out = dict(_COH_DEFAULTS)
    for k, v in raw.items():
        if k in out and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
    return out


def _apply_coherence(
    topology: SystemTopology,
    mem_stream: Optional[MemRequestStream],
    flows: List[Dict[str, Any]],
    override: Optional[str] = None,
) -> Dict[str, Any]:
    """Model directory/snoop coherence and remote atomic transactions for MemRequestStream.

    Directory state is keyed by (home_gpu, cache line).  Read/write/atomic requests
    generate directory lookups, snoop probes, invalidations, dirty owner recalls and
    atomic RMW serialization; the resulting per-request penalty is added as flow
    `extra_us` and surfaced in report metadata under `coherence`.
    """
    cal = _coherence_params(topology)
    line_bytes = int(cal["line_bytes"])
    if override is not None and override not in ("auto", "none", "directory", "snoop"):
        raise ValueError(f"coherence protocol must be auto|none|directory|snoop, got {override!r}")
    stream_proto = str((mem_stream.metadata or {}).get("coherence_protocol", "auto") if mem_stream else "auto")
    if stream_proto == "auto":
        # Opt-in: default remains "none" unless calibration explicitly sets a default_protocol.
        _coh_cfg = ((topology.metadata or {}).get("io_calibration", {}) or {}).get("coherence", {}) or {}
        stream_proto = str(_coh_cfg.get("default_protocol", "none"))
    summary: Dict[str, Any] = {
        "enabled": False, "protocols": [], "line_bytes": line_bytes,
        "directory_lookups": 0, "snoops": 0, "snoop_broadcasts": 0,
        "invalidations": 0, "dirty_recalls": 0, "cache_line_accesses": 0,
        "remote_atomics": 0, "local_atomics": 0, "atomic_ops": 0,
        "coherence_penalty_us": 0.0, "atomic_penalty_us": 0.0,
        "tracked_lines": 0, "total_lines": 0,
    }
    if mem_stream is None or not mem_stream.requests:
        return summary
    flow_by_id = {f["flow_id"]: f for f in flows}
    state: Dict[Tuple[int, int], Dict[str, Any]] = {}
    max_lines = max(1, int(cal.get("max_tracked_lines", 4096)))
    n_gpus = max(1, int(topology.gpus))
    protocols_seen = set()

    def _line_penalty(proto: str, entry: Dict[str, Any], requester: str, is_write: bool) -> Tuple[float, Dict[str, int]]:
        ev = {"dir_lookup": 0, "snoops": 0, "snoop_bcast": 0, "inval": 0, "dirty": 0}
        pen = 0.0
        if proto == "directory":
            ev["dir_lookup"] = 1
            pen += float(cal["dir_lookup_lat_us"])
            if is_write:
                victims = set(entry["sharers"]) - {requester}
                if entry["owner"] and entry["owner"] != requester:
                    victims.add(entry["owner"])
                if victims:
                    ev["inval"] = len(victims)
                    pen += len(victims) * float(cal["inval_lat_us"])
                if entry["dirty"] and entry["owner"] and entry["owner"] != requester:
                    ev["dirty"] = 1
                    pen += float(cal["dirty_recall_lat_us"]) + float(cal["snoop_lat_us"])
                entry["sharers"] = {requester}
                entry["owner"] = requester
                entry["dirty"] = True
            else:
                if entry["dirty"] and entry["owner"] and entry["owner"] != requester:
                    ev["dirty"] = 1
                    pen += float(cal["dirty_recall_lat_us"]) + float(cal["snoop_lat_us"])
                    entry["dirty"] = False
                if entry["sharers"] and requester not in entry["sharers"]:
                    if entry["owner"] and entry["owner"] != requester:
                        ev["snoops"] = 1
                        pen += float(cal["snoop_lat_us"])
                entry["sharers"].add(requester)
                if entry["owner"] is None:
                    entry["owner"] = requester
        elif proto == "snoop":
            if is_write:
                b = max(0, n_gpus - 1)
                ev["snoop_bcast"] = b
                ev["snoops"] = b
                pen += b * float(cal["snoop_lat_us"])
                victims = set(entry["sharers"]) - {requester}
                if entry["owner"] and entry["owner"] != requester:
                    victims.add(entry["owner"])
                if victims:
                    ev["inval"] = len(victims)
                    pen += len(victims) * float(cal["inval_lat_us"])
                if entry["dirty"] and entry["owner"] and entry["owner"] != requester:
                    ev["dirty"] = 1
                    pen += float(cal["dirty_recall_lat_us"])
                entry["sharers"] = {requester}
                entry["owner"] = requester
                entry["dirty"] = True
            else:
                peers = set(entry["sharers"]) - {requester}
                if entry["owner"] and entry["owner"] != requester:
                    peers.add(entry["owner"])
                if peers or (entry["dirty"] and entry["owner"] and entry["owner"] != requester):
                    ev["snoops"] = max(1, len(peers))
                    pen += ev["snoops"] * float(cal["snoop_lat_us"])
                if entry["dirty"] and entry["owner"] and entry["owner"] != requester:
                    ev["dirty"] = 1
                    pen += float(cal["dirty_recall_lat_us"])
                    entry["dirty"] = False
                entry["sharers"].add(requester)
                if entry["owner"] is None:
                    entry["owner"] = requester
        return pen, ev

    for idx, r in enumerate(mem_stream.requests):
        flow = flow_by_id.get(f"mem:{r.req_id}")
        proto = override if override is not None else (r.coherence if r.coherence != "auto" else stream_proto)
        if proto == "auto":
            proto = "none"
        if proto not in ("none", "directory", "snoop"):
            raise ValueError(f"MemRequest {r.req_id}: unresolved coherence protocol {proto!r}")
        if flow is None:
            continue
        lb = int(r.line_bytes or line_bytes)
        total_bytes = int(r.bytes) * int(r.count)
        total_lines = max(1, int(math.ceil(total_bytes / float(lb))))
        tracked = min(total_lines, max_lines)
        scale = float(total_lines) / float(tracked)
        summary["total_lines"] += total_lines
        summary["tracked_lines"] += tracked
        summary["cache_line_accesses"] += total_lines
        is_write = r.kind in ("write", "atomic")
        src_gpu = int(r.source_gpu)
        if r.target in ("remote_gpu", "remote_node"):
            home_gpu = int(r.target_gpu)
        else:
            home_gpu = int(r.metadata.get("home_gpu", src_gpu))
        requester = r.source_die or f"gpu{src_gpu}-xcd0"
        addr = int(r.metadata.get("address", -1))
        if addr >= 0:
            base_line = addr // lb
        else:
            base_line = (zlib.crc32(f"{r.req_id}:{src_gpu}".encode("utf-8")) & 0xFFFFFF) * 64

        pen = 0.0
        ev_tot = {"dir_lookup": 0, "snoops": 0, "snoop_bcast": 0, "inval": 0, "dirty": 0}
        if proto != "none":
            protocols_seen.add(proto)
            summary["enabled"] = True
            for i in range(tracked):
                key = (home_gpu, int((base_line + i) & 0x7FFFFFFFFFFFFFFF))
                entry = state.get(key)
                if entry is None:
                    entry = {"sharers": set(), "owner": None, "dirty": False}
                    state[key] = entry
                p, ev = _line_penalty(proto, entry, requester, is_write)
                pen += p
                for k in ev_tot:
                    ev_tot[k] += ev[k]
        coh_pen = pen * scale
        summary["directory_lookups"] += int(round(ev_tot["dir_lookup"] * scale))
        summary["snoops"] += int(round(ev_tot["snoops"] * scale))
        summary["snoop_broadcasts"] += int(round(ev_tot["snoop_bcast"] * scale))
        summary["invalidations"] += int(round(ev_tot["inval"] * scale))
        summary["dirty_recalls"] += int(round(ev_tot["dirty"] * scale))

        atomic_pen = 0.0
        if r.kind == "atomic":
            n_ops = max(1, int(r.metadata.get("atomic_ops", r.count)))
            summary["atomic_ops"] += n_ops
            if src_gpu != home_gpu:
                summary["remote_atomics"] += n_ops
                atomic_pen = n_ops * (float(cal["atomic_local_lat_us"]) + float(cal["atomic_remote_lat_us"]))
            else:
                summary["local_atomics"] += n_ops
                atomic_pen = n_ops * float(cal["atomic_local_lat_us"])
            summary["atomic_penalty_us"] += atomic_pen

        extra = coh_pen + atomic_pen
        if extra > 0.0:
            flow["extra_us"] = float(flow.get("extra_us", 0.0)) + extra
            flow["coherence_us"] = round(coh_pen, 6)
            flow["atomic_us"] = round(atomic_pen, 6)
            flow["coherence_protocol"] = proto
            summary["coherence_penalty_us"] += coh_pen
        if proto in ("directory", "snoop"):
            flow["coherence_protocol"] = proto
        if r.kind == "atomic":
            flow["atomic_op"] = r.atomic_op

    summary["protocols"] = sorted(protocols_seen) or (["atomic_only"] if summary["atomic_ops"] else ["none"])
    for k in ("coherence_penalty_us", "atomic_penalty_us"):
        summary[k] = round(float(summary[k]), 6)
    return summary


class _LinkState:
    __slots__ = (
        "edge", "free_at", "busy_us", "tx_bytes", "num_flows", "num_packets",
        "queue_delay_sum", "max_queue_delay_us", "credit_stalls", "credit_stall_us",
        "ecn_marks", "pfc_pause_us", "max_queue_bytes", "packets", "inflight_bytes",
        "serving", "queue", "queue_bytes", "credit_block_start", "cnp_sent",
    )

    def __init__(self, edge: Dict[str, Any]):
        self.edge = edge
        self.free_at = 0.0
        self.busy_us = 0.0
        self.tx_bytes = 0
        self.num_flows = 0
        self.num_packets = 0
        self.queue_delay_sum = 0.0
        self.max_queue_delay_us = 0.0
        self.credit_stalls = 0
        self.credit_stall_us = 0.0
        self.ecn_marks = 0
        self.pfc_pause_us = 0.0
        self.max_queue_bytes = 0
        self.packets = 0
        self.inflight_bytes = 0
        self.serving = None
        self.queue = deque()
        self.queue_bytes = 0
        self.credit_block_start: Optional[float] = None
        self.cnp_sent = 0


def _effective_bw(edge: Dict[str, Any]) -> Tuple[float, bool]:
    """Return (effective GB/s, credit_limited)."""
    bw = float(edge["bandwidth_gbps"])
    cred = int(edge.get("credit_bytes", 0) or 0)
    if cred <= 0:
        return bw, False
    lat = max(1e-3, float(edge["latency_us"]))
    # credit window / RTT (2 * one-way) limits sustained bytes/s
    credit_gbps = cred / (2.0 * lat * 1e-6) / 1e9
    if credit_gbps < bw:
        return max(1e-6, credit_gbps), True
    return bw, False


def _simulate_flow_mode(
    flows: List[Dict[str, Any]],
    ecn_delay_us: float,
    pfc_delay_us: float,
) -> Dict[str, Any]:
    link_states: Dict[str, _LinkState] = {}
    flow_latencies: List[float] = []
    flow_ends: List[Dict[str, Any]] = []
    makespan = 0.0
    for f in flows:
        cursor = float(f["ready_us"]) + float(f.get("extra_us", 0.0))
        size = float(f["size_bytes"])
        for e in f["edges"]:
            lid = e["link_id"]
            st = link_states.get(lid)
            if st is None:
                st = _LinkState(e)
                link_states[lid] = st
            bw, credit_limited = _effective_bw(e)
            service_us = size / (bw * 1000.0) if bw > 0 else 0.0
            start = max(cursor, st.free_at)
            delay = max(0.0, start - cursor)
            if delay > 0:
                st.queue_delay_sum += delay
                if delay > st.max_queue_delay_us:
                    st.max_queue_delay_us = delay
                if delay > ecn_delay_us:
                    st.ecn_marks += 1
                if delay > pfc_delay_us:
                    st.pfc_pause_us += delay
            if credit_limited:
                base_bw = max(1e-9, float(e["bandwidth_gbps"]))
                base_service = size / (base_bw * 1000.0) if base_bw > 0 else 0.0
                st.credit_stalls += 1
                st.credit_stall_us += max(0.0, service_us - base_service) + delay
            st.free_at = start + service_us
            st.busy_us += service_us
            st.tx_bytes += int(f["size_bytes"])
            st.num_flows += 1
            st.packets += 1
            st.max_queue_bytes = max(st.max_queue_bytes, int(f["size_bytes"]) if delay > 0 else 0)
            cursor = start + service_us + float(e["latency_us"])
        end = cursor
        lat = max(0.0, end - float(f["ready_us"])) if f["edges"] else 0.0
        flow_latencies.append(lat)
        flow_ends.append({
            "flow_id": f["flow_id"], "end_us": end, "latency_us": round(lat, 6),
            "kind": f.get("kind"), "phase": int(f.get("phase", 0)),
            "src_gpu": f.get("src_gpu"), "dst_gpu": f.get("dst_gpu"),
            "size_bytes": int(f["size_bytes"]), "protocol": f.get("protocol"),
            "coherence_us": round(float(f.get("coherence_us", 0.0)), 6),
            "extra_us": round(float(f.get("extra_us", 0.0)), 6),
        })
        if end > makespan:
            makespan = end
    return {
        "makespan_us": makespan,
        "link_states": link_states,
        "flow_latencies": flow_latencies,
        "flow_ends": flow_ends,
        "num_packets": sum(st.num_packets for st in link_states.values()),
        "packet_mode_fallback": False,
        "dcqcn": {"enabled": False, "rate_reductions": 0},
    }


_DCQCN_DEFAULTS = {
    "enabled": 1,
    "alpha": 0.5,
    "min_rate_frac": 0.15,
    "cwnd_init_bytes": 262144,
    "min_cwnd_bytes": 16384,
    "ai_rate_frac": 0.02,
    "cnp_interval_us": 1.0,
}


def _dcqcn_params(topology: Optional[SystemTopology], enabled: Optional[bool]) -> Tuple[bool, Dict[str, Any]]:
    cal = dict(_DCQCN_DEFAULTS)
    if topology is not None:
        raw = ((topology.metadata or {}).get("io_calibration", {}) or {}).get("dcqcn", {}) or {}
        for k, v in raw.items():
            if k in cal and isinstance(v, (int, float)) and not isinstance(v, bool):
                cal[k] = v
    use = bool(cal.get("enabled", 1)) if enabled is None else bool(enabled)
    return use, cal


def _simulate_packet_mode(
    flows: List[Dict[str, Any]],
    ecn_delay_us: float,
    pfc_delay_us: float,
    max_packets: int = 200000,
    dcqcn: Optional[bool] = None,
    topology: Optional[SystemTopology] = None,
    mem_stream: Optional[MemRequestStream] = None,
) -> Dict[str, Any]:
    use_dcqcn, dcqcn_cfg = _dcqcn_params(topology, dcqcn)
    # Compute packet count first; fall back to flow mode if too large.
    plan: List[Tuple[Dict[str, Any], int, int]] = []
    total_pkts = 0
    for f in flows:
        edges = f["edges"]
        if not edges:
            plan.append((f, 0, 0))
            continue
        mtu = max(1, min(int(e.get("mtu_bytes", 4096)) for e in edges))
        n = max(1, int(math.ceil(float(f["size_bytes"]) / float(mtu))))
        plan.append((f, mtu, n))
        total_pkts += n
    if total_pkts > max_packets:
        res = _simulate_flow_mode(flows, ecn_delay_us, pfc_delay_us)
        res["packet_mode_fallback"] = True
        res["metadata_extra"] = {"requested_packets": total_pkts, "max_packets": max_packets}
        res["dcqcn"] = {"enabled": False, "fallback_to_flow": True, "rate_reductions": 0}
        return res

    link_states: Dict[str, _LinkState] = {}
    heap: List[Tuple[float, int, str, int, Any]] = []
    seq = 0
    flow_latencies: List[float] = []
    flow_ends: List[Dict[str, Any]] = []
    flow_pkt_ends: Dict[str, List[float]] = defaultdict(list)
    flow_meta: Dict[str, Dict[str, Any]] = {}
    states: Dict[str, Dict[str, Any]] = {}

    def _push(t: float, etype: str, a: int, b: Any):
        nonlocal seq
        seq += 1
        heapq.heappush(heap, (t, seq, etype, a, b))

    for f, mtu, n in plan:
        fid = f["flow_id"]
        flow_meta[fid] = f
        if n == 0:
            continue
        flow_ready = float(f["ready_us"]) + float(f.get("extra_us", 0.0))
        path_bw = min(_effective_bw(e)[0] for e in f["edges"])
        path_bw = max(1e-6, float(path_bw))
        cwnd0 = max(mtu, int(dcqcn_cfg["cwnd_init_bytes"]))
        cwnd0 = max(mtu, min(cwnd0, max(mtu, int(f["size_bytes"]))))
        min_cwnd = max(mtu, int(dcqcn_cfg["min_cwnd_bytes"]))
        rtt_us = max(1e-3, 2.0 * sum(float(e.get("latency_us", 0.0)) for e in f["edges"]))
        states[fid] = {
            "f": f, "mtu": mtu, "n": n, "size": int(f["size_bytes"]),
            "ready": flow_ready, "next_pkt": 0, "sent_bytes": 0,
            "rate": path_bw, "max_rate": path_bw,
            "min_rate": max(1e-6, path_bw * float(dcqcn_cfg["min_rate_frac"])),
            "cwnd": float(cwnd0), "max_cwnd": float(max(mtu, int(f["size_bytes"]))),
            "min_cwnd": float(min_cwnd),
            "inflight": 0, "next_send": flow_ready, "waiting": False,
            "rate_reductions": 0, "cnp_received": 0, "recoveries": 0,
            "last_reduce_us": -1e18, "last_ai_us": -1e18, "rtt_us": rtt_us,
            "final_rate": path_bw, "ecn_feedback": 0,
        }
        _push(flow_ready, "FLOW_SEND", 0, fid)

    def _link(edge: Dict[str, Any]) -> _LinkState:
        lid = edge["link_id"]
        st = link_states.get(lid)
        if st is None:
            st = _LinkState(edge)
            link_states[lid] = st
        return st

    def _flow_send(fid: str, now: float):
        st = states.get(fid)
        if st is None or st["next_pkt"] >= st["n"]:
            return
        if now < st["next_send"] - 1e-12:
            _push(st["next_send"], "FLOW_SEND", 0, fid)
            return
        remaining = st["size"] - st["sent_bytes"]
        if remaining <= 0:
            return
        psz = min(st["mtu"], remaining)
        if use_dcqcn and st["inflight"] > 0 and st["inflight"] + psz > st["cwnd"]:
            st["waiting"] = True
            return
        st["waiting"] = False
        pkt = {
            "flow_id": fid, "pkt_idx": st["next_pkt"], "size": int(psz),
            "ready_us": st["ready"], "route": st["f"]["edges"],
            "hop_arrival": {}, "hop_idx": 0, "send_t": now,
            "ecn": False, "cnp_sent": False,
        }
        st["next_pkt"] += 1
        st["sent_bytes"] += int(psz)
        if use_dcqcn:
            st["inflight"] += int(psz)
            spacing = psz / (max(1e-9, st["rate"]) * 1000.0)
            st["next_send"] = now + max(0.0, spacing)
        else:
            st["next_send"] = now
        _push(now, "ARRIVE", 0, pkt)
        if st["next_pkt"] < st["n"]:
            _push(st["next_send"], "FLOW_SEND", 0, fid)

    def _wake(fid: str, now: float):
        st = states.get(fid)
        if st is None or not st["waiting"] or st["next_pkt"] >= st["n"]:
            return
        st["waiting"] = False
        _push(max(now, st["next_send"]), "FLOW_SEND", 0, fid)

    def _try_start(st: _LinkState, now: float):
        while st.serving is None and st.queue:
            pkt = st.queue[0]
            psz = pkt["size"]
            cred = int(st.edge.get("credit_bytes", 0) or 0)
            need_credit = cred > 0 and st.inflight_bytes > 0 and st.inflight_bytes + psz > cred
            # Single packet larger than the credit window is still allowed once inflight == 0.
            if need_credit:
                if st.credit_block_start is None:
                    st.credit_block_start = now
                return
            if st.credit_block_start is not None:
                st.credit_stalls += 1
                st.credit_stall_us += max(0.0, now - st.credit_block_start)
                st.credit_block_start = None
            st.queue.popleft()
            st.queue_bytes = max(0, st.queue_bytes - psz)
            hop = pkt["hop_idx"]
            arrival = pkt["hop_arrival"].get(hop, now)
            delay = max(0.0, now - arrival)
            st.queue_delay_sum += delay
            if delay > st.max_queue_delay_us:
                st.max_queue_delay_us = delay
            if delay > ecn_delay_us:
                st.ecn_marks += 1
                if use_dcqcn and not pkt["cnp_sent"]:
                    pkt["cnp_sent"] = True
                    pkt["ecn"] = True
                    st.cnp_sent += 1
                    cnp_delay = max(1e-3, float(st.edge.get("latency_us", 1e-3) or 1e-3))
                    _push(now + cnp_delay, "CNP", 0, pkt)
            if delay > pfc_delay_us:
                st.pfc_pause_us += delay
            bw, _ = _effective_bw(st.edge)
            service = psz / (bw * 1000.0) if bw > 0 else 0.0
            st.serving = pkt
            st.inflight_bytes += psz
            st.busy_us += service
            st.tx_bytes += psz
            st.packets += 1
            _push(now + service, "DEPART", hop, pkt)
            return

    while heap:
        t, _, etype, a, b = heapq.heappop(heap)
        if etype == "FLOW_SEND":
            _flow_send(b, t)
            continue
        if etype == "CNP":
            pkt = b
            st = states.get(pkt["flow_id"])
            if st is None:
                continue
            st["cnp_received"] += 1
            st["ecn_feedback"] += 1
            if t - st["last_reduce_us"] >= float(dcqcn_cfg["cnp_interval_us"]):
                alpha = float(dcqcn_cfg["alpha"])
                factor = max(0.05, 1.0 - alpha * 0.5)
                old_rate = st["rate"]
                st["rate"] = max(st["min_rate"], st["rate"] * factor)
                min_cwnd = st["min_cwnd"]
                st["cwnd"] = max(min_cwnd, st["cwnd"] * factor)
                st["last_reduce_us"] = t
                st["rate_reductions"] += 1
                st["final_rate"] = st["rate"]
            continue
        if etype == "ACK":
            pkt = b
            st = states.get(pkt["flow_id"])
            if st is not None:
                st["inflight"] = max(0, st["inflight"] - int(pkt["size"]))
                if use_dcqcn and t - st["last_ai_us"] >= st["rtt_us"]:
                    st["last_ai_us"] = t
                    ai_step = st["max_rate"] * float(dcqcn_cfg["ai_rate_frac"]) * 0.25
                    before = (st["cwnd"], st["rate"])
                    st["cwnd"] = min(st["max_cwnd"], st["cwnd"] + st["mtu"])
                    st["rate"] = min(st["max_rate"], st["rate"] + ai_step)
                    st["final_rate"] = st["rate"]
                    if (st["cwnd"], st["rate"]) != before:
                        st["recoveries"] += 1
                if st["waiting"]:
                    _wake(pkt["flow_id"], t)
            continue
        if etype == "CREDIT":
            lid, psz = b
            lst = link_states.get(lid)
            if lst is not None:
                lst.inflight_bytes = max(0, lst.inflight_bytes - int(psz))
                _try_start(lst, t)
            continue
        pkt = b
        route = pkt["route"]
        edge = route[a]
        st = _link(edge)
        if etype == "ARRIVE":
            pkt["hop_idx"] = a
            pkt["hop_arrival"][a] = t
            st.queue.append(pkt)
            st.queue_bytes += pkt["size"]
            if st.queue_bytes > st.max_queue_bytes:
                st.max_queue_bytes = st.queue_bytes
            st.num_flows += 1
            _try_start(st, t)
        elif etype == "DEPART":
            lat = float(edge["latency_us"])
            st.serving = None
            psz = pkt["size"]
            # Release credit after propagation latency (returns to sender link layer).
            _push(t + lat, "CREDIT", 0, (edge["link_id"], psz))
            next_t = t + lat
            if a + 1 < len(route):
                _push(next_t, "ARRIVE", a + 1, pkt)
            else:
                flow_pkt_ends[pkt["flow_id"]].append(next_t)
                if use_dcqcn:
                    _push(next_t, "ACK", 0, pkt)
            _try_start(st, t)

    # Fill any unused FLOW_SEND guards (none expected) and finalize per-flow metrics.
    makespan = 0.0
    for f, mtu, n in plan:
        fid = f["flow_id"]
        ends = flow_pkt_ends.get(fid, [])
        end = max(ends) if ends else (float(f["ready_us"]) + (float(f.get("extra_us", 0.0)) if n == 0 else 0.0))
        lat = max(0.0, end - float(f["ready_us"])) if f["edges"] else 0.0
        flow_latencies.append(lat)
        flow_ends.append({
            "flow_id": fid, "end_us": end, "latency_us": round(lat, 6),
            "kind": f.get("kind"), "phase": int(f.get("phase", 0)),
            "src_gpu": f.get("src_gpu"), "dst_gpu": f.get("dst_gpu"),
            "size_bytes": int(f["size_bytes"]), "protocol": f.get("protocol"),
            "coherence_us": round(float(f.get("coherence_us", 0.0)), 6),
            "extra_us": round(float(f.get("extra_us", 0.0)), 6),
        })
        if end > makespan:
            makespan = end

    active_states = [st for st in states.values() if st["n"] > 0]
    drops = [100.0 * (1.0 - st["final_rate"] / max(1e-12, st["max_rate"])) for st in active_states]
    dcqcn_meta = {
        "enabled": bool(use_dcqcn),
        "alpha": float(dcqcn_cfg["alpha"]),
        "min_rate_frac": float(dcqcn_cfg["min_rate_frac"]),
        "cwnd_init_bytes": int(dcqcn_cfg["cwnd_init_bytes"]),
        "cnp_interval_us": float(dcqcn_cfg["cnp_interval_us"]),
        "rate_reductions": int(sum(st["rate_reductions"] for st in active_states)),
        "cnp_received": int(sum(st["cnp_received"] for st in active_states)),
        "rate_recoveries": int(sum(st["recoveries"] for st in active_states)),
        "flows_congested": int(sum(1 for st in active_states if st["rate_reductions"] > 0)),
        "total_cnp_sent": int(sum(lst.cnp_sent for lst in link_states.values())),
        "avg_rate_drop_pct": round(sum(drops) / len(drops), 3) if drops else 0.0,
        "max_rate_drop_pct": round(max(drops), 3) if drops else 0.0,
        "min_final_rate_gbps": round(min((st["final_rate"] for st in active_states), default=0.0), 3),
        "final_rate_gbps": {fid: round(st["final_rate"], 3) for fid, st in states.items()},
    }
    return {
        "makespan_us": makespan,
        "link_states": link_states,
        "flow_latencies": flow_latencies,
        "flow_ends": flow_ends,
        "num_packets": total_pkts,
        "packet_mode_fallback": False,
        "dcqcn": dcqcn_meta,
    }


class _CppLinkState:
    """Adapter exposing C++ IO engine link telemetry with the Python _LinkState attributes."""
    __slots__ = (
        "edge", "busy_us", "tx_bytes", "num_flows", "packets", "queue_delay_sum",
        "max_queue_delay_us", "credit_stalls", "credit_stall_us", "ecn_marks",
        "cnp_sent", "pfc_pause_us", "max_queue_bytes",
    )

    def __init__(self, row: Dict[str, Any]):
        self.edge = dict(row.get("edge", {}))
        self.busy_us = float(row.get("busy_us", 0.0))
        self.tx_bytes = int(row.get("tx_bytes", 0))
        self.num_flows = int(row.get("num_flows", 0))
        self.packets = int(row.get("packets", 0))
        self.queue_delay_sum = float(row.get("queue_delay_sum", 0.0))
        self.max_queue_delay_us = float(row.get("max_queue_delay_us", 0.0))
        self.credit_stalls = int(row.get("credit_stalls", 0))
        self.credit_stall_us = float(row.get("credit_stall_us", 0.0))
        self.ecn_marks = int(row.get("ecn_marks", 0))
        self.cnp_sent = int(row.get("cnp_sent", 0))
        self.pfc_pause_us = float(row.get("pfc_pause_us", 0.0))
        self.max_queue_bytes = int(row.get("max_queue_bytes", 0))


def find_cpp_io_binary(explicit: Optional[str] = None) -> str:
    """Locate the compiled heterosim_cpu binary for the C++ IO trace engine."""
    import os
    import shutil
    candidates: List[str] = []
    for env_key in ("HSIM_IO_BIN", "HSIM_BINARY"):
        if os.environ.get(env_key):
            candidates.append(os.environ[env_key])
    if explicit:
        candidates.append(explicit)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    candidates.extend([
        os.path.join(repo_root, "modules", "microarch", "heterosim_cpu"),
        os.path.join(repo_root, "heterosim_cpu"),
    ])
    w = shutil.which("heterosim_cpu")
    if w:
        candidates.append(w)
    for c in candidates:
        if c and os.path.isfile(c):
            # The checked-in/built simulator binary is a Linux ELF; Windows cannot exec it.
            if os.name == "nt" and not c.lower().endswith(".exe"):
                continue
            return c
    return ""


def _export_io_flows(flows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for f in flows:
        out.append({
            "flow_id": f["flow_id"], "kind": f.get("kind"), "protocol": f.get("protocol"),
            "size_bytes": int(f["size_bytes"]), "ready_us": float(f["ready_us"]),
            "extra_us": float(f.get("extra_us", 0.0)),
            "coherence_us": float(f.get("coherence_us", 0.0)),
            "phase": int(f.get("phase", 0)), "src_gpu": int(f.get("src_gpu", 0)),
            "dst_gpu": int(f.get("dst_gpu", 0)),
            "edges": [
                {
                    "link_id": e["link_id"], "kind": e.get("kind"), "src": e.get("src"), "dst": e.get("dst"),
                    "bandwidth_gbps": float(e.get("bandwidth_gbps", 0.0)),
                    "latency_us": float(e.get("latency_us", 0.0)),
                    "mtu_bytes": int(e.get("mtu_bytes", 4096)),
                    "credit_bytes": int(e.get("credit_bytes", 0)),
                    "wire_efficiency": float(e.get("wire_efficiency", 1.0)),
                }
                for e in f.get("edges", [])
            ],
        })
    return out


def _simulate_via_cpp(
    flows: List[Dict[str, Any]], fidelity: str, ecn_delay_us: float, pfc_delay_us: float,
    max_packets: int, use_dcqcn: bool, dcqcn_cfg: Dict[str, Any], cpp_bin: Optional[str] = None,
) -> Dict[str, Any]:
    import json
    import os
    import subprocess
    import tempfile

    binary = find_cpp_io_binary(cpp_bin)
    if not binary:
        raise FileNotFoundError("heterosim_cpu binary not found (build with `make cpu` or set HSIM_IO_BIN)")
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "params": {
            "ecn_delay_us": float(ecn_delay_us), "pfc_delay_us": float(pfc_delay_us),
            "max_packets": int(max_packets),
            "dcqcn": {
                "enabled": bool(use_dcqcn),
                "alpha": float(dcqcn_cfg.get("alpha", 0.5)),
                "min_rate_frac": float(dcqcn_cfg.get("min_rate_frac", 0.15)),
                "ai_rate_frac": float(dcqcn_cfg.get("ai_rate_frac", 0.02)),
                "cnp_interval_us": float(dcqcn_cfg.get("cnp_interval_us", 1.0)),
                "cwnd_init_bytes": int(dcqcn_cfg.get("cwnd_init_bytes", 262144)),
                "min_cwnd_bytes": int(dcqcn_cfg.get("min_cwnd_bytes", 16384)),
            },
        },
        "flows": _export_io_flows(flows),
    }
    with tempfile.TemporaryDirectory(prefix="hsim_io_cpp_") as td:
        in_path = os.path.join(td, "trace.json")
        out_path = os.path.join(td, "out.json")
        with open(in_path, "w", encoding="utf-8") as f:
            json.dump(envelope, f)
        proc = subprocess.run(
            [binary, "--io-stream", in_path, "--io-fidelity", fidelity, "--io-out", out_path],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"heterosim_cpu --io-stream failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '').strip()[-400:]}"
            )
        with open(out_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    links = {}
    for row in raw.get("links", []):
        lid = row.get("edge", {}).get("link_id")
        if lid is not None:
            links[lid] = _CppLinkState(row)
    return {
        "makespan_us": float(raw.get("makespan_us", 0.0)),
        "link_states": links,
        "flow_latencies": [float(x) for x in raw.get("flow_latencies", [])],
        "flow_ends": raw.get("flow_ends", []),
        "num_packets": int(raw.get("num_packets", 0)),
        "packet_mode_fallback": bool(raw.get("packet_mode_fallback", False)),
        "dcqcn": raw.get("dcqcn", {"enabled": False}),
        "metadata_extra": {},
    }


def simulate_memio(
    topology: SystemTopology,
    mem_stream: Optional[MemRequestStream] = None,
    fabric_stream: Optional[FabricMessageStream] = None,
    fidelity: str = "flow",
    compute_us: float = 0.0,
    overlap: bool = True,
    ecn_delay_us: float = 5.0,
    pfc_delay_us: float = 50.0,
    max_packets: int = 200000,
    coherence: Optional[str] = None,
    dcqcn: Optional[bool] = None,
    backend: str = "python",
    cpp_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a memory+fabric workload stream on the die-aware L1-memio model.

    - `coherence`: override `none|directory|snoop` for MemRequestStream (default: stream/request/calibration).
    - `dcqcn`: enable/disable ECN-driven sender rate control in packet mode.
    - `backend`: "python" (default), "cpp" (compiled `heterosim_cpu --io-stream` engine) or "auto".
    """
    if fidelity not in ("flow", "packet"):
        raise ValueError(f"fidelity must be 'flow' or 'packet', got {fidelity!r}")
    if backend not in ("python", "cpp", "auto"):
        raise ValueError(f"backend must be 'python'|'cpp'|'auto', got {backend!r}")
    topology.validate()
    if mem_stream is not None:
        mem_stream.validate()
    if fabric_stream is not None:
        fabric_stream.validate()
    rc = _RouteCache(topology)
    flows = _build_flows(topology, mem_stream, fabric_stream, rc)
    coherence_summary = _apply_coherence(topology, mem_stream, flows, override=coherence)
    use_dcqcn, dcqcn_cfg = _dcqcn_params(topology, dcqcn)
    engine_used = "python"
    cpp_fallback_reason = ""
    sim = None
    if backend in ("cpp", "auto"):
        binary = find_cpp_io_binary(cpp_bin)
        try_cpp = (backend == "cpp") or (backend == "auto" and fidelity == "packet" and bool(binary))
        if try_cpp:
            try:
                sim = _simulate_via_cpp(
                    flows, fidelity, ecn_delay_us, pfc_delay_us, max_packets,
                    use_dcqcn, dcqcn_cfg, cpp_bin=cpp_bin,
                )
                engine_used = "cpp"
            except Exception as exc:
                if backend == "cpp":
                    raise
                cpp_fallback_reason = f"{type(exc).__name__}: {exc}"
                sim = None
    if sim is None:
        if fidelity == "packet":
            sim = _simulate_packet_mode(
                flows, ecn_delay_us=ecn_delay_us, pfc_delay_us=pfc_delay_us,
                max_packets=max_packets, dcqcn=use_dcqcn, topology=topology, mem_stream=mem_stream,
            )
        else:
            sim = _simulate_flow_mode(flows, ecn_delay_us=ecn_delay_us, pfc_delay_us=pfc_delay_us)

    makespan = float(sim["makespan_us"])
    compute_us = max(0.0, float(compute_us or 0.0))
    if overlap:
        total_us = max(compute_us, makespan)
        exposed = max(0.0, total_us - compute_us)
    else:
        total_us = compute_us + makespan
        exposed = makespan

    # ---- link metrics ----------------------------------------------------
    link_metrics: List[Dict[str, Any]] = []
    for lid, st in sim["link_states"].items():
        util = (st.busy_us / makespan * 100.0) if makespan > 0 else 0.0
        avg_q = (st.queue_delay_sum / st.num_flows) if st.num_flows > 0 else 0.0
        link_metrics.append({
            "link_id": lid,
            "kind": st.edge.get("kind"),
            "src": st.edge.get("src"),
            "dst": st.edge.get("dst"),
            "tx_bytes": int(st.tx_bytes),
            "busy_us": round(st.busy_us, 6),
            "utilization_pct": round(min(100.0, util), 2),
            "num_flows": int(st.num_flows),
            "num_packets": int(st.packets),
            "avg_queue_delay_us": round(avg_q, 6),
            "max_queue_delay_us": round(st.max_queue_delay_us, 6),
            "credit_stalls": int(st.credit_stalls),
            "credit_stall_us": round(st.credit_stall_us, 6),
            "ecn_marks": int(st.ecn_marks),
            "cnp_sent": int(getattr(st, "cnp_sent", 0)),
            "pfc_pause_us": round(st.pfc_pause_us, 6),
            "max_queue_bytes": int(st.max_queue_bytes),
            "bandwidth_gbps": round(float(st.edge.get("bandwidth_gbps", 0.0)), 3),
        })
    link_metrics.sort(key=lambda x: (-x["busy_us"], x["link_id"]))
    bottlenecks = [
        f"{lm['link_id']} ({lm['kind']}) util={lm['utilization_pct']:.1f}% "
        f"avg_q={lm['avg_queue_delay_us']:.2f}us credit_stalls={lm['credit_stalls']} ecn={lm['ecn_marks']}"
        for lm in [x for x in link_metrics if x["busy_us"] > 0][:5]
    ]

    # ---- die metrics -----------------------------------------------------
    die_acc: Dict[str, Dict[str, Any]] = {}

    def _die(entry_id: str, kind: str = "", gpu: int = -1):
        d = die_acc.get(entry_id)
        if d is None:
            try:
                spec = topology.die(entry_id)
                kind = spec.kind
                gpu = int(spec.gpu_index)
            except KeyError:
                pass
            d = {
                "die_id": entry_id, "kind": kind, "gpu_index": gpu,
                "tx_bytes": 0, "rx_bytes": 0, "hbm_bytes": 0, "l2_bytes": 0,
                "fabric_bytes": 0, "memory_bytes": 0,
            }
            die_acc[entry_id] = d
        return d

    for f in flows:
        size = int(f["size_bytes"])
        for e in f["edges"]:
            kind = e.get("kind")
            if kind == "hbm" and e.get("die_id"):
                d = _die(e["die_id"], "iod")
                d["hbm_bytes"] += size
                d["memory_bytes"] += size
                d["rx_bytes"] += size
            elif kind == "l2" and e.get("die_id"):
                d = _die(e["die_id"], "xcd")
                d["l2_bytes"] += size
                d["memory_bytes"] += size
                d["tx_bytes"] += size
            elif kind in ("die", "noc", "xgmi", "pcie", "rdma"):
                s = _die(e["src"])
                t = _die(e["dst"])
                s["tx_bytes"] += size
                t["rx_bytes"] += size
                if kind in ("xgmi", "rdma", "pcie"):
                    s["fabric_bytes"] += size
                    t["fabric_bytes"] += size
    die_metrics = sorted(
        die_acc.values(),
        key=lambda x: (-(x["tx_bytes"] + x["rx_bytes"] + x["hbm_bytes"] + x["l2_bytes"]), x["die_id"]),
    )

    # ---- flow summaries --------------------------------------------------
    flow_latencies = sim["flow_latencies"]
    phase_end: Dict[int, float] = {}
    for fe in sim["flow_ends"]:
        ph = int(fe.get("phase", 0))
        if fe["end_us"] > phase_end.get(ph, 0.0):
            phase_end[ph] = float(fe["end_us"])
    phases_us = [round(phase_end[k], 6) for k in sorted(phase_end)]

    report = IoPerfReport(
        fidelity=fidelity,
        total_us=round(total_us, 6),
        compute_us=round(compute_us, 6),
        exposed_io_us=round(exposed, 6),
        phases_us=phases_us,
        latency_p50_us=round(_percentile(flow_latencies, 50), 6),
        latency_p99_us=round(_percentile(flow_latencies, 99), 6),
        link_metrics=link_metrics,
        die_metrics=die_metrics,
        bottlenecks=bottlenecks,
        metadata={
            "io_makespan_us": round(makespan, 6),
            "num_flows": len(flows),
            "num_messages": len(fabric_stream.messages) if fabric_stream else 0,
            "num_mem_requests": len(mem_stream.requests) if mem_stream else 0,
            "in_network_reduce_msgs": int(sum(1 for f in flows if f.get("in_network_reduce"))),
            "num_packets": int(sim["num_packets"]),
            "overlap": bool(overlap),
            "packet_mode_fallback": bool(sim.get("packet_mode_fallback")),
            "packet_mode_fallback_info": sim.get("metadata_extra", {}),
            "phase_completion_us": {str(k): round(v, 6) for k, v in sorted(phase_end.items())},
            "flow_summary": sim["flow_ends"],
            "coherence": coherence_summary,
            "dcqcn": sim.get("dcqcn", {"enabled": False}),
            "engine": engine_used,
            "cpp_fallback_reason": cpp_fallback_reason,
            "topology": topology.name,
        },
    )
    report.validate()
    return report.to_dict()


__all__ = ["simulate_memio"]
