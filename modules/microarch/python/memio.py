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
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

from contracts import (
    FabricMessageStream,
    IoPerfReport,
    MemRequestStream,
    SystemTopology,
)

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
            rail = self._rail_for(msg_id, nics_src)
            if rail not in nics_dst and len(nics_dst) == 1:
                rail = nics_dst[0]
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
            edges = rc.route(
                int(m.src_gpu), int(m.dst_gpu), protocol=m.protocol or "auto",
                msg_id=m.msg_id, src_die=m.src_die, dst_die=m.dst_die,
            )
            if not edges:
                continue
            flows.append({
                "flow_id": f"msg:{m.msg_id}", "kind": "fabric", "msg_kind": m.kind,
                "size_bytes": int(m.size_bytes), "ready_us": float(m.ready_us),
                "edges": edges, "src_gpu": int(m.src_gpu), "dst_gpu": int(m.dst_gpu),
                "protocol": m.protocol, "phase": int(m.phase), "comm_id": m.comm_id,
                "metadata": dict(m.metadata),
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
                "metadata": dict(r.metadata),
            })
    flows.sort(key=lambda f: (f["ready_us"], f["flow_id"]))
    return flows


class _LinkState:
    __slots__ = (
        "edge", "free_at", "busy_us", "tx_bytes", "num_flows", "num_packets",
        "queue_delay_sum", "max_queue_delay_us", "credit_stalls", "credit_stall_us",
        "ecn_marks", "pfc_pause_us", "max_queue_bytes", "packets", "inflight_bytes",
        "serving", "queue", "queue_bytes", "credit_block_start",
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
        cursor = float(f["ready_us"])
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
    }


def _simulate_packet_mode(
    flows: List[Dict[str, Any]],
    ecn_delay_us: float,
    pfc_delay_us: float,
    max_packets: int = 200000,
) -> Dict[str, Any]:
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
        return res

    link_states: Dict[str, _LinkState] = {}
    heap: List[Tuple[float, int, str, int, Any]] = []
    seq = 0
    flow_latencies: List[float] = []
    flow_ends: List[Dict[str, Any]] = []
    flow_pkt_ends: Dict[str, List[float]] = defaultdict(list)
    flow_meta: Dict[str, Dict[str, Any]] = {}

    for f, mtu, n in plan:
        flow_meta[f["flow_id"]] = f
        if n == 0:
            flow_latencies.append(0.0)
            flow_ends.append({
                "flow_id": f["flow_id"], "end_us": float(f["ready_us"]), "latency_us": 0.0,
                "kind": f.get("kind"), "phase": int(f.get("phase", 0)),
                "src_gpu": f.get("src_gpu"), "dst_gpu": f.get("dst_gpu"),
                "size_bytes": int(f["size_bytes"]), "protocol": f.get("protocol"),
            })
            continue
        remaining = int(f["size_bytes"])
        for p in range(n):
            psz = min(mtu, remaining)
            remaining -= psz
            pkt = {
                "flow_id": f["flow_id"], "pkt_idx": p, "size": psz,
                "ready_us": float(f["ready_us"]), "route": f["edges"],
                "hop_arrival": {},
            }
            seq += 1
            heapq.heappush(heap, (float(f["ready_us"]), seq, "ARRIVE", 0, pkt))

    def _link(edge: Dict[str, Any]) -> _LinkState:
        lid = edge["link_id"]
        st = link_states.get(lid)
        if st is None:
            st = _LinkState(edge)
            link_states[lid] = st
        return st

    def _try_start(st: _LinkState, now: float):
        nonlocal seq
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
            if delay > pfc_delay_us:
                st.pfc_pause_us += delay
            bw, _ = _effective_bw(st.edge)
            service = psz / (bw * 1000.0) if bw > 0 else 0.0
            st.serving = pkt
            st.inflight_bytes += psz
            st.busy_us += service
            st.tx_bytes += psz
            st.packets += 1
            seq += 1
            heapq.heappush(heap, (now + service, seq, "DEPART", hop, pkt))
            return

    while heap:
        t, _, etype, hop, pkt = heapq.heappop(heap)
        if etype == "CREDIT":
            lid, psz = pkt
            lst = link_states.get(lid)
            if lst is not None:
                lst.inflight_bytes = max(0, lst.inflight_bytes - int(psz))
                _try_start(lst, t)
            continue
        route = pkt["route"]
        edge = route[hop]
        st = _link(edge)
        if etype == "ARRIVE":
            pkt["hop_idx"] = hop
            pkt["hop_arrival"][hop] = t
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
            seq += 1
            heapq.heappush(heap, (t + lat, seq, "CREDIT", hop, (edge["link_id"], psz)))
            next_t = t + lat
            if hop + 1 < len(route):
                seq += 1
                heapq.heappush(heap, (next_t, seq, "ARRIVE", hop + 1, pkt))
            else:
                flow_pkt_ends[pkt["flow_id"]].append(next_t)
            _try_start(st, t)
        # CREDIT events are handled above before route lookup.

    makespan = 0.0
    for f in flows:
        fid = f["flow_id"]
        ends = flow_pkt_ends.get(fid, [])
        end = max(ends) if ends else float(f["ready_us"])
        lat = max(0.0, end - float(f["ready_us"])) if f["edges"] else 0.0
        flow_latencies.append(lat)
        flow_ends.append({
            "flow_id": fid, "end_us": end, "latency_us": round(lat, 6),
            "kind": f.get("kind"), "phase": int(f.get("phase", 0)),
            "src_gpu": f.get("src_gpu"), "dst_gpu": f.get("dst_gpu"),
            "size_bytes": int(f["size_bytes"]), "protocol": f.get("protocol"),
        })
        if end > makespan:
            makespan = end
    return {
        "makespan_us": makespan,
        "link_states": link_states,
        "flow_latencies": flow_latencies,
        "flow_ends": flow_ends,
        "num_packets": total_pkts,
        "packet_mode_fallback": False,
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
) -> Dict[str, Any]:
    """Evaluate a memory+fabric workload stream on the die-aware L1-memio model."""
    if fidelity not in ("flow", "packet"):
        raise ValueError(f"fidelity must be 'flow' or 'packet', got {fidelity!r}")
    topology.validate()
    if mem_stream is not None:
        mem_stream.validate()
    if fabric_stream is not None:
        fabric_stream.validate()
    rc = _RouteCache(topology)
    flows = _build_flows(topology, mem_stream, fabric_stream, rc)
    if fidelity == "packet":
        sim = _simulate_packet_mode(flows, ecn_delay_us=ecn_delay_us, pfc_delay_us=pfc_delay_us, max_packets=max_packets)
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
            "num_packets": int(sim["num_packets"]),
            "overlap": bool(overlap),
            "packet_mode_fallback": bool(sim.get("packet_mode_fallback")),
            "packet_mode_fallback_info": sim.get("metadata_extra", {}),
            "phase_completion_us": {str(k): round(v, 6) for k, v in sorted(phase_end.items())},
            "flow_summary": sim["flow_ends"],
            "topology": topology.name,
        },
    )
    report.validate()
    return report.to_dict()


__all__ = ["simulate_memio"]
