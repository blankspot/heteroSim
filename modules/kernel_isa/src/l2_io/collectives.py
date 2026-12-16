"""
modules/kernel_isa/src/l2_io/collectives.py — L2-io collective / protocol planner.

Turns a semantic `CommOp` into a phase-ordered `FabricMessage` plan over the shared
`SystemTopology`.  This module owns *what* each GPU sends to whom, algorithm choice
(one-shot / two-shot full-mesh / ring / hierarchical xGMI+RDMA), chunking, and
multi-node token-dedup factor; it never decides link-level timing (that is L1-memio).

Algorithms implemented:
  - allreduce     : oneshot (direct all-to-all reduce), twoshot (RS + AG full mesh),
                    ring (N-1 step ring RS + AG), hierarchical (intra xGMI RS,
                    inter-node RDMA two-shot shard AR, intra xGMI AG)
  - alltoall      : direct single-node; hierarchical DeepEP/MoRI-style dispatch/combine
                    with expected node-level token dedup gamma
  - allgather     : pairwise all-gather shards (protocol auto: xGMI local, RDMA remote)
  - reducescatter : pairwise reduce-scatter shards
  - sendrecv / broadcast / barrier / pd_kv_transfer
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from contracts import CommOp, FabricMessage, SystemTopology


def _node_groups(participants: List[int], gpus_per_node: int) -> List[List[int]]:
    groups: Dict[int, List[int]] = defaultdict(list)
    for g in participants:
        groups[int(g) // max(1, int(gpus_per_node))].append(int(g))
    return [sorted(groups[k]) for k in sorted(groups)]


def _split_msg(comm_id: str, phase_idx: int, phase_name: str, idx: int, src: int, dst: int,
               size: int, protocol: str, kind: str, chunk_bytes: int) -> List[FabricMessage]:
    out: List[FabricMessage] = []
    if size <= 0 or src == dst:
        return out
    size = int(size)
    if chunk_bytes and chunk_bytes > 0 and size > chunk_bytes:
        off = 0
        ci = 0
        while off < size:
            sz = min(int(chunk_bytes), size - off)
            out.append(FabricMessage(
                msg_id=f"{comm_id}:p{phase_idx}:{idx}:c{ci}", comm_id=comm_id,
                src_gpu=int(src), dst_gpu=int(dst), size_bytes=int(sz),
                protocol=protocol, phase=int(phase_idx), kind=kind,
                ready_us=0.0, metadata={"phase_name": phase_name, "chunk_index": ci},
            ))
            off += sz
            ci += 1
    else:
        out.append(FabricMessage(
            msg_id=f"{comm_id}:p{phase_idx}:{idx}", comm_id=comm_id,
            src_gpu=int(src), dst_gpu=int(dst), size_bytes=size,
            protocol=protocol, phase=int(phase_idx), kind=kind,
            ready_us=0.0, metadata={"phase_name": phase_name},
        ))
    return out


def plan_collective(
    topology: SystemTopology,
    collective: str,
    msg_bytes: int,
    participants: Optional[List[int]] = None,
    algo: str = "auto",
    protocol: str = "auto",
    gpus_per_node: Optional[int] = None,
    topk: int = 8,
    overlap: bool = True,
    chunk_bytes: int = 0,
    comm_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[CommOp, List[Dict[str, Any]]]:
    """Plan a collective into phase-ordered messages on `topology`."""
    coll = str(collective or "").strip().lower()
    if coll not in (
        "allreduce", "alltoall", "allgather", "reducescatter", "sendrecv",
        "broadcast", "barrier", "pd_kv_transfer",
    ):
        raise ValueError(f"Unsupported collective {collective!r}")
    gpn = int(gpus_per_node or topology.gpus_per_node or 8)
    parts = sorted({int(p) for p in (participants if participants is not None else range(int(topology.gpus))) })
    for p in parts:
        if p < 0 or p >= int(topology.gpus):
            raise ValueError(f"participant gpu {p} out of range 0..{topology.gpus - 1}")
    n = len(parts)
    if n == 0:
        raise ValueError("participants must be non-empty")
    S = max(0, int(msg_bytes))
    cid = comm_id or f"{coll}-{n}g-{S}"
    meta_in = dict(metadata or {})
    phases: List[Dict[str, Any]] = []

    def _phase(name: str) -> Dict[str, Any]:
        ph = {"name": name, "messages": []}
        phases.append(ph)
        return ph

    def _add(ph: Dict[str, Any], src: int, dst: int, size: int, proto: str, kind: str = "data"):
        pidx = len(phases) - 1
        idx = len(ph["messages"])
        chunk = int(meta_in.get("chunk_bytes", chunk_bytes) or 0)
        ph["messages"].extend(_split_msg(cid, pidx, ph["name"], idx, src, dst, int(size), proto, kind, chunk))

    node_groups = _node_groups(parts, gpn)
    multi_node = len(node_groups) > 1
    resolved_algo = str(algo or "auto").strip().lower()
    proto_pref = str(protocol or "auto").strip().lower()

    if coll == "allreduce":
        if multi_node:
            if resolved_algo == "auto":
                resolved_algo = "hierarchical"
            if resolved_algo != "hierarchical":
                # flat RDMA/auto allreduce across all nodes as fallback
                if resolved_algo == "oneshot":
                    ph = _phase("allreduce_oneshot_flat")
                    for a in parts:
                        for b in parts:
                            if a != b:
                                _add(ph, a, b, S, "rdma" if proto_pref == "auto" else proto_pref)
                else:
                    ph1 = _phase("reduce_scatter_flat")
                    ph2 = _phase("allgather_flat")
                    shard = max(1, S // max(1, n))
                    for a in parts:
                        for b in parts:
                            if a != b:
                                _add(ph1, a, b, shard, "rdma" if proto_pref == "auto" else proto_pref)
                                _add(ph2, a, b, shard, "rdma" if proto_pref == "auto" else proto_pref)
            else:
                k_max = max(len(g) for g in node_groups) if node_groups else 1
                shard = max(1, S // max(1, k_max))
                ph0 = _phase("intra_reduce_scatter")
                for G in node_groups:
                    for a in G:
                        for b in G:
                            if a != b:
                                _add(ph0, a, b, shard, "xgmi")
                # Inter-node two-shot allreduce per local slot across nodes
                n_nodes = len(node_groups)
                inter_shard = max(1, shard // max(1, n_nodes))
                ph1 = _phase("inter_reduce_scatter")
                ph2 = _phase("inter_allgather")
                for slot in range(k_max):
                    gpus_slot = [G[slot] for G in node_groups if slot < len(G)]
                    for a in gpus_slot:
                        for b in gpus_slot:
                            if a != b:
                                _add(ph1, a, b, inter_shard, "rdma")
                                _add(ph2, a, b, inter_shard, "rdma")
                ph3 = _phase("intra_allgather")
                for G in node_groups:
                    for a in G:
                        for b in G:
                            if a != b:
                                _add(ph3, a, b, shard, "xgmi")
        else:
            if resolved_algo == "auto":
                resolved_algo = "oneshot" if (n <= 2 or S < 64 * 1024) else "twoshot"
            if resolved_algo == "oneshot":
                ph = _phase("allreduce_oneshot")
                for a in parts:
                    for b in parts:
                        if a != b:
                            _add(ph, a, b, max(1, S), proto_pref if proto_pref != "auto" else "xgmi")
            elif resolved_algo == "ring":
                shard = max(1, S // max(1, n))
                ph_rs = _phase("ring_reduce_scatter")
                for _step in range(max(0, n - 1)):
                    for i, a in enumerate(parts):
                        b = parts[(i + 1) % n]
                        _add(ph_rs, a, b, shard, "xgmi")
                ph_ag = _phase("ring_allgather")
                for _step in range(max(0, n - 1)):
                    for i, a in enumerate(parts):
                        b = parts[(i + 1) % n]
                        _add(ph_ag, a, b, shard, "xgmi")
            else:  # twoshot
                resolved_algo = "twoshot"
                shard = max(1, S // max(1, n))
                ph_rs = _phase("reduce_scatter")
                ph_ag = _phase("allgather")
                for a in parts:
                    for b in parts:
                        if a != b:
                            _add(ph_rs, a, b, shard, "xgmi")
                            _add(ph_ag, a, b, shard, "xgmi")
    elif coll == "alltoall":
        if not multi_node:
            if resolved_algo == "auto":
                resolved_algo = "direct"
            per_peer = max(1, S // max(1, n - 1)) if n > 1 else 0
            ph = _phase("alltoall_direct")
            for a in parts:
                for b in parts:
                    if a != b:
                        _add(ph, a, b, per_peer, "xgmi" if proto_pref == "auto" else proto_pref)
        else:
            if resolved_algo == "auto":
                resolved_algo = "hierarchical"
            if resolved_algo == "direct":
                per_peer = max(1, S // max(1, n - 1)) if n > 1 else 0
                ph = _phase("alltoall_direct")
                for a in parts:
                    for b in parts:
                        if a != b:
                            _add(ph, a, b, per_peer, "auto")
            else:
                intra_avg = max(1, n // max(1, len(node_groups)))
                f_intra = float(intra_avg - 1) / float(max(1, n - 1))
                f_inter = float(n - intra_avg) / float(max(1, n - 1))
                k_tok = max(1, int(topk))
                m_nodes = max(1, len(node_groups))
                p_hit = 1.0 - math.pow(1.0 - 1.0 / float(m_nodes), float(k_tok))
                gamma = min(1.0, max(1.0 / float(k_tok), p_hit / (float(k_tok) / float(m_nodes))))
                ph_in = _phase("intra_dispatch")
                for G in node_groups:
                    if len(G) > 1:
                        per_local = max(1, int(round(S * f_intra)) // (len(G) - 1))
                        for a in G:
                            for b in G:
                                if a != b:
                                    _add(ph_in, a, b, per_local, "xgmi")
                ph_inter = _phase("inter_dispatch_combine")
                remote_per_gpu = max(1, n - intra_avg)
                s_remote = float(S) * f_inter * gamma
                per_remote = max(1, int(round(s_remote / float(remote_per_gpu))))
                for G in node_groups:
                    for G2 in node_groups:
                        if G is G2:
                            continue
                        for a in G:
                            for b in G2:
                                _add(ph_inter, a, b, per_remote, "rdma")
                ph_fwd = _phase("intra_forward")
                for G in node_groups:
                    if len(G) > 1:
                        per_fwd = max(1, int(round(S * f_inter * gamma / float(len(G)))))
                        for a in G:
                            for b in G:
                                if a != b:
                                    _add(ph_fwd, a, b, per_fwd, "xgmi")
                meta_in["dedup_gamma"] = round(gamma, 6)
                meta_in["f_intra"] = round(f_intra, 6)
                meta_in["f_inter"] = round(f_inter, 6)
    elif coll in ("allgather", "reducescatter"):
        if resolved_algo == "auto":
            resolved_algo = "pairwise"
        # Each GPU holds a shard S/N and sends it to every peer (direct full-mesh xGMI/RDMA path).
        shard = max(1, S // max(1, n))
        ph = _phase(coll)
        for a in parts:
            for b in parts:
                if a != b:
                    _add(ph, a, b, shard, proto_pref if proto_pref in ("xgmi", "rdma") else "auto")
    elif coll == "sendrecv":
        if n < 2:
            raise ValueError("sendrecv requires at least 2 participants")
        src_gpu = int(meta_in.get("src_gpu", parts[0]))
        dst_gpu = int(meta_in.get("dst_gpu", parts[1]))
        ph = _phase("sendrecv")
        _add(ph, src_gpu, dst_gpu, max(1, S), proto_pref if proto_pref != "auto" else "auto")
    elif coll == "broadcast":
        root = int(meta_in.get("root_gpu", parts[0]))
        ph = _phase("broadcast")
        for b in parts:
            if b != root:
                _add(ph, root, b, max(1, S), proto_pref if proto_pref != "auto" else "auto")
    elif coll == "barrier":
        if n < 2:
            raise ValueError("barrier requires at least 2 participants")
        ph = _phase("barrier")
        size = max(64, int(S or 64))
        for i, a in enumerate(parts):
            b = parts[(i + 1) % n]
            _add(ph, a, b, size, proto_pref if proto_pref != "auto" else "auto", kind="control")
    elif coll == "pd_kv_transfer":
        pairs = meta_in.get("pairs")
        if not pairs:
            if n >= 2:
                pairs = [[parts[0], parts[1]]]
            else:
                raise ValueError("pd_kv_transfer requires >=2 participants or metadata['pairs']")
        chunk = int(meta_in.get("chunk_bytes", chunk_bytes or (1 << 20)) or (1 << 20))
        meta_in["chunk_bytes"] = chunk
        ph = _phase("pd_kv_transfer")
        for pair in pairs:
            src, dst = int(pair[0]), int(pair[1])
            _add(ph, src, dst, max(1, S), proto_pref if proto_pref != "auto" else "rdma", kind="kv")
        meta_in["kv_chunk_bytes"] = chunk
    else:
        raise ValueError(f"Unsupported collective {collective!r}")

    # Prune empty phases
    phases = [ph for ph in phases if ph["messages"]]
    total_messages = sum(len(ph["messages"]) for ph in phases)
    total_bytes = sum(m.size_bytes for ph in phases for m in ph["messages"])
    meta_out = {
        **meta_in,
        "phases": [ph["name"] for ph in phases],
        "total_messages": total_messages,
        "total_wire_bytes": total_bytes,
        "algo": resolved_algo,
        "multi_node": multi_node,
    }
    comm_op = CommOp(
        comm_id=cid, collective=coll, participants=parts, msg_bytes=S,
        algo=resolved_algo, protocol=proto_pref, gpus_per_node=gpn, topk=int(topk),
        chunk_bytes=int(chunk_bytes), overlap=bool(overlap), metadata=meta_out,
    )
    comm_op.validate()
    for ph in phases:
        for m in ph["messages"]:
            m.validate()
    plan = [{"name": f"p{i}:{ph['name']}", "phase_index": i, "messages": ph["messages"]}
            for i, ph in enumerate(phases)]
    return comm_op, plan


__all__ = ["plan_collective"]
