"""
modules/kernel_isa/src/l2_io/collectives.py — L2-io collective / protocol planner.

Turns a semantic `CommOp` into a phase-ordered `FabricMessage` plan over the shared
`SystemTopology`.  This module owns *what* each GPU sends to whom, algorithm choice
(one-shot / two-shot full-mesh / ring / tree / recursive-halving-doubling / hierarchical
xGMI+RDMA / SHARP-like in-network reduction), chunking, per-chunk multi-rail hints and
multi-node token-dedup factor; it never decides link-level timing (that is L1-memio).

Algorithms implemented:
  - allreduce     : oneshot (direct all-to-all reduce), twoshot (RS + AG full mesh),
                    ring (N-1 sequential ring steps for RS and AG),
                    tree (reduce-up / broadcast-down binomial tree),
                    rhd (recursive halving-doubling, log2(N) RS + AG steps),
                    hierarchical (intra-node xGMI RS/AG + inter-node RHD or ring steps),
                    sharp (intra-node RS + NIC/leaf/spine in-network reduction + intra AG)
  - alltoall      : direct single-node; hierarchical DeepEP/MoRI-style dispatch/combine
                    with expected node-level token dedup gamma
  - allgather     : pairwise or ring-step shard gather
  - reducescatter : pairwise or ring-step shard reduce-scatter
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


def _split_msg(
    comm_id: str, phase_idx: int, phase_name: str, idx: int, src: int, dst: int,
    size: int, protocol: str, kind: str, chunk_bytes: int,
    n_rails: int = 1, rail_base: int = 0, src_die: str = "", dst_die: str = "",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> List[FabricMessage]:
    out: List[FabricMessage] = []
    if size <= 0 or (src == dst and not (src_die or dst_die)):
        return out
    size = int(size)
    extra = dict(extra_meta or {})
    use_rail = int(n_rails) > 1

    def _mk(sz: int, ci: Optional[int], suffix: str) -> FabricMessage:
        meta = {"phase_name": phase_name}
        meta.update(extra)
        if use_rail:
            meta["rail"] = int((rail_base + (ci or 0)) % int(n_rails))
        if ci is not None:
            meta["chunk_index"] = ci
        return FabricMessage(
            msg_id=f"{comm_id}:p{phase_idx}:{idx}:{suffix}", comm_id=comm_id,
            src_gpu=int(src), dst_gpu=int(dst), size_bytes=int(sz),
            protocol=protocol, phase=int(phase_idx), kind=kind,
            src_die=src_die, dst_die=dst_die, ready_us=0.0, metadata=meta,
        )

    if chunk_bytes and chunk_bytes > 0 and size > chunk_bytes:
        off = 0
        ci = 0
        while off < size:
            sz = min(int(chunk_bytes), size - off)
            out.append(_mk(sz, ci, f"c{ci}"))
            off += sz
            ci += 1
    elif use_rail and protocol == "rdma" and size >= max(4096, int(n_rails) * 1024):
        # Multi-rail fine-grained striping: large RDMA messages are striped across all
        # rails so a single collective step can use the full multi-NIC bandwidth.
        base = size // int(n_rails)
        rem = size % int(n_rails)
        for i in range(int(n_rails)):
            sz = base + (1 if i < rem else 0)
            if sz <= 0:
                continue
            m = _mk(sz, i, f"r{i}")
            m.metadata["stripe_index"] = i
            out.append(m)
    else:
        out.append(_mk(size, 0 if use_rail else None, "m"))
    return out


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _rhd_step_sizes(total_bytes: int, m: int) -> List[int]:
    """Per-step message sizes for recursive halving-doubling over m peers (m power of 2)."""
    if not _is_power_of_two(m) or m <= 1:
        return []
    steps = int(round(math.log2(m)))
    return [max(1, int(total_bytes) // (1 << (s + 1))) for s in range(steps)]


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
    phase_by_name: Dict[str, Dict[str, Any]] = {}

    topo_meta = (topology.metadata or {}).get("topology", {}) or {}
    rails_meta = int(topo_meta.get("rails", 0) or 0)
    nic_dies = topology.dies_by_kind("nic")
    rails_die = (len(nic_dies) // max(1, int(topology.gpus))) if nic_dies else 0
    n_rails = max(1, rails_meta or rails_die or 1)
    meta_in.setdefault("n_rails", n_rails)
    leaves_per_rail = int(topo_meta.get("leaves_per_rail", 0) or 0) or max(1, int(math.ceil(int(topology.nodes) / 8.0)))
    single_leaf = leaves_per_rail <= 1

    def _phase(name: str, reuse: bool = False) -> Dict[str, Any]:
        if reuse and name in phase_by_name:
            return phase_by_name[name]
        ph = {"name": name, "messages": []}
        phases.append(ph)
        phase_by_name[name] = ph
        return ph

    def _add(ph: Dict[str, Any], src: int, dst: int, size: int, proto: str, kind: str = "data",
             src_die: str = "", dst_die: str = "", in_network_reduce: bool = False,
             rail: Optional[int] = None, msg_meta: Optional[Dict[str, Any]] = None):
        pidx = len(phases) - 1
        idx = len(ph["messages"])
        chunk = int(meta_in.get("chunk_bytes", chunk_bytes) or 0)
        use_rails = n_rails if proto in ("auto", "rdma", "hybrid") else 1
        if rail is not None:
            rail_base = int(rail)
        else:
            rail_base = (idx + int(src) + int(dst)) % max(1, use_rails)
        extra = dict(msg_meta or {})
        if in_network_reduce:
            extra["in_network_reduce"] = True
        ph["messages"].extend(_split_msg(
            cid, pidx, ph["name"], idx, src, dst, int(size), proto, kind, chunk,
            n_rails=use_rails, rail_base=rail_base, src_die=src_die, dst_die=dst_die,
            extra_meta=extra,
        ))

    def _add_ring(prefix: str, peers: List[int], total_bytes: int, proto: str) -> None:
        m = len(peers)
        if m < 2 or total_bytes <= 0:
            return
        shard = max(1, int(total_bytes) // max(1, m))
        for s in range(m - 1):
            ph = _phase(f"{prefix}_rs_step{s}")
            for i, a in enumerate(peers):
                b = peers[(i + 1) % m]
                _add(ph, a, b, shard, proto, msg_meta={"algo_detail": "ring", "step": s, "stage": "rs"})
        for s in range(m - 1):
            ph = _phase(f"{prefix}_ag_step{s}")
            for i, a in enumerate(peers):
                b = peers[(i + 1) % m]
                _add(ph, a, b, shard, proto, msg_meta={"algo_detail": "ring", "step": s, "stage": "ag"})

    def _add_tree(prefix: str, peers: List[int], total_bytes: int, proto: str) -> None:
        m = len(peers)
        if m < 2 or total_bytes <= 0:
            return
        # Reduce up a binary tree: at each level the upper half sends to the lower half.
        active = list(peers)
        up_levels: List[List[Tuple[int, int]]] = []
        while len(active) > 1:
            half = (len(active) + 1) // 2
            pairs = [(active[i], active[half + i]) for i in range(len(active) - half)]
            up_levels.append(pairs)
            active = active[:half]
        for lv, pairs in enumerate(up_levels):
            ph = _phase(f"{prefix}_reduce_level{lv}")
            for parent, child in pairs:
                _add(ph, child, parent, max(1, int(total_bytes)), proto,
                     msg_meta={"algo_detail": "tree", "level": lv, "stage": "reduce"})
        for lv in range(len(up_levels) - 1, -1, -1):
            ph = _phase(f"{prefix}_broadcast_level{lv}")
            for parent, child in up_levels[lv]:
                _add(ph, parent, child, max(1, int(total_bytes)), proto,
                     msg_meta={"algo_detail": "tree", "level": lv, "stage": "broadcast"})

    def _add_rhd(prefix: str, peers: List[int], total_bytes: int, proto: str) -> str:
        m = len(peers)
        if m < 2 or total_bytes <= 0:
            return "noop"
        if _is_power_of_two(m):
            sizes = _rhd_step_sizes(total_bytes, m)
            steps = len(sizes)
            for s in range(steps):
                ph = _phase(f"{prefix}_rhd_rs_step{s}")
                for i, a in enumerate(peers):
                    partner = i ^ (1 << s)
                    if partner < m and partner > i:
                        _add(ph, a, peers[partner], sizes[s], proto,
                             msg_meta={"algo_detail": "rhd", "step": s, "stage": "rs"})
                        _add(ph, peers[partner], a, sizes[s], proto,
                             msg_meta={"algo_detail": "rhd", "step": s, "stage": "rs"})
            for s in range(steps - 1, -1, -1):
                ph = _phase(f"{prefix}_rhd_ag_step{s}")
                for i, a in enumerate(peers):
                    partner = i ^ (1 << s)
                    if partner < m and partner > i:
                        _add(ph, a, peers[partner], sizes[s], proto,
                             msg_meta={"algo_detail": "rhd", "step": s, "stage": "ag"})
                        _add(ph, peers[partner], a, sizes[s], proto,
                             msg_meta={"algo_detail": "rhd", "step": s, "stage": "ag"})
            return "rhd"
        # Non-power-of-two fallback: ring steps (still phase-serialized).
        _add_ring(prefix, peers, total_bytes, proto)
        return "ring_fallback"

    node_groups = _node_groups(parts, gpn)
    multi_node = len(node_groups) > 1
    resolved_algo = str(algo or "auto").strip().lower()
    proto_pref = str(protocol or "auto").strip().lower()

    if coll == "allreduce":
        if multi_node:
            if resolved_algo == "auto":
                resolved_algo = "hierarchical"
            if resolved_algo in ("hierarchical", "hierarchical_rhd", "rhd_hierarchical"):
                resolved_algo = "hierarchical"
            if resolved_algo == "sharp":
                # ---- SHARP-like in-network reduction -------------------------
                k_max = max(len(g) for g in node_groups) if node_groups else 1
                shard = max(1, S // max(1, k_max))
                ph0 = _phase("intra_reduce_scatter")
                for G in node_groups:
                    for a in G:
                        for b in G:
                            if a != b:
                                _add(ph0, a, b, shard, "xgmi")
                n_nodes = len(node_groups)
                # Per-slot messages: each GPU slot across nodes is reduced in the fabric.
                slot_leaf: Dict[Tuple[int, int], str] = {}
                for slot in range(k_max):
                    for ni, G in enumerate(node_groups):
                        if slot >= len(G):
                            continue
                        g = G[slot]
                        rail = slot % n_rails
                        g_node = int(g) // gpn
                        leaf_l = min(leaves_per_rail - 1, g_node // 8)
                        leaf_id = f"leaf-r{rail}-l{leaf_l}"
                        slot_leaf[(slot, g)] = leaf_id
                if single_leaf:
                    ph_up = _phase("sharp_leaf_reduce")
                    for slot in range(k_max):
                        for ni, G in enumerate(node_groups):
                            if slot >= len(G):
                                continue
                            g = G[slot]
                            leaf_id = slot_leaf[(slot, g)]
                            _add(ph_up, g, g, shard, "rdma", src_die=topology.gpu_iod_die(g),
                                 dst_die=leaf_id, in_network_reduce=True,
                                 msg_meta={"algo_detail": "sharp", "slot": slot, "stage": "leaf_reduce"})
                    ph_dn = _phase("sharp_leaf_broadcast")
                    for slot in range(k_max):
                        for ni, G in enumerate(node_groups):
                            if slot >= len(G):
                                continue
                            g = G[slot]
                            leaf_id = slot_leaf[(slot, g)]
                            _add(ph_dn, g, g, shard, "rdma", src_die=leaf_id,
                                 dst_die=topology.gpu_iod_die(g), in_network_reduce=False,
                                 msg_meta={"algo_detail": "sharp", "slot": slot, "stage": "leaf_broadcast"})
                else:
                    ph_up = _phase("sharp_leaf_reduce")
                    for slot in range(k_max):
                        for ni, G in enumerate(node_groups):
                            if slot >= len(G):
                                continue
                            g = G[slot]
                            leaf_id = slot_leaf[(slot, g)]
                            _add(ph_up, g, g, shard, "rdma", src_die=topology.gpu_iod_die(g),
                                 dst_die=leaf_id, in_network_reduce=True,
                                 msg_meta={"algo_detail": "sharp", "slot": slot, "stage": "leaf_reduce"})
                    # Unique leaves per rail; reduce at spine then broadcast down.
                    leaves_by_rail: Dict[int, List[str]] = defaultdict(list)
                    for (slot, g), leaf_id in sorted(slot_leaf.items()):
                        r = slot % n_rails
                        if leaf_id not in leaves_by_rail[r]:
                            leaves_by_rail[r].append(leaf_id)
                    ph_l2s = _phase("sharp_leaf_to_spine_reduce")
                    ph_s2l = _phase("sharp_spine_broadcast")
                    for slot in range(k_max):
                        rail = slot % n_rails
                        leaves = leaves_by_rail.get(rail, [])
                        if len(leaves) < 2:
                            continue
                        spine_id = f"spine-r{rail}-s0"
                        rep_gpu = next((G[slot] for G in node_groups if slot < len(G)), parts[0])
                        for leaf_id in leaves:
                            _add(ph_l2s, rep_gpu, rep_gpu, shard, "rdma", src_die=leaf_id,
                                 dst_die=spine_id, in_network_reduce=True,
                                 msg_meta={"algo_detail": "sharp", "slot": slot, "stage": "leaf_to_spine"})
                            _add(ph_s2l, rep_gpu, rep_gpu, shard, "rdma", src_die=spine_id,
                                 dst_die=leaf_id, in_network_reduce=False,
                                 msg_meta={"algo_detail": "sharp", "slot": slot, "stage": "spine_broadcast"})
                    ph_dn = _phase("sharp_leaf_broadcast")
                    for slot in range(k_max):
                        for ni, G in enumerate(node_groups):
                            if slot >= len(G):
                                continue
                            g = G[slot]
                            leaf_id = slot_leaf[(slot, g)]
                            _add(ph_dn, g, g, shard, "rdma", src_die=leaf_id,
                                 dst_die=topology.gpu_iod_die(g),
                                 msg_meta={"algo_detail": "sharp", "slot": slot, "stage": "leaf_broadcast"})
                ph3 = _phase("intra_allgather")
                for G in node_groups:
                    for a in G:
                        for b in G:
                            if a != b:
                                _add(ph3, a, b, shard, "xgmi")
                meta_in["in_network_reduction"] = "sharp"
                meta_in["sharp_slots"] = k_max
                meta_in["sharp_single_leaf"] = bool(single_leaf)
                meta_in["inter_algo"] = "sharp"
            elif resolved_algo == "hierarchical":
                k_max = max(len(g) for g in node_groups) if node_groups else 1
                shard = max(1, S // max(1, k_max))
                ph0 = _phase("intra_reduce_scatter")
                for G in node_groups:
                    for a in G:
                        for b in G:
                            if a != b:
                                _add(ph0, a, b, shard, "xgmi")

                # Inter-node allreduce of each GPU slot's shard using true step-wise
                # recursive halving-doubling when node count is a power of two,
                # otherwise phase-serialized ring steps.
                n_nodes = len(node_groups)
                slots_peers: List[Tuple[int, List[int]]] = []
                for slot in range(k_max):
                    peers = [G[slot] for G in node_groups if slot < len(G)]
                    if len(peers) > 1:
                        slots_peers.append((slot, peers))
                max_peers = max((len(p) for _, p in slots_peers), default=0)
                inter_algo = "rhd" if (max_peers > 1 and _is_power_of_two(max_peers) and all(_is_power_of_two(len(p)) for _, p in slots_peers)) else "ring"
                if inter_algo == "rhd":
                    steps = int(round(math.log2(max_peers)))
                    for s in range(steps):
                        ph = _phase(f"inter_rhd_rs_step{s}")
                        for slot, peers in slots_peers:
                            m = len(peers)
                            if not _is_power_of_two(m) or s >= int(round(math.log2(m))):
                                continue
                            # Per-peer-set shard size (all slots share shard, but guard uneven last node).
                            sz = max(1, shard // (1 << (s + 1)))
                            for i, a in enumerate(peers):
                                partner = i ^ (1 << s)
                                if partner > i and partner < m:
                                    _add(ph, a, peers[partner], sz, "rdma",
                                         msg_meta={"algo_detail": "rhd", "step": s, "stage": "rs", "slot": slot})
                                    _add(ph, peers[partner], a, sz, "rdma",
                                         msg_meta={"algo_detail": "rhd", "step": s, "stage": "rs", "slot": slot})
                    for s in range(steps - 1, -1, -1):
                        ph = _phase(f"inter_rhd_ag_step{s}")
                        for slot, peers in slots_peers:
                            m = len(peers)
                            if not _is_power_of_two(m) or s >= int(round(math.log2(m))):
                                continue
                            sz = max(1, shard // (1 << (s + 1)))
                            for i, a in enumerate(peers):
                                partner = i ^ (1 << s)
                                if partner > i and partner < m:
                                    _add(ph, a, peers[partner], sz, "rdma",
                                         msg_meta={"algo_detail": "rhd", "step": s, "stage": "ag", "slot": slot})
                                    _add(ph, peers[partner], a, sz, "rdma",
                                         msg_meta={"algo_detail": "rhd", "step": s, "stage": "ag", "slot": slot})
                else:
                    for s in range(max(0, max_peers - 1)):
                        ph = _phase(f"inter_ring_rs_step{s}")
                        for slot, peers in slots_peers:
                            m = len(peers)
                            if m < 2:
                                continue
                            sz = max(1, shard // m)
                            for i, a in enumerate(peers):
                                _add(ph, a, peers[(i + 1) % m], sz, "rdma",
                                     msg_meta={"algo_detail": "ring", "step": s, "stage": "rs", "slot": slot})
                    for s in range(max(0, max_peers - 1)):
                        ph = _phase(f"inter_ring_ag_step{s}")
                        for slot, peers in slots_peers:
                            m = len(peers)
                            if m < 2:
                                continue
                            sz = max(1, shard // m)
                            for i, a in enumerate(peers):
                                _add(ph, a, peers[(i + 1) % m], sz, "rdma",
                                     msg_meta={"algo_detail": "ring", "step": s, "stage": "ag", "slot": slot})
                ph3 = _phase("intra_allgather")
                for G in node_groups:
                    for a in G:
                        for b in G:
                            if a != b:
                                _add(ph3, a, b, shard, "xgmi")
                meta_in["inter_algo"] = inter_algo
                meta_in["inter_nodes"] = n_nodes
            elif resolved_algo == "ring":
                _add_ring("allreduce", parts, S, proto_pref if proto_pref != "auto" else "auto")
            elif resolved_algo == "tree":
                _add_tree("allreduce", parts, S, proto_pref if proto_pref != "auto" else "auto")
            elif resolved_algo == "rhd":
                meta_in["rhd_mode"] = _add_rhd("allreduce", parts, S, proto_pref if proto_pref != "auto" else "auto")
            else:
                # flat oneshot/twoshot across all nodes over RDMA
                proto_flat = "rdma" if proto_pref == "auto" else proto_pref
                if resolved_algo == "oneshot":
                    ph = _phase("allreduce_oneshot_flat")
                    for a in parts:
                        for b in parts:
                            if a != b:
                                _add(ph, a, b, S, proto_flat)
                else:
                    ph1 = _phase("reduce_scatter_flat")
                    ph2 = _phase("allgather_flat")
                    shard = max(1, S // max(1, n))
                    for a in parts:
                        for b in parts:
                            if a != b:
                                _add(ph1, a, b, shard, proto_flat)
                                _add(ph2, a, b, shard, proto_flat)
        else:
            if resolved_algo == "auto":
                resolved_algo = "oneshot" if (n <= 2 or S < 64 * 1024) else "twoshot"
            proto_local = proto_pref if proto_pref != "auto" else "xgmi"
            if resolved_algo == "oneshot":
                ph = _phase("allreduce_oneshot")
                for a in parts:
                    for b in parts:
                        if a != b:
                            _add(ph, a, b, max(1, S), proto_local)
            elif resolved_algo == "ring":
                _add_ring("allreduce", parts, S, proto_local)
            elif resolved_algo == "tree":
                _add_tree("allreduce", parts, S, proto_local)
            elif resolved_algo == "rhd":
                meta_in["rhd_mode"] = _add_rhd("allreduce", parts, S, proto_local)
            else:  # twoshot
                resolved_algo = "twoshot"
                shard = max(1, S // max(1, n))
                ph_rs = _phase("reduce_scatter")
                ph_ag = _phase("allgather")
                for a in parts:
                    for b in parts:
                        if a != b:
                            _add(ph_rs, a, b, shard, proto_local)
                            _add(ph_ag, a, b, shard, proto_local)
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
        shard = max(1, S // max(1, n))
        if resolved_algo == "ring":
            for s in range(max(0, n - 1)):
                ph = _phase(f"{coll}_step{s}")
                for i, a in enumerate(parts):
                    b = parts[(i + 1) % n]
                    _add(ph, a, b, shard, proto_pref if proto_pref in ("xgmi", "rdma") else "auto",
                         msg_meta={"algo_detail": "ring", "step": s})
        else:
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
        if resolved_algo == "tree":
            # Binary broadcast tree layered by level.
            active = [root]
            remaining = [p for p in parts if p != root]
            lv = 0
            while remaining:
                nxt: List[int] = []
                senders = active[:]
                # Each current node sends to up to 2 new children per level concurrently.
                ph_lv = _phase(f"broadcast_level{lv}")
                idx = 0
                for snd in senders:
                    for _ in range(2):
                        if idx >= len(remaining):
                            break
                        child = remaining[idx]
                        _add(ph_lv, snd, child, max(1, S),
                             proto_pref if proto_pref != "auto" else "auto")
                        nxt.append(child)
                        idx += 1
                active = nxt
                remaining = remaining[idx:]
                lv += 1
        else:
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
        "n_rails": n_rails,
        "leaves_per_rail": leaves_per_rail,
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
