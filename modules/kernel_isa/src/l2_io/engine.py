"""
modules/kernel_isa/src/l2_io/engine.py — L2-io collective / network evaluation engine.

The engine composes:
  1. `collectives.plan_collective` — algorithm/phases/message stream (L2-io semantics)
  2. `modules.microarch.python.memio.simulate_memio` — die-aware L1-memio flow/packet
     timing including xGMI3 / RDMA / leaf-spine links, credit flow control, ECN/PFC metrics
  3. optional compute/communication overlap accounting (`compute_us` window)

Outputs the versioned `IoPerfReport` dict with phase timings, per-link utilization /
queueing / credit stalls, per-Die traffic breakdown and bottleneck list.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from contracts import (
    FabricMessageStream,
    IoPerfReport,
    SystemTopology,
    build_system_topology,
)
from modules.microarch.python.memio import simulate_memio

from .collectives import plan_collective

_DEFAULT_ENERGY_PJ_PER_BYTE = {
    "xgmi": 3.0, "rdma": 4.0, "pcie": 5.0, "switch_reduce": 2.0,
    "switch": 1.5, "hbm": 6.0, "l2": 0.5, "die": 1.0, "noc": 1.0,
}
_DEFAULT_BALANCED_WEIGHTS = {"latency": 0.5, "throughput": 0.1, "tail": 0.2, "energy": 0.2}
# Process-local autotune result cache; optionally persisted via `autotune_cache_path`.
_AUTOTUNE_CACHE: Dict[str, Dict[str, Any]] = {}


def _energy_pj_table(topology: SystemTopology) -> Dict[str, float]:
    table = dict(_DEFAULT_ENERGY_PJ_PER_BYTE)
    raw = ((topology.metadata or {}).get("io_calibration", {}) or {}).get("energy", {}) or {}
    pj = raw.get("pj_per_byte", raw) if isinstance(raw, dict) else {}
    if isinstance(pj, dict):
        for k, v in pj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                table[str(k)] = float(v)
    return table


def _link_energy_uj(link_metrics: List[Dict[str, Any]], pj_table: Dict[str, float]) -> float:
    total_pj = 0.0
    for lm in link_metrics or []:
        coef = float(pj_table.get(str(lm.get("kind", "")), 1.0))
        total_pj += float(lm.get("tx_bytes", 0) or 0) * coef
    return round(total_pj / 1e6, 6)


def _pareto_frontier(rows: List[Dict[str, Any]]) -> List[str]:
    """Non-dominated candidates over (total_us, latency_p99_us, energy_uj) — lower is better."""
    keys = ("total_us", "latency_p99_us", "energy_uj")
    front: List[str] = []
    for r in rows:
        dominated = False
        for q in rows:
            if q is r:
                continue
            if all(float(q.get(k, 0.0)) <= float(r.get(k, 0.0)) + 1e-12 for k in keys) and any(
                float(q.get(k, 0.0)) < float(r.get(k, 0.0)) - 1e-12 for k in keys
            ):
                dominated = True
                break
        if not dominated:
            front.append(str(r["algo"]))
    return sorted(front)


def _candidate_score(row: Dict[str, Any], rows: List[Dict[str, Any]], objective: str,
                     weights: Dict[str, float]) -> float:
    if objective == "latency":
        return float(row["total_us"])
    if objective == "tail":
        return float(row["latency_p99_us"])
    if objective == "energy":
        return float(row["energy_uj"])
    if objective == "throughput":
        return -float(row["throughput_gbps"])
    # balanced: normalized weighted cost (lower is better)
    mins = {k: max(1e-12, min(float(r.get(k, 0.0)) for r in rows))
            for k in ("total_us", "latency_p99_us", "energy_uj")}
    max_tp = max(max(1e-12, float(r.get("throughput_gbps", 0.0))) for r in rows)
    tp = float(row.get("throughput_gbps", 0.0))
    tp_cost = (max_tp / tp) if tp > 0 else 1e9
    return (float(weights.get("latency", 0.5)) * float(row["total_us"]) / mins["total_us"]
            + float(weights.get("tail", 0.2)) * float(row["latency_p99_us"]) / mins["latency_p99_us"]
            + float(weights.get("energy", 0.2)) * float(row["energy_uj"]) / mins["energy_uj"]
            + float(weights.get("throughput", 0.1)) * tp_cost)


def _empty_report(topology: SystemTopology, fidelity: str, compute_us: float, overlap: bool, meta: Dict[str, Any]) -> Dict[str, Any]:
    rep = IoPerfReport(
        fidelity=fidelity, total_us=round(max(0.0, float(compute_us)), 6),
        compute_us=round(max(0.0, float(compute_us)), 6), exposed_io_us=0.0,
        phases_us=[], latency_p50_us=0.0, latency_p99_us=0.0,
        link_metrics=[], die_metrics=[], bottlenecks=[],
        metadata={
            **meta, "io_makespan_us": 0.0, "num_flows": 0, "overlap": bool(overlap),
            "phase_completion_us": {}, "flow_summary": [], "topology": topology.name,
            "engine": "python", "cpp_fallback_reason": "",
            "sharp": {"enabled": False, "reduce_links": 0},
        },
    )
    rep.validate()
    return rep.to_dict()


def _merge_link_metrics(acc: Dict[str, Dict[str, Any]], rows: List[Dict[str, Any]]):
    for r in rows:
        lid = r["link_id"]
        cur = acc.get(lid)
        if cur is None:
            cur = dict(r)
            cur["_q_sum"] = float(r.get("avg_queue_delay_us", 0.0)) * max(1, int(r.get("num_flows", 0)))
            acc[lid] = cur
            continue
        n_prev = max(1, int(cur.get("num_flows", 0)))
        n_add = max(1, int(r.get("num_flows", 0)))
        cur["tx_bytes"] = int(cur.get("tx_bytes", 0)) + int(r.get("tx_bytes", 0))
        cur["busy_us"] = round(float(cur.get("busy_us", 0.0)) + float(r.get("busy_us", 0.0)), 6)
        cur["num_flows"] = int(cur.get("num_flows", 0)) + int(r.get("num_flows", 0))
        cur["num_packets"] = int(cur.get("num_packets", 0)) + int(r.get("num_packets", 0))
        cur["_q_sum"] = float(cur.get("_q_sum", 0.0)) + float(r.get("avg_queue_delay_us", 0.0)) * n_add
        cur["avg_queue_delay_us"] = round(cur["_q_sum"] / max(1, n_prev + n_add), 6)
        cur["max_queue_delay_us"] = round(max(float(cur.get("max_queue_delay_us", 0.0)), float(r.get("max_queue_delay_us", 0.0))), 6)
        cur["credit_stalls"] = int(cur.get("credit_stalls", 0)) + int(r.get("credit_stalls", 0))
        cur["credit_stall_us"] = round(float(cur.get("credit_stall_us", 0.0)) + float(r.get("credit_stall_us", 0.0)), 6)
        cur["ecn_marks"] = int(cur.get("ecn_marks", 0)) + int(r.get("ecn_marks", 0))
        cur["cnp_sent"] = int(cur.get("cnp_sent", 0)) + int(r.get("cnp_sent", 0))
        cur["cnp_suppressed"] = int(cur.get("cnp_suppressed", 0)) + int(r.get("cnp_suppressed", 0))
        cur["pfc_pause_us"] = round(float(cur.get("pfc_pause_us", 0.0)) + float(r.get("pfc_pause_us", 0.0)), 6)
        cur["pfc_pause_frames"] = int(cur.get("pfc_pause_frames", 0)) + int(r.get("pfc_pause_frames", 0))
        cur["pfc_watchdog_hits"] = int(cur.get("pfc_watchdog_hits", 0)) + int(r.get("pfc_watchdog_hits", 0))
        cur["max_queue_bytes"] = int(max(int(cur.get("max_queue_bytes", 0)), int(r.get("max_queue_bytes", 0))))


def _merge_die_metrics(acc: Dict[str, Dict[str, Any]], rows: List[Dict[str, Any]]):
    for r in rows:
        did = r["die_id"]
        cur = acc.get(did)
        if cur is None:
            cur = dict(r)
            acc[did] = cur
            continue
        for k in ("tx_bytes", "rx_bytes", "hbm_bytes", "l2_bytes", "fabric_bytes", "memory_bytes"):
            cur[k] = int(cur.get(k, 0)) + int(r.get(k, 0))


class L2IoEngine:
    """L2-io planner + evaluator over a shared die-aware `SystemTopology`."""

    def __init__(
        self,
        topology: Optional[SystemTopology] = None,
        arch: str = "mi300x",
        gpus: int = 8,
        nodes: Optional[int] = None,
        gpus_per_node: int = 8,
        fidelity: str = "flow",
        nics_per_gpu: Optional[int] = None,
        include_scale_out: bool = True,
        io_cal_path: Optional[str] = None,
        no_io_cal: bool = False,
    ):
        if fidelity not in ("flow", "packet"):
            raise ValueError(f"fidelity must be 'flow' or 'packet', got {fidelity!r}")
        self.fidelity = fidelity
        self.topology = topology or build_system_topology(
            arch=arch, gpus=gpus, nodes=nodes, gpus_per_node=gpus_per_node,
            nics_per_gpu=nics_per_gpu, include_scale_out=include_scale_out,
            io_cal_path=io_cal_path, no_io_cal=no_io_cal,
        )

    def plan(self, collective: str, msg_bytes: int, **kwargs):
        return plan_collective(self.topology, collective, msg_bytes, **kwargs)

    def _autotune_candidates(self, collective: str, msg_bytes: int,
                             participants: Optional[List[int]], passed_algo: str) -> List[str]:
        coll = str(collective or "").lower()
        parts = list(participants) if participants is not None else list(range(int(self.topology.gpus)))
        gpn = max(1, int(self.topology.gpus_per_node or 8))
        multi = len({int(p) // gpn for p in parts}) > 1
        if coll == "allreduce":
            cands = ["hierarchical", "sharp", "rhd", "ring"] if multi else ["twoshot", "ring", "rhd", "tree", "oneshot"]
        elif coll == "alltoall":
            cands = ["hierarchical", "direct"] if multi else ["direct"]
        elif coll in ("allgather", "reducescatter"):
            cands = ["pairwise", "ring"]
        elif coll == "broadcast":
            cands = ["flat", "tree"]
        elif coll == "pd_kv_transfer":
            cands = ["pairwise"]
        else:
            cands = ["oneshot" if coll == "allreduce" else "auto"]
        pa = str(passed_algo or "auto").lower()
        if pa not in ("auto", "autotune", "auto-tune") and pa not in cands:
            cands = [pa] + cands
        return cands

    def evaluate(
        self,
        collective: str,
        msg_bytes: int,
        participants: Optional[List[int]] = None,
        compute_us: float = 0.0,
        overlap: Optional[bool] = None,
        fidelity: Optional[str] = None,
        ecn_delay_us: float = 5.0,
        pfc_delay_us: float = 50.0,
        max_packets: int = 200000,
        dcqcn: Optional[bool] = None,
        coherence: Optional[str] = None,
        backend: str = "python",
        cpp_bin: Optional[str] = None,
        autotune: Optional[bool] = None,
        objective: str = "latency",
        weights: Optional[Dict[str, float]] = None,
        autotune_fidelity: str = "flow",
        autotune_topk: int = 3,
        use_autotune_cache: bool = True,
        autotune_cache_path: Optional[str] = None,
        **plan_kwargs,
    ) -> Dict[str, Any]:
        plan_kwargs = dict(plan_kwargs)
        passed_algo = str(plan_kwargs.pop("algo", "auto") or "auto")
        want_autotune = (autotune is True) or (autotune is None and passed_algo.lower() in ("autotune", "auto-tune"))
        if want_autotune:
            obj = str(objective or "latency").lower()
            if obj not in ("latency", "throughput", "tail", "energy", "balanced"):
                raise ValueError(f"objective must be latency|throughput|tail|energy|balanced, got {objective!r}")
            afid = str(autotune_fidelity or "flow").lower()
            if afid not in ("flow", "packet", "shortlist_packet"):
                raise ValueError(f"autotune_fidelity must be flow|packet|shortlist_packet, got {autotune_fidelity!r}")
            wts = dict(_DEFAULT_BALANCED_WEIGHTS)
            if isinstance(weights, dict):
                wts.update({k: float(v) for k, v in weights.items() if isinstance(v, (int, float))})
            cands = self._autotune_candidates(collective, msg_bytes, participants, passed_algo)
            pj_table = _energy_pj_table(self.topology)
            io_cal = (self.topology.metadata or {}).get("io_calibration", {}) or {}
            # Full plan fingerprint (incl. metadata such as pairs/root_gpu/src_gpu/dst_gpu):
            # a partial key collided across different communication plans (review H-2).
            plan_fp = {k: plan_kwargs[k] for k in sorted(plan_kwargs)}
            plan_digest = hashlib.blake2b(
                json.dumps(plan_fp, sort_keys=True, default=str).encode("utf-8"), digest_size=16,
            ).hexdigest()
            key_obj = {
                "topology": self.topology.name, "gpus": int(self.topology.gpus),
                "nodes": int(self.topology.nodes), "gpn": int(self.topology.gpus_per_node),
                "cal_sha": io_cal.get("sha256", ""),
                "failed": sorted(str(x) for x in ((self.topology.metadata or {}).get("failed_links", []) or [])),
                "energy": pj_table,
                "collective": str(collective).lower(), "msg_bytes": int(msg_bytes),
                "participants": list(participants) if participants is not None else "all",
                "candidates": list(cands), "objective": obj,
                "weights": wts if obj == "balanced" else None,
                "autotune_fidelity": afid,
                "topk": int(autotune_topk) if afid == "shortlist_packet" else None,
                "dcqcn": dcqcn, "coherence": coherence,
                "packet_params": {"ecn_delay_us": ecn_delay_us, "pfc_delay_us": pfc_delay_us,
                                  "max_packets": max_packets} if afid != "flow" else None,
                "plan": plan_fp,
                "plan_digest": plan_digest,
            }
            cache_key = hashlib.blake2b(
                json.dumps(key_obj, sort_keys=True, default=str).encode("utf-8"), digest_size=20,
            ).hexdigest()
            cache_store = _AUTOTUNE_CACHE
            file_cache: Dict[str, Any] = {}
            if autotune_cache_path and os.path.isfile(autotune_cache_path):
                try:
                    with open(autotune_cache_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        file_cache = loaded
                except Exception:
                    file_cache = {}
            cache_hit = False
            cached = None
            cand_errors: List[Dict[str, str]] = []
            cache_write_error = ""
            if use_autotune_cache:
                if cache_key in cache_store:
                    cached = cache_store[cache_key]
                elif cache_key in file_cache:
                    cached = file_cache[cache_key]
                    _AUTOTUNE_CACHE[cache_key] = cached
            if cached is not None:
                cand_rows = copy.deepcopy(cached["candidates"])
                selected = str(cached["selected"])
                cand_errors = list(cached.get("errors", []) or [])
                cache_hit = True
            else:
                def _row_from(cand: str, rr: Dict[str, Any], fid_mode: str, shortlisted: bool) -> Dict[str, Any]:
                    meta = rr.get("metadata", {}) or {}
                    total_us = float(rr.get("total_us", 0.0))
                    wire = int(meta.get("total_wire_bytes", 0) or 0)
                    tp = round(wire * 8.0 / (total_us * 1000.0), 4) if total_us > 0 else 0.0
                    return {
                        "algo": cand, "fidelity": fid_mode,
                        "shortlisted": bool(shortlisted),
                        "total_us": round(total_us, 6),
                        "phases": len(rr.get("phases_us", [])),
                        "latency_p50_us": round(float(rr.get("latency_p50_us", 0.0)), 6),
                        "latency_p99_us": round(float(rr.get("latency_p99_us", 0.0)), 6),
                        "throughput_gbps": tp,
                        "energy_uj": _link_energy_uj(rr.get("link_metrics", []), pj_table),
                        "packet_mode_fallback": bool(meta.get("packet_mode_fallback", False)),
                    }

                def _eval_cand(cand: str, fid_mode: str) -> Optional[Dict[str, Any]]:
                    try:
                        return self.evaluate(
                            collective, msg_bytes, participants=participants,
                            compute_us=0.0, overlap=False, fidelity=fid_mode,
                            ecn_delay_us=ecn_delay_us, pfc_delay_us=pfc_delay_us,
                            max_packets=max_packets, dcqcn=dcqcn, coherence=coherence,
                            backend="python", cpp_bin=None, autotune=False, algo=cand, **plan_kwargs,
                        )
                    except Exception as exc:
                        # Candidates that fail evaluation are dropped, but never silently (review M-3).
                        cand_errors.append({
                            "algo": cand, "fidelity": fid_mode,
                            "error": f"{type(exc).__name__}: {exc}"[:300],
                        })
                        return None

                cand_rows: List[Dict[str, Any]] = []
                if afid in ("flow", "packet"):
                    score_fid = "packet" if afid == "packet" else "flow"
                    for cand in cands:
                        rr = _eval_cand(cand, score_fid)
                        if rr is not None:
                            cand_rows.append(_row_from(cand, rr, score_fid, True))
                else:  # shortlist_packet: flow pre-screen, packet/DCQCN re-evaluation of top-k
                    flow_rows: List[Dict[str, Any]] = []
                    for cand in cands:
                        rr = _eval_cand(cand, "flow")
                        if rr is not None:
                            flow_rows.append(_row_from(cand, rr, "flow", False))
                    if not flow_rows:
                        raise ValueError(f"autotune found no valid candidate for collective={collective!r}")
                    flow_rows.sort(key=lambda r: (_candidate_score(r, flow_rows, obj, wts), r["algo"]))
                    k = max(1, min(int(autotune_topk), len(flow_rows)))
                    short = [r["algo"] for r in flow_rows[:k]]
                    for r in flow_rows:
                        if r["algo"] in short:
                            rr = _eval_cand(r["algo"], "packet")
                            if rr is not None:
                                row = _row_from(r["algo"], rr, "packet", True)
                                cand_rows.append(row)
                            else:
                                r["shortlisted"] = True
                                cand_rows.append(r)
                        else:
                            cand_rows.append(r)
                if not cand_rows:
                    raise ValueError(f"autotune found no valid candidate for collective={collective!r}")
                pool = [r for r in cand_rows if r.get("shortlisted", True)] or cand_rows
                best = min(pool, key=lambda r: (_candidate_score(r, pool, obj, wts), r["algo"]))
                selected = str(best["algo"])
                cached = {
                    "selected": selected,
                    "best_us": float(best["total_us"]),
                    "candidates": cand_rows,
                    "objective": obj,
                    "weights": wts if obj == "balanced" else None,
                    "autotune_fidelity": afid,
                    "pareto_frontier": _pareto_frontier(cand_rows),
                    "errors": cand_errors,
                    "plan_digest": plan_digest,
                    "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                }
                if use_autotune_cache:
                    _AUTOTUNE_CACHE[cache_key] = cached
                    if autotune_cache_path:
                        file_cache[cache_key] = cached
                        try:
                            d = os.path.dirname(os.path.abspath(autotune_cache_path))
                            if d:
                                os.makedirs(d, exist_ok=True)
                            with open(autotune_cache_path, "w", encoding="utf-8") as f:
                                json.dump(file_cache, f, indent=2, ensure_ascii=False)
                        except Exception as exc:
                            cache_write_error = f"{type(exc).__name__}: {exc}"[:300]
            selected_row = next((r for r in cand_rows if r["algo"] == selected), cand_rows[0])
            res = self.evaluate(
                collective, msg_bytes, participants=participants,
                compute_us=compute_us, overlap=overlap, fidelity=fidelity,
                ecn_delay_us=ecn_delay_us, pfc_delay_us=pfc_delay_us,
                max_packets=max_packets, dcqcn=dcqcn, coherence=coherence,
                backend=backend, cpp_bin=cpp_bin, autotune=False, algo=selected, **plan_kwargs,
            )
            res.setdefault("metadata", {})["autotune"] = {
                "enabled": True,
                "selected": selected,
                "best_us": round(float(selected_row.get("total_us", 0.0)), 6),
                "candidates": cand_rows,
                "objective": obj,
                "weights": wts if obj == "balanced" else None,
                "autotune_fidelity": afid,
                "pareto_frontier": cached.get("pareto_frontier", _pareto_frontier(cand_rows)),
                "cache_hit": bool(cache_hit),
                "cache_key": cache_key,
                "plan_digest": plan_digest,
                "errors": cand_errors,
                "cache_write_error": cache_write_error,
                "objective_note": (
                    "multi-objective autotune over " + obj
                    + (" (flow pre-screen + packet/DCQCN re-evaluation of top-k)" if afid == "shortlist_packet"
                       else f" ({afid} fidelity); final run re-evaluated at requested fidelity on selected algorithm")
                ),
            }
            return res
        plan_kwargs["algo"] = passed_algo
        fid = fidelity or self.fidelity
        comm_op, plan = self.plan(collective, msg_bytes, participants=participants, **plan_kwargs)
        if overlap is None:
            overlap = bool(comm_op.overlap)
        compute_us = max(0.0, float(compute_us or 0.0))
        meta = {
            "collective": comm_op.collective,
            "algo": comm_op.algo,
            "protocol": comm_op.protocol,
            "msg_bytes": int(comm_op.msg_bytes),
            "participants": list(comm_op.participants),
            "n_gpus": len(comm_op.participants),
            "gpus_per_node": int(comm_op.gpus_per_node),
            "nodes": int(self.topology.nodes),
            "phase_names": [ph["name"] for ph in plan],
            "total_messages": int(comm_op.metadata.get("total_messages", 0)),
            "total_wire_bytes": int(comm_op.metadata.get("total_wire_bytes", 0)),
            "plan_metadata": {
                k: v for k, v in comm_op.metadata.items()
                if k in (
                    "dedup_gamma", "f_intra", "f_inter", "kv_chunk_bytes",
                    "inter_algo", "in_network_reduction", "rhd_mode", "n_rails",
                    "sharp_slots", "sharp_single_leaf",
                )
            },
            "topology": self.topology.name,
        }
        if not plan or all(not ph["messages"] for ph in plan):
            return _empty_report(self.topology, fid, compute_us, bool(overlap), meta)

        link_acc: Dict[str, Dict[str, Any]] = {}
        die_acc: Dict[str, Dict[str, Any]] = {}
        flow_summary: List[Dict[str, Any]] = []
        flow_latencies: List[float] = []
        phases_us: List[float] = []
        phase_done: Dict[str, float] = {}
        cursor = 0.0
        fallback_any = False
        packets_total = 0
        in_network_msgs_total = 0
        engines_used = set()
        cpp_fallback_reasons: List[str] = []
        dcqcn_acc: Dict[str, Any] = {}
        coherence_acc: Dict[str, Any] = {}

        def _accum_meta(acc: Dict[str, Any], row: Dict[str, Any]):
            for k, v in row.items():
                if isinstance(v, bool) or isinstance(v, (int, float)):
                    if k in (
                        "alpha", "alpha_init", "alpha_g", "alpha_decay_interval_us",
                        "min_rate_frac", "cwnd_init_bytes", "cnp_interval_us", "cnp_suppress_us",
                        "ecn_max_prob", "pfc_quantum_us", "pfc_watchdog_us", "line_bytes",
                        "dir_shards", "dir_capacity_lines", "probe_filter_levels",
                        "coherence_pipeline_width",
                    ):
                        acc.setdefault(k, v)
                    elif k == "ecn_mode":
                        acc.setdefault(k, v)
                    elif k in ("avg_rate_drop_pct", "max_rate_drop_pct"):
                        acc[k] = round(max(float(acc.get(k, 0.0)), float(v)), 3)
                    elif k == "min_final_rate_gbps":
                        prev = acc.get(k)
                        acc[k] = round(min(float(prev), float(v)), 3) if prev is not None else round(float(v), 3)
                    elif k == "enabled":
                        acc[k] = bool(acc.get(k, False) or bool(v))
                    else:
                        acc[k] = int(acc.get(k, 0)) + int(v)
                elif isinstance(v, dict):
                    acc.setdefault(k, {}).update(v)
                else:
                    acc.setdefault(k, v)

        for ph in plan:
            stream = FabricMessageStream(
                comm_ops=[comm_op],
                messages=copy.deepcopy(ph["messages"]),
                metadata={"phase_name": ph["name"]},
            )
            res = simulate_memio(
                self.topology, fabric_stream=stream, fidelity=fid,
                compute_us=0.0, overlap=False,
                ecn_delay_us=ecn_delay_us, pfc_delay_us=pfc_delay_us, max_packets=max_packets,
                dcqcn=dcqcn, coherence=coherence, backend=backend, cpp_bin=cpp_bin,
            )
            ph_us = float(res.get("metadata", {}).get("io_makespan_us", res["total_us"]))
            phases_us.append(round(ph_us, 6))
            phase_done[ph["name"]] = round(cursor + ph_us, 6)
            _merge_link_metrics(link_acc, res.get("link_metrics", []))
            _merge_die_metrics(die_acc, res.get("die_metrics", []))
            for fe in res.get("metadata", {}).get("flow_summary", []):
                fe2 = dict(fe)
                fe2["phase"] = ph["phase_index"]
                fe2["phase_name"] = ph["name"]
                fe2["end_us"] = round(float(fe2.get("end_us", 0.0)) + cursor, 6)
                flow_summary.append(fe2)
                flow_latencies.append(float(fe.get("latency_us", 0.0)))
            fallback_any = fallback_any or bool(res.get("metadata", {}).get("packet_mode_fallback"))
            packets_total += int(res.get("metadata", {}).get("num_packets", 0))
            in_network_msgs_total += int(res.get("metadata", {}).get("in_network_reduce_msgs", 0))
            engines_used.add(str(res.get("metadata", {}).get("engine", "python")))
            if res.get("metadata", {}).get("cpp_fallback_reason"):
                cpp_fallback_reasons.append(str(res["metadata"]["cpp_fallback_reason"]))
            if isinstance(res.get("metadata", {}).get("dcqcn"), dict):
                _accum_meta(dcqcn_acc, res["metadata"]["dcqcn"])
            if isinstance(res.get("metadata", {}).get("coherence"), dict):
                _accum_meta(coherence_acc, res["metadata"]["coherence"])
            cursor += ph_us

        io_total = cursor
        if overlap and compute_us > 0.0:
            total_us = max(compute_us, io_total)
            exposed_us = max(0.0, total_us - compute_us)
        else:
            total_us = compute_us + io_total
            exposed_us = io_total

        # Finalize merged link metrics against total IO makespan (phases are sequential).
        link_metrics = []
        for lid, row in link_acc.items():
            row = dict(row)
            row.pop("_q_sum", None)
            row["utilization_pct"] = round(min(100.0, 100.0 * float(row.get("busy_us", 0.0)) / max(1e-9, io_total)), 2)
            link_metrics.append(row)
        link_metrics.sort(key=lambda x: (-float(x.get("busy_us", 0.0)), x["link_id"]))
        sharp_links = [lm for lm in link_metrics if lm.get("kind") == "switch_reduce"]
        _sharp_cfg = ((self.topology.metadata or {}).get("io_calibration", {}) or {}).get("sharp", {}) or {}
        sharp_summary = {
            "enabled": bool(sharp_links),
            "switch_reduce_gbps": float(_sharp_cfg.get("reduce_gbps", 800.0) or 800.0),
            "units_per_switch": max(1, int(_sharp_cfg.get("units_per_switch", 8) or 8)),
            "buffer_bytes": int(_sharp_cfg.get("buffer_bytes", 4 * 1024 * 1024) or (4 * 1024 * 1024)),
            "reduce_latency_us": float(_sharp_cfg.get("latency_us", 0.7) or 0.7),
            "reduce_links": len(sharp_links),
            "total_reduce_bytes": int(sum(lm.get("tx_bytes", 0) for lm in sharp_links)),
            "reduce_credit_stalls": int(sum(lm.get("credit_stalls", 0) for lm in sharp_links)),
            "reduce_queue_delay_sum_us": round(float(sum(lm.get("avg_queue_delay_us", 0.0) * max(1, lm.get("num_flows", 0)) for lm in sharp_links)), 6),
            "max_utilization_pct": round(max((lm.get("utilization_pct", 0.0) for lm in sharp_links), default=0.0), 2),
        }
        die_metrics = sorted(
            die_acc.values(),
            key=lambda x: (-(x["tx_bytes"] + x["rx_bytes"] + x["hbm_bytes"] + x["l2_bytes"]), x["die_id"]),
        )
        bottlenecks = [
            f"{lm['link_id']} ({lm['kind']}) util={lm['utilization_pct']:.1f}% "
            f"avg_q={lm['avg_queue_delay_us']:.2f}us credit_stalls={lm['credit_stalls']} ecn={lm['ecn_marks']}"
            for lm in [x for x in link_metrics if x["busy_us"] > 0][:5]
        ]
        s = sorted(flow_latencies)
        p50 = s[min(len(s) - 1, max(0, int((len(s) + 1) * 0.5) - 1))] if s else 0.0
        p99 = s[min(len(s) - 1, max(0, int((len(s) + 1) * 0.99) - 1))] if s else 0.0
        rep = IoPerfReport(
            fidelity=fid,
            total_us=round(total_us, 6),
            compute_us=round(compute_us, 6),
            exposed_io_us=round(exposed_us, 6),
            phases_us=phases_us,
            latency_p50_us=round(p50, 6),
            latency_p99_us=round(p99, 6),
            link_metrics=link_metrics,
            die_metrics=die_metrics,
            bottlenecks=bottlenecks,
            metadata={
                **meta,
                "io_makespan_us": round(io_total, 6),
                "num_flows": len(flow_summary),
                "overlap": bool(overlap),
                "num_packets": int(packets_total),
                "in_network_reduce_msgs": int(in_network_msgs_total),
                "sharp": sharp_summary,
                "packet_mode_fallback": bool(fallback_any),
                "phase_completion_us": phase_done,
                "flow_summary": flow_summary,
                "dcqcn": dcqcn_acc or {"enabled": False},
                "coherence": coherence_acc or {"enabled": False},
                "engine": (next(iter(engines_used)) if len(engines_used) == 1 else ("mixed" if engines_used else "python")),
                "cpp_fallback_reason": "; ".join(cpp_fallback_reasons),
                "topology": self.topology.name,
            },
        )
        rep.validate()
        return rep.to_dict()

    def simulate_stream(
        self,
        fabric_stream: FabricMessageStream,
        compute_us: float = 0.0,
        overlap: bool = True,
        fidelity: Optional[str] = None,
        dcqcn: Optional[bool] = None,
        backend: str = "python",
        cpp_bin: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate an arbitrary explicit `FabricMessageStream` (already phase-ordered)."""
        fid = fidelity or self.fidelity
        fabric_stream.validate()
        res = simulate_memio(
            self.topology, fabric_stream=fabric_stream, fidelity=fid,
            compute_us=compute_us, overlap=overlap,
            dcqcn=dcqcn, backend=backend, cpp_bin=cpp_bin,
        )
        res.setdefault("metadata", {})["topology"] = self.topology.name
        return res


def format_io_report_markdown(res: Dict[str, Any], title: str = "L2-io / L1-memio Evaluation") -> str:
    meta = res.get("metadata", {})
    lines = [
        f"# {title}",
        "",
        f"- **Collective / Algo**: `{meta.get('collective', 'explicit-stream')}` / `{meta.get('algo', '-')}` | "
        f"**Fidelity**: `{res.get('fidelity')}` | **Topology**: `{meta.get('topology', '-')}`",
        f"- **IO makespan**: `{meta.get('io_makespan_us', 0.0):.2f} us` | **Total (with overlap)**: `{res.get('total_us', 0.0):.2f} us` | "
        f"**Exposed IO**: `{res.get('exposed_io_us', 0.0):.2f} us`",
        f"- **Latency P50 / P99**: `{res.get('latency_p50_us', 0.0):.2f} / {res.get('latency_p99_us', 0.0):.2f} us` | "
        f"**Flows**: `{meta.get('num_flows', 0)}` | **Wire bytes**: `{meta.get('total_wire_bytes', 0)}`",
        f"- **Engine**: `{meta.get('engine', 'python')}` | **Packets**: `{meta.get('num_packets', 0)}` | "
        f"**In-network reduce msgs**: `{meta.get('in_network_reduce_msgs', 0)}`",
    ]
    at = meta.get("autotune") or {}
    if isinstance(at, dict) and at.get("enabled"):
        obj = at.get("objective", "latency")
        def _fmt_cand(c: Dict[str, Any]) -> str:
            if obj == "energy":
                return f"{c['algo']}={c.get('energy_uj', 0.0):.1f}uJ"
            if obj == "tail":
                return f"{c['algo']}={c.get('latency_p99_us', 0.0):.1f}us(p99)"
            if obj == "throughput":
                return f"{c['algo']}={c.get('throughput_gbps', 0.0):.1f}GB/s"
            return f"{c['algo']}={c['total_us']:.1f}us"
        cand_txt = ", ".join(_fmt_cand(c) for c in at.get("candidates", []))
        extra = ""
        if at.get("objective"):
            extra = f" | objective `{at.get('objective')}` | fidelity `{at.get('autotune_fidelity', 'flow')}`"
        if at.get("pareto_frontier"):
            extra += f" | Pareto [{', '.join(at['pareto_frontier'])}]"
        if at.get("cache_hit"):
            extra += " | cache hit"
        lines.append(f"- **Autotune**: selected `{at.get('selected')}` (best `{at.get('best_us', 0.0):.2f} us`) from [{cand_txt}]{extra}")
        if at.get("errors"):
            lines.append(f"- **Autotune Warnings**: `{at['errors']}`")
        if at.get("cache_write_error"):
            lines.append(f"- **Autotune Cache Warning**: `{at['cache_write_error']}`")
    sh = meta.get("sharp") or {}
    if isinstance(sh, dict) and sh.get("enabled"):
        lines.append(
            f"- **SHARP Switch-Reduce**: `{sh.get('reduce_links', 0)}` unit links "
            f"(`{sh.get('units_per_switch', 0)}` units/switch @ `{sh.get('switch_reduce_gbps', 0.0):.1f} GB/s`), "
            f"bytes `{sh.get('total_reduce_bytes', 0)}`, credit stalls `{sh.get('reduce_credit_stalls', 0)}`, "
            f"max util `{sh.get('max_utilization_pct', 0.0):.1f}%`"
        )
    if meta.get("packet_mode_fallback"):
        lines.append("- **Packet fallback**: at least one phase exceeded `max_packets` and ran the flow-level model (see metadata.packet_mode_fallback_info per phase)")
    dc = meta.get("dcqcn") or {}
    if isinstance(dc, dict) and dc.get("enabled"):
        lines.append(
            f"- **DCQCN**: rate reductions `{dc.get('rate_reductions', 0)}`, CNP received `{dc.get('cnp_received', 0)}`, "
            f"recoveries `{dc.get('rate_recoveries', 0)}`, avg rate drop `{dc.get('avg_rate_drop_pct', 0.0):.1f}%`, "
            f"max drop `{dc.get('max_rate_drop_pct', 0.0):.1f}%`"
        )
    coh = meta.get("coherence") or {}
    if isinstance(coh, dict) and coh.get("enabled"):
        lines.append(
            f"- **Coherence**: protocols `{coh.get('protocols', [])}`, lookups `{coh.get('directory_lookups', 0)}`, "
            f"snoops `{coh.get('snoops', 0)}`, invalidations `{coh.get('invalidations', 0)}`, "
            f"dirty recalls `{coh.get('dirty_recalls', 0)}`, remote atomics `{coh.get('remote_atomics', 0)}`"
        )
    phases = res.get("phases_us") or []
    names = meta.get("phase_names") or []
    if phases:
        lines += ["", "## Phase Breakdown", "| Phase | Time (us) |", "| :--- | ---: |"]
        for i, us in enumerate(phases):
            nm = names[i] if i < len(names) else f"phase {i}"
            lines.append(f"| {nm} | {us:.2f} |")
    if res.get("bottlenecks"):
        lines += ["", "## Bottleneck Links"]
        for b in res["bottlenecks"]:
            lines.append(f"- {b}")
    if res.get("link_metrics"):
        lines += [
            "", "## Top Links",
            "| Link | Kind | Util% | Total bytes | Avg queue us | Credit stalls | ECN marks |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for lm in res["link_metrics"][:12]:
            lines.append(
                f"| {lm['link_id']} | {lm['kind']} | {lm['utilization_pct']:.1f} | {lm['tx_bytes']} | "
                f"{lm['avg_queue_delay_us']:.2f} | {lm['credit_stalls']} | {lm['ecn_marks']} |"
            )
    if res.get("die_metrics"):
        top = res["die_metrics"][:8]
        lines += [
            "", "## Top Die Traffic",
            "| Die | Kind | GPU | tx bytes | rx bytes | HBM bytes | L2 bytes | Fabric bytes |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for dm in top:
            lines.append(
                f"| {dm['die_id']} | {dm['kind']} | {dm['gpu_index']} | {dm['tx_bytes']} | {dm['rx_bytes']} | "
                f"{dm['hbm_bytes']} | {dm['l2_bytes']} | {dm['fabric_bytes']} |"
            )
    return "\n".join(lines) + "\n"


__all__ = ["L2IoEngine", "format_io_report_markdown"]
