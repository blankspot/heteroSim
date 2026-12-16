"""
modules/microarch/python/cosim.py — cycle-timeline compute/communication co-simulation.

Bridges the L1 kernel cycle model (`ComputeTrace` / `MicroarchMetrics` cycles) and the
L1-memio fabric engine on a single event timeline:

  - compute tasks carry per-GPU durations derived from `ComputeTrace` (or directly from
    cycle-level kernel output: `cycles / freq_ghz / 1000` us);
  - each task may launch fabric flows at task start (`flows_start`, true overlap) or at
    task end (`flows_end`, followed by async/pipelined comm);
  - **kernel memory scoreboard coupling**: a task may declare `wait_flows` (plus optional
    `load_issue_us`): those flows are issued on the task's GPU at `start + load_issue_us`
    and the task cannot retire until its scoreboard clears (all waited flows complete);
    the excess beyond the task's base compute duration is reported as scoreboard stall;
  - **shared cycle clock** (`clock="cycle"`): every event timestamp is quantized to the
    integer GPU clock grid (`1 / (freq_ghz * 1000)` us), matching the C++ `SharedCycleClock`
    used by the kernel data-plane backend;
  - **packet/credit feedback** (`fabric_fidelity="packet"`): the co-sim fixed-point feeds
    real packet/credit/DCQCN flow completion times from the packet-mode fabric engine back
    into task scoreboards and flow starts, iterating until task/flow times converge;
  - computes overlap/exposed-comm/utilization metrics and can execute either in Python
    or via the C++ engine (`heterosim_cpu --cosim-stream ...`).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from contracts import ComputeTrace, FabricMessage, FabricMessageStream, SystemTopology
from contracts.schemas import SCHEMA_VERSION
from modules.microarch.python.compute import run_compute_trace
from modules.microarch.python.memio import (
    _RouteCache,
    _apply_coherence,
    _build_flows,
    _effective_bw,
    find_cpp_io_binary,
    simulate_memio,
)


def _flow_to_cosim(f: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "flow_id": f["flow_id"], "kind": f.get("kind"), "protocol": f.get("protocol"),
        "phase": int(f.get("phase", 0)), "src_gpu": int(f.get("src_gpu", 0)),
        "dst_gpu": int(f.get("dst_gpu", 0)), "size_bytes": int(f["size_bytes"]),
        "ready_us": float(f["ready_us"]), "extra_us": float(f.get("extra_us", 0.0)),
        "coherence_us": float(f.get("coherence_us", 0.0)),
        "pfc_priority": int(f.get("pfc_priority", 0) or 0),
        "depends_on": [], "attached": False,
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
    }


def tasks_from_compute_trace(
    trace: ComputeTrace, topology: SystemTopology, *, cycles_by_gpu: Optional[Dict[int, float]] = None,
    **compute_kwargs,
) -> List[Dict[str, Any]]:
    """Convert a `ComputeTrace` (or cycle-level kernel output) into per-GPU co-sim tasks.

    `cycles_by_gpu` maps GPU index -> kernel cycles from `heterosim_cpu`; when supplied,
    each GPU executes a single cycle-derived task instead of the FLOPs-derived op timeline.
    """
    arch = (topology.metadata or {}).get("arch_spec", {}) or {}
    freq_ghz = float(arch.get("clock_ghz", 2.1) or 2.1)
    tasks: List[Dict[str, Any]] = []
    if cycles_by_gpu:
        for gpu in sorted(cycles_by_gpu):
            cyc = float(cycles_by_gpu[gpu] or 0.0)
            tasks.append({
                "task_id": f"kernel:gpu{int(gpu)}", "gpu": int(gpu),
                "cycles": cyc, "freq_ghz": freq_ghz,
                "duration_us": round(cyc / (freq_ghz * 1000.0), 6),
                "depends_on": [], "flows_start": [], "flows_end": [],
            })
        return tasks

    res = run_compute_trace(trace, topology, **compute_kwargs)
    # Collapse concurrent ops in the same group/start time per GPU into one task.
    by_key: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for op in res.get("ops", []):
        gpu = int(op.get("gpu_index", 0))
        start = round(float(op.get("start_us", 0.0)), 9)
        key = (gpu, start)
        dur = max(0.0, float(op.get("end_us", 0.0)) - float(op.get("start_us", 0.0)))
        cur = by_key.get(key)
        if cur is None:
            by_key[key] = {"gpu": gpu, "start": start, "duration_us": dur, "ops": [op.get("op_id", "")]}
        else:
            cur["duration_us"] = max(cur["duration_us"], dur)
            cur["ops"].append(op.get("op_id", ""))
    prev_on_gpu: Dict[int, str] = {}
    for idx, (_, item) in enumerate(sorted(by_key.items(), key=lambda kv: (kv[1]["start"], kv[1]["gpu"]))):
        gpu = int(item["gpu"])
        tid = f"op{idx}:gpu{gpu}"
        deps = [prev_on_gpu[gpu]] if gpu in prev_on_gpu else []
        tasks.append({
            "task_id": tid, "gpu": gpu, "duration_us": round(float(item["duration_us"]), 6),
            "depends_on": deps, "flows_start": [], "flows_end": [], "ops": item["ops"],
        })
        prev_on_gpu[gpu] = tid
    return tasks


def build_cosim_trace(
    topology: SystemTopology,
    *,
    compute_trace: Optional[ComputeTrace] = None,
    fabric_stream: Optional[FabricMessageStream] = None,
    compute_tasks: Optional[List[Dict[str, Any]]] = None,
    flow_launch: str = "after_compute",
    sync_after_comm: bool = False,
    flow_deps: Optional[Dict[str, List[str]]] = None,
    cycles_by_gpu: Optional[Dict[int, float]] = None,
    compute_kwargs: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    clock: str = "us",
    freq_ghz: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a versioned co-sim trace (`compute_tasks` + `flows`) on `topology`."""
    if flow_launch not in ("after_compute", "concurrent", "manual"):
        raise ValueError(f"flow_launch must be after_compute|concurrent|manual, got {flow_launch!r}")
    if clock not in ("us", "cycle"):
        raise ValueError(f"clock must be us|cycle, got {clock!r}")
    if compute_tasks is None:
        if compute_trace is None:
            compute_tasks = []
        else:
            compute_tasks = tasks_from_compute_trace(
                compute_trace, topology, cycles_by_gpu=cycles_by_gpu, **(compute_kwargs or {}),
            )
    tasks: List[Dict[str, Any]] = []
    arch = (topology.metadata or {}).get("arch_spec", {}) or {}
    default_freq = float(freq_ghz or arch.get("clock_ghz", 2.1) or 2.1)
    for i, t in enumerate(compute_tasks):
        d = dict(t)
        d.setdefault("task_id", f"task{i}")
        d["gpu"] = int(d.get("gpu", 0))
        if not d.get("duration_us") and d.get("cycles"):
            f = float(d.get("freq_ghz") or default_freq)
            d["duration_us"] = float(d["cycles"]) / (max(1e-6, f) * 1000.0)
        d["duration_us"] = max(0.0, float(d.get("duration_us", 0.0)))
        d["depends_on"] = list(d.get("depends_on", []) or [])
        d["flows_start"] = list(d.get("flows_start", []) or [])
        d["flows_end"] = list(d.get("flows_end", []) or [])
        d["wait_flows"] = list(d.get("wait_flows", []) or [])
        d["load_issue_us"] = max(0.0, float(d.get("load_issue_us", 0.0) or 0.0))
        tasks.append(d)

    flows: List[Dict[str, Any]] = []
    if fabric_stream is not None:
        fabric_stream.validate()
        rc = _RouteCache(topology)
        raw_flows = _build_flows(topology, None, fabric_stream, rc)
        _apply_coherence(topology, None, raw_flows, None)
        for f in raw_flows:
            cf = _flow_to_cosim(f)
            comm_id = f.get("comm_id") or ""
            for key in (cf["flow_id"], cf["flow_id"].split(":", 1)[-1], comm_id):
                if flow_deps and key in flow_deps:
                    for dep in flow_deps[key]:
                        if dep not in cf["depends_on"]:
                            cf["depends_on"].append(dep)
            flows.append(cf)

    tasks_by_gpu: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        tasks_by_gpu[int(t["gpu"])].append(t)
    explicit_attached_ids = {
        fid for t in tasks for fid in (t["flows_start"] + t["flows_end"] + t["wait_flows"])
    }
    flow_ids = {f["flow_id"] for f in flows}

    if flow_launch in ("after_compute", "concurrent"):
        for f in flows:
            if f["flow_id"] in explicit_attached_ids:
                continue
            if f["depends_on"] and flow_launch == "after_compute" and not tasks_by_gpu.get(int(f["src_gpu"])):
                continue
            candidates = tasks_by_gpu.get(int(f["src_gpu"]), [])
            if not candidates:
                continue
            target = candidates[-1] if flow_launch == "after_compute" else candidates[0]
            bucket = "flows_end" if flow_launch == "after_compute" else "flows_start"
            target[bucket].append(f["flow_id"])
            f["attached"] = True
    # Flows explicitly referenced in task flows_start / flows_end / wait_flows wait for task release.
    for f in flows:
        if f["flow_id"] in explicit_attached_ids and f["flow_id"] in flow_ids:
            f["attached"] = True
    if sync_after_comm:
        flow_dep_map = {f["flow_id"]: set(f.get("depends_on", [])) for f in flows}
        for gpu, gtasks in tasks_by_gpu.items():
            for i in range(1, len(gtasks)):
                prev = gtasks[i - 1]
                cur = gtasks[i]
                after = set(prev.get("flows_end", []))
                for fid, deps in flow_dep_map.items():
                    if prev["task_id"] in deps:
                        after.add(fid)
                for fid in after:
                    if fid not in cur["depends_on"]:
                        cur["depends_on"].append(fid)
    return {
        "schema_version": SCHEMA_VERSION,
        "compute_tasks": tasks,
        "flows": flows,
        "params": {"clock": clock, "freq_ghz": float(default_freq)},
        "metadata": dict(metadata or {}),
    }


def _union_len(intervals: List[Tuple[float, float]]) -> Tuple[float, List[Tuple[float, float]]]:
    if not intervals:
        return 0.0, []
    iv = sorted((max(0.0, float(a)), float(b)) for a, b in intervals if b > a)
    merged: List[Tuple[float, float]] = []
    for a, b in iv:
        if not merged or a > merged[-1][1] + 1e-12:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    return sum(b - a for a, b in merged), merged


def _intersection_len(a: List[Tuple[float, float]], b: List[Tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _cosim_python(
    trace: Dict[str, Any],
    flow_end_override: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    tasks = list(trace.get("compute_tasks", []))
    flows = list(trace.get("flows", []))
    params = trace.get("params") or {}
    cycle_clock = str(params.get("clock", "us")) == "cycle"
    freq_ghz = float(params.get("freq_ghz", 2.1) or 2.1)
    cyc_per_us = max(1e-9, freq_ghz * 1000.0)

    def q(x: float) -> float:
        if not cycle_clock:
            return float(x)
        return math.floor(float(x) * cyc_per_us + 0.5) / cyc_per_us

    task_by_id = {t["task_id"]: i for i, t in enumerate(tasks)}
    flow_by_id = {f["flow_id"]: i for i, f in enumerate(flows)}
    t_state = [0] * len(tasks)  # 0 pending, 1 running, 2 done
    t_waiting = [False] * len(tasks)
    t_stalled = [False] * len(tasks)
    f_state = [0] * len(flows)  # 0 waiting, 1 scheduled, 2 active, 3 done
    t_start = [0.0] * len(tasks)
    t_end = [0.0] * len(tasks)
    t_base_end = [0.0] * len(tasks)
    f_start = [0.0] * len(flows)
    f_end = [0.0] * len(flows)
    f_latency = [0.0] * len(flows)
    f_release = [0.0] * len(flows)
    gpu_busy: Dict[int, int] = {}
    done_ids: set = set()
    release_req: set = set()
    release_at: Dict[int, float] = {}
    link_states: Dict[str, Dict[str, Any]] = {}
    scoreboard_stall_us = 0.0
    scoreboard_stalls = 0

    import heapq
    heap: List[Tuple[float, int, str, int]] = []
    seq = 0

    def _push(t: float, etype: str, idx: int):
        nonlocal seq
        seq += 1
        heapq.heappush(heap, (float(t), seq, etype, idx))

    def _deps_done(deps: List[str]) -> bool:
        return all(d in done_ids for d in deps)

    def _try_release_flows(now: float):
        for i, f in enumerate(flows):
            if f_state[i] != 0:
                continue
            if f.get("attached") and f["flow_id"] not in release_req:
                continue
            if not _deps_done(f.get("depends_on", [])):
                continue
            f_state[i] = 1
            _push(q(max(now, float(f.get("ready_us", 0.0)))), "FLOW_LAUNCH", i)

    def _finish_task(i: int, t: float):
        nonlocal scoreboard_stall_us, scoreboard_stalls
        t_state[i] = 2
        t_end[i] = t
        gpu = int(tasks[i].get("gpu", 0))
        if gpu_busy.get(gpu) == i:
            gpu_busy.pop(gpu, None)
        done_ids.add(tasks[i]["task_id"])
        stall = max(0.0, t - t_base_end[i])
        if stall > 1e-9:
            t_stalled[i] = True
            scoreboard_stalls += 1
            scoreboard_stall_us += stall
        for fid in tasks[i].get("flows_end", []):
            _schedule_release(fid, t)
        _try_start_tasks(t)
        _try_release_flows(t)

    def _schedule_release(fid: str, at: float):
        fi = flow_by_id.get(fid)
        if fi is None or f_state[fi] != 0:
            return
        prev = release_at.get(fi)
        if prev is not None and prev <= at:
            return
        release_at[fi] = at
        _push(q(at), "RELEASE", fi)

    def _try_start_tasks(now: float):
        changed = True
        while changed:
            changed = False
            for i, t in enumerate(tasks):
                if t_state[i] != 0:
                    continue
                gpu = int(t.get("gpu", 0))
                if gpu in gpu_busy:
                    continue
                if any(task_by_id.get(dep, -1) >= 0 and t_state[task_by_id[dep]] == 0 for dep in t.get("depends_on", [])):
                    continue
                if not _deps_done(t.get("depends_on", [])):
                    # dependency may be a flow id
                    if not all((d in done_ids) for d in t.get("depends_on", [])):
                        continue
                # Preserve per-GPU program order for earlier pending tasks.
                if any(t_state[j] == 0 and int(tasks[j].get("gpu", 0)) == gpu and j < i for j in range(len(tasks))):
                    continue
                t_state[i] = 1
                t_start[i] = now
                t_base_end[i] = q(now + float(t.get("duration_us", 0.0)))
                gpu_busy[gpu] = i
                _push(t_base_end[i], "TASK_DONE", i)
                load_issue = max(0.0, float(t.get("load_issue_us", 0.0) or 0.0))
                for fid in t.get("flows_start", []):
                    _schedule_release(fid, now)
                for fid in t.get("wait_flows", []):
                    _schedule_release(fid, now + load_issue)
                changed = True

    def _launch_flow(i: int, t: float):
        f = flows[i]
        f_state[i] = 2
        ready = float(f.get("ready_us", 0.0))
        extra = float(f.get("extra_us", 0.0))
        cursor = max(float(t), ready + extra)
        f_release[i] = q(max(float(t), ready))
        size = float(f.get("size_bytes", 0.0))
        first_start = None
        for e in f.get("edges", []):
            lid = e["link_id"]
            st = link_states.get(lid)
            if st is None:
                st = {"edge": e, "free_at": 0.0, "busy_us": 0.0, "tx_bytes": 0, "num_flows": 0,
                      "queue_delay_sum": 0.0, "max_queue_delay_us": 0.0, "ecn_marks": 0, "credit_stalls": 0,
                      "pfc_pause_us": 0.0, "max_queue_bytes": 0, "packets": 0}
                link_states[lid] = st
            bw, _ = _effective_bw(e)
            service = size / (bw * 1000.0) if bw > 0 else 0.0
            start = max(cursor, st["free_at"])
            delay = max(0.0, start - cursor)
            if delay > 0.0:
                st["queue_delay_sum"] += delay
                st["max_queue_delay_us"] = max(st["max_queue_delay_us"], delay)
            if first_start is None:
                first_start = start
            st["free_at"] = start + service
            st["busy_us"] += service
            st["tx_bytes"] += int(f.get("size_bytes", 0))
            st["num_flows"] += 1
            st["packets"] += 1
            cursor = start + service + float(e.get("latency_us", 0.0))
        if flow_end_override is not None and f["flow_id"] in flow_end_override:
            cursor = max(float(t), float(flow_end_override[f["flow_id"]]))
        f_start[i] = q(float(first_start)) if first_start is not None else float(t)
        f_end[i] = q(cursor)
        f_latency[i] = max(0.0, f_end[i] - ready) if f.get("edges") else 0.0
        _push(f_end[i], "FLOW_DONE", i)

    def _finish_waiters(now: float):
        again = True
        while again:
            again = False
            for i, t in enumerate(tasks):
                if t_state[i] != 1 or not t_waiting[i]:
                    continue
                if now < t_base_end[i] - 1e-9:
                    continue
                wf = t.get("wait_flows", [])
                if all(w in done_ids for w in wf):
                    t_waiting[i] = False
                    _finish_task(i, max(now, t_base_end[i]))
                    again = True
                    break

    _try_release_flows(0.0)
    _try_start_tasks(0.0)
    _try_release_flows(0.0)
    while heap:
        t, _, etype, idx = heapq.heappop(heap)
        if etype == "FLOW_LAUNCH":
            if f_state[idx] == 1:
                _launch_flow(idx, t)
        elif etype == "RELEASE":
            if idx < len(flows) and release_at.get(idx, 1e18) <= t + 1e-9:
                release_req.add(flows[idx]["flow_id"])
                _try_release_flows(t)
        elif etype == "TASK_DONE":
            if t_state[idx] != 1:
                continue
            wf = tasks[idx].get("wait_flows", [])
            if any(w not in done_ids for w in wf):
                t_waiting[idx] = True
                continue
            _finish_task(idx, max(t, t_base_end[idx]))
        elif etype == "FLOW_DONE":
            if f_state[idx] != 2:
                continue
            f_state[idx] = 3
            done_ids.add(flows[idx]["flow_id"])
            _finish_waiters(t)
            _try_start_tasks(t)
            _try_release_flows(t)

    unresolved = [tasks[i]["task_id"] for i in range(len(tasks)) if t_state[i] != 2]
    unresolved += [flows[i]["flow_id"] for i in range(len(flows)) if f_state[i] != 3]
    if unresolved:
        raise ValueError(f"co-sim has unresolved tasks/flows (dependency deadlock or missing producer): {unresolved[:8]}")

    compute_intervals = [(t_start[i], t_end[i], int(tasks[i].get("gpu", 0)), tasks[i]["task_id"]) for i in range(len(tasks))]
    comm_intervals = [(f_start[i], f_end[i], flows[i]["flow_id"]) for i in range(len(flows))]
    comp_len, comp_union = _union_len([(a, b) for a, b, _, _ in compute_intervals])
    comm_len, comm_union = _union_len([(a, b) for a, b, _ in comm_intervals])
    overlap = _intersection_len(comp_union, comm_union)
    total_us = max([t_end[i] for i in range(len(tasks))] + [f_end[i] for i in range(len(flows))] + [0.0])
    compute_busy = sum(max(0.0, b - a) for a, b, _, _ in compute_intervals)
    comm_busy_flow = sum(f_latency)
    serial_us = compute_busy + comm_busy_flow
    start_min = min([t_start[i] for i in range(len(tasks))] + [f_start[i] for i in range(len(flows))] + [0.0])
    end_max = total_us
    link_metrics = []
    for lid, st in link_states.items():
        link_metrics.append({
            "link_id": lid, "kind": st["edge"].get("kind"), "src": st["edge"].get("src"), "dst": st["edge"].get("dst"),
            "tx_bytes": int(st["tx_bytes"]), "busy_us": round(st["busy_us"], 6),
            "utilization_pct": round(min(100.0, 100.0 * st["busy_us"] / max(1e-9, total_us)), 2),
            "num_flows": int(st["num_flows"]), "num_packets": int(st["packets"]),
            "avg_queue_delay_us": round(st["queue_delay_sum"] / max(1, st["num_flows"]), 6),
            "max_queue_delay_us": round(st["max_queue_delay_us"], 6),
            "credit_stalls": 0, "credit_stall_us": 0.0, "ecn_marks": int(st["ecn_marks"]),
            "cnp_sent": 0, "cnp_suppressed": 0, "pfc_pause_us": 0.0, "pfc_pause_frames": 0,
            "pfc_watchdog_hits": 0, "max_queue_bytes": int(st["max_queue_bytes"]),
            "bandwidth_gbps": round(float(st["edge"].get("bandwidth_gbps", 0.0)), 3), "buffer_bytes": 0,
        })
    link_metrics.sort(key=lambda x: (-x["busy_us"], x["link_id"]))
    return {
        "engine": "python", "total_us": round(total_us, 6),
        "compute_busy_us": round(compute_busy, 6),
        "compute_active_us": round(comp_len, 6),
        "compute_span_us": round(max([t_end[i] for i in range(len(tasks))] + [0.0]) - min([t_start[i] for i in range(len(tasks))] + [0.0]) if tasks else 0.0, 6),
        "comm_span_us": round(max([f_end[i] for i in range(len(flows))] + [0.0]) - min([f_start[i] for i in range(len(flows))] + [0.0]) if flows else 0.0, 6),
        "comm_active_us": round(comm_len, 6),
        "overlap_us": round(overlap, 6),
        "comm_exposed_us": round(max(0.0, comm_len - overlap), 6),
        "compute_only_us": round(max(0.0, comp_len - overlap), 6),
        "serial_us": round(serial_us, 6),
        "speedup": round(serial_us / total_us, 4) if total_us > 0 else 0.0,
        "flow_latencies": [round(x, 6) for x in f_latency],
        "tasks": [
            {"task_id": tasks[i]["task_id"], "gpu": int(tasks[i].get("gpu", 0)),
             "start_us": round(t_start[i], 6), "end_us": round(t_end[i], 6),
             "duration_us": round(t_end[i] - t_start[i], 6),
             "base_end_us": round(t_base_end[i], 6),
             "stall_us": round(max(0.0, t_end[i] - t_base_end[i]), 6),
             "stalled": bool(t_stalled[i])}
            for i in range(len(tasks))
        ],
        "flows": [
            {"flow_id": flows[i]["flow_id"], "start_us": round(f_start[i], 6), "end_us": round(f_end[i], 6),
             "latency_us": round(f_latency[i], 6), "size_bytes": int(flows[i].get("size_bytes", 0)),
             "src_gpu": int(flows[i].get("src_gpu", 0)), "dst_gpu": int(flows[i].get("dst_gpu", 0)),
             "release_us": round(f_release[i], 6)}
            for i in range(len(flows))
        ],
        "link_metrics": link_metrics,
        "bottlenecks": [
            f"{lm['link_id']} ({lm['kind']}) util={lm['utilization_pct']:.1f}%" for lm in link_metrics[:5]
        ],
        "metadata": {
            "engine": "python", "compute_tasks": len(tasks), "flows": len(flows),
            "timeline_origin_us": round(start_min, 6), "timeline_end_us": round(end_max, 6),
            "overlap_definition": "union(compute active) intersect union(flow active)",
            "clock": "cycle" if cycle_clock else "us", "freq_ghz": freq_ghz,
            "total_cycles": int(round(total_us * cyc_per_us)) if cycle_clock else None,
            "scoreboard_stall_us": round(scoreboard_stall_us, 6),
            "scoreboard_stalls": int(scoreboard_stalls),
            "stalled_tasks": int(sum(1 for x in t_stalled if x)),
            "flow_end_override": bool(flow_end_override),
        },
    }


def _run_cosim_cpp(trace: Dict[str, Any], cpp_bin: Optional[str]) -> Dict[str, Any]:
    binary = find_cpp_io_binary(cpp_bin)
    if not binary:
        raise FileNotFoundError("heterosim_cpu binary not found for co-sim (build with `make cpu`)")
    with tempfile.TemporaryDirectory(prefix="hsim_cosim_") as td:
        in_path = os.path.join(td, "cosim.json")
        out_path = os.path.join(td, "cosim_out.json")
        with open(in_path, "w", encoding="utf-8") as f:
            json.dump(trace, f)
        proc = subprocess.run(
            [binary, "--cosim-stream", in_path, "--cosim-out", out_path],
            capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"heterosim_cpu --cosim-stream failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '').strip()[-400:]}"
            )
        with open(out_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    raw.setdefault("metadata", {})["engine"] = "cpp"
    raw["engine"] = "cpp"
    return raw


def _packet_feedback_loop(
    topology: SystemTopology,
    trace: Dict[str, Any],
    *,
    fabric_dcqcn: Optional[bool],
    max_packets: int,
    max_iterations: int,
    convergence_tol_us: float,
) -> Dict[str, Any]:
    """Fixed-point coupling of packet/credit fabric events back into kernel scoreboards.

    Each iteration schedules the co-sim timeline, releases the flows at their scheduler
    times into the packet-mode fabric engine (credit / ECN / DCQCN / PFC), and feeds the
    packet-level flow completion times back as `flow_end_override` until task/flow times
    converge.  When the loop does not converge (iteration budget or packet fallback) the
    packet simulation is re-run once with the final release times so the reported link
    metrics and flow ends always belong to the returned timeline (review M-1/M-2).
    """
    override: Dict[str, float] = {}
    prev_sig = None
    converged = False
    iterations = 0
    pres: Optional[Dict[str, Any]] = None
    last_changed = 0.0
    # Explicit flow_id <-> packet msg_id mapping (non `msg:` flows are wrapped, never dropped).
    id_map: Dict[str, str] = {}
    rev_map: Dict[str, str] = {}

    def _msg_id_for(fid: str) -> str:
        return fid[4:] if fid.startswith("msg:") else f"cosim:{fid}"

    for f in trace["flows"]:
        fid = str(f["flow_id"])
        mid = _msg_id_for(fid)
        id_map[fid] = mid
        rev_map[f"msg:{mid}"] = fid

    def _messages_for(res: Dict[str, Any]) -> List[FabricMessage]:
        msgs: List[FabricMessage] = []
        for f, fr in zip(trace["flows"], res["flows"]):
            if not f.get("edges"):
                continue
            fid = str(f["flow_id"])
            msgs.append(FabricMessage(
                msg_id=id_map[fid], src_gpu=int(f.get("src_gpu", 0)), dst_gpu=int(f.get("dst_gpu", 0)),
                size_bytes=int(f.get("size_bytes", 0)), protocol=str(f.get("protocol") or "auto"),
                phase=int(f.get("phase", 0)), kind=str(f.get("kind") or "data"),
                ready_us=float(fr.get("release_us", 0.0)),
                metadata={"pfc_priority": int(f.get("pfc_priority", 0) or 0)},
            ))
        return msgs

    def _run_packet(msgs: List[FabricMessage]) -> Dict[str, Any]:
        return simulate_memio(
            topology, fabric_stream=FabricMessageStream(messages=msgs), fidelity="packet",
            dcqcn=fabric_dcqcn, max_packets=max(1000, int(max_packets)), backend="python",
        )

    for it in range(max(1, int(max_iterations))):
        iterations = it + 1
        res = _cosim_python(trace, flow_end_override=override)
        sig = tuple((t["task_id"], round(t["start_us"], 6), round(t["end_us"], 6)) for t in res["tasks"])
        msgs = _messages_for(res)
        if not msgs:
            converged = True
            break
        pres = _run_packet(msgs)
        fs = {str(row["flow_id"]): float(row["end_us"]) for row in pres.get("metadata", {}).get("flow_summary", [])}
        new_override: Dict[str, float] = {}
        for fid in id_map:
            pk = f"msg:{id_map[fid]}"
            if pk in fs:
                new_override[fid] = max(float(fs[pk]), 0.0)
        same_override = (len(new_override) == len(override)) and all(
            abs(new_override[k] - override[k]) <= convergence_tol_us for k in new_override
        )
        if override:
            last_changed = max((abs(new_override.get(k, override[k]) - override[k]) for k in override), default=0.0)
        converged = same_override and (prev_sig == sig)
        prev_sig = sig
        override = new_override
        if pres.get("metadata", {}).get("packet_mode_fallback"):
            break
        if converged:
            break

    # Final timeline with the last flow-end override.
    res = _cosim_python(trace, flow_end_override=override)
    recomputed = False
    metrics_stale = False
    if pres is not None and not converged:
        final_msgs = _messages_for(res)
        if final_msgs:
            try:
                pres = _run_packet(final_msgs)
                recomputed = True
            except Exception:
                metrics_stale = True
    if pres is not None:
        res["link_metrics"] = pres.get("link_metrics", res["link_metrics"])
        pfs = {str(row["flow_id"]): row for row in pres.get("metadata", {}).get("flow_summary", [])}
        unmapped = 0
        for fr in res["flows"]:
            fid = str(fr["flow_id"])
            row = pfs.get(f"msg:{id_map.get(fid, fid)}")
            if row is not None:
                fr["end_us"] = round(float(row["end_us"]), 6)
                fr["latency_us"] = round(float(row["latency_us"]), 6)
                fr["packet_feedback"] = True
            else:
                unmapped += 1
        # Keep headline totals consistent with the (possibly recomputed) flow ends.
        res["total_us"] = round(max(
            [float(t["end_us"]) for t in res["tasks"]] + [float(f["end_us"]) for f in res["flows"]] + [0.0],
        ), 6)
        res["metadata"]["packet_feedback"] = {
            "fabric_fidelity": "packet", "iterations": int(iterations), "converged": bool(converged),
            "override_flows": len(override), "last_delta_us": round(float(last_changed), 6),
            "num_packets": int(pres.get("metadata", {}).get("num_packets", 0)),
            "packet_mode_fallback": bool(pres.get("metadata", {}).get("packet_mode_fallback", False)),
            "dcqcn": pres.get("metadata", {}).get("dcqcn", {"enabled": False}),
            "recomputed_final_pass": bool(recomputed),
            "metrics_stale": bool(metrics_stale),
            "unmapped_flows": int(unmapped),
            "engine": "python+packet",
        }
    else:
        res["metadata"]["packet_feedback"] = {
            "fabric_fidelity": "packet", "iterations": int(iterations), "converged": False,
            "override_flows": 0, "num_packets": 0, "recomputed_final_pass": False,
            "metrics_stale": False, "unmapped_flows": 0, "engine": "python",
        }
    res["metadata"]["engine"] = "python+packet"
    res["engine"] = "python+packet"
    return res


def simulate_cosim(
    topology: SystemTopology,
    *,
    compute_trace: Optional[ComputeTrace] = None,
    fabric_stream: Optional[FabricMessageStream] = None,
    compute_tasks: Optional[List[Dict[str, Any]]] = None,
    flow_launch: str = "after_compute",
    sync_after_comm: bool = False,
    flow_deps: Optional[Dict[str, List[str]]] = None,
    cycles_by_gpu: Optional[Dict[int, float]] = None,
    compute_kwargs: Optional[Dict[str, Any]] = None,
    backend: str = "python",
    cpp_bin: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    clock: str = "us",
    freq_ghz: Optional[float] = None,
    fabric_fidelity: str = "flow",
    fabric_dcqcn: Optional[bool] = None,
    max_packets: int = 200000,
    max_iterations: int = 12,
    convergence_tol_us: float = 1e-6,
) -> Dict[str, Any]:
    """Run the joint compute/communication co-simulation (Python or C++ backend).

    - `clock="cycle"` quantizes all event times to the integer GPU cycle grid.
    - Tasks may declare `wait_flows` (+ `load_issue_us`) to model kernel memory
      scoreboard stalls on flow completion.
    - `fabric_fidelity="packet"` runs a fixed-point loop where packet/credit/DCQCN
      flow completion times feed task scoreboards and flow launch times.
    """
    if backend not in ("python", "cpp", "auto"):
        raise ValueError(f"backend must be python|cpp|auto, got {backend!r}")
    if fabric_fidelity not in ("flow", "packet"):
        raise ValueError(f"fabric_fidelity must be flow|packet, got {fabric_fidelity!r}")
    trace = build_cosim_trace(
        topology, compute_trace=compute_trace, fabric_stream=fabric_stream,
        compute_tasks=compute_tasks, flow_launch=flow_launch, sync_after_comm=sync_after_comm,
        flow_deps=flow_deps, cycles_by_gpu=cycles_by_gpu, compute_kwargs=compute_kwargs,
        metadata=metadata, clock=clock, freq_ghz=freq_ghz,
    )
    if fabric_fidelity == "packet":
        return _packet_feedback_loop(
            topology, trace, fabric_dcqcn=fabric_dcqcn, max_packets=max_packets,
            max_iterations=max_iterations, convergence_tol_us=convergence_tol_us,
        )
    reason = ""
    if backend in ("cpp", "auto"):
        binary = find_cpp_io_binary(cpp_bin)
        if backend == "cpp" or (backend == "auto" and binary):
            try:
                res = _run_cosim_cpp(trace, cpp_bin)
                res.setdefault("metadata", {})["cpp_fallback_reason"] = ""
                return res
            except Exception as exc:
                if backend == "cpp":
                    raise
                reason = f"{type(exc).__name__}: {exc}"
    res = _cosim_python(trace)
    res.setdefault("metadata", {})["cpp_fallback_reason"] = reason
    return res


def format_cosim_markdown(res: Dict[str, Any], title: str = "Compute / Communication Co-Simulation") -> str:
    meta = res.get("metadata", {}) or {}
    lines = [
        f"# {title}",
        "",
        f"- **Engine**: `{res.get('engine', '-')}` | **Total**: `{res.get('total_us', 0.0):.2f} us` | "
        f"**Compute busy**: `{res.get('compute_busy_us', 0.0):.2f} us` | **Comm active**: `{res.get('comm_active_us', 0.0):.2f} us`",
        f"- **Overlap**: `{res.get('overlap_us', 0.0):.2f} us` | **Exposed comm**: `{res.get('comm_exposed_us', 0.0):.2f} us` | "
        f"**Serial baseline**: `{res.get('serial_us', 0.0):.2f} us` | **Speedup vs serial**: `{res.get('speedup', 0.0):.2f}x`",
    ]
    if meta.get("clock") == "cycle" or meta.get("scoreboard_stalls"):
        lines.append(
            f"- **Clock**: `{meta.get('clock', 'us')}` @ `{meta.get('freq_ghz', 0.0):.3f} GHz` | "
            f"**Scoreboard stalls**: `{meta.get('scoreboard_stalls', 0)}` tasks / `{meta.get('scoreboard_stall_us', 0.0):.2f} us`"
        )
    pf = meta.get("packet_feedback")
    if isinstance(pf, dict):
        lines.append(
            f"- **Packet feedback**: iterations `{pf.get('iterations', 0)}`, converged `{pf.get('converged', False)}`, "
            f"packets `{pf.get('num_packets', 0)}`"
        )
    lines += [
        "",
        "## Tasks",
        "| Task | GPU | Start (us) | End (us) | Duration (us) | Stall (us) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in res.get("tasks", []):
        lines.append(
            f"| {t['task_id']} | {t['gpu']} | {t['start_us']:.2f} | {t['end_us']:.2f} | "
            f"{t['duration_us']:.2f} | {t.get('stall_us', 0.0):.2f} |"
        )
    if res.get("flows"):
        lines += ["", "## Flows", "| Flow | Start (us) | End (us) | Latency (us) | Size (B) |", "| :--- | ---: | ---: | ---: | ---: |"]
        for f in res["flows"][:20]:
            lines.append(f"| {f['flow_id']} | {f['start_us']:.2f} | {f['end_us']:.2f} | {f['latency_us']:.2f} | {f['size_bytes']} |")
    if res.get("bottlenecks"):
        lines += ["", "## Bottleneck Links"]
        lines += [f"- {b}" for b in res["bottlenecks"]]
    return "\n".join(lines) + "\n"


__all__ = [
    "tasks_from_compute_trace",
    "build_cosim_trace",
    "simulate_cosim",
    "format_cosim_markdown",
]
