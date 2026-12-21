"""
modules/kernel_isa/src/cfg_inspector.py — L2 Static CFG Extractor & L1 Dynamic Overlay Bridge.

Decodes real AMDGPU `.co` ELF code objects via `isa_extractor.parse_co_file_cached(..., cfg_mode=True)`,
constructs a structured Basic-Block Control Flow Graph (blocks, directed edges, loop back-edges,
primary-loop tagging, per-block ISA mix & decoded IR ops, dynamic execution estimates), emits a
compact `.htr` CFG trace, and optionally runs Layer 1 (`heterosim_cpu`) to overlay live cycle-level
microarchitectural execution metrics (cycles, IPC, SQC I-cache hit rate, SIMT divergence, cache
hierarchy, and estimated per-block cycle share).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .comm_ir import annotate_cfg_with_comm_ir
from .gpu_registry import default_co_dir, resolve_co_path
from .hsaco_meta import parse_hsaco_metadata, summarize_hsaco_meta
from .isa_extractor import (
    emit_htr,
    inspect_co_primary_loop,
    parse_co_file_cached,
)


def _op_group(op: str) -> str:
    if op == "MFMA":
        return "MFMA"
    if op in ("LD", "ST", "ASYNC", "ATOMIC"):
        return "VMEM"
    if op in ("LDS", "LDS_ATOMIC"):
        return "LDS"
    if op in ("ALU", "SFU"):
        return "ALU"
    if op in ("SALU", "SMEM"):
        return "SALU"
    if op in ("WAITCNT", "BARRIER"):
        return "SYNC"
    if op in ("BR", "CBR", "EXIT"):
        return "CTRL"
    return "OTHER"


_GROUP_WEIGHT = {
    "MFMA": 16.0,
    "VMEM": 12.0,
    "LDS": 6.0,
    "SYNC": 8.0,
    "ALU": 2.0,
    "SALU": 1.0,
    "CTRL": 2.0,
    "OTHER": 1.0,
}


def _format_op_detail(ins: Dict[str, Any]) -> str:
    op = ins.get("op", "")
    if op == "MFMA":
        aux = ins.get("aux", "")
        dw = ins.get("dw", 1)
        return f"{aux} dst=a/v{ins.get('dst', -1)} dw={dw}"
    if op in ("LD", "ST", "ASYNC", "ATOMIC"):
        mods = " ".join(ins.get("mods") or [])
        srd = ins.get("srd_id", 0)
        off = ins.get("imm_off", 0)
        nl = ins.get("nlines", 1)
        return f"srd={srd} off=0x{off:x} lines={nl}" + (f" [{mods}]" if mods else "")
    if op in ("LDS", "LDS_ATOMIC"):
        return f"{ins.get('width', 'b32')} stride={ins.get('stride', 1)} dst=v{ins.get('dst', -1)}"
    if op == "WAITCNT":
        vm = ins.get("vm", ins.get("vmcnt", -1))
        lg = ins.get("lg", ins.get("lgkmcnt", -1))
        parts = []
        if vm is not None and int(vm) >= 0:
            parts.append(f"vmcnt={int(vm)}")
        if lg is not None and int(lg) >= 0:
            parts.append(f"lgkmcnt={int(lg)}")
        return " ".join(parts) if parts else "vmcnt=0 lgkmcnt=0"
    if op == "CBR":
        mode = ins.get("mode", "prob")
        tgt = ins.get("target", "")
        if mode == "loop":
            return f"-> {tgt} [loop trip={ins.get('trip', 1)} stride={ins.get('stride', 0)}]"
        if mode == "mask":
            return f"-> {tgt} [mask=0x{ins.get('mask', 0):x}]"
        return f"-> {tgt} [prob={float(ins.get('prob', 0.25)):.2f}]" + (" div" if ins.get("div") else "")
    if op == "BR":
        return f"-> {ins.get('target', '')}"
    if op == "EXIT":
        return "s_endpgm"
    if op == "BARRIER":
        return "s_barrier"
    if op in ("ALU", "SALU", "SFU", "SMEM"):
        dst = ins.get("dst", -1)
        s0 = ins.get("s0", -1)
        s1 = ins.get("s1", -1)
        rate = ins.get("rate", "")
        parts = [f"dst={dst}" if dst >= 0 else "dst=-"]
        if s0 >= 0:
            parts.append(f"s0={s0}")
        if s1 >= 0:
            parts.append(f"s1={s1}")
        if rate:
            parts.append(str(rate))
        return " ".join(parts)
    if op == "NOP":
        return f"count={ins.get('count', 1)}"
    if op == "SETPRIO":
        return f"prio={ins.get('prio', 0)}"
    return ""


def _build_basic_blocks(
    ops: List[Dict[str, Any]],
    primary_loop_info: Optional[Dict[str, Any]],
    max_ops_per_block: int = 80,
    out_comm_ops: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition CFG-mode IR ops into Basic Blocks and directed CFG edges."""
    raw_blocks: List[Dict[str, Any]] = []
    cur_labels: List[str] = []
    cur_ops: List[Dict[str, Any]] = []

    def _flush() -> None:
        nonlocal cur_labels, cur_ops
        if not cur_ops and not cur_labels:
            return
        raw_blocks.append({"labels": list(cur_labels), "ops": list(cur_ops)})
        cur_labels = []
        cur_ops = []

    for ins in ops:
        op = ins.get("op", "")
        if op == "LABEL":
            if cur_ops:
                _flush()
            cur_labels.append(str(ins.get("name", "")))
            continue
        cur_ops.append(ins)
        if op in ("BR", "CBR", "EXIT"):
            _flush()
    _flush()

    # Merge any trailing label-only stub into the previous block if nothing follows,
    # or into the next block (already handled because labels without ops accumulate).
    if len(raw_blocks) > 1 and not raw_blocks[-1]["ops"] and raw_blocks[-1]["labels"]:
        # Keep as a tiny synthetic exit block so branches targeting it resolve validly.
        pass

    # Map every label name -> block index
    label_to_idx: Dict[str, int] = {}
    for idx, rb in enumerate(raw_blocks):
        for lbl in rb["labels"]:
            if lbl and lbl not in label_to_idx:
                label_to_idx[lbl] = idx

    # Determine primary loop PC bounds if available
    pl_start_pc = -1
    pl_end_pc = -1
    if primary_loop_info and primary_loop_info.get("has_loop"):
        pl_start_pc = int(primary_loop_info.get("target_pc", -1))
        pl_end_pc = int(primary_loop_info.get("branch_pc", -1))

    # First pass: build block metadata & raw edges
    blocks: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    loop_header_idxs = set()
    loop_latch_idxs = set()
    loop_intervals: List[Tuple[int, int, int]] = []  # (header_idx, latch_idx, trip)

    for idx, rb in enumerate(raw_blocks):
        b_ops = rb["ops"]
        b_labels = rb["labels"]
        pcs = [int(o["pc"]) for o in b_ops if o.get("pc") is not None]
        start_pc_int = min(pcs) if pcs else (idx * 4)
        end_pc_int = max(pcs) if pcs else start_pc_int
        primary_label = b_labels[0] if b_labels else ("entry" if idx == 0 else f"bb_{start_pc_int:x}")

        mix: Dict[str, int] = {
            "MFMA": 0,
            "VMEM": 0,
            "LDS": 0,
            "ALU": 0,
            "SALU": 0,
            "SYNC": 0,
            "CTRL": 0,
            "OTHER": 0,
        }
        weighted_cost = 0.0
        for o in b_ops:
            g = _op_group(o.get("op", ""))
            mix[g] += 1
            weighted_cost += _GROUP_WEIGHT[g]

        last_op = b_ops[-1] if b_ops else None
        term_kind = "fallthrough"
        term_target_lbl = ""
        term_target_idx: Optional[int] = None
        term_trip = 0
        term_prob = 0.0
        term_is_exit_guard = False
        term_div = False

        if last_op is not None:
            lop = last_op.get("op", "")
            if lop == "EXIT":
                term_kind = "exit"
            elif lop == "BR":
                term_kind = "br"
                term_target_lbl = str(last_op.get("target", ""))
                term_target_idx = label_to_idx.get(term_target_lbl)
            elif lop == "CBR":
                term_target_lbl = str(last_op.get("target", ""))
                term_target_idx = label_to_idx.get(term_target_lbl)
                term_div = bool(last_op.get("div", False))
                mode = last_op.get("mode", "prob")
                if mode == "loop":
                    term_kind = "cbr_loop"
                    term_trip = max(1, int(last_op.get("trip", 1)))
                    term_prob = term_trip / float(term_trip + 1)
                else:
                    term_kind = "cbr_prob"
                    term_prob = float(last_op.get("prob", 0.25))
                    term_is_exit_guard = term_prob <= 1e-6

        # Build outgoing edges
        src_id = f"bb_{idx}"
        if term_kind == "br":
            if term_target_idx is not None:
                is_back = term_target_idx <= idx
                edges.append({
                    "id": f"e_{idx}_br_{term_target_idx}",
                    "src": src_id,
                    "dst": f"bb_{term_target_idx}",
                    "src_idx": idx,
                    "dst_idx": term_target_idx,
                    "kind": "loop_back" if is_back else "uncond",
                    "label": "back" if is_back else "br",
                    "prob": 1.0,
                    "trip": 1 if is_back else 0,
                    "is_back_edge": is_back,
                })
                if is_back:
                    loop_header_idxs.add(term_target_idx)
                    loop_latch_idxs.add(idx)
        elif term_kind == "cbr_loop":
            if term_target_idx is not None:
                is_back = term_target_idx <= idx
                edges.append({
                    "id": f"e_{idx}_loop_{term_target_idx}",
                    "src": src_id,
                    "dst": f"bb_{term_target_idx}",
                    "src_idx": idx,
                    "dst_idx": term_target_idx,
                    "kind": "loop_back",
                    "label": f"loop ×{term_trip}",
                    "prob": round(term_prob, 4),
                    "trip": term_trip,
                    "is_back_edge": True,
                })
                loop_header_idxs.add(term_target_idx)
                loop_latch_idxs.add(idx)
                if term_target_idx <= idx:
                    loop_intervals.append((term_target_idx, idx, term_trip))
            if idx + 1 < len(raw_blocks):
                edges.append({
                    "id": f"e_{idx}_fall_{idx + 1}",
                    "src": src_id,
                    "dst": f"bb_{idx + 1}",
                    "src_idx": idx,
                    "dst_idx": idx + 1,
                    "kind": "fallthrough",
                    "label": "exit loop",
                    "prob": round(1.0 - term_prob, 4),
                    "trip": 0,
                    "is_back_edge": False,
                })
        elif term_kind == "cbr_prob":
            if term_target_idx is not None:
                is_back = term_target_idx <= idx
                e_kind = "exit_guard" if term_is_exit_guard else ("loop_back" if is_back else "branch_taken")
                e_lbl = "guard p=0" if term_is_exit_guard else f"p={term_prob:.2f}"
                edges.append({
                    "id": f"e_{idx}_cbr_{term_target_idx}",
                    "src": src_id,
                    "dst": f"bb_{term_target_idx}",
                    "src_idx": idx,
                    "dst_idx": term_target_idx,
                    "kind": e_kind,
                    "label": e_lbl,
                    "prob": round(term_prob, 4),
                    "trip": 0,
                    "is_back_edge": is_back,
                })
            if idx + 1 < len(raw_blocks):
                ft_prob = max(0.0, 1.0 - term_prob)
                edges.append({
                    "id": f"e_{idx}_fall_{idx + 1}",
                    "src": src_id,
                    "dst": f"bb_{idx + 1}",
                    "src_idx": idx,
                    "dst_idx": idx + 1,
                    "kind": "fallthrough",
                    "label": "fallthrough" if term_is_exit_guard else f"p={ft_prob:.2f}",
                    "prob": round(ft_prob, 4),
                    "trip": 0,
                    "is_back_edge": False,
                })
        elif term_kind == "fallthrough":
            if idx + 1 < len(raw_blocks):
                edges.append({
                    "id": f"e_{idx}_fall_{idx + 1}",
                    "src": src_id,
                    "dst": f"bb_{idx + 1}",
                    "src_idx": idx,
                    "dst_idx": idx + 1,
                    "kind": "fallthrough",
                    "label": "",
                    "prob": 1.0,
                    "trip": 0,
                    "is_back_edge": False,
                })

        in_primary_loop = False
        if pl_start_pc >= 0 and pl_end_pc >= pl_start_pc and pcs:
            if start_pc_int >= pl_start_pc and end_pc_int <= pl_end_pc:
                in_primary_loop = True

        sample_ops = []
        for o in b_ops[:max_ops_per_block]:
            pc_v = o.get("pc")
            sample_ops.append({
                "pc": f"0x{int(pc_v):04x}" if pc_v is not None else "",
                "op": o.get("op", ""),
                "group": _op_group(o.get("op", "")),
                "detail": _format_op_detail(o),
                "bytes": int(o.get("bytes", 4)),
            })

        if out_comm_ops is not None:
            full_comm: List[Dict[str, Any]] = []
            for o in b_ops:
                op_name = o.get("op", "")
                if op_name in ("LD", "ST", "ASYNC", "ATOMIC", "WAITCNT", "BARRIER", "CBR", "BR", "MFMA"):
                    pc_v = o.get("pc")
                    full_comm.append({
                        "pc": f"0x{int(pc_v):04x}" if pc_v is not None else "",
                        "op": op_name,
                        "group": _op_group(op_name),
                        "detail": _format_op_detail(o),
                        "bytes": int(o.get("bytes", 4)),
                    })
            out_comm_ops[src_id] = full_comm

        blocks.append({
            "id": src_id,
            "idx": idx,
            "label": primary_label,
            "aliases": b_labels[1:],
            "start_pc": f"0x{start_pc_int:04x}",
            "end_pc": f"0x{end_pc_int:04x}",
            "start_pc_int": start_pc_int,
            "end_pc_int": end_pc_int,
            "inst_count": len(b_ops),
            "inst_mix": mix,
            "weighted_cost": round(weighted_cost, 1),
            "in_primary_loop": in_primary_loop,
            "is_entry": idx == 0,
            "is_exit": term_kind == "exit" or (idx == len(raw_blocks) - 1 and term_kind == "fallthrough"),
            "is_loop_header": False,
            "is_loop_latch": False,
            "terminator": {
                "kind": term_kind,
                "target_label": term_target_lbl,
                "target_block_id": f"bb_{term_target_idx}" if term_target_idx is not None else "",
                "trip": term_trip,
                "prob": round(term_prob, 4),
                "is_exit_guard": term_is_exit_guard,
                "div": term_div,
            },
            "sample_ops": sample_ops,
            "ops_truncated": len(b_ops) > max_ops_per_block,
            "est_exec_count": 1.0,
            "est_cycle_share_pct": 0.0,
            "est_cycles": 0,
        })

    # Tag loop headers, latches, and fallback primary-loop identification if PC info was absent
    for idx in loop_header_idxs:
        if 0 <= idx < len(blocks):
            blocks[idx]["is_loop_header"] = True
    for idx in loop_latch_idxs:
        if 0 <= idx < len(blocks):
            blocks[idx]["is_loop_latch"] = True

    if not any(b["in_primary_loop"] for b in blocks) and loop_intervals:
        # Pick the loop interval with highest total MFMA + VMEM weight
        best_iv = max(
            loop_intervals,
            key=lambda iv: sum(
                blocks[i]["inst_mix"]["MFMA"] * 4 + blocks[i]["inst_mix"]["VMEM"] * 2 + blocks[i]["inst_count"]
                for i in range(iv[0], iv[1] + 1)
            ),
        )
        for i in range(best_iv[0], best_iv[1] + 1):
            blocks[i]["in_primary_loop"] = True

    # Estimate dynamic block execution counts via forward probability flow × enclosing loop trip counts
    n_blocks = len(blocks)
    fwd_out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for e in edges:
        if not e["is_back_edge"]:
            fwd_out[e["src_idx"]].append(e)

    base_prob = [0.0] * n_blocks
    if n_blocks > 0:
        base_prob[0] = 1.0
        for i in range(n_blocks):
            p_i = base_prob[i]
            if p_i <= 1e-9:
                continue
            outs = fwd_out.get(i, [])
            if not outs:
                continue
            # For a loop-exit fallthrough edge, the block exits the loop with probability 1.0
            # relative to the outer loop entry (the loop trip multiplier is applied separately).
            if blocks[i]["terminator"]["kind"] == "cbr_loop":
                for e in outs:
                    base_prob[e["dst_idx"]] = min(1.0, base_prob[e["dst_idx"]] + p_i)
            else:
                for e in outs:
                    ep = float(e.get("prob", 1.0))
                    base_prob[e["dst_idx"]] = min(1.0, base_prob[e["dst_idx"]] + p_i * ep)

    loop_mult = [1.0] * n_blocks
    for h_idx, l_idx, trip in loop_intervals:
        factor = float(trip + 1)
        for i in range(h_idx, l_idx + 1):
            loop_mult[i] = min(10000.0, loop_mult[i] * factor)

    total_weighted_work = 0.0
    for i, b in enumerate(blocks):
        est_exec = round(base_prob[i] * loop_mult[i], 3)
        b["est_exec_count"] = est_exec
        total_weighted_work += est_exec * max(1.0, float(b["weighted_cost"]))

    for b in blocks:
        work = b["est_exec_count"] * max(1.0, float(b["weighted_cost"]))
        b["est_cycle_share_pct"] = round((work / total_weighted_work) * 100.0, 2) if total_weighted_work > 0 else 0.0

    for e in edges:
        s_idx = e["src_idx"]
        if e["kind"] == "loop_back":
            trip = max(1, int(e.get("trip", 1)))
            # Number of times back-edge is taken = base_prob[s_idx] * trip * outer_mult
            outer_mult = loop_mult[s_idx] / float(trip + 1) if loop_mult[s_idx] >= (trip + 1) else 1.0
            e["est_traversals"] = round(base_prob[s_idx] * outer_mult * trip, 2)
        elif blocks[s_idx]["terminator"]["kind"] == "cbr_loop":
            trip = max(1, int(blocks[s_idx]["terminator"]["trip"]))
            outer_mult = loop_mult[s_idx] / float(trip + 1) if loop_mult[s_idx] >= (trip + 1) else 1.0
            e["est_traversals"] = round(base_prob[s_idx] * outer_mult, 2)
        else:
            e["est_traversals"] = round(blocks[s_idx]["est_exec_count"] * float(e.get("prob", 1.0)), 2)

    return blocks, edges


def _parse_extra_l1_counters(raw_stdout: str) -> Dict[str, int]:
    """Extract raw SQC and sL1 hit/miss counts from heterosim_cpu stdout."""
    out = {"sqc_hit": 0, "sqc_miss": 0, "sqc_pf": 0, "sl1_hit": 0, "sl1_miss": 0}
    m_sqc = re.search(r"SQC hit (\d+) / miss (\d+) \([0-9.]+%(?:, pf (\d+))?\)", raw_stdout)
    if m_sqc:
        out["sqc_hit"] = int(m_sqc.group(1))
        out["sqc_miss"] = int(m_sqc.group(2))
        out["sqc_pf"] = int(m_sqc.group(3)) if m_sqc.group(3) else 0
    m_sl1 = re.search(r"sL1 hit (\d+) / miss (\d+)", raw_stdout)
    if m_sl1:
        out["sl1_hit"] = int(m_sl1.group(1))
        out["sl1_miss"] = int(m_sl1.group(2))
    return out


def extract_kernel_cfg(
    co_path: str,
    loop_iters: int = 8,
    branch_prob: float = 0.25,
    primary_loop_only: bool = False,
    kernel_filter: str = "",
    run_l1_sim: bool = False,
    arch: str = "mi300x",
    fidelity: str = "fast",
    threads: int = 2,
    ctas: int = 16,
    waves_per_cta: int = 4,
    out_dir: str = "",
    max_ops_per_block: int = 80,
) -> Dict[str, Any]:
    """Extract L2 Basic-Block CFG from a `.co` kernel and optionally overlay L1 simulation telemetry."""
    resolved = resolve_co_path(co_path) if not os.path.isabs(co_path) else co_path
    if not resolved or not os.path.isfile(resolved):
        candidate = os.path.join(default_co_dir(), os.path.basename(co_path))
        if os.path.isfile(candidate):
            resolved = candidate
        else:
            raise FileNotFoundError(f"AMDGPU code object not found: {co_path}")

    loop_iters = max(1, min(64, int(loop_iters)))
    branch_prob = max(0.0, min(1.0, float(branch_prob)))
    ctas = max(1, min(256, int(ctas)))
    waves_per_cta = max(1, min(16, int(waves_per_cta)))

    meta, ops, summary = parse_co_file_cached(
        resolved,
        loop_iters=loop_iters,
        cfg_mode=True,
        branch_prob=branch_prob,
        primary_loop_only=bool(primary_loop_only),
        kernel_filter=kernel_filter,
    )

    try:
        primary_loop_info = inspect_co_primary_loop(resolved, kernel_filter=kernel_filter)
    except Exception:
        primary_loop_info = None

    block_comm_ops: Dict[str, List[Dict[str, Any]]] = {}
    blocks, edges = _build_basic_blocks(
        ops=ops,
        primary_loop_info=primary_loop_info,
        max_ops_per_block=max_ops_per_block,
        out_comm_ops=block_comm_ops,
    )

    # Emit compact .htr CFG trace (to out_dir if given, otherwise temp file)
    cleanup_tmp = False
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        htr_path = os.path.join(out_dir, "cfg_trace.htr")
    else:
        tmp_dir = tempfile.mkdtemp(prefix="heterosim_cfg_")
        htr_path = os.path.join(tmp_dir, "cfg_trace.htr")
        cleanup_tmp = True

    emit_htr(
        htr_path,
        meta,
        ops,
        gpus=1,
        ctas_per_gpu=ctas,
        waves_per_cta=waves_per_cta,
        compact=True,
    )

    htr_lines: List[str] = []
    htr_total_lines = 0
    with open(htr_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            htr_total_lines += 1
            if len(htr_lines) < 120:
                htr_lines.append(line.rstrip("\n"))

    l1_overlay: Optional[Dict[str, Any]] = None
    l1_error: Optional[str] = None
    if run_l1_sim:
        try:
            from contracts import TraceJob
            from modules.microarch.python.runner import MicroarchRunner

            runner = MicroarchRunner(threads=max(1, int(threads)))
            eff_fidelity = "cycle" if str(fidelity).lower() == "cycle" else "fast"
            job = TraceJob(
                arch=arch,
                mode=eff_fidelity,
                htr_path=htr_path,
                threads=max(1, int(threads)),
            )
            m = runner.run(job, include_raw_stdout=True)
            extra = _parse_extra_l1_counters(m.raw_stdout)
            l1_overlay = {
                "arch": m.arch,
                "fidelity": m.mode,
                "ctas": m.ctas,
                "waves_per_cta": waves_per_cta,
                "cycles": m.cycles,
                "wall_us": m.wall_us,
                "insts": m.insts,
                "reqs": m.reqs,
                "ipc": m.ipc,
                "dvfs_freq_ghz": m.dvfs_freq_ghz,
                "power_w": m.power_w,
                "sqc_hit": extra["sqc_hit"],
                "sqc_miss": extra["sqc_miss"],
                "sqc_pf": extra["sqc_pf"],
                "sqc_hit_pct": m.sqc_hit_pct,
                "sl1_hit": extra["sl1_hit"],
                "sl1_miss": extra["sl1_miss"],
                "sl1_hit_pct": m.sl1_hit_pct,
                "simt_div_branches": m.simt_div,
                "l1_hit": m.l1_hit,
                "l1_miss": m.l1_miss,
                "l2_hit": m.l2_hit,
                "hbm": m.hbm,
                "utcl1_hit_pct": m.utcl1_hit_pct,
                "utcl2_hit_pct": m.utcl2_hit_pct,
                "rf_rd_bank_conflicts": m.rf_rd_bank_conflicts,
                "rf_wb_bank_conflicts": m.rf_wb_bank_conflicts,
                "roofline": m.roofline,
                "stalls": m.stalls,
                "inst_mix": m.inst_mix,
                "host_engine_ms": m.host_engine_ms,
                "elapsed_host_s": m.elapsed_host_s,
            }
            # Annotate per-block projected cycle count using L1 total cycles
            for b in blocks:
                b["est_cycles"] = int(round((b["est_cycle_share_pct"] / 100.0) * m.cycles))
        except Exception as exc:
            l1_error = str(exc)

    if cleanup_tmp:
        try:
            os.remove(htr_path)
            os.rmdir(os.path.dirname(htr_path))
        except OSError:
            pass

    total_insts = sum(b["inst_count"] for b in blocks)
    loop_back_edges = [e for e in edges if e["kind"] == "loop_back"]
    cond_edges = [e for e in edges if e["kind"] in ("branch_taken", "exit_guard")]
    primary_blocks = [b for b in blocks if b["in_primary_loop"]]
    primary_loop_pc = ""
    if primary_blocks:
        p_start = min(b["start_pc_int"] for b in primary_blocks)
        p_end = max(b["end_pc_int"] for b in primary_blocks)
        primary_loop_pc = f"0x{p_start:04x}..0x{p_end:04x}"

    hsaco_meta = parse_hsaco_metadata(resolved)
    hsaco_summary = summarize_hsaco_meta(hsaco_meta)
    real_lds_bytes = int(meta.get("lds_bytes", 0)) or int(hsaco_summary.get("lds_bytes", 0))
    avail_kernels: List[str] = []
    for km in (hsaco_meta.get("kernels") or []):
        if isinstance(km, dict):
            kn = str(km.get("name") or km.get("symbol") or "").replace(".kd", "").strip()
            if kn and kn not in avail_kernels:
                avail_kernels.append(kn)
    if not avail_kernels:
        try:
            from .isa_extractor import _read_elf_text_and_funcs
            _, _, elf_funcs = _read_elf_text_and_funcs(resolved)
            for fn_name, _, _ in elf_funcs:
                clean_fn = str(fn_name).replace(".kd", "").strip()
                if clean_fn and clean_fn not in avail_kernels:
                    avail_kernels.append(clean_fn)
        except Exception:
            pass

    result: Dict[str, Any] = {
        "metadata": {
            "co_file": os.path.basename(resolved),
            "co_path": resolved,
            "kernel_name": meta.get("kernel_name", os.path.basename(resolved)),
            "available_kernels": avail_kernels[:64],
            "arch_hint": "gfx950" if "gfx950" in os.path.basename(resolved) else ("gfx942" if "gfx942" in os.path.basename(resolved) else "shared"),
            "vgprs": int(meta.get("vgprs", 0)) or int(hsaco_summary.get("vgpr_count", 0)),
            "agprs": int(meta.get("agprs", 0)),
            "sgprs": int(meta.get("sgprs", 0)) or int(hsaco_summary.get("sgpr_count", 0)),
            "lds_bytes": real_lds_bytes,
            "has_dwarf": bool(hsaco_summary.get("has_dwarf")),
            "total_insts": total_insts,
            "cfg_blocks": len(blocks),
            "cfg_edges": len(edges),
            "cfg_loops": len(loop_back_edges),
            "cond_branches": len(cond_edges),
            "primary_loop_blocks": len(primary_blocks),
            "primary_loop_insts": sum(b["inst_count"] for b in primary_blocks),
            "primary_loop_pc": primary_loop_pc,
            "prim_mfma_count": int((primary_loop_info or {}).get("prim_mfma_count", 0)),
            "prim_exit_guards": int((primary_loop_info or {}).get("prim_exit_guards", 0)),
            "raw_edges": int(summary.get("raw_edges", 0)),
            "summary": {k: int(v) for k, v in summary.items() if isinstance(v, (int, float))},
            "params": {
                "loop_iters": loop_iters,
                "branch_prob": branch_prob,
                "primary_loop_only": bool(primary_loop_only),
                "kernel_filter": str(kernel_filter or ""),
                "ctas": ctas,
                "waves_per_cta": waves_per_cta,
                "arch": arch,
                "fidelity": fidelity,
            },
        },
        "blocks": blocks,
        "edges": edges,
        "kernarg_metadata": hsaco_summary,
        "comm_ir": annotate_cfg_with_comm_ir(
            blocks,
            edges,
            co_filename=os.path.basename(resolved),
            kernel_role=str(meta.get("kernel_name", os.path.basename(resolved)) or ""),
            lds_bytes=real_lds_bytes,
            has_dwarf=bool(hsaco_summary.get("has_dwarf")),
            block_ops_map=block_comm_ops,
            hsaco_meta=hsaco_meta,
        ),
        "l1_overlay": l1_overlay,
        "l1_error": l1_error,
        "htr_preview": {
            "lines": htr_lines,
            "total_lines": htr_total_lines,
            "truncated": htr_total_lines > len(htr_lines),
        },
    }

    if out_dir:
        cfg_json_path = os.path.join(out_dir, "cfg_graph.json")
        with open(cfg_json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extract L2 Basic-Block CFG from an AMDGPU .co binary and optionally run L1 simulation.")
    parser.add_argument("--co", required=True, help="Filename or path of AMDGPU .co kernel")
    parser.add_argument("--loop-iters", type=int, default=8, help="Loop iteration count for back-edge trip annotation")
    parser.add_argument("--branch-prob", type=float, default=0.25, help="Default conditional forward branch probability")
    parser.add_argument("--primary-loop-only", action="store_true", help="Restrict loop trip expansion to primary compute loop")
    parser.add_argument("--kernel-filter", default="", help="Optional ELF kernel symbol filter")
    parser.add_argument("--run-l1-sim", action="store_true", help="Run heterosim_cpu on emitted .htr CFG trace")
    parser.add_argument("--arch", default="mi300x", help="Target GPU microarch preset for L1 simulation")
    parser.add_argument("--fidelity", default="fast", choices=["fast", "cycle"], help="L1 simulation fidelity")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for L1 simulation")
    parser.add_argument("--ctas", type=int, default=16, help="CTAs per GPU for emitted .htr")
    parser.add_argument("--waves-per-cta", type=int, default=4, help="Waves per CTA for emitted .htr")
    parser.add_argument("--out-dir", default="", help="Optional output directory to persist cfg_graph.json and cfg_trace.htr")
    parser.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    args = parser.parse_args(argv)

    res = extract_kernel_cfg(
        co_path=args.co,
        loop_iters=args.loop_iters,
        branch_prob=args.branch_prob,
        primary_loop_only=args.primary_loop_only,
        kernel_filter=args.kernel_filter,
        run_l1_sim=args.run_l1_sim,
        arch=args.arch,
        fidelity=args.fidelity,
        threads=args.threads,
        ctas=args.ctas,
        waves_per_cta=args.waves_per_cta,
        out_dir=args.out_dir,
    )
    if args.json:
        print(json.dumps(res))
    else:
        md = res["metadata"]
        print(f"Kernel: {md['kernel_name']} ({md['co_file']})")
        print(f"Blocks: {md['cfg_blocks']} | Edges: {md['cfg_edges']} | Loops: {md['cfg_loops']} | Insts: {md['total_insts']}")
        if res["l1_overlay"]:
            ov = res["l1_overlay"]
            print(f"L1 ({ov['arch']} {ov['fidelity']}): {ov['cycles']} cyc ({ov['wall_us']} us) | IPC={ov['ipc']} | SQC={ov['sqc_hit_pct']}% | SIMT div={ov['simt_div_branches']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
