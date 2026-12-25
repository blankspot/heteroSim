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
import math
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
    infer_memory_pattern_profile,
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


def _classify_block_semantics(
    b: Dict[str, Any],
    comm_anns: List[Dict[str, Any]],
    is_spin_wait: bool,
    is_comm_kernel: bool,
    loop_kind: str = "",
) -> Tuple[str, str, str, str, str]:
    """Return (semantic_role, title_en, title_zh, summary_en, summary_zh) for a CFG basic block."""
    mix = b.get("inst_mix", {})
    mfma = int(mix.get("MFMA", 0))
    vmem = int(mix.get("VMEM", 0))
    lds = int(mix.get("LDS", 0))
    alu = int(mix.get("ALU", 0))
    salu = int(mix.get("SALU", 0))
    sync = int(mix.get("SYNC", 0))
    insts = int(b.get("inst_count", 0))
    prims = [str(a.get("primitive", "")) for a in comm_anns]
    has_put = any(p in ("put", "put_signal", "sdma_put", "atomic_add") for p in prims)
    has_get = any(p in ("get", "peer_load", "ld_peer") for p in prims)
    has_sig = any(p in ("put_signal", "signal", "fence", "atomic_ret") for p in prims)
    has_wait = is_spin_wait or any(p == "wait_until" for p in prims)

    # Check raw ops in sample_ops for ST vs LD/ATOMIC hints
    sample_ops = b.get("sample_ops") or []
    n_st = sum(1 for o in sample_ops if o.get("op") == "ST")
    n_ld = sum(1 for o in sample_ops if o.get("op") in ("LD", "ASYNC"))
    n_atom = sum(1 for o in sample_ops if o.get("op") == "ATOMIC")
    n_bar = sum(1 for o in sample_ops if o.get("op") == "BARRIER")

    if has_wait:
        return (
            "comm_sync",
            "Spin-Wait Sync Poll",
            "跨卡同步轮询等待",
            f"Polls readiness flag/counter ({insts} insts) until peer GPU signals arrival; folded to ×1 causal wait in HTR.",
            f"轮询对端 GPU 就绪标志/计数器（{insts} 条指令），等待数据到达；在 HTR 中折叠为 ×1 因果等待。",
        )

    if b.get("is_entry") and mfma == 0 and not has_put and not has_get:
        return (
            "prologue",
            "Prologue & Arg Setup",
            "入口参数与地址初始化",
            f"Reads kernarg pointers, computes CTA/wave tile offsets ({salu} SALU, {alu} VALU, {vmem} VMEM).",
            f"读取 kernarg 指针并计算线程块/Tile 地址偏移（{salu} 条标量、{alu} 条向量、{vmem} 条访存）。",
        )

    if b.get("is_exit") and mfma == 0 and (n_st > 0 or insts <= 32):
        if n_st > 0:
            return (
                "epilogue",
                "Output Store & Exit",
                "结果写回显存与退出",
                f"Writes final tile results to HBM ({n_st} stores, {sync} syncs) and terminates wave (s_endpgm).",
                f"将计算结果写回显存（{n_st} 条 Store，{sync} 条同步）并结束 Wave 执行（s_endpgm）。",
            )
        return (
            "epilogue",
            "Kernel Epilogue & Exit",
            "尾部收尾与退出",
            f"Finalizes wave state ({insts} insts) and exits kernel cleanly.",
            f"完成尾部状态清理（{insts} 条指令）并退出 Kernel。",
        )

    if mfma >= 4 or (mfma > 0 and b.get("in_primary_loop")):
        overlap_parts_en = []
        overlap_parts_zh = []
        if vmem > 0:
            overlap_parts_en.append(f"{vmem} HBM ops")
            overlap_parts_zh.append(f"{vmem} 条 HBM 访存")
        if lds > 0:
            overlap_parts_en.append(f"{lds} LDS ops")
            overlap_parts_zh.append(f"{lds} 条 LDS 共享内存")
        ov_en = f" overlapped with {', '.join(overlap_parts_en)}" if overlap_parts_en else ""
        ov_zh = f"，并与 {'、'.join(overlap_parts_zh)} 重叠隐藏延迟" if overlap_parts_zh else ""
        return (
            "compute_mfma",
            "MFMA Tensor Compute",
            "MFMA 矩阵核心计算",
            f"Executes {mfma} matrix-core MFMA instructions{ov_en}.",
            f"执行 {mfma} 条矩阵核心 MFMA 乘加指令{ov_zh}。",
        )

    if is_comm_kernel or has_put or has_get or has_sig or n_atom > 0:
        if has_put or (is_comm_kernel and n_st > 0 and n_st >= n_ld):
            return (
                "comm_put",
                "Peer Dispatch / Put",
                "跨卡数据发送 (Put)",
                f"Writes token/activation payload to peer GPU buffer ({vmem} VMEM, {n_atom} atomics, {sync} syncs).",
                f"向目标 GPU 对端缓冲区写入 Token/激活载荷（{vmem} 条访存，{n_atom} 条原子操作，{sync} 条同步）。",
            )
        if has_get or (is_comm_kernel and n_ld > 0):
            return (
                "comm_get",
                "Peer Gather / Reduce",
                "跨卡数据拉取与规约",
                f"Fetches remote peer buffers ({n_ld} loads) and performs local vector reduction ({alu} VALU).",
                f"从对端 GPU 拉取数据（{n_ld} 条 Load）并执行本地向量规约（{alu} 条 VALU）。",
            )
        if has_sig or n_atom > 0 or n_bar > 0:
            return (
                "comm_sync",
                "Atomic Signal & Fence",
                "原子信号通知与栅栏",
                f"Flushes memory visibility and signals peer completion ({n_atom} atomics, {sync} wait/barrier).",
                f"刷新内存可见性并向对端发送完成信号（{n_atom} 条原子操作，{sync} 条栅栏/等待）。",
            )

    if lds >= 4 and lds >= vmem:
        return (
            "lds_stage",
            "LDS Shared-Mem Stage",
            "LDS 共享内存数据重排",
            f"Stages/transposes data tiles through on-chip LDS ({lds} LDS ops, {sync} sync/barriers).",
            f"通过片上 LDS 共享内存进行 Tile 暂存与重排（{lds} 条 LDS 指令，{sync} 条同步/屏障）。",
        )

    if vmem >= 4 and n_st > n_ld:
        return (
            "epilogue",
            "HBM Tile Writeback",
            "HBM 结果写回",
            f"Stores computed output tiles back to HBM ({n_st} stores, {alu} VALU epilogue ops).",
            f"将计算完成的输出 Tile 写回 HBM（{n_st} 条写指令，{alu} 条后处理向量指令）。",
        )

    if vmem >= 3:
        return (
            "mem_load",
            "HBM Load / Prefetch",
            "显存数据加载与预取",
            f"Prefetches weights/activations from HBM into registers/LDS ({vmem} VMEM, {sync} waitcnt).",
            f"从 HBM 预取权重或激活数据至寄存器/LDS（{vmem} 条访存，{sync} 条等待）。",
        )

    if alu >= 4:
        return (
            "compute_mfma",
            "Vector ALU / Norm / Quant",
            "向量计算 / 归一化 / 量化",
            f"Runs elementwise vector math, normalization, or quantization ({alu} VALU, {salu} SALU).",
            f"执行逐元素向量运算、归一化或量化转换（{alu} 条 VALU，{salu} 条 SALU）。",
        )

    if loop_kind == "aux_loop":
        return (
            "branch_ctrl",
            "Auxiliary Control Loop",
            "辅助控制/收尾循环",
            f"Lightweight control/index update block ({insts} insts: {salu} SALU, {sync} sync).",
            f"轻量级控制与索引更新块（{insts} 条指令：{salu} 条标量，{sync} 条同步）。",
        )

    return (
        "branch_ctrl",
        "Control & Bounds Check",
        "分支判断与边界检查",
        f"Evaluates branch condition, tile bounds, or barrier synchronization ({insts} insts).",
        f"执行分支条件判断、Tile 边界检查或同步控制（{insts} 条指令）。",
    )


def _refine_loops_and_semantics(
    ops: List[Dict[str, Any]],
    blocks: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    comm_ir: Optional[Dict[str, Any]],
    loop_iters: int,
    primary_loop_only: bool,
    co_filename: str,
) -> Dict[str, Any]:
    """
    Distinguish spin-wait polling loops, primary compute/comm payload loops, and auxiliary
    tail loops BEFORE emitting `.htr`, and attach plain-language semantics to every BB.
    """
    is_comm_kernel = bool(
        comm_ir and comm_ir.get("kernel_family") not in (None, "", "generic_compute", "pure_compute")
    ) or any(k in co_filename.lower() for k in ("mori", "rccl", "nccl", "allreduce", "deepep", "rocshmem", "ep_"))

    folded_wait_ids = {
        str(fw.get("block_id", ""))
        for fw in (comm_ir.get("folded_waits") or [])
        if isinstance(fw, dict) and fw.get("block_id")
    } if isinstance(comm_ir, dict) else set()

    anns_by_block: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if isinstance(comm_ir, dict):
        for ann in comm_ir.get("annotations") or []:
            if isinstance(ann, dict) and ann.get("block_id"):
                anns_by_block[str(ann["block_id"])].append(ann)

    # Identify all loop back-edges and score their payload work
    back_edges = [e for e in edges if e.get("kind") == "loop_back" and e.get("is_back_edge")]
    block_by_id = {b["id"]: b for b in blocks}

    # Map block index & label/target -> terminating loop CBR op in `ops`
    block_cbr_op_ref: Dict[int, Dict[str, Any]] = {}
    cbr_by_target_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cur_blk_idx = 0
    in_ops = False
    for ins in ops:
        op_name = ins.get("op", "")
        if op_name == "LABEL":
            if in_ops:
                cur_blk_idx += 1
                in_ops = False
            continue
        in_ops = True
        if op_name in ("BR", "CBR", "EXIT"):
            if op_name == "CBR" and (ins.get("mode") == "loop" or "trip" in ins):
                block_cbr_op_ref[cur_blk_idx] = ins
                tgt = str(ins.get("target") or "")
                if tgt:
                    cbr_by_target_label[tgt].append(ins)
            cur_blk_idx += 1
            in_ops = False

    def _is_spin_wait_loop(h_idx: int, l_idx: int) -> bool:
        if h_idx > l_idx:
            return False
        span_blocks = blocks[h_idx : l_idx + 1]
        if any(b["id"] in folded_wait_ids for b in span_blocks):
            return True
        if len(span_blocks) > 2:
            return False
        tot_insts = sum(int(b.get("inst_count", 0)) for b in span_blocks)
        tot_mfma = sum(int(b.get("inst_mix", {}).get("MFMA", 0)) for b in span_blocks)
        tot_vmem = sum(int(b.get("inst_mix", {}).get("VMEM", 0)) for b in span_blocks)
        tot_sync = sum(int(b.get("inst_mix", {}).get("SYNC", 0)) for b in span_blocks)
        n_st = sum(
            1
            for b in span_blocks
            for o in (b.get("sample_ops") or [])
            if o.get("op") == "ST"
        )
        n_ld_atom = sum(
            1
            for b in span_blocks
            for o in (b.get("sample_ops") or [])
            if o.get("op") in ("LD", "ATOMIC")
        )
        # Tight poll loop: small body, no MFMA, no bulk stores, reads/waits on flag
        if tot_mfma == 0 and tot_insts <= 24 and n_st == 0 and (n_ld_atom > 0 or (is_comm_kernel and tot_vmem > 0 and tot_sync > 0)):
            return True
        return False

    # First pass: detect spin-waits and pick the single dominant payload loop if no MFMA primary loop exists
    spin_edge_ids = set()
    non_spin_loops: List[Tuple[Dict[str, Any], float]] = []
    for e in back_edges:
        h_idx = int(e["dst_idx"])
        l_idx = int(e["src_idx"])
        if _is_spin_wait_loop(h_idx, l_idx):
            spin_edge_ids.add(e["id"])
        else:
            span = blocks[h_idx : l_idx + 1] if h_idx <= l_idx else [blocks[l_idx]]
            score = sum(
                int(b["inst_mix"]["MFMA"]) * 8.0
                + int(b["inst_mix"]["VMEM"]) * 3.0
                + int(b["inst_mix"]["LDS"]) * 2.0
                + int(b["inst_count"]) * 0.5
                for b in span
            )
            non_spin_loops.append((e, score))

    # Pick dominant primary loop edge
    primary_edge_id: Optional[str] = None
    for e, _sc in sorted(non_spin_loops, key=lambda x: -x[1]):
        h_idx, l_idx = int(e["dst_idx"]), int(e["src_idx"])
        if any(blocks[i].get("in_primary_loop") for i in range(min(h_idx, l_idx), max(h_idx, l_idx) + 1)):
            primary_edge_id = e["id"]
            break
    if primary_edge_id is None and non_spin_loops:
        primary_edge_id = max(non_spin_loops, key=lambda x: x[1])[0]["id"]
        # Mark its blocks as in_primary_loop for comm kernels without MFMA
        pe = next(e for e, _ in non_spin_loops if e["id"] == primary_edge_id)
        for i in range(min(int(pe["dst_idx"]), int(pe["src_idx"])), max(int(pe["dst_idx"]), int(pe["src_idx"])) + 1):
            blocks[i]["in_primary_loop"] = True

    # Ensure spin-wait blocks are NOT erroneously flagged as primary compute loop
    for e in back_edges:
        if e["id"] in spin_edge_ids:
            for i in range(min(int(e["dst_idx"]), int(e["src_idx"])), max(int(e["dst_idx"]), int(e["src_idx"])) + 1):
                blocks[i]["in_primary_loop"] = False

    loop_intervals_refined: List[Tuple[int, int, int]] = []
    loop_records: List[Dict[str, Any]] = []
    spin_block_ids = set(folded_wait_ids)
    block_loop_kind: Dict[str, str] = {}
    active_loop_intervals: List[Tuple[int, int]] = []
    disjoint_aux_kept = 0
    MAX_DISJOINT_AUX_TRIP2 = 4
    nested_aux_capped_loops = 0
    updated_op_ids: set[int] = set()

    # Order back-edges so primary loop claims its interval first, then spin-waits, then aux loops
    # sorted by descending span size so outer disjoint aux loops take precedence over inner nested ones.
    def _edge_priority(e: Dict[str, Any]) -> Tuple[int, int]:
        h_i, l_i = int(e["dst_idx"]), int(e["src_idx"])
        span_len = abs(l_i - h_i)
        if e["id"] == primary_edge_id:
            return (0, -span_len)
        if e["id"] in spin_edge_ids:
            return (1, -span_len)
        return (2, -span_len)

    for e in sorted(back_edges, key=_edge_priority):
        h_idx = int(e["dst_idx"])
        l_idx = int(e["src_idx"])
        lo_idx, hi_idx = min(h_idx, l_idx), max(h_idx, l_idx)
        span = blocks[lo_idx : hi_idx + 1]
        span_mfma = sum(int(b["inst_mix"]["MFMA"]) for b in span)
        span_insts = sum(int(b["inst_count"]) for b in span)

        if e["id"] in spin_edge_ids:
            lkind = "spin_wait"
            new_trip = 1
            trip_src = "folded_spin_wait"
            e_label = "spin-wait ×1"
            exp_en = "Peer sync polling loop — folded to ×1 causal wait instead of repeating fixed iterations."
            exp_zh = "对端同步轮询等待循环 —— 自动折叠为 ×1 因果等待，不再机械套用 8 次迭代。"
            for b in span:
                spin_block_ids.add(b["id"])
                block_loop_kind[b["id"]] = lkind
        elif e["id"] == primary_edge_id:
            lkind = "primary_compute" if span_mfma > 0 else ("comm_payload" if is_comm_kernel else "primary_compute")
            new_trip = loop_iters
            trip_src = "runtime_kernarg_param"
            e_label = f"{'K-loop' if lkind == 'primary_compute' else 'payload'} ×{new_trip}"
            if lkind == "comm_payload":
                exp_en = (
                    f"Main MoE/comm payload transfer loop — static ELF reads token/hidden bounds from runtime kernarg; "
                    f"using Loop Iters={new_trip}."
                )
                exp_zh = (
                    f"主通信载荷搬运循环 —— 静态 .co 二进制的循环次数来自运行时 kernarg（token 数/隐藏维），"
                    f"当前按左侧 Loop Iters={new_trip} 展开。"
                )
            else:
                exp_en = (
                    f"Primary compute mainloop — static ELF reads K/KV reduction bound from runtime kernarg; "
                    f"using Loop Iters={new_trip}."
                )
                exp_zh = (
                    f"核心计算主循环 —— 静态 .co 的规约维度来自运行时 kernarg，当前按 Loop Iters={new_trip} 展开。"
                )
            if new_trip > 1:
                active_loop_intervals.append((lo_idx, hi_idx))
            for b in span:
                block_loop_kind[b["id"]] = lkind
        else:
            lkind = "aux_loop"
            overlaps_active = any(not (hi_idx < a_lo or lo_idx > a_hi) for a_lo, a_hi in active_loop_intervals)
            # Non-primary helper/tail/reduction loops should NOT all inherit loop_iters=8,
            # and nested/overlapping aux loops MUST be capped to ×1 to prevent 2^d CFG blowup.
            if primary_loop_only or span_insts <= 14:
                new_trip = 1
                trip_src = "inferred_aux_tail"
                e_label = "aux ×1"
                exp_en = f"Auxiliary/tail loop ({span_insts} insts) — capped at ×1 so non-hot cleanup loops do not distort trace weight."
                exp_zh = f"辅助/收尾循环（{span_insts} 条指令）—— 自动限制为 ×1，避免非热点循环误用主循环迭代次数。"
            elif overlaps_active or disjoint_aux_kept >= MAX_DISJOINT_AUX_TRIP2:
                new_trip = 1
                trip_src = "nested_aux_capped"
                e_label = "aux ×1 (nested)"
                nested_aux_capped_loops += 1
                exp_en = f"Nested/overlapping auxiliary loop ({span_insts} insts) — capped at ×1 to prevent exponential 2^d static CFG blowup inside outer loop."
                exp_zh = f"嵌套/重叠辅助循环（{span_insts} 条指令）—— 自动限制为 ×1，避免静态 CFG 多层回边触发 2^d 指数级展开爆炸。"
            else:
                new_trip = min(2, max(1, loop_iters))
                trip_src = "inferred_aux_tail"
                e_label = f"aux ×{new_trip}"
                exp_en = f"Auxiliary/tail loop ({span_insts} insts) — capped at ×{new_trip} so non-hot cleanup loops do not distort trace weight."
                exp_zh = f"辅助/收尾循环（{span_insts} 条指令）—— 自动限制为 ×{new_trip}，避免非热点循环误用主循环迭代次数。"
                if new_trip > 1:
                    active_loop_intervals.append((lo_idx, hi_idx))
                    disjoint_aux_kept += 1
            for b in span:
                block_loop_kind.setdefault(b["id"], lkind)

        e["trip"] = new_trip
        e["loop_kind"] = lkind
        e["trip_source"] = trip_src
        e["label"] = e_label
        e["prob"] = round(new_trip / float(new_trip + 1), 4)

        latch_blk = blocks[l_idx]
        if latch_blk["terminator"]["kind"] == "cbr_loop":
            latch_blk["terminator"]["trip"] = new_trip
            latch_blk["terminator"]["prob"] = e["prob"]
            latch_blk["terminator"]["loop_kind"] = lkind
            latch_blk["terminator"]["trip_source"] = trip_src
        updated_cbr = False
        if l_idx in block_cbr_op_ref:
            cand = block_cbr_op_ref[l_idx]
            hdr_labels = {blocks[h_idx]["label"], *(blocks[h_idx].get("aliases") or [])}
            if not cand.get("target") or cand.get("target") in hdr_labels:
                cand["trip"] = new_trip
                cand["loop_kind"] = lkind
                updated_op_ids.add(id(cand))
                updated_cbr = True
        if not updated_cbr:
            hdr_labels = [blocks[h_idx]["label"], *(blocks[h_idx].get("aliases") or [])]
            for lbl in hdr_labels:
                for cand in cbr_by_target_label.get(lbl, []):
                    cand["trip"] = new_trip
                    cand["loop_kind"] = lkind
                    updated_op_ids.add(id(cand))
                    updated_cbr = True

        if h_idx <= l_idx:
            loop_intervals_refined.append((h_idx, l_idx, new_trip))

        loop_records.append({
            "edge_id": e["id"],
            "header_id": blocks[h_idx]["id"],
            "header_label": blocks[h_idx]["label"],
            "latch_id": latch_blk["id"],
            "latch_label": latch_blk["label"],
            "loop_kind": lkind,
            "trip": new_trip,
            "trip_source": trip_src,
            "explanation_en": exp_en,
            "explanation_zh": exp_zh,
        })

    # Safety sweep: cap any unmapped stray loop CBR op to trip=1 so it cannot retain raw loop_iters
    for ins in ops:
        if ins.get("op") == "CBR" and (ins.get("mode") == "loop" or "trip" in ins) and id(ins) not in updated_op_ids:
            ins["trip"] = 1
            ins.setdefault("loop_kind", "unmapped_capped")

    # Recompute est_exec_count and est_cycle_share_pct using refined loop trips
    n_blocks = len(blocks)
    fwd_out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for e in edges:
        if not e.get("is_back_edge"):
            fwd_out[int(e["src_idx"])].append(e)

    base_prob = [0.0] * n_blocks
    if n_blocks > 0:
        base_prob[0] = 1.0
        for i in range(n_blocks):
            p_i = base_prob[i]
            if p_i <= 1e-9:
                continue
            outs = fwd_out.get(i, [])
            if blocks[i]["terminator"]["kind"] == "cbr_loop":
                for e in outs:
                    base_prob[int(e["dst_idx"])] = min(1.0, base_prob[int(e["dst_idx"])] + p_i)
            else:
                for e in outs:
                    ep = float(e.get("prob", 1.0))
                    base_prob[int(e["dst_idx"])] = min(1.0, base_prob[int(e["dst_idx"])] + p_i * ep)

    loop_mult = [1.0] * n_blocks
    for h_idx, l_idx, trip in loop_intervals_refined:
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
        role, title_en, title_zh, sum_en, sum_zh = _classify_block_semantics(
            b,
            anns_by_block.get(b["id"], []),
            is_spin_wait=(b["id"] in spin_block_ids),
            is_comm_kernel=is_comm_kernel,
            loop_kind=block_loop_kind.get(b["id"], ""),
        )
        b["semantic_role"] = role
        b["semantic_title"] = title_en
        b["semantic_title_zh"] = title_zh
        b["semantic_summary"] = sum_en
        b["semantic_summary_zh"] = sum_zh

    for e in edges:
        s_idx = int(e["src_idx"])
        if e.get("kind") == "loop_back":
            trip = max(1, int(e.get("trip", 1)))
            outer_mult = loop_mult[s_idx] / float(trip + 1) if loop_mult[s_idx] >= (trip + 1) else 1.0
            e["est_traversals"] = round(base_prob[s_idx] * outer_mult * trip, 2)
        elif blocks[s_idx]["terminator"]["kind"] == "cbr_loop":
            trip = max(1, int(blocks[s_idx]["terminator"]["trip"]))
            outer_mult = loop_mult[s_idx] / float(trip + 1) if loop_mult[s_idx] >= (trip + 1) else 1.0
            e["est_traversals"] = round(base_prob[s_idx] * outer_mult, 2)
        else:
            e["est_traversals"] = round(blocks[s_idx]["est_exec_count"] * float(e.get("prob", 1.0)), 2)

    return {
        "total_loops": len(loop_records),
        "primary_loops": sum(1 for r in loop_records if r["loop_kind"] in ("primary_compute", "comm_payload")),
        "spin_wait_loops": sum(1 for r in loop_records if r["loop_kind"] == "spin_wait"),
        "aux_loops": sum(1 for r in loop_records if r["loop_kind"] == "aux_loop"),
        "nested_aux_capped_loops": nested_aux_capped_loops,
        "why_runtime_param_en": (
            "Static AMDGPU .co ELFs read dynamic loop bounds (tokens, hidden_dim, K tiles) from runtime kernarg registers. "
            "Spin-wait polls are auto-folded to ×1 and auxiliary/tail loops to ×1–2; only the primary loop uses Loop Iters."
        ),
        "why_runtime_param_zh": (
            "静态 .co 二进制中循环次数由运行时 kernarg 参数决定（如 token 数、隐藏维或 K 分块）。"
            "现已自动将轮询等待循环折叠为 ×1、辅助收尾循环压为 ×1–2，仅主循环采用左侧 Loop Iters 运行时参数。"
        ),
        "loops": loop_records,
    }


def _load_upstream_bundle_for_cfg(from_bundle: str) -> Dict[str, Any]:
    """Load model_spec, topology, gfx_arch & flattened DAG ops from a FrameworkBundle, execution_graph, or dryrun_pack dir."""
    empty: Dict[str, Any] = {
        "source_name": "",
        "model_spec": None,
        "topology": {},
        "gfx_arch": "",
        "ops": [],
    }
    raw_p = str(from_bundle or "").strip()
    if not raw_p or not os.path.exists(raw_p):
        return empty

    obj: Dict[str, Any] = {}
    exec_graph: Dict[str, Any] = {}
    if os.path.isdir(raw_p):
        for fn in ("01_framework_bundle.json", "framework_bundle.json"):
            fp = os.path.join(raw_p, fn)
            if os.path.isfile(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    obj = loaded
                    if isinstance(loaded.get("execution_graph"), dict):
                        exec_graph = loaded["execution_graph"]
                break
        if not exec_graph:
            for fn in ("execution_graph.json", "exec_graph.json"):
                fp = os.path.join(raw_p, fn)
                if os.path.isfile(fp):
                    with open(fp, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        exec_graph = loaded
                    break
    else:
        with open(raw_p, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            return empty
        obj = loaded
        if isinstance(loaded.get("execution_graph"), dict):
            exec_graph = loaded["execution_graph"]
        elif any(isinstance(loaded.get(k), list) for k in ("dense_layer_ops", "moe_layer_ops", "ops")):
            exec_graph = loaded

    ms_raw = obj.get("model_spec")
    model_spec: Optional[Dict[str, Any]] = None
    if isinstance(ms_raw, dict) and (ms_raw.get("H") or ms_raw.get("hidden_dim") or ms_raw.get("hidden_size")):
        model_spec = dict(ms_raw)
        if "H" not in model_spec:
            model_spec["H"] = int(ms_raw.get("hidden_dim") or ms_raw.get("hidden_size") or 7168)
        if "n_routed" not in model_spec and "n_routed_experts" in ms_raw:
            model_spec["n_routed"] = int(ms_raw.get("n_routed_experts") or 0)
        if "topk" not in model_spec and "experts_per_token" in ms_raw:
            model_spec["topk"] = int(ms_raw.get("experts_per_token") or 0)

    prov = obj.get("provenance") if isinstance(obj.get("provenance"), dict) else {}
    topo = prov.get("topology") if isinstance(prov.get("topology"), dict) else {}
    if not topo and isinstance(exec_graph.get("topology"), dict):
        topo = exec_graph["topology"]

    ops: List[Dict[str, Any]] = []
    for key in ("dense_layer_ops", "moe_layer_ops", "tail_ops", "mtp_draft_ops", "ops"):
        grp = exec_graph.get(key)
        if isinstance(grp, list):
            for op in grp:
                if isinstance(op, dict):
                    ops.append(op)

    return {
        "source_name": os.path.basename(os.path.abspath(raw_p)),
        "model_spec": model_spec,
        "topology": dict(topo) if isinstance(topo, dict) else {},
        "gfx_arch": str(obj.get("gfx_arch") or "").lower().strip(),
        "ops": ops,
    }


def _match_bundle_op(
    ops: List[Dict[str, Any]],
    op_name: str,
    km_role: str,
    kernel_haystack: str,
) -> Optional[Dict[str, Any]]:
    if not ops:
        return None
    want = str(op_name or "").strip().lower()
    if want:
        for op in ops:
            if str(op.get("name") or "").strip().lower() == want:
                return op
        for op in ops:
            if want in str(op.get("name") or "").strip().lower():
                return op
        return None

    low_hay = kernel_haystack.lower()
    if km_role == "mori_comm":
        if "combine" in low_hay:
            for op in ops:
                if op.get("op_type") == "comm_ep_combine" or "combine" in str(op.get("name") or "").lower():
                    return op
        if "dispatch" in low_hay:
            for op in ops:
                if op.get("op_type") == "comm_ep_dispatch" or "dispatch" in str(op.get("name") or "").lower():
                    return op
    elif km_role in ("comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt"):
        for op in ops:
            if op.get("co_role") == km_role or op.get("op_type") == "comm_tp_allreduce":
                return op
    if km_role:
        for op in ops:
            if op.get("co_role") == km_role or op.get("prefill_co_role") == km_role:
                return op
    return None


def _resolve_upstream_launch_params(
    resolved: str,
    kernel_filter: str,
    hsaco_summary: Dict[str, Any],
    arch: str,
    fidelity: str,
    run_l1_sim: bool,
    manual_loop_iters: Optional[int],
    manual_ctas: Optional[int],
    manual_waves_per_cta: Optional[int],
    from_bundle: str = "",
    op_name: str = "",
    batch_tokens: int = 32,
    image_catalog_dir: str = "",
    dtype: str = "",
) -> Dict[str, Any]:
    """Resolve loop_iters, ctas, and waves_per_cta from upstream bundle/catalog/ELF, with manual overrides winning."""
    co_base = os.path.basename(resolved)
    hay_m = f"{co_base} {kernel_filter}".lower()
    batch_tok = max(1, int(batch_tokens or 32))

    # 1. Determine catalog_dir
    cat_dir = str(image_catalog_dir or "").strip()
    if not cat_dir:
        co_parent = os.path.dirname(os.path.abspath(resolved))
        if os.path.basename(co_parent) == "co":
            gp = os.path.dirname(co_parent)
            if os.path.isfile(os.path.join(gp, "image_catalog.json")):
                cat_dir = gp
    if not cat_dir:
        cat_dir = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()

    # 2. Load upstream bundle context (if provided) and catalog model_spec (fallback)
    bundle_ctx = _load_upstream_bundle_for_cfg(from_bundle) if from_bundle else {
        "source_name": "", "model_spec": None, "topology": {}, "gfx_arch": "", "ops": [],
    }
    b_ms = bundle_ctx.get("model_spec")
    b_topo = bundle_ctx.get("topology") or {}

    cat_ms: Dict[str, Any] = {}
    if cat_dir:
        cat_json = os.path.join(cat_dir, "image_catalog.json")
        if os.path.isfile(cat_json):
            try:
                with open(cat_json, "r", encoding="utf-8") as f:
                    cat_obj = json.load(f)
                if isinstance(cat_obj.get("model_spec"), dict):
                    cat_ms = cat_obj["model_spec"]
            except Exception:
                cat_ms = {}

    hidden_dim = int(
        (b_ms or {}).get("H")
        or (b_ms or {}).get("hidden_dim")
        or cat_ms.get("hidden_dim")
        or 7168
    )
    ngpu = int(
        b_topo.get("ep_size")
        or b_topo.get("world_size")
        or cat_ms.get("ep_size")
        or cat_ms.get("world_size")
        or 8
    )
    if ngpu <= 1:
        ngpu = int(b_topo.get("world_size") or cat_ms.get("world_size") or 8)

    arch_hint_l = (
        bundle_ctx.get("gfx_arch")
        or ("gfx950" if ("gfx950" in co_base.lower() or "mi35" in str(arch).lower()) else "gfx942")
    )

    km_meta: Dict[str, Any] = {}
    km_role = ""
    try:
        from .kernel_store import (
            infer_kernel_metadata,
            lookup_allreduce_launch_config,
            lookup_mori_launch_config,
        )
        km_meta = infer_kernel_metadata(co_base, symbol=str(kernel_filter or ""))
        km_role = str(km_meta.get("role") or "")
    except Exception:
        lookup_allreduce_launch_config = None  # type: ignore[assignment]
        lookup_mori_launch_config = None  # type: ignore[assignment]

    matched_op = _match_bundle_op(bundle_ctx.get("ops") or [], op_name, km_role, hay_m)
    ph = "combine" if "combine" in hay_m else "dispatch"
    explicit_dt = str(dtype or "").lower().strip()
    if explicit_dt:
        dt_m = "fp8" if "fp8" in explicit_dt else ("fp4" if "fp4" in explicit_dt else "bf16")
    else:
        dt_m = "fp8" if "fp8" in hay_m else ("fp4" if "fp4" in hay_m else "bf16")

    # 3. Resolve recommended (ctas, waves_per_cta, threads_per_block)
    rec_ctas = 16
    rec_wf = int(hsaco_summary.get("wavefront_size") or 64)
    rec_threads = int(hsaco_summary.get("max_flat_workgroup_size") or 0)
    if rec_threads > 0:
        rec_waves = max(1, min(16, rec_threads // max(1, rec_wf)))
        rec_source = "hsaco_elf_metadata"
        rec_detail = f"AMDHSA max_flat_workgroup_size={rec_threads} (wf={rec_wf})"
    else:
        rec_waves = 4
        rec_source = "default"
        rec_detail = "fallback default (ctas=16, waves_per_cta=4)"

    if km_role == "mori_comm" and lookup_mori_launch_config is not None:
        try:
            mc = lookup_mori_launch_config(
                phase=ph,
                ngpu=ngpu,
                batch_tokens=batch_tok,
                catalog_dir=cat_dir,
                hidden_dim=hidden_dim,
                dtype=dt_m,
                arch=arch_hint_l,
            )
            if mc:
                rec_ctas = int(mc["ctas"])
                rec_waves = int(mc["waves_per_block"])
                rec_threads = int(mc["threads_per_block"])
                rec_source = str(mc["source"])
                rec_detail = str(mc.get("detail") or "")
        except Exception:
            pass
    elif km_role in ("comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt") and lookup_allreduce_launch_config is not None:
        try:
            ac = lookup_allreduce_launch_config(
                msg_bytes=max(1, batch_tok) * hidden_dim * 2,
                ngpu=ngpu,
                catalog_dir=cat_dir,
            )
            if ac:
                rec_ctas = int(ac["ctas"])
                rec_waves = int(ac["waves_per_block"])
                rec_threads = int(ac["threads_per_block"])
                rec_source = str(ac["source"])
                rec_detail = str(ac.get("detail") or "")
        except Exception:
            pass
    elif matched_op is not None:
        try:
            from modules.framework_graph.src.dryrun_tracer import resolve_l3_launch_geometry_for_batch
            geom = resolve_l3_launch_geometry_for_batch(
                matched_op,
                batch_tokens=batch_tok,
                model=b_ms,
                gfx_arch=arch_hint_l,
            )
            rec_ctas = max(1, min(256, int(geom.get("total_blocks") or rec_ctas)))
            rec_waves = max(1, min(16, int(geom.get("waves_per_block") or rec_waves)))
            rec_threads = int(geom.get("threads_per_block") or (rec_waves * rec_wf))
            rec_source = "l3_bundle_launch_geometry"
            rec_detail = f"op={matched_op.get('name')} batch={batch_tok} ({geom.get('source', '')})"
        except Exception:
            pass

    # 4. Apply manual overrides for ctas / waves_per_cta
    if manual_ctas is not None:
        eff_ctas = max(1, min(256, int(manual_ctas)))
        ctas_source = "manual_cli"
        ctas_detail = "user --ctas"
    else:
        eff_ctas = max(1, min(256, int(rec_ctas)))
        ctas_source = rec_source
        ctas_detail = rec_detail

    uncapped_waves: Optional[int] = None
    waves_capped_for_fast_mode = False
    if manual_waves_per_cta is not None:
        eff_waves = max(1, min(16, int(manual_waves_per_cta)))
        waves_source = "manual_cli"
        waves_detail = "user --waves-per-cta"
    else:
        eff_waves = max(1, min(16, int(rec_waves)))
        waves_source = rec_source
        waves_detail = rec_detail
        if run_l1_sim and str(fidelity).lower() != "cycle" and eff_waves > 8:
            uncapped_waves = eff_waves
            eff_waves = 8
            waves_capped_for_fast_mode = True
            waves_detail = f"{rec_detail} [capped {uncapped_waves}->8 for L1 fast mode waves_per_cu=8]"

    # 5. Resolve loop_iters (manual wins if provided)
    if manual_loop_iters is not None:
        eff_loop_iters = max(1, min(64, int(manual_loop_iters)))
        loop_source = "manual_cli"
        loop_detail = "user --loop-iters"
    elif km_role == "mori_comm":
        elem_bytes = 1.0 if dt_m == "fp8" else (0.5 if dt_m == "fp4" else 2.0)
        row_bytes = hidden_dim * elem_bytes
        eff_loop_iters = max(1, min(64, int(math.ceil(row_bytes / 2048.0))))
        loop_source = "upstream_mori_hidden_chunks"
        loop_detail = f"hidden_dim={hidden_dim}, dtype={dt_m} -> ceil({int(row_bytes)}/2048)={eff_loop_iters}"
    elif km_role in ("comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt"):
        total_b = max(hidden_dim * 2, batch_tok * hidden_dim * 2)
        per_iter = max(1, eff_ctas * eff_waves * 64 * 16)
        eff_loop_iters = max(1, min(64, int(math.ceil(total_b / float(per_iter)))))
        loop_source = "upstream_allreduce_chunks"
        loop_detail = f"msg_bytes={total_b}, ctas={eff_ctas}, waves={eff_waves} -> {eff_loop_iters}"
    elif km_role.startswith(("gemm_", "fmoe_")):
        k_val = int((matched_op or {}).get("params", {}).get("K") or hidden_dim)
        op_tile = (matched_op or {}).get("tile") or []
        bk = int((op_tile[2] if len(op_tile) >= 3 else 0) or km_meta.get("tile_k") or 64)
        eff_loop_iters = max(1, min(64, int(math.ceil(k_val / float(max(1, bk))))))
        loop_source = "upstream_gemm_k_tiles"
        loop_detail = f"K={k_val}, bk={bk} -> ceil({k_val}/{bk})={eff_loop_iters}"
    elif km_role.startswith(("mla_", "fmha_", "paged_")):
        eff_loop_iters = 8
        loop_source = "upstream_attn_default"
        loop_detail = "default attention loop_iters=8"
    else:
        eff_loop_iters = max(1, min(64, int(math.ceil(hidden_dim / 1024.0))))
        loop_source = "upstream_hidden_chunks"
        loop_detail = f"hidden_dim={hidden_dim} -> ceil({hidden_dim}/1024)={eff_loop_iters}"

    return {
        "loop_iters": eff_loop_iters,
        "ctas": eff_ctas,
        "waves_per_cta": eff_waves,
        "recommended_launch": {
            "ctas": rec_ctas,
            "waves_per_cta": rec_waves,
            "threads_per_block": rec_threads if rec_threads > 0 else rec_waves * rec_wf,
            "max_flat_workgroup_size": int(hsaco_summary.get("max_flat_workgroup_size") or 0),
            "source": rec_source,
            "detail": rec_detail,
        },
        "launch_resolution": {
            "loop_iters": {"value": eff_loop_iters, "source": loop_source, "detail": loop_detail},
            "ctas": {"value": eff_ctas, "source": ctas_source, "detail": ctas_detail},
            "waves_per_cta": {"value": eff_waves, "source": waves_source, "detail": waves_detail},
            "hidden_dim": hidden_dim,
            "ngpu": ngpu,
            "batch_tokens": batch_tok,
            "from_bundle": bundle_ctx.get("source_name") or "",
            "matched_op": str((matched_op or {}).get("name") or ""),
            "waves_capped_for_fast_mode": waves_capped_for_fast_mode,
            **({"uncapped_waves_per_cta": uncapped_waves} if uncapped_waves is not None else {}),
        },
    }


def extract_kernel_cfg(
    co_path: str,
    loop_iters: Optional[int] = None,
    branch_prob: float = 0.25,
    primary_loop_only: bool = False,
    kernel_filter: str = "",
    run_l1_sim: bool = False,
    arch: str = "mi300x",
    fidelity: str = "fast",
    threads: int = 2,
    ctas: Optional[int] = None,
    waves_per_cta: Optional[int] = None,
    out_dir: str = "",
    max_ops_per_block: int = 80,
    from_bundle: str = "",
    op_name: str = "",
    batch_tokens: int = 32,
    image_catalog_dir: str = "",
    dtype: str = "",
) -> Dict[str, Any]:
    """Extract L2 Basic-Block CFG from a `.co` kernel and optionally overlay L1 simulation telemetry."""
    resolved = resolve_co_path(co_path) if not os.path.isabs(co_path) else co_path
    if not resolved or not os.path.isfile(resolved):
        candidate = os.path.join(default_co_dir(), os.path.basename(co_path))
        if os.path.isfile(candidate):
            resolved = candidate
        else:
            raise FileNotFoundError(f"AMDGPU code object not found: {co_path}")

    hsaco_meta = parse_hsaco_metadata(resolved)
    hsaco_summary = summarize_hsaco_meta(hsaco_meta)

    launch_res = _resolve_upstream_launch_params(
        resolved=resolved,
        kernel_filter=kernel_filter,
        hsaco_summary=hsaco_summary,
        arch=arch,
        fidelity=fidelity,
        run_l1_sim=run_l1_sim,
        manual_loop_iters=loop_iters,
        manual_ctas=ctas,
        manual_waves_per_cta=waves_per_cta,
        from_bundle=from_bundle,
        op_name=op_name,
        batch_tokens=batch_tokens,
        image_catalog_dir=image_catalog_dir,
        dtype=dtype,
    )
    loop_iters = int(launch_res["loop_iters"])
    ctas = int(launch_res["ctas"])
    waves_per_cta = int(launch_res["waves_per_cta"])
    branch_prob = max(0.0, min(1.0, float(branch_prob)))

    meta, cached_ops, summary = parse_co_file_cached(
        resolved,
        loop_iters=loop_iters,
        cfg_mode=True,
        branch_prob=branch_prob,
        primary_loop_only=bool(primary_loop_only),
        kernel_filter=kernel_filter,
    )
    # Copy ops before per-loop semantic refinement so we never mutate the LRU cache
    ops = [dict(o) for o in cached_ops]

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

    real_lds_bytes = int(meta.get("lds_bytes", 0)) or int(hsaco_summary.get("lds_bytes", 0))

    def _ops_to_disasm_lines(ir_ops: List[Dict[str, Any]]) -> List[str]:
        out_lines: List[str] = []
        for o in ir_ops:
            op_n = str(o.get("op", ""))
            if op_n in ("LDS", "LDS_ATOMIC"):
                w = str(o.get("width", "b32")).lower()
                st = int(o.get("stride", 1) or 1)
                mn = (
                    "ds_read_b128" if w == "r128"
                    else "ds_write_b128" if w == "w128"
                    else "ds_read_b64" if w == "b64"
                    else "ds_read_b32"
                )
                extra = f" stride={st}" if st > 1 else ""
                if o.get("pattern"):
                    extra += f" pattern={o['pattern']}"
                out_lines.append(f"{mn} v{max(0, int(o.get('dst', 0)))}, v{max(0, int(o.get('s0', 0)))}{extra}")
            elif op_n in ("LD", "ASYNC", "ATOMIC"):
                dst_r = int(o.get("dst", -1))
                s0_r = int(o.get("s0", -1))
                extra = f" pattern={o['pattern']}" if o.get("pattern") else ""
                out_lines.append(f"LD 0x{int(o.get('imm_off', 0)):x} {int(o.get('nlines', 1))} {dst_r} {s0_r} -1{extra}")
            elif op_n == "ST":
                s0_r = int(o.get("s0", -1))
                s1_r = int(o.get("s1", -1))
                extra = f" pattern={o['pattern']}" if o.get("pattern") else ""
                out_lines.append(f"ST 0x{int(o.get('imm_off', 0)):x} {int(o.get('nlines', 1))} {s0_r} {s1_r}{extra}")
        return out_lines

    mem_source_hints: Optional[Dict[str, Any]] = None
    k_name_str = str(meta.get("kernel_name", os.path.basename(resolved)) or "")
    if image_catalog_dir:
        try:
            from .kernel_store import KernelStore
            ks_pat = KernelStore.load(image_catalog_dir, include_builtin=False)
            mem_source_hints = ks_pat.lookup_kernel_memory_pattern(k_name_str) or ks_pat.lookup_kernel_memory_pattern(os.path.basename(resolved))
        except Exception:
            mem_source_hints = None
    memory_pattern_profile = infer_memory_pattern_profile(
        k_name_str,
        disasm_lines=_ops_to_disasm_lines(ops),
        source_hints=mem_source_hints,
    )

    comm_ir = annotate_cfg_with_comm_ir(
        blocks,
        edges,
        co_filename=os.path.basename(resolved),
        kernel_role=str(meta.get("kernel_name", os.path.basename(resolved)) or ""),
        lds_bytes=real_lds_bytes,
        has_dwarf=bool(hsaco_summary.get("has_dwarf")),
        block_ops_map=block_comm_ops,
        hsaco_meta=hsaco_meta,
    )

    loop_diagnostics = _refine_loops_and_semantics(
        ops=ops,
        blocks=blocks,
        edges=edges,
        comm_ir=comm_ir,
        loop_iters=loop_iters,
        primary_loop_only=bool(primary_loop_only),
        co_filename=os.path.basename(resolved),
    )

    # Emit compact .htr CFG trace AFTER loop refinement (to out_dir if given, otherwise temp file)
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
            eff_arch = str(arch or "mi300x")
            if (eff_fidelity == "cycle" or int(waves_per_cta or 0) > 8) and eff_arch.lower() in ("mi300x", "mi355x", "mi350x"):
                eff_arch = f"{eff_arch.lower()}-hf"
            extra_args: List[str] = []
            if eff_fidelity == "cycle":
                n_iods = 2 if ("355" in eff_arch or "350" in eff_arch) else 4
                extra_args = [
                    "--nuna-iods", str(n_iods),
                    "--nuna-port-hash", "1",
                    "--nuna-nps", "1",
                    "--remote-lat-stats", "1",
                ]
            job = TraceJob(
                arch=eff_arch,
                mode=eff_fidelity,
                htr_path=htr_path,
                threads=max(1, int(threads)),
                extra_args=extra_args,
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

    # Keep up to 256 kernel symbols; if a large multi-kernel fatbin has >256,
    # prioritize communication/dispatch/combine symbols so they are never truncated away.
    max_avail_ui = 256
    if len(avail_kernels) > max_avail_ui:
        _prio_terms = ("dispatch", "combine", "mori", "allreduce", "all_reduce", "shmem", "put_signal", "ep_")
        prio_syms = [k for k in avail_kernels if any(t in k.lower() for t in _prio_terms)]
        other_syms = [k for k in avail_kernels if not any(t in k.lower() for t in _prio_terms)]
        shown_avail = (prio_syms[:max_avail_ui] + other_syms[: max(0, max_avail_ui - len(prio_syms))])[:max_avail_ui]
    else:
        shown_avail = list(avail_kernels)

    result: Dict[str, Any] = {
        "metadata": {
            "co_file": os.path.basename(resolved),
            "co_path": resolved,
            "kernel_name": meta.get("kernel_name", os.path.basename(resolved)),
            "available_kernels": shown_avail,
            "total_available_kernels": len(avail_kernels),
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
            "loop_diagnostics": loop_diagnostics,
            "recommended_launch": launch_res["recommended_launch"],
            "launch_resolution": launch_res["launch_resolution"],
            "params": {
                "loop_iters": loop_iters,
                "branch_prob": branch_prob,
                "primary_loop_only": bool(primary_loop_only),
                "kernel_filter": str(kernel_filter or ""),
                "ctas": ctas,
                "waves_per_cta": waves_per_cta,
                "arch": arch,
                "fidelity": fidelity,
                "batch_tokens": int(batch_tokens or 32),
                "op_name": str(op_name or ""),
            },
        },
        "blocks": blocks,
        "edges": edges,
        "kernarg_metadata": hsaco_summary,
        "comm_ir": comm_ir,
        "memory_pattern_profile": memory_pattern_profile,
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
    parser.add_argument("--from-bundle", default="", help="Optional upstream 01_framework_bundle.json, execution_graph.json, or dryrun_pack dir for auto launch/loop resolution")
    parser.add_argument("--op-name", default="", help="Optional op name inside --from-bundle execution_graph")
    parser.add_argument("--batch-tokens", type=int, default=32, help="Batch token count for upstream tuning/launch lookup (default: 32)")
    parser.add_argument("--image-catalog-dir", default="", help="Optional image catalog directory (defaults to .co parent or HSIM_IMAGE_CATALOG_DIR)")
    parser.add_argument("--loop-iters", type=int, default=None, help="Optional manual override; auto-resolved from upstream catalog/bundle/model when omitted")
    parser.add_argument("--branch-prob", type=float, default=0.25, help="Default conditional forward branch probability")
    parser.add_argument("--primary-loop-only", action="store_true", help="Restrict loop trip expansion to primary compute loop")
    parser.add_argument("--kernel-filter", default="", help="Optional ELF kernel symbol filter")
    parser.add_argument("--run-l1-sim", action="store_true", help="Run heterosim_cpu on emitted .htr CFG trace")
    parser.add_argument("--arch", default="mi300x", help="Target GPU microarch preset for L1 simulation")
    parser.add_argument("--fidelity", default="fast", choices=["fast", "cycle"], help="L1 simulation fidelity")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for L1 simulation")
    parser.add_argument("--ctas", type=int, default=None, help="Optional manual override; auto-resolved from upstream catalog/bundle/ELF when omitted")
    parser.add_argument("--waves-per-cta", type=int, default=None, help="Optional manual override; auto-resolved from upstream catalog/bundle/ELF when omitted")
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
        from_bundle=args.from_bundle,
        op_name=args.op_name,
        batch_tokens=args.batch_tokens,
        image_catalog_dir=args.image_catalog_dir,
    )
    if args.json:
        print(json.dumps(res))
    else:
        md = res["metadata"]
        lr = md.get("launch_resolution") or {}
        print(f"Kernel: {md['kernel_name']} ({md['co_file']})")
        print(f"Blocks: {md['cfg_blocks']} | Edges: {md['cfg_edges']} | Loops: {md['cfg_loops']} | Insts: {md['total_insts']}")
        if lr:
            print(
                f"Launch: loop_iters={lr['loop_iters']['value']} ({lr['loop_iters']['source']}), "
                f"ctas={lr['ctas']['value']} ({lr['ctas']['source']}), "
                f"waves_per_cta={lr['waves_per_cta']['value']} ({lr['waves_per_cta']['source']})"
            )
        if res["l1_overlay"]:
            ov = res["l1_overlay"]
            print(f"L1 ({ov['arch']} {ov['fidelity']}): {ov['cycles']} cyc ({ov['wall_us']} us) | IPC={ov['ipc']} | SQC={ov['sqc_hit_pct']}% | SIMT div={ov['simt_div_branches']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
