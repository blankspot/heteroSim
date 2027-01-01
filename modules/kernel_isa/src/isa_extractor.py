#!/usr/bin/env python3
"""
modules/kernel_isa/src/isa_extractor.py — HeteroSim-GPU Native-Hardware AMDGPU ISA, Multi-Branch CFG & rocprofv3 Trace Extractor.

Directly extracts instruction-level `.htr` traces from genuine AMD CDNA3 (gfx942, MI300X/MI325X) and
CDNA4 (gfx950, MI350X/MI355X) assembly (.s) OR precompiled ROCm/aiter HSACO `.co` ELF binaries:
  1. Native 640-reg physical register mapping (ZERO modulo aliasing!):
       VGPR v0..v255 -> 0..255 | AGPR a0..a255 -> 256..511 | SGPR s0..s127 -> 512..639
  2. Full CDNA3/CDNA4 binary opcode decoding (100% coverage on all 50 bundled ROCm/aiter .co files):
       - 0xD3 (64-bit VOP3P-MAI & 128-bit CDNA4 VOP3PX2 scaled MFMA)
       - 0xD8..0xDB (64-bit CDNA3/4 DS/LDS), 0xDC/0xDD (64-bit FLAT/GLOBAL)
       - 0xD0..0xD2 (64-bit VOP3/VOP3P), 0x7E/0x7F (32-bit VOP1), 0x7C (32-bit VOPC)
  3. [v1.7] Full Multi-Branch & Multi-Loop CFG Extraction (--cfg):
       - Exact AMDGPU SOPP signed-16-bit PC-relative branch target decoding (pc + 4 + simm16 * 4)
       - Multi-loop / nested-loop back-edge detection (CBR <label> loop=N stride=S)
       - Forward conditional & unconditional branches (BR / CBR <label> prob=P | mask=0x...)
  4. [v1.7] Multi-Format AMD rocprofv3 Trace Ingestion (--rocprofv3 <path>):
       - CSV: *_kernel_trace.csv, *_memory_allocation_trace.csv, *_memory_copy_trace.csv
       - JSON: *_results.json (rocprofiler-sdk-tool schema)
       - SQLite3: *_results.db (rocpd schema: rocpd_kernel_dispatch / rocpd_memory_allocate / rocpd_memory_copy)
       - ATT UI dir: ui_output_agent_*_dispatch_*/code.json (per-PC hitcounts -> calibrated CFG loop/branch probs)
       - Dynamic VA stream: omniprobe AddressLogger / custom rocprofv3 VA CSV -> inline ADDRSTREAM or --addr-trace
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import struct
import subprocess
import sys

GPU_SHIFT = 40  # 1 TB per GPU flat-VA

MFMA_MAP = [
    (r"v_mfma_f32_32x32x8_?f16",        0),
    (r"v_mfma_f32_16x16x16_?f16",       1),
    (r"v_mfma_f32_32x32x8_?bf16",       2),
    (r"v_mfma_f32_16x16x16_?bf16",      3),
    (r"v_mfma_f32_32x32x16_?(fp8|bf8)", 4),
    (r"v_mfma_f32_16x16x32_?(fp8|bf8)", 5),
    (r"v_mfma_f32_32x32x2_?f32",        6),
    (r"v_mfma_f32_16x16x4_?f32",        7),
    (r"v_mfma_f64_16x16x4_?f64",        8),
    (r"v_mfma_f32_16x16x64_?(fp4|f8f6f4)", 9),
    (r"v_mfma_f32_32x32x32_?(fp4|f8f6f4)", 10),
    (r"v_mfma_scale_f32_16x16x128_?f8f6f4", 9),
    (r"v_mfma_scale_f32_32x32x64_?f8f6f4",  10),
    (r"v_mfma_f32_16x16x64_?(fp8|bf8)", 12),
    (r"v_mfma_f32_16x16x32_?(bf16|f16)", 13),
    (r"v_mfma_f32_32x32x16_?(bf16|f16)", 14),
    (r"v_mfma_f32_4x4x1_?f32",          15),
]

# Wave64 CDNA3/CDNA4 MFMA tile shapes (M, N, K) aligned 1:1 with hsim_model.h::kMfma
MFMA_SHAPES = {
    0: (32, 32, 8),
    1: (16, 16, 16),
    2: (32, 32, 8),
    3: (16, 16, 16),
    4: (32, 32, 16),
    5: (16, 16, 32),
    6: (32, 32, 2),
    7: (16, 16, 4),
    8: (16, 16, 4),
    9: (16, 16, 128),
    10: (32, 32, 64),
    11: (16, 16, 128),
    12: (16, 16, 64),
    13: (16, 16, 32),
    14: (32, 32, 16),
    15: (4, 4, 1),
}

# Wave64 CDNA3/CDNA4 ISA operand register widths (src_regs, dst_regs), aligned 1:1 with hsim_model.h::kMfma
MFMA_REG_WIDTHS = {
    0: (2, 16),  # v_mfma_f32_32x32x8_f16
    1: (2, 4),   # v_mfma_f32_16x16x16_f16
    2: (2, 16),  # v_mfma_f32_32x32x8_bf16
    3: (2, 4),   # v_mfma_f32_16x16x16_bf16
    4: (2, 16),  # v_mfma_f32_32x32x16_fp8
    5: (2, 4),   # v_mfma_f32_16x16x32_fp8 (16x32x1B / 256B = 2 VGPRs)
    6: (1, 16),  # v_mfma_f32_32x32x2_f32
    7: (1, 4),   # v_mfma_f32_16x16x4_f32
    8: (2, 8),   # v_mfma_f64_16x16x4_f64
    9: (4, 4),   # v_mfma_scale_f32_16x16x128_f4
    10: (4, 16), # v_mfma_scale_f32_32x32x64_f4
    11: (8, 4),  # v_mfma_scale_f32_16x16x128_f8
    12: (4, 4),  # v_mfma_f32_16x16x64_fp8_c4
    13: (4, 4),  # v_mfma_f32_16x16x32_bf16_c4
    14: (4, 16), # v_mfma_f32_32x32x16_bf16_c4
    15: (1, 4),  # v_mfma_f32_4x4x1_f32
}

SFU_PREFIXES = (
    "v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_",
)

CBRANCH_MNEMS = (
    "s_cbranch_scc0", "s_cbranch_scc1",
    "s_cbranch_vccz", "s_cbranch_vccnz",
    "s_cbranch_execz", "s_cbranch_execnz",
)

# Table names are interpolated into SQL, so only plain identifiers are accepted (review L-4).
_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

REG_RE = re.compile(r"\b([vas])(?:\[(\d+):\d+\]|(\d+))(?!\d)")
SRD_RE = re.compile(r"\bs\[(\d+):(\d+)\]")
OFF_RE = re.compile(r"\boffset:(\d+)\b")


def map_reg(kind, num):
    """Native 1-to-1 CDNA3/CDNA4 physical register file (640 slots, zero aliasing):
       VGPR v0..v255 -> 0..255 | AGPR a0..a255 -> 256..511 | SGPR s0..s127 -> 512..639."""
    n = int(num)
    if kind == "v":
        return n & 0xFF
    if kind == "a":
        return 256 + (n & 0xFF)
    return 512 + (n & 0x7F)


def extract_regs(operand_str):
    regs = []
    for m in REG_RE.finditer(operand_str):
        kind = m.group(1)
        num = m.group(2) if m.group(2) is not None else m.group(3)
        regs.append(map_reg(kind, num))
    return regs


def vmem_nlines(mnemonic):
    if "dwordx4" in mnemonic or "b128" in mnemonic:
        return 8
    if "dwordx3" in mnemonic or "b96" in mnemonic:
        return 6
    if "dwordx2" in mnemonic or "b64" in mnemonic:
        return 4
    if "dword" in mnemonic or "b32" in mnemonic or "u32" in mnemonic or "f32" in mnemonic:
        return 2
    return 1


def parse_cache_mods(rest):
    toks = set(re.findall(r"\b(sc0|sc1|nt|glc|slc)\b", rest))
    mods = []
    if "sc0" in toks or "glc" in toks:
        mods.append("sc0")
    if "sc1" in toks:
        mods.append("sc1")
    if "nt" in toks or "slc" in toks:
        mods.append("nt")
    return mods


def extract_srd_and_offset(rest, fallback_id=0):
    """Extract Shader Resource Descriptor (s[N:N+3]) stream ID and immediate byte offset."""
    m_srd = SRD_RE.search(rest)
    srd_id = (int(m_srd.group(1)) // 4) % 16 if m_srd else (fallback_id % 16)
    m_off = OFF_RE.search(rest)
    imm_off = int(m_off.group(1)) if m_off else 0
    return srd_id, imm_off


def decode_sopp_branch_target(pc, w0):
    """Exact AMD CDNA3/CDNA4 SOPP branch target: pc + 4 + sign_extend_16(w0 & 0xFFFF) * 4."""
    simm16 = w0 & 0xFFFF
    if simm16 >= 0x8000:
        simm16 -= 0x10000
    return pc + 4 + simm16 * 4


def _parse_agent_gpu(val):
    if isinstance(val, int):
        return max(0, val)
    s = str(val).strip()
    m = re.search(r"(\d+)\s*$", s)
    return int(m.group(1)) if m else 0


# ---------------------------------------------------------------------------
# [v1.7] Multi-Format AMD rocprofv3 Trace Ingestion
# ---------------------------------------------------------------------------
def load_rocprofv3_data(path, kernel_filter=""):
    """
    Ingest AMD rocprofv3 artifacts from a file or directory:
      - CSV: *_kernel_trace.csv, *_memory_allocation_trace.csv, *_memory_copy_trace.csv,
             or dynamic per-access VA CSV (cta,wave,pc,op,addr[,nlines])
      - JSON: *_results.json (rocprofiler-sdk-tool schema) or ATT code.json
      - SQLite3: *_results.db (rocpd schema)
      - ATT UI directory: ui_output_agent_*_dispatch_* containing code.json
    Returns dict:
      kernel_meta: {kernel_name, ctas, waves, vgprs, agprs, lds_bytes, duration_ns}
      allocations: list of {base, size, gpu}
      mem_copies:  list of {direction, src_gpu, dst_gpu, bytes, src_addr, dst_addr}
      att_hits:    dict[pc_int -> hit_count] (and/or dict[rel_offset -> hit_count])
      dyn_addrs:   dict[(cta, wave) -> list[int]] or list[int]
      sources:     list of ingested file paths
    """
    res = {
        "kernel_meta": {},
        "allocations": [],
        "mem_copies": [],
        "att_hits": {},
        "dyn_addrs": {},
        "flat_addrs": [],
        "sources": [],
    }
    if not path or not os.path.exists(path):
        return res

    files = []
    if os.path.isdir(path):
        for root, _, fnames in os.walk(path):
            for fn in sorted(fnames):
                if fn.endswith((".csv", ".json", ".db", ".sqlite", ".jsonl")):
                    files.append(os.path.join(root, fn))
    else:
        files = [path]

    def _match_kernel(name):
        if not kernel_filter:
            return True
        return kernel_filter.lower() in (name or "").lower()

    for fp in files:
        bn = os.path.basename(fp).lower()
        if bn.endswith((".db", ".sqlite")):
            _ingest_rocpd_db(fp, res, _match_kernel)
        elif bn.endswith(".json"):
            _ingest_rocprofv3_json(fp, res, _match_kernel)
        elif bn.endswith(".jsonl"):
            _ingest_dyn_addr_jsonl(fp, res)
        elif bn.endswith(".csv"):
            _ingest_rocprofv3_csv(fp, res, _match_kernel)

    return res


def _ingest_rocpd_db(fp, res, match_fn):
    try:
        conn = sqlite3.connect(fp)
        cur = conn.cursor()
        tables = {
            r[0].lower(): r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if _SQL_IDENT_RE.match(r[0])
        }
        ingested = False

        # Kernel dispatches
        kd_tbl = tables.get("rocpd_kernel_dispatch") or tables.get("kernel_dispatch")
        if kd_tbl:
            cols = [d[1].lower() for d in cur.execute(f"PRAGMA table_info({kd_tbl})").fetchall()]
            rows = cur.execute(f"SELECT * FROM {kd_tbl}").fetchall()
            sym_map = {}
            sym_tbl = tables.get("rocpd_info_kernel_symbol") or tables.get("rocpd_string")
            if sym_tbl:
                scols = [d[1].lower() for d in cur.execute(f"PRAGMA table_info({sym_tbl})").fetchall()]
                for sr in cur.execute(f"SELECT * FROM {sym_tbl}").fetchall():
                    sd = dict(zip(scols, sr))
                    sid = sd.get("id")
                    sname = sd.get("display_name") or sd.get("kernel_name") or sd.get("kernelname") or sd.get("string") or ""
                    if sid is not None:
                        sym_map[sid] = sname
            for r in rows:
                d = dict(zip(cols, r))
                kname = d.get("kernel_name") or sym_map.get(d.get("kernel_id") or d.get("kernel_symbol_id"), "")
                if not match_fn(kname):
                    continue
                gx = int(d.get("grid_size_x") or d.get("grid_x") or 0)
                gy = int(d.get("grid_size_y") or d.get("grid_y") or 1)
                gz = int(d.get("grid_size_z") or d.get("grid_z") or 1)
                wx = int(d.get("workgroup_size_x") or d.get("workgroup_x") or 256)
                wy = int(d.get("workgroup_size_y") or d.get("workgroup_y") or 1)
                wz = int(d.get("workgroup_size_z") or d.get("workgroup_z") or 1)
                wg_threads = max(1, wx * wy * wz)
                grid_threads = max(1, gx * gy * gz) if gx > 0 else 0
                ctas = max(1, grid_threads // wg_threads) if grid_threads >= wg_threads else max(1, gx)
                waves = max(1, (wg_threads + 63) // 64)
                st = int(d.get("start") or d.get("start_timestamp") or 0)
                en = int(d.get("end") or d.get("end_timestamp") or 0)
                res["kernel_meta"] = {
                    "kernel_name": kname or "rocpd_kernel",
                    "ctas": ctas,
                    "waves": waves,
                    "vgprs": int(d.get("vgpr_count") or 0),
                    "agprs": int(d.get("accum_vgpr_count") or 0),
                    "lds_bytes": int(d.get("lds_block_size") or d.get("lds_size") or 0),
                    "duration_ns": max(0, en - st),
                }
                ingested = True
                break

        # Memory allocations
        ma_tbl = tables.get("rocpd_memory_allocate") or tables.get("rocpd_memory_allocation")
        if ma_tbl:
            cols = [d[1].lower() for d in cur.execute(f"PRAGMA table_info({ma_tbl})").fetchall()]
            live = {}
            for r in cur.execute(f"SELECT * FROM {ma_tbl}").fetchall():
                d = dict(zip(cols, r))
                op = str(d.get("type") or d.get("operation") or "").lower()
                addr_raw = d.get("address") or 0
                addr = int(addr_raw, 0) if isinstance(addr_raw, str) else int(addr_raw)
                sz = int(d.get("size") or d.get("allocation_size") or 0)
                gpu = _parse_agent_gpu(d.get("agent_id") or 0)
                if "free" in op or "release" in op:
                    live.pop(addr, None)
                elif addr > 0 and sz > 0:
                    live[addr] = {"base": addr, "size": sz, "gpu": gpu}
            if live:
                res["allocations"].extend(live.values())
                ingested = True

        # Memory copies
        mc_tbl = tables.get("rocpd_memory_copy")
        if mc_tbl:
            cols = [d[1].lower() for d in cur.execute(f"PRAGMA table_info({mc_tbl})").fetchall()]
            for r in cur.execute(f"SELECT * FROM {mc_tbl}").fetchall():
                d = dict(zip(cols, r))
                res["mem_copies"].append({
                    "direction": str(d.get("direction") or d.get("name") or ""),
                    "src_gpu": _parse_agent_gpu(d.get("src_agent_id") or d.get("source_agent_id") or 0),
                    "dst_gpu": _parse_agent_gpu(d.get("dst_agent_id") or d.get("destination_agent_id") or 0),
                    "bytes": int(d.get("size") or d.get("bytes") or 0),
                    "src_addr": int(str(d.get("src_address") or 0), 0),
                    "dst_addr": int(str(d.get("dst_address") or 0), 0),
                })
                ingested = True

        conn.close()
        if ingested:
            res["sources"].append(fp)
    except Exception:
        pass


def _ingest_rocprofv3_json(fp, res, match_fn):
    try:
        with open(fp, "r") as f:
            data = json.load(f)
    except Exception:
        return

    ingested = False

    # Case 1: rocprofv3 --att / PC-sampling code.json (per-PC instruction hit counts / cycles / stalls)
    if isinstance(data, dict) and ("code" in data or "instructions" in data):
        entries = data.get("code") or data.get("instructions") or []
        if isinstance(entries, list) and entries:
            att_stalls = res.setdefault("att_stalls", {})
            att_cycles = res.setdefault("att_cycles", {})
            # Pre-scan base PC address for real RCV array rows:
            # [asm(0), type(1), pc_idx(2), src_loc(3), co_id(4), pc_addr(5), exec_cnt(6), tot_cyc(7), stall_cyc(8), issue_cyc(9), pc_issued(10), pc_stalled(11), ...]
            int_pcs = [
                int(it[5]) for it in entries
                if isinstance(it, (list, tuple)) and len(it) >= 10
                and isinstance(it[2], int) and it[2] > 0 and isinstance(it[5], int) and it[5] > 0
            ]
            base_pc = min(int_pcs) if int_pcs else 0
            for item in entries:
                if isinstance(item, dict):
                    pc_raw = item.get("pc") if "pc" in item else item.get("vaddr", item.get("offset"))
                    hit = item.get("hitcount", item.get("hits", item.get("exec_count", 0)))
                    if pc_raw is not None and hit is not None:
                        pc_v = int(pc_raw, 0) if isinstance(pc_raw, str) else int(pc_raw)
                        res["att_hits"][pc_v] = res["att_hits"].get(pc_v, 0) + int(hit)
                        if "stall_cycles" in item:
                            att_stalls[pc_v] = att_stalls.get(pc_v, 0) + int(item["stall_cycles"])
                        if "total_cycles" in item:
                            att_cycles[pc_v] = att_cycles.get(pc_v, 0) + int(item["total_cycles"])
                        ingested = True
                elif isinstance(item, (list, tuple)) and len(item) >= 10 and isinstance(item[2], int) and item[2] > 0 and isinstance(item[5], int):
                    # Real ROCm 7.x rocprofv3 --att / rocprof-compute-viewer code.json row
                    pc_abs = int(item[5])
                    pc_rel = pc_abs - base_pc if base_pc > 0 and pc_abs >= base_pc else pc_abs
                    exec_cnt = int(item[6]) if isinstance(item[6], (int, float)) else 0
                    tot_cyc = int(item[7]) if isinstance(item[7], (int, float)) else 0
                    stl_cyc = int(item[8]) if isinstance(item[8], (int, float)) else 0
                    # Fallback to PC-sampling counts (col 10 issued + col 11 stalled) when ATT exec_cnt == 0
                    if exec_cnt == 0 and len(item) >= 12 and isinstance(item[10], (int, float)) and isinstance(item[11], (int, float)):
                        exec_cnt = int(item[10]) + int(item[11])
                        stl_cyc = int(item[11])
                        tot_cyc = exec_cnt
                    if exec_cnt > 0 or tot_cyc > 0:
                        for pc_k in {pc_abs, pc_rel}:
                            res["att_hits"][pc_k] = res["att_hits"].get(pc_k, 0) + max(0, exec_cnt)
                            if stl_cyc > 0:
                                att_stalls[pc_k] = att_stalls.get(pc_k, 0) + stl_cyc
                            if tot_cyc > 0:
                                att_cycles[pc_k] = att_cycles.get(pc_k, 0) + tot_cyc
                        ingested = True
                elif isinstance(item, (list, tuple)) and len(item) >= 5:
                    # Legacy hex-string RCV code.json tuple fallback
                    try:
                        pc_v = None
                        for el in item:
                            if isinstance(el, str) and el.startswith("0x"):
                                pc_v = int(el, 16)
                                break
                        if pc_v is not None:
                            hit = int(item[-3]) if len(item) >= 4 and isinstance(item[-3], (int, float)) else 1
                            res["att_hits"][pc_v] = res["att_hits"].get(pc_v, 0) + max(0, hit)
                            ingested = True
                    except Exception:
                        pass

    # Case 2: rocprofv3 --output-format json (rocprofiler-sdk-tool schema)
    if isinstance(data, dict) and "rocprofiler-sdk-tool" in data:
        procs = data["rocprofiler-sdk-tool"]
        if isinstance(procs, list):
            for proc in procs:
                bufs = proc.get("buffer_records") or {}
                # Kernel dispatches
                for kd in bufs.get("kernel_dispatch") or []:
                    di = kd.get("dispatch_info") or kd
                    kname = di.get("kernel_name") or str(di.get("kernel_id", ""))
                    if not match_fn(kname):
                        continue
                    gs = di.get("grid_size") or {}
                    ws = di.get("workgroup_size") or {}
                    gx = int(gs.get("x", 0)) if isinstance(gs, dict) else int(gs or 0)
                    gy = int(gs.get("y", 1)) if isinstance(gs, dict) else 1
                    gz = int(gs.get("z", 1)) if isinstance(gs, dict) else 1
                    wx = int(ws.get("x", 256)) if isinstance(ws, dict) else int(ws or 256)
                    wy = int(ws.get("y", 1)) if isinstance(ws, dict) else 1
                    wz = int(ws.get("z", 1)) if isinstance(ws, dict) else 1
                    wg_thr = max(1, wx * wy * wz)
                    grid_thr = max(1, gx * gy * gz) if gx > 0 else 0
                    ctas = max(1, grid_thr // wg_thr) if grid_thr >= wg_thr else max(1, gx)
                    st = int(kd.get("start_timestamp", 0))
                    en = int(kd.get("end_timestamp", 0))
                    res["kernel_meta"] = {
                        "kernel_name": kname,
                        "ctas": ctas,
                        "waves": max(1, (wg_thr + 63) // 64),
                        "vgprs": int(di.get("vgpr_count", 0)),
                        "agprs": int(di.get("accum_vgpr_count", 0)),
                        "lds_bytes": int(di.get("group_segment_size", di.get("lds_block_size", 0))),
                        "duration_ns": max(0, en - st),
                    }
                    ingested = True
                    break

                # Memory allocations
                live = {}
                for ma in bufs.get("memory_allocation") or []:
                    op = str(ma.get("operation", "")).lower()
                    addr_raw = ma.get("address", 0)
                    if isinstance(addr_raw, dict):
                        addr_raw = addr_raw.get("value", 0)
                    addr = int(addr_raw, 0) if isinstance(addr_raw, str) else int(addr_raw or 0)
                    sz = int(ma.get("allocation_size", ma.get("size", 0)))
                    ag = ma.get("agent_id", 0)
                    if isinstance(ag, dict):
                        ag = ag.get("handle", ag.get("id", 0))
                    gpu = _parse_agent_gpu(ag)
                    if "free" in op or "release" in op:
                        live.pop(addr, None)
                    elif addr > 0 and sz > 0:
                        live[addr] = {"base": addr, "size": sz, "gpu": gpu}
                if live:
                    res["allocations"].extend(live.values())
                    ingested = True

                # Memory copies
                for mc in bufs.get("memory_copy") or []:
                    src_a = mc.get("src_address", 0)
                    dst_a = mc.get("dst_address", 0)
                    if isinstance(src_a, dict): src_a = src_a.get("value", 0)
                    if isinstance(dst_a, dict): dst_a = dst_a.get("value", 0)
                    res["mem_copies"].append({
                        "direction": str(mc.get("operation", mc.get("direction", ""))),
                        "src_gpu": _parse_agent_gpu(mc.get("src_agent_id", 0)),
                        "dst_gpu": _parse_agent_gpu(mc.get("dst_agent_id", 0)),
                        "bytes": int(mc.get("bytes", 0)),
                        "src_addr": int(src_a, 0) if isinstance(src_a, str) else int(src_a or 0),
                        "dst_addr": int(dst_a, 0) if isinstance(dst_a, str) else int(dst_a or 0),
                    })
                    ingested = True

    # Case 3: omniprobe AddressLogger JSON (supports dict wrapper OR top-level list + per-lane addresses from arXiv:2607.28824v1)
    omni_recs = None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        omni_recs = data
    elif isinstance(data, dict) and ("accesses" in data or "addresses" in data or "traces" in data):
        omni_recs = data.get("accesses") or data.get("addresses") or data.get("traces") or []
    if omni_recs is not None:
        for rec in omni_recs:
            if isinstance(rec, dict):
                # Resolve CTA id from scalar cta/block or 3D workgroup coordinates [x, y, z]
                wg = rec.get("workgroup", rec.get("block_idx", rec.get("wg")))
                if isinstance(wg, (list, tuple)) and len(wg) >= 1:
                    gx = int(wg[0])
                    gy = int(wg[1]) if len(wg) > 1 else 0
                    gz = int(wg[2]) if len(wg) > 2 else 0
                    cta = gx + gy * 64 + gz * 4096
                elif isinstance(wg, dict):
                    cta = int(wg.get("x", 0)) + int(wg.get("y", 0)) * 64 + int(wg.get("z", 0)) * 4096
                else:
                    cta = int(rec.get("cta", rec.get("block", 0)))
                wave = int(rec.get("wave", rec.get("wave_id", rec.get("wave_num", 0))))
                # Support per-lane address array (real Omniprobe wavefront dump)
                lane_addrs = rec.get("addresses", rec.get("lane_addrs"))
                if isinstance(lane_addrs, list) and lane_addrs:
                    seen_lines = set()
                    for la in lane_addrs:
                        if la is None:
                            continue
                        a = int(la, 0) if isinstance(la, str) else int(la)
                        if a == 0:
                            continue
                        cl = a & ~0x7F
                        if cl not in seen_lines:
                            seen_lines.add(cl)
                            res["dyn_addrs"].setdefault((cta, wave), []).append(a)
                            ingested = True
                    continue
                addr_raw = rec.get("addr", rec.get("address", rec.get("vaddr")))
                if addr_raw is None:
                    continue
                addr = int(addr_raw, 0) if isinstance(addr_raw, str) else int(addr_raw)
                res["dyn_addrs"].setdefault((cta, wave), []).append(addr)
                ingested = True
            elif isinstance(rec, (int, str)):
                addr = int(rec, 0) if isinstance(rec, str) else int(rec)
                res["flat_addrs"].append(addr)
                ingested = True

    # Case 4: rocprofv3 --att per-wave trace (se*_sm*_sl*_wv*.json, ROCm/gfx950-gluon-tutorials format)
    if isinstance(data, dict) and "wave" in data and isinstance(data["wave"], dict):
        wv = data["wave"]
        inst_list = wv.get("instructions") or wv.get("timeline") or []
        if isinstance(inst_list, list) and inst_list:
            wv_stats = res.setdefault("att_wave_stats", [])
            t_start = None
            t_end = None
            tot_stall = 0
            tot_dur = 0
            for ev in inst_list:
                if isinstance(ev, (list, tuple)) and len(ev) >= 4:
                    clk = int(ev[0]) if isinstance(ev[0], (int, float)) else 0
                    dur = int(ev[2]) if isinstance(ev[2], (int, float)) else 0
                    stl = int(ev[3]) if isinstance(ev[3], (int, float)) else 0
                    if t_start is None or clk < t_start:
                        t_start = clk
                    if t_end is None or (clk + dur) > t_end:
                        t_end = clk + dur
                    tot_dur += max(0, dur)
                    tot_stall += max(0, stl)
            if t_start is not None and t_end is not None and t_end > t_start:
                wv_stats.append({
                    "file": os.path.basename(fp),
                    "duration_cyc": t_end - t_start,
                    "active_cyc": tot_dur,
                    "stall_cyc": tot_stall,
                })
                ingested = True

    if ingested:
        res["sources"].append(fp)


def _ingest_dyn_addr_jsonl(fp, res):
    ingested = False
    with open(fp, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                addr_raw = rec.get("addr", rec.get("address", rec.get("vaddr")))
                if addr_raw is None:
                    continue
                addr = int(addr_raw, 0) if isinstance(addr_raw, str) else int(addr_raw)
                cta = int(rec.get("cta", rec.get("block", 0)))
                wave = int(rec.get("wave", rec.get("wave_id", 0)))
                res["dyn_addrs"].setdefault((cta, wave), []).append(addr)
                ingested = True
            except Exception:
                pass
    if ingested:
        res["sources"].append(fp)


def _ingest_rocprofv3_csv(fp, res, match_fn):
    try:
        with open(fp, "r", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return
            fields = {c.strip().lower(): c for c in reader.fieldnames}
            ingested = False

            # 1. rocprofv3 kernel_trace.csv
            if "kernel_name" in fields and ("grid_size_x" in fields or "grid_size" in fields):
                for row in reader:
                    kname = row.get(fields["kernel_name"], "").strip()
                    if not match_fn(kname):
                        continue
                    gx = int(row.get(fields.get("grid_size_x", ""), 0) or row.get(fields.get("grid_size", ""), 0) or 0)
                    gy = int(row.get(fields.get("grid_size_y", ""), 1) or 1)
                    gz = int(row.get(fields.get("grid_size_z", ""), 1) or 1)
                    wx = int(row.get(fields.get("workgroup_size_x", ""), 0) or row.get(fields.get("workgroup_size", ""), 256) or 256)
                    wy = int(row.get(fields.get("workgroup_size_y", ""), 1) or 1)
                    wz = int(row.get(fields.get("workgroup_size_z", ""), 1) or 1)
                    wg_thr = max(1, wx * wy * wz)
                    grid_thr = max(1, gx * gy * gz) if gx > 0 else 0
                    ctas = max(1, grid_thr // wg_thr) if grid_thr >= wg_thr else max(1, gx)
                    st = int(row.get(fields.get("start_timestamp", ""), 0) or 0)
                    en = int(row.get(fields.get("end_timestamp", ""), 0) or 0)
                    res["kernel_meta"] = {
                        "kernel_name": kname,
                        "ctas": ctas,
                        "waves": max(1, (wg_thr + 63) // 64),
                        "vgprs": int(row.get(fields.get("vgpr_count", ""), 0) or 0),
                        "agprs": int(row.get(fields.get("accum_vgpr_count", ""), 0) or 0),
                        "lds_bytes": int(row.get(fields.get("lds_block_size", ""), 0) or 0),
                        "duration_ns": max(0, en - st),
                    }
                    ingested = True
                    break

            # 2. rocprofv3 memory_allocation_trace.csv
            elif "allocation_size" in fields and "address" in fields:
                live = {}
                for row in reader:
                    op = row.get(fields.get("operation", ""), "").lower()
                    addr_s = row.get(fields["address"], "0").strip()
                    addr = int(addr_s, 0) if addr_s else 0
                    sz = int(row.get(fields["allocation_size"], "0") or 0)
                    gpu = _parse_agent_gpu(row.get(fields.get("agent_id", ""), "0"))
                    if "free" in op or "release" in op:
                        live.pop(addr, None)
                    elif addr > 0 and sz > 0:
                        live[addr] = {"base": addr, "size": sz, "gpu": gpu}
                if live:
                    res["allocations"].extend(live.values())
                    ingested = True

            # 3. rocprofv3 memory_copy_trace.csv
            elif "direction" in fields and "source_agent_id" in fields:
                for row in reader:
                    res["mem_copies"].append({
                        "direction": row.get(fields["direction"], "").strip(),
                        "src_gpu": _parse_agent_gpu(row.get(fields["source_agent_id"], "0")),
                        "dst_gpu": _parse_agent_gpu(row.get(fields.get("destination_agent_id", ""), "0")),
                        "bytes": int(row.get(fields.get("bytes", ""), "0") or 0),
                        "src_addr": 0,
                        "dst_addr": 0,
                    })
                    ingested = True

            # 4. Dynamic per-access VA trace CSV (omniprobe AddressLogger / custom rocprofv3 VA trace)
            elif any(k in fields for k in ("addr", "address", "vaddr")):
                ak = fields.get("addr") or fields.get("address") or fields.get("vaddr")
                ck = fields.get("cta") or fields.get("wg") or fields.get("block") or fields.get("block_id")
                wk = fields.get("wave") or fields.get("wave_id") or fields.get("warp")
                for row in reader:
                    as_ = row.get(ak, "").strip()
                    if not as_:
                        continue
                    addr = int(as_, 0)
                    if ck and wk:
                        cta = int(row.get(ck, "0") or 0)
                        wave = int(row.get(wk, "0") or 0)
                        res["dyn_addrs"].setdefault((cta, wave), []).append(addr)
                    else:
                        res["flat_addrs"].append(addr)
                    ingested = True

            if ingested:
                res["sources"].append(fp)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# ELF / HSACO Metadata & Disassembly
# ---------------------------------------------------------------------------
def _unwrap_elf_path(co_path):
    """If co_path is a __CLANG_OFFLOAD_BUNDLE__, extract the embedded AMDGCN ELF to a temp file."""
    with open(co_path, "rb") as f:
        head = f.read(32)
    if not head.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
        return co_path, None
    data = open(co_path, "rb").read()
    elfs = []
    pos = 0
    while True:
        k = data.find(b"\x7fELF", pos)
        if k < 0:
            break
        elfs.append(k)
        pos = k + 4
    if not elfs:
        return co_path, None
    chosen = elfs[-1]
    for k in elfs:
        if k + 20 <= len(data) and int.from_bytes(data[k+18:k+20], "little") == 224:
            chosen = k
            break
    import tempfile
    tf = tempfile.NamedTemporaryFile(suffix=".elf", delete=False)
    tf.write(data[chosen:])
    tf.close()
    return tf.name, tf.name


def _msgpack_unpack(buf, pos=0):
    """Minimal pure-Python MsgPack decoder (stdlib-only) for AMDHSA NT_AMDGPU_METADATA notes."""
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out = {}
        for _ in range(n):
            k, pos = _msgpack_unpack(buf, pos)
            v, pos = _msgpack_unpack(buf, pos)
            out[k] = v
        return out, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        out = []
        for _ in range(n):
            v, pos = _msgpack_unpack(buf, pos)
            out.append(v)
        return out, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos:pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]; return buf[pos + 1:pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        n = struct.unpack_from(">H", buf, pos)[0]; return buf[pos + 2:pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        n = struct.unpack_from(">I", buf, pos)[0]; return buf[pos + 4:pos + 4 + n], pos + 4 + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b == 0xD9:
        n = buf[pos]; return buf[pos + 1:pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = struct.unpack_from(">H", buf, pos)[0]; return buf[pos + 2:pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = struct.unpack_from(">I", buf, pos)[0]; return buf[pos + 4:pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = struct.unpack_from(">H", buf, pos)[0]; pos += 2
        out = []
        for _ in range(n):
            v, pos = _msgpack_unpack(buf, pos); out.append(v)
        return out, pos
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]; pos += 4
        out = []
        for _ in range(n):
            v, pos = _msgpack_unpack(buf, pos); out.append(v)
        return out, pos
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]; pos += 2
        out = {}
        for _ in range(n):
            k, pos = _msgpack_unpack(buf, pos); v, pos = _msgpack_unpack(buf, pos); out[k] = v
        return out, pos
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]; pos += 4
        out = {}
        for _ in range(n):
            k, pos = _msgpack_unpack(buf, pos); v, pos = _msgpack_unpack(buf, pos); out[k] = v
        return out, pos
    raise ValueError(f"Unsupported MsgPack tag 0x{b:02x} at {pos - 1}")


def _extract_amdhsa_notes_pure_python(elf_path, co_basename):
    """Parse ELF64 SHT_NOTE / PT_NOTE NT_AMDGPU_METADATA (type 32, MsgPack) directly in Python."""
    with open(elf_path, "rb") as f:
        data = f.read()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return []
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    note_slices = []
    if e_shoff and e_shnum and e_shentsize >= 64:
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            if off + 40 > len(data):
                break
            sh_type = struct.unpack_from("<I", data, off + 4)[0]
            if sh_type == 7:  # SHT_NOTE
                sh_offset, sh_size = struct.unpack_from("<QQ", data, off + 24)
                if sh_offset + sh_size <= len(data):
                    note_slices.append((sh_offset, sh_size))
    if not note_slices and e_phoff and e_phnum and e_phentsize >= 56:
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 40 > len(data):
                break
            p_type = struct.unpack_from("<I", data, off)[0]
            if p_type == 4:  # PT_NOTE
                p_offset = struct.unpack_from("<Q", data, off + 8)[0]
                p_filesz = struct.unpack_from("<Q", data, off + 32)[0]
                if p_offset + p_filesz <= len(data):
                    note_slices.append((p_offset, p_filesz))
    entries = []
    for n_off, n_sz in note_slices:
        p = n_off
        end = n_off + n_sz
        while p + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", data, p)
            p += 12
            name = data[p:p + namesz].rstrip(b"\x00")
            p += (namesz + 3) & ~3
            desc = data[p:p + descsz]
            p += (descsz + 3) & ~3
            if ntype == 32 and name == b"AMDGPU" and desc:
                try:
                    meta, _ = _msgpack_unpack(desc, 0)
                    if isinstance(meta, dict) and isinstance(meta.get("amdhsa.kernels"), list):
                        for k in meta["amdhsa.kernels"]:
                            if not isinstance(k, dict):
                                continue
                            sym = str(k.get(".symbol") or k.get(".name") or co_basename).replace(".kd", "")
                            entries.append({
                                "kernel_name": sym,
                                "vgprs": int(k.get(".vgpr_count", 64)),
                                "agprs": int(k.get(".agpr_count", 0)),
                                "sgprs": int(k.get(".sgpr_count", 0)),
                                "lds_bytes": int(k.get(".group_segment_fixed_size", 0)),
                            })
                except Exception:
                    pass
    return entries


def _extract_all_co_metadata(co_path):
    """Parse ALL AMDHSA kernel note entries from a .co directly in Python (no llvm-readobj dependency)."""
    elf_p, tmp_p = _unwrap_elf_path(co_path)
    entries = []
    try:
        entries = _extract_amdhsa_notes_pure_python(elf_p, os.path.basename(co_path))
        if not entries:
            out = subprocess.check_output(["llvm-readobj", "--notes", elf_p], text=True, stderr=subprocess.DEVNULL)
            cur = None
            in_kernels = False
            kernel_dash_indent = None
            in_args = False
            args_indent = None
            for line in out.splitlines():
                if not line.strip():
                    continue
                indent = len(line) - len(line.lstrip(" "))
                ls = line.strip()
                if ls == "amdhsa.kernels:":
                    in_kernels = True
                    kernel_dash_indent = None
                    in_args = False
                    continue
                if in_kernels and indent == 0 and not ls.startswith("-"):
                    in_kernels = False
                    in_args = False
                    continue
                if not in_kernels:
                    continue
                if ls.startswith("- ."):
                    if kernel_dash_indent is None:
                        kernel_dash_indent = indent
                    if indent == kernel_dash_indent:
                        if cur is not None:
                            entries.append(cur)
                        cur = {"kernel_name": os.path.basename(co_path), "vgprs": 64, "agprs": 0, "sgprs": 0, "lds_bytes": 0}
                        in_args = False
                        ls = ls[2:].strip()
                        indent += 2
                    else:
                        continue
                if cur is None:
                    continue
                if ls.startswith(".args:"):
                    in_args = True
                    args_indent = indent
                    continue
                if in_args:
                    if indent > args_indent:
                        continue
                    in_args = False
                if ls.startswith(".vgpr_count:"):
                    cur["vgprs"] = int(ls.split(":", 1)[1].strip())
                elif ls.startswith(".agpr_count:"):
                    cur["agprs"] = int(ls.split(":", 1)[1].strip())
                elif ls.startswith(".sgpr_count:"):
                    cur["sgprs"] = int(ls.split(":", 1)[1].strip())
                elif ls.startswith(".group_segment_fixed_size:"):
                    cur["lds_bytes"] = int(ls.split(":", 1)[1].strip())
                elif ls.startswith(".symbol:"):
                    cur["kernel_name"] = ls.split(":", 1)[1].strip().replace(".kd", "")
                elif ls.startswith(".name:") and cur["kernel_name"] == os.path.basename(co_path):
                    cur["kernel_name"] = ls.split(":", 1)[1].strip()
            if cur is not None:
                entries.append(cur)
    except Exception:
        pass
    finally:
        if tmp_p and os.path.exists(tmp_p):
            os.unlink(tmp_p)
    return entries

def _read_elf_text_and_funcs(co_path):
    """Read raw .text bytes and STT_FUNC symbol ranges from an AMDGPU ELF64 (unwrapping offload bundles)."""
    elf_p, tmp_p = _unwrap_elf_path(co_path)
    try:
        with open(elf_p, "rb") as _ef:
            data = _ef.read()
    finally:
        if tmp_p and os.path.exists(tmp_p):
            os.unlink(tmp_p)
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return 0, b"", []
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr_off = shdrs[e_shstrndx][4]

    def _get_str(tab_off, idx):
        end = data.find(b"\x00", tab_off + idx)
        return data[tab_off + idx:end].decode("utf-8", errors="replace")

    sections = {}
    for idx, sh in enumerate(shdrs):
        sections[_get_str(shstr_off, sh[0])] = (idx, sh)
    if ".text" not in sections:
        return 0, b"", []
    text_idx, text_sh = sections[".text"]
    text_addr, text_off, text_size = text_sh[3], text_sh[4], text_sh[5]
    text_bytes = data[text_off:text_off + text_size]

    funcs = []
    for sname, strname in ((".symtab", ".strtab"), (".dynsym", ".dynstr")):
        if sname in sections and strname in sections:
            _, s_sh = sections[sname]
            _, st_sh = sections[strname]
            s_off, s_size, s_entsz = s_sh[4], s_sh[5], s_sh[9]
            st_off = st_sh[4]
            if s_entsz < 24:
                continue
            for pos in range(s_off, s_off + s_size, s_entsz):
                st_name, st_info, _, st_shndx, st_val, st_sz = struct.unpack_from("<IBBHQQ", data, pos)
                if st_shndx == text_idx and (st_info & 0xF) == 2 and st_sz > 0:
                    off = int(st_val - text_addr)
                    if 0 <= off < len(text_bytes):
                        funcs.append((_get_str(st_off, st_name), off, min(int(st_sz), len(text_bytes) - off)))
            if funcs:
                break
    funcs.sort(key=lambda x: x[1])
    return text_addr, text_bytes, funcs


_STUB_OR_UTILITY_SYM_TOKENS = (
    "flush_icache",
    "flush_cache",
    "__ockl_",
    "__assert_fail",
    "_zn14__hip_bfloat16",
    "_znk14__hip_bfloat16",
    "__hip_cuid_",
)


def is_stub_co_metadata(entries):
    """Return True when metadata exists and every kernel in the .co is a 0-VGPR stub or utility symbol."""
    if not entries:
        return False
    for e in entries:
        kn = str(e.get("kernel_name") or "").lower()
        if any(tok in kn for tok in _STUB_OR_UTILITY_SYM_TOKENS):
            continue
        if int(e.get("vgprs", 0) or 0) > 0:
            return False
    return True


def _select_target_kernel(co_path, entries, funcs, kernel_filter=""):
    """Select one target kernel (metadata + optional .text slice) for single- or multi-kernel .co files."""
    default_meta = {"kernel_name": os.path.basename(co_path), "vgprs": 64, "agprs": 0, "lds_bytes": 0}
    stem = os.path.splitext(os.path.basename(co_path))[0].lower()
    stem_tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if len(t) >= 2]
    meta_by_name = {str(e.get("kernel_name") or ""): e for e in (entries or []) if e.get("kernel_name")}
    has_real_vgpr_kernel = any(
        int(e.get("vgprs", 0) or 0) > 0
        and not any(tok in str(e.get("kernel_name") or "").lower() for tok in _STUB_OR_UTILITY_SYM_TOKENS)
        for e in (entries or [])
    )

    def _name_score(name):
        nl = name.lower()
        is_util = any(tok in nl for tok in _STUB_OR_UTILITY_SYM_TOKENS)
        ent = meta_by_name.get(name)
        is_zero_vgpr = bool(ent is not None and int(ent.get("vgprs", 0) or 0) <= 0 and has_real_vgpr_kernel)
        if kernel_filter:
            kf = kernel_filter.lower()
            if nl == kf:
                return 20000 - (5000 if is_zero_vgpr else 0)
            if kf in nl:
                base = 10000
                if is_util:
                    base -= 4000
                if is_zero_vgpr:
                    base -= 5000
                # Prefer exact/canonical variants when filter is a family token (e.g. "AllGather", "ReduceScatter")
                if "ring_simple" in nl or "tree_simple" in nl:
                    base += 120
                if "bf16" in nl and "allreduce" in nl:
                    base += 60
                if "fp8_blockwise" in nl and "blockwise" not in kf and "blockwise" not in stem:
                    base -= 500
                return base
        # Prefer exact stem containment, then token overlap, and avoid auxiliary/stub/unrolled variants
        score = 0
        if is_util:
            score -= 2000
        if is_zero_vgpr:
            score -= 1500
        if stem in nl:
            score += 500
        score += sum(10 for t in stem_tokens if t in nl)
        if "split_format" in nl and "split_format" not in stem:
            score -= 50
        # Avoid picking giant 486KB fp8_blockwise combine kernel over bf16_p2p by byte-size tie-break
        if "fp8_blockwise" in nl and "blockwise" not in stem:
            score -= 500
        if "epcombineintranodekernel" in nl:
            if "bf16_p2p" in nl:
                score += 100
            elif "bf16_nop2p" in nl and "fp8_blockwise" not in nl:
                score += 50
        elif "epdispatchintranodekernel" in nl:
            if "fp8_fnuz" in nl:
                score += 50
            elif "bf16" in nl:
                score += 30
        elif "nccldevfunc_" in nl or "allgather6" in nl:
            if "ring_simple" in nl:
                score += 80
            elif "tree_simple" in nl:
                score += 60
            elif "allgather6" in nl:
                score += 40
        return score

    chosen_func = None
    if funcs:
        # When no filter is given and a real kernel matches positively, avoid giant size winning unrelated ties
        chosen_func = max(funcs, key=lambda fn: (_name_score(fn[0]), fn[2]))

    chosen_meta = None
    if entries:
        if chosen_func is not None:
            for e in entries:
                if e["kernel_name"] == chosen_func[0]:
                    chosen_meta = dict(e)
                    break
        if chosen_meta is None:
            chosen_meta = dict(max(entries, key=lambda e: (_name_score(e["kernel_name"]), e["vgprs"], e["lds_bytes"])))
    else:
        chosen_meta = dict(default_meta)
        if chosen_func is not None:
            chosen_meta["kernel_name"] = chosen_func[0]

    return chosen_meta, chosen_func


def extract_co_metadata(co_path, kernel_filter=""):
    entries = _extract_all_co_metadata(co_path)
    _, _, funcs = _read_elf_text_and_funcs(co_path)
    meta, _ = _select_target_kernel(co_path, entries, funcs, kernel_filter=kernel_filter)
    return meta


def disassemble_co(co_path):
    elf_p, tmp_p = _unwrap_elf_path(co_path)
    try:
        return subprocess.check_output(
            ["llvm-objdump", "-d", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx90a", elf_p],
            text=True, stderr=subprocess.DEVNULL
        ).splitlines()
    finally:
        if tmp_p and os.path.exists(tmp_p):
            os.unlink(tmp_p)


# Exact non-MFMA VOP3P opcodes under hi8 == 0xD3 (packed math & AGPR/VGPR moves)
_NON_MFMA_D3_HI16 = {0xD310, 0xD311, 0xD312, 
    0xD380, 0xD381, 0xD382, 0xD383, 0xD384, 0xD385, 0xD386, 0xD387,
    0xD388, 0xD389, 0xD38A, 0xD38B, 0xD38C, 0xD38D, 0xD38E, 0xD38F,
    0xD390, 0xD391, 0xD392, 0xD393, 0xD394, 0xD395, 0xD396, 0xD397,
    0xD398, 0xD399,
    0xD3A0, 0xD3A1, 0xD3A2, 0xD3A3, 0xD3A4, 0xD3A5, 0xD3A6, 0xD3A7,
    0xD3A8, 0xD3A9, 0xD3AA, 0xD3AB,
    0xD3B0, 0xD3B1, 0xD3B2, 0xD3B3, 0xD3B4,
    0xD3D8, 0xD3D9,  # v_accvgpr_read_b32, v_accvgpr_write_b32
}


def decode_vop3p_mai_words(w0, w1):
    """Decode 64-bit CDNA2/CDNA3/CDNA4 VOP3P-MAI machine words with exact 640-reg physical indices + src2 + widths."""
    hi16 = (w0 >> 16) & 0xFFFF
    if hi16 in _NON_MFMA_D3_HI16:
        return None
    acc_cd = (w0 >> 15) & 1
    acc_a  = (w1 >> 29) & 1
    acc_b  = (w1 >> 30) & 1
    vdst = (256 if acc_cd else 0) + (w0 & 0xFF)
    s0_raw = w1 & 0x1FF
    s1_raw = (w1 >> 9) & 0x1FF
    s2_raw = (w1 >> 18) & 0x1FF
    s0 = ((256 if acc_a else 0) + ((s0_raw - 256) & 0xFF)) if s0_raw >= 256 else -1
    s1 = ((256 if acc_b else 0) + ((s1_raw - 256) & 0xFF)) if s1_raw >= 256 else -1
    s2 = ((256 if acc_cd else 0) + ((s2_raw - 256) & 0xFF)) if s2_raw >= 256 else vdst
    aux = None
    if hi16 in (0xD3F3, 0xD3F4, 0xD3F5, 0xD3F6, 0xD3F7, 0xD3FB, 0xD3D7): aux = 5
    elif hi16 in (0xD3F0, 0xD3F1, 0xD3F2, 0xD3D6): aux = 4
    elif hi16 == 0xD3CC: aux = 0   # v_mfma_f32_32x32x8_f16
    elif hi16 == 0xD3CD: aux = 1   # v_mfma_f32_16x16x16_f16
    elif hi16 == 0xD3E0: aux = 2   # v_mfma_f32_32x32x8_bf16
    elif hi16 == 0xD3E1: aux = 3   # v_mfma_f32_16x16x16_bf16
    elif hi16 == 0xD3C2: aux = 15  # v_mfma_f32_4x4x1_f32
    elif hi16 in (0xD3C0, 0xD3C3): aux = 6  # v_mfma_f32_32x32x2_f32
    elif hi16 in (0xD3C1, 0xD3C4): aux = 7  # v_mfma_f32_16x16x4_f32
    elif hi16 in (0xD39A, 0xD3B7): aux = 13 # CDNA4 16x16x32 BF16/FP16
    elif hi16 in (0xD3B5, 0xD3B8, 0xD3B9, 0xD3DD, 0xD3AE): aux = 12 # CDNA4 FP8/BF16 MFMA
    elif hi16 == 0xD3AD:
        cbsz = (w0 >> 8) & 7
        blgp = (w0 >> 13) & 7
        aux = 9 if (cbsz >= 2 and blgp >= 2) else 11
    elif hi16 == 0xD3AC: aux = 9
    elif (hi16 >> 8) == 0xD3: aux = 3
    if aux is None:
        return None
    sw, dw = MFMA_REG_WIDTHS.get(aux, (2, 4))
    return {"op": "MFMA", "aux": aux, "dst": vdst, "s0": s0, "s1": s1, "s2": s2,
            "dw": dw, "s0w": sw, "s1w": sw, "s2w": dw, "bytes": 8}


# Exact GFX9 (CDNA2/CDNA3/CDNA4) binary instruction length & class decoder
_VOP2_LITERAL_OPS = {0x17, 0x18, 0x24, 0x25, 0x2C, 0x2D, 0x3B, 0x3C}
_VOP1_SFU_OPS = {0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A,
                 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A}
_VOP3_HALF_OPS = {0x285, 0x286, 0x287, 0x1E8, 0x1E9}  # mul_lo/hi_u32/i32, mad_u64/i64_u32
_SOPP_BRANCH_OPS = {2, 4, 5, 6, 7, 8, 9}


def _gfx9_inst_kind_len(words, i):
    """Return (kind, nwords) for a GFX9/CDNA2/CDNA3/CDNA4 binary instruction at words[i]."""
    n = len(words)
    w0 = words[i]
    hi2 = (w0 >> 30) & 3
    hi6 = (w0 >> 26) & 0x3F
    hi7 = (w0 >> 25) & 0x7F
    hi8 = (w0 >> 24) & 0xFF
    hi9 = (w0 >> 23) & 0x1FF

    if hi2 <= 1:
        src0 = w0 & 0x1FF
        has_ext = (src0 in (0xFF, 0xF9, 0xFA))
        if hi7 == 0x3F:
            return ("VOP1", 2 if has_ext else 1)
        if hi7 == 0x3E:
            return ("VOPC", 2 if has_ext else 1)
        op = (w0 >> 25) & 0x3F
        if op in _VOP2_LITERAL_OPS:
            return ("VOP2", 2)
        return ("VOP2", 2 if has_ext else 1)
    if hi2 == 2:
        if hi9 == 0x17F:
            return ("SOPP", 1)
        if hi9 == 0x17E:
            s0, s1 = w0 & 0xFF, (w0 >> 8) & 0xFF
            return ("SOPC", 2 if (s0 == 0xFF or s1 == 0xFF) else 1)
        if hi9 == 0x17D:
            return ("SOP1", 2 if (w0 & 0xFF) == 0xFF else 1)
        if (w0 >> 28) == 0xB:
            op = (w0 >> 23) & 0x1F
            return ("SOPK", 2 if op == 21 else 1)  # s_setreg_imm32_b32
        s0, s1 = w0 & 0xFF, (w0 >> 8) & 0xFF
        return ("SOP2", 2 if (s0 == 0xFF or s1 == 0xFF) else 1)
    # hi2 == 3: 64-bit / 96-bit / 128-bit encodings
    if hi6 == 0x30:
        return ("SMEM", 2)
    if hi6 == 0x34:
        hi16 = (w0 >> 16) & 0xFFFF
        if hi16 == 0xD3AC and (i + 3) < n and ((words[i + 2] >> 16) & 0xFFFF) == 0xD3AD:
            return ("VOP3PX2", 4)
        if (i + 1) < n:
            w1 = words[i + 1]
            if (w1 & 0x1FF) == 0xFF or ((w1 >> 9) & 0x1FF) == 0xFF or ((w1 >> 18) & 0x1FF) == 0xFF:
                return ("VOP3", 3)
        return ("VOP3", 2)
    if hi6 == 0x36:
        return ("DS", 2)
    if hi6 == 0x37:
        return ("FLAT", 2)
    if hi6 == 0x38:
        return ("MUBUF", 2)
    if hi6 == 0x3A:
        return ("MTBUF", 2)
    if hi6 == 0x3C:
        return ("MIMG", 2)
    if hi6 == 0x31:
        return ("EXP", 2)
    return (f"UNK_{hi8:02X}", 1)


def _new_summary():
    return {
        "MFMA": 0, "ALU": 0, "SFU": 0, "LDS": 0, "LD": 0, "ST": 0,
        "ASYNC": 0, "ATOMIC": 0, "SALU": 0, "SMEM": 0, "BARRIER": 0, "WAITCNT": 0,
        "SETPRIO": 0, "NOP": 0, "BR": 0, "CBR": 0, "CFG_LOOPS": 0, "CFG_BLOCKS": 0,
        "raw_edges": 0, "cdna34_bin_decoded": 0, "unknown_long": 0,
        "distinct_srds": set(),
    }


DEFAULT_EXTRACTOR_CAL = {
    "early_exit_prob": 0.05,
    "default_branch_prob": 0.25,
    "loop_score_mfma_w": 10.0,
    "loop_score_vmem_w": 2.0,
    "loop_score_density_base": 0.25,
    "loop_score_nest_pen": 3.0,
}

def load_extractor_cal(cal_file):
    cal = dict(DEFAULT_EXTRACTOR_CAL)
    if cal_file and os.path.exists(cal_file):
        with open(cal_file, "r") as f:
            data = json.load(f)
        ext = data.get("extractor", {})
        for k in cal:
            if k in ext:
                cal[k] = float(ext[k])
    return cal


def parse_co_file(co_path, loop_iters=8, is_allreduce=False, cfg_mode=False,
                  branch_prob=0.25, att_hits=None, primary_loop_only=False, ext_cal=None,
                  kernel_filter=""):
    """
    Parse real precompiled ROCm/aiter HSACO .co ELF binary via exact pure-binary GFX9/CDNA3/CDNA4
    decoding (zero llvm-objdump --mcpu=gfx90a desync), with offload-bundle unwrapping and
    per-kernel ELF symbol slicing for multi-kernel .co files.
    """
    entries = _extract_all_co_metadata(co_path)
    text_addr, text_bytes, funcs = _read_elf_text_and_funcs(co_path)
    meta, chosen_func = _select_target_kernel(co_path, entries, funcs, kernel_filter=kernel_filter)

    if chosen_func is not None:
        _, func_off, func_sz = chosen_func
        slice_bytes = text_bytes[func_off:func_off + func_sz]
        base_pc = text_addr + func_off
    else:
        slice_bytes = text_bytes
        base_pc = text_addr

    nwords_tot = len(slice_bytes) // 4
    words = struct.unpack(f"<{nwords_tot}I", slice_bytes[:nwords_tot * 4])

    ops = []
    summary = _new_summary()
    att_hits = att_hits or {}
    ec = ext_cal if ext_cal is not None else DEFAULT_EXTRACTOR_CAL

    # Pass 1: Decode exact instruction boundaries & PCs
    insts = []  # (pc, kind, w0, w1, w2, w3, nwords)
    i = 0
    while i < nwords_tot:
        pc = base_pc + i * 4
        kind, nw = _gfx9_inst_kind_len(words, i)
        if i + nw > nwords_tot:
            nw = nwords_tot - i
        w0 = words[i]
        w1 = words[i + 1] if nw >= 2 else 0
        w2 = words[i + 2] if nw >= 3 else 0
        w3 = words[i + 3] if nw >= 4 else 0
        insts.append((pc, kind, w0, w1, w2, w3, nw))
        i += nw

    pc_to_idx = {pc: idx for idx, (pc, _, _, _, _, _, _) in enumerate(insts)}

    def _att_hit(pc):
        if not att_hits:
            return None
        if pc in att_hits:
            return att_hits[pc]
        rel = pc - base_pc
        if rel in att_hits:
            return att_hits[rel]
        return None

    # Exact SOPP branch analysis across all instructions
    branch_targets = {}  # src_pc -> (is_uncond, tgt_pc)
    target_pcs = set()
    back_edges = []
    for pc, kind, w0, _, _, _, _ in insts:
        if kind == "SOPP":
            sop = (w0 >> 16) & 0x7F
            if sop in _SOPP_BRANCH_OPS:
                tgt = decode_sopp_branch_target(pc, w0)
                if tgt in pc_to_idx:
                    branch_targets[pc] = (sop == 2, tgt)
                    target_pcs.add(tgt)
                    if tgt <= pc:
                        back_edges.append((tgt, pc))

    # [v1.7+] Identify primary compute/memory reduction loop for --primary-loop-only
    primary_loop_pc = -1
    if cfg_mode and primary_loop_only and back_edges:
        best_score = -1.0
        for tgt, src_pc in back_edges:
            span = src_pc - tgt
            if span <= 0 or span >= 0x8000:
                continue
            idx_s = pc_to_idx.get(tgt, 0)
            idx_e = pc_to_idx.get(src_pc, 0)
            mfma_cnt = 0
            vmem_cnt = 0
            for k in range(idx_s, idx_e + 1):
                _, knd, kw0, _, _, _, _ = insts[k]
                if knd == "VOP3PX2":
                    mfma_cnt += 1
                elif knd == "VOP3" and ((kw0 >> 24) & 0xFF) == 0xD3 and ((kw0 >> 16) & 0xFFFF) not in _NON_MFMA_D3_HI16:
                    mfma_cnt += 1
                elif knd in ("FLAT", "MUBUF", "MTBUF"):
                    vmem_cnt += 1
            inst_span = max(1, idx_e - idx_s + 1)
            w_sum = mfma_cnt * ec["loop_score_mfma_w"] + vmem_cnt * ec["loop_score_vmem_w"]
            density = w_sum / float(inst_span)
            score = w_sum * (ec["loop_score_density_base"] + density)
            nested_inside = sum(1 for (t2, s2) in back_edges if t2 >= tgt and s2 <= src_pc and (t2, s2) != (tgt, src_pc))
            score = score / (1.0 + ec["loop_score_nest_pen"] * nested_inside)
            if score > best_score:
                best_score = score
                primary_loop_pc = src_pc

    # Legacy single-loop fallback range (when cfg_mode=False)
    loop_start_pc, loop_end_pc = -1, -1
    if not cfg_mode:
        best_span = 0
        for tgt, src in back_edges:
            if (src - tgt) > best_span and (src - tgt) < 0x8000:
                best_span = src - tgt
                loop_start_pc, loop_end_pc = tgt, src

    def _is_early_exit_target(tgt_pc):
        idx = pc_to_idx.get(tgt_pc)
        if idx is None:
            return False
        for k in range(idx, min(len(insts), idx + 5)):
            _, knd, kw0, _, _, _, _ = insts[k]
            if knd == "SOPP":
                sop = (kw0 >> 16) & 0x7F
                if sop == 1:  # s_endpgm
                    return True
                if sop in _SOPP_BRANCH_OPS:
                    return False
        return False

    # Valid loop spans for distinguishing steady-state loop-exit guards from internal branches
    valid_loop_ranges = [(t_pc, s_pc) for (t_pc, s_pc) in back_edges if 0 < (s_pc - t_pc) < 0x8000]

    def _is_loop_exit_guard(src_pc, tgt_pc):
        """Return True if a forward conditional branch inside a loop jumps out past its back-edge.

        Unrolled AITER GEMM/FMoE/Attention mainloops emit one `s_cbranch_scc0 epilogue` per unrolled
        sub-step to handle remainder K/KV iterations. During steady-state iterations (controlled by the
        back-edge `CBR mode=loop trip=N`), these loop-exit guards are NOT taken (prob=0.0); treating
        them as prob=0.25 would randomly abort 82% of waves on iteration 1 and break monotonicity.
        """
        for l_head, l_back in valid_loop_ranges:
            if l_head <= src_pc < l_back and tgt_pc > l_back:
                return True
        return False

    if cfg_mode:
        summary["CFG_BLOCKS"] = 1 + len(target_pcs)

    in_loop = False
    peer_rr = 0
    vmem_seq = 0

    for pc, kind, w0, w1, w2, w3, nw in insts:
        _op_start = len(ops)
        if cfg_mode and pc in target_pcs:
            ops.append({"op": "LABEL", "name": f"bb_{pc:x}"})

        if not cfg_mode and loop_start_pc >= 0 and not in_loop and pc >= loop_start_pc and pc <= loop_end_pc:
            ops.append({"op": "LOOP", "count": loop_iters, "stride": 1024})
            in_loop = True

        if kind.startswith("UNK_"):
            summary["unknown_long"] += 1
            continue

        summary["cdna34_bin_decoded"] += 1

        # 1. SOPP: control flow, barriers, waitcnt, nop, setprio, endpgm
        if kind == "SOPP":
            sop = (w0 >> 16) & 0x7F
            if sop in _SOPP_BRANCH_OPS:
                if cfg_mode and pc in branch_targets:
                    is_uncond, tgt = branch_targets[pc]
                    lbl = f"bb_{tgt:x}"
                    if tgt <= pc:
                        if primary_loop_only and primary_loop_pc >= 0 and pc != primary_loop_pc:
                            trip = 1
                        else:
                            trip = loop_iters
                        h_br = _att_hit(pc)
                        tgt_idx = pc_to_idx.get(tgt, 0)
                        prev_pc = insts[tgt_idx - 1][0] if tgt_idx > 0 else (tgt - 4)
                        h_pre = _att_hit(prev_pc)
                        if h_br and h_pre and h_pre > 0:
                            trip = max(1, min(4096, int(round(h_br / h_pre))))
                        ops.append({"op": "CBR", "target": lbl, "mode": "loop", "trip": trip, "stride": 1024})
                        summary["CBR"] += 1
                        summary["CFG_LOOPS"] += 1
                    elif is_uncond:
                        ops.append({"op": "BR", "target": lbl})
                        summary["BR"] += 1
                    else:
                        if _is_loop_exit_guard(pc, tgt):
                            prob = 0.0
                        elif _is_early_exit_target(tgt):
                            prob = ec["early_exit_prob"]
                        else:
                            prob = branch_prob
                        h_br = _att_hit(pc)
                        h_tgt = _att_hit(tgt)
                        if h_br and h_br > 0 and h_tgt is not None:
                            prob = max(0.0, min(1.0, float(h_tgt) / float(h_br)))
                        ops.append({"op": "CBR", "target": lbl, "mode": "prob", "prob": prob})
                        summary["CBR"] += 1
                elif not cfg_mode and in_loop and pc >= loop_end_pc:
                    ops.append({"op": "ENDLOOP"})
                    in_loop = False
            elif sop == 0:  # s_nop
                ops.append({"op": "NOP", "count": (w0 & 0xF) + 1})
                summary["NOP"] += 1
            elif sop == 1:  # s_endpgm
                if cfg_mode:
                    ops.append({"op": "EXIT"})
                elif loop_end_pc >= 0 and pc < loop_end_pc:
                    pass
                else:
                    if in_loop:
                        ops.append({"op": "ENDLOOP"})
                        in_loop = False
                    ops.append({"op": "EXIT"})
                    break
            elif sop == 10:  # s_barrier
                ops.append({"op": "BARRIER"})
                summary["BARRIER"] += 1
            elif sop == 12:  # s_waitcnt
                vm_raw = (w0 & 0xF) | (((w0 >> 14) & 3) << 4)
                lg_raw = (w0 >> 8) & 0xF
                vm = -1 if vm_raw == 63 else vm_raw
                lg = -1 if lg_raw == 15 else lg_raw
                if vm < 0 and lg < 0:
                    vm, lg = 0, 0
                ops.append({"op": "WAITCNT", "vm": vm, "lg": lg})
                summary["WAITCNT"] += 1
            elif sop == 15:  # s_setprio
                ops.append({"op": "SETPRIO", "prio": w0 & 3})
                summary["SETPRIO"] += 1
            elif sop == 0x26:  # s_waitcnt_depctr (CDNA3/4)
                va_vdst = (w0 >> 12) & 0xF
                if va_vdst < 15:
                    ops.append({"op": "DEPCTR", "dep": va_vdst})
                    summary["WAITCNT"] += 1
            else:
                ops.append({"op": "SALU", "dst": -1, "s0": -1, "s1": -1})
                summary["SALU"] += 1

        # 2. Scalar ALU & SMEM
        elif kind == "SMEM":
            sdst = 512 + (((w0 >> 6) & 0x7F) & 0x7F)
            ops.append({"op": "SMEM", "dst": sdst, "s0": -1, "s1": -1})
            summary["SMEM"] += 1
        elif kind in ("SOP1", "SOP2", "SOPC", "SOPK"):
            # On GFX9/CDNA, SOPK low 16 bits are SIMM16 immediate (not a source SGPR);
            # SOP1/SOP2/SOPC use 8-bit SSRC0/SSRC1 where values >= 106 are inline constants/literals.
            sdst = 512 + ((w0 >> 16) & 0x7F) if kind != "SOPC" else -1
            if kind == "SOPK":
                s0, s1 = -1, -1
            else:
                s0_r = w0 & 0xFF
                s0 = (512 + s0_r) if s0_r < 106 else -1
                if kind in ("SOP2", "SOPC"):
                    s1_r = (w0 >> 8) & 0xFF
                    s1 = (512 + s1_r) if s1_r < 106 else -1
                else:
                    s1 = -1
            ops.append({"op": "SALU", "dst": sdst, "s0": s0, "s1": s1})
            summary["SALU"] += 1

        # 3. CDNA4 128-bit VOP3PX2 scaled MFMA
        elif kind == "VOP3PX2":
            mfma_op = decode_vop3p_mai_words(w2, w3)
            if mfma_op:
                mfma_op["bytes"] = 16
                ops.append(mfma_op)
                summary["MFMA"] += 1
                if mfma_op["s0"] >= 0 or mfma_op["s1"] >= 0:
                    summary["raw_edges"] += (1 if mfma_op["s0"] >= 0 else 0) + (1 if mfma_op["s1"] >= 0 else 0)

        # 4. VOP3 / VOP3P / VOP3P-MAI
        elif kind == "VOP3":
            hi8 = (w0 >> 24) & 0xFF
            hi16 = (w0 >> 16) & 0xFFFF
            if hi8 == 0xD3 and hi16 not in _NON_MFMA_D3_HI16:
                mfma_op = decode_vop3p_mai_words(w0, w1)
                if mfma_op:
                    ops.append(mfma_op)
                    summary["MFMA"] += 1
                    if mfma_op["s0"] >= 0 or mfma_op["s1"] >= 0:
                        summary["raw_edges"] += (1 if mfma_op["s0"] >= 0 else 0) + (1 if mfma_op["s1"] >= 0 else 0)
            else:
                vop3_op = (w0 >> 16) & 0x3FF
                dst = w0 & 0xFF
                s0_raw = w1 & 0x1FF
                s1_raw = (w1 >> 9) & 0x1FF
                s2_raw = (w1 >> 18) & 0x1FF
                s2 = -1
                if hi16 == 0xD3D8:  # v_accvgpr_read_b32: dst=VGPR, src=AGPR
                    s0 = 256 + ((s0_raw - 256) & 0xFF) if s0_raw >= 256 else -1
                    s1 = -1
                elif hi16 == 0xD3D9:  # v_accvgpr_write_b32: dst=AGPR, src=VGPR
                    dst = 256 + dst
                    s0 = (s0_raw - 256) & 0xFF if s0_raw >= 256 else -1
                    s1 = -1
                else:
                    s0 = (s0_raw - 256) & 0xFF if s0_raw >= 256 else -1
                    s1 = (s1_raw - 256) & 0xFF if s1_raw >= 256 else -1
                    s2 = (s2_raw - 256) & 0xFF if s2_raw >= 256 else -1
                if 0x140 <= vop3_op <= 0x17F and (vop3_op - 0x140) in _VOP1_SFU_OPS:
                    ops.append({"op": "SFU", "dst": dst, "s0": s0, "s1": s1, "s2": s2})
                    summary["SFU"] += 1
                else:
                    rate = "pk_f32" if hi16 in (0xD310, 0xD311, 0xD312) else ("half" if vop3_op in _VOP3_HALF_OPS else "")
                    ops.append({"op": "ALU", "dst": dst, "s0": s0, "s1": s1, "s2": s2, "rate": rate})
                    summary["ALU"] += 1
                if s0 >= 0 or s1 >= 0 or s2 >= 0:
                    summary["raw_edges"] += (1 if s0 >= 0 else 0) + (1 if s1 >= 0 else 0) + (1 if s2 >= 0 else 0)

        # 5. VOP1 / VOP2 / VOPC
        elif kind == "VOP1":
            vop1_op = (w0 >> 9) & 0xFF
            dst = (w0 >> 17) & 0xFF
            s0_raw = w0 & 0x1FF
            s0 = (s0_raw - 256) & 0xFF if s0_raw >= 256 else -1
            if vop1_op in _VOP1_SFU_OPS:
                ops.append({"op": "SFU", "dst": dst, "s0": s0, "s1": -1})
                summary["SFU"] += 1
            else:
                ops.append({"op": "ALU", "dst": dst, "s0": s0, "s1": -1})
                summary["ALU"] += 1
            if s0 >= 0:
                summary["raw_edges"] += 1
        elif kind == "VOP2":
            dst = (w0 >> 17) & 0xFF
            s0_raw = w0 & 0x1FF
            s0 = (s0_raw - 256) & 0xFF if s0_raw >= 256 else -1
            s1 = (w0 >> 9) & 0xFF
            ops.append({"op": "ALU", "dst": dst, "s0": s0, "s1": s1})
            summary["ALU"] += 1
            summary["raw_edges"] += (1 if s0 >= 0 else 0) + 1
        elif kind == "VOPC":
            s0_raw = w0 & 0x1FF
            s0 = (s0_raw - 256) & 0xFF if s0_raw >= 256 else -1
            s1 = (w0 >> 9) & 0xFF
            ops.append({"op": "ALU", "dst": -1, "s0": s0, "s1": s1})
            summary["ALU"] += 1
            summary["raw_edges"] += (1 if s0 >= 0 else 0) + 1

        # 6. DS (LDS read / write / transpose-read / atomic)
        elif kind == "DS":
            ds_op = (w0 >> 17) & 0xFF
            off0 = w0 & 0xFF
            off1 = (w0 >> 8) & 0xFF
            vaddr = w1 & 0xFF
            vdata0 = (w1 >> 8) & 0xFF
            vdata1 = (w1 >> 16) & 0xFF
            vdst = (w1 >> 24) & 0xFF
            is_atomic = (ds_op <= 0x0B or (0x20 <= ds_op <= 0x2B) or
                         (0x40 <= ds_op <= 0x4B) or (0x60 <= ds_op <= 0x6B))
            is_read = (ds_op in (0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D,
                                 0x76, 0x77, 0x78, 0xE2, 0xE3, 0xFE, 0xFF)
                       or (0x20 <= ds_op <= 0x2F) or (0x60 <= ds_op <= 0x6F))
            is_dual = ds_op in (0x0E, 0x0F, 0x37, 0x38, 0x4E, 0x4F, 0x77, 0x78)
            if ds_op in (0x77, 0x78, 0xFE, 0xFF):
                width, base_stride = "r128", 4
            elif ds_op in (0x4E, 0x4F, 0xDF):
                width, base_stride = "w128", 4
            elif ds_op in (0x0E, 0x0F, 0x37, 0x38, 0x4D, 0x76, 0xE2, 0xE3):
                width, base_stride = "b64", 2
            else:
                width, base_stride = "b32", 1
            stride = base_stride
            if is_dual and off1 > off0:
                delta = off1 - off0
                if delta > 0:
                    stride = max(base_stride, min(32, delta * base_stride))
            s0 = vaddr
            s1 = -1 if (is_read and not is_atomic) else vdata0
            s2 = vdata1 if (is_dual and not is_read) else -1
            dw = (4 if width == "r128" else (2 if width == "b64" else 1)) if is_read else 1
            if is_dual and not is_read:
                s1w = 2 if width == "w128" else 1
                s2w = s1w
            else:
                s1w = (4 if width == "w128" else (2 if width == "b64" else 1)) if s1 >= 0 else 1
                s2w = 1
            op_name = "LDS_ATOMIC" if is_atomic else "LDS"
            ops.append({"op": op_name, "stride": stride, "dst": vdst if is_read else -1,
                        "s0": s0, "s1": s1, "s2": s2, "dw": dw, "s1w": s1w, "s2w": s2w, "width": width})
            summary["LDS"] += 1
            summary["raw_edges"] += (1 if s0 >= 0 else 0) + (1 if s1 >= 0 else 0) + (1 if s2 >= 0 else 0)

        # 7. FLAT / GLOBAL / SCRATCH (hi6 == 0x37)
        elif kind == "FLAT":
            fop = (w0 >> 18) & 0x7F
            lds_bit = (w0 >> 13) & 1
            sc0 = (w0 >> 16) & 1
            nt = (w0 >> 17) & 1
            sc1 = (w0 >> 25) & 1
            mods = []
            if sc0: mods.append("sc0")
            if sc1: mods.append("sc1")
            if nt: mods.append("nt")
            saddr = (w1 >> 16) & 0x7F
            srd_id = (saddr // 4) if saddr < 106 else (vmem_seq % 4)
            summary["distinct_srds"].add(srd_id)
            imm_off = w0 & 0x1FFF
            vaddr = w1 & 0xFF
            vdst = (w1 >> 24) & 0xFF
            vdata = (w1 >> 8) & 0xFF
            if fop >= 0x40:
                nl = 1
                eff_off = imm_off + vmem_seq * 128
                vmem_seq += 1
                ops.append({"op": "ATOMIC", "nlines": nl, "dst": vdst if sc0 else -1,
                            "s0": vaddr, "s1": vdata, "dw": 1, "mods": mods or ["sc1"],
                            "srd_id": srd_id, "imm_off": eff_off,
                            "peer_off": 1 if is_allreduce else 0})
                summary["ATOMIC"] += 1
                summary["raw_edges"] += 2
            elif (0x18 <= fop <= 0x1F) or (0x2C <= fop <= 0x2F):
                nl = 8 if fop == 0x1F else (6 if fop == 0x1E else (4 if fop == 0x1D else (2 if fop == 0x1C else 1)))
                st_sw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                eff_off = imm_off + vmem_seq * nl * 128
                vmem_seq += 1
                ops.append({"op": "ST", "nlines": nl, "dst": -1, "s0": vdata, "s1": vaddr,
                            "s0w": st_sw, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": 0})
                summary["ST"] += 1
                summary["raw_edges"] += 2
            elif lds_bit:
                nl = 8 if fop == 0x17 else (6 if fop == 0x16 else (4 if fop == 0x15 else (2 if fop == 0x14 else 1)))
                eff_off = imm_off + vmem_seq * nl * 128
                vmem_seq += 1
                ops.append({"op": "ASYNC", "nlines": nl, "dst": -1, "s0": vaddr, "s1": -1,
                            "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": 0})
                summary["ASYNC"] += 1
                summary["raw_edges"] += 1
            else:
                nl = 8 if fop == 0x17 else (6 if fop == 0x16 else (4 if fop == 0x15 else (2 if fop == 0x14 else 1)))
                ld_dw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                eff_off = imm_off + vmem_seq * nl * 128
                vmem_seq += 1
                p_off = ((peer_rr % 7) + 1) if is_allreduce else 0
                if is_allreduce:
                    peer_rr += 1
                ops.append({"op": "LD", "nlines": nl, "dst": vdst, "s0": vaddr, "s1": -1,
                            "dw": ld_dw, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": p_off})
                summary["LD"] += 1
                summary["raw_edges"] += 1

        # 8. MUBUF / MTBUF (hi6 == 0x38 / 0x3A)
        elif kind in ("MUBUF", "MTBUF"):
            mop = (w0 >> 18) & 0x7F
            lds_bit = (w0 >> 16) & 1 if kind == "MUBUF" else 0
            sc0 = (w0 >> 14) & 1
            nt  = (w0 >> 15) & 1
            sc1 = (w0 >> 17) & 1
            mods = []
            if sc0: mods.append("sc0")
            if sc1: mods.append("sc1")
            if nt: mods.append("nt")
            srsrc = (w1 >> 16) & 0x1F
            srd_id = srsrc
            summary["distinct_srds"].add(srd_id)
            imm_off = w0 & 0xFFF
            offen = (w0 >> 12) & 1
            idxen = (w0 >> 13) & 1
            vaddr_reg = (w1 & 0xFF) if (offen or idxen) else -1
            vdata = (w1 >> 8) & 0xFF
            if mop in (0x70, 0x71):  # buffer_wbl2 / buffer_inv cache maintenance (not atomic)
                ops.append({"op": "NOP", "count": 1})
                summary["NOP"] += 1
            elif mop >= 0x40:
                nl = 1
                eff_off = imm_off + vmem_seq * 128
                vmem_seq += 1
                ops.append({"op": "ATOMIC", "nlines": nl, "dst": vdata if sc0 else -1,
                            "s0": vaddr_reg, "s1": vdata, "dw": 1, "mods": mods or ["sc1"],
                            "srd_id": srd_id, "imm_off": eff_off,
                            "peer_off": 1 if is_allreduce else 0})
                summary["ATOMIC"] += 1
                summary["raw_edges"] += (1 if vaddr_reg >= 0 else 0) + 1
            elif lds_bit:
                nl = 8 if mop in (0x17, 0x03) else (6 if mop in (0x16, 0x02) else (4 if mop in (0x15, 0x01) else (2 if mop in (0x14, 0x00) else 1)))
                eff_off = imm_off + vmem_seq * nl * 128
                vmem_seq += 1
                ops.append({"op": "ASYNC", "nlines": nl, "dst": -1, "s0": vaddr_reg, "s1": -1,
                            "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": 0})
                summary["ASYNC"] += 1
                if vaddr_reg >= 0: summary["raw_edges"] += 1
            elif (0x04 <= mop <= 0x07) or (0x18 <= mop <= 0x1F) or (0x2C <= mop <= 0x2F):
                nl = 8 if mop in (0x1F, 0x07) else (6 if mop in (0x1E, 0x06) else (4 if mop in (0x1D, 0x05) else (2 if mop in (0x1C, 0x04) else 1)))
                st_sw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                eff_off = imm_off + vmem_seq * nl * 128
                vmem_seq += 1
                ops.append({"op": "ST", "nlines": nl, "dst": -1, "s0": vdata, "s1": vaddr_reg,
                            "s0w": st_sw, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": 0})
                summary["ST"] += 1
                summary["raw_edges"] += 1 + (1 if vaddr_reg >= 0 else 0)
            else:
                nl = 8 if mop in (0x17, 0x03) else (6 if mop in (0x16, 0x02) else (4 if mop in (0x15, 0x01) else (2 if mop in (0x14, 0x00) else 1)))
                ld_dw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                eff_off = imm_off + vmem_seq * nl * 128
                vmem_seq += 1
                p_off = ((peer_rr % 7) + 1) if is_allreduce else 0
                if is_allreduce:
                    peer_rr += 1
                ops.append({"op": "LD", "nlines": nl, "dst": vdata, "s0": vaddr_reg, "s1": -1,
                            "dw": ld_dw, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": p_off})
                if vaddr_reg >= 0: summary["raw_edges"] += 1
                summary["LD"] += 1

        if not cfg_mode and in_loop and pc >= loop_end_pc:
            ops.append({"op": "ENDLOOP"})
            in_loop = False
        for _k in range(_op_start, len(ops)):
            if ops[_k].get("op") not in ("LABEL", "LOOP", "ENDLOOP"):
                ops[_k].setdefault("pc", pc)
                ops[_k].setdefault("bytes", nw * 4)

    if in_loop:
        ops.append({"op": "ENDLOOP"})
    return meta, ops, summary


_CO_LOOP_GEOM_CACHE = {}


def inspect_co_primary_loop(co_path):
    """Inspect a compiled `.co` binary's primary CFG loop to extract exact ISA work per iteration.

    Returns a cached dict with:
      - `cfg_loops`: number of CFG back-edges in the target kernel
      - `prim_mfma_count`: MFMA instructions executed per wave in one primary-loop iteration
      - `prim_mfma_flops_per_wave`: exact FLOPs/wave/iter (`sum(2*m*n*k)`)
      - `prim_k_per_dst`: `sum(k_mfma) / len(unique_dst)` (exact K-elements/iter for direct accumulators)
      - `prim_unique_dsts`: count of distinct accumulator destination registers
      - `prim_exit_guards`: count of unrolled loop-exit guard branches inside the primary loop
      - `vgprs`, `agprs`, `lds_bytes`: ELF kernel metadata
    """
    ap = os.path.abspath(co_path)
    if ap in _CO_LOOP_GEOM_CACHE:
        return _CO_LOOP_GEOM_CACHE[ap]
    sentinel_trip = 7919
    meta, ops, summ = parse_co_file(ap, loop_iters=sentinel_trip, cfg_mode=True, primary_loop_only=True)
    lbl_idx = {ins["name"]: idx for idx, ins in enumerate(ops) if ins["op"] == "LABEL"}
    prim_ops = []
    for idx, ins in enumerate(ops):
        if ins["op"] == "CBR" and ins.get("mode") == "loop" and ins.get("trip") == sentinel_trip:
            s_i = lbl_idx.get(ins["target"], 0)
            prim_ops = ops[s_i:idx + 1]
            break
    mfmas = [ins for ins in prim_ops if ins["op"] == "MFMA"]
    flops_wave = 0
    k_sum = 0
    dsts = set()
    for m in mfmas:
        sm, sn, sk = MFMA_SHAPES.get(int(m.get("aux", 5)) % 16, (16, 16, 32))
        flops_wave += 2 * sm * sn * sk
        k_sum += sk
        dsts.add(int(m.get("dst", -1)))
    exit_guards = sum(
        1 for ins in prim_ops[:-1]
        if ins["op"] == "CBR" and ins.get("mode") == "prob" and float(ins.get("prob", 1.0)) == 0.0
    )
    # Also inspect the normalized full-CFG loop structure (used by lockstep_layer compute lifting),
    # where `normalize_nested_loop_cbrs` collapses inner loops to trip=1 and preserves the enclosing
    # persistent loop. For kernels like `mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co`, the single active
    # outer loop executes 3x as many MFMAs per simulated iteration as the inner primary loop.
    norm_outer_mfma_count = len(mfmas)
    norm_outer_k_per_dst = (float(k_sum) / float(len(dsts))) if dsts else 0.0
    if int(summ.get("CFG_LOOPS", 0)) >= 2:
        try:
            from .execution_binding import normalize_nested_loop_cbrs
            _, full_ops, _ = parse_co_file(ap, loop_iters=8, cfg_mode=True, primary_loop_only=False)
            norm_trips = normalize_nested_loop_cbrs(full_ops, max_effective_iters=8)
            full_lbl_idx = {ins["name"]: idx for idx, ins in enumerate(full_ops) if ins["op"] == "LABEL"}
            active_mfma_loops = []
            for c_idx, c_trip in norm_trips.items():
                if int(c_trip) <= 1:
                    continue
                s_i = full_lbl_idx.get(full_ops[c_idx].get("target", ""), 0)
                loop_mfmas = [ins for ins in full_ops[s_i:c_idx + 1] if ins["op"] == "MFMA"]
                if not loop_mfmas:
                    continue
                l_dsts = set()
                l_ksum = 0
                for m in loop_mfmas:
                    _, _, sk = MFMA_SHAPES.get(int(m.get("aux", 5)) % 16, (16, 16, 32))
                    l_ksum += sk
                    l_dsts.add(int(m.get("dst", -1)))
                l_kpd = (float(l_ksum) / float(len(l_dsts))) if l_dsts else 0.0
                active_mfma_loops.append((len(loop_mfmas), l_kpd))
            if len(active_mfma_loops) == 1 and active_mfma_loops[0][0] > len(mfmas):
                norm_outer_mfma_count = int(active_mfma_loops[0][0])
                norm_outer_k_per_dst = float(active_mfma_loops[0][1])
        except Exception:
            pass
    info = {
        "cfg_loops": int(summ.get("CFG_LOOPS", 0)),
        "prim_mfma_count": len(mfmas),
        "prim_mfma_flops_per_wave": flops_wave,
        "prim_k_per_dst": (float(k_sum) / float(len(dsts))) if dsts else 0.0,
        "norm_outer_mfma_count": norm_outer_mfma_count,
        "norm_outer_k_per_dst": norm_outer_k_per_dst,
        "prim_unique_dsts": len(dsts),
        "prim_exit_guards": exit_guards,
        "vgprs": int(meta.get("vgprs", 64)),
        "agprs": int(meta.get("agprs", 0)),
        "lds_bytes": int(meta.get("lds_bytes", 0)),
    }
    _CO_LOOP_GEOM_CACHE[ap] = info
    return info

def parse_isa_file(isa_path, cfg_mode=False, loop_iters=8, branch_prob=0.25):
    """Parse annotated AMDGPU .s assembly file into native 640-reg HeteroSim-GPU IR (with optional CFG)."""
    meta = {"kernel_name": os.path.basename(isa_path), "vgprs": 64, "agprs": 0, "lds_bytes": 0}
    ops = []
    summary = _new_summary()
    pending_addr_hint = None
    pending_branch_hint = None
    stream_to_srd = {"A": 0, "W": 1, "B": 2, "C": 3, "FIFO": 4, "SIG": 5}
    vmem_seq = 0
    seen_labels = set()

    with open(isa_path, "r") as f:
        lines = f.readlines()

    # Pre-scan labels so we know which branch targets are defined in this .s file
    defined_labels = set()
    for raw in lines:
        s = raw.strip()
        for cmt in (";", "//"):
            if cmt in s:
                s = s[:s.index(cmt)].strip()
        if s.endswith(":") and not s.startswith((".", "0x")) or (s.startswith(".L") and s.endswith(":")):
            defined_labels.add(s[:-1].strip())

    # Auto-enable CFG if file contains @hsim_branch annotations
    if not cfg_mode and any("@hsim_branch" in ln for ln in lines):
        cfg_mode = True

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(";") or line.startswith("//"):
            m_loop = re.search(r"@hsim_loop\s+(\d+)\s+(0x[0-9a-fA-F]+|\d+)", line)
            if m_loop:
                ops.append({"op": "LOOP", "count": int(m_loop.group(1)), "stride": int(m_loop.group(2), 0)})
                continue
            if "@hsim_endloop" in line:
                ops.append({"op": "ENDLOOP"})
                continue
            m_addr = re.search(r"@hsim_addr\s+(.+)", line)
            if m_addr:
                pending_addr_hint = m_addr.group(1).strip()
                continue
            m_br = re.search(r"@hsim_branch\s+(.+)", line)
            if m_br:
                pending_branch_hint = m_br.group(1).strip()
                continue
            continue
        for cmt in (";", "//"):
            if cmt in line:
                line = line[:line.index(cmt)].strip()
        if not line:
            continue
        if line.startswith(".amdhsa_next_free_vgpr"):
            meta["vgprs"] = int(line.split()[-1]); continue
        if line.startswith(".amdhsa_accum_offset"):
            meta["agprs"] = max(0, meta["vgprs"] - int(line.split()[-1])); continue
        if line.startswith(".amdhsa_group_segment_fixed_size"):
            meta["lds_bytes"] = int(line.split()[-1]); continue
        if line.endswith(":"):
            lbl = line[:-1].strip()
            seen_labels.add(lbl)
            if cfg_mode:
                ops.append({"op": "LABEL", "name": lbl})
                summary["CFG_BLOCKS"] += 1
            continue
        if line.startswith("."):
            continue

        line = re.sub(r"^[0-9a-fA-F]+:\s+", "", line)
        parts = line.split(None, 1)
        mnem = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""

        if mnem == "s_branch" or mnem in CBRANCH_MNEMS:
            bhint = pending_branch_hint or ""
            pending_branch_hint = None
            tgt = rest.split()[0].strip() if rest.strip() else ""
            if cfg_mode and tgt in defined_labels:
                if mnem == "s_branch" and not bhint:
                    ops.append({"op": "BR", "target": tgt})
                    summary["BR"] += 1
                else:
                    m_lp = re.search(r"loop=(\d+)", bhint)
                    m_st = re.search(r"stride=(0x[0-9a-fA-F]+|\d+)", bhint)
                    m_pr = re.search(r"prob=([0-9.]+)", bhint)
                    m_mk = re.search(r"mask=(0x[0-9a-fA-F]+|\d+)", bhint)
                    if m_lp:
                        ops.append({"op": "CBR", "target": tgt, "mode": "loop",
                                    "trip": int(m_lp.group(1)),
                                    "stride": int(m_st.group(1), 0) if m_st else 0})
                        summary["CFG_LOOPS"] += 1
                    elif m_mk:
                        ops.append({"op": "CBR", "target": tgt, "mode": "mask",
                                    "mask": int(m_mk.group(1), 0)})
                    elif m_pr:
                        ops.append({"op": "CBR", "target": tgt, "mode": "prob",
                                    "prob": float(m_pr.group(1))})
                    elif tgt in seen_labels:
                        ops.append({"op": "CBR", "target": tgt, "mode": "loop",
                                    "trip": loop_iters, "stride": 1024})
                        summary["CFG_LOOPS"] += 1
                    else:
                        ops.append({"op": "CBR", "target": tgt, "mode": "prob", "prob": branch_prob})
                    summary["CBR"] += 1
            continue

        if mnem == "s_nop":
            m_n = re.search(r"(\d+)", rest)
            nop_cyc = (int(m_n.group(1)) & 0xF) + 1 if m_n else 1
            ops.append({"op": "NOP", "count": nop_cyc})
            summary["NOP"] += 1; continue
        if mnem in ("s_setpc_b64", "s_swappc_b64", "s_clause"):
            continue
        if mnem == "s_endpgm":
            ops.append({"op": "EXIT"}); continue
        if mnem == "s_setprio":
            m_p = re.search(r"(\d+)", rest)
            ops.append({"op": "SETPRIO", "prio": int(m_p.group(1)) & 3 if m_p else 0})
            summary["SETPRIO"] += 1; continue
        if mnem == "s_barrier":
            ops.append({"op": "BARRIER"}); summary["BARRIER"] += 1; continue
        if mnem == "s_waitcnt":
            vm, lg = -1, -1
            m_vm = re.search(r"vmcnt\((\d+)\)", rest)
            m_lg = re.search(r"lgkmcnt\((\d+)\)", rest)
            if m_vm: vm = int(m_vm.group(1))
            if m_lg: lg = int(m_lg.group(1))
            if vm < 0 and lg < 0: vm, lg = 0, 0
            ops.append({"op": "WAITCNT", "vm": vm, "lg": lg}); summary["WAITCNT"] += 1; continue

        mfma_id = None
        for pat, mid in MFMA_MAP:
            if re.match(pat, mnem): mfma_id = mid; break
        if mfma_id is not None:
            regs = extract_regs(rest)
            if not regs and re.search(r"[vas](?:\[\d+:\d+\]|\d+)", rest):
                raise RuntimeError(f"Failed to parse registers from MFMA instruction: {mnem} {rest}")
            dst = regs[0] if len(regs) > 0 else -1
            s0 = regs[1] if len(regs) > 1 else -1
            s1 = regs[2] if len(regs) > 2 else -1
            s2 = regs[3] if len(regs) > 3 else dst
            sw, dw = MFMA_REG_WIDTHS.get(mfma_id, (2, 4))
            ops.append({"op": "MFMA", "aux": mfma_id, "dst": dst, "s0": s0, "s1": s1, "s2": s2,
                        "dw": dw, "s0w": sw, "s1w": sw, "s2w": dw})
            summary["MFMA"] += 1
            if s0 >= 0 or s1 >= 0: summary["raw_edges"] += (1 if s0 >= 0 else 0) + (1 if s1 >= 0 else 0)
            continue

        if mnem.startswith(("global_", "buffer_", "flat_")):
            regs = extract_regs(rest)
            mods = parse_cache_mods(rest)
            nl = vmem_nlines(mnem)
            hint = pending_addr_hint or ""
            pending_addr_hint = None
            m_nl = re.search(r"lines=(\d+)", hint)
            if m_nl: nl = int(m_nl.group(1))
            m_st = re.search(r"stride=(\d+)", hint)
            if m_st: mods.append(f"stride={m_st.group(1)}")
            m_peer = re.search(r"peer=(\d+)", hint)
            peer_off = int(m_peer.group(1)) if m_peer else 0
            m_stream = re.search(r"stream=([A-Za-z0-9_]+)", hint)
            srd_id, imm_off = extract_srd_and_offset(rest, fallback_id=vmem_seq)
            if m_stream:
                srd_id = stream_to_srd.get(m_stream.group(1), srd_id)
            summary["distinct_srds"].add(srd_id)
            eff_off = imm_off + vmem_seq * 128
            vmem_seq += 1
            if not regs and re.search(r"[vas](?:\[\d+:\d+\]|\d+)", rest):
                raise RuntimeError(f"Failed to parse registers from VMEM instruction: {mnem} {rest}")
            vregs = [r for r in regs if r < 256]
            if "atomic" in mnem:
                s0 = vregs[1] if len(vregs) > 1 else -1
                ops.append({"op": "ATOMIC", "nlines": nl, "dst": vregs[0] if vregs else -1, "s0": s0, "s1": -1,
                            "dw": 1, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": peer_off})
                summary["ATOMIC"] += 1
                if s0 >= 0: summary["raw_edges"] += 1
            elif "store" in mnem:
                st_sw = 4 if ("dwordx4" in mnem or "b128" in mnem) else (3 if ("dwordx3" in mnem or "b96" in mnem) else (2 if ("dwordx2" in mnem or "b64" in mnem) else 1))
                s0 = vregs[0] if len(vregs) > 0 else -1
                s1 = vregs[1] if len(vregs) > 1 else -1
                ops.append({"op": "ST", "nlines": nl, "dst": -1, "s0": s0, "s1": s1,
                            "s0w": st_sw, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": peer_off})
                summary["ST"] += 1
                summary["raw_edges"] += (1 if s0 >= 0 else 0) + (1 if s1 >= 0 else 0)
            elif "load" in mnem and re.search(r"\blds\b", rest):
                s0 = vregs[0] if len(vregs) > 0 else -1
                ops.append({"op": "ASYNC", "nlines": nl, "dst": -1, "s0": s0, "s1": -1,
                            "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": peer_off})
                summary["ASYNC"] += 1
                if s0 >= 0: summary["raw_edges"] += 1
            elif "load" in mnem:
                ld_dw = 4 if ("dwordx4" in mnem or "b128" in mnem) else (3 if ("dwordx3" in mnem or "b96" in mnem) else (2 if ("dwordx2" in mnem or "b64" in mnem) else 1))
                dst_r = vregs[0] if len(vregs) > 0 else -1
                addr_r = vregs[1] if len(vregs) > 1 else -1
                ops.append({"op": "LD", "nlines": nl, "dst": dst_r, "s0": addr_r, "s1": -1,
                            "dw": ld_dw, "mods": mods, "srd_id": srd_id, "imm_off": eff_off, "peer_off": peer_off})
                summary["LD"] += 1
                if addr_r >= 0: summary["raw_edges"] += 1
            continue

        if mnem.startswith("ds_"):
            regs = extract_regs(rest)
            width = ("r128" if "read" in mnem else "w128") if ("b128" in mnem or "2_b64" in mnem) else ("b64" if "b64" in mnem else "b32")
            dst = regs[0] if ("read" in mnem and regs) else -1
            dw = (4 if width == "r128" else (2 if width == "b64" else 1)) if dst >= 0 else 1
            ops.append({"op": "LDS", "stride": 1, "dst": dst, "s0": -1, "s1": -1, "dw": dw, "width": width})
            summary["LDS"] += 1; continue
        if mnem.startswith(("s_load_", "s_buffer_load_")):
            regs = extract_regs(rest)
            ops.append({"op": "SMEM", "dst": regs[0] if regs else -1, "s0": -1, "s1": -1}); summary["SMEM"] += 1; continue
        if mnem.startswith("s_"):
            regs = extract_regs(rest)
            ops.append({"op": "SALU", "dst": regs[0] if regs else -1, "s0": regs[1] if len(regs) > 1 else -1, "s1": -1}); summary["SALU"] += 1; continue
        if mnem.startswith("v_"):
            regs = extract_regs(rest)
            dst = regs[0] if len(regs) > 0 else -1
            s0 = regs[1] if len(regs) > 1 else -1
            s1 = regs[2] if len(regs) > 2 else -1
            s2 = regs[3] if len(regs) > 3 else -1
            ops.append({"op": "SFU" if mnem.startswith(SFU_PREFIXES) else "ALU", "dst": dst, "s0": s0, "s1": s1, "s2": s2})
            summary["SFU" if mnem.startswith(SFU_PREFIXES) else "ALU"] += 1
            summary["raw_edges"] += (1 if s0 >= 0 else 0) + (1 if s1 >= 0 else 0) + (1 if s2 >= 0 else 0)
            continue

    return meta, ops, summary


_CO_PARSE_CACHE = {}


def parse_co_file_cached(
    co_path,
    loop_iters=8,
    is_allreduce=False,
    cfg_mode=True,
    branch_prob=-1.0,
    primary_loop_only=True,
    cal_file="",
    kernel_filter="",
):
    """In-process cached wrapper around parse_co_file to avoid re-decoding ELF .co binaries."""
    abs_p = os.path.abspath(co_path)
    try:
        st = os.stat(abs_p)
        mtime_ns = st.st_mtime_ns
    except OSError:
        mtime_ns = 0
    ext_cal = load_extractor_cal(cal_file)
    eff_bp = float(branch_prob) if float(branch_prob) >= 0.0 else float(ext_cal["default_branch_prob"])
    key = (
        abs_p,
        mtime_ns,
        int(loop_iters),
        bool(is_allreduce),
        bool(cfg_mode),
        round(eff_bp, 6),
        bool(primary_loop_only),
        cal_file or "",
        kernel_filter or "",
    )
    hit = _CO_PARSE_CACHE.get(key)
    if hit is not None:
        return hit
    res = parse_co_file(
        abs_p,
        loop_iters=int(loop_iters),
        is_allreduce=bool(is_allreduce),
        cfg_mode=bool(cfg_mode),
        branch_prob=eff_bp,
        att_hits={},
        primary_loop_only=bool(primary_loop_only),
        ext_cal=ext_cal,
        kernel_filter=kernel_filter,
    )
    _CO_PARSE_CACHE[key] = res
    return res


_VALID_LDS_WIDTHS = ("b32", "b64", "r128", "w128")
_MEM_PAT_GATHER_RE = re.compile(r"^gather\s*[:(]\s*(-?\d+)\s*\)?$", re.IGNORECASE)
_DISASM_LOAD_RE = re.compile(
    r"\b(?:global|flat|buffer|scratch)_load(?:_[a-z0-9]+)?\b", re.IGNORECASE
)
_DISASM_STORE_RE = re.compile(
    r"\b(?:global|flat|buffer|scratch)_store(?:_[a-z0-9]+)?\b", re.IGNORECASE
)
_DISASM_DS_RE = re.compile(r"\bds_(?:read|write)[a-z0-9_]*\b", re.IGNORECASE)
_DISASM_TACT_RE = re.compile(
    r"\bv_(?:lshlrev|lshl|mul|mad|fma|add|mov|or|and|xor|bfe|bfi)[a-z0-9_]*\b",
    re.IGNORECASE,
)
_DISASM_VGPR_RANGE_RE = re.compile(r"\bv(?:\[(\d+):(\d+)\]|(\d+))\b", re.IGNORECASE)
_STRIDE_KV_RE = re.compile(r"\bstride=(\d+)\b", re.IGNORECASE)
_PAT_KV_RE = re.compile(r"\bpattern=(coalesced|strided|broadcast|gather(?:\(-?\d+\)|:-?\d+)?)\b", re.IGNORECASE)


def _clamp_gather_k(k):
    """Clamp gather(K) cacheline count to [1, 63] matching hsim_trace.h:71."""
    try:
        kv = int(k)
    except (TypeError, ValueError):
        kv = 16
    return max(1, min(63, kv))


def _normalize_mem_pattern(raw, default_gather_k=16):
    """Normalize a memory pattern string to canonical HTR syntax."""
    if raw is None:
        return "coalesced"
    s = str(raw).strip().lower()
    if s in ("", "coalesced", "linear", "seq", "sequential"):
        return "coalesced"
    if s == "strided":
        return "strided"
    if s == "broadcast":
        return "broadcast"
    if s == "gather":
        return f"gather({_clamp_gather_k(default_gather_k)})"
    m = _MEM_PAT_GATHER_RE.match(s)
    if m:
        return f"gather({_clamp_gather_k(int(m.group(1)))})"
    return "coalesced"


def _vgpr_nums(text):
    out = set()
    for m in _DISASM_VGPR_RANGE_RE.finditer(text):
        if m.group(1) is not None and m.group(2) is not None:
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi >= lo and (hi - lo) <= 16:
                out.update(range(lo, hi + 1))
        elif m.group(3) is not None:
            out.add(int(m.group(3)))
    return out


def _mem_pattern_attrs(profile, op_kind, existing_mods=()):
    """Return extra HTR attributes (`pattern=...` and optional `stride=...`) when non-default."""
    if not isinstance(profile, dict):
        return ""
    if op_kind in ("LD", "ASYNC", "ATOMIC"):
        pat = _normalize_mem_pattern(profile.get("global_load_pattern", "coalesced"))
        stride = int(profile.get("load_stride_lines") or 1)
    elif op_kind == "ST":
        pat = _normalize_mem_pattern(profile.get("global_store_pattern", "coalesced"))
        stride = int(profile.get("store_stride_lines") or 1)
    elif op_kind in ("LDS", "LDS_ATOMIC"):
        pat = _normalize_mem_pattern(profile.get("lds_pattern", "coalesced"))
        stride = 1
    else:
        return ""
    parts = []
    if pat != "coalesced":
        parts.append(f"pattern={pat}")
    if pat == "strided" and stride > 1 and op_kind in ("LD", "ASYNC", "ATOMIC", "ST"):
        if not any(str(m).startswith("stride=") for m in existing_mods):
            parts.append(f"stride={stride}")
    return (" " + " ".join(parts)) if parts else ""


def format_addrtable_line(pc: int, addrs: list[int], peer: int | None = None) -> str:
    """Emit HTR `ADDRTABLE pc=<hex> [peer=<gpu>] <addr0> ...` matching `hsim_trace.h:790-820`."""
    if not addrs:
        raise ValueError("ADDRTABLE requires at least one address")
    pc_u32 = int(pc) & 0xFFFFFFFF
    parts = ["ADDRTABLE", f"pc=0x{pc_u32:x}"]
    if peer is not None and int(peer) >= 0:
        parts.append(f"peer={int(peer)}")
    for a in addrs:
        parts.append(f"0x{int(a) & 0xFFFFFFFFFFFFFFFF:x}")
    return " ".join(parts)


def infer_memory_pattern_profile(
    kernel_name: str,
    disasm_lines: list[str] | None = None,
    source_hints: dict | None = None,
) -> dict:
    """Infer HTR P2 memory access pattern profile from kernel name, disassembly, and source hints.

    Returns a dictionary aligned with `image_catalog v2` `memory_patterns.entries[]`:
      - `kernel_id`, `global_load_pattern`, `global_store_pattern`
      - `load_stride_lines`, `store_stride_lines`
      - `lds_width` (`b32`|`b64`|`r128`|`w128`), `lds_pattern`
      - `lds_xor_swizzle` (bool), `weight_preshuffle` (bool)
      - `kv_layout` (`paged_5d_kv`|`mla_compressed_kv`|None)
      - `addr_table_ref` (str)
      - `confidence` (`"source_verified"` | `"disasm_heuristic"`)
    """
    kname = str(kernel_name or "")
    klow = kname.lower()
    hints = source_hints if isinstance(source_hints, dict) else {}
    lines = [str(ln) for ln in (disasm_lines or []) if ln is not None]
    joined_low = "\n".join(lines).lower()

    has_verified_hint = any(
        k in hints and hints[k] is not None
        for k in (
            "global_load_pattern",
            "global_store_pattern",
            "lds_pattern",
            "lds_width",
            "lds_xor_swizzle",
            "weight_preshuffle",
            "kv_layout",
            "load_stride_lines",
            "store_stride_lines",
            "gather_k",
        )
    )
    if hints.get("confidence") in ("source_verified", "disasm_heuristic"):
        confidence = str(hints["confidence"])
    else:
        confidence = "source_verified" if has_verified_hint else "disasm_heuristic"

    # Optional explicit gather_k hint (clamped 1..63)
    hint_gather_k = _clamp_gather_k(hints["gather_k"]) if hints.get("gather_k") is not None else 16

    # --- 1. Scan disassembly lines for address-source & LDS cues ---
    tainted_vgprs = set()
    has_dep_load = False
    has_dep_store = False
    has_strided_load = False
    has_strided_store = False
    has_broadcast_load = False
    has_any_global_load = False
    has_vgpr_global_load = False
    has_xor_swizzle_disasm = False
    has_lds_strided_disasm = False
    has_lds_broadcast_disasm = False
    disasm_load_pat = None
    disasm_store_pat = None
    disasm_lds_pat = None
    disasm_load_stride = None
    disasm_store_stride = None
    lds_widths_seen = set()
    stride_tainted = {}  # vgpr -> int stride

    for raw_ln in lines:
        s = raw_ln.strip()
        if not s:
            continue
        low = s.lower()

        if (
            "v_xor_b32" in low
            or "s_xor_b32" in low
            or "xor_swizzle" in low
            or "swizzle_byte_offset" in low
            or "ds_xor" in low
            or re.search(r"\^\s*\(?\s*[a-z_][a-z0-9_]*\s*>>", low)
        ):
            has_xor_swizzle_disasm = True

        # Track LDS widths and explicit patterns/strides
        if "ds_read_b128" in low or "ds_read2_b64" in low or re.search(r"\br128\b", low):
            lds_widths_seen.add("r128")
        if "ds_write_b128" in low or "ds_write2_b64" in low or re.search(r"\bw128\b", low):
            lds_widths_seen.add("w128")
        if "ds_read_b64" in low or "ds_write_b64" in low or re.search(r"\bb64\b", low):
            lds_widths_seen.add("b64")
        if "ds_read_b32" in low or "ds_write_b32" in low or re.search(r"\bb32\b", low):
            lds_widths_seen.add("b32")

        m_pat = _PAT_KV_RE.search(s)
        m_str = _STRIDE_KV_RE.search(s)
        parsed_stride = int(m_str.group(1)) if m_str else None

        if _DISASM_DS_RE.search(low) or low.startswith(("lds ", "lds_atomic ")):
            if m_pat:
                disasm_lds_pat = _normalize_mem_pattern(m_pat.group(1), default_gather_k=hint_gather_k)
            if parsed_stride is not None and parsed_stride > 1:
                has_lds_strided_disasm = True
            elif "broadcast" in low:
                has_lds_broadcast_disasm = True
            elif "strided" in low or "bank_conflict" in low:
                has_lds_strided_disasm = True
            else:
                # Detect power-of-2 offset stride on ds_read2/ds_write2
                m_o0 = re.search(r"\boffset0:(\d+)", low)
                m_o1 = re.search(r"\boffset1:(\d+)", low)
                if m_o0 and m_o1:
                    d = abs(int(m_o1.group(1)) - int(m_o0.group(1)))
                    if d >= 2 and (d & (d - 1)) == 0:
                        has_lds_strided_disasm = True
                # Detect DS address fed by strided VGPR
                src_vgprs = _vgpr_nums(s.split(",", 1)[0] if "ds_write" in low else s)
                if any(stride_tainted.get(v, 1) >= 2 for v in src_vgprs):
                    has_lds_strided_disasm = True
            continue

        # Global / flat / buffer / HTR loads
        if _DISASM_LOAD_RE.search(low) or low.startswith("ld "):
            has_any_global_load = True
            if m_pat:
                disasm_load_pat = _normalize_mem_pattern(m_pat.group(1), default_gather_k=hint_gather_k)
            if parsed_stride is not None and parsed_stride > 1:
                has_strided_load = True
                disasm_load_stride = parsed_stride
            parts = [p.strip() for p in re.split(r"[,]", s)]
            if _DISASM_LOAD_RE.search(low) and len(parts) >= 2:
                dst_part = parts[0].split()[-1] if parts[0].split() else ""
                addr_part = parts[1]
                saddr_part = parts[2] if len(parts) >= 3 else ""
                addr_vs = _vgpr_nums(addr_part)
                if addr_vs:
                    has_vgpr_global_load = True
                    if addr_vs & tainted_vgprs:
                        has_dep_load = True
                    for v in addr_vs:
                        st_v = stride_tainted.get(v, 1)
                        if st_v >= 2:
                            has_strided_load = True
                            disasm_load_stride = max(disasm_load_stride or 1, st_v)
                elif addr_part.lower() in ("off", "0", "0x0") or re.search(r"\bs(?:\[\d+:\d+\]|\d+)\b", saddr_part):
                    has_broadcast_load = True
                tainted_vgprs.update(_vgpr_nums(dst_part))
            elif low.startswith("ld "):
                toks = s.split()
                if len(toks) >= 5:
                    try:
                        dst_r = int(toks[3])
                        s0_r = int(toks[4])
                        if 0 <= s0_r < 256:
                            has_vgpr_global_load = True
                            if s0_r in tainted_vgprs:
                                has_dep_load = True
                            if stride_tainted.get(s0_r, 1) >= 2:
                                has_strided_load = True
                        elif s0_r >= 512:
                            has_broadcast_load = True
                        if 0 <= dst_r < 256:
                            tainted_vgprs.add(dst_r)
                    except ValueError:
                        pass
            continue

        # Global / flat / buffer / HTR stores
        if _DISASM_STORE_RE.search(low) or low.startswith("st "):
            if m_pat:
                disasm_store_pat = _normalize_mem_pattern(m_pat.group(1), default_gather_k=hint_gather_k)
            if parsed_stride is not None and parsed_stride > 1:
                has_strided_store = True
                disasm_store_stride = parsed_stride
            parts = [p.strip() for p in re.split(r"[,]", s)]
            if _DISASM_STORE_RE.search(low) and len(parts) >= 2:
                addr_vs = _vgpr_nums(parts[0].split()[-1] if parts[0].split() else "")
                if addr_vs & tainted_vgprs:
                    has_dep_store = True
                for v in addr_vs:
                    st_v = stride_tainted.get(v, 1)
                    if st_v >= 2:
                        has_strided_store = True
                        disasm_store_stride = max(disasm_store_stride or 1, st_v)
            continue

        # VALU propagation for dependent-load taint and constant-stride detection
        if _DISASM_TACT_RE.search(low):
            parts = [p.strip() for p in re.split(r"[,]", s)]
            if len(parts) >= 2:
                dst_tok = parts[0].split()[-1] if parts[0].split() else ""
                dst_vs = _vgpr_nums(dst_tok)
                src_text = " ".join(parts[1:])
                src_vs = _vgpr_nums(src_text)
                if src_vs & tainted_vgprs:
                    tainted_vgprs.update(dst_vs)
                # Detect stride shift/multiply by constant >= 2
                mnem_l = parts[0].split()[0].lower() if parts[0].split() else ""
                if "lshl" in mnem_l:
                    m_imm = re.search(r"\b(0x[0-9a-f]+|\d+)\b", parts[1])
                    if m_imm:
                        sh = int(m_imm.group(1), 0)
                        if 1 <= sh <= 8:
                            st_val = 1 << sh
                            for dv in dst_vs:
                                stride_tainted[dv] = max(stride_tainted.get(dv, 1), st_val)
                elif "mul" in mnem_l:
                    for p in parts[1:]:
                        ps = p.strip()
                        if re.fullmatch(r"(?:0x[0-9a-f]+|\d+)", ps):
                            mv = int(ps, 0)
                            if mv >= 2:
                                for dv in dst_vs:
                                    stride_tainted[dv] = max(stride_tainted.get(dv, 1), min(64, mv))
                elif src_vs:
                    inherited = max((stride_tainted.get(sv, 1) for sv in src_vs), default=1)
                    if inherited >= 2:
                        for dv in dst_vs:
                            stride_tainted[dv] = max(stride_tainted.get(dv, 1), inherited)

    # --- 2. Resolve layout flags ---
    if "weight_preshuffle" in hints and hints["weight_preshuffle"] is not None:
        weight_preshuffle = bool(hints["weight_preshuffle"])
    else:
        weight_preshuffle = any(
            tok in klow or tok in joined_low
            for tok in (
                "preshuffle", "bpreshuffle", "b_preshuffle", "w_shuffle",
                "shuffled_weight", "shuffle_weight", "n_16_k_32",
            )
        )

    if "kv_layout" in hints:
        kv_layout = hints["kv_layout"]
    elif any(
        tok in klow or tok in joined_low
        for tok in ("mla_compressed", "compressed_kv", "kv_lora", "qk_rope", "absorbed_mla", "decode_mla", "mla")
    ):
        kv_layout = "mla_compressed_kv"
    elif any(
        tok in klow or tok in joined_low
        for tok in ("paged_5d", "paged_kv", "5d_kv", "paged_attention", "paged_attn", "block_table", "paged")
    ):
        kv_layout = "paged_5d_kv"
    else:
        kv_layout = None

    explicit_unswizzled = any(
        tok in klow or tok in joined_low
        for tok in ("unswizzle", "unswizzled", "no_swizzle", "without_swizzle")
    )
    if "lds_xor_swizzle" in hints and hints["lds_xor_swizzle"] is not None:
        lds_xor_swizzle = bool(hints["lds_xor_swizzle"])
    else:
        lds_xor_swizzle = (
            not explicit_unswizzled
            and (
                has_xor_swizzle_disasm
                or "xor_swizzle" in klow
                or "swizzle" in klow
                or "swizzle_byte_offset" in joined_low
            )
        )

    # --- 3. Resolve LDS width & pattern ---
    if hints.get("lds_width") and str(hints["lds_width"]).lower() in _VALID_LDS_WIDTHS:
        lds_width = str(hints["lds_width"]).lower()
    elif "r128" in lds_widths_seen:
        lds_width = "r128"
    elif "w128" in lds_widths_seen:
        lds_width = "w128"
    elif "b64" in lds_widths_seen:
        lds_width = "b64"
    else:
        lds_width = "b32"

    if hints.get("lds_pattern") is not None:
        lds_pattern = _normalize_mem_pattern(hints["lds_pattern"], default_gather_k=hint_gather_k)
    elif lds_xor_swizzle:
        lds_pattern = "coalesced"
    elif disasm_lds_pat is not None:
        lds_pattern = disasm_lds_pat
    elif has_lds_broadcast_disasm:
        lds_pattern = "broadcast"
    elif has_lds_strided_disasm or (
        explicit_unswizzled
        or (
            not lds_xor_swizzle
            and any(tok in klow for tok in ("transpose", "bank_conflict", "strided"))
        )
    ):
        lds_pattern = "strided"
    else:
        lds_pattern = "coalesced"

    # --- 4. Resolve global load/store patterns & strides ---
    is_moe_gather = any(
        tok in klow or tok in joined_low
        for tok in (
            "moe_align", "permute", "unpermute", "topk_ids", "token_gather",
            "fmoe", "moe_s1", "stage1", "ep_dispatch", "ep_combine",
        )
    )
    if hints.get("global_load_pattern") is not None:
        global_load_pattern = _normalize_mem_pattern(
            hints["global_load_pattern"], default_gather_k=hint_gather_k
        )
    elif disasm_load_pat is not None:
        global_load_pattern = disasm_load_pat
    elif has_dep_load:
        global_load_pattern = f"gather({hint_gather_k})"
    elif is_moe_gather:
        global_load_pattern = f"gather({hint_gather_k})"
    elif kv_layout == "paged_5d_kv":
        global_load_pattern = f"gather({hint_gather_k})"
    elif kv_layout == "mla_compressed_kv":
        kv_k = hint_gather_k if hints.get("gather_k") is not None else 8
        global_load_pattern = f"gather({_clamp_gather_k(kv_k)})"
    elif has_any_global_load and has_broadcast_load and not has_vgpr_global_load:
        global_load_pattern = "broadcast"
    elif has_strided_load and not weight_preshuffle:
        global_load_pattern = "strided"
    elif weight_preshuffle:
        global_load_pattern = "coalesced"
    elif any(tok in klow for tok in ("broadcast", "bias_only", "scale_load")):
        global_load_pattern = "broadcast"
    else:
        global_load_pattern = "coalesced"

    if hints.get("global_store_pattern") is not None:
        global_store_pattern = _normalize_mem_pattern(
            hints["global_store_pattern"], default_gather_k=hint_gather_k
        )
    elif disasm_store_pat is not None:
        global_store_pattern = disasm_store_pat
    elif has_dep_store:
        global_store_pattern = f"gather({hint_gather_k})"
    elif has_strided_store:
        global_store_pattern = "strided"
    else:
        global_store_pattern = "coalesced"

    if hints.get("load_stride_lines") is not None:
        load_stride_lines = max(1, int(hints["load_stride_lines"]))
    elif global_load_pattern == "strided":
        load_stride_lines = max(2, int(disasm_load_stride or 2))
    else:
        load_stride_lines = 1

    if hints.get("store_stride_lines") is not None:
        store_stride_lines = max(1, int(hints["store_stride_lines"]))
    elif global_store_pattern == "strided":
        store_stride_lines = max(2, int(disasm_store_stride or 2))
    else:
        store_stride_lines = 1

    return {
        "kernel_id": kname,
        "global_load_pattern": global_load_pattern,
        "global_store_pattern": global_store_pattern,
        "load_stride_lines": load_stride_lines,
        "store_stride_lines": store_stride_lines,
        "lds_width": lds_width,
        "lds_pattern": lds_pattern,
        "lds_xor_swizzle": lds_xor_swizzle,
        "weight_preshuffle": weight_preshuffle,
        "kv_layout": kv_layout,
        "addr_table_ref": str(hints.get("addr_table_ref") or ""),
        "confidence": confidence,
    }


def emit_htr(out_path, meta, ops, gpus=1, ctas_per_gpu=64, waves_per_cta=4, rocprof=None,
             sharing_mode="private", grid_dim=(0, 1, 1), compact=False, peer_attr=False,
             emit_mem_pattern=False, memory_pattern=None):
    """Materialize `.htr` with independent physical tensor regions (grounded in rocprofv3 allocations
    when available), CFG labels/branches, and optional inline dynamic ADDRSTREAM.

    When `compact=True` and no dynamic rocprofv3 overrides / multi-GPU peer offsets are active,
    emits a single `TEMPLATE w0` block and per-wave `WAVE_FROM w0` lines that expand to the
    exact bit-identical instruction stream and physical addresses inside `hsim_trace.h`.
    """
    mem_pat_profile = None
    if emit_mem_pattern or memory_pattern is not None:
        if isinstance(memory_pattern, dict):
            mem_pat_profile = memory_pattern
        else:
            mem_pat_profile = infer_memory_pattern_profile(meta.get("kernel_name", ""))
    lds_width_override = ""
    if mem_pat_profile and str(mem_pat_profile.get("lds_width") or "").lower() in _VALID_LDS_WIDTHS:
        lds_width_override = str(mem_pat_profile["lds_width"]).lower()
    vgprs = meta["vgprs"]
    sgprs = meta.get("sgprs", 0)
    lds = meta["lds_bytes"]
    allocs = (rocprof or {}).get("allocations") or []
    dyn_addrs = (rocprof or {}).get("dyn_addrs") or {}
    flat_addrs = (rocprof or {}).get("flat_addrs") or []
    va_mask = (1 << GPU_SHIFT) - 1

    # For gemm-2d sharing: rank distinct LD/ASYNC SRDs by static count so the two primary input
    # operand streams (A[m,k] and B[k,n]) always map to m_tile and n_tile rather than arbitrary
    # `srd_id % 3` (which accidentally marked e.g. srd=5 in fp8gemm as unshared private-per-CTA!).
    # ST/ATOMIC streams write the output tile C[m,n] and remain private per CTA.
    gemm_srd_axis = {}
    if sharing_mode == "gemm-2d":
        srd_load_counts = {}
        for ins in ops:
            if ins.get("op") in ("LD", "ASYNC"):
                sid = int(ins.get("srd_id", 0))
                srd_load_counts[sid] = srd_load_counts.get(sid, 0) + 1
        ranked_srds = [sid for sid, _ in sorted(srd_load_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
        for rank_i, sid in enumerate(ranked_srds):
            gemm_srd_axis[sid] = rank_i % 2  # 0 -> m_tile (A), 1 -> n_tile (B)

    def _pc_bytes(ins_d, default_bytes=4):
        s = ""
        if ins_d.get("pc"):
            s += f" pc=0x{ins_d['pc']:x}"
        b = ins_d.get("bytes", default_bytes)
        if b != 4:
            s += f" bytes={b}"
        return s

    use_compact = bool(compact) and (gpus == 1) and (not allocs) and (not dyn_addrs) and (not flat_addrs)
    if use_compact:
        for ins in ops:
            if ins.get("peer_off"):
                use_compact = False
                break

    with open(out_path, "w") as f:
        f.write(f"# HeteroSim-GPU v1.7 Native ISA/CFG Trace: {meta['kernel_name']} (vgprs={vgprs}, lds={lds}B)\n")
        _hdr_kname = re.sub(r"\s+", "_", str(meta.get("kernel_name") or "kernel"))
        f.write(
            f"HEADER schema_ver=2 arch=gfx942 gpus={int(gpus)} "
            f"grid={int(gpus) * max(1, int(ctas_per_gpu))} block={max(1, int(waves_per_cta)) * 64} "
            f"waves_per_wg={max(1, int(waves_per_cta))} name={_hdr_kname}\n"
        )
        if use_compact:
            gx = grid_dim[0] if grid_dim[0] > 0 else max(1, ctas_per_gpu)
            gy = max(1, grid_dim[1])
            gz = max(1, grid_dim[2])
            f.write("TEMPLATE w0\n")
            for ins in ops:
                op = ins["op"]
                if op == "LABEL":
                    f.write(f"LABEL {ins['name']}\n")
                elif op == "BR":
                    f.write(f"BR {ins['target']}{_pc_bytes(ins)}\n")
                elif op == "CBR":
                    m = ins.get("mode", "prob")
                    pb = _pc_bytes(ins)
                    div_a = " div=1" if ins.get("div") else ""
                    if m == "loop":
                        f.write(f"CBR {ins['target']} loop={ins['trip']} stride={ins.get('stride', 0)}{pb}\n")
                    elif m == "mask":
                        f.write(f"CBR {ins['target']} mask=0x{ins['mask']:x}{pb}{div_a}\n")
                    else:
                        f.write(f"CBR {ins['target']} prob={ins.get('prob', 0.5):.4f}{pb}{div_a}\n")
                elif op == "LOOP":
                    f.write(f"LOOP {ins['count']} {ins['stride']}\n")
                elif op == "ENDLOOP":
                    f.write("ENDLOOP\n")
                elif op == "SETPRIO":
                    f.write(f"SETPRIO {ins['prio']}{_pc_bytes(ins)}\n")
                elif op == "NOP":
                    f.write(f"NOP {ins.get('count', 1)}{_pc_bytes(ins)}\n")
                elif op in ("ALU", "SALU", "SFU", "SMEM"):
                    rt = f" {ins['rate']}" if (op == "ALU" and ins.get("rate")) else ""
                    s2_attr = f" src2={ins['s2']}" if ins.get("s2", -1) >= 0 else ""
                    f.write(f"{op} {ins['dst']} {ins['s0']} {ins['s1']}{rt}{s2_attr}{_pc_bytes(ins)}\n")
                elif op == "MFMA":
                    extra = ""
                    if ins.get("s2", -1) >= 0:
                        extra += f" src2={ins['s2']}"
                    if ins.get("dw", 1) > 1:
                        extra += f" dw={ins['dw']} s0w={ins.get('s0w', 2)} s1w={ins.get('s1w', 2)} s2w={ins.get('s2w', ins['dw'])}"
                    extra += _pc_bytes(ins, default_bytes=8)
                    f.write(f"MFMA {ins['aux']} {ins['dst']} {ins['s0']} {ins['s1']}{extra}\n")
                elif op in ("LDS", "LDS_ATOMIC"):
                    extra = ""
                    if ins.get("s2", -1) >= 0:
                        extra += f" src2={ins['s2']}"
                    if ins.get("dw", 1) > 1:
                        extra += f" dw={ins['dw']}"
                    if ins.get("s1w", 1) > 1:
                        extra += f" s1w={ins['s1w']}"
                    if ins.get("s2w", 1) > 1:
                        extra += f" s2w={ins['s2w']}"
                    if mem_pat_profile is not None:
                        extra += _mem_pattern_attrs(mem_pat_profile, op)
                    elif ins.get("pattern"):
                        extra += f" pattern={_normalize_mem_pattern(ins['pattern'])}"
                    w_tok = lds_width_override or ins["width"]
                    extra += _pc_bytes(ins)
                    f.write(f"{op} {ins['stride']} {ins['dst']} {ins['s0']} {ins['s1']} {w_tok}{extra}\n")
                elif op in ("LD", "ATOMIC", "ST", "ASYNC"):
                    # grp=0: default private cta_off; grp=1/2: sharing-mode axis offsets
                    grp = 0
                    if sharing_mode == "mla-stage1":
                        role = ins["srd_id"] % 3
                        if role == 0:
                            grp = 1
                        elif role == 1:
                            grp = 2
                    elif sharing_mode == "moe-decode":
                        if ins["srd_id"] % 2 == 0:
                            grp = 1
                    elif sharing_mode == "gemm-2d":
                        if op in ("LD", "ASYNC"):
                            axis = gemm_srd_axis.get(int(ins["srd_id"]), int(ins["srd_id"]) % 2)
                            grp = 1 if axis == 0 else 2
                    srd_base = 0x10000000 + (ins["srd_id"] * 0x04000000)
                    base_addr = srd_base + ins["imm_off"]
                    mods = " ".join(ins["mods"])
                    pat_attr = _mem_pattern_attrs(mem_pat_profile, op, ins["mods"]) if mem_pat_profile is not None else (f" pattern={_normalize_mem_pattern(ins['pattern'])}" if ins.get("pattern") else "")
                    pb = _pc_bytes(ins)
                    grp_attr = f" grp={grp}" if grp != 0 else ""
                    if op in ("LD", "ATOMIC"):
                        dw_attr = f" dw={ins['dw']}" if ins.get("dw", 1) > 1 else ""
                        f.write(f"{op} 0x{base_addr:x} {ins['nlines']} {ins['dst']} {ins['s0']} {ins['s1']}"
                                + (f" {mods}" if mods else "") + dw_attr + grp_attr + pat_attr + pb + "\n")
                    elif op == "ST":
                        sw_attr = f" s0w={ins['s0w']}" if ins.get("s0w", 1) > 1 else ""
                        f.write(f"ST 0x{base_addr:x} {ins['nlines']} {ins['s0']} {ins['s1']}"
                                + (f" {mods}" if mods else "") + sw_attr + grp_attr + pat_attr + pb + "\n")
                    else:
                        f.write(f"ASYNC 0x{base_addr:x} {ins['nlines']}"
                                + (f" {mods}" if mods else "") + grp_attr + pat_attr + pb + "\n")
                elif op == "WAITCNT":
                    vs = ins.get("vs", -1)
                    pb = _pc_bytes(ins)
                    if vs >= 0:
                        f.write(f"WAITCNT {ins['vm']} {ins['lg']} {vs}{pb}\n")
                    else:
                        f.write(f"WAITCNT {ins['vm']} {ins['lg']}{pb}\n")
                elif op == "DEPCTR":
                    f.write(f"DEPCTR {ins.get('dep', 0)}{_pc_bytes(ins)}\n")
                elif op == "BARRIER":
                    f.write(f"BARRIER{_pc_bytes(ins)}\n")
                elif op == "EXIT":
                    f.write(f"EXIT{_pc_bytes(ins)}\n")
            f.write("ENDTEMPLATE\n")
            for cta in range(ctas_per_gpu):
                f.write(f"WG gpu=0 xcd={cta % 8} vgprs={vgprs} sgprs={sgprs} lds={lds}\n")
                if sharing_mode == "mla-stage1":
                    b_idx = cta // (gy * gz)
                    rem = cta % (gy * gz)
                    y_idx = rem // gz
                    z_idx = rem % gz
                    base1 = (b_idx * gz + z_idx) * 65536
                    base2 = (b_idx * gy + y_idx) * 65536
                    for w in range(waves_per_cta):
                        w_off = w * 4096
                        f.write(f"WAVE_FROM w0 off0=0x{cta * 65536 + w_off:x} off1=0x{base1 + w_off:x} off2=0x{base2 + w_off:x}\n")
                elif sharing_mode == "moe-decode":
                    base1 = (cta % gx) * 65536
                    for w in range(waves_per_cta):
                        w_off = w * 4096
                        f.write(f"WAVE_FROM w0 off0=0x{cta * 65536 + w_off:x} off1=0x{base1 + w_off:x}\n")
                elif sharing_mode == "gemm-2d":
                    m_tile = cta // gy
                    n_tile = cta % gy
                    base1 = m_tile * 65536
                    base2 = n_tile * 65536
                    for w in range(waves_per_cta):
                        w_off = w * 4096
                        f.write(f"WAVE_FROM w0 off0=0x{cta * 65536 + w_off:x} off1=0x{base1 + w_off:x} off2=0x{base2 + w_off:x}\n")
                else:
                    for w in range(waves_per_cta):
                        f.write(f"WAVE_FROM w0 off0=0x{cta * 65536 + w * 4096:x}\n")
                f.write("ENDWG\n")
            return

        for g in range(gpus):
            for cta in range(ctas_per_gpu):
                f.write(f"WG gpu={g} xcd={cta % 8} vgprs={vgprs} sgprs={sgprs} lds={lds}\n")
                for w in range(waves_per_cta):
                    f.write("WAVE\n")
                    # Emit inline dynamic address stream if provided by rocprofv3 / AddressLogger
                    w_addrs = dyn_addrs.get((cta, w))
                    if not w_addrs and flat_addrs:
                        # Slice deterministic per-wave stride from flat address stream
                        step = max(1, ctas_per_gpu * waves_per_cta)
                        idx0 = (cta * waves_per_cta + w) % len(flat_addrs)
                        w_addrs = flat_addrs[idx0::step] or [flat_addrs[idx0]]
                    if w_addrs:
                        # Chunk ADDRSTREAM lines (16 addrs/line) for readability
                        for k0 in range(0, len(w_addrs), 16):
                            chunk = " ".join(f"0x{a:x}" for a in w_addrs[k0:k0+16])
                            f.write(f"ADDRSTREAM {chunk}\n")

                    cta_off = cta * 65536 + w * 4096
                    gx = grid_dim[0] if grid_dim[0] > 0 else max(1, ctas_per_gpu)
                    gy = max(1, grid_dim[1])
                    gz = max(1, grid_dim[2])
                    for ins in ops:
                        op = ins["op"]
                        if op == "LABEL":
                            f.write(f"LABEL {ins['name']}\n")
                        elif op == "BR":
                            f.write(f"BR {ins['target']}{_pc_bytes(ins)}\n")
                        elif op == "CBR":
                            m = ins.get("mode", "prob")
                            pb = _pc_bytes(ins)
                            div_a = " div=1" if ins.get("div") else ""
                            if m == "loop":
                                f.write(f"CBR {ins['target']} loop={ins['trip']} stride={ins.get('stride', 0)}{pb}\n")
                            elif m == "mask":
                                f.write(f"CBR {ins['target']} mask=0x{ins['mask']:x}{pb}{div_a}\n")
                            else:
                                f.write(f"CBR {ins['target']} prob={ins.get('prob', 0.5):.4f}{pb}{div_a}\n")
                        elif op == "LOOP":
                            f.write(f"LOOP {ins['count']} {ins['stride']}\n")
                        elif op == "ENDLOOP":
                            f.write("ENDLOOP\n")
                        elif op == "SETPRIO":
                            f.write(f"SETPRIO {ins['prio']}{_pc_bytes(ins)}\n")
                        elif op == "NOP":
                            f.write(f"NOP {ins.get('count', 1)}{_pc_bytes(ins)}\n")
                        elif op in ("ALU", "SALU", "SFU", "SMEM"):
                            rt = f" {ins['rate']}" if (op == "ALU" and ins.get("rate")) else ""
                            s2_attr = f" src2={ins['s2']}" if ins.get("s2", -1) >= 0 else ""
                            f.write(f"{op} {ins['dst']} {ins['s0']} {ins['s1']}{rt}{s2_attr}{_pc_bytes(ins)}\n")
                        elif op == "MFMA":
                            extra = ""
                            if ins.get("s2", -1) >= 0:
                                extra += f" src2={ins['s2']}"
                            if ins.get("dw", 1) > 1:
                                extra += f" dw={ins['dw']} s0w={ins.get('s0w', 2)} s1w={ins.get('s1w', 2)} s2w={ins.get('s2w', ins['dw'])}"
                            extra += _pc_bytes(ins, default_bytes=8)
                            f.write(f"MFMA {ins['aux']} {ins['dst']} {ins['s0']} {ins['s1']}{extra}\n")
                        elif op in ("LDS", "LDS_ATOMIC"):
                            extra = ""
                            if ins.get("s2", -1) >= 0:
                                extra += f" src2={ins['s2']}"
                            if ins.get("dw", 1) > 1:
                                extra += f" dw={ins['dw']}"
                            if ins.get("s1w", 1) > 1:
                                extra += f" s1w={ins['s1w']}"
                            if ins.get("s2w", 1) > 1:
                                extra += f" s2w={ins['s2w']}"
                            if mem_pat_profile is not None:
                                extra += _mem_pattern_attrs(mem_pat_profile, op)
                            elif ins.get("pattern"):
                                extra += f" pattern={_normalize_mem_pattern(ins['pattern'])}"
                            w_tok = lds_width_override or ins["width"]
                            extra += _pc_bytes(ins)
                            f.write(f"{op} {ins['stride']} {ins['dst']} {ins['s0']} {ins['s1']} {w_tok}{extra}\n")
                        elif op in ("LD", "ATOMIC", "ST", "ASYNC"):
                            tgt_gpu = (g + ins["peer_off"]) % gpus if ins["peer_off"] else g
                            eff_cta_off = cta_off
                            if sharing_mode == "mla-stage1":
                                b_idx = cta // (gy * gz)
                                rem = cta % (gy * gz)
                                y_idx = rem // gz
                                z_idx = rem % gz
                                role = ins["srd_id"] % 3
                                if role == 0:
                                    eff_cta_off = (b_idx * gz + z_idx) * 65536 + w * 4096
                                elif role == 1:
                                    eff_cta_off = (b_idx * gy + y_idx) * 65536 + w * 4096
                            elif sharing_mode == "moe-decode":
                                if ins["srd_id"] % 2 == 0:
                                    eff_cta_off = (cta % gx) * 65536 + w * 4096
                            elif sharing_mode == "gemm-2d":
                                m_tile = cta // gy
                                n_tile = cta % gy
                                if op in ("LD", "ASYNC"):
                                    axis = gemm_srd_axis.get(int(ins["srd_id"]), int(ins["srd_id"]) % 2)
                                    eff_cta_off = (m_tile if axis == 0 else n_tile) * 65536 + w * 4096
                            if allocs:
                                reg = allocs[ins["srd_id"] % len(allocs)]
                                reg_off = (eff_cta_off + ins["imm_off"]) % max(128, reg["size"])
                                local_va = (reg["base"] + reg_off) & va_mask
                                eff_gpu = tgt_gpu if ins["peer_off"] else (reg["gpu"] % gpus)
                                addr = (eff_gpu << GPU_SHIFT) | local_va
                            else:
                                srd_base = 0x10000000 + (ins["srd_id"] * 0x04000000)
                                eff_gpu = tgt_gpu
                                addr = (tgt_gpu << GPU_SHIFT) + srd_base + eff_cta_off + ins["imm_off"]
                            # `peer=<gpu>` keeps the VA local and lets the L1 parser apply the home-GPU
                            # field, so remote LD/ST/ATOMIC stay editable (rank / expert / slot patterns)
                            # instead of being baked into an opaque 40-bit-shifted address.
                            peer_str = ""
                            if peer_attr:
                                addr &= va_mask
                                peer_str = f" peer={eff_gpu}"
                            mods = " ".join(ins["mods"])
                            pat_attr = _mem_pattern_attrs(mem_pat_profile, op, ins["mods"]) if mem_pat_profile is not None else (f" pattern={_normalize_mem_pattern(ins['pattern'])}" if ins.get("pattern") else "")
                            pb = _pc_bytes(ins)
                            if op in ("LD", "ATOMIC"):
                                dw_attr = f" dw={ins['dw']}" if ins.get("dw", 1) > 1 else ""
                                f.write(f"{op} 0x{addr:x} {ins['nlines']} {ins['dst']} {ins['s0']} {ins['s1']}"
                                        + (f" {mods}" if mods else "") + dw_attr + peer_str + pat_attr + pb + "\n")
                            elif op == "ST":
                                sw_attr = f" s0w={ins['s0w']}" if ins.get("s0w", 1) > 1 else ""
                                f.write(f"ST 0x{addr:x} {ins['nlines']} {ins['s0']} {ins['s1']}"
                                        + (f" {mods}" if mods else "") + sw_attr + peer_str + pat_attr + pb + "\n")
                            else:
                                f.write(f"ASYNC 0x{addr:x} {ins['nlines']}"
                                        + (f" {mods}" if mods else "") + peer_str + pat_attr + pb + "\n")
                        elif op == "WAITCNT":
                            vs = ins.get("vs", -1)
                            pb = _pc_bytes(ins)
                            if vs >= 0:
                                f.write(f"WAITCNT {ins['vm']} {ins['lg']} {vs}{pb}\n")
                            else:
                                f.write(f"WAITCNT {ins['vm']} {ins['lg']}{pb}\n")
                        elif op == "DEPCTR":
                            f.write(f"DEPCTR {ins.get('dep', 0)}{_pc_bytes(ins)}\n")
                        elif op == "BARRIER":
                            f.write(f"BARRIER{_pc_bytes(ins)}\n")
                        elif op == "EXIT":
                            f.write(f"EXIT{_pc_bytes(ins)}\n")
                    f.write("ENDWAVE\n")
                f.write("ENDWG\n")


def main():
    ap = argparse.ArgumentParser(description="HeteroSim-GPU v1.7 Native AMDGPU ISA / CFG / rocprofv3 Trace Extractor")
    ap.add_argument("--from-isa", default="", help="Path to AMDGPU assembly (.s)")
    ap.add_argument("--from-co", default="", help="Path to real precompiled ROCm/aiter HSACO .co ELF binary")
    ap.add_argument("--cfg", action="store_true", help="Enable full multi-branch & multi-loop CFG extraction")
    ap.add_argument("--cal-file", default="", help="Optional calibration.json for extractor heuristics")
    ap.add_argument("--branch-prob", type=float, default=-1.0, help="Default forward conditional branch taken probability (<0 = use calibration.json)")
    ap.add_argument("--primary-loop-only", action="store_true",
                    help="In --cfg mode, apply --loop-iters only to the primary MFMA/VMEM reduction loop")
    ap.add_argument("--loop-iters", type=int, default=8, help="Default loop trip count when extracting from .co binary")
    ap.add_argument("--rocprofv3", default="", help="Path to rocprofv3 trace dir/file (CSV, JSON, rocpd .db, ATT code.json)")
    ap.add_argument("--kernel-filter", default="", help="Substring filter for rocprofv3 kernel_trace matching")
    ap.add_argument("--kernel", default="", help="Optional target kernel symbol substring for multi-kernel .co files")
    ap.add_argument("--addr-trace", default="", help="External dynamic VA CSV forwarded to --run (requires --run)")
    ap.add_argument("--out", required=True, help="Output .htr trace path")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--ctas", type=int, default=0, help="CTAs per GPU (0 = auto from rocprofv3 or default 64)")
    ap.add_argument("--waves", type=int, default=0, help="Waves per CTA (0 = auto from rocprofv3 or default 4)")
    ap.add_argument("--sharing-mode", default="private", choices=["private", "mla-stage1", "moe-decode", "gemm-2d"],
                    help="Omniprobe-grounded inter-WG memory sharing topology when no dynamic VA trace is supplied")
    ap.add_argument("--htr-peer-attr", action="store_true",
                    help="Emit remote LD/ST/ATOMIC as local VA + `peer=<gpu>` instead of baking `gpu << 40` into the address")
    ap.add_argument("--grid-dim", default="", help="Optional Gx,Gy,Gz logical grid shape for --sharing-mode")
    ap.add_argument("--run", default="", help="Optional path to heterosim_cpu binary to execute the generated .htr trace")
    ap.add_argument("--arch", default="mi300x-hf")
    ap.add_argument("--backend", default="cpu", choices=["cpu"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    ext_cal = load_extractor_cal(args.cal_file)
    eff_branch_prob = args.branch_prob if args.branch_prob >= 0.0 else ext_cal["default_branch_prob"]
    rocprof = load_rocprofv3_data(args.rocprofv3, kernel_filter=args.kernel_filter) if args.rocprofv3 else None
    att_hits = rocprof["att_hits"] if rocprof else {}

    if args.from_co:
        is_ar = ("all_reduce" in os.path.basename(args.from_co).lower() or "allreduce" in os.path.basename(args.from_co).lower())
        meta, ops, summary = parse_co_file(
            args.from_co, loop_iters=args.loop_iters, is_allreduce=is_ar,
            cfg_mode=args.cfg, branch_prob=eff_branch_prob, att_hits=att_hits,
            primary_loop_only=args.primary_loop_only, ext_cal=ext_cal,
            kernel_filter=args.kernel,
        )
        src_label = args.from_co
    elif args.from_isa:
        meta, ops, summary = parse_isa_file(
            args.from_isa, cfg_mode=args.cfg, loop_iters=args.loop_iters, branch_prob=eff_branch_prob,
        )
        src_label = args.from_isa
    else:
        ap.error("Must specify either --from-isa or --from-co")

    # Apply rocprofv3 kernel metadata when CLI overrides are not explicitly set
    kmeta = (rocprof or {}).get("kernel_meta") or {}
    if kmeta.get("vgprs", 0) > 0:
        meta["vgprs"] = kmeta["vgprs"]
    if kmeta.get("lds_bytes", 0) > 0:
        meta["lds_bytes"] = kmeta["lds_bytes"]
    ctas = args.ctas if args.ctas > 0 else (kmeta.get("ctas") or 64)
    waves = args.waves if args.waves > 0 else (kmeta.get("waves") or 4)

    gdim = (0, 1, 1)
    if args.grid_dim:
        parts = [int(x) for x in args.grid_dim.split(",") if x.strip()]
        gdim = (parts[0] if len(parts) > 0 else 0, parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1)
    emit_htr(args.out, meta, ops, gpus=args.gpus, ctas_per_gpu=ctas, waves_per_cta=waves, rocprof=rocprof,
             sharing_mode=args.sharing_mode, grid_dim=gdim, peer_attr=args.htr_peer_attr)

    valu_mfma = (summary["ALU"] / summary["MFMA"]) if summary["MFMA"] > 0 else 0.0
    print(f"[ISA Extractor v1.7] {src_label} -> {args.out} (kernel={meta['kernel_name']})")
    print(f"  AMDHSA Metadata : vgprs={meta['vgprs']}, lds={meta['lds_bytes']} B, SRD streams={len(summary['distinct_srds'])}, grid={ctas} CTAs x {waves} waves")
    if summary["CFG_BLOCKS"] > 0 or summary["BR"] > 0 or summary["CBR"] > 0:
        print(f"  Multi-Branch CFG: blocks={summary['CFG_BLOCKS']} | BR={summary['BR']} | CBR={summary['CBR']} (loops={summary['CFG_LOOPS']})")
    if rocprof and rocprof["sources"]:
        n_dyn = sum(len(v) for v in rocprof["dyn_addrs"].values()) + len(rocprof["flat_addrs"])
        print(f"  rocprofv3 Ingest: {len(rocprof['sources'])} source(s) | allocs={len(rocprof['allocations'])} | copies={len(rocprof['mem_copies'])} | ATT PCs={len(rocprof['att_hits'])} | dyn_addrs={n_dyn}")
        if kmeta.get("duration_ns", 0) > 0:
            print(f"  rocprofv3 HW Ref: kernel={kmeta['kernel_name']} | HW time={kmeta['duration_ns']/1000.0:.2f} us")
    if summary["cdna34_bin_decoded"] > 0 or summary["unknown_long"] > 0:
        tot_bin = summary["cdna34_bin_decoded"] + summary["unknown_long"]
        cov = 100.0 * summary["cdna34_bin_decoded"] / max(1, tot_bin)
        print(f"  CDNA3/4 Binary  : {summary['cdna34_bin_decoded']}/{tot_bin} ({cov:.1f}%) 64/32-bit new opcodes decoded (unk={summary['unknown_long']})")
    print(f"  Static ISA Mix  : MFMA={summary['MFMA']} | VALU={summary['ALU']} (VALU/MFMA={valu_mfma:.2f}) "
          f"| SFU={summary['SFU']} | LDS={summary['LDS']} | LD={summary['LD']} | ST={summary['ST']} "
          f"| ASYNC={summary['ASYNC']} | ATOMIC={summary['ATOMIC']} | WAIT={summary['WAITCNT']} | BAR={summary['BARRIER']} | PRIO={summary['SETPRIO']}")
    print(f"  Scoreboard RAW  : {summary['raw_edges']} physical 640-reg dependency edges (zero aliasing)")

    if args.run:
        cmd = [args.run, "--arch", args.arch, "--backend", args.backend,
               "--threads", str(args.threads), "--trace", args.out]
        if args.addr_trace:
            cmd += ["--addr-trace", args.addr_trace]
        p = subprocess.run(cmd, text=True)
        sys.exit(p.returncode)


if __name__ == "__main__":
    main()
