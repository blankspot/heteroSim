"""
modules/kernel_isa/src/io_calibration_interfaces.py — Real-Hardware Calibration Interfaces,
VA Trace Fitter, ATT Stall Calibrator, B1-B7 Microbenchmark Schemas & External Extension Stubs.

All unmeasured defaults carry explicit provenance `"uncalibrated_estimate"`.
Only real hardware benchmark outputs may be imported with `"microbenchmark"`.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. S4 Virtual Address Trace Fitter (3-tier VA: analytic / fitted / replay)
# ---------------------------------------------------------------------------
def _parse_int_addr(raw: str) -> Optional[int]:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s, 10)
    except ValueError:
        return None


def fit_va_trace_csv(
    csv_path: str,
    *,
    page_size_kb: int = 2048,
    cacheline_bytes: int = 128,
) -> Dict[str, Any]:
    """Fit synthetic S4 VA parameters from an omniprobe / rocprofv3 address trace CSV.

    Supports headers such as `cta,wave,pc,op,addr,nlines` (or fallback `address`/`va`).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"VA trace CSV not found: {csv_path}")

    addrs: List[int] = []
    op_counts: Counter[str] = Counter()
    stride_counts: Counter[int] = Counter()
    last_addr_by_stream: Dict[Tuple[str, str], int] = {}
    last_seen_line_idx: Dict[int, int] = {}
    reuse_distances: List[int] = []
    nlines_list: List[int] = []
    coalesced_pairs = 0
    total_pairs = 0

    page_bytes_4k = 4096
    page_bytes_2m = 2 * 1024 * 1024
    pages_4k = set()
    pages_2m = set()
    unique_lines = set()

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header row: {csv_path}")
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        addr_col = cols.get("addr") or cols.get("address") or cols.get("va")
        if not addr_col:
            raise ValueError(f"CSV missing address column (addr/address/va): {reader.fieldnames}")
        op_col = cols.get("op")
        cta_col = cols.get("cta")
        wave_col = cols.get("wave")
        nlines_col = cols.get("nlines")

        for idx, row in enumerate(reader):
            addr = _parse_int_addr(row.get(addr_col, ""))
            if addr is None:
                continue
            addrs.append(addr)
            op = str(row.get(op_col, "UNKNOWN")).strip().upper() if op_col else "UNKNOWN"
            op_counts[op] += 1
            if nlines_col:
                try:
                    nlines_list.append(max(1, int(str(row.get(nlines_col, "1")).strip())))
                except ValueError:
                    pass

            line = addr // cacheline_bytes
            unique_lines.add(line)
            pages_4k.add(addr // page_bytes_4k)
            pages_2m.add(addr // page_bytes_2m)

            if line in last_seen_line_idx:
                reuse_distances.append(idx - last_seen_line_idx[line])
            last_seen_line_idx[line] = idx

            stream_key = (
                str(row.get(cta_col, "0")).strip() if cta_col else "0",
                str(row.get(wave_col, "0")).strip() if wave_col else "0",
            )
            if stream_key in last_addr_by_stream:
                delta = abs(addr - last_addr_by_stream[stream_key])
                stride_counts[delta] += 1
                total_pairs += 1
                if delta <= 256:
                    coalesced_pairs += 1
            last_addr_by_stream[stream_key] = addr

    if not addrs:
        raise ValueError(f"No valid address rows found in {csv_path}")

    dominant_stride = stride_counts.most_common(1)[0][0] if stride_counts else 0
    coalesced_ratio = (coalesced_pairs / total_pairs) if total_pairs > 0 else 0.0
    inferred_mode = "structured" if coalesced_ratio >= 0.5 else "random_offset"

    reuse_sorted = sorted(reuse_distances)
    if reuse_sorted:
        p50 = reuse_sorted[len(reuse_sorted) // 2]
        p90 = reuse_sorted[min(len(reuse_sorted) - 1, int(len(reuse_sorted) * 0.9))]
        mean_rd = sum(reuse_sorted) / len(reuse_sorted)
    else:
        p50 = 0
        p90 = 0
        mean_rd = 0.0

    avg_nlines = (sum(nlines_list) / len(nlines_list)) if nlines_list else 1.0

    return {
        "schema": "hsim.va_calibration.v1",
        "tier": "fitted",
        "source_csv": csv_path,
        "page_size_kb": int(page_size_kb),
        "cacheline_bytes": int(cacheline_bytes),
        "total_accesses": len(addrs),
        "op_counts": dict(op_counts),
        "avg_nlines_per_access": round(avg_nlines, 3),
        "unique_cachelines": len(unique_lines),
        "unique_pages_4kb": len(pages_4k),
        "unique_pages_2mb": len(pages_2m),
        "dominant_stride_bytes": int(dominant_stride),
        "stride_histogram_top5": [
            {"stride_bytes": int(s), "count": int(c)} for s, c in stride_counts.most_common(5)
        ],
        "coalesced_sequential_ratio": round(coalesced_ratio, 4),
        "reuse_distance_stats": {
            "p50": int(p50),
            "p90": int(p90),
            "mean": round(mean_rd, 2),
            "reused_fraction": round(len(reuse_distances) / len(addrs), 4),
        },
        "inferred_va_mode": inferred_mode,
        "pa_mapping_hook": {
            "status": "placeholder_requires_real_hardware",
            "note": (
                "Exact HBM stack / IOD channel binding requires VA->PA page-table or KFD "
                "memory-allocation mapping captured on target ROCm hardware."
            ),
            "expected_fields": ["va_base", "pa_base", "size_bytes", "page_size_bytes", "gpu_node", "hbm_bank_hash"],
        },
    }


# ---------------------------------------------------------------------------
# 2. rocprofv3 --att Instruction-Level Stall Calibrator
# ---------------------------------------------------------------------------
_WAITCNT_STALL_INDICES = (1, 2)  # typical ATT Waitcnt / Mem-dep stall slots (documented caveat)


def _classify_att_opcode(isa_text: str) -> str:
    tok = (isa_text or "").strip().split(None, 1)
    if not tok:
        return "other"
    op = tok[0].lower()
    if op.startswith(";"):
        return "comment"
    if "mfma" in op or op.startswith("v_"):
        return "mfma_valu"
    if op.startswith("s_waitcnt"):
        return "waitcnt"
    if op.startswith("s_barrier") or "fence" in op or op.startswith("s_memtime"):
        return "barrier_fence"
    if op.startswith("s_cbranch") or op.startswith("s_branch"):
        return "branch_spin"
    if "atomic" in op:
        return "atomic"
    if op.startswith(("global_load", "flat_load", "buffer_load")):
        return "global_load"
    if op.startswith(("global_store", "flat_store", "buffer_store")):
        return "global_store"
    if op.startswith(("ds_read", "ds_write", "ds_")):
        return "lds"
    if op.startswith("s_"):
        return "salu"
    return "other"


def parse_rocprof_att_code_json(code_json_path: str) -> Dict[str, Any]:
    """Parse `rocprofv3 --att` `code.json` into stall/latency calibration statistics."""
    if not os.path.exists(code_json_path):
        raise FileNotFoundError(f"ATT code.json not found: {code_json_path}")

    with open(code_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    header: List[str] = list(data.get("header") or [])
    rows: List[List[Any]] = list(data.get("code") or [])
    idx_map = {str(name): i for i, name in enumerate(header)}

    def _col(row: List[Any], name: str, default: Any = 0) -> Any:
        i = idx_map.get(name)
        if i is None or i >= len(row):
            return default
        return row[i]

    opcode_counts: Counter[str] = Counter()
    opcode_stalls: Counter[str] = Counter()
    stall_reasons_hist: List[int] = [0] * 10
    total_hits = 0
    total_latency = 0
    total_stall = 0
    total_idle = 0
    pc_issued = 0
    pc_stalled = 0
    inst_rows = 0
    waitcnt_stalls = 0
    mem_stalls = 0

    for row in rows:
        if not isinstance(row, list):
            continue
        isa = str(_col(row, "ISA", ""))
        cls = _classify_att_opcode(isa)
        if cls == "comment":
            continue
        inst_rows += 1
        hits = int(_col(row, "Hit", 0) or 0)
        lat = int(_col(row, "Latency", 0) or 0)
        stall = int(_col(row, "Stall", 0) or 0)
        idle = int(_col(row, "Idle", 0) or 0)
        issued = int(_col(row, "PC_Issued", 0) or 0)
        stalled = int(_col(row, "PC_Stalled", 0) or 0)
        reasons = _col(row, "Stall_Reasons", [])

        opcode_counts[cls] += max(1, hits) if hits > 0 else 1
        opcode_stalls[cls] += stall
        total_hits += hits
        total_latency += lat
        total_stall += stall
        total_idle += idle
        pc_issued += issued
        pc_stalled += stalled

        if cls == "waitcnt":
            waitcnt_stalls += stall
        if cls in ("global_load", "global_store", "atomic", "waitcnt"):
            mem_stalls += stall

        if isinstance(reasons, list):
            if len(reasons) > len(stall_reasons_hist):
                stall_reasons_hist.extend([0] * (len(reasons) - len(stall_reasons_hist)))
            for r_i, val in enumerate(reasons):
                try:
                    stall_reasons_hist[r_i] += int(val or 0)
                except (TypeError, ValueError):
                    pass

    # Normalize to fixed 10 bins minimum as specified in ATT v3 format
    stall_reasons_hist = (stall_reasons_hist + [0] * 10)[:max(10, len(stall_reasons_hist))]
    stall_to_lat = (total_stall / total_latency) if total_latency > 0 else 0.0
    waitcnt_share = (waitcnt_stalls / total_stall) if total_stall > 0 else 0.0
    mem_share = (mem_stalls / total_stall) if total_stall > 0 else 0.0
    non_k_interval = (total_latency / max(1, pc_issued)) if pc_issued > 0 else 0.0
    pc_stalled_ratio = (pc_stalled / max(1, pc_issued + pc_stalled)) if (pc_issued + pc_stalled) > 0 else 0.0
    att_mode = "thread_trace" if (total_hits > 0 or total_latency > 0) else "pc_sampling"

    return {
        "schema": "hsim.att_calibration.v1",
        "source_code_json": code_json_path,
        "att_mode": att_mode,
        "header": header,
        "instruction_rows": inst_rows,
        "total_hits": total_hits,
        "total_latency_cycles": total_latency,
        "total_stall_cycles": total_stall,
        "total_idle_cycles": total_idle,
        "pc_issued": pc_issued,
        "pc_stalled": pc_stalled,
        "stall_reasons_histogram": stall_reasons_hist,
        "opcode_class_breakdown": {
            k: {"weighted_hits": int(opcode_counts[k]), "stall_cycles": int(opcode_stalls[k])}
            for k in sorted(opcode_counts.keys())
        },
        "derived_metrics": {
            "stall_to_latency_ratio": round(stall_to_lat, 4),
            "waitcnt_stall_share": round(waitcnt_share, 4),
            "mem_stall_share": round(mem_share, 4),
            "pc_stalled_ratio": round(pc_stalled_ratio, 4),
            "estimated_non_k_issue_interval": round(non_k_interval, 3),
        },
    }


# ---------------------------------------------------------------------------
# 3. B1-B7 Real-Hardware Scale-Up Microbenchmark Schema & Validator
# ---------------------------------------------------------------------------
_REQUIRED_B_SECTIONS = (
    "B1_nuna_remote_atomic",
    "B2_remote_load_inflight",
    "B3_fence_release_vs_wt",
    "B4_B5_sdma_vs_lsa_threshold",
    "B6_sdma_4stage_latency",
    "B7_kfd_sdma_busy",
)


def scaleup_b1_b7_template(arch: str = "mi355x") -> Dict[str, Any]:
    """Generate a B1-B7 scale-up IO microbenchmark template (`uncalibrated_estimate`)."""
    return {
        "schema": "hsim.scaleup_io_benchmarks.v1",
        "arch": arch,
        "host": "<hostname / GPU node>",
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "status": "uncalibrated_estimate",
        "provenance_policy": (
            "Keep status='uncalibrated_estimate' for placeholders. Change to "
            "status='microbenchmark' only when populated from real MI300X/MI355X runs."
        ),
        "benchmarks": {
            "B1_nuna_remote_atomic": {
                "description": "Per-CU / per-target-IOD remote atomic latency matrix (NUNA dispersion)",
                "command": "./hsim_b1_remote_atomic --gpus 0,1 --cu-sweep all --addrs 64",
                "min_lat_ns": 620.0,
                "median_lat_ns": 780.0,
                "p99_lat_ns": 1150.0,
                "max_lat_ns": 1480.0,
            },
            "B2_remote_load_inflight": {
                "description": "Remote load RTT and Little's Law in-flight concurrency sweep",
                "command": "./hsim_b2_remote_load --gpus 0,1 --inflight 1,4,16,64,256",
                "rtt_1_inflight_ns": 540.0,
                "saturated_bw_gbps": 380.0,
                "inflight_for_half_bw": 32,
            },
            "B3_fence_release_vs_wt": {
                "description": "Write-through sc0+WG fence vs device/agent release fence cost",
                "command": "./hsim_b3_fence_cost --dirty-lines 0,128,1024 --iters 10000",
                "write_through_wg_fence_us": 0.45,
                "agent_release_clean_us": 1.2,
                "agent_release_dirty_us": 6.3,
            },
            "B4_B5_sdma_vs_lsa_threshold": {
                "description": "rocSHMEM / MORI / RCCL SDMA vs LSA latency & bandwidth crossover sweep",
                "command": "mpirun -np 8 ./sdma_bw --min 256 --max 67108864",
                "lsa_small_msg_us": 1.8,
                "sdma_small_msg_us": 5.6,
                "crossover_bytes": 65536,
                "sdma_peak_bw_gbps": 410.0,
                "lsa_peak_bw_gbps": 360.0,
            },
            "B6_sdma_4stage_latency": {
                "description": "4-stage SDMA breakdown: doorbell/submit, queue wait, DMA wire, signal complete",
                "command": "./sdma_latency --bytes 4096 --iters 5000 --stage-timers",
                "submit_doorbell_us": 1.4,
                "queue_wait_us": 0.6,
                "wire_transfer_us": 2.2,
                "signal_complete_us": 1.1,
            },
            "B7_kfd_sdma_busy": {
                "description": "KFD sysfs SDMA engine busy ratio under active collective load",
                "command": "cat /sys/class/kfd/kfd/topology/nodes/*/sdma_* /sys/class/drm/card*/device/gpu_busy_percent",
                "sysfs_path_glob": "/sys/class/kfd/kfd/topology/nodes/*/sdma_*",
                "sdma_engines_per_gpu": 16,
                "measured_busy_ratio": 0.42,
            },
        },
    }


def _is_finite_pos(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val)) and float(val) > 0.0


def _is_finite_nonneg(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val)) and float(val) >= 0.0


def validate_b1_b7_measurements(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a B1-B7 benchmark JSON payload and return derived calibration parameters."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return {"valid": False, "errors": ["payload must be a JSON object"], "derived": {}}
    if payload.get("schema") != "hsim.scaleup_io_benchmarks.v1":
        errors.append(f"unexpected schema: {payload.get('schema')!r}")
    status = str(payload.get("status", ""))
    if status not in ("uncalibrated_estimate", "microbenchmark"):
        errors.append(f"status must be 'uncalibrated_estimate' or 'microbenchmark', got {status!r}")

    b = payload.get("benchmarks")
    if not isinstance(b, dict):
        return {"valid": False, "errors": errors + ["missing 'benchmarks' object"], "derived": {}}

    for sec in _REQUIRED_B_SECTIONS:
        if sec not in b or not isinstance(b[sec], dict):
            errors.append(f"missing required section: {sec}")

    derived: Dict[str, Any] = {}
    if not errors:
        b1 = b["B1_nuna_remote_atomic"]
        for k in ("min_lat_ns", "median_lat_ns", "p99_lat_ns", "max_lat_ns"):
            if not _is_finite_pos(b1.get(k)):
                errors.append(f"B1.{k} must be a positive finite number")
        if _is_finite_pos(b1.get("min_lat_ns")) and _is_finite_pos(b1.get("max_lat_ns")):
            if float(b1["max_lat_ns"]) < float(b1["min_lat_ns"]):
                errors.append("B1.max_lat_ns must be >= B1.min_lat_ns")
            else:
                derived["nuna_dispersion_measured"] = round(float(b1["max_lat_ns"]) / float(b1["min_lat_ns"]), 3)

        b2 = b["B2_remote_load_inflight"]
        for k in ("rtt_1_inflight_ns", "saturated_bw_gbps", "inflight_for_half_bw"):
            if not _is_finite_pos(b2.get(k)):
                errors.append(f"B2.{k} must be a positive finite number")
        if _is_finite_pos(b2.get("rtt_1_inflight_ns")):
            derived["remote_load_one_way_us"] = round(float(b2["rtt_1_inflight_ns"]) / 2000.0, 4)

        b3 = b["B3_fence_release_vs_wt"]
        for k in ("write_through_wg_fence_us", "agent_release_clean_us", "agent_release_dirty_us"):
            if not _is_finite_nonneg(b3.get(k)):
                errors.append(f"B3.{k} must be a non-negative finite number")
        if _is_finite_nonneg(b3.get("write_through_wg_fence_us")) and _is_finite_nonneg(b3.get("agent_release_dirty_us")):
            derived["release_fence_delta_us"] = round(
                float(b3["agent_release_dirty_us"]) - float(b3["write_through_wg_fence_us"]), 3
            )

        b4 = b["B4_B5_sdma_vs_lsa_threshold"]
        for k in ("lsa_small_msg_us", "sdma_small_msg_us", "crossover_bytes", "sdma_peak_bw_gbps", "lsa_peak_bw_gbps"):
            if not _is_finite_pos(b4.get(k)):
                errors.append(f"B4_B5.{k} must be a positive finite number")
        if _is_finite_pos(b4.get("crossover_bytes")):
            derived["sdma_crossover_bytes"] = int(b4["crossover_bytes"])

        b6 = b["B6_sdma_4stage_latency"]
        stage_keys = ("submit_doorbell_us", "queue_wait_us", "wire_transfer_us", "signal_complete_us")
        for k in stage_keys:
            if not _is_finite_nonneg(b6.get(k)):
                errors.append(f"B6.{k} must be a non-negative finite number")
        if all(_is_finite_nonneg(b6.get(k)) for k in stage_keys):
            derived["sdma_4stage_total_us"] = round(sum(float(b6[k]) for k in stage_keys), 3)

        b7 = b["B7_kfd_sdma_busy"]
        if not _is_finite_pos(b7.get("sdma_engines_per_gpu")):
            errors.append("B7.sdma_engines_per_gpu must be a positive finite number")
        busy = b7.get("measured_busy_ratio")
        if not _is_finite_nonneg(busy) or float(busy) > 1.0:
            errors.append("B7.measured_busy_ratio must be in [0.0, 1.0]")
        else:
            derived["sdma_busy_ratio"] = round(float(busy), 4)
            derived["sdma_engines_per_gpu"] = int(b7["sdma_engines_per_gpu"])

    return {
        "valid": len(errors) == 0,
        "status": status,
        "arch": payload.get("arch", ""),
        "errors": errors,
        "derived": derived,
    }


def apply_b1_b7_to_hardware_profile(
    hw_profile: Dict[str, Any],
    payload: Dict[str, Any],
    *,
    require_microbenchmark: bool = False,
) -> Dict[str, Any]:
    """Return a copy of `hw_profile` updated with validated B1-B7 measurements."""
    check = validate_b1_b7_measurements(payload)
    if not check["valid"]:
        raise ValueError(f"Invalid B1-B7 benchmark payload: {check['errors']}")
    status = str(payload.get("status", "uncalibrated_estimate"))
    if require_microbenchmark and status != "microbenchmark":
        raise ValueError("Real-hardware calibration requires payload status='microbenchmark'")

    out = copy.deepcopy(hw_profile)
    d = check["derived"]
    b = payload["benchmarks"]
    if "remote_load_one_way_us" in d:
        out["one_way_hop_us"] = d["remote_load_one_way_us"]
    if "release_fence_delta_us" in d:
        out["release_fence_us"] = max(0.1, float(b["B3_fence_release_vs_wt"]["agent_release_dirty_us"]))
    if "sdma_crossover_bytes" in d:
        out["sdma_crossover_bytes"] = d["sdma_crossover_bytes"]
    if "sdma_engines_per_gpu" in d:
        out["sdma_engines_per_gpu"] = d["sdma_engines_per_gpu"]
    if "sdma_4stage_total_us" in d:
        out["sdma_setup_us"] = round(
            float(b["B6_sdma_4stage_latency"]["submit_doorbell_us"])
            + float(b["B6_sdma_4stage_latency"]["queue_wait_us"]),
            3,
        )
    out["calibration_provenance"] = {
        "schema": payload.get("schema"),
        "status": status,
        "host": payload.get("host", ""),
        "measured_at": payload.get("measured_at", ""),
        "derived": d,
    }
    return out


# ---------------------------------------------------------------------------
# 4. Out-of-Scope Extension Stubs & M5 Cross-Validation Exporters
# ---------------------------------------------------------------------------
@dataclass
class GdaNicTransportStub:
    """Typed placeholder for future cross-node RDMA / IBGDA NIC execution (M6+)."""
    nic_gbps: float = 50.0
    qp_count: int = 8
    cqe_lat_us: float = 1.8
    rdma_mtu_bytes: int = 4096
    status: str = "interface_stub_unimplemented"

    def describe_contract(self) -> Dict[str, Any]:
        return {
            "schema": "hsim.ext_gda_nic_stub.v1",
            "status": self.status,
            "scope": "cross-node scale-out placeholder (not simulated in single-node L1 engine)",
            "params": {
                "nic_gbps": self.nic_gbps,
                "qp_count": self.qp_count,
                "cqe_lat_us": self.cqe_lat_us,
                "rdma_mtu_bytes": self.rdma_mtu_bytes,
            },
            "required_hooks": ["post_wq", "poll_cqe", "nic_doorbell_lat_us", "roce_dcqcn_feedback"],
        }


@dataclass
class CpuProxyEventSourceStub:
    """Inject external CPU-proxy / NIC completion signals via `heterosim_cpu --signal-events`."""
    events: List[Dict[str, Any]] = field(default_factory=list)

    def add_event(self, cycle: int, addr_hex: str, value: int = 1, note: str = "") -> None:
        addr_s = str(addr_hex).strip()
        if not addr_s.startswith("0x"):
            addr_s = f"0x{int(addr_s):x}"
        self.events.append({
            "cycle": int(cycle),
            "addr": addr_s,
            "value": int(value),
            "note": note,
        })

    def to_signal_events_json(self) -> List[Dict[str, Any]]:
        return sorted(self.events, key=lambda e: int(e["cycle"]))


def export_astrasim3_workload(study_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Export an IO study payload as ASTRA-sim 3.0 aligned device-initiated primitives."""
    cfg = study_payload.get("config") or {}
    res = study_payload.get("result") or {}
    routing = study_payload.get("routing") or {}
    ranks = int(cfg.get("num_ranks", 8))
    kpath = str(cfg.get("kernel_path", "aiter_megamoe_fused"))
    transport = str(cfg.get("transport", "lsa"))
    bytes_per_rank = int(round(float(res.get("wire_bytes_per_rank_kb", 0.0)) * 1024))
    if bytes_per_rank <= 0:
        tokens = int(cfg.get("tokens_per_rank", 32))
        hidden = int(cfg.get("hidden_dim", 7168))
        bpe = 2 if cfg.get("dtype") == "bf16" else 1
        bytes_per_rank = int(tokens * hidden * bpe * int(cfg.get("top_k", 8)))

    tracks: List[Dict[str, Any]] = []
    for r in range(ranks):
        next_r = (r + 1) % max(1, ranks)
        ops = [
            {"op": "put", "src_rank": r, "dst_rank": next_r, "bytes": bytes_per_rank // 2, "transport": transport},
            {"op": "fence", "rank": r, "scope": "wg" if cfg.get("use_write_through_sync", True) else "agent"},
            {"op": "put_signal", "src_rank": r, "dst_rank": next_r, "bytes": bytes_per_rank // 2, "signal_val": 1, "transport": transport},
            {"op": "wait_until", "rank": r, "expected_val": 1},
        ]
        if kpath == "deepep_intranode":
            ops.insert(1, {"op": "get", "src_rank": next_r, "dst_rank": r, "bytes": bytes_per_rank // 4, "transport": transport})
        if transport == "sdma":
            ops.append({"op": "quiet", "rank": r, "engine": "sdma"})
        tracks.append({
            "rank": r,
            "recv_tokens": (routing.get("rank_recv_tokens") or [cfg.get("tokens_per_rank", 32)] * ranks)[r]
            if r < len(routing.get("rank_recv_tokens") or []) else int(cfg.get("tokens_per_rank", 32)),
            "primitives": ops,
        })

    return {
        "schema": "hsim.astrasim3_crosscheck.v1",
        "source_engine": study_payload.get("engine", "analytic"),
        "hardware_id": cfg.get("hardware_id", ""),
        "kernel_path": kpath,
        "topology": {
            "num_ranks": ranks,
            "inter_gpu_topo": (study_payload.get("hardware") or {}).get("inter_gpu_topo", "xgmi_mesh"),
        },
        "total_bytes_per_rank": bytes_per_rank,
        "rank_tracks": tracks,
        "disclaimer": (
            "Cross-validation primitive export aligned to ASTRA-sim 3.0 device-initiated ops "
            "(put/put_signal/get/wait_until/fence/quiet). Validate relative trends unless "
            "platform B1-B7 microbenchmark calibration is loaded."
        ),
    }


def export_rtl_packet_compare(study_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Export per-tag / per-IOD / per-VC packet summary for future RTL/switch diffing."""
    cfg = study_payload.get("config") or {}
    res = study_payload.get("result") or {}
    return {
        "schema": "hsim.rtl_packet_compare.v1",
        "hardware_id": cfg.get("hardware_id", ""),
        "kernel_path": cfg.get("kernel_path", ""),
        "engine": study_payload.get("engine", "analytic"),
        "qos_vc_isolation": bool(cfg.get("qos_vc_isolation", True)),
        "per_tag_summary": list(res.get("per_tag_latencies") or []),
        "per_iod_summary": list(res.get("per_iod_metrics") or []),
        "fabric_telemetry": (res.get("fabric_telemetry") or {}) if isinstance(res, dict) else {},
        "expected_rtl_diff_fields": ["vc_id", "src_iod", "dst_iod", "pkt_bytes", "flit_queue_cycles", "e2e_lat_cycles"],
    }
