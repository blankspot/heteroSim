"""Hybrid Comm-Window Lockstep v3 Engine.

Implements the five architectural pillars for high-fidelity, low-cost multi-GPU communication:
  1. Uploaded ROCm Image Catalog Integration: selects real `.co` binaries via `KernelStore`
     (with exact `op_name + dtype + gfx_arch`), loads extracted MORI EPv2 `tuning_tables` /
     `v2_schedules` and `custom_all_reduce` launch geometries, and retains measured latency/BW
     anchors from the image for automatic provenance comparison.
  2. XCD-to-IOD Affinity & Egress Port Queueing: maps each XCD (`0..xcds_per_gpu-1`) to its
     physical `src_iod`, orders peer traffic with local-IOD affinity first, and invokes the C++
     engine with `--nuna-port-hash 2 --nuna-iod-queue 1` so cross-IOD hops and per-(GPU, IOD)
     egress port contention are physically simulated and reported.
  3. Per-XCD Single Representative CTA + Full-CTA IO Injection: instantiates 1 real compute CTA
     per XCD carrying `io_scale = total_ctas_on_xcd`, preserving per-XCD origin and full-CTA
     wire/port congestion while reducing CU instruction simulation cost by 8x-24x.
  4. MORI EP Warp Specialization Multi-Role Lifting: combines image tuning (`warp_num_per_block`,
     `rdma_block_num`, `kernel_type`) with real `.co` disassembly to partition CTA waves into
     specialized `warp_sender`, `warp_signal`, `warp_receiver`, and `warp_reducer` templates
     across true `alltoall_dispatch`, `alltoall_combine`, `allreduce_1stage`, and `allreduce_2stage`.
  5. Representative-Layer Arrival-Offset Response Surface: runs 2-3 arrival-offset anchors on
     a single representative layer and interpolates per-GPU completion times across identical
     layers in L4 with permutation-invariant rank sorting and monotone barrier bounds.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .execution_binding import (
    audit_comm_htr_contract,
    classify_sync_structure,
    find_barrier_spanning_prob_cbrs,
    normalize_nested_loop_cbrs,
    order_peers_by_xcd_affinity,
)
from .gpu_registry import GPU_SHIFT, LINE_BYTES, REPO_ROOT, default_co_dir
from .isa_extractor import parse_co_file_cached
from .kernel_store import (
    KernelStore,
    load_host_launch_specs,
    lookup_allreduce_launch_config,
    lookup_mori_launch_config,
)
from .lockstep_layer import (
    ACT_CHAIN_BASE,
    FLAG_BASE,
    SYMM_HEAP_BASE,
    _arch_to_microarch_preset,
    _build_comm_ir_for_binding,
    _detect_spin_wait_backedges,
    _format_non_mem_inst,
    _pc_bytes_suffix,
    _default_heterosim_bin as resolve_heterosim_binary,
    write_lockstep_fabric_routes,
)


def resolve_active_image_catalog_dir(gfx_arch: str = "gfx942", explicit_dir: str = "") -> str:
    """Resolve the active uploaded ROCm image catalog directory.

    Priority:
      1. `explicit_dir` if it exists and contains `image_catalog.json` or `kernel_store.json`.
      2. `HSIM_IMAGE_CATALOG_DIR` env var if valid.
      3. Newest matching uploaded catalog in `runs/image_catalogs/` for `gfx_arch`.
    """
    for cand in (explicit_dir, os.environ.get("HSIM_IMAGE_CATALOG_DIR", "")):
        c = str(cand or "").strip()
        if c and os.path.isdir(c) and (
            os.path.isfile(os.path.join(c, "image_catalog.json"))
            or os.path.isfile(os.path.join(c, "kernel_store.json"))
        ):
            return c

    root = os.path.join(REPO_ROOT, "runs", "image_catalogs")
    if not os.path.isdir(root):
        return ""
    arch_l = str(gfx_arch or "gfx942").lower().strip()
    matches: List[Tuple[int, float, str]] = []
    try:
        for entry in os.listdir(root):
            full = os.path.join(root, entry)
            if not os.path.isdir(full):
                continue
            ic_path = os.path.join(full, "image_catalog.json")
            if not os.path.isfile(ic_path):
                continue
            arch_match = 1 if arch_l in entry.lower() else 0
            try:
                with open(ic_path, "r", encoding="utf-8") as f:
                    ic = json.load(f)
                if str(ic.get("gfx_arch") or "").lower() == arch_l:
                    arch_match = 2
            except Exception:
                pass
            try:
                mtime = os.path.getmtime(ic_path)
            except OSError:
                mtime = 0.0
            matches.append((arch_match, mtime, full))
    except OSError:
        return ""
    if not matches:
        return ""
    matches.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return matches[0][2] if matches[0][0] > 0 else ""


def resolve_comm_window_spec(
    *,
    op_kind: str,  # "comm_ep_dispatch" | "comm_ep_combine" | "comm_tp_allreduce"
    gpu_arch: str,
    num_gpus: int,
    batch_tokens: int,
    hidden_dim: int = 7168,
    dtype: str = "fp8",
    payload_bytes_per_rank: int = 65536,
    image_catalog_dir: str = "",
    backend: str = "",
    comm_hints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve real `.co` binary, catalog tuning geometry, and calibration baseline for a comm op.

    `backend` / `comm_hints` come from L4 inputs (execution_graph op hint or frozen comm
    policy): an L4 `bound_co` wins, otherwise `op_q` carries the requested backend so
    image `KernelStore` selection follows L4 instead of a hard-coded MORI kernel name.
    """
    topo_arch, micro_preset, xcds_per_gpu = _arch_to_microarch_preset(gpu_arch)
    gfx_arch = "gfx950" if ("355" in topo_arch or "350" in topo_arch or "950" in str(gpu_arch).lower()) else "gfx942"
    n_iods = 2 if gfx_arch == "gfx950" else 4
    cat_dir = resolve_active_image_catalog_dir(gfx_arch=gfx_arch, explicit_dir=image_catalog_dir)

    hints = comm_hints if isinstance(comm_hints, dict) else {}
    # Op-level L4 hint (from execution_graph) outranks the global comm policy.
    want_backend = str(hints.get("backend") or backend or "").lower().strip()
    ep_prefix = (
        "flydsl" if ("flydsl" in want_backend or "megamoe" in want_backend)
        else ("mori" if "mori" in want_backend else want_backend)
    )
    op_l = str(op_kind or "").lower()
    if "dispatch" in op_l:
        comm_pattern = "alltoall_dispatch"
        role_q = "mori_comm"
        op_q = (
            "flydsl_ep_dispatch" if ep_prefix == "flydsl"
            else ("mori_ep_dispatch_a2a" if ep_prefix == "mori"
                  else (f"{ep_prefix}_ep_dispatch" if ep_prefix else "ep_dispatch_a2a"))
        )
        phase_q = "dispatch"
    elif "combine" in op_l:
        comm_pattern = "alltoall_combine"
        role_q = "mori_comm"
        op_q = (
            "flydsl_ep_combine" if ep_prefix == "flydsl"
            else ("mori_ep_combine_a2a" if ep_prefix == "mori"
                  else (f"{ep_prefix}_ep_combine" if ep_prefix else "ep_combine_a2a"))
        )
        phase_q = "combine"
    else:
        comm_pattern = "allreduce_1stage" if int(payload_bytes_per_rank) <= 512 * 1024 else "allreduce_2stage"
        role_q = "allreduce_rmsnorm"
        op_q = "allreduce_rmsnorm"
        phase_q = "allreduce"

    eff_dtype = str(dtype or ("fp8" if phase_q == "dispatch" else "bf16")).lower().strip()
    dt_norm = "fp8" if "fp8" in eff_dtype else ("fp4" if "fp4" in eff_dtype else "bf16")

    co_path = ""
    symbol = ""
    co_source_kind = "synthetic_fallback"
    catalog_id = os.path.basename(cat_dir) if cat_dir else "builtin"
    comm_inventory: Dict[str, Any] = {}

    # L4 execution_graph `bound_co` wins over image probing (same rule as lockstep selection).
    bound_co = str(hints.get("bound_co") or "").strip()
    if bound_co and not os.path.isabs(bound_co):
        for _root in (os.getcwd(), os.environ.get("HSIM_REPO_ROOT", "")):
            if _root and os.path.isfile(os.path.join(_root, bound_co)):
                bound_co = os.path.join(_root, bound_co)
                break
    if bound_co and os.path.isfile(bound_co):
        co_path = bound_co
        co_source_kind = "l4_bound_co"

    if cat_dir and os.path.isdir(cat_dir):
        ic_path = os.path.join(cat_dir, "image_catalog.json")
        if os.path.isfile(ic_path):
            try:
                with open(ic_path, "r", encoding="utf-8") as f:
                    ic_obj = json.load(f)
                comm_inventory = dict(ic_obj.get("comm_inventory") or {})
                catalog_id = str(ic_obj.get("image_ref") or ic_obj.get("catalog_id") or catalog_id)
            except Exception:
                pass
        if not co_path:
            try:
                ks = KernelStore.load(cat_dir, include_builtin=False)
                sel_op = "" if op_q == "allreduce_rmsnorm" else op_q
                sel = ks.select_kernel(gfx_arch, role_q, dt_norm, op_name=sel_op)
                if sel and sel.entry and sel.entry.has_binary:
                    cand = sel.entry.abs_path or (
                        os.path.join(cat_dir, sel.entry.rel_path) if sel.entry.rel_path else ""
                    )
                    if cand and os.path.isfile(cand):
                        co_path = cand
                        symbol = str(sel.entry.symbol or "")
                        co_source_kind = "uploaded_image_catalog"
            except Exception:
                pass

    if not co_path:
        # Clean builtin fallback via KernelStore (never arbitrary listdir)
        try:
            ks_b = KernelStore.load(default_co_dir(), include_builtin=True)
            sel_b = ks_b.select_kernel(gfx_arch, role_q, dt_norm, op_name="" if op_q == "allreduce_rmsnorm" else op_q)
            if sel_b and sel_b.entry and sel_b.entry.has_binary and sel_b.entry.abs_path and os.path.isfile(sel_b.entry.abs_path):
                co_path = sel_b.entry.abs_path
                symbol = str(sel_b.entry.symbol or "")
                co_source_kind = "builtin_fallback"
        except Exception:
            pass

    # Resolve launch geometry & measured reference from uploaded catalog host_launch_specs
    ctas = max(xcds_per_gpu, int(math.ceil(max(LINE_BYTES, int(payload_bytes_per_rank)) / float(32 * 1024))))
    waves_per_cta = 4
    rdma_block_num = 0
    kernel_type = "IntraNodeLL" if int(batch_tokens) <= 128 else "IntraNode"
    measured_latency_us = 0.0
    measured_bandwidth_gbps = 0.0
    launch_source = "heuristic_payload_fallback"
    launch_detail = f"fallback payload={payload_bytes_per_rank}B"

    host_specs = load_host_launch_specs(cat_dir) if cat_dir else {}
    if phase_q in ("dispatch", "combine"):
        # MORI tuning tables apply only to MORI EP kernels; a FlyDSL/other backend
        # must not inherit MORI launch geometry silently.
        if ep_prefix in ("", "mori"):
            mc = lookup_mori_launch_config(
                phase=phase_q,
                ngpu=int(num_gpus),
                batch_tokens=max(1, int(batch_tokens)),
                catalog_dir=cat_dir,
                host_specs=host_specs,
                hidden_dim=int(hidden_dim),
                dtype=dt_norm,
                arch=gfx_arch,
            )
            if mc:
                ctas = max(1, int(mc.get("ctas") or ctas))
                waves_per_cta = max(1, min(16, int(mc.get("waves_per_block") or waves_per_cta)))
                rdma_block_num = int(mc.get("rdma_block_num") or 0)
                kernel_type = str(mc.get("kernel_type") or kernel_type)
                measured_latency_us = float(mc.get("measured_latency_us") or 0.0)
                measured_bandwidth_gbps = float(mc.get("measured_bandwidth_gbps") or 0.0)
                launch_source = str(mc.get("source") or "image_mori_tuning_json")
                launch_detail = str(mc.get("detail") or "")
    else:
        ac = lookup_allreduce_launch_config(
            msg_bytes=max(1, int(payload_bytes_per_rank)),
            ngpu=int(num_gpus),
            catalog_dir=cat_dir,
            host_specs=host_specs,
        )
        if ac:
            ctas = max(1, int(ac.get("ctas") or ctas))
            waves_per_cta = max(1, min(16, int(ac.get("waves_per_block") or waves_per_cta)))
            launch_source = str(ac.get("source") or "image_host_allreduce")
            launch_detail = str(ac.get("detail") or "")

    # Loop iterations aligned with cfg_inspector MORI / AllReduce chunking
    elem_b = 1.0 if dt_norm == "fp8" else (0.5 if dt_norm == "fp4" else 2.0)
    if phase_q in ("dispatch", "combine"):
        loop_iters = max(1, min(32, int(math.ceil((int(hidden_dim) * elem_b) / 2048.0))))
    else:
        per_iter = max(1, ctas * waves_per_cta * 64 * 16)
        loop_iters = max(1, min(32, int(math.ceil(max(1, int(payload_bytes_per_rank)) / float(per_iter)))))

    return {
        "op_kind": op_kind,
        "op_q": op_q,
        "role_q": role_q,
        "phase_q": phase_q,
        "comm_pattern": comm_pattern,
        "gfx_arch": gfx_arch,
        "topo_arch": topo_arch,
        "micro_preset": micro_preset,
        "xcds_per_gpu": xcds_per_gpu,
        "n_iods": n_iods,
        "dtype": dt_norm,
        "catalog_dir": cat_dir,
        "catalog_id": catalog_id,
        "co_path": co_path,
        "co_basename": os.path.basename(co_path) if co_path else "synthetic_fallback",
        "co_source_kind": co_source_kind,
        "backend_requested": want_backend,
        "symbol": symbol,
        "ctas": int(ctas),
        "waves_per_cta": int(waves_per_cta),
        "loop_iters": int(loop_iters),
        "rdma_block_num": int(rdma_block_num),
        "kernel_type": kernel_type,
        "measured_latency_us": round(measured_latency_us, 4),
        "measured_bandwidth_gbps": round(measured_bandwidth_gbps, 2),
        "launch_source": launch_source,
        "launch_detail": launch_detail,
        "recommended_transport": str((comm_inventory.get("init_params") or {}).get("recommended_transport") or "LSA+SDMA"),
        "ep_variant": next(
            (str(c.get("ep_variant") or "") for c in (comm_inventory.get("components") or []) if isinstance(c, dict) and c.get("ep_variant")),
            "EPv2" if phase_q in ("dispatch", "combine") else "AllReduce",
        ),
    }


def plan_warp_specialization(
    *,
    waves_per_cta: int,
    comm_pattern: str,
    real_ops: Sequence[Dict[str, Any]],
    kernel_type: str = "",
) -> Dict[str, Any]:
    """Partition CTA waves into specialized producer/signal/consumer/reducer roles.

    Combines catalog `waves_per_cta` + `kernel_type` with real `.co` ISA composition
    (store/load/atomic/reduction-ALU counts) to assign realistic MORI-EP / AllReduce
    warp roles within hardware CU wave slots (capped at 8 simulated waves/CTA while
    conserving full CTA payload).
    """
    raw_waves = max(1, int(waves_per_cta))
    sim_waves = max(1, min(8, raw_waves))

    n_st = sum(1 for o in real_ops if o.get("op") == "ST")
    n_ld = sum(1 for o in real_ops if o.get("op") == "LD")
    n_at = sum(1 for o in real_ops if o.get("op") == "ATOMIC")
    n_alu = sum(1 for o in real_ops if o.get("op") in ("ALU", "SFU", "MFMA", "LDS"))

    is_dispatch = comm_pattern == "alltoall_dispatch"
    is_combine = comm_pattern == "alltoall_combine"
    has_heavy_reduce = is_combine or ("allreduce" in comm_pattern) or (n_alu > max(8, (n_st + n_ld) * 2))

    if sim_waves == 1:
        roles = ["warp_sender"]
        counts = {"warp_sender": 1, "warp_signal": 0, "warp_receiver": 0, "warp_reducer": 0}
        mode = "single_wave_fused"
    elif sim_waves == 2:
        roles = ["warp_sender", "warp_receiver"]
        counts = {"warp_sender": 1, "warp_signal": 0, "warp_receiver": 1, "warp_reducer": 0}
        mode = "dual_role_producer_consumer"
    elif sim_waves == 3:
        if has_heavy_reduce:
            roles = ["warp_sender", "warp_signal", "warp_reducer"]
            counts = {"warp_sender": 1, "warp_signal": 1, "warp_receiver": 0, "warp_reducer": 1}
        else:
            roles = ["warp_sender", "warp_signal", "warp_receiver"]
            counts = {"warp_sender": 1, "warp_signal": 1, "warp_receiver": 1, "warp_reducer": 0}
        mode = "tri_role_warp_specialized"
    else:
        # 4..8 waves: full MORI EPv2 / AllReduce Warp Specialization
        n_sig = 1
        rem = sim_waves - n_sig
        if is_dispatch:
            # Dispatch is egress-heavy (token quant/pack + peer scatter) + async recv alignment
            n_send = max(1, int(math.ceil(rem * 0.55)))
            n_recv = max(1, rem - n_send)
            n_red = 0
        elif is_combine:
            # Combine balances peer scatter/gather with weighted fp8/bf16 token reduction
            n_red = max(1, rem // 3)
            rem2 = rem - n_red
            n_send = max(1, int(math.ceil(rem2 * 0.5)))
            n_recv = max(1, rem2 - n_send)
        else:
            # AllReduce 1-stage / 2-stage with fused RMSNorm + Quant epilogue
            n_red = max(1, rem // 3)
            rem2 = rem - n_red
            n_send = max(1, rem2 // 2)
            n_recv = max(1, rem2 - n_send)
        roles = (
            ["warp_sender"] * n_send
            + ["warp_signal"] * n_sig
            + ["warp_receiver"] * n_recv
            + ["warp_reducer"] * n_red
        )
        counts = {
            "warp_sender": n_send,
            "warp_signal": n_sig,
            "warp_receiver": n_recv,
            "warp_reducer": n_red,
        }
        mode = "mori_warp_specialized_4role" if has_heavy_reduce else "mori_warp_specialized_3role"

    return {
        "mode": mode,
        "raw_waves_per_cta": raw_waves,
        "sim_waves_per_cta": sim_waves,
        "wave_roles": roles,
        "role_counts": counts,
        "kernel_type": kernel_type,
        "co_isa_profile": {"st": n_st, "ld": n_ld, "atomic": n_at, "compute_alu": n_alu},
    }


def _xgmi_port_iod(local_gpu: int, peer_gpu: int, n_iods: int) -> int:
    """Unified physical peer-to-IOD mapping matching hsim_model.h xgmi_port_iod_n."""
    if n_iods <= 1 or peer_gpu == local_gpu:
        return 0
    pidx = (peer_gpu - 1) if peer_gpu > local_gpu else peer_gpu
    return (pidx // 2) % n_iods


def _iod_hop_dist(src_iod: int, dst_iod: int, n_iods: int) -> int:
    """Unified IOD hop distance matching hsim_model.h iod_hop_dist_n (2x2 Manhattan for 4 IODs)."""
    if src_iod == dst_iod or n_iods <= 1:
        return 0
    if n_iods == 4:
        return (1 if (src_iod & 1) != (dst_iod & 1) else 0) + (
            1 if ((src_iod >> 1) & 1) != ((dst_iod >> 1) & 1) else 0
        )
    diff = abs(src_iod - dst_iod)
    return min(diff, n_iods - diff)


def _xcd_affinity_peer_order(rank_r: int, num_gpus: int, src_iod: int, n_iods: int) -> List[int]:
    """Order peer GPUs so local-IOD direct xGMI peers come first, then nearest IOD hops."""
    return order_peers_by_xcd_affinity(rank_r, num_gpus, src_iod, n_iods)


def lift_comm_window_trace(
    *,
    spec: Dict[str, Any],
    out_htr_path: str,
    num_gpus: int,
    payload_bytes_per_rank: int,
    comm_stage_id: int = 0,
    peer_traffic_matrix: Optional[List[List[float]]] = None,
    rep_cta_per_xcd: bool = True,
    use_write_through_sync: bool = True,
    poll_cyc: int = 0,
) -> Dict[str, Any]:
    """Generate an XCD-aware, Warp-Specialized, per-XCD-representative-CTA `.htr` comm trace."""
    R = max(2, int(num_gpus))
    xcds_per_gpu = max(1, int(spec.get("xcds_per_gpu") or 8))
    n_iods = max(1, int(spec.get("n_iods") or 4))
    comm_pattern = str(spec.get("comm_pattern") or "alltoall_dispatch")
    co_path = str(spec.get("co_path") or "")
    co_basename = str(spec.get("co_basename") or "synthetic_fallback")
    total_ctas_per_rank = max(1, int(spec.get("ctas") or xcds_per_gpu))
    loop_iters = max(1, int(spec.get("loop_iters") or 4))

    os.makedirs(os.path.dirname(os.path.abspath(out_htr_path)), exist_ok=True)
    has_real_co = bool(co_path and os.path.isfile(co_path))
    if has_real_co:
        # Payload scaling is driven explicitly by full-CTA send/recv loops + io_scale;
        # parse the real `.co` with loop_iters=1 so prologue/epilogue reflect authentic
        # pack/quant/reduce ISA without multiplying nested scalar loops.
        meta, ops, _summary = parse_co_file_cached(
            co_path,
            loop_iters=1,
            is_allreduce=True,
            cfg_mode=True,
            primary_loop_only=False,
        )
    else:
        meta = {"kernel_name": spec.get("op_q", "comm"), "vgprs": 64, "sgprs": 32, "lds_bytes": 16384}
        ops = [
            {"op": "LD", "srd_id": 0, "imm_off": 0, "nlines": 2, "dst": 0, "s0": 2, "s1": -1, "mods": []},
            {"op": "WAITCNT", "vm": 0, "lg": -1},
            {"op": "ALU", "dst": 4, "s0": 0, "s1": 0},
            {"op": "ST", "srd_id": 1, "imm_off": 0, "nlines": 2, "s0": 4, "s1": -1, "mods": []},
            {"op": "WAITCNT", "vm": 0, "lg": -1},
            {"op": "EXIT"},
        ]

    vgprs = int(meta.get("vgprs", 64))
    sgprs = int(meta.get("sgprs", 32))
    lds_bytes = int(meta.get("lds_bytes", 16384))
    binding_mode = "real_co_warp_spec_xcd" if has_real_co else "synthetic_warp_spec_xcd"

    ws_plan = plan_warp_specialization(
        waves_per_cta=int(spec.get("waves_per_cta") or 4),
        comm_pattern=comm_pattern,
        real_ops=ops,
        kernel_type=str(spec.get("kernel_type") or ""),
    )
    wave_roles: List[str] = ws_plan["wave_roles"]
    role_counts: Dict[str, int] = ws_plan["role_counts"]
    n_send_w = max(1, int(role_counts.get("warp_sender", 1)))
    n_recv_w = max(1, int(role_counts.get("warp_receiver", 0) or role_counts.get("warp_reducer", 0) or 1))

    # Decide per-XCD representative CTA reduction:
    # Each active XCD instantiates 1 real CTA with io_scale = total_ctas_assigned_to_xcd.
    active_xcds = min(xcds_per_gpu, total_ctas_per_rank)
    use_rep_reduction = bool(rep_cta_per_xcd and total_ctas_per_rank > active_xcds)
    ctas_on_xcd: List[int] = [0] * active_xcds
    for u in range(total_ctas_per_rank):
        ctas_on_xcd[u % active_xcds] += 1
    sim_ctas_per_rank = active_xcds if use_rep_reduction else total_ctas_per_rank

    # Compute exact cache lines per real CTA per peer so total payload across all CTAs is conserved
    # when each representative CTA scales its remote IO by `io_scale = ctas_on_xcd[x]`.
    # For 2-stage AllReduce, total egress is 2*(R-1)/R * msg_bytes (RS + AG); split across 2 phases.
    eff_egress_bytes = int(payload_bytes_per_rank)
    if comm_pattern == "allreduce_2stage":
        eff_egress_bytes = max(LINE_BYTES * (R - 1), int(round(payload_bytes_per_rank * (R - 1.0) / float(R))))
    total_lines_per_rank = max(R - 1, int(math.ceil(max(LINE_BYTES, eff_egress_bytes) / float(LINE_BYTES))))
    # Divide across all real CTAs and all sender waves per CTA
    lines_per_cta_peer = max(1, int(math.ceil(total_lines_per_rank / float(max(1, total_ctas_per_rank * (R - 1))))))
    lines_per_send_wave_peer = max(1, int(math.ceil(lines_per_cta_peer / float(n_send_w))))
    lines_per_recv_wave_peer = max(1, int(math.ceil(lines_per_cta_peer / float(n_recv_w))))

    send_inst_lines = min(32, lines_per_send_wave_peer)
    send_repeat = max(1, int(math.ceil(lines_per_send_wave_peer / float(send_inst_lines))))
    recv_inst_lines = min(32, lines_per_recv_wave_peer)
    recv_repeat = max(1, int(math.ceil(lines_per_recv_wave_peer / float(recv_inst_lines))))

    # Partition real `.co` instructions into prologue (pack/quant) & epilogue (reduce/writeback)
    comm_ir = (
        _build_comm_ir_for_binding(ops, co_path, co_basename, str(spec.get("op_q") or comm_pattern), meta)
        if has_real_co
        else None
    )
    spin_cbrs = _detect_spin_wait_backedges(ops)
    sync_structure = classify_sync_structure(ops, comm_ir if isinstance(comm_ir, dict) else None)
    loop_trip_overrides = normalize_nested_loop_cbrs(ops) if has_real_co else {}
    barrier_prob_cbrs = set(find_barrier_spanning_prob_cbrs(ops)) if has_real_co else set()
    wait_op_indices = set(sync_structure.wait_op_indices) if sync_structure.wait_op_indices else set(spin_cbrs.keys())
    dropped_branch_ops = 0

    first_atomic_idx = next((i for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC"), -1)
    first_spin_idx = min(spin_cbrs.keys()) if spin_cbrs else -1
    split_idx = first_spin_idx if first_spin_idx >= 0 else (first_atomic_idx if first_atomic_idx >= 0 else len(ops) // 2)
    pre_ops = [ins for ins in ops[:split_idx] if ins.get("op") != "EXIT"]
    post_ops = [ins for ins in ops[split_idx:] if ins.get("op") != "EXIT"]
    pre_labels = {str(ins.get("name", "")) for ins in pre_ops if ins.get("op") == "LABEL"}
    post_labels = {str(ins.get("name", "")) for ins in post_ops if ins.get("op") == "LABEL"}

    sync_fence = "FENCE scope=system sem=rel" if use_write_through_sync else "FENCE scope=agent sem=rel"
    acq_fence = "FENCE scope=system sem=acq"
    store_mod = "sc1" if use_write_through_sync else "sc0"
    poll_attr = f" poll={int(poll_cyc)}" if int(poll_cyc) > 0 else ""

    # Aligned (src_rank, dst_rank) symmetric-heap layout + split token/metadata tail:
    # Each sender rank `src` owns slot `src` inside destination rank `dst`'s symmetric heap,
    # and every WG `u_idx` shares the same `wg_stride_bytes` across sender and receiver so
    # rank `dst`'s local payload/metadata reads hit the exact MALL cache lines warmed by `src`.
    max_peer_lines = max(n_send_w * send_repeat * 32, n_recv_w * recv_repeat * 32)
    slot_lines = max(64, max_peer_lines + 16)
    slot_stride_bytes = slot_lines * LINE_BYTES
    meta_rel_bytes = (slot_lines - 4) * LINE_BYTES
    wg_stride_bytes = R * slot_stride_bytes
    stage_sym_stride = comm_stage_id * max(0x400000, (sim_ctas_per_rank + 1) * wg_stride_bytes)

    # Per-(dst, src) control-plane flags + WG-local warp-specialization handoff flags:
    # 16KB per (dst, src) supports up to 127 distinct CTA flag_off slots without overlap.
    stage_flag_stride = (comm_stage_id + 1) * 0x800000

    def _flag_base(dst_r: int, src_r: int) -> int:
        return FLAG_BASE + stage_flag_stride + (dst_r * 0x40000) + (src_r * 0x4000)

    def _local_recv_done_base(rank_r: int) -> int:
        return FLAG_BASE + stage_flag_stride + (R * 0x40000) + (rank_r * 0x4000)

    def _emit_local_real_slice(
        f,
        slice_ops: Sequence[Dict[str, Any]],
        valid_labels: set,
        rank_r: int,
        is_post: bool,
        count_dropped: bool = False,
    ) -> int:
        nonlocal dropped_branch_ops
        emitted = 0
        base_off = split_idx if is_post else 0
        for idx_s, ins in enumerate(slice_ops):
            op = ins.get("op", "")
            g_idx = idx_s + base_off
            if op in ("BARRIER", "BAR"):
                # Specialized warp roles synchronize strictly via causal warp-handoff events
                continue
            if op in ("BR", "CBR"):
                tgt = str(ins.get("target", ""))
                if tgt not in valid_labels:
                    if count_dropped:
                        dropped_branch_ops += 1
                    continue
                if is_post and g_idx in wait_op_indices:
                    continue
            if op in ("LD", "ST", "ASYNC", "ATOMIC"):
                # Keep local prologue/epilogue memory accesses on local rank HBM/L2;
                # remote peer data movement is emitted explicitly with XCD-affinity & full payload.
                if op == "ATOMIC":
                    continue
                imm = int(ins.get("imm_off", 0)) & 0xFFFF
                nlines = max(1, min(8, int(ins.get("nlines", 1))))
                pb = _pc_bytes_suffix(ins)
                base = (ACT_CHAIN_BASE + (0x100000 if (is_post and op == "ST") else 0)) + imm
                grp = 1 if (is_post and op == "ST") else 0
                grp_attr = f" grp={grp}" if grp != 0 else ""
                if op == "ST":
                    f.write(f"ST 0x{base:x} {nlines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))} peer={rank_r}{grp_attr}{pb}\n")
                elif op == "ASYNC":
                    f.write(f"ASYNC 0x{base:x} {nlines} peer={rank_r}{grp_attr}{pb}\n")
                else:
                    f.write(f"LD 0x{base:x} {nlines} {int(ins.get('dst', -1))} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))} peer={rank_r}{grp_attr}{pb}\n")
                emitted += 1
            else:
                fmt_ins = ins
                if op == "CBR":
                    if g_idx in barrier_prob_cbrs:
                        fmt_ins = {**ins, "prob": 0.0}
                    elif ins.get("mode") == "loop" and g_idx in loop_trip_overrides:
                        fmt_ins = {**ins, "trip": loop_trip_overrides[g_idx]}
                line = _format_non_mem_inst(fmt_ins)
                if line:
                    f.write(line + "\n")
                    emitted += 1
        return emitted

    def _peer_weight(src_r: int, dst_r: int) -> Tuple[float, float]:
        """Return (raw_weight, normalized_ratio) for traffic src_r -> dst_r."""
        if not (peer_traffic_matrix and src_r < len(peer_traffic_matrix)):
            return 1.0, 1.0
        row = peer_traffic_matrix[src_r]
        peers_src = [p for p in range(R) if p != src_r]
        pos_vals = [float(row[p]) for p in peers_src if p < len(row) and float(row[p]) > 0.0]
        mean_w = max(1e-6, sum(pos_vals) / float(max(1, len(pos_vals)))) if pos_vals else 1.0
        raw = float(row[dst_r]) if dst_r < len(row) else 0.0
        if raw <= 0.0:
            return 0.0, 0.0
        return raw, max(0.35, min(3.0, raw / mean_w))

    lifted_peer_ops = 0
    lifted_signal_ops = 0
    lifted_spin_waits = 0
    has_signal_warp = role_counts.get("warp_signal", 0) > 0
    has_receiver_warp = role_counts.get("warp_receiver", 0) > 0
    has_reducer_warp = role_counts.get("warp_reducer", 0) > 0
    one_sided_push = comm_pattern in ("alltoall_dispatch", "alltoall_combine")

    with open(out_htr_path, "w", encoding="utf-8") as f:
        f.write(
            f"# HeteroSim Comm-Window v3 (XCD-IOD + RepCTA + WarpSpec + DecoupledDataCtrl): {spec.get('op_q')} "
            f"(co={co_basename}, gpus={R}, pattern={comm_pattern}, payload={payload_bytes_per_rank}B/rank, "
            f"total_ctas={total_ctas_per_rank}, sim_ctas={sim_ctas_per_rank}, "
            f"warp_spec={ws_plan['mode']}, binding={binding_mode}, wait_mode={'poll' if int(poll_cyc) > 0 else 'event'})\n"
        )
        # Emit per-(rank, src_iod) specialized warp templates so peer issue order respects XCD->IOD affinity!
        for r in range(R):
            local_send_done_base = _flag_base(r, r)
            local_send_done_va = (r << GPU_SHIFT) | local_send_done_base
            local_recv_done_base = _local_recv_done_base(r)
            local_recv_done_va = (r << GPU_SHIFT) | local_recv_done_base

            for src_iod in range(n_iods):
                peers_ord = _xcd_affinity_peer_order(r, R, src_iod, n_iods)
                sym_off_tx = SYMM_HEAP_BASE + stage_sym_stride + (r * slot_stride_bytes)
                meta_off_tx = sym_off_tx + meta_rel_bytes

                # 1. Sender / Producer Warp Template (Data Plane -> Release Fence -> Wait -> Local/Peer Signal)
                f.write(f"TEMPLATE cw_r{r}_iod{src_iod}_sender\n")
                f.write("PHASE warp_sender\n")
                _emit_local_real_slice(f, pre_ops, pre_labels, r, is_post=False, count_dropped=(r == 0 and src_iod == 0))
                active_tx_peers: List[Tuple[int, int]] = []
                for peer in peers_ord:
                    raw_w, w_mult = _peer_weight(r, peer)
                    if raw_w <= 0.0:
                        continue
                    p_lines = max(1, min(32, int(round(send_inst_lines * w_mult))))
                    active_tx_peers.append((peer, p_lines))
                if active_tx_peers:
                    if send_repeat > 1:
                        f.write(f"LOOP {send_repeat} {send_inst_lines * LINE_BYTES}\n")
                    for peer, p_lines in active_tx_peers:
                        # Token payload write into receiver's aligned slot(src=r)
                        f.write(f"ST 0x{sym_off_tx:x} {p_lines} {store_mod} peer={peer} vc=bulk grp=2\n")
                        if src_iod == 0:
                            lifted_peer_ops += 1
                    if send_repeat > 1:
                        f.write("ENDLOOP\n")
                    # Compact metadata (idx / weights / scales) write into receiver's aligned slot tail
                    for peer, p_lines in active_tx_peers:
                        meta_lines = 2 if p_lines >= 16 else 1
                        f.write(f"ST 0x{meta_off_tx:x} {meta_lines} sc1 peer={peer} vc=lat grp=2\n")
                # Release fence + drain guarantees payload & metadata visibility before any flag update
                f.write(f"{sync_fence}\n")
                f.write("WAITCNT 0 -1\n")
                if has_signal_warp:
                    # Notify WG's warp_signal without stalling warp_receiver (full-duplex TX+RX!)
                    f.write(
                        f"ATOMIC 0x{local_send_done_base:x} 1 sc0 op=add dtype=i32 scope=wg "
                        f"peer={r} signal=1 vc=lat\n"
                    )
                    f.write("WAITCNT 0 -1\n")
                else:
                    # Control-plane per-sender flag write (count + 1 encoding; always sent even if count == 0)
                    for peer in peers_ord:
                        flag_peer_base = _flag_base(peer, r)
                        f.write(
                            f"ATOMIC 0x{flag_peer_base:x} 1 sc1 op=add dtype=i32 scope=system "
                            f"peer={peer} signal=1 vc=lat\n"
                        )
                        if src_iod == 0:
                            lifted_signal_ops += 1
                    f.write("WAITCNT 0 -1\n")
                if len(wave_roles) == 1:
                    # Single-wave fallback: per-sender event wait -> acquire -> clear flag -> matched read
                    for peer in peers_ord:
                        flag_in_base = _flag_base(r, peer)
                        flag_in_va = (r << GPU_SHIFT) | flag_in_base
                        spin_lbl = f"spin_s_{comm_stage_id}_{r}_{src_iod}_{peer}"
                        f.write(f"LABEL {spin_lbl}\n")
                        f.write(f"CBR {spin_lbl} wait=0x{flag_in_va:x} until=1 op=ge{poll_attr}\n")
                        if src_iod == 0:
                            lifted_spin_waits += 1
                        f.write(f"{acq_fence}\n")
                        f.write(f"ST 0x{flag_in_base:x} 1 sc1 peer={r} signal=0 vc=lat\n")
                        in_raw, in_mult = _peer_weight(peer, r)
                        if in_raw > 0.0:
                            p_lines_in = max(1, min(32, int(round(recv_inst_lines * in_mult))))
                            sym_off_rx = SYMM_HEAP_BASE + stage_sym_stride + (peer * slot_stride_bytes)
                            meta_off_rx = sym_off_rx + meta_rel_bytes
                            meta_lines = 2 if p_lines_in >= 16 else 1
                            rx_peer = r if one_sided_push else peer
                            rx_vc = "" if one_sided_push else " vc=bulk"
                            f.write(f"LD 0x{meta_off_rx:x} {meta_lines} sc0 peer={rx_peer} grp=2\n")
                            if recv_repeat > 1:
                                f.write(f"LOOP {recv_repeat} {recv_inst_lines * LINE_BYTES}\n")
                            f.write(f"LD 0x{sym_off_rx:x} {p_lines_in} sc0 peer={rx_peer}{rx_vc} grp=2\n")
                            if recv_repeat > 1:
                                f.write("ENDLOOP\n")
                    f.write("WAITCNT 0 -1\n")
                    _emit_local_real_slice(f, post_ops, post_labels, r, is_post=True, count_dropped=(r == 0 and src_iod == 0))
                f.write("EXIT\nENDTEMPLATE\n")

                # 2. Signal / Control Warp Template (waits ONLY for local warp_sender, never blocks receiver)
                if has_signal_warp:
                    f.write(f"TEMPLATE cw_r{r}_iod{src_iod}_signal\n")
                    f.write("PHASE warp_signal\n")
                    sig_lbl = f"spin_sig_{comm_stage_id}_{r}_{src_iod}"
                    f.write(f"LABEL {sig_lbl}\n")
                    f.write(f"CBR {sig_lbl} wait=0x{local_send_done_va:x} until={n_send_w} op=ge\n")
                    f.write(f"ST 0x{local_send_done_base:x} 1 sc0 peer={r} signal=0 vc=lat\n")
                    for peer in peers_ord:
                        flag_peer_base = _flag_base(peer, r)
                        f.write(
                            f"ATOMIC 0x{flag_peer_base:x} 1 sc1 op=add dtype=i32 scope=system "
                            f"peer={peer} signal=1 vc=lat\n"
                        )
                        if src_iod == 0:
                            lifted_signal_ops += 1
                    f.write("WAITCNT 0 -1\n")
                    f.write("EXIT\nENDTEMPLATE\n")

                def _emit_per_sender_receive(f_out, lbl_prefix: str) -> None:
                    nonlocal lifted_spin_waits, lifted_peer_ops
                    # Pipelined per-sender receive: consume each peer as soon as its one-way flag arrives
                    for peer in peers_ord:
                        flag_in_base = _flag_base(r, peer)
                        flag_in_va = (r << GPU_SHIFT) | flag_in_base
                        spin_lbl = f"{lbl_prefix}_{comm_stage_id}_{r}_{src_iod}_{peer}"
                        f_out.write(f"LABEL {spin_lbl}\n")
                        f_out.write(f"CBR {spin_lbl} wait=0x{flag_in_va:x} until=1 op=ge{poll_attr}\n")
                        if src_iod == 0:
                            lifted_spin_waits += 1
                        # Acquire fence (invalidates stale L1) + clear flag slot back to 0
                        f_out.write(f"{acq_fence}\n")
                        f_out.write(f"ST 0x{flag_in_base:x} 1 sc1 peer={r} signal=0 vc=lat\n")
                        # Early-exit when count == 0 (0 routed tokens from this sender)
                        in_raw, in_mult = _peer_weight(peer, r)
                        if in_raw <= 0.0:
                            continue
                        p_lines_in = max(1, min(32, int(round(recv_inst_lines * in_mult))))
                        sym_off_rx = SYMM_HEAP_BASE + stage_sym_stride + (peer * slot_stride_bytes)
                        meta_off_rx = sym_off_rx + meta_rel_bytes
                        meta_lines = 2 if p_lines_in >= 16 else 1
                        if one_sided_push:
                            # One-sided push (MORI EP dispatch/combine): read arrived metadata & tokens locally
                            # from aligned slot(src=peer), hitting destination MALL lines warmed by peer's ST.
                            f_out.write(f"LD 0x{meta_off_rx:x} {meta_lines} sc0 peer={r} grp=2\n")
                            if recv_repeat > 1:
                                f_out.write(f"LOOP {recv_repeat} {recv_inst_lines * LINE_BYTES}\n")
                            f_out.write(f"LD 0x{sym_off_rx:x} {p_lines_in} sc0 peer={r} grp=2\n")
                            if recv_repeat > 1:
                                f_out.write("ENDLOOP\n")
                        else:
                            # AllReduce pull gather from peer symmetric heap
                            f_out.write(f"LD 0x{meta_off_rx:x} {meta_lines} sc0 peer={peer} vc=lat grp=2\n")
                            if recv_repeat > 1:
                                f_out.write(f"LOOP {recv_repeat} {recv_inst_lines * LINE_BYTES}\n")
                            f_out.write(f"LD 0x{sym_off_rx:x} {p_lines_in} sc0 peer={peer} vc=bulk grp=2\n")
                            if recv_repeat > 1:
                                f_out.write("ENDLOOP\n")
                            if src_iod == 0:
                                lifted_peer_ops += 1

                # 3. Receiver / Consumer Warp Template (CONCURRENT with sender from cycle 0 — NO entry BARRIER!)
                if has_receiver_warp:
                    f.write(f"TEMPLATE cw_r{r}_iod{src_iod}_receiver\n")
                    f.write("PHASE warp_receiver\n")
                    _emit_per_sender_receive(f, "spin_r")
                    f.write("WAITCNT 0 -1\n")
                    if comm_pattern == "allreduce_2stage":
                        # Stage 2 AllGather broadcast
                        ag_off = SYMM_HEAP_BASE + stage_sym_stride + (r * slot_stride_bytes)
                        for peer in peers_ord:
                            f.write(f"ST 0x{ag_off:x} {recv_inst_lines} {store_mod} peer={peer} vc=bulk grp=2\n")
                        f.write(f"{sync_fence}\n")
                        f.write("WAITCNT 0 -1\n")
                    if has_reducer_warp:
                        f.write(
                            f"ATOMIC 0x{local_recv_done_base:x} 1 sc0 op=add dtype=i32 scope=wg "
                            f"peer={r} signal=1 vc=lat\n"
                        )
                        f.write("WAITCNT 0 -1\n")
                    else:
                        f.write("PHASE warp_reducer\n")
                        _emit_local_real_slice(f, post_ops, post_labels, r, is_post=True, count_dropped=(r == 0 and src_iod == 0))
                        f.write("WAITCNT 0 -1\n")
                    f.write("EXIT\nENDTEMPLATE\n")

                # 4. Reducer / Epilogue Warp Template (Combine / Fused AllReduce)
                if has_reducer_warp:
                    f.write(f"TEMPLATE cw_r{r}_iod{src_iod}_reducer\n")
                    f.write("PHASE warp_reducer\n")
                    if has_receiver_warp:
                        red_lbl = f"spin_red_{comm_stage_id}_{r}_{src_iod}"
                        f.write(f"LABEL {red_lbl}\n")
                        f.write(f"CBR {red_lbl} wait=0x{local_recv_done_va:x} until={n_recv_w} op=ge\n")
                        f.write(f"ST 0x{local_recv_done_base:x} 1 sc0 peer={r} signal=0 vc=lat\n")
                    else:
                        _emit_per_sender_receive(f, "spin_red")
                        f.write("WAITCNT 0 -1\n")
                    _emit_local_real_slice(f, post_ops, post_labels, r, is_post=True, count_dropped=(r == 0 and src_iod == 0))
                    f.write("WAITCNT 0 -1\n")
                    f.write("EXIT\nENDTEMPLATE\n")

        # Instantiate Workgroups across XCDs:
        # Either 1 representative CTA per XCD with `io_scale = ctas_on_xcd[x]`, or full CTAs.
        role_tpl_suffix = {
            "warp_sender": "sender",
            "warp_signal": "signal",
            "warp_receiver": "receiver",
            "warp_reducer": "reducer",
        }
        for r in range(R):
            if use_rep_reduction:
                wg_iter = [(x, x, float(max(1, ctas_on_xcd[x]))) for x in range(active_xcds)]
            else:
                wg_iter = [(u, u % xcds_per_gpu, 1.0) for u in range(total_ctas_per_rank)]
            for u_idx, x, io_scale in wg_iter:
                src_iod = (x * n_iods) // xcds_per_gpu
                f.write(
                    f"WG gpu={r} xcd={x} vgprs={vgprs} sgprs={sgprs} lds={lds_bytes} "
                    f"granularity=fine io_scale={io_scale:.3f}\n"
                )
                flag_off = (u_idx + 1) * LINE_BYTES
                # All waves in WG `u_idx` share base `wg_base_off` so sender WG `u_idx` on rank A
                # and receiver WG `u_idx` on rank B hit the exact same MALL cache lines!
                wg_base_off = u_idx * wg_stride_bytes
                send_w_seen = 0
                recv_w_seen = 0
                for w_idx, w_role in enumerate(wave_roles):
                    suf = role_tpl_suffix[w_role]
                    act_off = ((u_idx * len(wave_roles) + w_idx) * 4) * LINE_BYTES
                    if w_role == "warp_sender":
                        sub_off = send_w_seen * send_repeat * send_inst_lines * LINE_BYTES
                        send_w_seen += 1
                    elif w_role == "warp_receiver":
                        sub_off = recv_w_seen * recv_repeat * recv_inst_lines * LINE_BYTES
                        recv_w_seen += 1
                    else:
                        sub_off = 0
                    sym_wg_off = wg_base_off + sub_off
                    f.write(
                        f"  WAVE_FROM cw_r{r}_iod{src_iod}_{suf} off0=0x{act_off:x} "
                        f"off1=0x{act_off:x} off2=0x{sym_wg_off:x} flag_off=0x{flag_off:x}\n"
                    )
                f.write("ENDWG\n")

    with open(out_htr_path, "r", encoding="utf-8") as _hf:
        _emitted_lines = _hf.read().splitlines()
    contract = audit_comm_htr_contract(
        _emitted_lines,
        comm_ir=comm_ir,
        dropped_branch_ops=dropped_branch_ops,
        replaced_spin_cbrs=len(wait_op_indices),
        strict=False,
    )
    binding_check = {
        "schema": "hsim.binding_check.v2",
        "frontend": "unified_co_backbone_v1",
        "ok": bool(contract.ok),
        "plan_id": "comm_window_warp_spec_v3",
        "whole_binary": False,
        "dropped_branch_ops": int(dropped_branch_ops),
        "replaced_spin_cbrs": len(wait_op_indices),
        "unmatched_spin_cbrs": list(sync_structure.unmatched_spin_cbrs),
        "wait_binding_source": sync_structure.wait_source,
        "sync_kind": sync_structure.kind,
        "normalized_loop_cbrs": sum(
            1 for i, t in loop_trip_overrides.items()
            if int(t) != int(ops[i].get("trip", 1) or 1)
        ),
        "uniformized_barrier_cbrs": sorted(barrier_prob_cbrs),
        "comm_ir": ({
            "schema": comm_ir.get("schema"),
            "provenance": comm_ir.get("provenance"),
            "confidence": comm_ir.get("confidence"),
            "annotation_count": len(comm_ir.get("annotations") or []),
            "unresolved_count": len(comm_ir.get("unresolved_mem_ops") or []),
            "folded_wait_count": len(comm_ir.get("folded_waits") or []),
            "source": (comm_ir.get("binding_meta") or {}).get("source", "same_ops_route_a"),
        } if isinstance(comm_ir, dict) else None),
        "contract": contract.to_dict(),
        "note": "comm_window strips real .co peer ops into warp-specialized XCD-IOD aligned templates while retaining prologue/epilogue ISA",
    }

    return {
        "name": str(spec.get("op_q") or comm_pattern),
        "role": "comm",
        "frontend": "unified_co_backbone_v1",
        "co_source": co_basename,
        "co_source_kind": str(spec.get("co_source_kind") or ""),
        "binding_mode": binding_mode,
        "binding_check": binding_check,
        "trace_path": out_htr_path,
        "comm_pattern": comm_pattern,
        "payload_bytes_per_rank": int(payload_bytes_per_rank),
        "total_ctas_per_rank": int(total_ctas_per_rank),
        "sim_ctas_per_rank": int(sim_ctas_per_rank),
        "rep_cta_reduction_active": bool(use_rep_reduction),
        "cta_reduction_factor": round(float(total_ctas_per_rank) / float(max(1, sim_ctas_per_rank)), 2),
        "xcds_per_gpu": int(xcds_per_gpu),
        "n_iods": int(n_iods),
        "warp_specialization": ws_plan,
        "lifted_peer_ops": lifted_peer_ops,
        "lifted_signal_ops": lifted_signal_ops,
        "lifted_spin_waits": lifted_spin_waits,
        "real_inst_count": len(ops),
        "wait_mode": "poll" if int(poll_cyc) > 0 else "event",
        "per_sender_pipelining": True,
        "aligned_sym_slots": True,
        "full_duplex_concurrent_rx_tx": True,
    }


def _summarize_xcd_io(xcd_rows: Sequence[Dict[str, Any]], n_iods: int) -> Dict[str, Any]:
    """Aggregate per-XCD and per-IOD local vs cross-IOD hop & egress port queue metrics."""
    if not xcd_rows:
        return {
            "enabled": False,
            "n_iods": n_iods,
            "total_reqs": 0,
            "local_iod_reqs": 0,
            "cross_iod_reqs": 0,
            "local_iod_pct": 0.0,
            "total_tx_bytes": 0,
            "avg_hop_us_per_gpu": 0.0,
            "avg_iod_queue_us_per_gpu": 0.0,
            "by_iod": [],
            "by_xcd": [],
        }
    gpus = sorted({int(r.get("gpu", 0)) for r in xcd_rows})
    n_g = max(1, len(gpus))
    tot_req = sum(int(r.get("total_reqs", 0)) for r in xcd_rows)
    loc_req = sum(int(r.get("local_iod_reqs", 0)) for r in xcd_rows)
    crs_req = sum(int(r.get("cross_iod_reqs", 0)) for r in xcd_rows)
    tot_tx = sum(int(r.get("tx_bytes", 0)) for r in xcd_rows)
    tot_hop_us = sum(float(r.get("hop_us", 0.0)) for r in xcd_rows)
    tot_iq_us = sum(float(r.get("iod_queue_us", 0.0)) for r in xcd_rows)

    by_iod_map: Dict[int, Dict[str, Any]] = {}
    by_xcd_map: Dict[int, Dict[str, Any]] = {}
    for r in xcd_rows:
        iod = int(r.get("src_iod", 0))
        xcd = int(r.get("xcd", 0))
        for mp, key in ((by_iod_map, iod), (by_xcd_map, xcd)):
            b = mp.setdefault(key, {
                "id": key, "src_iod": iod, "total_reqs": 0, "local_iod_reqs": 0,
                "cross_iod_reqs": 0, "tx_bytes": 0, "hop_us": 0.0, "iod_queue_us": 0.0,
            })
            b["total_reqs"] += int(r.get("total_reqs", 0))
            b["local_iod_reqs"] += int(r.get("local_iod_reqs", 0))
            b["cross_iod_reqs"] += int(r.get("cross_iod_reqs", 0))
            b["tx_bytes"] += int(r.get("tx_bytes", 0))
            b["hop_us"] += float(r.get("hop_us", 0.0))
            b["iod_queue_us"] += float(r.get("iod_queue_us", 0.0))

    def _fmt_buckets(mp: Dict[int, Dict[str, Any]], id_key: str) -> List[Dict[str, Any]]:
        out = []
        for k in sorted(mp.keys()):
            b = mp[k]
            tr = max(1, b["total_reqs"])
            out.append({
                id_key: k,
                "src_iod": b["src_iod"],
                "total_reqs": b["total_reqs"],
                "local_iod_reqs": b["local_iod_reqs"],
                "cross_iod_reqs": b["cross_iod_reqs"],
                "local_iod_pct": round(100.0 * b["local_iod_reqs"] / float(tr), 1),
                "tx_mb": round(b["tx_bytes"] / (1024.0 * 1024.0), 4),
                "avg_hop_us": round(b["hop_us"] / float(tr), 4),
                "avg_iod_queue_us": round(b["iod_queue_us"] / float(tr), 4),
                "total_iod_queue_us": round(b["iod_queue_us"] / float(n_g), 2),
            })
        return out

    return {
        "enabled": True,
        "n_iods": n_iods,
        "total_reqs": tot_req,
        "local_iod_reqs": loc_req,
        "cross_iod_reqs": crs_req,
        "local_iod_pct": round(100.0 * loc_req / float(max(1, tot_req)), 1),
        "total_tx_bytes": tot_tx,
        "avg_hop_us_per_req": round(tot_hop_us / float(max(1, tot_req)), 4),
        "avg_iod_queue_us_per_req": round(tot_iq_us / float(max(1, tot_req)), 4),
        "avg_hop_us_per_gpu": round(tot_hop_us / float(n_g), 4),
        "avg_iod_queue_us_per_gpu": round(tot_iq_us / float(n_g), 2),
        "by_iod": _fmt_buckets(by_iod_map, "iod"),
        "by_xcd": _fmt_buckets(by_xcd_map, "xcd"),
    }


def _summarize_warp_phases(
    phase_rows: Sequence[Dict[str, Any]],
    num_gpus: int,
    *,
    role_waves_per_gpu: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Summarize Warp Specialization role durations & wait times from engine `phases[]`."""
    by_name: Dict[str, Dict[str, Any]] = {}
    for p in phase_rows:
        name = str(p.get("name") or "")
        if not name:
            continue
        b = by_name.setdefault(name, {
            "role": name, "gpus": 0, "dur_us_sum": 0.0, "max_dur_us": 0.0,
            "ev_wait_us_sum": 0.0, "insts": 0, "min_start_us": 1e18, "max_end_us": 0.0,
        })
        dur = float(p.get("dur_us", 0.0) or 0.0)
        evw = float(p.get("ev_wait_us", 0.0) or 0.0)
        b["gpus"] += 1
        b["dur_us_sum"] += dur
        b["max_dur_us"] = max(b["max_dur_us"], dur)
        b["ev_wait_us_sum"] += evw
        b["insts"] += int(p.get("insts", 0) or 0)
        b["min_start_us"] = min(b["min_start_us"], float(p.get("start_us", 0.0) or 0.0))
        b["max_end_us"] = max(b["max_end_us"], float(p.get("end_us", 0.0) or 0.0))

    order = ("warp_sender", "warp_signal", "warp_receiver", "warp_reducer")
    out: List[Dict[str, Any]] = []
    for name in sorted(by_name.keys(), key=lambda n: (order.index(n) if n in order else 99, n)):
        b = by_name[name]
        cnt = max(1, b["gpus"])
        avg_dur = b["dur_us_sum"] / float(cnt)
        wpg = max(1, int((role_waves_per_gpu or {}).get(name, 1) or 1))
        # Normalize summed wave ev_wait_us by concurrent waves of this role per GPU, capped at wall dur
        avg_wait = min(avg_dur, (b["ev_wait_us_sum"] / float(cnt)) / float(wpg))
        out.append({
            "role": name,
            "avg_dur_us": round(avg_dur, 4),
            "max_dur_us": round(b["max_dur_us"], 4),
            "avg_ev_wait_us": round(avg_wait, 4),
            "active_exec_us": round(max(0.0, avg_dur - avg_wait), 4),
            "start_us": round(0.0 if b["min_start_us"] > 1e17 else b["min_start_us"], 4),
            "end_us": round(b["max_end_us"], 4),
            "insts": int(b["insts"]),
        })
    return out


def run_comm_window_lockstep(
    *,
    spec: Dict[str, Any],
    num_gpus: int,
    gpus_per_node: int = 8,
    payload_bytes_per_rank: int = 65536,
    arrival_offsets_us: Optional[Sequence[float]] = None,
    peer_traffic_matrix: Optional[List[List[float]]] = None,
    fidelity: str = "cycle",
    threads: int = 4,
    rep_cta_per_xcd: bool = True,
    out_dir: str = "",
    bin_path: str = "",
    cal_file: str = "",
    no_cal: bool = False,
    trace_path_override: str = "",
    lifted_meta_override: Optional[Dict[str, Any]] = None,
    routes_path_override: str = "",
) -> Dict[str, Any]:
    """Execute a single global-clock N-GPU communication window in `heterosim_cpu`."""
    R = max(2, int(num_gpus))
    t0 = time.perf_counter()
    freq_ghz = 2.1 if spec.get("gfx_arch") == "gfx942" else 2.2
    raw_offs = [max(0.0, float(x)) for x in (arrival_offsets_us or [0.0] * R)]
    if len(raw_offs) < R:
        raw_offs = raw_offs + [0.0] * (R - len(raw_offs))
    else:
        raw_offs = raw_offs[:R]
    a_min = min(raw_offs)
    rel_offs_us = [x - a_min for x in raw_offs]
    offs_cyc = [int(round(x * freq_ghz * 1000.0)) for x in rel_offs_us]

    tmp_ctx = None
    work_dir = out_dir
    if not work_dir:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="hsim_cw_")
        work_dir = tmp_ctx.name
    os.makedirs(work_dir, exist_ok=True)

    try:
        routes_path = routes_path_override or os.path.join(work_dir, "cw_fabric_routes.json")
        if not os.path.isfile(routes_path):
            write_lockstep_fabric_routes(
                routes_path,
                gpu_arch=str(spec.get("topo_arch") or "mi300x"),
                num_gpus=R,
                gpus_per_node=min(int(gpus_per_node or 8), R),
                qos_vc_isolation=True,
            )

        if trace_path_override and os.path.isfile(trace_path_override) and lifted_meta_override:
            htr_path = trace_path_override
            lifted = dict(lifted_meta_override)
        else:
            htr_path = os.path.join(work_dir, f"cw_{spec.get('op_q', 'comm')}.htr")
            lifted = lift_comm_window_trace(
                spec=spec,
                out_htr_path=htr_path,
                num_gpus=R,
                payload_bytes_per_rank=int(payload_bytes_per_rank),
                peer_traffic_matrix=peer_traffic_matrix,
                rep_cta_per_xcd=rep_cta_per_xcd,
            )

        manifest_path = os.path.join(work_dir, "cw_manifest.json")
        out_json = os.path.join(work_dir, "cw_engine_out.json")
        manifest = {
            "schema": "hsim.lockstep_manifest.v1",
            "mode": "comm_window",
            "gpus": R,
            "kernels": [
                {
                    "name": lifted["name"],
                    "role": "comm",
                    "co_source": lifted["co_source"],
                    "binding_mode": lifted["binding_mode"],
                    "trace": htr_path,
                    "arrival_offset_cyc_by_gpu": offs_cyc,
                    "start_delay_cyc": 0,
                    "launch_cyc": 0,
                    "flush_l1": True,
                    "flush_l2": False,
                }
            ],
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        exe = resolve_heterosim_binary(bin_path)
        n_iods = int(spec.get("n_iods") or 4)
        cmd = [
            exe,
            "--arch", str(spec.get("micro_preset") or "mi300x-hf"),
            "--gpus", str(R),
            "--fidelity", "cycle" if str(fidelity).lower() == "cycle" else "fast",
            "--lockstep-manifest", manifest_path,
            "--lockstep-out", out_json,
            "--fabric-topology", routes_path,
            "--nuna-iods", str(n_iods),
            "--nuna-port-hash", "2",
            "--nuna-iod-queue", "1",
            "--remote-lat-stats", "1",
        ]
        if int(threads or 0) > 0:
            cmd += ["--threads", str(int(threads))]
        if no_cal:
            cmd.append("--no-cal")
        elif cal_file and os.path.isfile(cal_file):
            cmd += ["--cal-file", cal_file]

        env = os.environ.copy()
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"heterosim_cpu comm_window exited {proc.returncode}: {proc.stderr.strip()[:400]}")

        with open(out_json, "r", encoding="utf-8") as f:
            eng = json.load(f)

        recs = sorted(eng.get("records") or [], key=lambda r: int(r.get("gpu_id", 0)))
        starts_us = [float(r.get("start_us", 0.0)) for r in recs] or [0.0] * R
        ends_us = [float(r.get("end_us", 0.0)) for r in recs] or [0.0] * R
        durs_us = [max(0.0, e - s) for s, e in zip(starts_us, ends_us)]
        sorted_ends = sorted(ends_us)
        med_end = sorted_ends[len(sorted_ends) // 2]
        finish_tail_us = max(0.0, max(ends_us) - med_end)
        arrival_skew_us = max(starts_us) - min(starts_us)
        f_eff = float(eng.get("effective_freq_ghz") or eng.get("freq_ghz") or freq_ghz)

        xcd_summary = _summarize_xcd_io(eng.get("xcd_io_stats") or [], n_iods=n_iods)
        sim_ctas = max(1, int(lifted.get("sim_ctas_per_rank", 1) or 1))
        rc = (lifted.get("warp_specialization") or {}).get("role_counts") or {}
        role_waves_per_gpu = {
            k: max(1, int(v or 0) * sim_ctas)
            for k, v in rc.items()
            if int(v or 0) > 0
        }
        warp_phases = _summarize_warp_phases(
            eng.get("phases") or [], num_gpus=R, role_waves_per_gpu=role_waves_per_gpu
        )

        meas_lat = float(spec.get("measured_latency_us") or 0.0)
        sim_comm_us = max(ends_us) - max(starts_us) if arrival_skew_us > 1e-6 else max(ends_us)
        delta_vs_meas_pct = (
            round(100.0 * (max(durs_us) - meas_lat) / meas_lat, 2)
            if meas_lat > 1e-6 else None
        )

        return {
            "schema": "hsim.comm_window_result.v3",
            "frontend": str(lifted.get("frontend") or "unified_co_backbone_v1"),
            "binding_check": lifted.get("binding_check"),
            "op_kind": spec.get("op_kind"),
            "op_q": spec.get("op_q"),
            "comm_pattern": spec.get("comm_pattern"),
            "num_gpus": R,
            "fidelity": str(fidelity),
            "host_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "effective_freq_ghz": round(f_eff, 4),
            "arrival_offsets_us": [round(x, 4) for x in rel_offs_us],
            "start_rel_us_by_gpu": [round(x, 4) for x in starts_us],
            "end_rel_us_by_gpu": [round(x, 4) for x in ends_us],
            "dur_us_by_gpu": [round(x, 4) for x in durs_us],
            "max_end_rel_us": round(max(ends_us), 4),
            "median_end_rel_us": round(med_end, 4),
            "pure_comm_us": round(max(0.0, sim_comm_us), 4),
            "arrival_skew_us": round(arrival_skew_us, 4),
            "finish_tail_us": round(finish_tail_us, 4),
            "finish_skew_us": round(max(ends_us) - min(ends_us), 4),
            "xcd_io": xcd_summary,
            "warp_phases": warp_phases,
            "warp_specialization": lifted.get("warp_specialization") or {},
            "cta_reduction": {
                "active": bool(lifted.get("rep_cta_reduction_active")),
                "total_ctas_per_rank": int(lifted.get("total_ctas_per_rank", 0)),
                "sim_ctas_per_rank": int(lifted.get("sim_ctas_per_rank", 0)),
                "factor": float(lifted.get("cta_reduction_factor", 1.0)),
            },
            "catalog_provenance": {
                "catalog_id": spec.get("catalog_id"),
                "co_source": spec.get("co_basename"),
                "co_source_kind": spec.get("co_source_kind"),
                "launch_source": spec.get("launch_source"),
                "launch_detail": spec.get("launch_detail"),
                "measured_latency_us": meas_lat,
                "measured_bandwidth_gbps": float(spec.get("measured_bandwidth_gbps") or 0.0),
                "delta_vs_measured_pct": delta_vs_meas_pct,
                "ep_variant": spec.get("ep_variant"),
                "recommended_transport": spec.get("recommended_transport"),
            },
            "fabric": eng.get("fabric") or {},
            "wake_flows": eng.get("wake_flows") or [],
            "counter_buckets": eng.get("counter_buckets") or [],
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


@dataclass
class CommWindowAnchor:
    label: str
    skew_us: float
    sorted_offsets_us: List[float]
    sorted_ends_us: List[float]
    finish_tail_us: float
    report: Dict[str, Any] = field(default_factory=dict)


class CommWindowResponseSurface:
    """Representative-layer arrival-offset response surface for fitting identical model layers."""

    def __init__(
        self,
        *,
        spec: Dict[str, Any],
        num_gpus: int,
        anchors: List[CommWindowAnchor],
        payload_bytes_per_rank: int,
        fitted_layer_count: int = 1,
    ) -> None:
        self.spec = dict(spec)
        self.num_gpus = int(num_gpus)
        self.anchors = sorted(anchors, key=lambda a: a.skew_us)
        self.payload_bytes_per_rank = int(payload_bytes_per_rank)
        self.fitted_layer_count = max(1, int(fitted_layer_count))
        self.eval_count = 0

    def evaluate(self, arrival_times_us: Sequence[float]) -> Dict[str, Any]:
        """Interpolate per-GPU completion times `L_g_next` for an arbitrary arrival vector `A`."""
        self.eval_count += 1
        R = self.num_gpus
        A = [float(arrival_times_us[g]) if g < len(arrival_times_us) else 0.0 for g in range(R)]
        a_min = min(A)
        rel_a = [a - a_min for a in A]
        skew = max(rel_a)

        # Rank-permutation-invariant ordering (sort ascending by arrival offset)
        order = sorted(range(R), key=lambda g: (rel_a[g], g))
        a0 = self.anchors[0]
        min_comm_floor = max(0.5, min(a0.sorted_ends_us) * 0.5)

        if len(self.anchors) == 1 or skew <= self.anchors[0].skew_us + 1e-9:
            base_ends = list(self.anchors[0].sorted_ends_us)
            interp_mode = "anchor_zero"
        elif skew >= self.anchors[-1].skew_us:
            hi = self.anchors[-1]
            extra_skew = skew - hi.skew_us
            # Above highest anchor: global barrier completion shifts linearly with max arrival skew
            base_ends = [e + extra_skew for e in hi.sorted_ends_us]
            interp_mode = "linear_extrap_above_hi"
        else:
            lo, hi = self.anchors[0], self.anchors[-1]
            for i in range(len(self.anchors) - 1):
                if self.anchors[i].skew_us <= skew <= self.anchors[i + 1].skew_us:
                    lo, hi = self.anchors[i], self.anchors[i + 1]
                    break
            span = max(1e-9, hi.skew_us - lo.skew_us)
            alpha = max(0.0, min(1.0, (skew - lo.skew_us) / span))
            base_ends = [
                (1.0 - alpha) * e_lo + alpha * e_hi
                for e_lo, e_hi in zip(lo.sorted_ends_us, hi.sorted_ends_us)
            ]
            interp_mode = f"piecewise_linear({lo.label}->{hi.label},a={alpha:.2f})"

        # Enforce causal barrier lower bound: no GPU can finish before its own arrival + min comm
        # nor before the global slowest arrival + minimum barrier delivery latency
        min_barrier_after_max_arr = max(0.5, min(self.anchors[-1].sorted_ends_us) - self.anchors[-1].skew_us)
        end_rel_by_gpu = [0.0] * R
        for pos, g in enumerate(order):
            c_rel = max(
                base_ends[pos],
                rel_a[g] + min_comm_floor,
                skew + min_barrier_after_max_arr * 0.85,
            )
            end_rel_by_gpu[g] = c_rel

        end_abs_by_gpu = [a_min + c for c in end_rel_by_gpu]
        sorted_end_rel = sorted(end_rel_by_gpu)
        med_rel = sorted_end_rel[len(sorted_end_rel) // 2]
        fin_tail = max(0.0, max(end_rel_by_gpu) - med_rel)

        return {
            "end_us_by_gpu": end_abs_by_gpu,
            "end_rel_us_by_gpu": end_rel_by_gpu,
            "arrival_skew_us": skew,
            "finish_tail_us": fin_tail,
            "window_span_us": max(end_rel_by_gpu),
            "interp_mode": interp_mode,
        }

    def summary(self) -> Dict[str, Any]:
        primary = self.anchors[1].report if len(self.anchors) > 1 else self.anchors[0].report
        return {
            "op_kind": self.spec.get("op_kind"),
            "op_q": self.spec.get("op_q"),
            "comm_pattern": self.spec.get("comm_pattern"),
            "num_gpus": self.num_gpus,
            "payload_bytes_per_rank": self.payload_bytes_per_rank,
            "anchor_count": len(self.anchors),
            "fitted_layer_count": self.fitted_layer_count,
            "eval_count": self.eval_count,
            "anchors": [
                {
                    "label": a.label,
                    "skew_us": round(a.skew_us, 4),
                    "max_end_rel_us": round(max(a.sorted_ends_us), 4),
                    "finish_tail_us": round(a.finish_tail_us, 4),
                    "host_ms": a.report.get("host_ms", 0.0),
                }
                for a in self.anchors
            ],
            "xcd_io": primary.get("xcd_io") or {},
            "warp_phases": primary.get("warp_phases") or [],
            "warp_specialization": primary.get("warp_specialization") or {},
            "cta_reduction": primary.get("cta_reduction") or {},
            "catalog_provenance": primary.get("catalog_provenance") or {},
            "wake_flows": primary.get("wake_flows") or [],
            "counter_buckets": primary.get("counter_buckets") or [],
        }


def build_comm_window_response_surface(
    *,
    op_kind: str,
    gpu_arch: str,
    num_gpus: int,
    gpus_per_node: int = 8,
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    dtype: str = "fp8",
    payload_bytes_per_rank: int = 65536,
    typical_skew_us: float = 4.0,
    peer_traffic_matrix: Optional[List[List[float]]] = None,
    fidelity: str = "cycle",
    threads: int = 4,
    anchor_count: int = 3,
    rep_cta_per_xcd: bool = True,
    fitted_layer_count: int = 1,
    image_catalog_dir: str = "",
    backend: str = "",
    comm_hints: Optional[Dict[str, Any]] = None,
    bin_path: str = "",
    cal_file: str = "",
    no_cal: bool = False,
) -> CommWindowResponseSurface:
    """Build a representative-layer comm-window response surface with 2-3 arrival-offset anchors.

    Reuses a single lifted `.htr` trace and fabric route table across all anchors so building
    a 3-anchor surface adds zero extra lifting/disassembly overhead.
    """
    R = max(2, int(num_gpus))
    spec = resolve_comm_window_spec(
        op_kind=op_kind,
        gpu_arch=gpu_arch,
        num_gpus=R,
        batch_tokens=batch_tokens,
        hidden_dim=hidden_dim,
        dtype=dtype,
        payload_bytes_per_rank=payload_bytes_per_rank,
        image_catalog_dir=image_catalog_dir,
        backend=backend,
        comm_hints=comm_hints,
    )

    mid_skew = max(1.5, float(typical_skew_us or 4.0))
    hi_skew = max(4.0, mid_skew * 2.5)
    anchor_defs: List[Tuple[str, List[float]]] = [
        ("zero", [0.0] * R),
        ("typical", [mid_skew * (float(g) / float(max(1, R - 1))) for g in range(R)]),
    ]
    if int(anchor_count) >= 3:
        # High-skew single-straggler anchor captures MoE hot-expert barrier inflection
        strag = [0.0] * (R - 1) + [hi_skew]
        anchor_defs.append(("straggler", strag))

    anchors: List[CommWindowAnchor] = []
    with tempfile.TemporaryDirectory(prefix="hsim_cw_rs_") as td:
        routes_path = os.path.join(td, "cw_routes.json")
        write_lockstep_fabric_routes(
            routes_path,
            gpu_arch=str(spec["topo_arch"]),
            num_gpus=R,
            gpus_per_node=min(int(gpus_per_node or 8), R),
            qos_vc_isolation=True,
        )
        htr_path = os.path.join(td, f"cw_{spec['op_q']}.htr")
        lifted = lift_comm_window_trace(
            spec=spec,
            out_htr_path=htr_path,
            num_gpus=R,
            payload_bytes_per_rank=int(payload_bytes_per_rank),
            peer_traffic_matrix=peer_traffic_matrix,
            rep_cta_per_xcd=rep_cta_per_xcd,
        )
        for label, offs in anchor_defs:
            sub = os.path.join(td, f"anchor_{label}")
            rep = run_comm_window_lockstep(
                spec=spec,
                num_gpus=R,
                gpus_per_node=gpus_per_node,
                payload_bytes_per_rank=int(payload_bytes_per_rank),
                arrival_offsets_us=offs,
                peer_traffic_matrix=peer_traffic_matrix,
                fidelity=fidelity,
                threads=threads,
                rep_cta_per_xcd=rep_cta_per_xcd,
                out_dir=sub,
                bin_path=bin_path,
                cal_file=cal_file,
                no_cal=no_cal,
                trace_path_override=htr_path,
                lifted_meta_override=lifted,
                routes_path_override=routes_path,
            )
            order = sorted(range(R), key=lambda g: (offs[g], g))
            s_offs = [offs[g] for g in order]
            s_ends = [float(rep["end_rel_us_by_gpu"][g]) for g in order]
            anchors.append(CommWindowAnchor(
                label=label,
                skew_us=max(s_offs) - min(s_offs),
                sorted_offsets_us=s_offs,
                sorted_ends_us=s_ends,
                finish_tail_us=float(rep["finish_tail_us"]),
                report=rep,
            ))

    return CommWindowResponseSurface(
        spec=spec,
        num_gpus=R,
        anchors=anchors,
        payload_bytes_per_rank=int(payload_bytes_per_rank),
        fitted_layer_count=fitted_layer_count,
    )
