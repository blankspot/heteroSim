"""
modules/kernel_isa/src/comm_htr_builder.py — Multi-Rank Instruction-Level Comm Trace Builder.

Translates `(IoStudyConfig, routing_schedule, va_layout)` into real executable `.htr` traces,
`routing_plan.json`, and `fabric_routes.json` for `heterosim_cpu`:
  - M1: `custom_allreduce_1stage` / `custom_allreduce_2stage`
        Real multi-rank peer LD/ST, causal `ST signal=1`, `CBR wait=`, `FENCE scope=wg|agent`.
  - M3: `mori_ep_staged` (LSA vs SDMA transport switching) & `deepep_intranode` (ring buffer).
  - M4: `aiter_megamoe_fused` persistent kernel (`CLAIM_TICKET` + XCD-striped `CLAIM_TILE`,
        `lds=157696`, causal `ATOMIC signal=1`, `CBR wait=`, write-through `sc0` + WG fence
        vs agent release fence, MFMA/LDS compute tiles).
  - M5: `mixed_kv_interference` (latency-sensitive decode EP `vc=lat` + concurrent bulk SDMA
        KV cache transfer `vc=bulk` to test QoS VC isolation on unified scale-up fabric).
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from contracts import build_scaleup_switch_topology, build_system_topology
from modules.microarch.python.fabric_topology import write_fabric_topology

GPU_SHIFT = 40
LINE_BYTES = 128

# Canonical base offsets inside each GPU's 1 TB flat VA window (matches synthesize_va_layout)
SYMM_HEAP_OFF = 0x0800000000  # symmetric heap
FLAG_BASE_OFF = 0x0FC0000000  # causal sync flags / counters
RING_BASE_OFF = 0x0FD0000000  # ring buffer data & head/tail
WEIGHT_OFF    = 0x0100000000  # local expert weights
LOCAL_ACT_OFF = 0x0200000000  # local activations (dirty L2 lines for release fence test)
KV_BULK_OFF   = 0x0300000000  # KV cache bulk transfer source/dst


def _gpu_arch_for_hw(hw_id: str) -> Tuple[str, str]:
    """Return (contracts.topology arch, heterosim_cpu --arch preset)."""
    if hw_id == "cdna3_mi300x_xgmi":
        return "mi300x", "mi300x-8g"
    if hw_id == "scaleup_nvlink_switch":
        return "mi355x", "mi355x-8g"
    return "mi355x", "mi355x-8g"


def _active_ranks_for_scale(num_ranks: int, routing: Dict[str, Any], sim_scale: str) -> List[int]:
    if sim_scale == "hybrid_2rep" and num_ranks > 2:
        recv = routing.get("rank_recv_tokens") or [1] * num_ranks
        hot_rank = max(range(num_ranks), key=lambda r: recv[r] if r < len(recv) else 0)
        order = sorted(range(num_ranks), key=lambda r: recv[r] if r < len(recv) else 0)
        med_rank = order[len(order) // 2]
        if med_rank == hot_rank:
            med_rank = (hot_rank + 1) % num_ranks
        return sorted([hot_rank, med_rank])
    return list(range(num_ranks))


def _write_fabric_routes(path: str, hw_id: str, num_ranks: int, qos_vc_isolation: bool) -> Dict[str, Any]:
    topo_arch, _ = _gpu_arch_for_hw(hw_id)
    if hw_id == "scaleup_nvlink_switch":
        topo = build_scaleup_switch_topology(arch=topo_arch, gpus=num_ranks, no_io_cal=False)
    else:
        topo = build_system_topology(
            arch=topo_arch,
            gpus=num_ranks,
            gpus_per_node=min(8, max(2, num_ranks)),
            include_scale_out=False,
        )
    table = write_fabric_topology(path, topo)
    table["params"]["qos_vc_isolation"] = bool(qos_vc_isolation)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    return table


def _build_routing_plan(num_tiles: int, num_ranks: int, routing: Dict[str, Any]) -> List[Dict[str, Any]]:
    recv = routing.get("rank_recv_tokens") or [1] * num_ranks
    tot = max(1, sum(recv))
    tiles: List[Dict[str, Any]] = []
    for t in range(num_tiles):
        dst = t % num_ranks
        sends = max(1, int(round((recv[dst] / tot) * num_ranks * 2)))
        tiles.append({
            "expected_sends": sends,
            "dst_gpu": dst,
            "weight_off": WEIGHT_OFF + (t * 64 * LINE_BYTES),
        })
    return tiles


def build_comm_htr_bundle(
    cfg: Any,
    hw: Dict[str, Any],
    routing: Dict[str, Any],
    va: Dict[str, Any],
    out_dir: str,
    *,
    sim_scale: str = "full",
    max_ranks: int = 4,
    max_wgs_per_rank: int = 8,
    waves_per_wg: int = 4,
    sdma_msg_bytes: Optional[int] = None,
    include_sdma_cmds: bool = False,
    dual_batch_sequential: bool = False,
    use_real_co_backbone: bool = False,
) -> Dict[str, Any]:
    """Generate `.htr`, `fabric_routes.json`, `routing_plan.json`, and optional `signal_events.json`."""
    os.makedirs(out_dir, exist_ok=True)
    R = max(2, min(int(cfg.num_ranks), max_ranks))
    active_ranks = _active_ranks_for_scale(R, routing, sim_scale)
    _, cpu_arch = _gpu_arch_for_hw(cfg.hardware_id)
    kpath = str(cfg.kernel_path)
    transport = str(cfg.transport).lower()
    use_wt = bool(cfg.use_write_through_sync)
    sync_fence = "FENCE scope=wg sem=rel" if use_wt else "FENCE scope=agent sem=rel"
    store_mod = "sc0" if use_wt else ""
    sig_store_mod = "sc1"

    routes_path = os.path.join(out_dir, "fabric_routes.json")
    _write_fabric_routes(routes_path, cfg.hardware_id, R, bool(cfg.qos_vc_isolation))

    # Derive scaled payload lines so microarch simulation runs fast while preserving real contention,
    # and explicitly record target vs simulated wire bytes for unclamped downstream extrapolation.
    use_mesh = (str(sim_scale) == "full" and len(active_ranks) > 2)
    row_bytes = int(cfg.hidden_dim) * (1 if cfg.dtype == "fp8" else 2)
    payload_cap = 32 if use_mesh else 16
    payload_lines = max(2, min(payload_cap, (int(cfg.tokens_per_rank) * row_bytes) // (LINE_BYTES * R * 4) + 2))
    gemm_iters = max(2, min(8, 2 + (int(cfg.tokens_per_rank) // 64)))
    sdma_bytes = max(65536, min(4 * 1024 * 1024, int(cfg.tokens_per_rank) * row_bytes))
    dirty_lines_per_wg = 4  # local write-back stores dirtied before release fence
    if kpath in ("custom_allreduce_1stage", "custom_allreduce_2stage"):
        target_wire_bytes = max(LINE_BYTES, int(cfg.tokens_per_rank) * row_bytes * 2 * (R - 1) // max(1, R))
    else:
        target_wire_bytes = max(
            LINE_BYTES,
            int(cfg.tokens_per_rank) * row_bytes * max(1, int(cfg.top_k)) * (R - 1) // max(1, R),
        )
    _sim_wgs = max(2, min(max_wgs_per_rank, 8 if use_mesh else 6))
    simulated_wire_bytes = max(LINE_BYTES, len(active_ranks) * _sim_wgs * (min(4, waves_per_wg) + 1) * payload_lines * LINE_BYTES)
    payload_scale_factor = float(target_wire_bytes) / float(simulated_wire_bytes)

    tiles_per_rank = max(4, min(16, max_wgs_per_rank * 2))
    plan_tiles = _build_routing_plan(tiles_per_rank * R, R, routing)
    plan_path = os.path.join(out_dir, "routing_plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump({"tiles": plan_tiles}, f, indent=1)

    htr_path = os.path.join(out_dir, f"{kpath}.htr")
    if (
        use_real_co_backbone
        and str(sim_scale) == "full"
        and transport != "sdma"
        and kpath in ("custom_allreduce_1stage", "custom_allreduce_2stage", "mori_ep_staged")
    ):
        from modules.kernel_isa.src.lockstep_layer import (
            lift_real_co_for_lockstep,
            resolve_real_co_for_role,
        )
        _topo_arch, _ = _gpu_arch_for_hw(cfg.hardware_id)
        _role_hint = "mori_dispatch" if kpath == "mori_ep_staged" else "allreduce_rmsnorm"
        _co_path, _ = resolve_real_co_for_role(_role_hint, _topo_arch)
        if _co_path and os.path.isfile(_co_path):
            _pat = (
                "ep_dispatch"
                if kpath == "mori_ep_staged"
                else ("allreduce_2stage" if kpath == "custom_allreduce_2stage" else "allreduce_1stage")
            )
            _lifted = lift_real_co_for_lockstep(
                co_path=_co_path,
                out_htr_path=htr_path,
                kernel_name=kpath,
                role="comm",
                num_gpus=R,
                per_rank_ctas=[max(1, min(max_wgs_per_rank, 4))] * R,
                waves_per_cta=min(4, max(1, int(waves_per_wg))),
                xcds_per_gpu=max(1, int(hw.get("xcds_per_gpu", 1))),
                loop_iters=2,
                comm_pattern=_pat,
                payload_bytes_per_rank=int(target_wire_bytes),
                use_write_through_sync=use_wt,
                peer_traffic_matrix=routing.get("src_dst_matrix"),
                va_layout=va,
                gfx_arch="gfx942" if _topo_arch == "mi300x" else "gfx950",
                strict_binding=True,
                template_policy="parametric_real_co",
            )
            return {
                "htr_path": htr_path,
                "routes_path": routes_path,
                "plan_path": plan_path,
                "signal_events_path": "",
                "cpu_arch": cpu_arch,
                "num_ranks_simulated": R,
                "total_ranks": R,
                "requested_ranks": int(cfg.num_ranks),
                "active_ranks": list(range(R)),
                "sim_scale": sim_scale,
                "mesh_all_to_all": True,
                "payload_lines": int(_lifted.get("lines_per_wg_peer", payload_lines)),
                "target_wire_bytes": int(target_wire_bytes),
                "simulated_wire_bytes": int(target_wire_bytes),
                "payload_scale_factor": 1.0,
                "payload_clamped": False,
                "flydsl_tuning": None,
                "mori_tuning": None,
                "frontend": str(_lifted.get("frontend") or "unified_co_backbone_v1"),
                "co_source": _lifted.get("co_source", ""),
                "binding_check": _lifted.get("binding_check"),
            }

    ext_events: List[Dict[str, Any]] = []
    lines: List[str] = [
        f"# HeteroSim-GPU Instruction-Level Comm Trace (path={kpath}, hw={cfg.hardware_id}, "
        f"transport={transport}, ranks={R}, active={active_ranks}, wt_sync={use_wt})"
    ]

    if kpath in ("custom_allreduce_1stage", "custom_allreduce_2stage"):
        wgs = max(2, min(4, max_wgs_per_rank))
        for r in active_ranks:
            other_ranks = [p for p in active_ranks if p != r]
            next_r = (r + 1) % R
            peer_lines_ar = max(1, int(round(payload_lines / float(max(1, len(other_ranks)))))) if use_mesh else payload_lines
            for u in range(wgs):
                xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                lines.append(f"WG gpu={r} xcd={xcd} vgprs=64 lds=16384 granularity=fine")
                for w in range(min(4, waves_per_wg)):
                    flag_self = FLAG_BASE_OFF + (r * 64 + u) * LINE_BYTES
                    flag_self_va = (r << GPU_SHIFT) | flag_self
                    flag_peer = FLAG_BASE_OFF + (next_r * 64 + u) * LINE_BYTES
                    lines.append("  WAVE")
                    lines.append("    PHASE ar_pack")
                    if not use_wt:
                        for d in range(dirty_lines_per_wg):
                            lines.append(f"    ST 0x{LOCAL_ACT_OFF + (r * 16 + u * 4 + d) * LINE_BYTES:x} 1")
                    if use_mesh:
                        # All-to-all mesh: wave 0 publishes payload to every peer, fences once, then atomically signals every peer
                        if w == 0:
                            lines.append("    PHASE ar_sync")
                            for p_idx, peer in enumerate(other_ranks):
                                lines.append(f"    ST 0x{SYMM_HEAP_OFF + (u * 16 + p_idx * 2) * LINE_BYTES:x} {peer_lines_ar} {store_mod} peer={peer} vc=lat".strip())
                            lines.append(f"    {sync_fence}")
                            for peer in other_ranks:
                                fp_p = FLAG_BASE_OFF + (peer * 64 + u) * LINE_BYTES
                                lines.append(f"    ATOMIC 0x{fp_p:x} 1 {sig_store_mod} op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat")
                        lines.append("    PHASE ar_sync")
                        lines.append(f"    LABEL spin_ar_{r}_{u}_{w}")
                        lines.append(f"    CBR spin_ar_{r}_{u}_{w} wait=0x{flag_self_va:x} until={len(other_ranks)} op=ge")
                    else:
                        # Signal peer on wave 0, peer waves wait causally for sender wave 0
                        if w == 0:
                            lines.append("    PHASE ar_sync")
                            lines.append(f"    ST 0x{SYMM_HEAP_OFF + (u * 8) * LINE_BYTES:x} {payload_lines} {store_mod} peer={next_r} vc=lat".strip())
                            lines.append(f"    {sync_fence}")
                            lines.append(f"    ST 0x{flag_peer:x} 1 {sig_store_mod} peer={next_r} signal=1 vc=lat")
                            if next_r not in active_ranks:
                                ext_events.append({"cycle": 600, "addr": hex(flag_self_va), "value": 1, "op": "set"})
                        lines.append("    PHASE ar_sync")
                        lines.append(f"    LABEL spin_ar_{r}_{u}_{w}")
                        lines.append(f"    CBR spin_ar_{r}_{u}_{w} wait=0x{flag_self_va:x} until=1 op=ge")
                    # Peer gather + reduction compute
                    lines.append("    PHASE ar_gather")
                    for p in range(1, R):
                        peer = (r + p) % R
                        lines.append(f"    LD 0x{SYMM_HEAP_OFF + (u * 8 + w) * LINE_BYTES:x} {peer_lines_ar if use_mesh else payload_lines} sc0 peer={peer} vc=lat")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    PHASE ar_reduce_store")
                    if kpath == "custom_allreduce_2stage":
                        lines.append("    ALU 4 0 1")
                        if use_mesh:
                            for p_idx, peer in enumerate(other_ranks):
                                lines.append(f"    ST 0x{SYMM_HEAP_OFF + (u * 16 + w + 32 + p_idx) * LINE_BYTES:x} {peer_lines_ar} {store_mod} peer={peer} vc=lat".strip())
                        else:
                            lines.append(f"    ST 0x{SYMM_HEAP_OFF + (u * 8 + w + 32) * LINE_BYTES:x} {payload_lines} {store_mod} peer={next_r} vc=lat".strip())
                        lines.append(f"    {sync_fence}")
                        lines.append("    WAITCNT 0 -1")
                    else:
                        lines.append("    ALU 4 0 1")
                    lines.append(f"    ST 0x{LOCAL_ACT_OFF + (r * 32 + u * 4 + w) * LINE_BYTES:x} 1")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")

    elif kpath == "mori_ep_staged":
        # Staged Dispatch -> Release Fence -> GEMM -> Combine (separate phases, hard barriers)
        wgs = max(2, min(max_wgs_per_rank, 8 if use_mesh else 6))
        k_scale = max(1, min(4, int(round(int(cfg.hidden_dim) / 3584.0))))
        recv = routing.get("rank_recv_tokens") or [max(1, int(cfg.tokens_per_rank))] * R
        mean_tok = max(1.0, sum(recv[:R]) / max(1, min(R, len(recv))))
        src_dst = routing.get("src_dst_matrix") or []
        disp_row_b = int(cfg.hidden_dim) * 1  # FP8 dispatch activations
        disp_payload_lines = max(2, min(payload_cap, (int(cfg.tokens_per_rank) * disp_row_b) // (LINE_BYTES * R * 4) + 2))
        comb_payload_lines = payload_lines
        for r in active_ranks:
            other_ranks = [p for p in active_ranks if p != r]
            next_r = (r + 1) % R
            r_tok = recv[r] if r < len(recv) else mean_tok
            skew_mult = max(0.75, min(2.0, r_tok / mean_tok))
            r_gemm_iters = max(2, min(10, int(round((2 + int(cfg.tokens_per_rank) // 128) * (0.5 + 0.5 * k_scale) * skew_mult))))
            # Compute per-peer traffic weights from routing src_dst_matrix for hot-expert incast fidelity
            row_vec = src_dst[r] if (isinstance(src_dst, list) and r < len(src_dst) and isinstance(src_dst[r], list)) else []
            peer_raw = {p: float(row_vec[p]) if (p < len(row_vec) and float(row_vec[p]) > 0.0) else 1.0 for p in other_ranks}
            peer_mean = max(1e-6, sum(peer_raw.values()) / float(max(1, len(other_ranks))))
            for u in range(wgs):
                xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                lines.append(f"WG gpu={r} xcd={xcd} vgprs=96 lds=32768 granularity=fine")
                flag_self = FLAG_BASE_OFF + (r * 128 + u) * LINE_BYTES
                flag_self_va = (r << GPU_SHIFT) | flag_self
                flag_peer = FLAG_BASE_OFF + (next_r * 128 + u) * LINE_BYTES
                for w in range(min(4, waves_per_wg)):
                    lines.append("  WAVE")
                    # Phase 1: Dispatch (LSA or SDMA)
                    lines.append("    PHASE dispatch_pack")
                    for d in range(dirty_lines_per_wg):
                        lines.append(f"    ST 0x{LOCAL_ACT_OFF + (r * 64 + u * 8 + d) * LINE_BYTES:x} 1")
                    if w == 0:
                        lines.append("    PHASE dispatch_io")
                        if use_mesh:
                            if transport == "sdma":
                                per_peer_sdma_base = max(16384, sdma_bytes // max(1, len(other_ranks)))
                                for p_idx, peer in enumerate(other_ranks):
                                    w_ratio = max(0.5, min(2.5, peer_raw[peer] / peer_mean))
                                    p_bytes = max(16384, int(round(per_peer_sdma_base * w_ratio)))
                                    fp_p = FLAG_BASE_OFF + (peer * 128 + u) * LINE_BYTES
                                    lines.append(
                                        f"    SDMA 0x{LOCAL_ACT_OFF + p_idx * 4096:x} 0x{SYMM_HEAP_OFF + (u * 16 + p_idx) * 2048:x} {p_bytes} "
                                        f"peer={peer} vc=bulk"
                                    )
                                    lines.append(f"    SDMA_ATOMIC 0x{fp_p:x} peer={peer} signal=1 vc=lat")
                                lines.append("    SDMA_QUIET")
                            else:
                                base_peer_l = max(1.0, disp_payload_lines / float(max(1, len(other_ranks))))
                                slot_tx_off = SYMM_HEAP_OFF + (u * R + r) * 32 * LINE_BYTES
                                meta_tx_off = slot_tx_off + 28 * LINE_BYTES
                                for peer in other_ranks:
                                    w_ratio = max(0.5, min(2.5, peer_raw[peer] / peer_mean))
                                    p_lines = max(1, min(payload_cap, int(round(base_peer_l * w_ratio))))
                                    lines.append(f"    ST 0x{slot_tx_off:x} {p_lines} {store_mod} peer={peer} vc=bulk".strip())
                                    lines.append(f"    ST 0x{meta_tx_off:x} 1 sc1 peer={peer} vc=lat")
                                # Release fence + drain guarantees remote payload/metadata visibility before flags
                                lines.append("    FENCE scope=system sem=rel")
                                lines.append("    WAITCNT 0 -1")
                                for peer in other_ranks:
                                    fp_p = FLAG_BASE_OFF + (peer * 256 + r * 16 + u) * LINE_BYTES
                                    lines.append(f"    ATOMIC 0x{fp_p:x} 1 sc1 op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat")
                                lines.append("    WAITCNT 0 -1")
                        else:
                            if transport == "sdma":
                                lines.append(
                                    f"    SDMA 0x{LOCAL_ACT_OFF:x} 0x{SYMM_HEAP_OFF + u * 4096:x} {sdma_bytes} "
                                    f"peer={next_r} vc=bulk signal=0x{(next_r << GPU_SHIFT) | flag_peer:x}:1"
                                )
                                lines.append("    SDMA_QUIET")
                            else:
                                slot_tx_off = SYMM_HEAP_OFF + (u * R + r) * 32 * LINE_BYTES
                                lines.append(f"    ST 0x{slot_tx_off:x} {disp_payload_lines} {store_mod} peer={next_r} vc=bulk".strip())
                                lines.append("    FENCE scope=system sem=rel")
                                lines.append("    WAITCNT 0 -1")
                                lines.append(f"    ATOMIC 0x{flag_peer:x} 1 sc1 op=add dtype=i32 scope=system peer={next_r} signal=1 vc=lat")
                                lines.append("    WAITCNT 0 -1")
                            if next_r not in active_ranks:
                                ext_events.append({"cycle": 800, "addr": hex(flag_self_va), "value": 1, "op": "set"})
                    lines.append("    PHASE dispatch_wait")
                    if use_mesh and transport != "sdma":
                        # Per-sender pipelined event wait -> acquire fence -> flag clear -> local payload+metadata read
                        base_peer_l = max(1.0, disp_payload_lines / float(max(1, len(other_ranks))))
                        for peer in other_ranks:
                            f_in = FLAG_BASE_OFF + (r * 256 + peer * 16 + u) * LINE_BYTES
                            f_in_va = (r << GPU_SHIFT) | f_in
                            lines.append(f"    LABEL spin_mori_{r}_{u}_{w}_{peer}")
                            lines.append(f"    CBR spin_mori_{r}_{u}_{w}_{peer} wait=0x{f_in_va:x} until=1 op=ge")
                            lines.append("    FENCE scope=system sem=acq")
                            if w == 0:
                                lines.append(f"    ST 0x{f_in:x} 1 sc1 peer={r} signal=0 vc=lat")
                                slot_rx_off = SYMM_HEAP_OFF + (u * R + peer) * 32 * LINE_BYTES
                                meta_rx_off = slot_rx_off + 28 * LINE_BYTES
                                lines.append(f"    LD 0x{meta_rx_off:x} 1 sc0 peer={r}")
                                lines.append(f"    LD 0x{slot_rx_off:x} {max(1, int(round(base_peer_l)))} sc0 peer={r}")
                        if w == 0:
                            lines.append("    WAITCNT 0 -1")
                    else:
                        lines.append(f"    LABEL spin_mori_{r}_{u}_{w}")
                        wait_cnt = len(other_ranks) if use_mesh else 1
                        lines.append(f"    CBR spin_mori_{r}_{u}_{w} wait=0x{flag_self_va:x} until={wait_cnt} op=ge")
                        lines.append("    FENCE scope=system sem=acq")
                    lines.append("    BARRIER")
                    # Inter-kernel launch boundary gap (dispatch -> GEMM1/2 kernel launch)
                    freq_ghz = float(hw.get("clock_ghz", 2.1 if cfg.hardware_id == "cdna3_mi300x_xgmi" else 2.4))
                    launch_gap_cyc = int(round(float(hw.get("kernel_launch_us", 7.0)) * freq_ghz * 1000.0))
                    lines.append("    PHASE launch_gap_1")
                    lines.append(f"    NOP {launch_gap_cyc}")
                    # Phase 2: Staged GEMM1 + GEMM2 (starts only AFTER dispatch fence + barrier + kernel launch)
                    lines.append("    PHASE moe_gemm")
                    lines.append(f"    LOOP {r_gemm_iters} 512")
                    lines.append(f"      LD 0x{WEIGHT_OFF + u * 4096 + w * 512:x} 4 nt")
                    lines.append("      WAITCNT 0 -1")
                    lines.append("      LDS 4 2 -1 -1 r128")
                    lines.append("      WAITCNT -1 0")
                    lines.append("      MFMA 5 6 0 2")
                    lines.append("      MFMA 5 7 0 2")
                    lines.append("    ENDLOOP")
                    lines.append("    FENCE scope=agent sem=rel")
                    lines.append("    BARRIER")
                    # Inter-kernel launch boundary gap (GEMM1/2 -> combine kernel launch)
                    lines.append("    PHASE launch_gap_2")
                    lines.append(f"    NOP {launch_gap_cyc}")
                    # Phase 3: Combine (P2P read or SDMA)
                    lines.append("    PHASE combine_io")
                    if use_mesh:
                        if transport == "sdma" and w == 0:
                            per_peer_sdma_base = max(16384, sdma_bytes // max(1, len(other_ranks)))
                            for p_idx, peer in enumerate(other_ranks):
                                w_ratio = max(0.5, min(2.5, peer_raw[peer] / peer_mean))
                                p_bytes = max(16384, int(round(per_peer_sdma_base * w_ratio)))
                                lines.append(f"    SDMA 0x{SYMM_HEAP_OFF + (u * 16 + p_idx) * 2048:x} 0x{LOCAL_ACT_OFF + (u * 16 + p_idx) * 2048:x} {p_bytes} peer={peer} vc=bulk")
                            lines.append("    SDMA_QUIET")
                        else:
                            base_comb_l = max(1.0, comb_payload_lines / float(max(1, len(other_ranks))))
                            for p_idx, peer in enumerate(other_ranks):
                                w_ratio = max(0.5, min(2.5, peer_raw[peer] / peer_mean))
                                p_lines = max(1, min(payload_cap, int(round(base_comb_l * w_ratio))))
                                lines.append(f"    LD 0x{SYMM_HEAP_OFF + (u * 16 + w + p_idx) * LINE_BYTES:x} {p_lines} sc0 peer={peer} vc=lat")
                            lines.append("    WAITCNT 0 -1")
                    else:
                        if transport == "sdma" and w == 0:
                            lines.append(f"    SDMA 0x{SYMM_HEAP_OFF + u * 4096:x} 0x{LOCAL_ACT_OFF + u * 4096:x} {sdma_bytes} peer={next_r} vc=bulk")
                            lines.append("    SDMA_QUIET")
                        else:
                            lines.append(f"    LD 0x{SYMM_HEAP_OFF + (u * 8 + w) * LINE_BYTES:x} {comb_payload_lines} sc0 peer={next_r} vc=lat")
                            lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")

    elif kpath == "deepep_intranode":
        # Channel producer/consumer ring buffer with head/tail wait_until(>=)
        wgs = max(2, min(4, max_wgs_per_rank))
        for r in active_ranks:
            next_r = (r + 1) % R
            for u in range(wgs):
                xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                head_addr = RING_BASE_OFF + (r * 64 + u * 2) * LINE_BYTES
                head_addr_va = (r << GPU_SHIFT) | head_addr
                tail_addr = RING_BASE_OFF + (r * 64 + u * 2 + 1) * LINE_BYTES
                peer_head = RING_BASE_OFF + (next_r * 64 + u * 2) * LINE_BYTES
                lines.append(f"WG gpu={r} xcd={xcd} vgprs=80 lds=32768 granularity=fine")
                for w in range(min(4, waves_per_wg)):
                    lines.append("  WAVE")
                    if w % 2 == 0:
                        # Producer wave: put payload, advance peer head
                        lines.append("    PHASE ring_put")
                        lines.append(f"    ST 0x{RING_BASE_OFF + (u * 16 + w) * LINE_BYTES:x} {payload_lines} sc0 peer={next_r} vc=lat")
                        lines.append(f"    {sync_fence}")
                        lines.append(f"    ATOMIC 0x{peer_head:x} 1 sc1 op=add dtype=i32 scope=system peer={next_r} signal=1 vc=lat")
                        lines.append("    WAITCNT 0 -1")
                        if next_r not in active_ranks:
                            ext_events.append({"cycle": 700, "addr": hex(head_addr_va), "value": 1, "op": "set"})
                    else:
                        # Consumer wave: wait on local head >= 1, consume, release tail
                        lines.append("    PHASE ring_wait")
                        lines.append(f"    LABEL ring_wait_{r}_{u}_{w}")
                        lines.append(f"    CBR ring_wait_{r}_{u}_{w} wait=0x{head_addr_va:x} until=1 op=ge")
                        lines.append("    PHASE ring_consume")
                        lines.append(f"    LD 0x{RING_BASE_OFF + (u * 16 + w) * LINE_BYTES:x} {payload_lines} sc0")
                        lines.append("    WAITCNT 0 -1")
                        lines.append("    MFMA 5 6 0 2")
                        lines.append(f"    ATOMIC 0x{tail_addr:x} 1 sc1 op=add dtype=i32 scope=system signal=1 vc=lat")
                        lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")

    elif kpath == "aiter_megamoe_fused":
        # Persistent MegaMoE kernel:
        #   - 154 KiB LDS (blocks concurrent co-residency on CDNA4 160 KiB LDS)
        #   - CLAIM_TICKET assigns owner (0) / producer (1..P) / consumer (rest)
        #   - CLAIM_TILE dynamically claims GEMM1/2 tiles striped per XCD
        #   - Write-through sc0 + WG fence vs legacy agent release fence
        wgs = max(3, min(max_wgs_per_rank, 6))
        k_scale = max(1, min(4, int(round(int(cfg.hidden_dim) / 3584.0))))
        tok_scale = max(1, min(6, 1 + int(cfg.tokens_per_rank) // 128))
        recv = routing.get("rank_recv_tokens") or [max(1, int(cfg.tokens_per_rank))] * R
        mean_tok = max(1.0, sum(recv[:R]) / max(1, min(R, len(recv))))
        for r in active_ranks:
            next_r = (r + 1) % R
            r_tok = recv[r] if r < len(recv) else mean_tok
            skew_mult = max(0.75, min(2.0, r_tok / mean_tok))
            rank_tiles = max(4, min(28, int(round((wgs + tok_scale * 2) * skew_mult))))
            ticket_addr = FLAG_BASE_OFF + (r * 256) * LINE_BYTES
            tile_cnt_addr = FLAG_BASE_OFF + (r * 256 + 1) * LINE_BYTES
            ready_flag_self = FLAG_BASE_OFF + (r * 256 + 2) * LINE_BYTES
            ready_flag_self_va = (r << GPU_SHIFT) | ready_flag_self
            ready_flag_peer = FLAG_BASE_OFF + (next_r * 256 + 2) * LINE_BYTES
            # Note: owner/producer/consumer share deterministic labels inside each WG
            for u in range(wgs):
                xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                lines.append(f"WG gpu={r} xcd={xcd} vgprs=128 lds=157696 granularity=fine")
                for w in range(min(4, waves_per_wg)):
                    lines.append("  WAVE")
                    if not use_wt:
                        # Dirty local L2 lines to make device release fence flush real writebacks
                        for d in range(dirty_lines_per_wg):
                            lines.append(f"    ST 0x{LOCAL_ACT_OFF + (r * 64 + u * 8 + d) * LINE_BYTES:x} 1")
                    # Thread/wave 0 claims role ticket dynamically
                    lines.append("    PHASE ticket_claim")
                    lines.append(
                        f"    CLAIM_TICKET 0x{ticket_addr:x} owner=role_owner_{r}_{u}_{w} "
                        f"producer=role_prod_{r}_{u}_{w} consumer=role_cons_{r}_{u}_{w} producers=2"
                    )
                    lines.append(f"    LABEL role_owner_{r}_{u}_{w}")
                    lines.append("    PHASE dispatch_put")
                    lines.append(f"    ATOMIC 0x{ready_flag_peer:x} 1 sc1 op=add dtype=i32 scope=system peer={next_r} signal=1 vc=lat")
                    if next_r not in active_ranks:
                        ext_events.append({"cycle": 500, "addr": hex(ready_flag_self_va), "value": 1, "op": "set"})
                    lines.append(f"    BR claim_loop_{r}_{u}_{w}")
                    lines.append(f"    LABEL role_prod_{r}_{u}_{w}")
                    lines.append("    PHASE dispatch_put")
                    lines.append(f"    ST 0x{SYMM_HEAP_OFF + u * 4 * LINE_BYTES:x} {max(2, payload_lines // 2)} {store_mod} peer={next_r} vc=lat".strip())
                    lines.append(f"    {sync_fence}")
                    lines.append(f"    ATOMIC 0x{ready_flag_peer:x} 1 sc1 op=add dtype=i32 scope=system peer={next_r} signal=1 vc=lat")
                    lines.append(f"    BR claim_loop_{r}_{u}_{w}")
                    lines.append(f"    LABEL role_cons_{r}_{u}_{w}")
                    lines.append("    PHASE dispatch_wait")
                    lines.append(f"    LABEL spin_mm_{r}_{u}_{w}")
                    lines.append(f"    CBR spin_mm_{r}_{u}_{w} wait=0x{ready_flag_self_va:x} until=1 op=ge")
                    lines.append(f"    LABEL claim_loop_{r}_{u}_{w}")
                    lines.append("    PHASE tile_gemm")
                    lines.append(
                        f"    CLAIM_TILE 0x{tile_cnt_addr:x} done=tile_done_{r}_{u}_{w} "
                        f"tiles={rank_tiles} stride=8192 xcd_stripe={1 if cfg.cu_placement == 'xcd_striped' else 0}"
                    )
                    lines.append(f"    LD 0x{WEIGHT_OFF + u * 4096 + w * 512:x} 4 nt")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    LDS 4 2 -1 -1 r128")
                    lines.append("    WAITCNT -1 0")
                    for _ in range(k_scale):
                        lines.append("    MFMA 5 6 0 2")
                        lines.append("    MFMA 5 7 0 2")
                    lines.append(f"    BR claim_loop_{r}_{u}_{w}")
                    lines.append(f"    LABEL tile_done_{r}_{u}_{w}")
                    lines.append("    PHASE epilogue_fence")
                    lines.append(f"    {sync_fence}")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")

    elif kpath == "sdma_4stage_bench":
        # Parameterized single-message-size LSA vs 4-stage SDMA microbenchmark (§5.11, §5.12)
        mbytes = max(LINE_BYTES, int(sdma_msg_bytes if sdma_msg_bytes is not None else sdma_bytes))
        total_lines = max(1, mbytes // LINE_BYTES)
        for r in active_ranks:
            next_r = (r + 1) % R
            peer2 = (r + 2) % R if R > 2 else next_r
            lines.append(f"WG gpu={r} xcd=0 vgprs=64 lds=8192 granularity=fine")
            lines.append("  WAVE")
            if transport == "sdma":
                sig_va = ((next_r << GPU_SHIFT) | (FLAG_BASE_OFF + 0x500))
                lines.append(
                    f"    SDMA 0x{KV_BULK_OFF:x} 0x{SYMM_HEAP_OFF:x} {mbytes} "
                    f"peer={next_r} vc=bulk signal=0x{sig_va:x}:1"
                )
                if include_sdma_cmds:
                    lines.append(
                        f"    SDMA_BCST 0x{KV_BULK_OFF:x} 0x{SYMM_HEAP_OFF + 0x10000:x} "
                        f"0x{SYMM_HEAP_OFF + 0x20000:x} {max(4096, mbytes // 4)} peer={next_r} peer2={peer2} vc=bulk"
                    )
                    lines.append(f"    SDMA_ATOMIC 0x{FLAG_BASE_OFF + 0x600:x} peer={next_r} signal=1 vc=lat")
                lines.append("    SDMA_QUIET")
            else:
                # Non-blocking LSA putnbi loop: pipeline up to 32 lines (4 KB) per WAITCNT 0 -1
                lines_per_iter = 32
                full_iters = total_lines // lines_per_iter
                rem_lines = total_lines % lines_per_iter
                if full_iters > 0:
                    lines.append(f"    LOOP {full_iters} {lines_per_iter * LINE_BYTES}")
                    for j in range(8):
                        lines.append(f"      ST 0x{SYMM_HEAP_OFF + j * 4 * LINE_BYTES:x} 4 sc0 peer={next_r} vc=lat")
                    lines.append("      WAITCNT 0 -1")
                    lines.append("    ENDLOOP")
                if rem_lines > 0:
                    base_rem = SYMM_HEAP_OFF + full_iters * lines_per_iter * LINE_BYTES
                    idx = 0
                    while idx < rem_lines:
                        chunk = min(4, rem_lines - idx)
                        lines.append(f"    ST 0x{base_rem + idx * LINE_BYTES:x} {chunk} sc0 peer={next_r} vc=lat")
                        idx += chunk
                    lines.append("    WAITCNT 0 -1")
                lines.append("    FENCE scope=wg sem=rel")
            lines.append("    EXIT")
            lines.append("  ENDWAVE")
            lines.append("ENDWG")

    elif kpath == "nuna_b1_bench":
        # B1 dependent-chain remote load/atomic microbenchmark (§7.9, §7.12):
        # WGs span all XCDs/IODs on GPU 0 and issue serial WAITCNT-gated remote batches so
        # every cross-IOD hop penalty lands directly on the critical path (not hidden by barriers).
        xcds = max(1, int(hw.get("xcds_per_gpu", 2)))
        wgs = max(xcds, min(8, xcds))
        peer_r = 1 if R > 1 else 0
        for u in range(wgs):
            lines.append(f"WG gpu=0 xcd={u % xcds} vgprs=64 lds=4096 granularity=fine")
            lines.append("  WAVE")
            lines.append("    LOOP 16 128")
            for k in range(4):
                off = SYMM_HEAP_OFF + (u * 32 + k) * LINE_BYTES
                lines.append(f"      LD 0x{off:x} 1 sc0 peer={peer_r} vc=lat")
                lines.append("      WAITCNT 0 -1")
            lines.append("    ENDLOOP")
            lines.append("    EXIT")
            lines.append("  ENDWAVE")
            lines.append("ENDWG")

    elif kpath == "dual_batch_overlap":
        # M5 dual-batch: micro-batch A GEMM MFMA overlapped with micro-batch B SDMA EP comm
        wgs = max(2, min(4, max_wgs_per_rank))
        comm_bytes = max(131072, min(2 * 1024 * 1024, sdma_bytes))
        for r in active_ranks:
            next_r = (r + 1) % R
            if dual_batch_sequential:
                # Sequential: GEMM completes fully, then launch gap, then comm runs
                for u in range(wgs):
                    xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                    lines.append(f"WG gpu={r} xcd={xcd} vgprs=96 lds=32768 granularity=fine")
                    for w in range(min(4, waves_per_wg)):
                        lines.append("  WAVE")
                        lines.append("    PHASE compute_gemm")
                        lines.append(f"    LOOP {gemm_iters} 256")
                        lines.append(f"      LD 0x{WEIGHT_OFF + (u * 4 + w) * 1024:x} 4 nt")
                        lines.append("      WAITCNT 0 -1")
                        lines.append("      MFMA 5 6 0 2")
                        lines.append("      MFMA 5 7 0 2")
                        lines.append("    ENDLOOP")
                        lines.append("    BARRIER")
                        if u == 0 and w == 0:
                            lines.append(f"    NOP {max(500, int(float(hw.get('kernel_launch_us', 3.0)) * float(hw.get('clock_ghz', 2.4)) * 1000))}")
                            lines.append("    PHASE ep_comm")
                            lines.append(f"    SDMA 0x{SYMM_HEAP_OFF:x} 0x{SYMM_HEAP_OFF:x} {comm_bytes} peer={next_r} vc=bulk")
                            lines.append("    SDMA_QUIET")
                        lines.append("    EXIT")
                        lines.append("  ENDWAVE")
                    lines.append("ENDWG")
            else:
                # Dual-batch overlapped: WG 0 issues SDMA immediately while other WGs run GEMM MFMA
                for u in range(wgs):
                    xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                    lines.append(f"WG gpu={r} xcd={xcd} vgprs=96 lds=32768 granularity=fine")
                    for w in range(min(4, waves_per_wg)):
                        lines.append("  WAVE")
                        if u == 0 and w == 0:
                            lines.append("    PHASE ep_comm")
                            lines.append(f"    SDMA 0x{SYMM_HEAP_OFF:x} 0x{SYMM_HEAP_OFF:x} {comm_bytes} peer={next_r} vc=bulk")
                        lines.append("    PHASE compute_gemm")
                        lines.append(f"    LOOP {gemm_iters} 256")
                        lines.append(f"      LD 0x{WEIGHT_OFF + (u * 4 + w) * 1024:x} 4 nt")
                        lines.append("      WAITCNT 0 -1")
                        lines.append("      MFMA 5 6 0 2")
                        lines.append("      MFMA 5 7 0 2")
                        lines.append("    ENDLOOP")
                        if u == 0 and w == 0:
                            lines.append("    SDMA_QUIET")
                        lines.append("    EXIT")
                        lines.append("  ENDWAVE")
                    lines.append("ENDWG")

    else:  # mixed_kv_interference
        # Decode latency-sensitive EP packets (vc=lat) running alongside heavy bulk SDMA KV transfer (vc=bulk)
        wgs = max(2, min(4, max_wgs_per_rank))
        raw_bg_kv = float(cfg.bg_kv_gbps)
        kv_bytes = int(raw_bg_kv * 2048) if raw_bg_kv > 0.0 else 0
        for r in active_ranks:
            next_r = (r + 1) % R
            for u in range(wgs):
                xcd = u % max(1, int(hw.get("xcds_per_gpu", 2)))
                lines.append(f"WG gpu={r} xcd={xcd} vgprs=64 lds=16384 granularity=fine")
                for w in range(min(4, waves_per_wg)):
                    lines.append("  WAVE")
                    if u == 0 and w == 0 and kv_bytes > 0:
                        lines.append("    PHASE kv_bg_io")
                        # Background bulk KV transfer saturating VC_BULK
                        for b in range(4):
                            lines.append(
                                f"    SDMA 0x{KV_BULK_OFF + b * kv_bytes:x} 0x{KV_BULK_OFF + b * kv_bytes:x} "
                                f"{kv_bytes} peer={next_r} vc=bulk"
                            )
                    # Latency-sensitive decode EP peer load/store (VC_LATENCY)
                    lines.append("    PHASE ep_comm")
                    lines.append("    LOOP 4 128")
                    lines.append(f"      ST 0x{SYMM_HEAP_OFF + (u * 8 + w) * LINE_BYTES:x} 2 sc0 peer={next_r} vc=lat")
                    lines.append(f"      LD 0x{SYMM_HEAP_OFF + (u * 8 + w) * LINE_BYTES:x} 2 sc0 peer={next_r} vc=lat")
                    lines.append("      WAITCNT 0 -1")
                    lines.append("    ENDLOOP")
                    if u == 0 and w == 0:
                        lines.append("    SDMA_QUIET")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                lines.append("ENDWG")

    with open(htr_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    sig_path = ""
    if ext_events:
        sig_path = os.path.join(out_dir, "signal_events.json")
        with open(sig_path, "w", encoding="utf-8") as f:
            json.dump(ext_events, f, indent=1)

    flydsl_tuning = None
    mori_tuning = None
    if cfg.kernel_path == "aiter_megamoe_fused":
        try:
            from modules.kernel_isa.src.io_image_extractor import lookup_flydsl_megamoe_tuning
            local_experts = max(1, int(cfg.num_experts) // max(1, R))
            flydsl_tuning = {
                "dispatch": lookup_flydsl_megamoe_tuning(
                    "dispatch", cfg.dtype, cfg.hidden_dim, cfg.top_k, cfg.tokens_per_rank,
                    local_expert_num=local_experts,
                ),
                "combine": lookup_flydsl_megamoe_tuning(
                    "combine", cfg.dtype, cfg.hidden_dim, cfg.top_k, cfg.tokens_per_rank,
                    local_expert_num=local_experts,
                ),
            }
        except Exception:
            flydsl_tuning = None
    elif cfg.kernel_path == "mori_ep_staged":
        try:
            from modules.kernel_isa.src.kernel_store import lookup_mori_launch_config
            hw_arch = "gfx942" if "mi300" in str(cfg.hardware_id).lower() or "cdna3" in str(cfg.hardware_id).lower() else "gfx950"
            mori_tuning = {
                "dispatch": lookup_mori_launch_config(
                    phase="dispatch", ngpu=int(cfg.num_ranks), batch_tokens=int(cfg.tokens_per_rank),
                    hidden_dim=int(cfg.hidden_dim), dtype=str(cfg.dtype), arch=hw_arch,
                ),
                "combine": lookup_mori_launch_config(
                    phase="combine", ngpu=int(cfg.num_ranks), batch_tokens=int(cfg.tokens_per_rank),
                    hidden_dim=int(cfg.hidden_dim), dtype=str(cfg.dtype), arch=hw_arch,
                ),
            }
        except Exception:
            mori_tuning = None

    from modules.kernel_isa.src.execution_binding import audit_comm_htr_contract
    _contract = audit_comm_htr_contract(lines, strict=False)
    _binding_check = {
        "schema": "hsim.binding_check.v2",
        "frontend": "comm_htr_builder_audited_v1",
        "ok": bool(_contract.ok),
        "plan_id": f"studio_{kpath}",
        "whole_binary": False,
        "dropped_branch_ops": 0,
        "contract": _contract.to_dict(),
    }

    return {
        "htr_path": htr_path,
        "routes_path": routes_path,
        "plan_path": plan_path,
        "signal_events_path": sig_path,
        "cpu_arch": cpu_arch,
        "num_ranks_simulated": len(active_ranks),
        "total_ranks": R,
        "requested_ranks": int(cfg.num_ranks),
        "active_ranks": active_ranks,
        "sim_scale": sim_scale,
        "mesh_all_to_all": bool(use_mesh and kpath in ("mori_ep_staged", "custom_allreduce_1stage", "custom_allreduce_2stage")),
        "payload_lines": int(payload_lines),
        "target_wire_bytes": int(target_wire_bytes),
        "simulated_wire_bytes": int(simulated_wire_bytes),
        "payload_scale_factor": round(payload_scale_factor, 4),
        "payload_clamped": bool(target_wire_bytes > simulated_wire_bytes),
        "flydsl_tuning": flydsl_tuning,
        "mori_tuning": mori_tuning,
        "frontend": "comm_htr_builder_audited_v1",
        "binding_check": _binding_check,
    }
