"""
modules/kernel_isa/src/comm_ir.py — S3 Communication IR Annotation Layer.

Overlays structured communication semantics onto microarchitectural compute IR / CFG
basic blocks without rewriting compute opcodes (Design v0.2, Sections 5.1-5.10):
  - Compute simulator continues executing every LD/ST/ATOMIC/WAITCNT/BARRIER on CU.
  - Annotations inform the unified IO network graph what each post-L2 memory transaction
    represents: buffer_id, addr_class, access_pattern (pointer_table / flat_va_arith /
    srd_buffer_desc), peer_rank, sync_id, req_kind, scope, mem_type, cache_policy
    (write_through / write_back / non_temporal), transport (LSA / SDMA / GDA config dim),
    coop_scope, primitive (aligned with rocSHMEM / MORI-CCO / ASTRA-sim 3.0), sig_op,
    cmp, epoch, and xcc_id_read.
  - Detects spin-wait loops (load/atomic -> compare -> back-edge CBR) and folds them
    into symbolic `wait_until(sync_id, cond)` entries.
  - Enforces Design Principle 3: unclassifiable global memory ops in comm kernels are
    explicitly listed in `unresolved_mem_ops` rather than silently treated as local.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple


COMM_PRIMITIVES = (
    "put",
    "put_signal",
    "get",
    "wait_until",
    "fence",
    "quiet",
    "atomic_ret",
    "local_mem",
)

COMM_KERNEL_HINTS = (
    "allreduce",
    "all_reduce",
    "mori",
    "alltoall",
    "deepep",
    "deep_ep",
    "megamoe",
    "dispatch",
    "combine",
    "comm_",
    "ep_",
    "quickreduce",
)


@dataclass
class CommIrAnnotation:
    block_id: str
    op_index: int
    opcode: str
    primitive: str  # put | put_signal | get | wait_until | fence | quiet | atomic_ret | local_mem
    buffer_id: str  # weights | activations | kv_cache | symmetric_heap | flag_region | ring_buffer | unresolved
    addr_class: str  # local | peer | sync_var | ring_data | unresolved
    access_pattern: Dict[str, Any] = field(default_factory=dict)
    peer_rank: str = "self"  # symbolic: self | kernarg.peer_rank | loop.r | routing_plan.dst_rank
    sync_id: str = ""  # symbolic: (buffer_id, rank, index)
    req_kind: str = "non_posted_load"  # posted_store | non_posted_load | atomic_ret | ack_write
    scope: str = "workgroup"  # workgroup | agent | system
    mem_type: str = "cached"  # cached | uncached | fine_grained | coarse_grained
    cache_policy: str = "write_back"  # write_through | write_back | non_temporal
    transport: str = "lsa"  # lsa | sdma | gda (configuration dimension, not IR opcode)
    coop_scope: str = "wave"  # thread | wave | workgroup | block
    sig_op: str = ""  # SET | ADD | INC | ""
    cmp: str = ""  # EQ | GE | ""
    epoch_enabled: bool = False
    xcc_id_read: bool = False
    tag: str = ""
    provenance: str = "isa_pattern"  # source_api | dwarf_inline | mlir_rocdl | isa_pattern
    confidence: str = "medium"  # high | medium | low
    bytes_per_wave: int = 0
    vc: str = "lat"  # lat | bulk (QoS virtual channel)
    sdma_src: str = ""  # symbolic source buffer/addr for SDMA/SDMA_BCST reads
    atomic_op: str = ""  # optional atomic op hint for atomic_if_supported checks
    atomic_dtype: str = ""  # optional atomic dtype hint for atomic_if_supported checks

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_comm_vc(
    *,
    domain: str = "",
    transport: str = "lsa",
    primitive: str = "",
    opcode: str = "",
    is_signal: bool = False,
) -> str:
    """Classify QoS virtual channel (`"lat"` | `"bulk"`) for a communication IR op."""
    op_u = str(opcode or "").strip().upper()
    prim_l = str(primitive or "").strip().lower()
    dom_l = str(domain or "").strip().lower()
    tr_l = str(transport or "lsa").strip().lower()
    if is_signal or op_u in ("SDMA_ATOMIC", "ATOMIC", "WAIT_UNTIL", "WAITCNT", "FENCE", "BARRIER"):
        return "lat"
    if prim_l in ("put_signal", "atomic_ret", "wait_until", "fence", "quiet"):
        return "lat"
    if dom_l == "rdma":
        return "bulk"
    if tr_l == "sdma" and prim_l in ("put", "get"):
        return "bulk"
    return "lat"


def check_comm_ir_atomics(annotations_or_ir: Any, *, arch: str = "gfx942") -> Dict[str, Any]:
    """Validate atomic ops in a `comm_ir` dict or annotation list via `atomic_if_supported()`."""
    from .execution_binding import atomic_if_supported

    if isinstance(annotations_or_ir, dict):
        anns = annotations_or_ir.get("annotations") or []
    elif isinstance(annotations_or_ir, (list, tuple)):
        anns = annotations_or_ir
    else:
        anns = []

    checked = 0
    supported = 0
    unsupported: List[Dict[str, Any]] = []
    for item in anns:
        d = item.to_dict() if hasattr(item, "to_dict") else (item if isinstance(item, dict) else None)
        if not isinstance(d, dict):
            continue
        a_op = str(d.get("atomic_op") or "").strip()
        a_dt = str(d.get("atomic_dtype") or d.get("dtype") or "").strip()
        if not a_op and not a_dt:
            continue
        res = atomic_if_supported(a_op or "add", a_dt or "i32", arch=arch)
        checked += 1
        if res["supported"]:
            supported += 1
        else:
            unsupported.append({
                "block_id": d.get("block_id", ""),
                "op_index": d.get("op_index", -1),
                **res,
            })
    return {
        "arch": str(arch or "gfx942"),
        "checked": checked,
        "supported": supported,
        "unsupported": unsupported,
        "ok": len(unsupported) == 0,
    }


def _infer_comm_family(co_filename: str, kernel_role: str = "") -> str:
    raw = f"{co_filename} {kernel_role}".lower()
    if "megamoe" in raw or "flydsl" in raw:
        return "aiter_megamoe"
    if "deepep" in raw or "deep_ep" in raw:
        return "rocm_deepep"
    if "mori" in raw or "alltoall" in raw or "ep_dispatch" in raw or "ep_combine" in raw or "epdispatch" in raw or "epcombine" in raw:
        return "mori_ep"
    if "allreduce" in raw or "all_reduce" in raw or "quickreduce" in raw:
        return "custom_allreduce"
    if any(k in raw for k in ("fmoe", "fused_moe", "moe_stage")):
        return "staged_moe_compute"
    return "compute_kernel"


def _decode_cache_and_scope(mods: List[str], op: str) -> Tuple[str, str, str]:
    """Decode AMD CDNA3/4 sc0/sc1/nt cache-control bits into (cache_policy, scope, mem_type)."""
    mset = {str(m).lower() for m in (mods or [])}
    if "sc1" in mset:
        # System-coherent bypass/write-through (cross-XCD / cross-GPU)
        return ("write_through", "system", "fine_grained")
    if "sc0" in mset:
        # Device/L2 write-through (avoids full device-release L2 dirty writeback ~6 us)
        return ("write_through", "agent", "fine_grained" if op == "ATOMIC" else "uncached")
    if "nt" in mset:
        return ("non_temporal", "agent", "uncached")
    return ("write_back", "workgroup", "cached")


def _build_wave_role_table(family: str) -> List[Dict[str, Any]]:
    if family == "aiter_megamoe":
        return [
            {
                "role": "owner",
                "assignment": "atomic_ticket == 0 (thread 0 fetch_add)",
                "waves": "1 WG (8 waves)",
                "primitives": ["atomic_ret", "put_signal", "wait_until"],
                "notes": "Initializes epoch counters and coordinates launch gate (~7 us optimized).",
            },
            {
                "role": "producer",
                "assignment": "atomic_ticket in [1..N_prod]",
                "waves": "Dynamic per-XCD striped WGs",
                "primitives": ["put", "put_signal", "fence"],
                "notes": "Histogram + token row dispatch via pointer table + write-through store (no 6 us device release).",
            },
            {
                "role": "consumer",
                "assignment": "remaining tickets up to 256 WGs (154/160 KiB LDS)",
                "waves": "Remaining WGs (8 waves each)",
                "primitives": ["atomic_ret", "wait_until", "get", "put_signal"],
                "notes": "Claims GEMM1/GEMM2/combine tiles by XCD stripe to preserve L2 weight locality; thread 0 spins on (epoch, count) while other waves wait at s_barrier.",
            },
        ]
    if family == "rocm_deepep":
        return [
            {
                "role": "channel_producer",
                "assignment": "wave_id % 2 == 0 (per SM/CU channel)",
                "waves": "Half waves per channel",
                "primitives": ["wait_until", "put", "put_signal", "fence"],
                "notes": "Checks ring tail via wait_until(>=), writes token payload, advances head.",
            },
            {
                "role": "channel_consumer",
                "assignment": "wave_id % 2 == 1",
                "waves": "Half waves per channel",
                "primitives": ["wait_until", "get", "put_signal"],
                "notes": "Waits on head >= next_slot, consumes tokens, releases tail credit.",
            },
        ]
    if family == "mori_ep":
        return [
            {
                "role": "ep_dispatcher",
                "assignment": "dispatch kernel / block-per-peer-rank",
                "waves": "4-8 waves/WG",
                "primitives": ["put", "put_signal", "quiet"],
                "notes": "Flat VA arithmetic: winBase + peerLsaRank * (stride4G << 32) + offset (LSA or SDMA).",
            },
            {
                "role": "ep_combiner",
                "assignment": "combine kernel (P2P read or push)",
                "waves": "4-8 waves/WG",
                "primitives": ["wait_until", "get", "quiet"],
                "notes": "P2P reads combined rows over xGMI LSA or offloads bulk copies to SDMA engine.",
            },
        ]
    if family == "custom_allreduce":
        return [
            {
                "role": "peer_reducer",
                "assignment": "All WGs striped across hidden_size / rank",
                "waves": "4 waves/WG",
                "primitives": ["wait_until", "get", "put", "fence"],
                "notes": "1-stage / 2-stage peer load/store across symmetric IPC pointers + optional fused RMSNorm.",
            },
        ]
    return [
        {
            "role": "compute_tile_worker",
            "assignment": "Grid tile (m_tile, n_tile, split_k)",
            "waves": "4-8 waves/WG",
            "primitives": ["local_mem"],
            "notes": "Pure local L2/HBM compute kernel; no peer communication instructions.",
        }
    ]


def annotate_cfg_with_comm_ir(
    blocks: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    *,
    co_filename: str,
    kernel_role: str = "",
    transport: str = "lsa",
    has_dwarf: bool = False,
    lds_bytes: int = 0,
    max_annotations: int = 240,
    block_ops_map: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    hsaco_meta: Optional[Dict[str, Any]] = None,
    mem_attribution: Optional[Dict[int, Any]] = None,
) -> Dict[str, Any]:
    """Build S3 Communication IR annotations and validation diagnostics on decoded CFG blocks."""
    from .hsaco_meta import summarize_hsaco_meta

    hsaco_summary = summarize_hsaco_meta(hsaco_meta) if hsaco_meta else None
    if hsaco_summary and hsaco_summary.get("has_metadata"):
        if not has_dwarf:
            has_dwarf = bool(hsaco_summary.get("has_dwarf"))
        if lds_bytes <= 0 and int(hsaco_summary.get("lds_bytes", 0)) > 0:
            lds_bytes = int(hsaco_summary["lds_bytes"])

    family = _infer_comm_family(co_filename, kernel_role)
    is_comm_kernel = family in ("aiter_megamoe", "rocm_deepep", "mori_ep", "custom_allreduce")
    norm_transport = transport.lower().strip() if transport else "lsa"
    if norm_transport not in ("lsa", "sdma", "gda"):
        norm_transport = "lsa"

    has_meta = bool(hsaco_summary and hsaco_summary.get("has_metadata"))
    role_counts = (hsaco_summary.get("role_counts") or {}) if has_meta else {}
    meta_ptr_form = str(hsaco_summary.get("ptr_form") or "") if has_meta else ""
    meta_has_peer_args = any(
        role_counts.get(r, 0) > 0 for r in ("flag_region", "peer_ptr_table", "symmetric_heap", "ring_buffer")
    )

    if has_dwarf:
        provenance = "dwarf_inline"
        base_confidence = "high"
    elif has_meta:
        provenance = "hsaco_kernarg_meta"
        base_confidence = "high"
    elif family == "aiter_megamoe":
        provenance = "mlir_rocdl"
        base_confidence = "medium"
    else:
        provenance = "isa_pattern"
        base_confidence = "medium" if is_comm_kernel else "high"

    # Identify blocks participating in tight back-edge loops (spin-wait candidates)
    back_edge_targets: Set[str] = set()
    back_edge_sources: Set[str] = set()
    for e in edges or []:
        if e.get("is_back_edge") or e.get("kind") == "loop_back":
            src_id = str(e.get("src") or e.get("from") or "")
            dst_id = str(e.get("dst") or e.get("to") or "")
            if src_id:
                back_edge_sources.add(src_id)
            if dst_id:
                back_edge_targets.add(dst_id)

    annotations: List[CommIrAnnotation] = []
    folded_waits: List[Dict[str, Any]] = []
    unresolved_mem_ops: List[Dict[str, Any]] = []

    primitive_counts: Dict[str, int] = {}
    peer_mem_ops = 0
    peer_bytes_per_wave = 0
    local_mem_ops = 0
    local_bytes_per_wave = 0
    write_through_stores = 0
    system_fences = 0

    for blk in blocks or []:
        bid = str(blk.get("id", "BB0"))
        ops = (
            block_ops_map.get(bid)
            if (block_ops_map is not None and bid in block_ops_map)
            else (blk.get("ops") or blk.get("sample_ops") or [])
        )
        total_blk_insts = int(blk.get("inst_count") or len(ops))
        is_spin_block = bid in back_edge_sources and bid in back_edge_targets
        has_load_or_atomic = any(o.get("op") in ("LD", "ATOMIC") for o in ops)
        has_atomic = any(o.get("op") == "ATOMIC" for o in ops)
        has_st = any(o.get("op") == "ST" for o in ops)
        has_coherent_ld = any(
            o.get("op") == "LD" and ("sc0" in str(o.get("detail", "")) or "sc1" in str(o.get("detail", "")))
            for o in ops
        )
        has_mfma = any(o.get("op") == "MFMA" for o in ops)
        has_cbr = any(o.get("op") == "CBR" for o in ops)

        # Detect spin-wait loop pattern: small back-edge block with LD/ATOMIC + compare + CBR,
        # no MFMA, and not a bulk memcpy/gather loop (no plain ST unless atomic/coherent poll)
        if (
            is_comm_kernel
            and is_spin_block
            and has_load_or_atomic
            and has_cbr
            and not has_mfma
            and total_blk_insts <= 24
            and (not has_st or has_atomic or has_coherent_ld)
        ):
            sync_buf = "ring_buffer" if family == "rocm_deepep" else "flag_region"
            cmp_op = "GE" if family in ("rocm_deepep", "aiter_megamoe") else "EQ"
            sync_id = f"({sync_buf}, rank=self, idx={bid})"
            folded_waits.append({
                "block_id": bid,
                "sync_id": sync_id,
                "cmp": cmp_op,
                "epoch_enabled": family == "aiter_megamoe",
                "coop_scope": "thread" if family == "aiter_megamoe" else "wave",
                "folded_inst_count": total_blk_insts,
                "semantics": f"wait_until({sync_id}, cond=(epoch, {cmp_op} expected))",
            })
            if len(annotations) < max_annotations:
                annotations.append(
                    CommIrAnnotation(
                        block_id=bid,
                        op_index=0,
                        opcode="WAIT_UNTIL",
                        primitive="wait_until",
                        buffer_id=sync_buf,
                        addr_class="sync_var",
                        access_pattern={"kind": "sync_poll", "ptr_form": "srd_buffer_desc", "base_sym": f"{sync_buf}_base", "stride_bytes": 4},
                        peer_rank="self",
                        sync_id=sync_id,
                        req_kind="non_posted_load",
                        scope="system",
                        mem_type="fine_grained",
                        cache_policy="write_through",
                        transport=norm_transport,
                        coop_scope="thread" if family == "aiter_megamoe" else "wave",
                        sig_op="",
                        cmp=cmp_op,
                        epoch_enabled=family == "aiter_megamoe",
                        xcc_id_read=family == "aiter_megamoe",
                        tag=f"{family}:wait_spin",
                        provenance=provenance,
                        confidence=base_confidence,
                        bytes_per_wave=4,
                        vc="lat",
                        sdma_src="",
                    )
                )
            primitive_counts["wait_until"] = primitive_counts.get("wait_until", 0) + 1

        for op_idx, ins in enumerate(ops):
            op = str(ins.get("op", ""))
            detail = str(ins.get("detail", ""))
            mods: List[str] = []
            m_mod = re.search(r"\[([^\]]+)\]", detail)
            if m_mod:
                mods = [tok.strip().lower() for tok in m_mod.group(1).split() if tok.strip()]

            nlines = 1
            if "lines=" in detail:
                try:
                    nlines = int(detail.split("lines=")[1].split()[0])
                except Exception:
                    nlines = 1
            nbytes = nlines * 128

            cache_policy, scope, mem_type = _decode_cache_and_scope(mods, op)

            if op == "ATOMIC":
                is_peer_sync = is_comm_kernel or ("sc1" in mods)
                if family == "aiter_megamoe":
                    prim = "atomic_ret" if op_idx < 12 else "put_signal"
                    buf_id = "flag_region"
                    sync_id = f"(flag_region, rank={'self' if prim == 'atomic_ret' else 'peer'}, idx=tile_cnt_{bid})"
                    sig_op = "ADD"
                    peer_sym = "self" if prim == "atomic_ret" else "routing_plan.dst_rank"
                elif is_peer_sync:
                    prim = "put_signal"
                    buf_id = "ring_buffer" if family == "rocm_deepep" else "flag_region"
                    sync_id = f"({buf_id}, rank=peer, idx=sig_{bid}_{op_idx})"
                    sig_op = "INC" if family == "mori_ep" else "ADD"
                    peer_sym = "kernarg.peer_rank"
                else:
                    prim = "atomic_ret"
                    buf_id = "activations"
                    sync_id = f"(activations, rank=self, idx=atomic_{bid}_{op_idx})"
                    sig_op = "ADD"
                    peer_sym = "self"

                if peer_sym != "self":
                    peer_mem_ops += 1
                    peer_bytes_per_wave += nbytes
                else:
                    local_mem_ops += 1
                    local_bytes_per_wave += nbytes

                primitive_counts[prim] = primitive_counts.get(prim, 0) + 1
                if len(annotations) < max_annotations:
                    annotations.append(
                        CommIrAnnotation(
                            block_id=bid,
                            op_index=op_idx,
                            opcode=op,
                            primitive=prim,
                            buffer_id=buf_id,
                            addr_class="sync_var" if is_peer_sync else "local",
                            access_pattern={
                                "kind": "atomic_counter",
                                "ptr_form": "pointer_table" if family == "aiter_megamoe" else "flat_va_arith",
                                "base_sym": f"{buf_id}_base",
                                "stride_bytes": 4,
                            },
                            peer_rank=peer_sym,
                            sync_id=sync_id,
                            req_kind="atomic_ret" if prim == "atomic_ret" else "ack_write",
                            scope="system" if peer_sym != "self" else scope,
                            mem_type="fine_grained",
                            cache_policy="write_through",
                            transport=norm_transport,
                            coop_scope="thread" if family == "aiter_megamoe" else "wave",
                            sig_op=sig_op,
                            cmp="",
                            epoch_enabled=family == "aiter_megamoe",
                            xcc_id_read=family == "aiter_megamoe",
                            tag=f"{family}:{prim}",
                            provenance=provenance,
                            confidence=base_confidence,
                            bytes_per_wave=nbytes,
                            vc=classify_comm_vc(transport=norm_transport, primitive=prim, opcode=op, is_signal=True),
                            sdma_src="",
                            atomic_op=sig_op.lower() if sig_op else "add",
                            atomic_dtype="i32",
                        )
                    )

            elif op in ("LD", "ST", "ASYNC"):
                # Orthogonal pointer-provenance classification (ptr_taint Tier 1..4) when available;
                # never conflates ISA sc0/sc1 cache modifiers with cross-GPU peer topology!
                ins_pc = ins.get("pc")
                pc_int = None
                if ins_pc is not None:
                    try:
                        pc_int = int(ins_pc, 0) if isinstance(ins_pc, str) else int(ins_pc)
                    except (TypeError, ValueError):
                        pc_int = None
                attr_obj = (
                    mem_attribution.get(pc_int)
                    if (isinstance(mem_attribution, dict) and pc_int is not None)
                    else None
                )
                is_peer_op = False
                is_sig_store = False
                attr_buf_id = ""
                attr_addr_class = ""
                attr_mtype = ""
                attr_tier = ""
                attr_conf = ""
                if attr_obj is not None:
                    is_peer_op = bool(attr_obj.is_peer)
                    is_sig_store = bool(attr_obj.is_peer_sync)
                    attr_buf_id = (
                        "flag_region" if attr_obj.region_role == "flag_sync"
                        else ("ring_buffer" if attr_obj.region_role == "ring_buf" else "symmetric_heap")
                    )
                    attr_addr_class = (
                        "sync_var" if attr_obj.region_role == "flag_sync"
                        else ("ring_data" if attr_obj.region_role == "ring_buf" else ("peer" if is_peer_op else "local"))
                    )
                    attr_mtype = str(attr_obj.pte_mtype or "")
                    attr_tier = str(attr_obj.tier or "")
                    attr_conf = str(attr_obj.confidence or "")
                elif is_comm_kernel:
                    has_coh = ("sc1" in mods) or ("sc0" in mods)
                    if has_meta:
                        is_peer_op = has_coh or (op == "ST" and meta_has_peer_args and "nt" not in mods)
                    else:
                        is_peer_op = has_coh or op == "ST" or family in ("custom_allreduce", "mori_ep")

                if is_peer_op:
                    if attr_obj is None:
                        is_sig_store = op == "ST" and ("sc1" in mods) and nlines <= 2
                    if is_sig_store:
                        prim = "put_signal"
                        req_kind = "ack_write"
                        if cache_policy == "write_through":
                            write_through_stores += 1
                    elif op == "ST":
                        prim = "put"
                        req_kind = "ack_write" if "sc1" in mods else "posted_store"
                        if cache_policy == "write_through":
                            write_through_stores += 1
                    else:
                        prim = "get"
                        req_kind = "non_posted_load"

                    ptr_form = (
                        meta_ptr_form
                        if (has_meta and meta_ptr_form)
                        else (
                            "pointer_table"
                            if family == "aiter_megamoe"
                            else ("flat_va_arith" if family == "mori_ep" else "srd_buffer_desc")
                        )
                    )
                    buf_id = attr_buf_id or (
                        "flag_region"
                        if is_sig_store
                        else ("ring_buffer" if family == "rocm_deepep" else "symmetric_heap")
                    )
                    peer_sym = (
                        "routing_plan.dst_rank"
                        if family in ("aiter_megamoe", "rocm_deepep", "mori_ep")
                        else "loop.peer_rank"
                    )
                    peer_mem_ops += 1
                    peer_bytes_per_wave += nbytes
                    primitive_counts[prim] = primitive_counts.get(prim, 0) + 1

                    if len(annotations) < max_annotations:
                        annotations.append(
                            CommIrAnnotation(
                                block_id=bid,
                                op_index=op_idx,
                                opcode=op,
                                primitive=prim,
                                buffer_id=buf_id,
                                addr_class=attr_addr_class or ("sync_var" if is_sig_store else ("ring_data" if family == "rocm_deepep" else "peer")),
                                access_pattern={
                                    "kind": "flag_write" if is_sig_store else "affine_stream",
                                    "ptr_form": ptr_form,
                                    "base_sym": "winBase + peerLsaRank * (stride4G << 32)" if ptr_form == "flat_va_arith" else f"{buf_id}[peer_rank]",
                                    "stride_bytes": nbytes,
                                    "iter_var": "k_tile",
                                },
                                peer_rank=peer_sym,
                                sync_id=f"(flag_region, rank=peer, idx=sig_{bid}_{op_idx})" if is_sig_store else "",
                                req_kind=req_kind,
                                scope="system" if "sc1" in mods else ("agent" if "sc0" in mods else "workgroup"),
                                mem_type=attr_mtype or ("fine_grained" if is_sig_store else ("uncached" if cache_policy == "write_through" else mem_type)),
                                cache_policy=cache_policy,
                                transport=norm_transport,
                                coop_scope="wave" if op != "ST" else ("workgroup" if family == "mori_ep" else "wave"),
                                sig_op="SET" if is_sig_store else "",
                                cmp="",
                                epoch_enabled=family == "aiter_megamoe",
                                xcc_id_read=family == "aiter_megamoe",
                                tag=f"{family}:{prim}",
                                provenance=attr_tier or provenance,
                                confidence=attr_conf or base_confidence,
                                bytes_per_wave=nbytes,
                                vc=classify_comm_vc(
                                    transport=norm_transport,
                                    primitive=prim,
                                    opcode=op,
                                    is_signal=is_sig_store,
                                ),
                                sdma_src=(
                                    ""
                                    if (norm_transport != "sdma" or is_sig_store)
                                    else ("local.activations_src" if op == "ST" else f"peer.{buf_id}_src")
                                ),
                            )
                        )
                else:
                    # Local HBM/L2 memory op — check Principle 3 unresolved guard in comm kernels.
                    # When orthogonal pointer attribution (`attr_obj`) resolved this PC, trust its
                    # classification and flag unresolved only if `region_role == "unresolved"`.
                    if attr_obj is not None:
                        if attr_obj.region_role == "unresolved":
                            unresolved_mem_ops.append({
                                "block_id": bid,
                                "op_index": op_idx,
                                "opcode": op,
                                "detail": detail,
                                "reason": f"Unresolved memory op at pc={hex(attr_obj.pc)} (tier={attr_obj.tier}).",
                            })
                    elif is_comm_kernel and not has_dwarf and "srd=0" in detail and op == "LD":
                        unresolved_mem_ops.append({
                            "block_id": bid,
                            "op_index": op_idx,
                            "opcode": op,
                            "detail": detail,
                            "reason": "Global load via SRD 0 without DWARF symbol attribution (could be peer pointer table or local activation); flagged instead of assuming local.",
                        })
                    local_mem_ops += 1
                    local_bytes_per_wave += nbytes
                    primitive_counts["local_mem"] = primitive_counts.get("local_mem", 0) + 1

            elif op == "WAITCNT":
                # vmcnt=0 in a comm kernel corresponds to quiet/completion wait on outstanding IO
                if is_comm_kernel and "vmcnt=0" in detail:
                    prim = "quiet"
                    primitive_counts["quiet"] = primitive_counts.get("quiet", 0) + 1
                    if len(annotations) < max_annotations:
                        annotations.append(
                            CommIrAnnotation(
                                block_id=bid,
                                op_index=op_idx,
                                opcode=op,
                                primitive="quiet",
                                buffer_id="symmetric_heap",
                                addr_class="sync_var",
                                access_pattern={"kind": "scoreboard_drain"},
                                peer_rank="all_peers",
                                sync_id="",
                                req_kind="ack_write",
                                scope="agent",
                                mem_type="fine_grained",
                                cache_policy="write_through",
                                transport=norm_transport,
                                coop_scope="wave",
                                tag=f"{family}:vmcnt_quiet",
                                provenance=provenance,
                                confidence=base_confidence,
                                bytes_per_wave=0,
                                vc="lat",
                                sdma_src="",
                            )
                        )
            elif op == "BARRIER":
                if is_comm_kernel:
                    system_fences += 1
                    primitive_counts["fence"] = primitive_counts.get("fence", 0) + 1

    # Occupancy & co-residency check (Design §4.1, §5.9: MegaMoE fused uses ~154/160 KiB LDS,
    # whereas FlyDSL standalone intranode dispatch/combine kernels legitimately use 0 / 64 B LDS)
    if lds_bytes > 0:
        lds_kib = round(lds_bytes / 1024.0, 2)
    elif has_meta:
        lds_kib = 0.0
    else:
        lds_kib = 154.0 if (family == "aiter_megamoe" and "intranode" not in co_filename.lower()) else 0.0
    co_residency_warning = ""
    if lds_kib >= 120.0:
        co_residency_warning = f"High LDS footprint ({lds_kib:.1f} KiB / 160 KiB CDNA4 LDS): blocks concurrent co-residency of other workgroups on the same CU."

    atomic_check = check_comm_ir_atomics(annotations)

    return {
        "schema": "hsim.comm_ir.v1",
        "kernel_family": family,
        "is_comm_kernel": is_comm_kernel,
        "transport_config": norm_transport,
        "provenance": provenance,
        "confidence": base_confidence,
        "has_dwarf": has_dwarf,
        "kernarg_summary": hsaco_summary,
        "primitive_counts": primitive_counts,
        "wave_role_table": _build_wave_role_table(family),
        "folded_waits": folded_waits,
        "annotations": [a.to_dict() for a in annotations],
        "unresolved_mem_ops": unresolved_mem_ops[:40],
        "validation": {
            "peer_mem_ops_per_wave": peer_mem_ops,
            "peer_bytes_per_wave": peer_bytes_per_wave,
            "local_mem_ops_per_wave": local_mem_ops,
            "local_bytes_per_wave": local_bytes_per_wave,
            "write_through_stores": write_through_stores,
            "wg_fences_barriers": system_fences,
            "folded_spin_waits": len(folded_waits),
            "unresolved_count": len(unresolved_mem_ops),
            "lds_kib": lds_kib,
            "co_residency_warning": co_residency_warning,
            "write_through_saves_device_release": write_through_stores > 0 and family == "aiter_megamoe",
            "atomic_check": atomic_check,
        },
    }
