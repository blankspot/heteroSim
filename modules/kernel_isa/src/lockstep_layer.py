"""
modules/kernel_isa/src/lockstep_layer.py — Arbitrary N-GPU, Full-Payload,
Cross-Layer Continuous Lockstep Real `.co` Compiler & Runner.

Unifies:
  1. Peer-Aware Real `.co` Lifter:
     - Disassembles genuine AMDGPU HSACO `.co` binaries via `isa_extractor.parse_co_file_cached`.
     - Retains complete CDNA3/CDNA4 physical register files, MFMA/VALU/SFU/LDS/WAITCNT,
       and CFG control flow.
     - Performs static semantic binding for communication `.co` binaries (symmetric heap
       peer stores/loads, release fences, system-scope causal `ATOMIC signal=1`, and
       event-driven `CBR wait=flag_va until=expected_peers`), with optional `rocprofv3`
       dynamic VA override.
     - Assigns physically linked activation VA regions across consecutive kernels so real
       cross-kernel L2/MALL cache residency is preserved inside `heterosim_cpu`.
  2. Arbitrary N-GPU Topology Generation:
     - Supports any `num_gpus >= 2` (2/4/8/16/32+ GPUs).
     - Intra-node (`<= gpus_per_node`) uses xGMI3/4 mesh; multi-node (`> gpus_per_node`)
       automatically builds full PCIe -> NIC -> Leaf -> Spine routes with DCQCN/PFC/QoS VC.
  3. Single-Process Continuous Multi-Kernel Lockstep Execution:
     - Emits a compact template-instantiated lockstep manifest and invokes `heterosim_cpu
       --lockstep-manifest ... --fabric-topology ... --lockstep-out ...`.
     - Exports `lockstep_layer_report.json` (per-GPU x per-kernel timeline, arrival skew,
       cross-kernel L2/MALL hit rate, `.co` provenance) and `perfetto_lockstep_timeline.json`.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from contracts import build_system_topology, execution_disclosure, merge_disclosures, summarize_disclosures
from modules.microarch.python.fabric_topology import write_fabric_topology

from .execution_binding import (
    BindingContractError,
    DEFAULT_MAX_NESTED_LOOP_ITERS,
    VALID_MEM_DOMAINS,
    audit_comm_htr_contract,
    build_g3_sensitivity_envelope,
    classify_sync_structure,
    detect_spin_wait_backedges,
    find_barrier_spanning_prob_cbrs,
    find_causal_signal_anchor,
    geometry_precedence,
    normalize_nested_loop_cbrs,
    order_peers_by_xcd_affinity,
    resolve_comm_backend_policy,
    resolve_launch_geometry,
    resolve_template_payload_policy,
    role_of_hint,
    select_comm_kernel,
    validate_binding_contract,
)
from .gpu_registry import GPU_SHIFT, LINE_BYTES, REPO_ROOT, default_co_dir, resolve_co_path
from .isa_extractor import _mem_pattern_attrs, format_addrtable_line, parse_co_file_cached

# Canonical flat-VA Static Tensor Arena per GPU (each GPU owns a 1 TB window: gpu_id << 40)
WEIGHT_BASE     = 0x0100000000  # Dense model weights (disjoint per op)
ACT_CHAIN_BASE  = 0x0200000000  # Chained activation buffer across consecutive kernels (L2/MALL continuity)
KV_POOL_BASE    = 0x0400000000  # Paged KV Cache pool (real kv_len * batch_tokens working set)
MOE_WEIGHT_BASE = 0x0600000000  # MoE routed expert weight shards
META_SCALE_BASE = 0x0700000000  # Block scales / routing tables / page tables (compact L1/L2-hot)
SYMM_HEAP_BASE  = 0x0800000000  # Symmetric heap for cross-GPU peer LD/ST (mtype=nc)
FLAG_BASE       = 0x0FC0000000  # Causal cross-GPU sync flags (ATOMIC signal=1 / CBR wait=, mtype=uc)


def _classify_compute_mem_class(
    *,
    op: str,
    sid: int,
    act_srd: int,
    attr: Any,
    op_type: str,
    kernel_name: str,
    ld_ordinal: int = 0,
    weight_frac: float = 0.0,
    nlines: int = 1,
    dw: int = 1,
    has_multi_srd: bool = False,
    narrow_is_scale: bool = True,
) -> Tuple[str, str]:
    """Resolve canonical `(mem_class, pte_mtype)` for a compute `.co` memory instruction."""
    ot = str(op_type or "").lower()
    kn = str(kernel_name or "").lower()
    is_weight_gemm = (
        ot in ("gemm", "bmm", "mla_absorb")
        or any(tok in kn for tok in ("_proj", "lm_head", "w_kc_bmm", "w_vc_bmm", "router_gemm", "gate_up", "down_proj"))
    ) and not any(tok in kn for tok in ("_quant", "rmsnorm", "layernorm", "swiglu", "rotary", "slice", "cat", "add_"))
    if attr is not None:
        mc = str(getattr(attr, "mem_class", "") or "").strip().lower()
        mt = str(getattr(attr, "pte_mtype", "") or "rw").strip().lower() or "rw"
        tier = str(getattr(attr, "tier", "") or "").strip()
        # Trust high-confidence provenance (T1/T2/T3) unconditionally; never let low-confidence
        # T4_pattern_inferred generic `act` hijack weight-bearing GEMM/BMM/MoE weight loads.
        if mc in ("act", "weight", "moe_weight", "kv_cache", "meta_scale", "symm_data", "symm_flag", "host_io"):
            if tier != "T4_pattern_inferred" or mc != "act" or op == "ST" or not is_weight_gemm:
                return mc, mt

    if op == "ST":
        if any(tok in kn for tok in ("kv_cache", "kv_append", "cache_mla", "reshape_and_cache", "concat_and_cache")):
            return "kv_cache", "rw"
        if any(tok in kn for tok in ("topk", "moe_align", "moe_sort", "sorting")):
            return "meta_scale", "rw"
        return "act", "rw"
    # Core MLA/FMHA attention kernels stream primarily from the Paged KV Cache (including their dominant LD SRD)
    if ot in ("mla_attn",) or any(tok in kn for tok in ("mla_core", "mla_attn", "fmha", "paged_attn", "flash_attn")):
        return "kv_cache", "rw"
    if ot in ("fmoe", "fmoe_s2") or any(tok in kn for tok in ("fmoe", "moe_grouped", "routed_moe")):
        if has_multi_srd and sid == act_srd:
            return "act", "rw"
        return "moe_weight", "rw"
    if is_weight_gemm:
        # Narrow scalar/scale loads in wide-vector FP8 GEMMs read scale tables (`meta_scale`),
        # whereas kernels whose bulk FP8 tile loads are 1-line (narrow_is_scale=False) must not
        # misroute bulk matrix loads into the small L2-hot meta_scale arena.
        if narrow_is_scale and int(nlines) <= 1 and int(dw) <= 1:
            return "meta_scale", "rw"
        if has_multi_srd:
            return ("act", "rw") if sid == act_srd else ("weight", "rw")
        # Flat/global GEMMs (e.g., Triton/DeepGEMM) share srd_id=0 across A (activation) and B (weight);
        # split load sites deterministically by physical weight-to-total byte fraction.
        wf = max(0.45, min(0.88, float(weight_frac) if weight_frac > 0.0 else 0.72))
        is_wt = int((ld_ordinal + 1) * wf) > int(ld_ordinal * wf)
        return ("weight", "rw") if is_wt else ("act", "rw")
    if sid == act_srd:
        return "act", "rw"
    if ot in ("topk",) or any(tok in kn for tok in ("norm", "rope", "quant", "topk", "align", "sample", "sort")):
        return "meta_scale", "rw"
    return "weight", "rw"


def _parse_region_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip().replace("_", "")
    if not s:
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def build_region_headers(
    regions: Optional[List[Dict[str, Any]]] = None,
    *,
    kernel_store: Any = None,
    va_bind: Optional[Dict[str, Any]] = None,
    disclosures: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Produce HTR `REGION <base> <size> domain=<...> [gpu=<g>]` header lines.

    Resolution priority:
      1. Explicit `regions` argument;
      2. `kernel_store.lookup_memory_regions()` (guarded via `hasattr`);
      3. Canonical defaults (`WEIGHT_BASE`/`ACT_CHAIN_BASE` local,
         `SYMM_HEAP_BASE`/`FLAG_BASE` xgmi), recording a disclosure if
         `disclosures` list is provided.
    """
    src_regions: Optional[List[Dict[str, Any]]] = None
    if regions:
        src_regions = list(regions)
    elif kernel_store is not None and hasattr(kernel_store, "lookup_memory_regions"):
        try:
            ks_regs = kernel_store.lookup_memory_regions()
            if ks_regs:
                src_regions = list(ks_regs)
        except Exception:
            src_regions = None

    used_fallback = False
    if not src_regions:
        used_fallback = True
        vb = va_bind or {}
        w_base = int(vb.get("weight_base", WEIGHT_BASE) or WEIGHT_BASE)
        a_base = int(vb.get("activation_base", ACT_CHAIN_BASE) or ACT_CHAIN_BASE)
        s_base = int(vb.get("symmetric_heap_base", SYMM_HEAP_BASE) or SYMM_HEAP_BASE)
        f_base = int(vb.get("flag_base", FLAG_BASE) or FLAG_BASE)
        src_regions = [
            {"region_id": "weights_local", "base": w_base, "size": 0x0100000000, "domain": "local", "mtype": "rw", "mclass": "weight"},
            {"region_id": "act_chain_local", "base": a_base, "size": 0x0200000000, "domain": "local", "mtype": "rw", "mclass": "act"},
            {"region_id": "kv_pool_local", "base": KV_POOL_BASE, "size": 0x0200000000, "domain": "local", "mtype": "rw", "mclass": "kv_cache"},
            {"region_id": "moe_weight_local", "base": MOE_WEIGHT_BASE, "size": 0x0100000000, "domain": "local", "mtype": "rw", "mclass": "moe_weight"},
            {"region_id": "meta_scale_local", "base": META_SCALE_BASE, "size": 0x0100000000, "domain": "local", "mtype": "rw", "mclass": "meta_scale"},
            {"region_id": "symm_heap_xgmi", "base": s_base, "size": 0x0400000000, "domain": "xgmi", "mtype": "nc", "mclass": "symm_data"},
            {"region_id": "sync_flags_xgmi", "base": f_base, "size": 0x0010000000, "domain": "xgmi", "mtype": "uc", "mclass": "symm_flag"},
        ]

    lines: List[str] = []
    for reg in src_regions:
        if not isinstance(reg, dict):
            continue
        base = _parse_region_int(reg.get("base") if "base" in reg else reg.get("base_va"))
        size = _parse_region_int(reg.get("size") if "size" in reg else reg.get("size_bytes"))
        dom = str(reg.get("domain") or "").strip().lower()
        if base is None or size is None or size <= 0 or dom not in VALID_MEM_DOMAINS:
            continue
        line = f"REGION 0x{base:x} 0x{size:x} domain={dom}"
        mt = str(reg.get("mtype") or "").strip().lower()
        if mt in ("rw", "cc", "nc", "uc"):
            line += f" mtype={mt}"
        mc = str(reg.get("mclass") or "").strip().lower()
        if mc in ("act", "weight", "moe_weight", "kv_cache", "meta_scale", "symm_data", "symm_flag", "host_io"):
            line += f" mclass={mc}"
        gpu = reg.get("gpu")
        if gpu is not None and not isinstance(gpu, bool):
            try:
                g_int = int(gpu)
            except (TypeError, ValueError):
                g_int = -1
            if g_int >= 0:
                line += f" gpu={g_int}"
        lines.append(line)

    if used_fallback and disclosures is not None:
        disclosures.append(execution_disclosure(
            "L2",
            "l2.region_headers_canonical_default",
            "fallback",
            "image_catalog 未提供 memory_topology.regions[]，回退到 canonical flat-VA REGION 默认域映射 (WEIGHT/ACT=local, SYMM/FLAG=xgmi)",
            severity="info",
            direction="uncertain",
            affects=["memory_domain_attribution", "rdma_host_routing"],
            quantification={"region_count": len(lines)},
            source="lockstep_layer.build_region_headers",
        ))
    return lines


def _format_sdma_line(
    op: str,
    *,
    src_addr: Optional[int] = None,
    dst_addr: int,
    dst_addr2: Optional[int] = None,
    nbytes: int = 0,
    peer: Optional[int] = None,
    peer2: Optional[int] = None,
    grp: Optional[int] = None,
    domain: str = "",
    vc: str = "",
    signal: str = "",
    allow_omitted_src: bool = False,
    disclosures: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Format `SDMA` / `SDMA_BCST` / `SDMA_ATOMIC` HTR lines with explicit `sdma_src` and `vc=lat|bulk`."""
    op_u = str(op or "SDMA").strip().upper()
    dom_l = str(domain or "").strip().lower()
    if dom_l and dom_l not in VALID_MEM_DOMAINS:
        dom_l = ""
    vc_l = str(vc or "").strip().lower()
    if vc_l not in ("lat", "bulk"):
        if op_u == "SDMA_ATOMIC" or (signal and op_u != "SDMA_BCST" and dom_l != "rdma"):
            vc_l = "lat"
        elif dom_l == "rdma":
            vc_l = "bulk"
        else:
            vc_l = "bulk"

    if op_u in ("SDMA", "SDMA_BCST"):
        src_i = int(src_addr) if src_addr is not None else 0
        if src_i == 0:
            if disclosures is not None:
                disclosures.append(execution_disclosure(
                    "L2",
                    f"l2.{op_u.lower()}_omitted_src",
                    "approximation",
                    f"{op_u} 未提供显式非零 sdma_src，可能低估本地 HBM/L2 读端口争用",
                    severity="minor",
                    direction="optimistic",
                    affects=["local_hbm_contention", "l2_bandwidth"],
                    source="lockstep_layer._format_sdma_line",
                ))
            elif not allow_omitted_src:
                raise ValueError(f"{op_u} requires explicit non-zero sdma_src")
        parts = (
            [op_u, f"0x{src_i:x}", f"0x{int(dst_addr):x}", f"0x{int(dst_addr2 or 0):x}", str(max(1, int(nbytes)))]
            if op_u == "SDMA_BCST"
            else [op_u, f"0x{src_i:x}", f"0x{int(dst_addr):x}", str(max(1, int(nbytes)))]
        )
    elif op_u == "SDMA_ATOMIC":
        parts = [op_u, f"0x{int(dst_addr):x}"]
    else:
        raise ValueError(f"Unsupported SDMA op: {op_u}")

    if peer is not None and int(peer) >= 0:
        parts.append(f"peer={int(peer)}")
    if op_u == "SDMA_BCST" and peer2 is not None and int(peer2) >= 0:
        parts.append(f"peer2={int(peer2)}")
    if grp is not None and 0 <= int(grp) < 8:
        parts.append(f"grp={int(grp)}")
    if dom_l:
        parts.append(f"domain={dom_l}")
    parts.append(f"vc={vc_l}")
    if signal:
        parts.append(f"signal={signal}")
    return " ".join(parts)


def format_htr_header(
    *,
    schema_ver: int = 2,
    arch: str = "gfx942",
    gpus: int = 1,
    name: str = "",
    grid: Optional[int] = None,
    block: Optional[int] = None,
    waves_per_wg: Optional[int] = None,
    k_tile_scale: Optional[float] = None,
) -> str:
    """Format an HTR `HEADER` line matching `hsim_trace.h:81-96`."""
    parts = [
        "HEADER",
        f"schema_ver={max(1, int(schema_ver))}",
        f"arch={arch or 'gfx942'}",
        f"gpus={max(0, int(gpus))}",
    ]
    if grid is not None:
        parts.append(f"grid={max(0, int(grid))}")
    if block is not None:
        parts.append(f"block={max(0, int(block))}")
    if waves_per_wg is not None:
        parts.append(f"waves_per_wg={max(0, int(waves_per_wg))}")
    if k_tile_scale is not None:
        parts.append(f"k_tile_scale={float(k_tile_scale):.4f}".rstrip("0").rstrip("."))
    if name:
        clean_name = "".join(ch if (ch.isalnum() or ch in "_-.:/") else "_" for ch in str(name))
        parts.append(f"name={clean_name}")
    return " ".join(parts)


def format_claim_ticket_line(
    flag_addr: int,
    *,
    owner: str = "",
    producer: str = "",
    consumer: str = "",
    producers: Optional[int] = None,
    peer: Optional[int] = None,
) -> str:
    """Format an HTR `CLAIM_TICKET` instruction matching `hsim_trace.h:1110-1129`."""
    parts = ["CLAIM_TICKET", f"0x{int(flag_addr):x}"]
    if owner:
        parts.append(f"owner={owner}")
    if producer:
        parts.append(f"producer={producer}")
    if consumer:
        parts.append(f"consumer={consumer}")
    if producers is not None:
        parts.append(f"producers={max(0, int(producers))}")
    if peer is not None and int(peer) >= 0:
        parts.append(f"peer={int(peer)}")
    return " ".join(parts)


def format_claim_tile_line(
    ctr_addr: int,
    *,
    done: str = "",
    tiles: Optional[int] = None,
    stride: Optional[int] = None,
    xcd_stripe: Optional[int] = None,
    peer: Optional[int] = None,
) -> str:
    """Format an HTR `CLAIM_TILE` instruction matching `hsim_trace.h:1130-1150`."""
    parts = ["CLAIM_TILE", f"0x{int(ctr_addr):x}"]
    if done:
        parts.append(f"done={done}")
    if tiles is not None:
        parts.append(f"tiles={max(0, int(tiles))}")
    if stride is not None:
        parts.append(f"stride={max(0, int(stride))}")
    if xcd_stripe is not None:
        parts.append(f"xcd_stripe={1 if int(xcd_stripe) != 0 else 0}")
    if peer is not None and int(peer) >= 0:
        parts.append(f"peer={int(peer)}")
    return " ".join(parts)


def format_phase_line(phase_name: str) -> str:
    """Format an HTR `PHASE` marker matching `hsim_trace.h:1211-1219`."""
    clean = "".join(ch if (ch.isalnum() or ch in "_-.:/") else "_" for ch in str(phase_name or "").strip())
    if not clean:
        raise ValueError("PHASE name must be non-empty")
    return f"PHASE {clean}"


def resolve_kernel_geometry_attrs(
    kernel_id: str,
    *,
    kernel_store: Any = None,
    geometry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve `kernel_geometry_v2` attributes for a kernel from explicit dict or KernelStore."""
    raw: Optional[Dict[str, Any]] = None
    source = "none"
    if isinstance(geometry, dict) and geometry:
        raw = geometry
        source = "explicit_geometry"
    elif kernel_store is not None and hasattr(kernel_store, "lookup_kernel_geometry"):
        try:
            hit = kernel_store.lookup_kernel_geometry(str(kernel_id or ""))
            if isinstance(hit, dict) and hit:
                raw = hit
                source = "kernel_store"
        except Exception:
            raw = None

    def _opt_int(d: Dict[str, Any], *keys: str) -> Optional[int]:
        for k in keys:
            v = d.get(k)
            if v is None or isinstance(v, bool):
                continue
            try:
                iv = int(v)
                if iv >= 0:
                    return iv
            except (TypeError, ValueError):
                continue
        return None

    if raw is None:
        return {
            "source": "none",
            "kernel_id": str(kernel_id or ""),
            "vgpr_count": None,
            "sgpr_count": None,
            "agpr_count": None,
            "lds_bytes": None,
            "private_bytes": None,
            "xcd_swizzle": None,
            "scheduling_mode": None,
            "theoretical_waves_per_cu": None,
            "grid_expr_ast": None,
        }

    xcd_swz = raw.get("xcd_swizzle")
    if isinstance(xcd_swz, dict):
        xcd_swz = dict(xcd_swz)
    grid_ast = raw.get("grid_expr_ast")
    if isinstance(grid_ast, dict):
        grid_ast = dict(grid_ast)
    tw = raw.get("theoretical_waves_per_cu")
    if isinstance(tw, bool) or tw is None:
        tw_out = None
    else:
        try:
            tw_out = int(tw)
        except (TypeError, ValueError):
            tw_out = None

    return {
        "source": source,
        "kernel_id": str(raw.get("kernel_id") or kernel_id or ""),
        "vgpr_count": _opt_int(raw, "vgpr_count", "vgprs"),
        "sgpr_count": _opt_int(raw, "sgpr_count", "sgprs"),
        "agpr_count": _opt_int(raw, "agpr_count", "agprs"),
        "lds_bytes": _opt_int(raw, "lds_bytes", "lds"),
        "private_bytes": _opt_int(raw, "private_bytes", "private_segment_fixed_size"),
        "xcd_swizzle": xcd_swz,
        "scheduling_mode": str(raw.get("scheduling_mode")) if raw.get("scheduling_mode") else None,
        "theoretical_waves_per_cu": tw_out,
        "grid_expr_ast": grid_ast,
    }


def _map_cta_to_xcd(cta_idx: int, xcds_per_gpu: int, xcd_swizzle: Any = None) -> int:
    """Map a CTA index to an XCD ID, honoring optional `xcd_swizzle` (`group_m` / `xcd_stripe`)."""
    nx = max(1, int(xcds_per_gpu))
    c = max(0, int(cta_idx))
    if not xcd_swizzle:
        return c % nx
    gm = 0
    xcd_stripe = True
    if isinstance(xcd_swizzle, dict):
        try:
            gm = int(xcd_swizzle.get("group_size_m") or xcd_swizzle.get("group_m") or 0)
        except (TypeError, ValueError):
            gm = 0
        if "xcd_stripe" in xcd_swizzle:
            xcd_stripe = bool(xcd_swizzle.get("xcd_stripe"))
    elif isinstance(xcd_swizzle, bool):
        gm = 0
    else:
        try:
            gm = int(xcd_swizzle)
        except (TypeError, ValueError):
            gm = 0
    if gm > 1 and xcd_stripe:
        return (c // gm) % nx
    return c % nx


def format_wg_line(
    gpu: int,
    xcd: Optional[int] = None,
    *,
    cta_idx: int = 0,
    xcds_per_gpu: int = 8,
    vgprs: int = 64,
    sgprs: int = 32,
    lds: int = 16384,
    granularity: str = "",
    io_scale: float = 1.0,
    kernel_id: str = "",
    kernel_store: Any = None,
    geometry: Optional[Dict[str, Any]] = None,
) -> str:
    """Format an HTR `WG` line with real register/LDS occupancy and optional `xcd_swizzle`."""
    g_attrs = (
        resolve_kernel_geometry_attrs(kernel_id, kernel_store=kernel_store, geometry=geometry)
        if (geometry is not None or kernel_store is not None)
        else None
    )
    eff_vgprs = int(g_attrs["vgpr_count"]) if (g_attrs and g_attrs["vgpr_count"] is not None) else int(vgprs)
    eff_sgprs = int(g_attrs["sgpr_count"]) if (g_attrs and g_attrs["sgpr_count"] is not None) else int(sgprs)
    eff_lds = int(g_attrs["lds_bytes"]) if (g_attrs and g_attrs["lds_bytes"] is not None) else int(lds)
    if xcd is not None:
        eff_xcd = int(xcd)
    else:
        swz = g_attrs.get("xcd_swizzle") if g_attrs else None
        eff_xcd = _map_cta_to_xcd(cta_idx, xcds_per_gpu, swz)
    parts = [
        "WG",
        f"gpu={int(gpu)}",
        f"xcd={eff_xcd}",
        f"vgprs={max(0, eff_vgprs)}",
        f"sgprs={max(0, eff_sgprs)}",
        f"lds={max(0, eff_lds)}",
    ]
    gran = str(granularity or "").strip().lower()
    if gran in ("fine", "coarse"):
        parts.append(f"granularity={gran}")
    if float(io_scale or 1.0) > 1.001:
        parts.append(f"io_scale={float(io_scale):.3f}")
    return " ".join(parts)


def _resolve_memory_pattern_for_kernel(
    memory_pattern: Optional[Dict[str, Any]],
    kernel_name: str,
    co_basename: str = "",
    *,
    kernel_store: Any = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return `(pattern_dict_or_none, source)` checking explicit dict then KernelStore."""
    if isinstance(memory_pattern, dict):
        return memory_pattern, "explicit"
    if kernel_store is not None and hasattr(kernel_store, "lookup_kernel_memory_pattern"):
        for cand in (kernel_name, co_basename):
            key = str(cand or "").strip()
            if not key:
                continue
            try:
                hit = kernel_store.lookup_kernel_memory_pattern(key)
            except Exception:
                hit = None
            if isinstance(hit, dict) and hit:
                return hit, "kernel_store"
    return None, "none"


def build_multistream_htr_program(
    stream_event_graph: Dict[str, Any],
    kernel_traces: Dict[str, str],
    *,
    arch: str = "mi300x-hf",
    gpus: int = 1,
    launch_cyc: int = 0,
    name: str = "multistream_prog",
    regions: Optional[List[Dict[str, Any]]] = None,
    grid: Optional[int] = None,
    block: Optional[int] = None,
    waves_per_wg: Optional[int] = None,
    k_tile_scale: Optional[float] = None,
    event_style: str = "directives",
) -> str:
    """Emit a multi-stream HTR program matching `load_htr_program()` (`hsim_trace.h:1282-1450`).

    Each entry in `kernel_traces` maps `kernel_id` to either:
      - an inline HTR trace body (contains newline or starts with `WG `/`TEMPLATE `),
        emitted inside `KERNEL ...` / `ENDKERNEL`, or
      - an external `.htr`/`.htrb` path, emitted with `trace=<path>`.
    """
    if event_style not in ("directives", "kv"):
        raise ValueError(f"Unsupported event_style: {event_style!r} (expected 'directives' or 'kv')")
    seg = stream_event_graph if isinstance(stream_event_graph, dict) else {}
    raw_nodes = [n for n in (seg.get("nodes") or []) if isinstance(n, dict)]
    emitted_nodes = [n for n in raw_nodes if str(n.get("kernel_id") or n.get("name") or "") in kernel_traces]

    # Only keep wait edges whose recorder exists among emitted nodes so partial graphs cannot deadlock.
    recorded_events = set()
    for n in emitted_nodes:
        for ev in (n.get("record_events") or []):
            ev_s = str(ev or "").strip()
            if ev_s:
                recorded_events.add(ev_s)

    lines: List[str] = [
        format_htr_header(
            schema_ver=2,
            arch=arch,
            gpus=gpus,
            name=name,
            grid=grid,
            block=block,
            waves_per_wg=waves_per_wg,
            k_tile_scale=k_tile_scale,
        )
    ]
    if regions:
        lines.extend(build_region_headers(regions))

    cur_stream = None
    for idx, node in enumerate(emitted_nodes):
        kid = str(node.get("kernel_id") or node.get("name") or f"kernel_{idx}").strip()
        stream = str(node.get("stream") or "main").strip() or "main"
        role = str(node.get("role") or "compute").strip() or "compute"
        waits = [str(ev).strip() for ev in (node.get("wait_events") or []) if str(ev).strip() in recorded_events]
        records = [str(ev).strip() for ev in (node.get("record_events") or []) if str(ev).strip()]

        trace_val = str(kernel_traces[kid])
        is_inline = ("\n" in trace_val) or trace_val.lstrip().startswith(("WG ", "TEMPLATE ", "WG\t"))

        if stream != cur_stream:
            lines.append(f"STREAM {stream}")
            cur_stream = stream

        if event_style == "directives":
            for ev in waits:
                lines.append(f"EVENT_WAIT {ev} stream={stream}")

        k_parts = ["KERNEL", kid, f"stream={stream}", f"role={role}"]
        if launch_cyc is not None:
            k_parts.append(f"launch_cyc={max(0, int(launch_cyc))}")
        if not is_inline:
            k_parts.append(f"trace={trace_val}")
        if event_style == "kv":
            for ev in waits:
                k_parts.append(f"wait={ev}")
            for ev in records:
                k_parts.append(f"record={ev}")
        lines.append(" ".join(k_parts))

        if is_inline:
            for bline in trace_val.splitlines():
                if bline.strip():
                    lines.append(bline)
            lines.append("ENDKERNEL")

        if event_style == "directives":
            for ev in records:
                lines.append(f"EVENT_RECORD {ev} stream={stream}")

    return "\n".join(lines) + "\n"


def run_multistream_moe_layer_lockstep(
    stream_event_graph: Dict[str, Any],
    kernel_traces: Dict[str, str],
    *,
    arch: str = "mi300x-hf",
    gpus: int = 8,
    launch_cyc: int = 0,
    memory_regions: Optional[List[Dict[str, Any]]] = None,
    kernel_store: Any = None,
    fidelity: str = "cycle",
    timeout: int = 120,
    out_dir: str = "",
    bin_path: str = "",
    threads: int = 0,
    name: str = "multistream_moe_layer",
    fabric_topology_path: str = "",
) -> Dict[str, Any]:
    """Build and execute a unified multi-stream MoE HTR program on `heterosim_cpu`.

    Runs `STREAM main`, `STREAM comm`, `STREAM alt_shared` (and optional `STREAM kv_xfer`)
    with `EVENT_RECORD` / `EVENT_WAIT` barriers and `REGION` headers so shared-expert,
    routed-MoE, and EP-comm contend on shared CUs, L2, HBM, and xGMI links in C++.
    """
    import re as _re
    import tempfile as _tempfile
    from modules.microarch.python.runner import run_microarch_cmd

    disclosures: List[Dict[str, Any]] = []
    region_lines = build_region_headers(
        memory_regions,
        kernel_store=kernel_store,
        disclosures=disclosures,
    )
    prog_text = build_multistream_htr_program(
        stream_event_graph,
        kernel_traces,
        arch=arch,
        gpus=gpus,
        launch_cyc=launch_cyc,
        name=name,
        regions=None,
        event_style="directives",
    )
    if region_lines:
        p_lines = prog_text.splitlines()
        insert_idx = 1 if (p_lines and p_lines[0].startswith("HEADER ")) else 0
        prog_text = "\n".join(p_lines[:insert_idx] + region_lines + p_lines[insert_idx:]) + "\n"

    # Extract streams active in the emitted program.
    emitted_streams: List[str] = []
    for ln in prog_text.splitlines():
        if ln.startswith("STREAM "):
            st = ln.split(None, 1)[1].strip()
            if st and st not in emitted_streams:
                emitted_streams.append(st)

    def _exec_in_dir(work_dir: str) -> Dict[str, Any]:
        os.makedirs(work_dir, exist_ok=True)
        prog_path = os.path.join(work_dir, "multistream_moe.htr")
        out_json_path = os.path.join(work_dir, "multistream_lockstep_out.json")
        with open(prog_path, "w", encoding="utf-8") as f:
            f.write(prog_text)

        sim_bin = bin_path or _default_heterosim_bin()
        cmd = [
            sim_bin,
            "--backend", "cpu",
            "--arch", str(arch or "mi300x-hf"),
            "--gpus", str(max(1, int(gpus))),
            "--sym", "0",
            "--fidelity", "cycle" if str(fidelity).lower() == "cycle" else "fast",
            "--trace", prog_path,
            "--lockstep-out", out_json_path,
        ]
        if fabric_topology_path and os.path.isfile(fabric_topology_path):
            cmd += ["--fabric-topology", fabric_topology_path]
        if int(threads or 0) > 0:
            cmd += ["--threads", str(int(threads))]

        sub_env = os.environ.copy()
        sub_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        proc = run_microarch_cmd(
            cmd,
            env=sub_env,
            timeout=(int(timeout) if (timeout is not None and int(timeout) > 0) else None),
        )
        stdout_txt = proc.stdout or ""
        stderr_txt = proc.stderr or ""

        total_cycles = 0
        concurrent_overlap_cycles = 0
        streams_active = list(emitted_streams)
        if os.path.isfile(out_json_path):
            try:
                with open(out_json_path, "r", encoding="utf-8") as f:
                    engine_out = json.load(f)
                total_cycles = int(engine_out.get("total_cycles") or 0)
                concurrent_overlap_cycles = int(engine_out.get("concurrent_overlap_cycles") or 0)
                k_streams: List[str] = []
                for k_row in (engine_out.get("kernels") or []):
                    if isinstance(k_row, dict):
                        sn = str(k_row.get("stream") or "").strip()
                        if sn and sn not in k_streams:
                            k_streams.append(sn)
                if k_streams:
                    streams_active = k_streams
            except Exception as exc:
                disclosures.append(execution_disclosure(
                    "L2",
                    "l2.multistream_out_parse_error",
                    "fallback",
                    f"Failed to parse multi-stream lockstep output JSON: {type(exc).__name__}",
                    severity="warning",
                    direction="uncertain",
                    affects=["multistream_cycles", "concurrent_overlap_cycles"],
                    source="lockstep_layer.run_multistream_moe_layer_lockstep",
                ))

        ev_wakes = 0
        ev_timeouts = 0
        m_ev = _re.search(r"\[Events\]\s+waits=\d+\s+wakes=(\d+)\s+timeouts=(\d+)", stdout_txt)
        if m_ev:
            ev_wakes = int(m_ev.group(1))
            ev_timeouts = int(m_ev.group(2))

        return {
            "total_cycles": total_cycles,
            "concurrent_overlap_cycles": concurrent_overlap_cycles,
            "ev_timeouts": ev_timeouts,
            "ev_wakes": ev_wakes,
            "streams_active": streams_active,
            "rc": int(proc.returncode),
            "stdout": stdout_txt,
            "stderr": stderr_txt,
            "disclosures": disclosures,
            "program_htr": prog_text,
        }

    if out_dir:
        return _exec_in_dir(out_dir)
    with _tempfile.TemporaryDirectory(prefix="hsim_multistream_") as td:
        return _exec_in_dir(td)


def _default_heterosim_bin(repo_root: str = "") -> str:
    root = repo_root or REPO_ROOT
    for rel in (
        os.path.join("modules", "microarch", "heterosim_cpu"),
        "heterosim_cpu",
    ):
        cand = os.path.join(root, rel)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return os.path.join(root, "modules", "microarch", "heterosim_cpu")


def _arch_to_microarch_preset(gpu_arch: str) -> Tuple[str, str, int]:
    """Return (topology_arch, heterosim_cpu --arch preset, xcds_per_gpu)."""
    a = str(gpu_arch or "mi300x").strip().lower()
    if "355" in a or "gfx950" in a:
        return "mi355x", "mi355x-8g", 8
    if "350" in a:
        return "mi350x", "mi350x-8g", 8
    if "325" in a:
        return "mi325x", "mi325x-8g", 8
    return "mi300x", "mi300x-8g", 8


def _arch_n_iods(gpu_arch: str) -> int:
    """Return physical IOD count for CDNA3 (4 IODs) vs CDNA4 (2 IODs)."""
    a = str(gpu_arch or "mi300x").strip().lower()
    if "355" in a or "350" in a or "gfx950" in a:
        return 2
    return 4


def _plan_warp_specialization(
    *,
    waves_per_cta: int,
    comm_pattern: str,
    real_ops: Optional[Sequence[Dict[str, Any]]] = None,
    kernel_type: str = "",
) -> Dict[str, Any]:
    """Partition CTA waves into MORI / AllReduce specialized warp roles."""
    w = max(1, min(16, int(waves_per_cta or 2)))
    pat = str(comm_pattern or "allreduce_1stage").lower()
    ops = list(real_ops or [])
    n_atom = sum(1 for o in ops if o.get("op") == "ATOMIC")
    n_alu = sum(1 for o in ops if o.get("op") in ("ALU", "MFMA", "SFU"))
    n_mem = sum(1 for o in ops if o.get("op") in ("LD", "ST", "ASYNC"))
    has_heavy_reduce = (pat in ("allreduce_1stage", "allreduce_2stage", "combine") or n_alu > max(8, n_mem))

    if w == 1:
        roles = ["warp_sender"]
        counts = {"warp_sender": 1, "warp_signal": 0, "warp_receiver": 0, "warp_reducer": 0}
    elif w == 2:
        roles = ["warp_sender", "warp_receiver"]
        counts = {"warp_sender": 1, "warp_signal": 0, "warp_receiver": 1, "warp_reducer": 0}
    elif w == 3:
        if has_heavy_reduce:
            roles = ["warp_sender", "warp_signal", "warp_reducer"]
            counts = {"warp_sender": 1, "warp_signal": 1, "warp_receiver": 0, "warp_reducer": 1}
        else:
            roles = ["warp_sender", "warp_signal", "warp_receiver"]
            counts = {"warp_sender": 1, "warp_signal": 1, "warp_receiver": 1, "warp_reducer": 0}
    else:
        n_sig = 1
        rem = w - n_sig
        if pat == "dispatch":
            n_send = max(1, int(round(rem * 0.55)))
            n_red = 1 if (rem - n_send) >= 2 and ("ll" not in kernel_type.lower()) else 0
            n_recv = max(1, rem - n_send - n_red)
        elif pat in ("combine", "allreduce_1stage", "allreduce_2stage"):
            n_red = max(1, int(round(rem * 0.35)))
            n_send = max(1, int(round((rem - n_red) * 0.5)))
            n_recv = max(1, rem - n_red - n_send)
        else:
            n_send = max(1, rem // 2)
            n_recv = max(1, rem - n_send)
            n_red = 0
        roles = (
            ["warp_sender"] * n_send
            + ["warp_signal"] * n_sig
            + ["warp_receiver"] * n_recv
            + ["warp_reducer"] * n_red
        )[:w]
        counts = {
            "warp_sender": roles.count("warp_sender"),
            "warp_signal": roles.count("warp_signal"),
            "warp_receiver": roles.count("warp_receiver"),
            "warp_reducer": roles.count("warp_reducer"),
        }
    return {
        "enabled": w >= 2,
        "waves_per_cta": w,
        "wave_roles": roles,
        "role_counts": counts,
        "source": "image_tuning_plus_disasm" if ops else "tuning_role_split",
        "disasm_evidence": {
            "total_ops": len(ops),
            "atomic_ops": n_atom,
            "mem_ops": n_mem,
            "alu_ops": n_alu,
            "heavy_reduce": bool(has_heavy_reduce),
        },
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
            "avg_hop_us_per_req": 0.0,
            "avg_iod_queue_us_per_req": 0.0,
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


def _resolve_va_binding(
    va_layout: Optional[Dict[str, Any]],
    *,
    comm_stage_id: int = 0,
    rank: int = 0,
) -> Dict[str, Any]:
    """Map `synthesize_va_layout` regions into the engine's intra-GPU VA window.

    The C++ engine uses `gpu << 40 | intra_gpu_va`, so each region's `base_va`
    is masked to the low `GPU_SHIFT` bits; `aligned_across_ranks` decides whether
    ranks share the same offset (symmetric heap / flags / rings) or get a rank
    stride (weights / activations / KV cache).
    """
    regions = {
        str(r.get("buffer_id")): r
        for r in ((va_layout or {}).get("regions") or [])
        if isinstance(r, dict)
    }
    va_mask = (1 << GPU_SHIFT) - 1

    def _base(buf_id: str, fallback: int) -> int:
        reg = regions.get(buf_id)
        if not reg:
            return fallback
        try:
            raw = int(str(reg.get("base_va") or "").replace("_", ""), 16)
        except ValueError:
            return fallback
        return raw & va_mask

    symm = _base("symmetric_heap", SYMM_HEAP_BASE)
    flag = _base("flag_region", FLAG_BASE)
    act = _base("activations", ACT_CHAIN_BASE)
    weights = _base("weights", WEIGHT_BASE)
    ring = _base("ring_buffer", 0)
    symm_aligned = bool(regions.get("symmetric_heap", {}).get("aligned_across_ranks", True))
    flag_aligned = bool(regions.get("flag_region", {}).get("aligned_across_ranks", True))
    return {
        "source": "synthesize_va_layout" if regions else "canonical_flat_va",
        "symmetric_heap_base": symm,
        "flag_base": flag,
        "activation_base": act,
        "weight_base": weights,
        "ring_base": ring,
        "symm_stage_off": symm + ((comm_stage_id * 0x100000) if symm_aligned else ((comm_stage_id * 0x100000) + rank * 0x10000)),
        "flag_stage_off": flag + ((comm_stage_id % 128) * 0x40000),
        "causal_flag_stage_off": flag + 0x04000000 + (((comm_stage_id % 95) + 1) * 0x200000),
        "flag_self_base": flag + 0x04000000 + (((comm_stage_id % 95) + 1) * 0x200000) + (rank * 0x10000),
        "aligned_across_ranks": {
            "symmetric_heap": symm_aligned,
            "flag_region": flag_aligned,
        },
        "region_count": len(regions),
    }


def _weighted_peers(
    peers: Sequence[int],
    row_w: Sequence[float],
    *,
    count: int,
    cursor: int = 0,
) -> Tuple[List[int], int]:
    """Deterministically pick `count` peers biased by MoE routing traffic weights.

    Uses a deterministic cumulative-weight walk (no RNG), so repeated runs are
    reproducible while hot-expert incast shifts real peer LD/ST/ATOMIC traffic.
    """
    if not peers or count <= 0:
        return [], cursor
    weights = [
        max(1e-6, float(row_w[p])) if (p < len(row_w) and row_w[p] is not None) else 1.0
        for p in peers
    ]
    total = sum(weights)
    acc: List[float] = []
    running = 0.0
    for w in weights:
        running += w / total
        acc.append(running)
    acc[-1] = 1.0
    out: List[int] = []
    for i in range(count):
        # Golden-ratio stride over [0,1) avoids clustering selections on one hot peer
        u = ((cursor + i) * 0.6180339887498949) % 1.0
        slot = next((j for j, c in enumerate(acc) if u <= c), len(peers) - 1)
        out.append(peers[slot])
    return out, cursor + count


def _build_comm_ir_for_binding(
    ops: Sequence[Dict[str, Any]],
    co_path: str,
    co_filename: str,
    kernel_name: str,
    meta: Dict[str, Any],
    *,
    max_annotations: int = 240,
    mem_attribution: Optional[Dict[int, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build `comm_ir` from the exact same decoded `ops` used for lifting (route A).

    Reuses `cfg_inspector._build_basic_blocks` + `comm_ir.annotate_cfg_with_comm_ir`
    without emitting a temporary HTR or running L1, so blocks/annotations align with
    the lift ops by construction. DWARF/kernarg provenance requires an explicit
    `parse_hsaco_metadata` call (otherwise provenance degrades to `isa_pattern`).
    """
    try:
        from .cfg_inspector import _build_basic_blocks
        from .comm_ir import annotate_cfg_with_comm_ir
        from .hsaco_meta import parse_hsaco_metadata, summarize_hsaco_meta

        block_comm_ops: Dict[str, List[Dict[str, Any]]] = {}
        blocks, edges = _build_basic_blocks(
            ops=list(ops), primary_loop_info=None, out_comm_ops=block_comm_ops,
        )
        hsaco_meta = parse_hsaco_metadata(co_path) if (co_path and os.path.isfile(co_path)) else None
        hsaco_summary = summarize_hsaco_meta(hsaco_meta) if hsaco_meta else {}
        has_dwarf = bool((hsaco_summary or {}).get("has_dwarf"))
        lds_bytes = int(meta.get("lds_bytes", 0) or (hsaco_summary or {}).get("lds_bytes", 0) or 0)
        ci = annotate_cfg_with_comm_ir(
            blocks, edges, co_filename=co_filename or "kernel.co",
            kernel_role=kernel_name, lds_bytes=lds_bytes, has_dwarf=has_dwarf,
            max_annotations=max_annotations, block_ops_map=block_comm_ops,
            hsaco_meta=hsaco_meta, mem_attribution=mem_attribution,
        )
        anns = ci.get("annotations") or []
        # Map each `folded_waits.block_id` back to the terminating CBR op index so
        # the binder replaces only genuine wait_until CBRs (not every spin loop).
        blocks_by_id = {str(b.get("id")): b for b in blocks if isinstance(b, dict)}
        pc_to_idx = {
            int(o["pc"]): i for i, o in enumerate(ops)
            if o.get("pc") is not None and str(o.get("pc")).strip() != ""
        }
        wait_indices: List[int] = []
        wait_unmatched: List[str] = []
        for fw in (ci.get("folded_waits") or []):
            if not isinstance(fw, dict):
                continue
            bid = str(fw.get("block_id") or "")
            blk = blocks_by_id.get(bid) or {}
            try:
                s_pc = int(blk.get("start_pc_int", -1))
                e_pc = int(blk.get("end_pc_int", -1))
            except (TypeError, ValueError):
                s_pc, e_pc = -1, -1
            cand = [
                pc_to_idx[p] for p in pc_to_idx
                if s_pc <= p <= e_pc and ops[pc_to_idx[p]].get("op") == "CBR"
            ]
            if cand:
                wait_indices.append(max(cand))
            else:
                wait_unmatched.append(bid)
        signal_indices: List[int] = []
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            if str(ann.get("primitive") or "").lower() not in ("put_signal", "atomic_ret"):
                continue
            if str(ann.get("addr_class") or "").lower() != "sync_var":
                continue
            blk = blocks_by_id.get(str(ann.get("block_id") or "")) or {}
            try:
                s_pc = int(blk.get("start_pc_int", -1))
                e_pc = int(blk.get("end_pc_int", -1))
            except (TypeError, ValueError):
                s_pc, e_pc = -1, -1
            for p, o_idx in pc_to_idx.items():
                if s_pc <= p <= e_pc and ops[o_idx].get("op") in ("ATOMIC", "ST"):
                    signal_indices.append(o_idx)
        hsaco_compile_attr = {
            k: hsaco_summary.get(k)
            for k in ("max_flat_workgroup_size", "wavefront_size", "vgpr_count", "sgpr_count", "lds_bytes")
            if k in (hsaco_summary or {})
        }
        ci["binding_meta"] = {
            "source": "same_ops_route_a",
            "block_count": len(blocks),
            "edge_count": len(edges),
            "annotation_count": len(anns),
            "unresolved_count": len(ci.get("unresolved_mem_ops") or []),
            "folded_wait_count": len(ci.get("folded_waits") or []),
            "has_dwarf": has_dwarf,
            "provenance": ci.get("provenance"),
            "confidence": ci.get("confidence"),
            "max_annotations": int(max_annotations),
            "annotations_truncated_suspected": len(anns) >= int(max_annotations),
            "wait_op_indices": sorted(set(wait_indices)),
            "wait_op_indices_source": "comm_ir.folded_waits->block_pc",
            "wait_unmatched_blocks": wait_unmatched,
            "signal_op_indices": sorted(set(signal_indices)),
            "hsaco_compile_attr": hsaco_compile_attr,
        }
        return ci
    except Exception as exc:
        return {
            "schema": "hsim.comm_ir.v1",
            "annotations": [],
            "unresolved_mem_ops": [],
            "folded_waits": [],
            "binding_meta": {"source": "same_ops_route_a", "error": f"{type(exc).__name__}: {exc}"},
        }


def _pc_bytes_suffix(ins: Dict[str, Any], default_bytes: int = 4) -> str:
    s = ""
    if ins.get("pc"):
        s += f" pc=0x{int(ins['pc']):x}"
    b = int(ins.get("bytes", default_bytes))
    if b != 4:
        s += f" bytes={b}"
    return s


def format_paged_kv_addrtable(
    pc: int,
    block_table: Sequence[int],
    kv_base: int,
    block_bytes: int,
    peer: Optional[int] = None,
) -> str:
    """Format an HTR `ADDRTABLE` line for a Paged KV block table."""
    if not block_table:
        raise ValueError("block_table must be non-empty")
    if int(block_bytes) <= 0:
        raise ValueError("block_bytes must be positive")
    base_i = int(kv_base)
    blk_b = int(block_bytes)
    addrs = [base_i + int(blk_id) * blk_b for blk_id in block_table]
    return format_addrtable_line(pc, addrs, peer=peer)


def _format_addrtable_entries(addr_tables: Any) -> List[str]:
    if not addr_tables:
        return []
    out: List[str] = []
    if isinstance(addr_tables, dict):
        for pc_k, addrs in addr_tables.items():
            if addrs:
                out.append(format_addrtable_line(int(pc_k), [int(a) for a in addrs]))
    else:
        for entry in addr_tables:
            s = str(entry or "").strip()
            if s:
                out.append(s if s.upper().startswith("ADDRTABLE ") else f"ADDRTABLE {s}")
    return out


def _format_non_mem_inst(
    ins: Dict[str, Any],
    *,
    mem_pattern_profile: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Format a non-VMEM IR instruction from `parse_co_file_cached` into `.htr` syntax."""
    op = ins.get("op", "")
    if op == "LABEL":
        return f"LABEL {ins['name']}"
    if op == "BR":
        return f"BR {ins['target']}{_pc_bytes_suffix(ins)}"
    if op == "CBR":
        mode = ins.get("mode", "prob")
        pb = _pc_bytes_suffix(ins)
        div_a = " div=1" if ins.get("div") else ""
        uni_a = " uniform=1" if ins.get("uniform") else ""
        if mode == "loop":
            return f"CBR {ins['target']} loop={int(ins.get('trip', 1))} stride={int(ins.get('stride', 0))}{pb}"
        if mode == "mask":
            return f"CBR {ins['target']} mask=0x{int(ins.get('mask', 0)):x}{pb}{div_a}"
        return f"CBR {ins['target']} prob={float(ins.get('prob', 0.5)):.4f}{pb}{div_a}{uni_a}"
    if op == "LOOP":
        return f"LOOP {int(ins.get('count', 1))} {int(ins.get('stride', 0))}"
    if op == "ENDLOOP":
        return "ENDLOOP"
    if op == "SETPRIO":
        return f"SETPRIO {int(ins.get('prio', 0))}{_pc_bytes_suffix(ins)}"
    if op == "NOP":
        return f"NOP {int(ins.get('count', 1))}{_pc_bytes_suffix(ins)}"
    if op in ("ALU", "SALU", "SFU", "SMEM"):
        rt = f" {ins['rate']}" if (op == "ALU" and ins.get("rate")) else ""
        s2_attr = f" src2={int(ins['s2'])}" if int(ins.get("s2", -1)) >= 0 else ""
        return (
            f"{op} {int(ins.get('dst', -1))} {int(ins.get('s0', -1))} "
            f"{int(ins.get('s1', -1))}{rt}{s2_attr}{_pc_bytes_suffix(ins)}"
        )
    if op == "MFMA":
        extra = ""
        if int(ins.get("s2", -1)) >= 0:
            extra += f" src2={int(ins['s2'])}"
        if int(ins.get("dw", 1)) > 1:
            extra += (
                f" dw={int(ins['dw'])} s0w={int(ins.get('s0w', 2))} "
                f"s1w={int(ins.get('s1w', 2))} s2w={int(ins.get('s2w', ins['dw']))}"
            )
        extra += _pc_bytes_suffix(ins, default_bytes=8)
        return f"MFMA {int(ins.get('aux', 0))} {int(ins.get('dst', -1))} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}{extra}"
    if op in ("LDS", "LDS_ATOMIC"):
        extra = ""
        if int(ins.get("s2", -1)) >= 0:
            extra += f" src2={int(ins['s2'])}"
        for k in ("dw", "s1w", "s2w"):
            if int(ins.get(k, 1)) > 1:
                extra += f" {k}={int(ins[k])}"
        extra += _pc_bytes_suffix(ins)
        width = ins.get("width", "b32")
        if mem_pattern_profile is not None:
            pw = str(mem_pattern_profile.get("lds_width") or "").lower()
            if pw in ("b32", "b64", "r128", "w128"):
                width = pw
            extra += _mem_pattern_attrs(mem_pattern_profile, op)
        return (
            f"{op} {int(ins.get('stride', 1))} {int(ins.get('dst', -1))} "
            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))} {width}{extra}"
        )
    if op == "WAITCNT":
        vs = int(ins.get("vs", -1))
        pb = _pc_bytes_suffix(ins)
        if vs >= 0:
            return f"WAITCNT {int(ins.get('vm', 0))} {int(ins.get('lg', 0))} {vs}{pb}"
        return f"WAITCNT {int(ins.get('vm', 0))} {int(ins.get('lg', 0))}{pb}"
    if op == "DEPCTR":
        return f"DEPCTR {int(ins.get('dep', 0))}{_pc_bytes_suffix(ins)}"
    if op == "BARRIER":
        return f"BARRIER{_pc_bytes_suffix(ins)}"
    if op == "EXIT":
        return f"EXIT{_pc_bytes_suffix(ins)}"
    return None


def _detect_spin_wait_backedges(ops: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    """Backward-compatible alias to the shared decode classifier."""
    return detect_spin_wait_backedges(ops)


_COMM_ROLE_FILE_HINTS: Dict[str, Tuple[str, ...]] = {
    "moe_a2a": ("mori", "flydsl_ep", "megamoe", "deepep", "ep_dispatch", "ep_combine",
                "dispatch", "combine", "moe_a2a", "a2a"),
    "allreduce": ("allreduce", "all_reduce", "rmsnorm_ar", "custom_all_reduce", "quickreduce", "quick_reduce"),
    "allgather": ("allgather", "all_gather"),
    "reduce_scatter": ("reduce_scatter", "reducescatter", "reduce-scatter"),
    "broadcast": ("broadcast", "bcast"),
    "p2p": ("p2p", "send", "recv", "pp_comm", "pipeline_comm"),
    "alltoall": ("alltoall", "all_to_all"),
    "ring_transfer": ("ring",),
}
_COMM_ROLE_DEFAULTS: Dict[str, Tuple[str, ...]] = {
    "moe_a2a": ("mori", "flydsl_ep", "megamoe", "deepep"),
    "allreduce": ("allreduce", "all_reduce", "rmsnorm", "rccl", "quick"),
    "allgather": ("allgather", "all_gather"),
    "reduce_scatter": ("reduce_scatter", "reducescatter", "reduce-scatter"),
    "broadcast": ("broadcast", "bcast"),
    "p2p": ("p2p", "send", "recv"),
    "alltoall": ("alltoall", "all_to_all"),
    "ring_transfer": ("ring",),
}
_COMM_FALLBACK_CO_FILES: Dict[str, Tuple[str, ...]] = {
    "moe_a2a": ("all_reduce.co", "allreduce_rmsnorm_qnt_N8192.co"),
    "allreduce": ("allreduce_rmsnorm_qnt_N8192.co", "gfx942_allreduce_layernorm_N8192.co", "all_reduce.co"),
    "allgather": ("all_reduce.co", "allreduce_rmsnorm_qnt_N8192.co"),
    "reduce_scatter": ("all_reduce.co", "allreduce_rmsnorm_qnt_N8192.co"),
    "broadcast": ("all_reduce.co", "allreduce_rmsnorm_qnt_N8192.co"),
    "p2p": ("all_reduce.co", "allreduce_rmsnorm_qnt_N8192.co"),
    "alltoall": (),
    "ring_transfer": ("all_reduce.co", "allreduce_rmsnorm_qnt_N8192.co"),
}
_LAST_COMM_SELECTION: Optional[Dict[str, Any]] = None


def get_last_comm_selection() -> Optional[Dict[str, Any]]:
    """Return the latest auditable communication `.co` selection (role/backend/reasons)."""
    return dict(_LAST_COMM_SELECTION) if isinstance(_LAST_COMM_SELECTION, dict) else None


def _resolve_active_catalog_dir(gfx_arch: str = "gfx942") -> str:
    """Resolve the active extracted image catalog directory.

    Priority: valid `HSIM_IMAGE_CATALOG_DIR` env > newest matching catalog under
    `runs/image_catalogs/` for the requested arch. Mirrors the UI/CLI active-catalog
    convention so direct CLI runs see the same real image facts as the server.
    """
    env = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
    if env and os.path.isdir(env):
        return env
    root = os.path.join(REPO_ROOT, "runs", "image_catalogs")
    if not os.path.isdir(root):
        return ""
    arch_l = str(gfx_arch or "gfx942").lower().strip()
    best: Tuple[int, float, str] = (0, 0.0, "")
    try:
        for entry in os.listdir(root):
            full = os.path.join(root, entry)
            ic_path = os.path.join(full, "image_catalog.json")
            if not os.path.isdir(full) or not os.path.isfile(ic_path):
                continue
            arch_match = 1 if arch_l in entry.lower() else 0
            try:
                with open(ic_path, "r", encoding="utf-8") as f:
                    ic = json.load(f)
                if str(ic.get("gfx_arch") or "").lower() == arch_l:
                    arch_match = 2
            except (OSError, ValueError):
                pass
            try:
                mtime = os.path.getmtime(ic_path)
            except OSError:
                mtime = 0.0
            cand = (arch_match, mtime, full)
            if (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
    except OSError:
        return ""
    return best[2] if best[0] > 0 else ""


_IMAGE_KERNEL_ENTRY_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _image_kernel_entries(cat_dir: str) -> List[Dict[str, Any]]:
    """Cached `kernel_store.json` entries of an extracted image catalog."""
    key = os.path.abspath(cat_dir)
    cached = _IMAGE_KERNEL_ENTRY_CACHE.get(key)
    if cached is not None:
        return cached
    entries: List[Dict[str, Any]] = []
    ks_path = os.path.join(cat_dir, "kernel_store.json")
    if os.path.isfile(ks_path):
        try:
            with open(ks_path, "r", encoding="utf-8") as f:
                doc = json.load(f)
            for e in (doc.get("entries") or []):
                if isinstance(e, dict) and e.get("has_binary"):
                    entries.append(e)
        except (OSError, ValueError):
            entries = []
    _IMAGE_KERNEL_ENTRY_CACHE[key] = entries
    return entries


def _load_image_entry_index(cat_dir: str) -> Dict[str, Dict[str, Any]]:
    """Index image `kernel_store.json` entries by filename (role/symbol/source facts)."""
    idx: Dict[str, Dict[str, Any]] = {}
    if not cat_dir or not os.path.isdir(cat_dir):
        return idx
    p = os.path.join(cat_dir, "kernel_store.json")
    if not os.path.isfile(p):
        return idx
    try:
        with open(p, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return idx
    for e in (doc.get("entries") or []):
        if not isinstance(e, dict):
            continue
        fn = str(e.get("filename") or "")
        if not fn:
            continue
        cur = idx.setdefault(fn, {})
        for k in ("role", "symbol", "source", "origin_path", "arch", "precision", "has_binary"):
            if e.get(k) is not None and k not in cur:
                cur[k] = e.get(k)
    return idx


def resolve_comm_kernel_selection(
    role_hint: str,
    gpu_arch: str = "mi300x",
    co_dir: str = "",
    *,
    backend: str = "",
    dtype: str = "",
    backend_priority: Optional[Dict[str, int]] = None,
    comm_policy: Optional[Dict[str, Any]] = None,
    comm_hints: Optional[Dict[str, Any]] = None,
) -> Any:
    """Select a communication `.co` from L4 inputs + image implementation facts.

    Decision order (no invented preference rules):
      1. L4/L3 op-level `bound_co` (execution_graph already bound the kernel)
      2. L4/L3 op/launch backend (`params.backend`, `moe_a2a_backend`, flags) and
         `co_role`, matched against image `kernel_store` entries (role/symbol/source)
      3. image implementation facts (`comm_inventory`, unique implementation)
      4. otherwise `runtime_determined=True` — the inference launch decides; a
         stable placeholder is returned and recorded, never silently guessed.
    """
    global _LAST_COMM_SELECTION
    is_c4 = "355" in gpu_arch.lower() or "350" in gpu_arch.lower() or "gfx950" in gpu_arch.lower()
    target_arch = "gfx950" if is_c4 else "gfx942"
    rh = str(role_hint or "").lower()
    hints = comm_hints if isinstance(comm_hints, dict) else {}
    hint_co_role = str(hints.get("co_role") or "")
    stage = str(hints.get("stage") or "") or (
        "combine" if "combine" in rh else ("dispatch" if "dispatch" in rh else "")
    )
    role_family = role_of_hint(hint_co_role) or role_of_hint(rh) or "moe_a2a"
    policy_backend = ""
    if isinstance(comm_policy, dict):
        policy_backend = str((comm_policy.get("role_backend") or {}).get(role_family, "") or "")
    hint_backend = str(hints.get("backend") or hints.get("moe_a2a_backend") or "").lower().strip()
    env_backend = str(os.environ.get("HSIM_COMM_BACKEND", "") or "").lower().strip()
    want_backend = str(backend or hint_backend or policy_backend or env_backend or "").strip()
    backend_source = (
        "explicit" if backend else
        ("l4_hint" if hint_backend else
         ("comm_policy" if policy_backend else ("env:HSIM_COMM_BACKEND" if env_backend else "unset")))
    )
    eff_dtype = str(hints.get("dtype") or dtype or "")

    bound_co = str(hints.get("bound_co") or "").strip()
    if bound_co and not os.path.isabs(bound_co):
        for _root in (os.getcwd(), os.environ.get("HSIM_REPO_ROOT", "")):
            if _root and os.path.isfile(os.path.join(_root, bound_co)):
                bound_co = os.path.join(_root, bound_co)
                break
    if bound_co and os.path.isfile(bound_co):
        sel = select_comm_kernel(
            [{"path": bound_co, "filename": os.path.basename(bound_co), "arch": target_arch,
              "role": role_family, "has_binary": True}],
            arch=target_arch, role=role_family,
        )
        sel.provenance = "l4_bound_co"
        sel.reasons = list(sel.reasons) + ["source=l4_execution_graph.bound_co"]
        _LAST_COMM_SELECTION = {
            "role_hint": role_hint, "role_family": role_family, "backend_requested": want_backend,
            "backend_selected": sel.backend, "dtype": eff_dtype, "arch": target_arch,
            "candidate_count": 1, "chosen": os.path.basename(bound_co),
            "reasons": sel.reasons, "provenance": sel.provenance,
            "policy_source": "l4_bound_co", "runtime_determined": False,
            "unresolved_reason": "", "hints_used": True,
        }
        return sel

    role_hints = _COMM_ROLE_FILE_HINTS.get(role_family, ())
    base_filter = _COMM_ROLE_DEFAULTS.get(role_family, ())
    any_comm = ("mori", "flydsl", "megamoe", "deepep", "allreduce", "all_reduce",
                "gather", "scatter", "broadcast", "p2p", "rccl", "quick", "ep_")
    pool: List[Dict[str, Any]] = []
    cat_dir = _resolve_active_catalog_dir(target_arch) or (co_dir if co_dir and os.path.isdir(co_dir) else "")
    search_dirs: List[str] = []
    if cat_dir and os.path.isdir(cat_dir):
        co_sub = os.path.join(cat_dir, "co")
        search_dirs = [co_sub, cat_dir] if os.path.isdir(co_sub) else [cat_dir]
    elif co_dir and os.path.isdir(co_dir):
        search_dirs = [co_dir]
    entry_idx = _load_image_entry_index(cat_dir)
    for sdir in search_dirs:
        try:
            for fn in sorted(os.listdir(sdir)):
                fl = fn.lower()
                if not fl.endswith(".co"):
                    continue
                ent = entry_idx.get(fn) or {}
                ent_role = str(ent.get("role") or "").lower()
                hay = fl + " " + ent_role + " " + str(ent.get("symbol") or "").lower()
                if role_family in _COMM_ROLE_DEFAULTS:
                    if not any(k in hay for k in role_hints) and not any(k in hay for k in base_filter):
                        continue
                elif not any(k in hay for k in any_comm):
                    continue
                if role_family == "alltoall" and "allreduce" in fl:
                    # RCCL `allreduceAllToAll` fused kernels are not a standalone alltoall primitive
                    continue
                if target_arch in fl or target_arch in str(ent.get("arch") or "").lower():
                    pass
                elif "gfx942" in fl or "gfx950" in fl:
                    continue
                if stage and stage not in hay:
                    continue
                full_p = os.path.join(sdir, fn)
                if os.path.isfile(full_p):
                    pool.append({
                        "path": full_p, "filename": fn, "arch": target_arch,
                        "stage": stage, "role": ent_role or role_family,
                        "symbol": ent.get("symbol") or "", "source": ent.get("source") or "",
                    })
        except OSError:
            pass
    sel = select_comm_kernel(
        pool, backend=want_backend, dtype=eff_dtype, arch=target_arch,
        stage=stage, role=role_family, backend_priority=backend_priority,
    )
    _LAST_COMM_SELECTION = {
        "role_hint": role_hint,
        "role_family": role_family,
        "backend_requested": want_backend,
        "backend_selected": sel.backend,
        "dtype": eff_dtype,
        "arch": target_arch,
        "candidate_count": len(pool),
        "chosen": (sel.chosen or {}).get("filename") or "",
        "reasons": sel.reasons,
        "provenance": sel.provenance,
        "policy_source": backend_source,
        "runtime_determined": bool(sel.runtime_determined),
        "unresolved_reason": sel.unresolved_reason,
        "hints_used": bool(hints),
    }
    return sel


def resolve_real_co_for_role(
    role_hint: str,
    gpu_arch: str = "mi300x",
    co_dir: str = "",
    explicit_co: str = "",
    backend: str = "",
    dtype: str = "",
    backend_priority: Optional[Dict[str, int]] = None,
    comm_policy: Optional[Dict[str, Any]] = None,
    comm_hints: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Resolve a real `.co` binary path for a compute or communication kernel role."""
    if explicit_co and os.path.isfile(explicit_co):
        return explicit_co, os.path.basename(explicit_co)
    cdir = co_dir or default_co_dir()
    is_c4 = "355" in gpu_arch.lower() or "350" in gpu_arch.lower() or "gfx950" in gpu_arch.lower()
    rh = str(role_hint or "").lower()

    candidates: List[str] = []
    role_family = role_of_hint(rh)
    if role_family in _COMM_ROLE_DEFAULTS:
        # Unified policy for every communication family: MoE A2A (EP), allreduce
        # (TP/DP), allgather/reduce_scatter/broadcast (CP-SP), p2p (PP), alltoall/ring.
        sel = resolve_comm_kernel_selection(
            rh, gpu_arch, cdir, backend=backend, dtype=dtype,
            backend_priority=backend_priority, comm_policy=comm_policy,
            comm_hints=comm_hints,
        )
        chosen = sel.chosen or {}
        chosen_path = str(chosen.get("path") or "")
        if chosen_path and os.path.isfile(chosen_path):
            return chosen_path, str(chosen.get("filename") or os.path.basename(chosen_path))
        if role_family in ("alltoall", "moe_a2a"):
            # Strict fact discipline: when the image has no real primitive for this role
            # (e.g. no dispatch/combine/alltoall `.co`), do NOT substitute an allreduce
            # binary under a different role name; empty path -> explicit synthetic fallback.
            return "", ""
        candidates = list(_COMM_FALLBACK_CO_FILES.get(role_family, _COMM_FALLBACK_CO_FILES["allreduce"]))
    elif any(k in rh for k in ("mla", "attention", "fmha", "pa_")):
        candidates = (
            [
                "gfx950_mla_mla_a8w8_qh16_qseqlen4_gqaratio16_lse_v3_ps.co",
                "gfx942_mla_a8w8_qh64_qseqlen1_gqaratio64_v3_ps.co",
                "MLA_A16W16_64mx1_16nx1_QH16.co",
            ]
            if is_c4
            else [
                "gfx942_mla_a8w8_qh64_qseqlen1_gqaratio64_v3_ps.co",
                "gfx942_mla_a8w8_qh16_qseqlen1_gqaratio16_ps.co",
                "MLA_A16W16_64mx1_16nx1_QH16.co",
            ]
        )
    elif any(k in rh for k in ("moe", "fmoe", "expert")):
        candidates = (
            [
                "gfx950_fmoe_2stages_tokenFp8_doweight_g1u1_96x128_pf2.co",
                "fmoe_fp8_blockscale_g1u1_subGU_256.co",
                "fmoe_stage1_fp8_128x128_pf3.co",
            ]
            if is_c4
            else [
                "fmoe_fp8_blockscale_g1u1_subGU_256.co",
                "fmoe_stage1_fp8_128x128_pf3.co",
                "gfx942_fmoe_b16.co",
            ]
        )
    else:
        # GEMM / QKV / Projection / General compute
        candidates = (
            [
                "gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co",
                "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
                "gfx942_gemm_a8w8_m128_splitK.co",
            ]
            if is_c4
            else [
                "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
                "gfx942_gemm_a8w8_m128_splitK.co",
                "gfx942_bf16gemm_bf16gemm_fp32bf16_tn_80x64_bshuffle_splitk_clean.co",
            ]
        )

    for name in candidates:
        p = resolve_co_path(name, cdir)
        if p and os.path.isfile(p):
            try:
                from .isa_extractor import _extract_all_co_metadata, is_stub_co_metadata
                if is_stub_co_metadata(_extract_all_co_metadata(p)):
                    continue
            except Exception:
                pass
            return p, os.path.basename(p)
    return "", ""


def _infer_lockstep_kernel_filter(
    co_path: str,
    kernel_name: str = "",
    role: str = "",
    dtype: str = "",
    comm_pattern: str = "",
    comm_policy: Optional[Dict[str, Any]] = None,
    explicit_symbol: str = "",
) -> str:
    """Choose the right device kernel symbol inside multi-kernel `.co` binaries (MORI / RCCL / CK)."""
    sym = str(explicit_symbol or "").strip()
    if sym:
        sl = sym.lower()
        if not any(t in sl for t in ("flush_icache", "flush_cache", "__ockl_", "__assert_fail", "_zn14__hip_bfloat16", "_znk14__hip_bfloat16")):
            return sym
    bn = os.path.basename(str(co_path or "")).lower()
    kn = str(kernel_name or "").lower()
    cp = str(comm_pattern or "").lower()
    dt = str(dtype or "").lower()
    mq = str((comm_policy or {}).get("mori_quant") or "bf16").lower()
    if "mori_ep_intranode_combine" in bn or ("combine" in (bn + " " + kn) and "mori" in (bn + " " + kn)):
        if mq == "fp8-blockwise" or "blockwise" in bn:
            return "EpCombineIntraNodeKernel_bf16_nop2p_fp8_blockwise"
        return "EpCombineIntraNodeKernel_bf16_p2p"
    if "mori_ep_intranode_dispatch" in bn or ("dispatch" in (bn + " " + kn) and "mori" in (bn + " " + kn)):
        if dt.startswith("fp8"):
            return "EpDispatchIntraNodeKernel_fp8_fnuz"
        return "EpDispatchIntraNodeKernel_bf16"
    if "librccl" in bn or "rccl" in bn:
        hay = f"{cp} {kn}"
        if "allgather" in hay or "all_gather" in hay:
            return "AllGather"
        if "reduce_scatter" in hay or "reducescatter" in hay:
            return "ReduceScatter"
        if "allreduce" in hay or "all_reduce" in hay:
            return "AllReduce"
    return ""


def lift_real_co_for_lockstep(
    *,
    co_path: str,
    out_htr_path: str,
    kernel_name: str,
    role: str,  # "compute" | "comm"
    num_gpus: int,
    per_rank_ctas: Sequence[int],
    waves_per_cta: int = 4,
    xcds_per_gpu: int = 8,
    loop_iters: int = 4,
    comm_stage_id: int = 0,
    comm_pattern: str = "allreduce_1stage",  # "allreduce_1stage" | "allreduce_2stage" | "alltoall"
    payload_bytes_per_rank: int = 65536,
    use_write_through_sync: bool = True,
    input_va_base: int = ACT_CHAIN_BASE,
    output_va_base: int = ACT_CHAIN_BASE,
    weight_va_base: Optional[int] = None,
    addr_trace_path: str = "",
    peer_traffic_matrix: Optional[List[List[float]]] = None,
    va_layout: Optional[Dict[str, Any]] = None,
    comm_ir: Any = "auto",
    strict_binding: bool = True,
    launch_geometry: Optional[Dict[str, Any]] = None,
    gfx_arch: str = "",
    tuning_rows: Optional[List[Dict[str, Any]]] = None,
    template_policy: str = "parametric_real_co",
    gpus_per_node: int = 8,
    full_grid: bool = False,
    rep_ctas_per_xcd: int = 2,
    memory_regions: Optional[List[Dict[str, Any]]] = None,
    kernel_store: Any = None,
    memory_pattern: Optional[Dict[str, Any]] = None,
    addr_tables: Optional[Any] = None,
    geometry: Optional[Dict[str, Any]] = None,
    k_tile_scale: Optional[float] = None,
    cta_scale: float = 1.0,
    dtype: str = "",
    comm_policy: Optional[Dict[str, Any]] = None,
    explicit_symbol: str = "",
    op_type: str = "",
    layer_idx: int = 0,
    batch_tokens: int = 32,
    kv_len: int = 2048,
    kv_bytes_per_tok_per_layer: int = 594,
    weight_bytes_per_rank: int = 0,
    hidden_dim: int = 7168,
    phase: str = "decode",
) -> Dict[str, Any]:
    """Lift a real AMDGPU `.co` binary into a compact template-instantiated N-GPU `.htr` trace.

    For `role == "compute"`:
      - Emits the full real `.co` ISA/CFG template with input streams anchored at `input_va_base`
        and output stores anchored at `output_va_base`, preserving cross-kernel L2/MALL residency.
      - Instantiates `per_rank_ctas[r]` WGs on each GPU `r` (`0 .. num_gpus-1`), so routing skew
        directly produces real hardware completion skew across GPUs.

    For `role == "comm"`:
      - Preserves the real `.co` instruction body (registers, MFMA/VALU/SFU/LDS/WAITCNT/CFG).
      - Statically binds symmetric-heap publish stores, release fence (`wg` or `agent`), causal
        `ATOMIC ... scope=system peer=p signal=1`, event-driven `CBR wait=flag_self_va until=N-1`,
        and remote peer gather `LD ... sc0 peer=p` across all `num_gpus - 1` peers.
      - Computes unclamped full-payload line counts from `payload_bytes_per_rank` across the
        actual grid (`per_rank_ctas[r] * waves_per_cta`) without the legacy 32-line / 4-WG cap.
      - If `addr_trace_path` is provided, marks provenance as `real_co_rocprofv3` so the C++
        engine overlays dynamic rocprofv3 VAs on top of the lifted `.co` instructions.
    """
    R = max(2, int(num_gpus))
    gpn = max(2, min(int(gpus_per_node), R))
    is_multinode = (R > gpn)
    intranode_peer_ops = 0
    internode_peer_ops = 0
    ctas_by_rank = [max(0, int(per_rank_ctas[r])) if r < len(per_rank_ctas) else 1 for r in range(R)]
    os.makedirs(os.path.dirname(os.path.abspath(out_htr_path)), exist_ok=True)

    has_real_co = bool(co_path and os.path.isfile(co_path))
    co_basename = os.path.basename(co_path) if has_real_co else "synthetic_fallback"
    meta: Dict[str, Any]
    ops: List[Dict[str, Any]]
    eff_kfilter = _infer_lockstep_kernel_filter(
        co_path,
        kernel_name=kernel_name,
        role=role,
        dtype=dtype,
        comm_pattern=comm_pattern,
        comm_policy=comm_policy,
        explicit_symbol=explicit_symbol,
    ) if has_real_co else ""

    if has_real_co:
        meta, ops, _summary = parse_co_file_cached(
            co_path,
            loop_iters=max(1, int(loop_iters)),
            is_allreduce=(role == "comm"),
            cfg_mode=True,
            primary_loop_only=False,
            kernel_filter=eff_kfilter,
        )
        # Reject 0-VGPR / <=2-op stub binaries (e.g. empty _gfx950 stubs compiled inside gfx942 fatbins)
        if int(meta.get("vgprs", 0) or 0) <= 0 and len(ops) <= 2:
            fb_arch = gfx_arch or "gfx942"
            fb_co, fb_name = resolve_real_co_for_role(
                kernel_name or role,
                gpu_arch=fb_arch,
                co_dir=default_co_dir(),
                dtype=dtype,
            )
            if fb_co and os.path.isfile(fb_co) and os.path.abspath(fb_co) != os.path.abspath(co_path):
                co_path = fb_co
                co_basename = fb_name or os.path.basename(fb_co)
                eff_kfilter = _infer_lockstep_kernel_filter(
                    co_path, kernel_name=kernel_name, role=role, dtype=dtype,
                    comm_pattern=comm_pattern, comm_policy=comm_policy,
                )
                meta, ops, _summary = parse_co_file_cached(
                    co_path,
                    loop_iters=max(1, int(loop_iters)),
                    is_allreduce=(role == "comm"),
                    cfg_mode=True,
                    primary_loop_only=False,
                    kernel_filter=eff_kfilter,
                )
            else:
                has_real_co = False
                co_basename = "synthetic_fallback"
    if not has_real_co:
        meta = {"kernel_name": kernel_name, "vgprs": 64, "sgprs": 32, "lds_bytes": 16384}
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
    eff_waves = max(1, min(8, int(waves_per_cta)))

    geom_attrs = resolve_kernel_geometry_attrs(
        kernel_name, kernel_store=kernel_store, geometry=geometry
    )
    if geom_attrs["source"] == "none" and has_real_co and co_basename:
        geom_attrs = resolve_kernel_geometry_attrs(
            co_basename, kernel_store=kernel_store, geometry=None
        )
    if geom_attrs["source"] != "none":
        if geom_attrs["vgpr_count"] is not None:
            vgprs = int(geom_attrs["vgpr_count"])
        if geom_attrs["sgpr_count"] is not None:
            sgprs = int(geom_attrs["sgpr_count"])
        if geom_attrs["lds_bytes"] is not None:
            lds_bytes = int(geom_attrs["lds_bytes"])
    eff_geom = geom_attrs if geom_attrs["source"] != "none" else None
    eff_mem_pattern, mem_pattern_source = _resolve_memory_pattern_for_kernel(
        memory_pattern,
        kernel_name,
        co_basename if has_real_co else "",
        kernel_store=kernel_store,
    )
    eff_k_tile_scale: Optional[float] = (
        float(k_tile_scale)
        if k_tile_scale is not None
        else (1.0 if (kernel_store is not None or geometry is not None) else None)
    )
    eff_waves_per_wg: Optional[int] = (
        eff_waves if (kernel_store is not None or geometry is not None or k_tile_scale is not None) else None
    )

    lifted_peer_ops = 0
    lifted_signal_ops = 0
    lifted_spin_waits = 0
    lifted_local_mem_ops = 0

    _eff_loop_cap = (
        max(DEFAULT_MAX_NESTED_LOOP_ITERS, int(loop_iters or 1))
        if role == "compute"
        else DEFAULT_MAX_NESTED_LOOP_ITERS
    )
    loop_trip_overrides: Dict[int, int] = (
        normalize_nested_loop_cbrs(ops, max_effective_iters=_eff_loop_cap)
        if has_real_co
        else {}
    )
    barrier_prob_cbrs: set = (
        set(find_barrier_spanning_prob_cbrs(ops))
        if has_real_co
        else set()
    )
    has_any_barrier: bool = bool(has_real_co and any(ins.get("op") == "BARRIER" for ins in ops))
    normalized_loop_cbrs = sum(
        1 for i, t in loop_trip_overrides.items()
        if int(t) != int(ops[i].get("trip", 1) or 1)
    )
    # Measure the fraction of weighted executed work inside K/KV loop bodies vs fixed prologue/epilogue
    # so standard-mode k_tile_scale only scales the steady-state loop body (never launch/prologue/epilogue).
    loop_body_frac = 0.75
    if role == "compute" and ops:
        _lbl_pos = {
            str(ins.get("name", "")): idx_l
            for idx_l, ins in enumerate(ops)
            if ins.get("op") == "LABEL" and ins.get("name")
        }
        _in_loop = [False] * len(ops)
        _loop_mult = [1] * len(ops)
        for idx_c, ins_c in enumerate(ops):
            if ins_c.get("op") == "CBR" and ins_c.get("mode") == "loop":
                tgt_i = _lbl_pos.get(str(ins_c.get("target", "")), -1)
                if 0 <= tgt_i <= idx_c:
                    eff_t = max(1, int(loop_trip_overrides.get(idx_c, ins_c.get("trip", 1)) or 1))
                    for j_l in range(tgt_i, idx_c + 1):
                        _in_loop[j_l] = True
                        if eff_t > _loop_mult[j_l]:
                            _loop_mult[j_l] = eff_t
        _fixed_w = 0.0
        _body_w = 0.0
        for idx_w, ins_w in enumerate(ops):
            op_w = ins_w.get("op", "")
            if op_w in ("LABEL", "PHASE", ""):
                continue
            wt_op = 4.0 if op_w in ("MFMA", "LD", "ST", "ASYNC", "ATOMIC") else 1.0
            if _in_loop[idx_w]:
                _body_w += wt_op * float(_loop_mult[idx_w])
            else:
                _fixed_w += wt_op
        if (_fixed_w + _body_w) > 0.0 and _body_w > 0.0:
            loop_body_frac = max(0.05, min(0.98, _body_w / (_fixed_w + _body_w)))

    if role == "compute":
        binding_mode = (
            "real_co_rocprofv3"
            if (has_real_co and addr_trace_path)
            else ("real_co_compute" if has_real_co else "synthetic_fallback")
        )
        # Unified 4-tier pointer-provenance attribution for compute `.co` binaries
        # (T1 call-stack VA -> T2 DWARF -> T3 HSACO kernarg taint -> T4 op-semantic fallback).
        from .ptr_taint import analyze_co_mem_attribution, summarize_attribution_for_report
        comp_mem_attr_res: Dict[str, Any] = (
            analyze_co_mem_attribution(
                co_path,
                kernel_filter=eff_kfilter,
                comm_pattern="",
                is_comm_kernel=False,
            )
            if has_real_co
            else {}
        )
        comp_attr_by_pc: Dict[int, Any] = dict(comp_mem_attr_res.get("by_pc") or {})
        comp_attr_summary: Dict[str, Any] = (
            summarize_attribution_for_report(comp_mem_attr_res) if comp_mem_attr_res else {}
        )

        # Fallback SRD ranking when a PC has no T1/T2/T3 attribution.
        # Exclude already-resolved T1/T2/T3 metadata/scratch loads (e.g. T2_scratch_stack),
        # and only treat narrow (nlines<=1 & dw<=1) loads as `meta_scale` when they are a
        # minority scale stream (<35% of data loads) rather than bulk 1-line FP8 tile loads.
        ld_srds: Dict[int, int] = {}
        wide_ld_srds: Dict[int, int] = {}
        narrow_ld_cnt = 0
        total_data_ld_cnt = 0
        for ins in ops:
            if ins.get("op") in ("LD", "ASYNC"):
                ins_pc_chk = ins.get("pc")
                attr_chk = comp_attr_by_pc.get(int(ins_pc_chk)) if (comp_attr_by_pc and ins_pc_chk is not None) else None
                if attr_chk is not None and str(getattr(attr_chk, "tier", "") or "") != "T4_pattern_inferred":
                    continue
                sid = int(ins.get("srd_id", 0))
                ld_srds[sid] = ld_srds.get(sid, 0) + 1
                total_data_ld_cnt += 1
                if int(ins.get("nlines", 1)) > 1 or int(ins.get("dw", 1)) > 1:
                    wide_ld_srds[sid] = wide_ld_srds.get(sid, 0) + 1
                else:
                    narrow_ld_cnt += 1
        narrow_is_scale = bool(total_data_ld_cnt > 0 and wide_ld_srds and (float(narrow_ld_cnt) / float(total_data_ld_cnt)) < 0.35)
        eff_ld_srds = wide_ld_srds if (narrow_is_scale and wide_ld_srds) else ld_srds
        ranked_ld = [sid for sid, _ in sorted(eff_ld_srds.items(), key=lambda kv: (-kv[1], kv[0]))]
        act_srd = ranked_ld[0] if ranked_ld else 0
        has_multi_srd = len(eff_ld_srds) > 1

        # Physical activation & weight working-set sizes for realistic L2/MALL/HBM residency
        eff_wt_bytes = max(int(weight_bytes_per_rank or 0), int(payload_bytes_per_rank or 0))
        raw_act_bytes = max(65536, int(max(1, int(batch_tokens or 1))) * max(256, int(hidden_dim or 7168)) * 2)
        eff_act_bytes = (
            raw_act_bytes
            if str(op_type or "").lower() in ("gemm", "bmm", "fmoe", "fmoe_s2", "mla_attn", "mla_absorb")
            else max(65536, min(raw_act_bytes, int(payload_bytes_per_rank or raw_act_bytes)))
        )
        gemm_weight_frac = max(0.45, min(0.88, float(eff_wt_bytes) / float(max(1, eff_wt_bytes + eff_act_bytes))))

        # Static Tensor Arena per-kernel disjoint base VAs (128x32MB weight / 64x64MB MoE / 64x64MB KV)
        # so distinct layers and distinct projections never falsely hit each other's weights in L2/MALL.
        eff_weight_va_base = (
            int(weight_va_base)
            if weight_va_base is not None
            else (WEIGHT_BASE + ((max(0, int(comm_stage_id)) % 128) * 0x02000000))
        )
        eff_moe_va_base = MOE_WEIGHT_BASE + ((max(0, int(comm_stage_id)) % 64) * 0x04000000)
        eff_kv_va_base = KV_POOL_BASE + ((max(0, int(layer_idx)) % 64) * 0x04000000)
        eff_meta_va_base = META_SCALE_BASE + ((max(0, int(comm_stage_id)) % 64) * 0x00100000)

        _region_disclosures: List[Dict[str, Any]] = []
        _comp_region_lines = build_region_headers(
            memory_regions,
            kernel_store=kernel_store,
            va_bind={"weight_base": eff_weight_va_base, "activation_base": input_va_base},
            disclosures=_region_disclosures,
        )
        mem_class_inst_counts: Dict[str, int] = {}
        ld_ordinal = 0
        with open(out_htr_path, "w", encoding="utf-8") as f:
            f.write(
                f"# HeteroSim Lockstep Compute Trace: {kernel_name} (co={co_basename}, "
                f"gpus={R}, binding={binding_mode}, vgprs={vgprs}, lds={lds_bytes})\n"
            )
            f.write(
                format_htr_header(
                    schema_ver=2,
                    arch=gfx_arch or "gfx942",
                    gpus=R,
                    grid=sum(ctas_by_rank),
                    block=eff_waves * 64,
                    waves_per_wg=eff_waves_per_wg,
                    k_tile_scale=eff_k_tile_scale,
                    name=kernel_name,
                )
                + "\n"
            )
            for _rl in _comp_region_lines:
                f.write(_rl + "\n")
            f.write("TEMPLATE w_compute\n")
            for _at_line in _format_addrtable_entries(addr_tables):
                f.write(_at_line + "\n")
            for idx_op, ins in enumerate(ops):
                op = ins.get("op", "")
                if op in ("LD", "ST", "ASYNC", "ATOMIC"):
                    lifted_local_mem_ops += 1
                    sid = int(ins.get("srd_id", 0))
                    imm = int(ins.get("imm_off", 0))
                    nlines = max(1, int(ins.get("nlines", 1)))
                    dw_v = max(1, int(ins.get("dw", 1)))
                    mods_list = list(ins.get("mods") or [])
                    mods = " ".join(mods_list)
                    pat_attr = _mem_pattern_attrs(eff_mem_pattern, op, mods_list) if eff_mem_pattern is not None else ""
                    pb = _pc_bytes_suffix(ins)
                    ins_pc = ins.get("pc")
                    attr = comp_attr_by_pc.get(int(ins_pc)) if (comp_attr_by_pc and ins_pc is not None) else None
                    cur_ld_ord = ld_ordinal
                    if op in ("LD", "ASYNC"):
                        ld_ordinal += 1
                    mc, mt = _classify_compute_mem_class(
                        op=op,
                        sid=sid,
                        act_srd=act_srd,
                        attr=attr,
                        op_type=op_type,
                        kernel_name=kernel_name,
                        ld_ordinal=cur_ld_ord,
                        weight_frac=gemm_weight_frac,
                        nlines=nlines,
                        dw=dw_v,
                        has_multi_srd=has_multi_srd,
                        narrow_is_scale=narrow_is_scale,
                    )
                    mem_class_inst_counts[mc] = mem_class_inst_counts.get(mc, 0) + 1
                    if mc == "kv_cache":
                        base = eff_kv_va_base + (imm & 0xFFFF)
                        grp = 3
                    elif mc == "moe_weight":
                        base = eff_moe_va_base + ((sid % 4) * 0x00100000) + (imm & 0xFFFF)
                        grp = 2
                    elif mc == "weight":
                        base = eff_weight_va_base + ((sid % 4) * 0x00100000) + (imm & 0xFFFF)
                        grp = 2
                    elif mc == "meta_scale":
                        base = eff_meta_va_base + (imm & 0xFFFF)
                        grp = 4
                    elif op == "ST":
                        base = output_va_base + (imm & 0xFFFF)
                        grp = 1
                    else:
                        base = input_va_base + (imm & 0xFFFF)
                        grp = 0
                    grp_attr = f" grp={grp}" if grp != 0 else ""
                    mc_attr = f" mtype={mt} mclass={mc}"
                    if op in ("LD", "ATOMIC"):
                        dw_attr = f" dw={int(ins['dw'])}" if int(ins.get("dw", 1)) > 1 else ""
                        f.write(
                            f"{op} 0x{base:x} {nlines} {int(ins.get('dst', -1))} "
                            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            + (f" {mods}" if mods else "")
                            + dw_attr + grp_attr + mc_attr + pat_attr + pb + "\n"
                        )
                    elif op == "ST":
                        sw_attr = f" s0w={int(ins['s0w'])}" if int(ins.get("s0w", 1)) > 1 else ""
                        f.write(
                            f"ST 0x{base:x} {nlines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            + (f" {mods}" if mods else "")
                            + sw_attr + grp_attr + mc_attr + pat_attr + pb + "\n"
                        )
                    else:
                        f.write(
                            f"ASYNC 0x{base:x} {nlines}"
                            + (f" {mods}" if mods else "")
                            + grp_attr + mc_attr + pat_attr + pb + "\n"
                        )
                else:
                    fmt_ins = ins
                    if op == "CBR":
                        if idx_op in barrier_prob_cbrs:
                            fmt_ins = {**ins, "prob": 0.0}
                        elif ins.get("mode") == "loop" and idx_op in loop_trip_overrides:
                            fmt_ins = {**ins, "trip": loop_trip_overrides[idx_op]}
                        elif has_any_barrier and ins.get("mode", "prob") == "prob" and float(ins.get("prob", 0.5) or 0.0) > 0.0:
                            fmt_ins = {**ins, "uniform": True}
                    line = _format_non_mem_inst(fmt_ins, mem_pattern_profile=eff_mem_pattern)
                    if line:
                        f.write(line + "\n")
            f.write("ENDTEMPLATE\n")

            eff_cta_scale = max(1.0, float(cta_scale or 1.0))
            sim_waves = max(1, max(1, max(ctas_by_rank)) * eff_waves)
            # Working-set strides by mem_class divided across `sim_waves` (NOT shrunk by `cta_scale`) so
            # representative CTAs span the authentic L2/MALL/HBM footprint instead of collapsing into a 16-32 KiB hotspot:
            #   - act (`off0`/`off1`): span true activation tensor inside 64 MiB ring slot
            #   - weight / moe_weight (`off2`): span true weight working set inside disjoint 32 MiB/64 MiB weight arena
            #   - kv_cache (`off3`): Paged KV Cache spanning real `batch_tokens * kv_len * kv_bytes_per_tok_per_layer`
            #   - meta_scale (`off4`): compact high-reuse region (<= 256 KiB -> authentically L1/L2 hot!)
            act_span_bytes = max(LINE_BYTES * 64, min(0x03800000, eff_act_bytes))
            act_stride_lines = max(4, min(8192, int(act_span_bytes // max(1, sim_waves * LINE_BYTES))))
            wt_arena_cap = 0x03800000 if str(op_type or "").lower() in ("fmoe", "fmoe_s2") else 0x01C00000
            wt_span_bytes = max(LINE_BYTES * 64, min(wt_arena_cap, eff_wt_bytes))
            wt_stride_lines = max(64, min(16384, int(wt_span_bytes // max(1, sim_waves * LINE_BYTES))))
            _kv_bpt = int(max(64, int(kv_bytes_per_tok_per_layer or 594)))
            if str(phase or "").strip().lower() == "prefill":
                # In prefill, `batch_tokens` is prompt tokens (not decode batch sequences); avoid squaring L^2.
                eff_kv_ws_bytes = max(
                    65536,
                    int(max(1, int(batch_tokens or 1), int(kv_len or 1))) * _kv_bpt,
                )
            else:
                eff_kv_ws_bytes = max(
                    65536,
                    int(max(1, int(batch_tokens or 1))) * int(max(1, int(kv_len or 1))) * _kv_bpt,
                )
            kv_page_bytes = max(LINE_BYTES, 16 * int(max(64, int(kv_bytes_per_tok_per_layer or 594))))
            kv_span_bytes = max(kv_page_bytes, min(0x03800000, eff_kv_ws_bytes))
            kv_stride_bytes = max(
                kv_page_bytes,
                min(4 * 1024 * 1024, kv_span_bytes // max(1, sim_waves)),
            )
            kv_stride_bytes = (kv_stride_bytes // LINE_BYTES) * LINE_BYTES
            for r in range(R):
                n_ctas = ctas_by_rank[r]
                for cta in range(n_ctas):
                    f.write(
                        format_wg_line(
                            gpu=r,
                            cta_idx=cta,
                            xcds_per_gpu=xcds_per_gpu,
                            vgprs=vgprs,
                            sgprs=sgprs,
                            lds=lds_bytes,
                            geometry=eff_geom,
                        )
                        + "\n"
                    )
                    for w in range(eff_waves):
                        wv_idx = cta * eff_waves + w
                        act_off = ((wv_idx * act_stride_lines) * LINE_BYTES) % act_span_bytes
                        wt_off = ((wv_idx * wt_stride_lines) * LINE_BYTES) % wt_span_bytes
                        kv_off = (wv_idx * kv_stride_bytes) % kv_span_bytes
                        meta_off = (wv_idx * 2 * LINE_BYTES) & 0x3FFFF
                        f.write(
                            f"  WAVE_FROM w_compute peer={r} off0=0x{act_off:x} "
                            f"off1=0x{act_off:x} off2=0x{wt_off:x} "
                            f"off3=0x{kv_off:x} off4=0x{meta_off:x}\n"
                        )
                    f.write("ENDWG\n")

        return {
            "name": kernel_name,
            "role": "compute",
            "co_source": co_basename,
            "binding_mode": binding_mode,
            "trace_path": out_htr_path,
            "addr_trace_path": addr_trace_path,
            "real_inst_count": len(ops),
            "lifted_peer_ops": 0,
            "lifted_signal_ops": 0,
            "lifted_spin_waits": 0,
            "lifted_local_mem_ops": lifted_local_mem_ops,
            "mem_attribution": comp_attr_summary or None,
            "mem_class_inst_counts": mem_class_inst_counts,
            "per_rank_ctas": ctas_by_rank,
            "sim_ctas_per_rank": max(1, max(ctas_by_rank)),
            "target_ctas_per_rank": max(1, int(round(max(1, max(ctas_by_rank)) * max(1.0, float(cta_scale or 1.0))))),
            "waves_per_cta": eff_waves,
            "cta_scale": round(max(1.0, float(cta_scale or 1.0)), 4),
            "loop_body_frac": round(loop_body_frac, 4),
            "payload_bytes_per_rank": int(payload_bytes_per_rank),
            "weight_bytes_per_rank": int(eff_wt_bytes),
            "kv_ws_bytes_per_rank": int(eff_kv_ws_bytes),
            "normalized_loop_cbrs": normalized_loop_cbrs,
            "max_nested_loop_iters": DEFAULT_MAX_NESTED_LOOP_ITERS,
            "uniformized_barrier_cbrs": sorted(barrier_prob_cbrs),
            "region_headers_fallback": bool(_region_disclosures),
            "region_headers_count": len(_comp_region_lines),
            "vgprs": vgprs,
            "sgprs": sgprs,
            "lds_bytes": lds_bytes,
            "geometry_source": geom_attrs["source"],
            "memory_pattern_source": mem_pattern_source,
            **({"geometry_attrs": geom_attrs} if eff_geom is not None else {}),
        }

    # ------------------------------------------------------------------
    # Communication `.co` Peer-Aware Semantic Lifting (`role == "comm"`)
    # ------------------------------------------------------------------
    binding_mode = (
        "real_co_rocprofv3"
        if (has_real_co and addr_trace_path)
        else ("real_co_static_peer" if has_real_co else "synthetic_fallback")
    )
    # Orthogonal 4-tier pointer-provenance attribution (T1 dyn VA -> T2 DWARF struct taint ->
    # T3 HSACO kernarg taint -> T4 stripped-binary pattern). Completely replaces legacy sc0/sc1 guessing!
    from .ptr_taint import analyze_co_mem_attribution, summarize_attribution_for_report
    mem_attr_res: Dict[str, Any] = (
        analyze_co_mem_attribution(
            co_path,
            kernel_filter=eff_kfilter,
            comm_pattern=str(comm_pattern or "allreduce_1stage").lower().strip(),
            is_comm_kernel=True,
        )
        if has_real_co
        else {}
    )
    mem_attr_by_pc: Dict[int, Any] = dict(mem_attr_res.get("by_pc") or {})
    mem_attr_summary: Dict[str, Any] = summarize_attribution_for_report(mem_attr_res) if mem_attr_res else {}
    if isinstance(comm_ir, str) and comm_ir.strip().lower() == "auto":
        comm_ir = (
            _build_comm_ir_for_binding(
                ops, co_path, co_basename, kernel_name, meta,
                mem_attribution=mem_attr_by_pc or None,
            )
            if has_real_co else None
        )
    spin_cbrs = _detect_spin_wait_backedges(ops)
    sync_structure = classify_sync_structure(ops, comm_ir if isinstance(comm_ir, dict) else None)
    # Binding plan: a binary with multiple spin-CBRs / grid-barrier structure is kept
    # as one region (whole-binary plan) so every real BR/CBR target stays reachable in
    # the same template. Only CBRs mapped from `comm_ir.folded_waits` are replaced by
    # causal event waits; other spin-CBRs keep their real control flow.
    plan_id = "pre_post_split_v1"
    whole_binary = False
    if has_real_co and sync_structure.cbr_target_missing == 0:
        if sync_structure.kind in ("multi_spin_cbr", "grid_barrier_epoch"):
            whole_binary = True
            plan_id = "whole_binary_cfg_v1"
        else:
            # Check if legacy pre/post split would sever any real BR/CBR across split_idx;
            # if so, promote to whole_binary_cfg_v1 so instruction/CFG conservation holds (0 dropped branches).
            _cand_spin = min(spin_cbrs.keys()) if spin_cbrs else -1
            _cand_at = next((i for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC"), -1)
            _cand_split = _cand_spin if _cand_spin >= 0 else (_cand_at if _cand_at >= 0 else len(ops))
            if 0 < _cand_split < len(ops):
                _pre_lbls = {str(ins.get("name", "")) for ins in ops[:_cand_split] if ins.get("op") == "LABEL"}
                _post_lbls = {str(ins.get("name", "")) for ins in ops[_cand_split:] if ins.get("op") == "LABEL"}
                _wait_preview = set(sync_structure.wait_op_indices) if sync_structure.wait_op_indices else set(spin_cbrs.keys())
                _would_drop = any(
                    (i not in _wait_preview)
                    and ins.get("op") in ("BR", "CBR")
                    and str(ins.get("target", "")) not in (_pre_lbls if i < _cand_split else _post_lbls)
                    for i, ins in enumerate(ops)
                )
                if _would_drop:
                    whole_binary = True
                    plan_id = "whole_binary_cfg_v1"
    if sync_structure.wait_op_indices:
        wait_op_indices = set(sync_structure.wait_op_indices)
        wait_op_source = sync_structure.wait_source
    else:
        # No comm_ir wait mapping available (legacy/external callers): fall back to
        # the decoded spin-CBR set and record it explicitly in binding_check.
        wait_op_indices = set(spin_cbrs.keys())
        wait_op_source = "spin_cbr_heuristic_fallback"
    spin_wait_bindings: List[Dict[str, Any]] = []
    co_meta_for_geom = dict(meta) if has_real_co else {}
    if isinstance(comm_ir, dict):
        _bm_geom = comm_ir.get("binding_meta") if isinstance(comm_ir.get("binding_meta"), dict) else {}
        _hca = _bm_geom.get("hsaco_compile_attr")
        if isinstance(_hca, dict):
            for _hk, _hv in _hca.items():
                if _hv is not None and _hk not in co_meta_for_geom:
                    co_meta_for_geom[_hk] = _hv
    if has_real_co and not (co_meta_for_geom.get("arch") or co_meta_for_geom.get("elf_arch")):
        _co_low = co_basename.lower()
        for _cand_arch in ("gfx950", "gfx942", "gfx90a"):
            if _cand_arch in _co_low:
                co_meta_for_geom["arch"] = _cand_arch
                break
    auto_geometry = resolve_launch_geometry(
        co_meta=co_meta_for_geom if has_real_co else None,
        tuning_rows=tuning_rows or (),
        arch=gfx_arch,
        fallback_ctas=ctas_by_rank[0],
        fallback_waves=eff_waves,
    ).to_dict()
    effective_geometry = dict(launch_geometry or auto_geometry)
    if launch_geometry and launch_geometry.get("waves_per_cta"):
        eff_waves = max(1, min(8, int(launch_geometry["waves_per_cta"])))
    sync_fence = "FENCE scope=wg sem=rel" if use_write_through_sync else "FENCE scope=agent sem=rel"
    store_mod = "sc0" if use_write_through_sync else ""
    comm_pat = str(comm_pattern or "allreduce_1stage").lower().strip()
    is_a2a_pattern = comm_pat in ("ep_dispatch", "ep_combine", "alltoall", "a2a")
    if comm_pat.startswith("allreduce"):
        comm_pattern_family = "allreduce"
    elif is_a2a_pattern:
        comm_pattern_family = "a2a"
    else:
        comm_pattern_family = "generic_exchange"
    comm_semantics: Dict[str, Any] = {
        "pattern": comm_pat,
        "family": comm_pattern_family,
        "send_weighted": bool(peer_traffic_matrix),
        "recv_weighted": bool(is_a2a_pattern and peer_traffic_matrix),
        "second_stage_broadcast": comm_pat == "allreduce_2stage",
        "peer_volume_source": "peer_traffic_matrix" if peer_traffic_matrix else "uniform",
        "xcd_affinity_peer_order": True,
        "multi_node": is_multinode,
        "gpus_per_node": gpn,
        "transport_binding": "xgmi_plus_rdma_bulk" if is_multinode else "xgmi_intranode",
    }

    # Steady-state bulk payload sampling for large prefill collectives (> 64 MiB/rank when not full_grid):
    # 64 MiB/rank (512 MiB across 8 GPUs) exceeds the xGMI bandwidth-delay product by >1,000x,
    # fully saturating all XCD->IOD queues, credit flow-control, routing skew, and causal barriers
    # while avoiding 400s+ redundant steady-state flit loops at tok=4096/8192.
    _COMM_STEADY_SAMPLE_BYTES = 64 * 1024 * 1024
    raw_payload_b = max(LINE_BYTES, int(payload_bytes_per_rank))
    if (not full_grid) and raw_payload_b > _COMM_STEADY_SAMPLE_BYTES:
        sim_payload_b = _COMM_STEADY_SAMPLE_BYTES
        comm_payload_scale = float(raw_payload_b) / float(sim_payload_b)
    else:
        sim_payload_b = raw_payload_b
        comm_payload_scale = 1.0

    # Precompute the representative CTA schedule (`comm_ctas`) so WG-uniform CFG branch
    # estimation in `resolve_template_payload_policy` samples the EXACT `0..comm_ctas-1`
    # CTA seeds executed by `heterosim_cpu` (eliminating 1.35x-1.53x wire conservation drift).
    avg_ctas = max(1, max(ctas_by_rank))
    target_comm_ctas = avg_ctas
    _xcds_eff = max(1, int(xcds_per_gpu))
    _rep_per_xcd = max(1, int(rep_ctas_per_xcd))
    if (not full_grid) and int(payload_bytes_per_rank) >= 32 * 1024 * 1024 and _rep_per_xcd > 1:
        _rep_per_xcd = 1
    use_rep_cta = (not full_grid) and (target_comm_ctas > _xcds_eff * _rep_per_xcd)
    if use_rep_cta:
        active_xcds = min(_xcds_eff, target_comm_ctas)
        target_on_xcd = [0] * active_xcds
        for u_t in range(target_comm_ctas):
            target_on_xcd[u_t % active_xcds] += 1
        wg_schedule: List[Tuple[int, int, float]] = []
        _u_idx = 0
        for x_id in range(active_xcds):
            _sc = max(1.0, float(target_on_xcd[x_id]) / float(_rep_per_xcd))
            for _ in range(_rep_per_xcd):
                wg_schedule.append((_u_idx, x_id, _sc))
                _u_idx += 1
        comm_ctas = len(wg_schedule)
    else:
        wg_schedule = [(u, u % _xcds_eff, 1.0) for u in range(target_comm_ctas)]
        comm_ctas = target_comm_ctas

    # Cache lines per WG-wave per peer for the simulated steady-state payload
    total_lines_per_rank = max(R - 1, int(math.ceil(float(sim_payload_b) / float(LINE_BYTES))))
    lines_per_wg_peer = max(1, int(math.ceil(total_lines_per_rank / float(max(1, avg_ctas * (R - 1))))))
    # Cap single-instruction nlines to 64 (repeat loop if needed) so VMEM MSHR & burst modeling stays physical
    per_inst_lines = min(32, lines_per_wg_peer)
    payload_repeat = max(1, int(math.ceil(lines_per_wg_peer / float(per_inst_lines))))

    # Template scaffold is opt-in by real comm_ir facts: in `parametric_real_co` mode
    # real `.co` data-plane peer ops (selected by orthogonal pointer provenance, NEVER sc0/sc1!)
    # are scaled in-place using CFG-branch-aware dynamic wave bytes to conserve 100% of sim_payload_b.
    tp = resolve_template_payload_policy(
        comm_ir=comm_ir if isinstance(comm_ir, dict) else None,
        payload_bytes_per_rank=int(sim_payload_b),
        num_peers=max(1, R - 1),
        grid_ctas_per_rank=avg_ctas,
        sample_ctas_per_rank=comm_ctas,
        waves_per_cta=eff_waves,
        legacy_inst_lines=per_inst_lines,
        legacy_repeat=payload_repeat,
        line_bytes=LINE_BYTES,
        policy=template_policy,
        ops=ops if has_real_co else None,
        default_loop_iters=max(1, int(loop_iters)),
        uniformized_barrier_cbrs=barrier_prob_cbrs,
        wait_op_indices=wait_op_indices,
        mem_attribution=mem_attr_by_pc or None,
    )
    pub_inst = int(tp.get("publish_inst_lines", 0))
    pub_rep = int(tp.get("publish_repeat", 0))
    gat_inst = int(tp.get("gather_inst_lines", 0))
    gat_rep = int(tp.get("gather_repeat", 0))

    signal_op_indices: List[int] = []
    if isinstance(comm_ir, dict):
        _bm_sig = comm_ir.get("binding_meta") if isinstance(comm_ir.get("binding_meta"), dict) else {}
        signal_op_indices = list(_bm_sig.get("signal_op_indices") or [])
    signal_anchor: Optional[Dict[str, Any]] = (
        find_causal_signal_anchor(ops, sorted(wait_op_indices), signal_op_indices)
        if whole_binary
        else None
    )
    if whole_binary and signal_anchor and int(signal_anchor.get("anchor_idx") or 0) > 0:
        tp["signal_dedup"] = "causal_dominator_in_place"
        tp["signal_placement"] = "cfg_dominator_in_place"
        tp["signal_anchor_idx"] = int(signal_anchor["anchor_idx"])
        tp["signal_note"] = (
            f"causal barrier FENCE+ATOMIC signal=1 placed at CFG execute-once dominator "
            f"idx={signal_anchor['anchor_idx']} (after {signal_anchor['ops_before_signal']} real .co ops, "
            f"before first wait idx={signal_anchor['first_wait_idx']})"
        )
    elif whole_binary and signal_anchor:
        tp["signal_dedup"] = "pre_body_hoisted_no_dominator"
        tp["signal_placement"] = "pre_body_hoisted_fallback"
        tp["signal_anchor_idx"] = 0
    else:
        tp["signal_placement"] = "pre_post_split_barrier"

    # Partition real `.co` instructions into pre-barrier (local activation read / prep) and post-barrier
    # (reduction / fused RMSNorm / quantization / local output writeback) so 100% of the real binary's
    # register dependencies, VALU/SFU/LDS instructions, and memory traffic execute in-place!
    first_atomic_idx = next((i for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC"), -1)
    first_spin_idx = min(spin_cbrs.keys()) if spin_cbrs else -1
    # No spin/atomic (e.g. AITER custom allreduce): keep the whole real binary in
    # pre_ops rather than slicing `ops[:-1]` / `ops[-1:]` with split_idx=-1.
    # Whole-binary plan (multi spin-CBR / grid-barrier): never split at all.
    if whole_binary:
        split_idx = len(ops)
    else:
        split_idx = first_spin_idx if first_spin_idx >= 0 else (first_atomic_idx if first_atomic_idx >= 0 else len(ops))

    # Ensure we never split inside a branch/label pair carelessly; emit complete real `.co` tail after barrier
    # while preserving all real non-EXIT instructions.
    pre_ops = [ins for ins in ops[:split_idx] if ins.get("op") != "EXIT"]
    post_ops = [] if whole_binary else [ins for ins in ops[split_idx:] if ins.get("op") != "EXIT"]
    # Collect labels defined in pre/post so cross-split branches don't leave undefined labels
    pre_labels = {str(ins.get("name", "")) for ins in pre_ops if ins.get("op") == "LABEL"}
    post_labels = {str(ins.get("name", "")) for ins in post_ops if ins.get("op") == "LABEL"}
    dropped_branch_ops = 0
    va_bind = _resolve_va_binding(va_layout, comm_stage_id=comm_stage_id, rank=0)

    def _emit_real_slice(
        f,
        slice_ops: Sequence[Dict[str, Any]],
        valid_labels: set,
        rank_r: int,
        peers: Sequence[int],
        is_post: bool,
        row_w: Sequence[float] = (),
        base_offset: int = 0,
        is_lead: bool = False,
        signal_anchor_idx: int = -1,
        emit_signal_cb: Optional[Callable[[], None]] = None,
        mean_w: float = 1.0,
    ) -> Tuple[int, int]:
        """Emit real `.co` instructions, binding peer LD/ST/ATOMIC and anchoring local I/O to chain VA."""
        nonlocal dropped_branch_ops, intranode_peer_ops, internode_peer_ops
        p_ops = 0
        loc_ops = 0
        peer_cursor = 0
        signal_emitted = False
        is_param_mode = str(tp.get("mode") or "") == "parametric_real_co"
        peer_scale = float(tp.get("peer_scale_factor") or 1.0)
        wait_va = (rank_r << GPU_SHIFT) | (va_bind["causal_flag_stage_off"] + rank_r * 0x10000)
        for idx_in_slice, ins in enumerate(slice_ops):
            op = ins.get("op", "")
            g_idx = idx_in_slice + base_offset
            if (
                whole_binary
                and is_lead
                and emit_signal_cb is not None
                and (not signal_emitted)
                and signal_anchor_idx > 0
                and g_idx == signal_anchor_idx
            ):
                emit_signal_cb()
                signal_emitted = True
            if op in ("BR", "CBR"):
                if g_idx in wait_op_indices:
                    if whole_binary:
                        # In-place replacement: keep control-flow position, turn the
                        # mapped wait_until polling loop into a causal event wait.
                        gate = f"spin_gate_{comm_stage_id}_{rank_r}_{g_idx}"
                        f.write(f"LABEL {gate}\n")
                        f.write(
                            f"CBR {gate} wait=0x{wait_va:x} until={max(1, len(peers))} "
                            f"op=ge{_pc_bytes_suffix(ins)}\n"
                        )
                        spin_wait_bindings.append({
                            "op_index": g_idx, "label": gate, "wait_va": f"0x{wait_va:x}",
                            "until": max(1, len(peers)), "until_source": "peers_fallback",
                            "source": wait_op_source,
                        })
                    # legacy pre/post split: mapped wait CBR replaced by template barrier
                    continue
                tgt = str(ins.get("target", ""))
                if tgt not in valid_labels:
                    dropped_branch_ops += 1
                    continue
            if op in ("LD", "ST", "ASYNC", "ATOMIC"):
                mods_list = list(ins.get("mods") or [])
                mods_set = {m.lower() for m in mods_list}
                imm = int(ins.get("imm_off", 0)) & 0xFFFF
                nlines = max(1, int(ins.get("nlines", 1)))
                pb = _pc_bytes_suffix(ins)
                ins_pc = ins.get("pc")
                attr = mem_attr_by_pc.get(int(ins_pc)) if (mem_attr_by_pc and ins_pc is not None) else None
                if attr is not None:
                    is_peer_data_op = bool(attr.is_peer_data)
                    is_peer_sync_op = bool(attr.is_peer_sync)
                    is_peer_op = is_peer_data_op or is_peer_sync_op
                    eff_mtype = str(attr.pte_mtype or ("uc" if is_peer_sync_op else ("nc" if is_peer_data_op else "rw")))
                    # Strictly preserve untouched real ISA cache modifiers from .co (NEVER fabricate sc0!)
                    raw_mods = " ".join(attr.isa_mods)
                else:
                    # Synthetic fallback (no real .co binary)
                    is_peer_sync_op = (op == "ATOMIC")
                    is_peer_data_op = (op in ("LD", "ST")) and bool({"sc0", "sc1"} & mods_set)
                    is_peer_op = is_peer_data_op or is_peer_sync_op
                    eff_mtype = "uc" if is_peer_sync_op else ("nc" if is_peer_data_op else "rw")
                    raw_mods = " ".join(mods_list)
                mod_seg = f" {raw_mods}" if raw_mods else ""

                if is_peer_op and peers:
                    chosen, peer_cursor = _weighted_peers(peers, row_w, count=1, cursor=peer_cursor)
                    peer = chosen[0]
                    p_ops += 1
                    peer_is_remote_node = is_multinode and ((peer // gpn) != (rank_r // gpn))
                    dom_tag = "rdma" if peer_is_remote_node else "xgmi"
                    if is_lead:
                        if peer_is_remote_node:
                            internode_peer_ops += 1
                        else:
                            intranode_peer_ops += 1

                    if op == "ATOMIC":
                        base = va_bind["flag_stage_off"] + (imm & 0xFFFF)
                        f.write(
                            f"ATOMIC 0x{base:x} 1{mod_seg} op=add dtype=i32 scope=system "
                            f"peer={peer} vc=lat domain={dom_tag} mtype=uc mclass=symm_flag grp=4{pb}\n"
                        )
                    elif is_peer_sync_op:
                        # Control-plane peer sync LD/ST: single cache line (4B-8B flag), vc=lat, mtype=uc,
                        # isolated in lower FLAG_BASE via grp=4 so it never aliases causal barrier flags or
                        # injects spurious multi-line bulk wire traffic.
                        base = va_bind["flag_stage_off"] + (imm & 0xFFFF)
                        flag_lines = 1
                        if op == "ST":
                            f.write(
                                f"ST 0x{base:x} {flag_lines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                                f"{mod_seg} peer={peer} vc=lat domain={dom_tag} mtype=uc mclass=symm_flag grp=4{pb}\n"
                            )
                        else:
                            f.write(
                                f"LD 0x{base:x} {flag_lines} {int(ins.get('dst', -1))} "
                                f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                                f"{mod_seg} peer={peer} vc=lat domain={dom_tag} mtype=uc mclass=symm_flag grp=4{pb}\n"
                            )
                    else:
                        # Data-plane peer transfer (symm_data / ring_buf): vc=bulk, orthogonal PTE mtype,
                        # untouched real ISA mods (plain/nt/sc0/sc1), scaled by peer_scale_factor!
                        base = va_bind["symm_stage_off"] + (imm & 0xFFFFFF)
                        emit_lines = nlines
                        emit_rep = 1
                        if is_param_mode:
                            w_mult = (
                                max(0.5, min(2.0, float(row_w[peer]) / max(1e-6, mean_w)))
                                if (peer_traffic_matrix and peer < len(row_w))
                                else 1.0
                            )
                            scaled_lines = max(1, int(round(nlines * peer_scale * w_mult)))
                            if scaled_lines > 32:
                                emit_rep = int(math.ceil(scaled_lines / 32.0))
                                emit_lines = max(1, min(32, int(round(scaled_lines / float(emit_rep)))))
                            else:
                                emit_lines = scaled_lines
                        vc_tag = "bulk"
                        if op == "ST":
                            if emit_rep > 1:
                                f.write(f"LOOP {emit_rep} {emit_lines * LINE_BYTES}\n")
                            f.write(
                                f"ST 0x{base:x} {emit_lines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                                f"{mod_seg} peer={peer} vc={vc_tag} domain={dom_tag} mtype={eff_mtype} mclass=symm_data grp=2{pb}\n"
                            )
                            if emit_rep > 1:
                                f.write("ENDLOOP\n")
                        elif op == "ASYNC":
                            if emit_rep > 1:
                                f.write(f"LOOP {emit_rep} {emit_lines * LINE_BYTES}\n")
                            f.write(
                                f"ASYNC 0x{base:x} {emit_lines}"
                                f"{mod_seg} peer={peer} vc={vc_tag} domain={dom_tag} mtype={eff_mtype} mclass=symm_data grp=2{pb}\n"
                            )
                            if emit_rep > 1:
                                f.write("ENDLOOP\n")
                        else:
                            if emit_rep > 1:
                                # Emit leading `emit_rep - 1` pipelined chunks with dst=-1 so synthetic
                                # peer_scale chunking does not inject false WAW stalls on the same VGPR;
                                # the final chunk writes the real dst so RAW/VMCNT hazards stay exact.
                                if emit_rep - 1 > 1:
                                    f.write(f"LOOP {emit_rep - 1} {emit_lines * LINE_BYTES}\n")
                                f.write(
                                    f"LD 0x{base:x} {emit_lines} -1 "
                                    f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                                    f"{mod_seg} peer={peer} vc={vc_tag} domain={dom_tag} mtype={eff_mtype} mclass=symm_data grp=2{pb}\n"
                                )
                                if emit_rep - 1 > 1:
                                    f.write("ENDLOOP\n")
                                tail_base = base + (emit_rep - 1) * emit_lines * LINE_BYTES
                                f.write(
                                    f"LD 0x{tail_base:x} {emit_lines} {int(ins.get('dst', -1))} "
                                    f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                                    f"{mod_seg} peer={peer} vc={vc_tag} domain={dom_tag} mtype={eff_mtype} mclass=symm_data grp=2{pb}\n"
                                )
                            else:
                                f.write(
                                    f"LD 0x{base:x} {emit_lines} {int(ins.get('dst', -1))} "
                                    f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                                    f"{mod_seg} peer={peer} vc={vc_tag} domain={dom_tag} mtype={eff_mtype} mclass=symm_data grp=2{pb}\n"
                                )
                else:
                    loc_ops += 1
                    loc_mc = (
                        str(getattr(attr, "mem_class", "") or "act").strip().lower()
                        if attr is not None
                        else "act"
                    )
                    if loc_mc not in ("act", "weight", "moe_weight", "kv_cache", "meta_scale", "symm_data", "symm_flag", "host_io"):
                        loc_mc = "act"
                    loc_anchor = va_bind["activation_base"] if va_layout else (
                        output_va_base if (is_post and op == "ST") else input_va_base
                    )
                    base = loc_anchor + imm
                    pat_attr = _mem_pattern_attrs(eff_mem_pattern, op, mods_list) if eff_mem_pattern is not None else ""
                    grp = 1 if (is_post and op == "ST") else 0
                    grp_attr = f" grp={grp}" if grp != 0 else ""
                    if op == "ATOMIC":
                        f.write(
                            f"ATOMIC 0x{base:x} 1{mod_seg} op=add dtype=i32 scope=device "
                            f"peer={rank_r} domain=local mtype={eff_mtype} mclass={loc_mc}{grp_attr}{pb}\n"
                        )
                    elif op == "ST":
                        f.write(
                            f"ST 0x{base:x} {nlines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            f"{mod_seg} peer={rank_r} domain=local mtype={eff_mtype} mclass={loc_mc}{grp_attr}{pat_attr}{pb}\n"
                        )
                    elif op == "ASYNC":
                        f.write(
                            f"ASYNC 0x{base:x} {nlines}"
                            f"{mod_seg} peer={rank_r} domain=local mtype={eff_mtype} mclass={loc_mc}{grp_attr}{pat_attr}{pb}\n"
                        )
                    else:
                        f.write(
                            f"LD 0x{base:x} {nlines} {int(ins.get('dst', -1))} "
                            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            f"{mod_seg} peer={rank_r} domain=local mtype={eff_mtype} mclass={loc_mc}{grp_attr}{pat_attr}{pb}\n"
                        )
            else:
                fmt_ins = ins
                if op == "CBR":
                    if g_idx in barrier_prob_cbrs:
                        fmt_ins = {**ins, "prob": 0.0}
                    elif ins.get("mode") == "loop" and g_idx in loop_trip_overrides:
                        fmt_ins = {**ins, "trip": loop_trip_overrides[g_idx]}
                    elif has_any_barrier and ins.get("mode", "prob") == "prob" and float(ins.get("prob", 0.5) or 0.0) > 0.0:
                        fmt_ins = {**ins, "uniform": True}
                line = _format_non_mem_inst(fmt_ins, mem_pattern_profile=eff_mem_pattern)
                if line:
                    f.write(line + "\n")
        if (
            whole_binary
            and is_lead
            and emit_signal_cb is not None
            and (not signal_emitted)
            and signal_anchor_idx >= len(slice_ops)
        ):
            emit_signal_cb()
            signal_emitted = True
        return p_ops, loc_ops

    _comm_region_disclosures: List[Dict[str, Any]] = []
    _comm_region_lines = build_region_headers(
        memory_regions,
        kernel_store=kernel_store,
        va_bind=va_bind,
        disclosures=_comm_region_disclosures,
    )
    with open(out_htr_path, "w", encoding="utf-8") as f:
        f.write(
            f"# HeteroSim Lockstep Comm Trace (Real .co Lifted): {kernel_name} "
            f"(co={co_basename}, gpus={R}, pattern={comm_pattern}, payload={payload_bytes_per_rank}B/rank, "
            f"lines_per_wg_peer={lines_per_wg_peer}, binding={binding_mode}, va={va_bind['source']})\n"
        )
        f.write(
            format_htr_header(
                schema_ver=2,
                arch=gfx_arch or "gfx942",
                gpus=R,
                grid=sum(ctas_by_rank),
                block=eff_waves * 64,
                waves_per_wg=eff_waves_per_wg,
                k_tile_scale=eff_k_tile_scale,
                name=kernel_name,
            )
            + "\n"
        )
        for _rl in _comm_region_lines:
            f.write(_rl + "\n")
        # Emit two compact templates per rank r: wave 0 (leader: publish + fence + causal signal + barrier + gather/tail)
        # and worker waves (1..W-1: barrier + gather/tail).
        for r in range(R):
            peers = order_peers_by_xcd_affinity(r, R, src_iod=0, n_iods=4 if xcds_per_gpu >= 4 else 1)
            # Per-peer weight scaling from MoE routing traffic matrix if provided
            row_w = (
                peer_traffic_matrix[r]
                if (peer_traffic_matrix and r < len(peer_traffic_matrix))
                else [1.0] * R
            )
            mean_w = max(1e-6, sum(float(row_w[p]) for p in peers if p < len(row_w)) / float(max(1, len(peers))))
            flag_self_base = va_bind["causal_flag_stage_off"] + (r * 0x10000)
            flag_self_va = (r << GPU_SHIFT) | flag_self_base

            def _emit_leader_publish() -> None:
                nonlocal lifted_peer_ops, lifted_signal_ops, intranode_peer_ops, internode_peer_ops
                if pub_inst > 0:
                    if pub_rep > 1:
                        f.write(f"LOOP {pub_rep} {pub_inst * LINE_BYTES}\n")
                    for p_idx, peer in enumerate(peers):
                        w_mult = (
                            max(0.5, min(2.0, float(row_w[peer]) / mean_w))
                            if peer < len(row_w)
                            else 1.0
                        )
                        p_lines = max(1, min(32, int(round(pub_inst * w_mult))))
                        sym_off = va_bind["symm_stage_off"] + (p_idx * 32 * LINE_BYTES)
                        peer_is_remote_node = is_multinode and ((peer // gpn) != (r // gpn))
                        vc_tag = "bulk" if peer_is_remote_node else "lat"
                        dom_tag = "rdma" if peer_is_remote_node else "xgmi"
                        if peer_is_remote_node:
                            internode_peer_ops += 1
                        else:
                            intranode_peer_ops += 1
                        f.write(
                            f"ST 0x{sym_off:x} {p_lines} {store_mod} peer={peer} vc={vc_tag} domain={dom_tag} mtype=nc mclass=symm_data grp=2\n".replace("  ", " ")
                        )
                        lifted_peer_ops += 1
                    if pub_rep > 1:
                        f.write("ENDLOOP\n")
                else:
                    f.write("WAITCNT 0 -1\n")
                f.write("PHASE warp_signal\n")
                f.write(f"{sync_fence}\n")
                for peer in peers:
                    flag_peer_base = va_bind["causal_flag_stage_off"] + (peer * 0x10000)
                    sig_dom = "rdma" if (is_multinode and ((peer // gpn) != (r // gpn))) else "xgmi"
                    f.write(
                        f"ATOMIC 0x{flag_peer_base:x} 1 sc1 op=add dtype=i32 scope=system "
                        f"peer={peer} signal=1 vc=lat domain={sig_dom} mtype=uc mclass=symm_flag\n"
                    )
                    lifted_signal_ops += 1

            for wave_role in ("lead", "work"):
                f.write(f"TEMPLATE comm_r{r}_{wave_role}\n")
                for _at_line in _format_addrtable_entries(addr_tables):
                    f.write(_at_line + "\n")
                f.write("PHASE warp_sender\n")
                is_lead = wave_role == "lead"
                _anchor_idx = int(signal_anchor["anchor_idx"]) if (whole_binary and signal_anchor) else -1
                _use_in_place_signal = whole_binary and is_lead and (_anchor_idx > 0)
                # Whole-binary plan: only hoist leader publish/signal before instruction 0
                # when no execute-once CFG dominator exists before first_wait.
                if whole_binary and is_lead and (not _use_in_place_signal):
                    _emit_leader_publish()

                # 1. Real .co prologue (whole-binary plan carries the complete real binary here)
                p_pre, l_pre = _emit_real_slice(
                    f, pre_ops, pre_labels, r, peers, is_post=False, row_w=row_w, base_offset=0,
                    is_lead=is_lead,
                    signal_anchor_idx=_anchor_idx if _use_in_place_signal else -1,
                    emit_signal_cb=_emit_leader_publish if _use_in_place_signal else None,
                    mean_w=mean_w,
                )
                if is_lead:
                    lifted_peer_ops += p_pre
                    lifted_local_mem_ops += l_pre

                # 2. Legacy pre/post split: peer-aware publish + fence + signal between regions
                if (not whole_binary) and is_lead:
                    _emit_leader_publish()

                # 3. Causal hardware event-driven barrier (idempotent when the real binary
                # already waited via replaced spin CBRs)
                f.write("PHASE warp_receiver\n")
                spin_lbl = f"spin_lockstep_{comm_stage_id}_{r}_{wave_role}"
                f.write(f"LABEL {spin_lbl}\n")
                f.write(f"CBR {spin_lbl} wait=0x{flag_self_va:x} until={len(peers)} op=ge\n")
                if is_lead:
                    lifted_spin_waits += 1

                # 4. All-peer gather (allreduce) or routing-weighted A2A receive (dispatch/combine/alltoall)
                # (Only emitted in legacy template_only / supplement mode; uses orthogonal mtype=nc + vc=bulk, NOT fake sc0!)
                if is_a2a_pattern:
                    if gat_inst > 0:
                        for p_idx, peer in enumerate(peers):
                            c_mult = 1.0
                            if (
                                peer_traffic_matrix
                                and peer < len(peer_traffic_matrix)
                                and r < len(peer_traffic_matrix[peer])
                            ):
                                col_vals = [
                                    float(peer_traffic_matrix[q][r])
                                    for q in peers
                                    if q < len(peer_traffic_matrix) and r < len(peer_traffic_matrix[q])
                                ]
                                col_mean = max(1e-6, sum(col_vals) / float(max(1, len(col_vals))))
                                c_mult = max(0.5, min(2.0, float(peer_traffic_matrix[peer][r]) / col_mean))
                            recv_lines = max(1, min(32, int(round(gat_inst * c_mult))))
                            sym_off = va_bind["symm_stage_off"] + (p_idx * 32 * LINE_BYTES)
                            peer_is_remote_node = is_multinode and ((peer // gpn) != (r // gpn))
                            dom_tag = "rdma" if peer_is_remote_node else "xgmi"
                            if gat_rep > 1:
                                f.write(f"LOOP {gat_rep} {recv_lines * LINE_BYTES}\n")
                            f.write(f"LD 0x{sym_off:x} {recv_lines} nt peer={peer} vc=bulk domain={dom_tag} mtype=nc mclass=symm_data grp=2\n")
                            if gat_rep > 1:
                                f.write("ENDLOOP\n")
                            if is_lead:
                                lifted_peer_ops += 1
                                if peer_is_remote_node:
                                    internode_peer_ops += 1
                                else:
                                    intranode_peer_ops += 1
                else:
                    if gat_inst > 0:
                        if gat_rep > 1:
                            f.write(f"LOOP {gat_rep} {gat_inst * LINE_BYTES}\n")
                        for p_idx, peer in enumerate(peers):
                            sym_off = va_bind["symm_stage_off"] + (p_idx * 32 * LINE_BYTES)
                            peer_is_remote_node = is_multinode and ((peer // gpn) != (r // gpn))
                            dom_tag = "rdma" if peer_is_remote_node else "xgmi"
                            f.write(f"LD 0x{sym_off:x} {gat_inst} peer={peer} vc=bulk domain={dom_tag} mtype=uc mclass=symm_data grp=2\n")
                            if is_lead:
                                lifted_peer_ops += 1
                                if peer_is_remote_node:
                                    internode_peer_ops += 1
                                else:
                                    intranode_peer_ops += 1
                        if gat_rep > 1:
                            f.write("ENDLOOP\n")
                f.write("WAITCNT 0 -1\n")

                if comm_pat == "allreduce_2stage" and gat_inst > 0:
                    f.write("PHASE warp_reducer\n")
                    for p_idx, peer in enumerate(peers):
                        sym_off = va_bind["symm_stage_off"] + ((len(peers) + p_idx) * 32 * LINE_BYTES)
                        peer_is_remote_node = is_multinode and ((peer // gpn) != (r // gpn))
                        vc_tag = "bulk" if peer_is_remote_node else "lat"
                        dom_tag = "rdma" if peer_is_remote_node else "xgmi"
                        f.write(
                            f"ST 0x{sym_off:x} {gat_inst} {store_mod} peer={peer} vc={vc_tag} domain={dom_tag} mtype=nc mclass=symm_data grp=2\n".replace("  ", " ")
                        )
                    f.write(f"{sync_fence}\n")
                    f.write("WAITCNT 0 -1\n")

                # 5. Real .co epilogue (legacy split only; whole-binary emitted it in step 1)
                if post_ops:
                    f.write("PHASE warp_reducer\n")
                    p_post, l_post = _emit_real_slice(
                        f, post_ops, post_labels, r, peers, is_post=True, row_w=row_w, base_offset=split_idx,
                    )
                    if is_lead:
                        lifted_peer_ops += p_post
                        lifted_local_mem_ops += l_post
                f.write("WAITCNT 0 -1\n")
                f.write("EXIT\n")
                f.write("ENDTEMPLATE\n")

        # Instantiate WGs on every GPU r = 0..R-1 using the precomputed `wg_schedule` / `comm_ctas`.

        for r in range(R):
            for u, xcd, io_sc in wg_schedule:
                eff_comm_xcd = (
                    _map_cta_to_xcd(u, _xcds_eff, eff_geom.get("xcd_swizzle"))
                    if (eff_geom is not None and eff_geom.get("xcd_swizzle"))
                    else xcd
                )
                f.write(
                    format_wg_line(
                        gpu=r,
                        xcd=eff_comm_xcd,
                        cta_idx=u,
                        xcds_per_gpu=_xcds_eff,
                        vgprs=vgprs,
                        sgprs=sgprs,
                        lds=lds_bytes,
                        granularity="fine",
                        io_scale=io_sc,
                        geometry=eff_geom,
                    )
                    + "\n"
                )
                flag_off = u * LINE_BYTES
                for w in range(eff_waves):
                    tpl = f"comm_r{r}_lead" if w == 0 else f"comm_r{r}_work"
                    act_off = ((u * eff_waves + w) * 4) * LINE_BYTES
                    sym_wg_off = ((u * eff_waves + w) * 64) * LINE_BYTES
                    flag_scratch_off = ((u * eff_waves + w) * 2) * LINE_BYTES
                    f.write(
                        f"  WAVE_FROM {tpl} off0=0x{act_off:x} off1=0x{act_off:x} "
                        f"off2=0x{sym_wg_off:x} off4=0x{flag_scratch_off:x} flag_off=0x{flag_off:x}\n"
                    )
                f.write("ENDWG\n")

    with open(out_htr_path, "r", encoding="utf-8") as _hf:
        _emitted_lines = _hf.read().splitlines()
    contract = audit_comm_htr_contract(
        _emitted_lines,
        va_bind=va_bind,
        comm_ir=comm_ir,
        dropped_branch_ops=dropped_branch_ops,
        replaced_spin_cbrs=len(wait_op_indices),
        strict=False,
        template_policy=tp,
        whole_binary=whole_binary,
        signal_anchor=signal_anchor,
    )
    if strict_binding and not contract.ok:
        # Refuse to emit any HTR when strict binding contract fails.
        try:
            os.remove(out_htr_path)
        except OSError:
            pass
        raise BindingContractError("; ".join(contract.violations))

    comm_ir_summary = None
    if isinstance(comm_ir, dict):
        _bm = comm_ir.get("binding_meta") if isinstance(comm_ir.get("binding_meta"), dict) else {}
        comm_ir_summary = {
            "schema": comm_ir.get("schema"),
            "kernel_family": comm_ir.get("kernel_family"),
            "provenance": comm_ir.get("provenance"),
            "confidence": comm_ir.get("confidence"),
            "annotation_count": len(comm_ir.get("annotations") or []),
            "unresolved_count": len(comm_ir.get("unresolved_mem_ops") or []),
            "folded_wait_count": len(comm_ir.get("folded_waits") or []),
            "source": _bm.get("source", "external_not_auto"),
            "annotations_truncated_suspected": bool(_bm.get("annotations_truncated_suspected", False)),
        }

    internode_co_mismatch = bool(
        is_multinode
        and has_real_co
        and ("internode" not in co_basename.lower())
        and ("rdma" not in co_basename.lower())
    )
    comm_semantics["intranode_peer_ops"] = intranode_peer_ops
    comm_semantics["internode_peer_ops"] = internode_peer_ops
    comm_semantics["internode_co_mismatch"] = internode_co_mismatch
    _ss_dict = sync_structure.to_dict()

    ws_plan = _plan_warp_specialization(
        waves_per_cta=eff_waves,
        comm_pattern=comm_pat,
        real_ops=ops,
        kernel_type="InterNode" if is_multinode else "IntraNode",
    )

    return {
        "name": kernel_name,
        "role": "comm",
        "frontend": "unified_co_backbone_v1",
        "co_source": co_basename,
        "binding_mode": binding_mode,
        "trace_path": out_htr_path,
        "addr_trace_path": addr_trace_path,
        "real_inst_count": len(ops),
        "lifted_peer_ops": lifted_peer_ops,
        "lifted_signal_ops": lifted_signal_ops,
        "lifted_spin_waits": lifted_spin_waits,
        "lifted_local_mem_ops": lifted_local_mem_ops,
        "mem_attribution": mem_attr_summary,
        "per_rank_ctas": [comm_ctas] * R,
        "target_ctas_per_rank": target_comm_ctas,
        "sim_ctas_per_rank": comm_ctas,
        "rep_cta_reduction_active": bool(use_rep_cta),
        "full_grid": bool(full_grid),
        "waves_per_cta": eff_waves,
        "payload_bytes_per_rank": int(payload_bytes_per_rank),
        "sim_payload_bytes_per_rank": int(sim_payload_b),
        "comm_payload_scale": round(comm_payload_scale, 4),
        "k_tile_scale": round(comm_payload_scale, 4) if comm_payload_scale > 1.001 else float(eff_k_tile_scale or 1.0),
        "region_headers_fallback": bool(_comm_region_disclosures),
        "region_headers_count": len(_comm_region_lines),
        "vgprs": vgprs,
        "sgprs": sgprs,
        "lds_bytes": lds_bytes,
        "geometry_source": geom_attrs["source"],
        "memory_pattern_source": mem_pattern_source,
        **({"geometry_attrs": geom_attrs} if eff_geom is not None else {}),
        "lines_per_wg_peer": lines_per_wg_peer,
        "comm_pattern": comm_pattern,
        "comm_pattern_family": comm_pattern_family,
        "comm_semantics": comm_semantics,
        "warp_specialization": ws_plan,
        "va_binding": va_bind,
        "template_policy": tp,
        "binding_check": {
            "schema": "hsim.binding_check.v2",
            "ok": (dropped_branch_ops == 0 and contract.ok),
            "plan_id": plan_id,
            "whole_binary": whole_binary,
            "peer_binding": "routing_weighted" if peer_traffic_matrix else "uniform_round_robin",
            "va_binding_source": va_bind["source"],
            "real_inst_count": len(ops),
            "pre_inst_count": len(pre_ops),
            "post_inst_count": len(post_ops),
            "dropped_branch_ops": dropped_branch_ops,
            "replaced_spin_cbrs": len(wait_op_indices),
            "unmatched_spin_cbrs": sorted(i for i in spin_cbrs if i not in wait_op_indices),
            "unmatched_spin_classifications": _ss_dict.get("unmatched_spin_classifications") or {},
            "wait_binding_source": wait_op_source,
            "spin_wait_bindings": spin_wait_bindings[:16],
            "split_idx": split_idx,
            "first_atomic_idx": first_atomic_idx,
            "first_spin_idx": first_spin_idx,
            "atomic_before_split": sum(1 for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC" and i < split_idx),
            "atomic_after_split": sum(1 for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC" and i >= split_idx),
            "sync_structure": _ss_dict,
            "signal_anchor": signal_anchor,
            "normalized_loop_cbrs": normalized_loop_cbrs,
            "max_nested_loop_iters": DEFAULT_MAX_NESTED_LOOP_ITERS,
            "uniformized_barrier_cbrs": sorted(barrier_prob_cbrs),
            "transport_binding": comm_semantics["transport_binding"],
            "intranode_peer_ops": intranode_peer_ops,
            "internode_peer_ops": internode_peer_ops,
            "internode_co_mismatch": internode_co_mismatch,
            "template_policy": tp,
            "comm_ir": comm_ir_summary,
            "contract": contract.to_dict(),
            "geometry_precedence": geometry_precedence(),
            "launch_geometry": effective_geometry,
            "notes": (
                "whole_binary_cfg_v1 keeps all real BR/CBR targets reachable in one template and "
                "replaces spin CBRs in place with causal event waits; legacy pre_post_split_v1 "
                "drops cross-split branch targets (reported, never silent)."
            ),
        },
    }


# ---------------------------------------------------------------------------
# P7a/P7b Helpers: Image Launch Geometry, Real MoE Routing, K-Tile Sampling & MegaMoE v2 Fused Stages
# ---------------------------------------------------------------------------
def resolve_image_comm_launch_geometry(
    *,
    role: str,
    stage: str = "",
    backend: str = "",
    num_gpus: int = 8,
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    top_k: int = 8,
    dtype: str = "fp8",
    gpu_arch: str = "mi300x",
    fallback_ctas: int = 8,
) -> Dict[str, Any]:
    """Resolve real communication `(ctas, waves, source)` from image tuning tables / op defaults."""
    b = str(backend or "").lower().strip()
    st = str(stage or "").lower().strip()
    r = str(role or "").lower().strip()
    arch_str = (
        "gfx950"
        if any(k in str(gpu_arch or "").lower() for k in ("355", "350", "gfx950"))
        else "gfx942"
    )
    if r == "moe_a2a" and ("flydsl" in b or "megamoe" in b):
        if arch_str == "gfx950":
            try:
                from .io_image_extractor import lookup_flydsl_megamoe_tuning
                hit = lookup_flydsl_megamoe_tuning(
                    st or "dispatch", dtype, hidden_dim, top_k, batch_tokens
                )
                if isinstance(hit, dict) and int(hit.get("block_num") or hit.get("ctas") or 0) > 0:
                    return {
                        "ctas": int(hit.get("block_num") or hit.get("ctas")),
                        "waves": max(1, min(8, int(hit.get("warp_num_per_block") or hit.get("waves") or (8 if st == "combine" else 4)))),
                        "source": "image_flydsl_megamoe_tuning",
                    }
            except Exception:
                pass
        if st == "combine":
            return {"ctas": 128, "waves": 8, "source": "image_flydsl_default_128x8"}
        return {"ctas": 128, "waves": 4, "source": "image_flydsl_default_128x4"}

    if r == "moe_a2a" and ("mori" in b or not b):
        try:
            from .kernel_store import lookup_mori_launch_config
            hit = lookup_mori_launch_config(
                phase=st or "dispatch", ngpu=int(num_gpus), batch_tokens=int(batch_tokens),
                hidden_dim=int(hidden_dim), dtype=str(dtype), arch=arch_str,
            )
            if isinstance(hit, dict) and int(hit.get("block_num") or hit.get("ctas") or 0) > 0:
                return {
                    "ctas": int(hit.get("block_num") or hit.get("ctas")),
                    "waves": max(1, min(8, int(hit.get("warp_num_per_block") or hit.get("waves") or 4))),
                    "source": "image_mori_tuning",
                }
        except Exception:
            pass
        return {"ctas": 64, "waves": 4, "source": "mori_default_64x4"}

    if r == "allreduce":
        try:
            from .kernel_store import lookup_allreduce_launch_config
            hit = lookup_allreduce_launch_config(
                ngpu=int(num_gpus), batch_tokens=int(batch_tokens),
                hidden_dim=int(hidden_dim), dtype=str(dtype), arch=arch_str,
            )
            if isinstance(hit, dict) and int(hit.get("block_num") or hit.get("ctas") or 0) > 0:
                return {
                    "ctas": int(hit.get("block_num") or hit.get("ctas")),
                    "waves": max(1, min(8, int(hit.get("warp_num_per_block") or hit.get("waves") or 4))),
                    "source": "image_allreduce_tuning",
                }
        except Exception:
            pass

    return {"ctas": max(2, int(fallback_ctas)), "waves": 4, "source": "heuristic_payload_fallback"}


def resolve_moe_routing_distribution(
    *,
    num_gpus: int,
    batch_tokens: int = 32,
    num_routed_experts: int = 256,
    top_k: int = 8,
    eplb_enabled: bool = False,
    skew_factor: float = 0.0,
    routing_matrix: Optional[List[List[float]]] = None,
    routing_trace_path: str = "",
) -> Dict[str, Any]:
    """Resolve per-rank MoE token loads and `R x R` peer traffic matrix."""
    R = max(2, int(num_gpus))
    if routing_trace_path and os.path.isfile(routing_trace_path):
        with open(routing_trace_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        mat = doc.get("src_dst_matrix") or doc.get("traffic_matrix") or []
        toks = doc.get("per_rank_tokens") or doc.get("per_rank_routed_tokens") or []
        if len(mat) == R:
            if len(toks) != R:
                toks = [sum(float(mat[q][p]) for q in range(R) if q != p) for p in range(R)]
            mean_t = max(1e-6, sum(float(x) for x in toks) / float(R))
            ratios = [round(max(0.05, float(x) / mean_t), 4) for x in toks]
            return {
                "per_rank_tokens": [float(x) for x in toks],
                "per_rank_ratios": ratios,
                "src_dst_matrix": [[float(v) for v in row] for row in mat],
                "straggler_skew": round(max(ratios), 4),
                "source": "external_routing_trace",
            }
    if isinstance(routing_matrix, list) and len(routing_matrix) == R:
        toks = [sum(float(routing_matrix[q][p]) for q in range(R) if q != p and p < len(routing_matrix[q])) for p in range(R)]
        mean_t = max(1e-6, sum(toks) / float(R))
        ratios = [round(max(0.05, float(x) / mean_t), 4) for x in toks]
        return {
            "per_rank_tokens": toks,
            "per_rank_ratios": ratios,
            "src_dst_matrix": [[float(v) for v in row] for row in routing_matrix],
            "straggler_skew": round(max(ratios), 4),
            "source": "explicit_routing_matrix",
        }
    try:
        from modules.serving.src.moe_routing import compute_moe_routing_stats
        stats = compute_moe_routing_stats(
            num_tokens=max(1, int(batch_tokens)),
            n_routed=max(1, int(num_routed_experts)),
            topk=max(1, int(top_k)),
            ep_size=R,
            eplb_enabled=bool(eplb_enabled),
        )
        raw_toks = [float(x) for x in (stats.get("per_rank_routed_tokens") or [])]
        if len(raw_toks) == R:
            mean_t = max(1e-6, sum(raw_toks) / float(R))
            ratios = [round(max(0.05, x / mean_t), 4) for x in raw_toks]
            mat = [[0.0 if p == r else float(raw_toks[p]) for p in range(R)] for r in range(R)]
            return {
                "per_rank_tokens": raw_toks,
                "per_rank_ratios": ratios,
                "src_dst_matrix": mat,
                "straggler_skew": round(float(stats.get("straggler_skew", max(ratios))), 4),
                "source": "moe_routing_first_principles",
            }
    except Exception:
        pass
    sf = max(1.0, float(skew_factor or 1.45))
    ratios = []
    for r in range(R):
        frac = float(r) / float(max(1, R - 1))
        ratios.append(round((1.0 / sf) + frac * (sf - (1.0 / sf)), 4))
    mean_t = max(1.0, float(batch_tokens * top_k) / float(R))
    toks = [round(mean_t * x, 2) for x in ratios]
    mat = [[0.0 if p == r else float(toks[p]) for p in range(R)] for r in range(R)]
    return {
        "per_rank_tokens": toks,
        "per_rank_ratios": ratios,
        "src_dst_matrix": mat,
        "straggler_skew": round(max(ratios), 4),
        "source": "linear_skew_fallback",
    }


def compute_k_tile_sampling(
    k_dim: int,
    dtype: str = "fp8",
    max_sim_iters: int = DEFAULT_MAX_NESTED_LOOP_ITERS,
) -> Dict[str, Any]:
    """Compute steady-state K-loop sampling count and exact duration scale factor."""
    k = max(1, int(k_dim or 1))
    tile_k = 256 if str(dtype or "fp8").lower() in ("fp8", "fp4", "mxfp4", "int8") else 128
    k_tiles = max(1, int(math.ceil(float(k) / float(tile_k))))
    sim_iters = max(1, min(k_tiles, max(1, int(max_sim_iters or DEFAULT_MAX_NESTED_LOOP_ITERS))))
    return {
        "k_dim": k,
        "tile_k": tile_k,
        "k_tiles": k_tiles,
        "sim_loop_iters": sim_iters,
        "k_tile_scale": round(float(k_tiles) / float(sim_iters), 4),
    }


def resolve_megamoe_fused_mode(
    gpu_arch: str = "mi300x",
    megamoe_fused: Any = "auto",
    comm_backend: str = "",
) -> bool:
    """Resolve whether to execute FlyDSL MegaMoE v2 persistent tile-pipelined fused stages."""
    if isinstance(megamoe_fused, bool):
        return megamoe_fused
    req = str(megamoe_fused or "auto").strip().lower()
    if req in ("on", "true", "1", "fused"):
        return True
    if req in ("off", "false", "0", "staged"):
        return False
    is_mi355 = any(k in str(gpu_arch or "").lower() for k in ("355", "350", "gfx950"))
    return bool(is_mi355 and ("mori" not in str(comm_backend or "").lower()))


def lift_megamoe_v2_fused_stages(
    *,
    stage: str,  # "stage1" | "stage2"
    out_htr_path: str,
    kernel_name: str,
    num_gpus: int,
    batch_tokens: int = 64,
    hidden_dim: int = 7168,
    moe_inter_local: int = 2048,
    top_k: int = 8,
    dtype: str = "fp8",
    gpu_arch: str = "mi300x",
    xcds_per_gpu: int = 8,
    co_dir: str = "",
    peer_traffic_matrix: Optional[List[List[float]]] = None,
    comm_stage_id: int = 0,
    gpus_per_node: int = 8,
    full_grid: bool = False,
    memory_regions: Optional[List[Dict[str, Any]]] = None,
    kernel_store: Any = None,
) -> Dict[str, Any]:
    """Lift one FlyDSL MegaMoE v2 persistent tile-pipelined fused kernel into `.htr`."""
    R = max(2, int(num_gpus))
    st = "stage2" if str(stage).lower().strip() == "stage2" else "stage1"
    os.makedirs(os.path.dirname(os.path.abspath(out_htr_path)), exist_ok=True)
    disp_bpe = 1 if "fp8" in str(dtype).lower() or "fp4" in str(dtype).lower() else 2
    comb_bpe = 2
    gpn = max(2, min(int(gpus_per_node), R))
    is_multinode = R > gpn

    if st == "stage1":
        comm_co, comm_name = resolve_real_co_for_role("dispatch", gpu_arch, co_dir, backend="flydsl", dtype=dtype)
        gemm_co, gemm_name = resolve_real_co_for_role("moe", gpu_arch, co_dir, dtype=dtype)
        k_info = compute_k_tile_sampling(hidden_dim, dtype)
        payload_bytes = max(LINE_BYTES * R, int(round(batch_tokens * top_k * ((R - 1.0) / float(R)) * hidden_dim * disp_bpe)))
    else:
        comm_co, comm_name = resolve_real_co_for_role("combine", gpu_arch, co_dir, backend="flydsl", dtype=dtype)
        gemm_co, gemm_name = resolve_real_co_for_role("moe", gpu_arch, co_dir, dtype=dtype)
        k_info = compute_k_tile_sampling(moe_inter_local, dtype)
        payload_bytes = max(LINE_BYTES * R, int(round(batch_tokens * top_k * ((R - 1.0) / float(R)) * hidden_dim * comb_bpe)))

    def _load_ops(p: str, is_comm: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if p and os.path.isfile(p):
            kf = _infer_lockstep_kernel_filter(p, role="comm" if is_comm else "compute", dtype=dtype)
            m, o, _ = parse_co_file_cached(
                p, loop_iters=1 if is_comm else k_info["sim_loop_iters"],
                is_allreduce=is_comm, cfg_mode=True, primary_loop_only=False,
                kernel_filter=kf,
            )
            if not (int(m.get("vgprs", 0) or 0) <= 0 and len(o) <= 2):
                return m, o
        return (
            {"vgprs": 64, "sgprs": 32, "lds_bytes": 16384},
            [{"op": "ALU", "dst": 0, "s0": 0, "s1": 0}, {"op": "EXIT"}],
        )

    comm_meta, comm_ops = _load_ops(comm_co, True)
    gemm_meta, gemm_ops = _load_ops(gemm_co, False)
    comm_norm = normalize_nested_loop_cbrs(comm_ops, max_effective_iters=DEFAULT_MAX_NESTED_LOOP_ITERS)
    comm_bar = set(find_barrier_spanning_prob_cbrs(comm_ops))
    gemm_norm = normalize_nested_loop_cbrs(gemm_ops, max_effective_iters=DEFAULT_MAX_NESTED_LOOP_ITERS)
    gemm_bar = set(find_barrier_spanning_prob_cbrs(gemm_ops))

    num_tiles = max(2, min(8, int(math.ceil(float(batch_tokens * max(1, top_k)) / float(max(1, R * 32))))))
    _xcds = max(1, int(xcds_per_gpu))
    if full_grid:
        total_wgs = max(4, min(64, _xcds * 8))
        n_prod_wgs = max(1, total_wgs // 4) if st == "stage1" else max(2, (total_wgs * 3) // 4)
        n_cons_wgs = max(1, total_wgs - n_prod_wgs)
        io_scale_prod = 1.0
    else:
        total_wgs = max(2, min(8, _xcds))
        n_prod_wgs = max(1, total_wgs // 4) if st == "stage1" else max(1, (total_wgs * 3) // 4)
        n_cons_wgs = max(1, total_wgs - n_prod_wgs)
        target_prod_cus = 32 if st == "stage1" else 96
        io_scale_prod = max(1.0, float(target_prod_cus) / float(n_prod_wgs))

    eff_waves = 2
    lines_per_tile_peer = max(
        1,
        int(math.ceil(float(payload_bytes) / float(max(1, LINE_BYTES * (R - 1) * num_tiles * n_prod_wgs * io_scale_prod)))),
    )
    tile_inst_lines = min(32, lines_per_tile_peer)
    tile_repeat = max(1, int(math.ceil(float(lines_per_tile_peer) / float(tile_inst_lines))))

    if (n_prod_wgs + n_cons_wgs) > (_xcds * 38):
        raise ValueError(
            f"MegaMoE fused producer+consumer CTAs ({n_prod_wgs}+{n_cons_wgs}) exceed "
            f"single-wave CU capacity ({_xcds * 38}) — would risk producer/consumer co-scheduling deadlock"
        )
    stage_flag_base = FLAG_BASE + 0x04000000 + (((comm_stage_id % 30) + 1) * 0x400000) + (0x200000 if st == "stage2" else 0)
    stage_sym_base = SYMM_HEAP_BASE + ((comm_stage_id + 1) * 0x1000000)

    def _tile_flag_off(rank_dst: int, tile_idx: int) -> int:
        return stage_flag_base + (rank_dst * 0x20000) + (tile_idx * LINE_BYTES)

    def _emit_compact_isa(
        f,
        raw_ops: Sequence[Dict[str, Any]],
        lbl_prefix: str,
        norm_map: Dict[int, int],
        bar_set: set,
        rank_r: int,
        cap_insts: int = 240,
    ) -> None:
        subset = [o for o in raw_ops if o.get("op") not in ("EXIT", "BARRIER")][:cap_insts]
        valid_labels = {f"{lbl_prefix}{o['name']}" for o in subset if o.get("op") == "LABEL" and o.get("name")}
        for idx_o, ins in enumerate(subset):
            op = ins.get("op", "")
            if op == "LABEL":
                f.write(f"LABEL {lbl_prefix}{ins['name']}\n")
            elif op in ("BR", "CBR"):
                tgt = f"{lbl_prefix}{ins.get('target', '')}"
                if tgt not in valid_labels:
                    continue
                fmt_ins = {**ins, "target": tgt}
                if op == "CBR":
                    if idx_o in bar_set:
                        fmt_ins["prob"] = 0.0
                    elif ins.get("mode") == "loop" and idx_o in norm_map:
                        fmt_ins["trip"] = norm_map[idx_o]
                ln = _format_non_mem_inst(fmt_ins)
                if ln:
                    f.write(ln + "\n")
            elif op in ("LD", "ST", "ASYNC"):
                imm = int(ins.get("imm_off", 0)) & 0xFFFF
                nl = max(1, min(8, int(ins.get("nlines", 1))))
                pb = _pc_bytes_suffix(ins)
                base = ACT_CHAIN_BASE + imm
                if op == "ST":
                    f.write(f"ST 0x{base:x} {nl} peer={rank_r} grp=1{pb}\n")
                elif op == "ASYNC":
                    f.write(f"ASYNC 0x{base:x} {nl} peer={rank_r}{pb}\n")
                else:
                    f.write(f"LD 0x{base:x} {nl} peer={rank_r}{pb}\n")
            elif op == "ATOMIC":
                continue
            else:
                ln = _format_non_mem_inst(ins)
                if ln:
                    f.write(ln + "\n")

    lifted_peer_ops = 0
    lifted_signal_ops = 0
    lifted_spin_waits = 0
    vgprs = max(int(comm_meta.get("vgprs", 64)), int(gemm_meta.get("vgprs", 64)))
    sgprs = max(int(comm_meta.get("sgprs", 32)), int(gemm_meta.get("sgprs", 32)))
    lds_b = max(int(comm_meta.get("lds_bytes", 16384)), int(gemm_meta.get("lds_bytes", 16384)))

    _mm_region_disclosures: List[Dict[str, Any]] = []
    _mm_region_lines = build_region_headers(
        memory_regions,
        kernel_store=kernel_store,
        disclosures=_mm_region_disclosures,
    )
    with open(out_htr_path, "w", encoding="utf-8") as f:
        f.write(
            f"# HeteroSim FlyDSL MegaMoE v2 Persistent Fused ({st}): {kernel_name} "
            f"(gpus={R}, tiles={num_tiles}, prod_wgs={n_prod_wgs}, cons_wgs={n_cons_wgs}, "
            f"io_scale={io_scale_prod:.3f}, k_tile_scale={k_info['k_tile_scale']})\n"
        )
        f.write(
            f"HEADER schema_ver=2 arch={gpu_arch} gpus={R} "
            f"grid={R * (n_prod_wgs + n_cons_wgs)} block=256 k_tile_scale={k_info['k_tile_scale']} name={kernel_name}\n"
        )
        for _rl in _mm_region_lines:
            f.write(_rl + "\n")
        for r in range(R):
            peers = order_peers_by_xcd_affinity(r, R, src_iod=0, n_iods=4 if _xcds >= 4 else 1)
            row_w = (
                peer_traffic_matrix[r]
                if (peer_traffic_matrix and r < len(peer_traffic_matrix))
                else [1.0] * R
            )
            mean_w = max(1e-6, sum(float(row_w[p]) for p in peers if p < len(row_w)) / float(max(1, len(peers))))

            for u_p in range(n_prod_wgs):
                xcd = u_p % _xcds
                sc_attr = f" io_scale={io_scale_prod:.3f}" if io_scale_prod > 1.001 else ""
                f.write(f"WG gpu={r} xcd={xcd} vgprs={vgprs} sgprs={sgprs} lds={lds_b} granularity=fine{sc_attr}\n")
                for w in range(eff_waves):
                    f.write("  WAVE\n")
                    for t_idx in range(num_tiles):
                        if st == "stage1":
                            f.write("    PHASE megamoe_s1_dispatch\n")
                            if w == 0 and u_p == 0 and t_idx == 0:
                                _emit_compact_isa(f, comm_ops, f"s1d_r{r}_", comm_norm, comm_bar, r, cap_insts=120)
                        else:
                            f.write("    PHASE megamoe_s2_gemm2_scatter\n")
                            if w == 0:
                                _emit_compact_isa(f, gemm_ops, f"s2g_r{r}_u{u_p}_t{t_idx}_", gemm_norm, gemm_bar, r, cap_insts=120)
                            f.write("    PHASE megamoe_s2_p2p_epilog\n")
                        if w == 0:
                            if tile_repeat > 1:
                                f.write(f"    LOOP {tile_repeat} {tile_inst_lines * LINE_BYTES}\n")
                            for p_idx, peer in enumerate(peers):
                                wm = max(0.5, min(2.0, float(row_w[peer]) / mean_w)) if peer < len(row_w) else 1.0
                                pl = max(1, min(32, int(round(tile_inst_lines * wm))))
                                sym_off = stage_sym_base + ((t_idx * R + p_idx) * 32 * LINE_BYTES)
                                is_rn = is_multinode and ((peer // gpn) != (r // gpn))
                                vc_tag = "bulk" if is_rn else "lat"
                                dom_tag = "rdma" if is_rn else "xgmi"
                                f.write(f"    ST 0x{sym_off:x} {pl} sc0 peer={peer} vc={vc_tag} domain={dom_tag} grp=2\n")
                                lifted_peer_ops += 1
                            if tile_repeat > 1:
                                f.write("    ENDLOOP\n")
                            f.write("    WAITCNT 0 -1\n")
                            f.write("    FENCE scope=wg sem=rel\n")
                            for peer in peers:
                                fo = _tile_flag_off(peer, t_idx)
                                sig_dom = "rdma" if (is_multinode and ((peer // gpn) != (r // gpn))) else "xgmi"
                                f.write(f"    ATOMIC 0x{fo:x} 1 sc1 op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat domain={sig_dom}\n")
                                lifted_signal_ops += 1
                    f.write("    WAITCNT 0 -1\n    EXIT\n  ENDWAVE\n")
                f.write("ENDWG\n")

            expected_sigs = (R - 1) * n_prod_wgs
            for u_c in range(n_cons_wgs):
                xcd = (n_prod_wgs + u_c) % _xcds
                f.write(f"WG gpu={r} xcd={xcd} vgprs={vgprs} sgprs={sgprs} lds={lds_b} granularity=fine\n")
                for w in range(eff_waves):
                    f.write("  WAVE\n")
                    for t_idx in range(u_c, num_tiles, n_cons_wgs):
                        fo_self = _tile_flag_off(r, t_idx)
                        fva = (r << GPU_SHIFT) | fo_self
                        wlbl = f"mm_w_{st}_{comm_stage_id}_{r}_{u_c}_{w}_{t_idx}"
                        f.write(f"    LABEL {wlbl}\n")
                        f.write(f"    CBR {wlbl} wait=0x{fva:x} until={expected_sigs} op=ge\n")
                        lifted_spin_waits += 1
                        if st == "stage1":
                            f.write("    PHASE megamoe_s1_gemm1\n")
                            _emit_compact_isa(f, gemm_ops, f"s1g_r{r}_u{u_c}_w{w}_t{t_idx}_", gemm_norm, gemm_bar, r, cap_insts=160)
                        else:
                            f.write("    PHASE megamoe_s2_combine_reduce\n")
                            sym_rx = stage_sym_base + ((t_idx * R + r) * 32 * LINE_BYTES)
                            f.write(f"    LD 0x{sym_rx:x} {tile_inst_lines} sc0 peer={r} grp=2\n")
                            _emit_compact_isa(f, comm_ops, f"s2c_r{r}_u{u_c}_w{w}_t{t_idx}_", comm_norm, comm_bar, r, cap_insts=100)
                    f.write("    WAITCNT 0 -1\n    EXIT\n  ENDWAVE\n")
                f.write("ENDWG\n")

    with open(out_htr_path, "r", encoding="utf-8") as _hf:
        _lines = _hf.read().splitlines()
    contract = audit_comm_htr_contract(_lines, strict=False)
    return {
        "name": kernel_name,
        "role": "megamoe_fused",
        "megamoe_fused": True,
        "megamoe_stage": st,
        "frontend": "megamoe_v2_tile_pipelined_v1",
        "co_source": f"{comm_name or 'synth'}+{gemm_name or 'synth'}",
        "binding_mode": "real_co_megamoe_fused" if (comm_co or gemm_co) else "synthetic_fallback",
        "trace_path": out_htr_path,
        "addr_trace_path": "",
        "real_inst_count": len(comm_ops) + len(gemm_ops),
        "lifted_peer_ops": lifted_peer_ops,
        "lifted_signal_ops": lifted_signal_ops,
        "lifted_spin_waits": lifted_spin_waits,
        "lifted_local_mem_ops": 0,
        "per_rank_ctas": [n_prod_wgs + n_cons_wgs] * R,
        "waves_per_cta": eff_waves,
        "payload_bytes_per_rank": int(payload_bytes),
        "num_tiles": num_tiles,
        "spatial_split": {"prod_wgs": n_prod_wgs, "cons_wgs": n_cons_wgs, "io_scale_prod": round(io_scale_prod, 3)},
        "k_tile_scale": float(k_info["k_tile_scale"]),
        "k_tiles": int(k_info["k_tiles"]),
        "sim_loop_iters": int(k_info["sim_loop_iters"]),
        "comm_pattern": f"megamoe_v2_{st}",
        "comm_pattern_family": "megamoe_fused",
        "region_headers_fallback": bool(_mm_region_disclosures),
        "region_headers_count": len(_mm_region_lines),
        "binding_check": {
            "schema": "hsim.binding_check.v2",
            "frontend": "megamoe_v2_tile_pipelined_v1",
            "ok": bool(contract.ok),
            "plan_id": f"megamoe_v2_{st}_tile_pipelined",
            "whole_binary": False,
            "dropped_branch_ops": 0,
            "contract": contract.to_dict(),
        },
    }


def write_lockstep_fabric_routes(
    out_path: str,
    *,
    gpu_arch: str,
    num_gpus: int,
    gpus_per_node: int = 8,
    qos_vc_isolation: bool = True,
) -> Dict[str, Any]:
    """Generate a full N-GPU fabric route table (intra-node xGMI + multi-node PCIe/NIC/Leaf/Spine)."""
    topo_arch, _, _ = _arch_to_microarch_preset(gpu_arch)
    gpn = max(2, min(int(gpus_per_node), int(num_gpus)))
    multi_node = int(num_gpus) > gpn
    topo = build_system_topology(
        arch=topo_arch,
        gpus=int(num_gpus),
        gpus_per_node=gpn,
        include_scale_out=multi_node,
    )
    table = write_fabric_topology(out_path, topo)
    table.setdefault("params", {})
    table["params"]["qos_vc_isolation"] = bool(qos_vc_isolation)
    if multi_node:
        table["params"]["dcqcn"] = True
        table["params"]["pfc"] = True
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    return {
        "path": out_path,
        "num_gpus": int(num_gpus),
        "gpus_per_node": gpn,
        "num_nodes": int(math.ceil(num_gpus / float(gpn))),
        "multi_node": multi_node,
        "route_count": len(table.get("routes") or []),
    }


def export_lockstep_perfetto(
    engine_out: Dict[str, Any],
    out_path: str,
    comm_timeline: Optional[Dict[str, Any]] = None,
) -> str:
    """Export an N-GPU cross-layer lockstep execution into enriched Chrome Trace / Perfetto JSON
    with sub-phase events, cross-GPU causal flow arrows (ph='s'/'f'), and cluster counters (ph='C').
    """
    events: List[Dict[str, Any]] = []
    num_gpus = int(engine_out.get("num_gpus", 1))
    kernels = engine_out.get("kernels") or []
    records = engine_out.get("records") or []
    freq = float(engine_out.get("effective_freq_ghz") or engine_out.get("freq_ghz") or 2.1)
    cyc_to_us = 1e-3 / max(0.1, freq)
    multi_node = num_gpus > 8

    for g in range(num_gpus):
        events.append({
            "name": "process_name",
            "ph": "M",
            "pid": g,
            "tid": 0,
            "args": {"name": f"GPU {g} (Node {g // 8})"},
        })
        for tid, tname in (
            (1, "Compute Stream (MFMA / VALU / Pack)"),
            (2, "Fabric IO & Link Queue (xGMI / RDMA)"),
            (3, "Sync Barrier & Fence Blocking (stall_event)"),
            (4, "Memory / VMEM & L2-MALL Cache"),
        ):
            events.append({
                "name": "thread_name",
                "ph": "M",
                "pid": g,
                "tid": tid,
                "args": {"name": tname},
            })

    # Group records by kernel_idx for cross-GPU straggler flow arrows
    by_k: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        by_k.setdefault(int(rec.get("kernel_idx", 0)), []).append(rec)

    flow_seq = 5000
    for k_idx, k_recs in sorted(by_k.items()):
        kmeta = kernels[k_idx] if k_idx < len(kernels) else {}
        kname = str(kmeta.get("name", f"kernel_{k_idx}"))
        krole = str(kmeta.get("role", "compute")).lower()
        straggler_rec = max(k_recs, key=lambda r: float(r.get("start_us", 0.0)))
        straggler_g = int(straggler_rec.get("gpu_id", 0))
        straggler_start = float(straggler_rec.get("start_us", 0.0))

        for rec in k_recs:
            g = int(rec.get("gpu_id", 0))
            start_us = float(rec.get("start_us", 0.0))
            end_us = float(rec.get("end_us", start_us))
            dur_us = max(0.02, end_us - start_us)
            launch_us = float(rec.get("launch_overhead_cycles", 0)) * cyc_to_us
            ev_stall_raw = int(rec.get("stall_event", 0))
            ev_stall = int(rec["stall_event_wall"]) if rec.get("stall_event_wall") is not None else ev_stall_raw
            ev_ws_us = float(rec.get("ev_wait_start_us", 0.0) or 0.0)
            ev_we_us = float(rec.get("ev_wait_end_us", 0.0) or 0.0)
            fence_stall = int(rec.get("stall_fence", 0))
            vmcnt_stall = int(rec.get("stall_vmcnt", rec.get("stall_vmem", 0)))
            mfma_cyc = int(rec.get("mfma_busy_cycles", rec.get("stall_mfma", 0)))
            l2_h = int(rec.get("l2_hit", 0))
            ic_h = int(rec.get("ic_hit", 0))
            hbm_h = int(rec.get("hbm", 0))
            rem_lines = int(rec.get("remote", 0))
            hit_pct = round(100.0 * (l2_h + ic_h) / float(max(1, l2_h + ic_h + hbm_h)), 2)

            if launch_us > 0.0 and start_us >= launch_us:
                events.append({
                    "name": f"CP/ACE Queue ({kname})",
                    "cat": "launch",
                    "ph": "X",
                    "pid": g,
                    "tid": 1,
                    "ts": round(start_us - launch_us, 4),
                    "dur": round(launch_us, 4),
                    "args": {"kernel": kname, "gpu": g},
                })

            if krole == "comm":
                # Use real C++ hardware timers directly (zero hardcoded 0.20/0.28/0.68 splits)
                tx_b = int(rec.get("tx_bytes", 0) or 0) or (rem_lines * 64)
                q_cyc = int(rec.get("queue_cycles", 0) or 0)
                ev_us = min(dur_us, max(0.0, float(ev_stall) * cyc_to_us))
                fence_us = min(max(0.0, dur_us - ev_us), max(0.0, float(fence_stall) * cyc_to_us))
                sync_us = ev_us + fence_us
                skew_us = max(0.0, straggler_start - start_us)
                raw_fio = float(rec.get("first_io_us", 0.0) or 0.0)
                raw_lio = float(rec.get("last_io_us", 0.0) or 0.0)
                has_ev_win = ev_we_us > ev_ws_us and start_us <= ev_ws_us <= end_us
                if raw_lio > raw_fio and start_us <= raw_fio <= end_us:
                    io_s = max(start_us, min(end_us, raw_fio))
                    io_e = max(io_s, min(end_us, raw_lio))
                    if io_s > start_us + 0.005:
                        events.append({
                            "name": f"{kname} · Pre-IO Local Exec",
                            "cat": "compute_phase",
                            "ph": "X",
                            "pid": g,
                            "tid": 1,
                            "ts": round(start_us, 4),
                            "dur": round(io_s - start_us, 4),
                            "args": {"role": krole, "co_source": kmeta.get("co_source", ""), "l2_mall_hit_pct": hit_pct},
                        })
                    events.append({
                        "name": f"{kname} · {'xGMI/RDMA Flight' if multi_node else 'xGMI Peer Flight'}",
                        "cat": "fabric_io",
                        "ph": "X",
                        "pid": g,
                        "tid": 2,
                        "ts": round(io_s, 4),
                        "dur": round(max(0.001, io_e - io_s), 4),
                        "args": {"tx_bytes": tx_b, "queue_cycles": q_cyc, "remote_lines": rem_lines, "l2_hit": l2_h, "ic_hit": ic_h, "hbm": hbm_h},
                    })
                    if sync_us > 0.005:
                        anchor_ts = ev_ws_us if has_ev_win else io_s
                        s_ts = round(max(start_us, min(end_us - sync_us, anchor_ts)), 4)
                        events.append({
                            "name": f"{kname} · Event Wait & Fence (C++)",
                            "cat": "sync_blocking",
                            "ph": "X",
                            "pid": g,
                            "tid": 3,
                            "ts": s_ts,
                            "dur": round(max(0.001, min(end_us, s_ts + sync_us) - s_ts), 4),
                            "args": {"stall_event_cycles": ev_stall, "stall_fence_cycles": fence_stall, "arrival_skew_us": round(skew_us, 3)},
                        })
                    if io_e < end_us - 0.005:
                        events.append({
                            "name": f"{kname} · Post-IO Reduce/Store",
                            "cat": "compute_phase",
                            "ph": "X",
                            "pid": g,
                            "tid": 1,
                            "ts": round(io_e, 4),
                            "dur": round(end_us - io_e, 4),
                            "args": {"insts": int(rec.get("insts", 0)), "ctas": int(rec.get("ctas_completed", 0))},
                        })
                else:
                    events.append({
                        "name": f"{kname} · Exec",
                        "cat": "compute_phase",
                        "ph": "X",
                        "pid": g,
                        "tid": 1,
                        "ts": round(start_us, 4),
                        "dur": round(dur_us, 4),
                        "args": {"role": krole, "tx_bytes": tx_b, "queue_cycles": q_cyc, "insts": int(rec.get("insts", 0)), "ctas": int(rec.get("ctas_completed", 0))},
                    })
                    if sync_us > 0.005:
                        s_ts = round(max(start_us, min(end_us - sync_us, ev_ws_us if has_ev_win else start_us)), 4)
                        events.append({
                            "name": f"{kname} · Event Wait & Fence (C++)",
                            "cat": "sync_blocking",
                            "ph": "X",
                            "pid": g,
                            "tid": 3,
                            "ts": s_ts,
                            "dur": round(sync_us, 4),
                            "args": {"stall_event_cycles": ev_stall, "stall_fence_cycles": fence_stall, "arrival_skew_us": round(skew_us, 3)},
                        })
                if g != straggler_g and skew_us > 0.02 and end_us >= straggler_start:
                    flow_seq += 1
                    events.append({
                        "name": f"Straggler GPU {straggler_g} -> GPU {g} ({kname})",
                        "cat": "cross_gpu_flow",
                        "ph": "s",
                        "id": flow_seq,
                        "pid": straggler_g,
                        "tid": 2,
                        "ts": round(straggler_start, 4),
                        "args": {"kernel": kname, "straggler_gpu": straggler_g},
                    })
                    events.append({
                        "name": f"Straggler GPU {straggler_g} -> GPU {g} ({kname})",
                        "cat": "cross_gpu_flow",
                        "ph": "f",
                        "bp": "e",
                        "id": flow_seq,
                        "pid": g,
                        "tid": 3,
                        "ts": round(end_us, 4),
                        "args": {"kernel": kname, "woken_gpu": g},
                    })
            else:
                # Decompose compute kernel into VMEM Input Load -> MFMA/VALU Core -> L2/HBM Store
                vm_us = min(dur_us * 0.45, max(dur_us * 0.14, float(vmcnt_stall) * cyc_to_us * 0.35))
                store_us = max(0.01, dur_us * 0.12)
                core_us = max(0.01, dur_us - vm_us - store_us)
                events.append({
                    "name": f"{kname} · VMEM/L2 Input Fetch",
                    "cat": "mem",
                    "ph": "X",
                    "pid": g,
                    "tid": 4,
                    "ts": round(start_us, 4),
                    "dur": round(vm_us, 4),
                    "args": {"l2_hit": l2_h, "ic_hit": ic_h, "hbm": hbm_h, "l2_mall_hit_pct": hit_pct},
                })
                events.append({
                    "name": f"{kname} · MFMA/VALU Active",
                    "cat": "compute_phase",
                    "ph": "X",
                    "pid": g,
                    "tid": 1,
                    "ts": round(start_us + vm_us * 0.4, 4),
                    "dur": round(core_us + vm_us * 0.6, 4),
                    "args": {
                        "role": krole,
                        "co_source": kmeta.get("co_source", ""),
                        "insts": int(rec.get("insts", 0)),
                        "mfma_busy_cycles": mfma_cyc,
                        "ctas": int(rec.get("ctas_completed", 0)),
                    },
                })
                events.append({
                    "name": f"{kname} · L2/MALL Store & Writeback",
                    "cat": "mem",
                    "ph": "X",
                    "pid": g,
                    "tid": 4,
                    "ts": round(max(start_us, end_us - store_us), 4),
                    "dur": round(store_us, 4),
                    "args": {"l2_mall_hit_pct": hit_pct, "hbm": hbm_h},
                })

    # Add cluster-wide Counter Tracks (ph='C') for BW, Queue Depth, and L2/MALL Hit Rate
    counter_pid = 999
    events.append({
        "name": "process_name",
        "ph": "M",
        "pid": counter_pid,
        "tid": 0,
        "args": {"name": "Cluster Telemetry Counters (BW / Queue / L2-MALL)"},
    })
    total_us_all = max(0.5, float(engine_out.get("total_us", 1.0)))
    for k_idx, k_recs in sorted(by_k.items()):
        kmeta = kernels[k_idx] if k_idx < len(kernels) else {}
        krole = str(kmeta.get("role", "compute")).lower()
        t_mid = sum(0.5 * (float(r.get("start_us", 0.0)) + float(r.get("end_us", 0.0))) for r in k_recs) / max(1, len(k_recs))
        l2_s = sum(int(r.get("l2_hit", 0)) + int(r.get("ic_hit", 0)) for r in k_recs)
        hbm_s = sum(int(r.get("hbm", 0)) for r in k_recs)
        hit_r = round(100.0 * l2_s / float(max(1, l2_s + hbm_s)), 2)
        rem_s = sum(int(r.get("remote", 0)) for r in k_recs)
        dur_avg = max(0.05, sum(max(0.01, float(r.get("end_us", 0.0)) - float(r.get("start_us", 0.0))) for r in k_recs) / max(1, len(k_recs)))
        bw_gbps = round(min(900.0, (rem_s * 64.0 / 1e9) / (dur_avg * 1e-6)), 2) if krole == "comm" else 0.0
        q_depth = round(sum(1 for r in k_recs if int(r.get("stall_event", 0)) > 0) * 2.5, 2) if krole == "comm" else 0.0
        events.append({"name": "Fabric Bandwidth (GB/s)", "cat": "counter", "ph": "C", "pid": counter_pid, "ts": round(min(total_us_all, t_mid), 4), "args": {"GB_per_s": bw_gbps}})
        events.append({"name": "Fabric VC Queue Depth", "cat": "counter", "ph": "C", "pid": counter_pid, "ts": round(min(total_us_all, t_mid), 4), "args": {"queued_msgs": q_depth}})
        events.append({"name": "L2/MALL Hit Rate (%)", "cat": "counter", "ph": "C", "pid": counter_pid, "ts": round(min(total_us_all, t_mid), 4), "args": {"hit_pct": hit_r}})

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ns"}, f, indent=1)
    return out_path


def resolve_lockstep_layer_plan(
    layers_spec: str = "representative",
    *,
    num_layers: int = 61,
    dense_layers: Optional[int] = None,
    moe_layers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Resolve a user layer selection spec into an ordered list of `{index, kind}` layer entries.

    Supports:
      - `representative` (default): 1 representative layer per distinct layer type present in the model
        (e.g., `[L0 dense, L3 moe]` for DeepSeek-R1 3 Dense + 58 MoE; `[L0 dense]` for Llama-3.3 80 Dense).
      - `all`: all `0 .. num_layers - 1` layers continuously in lockstep.
      - `dense`: all dense layers (falls back to `[0]` if model has no dense layers).
      - `moe`: all MoE layers (falls back to `[0]` if model has no MoE layers).
      - Explicit comma-separated indices / inclusive ranges such as `0,3`, `0-2,3,60`.
    """
    total = max(1, int(num_layers or 1))
    if dense_layers is None and moe_layers is None:
        d_cnt = 0
        m_cnt = total
    else:
        d_cnt = max(0, min(total, int(dense_layers or 0)))
        if moe_layers is None:
            m_cnt = max(0, total - d_cnt)
        else:
            m_cnt = max(0, min(total - d_cnt, int(moe_layers or 0)))
            if d_cnt + m_cnt < total:
                d_cnt = total - m_cnt

    def _kind_for(idx: int) -> str:
        return "dense" if idx < d_cnt else "moe"

    raw = str(layers_spec or "representative").strip().lower()
    indices: List[int] = []

    if raw in ("", "representative", "rep", "auto"):
        if d_cnt > 0:
            indices.append(0)
        if m_cnt > 0:
            indices.append(d_cnt)
        if not indices:
            indices.append(0)
    elif raw == "all":
        indices = list(range(total))
    elif raw == "dense":
        indices = list(range(d_cnt)) if d_cnt > 0 else [0]
    elif raw == "moe":
        indices = list(range(d_cnt, d_cnt + m_cnt)) if m_cnt > 0 else [0]
    else:
        seen = set()
        for tok in raw.replace(";", ",").split(","):
            part = tok.strip()
            if not part:
                continue
            if part.startswith("l"):
                part = part[1:]
            if "-" in part:
                pieces = part.split("-", 1)
                try:
                    a = int(pieces[0].strip().lstrip("l"))
                    b = int(pieces[1].strip().lstrip("l"))
                except ValueError:
                    continue
                lo, hi = (a, b) if a <= b else (b, a)
                for i in range(max(0, lo), min(total - 1, hi) + 1):
                    if i not in seen:
                        seen.add(i)
                        indices.append(i)
            else:
                try:
                    i = int(part)
                except ValueError:
                    continue
                if 0 <= i < total and i not in seen:
                    seen.add(i)
                    indices.append(i)
        if not indices:
            if d_cnt > 0:
                indices.append(0)
            if m_cnt > 0:
                indices.append(d_cnt)
            if not indices:
                indices.append(0)

    return [{"index": idx, "kind": _kind_for(idx)} for idx in indices]


def _scale_compute_ctas_proportional(
    raw_ctas: Sequence[int],
    cap: int,
) -> Tuple[List[int], float]:
    """Scale per-rank compute CTAs uniformly so max(rank) <= cap while preserving skew ratio."""
    raw = [max(1, int(v)) for v in raw_ctas]
    if not raw:
        return [], 1.0
    mx = max(raw)
    eff_cap = int(cap or 0)
    if eff_cap <= 0 or mx <= eff_cap:
        return raw, 1.0
    cta_scale = float(mx) / float(eff_cap)
    sim = [max(1, int(round(float(v) / cta_scale))) for v in raw]
    return sim, cta_scale


def _classify_op_step_category(op_type: str, name: str, role: str) -> str:
    """Map a lockstep kernel to canonical step breakdown bucket."""
    r = str(role or "").lower()
    if r == "comm":
        return "comm"
    ot = str(op_type or "").lower()
    nm = str(name or "").lower()
    if "lm_head" in nm:
        return "lm_head"
    if "sample" in nm or "sampler" in nm:
        return "sample"
    if ot in ("mla_attn", "mla_absorb") or any(t in nm for t in ("mla_core", "mla_attn", "mla_kv_b", "fmha", "flash_attn", "paged_attn")):
        return "attn"
    if ot in ("glue", "norm", "rope", "topk", "quant", "act") or any(
        t in nm for t in ("_quant", "fp8_quant", "rmsnorm", "rotary_emb", "swiglu", "silu")
    ):
        return "glue"
    if ot in ("fmoe", "fmoe_s2") or any(t in nm for t in ("fmoe", "moe_grouped", "dense_gate_up", "dense_down", "shared_expert", "ffn")):
        return "ffn"
    if ot in ("gemm", "bmm") or any(t in nm for t in ("_proj", "qkv_gemm", "router_gemm", "eh_proj")):
        return "proj"
    return "glue"


def _resolve_image_op_geometry(
    op: Dict[str, Any],
    *,
    co_path: str,
    batch_tokens: int,
    hidden_dim: int,
    top_k: int,
    kv_len: int,
    elem_b: int,
    waves_per_cta: int,
    full_grid: bool,
    fallback_loop_iters: int,
    phase: str = "decode",
) -> Tuple[int, int, float, int]:
    """Derive `(raw_ctas, sim_loop_iters, k_tile_scale, weight_bytes)` from image op params & `.co` unroll."""
    ot = str(op.get("op_type") or "glue").lower()
    nm = str(op.get("name") or "").lower()
    pr = op.get("params") if isinstance(op.get("params"), dict) else {}
    M = max(1, int(batch_tokens))
    wbpe = float(pr.get("weight_bpe") or elem_b or 1.0)
    bn = os.path.basename(co_path).lower() if co_path else ""

    # Inspect decoded primary-loop FLOPs when real `.co` is present to avoid unroll overcounting
    geom: Dict[str, Any] = {}
    if co_path and os.path.isfile(co_path):
        try:
            from .isa_extractor import inspect_co_primary_loop
            geom = inspect_co_primary_loop(co_path) or {}
        except Exception:
            geom = {}
    wg_flops_per_iter = float(max(1, int(waves_per_cta))) * float(geom.get("prim_mfma_flops_per_wave") or 0.0)

    tile_bm, tile_bn, tile_bk = 64, 128, (64 if ("a16w16" in bn or wbpe >= 2.0) else 128)
    split_k = 1
    m_triton = re.search(r"_m(\d+)_n(\d+)_k(\d+)", bn)
    if m_triton:
        tile_bm = max(16, int(m_triton.group(1)))
        tile_bn = max(32, int(m_triton.group(2)))
        tile_bk = max(32, int(m_triton.group(3)))
    else:
        m_tile = re.search(r"(?:^|_)(\d+)x(\d+)(?:_|\.|$)", bn)
        if m_tile:
            tile_bm, tile_bn = max(16, int(m_tile.group(1))), max(32, int(m_tile.group(2)))
        elif "subgu_256" in bn:
            tile_bm, tile_bn = 32, 256
    m_ks = re.search(r"_ks(\d+)(?:_|\.|$)", bn)
    if m_ks:
        split_k = max(1, int(m_ks.group(1)))

    prim_k_per_dst = float(geom.get("prim_k_per_dst") or 0.0)
    cfg_loops = max(1, int(geom.get("cfg_loops") or 1))
    std_k_cap = 8
    exh_k_cap = 256

    if ot in ("gemm", "bmm"):
        N = max(64, int(pr.get("N") or hidden_dim))
        K = max(64, int(pr.get("K") or hidden_dim))
        raw_ctas = max(2, int(math.ceil(M / float(tile_bm))) * int(math.ceil(N / float(tile_bn))) * split_k)
        wt_bytes = int(round(float(N) * float(K) * wbpe))
        if prim_k_per_dst > 0.0:
            # `prim_k_per_dst` is the wave-invariant K advance per primary loop iter from real `.co` MFMA density.
            # Multi-loop kernels (e.g., DeepGEMM kbuf) advance across their sequential loops per pass.
            k_per_iter = max(float(tile_bk), prim_k_per_dst * (min(2.0, float(cfg_loops)) if cfg_loops >= 2 else 1.0))
        else:
            k_per_iter = float(tile_bk)
        eff_iters = max(1.0, float(K) / max(32.0, k_per_iter * float(split_k)))
        if full_grid:
            sim_iters = max(1, min(exh_k_cap, int(round(eff_iters))))
            k_scale = max(1.0, eff_iters / float(sim_iters))
        else:
            sim_iters = max(1, min(std_k_cap, int(round(eff_iters))))
            k_scale = max(1.0, eff_iters / float(sim_iters))
        return raw_ctas, sim_iters, round(k_scale, 4), wt_bytes

    if ot in ("fmoe", "fmoe_s2"):
        exp_local = max(1, int(pr.get("experts_per_gpu") or 32))
        inter = max(256, int(pr.get("moe_inter_local") or 2048))
        H_op = max(256, int(pr.get("H") or hidden_dim))
        is_s2 = (ot == "fmoe_s2")
        N_dim = H_op if is_s2 else (2 * inter)
        K_dim = inter if is_s2 else H_op
        tok_exp_pairs = max(1, M * max(1, int(top_k)))
        # Expected active local experts via occupancy approximation across the EP group:
        # `EP = n_routed / exp_local` GPUs each dispatch `M * top_k` pairs across `n_routed` experts,
        # so by conservation this GPU's `exp_local` experts receive `tok_exp_pairs = M * top_k` local pairs.
        n_routed = max(exp_local, int(pr.get("n_routed") or 256))
        ep_factor = max(1.0, float(n_routed) / float(exp_local))
        p_miss = (1.0 - 1.0 / float(n_routed)) ** (float(tok_exp_pairs) * ep_factor)
        active_exp = max(1.0, float(exp_local) * (1.0 - p_miss))
        is_fused_gu = ("g1u1" in bn or "subgu" in bn) and (not is_s2)
        # 1-stage fused `g1u1` streams gate+up+down (`3 * inter * H`) per active expert inside one kernel
        wt_bytes = int(round(active_exp * float((3 * inter * H_op) if is_fused_gu else (N_dim * K_dim)) * wbpe))
        # Incoming local token-expert pairs on this GPU divide across `active_exp` local experts (no double EP divide)
        toks_per_active_exp = max(1.0, float(tok_exp_pairs) / max(1.0, active_exp))
        m_tiles_per_exp = max(1, int(math.ceil(toks_per_active_exp / float(tile_bm))))
        # Fused `g1u1` computes BOTH gate and up for `tile_bn` intermediate channels inside the same CTA (`inter / tile_bn`)
        n_tiles_per_exp = max(1, int(math.ceil(float(inter if is_fused_gu else N_dim) / float(tile_bn))))
        raw_ctas = max(
            2,
            int(math.ceil(active_exp)) * m_tiles_per_exp * n_tiles_per_exp,
        )
        if prim_k_per_dst > 0.0:
            # Fused gate+up (`g1u1`) computes 2x MFMA per K element (gate and up projections share K)
            k_per_iter = max(float(tile_bk), prim_k_per_dst / (2.0 if is_fused_gu else 1.0))
        else:
            k_per_iter = float(tile_bk)
        eff_iters = max(1.0, float(K_dim) / max(64.0, k_per_iter))
        if full_grid:
            sim_iters = max(1, min(exh_k_cap, int(round(eff_iters))))
            k_scale = max(1.0, eff_iters / float(sim_iters))
        else:
            sim_iters = max(1, min(std_k_cap, int(round(eff_iters))))
            k_scale = max(1.0, eff_iters / float(sim_iters))
        return raw_ctas, sim_iters, round(k_scale, 4), wt_bytes

    if ot in ("mla_attn", "mla_absorb"):
        heads = max(1, int(pr.get("heads_local") or 128))
        kv_lora = int(pr.get("kv_lora") or 512)
        qk_rope = int(pr.get("qk_rope") or 64)
        kv_bpe = float(pr.get("kv_bpe") or 1.03125)
        if ot == "mla_absorb":
            N_abs = heads * kv_lora
            K_abs = max(64, int(pr.get("qk_nope") or 128))
            raw_ctas = max(2, int(math.ceil(M / 64.0)) * int(math.ceil(N_abs / 128.0)))
            wt_bytes = int(round(float(N_abs) * float(K_abs) * wbpe))
            return raw_ctas, (2 if not full_grid else 4), 1.0, wt_bytes
        # Core MLA / FMHA attention:
        # - Decode: `q_seq_len` query tokens per sequence share the SAME CTA and SAME KV cache
        #   (e.g. MTP `mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co` packs 2 query tokens per sequence).
        # - Prefill (FlashMLA/FMHA): BLOCK_M=128 query tokens per CTA, causal 0.5*kv_len mean scan.
        # Respect explicit `phase` so Decode with MTP (`qseqlen2`, M>=256) is never misclassified as Prefill.
        _ph_attn = str(phase or "").strip().lower()
        is_prefill_attn = (_ph_attn == "prefill") or (
            _ph_attn == "" and M >= 256 and "qseqlen1" not in bn and "qseqlen2" not in bn and "decode" not in bn
        )
        m_qsl = re.search(r"qseqlen(\d+)", bn)
        q_seq_len = max(1, int(pr.get("q_seq_len") or (int(m_qsl.group(1)) if m_qsl else 1)))
        n_decode_seqs = max(1, int(math.ceil(float(M) / float(q_seq_len))))
        eff_kv_len = max(64.0, 0.5 * float(max(64, int(kv_len)))) if is_prefill_attn else float(max(64, int(kv_len)))
        if is_prefill_attn:
            # Prefill `M` is total prompt tokens (not concurrent decode sequences); avoid L^2 blow-up.
            kv_ws_bytes = int(round(float(max(M, max(64, int(kv_len)))) * float(kv_lora + qk_rope) * kv_bpe))
        else:
            kv_ws_bytes = int(round(float(n_decode_seqs) * float(max(64, int(kv_len))) * float(kv_lora + qk_rope) * kv_bpe))
        if is_prefill_attn:
            # Decompressed Prefill FMHA (`fwd_hd192x128_bf16_rtz.co`) is full MHA: 1 head × BLOCK_M=128 per CTA
            raw_ctas = max(2, int(math.ceil(float(M) / 128.0)) * heads)
        else:
            raw_ctas = max(2, n_decode_seqs * max(1, heads // 16))
        norm_outer_k_per_dst = float(geom.get("norm_outer_k_per_dst") or 0.0)
        eff_k_per_dst = max(prim_k_per_dst, norm_outer_k_per_dst)
        if is_prefill_attn:
            kv_per_iter = max(128.0, eff_k_per_dst) if eff_k_per_dst > 0.0 else 128.0
        else:
            kv_per_iter = max(64.0, eff_k_per_dst) if eff_k_per_dst > 0.0 else 128.0
        eff_kv_iters = max(1.0, eff_kv_len / kv_per_iter)
        if full_grid:
            sim_iters = max(1, min(exh_k_cap, int(round(eff_kv_iters))))
            k_scale = max(1.0, eff_kv_iters / float(sim_iters))
        else:
            sim_iters = max(1, min(std_k_cap, int(round(eff_kv_iters))))
            k_scale = max(1.0, eff_kv_iters / float(sim_iters))
        return raw_ctas, sim_iters, round(k_scale, 4), kv_ws_bytes

    # Glue / norm / rope / topk / sampler
    bpt = int(pr.get("bytes_per_tok") or (hidden_dim * elem_b * 2))
    io_bytes = max(65536, M * max(256, bpt))
    raw_ctas = max(2, int(math.ceil(io_bytes / float(64 * 1024))))
    if ot == "topk":
        raw_ctas = max(2, min(raw_ctas, max(2, M // 4)))
    elif "sample" in nm:
        raw_ctas = max(2, min(256, int(math.ceil(io_bytes / float(128 * 1024)))))
    return raw_ctas, 1, 1.0, io_bytes


def build_default_layer_kernels(
    *,
    num_gpus: int,
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    top_k: int = 8,
    dtype: str = "fp8",
    phase: str = "decode",
    skew_factor: float = 1.45,
    gpu_arch: str = "mi300x",
    co_dir: str = "",
    max_ctas_per_rank: int = 0,
    layer_plan: Optional[Sequence[Dict[str, Any]]] = None,
    comm_backend: str = "",
    comm_policy: Optional[Dict[str, Any]] = None,
    comm_hints: Optional[Dict[str, Any]] = None,
    comm_plan: Optional[Dict[str, Any]] = None,
    eplb_enabled: bool = False,
    num_routed_experts: int = 256,
    routing_matrix: Optional[List[List[float]]] = None,
    routing_trace_path: str = "",
    full_grid: bool = False,
    megamoe_fused: Any = "auto",
    quick_reduce_quant: str = "none",
    quick_reduce_threshold_bytes: int = 1048576,
    kv_len: int = 2048,
    kv_bytes_per_tok_per_layer: int = 594,
    include_tail: bool = False,
    include_mtp_draft: bool = False,
    mtp_layer_type: str = "moe",
    multistream_moe: bool = True,
    tail_num_seqs: int = 0,
) -> List[Dict[str, Any]]:
    """Build a realistic full Transformer (Dense / MoE) multi-layer kernel sequence for arbitrary N GPUs.

    Each Dense layer executes:
      0. `qkv_gemm` (compute, real GEMM `.co`)
      1. `attention` (compute, real MLA `.co`)
      2. `attn_allreduce` (comm, real AllReduce+RMSNorm `.co`, One-Shot <=512KB else Two-Stage)
      3. `dense_ffn_gemm` (compute, real GEMM `.co`, balanced across ranks)
      4. `ffn_allreduce` (comm, real AllReduce+RMSNorm `.co`)

    Each MoE layer executes:
      0. `qkv_gemm` (compute, real GEMM `.co`)
      1. `attention` (compute, real MLA `.co`)
      2. `attn_allreduce` (comm, real AllReduce+RMSNorm `.co`)
      3. `moe_grouped_gemm` (compute, real FMoE `.co`, with realistic per-rank expert routing skew)
      4. `moe_ep_combine_allreduce` (comm, real `.co`, catches real upstream MoE straggler arrival skew)

    Activation chain VAs continuously hand off across kernels and across consecutive layers so
    real cross-kernel and cross-layer L2/MALL residency is preserved inside `heterosim_cpu`.
    """
    R = max(2, int(num_gpus))
    elem_b = 1 if str(dtype).lower() in ("fp8", "fp4", "int8") else 2
    msg_bytes = max(LINE_BYTES * R, int(batch_tokens) * int(hidden_dim) * elem_b)
    qr_q = str(quick_reduce_quant or "none").lower().strip()
    qr_thresh = max(1, int(quick_reduce_threshold_bytes or 1048576))
    ar_raw_bytes = max(LINE_BYTES * R, int(batch_tokens) * int(hidden_dim) * 2)
    if qr_q in ("int4", "fp4", "int3") and ar_raw_bytes >= qr_thresh:
        comp_ratio = (4.0 / 16.0) if qr_q == "int3" else (5.0 / 16.0)
        ar_msg_bytes = max(16384, int(round(ar_raw_bytes * comp_ratio)))
    else:
        ar_msg_bytes = msg_bytes
    ar_pattern = "allreduce_1stage" if ar_msg_bytes <= 512 * 1024 else "allreduce_2stage"

    # Derive full-payload CTA counts per rank from problem geometry.
    # For compute kernels in non-full-grid mode, scale ALL ranks proportionally against
    # eff_compute_cap (default max(64, xcds*8) CTAs/rank) so MoE skew ratio is preserved
    # and L2/MALL working set + arrival skew are conserved without exploding to 10^5+ WGs.
    # Comm kernels are NOT capped here unless caller explicitly sets max_ctas_per_rank > 0;
    # they already use per-XCD representative CTAs + wire-conserving io_scale.
    _eff_xcds_calc = _arch_to_microarch_preset(gpu_arch)[2]
    eff_compute_cap = (
        0
        if full_grid
        else (int(max_ctas_per_rank) if int(max_ctas_per_rank) > 0 else max(64, int(_eff_xcds_calc) * 8))
    )

    def _clamp(v: int) -> int:
        v = max(1, int(v))
        return min(v, int(max_ctas_per_rank)) if int(max_ctas_per_rank) > 0 else v

    def _scale_comp(raw_ctas: Sequence[int]) -> Tuple[List[int], float, List[int]]:
        raw_list = [max(1, int(v)) for v in raw_ctas]
        sim_list, sc = _scale_compute_ctas_proportional(raw_list, eff_compute_cap)
        return sim_list, sc, raw_list

    raw_base_gemm_ctas = max(2, (batch_tokens * max(1, hidden_dim // 1024)) // max(1, R * 2))
    raw_dense_ffn_ctas = max(2, int(round(raw_base_gemm_ctas * 1.5)))
    raw_base_mla_ctas = max(2, (batch_tokens * 2) // max(1, R))
    base_gemm_ctas = _clamp(raw_base_gemm_ctas)
    dense_ffn_ctas = _clamp(raw_dense_ffn_ctas)
    base_mla_ctas = _clamp(raw_base_mla_ctas)
    base_comm_ctas = _clamp(max(2, int(math.ceil(msg_bytes / float(32 * 1024)))))

    # Resolve real per-rank MoE routing distribution & `R x R` peer traffic matrix.
    _rt = resolve_moe_routing_distribution(
        num_gpus=R,
        batch_tokens=batch_tokens,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        eplb_enabled=eplb_enabled,
        skew_factor=skew_factor,
        routing_matrix=routing_matrix,
        routing_trace_path=routing_trace_path,
    )
    raw_moe_ctas_by_rank: List[int] = [
        max(1, int(round(raw_base_gemm_ctas * float(_rt["per_rank_ratios"][r]))))
        for r in range(R)
    ]
    moe_ctas_by_rank, moe_cta_scale, _ = _scale_comp(raw_moe_ctas_by_rank)
    gemm_ctas_by_rank, gemm_cta_scale, raw_gemm_ctas_by_rank = _scale_comp([raw_base_gemm_ctas] * R)
    dense_ffn_ctas_by_rank, dense_ffn_cta_scale, raw_dense_ffn_ctas_by_rank = _scale_comp([raw_dense_ffn_ctas] * R)
    mla_ctas_by_rank, mla_cta_scale, raw_mla_ctas_by_rank = _scale_comp([raw_base_mla_ctas] * R)
    traffic_mat: List[List[float]] = list(_rt["src_dst_matrix"])
    _use_megamoe_fused = resolve_megamoe_fused_mode(gpu_arch, megamoe_fused, comm_backend)
    _k_info_hidden = compute_k_tile_sampling(
        hidden_dim,
        dtype,
        max_sim_iters=(256 if bool(full_grid) else DEFAULT_MAX_NESTED_LOOP_ITERS),
    )
    loop_iters = int(_k_info_hidden["sim_loop_iters"])
    _k_tile_scale_hidden = float(_k_info_hidden["k_tile_scale"])
    def _role_backend(role: str) -> str:
        if isinstance(comm_policy, dict):
            return str((comm_policy.get("role_backend") or {}).get(role, "") or "")
        return ""

    _hints = comm_hints if isinstance(comm_hints, dict) else {}
    _ar_hint = _hints.get("allreduce") if isinstance(_hints.get("allreduce"), dict) else None
    _comb_hint = _hints.get("moe_a2a_combine") if isinstance(_hints.get("moe_a2a_combine"), dict) else None
    if _comb_hint is None:
        _comb_hint = _hints.get("moe_a2a") if isinstance(_hints.get("moe_a2a"), dict) else None
    _disp_hint = _hints.get("moe_a2a_dispatch") if isinstance(_hints.get("moe_a2a_dispatch"), dict) else None
    _hint_moe_backend = str(_hints.get("moe_a2a_backend") or "").lower().strip()
    _ar_backend = _role_backend("allreduce")
    if not _ar_backend and comm_backend in ("rccl", "aiter_custom_ar", "aiter_quick_ar"):
        _ar_backend = comm_backend
    gemm_co, _ = resolve_real_co_for_role("gemm", gpu_arch, co_dir)
    mla_co, _ = resolve_real_co_for_role("mla", gpu_arch, co_dir)
    moe_co, _ = resolve_real_co_for_role("moe", gpu_arch, co_dir)

    # Comm sequence source: the L4 `execution_graph` plan when present (dispatch /
    # combine / allreduce exactly as the graph carries them), else the legacy
    # hard-coded template for direct callers without L4 graph context.
    _plan_obj = comm_plan if isinstance(comm_plan, dict) else None
    if _plan_obj is None and isinstance(_hints.get("layer_comm_plan"), dict):
        _plan_obj = _hints.get("layer_comm_plan")
    _plan_layers: Optional[Dict[str, Any]] = None
    if (
        isinstance(_plan_obj, dict)
        and _plan_obj.get("source") == "l4_execution_graph"
        and isinstance(_plan_obj.get("layers"), dict)
    ):
        _plan_layers = _plan_obj.get("layers")

    # Full layer op plan derived from an image-source execution graph
    # (`graph_structure=image_source_dag`): lockstep then executes every op in
    # image order instead of the legacy 3-stage compute template.
    _op_plan_obj = _hints.get("layer_op_plan") if isinstance(_hints.get("layer_op_plan"), dict) else None
    _op_plan_layers: Optional[Dict[str, Any]] = None
    if (
        isinstance(_op_plan_obj, dict)
        and _op_plan_obj.get("source") == "image_source_dag"
        and isinstance(_op_plan_obj.get("layers"), dict)
    ):
        _op_plan_layers = _op_plan_obj.get("layers")

    # Extraction-Time Kernel Lock table (single source of truth for op -> .co + symbol)
    _kernel_lock = _hints.get("kernel_lock")
    if _kernel_lock is None and _op_plan_layers is not None:
        # Standalone direct caller fallback: build a KernelLockTable once from the active image catalog
        try:
            from .kernel_lock import build_kernel_lock_table
            _kl_arch = "gfx950" if ("355" in gpu_arch.lower() or "350" in gpu_arch.lower() or "gfx950" in gpu_arch.lower()) else "gfx942"
            _kl_cat = _resolve_active_catalog_dir(_kl_arch)
            _kl_eg = {
                "dense_layer_ops": list(_op_plan_layers.get("dense") or []),
                "moe_layer_ops": list(_op_plan_layers.get("moe") or []),
                "prefill_dense_layer_ops": list(_op_plan_layers.get("prefill_dense") or []),
                "prefill_moe_layer_ops": list(_op_plan_layers.get("prefill_moe") or []),
            }
            _kernel_lock = build_kernel_lock_table(
                _kl_eg,
                catalog_dir=_kl_cat,
                gfx_arch=_kl_arch,
                allow_unlocked=True,
            )
        except Exception:
            _kernel_lock = None
    _comm_by_kind: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if isinstance(_plan_layers, dict):
        for _k, _ents in _plan_layers.items():
            _comm_by_kind[str(_k)] = {
                str(e.get("op_name")): e for e in (_ents or []) if isinstance(e, dict)
            }

    ar_co = ""
    comb_co = ""
    if _plan_layers is None:
        ar_co, _ = resolve_real_co_for_role(
            "allreduce", gpu_arch, co_dir, backend=_ar_backend, dtype=dtype,
            comm_policy=comm_policy, comm_hints=_ar_hint,
        )
        comb_co, _ = resolve_real_co_for_role(
            "combine", gpu_arch, co_dir, backend=_role_backend("moe_a2a") or comm_backend,
            dtype=dtype, comm_policy=comm_policy,
            comm_hints=_comb_hint if _comb_hint is not None else (
                {"backend": _hint_moe_backend} if _hint_moe_backend else None
            ),
        )

    plan = list(layer_plan) if layer_plan else [{"index": 0, "kind": "moe"}]
    multi_layer = len(plan) > 1
    specs: List[Dict[str, Any]] = []
    comm_stage = 0
    va_slot = 0

    def _slot_va(slot: int) -> int:
        # 32-slot x 64 MiB (2 GiB) activation ring inside ACT_CHAIN_BASE (8 GiB..16 GiB):
        # preserves exact producer->consumer L2/MALL handoff between consecutive kernels while
        # preventing cross-layer 1 MiB aliasing that falsely produced 100% cache hit rates.
        return ACT_CHAIN_BASE + ((slot % 32) * 0x04000000)

    def _next_va() -> Tuple[int, int]:
        nonlocal va_slot
        in_v, out_v = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        return in_v, out_v

    def _make_plan_comm_spec(
        entry: Dict[str, Any],
        prefix: str,
        l_idx: int,
        l_kind: str,
        in_v: int,
        out_v: int,
    ) -> Dict[str, Any]:
        """Build one comm kernel spec from an L4 execution_graph plan entry."""
        role = str(entry.get("role") or "").lower()
        stage = str(entry.get("stage") or "").lower()
        hint = dict(entry.get("hint") or {}) if isinstance(entry.get("hint"), dict) else {}
        if stage:
            hint.setdefault("stage", stage)
        role_for_backend = "allreduce" if role == "allreduce" else (
            "moe_a2a" if role == "moe_a2a" else role
        )
        # Priority: op-level L4 hint > frozen comm policy > scalar comm_backend.
        # Passing no explicit `backend` when a hint/policy exists lets
        # `resolve_comm_kernel_selection` keep hint priority intact.
        policy_backend = _role_backend(role_for_backend)
        backend = "" if (str(hint.get("backend") or "").strip() or policy_backend) else comm_backend
        role_hint = stage if (role == "moe_a2a" and stage) else (role or "allreduce")
        eff_dtype = str(hint.get("dtype") or dtype or "")
        op_nm_comm = str(entry.get("op_name") or "")
        co_path = ""
        co_symbol = ""
        co_source = ""
        if _kernel_lock is not None and hasattr(_kernel_lock, "lookup") and op_nm_comm:
            lk_c = _kernel_lock.lookup(op_nm_comm, phase=phase, m_tokens=batch_tokens)
            pk_c = lk_c.primary_kernel if lk_c is not None else None
            if pk_c is not None and pk_c.co_path and os.path.isfile(pk_c.co_path):
                co_path = pk_c.co_path
                co_symbol = str(pk_c.symbol or "")
                co_source = f"kernel_lock:{lk_c.resolution}/{pk_c.stage}"
        if not co_path:
            co_path, _co_name = resolve_real_co_for_role(
                role_hint, gpu_arch, co_dir, backend=backend, dtype=eff_dtype,
                comm_policy=comm_policy, comm_hints=hint or None,
            )
            co_source = "role_comm_fallback" if co_path else "synthetic_fallback"
        pattern = str(entry.get("pattern") or role or "allreduce").lower()
        if pattern == "allreduce":
            pattern = ar_pattern
        _geom = resolve_image_comm_launch_geometry(
            role=role_for_backend,
            stage=stage,
            backend=str(hint.get("backend") or policy_backend or comm_backend),
            num_gpus=R,
            batch_tokens=batch_tokens,
            hidden_dim=hidden_dim,
            top_k=top_k,
            dtype=eff_dtype,
            gpu_arch=gpu_arch,
            fallback_ctas=base_comm_ctas,
        )
        _ctas_val = _clamp(_geom["ctas"]) if int(max_ctas_per_rank) > 0 else max(1, int(_geom["ctas"]))
        _a2a_bpe = 1 if ("fp8" in eff_dtype.lower() or "fp4" in eff_dtype.lower()) else 2
        if role == "moe_a2a":
            _comb_bpe = 2 if stage == "combine" else _a2a_bpe
            _payload = max(
                LINE_BYTES * R,
                int(round(batch_tokens * max(1, int(top_k)) * ((R - 1.0) / float(R)) * hidden_dim * _comb_bpe)),
            )
        else:
            _payload = ar_msg_bytes
        spec = {
            "name": f"{prefix}{entry.get('op_name') or role_hint}",
            "role": "comm",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": co_path,
            "co_symbol": co_symbol,
            "co_source": co_source,
            "per_rank_ctas": [_ctas_val] * R,
            "waves_per_cta": int(_geom["waves"]),
            "launch_source": str(_geom["source"]),
            "routing_source": str(_rt["source"]),
            "full_grid": bool(full_grid),
            "loop_iters": 1,
            "comm_stage_id": comm_stage,
            "comm_pattern": pattern,
            "input_va_base": in_v,
            "output_va_base": out_v,
            "payload_bytes_per_rank": _payload,
            "use_write_through_sync": True,
            "comm_plan_source": "l4_execution_graph",
            "comm_role": role,
            "comm_stage": stage,
            "l4_op_name": str(entry.get("op_name") or ""),
            "l4_anchor": str(entry.get("anchor") or ""),
        }
        if role == "moe_a2a":
            spec["peer_traffic_matrix"] = traffic_mat
        return spec

    def _make_image_op_specs(
        op: Dict[str, Any],
        prefix: str,
        l_idx: int,
        l_kind: str,
        in_v: int,
        out_v: int,
        m_tokens_override: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Build ordered kernel spec(s) from an image-graph op strictly via KernelLockTable."""
        name = str(op.get("name") or "op")
        ot = str(op.get("op_type") or "glue").lower()
        co_role = str(op.get("co_role") or "")
        pr = op.get("params") if isinstance(op.get("params"), dict) else {}
        prec = str(pr.get("precision") or dtype or "fp8")
        eff_m_tokens = max(1, int(m_tokens_override)) if m_tokens_override is not None else max(1, int(batch_tokens))
        eff_msg_bytes = max(LINE_BYTES * R, eff_m_tokens * int(hidden_dim) * elem_b)

        lk_ent = (
            _kernel_lock.lookup(name, phase=phase, m_tokens=eff_m_tokens)
            if (_kernel_lock is not None and hasattr(_kernel_lock, "lookup"))
            else None
        )
        if lk_ent is not None:
            if lk_ent.is_composite_layer:
                return []
            if (lk_ent.dispatch or {}).get("fused_into_1stage"):
                # At high M where AITER get_2stage_cfgs picks 1-stage fused MoE, stage2 is already fused into stage1
                return []

        locked_steps = list(lk_ent.kernels) if (lk_ent is not None and lk_ent.kernels) else []
        if not locked_steps:
            # Explicit unlocked placeholder (only reachable under --allow-unlocked or no-catalog dev mode)
            locked_steps = [None]

        out_specs: List[Dict[str, Any]] = []
        multi_step = len(locked_steps) > 1
        for step in locked_steps:
            if step is not None:
                step_stage = str(step.stage or "main")
                co_path = str(step.co_path or "")
                co_symbol = str(step.symbol or "")
                co_source = f"kernel_lock:{lk_ent.resolution}/{step_stage}"
                spec_name = f"{prefix}{name}__{step_stage}" if (multi_step and step_stage != "main") else f"{prefix}{name}"
            else:
                step_stage = "main"
                co_path = ""
                co_symbol = ""
                co_source = "synthetic_fallback_unlocked"
                spec_name = f"{prefix}{name}"

            is_aux_stage = multi_step and step_stage in ("metadata", "reduce")
            op_k_tile_scale: Optional[float] = None
            op_wt_bytes = eff_msg_bytes
            if is_aux_stage:
                raw_glue = max(2, int(math.ceil(eff_msg_bytes / float(32 * 1024))))
                ctas, c_scale, full_ctas = _scale_comp([raw_glue] * R)
                l_iter = 1
                w_cta = 1
                payload = eff_msg_bytes
            else:
                w_cta = 2 if ot in ("fmoe", "fmoe_s2", "mla_attn", "mla_absorb", "gemm", "bmm") else 1
                raw_base_op, l_iter_op, k_sc_op, wt_b_op = _resolve_image_op_geometry(
                    op,
                    co_path=co_path,
                    batch_tokens=eff_m_tokens,
                    hidden_dim=hidden_dim,
                    top_k=top_k,
                    kv_len=kv_len,
                    elem_b=elem_b,
                    waves_per_cta=w_cta,
                    full_grid=bool(full_grid),
                    fallback_loop_iters=loop_iters,
                    phase=phase,
                )
                op_wt_bytes = wt_b_op
                op_k_tile_scale = k_sc_op
                if ot in ("fmoe", "fmoe_s2"):
                    raw_per_r = [
                        max(1, int(round(raw_base_op * float(_rt["per_rank_ratios"][r]))))
                        for r in range(R)
                    ]
                    ctas, c_scale, full_ctas = _scale_comp(raw_per_r)
                    l_iter = l_iter_op
                    payload = max(eff_msg_bytes * max(1, int(top_k)), wt_b_op)
                elif ot in ("mla_attn", "mla_absorb"):
                    ctas, c_scale, full_ctas = _scale_comp([raw_base_op] * R)
                    l_iter = l_iter_op
                    payload = max(eff_msg_bytes, wt_b_op)
                elif ot in ("gemm", "bmm"):
                    ctas, c_scale, full_ctas = _scale_comp([raw_base_op] * R)
                    l_iter = l_iter_op
                    payload = max(eff_msg_bytes, wt_b_op)
                else:
                    ctas, c_scale, full_ctas = _scale_comp([raw_base_op] * R)
                    l_iter = 1
                    payload = max(eff_msg_bytes, wt_b_op)
            out_specs.append({
                "name": spec_name,
                "role": "compute",
                "layer_idx": l_idx,
                "layer_kind": l_kind,
                "batch_tokens": eff_m_tokens,
                "co_path": co_path,
                "co_symbol": co_symbol,
                "co_source": co_source,
                "co_role": co_role,
                "op_type": ot,
                "op_category": _classify_op_step_category(ot, name, "compute"),
                "kernel_stage": step_stage,
                "per_rank_ctas": ctas,
                "full_per_rank_ctas": full_ctas,
                "cta_scale": round(c_scale, 4),
                "waves_per_cta": w_cta,
                "loop_iters": l_iter,
                **({"k_tile_scale": op_k_tile_scale} if op_k_tile_scale is not None else {}),
                "input_va_base": in_v,
                "output_va_base": out_v,
                "payload_bytes_per_rank": payload,
                "weight_bytes_per_rank": op_wt_bytes,
                "graph_plan_source": "image_source_dag",
                "l4_op_name": name,
                "image_source": dict(op.get("image_source") or {}),
            })
        return out_specs

    pending_join_events: List[str] = []

    def _attach_pending_join(sp_list: List[Dict[str, Any]]) -> None:
        nonlocal pending_join_events
        if pending_join_events and sp_list:
            existing = list(sp_list[0].get("wait_events") or [])
            for ev in pending_join_events:
                if ev not in existing:
                    existing.append(ev)
            sp_list[0]["wait_events"] = existing
            sp_list[0].setdefault("stream", "main")
            pending_join_events = []

    for layer_entry in plan:
        l_idx = int(layer_entry.get("index", 0))
        l_kind = str(layer_entry.get("kind", "moe")).lower()
        prefix = f"L{l_idx}_" if multi_layer else ""

        if _op_plan_layers is not None:
            # Image-source full op sequence: emit every op of this layer kind in image order.
            # Prefill runs use the image's own prefill attention path when present.
            _pk = (
                f"prefill_{l_kind}"
                if str(phase).lower() == "prefill" and _op_plan_layers.get(f"prefill_{l_kind}")
                else l_kind
            )
            kind_ops = _op_plan_layers.get(_pk) or []
            if not isinstance(kind_ops, list):
                kind_ops = []
            comm_lookup = _comm_by_kind.get(l_kind) or {}

            # Detect whether this MoE layer qualifies for true multi-stream concurrency
            # (Shared Expert on `alt_shared` overlapping MoRI EP dispatch/combine on `comm` + routed MoE on `main`)
            has_shared = any("shared_expert" in str(_o.get("name") or "").lower() for _o in kind_ops if isinstance(_o, dict))
            has_ep_comm = any(str(_o.get("op_type") or "").lower().startswith("comm_ep_") for _o in kind_ops if isinstance(_o, dict))
            use_ms_layer = bool(multistream_moe and l_kind == "moe" and has_shared and has_ep_comm)

            # Identify the contiguous shared-expert sub-block (including its adjacent quant/act ops
            # such as `gate_up_proj_fp8_quant` / `down_proj_fp8_quant` between shared_expert ops)
            shared_indices: set = set()
            if use_ms_layer:
                for _i, _o in enumerate(kind_ops):
                    if not isinstance(_o, dict):
                        continue
                    _nl = str(_o.get("name") or "").lower()
                    if "shared_expert" in _nl:
                        shared_indices.add(_i)
                if shared_indices:
                    _lo_sh, _hi_sh = min(shared_indices), max(shared_indices)
                    for _i in range(_lo_sh, _hi_sh + 1):
                        _o = kind_ops[_i]
                        if isinstance(_o, dict) and not str(_o.get("op_type") or "").lower().startswith("comm_"):
                            shared_indices.add(_i)
                    # Include immediately preceding fp8_quant feeding shared_expert_gate_up
                    if _lo_sh > 0 and isinstance(kind_ops[_lo_sh - 1], dict):
                        _prev_nl = str(kind_ops[_lo_sh - 1].get("name") or "").lower()
                        if "gate_up" in _prev_nl and "quant" in _prev_nl:
                            shared_indices.add(_lo_sh - 1)

            layer_specs: List[Dict[str, Any]] = []
            ev_pre_moe = f"ev_L{l_idx}_pre_moe"
            ev_route_rdy = f"ev_L{l_idx}_route_ready"
            ev_disp_done = f"ev_L{l_idx}_disp_done"
            ev_fmoe_done = f"ev_L{l_idx}_fmoe_done"
            ev_comm_done = f"ev_L{l_idx}_comm_done"
            ev_shared_done = f"ev_L{l_idx}_shared_done"
            first_shared_seen = False
            last_shared_spec: Optional[Dict[str, Any]] = None
            last_pre_moe_spec: Optional[Dict[str, Any]] = None
            last_route_spec: Optional[Dict[str, Any]] = None
            last_fmoe_spec: Optional[Dict[str, Any]] = None
            after_combine = False
            in_moe_section = False
            joined_in_layer = False

            for _idx_op, _op in enumerate(kind_ops):
                if not isinstance(_op, dict):
                    continue
                in_v, out_v = _next_va()
                _nm_l = str(_op.get("name") or "").lower()
                _ot = str(_op.get("op_type") or "").lower()
                if _ot.startswith("comm_"):
                    ce = comm_lookup.get(str(_op.get("name"))) or {}
                    if not ce:
                        continue
                    sp_c = _make_plan_comm_spec(ce, prefix, l_idx, l_kind, in_v, out_v)
                    sp_c["op_category"] = "comm"
                    if use_ms_layer:
                        sp_c["stream"] = "comm"
                        if "dispatch" in _ot or "dispatch" in _nm_l:
                            if last_route_spec is not None:
                                last_route_spec.setdefault("record_events", []).append(ev_route_rdy)
                                sp_c.setdefault("wait_events", []).append(ev_route_rdy)
                            elif last_pre_moe_spec is not None:
                                sp_c.setdefault("wait_events", []).append(ev_pre_moe)
                            sp_c.setdefault("record_events", []).append(ev_disp_done)
                        elif "combine" in _ot or "combine" in _nm_l:
                            if last_fmoe_spec is not None:
                                last_fmoe_spec.setdefault("record_events", []).append(ev_fmoe_done)
                                sp_c.setdefault("wait_events", []).append(ev_fmoe_done)
                            sp_c.setdefault("record_events", []).append(ev_comm_done)
                            after_combine = True
                    elif multistream_moe:
                        sp_c["stream"] = "main"
                    layer_specs.append(sp_c)
                    comm_stage += 1
                else:
                    built = _make_image_op_specs(_op, prefix, l_idx, l_kind, in_v, out_v)
                    if not built:
                        continue
                    if use_ms_layer:
                        if _idx_op in shared_indices:
                            for bs in built:
                                bs["stream"] = "alt_shared"
                            if not first_shared_seen:
                                built[0].setdefault("wait_events", []).append(ev_pre_moe)
                                first_shared_seen = True
                            last_shared_spec = built[-1]
                        elif after_combine:
                            # Post-combine residual add joins BOTH `alt_shared` and `comm` on `main`
                            for bs in built:
                                bs["stream"] = "main"
                            if not joined_in_layer:
                                join_evs = [ev_comm_done]
                                if last_shared_spec is not None:
                                    join_evs.insert(0, ev_shared_done)
                                built[0].setdefault("wait_events", []).extend(join_evs)
                                joined_in_layer = True
                        elif _ot in ("fmoe", "fmoe_s2"):
                            for bs in built:
                                bs["stream"] = "main"
                            if last_fmoe_spec is None:
                                built[0].setdefault("wait_events", []).append(ev_disp_done)
                            last_fmoe_spec = built[-1]
                        elif any(k in _nm_l for k in ("router", "topk", "moe_align", "moe_layout", "experts_fp8_quant")):
                            in_moe_section = True
                            for bs in built:
                                bs["stream"] = "main"
                            last_route_spec = built[-1]
                        else:
                            for bs in built:
                                bs["stream"] = "main"
                            if not in_moe_section:
                                last_pre_moe_spec = built[-1]
                    elif multistream_moe:
                        # Keep non-MoE layers (Dense) on `main` stream so L0 executes strictly before L3
                        for bs in built:
                            bs["stream"] = "main"
                    layer_specs.extend(built)

            # Attach any pending join events from PREVIOUS layers to THIS layer's first op FIRST
            _attach_pending_join(layer_specs)
            if use_ms_layer:
                if last_pre_moe_spec is not None:
                    last_pre_moe_spec.setdefault("record_events", []).append(ev_pre_moe)
                if last_shared_spec is not None:
                    last_shared_spec.setdefault("record_events", []).append(ev_shared_done)
                if not joined_in_layer:
                    if last_shared_spec is not None:
                        pending_join_events.append(ev_shared_done)
                    pending_join_events.append(ev_comm_done)
            specs.extend(layer_specs)
            continue

        in0, out0 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        specs.append({
            "name": f"{prefix}mla_qkv_gemm",
            "role": "compute",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": gemm_co,
            "per_rank_ctas": list(gemm_ctas_by_rank),
            "full_per_rank_ctas": list(raw_gemm_ctas_by_rank),
            "cta_scale": round(gemm_cta_scale, 4),
            "waves_per_cta": 2,
            "loop_iters": loop_iters,
            "input_va_base": in0,
            "output_va_base": out0,
            "payload_bytes_per_rank": msg_bytes,
        })

        in1, out1 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        specs.append({
            "name": f"{prefix}mla_attention",
            "role": "compute",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": mla_co,
            "per_rank_ctas": list(mla_ctas_by_rank),
            "full_per_rank_ctas": list(raw_mla_ctas_by_rank),
            "cta_scale": round(mla_cta_scale, 4),
            "waves_per_cta": 2,
            "loop_iters": loop_iters,
            "input_va_base": in1,
            "output_va_base": out1,
            "payload_bytes_per_rank": msg_bytes,
        })

        if _plan_layers is not None:
            # L4 execution_graph-driven comm sequence for this layer kind.
            kind_comm = _plan_layers.get(l_kind) or []
            if not isinstance(kind_comm, list):
                kind_comm = []
            pre_entries = [
                e for e in kind_comm
                if isinstance(e, dict) and str(e.get("anchor") or "after_ffn") != "after_ffn"
            ]
            post_entries = [
                e for e in kind_comm
                if isinstance(e, dict) and str(e.get("anchor") or "after_ffn") == "after_ffn"
            ]
            for _entry in pre_entries:
                in_v, out_v = _next_va()
                specs.append(_make_plan_comm_spec(_entry, prefix, l_idx, l_kind, in_v, out_v))
                comm_stage += 1

            in3, out3 = _next_va()
            if l_kind == "dense":
                specs.append({
                    "name": f"{prefix}dense_ffn_gemm",
                    "role": "compute",
                    "layer_idx": l_idx,
                    "layer_kind": "dense",
                    "co_path": gemm_co,
                    "per_rank_ctas": list(dense_ffn_ctas_by_rank),
                    "full_per_rank_ctas": list(raw_dense_ffn_ctas_by_rank),
                    "cta_scale": round(dense_ffn_cta_scale, 4),
                    "waves_per_cta": 2,
                    "loop_iters": loop_iters,
                    "input_va_base": in3,
                    "output_va_base": out3,
                    "payload_bytes_per_rank": msg_bytes * 2,
                })
            else:
                specs.append({
                    "name": f"{prefix}moe_grouped_gemm",
                    "role": "compute",
                    "layer_idx": l_idx,
                    "layer_kind": "moe",
                    "co_path": moe_co,
                    "per_rank_ctas": list(moe_ctas_by_rank),
                    "full_per_rank_ctas": list(raw_moe_ctas_by_rank),
                    "cta_scale": round(moe_cta_scale, 4),
                    "waves_per_cta": 2,
                    "loop_iters": loop_iters,
                    "input_va_base": in3,
                    "output_va_base": out3,
                    "payload_bytes_per_rank": msg_bytes * max(1, int(top_k)),
                })

            for _entry in post_entries:
                in_v, out_v = _next_va()
                specs.append(_make_plan_comm_spec(_entry, prefix, l_idx, l_kind, in_v, out_v))
                comm_stage += 1
            continue

        in2, out2 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        specs.append({
            "name": f"{prefix}attn_{ar_pattern}",
            "role": "comm",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": ar_co,
            "per_rank_ctas": [base_comm_ctas] * R,
            "waves_per_cta": 2,
            "loop_iters": 1,
            "comm_stage_id": comm_stage,
            "comm_pattern": ar_pattern,
            "input_va_base": in2,
            "output_va_base": out2,
            "payload_bytes_per_rank": ar_msg_bytes,
            "use_write_through_sync": True,
        })
        comm_stage += 1

        in3, out3 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        if l_kind == "dense":
            specs.append({
                "name": f"{prefix}dense_ffn_gemm",
                "role": "compute",
                "layer_idx": l_idx,
                "layer_kind": "dense",
                "co_path": gemm_co,
                "per_rank_ctas": list(dense_ffn_ctas_by_rank),
                "full_per_rank_ctas": list(raw_dense_ffn_ctas_by_rank),
                "cta_scale": round(dense_ffn_cta_scale, 4),
                "waves_per_cta": 2,
                "loop_iters": loop_iters,
                "input_va_base": in3,
                "output_va_base": out3,
                "payload_bytes_per_rank": msg_bytes * 2,
            })
            in4, out4 = _slot_va(va_slot), _slot_va(va_slot + 1)
            va_slot += 1
            specs.append({
                "name": f"{prefix}dense_ffn_{ar_pattern}",
                "role": "comm",
                "layer_idx": l_idx,
                "layer_kind": "dense",
                "co_path": ar_co,
                "per_rank_ctas": [base_comm_ctas] * R,
                "waves_per_cta": 2,
                "loop_iters": 1,
                "comm_stage_id": comm_stage,
                "comm_pattern": ar_pattern,
                "input_va_base": in4,
                "output_va_base": out4,
                "payload_bytes_per_rank": ar_msg_bytes,
                "use_write_through_sync": True,
            })
            comm_stage += 1
        else:
            if _use_megamoe_fused:
                specs.append({
                    "name": f"{prefix}megamoe_v2_fused_stage1",
                    "role": "megamoe_fused",
                    "megamoe_stage": "stage1",
                    "megamoe_fused": True,
                    "layer_idx": l_idx,
                    "layer_kind": "moe",
                    "co_path": moe_co,
                    "per_rank_ctas": moe_ctas_by_rank,
                    "waves_per_cta": 2,
                    "loop_iters": loop_iters,
                    "k_tile_scale": _k_tile_scale_hidden,
                    "comm_stage_id": comm_stage,
                    "input_va_base": in3,
                    "output_va_base": out3,
                    "payload_bytes_per_rank": msg_bytes * max(1, int(top_k)),
                    "peer_traffic_matrix": traffic_mat,
                    "full_grid": bool(full_grid),
                })
                comm_stage += 1
                in4, out4 = _slot_va(va_slot), _slot_va(va_slot + 1)
                va_slot += 1
                specs.append({
                    "name": f"{prefix}megamoe_v2_fused_stage2",
                    "role": "megamoe_fused",
                    "megamoe_stage": "stage2",
                    "megamoe_fused": True,
                    "layer_idx": l_idx,
                    "layer_kind": "moe",
                    "co_path": comb_co or moe_co,
                    "per_rank_ctas": moe_ctas_by_rank,
                    "waves_per_cta": 2,
                    "loop_iters": loop_iters,
                    "k_tile_scale": compute_k_tile_sampling(2048, dtype)["k_tile_scale"],
                    "comm_stage_id": comm_stage,
                    "input_va_base": in4,
                    "output_va_base": out4,
                    "payload_bytes_per_rank": msg_bytes * max(1, int(top_k)),
                    "peer_traffic_matrix": traffic_mat,
                    "full_grid": bool(full_grid),
                })
                comm_stage += 1
                continue
            specs.append({
                "name": f"{prefix}moe_grouped_gemm",
                "role": "compute",
                "layer_idx": l_idx,
                "layer_kind": "moe",
                "co_path": moe_co,
                "per_rank_ctas": list(moe_ctas_by_rank),
                "full_per_rank_ctas": list(raw_moe_ctas_by_rank),
                "cta_scale": round(moe_cta_scale, 4),
                "waves_per_cta": 2,
                "loop_iters": loop_iters,
                "k_tile_scale": _k_tile_scale_hidden,
                "input_va_base": in3,
                "output_va_base": out3,
                "payload_bytes_per_rank": msg_bytes * max(1, int(top_k)),
            })
            in4, out4 = _slot_va(va_slot), _slot_va(va_slot + 1)
            va_slot += 1
            specs.append({
                "name": f"{prefix}moe_ep_combine_allreduce",
                "role": "comm",
                "layer_idx": l_idx,
                "layer_kind": "moe",
                "co_path": comb_co,
                "per_rank_ctas": [base_comm_ctas] * R,
                "waves_per_cta": 2,
                "loop_iters": 1,
                "comm_stage_id": comm_stage,
                "comm_pattern": ar_pattern,
                "input_va_base": in4,
                "output_va_base": out4,
                "payload_bytes_per_rank": msg_bytes,
                "use_write_through_sync": True,
                "peer_traffic_matrix": traffic_mat,
            })
            comm_stage += 1

    # Optional Tail (`lm_head_proj` + `sampler_verify`) and MTP Draft stages inside the same continuous lockstep.
    # In real SGLang/vLLM Prefill, `lm_head_proj` and `sampler_verify` only project the last token of each
    # sequence (`tail_num_seqs`, default 1) rather than all prompt tokens (`batch_tokens`).
    if include_tail:
        tail_idx = max((int(e.get("index", 0)) for e in plan), default=0) + 1
        if str(phase or "decode").lower() == "prefill":
            tail_tokens = (
                max(1, min(int(batch_tokens), int(tail_num_seqs)))
                if int(tail_num_seqs or 0) > 0
                else 1
            )
        else:
            tail_tokens = max(1, int(batch_tokens))
        tail_msg_bytes = max(LINE_BYTES * R, tail_tokens * int(hidden_dim) * elem_b)
        tail_specs: List[Dict[str, Any]] = []
        if _op_plan_layers is not None and _op_plan_layers.get("tail"):
            for _top in (_op_plan_layers.get("tail") or []):
                if not isinstance(_top, dict):
                    continue
                in_v, out_v = _next_va()
                tail_specs.extend(
                    _make_image_op_specs(
                        _top,
                        "tail_",
                        tail_idx,
                        "tail",
                        in_v,
                        out_v,
                        m_tokens_override=tail_tokens,
                    )
                )
        else:
            in_lm, out_lm = _next_va()
            lm_op = {"name": "lm_head_proj", "op_type": "gemm", "params": {"N": 129280, "K": hidden_dim, "weight_bpe": 2.0}}
            raw_lm, l_it_lm, k_sc_lm, wt_lm = _resolve_image_op_geometry(
                lm_op, co_path=gemm_co, batch_tokens=tail_tokens, hidden_dim=hidden_dim,
                top_k=top_k, kv_len=kv_len, elem_b=2, waves_per_cta=2, full_grid=bool(full_grid),
                fallback_loop_iters=loop_iters, phase=phase,
            )
            lm_ctas, lm_csc, lm_full = _scale_comp([raw_lm] * R)
            tail_specs.append({
                "name": "tail_lm_head_proj",
                "role": "compute",
                "layer_idx": tail_idx,
                "layer_kind": "tail",
                "batch_tokens": tail_tokens,
                "op_type": "gemm",
                "op_category": "lm_head",
                "co_path": gemm_co,
                "per_rank_ctas": lm_ctas,
                "full_per_rank_ctas": lm_full,
                "cta_scale": round(lm_csc, 4),
                "waves_per_cta": 2,
                "loop_iters": l_it_lm,
                "k_tile_scale": k_sc_lm,
                "input_va_base": in_lm,
                "output_va_base": out_lm,
                "payload_bytes_per_rank": max(tail_msg_bytes, wt_lm),
                "weight_bytes_per_rank": wt_lm,
            })
            in_sm, out_sm = _next_va()
            sm_bytes = max(65536, tail_tokens * 129280 * 2)
            sm_ctas, sm_csc, sm_full = _scale_comp([max(2, min(256, sm_bytes // (128 * 1024)))] * R)
            tail_specs.append({
                "name": "tail_sampler_verify",
                "role": "compute",
                "layer_idx": tail_idx,
                "layer_kind": "tail",
                "batch_tokens": tail_tokens,
                "op_type": "glue",
                "op_category": "sample",
                "co_path": "",
                "per_rank_ctas": sm_ctas,
                "full_per_rank_ctas": sm_full,
                "cta_scale": round(sm_csc, 4),
                "waves_per_cta": 1,
                "loop_iters": 1,
                "input_va_base": in_sm,
                "output_va_base": out_sm,
                "payload_bytes_per_rank": sm_bytes,
                "weight_bytes_per_rank": sm_bytes,
            })
        for ts in tail_specs:
            ts.setdefault("stream", "main")
        _attach_pending_join(tail_specs)
        specs.extend(tail_specs)

    if include_mtp_draft:
        mtp_idx = max((int(s.get("layer_idx", 0)) for s in specs), default=0) + 1
        mtp_specs: List[Dict[str, Any]] = []
        mtp_src_kind = str(mtp_layer_type or "moe").lower()
        if _op_plan_layers is not None and _op_plan_layers.get("mtp"):
            for _mop in (_op_plan_layers.get("mtp") or []):
                if not isinstance(_mop, dict):
                    continue
                in_v, out_v = _next_va()
                mtp_specs.extend(_make_image_op_specs(_mop, "mtp_", mtp_idx, "mtp", in_v, out_v))
        elif _op_plan_layers is not None and _op_plan_layers.get(mtp_src_kind):
            # Clone 1 draft transformer layer + eh_proj
            in_eh, out_eh = _next_va()
            eh_op = {"name": "mtp_eh_proj", "op_type": "gemm", "params": {"N": hidden_dim, "K": 2 * hidden_dim, "weight_bpe": 2.0}}
            mtp_specs.extend(_make_image_op_specs(eh_op, "mtp_", mtp_idx, "mtp", in_eh, out_eh))
            comm_lookup_m = _comm_by_kind.get(mtp_src_kind) or {}
            for _mop in (_op_plan_layers.get(mtp_src_kind) or []):
                if not isinstance(_mop, dict):
                    continue
                in_v, out_v = _next_va()
                _ot = str(_mop.get("op_type") or "").lower()
                if _ot.startswith("comm_"):
                    ce = comm_lookup_m.get(str(_mop.get("name"))) or {}
                    if ce:
                        sp_mc = _make_plan_comm_spec(ce, "mtp_", mtp_idx, "mtp", in_v, out_v)
                        sp_mc["op_category"] = "comm"
                        mtp_specs.append(sp_mc)
                        comm_stage += 1
                else:
                    mtp_specs.extend(_make_image_op_specs(_mop, "mtp_", mtp_idx, "mtp", in_v, out_v))
        for ms in mtp_specs:
            ms.setdefault("stream", "main")
        _attach_pending_join(mtp_specs)
        specs.extend(mtp_specs)

    return specs


def _binding_check_summary(chk: Any) -> Optional[Dict[str, Any]]:
    """Compact, auditable binding-check summary for manifests and reports."""
    if not isinstance(chk, dict):
        return None
    contract = chk.get("contract") if isinstance(chk.get("contract"), dict) else {}
    sync_struct = chk.get("sync_structure") if isinstance(chk.get("sync_structure"), dict) else {}
    tp = chk.get("template_policy") if isinstance(chk.get("template_policy"), dict) else {}
    return {
        "schema": chk.get("schema"),
        "ok": bool(chk.get("ok", False)),
        "plan_id": chk.get("plan_id"),
        "whole_binary": bool(chk.get("whole_binary", False)),
        "dropped_branch_ops": int(chk.get("dropped_branch_ops", 0) or 0),
        "replaced_spin_cbrs": int(chk.get("replaced_spin_cbrs", 0) or 0),
        "unmatched_spin_cbrs": list(chk.get("unmatched_spin_cbrs") or []),
        "unmatched_spin_classifications": dict(
            chk.get("unmatched_spin_classifications")
            or sync_struct.get("unmatched_spin_classifications")
            or {}
        ),
        "transport_binding": chk.get("transport_binding"),
        "internode_co_mismatch": bool(chk.get("internode_co_mismatch", False)),
        "wait_binding_source": chk.get("wait_binding_source"),
        "peer_binding": chk.get("peer_binding"),
        "va_binding_source": chk.get("va_binding_source"),
        "sync_kind": sync_struct.get("kind"),
        "signal_anchor": chk.get("signal_anchor"),
        "normalized_loop_cbrs": int(chk.get("normalized_loop_cbrs", 0) or 0),
        "max_nested_loop_iters": chk.get("max_nested_loop_iters"),
        "uniformized_barrier_cbrs": list(chk.get("uniformized_barrier_cbrs") or []),
        "launch_geometry": chk.get("launch_geometry"),
        "template_policy": ({
            "schema": tp.get("schema"),
            "policy": tp.get("policy"),
            "mode": tp.get("mode"),
            "reason": tp.get("reason"),
            "payload_bytes_per_rank": tp.get("payload_bytes_per_rank"),
            "target_bytes": tp.get("target_bytes"),
            "real_peer_bytes": tp.get("real_peer_bytes"),
            "real_peer_ops": tp.get("real_peer_ops"),
            "real_dynamic_peer_bytes_per_rank": tp.get("real_dynamic_peer_bytes_per_rank"),
            "peer_scale_factor": tp.get("peer_scale_factor"),
            "scale_clamped_floor": bool(tp.get("scale_clamped_floor", False)),
            "real_signal_ops": tp.get("real_signal_ops"),
            "gap_bytes": tp.get("gap_bytes"),
            "gap_lines_total": tp.get("gap_lines_total"),
            "publish_inst_lines": tp.get("publish_inst_lines"),
            "publish_repeat": tp.get("publish_repeat"),
            "gather_inst_lines": tp.get("gather_inst_lines"),
            "gather_repeat": tp.get("gather_repeat"),
            "template_data_bytes_estimate": tp.get("template_data_bytes_estimate"),
            "template_signal_ops_per_lead": tp.get("template_signal_ops_per_lead"),
            "signal_gap_ops_per_lead": tp.get("signal_gap_ops_per_lead"),
            "signal_dedup": tp.get("signal_dedup"),
            "signal_placement": tp.get("signal_placement"),
            "real_bytes_basis": tp.get("real_bytes_basis"),
            "basis_mismatch": bool(tp.get("basis_mismatch", False)),
            "unit_note": tp.get("unit_note"),
        } if tp else None),
        "comm_ir": chk.get("comm_ir"),
        "contract_ok": bool(contract.get("ok", False)) if contract else None,
        "contract_violations": list(contract.get("violations") or []),
        "contract_checks": dict(contract.get("checks") or {}) if contract else {},
    }


def _template_payload_summary(kernel_summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate where publish/gather template data bytes and gaps landed, per comm kernel."""
    by_mode: Dict[str, int] = {}
    rows: List[Dict[str, Any]] = []
    tot_payload = tot_real = tot_gap = tot_inserted = 0
    any_basis_mismatch = False
    for ks in kernel_summaries:
        chk = ks.get("binding_check") if isinstance(ks.get("binding_check"), dict) else {}
        tp = chk.get("template_policy") if isinstance(chk.get("template_policy"), dict) else None
        if not tp:
            continue
        mode = str(tp.get("mode") or "")
        by_mode[mode] = by_mode.get(mode, 0) + 1
        tot_payload += int(tp.get("payload_bytes_per_rank") or 0)
        tot_real += int(tp.get("real_peer_bytes") or 0)
        tot_gap += int(tp.get("gap_bytes") or 0)
        tot_inserted += int(tp.get("template_data_bytes_estimate") or 0)
        if bool(tp.get("basis_mismatch", False)):
            any_basis_mismatch = True
        rows.append({
            "name": ks.get("name"),
            "co_source": ks.get("co_source"),
            "mode": mode,
            "reason": tp.get("reason"),
            "payload_bytes_per_rank": tp.get("payload_bytes_per_rank"),
            "real_peer_bytes": tp.get("real_peer_bytes"),
            "real_peer_ops": tp.get("real_peer_ops"),
            "real_dynamic_peer_bytes_per_rank": tp.get("real_dynamic_peer_bytes_per_rank"),
            "peer_scale_factor": tp.get("peer_scale_factor"),
            "gap_bytes": tp.get("gap_bytes"),
            "gap_lines_total": tp.get("gap_lines_total"),
            "template_data_bytes_estimate": tp.get("template_data_bytes_estimate"),
            "publish_inst_lines": tp.get("publish_inst_lines"),
            "publish_repeat": tp.get("publish_repeat"),
            "gather_inst_lines": tp.get("gather_inst_lines"),
            "gather_repeat": tp.get("gather_repeat"),
            "real_signal_ops": tp.get("real_signal_ops"),
            "signal_dedup": tp.get("signal_dedup"),
            "signal_placement": tp.get("signal_placement"),
        })
    return {
        "schema": "hsim.lockstep_template_payload_summary.v1",
        "comm_kernels_with_policy": len(rows),
        "by_mode": by_mode,
        "total_payload_bytes_per_rank": tot_payload,
        "total_real_peer_bytes_static_basis": tot_real,
        "total_gap_bytes": tot_gap,
        "total_template_data_bytes_estimate": tot_inserted,
        "basis_warning": (
            "real_peer_bytes uses comm_ir static decoded line-bytes (peer_bytes_per_wave); "
            "template_data_bytes_estimate uses inserted lines x weighted publish/gather instances x 128B. "
            "See per-entry unit_note in disclosures."
            if any_basis_mismatch
            else "unit-consistent parametric_real_co binding active (0 basis mismatch)"
        ),
        "per_kernel": rows,
    }


def _lockstep_execution_disclosures(
    kernel_summaries: Sequence[Dict[str, Any]],
    lifted_meta: Sequence[Dict[str, Any]],
    *,
    phase: str = "decode",
    gpu_arch: str = "mi300x",
    num_gpus: int = 0,
    skew_factor: float = 1.45,
    max_ctas_per_rank: int = 0,
    kv_len: int = 2048,
    lockstep_precision: str = "exhaustive",
) -> Dict[str, Any]:
    """Declare every L1/L2 bias, approximation and gap compensation of this lockstep run."""
    entries: List[Dict[str, Any]] = []
    seen_signal_bias = False
    seen_canonical_va = False
    seen_rocprof_overlay = False
    compute_names: List[str] = []
    for lm in lifted_meta:
        if not isinstance(lm, dict):
            continue
        role = str(lm.get("role") or "")
        if role != "comm":
            compute_names.append(str(lm.get("name") or "compute"))
            if lm.get("binding_mode") == "real_co_rocprofv3":
                seen_rocprof_overlay = True
            if int(lm.get("normalized_loop_cbrs") or 0) > 0:
                entries.append(execution_disclosure(
                    "L1", f"l1.nested_loop_budget_cap.{lm.get('name') or 'compute'}", "approximation",
                    f"同 header 多回边或深层嵌套 CBR(mode=loop) 已按累计上限 max_nested_loop_iters="
                    f"{lm.get('max_nested_loop_iters') or DEFAULT_MAX_NESTED_LOOP_ITERS} 归一，避免 k^d 指令指数膨胀",
                    affects=["inst_count", "latency"],
                    quantification={
                        "normalized_loop_cbrs": int(lm.get("normalized_loop_cbrs") or 0),
                        "max_nested_loop_iters": lm.get("max_nested_loop_iters") or DEFAULT_MAX_NESTED_LOOP_ITERS,
                    },
                    source="execution_binding.normalize_nested_loop_cbrs",
                ))
            continue
        name = str(lm.get("name") or "comm")
        chk = lm.get("binding_check") if isinstance(lm.get("binding_check"), dict) else {}
        tp = chk.get("template_policy") if isinstance(chk.get("template_policy"), dict) else (
            lm.get("template_policy") if isinstance(lm.get("template_policy"), dict) else {}
        )
        if tp:
            mode = str(tp.get("mode") or "")
            if mode == "parametric_real_co":
                _kind = "approximation"
                _detail = (
                    "真实 .co peer LD/ST 按同口径动态字节预算原地参数化缩放，"
                    "未插入外部 publish/gather 模板脚手架"
                )
            elif mode in ("real_only", "supplement"):
                _kind = "gap_compensation"
                _detail = "模板 publish/gather 数据面按 comm_ir peer 字节与 payload 的差额生成，未重复插入全量"
            elif str(tp.get("reason") or "") == "no_comm_ir_peer_facts":
                _kind = "fallback"
                _detail = "无可用 comm_ir peer 事实（或显式 legacy），模板 publish/gather 数据面按全量生成"
            else:
                _kind = "heuristic"
                _detail = "无可用 comm_ir peer 事实（或显式 legacy），模板 publish/gather 数据面按全量生成"
            entries.append(execution_disclosure(
                "L1", f"l1.template_scaffold.{name}",
                _kind,
                _detail,
                affects=["comm_traffic", "latency"],
                quantification={
                    "mode": mode,
                    "reason": tp.get("reason"),
                    "payload_bytes_per_rank": tp.get("payload_bytes_per_rank"),
                    "target_bytes": tp.get("target_bytes"),
                    "real_peer_bytes": tp.get("real_peer_bytes"),
                    "real_peer_ops": tp.get("real_peer_ops"),
                    "real_dynamic_peer_bytes_per_rank": tp.get("real_dynamic_peer_bytes_per_rank"),
                    "peer_scale_factor": tp.get("peer_scale_factor"),
                    "gap_bytes": tp.get("gap_bytes"),
                    "gap_lines_total": tp.get("gap_lines_total"),
                    "publish_inst_lines": tp.get("publish_inst_lines"),
                    "publish_repeat": tp.get("publish_repeat"),
                    "gather_inst_lines": tp.get("gather_inst_lines"),
                    "gather_repeat": tp.get("gather_repeat"),
                    "template_data_bytes_estimate": tp.get("template_data_bytes_estimate"),
                    "real_signal_ops": tp.get("real_signal_ops"),
                    "template_signal_ops_per_lead": tp.get("template_signal_ops_per_lead"),
                    "signal_dedup": tp.get("signal_dedup"),
                    "signal_placement": tp.get("signal_placement"),
                },
                source="lockstep_layer.lift_real_co_for_lockstep / execution_binding.resolve_template_payload_policy",
            ))
            if bool(tp.get("basis_mismatch")):
                entries.append(execution_disclosure(
                    "L1", f"l1.template_gap_basis_mismatch.{name}", "bias",
                    "差额比较的两侧口径不一致：real_peer_bytes 是 comm_ir 静态解码 peer 指令行数×128B 之和"
                    "（未乘 loop 次数、CTA 数或 wave 激活 lane 数），而 payload/gap 是单 rank 消息字节预算；"
                    "因此 gap_bytes 是预算配平代理量，不是严格的动态字节守恒",
                    affects=["comm_traffic", "latency", "gap_accuracy"],
                    quantification={
                        "real_peer_bytes": tp.get("real_peer_bytes"),
                        "real_bytes_basis": tp.get("real_bytes_basis"),
                        "payload_bytes_per_rank": tp.get("payload_bytes_per_rank"),
                        "gap_bytes": tp.get("gap_bytes"),
                        "template_data_bytes_estimate": tp.get("template_data_bytes_estimate"),
                        "num_peers": tp.get("num_peers"),
                        "grid_ctas_per_rank": tp.get("grid_ctas_per_rank"),
                        "waves_per_cta": tp.get("waves_per_cta"),
                    },
                    source="comm_ir.py peer_bytes_per_wave (nlines*128) vs execution_binding.resolve_template_payload_policy",
                ))
            if (
                str(tp.get("signal_dedup") or "") == "not_applied_flag_va_unmapped"
                and int(tp.get("real_signal_ops") or 0) > 0
            ):
                seen_signal_bias = True
            sa = chk.get("signal_anchor") if isinstance(chk.get("signal_anchor"), dict) else {}
            if str(sa.get("placement") or tp.get("signal_placement") or "") == "pre_body_hoisted_fallback":
                entries.append(execution_disclosure(
                    "L1", f"l1.signal_pre_body_hoisted.{name}", "bias",
                    "first_wait 之前未找到单次执行的 CFG 支配点，因果 barrier signal 被提升到指令 0 之前，"
                    "可能导致等待方提前解除阻塞（乐观偏差）",
                    affects=["sync_latency", "causality"],
                    quantification={
                        "anchor_idx": sa.get("anchor_idx", 0),
                        "first_wait_idx": sa.get("first_wait_idx", 0),
                        "signal_placement": "pre_body_hoisted_fallback",
                    },
                    source="execution_binding.find_causal_signal_anchor",
                    severity="critical",
                    direction="optimistic",
                ))
            if int(tp.get("publish_repeat") or 1) > 1 or int(tp.get("gather_repeat") or 1) > 1:
                entries.append(execution_disclosure(
                    "L1", f"l1.nlines_cap_loop.{name}", "approximation",
                    "单条 peer LD/ST 行数上限 32，超出部分用 LOOP 重复近似硬件 burst/request 粒度",
                    affects=["comm_traffic", "latency"],
                    quantification={
                        "publish_inst_lines": tp.get("publish_inst_lines"),
                        "publish_repeat": tp.get("publish_repeat"),
                        "gather_inst_lines": tp.get("gather_inst_lines"),
                        "gather_repeat": tp.get("gather_repeat"),
                    },
                    source="lockstep_layer.lift_real_co_for_lockstep",
                ))
        wbs = chk.get("spin_wait_bindings") or []
        if any(isinstance(b, dict) and str(b.get("until_source") or "") == "peers_fallback" for b in wbs):
            entries.append(execution_disclosure(
                "L1", f"l1.wait_until_peers_fallback.{name}", "approximation",
                "替换后的 wait CBR 使用 until=len(peers) 作为期望计数；真实 kernarg 中的 expected/epoch 值未恢复",
                affects=["sync_latency"],
                quantification={
                    "replaced_spin_cbrs": chk.get("replaced_spin_cbrs"),
                    "wait_binding_source": chk.get("wait_binding_source"),
                },
                source="lockstep_layer.lift_real_co_for_lockstep",
                severity="critical",
                direction="uncertain",
            ))
        if str(chk.get("wait_binding_source") or "") == "spin_cbr_heuristic_fallback":
            entries.append(execution_disclosure(
                "L1", f"l1.spin_wait_heuristic_binding.{name}", "heuristic",
                "未获得 comm_ir folded_waits 的精确匹配，spin CBR 通过 backedge/静态启发式识别并绑定为事件等待",
                affects=["sync_latency", "wait_semantics"],
                quantification={
                    "replaced_spin_cbrs": chk.get("replaced_spin_cbrs"),
                    "unmatched_count": len(chk.get("unmatched_spin_cbrs") or []),
                    "sync_kind": chk.get("sync_kind"),
                },
                source="lockstep_layer.lift_real_co_for_lockstep / detect_spin_wait_backedges",
            ))
        unmatched = list(chk.get("unmatched_spin_cbrs") or [])
        if unmatched:
            cls_map = dict(
                chk.get("unmatched_spin_classifications")
                or ((chk.get("sync_structure") or {}).get("unmatched_spin_classifications") if isinstance(chk.get("sync_structure"), dict) else {})
                or {}
            )
            n_copy = sum(1 for v in cls_map.values() if v == "data_copy_loop")
            n_unexplained = max(0, len(unmatched) - n_copy)
            if n_unexplained == 0 and n_copy > 0:
                entries.append(execution_disclosure(
                    "L1", f"l1.unmatched_spin_cbrs.{name}", "approximation",
                    "未认领的自旋回边 CBR 已全部验证为流式数据拷贝循环（data_copy_loop），非同步等待，按原控制流保留",
                    affects=["control_flow", "latency"],
                    quantification={
                        "unmatched_count": len(unmatched),
                        "data_copy_loop_count": n_copy,
                        "unexplained_poll_count": 0,
                        "classifications": cls_map,
                        "unmatched_indices_sample": unmatched[:12],
                        "replaced_spin_cbrs": chk.get("replaced_spin_cbrs"),
                        "sync_kind": chk.get("sync_kind"),
                    },
                    source="lockstep_layer.lift_real_co_for_lockstep / classify_sync_structure",
                ))
            else:
                entries.append(execution_disclosure(
                    "L1", f"l1.unmatched_spin_cbrs.{name}", "bias",
                    "真实二进制中检测到的部分自旋回边 CBR 未被 comm_ir folded_waits 认领，保留原始自旋分支而未替换为因果事件等待，"
                    "可能造成额外自旋开销或与替换后同步的语义错配",
                    affects=["sync_latency", "latency"],
                    quantification={
                        "unmatched_count": len(unmatched),
                        "data_copy_loop_count": n_copy,
                        "unexplained_poll_count": n_unexplained,
                        "classifications": cls_map,
                        "unmatched_indices_sample": unmatched[:12],
                        "replaced_spin_cbrs": chk.get("replaced_spin_cbrs"),
                        "sync_kind": chk.get("sync_kind"),
                    },
                    source="lockstep_layer.lift_real_co_for_lockstep / classify_sync_structure",
                ))
        if chk.get("internode_co_mismatch"):
            entries.append(execution_disclosure(
                "L2", f"l2.internode_co_missing.{name}", "fallback",
                "多节点拓扑下目录缺少 internode RDMA/SDMA .co，暂用节点内 .co ISA 绑定跨节点 RDMA(vc=bulk, PCIe->NIC->Leaf->Spine, DCQCN/PFC) 路由",
                affects=["comm_traffic", "internode_latency"],
                quantification={
                    "co_source": lm.get("co_source"),
                    "transport_binding": chk.get("transport_binding"),
                    "internode_peer_ops": chk.get("internode_peer_ops"),
                    "num_gpus": num_gpus,
                },
                source="lockstep_layer.lift_real_co_for_lockstep",
                severity="critical",
                direction="uncertain",
            ))
        if chk.get("peer_binding") == "uniform_round_robin":
            entries.append(execution_disclosure(
                "L1", f"l1.peer_binding_uniform.{name}", "approximation",
                "peer 流量未使用路由矩阵加权，按均匀轮转（uniform round-robin）分配到各对端 rank",
                affects=["remote_traffic_matrix", "skew"],
                quantification={
                    "comm_pattern": lm.get("comm_pattern"),
                    "num_gpus": num_gpus,
                    "payload_bytes_per_rank": lm.get("payload_bytes_per_rank"),
                },
                source="lockstep_layer.lift_real_co_for_lockstep (peer_binding)",
            ))
        va_info = lm.get("va_binding") if isinstance(lm.get("va_binding"), dict) else {}
        if str(va_info.get("source") or chk.get("va_binding_source") or "") == "canonical_flat_va":
            seen_canonical_va = True
        cir = chk.get("comm_ir") if isinstance(chk.get("comm_ir"), dict) else {}
        if cir and (int(cir.get("unresolved_count") or 0) > 0 or cir.get("annotations_truncated_suspected")):
            entries.append(execution_disclosure(
                "L1", f"l1.comm_ir_unresolved.{name}", "approximation",
                "comm_ir 存在未解析的内存访存注释或注释截断嫌疑，真实 peer 访存字节/地址覆盖不完整",
                affects=["real_peer_bytes", "template_gap", "peer_traffic"],
                quantification={
                    "unresolved_count": cir.get("unresolved_count"),
                    "annotations_truncated_suspected": cir.get("annotations_truncated_suspected"),
                    "confidence": cir.get("confidence"),
                    "provenance": cir.get("provenance"),
                    "annotation_count": cir.get("annotation_count"),
                },
                source="comm_ir.py / lockstep_layer.binding_check.comm_ir",
            ))
        if int(chk.get("normalized_loop_cbrs") or 0) > 0:
            entries.append(execution_disclosure(
                "L1", f"l1.nested_loop_budget_cap.{name}", "approximation",
                f"同 header 多回边或深层嵌套 CBR(mode=loop) 已按累计上限 max_nested_loop_iters="
                f"{chk.get('max_nested_loop_iters') or DEFAULT_MAX_NESTED_LOOP_ITERS} 归一，"
                "避免 k^d 指令指数膨胀（通信总字节仍由 parametric_real_co 守恒）",
                affects=["inst_count", "latency"],
                quantification={
                    "normalized_loop_cbrs": int(chk.get("normalized_loop_cbrs") or 0),
                    "max_nested_loop_iters": chk.get("max_nested_loop_iters") or DEFAULT_MAX_NESTED_LOOP_ITERS,
                },
                source="execution_binding.normalize_nested_loop_cbrs",
                severity="info",
                direction="uncertain",
            ))
        ub_cbrs = list(chk.get("uniformized_barrier_cbrs") or [])
        if ub_cbrs:
            entries.append(execution_disclosure(
                "L1", f"l1.uniformized_barrier_cbrs.{name}", "approximation",
                "跨越 BARRIER 的概率分支 CBR 按真实硬件 __syncthreads() 非发散语义强制设为 workgroup-uniform (prob=0.0)，"
                "避免同 WG 内不同 wave 随机分叉引发死锁",
                affects=["control_flow", "sync_latency"],
                quantification={
                    "uniformized_count": len(ub_cbrs),
                    "indices_sample": ub_cbrs[:12],
                },
                source="execution_binding.find_barrier_spanning_prob_cbrs",
                severity="info",
                direction="uncertain",
            ))
        if int(chk.get("dropped_branch_ops") or 0) > 0:
            entries.append(execution_disclosure(
                "L1", f"l1.dropped_branch_ops.{name}", "bias",
                "旧 pre/post split 计划丢弃了跨 split 的分支目标指令，控制流未完整闭合",
                affects=["instruction_conservation", "latency"],
                quantification={
                    "dropped_branch_ops": chk.get("dropped_branch_ops"),
                    "plan_id": chk.get("plan_id"),
                },
                source="lockstep_layer.lift_real_co_for_lockstep",
                severity="critical",
                direction="uncertain",
            ))
        lg = chk.get("launch_geometry") if isinstance(chk.get("launch_geometry"), dict) else {}
        lg_src = str(lg.get("provenance") or "model_default")
        if lg_src != "exact_arch_co":
            entries.append(execution_disclosure(
                "L1", f"l1.launch_geometry.{name}",
                "heuristic" if ("tuning" in lg_src or "model_default" in lg_src) else "approximation",
                f"发射几何来自 {lg_src}（{lg.get('source_detail', '')}），非 .co 编译期精确属性",
                affects=["occupancy", "latency"],
                quantification={
                    "provenance": lg_src,
                    "ctas_per_gpu": lg.get("ctas_per_gpu"),
                    "waves_per_cta": lg.get("waves_per_cta"),
                    "loop_iters": lg.get("loop_iters"),
                },
                source="execution_binding.resolve_launch_geometry",
            ))

    if (
        compute_names
        and any(k in str(gpu_arch or "").lower() for k in ("355", "350", "gfx950"))
        and not any(isinstance(lm, dict) and bool(lm.get("megamoe_fused")) for lm in lifted_meta)
        and any(
            isinstance(lm, dict)
            and str(lm.get("role") or "") == "comm"
            and any(k in str(lm.get("co_source") or "").lower() for k in ("flydsl", "megamoe"))
            for lm in lifted_meta
        )
    ):
        entries.append(execution_disclosure(
            "L1", "l1.flydsl_persistent_split_granularity", "approximation",
            "MI355X FlyDSL MegaMoE v2 原生为 persistent tile-pipelined 融合核；锁步当前拆分为独立 dispatch/GEMM/combine .co 阶段重放"
            "（阶段重叠度偏悲观，单阶段 ISA 精确）",
            affects=["overlap", "latency"],
            quantification={"compute_kernel_count": len(compute_names), "gpu_arch": gpu_arch},
            source="lockstep_layer.lift_real_co_for_lockstep",
            severity="major",
            direction="pessimistic",
        ))

        # Wire-byte conservation check: flag if actual fabric tx_bytes drifts >25% from target payload
    for ks in kernel_summaries:
        if str(ks.get("role") or "") != "comm":
            continue
        ma = ks.get("mem_attribution") if isinstance(ks.get("mem_attribution"), dict) else None
        if ma and int(ma.get("total_vmem_ops") or 0) > 0:
            hi_pct = float(ma.get("high_confidence_pct") or 0.0)
            if hi_pct < 50.0:
                k_nm = str(ks.get("name") or "comm")
                entries.append(execution_disclosure(
                    "L1", f"l1.comm_mem_attribution_tier4_fallback.{k_nm}", "approximation",
                    f"通信核 {k_nm} 缺少完整 DWARF/命名 kernarg，{100.0 - hi_pct:.1f}% 的 VMEM 访存归属采用 Tier-4 多特征结构模式推断"
                    f"（高置信度指针污点占比 {hi_pct:.1f}%，主层级 {ma.get('primary_tier', 'T4_pattern_inferred')}）",
                    affects=["peer_classification", "comm_traffic"],
                    quantification={
                        "primary_tier": ma.get("primary_tier"),
                        "high_confidence_pct": hi_pct,
                        "tier_counts": ma.get("tier_counts"),
                        "role_counts": ma.get("role_counts"),
                    },
                    source="ptr_taint.analyze_co_mem_attribution",
                    severity="info",
                    direction="uncertain",
                ))
        wr = ks.get("wire_conservation_ratio")
        pb_rank = int(ks.get("payload_bytes_per_rank") or 0)
        if wr is not None and pb_rank >= 65536 and abs(float(wr) - 1.0) > 0.25:
            k_nm = str(ks.get("name") or "comm")
            entries.append(execution_disclosure(
                "L1", f"l1.comm_payload_conservation_drift.{k_nm}", "bias",
                f"通信核 {k_nm} 实际注入互联字节数与目标负载偏差显著（wire_conservation_ratio={float(wr):.3f}，"
                f"actual={int(ks.get('actual_tx_bytes') or 0)}B vs expected={int(ks.get('expected_tx_bytes') or 0)}B）",
                affects=["comm_traffic", "latency"],
                quantification={
                    "wire_conservation_ratio": float(wr),
                    "actual_tx_bytes": int(ks.get("actual_tx_bytes") or 0),
                    "expected_tx_bytes": int(ks.get("expected_tx_bytes") or 0),
                    "implied_per_rank_bw_gbps": ks.get("implied_per_rank_bw_gbps"),
                },
                source="lockstep_layer.summarize_lockstep_engine_output",
                severity="critical" if (float(wr) < 0.5 or float(wr) > 2.0) else "major",
                direction="optimistic" if float(wr) < 1.0 else "pessimistic",
            ))

    if compute_names:
        entries.append(execution_disclosure(
            "L1", "l1.compute_srd_va_anchor_heuristic", "heuristic",
            "compute kernel 的访存 VA 按 SRD 频次/索引启发式锚定：最高频 LD SRD 映射到链式激活基址，其余 LD/ASYNC SRD 按"
            "每核独立 256 MiB 权重基址 + sid%8 槽映射（消除跨层权重伪复用），ST 映射到 output_va_base+(imm&0xFFFF)，"
            "WG 权重偏移按工作集尺寸缩放；未叠加真实张量指针与动态 stride",
            affects=["l2_hit_rate", "mall_residency", "latency"],
            quantification={
                "compute_kernel_count": len(compute_names),
                "compute_names_sample": compute_names[:8],
                "act_chain_base_hex": hex(ACT_CHAIN_BASE),
                "weight_base_hex": hex(WEIGHT_BASE),
                "per_kernel_weight_stride_hex": hex(0x10000000),
                "distinct_ld_srd_slots": 8,
            },
            source="lockstep_layer.lift_real_co_for_lockstep (role=compute)",
            severity="info",
            direction="uncertain",
        ))
        entries.append(execution_disclosure(
            "L2", "l2.lockstep_cta_loop_and_skew_model", "heuristic",
            "锁步 compute CTA 数、waves/CTA、loop_iters 与 MoE rank 间倾斜并非直接取自 L4 运行时 profiler，"
            "而由问题尺寸公式 + 固定 skew_factor 线性斜率生成；peer 流量矩阵正比于各 rank moe CTA 数",
            affects=["gpu_imbalance", "skew", "arrival_time", "latency"],
            quantification={
                "skew_factor": float(skew_factor),
                "loop_iters_by_phase_default": {"decode": 2, "prefill": 4},
                "max_ctas_per_rank_cap": int(max_ctas_per_rank or 0),
                "moe_cta_linear_range": [round(1.0 / max(1.0, float(skew_factor)), 4), round(max(1.0, float(skew_factor)), 4)],
            },
            source="lockstep_layer.build_default_layer_kernels",
        ))
    if not seen_rocprof_overlay and compute_names:
        entries.append(execution_disclosure(
            "L1", "l1.no_dynamic_va_trace_overlay", "approximation",
            "本次锁步未叠加 rocprofv3 动态地址流（binding_mode=real_co_static_peer / real_co_compute），访存地址完全来自上述静态合成布局",
            affects=["cache_reuse", "remote_address_distribution"],
            quantification={"compute_kernel_count": len(compute_names)},
            source="lockstep_layer.lift_real_co_for_lockstep",
            severity="major",
            direction="pessimistic",
        ))

    if seen_signal_bias:
        entries.append(execution_disclosure(
            "L1", "l1.signal_not_deduped", "bias",
            "真实 .co 自带 signal 与模板 signal 并存：真实 flag 写自身 kernarg 派生 VA，模板 wait 读 flag_self_va，"
            "无法证明等价故模板 signal 未去重（模板每 lead 仍插入 num_peers 个 signal）",
            affects=["comm_traffic", "sync_latency"],
            quantification={"signal_dedup": "not_applied_flag_va_unmapped", "note": "per-kernel counts in template_payload_summary.per_kernel"},
            source="execution_binding.resolve_template_payload_policy",
        ))

    if seen_canonical_va:
        entries.append(execution_disclosure(
            "L1", "l1.canonical_flat_va_layout", "approximation",
            "未提供显式 va_layout 区域表，通信缓冲（symmetric heap / flag / activation / weight）使用固定合成基址与固定 stage 步长映射，"
            "非推理进程实际分配的 hipMalloc/kernarg 地址",
            affects=["l2_hit_rate", "remote_va_mapping"],
            quantification={
                "va_binding_source": "canonical_flat_va",
                "symm_stage_stride_bytes": 0x100000,
                "act_ring_slot_stride_bytes": 0x04000000,
            },
            source="lockstep_layer._resolve_va_binding",
            severity="major",
            direction="optimistic",
        ))

    entries.append(execution_disclosure(
        "L1", "l1.single_phase_replay", "scope_limit",
        f"锁步按 {phase} 单 phase 序列重建，未在同一时间线混合 prefill/decode token；"
        "layers 按所选代表层/指定层序列重放，未执行的层通过 L4 解析或采样权重近似",
        affects=["total_latency"],
        quantification={"phase": phase, "gpu_arch": gpu_arch, "num_gpus": int(num_gpus)},
        source="lockstep_layer.summarize_lockstep_engine_output",
    ))

    if int(num_gpus) > 1:
        entries.append(execution_disclosure(
            "L1", "l1.lookahead_window_causality", "approximation",
            "多卡 L1 锁步引擎按 Lookahead 时间窗推进（默认 256 周期，存在在途跨卡事件时收紧至 64 周期）；"
            "窗口内的细粒度跨卡竞争与写后读顺序按窗边界同步近似",
            affects=["sync_latency", "cross_gpu_contention"],
            quantification={
                "default_window_cycles": 256,
                "pending_event_window_cycles": 64,
                "num_gpus": int(num_gpus),
            },
            source="modules/microarch/src/hsim_multigpu.h eff_window()",
            severity="info",
            direction="uncertain",
        ))
        entries.append(execution_disclosure(
            "L1", "l1.event_wait_zero_poll_traffic", "approximation",
            "被替换为因果事件等待（BR_EVENT）的通信自旋循环采用纯阻塞唤醒语义（wait_poll=0），"
            "等待期间不产生重复的远端 flag 轮询读流量与链路带宽占用",
            affects=["comm_traffic", "sync_latency", "link_contention"],
            quantification={"wait_poll_mode": 0, "num_gpus": int(num_gpus)},
            source="modules/microarch/src/hsim_core.h BR_EVENT",
            severity="info",
            direction="optimistic",
        ))

    # L2 observations from selected kernel sources / template inputs
    real_src = 0
    fallback_names: List[str] = []
    synthetic_names: List[str] = []
    for ks in kernel_summaries:
        src = str(ks.get("co_source_spec") or ks.get("co_source") or "")
        if src.startswith(("image_kernel_store", "graph_bound_co")):
            real_src += 1
        if src.startswith("role_fallback"):
            fallback_names.append(str(ks.get("name") or ""))
        elif src.startswith("synthetic_fallback") or ks.get("binding_mode") == "synthetic_fallback":
            synthetic_names.append(str(ks.get("name") or ""))
    if fallback_names or synthetic_names:
        entries.append(execution_disclosure(
            "L2", "l2.kernel_source_fallback", "fallback",
            "镜像 kernel_store 未能为这些 op 命中匹配的真实 .co：role_fallback 借用同族代表角色 .co，或退化为内置 synthetic 指令序列",
            affects=["real_co_coverage", "latency", "l2_hit_rate"],
            quantification={
                "role_fallback_count": len(fallback_names),
                "role_fallback_ops": fallback_names[:16],
                "synthetic_fallback_count": len(synthetic_names),
                "synthetic_fallback_ops": synthetic_names[:16],
                "real_image_kernel_ops": real_src,
            },
            source="lockstep_layer.build_default_layer_kernels / KernelLockTable / lift_real_co_for_lockstep",
        ))
    if real_src > 0 and not os.environ.get("HSIM_IMAGE_CATALOG_DIR"):
        entries.append(execution_disclosure(
            "L2", "l2.catalog_auto_discovered", "heuristic",
            "未显式指定 HSIM_IMAGE_CATALOG_DIR，按 gfx arch 在 runs/image_catalogs 中自动选择 catalog 目录",
            affects=["kernel_source", "reproducibility"],
            quantification={"real_image_kernel_ops": real_src},
            source="lockstep_layer._resolve_active_catalog_dir",
        ))
    if any(bool(lm.get("region_headers_fallback")) for lm in lifted_meta if isinstance(lm, dict)):
        entries.append(execution_disclosure(
            "L2", "l2.region_headers_canonical_default", "fallback",
            "image_catalog 未提供 memory_topology.regions[]，回退到 canonical flat-VA REGION 默认域映射 (WEIGHT/ACT=local, SYMM/FLAG=xgmi)",
            severity="info",
            direction="uncertain",
            affects=["memory_domain_attribution", "rdma_host_routing"],
            quantification={
                "kernels_with_default_regions": sum(
                    1 for lm in lifted_meta
                    if isinstance(lm, dict) and bool(lm.get("region_headers_fallback"))
                ),
            },
            source="lockstep_layer.build_region_headers",
        ))
    return summarize_disclosures(entries)


def summarize_lockstep_engine_output(
    engine_out: Dict[str, Any],
    lifted_meta: Sequence[Dict[str, Any]],
    topo_info: Dict[str, Any],
    *,
    phase: str = "decode",
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    gpu_arch: str = "mi300x",
    perfetto_path: str = "",
    layers_spec: str = "representative",
    selected_layers: Optional[Sequence[Dict[str, Any]]] = None,
    skew_factor: float = 1.45,
    max_ctas_per_rank: int = 0,
    kv_len: int = 2048,
    lockstep_precision: str = "exhaustive",
) -> Dict[str, Any]:
    """Compute per-kernel skew, cross-kernel cache continuity, and UI-ready report summary."""
    num_gpus = int(engine_out.get("num_gpus", 2))
    kernels = engine_out.get("kernels") or []
    records = engine_out.get("records") or []
    freq = float(engine_out.get("effective_freq_ghz") or engine_out.get("freq_ghz") or 2.1)
    cyc_to_us = 1e-3 / max(0.1, freq)

    by_k: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        by_k.setdefault(int(rec.get("kernel_idx", 0)), []).append(rec)

    # First pass: identify comm_payload_scale dilation intervals so records[], kernels[],
    # wake_flows[], and total_us share one consistent, monotonic timeline (0% blank Gantt tail).
    raw_warp_segments: List[Tuple[float, float, float]] = []
    for k_idx, kmeta in enumerate(kernels):
        role_s = str(kmeta.get("role", "compute"))
        if role_s != "comm":
            continue
        lm = lifted_meta[k_idx] if k_idx < len(lifted_meta) else {}
        comm_sc = max(1.0, float(lm.get("comm_payload_scale", 1.0) or 1.0))
        if comm_sc <= 1.001:
            continue
        k_recs = by_k.get(k_idx, [])
        if not k_recs:
            continue
        starts_raw = [float(r.get("start_us", 0.0)) for r in k_recs]
        ends_raw = [float(r.get("end_us", 0.0)) for r in k_recs]
        max_start_raw = max(starts_raw)
        max_end_raw = max(ends_raw)
        raw_xfer = max(0.0, max_end_raw - max_start_raw)
        flr = min(raw_xfer, 25.0)
        seg_t0 = max_start_raw + flr
        seg_t1 = max_end_raw
        delta_c = max(0.0, (seg_t1 - seg_t0) * (comm_sc - 1.0))
        if seg_t1 > seg_t0 + 1e-6 and delta_c > 1e-6:
            raw_warp_segments.append((seg_t0, seg_t1, delta_c))

    raw_warp_segments.sort(key=lambda seg: seg[0])
    warp_segments: List[Tuple[float, float, float]] = []
    for seg_t0, seg_t1, delta_c in raw_warp_segments:
        if warp_segments and seg_t0 < warp_segments[-1][1]:
            seg_t0 = warp_segments[-1][1]
        if seg_t1 > seg_t0 + 1e-6:
            warp_segments.append((seg_t0, seg_t1, delta_c))

    def _warp_t(t_val: float) -> float:
        if not warp_segments:
            return t_val
        shift = 0.0
        for seg_t0, seg_t1, delta_c in warp_segments:
            if t_val <= seg_t0:
                break
            if t_val >= seg_t1:
                shift += delta_c
            else:
                shift += delta_c * ((t_val - seg_t0) / (seg_t1 - seg_t0))
                break
        return t_val + shift

    warped_records: List[Dict[str, Any]] = []
    warped_by_k: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        k_i = int(rec.get("kernel_idx", 0))
        role_r = str(kernels[k_i].get("role", "compute")) if 0 <= k_i < len(kernels) else "compute"
        nr = dict(rec)
        if warp_segments:
            s_raw = float(rec.get("start_us", 0.0))
            e_raw = float(rec.get("end_us", s_raw))
            s_new = _warp_t(s_raw)
            if role_r == "comm":
                e_new = max(s_new, _warp_t(e_raw))
                nr["start_us"] = round(s_new, 4)
                nr["end_us"] = round(e_new, 4)
                for fld in ("ev_wait_start_us", "ev_wait_end_us", "first_io_us", "last_io_us"):
                    if rec.get(fld) is not None:
                        nr[fld] = round(max(s_new, min(e_new, _warp_t(float(rec[fld])))), 4)
            else:
                dt = s_new - s_raw
                e_new = max(s_new, e_raw + dt)
                nr["start_us"] = round(s_new, 4)
                nr["end_us"] = round(e_new, 4)
                for fld in ("ev_wait_start_us", "ev_wait_end_us", "first_io_us", "last_io_us"):
                    if rec.get(fld) is not None:
                        nr[fld] = round(float(rec[fld]) + dt, 4)
        warped_records.append(nr)
        warped_by_k.setdefault(k_i, []).append(nr)

    warped_wake_flows: List[Dict[str, Any]] = []
    for wf in (engine_out.get("wake_flows") or []):
        nwf = dict(wf)
        if warp_segments:
            if wf.get("signal_us") is not None:
                nwf["signal_us"] = round(_warp_t(float(wf["signal_us"])), 4)
            if wf.get("wake_us") is not None:
                nwf["wake_us"] = round(_warp_t(float(wf["wake_us"])), 4)
        warped_wake_flows.append(nwf)

    kernel_summaries: List[Dict[str, Any]] = []
    max_arrival_skew_us = 0.0
    max_finish_skew_us = 0.0
    total_event_wait_cycles = 0
    scaled_comm_added_us = 0.0

    for k_idx, kmeta in enumerate(kernels):
        raw_k_recs = sorted(by_k.get(k_idx, []), key=lambda r: int(r.get("gpu_id", 0)))
        k_recs = sorted(warped_by_k.get(k_idx, []), key=lambda r: int(r.get("gpu_id", 0)))
        starts_raw = [float(r.get("start_us", 0.0)) for r in raw_k_recs] or [0.0]
        ends_raw = [float(r.get("end_us", 0.0)) for r in raw_k_recs] or [0.0]
        durs_raw = [max(0.0, e - s) for s, e in zip(starts_raw, ends_raw)]

        starts = [float(r.get("start_us", 0.0)) for r in k_recs] or [0.0]
        ends = [float(r.get("end_us", 0.0)) for r in k_recs] or [0.0]
        arr_skew = max(starts) - min(starts)
        fin_skew = max(ends) - min(ends)
        sorted_ends = sorted(ends)
        med_end = sorted_ends[len(sorted_ends) // 2]
        fin_tail = max(0.0, max(ends) - med_end)
        if arr_skew > max_arrival_skew_us:
            max_arrival_skew_us = arr_skew
        if fin_skew > max_finish_skew_us:
            max_finish_skew_us = fin_skew

        l2_h = sum(int(r.get("l2_hit", 0)) for r in k_recs)
        ic_h = sum(int(r.get("ic_hit", 0)) for r in k_recs)
        hbm_c = sum(int(r.get("hbm", 0)) for r in k_recs)
        rem_c = sum(int(r.get("remote", 0)) for r in k_recs)
        tx_b = sum(int(r.get("tx_bytes", 0)) for r in k_recs)
        ev_wave = sum(int(r.get("stall_event", 0)) for r in k_recs)
        ev_wall = 0
        for r in k_recs:
            if r.get("stall_event_wall") is not None:
                ev_wall += int(r.get("stall_event_wall", 0))
            else:
                # Legacy fallback when C++ record only has summed wave-cycles: normalize by concurrent waves
                _raw_ev = int(r.get("stall_event", 0))
                _ctas = max(1, int(r.get("ctas_completed", 1) or 1))
                _dur_c = max(1, int(r.get("end_cycle", 0)) - int(r.get("start_cycle", 0)))
                ev_wall += min(_dur_c, _raw_ev // max(1, _ctas * 4))
        total_event_wait_cycles += ev_wall
        mem_tot = max(1, l2_h + ic_h + hbm_c)

        lm = lifted_meta[k_idx] if k_idx < len(lifted_meta) else {}
        role_s = str(kmeta.get("role", "compute"))
        payload_rank_b = int(lm.get("payload_bytes_per_rank", 0))
        comm_sc = max(1.0, float(lm.get("comm_payload_scale", 1.0) or 1.0)) if role_s == "comm" else 1.0

        def _scale_comm_dur(raw_d: float) -> float:
            if comm_sc <= 1.001 or raw_d <= 0.0:
                return raw_d
            # Keep fixed barrier/kernel launch overhead (~25 us) unscaled; scale bandwidth-saturated payload
            flr = min(raw_d, 25.0)
            return flr + max(0.0, raw_d - flr) * comm_sc

        # Separate upstream arrival wait (starts_raw[i] -> max_start_v) from post-arrival collective execution
        # so comm_payload_scale only scales payload transfer (never multiplying upstream arrival skew!)
        # and full-step reconstruction can add only the non-overlapping critical-path collective time.
        max_start_v = max(starts_raw) if starts_raw else 0.0
        scaled_durs: List[float] = []
        crit_durs: List[float] = []
        for s_i, d_i in zip(starts_raw, durs_raw):
            if role_s == "comm":
                r_wait = max(0.0, max_start_v - s_i)
                r_xfer = max(0.0, d_i - r_wait)
                s_xfer = _scale_comm_dur(r_xfer)
                scaled_durs.append(r_wait + s_xfer)
                crit_durs.append(s_xfer)
            else:
                scaled_durs.append(d_i)
                crit_durs.append(d_i)
        raw_max_dur = max(durs_raw) if durs_raw else 0.0
        max_dur_v = max(scaled_durs) if scaled_durs else 0.0
        min_dur_v = min(scaled_durs) if scaled_durs else 0.0
        med_dur_v = sorted(scaled_durs)[len(scaled_durs) // 2] if scaled_durs else 0.0
        crit_dur_v = max(crit_durs) if crit_durs else max_dur_v
        if comm_sc > 1.001:
            scaled_comm_added_us += max(0.0, max_dur_v - raw_max_dur)
        tx_b_eff = int(round(tx_b * comm_sc)) if comm_sc > 1.001 else tx_b
        expected_tx_b = (num_gpus * payload_rank_b) if (role_s == "comm" and payload_rank_b > 0) else 0
        wire_ratio = (float(tx_b_eff) / float(expected_tx_b)) if (expected_tx_b > 0 and tx_b_eff > 0) else None
        implied_bw_gbps = (
            round((float(payload_rank_b) / 1e9) / (max_dur_v * 1e-6), 2)
            if (role_s == "comm" and payload_rank_b > 0 and max_dur_v > 0.0)
            else None
        )
        kernel_summaries.append({
            "index": k_idx,
            "name": str(kmeta.get("name", f"kernel_{k_idx}")),
            "role": role_s,
            "stream": str(k_recs[0].get("stream") if k_recs and k_recs[0].get("stream") else lm.get("stream", "main")),
            "wait_events": [str(ev) for ev in (lm.get("wait_events") or kmeta.get("wait_events") or []) if str(ev)],
            "record_events": [str(ev) for ev in (lm.get("record_events") or kmeta.get("record_events") or []) if str(ev)],
            "layer_idx": int(lm.get("layer_idx", 0)) if lm.get("layer_idx") is not None else 0,
            "layer_kind": str(lm.get("layer_kind", "moe")),
            "op_category": str(lm.get("op_category") or _classify_op_step_category(str(lm.get("op_type") or ""), str(kmeta.get("name") or ""), role_s)),
            "co_source": str(kmeta.get("co_source", lm.get("co_source", ""))),
            "co_source_spec": str(lm.get("co_source_spec") or kmeta.get("co_source_spec") or ""),
            "op_type": str(lm.get("op_type") or kmeta.get("op_type") or ""),
            "binding_mode": str(kmeta.get("binding_mode", lm.get("binding_mode", ""))),
            "min_start_us": round(min(starts), 4),
            "max_start_us": round(max(starts), 4),
            "arrival_skew_us": round(arr_skew, 4),
            "min_end_us": round(min(ends), 4),
            "median_end_us": round(med_end, 4),
            "max_end_us": round(max(ends), 4),
            "finish_skew_us": round(fin_skew, 4),
            "finish_tail_us": round(fin_tail, 4),
            "min_dur_us": round(min_dur_v, 4),
            "median_dur_us": round(med_dur_v, 4),
            "max_dur_us": round(max_dur_v, 4),
            "critical_dur_us": round(crit_dur_v, 4),
            "l2_hit": l2_h,
            "ic_hit": ic_h,
            "hbm": hbm_c,
            "l2_hit_rate_pct": round(100.0 * float(l2_h) / float(mem_tot), 2),
            "mall_hit_rate_pct": round(100.0 * float(ic_h) / float(max(1, ic_h + hbm_c)), 2),
            "l2_mall_hit_rate_pct": round(100.0 * float(l2_h + ic_h) / float(mem_tot), 2),
            "remote_lines": rem_c,
            "actual_tx_bytes": tx_b_eff,
            "expected_tx_bytes": expected_tx_b,
            "wire_conservation_ratio": round(wire_ratio, 4) if wire_ratio is not None else None,
            "implied_per_rank_bw_gbps": implied_bw_gbps,
            "stall_event_cycles": ev_wall,
            "stall_event_wave_cycles": ev_wave,
            "stall_event_us_avg": round((float(ev_wall) / float(max(1, num_gpus))) * cyc_to_us, 4),
            "lifted_peer_ops": int(lm.get("lifted_peer_ops", 0)),
            "lifted_signal_ops": int(lm.get("lifted_signal_ops", 0)),
            "lifted_spin_waits": int(lm.get("lifted_spin_waits", 0)),
            "mem_attribution": lm.get("mem_attribution"),
            "payload_bytes_per_rank": payload_rank_b,
            "weight_bytes_per_rank": int(lm.get("weight_bytes_per_rank", 0) or 0),
            "kv_ws_bytes_per_rank": int(lm.get("kv_ws_bytes_per_rank", 0) or 0),
            "comm_payload_scale": round(comm_sc, 4),
            "comm_pattern": str(lm.get("comm_pattern", "") or ""),
            "comm_pattern_family": str(lm.get("comm_pattern_family", "") or ""),
            "megamoe_fused": bool(lm.get("megamoe_fused", False)),
            "k_tile_scale": float(lm.get("k_tile_scale", 1.0) or 1.0),
            "cta_scale": float(lm.get("cta_scale", 1.0) or 1.0),
            "loop_body_frac": float(lm.get("loop_body_frac", 0.75) or 0.75),
            "launch_overhead_us": round(
                (max((float(r.get("launch_overhead_cycles", 0) or 0) for r in k_recs), default=0.0)) * cyc_to_us,
                4,
            ),
            "sim_ctas_per_rank": int(lm.get("sim_ctas_per_rank", 0) or 0),
            "target_ctas_per_rank": int(lm.get("target_ctas_per_rank", 0) or 0),
            "vgprs": int(lm.get("vgprs", 0) or 0),
            "lds_bytes": int(lm.get("lds_bytes", 0) or 0),
            "waves_per_cta": int(lm.get("waves_per_cta", 2) or 2),
            "warp_specialization": lm.get("warp_specialization"),
            "binding_check": _binding_check_summary(lm.get("binding_check")),
        })

    tot_l2 = int(engine_out.get("l2_hit", 0))
    tot_ic = int(engine_out.get("ic_hit", 0))
    tot_hbm = int(engine_out.get("hbm", 0))
    ck_l2 = int(engine_out.get("cross_kernel_l2_hits", 0))
    ck_ic = int(engine_out.get("cross_kernel_ic_hits", 0))
    post_k0_mem = sum(
        int(r.get("l2_hit", 0)) + int(r.get("ic_hit", 0)) + int(r.get("hbm", 0))
        for r in warped_records
        if int(r.get("kernel_idx", 0)) >= 1
    )
    ck_hit_pct = round(100.0 * float(ck_l2 + ck_ic) / float(max(1, post_k0_mem)), 2)

    real_co_count = sum(1 for k in kernel_summaries if str(k.get("binding_mode", "")).startswith("real_co"))
    rocprof_count = sum(1 for k in kernel_summaries if k.get("binding_mode") == "real_co_rocprofv3")
    layers_list = list(selected_layers) if selected_layers else [{"index": 0, "kind": "moe"}]

    n_iods = _arch_n_iods(gpu_arch)
    xcd_io_summary = _summarize_xcd_io(engine_out.get("xcd_io_stats") or [], n_iods=n_iods)
    role_waves_agg: Dict[str, int] = {}
    for lm in lifted_meta:
        if not isinstance(lm, dict) or str(lm.get("role") or "") != "comm":
            continue
        ws = lm.get("warp_specialization") if isinstance(lm.get("warp_specialization"), dict) else {}
        rc = ws.get("role_counts") if isinstance(ws.get("role_counts"), dict) else {}
        sim_ctas = max(1, int(lm.get("sim_ctas_per_rank") or 1))
        for rname, rcnt in rc.items():
            if int(rcnt or 0) > 0:
                role_waves_agg[rname] = max(role_waves_agg.get(rname, 0), int(rcnt) * sim_ctas)
    warp_phases_summary = _summarize_warp_phases(
        engine_out.get("phases") or [],
        num_gpus=num_gpus,
        role_waves_per_gpu=role_waves_agg or None,
    )

    raw_total_us = float(engine_out.get("total_us", 0.0))
    warped_total_us = _warp_t(raw_total_us) if warp_segments else (raw_total_us + scaled_comm_added_us)
    max_rec_end_us = max((float(r.get("end_us", 0.0)) for r in warped_records), default=0.0)
    eff_total_us = max(warped_total_us, max_rec_end_us)

    return {
        "schema": "hsim.lockstep_layer_report.v1",
        "phase": phase,
        "layers_spec": str(layers_spec or "representative"),
        "selected_layers": layers_list,
        "gpu_arch": gpu_arch,
        "num_gpus": num_gpus,
        "gpus_per_node": int(topo_info.get("gpus_per_node", min(8, num_gpus))),
        "num_nodes": int(topo_info.get("num_nodes", 1)),
        "multi_node": bool(topo_info.get("multi_node", num_gpus > 8)),
        "batch_tokens": int(batch_tokens),
        "kv_len": int(kv_len),
        "lockstep_precision": str(lockstep_precision or "exhaustive"),
        "hidden_dim": int(hidden_dim),
        "fidelity": str(engine_out.get("fidelity", "cycle")),
        "freq_ghz": float(engine_out.get("freq_ghz", 2.1)),
        "effective_freq_ghz": freq,
        "total_cycles": int(engine_out.get("total_cycles", 0)),
        "concurrent_overlap_cycles": int(engine_out.get("concurrent_overlap_cycles", 0)),
        "concurrent_overlap_us": round(float(engine_out.get("concurrent_overlap_cycles", 0)) * cyc_to_us, 4),
        "total_us": round(eff_total_us, 4),
        "total_us_raw_sim": round(raw_total_us, 4),
        "host_ms": round(float(engine_out.get("host_ms", 0.0)), 2),
        "max_arrival_skew_us": round(max_arrival_skew_us, 4),
        "max_finish_skew_us": round(max_finish_skew_us, 4),
        "cross_kernel_l2_hits": ck_l2,
        "cross_kernel_ic_hits": ck_ic,
        "cross_kernel_cache_hit_rate_pct": ck_hit_pct,
        "total_l2_hit": tot_l2,
        "total_ic_hit": tot_ic,
        "total_hbm": tot_hbm,
        "total_remote_lines": int(engine_out.get("remote_lines", 0)),
        "total_event_wait_cycles": total_event_wait_cycles,
        "real_co_kernels": real_co_count,
        "rocprofv3_overridden_kernels": rocprof_count,
        "kernel_count": len(kernel_summaries),
        "mem_class_telemetry": engine_out.get("mem_class_telemetry"),
        "fabric": engine_out.get("fabric"),
        "xcd_io": xcd_io_summary,
        "warp_phases": warp_phases_summary,
        "topology": topo_info,
        "perfetto_path": perfetto_path,
        "skew_factor": float(skew_factor),
        "kernels": kernel_summaries,
        "template_payload_summary": _template_payload_summary(kernel_summaries),
        "records": warped_records,
        "wake_flows": warped_wake_flows,
        "counter_buckets": list(engine_out.get("counter_buckets") or []),
        "disclosures": _lockstep_execution_disclosures(
            kernel_summaries,
            lifted_meta,
            phase=phase,
            gpu_arch=gpu_arch,
            num_gpus=num_gpus,
            skew_factor=skew_factor,
            max_ctas_per_rank=max_ctas_per_rank,
        ),
    }


def run_lockstep_layer_simulation(
    *,
    out_dir: str,
    num_gpus: int = 8,
    gpus_per_node: int = 8,
    gpu_arch: str = "mi300x",
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    top_k: int = 8,
    dtype: str = "fp8",
    phase: str = "decode",
    skew_factor: float = 1.45,
    fidelity: str = "cycle",
    threads: int = 0,
    co_dir: str = "",
    addr_trace_path: str = "",
    kernel_specs: Optional[List[Dict[str, Any]]] = None,
    bin_path: str = "",
    xcds_override: int = 0,
    cus_override: int = 0,
    max_ctas_per_rank: int = 0,
    timeout_sec: int = 7200,
    layers_spec: str = "representative",
    num_layers: int = 61,
    dense_layers: Optional[int] = None,
    moe_layers: Optional[int] = None,
    cal_file: str = "",
    no_cal: bool = False,
    va_layout: Optional[Dict[str, Any]] = None,
    comm_ir: Any = "auto",
    strict_binding: bool = True,
    launch_geometry: Optional[Dict[str, Any]] = None,
    comm_backend: str = "",
    comm_policy: Optional[Dict[str, Any]] = None,
    comm_hints: Optional[Dict[str, Any]] = None,
    comm_plan: Optional[Dict[str, Any]] = None,
    tbo_dual_stream: bool = False,
    eplb_enabled: bool = False,
    num_routed_experts: int = 256,
    routing_matrix: Optional[List[List[float]]] = None,
    routing_trace_path: str = "",
    full_grid: bool = False,
    megamoe_fused: Any = "auto",
    emit_htrb: bool = True,
    quick_reduce_quant: str = "none",
    quick_reduce_threshold_bytes: int = 1048576,
    memory_regions: Optional[List[Dict[str, Any]]] = None,
    kernel_store: Any = None,
    kv_len: int = 2048,
    kv_bytes_per_tok_per_layer: int = 594,
    include_tail: bool = False,
    include_mtp_draft: bool = False,
    mtp_layer_type: str = "moe",
    multistream_moe: bool = True,
    lockstep_precision: str = "",
    tail_num_seqs: int = 0,
    progress_cb: Optional[Callable[[int, int, str, int], None]] = None,
) -> Dict[str, Any]:
    """Compile and execute an arbitrary N-GPU cross-layer real `.co` lockstep simulation."""
    R = max(2, int(num_gpus))
    os.makedirs(out_dir, exist_ok=True)
    eff_precision = str(lockstep_precision or ("exhaustive" if full_grid else "standard")).strip().lower()
    if eff_precision not in ("exhaustive", "standard"):
        eff_precision = "exhaustive" if full_grid else "standard"
    eff_full_grid = True if eff_precision == "exhaustive" else bool(full_grid)
    topo_arch_slug, arch_preset, default_xcds = _arch_to_microarch_preset(gpu_arch)
    eff_xcds = int(xcds_override) if int(xcds_override or 0) > 0 else default_xcds
    eff_gpn = min(max(1, int(gpus_per_node)), R)

    layer_plan = resolve_lockstep_layer_plan(
        layers_spec,
        num_layers=num_layers,
        dense_layers=dense_layers,
        moe_layers=moe_layers,
    )

    specs = kernel_specs or build_default_layer_kernels(
        num_gpus=R,
        batch_tokens=batch_tokens,
        hidden_dim=hidden_dim,
        top_k=top_k,
        dtype=dtype,
        phase=phase,
        skew_factor=skew_factor,
        gpu_arch=gpu_arch,
        co_dir=co_dir,
        max_ctas_per_rank=max_ctas_per_rank,
        layer_plan=layer_plan,
        comm_backend=comm_backend,
        comm_policy=comm_policy,
        comm_hints=comm_hints,
        comm_plan=comm_plan,
        eplb_enabled=eplb_enabled,
        num_routed_experts=num_routed_experts,
        routing_matrix=routing_matrix,
        routing_trace_path=routing_trace_path,
        full_grid=eff_full_grid,
        megamoe_fused=megamoe_fused,
        quick_reduce_quant=quick_reduce_quant,
        quick_reduce_threshold_bytes=quick_reduce_threshold_bytes,
        kv_len=kv_len,
        kv_bytes_per_tok_per_layer=kv_bytes_per_tok_per_layer,
        include_tail=include_tail,
        include_mtp_draft=include_mtp_draft,
        mtp_layer_type=mtp_layer_type,
        multistream_moe=multistream_moe,
        tail_num_seqs=tail_num_seqs,
    )

    # Exact single-GPU collapse for pure-compute lockstep runs (0 comm / megamoe_fused kernels):
    # with zero inter-GPU traffic or synchronization, simulating 1 GPU produces bit-identical
    # L2/MALL cache residency at R x speedup.
    has_any_comm = any(
        str(sp.get("role", "compute")).lower() in ("comm", "megamoe_fused")
        for sp in specs
    )
    pure_compute_collapse = (not has_any_comm) and (not eff_full_grid) and (R > 1)
    sim_R = 1 if pure_compute_collapse else R

    routes_path = os.path.join(out_dir, f"lockstep_fabric_routes_{topo_arch_slug}_g{R}_n{eff_gpn}.json")
    topo_info = write_lockstep_fabric_routes(
        routes_path,
        gpu_arch=gpu_arch,
        num_gpus=R,
        gpus_per_node=eff_gpn,
        qos_vc_isolation=True,
    )

    lifted_meta: List[Dict[str, Any]] = []
    manifest_kernels: List[Dict[str, Any]] = []

    for idx, sp in enumerate(specs):
        kname = str(sp.get("name", f"kernel_{idx}"))
        role = str(sp.get("role", "compute"))
        htr_path = os.path.join(out_dir, f"k{idx:03d}_{kname}.htr")
        sp_ctas_raw = list(sp.get("per_rank_ctas") or [2] * R)
        sp_ctas = [sp_ctas_raw[0]] if pure_compute_collapse else sp_ctas_raw
        sp_cta_scale = float(sp.get("cta_scale", 1.0) or 1.0)
        if role == "megamoe_fused":
            meta = lift_megamoe_v2_fused_stages(
                stage=str(sp.get("megamoe_stage") or ("stage2" if "stage2" in kname else "stage1")),
                out_htr_path=htr_path,
                kernel_name=kname,
                num_gpus=sim_R,
                batch_tokens=int(batch_tokens),
                hidden_dim=int(hidden_dim),
                top_k=int(top_k),
                dtype=str(dtype),
                gpu_arch=str(gpu_arch),
                xcds_per_gpu=eff_xcds,
                co_dir=str(co_dir),
                peer_traffic_matrix=sp.get("peer_traffic_matrix"),
                comm_stage_id=int(sp.get("comm_stage_id", idx)),
                gpus_per_node=min(int(gpus_per_node), sim_R),
                full_grid=bool(sp.get("full_grid", full_grid)),
                memory_regions=sp.get("memory_regions") or memory_regions,
                kernel_store=sp.get("kernel_store") or kernel_store,
            )
        else:
            meta = lift_real_co_for_lockstep(
                co_path=str(sp.get("co_path", "")),
                out_htr_path=htr_path,
                kernel_name=kname,
                role=role,
                num_gpus=sim_R,
                per_rank_ctas=sp_ctas,
                waves_per_cta=int(sp.get("waves_per_cta", 2)),
                xcds_per_gpu=eff_xcds,
                loop_iters=int(sp.get("loop_iters", 2)),
                comm_stage_id=int(sp.get("comm_stage_id", idx)),
                comm_pattern=str(sp.get("comm_pattern", "allreduce_1stage")),
                payload_bytes_per_rank=int(sp.get("payload_bytes_per_rank", 65536)),
                use_write_through_sync=bool(sp.get("use_write_through_sync", True)),
                input_va_base=int(sp.get("input_va_base", ACT_CHAIN_BASE)),
                output_va_base=int(sp.get("output_va_base", ACT_CHAIN_BASE)),
                addr_trace_path=str(sp.get("addr_trace_path", addr_trace_path)),
                peer_traffic_matrix=sp.get("peer_traffic_matrix"),
                va_layout=sp.get("va_layout") or va_layout,
                comm_ir=sp.get("comm_ir") or comm_ir,
                strict_binding=bool(sp.get("strict_binding", strict_binding)),
                launch_geometry=sp.get("launch_geometry") or launch_geometry,
                gfx_arch=("gfx950" if ("355" in gpu_arch.lower() or "350" in gpu_arch.lower() or "gfx950" in gpu_arch.lower()) else "gfx942"),
                tuning_rows=sp.get("tuning_rows"),
                template_policy=str(sp.get("template_policy") or "parametric_real_co"),
                gpus_per_node=min(int(gpus_per_node), sim_R),
                full_grid=bool(sp.get("full_grid", eff_full_grid)),
                memory_regions=sp.get("memory_regions") or memory_regions,
                kernel_store=sp.get("kernel_store") or kernel_store,
                memory_pattern=sp.get("memory_pattern"),
                geometry=sp.get("geometry"),
                k_tile_scale=sp.get("k_tile_scale"),
                cta_scale=sp_cta_scale,
                dtype=str(sp.get("dtype") or dtype),
                comm_policy=sp.get("comm_policy") or comm_policy,
                explicit_symbol=str(sp.get("co_symbol") or sp.get("selected_symbol") or ""),
                op_type=str(sp.get("op_type") or ""),
                layer_idx=int(sp.get("layer_idx", 0)),
                batch_tokens=int(sp.get("batch_tokens") or batch_tokens),
                kv_len=int(kv_len),
                kv_bytes_per_tok_per_layer=int(kv_bytes_per_tok_per_layer),
                weight_bytes_per_rank=int(sp.get("weight_bytes_per_rank") or sp.get("payload_bytes_per_rank") or 0),
                hidden_dim=int(hidden_dim),
                phase=str(phase or "decode"),
            )
        if sp.get("k_tile_scale") is not None and "k_tile_scale" not in meta:
            meta["k_tile_scale"] = float(sp.get("k_tile_scale") or 1.0)
        meta["cta_scale"] = float(meta.get("cta_scale", sp_cta_scale) or 1.0)
        meta["layer_idx"] = int(sp.get("layer_idx", 0))
        meta["layer_kind"] = str(sp.get("layer_kind", "moe"))
        meta["stream"] = str(sp.get("stream") or "main")
        if sp.get("wait_events"):
            meta["wait_events"] = [str(x) for x in sp["wait_events"]]
        if sp.get("record_events"):
            meta["record_events"] = [str(x) for x in sp["record_events"]]
        meta["op_category"] = str(sp.get("op_category") or _classify_op_step_category(str(sp.get("op_type") or ""), str(meta.get("name") or ""), str(meta.get("role") or "compute")))
        meta["co_source_spec"] = str(sp.get("co_source") or meta.get("co_source") or "")
        meta["op_type"] = str(sp.get("op_type") or "")
        meta["loop_iters"] = int(sp.get("loop_iters", 2))
        lifted_meta.append(meta)
        trace_ref = htr_path
        if emit_htrb and os.environ.get("HSIM_DISABLE_HTRB") != "1":
            from modules.microarch.python.htrb_codec import get_or_compile_htrb
            trace_ref = get_or_compile_htrb(htr_path, sim_bin=bin_path or _default_heterosim_bin())
        mk_entry: Dict[str, Any] = {
            "name": meta["name"],
            "role": meta["role"],
            "co_source": meta["co_source"],
            "co_source_spec": meta["co_source_spec"],
            "op_type": meta["op_type"],
            "binding_mode": meta["binding_mode"],
            "comm_pattern": meta.get("comm_pattern", ""),
            "comm_pattern_family": meta.get("comm_pattern_family", ""),
            "comm_plan_source": str(sp.get("comm_plan_source") or ""),
            "l4_op_name": str(sp.get("l4_op_name") or ""),
            "binding_check": _binding_check_summary(meta.get("binding_check")),
            "trace": trace_ref,
            "addr_trace": meta.get("addr_trace_path", ""),
            "launch_cyc": int(sp.get("launch_cyc", -1)),
            "start_delay_cyc": int(sp.get("start_delay_cyc", 0)),
            "flush_l1": bool(sp.get("flush_l1", True)),
            "flush_l2": bool(sp.get("flush_l2", False)),
        }
        if sp.get("stream"):
            mk_entry["stream"] = str(sp["stream"])
        if sp.get("wait_events"):
            mk_entry["wait_events"] = [str(x) for x in sp["wait_events"]]
        if sp.get("record_events"):
            mk_entry["record_events"] = [str(x) for x in sp["record_events"]]
        manifest_kernels.append(mk_entry)

    # Fail-fast topological check on multi-stream event DAG so a cyclic or unrecorded wait_event
    # can never deadlock heterosim_cpu.
    _ms_streams: Dict[str, List[Dict[str, Any]]] = {}
    for _mk in manifest_kernels:
        _ms_streams.setdefault(str(_mk.get("stream") or "default"), []).append(_mk)
    if len(_ms_streams) > 1 or any(_mk.get("wait_events") for _mk in manifest_kernels):
        _ev_done: set = set()
        _spos: Dict[str, int] = {sn: 0 for sn in _ms_streams}
        _made_prog = True
        while _made_prog:
            _made_prog = False
            for _sn, _sitems in _ms_streams.items():
                while _spos[_sn] < len(_sitems):
                    _cur = _sitems[_spos[_sn]]
                    _we = _cur.get("wait_events") or []
                    if all(e in _ev_done for e in _we):
                        for _re in (_cur.get("record_events") or []):
                            _ev_done.add(_re)
                        _spos[_sn] += 1
                        _made_prog = True
                    else:
                        break
        _stuck = {
            _sn: (_sitems[_spos[_sn]].get("name"), _sitems[_spos[_sn]].get("wait_events"))
            for _sn, _sitems in _ms_streams.items()
            if _spos[_sn] < len(_sitems)
        }
        if _stuck:
            raise RuntimeError(f"Invalid cyclic/unrecorded multi-stream event DAG in lockstep manifest: {_stuck}")

    manifest_path = os.path.join(out_dir, "lockstep_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"gpus": sim_R, "kernels": manifest_kernels}, f, indent=2)

    engine_out_path = os.path.join(out_dir, "lockstep_engine_out.json")
    sim_bin = bin_path or _default_heterosim_bin()
    cmd = [
        sim_bin,
        "--backend", "cpu",
        "--arch", arch_preset,
        "--gpus", str(sim_R),
        "--sym", "0",
        "--fidelity", "cycle" if str(fidelity).lower() == "cycle" else "fast",
        "--lockstep-manifest", manifest_path,
        "--lockstep-out", engine_out_path,
    ]
    if not pure_compute_collapse:
        cmd += ["--fabric-topology", routes_path]
    n_iods = _arch_n_iods(gpu_arch)
    if int(xcds_override or 0) > 0:
        cmd += ["--xcds", str(int(xcds_override))]
    if eff_xcds >= 2:
        cmd += ["--nuna-iods", str(n_iods), "--nuna-port-hash", "2", "--nuna-iod-queue", "1", "--remote-lat-stats", "1"]
    if int(cus_override or 0) > 0:
        cmd += ["--cus", str(int(cus_override))]
    if int(threads or 0) > 0:
        cmd += ["--threads", str(int(threads))]
    if no_cal:
        cmd.append("--no-cal")
    elif cal_file and os.path.isfile(cal_file):
        cmd += ["--cal-file", cal_file]

    from modules.microarch.python.runner import (
        SimulationTimeoutError,
        evict_idle_server_workers,
        resolve_operator_timeout_s,
        run_microarch_cmd,
    )
    # Reap extra idle --server workers spawned during prior concurrent single-op L1 runs
    # before starting a serialized multi-GPU lockstep simulation.
    evict_idle_server_workers()
    eff_timeout = resolve_operator_timeout_s(timeout_sec, env_var="HSIM_LOCKSTEP_TIMEOUT_S")
    sub_env = os.environ.copy()
    sub_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    _prog_re = re.compile(r"^\[lockstep\]\s+(\d+)/(\d+)\s+(\S+)\s+cycle=(\d+)")
    _emit_env_prog = (progress_cb is None and os.environ.get("HETEROSIM_PROGRESS") == "1")
    _stderr_cb: Optional[Callable[[str], None]] = None
    if progress_cb is not None or _emit_env_prog:
        def _on_lockstep_stderr(line: str) -> None:
            m = _prog_re.match(line.strip())
            if not m:
                return
            k_done = int(m.group(1))
            k_tot = max(1, int(m.group(2)))
            k_nm = m.group(3)
            k_cyc = int(m.group(4))
            if progress_cb is not None:
                try:
                    progress_cb(k_done, k_tot, k_nm, k_cyc)
                except Exception:
                    pass
            elif _emit_env_prog:
                try:
                    import sys as _sys
                    _sys.stderr.write(
                        "__HSIM_PROGRESS__ "
                        + json.dumps({
                            "stage": (
                                f"L4 Serving · 多卡跨层锁步 "
                                f"({sim_R}G {phase} tok={batch_tokens} · {k_done}/{k_tot})"
                            ),
                            "graph_region": (
                                f"多卡跨层锁步 ({phase} · {batch_tokens} tok/卡 · {k_done}/{k_tot} {k_nm})"
                            ),
                            "kernel": f"[{k_done}/{k_tot}] {k_nm} (cyc={k_cyc})",
                        }, ensure_ascii=False)
                        + "\n"
                    )
                    _sys.stderr.flush()
                except OSError:
                    pass
        _stderr_cb = _on_lockstep_stderr
    try:
        proc = run_microarch_cmd(
            cmd,
            env=sub_env,
            timeout=(eff_timeout if eff_timeout > 0 else None),
            stderr_line_cb=_stderr_cb,
        )
    except subprocess.TimeoutExpired as exc:
        raise SimulationTimeoutError(
            f"Stage 4e lockstep simulation timed out after {eff_timeout}s "
            f"(gpus={sim_R}/{R}, phase={phase}, batch_tokens={batch_tokens}, kernels={len(specs)})"
        ) from exc
    if proc.returncode != 0 or not os.path.isfile(engine_out_path):
        raise RuntimeError(
            f"heterosim_cpu lockstep failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-800:]}"
        )

    with open(engine_out_path, "r", encoding="utf-8") as f:
        engine_out = json.load(f)
    _dl_wakes = int(engine_out.get("deadlock_guard_wakes", 0) or 0)
    if _dl_wakes > 0:
        raise RuntimeError(
            f"Lockstep simulation triggered deadlock guard ({_dl_wakes} blocked wave wakes) — "
            f"refusing to accept corrupted timing (gpus={sim_R}/{R}, phase={phase}, "
            f"batch_tokens={batch_tokens}, stderr={(proc.stderr or '')[-500:]})"
        )

    perfetto_path = os.path.join(out_dir, "perfetto_lockstep_timeline.json")
    export_lockstep_perfetto(engine_out, perfetto_path)

    report = summarize_lockstep_engine_output(
        engine_out,
        lifted_meta,
        topo_info,
        phase=phase,
        batch_tokens=batch_tokens,
        hidden_dim=hidden_dim,
        gpu_arch=gpu_arch,
        perfetto_path=perfetto_path,
        layers_spec=layers_spec,
        selected_layers=layer_plan,
        skew_factor=skew_factor,
        max_ctas_per_rank=max_ctas_per_rank,
        kv_len=kv_len,
        lockstep_precision=eff_precision,
    )
    try:
        from .comm_timeline import build_stage4e_comm_timeline
        report["comm_blocking_timeline"] = build_stage4e_comm_timeline(report)
    except Exception as exc:
        report["comm_blocking_timeline"] = None
        report["comm_blocking_timeline_error"] = str(exc)
    if pure_compute_collapse:
        report["num_gpus"] = R
        report["sim_gpus"] = 1
        disc = report.get("disclosures")
        if isinstance(disc, dict):
            existing = list(disc.get("entries") or [])
            existing.append(execution_disclosure(
                "L2",
                "l2.lockstep.pure_compute_single_gpu_collapse",
                "approximation",
                f"当前阶段锁步清单无任何 comm/megamoe_fused 算子，已自动按 1 GPU 等价仿真（原 {R} GPUs），L2/MALL 命中率完全一致",
                severity="info",
                direction="uncertain",
                affects=["runtime_speedup", "l2_mall_hit_rate"],
                quantification={"logical_gpus": R, "sim_gpus": 1, "speedup_factor": R},
                source="lockstep_layer.run_lockstep_layer_simulation",
            ))
            report["disclosures"] = summarize_disclosures(existing)
    report["manifest_path"] = manifest_path
    report["tbo_dual_stream"] = bool(tbo_dual_stream)
    report["report_path"] = os.path.join(out_dir, "lockstep_layer_report.json")
    with open(report["report_path"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return report


def extract_lockstep_layer_feedback(report: Dict[str, Any]) -> Dict[str, Any]:
    """Extract pure per-layer-kind closed-loop physics feedback from a Stage 4e lockstep report.

    Captures the two cross-layer physical effects missing from isolated L2/L1 per-kernel simulations:
      1. Continuous multi-GPU barrier arrival skew & finish tail dispersion (`comm` kernels
         where clocks never reset between consecutive kernels/layers).
      2. Continuous cross-kernel / cross-layer L2+MALL cache residency (`l2_mall_hit_rate_pct`
         and `cross_kernel_cache_hit_rate_pct`), which replaces the heuristic `l2_warm_residency`
         discount with zero double-counting.
    """
    if not isinstance(report, dict):
        return {"valid": False, "by_kind": {}}

    kernels = list(report.get("kernels") or [])
    if not kernels:
        return {"valid": False, "by_kind": {}}

    global_ck_hit = max(0.0, min(100.0, float(report.get("cross_kernel_cache_hit_rate_pct", 0.0) or 0.0)))

    # Group kernels by (layer_idx, layer_kind) preserving order
    layer_buckets: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for ke in kernels:
        l_idx = int(ke.get("layer_idx", 0) or 0)
        l_kind = str(ke.get("layer_kind", "moe") or "moe").lower().strip()
        if l_kind in ("tail", "mtp"):
            continue
        if l_kind not in ("dense", "moe"):
            l_kind = "moe"
        layer_buckets.setdefault((l_idx, l_kind), []).append(ke)

    by_kind_raw: Dict[str, List[Dict[str, Any]]] = {}
    prev_comm_finish_skew = 0.0
    for (l_idx, l_kind), klist in sorted(layer_buckets.items()):
        comm_arr_skew = 0.0
        comm_fin_tail = 0.0
        comm_max_dur = 0.0
        comm_med_dur = 0.0
        comp_max_dur = 0.0
        fused_ffn_comm_us = 0.0
        has_fused_mm = False
        l2_h = 0
        ic_h = 0
        hbm_c = 0
        comp_l2_h = 0
        comp_ic_h = 0
        comp_hbm_c = 0
        asym_compute_cta_scale = 1.0
        for ke in klist:
            role = str(ke.get("role", "compute")).lower()
            max_d = max(0.0, float(ke.get("max_dur_us", 0.0) or 0.0))
            med_d = max(0.0, float(ke.get("median_dur_us", max_d) or 0.0))
            min_d = max(0.0, float(ke.get("min_dur_us", med_d) or 0.0))
            arr_s = max(0.0, float(ke.get("arrival_skew_us", 0.0) or 0.0))
            fin_s = max(0.0, float(ke.get("finish_skew_us", 0.0) or 0.0))
            k_sc = max(1.0, float(ke.get("k_tile_scale", 1.0) or 1.0))
            c_sc = max(1.0, float(ke.get("cta_scale", 1.0) or 1.0))
            k_l2 = int(ke.get("l2_hit", 0) or 0)
            k_ic = int(ke.get("ic_hit", 0) or 0)
            k_hbm = int(ke.get("hbm", 0) or 0)
            if bool(ke.get("megamoe_fused", False)) or role == "megamoe_fused":
                has_fused_mm = True
                fused_ffn_comm_us += max_d * k_sc
                inherited_s = min(arr_s, prev_comm_finish_skew)
                compute_induced_s = max(0.0, arr_s - inherited_s)
                comm_arr_skew += inherited_s + compute_induced_s * asym_compute_cta_scale
                comm_fin_tail += max(0.0, max_d - med_d)
                comm_max_dur += max_d
                comm_med_dur += med_d
                prev_comm_finish_skew = fin_s
                asym_compute_cta_scale = 1.0
            elif role == "comm":
                # Only scale skew genuinely introduced by asymmetric compute (e.g. skewed MoE CTAs),
                # never multiply inherited upstream comm finish skew by symmetric compute cta_scale.
                inherited_s = min(arr_s, prev_comm_finish_skew)
                compute_induced_s = max(0.0, arr_s - inherited_s)
                comm_arr_skew += inherited_s + compute_induced_s * asym_compute_cta_scale
                comm_fin_tail += max(0.0, max_d - med_d)
                comm_max_dur += max_d
                comm_med_dur += med_d
                prev_comm_finish_skew = fin_s
                asym_compute_cta_scale = 1.0
            else:
                comp_max_dur += max_d
                comp_asym = ((max_d - med_d) > 0.25) or ((max_d - min_d) > 0.5) or (fin_s > arr_s + 0.5)
                if comp_asym and c_sc > asym_compute_cta_scale:
                    asym_compute_cta_scale = c_sc
                comp_l2_h += k_l2
                comp_ic_h += k_ic
                comp_hbm_c += k_hbm
            l2_h += k_l2
            ic_h += k_ic
            hbm_c += k_hbm
        comp_mem_tot = comp_l2_h + comp_ic_h + comp_hbm_c
        mem_tot = l2_h + ic_h + hbm_c
        if comp_mem_tot > 0:
            layer_hit_pct = 100.0 * float(comp_l2_h + comp_ic_h) / float(comp_mem_tot)
        elif mem_tot > 0:
            layer_hit_pct = 100.0 * float(l2_h + ic_h) / float(mem_tot)
        else:
            layer_hit_pct = global_ck_hit
        by_kind_raw.setdefault(l_kind, []).append({
            "layer_idx": l_idx,
            "comm_arrival_skew_us": comm_arr_skew,
            "comm_finish_tail_us": comm_fin_tail,
            "comm_max_dur_us": comm_max_dur,
            "comm_med_dur_us": comm_med_dur,
            "compute_max_dur_us": comp_max_dur,
            "megamoe_fused_active": has_fused_mm,
            "megamoe_fused_ffn_comm_us": fused_ffn_comm_us,
            "l2_mall_hit_rate_pct": layer_hit_pct,
        })

    by_kind: Dict[str, Dict[str, Any]] = {}
    for l_kind, items in by_kind_raw.items():
        cnt = max(1, len(items))
        tot_arr = sum(x["comm_arrival_skew_us"] for x in items)
        tot_tail = sum(x["comm_finish_tail_us"] for x in items)
        tot_comm_med = sum(x["comm_med_dur_us"] for x in items)
        tot_comm_max = sum(x["comm_max_dur_us"] for x in items)
        tot_comp_max = sum(x["compute_max_dur_us"] for x in items)
        fused_items = [x["megamoe_fused_ffn_comm_us"] for x in items if x["megamoe_fused_active"]]
        mean_hit = sum(x["l2_mall_hit_rate_pct"] for x in items) / float(cnt)
        by_kind[l_kind] = {
            "simulated_layers": len(items),
            "layer_indices": [x["layer_idx"] for x in items],
            "total_comm_arrival_skew_us": round(tot_arr, 4),
            "mean_comm_arrival_skew_us": round(tot_arr / float(cnt), 4),
            "total_comm_finish_tail_us": round(tot_tail, 4),
            "mean_comm_finish_tail_us": round(tot_tail / float(cnt), 4),
            "total_comm_max_dur_us": round(tot_comm_max, 4),
            "mean_comm_med_dur_us": round(tot_comm_med / float(cnt), 4),
            "mean_comm_max_dur_us": round(tot_comm_max / float(cnt), 4),
            "mean_compute_max_dur_us": round(tot_comp_max / float(cnt), 4),
            "megamoe_fused_active": bool(fused_items),
            "mean_megamoe_fused_ffn_comm_us": round(sum(fused_items) / float(len(fused_items)), 4) if fused_items else 0.0,
            "mean_l2_mall_hit_rate_pct": round(mean_hit, 2),
        }

    return {
        "valid": bool(by_kind),
        "phase": str(report.get("phase", "decode")),
        "layers_spec": str(report.get("layers_spec", "representative")),
        "lockstep_precision": str(report.get("lockstep_precision", "exhaustive")),
        "kv_len": int(report.get("kv_len", 2048) or 2048),
        "num_gpus": int(report.get("num_gpus", 0)),
        "total_us": float(report.get("total_us", 0.0) or 0.0),
        "concurrent_overlap_us": float(report.get("concurrent_overlap_us", 0.0) or 0.0),
        "max_arrival_skew_us": float(report.get("max_arrival_skew_us", 0.0) or 0.0),
        "cross_kernel_cache_hit_rate_pct": global_ck_hit,
        "mem_class_telemetry": report.get("mem_class_telemetry"),
        "by_kind": by_kind,
        "full_step_profile": _extract_full_step_profile_from_report(report),
    }


def _arch_eff_hbm_gbs(gpu_arch: str) -> float:
    a = str(gpu_arch or "mi300x").lower()
    if "355" in a or "350" in a or "gfx950" in a:
        return 6800.0
    if "325" in a:
        return 5100.0
    return 4505.0


def reconstruct_kernel_dur_us(
    ke: Dict[str, Any],
    *,
    gpu_arch: str = "mi300x",
    uni_wgs_cap: int = 8,
    phase: str = "decode",
    use_median: bool = False,
) -> float:
    """Reconstruct full-grid / full-K hardware duration (µs) from a lockstep kernel summary.

    Shared by `_extract_full_step_profile_from_report()` and `layer_probe.py` so both
    full-step serving metrics and per-operator probe tables share a single physics-grounded
    duration, including an HBM3 speed-of-light bandwidth floor when standard-mode CTA/K-tile
    scaling (`cta_scale > 1` or `k_tile_scale > 1`) compresses the simulated working grid.
    """
    role = str(ke.get("role", "compute")).lower()
    max_d = max(0.0, float(ke.get("max_dur_us", 0.0) or 0.0))
    med_d = max(0.0, float(ke.get("median_dur_us", max_d) or 0.0))
    if role == "comm":
        if use_median:
            return med_d
        crit_raw = ke.get("critical_dur_us")
        return max(0.0, float(crit_raw)) if crit_raw is not None else max_d

    base_d = med_d if use_median else max_d
    c_sc = max(1.0, float(ke.get("cta_scale", 1.0) or 1.0))
    k_sc = max(1.0, float(ke.get("k_tile_scale", 1.0) or 1.0))
    if c_sc <= 1.001 and k_sc <= 1.001:
        # Exhaustive mode (zero extrapolation): exact C++ wall-clock kernel duration
        return base_d

    arch_s = str(gpu_arch or "mi300x").lower()
    is_cdna4_arch = ("355" in arch_s or "350" in arch_s or "gfx950" in arch_s)
    gpu_cus = 256 if is_cdna4_arch else 304
    v_gran = 8 if is_cdna4_arch else 4

    # 1. Separate kernel launch overhead & fixed prologue/epilogue from steady-state K/KV loop body
    launch_us = min(base_d * 0.5, float(ke.get("launch_overhead_us", 0.0) or 0.0))
    active_us = max(0.0, base_d - launch_us)
    f_loop = max(0.05, min(0.98, float(ke.get("loop_body_frac", 0.75) or 0.75)))
    k_eff_us = active_us * ((1.0 - f_loop) + f_loop * k_sc) if k_sc > 1.001 else active_us

    # 2. Hardware CU wave-quantized CTA reconstruction matching C++ `compute_grid_occupancy()`
    if c_sc > 1.001:
        sim_ctas = int(ke.get("sim_ctas_per_rank", 0) or 0)
        tgt_ctas = int(ke.get("target_ctas_per_rank", 0) or 0)
        if sim_ctas <= 0 or tgt_ctas <= 0:
            sim_ctas = 64
            tgt_ctas = max(sim_ctas, int(round(sim_ctas * c_sc)))
        vg = int(ke.get("vgprs", 0) or 0)
        lds_b = int(ke.get("lds_bytes", 0) or 0)
        wv_cta = max(1, int(ke.get("waves_per_cta", 2) or 2))
        max_w_simd = 8  # 32 waves/CU / 4 SIMDs
        if vg > 0:
            v_alloc = ((vg + v_gran - 1) // v_gran) * v_gran
            max_w_simd = min(max_w_simd, 512 // max(v_gran, v_alloc))
        vg_cap = max(1, (4 * max(1, max_w_simd)) // wv_cta)
        lds_cap = max(1, 65536 // (((lds_b + 255) // 256) * 256)) if lds_b > 0 else 16
        wv_cap = max(1, 32 // wv_cta)
        wgs_cu = max(1, min(max(1, int(uni_wgs_cap)), vg_cap, lds_cap, wv_cap))
        conc_ctas = max(1, gpu_cus * wgs_cu)
        sim_waves = max(1, int(math.ceil(float(sim_ctas) / float(conc_ctas))))
        tgt_waves = max(1, int(math.ceil(float(tgt_ctas) / float(conc_ctas))))
        wave_ratio = float(tgt_waves) / float(sim_waves)
        fill_ratio = max(1.0, float(min(tgt_ctas, conc_ctas)) / float(max(1, sim_ctas)))
        mem_tot_k = max(1, int(ke.get("l2_hit", 0)) + int(ke.get("ic_hit", 0)) + int(ke.get("hbm", 0)))
        hbm_frac = float(int(ke.get("hbm", 0))) / float(mem_tot_k)
        intra_wave_mult = 1.0 + 0.20 * hbm_frac * math.log2(fill_ratio)
        eff_cta_mult = min(c_sc, wave_ratio * intra_wave_mult)
    else:
        eff_cta_mult = 1.0
    eff_d = launch_us + k_eff_us * eff_cta_mult

    # 3. HBM3 speed-of-light bandwidth floor when standard-mode CTA scaling shrinks the grid
    #    inside 1 CU wave on large cold weight/KV streaming kernels (prevents >4.5 TB/s violations).
    ot = str(ke.get("op_type") or "").lower()
    nm = str(ke.get("name") or "").lower()
    eff_hbm_gbs = _arch_eff_hbm_gbs(gpu_arch)
    cold_bytes = 0
    if ot in ("gemm", "bmm", "fmoe", "fmoe_s2") or any(t in nm for t in ("fmoe", "_proj", "lm_head", "bmm")):
        wt_b = int(ke.get("weight_bytes_per_rank", 0) or 0)
        if wt_b <= 0:
            wt_b = int(ke.get("payload_bytes_per_rank", 0) or 0)
        if wt_b > 8 * 1024 * 1024:
            cold_bytes = wt_b
    elif str(phase or "decode").lower() == "decode" and (
        ot in ("mla_attn", "mla_absorb", "gqa_attn")
        or any(t in nm for t in ("mla_core", "paged_attn", "fmha"))
    ):
        kv_b = int(ke.get("kv_ws_bytes_per_rank", 0) or 0)
        if kv_b > 8 * 1024 * 1024:
            cold_bytes = kv_b
    if cold_bytes > 0:
        hbm_floor_us = (float(cold_bytes) / (eff_hbm_gbs * 1e9)) * 1e6
        eff_d = max(eff_d, launch_us + hbm_floor_us)
    return eff_d


def _extract_full_step_profile_from_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Compute per-layer-kind single-truth wall-clock timing & category shares directly from C++ lockstep.

    Accounts for:
      - Multi-stream concurrent overlap (`alt_shared || comm || main`) via true C++ makespan
        `max(max_end_us) - min(min_start_us)` per layer (ZERO heuristic overlap multipliers!).
      - Exact compute reconstruction (`cta_scale * k_tile_scale`, both `1.0` in `exhaustive` mode)
        and comm steady-state scaling (already folded into `max_dur_us`).
      - Tail (`lm_head_proj`, `sampler_verify`) and optional MTP draft timing when present.
    """
    kernels = list(report.get("kernels") or [])
    if not kernels:
        return {"valid": False}

    # Group kernels by (layer_idx, layer_kind)
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for ke in kernels:
        l_idx = int(ke.get("layer_idx", 0) or 0)
        l_kind = str(ke.get("layer_kind", "moe") or "moe").lower().strip()
        groups.setdefault((l_idx, l_kind), []).append(ke)

    arch_s = str(report.get("gpu_arch", "mi300x") or "mi300x").lower()
    phase_s = str(report.get("phase", "decode") or "decode").lower()
    global_max_wv = max((int(k.get("waves_per_cta", 2) or 2) for k in kernels), default=4)
    uni_wgs_cap = max(1, min(16, 32 // max(1, min(32, global_max_wv))))

    kind_layers: Dict[str, List[Dict[str, float]]] = {}
    for (l_idx, l_kind), klist in sorted(groups.items()):
        raw_sum = 0.0
        raw_alt_sum = 0.0
        eff_alt_sum = 0.0
        eff_cats = {"proj": 0.0, "attn": 0.0, "ffn": 0.0, "glue": 0.0, "comm": 0.0, "lm_head": 0.0, "sample": 0.0}
        eff_alt_by_cat = {k: 0.0 for k in eff_cats}
        min_s = min(float(k.get("min_start_us", 0.0) or 0.0) for k in klist)
        max_e = max(float(k.get("max_end_us", 0.0) or 0.0) for k in klist)
        raw_makespan = max(0.0, max_e - min_s)
        comm_arr_skew = 0.0
        comm_fin_tail = 0.0
        for ke in klist:
            role = str(ke.get("role", "compute")).lower()
            stream_s = str(ke.get("stream", "main") or "main").lower()
            cat = str(ke.get("op_category") or _classify_op_step_category(str(ke.get("op_type") or ""), str(ke.get("name") or ""), role))
            if cat not in eff_cats:
                cat = "glue"
            max_d = max(0.0, float(ke.get("max_dur_us", 0.0) or 0.0))
            med_d = max(0.0, float(ke.get("median_dur_us", max_d) or 0.0))
            eff_d = reconstruct_kernel_dur_us(
                ke,
                gpu_arch=arch_s,
                uni_wgs_cap=uni_wgs_cap,
                phase=phase_s,
                use_median=False,
            )
            if role == "comm":
                raw_sum += eff_d
                comm_arr_skew += max(0.0, float(ke.get("arrival_skew_us", 0.0) or 0.0))
                comm_fin_tail += max(0.0, max_d - med_d)
            else:
                raw_sum += max_d
            eff_cats[cat] += eff_d
            if stream_s not in ("main", "default", "comm"):
                raw_alt_sum += max_d
                eff_alt_sum += eff_d
                eff_alt_by_cat[cat] += eff_d

        # Scope multi-stream overlap credit strictly to the concurrent non-main compute stream (e.g., alt_shared
        # running in parallel with MoE comm + routed FFN), using the exact C++ overlap fraction of that stream.
        raw_overlap_us = max(0.0, raw_sum - raw_makespan) if (raw_makespan > 0.0 and raw_makespan < raw_sum) else 0.0
        if raw_alt_sum > 1e-9 and raw_overlap_us > 1e-9:
            alt_ov_ratio = max(0.0, min(1.0, raw_overlap_us / raw_alt_sum))
            overlap_saved = min(eff_alt_sum * alt_ov_ratio, eff_cats["comm"] + max(0.0, eff_cats["ffn"] - eff_alt_by_cat["ffn"]))
        else:
            overlap_saved = 0.0
        if overlap_saved > 0.0 and eff_alt_sum > 1e-9:
            # Credit hidden alt_shared time proportionally back to the exact categories that ran on alt_shared
            # (never subtracting alt_shared glue/quant wait time out of routed FFN!).
            actual_taken = 0.0
            for c_k, alt_v in eff_alt_by_cat.items():
                if alt_v <= 0.0:
                    continue
                share = min(eff_cats[c_k], alt_v, overlap_saved * (alt_v / eff_alt_sum))
                eff_cats[c_k] -= share
                actual_taken += share
            overlap_saved = actual_taken

        kind_layers.setdefault(l_kind, []).append({
            **eff_cats,
            "overlap_saved_us": overlap_saved,
            "comm_arrival_skew_us": comm_arr_skew,
            "comm_finish_tail_us": comm_fin_tail,
            "layer_total_us": sum(eff_cats.values()),
        })

    by_kind_mean: Dict[str, Dict[str, float]] = {}
    for l_kind, items in kind_layers.items():
        cnt = float(max(1, len(items)))
        agg: Dict[str, float] = {"simulated_layers": float(len(items))}
        for field in ("proj", "attn", "ffn", "glue", "comm", "lm_head", "sample", "overlap_saved_us", "comm_arrival_skew_us", "comm_finish_tail_us", "layer_total_us"):
            agg[field] = round(sum(x[field] for x in items) / cnt, 4)
            agg[f"total_{field}"] = round(sum(x[field] for x in items), 4)
        by_kind_mean[l_kind] = agg

    return {
        "valid": bool(by_kind_mean),
        "kv_len_bucket": int(report.get("kv_len", 2048) or 2048),
        "batch_tokens": int(report.get("batch_tokens", 1) or 1),
        "cross_kernel_cache_hit_rate_pct": float(report.get("cross_kernel_cache_hit_rate_pct", 0.0) or 0.0),
        "concurrent_overlap_us": float(report.get("concurrent_overlap_us", 0.0) or 0.0),
        "by_kind": by_kind_mean,
    }


def extract_full_lockstep_step_timing(
    feedback: Dict[str, Any],
    *,
    n_d: int,
    n_m: int,
    kv_len_actual: float = 0.0,
    mtp_k: int = 0,
) -> Dict[str, Any]:
    """Assemble full-model single-truth step breakdown directly from a full-lockstep feedback object.

    Zero isolated single-GPU per-op simulation and zero post-hoc stitching:
      - Dense/MoE layers: either exact sum when all layers were simulated (`simulated_layers == n_k`),
        or `n_k * mean(representative layer)`.
      - Intra-bucket KV adjustment: adjusts the KV-streaming portion of `attn` linearly by
        `kv_len_actual / kv_len_bucket` when `kv_len_actual > 0`.
      - Tail (`lm_head_us`, `sample_us`) & MTP (`mtp_draft_us`) taken directly from the same lockstep run.
    """
    prof = feedback.get("full_step_profile") if isinstance(feedback, dict) else None
    if not isinstance(prof, dict) or not prof.get("valid"):
        return {"valid": False}

    bk = prof.get("by_kind") or {}
    n_d_eff = max(0, int(n_d))
    n_m_eff = max(0, int(n_m))

    kv_bucket = max(1.0, float(prof.get("kv_len_bucket", 2048) or 2048))
    kv_ratio = (max(64.0, float(kv_len_actual)) / kv_bucket) if (kv_len_actual and kv_len_actual > 0.0) else 1.0
    # Clamp intra-bucket KV scaling safely; fixed attention setup (~15%) does not scale with kv_len
    kv_attn_mult = 0.15 + 0.85 * max(0.2, min(4.0, kv_ratio))

    tot = {"proj": 0.0, "attn": 0.0, "ffn": 0.0, "glue": 0.0, "comm": 0.0}
    overlap_saved_total = 0.0
    skew_total = 0.0

    for kind_name, n_k in (("dense", n_d_eff), ("moe", n_m_eff)):
        if n_k <= 0:
            continue
        k_prof = bk.get(kind_name) or bk.get("moe") or bk.get("dense")
        if not isinstance(k_prof, dict):
            continue
        sim_cnt = int(round(float(k_prof.get("simulated_layers", 0) or 0)))
        use_exact_sum = (sim_cnt == n_k and sim_cnt > 0)
        for cat in ("proj", "attn", "ffn", "glue", "comm"):
            val = float(k_prof.get(f"total_{cat}", 0.0)) if use_exact_sum else (n_k * float(k_prof.get(cat, 0.0)))
            if cat == "attn":
                val *= kv_attn_mult
            tot[cat] += val
        ov_v = float(k_prof.get("total_overlap_saved_us", 0.0)) if use_exact_sum else (n_k * float(k_prof.get("overlap_saved_us", 0.0)))
        sk_v = float(k_prof.get("total_comm_arrival_skew_us", 0.0)) if use_exact_sum else (n_k * float(k_prof.get("comm_arrival_skew_us", 0.0)))
        overlap_saved_total += ov_v
        skew_total += sk_v

    tail_p = bk.get("tail") if isinstance(bk.get("tail"), dict) else {}
    lm_head_us = float(tail_p.get("total_lm_head", 0.0) or 0.0) + float(tail_p.get("total_proj", 0.0) or 0.0)
    sample_us = float(tail_p.get("total_sample", 0.0) or 0.0) + float(tail_p.get("total_glue", 0.0) or 0.0)

    mtp_p = bk.get("mtp") if isinstance(bk.get("mtp"), dict) else {}
    one_mtp_us = float(mtp_p.get("layer_total_us", 0.0) or 0.0)
    if one_mtp_us > 0.0 and mtp_p.get("attn", 0.0):
        one_mtp_us += float(mtp_p["attn"]) * (kv_attn_mult - 1.0)
    mtp_draft_us = max(0, int(mtp_k)) * one_mtp_us

    return {
        "valid": True,
        "tot_proj": round(tot["proj"], 4),
        "tot_attn": round(tot["attn"], 4),
        "tot_ffn": round(tot["ffn"], 4),
        "tot_glue": round(tot["glue"], 4),
        "tot_comm": round(tot["comm"], 4),
        "lm_head_us": round(lm_head_us, 4),
        "sample_us": round(sample_us, 4),
        "mtp_draft_us": round(mtp_draft_us, 4),
        "multi_stream_saved_us": round(overlap_saved_total, 4),
        "lockstep_skew_us": round(skew_total, 4),
        "cross_kernel_hit_rate_pct": round(float(prof.get("cross_kernel_cache_hit_rate_pct", 0.0) or 0.0), 2),
        "mem_class_telemetry": feedback.get("mem_class_telemetry"),
        "source": "unified_full_lockstep_single_truth",
    }


def apply_lockstep_closed_loop_to_step(
    *,
    d_layer: Dict[str, Any],
    m_layer: Dict[str, Any],
    n_d: int,
    n_m: int,
    feedback: Dict[str, Any],
    l2_discount_coeff: float = 0.18,
    l2_discount_cap: float = 0.25,
) -> Dict[str, Any]:
    """Apply unified Stage 4e continuous lockstep feedback to L4 step layer totals with ZERO double-counting.

    Rules (double-counting guard & Direction B single-truth comm):
      - Only layer kinds (`dense` / `moe`) actually covered by Stage 4e are modified; uncovered kinds keep baseline.
      - On covered layer kinds:
        1. Strip heuristic `l2_warm_saved_us` and apply C++-measured L2/MALL hit rate (preserving genuine `0.0%`).
        2. If `megamoe_fused_active=True` on MoE, replace FFN+Comm wholesale into `tot_ffn`, keeping only any
           uncovered auxiliary comm (`uncovered_comm_us`) in `tot_comm` so MoE comm is never double-counted.
        3. If `layer['comm_skipped_for_lockstep']` is True (full-cycle skipped redundant strict per-op comm),
           use Stage 4e's directly measured C++ collective duration (`mean_comm_max_dur_us` / `total_comm_max_dur_us`)
           scaled by TBO overlap factor, plus `uncovered_comm_us` (e.g. QuickReduce codec + barrier).
        4. Otherwise (legacy/direct caller where strict per-op `layer['comm'] > 0` is already present),
           add C++-measured continuous barrier arrival skew + 0.5x finish tail scaled by TBO overlap.
    """
    n_d_eff = max(0, int(n_d))
    n_m_eff = max(0, int(n_m))

    base_proj = n_d_eff * float(d_layer.get("proj", 0.0) or 0.0) + n_m_eff * float(m_layer.get("proj", 0.0) or 0.0)
    base_attn = n_d_eff * float(d_layer.get("attn", 0.0) or 0.0) + n_m_eff * float(m_layer.get("attn", 0.0) or 0.0)
    base_ffn = n_d_eff * float(d_layer.get("ffn", 0.0) or 0.0) + n_m_eff * float(m_layer.get("ffn", 0.0) or 0.0)
    base_glue = n_d_eff * float(d_layer.get("glue", 0.0) or 0.0) + n_m_eff * float(m_layer.get("glue", 0.0) or 0.0)
    base_comm = n_d_eff * float(d_layer.get("comm", 0.0) or 0.0) + n_m_eff * float(m_layer.get("comm", 0.0) or 0.0)
    base_l2_saved = (
        n_d_eff * float(d_layer.get("l2_warm_saved_us", 0.0) or 0.0)
        + n_m_eff * float(m_layer.get("l2_warm_saved_us", 0.0) or 0.0)
    )
    base_total = base_proj + base_attn + base_ffn + base_glue + base_comm

    if not isinstance(feedback, dict) or not feedback.get("valid"):
        return {
            "applied": False,
            "tot_proj": base_proj,
            "tot_attn": base_attn,
            "tot_ffn": base_ffn,
            "tot_glue": base_glue,
            "tot_comm": base_comm,
            "tot_l2_saved_us": base_l2_saved,
            "heuristic_l2_stripped_us": 0.0,
            "lockstep_l2_saved_us": 0.0,
            "lockstep_skew_added_us": 0.0,
            "lockstep_delta_us": 0.0,
            "lockstep_delta_pct": 0.0,
            "covered_dense_layers": 0,
            "covered_moe_layers": 0,
            "cross_kernel_hit_rate_pct": 0.0,
            "comm_source": "baseline_strict",
        }

    by_kind = feedback.get("by_kind") or {}
    global_ck_hit = max(0.0, min(100.0, float(feedback.get("cross_kernel_cache_hit_rate_pct", 0.0) or 0.0)))
    disc_coeff = max(0.0, float(l2_discount_coeff))
    disc_cap = max(0.0, min(0.5, float(l2_discount_cap)))

    tot_ffn = base_ffn
    tot_glue = 0.0
    tot_comm = 0.0
    tot_l2_saved = 0.0
    heuristic_l2_stripped = 0.0
    lockstep_l2_saved = 0.0
    lockstep_skew_added = 0.0
    moe_ffn_comm_source = "stage4e_unified_lockstep"
    comm_source = "stage4e_unified_lockstep"
    megamoe_fused_replaced_us = 0.0
    uncovered_comm_preserved_us = 0.0
    covered_d = 0
    covered_m = 0
    tbo_scale_source = "tbo_disabled"

    for kind_name, layer, n_k in (("dense", d_layer, n_d_eff), ("moe", m_layer, n_m_eff)):
        if n_k <= 0:
            continue
        k_glue = float(layer.get("glue", 0.0) or 0.0)
        k_comm = float(layer.get("comm", 0.0) or 0.0)
        k_uncovered = max(0.0, float(layer.get("uncovered_comm_us", 0.0) or 0.0))
        k_comm_skipped = bool(layer.get("comm_skipped_for_lockstep", False))
        k_has_collective = bool(layer.get("has_collective_comm", k_comm > 0.0 or k_comm_skipped))
        k_ffn = float(layer.get("ffn", 0.0) or 0.0)
        k_heur_l2 = float(layer.get("l2_warm_saved_us", 0.0) or 0.0)
        k_fb = by_kind.get(kind_name)

        if not isinstance(k_fb, dict):
            tot_glue += n_k * k_glue
            tot_comm += n_k * k_comm
            tot_l2_saved += n_k * k_heur_l2
            continue

        if kind_name == "dense":
            covered_d = n_k
        else:
            covered_m = n_k

        # 1. Strip heuristic L2 warm bonus and apply C++-measured continuous L2/MALL residency
        #    Explicit `is not None` guard so genuine 0.0% hit rate never falls back to global_ck_hit.
        heuristic_l2_stripped += n_k * k_heur_l2
        glue_unwarmed = max(0.0, k_glue + k_heur_l2)
        raw_hit = k_fb.get("mean_l2_mall_hit_rate_pct")
        hit_pct = float(raw_hit) if raw_hit is not None else global_ck_hit
        hit_frac = max(0.0, min(1.0, hit_pct / 100.0))
        real_l2_save_per_layer = glue_unwarmed * min(disc_cap, disc_coeff * hit_frac)
        new_glue_per_layer = max(0.0, glue_unwarmed - real_l2_save_per_layer)
        tot_glue += n_k * new_glue_per_layer
        tot_l2_saved += n_k * real_l2_save_per_layer
        lockstep_l2_saved += n_k * real_l2_save_per_layer

        # 2. Direct replacement for FlyDSL MegaMoE v2 fused stages (FFN + Comm replaced wholesale)
        if (
            kind_name == "moe"
            and bool(k_fb.get("megamoe_fused_active", False))
            and float(k_fb.get("mean_megamoe_fused_ffn_comm_us", 0.0) or 0.0) > 0.0
        ):
            fused_tot = n_k * float(k_fb["mean_megamoe_fused_ffn_comm_us"])
            tot_ffn = max(0.0, tot_ffn - n_k * k_ffn) + fused_tot
            moe_ffn_comm_source = "cpp_megamoe_v2_fused_direct"
            megamoe_fused_replaced_us = round(fused_tot, 4)
            tbo_scale_source = "megamoe_fused_direct"
            if k_uncovered > 0.0:
                tot_comm += n_k * k_uncovered
                uncovered_comm_preserved_us += n_k * k_uncovered
            continue

        # Resolve TBO overlap scale factor
        if bool(layer.get("tbo_active", False)):
            _meas_tbo = k_fb.get("tbo_measured_skew_scale")
            if _meas_tbo is not None and float(_meas_tbo) > 0.0:
                tbo_scale = max(0.25, min(1.0, float(_meas_tbo)))
                tbo_scale_source = "cpp_dual_stream_measured"
            else:
                tbo_scale = 0.5
                tbo_scale_source = "heuristic_half_overlap"
        else:
            tbo_scale = 1.0
            tbo_scale_source = "tbo_disabled"

        sim_cnt = int(k_fb.get("simulated_layers", 0) or 0)
        if sim_cnt == n_k and sim_cnt > 0:
            raw_skew_total = (
                float(k_fb.get("total_comm_arrival_skew_us", 0.0) or 0.0)
                + 0.5 * float(k_fb.get("total_comm_finish_tail_us", 0.0) or 0.0)
            )
            direct_comm_total = float(k_fb.get("total_comm_max_dur_us", 0.0) or 0.0)
        else:
            raw_skew_total = n_k * (
                float(k_fb.get("mean_comm_arrival_skew_us", 0.0) or 0.0)
                + 0.5 * float(k_fb.get("mean_comm_finish_tail_us", 0.0) or 0.0)
            )
            direct_comm_total = n_k * float(k_fb.get("mean_comm_max_dur_us", 0.0) or 0.0)

        # 3. Direction B unified Stage 4e direct comm mode (when StepOracle skipped duplicate strict comm)
        if k_comm_skipped and k_has_collective and direct_comm_total > 0.0:
            skew_added = max(0.0, raw_skew_total * tbo_scale)
            lockstep_skew_added += skew_added
            measured_comm = max(0.0, direct_comm_total * tbo_scale)
            tot_comm += measured_comm + n_k * k_uncovered
            uncovered_comm_preserved_us += n_k * k_uncovered
            comm_source = "stage4e_direct_measured"
        elif k_comm > 0.0:
            skew_added = max(0.0, raw_skew_total * tbo_scale)
            lockstep_skew_added += skew_added
            tot_comm += n_k * k_comm + skew_added
            comm_source = "l2_oracle_plus_lockstep_skew"
        else:
            tot_comm += n_k * k_comm if k_comm > 0.0 else 0.0

    applied = (covered_d + covered_m) > 0
    new_total = base_proj + base_attn + tot_ffn + tot_glue + tot_comm
    delta_us = new_total - base_total
    delta_pct = (100.0 * delta_us / base_total) if base_total > 1e-9 else 0.0

    return {
        "applied": applied,
        "tot_proj": base_proj,
        "tot_attn": base_attn,
        "tot_ffn": tot_ffn,
        "tot_glue": tot_glue,
        "tot_comm": tot_comm,
        "tot_l2_saved_us": tot_l2_saved,
        "heuristic_l2_stripped_us": round(heuristic_l2_stripped, 4),
        "lockstep_l2_saved_us": round(lockstep_l2_saved, 4),
        "lockstep_skew_added_us": round(lockstep_skew_added, 4),
        "lockstep_delta_us": round(delta_us, 4),
        "lockstep_delta_pct": round(delta_pct, 4),
        "covered_dense_layers": covered_d,
        "covered_moe_layers": covered_m,
        "cross_kernel_hit_rate_pct": round(global_ck_hit, 2),
        "tbo_scale_source": tbo_scale_source,
        "moe_ffn_comm_source": moe_ffn_comm_source,
        "comm_source": comm_source,
        "megamoe_fused_replaced_us": megamoe_fused_replaced_us,
        "uncovered_comm_preserved_us": round(uncovered_comm_preserved_us, 4),
    }


def run_g3_sensitivity_sweep(
    *,
    out_dir: str,
    num_gpus: int = 4,
    gpus_per_node: int = 8,
    gpu_arch: str = "mi300x",
    batch_tokens: int = 16,
    hidden_dim: int = 7168,
    phase: str = "decode",
    fidelity: str = "fast",
    xcds_override: int = 1,
    cus_override: int = 2,
    max_ctas_per_rank: int = 2,
    skew_low: float = 1.0,
    skew_nominal: float = 1.45,
    skew_high: float = 2.0,
    include_flush_l2: bool = True,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """Run real C++ `heterosim_cpu` lockstep perturbations to measure a G3 sensitivity envelope."""
    os.makedirs(out_dir, exist_ok=True)
    common = dict(
        num_gpus=num_gpus, gpus_per_node=gpus_per_node, gpu_arch=gpu_arch,
        batch_tokens=batch_tokens, hidden_dim=hidden_dim, phase=phase,
        fidelity=fidelity, xcds_override=xcds_override, cus_override=cus_override,
        max_ctas_per_rank=max_ctas_per_rank, timeout_sec=timeout_sec,
    )
    rep_nom = run_lockstep_layer_simulation(
        out_dir=os.path.join(out_dir, "nominal"), skew_factor=skew_nominal, **common
    )
    rep_lo = run_lockstep_layer_simulation(
        out_dir=os.path.join(out_dir, "skew_low"), skew_factor=skew_low, **common
    )
    rep_hi = run_lockstep_layer_simulation(
        out_dir=os.path.join(out_dir, "skew_high"), skew_factor=skew_high, **common
    )
    sweep: Dict[str, Any] = {
        "nominal_us": float(rep_nom.get("total_us", 0.0) or 0.0),
        "skew_low_us": float(rep_lo.get("total_us", 0.0) or 0.0),
        "skew_high_us": float(rep_hi.get("total_us", 0.0) or 0.0),
    }
    if include_flush_l2:
        layer_plan = resolve_lockstep_layer_plan("representative")
        specs = build_default_layer_kernels(
            num_gpus=num_gpus, batch_tokens=batch_tokens, hidden_dim=hidden_dim,
            phase=phase, skew_factor=skew_nominal, gpu_arch=gpu_arch,
            max_ctas_per_rank=max_ctas_per_rank, layer_plan=layer_plan,
        )
        cold_specs = [dict(sp, flush_l2=True) for sp in specs]
        rep_cold = run_lockstep_layer_simulation(
            out_dir=os.path.join(out_dir, "flush_l2_true"),
            skew_factor=skew_nominal,
            kernel_specs=cold_specs,
            **common,
        )
        sweep["flush_l2_true_us"] = float(rep_cold.get("total_us", 0.0) or 0.0)

    env = build_g3_sensitivity_envelope(
        rep_nom.get("disclosures"),
        nominal_latency_ms=sweep["nominal_us"] / 1000.0,
        sweep_results=sweep,
    )
    sweep["envelope"] = env
    return sweep

