"""
modules/kernel_isa/src/ptr_taint.py — Orthogonal Memory Space & PTE Attribution for AMDGPU `.co` Binaries.

Replaces the legacy `sc0/sc1 == peer` heuristic with an industry-standard, hardware-faithful
**Orthogonal Dual-Tagging + 4-Tier Pointer Provenance** architecture:

  Dimension 1 (ISA Cache/Coherence Modifiers — untouched from `.co` binary):
    `isa_mods`: exact subset of `("sc0", "sc1", "nt")` decoded from hardware instruction bits.
    NEVER fabricated or overwritten to mark peer accesses.

  Dimension 2 (Memory Space / Page-Table PTE Attributes — determined by Pointer Provenance):
    `region_role`: `symm_data` | `flag_sync` | `ring_buf` | `local_act` | `local_weight` | `local_meta` | `unresolved`
    `mem_domain`:  `local` | `xgmi` | `rdma` | `host`
    `pte_mtype`:   `rw` (local WB) | `cc` (local coherent WT) | `nc` (remote coarse-grain) | `uc` (remote fine-grain uncached)
    `vc`:          `bulk` (data plane) | `lat` (control/sync plane)

  4-Tier Provenance Hierarchy (highest authority wins, zero silent guessing):
    T1_dyn_va           — Dynamic VA range table lookup (rocprofv3 / hipIpc / MemRegion map)
    T2_dwarf_taint      — DWARF `.debug_info` struct field offsets + kernarg forward register taint
    T3_kernarg_taint    — HSACO `.note` `.args` offsets + AMDGPU `s[0:1]` forward register taint
    T4_pattern_inferred — Multi-feature stripped-binary inference (pointer-chasing, direction,
                          spin-wait CFG; explicitly tagged `confidence="low"` for disclosure)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .hsaco_meta import parse_hsaco_metadata


# ---------------------------------------------------------------------------
# Canonical 7+1 Memory Semantic Classes (`mem_class` 3-bit IDs matching L1 C++)
# ---------------------------------------------------------------------------
MEM_CLASS_IDS: Dict[str, int] = {
    "act": 0,
    "weight": 1,
    "moe_weight": 2,
    "kv_cache": 3,
    "meta_scale": 4,
    "symm_data": 5,
    "symm_flag": 6,
    "host_io": 7,
}
MEM_CLASS_NAMES: Tuple[str, ...] = (
    "act",
    "weight",
    "moe_weight",
    "kv_cache",
    "meta_scale",
    "symm_data",
    "symm_flag",
    "host_io",
)


def region_role_to_mem_class(region_role: str, mem_domain: str = "local") -> str:
    """Map `(region_role, mem_domain)` deterministically to canonical 3-bit `mem_class`."""
    role = str(region_role or "").lower().strip()
    dom = str(mem_domain or "local").lower().strip()
    if dom == "host" or role in ("host_io", "host_pinned", "pinned"):
        return "host_io"
    if role in ("flag_sync", "symm_flag", "sync_flag"):
        return "symm_flag" if dom in ("xgmi", "rdma") else "meta_scale"
    if role in ("symm_data", "ring_buf") or dom in ("xgmi", "rdma"):
        return "symm_data"
    if role in ("kv_cache", "kv_cache_pool", "kv", "paged_kv"):
        return "kv_cache"
    if role in ("moe_weight", "local_moe_weight", "expert_weight"):
        return "moe_weight"
    if role in ("weight", "local_weight"):
        return "weight"
    if role in ("meta_scale", "local_meta", "scale", "scales", "page_table", "routing_meta", "scratch_stack"):
        return "meta_scale"
    return "act"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemAttribution:
    pc: int
    op: str                     # "LD" | "ST" | "ASYNC" | "ATOMIC"
    region_role: str            # symm_data | flag_sync | ring_buf | local_act | local_weight | moe_weight | kv_cache | meta_scale | local_meta | host_io | unresolved
    mem_domain: str             # local | xgmi | rdma | host
    pte_mtype: str              # rw | cc | nc | uc
    isa_mods: Tuple[str, ...]   # exact untouched ISA mods from binary: (), ("nt",), ("sc0",), ("sc1",), ...
    vc: str                     # bulk | lat
    tier: str                   # T1_callstack_va | T1_dyn_va | T2_dwarf_taint | T2_scratch_stack | T3_kernarg_taint | T4_pattern_inferred
    confidence: str             # high | medium | low
    source_arg: str = ""        # e.g. "intraNodeTokBufs", "GPU_DATA_ADDR", "RESI_IN", "K", "G"
    deref_depth: int = 0        # 0 = direct ptr, >=1 = pointer-table indirection
    remote_frac: float = 0.0    # 1.0 = pure remote, 0.0 = pure local, (0,1) = mixed

    @property
    def mem_class(self) -> str:
        return region_role_to_mem_class(self.region_role, self.mem_domain)

    @property
    def mem_class_id(self) -> int:
        return MEM_CLASS_IDS.get(self.mem_class, 0)

    @property
    def is_peer_data(self) -> bool:
        return self.region_role in ("symm_data", "ring_buf") and self.mem_domain in ("xgmi", "rdma")

    @property
    def is_peer_sync(self) -> bool:
        return self.region_role == "flag_sync" and self.mem_domain in ("xgmi", "rdma")

    @property
    def is_peer(self) -> bool:
        return self.is_peer_data or self.is_peer_sync

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["isa_mods"] = list(self.isa_mods)
        d["mem_class"] = self.mem_class
        d["mem_class_id"] = self.mem_class_id
        d["is_peer_data"] = self.is_peer_data
        d["is_peer_sync"] = self.is_peer_sync
        return d


@dataclass(frozen=True)
class _TaintTag:
    role: str        # symm_data | flag_sync | ring_buf | local_act | local_weight | local_meta | anon_ptr
    domain: str      # local | xgmi | rdma | host
    mtype: str       # rw | cc | nc | uc
    arg_name: str
    tier: str        # T1_callstack_va | T2_dwarf_taint | T2_scratch_stack | T3_kernarg_taint | T4_pattern_inferred
    deref: int = 0
    remote_frac_hint: float = -1.0  # >=0 when peer-table self/peer split is known from unified probe


def _bump_tag_deref(t: _TaintTag) -> _TaintTag:
    return _TaintTag(
        t.role, t.domain, t.mtype, t.arg_name, t.tier,
        min(4, t.deref + 1), t.remote_frac_hint,
    )


# ---------------------------------------------------------------------------
# Semantic classifier for kernarg / DWARF struct field names
# ---------------------------------------------------------------------------
def classify_symbol_field_semantics(
    name: str,
    type_hint: str = "",
    value_kind: str = "",
    address_space: str = "",
    kernel_hint: str = "",
) -> Optional[Tuple[str, str, str]]:
    """Map a kernarg or DWARF struct member name to `(region_role, mem_domain, pte_mtype)`.

    Covers BOTH communication kernels (MoRI / FlyDSL / CustomAR / QuickAR / RCCL) AND
    compute kernels (AITER FP8/BF16/I8/F4 GEMM, FMoE, MLA/FMHA/PagedAttn, RMSNorm, RoPE,
    Quant, TopK, Activation, Sampler).

    Returns `None` for pure scalar parameters (dimensions, flags, loop counts, indices) so
    scalars never pollute pointer taint sets.
    """
    raw = str(name or "").strip()
    low = raw.lower()
    tlow = str(type_hint or "").lower()
    vk = str(value_kind or "").lower()
    aspace = str(address_space or "").lower()
    khint = str(kernel_hint or "").lower()
    is_ptr_arg = (vk == "global_buffer") or (aspace == "global")

    if not raw:
        return None
    if low.startswith("hidden_") or vk.startswith("hidden_"):
        return None

    # Pure scalar config/count/dim fields — explicitly excluded from pointer taint
    if not is_ptr_arg and low in (
        "config", "n", "m", "k", "gpu_id", "rank", "nranks", "world_size", "stride",
        "stride_gpu", "epsilon", "tgs", "loop_cnt", "batch", "hidden_dim", "topk",
        "replaymode", "rdmablocknum", "curranknumtoken", "fp8blockwisecombinescaledim",
        "blocksize", "num_tokens", "num_experts", "max_tokens", "flag_value", "epoch",
        "ndim", "pa", "pb", "pc", "ks", "scale_m", "scale_n", "scale_k", "dim", "hdim",
        "eprt", "sclg", "mblk", "qs", "bs", "cs", "scalar", "seq_len", "seqs", "ts",
        "hs", "gqa", "k_seqs", "k_hs", "k_bs", "msk_opt", "splitk", "group_size",
    ):
        return None
    if not is_ptr_arg and re.search(r"(?:dim|size|count|cnt|num|stride|mode|step|offset|shift|eps|epsilon|alpha|beta)$", low) and not any(
        tok in low for tok in ("memobj", "buf", "ptr", "addr", "sig", "flag", "barrier", "counter", "map", "table", "recv", "send", "cache", "scale")
    ):
        return None

    # Detect domain hints first (inter-node RDMA vs intra-node xGMI vs host PCIe)
    is_internode = any(tok in low for tok in ("internode", "inter_node", "rdma", "nic", "roce", "rkey", "peer_rkey", "qp"))
    is_host = any(tok in low for tok in ("host", "pinned", "pcie", "cpu_"))

    # 1. Explicitly LOCAL grid barriers / local counters / local maps (crucial: these often use sc0/sc1
    #    for intra-GPU cross-XCD visibility, and MUST NOT be misclassified as cross-GPU xGMI traffic!)
    if any(tok in low for tok in (
        "dispatchgridbarrier", "combinegridbarrier", "gridbarrier", "grid_barrier",
        "localpe", "local_pe", "destpetokencounter", "destnodetokencounter",
        "blockflagcounter", "totalrecvtokennum", "crossdevicebarrierflag",
        "dispreceiveridxmap", "dispsenderidxmap", "destpetokenidxmap", "srcpetokenidxmap",
        "dispdesttokidmap", "disptokidtosrctokidlocal", "internodedispdesttokidmap",
        "internodedispsendmap", "tokenindices", "token_indices",
    )):
        return ("local_meta", "local", "cc")

    # 2. Cross-device symmetric sync / barrier / signal / atomic flag objects
    if any(tok in low for tok in (
        "crossdevicebarrier", "sendatomicsignal", "recvtokennummemobj", "sendtokennummemobj",
        "noderecvtokennummemobj", "internodechunkflag", "internodeblocksbarrier",
        "disptokoffsetmemobj", "disptokidtosrctokidmemobj",
    )) or (
        any(tok in low for tok in ("_sig", "sig_", "gpu_0_sig", "signal", "flag_region", "sync_flag", "ipc_flag", "peer_flag"))
        and "local" not in low
    ):
        dom = "rdma" if is_internode else "xgmi"
        return ("flag_sync", dom, "uc")

    # 3. Ring / FIFO / proxy communication buffers
    if any(tok in low for tok in ("ring_buf", "ringbuf", "fifo", "mailbox", "proxy_buf", "channel_buf")):
        dom = "rdma" if is_internode else "xgmi"
        return ("ring_buf", dom, "nc")

    # 4. Cross-GPU symmetric data buffers (MoRI SymmMemObj / intraNodeTokBufs / GPU_DATA_ADDR / IPC / peerPtrs)
    if (
        "symmmemobj" in tlow
        or "memobj" in low
        or "shmem" in low
        or any(tok in low for tok in (
            "intranodetokbuf", "internodetokbuf", "internodev1tokbuf",
            "gpu_data_addr", "symm", "peer_ptr", "peerptr", "ipc_ptr", "ipc_buf",
            "recv_buffer", "recv_buf", "send_buf", "comm_buf", "win_base", "winbase",
            "allreduce_buf", "scratch_peer", "peer_buf", "p2p_buf",
        ))
    ):
        dom = "rdma" if is_internode else ("host" if is_host else "xgmi")
        # Bulk token/data buffers on CDNA3 xGMI use coarse-grain NC (or UC for small allreduce IPC)
        mtype = "uc" if any(tok in low for tok in ("gpu_data_addr", "allreduce", "ipc")) else "nc"
        return ("symm_data", dom, mtype)

    # 5. Compute Kernel Family-Specific Pointer Semantics (AITER hand-ASM & CK/Triton)
    is_fmoe_k = any(k in khint for k in ("fmoe", "moe_gemm", "moe_ck2stages", "moe_stage"))
    is_attn_k = any(k in khint for k in ("mla_", "fmha", "fwd_hd", "bwd_hd", "mha_", "pa_", "paged_attn", "flash_attn", "concat_and_cache", "reshape_and_cache"))
    is_gemm_k = any(k in khint for k in ("gemm", "flatmm", "matmul", "bmm")) and not is_fmoe_k

    if is_ptr_arg:
        if is_fmoe_k:
            if low in ("g", "u", "d", "w1", "w2", "w_gate", "w_up", "w_down", "gu", "down"):
                return ("moe_weight", "local", "rw")
            if low in ("xq", "gq", "dq", "uq", "smq", "stp", "sw", "sep", "s_a", "s_b", "sa", "sb"):
                return ("meta_scale", "local", "cc")
            if low in ("o", "x", "out", "inp", "a", "c"):
                return ("local_act", "local", "rw")
        elif is_attn_k:
            if low in ("k", "v", "kv", "k_cache", "v_cache", "kv_cache", "k_ptr", "v_ptr", "kv_ptr"):
                return ("kv_cache", "local", "rw")
            if low in ("bt", "cl", "kq", "vq", "qq", "qt", "st", "rp", "lse", "seq_lens", "block_table", "page_table"):
                return ("meta_scale", "local", "cc")
            if low in ("o", "q", "r", "out", "q_ptr", "o_ptr"):
                return ("local_act", "local", "rw")
        elif is_gemm_k:
            if low in ("b", "w", "b_ptr", "w_ptr", "bias", "weight", "weights"):
                return ("local_weight", "local", "rw")
            if low in ("sa", "sb", "s_a", "s_b", "scale_a", "scale_b", "a_scale", "b_scale"):
                return ("meta_scale", "local", "cc")
            if low in ("a", "c", "d", "x", "y", "a_ptr", "c_ptr", "d_ptr", "out", "inp"):
                return ("local_act", "local", "rw")

    # 6. General Paged KV Cache tensors
    if any(tok in low for tok in ("kv_cache", "k_cache", "v_cache", "key_cache", "value_cache", "kv_buffer", "kv_pool")):
        return ("kv_cache", "local", "rw")

    # 7. MoE Expert Weight tensors
    if any(tok in low for tok in ("moe_weight", "expert_weight", "w1_expert", "w2_expert")) or (
        is_fmoe_k and any(tok in low for tok in ("weight", "w1", "w2", "gate_up", "down_proj"))
    ):
        return ("moe_weight", "local", "rw")

    # 8. Local weight tensors
    if any(tok in low for tok in ("weight_in", "weights_in", "w_ptr", "weight_ptr", "w1", "w2", "gate_up", "down_proj", "bias_in", "gamma", "norm_w", "rms_w", "router_w", "lm_head")):
        return ("local_weight", "local", "rw")

    # 9. Meta / Scale / Routing / Page-Table buffers (compact high-L1/L2 reuse)
    if any(tok in low for tok in (
        "scale_a", "scale_b", "a_scale", "b_scale", "x_scale", "w_scale", "k_scale", "v_scale",
        "scalesbuf", "xscale_in", "yscale", "smooth_scale", "block_table", "page_table",
        "slot_mapping", "kv_indptr", "kv_indices", "qo_indptr", "cu_seqlens", "context_lens",
        "sorted_token_ids", "sorted_weights", "sorted_expert_ids", "topk_ids", "topk_weights",
        "num_valid_ids", "cos_sin", "positions", "reduce_indptr", "partial_lse", "lse",
    )):
        return ("meta_scale", "local", "cc")

    # 10. Local activation / token / residual buffers
    if any(tok in low for tok in (
        "inptokenbuf", "outtokenbuf", "weightsbuf", "resi_in", "residual",
        "input", "output", "inp_", "out_", "src_buf", "dst_buf", "hidden", "act_", "logits",
    )):
        return ("local_act", "local", "rw")

    # 11. Generic global_buffer pointer without peer naming -> local activation by default
    if is_ptr_arg or any(tok in low for tok in ("ptr", "addr", "buf")):
        if is_host:
            return ("host_io", "host", "uc")
        return ("local_act", "local", "rw")

    return None


# ---------------------------------------------------------------------------
# Tier 2: DWARF struct field offset table extraction (cached per .co)
# ---------------------------------------------------------------------------
_DWARF_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def _extract_dwarf_struct_offsets(co_path: str) -> Dict[str, Any]:
    """Parse DWARF `.debug_info` struct members (byte offset ranges) and inlined function hints.

    Uses `readelf --debug-dump=info` when available (standard on Linux, ~50–150 ms per `.co`,
    cached by `(abspath, mtime_ns, size)`). Returns:
      - `structs`: `{struct_name: [(start_off, end_off, member_name, type_hint), ...]}`
      - `arg_structs`: list of candidate kernarg struct names (largest/most relevant first)
      - `has_dwarf`: bool
    """
    ap = os.path.abspath(co_path)
    try:
        st = os.stat(ap)
        ckey = (ap, st.st_mtime_ns, st.st_size)
    except OSError:
        return {"has_dwarf": False, "structs": {}, "arg_structs": []}

    if ckey in _DWARF_CACHE:
        return _DWARF_CACHE[ckey]

    res: Dict[str, Any] = {"has_dwarf": False, "structs": {}, "arg_structs": []}
    readelf_bin = shutil.which("readelf")
    if not readelf_bin:
        _DWARF_CACHE[ckey] = res
        return res

    # Fast check: does ELF have `.debug_info` section?
    try:
        with open(ap, "rb") as f:
            raw_hdr = f.read(64)
        if len(raw_hdr) < 64 or raw_hdr[:4] != b"\x7fELF":
            _DWARF_CACHE[ckey] = res
            return res
    except OSError:
        _DWARF_CACHE[ckey] = res
        return res

    try:
        proc = subprocess.run(
            [readelf_bin, "--debug-dump=info", ap],
            capture_output=True,
            text=True,
            errors="ignore",
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            _DWARF_CACHE[ckey] = res
            return res
    except Exception:
        _DWARF_CACHE[ckey] = res
        return res

    out = proc.stdout
    if "DW_TAG_" not in out:
        _DWARF_CACHE[ckey] = res
        return res
    res["has_dwarf"] = True

    # Parse struct/class types and their immediate DW_TAG_member offsets
    structs_raw: Dict[str, Tuple[int, List[Tuple[int, str, str]]]] = {}
    type_names: Dict[str, str] = {}  # die_hex -> name

    cur_tag = ""
    cur_depth = -1
    cur_die = ""
    cur_struct_name = ""
    cur_struct_depth = -1
    cur_struct_size = 0
    cur_members: List[Tuple[int, str, str]] = []
    mem_name = ""
    mem_loc: Optional[int] = None
    mem_type_ref = ""

    def _flush_member():
        nonlocal mem_name, mem_loc, mem_type_ref
        if cur_struct_name and mem_name and mem_loc is not None:
            cur_members.append((mem_loc, mem_name, mem_type_ref))
        mem_name = ""
        mem_loc = None
        mem_type_ref = ""

    def _flush_struct():
        nonlocal cur_struct_name, cur_struct_depth, cur_struct_size, cur_members
        _flush_member()
        if cur_struct_name and cur_members:
            prev = structs_raw.get(cur_struct_name)
            if prev is None or len(cur_members) > len(prev[1]):
                structs_raw[cur_struct_name] = (cur_struct_size, list(cur_members))
        cur_struct_name = ""
        cur_struct_depth = -1
        cur_struct_size = 0
        cur_members = []

    tag_re = re.compile(r"^\s*<(\d+)><([0-9a-fA-F]+)>:.*?\((DW_TAG_\w+)\)")
    loc_re = re.compile(r"(\d+)\s*$")
    ref_re = re.compile(r"<0x([0-9a-fA-F]+)>")

    for line in out.splitlines():
        m_tag = tag_re.match(line)
        if m_tag:
            depth = int(m_tag.group(1))
            die = m_tag.group(2).lower()
            tag = m_tag.group(3)
            if cur_tag == "DW_TAG_member":
                _flush_member()
            if cur_struct_name and depth <= cur_struct_depth:
                _flush_struct()
            cur_tag = tag
            cur_depth = depth
            cur_die = die
            if tag in ("DW_TAG_structure_type", "DW_TAG_class_type"):
                cur_struct_depth = depth
                cur_struct_name = ""
                cur_struct_size = 0
                cur_members = []
            continue

        if "DW_AT_name" in line:
            val = line.split(":", 2)[-1].strip()
            if "):" in val:
                val = val.split("):", 1)[-1].strip()
            if cur_die:
                type_names[cur_die] = val
            if cur_tag in ("DW_TAG_structure_type", "DW_TAG_class_type") and cur_depth == cur_struct_depth:
                cur_struct_name = val
            elif cur_tag == "DW_TAG_member" and cur_depth == cur_struct_depth + 1:
                mem_name = val
        elif "DW_AT_byte_size" in line and cur_tag in ("DW_TAG_structure_type", "DW_TAG_class_type") and cur_depth == cur_struct_depth:
            ms = loc_re.search(line)
            if ms:
                cur_struct_size = int(ms.group(1))
        elif "DW_AT_data_member_location" in line and cur_tag == "DW_TAG_member" and cur_depth == cur_struct_depth + 1:
            ml = loc_re.search(line)
            if ml:
                mem_loc = int(ml.group(1))
        elif "DW_AT_type" in line and cur_tag == "DW_TAG_member" and cur_depth == cur_struct_depth + 1:
            mr = ref_re.search(line)
            if mr:
                mem_type_ref = mr.group(1).lower()

    _flush_struct()

    # Build sorted byte-interval lists [start_off, end_off) per struct
    structs_out: Dict[str, List[Tuple[int, int, str, str]]] = {}
    for sname, (ssz, mems) in structs_raw.items():
        mems_sorted = sorted(mems, key=lambda x: x[0])
        intervals: List[Tuple[int, int, str, str]] = []
        for idx, (off, mname, tref) in enumerate(mems_sorted):
            next_off = mems_sorted[idx + 1][0] if (idx + 1 < len(mems_sorted)) else max(off + 8, ssz)
            if next_off <= off:
                next_off = off + 8
            thint = type_names.get(tref, "")
            intervals.append((off, next_off, mname, thint))
        structs_out[sname] = intervals

    # Rank candidate kernarg structs (by byte size match & communication field relevance)
    def _struct_score(item: Tuple[str, List[Tuple[int, int, str, str]]]) -> Tuple[int, int]:
        sn, ivs = item
        low_s = sn.lower()
        name_bonus = 100 if any(k in low_s for k in ("args", "param", "dispatch", "combine", "allreduce", "comm")) else 0
        comm_hits = sum(
            1 for _, _, mn, th in ivs
            if (classify_symbol_field_semantics(mn, th) or ("", "", ""))[0] in ("symm_data", "flag_sync", "ring_buf")
        )
        return (comm_hits * 10 + name_bonus, len(ivs))

    ranked = sorted(structs_out.items(), key=_struct_score, reverse=True)
    res["structs"] = structs_out
    res["arg_structs"] = [sn for sn, _ in ranked[:8]]
    _DWARF_CACHE[ckey] = res
    return res


def build_kernarg_offset_map(
    co_path: str,
    hsaco_meta: Optional[Dict[str, Any]] = None,
    kernel_name: str = "",
    unified_kernarg_seeds: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Tuple[int, int, _TaintTag]], str]:
    """Build sorted kernarg byte intervals `[(start, end, _TaintTag), ...]` for a `.co` kernel.

    Returns `(intervals, primary_source)` where `primary_source` is:
      - `"T1_callstack_va"` if unified call-stack HIP probe seeds supplied ground-truth kernarg tags
      - `"T2_dwarf_taint"` if DWARF struct members expanded a `by_value` struct arg
      - `"T3_kernarg_taint"` if HSACO `.note` `.args` supplied named pointer arguments
      - `"none"` if the binary has only anonymous stripped arguments
    """
    hm = hsaco_meta if isinstance(hsaco_meta, dict) else parse_hsaco_metadata(co_path)
    kernels = (hm.get("kernels") or []) if isinstance(hm, dict) else []
    chosen_k = None
    if kernel_name and kernels:
        kn_low = kernel_name.lower()
        for k in kernels:
            if kn_low in str(k.get("name", "")).lower():
                chosen_k = k
                break
    if chosen_k is None and kernels:
        chosen_k = kernels[0]

    args = list((chosen_k or {}).get("args") or [])
    khint = f"{os.path.basename(co_path)} {kernel_name} {str((chosen_k or {}).get('name') or '')}"
    intervals: List[Tuple[int, int, _TaintTag]] = []
    has_named_hsaco = False
    has_dwarf_expanded = False
    has_unified_t1 = False

    # Check if there is a large anonymous by_value struct argument (e.g. MoRI 744B EpDispatchCombineArgs)
    large_byval_args = [
        a for a in args
        if str(a.get("value_kind") or "").lower() == "by_value" and int(a.get("size") or 0) >= 32
    ]
    dwarf_info = _extract_dwarf_struct_offsets(co_path) if large_byval_args else {"has_dwarf": False, "structs": {}, "arg_structs": []}

    # 1. Expand by_value structs via DWARF (Tier 2)
    if large_byval_args and dwarf_info.get("has_dwarf") and dwarf_info.get("structs"):
        for bv in large_byval_args:
            bv_off = int(bv.get("offset") or 0)
            bv_sz = int(bv.get("size") or 0)
            # Pick struct whose total span best matches bv_sz (or top-ranked comm Args struct)
            best_sn = ""
            best_score = -1
            for sn in dwarf_info["arg_structs"]:
                ivs = dwarf_info["structs"][sn]
                if not ivs:
                    continue
                span = ivs[-1][1]
                sz_match = 1000 if abs(span - bv_sz) <= 16 else (200 if span <= bv_sz + 32 else 0)
                sc = sz_match + len(ivs)
                if sc > best_score:
                    best_score = sc
                    best_sn = sn
            if best_sn:
                for st_o, en_o, mname, thint in dwarf_info["structs"][best_sn]:
                    sem = classify_symbol_field_semantics(mname, type_hint=thint, kernel_hint=khint)
                    if sem is not None:
                        role, dom, mtype = sem
                        intervals.append((
                            bv_off + st_o,
                            bv_off + en_o,
                            _TaintTag(role=role, domain=dom, mtype=mtype, arg_name=mname, tier="T2_dwarf_taint", deref=0),
                        ))
                        has_dwarf_expanded = True

    # 2. Named HSACO `.note` `.args` (Tier 3)
    for a in args:
        aname = str(a.get("name") or "").strip()
        aoff = int(a.get("offset") or 0)
        asz = max(1, int(a.get("size") or 8))
        vk = str(a.get("value_kind") or "")
        aspace = str(a.get("address_space") or "")
        if aname:
            sem = classify_symbol_field_semantics(aname, value_kind=vk, address_space=aspace, kernel_hint=khint)
            if sem is not None:
                role, dom, mtype = sem
                intervals.append((
                    aoff,
                    aoff + asz,
                    _TaintTag(role=role, domain=dom, mtype=mtype, arg_name=aname, tier="T3_kernarg_taint", deref=0),
                ))
                has_named_hsaco = True
        elif vk == "global_buffer" or aspace == "global":
            # Anonymous pointer arg (e.g. stripped librccl): tag as anon_ptr so pointer-chasing
            # can still detect 2-level IPC tables under Tier 4!
            intervals.append((
                aoff,
                aoff + asz,
                _TaintTag(role="anon_ptr", domain="local", mtype="rw", arg_name=f"arg@{aoff}", tier="T4_pattern_inferred", deref=0),
            ))

    # 3. Overlay Unified Call-Stack T1 ground-truth kernarg seeds (highest authority!)
    #    Replaces static DWARF/HSACO domain & mtype guesses at matching offsets while preserving
    #    DWARF/HSACO human-readable arg names when available.
    if unified_kernarg_seeds:
        t1_intervals: List[Tuple[int, int, _TaintTag]] = []
        t1_covered: List[Tuple[int, int]] = []
        for seed in unified_kernarg_seeds:
            try:
                s_off = int(seed.get("kernarg_offset", -1))
            except Exception:
                continue
            if s_off < 0:
                continue
            s_sz = max(8, int(seed.get("size_bytes_slot") or seed.get("slot_size") or 8))
            dom = str(seed.get("domain") or "local").lower()
            mt = str(seed.get("mtype") or ("uc" if dom != "local" else "rw")).lower()
            role = str(seed.get("role") or ("symm_data" if dom in ("xgmi", "rdma") else "local_act")).lower()
            rfrac = float(seed.get("remote_frac", -1.0))
            # Inherit DWARF/HSACO field name (and flag_sync role if static DWARF identified a sync flag)
            prev_tag = None
            for st_o, en_o, tg in intervals:
                if st_o <= s_off < en_o and tg.role != "anon_ptr":
                    prev_tag = tg
                    break
            arg_nm = str(seed.get("arg_name") or (prev_tag.arg_name if prev_tag else f"callstack@0x{s_off:x}"))
            if prev_tag is not None and prev_tag.role == "flag_sync" and dom in ("xgmi", "rdma"):
                role = "flag_sync"
            t1_intervals.append((
                s_off,
                s_off + s_sz,
                _TaintTag(
                    role=role,
                    domain=dom,
                    mtype=mt,
                    arg_name=arg_nm,
                    tier="T1_callstack_va",
                    deref=0,
                    remote_frac_hint=rfrac,
                ),
            ))
            t1_covered.append((s_off, s_off + s_sz))
            has_unified_t1 = True

        # Keep non-overlapping DWARF/HSACO intervals; drop/split static intervals overwritten by T1
        kept_static: List[Tuple[int, int, _TaintTag]] = []
        for st_o, en_o, tg in intervals:
            overlaps = [c for c in t1_covered if not (en_o <= c[0] or st_o >= c[1])]
            if not overlaps:
                kept_static.append((st_o, en_o, tg))
            else:
                # Carve out any uncovered sub-ranges (important for 16-byte SymmMemObj fields where
                # the pointer occupies +0..+8 or +8..+16)
                segs = [(st_o, en_o)]
                for cs, ce in sorted(overlaps):
                    nxt = []
                    for a0, a1 in segs:
                        if a1 <= cs or a0 >= ce:
                            nxt.append((a0, a1))
                        else:
                            if a0 < cs:
                                nxt.append((a0, cs))
                            if ce < a1:
                                nxt.append((ce, a1))
                    segs = nxt
                for a0, a1 in segs:
                    if a1 > a0:
                        kept_static.append((a0, a1, tg))
        intervals = t1_intervals + kept_static

    intervals.sort(key=lambda x: (x[0], x[1]))
    primary = (
        "T1_callstack_va"
        if has_unified_t1
        else ("T2_dwarf_taint" if has_dwarf_expanded else ("T3_kernarg_taint" if has_named_hsaco else "none"))
    )
    return intervals, primary


def _lookup_kernarg_offset(intervals: Sequence[Tuple[int, int, _TaintTag]], byte_off: int) -> Optional[_TaintTag]:
    for st_o, en_o, tag in intervals:
        if st_o <= byte_off < en_o:
            return tag
    return None


# ---------------------------------------------------------------------------
# AMDGPU GFX9/CDNA3/CDNA4 Kernel Descriptor ABI -> initial kernarg SGPR pair
# ---------------------------------------------------------------------------
def _detect_kernarg_sgpr_start(co_path: str, symbol_name: str = "") -> int:
    """Detect initial SGPR index holding `kernarg_segment_ptr` from ELF `.rodata` `.kd` descriptor.

    Under AMDGPU HSA ABI (CDNA3/CDNA4):
      `kernel_code_properties` (u16 at `.kd + 0x38`):
        bit 0: ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER (+4 SGPRs)
        bit 1: ENABLE_SGPR_DISPATCH_PTR (+2 SGPRs)
        bit 2: ENABLE_SGPR_QUEUE_PTR (+2 SGPRs)
        bit 3: ENABLE_SGPR_KERNARG_SEGMENT_PTR (next 2 SGPRs)
    Defaults to 0 (`s[0:1]`) if `.kd` is absent or standard compiler layout is used.
    """
    try:
        with open(co_path, "rb") as f:
            data = f.read()
        if len(data) < 64 or data[:4] != b"\x7fELF":
            return 0
        e_shoff = struct.unpack_from("<Q", data, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        if e_shoff == 0 or e_shnum == 0:
            return 0
        shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]

        def _shname(idx: int) -> str:
            end = data.find(b"\x00", shstr_off + idx)
            return data[shstr_off + idx : end].decode("utf-8", errors="ignore")

        sections = {}
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            nm_i, sh_t, sh_f, sh_a, sh_o, sh_s, sh_l, sh_inf, sh_al, sh_es = struct.unpack_from("<IIQQQQIIQQ", data, off)
            sections[_shname(nm_i)] = (sh_t, sh_a, sh_o, sh_s, sh_l, sh_es)

        symtab = sections.get(".symtab") or sections.get(".dynsym")
        strtab = sections.get(".strtab") or sections.get(".dynstr")
        rodata = sections.get(".rodata")
        if not (symtab and strtab and rodata):
            return 0

        _, _, sym_o, sym_s, _, sym_es = symtab
        _, _, str_o, str_s, _, _ = strtab
        _, ro_a, ro_o, ro_s, _, _ = rodata
        es = sym_es if sym_es > 0 else 24
        kd_vaddr = None
        sym_target = f"{symbol_name}.kd" if symbol_name else ""
        for off in range(sym_o, sym_o + sym_s, es):
            if off + 24 > len(data):
                break
            st_name, st_info, st_other, st_shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", data, off)
            end = data.find(b"\x00", str_o + st_name)
            nm = data[str_o + st_name : end].decode("utf-8", errors="ignore")
            if nm.endswith(".kd"):
                if sym_target and nm == sym_target:
                    kd_vaddr = st_val
                    break
                if kd_vaddr is None:
                    kd_vaddr = st_val
        if kd_vaddr is not None and ro_a <= kd_vaddr < ro_a + ro_s:
            kd_file_off = ro_o + (kd_vaddr - ro_a)
            if kd_file_off + 0x3A <= len(data):
                props = struct.unpack_from("<H", data, kd_file_off + 0x38)[0]
                if props & 0x8:  # ENABLE_SGPR_KERNARG_SEGMENT_PTR
                    sgpr = 0
                    if props & 0x1:
                        sgpr += 4
                    if props & 0x2:
                        sgpr += 2
                    if props & 0x4:
                        sgpr += 2
                    return sgpr
    except Exception:
        pass
    return 0


# ---------------------------------------------------------------------------
# Tier 2 + Tier 3: AMDGPU Forward Register Pointer Taint Analysis
# ---------------------------------------------------------------------------
_TAINT_CACHE: Dict[Tuple[str, int, int, str, str], Dict[str, Any]] = {}


def _read_elf_data_symbols(co_path: str) -> List[Tuple[int, int, str]]:
    """Read ELF64 `.symtab`/`.dynsym` device data/global symbol virtual addresses (for `s_getpc_b64`)."""
    out: List[Tuple[int, int, str]] = []
    try:
        with open(co_path, "rb") as f:
            data = f.read()
        if len(data) < 64 or data[:4] != b"\x7fELF":
            return out
        e_shoff = struct.unpack_from("<Q", data, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        if e_shoff == 0 or e_shnum == 0:
            return out
        shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]

        def _shname(idx: int) -> str:
            end = data.find(b"\x00", shstr_off + idx)
            return data[shstr_off + idx : end].decode("utf-8", errors="ignore")

        sections = {}
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            nm_i, sh_t, sh_f, sh_a, sh_o, sh_s, sh_l, sh_inf, sh_al, sh_es = struct.unpack_from("<IIQQQQIIQQ", data, off)
            sections[_shname(nm_i)] = (sh_t, sh_a, sh_o, sh_s, sh_l, sh_es)

        for sym_sn, str_sn in ((".symtab", ".strtab"), (".dynsym", ".dynstr")):
            if sym_sn not in sections or str_sn not in sections:
                continue
            _, _, sym_o, sym_s, _, sym_es = sections[sym_sn]
            _, _, str_o, _, _, _ = sections[str_sn]
            es = sym_es if sym_es > 0 else 24
            for off in range(sym_o, sym_o + sym_s, es):
                if off + 24 > len(data):
                    break
                st_name, st_info, _, st_shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", data, off)
                if st_shndx == 0 or st_val == 0:
                    continue
                stt = st_info & 0xF
                if stt in (1, 0):  # STT_OBJECT or STT_NOTYPE
                    end = data.find(b"\x00", str_o + st_name)
                    nm = data[str_o + st_name : end].decode("utf-8", errors="ignore")
                    if nm and not nm.startswith(".") and not nm.endswith(".kd"):
                        out.append((st_val, max(8, st_size), nm))
    except Exception:
        pass
    return out


def _resolve_best_tag(tags: Set[_TaintTag], op: str, isa_mods: Tuple[str, ...]) -> Optional[_TaintTag]:
    """Resolve a set of candidate taint tags on a VMEM address operand to the primary tag.

    Priority when a register merges multiple sources (e.g. a branch or base+offset merge):
      1. Highest-authority provenance tier wins (`T1_callstack_va` > `T2_*` > `T3_*` > `anon_ptr`).
      2. If both `flag_sync` and `symm_data` are present, `ATOMIC` or narrow `sc1` selects `flag_sync`,
         while wide data transfer selects `symm_data`.
      3. `symm_data` / `ring_buf` / `flag_sync` beat generic `local_act` when mixed (conservative
         against dropping real peer traffic, while recording `remote_frac` if mixed).
    """
    concrete = [t for t in tags if t.role != "anon_ptr"]
    if not concrete:
        return next(iter(tags), None)
    if len(concrete) == 1:
        return concrete[0]
    t1_tags = [t for t in concrete if t.tier == "T1_callstack_va"]
    if len(t1_tags) == 1:
        return t1_tags[0]
    if t1_tags:
        concrete = t1_tags

    def _prio(t: _TaintTag) -> Tuple[int, int, int]:
        tier_p = 4 if t.tier == "T1_callstack_va" else (3 if t.tier == "T2_dwarf_taint" else (2 if t.tier == "T3_kernarg_taint" else 1))
        if op == "ATOMIC":
            role_p = 6 if t.role == "flag_sync" else (5 if t.role in ("local_meta", "meta_scale") else (4 if t.role in ("symm_data", "ring_buf") else 1))
        else:
            role_p = (
                7 if t.role in ("symm_data", "ring_buf") else
                6 if t.role == "flag_sync" else
                5 if t.role in ("kv_cache", "moe_weight") else
                4 if t.role == "local_weight" else
                3 if t.role in ("meta_scale", "local_meta") else
                2
            )
        return (tier_p, role_p, t.deref)

    return max(concrete, key=_prio)


def _infer_tier4_attribution(
    *,
    pc: int,
    op: str,
    nlines: int,
    isa_mods: Tuple[str, ...],
    srd_id: int,
    anon_deref: int,
    is_in_spin_block: bool,
    comm_pattern: str,
    is_comm_kernel: bool,
) -> MemAttribution:
    """Tier 4 fallback for stripped binaries lacking DWARF & named kernargs.

    Explicitly NEVER relies on `sc0/sc1` alone. Uses multi-feature structural signals:
      1. Spin-wait backedge or ATOMIC -> `flag_sync` (xgmi, uc, lat)
      2. Pointer-table indirection (`anon_deref >= 1`) on wide load/store -> `symm_data` (xgmi, nc, bulk)
      3. Directionality from `comm_pattern` for wide streaming ops (`nlines >= 4` or `nt`):
         - `ep_dispatch` : wide ST -> `symm_data` (push to peer), wide LD -> `local_act`
         - `ep_combine`  : wide LD -> `symm_data` (pull from peer), wide ST -> `local_act`
         - `allreduce`/`allgather`/`reduce_scatter` : wide LD/ST -> `symm_data`
      4. Everything else -> `local_act` (if non-comm) or `unresolved` / `local_meta`
    Always emits `tier="T4_pattern_inferred"`, `confidence="low"`.
    """
    mset = set(isa_mods)
    pat = str(comm_pattern or "").lower().strip()

    if not is_comm_kernel:
        mtype = "cc" if ("sc0" in mset or "sc1" in mset) else "rw"
        return MemAttribution(
            pc=pc, op=op, region_role="local_act", mem_domain="local", pte_mtype=mtype,
            isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
            source_arg=f"srd_{srd_id}", deref_depth=anon_deref, remote_frac=0.0,
        )

    if op == "ATOMIC" or (is_in_spin_block and op == "LD" and nlines <= 2):
        return MemAttribution(
            pc=pc, op=op, region_role="flag_sync", mem_domain="xgmi", pte_mtype="uc",
            isa_mods=isa_mods, vc="lat", tier="T4_pattern_inferred", confidence="low",
            source_arg="pattern:spin_or_atomic", deref_depth=anon_deref, remote_frac=1.0,
        )

    if anon_deref >= 1 and nlines >= 2:
        return MemAttribution(
            pc=pc, op=op, region_role="symm_data", mem_domain="xgmi",
            pte_mtype=("uc" if "sc1" in mset else "nc"),
            isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
            source_arg="pattern:indirect_ptr_table", deref_depth=anon_deref, remote_frac=1.0,
        )

    is_wide_or_stream = (nlines >= 2) or ("nt" in mset) or ("sc1" in mset)
    if is_wide_or_stream:
        if pat in ("ep_dispatch", "dispatch"):
            if op == "ST":
                return MemAttribution(
                    pc=pc, op=op, region_role="symm_data", mem_domain="xgmi",
                    pte_mtype=("uc" if "sc1" in mset else "nc"),
                    isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
                    source_arg="pattern:dispatch_push_store", deref_depth=anon_deref, remote_frac=1.0,
                )
            return MemAttribution(
                pc=pc, op=op, region_role="local_act", mem_domain="local",
                pte_mtype=("cc" if ("sc0" in mset or "sc1" in mset) else "rw"),
                isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
                source_arg="pattern:dispatch_local_read", deref_depth=anon_deref, remote_frac=0.0,
            )
        if pat in ("ep_combine", "combine"):
            if op == "LD":
                return MemAttribution(
                    pc=pc, op=op, region_role="symm_data", mem_domain="xgmi",
                    pte_mtype=("uc" if "sc1" in mset else "nc"),
                    isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
                    source_arg="pattern:combine_pull_load", deref_depth=anon_deref, remote_frac=1.0,
                )
            return MemAttribution(
                pc=pc, op=op, region_role="local_act", mem_domain="local",
                pte_mtype=("cc" if ("sc0" in mset or "sc1" in mset) else "rw"),
                isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
                source_arg="pattern:combine_local_write", deref_depth=anon_deref, remote_frac=0.0,
            )
        if any(k in pat for k in ("allreduce", "allgather", "reduce_scatter", "alltoall", "a2a")):
            return MemAttribution(
                pc=pc, op=op, region_role="symm_data", mem_domain="xgmi",
                pte_mtype=("uc" if "allreduce" in pat else "nc"),
                isa_mods=isa_mods, vc="bulk", tier="T4_pattern_inferred", confidence="low",
                source_arg=f"pattern:{pat}_stream", deref_depth=anon_deref, remote_frac=1.0,
            )

    # Small narrow scalar/metadata access in a stripped comm kernel
    mtype = "cc" if ("sc0" in mset or "sc1" in mset) else "rw"
    return MemAttribution(
        pc=pc, op=op, region_role="local_meta", mem_domain="local", pte_mtype=mtype,
        isa_mods=isa_mods, vc="lat", tier="T4_pattern_inferred", confidence="low",
        source_arg=f"pattern:narrow_local_srd{srd_id}", deref_depth=anon_deref, remote_frac=0.0,
    )


def analyze_co_mem_attribution(
    co_path: str,
    *,
    kernel_filter: str = "",
    comm_pattern: str = "",
    is_comm_kernel: bool = True,
    dyn_va_regions: Optional[Sequence[Dict[str, Any]]] = None,
    dyn_pc_vas: Optional[Dict[int, Sequence[int]]] = None,
    unified_kernarg_seeds: Optional[Sequence[Dict[str, Any]]] = None,
    module_global_seeds: Optional[Sequence[Dict[str, Any]]] = None,
    auto_load_catalog_seeds: bool = True,
) -> Dict[str, Any]:
    """Run 4-tier orthogonal memory attribution on every VMEM instruction in a `.co` kernel.

    When `auto_load_catalog_seeds=True` and `<catalog>/dryrun/unified_mem_attribution.json`
    exists alongside `co/`, automatically injects T1 call-stack `kernarg` & `module_global`
    ground-truth seeds captured from the real Python->C++->HIP runtime call stack.
    """
    ap = os.path.abspath(co_path)
    if auto_load_catalog_seeds and unified_kernarg_seeds is None and module_global_seeds is None:
        try:
            from .unified_attribution import get_unified_seeds_for_co
            auto_ka, auto_mg = get_unified_seeds_for_co(ap)
            if auto_ka:
                unified_kernarg_seeds = auto_ka
            if auto_mg:
                module_global_seeds = auto_mg
        except Exception:
            pass
    try:
        st = os.stat(ap)
        ckey = (
            ap, st.st_mtime_ns, st.st_size, str(kernel_filter or ""),
            f"{comm_pattern}|{int(is_comm_kernel)}|{int(bool(unified_kernarg_seeds))}|{int(bool(module_global_seeds))}",
        )
    except OSError:
        return {"by_pc": {}, "tier_counts": {}, "role_counts": {}, "primary_tier": "none", "kernarg_sgpr_start": 0, "kernarg_intervals_count": 0}

    use_cache = (not dyn_va_regions) and (not dyn_pc_vas)
    if use_cache and ckey in _TAINT_CACHE:
        return _TAINT_CACHE[ckey]

    from .isa_extractor import (
        _SOPP_BRANCH_OPS,
        _extract_all_co_metadata,
        _gfx9_inst_kind_len,
        _read_elf_text_and_funcs,
        _select_target_kernel,
        decode_sopp_branch_target,
    )

    entries = _extract_all_co_metadata(ap)
    text_addr, text_bytes, funcs = _read_elf_text_and_funcs(ap)
    meta, chosen_func = _select_target_kernel(ap, entries, funcs, kernel_filter=kernel_filter)
    sym_name = str(meta.get("symbol") or meta.get("name") or "")

    if chosen_func is not None:
        _, func_off, func_sz = chosen_func
        slice_bytes = text_bytes[func_off : func_off + func_sz]
        base_pc = text_addr + func_off
    else:
        slice_bytes = text_bytes
        base_pc = text_addr

    nwords_tot = len(slice_bytes) // 4
    words = struct.unpack(f"<{nwords_tot}I", slice_bytes[: nwords_tot * 4])

    # Decode exact instruction stream matching isa_extractor.parse_co_file
    insts: List[Tuple[int, str, int, int, int]] = []  # (pc, kind, w0, w1, nw)
    i = 0
    while i < nwords_tot:
        pc = base_pc + i * 4
        kind, nw = _gfx9_inst_kind_len(words, i)
        if i + nw > nwords_tot:
            nw = nwords_tot - i
        w0 = words[i]
        w1 = words[i + 1] if nw >= 2 else 0
        insts.append((pc, kind, w0, w1, nw))
        i += max(1, nw)

    pc_to_idx = {pc: idx for idx, (pc, _, _, _, _) in enumerate(insts)}

    # Build basic blocks and CFG edges for true Kill/Gen Worklist Dataflow
    # (prevents register-reuse taint bleeding across separate phases of large kernels like mori_ep_combine!)
    bb_leaders: Set[int] = {0}
    br_info: Dict[int, Tuple[bool, int]] = {}  # inst_idx -> (is_uncond, tgt_idx)
    spin_pcs: Set[int] = set()
    for idx, (pc, kind, w0, _, _) in enumerate(insts):
        if kind == "SOPP":
            sop = (w0 >> 16) & 0x7F
            if sop in _SOPP_BRANCH_OPS:
                tgt = decode_sopp_branch_target(pc, w0)
                if tgt in pc_to_idx:
                    t_idx = pc_to_idx[tgt]
                    is_uncond = (sop == 2)
                    br_info[idx] = (is_uncond, t_idx)
                    bb_leaders.add(t_idx)
                    if idx + 1 < len(insts):
                        bb_leaders.add(idx + 1)
                    if t_idx <= idx and (idx - t_idx) <= 24:
                        for k in range(t_idx, idx + 1):
                            spin_pcs.add(insts[k][0])
            elif sop == 1:  # s_endpgm
                if idx + 1 < len(insts):
                    bb_leaders.add(idx + 1)

    sorted_leaders = sorted(bb_leaders)
    leader_to_bb = {ld: b_i for b_i, ld in enumerate(sorted_leaders)}
    num_bbs = len(sorted_leaders)
    bb_ranges: List[Tuple[int, int]] = []
    bb_succs: List[List[int]] = [[] for _ in range(num_bbs)]
    for b_i, st_idx in enumerate(sorted_leaders):
        en_idx = sorted_leaders[b_i + 1] if (b_i + 1 < num_bbs) else len(insts)
        bb_ranges.append((st_idx, en_idx))
        if en_idx > st_idx:
            last_idx = en_idx - 1
            _, lkind, lw0, _, _ = insts[last_idx]
            if last_idx in br_info:
                is_uncond, t_idx = br_info[last_idx]
                bb_succs[b_i].append(leader_to_bb[t_idx])
                if (not is_uncond) and (b_i + 1 < num_bbs):
                    bb_succs[b_i].append(b_i + 1)
            elif lkind == "SOPP" and ((lw0 >> 16) & 0x7F) == 1:  # s_endpgm
                pass
            elif b_i + 1 < num_bbs:
                bb_succs[b_i].append(b_i + 1)

    # Build kernarg offset map (Tier 1 Unified Call-Stack + Tier 2 DWARF + Tier 3 HSACO .args)
    hm = parse_hsaco_metadata(ap)
    ka_intervals, ka_source = build_kernarg_offset_map(
        ap, hsaco_meta=hm, kernel_name=sym_name, unified_kernarg_seeds=unified_kernarg_seeds,
    )
    ka_sgpr = _detect_kernarg_sgpr_start(ap, symbol_name=sym_name)

    # Build device global symbol VA -> TaintTag map (for `s_getpc_b64` + `s_add_u32`, e.g. globalGpuStates)
    elf_data_syms = _read_elf_data_symbols(ap)
    mod_global_lookup: Dict[str, _TaintTag] = {}
    if module_global_seeds:
        for mg in module_global_seeds:
            msym = str(mg.get("symbol") or "").strip()
            if not msym:
                continue
            dom = str(mg.get("domain") or "xgmi").lower()
            mt = str(mg.get("mtype") or ("uc" if dom != "local" else "rw")).lower()
            role = str(mg.get("role") or ("symm_data" if dom in ("xgmi", "rdma") else "local_meta")).lower()
            rfrac = float(mg.get("remote_frac", 0.875 if dom in ("xgmi", "rdma") else 0.0))
            mod_global_lookup[msym.lower()] = _TaintTag(
                role=role, domain=dom, mtype=mt, arg_name=msym,
                tier="T1_callstack_va", deref=0, remote_frac_hint=rfrac,
            )

    def _resolve_pc_rel_global(target_va: int) -> Optional[_TaintTag]:
        for sva, ssz, snm in elf_data_syms:
            if sva <= target_va < sva + max(64, ssz):
                slow = snm.lower()
                # 1. Exact/substring match against unified probe module_global_seeds (T1)
                for mkey, mtag in mod_global_lookup.items():
                    if mkey in slow or slow in mkey:
                        return mtag
                # 2. Static fallback for known MoRI shmem device globals (T2)
                if "globalgpustates" in slow or "shmem" in slow:
                    return _TaintTag(
                        role="symm_data", domain="xgmi", mtype="uc",
                        arg_name=snm, tier="T2_dwarf_taint", deref=0, remote_frac_hint=0.875,
                    )
        return None

    # Per-BB Kill/Gen Worklist Dataflow State:
    #   Tracks SGPRs, VGPRs, kernarg-offset SGPRs, per-(VGPR, lane) SGPR spills
    #   (`v_writelane_b32` / `v_readlane_b32`), and private `scratch_*` stack slots.
    bb_in_s: List[Dict[int, Set[_TaintTag]]] = [{} for _ in range(num_bbs)]
    bb_in_v: List[Dict[int, Set[_TaintTag]]] = [{} for _ in range(num_bbs)]
    bb_in_ka: List[Dict[int, int]] = [{} for _ in range(num_bbs)]
    bb_in_v_lane: List[Dict[Tuple[int, int], Set[_TaintTag]]] = [{} for _ in range(num_bbs)]
    bb_in_ka_lane: List[Dict[Tuple[int, int], int]] = [{} for _ in range(num_bbs)]
    bb_in_scratch: List[Dict[int, Set[_TaintTag]]] = [{} for _ in range(num_bbs)]
    bb_in_scratch_lanes: List[Dict[Tuple[int, int], Set[_TaintTag]]] = [{} for _ in range(num_bbs)]
    bb_in_ka[0] = {ka_sgpr: 0}

    vmem_records: Dict[int, Tuple[str, int, Tuple[str, ...], int, Set[_TaintTag]]] = {}

    def _set_reg(rmap: Dict[int, Set[_TaintTag]], reg: int, new_tags: Set[_TaintTag]) -> None:
        """Exact Kill/Gen assignment: overwrites stale taint when a register is redefined."""
        if new_tags:
            rmap[reg] = set(new_tags)
        else:
            rmap.pop(reg, None)

    def _join_into(
        b_dst: int,
        out_s: Dict[int, Set[_TaintTag]],
        out_v: Dict[int, Set[_TaintTag]],
        out_ka: Dict[int, int],
        out_v_lane: Dict[Tuple[int, int], Set[_TaintTag]],
        out_ka_lane: Dict[Tuple[int, int], int],
        out_scratch: Dict[int, Set[_TaintTag]],
        out_scratch_lanes: Dict[Tuple[int, int], Set[_TaintTag]],
    ) -> bool:
        changed = False
        dst_s = bb_in_s[b_dst]
        for r, tags in out_s.items():
            cur = dst_s.get(r)
            if cur is None:
                dst_s[r] = set(tags)
                changed = True
            elif not tags.issubset(cur):
                cur.update(tags)
                changed = True
        dst_v = bb_in_v[b_dst]
        for r, tags in out_v.items():
            cur = dst_v.get(r)
            if cur is None:
                dst_v[r] = set(tags)
                changed = True
            elif not tags.issubset(cur):
                cur.update(tags)
                changed = True
        dst_ka = bb_in_ka[b_dst]
        for r, off in out_ka.items():
            if r not in dst_ka:
                dst_ka[r] = off
                changed = True
        dst_vl = bb_in_v_lane[b_dst]
        for k, tags in out_v_lane.items():
            cur = dst_vl.get(k)
            if cur is None:
                dst_vl[k] = set(tags)
                changed = True
            elif not tags.issubset(cur):
                cur.update(tags)
                changed = True
        dst_kl = bb_in_ka_lane[b_dst]
        for k, off in out_ka_lane.items():
            if k not in dst_kl:
                dst_kl[k] = off
                changed = True
        dst_sc = bb_in_scratch[b_dst]
        for off, tags in out_scratch.items():
            cur = dst_sc.get(off)
            if cur is None:
                dst_sc[off] = set(tags)
                changed = True
            elif not tags.issubset(cur):
                cur.update(tags)
                changed = True
        dst_scl = bb_in_scratch_lanes[b_dst]
        for k, tags in out_scratch_lanes.items():
            cur = dst_scl.get(k)
            if cur is None:
                dst_scl[k] = set(tags)
                changed = True
            elif not tags.issubset(cur):
                cur.update(tags)
                changed = True
        return changed

    worklist: List[int] = [0]
    in_wl: Set[int] = {0}
    visit_cnt: List[int] = [0] * num_bbs
    max_visits_per_bb = 8
    lds_ptr_taint: Set[_TaintTag] = set()
    scratch_pcs: Set[int] = set()

    def _run_worklist() -> None:
        while worklist:
            b_i = worklist.pop(0)
            in_wl.discard(b_i)
            if visit_cnt[b_i] >= max_visits_per_bb:
                continue
            visit_cnt[b_i] += 1

            # Clone BB entry state for straight-line Kill/Gen transfer
            cur_s: Dict[int, Set[_TaintTag]] = {r: set(t) for r, t in bb_in_s[b_i].items()}
            cur_v: Dict[int, Set[_TaintTag]] = {r: set(t) for r, t in bb_in_v[b_i].items()}
            cur_ka: Dict[int, int] = dict(bb_in_ka[b_i])
            cur_v_lane: Dict[Tuple[int, int], Set[_TaintTag]] = {k: set(t) for k, t in bb_in_v_lane[b_i].items()}
            cur_ka_lane: Dict[Tuple[int, int], int] = dict(bb_in_ka_lane[b_i])
            cur_scratch: Dict[int, Set[_TaintTag]] = {k: set(t) for k, t in bb_in_scratch[b_i].items()}
            cur_scratch_lanes: Dict[Tuple[int, int], Set[_TaintTag]] = {k: set(t) for k, t in bb_in_scratch_lanes[b_i].items()}
            cur_pc_base: Dict[int, int] = {}
            if b_i == 0:
                cur_ka[ka_sgpr] = 0

            st_idx, en_idx = bb_ranges[b_i]
            for idx in range(st_idx, en_idx):
                pc, kind, w0, w1, nw = insts[idx]

                if kind == "SMEM" and nw >= 2:
                    sm_op = (w0 >> 18) & 0xFF
                    sbase = (w0 & 0x3F) * 2
                    sdst = (w0 >> 6) & 0x7F
                    imm = (w0 >> 17) & 1
                    off21 = w1 & 0x1FFFFF
                    if off21 >= 0x100000:
                        off21 -= 0x200000
                    ndw = 1
                    if sm_op in (0x01, 0x09):
                        ndw = 2
                    elif sm_op in (0x02, 0x0A):
                        ndw = 4
                    elif sm_op in (0x03, 0x0B):
                        ndw = 8
                    elif sm_op in (0x04, 0x0C):
                        ndw = 16
                    if sm_op in (0x00, 0x01, 0x02, 0x03, 0x04, 0x08, 0x09, 0x0A, 0x0B, 0x0C) and sdst < 106:
                        if imm == 1 and sbase in cur_ka:
                            base_off = cur_ka[sbase] + off21
                            for dw_i in range(ndw):
                                r_d = sdst + dw_i
                                if r_d >= 106:
                                    break
                                cur_ka.pop(r_d, None)
                                tag = _lookup_kernarg_offset(ka_intervals, base_off + dw_i * 4)
                                _set_reg(cur_s, r_d, {tag} if tag is not None else set())
                        elif sbase < 106 and (cur_s.get(sbase) or cur_s.get(sbase + 1)):
                            src_tags = (cur_s.get(sbase) or set()) | (cur_s.get(sbase + 1) or set())
                            bumped = {_bump_tag_deref(t) for t in src_tags}
                            for dw_i in range(ndw):
                                r_d = sdst + dw_i
                                if r_d >= 106:
                                    break
                                cur_ka.pop(r_d, None)
                                _set_reg(cur_s, r_d, bumped if dw_i < 4 else set())
                        else:
                            for dw_i in range(ndw):
                                r_d = sdst + dw_i
                                if r_d < 106:
                                    cur_ka.pop(r_d, None)
                                    cur_s.pop(r_d, None)

                elif kind == "SOP1":
                    sop1 = (w0 >> 8) & 0xFF
                    sdst = (w0 >> 16) & 0x7F
                    s0 = w0 & 0xFF
                    is_64 = sop1 in (0x01, 0x03)
                    if sdst < 106:
                        if sop1 == 0x1C:  # s_getpc_b64 s[dst:dst+1]
                            cur_pc_base[sdst] = pc + 4
                            cur_ka.pop(sdst, None)
                            cur_s.pop(sdst, None)
                            if sdst + 1 < 106:
                                cur_s.pop(sdst + 1, None)
                        elif sop1 in (0x00, 0x01, 0x02, 0x03):
                            cur_pc_base.pop(sdst, None)
                            if is_64 and s0 in cur_ka:
                                cur_ka[sdst] = cur_ka[s0]
                            elif sop1 in (0x00, 0x01):
                                cur_ka.pop(sdst, None)
                            src0_t = cur_s.get(s0, set()) if s0 < 106 else set()
                            if sop1 in (0x02, 0x03):
                                _set_reg(cur_s, sdst, (cur_s.get(sdst, set()) | src0_t))
                                if is_64 and sdst + 1 < 106:
                                    s0_hi = cur_s.get(s0 + 1, set()) if s0 + 1 < 106 else set()
                                    _set_reg(cur_s, sdst + 1, cur_s.get(sdst + 1, set()) | s0_hi)
                            else:
                                _set_reg(cur_s, sdst, src0_t)
                                if is_64 and sdst + 1 < 106:
                                    s0_hi = cur_s.get(s0 + 1, set()) if s0 + 1 < 106 else set()
                                    _set_reg(cur_s, sdst + 1, s0_hi)
                        else:
                            cur_pc_base.pop(sdst, None)
                            cur_ka.pop(sdst, None)
                            cur_s.pop(sdst, None)

                elif kind == "SOP2":
                    sop2 = (w0 >> 23) & 0x7F
                    sdst = (w0 >> 16) & 0x7F
                    s0 = w0 & 0xFF
                    s1 = (w0 >> 8) & 0xFF
                    if sdst < 106:
                        # Resolve `s_getpc_b64 s[N:N+1]` + `s_add_u32 sN, sN, <reloc_imm>` -> ELF global symbol
                        pc_rel_tag = None
                        if sop2 in (0, 2) and nw >= 2:
                            if s0 in cur_pc_base and s1 == 255:
                                lit = w1 if w1 < 0x80000000 else (w1 - 0x100000000)
                                pc_rel_tag = _resolve_pc_rel_global(cur_pc_base[s0] + lit)
                            elif s1 in cur_pc_base and s0 == 255:
                                lit = w1 if w1 < 0x80000000 else (w1 - 0x100000000)
                                pc_rel_tag = _resolve_pc_rel_global(cur_pc_base[s1] + lit)
                        if pc_rel_tag is not None:
                            cur_pc_base.pop(sdst, None)
                            cur_ka.pop(sdst, None)
                            _set_reg(cur_s, sdst, {pc_rel_tag})
                            if sdst + 1 < 106:
                                _set_reg(cur_s, sdst + 1, {pc_rel_tag})
                        elif sop2 in (0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 46, 47, 48, 49):
                            is_64 = sop2 in (11, 13, 15)
                            new_ka = None
                            if sop2 in (0, 2) and s0 in cur_ka and 128 <= s1 <= 192:
                                new_ka = cur_ka[s0] + (s1 - 128)
                            elif sop2 in (0, 2) and s1 in cur_ka and 128 <= s0 <= 192:
                                new_ka = cur_ka[s1] + (s0 - 128)
                            elif sop2 in (0, 2) and s0 in cur_ka and s1 == 255 and nw >= 2:
                                lit = w1 if w1 < 0x80000000 else (w1 - 0x100000000)
                                if 0 <= cur_ka[s0] + lit < 65536:
                                    new_ka = cur_ka[s0] + lit
                            if new_ka is not None:
                                cur_ka[sdst] = new_ka
                            else:
                                cur_ka.pop(sdst, None)
                            src_t = (cur_s.get(s0, set()) if s0 < 106 else set()) | (cur_s.get(s1, set()) if s1 < 106 else set())
                            _set_reg(cur_s, sdst, src_t)
                            if is_64 and sdst + 1 < 106:
                                src_t1 = (cur_s.get(s0 + 1, set()) if s0 + 1 < 106 else set()) | (cur_s.get(s1 + 1, set()) if s1 + 1 < 106 else set())
                                _set_reg(cur_s, sdst + 1, src_t1)
                        else:
                            cur_pc_base.pop(sdst, None)
                            cur_ka.pop(sdst, None)
                            cur_s.pop(sdst, None)

                elif kind == "SOPK":
                    sopk = (w0 >> 23) & 0x1F
                    sdst = (w0 >> 16) & 0x7F
                    simm = w0 & 0xFFFF
                    if simm >= 0x8000:
                        simm -= 0x10000
                    if sdst < 106:
                        if sopk == 0x0F and sdst in cur_ka and 0 <= cur_ka[sdst] + simm < 65536:
                            cur_ka[sdst] = cur_ka[sdst] + simm
                        elif sopk == 0x00:
                            cur_ka.pop(sdst, None)
                            cur_s.pop(sdst, None)

                elif kind == "VOP1":
                    vop1 = (w0 >> 9) & 0xFF
                    vdst = (w0 >> 17) & 0xFF
                    s0_raw = w0 & 0x1FF
                    if vop1 == 0x01:  # v_mov_b32_e32
                        src_t = cur_s.get(s0_raw, set()) if s0_raw < 106 else (cur_v.get(s0_raw - 256, set()) if 256 <= s0_raw < 512 else set())
                        _set_reg(cur_v, vdst, src_t)
                    elif vop1 == 0x38:  # v_mov_b64_e32 (CDNA3 64-bit pointer copy!)
                        src0 = cur_s.get(s0_raw, set()) if s0_raw < 106 else (cur_v.get(s0_raw - 256, set()) if 256 <= s0_raw < 512 else set())
                        src1 = cur_s.get(s0_raw + 1, set()) if s0_raw + 1 < 106 else (cur_v.get(s0_raw - 255, set()) if 256 <= s0_raw < 511 else set())
                        both = src0 | src1
                        _set_reg(cur_v, vdst, both)
                        if vdst + 1 < 256:
                            _set_reg(cur_v, vdst + 1, both)
                    elif vop1 == 0x02 and vdst < 106:  # v_readfirstlane_b32 sdst, vsrc
                        v_idx = s0_raw - 256
                        src_t = set(cur_v.get(v_idx, set())) if 256 <= s0_raw < 512 else set()
                        if not src_t and 256 <= s0_raw < 512:
                            src_t = set(cur_v_lane.get((v_idx, 0), set()))
                        cur_ka.pop(vdst, None)
                        if 256 <= s0_raw < 512 and (v_idx, 0) in cur_ka_lane:
                            cur_ka[vdst] = cur_ka_lane[(v_idx, 0)]
                        _set_reg(cur_s, vdst, src_t)
                    else:
                        cur_v.pop(vdst, None)

                elif kind == "VOP2":
                    vop2 = (w0 >> 25) & 0x3F
                    vdst = (w0 >> 17) & 0xFF
                    s0_raw = w0 & 0x1FF
                    v1 = (w0 >> 9) & 0xFF
                    if vop2 in (0x00, 0x13, 0x14, 0x15, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x34, 0x35, 0x36):
                        src_t = set(cur_v.get(v1, set()))
                        if s0_raw < 106:
                            src_t |= cur_s.get(s0_raw, set())
                        elif 256 <= s0_raw < 512:
                            src_t |= cur_v.get(s0_raw - 256, set())
                        _set_reg(cur_v, vdst, src_t)
                    else:
                        cur_v.pop(vdst, None)

                elif kind == "VOP3" and nw >= 2:
                    hi8 = (w0 >> 24) & 0xFF
                    if hi8 != 0xD3:
                        vop3_op = (w0 >> 16) & 0x3FF
                        vdst = w0 & 0xFF
                        s0_raw = w1 & 0x1FF
                        s1_raw = (w1 >> 9) & 0x1FF
                        s2_raw = (w1 >> 18) & 0x1FF
                        if vop3_op == 0x28A:  # v_writelane_b32 vdst, src0, lane (SGPR -> VGPR lane spill!)
                            lane = (s1_raw - 128) if (128 <= s1_raw <= 192) else -1
                            src_t = cur_s.get(s0_raw, set()) if s0_raw < 106 else set()
                            if src_t:
                                cur_v_lane[(vdst, lane)] = set(src_t)
                                if lane == -1:
                                    cur_v_lane[(vdst, -1)] = cur_v_lane.get((vdst, -1), set()) | src_t
                            else:
                                cur_v_lane.pop((vdst, lane), None)
                            if s0_raw < 106 and s0_raw in cur_ka:
                                cur_ka_lane[(vdst, lane)] = cur_ka[s0_raw]
                            else:
                                cur_ka_lane.pop((vdst, lane), None)
                        elif vop3_op == 0x289 and vdst < 106:  # v_readlane_b32 sdst, vsrc, lane
                            v_idx = s0_raw - 256
                            lane = (s1_raw - 128) if (128 <= s1_raw <= 192) else -1
                            src_t = set()
                            if 256 <= s0_raw < 512:
                                if lane >= 0 and (v_idx, lane) in cur_v_lane:
                                    src_t = set(cur_v_lane[(v_idx, lane)])
                                elif cur_v.get(v_idx):
                                    src_t = set(cur_v[v_idx])
                                elif lane < 0:
                                    for (lv, _), ltags in cur_v_lane.items():
                                        if lv == v_idx:
                                            src_t |= ltags
                                elif (v_idx, -1) in cur_v_lane:
                                    src_t = set(cur_v_lane[(v_idx, -1)])
                            if 256 <= s0_raw < 512 and (v_idx, lane) in cur_ka_lane:
                                cur_ka[vdst] = cur_ka_lane[(v_idx, lane)]
                            else:
                                cur_ka.pop(vdst, None)
                            _set_reg(cur_s, vdst, src_t)
                        elif vop3_op in (
                            0x100, 0x113, 0x114, 0x115, 0x119, 0x11A, 0x11B, 0x11C, 0x11D,
                            0x134, 0x135, 0x136, 0x138, 0x141,
                            0x1E8, 0x1FD, 0x1FE, 0x1FF, 0x208, 0x209, 0x20A, 0x20B,
                            0x28F, 0x290, 0x2FF, 0x360,
                        ):
                            src_t = set()
                            is_64_vop3 = vop3_op in (0x138, 0x1E8, 0x208, 0x20B, 0x2FF)
                            for sr in (s0_raw, s1_raw, s2_raw):
                                if sr < 106:
                                    src_t |= cur_s.get(sr, set())
                                    if is_64_vop3 and sr + 1 < 106:
                                        src_t |= cur_s.get(sr + 1, set())
                                elif 256 <= sr < 512:
                                    src_t |= cur_v.get(sr - 256, set())
                                    if is_64_vop3 and sr + 1 < 512:
                                        src_t |= cur_v.get(sr - 255, set())
                            _set_reg(cur_v, vdst, src_t)
                            if is_64_vop3 and vdst + 1 < 256:
                                _set_reg(cur_v, vdst + 1, src_t)
                        else:
                            cur_v.pop(vdst, None)

                elif kind == "DS" and nw >= 2:
                    # Track 64-bit pointer tables staged through LDS (e.g. allreduce_layernorm_N8192
                    # uses `buffer_load_dword ... lds` -> `ds_read_b32 v235` -> `v_readlane_b32 s[N], v235, lane`)
                    ds_op = (w0 >> 17) & 0xFF
                    vdata0 = (w1 >> 8) & 0xFF
                    vdst = (w1 >> 24) & 0xFF
                    if ds_op in (0x0D, 0x0E, 0x0F, 0x4D):  # ds_write_b32/b64
                        w_tags = cur_v.get(vdata0, set())
                        if w_tags:
                            lds_ptr_taint.update(w_tags)
                    elif ds_op in (0x36, 0x37, 0x38, 0x76):  # ds_read_b32/b64/b96/b128
                        if lds_ptr_taint:
                            _set_reg(cur_v, vdst, lds_ptr_taint)
                            if ds_op in (0x37, 0x38, 0x76) and vdst + 1 < 256:
                                _set_reg(cur_v, vdst + 1, lds_ptr_taint)
                        else:
                            cur_v.pop(vdst, None)

                elif kind == "FLAT" and nw >= 2:
                    seg = (w0 >> 14) & 0x3  # 0=flat, 1=scratch (private stack), 2=global
                    fop = (w0 >> 18) & 0x7F
                    lds_bit = (w0 >> 13) & 1
                    sc0 = (w0 >> 16) & 1
                    nt = (w0 >> 17) & 1
                    sc1 = (w0 >> 25) & 1
                    mods = tuple(m for m, bit in (("sc0", sc0), ("sc1", sc1), ("nt", nt)) if bit)
                    saddr = (w1 >> 16) & 0x7F
                    vaddr = w1 & 0xFF
                    vdata = (w1 >> 8) & 0xFF
                    vdst = (w1 >> 24) & 0xFF
                    srd_id = (saddr // 4) if saddr < 106 else 0

                    # Private per-thread stack spills (`scratch_store` / `scratch_load`, seg == 1):
                    # propagate spilled pointer taint through `cur_scratch[off]` and tag directly as local stack!
                    if seg == 1:
                        sc_off = w0 & 0x1FFF
                        if sc_off >= 0x1000:
                            sc_off -= 0x2000
                        is_st = (0x18 <= fop <= 0x1F) or (0x2C <= fop <= 0x2F)
                        nl = 8 if fop in (0x17, 0x1F) else (6 if fop in (0x16, 0x1E) else (4 if fop in (0x15, 0x1D) else (2 if fop in (0x14, 0x1C) else 1)))
                        dw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                        if is_st:
                            op_s = "ST"
                            for di in range(dw):
                                slot_off = sc_off + di * 4
                                vr = vdata + di
                                st_tags = cur_v.get(vr, set())
                                if st_tags:
                                    cur_scratch[slot_off] = set(st_tags)
                                else:
                                    cur_scratch.pop(slot_off, None)
                                # Also spill per-lane SGPR taints stored inside VGPR via v_writelane_b32!
                                for (lv, ln), ltags in list(cur_v_lane.items()):
                                    if lv == vr and ltags:
                                        cur_scratch_lanes[(slot_off, ln)] = set(ltags)
                        else:
                            op_s = "LD"
                            for di in range(dw):
                                slot_off = sc_off + di * 4
                                vr = vdst + di
                                ld_tags = cur_scratch.get(slot_off, set())
                                if vr < 256:
                                    _set_reg(cur_v, vr, ld_tags)
                                    for (so, ln), ltags in list(cur_scratch_lanes.items()):
                                        if so == slot_off and ltags:
                                            cur_v_lane[(vr, ln)] = set(ltags)
                        scratch_pcs.add(pc)
                        st_tag = _TaintTag(
                            role="local_meta", domain="local", mtype="rw",
                            arg_name=f"scratch_stack[{sc_off:+d}]", tier="T2_scratch_stack", deref=0,
                        )
                        vmem_records[pc] = (op_s, nl, mods, srd_id, {st_tag})
                        continue

                    addr_tags: Set[_TaintTag] = set()
                    if saddr < 106:
                        addr_tags |= cur_s.get(saddr, set())
                        if saddr + 1 < 106:
                            addr_tags |= cur_s.get(saddr + 1, set())
                    addr_tags |= cur_v.get(vaddr, set())
                    if saddr >= 106 and vaddr + 1 < 256:
                        addr_tags |= cur_v.get(vaddr + 1, set())

                    if fop >= 0x40:
                        op_s, nl = "ATOMIC", 1
                        if sc0:
                            cur_v.pop(vdst, None)
                    elif (0x18 <= fop <= 0x1F) or (0x2C <= fop <= 0x2F):
                        op_s = "ST"
                        nl = 8 if fop == 0x1F else (6 if fop == 0x1E else (4 if fop == 0x1D else (2 if fop == 0x1C else 1)))
                    elif lds_bit:
                        op_s = "ASYNC"
                        nl = 8 if fop == 0x17 else (6 if fop == 0x16 else (4 if fop == 0x15 else (2 if fop == 0x14 else 1)))
                        if addr_tags:
                            lds_ptr_taint.update(
                                _bump_tag_deref(t)
                                for t in addr_tags if t.role in ("symm_data", "flag_sync", "ring_buf")
                            )
                    else:
                        op_s = "LD"
                        nl = 8 if fop == 0x17 else (6 if fop == 0x16 else (4 if fop == 0x15 else (2 if fop == 0x14 else 1)))
                        if fop == 0x15 and addr_tags:
                            bumped = {_bump_tag_deref(t) for t in addr_tags}
                            _set_reg(cur_v, vdst, bumped)
                            if vdst + 1 < 256:
                                _set_reg(cur_v, vdst + 1, bumped)
                        else:
                            dw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                            for di in range(dw):
                                if vdst + di < 256:
                                    cur_v.pop(vdst + di, None)

                    prev = vmem_records.get(pc)
                    merged = (prev[4] | addr_tags) if prev else set(addr_tags)
                    vmem_records[pc] = (op_s, nl, mods, srd_id, merged)

                elif kind in ("MUBUF", "MTBUF") and nw >= 2:
                    mop = (w0 >> 18) & 0x7F
                    if mop in (0x28, 0x29, 0x70, 0x71):  # buffer_wbl2 / buffer_invl2 cache maintenance fences
                        continue
                    lds_bit = (w0 >> 16) & 1 if kind == "MUBUF" else 0
                    sc0 = (w0 >> 14) & 1
                    nt = (w0 >> 15) & 1
                    sc1 = (w0 >> 17) & 1
                    mods = tuple(m for m, bit in (("sc0", sc0), ("sc1", sc1), ("nt", nt)) if bit)
                    srsrc = (w1 >> 16) & 0x1F
                    offen = (w0 >> 12) & 1
                    idxen = (w0 >> 13) & 1
                    vaddr = (w1 & 0xFF) if (offen or idxen) else -1
                    vdata = (w1 >> 8) & 0xFF

                    addr_tags = set()
                    base_sg = srsrc * 4
                    if base_sg < 106:
                        addr_tags |= cur_s.get(base_sg, set())
                    if base_sg + 1 < 106:
                        addr_tags |= cur_s.get(base_sg + 1, set())
                    if vaddr >= 0:
                        addr_tags |= cur_v.get(vaddr, set())

                    if mop >= 0x40:
                        op_s, nl = "ATOMIC", 1
                    elif lds_bit:
                        op_s = "ASYNC"
                        nl = 8 if mop in (0x17, 0x03) else (6 if mop in (0x16, 0x02) else (4 if mop in (0x15, 0x01) else (2 if mop in (0x14, 0x00) else 1)))
                        if addr_tags:
                            lds_ptr_taint.update(
                                _bump_tag_deref(t)
                                for t in addr_tags if t.role in ("symm_data", "flag_sync", "ring_buf")
                            )
                    elif (0x04 <= mop <= 0x07) or (0x18 <= mop <= 0x1F) or (0x2C <= mop <= 0x2F):
                        op_s = "ST"
                        nl = 8 if mop in (0x1F, 0x07) else (6 if mop in (0x1E, 0x06) else (4 if mop in (0x1D, 0x05) else (2 if mop in (0x1C, 0x04) else 1)))
                    else:
                        op_s = "LD"
                        nl = 8 if mop in (0x17, 0x03) else (6 if mop in (0x16, 0x02) else (4 if mop in (0x15, 0x01) else (2 if mop in (0x14, 0x00) else 1)))
                        if mop in (0x15, 0x01) and addr_tags:
                            bumped = {_bump_tag_deref(t) for t in addr_tags}
                            _set_reg(cur_v, vdata, bumped)
                            if vdata + 1 < 256:
                                _set_reg(cur_v, vdata + 1, bumped)
                        else:
                            dw = 4 if nl == 8 else (3 if nl == 6 else (2 if nl == 4 else 1))
                            for di in range(dw):
                                if vdata + di < 256:
                                    cur_v.pop(vdata + di, None)

                    prev = vmem_records.get(pc)
                    merged = (prev[4] | addr_tags) if prev else set(addr_tags)
                    vmem_records[pc] = (op_s, nl, mods, srsrc, merged)

            for succ in bb_succs[b_i]:
                if _join_into(succ, cur_s, cur_v, cur_ka, cur_v_lane, cur_ka_lane, cur_scratch, cur_scratch_lanes) and succ not in in_wl:
                    worklist.append(succ)
                    in_wl.add(succ)

    _run_worklist()
    # Cover any blocks reachable only via indirect jumps (`s_setpc_b64` / switch tables)
    for b_i in range(num_bbs):
        if visit_cnt[b_i] == 0:
            bb_in_ka[b_i].setdefault(ka_sgpr, 0)
            worklist.append(b_i)
            in_wl.add(b_i)
    if worklist:
        _run_worklist()

    # Resolve final MemAttribution per PC across Tier 1 -> Tier 2 -> Tier 3 -> Tier 4
    by_pc: Dict[int, MemAttribution] = {}
    tier_counts: Dict[str, int] = {}
    role_counts: Dict[str, int] = {}

    for pc, (op_s, nl, mods, srd_id, tags) in sorted(vmem_records.items()):
        attr: Optional[MemAttribution] = None

        # Tier 1: Dynamic VA range table lookup (if provided)
        if dyn_va_regions and dyn_pc_vas and pc in dyn_pc_vas and dyn_pc_vas[pc]:
            vas = dyn_pc_vas[pc]
            rem_hits = 0
            matched_roles: Dict[str, int] = {}
            matched_dom = "local"
            matched_mtype = "rw"
            matched_name = ""
            for va in vas:
                for reg in dyn_va_regions:
                    r_base = int(reg.get("base", 0))
                    r_size = int(reg.get("size", 0))
                    if r_base <= va < r_base + r_size:
                        dom = str(reg.get("domain", "local")).lower()
                        role = str(reg.get("role", "symm_data" if dom != "local" else "local_act")).lower()
                        mtype = str(reg.get("mtype", "nc" if dom != "local" else "rw")).lower()
                        matched_roles[role] = matched_roles.get(role, 0) + 1
                        if dom in ("xgmi", "rdma"):
                            rem_hits += 1
                            matched_dom = dom
                            matched_mtype = mtype
                            matched_name = str(reg.get("name") or role)
                        break
            if matched_roles:
                top_role = max(matched_roles.items(), key=lambda kv: kv[1])[0]
                rfrac = float(rem_hits) / float(max(1, len(vas)))
                vc = "lat" if (top_role == "flag_sync" or op_s == "ATOMIC") else "bulk"
                attr = MemAttribution(
                    pc=pc, op=op_s, region_role=top_role,
                    mem_domain=(matched_dom if rfrac > 0.0 else "local"),
                    pte_mtype=(matched_mtype if rfrac > 0.0 else "rw"),
                    isa_mods=mods, vc=vc, tier="T1_dyn_va", confidence="high",
                    source_arg=matched_name or "dyn_va_region", deref_depth=0,
                    remote_frac=round(rfrac, 4),
                )

        # Tier 1 (call-stack seeded), Tier 2 (DWARF / scratch) & Tier 3 (HSACO) concrete pointer taint
        if attr is None:
            best = _resolve_best_tag(tags, op_s, mods)
            if best is not None and best.role != "anon_ptr":
                concrete = [t for t in tags if t.role != "anon_ptr"]
                has_peer_t = any(t.domain in ("xgmi", "rdma") for t in concrete)
                has_loc_t = any(t.domain == "local" for t in concrete)
                if best.remote_frac_hint >= 0.0:
                    rfrac = round(best.remote_frac_hint, 4)
                else:
                    rfrac = 1.0 if best.domain in ("xgmi", "rdma") else 0.0
                    if has_peer_t and has_loc_t:
                        rfrac = 0.875 if best.domain in ("xgmi", "rdma") else 0.0
                vc = "lat" if (best.role == "flag_sync" or op_s == "ATOMIC") else "bulk"
                # T1 call-stack seeds preserve EXACT hardware HIP allocation mtype:
                # uncached (uc, hipDeviceMallocUncached) ALWAYS bypasses MALL even with sc0/sc1;
                # cached local allocations (rw) accessed with sc0/sc1 operate as local coherent (cc).
                eff_mtype = best.mtype
                if best.domain == "local" and best.mtype != "uc" and ("sc0" in mods or "sc1" in mods):
                    eff_mtype = "cc"
                elif best.tier != "T1_callstack_va" and best.role == "flag_sync" and best.domain in ("xgmi", "rdma"):
                    eff_mtype = "uc"
                attr = MemAttribution(
                    pc=pc, op=op_s, region_role=best.role, mem_domain=best.domain,
                    pte_mtype=eff_mtype, isa_mods=mods, vc=vc, tier=best.tier,
                    confidence="high",
                    source_arg=best.arg_name, deref_depth=best.deref, remote_frac=rfrac,
                )

        # Tier 4: Multi-feature stripped-binary fallback (explicitly low confidence, never sc0-only)
        if attr is None:
            anon_d = max((t.deref for t in tags if t.role == "anon_ptr"), default=0)
            attr = _infer_tier4_attribution(
                pc=pc, op=op_s, nlines=nl, isa_mods=mods, srd_id=srd_id,
                anon_deref=anon_d, is_in_spin_block=(pc in spin_pcs),
                comm_pattern=comm_pattern, is_comm_kernel=is_comm_kernel,
            )

        by_pc[pc] = attr
        tier_counts[attr.tier] = tier_counts.get(attr.tier, 0) + 1
        role_counts[attr.region_role] = role_counts.get(attr.region_role, 0) + 1

    mem_class_counts: Dict[str, int] = {}
    for a in by_pc.values():
        mc = a.mem_class
        mem_class_counts[mc] = mem_class_counts.get(mc, 0) + 1

    primary_tier = max(tier_counts.items(), key=lambda kv: kv[1])[0] if tier_counts else "none"
    out = {
        "schema": "hsim.co_mem_attribution.v1",
        "co_basename": os.path.basename(ap),
        "symbol": sym_name,
        "by_pc": by_pc,
        "tier_counts": tier_counts,
        "role_counts": role_counts,
        "mem_class_counts": mem_class_counts,
        "primary_tier": primary_tier,
        "kernarg_source": ka_source,
        "kernarg_sgpr_start": ka_sgpr,
        "kernarg_intervals_count": len(ka_intervals),
        "total_vmem_ops": len(by_pc),
    }
    if use_cache:
        _TAINT_CACHE[ckey] = out
    return out


def summarize_attribution_for_report(attr_result: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact JSON-serializable attribution summary for lockstep/comm_ir reports."""
    if not isinstance(attr_result, dict):
        return {}
    by_pc = attr_result.get("by_pc") or {}
    tot = max(1, len(by_pc))
    tc = dict(attr_result.get("tier_counts") or {})
    rc = dict(attr_result.get("role_counts") or {})
    mcc = dict(attr_result.get("mem_class_counts") or {})
    if not mcc and by_pc:
        for a in by_pc.values():
            if isinstance(a, MemAttribution):
                mcc[a.mem_class] = mcc.get(a.mem_class, 0) + 1
    peer_data_ops = sum(1 for a in by_pc.values() if isinstance(a, MemAttribution) and a.is_peer_data)
    peer_sync_ops = sum(1 for a in by_pc.values() if isinstance(a, MemAttribution) and a.is_peer_sync)
    local_ops = len(by_pc) - peer_data_ops - peer_sync_ops
    high_conf_ops = (
        tc.get("T1_callstack_va", 0)
        + tc.get("T1_dyn_va", 0)
        + tc.get("T2_dwarf_taint", 0)
        + tc.get("T2_scratch_stack", 0)
        + tc.get("T3_kernarg_taint", 0)
    )
    return {
        "schema": "hsim.co_mem_attribution_summary.v1",
        "primary_tier": attr_result.get("primary_tier", "none"),
        "kernarg_source": attr_result.get("kernarg_source", "none"),
        "kernarg_sgpr_start": int(attr_result.get("kernarg_sgpr_start", 0)),
        "total_vmem_ops": len(by_pc),
        "peer_data_ops": peer_data_ops,
        "peer_sync_ops": peer_sync_ops,
        "local_ops": local_ops,
        "high_confidence_pct": round(100.0 * float(high_conf_ops) / float(tot), 1),
        "tier_counts": tc,
        "role_counts": rc,
        "mem_class_counts": mcc,
    }


def export_catalog_attribution_index(co_dir: str, out_json_path: str) -> Dict[str, Any]:
    """Precompute and save memory attribution metadata for all comm `.co` files in a catalog."""
    entries: Dict[str, Any] = {}
    if os.path.isdir(co_dir):
        for fn in sorted(os.listdir(co_dir)):
            if not fn.endswith(".co"):
                continue
            low = fn.lower()
            if not any(k in low for k in ("mori", "rccl", "allreduce", "quickreduce", "deepep", "combine", "dispatch", "allgather", "reduce_scatter")):
                continue
            pat = (
                "ep_dispatch" if "dispatch" in low
                else ("ep_combine" if "combine" in low
                      else ("allreduce" if ("allreduce" in low or "rccl" in low) else "alltoall"))
            )
            full = os.path.join(co_dir, fn)
            res = analyze_co_mem_attribution(full, comm_pattern=pat, is_comm_kernel=True)
            entries[fn] = {
                "summary": summarize_attribution_for_report(res),
                "by_pc": {str(pc): a.to_dict() for pc, a in (res.get("by_pc") or {}).items()},
            }
    payload = {"schema": "hsim.catalog_mem_attribution.v1", "co_count": len(entries), "kernels": entries}
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload
