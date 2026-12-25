"""
modules/kernel_isa/src/hsaco_meta.py — Zero-dependency ELF64 HSACO Metadata & DWARF Inspector.

Parses AMD ROCm HSACO `.co` ELF64 binaries directly in pure Python (no `llvm-readobj` or GPU required):
  1. Checks ELF sections for DWARF debug records (`.debug_info`, `.debug_line`, `.debug_abbrev`).
  2. Extracts `NT_AMDGPU_METADATA` (type 32, owner `AMDGPU`) from `.note` sections and decodes
     its MessagePack payload (`amdhsa.kernels`) to recover exact:
       - kernel symbol / name
       - `.vgpr_count`, `.sgpr_count`, `.agpr_count`
       - `.group_segment_fixed_size` (LDS bytes)
       - `.wavefront_size`, `.max_flat_workgroup_size`, `.kernarg_segment_size`
       - `.args` (name, offset, size, value_kind, address_space, actual_access, inferred_role)
  3. Infers communication buffer roles and pointer forms directly from kernarg metadata
     (pointer tables, flat VA windows + stride, signal/flag regions, ring buffers).
"""
from __future__ import annotations

import math
import os
import re
import struct
from typing import Any, Dict, List, Optional, Tuple


NT_AMDGPU_METADATA = 32
SHT_NOTE = 7

# Hardware occupancy limits per CU/SIMD matching modules/microarch/src/hsim_model.h
_ARCH_OCCUPANCY_LIMITS: Dict[str, Dict[str, Any]] = {
    "gfx942": {
        "lds_per_cu": 65536,       # 64 KiB on CDNA3 (MI300X/MI325X)
        "vgpr_per_simd": 512,      # unified VGPR+AGPR file per SIMD
        "sgpr_per_simd": 800,      # SGPR file per SIMD
        "barriers_per_cu": 16,     # hardware WG barrier slots per CU
        "simds_per_cu": 4,
        "max_waves_per_cu": 32,
        "max_waves_per_simd": 8,
        "vgpr_granule": 8,
        "sgpr_granule": 16,
        "lds_granule": 512,
    },
    "gfx950": {
        "lds_per_cu": 163840,      # 160 KiB on CDNA4 (MI350X/MI355X)
        "vgpr_per_simd": 512,      # unified VGPR+AGPR file per SIMD
        "sgpr_per_simd": 800,      # SGPR file per SIMD
        "barriers_per_cu": 16,     # hardware WG barrier slots per CU
        "simds_per_cu": 4,
        "max_waves_per_cu": 32,
        "max_waves_per_simd": 8,
        "vgpr_granule": 8,
        "sgpr_granule": 16,
        "lds_granule": 512,
    },
}


def _align_up(value: int, granule: int) -> int:
    if value <= 0 or granule <= 1:
        return max(0, int(value))
    return ((int(value) + granule - 1) // granule) * granule


def theoretical_waves_per_cu(
    arch: str,
    vgpr_count: int = 0,
    sgpr_count: int = 0,
    agpr_count: int = 0,
    lds_bytes: int = 0,
    wavefront_size: int = 64,
    max_flat_workgroup_size: int = 256,
) -> Dict[str, Any]:
    """Compute theoretical max active waves per CU from ELF register/LDS usage and arch limits."""
    arch_key = str(arch or "gfx942").lower().strip()
    hw = _ARCH_OCCUPANCY_LIMITS.get(arch_key) or _ARCH_OCCUPANCY_LIMITS["gfx942"]

    wf_size = max(1, int(wavefront_size or 64))
    wg_size = max(1, int(max_flat_workgroup_size or 256))
    waves_per_wg = max(1, math.ceil(wg_size / float(wf_size)))

    simds = int(hw["simds_per_cu"])
    max_waves_cu = int(hw["max_waves_per_cu"])
    max_waves_simd = int(hw["max_waves_per_simd"])
    barriers = int(hw["barriers_per_cu"])
    lds_cap = int(hw["lds_per_cu"])
    vgpr_cap = int(hw["vgpr_per_simd"])
    sgpr_cap = int(hw["sgpr_per_simd"])

    # Workgroup / barrier slot limit
    max_wg_by_barrier = barriers
    max_waves_by_wg_limit = min(max_waves_cu, max_wg_by_barrier * waves_per_wg)

    # LDS limit (granule-aligned per workgroup)
    lds_b = max(0, int(lds_bytes or 0))
    if lds_b > 0:
        lds_alloc = _align_up(lds_b, int(hw["lds_granule"]))
        max_wg_by_lds = lds_cap // lds_alloc if lds_alloc > 0 else max_waves_cu
        max_waves_by_lds = min(max_waves_cu, max_wg_by_lds * waves_per_wg)
    else:
        max_wg_by_lds = max_waves_cu
        max_waves_by_lds = max_waves_cu

    # Unified VGPR + AGPR register file limit per SIMD (CDNA3/CDNA4)
    eff_vgpr = max(0, int(vgpr_count or 0)) + max(0, int(agpr_count or 0))
    if eff_vgpr > 0:
        vgpr_alloc = _align_up(eff_vgpr, int(hw["vgpr_granule"]))
        waves_simd_vgpr = min(max_waves_simd, vgpr_cap // vgpr_alloc) if vgpr_alloc > 0 else max_waves_simd
        max_waves_by_vgpr = waves_simd_vgpr * simds
    else:
        max_waves_by_vgpr = max_waves_cu

    # SGPR register file limit per SIMD
    sgpr_n = max(0, int(sgpr_count or 0))
    if sgpr_n > 0:
        sgpr_alloc = _align_up(sgpr_n, int(hw["sgpr_granule"]))
        waves_simd_sgpr = min(max_waves_simd, sgpr_cap // sgpr_alloc) if sgpr_alloc > 0 else max_waves_simd
        max_waves_by_sgpr = waves_simd_sgpr * simds
    else:
        max_waves_by_sgpr = max_waves_cu

    raw_limits = {
        "lds": max_waves_by_lds,
        "vgpr": max_waves_by_vgpr,
        "sgpr": max_waves_by_sgpr,
        "wg_limit": max_waves_by_wg_limit,
    }
    raw_min = min(raw_limits.values())
    max_wgs = raw_min // waves_per_wg
    active_waves = max_wgs * waves_per_wg

    # Identify primary limiting factor (deterministic tie-break order: lds -> vgpr -> sgpr -> wg_limit)
    limiting_factor = "wg_limit"
    for key in ("lds", "vgpr", "sgpr", "wg_limit"):
        if raw_limits[key] == raw_min:
            limiting_factor = key
            break

    return {
        "arch": arch_key if arch_key in _ARCH_OCCUPANCY_LIMITS else f"{arch_key}(default:gfx942)",
        "theoretical_waves_per_cu": int(active_waves),
        "max_workgroups_per_cu": int(max_wgs),
        "waves_per_wg": int(waves_per_wg),
        "limiting_factor": limiting_factor,
        "limits": raw_limits,
        "hw": {
            "lds_per_cu": lds_cap,
            "vgpr_per_simd": vgpr_cap,
            "sgpr_per_simd": sgpr_cap,
            "barriers_per_cu": barriers,
            "simds_per_cu": simds,
            "max_waves_per_cu": max_waves_cu,
        },
    }


def suggest_wave_binding_groups(args: List[Dict[str, Any]]) -> Dict[str, int]:
    """Map kernarg buffer names to fixed WaveBinding group slots 0..7 (kMaxGrps=8).

    Slot convention (design §2.1):
      0 = weights       1 = activations   2 = symm_heap     3 = kv_pool
      4 = scales        5 = ring_buffer   6 = host_or_rdma  7 = sync_flags
    """
    mapping: Dict[str, int] = {}
    for arg in args or []:
        if not isinstance(arg, dict):
            continue
        name = str(arg.get("name") or "").strip()
        if not name:
            continue
        vk = str(arg.get("value_kind") or "").lower()
        aspace = str(arg.get("address_space") or "").lower()
        role = str(arg.get("inferred_role") or "").lower()
        if not role:
            role = _classify_kernarg_role(name, vk, aspace)
        if role == "hidden_runtime":
            continue
        low = name.lower()
        is_ptr_like = (
            role in ("flag_region", "ring_buffer", "peer_ptr_table", "symmetric_heap", "local_buffer")
            or vk == "global_buffer"
            or aspace == "global"
            or any(tok in low for tok in ("ptr", "addr", "buf", "cache", "heap", "ring", "flag", "sig", "weight", "scale", "table", "mr"))
        )
        if role == "scalar" and not is_ptr_like:
            continue

        # Classify in specificity order into slots 0..7
        if role == "flag_region" or any(tok in low for tok in ("sig", "flag", "barrier", "sync", "cnt", "counter", "semaphore", "ticket", "done")):
            slot = 7
        elif role == "ring_buffer" or any(tok in low for tok in ("ring", "fifo", "queue", "head", "tail", "mailbox", "proxy")):
            slot = 5
        elif any(tok in low for tok in ("host", "pinned", "rdma", "nic", "roce", "staging", "offload", "pcie", "sharp")) or re.search(r"(?:^|_)mr(?:_|$)", low):
            slot = 6
        elif any(tok in low for tok in ("scale", "zp", "zero_point", "smooth_scale", "a_scale", "b_scale", "w_scale", "q_scale")):
            slot = 4
        elif any(tok in low for tok in ("kv_cache", "k_cache", "v_cache", "kv_pool", "block_table", "page_table", "slot_mapping", "paged", "mla_kv")) or low in ("kv", "kcache", "vcache"):
            slot = 3
        elif role in ("peer_ptr_table", "symmetric_heap") or any(tok in low for tok in ("win", "shmem", "symm", "heap", "gpu_data", "comm_buf", "peer_ptr", "ipc", "allreduce", "scratch")):
            slot = 2
        elif any(tok in low for tok in ("weight", "w_ptr", "w1", "w2", "gate_up", "down_proj", "b_ptr", "preshuffle", "wq", "wk", "wv", "wo")) or low in ("w", "b"):
            slot = 0
        else:
            slot = 1
        mapping[name] = slot
    return mapping


def _unpack_msgpack(buf: bytes, pos: int = 0) -> Tuple[Any, int]:
    """Minimal pure-Python MessagePack decoder covering AMDGPU metadata note payloads."""
    if pos >= len(buf):
        raise ValueError("Truncated msgpack buffer")
    b = buf[pos]
    pos += 1

    # Positive fixint (0x00 - 0x7f)
    if b <= 0x7F:
        return b, pos
    # Fixmap (0x80 - 0x8f)
    if 0x80 <= b <= 0x8F:
        return _unpack_map(buf, pos, b & 0x0F)
    # Fixarray (0x90 - 0x9f)
    if 0x90 <= b <= 0x9F:
        return _unpack_array(buf, pos, b & 0x0F)
    # Fixstr (0xa0 - 0xbf)
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    # Negative fixint (0xe0 - 0xff)
    if b >= 0xE0:
        return b - 0x100, pos

    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:  # bin8
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n], pos + 1 + n
    if b == 0xC5:  # bin16
        (n,) = struct.unpack_from(">H", buf, pos)
        return buf[pos + 2 : pos + 2 + n], pos + 2 + n
    if b == 0xC6:  # bin32
        (n,) = struct.unpack_from(">I", buf, pos)
        return buf[pos + 4 : pos + 4 + n], pos + 4 + n
    if b == 0xCA:  # float32
        (v,) = struct.unpack_from(">f", buf, pos)
        return v, pos + 4
    if b == 0xCB:  # float64
        (v,) = struct.unpack_from(">d", buf, pos)
        return v, pos + 8
    if b == 0xCC:  # uint8
        return buf[pos], pos + 1
    if b == 0xCD:  # uint16
        (v,) = struct.unpack_from(">H", buf, pos)
        return v, pos + 2
    if b == 0xCE:  # uint32
        (v,) = struct.unpack_from(">I", buf, pos)
        return v, pos + 4
    if b == 0xCF:  # uint64
        (v,) = struct.unpack_from(">Q", buf, pos)
        return v, pos + 8
    if b == 0xD0:  # int8
        (v,) = struct.unpack_from(">b", buf, pos)
        return v, pos + 1
    if b == 0xD1:  # int16
        (v,) = struct.unpack_from(">h", buf, pos)
        return v, pos + 2
    if b == 0xD2:  # int32
        (v,) = struct.unpack_from(">i", buf, pos)
        return v, pos + 4
    if b == 0xD3:  # int64
        (v,) = struct.unpack_from(">q", buf, pos)
        return v, pos + 8
    if b == 0xD9:  # str8
        n = buf[pos]
        return buf[pos + 1 : pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:  # str16
        (n,) = struct.unpack_from(">H", buf, pos)
        return buf[pos + 2 : pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:  # str32
        (n,) = struct.unpack_from(">I", buf, pos)
        return buf[pos + 4 : pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:  # array16
        (n,) = struct.unpack_from(">H", buf, pos)
        return _unpack_array(buf, pos + 2, n)
    if b == 0xDD:  # array32
        (n,) = struct.unpack_from(">I", buf, pos)
        return _unpack_array(buf, pos + 4, n)
    if b == 0xDE:  # map16
        (n,) = struct.unpack_from(">H", buf, pos)
        return _unpack_map(buf, pos + 2, n)
    if b == 0xDF:  # map32
        (n,) = struct.unpack_from(">I", buf, pos)
        return _unpack_map(buf, pos + 4, n)
    # Fixext types (skip cleanly)
    if b in (0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
        sz = 1 << (b - 0xD4)
        return buf[pos + 1 : pos + 1 + sz], pos + 1 + sz
    raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at offset {pos - 1}")


def _unpack_array(buf: bytes, pos: int, count: int) -> Tuple[List[Any], int]:
    out: List[Any] = []
    for _ in range(count):
        v, pos = _unpack_msgpack(buf, pos)
        out.append(v)
    return out, pos


def _unpack_map(buf: bytes, pos: int, count: int) -> Tuple[Dict[Any, Any], int]:
    out: Dict[Any, Any] = {}
    for _ in range(count):
        k, pos = _unpack_msgpack(buf, pos)
        v, pos = _unpack_msgpack(buf, pos)
        out[k] = v
    return out, pos


def _classify_kernarg_role(name: str, value_kind: str, address_space: str = "") -> str:
    low = (name or "").lower()
    vk = (value_kind or "").lower()
    if vk == "by_value" and not any(k in low for k in ("ptr", "addr", "sig", "buf", "win")):
        return "scalar"
    if vk == "hidden_block_count_x" or vk.startswith("hidden_"):
        return "hidden_runtime"
    if any(k in low for k in ("sig", "flag", "barrier", "sync", "cnt", "counter", "semaphore", "ticket")):
        return "flag_region"
    if any(k in low for k in ("ring", "head", "tail", "queue", "fifo")):
        return "ring_buffer"
    if any(k in low for k in ("peer_ptr", "ipc", "rank_ptr", "ptrs", "gpu_ptrs", "peer_buf")):
        return "peer_ptr_table"
    if any(k in low for k in ("win", "shmem", "symm", "heap", "gpu_data", "comm_buf", "scratch", "allreduce")):
        return "symmetric_heap"
    if vk == "global_buffer" or address_space == "global":
        return "local_buffer"
    return "scalar"


def _infer_ptr_form_from_args(args: List[Dict[str, Any]]) -> str:
    names = " ".join((a.get("name") or "").lower() for a in args)
    roles = {a.get("inferred_role") for a in args}
    if ("win" in names or "stride" in names or "lsa" in names) and ("base" in names or "rank" in names):
        return "flat_va_arith"
    if "peer_ptr_table" in roles:
        return "pointer_table"
    # AITER all_reduce.co exposes explicit GPU_0_SIG .. GPU_7_SIG pointer slots
    if "gpu_0_sig" in names or "gpu_1_sig" in names or ("gpu_data_addr" in names and "flag_region" in roles):
        return "pointer_table"
    return "srd_buffer_desc"


def _read_cstr(blob: bytes, off: int) -> str:
    if off < 0 or off >= len(blob):
        return ""
    end = blob.find(b"\x00", off)
    if end == -1:
        end = len(blob)
    return blob[off:end].decode("utf-8", errors="replace")


def parse_hsaco_metadata(co_path: str) -> Dict[str, Any]:
    """Parse ELF64 `.note` (`NT_AMDGPU_METADATA`) and DWARF section flags from an AMDGPU `.co` file."""
    result: Dict[str, Any] = {
        "schema": "hsim.hsaco_meta.v1",
        "path": co_path,
        "filename": os.path.basename(co_path),
        "is_elf64": False,
        "has_dwarf": False,
        "dwarf_sections": [],
        "amdhsa_version": [],
        "kernels": [],
        "error": "",
    }
    if not co_path or not os.path.isfile(co_path):
        result["error"] = f"file not found: {co_path}"
        return result

    try:
        with open(co_path, "rb") as f:
            data = f.read()
    except OSError as exc:
        result["error"] = str(exc)
        return result

    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        result["error"] = "not a little-endian ELF64 binary"
        return result

    result["is_elf64"] = True
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shoff + e_shnum * e_shentsize > len(data):
        result["error"] = "invalid ELF section header table"
        return result

    sections: List[Dict[str, Any]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, _sh_flags, _sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", data, off)
        sections.append({
            "name_off": sh_name,
            "type": sh_type,
            "offset": sh_offset,
            "size": sh_size,
        })

    shstr = b""
    if 0 <= e_shstrndx < len(sections):
        ss = sections[e_shstrndx]
        shstr = data[ss["offset"] : ss["offset"] + ss["size"]]

    dwarf_secs: List[str] = []
    note_sections: List[Dict[str, Any]] = []
    for sec in sections:
        sname = _read_cstr(shstr, sec["name_off"])
        sec["name"] = sname
        if sname.startswith(".debug_"):
            dwarf_secs.append(sname)
        if sec["type"] == SHT_NOTE or sname == ".note":
            note_sections.append(sec)

    result["dwarf_sections"] = sorted(set(dwarf_secs))
    result["has_dwarf"] = any(s in (".debug_info", ".debug_line") for s in dwarf_secs)

    for sec in note_sections:
        start = sec["offset"]
        end = min(len(data), start + sec["size"])
        pos = start
        while pos + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", data, pos)
            pos += 12
            name_raw = data[pos : pos + namesz].rstrip(b"\x00").decode("ascii", errors="replace")
            pos += (namesz + 3) & ~3
            desc = data[pos : pos + descsz]
            pos += (descsz + 3) & ~3
            if name_raw == "AMDGPU" and ntype == NT_AMDGPU_METADATA and desc:
                try:
                    decoded, _ = _unpack_msgpack(desc, 0)
                except Exception as exc:
                    result["error"] = f"msgpack decode failed: {exc}"
                    continue
                if isinstance(decoded, dict):
                    result["amdhsa_version"] = list(decoded.get("amdhsa.version") or [])
                    raw_kernels = decoded.get("amdhsa.kernels") or []
                    for rk in raw_kernels:
                        if not isinstance(rk, dict):
                            continue
                        args_out: List[Dict[str, Any]] = []
                        role_counts: Dict[str, int] = {}
                        for ra in rk.get(".args") or []:
                            if not isinstance(ra, dict):
                                continue
                            aname = str(ra.get(".name") or "")
                            vk = str(ra.get(".value_kind") or "")
                            aspace = str(ra.get(".address_space") or "")
                            if vk.startswith("hidden_"):
                                continue
                            role = _classify_kernarg_role(aname, vk, aspace)
                            if aname.lower() == "pad":
                                continue
                            role_counts[role] = role_counts.get(role, 0) + 1
                            args_out.append({
                                "name": aname,
                                "offset": int(ra.get(".offset", 0)),
                                "size": int(ra.get(".size", 0)),
                                "value_kind": vk,
                                "address_space": aspace,
                                "actual_access": str(ra.get(".actual_access") or ""),
                                "inferred_role": role,
                            })
                        result["kernels"].append({
                            "name": str(rk.get(".name") or ""),
                            "symbol": str(rk.get(".symbol") or ""),
                            "vgpr_count": int(rk.get(".vgpr_count", 0) or 0),
                            "sgpr_count": int(rk.get(".sgpr_count", 0) or 0),
                            "agpr_count": int(rk.get(".agpr_count", 0) or 0),
                            "lds_bytes": int(rk.get(".group_segment_fixed_size", 0) or 0),
                            "private_bytes": int(rk.get(".private_segment_fixed_size", 0) or 0),
                            "wavefront_size": int(rk.get(".wavefront_size", 64) or 64),
                            "max_flat_workgroup_size": int(rk.get(".max_flat_workgroup_size", 0) or 0),
                            "kernarg_segment_size": int(rk.get(".kernarg_segment_size", 0) or 0),
                            "ptr_form": _infer_ptr_form_from_args(args_out),
                            "role_counts": role_counts,
                            "args": args_out,
                        })
    return result


def summarize_hsaco_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a compact JSON-friendly summary of the primary kernel's metadata."""
    if not meta or not meta.get("kernels"):
        return {
            "has_metadata": False,
            "has_dwarf": bool(meta.get("has_dwarf")) if meta else False,
            "kernel_count": 0,
            "ptr_form": "srd_buffer_desc",
            "role_counts": {},
            "lds_bytes": 0,
            "private_bytes": 0,
            "vgpr_count": 0,
            "sgpr_count": 0,
            "agpr_count": 0,
            "args": [],
        }
    k0 = meta["kernels"][0]
    return {
        "has_metadata": True,
        "has_dwarf": bool(meta.get("has_dwarf")),
        "kernel_count": len(meta["kernels"]),
        "primary_kernel": k0["name"],
        "ptr_form": k0["ptr_form"],
        "role_counts": k0["role_counts"],
        "lds_bytes": k0["lds_bytes"],
        "private_bytes": k0.get("private_bytes", 0),
        "vgpr_count": k0["vgpr_count"],
        "sgpr_count": k0["sgpr_count"],
        "agpr_count": k0.get("agpr_count", 0),
        "wavefront_size": k0["wavefront_size"],
        "max_flat_workgroup_size": k0["max_flat_workgroup_size"],
        "kernarg_segment_size": k0["kernarg_segment_size"],
        "args": k0["args"][:32],
    }
