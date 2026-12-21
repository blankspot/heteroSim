#!/usr/bin/env python3
"""
hsim_image_ingest.py — Standalone Zero-Dependency Offline Docker Image Extractor for HeteroSim-GPU.

Run this script on ANY CPU-only machine that has Docker and your local ROCm inference image
(for example: lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915). No GPU and no pip packages
are required on the host!

Two-Tier Decoupled Workflow (Direct Browser Upload / Download):
  Tier 1 (Once per Docker image — model-independent):
    python3 hsim_image_ingest.py image-ingest \\
      --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \\
      --arch gfx942 --pack-mode curated \\
      --out sglang_v0519_gfx942_catalog.tar.gz

    -> Upload `sglang_v0519_gfx942_catalog.tar.gz` in HeteroSim UI -> Profiles & Kernels -> Image Catalogs.

  Tier 2 (Optional incremental backfill from UI `missing_kernels.json`):
    python3 hsim_image_ingest.py model-bind \\
      --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \\
      --arch gfx942 --missing-json missing_kernels.json \\
      --out model_bind_backfill.tar.gz

    -> Upload `model_bind_backfill.tar.gz` in HeteroSim UI with "Merge into existing catalog".
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional

SCRIPT_VERSION = "1.4.0"
CATALOG_SCHEMA = "hsim.image_catalog.v1"
STORE_SCHEMA = "hsim.kernel_store.v1"


# ---------------------------------------------------------------------------
# Shared stdlib-only HIP Fatbin (.so / .a / .o) & AMDGPU ELF Metadata Helper.
# Used identically on host (_scan_local_rootfs + unit tests) and injected into
# both Tier-1 (_CONTAINER_INGEST_PY) and Tier-2 (_CONTAINER_BIND_PY) container
# probes so .so/.a unpacking works seamlessly everywhere (zero GPU/HIP init).
# ---------------------------------------------------------------------------
_FATBIN_HELPER_PY = r'''
import hashlib as _fb_hashlib
import os as _fb_os
import shutil as _fb_shutil
import struct as _fb_struct
import subprocess as _fb_sp
import tempfile as _fb_tf
import zlib as _fb_zlib

_AMDGPU_MACH_MAP = {
    0x28: "gfx900",
    0x2A: "gfx902",
    0x2C: "gfx906",
    0x2E: "gfx908",
    0x3F: "gfx90a",
    0x40: "gfx90a",
    0x46: "gfx940",
    0x47: "gfx941",
    0x4C: "gfx942",
    0x4F: "gfx950",
    0x32: "gfx1030",
    0x41: "gfx1100",
    0x48: "gfx1200",
    0x4E: "gfx1201",
}


def _mp_unpack(buf, pos=0):
    """Minimal pure-Python MsgPack decoder for AMDHSA NT_AMDGPU_METADATA notes."""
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
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            out[k] = v
        return out, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        out = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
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
        n = buf[pos]
        return buf[pos + 1:pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2:pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4:pos + 4 + n], pos + 4 + n
    if b == 0xCA:
        return _fb_struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return _fb_struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return _fb_struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return _fb_struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return _fb_struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return _fb_struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return _fb_struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return _fb_struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return _fb_struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b == 0xD9:
        n = buf[pos]
        return buf[pos + 1:pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2:pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4:pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDD:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDE:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            out[k] = v
        return out, pos
    if b == 0xDF:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            out[k] = v
        return out, pos
    raise ValueError(f"Unsupported MsgPack tag 0x{b:02x}")


def inspect_amdgpu_co_bytes(raw_bytes):
    """Pure-Python ELF64 AMDGPU metadata inspector (NT_AMDGPU_METADATA MsgPack + .symtab/.dynsym + DWARF)."""
    info = {
        "is_amdgpu": False,
        "elf_arch": "",
        "has_dwarf": False,
        "lds_bytes": 0,
        "vgpr_count": 0,
        "agpr_count": 0,
        "sgpr_count": 0,
        "wave_size": 64,
        "kernels": [],
    }
    if not raw_bytes or len(raw_bytes) < 64 or raw_bytes[:4] != b"\x7fELF" or raw_bytes[4] != 2 or raw_bytes[5] != 1:
        return info
    e_machine = _fb_struct.unpack_from("<H", raw_bytes, 18)[0]
    e_flags = _fb_struct.unpack_from("<I", raw_bytes, 48)[0]
    info["is_amdgpu"] = (e_machine == 224)
    info["elf_arch"] = _AMDGPU_MACH_MAP.get(e_flags & 0xFF, "")
    e_phoff = _fb_struct.unpack_from("<Q", raw_bytes, 32)[0]
    e_shoff = _fb_struct.unpack_from("<Q", raw_bytes, 40)[0]
    e_phentsize, e_phnum = _fb_struct.unpack_from("<HH", raw_bytes, 54)
    e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", raw_bytes, 58)

    note_slices = []
    sections = {}
    if e_shoff and e_shentsize >= 64 and 0 < e_shnum < 4096 and e_shstrndx < e_shnum:
        shstr_hdr = e_shoff + e_shstrndx * e_shentsize
        if shstr_hdr + 40 <= len(raw_bytes):
            shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", raw_bytes, shstr_hdr + 24)
            shstr = raw_bytes[shstr_off:shstr_off + min(shstr_sz, 524288)]
            for i in range(e_shnum):
                off = e_shoff + i * e_shentsize
                if off + 64 > len(raw_bytes):
                    break
                sh_name, sh_type = _fb_struct.unpack_from("<II", raw_bytes, off)
                sh_offset, sh_size = _fb_struct.unpack_from("<QQ", raw_bytes, off + 24)
                sh_entsize = _fb_struct.unpack_from("<Q", raw_bytes, off + 56)[0]
                end_nm = shstr.find(b"\x00", sh_name)
                sname = shstr[sh_name:end_nm].decode("ascii", errors="ignore") if end_nm != -1 else ""
                sections[sname] = (i, sh_type, sh_offset, sh_size, sh_entsize)
                if sname in (".debug_info", ".debug_line"):
                    info["has_dwarf"] = True
                if (sh_type == 7 or sname == ".note") and sh_offset + sh_size <= len(raw_bytes):
                    note_slices.append((sh_offset, sh_size))

    if not note_slices and e_phoff and e_phnum and e_phentsize >= 56:
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 40 > len(raw_bytes):
                break
            p_type = _fb_struct.unpack_from("<I", raw_bytes, off)[0]
            if p_type == 4:
                p_offset = _fb_struct.unpack_from("<Q", raw_bytes, off + 8)[0]
                p_filesz = _fb_struct.unpack_from("<Q", raw_bytes, off + 32)[0]
                if p_offset + p_filesz <= len(raw_bytes):
                    note_slices.append((p_offset, p_filesz))

    kernels = []
    for n_off, n_sz in note_slices:
        p = n_off
        end = n_off + n_sz
        while p + 12 <= end:
            namesz, descsz, ntype = _fb_struct.unpack_from("<III", raw_bytes, p)
            p += 12
            name = raw_bytes[p:p + namesz].rstrip(b"\x00")
            p += (namesz + 3) & ~3
            desc = raw_bytes[p:p + descsz]
            p += (descsz + 3) & ~3
            if ntype == 32 and name == b"AMDGPU" and desc:
                try:
                    meta, _ = _mp_unpack(desc, 0)
                    if isinstance(meta, dict) and isinstance(meta.get("amdhsa.kernels"), list):
                        for k in meta["amdhsa.kernels"]:
                            if not isinstance(k, dict):
                                continue
                            kname = str(k.get(".name") or k.get(".symbol") or "").replace(".kd", "")
                            ksym = str(k.get(".symbol") or kname).replace(".kd", "")
                            if not kname:
                                continue
                            kernels.append({
                                "name": kname,
                                "symbol": ksym,
                                "vgpr_count": int(k.get(".vgpr_count", 0) or 0),
                                "agpr_count": int(k.get(".agpr_count", 0) or 0),
                                "sgpr_count": int(k.get(".sgpr_count", 0) or 0),
                                "lds_bytes": int(k.get(".group_segment_fixed_size", 0) or 0),
                                "wave_size": int(k.get(".wavefront_size", 64) or 64),
                            })
                except Exception:
                    pass

    # Fallback: read STT_FUNC symbols in .text if .note had no amdhsa.kernels
    if not kernels and ".text" in sections:
        text_idx = sections[".text"][0]
        for s_sec, str_sec in ((".symtab", ".strtab"), (".dynsym", ".dynstr")):
            if s_sec in sections and str_sec in sections:
                _, _, s_off, s_sz, s_ent = sections[s_sec]
                _, _, st_off, st_sz, _ = sections[str_sec]
                if s_ent < 24 or s_off + s_sz > len(raw_bytes) or st_off + st_sz > len(raw_bytes):
                    continue
                for pos in range(s_off, s_off + s_sz, s_ent):
                    st_name, st_info, _, st_shndx, _, st_size = _fb_struct.unpack_from("<IBBHQQ", raw_bytes, pos)
                    if st_shndx == text_idx and (st_info & 0xF) == 2 and st_size > 0:
                        end_s = raw_bytes.find(b"\x00", st_off + st_name, st_off + st_sz)
                        if end_s != -1:
                            nm = raw_bytes[st_off + st_name:end_s].decode("utf-8", errors="replace").replace(".kd", "")
                            if nm:
                                kernels.append({
                                    "name": nm,
                                    "symbol": nm,
                                    "vgpr_count": 0,
                                    "agpr_count": 0,
                                    "sgpr_count": 0,
                                    "lds_bytes": 0,
                                    "wave_size": 64,
                                })
                if kernels:
                    break

    info["kernels"] = kernels
    if kernels:
        info["vgpr_count"] = max(k["vgpr_count"] for k in kernels)
        info["agpr_count"] = max(k["agpr_count"] for k in kernels)
        info["sgpr_count"] = max(k["sgpr_count"] for k in kernels)
        info["lds_bytes"] = max(k["lds_bytes"] for k in kernels)
        info["wave_size"] = kernels[0].get("wave_size", 64) or 64
    return info


def _parse_uncompressed_clang_bundles(buf, target_arch):
    """Extract ALL AMDGPU ELF objects matching target_arch from uncompressed __CLANG_OFFLOAD_BUNDLE__ blocks."""
    out = []
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    pos = 0
    n = len(buf)
    while pos < n:
        mpos = buf.find(magic, pos)
        if mpos == -1 or mpos + 32 > n:
            break
        num_bundles = _fb_struct.unpack_from("<Q", buf, mpos + 24)[0]
        if num_bundles == 0 or num_bundles > 256:
            pos = mpos + 24
            continue
        cur = mpos + 32
        max_end = mpos + 32
        for _ in range(num_bundles):
            if cur + 24 > n:
                break
            b_off, b_sz, t_len = _fb_struct.unpack_from("<QQQ", buf, cur)
            cur += 24
            if cur + t_len > n or t_len > 1024:
                break
            triple = buf[cur:cur + t_len].decode("ascii", errors="ignore").lower()
            cur += t_len
            end_b = mpos + b_off + b_sz
            if end_b <= n and end_b > max_end:
                max_end = end_b
            if target_arch in triple and ("amdgcn" in triple or "hip" in triple) and b_sz > 64 and end_b <= n:
                cand = buf[mpos + b_off:end_b]
                if cand[:4] == b"\x7fELF":
                    out.append(cand)
        pos = max(mpos + 32, max_end)
    return out


def _decompress_ccob_blocks(buf, target_arch):
    """Extract AMDGPU ELFs from LLVM Compressed Offload Bundles (CCOB v1/v2/v3, zlib or zstd)."""
    out = []
    ccob_zstd_slices = []
    pos = 0
    n = len(buf)
    while pos < n:
        mpos = buf.find(b"CCOB", pos)
        if mpos == -1 or mpos + 16 > n:
            break
        ver, method = _fb_struct.unpack_from("<HH", buf, mpos + 4)
        if ver not in (1, 2, 3) or method not in (0, 1):
            pos = mpos + 4
            continue
        if ver == 1:
            if mpos + 12 > n:
                break
            uncomp_sz = _fb_struct.unpack_from("<I", buf, mpos + 8)[0]
            hdr_len = 12
            total_sz = 0
        elif ver == 2:
            if mpos + 24 > n:
                break
            total_sz, uncomp_sz = _fb_struct.unpack_from("<II", buf, mpos + 8)
            hdr_len = 24
        else:  # ver == 3
            if mpos + 32 > n:
                break
            total_sz, uncomp_sz = _fb_struct.unpack_from("<QQ", buf, mpos + 8)
            hdr_len = 32

        if uncomp_sz <= 32 or uncomp_sz > 256 * 1024 * 1024:
            pos = mpos + 4
            continue
        end_pos = (mpos + total_sz) if (total_sz > hdr_len and mpos + total_sz <= n) else n
        payload = buf[mpos + hdr_len:end_pos]
        decompressed = None
        if method == 0:  # zlib
            try:
                dobj = _fb_zlib.decompressobj()
                decompressed = dobj.decompress(payload, uncomp_sz + 1024)
            except Exception:
                try:
                    decompressed = _fb_zlib.decompress(payload)
                except Exception:
                    decompressed = None
        elif method == 1:  # zstd
            try:
                import zstandard as _zstd  # type: ignore
                dctx = _zstd.ZstdDecompressor()
                decompressed = dctx.decompress(payload, max_output_size=uncomp_sz + 1024)
            except Exception:
                decompressed = None
            if decompressed is None and total_sz > hdr_len and mpos + total_sz <= n:
                ccob_zstd_slices.append(buf[mpos:mpos + total_sz])

        if decompressed:
            out.extend(_parse_uncompressed_clang_bundles(decompressed, target_arch))
        pos = end_pos if (total_sz > hdr_len and end_pos > mpos) else (mpos + hdr_len)
    return out, ccob_zstd_slices


def _read_elf_fatbin_sections_from_bytes(data, max_sec_bytes=128 * 1024 * 1024):
    """Return list of raw bytes for .hip_fatbin sections in an ELF64 buffer (or [] if none)."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    e_shoff = _fb_struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", data, 58)
    if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shnum > 8192 or e_shstrndx >= e_shnum:
        return []
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    if shstr_hdr + 40 > len(data):
        return []
    shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", data, shstr_hdr + 24)
    shstr = data[shstr_off:shstr_off + min(shstr_sz, 524288)]
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 40 > len(data):
            break
        sh_name = _fb_struct.unpack_from("<I", data, off)[0]
        end_nm = shstr.find(b"\x00", sh_name)
        sname = shstr[sh_name:end_nm] if end_nm != -1 else b""
        if sname in (b".hip_fatbin", b".hipFatBinSegment", b"__hip_fatbin"):
            fb_off, fb_sz = _fb_struct.unpack_from("<QQ", data, off + 24)
            if 64 < fb_sz <= max_sec_bytes and fb_off + fb_sz <= len(data):
                secs.append(data[fb_off:fb_off + fb_sz])
    return secs


def _read_elf_fatbin_sections_from_file(filepath, max_sec_bytes=128 * 1024 * 1024):
    """Fast <1ms ELF64 header check; reads ONLY .hip_fatbin section bytes if present."""
    secs = []
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return []
            e_shoff = _fb_struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", hdr, 58)
            if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shnum > 8192 or e_shstrndx >= e_shnum:
                return []
            f.seek(e_shoff)
            sh_tbl = f.read(e_shnum * e_shentsize)
            shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", sh_tbl, e_shstrndx * e_shentsize + 24)
            f.seek(shstr_off)
            shstr = f.read(min(shstr_sz, 524288))
            for i in range(e_shnum):
                off = i * e_shentsize
                sh_name = _fb_struct.unpack_from("<I", sh_tbl, off)[0]
                end_nm = shstr.find(b"\x00", sh_name)
                sname = shstr[sh_name:end_nm] if end_nm != -1 else b""
                if sname in (b".hip_fatbin", b"__hip_fatbin"):
                    fb_off, fb_sz = _fb_struct.unpack_from("<QQ", sh_tbl, off + 24)
                    if 64 < fb_sz <= max_sec_bytes:
                        f.seek(fb_off)
                        secs.append(f.read(fb_sz))
    except Exception:
        return []
    return secs


def _iter_ar_fatbin_sections(ar_path, max_archive_bytes=256 * 1024 * 1024):
    """Parse Unix `ar` archive (.a) and return .hip_fatbin slices from member .o files."""
    secs = []
    try:
        sz = _fb_os.path.getsize(ar_path)
        if sz < 68 or sz > max_archive_bytes:
            return []
        with open(ar_path, "rb") as f:
            if f.read(8) != b"!<arch>\n":
                return []
            pos = 8
            while pos + 60 <= sz:
                f.seek(pos)
                hdr = f.read(60)
                if len(hdr) < 60 or hdr[58:60] != b"`\n":
                    break
                name = hdr[:16].decode("ascii", errors="ignore").strip()
                try:
                    m_sz = int(hdr[48:58].decode("ascii", errors="ignore").strip())
                except ValueError:
                    break
                data_start = pos + 60
                if m_sz > 64 and name not in ("/", "//", "/SYM64/"):
                    f.seek(data_start)
                    head4 = f.read(4)
                    if head4 == b"\x7fELF":
                        f.seek(data_start)
                        member_bytes = f.read(m_sz)
                        secs.extend(_read_elf_fatbin_sections_from_bytes(member_bytes))
                pos = data_start + m_sz + (m_sz & 1)
    except Exception:
        return []
    return secs


def _find_rocm_tool(names):
    for nm in names:
        for d in ("/opt/rocm/bin", "/opt/rocm/llvm/bin", "/usr/bin"):
            cand = _fb_os.path.join(d, nm)
            if _fb_os.path.isfile(cand) and _fb_os.access(cand, _fb_os.X_OK):
                return cand
        hit = _fb_shutil.which(nm)
        if hit:
            return hit
    return ""


def _unbundle_via_rocm_tools(filepath, target_arch, zstd_slices=None, max_cos=64):
    """Fallback using ROCm roc-obj-extract (multi-TU native) or clang-offload-bundler on CCOB slices."""
    extracted = []
    roc_extract = _find_rocm_tool(("roc-obj-extract",))
    if roc_extract and filepath:
        tmpd = _fb_tf.mkdtemp(prefix="hsim_rocobj_")
        try:
            _fb_sp.run(
                [roc_extract, "-o", tmpd, filepath],
                stdout=_fb_sp.DEVNULL,
                stderr=_fb_sp.DEVNULL,
                timeout=30,
                check=False,
            )
            for fn in sorted(_fb_os.listdir(tmpd)):
                if len(extracted) >= max_cos:
                    break
                fp = _fb_os.path.join(tmpd, fn)
                if not _fb_os.path.isfile(fp) or _fb_os.path.getsize(fp) <= 64:
                    continue
                low_fn = fn.lower()
                raw = open(fp, "rb").read()
                if raw[:4] != b"\x7fELF":
                    continue
                einfo = inspect_amdgpu_co_bytes(raw)
                if not einfo["is_amdgpu"]:
                    continue
                if (target_arch in low_fn) or (einfo["elf_arch"] == target_arch):
                    extracted.append(raw)
        except Exception:
            pass
        finally:
            _fb_shutil.rmtree(tmpd, ignore_errors=True)
        if extracted:
            return extracted

    bundler = _find_rocm_tool(("clang-offload-bundler",))
    if not bundler:
        return extracted

    inputs = list(zstd_slices or [])
    tmp_files = []
    try:
        if not inputs and filepath:
            probe_paths = [filepath]
        else:
            probe_paths = []
            for sl in inputs[:max_cos]:
                tf = _fb_tf.NamedTemporaryFile(suffix=".fatbin", delete=False)
                tf.write(sl)
                tf.close()
                tmp_files.append(tf.name)
                probe_paths.append(tf.name)
        for p_in in probe_paths:
            if len(extracted) >= max_cos:
                break
            try:
                out_lst = _fb_sp.check_output(
                    [bundler, "--type=o", f"--input={p_in}", "--list"],
                    stderr=_fb_sp.DEVNULL,
                    text=True,
                    timeout=10,
                )
            except Exception:
                continue
            targets = [ln.strip() for ln in out_lst.splitlines() if target_arch in ln.lower() and "amdgcn" in ln.lower()]
            for tgt in targets:
                if len(extracted) >= max_cos:
                    break
                tf_out = _fb_tf.NamedTemporaryFile(suffix=".co", delete=False)
                tf_out.close()
                tmp_files.append(tf_out.name)
                try:
                    _fb_sp.check_call(
                        [bundler, "--type=o", "--unbundle", f"--targets={tgt}", f"--input={p_in}", f"--output={tf_out.name}"],
                        stdout=_fb_sp.DEVNULL,
                        stderr=_fb_sp.DEVNULL,
                        timeout=12,
                    )
                    if _fb_os.path.isfile(tf_out.name) and _fb_os.path.getsize(tf_out.name) > 64:
                        raw = open(tf_out.name, "rb").read()
                        if raw[:4] == b"\x7fELF":
                            extracted.append(raw)
                except Exception:
                    pass
    finally:
        for p in tmp_files:
            try:
                _fb_os.unlink(p)
            except OSError:
                pass
    return extracted


def extract_all_fatbin_cos_for_arch(filepath, target_arch, max_cos=64):
    """
    Extract ALL target_arch AMDGPU ELF (.co) translation units from a HIP .so/.a/.o file.
    Returns list of (tu_index, raw_co_bytes, elf_info) deduplicated by SHA-256.
    Fast <1ms exit for host-only .so libraries without .hip_fatbin.
    """
    t_arch = target_arch.lower().strip()
    low_p = filepath.lower()
    if low_p.endswith(".a"):
        fb_secs = _iter_ar_fatbin_sections(filepath)
    else:
        fb_secs = _read_elf_fatbin_sections_from_file(filepath)

    if not fb_secs:
        return []

    raw_cos = []
    zstd_slices = []
    for sec in fb_secs:
        raw_cos.extend(_parse_uncompressed_clang_bundles(sec, t_arch))
        ccob_cos, z_sl = _decompress_ccob_blocks(sec, t_arch)
        raw_cos.extend(ccob_cos)
        zstd_slices.extend(z_sl)

    # If .hip_fatbin existed but pure-Python found 0 (e.g., zstd CCOB in ROCm 7.0), invoke roc-obj-extract / bundler
    if not raw_cos or zstd_slices:
        raw_cos.extend(_unbundle_via_rocm_tools(filepath, t_arch, zstd_slices=zstd_slices, max_cos=max_cos))

    deduped = []
    seen_sha = set()
    for raw in raw_cos:
        if len(deduped) >= max_cos:
            break
        if len(raw) <= 64 or raw[:4] != b"\x7fELF":
            continue
        h = _fb_hashlib.sha256(raw).hexdigest()
        if h in seen_sha:
            continue
        einfo = inspect_amdgpu_co_bytes(raw)
        if not einfo["is_amdgpu"]:
            continue
        if einfo["elf_arch"] and einfo["elf_arch"] != t_arch:
            continue
        seen_sha.add(h)
        deduped.append((len(deduped), raw, einfo))
    return deduped
'''

_FATBIN_NS: Dict[str, Any] = {}
exec(compile(_FATBIN_HELPER_PY, "<hsim_fatbin_helper>", "exec"), _FATBIN_NS)


def inspect_amdgpu_co_bytes(raw_bytes: bytes) -> Dict[str, Any]:
    return _FATBIN_NS["inspect_amdgpu_co_bytes"](raw_bytes)


def extract_all_fatbin_cos_for_arch(filepath: str, target_arch: str, max_cos: int = 64) -> List[Any]:
    return _FATBIN_NS["extract_all_fatbin_cos_for_arch"](filepath, target_arch, max_cos=max_cos)


# ---------------------------------------------------------------------------
# Embedded container-side probe script (runs inside `docker run --rm ...`)
# Uses ONLY Python stdlib + optional container packages (sglang/aiter/triton).
# NEVER initializes GPU / HIP / ROCR runtime — 100% CPU-safe!
# Builds the final .tar.gz / .json directly inside container and chowns ONLY
# that single output file to HOST_UID:HOST_GID so host cleanup never hits
# PermissionError on root-owned subdirectories.
# ---------------------------------------------------------------------------
_CONTAINER_INGEST_PY = r'''
import ast
import hashlib
import importlib.util
import io
import json
import os
import re
import struct
import sys
import tarfile
import time

OUT_DIR = sys.argv[1]
OUT_BASENAME = sys.argv[2]
TARGET_ARCH = sys.argv[3].lower().strip()
PACK_MODE = sys.argv[4].lower().strip()
MAX_CO_FILES = int(sys.argv[5])
MAX_CO_BYTES = int(sys.argv[6]) * 1024 * 1024
IMAGE_REF = sys.argv[7]
IMAGE_DIGEST = sys.argv[8]
CATALOG_ID = sys.argv[9]
HOST_UID = int(sys.argv[10])
HOST_GID = int(sys.argv[11])

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

t0 = time.time()


def log(msg):
    dt = time.time() - t0
    print(f"  [{dt:5.1f}s] {msg}", file=sys.stderr, flush=True)


_GFX_RE = re.compile(r"gfx[0-9][0-9a-f]{2,3}")
_SKIP_DIRS = {"__pycache__", ".git", "tests", "test", "docs", "examples", "benchmarks", "benchmark"}

# Fast C-level keyword tuples for scanning ELF string tables (no regex backtracking)
_SO_KEYWORDS = (
    b"rmsnorm", b"layernorm", b"rotary", b"_rope", b"rope_", b"moe_align", b"fused_moe",
    b"fmoe", b"per_token_group_quant", b"quant", b"topk", b"mla_decode",
    b"allreduce", b"all_reduce", b"fused_ar", b"qr_all_reduce", b"devicecomms", b"ranksignals",
    b"mori", b"deepep", b"deep_ep", b"shmem", b"alltoall", b"megamoe",
    b"paged_attn", b"flash_attn", b"sampler", b"silu_and_mul", b"gelu", b"gemm",
)
_NOISE_SO_SUBSTRS = (
    b"pyproperty", b"pybind11", b"pyinit_", b"hipgetdeviceproperties",
    b"hiplaunch", b"__cxa_", b"_zgv", b"_zti", b"_zts", b"_ztv",
    b"basic_string", b"allocator", b"char_traits",
)
_IDENT_BYTES = frozenset(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)


def _is_noise_sym_bytes(raw_sym):
    low = raw_sym.lower()
    for bad in _NOISE_SO_SUBSTRS:
        if bad in low:
            return True
    if raw_sym.endswith((b"D0Ev", b"D1Ev", b"D2Ev", b"C2ERKS_")):
        return True
    return False


def extract_explicit_gfx(text):
    m = _GFX_RE.search(text.lower())
    return m.group(0) if m else ""


def infer_meta(filename, symbol="", default_arch=""):
    raw = (os.path.basename(filename) + " " + (symbol or "")).lower()
    explicit_gfx = extract_explicit_gfx(raw)
    arch = default_arch.lower().strip()
    if explicit_gfx:
        arch = explicit_gfx
    elif "mi350" in raw or "mi355" in raw:
        arch = "gfx950"
    elif "mi300" in raw or "mi325" in raw:
        arch = "gfx942"
    elif not arch:
        arch = "shared"

    if any(k in raw for k in ("mxfp4", "fp4", "f4gemm", "f4f6")):
        prec = "fp4"
    elif any(k in raw for k in ("fp6", "f6gemm", "f6f4")):
        prec = "fp6"
    elif any(k in raw for k in ("int4", "i4")):
        prec = "int4"
    elif any(k in raw for k in ("fp8", "f8_", "a8w8", "i8fp8", "fp8gemm")):
        prec = "fp8"
    elif any(k in raw for k in ("int8", "i8gemm", "pertokeni8")):
        prec = "int8"
    elif any(k in raw for k in ("bf16", "b16", "fp16", "f16")):
        prec = "bf16"
    else:
        prec = "fp8"

    role = "other"
    if any(k in raw for k in ("allreduce", "all_reduce", "fused_ar_", "qr_all_reduce", "nccldevkernel_allreduce", "cross_device_reduce", "rccl_allreduce")):
        if "qnt" in raw or "quant" in raw:
            role = "allreduce_rmsnorm_qnt"
        elif "rmsnorm" in raw or "layernorm" in raw:
            role = "allreduce_rmsnorm"
        else:
            role = "comm_allreduce"
    elif any(k in raw for k in (
        "mori", "deepep", "deep_ep", "megamoe", "alltoall", "all_to_all",
        "ep_dispatch", "ep_combine", "dispatch_intra", "dispatch_inter",
        "combine_intra", "combine_inter", "rocshmem", "shmem_put", "shmem_get",
        "nccldevkernel_sendrecv", "nccldevkernel_allgather", "nccldevkernel_reducescatter",
    )):
        role = "mori_comm"
    elif "rccl" in raw or "nccldevkernel" in raw:
        role = "comm_allreduce"
    elif "mla" in raw:
        m_qs = re.search(r"qseqlen(\d+)", raw)
        qsl = int(m_qs.group(1)) if m_qs else 1
        role = "mla_decode_mtp" if qsl > 1 else "mla_decode"
    elif "fmha" in raw or "fwd_hd" in raw or "flash_attn" in raw:
        role = "fmha_prefill"
    elif re.search(r"(?:^|[^a-z])pa_", raw) or "paged_attn" in raw or "paged_attention" in raw or "reduce_pa" in raw:
        role = "paged_attn"
    elif "fmoe" in raw or "fused_moe" in raw or "moe_stage" in raw:
        if "stage2" in raw or "2stages" in raw or "s2" in raw:
            role = f"fmoe_{prec}_s2" if prec in ("fp8", "bf16", "int4", "int8") else "fmoe_fp8_s2"
        elif "stage1" in raw:
            role = f"fmoe_{prec}_s1"
        else:
            role = f"fmoe_{prec}" if prec in ("fp8", "bf16", "int4", "int8") else "fmoe_fp8"
    elif "topk" in raw or "biased_grouped_topk" in raw:
        role = "topk"
    elif "rmsnorm" in raw or "rms_norm" in raw or "layernorm" in raw or "fused_add_rms" in raw:
        role = "glue_rmsnorm"
    elif re.search(r"(?:^|[^a-z])rope(?:[^a-z]|$)|_rope|rope_", raw) or "rotary" in raw or "kv_cache" in raw or "reshape_and_cache" in raw or "concat_and_cache" in raw:
        role = "glue_rope_kv"
    elif "moe_align" in raw or "align_block_size" in raw or "moe_sum" in raw or "moe_permute" in raw or "moe_sort" in raw:
        role = "glue_moe_align"
    elif any(k in raw for k in ("quant", "dequant", "per_token_group_quant", "scaled_fp8", "silu_and_mul", "gelu_and_mul")):
        role = "glue_quant"
    elif any(k in raw for k in ("sampler", "verify_tree", "greedy", "top_k_top_p", "rejection_sample", "spec_decode")):
        role = "glue_sampler"
    elif any(k in raw for k in ("gemm", "flatmm", "tensile", "cijk_", "bpreshuffle", "f8_block_scale", "a8w8_", "a16w8_", "w8a8")):
        if "splitk" in raw or "m128_splitk" in raw:
            role = f"gemm_{prec}_skinny" if prec == "fp8" else f"gemm_{prec}"
        else:
            role = f"gemm_{prec}"

    tile_m = tile_n = tile_k = 0
    m3 = re.search(r"(?:_|^)(\d{2,3})x(\d{2,3})x(\d{2,3})(?:_|\.|$)", raw)
    if m3:
        tile_m, tile_n, tile_k = int(m3.group(1)), int(m3.group(2)), int(m3.group(3))
    else:
        m2 = re.search(r"(?:_|^)(\d{2,3})x(\d{2,3})(?:_|\.|$)", raw)
        if m2:
            tile_m, tile_n, tile_k = int(m2.group(1)), int(m2.group(2)), 128
        else:
            ms = re.search(r"subgu_(\d{2,3})", raw)
            if ms:
                tile_m, tile_n, tile_k = 32, int(ms.group(1)), 128

    split_k = "splitk" in raw or "split_k" in raw
    m_hd = re.search(r"hd(\d{2,3})", raw)
    head_dim = int(m_hd.group(1)) if m_hd else 0
    m_qs = re.search(r"qseqlen(\d+)", raw)
    q_seqlen = int(m_qs.group(1)) if m_qs else (1 if "mla" in raw else 0)
    m_gqa = re.search(r"gqaratio(\d+)|gqa(\d+)", raw)
    gqa_ratio = int(m_gqa.group(1) or m_gqa.group(2)) if m_gqa else 0

    return {
        "arch": arch,
        "role": role,
        "precision": prec,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "split_k": split_k,
        "head_dim": head_dim,
        "q_seqlen": q_seqlen,
        "gqa_ratio": gqa_ratio,
    }


def _read_elf64_strtabs(filepath, max_strtab_bytes=8 * 1024 * 1024):
    """Read only SHT_STRTAB sections (.dynstr/.strtab) of an ELF64 .so in milliseconds."""
    chunks = []
    total = 0
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return None
            e_shoff = struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum = struct.unpack_from("<HH", hdr, 58)
            if not e_shoff or e_shentsize < 40 or e_shnum == 0 or e_shnum > 4096:
                return None
            f.seek(e_shoff)
            sh_table = f.read(e_shnum * e_shentsize)
            for i in range(e_shnum):
                off = i * e_shentsize
                if off + 40 > len(sh_table):
                    break
                sh_type = struct.unpack_from("<I", sh_table, off + 4)[0]
                if sh_type != 3:  # SHT_STRTAB
                    continue
                sh_offset, sh_size = struct.unpack_from("<QQ", sh_table, off + 24)
                if sh_size <= 0 or sh_size > max_strtab_bytes or (total + sh_size) > max_strtab_bytes:
                    continue
                f.seek(sh_offset)
                chunks.append(f.read(sh_size))
                total += sh_size
        return chunks
    except Exception:
        return None


def scan_so_symbols_fast(filepath, max_hits=24):
    """Ultra-fast ELF64 string-table symbol scan (milliseconds even on 100MB+ .so files)."""
    sym_hits = set()
    strtabs = _read_elf64_strtabs(filepath)
    if strtabs:
        for tab in strtabs:
            low_tab = tab.lower()
            for kw in _SO_KEYWORDS:
                pos = 0
                per_kw = 0
                while per_kw < 6:
                    idx = low_tab.find(kw, pos)
                    if idx == -1:
                        break
                    start = tab.rfind(b"\x00", 0, idx) + 1
                    end = tab.find(b"\x00", idx + len(kw))
                    if end == -1:
                        end = min(len(tab), idx + 120)
                    pos = end + 1
                    if 6 <= (end - start) <= 120:
                        raw_sym = tab[start:end]
                        if not _is_noise_sym_bytes(raw_sym) and all(b in _IDENT_BYTES for b in raw_sym):
                            sym_hits.add(raw_sym.decode("ascii"))
                            per_kw += 1
                            if len(sym_hits) >= max_hits:
                                return sorted(sym_hits)
        return sorted(sym_hits)

    # Non-ELF fallback using C-speed bytes.find on bounded slice
    try:
        with open(filepath, "rb") as f:
            blob = f.read(4 * 1024 * 1024)
    except Exception:
        return []
    low_blob = blob.lower()
    n = len(blob)
    for kw in _SO_KEYWORDS:
        pos = 0
        per_kw = 0
        while per_kw < 4:
            idx = low_blob.find(kw, pos)
            if idx == -1:
                break
            s = idx
            e = idx + len(kw)
            s_min = max(0, s - 64)
            while s > s_min and blob[s - 1] in _IDENT_BYTES:
                s -= 1
            e_max = min(n, e + 64)
            while e < e_max and blob[e] in _IDENT_BYTES:
                e += 1
            pos = e
            if 6 <= (e - s) <= 120:
                raw_sym = blob[s:e]
                if not _is_noise_sym_bytes(raw_sym):
                    sym_hits.add(raw_sym.decode("ascii", errors="ignore"))
                    per_kw += 1
                    if len(sym_hits) >= max_hits:
                        return sorted(sym_hits)
    return sorted(sym_hits)


__HSIM_FATBIN_HELPER__


def find_pkg_dir(pkg_name):
    """Resolve package directory even for PEP 660 editable installs & common ROCm container workspaces."""
    try:
        spec = importlib.util.find_spec(pkg_name)
        if spec:
            locs = list(spec.submodule_search_locations or [])
            for loc in locs:
                if loc and os.path.isdir(loc):
                    return os.path.realpath(loc)
            if spec.origin and os.path.isfile(spec.origin):
                return os.path.realpath(os.path.dirname(spec.origin))
    except Exception:
        pass
    # Fallback 1: importlib.metadata direct_url.json (handles PEP 660 editable installs cleanly)
    try:
        import importlib.metadata as im
        dist = im.distribution(pkg_name)
        du_txt = dist.read_text("direct_url.json")
        if du_txt:
            du = json.loads(du_txt)
            url = str(du.get("url") or "")
            if url.startswith("file://"):
                root = url[7:]
                for cand in (
                    os.path.join(root, pkg_name),
                    os.path.join(root, "python", pkg_name),
                    os.path.join(root, "src", pkg_name),
                    root,
                ):
                    if os.path.isdir(cand):
                        return os.path.realpath(cand)
    except Exception:
        pass
    # Fallback 2: common container workspaces (e.g. /sgl-workspace/sglang, /sgl-workspace/aiter, /sgl-workspace/mori)
    for ws in ("/sgl-workspace", "/workspace", "/app", "/opt", "/root"):
        for cand in (
            os.path.join(ws, pkg_name, "python", pkg_name),
            os.path.join(ws, pkg_name, pkg_name),
            os.path.join(ws, pkg_name),
        ):
            if os.path.isdir(cand):
                return os.path.realpath(cand)
    return ""


def pkg_version(pkg_name):
    try:
        import importlib.metadata as im
        return im.version(pkg_name)
    except Exception:
        return ""


# 1. Versions & Framework Detection
log("Step 1/5: Detecting framework & ROCm package versions...")
versions = {}
for pkg in ("sglang", "vllm", "torch", "aiter", "sgl_kernel", "triton", "flash_attn", "mori", "deep_ep", "flydsl"):
    v = pkg_version(pkg)
    if v:
        versions[pkg] = v

rocm_ver = ""
for p in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
    if os.path.isfile(p):
        try:
            rocm_ver = open(p, "r", encoding="utf-8").read().strip()
            break
        except Exception:
            pass
if rocm_ver:
    versions["rocm"] = rocm_ver

sgl_dir = find_pkg_dir("sglang")
aiter_dir = find_pkg_dir("aiter")
aiter_meta_dir = find_pkg_dir("aiter_meta")
sglk_dir = find_pkg_dir("sgl_kernel")
mori_dir = find_pkg_dir("mori") or find_pkg_dir("mori_ep")
deepep_dir = find_pkg_dir("deep_ep") or find_pkg_dir("deepep")
flydsl_dir = find_pkg_dir("flydsl")
framework = "sglang" if ("sglang" in versions or sgl_dir) else ("vllm" if ("vllm" in versions or find_pkg_dir("vllm")) else "rocm")
log(f"  Detected framework={framework}, versions={versions}")
log(f"  Resolved dirs: sglang={sgl_dir or '-'}, aiter={aiter_dir or '-'}, aiter_meta={aiter_meta_dir or '-'}, mori={mori_dir or '-'}, deep_ep={deepep_dir or '-'}")


def _inspect_elf_dwarf_and_meta(raw_bytes):
    """Pure-Python ELF64 AMDGPU metadata (NT_AMDGPU_METADATA MsgPack + DWARF + .symtab)."""
    einfo = inspect_amdgpu_co_bytes(raw_bytes)
    return {
        "has_dwarf": bool(einfo.get("has_dwarf")),
        "lds_bytes": int(einfo.get("lds_bytes", 0)),
        "vgpr_count": int(einfo.get("vgpr_count", 0)),
        "agpr_count": int(einfo.get("agpr_count", 0)),
        "sgpr_count": int(einfo.get("sgpr_count", 0)),
        "wave_size": int(einfo.get("wave_size", 64) or 64),
        "kernels": einfo.get("kernels") or [],
    }


def _scan_comm_stack_inventory():
    """S0 Comm Stack Inventory: audit MORI-EP/CCO, ROCm DeepEP, AITER MegaMoE, Custom All-Reduce, rocSHMEM."""
    comm_api_pat = re.compile(
        r"\b(put_signal|signal_wait_until|wait_signal|shmem_put|shmem_get|sdma_put|quiet|fence|atomicAdd|atomic_add|all_reduce|allreduce|dispatch|combine)\b"
    )
    def _probe_dir_quick(root, max_files=120):
        src_files = 0
        bin_files = 0
        api_hits = set()
        markers = set()
        git_commit = ""
        if not root or not os.path.isdir(root):
            return {"present": False, "src_files": 0, "bin_files": 0, "api_hits": [], "markers": [], "commit": ""}
        for cand_git in (os.path.join(root, ".git", "HEAD"), os.path.join(os.path.dirname(root), ".git", "HEAD")):
            if os.path.isfile(cand_git):
                try:
                    git_commit = open(cand_git, "r", encoding="utf-8", errors="ignore").read().strip()[:40]
                    break
                except Exception:
                    pass
        scanned = 0
        for dp, dnames, fnames in os.walk(root):
            dnames[:] = [d for d in dnames if d not in _SKIP_DIRS]
            for fn in fnames:
                low = fn.lower()
                if low.endswith((".py", ".cu", ".hip", ".cpp", ".h", ".hpp")):
                    src_files += 1
                    if scanned < max_files:
                        scanned += 1
                        try:
                            fp = os.path.join(dp, fn)
                            if os.path.getsize(fp) <= 256_000:
                                txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                                for m in comm_api_pat.finditer(txt):
                                    api_hits.add(m.group(1))
                                low_txt = txt.lower()
                                for mk in ("epv1", "epv2", "mori_cco", "mori-cco", "mori_shmem", "megamoe", "flydsl", "custom_all_reduce", "rocshmem", "sdma", "lsa", "gda", "stride4g", "symm_heap"):
                                    if mk in low_txt:
                                        markers.add(mk)
                        except Exception:
                            pass
                elif low.endswith((".so", ".co", ".hsaco")):
                    bin_files += 1
        return {
            "present": True,
            "src_files": src_files,
            "bin_files": bin_files,
            "api_hits": sorted(api_hits)[:24],
            "markers": sorted(markers),
            "commit": git_commit,
        }

    aiter_probe_roots = [aiter_dir]
    if aiter_dir:
        aiter_parent = os.path.dirname(aiter_dir)
        for sub in ("csrc", "hsa"):
            cand = os.path.join(aiter_parent, sub)
            if os.path.isdir(cand):
                aiter_probe_roots.append(cand)
    if aiter_meta_dir and os.path.isdir(aiter_meta_dir):
        aiter_probe_roots.append(aiter_meta_dir)

    mori_probe_roots = []
    if mori_dir:
        mori_probe_roots.append(mori_dir)
        mori_repo = os.path.dirname(os.path.dirname(mori_dir)) if os.path.basename(os.path.dirname(mori_dir)) == "python" else os.path.dirname(mori_dir)
        for sub in ("src", "build", "include"):
            cand = os.path.join(mori_repo, sub)
            if os.path.isdir(cand):
                mori_probe_roots.append(cand)
    for ws_mori in ("/sgl-workspace/mori/build", "/workspace/mori/build", "/app/mori/build"):
        if os.path.isdir(ws_mori) and ws_mori not in mori_probe_roots:
            mori_probe_roots.append(ws_mori)
    mori_info = {"present": False, "src_files": 0, "bin_files": 0, "api_hits": set(), "markers": set(), "commit": ""}
    for r in mori_probe_roots:
        sub_inf = _probe_dir_quick(r, max_files=140)
        if sub_inf["present"]:
            mori_info["present"] = True
            mori_info["src_files"] += sub_inf["src_files"]
            mori_info["bin_files"] += sub_inf["bin_files"]
            mori_info["api_hits"].update(sub_inf["api_hits"])
            mori_info["markers"].update(sub_inf["markers"])
            if sub_inf["commit"] and not mori_info["commit"]:
                mori_info["commit"] = sub_inf["commit"]
    mori_info["api_hits"] = sorted(mori_info["api_hits"])[:32]
    mori_info["markers"] = sorted(mori_info["markers"])
    deepep_info = _probe_dir_quick(deepep_dir)
    aiter_info = {"present": False, "src_files": 0, "bin_files": 0, "api_hits": set(), "markers": set(), "commit": ""}
    for r in aiter_probe_roots:
        sub_inf = _probe_dir_quick(r, max_files=140)
        if sub_inf["present"]:
            aiter_info["present"] = True
            aiter_info["src_files"] += sub_inf["src_files"]
            aiter_info["bin_files"] += sub_inf["bin_files"]
            aiter_info["api_hits"].update(sub_inf["api_hits"])
            aiter_info["markers"].update(sub_inf["markers"])
            if sub_inf["commit"] and not aiter_info["commit"]:
                aiter_info["commit"] = sub_inf["commit"]
    aiter_info["api_hits"] = sorted(aiter_info["api_hits"])[:32]
    aiter_info["markers"] = sorted(aiter_info["markers"])
    sgl_comm_info = _probe_dir_quick(os.path.join(sgl_dir, "srt", "distributed") if sgl_dir else "", max_files=80)
    rocshmem_present = any(os.path.exists(p) for p in ("/opt/rocm/lib/librocshmem.a", "/opt/rocm/lib/librocshmem.so", "/opt/rocm/include/rocshmem"))
    rccl_present = any(os.path.exists(p) for p in ("/opt/rocm/lib/librccl.so", "/usr/lib/x86_64-linux-gnu/librccl.so"))

    def _form(info):
        if not info["present"]:
            return "absent"
        if info["src_files"] > 0 and info["bin_files"] > 0:
            return "source+binary"
        return "source" if info["src_files"] > 0 else "binary"

    mori_markers = set(mori_info["markers"])
    aiter_markers = set(aiter_info["markers"])
    has_megamoe = bool(flydsl_dir) or "megamoe" in aiter_markers or "flydsl" in aiter_markers
    has_custom_ar = "custom_all_reduce" in aiter_markers or "all_reduce" in set(aiter_info["api_hits"]) or "allreduce" in set(sgl_comm_info["api_hits"])
    has_quick_ar = "quick_all_reduce" in aiter_markers or any(
        os.path.exists(os.path.join(aiter_dir or "", p))
        for p in ("jit/build/module_quick_all_reduce.so", "ops/communication.py")
    )

    rows = [
        {
            "component": "MORI-EP",
            "role": "EP dispatch & combine (intranode / internode)",
            "form": _form(mori_info),
            "version_or_commit": versions.get("mori") or mori_info["commit"] or ("detected" if mori_info["present"] else "absent"),
            "involves_comm": True,
            "transports": [t for t in ("LSA", "SDMA", "GDA") if t.lower() in mori_markers] or (["LSA", "SDMA"] if mori_info["present"] else []),
            "extract_method": "Source+AST" if mori_info["src_files"] > 0 else ("ISA-fallback" if mori_info["present"] else "n/a"),
            "confidence": "high" if mori_info["src_files"] > 0 else ("low" if mori_info["present"] else "none"),
            "ep_variant": "EPv2 (MORI-CCO)" if ("epv2" in mori_markers or "mori_cco" in mori_markers) else ("EPv1 (MORI-SHMEM)" if mori_info["present"] else "unknown"),
            "api_hits": mori_info["api_hits"],
        },
        {
            "component": "MORI-CCO",
            "role": "Symmetric memory window & device-initiated LSA/SDMA/GDA API",
            "form": _form(mori_info) if ("mori_cco" in mori_markers or "lsa" in mori_markers or mori_info["present"]) else "absent",
            "version_or_commit": versions.get("mori") or mori_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA", "SDMA", "GDA"] if mori_info["present"] else [],
            "extract_method": "Source+AST" if mori_info["src_files"] > 0 else "ISA-fallback",
            "confidence": "high" if ("mori_cco" in mori_markers or "stride4g" in mori_markers) else ("medium" if mori_info["present"] else "none"),
            "api_hits": mori_info["api_hits"],
        },
        {
            "component": "ROCm DeepEP",
            "role": "Intranode channel producer/consumer ring buffer over xGMI",
            "form": _form(deepep_info),
            "version_or_commit": versions.get("deep_ep") or deepep_info["commit"] or ("detected" if deepep_info["present"] else "absent"),
            "involves_comm": True,
            "transports": ["LSA (xGMI)"] if deepep_info["present"] else [],
            "extract_method": "Source+AST" if deepep_info["src_files"] > 0 else "ISA-fallback",
            "confidence": "high" if deepep_info["src_files"] > 0 else ("low" if deepep_info["present"] else "none"),
            "api_hits": deepep_info["api_hits"],
        },
        {
            "component": "AITER MegaMoE",
            "role": "Single FlyDSL persistent kernel fusing dispatch + GEMM1/2 + combine",
            "form": ("source+binary" if has_megamoe else "absent"),
            "version_or_commit": versions.get("flydsl") or versions.get("aiter") or aiter_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA (write-through store + atomic)"] if has_megamoe else [],
            "extract_method": "MLIR/FlyDSL+DWARF" if has_megamoe else "n/a",
            "confidence": "high" if has_megamoe else "none",
            "api_hits": [a for a in aiter_info["api_hits"] if a in ("dispatch", "combine", "atomicAdd", "atomic_add", "fence")] if has_megamoe else [],
        },
        {
            "component": "AITER Custom All-Reduce",
            "role": "1-stage / 2-stage peer load/store & fused All-Reduce + RMSNorm",
            "form": _form(aiter_info) if has_custom_ar else "absent",
            "version_or_commit": versions.get("aiter") or aiter_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA (peer load/store)"] if has_custom_ar else [],
            "extract_method": "Source+AST+Fatbin" if aiter_info["src_files"] > 0 else "ISA-fallback",
            "confidence": "high" if has_custom_ar else "none",
            "api_hits": [a for a in aiter_info["api_hits"] if "all" in a or "fence" in a],
        },
        {
            "component": "AITER Quick All-Reduce",
            "role": "DeviceComms P2P FP16/BF16/INT8 quick all-reduce + RMSNorm",
            "form": _form(aiter_info) if has_quick_ar else "absent",
            "version_or_commit": versions.get("aiter") or aiter_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA (DeviceComms xGMI)"] if has_quick_ar else [],
            "extract_method": "Source+Fatbin" if has_quick_ar else "n/a",
            "confidence": "high" if has_quick_ar else "none",
            "api_hits": ["qr_all_reduce", "DeviceComms::allreduce"] if has_quick_ar else [],
        },
        {
            "component": "rocSHMEM",
            "role": "OpenSHMEM-style device API (IPC / RO / GDA backends)",
            "form": "binary" if rocshmem_present else "absent",
            "version_or_commit": rocm_ver if rocshmem_present else "absent",
            "involves_comm": True,
            "transports": ["IPC", "RO", "GDA"] if rocshmem_present else [],
            "extract_method": "DWARF/ISA-fallback" if rocshmem_present else "n/a",
            "confidence": "medium" if rocshmem_present else "none",
            "api_hits": [],
        },
        {
            "component": "RCCL",
            "role": "ROCm Collective Communications Library (Ring/Tree/MSCCL++)",
            "form": "binary" if rccl_present else "absent",
            "version_or_commit": rocm_ver if rccl_present else "absent",
            "involves_comm": True,
            "transports": ["xGMI", "SDMA", "RDMA"] if rccl_present else [],
            "extract_method": "Library-ABI" if rccl_present else "n/a",
            "confidence": "high" if rccl_present else "none",
            "api_hits": [],
        },
    ]
    detected_names = [r["component"] for r in rows if r["form"] != "absent"]
    log(f"  S0 Comm Stack detected ({len(detected_names)}/{len(rows)}): {', '.join(detected_names) or 'none'}")
    return {
        "schema": "hsim.comm_inventory.v1",
        "components": rows,
        "init_params": {
            "mori_shmem_static_heap_gb": 4.0,
            "recommended_transport": "LSA+SDMA" if mori_info["present"] else "LSA",
            "megamoe_detected": has_megamoe,
            "sglang_distributed_api_hits": sgl_comm_info["api_hits"],
        },
    }

comm_inventory = _scan_comm_stack_inventory()

# 2. ServerArgs AST extraction (CPU-safe, no GPU import)
log("Step 2/5: Extracting ServerArgs defaults & operator registry...")
server_args_defaults = {}
if sgl_dir:
    sa_path = os.path.join(sgl_dir, "srt", "server_args.py")
    if os.path.isfile(sa_path):
        try:
            tree = ast.parse(open(sa_path, "r", encoding="utf-8", errors="ignore").read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == "ServerArgs":
                    for stmt in node.body:
                        target_name = None
                        val_node = None
                        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                            target_name = stmt.target.id
                            val_node = stmt.value
                        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                            target_name = stmt.targets[0].id
                            val_node = stmt.value
                        if not target_name or val_node is None:
                            continue
                        if isinstance(val_node, ast.Call):
                            for kw in val_node.keywords:
                                if kw.arg == "default":
                                    val_node = kw.value
                                    break
                        try:
                            val = ast.literal_eval(val_node)
                            if isinstance(val, (str, int, float, bool, type(None))):
                                server_args_defaults[target_name] = val
                        except Exception:
                            pass
        except Exception:
            pass

# 3. Registry inventory (AST/regex scan of sglang/srt/layers + sgl_kernel)
registry_ops = []
reg_roots = []
if sgl_dir:
    reg_roots.append(("sglang", os.path.join(sgl_dir, "srt", "layers")))
    kdir = os.path.join(sgl_dir, "kernels")
    if os.path.isdir(kdir):
        reg_roots.append(("sglang.kernels", kdir))
if sglk_dir:
    reg_roots.append(("sgl_kernel", sglk_dir))

seen_reg = set()
_REG_DEF_RE = re.compile(
    r"def\s+([a-zA-Z0-9_]*(?:gemm|moe|mla|attn|rmsnorm|rope|quant|topk|allreduce|alltoall|sampler|cache)[a-zA-Z0-9_]*)\s*\("
)
for mod_label, root in reg_roots:
    if not os.path.isdir(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            fp = os.path.join(dirpath, fn)
            try:
                if os.path.getsize(fp) > 512_000:
                    continue
                src = open(fp, "r", encoding="utf-8", errors="ignore").read()
                for m in _REG_DEF_RE.finditer(src):
                    op_nm = m.group(1)
                    if op_nm.startswith("_") or op_nm in seen_reg:
                        continue
                    seen_reg.add(op_nm)
                    registry_ops.append({
                        "name": op_nm,
                        "module": mod_label,
                        "file": os.path.relpath(fp, root),
                    })
                    if len(registry_ops) >= 600:
                        break
            except Exception:
                pass
        if len(registry_ops) >= 600:
            break

# 4. Scan target-arch .co / .hsaco binaries and unpack ALL HIP .so/.a fatbins
log(f"Step 3/5: Scanning {TARGET_ARCH} .co/.hsaco kernels & unpacking HIP .so/.a fatbins...")
search_dirs = []
seen_roots = set()
def _add_search(tag, path_cand):
    if path_cand and os.path.isdir(path_cand):
        rp = os.path.realpath(path_cand)
        if rp not in seen_roots:
            seen_roots.add(rp)
            search_dirs.append((tag, rp))

if aiter_dir:
    _add_search("aiter_co", aiter_dir)
    _add_search("aiter_co", os.path.join(os.path.dirname(aiter_dir), "hsa"))
    _add_search("aiter_co", os.path.join(aiter_dir, "jit", "build"))
if aiter_meta_dir:
    _add_search("aiter_co", aiter_meta_dir)
    _add_search("aiter_co", os.path.join(aiter_meta_dir, "hsa"))
for ws_hsa in (
    "/sgl-workspace/aiter/hsa", "/workspace/aiter/hsa", "/app/aiter/hsa",
    "/sgl-workspace/aiter/aiter/jit/build", "/root/.aiter",
):
    _add_search("aiter_co", ws_hsa)
if mori_dir:
    _add_search("mori_co", mori_dir)
    mori_parent = os.path.dirname(os.path.dirname(mori_dir)) if os.path.basename(os.path.dirname(mori_dir)) == "python" else os.path.dirname(mori_dir)
    _add_search("mori_co", os.path.join(mori_parent, "build"))
for ws_mori in ("/sgl-workspace/mori/build", "/workspace/mori/build", "/app/mori/build"):
    _add_search("mori_co", ws_mori)
if deepep_dir:
    _add_search("deepep_co", deepep_dir)
    _add_search("deepep_co", os.path.join(os.path.dirname(deepep_dir), "build"))
if sglk_dir:
    _add_search("sgl_kernel_so", sglk_dir)
if sgl_dir:
    _add_search("sglang_co", sgl_dir)
for triton_cache in ("/root/.triton", "/tmp/.triton"):
    _add_search("triton_cache", triton_cache)
for rocm_sub, src_tag in (
    ("/opt/rocm/lib/hipblaslt/library", "hipblaslt"),
    ("/opt/rocm/lib/rocblas/library", "rocblas"),
):
    _add_search(src_tag, rocm_sub)

# Explicit high-value ROCm collective binary files (.so / .a) to unbundle if present
explicit_comm_libs = []
for comm_lib, comm_tag in (
    ("/opt/rocm/lib/librccl.so", "rccl_comm"),
    ("/opt/rocm/lib/librocshmem.a", "rocshmem_comm"),
    ("/opt/rocm/lib/librocshmem.so", "rocshmem_comm"),
):
    if os.path.isfile(comm_lib):
        explicit_comm_libs.append((comm_tag, os.path.realpath(comm_lib)))

entries = []
co_candidates = []  # (priority, src_abs_or_None, entry_idx, raw_bytes_or_None, companion_roles)
seen_paths = set()
seen_so_keys = set()
skipped_wrong_arch = 0
so_scanned = 0
fatbin_extracted = 0
fatbin_so_unpacked = 0


def _classify_fatbin_tu(so_fn, elf_info):
    """Classify an unbundled AMDGPU .co TU using its real NT_AMDGPU_METADATA / .symtab kernel names."""
    kernels = elf_info.get("kernels") or []
    role_priority = {
        "mori_comm": 100,
        "allreduce_rmsnorm_qnt": 98,
        "allreduce_rmsnorm": 97,
        "comm_allreduce": 96,
        "mla_decode_mtp": 92,
        "mla_decode": 91,
        "fmha_prefill": 90,
        "paged_attn": 89,
        "fmoe_fp8": 88,
        "fmoe_fp8_s2": 87,
        "fmoe_fp8_s1": 86,
        "fmoe_bf16": 85,
        "topk": 84,
        "glue_rmsnorm": 82,
        "glue_rope_kv": 81,
        "glue_moe_align": 80,
        "glue_quant": 79,
        "glue_sampler": 78,
        "gemm_fp8": 75,
        "gemm_fp8_skinny": 74,
        "gemm_bf16": 73,
    }
    by_role = {}
    for k in kernels:
        kn = k.get("name") or k.get("symbol") or ""
        if not kn:
            continue
        km = infer_meta(kn, symbol=kn, default_arch=TARGET_ARCH)
        if km["role"] == "other":
            km = infer_meta(so_fn, symbol=kn, default_arch=TARGET_ARCH)
        r = km["role"]
        if r not in by_role:
            by_role[r] = (km, kn)
    if not by_role:
        fm = infer_meta(so_fn, default_arch=TARGET_ARCH)
        return fm, "", []
    non_other = [(r, v) for r, v in by_role.items() if r != "other"]
    if non_other:
        non_other.sort(key=lambda rv: (-role_priority.get(rv[0], 50), rv[0]))
        prim_role, (prim_meta, prim_sym) = non_other[0]
        companions = [(r, vm, vsym) for r, (vm, vsym) in non_other[1:]]
        return prim_meta, prim_sym, companions
    _, (prim_meta, prim_sym) = next(iter(by_role.items()))
    return prim_meta, prim_sym, []


def _ingest_fatbin_file(fp, fn, src_tag, rel_origin, max_cos=32):
    global fatbin_extracted, fatbin_so_unpacked
    tus = extract_all_fatbin_cos_for_arch(fp, TARGET_ARCH, max_cos=max_cos)
    if not tus:
        return
    fatbin_so_unpacked += 1
    stem_base = re.sub(r"(\.abi3|\.cpython-[^./]+)?(\.so(\.[0-9]+)*|\.a)$", "", fn, flags=re.IGNORECASE)
    stem_base = re.sub(r"[^a-zA-Z0-9._-]", "_", stem_base)
    for tu_idx, co_bytes, elf_info in tus:
        if len(co_bytes) > 12 * 1024 * 1024:
            continue
        fmeta, prim_sym, companions = _classify_fatbin_tu(fn, elf_info)
        fatbin_extracted += 1
        sym_slug = re.sub(r"[^a-zA-Z0-9_]", "_", prim_sym)[:28].strip("_") if prim_sym else ""
        suffix = f"_{sym_slug}" if (sym_slug and len(tus) > 1) else (f"_tu{tu_idx}" if len(tus) > 1 else "")
        co_fn = f"{stem_base}{suffix}_{TARGET_ARCH}_fb.co"
        k_names = [k.get("name") or k.get("symbol") or "" for k in (elf_info.get("kernels") or []) if (k.get("name") or k.get("symbol"))]
        src_label = (
            "mori_fatbin_co" if src_tag == "mori_co"
            else "deepep_fatbin_co" if src_tag == "deepep_co"
            else "aiter_fatbin_co" if src_tag == "aiter_co"
            else "sgl_kernel_fatbin_co" if src_tag == "sgl_kernel_so"
            else f"{src_tag}_fatbin_co"
        )
        fentry = {
            "id": f"{CATALOG_ID}:fatbin:{len(entries)}",
            "filename": co_fn,
            "arch": TARGET_ARCH,
            "role": fmeta["role"],
            "precision": fmeta["precision"],
            "source": src_label,
            "rel_path": "",
            "origin_path": rel_origin,
            "has_binary": False,
            "tile_m": fmeta["tile_m"],
            "tile_n": fmeta["tile_n"],
            "tile_k": fmeta["tile_k"],
            "split_k": fmeta["split_k"],
            "head_dim": fmeta["head_dim"],
            "q_seqlen": fmeta["q_seqlen"],
            "gqa_ratio": fmeta["gqa_ratio"],
            "size_bytes": len(co_bytes),
            "sha256": "",
            "symbol": prim_sym,
            "has_dwarf": bool(elf_info.get("has_dwarf")),
            "lds_bytes": int(elf_info.get("lds_bytes", 0)),
            "vgpr_count": int(elf_info.get("vgpr_count", 0)),
            "sgpr_count": int(elf_info.get("sgpr_count", 0)),
            "wave_size": int(elf_info.get("wave_size", 64) or 64),
            "extra": {
                "source_kind": "hip_fatbin",
                "origin_library": fn,
                "tu_index": tu_idx,
                "kernel_count": len(k_names),
                "kernels": k_names[:32],
            },
        }
        fidx = len(entries)
        entries.append(fentry)
        r = fmeta["role"]
        if r in ("mori_comm", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt", "comm_allreduce"):
            prio = 185
        elif r.startswith(("glue_", "topk", "mla_", "fmoe_", "fmha_", "paged_", "gemm_")):
            prio = 170
        else:
            prio = 110
        if src_tag in ("mori_co", "deepep_co", "aiter_co", "sgl_kernel_so"):
            prio += 10
        co_candidates.append((prio, None, fidx, co_bytes, companions))


for src_tag, root in search_dirs:
    if not os.path.isdir(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS
            and not (extract_explicit_gfx(d) and extract_explicit_gfx(d) != TARGET_ARCH)
        ]
        dir_gfx = extract_explicit_gfx(dirpath)
        if dir_gfx and dir_gfx != TARGET_ARCH:
            continue

        for fn in sorted(filenames):
            low_fn = fn.lower()
            is_co = low_fn.endswith((".co", ".hsaco"))
            is_so_or_a = (
                (not is_co)
                and (
                    low_fn.endswith(".so")
                    or ".so." in low_fn
                    or (low_fn.endswith(".a") and src_tag in ("mori_co", "deepep_co", "aiter_co"))
                )
                and src_tag in ("aiter_co", "sgl_kernel_so", "sglang_co", "mori_co", "deepep_co", "triton_cache")
            )
            if not is_co and not is_so_or_a:
                continue

            # Fast pre-filter: skip any file explicitly tagged for another gfx arch BEFORE stat/read
            fn_gfx = extract_explicit_gfx(low_fn)
            if fn_gfx and fn_gfx != TARGET_ARCH:
                skipped_wrong_arch += 1
                continue
            # In hipblaslt/rocblas, require explicit TARGET_ARCH tag in filename or dirpath
            if src_tag in ("hipblaslt", "rocblas") and fn_gfx != TARGET_ARCH and dir_gfx != TARGET_ARCH:
                skipped_wrong_arch += 1
                continue

            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            rp_fp = os.path.realpath(fp)
            if rp_fp in seen_paths:
                continue
            seen_paths.add(rp_fp)

            if is_co:
                try:
                    sz = os.path.getsize(fp)
                except OSError:
                    continue
                if sz <= 64:
                    continue
                meta = infer_meta(fn, default_arch=TARGET_ARCH if (dir_gfx == TARGET_ARCH or fn_gfx == TARGET_ARCH) else "")
                if meta["arch"] not in (TARGET_ARCH, "shared"):
                    skipped_wrong_arch += 1
                    continue
                rel_src = os.path.relpath(fp, root)
                entry = {
                    "id": f"{CATALOG_ID}:{src_tag}:{len(entries)}",
                    "filename": fn,
                    "arch": meta["arch"],
                    "role": meta["role"],
                    "precision": meta["precision"],
                    "source": src_tag,
                    "rel_path": "",
                    "origin_path": rel_src,
                    "has_binary": False,
                    "tile_m": meta["tile_m"],
                    "tile_n": meta["tile_n"],
                    "tile_k": meta["tile_k"],
                    "split_k": meta["split_k"],
                    "head_dim": meta["head_dim"],
                    "q_seqlen": meta["q_seqlen"],
                    "gqa_ratio": meta["gqa_ratio"],
                    "size_bytes": sz,
                    "sha256": "",
                    "symbol": "",
                }
                idx = len(entries)
                entries.append(entry)

                # Priority favors AITER / MORI / DeepEP / SGLang .co over generic ROCm Tensile .hsaco
                prio = 0
                if src_tag in ("aiter_co", "mori_co", "deepep_co"):
                    prio += 95
                elif src_tag in ("sglang_co", "triton_cache"):
                    prio += 70
                elif src_tag == "hipblaslt":
                    prio += 20
                elif src_tag == "rocblas":
                    prio += 10
                if meta["arch"] == TARGET_ARCH:
                    prio += 15
                if entry["role"] != "other":
                    prio += 30
                if entry["role"].startswith(("glue_", "fmoe_", "mla_", "gemm_fp8", "allreduce", "comm_", "mori_", "topk", "fmha_", "paged_")):
                    prio += 25
                if sz <= 512 * 1024:
                    prio += 12
                elif sz <= 2 * 1024 * 1024:
                    prio += 5
                co_candidates.append((prio, fp, idx, None, []))

            elif is_so_or_a:
                so_scanned += 1
                rel_origin = os.path.relpath(fp, root)
                if not low_fn.endswith(".a"):
                    sym_hits = scan_so_symbols_fast(fp, max_hits=24)
                    for sym in sym_hits:
                        k_so = (fn, sym)
                        if k_so in seen_so_keys:
                            continue
                        seen_so_keys.add(k_so)
                        meta = infer_meta(fn, symbol=sym, default_arch=TARGET_ARCH)
                        if meta["role"] == "other":
                            continue
                        if meta["arch"] not in (TARGET_ARCH, "shared"):
                            continue
                        entries.append({
                            "id": f"{CATALOG_ID}:so:{len(entries)}",
                            "filename": f"{fn}::{sym}",
                            "arch": meta["arch"],
                            "role": meta["role"],
                            "precision": meta["precision"],
                            "source": "mori_so" if src_tag == "mori_co" else ("sgl_kernel_so" if "sgl" in src_tag else "aiter_so"),
                            "rel_path": "",
                            "origin_path": rel_origin,
                            "has_binary": False,
                            "tile_m": meta["tile_m"],
                            "tile_n": meta["tile_n"],
                            "tile_k": meta["tile_k"],
                            "split_k": meta["split_k"],
                            "head_dim": meta["head_dim"],
                            "q_seqlen": meta["q_seqlen"],
                            "gqa_ratio": meta["gqa_ratio"],
                            "size_bytes": 0,
                            "sha256": "",
                            "symbol": sym,
                        })
                # Unbundle ALL real TARGET_ARCH .co translation units from any .so/.a containing .hip_fatbin!
                _ingest_fatbin_file(fp, fn, src_tag, rel_origin, max_cos=32)

# Also unbundle ROCm collective libraries (librccl.so / librocshmem.a) with a modest per-lib TU cap
for comm_tag, comm_fp in explicit_comm_libs:
    if comm_fp in seen_paths:
        continue
    seen_paths.add(comm_fp)
    so_scanned += 1
    _ingest_fatbin_file(comm_fp, os.path.basename(comm_fp), comm_tag, comm_fp, max_cos=12)

log(f"  Indexed {len(entries)} {TARGET_ARCH} kernels ({len(co_candidates)} .co/.hsaco candidates, {fatbin_extracted} fatbin .co TUs unbundled from {fatbin_so_unpacked} .so/.a libs, {so_scanned} .so/.a scanned, {skipped_wrong_arch} non-{TARGET_ARCH} skipped)")

# 5. Select curated / full .co binaries with 3-pass role-guarantee + shape diversity
log(f"Step 4/5: Selecting up to {MAX_CO_FILES} .co binaries (budget {MAX_CO_BYTES // (1024*1024)} MB, mode={PACK_MODE})...")
packed_co_count = 0
packed_co_bytes = 0
selected_co_files = []  # (src_fp_or_None, safe_fn, raw_bytes_or_None)

if PACK_MODE in ("curated", "full") and co_candidates:
    co_candidates.sort(key=lambda t: (-t[0], entries[t[2]]["size_bytes"]))
    seen_sha = set()
    seen_role_prec = {}
    seen_sig = {}
    used_names = set()

    # Pass 0: Guarantee at least 2 real .co binaries per (role, precision)
    # Pass 1: Maximize shape/tile diversity (up to 2 per role+prec+tile+splitK+qseqlen)
    # Pass 2: Fill remaining budget in priority order
    pass_modes = ("role", "shape", "fill") if PACK_MODE == "curated" else ("fill",)
    for pmode in pass_modes:
        for prio, fp, idx, inline_bytes, companions in co_candidates:
            if packed_co_count >= MAX_CO_FILES or packed_co_bytes >= MAX_CO_BYTES:
                break
            e = entries[idx]
            if e["has_binary"]:
                continue
            sz = e["size_bytes"]
            if sz > 12 * 1024 * 1024 or (packed_co_bytes + sz) > MAX_CO_BYTES:
                continue

            rp = (e["role"], e["precision"])
            sig = (e["role"], e["precision"], e["tile_m"], e["tile_n"], e["split_k"], e["q_seqlen"], e["head_dim"])
            if pmode == "role":
                # Also admit if any companion role in this multi-kernel fatbin TU still needs coverage
                needs_prim = (e["role"] != "other" and seen_role_prec.get(rp, 0) < 2)
                needs_comp = any(seen_role_prec.get((cr, cm["precision"]), 0) < 2 for cr, cm, _ in (companions or []))
                if not needs_prim and not needs_comp:
                    continue
            elif pmode == "shape":
                if seen_sig.get(sig, 0) >= 2:
                    continue

            try:
                if inline_bytes is not None:
                    data_bytes = inline_bytes
                else:
                    with open(fp, "rb") as f:
                        data_bytes = f.read()
                digest = hashlib.sha256(data_bytes).hexdigest()
            except Exception:
                continue
            if digest in seen_sha:
                continue
            seen_sha.add(digest)
            seen_role_prec[rp] = seen_role_prec.get(rp, 0) + 1
            seen_sig[sig] = seen_sig.get(sig, 0) + 1

            safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", e["filename"])
            if not safe_fn.endswith((".co", ".hsaco")):
                safe_fn += ".co"
            if safe_fn in used_names:
                stem, ext = os.path.splitext(safe_fn)
                safe_fn = f"{stem}_{packed_co_count}{ext}"
            used_names.add(safe_fn)

            elf_meta = _inspect_elf_dwarf_and_meta(data_bytes)
            e["filename"] = safe_fn
            e["rel_path"] = f"co/{safe_fn}"
            e["has_binary"] = True
            e["sha256"] = digest
            e["has_dwarf"] = elf_meta["has_dwarf"]
            e["lds_bytes"] = elf_meta["lds_bytes"]
            e["vgpr_count"] = elf_meta["vgpr_count"]
            e["sgpr_count"] = elf_meta["sgpr_count"]
            e["wave_size"] = elf_meta["wave_size"]
            if not e.get("symbol") and elf_meta.get("kernels"):
                e["symbol"] = elf_meta["kernels"][0].get("name", "")
            selected_co_files.append((fp, safe_fn, inline_bytes))
            packed_co_count += 1
            packed_co_bytes += sz

            # Emit zero-copy companion role entries for multi-kernel fatbin .co TUs
            for comp_role, comp_meta, comp_sym in (companions or []):
                crp = (comp_role, comp_meta["precision"])
                seen_role_prec[crp] = seen_role_prec.get(crp, 0) + 1
                entries.append({
                    "id": f"{CATALOG_ID}:fatbin_sym:{len(entries)}",
                    "filename": safe_fn,
                    "arch": TARGET_ARCH,
                    "role": comp_role,
                    "precision": comp_meta["precision"],
                    "source": e["source"],
                    "rel_path": f"co/{safe_fn}",
                    "origin_path": e.get("origin_path", ""),
                    "has_binary": True,
                    "tile_m": comp_meta["tile_m"],
                    "tile_n": comp_meta["tile_n"],
                    "tile_k": comp_meta["tile_k"],
                    "split_k": comp_meta["split_k"],
                    "head_dim": comp_meta["head_dim"],
                    "q_seqlen": comp_meta["q_seqlen"],
                    "gqa_ratio": comp_meta["gqa_ratio"],
                    "size_bytes": sz,
                    "sha256": digest,
                    "symbol": comp_sym,
                    "has_dwarf": elf_meta["has_dwarf"],
                    "lds_bytes": elf_meta["lds_bytes"],
                    "vgpr_count": elf_meta["vgpr_count"],
                    "sgpr_count": elf_meta["sgpr_count"],
                    "wave_size": elf_meta["wave_size"],
                    "extra": e.get("extra", {}),
                })

role_counts = {}
packed_role_counts = {}
for e in entries:
    role_counts[e["role"]] = role_counts.get(e["role"], 0) + 1
    if e["has_binary"]:
        packed_role_counts[e["role"]] = packed_role_counts.get(e["role"], 0) + 1

catalog_meta = {
    "schema": "hsim.image_catalog.v1",
    "pack_kind": "image_ingest",
    "catalog_id": CATALOG_ID,
    "image_ref": IMAGE_REF,
    "image_digest": IMAGE_DIGEST,
    "gfx_arch": TARGET_ARCH,
    "pack_mode": PACK_MODE,
    "framework": framework,
    "versions": versions,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "elapsed_s": round(time.time() - t0, 2),
    "server_args_count": len(server_args_defaults),
    "server_args_defaults": server_args_defaults,
    "comm_inventory": comm_inventory,
    "stats": {
        "total_indexed_kernels": len(entries),
        "packed_co_binaries": packed_co_count,
        "packed_co_mb": round(packed_co_bytes / (1024.0 * 1024.0), 2),
        "registry_ops_count": len(registry_ops),
        "role_counts": role_counts,
        "packed_role_counts": packed_role_counts,
        "dwarf_enabled_co": sum(1 for e in entries if e.get("has_dwarf")),
    },
}

# 6. Write single output bundle directly into /hsim_out and chown to host user
log(f"Step 5/5: Writing output bundle {OUT_BASENAME} ({packed_co_count} .co files, {catalog_meta['stats']['packed_co_mb']} MB raw)...")
final_out = os.path.join(OUT_DIR, OUT_BASENAME)
ks_payload = {"schema": "hsim.kernel_store.v1", "catalog_id": CATALOG_ID, "entries": entries}
reg_payload = {"framework": framework, "versions": versions, "ops": registry_ops}

if OUT_BASENAME.lower().endswith(".json"):
    bundle = {
        "schema": "hsim.image_catalog.v1",
        "image_catalog": catalog_meta,
        "kernel_store": ks_payload,
        "sglang_kernels_registry": reg_payload,
    }
    with open(final_out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
else:
    def _add_json_bytes(tar_obj, arcname, obj):
        raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
        ti = tarfile.TarInfo(name=arcname)
        ti.size = len(raw)
        ti.mode = 0o644
        ti.mtime = int(time.time())
        tar_obj.addfile(ti, io.BytesIO(raw))

    with tarfile.open(final_out, "w:gz", compresslevel=6) as tar:
        _add_json_bytes(tar, "image_catalog.json", catalog_meta)
        _add_json_bytes(tar, "kernel_store.json", ks_payload)
        _add_json_bytes(tar, "sglang_kernels_registry.json", reg_payload)
        for src_fp, safe_fn, inline_bytes in selected_co_files:
            try:
                if inline_bytes is not None:
                    ti = tarfile.TarInfo(name=f"co/{safe_fn}")
                    ti.size = len(inline_bytes)
                    ti.mode = 0o644
                    ti.mtime = int(time.time())
                    tar.addfile(ti, io.BytesIO(inline_bytes))
                else:
                    tar.add(src_fp, arcname=f"co/{safe_fn}", recursive=False)
            except Exception:
                pass

try:
    os.chmod(final_out, 0o644)
    if HOST_UID >= 0 and HOST_GID >= 0:
        os.chown(final_out, HOST_UID, HOST_GID)
except Exception:
    pass

log(f"Done in {time.time() - t0:.1f}s.")
print(json.dumps({
    **catalog_meta["stats"],
    "server_args_count": catalog_meta["server_args_count"],
    "comm_detected": [c["component"] for c in comm_inventory["components"] if c["form"] != "absent"],
}))
'''


# ---------------------------------------------------------------------------
# Embedded Tier-2 model-bind probe (backfills missing_kernels.json inside Docker)
# Writes a single .tar.gz bundle directly into /hsim_out and chowns it to host user.
# ---------------------------------------------------------------------------
_CONTAINER_BIND_PY = r'''
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import tarfile
import time

OUT_DIR = sys.argv[1]
OUT_BASENAME = sys.argv[2]
TARGET_ARCH = sys.argv[3].lower().strip()
MISSING_JSON = sys.argv[4]
IMAGE_REF = sys.argv[5]
MODEL_NAME = sys.argv[6]
MAX_CO_BYTES = int(sys.argv[7]) * 1024 * 1024
HOST_UID = int(sys.argv[8])
HOST_GID = int(sys.argv[9])

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

t0 = time.time()
_GFX_RE = re.compile(r"gfx[0-9][0-9a-f]{2,3}")
_SKIP_DIRS = {"__pycache__", ".git", "tests", "test", "docs", "examples"}


def log(msg):
    print(f"  [{time.time() - t0:5.1f}s] {msg}", file=sys.stderr, flush=True)


def extract_explicit_gfx(text):
    m = _GFX_RE.search(text.lower())
    return m.group(0) if m else ""


raw_missing = json.load(open(MISSING_JSON, "r", encoding="utf-8"))
requests = raw_missing.get("missing_requests") if isinstance(raw_missing, dict) else (raw_missing if isinstance(raw_missing, list) else [])
wanted_roles = {str(r.get("role") or "").lower() for r in requests if isinstance(r, dict) and r.get("role")}
log(f"Requested {len(wanted_roles)} missing roles for {TARGET_ARCH}: {sorted(wanted_roles)}")


__HSIM_FATBIN_HELPER__


def find_pkg_dir(pkg_name):
    try:
        spec = importlib.util.find_spec(pkg_name)
        if spec and spec.submodule_search_locations:
            return os.path.realpath(list(spec.submodule_search_locations)[0])
        if spec and spec.origin and os.path.isfile(spec.origin):
            return os.path.realpath(os.path.dirname(spec.origin))
    except Exception:
        pass
    for ws in ("/sgl-workspace", "/workspace", "/app", "/opt"):
        for cand in (
            os.path.join(ws, pkg_name, "python", pkg_name),
            os.path.join(ws, pkg_name, pkg_name),
            os.path.join(ws, pkg_name),
        ):
            if os.path.isdir(cand):
                return os.path.realpath(cand)
    return ""


def role_keywords(role):
    mapping = {
        "glue_rmsnorm": ("rmsnorm", "rms_norm", "layernorm", "fused_add_rms"),
        "glue_rope_kv": ("rope", "rotary", "kv_cache", "reshape_and_cache", "concat_and_cache"),
        "glue_moe_align": ("moe_align", "align_block", "moe_sum", "moe_permute", "moe_sort"),
        "glue_quant": ("quant", "per_token_group_quant", "scaled_fp8", "silu_and_mul", "gelu_and_mul"),
        "glue_sampler": ("sampler", "greedy", "verify_tree", "top_k_top_p", "rejection_sample"),
        "mori_comm": ("mori", "alltoall", "all_to_all", "ep_dispatch", "ep_combine", "dispatch_intra", "dispatch_inter", "combine_intra", "combine_inter", "rocshmem", "shmem_put", "shmem_get", "deepep", "deep_ep"),
        "comm_allreduce": ("allreduce", "all_reduce", "rccl", "nccldevkernel_allreduce", "cross_device_reduce"),
        "allreduce_rmsnorm": ("allreduce", "all_reduce", "fused_ar"),
        "allreduce_rmsnorm_qnt": ("allreduce", "all_reduce", "qnt", "quant"),
        "fmoe_fp8_s2": ("fmoe", "stage2", "2stages"),
        "fmoe_fp8": ("fmoe", "fused_moe", "stage1"),
        "mla_decode": ("mla",),
        "mla_decode_mtp": ("mla", "qseqlen"),
        "fmha_prefill": ("fmha", "fwd_hd", "flash_attn"),
        "paged_attn": ("pa_", "paged_attn", "paged_attention"),
        "topk": ("topk", "biased_grouped_topk"),
        "gemm_fp8": ("fp8gemm", "a8w8", "blockscale", "bpreshuffle", "w8a8"),
        "gemm_bf16": ("bf16gemm",),
    }
    return mapping.get(role, (role,))


# 1. Search target-arch .co/.hsaco AND unbundle .so/.a fatbins across aiter, mori, deep_ep, sgl_kernel, sglang, ROCm
aiter_d = find_pkg_dir("aiter")
mori_d = find_pkg_dir("mori") or find_pkg_dir("mori_ep")
deepep_d = find_pkg_dir("deep_ep") or find_pkg_dir("deepep")
cand_roots = [
    aiter_d,
    os.path.join(os.path.dirname(aiter_d), "hsa") if aiter_d else "",
    os.path.join(aiter_d, "jit", "build") if aiter_d else "",
    "/sgl-workspace/aiter/aiter/jit/build",
    "/root/.aiter",
    mori_d,
    os.path.join(os.path.dirname(os.path.dirname(mori_d)) if os.path.basename(os.path.dirname(mori_d)) == "python" else os.path.dirname(mori_d), "build") if mori_d else "",
    "/sgl-workspace/mori/build",
    deepep_d,
    find_pkg_dir("sgl_kernel"),
    find_pkg_dir("sglang"),
    "/root/.triton",
    "/opt/rocm/lib/hipblaslt/library",
]
roots = []
seen_r = set()
for d in cand_roots:
    if d and os.path.isdir(d):
        rp = os.path.realpath(d)
        if rp not in seen_r:
            seen_r.add(rp)
            roots.append(rp)

entries = []
packed_bytes = 0
seen_sha = set()
used_names = set()
co_payloads = []  # (safe_fn, bytes)
satisfied_roles = set()
fatbin_unbundled = 0


def _pack_co_bytes(raw_bytes, base_fn, matched_role, source_tag, symbol="", elf_info=None):
    global packed_bytes
    sz = len(raw_bytes)
    if sz <= 64 or sz > 12 * 1024 * 1024 or (packed_bytes + sz) > MAX_CO_BYTES:
        return False
    h = hashlib.sha256(raw_bytes).hexdigest()
    safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", base_fn)
    if not safe_fn.endswith((".co", ".hsaco")):
        safe_fn += ".co"
    if h in seen_sha:
        # Still allow companion role entry referencing already-packed binary
        existing = next((e for e in entries if e.get("sha256") == h), None)
        if existing and not any(e["role"] == matched_role and e.get("sha256") == h for e in entries):
            entries.append({
                "id": f"bind:{matched_role}:{len(entries)}",
                "filename": existing["filename"],
                "arch": TARGET_ARCH,
                "role": matched_role,
                "precision": "fp8",
                "source": source_tag,
                "rel_path": existing["rel_path"],
                "has_binary": True,
                "size_bytes": sz,
                "sha256": h,
                "symbol": symbol,
            })
            satisfied_roles.add(matched_role)
            return True
        return False
    seen_sha.add(h)
    if safe_fn in used_names:
        stem, ext = os.path.splitext(safe_fn)
        safe_fn = f"{stem}_{len(entries)}{ext}"
    used_names.add(safe_fn)
    einfo = elf_info or inspect_amdgpu_co_bytes(raw_bytes)
    co_payloads.append((safe_fn, raw_bytes))
    packed_bytes += sz
    entries.append({
        "id": f"bind:{matched_role}:{len(entries)}",
        "filename": safe_fn,
        "arch": TARGET_ARCH,
        "role": matched_role,
        "precision": "fp8",
        "source": source_tag,
        "rel_path": f"co/{safe_fn}",
        "has_binary": True,
        "size_bytes": sz,
        "sha256": h,
        "symbol": symbol or (einfo["kernels"][0]["name"] if einfo.get("kernels") else ""),
        "has_dwarf": bool(einfo.get("has_dwarf")),
        "lds_bytes": int(einfo.get("lds_bytes", 0)),
        "vgpr_count": int(einfo.get("vgpr_count", 0)),
        "sgpr_count": int(einfo.get("sgpr_count", 0)),
    })
    satisfied_roles.add(matched_role)
    return True


seen_files = set()
for root in roots:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and not (extract_explicit_gfx(d) and extract_explicit_gfx(d) != TARGET_ARCH)
        ]
        if packed_bytes >= MAX_CO_BYTES:
            break
        dir_gfx = extract_explicit_gfx(dirpath)
        if dir_gfx and dir_gfx != TARGET_ARCH:
            continue
        for fn in sorted(filenames):
            low_fn = fn.lower()
            is_co = low_fn.endswith((".co", ".hsaco"))
            is_so_or_a = (not is_co) and (low_fn.endswith(".so") or ".so." in low_fn or low_fn.endswith(".a"))
            if not is_co and not is_so_or_a:
                continue
            fn_gfx = extract_explicit_gfx(low_fn)
            if fn_gfx and fn_gfx != TARGET_ARCH:
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            rp_fp = os.path.realpath(fp)
            if rp_fp in seen_files:
                continue
            seen_files.add(rp_fp)

            if is_co:
                low = low_fn + " " + dirpath.lower()
                matched_role = ""
                for r in wanted_roles:
                    if any(kw in low for kw in role_keywords(r)):
                        matched_role = r
                        break
                if not matched_role:
                    continue
                try:
                    raw_bytes = open(fp, "rb").read()
                except Exception:
                    continue
                _pack_co_bytes(raw_bytes, fn, matched_role, "model_bind_co")
            elif is_so_or_a:
                tus = extract_all_fatbin_cos_for_arch(fp, TARGET_ARCH, max_cos=32)
                if not tus:
                    continue
                stem_base = re.sub(r"(\.abi3|\.cpython-[^./]+)?(\.so(\.[0-9]+)*|\.a)$", "", fn, flags=re.IGNORECASE)
                for tu_idx, raw_bytes, einfo in tus:
                    k_names = [k.get("name") or k.get("symbol") or "" for k in (einfo.get("kernels") or [])]
                    haystack = (low_fn + " " + " ".join(k_names)).lower()
                    matched_pairs = []
                    for r in wanted_roles:
                        kws = role_keywords(r)
                        hit_sym = ""
                        for kn in k_names:
                            if any(kw in kn.lower() for kw in kws):
                                hit_sym = kn
                                break
                        if hit_sym or any(kw in haystack for kw in kws):
                            matched_pairs.append((r, hit_sym))
                    if not matched_pairs:
                        continue
                    fatbin_unbundled += 1
                    for mr, msym in matched_pairs:
                        out_name = f"{stem_base}_tu{tu_idx}_{TARGET_ARCH}_fb.co"
                        _pack_co_bytes(raw_bytes, out_name, mr, "model_bind_fatbin_co", symbol=msym, elf_info=einfo)

# Check ROCm collective libraries if comm roles are still missing
if any(r in wanted_roles and r not in satisfied_roles for r in ("mori_comm", "comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt")):
    for comm_lib in ("/opt/rocm/lib/librccl.so", "/opt/rocm/lib/librocshmem.a", "/opt/rocm/lib/librocshmem.so"):
        if not os.path.isfile(comm_lib):
            continue
        tus = extract_all_fatbin_cos_for_arch(os.path.realpath(comm_lib), TARGET_ARCH, max_cos=12)
        stem_base = os.path.splitext(os.path.basename(comm_lib))[0]
        for tu_idx, raw_bytes, einfo in tus:
            k_names = [k.get("name") or k.get("symbol") or "" for k in (einfo.get("kernels") or [])]
            haystack = (stem_base + " " + " ".join(k_names)).lower()
            for r in wanted_roles:
                if r in ("mori_comm", "comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt"):
                    if any(kw in haystack for kw in role_keywords(r)):
                        fatbin_unbundled += 1
                        _pack_co_bytes(raw_bytes, f"{stem_base}_tu{tu_idx}_{TARGET_ARCH}_fb.co", r, "model_bind_fatbin_co", symbol=(k_names[0] if k_names else ""), elf_info=einfo)

# 2. Optional CPU-only Triton AOT compilation for still-missing glue kernels
triton_compiled = []
try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("hip", TARGET_ARCH, 64)

    @triton.jit
    def _hsim_rmsnorm_kernel(X, W, Y, stride, N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1e-6)
        tl.store(Y + row * stride + cols, (x * rms * w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hsim_fp8_quant_kernel(X, Y, S, N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-6)
        tl.store(S + row, scale)
        tl.store(Y + row * N + cols, (x / scale).to(tl.float8e4b8), mask=mask)

    @triton.jit
    def _hsim_rope_kv_kernel(Q, COS, SIN, OUT, HD: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        half = HD // 2
        offs = tl.arange(0, BLOCK)
        mask = offs < half
        q0 = tl.load(Q + row * HD + offs, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(Q + row * HD + half + offs, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(COS + row * half + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(SIN + row * half + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + row * HD + offs, (q0 * c - q1 * s).to(tl.bfloat16), mask=mask)
        tl.store(OUT + row * HD + half + offs, (q1 * c + q0 * s).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hsim_moe_align_kernel(IDS, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(IDS + offs, mask=mask, other=0)
        tl.store(OUT + offs, v, mask=mask)

    aot_specs = []
    if "glue_rmsnorm" in wanted_roles and "glue_rmsnorm" not in satisfied_roles:
        aot_specs.append(("glue_rmsnorm", "bf16", f"triton_aot_rmsnorm_{TARGET_ARCH}.co", _hsim_rmsnorm_kernel, {"X": "*bf16", "W": "*bf16", "Y": "*bf16", "stride": "i32"}, {"N": 7168, "BLOCK": 1024}))
    if "glue_quant" in wanted_roles and "glue_quant" not in satisfied_roles:
        aot_specs.append(("glue_quant", "fp8", f"triton_aot_fp8_quant_{TARGET_ARCH}.co", _hsim_fp8_quant_kernel, {"X": "*bf16", "Y": "*fp8e4b8", "S": "*fp32"}, {"N": 128, "BLOCK": 128}))
    if "glue_rope_kv" in wanted_roles and "glue_rope_kv" not in satisfied_roles:
        aot_specs.append(("glue_rope_kv", "bf16", f"triton_aot_rope_kv_{TARGET_ARCH}.co", _hsim_rope_kv_kernel, {"Q": "*bf16", "COS": "*fp32", "SIN": "*fp32", "OUT": "*bf16"}, {"HD": 128, "BLOCK": 64}))
    if "glue_moe_align" in wanted_roles and "glue_moe_align" not in satisfied_roles:
        aot_specs.append(("glue_moe_align", "int32", f"triton_aot_moe_align_{TARGET_ARCH}.co", _hsim_moe_align_kernel, {"IDS": "*i32", "OUT": "*i32"}, {"N": 4096, "BLOCK": 256}))

    for role, prec, out_fn, fn_obj, sig, consts in aot_specs:
        try:
            src = triton.compiler.ASTSource(fn=fn_obj, signature=sig, constexprs=consts)
            compiled = triton.compile(src, target=target)
            hsaco = compiled.asm.get("hsaco")
            if isinstance(hsaco, (bytes, bytearray)) and len(hsaco) > 64:
                raw_bytes = bytes(hsaco)
                co_payloads.append((out_fn, raw_bytes))
                h = hashlib.sha256(raw_bytes).hexdigest()
                entries.append({
                    "id": f"bind:triton:{role}",
                    "filename": out_fn,
                    "arch": TARGET_ARCH,
                    "role": role,
                    "precision": prec,
                    "source": "triton_aot",
                    "rel_path": f"co/{out_fn}",
                    "has_binary": True,
                    "size_bytes": len(raw_bytes),
                    "sha256": h,
                })
                triton_compiled.append(out_fn)
        except Exception:
            pass
except Exception:
    pass

meta = {
    "schema": "hsim.image_catalog.v1",
    "pack_kind": "model_bind",
    "image_ref": IMAGE_REF,
    "model": MODEL_NAME,
    "gfx_arch": TARGET_ARCH,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "elapsed_s": round(time.time() - t0, 2),
    "requested_roles": sorted(wanted_roles),
    "triton_aot_compiled": triton_compiled,
    "fatbin_unbundled_cos": fatbin_unbundled,
    "stats": {
        "total_indexed_kernels": len(entries),
        "packed_co_binaries": sum(1 for e in entries if e["has_binary"]),
        "packed_co_mb": round(sum(e["size_bytes"] for e in entries) / (1024.0 * 1024.0), 2),
    },
}

final_out = os.path.join(OUT_DIR, OUT_BASENAME)


def _add_bytes(tar_obj, arcname, raw):
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(raw)
    ti.mode = 0o644
    ti.mtime = int(time.time())
    tar_obj.addfile(ti, io.BytesIO(raw))


with tarfile.open(final_out, "w:gz", compresslevel=6) as tar:
    _add_bytes(tar, "image_catalog.json", json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
    _add_bytes(tar, "kernel_store.json", json.dumps({"schema": "hsim.kernel_store.v1", "entries": entries}, indent=2, ensure_ascii=False).encode("utf-8"))
    for safe_fn, raw_bytes in co_payloads:
        _add_bytes(tar, f"co/{safe_fn}", raw_bytes)

try:
    os.chmod(final_out, 0o644)
    if HOST_UID >= 0 and HOST_GID >= 0:
        os.chown(final_out, HOST_UID, HOST_GID)
except Exception:
    pass

log(f"Backfill bundle written in {time.time() - t0:.1f}s.")
print(json.dumps(meta["stats"]))
'''


def _slugify(text: str, max_len: int = 56) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", text.strip())
    s = re.sub(r"_+", "_", s).strip("._-")
    return (s or "image_catalog")[:max_len]


def _host_uid_gid() -> tuple[int, int]:
    uid = os.getuid() if hasattr(os, "getuid") else -1
    gid = os.getgid() if hasattr(os, "getgid") else -1
    return uid, gid


def _inspect_docker_digest(image: str) -> str:
    try:
        out = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        ).strip()
        return out
    except Exception:
        return ""


def _create_tar_gz(src_dir: str, out_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with tarfile.open(out_path, "w:gz", compresslevel=6) as tar:
        for dirpath, _, filenames in os.walk(src_dir):
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                arcname = os.path.relpath(full, src_dir).replace(os.sep, "/")
                tar.add(full, arcname=arcname, recursive=False)
    return os.path.getsize(out_path)


def _run_docker_streaming(cmd: List[str]) -> tuple[int, str]:
    """Run docker command streaming progress from stderr in real time while capturing stdout JSON."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=None,  # stream container progress directly to user's terminal!
        text=True,
    )
    stdout_text, _ = proc.communicate()
    return proc.returncode or 0, (stdout_text or "").strip()


def cmd_image_ingest(args: argparse.Namespace) -> int:
    if not args.image and not args.rootfs:
        print("Error: specify either --image <docker-image> or --rootfs <dir>", file=sys.stderr)
        return 2

    arch = args.arch.lower().strip()
    pack_mode = args.pack_mode.lower().strip()
    digest = _inspect_docker_digest(args.image) if args.image else ""
    short_hash = hashlib.sha256((digest or args.image or args.rootfs).encode()).hexdigest()[:8]
    base_tag = (args.image.split("/")[-1] if args.image else os.path.basename(os.path.abspath(args.rootfs)))
    catalog_id = _slugify(args.catalog_id or f"{base_tag}_{arch}_{short_hash}")

    out_path = args.out or f"{catalog_id}.tar.gz"
    if pack_mode == "index" and not args.out:
        out_path = f"{catalog_id}_index.json"
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs) or "."
    out_basename = os.path.basename(out_abs)
    os.makedirs(out_dir, exist_ok=True)

    host_uid, host_gid = _host_uid_gid()

    if args.image:
        print(f"[Tier-1 image-ingest v{SCRIPT_VERSION}] Probing Docker image (CPU-only): {args.image}", flush=True)
        print(f"  arch={arch}  pack_mode={pack_mode}  max_co={args.max_co_files} ({args.max_co_mb} MB)  catalog_id={catalog_id}", flush=True)
        cmd = [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python3",
            "-v",
            f"{out_dir}:/hsim_out",
            args.image,
            "-c",
            _CONTAINER_INGEST_PY.replace("__HSIM_FATBIN_HELPER__", _FATBIN_HELPER_PY),
            "/hsim_out",
            out_basename,
            arch,
            pack_mode,
            str(args.max_co_files),
            str(args.max_co_mb),
            args.image,
            digest,
            catalog_id,
            str(host_uid),
            str(host_gid),
        ]
        rc, stdout_summary = _run_docker_streaming(cmd)
        if rc != 0:
            print(f"[ERROR] Docker probe exited with code {rc}", file=sys.stderr)
            return rc
        if stdout_summary:
            print(f"  Container probe summary: {stdout_summary}", flush=True)
        sz = os.path.getsize(out_abs)
    else:
        # Local rootfs walk (for unpacked tarballs / unit testing)
        print(f"[Tier-1 image-ingest v{SCRIPT_VERSION}] Scanning local rootfs: {args.rootfs}", flush=True)
        with tempfile.TemporaryDirectory(prefix="hsim_ingest_") as staging:
            _scan_local_rootfs(
                rootfs=os.path.abspath(args.rootfs),
                out_dir=staging,
                arch=arch,
                pack_mode=pack_mode,
                max_co_files=args.max_co_files,
                max_co_mb=args.max_co_mb,
                catalog_id=catalog_id,
            )
            if out_abs.lower().endswith(".json"):
                cat = json.load(open(os.path.join(staging, "image_catalog.json"), "r", encoding="utf-8"))
                ks = json.load(open(os.path.join(staging, "kernel_store.json"), "r", encoding="utf-8"))
                bundle = {
                    "schema": CATALOG_SCHEMA,
                    "image_catalog": cat,
                    "kernel_store": ks,
                    "sglang_kernels_registry": {},
                }
                with open(out_abs, "w", encoding="utf-8") as f:
                    json.dump(bundle, f, indent=2, ensure_ascii=False)
                sz = os.path.getsize(out_abs)
            else:
                sz = _create_tar_gz(staging, out_abs)

    print(f"\n[OK] Wrote Image Catalog bundle: {out_path} ({sz / (1024 * 1024):.2f} MB)")
    print("Next step: Open HeteroSim-GPU Web UI -> Profiles & Kernels -> Upload Image Catalog -> select this file.")
    return 0


def _infer_host_meta(filename: str, symbol: str = "", default_arch: str = "") -> Dict[str, Any]:
    try:
        from modules.kernel_isa.src.kernel_store import infer_kernel_metadata
        return infer_kernel_metadata(filename, symbol=symbol, default_arch=default_arch)
    except Exception:
        raw = f"{os.path.basename(filename)} {symbol}".lower()
        role = "other"
        if any(k in raw for k in ("allreduce", "all_reduce", "rccl_allreduce")):
            role = "allreduce_rmsnorm" if "rmsnorm" in raw else "comm_allreduce"
        elif any(k in raw for k in ("mori", "deepep", "alltoall", "ep_dispatch", "ep_combine", "rocshmem")):
            role = "mori_comm"
        elif "mla" in raw:
            role = "mla_decode"
        elif "fmoe" in raw or "fused_moe" in raw:
            role = "fmoe_fp8"
        elif "rmsnorm" in raw or "rms_norm" in raw:
            role = "glue_rmsnorm"
        elif "rope" in raw or "rotary" in raw or "kv_cache" in raw:
            role = "glue_rope_kv"
        elif "moe_align" in raw or "moe_sort" in raw:
            role = "glue_moe_align"
        elif "quant" in raw:
            role = "glue_quant"
        elif "gemm" in raw:
            role = "gemm_fp8"
        return {"arch": default_arch or "shared", "role": role, "precision": "fp8", "tile_m": 0, "tile_n": 0, "tile_k": 0, "split_k": False, "head_dim": 0, "q_seqlen": 0, "gqa_ratio": 0}


def _scan_local_rootfs(
    rootfs: str,
    out_dir: str,
    arch: str,
    pack_mode: str,
    max_co_files: int,
    max_co_mb: int,
    catalog_id: str,
) -> None:
    gfx_re = re.compile(r"gfx[0-9][0-9a-f]{2,3}")
    co_out = os.path.join(out_dir, "co")
    os.makedirs(co_out, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    packed_files = 0
    packed_bytes = 0
    fatbin_unpacked_cos = 0
    max_bytes = max_co_mb * 1024 * 1024
    seen_sha: set[str] = set()
    used_names: set[str] = set()

    def _emit_packed_co(raw_bytes: bytes, base_fn: str, source_tag: str, origin_rel: str, tu_idx: int = -1) -> None:
        nonlocal packed_files, packed_bytes
        sz = len(raw_bytes)
        if sz <= 64:
            return
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_sha:
            return
        einfo = inspect_amdgpu_co_bytes(raw_bytes)
        k_list = einfo.get("kernels") or []
        k_names = [str(k.get("name") or k.get("symbol") or "") for k in k_list if (k.get("name") or k.get("symbol"))]

        # Classify per-kernel roles inside the ELF so multi-kernel .so fatbin TUs cover every role
        role_hits: List[tuple[Dict[str, Any], str]] = []
        seen_r: set[str] = set()
        for kn in k_names:
            km = _infer_host_meta(kn, symbol=kn, default_arch=arch)
            if km["role"] == "other":
                km = _infer_host_meta(base_fn, symbol=kn, default_arch=arch)
            r = km["role"]
            if r != "other" and r not in seen_r:
                seen_r.add(r)
                role_hits.append((km, kn))
        if not role_hits:
            km = _infer_host_meta(base_fn, symbol=(k_names[0] if k_names else ""), default_arch=arch)
            role_hits.append((km, k_names[0] if k_names else ""))

        rel_p = ""
        has_bin = False
        safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", base_fn)
        if not safe_fn.endswith((".co", ".hsaco")):
            safe_fn += ".co"
        if pack_mode in ("curated", "full") and packed_files < max_co_files and (packed_bytes + sz) <= max_bytes:
            if safe_fn in used_names:
                stem, ext = os.path.splitext(safe_fn)
                safe_fn = f"{stem}_{packed_files}{ext}"
            used_names.add(safe_fn)
            dst = os.path.join(co_out, safe_fn)
            with open(dst, "wb") as wf:
                wf.write(raw_bytes)
            rel_p = f"co/{safe_fn}"
            has_bin = True
            seen_sha.add(digest)
            packed_files += 1
            packed_bytes += sz

        for km, sym in role_hits:
            entries.append({
                "id": f"{catalog_id}:rootfs:{len(entries)}",
                "filename": safe_fn if has_bin else base_fn,
                "arch": einfo.get("elf_arch") or km.get("arch") or arch,
                "role": km.get("role", "other"),
                "precision": km.get("precision", "fp8"),
                "source": source_tag,
                "rel_path": rel_p,
                "origin_path": origin_rel,
                "has_binary": has_bin,
                "tile_m": km.get("tile_m", 0),
                "tile_n": km.get("tile_n", 0),
                "tile_k": km.get("tile_k", 0),
                "split_k": km.get("split_k", False),
                "head_dim": km.get("head_dim", 0),
                "q_seqlen": km.get("q_seqlen", 0),
                "gqa_ratio": km.get("gqa_ratio", 0),
                "size_bytes": sz,
                "sha256": digest if has_bin else "",
                "symbol": sym,
                "has_dwarf": bool(einfo.get("has_dwarf")),
                "lds_bytes": int(einfo.get("lds_bytes", 0)),
                "vgpr_count": int(einfo.get("vgpr_count", 0)),
                "sgpr_count": int(einfo.get("sgpr_count", 0)),
                "wave_size": int(einfo.get("wave_size", 64) or 64),
                "extra": {
                    "source_kind": "hip_fatbin" if tu_idx >= 0 else "native_co",
                    "tu_index": tu_idx,
                    "kernel_count": len(k_names),
                    "kernels": k_names[:32],
                },
            })

    for dirpath, _, filenames in os.walk(rootfs):
        m_dir = gfx_re.search(dirpath.lower())
        if m_dir and m_dir.group(0) != arch:
            continue
        for fn in sorted(filenames):
            low_fn = fn.lower()
            is_co = low_fn.endswith((".co", ".hsaco"))
            is_so_or_a = (not is_co) and (low_fn.endswith(".so") or ".so." in low_fn or low_fn.endswith(".a"))
            if not is_co and not is_so_or_a:
                continue
            m_fn = gfx_re.search(low_fn)
            if m_fn and m_fn.group(0) != arch:
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            rel_origin = os.path.relpath(fp, rootfs)
            if is_co:
                try:
                    raw = open(fp, "rb").read()
                except OSError:
                    continue
                _emit_packed_co(raw, fn, "aiter_co", rel_origin, tu_idx=-1)
            elif is_so_or_a:
                tus = extract_all_fatbin_cos_for_arch(fp, arch, max_cos=32)
                if not tus:
                    continue
                stem_base = re.sub(r"(\.abi3|\.cpython-[^./]+)?(\.so(\.[0-9]+)*|\.a)$", "", fn, flags=re.IGNORECASE)
                src_tag = (
                    "mori_fatbin_co" if "mori" in low_fn or "mori" in dirpath.lower()
                    else "rccl_fatbin_co" if "rccl" in low_fn
                    else "rocshmem_fatbin_co" if "rocshmem" in low_fn
                    else "sgl_kernel_fatbin_co" if "sgl" in low_fn or "sgl_kernel" in dirpath.lower()
                    else "aiter_fatbin_co"
                )
                for tu_idx, raw_co, _einfo in tus:
                    fatbin_unpacked_cos += 1
                    suffix = f"_tu{tu_idx}" if len(tus) > 1 else ""
                    co_fn = f"{stem_base}{suffix}_{arch}_fb.co"
                    _emit_packed_co(raw_co, co_fn, src_tag, rel_origin, tu_idx=tu_idx)

    has_ar = any(e["role"] in ("allreduce_rmsnorm", "allreduce_rmsnorm_qnt", "comm_allreduce") or "allreduce" in e["filename"].lower() for e in entries)
    has_mori = any(e["role"] == "mori_comm" or "mori" in e["filename"].lower() for e in entries)
    comm_components = [
        {
            "component": "AITER Custom All-Reduce",
            "role": "1-stage / 2-stage peer load/store & fused All-Reduce + RMSNorm",
            "form": "binary" if has_ar else "absent",
            "version_or_commit": "rootfs-scan",
            "involves_comm": True,
            "transports": ["LSA (peer load/store)"] if has_ar else [],
            "extract_method": "ISA-fatbin" if has_ar else "ISA-fallback",
            "confidence": "high" if has_ar else "none",
            "api_hits": [],
        },
        {
            "component": "MORI-EP / MoE All-to-All",
            "role": "EP dispatch/combine & symmetric-heap collective kernels",
            "form": "binary" if has_mori else "absent",
            "version_or_commit": "rootfs-scan",
            "involves_comm": True,
            "transports": ["LSA / SDMA / RDMA"] if has_mori else [],
            "extract_method": "ISA-fatbin" if has_mori else "ISA-fallback",
            "confidence": "high" if has_mori else "none",
            "api_hits": [],
        },
    ]
    cat = {
        "schema": CATALOG_SCHEMA,
        "pack_kind": "image_ingest",
        "catalog_id": catalog_id,
        "image_ref": f"rootfs://{os.path.basename(rootfs)}",
        "image_digest": "",
        "gfx_arch": arch,
        "pack_mode": pack_mode,
        "framework": "sglang",
        "versions": {},
        "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "comm_inventory": {
            "schema": "hsim.comm_inventory.v1",
            "components": comm_components,
            "init_params": {"mori_shmem_static_heap_gb": 4.0, "recommended_transport": "LSA", "megamoe_detected": False},
        },
        "stats": {
            "total_indexed_kernels": len(entries),
            "packed_co_binaries": packed_files,
            "packed_co_mb": round(packed_bytes / (1024.0 * 1024.0), 2),
            "fatbin_unpacked_cos": fatbin_unpacked_cos,
            "registry_ops_count": 0,
            "dwarf_enabled_co": sum(1 for e in entries if e.get("has_dwarf")),
        },
    }
    with open(os.path.join(out_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(cat, f, indent=2)
    with open(os.path.join(out_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": STORE_SCHEMA, "catalog_id": catalog_id, "entries": entries}, f, indent=2)


def cmd_model_bind(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.missing_json):
        print(f"Error: missing JSON file not found: {args.missing_json}", file=sys.stderr)
        return 2

    arch = args.arch.lower().strip()
    out_path = args.out or f"model_bind_{_slugify(args.model)}_{arch}.tar.gz"
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs) or "."
    out_basename = os.path.basename(out_abs)
    os.makedirs(out_dir, exist_ok=True)
    host_uid, host_gid = _host_uid_gid()

    print(f"[Tier-2 model-bind v{SCRIPT_VERSION}] Backfilling missing kernels from: {args.image}", flush=True)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "python3",
        "-v",
        f"{out_dir}:/hsim_out",
        "-v",
        f"{os.path.abspath(args.missing_json)}:/hsim_in/missing.json:ro",
        args.image,
        "-c",
        _CONTAINER_BIND_PY.replace("__HSIM_FATBIN_HELPER__", _FATBIN_HELPER_PY),
        "/hsim_out",
        out_basename,
        arch,
        "/hsim_in/missing.json",
        args.image,
        args.model,
        str(args.max_co_mb),
        str(host_uid),
        str(host_gid),
    ]
    rc, stdout_summary = _run_docker_streaming(cmd)
    if rc != 0:
        print(f"[ERROR] Docker model-bind exited with code {rc}", file=sys.stderr)
        return rc
    if stdout_summary:
        print(f"  Backfill summary: {stdout_summary}", flush=True)

    sz = os.path.getsize(out_abs)
    print(f"\n[OK] Wrote Tier-2 backfill pack: {out_path} ({sz / (1024 * 1024):.2f} MB)")
    print("Next step: Open HeteroSim-GPU Web UI -> Profiles & Kernels -> Merge into your Image Catalog.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hsim_image_ingest.py",
        description=f"HeteroSim-GPU Standalone Offline Image Extractor v{SCRIPT_VERSION} (Zero Host Dependencies)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("image-ingest", help="Tier-1: Extract image catalog & KernelStore from a local ROCm Docker image (CPU-only)")
    p1.add_argument("--image", default="", help="Docker image reference, e.g. lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915")
    p1.add_argument("--rootfs", default="", help="Optional unpacked rootfs directory instead of Docker")
    p1.add_argument("--arch", default="gfx942", help="Target AMDGPU gfx arch (default: gfx942)")
    p1.add_argument("--pack-mode", choices=["index", "curated", "full"], default="curated", help="index (~200KB JSON) | curated (~3-10MB diverse .co) | full")
    p1.add_argument("--max-co-files", type=int, default=200, help="Maximum .co binaries to bundle in curated/full mode (default: 200)")
    p1.add_argument("--max-co-mb", type=int, default=24, help="Maximum total MB of .co binaries to bundle (default: 24)")
    p1.add_argument("--catalog-id", default="", help="Optional custom catalog ID slug")
    p1.add_argument("--out", default="", help="Output path (.tar.gz or .json)")
    p1.set_defaults(func=cmd_image_ingest)

    p2 = sub.add_parser("model-bind", help="Tier-2: Backfill missing_kernels.json (downloaded from UI) via Docker + Triton AOT")
    p2.add_argument("--image", required=True, help="Docker image reference")
    p2.add_argument("--missing-json", required=True, help="Path to missing_kernels.json downloaded from HeteroSim UI")
    p2.add_argument("--model", default="deepseek-r1-671b", help="Model ID for metadata tagging")
    p2.add_argument("--arch", default="gfx942", help="Target AMDGPU gfx arch (default: gfx942)")
    p2.add_argument("--max-co-mb", type=int, default=24, help="Maximum total MB of backfilled .co binaries")
    p2.add_argument("--out", default="", help="Output .tar.gz path")
    p2.set_defaults(func=cmd_model_bind)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
