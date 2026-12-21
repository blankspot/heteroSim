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

SCRIPT_VERSION = "1.3.0"
CATALOG_SCHEMA = "hsim.image_catalog.v1"
STORE_SCHEMA = "hsim.kernel_store.v1"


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
    if "allreduce" in raw or "all_reduce" in raw or "fused_ar_" in raw or "qr_all_reduce" in raw:
        if "qnt" in raw or "quant" in raw:
            role = "allreduce_rmsnorm_qnt"
        elif "rmsnorm" in raw or "layernorm" in raw:
            role = "allreduce_rmsnorm"
        else:
            role = "comm_allreduce"
    elif any(k in raw for k in ("mori", "deepep", "deep_ep", "megamoe", "alltoall", "ep_dispatch", "ep_combine")):
        role = "mori_comm"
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
    elif "topk" in raw:
        role = "topk"
    elif "rmsnorm" in raw or "rms_norm" in raw or "layernorm" in raw:
        role = "glue_rmsnorm"
    elif re.search(r"(?:^|[^a-z])rope(?:[^a-z]|$)|_rope|rope_", raw) or "rotary" in raw or "kv_cache" in raw or "reshape_and_cache" in raw:
        role = "glue_rope_kv"
    elif "moe_align" in raw or "align_block_size" in raw or "moe_sum" in raw or "moe_permute" in raw:
        role = "glue_moe_align"
    elif "quant" in raw or "per_token_group_quant" in raw:
        role = "glue_quant"
    elif "sampler" in raw or "verify_tree" in raw or "greedy" in raw:
        role = "glue_sampler"
    elif any(k in raw for k in ("gemm", "flatmm", "tensile", "cijk_", "bpreshuffle", "f8_block_scale", "a8w8_", "a16w8_")):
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


def _extract_fatbin_co_for_arch(so_path, target_arch):
    """Extract real AMDGPU ELF (.co) from a HIP .so .hip_fatbin via clang-offload-bundler or pure-Python parser."""
    import subprocess as _sp
    import tempfile as _tf
    bundler = ""
    for cand in ("/opt/rocm/llvm/bin/clang-offload-bundler", "/usr/bin/clang-offload-bundler"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            bundler = cand
            break
    if bundler:
        try:
            out_lst = _sp.check_output(
                [bundler, "--type=o", f"--input={so_path}", "--list"],
                stderr=_sp.DEVNULL,
                text=True,
                timeout=8,
            )
            targets = [ln.strip() for ln in out_lst.splitlines() if target_arch in ln and "amdgcn" in ln]
            if targets:
                with _tf.NamedTemporaryFile(suffix=".co", delete=False) as tmpf:
                    tmp_co = tmpf.name
                try:
                    _sp.check_call(
                        [bundler, "--type=o", "--unbundle", f"--targets={targets[0]}", f"--input={so_path}", f"--output={tmp_co}"],
                        stdout=_sp.DEVNULL,
                        stderr=_sp.DEVNULL,
                        timeout=10,
                    )
                    if os.path.isfile(tmp_co) and os.path.getsize(tmp_co) > 64:
                        raw = open(tmp_co, "rb").read()
                        if raw[:4] == b"\x7fELF":
                            return raw
                finally:
                    try:
                        os.unlink(tmp_co)
                    except OSError:
                        pass
        except Exception:
            pass

    # Pure-Python fallback for uncompressed __CLANG_OFFLOAD_BUNDLE__ inside .hip_fatbin
    try:
        with open(so_path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return None
            e_shoff = struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", hdr, 58)
            if not e_shoff or e_shnum == 0 or e_shstrndx >= e_shnum:
                return None
            f.seek(e_shoff)
            sh_tbl = f.read(e_shnum * e_shentsize)
            shstr_off, shstr_sz = struct.unpack_from("<QQ", sh_tbl, e_shstrndx * e_shentsize + 24)
            f.seek(shstr_off)
            shstr = f.read(min(shstr_sz, 262144))
            for i in range(e_shnum):
                off = i * e_shentsize
                sh_name = struct.unpack_from("<I", sh_tbl, off)[0]
                end_nm = shstr.find(b"\x00", sh_name)
                sname = shstr[sh_name:end_nm] if end_nm != -1 else b""
                if sname != b".hip_fatbin":
                    continue
                fb_off, fb_sz = struct.unpack_from("<QQ", sh_tbl, off + 24)
                if fb_sz <= 64 or fb_sz > 32 * 1024 * 1024:
                    continue
                f.seek(fb_off)
                fb = f.read(fb_sz)
                magic = b"__CLANG_OFFLOAD_BUNDLE__"
                pos = 0
                while True:
                    mpos = fb.find(magic, pos)
                    if mpos == -1 or mpos + 32 > len(fb):
                        break
                    num_bundles = struct.unpack_from("<Q", fb, mpos + 24)[0]
                    cur = mpos + 32
                    for _ in range(min(num_bundles, 64)):
                        if cur + 24 > len(fb):
                            break
                        b_off, b_sz, t_len = struct.unpack_from("<QQQ", fb, cur)
                        cur += 24
                        triple = fb[cur:cur + t_len].decode("ascii", errors="ignore")
                        cur += t_len
                        if target_arch in triple and "amdgcn" in triple and b_sz > 64:
                            cand = fb[mpos + b_off:mpos + b_off + b_sz]
                            if cand[:4] == b"\x7fELF":
                                return cand
                    pos = mpos + 32
    except Exception:
        pass
    return None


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
    """Fast pure-Python ELF64 check for DWARF debug info (.debug_info/.debug_line) & AMDGPU metadata."""
    has_dwarf = False
    has_note = False
    lds_bytes = 0
    vgpr_count = 0
    sgpr_count = 0
    wave_size = 64
    try:
        if len(raw_bytes) >= 64 and raw_bytes[:4] == b"\x7fELF" and raw_bytes[4] == 2 and raw_bytes[5] == 1:
            e_shoff = struct.unpack_from("<Q", raw_bytes, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw_bytes, 58)
            if e_shoff and e_shentsize >= 40 and 0 < e_shnum < 4096 and e_shstrndx < e_shnum:
                shstr_off_hdr = e_shoff + e_shstrndx * e_shentsize
                shstr_off, shstr_sz = struct.unpack_from("<QQ", raw_bytes, shstr_off_hdr + 24)
                shstr = raw_bytes[shstr_off:shstr_off + min(shstr_sz, 262144)]
                for i in range(e_shnum):
                    off = e_shoff + i * e_shentsize
                    if off + 40 > len(raw_bytes):
                        break
                    sh_name, sh_type = struct.unpack_from("<II", raw_bytes, off)
                    end_nm = shstr.find(b"\x00", sh_name)
                    sname = shstr[sh_name:end_nm] if end_nm != -1 else b""
                    if sname in (b".debug_info", b".debug_line"):
                        has_dwarf = True
                    elif sh_type == 7 or sname == b".note":  # SHT_NOTE
                        has_note = True
        # Lightweight scan of AMDGPU msgpack/YAML metadata in .note for LDS/VGPR/SGPR
        if has_note:
            for key_pat, target in (
                (rb"group_segment_fixed_size[^0-9]{0,8}(\d+)", "lds"),
                (rb"vgpr_count[^0-9]{0,8}(\d+)", "vgpr"),
                (rb"sgpr_count[^0-9]{0,8}(\d+)", "sgpr"),
                (rb"wavefront_size[^0-9]{0,8}(\d+)", "wave"),
            ):
                m = re.search(key_pat, raw_bytes[-65536:])
                if m:
                    val = int(m.group(1))
                    if target == "lds":
                        lds_bytes = val
                    elif target == "vgpr":
                        vgpr_count = val
                    elif target == "sgpr":
                        sgpr_count = val
                    elif target == "wave" and val in (32, 64):
                        wave_size = val
    except Exception:
        pass
    return {
        "has_dwarf": has_dwarf,
        "lds_bytes": lds_bytes,
        "vgpr_count": vgpr_count,
        "sgpr_count": sgpr_count,
        "wave_size": wave_size,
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

    mori_info = _probe_dir_quick(mori_dir)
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

# 4. Scan target-arch .co / .hsaco binaries and fast .so symbol scan
log(f"Step 3/5: Scanning {TARGET_ARCH} .co/.hsaco kernels & .so symbols...")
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
if aiter_meta_dir:
    _add_search("aiter_co", aiter_meta_dir)
    _add_search("aiter_co", os.path.join(aiter_meta_dir, "hsa"))
for ws_hsa in ("/sgl-workspace/aiter/hsa", "/workspace/aiter/hsa", "/app/aiter/hsa"):
    _add_search("aiter_co", ws_hsa)
if mori_dir:
    _add_search("mori_co", mori_dir)
if deepep_dir:
    _add_search("deepep_co", deepep_dir)
if sglk_dir:
    _add_search("sgl_kernel_so", sglk_dir)
if sgl_dir:
    _add_search("sglang_co", sgl_dir)
for rocm_sub, src_tag in (
    ("/opt/rocm/lib/hipblaslt/library", "hipblaslt"),
    ("/opt/rocm/lib/rocblas/library", "rocblas"),
):
    _add_search(src_tag, rocm_sub)

entries = []
co_candidates = []  # (priority, src_abs_or_None, entry_idx, raw_bytes_or_None)
seen_paths = set()
seen_so_keys = set()
skipped_wrong_arch = 0
so_scanned = 0
fatbin_extracted = 0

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
            is_so = (not is_co) and low_fn.endswith(".so") and src_tag in ("aiter_co", "sgl_kernel_so", "sglang_co", "mori_co", "deepep_co")
            if not is_co and not is_so:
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
            if fp in seen_paths or os.path.islink(fp):
                continue
            seen_paths.add(fp)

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
                elif src_tag == "sglang_co":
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
                co_candidates.append((prio, fp, idx, None))

            elif is_so:
                so_scanned += 1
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
                        "source": "sgl_kernel_so" if "sgl" in src_tag else "aiter_so",
                        "rel_path": "",
                        "origin_path": os.path.relpath(fp, root),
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

                # Unbundle real TARGET_ARCH .co from priority comm / MoE / norm HIP .so fatbins!
                if fatbin_extracted < 16 and any(
                    k in low_fn for k in (
                        "all_reduce", "allreduce", "fused_ar", "mori", "deep_ep", "deepep",
                        "moe_fmoe", "moe_topk", "rmsnorm_quant", "mla_reduce",
                    )
                ):
                    co_bytes = _extract_fatbin_co_for_arch(fp, TARGET_ARCH)
                    if co_bytes and len(co_bytes) <= 8 * 1024 * 1024:
                        fatbin_extracted += 1
                        co_fn = f"{os.path.splitext(fn)[0]}_{TARGET_ARCH}_fatbin.co"
                        fmeta = infer_meta(co_fn, default_arch=TARGET_ARCH)
                        fentry = {
                            "id": f"{CATALOG_ID}:fatbin:{len(entries)}",
                            "filename": co_fn,
                            "arch": TARGET_ARCH,
                            "role": fmeta["role"],
                            "precision": fmeta["precision"],
                            "source": "aiter_fatbin_co" if src_tag == "aiter_co" else f"{src_tag}_fatbin",
                            "rel_path": "",
                            "origin_path": os.path.relpath(fp, root),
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
                            "symbol": "",
                        }
                        fidx = len(entries)
                        entries.append(fentry)
                        co_candidates.append((165, None, fidx, co_bytes))

log(f"  Indexed {len(entries)} {TARGET_ARCH} kernels ({len(co_candidates)} .co/.hsaco candidates, {fatbin_extracted} fatbin .co unbundled, {so_scanned} .so scanned, {skipped_wrong_arch} non-{TARGET_ARCH} files skipped)")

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
        for prio, fp, idx, inline_bytes in co_candidates:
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
                if e["role"] == "other" or seen_role_prec.get(rp, 0) >= 2:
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
            selected_co_files.append((fp, safe_fn, inline_bytes))
            packed_co_count += 1
            packed_co_bytes += sz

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


def find_pkg_dir(pkg_name):
    try:
        spec = importlib.util.find_spec(pkg_name)
        if spec and spec.submodule_search_locations:
            return list(spec.submodule_search_locations)[0]
    except Exception:
        pass
    return ""


def role_keywords(role):
    mapping = {
        "glue_rmsnorm": ("rmsnorm", "rms_norm", "layernorm"),
        "glue_rope_kv": ("rope", "rotary", "kv_cache", "reshape_and_cache"),
        "glue_moe_align": ("moe_align", "align_block", "moe_sum", "moe_permute"),
        "glue_quant": ("quant", "per_token_group_quant"),
        "glue_sampler": ("sampler", "greedy", "verify_tree"),
        "mori_comm": ("mori", "alltoall", "ep_dispatch", "ep_combine"),
        "allreduce_rmsnorm": ("allreduce", "all_reduce"),
        "fmoe_fp8_s2": ("fmoe", "stage2", "2stages"),
        "fmoe_fp8": ("fmoe", "fused_moe", "stage1"),
        "mla_decode": ("mla",),
        "mla_decode_mtp": ("mla", "qseqlen"),
        "fmha_prefill": ("fmha", "fwd_hd"),
        "paged_attn": ("pa_", "paged_attn"),
        "topk": ("topk",),
        "gemm_fp8": ("fp8gemm", "a8w8", "blockscale", "bpreshuffle"),
        "gemm_bf16": ("bf16gemm",),
    }
    return mapping.get(role, (role,))


# 1. Search target-arch .co/.hsaco across aiter, sgl_kernel, sglang, hipblaslt
roots = [d for d in (find_pkg_dir("aiter"), find_pkg_dir("sgl_kernel"), find_pkg_dir("sglang"), "/opt/rocm/lib/hipblaslt/library") if d and os.path.isdir(d)]
entries = []
packed_bytes = 0
seen_sha = set()
used_names = set()
co_payloads = []  # (safe_fn, bytes)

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
            if not low_fn.endswith((".co", ".hsaco")):
                continue
            fn_gfx = extract_explicit_gfx(low_fn)
            if fn_gfx and fn_gfx != TARGET_ARCH:
                continue
            low = low_fn + " " + dirpath.lower()
            matched_role = ""
            for r in wanted_roles:
                if any(kw in low for kw in role_keywords(r)):
                    matched_role = r
                    break
            if not matched_role:
                continue
            fp = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(fp)
                if sz <= 64 or sz > 10 * 1024 * 1024 or (packed_bytes + sz) > MAX_CO_BYTES:
                    continue
                raw_bytes = open(fp, "rb").read()
                h = hashlib.sha256(raw_bytes).hexdigest()
            except Exception:
                continue
            if h in seen_sha:
                continue
            seen_sha.add(h)
            safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", fn)
            if safe_fn in used_names:
                stem, ext = os.path.splitext(safe_fn)
                safe_fn = f"{stem}_{len(entries)}{ext}"
            used_names.add(safe_fn)
            co_payloads.append((safe_fn, raw_bytes))
            packed_bytes += sz
            entries.append({
                "id": f"bind:{matched_role}:{len(entries)}",
                "filename": safe_fn,
                "arch": TARGET_ARCH,
                "role": matched_role,
                "precision": "fp8",
                "source": "model_bind_co",
                "rel_path": f"co/{safe_fn}",
                "has_binary": True,
                "size_bytes": sz,
                "sha256": h,
            })

# 2. Optional CPU-only Triton AOT compilation for glue kernels (rmsnorm / quant)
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

    aot_specs = []
    if "glue_rmsnorm" in wanted_roles:
        aot_specs.append(("glue_rmsnorm", "bf16", f"triton_aot_rmsnorm_{TARGET_ARCH}.co", _hsim_rmsnorm_kernel, {"X": "*bf16", "W": "*bf16", "Y": "*bf16", "stride": "i32"}, {"N": 7168, "BLOCK": 1024}))
    if "glue_quant" in wanted_roles:
        aot_specs.append(("glue_quant", "fp8", f"triton_aot_fp8_quant_{TARGET_ARCH}.co", _hsim_fp8_quant_kernel, {"X": "*bf16", "Y": "*fp8e4b8", "S": "*fp32"}, {"N": 128, "BLOCK": 128}))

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
            _CONTAINER_INGEST_PY,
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
    max_bytes = max_co_mb * 1024 * 1024

    for dirpath, _, filenames in os.walk(rootfs):
        m_dir = gfx_re.search(dirpath.lower())
        if m_dir and m_dir.group(0) != arch:
            continue
        for fn in sorted(filenames):
            low_fn = fn.lower()
            if not low_fn.endswith((".co", ".hsaco")):
                continue
            m_fn = gfx_re.search(low_fn)
            if m_fn and m_fn.group(0) != arch:
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            sz = os.path.getsize(fp)
            if sz <= 64:
                continue
            rel_p = ""
            has_bin = False
            digest = ""
            if pack_mode in ("curated", "full") and packed_files < max_co_files and (packed_bytes + sz) <= max_bytes:
                safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", fn)
                dst = os.path.join(co_out, safe_fn)
                shutil.copy2(fp, dst)
                rel_p = f"co/{safe_fn}"
                has_bin = True
                digest = hashlib.sha256(open(fp, "rb").read()).hexdigest()
                packed_files += 1
                packed_bytes += sz
            entries.append({
                "id": f"{catalog_id}:rootfs:{len(entries)}",
                "filename": fn,
                "arch": m_fn.group(0) if m_fn else arch,
                "role": "",
                "precision": "",
                "source": "aiter_co",
                "rel_path": rel_p,
                "has_binary": has_bin,
                "size_bytes": sz,
                "sha256": digest,
            })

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
            "components": [
                {
                    "component": "AITER Custom All-Reduce",
                    "role": "1-stage / 2-stage peer load/store & fused All-Reduce + RMSNorm",
                    "form": "binary" if any("allreduce" in e["filename"].lower() for e in entries) else "absent",
                    "version_or_commit": "rootfs-scan",
                    "involves_comm": True,
                    "transports": ["LSA (peer load/store)"] if any("allreduce" in e["filename"].lower() for e in entries) else [],
                    "extract_method": "ISA-fallback",
                    "confidence": "medium" if any("allreduce" in e["filename"].lower() for e in entries) else "none",
                    "api_hits": [],
                }
            ],
            "init_params": {"mori_shmem_static_heap_gb": 4.0, "recommended_transport": "LSA", "megamoe_detected": False},
        },
        "stats": {
            "total_indexed_kernels": len(entries),
            "packed_co_binaries": packed_files,
            "packed_co_mb": round(packed_bytes / (1024.0 * 1024.0), 2),
            "registry_ops_count": 0,
            "dwarf_enabled_co": 0,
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
        _CONTAINER_BIND_PY,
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
