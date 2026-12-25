"""
modules/microarch/python/htrb_codec.py — Compact binary `.htrb` compiler & detector (P2).

Delegates serialization to `heterosim_cpu --trace <in.htr> --compile-htrb <out.htrb>` so the
binary wire format stays 1:1 with the C++ `Inst` / `InstExt` / `WaveTemplate` structs.
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import threading
from typing import Optional

from .runner import find_binary, run_microarch_cmd

HTRB_MAGIC = b"HTRB"
# v2 uses a 64B header with 64B-aligned contiguous Inst (48B) / InstExt (80B) sections for POSIX mmap.
HTRB_SCHEMA_VER = 2
_HTRB_CACHE_LOCK = threading.Lock()


def is_htrb(path: str) -> bool:
    """Return True if `path` exists and begins with the 4-byte `HTRB` magic."""
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            return f.read(4) == HTRB_MAGIC
    except OSError:
        return False


def htrb_version(path: str) -> Optional[int]:
    """Return the uint16 format version of an `.htrb` file (1 or 2), or None if invalid."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            hdr = f.read(6)
        if len(hdr) < 6 or hdr[:4] != HTRB_MAGIC:
            return None
        return int(struct.unpack("<H", hdr[4:6])[0])
    except OSError:
        return None


def compile_htr_to_htrb(htr_path: str, htrb_path: str = "", bin_path: str = "") -> str:
    """Compile a textual `.htr` trace into a compact binary `.htrb` file."""
    src = os.path.abspath(htr_path)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"trace not found: {src}")
    if htrb_path:
        dst = os.path.abspath(htrb_path)
    else:
        stem, ext = os.path.splitext(src)
        dst = (stem if ext.lower() == ".htr" else src) + ".htrb"
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    sim_bin = bin_path or find_binary("cpu")
    cmd = [sim_bin, "--trace", src, "--compile-htrb", dst]
    proc = run_microarch_cmd(cmd)
    if proc.returncode != 0 or not is_htrb(dst):
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"failed to compile {src} -> {dst} (rc={proc.returncode}): {err}")
    return dst


def get_or_compile_htrb(
    src_htr: str,
    cache_dir: Optional[str] = None,
    sim_bin: Optional[str] = None,
) -> str:
    """Return a content-hash-cached `.htrb` path for `src_htr`, compiling only on miss.

    Respects `HSIM_DISABLE_HTRB=1` (returns `src_htr` directly).
    """
    if os.environ.get("HSIM_DISABLE_HTRB") == "1":
        return src_htr
    if is_htrb(src_htr):
        return src_htr
    src = os.path.abspath(src_htr)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"trace not found: {src}")

    target_ver = os.environ.get("HSIM_HTRB_VER", "").strip()
    cache_ver = "1" if target_ver == "1" else str(HTRB_SCHEMA_VER)
    h = hashlib.sha256()
    h.update(f"htrb_schema:{cache_ver}\0".encode("utf-8"))
    with open(src, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()

    cdir = cache_dir or os.environ.get("HSIM_HTRB_CACHE_DIR") or os.path.join(
        tempfile.gettempdir(), "heterosim_htrb_cache"
    )
    os.makedirs(cdir, exist_ok=True)
    dst = os.path.join(cdir, f"{digest}.htrb")
    if is_htrb(dst):
        return dst

    with _HTRB_CACHE_LOCK:
        if is_htrb(dst):
            return dst
        tmp_dst = os.path.join(cdir, f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp.htrb")
        try:
            compile_htr_to_htrb(src, htrb_path=tmp_dst, bin_path=sim_bin or "")
            os.replace(tmp_dst, dst)
        except Exception:
            try:
                os.remove(tmp_dst)
            except OSError:
                pass
            raise
    return dst


def htrb_size_bytes(path: str) -> Optional[int]:
    """Return file size in bytes for a valid `.htrb`, else None."""
    return os.path.getsize(path) if is_htrb(path) else None
