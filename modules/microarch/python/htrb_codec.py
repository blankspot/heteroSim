"""
modules/microarch/python/htrb_codec.py — Compact binary `.htrb` compiler & detector (P2).

Delegates serialization to `heterosim_cpu --trace <in.htr> --compile-htrb <out.htrb>` so the
binary wire format stays 1:1 with the C++ `Inst` / `InstExt` / `WaveTemplate` structs.
"""
from __future__ import annotations

import os
import subprocess
from typing import Optional

from .runner import find_binary

HTRB_MAGIC = b"HTRB"


def is_htrb(path: str) -> bool:
    """Return True if `path` exists and begins with the 4-byte `HTRB` magic."""
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            return f.read(4) == HTRB_MAGIC
    except OSError:
        return False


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
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0 or not is_htrb(dst):
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"failed to compile {src} -> {dst} (rc={proc.returncode}): {err}")
    return dst


def htrb_size_bytes(path: str) -> Optional[int]:
    """Return file size in bytes for a valid `.htrb`, else None."""
    return os.path.getsize(path) if is_htrb(path) else None
