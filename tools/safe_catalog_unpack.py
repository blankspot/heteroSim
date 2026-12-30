#!/usr/bin/env python3
"""
tools/safe_catalog_unpack.py — Secure Archive & JSON Unpacker for Uploaded Image Catalogs.

Enforces strict security invariants on user-uploaded `.tar.gz`, `.tgz`, `.zip`, or `.json` bundles:
  - Rejects absolute paths, `..` traversal, symlinks, hardlinks, FIFOs, and device nodes.
  - Confines every extracted file via `os.path.realpath(dest).startswith(os.path.realpath(dest_dir) + os.sep)`.
  - Enforces extension allowlist (`.json`, `.jsonl`, `.co`, `.hsaco`, `.htr`, `.htrb`, `.txt`, `.md`, `.csv`, `.log`, plus `dryrun/sglang_srt_src.tar.gz`).
  - Enforces file count cap (20000), single-file size cap (1024 MB), and total uncompressed cap (8192 MB).
  - Supports Tier-1 fresh catalog creation, Tier-2 `model_bind` incremental merge, and embedded/standalone `dryrun/` packs.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.kernel_store import (
    CATALOG_SCHEMA,
    CATALOG_SCHEMA_V2,
    STORE_SCHEMA,
    infer_kernel_metadata,
)

ALLOWED_EXTS = {".json", ".jsonl", ".co", ".hsaco", ".htr", ".htrb", ".txt", ".md", ".csv", ".log"}
_SUPPORTED_CATALOG_SCHEMAS = (CATALOG_SCHEMA, CATALOG_SCHEMA_V2)
_KERNEL_BIN_EXTS = (".co", ".hsaco", ".htr", ".htrb")
_ALLOWED_DRYRUN_ARCHIVES = {"sglang_srt_src.tar.gz"}
_V2_CATALOG_SECTIONS = (
    "compat_schemas",
    "gpu_backend",
    "gpu_backend_spec",
    "memory_topology",
    "comm_micro_mechanisms",
    "stream_event_graph",
    "kernel_geometry_v2",
    "memory_patterns",
    "graph_capture_and_jit",
    "extraction_disclosures",
    "parallel_binding",
    "model_spec",
)
MAX_FILES = 20000
MAX_SINGLE_FILE_BYTES = 1024 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024
SAFE_CATALOG_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,96}$")
_STANDALONE_DRYRUN_FILES = (
    "dryrun_pack.json",
    "framework_profile.json",
    "runtime_probe.json",
    "deepseek_exec_info.json",
    "sglang_exec_probe.json",
    "exec_probe.json",
    "execution_graph.json",
    "framework_bundle.json",
    "report.md",
)


class UnsafeArchiveError(ValueError):
    """Raised when an uploaded archive violates path, link, extension, or size invariants."""


def _is_allowed_dryrun_archive(parts: List[str]) -> bool:
    return (
        (len(parts) == 2 and parts[0] == "dryrun" and parts[1].lower() in _ALLOWED_DRYRUN_ARCHIVES)
        or (len(parts) == 3 and parts[1] == "dryrun" and parts[2].lower() in _ALLOWED_DRYRUN_ARCHIVES)
    )


def _validate_member_path(raw_name: str, dest_root: str) -> str:
    if not raw_name or "\x00" in raw_name:
        raise UnsafeArchiveError("Archive contains empty or NUL-byte filename.")
    norm = raw_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[a-zA-Z]:", norm):
        raise UnsafeArchiveError(f"Absolute path rejected: {raw_name}")
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise UnsafeArchiveError(f"Path traversal rejected: {raw_name}")
    ext = os.path.splitext(parts[-1])[1].lower()
    if ext not in ALLOWED_EXTS and not _is_allowed_dryrun_archive(parts):
        raise UnsafeArchiveError(f"Disallowed file extension '{ext}' in archive: {raw_name}")

    base_real = os.path.realpath(dest_root)
    candidate = os.path.realpath(os.path.join(base_real, *parts))
    if not candidate.startswith(base_real + os.sep):
        raise UnsafeArchiveError(f"Escaped target directory: {raw_name}")
    return candidate


def safe_extract_archive(src_file: str, dest_dir: str, orig_filename: str = "") -> List[str]:
    """Safely extract .tar.gz/.tgz/.zip or parse a single .json catalog bundle into dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    name_low = (orig_filename or os.path.basename(src_file)).lower()

    # Case 1: Single JSON upload (image_catalog + kernel_store combined OR bare kernel_store.json)
    if name_low.endswith(".json"):
        sz = os.path.getsize(src_file)
        if sz > MAX_SINGLE_FILE_BYTES:
            raise UnsafeArchiveError("JSON payload exceeds 1024 MB limit.")
        with open(src_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise UnsafeArchiveError("Uploaded JSON must be a JSON object.")

        if isinstance(data.get("image_catalog"), dict) and isinstance(data.get("kernel_store"), dict):
            ic_schema = data["image_catalog"].get("schema")
            if ic_schema and ic_schema not in _SUPPORTED_CATALOG_SCHEMAS:
                raise UnsafeArchiveError(
                    f"Unsupported image_catalog schema '{ic_schema}'; expected {CATALOG_SCHEMA} or {CATALOG_SCHEMA_V2}."
                )
            with open(os.path.join(dest_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(data["image_catalog"], f, indent=2, ensure_ascii=False)
            with open(os.path.join(dest_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump(data["kernel_store"], f, indent=2, ensure_ascii=False)
            if isinstance(data.get("sglang_kernels_registry"), dict):
                with open(os.path.join(dest_dir, "sglang_kernels_registry.json"), "w", encoding="utf-8") as f:
                    json.dump(data["sglang_kernels_registry"], f, indent=2, ensure_ascii=False)
            if isinstance(data.get("dryrun_pack_files"), dict):
                dr_dir = os.path.join(dest_dir, "dryrun")
                os.makedirs(dr_dir, exist_ok=True)
                for fn, obj in data["dryrun_pack_files"].items():
                    safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(str(fn)))
                    if safe_fn.endswith(".json") and isinstance(obj, dict):
                        with open(os.path.join(dr_dir, safe_fn), "w", encoding="utf-8") as f:
                            json.dump(obj, f, indent=2, ensure_ascii=False)
        elif isinstance(data.get("entries"), list):
            with open(os.path.join(dest_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        elif data.get("schema") in _SUPPORTED_CATALOG_SCHEMAS or data.get("image_ref"):
            with open(os.path.join(dest_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        else:
            raise UnsafeArchiveError(
                f"Unrecognized JSON schema; expected {CATALOG_SCHEMA}, {CATALOG_SCHEMA_V2}, or {STORE_SCHEMA}."
            )
        return ["image_catalog.json", "kernel_store.json"]

    extracted: List[str] = []
    total_bytes = 0
    file_count = 0

    # Case 2: .tar.gz / .tgz / .tar
    if name_low.endswith((".tar.gz", ".tgz", ".tar")):
        try:
            tf = tarfile.open(src_file, "r:*")
        except tarfile.TarError as exc:
            raise UnsafeArchiveError(f"Invalid tar archive: {exc}") from exc
        with tf:
            for member in tf.getmembers():
                if member.isdir():
                    continue
                if member.issym() or member.islnk() or not member.isfile():
                    raise UnsafeArchiveError(f"Symlink, hardlink, or special file rejected: {member.name}")
                if member.size < 0 or member.size > MAX_SINGLE_FILE_BYTES:
                    raise UnsafeArchiveError(f"File exceeds size limit: {member.name}")
                file_count += 1
                if file_count > MAX_FILES:
                    raise UnsafeArchiveError(f"Archive exceeds max {MAX_FILES} files.")
                dest_path = _validate_member_path(member.name, dest_dir)
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                src_stream = tf.extractfile(member)
                if src_stream is None:
                    continue
                written = 0
                with src_stream, open(dest_path, "wb") as out_f:
                    while True:
                        chunk = src_stream.read(65536)
                        if not chunk:
                            break
                        written += len(chunk)
                        total_bytes += len(chunk)
                        if written > MAX_SINGLE_FILE_BYTES or total_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
                            raise UnsafeArchiveError("Archive exceeds uncompressed size limit (8192 MB).")
                        out_f.write(chunk)
                extracted.append(os.path.relpath(dest_path, dest_dir).replace(os.sep, "/"))
        return extracted

    # Case 3: .zip
    if name_low.endswith(".zip"):
        try:
            zf = zipfile.ZipFile(src_file, "r")
        except zipfile.BadZipFile as exc:
            raise UnsafeArchiveError(f"Invalid zip archive: {exc}") from exc
        with zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                # Detect POSIX symlinks stored in zip external_attr (mode 0120000)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise UnsafeArchiveError(f"Symlink in zip rejected: {info.filename}")
                if info.file_size > MAX_SINGLE_FILE_BYTES:
                    raise UnsafeArchiveError(f"File exceeds size limit: {info.filename}")
                file_count += 1
                if file_count > MAX_FILES:
                    raise UnsafeArchiveError(f"Archive exceeds max {MAX_FILES} files.")
                dest_path = _validate_member_path(info.filename, dest_dir)
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                written = 0
                with zf.open(info, "r") as src_stream, open(dest_path, "wb") as out_f:
                    while True:
                        chunk = src_stream.read(65536)
                        if not chunk:
                            break
                        written += len(chunk)
                        total_bytes += len(chunk)
                        if written > MAX_SINGLE_FILE_BYTES or total_bytes > MAX_TOTAL_UNCOMPRESSED_BYTES:
                            raise UnsafeArchiveError("Archive exceeds uncompressed size limit (8192 MB).")
                        out_f.write(chunk)
                extracted.append(os.path.relpath(dest_path, dest_dir).replace(os.sep, "/"))
        return extracted

    raise UnsafeArchiveError("Unsupported file type. Upload .tar.gz, .tgz, .zip, or .json.")


def _sanitize_catalog_id(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", (raw or "").strip())
    s = re.sub(r"_+", "_", s).strip("._-")[:90]
    if not s or not SAFE_CATALOG_ID_RE.match(s):
        return f"catalog_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    return s


_NOISE_SYMBOL_SUBSTRS = (
    "pyproperty",
    "pybind11",
    "pyinit_",
    "hipgetdeviceproperties",
    "hiplaunch",
    "__cxa_",
    "_zgv",
    "_zti",
    "_zts",
    "_ztv",
)


def _is_noise_so_symbol(sym: str) -> bool:
    if not sym:
        return False
    low = sym.lower()
    if any(tok in low for tok in _NOISE_SYMBOL_SUBSTRS):
        return True
    if sym.endswith(("D0Ev", "D1Ev", "D2Ev", "C2ERKS_")):
        return True
    return False


def _normalize_entries(raw_entries: List[Dict[str, Any]], catalog_dir: str, catalog_id: str, default_arch: str) -> List[Dict[str, Any]]:
    base_real = os.path.realpath(catalog_dir)
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    seen_fn_sym: set[Tuple[str, str]] = set()
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "")
        if sym and _is_noise_so_symbol(sym):
            continue
        rel_p = str(item.get("rel_path") or "").replace("\\", "/").lstrip("/")
        fn = os.path.basename(str(item.get("filename") or rel_p or sym or f"kernel_{idx}.co"))
        dedup_key = (fn, sym)
        if dedup_key in seen_fn_sym:
            continue
        seen_fn_sym.add(dedup_key)
        has_bin = False
        actual_rel = ""
        size_b = int(item.get("size_bytes") or 0)
        for cand in (rel_p, f"co/{fn}", fn):
            if not cand:
                continue
            cand_abs = os.path.realpath(os.path.join(base_real, cand))
            if cand_abs.startswith(base_real + os.sep) and os.path.isfile(cand_abs) and cand_abs.lower().endswith(_KERNEL_BIN_EXTS):
                has_bin = True
                actual_rel = os.path.relpath(cand_abs, base_real).replace(os.sep, "/")
                size_b = os.path.getsize(cand_abs)
                break
        inferred = infer_kernel_metadata(fn, sym, str(item.get("arch") or default_arch))
        eid = str(item.get("id") or f"{catalog_id}:{fn}:{idx}")
        if eid in seen:
            eid = f"{eid}_{idx}"
        seen.add(eid)
        entry_dict: Dict[str, Any] = {
            "id": eid,
            "filename": fn,
            "arch": str(item.get("arch") or inferred["arch"]),
            "role": str(item.get("role") or inferred["role"]),
            "precision": str(item.get("precision") or inferred["precision"]),
            "source": str(item.get("source") or "aiter_co"),
            "rel_path": actual_rel,
            "has_binary": has_bin,
            "tile_m": int(item.get("tile_m") or inferred["tile_m"]),
            "tile_n": int(item.get("tile_n") or inferred["tile_n"]),
            "tile_k": int(item.get("tile_k") or inferred["tile_k"]),
            "split_k": bool(item.get("split_k", inferred["split_k"])),
            "head_dim": int(item.get("head_dim") or inferred["head_dim"]),
            "q_seqlen": int(item.get("q_seqlen") or inferred["q_seqlen"]),
            "gqa_ratio": int(item.get("gqa_ratio") or inferred["gqa_ratio"]),
            "size_bytes": size_b,
            "sha256": str(item.get("sha256") or ""),
            "symbol": sym,
            "catalog_id": catalog_id,
        }
        if item.get("origin_path"):
            entry_dict["origin_path"] = str(item["origin_path"])
        if "has_dwarf" in item:
            entry_dict["has_dwarf"] = bool(item["has_dwarf"])
        for num_k in (
            "lds_bytes",
            "vgpr_count",
            "agpr_count",
            "sgpr_count",
            "private_bytes",
            "wave_size",
            "max_flat_workgroup_size",
            "kernarg_segment_size",
            "waves_per_block",
        ):
            if item.get(num_k) is not None:
                try:
                    entry_dict[num_k] = int(item[num_k])
                except (TypeError, ValueError):
                    pass
        if isinstance(item.get("reqd_workgroup_size"), list):
            entry_dict["reqd_workgroup_size"] = [int(x) for x in item["reqd_workgroup_size"] if isinstance(x, (int, float))]
        if isinstance(item.get("extra"), dict) and item["extra"]:
            entry_dict["extra"] = item["extra"]
        out.append(entry_dict)
    return out


def _sync_embedded_dryrun_artifacts(work_dir: str, target_dir: str) -> Dict[str, Any]:
    """Copy embedded `dryrun/` or standalone dry-run pack files into `<target_dir>/dryrun/`."""
    dst_root = os.path.join(target_dir, "dryrun")
    copied: List[str] = []

    def _copy_tree(src_base: str, dst_base: str, rel_prefix: str = "") -> None:
        if not os.path.isdir(src_base):
            return
        for dp, _, fns in os.walk(src_base):
            for fn in sorted(fns):
                ext = os.path.splitext(fn)[1].lower()
                rel = os.path.relpath(os.path.join(dp, fn), src_base).replace(os.sep, "/")
                allow_dryrun_arc = (
                    not rel_prefix
                    and rel.count("/") == 0
                    and fn.lower() in _ALLOWED_DRYRUN_ARCHIVES
                )
                if ext not in ALLOWED_EXTS and not allow_dryrun_arc:
                    continue
                src_fp = os.path.join(dp, fn)
                dst_fp = os.path.join(dst_base, *rel.split("/"))
                os.makedirs(os.path.dirname(dst_fp), exist_ok=True)
                shutil.copy2(src_fp, dst_fp)
                full_rel = f"{rel_prefix}{rel}" if rel_prefix else rel
                if full_rel not in copied:
                    copied.append(full_rel)

    emb_src = os.path.join(work_dir, "dryrun")
    if os.path.isdir(emb_src):
        _copy_tree(emb_src, dst_root)

    for fn in _STANDALONE_DRYRUN_FILES:
        src_fp = os.path.join(work_dir, fn)
        if os.path.isfile(src_fp):
            os.makedirs(dst_root, exist_ok=True)
            shutil.copy2(src_fp, os.path.join(dst_root, fn))
            if fn not in copied:
                copied.append(fn)

    for sub in ("isa_path", "traces"):
        sub_src = os.path.join(work_dir, sub)
        if os.path.isdir(sub_src):
            _copy_tree(sub_src, os.path.join(dst_root, sub), rel_prefix=f"{sub}/")

    if not os.path.isdir(dst_root):
        return {}

    existing_files: List[str] = []
    for dp, _, fns in os.walk(dst_root):
        for fn in sorted(fns):
            existing_files.append(os.path.relpath(os.path.join(dp, fn), dst_root).replace(os.sep, "/"))
    if not existing_files:
        return {}

    sim_ov_keys: List[str] = []
    for probe_fn in ("deepseek_exec_info.json", "exec_probe.json", "sglang_exec_probe.json"):
        pp = os.path.join(dst_root, probe_fn)
        if os.path.isfile(pp):
            try:
                with open(pp, "r", encoding="utf-8") as _pf:
                    pdoc = json.load(_pf)
                if isinstance(pdoc, dict) and isinstance(pdoc.get("sim_overrides"), dict):
                    sim_ov_keys = sorted(str(k) for k in pdoc["sim_overrides"].keys())
                    break
            except Exception:
                pass

    return {
        "embedded": True,
        "rel_dir": "dryrun",
        "files": sorted(existing_files),
        "sim_overrides_keys": sim_ov_keys,
        "has_framework_profile": "framework_profile.json" in existing_files,
        "has_exec_probe": any(f in existing_files for f in ("deepseek_exec_info.json", "exec_probe.json", "sglang_exec_probe.json")),
        "has_execution_graph": "execution_graph.json" in existing_files,
        "has_isa_path": any(f == "isa_path/isa_path.json" or f == "isa_path.json" for f in existing_files),
        "has_runtime_probe": "runtime_probe.json" in existing_files,
    }


def install_or_merge_catalog(
    src_file: str,
    orig_filename: str,
    catalogs_root: str,
    merge_catalog_id: str = "",
) -> Dict[str, Any]:
    os.makedirs(catalogs_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hsim_unpack_") as tmp:
        safe_extract_archive(src_file, tmp, orig_filename=orig_filename)

        # Handle archives wrapped in a single top-level directory
        root_entries = os.listdir(tmp)
        work_dir = tmp
        if len(root_entries) == 1 and os.path.isdir(os.path.join(tmp, root_entries[0])):
            cand = os.path.join(tmp, root_entries[0])
            if any(
                os.path.isfile(os.path.join(cand, marker))
                for marker in ("image_catalog.json", "kernel_store.json", "dryrun_pack.json", "framework_profile.json")
            ):
                work_dir = cand

        cat_path = os.path.join(work_dir, "image_catalog.json")
        ks_path = os.path.join(work_dir, "kernel_store.json")
        reg_path = os.path.join(work_dir, "sglang_kernels_registry.json")

        cat_meta: Dict[str, Any] = {}
        if os.path.isfile(cat_path):
            with open(cat_path, "r", encoding="utf-8") as f:
                cat_meta = json.load(f)
        ks_raw: Dict[str, Any] = {}
        if os.path.isfile(ks_path):
            with open(ks_path, "r", encoding="utf-8") as f:
                ks_raw = json.load(f)

        has_dryrun = os.path.isdir(os.path.join(work_dir, "dryrun")) or any(
            os.path.isfile(os.path.join(work_dir, fn))
            for fn in ("dryrun_pack.json", "framework_profile.json", "deepseek_exec_info.json")
        )

        new_entries_raw = (ks_raw.get("entries") or []) if isinstance(ks_raw, dict) else (ks_raw if isinstance(ks_raw, list) else [])
        if not cat_meta and not new_entries_raw:
            # Allow pure `.co` archive uploads and standalone dry-run pack archives
            co_found = []
            for dp, _, fns in os.walk(work_dir):
                for fn in sorted(fns):
                    if fn.lower().endswith(_KERNEL_BIN_EXTS):
                        rel = os.path.relpath(os.path.join(dp, fn), work_dir).replace(os.sep, "/")
                        co_found.append({"filename": fn, "rel_path": rel, "source": "uploaded_co"})
            if not co_found and not has_dryrun:
                raise UnsafeArchiveError("Archive contains neither image_catalog.json, kernel_store.json, dryrun_pack.json, nor .co binaries.")
            new_entries_raw = co_found

        now_iso = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        default_arch = str(cat_meta.get("gfx_arch") or "gfx942")

        # Determine target catalog directory (merge vs fresh)
        if merge_catalog_id:
            if not SAFE_CATALOG_ID_RE.match(merge_catalog_id):
                raise UnsafeArchiveError("Invalid target merge catalog_id.")
            target_dir = os.path.realpath(os.path.join(catalogs_root, merge_catalog_id))
            root_real = os.path.realpath(catalogs_root)
            if not target_dir.startswith(root_real + os.sep) or not os.path.isdir(target_dir):
                raise UnsafeArchiveError(f"Target catalog '{merge_catalog_id}' does not exist for merge.")
            catalog_id = merge_catalog_id
            with open(os.path.join(target_dir, "image_catalog.json"), "r", encoding="utf-8") as f:
                existing_cat = json.load(f)
            with open(os.path.join(target_dir, "kernel_store.json"), "r", encoding="utf-8") as f:
                existing_ks = json.load(f)
            existing_entries = list(existing_ks.get("entries") or [])

            # Copy new .co files into target_dir/co/
            os.makedirs(os.path.join(target_dir, "co"), exist_ok=True)
            for dp, _, fns in os.walk(work_dir):
                for fn in fns:
                    if fn.lower().endswith(_KERNEL_BIN_EXTS):
                        safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", fn)
                        shutil.copy2(os.path.join(dp, fn), os.path.join(target_dir, "co", safe_fn))

            norm_new = _normalize_entries(new_entries_raw, target_dir, catalog_id, str(existing_cat.get("gfx_arch") or default_arch))
            by_key = {(e.get("filename"), e.get("symbol", "")): e for e in existing_entries}
            added = 0
            upgraded = 0
            for ne in norm_new:
                k = (ne["filename"], ne.get("symbol", ""))
                if k in by_key:
                    if ne["has_binary"] and not by_key[k].get("has_binary"):
                        by_key[k] = ne
                        upgraded += 1
                else:
                    by_key[k] = ne
                    added += 1

            merged_entries = list(by_key.values())
            role_counts: Dict[str, int] = {}
            packed_role_counts: Dict[str, int] = {}
            for e in merged_entries:
                r = str(e.get("role") or "other")
                role_counts[r] = role_counts.get(r, 0) + 1
                if e.get("has_binary"):
                    packed_role_counts[r] = packed_role_counts.get(r, 0) + 1
            packed_bins = [e for e in merged_entries if e.get("has_binary")]
            dwarf_count = sum(1 for e in packed_bins if e.get("has_dwarf"))
            existing_cat["updated_at"] = now_iso
            if isinstance(cat_meta.get("comm_inventory"), dict):
                existing_cat["comm_inventory"] = cat_meta["comm_inventory"]
            if isinstance(cat_meta.get("host_launch_specs"), dict):
                existing_cat["host_launch_specs"] = cat_meta["host_launch_specs"]
            if isinstance(cat_meta.get("ingest_diagnostics"), dict):
                existing_cat["ingest_diagnostics"] = cat_meta["ingest_diagnostics"]
            if cat_meta.get("schema") == CATALOG_SCHEMA_V2:
                existing_cat["schema"] = CATALOG_SCHEMA_V2
            for v2_key in _V2_CATALOG_SECTIONS:
                if v2_key in cat_meta and cat_meta[v2_key] is not None:
                    existing_cat[v2_key] = cat_meta[v2_key]
            if isinstance(cat_meta.get("extractor_version"), str) and cat_meta["extractor_version"]:
                existing_cat["extractor_version"] = cat_meta["extractor_version"]
            merged_dryrun = _sync_embedded_dryrun_artifacts(work_dir, target_dir)
            if merged_dryrun:
                existing_cat["dryrun_pack"] = merged_dryrun
            for _extra_root_json in ("dispatch_tables.json", "golden_dispatch.json"):
                _ej_src = os.path.join(work_dir, _extra_root_json)
                if os.path.isfile(_ej_src):
                    shutil.copy2(_ej_src, os.path.join(target_dir, _extra_root_json))
            if isinstance(cat_meta.get("unified_mem_attribution_summary"), dict):
                existing_cat["unified_mem_attribution_summary"] = cat_meta["unified_mem_attribution_summary"]
            existing_cat["last_merge"] = {
                "merged_at": now_iso,
                "pack_kind": str(cat_meta.get("pack_kind") or "model_bind"),
                "added_entries": added,
                "upgraded_binaries": upgraded,
            }
            merged_stats = {
                **(existing_cat.get("stats") or {}),
                "total_indexed_kernels": len(merged_entries),
                "packed_co_binaries": len(packed_bins),
                "packed_co_mb": round(sum(int(e.get("size_bytes") or 0) for e in packed_bins) / (1024.0 * 1024.0), 2),
                "role_counts": role_counts,
                "packed_role_counts": packed_role_counts,
                "dwarf_enabled_co": dwarf_count,
            }
            if isinstance((cat_meta.get("stats") or {}).get("unified_mem_attribution"), dict):
                merged_stats["unified_mem_attribution"] = cat_meta["stats"]["unified_mem_attribution"]
            existing_cat["stats"] = merged_stats
            with open(os.path.join(target_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(existing_cat, f, indent=2, ensure_ascii=False)
            with open(os.path.join(target_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": STORE_SCHEMA, "catalog_id": catalog_id, "entries": merged_entries}, f, indent=2, ensure_ascii=False)
            return existing_cat

        # Fresh Tier-1 catalog install
        raw_id = str(cat_meta.get("catalog_id") or os.path.splitext(os.path.basename(orig_filename))[0].replace(".tar", ""))
        catalog_id = _sanitize_catalog_id(raw_id)
        root_real = os.path.realpath(catalogs_root)
        target_dir = os.path.realpath(os.path.join(root_real, catalog_id))
        if not target_dir.startswith(root_real + os.sep):
            raise UnsafeArchiveError("Resolved catalog path escaped catalogs root.")
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(os.path.join(target_dir, "co"), exist_ok=True)

        for dp, _, fns in os.walk(work_dir):
            for fn in fns:
                if fn.lower().endswith(_KERNEL_BIN_EXTS):
                    safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", fn)
                    shutil.copy2(os.path.join(dp, fn), os.path.join(target_dir, "co", safe_fn))
        if os.path.isfile(reg_path):
            shutil.copy2(reg_path, os.path.join(target_dir, "sglang_kernels_registry.json"))
        for _extra_root_json in ("dispatch_tables.json", "golden_dispatch.json"):
            _ej_src = os.path.join(work_dir, _extra_root_json)
            if os.path.isfile(_ej_src):
                shutil.copy2(_ej_src, os.path.join(target_dir, _extra_root_json))

        norm_entries = _normalize_entries(new_entries_raw, target_dir, catalog_id, default_arch)
        role_counts = {}
        packed_role_counts = {}
        for e in norm_entries:
            r = str(e.get("role") or "other")
            role_counts[r] = role_counts.get(r, 0) + 1
            if e.get("has_binary"):
                packed_role_counts[r] = packed_role_counts.get(r, 0) + 1
        packed_bins = [e for e in norm_entries if e.get("has_binary")]
        dwarf_count = sum(1 for e in packed_bins if e.get("has_dwarf"))
        if dwarf_count == 0 and isinstance((cat_meta.get("stats") or {}).get("dwarf_enabled_co"), int):
            dwarf_count = int(cat_meta["stats"]["dwarf_enabled_co"])

        reg_count = int((cat_meta.get("stats") or {}).get("registry_ops_count") or 0)
        if os.path.isfile(os.path.join(target_dir, "sglang_kernels_registry.json")):
            try:
                with open(os.path.join(target_dir, "sglang_kernels_registry.json"), "r", encoding="utf-8") as _rf:
                    reg_doc = json.load(_rf)
                reg_count = len(reg_doc.get("ops") or [])
            except Exception:
                pass
        fresh_dryrun = _sync_embedded_dryrun_artifacts(work_dir, target_dir)
        if not cat_meta and has_dryrun:
            for _dr_fn in ("dryrun_pack.json", "framework_profile.json"):
                _dr_p = os.path.join(target_dir, "dryrun", _dr_fn)
                if os.path.isfile(_dr_p):
                    try:
                        with open(_dr_p, "r", encoding="utf-8") as _dpf:
                            _dd = json.load(_dpf)
                        if isinstance(_dd, dict):
                            _tgt = _dd.get("target") if isinstance(_dd.get("target"), dict) else {}
                            cat_meta.setdefault("pack_kind", "dryrun_pack")
                            if _tgt.get("framework") or _dd.get("framework"):
                                cat_meta.setdefault("framework", _tgt.get("framework") or _dd.get("framework"))
                            if _tgt.get("gfx_arch"):
                                cat_meta.setdefault("gfx_arch", _tgt.get("gfx_arch"))
                            if _tgt.get("image_ref"):
                                cat_meta.setdefault("image_ref", _tgt.get("image_ref"))
                    except Exception:
                        pass
            default_arch = str(cat_meta.get("gfx_arch") or default_arch)

        cat_schema_out = (
            CATALOG_SCHEMA_V2
            if cat_meta.get("schema") == CATALOG_SCHEMA_V2
            else CATALOG_SCHEMA
        )
        final_cat: Dict[str, Any] = {
            "schema": cat_schema_out,
            "pack_kind": str(cat_meta.get("pack_kind") or "image_ingest"),
            "catalog_id": catalog_id,
            "image_ref": str(cat_meta.get("image_ref") or orig_filename or catalog_id),
            "image_digest": str(cat_meta.get("image_digest") or ""),
            "gfx_arch": default_arch,
            "pack_mode": str(cat_meta.get("pack_mode") or ("curated" if packed_bins else "index")),
            "framework": str(cat_meta.get("framework") or "sglang"),
            "versions": cat_meta.get("versions") if isinstance(cat_meta.get("versions"), dict) else {},
            "created_at": str(cat_meta.get("created_at") or now_iso),
            "uploaded_at": now_iso,
            "server_args_count": int(cat_meta.get("server_args_count") or len(cat_meta.get("server_args_defaults") or {})),
            "server_args_defaults": cat_meta.get("server_args_defaults") if isinstance(cat_meta.get("server_args_defaults"), dict) else {},
            "stats": {
                "total_indexed_kernels": len(norm_entries),
                "packed_co_binaries": len(packed_bins),
                "packed_co_mb": round(sum(int(e.get("size_bytes") or 0) for e in packed_bins) / (1024.0 * 1024.0), 2),
                "registry_ops_count": reg_count,
                "role_counts": role_counts,
                "packed_role_counts": packed_role_counts,
                "dwarf_enabled_co": dwarf_count,
            },
        }
        if isinstance(cat_meta.get("elapsed_s"), (int, float)):
            final_cat["elapsed_s"] = cat_meta["elapsed_s"]
        if isinstance(cat_meta.get("comm_inventory"), dict):
            final_cat["comm_inventory"] = cat_meta["comm_inventory"]
        if isinstance(cat_meta.get("host_launch_specs"), dict):
            final_cat["host_launch_specs"] = cat_meta["host_launch_specs"]
        if isinstance(cat_meta.get("ingest_diagnostics"), dict):
            final_cat["ingest_diagnostics"] = cat_meta["ingest_diagnostics"]
        for v2_key in _V2_CATALOG_SECTIONS:
            if v2_key in cat_meta and cat_meta[v2_key] is not None:
                final_cat[v2_key] = cat_meta[v2_key]
        if fresh_dryrun:
            final_cat["dryrun_pack"] = fresh_dryrun
        if isinstance((cat_meta.get("stats") or {}).get("unified_mem_attribution"), dict):
            final_cat["stats"]["unified_mem_attribution"] = cat_meta["stats"]["unified_mem_attribution"]
        if isinstance(cat_meta.get("unified_mem_attribution_summary"), dict):
            final_cat["unified_mem_attribution_summary"] = cat_meta["unified_mem_attribution_summary"]
        if isinstance(cat_meta.get("extractor_version"), str) and cat_meta["extractor_version"]:
            final_cat["extractor_version"] = cat_meta["extractor_version"]
        with open(os.path.join(target_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
            json.dump(final_cat, f, indent=2, ensure_ascii=False)
        with open(os.path.join(target_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
            json.dump({"schema": STORE_SCHEMA, "catalog_id": catalog_id, "entries": norm_entries}, f, indent=2, ensure_ascii=False)
        return final_cat


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe unpacker for HeteroSim Image Catalogs")
    ap.add_argument("--input", required=True)
    ap.add_argument("--orig-name", required=True)
    ap.add_argument("--catalogs-root", required=True)
    ap.add_argument("--merge-catalog-id", default="")
    args = ap.parse_args(argv)
    try:
        res = install_or_merge_catalog(
            src_file=args.input,
            orig_filename=args.orig_name,
            catalogs_root=args.catalogs_root,
            merge_catalog_id=args.merge_catalog_id,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except UnsafeArchiveError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except Exception as exc:
        print(json.dumps({"error": f"Failed to unpack catalog: {exc}"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
