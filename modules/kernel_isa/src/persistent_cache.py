"""
modules/kernel_isa/src/persistent_cache.py — Stdlib-only persistent SQLite WAL L2 cache.

Content-addressed across:
  (schema_ver, binary_sig, catalog_sig, cal_sig, topo_sig, job_key)

Default OFF: inactive unless an explicit `cache_dir` is passed or the
`HSIM_PERSISTENT_CACHE_DIR` environment variable is set.

Thread- and process-safe via SQLite WAL mode, `busy_timeout=5000`,
`synchronous=NORMAL`, autocommit (`isolation_level=None`), and thread-local
connections. Corrupt or read-only database paths degrade cleanly to cache
misses without crashing simulation.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

CACHE_SCHEMA_VER = "hsim_l2_v1"
DEFAULT_DB_FILENAME = "hsim_l2_cache.sqlite3"
DEFAULT_MAX_ENTRIES = 16384
_BUSY_TIMEOUT_MS = 5000
_ACCESS_TOUCH_INTERVAL_S = 60.0
_MAX_LOCK_RETRIES = 4

_FILE_SIG_LOCK = threading.Lock()
_FILE_SIG_CACHE: Dict[Tuple[int, int, int, int], str] = {}
_FILE_SIG_CACHE_MAX = 1024

_DEFAULT_CACHE_LOCK = threading.Lock()
_DEFAULT_CACHE_BY_DIR: Dict[str, "PersistentSimCache"] = {}

_KERNEL_ISA_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MODELING_CODE_FILES: Tuple[str, ...] = (
    os.path.join(_KERNEL_ISA_SRC_DIR, "lockstep_layer.py"),
    os.path.join(_KERNEL_ISA_SRC_DIR, "io_oracle_mixin.py"),
    os.path.join(_KERNEL_ISA_SRC_DIR, "execution_binding.py"),
    os.path.join(_KERNEL_ISA_SRC_DIR, "isa_extractor.py"),
    os.path.join(_KERNEL_ISA_SRC_DIR, "cycle_oracle.py"),
)


def modeling_code_sig(paths: Optional[Sequence[str]] = None) -> str:
    """Compute a fast stat-cached composite signature over core L2/L1 Python modeling files.

    Ensures Python-side modeling fixes (e.g., VA stride, occupancy formula, skew accounting)
    automatically invalidate stale SQLite cache entries even if `heterosim_cpu` was not rebuilt.
    """
    target_paths = list(paths) if paths is not None else list(_DEFAULT_MODELING_CODE_FILES)
    h = hashlib.sha256()
    parts = 0
    for p in target_paths:
        sig = file_content_sig(p)
        if sig:
            h.update(f"{os.path.basename(p)}={sig}\n".encode("utf-8"))
            parts += 1
    if parts == 0:
        return ""
    return f"py:{h.hexdigest()[:20]}"


def file_content_sig(path: str, *, max_bytes: int = 0) -> str:
    """Return a cached content SHA-256 signature for `path`, or '' if missing."""
    p = str(path or "").strip()
    if not p or not os.path.isfile(p):
        return ""
    try:
        st = os.stat(p)
    except OSError:
        return ""
    stat_key = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    if max_bytes <= 0:
        with _FILE_SIG_LOCK:
            cached = _FILE_SIG_CACHE.get(stat_key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    try:
        remaining = int(max_bytes) if max_bytes > 0 else -1
        with open(p, "rb") as f:
            while remaining != 0:
                chunk_size = (1 << 20) if remaining < 0 else min(1 << 20, remaining)
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
                if remaining > 0:
                    remaining -= len(chunk)
    except OSError:
        return ""
    sig = f"{stat_key[2]}:{h.hexdigest()[:24]}"
    if max_bytes <= 0:
        with _FILE_SIG_LOCK:
            if len(_FILE_SIG_CACHE) >= _FILE_SIG_CACHE_MAX:
                _FILE_SIG_CACHE.pop(next(iter(_FILE_SIG_CACHE)), None)
            _FILE_SIG_CACHE[stat_key] = sig
    return sig


def catalog_content_sig(catalog_dir: str = "") -> str:
    """Compute a stable signature for the active image catalog directory (including memory attribution)."""
    cat_dir = str(catalog_dir or os.environ.get("HSIM_IMAGE_CATALOG_DIR", "") or "").strip()
    if not cat_dir:
        return "none"
    if not os.path.isdir(cat_dir):
        return f"missing:{os.path.basename(os.path.normpath(cat_dir))}"
    cat_json = os.path.join(cat_dir, "image_catalog.json")
    sig = file_content_sig(cat_json)
    attr_json = os.path.join(cat_dir, "dryrun", "unified_mem_attribution.json")
    attr_sig = file_content_sig(attr_json)
    base_name = os.path.basename(os.path.normpath(cat_dir))
    if sig:
        return f"{base_name}:{sig}|attr:{attr_sig}" if attr_sig else f"{base_name}:{sig}"
    try:
        mt = int(os.path.getmtime(cat_dir))
    except OSError:
        mt = 0
    return f"{base_name}:mt{mt}|attr:{attr_sig}" if attr_sig else f"{base_name}:mt{mt}"


def build_key_parts(
    *,
    schema_ver: str = CACHE_SCHEMA_VER,
    binary_sig: str = "",
    catalog_sig: str = "",
    cal_sig: str = "",
    topo_sig: str = "",
    job_key: Any = None,
    code_sig: str = "",
) -> Dict[str, Any]:
    """Build canonical composite key parts dict."""
    out: Dict[str, Any] = {
        "schema_ver": str(schema_ver or CACHE_SCHEMA_VER),
        "binary_sig": str(binary_sig or ""),
        "catalog_sig": str(catalog_sig or ""),
        "cal_sig": str(cal_sig or ""),
        "topo_sig": str(topo_sig or ""),
        "job_key": job_key,
    }
    if code_sig:
        out["code_sig"] = str(code_sig)
    return out


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def compute_content_key(key_parts: Any, *, default_schema_ver: str = CACHE_SCHEMA_VER) -> str:
    """Compute SHA-256 hex digest of canonical composite key parts."""
    if isinstance(key_parts, dict):
        canonical: Dict[str, Any] = {
            "schema_ver": str(key_parts.get("schema_ver", default_schema_ver) or default_schema_ver),
            "binary_sig": str(key_parts.get("binary_sig", "") or ""),
            "catalog_sig": str(key_parts.get("catalog_sig", "") or ""),
            "cal_sig": str(key_parts.get("cal_sig", "") or ""),
            "topo_sig": str(key_parts.get("topo_sig", "") or ""),
            "job_key": key_parts.get("job_key"),
        }
        for k in sorted(key_parts.keys()):
            if k not in canonical:
                canonical[k] = key_parts[k]
    elif isinstance(key_parts, (tuple, list)):
        if len(key_parts) == 6:
            canonical = {
                "schema_ver": str(key_parts[0] or default_schema_ver),
                "binary_sig": str(key_parts[1] or ""),
                "catalog_sig": str(key_parts[2] or ""),
                "cal_sig": str(key_parts[3] or ""),
                "topo_sig": str(key_parts[4] or ""),
                "job_key": key_parts[5],
            }
        elif len(key_parts) == 5:
            canonical = {
                "schema_ver": str(default_schema_ver),
                "binary_sig": str(key_parts[0] or ""),
                "catalog_sig": str(key_parts[1] or ""),
                "cal_sig": str(key_parts[2] or ""),
                "topo_sig": str(key_parts[3] or ""),
                "job_key": key_parts[4],
            }
        else:
            canonical = {
                "schema_ver": str(default_schema_ver),
                "binary_sig": "",
                "catalog_sig": "",
                "cal_sig": "",
                "topo_sig": "",
                "job_key": list(key_parts),
            }
    else:
        canonical = {
            "schema_ver": str(default_schema_ver),
            "binary_sig": "",
            "catalog_sig": "",
            "cal_sig": "",
            "topo_sig": "",
            "job_key": key_parts,
        }
    payload = _canonical_json(canonical).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_oracle_key_parts(
    *,
    bin_path: str = "",
    catalog_dir: str = "",
    cal_file: str = "",
    no_cal: bool = False,
    arch_override_json: str = "",
    addrstream_path: str = "",
    cal_sig_extra: str = "",
    topo_sig: str = "",
    job_key: Any = None,
    schema_ver: str = CACHE_SCHEMA_VER,
    code_sig: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute content-addressed key parts for oracle cache lookups."""
    bin_sig = file_content_sig(bin_path) if bin_path else ""
    cat_sig = catalog_content_sig(catalog_dir)
    eff_code_sig = modeling_code_sig() if code_sig is None else str(code_sig or "")

    cal_bits: List[str] = []
    if no_cal:
        cal_bits.append("nocal")
    elif cal_file:
        cf_sig = file_content_sig(cal_file)
        cal_bits.append(f"cal:{cf_sig}" if cf_sig else f"cal:{os.path.basename(cal_file)}")
    else:
        cal_bits.append("default")
    if arch_override_json:
        ov_sig = file_content_sig(arch_override_json)
        cal_bits.append(f"ov:{ov_sig}" if ov_sig else f"ov:{os.path.basename(arch_override_json)}")
    if addrstream_path:
        ad_sig = file_content_sig(addrstream_path, max_bytes=65536)
        cal_bits.append(f"addr:{ad_sig}" if ad_sig else f"addr:{os.path.basename(addrstream_path)}")
    if cal_sig_extra:
        cal_bits.append(str(cal_sig_extra))

    return build_key_parts(
        schema_ver=schema_ver,
        binary_sig=bin_sig,
        catalog_sig=cat_sig,
        cal_sig="|".join(cal_bits),
        topo_sig=str(topo_sig or ""),
        job_key=job_key,
        code_sig=eff_code_sig,
    )


def _is_busy_error(exc: sqlite3.Error) -> bool:
    msg = str(exc).lower()
    return ("locked" in msg) or ("busy" in msg)


class PersistentSimCache:
    """Thread- and process-safe SQLite WAL content-addressed L2 simulation cache.

    Activation rules:
      - Pass explicit `cache_dir` (non-empty path) -> enabled.
      - Leave `cache_dir=None` and set `HSIM_PERSISTENT_CACHE_DIR` -> enabled.
      - Leave both unset/empty -> DISABLED (no files or directories created).
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        *,
        db_filename: str = DEFAULT_DB_FILENAME,
        schema_ver: str = CACHE_SCHEMA_VER,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        busy_timeout_ms: int = _BUSY_TIMEOUT_MS,
    ) -> None:
        if cache_dir is None:
            resolved_dir = os.environ.get("HSIM_PERSISTENT_CACHE_DIR", "").strip()
        else:
            resolved_dir = str(cache_dir).strip()
        self.cache_dir: str = resolved_dir
        self.db_filename: str = str(db_filename or DEFAULT_DB_FILENAME)
        self.schema_ver: str = str(schema_ver or CACHE_SCHEMA_VER)
        self.max_entries: int = max(1, int(max_entries or DEFAULT_MAX_ENTRIES))
        self.busy_timeout_ms: int = max(100, int(busy_timeout_ms or _BUSY_TIMEOUT_MS))
        self._db_path: str = os.path.join(self.cache_dir, self.db_filename) if self.cache_dir else ""
        self._configured: bool = bool(self.cache_dir)
        self._disabled_reason: str = ""
        self._schema_ready: bool = False
        self._init_lock = threading.Lock()
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._conns: List[sqlite3.Connection] = []
        self._stats_lock = threading.Lock()
        self._hits: int = 0
        self._misses: int = 0
        self._puts: int = 0

    @property
    def enabled(self) -> bool:
        return self._configured and not self._disabled_reason

    @property
    def db_path(self) -> str:
        return self._db_path

    def _open_connection(self) -> Optional[sqlite3.Connection]:
        if not self.enabled:
            return None
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        if not self._schema_ready:
            with self._init_lock:
                if not self._schema_ready:
                    init_conn: Optional[sqlite3.Connection] = None
                    try:
                        os.makedirs(self.cache_dir, exist_ok=True)
                        init_conn = sqlite3.connect(
                            self._db_path,
                            timeout=max(0.1, self.busy_timeout_ms / 1000.0),
                            isolation_level=None,
                        )
                        init_conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)};")
                        init_conn.execute("PRAGMA journal_mode=WAL;")
                        init_conn.execute("PRAGMA synchronous=NORMAL;")
                        init_conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS cache_entries (
                                namespace TEXT NOT NULL,
                                cache_key TEXT NOT NULL,
                                value_json TEXT NOT NULL,
                                created_at REAL NOT NULL,
                                last_access REAL NOT NULL,
                                PRIMARY KEY (namespace, cache_key)
                            );
                            """
                        )
                        init_conn.execute(
                            """
                            CREATE INDEX IF NOT EXISTS idx_cache_entries_last_access
                            ON cache_entries(last_access, created_at);
                            """
                        )
                        self._schema_ready = True
                    except (sqlite3.Error, OSError) as exc:
                        if init_conn is not None:
                            try:
                                init_conn.close()
                            except sqlite3.Error:
                                pass
                        self._disabled_reason = f"{type(exc).__name__}: {exc}"
                        return None
                    self._local.conn = init_conn
                    with self._conns_lock:
                        self._conns.append(init_conn)
                    return init_conn

        try:
            conn = sqlite3.connect(
                self._db_path,
                timeout=max(0.1, self.busy_timeout_ms / 1000.0),
                isolation_level=None,
            )
            conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)};")
            conn.execute("PRAGMA synchronous=NORMAL;")
        except (sqlite3.Error, OSError) as exc:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            with self._init_lock:
                self._disabled_reason = f"{type(exc).__name__}: {exc}"
            return None

        self._local.conn = conn
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def _drop_thread_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            self._local.conn = None
            try:
                conn.close()
            except sqlite3.Error:
                pass
            with self._conns_lock:
                try:
                    self._conns.remove(conn)
                except ValueError:
                    pass

    def close(self) -> None:
        """Close all thread-local SQLite connections opened by this cache instance."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        self._local = threading.local()
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass

    def get(self, namespace: str, key_parts: Any) -> Any | None:
        """Look up a cached JSON value; returns `None` on miss or DB error."""
        if not self.enabled:
            with self._stats_lock:
                self._misses += 1
            return None
        ns = str(namespace or "default")
        ck = compute_content_key(key_parts, default_schema_ver=self.schema_ver)
        for attempt in range(_MAX_LOCK_RETRIES):
            conn = self._open_connection()
            if conn is None:
                break
            try:
                row = conn.execute(
                    "SELECT value_json, last_access FROM cache_entries WHERE namespace = ? AND cache_key = ?",
                    (ns, ck),
                ).fetchone()
                if row is None:
                    with self._stats_lock:
                        self._misses += 1
                    return None
                raw_json, last_access = row
                try:
                    val = json.loads(raw_json)
                except (TypeError, ValueError):
                    with self._stats_lock:
                        self._misses += 1
                    return None
                now = time.time()
                if (now - float(last_access or 0.0)) >= _ACCESS_TOUCH_INTERVAL_S:
                    try:
                        conn.execute(
                            "UPDATE cache_entries SET last_access = ? WHERE namespace = ? AND cache_key = ?",
                            (now, ns, ck),
                        )
                    except sqlite3.Error:
                        pass
                with self._stats_lock:
                    self._hits += 1
                return val
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                    time.sleep(0.005 * (attempt + 1))
                    continue
                self._drop_thread_conn()
                break
            except (sqlite3.Error, OSError):
                self._drop_thread_conn()
                break
        with self._stats_lock:
            self._misses += 1
        return None

    def put(self, namespace: str, key_parts: Any, value: Any) -> None:
        """Persist a JSON-serializable value; degrades cleanly on DB/serialization error."""
        if not self.enabled:
            return
        ns = str(namespace or "default")
        ck = compute_content_key(key_parts, default_schema_ver=self.schema_ver)
        try:
            value_json = json.dumps(value, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            return
        now = time.time()
        for attempt in range(_MAX_LOCK_RETRIES):
            conn = self._open_connection()
            if conn is None:
                return
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO cache_entries
                        (namespace, cache_key, value_json, created_at, last_access)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (ns, ck, value_json, now, now),
                )
                with self._stats_lock:
                    self._puts += 1
                return
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                    time.sleep(0.005 * (attempt + 1))
                    continue
                self._drop_thread_conn()
                return
            except (sqlite3.Error, OSError):
                self._drop_thread_conn()
                return

    def _compute_db_bytes(self) -> int:
        if not self._db_path:
            return 0
        total = 0
        for p in (self._db_path, f"{self._db_path}-wal", f"{self._db_path}-shm"):
            try:
                if os.path.isfile(p):
                    total += int(os.path.getsize(p))
            except OSError:
                pass
        return total

    def stats(self) -> Dict[str, Any]:
        """Return cache telemetry (`hits`, `misses`, `puts`, `entries`, `db_bytes`)."""
        with self._stats_lock:
            hits = int(self._hits)
            misses = int(self._misses)
            puts = int(self._puts)
        entries = 0
        if self.enabled and (self._schema_ready or os.path.isfile(self._db_path)):
            conn = self._open_connection()
            if conn is not None:
                try:
                    row = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
                    entries = int(row[0]) if row else 0
                except (sqlite3.Error, OSError):
                    entries = 0
        out: Dict[str, Any] = {
            "hits": hits,
            "misses": misses,
            "puts": puts,
            "entries": entries,
            "db_bytes": self._compute_db_bytes() if self._configured else 0,
            "enabled": bool(self.enabled),
        }
        if self._disabled_reason:
            out["disabled_reason"] = self._disabled_reason
        return out

    def prune(self, max_entries: int = DEFAULT_MAX_ENTRIES) -> int:
        """Evict least-recently-accessed entries beyond `max_entries`. Returns count removed."""
        if not self.enabled:
            return 0
        cap = max(0, int(max_entries))
        for attempt in range(_MAX_LOCK_RETRIES):
            conn = self._open_connection()
            if conn is None:
                return 0
            try:
                row = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
                total = int(row[0]) if row else 0
                if total <= cap:
                    return 0
                to_drop = total - cap
                cur = conn.execute(
                    """
                    DELETE FROM cache_entries
                    WHERE rowid IN (
                        SELECT rowid FROM cache_entries
                        ORDER BY last_access ASC, created_at ASC
                        LIMIT ?
                    )
                    """,
                    (to_drop,),
                )
                return max(0, int(cur.rowcount)) if cur.rowcount is not None and cur.rowcount >= 0 else to_drop
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                    time.sleep(0.005 * (attempt + 1))
                    continue
                self._drop_thread_conn()
                return 0
            except (sqlite3.Error, OSError):
                self._drop_thread_conn()
                return 0
        return 0

    def clear(self) -> None:
        """Remove all entries from the persistent cache."""
        if not self.enabled:
            return
        for attempt in range(_MAX_LOCK_RETRIES):
            conn = self._open_connection()
            if conn is None:
                return
            try:
                conn.execute("DELETE FROM cache_entries")
                return
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                    time.sleep(0.005 * (attempt + 1))
                    continue
                self._drop_thread_conn()
                return
            except (sqlite3.Error, OSError):
                self._drop_thread_conn()
                return


def get_default_persistent_cache() -> Optional[PersistentSimCache]:
    """Return the shared `PersistentSimCache` for `HSIM_PERSISTENT_CACHE_DIR`, or `None` if unset."""
    raw_dir = os.environ.get("HSIM_PERSISTENT_CACHE_DIR", "").strip()
    if not raw_dir:
        return None
    norm_dir = os.path.abspath(raw_dir)
    with _DEFAULT_CACHE_LOCK:
        cache = _DEFAULT_CACHE_BY_DIR.get(norm_dir)
        if cache is None:
            cache = PersistentSimCache(cache_dir=norm_dir)
            _DEFAULT_CACHE_BY_DIR[norm_dir] = cache
        return cache
