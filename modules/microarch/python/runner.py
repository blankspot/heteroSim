"""
modules/microarch/python/runner.py — Python runner for Layer 1 (microarch C++/CUDA engine).

Supports dual execution modes:
  - cycle : strict microarchitectural mechanism simulation (`--fidelity cycle`),
            modeling VGPR 4-bank conflicts, SIMT divergence, FR-FCFS HBM row-buffer conflicts,
            and fine-grained operand collector / scoreboard stalls.
  - fast  : empirical-calibrated fast microarchitectural simulation (`--fidelity fast` +
            `calibration.json`), anchored to Chips&Cheese MI300X & ROCm microbenchmarks.
"""
from __future__ import annotations

import atexit
import copy
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from contracts import MicroarchMetrics, TraceJob, validate_mode

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))

# Default per-operator / lockstep microarch simulation timeout (seconds).
DEFAULT_OPERATOR_SIM_TIMEOUT_S = 7200


class SimulationTimeoutError(RuntimeError):
    """Raised when an L1/L2 operator or Stage 4e lockstep simulation exceeds timeout.

    Callers MUST treat this as fatal and fail fast (no fallback, no negative cache retry).
    """


def resolve_operator_timeout_s(explicit_timeout: int | float | None = None, env_var: str = "HSIM_OP_TIMEOUT_S") -> int:
    """Resolve effective operator simulation timeout in seconds (default 7200s)."""
    env_val = os.environ.get(env_var, "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    if env_var != "HSIM_OP_TIMEOUT_S":
        common_val = os.environ.get("HSIM_OP_TIMEOUT_S", "").strip()
        if common_val.isdigit() and int(common_val) > 0:
            return int(common_val)
    if explicit_timeout is not None and float(explicit_timeout) > 0:
        return int(explicit_timeout)
    return DEFAULT_OPERATOR_SIM_TIMEOUT_S


# P0-4: content-addressed result cache. Threads never change simulated results (verified bit-exact
# across 1/4/8 threads), so `--threads` is normalized in the key; every other token that names an
# existing file contributes a content signature, so different traces/binaries/calibration never alias.
_RESULT_CACHE: Dict[tuple, MicroarchMetrics] = {}
_RESULT_CACHE_LOCK = threading.Lock()
_FILE_SIG_CACHE: Dict[tuple, str] = {}
_RESULT_CACHE_MAX = 2048


def _file_signature(path: str) -> str:
    try:
        st = os.stat(path)
    except OSError:
        return ""
    key = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    with _RESULT_CACHE_LOCK:
        cached = _FILE_SIG_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    sig = f"{key[2]}:{h.hexdigest()[:20]}"
    with _RESULT_CACHE_LOCK:
        _FILE_SIG_CACHE[key] = sig
    return sig


def command_cache_key(cmd) -> tuple:
    """Build a content-addressed key: file args carry their hash, `--threads` is normalized."""
    norm = []
    normalize_next = False
    for tok in cmd:
        if normalize_next:
            norm.append("0")
            normalize_next = False
            continue
        if tok == "--threads":
            norm.append(tok)
            normalize_next = True
            continue
        sig = _file_signature(tok) if os.path.isfile(tok) else ""
        norm.append(tok + ("|" + sig if sig else ""))
    return tuple(norm)


def _ensure_executable(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    if os.access(path, os.X_OK):
        return True
    try:
        os.chmod(path, os.stat(path).st_mode | 0o111)
        return os.access(path, os.X_OK)
    except OSError:
        return False


_STALE_BIN_WARNED: set = set()


def check_binary_freshness(
    bin_path: str,
    *,
    src_paths: Optional[Sequence[str]] = None,
    warn: bool = True,
    tolerance_s: float = 2.0,
) -> Optional[str]:
    """Return a warning message if `bin_path` is older than C++ simulator sources, else None.

    When `warn=True`, logs once per `(bin_path, bin_mtime)` to stderr; if
    `HSIM_STRICT_BINARY_FRESHNESS=1` is set, raises `RuntimeError` to prevent stale runs.
    """
    if not bin_path or not os.path.isfile(bin_path):
        return None
    try:
        bin_mt = os.path.getmtime(bin_path)
    except OSError:
        return None
    sources = (
        list(src_paths)
        if src_paths is not None
        else [
            os.path.join(MODULE_DIR, "src", "hsim_core.h"),
            os.path.join(MODULE_DIR, "src", "main.cpp"),
        ]
    )
    newer_src = ""
    newer_delta = 0.0
    for sp in sources:
        if not sp or not os.path.isfile(sp):
            continue
        try:
            smt = os.path.getmtime(sp)
        except OSError:
            continue
        delta = smt - bin_mt
        if delta > float(tolerance_s) and delta > newer_delta:
            newer_delta = delta
            newer_src = sp
    if not newer_src:
        return None
    msg = (
        f"[heterosim] WARNING: binary {bin_path} is older than C++ source {newer_src} "
        f"(by {newer_delta:.0f}s); rebuild with "
        "'make -C modules/microarch heterosim_cpu && cp modules/microarch/heterosim_cpu ./heterosim_cpu' "
        "to avoid stale microarch results."
    )
    if str(os.environ.get("HSIM_STRICT_BINARY_FRESHNESS", "")).strip().lower() in ("1", "true", "yes"):
        raise RuntimeError(msg)
    if warn:
        wkey = (os.path.abspath(bin_path), int(bin_mt))
        if wkey not in _STALE_BIN_WARNED:
            _STALE_BIN_WARNED.add(wkey)
            print(msg, file=sys.stderr, flush=True)
    return msg


def find_binary(backend: str = "cpu", explicit_bin: str = "") -> str:
    if explicit_bin and _ensure_executable(explicit_bin):
        check_binary_freshness(explicit_bin)
        return explicit_bin
    name = "heterosim_cpu"
    candidates = [
        os.path.join(MODULE_DIR, name),
        os.path.join(REPO_ROOT, name),
    ]
    for p in candidates:
        if _ensure_executable(p):
            check_binary_freshness(p)
            return p
    return candidates[0]


def find_default_cal_file() -> str:
    candidates = [
        os.path.join(MODULE_DIR, "config", "calibration.json"),
        os.path.join(REPO_ROOT, "calibration.json"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return ""


def parse_microarch_output(stdout: str, arch: str, mode: str, elapsed_host_s: float = 0.0) -> MicroarchMetrics:
    def grab_int(pat: str, default: int = 0) -> int:
        m = re.search(pat, stdout)
        return int(m.group(1)) if m else default

    def grab_float(pat: str, default: float = 0.0) -> float:
        m = re.search(pat, stdout)
        return float(m.group(1)) if m else default

    cycles = grab_int(r"sim cycles (\d+)")
    wall_us = grab_float(r"\(([0-9.]+)\s+us\s+@")
    dvfs_freq = grab_float(r"@\s+([0-9.]+)\s+GHz\)")
    host_engine_ms = grab_float(r"\|\s+host\s+([0-9.]+)\s+ms")
    power_w = grab_float(r"([0-9.]+)\s+W\s+est")

    m_ins = re.search(r"insts (\d+) \| CTAs (\d+) \| reqs->data plane (\d+)", stdout)
    insts = int(m_ins.group(1)) if m_ins else 0
    ctas = int(m_ins.group(2)) if m_ins else 0
    reqs = int(m_ins.group(3)) if m_ins else 0
    remote = grab_int(r"\(remote (\d+),")

    m_mem = re.search(
        r"L1 hit (\d+) merge (\d+) miss (\d+) bypass (\d+) \| "
        r"L2 hit (\d+) merge (\d+) wb (\d+) \| IC hit (\d+) \| HBM (\d+)",
        stdout,
    )
    l1_hit = int(m_mem.group(1)) if m_mem else 0
    l1_merge = int(m_mem.group(2)) if m_mem else 0
    l1_miss = int(m_mem.group(3)) if m_mem else 0
    l1_bypass = int(m_mem.group(4)) if m_mem else 0
    l2_hit = int(m_mem.group(5)) if m_mem else 0
    l2_merge = int(m_mem.group(6)) if m_mem else 0
    l2_wb = int(m_mem.group(7)) if m_mem else 0
    ic_hit = int(m_mem.group(8)) if m_mem else 0
    hbm = int(m_mem.group(9)) if m_mem else 0

    utcl1_hit_pct = grab_float(r"UTCL1:\s+hit\s+\d+\s*/\s*miss\s+\d+\s*\(([0-9.]+)%\)")
    utcl2_hit_pct = grab_float(r"UTCL2:\s+hit\s+\d+\s*/\s*miss\s+\d+\s*\(([0-9.]+)%\)")
    sqc_hit_pct = grab_float(r"SQC hit \d+ / miss \d+ \(([0-9.]+)%")
    sl1_hit_pct = grab_float(r"sL1 hit \d+ / miss \d+ \(([0-9.]+)%\)")
    simt_div = grab_int(r"SIMT div (\d+)")

    m_oc = re.search(
        r"\[OperandCollector\]\s+dispatched\s+(\d+)\s+\|\s+rf_rd_bank_conflicts\s+(\d+)\s+\|\s+rf_wb_bank_conflicts\s+(\d+)",
        stdout,
    )
    oc_dispatched = int(m_oc.group(1)) if m_oc else 0
    rf_rd_bank_conflicts = int(m_oc.group(2)) if m_oc else 0
    rf_wb_bank_conflicts = int(m_oc.group(3)) if m_oc else 0

    roofline_m = re.search(r"\[Roofline[^\]]*\]\s*(.+)", stdout)
    roofline = roofline_m.group(1).strip() if roofline_m else ""

    stalls: Dict[str, float] = {}
    stalls_m = re.search(r"\[Stalls[^\]]*\]\s*(.+)", stdout)
    if stalls_m:
        for k, v in re.findall(r"([a-zA-Z0-9_]+)\s+([0-9.]+)%", stalls_m.group(1)):
            stalls[k] = float(v)

    inst_mix: Dict[str, float] = {}
    mix_m = re.search(r"\[Inst Mix\]\s*(.+)", stdout)
    if mix_m:
        for k, v in re.findall(r"\b(MFMA|VALU|SFU|LDS|VMEM|SALU|SMEM|BAR)\s+(\d+)", mix_m.group(1)):
            inst_mix[k] = float(v)

    ipc = round(insts / float(cycles), 4) if cycles > 0 else 0.0

    fabric_telemetry: Dict[str, object] = {}

    m_ft = re.search(
        r"\[FabricTopology\]\s+routes=(\d+)\s+remote reqs=(\d+)\s+\(stalled (\d+)\)\s+\|\s+"
        r"packets=(\d+)\s+tx_bytes=(\d+)\s+\|\s+credit_stall_cycles=(\d+)\s+queue_cycles=(\d+)\s+\|\s+"
        r"ecn_marks=(\d+)\s+cnp=(\d+)\s+pfc_frames=(\d+)\s+pfc_pause_cycles=(\d+)\s+\|\s+"
        r"unrouted=(\d+)\s+\|\s+(?:fabric_extra_lat_cycles|scoreboard_stall_cycles)=(\d+)\s+\|\s+"
        r"fabric_makespan_cycle=(\d+)\s+\(shared clock cycle=(\d+)\)",
        stdout,
    )
    if m_ft:
        _extra_lat = int(m_ft.group(13))
        fabric_telemetry["topology"] = {
            "routes": int(m_ft.group(1)),
            "remote_reqs": int(m_ft.group(2)),
            "stalled_reqs": int(m_ft.group(3)),
            "packets": int(m_ft.group(4)),
            "tx_bytes": int(m_ft.group(5)),
            "credit_stall_cycles": int(m_ft.group(6)),
            "queue_cycles": int(m_ft.group(7)),
            "ecn_marks": int(m_ft.group(8)),
            "cnp_sent": int(m_ft.group(9)),
            "pfc_frames": int(m_ft.group(10)),
            "pfc_pause_cycles": int(m_ft.group(11)),
            "unrouted": int(m_ft.group(12)),
            "fabric_extra_lat_cycles": _extra_lat,
            "scoreboard_stall_cycles": _extra_lat,
            "fabric_makespan_cycle": int(m_ft.group(14)),
            "shared_clock_cycle": int(m_ft.group(15)),
        }
    else:
        m_fb = re.search(
            r"\[FabricFeedback\]\s+remote reqs=(\d+)\s+\(stalled (\d+)\)\s+\|\s+"
            r"packets=(\d+)\s+tx_bytes=(\d+)\s+\|\s+credit_stall_cycles=(\d+)\s+queue_cycles=(\d+)\s+\|\s+"
            r"(?:fabric_extra_lat_cycles|scoreboard_stall_cycles)=(\d+)\s+\|\s+fabric_makespan_cycle=(\d+)\s+\(shared clock cycle=(\d+)\)",
            stdout,
        )
        if m_fb:
            _extra_lat = int(m_fb.group(7))
            fabric_telemetry["feedback"] = {
                "remote_reqs": int(m_fb.group(1)),
                "stalled_reqs": int(m_fb.group(2)),
                "packets": int(m_fb.group(3)),
                "tx_bytes": int(m_fb.group(4)),
                "credit_stall_cycles": int(m_fb.group(5)),
                "queue_cycles": int(m_fb.group(6)),
                "fabric_extra_lat_cycles": _extra_lat,
                "scoreboard_stall_cycles": _extra_lat,
                "fabric_makespan_cycle": int(m_fb.group(8)),
                "shared_clock_cycle": int(m_fb.group(9)),
            }

    m_fa = re.search(
        r"\[FabricAtomic\]\s+if_atomic_reqs=(\d+)\s+serialize_cycles=(\d+)\s+exec_cycles=(\d+)",
        stdout,
    )
    if m_fa:
        fabric_telemetry["fabric_atomic"] = {
            "if_atomic_reqs": int(m_fa.group(1)),
            "serialize_cycles": int(m_fa.group(2)),
            "exec_cycles": int(m_fa.group(3)),
        }

    m_at = re.search(r"\[Atomic\]\s+(.+)", stdout)
    if m_at:
        at_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_at.group(1))}
        if at_kv:
            fabric_telemetry["atomic"] = at_kv

    m_ev = re.search(r"\[Events\]\s+(.+)", stdout)
    if m_ev:
        ev_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_ev.group(1))}
        if ev_kv:
            fabric_telemetry["events"] = ev_kv

    m_sd = re.search(r"\[SDMA\]\s+(.+)", stdout)
    if m_sd:
        sd_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_sd.group(1))}
        if sd_kv:
            fabric_telemetry["sdma"] = sd_kv

    m_dm = re.search(r"\[Domains\]\s+(.+)", stdout)
    if m_dm:
        dm_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_dm.group(1))}
        if dm_kv:
            fabric_telemetry["domains"] = dm_kv

    m_hd = re.search(r"\[Header\]\s+(.+)", stdout)
    if m_hd:
        hd_kv: Dict[str, object] = {}
        for k, v in re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)", m_hd.group(1)):
            if k == "arch" or k == "name":
                hd_kv[k] = v
            elif k == "k_tile_scale":
                try:
                    hd_kv[k] = float(v)
                except ValueError:
                    hd_kv[k] = v
            else:
                try:
                    hd_kv[k] = int(v)
                except ValueError:
                    hd_kv[k] = v
        if hd_kv:
            fabric_telemetry["header"] = hd_kv

    m_pt = re.search(r"\[Pattern\]\s+(.+)", stdout)
    if m_pt:
        pt_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_pt.group(1))}
        if pt_kv:
            fabric_telemetry["pattern"] = pt_kv

    m_fn = re.search(r"\[Fence\]\s+(.+)", stdout)
    if m_fn:
        fn_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_fn.group(1))}
        if fn_kv:
            fabric_telemetry["fence"] = fn_kv

    m_ps = re.search(r"\[Persistent\]\s+(.+)", stdout)
    if m_ps:
        ps_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_ps.group(1))}
        if ps_kv:
            fabric_telemetry["persistent"] = ps_kv

    m_qos = re.search(r"\[FabricQoS\]\s+(.+)", stdout)
    if m_qos:
        qos_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_qos.group(1))}
        if qos_kv:
            fabric_telemetry["qos"] = qos_kv

    m_ss = re.search(r"\[SDMAStages\]\s+(.+)", stdout)
    if m_ss:
        ss_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_ss.group(1))}
        if ss_kv:
            fabric_telemetry["sdma_stages"] = ss_kv

    m_nu = re.search(r"\[NunaStats\]\s+(.+)", stdout)
    if m_nu:
        nu_kv = {k: int(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)=(\d+)", m_nu.group(1))}
        if nu_kv:
            fabric_telemetry["nuna"] = nu_kv

    m_rl = re.search(
        r"\[RemoteLatency\]\s+count=(\d+)\s+min=(\d+)\s+p50=(\d+)\s+p99=(\d+)\s+max=(\d+)\s+dispersion=([0-9.]+)",
        stdout,
    )
    if m_rl:
        fabric_telemetry["remote_latency"] = {
            "count": int(m_rl.group(1)),
            "min": int(m_rl.group(2)),
            "p50": int(m_rl.group(3)),
            "p99": int(m_rl.group(4)),
            "max": int(m_rl.group(5)),
            "dispersion": float(m_rl.group(6)),
        }

    links = []
    for m_lk in re.finditer(
        r"\[FabricLink\]\s+(\S+)\s+kind=(\S+)\s+bw=([0-9.]+)GB/s\s+lat=([0-9.]+)us\s+"
        r"credit=(-?\d+)\s+mtu=(\d+)\s+\|\s+tx_bytes=(\d+)\s+pkts=(\d+)\s+"
        r"queue_cycles=(\d+)\s+max_queue=(\d+)\s+credit_stall=(\d+)\s+ecn=(\d+)\s+"
        r"pfc_frames=(\d+)\s+pfc_pause=(\d+)",
        stdout,
    ):
        links.append({
            "id": m_lk.group(1),
            "kind": m_lk.group(2),
            "bw_gbps": float(m_lk.group(3)),
            "latency_us": float(m_lk.group(4)),
            "credit_bytes": int(m_lk.group(5)),
            "mtu_bytes": int(m_lk.group(6)),
            "tx_bytes": int(m_lk.group(7)),
            "packets": int(m_lk.group(8)),
            "queue_cycles": int(m_lk.group(9)),
            "max_queue_cycles": int(m_lk.group(10)),
            "credit_stall_cycles": int(m_lk.group(11)),
            "ecn_marks": int(m_lk.group(12)),
            "pfc_frames": int(m_lk.group(13)),
            "pfc_pause_cycles": int(m_lk.group(14)),
        })
    if links:
        fabric_telemetry["links"] = links

    return MicroarchMetrics(
        arch=arch,
        mode=mode,
        cycles=cycles,
        wall_us=wall_us,
        insts=insts,
        ctas=ctas,
        reqs=reqs,
        ipc=ipc,
        l1_hit=l1_hit,
        l1_merge=l1_merge,
        l1_miss=l1_miss,
        l1_bypass=l1_bypass,
        l2_hit=l2_hit,
        l2_merge=l2_merge,
        l2_wb=l2_wb,
        ic_hit=ic_hit,
        hbm=hbm,
        remote=remote,
        utcl1_hit_pct=utcl1_hit_pct,
        utcl2_hit_pct=utcl2_hit_pct,
        sqc_hit_pct=sqc_hit_pct,
        sl1_hit_pct=sl1_hit_pct,
        simt_div=simt_div,
        oc_dispatched=oc_dispatched,
        rf_rd_bank_conflicts=rf_rd_bank_conflicts,
        rf_wb_bank_conflicts=rf_wb_bank_conflicts,
        dvfs_freq_ghz=dvfs_freq,
        power_w=power_w,
        roofline=roofline,
        stalls=stalls,
        inst_mix=inst_mix,
        raw_stdout=stdout,
        host_engine_ms=host_engine_ms,
        elapsed_host_s=round(elapsed_host_s, 4),
        fabric_telemetry=fabric_telemetry,
    )


_RELEVANT_ENV_PREFIXES = ("HSIM_", "OMP_", "OPENMP_", "GOMP_")
_SERVER_POOL_MAX_PER_KEY = 16
_SERVER_POOL_MAX_TOTAL = 20


def _binary_stat_sig(bin_path: str) -> Optional[Tuple[str, int, int, int, int]]:
    try:
        real = os.path.realpath(bin_path)
        st = os.stat(real)
        return (real, int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def _relevant_env_key(env: Optional[Dict[str, str]]) -> Tuple[frozenset, frozenset]:
    env_dict = os.environ if env is None else env
    rel = frozenset(
        (k, v) for k, v in env_dict.items()
        if k.startswith(_RELEVANT_ENV_PREFIXES)
    )
    if env is None:
        extra = frozenset()
    else:
        extra = frozenset(
            (k, v) for k, v in env.items()
            if not k.startswith(_RELEVANT_ENV_PREFIXES) and os.environ.get(k) != v
        )
    return (rel, extra)


class _ServerWorker:
    __slots__ = ("bin_path", "key", "proc", "_buf", "requests")

    def __init__(self, bin_path: str, key: tuple, env: Optional[Dict[str, str]], cwd_abs: str):
        self.bin_path = bin_path
        self.key = key
        self._buf = bytearray()
        self.requests = 0
        self.proc = subprocess.Popen(
            [bin_path, "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=cwd_abs,
            env=env,
            bufsize=0,
        )

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def _send_and_recv(self, payload_obj: dict, timeout: Optional[float], timeout_cmd: List[str]) -> dict:
        if self.proc.stdin is None or self.proc.stdout is None:
            raise BrokenPipeError("server pipes closed")
        payload = (json.dumps(payload_obj) + "\n").encode("utf-8")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                raw_line = bytes(self._buf[:nl])
                del self._buf[:nl + 1]
                break
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise subprocess.TimeoutExpired(cmd=timeout_cmd, timeout=timeout)
                rlist, _, _ = select.select([fd], [], [], rem)
                if not rlist:
                    raise subprocess.TimeoutExpired(cmd=timeout_cmd, timeout=timeout)
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError("server stdout EOF")
            self._buf.extend(chunk)

        if not raw_line:
            raise ValueError("empty server response line")
        resp = json.loads(raw_line.decode("utf-8"))
        if not isinstance(resp, dict):
            raise ValueError(f"invalid server response: {resp!r}")
        return resp

    def request(self, argv: List[str], timeout: Optional[float] = None) -> dict:
        arg_list = [str(a) for a in argv]
        resp = self._send_and_recv({"argv": arg_list}, timeout=timeout, timeout_cmd=[self.bin_path] + arg_list)
        if "rc" not in resp:
            raise ValueError(f"invalid server response: {resp!r}")
        self.requests += 1
        return resp

    def request_batch(self, argvs: List[List[str]], timeout: Optional[float] = None) -> List[dict]:
        items = [{"argv": [str(a) for a in argv]} for argv in argvs]
        resp = self._send_and_recv({"batch": items}, timeout=timeout, timeout_cmd=[self.bin_path, "<batch>"])
        results = resp.get("results")
        if not isinstance(results, list) or len(results) != len(argvs):
            raise ValueError(f"invalid batch server response: {resp!r}")
        for r in results:
            if not isinstance(r, dict) or "rc" not in r:
                raise ValueError(f"invalid batch slot response: {r!r}")
            out = r.get("stdout", "")
            err = r.get("stderr", "")
            if not isinstance(out, str) or not isinstance(err, str):
                raise ValueError("server stdout/stderr must be strings")
        self.requests += len(argvs)
        return results

    def close(self, graceful: bool = True) -> None:
        stdin = self.proc.stdin
        stdout = self.proc.stdout
        if graceful and stdin is not None and self.proc.poll() is None:
            try:
                stdin.write(b'{"cmd":"quit"}\n')
                stdin.flush()
            except OSError:
                pass
        if stdin is not None:
            try:
                stdin.close()
            except OSError:
                pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=1.0 if graceful else 0.1)
            except subprocess.TimeoutExpired:
                try:
                    self.proc.terminate()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
                    try:
                        self.proc.wait(timeout=0.5)
                    except OSError:
                        pass
        if stdout is not None:
            try:
                stdout.close()
            except OSError:
                pass


class MicroarchServerPool:
    """Thread-safe bounded pool of persistent `heterosim_cpu --server` daemons."""

    def __init__(
        self,
        max_per_key: int = _SERVER_POOL_MAX_PER_KEY,
        max_total: int = _SERVER_POOL_MAX_TOTAL,
    ):
        self.max_per_key = max(1, int(max_per_key))
        self.max_total = max(self.max_per_key, int(max_total))
        self._lock = threading.Lock()
        self._idle: Dict[tuple, List[_ServerWorker]] = {}
        self._active_per_key: Dict[tuple, int] = {}
        self._total_live = 0
        self._shutdown = False
        self._owner_pid = os.getpid()

    def _check_pid_locked(self) -> None:
        pid = os.getpid()
        if pid != self._owner_pid:
            # Post-fork child must not close parent's server workers.
            self._idle.clear()
            self._active_per_key.clear()
            self._total_live = 0
            self._shutdown = False
            self._owner_pid = pid

    def _make_key(self, bin_path: str, cwd_abs: str, env: Optional[Dict[str, str]]) -> Optional[tuple]:
        bsig = _binary_stat_sig(bin_path)
        if bsig is None:
            return None
        return (bsig, cwd_abs, _relevant_env_key(env))

    def _acquire(self, bin_path: str, key: tuple, cwd_abs: str, env: Optional[Dict[str, str]]) -> Optional[_ServerWorker]:
        to_close: List[_ServerWorker] = []
        need_spawn = False
        with self._lock:
            self._check_pid_locked()
            if self._shutdown:
                return None
            bucket = self._idle.get(key)
            while bucket:
                w = bucket.pop()
                if w.is_alive():
                    self._active_per_key[key] = self._active_per_key.get(key, 0) + 1
                    return w
                self._total_live -= 1
                to_close.append(w)

            active = self._active_per_key.get(key, 0)
            if active >= self.max_per_key:
                need_spawn = False
            else:
                while self._total_live >= self.max_total:
                    evicted = False
                    for other_key, other_bucket in list(self._idle.items()):
                        if other_bucket:
                            victim = other_bucket.pop(0)
                            if not other_bucket:
                                del self._idle[other_key]
                            self._total_live -= 1
                            to_close.append(victim)
                            evicted = True
                            break
                    if not evicted:
                        break
                if self._total_live < self.max_total:
                    self._active_per_key[key] = active + 1
                    self._total_live += 1
                    need_spawn = True

        for w in to_close:
            w.close(graceful=False)

        if not need_spawn:
            return None

        spawn_env = None if env is None else dict(env)
        try:
            return _ServerWorker(bin_path, key, spawn_env, cwd_abs)
        except OSError:
            with self._lock:
                self._active_per_key[key] = max(0, self._active_per_key.get(key, 1) - 1)
                self._total_live = max(0, self._total_live - 1)
            return None

    def _release(self, worker: _ServerWorker, healthy: bool) -> None:
        close_now = False
        with self._lock:
            self._check_pid_locked()
            key = worker.key
            self._active_per_key[key] = max(0, self._active_per_key.get(key, 1) - 1)
            if self._active_per_key[key] == 0:
                self._active_per_key.pop(key, None)
            if (not healthy) or self._shutdown or (not worker.is_alive()):
                self._total_live = max(0, self._total_live - 1)
                close_now = True
            else:
                self._idle.setdefault(key, []).append(worker)
        if close_now:
            worker.close(graceful=healthy)

    @staticmethod
    def _run_subprocess_streaming(
        cmd_list: List[str],
        *,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout: Optional[float] = None,
        stderr_line_cb: Callable[[str], None],
    ) -> subprocess.CompletedProcess:
        proc = subprocess.Popen(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=cwd,
            bufsize=1,
        )
        stdout_chunks: List[str] = []
        stderr_chunks: List[str] = []

        def _drain_stdout() -> None:
            if proc.stdout is None:
                return
            try:
                data = proc.stdout.read()
                if data:
                    stdout_chunks.append(data)
            except Exception:
                pass

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                for line in proc.stderr:
                    stderr_chunks.append(line)
                    try:
                        stderr_line_cb(line)
                    except Exception:
                        pass
            except Exception:
                pass

        t_out = threading.Thread(target=_drain_stdout, daemon=True)
        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_out.start()
        t_err.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            t_out.join(timeout=2)
            t_err.join(timeout=2)
            raise subprocess.TimeoutExpired(
                cmd_list,
                timeout if timeout is not None else 0,
                output="".join(stdout_chunks),
                stderr="".join(stderr_chunks),
            )
        t_out.join()
        t_err.join()
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        return subprocess.CompletedProcess(
            args=cmd_list,
            returncode=rc,
            stdout="".join(stdout_chunks),
            stderr="".join(stderr_chunks),
        )

    def run_cmd(
        self,
        cmd: List[str],
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        stderr_line_cb: Optional[Callable[[str], None]] = None,
    ) -> subprocess.CompletedProcess:
        cmd_list = [str(c) for c in cmd]
        if not cmd_list:
            raise ValueError("cmd must be non-empty")
        if stderr_line_cb is not None:
            # Bypass persistent `--server` pool (which buffers stderr until completion)
            # so lockstep per-kernel stderr progress streams live and heavy workers exit cleanly.
            return self._run_subprocess_streaming(
                cmd_list,
                env=env,
                cwd=cwd,
                timeout=timeout,
                stderr_line_cb=stderr_line_cb,
            )
        env_check = os.environ if env is None else env
        disable_server = (
            os.environ.get("HSIM_DISABLE_SERVER") == "1"
            or env_check.get("HSIM_DISABLE_SERVER") == "1"
            or "--server" in cmd_list[1:]
        )
        cwd_abs = os.path.abspath(cwd) if cwd else os.getcwd()
        key = None if disable_server else self._make_key(cmd_list[0], cwd_abs, env)
        if key is None:
            return subprocess.run(
                cmd_list,
                capture_output=True,
                text=True,
                env=env,
                cwd=cwd,
                timeout=timeout,
                check=False,
            )

        worker = self._acquire(cmd_list[0], key, cwd_abs, env)
        if worker is None:
            return subprocess.run(
                cmd_list,
                capture_output=True,
                text=True,
                env=env,
                cwd=cwd,
                timeout=timeout,
                check=False,
            )

        healthy = False
        try:
            resp = worker.request(cmd_list[1:], timeout=timeout)
            rc = int(resp["rc"])
            out = resp.get("stdout", "")
            err = resp.get("stderr", "")
            if not isinstance(out, str) or not isinstance(err, str):
                raise ValueError("server stdout/stderr must be strings")
            healthy = True
            return subprocess.CompletedProcess(args=cmd_list, returncode=rc, stdout=out, stderr=err)
        except subprocess.TimeoutExpired:
            self._release(worker, healthy=False)
            raise
        except (BrokenPipeError, EOFError, OSError, ValueError, TypeError, json.JSONDecodeError):
            self._release(worker, healthy=False)
            return subprocess.run(
                cmd_list,
                capture_output=True,
                text=True,
                env=env,
                cwd=cwd,
                timeout=timeout,
                check=False,
            )
        finally:
            if healthy:
                self._release(worker, healthy=True)

    def _fallback_single(
        self,
        cmd_list: List[str],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> subprocess.CompletedProcess:
        if self is _SERVER_POOL:
            return run_microarch_cmd(cmd_list, env=env, timeout=timeout, cwd=cwd)
        return self.run_cmd(cmd_list, env=env, timeout=timeout, cwd=cwd)

    def run_batch(
        self,
        cmds: List[List[str]],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> List[subprocess.CompletedProcess]:
        cmd_lists = [[str(c) for c in cmd] for cmd in cmds]
        if not cmd_lists:
            return []
        for cmd_list in cmd_lists:
            if not cmd_list:
                raise ValueError("each cmd in cmds must be non-empty")

        env_check = os.environ if env is None else env
        disable_server = (
            os.environ.get("HSIM_DISABLE_SERVER") == "1"
            or env_check.get("HSIM_DISABLE_SERVER") == "1"
            or any("--server" in c[1:] for c in cmd_lists)
        )
        if disable_server:
            return [self._fallback_single(c, env=env, cwd=cwd, timeout=timeout) for c in cmd_lists]

        if len(cmd_lists) == 1:
            return [self.run_cmd(cmd_lists[0], env=env, timeout=timeout, cwd=cwd)]

        cwd_abs = os.path.abspath(cwd) if cwd else os.getcwd()
        first_key = self._make_key(cmd_lists[0][0], cwd_abs, env)
        if first_key is None:
            return [self._fallback_single(c, env=env, cwd=cwd, timeout=timeout) for c in cmd_lists]
        for cmd_list in cmd_lists[1:]:
            if self._make_key(cmd_list[0], cwd_abs, env) != first_key:
                return [self._fallback_single(c, env=env, cwd=cwd, timeout=timeout) for c in cmd_lists]

        worker = self._acquire(cmd_lists[0][0], first_key, cwd_abs, env)
        if worker is None:
            return [self._fallback_single(c, env=env, cwd=cwd, timeout=timeout) for c in cmd_lists]

        healthy = False
        try:
            results = worker.request_batch([c[1:] for c in cmd_lists], timeout=timeout)
            healthy = True
            return [
                subprocess.CompletedProcess(
                    args=cmd_lists[i],
                    returncode=int(r["rc"]),
                    stdout=r.get("stdout", ""),
                    stderr=r.get("stderr", ""),
                )
                for i, r in enumerate(results)
            ]
        except subprocess.TimeoutExpired:
            self._release(worker, healthy=False)
            raise
        except (BrokenPipeError, EOFError, OSError, ValueError, TypeError, json.JSONDecodeError):
            self._release(worker, healthy=False)
            return [self._fallback_single(c, env=env, cwd=cwd, timeout=timeout) for c in cmd_lists]
        finally:
            if healthy:
                self._release(worker, healthy=True)

    def shutdown(self) -> None:
        workers: List[_ServerWorker] = []
        with self._lock:
            self._check_pid_locked()
            self._shutdown = True
            for bucket in self._idle.values():
                workers.extend(bucket)
            self._idle.clear()
            self._total_live = max(0, self._total_live - len(workers))
        for w in workers:
            w.close(graceful=True)

    def evict_idle(self) -> int:
        """Close all currently idle `--server` daemons while keeping pool reusable."""
        to_close: List[_ServerWorker] = []
        with self._lock:
            self._check_pid_locked()
            for bucket in self._idle.values():
                to_close.extend(bucket)
            self._idle.clear()
            self._total_live = max(0, self._total_live - len(to_close))
        for w in to_close:
            w.close(graceful=True)
        return len(to_close)

    def reset_for_reuse(self) -> None:
        """Shut down all idle workers and allow subsequent server requests."""
        self.shutdown()
        with self._lock:
            self._shutdown = False


_SERVER_POOL = MicroarchServerPool()


def shutdown_server_pool() -> None:
    _SERVER_POOL.shutdown()


def evict_idle_server_workers() -> int:
    """Close idle `--server` workers before long non-server phases (e.g. 8-GPU lockstep)."""
    return _SERVER_POOL.evict_idle()


def run_microarch_cmd(
    cmd,
    env: Optional[Dict[str, str]] = None,
    timeout: Optional[float] = None,
    cwd: Optional[str] = None,
    stderr_line_cb: Optional[Callable[[str], None]] = None,
) -> subprocess.CompletedProcess:
    """Execute a `heterosim_cpu` command via persistent `--server` pool, with cold/streaming fallback."""
    return _SERVER_POOL.run_cmd(cmd, env=env, timeout=timeout, cwd=cwd, stderr_line_cb=stderr_line_cb)


def run_microarch_batch(
    cmds,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    timeout: Optional[float] = None,
) -> List[subprocess.CompletedProcess]:
    """Execute multiple `heterosim_cpu` commands in one batch RPC when sharing a pool key."""
    return _SERVER_POOL.run_batch(cmds, env=env, cwd=cwd, timeout=timeout)


atexit.register(shutdown_server_pool)


class MicroarchRunner:
    """Executes TraceJob requests against the C++/CUDA HeteroSim-GPU microarchitecture binary."""

    def __init__(
        self,
        bin_path: str = "",
        backend: str = "cpu",
        threads: int = 4,
        cal_file: str = "",
        no_cal: bool = False,
    ):
        self.backend = backend
        self._explicit_bin = bin_path
        self.bin_path = find_binary(backend=backend, explicit_bin=bin_path)
        self.threads = int(threads)
        self._explicit_cal_file = cal_file
        self.cal_file = cal_file or find_default_cal_file()
        self.no_cal = bool(no_cal)
        self.cache_hits = 0
        self.cache_misses = 0

    def build_command(self, job: TraceJob) -> list:
        mode = validate_mode(job.mode, "microarch")
        backend = job.backend or self.backend
        threads = job.threads or self.threads
        bin_path = find_binary(backend=backend, explicit_bin=self._explicit_bin)
        if not os.path.exists(bin_path):
            raise FileNotFoundError(
                f"Microarch binary not found at {bin_path}. Build it with: make -C modules/microarch heterosim_cpu"
            )

        cmd = [
            bin_path,
            "--backend", backend,
            "--arch", job.arch,
            "--threads", str(threads),
            "--fidelity", mode,
        ]
        if job.htr_path:
            cmd += ["--trace", job.htr_path]
        elif job.workload:
            cmd += ["--workload", job.workload]

        use_no_cal = self.no_cal if job.no_cal is None else bool(job.no_cal)
        is_calibrated_preset = str(job.arch).strip().lower().endswith(("-hf", "-8g"))
        explicit_cal = job.cal_file or self._explicit_cal_file
        cal_file = explicit_cal or (self.cal_file if is_calibrated_preset else "")
        if use_no_cal:
            cmd.append("--no-cal")
        elif cal_file and os.path.exists(cal_file):
            cmd += ["--cal-file", cal_file]

        if job.extra_args:
            # Strip any --fidelity flag from passthrough args so TraceJob.mode stays authoritative
            i = 0
            while i < len(job.extra_args):
                tok = job.extra_args[i]
                if tok == "--fidelity":
                    i += 2
                    continue
                if tok.startswith("--fidelity="):
                    i += 1
                    continue
                cmd.append(tok)
                i += 1
        return cmd

    def run(self, job: TraceJob, include_raw_stdout: bool = False) -> MicroarchMetrics:
        cmd = self.build_command(job)
        # P0-4: reuse an identical (binary, trace, args) result instead of re-spawning the engine.
        # Raw-stdout callers bypass the cache because the text blob is large and only used for inspection.
        cache_key = None
        if not include_raw_stdout:
            cache_key = command_cache_key(cmd)
            with _RESULT_CACHE_LOCK:
                cached = _RESULT_CACHE.get(cache_key)
            if cached is not None:
                self.cache_hits += 1
                return copy.deepcopy(cached)
        t0 = time.perf_counter()
        sub_env = os.environ.copy()
        sub_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        proc = run_microarch_cmd(cmd, env=sub_env)
        elapsed = time.perf_counter() - t0
        combined_out = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "") if proc.stdout else (proc.stderr or "")
        if proc.returncode != 0:
            raise RuntimeError(
                f"Microarch simulation failed (rc={proc.returncode}): {' '.join(cmd)}\n{combined_out}"
            )
        metrics = parse_microarch_output(combined_out, arch=job.arch, mode=job.mode, elapsed_host_s=elapsed)
        if not include_raw_stdout:
            metrics.raw_stdout = ""
        if cache_key is not None:
            self.cache_misses += 1
            with _RESULT_CACHE_LOCK:
                if len(_RESULT_CACHE) >= _RESULT_CACHE_MAX:
                    _RESULT_CACHE.pop(next(iter(_RESULT_CACHE)), None)
                _RESULT_CACHE[cache_key] = copy.deepcopy(metrics)
        return metrics
