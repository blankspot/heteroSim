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

import copy
import hashlib
import os
import re
import subprocess
import threading
import time
from typing import Dict

from contracts import MicroarchMetrics, TraceJob, validate_mode

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))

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
    key = (os.path.abspath(path), int(st.st_size), int(st.st_mtime_ns))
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
    sig = f"{key[1]}:{h.hexdigest()[:20]}"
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


def find_binary(backend: str = "cpu", explicit_bin: str = "") -> str:
    if explicit_bin and _ensure_executable(explicit_bin):
        return explicit_bin
    name = "heterosim_cpu"
    candidates = [
        os.path.join(MODULE_DIR, name),
        os.path.join(REPO_ROOT, name),
    ]
    for p in candidates:
        if _ensure_executable(p):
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
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False, env=sub_env)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Microarch simulation failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stdout}"
            )
        metrics = parse_microarch_output(proc.stdout, arch=job.arch, mode=job.mode, elapsed_host_s=elapsed)
        if not include_raw_stdout:
            metrics.raw_stdout = ""
        if cache_key is not None:
            self.cache_misses += 1
            with _RESULT_CACHE_LOCK:
                if len(_RESULT_CACHE) >= _RESULT_CACHE_MAX:
                    _RESULT_CACHE.pop(next(iter(_RESULT_CACHE)), None)
                _RESULT_CACHE[cache_key] = copy.deepcopy(metrics)
        return metrics
