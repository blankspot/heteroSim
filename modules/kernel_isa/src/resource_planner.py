"""
modules/kernel_isa/src/resource_planner.py — Host CPU/RAM detection & dynamic concurrency sizing.

Dynamically inspects usable host CPU cores (Linux sched_getaffinity, cgroup v1/v2 quotas,
os.cpu_count) and available RAM (/proc/meminfo, cgroup v1/v2 limits, macOS sysctl/vm_stat) to
auto-tune:
  - `threads_per_sim`     : OpenMP threads per single-GPU `heterosim_cpu` process (capped at 8 XCDs)
  - `comm_threads_per_sim`: OpenMP threads per 8-GPU xGMI3 `heterosim_cpu` process (up to 16 of 64 XCDs)
  - `worker_concurrency`  : Max concurrent `heterosim_cpu` subprocesses bounded by both CPU & RAM
  - `op_workers`          : Concurrent graph-op workers inside Layer 4 StepOracle (cycle L2 only)
  - `sweep_workers`       : Concurrent concurrency-sweep workers inside Layer 4 ServingEngine (cycle L2 only)

Why this matters:
  Single-GPU traces (`mi300x-hf`, `mi355x-hf`) parallelize across `nx = 8` XCDs in C++ OpenMP,
  so raising `--threads` past 8 yields no extra speedup. On multi-core / high-RAM workstations
  (16-128 cores, 32-512 GB RAM), running multiple independent kernels/ops/concurrencies in parallel
  (`worker_concurrency` x `threads_per_sim`) delivers 4x-15x wall-clock speedup while staying
  strictly bit-exact and safely bounded in peak RSS on small 4-core/4-GB containers as well.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import re
import subprocess
import sys
from typing import Any, Dict, Optional, Tuple


# Measured peak RSS per heavy single-GPU / 8-GPU `heterosim_cpu` process:
#   - Single-GPU heavy FMoE (304 CTAs, cycle fidelity):           ~0.155 GB -> budget 0.40 GB (~2.6x safety headroom)
#   - 8-GPU standard lockstep (64 XCDs, cycle fidelity):          ~0.974 GB -> budget 1.40 GB (~1.44x safety headroom)
#   - 8-GPU exhaustive lockstep (full-grid decode/prefill):       ~4.5-5.0 GB -> budget 5.50 GB (prefill tok>=512: 6.50 GB)
HEAVY_WORKER_MEM_GB = 0.40
MULTI_GPU_WORKER_MEM_GB = 1.40
MULTI_GPU_EXHAUSTIVE_WORKER_MEM_GB = 5.50
MULTI_GPU_EXHAUSTIVE_PREFILL_MEM_GB = 6.50
SMALL_GRID_CTA_THRESHOLD = 64
SINGLE_GPU_XCD_CAP = 8
MULTI_GPU_XCD_THREAD_CAP = 16
MAX_AUTO_WORKERS = 16


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _detect_cgroup_cpu_limit() -> Optional[int]:
    # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    cg2 = _read_text("/sys/fs/cgroup/cpu.max")
    if cg2:
        parts = cg2.split()
        if len(parts) >= 2 and parts[0] != "max":
            try:
                quota = int(parts[0])
                period = int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, int(quota // period))
            except ValueError:
                pass

    # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    q_s = _read_text("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    p_s = _read_text("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q_s and p_s:
        try:
            quota = int(q_s)
            period = int(p_s)
            if quota > 0 and period > 0:
                return max(1, int(quota // period))
        except ValueError:
            pass
    return None


def _detect_cgroup_mem_gb() -> Tuple[Optional[float], Optional[float]]:
    """Return (cgroup_limit_gb, cgroup_available_gb) if a finite cgroup memory cap is active."""
    gib = float(1024 ** 3)
    sentinel = 1 << 60

    # cgroup v2
    m_max_s = _read_text("/sys/fs/cgroup/memory.max")
    if m_max_s and m_max_s != "max":
        try:
            m_max = int(m_max_s)
            if 0 < m_max < sentinel:
                m_cur_s = _read_text("/sys/fs/cgroup/memory.current")
                m_cur = int(m_cur_s) if (m_cur_s and m_cur_s.isdigit()) else 0
                limit_gb = m_max / gib
                avail_gb = max(0.25, (m_max - m_cur) / gib)
                return limit_gb, avail_gb
        except ValueError:
            pass

    # cgroup v1
    lim_s = _read_text("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if lim_s:
        try:
            lim = int(lim_s)
            if 0 < lim < sentinel:
                use_s = _read_text("/sys/fs/cgroup/memory/memory.usage_in_bytes")
                use = int(use_s) if (use_s and use_s.isdigit()) else 0
                limit_gb = lim / gib
                avail_gb = max(0.25, (lim - use) / gib)
                return limit_gb, avail_gb
        except ValueError:
            pass

    return None, None


def _detect_host_mem_gb() -> Tuple[float, float]:
    """Return (total_gb, available_gb) from OS interfaces."""
    # 1. Linux /proc/meminfo
    meminfo = _read_text("/proc/meminfo")
    if meminfo:
        kv: Dict[str, int] = {}
        for line in meminfo.splitlines():
            m = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s+kB", line)
            if m:
                kv[m.group(1)] = int(m.group(2))
        if "MemTotal" in kv:
            total_gb = kv["MemTotal"] / (1024.0 * 1024.0)
            if "MemAvailable" in kv:
                avail_gb = kv["MemAvailable"] / (1024.0 * 1024.0)
            else:
                free_kb = kv.get("MemFree", 0) + kv.get("Buffers", 0) + kv.get("Cached", 0)
                avail_gb = free_kb / (1024.0 * 1024.0)
            return max(0.5, total_gb), max(0.25, min(total_gb, avail_gb))

    # 2. Windows GlobalMemoryStatusEx (kernel32) — no /proc, no os.sysconf on Windows
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                total_gb = st.ullTotalPhys / float(1024 ** 3)
                avail_gb = st.ullAvailPhys / float(1024 ** 3)
                if total_gb > 0.0:
                    return max(0.5, total_gb), max(0.25, min(total_gb, avail_gb))
        except Exception:
            pass

    # 3. Optional psutil (works on any platform)
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        total_gb = float(vm.total) / float(1024 ** 3)
        avail_gb = float(vm.available) / float(1024 ** 3)
        if total_gb > 0.0:
            return max(0.5, total_gb), max(0.25, min(total_gb, avail_gb))
    except Exception:
        pass

    # 4. macOS sysctl + vm_stat
    if sys.platform == "darwin":
        try:
            out_tot = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            total_bytes = int(out_tot)
            total_gb = total_bytes / float(1024 ** 3)
            avail_gb = total_gb * 0.65
            try:
                vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
                m_ps = re.search(r"page size of (\d+) bytes", vm_out)
                page_sz = int(m_ps.group(1)) if m_ps else 4096
                pages = 0
                for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                    m_p = re.search(rf"{re.escape(key)}:\s+(\d+)\.", vm_out)
                    if m_p:
                        pages += int(m_p.group(1))
                if pages > 0:
                    avail_gb = min(total_gb, (pages * page_sz) / float(1024 ** 3))
            except Exception:
                pass
            return max(0.5, total_gb), max(0.25, avail_gb)
        except Exception:
            pass

    # 5. Generic POSIX sysconf fallback
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            total_gb = (pages * page_sz) / float(1024 ** 3)
            return max(0.5, total_gb), max(0.25, total_gb * 0.65)
    except Exception:
        pass

    # Unknown memory: distinguish from a real 4.0/2.5 GB host (Review M-08).
    return 0.0, 0.0


def detect_host_resources() -> Dict[str, Any]:
    """Detect effective usable CPUs and host/cgroup memory (GB)."""
    detected_cpus = max(1, int(os.cpu_count() or 1))
    cpu_candidates = [detected_cpus]
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                cpu_candidates.append(aff)
        except OSError:
            pass
    cg_cpu = _detect_cgroup_cpu_limit()
    if cg_cpu is not None and cg_cpu > 0:
        cpu_candidates.append(cg_cpu)
    effective_cpus = max(1, min(cpu_candidates))

    host_total_gb, host_avail_gb = _detect_host_mem_gb()
    cg_lim_gb, cg_avail_gb = _detect_cgroup_mem_gb()
    mem_known = host_total_gb > 0.0 and host_avail_gb > 0.0
    if not mem_known and cg_lim_gb is not None and cg_avail_gb is not None:
        host_total_gb, host_avail_gb, mem_known = cg_lim_gb, cg_avail_gb, True
    if mem_known:
        total_mem_gb = min(host_total_gb, cg_lim_gb) if cg_lim_gb is not None else host_total_gb
        avail_mem_gb = min(host_avail_gb, cg_avail_gb) if cg_avail_gb is not None else host_avail_gb
        avail_mem_gb = max(0.25, min(total_mem_gb, avail_mem_gb))
    else:
        total_mem_gb = 0.0
        avail_mem_gb = 0.0

    return {
        "detected_cpus": detected_cpus,
        "effective_cpus": effective_cpus,
        "total_mem_gb": round(total_mem_gb, 2),
        "available_mem_gb": round(avail_mem_gb, 2),
        "mem_known": bool(mem_known),
    }


def _env_int(name: str, default: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
        return v if v > 0 else default
    except ValueError:
        return default


def _env_float(name: str, default: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
        return v if v > 0.0 else default
    except ValueError:
        return default


@dataclass
class ResourcePlan:
    """Computed dynamic execution resource plan for HeteroSim-GPU."""
    detected_cpus: int
    effective_cpus: int
    total_mem_gb: float
    available_mem_gb: float
    mem_budget_gb: float
    worker_concurrency: int
    threads_per_sim: int
    comm_threads_per_sim: int
    op_workers: int
    sweep_workers: int
    parallel_small_l1_l2: bool
    parallel_large_l1_l2: bool
    comm_worker_concurrency: int = 1
    batch_worker_concurrency: int = 1
    lockstep_workers: int = 1
    lockstep_threads: int = 4
    lockstep_solo_threads: int = 4
    lockstep_exhaustive_workers: int = 1
    lockstep_exhaustive_prefill_workers: int = 1
    lockstep_precision: str = "standard"
    fidelity: str = "fast"
    mode: str = "auto"
    mem_known: bool = True

    @property
    def target_total_threads(self) -> int:
        return self.worker_concurrency * self.threads_per_sim

    def summary_str(self) -> str:
        mem_txt = (
            f"{self.available_mem_gb:.1f}/{self.total_mem_gb:.1f} GB RAM, budget {self.mem_budget_gb:.1f} GB"
            if self.mem_known
            else f"mem unknown, conservative budget {self.mem_budget_gb:.1f} GB"
        )
        suffix = "" if self.mem_known else " (mem unknown)"
        return (
            f"{self.worker_concurrency}w×{self.threads_per_sim}t "
            f"(batch {self.batch_worker_concurrency}w×1t, "
            f"lockstep {self.lockstep_workers}w×{self.lockstep_threads}t/solo {self.lockstep_solo_threads}t, "
            f"{self.effective_cpus} CPUs, {mem_txt}){suffix}"
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["target_total_threads"] = self.target_total_threads
        d["summary"] = self.summary_str()
        return d


def plan_simulation_resources(
    threads_override: int = 0,
    workers_override: int = 0,
    mem_budget_gb_override: float = 0.0,
    fidelity: str = "fast",
    *,
    cpus_override: Optional[int] = None,
    avail_mem_gb_override: Optional[float] = None,
    total_mem_gb_override: Optional[float] = None,
    lockstep_precision: str = "standard",
) -> ResourcePlan:
    """
    Compute optimal worker concurrency & OpenMP threads per simulation process from host resources.

    Precedence:
      1. Explicit function arguments (`threads_override`, `workers_override`, `mem_budget_gb_override`)
      2. Environment variables (`HETEROSIM_THREADS`, `HETEROSIM_WORKERS`, `HETEROSIM_MEM_BUDGET_GB`)
      3. Automatic sizing from detected effective CPUs and available RAM.
    """
    host = detect_host_resources()
    mem_known = bool(host.get("mem_known", True))
    if total_mem_gb_override is not None or avail_mem_gb_override is not None:
        mem_known = True
    detected_cpus = int(cpus_override) if cpus_override is not None else int(host["detected_cpus"])
    effective_cpus = max(1, int(cpus_override) if cpus_override is not None else int(host["effective_cpus"]))
    total_mem_gb = float(total_mem_gb_override) if total_mem_gb_override is not None else float(host["total_mem_gb"])
    available_mem_gb = float(avail_mem_gb_override) if avail_mem_gb_override is not None else float(host["available_mem_gb"])
    if total_mem_gb < available_mem_gb:
        total_mem_gb = available_mem_gb

    req_threads = int(threads_override) if int(threads_override or 0) > 0 else _env_int("HETEROSIM_THREADS", 0)
    req_workers = int(workers_override) if int(workers_override or 0) > 0 else _env_int("HETEROSIM_WORKERS", 0)
    req_mem_gb = (
        float(mem_budget_gb_override)
        if float(mem_budget_gb_override or 0.0) > 0.0
        else _env_float("HETEROSIM_MEM_BUDGET_GB", 0.0)
    )

    if req_mem_gb > 0.0:
        mem_budget_gb = max(1.0, req_mem_gb)
    elif not mem_known:
        # Unknown memory must not be mistaken for a measured 2.5 GB host: use conservative budget (Review M-08)
        mem_budget_gb = 1.0
    elif available_mem_gb >= 8.0:
        mem_budget_gb = max(1.0, min(available_mem_gb - 1.5, available_mem_gb * 0.80))
    else:
        headroom_gb = 1.2 if available_mem_gb >= 2.5 else max(0.4, available_mem_gb * 0.30)
        mem_budget_gb = max(1.0, min(available_mem_gb - headroom_gb, available_mem_gb * 0.72))

    max_mem_workers = max(1, int(math.floor(mem_budget_gb / HEAVY_WORKER_MEM_GB)))
    override_active = (req_threads > 0 or req_workers > 0 or req_mem_gb > 0.0)

    if not mem_known and req_threads <= 0 and req_workers <= 0:
        # Conservative default when RAM cannot be probed: 1 worker x min(4, CPUs) threads.
        worker_concurrency = 1
        threads_per_sim = max(1, min(4, effective_cpus))
    elif req_threads > 0 and req_workers > 0:
        threads_per_sim = max(1, min(SINGLE_GPU_XCD_CAP, req_threads))
        worker_concurrency = max(1, min(MAX_AUTO_WORKERS, req_workers))
    elif req_threads > 0:
        threads_per_sim = max(1, min(SINGLE_GPU_XCD_CAP, req_threads))
        cpu_workers = max(1, effective_cpus // threads_per_sim)
        worker_concurrency = max(1, min(MAX_AUTO_WORKERS, cpu_workers, max_mem_workers))
    elif req_workers > 0:
        worker_concurrency = max(1, min(MAX_AUTO_WORKERS, req_workers))
        threads_per_sim = max(1, min(SINGLE_GPU_XCD_CAP, effective_cpus // worker_concurrency))
    else:
        # Automatic balanced sizing calibrated to real `heterosim_cpu` OpenMP scaling:
        # - On small hosts (<= 4 CPUs or < 2 workers RAM budget): 1 worker x up to 4 threads.
        # - On multi-core hosts (> 4 CPUs): single-GPU traces (nx=8 XCDs + serial memory advance)
        #   reach minimum single-op wall-clock latency at 2 OpenMP threads (~18s vs ~20s at 4t),
        #   while packing 2x more concurrent workers delivers 2.6x higher throughput. Upgrade
        #   `threads_per_sim` up to 8 when workers hit either the RAM cap or MAX_AUTO_WORKERS.
        if effective_cpus <= 4 or max_mem_workers <= 1:
            worker_concurrency = 1
            threads_per_sim = max(1, min(SINGLE_GPU_XCD_CAP, effective_cpus))
        else:
            base_threads = 2
            worker_concurrency = max(
                1,
                min(MAX_AUTO_WORKERS, effective_cpus // base_threads, max_mem_workers),
            )
            spare_per_worker = effective_cpus // worker_concurrency
            if spare_per_worker >= SINGLE_GPU_XCD_CAP:
                threads_per_sim = SINGLE_GPU_XCD_CAP
            elif spare_per_worker >= 6:
                threads_per_sim = 6
            elif spare_per_worker >= 4 and worker_concurrency < (effective_cpus // base_threads):
                threads_per_sim = 4
            else:
                threads_per_sim = max(1, min(SINGLE_GPU_XCD_CAP, spare_per_worker))

    # Batch T=1 worker concurrency for parallel pre-warming (highest core efficiency on single-GPU L1)
    if not mem_known and req_workers <= 0:
        batch_worker_concurrency = 1
    elif req_workers > 0:
        batch_worker_concurrency = max(1, min(MAX_AUTO_WORKERS, req_workers))
    elif effective_cpus >= 6:
        batch_worker_concurrency = max(
            worker_concurrency,
            min(MAX_AUTO_WORKERS, max(2, effective_cpus - 2), max_mem_workers),
        )
    else:
        batch_worker_concurrency = worker_concurrency

    # Multi-GPU 8-GPU xGMI3 / lockstep sizing (64 XCDs):
    # - Standard lockstep (~0.97 GB RSS each): budget 1.40 GB/worker, up to 4 concurrent workers.
    # - Exhaustive full-grid lockstep (~4.5-5.0 GB RSS each, prefill tok>=512 even heavier):
    #   budget 5.50 GB/worker (6.50 GB/worker for prefill), serializing to 1 worker on <=15 GiB hosts
    #   so parallel exhaustive workers never trigger swap thrashing or OOM.
    # - Cap per-process threads at 8 on <= 16-core hosts to avoid hybrid P+E+LPE barrier stalls,
    #   and up to 16 on >= 24-core hosts.
    ls_prec_norm = "exhaustive" if str(lockstep_precision or "standard").strip().lower() == "exhaustive" else "standard"
    mgpu_worker_mem_gb = MULTI_GPU_EXHAUSTIVE_WORKER_MEM_GB if ls_prec_norm == "exhaustive" else MULTI_GPU_WORKER_MEM_GB
    max_mgpu_mem_workers = max(1, int(math.floor(mem_budget_gb / mgpu_worker_mem_gb)))
    max_mgpu_exh_mem_workers = max(1, int(math.floor(mem_budget_gb / MULTI_GPU_EXHAUSTIVE_WORKER_MEM_GB)))
    max_mgpu_exh_pf_mem_workers = max(1, int(math.floor(mem_budget_gb / MULTI_GPU_EXHAUSTIVE_PREFILL_MEM_GB)))
    mgpu_thread_cap = MULTI_GPU_XCD_THREAD_CAP if effective_cpus >= 24 else SINGLE_GPU_XCD_CAP
    if not mem_known and req_workers <= 0:
        lockstep_workers = 1
        lockstep_exhaustive_workers = 1
        lockstep_exhaustive_prefill_workers = 1
    elif req_workers > 0:
        lockstep_workers = max(1, min(4, req_workers, max_mgpu_mem_workers))
        lockstep_exhaustive_workers = max(1, min(4, req_workers, max_mgpu_exh_mem_workers))
        lockstep_exhaustive_prefill_workers = max(1, min(2, req_workers, max_mgpu_exh_pf_mem_workers))
    else:
        cpu_ls_cap = max(1, effective_cpus // 4)
        lockstep_workers = max(1, min(4, max_mgpu_mem_workers, cpu_ls_cap))
        lockstep_exhaustive_workers = max(1, min(4, max_mgpu_exh_mem_workers, cpu_ls_cap))
        lockstep_exhaustive_prefill_workers = max(1, min(2, max_mgpu_exh_pf_mem_workers, cpu_ls_cap))

    if req_threads > 0:
        lockstep_threads = max(1, min(MULTI_GPU_XCD_THREAD_CAP, req_threads))
        lockstep_solo_threads = lockstep_threads
        comm_threads_per_sim = lockstep_threads
    else:
        lockstep_threads = max(1, min(mgpu_thread_cap, max(2, effective_cpus // max(1, lockstep_workers))))
        solo_target = (effective_cpus - 2) if effective_cpus >= 6 else effective_cpus
        lockstep_solo_threads = max(lockstep_threads, min(mgpu_thread_cap, max(2, solo_target)))
        per_worker_share = max(1, effective_cpus // max(1, worker_concurrency))
        comm_threads_per_sim = max(
            threads_per_sim,
            min(mgpu_thread_cap, max(per_worker_share, lockstep_threads)),
        )

    op_workers = worker_concurrency
    sweep_workers = max(1, min(8, worker_concurrency))
    comm_worker_concurrency = lockstep_workers
    parallel_small_l1_l2 = (effective_cpus >= 4 and mem_budget_gb >= 1.4)
    parallel_large_l1_l2 = (worker_concurrency >= 2 and mem_budget_gb >= (2.0 * HEAVY_WORKER_MEM_GB))

    return ResourcePlan(
        detected_cpus=detected_cpus,
        effective_cpus=effective_cpus,
        total_mem_gb=round(total_mem_gb, 2),
        available_mem_gb=round(available_mem_gb, 2),
        mem_budget_gb=round(mem_budget_gb, 2),
        worker_concurrency=worker_concurrency,
        threads_per_sim=threads_per_sim,
        comm_threads_per_sim=comm_threads_per_sim,
        op_workers=op_workers,
        sweep_workers=sweep_workers,
        parallel_small_l1_l2=parallel_small_l1_l2,
        parallel_large_l1_l2=parallel_large_l1_l2,
        comm_worker_concurrency=comm_worker_concurrency,
        batch_worker_concurrency=batch_worker_concurrency,
        lockstep_workers=lockstep_workers,
        lockstep_threads=lockstep_threads,
        lockstep_solo_threads=lockstep_solo_threads,
        lockstep_exhaustive_workers=lockstep_exhaustive_workers,
        lockstep_exhaustive_prefill_workers=lockstep_exhaustive_prefill_workers,
        lockstep_precision=ls_prec_norm,
        fidelity=str(fidelity or "fast"),
        mode="override" if override_active else "auto",
        mem_known=bool(mem_known),
    )
