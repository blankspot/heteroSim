"""
modules/kernel_isa/src/cycle_oracle.py — Layer 2 `cycle` mode OperatorOracle (`KernelSimCache`).

Mechanism-strict operator & collective communication cost model:
  - Extracts real AMDGPU `.co` binaries via `isa_extractor.py --cfg --primary-loop-only`
  - Uses exact two-point finite difference (L1=2, L2=4) + wave quantization
  - Executes generated `.htr` traces on Layer 1 (`modules/microarch`) in the configured
    microarch mode (`cycle` or `fast`)
  - Synthesizes faithful 8-GPU xGMI3 traces for AllReduce, All-to-All, and barrier sync.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import atexit
import hashlib
import shutil
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

from .gpu_registry import (
    GPU_SHIFT,
    LINE_BYTES,
    MODULE_DIR,
    REPO_ROOT,
    default_co_dir,
    resolve_co_path,
)
from .io_oracle_mixin import L2IoCoSimMixin
from .persistent_cache import build_oracle_key_parts, file_content_sig
from .resource_planner import plan_simulation_resources
from .op_catalog import estimate_operator_work, get_backend_traits, infer_role, normalize_arch, normalize_backend, resolve_operator_backend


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


def _default_microarch_bin(repo_root: str, backend: str = "cpu") -> str:
    name = "heterosim_cpu"
    cands = [
        os.path.join(repo_root, "modules", "microarch", name),
        os.path.join(repo_root, name),
    ]
    for p in cands:
        if _ensure_executable(p):
            return p
    return cands[0]


_TOPOLOGY_ARCHES = ("mi300x", "mi325x", "mi350x", "mi355x")


def _topology_arch(arch: str) -> str:
    """Map a microarch preset (`mi355x-8g`, `mi300x-hf`, ...) onto a `SystemTopology` arch key."""
    a = str(arch or "").strip().lower()
    for suf in ("-hf", "-8g"):
        if a.endswith(suf):
            a = a[: -len(suf)]
            break
    return a if a in _TOPOLOGY_ARCHES else ""


def _preset_gpus(arch: str) -> int:
    """Number of simulated GPUs of a microarch preset (mirrors `hsim_arch.h::apply_arch`)."""
    a = str(arch or "").strip().lower()
    if a.endswith("-hf"):
        return 1
    return 8


def _bucket_moe_grid_x(gx: int) -> int:
    """Bucket `moe-decode` `grid_x` values onto powers of 2 above 16.

    Empirical MI300X cycle measurements on `fmoe_bf16_blockscaleFp8_g1u1` show x=48 vs x=64
    differ by only 0.02% (241.99 vs 241.94 us), while exact wave quantization already captures
    total work scaling cleanly.
    """
    v = max(1, int(gx))
    if v <= 8:
        return v
    if v <= 16:
        return 12 if v <= 13 else 16
    p = 16
    while p * 2 < v:
        p *= 2
    return p if (v - p) < (p * 2 - v) else (p * 2)


def _quantize_tail_ctas(tail_ctas: int, cap: int) -> int:
    """Quantize non-full-wave `tail_ctas` onto clean occupancy tiers to prevent single-op cache explosion.

    Empirical MI300X cycle measurements on `fmoe` show `ctas=16..272` span only 213.9..227.8 us
    (<2% between adjacent occupancy tiers). Keeping `1..16` exact preserves small decode GEMMs,
    while snapping >16 onto `(16, 48, 96, 160, 240, cap)` collapses ~85% of redundant misses.
    """
    t = max(1, min(int(cap), int(tail_ctas)))
    if t <= 16 or t >= cap:
        return t
    tiers = [c for c in (16, 48, 96, 160, 240) if c < cap] + [int(cap)]
    return min(tiers, key=lambda c: (abs(c - t), c))


def _bucket_gemm_grid_y(gy: int) -> int:
    """Bucket `gemm-2d` `grid_y` onto coarse tiers (empirical MI300X spread y=17..256 is <1.7%)."""
    v = max(1, int(gy))
    if v <= 4:
        return v
    if v <= 16:
        return 16
    if v <= 96:
        return 64
    return 256


def _snap_ladder_le(val: int, ladder) -> int:
    v = max(1, int(val))
    best = ladder[0]
    for c in ladder:
        if c <= v:
            best = c
        else:
            break
    return best


def _snap_ladder_nearest(val: int, ladder, cap: int) -> int:
    v = max(1, min(int(cap), int(val)))
    cands = [c for c in ladder if c <= cap]
    if not cands or cands[-1] != cap:
        cands.append(int(cap))
    return min(cands, key=lambda c: (abs(c - v), c))


def _normalize_gdim_key(sharing_mode: str, grid_dim) -> str:
    """Keep only grid_dim axes that physically affect memory addresses under `sharing_mode`."""
    if not grid_dim:
        return ""
    gx = int(grid_dim[0]) if len(grid_dim) > 0 else 0
    gy = max(1, int(grid_dim[1])) if len(grid_dim) > 1 else 1
    gz = max(1, int(grid_dim[2])) if len(grid_dim) > 2 else 1
    if sharing_mode == "private":
        return ""
    if sharing_mode == "gemm-2d":
        return f"y={_bucket_gemm_grid_y(gy)}"
    if sharing_mode == "moe-decode":
        return f"x={_bucket_moe_grid_x(gx)}"
    if sharing_mode == "mla-stage1":
        return f"y={gy},z={gz}"
    return f"{gx},{gy},{gz}"


class KernelSimCache(L2IoCoSimMixin):
    """Layer 2 cycle-mode OperatorOracle backed by real `.co` ISA extraction + Layer 1 microarch."""

    oracle_mode = "cycle"

    def __init__(
        self,
        repo_root: str = "",
        bin_path: str = "",
        backend: str = "cpu",
        threads: int = 0,
        workers: int = 0,
        mem_budget_gb: float = 0.0,
        tmp_dir: str | None = None,
        fidelity: str = "fast",
        cache_json: str = "",
        cal_file: str = "",
        no_cal: bool = False,
        all_loops: bool = False,
        strict_monotonic: bool = False,
        unrolled_iters_override=None,
        fabric_topology: bool = False,
        io_mode: str = "scalar",
        io_algo: str = "auto",
        enable_cosim: bool = False,
        system_topology=None,
        arch_override_json: str = "",
        addrstream_path: str = "",
        strict_layer_trace: bool = False,
        lockstep_layer: bool = False,
        lockstep_gpus: int = 0,
        lockstep_scope: str = "decode",
        lockstep_layers: str = "representative",
        lockstep_addr_trace: str = "",
        lockstep_full_grid: bool = False,
        lockstep_precision: str = "",
        lockstep_megamoe_fused: str = "auto",
        lockstep_out_dir: str = "",
        lockstep_model_spec=None,
        lockstep_comm_policy=None,
        lockstep_comm_hints=None,
        kernel_lock=None,
        persistent_cache=None,
    ):
        self.strict_layer_trace = bool(strict_layer_trace)
        self._init_io_cosim(
            io_mode=io_mode,
            io_algo=io_algo,
            enable_cosim=enable_cosim,
            fabric_topology=fabric_topology,
            system_topology=system_topology,
            arch_override_json=arch_override_json,
            addrstream_path=addrstream_path,
            strict_layer_trace=self.strict_layer_trace,
            lockstep_layer=bool(lockstep_layer),
            lockstep_gpus=int(lockstep_gpus or 0),
            lockstep_scope=str(lockstep_scope or "decode"),
            lockstep_layers=str(lockstep_layers or "representative"),
            lockstep_addr_trace=str(lockstep_addr_trace or ""),
            lockstep_full_grid=bool(lockstep_full_grid),
            lockstep_precision=str(lockstep_precision or ""),
            lockstep_megamoe_fused=str(lockstep_megamoe_fused or "auto"),
            lockstep_out_dir=str(lockstep_out_dir or ""),
            lockstep_model_spec=lockstep_model_spec,
            lockstep_fidelity="cycle" if str(fidelity or "fast").lower() == "cycle" else "fast",
            lockstep_comm_policy=lockstep_comm_policy,
            lockstep_comm_hints=lockstep_comm_hints,
            kernel_lock=kernel_lock,
            persistent_cache=persistent_cache,
        )
        self.repo_root = repo_root or REPO_ROOT
        self.backend = backend
        self.bin_path = bin_path or _default_microarch_bin(self.repo_root, backend=backend)
        self.extractor = os.path.join(MODULE_DIR, "src", "isa_extractor.py")
        self.co_dir = default_co_dir()
        self.fidelity = fidelity  # microarch mode: "fast" | "cycle"
        self.resource_plan = plan_simulation_resources(
            threads_override=int(threads or 0),
            workers_override=int(workers or 0),
            mem_budget_gb_override=float(mem_budget_gb or 0.0),
            fidelity=self.fidelity,
            lockstep_precision=self.lockstep_precision,
        )
        self.threads = int(self.resource_plan.threads_per_sim)
        self.comm_threads = int(self.resource_plan.comm_threads_per_sim)
        self.max_concurrent_sims = int(self.resource_plan.worker_concurrency)
        self.cache_json = cache_json
        # Resolve the canonical calibration file explicitly (absolute path) instead of relying on
        # the C++ binary's cwd-relative auto-search (Review M-03).
        if not cal_file and not no_cal:
            for _cand in (
                os.path.join(REPO_ROOT, "modules", "microarch", "config", "calibration.json"),
                os.path.join(REPO_ROOT, "calibration.json"),
            ):
                if os.path.isfile(_cand):
                    cal_file = _cand
                    break
        self.cal_file = cal_file
        self.no_cal = bool(no_cal)
        self.all_loops = bool(all_loops)
        self.strict_monotonic = bool(strict_monotonic)
        self.unrolled_iters_override = dict(unrolled_iters_override or {})
        self.unrolled_provenance = {}
        self.non_monotonic_warnings = []
        # Route remote LD/ST/ATOMIC of `.htr` kernels through a SystemTopology-derived route table
        # (`heterosim_cpu --fabric-topology`) instead of the scalar `--fabric-feedback` approximation.
        self.fabric_topology = bool(fabric_topology)
        self._fabric_topo_paths = {}
        self._owns_tmp_dir = (tmp_dir is None)
        self.tmp_dir = tmp_dir or tempfile.mkdtemp(prefix="hsim_kernel_isa_")
        if self._owns_tmp_dir:
            atexit.register(self.close)
        self._cal_sig = self._compute_cal_sig()
        self._zero_loop_cos = set()
        self._lock = threading.Lock()
        self._sim_sem = threading.Semaphore(self.max_concurrent_sims)
        self._batch_sim_sem = threading.Semaphore(
            max(1, int(getattr(self.resource_plan, "batch_worker_concurrency", self.max_concurrent_sims)))
        )
        self._comm_sim_sem = threading.Semaphore(max(1, int(getattr(self.resource_plan, "comm_worker_concurrency", 1))))
        self._lockstep_sem = threading.Semaphore(
            max(1, int(getattr(self.resource_plan, "lockstep_workers", 1)))
        )
        self._small_pair_sem = threading.Semaphore(max(2, self.max_concurrent_sims))
        self._batch_prewarm_depth = 0
        self._batch_prewarm_threads = 1
        self._inflight = {}
        self._cache_dirty = False
        self._last_cache_save_mono = 0.0
        self._cache_save_interval_s = 15.0
        self._cache_save_lock = threading.Lock()
        from modules.microarch.python.runner import resolve_operator_timeout_s
        self.op_timeout_sec = resolve_operator_timeout_s()
        self._progress_enabled = (os.environ.get("HETEROSIM_PROGRESS") == "1")
        self.cache = {}
        self.sim_calls = 0
        self.cache_hits = 0
        if self.cache_json:
            atexit.register(self.save_cache)
            if os.path.exists(self.cache_json):
                try:
                    with open(self.cache_json, "r", encoding="utf-8") as cf:
                        raw = json.load(cf)
                    for k_str, v in raw.items():
                        self.cache[tuple(json.loads(k_str))] = v
                except Exception:
                    pass

    def _compute_cal_sig(self) -> str:
        if self.no_cal:
            base = "nocal"
        elif self.cal_file and os.path.exists(self.cal_file):
            try:
                with open(self.cal_file, "rb") as f:
                    base = hashlib.md5(f.read()).hexdigest()[:8]
            except OSError:
                base = os.path.basename(self.cal_file)
        else:
            base = "default"
        parts = [base]
        ov = getattr(self, "arch_override_json", "")
        if ov and os.path.isfile(ov):
            try:
                with open(ov, "rb") as f:
                    parts.append("arch_" + hashlib.sha256(f.read()).hexdigest()[:10])
            except OSError:
                parts.append("arch_" + os.path.basename(ov))
        addr = getattr(self, "addrstream_path", "")
        if addr and os.path.isfile(addr):
            try:
                with open(addr, "rb") as f:
                    parts.append("addr_" + hashlib.sha256(f.read(65536)).hexdigest()[:8])
            except OSError:
                parts.append("addr_" + os.path.basename(addr))
        cat_dir = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
        if cat_dir and os.path.isdir(cat_dir):
            cat_json = os.path.join(cat_dir, "image_catalog.json")
            cat_mt = int(os.path.getmtime(cat_json)) if os.path.isfile(cat_json) else 0
            parts.append(f"cat_{os.path.basename(os.path.normpath(cat_dir))}_{cat_mt}")
        if getattr(self, "strict_layer_trace", False):
            parts.append("strict_l1_v1_exact32_fd48")
        if getattr(self, "lockstep_layer", False):
            parts.append(
                f"lockstep4e_{getattr(self, 'lockstep_gpus', 0)}_{getattr(self, 'lockstep_scope', 'decode')}_{getattr(self, 'lockstep_layers', 'representative')}"
            )
        sim_bin = getattr(self, "bin_path", "") or ""
        if sim_bin and os.path.isfile(sim_bin):
            try:
                parts.append(f"bin_{int(os.path.getmtime(sim_bin))}")
            except OSError:
                pass
        return "|".join(parts)

    @contextmanager
    def batch_prewarm_context(self, threads_override: int = 1):
        """Run single-GPU L1 evaluations (including nested ThreadPoolExecutor workers) at
        `threads_override` (default 1) using the wider `batch_worker_concurrency` semaphore."""
        with self._lock:
            self._batch_prewarm_depth += 1
            self._batch_prewarm_threads = max(1, int(threads_override or 1))
        try:
            yield
        finally:
            with self._lock:
                self._batch_prewarm_depth = max(0, self._batch_prewarm_depth - 1)

    def close(self):
        try:
            self.save_cache()
        except Exception:
            pass
        if getattr(self, "_owns_tmp_dir", False) and self.tmp_dir and os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            self._owns_tmp_dir = False

    def _write_cache_snapshot(self, items) -> None:
        if not self.cache_json:
            return
        parent = os.path.dirname(os.path.abspath(self.cache_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out = {json.dumps(list(k)): v for k, v in items}
        tmp_p = f"{self.cache_json}.tmp.{os.getpid()}.{threading.get_ident()}"
        with self._cache_save_lock:
            with open(tmp_p, "w", encoding="utf-8") as cf:
                json.dump(out, cf)
            os.replace(tmp_p, self.cache_json)

    def _save_cache_locked(self):
        if not self.cache_json:
            return
        items = list(self.cache.items())
        self._cache_dirty = False
        self._last_cache_save_mono = time.monotonic()
        self._write_cache_snapshot(items)

    def _maybe_flush_cache(self, force: bool = False) -> None:
        if not self.cache_json:
            return
        items = None
        with self._lock:
            if not self._cache_dirty and not (force and self.cache and not os.path.exists(self.cache_json)):
                return
            now = time.monotonic()
            if not force and self._last_cache_save_mono > 0.0 and (now - self._last_cache_save_mono) < self._cache_save_interval_s:
                return
            items = list(self.cache.items())
            self._cache_dirty = False
            self._last_cache_save_mono = now
        if items is not None:
            try:
                self._write_cache_snapshot(items)
            except OSError:
                pass

    def save_cache(self):
        if not self.cache_json:
            return
        self._maybe_flush_cache(force=True)

    def _derive_topo_sig(self, arch: str = "", topo_path: str = "") -> str:
        parts = []
        if arch:
            parts.append(f"arch:{arch}")
        parts.append(f"ft:{1 if self.fabric_topology else 0}")
        topo = getattr(self, "_system_topology", None)
        if topo is not None:
            parts.append(
                f"sys:{getattr(topo, 'name', '')}|g={getattr(topo, 'gpus', 0)}"
                f"|gpn={getattr(topo, 'gpus_per_node', 0)}|ga={getattr(topo, 'gpu_arch', '')}"
            )
        if topo_path:
            tp_sig = file_content_sig(topo_path)
            parts.append(f"tp:{tp_sig or os.path.basename(topo_path)}")
        return "|".join(parts)

    def _build_pc_key_parts(self, key, *, topo_sig: str = "") -> dict:
        eff_topo_sig = topo_sig if topo_sig else self._derive_topo_sig()
        return build_oracle_key_parts(
            bin_path=str(getattr(self, "bin_path", "") or ""),
            cal_file=str(getattr(self, "cal_file", "") or ""),
            no_cal=bool(getattr(self, "no_cal", False)),
            arch_override_json=str(getattr(self, "arch_override_json", "") or ""),
            addrstream_path=str(getattr(self, "addrstream_path", "") or ""),
            cal_sig_extra=str(getattr(self, "_cal_sig", "") or ""),
            topo_sig=eff_topo_sig,
            job_key=list(key) if isinstance(key, tuple) else key,
        )

    def _singleflight_eval(self, key, compute_fn, *, pc_namespace: str = "cycle_oracle", pc_topo_sig: str = ""):
        """Deduplicate concurrent requests for the same uncached key without holding `_lock` during execution."""
        with self._lock:
            if key in self.cache:
                self.cache_hits += 1
                return self.cache[key]
            inflight = self._inflight.get(key)
            if inflight is None:
                ev = threading.Event()
                holder = {"val": None, "err": None}
                self._inflight[key] = (ev, holder)
                is_owner = True
            else:
                ev, holder = inflight
                is_owner = False

        if not is_owner:
            ev.wait()
            if holder["err"] is not None:
                raise holder["err"]
            with self._lock:
                self.cache_hits += 1
            return holder["val"]

        pc = self._get_persistent_cache()
        pc_key_parts = None
        if pc is not None and getattr(pc, "enabled", False):
            pc_key_parts = self._build_pc_key_parts(key, topo_sig=pc_topo_sig)
            pc_hit = pc.get(pc_namespace, pc_key_parts)
            if pc_hit is not None:
                with self._lock:
                    self.cache[key] = pc_hit
                    self.cache_hits += 1
                    holder["val"] = pc_hit
                    self._inflight.pop(key, None)
                    ev.set()
                    self._cache_dirty = True
                self._maybe_flush_cache(force=False)
                return pc_hit

        try:
            val = compute_fn()
        except BaseException as exc:
            with self._lock:
                holder["err"] = exc
                self._inflight.pop(key, None)
                ev.set()
            raise

        with self._lock:
            self.cache[key] = val
            holder["val"] = val
            self._inflight.pop(key, None)
            ev.set()
            self._cache_dirty = True
        self._maybe_flush_cache(force=False)
        if pc is not None and getattr(pc, "enabled", False) and pc_key_parts is not None:
            pc.put(pc_namespace, pc_key_parts, val)
        return val

    def _parse_sim_output(self, out: str) -> dict:
        m_cyc = re.search(r"sim cycles (\d+) \(([0-9.]+) us", out)
        if not m_cyc:
            raise RuntimeError(f"Failed to parse microarch simulation output:\n{out[:500]}")
        def grab(pat, default=0.0):
            m = re.search(pat, out)
            return float(m.group(1)) if m else default
        return {
            "cycles": int(m_cyc.group(1)),
            "us": float(m_cyc.group(2)),
            "freq_ghz": grab(r"@ ([0-9.]+) GHz", 2.1),
            "hbm_lines": int(grab(r"HBM (\d+)")),
            "remote": int(grab(r"remote (\d+)")),
        }

    def _ensure_bin(self) -> str:
        if self.bin_path and _ensure_executable(self.bin_path):
            return self.bin_path
        resolved = _default_microarch_bin(self.repo_root, backend=self.backend)
        if _ensure_executable(resolved):
            self.bin_path = resolved
            return self.bin_path
        target = "heterosim_cpu"
        raise FileNotFoundError(
            f"Microarch binary not found at '{self.bin_path}'. "
            f"Build it first with `make {target}` or `make -C modules/microarch {target}`."
        )

    def set_progress_context(self, ctx: str) -> None:
        self._progress_context = str(ctx or "").strip()

    @staticmethod
    def _classify_kernel_region(kernel_label: str) -> str:
        kl = str(kernel_label or "").lower()
        if not kl:
            return "单卡内核"
        if kl.startswith("glue:"):
            return "胶水 / Norm / RoPE"
        if any(t in kl for t in ("mori", "rccl", "allreduce", "allgather", "reduce_scatter", "xgmi")):
            return "多卡通信 (EP/DP)"
        if any(t in kl for t in ("mla", "fwd_hd", "fmha", "flash")):
            return "Attention / MLA"
        if any(t in kl for t in ("fmoe", "moe_ck", "moe_fused", "moe_asm", "moe_")):
            return "MoE FFN"
        if any(t in kl for t in ("triton_gemm", "deepgemm", "batched_gemm", "gemm")):
            return "Linear / BMM"
        return "单卡内核"

    def _emit_progress(self, kernel_label: str = "") -> None:
        if not self._progress_enabled:
            return
        payload: Dict[str, Any] = {
            "sim_calls": int(self.sim_calls),
            "cache_hits": int(self.cache_hits),
        }
        if kernel_label:
            payload["kernel"] = kernel_label
            region = self._classify_kernel_region(kernel_label)
            short_k = kernel_label if len(kernel_label) <= 44 else (kernel_label[:41] + "...")
            ctx = str(getattr(self, "_progress_context", "") or "").strip()
            payload["graph_region"] = (
                f"{ctx} → L2/L1 {region} ({short_k})"
                if ctx
                else f"L2/L1 单卡仿真 · {region} ({short_k})"
            )
        try:
            sys.stderr.write(f"__HSIM_PROGRESS__ {json.dumps(payload, ensure_ascii=False)}\n")
            sys.stderr.flush()
        except OSError:
            pass

    def _fabric_topology_path(self, arch: str, gpus: int) -> str:
        """Materialize (once per arch/GPU count) the SystemTopology route table for L1 fabric feedback.

        Returns "" when the preset has no multi-GPU topology (single-GPU `-hf` / `toy`), in which case
        the binary keeps its default in-core xGMI model.
        """
        base = _topology_arch(arch)
        n = max(1, int(gpus))
        if not base or n < 2:
            return ""
        gpn_topo = int(getattr(getattr(self, "_system_topology", None), "gpus_per_node", 0) or 0)
        gpn_eff = gpn_topo if gpn_topo > 0 else min(8, n)
        key = (base, n, gpn_eff)
        with self._lock:
            hit = self._fabric_topo_paths.get(key)
        if hit and os.path.exists(hit):
            return hit
        try:
            from contracts import build_system_topology
            from modules.microarch.python.fabric_topology import write_fabric_topology
            cur_topo = getattr(self, "_system_topology", None)
            if (
                cur_topo is not None
                and int(getattr(cur_topo, "gpus", 0)) == n
                and int(getattr(cur_topo, "gpus_per_node", 0)) == gpn_eff
                and str(getattr(cur_topo, "gpu_arch", "")).lower() == base
            ):
                topo = cur_topo
            else:
                topo = build_system_topology(base, gpus=n, gpus_per_node=gpn_eff)
            path = os.path.join(self.tmp_dir, f"fabric_routes_{base}_g{n}_gpn{gpn_eff}.json")
            write_fabric_topology(path, topo)
        except Exception:
            return ""
        with self._lock:
            self._fabric_topo_paths[key] = path
        return path

    def _build_htr_cmd(
        self,
        arch: str,
        htr_path: str,
        *,
        bin_path: str,
        topo_path: str = "",
        threads_override: int | None = None,
        cache_htrb: bool | None = None,
        extra_args=None,
    ) -> list[str]:
        eff_threads = max(1, int(threads_override)) if threads_override else self.threads
        trace_arg = htr_path
        should_htrb = cache_htrb
        if should_htrb is None and "," not in str(htr_path) and str(htr_path).endswith(".htr"):
            try:
                in_tmp = os.path.abspath(htr_path).startswith(os.path.abspath(self.tmp_dir) + os.sep)
                should_htrb = (not in_tmp) and os.path.getsize(htr_path) >= 262144
            except OSError:
                should_htrb = False
        if should_htrb and os.environ.get("HSIM_DISABLE_HTRB") != "1":
            from modules.microarch.python.htrb_codec import get_or_compile_htrb
            trace_arg = get_or_compile_htrb(htr_path, sim_bin=bin_path)
        cmd = [
            bin_path,
            "--arch", arch,
            "--backend", self.backend,
            "--threads", str(eff_threads),
            "--fidelity", self.fidelity,
            "--launch-cyc", "0",
            "--trace", trace_arg,
        ]
        if topo_path:
            cmd += ["--fabric-topology", topo_path]
        if self.no_cal:
            cmd.append("--no-cal")
        elif self.cal_file:
            cmd += ["--cal-file", self.cal_file]
        if self.arch_override_json and os.path.isfile(self.arch_override_json):
            cmd += ["--arch-override-json", self.arch_override_json]
        if self.addrstream_path and os.path.isfile(self.addrstream_path):
            cmd += ["--addr-trace", self.addrstream_path]
        if getattr(self, "strict_layer_trace", False):
            n_iods = "2" if ("355" in str(arch).lower() or "350" in str(arch).lower() or "950" in str(arch).lower()) else "4"
            cmd += ["--nuna-iods", n_iods, "--nuna-port-hash", "1", "--nuna-nps", "1", "--remote-lat-stats", "1"]
        if extra_args:
            cmd += [str(x) for x in extra_args]
        return cmd

    def run_htr(
        self,
        arch: str,
        htr_path: str,
        cache_key=None,
        threads_override: int | None = None,
        progress_label: str = "",
        use_small_pair_sem: bool = False,
        fabric_topology: bool | None = None,
        cache_htrb: bool | None = None,
    ) -> dict:
        use_topo = self.fabric_topology if fabric_topology is None else bool(fabric_topology)
        topo_path = self._fabric_topology_path(arch, _preset_gpus(arch)) if use_topo else ""
        if topo_path and cache_key is not None:
            cache_key = tuple(cache_key) + ("fabric_topology_v1",)

        def _exec_htr() -> dict:
            bin_path = self._ensure_bin()
            is_multi_gpu = ("-8g" in str(arch or "").lower())
            in_batch_prewarm = (self._batch_prewarm_depth > 0) and not is_multi_gpu
            eff_threads_ov = threads_override
            if eff_threads_ov is None and in_batch_prewarm:
                eff_threads_ov = int(self._batch_prewarm_threads or 1)
            cmd = self._build_htr_cmd(
                arch,
                htr_path,
                bin_path=bin_path,
                topo_path=topo_path,
                threads_override=eff_threads_ov,
                cache_htrb=cache_htrb,
            )
            if in_batch_prewarm:
                sem = self._batch_sim_sem
            elif use_small_pair_sem:
                sem = self._small_pair_sem
            elif is_multi_gpu:
                sem = self._comm_sim_sem
            else:
                sem = self._sim_sem
            from modules.microarch.python.runner import (
                SimulationTimeoutError,
                resolve_operator_timeout_s,
                run_microarch_cmd,
            )
            import subprocess as _subprocess
            sub_env = os.environ.copy()
            sub_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            eff_to = resolve_operator_timeout_s(getattr(self, "op_timeout_sec", 7200))
            with sem:
                try:
                    p = run_microarch_cmd(cmd, env=sub_env, timeout=eff_to)
                except _subprocess.TimeoutExpired as exc:
                    label = progress_label or os.path.basename(htr_path)
                    raise SimulationTimeoutError(
                        f"Operator simulation timed out after {eff_to}s: {label} (cmd={' '.join(cmd[:6])}...)"
                    ) from exc
            if p.returncode != 0:
                raise RuntimeError(f"Microarch execution failed (rc={p.returncode}, cmd={' '.join(cmd)}): {p.stderr}\n{p.stdout}")
            res = self._parse_sim_output(p.stdout)
            with self._lock:
                self.sim_calls += 1
                self._emit_progress(progress_label)
            return res

        if cache_key is not None:
            return self._singleflight_eval(
                cache_key,
                _exec_htr,
                pc_namespace="cycle_htr",
                pc_topo_sig=self._derive_topo_sig(arch=arch, topo_path=topo_path),
            )
        return _exec_htr()

    def eval_htr_batch(
        self,
        jobs,
        *,
        threads_override: int | None = None,
        fabric_topology: bool | None = None,
        cache_htrb: bool | None = None,
    ) -> list[dict]:
        """Evaluate multiple `.htr` trace jobs via batch RPC when available.

        Each item in `jobs` is a dict containing:
          - `arch` (str): microarch preset
          - `htr_path` (str): path to `.htr` / `.htrb` trace
          - optional `cache_key`, `threads_override`, `fabric_topology`, `cache_htrb`, `extra_args`

        Uses in-memory cache and optional persistent L2 cache before issuing a single
        `runner.run_microarch_batch()` call for all unique uncached jobs. Gracefully
        falls back to `runner.run_microarch_cmd()` when batch RPC is unavailable.
        """
        job_list = list(jobs or [])
        if not job_list:
            return []

        bin_path = self._ensure_bin()
        pc = self._get_persistent_cache()
        pc_enabled = bool(pc is not None and getattr(pc, "enabled", False))
        results: list[dict | None] = [None] * len(job_list)
        # Map cache_key -> index in pending_cmds for in-batch deduplication.
        pending_by_key: dict = {}
        pending_slots: list[tuple[list[int], str, list[str], object, str, object]] = []

        for idx, job in enumerate(job_list):
            arch = str(job["arch"])
            htr_path = str(job["htr_path"])
            raw_key = job.get("cache_key")
            j_topo_opt = job.get("fabric_topology", fabric_topology)
            use_topo = self.fabric_topology if j_topo_opt is None else bool(j_topo_opt)
            topo_path = self._fabric_topology_path(arch, _preset_gpus(arch)) if use_topo else ""
            cache_key = (tuple(raw_key) + ("fabric_topology_v1",)) if (raw_key is not None and topo_path) else raw_key
            topo_sig = self._derive_topo_sig(arch=arch, topo_path=topo_path)

            if cache_key is not None:
                with self._lock:
                    cached = self.cache.get(cache_key)
                    if cached is not None:
                        self.cache_hits += 1
                        results[idx] = cached
                        continue
                pc_key_parts = self._build_pc_key_parts(cache_key, topo_sig=topo_sig) if pc_enabled else None
                if pc_enabled and pc_key_parts is not None:
                    pc_hit = pc.get("cycle_htr", pc_key_parts)
                    if pc_hit is not None:
                        with self._lock:
                            self.cache[cache_key] = pc_hit
                            self.cache_hits += 1
                        results[idx] = pc_hit
                        continue
                if cache_key in pending_by_key:
                    p_idx = pending_by_key[cache_key]
                    pending_slots[p_idx][0].append(idx)
                    with self._lock:
                        self.cache_hits += 1
                    continue
            else:
                pc_key_parts = None

            cmd = self._build_htr_cmd(
                arch,
                htr_path,
                bin_path=bin_path,
                topo_path=topo_path,
                threads_override=job.get("threads_override", threads_override),
                cache_htrb=job.get("cache_htrb", cache_htrb),
                extra_args=job.get("extra_args"),
            )
            p_idx = len(pending_slots)
            pending_slots.append(([idx], arch, cmd, cache_key, topo_sig, pc_key_parts))
            if cache_key is not None:
                pending_by_key[cache_key] = p_idx

        if pending_slots:
            from modules.microarch.python import runner as runner_mod
            import subprocess as _subprocess

            sub_env = os.environ.copy()
            sub_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            cmds = [slot[2] for slot in pending_slots]
            batch_fn = getattr(runner_mod, "run_microarch_batch", None)
            eff_to = runner_mod.resolve_operator_timeout_s(getattr(self, "op_timeout_sec", 7200))
            with self._sim_sem:
                try:
                    if callable(batch_fn):
                        procs = batch_fn(cmds, env=sub_env, timeout=eff_to)
                    else:
                        procs = [runner_mod.run_microarch_cmd(c, env=sub_env, timeout=eff_to) for c in cmds]
                except _subprocess.TimeoutExpired as exc:
                    raise runner_mod.SimulationTimeoutError(
                        f"Operator batch simulation timed out after {eff_to}s ({len(cmds)} jobs)"
                    ) from exc
            if len(procs) != len(pending_slots):
                raise RuntimeError(
                    f"Microarch batch returned {len(procs)} results for {len(pending_slots)} jobs"
                )
            new_cached = False
            pc_writes = []
            for slot, p in zip(pending_slots, procs):
                indices, _arch, cmd, cache_key, _topo_sig, pc_key_parts = slot
                if p.returncode != 0:
                    raise RuntimeError(
                        f"Microarch execution failed (rc={p.returncode}, cmd={' '.join(cmd)}): {p.stderr}\n{p.stdout}"
                    )
                res = self._parse_sim_output(p.stdout)
                for out_idx in indices:
                    results[out_idx] = res
                with self._lock:
                    self.sim_calls += 1
                    if cache_key is not None:
                        self.cache[cache_key] = res
                        new_cached = True
                if pc_enabled and pc_key_parts is not None:
                    pc_writes.append((pc_key_parts, res))
            if new_cached:
                with self._lock:
                    self._save_cache_locked()
            for pc_key_parts, res in pc_writes:
                pc.put("cycle_htr", pc_key_parts, res)

        return [r for r in results if r is not None]

    def _run_co_exact(
        self,
        arch,
        co_name,
        sim_ctas,
        waves,
        sim_loops,
        sharing_mode="private",
        grid_dim=None,
        threads_override: int | None = None,
        use_small_pair_sem: bool = False,
        kernel_filter: str = "",
    ):
        gdim_key = _normalize_gdim_key(sharing_mode, grid_dim)
        kf = str(kernel_filter or "").strip()
        key = ("co_exact_v3", arch, co_name, sim_ctas, waves, sim_loops, sharing_mode, gdim_key, self.fidelity, self.no_cal, self.all_loops, self._cal_sig, kf)

        def _compute():
            co_path = resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)
            tag = hashlib.md5(str(key).encode()).hexdigest()[:10]
            htr_path = os.path.join(self.tmp_dir, f"co_{tag}_{threading.get_ident()}.htr")
            from .isa_extractor import emit_htr, parse_co_file_cached
            bn_low = os.path.basename(co_path).lower()
            is_ar = ("all_reduce" in bn_low or "allreduce" in bn_low)
            cal_for_ext = self.cal_file if (self.cal_file and not self.no_cal) else ""
            with self._lock:
                meta, ops, summary = parse_co_file_cached(
                    co_path,
                    loop_iters=int(sim_loops),
                    is_allreduce=is_ar,
                    cfg_mode=True,
                    branch_prob=-1.0,
                    primary_loop_only=(not self.all_loops),
                    cal_file=cal_for_ext,
                    kernel_filter=kf,
                )
                # Guard against 0-VGPR stub .co binaries (e.g. empty _gfx950 stubs in gfx942 fatbins)
                if int(meta.get("vgprs", 0) or 0) <= 0 and len(ops) <= 2:
                    builtin_dir = default_co_dir()
                    if os.path.abspath(os.path.dirname(co_path)) != os.path.abspath(builtin_dir):
                        fallback_co = resolve_co_path(co_name, co_dir=builtin_dir, repo_root=self.repo_root)
                        if fallback_co and os.path.isfile(fallback_co) and os.path.abspath(fallback_co) != os.path.abspath(co_path):
                            meta, ops, summary = parse_co_file_cached(
                                fallback_co,
                                loop_iters=int(sim_loops),
                                is_allreduce=is_ar,
                                cfg_mode=True,
                                branch_prob=-1.0,
                                primary_loop_only=(not self.all_loops),
                                cal_file=cal_for_ext,
                                kernel_filter=kf,
                            )
                            co_path = fallback_co
            gdim_tuple = (
                int(grid_dim[0]) if (grid_dim and len(grid_dim) > 0) else 0,
                max(1, int(grid_dim[1])) if (grid_dim and len(grid_dim) > 1) else 1,
                max(1, int(grid_dim[2])) if (grid_dim and len(grid_dim) > 2) else 1,
            )
            emit_htr(
                htr_path, meta, ops,
                gpus=1, ctas_per_gpu=int(sim_ctas), waves_per_cta=int(waves),
                sharing_mode=sharing_mode, grid_dim=gdim_tuple, compact=True,
            )
            try:
                res = self.run_htr(
                    arch,
                    htr_path,
                    threads_override=threads_override,
                    progress_label=os.path.basename(co_name),
                    use_small_pair_sem=use_small_pair_sem,
                )
            finally:
                try:
                    os.remove(htr_path)
                except OSError:
                    pass
            res["cfg_loops"] = int(summary.get("CFG_LOOPS", 0))
            res["mfma_static"] = int(summary.get("MFMA", 0))
            return res

        return self._singleflight_eval(key, _compute)

    def _infer_unrolled_iters(self, co_name, mfma_static):
        bn = os.path.basename(co_name)
        if bn in self.unrolled_iters_override:
            val = max(1.0, float(self.unrolled_iters_override[bn]))
            prov = (val, "manual_override")
        else:
            m_k = re.search(r"_k(\d+)", bn.lower())
            if m_k:
                val = max(1.0, float(int(m_k.group(1))) / 128.0)
                prov = (val, f"filename:_k{m_k.group(1)}/128")
            else:
                val = max(1.0, float(mfma_static) / 32.0)
                prov = (val, f"heuristic:mfma_static({mfma_static})/32")
        with self._lock:
            self.unrolled_provenance[bn] = prov
        return val

    def _resolve_effective_loop_iters(self, co_name, waves, loop_iters, op_meta=None):
        """Derive exact compiled primary-loop trip count for GEMM/FMoE `.co` binaries via FLOP conservation.

        Real AITER GEMM/FMoE `.co` binaries unroll their inner K-loop by 2x..8x (e.g. `K_per_iter = 768`
        in `fp8gemm_128x128.co`, `1024` in `gfx950_f4gemm_128x128.co`, `384` in `bf16gemm_64x64.co`).
        Passing logical `K // 128` directly as loop iterations overcounts MFMA work by the unroll factor.
        We compute `K_per_iter` directly from the binary's decoded primary-loop MFMA instructions.
        """
        meta = op_meta or {}
        op_type = str(meta.get("op_type", "")).lower()
        bn = os.path.basename(str(co_name or "")).lower()
        is_mla = (op_type == "mla_decode" or "mla" in bn)
        is_gemm_or_fmoe = (
            op_type in ("gemm", "fmoe", "fmoe_s1", "fmoe_s2")
            or any(tag in bn for tag in ("gemm", "fmoe", "f8_block_scale"))
        )
        if not is_gemm_or_fmoe and not is_mla:
            return float(loop_iters)
        co_path = resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)
        if not os.path.exists(co_path):
            return float(loop_iters)
        try:
            from modules.kernel_isa.src.isa_extractor import inspect_co_primary_loop
            geom = inspect_co_primary_loop(co_path)
        except Exception:
            return float(loop_iters)
        if geom.get("cfg_loops", 0) <= 0 or geom.get("prim_mfma_flops_per_wave", 0) <= 0:
            return float(loop_iters)

        # MLA Decode FLOP-conservation unroll correction (prevents 2x overcount on qseqlen2/4 kernels)
        if is_mla and not is_gemm_or_fmoe:
            m_qh = re.search(r"qh(\d+)", bn)
            qh = float(int(m_qh.group(1))) if m_qh else 16.0
            m_qs = re.search(r"qseqlen(\d+)", bn)
            q_seqlen_co = float(int(m_qs.group(1))) if m_qs else 1.0
            kv_lora = float(meta.get("kv_lora") or 512.0)
            qk_rope = float(meta.get("qk_rope") or 64.0)
            kv_len = float(meta.get("kv_len") or 0.0)
            wg_flops_per_iter = float(max(1, int(waves))) * float(geom["prim_mfma_flops_per_wave"])
            flops_per_kv_tok = 2.0 * qh * q_seqlen_co * (kv_lora + qk_rope + kv_lora)
            if flops_per_kv_tok > 0.0 and kv_len > 0.0:
                kv_per_iter = wg_flops_per_iter / flops_per_kv_tok
                if kv_per_iter > 0.0:
                    logical_kv = float(loop_iters) * 64.0
                    return max(1.0, logical_kv / kv_per_iter)
            return float(loop_iters)

        # Infer kernel native output tile (BM, BN) from filename first (ground truth of the compiled .co),
        # falling back to op_meta tile hints.
        tile_bm = 0
        tile_bn = 0
        m_tile = re.search(r"(?:^|_)(\d+)x(\d+)(?:_|\.|$)", bn)
        if m_tile:
            tile_bm, tile_bn = int(m_tile.group(1)), int(m_tile.group(2))
        elif "subgu_256" in bn:
            tile_bm, tile_bn = 32, 256
        elif "mi350_x128" in bn:
            tile_bm, tile_bn = 128, 128
        if tile_bm <= 0 or tile_bn <= 0:
            tile_bm = int(meta.get("tile_bm") or 0)
            tile_bn = int(meta.get("tile_bn") or 0)

        is_fused_gu = ("g1u1" in bn or "subgu" in bn) and int(meta.get("stage", 1)) != 2
        wg_flops_per_iter = float(max(1, int(waves))) * float(geom["prim_mfma_flops_per_wave"])
        k_per_iter = 0.0
        if tile_bm > 0 and tile_bn > 0:
            eff_bn = (2.0 * tile_bn) if is_fused_gu else float(tile_bn)
            k_per_iter = wg_flops_per_iter / (2.0 * float(tile_bm) * eff_bn)
        elif geom.get("prim_unique_dsts", 0) >= 4 and geom.get("prim_k_per_dst", 0.0) > 0.0:
            k_per_iter = float(geom["prim_k_per_dst"])

        if k_per_iter <= 0.0:
            return float(loop_iters)

        # Exact K reduction dimension from op_meta when available, else logical loop_iters * tile_bk
        tile_bk = float(meta.get("tile_bk") or 128.0)
        k_dim = 0.0
        if op_type == "gemm" and meta.get("K"):
            k_dim = float(meta["K"])
        elif op_type in ("fmoe", "fmoe_s1", "fmoe_s2"):
            stage = int(meta.get("stage", 2 if op_type == "fmoe_s2" else 1))
            if stage == 2 and meta.get("moe_inter_local"):
                k_dim = float(meta["moe_inter_local"])
            elif meta.get("H"):
                k_dim = float(meta["H"])
        if k_dim > 0.0:
            return max(0.25, k_dim / k_per_iter)
        return max(0.25, float(loop_iters) * (tile_bk / k_per_iter))

    def _co_has_primary_loop(self, co_name: str) -> bool:
        try:
            co_path = resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)
            if not os.path.exists(co_path):
                return False
            from .isa_extractor import inspect_co_primary_loop
            with self._lock:
                geom = inspect_co_primary_loop(co_path)
            return int(geom.get("cfg_loops", 0)) > 0
        except Exception:
            return False

    def _run_co_wave(self, arch, co_name, sim_ctas, waves, loop_iters, sharing_mode="private", grid_dim=None, kernel_filter=""):
        eff_iters = max(0.25, float(loop_iters))
        kf = str(kernel_filter or "").strip()
        with self._lock:
            is_zero_loop = (co_name in self._zero_loop_cos)
        if is_zero_loop:
            r0 = self._run_co_exact(arch, co_name, sim_ctas, waves, 1, sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf)
            baked = self._infer_unrolled_iters(co_name, r0.get("mfma_static", 64))
            scale = eff_iters / baked
            return r0["us"] * scale, r0["freq_ghz"], int(r0.get("cycles", 0) * scale)
        strict_trace = bool(getattr(self, "strict_layer_trace", False))
        if strict_trace:
            exact_cap = 8.0 if int(sim_ctas) <= 64 else 6.0
        else:
            exact_cap = 4.0
        is_exact_small_int = (eff_iters <= exact_cap and abs(eff_iters - round(eff_iters)) < 1e-3 and round(eff_iters) >= 1)
        if is_exact_small_int:
            n_int = int(round(eff_iters))
            r = self._run_co_exact(
                arch, co_name, sim_ctas, waves, n_int,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
            if r.get("cfg_loops", 1) == 0:
                with self._lock:
                    self._zero_loop_cos.add(co_name)
                baked = self._infer_unrolled_iters(co_name, r.get("mfma_static", 64))
                scale = eff_iters / baked
                return r["us"] * scale, r["freq_ghz"], int(r.get("cycles", 0) * scale)
            return r["us"], r["freq_ghz"], r.get("cycles", 0)
        l1, l2 = (3, 6) if strict_trace else (2, 4)
        gdim_key = _normalize_gdim_key(sharing_mode, grid_dim)
        k1 = ("co_exact_v3", arch, co_name, sim_ctas, waves, l1, sharing_mode, gdim_key, self.fidelity, self.no_cal, self.all_loops, self._cal_sig, kf)
        k2 = ("co_exact_v3", arch, co_name, sim_ctas, waves, l2, sharing_mode, gdim_key, self.fidelity, self.no_cal, self.all_loops, self._cal_sig, kf)
        with self._lock:
            both_uncached = (k1 not in self.cache) and (k2 not in self.cache)

        mem_budget = float(getattr(getattr(self, "resource_plan", None), "mem_budget_gb", 4.0) or 4.0)
        low_ram_strict = strict_trace and (mem_budget < 3.5)
        is_small_grid = int(sim_ctas) <= 64
        can_parallel_small = (
            self.backend == "cpu"
            and (not low_ram_strict)
            and is_small_grid
            and both_uncached
            and self.resource_plan.parallel_small_l1_l2
        )
        can_parallel_large = (
            self.backend == "cpu"
            and (not low_ram_strict)
            and (not is_small_grid)
            and both_uncached
            and self.resource_plan.parallel_large_l1_l2
            and self._co_has_primary_loop(co_name)
        )

        if can_parallel_small or can_parallel_large:
            use_small_pair = (is_small_grid and self.max_concurrent_sims <= 1)
            th_pair = max(1, self.threads // 2) if use_small_pair else None
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(
                    self._run_co_exact, arch, co_name, sim_ctas, waves, l1,
                    sharing_mode=sharing_mode, grid_dim=grid_dim,
                    threads_override=th_pair, use_small_pair_sem=use_small_pair,
                    kernel_filter=kf,
                )
                f2 = pool.submit(
                    self._run_co_exact, arch, co_name, sim_ctas, waves, l2,
                    sharing_mode=sharing_mode, grid_dim=grid_dim,
                    threads_override=th_pair, use_small_pair_sem=use_small_pair,
                    kernel_filter=kf,
                )
                r1 = f1.result()
                r2 = f2.result()
            if r1.get("cfg_loops", 1) == 0:
                with self._lock:
                    self._zero_loop_cos.add(co_name)
                baked = self._infer_unrolled_iters(co_name, r1.get("mfma_static", 64))
                return r1["us"] * (eff_iters / baked), r1["freq_ghz"], int(r1.get("cycles", 0) * eff_iters / baked)
        else:
            r1 = self._run_co_exact(
                arch, co_name, sim_ctas, waves, l1,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
            if r1.get("cfg_loops", 1) == 0:
                with self._lock:
                    self._zero_loop_cos.add(co_name)
                baked = self._infer_unrolled_iters(co_name, r1.get("mfma_static", 64))
                return r1["us"] * (eff_iters / baked), r1["freq_ghz"], int(r1.get("cycles", 0) * eff_iters / baked)
            r2 = self._run_co_exact(
                arch, co_name, sim_ctas, waves, l2,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
        if r2["us"] < r1["us"]:
            # Retry with warmer steady-state pair to eliminate cold-cache/DVFS window transient
            l1, l2 = (6, 12) if strict_trace else (3, 6)
            r1 = self._run_co_exact(
                arch, co_name, sim_ctas, waves, l1,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
            r2 = self._run_co_exact(
                arch, co_name, sim_ctas, waves, l2,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
        if r2["us"] < r1["us"]:
            msg = (
                f"Non-monotonic 2-pt finite-diff on {os.path.basename(co_name)} "
                f"(arch={arch}, ctas={sim_ctas}): T({l2})={r2['us']:.3f}us < T({l1})={r1['us']:.3f}us"
            )
            if self.strict_monotonic:
                raise ValueError(msg)
            with self._lock:
                self.non_monotonic_warnings.append(msg)
            print(f"[WARN] {msg}; falling back to conservative linear upper bound T({l1})/{l1} per iter", file=sys.stderr)
            dt_iter = r1["us"] / float(l1)
            t_fixed = 0.0
            dc_iter = r1.get("cycles", 0) / float(l1)
            c_fixed = 0.0
        else:
            span = float(l2 - l1)
            dt_iter = (r2["us"] - r1["us"]) / span
            t_fixed = max(0.0, r1["us"] - float(l1) * dt_iter)
            dc_iter = max(0.0, (r2.get("cycles", 0) - r1.get("cycles", 0)) / span)
            c_fixed = max(0.0, r1.get("cycles", 0) - float(l1) * dc_iter)
        return t_fixed + eff_iters * dt_iter, r2["freq_ghz"], int(c_fixed + eff_iters * dc_iter)

    def run_real_co(
        self,
        arch,
        co_name,
        ctas,
        waves,
        loop_iters,
        scale_ctas_cap=304,
        sharing_mode="private",
        grid_dim=None,
        op_meta=None,
    ):
        ctas = max(1, int(ctas))
        eff_iters = self._resolve_effective_loop_iters(co_name, waves, max(1, int(loop_iters)), op_meta=op_meta)
        kf = str((op_meta or {}).get("co_symbol") or "").strip()
        cap = max(1, int(scale_ctas_cap))
        full_waves = ctas // cap
        tail_ctas = ctas % cap
        total_us = 0.0
        total_cycles = 0
        freq_ghz = 2.1
        if full_waves > 0:
            fw_us, freq_ghz, fw_cyc = self._run_co_wave(
                arch, co_name, cap, waves, eff_iters,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
            total_us += full_waves * fw_us
            total_cycles += full_waves * fw_cyc
        if tail_ctas > 0:
            sim_tail = _quantize_tail_ctas(tail_ctas, cap)
            tw_us, freq_ghz, tw_cyc = self._run_co_wave(
                arch, co_name, sim_tail, waves, eff_iters,
                sharing_mode=sharing_mode, grid_dim=grid_dim, kernel_filter=kf,
            )
            total_us += tw_us
            total_cycles += tw_cyc
        b = normalize_backend((op_meta or {}).get("backend", ""))
        if b and b not in ("aiter", "mori", "rccl", "atom"):
            tr = get_backend_traits(b)
            eta_scale = max(0.4, min(1.0, float(tr.get("isa_eta", 0.85)) / 0.85))
            if eta_scale < 1.0:
                total_us = total_us / eta_scale
                total_cycles = int(round(total_cycles / eta_scale))
        user_eta_scale = max(0.5, min(1.5, float(getattr(self, "isa_eta_scale", 1.0) or 1.0)))
        if abs(user_eta_scale - 1.0) > 1e-6:
            total_us = total_us / user_eta_scale
            total_cycles = int(round(total_cycles / user_eta_scale))
        return {"us": total_us, "freq_ghz": freq_ghz, "cycles": total_cycles}

    def run_mla_stage1_stage2_persistent(
        self,
        arch,
        co_name,
        mla_ctas,
        waves,
        kv_iters,
        reduce_bytes,
        cus=304,
        grid_dim=None,
        op_meta=None,
    ):
        sim_ctas = min(max(1, int(mla_ctas)), max(1, int(cus)))
        mem_budget = float(getattr(getattr(self, "resource_plan", None), "mem_budget_gb", 4.0) or 4.0)
        mla_loop_cap = 16 if getattr(self, "strict_layer_trace", False) else 4
        sim_loops = min(max(1, int(kv_iters)), mla_loop_cap)
        kf = str((op_meta or {}).get("co_symbol") or "").strip()
        gdim_key = _normalize_gdim_key("mla-stage1", grid_dim)
        key = ("mla_pers", arch, co_name, sim_ctas, waves, sim_loops, reduce_bytes, gdim_key, cus, self.fidelity, self.no_cal, self.all_loops, self._cal_sig, kf)

        def _compute_pers():
            co_path = resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)
            tag = hashlib.md5(str(key).encode()).hexdigest()[:10]
            tid = threading.get_ident()
            s1_path = os.path.join(self.tmp_dir, f"mla_s1_{tag}_{tid}.htr")
            s2_path = os.path.join(self.tmp_dir, f"mla_s2_{tag}_{tid}.htr")
            from .isa_extractor import emit_htr, parse_co_file_cached
            cal_for_ext = self.cal_file if (self.cal_file and not self.no_cal) else ""
            with self._lock:
                meta, ops, _summary = parse_co_file_cached(
                    co_path,
                    loop_iters=int(sim_loops),
                    is_allreduce=False,
                    cfg_mode=True,
                    branch_prob=-1.0,
                    primary_loop_only=(not self.all_loops),
                    cal_file=cal_for_ext,
                    kernel_filter=kf,
                )
            gdim_tuple = (
                int(grid_dim[0]) if (grid_dim and len(grid_dim) > 0) else 0,
                max(1, int(grid_dim[1])) if (grid_dim and len(grid_dim) > 1) else 1,
                max(1, int(grid_dim[2])) if (grid_dim and len(grid_dim) > 2) else 1,
            )
            emit_htr(
                s1_path, meta, ops,
                gpus=1, ctas_per_gpu=int(sim_ctas), waves_per_cta=int(waves),
                sharing_mode="mla-stage1", grid_dim=gdim_tuple, compact=True,
            )
            # Infer Stage-1 output ST base region from s1_path so Stage-2 genuinely hits persistent L2
            s1_st_base = 0x18000000
            try:
                with open(s1_path, "r", encoding="utf-8") as s1f:
                    for ln in s1f:
                        if ln.startswith("ST 0x"):
                            s1_st_base = int(ln.split()[1], 16) & ~0x3FFFFFF
                        elif ln.startswith(("ENDWAVE", "ENDTEMPLATE")):
                            break
            except OSError:
                pass
            tot_lines = max(8, int(math.ceil(reduce_bytes / LINE_BYTES)))
            r_ctas = min(cus, max(8, tot_lines // 64))
            r_lines_cap = (32 if mem_budget < 3.5 else 64) if getattr(self, "strict_layer_trace", False) else 16
            r_lines_w = max(1, min(r_lines_cap, tot_lines // (r_ctas * 4)))
            with open(s2_path, "w", encoding="utf-8") as f:
                f.write("# MLA Stage 2 Persistent-L2 Reduce\n")
                for c in range(r_ctas):
                    f.write(f"WG gpu=0 xcd={c % 8} vgprs=48 sgprs=32 lds=2048\n")
                    for w in range(4):
                        f.write("WAVE\n")
                        src_addr = s1_st_base + (c % max(1, sim_ctas)) * 65536 + w * 4096
                        dst_addr = 0x60000000 + (c * 4 + w) * r_lines_w * LINE_BYTES
                        f.write(f"LOOP {r_lines_w} {LINE_BYTES}\n")
                        f.write(f"LD 0x{src_addr:x} 1 0 -1 -1\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("ALU 1 0 0\nALU 2 1 0\nALU 3 2 1\n")
                        f.write(f"ST 0x{dst_addr:x} 1 3 -1\n")
                        f.write("ENDLOOP\nWAITCNT 0 -1\nEXIT\nENDWAVE\n")
                    f.write("ENDWG\n")
            bin_path = self._ensure_bin()
            run_cmd_l = [
                bin_path, "--arch", arch, "--backend", self.backend,
                "--threads", str(self.threads), "--fidelity", self.fidelity,
                "--launch-cyc", "0", "--trace", f"{s1_path},{s2_path}",
            ]
            if self.no_cal:
                run_cmd_l.append("--no-cal")
            elif self.cal_file:
                run_cmd_l += ["--cal-file", self.cal_file]
            if self.arch_override_json and os.path.isfile(self.arch_override_json):
                run_cmd_l += ["--arch-override-json", self.arch_override_json]
            if self.addrstream_path and os.path.isfile(self.addrstream_path):
                run_cmd_l += ["--addr-trace", self.addrstream_path]
            if getattr(self, "strict_layer_trace", False):
                n_iods = 2 if ("355" in str(arch).lower() or "350" in str(arch).lower()) else 4
                run_cmd_l += ["--nuna-iods", str(n_iods), "--nuna-port-hash", "1", "--nuna-nps", "1", "--remote-lat-stats", "1"]
            try:
                from modules.microarch.python.runner import run_microarch_cmd
                with self._sim_sem:
                    proc = run_microarch_cmd(run_cmd_l)
            finally:
                for fp in (s1_path, s2_path):
                    try:
                        os.remove(fp)
                    except OSError:
                        pass
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Microarch persistent MLA execution failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}"
                )
            out = proc.stdout
            k2_part = out.split("Kernel 2/2")[1] if "Kernel 2/2" in out else out
            m_us = re.search(r"sim cycles \d+ \(([0-9.]+) us", k2_part)
            s2_us_base = float(m_us.group(1)) if m_us else 1.0
            iter_scale = float(max(1, tot_lines // (r_ctas * 4))) / float(r_lines_w)
            with self._lock:
                self.sim_calls += 1
                self._emit_progress(f"{os.path.basename(co_name)} (MLA S1+S2)")
            return {"s2_us": s2_us_base * iter_scale}

        if self.backend == "cpu" and self.max_concurrent_sims >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_pers = pool.submit(self._singleflight_eval, key, _compute_pers)
                f_s1 = pool.submit(
                    self.run_real_co,
                    arch, co_name, mla_ctas, waves, kv_iters,
                    scale_ctas_cap=cus, sharing_mode="mla-stage1", grid_dim=grid_dim, op_meta=op_meta,
                )
                pers = f_pers.result()
                s1_res = f_s1.result()
        else:
            pers = self._singleflight_eval(key, _compute_pers)
            s1_res = self.run_real_co(
                arch, co_name, mla_ctas, waves, kv_iters,
                scale_ctas_cap=cus, sharing_mode="mla-stage1", grid_dim=grid_dim, op_meta=op_meta,
            )
        return s1_res["us"] + pers["s2_us"]

    def run_glue_stream(self, arch, total_bytes, valu_per_line=4, cus=304, tag="glue", backend="", op_meta=None):
        b = normalize_backend(backend)
        sfu_per_line = int((op_meta or {}).get("sfu_per_line", 0) or 0)
        if b not in ("", "aiter", "mori", "rccl", "atom") or sfu_per_line > 0:
            return self.run_operator(
                arch, "glue",
                params={
                    "nbytes": max(128, int(total_bytes)),
                    "valu_per_line": int(valu_per_line),
                    "sfu_per_line": sfu_per_line,
                    "precision": str((op_meta or {}).get("precision", "bf16")),
                },
                backend=b, cus=cus,
            )["us"]
        total_lines = max(8, int(math.ceil(total_bytes / LINE_BYTES)))
        raw_ctas = min(cus, max(8, total_lines // 64))
        ctas = _snap_ladder_nearest(raw_ctas, (8, 16, 32, 64, 128, 192, 256, 304), cus)
        waves = 4
        lines_per_wave = max(1, total_lines // (ctas * waves))
        glue_iter_cap = 64 if getattr(self, "strict_layer_trace", False) else 16
        raw_sim_iters = min(lines_per_wave, glue_iter_cap)
        sim_iters = _snap_ladder_le(raw_sim_iters, (1, 2, 4, 8, 16, 32, 64))
        iter_scale = float(total_lines) / float(max(1, ctas * waves * sim_iters))

        key = ("glue_v2", arch, ctas, sim_iters, valu_per_line, self.fidelity, self.no_cal, self._cal_sig)

        def _compute_glue():
            tid = threading.get_ident()
            htr_path = os.path.join(self.tmp_dir, f"glue_{ctas}_{sim_iters}_{valu_per_line}_{tid}.htr")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(f"# Non-AITER Glue Kernel ({tag}): {total_bytes} B\n")
                for c in range(ctas):
                    f.write(f"WG gpu=0 xcd={c % 8} vgprs=48 lds=2048\n")
                    for w in range(waves):
                        f.write("WAVE\n")
                        base_in = 0x10000000 + (c * waves + w) * sim_iters * LINE_BYTES
                        base_out = 0x50000000 + (c * waves + w) * sim_iters * LINE_BYTES
                        f.write(f"LOOP {sim_iters} {LINE_BYTES}\n")
                        f.write(f"LD 0x{base_in:x} 1 0\n")
                        f.write("WAITCNT 0 -1\n")
                        for v in range(valu_per_line):
                            f.write(f"ALU {1 + (v & 3)} 0 {v & 1}\n")
                        f.write(f"ST 0x{base_out:x} 1 1\n")
                        f.write("ENDLOOP\n")
                        f.write("WAITCNT 0 -1\nEXIT\nENDWAVE\n")
                    f.write("ENDWG\n")
            try:
                return self.run_htr(arch, htr_path, progress_label=f"glue:{tag}")
            finally:
                try:
                    os.remove(htr_path)
                except OSError:
                    pass

        base = self._singleflight_eval(key, _compute_glue)
        return base["us"] * iter_scale

    def run_operator(self, arch, op_type, params=None, backend="", cus=304, co_name="", catalog_path=""):
        """
        Synthesize a Layer-1 `.htr` trace for a catalog operator/backend and execute it on the
        microarchitecture model.  Trace instruction mix reflects backend traits (Wave64,
        TileLang/HIP LDS staging, AITER vs Triton VALU/SFU mix) and the operator workload.
        """
        p = dict(params or {})
        ot = str(op_type or "glue").lower().strip()
        b_raw = normalize_backend(backend)
        prec = str(p.get("precision") or p.get("in_precision") or "bf16")
        role = infer_role(ot, prec, p)
        res = resolve_operator_backend(
            role, arch=arch, precision=prec, backend=b_raw, params=p, catalog_path=catalog_path,
        )
        if not b_raw or b_raw == "atom" or b_raw.startswith("atom:"):
            eff_backend = res.get("backend") or "aiter"
        else:
            eff_backend = b_raw
        traits = get_backend_traits(eff_backend)
        if res.get("tile") and not p.get("tile") and not p.get("tile_bm"):
            p["tile"] = list(res["tile"])

        # If caller supplied a real compiled .co for an established family, run real ISA path.
        if co_name and os.path.exists(resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)):
            if ot in ("gemm", "bmm"):
                w = estimate_operator_work(ot if ot != "bmm" else "gemm", p)
                tile = w["tile"] or (128, 128, 128)
                meta = {
                    "op_type": "gemm" if ot == "gemm" else "bmm",
                    "B_heads": int(p.get("B_heads", 1)),
                    "M": int(p.get("M", 1)), "N": int(p.get("N", 128)), "K": int(p.get("K", 128)),
                    "tile_bm": int(p.get("tile_bm", tile[0])),
                    "tile_bn": int(p.get("tile_bn", tile[1])),
                    "precision": prec,
                    "backend": eff_backend,
                    "weight_bpe": w["weight_bpe"], "act_bpe": w["act_bpe"], "out_bpe": w["out_bpe"],
                }
                ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
                k_iters = max(1, int(math.ceil(int(p.get("K", 128)) / float(max(1, int(p.get("tile_bk", tile[2])))))))
                return self.run_real_co(arch, co_name, ctas, max(1, int(p.get("waves", 4))), k_iters,
                                        scale_ctas_cap=int(cus), sharing_mode="gemm-2d", op_meta=meta)

        w = estimate_operator_work(ot, p)
        nbytes = max(128.0, float(w["hbm_bytes"]))
        total_lines = max(8, int(math.ceil(nbytes / LINE_BYTES)))
        cap = max(1, int(cus))
        if p.get("ctas") is not None:
            ctas = max(1, min(cap, int(p["ctas"])))
        else:
            ctas = max(1, min(cap, max(8, total_lines // 64)))
        waves = max(1, int(p.get("waves", traits.get("waves_per_cu", 4))))
        lines_per_wave = max(1, total_lines // (ctas * waves))
        op_iter_cap = 64 if getattr(self, "strict_layer_trace", False) else 16
        sim_iters = max(1, min(lines_per_wave, op_iter_cap))
        iter_scale = float(lines_per_wave) / float(sim_iters)

        waves_total = ctas * waves
        vscale = float(traits.get("valu_scale", 1.0))
        denom = float(max(1, waves_total * lines_per_wave * 64))
        valu_per_iter = int(round(float(w["valu_ops"]) * vscale / denom))
        sfu_per_iter = int(round(float(w["sfu_ops"]) * vscale / denom))
        valu_per_iter = max(0, min(32, valu_per_iter))
        sfu_per_iter = max(0, min(16, sfu_per_iter))

        flops = float(w["flops"])
        mfma_per_iter = 0
        mfma_aux = 3
        if flops > 0.0:
            pnorm = str(w.get("precision", prec)).lower()
            if pnorm in ("fp8", "int8"):
                mfma_aux, mfma_ops = 5, 2.0 * 16 * 16 * 32
            elif pnorm in ("fp4", "fp6") and normalize_arch(arch) == "gfx950":
                mfma_aux, mfma_ops = 9, 2.0 * 16 * 16 * 64
            else:
                mfma_aux, mfma_ops = 3, 2.0 * 16 * 16 * 16
            mfma_per_iter = int(round(flops / float(max(1, waves_total * lines_per_wave)) / mfma_ops))
            mfma_per_iter = max(0, min(16, mfma_per_iter))

        use_lds = bool(traits.get("use_lds", False))
        lds_bytes = int(traits.get("lds_bytes", 0) or 0) if use_lds else 0
        vgprs = 128 if mfma_per_iter > 0 else 48
        key = (
            "op_v1", arch, ot, eff_backend, ctas, waves, sim_iters,
            valu_per_iter, sfu_per_iter, mfma_per_iter, mfma_aux,
            use_lds, lds_bytes, round(iter_scale, 6),
            self.fidelity, self.no_cal, self._cal_sig,
        )

        def _compute_op():
            tid = threading.get_ident()
            tag = hashlib.md5(str(key).encode()).hexdigest()[:10]
            htr_path = os.path.join(self.tmp_dir, f"op_{tag}_{tid}.htr")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(f"# Synthetic {eff_backend} {ot} kernel ({w.get('precision', prec)})\n")
                for c in range(ctas):
                    f.write(f"WG gpu=0 xcd={c % 8} vgprs={vgprs} lds={lds_bytes}\n")
                    for wv in range(waves):
                        f.write("WAVE\n")
                        base_in = 0x10000000 + (c * waves + wv) * sim_iters * LINE_BYTES
                        base_out = 0x50000000 + (c * waves + wv) * sim_iters * LINE_BYTES
                        f.write(f"LOOP {sim_iters} {LINE_BYTES}\n")
                        f.write(f"LD 0x{base_in:x} 1 0\n")
                        f.write("WAITCNT 0 -1\n")
                        if use_lds:
                            f.write("LDS 4 0 -1 -1 r128\n")
                        for v in range(valu_per_iter):
                            f.write(f"ALU {1 + (v & 3)} 0 {v & 1}\n")
                        for s in range(sfu_per_iter):
                            f.write(f"SFU {6 + (s & 3)} 1 -1\n")
                        for m in range(mfma_per_iter):
                            f.write(f"MFMA {mfma_aux} {8 + (m & 3)} 0 1\n")
                        f.write(f"ST 0x{base_out:x} 1 0\n")
                        f.write("ENDLOOP\nWAITCNT 0 -1\nEXIT\nENDWAVE\n")
                    f.write("ENDWG\n")
            try:
                return self.run_htr(arch, htr_path, progress_label=f"{ot}:{eff_backend}")
            finally:
                try:
                    os.remove(htr_path)
                except OSError:
                    pass

        base = self._singleflight_eval(key, _compute_op)
        return {
            "us": round(float(base["us"]) * iter_scale, 3),
            "cycles": int(float(base.get("cycles", 0)) * iter_scale),
        }

    def run_xgmi_comm(
        self,
        multi_arch,
        msg_bytes,
        mode="allreduce",
        num_gpus=8,
        gpus_per_node=8,
        rdma_bw_gbps=None,
        rdma_lat_us=None,
        topk=8,
    ):
        msg_bytes = max(4096, int(msg_bytes))
        gpn = max(1, int(gpus_per_node or 8))
        n_total = max(2, int(num_gpus))
        if mode == "p2p" or n_total > gpn:
            # Multi-node (> gpus_per_node) or inter-node P2P: combine Layer-1 cycle-accurate
            # intra-node xGMI3 simulation with first-principles rail-optimized RDMA/RoCEv2 fabric.
            from .fast_oracle import CalibratedAnalyticCache
            net = CalibratedAnalyticCache()
            if mode in ("p2p", "xgpu_barrier"):
                return net.run_xgmi_comm(
                    multi_arch, msg_bytes, mode=mode, num_gpus=n_total,
                    gpus_per_node=gpn, rdma_bw_gbps=rdma_bw_gbps, rdma_lat_us=rdma_lat_us, topk=topk,
                )
            num_nodes = max(2, int(math.ceil(n_total / float(gpn))))
            intra_g = min(n_total, gpn)
            hw = net._hw(multi_arch)
            rdma_bw, one_way_rdma_us = net._eval_rdma_fabric(hw, num_nodes, rdma_bw_gbps, rdma_lat_us)
            hbm_bw = float(hw["hbm_peak_gbps"]) * float(hw["hbm_stream_eff"])
            log_nodes = max(1.0, math.ceil(math.log2(float(num_nodes))))
            if mode == "allreduce":
                t_intra = self.run_xgmi_comm(multi_arch, msg_bytes, mode="allreduce", num_gpus=intra_g, gpus_per_node=gpn)
                rail_shard = float(msg_bytes) / float(intra_g)
                inter_factor = 2.0 * float(num_nodes - 1) / float(num_nodes)
                t_inter = (
                    2.0 * log_nodes * one_way_rdma_us
                    + (inter_factor * rail_shard / (rdma_bw * 1e3))
                    + (2.0 * rail_shard / (hbm_bw * 1e3))
                )
                return round(t_intra + t_inter, 3)
            # Multi-node hierarchical All-to-All (DeepEP / MoRI-EP):
            f_intra = float(intra_g - 1) / float(n_total - 1)
            f_inter = float(n_total - intra_g) / float(n_total - 1)
            k_tok = max(1, int(topk))
            p_hit_node = 1.0 - math.pow(1.0 - 1.0 / float(num_nodes), float(k_tok))
            gamma = min(1.0, max(1.0 / float(k_tok), p_hit_node / (float(k_tok) / float(num_nodes))))
            s_intra = max(4096, int(round(msg_bytes * (f_intra + f_inter * (float(intra_g - 1) / float(intra_g))))))
            t_intra = self.run_xgmi_comm(multi_arch, s_intra, mode="alltoall", num_gpus=intra_g, gpus_per_node=gpn)
            s_rdma = float(msg_bytes) * f_inter * gamma
            t_rdma = (2.0 * one_way_rdma_us + 0.35 * log_nodes) + (s_rdma / (rdma_bw * 1e3)) + (2.0 * s_rdma / (hbm_bw * 1e3))
            return round(max(t_intra, t_rdma) + 0.25 * min(t_intra, t_rdma), 3)

        n_gpu = max(2, min(8, n_total))
        peers = n_gpu - 1
        bucket = max(4096, ((msg_bytes + 65535) // 65536) * 65536) if msg_bytes > 65536 else msg_bytes
        key = ("comm", multi_arch, mode, n_gpu, bucket, self.fidelity, self.no_cal, self._cal_sig)
        if self.fabric_topology:
            key = key + ("fabric_topology_v1",)

        def _compute_comm():
            tid = threading.get_ident()
            htr_path = os.path.join(self.tmp_dir, f"comm_{mode}_g{n_gpu}_{bucket}_{tid}.htr")
            waves_per_wg = 4
            lines_per_op = 4
            bytes_per_op = lines_per_op * LINE_BYTES

            if mode == "allreduce" and bucket <= 512 * 1024:
                cus_per_gpu = 32 if bucket <= 256 * 1024 else 48
                total_ops = max(1, (bucket + bytes_per_op - 1) // bytes_per_op)
                ops_per_wave = max(1, (total_ops + cus_per_gpu * waves_per_wg - 1) // (cus_per_gpu * waves_per_wg))
                with open(htr_path, "w", encoding="utf-8") as f:
                    f.write(f"# Custom OneShot P2P AllReduce ({n_gpu} GPUs, {bucket} B)\n")
                    for src in range(n_gpu):
                        lbase = (src << GPU_SHIFT) + 0x10000000
                        for u in range(cus_per_gpu):
                            f.write(f"WG gpu={src} xcd={u % 8} vgprs=48 lds=0\n")
                            for w in range(waves_per_wg):
                                f.write("WAVE\n")
                                w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                                if w == 0 and u < peers:
                                    peer = (src + 1 + u) % n_gpu
                                    f.write(f"ATOMIC 0x{(peer << GPU_SHIFT) + 0x10000 + src * 128:x} 1 sc1\n")
                                    f.write("WAITCNT 0 -1\n")
                                f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                                f.write(f"LD 0x{lbase + w_off:x} {lines_per_op} sc0\n")
                                for p in range(1, n_gpu):
                                    peer = (src + p) % n_gpu
                                    f.write(f"LD 0x{(peer << GPU_SHIFT) + 0x10000000 + w_off:x} {lines_per_op} sc0\n")
                                f.write("WAITCNT 4 -1\nALU\nALU\n")
                                f.write(f"ST 0x{lbase + 0x08000000 + w_off:x} {lines_per_op}\n")
                                f.write("ENDLOOP\nWAITCNT 0 -1\nEXIT\nENDWAVE\n")
                            f.write("ENDWG\n")
            elif mode == "xgpu_barrier":
                wgs_per_gpu = 32
                with open(htr_path, "w", encoding="utf-8") as f:
                    f.write(f"# {n_gpu}-GPU xGMI3 grid_sync + XGpuSync Epoch Barrier (barrier.cuh)\n")
                    for src in range(n_gpu):
                        lbar = (src << GPU_SHIFT) + 0x00020000
                        for u in range(wgs_per_gpu):
                            f.write(f"WG gpu={src} xcd={u % 8} vgprs=48 lds=0\n")
                            for w in range(waves_per_wg):
                                f.write("WAVE\n")
                                if w == 0:
                                    f.write(f"ATOMIC 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                    f.write(f"LD 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                    if u == 0:
                                        for p in range(1, n_gpu):
                                            peer = (src + p) % n_gpu
                                            f.write(f"ST 0x{(peer << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\n")
                                        f.write("WAITCNT 0 -1\n")
                                    peer = (src + 1 + (u % peers)) % n_gpu
                                    f.write(f"LD 0x{(peer << GPU_SHIFT) + 0x00030000 + peer * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                f.write("EXIT\nENDWAVE\n")
                            f.write("ENDWG\n")
            elif mode in ("petit_direct_push", "petit_combine_sync"):
                per_peer_bytes = max(bytes_per_op, bucket // peers)
                cus_per_peer = 4 if per_peer_bytes <= 1024 * 1024 else 8
                ops_peer = max(1, (per_peer_bytes + bytes_per_op - 1) // bytes_per_op)
                ops_per_wave = max(1, (ops_peer + cus_per_peer * waves_per_wg - 1) // (cus_per_peer * waves_per_wg))
                with open(htr_path, "w", encoding="utf-8") as f:
                    f.write(f"# {n_gpu}-GPU xGMI3 {mode} ({bucket} B, {per_peer_bytes} B/peer)\n")
                    for src in range(n_gpu):
                        lbar = (src << GPU_SHIFT) + 0x00020000
                        for dst in range(n_gpu):
                            if dst == src:
                                continue
                            rbase = (dst << GPU_SHIFT) + (src << 26)
                            rticket = (dst << GPU_SHIFT) + 0x00040000 + src * 128
                            for u in range(cus_per_peer):
                                f.write(f"WG gpu={src} xcd={(dst + u) % 8} vgprs=48 lds=0\n")
                                for w in range(waves_per_wg):
                                    f.write("WAVE\n")
                                    w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                                    f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                                    f.write(f"ST 0x{rbase + w_off:x} {lines_per_op} sc1\nWAITCNT 4 -1\n")
                                    f.write("ENDLOOP\nWAITCNT 0 -1\n")
                                    if w == 0:
                                        if mode == "petit_direct_push":
                                            f.write(f"ATOMIC 0x{rticket:x} 1 sc1\nWAITCNT 0 -1\n")
                                            f.write(f"LD 0x{(src << GPU_SHIFT) + 0x00040000 + dst * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                        else:
                                            f.write(f"ATOMIC 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                            f.write(f"ST 0x{(dst << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                            f.write(f"LD 0x{(dst << GPU_SHIFT) + 0x00030000 + dst * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                    f.write("EXIT\nENDWAVE\n")
                                f.write("ENDWG\n")
            else:
                if mode == "allreduce":
                    per_peer_bytes = max(bytes_per_op, (bucket * 2) // n_gpu)
                else:
                    # msg_bytes is already the (N-1)/N remote all-to-all volume distributed across (N-1) peers
                    per_peer_bytes = max(bytes_per_op, bucket // peers)
                cus_per_peer = 4 if per_peer_bytes <= 1024 * 1024 else 8
                ops_peer = max(1, (per_peer_bytes + bytes_per_op - 1) // bytes_per_op)
                ops_per_wave = max(1, (ops_peer + cus_per_peer * waves_per_wg - 1) // (cus_per_peer * waves_per_wg))
                with open(htr_path, "w", encoding="utf-8") as f:
                    f.write(f"# {n_gpu}-GPU xGMI3 {mode} ({bucket} B, {per_peer_bytes} B/peer)\n")
                    for src in range(n_gpu):
                        lbar = (src << GPU_SHIFT) + 0x00020000
                        for dst in range(n_gpu):
                            if dst == src:
                                continue
                            rbase = (dst << GPU_SHIFT) + (src << 26)
                            for u in range(cus_per_peer):
                                f.write(f"WG gpu={src} xcd={(dst + u) % 8} vgprs=48 lds=0\n")
                                for w in range(waves_per_wg):
                                    f.write("WAVE\n")
                                    w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                                    f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                                    f.write(f"ST 0x{rbase + w_off:x} {lines_per_op} sc0\nWAITCNT 4 -1\n")
                                    f.write("ENDLOOP\nWAITCNT 0 -1\n")
                                    if w == 0 and u == 0:
                                        f.write(f"ATOMIC 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                        f.write(f"ST 0x{(dst << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                    f.write("EXIT\nENDWAVE\n")
                                f.write("ENDWG\n")

            try:
                return self.run_htr(
                    multi_arch,
                    htr_path,
                    threads_override=self.comm_threads,
                    progress_label=f"xgmi:{mode}({n_gpu}g)",
                    fabric_topology=True,
                )
            finally:
                try:
                    os.remove(htr_path)
                except OSError:
                    pass

        res = self._singleflight_eval(key, _compute_comm)
        return res["us"]
