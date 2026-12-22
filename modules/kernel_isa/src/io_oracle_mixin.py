"""
modules/kernel_isa/src/io_oracle_mixin.py — Shared L2-io / L1-memio / Co-Sim / DI mixin
for both `CalibratedAnalyticCache` (fast) and `KernelSimCache` (cycle) OperatorOracles.

Implements:
  - R-01: Closed-loop L2-io (`flow`/`packet`) collective evaluation & Co-Sim overlap
  - R-03: Custom hardware override JSON forwarding (`arch_override_json`)
  - R-05: Dynamic address trace path (`addrstream_path`)
  - R-09: Dependency-injected helper methods (`get_gpu_config`, `resolve_operator_backend`,
          `resolve_tag_role`, `infer_role`) so Layer 4 (`modules/serving`) never imports
          `modules.kernel_isa` directly.
"""
from __future__ import annotations

import json
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from .gpu_registry import get_gpu_config as _registry_get_gpu_config
from .op_catalog import (
    infer_role as _catalog_infer_role,
    resolve_operator_backend as _catalog_resolve_operator_backend,
    resolve_tag_role as _catalog_resolve_tag_role,
)


def _normalize_topo_arch(arch: str) -> str:
    s = str(arch or "").lower().strip()
    if "355" in s or "950" in s:
        return "mi355x"
    if "350" in s:
        return "mi350x"
    if "325" in s:
        return "mi325x"
    return "mi300x"


def _bucket_bytes(msg_bytes: int) -> int:
    b = max(1, int(msg_bytes))
    if b <= 65536:
        return b
    return ((b + 4095) // 4096) * 4096


def _bucket_tokens(tok: int) -> int:
    t = max(1, int(tok))
    if t <= 64:
        return t
    if t <= 512:
        return ((t + 31) // 32) * 32
    return ((t + 127) // 128) * 128


class L2IoCoSimMixin:
    """Mixin adding die-aware L2-io, L1-memio Co-Sim, and L4 DI helpers to OperatorOracle."""

    def _init_io_cosim(
        self,
        *,
        io_mode: str = "scalar",
        io_algo: str = "auto",
        enable_cosim: bool = False,
        fabric_topology: bool = False,
        system_topology: Any = None,
        arch_override_json: str = "",
        addrstream_path: str = "",
    ) -> None:
        m = str(io_mode or "scalar").lower().strip()
        if m not in ("scalar", "flow", "packet", "microarch"):
            m = "scalar"
        self.io_mode = m
        self.io_algo = str(io_algo or "auto").lower().strip() or "auto"
        self.enable_cosim = bool(enable_cosim)
        self.fabric_topology = bool(fabric_topology)
        self._system_topology = system_topology
        self.arch_override_json = str(
            arch_override_json or os.environ.get("HSIM_CUSTOM_HW_JSON", "") or ""
        ).strip()
        self.addrstream_path = str(
            addrstream_path or os.environ.get("HSIM_ADDRSTREAM_JSON", "") or ""
        ).strip()

        self._io_lock = threading.Lock()
        self._io_topo_cache: Dict[Tuple[Any, ...], Any] = {}
        self._io_eng_cache: Dict[Tuple[Any, ...], Any] = {}
        self._io_comm_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._cosim_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._microarch_io_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        self.io_comm_calls = 0
        self.io_comm_hits = 0
        self.microarch_io_calls = 0
        self.microarch_io_hits = 0
        self.cosim_calls = 0
        self.cosim_hits = 0
        self.exposed_io_us_total = 0.0
        self.cosim_overlap_us_total = 0.0
        self._last_io_bottlenecks: List[str] = []
        self._last_topology_name: str = ""
        self._last_microarch_io: Dict[str, Any] = {}

    def _resolve_io_topology(
        self,
        multi_arch: str,
        num_gpus: int,
        gpus_per_node: int = 8,
    ):
        from contracts import build_system_topology

        n_gpu = max(1, int(num_gpus))
        gpn = max(1, min(8, int(gpus_per_node or 8)))
        arch_key = _normalize_topo_arch(multi_arch)

        topo = getattr(self, "_system_topology", None)
        if (
            topo is not None
            and int(getattr(topo, "gpus", 0)) == n_gpu
            and int(getattr(topo, "gpus_per_node", 0)) == gpn
        ):
            self._last_topology_name = str(getattr(topo, "name", ""))
            return topo

        nodes = max(1, int(math.ceil(n_gpu / float(gpn))))
        key = (arch_key, n_gpu, nodes, gpn)
        with self._io_lock:
            hit = self._io_topo_cache.get(key)
        if hit is not None:
            self._last_topology_name = str(getattr(hit, "name", ""))
            return hit

        built = build_system_topology(
            arch=arch_key,
            gpus=n_gpu,
            nodes=nodes,
            gpus_per_node=gpn,
        )
        with self._io_lock:
            self._io_topo_cache[key] = built
        self._last_topology_name = str(getattr(built, "name", ""))
        return built

    def _get_io_engine(self, topo, fidelity: str):
        from modules.kernel_isa.src.l2_io.engine import L2IoEngine

        key = (str(getattr(topo, "name", "")), str(fidelity))
        with self._io_lock:
            eng = self._io_eng_cache.get(key)
        if eng is None:
            eng = L2IoEngine(topology=topo, fidelity=fidelity)
            with self._io_lock:
                self._io_eng_cache[key] = eng
        return eng

    def _eval_microarch_io(
        self,
        arch_key: str,
        coll_mode: str,
        n_gpu: int,
        msg_b: int,
        topk: int,
        meta_dict: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Run (or fetch cached) C++ Scale-Up IO microarch simulation (NUNA/SDMA/routing skew/Shadow Sync)."""
        if coll_mode not in ("alltoall", "allreduce"):
            return None
        hw_id = "cdna4_mi355x_xgmi" if arch_key in ("mi355x", "mi350x") else "cdna3_mi300x_xgmi"
        kpath = "mori_ep_staged" if coll_mode == "alltoall" else "custom_allreduce_1stage"
        hidden_dim = int(meta_dict.get("hidden_dim") or 7168)
        num_experts = int(meta_dict.get("num_experts") or 256)
        dtype = "fp8" if "fp8" in str(meta_dict.get("dtype") or "bf16").lower() else "bf16"
        eplb_on = bool(meta_dict.get("eplb_enabled", False))
        elem_b = 1 if dtype == "fp8" else 2
        raw_tok = int(
            meta_dict.get("tokens_per_rank")
            or max(1, msg_b // max(1, hidden_dim * max(1, topk) * elem_b))
        )
        tok_bucket = _bucket_tokens(raw_tok)
        m_key = (hw_id, kpath, n_gpu, tok_bucket, hidden_dim, num_experts, topk, dtype, eplb_on)
        with self._io_lock:
            cached_m = self._microarch_io_cache.get(m_key)
            if cached_m is not None:
                self.microarch_io_hits += 1
                return dict(cached_m)

        from modules.kernel_isa.src.io_modeling_studio import IoStudyConfig, _run_one_microarch_case

        io_cfg = IoStudyConfig.from_dict({
            "hardware_id": hw_id,
            "kernel_path": kpath,
            "phase": "decode" if tok_bucket <= 128 else "prefill",
            "transport": "lsa",
            "num_ranks": n_gpu,
            "num_experts": num_experts,
            "top_k": max(1, topk),
            "tokens_per_rank": tok_bucket,
            "hidden_dim": hidden_dim,
            "dtype": dtype,
            "routing_dist": "hot_experts" if coll_mode == "alltoall" else "uniform",
            "eplb_enabled": eplb_on,
            "address_port_hash": "nuna_locality_aware",
            "cu_placement": "xcd_striped",
        })
        eff_threads = int(getattr(self, "threads", 0) or 0)
        sim_full = _run_one_microarch_case(
            io_cfg, sim_scale="fast", max_ranks=min(n_gpu, 4), fidelity="fast", threads=eff_threads
        )
        full_wall = float(sim_full.get("wall_us") or 0.0)
        zero_wall = 0.0
        if kpath == "mori_ep_staged":
            sim_zero = _run_one_microarch_case(
                io_cfg,
                sim_scale="fast",
                max_ranks=min(n_gpu, 4),
                fidelity="fast",
                threads=eff_threads,
                extra_cli_args=["--zero-io-limit", "1"],
            )
            zero_wall = float(sim_zero.get("wall_us") or 0.0)
        pure_io_us = max(0.0, full_wall - zero_wall) if kpath == "mori_ep_staged" else full_wall
        rec = {
            "hardware_id": hw_id,
            "kernel_path": kpath,
            "tokens_bucket": tok_bucket,
            "cycles": int(sim_full.get("cycles") or 0),
            "wall_us": round(full_wall, 4),
            "zero_io_wall_us": round(zero_wall, 4),
            "pure_io_us": round(pure_io_us, 4),
            "stalls": dict(sim_full.get("stalls") or {}),
            "fabric_telemetry": dict(sim_full.get("fabric_telemetry") or {}),
        }
        with self._io_lock:
            self.microarch_io_calls += 1
            self._last_microarch_io = rec
            self._microarch_io_cache[m_key] = rec
        return dict(rec)

    def run_collective_io(
        self,
        multi_arch: str,
        msg_bytes: int,
        mode: str = "allreduce",
        num_gpus: int = 8,
        gpus_per_node: int = 8,
        *,
        algo: Optional[str] = None,
        fidelity_override: Optional[str] = None,
        participants: Optional[List[int]] = None,
        protocol: str = "auto",
        compute_us: float = 0.0,
        overlap: bool = False,
        rdma_bw_gbps: Optional[float] = None,
        rdma_lat_us: Optional[float] = None,
        topk: int = 8,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate collective/P2P communication via scalar or die-aware L2-io/L1-memio/microarch engine."""
        fid = str(fidelity_override or getattr(self, "io_mode", "scalar") or "scalar").lower().strip()
        if fid not in ("scalar", "flow", "packet", "microarch"):
            fid = "scalar"
        eff_algo = str(algo or getattr(self, "io_algo", "auto") or "auto").lower().strip()
        n_gpu = max(2, int(num_gpus))
        gpn = max(1, int(gpus_per_node or 8))
        msg_b = max(1, int(msg_bytes))

        if fid == "scalar" and str(mode).lower() != "pd_kv_transfer":
            us = float(
                self.run_xgmi_comm(
                    multi_arch,
                    msg_b,
                    mode=mode,
                    num_gpus=n_gpu,
                    gpus_per_node=gpn,
                    rdma_bw_gbps=rdma_bw_gbps,
                    rdma_lat_us=rdma_lat_us,
                    topk=topk,
                )
            )
            eff_bw = (float(msg_b) / (us * 1e3)) if us > 0.0 else 0.0
            return {
                "us": round(us, 4),
                "makespan_us": round(us, 4),
                "total_us": round(us, 4),
                "exposed_io_us": round(us, 4),
                "latency_p50_us": round(us, 4),
                "latency_p99_us": round(us, 4),
                "eff_bw_gbs": round(eff_bw, 2),
                "mode": str(mode),
                "algo": "scalar",
                "fidelity": "scalar",
                "topology": f"{_normalize_topo_arch(multi_arch)}-{n_gpu}g",
                "topology_summary": {"gpus": n_gpu, "gpus_per_node": gpn},
                "top_links": [],
                "link_metrics": [],
                "die_metrics": [],
                "bottlenecks": [],
            }

        eff_fid = "flow" if fid == "scalar" else ("packet" if fid == "microarch" else fid)
        coll_map = {
            "p2p": "sendrecv",
            "xgpu_barrier": "barrier",
            "petit_direct_push": "alltoall",
            "petit_combine_sync": "alltoall",
        }
        coll_mode = coll_map.get(str(mode).lower(), str(mode).lower())
        parts = list(participants) if participants is not None else (
            [0, n_gpu - 1] if coll_mode == "sendrecv" else list(range(n_gpu))
        )
        meta_dict = dict(metadata or {})
        meta_sig = json.dumps(meta_dict, sort_keys=True, default=str) if meta_dict else ""
        b_key = _bucket_bytes(msg_b)
        arch_key = _normalize_topo_arch(multi_arch)
        cache_key = (
            "io_v1", arch_key, coll_mode, n_gpu, gpn, b_key, eff_algo, eff_fid,
            tuple(parts), str(protocol), round(float(compute_us or 0.0), 2),
            bool(overlap), int(topk), meta_sig,
        )

        with self._io_lock:
            cached = self._io_comm_cache.get(cache_key)
            if cached is not None:
                self.io_comm_hits += 1
                return dict(cached)

        topo = self._resolve_io_topology(multi_arch, num_gpus=n_gpu, gpus_per_node=gpn)
        eng = self._get_io_engine(topo, eff_fid)
        rep = eng.evaluate(
            coll_mode,
            msg_b,
            participants=parts,
            algo=eff_algo,
            protocol=str(protocol or "auto"),
            topk=int(topk),
            compute_us=float(compute_us or 0.0),
            overlap=bool(overlap),
            metadata=meta_dict,
        )
        rep_meta = rep.get("metadata", {}) or {}
        makespan_us = float(rep_meta.get("io_makespan_us", rep.get("total_us", 0.0)) or 0.0)
        total_us = float(rep.get("total_us", makespan_us) or makespan_us)
        exposed_us = float(rep.get("exposed_io_us", makespan_us) or 0.0)
        link_metrics = list(rep.get("link_metrics", []) or [])
        bottlenecks = list(rep.get("bottlenecks", []) or [])
        eff_fid_out = str(rep.get("fidelity", eff_fid))
        microarch_meta: Optional[Dict[str, Any]] = None
        if fid == "microarch" and n_gpu <= gpn and coll_mode in ("alltoall", "allreduce"):
            try:
                m_io = self._eval_microarch_io(arch_key, coll_mode, n_gpu, msg_b, int(topk), meta_dict)
                if m_io is not None:
                    phase_tag = str(meta_dict.get("phase") or "dispatch").lower()
                    phase_share = (0.55 if phase_tag == "dispatch" else 0.45) if coll_mode == "alltoall" else 1.0
                    phase_io_us = float(m_io["pure_io_us"]) * phase_share
                    eff_us = max(makespan_us, phase_io_us)
                    packet_us = makespan_us
                    delta_us = eff_us - makespan_us
                    makespan_us = eff_us
                    total_us = max(eff_us, total_us + max(0.0, delta_us))
                    exposed_us = max(eff_us, exposed_us + max(0.0, delta_us))
                    eff_fid_out = "microarch"
                    microarch_meta = {
                        **m_io,
                        "phase": phase_tag,
                        "phase_io_us": round(phase_io_us, 4),
                        "packet_us": round(packet_us, 4),
                    }
            except Exception:
                pass
        if microarch_meta is not None:
            rep_meta = {**rep_meta, "microarch_io": microarch_meta}
        eff_bw = (float(msg_b) / (makespan_us * 1e3)) if makespan_us > 0.0 else 0.0

        out = {
            "us": round(makespan_us, 4),
            "makespan_us": round(makespan_us, 4),
            "total_us": round(total_us, 4),
            "exposed_io_us": round(exposed_us, 4),
            "latency_p50_us": round(float(rep.get("latency_p50_us", makespan_us) or 0.0), 4),
            "latency_p99_us": round(float(rep.get("latency_p99_us", makespan_us) or 0.0), 4),
            "eff_bw_gbs": round(eff_bw, 2),
            "mode": str(mode),
            "algo": str(rep_meta.get("algo", eff_algo)),
            "fidelity": eff_fid_out,
            "topology": str(getattr(topo, "name", f"{arch_key}-{n_gpu}g")),
            "topology_summary": topo.summary() if hasattr(topo, "summary") else {"gpus": n_gpu, "gpus_per_node": gpn},
            "top_links": link_metrics[:6],
            "link_metrics": link_metrics,
            "die_metrics": list(rep.get("die_metrics", []) or [])[:8],
            "bottlenecks": bottlenecks,
            "phases_us": list(rep.get("phases_us", []) or []),
            "metadata": rep_meta,
        }
        with self._io_lock:
            self.io_comm_calls += 1
            self.exposed_io_us_total += exposed_us
            if bottlenecks:
                self._last_io_bottlenecks = bottlenecks[:5]
            self._io_comm_cache[cache_key] = out
        return dict(out)

    def run_step_cosim(
        self,
        multi_arch: str,
        compute_us: float,
        msg_bytes: int,
        mode: str = "alltoall",
        num_gpus: int = 8,
        gpus_per_node: int = 8,
        *,
        algo: Optional[str] = None,
        topk: int = 8,
        rdma_bw_gbps: Optional[float] = None,
        rdma_lat_us: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Joint compute/communication timeline overlap via `modules.microarch.python.cosim`."""
        c_us = max(0.0, float(compute_us or 0.0))
        msg_b = max(0, int(msg_bytes or 0))
        if msg_b <= 0:
            return {
                "total_us": round(c_us, 4),
                "compute_busy_us": round(c_us, 4),
                "comm_active_us": 0.0,
                "overlap_us": 0.0,
                "comm_exposed_us": 0.0,
                "serial_us": round(c_us, 4),
                "speedup": 1.0,
                "engine": "noop",
                "bottlenecks": [],
            }

        eff_algo = str(algo or getattr(self, "io_algo", "auto") or "auto").lower().strip()
        n_gpu = max(2, int(num_gpus))
        gpn = max(1, int(gpus_per_node or 8))
        if not getattr(self, "enable_cosim", False):
            comm = self.run_collective_io(
                multi_arch, msg_b, mode=mode, num_gpus=n_gpu, gpus_per_node=gpn,
                algo=eff_algo, topk=topk, rdma_bw_gbps=rdma_bw_gbps, rdma_lat_us=rdma_lat_us,
            )
            comm_us = float(comm["us"])
            tot = max(c_us, comm_us)
            ov = min(c_us, comm_us)
            serial = c_us + comm_us
            return {
                "total_us": round(tot, 4),
                "compute_busy_us": round(c_us, 4),
                "comm_active_us": round(comm_us, 4),
                "overlap_us": round(ov, 4),
                "comm_exposed_us": round(max(0.0, tot - c_us), 4),
                "serial_us": round(serial, 4),
                "speedup": round(serial / max(1e-6, tot), 3),
                "engine": "analytic_max",
                "bottlenecks": list(comm.get("bottlenecks", [])),
            }

        from contracts import FabricMessageStream
        from modules.kernel_isa.src.l2_io.collectives import plan_collective
        from modules.microarch.python.cosim import simulate_cosim

        arch_key = _normalize_topo_arch(multi_arch)
        coll_map = {
            "p2p": "sendrecv",
            "xgpu_barrier": "barrier",
            "petit_direct_push": "alltoall",
            "petit_combine_sync": "alltoall",
        }
        coll_mode = coll_map.get(str(mode).lower(), str(mode).lower())
        fab_fid = "packet" if getattr(self, "io_mode", "scalar") == "packet" else "flow"
        cache_key = (
            "cosim_v1", arch_key, coll_mode, n_gpu, gpn, round(c_us, 2),
            _bucket_bytes(msg_b), eff_algo, fab_fid, int(topk),
        )
        with self._io_lock:
            cached = self._cosim_cache.get(cache_key)
            if cached is not None:
                self.cosim_hits += 1
                return dict(cached)

        topo = self._resolve_io_topology(multi_arch, num_gpus=n_gpu, gpus_per_node=gpn)
        participants = [0, n_gpu - 1] if coll_mode == "sendrecv" else list(range(n_gpu))
        comm_op, plan = plan_collective(
            topo, coll_mode, msg_b, participants=participants, algo=eff_algo, topk=int(topk),
        )
        msgs = []
        for ph in plan:
            msgs.extend(ph.get("messages", []))
        stream = FabricMessageStream(comm_ops=[comm_op], messages=msgs)
        tasks = [
            {
                "task_id": f"step:gpu{g}",
                "gpu": int(g),
                "duration_us": round(c_us, 6),
                "depends_on": [],
                "flows_start": [],
                "flows_end": [],
            }
            for g in participants
        ]
        res = simulate_cosim(
            topo,
            compute_tasks=tasks,
            fabric_stream=stream,
            flow_launch="with_compute",
            fabric_fidelity=fab_fid,
            backend="python",
        )
        out = {
            "total_us": round(float(res.get("total_us", c_us) or c_us), 4),
            "compute_busy_us": round(float(res.get("compute_busy_us", c_us) or c_us), 4),
            "comm_active_us": round(float(res.get("comm_active_us", 0.0) or 0.0), 4),
            "overlap_us": round(float(res.get("overlap_us", 0.0) or 0.0), 4),
            "comm_exposed_us": round(float(res.get("comm_exposed_us", 0.0) or 0.0), 4),
            "serial_us": round(float(res.get("serial_us", c_us) or c_us), 4),
            "speedup": round(float(res.get("speedup", 1.0) or 1.0), 3),
            "engine": str(res.get("engine", "cosim_python")),
            "bottlenecks": list(res.get("bottlenecks", []) or [])[:5],
        }
        with self._io_lock:
            self.cosim_calls += 1
            self.cosim_overlap_us_total += out["overlap_us"]
            self._cosim_cache[cache_key] = out
        return dict(out)

    # ------------------------------------------------------------------
    # R-09: Dependency-injected helpers so Layer 4 has zero direct imports
    # from `modules.kernel_isa`.
    # ------------------------------------------------------------------
    def get_gpu_config(self, gpu_key: str, eff_gpus: Optional[int] = None) -> Dict[str, Any]:
        return _registry_get_gpu_config(gpu_key, eff_gpus=eff_gpus)

    def resolve_operator_backend(
        self,
        role: str,
        arch: str,
        precision: str = "bf16",
        profile: Optional[Dict[str, Any]] = None,
        backend: str = "",
        params: Optional[Dict[str, Any]] = None,
        catalog_path: str = "",
    ) -> Dict[str, Any]:
        return _catalog_resolve_operator_backend(
            role,
            arch=arch,
            precision=precision,
            profile=profile,
            backend=backend,
            params=params,
            catalog_path=catalog_path,
        )

    def resolve_tag_role(self, tag: str) -> Tuple[str, str]:
        return _catalog_resolve_tag_role(tag)

    def infer_role(
        self,
        op_type: str,
        precision: str = "bf16",
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        return _catalog_infer_role(op_type, precision, params)

    def io_telemetry_summary(self) -> Dict[str, Any]:
        summary = {
            "io_mode": getattr(self, "io_mode", "scalar"),
            "io_algo": getattr(self, "io_algo", "auto"),
            "enable_cosim": bool(getattr(self, "enable_cosim", False)),
            "fabric_topology": bool(getattr(self, "fabric_topology", False)),
            "io_comm_calls": int(getattr(self, "io_comm_calls", 0)),
            "io_comm_hits": int(getattr(self, "io_comm_hits", 0)),
            "microarch_io_calls": int(getattr(self, "microarch_io_calls", 0)),
            "microarch_io_hits": int(getattr(self, "microarch_io_hits", 0)),
            "cosim_calls": int(getattr(self, "cosim_calls", 0)),
            "cosim_hits": int(getattr(self, "cosim_hits", 0)),
            "exposed_io_us_total": round(float(getattr(self, "exposed_io_us_total", 0.0)), 3),
            "cosim_overlap_us_total": round(float(getattr(self, "cosim_overlap_us_total", 0.0)), 3),
            "topology": getattr(self, "_last_topology_name", ""),
            "top_bottlenecks": list(getattr(self, "_last_io_bottlenecks", [])),
        }
        last_m = getattr(self, "_last_microarch_io", None)
        if last_m:
            summary["last_microarch_io"] = dict(last_m)
        return summary
