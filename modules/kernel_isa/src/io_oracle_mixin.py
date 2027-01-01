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

from collections import OrderedDict
import hashlib
import json
import math
import os
import shutil
import threading
import time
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


def _dtype_bytes(dtype_str: str) -> float:
    s = str(dtype_str or "bf16").lower().strip()
    if "fp4" in s or "int4" in s or "nvfp4" in s:
        return 0.5
    if "blockwise" in s:
        return 1.008
    if "fp8" in s or "int8" in s:
        return 1.0
    if "fp32" in s:
        return 4.0
    return 2.0


def _packet_framing_overhead_frac(link_kind: str, mtu_bytes: int = 0) -> float:
    """Link-layer flit/header framing fraction not billed by fluid byte-rate flow mode."""
    k = str(link_kind or "").lower()
    if "xgmi" in k:
        hdr, default_mtu = 8.0, 128.0
    elif "nvlink" in k:
        hdr, default_mtu = 12.0, 256.0
    elif "pcie" in k:
        hdr, default_mtu = 24.0, 256.0
    elif "rdma" in k or "roce" in k or "ib" in k or "nic" in k:
        hdr, default_mtu = 58.0, 4096.0
    else:
        hdr, default_mtu = 8.0, 256.0
    eff_mtu = float(mtu_bytes) if int(mtu_bytes or 0) > 0 else default_mtu
    return min(0.25, hdr / max(32.0, eff_mtu))


def _resolve_comm_policy_from_store(
    ks: Any,
    default_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve SDMA and collective protocol thresholds from `KernelStore.lookup_comm_micro_mechanisms()`.

    Reads:
      - `sdma.enabled_default`
      - `sdma.min_bytes_threshold`
      - `sdma.engines_per_gpu`
      - `collectives.protocol_thresholds.ll_max_bytes`
      - `collectives.protocol_thresholds.ll128_max_bytes`

    Records structured disclosure(s) whenever any field falls back to defaults.
    """
    from contracts import execution_disclosure

    dc = dict(default_cfg or {})
    defaults = {
        "sdma_enabled": bool(dc.get("sdma_enabled", False)),
        "sdma_min_bytes": int(dc.get("sdma_min_bytes", 16384) or 16384),
        "sdma_engines_per_gpu": int(dc.get("sdma_engines_per_gpu", 16) or 16),
        "ll_max_bytes": int(dc.get("ll_max_bytes", 65536) or 65536),
        "ll128_max_bytes": int(dc.get("ll128_max_bytes", 524288) or 524288),
    }

    cm: Dict[str, Any] = {}
    if ks is not None and hasattr(ks, "lookup_comm_micro_mechanisms"):
        try:
            raw_cm = ks.lookup_comm_micro_mechanisms()
            if isinstance(raw_cm, dict):
                cm = raw_cm
        except Exception:
            cm = {}

    sdma_sec = cm.get("sdma") if isinstance(cm.get("sdma"), dict) else {}
    coll_sec = cm.get("collectives") if isinstance(cm.get("collectives"), dict) else {}
    proto_sec = (
        coll_sec.get("protocol_thresholds")
        if isinstance(coll_sec.get("protocol_thresholds"), dict)
        else {}
    )

    fallback_fields: List[str] = []
    if "enabled_default" in sdma_sec and sdma_sec.get("enabled_default") is not None:
        sdma_enabled = bool(sdma_sec.get("enabled_default"))
    else:
        sdma_enabled = defaults["sdma_enabled"]
        fallback_fields.append("sdma.enabled_default")

    def _pos_int(d: Dict[str, Any], key: str, fallback: int, label: str) -> int:
        val = d.get(key)
        if val is None or isinstance(val, bool):
            fallback_fields.append(label)
            return fallback
        try:
            iv = int(val)
            if iv > 0:
                return iv
        except (TypeError, ValueError):
            pass
        fallback_fields.append(label)
        return fallback

    sdma_min_bytes = _pos_int(sdma_sec, "min_bytes_threshold", defaults["sdma_min_bytes"], "sdma.min_bytes_threshold")
    sdma_engines_per_gpu = _pos_int(sdma_sec, "engines_per_gpu", defaults["sdma_engines_per_gpu"], "sdma.engines_per_gpu")
    ll_max_bytes = _pos_int(proto_sec, "ll_max_bytes", defaults["ll_max_bytes"], "collectives.protocol_thresholds.ll_max_bytes")
    ll128_max_bytes = _pos_int(
        proto_sec, "ll128_max_bytes", defaults["ll128_max_bytes"], "collectives.protocol_thresholds.ll128_max_bytes"
    )
    if ll128_max_bytes < ll_max_bytes:
        ll128_max_bytes = ll_max_bytes

    disclosures: List[Dict[str, Any]] = []
    if not fallback_fields:
        source = "kernel_store"
    elif len(fallback_fields) == 5:
        source = "default_fallback"
        disclosures.append(execution_disclosure(
            "L2",
            "l2.comm_policy_default_fallback",
            "fallback",
            "KernelStore missing comm_micro_mechanisms; using default SDMA and collective protocol thresholds.",
            severity="info",
            direction="uncertain",
            affects=["sdma_transport_selection", "collective_protocol_tier"],
            quantification={"fallback_fields": fallback_fields},
            source="io_oracle_mixin._resolve_comm_policy_from_store",
        ))
    else:
        source = "partial_fallback"
        disclosures.append(execution_disclosure(
            "L2",
            "l2.comm_policy_partial_fallback",
            "fallback",
            f"KernelStore missing comm_micro_mechanisms fields {fallback_fields}; using defaults for missing keys.",
            severity="info",
            direction="uncertain",
            affects=["sdma_transport_selection", "collective_protocol_tier"],
            quantification={"fallback_fields": fallback_fields},
            source="io_oracle_mixin._resolve_comm_policy_from_store",
        ))

    return {
        "sdma_enabled": sdma_enabled,
        "sdma_min_bytes": sdma_min_bytes,
        "sdma_engines_per_gpu": sdma_engines_per_gpu,
        "ll_max_bytes": ll_max_bytes,
        "ll128_max_bytes": ll128_max_bytes,
        "source": source,
        "fallback_fields": fallback_fields,
        "disclosures": disclosures,
    }


def _select_transport_and_protocol(
    policy: Dict[str, Any],
    msg_bytes: int,
    requested_protocol: str = "auto",
) -> Tuple[str, str]:
    """Select `(transport, protocol_tier)` using resolved SDMA and collective thresholds."""
    b = max(1, int(msg_bytes or 1))
    use_sdma = bool(policy.get("sdma_enabled", False)) and b >= int(policy.get("sdma_min_bytes", 16384))
    transport = "sdma" if use_sdma else "lsa"
    req_p = str(requested_protocol or "auto").lower().strip()
    if req_p and req_p != "auto":
        return transport, req_p
    ll_max = int(policy.get("ll_max_bytes", 65536))
    ll128_max = int(policy.get("ll128_max_bytes", 524288))
    if b <= ll_max:
        proto = "ll"
    elif b <= ll128_max:
        proto = "ll128"
    else:
        proto = "simple"
    return transport, proto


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
        lockstep_model_spec: Optional[Dict[str, Any]] = None,
        lockstep_fidelity: str = "fast",
        lockstep_comm_policy: Optional[Dict[str, Any]] = None,
        lockstep_comm_hints: Optional[Dict[str, Any]] = None,
        kernel_lock: Any = None,
        persistent_cache: Any = None,
    ) -> None:
        m = str(io_mode or "scalar").lower().strip()
        if m not in ("scalar", "flow", "packet", "microarch"):
            m = "scalar"
        self.io_mode = m
        self.io_algo = str(io_algo or "auto").lower().strip() or "auto"
        self.enable_cosim = bool(enable_cosim)
        self.fabric_topology = bool(fabric_topology)
        self.strict_layer_trace = bool(strict_layer_trace)
        self.lockstep_layer = bool(lockstep_layer)
        self.lockstep_gpus = max(0, int(lockstep_gpus or 0))
        ls_sc = str(lockstep_scope or "decode").lower().strip()
        self.lockstep_scope = ls_sc if ls_sc in ("decode", "prefill", "both") else "decode"
        self.lockstep_layers = str(lockstep_layers or "representative").strip() or "representative"
        self.lockstep_addr_trace = str(lockstep_addr_trace or "").strip()
        _lp = str(lockstep_precision or "").strip().lower()
        if _lp in ("exhaustive", "standard"):
            self.lockstep_precision = _lp
            self.lockstep_full_grid = (_lp == "exhaustive")
        else:
            self.lockstep_full_grid = bool(lockstep_full_grid)
            self.lockstep_precision = "exhaustive" if self.lockstep_full_grid else "standard"
        _mmf = str(lockstep_megamoe_fused or "auto").strip().lower()
        self.lockstep_megamoe_fused = _mmf if _mmf in ("auto", "on", "off") else "auto"
        self.lockstep_out_dir = str(lockstep_out_dir or "").strip()
        self.lockstep_model_spec = dict(lockstep_model_spec) if isinstance(lockstep_model_spec, dict) else {}
        self.lockstep_fidelity = "cycle" if str(lockstep_fidelity or "").lower() == "cycle" else "fast"
        self.lockstep_comm_hints: Dict[str, Any] = (
            dict(lockstep_comm_hints) if isinstance(lockstep_comm_hints, dict) else {}
        )
        self.kernel_lock = kernel_lock or self.lockstep_comm_hints.get("kernel_lock")
        if self.kernel_lock is not None and "kernel_lock" not in self.lockstep_comm_hints:
            self.lockstep_comm_hints["kernel_lock"] = self.kernel_lock
        if not self.lockstep_comm_hints and isinstance(self.lockstep_model_spec, dict):
            _hc = self.lockstep_model_spec.get("comm_hints")
            if isinstance(_hc, dict):
                self.lockstep_comm_hints = dict(_hc)
        self.lockstep_comm_policy: Dict[str, Any] = (
            dict(lockstep_comm_policy) if isinstance(lockstep_comm_policy, dict) else {}
        )
        if not self.lockstep_comm_policy and isinstance(self.lockstep_model_spec, dict):
            _cp = self.lockstep_model_spec.get("comm_policy")
            if isinstance(_cp, dict):
                self.lockstep_comm_policy = dict(_cp)
        if not self.lockstep_comm_policy:
            # Derive from any upstream framework/launch inputs carried in model_spec.
            try:
                from .execution_binding import resolve_comm_backend_policy

                _ms = self.lockstep_model_spec if isinstance(self.lockstep_model_spec, dict) else {}
                _fp = _ms.get("framework_profile") if isinstance(_ms.get("framework_profile"), dict) else {}
                _lc = str(_ms.get("launch_cmd") or _ms.get("launch_command") or "")
                if _fp or _lc:
                    self.lockstep_comm_policy = resolve_comm_backend_policy(
                        server_args=_fp, framework_profile=_fp, launch_cmd=_lc,
                    )
            except Exception:
                self.lockstep_comm_policy = {}
        self._system_topology = system_topology
        self.arch_override_json = str(
            arch_override_json or os.environ.get("HSIM_CUSTOM_HW_JSON", "") or ""
        ).strip()
        self.addrstream_path = str(
            addrstream_path or os.environ.get("HSIM_ADDRSTREAM_JSON", "") or ""
        ).strip()

        self._io_lock = threading.Lock()
        self._io_inflight: Dict[Tuple[Any, ...], threading.Event] = {}
        self._io_topo_cache: Dict[Tuple[Any, ...], Any] = {}
        self._io_eng_cache: Dict[Tuple[Any, ...], Any] = {}
        self._io_comm_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._cosim_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._microarch_io_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._comm_co_4b4c_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._zero_io_cache: Dict[Tuple[Any, ...], float] = {}
        self._lockstep_cache: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
        self._lockstep_reports: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
        self._lockstep_neg_cache: Dict[Tuple[Any, ...], Tuple[float, str]] = {}
        self._active_locksteps: int = 0
        try:
            _lsc_max = int(os.environ.get("HSIM_LOCKSTEP_CACHE_MAX", "4096"))
        except (TypeError, ValueError):
            _lsc_max = 4096
        self._lockstep_cache_max: int = max(16, _lsc_max)
        self._lockstep_neg_ttl_s: float = 30.0
        self._primary_lockstep_report: Optional[Dict[str, Any]] = None
        self._last_lockstep_error: str = ""
        self._io_inflight_errors: Dict[Tuple[Any, ...], BaseException] = {}
        self._persistent_cache: Any = persistent_cache

        self.io_comm_calls = 0
        self.io_comm_hits = 0
        self.microarch_io_calls = 0
        self.microarch_io_hits = 0
        self.comm_4b4c_calls = 0
        self.comm_4b4c_hits = 0
        self.zero_io_calls = 0
        self.zero_io_hits = 0
        self.cosim_calls = 0
        self.cosim_hits = 0
        self.lockstep_calls = 0
        self.lockstep_hits = 0
        self.lockstep_applied_steps = 0
        self._lockstep_delta_pct_sum = 0.0
        self._lockstep_delta_us_sum = 0.0
        self._lockstep_skew_us_sum = 0.0
        self._lockstep_l2_saved_us_sum = 0.0
        self._lockstep_heur_l2_stripped_us_sum = 0.0
        self._lockstep_ck_hit_pct_sum = 0.0
        self.exposed_io_us_total = 0.0
        self.cosim_overlap_us_total = 0.0
        self._last_io_bottlenecks: List[str] = []
        self._last_topology_name: str = ""
        self._last_microarch_io: Dict[str, Any] = {}
        self._missing_comm_ops: List[Dict[str, Any]] = []
        self._missing_comm_op_keys: set = set()

    def _resolve_io_topology(
        self,
        multi_arch: str,
        num_gpus: int,
        gpus_per_node: int = 8,
    ):
        from contracts import build_system_topology

        n_gpu = max(1, int(num_gpus))
        gpn = max(1, int(gpus_per_node or 8))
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
        *,
        transport: str = "lsa",
    ) -> Optional[Dict[str, Any]]:
        """Run (or fetch cached) C++ Scale-Up IO microarch simulation (NUNA/SDMA/routing skew/Shadow Sync)."""
        if coll_mode not in ("alltoall", "allreduce"):
            return None
        hw_id = "cdna4_mi355x_xgmi" if arch_key in ("mi355x", "mi350x") else "cdna3_mi300x_xgmi"
        if coll_mode == "alltoall":
            kpath = "mori_ep_staged"
        else:
            kpath = "custom_allreduce_1stage" if int(msg_b) <= 524288 else "custom_allreduce_2stage"
        hidden_dim = int(meta_dict.get("hidden_dim") or 7168)
        num_experts = int(meta_dict.get("num_experts") or 256)
        dtype = "fp8" if "fp8" in str(meta_dict.get("dtype") or "bf16").lower() else "bf16"
        # Canonicalize dtype for mori_ep_staged so dispatch(fp8) and combine(bf16) share one 2-phase bundle
        mio_dtype = "bf16" if kpath == "mori_ep_staged" else dtype
        eplb_on = bool(meta_dict.get("eplb_enabled", False))
        elem_b = 1 if dtype == "fp8" else 2
        raw_tok = int(
            meta_dict.get("tokens_per_rank")
            or max(1, msg_b // max(1, hidden_dim * max(1, topk) * elem_b))
        )
        tok_bucket = _bucket_tokens(raw_tok)
        phase_regime = "decode" if tok_bucket <= 128 else "prefill"
        routing_dist = "hot_experts" if coll_mode == "alltoall" else "uniform"
        strict_flag = bool(getattr(self, "strict_layer_trace", False))
        eff_sim_scale = "full" if strict_flag else "fast"
        eff_mio_fid = "cycle" if strict_flag else "fast"
        eff_transport = str(transport or "lsa").lower().strip()
        if eff_transport not in ("lsa", "sdma"):
            eff_transport = "lsa"
        m_key = (
            "mio_v2", eff_sim_scale, eff_mio_fid, hw_id, kpath, n_gpu,
            tok_bucket, hidden_dim, num_experts, topk, routing_dist, eplb_on, mio_dtype, eff_transport,
        )

        def _compute_mio() -> Dict[str, Any]:
            from contextlib import nullcontext
            from modules.kernel_isa.src.io_modeling_studio import IoStudyConfig, _run_one_microarch_case

            io_cfg = IoStudyConfig.from_dict({
                "hardware_id": hw_id,
                "kernel_path": kpath,
                "phase": phase_regime,
                "transport": eff_transport,
                "num_ranks": n_gpu,
                "num_experts": num_experts,
                "top_k": max(1, topk),
                "tokens_per_rank": tok_bucket,
                "hidden_dim": hidden_dim,
                "dtype": mio_dtype,
                "routing_dist": routing_dist,
                "eplb_enabled": eplb_on,
                "address_port_hash": "nuna_locality_aware",
                "cu_placement": "xcd_striped",
            })
            eff_threads = int(getattr(self, "threads", 0) or 0)
            sim_ranks = min(n_gpu, 8)
            sim_gate = getattr(self, "_comm_sim_sem", None) or getattr(self, "_sim_sem", None)
            with (sim_gate if sim_gate is not None else nullcontext()):
                sim_full = _run_one_microarch_case(
                    io_cfg, sim_scale=eff_sim_scale, max_ranks=sim_ranks, fidelity=eff_mio_fid, threads=eff_threads
                )
            full_wall = float(sim_full.get("wall_us") or 0.0)
            zero_wall = 0.0
            if kpath in ("mori_ep_staged", "custom_allreduce_1stage", "custom_allreduce_2stage"):
                z_key = (
                    "z_v2", eff_sim_scale, eff_mio_fid, hw_id, kpath, sim_ranks,
                    routing_dist, eplb_on, phase_regime, tok_bucket, hidden_dim, mio_dtype,
                )
                with self._io_lock:
                    cached_z = self._zero_io_cache.get(z_key)
                    if cached_z is not None:
                        self.zero_io_hits += 1
                        zero_wall = float(cached_z)
                if cached_z is None:
                    with (sim_gate if sim_gate is not None else nullcontext()):
                        sim_zero = _run_one_microarch_case(
                            io_cfg,
                            sim_scale=eff_sim_scale,
                            max_ranks=sim_ranks,
                            fidelity=eff_mio_fid,
                            threads=eff_threads,
                            extra_cli_args=["--zero-io-limit", "1"],
                        )
                    zero_wall = float(sim_zero.get("wall_us") or 0.0)
                    with self._io_lock:
                        self.zero_io_calls += 1
                        self._zero_io_cache[z_key] = zero_wall
            pure_io_us = max(0.0, full_wall - zero_wall)
            ft = dict(sim_full.get("fabric_telemetry") or {})
            ft_links = list(ft.get("links") or [])
            max_link_tx_b = max((float(l.get("tx_bytes") or 0.0) for l in ft_links), default=0.0)
            link_bw_gbps = float(ft_links[0].get("bw_gbps") or 48.19) if ft_links else 48.19
            sim_wire_us = max_link_tx_b / max(1e-6, link_bw_gbps * 1e3)
            # Residual after subtracting simulated single-link wire service time isolates
            # true microarch sync/fence/atomic/event-wait overhead without double-counting wire BW.
            sync_overhead_us = max(0.0, pure_io_us - sim_wire_us)
            return {
                "hardware_id": hw_id,
                "kernel_path": kpath,
                "sim_scale": eff_sim_scale,
                "tokens_bucket": tok_bucket,
                "phase_regime": phase_regime,
                "simulated_ranks": sim_ranks,
                "requested_ranks": n_gpu,
                "microarch_fidelity": eff_mio_fid,
                "mesh_all_to_all": bool((sim_full.get("bundle_meta") or {}).get("mesh_all_to_all", False)),
                "cycles": int(sim_full.get("cycles") or 0),
                "wall_us": round(full_wall, 4),
                "zero_io_wall_us": round(zero_wall, 4),
                "pure_io_us": round(pure_io_us, 4),
                "sim_wire_us": round(sim_wire_us, 4),
                "sync_overhead_us": round(sync_overhead_us, 4),
                "bundle_meta": dict(sim_full.get("bundle_meta") or {}),
                "stalls": dict(sim_full.get("stalls") or {}),
                "fabric_telemetry": ft,
            }

        def _after_mio(rec: Dict[str, Any]) -> None:
            self._last_microarch_io = rec

        return self._io_singleflight(
            self._microarch_io_cache,
            m_key,
            hit_attr="microarch_io_hits",
            call_attr="microarch_io_calls",
            compute_fn=_compute_mio,
            post_store=_after_mio,
            pc_namespace="io_microarch",
        )

    def _io_singleflight(
        self,
        cache_dict: Dict[Tuple[Any, ...], Dict[str, Any]],
        key: Tuple[Any, ...],
        *,
        hit_attr: str,
        call_attr: str,
        compute_fn,
        post_store=None,
        pc_namespace: str = "",
    ) -> Dict[str, Any]:
        """Thread-safe single-flight cache lookup (in-memory + persistent SQLite WAL) without holding `_io_lock` during C++ execution."""
        while True:
            ev: Optional[threading.Event] = None
            is_leader = False
            with self._io_lock:
                cached = cache_dict.get(key)
                if cached is not None:
                    setattr(self, hit_attr, int(getattr(self, hit_attr, 0)) + 1)
                    return dict(cached)
                existing = self._io_inflight.get(key)
                if existing is None:
                    ev = threading.Event()
                    self._io_inflight[key] = ev
                    is_leader = True
                else:
                    ev = existing
            if not is_leader:
                ev.wait()
                continue
            try:
                pc = self._get_persistent_cache() if pc_namespace else None
                pc_key_parts = None
                if pc is not None and getattr(pc, "enabled", False):
                    from .persistent_cache import build_oracle_key_parts
                    pc_key_parts = build_oracle_key_parts(
                        bin_path=str(getattr(self, "bin_path", "") or ""),
                        cal_file=str(getattr(self, "cal_file", "") or ""),
                        no_cal=bool(getattr(self, "no_cal", False)),
                        arch_override_json=str(getattr(self, "arch_override_json", "") or ""),
                        addrstream_path=str(getattr(self, "addrstream_path", "") or ""),
                        job_key=list(key),
                    )
                    pc_hit = pc.get(pc_namespace, pc_key_parts)
                    if isinstance(pc_hit, dict):
                        with self._io_lock:
                            setattr(self, hit_attr, int(getattr(self, hit_attr, 0)) + 1)
                            cache_dict[key] = pc_hit
                            if post_store is not None:
                                post_store(pc_hit)
                        return dict(pc_hit)
                rec = compute_fn()
                with self._io_lock:
                    setattr(self, call_attr, int(getattr(self, call_attr, 0)) + 1)
                    cache_dict[key] = rec
                    if post_store is not None:
                        post_store(rec)
                if pc is not None and getattr(pc, "enabled", False) and pc_key_parts is not None and isinstance(rec, dict):
                    pc.put(pc_namespace, pc_key_parts, rec)
                return dict(rec)
            finally:
                with self._io_lock:
                    self._io_inflight.pop(key, None)
                    ev.set()

    def _write_fallback_comm_htr(self, out_path: str, role_q: str, op_q: str, arch: str, batch_tokens: int) -> str:
        """Self-contained synthetic fallback HTR when a catalog comm `.co` is unavailable."""
        iters = max(1, min(16, (int(batch_tokens) + 31) // 32))
        lines = [
            f"# HeteroSim-GPU Synthetic Fallback Comm HTR (role={role_q}, op={op_q}, arch={arch}, tok={batch_tokens})",
            "WG gpu=0 xcd=0 vgprs=64 lds=16384 granularity=fine",
            "  WAVE",
            f"    LOOP {iters} 512",
            "      LD 0x10000000 4 nt",
            "      WAITCNT 0 -1",
            "      MFMA 5 6 0 2",
            "      ST 0x20000000 4 sc0",
            "    ENDLOOP",
            "    FENCE scope=wg sem=rel",
            "    WAITCNT 0 -1",
            "    EXIT",
            "  ENDWAVE",
            "ENDWG",
        ]
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return out_path

    def _eval_comm_co_4b4c(
        self,
        arch_key: str,
        coll_mode: str,
        phase_tag: str,
        n_gpu: int,
        tok_bucket: int,
        meta_dict: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Closed-loop 4b->4c execution of real comm `.co` binaries for strict `full-cycle` mode.

        Measures baseline 4c (`mi300x-hf`/`mi355x-hf`, cycle, NUNA+SDMA) and isolated
        `--zero-io-limit 1` local on-GPU execution floor (`local_exec_us`) so L4 can combine
        `max(local_exec_us, t_fabric_us) + beta_serial * min(local_exec_us, t_fabric_us)`
        without double-counting remote fabric wire latency.
        """
        if not getattr(self, "strict_layer_trace", False):
            return None
        if coll_mode not in ("alltoall", "allreduce"):
            return None
        if coll_mode == "alltoall":
            if str(phase_tag or "dispatch").lower() == "combine":
                role_q, op_q = "mori_comm", "mori_ep_combine_a2a"
            else:
                role_q, op_q = "mori_comm", "mori_ep_dispatch_a2a"
        else:
            role_q, op_q = "allreduce_rmsnorm", "allreduce_rmsnorm"

        hidden_dim = int(meta_dict.get("hidden_dim") or 7168)
        eff_dtype = str(
            meta_dict.get("dispatch_dtype") if (coll_mode == "alltoall" and str(phase_tag or "dispatch").lower() == "dispatch")
            else (meta_dict.get("combine_dtype") if coll_mode == "alltoall" else meta_dict.get("dtype"))
            or meta_dict.get("dtype")
            or ("fp8" if (coll_mode == "alltoall" and str(phase_tag or "dispatch").lower() == "dispatch") else "bf16")
        ).lower().strip()
        c_key = ("4b4c_v2", arch_key, op_q, eff_dtype, int(n_gpu), int(tok_bucket), hidden_dim)

        def _compute_4b4c() -> Dict[str, Any]:
            import tempfile
            from contracts import TraceJob
            from modules.microarch import MicroarchRunner

            gfx_arch = "gfx950" if arch_key in ("mi355x", "mi350x") else "gfx942"
            is_cdna4 = gfx_arch == "gfx950"
            n_iods = 2 if is_cdna4 else 4
            sdma_eng = 8 if is_cdna4 else 16
            eff_arch = arch_key if arch_key.endswith("-hf") else f"{arch_key}-hf"
            eff_threads = max(1, int(getattr(self, "threads", 0) or 4))
            cat_dir = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()

            co_p = ""
            sym = ""
            mem_pat: Optional[Dict[str, Any]] = None
            ks_loaded: Any = None
            miss_reason = "image_catalog_dir_unset_or_missing" if not (cat_dir and os.path.isdir(cat_dir)) else "missing_co_in_image_catalog"
            miss_detail = ""
            # Primary source of truth: Extraction-Time Kernel Lock table (zero simulation-time guessing)
            kl = getattr(self, "kernel_lock", None)
            if kl is not None and hasattr(kl, "lookup"):
                lk_ent = kl.lookup(op_q, phase="decode", m_tokens=int(tok_bucket))
                if lk_ent is None and op_q == "allreduce_rmsnorm":
                    lk_ent = kl.lookup("attn_tp_allreduce", phase="decode", m_tokens=int(tok_bucket)) or kl.lookup("dense_tp_reduce_scatter", phase="decode", m_tokens=int(tok_bucket))
                pk = lk_ent.primary_kernel if lk_ent is not None else None
                if pk is not None and pk.co_path and os.path.isfile(pk.co_path):
                    co_p = pk.co_path
                    sym = str(pk.symbol or "")
            if cat_dir and os.path.isdir(cat_dir):
                try:
                    from modules.kernel_isa.src.kernel_store import KernelStore
                    ks = KernelStore.load(cat_dir, include_builtin=False)
                    ks_loaded = ks
                    if co_p:
                        mem_pat = (
                            ks.lookup_kernel_memory_pattern(sym)
                            or ks.lookup_kernel_memory_pattern(os.path.basename(co_p))
                        )
                    elif kl is None:
                        # Standalone unit-test fallback when oracle was created without orchestrator KernelLockTable
                        for e in ks.entries:
                            if not e.has_binary or str(e.arch or "").lower() != gfx_arch:
                                continue
                            fn_l = (e.filename or "").lower()
                            if op_q == "mori_ep_dispatch_a2a" and "mori" in fn_l and "dispatch" in fn_l:
                                cand = e.abs_path or os.path.join(cat_dir, e.rel_path)
                                if os.path.isfile(cand):
                                    co_p, sym = cand, str(e.symbol or "")
                                    break
                            elif op_q == "mori_ep_combine_a2a" and "mori" in fn_l and "combine" in fn_l:
                                cand = e.abs_path or os.path.join(cat_dir, e.rel_path)
                                if os.path.isfile(cand):
                                    co_p, sym = cand, ("EpCombineIntraNodeKernel_fp8_blockwise" if "fp8" in eff_dtype else "EpCombineIntraNodeKernel_bf16_p2p")
                                    break
                            elif role_q == "allreduce_rmsnorm" and ("all_reduce" in fn_l or "allreduce" in fn_l):
                                cand = e.abs_path or os.path.join(cat_dir, e.rel_path)
                                if os.path.isfile(cand):
                                    co_p, sym = cand, str(e.symbol or "")
                                    break
                        if co_p:
                            mem_pat = (
                                ks.lookup_kernel_memory_pattern(sym)
                                or ks.lookup_kernel_memory_pattern(os.path.basename(co_p))
                            )
                    if not co_p:
                        miss_detail = f"Operator '{op_q}' not locked for {gfx_arch} in KernelLockTable"
                except Exception:
                    ks_loaded = None

            comm_pol = _resolve_comm_policy_from_store(
                ks_loaded, default_cfg={"sdma_engines_per_gpu": sdma_eng}
            )
            sdma_eng = int(comm_pol["sdma_engines_per_gpu"])

            with tempfile.TemporaryDirectory(prefix="hsim_4b4c_") as td:
                is_fallback = False
                launch_res: Dict[str, Any] = {}
                co_file = ""
                if co_p:
                    from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg
                    cfg_r = extract_kernel_cfg(
                        co_path=co_p,
                        kernel_filter=sym,
                        run_l1_sim=False,
                        arch=arch_key,
                        fidelity="cycle",
                        batch_tokens=int(tok_bucket),
                        out_dir=td,
                        op_name=op_q,
                        dtype=eff_dtype,
                        image_catalog_dir=cat_dir,
                    )
                    md = cfg_r.get("metadata") or {}
                    co_file = str(md.get("co_file") or os.path.basename(co_p))
                    launch_res = dict(md.get("launch_resolution") or {})
                    htr_path = os.path.join(td, "cfg_trace.htr")
                else:
                    is_fallback = True
                    with self._io_lock:
                        mkey = (role_q, op_q, gfx_arch)
                        if mkey not in self._missing_comm_op_keys:
                            self._missing_comm_op_keys.add(mkey)
                            self._missing_comm_ops.append({
                                "role": role_q,
                                "op": op_q,
                                "arch": gfx_arch,
                                "reason": miss_reason,
                                "detail": miss_detail,
                                "fallback_used": "synthetic_htr",
                            })
                    co_file = f"fallback_{op_q}.htr"
                    htr_path = self._write_fallback_comm_htr(
                        os.path.join(td, co_file), role_q, op_q, gfx_arch, int(tok_bucket)
                    )

                base_extra = [
                    "--nuna-iods", str(n_iods),
                    "--nuna-port-hash", "1",
                    "--nuna-nps", "1",
                    "--remote-lat-stats", "1",
                    "--sdma-engines", str(sdma_eng),
                    "--sdma-ctrl-cyc", "300",
                    "--sdma-doorbell", "1800",
                    "--sdma-tlb-cyc", "450",
                    "--sdma-signal-cyc", "900",
                ]
                runner = MicroarchRunner(threads=eff_threads)
                m_base = runner.run(TraceJob(
                    arch=eff_arch, mode="cycle", threads=eff_threads,
                    htr_path=htr_path, extra_args=base_extra,
                ))
                m_z0 = runner.run(TraceJob(
                    arch=eff_arch, mode="cycle", threads=eff_threads,
                    htr_path=htr_path, extra_args=base_extra + ["--zero-io-limit", "1"],
                ))
                vmcnt_pct = float((m_base.stalls or {}).get("vmcnt", 0.0) or 0.0)
                beta_serial = max(0.15, min(0.50, 1.0 - (vmcnt_pct / 100.0)))
                return {
                    "op": op_q,
                    "role": role_q,
                    "co_file": co_file,
                    "symbol": sym,
                    "is_fallback": is_fallback,
                    "arch": eff_arch,
                    "tokens_bucket": int(tok_bucket),
                    "base_4c_us": round(float(m_base.wall_us), 4),
                    "base_4c_cycles": int(m_base.cycles),
                    "local_exec_us": round(float(m_z0.wall_us), 4),
                    "local_exec_cycles": int(m_z0.cycles),
                    "vmcnt_pct": round(vmcnt_pct, 2),
                    "beta_serial": round(beta_serial, 4),
                    "launch_resolution": launch_res,
                    "comm_policy_resolved": comm_pol,
                    **({"memory_pattern": mem_pat} if mem_pat else {}),
                }

        return self._io_singleflight(
            self._comm_co_4b4c_cache,
            c_key,
            hit_attr="comm_4b4c_hits",
            call_attr="comm_4b4c_calls",
            compute_fn=_compute_4b4c,
            pc_namespace="io_comm_4b4c",
        )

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
        meta_ks = meta_dict.pop("kernel_store", None)
        if meta_ks is None:
            _cat_dir_io = str(os.environ.get("HSIM_IMAGE_CATALOG_DIR", "") or "").strip()
            if _cat_dir_io and os.path.isdir(_cat_dir_io):
                try:
                    from modules.kernel_isa.src.kernel_store import KernelStore
                    meta_ks = KernelStore.load(_cat_dir_io, include_builtin=False)
                except Exception:
                    meta_ks = None
        comm_pol_io = (
            _resolve_comm_policy_from_store(meta_ks)
            if meta_ks is not None
            else None
        )
        if comm_pol_io is not None:
            eff_transport_io, eff_protocol_io = _select_transport_and_protocol(
                comm_pol_io, msg_b, requested_protocol=str(protocol or "auto")
            )
        else:
            eff_transport_io = "lsa"
            eff_protocol_io = str(protocol or "auto")
        meta_sig = json.dumps(meta_dict, sort_keys=True, default=str) if meta_dict else ""
        b_key = _bucket_bytes(msg_b)
        arch_key = _normalize_topo_arch(multi_arch)
        strict_flag = bool(getattr(self, "strict_layer_trace", False))
        cache_key = (
            "io_v2_strict" if strict_flag else "io_v1",
            arch_key, coll_mode, n_gpu, gpn, b_key, eff_algo, eff_fid,
            tuple(parts), str(eff_protocol_io), str(eff_transport_io), round(float(compute_us or 0.0), 2),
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
            protocol=str(eff_protocol_io or "auto"),
            topk=int(topk),
            compute_us=float(compute_us or 0.0),
            overlap=bool(overlap),
            metadata=meta_dict,
        )
        rep_meta = rep.get("metadata", {}) or {}
        if comm_pol_io is not None:
            rep_meta = {
                **rep_meta,
                "comm_policy_resolved": comm_pol_io,
                "transport": eff_transport_io,
                "protocol_tier": eff_protocol_io,
            }
        makespan_us = float(rep_meta.get("io_makespan_us", rep.get("total_us", 0.0)) or 0.0)
        total_us = float(rep.get("total_us", makespan_us) or makespan_us)
        exposed_us = float(rep.get("exposed_io_us", makespan_us) or 0.0)
        link_metrics = list(rep.get("link_metrics", []) or [])
        bottlenecks = list(rep.get("bottlenecks", []) or [])
        eff_fid_out = str(rep.get("fidelity", eff_fid))
        # Apply link-layer flit/header framing overhead for packet & microarch modes so
        # packet fidelity cleanly separates from fluid byte-rate flow mode even on uncontested links.
        framing_overhead_us = 0.0
        framing_frac = 0.0
        if fid in ("packet", "microarch") and makespan_us > 0.0:
            top_link = link_metrics[0] if link_metrics else {}
            l_kind = str(top_link.get("kind") or ("xgmi" if n_gpu <= gpn else "rdma"))
            l_bw = float(top_link.get("bandwidth_gbps") or 0.0)
            l_tx = float(top_link.get("tx_bytes") or 0.0)
            l_mtu = int(top_link.get("mtu_bytes") or 0)
            framing_frac = _packet_framing_overhead_frac(l_kind, l_mtu)
            if l_bw > 0.0 and l_tx > 0.0:
                framing_overhead_us = (l_tx * framing_frac) / (l_bw * 1e3)
            else:
                framing_overhead_us = makespan_us * framing_frac
            makespan_us += framing_overhead_us
            total_us += framing_overhead_us
            exposed_us += framing_overhead_us
            rep_meta = {
                **rep_meta,
                "packet_framing_frac": round(framing_frac, 4),
                "packet_framing_us": round(framing_overhead_us, 4),
            }
        microarch_meta: Optional[Dict[str, Any]] = None
        if fid == "microarch" and n_gpu <= gpn and coll_mode in ("alltoall", "allreduce"):
            try:
                m_io = self._eval_microarch_io(
                    arch_key, coll_mode, n_gpu, msg_b, int(topk), meta_dict,
                    transport=eff_transport_io,
                )
                if m_io is not None:
                    phase_tag = str(meta_dict.get("phase") or "dispatch").lower()
                    if coll_mode == "alltoall":
                        disp_bpe = _dtype_bytes(meta_dict.get("dispatch_dtype") or "fp8")
                        comb_bpe = _dtype_bytes(meta_dict.get("combine_dtype") or meta_dict.get("dtype") or "bf16")
                        tot_bpe = max(1e-6, disp_bpe + comb_bpe)
                        phase_share = (disp_bpe / tot_bpe) if phase_tag == "dispatch" else (comb_bpe / tot_bpe)
                        sync_phase_share = 0.5
                    else:
                        phase_share = 1.0
                        sync_phase_share = 1.0
                    packet_us = makespan_us
                    phase_sync_us = float(m_io.get("sync_overhead_us", 0.0)) * sync_phase_share
                    phase_io_us = float(m_io["pure_io_us"]) * phase_share
                    # Additive composition preserves both unclamped real wire/packet latency
                    # AND 4d 8-rank microarch atomic/fence/barrier/wait sync overhead.
                    t_fabric_us = packet_us + phase_sync_us
                    eff_us = t_fabric_us
                    closed_loop_meta: Dict[str, Any] = {
                        "closed_loop_4b4c4d": False,
                        "t_fabric_us": round(t_fabric_us, 4),
                    }
                    if strict_flag:
                        c4 = self._eval_comm_co_4b4c(
                            arch_key, coll_mode, phase_tag, n_gpu, int(m_io["tokens_bucket"]), meta_dict
                        )
                        if c4 is not None:
                            t_local_us = float(c4["local_exec_us"])
                            beta_serial = float(c4["beta_serial"])
                            # Combine real `.co` zero-IO on-GPU execution floor with 4d+packet fabric
                            # without double-counting remote wire latency.
                            eff_us = max(t_local_us, t_fabric_us) + beta_serial * min(t_local_us, t_fabric_us)
                            closed_loop_meta = {
                                "closed_loop_4b4c4d": True,
                                "t_fabric_us": round(t_fabric_us, 4),
                                "t_local_4b4c_us": round(t_local_us, 4),
                                "beta_serial": round(beta_serial, 4),
                                "comm_co_4b4c": c4,
                            }
                    delta_us = eff_us - packet_us
                    makespan_us = eff_us
                    total_us = max(eff_us, total_us + max(0.0, delta_us))
                    exposed_us = max(eff_us, exposed_us + max(0.0, delta_us))
                    eff_fid_out = "microarch"
                    microarch_meta = {
                        **m_io,
                        "phase": phase_tag,
                        "phase_share": round(phase_share, 4),
                        "sync_phase_share": round(sync_phase_share, 4),
                        "phase_sync_us": round(phase_sync_us, 4),
                        "phase_io_us": round(phase_io_us, 4),
                        "packet_us": round(packet_us, 4),
                        **closed_loop_meta,
                    }
            except Exception as exc:
                import warnings
                err_msg = f"{type(exc).__name__}: {exc}"
                with self._io_lock:
                    self._last_microarch_io_error = err_msg
                warnings.warn(f"[io_oracle_mixin] microarch IO fallback to packet ({coll_mode}): {err_msg}", RuntimeWarning, stacklevel=2)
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
        fab_fid = "packet" if getattr(self, "io_mode", "scalar") in ("packet", "microarch") else "flow"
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
            flow_launch="concurrent",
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

    def make_analytic_shadow(self) -> Any:
        """R-09 DI helper: create a lightweight analytic L2 oracle for DES scouting & warmup fallback."""
        from .fast_oracle import CalibratedAnalyticCache

        return CalibratedAnalyticCache(
            cal_file=str(getattr(self, "cal_file", "") or ""),
            io_mode="scalar",
            system_topology=getattr(self, "_system_topology", None),
            arch_override_json=str(getattr(self, "arch_override_json", "") or ""),
        )

    # ------------------------------------------------------------------
    # Unified Closed-Loop Cross-Layer Lockstep Execution inside L4
    # ------------------------------------------------------------------
    @staticmethod
    def _bucket_lockstep_tokens(raw_tokens: int, phase: str) -> int:
        tok = max(1, int(raw_tokens or 1))
        if str(phase).lower() == "prefill":
            # Power-of-4 prefill anchors (512, 2048, 8192, 16384, ...); empirical MI300X 8-GPU
            # measurements show prefill collective duration is linear within ~2-3% across
            # [256..8192], so sub-anchor remainders scale smoothly above the fixed barrier floor.
            for b in (512, 2048, 8192):
                if tok <= b:
                    return b
            return ((tok + 8191) // 8192) * 8192
        # Fine decode buckets avoid launch-geometry distortion on small batches (e.g., decode=1..16)
        for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
            if tok <= b:
                return b
        return ((tok + 255) // 256) * 256

    @staticmethod
    def _bucket_lockstep_kv_len(kv_len: float) -> int:
        kv = max(64, int(round(float(kv_len or 0.0))))
        for b in (512, 2048, 4096, 6144, 8192, 10240, 12288, 16384, 24576, 32768, 65536, 131072):
            if kv <= b:
                return b
        return ((kv + 65535) // 65536) * 65536

    @staticmethod
    def _scale_prefill_lockstep_feedback(
        fb: Dict[str, Any],
        raw_tokens: int,
        tok_bucket: int,
    ) -> Dict[str, Any]:
        """Scale anchor prefill lockstep feedback proportionally for sub-anchor remainder chunks."""
        if not isinstance(fb, dict) or tok_bucket <= 0:
            return dict(fb) if isinstance(fb, dict) else fb
        raw = max(1, int(raw_tokens or 1))
        if raw == int(tok_bucket):
            return dict(fb)
        ratio = max(0.05, min(1.5, float(raw) / float(tok_bucket)))
        out = dict(fb)
        by_kind = fb.get("by_kind")
        if isinstance(by_kind, dict):
            scaled_by_kind: Dict[str, Any] = {}
            lat_floor_per_layer_us = 40.0
            for k_name, k_fb in by_kind.items():
                if not isinstance(k_fb, dict):
                    scaled_by_kind[k_name] = k_fb
                    continue
                if str(k_name).lower() == "tail":
                    # Prefill tail (`lm_head_proj` + `sampler_verify`) projects last token per sequence, not all prompt tokens.
                    scaled_by_kind[k_name] = dict(k_fb)
                    continue
                kf = dict(k_fb)
                n_sim = max(1, int(kf.get("simulated_layers", 1) or 1))
                for fld, flr in (
                    ("mean_comm_max_dur_us", lat_floor_per_layer_us),
                    ("total_comm_max_dur_us", lat_floor_per_layer_us * n_sim),
                ):
                    val = float(kf.get(fld, 0.0) or 0.0)
                    if val > 0.0:
                        floor_eff = min(val, flr)
                        kf[fld] = round(floor_eff + max(0.0, val - floor_eff) * ratio, 4)
                for fld in (
                    "mean_comm_arrival_skew_us",
                    "total_comm_arrival_skew_us",
                    "mean_comm_finish_tail_us",
                    "total_comm_finish_tail_us",
                    "mean_megamoe_fused_ffn_comm_us",
                ):
                    val = float(kf.get(fld, 0.0) or 0.0)
                    if val > 0.0:
                        kf[fld] = round(val * max(0.15, ratio), 4)
                scaled_by_kind[k_name] = kf
            out["by_kind"] = scaled_by_kind
        fsp = fb.get("full_step_profile")
        if isinstance(fsp, dict) and isinstance(fsp.get("by_kind"), dict):
            fsp_out = dict(fsp)
            scaled_fsp_bk: Dict[str, Any] = {}
            for k_name, kp in fsp["by_kind"].items():
                if not isinstance(kp, dict):
                    scaled_fsp_bk[k_name] = kp
                    continue
                if str(k_name).lower() == "tail":
                    scaled_fsp_bk[k_name] = dict(kp)
                    continue
                kp_s = dict(kp)
                for fld in (
                    "proj", "attn", "ffn", "glue", "comm", "lm_head", "sample",
                    "overlap_saved_us", "comm_arrival_skew_us", "comm_finish_tail_us", "layer_total_us",
                    "total_proj", "total_attn", "total_ffn", "total_glue", "total_comm",
                    "total_lm_head", "total_sample", "total_overlap_saved_us",
                    "total_comm_arrival_skew_us", "total_comm_finish_tail_us", "total_layer_total_us",
                ):
                    v = float(kp_s.get(fld, 0.0) or 0.0)
                    if v > 0.0:
                        flr = min(v, 20.0) if "comm" in fld else 0.0
                        kp_s[fld] = round(flr + max(0.0, v - flr) * ratio, 4)
                scaled_fsp_bk[k_name] = kp_s
            fsp_out["by_kind"] = scaled_fsp_bk
            out["full_step_profile"] = fsp_out
        out["prefill_anchor_tokens"] = int(tok_bucket)
        out["prefill_scaled_from_tokens"] = int(raw)
        return out

    def resolve_comm_policy_from_store(
        self,
        kernel_store: Any = None,
        default_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Resolve SDMA and collective protocol thresholds from KernelStore."""
        return _resolve_comm_policy_from_store(kernel_store, default_cfg=default_cfg)

    def _collect_kernel_memory_patterns(self, kernel_store: Any, kernel_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Look up memory patterns for both compute and comm kernels from KernelStore."""
        out: Dict[str, Dict[str, Any]] = {}
        if kernel_store is None or not hasattr(kernel_store, "lookup_kernel_memory_pattern"):
            return out
        for kid in kernel_ids:
            k = str(kid or "").strip()
            if not k or k in out:
                continue
            try:
                hit = kernel_store.lookup_kernel_memory_pattern(k)
            except Exception:
                hit = None
            if isinstance(hit, dict) and hit:
                out[k] = hit
        return out

    def _get_persistent_cache(self) -> Any:
        explicit = getattr(self, "_persistent_cache", None)
        if explicit is not None:
            return explicit
        if not os.environ.get("HSIM_PERSISTENT_CACHE_DIR", "").strip():
            return None
        from .persistent_cache import get_default_persistent_cache

        return get_default_persistent_cache()

    def _build_lockstep_pc_key(
        self,
        *,
        arch_key: str,
        eff_gpus: int,
        eff_gpn: int,
        cache_key: Tuple[Any, ...],
        cal_file: str = "",
        no_cal: bool = False,
        addr_trace: str = "",
    ) -> Dict[str, Any]:
        from .persistent_cache import build_oracle_key_parts

        topo = getattr(self, "_system_topology", None)
        if topo is not None:
            topo_sig = (
                f"{getattr(topo, 'name', '')}|g={getattr(topo, 'gpus', eff_gpus)}"
                f"|gpn={getattr(topo, 'gpus_per_node', eff_gpn)}"
                f"|arch={getattr(topo, 'gpu_arch', arch_key)}"
            )
        else:
            topo_sig = f"{arch_key}|g={eff_gpus}|gpn={eff_gpn}"
        return build_oracle_key_parts(
            bin_path=str(getattr(self, "bin_path", "") or ""),
            cal_file=str(cal_file or ""),
            no_cal=bool(no_cal),
            arch_override_json=str(getattr(self, "arch_override_json", "") or ""),
            addrstream_path=str(addr_trace or getattr(self, "addrstream_path", "") or ""),
            topo_sig=topo_sig,
            job_key=list(cache_key),
        )

    def eval_lockstep_layer_closed_loop(
        self,
        *,
        gpu_arch: str,
        num_gpus: int,
        phase: str,
        batch_tokens: int,
        hidden_dim: int = 7168,
        top_k: int = 8,
        dtype: str = "fp8",
        skew_factor: float = 1.45,
        gpus_per_node: int = 8,
        num_layers: int = 61,
        dense_layers: Optional[int] = None,
        moe_layers: Optional[int] = None,
        quick_reduce_quant: str = "none",
        quick_reduce_threshold_bytes: int = 1048576,
        threads_override: Optional[int] = None,
        kv_len: int = 2048,
        kv_bytes_per_tok_per_layer: int = 594,
        include_tail: bool = False,
        include_mtp_draft: bool = False,
        mtp_layer_type: str = "moe",
        multistream_moe: bool = True,
        progress_cb: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run (or fetch cached) unified real `.co` cross-layer lockstep simulation inside L4.

        Thread-safe with single-flight deduplication, bounded LRU capacity, and short-TTL negative
        caching so a failed build broadcasts immediately instead of causing an N-thread retry storm.
        """
        if not bool(getattr(self, "lockstep_layer", False)):
            return None
        ph = "prefill" if str(phase or "decode").lower() == "prefill" else "decode"
        scope = str(getattr(self, "lockstep_scope", "decode") or "decode").lower()
        if scope != "both" and scope != ph:
            return None

        eff_gpus = int(getattr(self, "lockstep_gpus", 0) or 0) or int(num_gpus or 8)
        eff_gpus = max(2, eff_gpus)
        eff_gpn = min(max(1, int(gpus_per_node or 8)), eff_gpus)
        arch_key = _normalize_topo_arch(gpu_arch)
        raw_tok = max(1, int(batch_tokens or 1))
        tok_bucket = self._bucket_lockstep_tokens(raw_tok, ph)
        # Lockstep routing uses first-principles Zipf/Multinomial MoE routing from `batch_tokens`
        # unless the user explicitly configured a `lockstep_skew_override >= 1.0`. Canonicalizing
        # automatic mode to `skew_b = 0.0` avoids redundant identical 8-GPU simulations across DES
        # step straggler jitter (e.g. 1.25 / 1.5 / 2.25).
        _user_sk_ov = float(getattr(self, "lockstep_skew_override", 0.0) or 0.0)
        if _user_sk_ov >= 1.0:
            skew_b = round(min(4.0, max(1.0, _user_sk_ov)) * 20.0) / 20.0
        else:
            skew_b = 0.0
        layers_spec = str(getattr(self, "lockstep_layers", "representative") or "representative")
        fid = str(getattr(self, "lockstep_fidelity", "fast") or "fast")
        full_grid = bool(getattr(self, "lockstep_full_grid", False))
        ls_prec = str(getattr(self, "lockstep_precision", "exhaustive" if full_grid else "standard") or ("exhaustive" if full_grid else "standard"))
        kv_bucket = self._bucket_lockstep_kv_len(kv_len)
        inc_tail = bool(include_tail)
        inc_mtp = bool(include_mtp_draft)
        ms_moe = bool(multistream_moe)
        megamoe_fused = str(getattr(self, "lockstep_megamoe_fused", "auto") or "auto")
        mspec = getattr(self, "lockstep_model_spec", None) or {}
        eff_num_layers = int(mspec.get("num_layers") or num_layers or 61)
        eff_dense = mspec.get("dense_layers") if mspec.get("dense_layers") is not None else dense_layers
        eff_moe = mspec.get("moe_layers") if mspec.get("moe_layers") is not None else moe_layers
        dt_norm = "fp8" if "fp8" in str(dtype or "fp8").lower() else "bf16"
        addr_tr = str(getattr(self, "lockstep_addr_trace", "") or "")
        cal_file = str(getattr(self, "cal_file", "") or "")
        no_cal = bool(getattr(self, "no_cal", False))
        qr_q = str(quick_reduce_quant or "none").lower().strip()
        qr_thresh = max(1, int(quick_reduce_threshold_bytes or 1048576))

        def _finalize_fb(fb_obj: Dict[str, Any]) -> Dict[str, Any]:
            if ph == "prefill" and raw_tok != tok_bucket:
                return self._scale_prefill_lockstep_feedback(fb_obj, raw_tok, tok_bucket)
            return dict(fb_obj)

        cache_key = (
            "lockstep_4e_v4", arch_key, eff_gpus, eff_gpn, ph, tok_bucket, kv_bucket,
            int(hidden_dim or 7168), int(top_k or 8), dt_norm,
            layers_spec, eff_num_layers, eff_dense, eff_moe, skew_b, fid, addr_tr,
            full_grid, ls_prec, inc_tail, inc_mtp, ms_moe,
            megamoe_fused, cal_file, no_cal, qr_q, qr_thresh,
        )

        def _materialize_cached_report(rep_obj: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not isinstance(rep_obj, dict) or not rep_obj.get("kernels"):
                return rep_obj
            base_out_m = str(getattr(self, "lockstep_out_dir", "") or "").strip()
            if not base_out_m:
                return rep_obj
            key_sig_m = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()[:8]
            run_sub_m = os.path.join(base_out_m, f"l4_{ph}_g{eff_gpus}_n{eff_gpn}_tok{tok_bucket}_{key_sig_m}")
            rp_path_m = os.path.join(run_sub_m, "lockstep_layer_report.json")
            new_perf_m = os.path.join(run_sub_m, "perfetto_lockstep_timeline.json")
            old_perf_m = str(rep_obj.get("perfetto_path") or "").strip()

            rep_mat = dict(rep_obj)
            rep_mat["report_path"] = rp_path_m
            if os.path.isfile(rp_path_m):
                if os.path.isfile(new_perf_m):
                    rep_mat["perfetto_path"] = new_perf_m
                return rep_mat

            try:
                os.makedirs(run_sub_m, exist_ok=True)
                tid = threading.get_ident()
                if old_perf_m and os.path.isfile(old_perf_m):
                    if os.path.abspath(old_perf_m) != os.path.abspath(new_perf_m) and not os.path.isfile(new_perf_m):
                        tmp_perf = f"{new_perf_m}.{tid}.tmp"
                        shutil.copyfile(old_perf_m, tmp_perf)
                        os.replace(tmp_perf, new_perf_m)
                    if os.path.isfile(new_perf_m):
                        rep_mat["perfetto_path"] = new_perf_m
                tmp_rp = f"{rp_path_m}.{tid}.tmp"
                with open(tmp_rp, "w", encoding="utf-8") as _f:
                    json.dump(rep_mat, _f, indent=2, ensure_ascii=False)
                    _f.write("\n")
                os.replace(tmp_rp, rp_path_m)
            except OSError:
                pass
            return rep_mat

        now_mono = time.monotonic()
        with self._io_lock:
            cached = self._lockstep_cache.get(cache_key)
            if cached is not None:
                self._lockstep_cache.move_to_end(cache_key)
                self.lockstep_hits += 1
                mem_rep = self._lockstep_reports.get(cache_key)
            else:
                mem_rep = None
        if cached is not None:
            if mem_rep is not None:
                mat_mem = _materialize_cached_report(mem_rep)
                if mat_mem is not None and mat_mem is not mem_rep:
                    with self._io_lock:
                        self._lockstep_reports[cache_key] = mat_mem
            return _finalize_fb(cached)

        with self._io_lock:
            neg = self._lockstep_neg_cache.get(cache_key)
            if neg is not None:
                neg_ts, neg_err = neg
                if (now_mono - neg_ts) < float(getattr(self, "_lockstep_neg_ttl_s", 30.0)):
                    self._last_lockstep_error = neg_err
                    return None
                self._lockstep_neg_cache.pop(cache_key, None)
            inflight = self._io_inflight.get(cache_key)
            if inflight is None:
                ev = threading.Event()
                self._io_inflight[cache_key] = ev
                is_owner = True
            else:
                ev = inflight
                is_owner = False

        if not is_owner:
            ev.wait()
            with self._io_lock:
                wait_err = self._io_inflight_errors.get(cache_key)
                if wait_err is not None:
                    raise wait_err
                cached = self._lockstep_cache.get(cache_key)
                if cached is not None:
                    self._lockstep_cache.move_to_end(cache_key)
                    self.lockstep_hits += 1
                    return _finalize_fb(cached)
            return None

        try:
            pc = self._get_persistent_cache()
            pc_key_parts: Optional[Dict[str, Any]] = None
            if pc is not None and getattr(pc, "enabled", False):
                pc_key_parts = self._build_lockstep_pc_key(
                    arch_key=arch_key,
                    eff_gpus=eff_gpus,
                    eff_gpn=eff_gpn,
                    cache_key=cache_key,
                    cal_file=cal_file,
                    no_cal=no_cal,
                    addr_trace=addr_tr,
                )
                pc_hit = pc.get("lockstep_4e", pc_key_parts)
                if isinstance(pc_hit, dict):
                    if pc_hit.get("__envelope") == "lockstep_4e_v2" and isinstance(pc_hit.get("fb"), dict):
                        fb_hit = pc_hit["fb"]
                        rep_hit = pc_hit.get("rep") if isinstance(pc_hit.get("rep"), dict) else None
                    else:
                        fb_hit = pc_hit
                        rep_hit = None
                    need_rep_artifact = bool(str(getattr(self, "lockstep_out_dir", "") or "").strip())
                    if (not need_rep_artifact) or (isinstance(rep_hit, dict) and bool(rep_hit.get("kernels"))):
                        rep_hit = _materialize_cached_report(rep_hit)
                        max_cap = max(8, int(getattr(self, "_lockstep_cache_max", 128)))
                        with self._io_lock:
                            self.lockstep_hits += 1
                            self._lockstep_neg_cache.pop(cache_key, None)
                            self._lockstep_cache[cache_key] = fb_hit
                            self._lockstep_cache.move_to_end(cache_key)
                            if rep_hit is not None:
                                self._lockstep_reports[cache_key] = rep_hit
                                self._lockstep_reports.move_to_end(cache_key)
                                cur_primary = self._primary_lockstep_report
                                if (
                                    cur_primary is None
                                    or (ph == "decode" and cur_primary.get("phase") != "decode")
                                    or (ph == cur_primary.get("phase") and tok_bucket >= int(cur_primary.get("batch_tokens", 0) or 0))
                                ):
                                    self._primary_lockstep_report = rep_hit
                            while len(self._lockstep_cache) > max_cap:
                                evicted_k, _ = self._lockstep_cache.popitem(last=False)
                                self._lockstep_reports.pop(evicted_k, None)
                        return _finalize_fb(fb_hit)

            import sys as _sys
            import json as _json
            import tempfile as _tempfile
            from contextlib import nullcontext
            from .lockstep_layer import extract_lockstep_layer_feedback, run_lockstep_layer_simulation

            _prev_ctx = str(getattr(self, "_progress_context", "") or "").strip()
            if os.environ.get("HETEROSIM_PROGRESS") == "1":
                try:
                    _ls_region = (
                        f"{_prev_ctx} → 8卡锁步 ({ph} · {tok_bucket} tok/卡 · {layers_spec})"
                        if _prev_ctx
                        else f"8卡跨层锁步 ({ph} · {tok_bucket} tok/卡 · {layers_spec})"
                    )
                    _sys.stderr.write(
                        "__HSIM_PROGRESS__ "
                        + _json.dumps({
                            "stage": (
                                f"L4 Serving · 多卡跨层锁步 "
                                f"({eff_gpus} GPUs, {ph}, tok={tok_bucket}, layers={layers_spec})"
                            ),
                            "graph_region": _ls_region,
                            "kernel": f"多卡跨层锁步 ({eff_gpus}G {ph} tok={tok_bucket})",
                        }, ensure_ascii=False)
                        + "\n"
                    )
                    _sys.stderr.flush()
                except OSError:
                    pass

            base_out = str(getattr(self, "lockstep_out_dir", "") or "").strip()
            key_sig = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()[:8]
            if base_out:
                run_sub = os.path.join(base_out, f"l4_{ph}_g{eff_gpus}_n{eff_gpn}_tok{tok_bucket}_{key_sig}")
            else:
                run_sub = _tempfile.mkdtemp(prefix=f"hsim_l4_lockstep_{ph}_{key_sig}_")
            os.makedirs(run_sub, exist_ok=True)

            _rp = getattr(self, "resource_plan", None)
            _ls_threads_conc = int(getattr(_rp, "lockstep_threads", 0) or 0) or int(getattr(self, "comm_threads", 0) or 0) or int(getattr(self, "threads", 0) or 0)
            _ls_threads_solo = int(getattr(_rp, "lockstep_solo_threads", 0) or 0) or _ls_threads_conc
            _comm_policy = getattr(self, "lockstep_comm_policy", None) or {}
            _comm_hints = getattr(self, "lockstep_comm_hints", None) or {}
            _comm_plan = _comm_hints.get("layer_comm_plan") if isinstance(_comm_hints, dict) else None
            _comm_backend = ""
            if isinstance(_comm_policy, dict):
                _comm_backend = str((_comm_policy.get("role_backend") or {}).get("moe_a2a", "") or "")
            _ks = None
            _mem_regions = None
            _ls_cat_dir = str(os.environ.get("HSIM_IMAGE_CATALOG_DIR", "") or "").strip()
            _ls_comm_policy_resolved: Optional[Dict[str, Any]] = None
            _ls_mem_patterns: Dict[str, Dict[str, Any]] = {}
            if _ls_cat_dir and os.path.isdir(_ls_cat_dir):
                try:
                    from .kernel_store import KernelStore
                    _ks = KernelStore.load(_ls_cat_dir, include_builtin=False)
                    _mem_regions = _ks.lookup_memory_regions() or None
                    _ls_comm_policy_resolved = _resolve_comm_policy_from_store(_ks)
                    _probe_ids = [
                        str(e.symbol or e.filename)
                        for e in (getattr(_ks, "entries", None) or [])
                        if getattr(e, "has_binary", False)
                        and any(
                            tag in str(getattr(e, "role", "")).lower()
                            for tag in ("gemm", "fmoe", "mla", "fmha", "mori", "allreduce", "comm")
                        )
                    ][:64]
                    _ls_mem_patterns = self._collect_kernel_memory_patterns(_ks, _probe_ids)
                except Exception:
                    _ks = None
                    _mem_regions = None
            sim_gate = getattr(self, "_lockstep_sem", None) or getattr(self, "_comm_sim_sem", None) or getattr(self, "_sim_sem", None)
            with (sim_gate if sim_gate is not None else nullcontext()):
                with self._io_lock:
                    self._active_locksteps = int(getattr(self, "_active_locksteps", 0)) + 1
                    _cur_active_ls = self._active_locksteps
                if threads_override is not None and int(threads_override) > 0:
                    eff_threads = int(threads_override)
                else:
                    eff_threads = _ls_threads_solo if _cur_active_ls <= 1 else _ls_threads_conc
                _ls_prog_cb = None
                if progress_cb is not None or os.environ.get("HETEROSIM_PROGRESS") == "1":
                    def _on_ls_kernel_progress(k_done: int, k_tot: int, k_nm: str, k_cyc: int) -> None:
                        if progress_cb is not None:
                            try:
                                progress_cb(k_done, k_tot, k_nm, k_cyc)
                            except Exception:
                                pass
                        if os.environ.get("HETEROSIM_PROGRESS") == "1":
                            try:
                                _k_badge = f"[{k_done}/{k_tot}] {k_nm} (cyc={k_cyc})"
                                if progress_cb is not None:
                                    _payload = {"kernel": _k_badge}
                                else:
                                    _cur_ctx = str(getattr(self, "_progress_context", "") or _prev_ctx).strip()
                                    _k_region = (
                                        f"{_cur_ctx} · 锁步 {ph} tok={tok_bucket} [{k_done}/{k_tot}] {k_nm}"
                                        if _cur_ctx
                                        else f"{eff_gpus}卡锁步 ({ph} · {tok_bucket} tok/卡 · {k_done}/{k_tot} {k_nm})"
                                    )
                                    _payload = {
                                        "stage": (
                                            f"L4 Serving · 多卡跨层锁步 "
                                            f"({eff_gpus}G {ph} tok={tok_bucket} · {k_done}/{k_tot})"
                                        ),
                                        "graph_region": _k_region,
                                        "kernel": _k_badge,
                                    }
                                _sys.stderr.write(
                                    "__HSIM_PROGRESS__ "
                                    + _json.dumps(_payload, ensure_ascii=False)
                                    + "\n"
                                )
                                _sys.stderr.flush()
                            except OSError:
                                pass
                    _ls_prog_cb = _on_ls_kernel_progress
                try:
                    rep = run_lockstep_layer_simulation(
                        out_dir=run_sub,
                        num_gpus=eff_gpus,
                        gpus_per_node=eff_gpn,
                        gpu_arch=arch_key,
                        batch_tokens=tok_bucket,
                        hidden_dim=int(hidden_dim or 7168),
                        top_k=max(1, int(top_k or 8)),
                        dtype=dt_norm,
                        phase=ph,
                        skew_factor=(skew_b if skew_b >= 1.0 else 1.45),
                        fidelity=fid,
                        threads=eff_threads,
                        addr_trace_path=addr_tr,
                        bin_path=str(getattr(self, "bin_path", "") or ""),
                        layers_spec=layers_spec,
                        num_layers=eff_num_layers,
                        dense_layers=int(eff_dense) if eff_dense is not None else None,
                        moe_layers=int(eff_moe) if eff_moe is not None else None,
                        cal_file=cal_file,
                        no_cal=no_cal,
                        comm_backend=_comm_backend,
                        comm_policy=_comm_policy or None,
                        comm_hints=_comm_hints or None,
                        comm_plan=_comm_plan if isinstance(_comm_plan, dict) else None,
                        full_grid=full_grid,
                        lockstep_precision=ls_prec,
                        megamoe_fused=megamoe_fused,
                        quick_reduce_quant=qr_q,
                        quick_reduce_threshold_bytes=qr_thresh,
                        memory_regions=_mem_regions,
                        kernel_store=_ks,
                        kv_len=kv_bucket,
                        kv_bytes_per_tok_per_layer=int(kv_bytes_per_tok_per_layer or 594),
                        include_tail=inc_tail,
                        include_mtp_draft=inc_mtp,
                        mtp_layer_type=str(mtp_layer_type or "moe"),
                        multistream_moe=ms_moe,
                        progress_cb=_ls_prog_cb,
                    )
                finally:
                    with self._io_lock:
                        self._active_locksteps = max(0, int(getattr(self, "_active_locksteps", 1)) - 1)
            rep["scope"] = scope
            rep["closed_loop"] = True
            if _ls_comm_policy_resolved is not None:
                rep["comm_policy_resolved"] = _ls_comm_policy_resolved
            if _ls_mem_patterns:
                rep["memory_patterns_resolved_count"] = len(_ls_mem_patterns)
            fb = extract_lockstep_layer_feedback(rep)
            if os.environ.get("HETEROSIM_PROGRESS") == "1":
                try:
                    _tot_us = float(rep.get("total_us", 0.0) or 0.0)
                    _done_region = (
                        f"{_prev_ctx} · 8卡锁步完成 ({ph} · {tok_bucket} tok/卡 · {_tot_us:.1f} μs)"
                        if _prev_ctx
                        else f"8卡锁步完成 ({ph} · {tok_bucket} tok/卡 · {_tot_us:.1f} μs)"
                    )
                    _sys.stderr.write(
                        "__HSIM_PROGRESS__ "
                        + _json.dumps({
                            "stage": "L4 Serving · 恢复连续批处理调度",
                            "graph_region": _done_region,
                        }, ensure_ascii=False)
                        + "\n"
                    )
                    _sys.stderr.flush()
                except OSError:
                    pass
            max_cap = max(8, int(getattr(self, "_lockstep_cache_max", 128)))
            with self._io_lock:
                self.lockstep_calls += 1
                self._lockstep_neg_cache.pop(cache_key, None)
                self._lockstep_cache[cache_key] = fb
                self._lockstep_cache.move_to_end(cache_key)
                self._lockstep_reports[cache_key] = rep
                self._lockstep_reports.move_to_end(cache_key)
                while len(self._lockstep_cache) > max_cap:
                    evicted_k, _ = self._lockstep_cache.popitem(last=False)
                    self._lockstep_reports.pop(evicted_k, None)
                # Prefer decode (or largest-batch decode) as primary report for Stage 3.5 timeline
                cur_primary = self._primary_lockstep_report
                if (
                    cur_primary is None
                    or (ph == "decode" and cur_primary.get("phase") != "decode")
                    or (ph == cur_primary.get("phase") and tok_bucket >= int(cur_primary.get("batch_tokens", 0) or 0))
                ):
                    self._primary_lockstep_report = rep
            if pc is not None and getattr(pc, "enabled", False) and pc_key_parts is not None:
                pc.put("lockstep_4e", pc_key_parts, {"__envelope": "lockstep_4e_v2", "fb": fb, "rep": rep})
            with self._io_lock:
                self._io_inflight_errors.pop(cache_key, None)
            return _finalize_fb(fb)
        except Exception as exc:
            import subprocess as _subprocess
            from modules.microarch.python.runner import SimulationTimeoutError

            if isinstance(exc, (SimulationTimeoutError, _subprocess.TimeoutExpired)):
                err_msg = f"{type(exc).__name__}: {exc}"
                with self._io_lock:
                    self._last_lockstep_error = err_msg
                    self._io_inflight_errors[cache_key] = exc
                raise
            err_msg = f"{type(exc).__name__}: {exc}"
            with self._io_lock:
                self._last_lockstep_error = err_msg
                self._lockstep_neg_cache[cache_key] = (time.monotonic(), err_msg)
            return None
        finally:
            with self._io_lock:
                self._io_inflight.pop(cache_key, None)
                ev.set()

    def eval_full_lockstep_step(
        self,
        *,
        gpu_arch: str,
        num_gpus: int,
        phase: str,
        batch_tokens: int,
        kv_len_actual: float,
        n_d: int,
        n_m: int,
        hidden_dim: int = 7168,
        top_k: int = 8,
        dtype: str = "fp8",
        skew_factor: float = 0.0,
        gpus_per_node: int = 8,
        num_layers: int = 61,
        quick_reduce_quant: str = "none",
        quick_reduce_threshold_bytes: int = 1048576,
        kv_bytes_per_tok_per_layer: int = 594,
        include_tail: bool = True,
        use_mtp: bool = False,
        mtp_k: int = 0,
        mtp_layer_type: str = "moe",
        multistream_moe: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """R-09 DI single-truth full-lockstep step evaluator for `cycle` mode (zero single-GPU stitching)."""
        from .lockstep_layer import extract_full_lockstep_step_timing

        fb = self.eval_lockstep_layer_closed_loop(
            gpu_arch=gpu_arch,
            num_gpus=num_gpus,
            phase=phase,
            batch_tokens=batch_tokens,
            hidden_dim=hidden_dim,
            top_k=top_k,
            dtype=dtype,
            skew_factor=skew_factor,
            gpus_per_node=gpus_per_node,
            num_layers=num_layers,
            dense_layers=n_d,
            moe_layers=n_m,
            quick_reduce_quant=quick_reduce_quant,
            quick_reduce_threshold_bytes=quick_reduce_threshold_bytes,
            kv_len=max(64, int(round(float(kv_len_actual or 2048.0)))),
            kv_bytes_per_tok_per_layer=kv_bytes_per_tok_per_layer,
            include_tail=include_tail,
            include_mtp_draft=bool(use_mtp and mtp_k > 0),
            mtp_layer_type=mtp_layer_type,
            multistream_moe=multistream_moe,
        )
        if not isinstance(fb, dict) or not fb.get("valid"):
            return None
        step_t = extract_full_lockstep_step_timing(
            fb,
            n_d=n_d,
            n_m=n_m,
            kv_len_actual=kv_len_actual,
            mtp_k=int(mtp_k if use_mtp else 0),
        )
        if not step_t.get("valid"):
            return None
        return step_t

    def apply_lockstep_closed_loop(
        self,
        *,
        d_layer: Dict[str, Any],
        m_layer: Dict[str, Any],
        n_d: int,
        n_m: int,
        feedback: Dict[str, Any],
    ) -> Dict[str, Any]:
        """R-09 DI wrapper so Layer 4 calls Stage 4e closed-loop calibration via oracle without importing Layer 2."""
        from .lockstep_layer import apply_lockstep_closed_loop_to_step

        return apply_lockstep_closed_loop_to_step(
            d_layer=d_layer,
            m_layer=m_layer,
            n_d=n_d,
            n_m=n_m,
            feedback=feedback,
        )

    def record_lockstep_step_telemetry(self, adj: Dict[str, Any]) -> None:
        if not isinstance(adj, dict) or not adj.get("applied"):
            return
        with self._io_lock:
            self.lockstep_applied_steps += 1
            self._lockstep_delta_pct_sum += float(adj.get("lockstep_delta_pct", 0.0) or 0.0)
            self._lockstep_delta_us_sum += float(adj.get("lockstep_delta_us", 0.0) or 0.0)
            self._lockstep_skew_us_sum += float(adj.get("lockstep_skew_added_us", 0.0) or 0.0)
            self._lockstep_l2_saved_us_sum += float(adj.get("lockstep_l2_saved_us", 0.0) or 0.0)
            self._lockstep_heur_l2_stripped_us_sum += float(adj.get("heuristic_l2_stripped_us", 0.0) or 0.0)
            self._lockstep_ck_hit_pct_sum += float(adj.get("cross_kernel_hit_rate_pct", 0.0) or 0.0)

    def get_primary_lockstep_report(self) -> Optional[Dict[str, Any]]:
        with self._io_lock:
            rep = dict(self._primary_lockstep_report) if isinstance(self._primary_lockstep_report, dict) else None
            all_reps = [
                dict(r)
                for r in self._lockstep_reports.values()
                if isinstance(r, dict) and r.get("kernels")
            ]
        if rep is None:
            return None

        def _strip_nested(r: Dict[str, Any]) -> Dict[str, Any]:
            out = dict(r)
            out.pop("phases", None)
            out.pop("buckets", None)
            return out

        rep = _strip_nested(rep)
        if not all_reps:
            return rep

        # Deduplicate distinct (phase, batch_tokens, kv_len) buckets
        dedup: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        for r in all_reps:
            ph = str(r.get("phase") or "decode").lower().strip()
            bt = int(r.get("batch_tokens", 0) or 0)
            kv = int(r.get("kv_len", 0) or 0)
            dedup[(ph, bt, kv)] = _strip_nested(r)
        # Ensure primary itself is present
        p_key = (
            str(rep.get("phase") or "decode").lower().strip(),
            int(rep.get("batch_tokens", 0) or 0),
            int(rep.get("kv_len", 0) or 0),
        )
        dedup.setdefault(p_key, dict(rep))

        # Canonical per-phase map (decode + prefill), picking the largest batch_tokens per phase
        by_phase: Dict[str, Dict[str, Any]] = {}
        for (ph, bt, _kv), r in dedup.items():
            cur = by_phase.get(ph)
            if cur is None or bt >= int(cur.get("batch_tokens", 0) or 0):
                by_phase[ph] = r
        if len(by_phase) > 1:
            ordered_phases: Dict[str, Dict[str, Any]] = {}
            for ph_name in ("decode", "prefill"):
                if ph_name in by_phase:
                    ordered_phases[ph_name] = by_phase[ph_name]
            for ph_name, r in by_phase.items():
                if ph_name not in ordered_phases:
                    ordered_phases[ph_name] = r
            rep["phases"] = ordered_phases

        # Ordered bucket list (decode desc by tokens, then prefill desc by tokens), capped at 12
        if len(dedup) > 1:
            sorted_buckets = sorted(
                dedup.values(),
                key=lambda r: (
                    0 if str(r.get("phase") or "").lower() == "decode" else 1,
                    -int(r.get("batch_tokens", 0) or 0),
                    -int(r.get("kv_len", 0) or 0),
                ),
            )[:12]
            rep["buckets"] = sorted_buckets
        return rep

    def lockstep_telemetry_summary(self) -> Dict[str, Any]:
        with self._io_lock:
            steps = int(getattr(self, "lockstep_applied_steps", 0))
            denom = float(max(1, steps))
            calls = int(getattr(self, "lockstep_calls", 0))
            hits = int(getattr(self, "lockstep_hits", 0))
            return {
                "enabled": bool(getattr(self, "lockstep_layer", False)),
                "closed_loop": bool(getattr(self, "lockstep_layer", False) and (calls > 0 or hits > 0) and steps > 0),
                "unified_stage4e_comm": bool(getattr(self, "lockstep_layer", False)),
                "single_truth_full_lockstep": bool(getattr(self, "lockstep_layer", False)),
                "scope": str(getattr(self, "lockstep_scope", "decode")),
                "layers_spec": str(getattr(self, "lockstep_layers", "representative")),
                "lockstep_precision": str(getattr(self, "lockstep_precision", "exhaustive" if getattr(self, "lockstep_full_grid", False) else "standard")),
                "full_grid": bool(getattr(self, "lockstep_full_grid", False)),
                "megamoe_fused": str(getattr(self, "lockstep_megamoe_fused", "auto") or "auto"),
                "mem_class_telemetry": (
                    self._primary_lockstep_report.get("mem_class_telemetry")
                    if isinstance(self._primary_lockstep_report, dict)
                    else None
                ),
                "l4_lockstep_calls": calls,
                "l4_lockstep_hits": hits,
                "l4_applied_steps": steps,
                "mean_step_delta_pct": round(self._lockstep_delta_pct_sum / denom, 3) if steps > 0 else 0.0,
                "mean_step_delta_us": round(self._lockstep_delta_us_sum / denom, 2) if steps > 0 else 0.0,
                "mean_skew_overhead_us": round(self._lockstep_skew_us_sum / denom, 2) if steps > 0 else 0.0,
                "mean_l2_saved_us": round(self._lockstep_l2_saved_us_sum / denom, 2) if steps > 0 else 0.0,
                "mean_heuristic_l2_stripped_us": round(self._lockstep_heur_l2_stripped_us_sum / denom, 2) if steps > 0 else 0.0,
                "mean_cross_kernel_hit_pct": round(self._lockstep_ck_hit_pct_sum / denom, 2) if steps > 0 else 0.0,
                "last_error": str(getattr(self, "_last_lockstep_error", "") or ""),
            }

    def io_telemetry_summary(self) -> Dict[str, Any]:
        strict_flag = bool(getattr(self, "strict_layer_trace", False))
        ls_tel = self.lockstep_telemetry_summary()
        summary = {
            "io_mode": getattr(self, "io_mode", "scalar"),
            "io_algo": getattr(self, "io_algo", "auto"),
            "strict_layer_trace": strict_flag,
            "closed_loop_4b4c4d": bool(strict_flag and int(getattr(self, "comm_4b4c_calls", 0)) > 0),
            "lockstep_layer": bool(getattr(self, "lockstep_layer", False)),
            "closed_loop_4e_lockstep": bool(ls_tel.get("closed_loop", False)),
            "lockstep_telemetry": ls_tel,
            "enable_cosim": bool(getattr(self, "enable_cosim", False)),
            "fabric_topology": bool(getattr(self, "fabric_topology", False)),
            "io_comm_calls": int(getattr(self, "io_comm_calls", 0)),
            "io_comm_hits": int(getattr(self, "io_comm_hits", 0)),
            "microarch_io_calls": int(getattr(self, "microarch_io_calls", 0)),
            "microarch_io_hits": int(getattr(self, "microarch_io_hits", 0)),
            "comm_4b4c_calls": int(getattr(self, "comm_4b4c_calls", 0)),
            "comm_4b4c_hits": int(getattr(self, "comm_4b4c_hits", 0)),
            "zero_io_calls": int(getattr(self, "zero_io_calls", 0)),
            "zero_io_hits": int(getattr(self, "zero_io_hits", 0)),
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
        last_err = getattr(self, "_last_microarch_io_error", None)
        if last_err:
            summary["last_microarch_io_error"] = str(last_err)
        return summary
