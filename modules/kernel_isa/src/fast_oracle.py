"""
modules/kernel_isa/src/fast_oracle.py — Layer 2 `fast` mode OperatorOracle (`CalibratedAnalyticCache`).

First-principles hardware-parameterized Roofline + Memory-Hierarchy + Wave-Quantization
+ xGMI3 Full-Mesh Collective performance model for AMD Instinct CDNA3 / CDNA4 GPUs:
  - All hardware parameters come strictly from published CDNA3/CDNA4 architecture specs
    and Layer 1 (`hsim_arch.h`): CU count, boost clock, CMOS TDP DVFS envelope, MFMA
    FLOPs/clk/CU by precision (FP4/FP6/FP8/BF16/INT4-dequant), VALU/SFU throughput,
    L2 (32 MB) + MALL (256 MB) + HBM3/3E bandwidth & round-trip latency, Little's-Law
    active-CU MLP bandwidth ceiling, and OAM xGMI3 wire-efficiency / OneShot vs TwoShot.
  - Zero per-benchmark empirical fitting multipliers.
  - Runs in microseconds with zero C++ subprocess overhead.
"""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, Optional, Tuple

from .io_oracle_mixin import L2IoCoSimMixin
from .op_catalog import estimate_operator_work, get_backend_traits, normalize_backend


# Published AMD Instinct CDNA3 / CDNA4 hardware parameters (matched 1:1 with hsim_arch.h).
GPU_HW_SPECS: Dict[str, Dict[str, Any]] = {
    "gfx942": {  # AMD Instinct MI300X (CDNA3, 750W TDP, 192 GB HBM3)
        "cdna_gen": 3,
        "cus": 304,
        "xcds": 8,
        "simds_per_cu": 4,
        "line_bytes": 128,
        "l1_mshr": 128,
        "vmem_q_cap": 12,
        "freq_boost_ghz": 2.10,
        "tdp_watts": 750.0,
        "hbm_peak_gbps": 5300.0,
        "hbm_stream_eff": 0.85,
        "hbm_scatter_eff": 0.76,
        "hbm_lat_ns": 360.0,          # (l1+noc+l2+fab+ic+hbm_ctrl+tCL)/2.1 from hsim_arch.h
        "mall_bytes": 256 * 1024 * 1024,
        "mall_bw_gbps": 17203.0,      # 128 slices * 64 B/clk * 2.10 GHz
        "l2_bytes": 32 * 1024 * 1024,
        "l2_bw_gbps": 34406.0,        # 8 XCD * 16 ch * 128 B/clk * 2.10 GHz
        "launch_lat_us": 3.2,         # Hardware SPI queue + wavefront barrier/epilogue floor
        "mfma_bf16_flops_clk_cu": 2048.0,  # 1307.4 TFLOPS @ 2.10 GHz, 304 CUs
        "mfma_fp8_flops_clk_cu": 4096.0,   # 2614.9 TFLOPS @ 2.10 GHz, 304 CUs
        "mfma_fp4_flops_clk_cu": 2048.0,   # No native FP4 MFMA on CDNA3 (dequant to BF16)
        "valu_ops_clk_cu": 256.0,     # 4 SIMDs * 64 lanes
        "sfu_ops_clk_cu": 16.0,       # sfu_interval = 16 (hsim_arch.h)
        "xgmi_raw_gbs": 64.0,         # 64 GB/s per directed xGMI3 link
        "xgmi_wire_eff": 128.0 / 170.0,  # 128B payload / 170B wire (hdr + CRC + RS-FEC)
        "xgmi_prop_us": 0.45,         # 945 cyc / 2.10 GHz one-way SerDes + RS-FEC
        "gpus_per_node": 8,
        "rdma_raw_gbs": 50.0,         # 1x 400 GbE RoCEv2 / NDR IB NIC per GPU (rail-optimized)
        "rdma_wire_eff": 0.88,        # 4KB MTU RoCEv2/IB framing + PFC/ECN efficiency
        "rdma_hop_lat_us": 2.2,       # PCIe Gen5 + NIC verbs + single leaf switch one-way hop
        "p_static_w": 140.0,          # Matched 1:1 with hsim_core.h & calibration.json power_dvfs
        "p_cu_w": 160.0,
        "p_mfma_w": 1750.0,
        "p_valu_w": 260.0,
        "p_hbm_w": 120.0,
        "ref_cus": 304.0,
        "ref_freq_ghz": 2.10,
        "dvfs_exp": 0.50,
    },
    "mi325x": {  # AMD Instinct MI325X (CDNA3, 1000W TDP, 256 GB HBM3E 6.0 TB/s)
        "cdna_gen": 3,
        "cus": 304,
        "xcds": 8,
        "simds_per_cu": 4,
        "line_bytes": 128,
        "l1_mshr": 128,
        "vmem_q_cap": 12,
        "freq_boost_ghz": 2.10,
        "tdp_watts": 1000.0,
        "hbm_peak_gbps": 6000.0,
        "hbm_stream_eff": 0.85,
        "hbm_scatter_eff": 0.76,
        "hbm_lat_ns": 350.0,
        "mall_bytes": 256 * 1024 * 1024,
        "mall_bw_gbps": 17203.0,
        "l2_bytes": 32 * 1024 * 1024,
        "l2_bw_gbps": 34406.0,
        "launch_lat_us": 3.2,
        "mfma_bf16_flops_clk_cu": 2048.0,
        "mfma_fp8_flops_clk_cu": 4096.0,
        "mfma_fp4_flops_clk_cu": 2048.0,
        "valu_ops_clk_cu": 256.0,
        "sfu_ops_clk_cu": 16.0,
        "xgmi_raw_gbs": 64.0,
        "xgmi_wire_eff": 128.0 / 170.0,
        "xgmi_prop_us": 0.45,
        "gpus_per_node": 8,
        "rdma_raw_gbs": 50.0,         # 1x 400 GbE RoCEv2 / NDR IB NIC per GPU
        "rdma_wire_eff": 0.88,
        "rdma_hop_lat_us": 2.2,
        "p_static_w": 140.0,
        "p_cu_w": 160.0,
        "p_mfma_w": 1750.0,
        "p_valu_w": 260.0,
        "p_hbm_w": 120.0,
        "ref_cus": 304.0,
        "ref_freq_ghz": 2.10,
        "dvfs_exp": 0.50,
    },
    "mi350x": {  # AMD Instinct MI350X (CDNA4 air-cooled, 1000W TDP, 288 GB HBM3E 8.0 TB/s)
        "cdna_gen": 4,
        "cus": 256,
        "xcds": 8,
        "simds_per_cu": 4,
        "line_bytes": 128,
        "l1_mshr": 128,
        "vmem_q_cap": 12,
        "freq_boost_ghz": 2.20,
        "tdp_watts": 1000.0,
        "hbm_peak_gbps": 8000.0,
        "hbm_stream_eff": 0.85,
        "hbm_scatter_eff": 0.76,
        "hbm_lat_ns": 340.0,
        "mall_bytes": 256 * 1024 * 1024,
        "mall_bw_gbps": 18022.0,      # 128 slices * 64 B/clk * 2.20 GHz
        "l2_bytes": 32 * 1024 * 1024,
        "l2_bw_gbps": 36045.0,        # 8 XCD * 16 ch * 128 B/clk * 2.20 GHz
        "launch_lat_us": 2.6,
        "mfma_bf16_flops_clk_cu": 4096.0,  # 2306.9 TFLOPS @ 2.20 GHz, 256 CUs
        "mfma_fp8_flops_clk_cu": 8192.0,   # 4613.7 TFLOPS @ 2.20 GHz, 256 CUs
        "mfma_fp4_flops_clk_cu": 16384.0,  # 9227.5 TFLOPS @ 2.20 GHz, 256 CUs (native MXFP4)
        "valu_ops_clk_cu": 256.0,
        "sfu_ops_clk_cu": 32.0,       # sfu_interval = 8 (CDNA4 2x transcendental rate)
        "xgmi_raw_gbs": 76.8,         # 76.8 GB/s per directed xGMI3+ link
        "xgmi_wire_eff": 128.0 / 170.0,
        "xgmi_prop_us": 0.45,
        "gpus_per_node": 8,
        "rdma_raw_gbs": 100.0,        # 1x 800 GbE Pollara / XDR IB (or dual-400G) NIC per GPU
        "rdma_wire_eff": 0.88,
        "rdma_hop_lat_us": 1.9,
        "p_static_w": 180.0,
        "p_cu_w": 160.0,
        "p_mfma_w": 1750.0,
        "p_valu_w": 260.0,
        "p_hbm_w": 120.0,
        "ref_cus": 304.0,
        "ref_freq_ghz": 2.10,
        "dvfs_exp": 0.50,
    },
    "gfx950": {  # AMD Instinct MI355X (CDNA4 liquid-cooled, 1400W TDP, 288 GB HBM3E 8.0 TB/s)
        "cdna_gen": 4,
        "cus": 256,
        "xcds": 8,
        "simds_per_cu": 4,
        "line_bytes": 128,
        "l1_mshr": 128,
        "vmem_q_cap": 12,
        "freq_boost_ghz": 2.40,
        "tdp_watts": 1400.0,
        "hbm_peak_gbps": 8000.0,
        "hbm_stream_eff": 0.85,
        "hbm_scatter_eff": 0.76,
        "hbm_lat_ns": 330.0,
        "mall_bytes": 256 * 1024 * 1024,
        "mall_bw_gbps": 19661.0,      # 128 slices * 64 B/clk * 2.40 GHz
        "l2_bytes": 32 * 1024 * 1024,
        "l2_bw_gbps": 39322.0,
        "launch_lat_us": 2.4,
        "mfma_bf16_flops_clk_cu": 4096.0,  # 2516.6 TFLOPS @ 2.40 GHz, 256 CUs
        "mfma_fp8_flops_clk_cu": 8192.0,   # 5033.2 TFLOPS @ 2.40 GHz, 256 CUs
        "mfma_fp4_flops_clk_cu": 16384.0,  # 10066.3 TFLOPS @ 2.40 GHz, 256 CUs
        "valu_ops_clk_cu": 256.0,
        "sfu_ops_clk_cu": 32.0,
        "xgmi_raw_gbs": 76.8,
        "xgmi_wire_eff": 128.0 / 170.0,
        "xgmi_prop_us": 0.45,
        "gpus_per_node": 8,
        "rdma_raw_gbs": 100.0,        # 1x 800 GbE Pollara / XDR IB NIC per GPU
        "rdma_wire_eff": 0.88,
        "rdma_hop_lat_us": 1.9,
        "p_static_w": 180.0,
        "p_cu_w": 160.0,
        "p_mfma_w": 1750.0,
        "p_valu_w": 260.0,
        "p_hbm_w": 120.0,
        "ref_cus": 304.0,
        "ref_freq_ghz": 2.10,
        "dvfs_exp": 0.50,
    },
}

# Kept as an alias for external scripts that import DEFAULT_FAST_ORACLE_PARAMS
DEFAULT_FAST_ORACLE_PARAMS: Dict[str, Dict[str, Any]] = GPU_HW_SPECS

# Mantissa multiplier switching power weights (identical to hsim_core.h::dvfs_window_freq_ghz)
_PREC_PWR_WEIGHT = {
    "fp16": 1.18,
    "bf16": 1.00,
    "fp8": 0.88,
    "int8": 0.88,
    "fp6": 0.84,
    "fp4": 0.80,
    "int4": 1.00,  # W4A16 executes on BF16 MFMA + VALU dequant
}


def _infer_precision_from_co(co_name: str) -> str:
    s = os.path.basename(str(co_name)).lower()
    if "int4" in s or "w4a16" in s:
        return "int4"
    if any(k in s for k in ("f4gemm", "fp4", "mxfp4")):
        return "fp4"
    if any(k in s for k in ("f6gemm", "fp6")):
        return "fp6"
    if any(k in s for k in ("fp8", "f8_", "a8w8", "i8fp8")):
        return "fp8"
    if any(k in s for k in ("i8gemm", "int8")):
        return "int8"
    return "bf16"


def _precision_to_bpe(prec: str) -> float:
    p = str(prec).lower()
    if p == "fp4":
        return 0.53125  # 4-bit weight + 1-byte E8M0 scale per 32 elements (MXFP4)
    if p == "int4":
        return 0.5625   # 4-bit weight + 2-byte FP16/BF16 scale per 32 elements (W4A16)
    if p == "fp6":
        return 0.78125
    if p in ("fp8", "int8"):
        return 1.03125  # 8-bit weight + 4-byte FP32 blockscale per 128 elements
    return 2.0


# MFMA execution cycles by aux index (matched 1:1 with hsim_model.h::kMfma)
_MFMA_AUX_CYCLES = {
    0: 32, 1: 16, 2: 32, 3: 16, 4: 32, 5: 16, 6: 64, 7: 32,
    8: 32, 9: 16, 10: 32, 11: 32, 12: 16, 13: 16, 14: 32, 15: 8,
}

_CO_ASSETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "real_aiter_co")
)
_CO_MAINLOOP_ETA_CACHE: Dict[Tuple[str, int], float] = {}


def _co_mainloop_mfma_duty_cycle(co_name: str, cdna_gen: int) -> float:
    """
    Derive first-principles MFMA pipeline duty cycle directly from a compiled AITER `.co`
    binary's `LOOP ... ENDLOOP` ISA instruction mix (zero empirical fitting).

    On CDNA3/CDNA4 hardware (`hsim_arch.h` / `hsim_core.h`):
      - Each SIMD issues at most 1 instruction per 4 clocks per wave (`issue_cyc = 4 * n_inst`).
      - Matrix pipe executes MFMA instructions in `mfma_cyc` clocks (`hsim_model.h::kMfma`).
      - 4 waves share CU LDS banks (128 B/clk CDNA3 -> 32 clk/ds_read_b128; 256 B/clk CDNA4 -> 16 clk).
      - `s_barrier` (32 clk) and `s_waitcnt` (12 clk) add wavefront synchronization/scoreboard drain.
    """
    base = os.path.basename(str(co_name or ""))
    key = (base, int(cdna_gen))
    if key in _CO_MAINLOOP_ETA_CACHE:
        return _CO_MAINLOOP_ETA_CACHE[key]
    co_path = co_name if (co_name and os.path.exists(co_name)) else os.path.join(_CO_ASSETS_DIR, base)
    if not base or not os.path.exists(co_path):
        _CO_MAINLOOP_ETA_CACHE[key] = 1.0
        return 1.0
    try:
        from modules.kernel_isa.src.isa_extractor import parse_co_file
        _meta, body, _stats = parse_co_file(co_path)
    except Exception:
        _CO_MAINLOOP_ETA_CACHE[key] = 1.0
        return 1.0

    in_loop = False
    n_inst = 0
    n_mfma = 0
    mfma_cyc = 0
    n_lds = 0
    n_barrier = 0
    n_waitcnt = 0
    for ins in body:
        op = ins.get("op")
        if op == "LOOP":
            in_loop = True
            continue
        if op == "ENDLOOP":
            in_loop = False
            continue
        if not in_loop:
            continue
        n_inst += 1
        if op == "MFMA":
            n_mfma += 1
            mfma_cyc += _MFMA_AUX_CYCLES.get(int(ins.get("aux", 5)) % 16, 16)
        elif op == "LDS":
            n_lds += 1
        elif op == "BARRIER":
            n_barrier += 1
        elif op == "WAITCNT":
            n_waitcnt += 1

    if n_mfma <= 0 or mfma_cyc <= 0:
        _CO_MAINLOOP_ETA_CACHE[key] = 1.0
        return 1.0

    issue_cyc = 4.0 * n_inst
    lds_cyc = n_lds * (16.0 if int(cdna_gen) >= 4 else 32.0)
    sync_cyc = 32.0 * n_barrier + 12.0 * n_waitcnt
    denom = max(float(mfma_cyc), issue_cyc, lds_cyc) + sync_cyc
    eta = max(0.45, min(1.0, float(mfma_cyc) / max(1.0, denom)))
    _CO_MAINLOOP_ETA_CACHE[key] = eta
    return eta


class CalibratedAnalyticCache(L2IoCoSimMixin):
    """
    Layer 2 fast-mode OperatorOracle grounded in CDNA3/CDNA4 hardware architecture physics.
    Computes exact wave-quantized Roofline latency (MFMA + real .co ISA mainloop duty cycle
    + VALU/SFU + L2/MALL/HBM hierarchy + Little's-Law active-CU MLP bandwidth
    + Layer-1-identical CMOS TDP DVFS + OAM full-mesh xGMI3 collectives).
    """

    oracle_mode = "fast"

    def __init__(
        self,
        cal_params: Optional[Dict[str, Any]] = None,
        cal_file: str = "",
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
    ):
        self._init_io_cosim(
            io_mode=io_mode,
            io_algo=io_algo,
            enable_cosim=enable_cosim,
            fabric_topology=fabric_topology,
            system_topology=system_topology,
            arch_override_json=arch_override_json,
            addrstream_path=addrstream_path,
            strict_layer_trace=bool(strict_layer_trace),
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
            lockstep_fidelity=str(lockstep_fidelity or "fast"),
            lockstep_comm_policy=lockstep_comm_policy,
            lockstep_comm_hints=lockstep_comm_hints,
            kernel_lock=kernel_lock,
        )
        self.sim_calls = 0
        self.cache_hits = 0
        self.params = copy.deepcopy(GPU_HW_SPECS)
        if cal_file and os.path.exists(cal_file):
            with open(cal_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("power_dvfs"), dict):
                pwr = data["power_dvfs"]
                for arch_k, spec in self.params.items():
                    if "p_cu" in pwr:
                        spec["p_cu_w"] = float(pwr["p_cu"])
                    if "p_mfma" in pwr:
                        spec["p_mfma_w"] = float(pwr["p_mfma"])
                    if "p_valu" in pwr:
                        spec["p_valu_w"] = float(pwr["p_valu"])
                    if "p_hbm" in pwr:
                        spec["p_hbm_w"] = float(pwr["p_hbm"])
                    if "ref_cus" in pwr:
                        spec["ref_cus"] = float(pwr["ref_cus"])
                    if "ref_freq_ghz" in pwr:
                        spec["ref_freq_ghz"] = float(pwr["ref_freq_ghz"])
                    if "dvfs_exp" in pwr:
                        spec["dvfs_exp"] = float(pwr["dvfs_exp"])
                    if int(spec["cdna_gen"]) >= 4 and "p_static_c4" in pwr:
                        spec["p_static_w"] = float(pwr["p_static_c4"])
                    elif int(spec["cdna_gen"]) < 4 and "p_static_c3" in pwr:
                        spec["p_static_w"] = float(pwr["p_static_c3"])
            overrides = data.get("kernel_fast", {} if ("microarch" in data or "power_dvfs" in data) else data)
            for arch_k, arch_v in overrides.items():
                if arch_k in self.params and isinstance(arch_v, dict):
                    self.params[arch_k].update({k: float(v) for k, v in arch_v.items() if k in self.params[arch_k]})
        if cal_params:
            for arch_k, arch_v in cal_params.items():
                if arch_k in self.params and isinstance(arch_v, dict):
                    self.params[arch_k].update({k: float(v) for k, v in arch_v.items() if k in self.params[arch_k]})
        custom_hw_path = (self.arch_override_json or os.environ.get("HSIM_CUSTOM_HW_JSON", "")).strip()
        if custom_hw_path and os.path.exists(custom_hw_path):
            try:
                with open(custom_hw_path, "r", encoding="utf-8") as _f:
                    _chw = json.load(_f)
                _gpu = _chw.get("gpu") if isinstance(_chw.get("gpu"), dict) else {}
                _io = _chw.get("io") if isinstance(_chw.get("io"), dict) else {}
                for _spec in self.params.values():
                    if _gpu:
                        _spec["_base_cus"] = int(_spec["cus"])
                        _spec["_custom_hw_active"] = True
                        _cus = max(1, int(_gpu.get("cus", _spec["cus"])))
                        _clk = max(0.2, float(_gpu.get("clock_ghz", _spec["freq_boost_ghz"])))
                        _spec["cus"] = _cus
                        _spec["xcds"] = max(1, int(_gpu.get("xcds", _spec["xcds"])))
                        _spec["simds_per_cu"] = max(1, int(_gpu.get("simds_per_cu", _spec["simds_per_cu"])))
                        _spec["freq_boost_ghz"] = _clk
                        _spec["tdp_watts"] = max(75.0, float(_gpu.get("tdp_watts", _spec["tdp_watts"])))
                        _spec["l1_mshr"] = max(16, int(_gpu.get("l1_mshr", _spec["l1_mshr"])))
                        _spec["hbm_peak_gbps"] = max(100.0, float(_gpu.get("hbm_peak_gbps", _spec["hbm_peak_gbps"])))
                        _orig_stream_eff = max(0.1, float(_spec["hbm_stream_eff"]))
                        _new_stream_eff = max(0.1, min(0.99, float(_gpu.get("hbm_stream_eff", _orig_stream_eff))))
                        _spec["hbm_stream_eff"] = _new_stream_eff
                        if "hbm_scatter_eff" in _gpu and float(_gpu["hbm_scatter_eff"]) > 0:
                            _spec["hbm_scatter_eff"] = max(0.1, min(_new_stream_eff, float(_gpu["hbm_scatter_eff"])))
                        else:
                            _scatter_ratio = float(_spec["hbm_scatter_eff"]) / _orig_stream_eff
                            _spec["hbm_scatter_eff"] = max(0.1, min(_new_stream_eff, _new_stream_eff * _scatter_ratio))
                        _spec["hbm_lat_ns"] = max(50.0, float(_gpu.get("hbm_lat_ns", _spec["hbm_lat_ns"])))
                        if "l2_mb_total" in _gpu and float(_gpu["l2_mb_total"]) > 0:
                            _spec["l2_bytes"] = int(float(_gpu["l2_mb_total"]) * 1024 * 1024)
                        if "l2_bw_gbps" in _gpu and float(_gpu["l2_bw_gbps"]) > 0:
                            _spec["l2_bw_gbps"] = float(_gpu["l2_bw_gbps"])
                        if "mall_mb" in _gpu and float(_gpu["mall_mb"]) > 0:
                            _spec["mall_bytes"] = int(float(_gpu["mall_mb"]) * 1024 * 1024)
                        if "mall_bw_gbps" in _gpu and float(_gpu["mall_bw_gbps"]) > 0:
                            _spec["mall_bw_gbps"] = float(_gpu["mall_bw_gbps"])
                        if "sfu_ops_clk_cu" in _gpu and float(_gpu["sfu_ops_clk_cu"]) > 0:
                            _spec["sfu_ops_clk_cu"] = float(_gpu["sfu_ops_clk_cu"])
                        if "launch_lat_us" in _gpu and float(_gpu["launch_lat_us"]) >= 0:
                            _spec["launch_lat_us"] = float(_gpu["launch_lat_us"])
                        _denom = float(_cus) * _clk
                        if _denom > 0:
                            if float(_gpu.get("bf16_tflops", 0)) > 0:
                                _spec["mfma_bf16_flops_clk_cu"] = (float(_gpu["bf16_tflops"]) * 1000.0) / _denom
                            if float(_gpu.get("fp8_tflops", 0)) > 0:
                                _spec["mfma_fp8_flops_clk_cu"] = (float(_gpu["fp8_tflops"]) * 1000.0) / _denom
                            if float(_gpu.get("fp4_tflops", 0)) > 0:
                                _spec["mfma_fp4_flops_clk_cu"] = (float(_gpu["fp4_tflops"]) * 1000.0) / _denom
                        if _gpu.get("native_fp4") is True:
                            _spec["cdna_gen"] = 4
                        elif _gpu.get("native_fp4") is False:
                            _spec["cdna_gen"] = 3
                    if _io:
                        _su_loss = max(0.0, min(0.5, float(_io.get("scale_up_packet_loss_rate", 0.0))))
                        _su_retry = max(0.0, float(_io.get("scale_up_retry_lat_us", 1.2)))
                        _su_links = max(1.0, float(_io.get("scale_up_links_per_gpu", 7.0)))
                        _su_bw_link = max(1.0, float(_io.get("scale_up_bw_per_link_gbs", _spec["xgmi_raw_gbs"])))
                        _su_topo = str(_io.get("scale_up_topology") or "full_mesh").strip().lower()
                        _su_lat_ns = float(_io.get("scale_up_link_lat_ns", 450.0)) + float(_io.get("scale_up_switch_lat_ns", 0.0))
                        _su_base_prop = max(0.05, _su_lat_ns / 1000.0)
                        _su_retrans = (_su_loss / max(1e-6, 1.0 - _su_loss)) * (_su_retry + 2.0 * _su_base_prop) if _su_loss > 0.0 else 0.0
                        _spec["xgmi_raw_gbs"] = _su_bw_link * max(0.05, 1.0 - _su_loss)
                        _spec["xgmi_links_per_gpu"] = _su_links
                        _spec["scale_up_topology"] = _su_topo
                        _spec["xgmi_wire_eff"] = max(0.1, min(0.995, float(_io.get("scale_up_wire_eff", _spec["xgmi_wire_eff"]))))
                        _spec["xgmi_prop_us"] = max(0.05, _su_base_prop + _su_retrans)
                        if "gpus_per_node" in _io and int(_io["gpus_per_node"]) > 0:
                            _spec["gpus_per_node"] = int(_io["gpus_per_node"])
                        _so_loss = max(0.0, min(0.5, float(_io.get("scale_out_packet_loss_rate", 0.0))))
                        _so_nics = max(1.0, float(_io.get("scale_out_nics_per_gpu", 1.0)))
                        _so_bw_nic = max(1.0, float(_io.get("scale_out_bw_per_nic_gbs", _spec["rdma_raw_gbs"])))
                        _so_base_lat = max(0.2, float(_io.get("scale_out_hop_lat_us", 1.4)) + float(_io.get("scale_out_switch_lat_us", 0.8)))
                        _so_retry = max(0.0, float(_io.get("scale_out_retry_lat_us", _su_retry)))
                        _so_retrans = (_so_loss / max(1e-6, 1.0 - _so_loss)) * (_so_retry + 2.0 * _so_base_lat) if _so_loss > 0.0 else 0.0
                        _spec["rdma_raw_gbs"] = _so_nics * _so_bw_nic * max(0.05, 1.0 - _so_loss)
                        _spec["rdma_wire_eff"] = max(0.1, min(0.995, float(_io.get("scale_out_wire_eff", _spec["rdma_wire_eff"]))))
                        _spec["rdma_hop_lat_us"] = max(0.2, _so_base_lat + _so_retrans)
            except Exception:
                pass

    def _hw(self, arch: str) -> Dict[str, Any]:
        s = str(arch).lower()
        if "350" in s:
            return self.params["mi350x"]
        if "950" in s or "355" in s:
            return self.params["gfx950"]
        if "325" in s:
            return self.params["mi325x"]
        return self.params["gfx942"]

    def save_cache(self):
        return None

    # ------------------------------------------------------------------
    # First-Principles Hardware Sub-Models
    # ------------------------------------------------------------------
    @staticmethod
    def _effective_cap(hw: Dict[str, Any], requested_cap: int) -> int:
        req = max(1, int(requested_cap))
        hw_cus = max(1, int(hw["cus"]))
        # When custom hardware overrides CU count above a native preset (e.g. 512 CUs on an
        # MI355X base whose registry still passes 256/304), do not silently truncate to preset CUs.
        if hw.get("_custom_hw_active") and req in (int(hw.get("_base_cus", 0)), 256, 304):
            return hw_cus
        return min(req, hw_cus)

    @staticmethod
    def _backend_eta_scale(meta: Dict[str, Any]) -> float:
        """Relative pipeline efficiency of non-AITER backends vs hand-tuned AITER ASM baseline."""
        b = normalize_backend((meta or {}).get("backend", ""))
        if not b or b in ("aiter", "mori", "rccl", "atom"):
            return 1.0
        tr = get_backend_traits(b)
        base = 0.85
        return max(0.4, min(1.0, float(tr.get("isa_eta", base)) / base))

    @staticmethod
    def _mfma_flops_clk_cu(hw: Dict[str, Any], prec: str) -> float:
        p = str(prec).lower()
        if p in ("fp4", "fp6"):
            return float(hw["mfma_fp4_flops_clk_cu"])
        if p in ("fp8", "int8"):
            return float(hw["mfma_fp8_flops_clk_cu"])
        # bf16 / fp16 / int4 (W4A16 dequantizes to BF16 before MFMA)
        return float(hw["mfma_bf16_flops_clk_cu"])

    @staticmethod
    def _effective_freq_ghz(
        hw: Dict[str, Any],
        prec: str,
        u_cu: float,
        u_mfma: float,
        u_valu: float,
        u_hbm: float,
    ) -> float:
        """
        CMOS TDP power-envelope DVFS model matched 1:1 with Layer 1 `hsim_core.h::dvfs_window_freq_ghz`.
        """
        f_boost = float(hw["freq_boost_ghz"])
        tdp = float(hw["tdp_watts"])
        if tdp <= 0.0:
            return f_boost
        w_p = _PREC_PWR_WEIGHT.get(str(prec).lower(), 1.0)
        cu_scale = float(hw["cus"]) / max(1.0, float(hw.get("ref_cus", 304.0)))
        ref_f = max(0.5, float(hw.get("ref_freq_ghz", 2.10)))
        f_scale = (f_boost / ref_f) * (f_boost / ref_f)
        u_cu_c = min(1.0, max(0.15, u_cu))
        u_mfma_c = min(1.0, max(0.0, u_mfma)) * u_cu_c
        u_valu_c = min(1.0, max(0.0, u_valu)) * u_cu_c
        p_dyn = (
            (
                float(hw["p_cu_w"]) * u_cu_c
                + float(hw["p_mfma_w"]) * w_p * u_mfma_c
                + float(hw.get("p_valu_w", 260.0)) * u_valu_c
            ) * cu_scale * f_scale
            + float(hw["p_hbm_w"]) * min(1.0, max(0.0, u_hbm))
        )
        avail = max(50.0, tdp - float(hw["p_static_w"]))
        if p_dyn <= avail:
            return f_boost
        return f_boost * math.pow(avail / p_dyn, float(hw["dvfs_exp"]))

    @staticmethod
    def _effective_hbm_bw_gbps(
        hw: Dict[str, Any],
        active_cus: int,
        waves_per_cu: int = 4,
        scattered: bool = False,
        in_flight_lines_override: Optional[float] = None,
    ) -> float:
        """
        Little's-Law active-CU MLP bandwidth ceiling smoothly combined with chip-wide
        sustained HBM3/3E streaming bandwidth.
        """
        n_act = max(1, min(int(active_cus), int(hw["cus"])))
        eff = float(hw["hbm_scatter_eff"] if scattered else hw["hbm_stream_eff"])
        bw_sust = float(hw["hbm_peak_gbps"]) * eff

        # Per-CU outstanding cache lines bounded by TCP MSHR table & VMEM issue queue
        if in_flight_lines_override is not None and in_flight_lines_override > 0.0:
            in_flight_lines = min(float(hw["l1_mshr"]), float(in_flight_lines_override))
        else:
            in_flight_lines = min(float(hw["l1_mshr"]), max(16.0, float(waves_per_cu) * float(hw["vmem_q_cap"]) * 2.0))
        bw_per_cu_gbps = (in_flight_lines * float(hw["line_bytes"])) / max(100.0, float(hw["hbm_lat_ns"]))
        bw_mlp = n_act * bw_per_cu_gbps

        # L2 smooth harmonic minimum between chip HBM ceiling and active-CU Little's-Law ceiling
        return 1.0 / math.sqrt((1.0 / (bw_sust * bw_sust)) + (1.0 / (bw_mlp * bw_mlp)))

    def _eval_wave_time_us(
        self,
        hw: Dict[str, Any],
        active_cus: int,
        waves_per_cu: int,
        flops: float,
        hbm_bytes: float,
        cache_bytes: float,
        prec: str,
        valu_ops: float = 0.0,
        sfu_ops: float = 0.0,
        scattered: bool = False,
        overlap_p: float = 3.0,
        isa_eta: float = 1.0,
        in_flight_lines_override: Optional[float] = None,
    ) -> float:
        """Evaluate one GPU wave (running on `active_cus` CUs) using smooth Roofline + ISA duty cycle + DVFS."""
        total_cus = max(1, int(hw["cus"]))
        n_act = max(1, min(int(active_cus), total_cus))
        u_cu = n_act / float(total_cus)

        # Memory time (HBM and MALL/L2 are pipelined hardware stages running concurrently)
        bw_hbm = self._effective_hbm_bw_gbps(
            hw, n_act, waves_per_cu=waves_per_cu, scattered=scattered,
            in_flight_lines_override=in_flight_lines_override,
        )
        bw_cache = float(hw["mall_bw_gbps"]) * min(1.0, max(0.125, u_cu * 1.5))
        t_hbm_us = (hbm_bytes / (bw_hbm * 1e3)) if hbm_bytes > 0.0 else 0.0
        t_cache_us = (cache_bytes / (bw_cache * 1e3)) if cache_bytes > 0.0 else 0.0
        t_mem_us = math.sqrt(t_hbm_us * t_hbm_us + t_cache_us * t_cache_us)

        # Compute time at boost clock: ideal MFMA time divided by real .co ISA mainloop duty cycle
        f_boost = float(hw["freq_boost_ghz"])
        eta = max(0.45, min(1.0, float(isa_eta)))
        mfma_rate_ideal = n_act * self._mfma_flops_clk_cu(hw, prec) * f_boost  # GFLOP/s
        valu_rate_boost = n_act * float(hw["valu_ops_clk_cu"]) * f_boost       # GOPS/s
        sfu_rate_boost = n_act * float(hw["sfu_ops_clk_cu"]) * f_boost         # GOPS/s

        t_mfma_ideal = (flops / (mfma_rate_ideal * 1e3)) if flops > 0.0 else 0.0
        t_mfma_boost = t_mfma_ideal / eta
        t_valu_boost = (valu_ops / (valu_rate_boost * 1e3)) if valu_ops > 0.0 else 0.0
        t_sfu_boost = (sfu_ops / (sfu_rate_boost * 1e3)) if sfu_ops > 0.0 else 0.0
        # On CDNA3/4, MFMA co-executes with VALU/SFU except when VALU/SFU dominates
        t_comp_boost = max(t_mfma_boost, t_valu_boost, t_sfu_boost) + 0.25 * min(t_mfma_boost, t_valu_boost + t_sfu_boost)

        # DVFS power draw uses true hardware MFMA active duty cycle (`t_mfma_ideal / t_est`)
        t_est = max(1e-6, max(t_comp_boost, t_mem_us))
        u_mfma = min(1.0, t_mfma_ideal / t_est)
        u_valu = min(1.0, t_valu_boost / t_est)
        u_hbm = min(1.0, (t_hbm_us / t_est) * (bw_hbm / float(hw["hbm_peak_gbps"])))

        f_eff = self._effective_freq_ghz(hw, prec, u_cu=u_cu, u_mfma=u_mfma, u_valu=u_valu, u_hbm=u_hbm)
        clk_ratio = f_boost / max(0.5, f_eff)
        t_comp_us = t_comp_boost * clk_ratio

        if t_comp_us <= 0.0:
            return t_mem_us
        if t_mem_us <= 0.0:
            return t_comp_us
        # Smooth-max Roofline: p=3 models double-buffered compute/memory pipeline overlap
        return math.pow(math.pow(t_comp_us, overlap_p) + math.pow(t_mem_us, overlap_p), 1.0 / overlap_p)

    def _eval_quantized_waves(
        self,
        hw: Dict[str, Any],
        ctas: int,
        cap: int,
        waves_per_cu: int,
        total_flops: float,
        total_hbm_bytes: float,
        total_cache_bytes: float,
        prec: str,
        total_valu_ops: float = 0.0,
        total_sfu_ops: float = 0.0,
        scattered: bool = False,
        overlap_p: float = 3.0,
        isa_eta: float = 1.0,
        in_flight_lines_override: Optional[float] = None,
    ) -> float:
        """Split total CTAs into full waves + tail wave and sum exact wave execution times."""
        c = max(1, int(ctas))
        k = max(1, min(int(cap), int(hw["cus"])))
        n_full = c // k
        tail = c % k
        total_us = 0.0
        if n_full > 0:
            frac = k / float(c)
            one_full = self._eval_wave_time_us(
                hw, k, waves_per_cu,
                flops=total_flops * frac,
                hbm_bytes=total_hbm_bytes * frac,
                cache_bytes=total_cache_bytes * frac,
                prec=prec,
                valu_ops=total_valu_ops * frac,
                sfu_ops=total_sfu_ops * frac,
                scattered=scattered,
                overlap_p=overlap_p,
                isa_eta=isa_eta,
                in_flight_lines_override=in_flight_lines_override,
            )
            total_us += n_full * one_full
        if tail > 0:
            frac = tail / float(c)
            total_us += self._eval_wave_time_us(
                hw, tail, waves_per_cu,
                flops=total_flops * frac,
                hbm_bytes=total_hbm_bytes * frac,
                cache_bytes=total_cache_bytes * frac,
                prec=prec,
                valu_ops=total_valu_ops * frac,
                sfu_ops=total_sfu_ops * frac,
                scattered=scattered,
                overlap_p=overlap_p,
                isa_eta=isa_eta,
                in_flight_lines_override=in_flight_lines_override,
            )
        return total_us

    # ------------------------------------------------------------------
    # Per-Operator Physical Models
    # ------------------------------------------------------------------
    def _eval_gemm_like(
        self,
        hw: Dict[str, Any],
        ctas: int,
        waves: int,
        cap: int,
        meta: Dict[str, Any],
        isa_eta: float = 1.0,
    ) -> float:
        isa_eta = float(isa_eta) * self._backend_eta_scale(meta)
        B = max(1, int(meta.get("B_heads", 1)))
        M = max(1, int(meta.get("M", 1)))
        N = max(1, int(meta.get("N", 128)))
        K = max(1, int(meta.get("K", 128)))
        BM = max(16, int(meta.get("tile_bm", 128)))
        BN = max(16, int(meta.get("tile_bn", 128)))
        prec = str(meta.get("precision", "fp8")).lower()
        w_bpe = float(meta.get("weight_bpe", _precision_to_bpe(prec)))
        a_bpe = float(meta.get("act_bpe", 1.0 if prec in ("fp8", "int8") else 2.0))
        out_bpe = float(meta.get("out_bpe", 2.0))
        split_k = max(1, int(meta.get("split_k", 1)))

        # MFMA tile-padding efficiency: skinny M<=16 uses 16-row MFMA tile, larger M uses kernel BM
        eff_bm = 16 if M <= 16 else min(BM, 64 if M <= 64 else BM)
        m_padded = math.ceil(M / float(eff_bm)) * eff_bm
        n_padded = math.ceil(N / float(min(BN, 64))) * min(BN, 64)
        total_flops = 2.0 * B * m_padded * n_padded * K

        # 2D wave-swizzled XCD cache reuse:
        # Each GPU wave of `w_ctas = min(ctas, cap)` CTAs covers a compact (w_m x w_n) 2D sub-grid,
        # sharing A strips across w_n columns and B strips across w_m rows in L2/MALL.
        # Output C is write-only at epilogue and does not compete for input read-reuse cache capacity.
        m_tiles = max(1, math.ceil(M / float(BM)))
        n_tiles = max(1, math.ceil(N / float(BN)))
        w_bytes = B * K * N * w_bpe
        a_bytes = B * M * K * a_bpe
        c_bytes = B * M * N * out_bpe

        w_ctas = max(1, min(int(ctas), int(cap)))
        if m_tiles > 1 and n_tiles > 1:
            aspect = n_tiles / float(m_tiles)
            w_n = max(1, min(n_tiles, int(round(math.sqrt(w_ctas * aspect)))))
            w_m = max(1, min(m_tiles, int(round(w_ctas / float(w_n)))))
        else:
            w_m = min(m_tiles, w_ctas)
            w_n = min(n_tiles, w_ctas)
        b_strips = max(1, math.ceil(m_tiles / float(w_m)))
        a_strips = max(1, math.ceil(n_tiles / float(w_n)))

        cache_cap = float(hw["l2_bytes"] + hw["mall_bytes"])
        hit_b = min(1.0, cache_cap / max(1.0, w_bytes))
        hit_a = min(1.0, cache_cap / max(1.0, a_bytes))
        hbm_b = w_bytes * (1.0 + (1.0 - hit_b) * max(0, b_strips - 1))
        hbm_a = a_bytes * (1.0 + (1.0 - hit_a) * max(0, a_strips - 1))
        hbm_bytes = hbm_b + hbm_a + c_bytes
        cache_bytes = w_bytes * hit_b * max(0, b_strips - 1) + a_bytes * hit_a * max(0, a_strips - 1)

        # VALU ops:
        # - W4A16 (INT4) & non-native FP4 on CDNA3: bitfield extract + shift/mask + scale FMA (~6 ops/weight)
        # - FP8 blockscale (128-K group): per-K-block FP32 scale multiply + accumulate (2 ops/out per K/128)
        valu_ops = 0.0
        eff_waves = waves
        if prec == "int4" or (prec in ("fp4", "fp6") and int(hw["cdna_gen"]) < 4):
            valu_ops += 6.0 * B * K * N * max(1, b_strips)
            eff_waves = min(waves, 2)
        elif prec == "fp8":
            valu_ops += 2.0 * B * m_padded * n_padded * max(1.0, K / 128.0)

        # Split-K parallel reduction epilogue writes/reads partial FP32/BF16 buffers
        epilogue_us = 0.0
        if split_k > 1:
            red_bytes = B * M * N * 4.0 * split_k
            bw_ep = self._effective_hbm_bw_gbps(hw, min(ctas, cap), waves_per_cu=waves, scattered=False)
            epilogue_us = (red_bytes / (bw_ep * 1e3)) + 0.5 * float(hw["launch_lat_us"])

        exec_us = self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=eff_waves,
            total_flops=total_flops,
            total_hbm_bytes=hbm_bytes,
            total_cache_bytes=cache_bytes,
            prec=prec,
            total_valu_ops=valu_ops,
            scattered=False,
            overlap_p=2.5 if (split_k > 1 or prec == "int4") else 3.0,
            isa_eta=isa_eta,
        )
        return float(hw["launch_lat_us"]) + exec_us + epilogue_us

    def _eval_fmoe(
        self,
        hw: Dict[str, Any],
        ctas: int,
        waves: int,
        cap: int,
        meta: Dict[str, Any],
        isa_eta: float = 1.0,
    ) -> float:
        isa_eta = float(isa_eta) * self._backend_eta_scale(meta)
        active_exp = max(1, int(meta.get("active_exp", 1)))
        eff_tok = max(1, int(meta.get("eff_tok_per_exp", 1)))
        inter_l = max(1, int(meta.get("moe_inter_local", 2048)))
        H = max(1, int(meta.get("H", 7168)))
        stage = int(meta.get("stage", 1))
        fm = max(16, int(meta.get("tile_bm", 32)))
        prec = str(meta.get("precision", "fp8")).lower()
        moe_backend = str(meta.get("moe_backend", "aiter_asm")).lower()
        w_bpe = float(meta.get("weight_bpe", _precision_to_bpe(prec)))
        a_bpe = float(meta.get("act_bpe", 1.0 if prec in ("fp8", "int8") else 2.0))

        # Per-expert GEMM dimensions: stage 1 computes fused gate+up (2*inter_l x H); stage 2 computes down (H x inter_l)
        if stage == 1:
            N_eff = 2 * inter_l
            K_eff = H
            out_cols = inter_l  # SwiGLU/GeLU fuses gate*up -> inter_l
        else:
            N_eff = H
            K_eff = inter_l
            out_cols = H

        is_triton_w4a16 = (moe_backend == "triton_w4a16")
        if is_triton_w4a16:
            # Generic ROCm Triton compressed-tensors W4A16 fused_moe (no Marlin/AITER preshuffle):
            #   - Fixed BLOCK_M=64, BLOCK_N=64, BLOCK_K=64 tile work
            #   - High VGPR footprint (~200 VGPRs) caps occupancy to 1 wave/CU
            #   - num_stages=1 blocking s_waitcnt vmcnt(0) exposes HBM latency:
            #     per-wave K-tile fetch = (64*64*w_bpe)/(128B*4 waves) + scale/zp = ~6 cache lines in flight
            #   - Unshuffled INT4 + separate group-32 scale + zero-point streams incur 2x 128B line overfetch
            #   - Serialized load -> bitfield unpack/dequant (~12 VALU ops/weight) -> BF16 MFMA (overlap_p=1.05)
            bm_t, bn_t, bk_t = 64, 64, 64
            m_tiles = max(1, math.ceil(eff_tok / float(bm_t)))
            n_tiles_exp = max(1, math.ceil(N_eff / float(bn_t)))
            ctas_eff = active_exp * m_tiles * n_tiles_exp
            m_padded = m_tiles * bm_t
            total_flops = 2.0 * active_exp * m_padded * N_eff * K_eff
            w_per_exp = N_eff * K_eff * w_bpe * 2.0  # Unshuffled INT4 + scale + zp 128B line overfetch
            w_bytes = active_exp * w_per_exp
            # Unfused Triton writes full 2*inter_l BF16 buffer before silu_and_mul
            a_out_cols = N_eff if stage == 1 else H
            a_bytes = active_exp * m_padded * (K_eff * 2.0 + a_out_cols * 2.0)

            m_per_wave_exp = max(1, min(m_tiles, max(1, int(cap) // max(1, n_tiles_exp))))
            w_strips_exp = max(1, math.ceil(m_tiles / float(m_per_wave_exp)))
            cache_cap = float(hw["l2_bytes"] + hw["mall_bytes"])
            exps_in_wave = max(1, min(active_exp, int(math.ceil(int(cap) / float(max(1, m_tiles * n_tiles_exp))))))
            hit_w = min(1.0, cache_cap / max(1.0, exps_in_wave * w_per_exp))
            hbm_bytes = w_bytes * (1.0 + (1.0 - hit_w) * max(0, w_strips_exp - 1)) + a_bytes
            cache_bytes = w_bytes * hit_w * max(0, w_strips_exp - 1)

            valu_ops = 12.0 * active_exp * N_eff * K_eff * max(1, w_strips_exp)
            if stage == 1:
                valu_ops += 4.0 * active_exp * m_padded * inter_l
            in_flight_t = max(4.0, (bn_t * bk_t * w_bpe) / (float(hw["line_bytes"]) * 4.0) + 1.5)
            exec_us = self._eval_quantized_waves(
                hw, ctas=ctas_eff, cap=cap, waves_per_cu=1,
                total_flops=total_flops,
                total_hbm_bytes=hbm_bytes,
                total_cache_bytes=cache_bytes,
                prec="int4",
                total_valu_ops=valu_ops,
                scattered=True,
                overlap_p=1.05,
                isa_eta=min(isa_eta, 0.45),
                in_flight_lines_override=in_flight_t,
            )
            return float(hw["launch_lat_us"]) + exec_us

        if moe_backend == "triton_bf16":
            # ROCm vLLM Triton fused_moe BF16 fallback (when no native BF16 ASM FMoE .co exists, e.g. gfx950):
            #   - BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, 2 waves/CU (num_stages=2 on CDNA4)
            #   - Unshuffled row-major expert weights + unfused SwiGLU & token permute/unpermute HBM traffic
            #   - Compiler-scheduled BF16 MFMA mainloop without hand-tuned ASM ping-pong (eta <= 0.45)
            bm_t, bn_t = 64, 64
            m_tiles = max(1, math.ceil(eff_tok / float(bm_t)))
            n_tiles_exp = max(1, math.ceil(N_eff / float(bn_t)))
            ctas_eff = active_exp * m_tiles * n_tiles_exp
            m_padded = m_tiles * bm_t
            total_flops = 2.0 * active_exp * m_padded * N_eff * K_eff
            w_per_exp = N_eff * K_eff * w_bpe
            w_bytes = active_exp * w_per_exp
            # Unfused Triton writes full 2*inter_l BF16 buffer in stage 1 + token gather/scatter
            a_out_cols = N_eff if stage == 1 else H
            a_bytes = active_exp * m_padded * (2.0 * K_eff * a_bpe + 2.0 * a_out_cols * 2.0)

            # Non-expert-grouped Triton grid across (M_blocks, N_blocks): cache capacity shared by active experts
            w_strips_exp = max(1, math.ceil(m_tiles / float(max(1, min(m_tiles, max(1, int(cap) // max(1, n_tiles_exp)))))))
            cache_cap = float(hw["l2_bytes"] + hw["mall_bytes"])
            hit_w = min(1.0, cache_cap / max(1.0, w_bytes))
            hbm_bytes = w_bytes * (1.0 + (1.0 - hit_w) * max(0, w_strips_exp - 1)) + a_bytes
            cache_bytes = w_bytes * hit_w * max(0, w_strips_exp - 1)
            valu_ops = (4.0 * active_exp * m_padded * inter_l) if stage == 1 else (2.0 * active_exp * m_padded * H)
            exec_us = self._eval_quantized_waves(
                hw, ctas=ctas_eff, cap=cap, waves_per_cu=2,
                total_flops=total_flops,
                total_hbm_bytes=hbm_bytes,
                total_cache_bytes=cache_bytes,
                prec="bf16",
                total_valu_ops=valu_ops,
                scattered=True,
                overlap_p=2.0,
                isa_eta=min(isa_eta, 0.45),
            )
            return float(hw["launch_lat_us"]) + exec_us

        eff_bm = 16 if eff_tok <= 16 else fm
        m_padded = math.ceil(eff_tok / float(eff_bm)) * eff_bm
        m_tiles = max(1, math.ceil(eff_tok / float(fm)))

        total_flops = 2.0 * active_exp * m_padded * N_eff * K_eff
        w_per_exp = N_eff * K_eff * w_bpe
        w_bytes = active_exp * w_per_exp
        a_bytes = active_exp * eff_tok * (K_eff * a_bpe + out_cols * (2.0 if stage == 2 else a_bpe))

        # Grouped-by-expert CTA scheduling (AITER 2-stage / FlyDSL / CK grouped MoE):
        # All m_tiles of a single active expert execute together across CUs, reusing that expert's
        # weight matrix `w_per_exp` in L2+MALL rather than evicting all active experts per M-tile.
        n_tiles_exp = max(1, int(ctas) // max(1, active_exp * m_tiles))
        m_per_wave_exp = max(1, min(m_tiles, max(1, int(cap) // max(1, n_tiles_exp))))
        w_strips_exp = max(1, math.ceil(m_tiles / float(m_per_wave_exp)))
        cache_cap = float(hw["l2_bytes"] + hw["mall_bytes"])
        exps_in_wave = max(1, min(active_exp, int(math.ceil(int(cap) / float(max(1, m_tiles * n_tiles_exp))))))
        hit_w = min(1.0, cache_cap / max(1.0, exps_in_wave * w_per_exp))
        hbm_bytes = w_bytes * (1.0 + (1.0 - hit_w) * max(0, w_strips_exp - 1)) + a_bytes
        cache_bytes = w_bytes * hit_w * max(0, w_strips_exp - 1)

        valu_ops = 0.0
        eff_waves = waves
        if prec == "int4" or (prec in ("fp4", "fp6") and int(hw["cdna_gen"]) < 4):
            # Optimized pre-shuffled W4A16 (FlyDSL / AITER): bitfield unpack + group-32 scale FMA (~6 VALU ops/weight)
            valu_ops += 6.0 * active_exp * N_eff * K_eff * max(1, w_strips_exp)
            eff_waves = min(waves, 2)
        elif prec == "fp8":
            valu_ops += 2.0 * active_exp * m_padded * N_eff * max(1.0, K_eff / 128.0)
        if stage == 1:
            # Fused SiLU/SwiGLU elementwise activation on intermediate buffer
            valu_ops += 4.0 * active_exp * eff_tok * inter_l

        exec_us = self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=eff_waves,
            total_flops=total_flops,
            total_hbm_bytes=hbm_bytes,
            total_cache_bytes=cache_bytes,
            prec=prec,
            total_valu_ops=valu_ops,
            scattered=True,  # Non-contiguous per-expert weight pointers & token gather/scatter
            overlap_p=2.5,
            isa_eta=isa_eta,
        )
        return float(hw["launch_lat_us"]) + exec_us

    def _eval_mla_decode(
        self,
        hw: Dict[str, Any],
        ctas: int,
        waves: int,
        cap: int,
        meta: Dict[str, Any],
        reduce_bytes: int = 0,
        isa_eta: float = 1.0,
    ) -> float:
        isa_eta = float(isa_eta) * self._backend_eta_scale(meta)
        seqs = max(1, int(meta.get("seqs", 1)))
        q_len = max(1, int(meta.get("q_len", 1)))
        hl = max(1, int(meta.get("heads_local", 16)))
        kv_len = max(1, int(meta.get("kv_len", 1024)))
        kv_lora = max(64, int(meta.get("kv_lora", 512)))
        qk_rope = max(0, int(meta.get("qk_rope", 64)))
        kv_bpe = float(meta.get("kv_bpe", 1.0))
        head_groups = max(1, int(meta.get("head_groups", 1)))
        prec = str(meta.get("precision", "fp8" if kv_bpe <= 1.05 else "bf16")).lower()

        kv_dim = kv_lora + qk_rope
        # Latent KV is shared across all heads in a head group (one read per sequence per head group)
        kv_unique = seqs * kv_len * kv_dim * kv_bpe
        q_o_bytes = seqs * q_len * hl * (kv_dim + kv_lora) * 2.0
        unique_bytes = kv_unique + q_o_bytes
        reloaded_bytes = max(0.0, (head_groups - 1) * kv_unique)
        cache_cap = float(hw["l2_bytes"] + hw["mall_bytes"])
        hit_cache = min(1.0, cache_cap / max(1.0, kv_unique))
        hbm_bytes = unique_bytes + (1.0 - hit_cache) * reloaded_bytes
        cache_bytes = hit_cache * reloaded_bytes

        # Stage 1 partial output write when split-KV is active
        if reduce_bytes > 0:
            hbm_bytes += float(reduce_bytes)

        # MFMA FLOPs: Q(q_len, kv_dim) @ K_lat(kv_len, kv_dim)^T + P(q_len, kv_len) @ V_lat(kv_len, kv_lora)
        total_flops = 2.0 * seqs * q_len * hl * kv_len * (kv_dim + kv_lora)
        sfu_ops = 2.0 * seqs * q_len * hl * kv_len  # exp2 + rcp for online softmax

        stage1_us = float(hw["launch_lat_us"]) + self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=waves,
            total_flops=total_flops,
            total_hbm_bytes=hbm_bytes,
            total_cache_bytes=cache_bytes,
            prec=prec,
            total_sfu_ops=sfu_ops,
            scattered=True,  # Paged KV block table indirection
            overlap_p=2.5,
            isa_eta=isa_eta,
        )

        stage2_us = 0.0
        if reduce_bytes > 0:
            s2_ctas = max(1, min(cap, seqs * q_len * head_groups))
            bw_s2 = self._effective_hbm_bw_gbps(hw, s2_ctas, waves_per_cu=4, scattered=False)
            stage2_us = 0.75 * float(hw["launch_lat_us"]) + (float(reduce_bytes) * 1.25) / (bw_s2 * 1e3)
        return stage1_us + stage2_us

    def _eval_gqa_decode(
        self,
        hw: Dict[str, Any],
        ctas: int,
        waves: int,
        cap: int,
        meta: Dict[str, Any],
        isa_eta: float = 1.0,
    ) -> float:
        isa_eta = float(isa_eta) * self._backend_eta_scale(meta)
        seqs = max(1, int(meta.get("seqs", 1)))
        q_len = max(1, int(meta.get("q_len", 1)))
        hl = max(1, int(meta.get("heads_local", 8)))
        kvl = max(1, int(meta.get("kv_heads_local", 1)))
        hd = max(32, int(meta.get("head_dim", 128)))
        kv_len = max(1, int(meta.get("kv_len", 1024)))
        kv_bpe = float(meta.get("kv_bpe", 2.0))
        prec = str(meta.get("precision", "fp8" if kv_bpe <= 1.05 else "bf16")).lower()

        kv_bytes = seqs * kv_len * 2 * kvl * hd * kv_bpe
        q_o_bytes = seqs * q_len * hl * 2 * hd * 2.0
        total_flops = 4.0 * seqs * q_len * hl * kv_len * hd
        sfu_ops = 2.0 * seqs * q_len * hl * kv_len

        exec_us = self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=waves,
            total_flops=total_flops,
            total_hbm_bytes=kv_bytes + q_o_bytes,
            total_cache_bytes=0.0,
            prec=prec,
            total_sfu_ops=sfu_ops,
            scattered=True,  # Paged KV blocks
            overlap_p=2.5,
            isa_eta=isa_eta,
        )
        return float(hw["launch_lat_us"]) + exec_us

    def _eval_fmha_prefill(
        self,
        hw: Dict[str, Any],
        ctas: int,
        waves: int,
        cap: int,
        meta: Dict[str, Any],
        isa_eta: float = 1.0,
    ) -> float:
        isa_eta = float(isa_eta) * self._backend_eta_scale(meta)
        pf_tok = max(1, int(meta.get("pf_tokens", 512)))
        pf_kv = max(pf_tok, int(meta.get("pf_kv_len", pf_tok)))
        hl = max(1, int(meta.get("heads_local", 16)))
        kvl = max(1, int(meta.get("kv_heads_local", hl)))
        qk_dim = max(32, int(meta.get("qk_dim", 128)))
        v_dim = max(32, int(meta.get("v_dim", 128)))
        kv_bpe = float(meta.get("kv_bpe", 2.0))
        prec = str(meta.get("precision", "fp8" if int(hw["cdna_gen"]) >= 4 else "bf16")).lower()

        # Causal mask: each query token attends to prefix (pf_kv - pf_tok) + half of current chunk
        eff_kv = max(1.0, (pf_kv - pf_tok) + 0.5 * pf_tok)
        total_flops = 2.0 * pf_tok * eff_kv * hl * (qk_dim + v_dim)
        sfu_ops = 2.0 * pf_tok * eff_kv * hl  # online softmax exp2 + rcp

        # FlashAttention streams Q/O once (non-temporal w.r.t. KV reuse) and reuses each KV head
        # across its Q-blocks on the active CUs in MALL/L2.
        q_tile = 256.0 if int(hw["cdna_gen"]) >= 4 else 128.0
        q_blocks = max(1, math.ceil(pf_tok / q_tile))
        q_o_bytes = pf_tok * hl * (qk_dim + v_dim) * 2.0
        kv_per_head = pf_kv * (qk_dim + v_dim) * kv_bpe
        kv_unique = kv_per_head * kvl
        reloaded_kv = max(0.0, (q_blocks * (hl / float(kvl)) - 1.0) * kv_unique * 0.5)
        active_kv_heads = min(kvl, max(1, math.ceil(float(cap) / float(q_blocks))))
        active_kv_ws = kv_per_head * active_kv_heads
        cache_cap = float(hw["l2_bytes"] + hw["mall_bytes"])
        hit_cache = min(1.0, cache_cap / max(1.0, active_kv_ws))
        hbm_bytes = q_o_bytes + kv_unique + (1.0 - hit_cache) * reloaded_kv
        cache_bytes = hit_cache * reloaded_kv

        exec_us = self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=waves,
            total_flops=total_flops,
            total_hbm_bytes=hbm_bytes,
            total_cache_bytes=cache_bytes,
            prec=prec,
            total_sfu_ops=sfu_ops,
            scattered=False,
            overlap_p=3.0,
            isa_eta=isa_eta,
        )
        return float(hw["launch_lat_us"]) + exec_us

    def _eval_topk(
        self,
        hw: Dict[str, Any],
        ctas: int,
        waves: int,
        cap: int,
        meta: Dict[str, Any],
    ) -> float:
        M = max(1, int(meta.get("M", 1)))
        n_routed = max(2, int(meta.get("n_routed", 256)))
        topk = max(1, int(meta.get("topk", 8)))
        b = normalize_backend((meta or {}).get("backend", ""))
        vscale = 1.0
        launch_mult = 1.0
        if b and b not in ("aiter", "mori", "rccl", "atom"):
            tr = get_backend_traits(b)
            vscale = float(tr.get("valu_scale", 1.0))
            launch_mult = float(tr.get("launch_multiplier", 1.0))
        hbm_bytes = M * n_routed * 4.0 + M * topk * 8.0
        valu_ops = M * n_routed * (6.0 + math.log2(max(2, n_routed))) * vscale
        sfu_ops = M * n_routed * 2.0 * vscale
        exec_us = self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=waves,
            total_flops=0.0,
            total_hbm_bytes=hbm_bytes,
            total_cache_bytes=0.0,
            prec="bf16",
            total_valu_ops=valu_ops,
            total_sfu_ops=sfu_ops,
            scattered=False,
            overlap_p=2.0,
        )
        return float(hw["launch_lat_us"]) * launch_mult + exec_us

    def _infer_legacy_meta(
        self,
        hw: Dict[str, Any],
        co_name: str,
        ctas: int,
        loop_iters: int,
        sharing_mode: str,
        grid_dim: Optional[Tuple[int, int, int]],
    ) -> Tuple[str, Dict[str, Any]]:
        """Reconstruct physical dimensions from CTA grid & .co name when caller omits op_meta."""
        co_s = str(co_name).lower()
        prec = _infer_precision_from_co(co_s)
        w_bpe = _precision_to_bpe(prec)
        if "topk" in co_s:
            return "topk", {"M": max(1, int(ctas) * 12), "n_routed": 256, "topk": 8}
        if "fmoe" in co_s or sharing_mode == "moe-decode":
            bm, bn, bk = (32, 256, 128)
            is_s2 = ("stage2" in co_s or "2stages" in co_s or "s2" in co_s)
            m_t = grid_dim[0] if (grid_dim and len(grid_dim) >= 2) else 1
            act_exp = grid_dim[1] if (grid_dim and len(grid_dim) >= 2) else max(1, int(ctas) // 8)
            n_t = max(1, int(ctas) // max(1, act_exp * m_t))
            return "fmoe", {
                "stage": 2 if is_s2 else 1,
                "active_exp": act_exp,
                "eff_tok_per_exp": max(1, m_t * bm),
                "moe_inter_local": (max(1, int(loop_iters)) * bk) if is_s2 else (n_t * bn),
                "H": (n_t * 128) if is_s2 else (max(1, int(loop_iters)) * bk),
                "tile_bm": bm,
                "precision": prec,
                "weight_bpe": w_bpe,
            }
        if "mla" in co_s or sharing_mode == "mla-stage1":
            seqs = grid_dim[0] if (grid_dim and len(grid_dim) >= 3) else 1
            hg = grid_dim[1] if (grid_dim and len(grid_dim) >= 3) else 1
            splits = grid_dim[2] if (grid_dim and len(grid_dim) >= 3) else 1
            qh = 64 if int(hw["cdna_gen"]) >= 4 else 16
            return "mla_decode", {
                "seqs": seqs, "q_len": 1, "heads_local": hg * qh, "head_groups": hg,
                "kv_len": max(64, int(loop_iters) * 64 * splits),
                "kv_lora": 512, "qk_rope": 64, "kv_bpe": 1.0 if prec == "fp8" else 2.0,
                "precision": prec,
            }
        if "pa_" in co_s:
            return "gqa_decode", {
                "seqs": max(1, int(ctas) // 8), "q_len": 1, "heads_local": 64, "kv_heads_local": 8,
                "head_dim": 128, "kv_len": max(16, int(loop_iters) * 16),
                "kv_bpe": 1.0 if prec in ("fp8", "int8") else 2.0, "precision": prec,
            }
        if "fmha" in co_s or "fwd_hd" in co_s:
            return "fmha_prefill", {
                "pf_tokens": max(128, (int(ctas) // 16) * 128), "pf_kv_len": max(128, int(loop_iters) * 128),
                "heads_local": 16, "kv_heads_local": 16, "qk_dim": 128, "v_dim": 128,
                "kv_bpe": 1.0 if prec == "fp8" else 2.0, "precision": prec,
            }
        # Default: GEMM
        bm = 80 if ("80x" in co_s or int(hw["cdna_gen"]) >= 4) else 128
        bn = 64 if "x64" in co_s else 128
        bk = 128
        if grid_dim and len(grid_dim) >= 2:
            m_t, n_t = max(1, int(grid_dim[0])), max(1, int(grid_dim[1]))
            M = m_t * bm
            N = n_t * bn
        else:
            m_t = max(1, int(math.sqrt(max(1, int(ctas)))))
            n_t = max(1, int(math.ceil(max(1, int(ctas)) / float(m_t))))
            M, N = m_t * bm, n_t * bn
        K = max(1, int(loop_iters)) * bk
        return "gemm", {
            "B_heads": 1, "M": M, "N": N, "K": K,
            "tile_bm": bm, "tile_bn": bn, "precision": prec, "weight_bpe": w_bpe,
        }

    # ------------------------------------------------------------------
    # OperatorOracle Public Interface
    # ------------------------------------------------------------------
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
        op_meta: Optional[Dict[str, Any]] = None,
    ):
        self.sim_calls += 1
        hw = self._hw(arch)
        cap = self._effective_cap(hw, scale_ctas_cap)
        ctas_i = max(1, int(ctas))
        waves_i = max(1, int(waves))

        if op_meta:
            op_kind = str(op_meta.get("op_type", "gemm")).lower()
            meta = op_meta
        else:
            op_kind, meta = self._infer_legacy_meta(hw, co_name, ctas_i, int(loop_iters), sharing_mode, grid_dim)

        isa_eta = _co_mainloop_mfma_duty_cycle(co_name, int(hw["cdna_gen"]))
        if op_kind in ("gemm", "bmm"):
            us = self._eval_gemm_like(hw, ctas_i, waves_i, cap, meta, isa_eta=isa_eta)
        elif op_kind in ("fmoe", "fmoe_s1", "fmoe_s2"):
            us = self._eval_fmoe(hw, ctas_i, waves_i, cap, meta, isa_eta=isa_eta)
        elif op_kind == "mla_decode":
            us = self._eval_mla_decode(hw, ctas_i, waves_i, cap, meta, reduce_bytes=0, isa_eta=isa_eta)
        elif op_kind == "gqa_decode":
            us = self._eval_gqa_decode(hw, ctas_i, waves_i, cap, meta, isa_eta=isa_eta)
        elif op_kind == "fmha_prefill":
            us = self._eval_fmha_prefill(hw, ctas_i, waves_i, cap, meta, isa_eta=isa_eta)
        elif op_kind == "topk":
            us = self._eval_topk(hw, ctas_i, waves_i, cap, meta)
        else:
            us = self._eval_gemm_like(hw, ctas_i, waves_i, cap, meta, isa_eta=isa_eta)
        return {"us": round(us, 3)}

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
        op_meta: Optional[Dict[str, Any]] = None,
    ):
        self.sim_calls += 1
        hw = self._hw(arch)
        cap = self._effective_cap(hw, cus)
        if op_meta:
            meta = op_meta
        else:
            _, meta = self._infer_legacy_meta(hw, co_name, int(mla_ctas), int(kv_iters), "mla-stage1", grid_dim)
        isa_eta = _co_mainloop_mfma_duty_cycle(co_name, int(hw["cdna_gen"]))
        us = self._eval_mla_decode(
            hw, max(1, int(mla_ctas)), max(1, int(waves)), cap, meta,
            reduce_bytes=max(0, int(reduce_bytes)), isa_eta=isa_eta,
        )
        return round(us, 3)

    def _glue_stream_latency(self, arch, total_bytes, valu_per_line=4, cus=304, backend="", sfu_per_line=0):
        hw = self._hw(arch)
        nbytes = max(128.0, float(total_bytes))
        cap = self._effective_cap(hw, cus)
        b = normalize_backend(backend)
        if b in ("", "aiter", "mori", "rccl", "atom") and int(sfu_per_line) == 0:
            # Exact legacy AITER/neutral formula (keeps bit-compatible results for existing flows)
            active_cus = max(1, min(cap, int(math.ceil(nbytes / 4096.0))))
            bw = self._effective_hbm_bw_gbps(hw, active_cus, waves_per_cu=4, scattered=False)
            t_mem_us = nbytes / (bw * 1e3)
            valu_ops = (nbytes / float(hw["line_bytes"])) * float(valu_per_line) * 64.0
            t_valu_us = valu_ops / (active_cus * float(hw["valu_ops_clk_cu"]) * float(hw["freq_boost_ghz"]) * 1e3)
            return 0.75 * float(hw["launch_lat_us"]) + math.sqrt(t_mem_us * t_mem_us + t_valu_us * t_valu_us)
        traits = get_backend_traits(b or "aiter")
        active_cus = max(1, min(cap, int(math.ceil(nbytes / 4096.0))))
        bw = self._effective_hbm_bw_gbps(
            hw, active_cus, waves_per_cu=max(1, int(traits.get("waves_per_cu", 4))), scattered=False,
        )
        t_mem_us = nbytes / (bw * 1e3)
        lines = nbytes / float(hw["line_bytes"])
        vscale = float(traits.get("valu_scale", 1.0))
        valu_ops = lines * float(valu_per_line) * 64.0 * vscale
        t_valu_us = valu_ops / (active_cus * float(hw["valu_ops_clk_cu"]) * float(hw["freq_boost_ghz"]) * 1e3)
        sfu_ops = lines * float(sfu_per_line) * 64.0 * vscale
        t_sfu_us = (
            sfu_ops / (active_cus * float(hw["sfu_ops_clk_cu"]) * float(hw["freq_boost_ghz"]) * 1e3)
            if sfu_ops > 0.0 else 0.0
        )
        t_comp_us = math.sqrt(t_valu_us * t_valu_us + t_sfu_us * t_sfu_us)
        launch = 0.75 * float(hw["launch_lat_us"]) * float(traits.get("launch_multiplier", 1.0))
        return launch + math.sqrt(t_mem_us * t_mem_us + t_comp_us * t_comp_us)

    def run_glue_stream(self, arch, total_bytes, valu_per_line=4, cus=304, tag="glue", backend="", op_meta=None):
        self.sim_calls += 1
        sfu_per_line = int((op_meta or {}).get("sfu_per_line", 0) or 0)
        us = self._glue_stream_latency(
            arch, total_bytes, valu_per_line=valu_per_line, cus=cus,
            backend=backend, sfu_per_line=sfu_per_line,
        )
        return round(us, 3)

    def run_operator(self, arch, op_type, params=None, backend="", cus=304, catalog_path=""):
        """
        Evaluate a catalog operator (including new glue/activation/norm/rope/quant/KV/sampling/
        indexer ops) with backend-aware first-principles cost modelling.
        """
        from .op_catalog import infer_role, resolve_operator_backend

        self.sim_calls += 1
        hw = self._hw(arch)
        cap = self._effective_cap(hw, cus)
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
        b_meta = {"backend": eff_backend}

        # Existing real-.co operator families keep their dedicated physical models.
        if ot in ("gemm", "bmm"):
            w = estimate_operator_work(ot, p)
            tile = w["tile"] or (128, 128, 128)
            meta = dict(p)
            meta.setdefault("tile_bm", tile[0])
            meta.setdefault("tile_bn", tile[1])
            meta.setdefault("tile_bk", tile[2])
            meta.setdefault("precision", w["precision"])
            meta.setdefault("weight_bpe", w["weight_bpe"])
            meta.setdefault("act_bpe", w["act_bpe"])
            meta.setdefault("out_bpe", w["out_bpe"])
            meta.update(b_meta)
            ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
            waves = max(1, int(p.get("waves", 4)))
            us = self._eval_gemm_like(hw, ctas, waves, cap, meta, isa_eta=1.0)
            return {"us": round(us, 3)}
        if ot in ("mla_decode", "mla_attn"):
            w = estimate_operator_work("mla_decode", p)
            meta = dict(p)
            meta.update(b_meta)
            ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
            waves = max(1, int(p.get("waves", 4)))
            us = self._eval_mla_decode(
                hw, ctas, waves, cap, meta,
                reduce_bytes=int(p.get("reduce_bytes", 0) or 0), isa_eta=1.0,
            )
            return {"us": round(us, 3)}
        if ot in ("fmha_prefill", "attention", "flash_attention", "sparse_attention", "sliding_attention"):
            w = estimate_operator_work(ot, p)
            meta = dict(p)
            meta.setdefault("pf_tokens", int(p.get("pf_tokens", p.get("M", 512))))
            meta.setdefault("pf_kv_len", int(p.get("pf_kv_len", p.get("kv_len", 4096))))
            meta.setdefault("heads_local", int(p.get("heads_local", p.get("n_heads", 16))))
            meta.setdefault("kv_heads_local", int(p.get("kv_heads_local", meta["heads_local"])))
            meta.setdefault("qk_dim", int(p.get("qk_dim", p.get("head_dim", 128))))
            meta.setdefault("v_dim", int(p.get("v_dim", meta["qk_dim"])))
            meta.setdefault("kv_bpe", float(p.get("kv_bpe", 2.0)))
            meta.update(b_meta)
            ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
            waves = max(1, int(p.get("waves", 4)))
            us = self._eval_fmha_prefill(hw, ctas, waves, cap, meta, isa_eta=1.0)
            return {"us": round(us, 3)}
        if ot in ("gqa_decode", "gqa_attn", "paged_attn"):
            w = estimate_operator_work("gqa_decode", p)
            meta = dict(p)
            meta.setdefault("seqs", int(p.get("seqs", 1)))
            meta.setdefault("q_len", int(p.get("q_len", 1)))
            meta.setdefault("heads_local", int(p.get("heads_local", 8)))
            meta.setdefault("kv_heads_local", int(p.get("kv_heads_local", 1)))
            meta.setdefault("head_dim", int(p.get("head_dim", 128)))
            meta.setdefault("kv_len", int(p.get("kv_len", 1024)))
            meta.setdefault("kv_bpe", float(p.get("kv_bpe", 2.0)))
            meta.update(b_meta)
            ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
            waves = max(1, int(p.get("waves", 4)))
            us = self._eval_gqa_decode(hw, ctas, waves, cap, meta, isa_eta=1.0)
            return {"us": round(us, 3)}
        if ot in ("fmoe", "fmoe_s1", "fmoe_s2"):
            w = estimate_operator_work(ot, p)
            meta = dict(p)
            meta.setdefault("stage", int(p.get("stage", 2 if ot == "fmoe_s2" else 1)))
            meta.setdefault("active_exp", int(p.get("active_exp", 1)))
            meta.setdefault("eff_tok_per_exp", int(p.get("eff_tok_per_exp", 1)))
            meta.setdefault("moe_inter_local", int(p.get("moe_inter_local", p.get("n_local", 2048))))
            meta.setdefault("H", int(p.get("H", p.get("K", 7168))))
            meta.setdefault("tile_bm", int(p.get("tile_bm", 32)))
            meta.setdefault("precision", w["precision"])
            meta.setdefault("weight_bpe", w["weight_bpe"])
            meta.setdefault("act_bpe", w["act_bpe"])
            meta.update(b_meta)
            ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
            waves = max(1, int(p.get("waves", 4)))
            us = self._eval_fmoe(hw, ctas, waves, cap, meta, isa_eta=1.0)
            return {"us": round(us, 3)}
        if ot == "topk":
            w = estimate_operator_work("topk", p)
            meta = dict(p)
            meta.update(b_meta)
            ctas = max(1, int(p.get("ctas") or w.get("ctas_hint") or 1))
            waves = max(1, int(p.get("waves", 4)))
            us = self._eval_topk(hw, ctas, waves, cap, meta)
            return {"us": round(us, 3)}

        if ot == "glue":
            g = estimate_operator_work("glue", p)
            us = self._glue_stream_latency(
                arch, g["hbm_bytes"], valu_per_line=int(g["valu_per_line"]),
                cus=cus, backend=eff_backend, sfu_per_line=int(g["sfu_per_line"]),
            )
            return {"us": round(us, 3)}

        # New catalog operators (activation / norm / rope / kv_cache / quant / dequant /
        # sampling / dsa_indexer / moe_align / embedding / etc.)
        w = estimate_operator_work(ot, p)
        nbytes = float(w["hbm_bytes"])
        flops = float(w["flops"])
        valu_scale = float(traits.get("valu_scale", 1.0))
        valu_ops = float(w["valu_ops"]) * valu_scale
        sfu_ops = float(w["sfu_ops"]) * valu_scale
        scattered = bool(w.get("scattered", False))
        ctas = int(p.get("ctas") or w.get("ctas_hint") or min(cap, max(8, int(math.ceil(nbytes / 4096.0)))))
        ctas = max(1, min(ctas, max(cap * 8, 1)))
        waves = max(1, int(p.get("waves", traits.get("waves_per_cu", 4))))
        isa_eta = float(traits.get("isa_eta", 0.85)) if flops > 0.0 else 1.0
        exec_us = self._eval_quantized_waves(
            hw, ctas=ctas, cap=cap, waves_per_cu=waves,
            total_flops=flops, total_hbm_bytes=nbytes, total_cache_bytes=0.0,
            prec=str(w.get("precision", "bf16")),
            total_valu_ops=valu_ops, total_sfu_ops=sfu_ops,
            scattered=scattered,
            overlap_p=float(traits.get("overlap_p", 3.0)),
            isa_eta=isa_eta,
        )
        launch = float(hw["launch_lat_us"]) * float(traits.get("launch_multiplier", 1.0))
        return {"us": round(launch + exec_us, 3)}

    def _eval_rdma_fabric(
        self,
        hw: Dict[str, Any],
        num_nodes: int,
        rdma_bw_gbps: Optional[float] = None,
        rdma_lat_us: Optional[float] = None,
    ) -> Tuple[float, float]:
        """
        Return (eff_rdma_gbs, one_way_hop_us) for rail-optimized fat-tree RoCEv2/IB fabric.
        `rdma_bw_gbps` if supplied is raw link line-rate in Gb/s (e.g. 400 or 800).
        """
        wire_eff = float(hw.get("rdma_wire_eff", 0.88))
        raw_gbs = (float(rdma_bw_gbps) / 8.0) if (rdma_bw_gbps is not None and float(rdma_bw_gbps) > 0.0) else float(hw.get("rdma_raw_gbs", 50.0))
        eff_gbs = max(1.0, raw_gbs * wire_eff)
        base_hop = float(rdma_lat_us) if (rdma_lat_us is not None and float(rdma_lat_us) > 0.0) else float(hw.get("rdma_hop_lat_us", 2.2))
        # Fat-tree rail switch tiers: <=8 nodes (64 GPUs) fits in 1 leaf tier; >8 nodes (128+ GPUs) crosses spine
        extra_tiers = max(0, int(math.ceil(math.log2(max(1, num_nodes)) / 3.0)) - 1)
        one_way_us = base_hop + 0.7 * float(extra_tiers)
        return eff_gbs, one_way_us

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
        """
        First-principles single-node OAM UBB full-mesh xGMI3 and multi-node (16/32/64/128+ GPU)
        2-level hierarchical xGMI3 + rail-optimized RDMA/RoCEv2 collective timing:
          - Single-node (num_gpus <= gpus_per_node):
              * Per-link xGMI3 payload BW = xgmi_raw_gbs * (128 / 170)
              * AllReduce: min(OneShot direct pull, TwoShot RS+AG)
              * All-to-All: striped across (N - 1) direct xGMI3 peer links
          - Multi-node (num_gpus > gpus_per_node, N_nodes = ceil(N / g)):
              * p2p: single inter-node RDMA send/recv for Pipeline Parallelism stage handoff
              * allreduce: 3-phase hierarchical Intra-Node xGMI3 RS -> Inter-Node RDMA
                Rabenseifner/Recursive-Halving-Doubling AR (on S/g per rail) -> Intra-Node xGMI3 AG
              * alltoall: DeepEP / MoRI-EP 2-level hierarchical Dispatch/Combine with exact
                per-node token deduplication factor gamma = (1 - (1 - 1/N_nodes)^topk) / (topk/N_nodes)
                and overlapped NIC RDMA + intra-node xGMI3 fanout.
        """
        self.sim_calls += 1
        hw = self._hw(multi_arch)
        n = max(2, int(num_gpus))
        gpn = max(1, int(gpus_per_node or hw.get("gpus_per_node", 8)))
        raw_link_bw = float(hw["xgmi_raw_gbs"]) * float(hw["xgmi_wire_eff"])  # GB/s unidirectional payload per Scale-Up link
        intra_peers_eff = max(1, min(n, gpn) - 1)
        su_links = float(hw.get("xgmi_links_per_gpu", intra_peers_eff) or intra_peers_eff)
        su_topo = str(hw.get("scale_up_topology") or "full_mesh").lower()
        if su_topo == "ring":
            eff_links_per_peer = min(2.0, su_links) / float(intra_peers_eff)
        elif su_topo in ("torus", "torus_2d"):
            eff_links_per_peer = min(4.0, su_links) / float(intra_peers_eff)
        else:
            # full_mesh / nvswitch / switch / ualink_switch: aggregate egress distributed across active intra-node peers
            eff_links_per_peer = su_links / float(intra_peers_eff) if ("xgmi_links_per_gpu" in hw) else 1.0
        link_bw = max(1e-3, raw_link_bw * eff_links_per_peer)
        prop_us = float(hw["xgmi_prop_us"])
        launch_us = float(hw["launch_lat_us"])
        hbm_bw = float(hw["hbm_peak_gbps"]) * float(hw["hbm_stream_eff"])
        s = max(0.0, float(msg_bytes))

        if mode == "p2p":
            num_nodes = max(2, int(math.ceil(n / float(gpn)))) if n > gpn else 2
            rdma_bw, one_way_us = self._eval_rdma_fabric(hw, num_nodes, rdma_bw_gbps, rdma_lat_us)
            t_p2p = launch_us + one_way_us + (s / (rdma_bw * 1e3)) + (2.0 * s / (hbm_bw * 1e3))
            return round(t_p2p, 3)

        # --- Single-Node OAM UBB Full-Mesh xGMI3 (unchanged 8-GPU path) ---
        if n <= gpn:
            peers = n - 1
            if mode == "xgpu_barrier":
                return round(launch_us + 2.0 * prop_us, 3)

            sync_rtt_us = 2.0 * prop_us * max(1.0, math.log2(float(n)))
            if mode == "allreduce":
                t_oneshot = launch_us + 2.0 * prop_us + (s / (link_bw * 1e3)) + (2.0 * s / (hbm_bw * 1e3))
                t_twoshot = launch_us + sync_rtt_us + 2.0 * prop_us + ((2.0 * s / float(n)) / (link_bw * 1e3)) + (3.0 * s / (hbm_bw * 1e3))
                return round(min(t_oneshot, t_twoshot), 3)

            per_link_bytes = s / float(peers)
            t_a2a = launch_us + sync_rtt_us + (per_link_bytes / (link_bw * 1e3)) + (2.0 * s / (hbm_bw * 1e3))
            return round(t_a2a, 3)

        # --- Multi-Node Hierarchical xGMI3 + Rail-Optimized RDMA/RoCEv2 (16/32/64/128+ GPUs) ---
        num_nodes = max(2, int(math.ceil(n / float(gpn))))
        intra_g = min(n, gpn)
        intra_peers = max(1, intra_g - 1)
        rdma_bw, one_way_rdma_us = self._eval_rdma_fabric(hw, num_nodes, rdma_bw_gbps, rdma_lat_us)
        log_nodes = max(1.0, math.ceil(math.log2(float(num_nodes))))

        if mode == "xgpu_barrier":
            t_intra_bar = 2.0 * prop_us
            t_inter_bar = 2.0 * log_nodes * one_way_rdma_us
            return round(launch_us + t_intra_bar + t_inter_bar, 3)

        if mode == "allreduce":
            # Phase 1 & 3: Intra-node ReduceScatter + AllGather over xGMI3 full mesh
            intra_sync = 2.0 * prop_us * max(1.0, math.log2(float(intra_g)))
            t_intra_rs_ag = intra_sync + ((2.0 * s / float(intra_g)) / (link_bw * 1e3)) + (3.0 * s / (hbm_bw * 1e3))
            # Phase 2: Inter-node AllReduce on shard S/g across N_nodes parallel NIC rails
            # Recursive Halving-Doubling (Rabenseifner): 2*log2(N_nodes) hops + 2*(N_nodes-1)/N_nodes * (S/g) / BW_rdma
            rail_shard = s / float(intra_g)
            inter_factor = 2.0 * float(num_nodes - 1) / float(num_nodes)
            t_inter_rhd = (
                2.0 * log_nodes * one_way_rdma_us
                + (inter_factor * rail_shard / (rdma_bw * 1e3))
                + (2.0 * rail_shard / (hbm_bw * 1e3))
            )
            # For tiny messages, direct flat tree over RDMA can beat RS+AG overhead
            t_flat_tree = (
                2.0 * math.ceil(math.log2(float(n))) * one_way_rdma_us
                + (2.0 * s / (rdma_bw * 1e3))
                + (2.0 * s / (hbm_bw * 1e3))
            )
            return round(launch_us + min(t_intra_rs_ag + t_inter_rhd, t_flat_tree), 3)

        # Multi-Node Hierarchical All-to-All (DeepEP / MoRI-EP 2-level Dispatch / Combine)
        # msg_bytes `s` is total remote payload per GPU across all (N - 1) remote GPUs.
        f_intra = float(intra_g - 1) / float(n - 1)
        f_inter = float(n - intra_g) / float(n - 1)

        # Exact expected node-level deduplication when topk > 1 hits multiple experts on same remote node:
        # gamma = (1 - (1 - 1/N_nodes)^topk) / (topk / N_nodes)
        k_tok = max(1, int(topk))
        p_hit_node = 1.0 - math.pow(1.0 - 1.0 / float(num_nodes), float(k_tok))
        gamma_coalesce = min(1.0, max(1.0 / float(k_tok), p_hit_node / (float(k_tok) / float(num_nodes))))

        s_rdma = s * f_inter * gamma_coalesce
        # Inter-node RDMA phase: NIC QP fanout across (N_nodes - 1) peers + RTT + wire serialization + HBM staging
        # All-to-all tail latency grows mildly with fanout peers (log2(N_nodes) QP doorbell/PFC contention)
        rdma_a2a_lat = 2.0 * one_way_rdma_us + 0.35 * log_nodes
        t_rdma = rdma_a2a_lat + (s_rdma / (rdma_bw * 1e3)) + (2.0 * s_rdma / (hbm_bw * 1e3))

        # Intra-node xGMI3 phase: direct intra-node peers + destination-node fanout of received inter-node tokens
        s_xgmi_total = s * f_intra + s * f_inter * (float(intra_g - 1) / float(intra_g))
        intra_sync = 2.0 * prop_us * max(1.0, math.log2(float(intra_g)))
        t_xgmi = intra_sync + ((s_xgmi_total / float(intra_peers)) / (link_bw * 1e3)) + (2.0 * s_xgmi_total / (hbm_bw * 1e3))

        # DeepEP / MoRI-EP pipelines RDMA NIC transfers with intra-node xGMI3 scatter/gather,
        # with one intra-node forwarding dependency fence (smooth overlap + 0.25 residual serialization)
        t_pipe = max(t_rdma, t_xgmi) + 0.25 * min(t_rdma, t_xgmi)
        return round(launch_us + t_pipe, 3)
    # ------------------------------------------------------------------
    # L2-io / L1-memio die-aware system fabric integration (P2/P3)
    # ------------------------------------------------------------------
    def _arch_key(self, multi_arch: str) -> str:
        s = str(multi_arch or "").lower()
        if "355" in s or "950" in s:
            return "mi355x"
        if "350" in s:
            return "mi350x"
        if "325" in s:
            return "mi325x"
        return "mi300x"

    def system_topology(self, multi_arch: str, num_gpus: int = 8, gpus_per_node: int = 0,
                        nodes: Optional[int] = None, nics_per_gpu: Optional[int] = None):
        """Return (and cache) the die-aware `SystemTopology` for this GPU arch/cluster size."""
        from contracts import build_system_topology
        hw = self._hw(multi_arch)
        gpn = max(1, int(gpus_per_node or hw.get("gpus_per_node", 8)))
        n_gpu = max(1, int(num_gpus))
        if nodes is None:
            nodes = int(math.ceil(n_gpu / float(gpn)))
        key = (self._arch_key(multi_arch), n_gpu, int(nodes), gpn, nics_per_gpu)
        cache = getattr(self, "_sys_topo_cache", None)
        if cache is None:
            cache = {}
            self._sys_topo_cache = cache
        if key not in cache:
            cache[key] = build_system_topology(
                arch=key[0], gpus=n_gpu, nodes=int(nodes), gpus_per_node=gpn, nics_per_gpu=nics_per_gpu,
            )
        return cache[key]

    def run_system_comm(
        self,
        multi_arch: str,
        msg_bytes: int,
        mode: str = "allreduce",
        num_gpus: int = 8,
        gpus_per_node: int = 0,
        *,
        participants: Optional[list] = None,
        algo: str = "auto",
        protocol: str = "auto",
        topk: int = 8,
        fidelity: str = "flow",
        compute_us: float = 0.0,
        overlap: bool = True,
        topology=None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Evaluate a collective on the die-aware L1-memio / L2-io network model.

        Returns the full `IoPerfReport` dict (phase timings, link utilization / queueing /
        credit stalls / ECN marks, per-Die traffic, bottlenecks).  This coexists with the
        legacy `run_xgmi_comm()` scalar oracle; callers can migrate incrementally.
        """
        from modules.kernel_isa.src.l2_io.engine import L2IoEngine
        hw = self._hw(multi_arch)
        gpn = max(1, int(gpus_per_node or hw.get("gpus_per_node", 8)))
        n_gpu = max(2, int(num_gpus))
        topo = topology or self.system_topology(multi_arch, num_gpus=n_gpu, gpus_per_node=gpn)
        key = (topo.name, fidelity)
        cache = getattr(self, "_io_engine_cache", None)
        if cache is None:
            cache = {}
            self._io_engine_cache = cache
        if key not in cache:
            cache[key] = L2IoEngine(topology=topo, fidelity=fidelity)
        eng = cache[key]
        coll_mode = {"p2p": "sendrecv", "xgpu_barrier": "barrier"}.get(str(mode).lower(), str(mode).lower())
        if participants is None:
            if coll_mode == "sendrecv":
                participants = [0, n_gpu - 1]
            else:
                participants = list(range(n_gpu))
        self.sim_calls += 1
        return eng.evaluate(
            coll_mode, int(msg_bytes), participants=participants, algo=algo, protocol=protocol,
            topk=int(topk), compute_us=float(compute_us or 0.0), overlap=bool(overlap),
            metadata=dict(metadata or {}), **kwargs,
        )
