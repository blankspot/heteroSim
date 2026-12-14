"""
modules/kernel_isa/src/fast_oracle.py — Layer 2 `fast` mode OperatorOracle (`CalibratedAnalyticCache`).

Measurement-aligned, physically-parameterized operator & xGMI3 collective cost model:
  - Differentiates CDNA3 (MI300X / gfx942) vs CDNA4 (MI350X / MI355X / gfx950)
  - Preserves partial-wave scaling, operator-class weights (FusedMoE / MLA / PagedAttn / GEMM),
    HBM streaming bandwidth, and xGMI3 AllReduce vs All-to-All latency/bandwidth
  - Supports external calibration JSON overrides for aligning with measured hardware profiles
  - Runs in microseconds with zero C++ subprocess overhead.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, Optional

DEFAULT_FAST_ORACLE_PARAMS: Dict[str, Dict[str, float]] = {
    "gfx942": {
        "base_us": 4.5,
        "iter_us": 0.72,
        "fmoe_mult": 1.15,
        "attn_mult": 0.85,
        "partial_wave_floor": 0.15,
        "mla_base_us": 5.5,
        "mla_iter_us": 0.85,
        "mla_partial_wave_floor": 0.20,
        "mla_stage2_base_us": 2.5,
        "hbm_gbps": 5300.0,
        "glue_hbm_gbps": 4800.0,
        "glue_base_us": 1.8,
        "allreduce_bw_gbps": 145.0,
        "allreduce_lat_us": 14.0,
        "alltoall_bw_gbps": 220.0,
        "alltoall_lat_us": 12.0,
        "barrier_lat_us": 3.2,
    },
    "mi325x": {
        "base_us": 4.4,
        "iter_us": 0.68,
        "fmoe_mult": 1.15,
        "attn_mult": 0.85,
        "partial_wave_floor": 0.15,
        "mla_base_us": 5.2,
        "mla_iter_us": 0.80,
        "mla_partial_wave_floor": 0.20,
        "mla_stage2_base_us": 2.4,
        "hbm_gbps": 6000.0,
        "glue_hbm_gbps": 5400.0,
        "glue_base_us": 1.8,
        "allreduce_bw_gbps": 145.0,
        "allreduce_lat_us": 14.0,
        "alltoall_bw_gbps": 220.0,
        "alltoall_lat_us": 12.0,
        "barrier_lat_us": 3.2,
    },
    "mi350x": {
        "base_us": 3.5,
        "iter_us": 0.46,
        "fmoe_mult": 1.15,
        "attn_mult": 0.85,
        "partial_wave_floor": 0.15,
        "mla_base_us": 4.4,
        "mla_iter_us": 0.60,
        "mla_partial_wave_floor": 0.20,
        "mla_stage2_base_us": 2.5,
        "hbm_gbps": 8000.0,
        "glue_hbm_gbps": 7200.0,
        "glue_base_us": 1.8,
        "allreduce_bw_gbps": 190.0,
        "allreduce_lat_us": 11.5,
        "alltoall_bw_gbps": 280.0,
        "alltoall_lat_us": 9.5,
        "barrier_lat_us": 2.6,
    },
    "gfx950": {
        "base_us": 3.2,
        "iter_us": 0.42,
        "fmoe_mult": 1.15,
        "attn_mult": 0.85,
        "partial_wave_floor": 0.15,
        "mla_base_us": 4.0,
        "mla_iter_us": 0.55,
        "mla_partial_wave_floor": 0.20,
        "mla_stage2_base_us": 2.5,
        "hbm_gbps": 8000.0,
        "glue_hbm_gbps": 7200.0,
        "glue_base_us": 1.8,
        "allreduce_bw_gbps": 190.0,
        "allreduce_lat_us": 11.0,
        "alltoall_bw_gbps": 280.0,
        "alltoall_lat_us": 9.0,
        "barrier_lat_us": 2.4,
    },
}


class CalibratedAnalyticCache:
    """Layer 2 fast-mode OperatorOracle aligned to empirical MI300X / MI350X / MI355X benchmarks."""

    oracle_mode = "fast"

    def __init__(self, cal_params: Optional[Dict[str, Any]] = None, cal_file: str = ""):
        self.sim_calls = 0
        self.cache_hits = 0
        self.params = copy.deepcopy(DEFAULT_FAST_ORACLE_PARAMS)
        if cal_file and os.path.exists(cal_file):
            with open(cal_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            overrides = data.get("kernel_fast", {} if ("microarch" in data or "power_dvfs" in data) else data)
            for arch_k, arch_v in overrides.items():
                if arch_k in self.params and isinstance(arch_v, dict):
                    self.params[arch_k].update({k: float(v) for k, v in arch_v.items()})
        if cal_params:
            for arch_k, arch_v in cal_params.items():
                if arch_k in self.params and isinstance(arch_v, dict):
                    self.params[arch_k].update({k: float(v) for k, v in arch_v.items()})

    def _arch_params(self, arch: str) -> Dict[str, float]:
        s = str(arch).lower()
        if "350" in s:
            return self.params["mi350x"]
        if "950" in s or "355" in s:
            return self.params["gfx950"]
        if "325" in s:
            return self.params["mi325x"]
        return self.params["gfx942"]

    @staticmethod
    def _quantized_waves(ctas: int, cap: int, floor: float) -> float:
        c = max(1, int(ctas))
        k = max(1, int(cap))
        full = c // k
        tail = c % k
        if tail == 0:
            return float(full)
        tail_frac = tail / float(k)
        return float(full) + (floor + (1.0 - floor) * tail_frac)

    def save_cache(self):
        return None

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
    ):
        self.sim_calls += 1
        p = self._arch_params(arch)
        iter_us = p["iter_us"]
        co_s = str(co_name).lower()
        if "fmoe" in co_s:
            iter_us *= p["fmoe_mult"]
        elif "pa_" in co_s or "mla" in co_s:
            iter_us *= p["attn_mult"]
        waves_eff = self._quantized_waves(ctas, scale_ctas_cap, p["partial_wave_floor"])
        return {"us": round(p["base_us"] + waves_eff * max(1, int(loop_iters)) * iter_us, 3)}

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
    ):
        self.sim_calls += 1
        p = self._arch_params(arch)
        waves_eff = self._quantized_waves(mla_ctas, cus, p["mla_partial_wave_floor"])
        stage1 = p["mla_base_us"] + waves_eff * max(1, int(kv_iters)) * p["mla_iter_us"]
        stage2 = p["mla_stage2_base_us"] + (float(reduce_bytes) / (p["hbm_gbps"] * 1e3))
        return round(stage1 + stage2, 3)

    def run_glue_stream(self, arch, total_bytes, valu_per_line=4, cus=304, tag="glue"):
        self.sim_calls += 1
        p = self._arch_params(arch)
        return round(
            p["glue_base_us"] + (float(total_bytes) / (p["glue_hbm_gbps"] * 1e3)) * (1.0 + 0.04 * float(valu_per_line)),
            3,
        )

    def run_xgmi_comm(self, multi_arch, msg_bytes, mode="allreduce"):
        self.sim_calls += 1
        p = self._arch_params(multi_arch)
        if mode == "xgpu_barrier":
            return round(p["barrier_lat_us"], 3)
        if mode == "allreduce":
            return round(p["allreduce_lat_us"] + (2.0 * float(msg_bytes)) / (p["allreduce_bw_gbps"] * 1e3), 3)
        return round(p["alltoall_lat_us"] + float(msg_bytes) / (p["alltoall_bw_gbps"] * 1e3), 3)
