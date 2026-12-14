#!/usr/bin/env python3
"""Standalone tests for Layer 2 (kernel_isa): fast mode, cycle mode (.co -> .htr -> microarch), and analyzer."""
from __future__ import annotations

import os
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import KernelCostReport, OperatorOracle
from modules.kernel_isa import (
    CalibratedAnalyticCache,
    KernelSimCache,
    analyze_kernel_cost_report,
    compare_kernel_modes,
    create_operator_oracle,
    evaluate_operator_suite,
)


def test_fast_mode_all_operators():
    oracle = create_operator_oracle(mode="fast")
    assert isinstance(oracle, OperatorOracle)
    assert isinstance(oracle, CalibratedAnalyticCache)

    rep_300 = evaluate_operator_suite(gpu_key="mi300x", mode="fast")
    rep_355 = evaluate_operator_suite(gpu_key="mi355x", mode="fast")
    assert len(rep_300.records) == 7
    assert all(r["latency_us"] > 0 for r in rep_300.records)
    # MI355X (gfx950) should be faster than MI300X (gfx942) on same operators
    tot_300 = sum(r["latency_us"] for r in rep_300.records)
    tot_355 = sum(r["latency_us"] for r in rep_355.records)
    assert tot_355 < tot_300, f"Expected MI355X ({tot_355}) < MI300X ({tot_300})"

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "kernel_cost.json")
        rep_300.to_json(p)
        loaded = KernelCostReport.from_json(p)
        assert loaded.gpu == "mi300x" and len(loaded.records) == 7
    print(f"PASS [fast_mode]: MI300X={tot_300:.2f} us, MI355X={tot_355:.2f} us")


def test_cycle_mode_real_co_and_compare():
    oracle = create_operator_oracle(mode="cycle", microarch_mode="fast", threads=2)
    assert isinstance(oracle, OperatorOracle)
    assert isinstance(oracle, KernelSimCache)

    mini_ops = [
        {"name": "gemm_small", "op_type": "gemm", "M": 16, "N": 256, "K": 256},
        {"name": "glue_norm", "op_type": "glue", "nbytes": 65536, "valu_per_line": 4},
        {"name": "ar_64kb", "op_type": "allreduce", "nbytes": 65536},
    ]
    rep_cycle = evaluate_operator_suite(gpu_key="mi300x", mode="cycle", microarch_mode="fast", ops=mini_ops, threads=2)
    rep_fast = evaluate_operator_suite(gpu_key="mi300x", mode="fast", ops=mini_ops)
    assert all(r["latency_us"] > 0 for r in rep_cycle.records)
    assert rep_cycle.sim_calls >= 3

    analysis = analyze_kernel_cost_report(rep_cycle)
    assert analysis["num_operators"] == 3 and analysis["total_latency_us"] > 0

    comp = compare_kernel_modes(rep_cycle, rep_fast)
    assert len(comp["operators"]) == 3
    print(f"PASS [cycle_mode_real_co]: cycle={analysis['total_latency_us']:.2f} us (sim_calls={rep_cycle.sim_calls}), fast_speedup={comp['fast_speedup_x']}x")




def test_review_regression_fixes():
    from modules.kernel_isa.src import co_collector, isa_extractor
    from modules.kernel_isa.src.gpu_registry import get_gpu_config

    # 1. mi325x & mi350x presets + SKU differentiation + xgpu_barrier in fast_oracle
    g325 = get_gpu_config("mi325x")
    assert g325["single_arch"] == "mi325x-hf" and g325["cus"] == 304
    fast = CalibratedAnalyticCache()
    assert fast.run_xgmi_comm("mi355x-8g", 4096, mode="xgpu_barrier") < 4.0
    assert (
        fast.run_real_co("mi350x-hf", "fp8gemm.co", 256, 4, 16, scale_ctas_cap=256)["us"]
        > fast.run_real_co("mi355x-hf", "fp8gemm.co", 256, 4, 16, scale_ctas_cap=256)["us"]
    )
    # Wave quantization: 305 CTAs > 304 CTAs by tail-wave floor
    t304 = fast.run_real_co("mi300x-hf", "fp8gemm.co", 304, 4, 16, scale_ctas_cap=304)["us"]
    t305 = fast.run_real_co("mi300x-hf", "fp8gemm.co", 305, 4, 16, scale_ctas_cap=304)["us"]
    assert t305 > t304

    # 2. MFMA_REG_WIDTHS alignment with hsim_model.h::kMfma (aux=5 FP8 -> sw=2, dw=4; aux=11 -> sw=8)
    assert isa_extractor.MFMA_REG_WIDTHS[5] == (2, 4)
    assert isa_extractor.MFMA_REG_WIDTHS[11] == (8, 4)
    assert isa_extractor.MFMA_REG_WIDTHS[14] == (4, 16)
    assert isa_extractor.MFMA_REG_WIDTHS[8] == (2, 8)

    # 3. emit_htr emits pc= on LD/LDS/WAITCNT/BR (fixes SQC thrashing)
    with tempfile.TemporaryDirectory() as td:
        out_htr = os.path.join(td, "pc_check.htr")
        fake_ops = [
            {"op": "LABEL", "name": "L0"},
            {"op": "LD", "nlines": 4, "dst": 0, "s0": 1, "s1": -1, "dw": 2, "mods": [], "srd_id": 0, "imm_off": 0, "peer_off": 0, "pc": 0x2400, "bytes": 8},
            {"op": "WAITCNT", "vm": 0, "lg": -1, "pc": 0x2408, "bytes": 4},
            {"op": "LDS", "stride": 4, "dst": 2, "s0": 3, "s1": -1, "dw": 4, "width": "r128", "pc": 0x240C, "bytes": 8},
            {"op": "BR", "target": "L0", "pc": 0x2414, "bytes": 4},
            {"op": "EXIT", "pc": 0x2418, "bytes": 4},
        ]
        isa_extractor.emit_htr(out_htr, {"kernel_name": "test", "vgprs": 32, "sgprs": 16, "lds_bytes": 0}, fake_ops, ctas_per_gpu=1, waves_per_cta=1)
        txt = open(out_htr, "r", encoding="utf-8").read()
        assert "pc=0x2400 bytes=8" in txt and "WAITCNT 0 -1 pc=0x2408" in txt and "dw=4 pc=0x240c bytes=8" in txt and "BR L0 pc=0x2414" in txt

    # 4. co_collector gemm_fp4 rejects mixed f4f6gemm
    mixed_k = {"arch": "gfx950", "role": "gemm_fp4", "precision": "fp4", "filename": "gfx950_f4f6gemm_bf16.co"}
    pure_k = {"arch": "gfx950", "role": "gemm_fp4", "precision": "fp4", "filename": "gfx950_f4gemm_bf16_128x128.co"}
    assert not co_collector.check_role_constraints(mixed_k)
    assert co_collector.check_role_constraints(pure_k)

    # 5. Explicit invalid manifest fails fast instead of being silently swallowed
    failed_manifest = False
    try:
        evaluate_operator_suite(gpu_key="mi300x", mode="fast", manifest_path="/nonexistent_manifest_xyz.json")
    except FileNotFoundError:
        failed_manifest = True
    assert failed_manifest, "Explicit invalid manifest_path must raise FileNotFoundError"

    # 6. compare_kernel_modes tracks missing_in_fast instead of polluting MAPE with -100%
    r_c = KernelCostReport(gpu="mi300x", gfx_arch="gfx942", mode="cycle", records=[
        {"name": "op_a", "op_type": "gemm", "latency_us": 10.0},
        {"name": "op_only_cycle", "op_type": "gemm", "latency_us": 20.0},
    ])
    r_f = KernelCostReport(gpu="mi300x", gfx_arch="gfx942", mode="fast", records=[
        {"name": "op_a", "op_type": "gemm", "latency_us": 10.0},
    ])
    cmp_r = compare_kernel_modes(r_c, r_f)
    assert cmp_r["mape_pct"] == 0.0 and cmp_r["missing_in_fast"] == ["op_only_cycle"]
    print("PASS [review_regression_fixes]: mi325x/mi350x, MFMA/LDS widths, SQC pc=/bytes=, gemm_fp4, fail-fast manifest, analyzer")


if __name__ == "__main__":
    test_fast_mode_all_operators()
    test_cycle_mode_real_co_and_compare()
    test_review_regression_fixes()
    print("ALL kernel_isa standalone tests PASSED")
