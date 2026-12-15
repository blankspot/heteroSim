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


def test_first_principles_hardware_physics():
    from modules.kernel_isa.src.fast_oracle import GPU_HW_SPECS, _co_mainloop_mfma_duty_cycle

    fast = CalibratedAnalyticCache()

    # 1. HBM speed-of-light lower bound: decode FMoE reading 32 active FP8 experts cannot beat peak HBM BW
    active_exp, inter_l, H = 32, 2048, 7168
    w_bytes = active_exp * (2 * inter_l) * H * 1.03125
    sol_us = w_bytes / (GPU_HW_SPECS["gfx942"]["hbm_peak_gbps"] * 1e3)
    fmoe_meta = {
        "op_type": "fmoe", "stage": 1, "active_exp": active_exp, "eff_tok_per_exp": 1,
        "moe_inter_local": inter_l, "H": H, "tile_bm": 32, "precision": "fp8", "weight_bpe": 1.03125,
    }
    t_fmoe = fast.run_real_co("mi300x-hf", "fmoe_fp8_blockscale_g1u1_subGU_256.co", 256, 4, 56, scale_ctas_cap=304, op_meta=fmoe_meta)["us"]
    assert t_fmoe > sol_us, f"FMoE ({t_fmoe:.2f} us) violated HBM speed-of-light ({sol_us:.2f} us)"

    # 2. Precision hierarchy on CDNA4 MI355X: bf16 > fp8 > fp4 on large compute-bound GEMM
    gemm_base = {"op_type": "gemm", "M": 4096, "N": 4096, "K": 7168, "tile_bm": 128, "tile_bn": 128}
    t_bf16 = fast.run_real_co("mi355x-hf", "gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co", 1024, 4, 56, scale_ctas_cap=256, op_meta={**gemm_base, "precision": "bf16", "weight_bpe": 2.0, "act_bpe": 2.0})["us"]
    t_fp8 = fast.run_real_co("mi355x-hf", "gfx950_fp8gemm_blockscale_fp8gemm_bf16_blockscale_BpreShuffle_80x128.co", 1024, 4, 56, scale_ctas_cap=256, op_meta={**gemm_base, "precision": "fp8", "weight_bpe": 1.03125, "act_bpe": 1.0})["us"]
    t_fp4 = fast.run_real_co("mi355x-hf", "gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co", 1024, 4, 56, scale_ctas_cap=256, op_meta={**gemm_base, "precision": "fp4", "weight_bpe": 0.53125, "act_bpe": 0.53125})["us"]
    t_int4 = fast.run_real_co("mi355x-hf", "fmoe_int4fp8_subGU_256_gelu.co", 1024, 4, 56, scale_ctas_cap=256, op_meta={**gemm_base, "precision": "int4", "weight_bpe": 0.5625, "act_bpe": 2.0})["us"]
    assert t_bf16 > t_fp8 > t_fp4, f"Expected BF16 ({t_bf16}) > FP8 ({t_fp8}) > FP4 ({t_fp4})"
    assert t_int4 > t_fp4, f"Expected W4A16 INT4 ({t_int4}) slower than native MXFP4 ({t_fp4})"

    # 3. Little's-Law active-CU MLP bandwidth scaling: 16 CUs << 256 CUs effective BW
    bw_16 = fast._effective_hbm_bw_gbps(GPU_HW_SPECS["gfx942"], active_cus=16, waves_per_cu=4)
    bw_256 = fast._effective_hbm_bw_gbps(GPU_HW_SPECS["gfx942"], active_cus=256, waves_per_cu=4)
    assert bw_16 < bw_256 * 0.65, f"Expected strong Little's-Law MLP drop at 16 CUs: {bw_16:.1f} vs {bw_256:.1f} GB/s"

    # 4. Real .co binary ISA mainloop duty cycle is physically derived (0.45 <= eta < 1.0)
    eta_bf16 = _co_mainloop_mfma_duty_cycle("gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co", cdna_gen=4)
    eta_fmoe = _co_mainloop_mfma_duty_cycle("gfx950_fmoe_fp8_blockscale_g1u1_subGU_256.co", cdna_gen=4)
    assert 0.45 <= eta_bf16 < 1.0 and 0.45 <= eta_fmoe < 1.0, f"Unexpected real .co duty cycles: {eta_bf16}, {eta_fmoe}"

    # 5. Parameterized xGMI3 collective scaling (TP=2 vs TP=8, large vs small payloads)
    ar_tp2_lg = fast.run_xgmi_comm("mi355x-8g", 64 * 1024 * 1024, mode="allreduce", num_gpus=2)
    ar_tp8_lg = fast.run_xgmi_comm("mi355x-8g", 64 * 1024 * 1024, mode="allreduce", num_gpus=8)
    assert ar_tp2_lg > ar_tp8_lg, f"Full-mesh TwoShot should reduce per-link volume as N grows: TP2={ar_tp2_lg} vs TP8={ar_tp8_lg}"
    print(
        f"PASS [first_principles_physics]: FMoE={t_fmoe:.1f}us>SOL={sol_us:.1f}us, "
        f"BF16={t_bf16:.1f}>FP8={t_fp8:.1f}>FP4={t_fp4:.1f}us, bw16={bw_16:.0f}<bw256={bw_256:.0f}GB/s, "
        f"eta_bf16={eta_bf16:.2f}"
    )


def test_cycle_vs_fast_parity_and_multinode_rdma():
    # 1. Cycle vs Fast parity on real compiled .co binaries (zero non-monotonic warnings, CDNA4 < CDNA3)
    cyc = KernelSimCache(fidelity="fast", threads=2, no_cal=True)
    fast = CalibratedAnalyticCache()
    meta_fp8 = {
        "op_type": "gemm", "M": 512, "N": 4096, "K": 7168,
        "tile_bm": 128, "tile_bn": 128, "precision": "fp8", "weight_bpe": 1.03125, "act_bpe": 1.0,
    }
    meta_fp4 = {
        "op_type": "gemm", "M": 512, "N": 4096, "K": 7168,
        "tile_bm": 128, "tile_bn": 128, "precision": "fp4", "weight_bpe": 0.53125, "act_bpe": 0.53125,
    }
    t_c_300 = cyc.run_real_co("mi300x-hf", "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co", 128, 4, 56, scale_ctas_cap=304, sharing_mode="gemm-2d", grid_dim=(4, 32, 1), op_meta=meta_fp8)["us"]
    t_f_300 = fast.run_real_co("mi300x-hf", "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co", 128, 4, 56, scale_ctas_cap=304, sharing_mode="gemm-2d", grid_dim=(4, 32, 1), op_meta=meta_fp8)["us"]
    t_c_355_f4 = cyc.run_real_co("mi355x-hf", "gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co", 128, 4, 56, scale_ctas_cap=256, sharing_mode="gemm-2d", grid_dim=(4, 32, 1), op_meta=meta_fp4)["us"]
    t_f_355_f4 = fast.run_real_co("mi355x-hf", "gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co", 128, 4, 56, scale_ctas_cap=256, sharing_mode="gemm-2d", grid_dim=(4, 32, 1), op_meta=meta_fp4)["us"]

    assert len(cyc.non_monotonic_warnings) == 0, f"Unexpected non-monotonic warnings: {cyc.non_monotonic_warnings}"
    assert 0.65 <= (t_c_300 / t_f_300) <= 1.65, f"MI300X FP8 cycle/fast mismatch: cyc={t_c_300:.1f} vs fast={t_f_300:.1f}"
    assert 0.65 <= (t_c_355_f4 / t_f_355_f4) <= 1.65, f"MI355X FP4 cycle/fast mismatch: cyc={t_c_355_f4:.1f} vs fast={t_f_355_f4:.1f}"
    assert t_c_355_f4 < t_c_300, f"Expected CDNA4 FP4 ({t_c_355_f4:.1f}us) < CDNA3 FP8 ({t_c_300:.1f}us)"

    # 2. Multi-node 64-GPU & 128-GPU hierarchical xGMI3 + RDMA AllReduce, All-to-All, P2P scaling
    payload = 16 * 1024 * 1024  # 16 MB per GPU
    a2a_8 = fast.run_xgmi_comm("mi355x-8g", payload, mode="alltoall", num_gpus=8, gpus_per_node=8, topk=8)
    a2a_64 = fast.run_xgmi_comm("mi355x-8g", payload, mode="alltoall", num_gpus=64, gpus_per_node=8, topk=8)
    a2a_128 = fast.run_xgmi_comm("mi355x-8g", payload, mode="alltoall", num_gpus=128, gpus_per_node=8, topk=8)
    assert a2a_8 < a2a_64 < a2a_128, f"Expected multi-node A2A latency to grow across RDMA: 8g={a2a_8}, 64g={a2a_64}, 128g={a2a_128}"

    # CDNA4 800G NIC (MI355X) should beat CDNA3 400G NIC (MI300X) on 64-GPU inter-node A2A
    a2a_64_300 = fast.run_xgmi_comm("mi300x-8g", payload, mode="alltoall", num_gpus=64, gpus_per_node=8, topk=8)
    assert a2a_64 < a2a_64_300, f"Expected MI355X 800G RDMA ({a2a_64}) < MI300X 400G RDMA ({a2a_64_300})"

    # Hierarchical AllReduce & P2P across nodes
    ar_8 = fast.run_xgmi_comm("mi355x-8g", payload, mode="allreduce", num_gpus=8, gpus_per_node=8)
    ar_64 = fast.run_xgmi_comm("mi355x-8g", payload, mode="allreduce", num_gpus=64, gpus_per_node=8)
    p2p_64 = fast.run_xgmi_comm("mi355x-8g", 4 * 1024 * 1024, mode="p2p", num_gpus=64, gpus_per_node=8)
    assert ar_64 > ar_8 and p2p_64 > 0.0

    print(
        f"PASS [cycle_fast_parity_&_multinode_rdma]: MI300X_FP8={t_c_300:.1f}/{t_f_300:.1f}us, "
        f"MI355X_FP4={t_c_355_f4:.1f}/{t_f_355_f4:.1f}us, A2A(8/64/128g)={a2a_8:.1f}/{a2a_64:.1f}/{a2a_128:.1f}us"
    )


def test_dynamic_resource_planner_and_parallel_bit_exactness():
    from modules.kernel_isa import plan_simulation_resources
    from modules.framework_graph import build_framework_bundle
    from modules.serving import run_serving_simulation
    from contracts import WorkloadSpec

    # 1. Verify dynamic sizing across small containers to high-core/high-RAM workstations
    p_small = plan_simulation_resources(cpus_override=4, avail_mem_gb_override=3.2, total_mem_gb_override=4.0)
    assert p_small.worker_concurrency == 1 and p_small.threads_per_sim == 4, f"4c/4GB plan mismatch: {p_small}"

    p_laptop = plan_simulation_resources(cpus_override=8, avail_mem_gb_override=12.0, total_mem_gb_override=16.0)
    assert p_laptop.worker_concurrency == 2 and p_laptop.threads_per_sim == 4, f"8c/16GB plan mismatch: {p_laptop}"

    p_ws16 = plan_simulation_resources(cpus_override=16, avail_mem_gb_override=26.0, total_mem_gb_override=32.0)
    assert p_ws16.worker_concurrency == 4 and p_ws16.threads_per_sim == 4 and p_ws16.sweep_workers == 4, f"16c/32GB plan mismatch: {p_ws16}"

    p_ws32 = plan_simulation_resources(cpus_override=32, avail_mem_gb_override=52.0, total_mem_gb_override=64.0)
    assert p_ws32.worker_concurrency == 8 and p_ws32.threads_per_sim == 4 and p_ws32.parallel_large_l1_l2, f"32c/64GB plan mismatch: {p_ws32}"

    p_srv128 = plan_simulation_resources(cpus_override=128, avail_mem_gb_override=220.0, total_mem_gb_override=256.0)
    assert p_srv128.worker_concurrency == 16 and p_srv128.threads_per_sim == 8 and p_srv128.comm_threads_per_sim == 8, f"128c/256GB plan mismatch: {p_srv128}"

    # RAM-constrained high-core host should cap workers safely by memory budget and upgrade threads/worker
    p_ram_cap = plan_simulation_resources(cpus_override=32, avail_mem_gb_override=6.0, total_mem_gb_override=8.0)
    assert p_ram_cap.worker_concurrency <= 3 and p_ram_cap.threads_per_sim == 8, f"RAM-capped plan mismatch: {p_ram_cap}"

    # Explicit overrides
    p_ov = plan_simulation_resources(
        threads_override=6, workers_override=3, cpus_override=32, avail_mem_gb_override=64.0, total_mem_gb_override=64.0
    )
    assert p_ov.threads_per_sim == 6 and p_ov.worker_concurrency == 3 and p_ov.mode == "override"

    # 2. Bit-exact determinism: serial (1w x 2t) vs parallel (2w x 2t) on real .co cycle oracle
    #    running a multi-concurrency fast-serving sweep with shared step_oracle & single-flight dedup.
    bundle = build_framework_bundle(
        mode="fast",
        profile="vllm_mi355x_quickreduce_v0202",
        model="qwen2.5-72b",
        gpu="mi355x",
        parallel="tp2",
    )
    wl = WorkloadSpec(concurrencies=[4, 8], isl=512, osl=128, num_requests=8, seed=42)
    with tempfile.TemporaryDirectory() as td:
        c1 = KernelSimCache(
            fidelity="fast", threads=2, workers=1, no_cal=True,
            cache_json=os.path.join(td, "c1.json"),
        )
        c2 = KernelSimCache(
            fidelity="fast", threads=2, workers=2, no_cal=True,
            cache_json=os.path.join(td, "c2.json"),
        )
        r1 = run_serving_simulation(bundle, wl, c1, mode="fast")
        r2 = run_serving_simulation(bundle, wl, c2, mode="fast")
        assert len(r1.results) == len(r2.results) == 2
        for p1, p2 in zip(r1.results, r2.results):
            assert p1["concurrency"] == p2["concurrency"]
            assert p1["interactivity"] == p2["interactivity"], f"Interactivity drift: {p1} vs {p2}"
            assert p1["tot_tok_s_gpu"] == p2["tot_tok_s_gpu"], f"Throughput drift: {p1} vs {p2}"
            assert p1["ttft_p50_ms"] == p2["ttft_p50_ms"], f"TTFT drift: {p1} vs {p2}"
        # Single-flight deduplication must prevent duplicate simulation work under 2 concurrent workers
        assert c2.sim_calls <= c1.sim_calls, f"Parallel single-flight missed dedup: c2={c2.sim_calls} > c1={c1.sim_calls}"
        assert os.path.exists(os.path.join(td, "c2.json"))
        print(
            f"PASS [resource_planner_&_parallel_bit_exact]: 16c={p_ws16.worker_concurrency}w×{p_ws16.threads_per_sim}t, "
            f"128c={p_srv128.worker_concurrency}w×{p_srv128.threads_per_sim}t, "
            f"bit-exact 1w vs 2w (sim_calls {c1.sim_calls} vs {c2.sim_calls}, "
            f"C=4/8 inter={r2.results[0]['interactivity']}/{r2.results[1]['interactivity']})"
        )


if __name__ == "__main__":
    test_fast_mode_all_operators()
    test_cycle_mode_real_co_and_compare()
    test_review_regression_fixes()
    test_first_principles_hardware_physics()
    test_cycle_vs_fast_parity_and_multinode_rdma()
    test_dynamic_resource_planner_and_parallel_bit_exactness()
    print("ALL kernel_isa standalone tests PASSED")
