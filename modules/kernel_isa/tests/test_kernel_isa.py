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
    assert p_small.lockstep_workers == 1

    p_laptop = plan_simulation_resources(cpus_override=8, avail_mem_gb_override=12.0, total_mem_gb_override=16.0)
    assert p_laptop.worker_concurrency == 4 and p_laptop.threads_per_sim == 2, f"8c/16GB plan mismatch: {p_laptop}"
    assert p_laptop.lockstep_workers == 2 and p_laptop.lockstep_threads == 4

    p_14c = plan_simulation_resources(cpus_override=14, avail_mem_gb_override=13.7, total_mem_gb_override=15.3)
    assert p_14c.worker_concurrency == 7 and p_14c.threads_per_sim == 2, f"14c/15GB plan mismatch: {p_14c}"
    assert p_14c.batch_worker_concurrency == 12 and p_14c.lockstep_workers == 3
    assert p_14c.lockstep_threads == 4 and p_14c.lockstep_solo_threads == 8

    p_ws16 = plan_simulation_resources(cpus_override=16, avail_mem_gb_override=26.0, total_mem_gb_override=32.0)
    assert p_ws16.worker_concurrency == 8 and p_ws16.threads_per_sim == 2 and p_ws16.sweep_workers == 8, f"16c/32GB plan mismatch: {p_ws16}"
    assert p_ws16.lockstep_workers == 4

    p_ws32 = plan_simulation_resources(cpus_override=32, avail_mem_gb_override=52.0, total_mem_gb_override=64.0)
    assert p_ws32.worker_concurrency == 16 and p_ws32.threads_per_sim == 2 and p_ws32.parallel_large_l1_l2, f"32c/64GB plan mismatch: {p_ws32}"

    p_srv128 = plan_simulation_resources(cpus_override=128, avail_mem_gb_override=220.0, total_mem_gb_override=256.0)
    assert p_srv128.worker_concurrency == 16 and p_srv128.threads_per_sim == 8 and p_srv128.comm_threads_per_sim == 16, f"128c/256GB plan mismatch: {p_srv128}"
    assert p_srv128.lockstep_workers == 4 and p_srv128.lockstep_threads == 16

    # RAM-constrained high-core host should cap workers safely by memory budget and upgrade threads/worker
    p_ram_cap = plan_simulation_resources(cpus_override=32, avail_mem_gb_override=2.0, total_mem_gb_override=4.0)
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


def test_review_contracts_calibration_and_resource_planner_fixes():
    """M-04 contract strictness/validation, M-03 absolute calibration path, M-08 Windows/unknown-memory handling."""
    import tempfile
    import warnings
    import modules.kernel_isa.src.resource_planner as rp
    from contracts import FrameworkBundle, ServingMetricsReport
    from modules.framework_graph import build_framework_bundle

    bundle = build_framework_bundle(
        mode="fast", profile="vllm_mi355x_qwen3_235b_v0101",
        model="qwen3-235b-a22b", gpu="mi355x", parallel="tp8",
    )
    bundle.strict_validate()
    valid = bundle.to_dict()

    # M-04: unknown top-level fields warn by default, raise in strict mode
    with_unknown = dict(valid)
    with_unknown["unknown_extra_field"] = 123
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FrameworkBundle.from_dict(with_unknown)
    assert any("unknown" in str(w.message).lower() for w in caught), "expected unknown-field warning"
    try:
        FrameworkBundle.from_dict(with_unknown, strict=True)
        raise AssertionError("strict from_dict should reject unknown fields")
    except ValueError:
        pass

    # M-04: schema version policy (missing warns, different major raises, minor deprecation, malformed raises)
    no_ver = dict(valid)
    no_ver.pop("schema_version", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FrameworkBundle.from_dict(no_ver)
    assert any("missing schema_version" in str(w.message) for w in caught)
    for bad_ver in ("2.0", "not-a-version"):
        bad = dict(valid)
        bad["schema_version"] = bad_ver
        try:
            FrameworkBundle.from_dict(bad)
            raise AssertionError(f"schema_version={bad_ver!r} should be rejected")
        except ValueError:
            pass
    minor = dict(valid)
    minor["schema_version"] = "3.1"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FrameworkBundle.from_dict(minor)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    # M-04: FrameworkBundle.validate rejects invalid HBM budget
    bad_budget = dict(valid)
    bad_budget["hbm_budget"] = dict(valid["hbm_budget"])
    bad_budget["hbm_budget"]["max_tokens_per_gpu"] = 0
    try:
        FrameworkBundle.from_dict(bad_budget, strict=True)
        raise AssertionError("strict validate should reject max_tokens_per_gpu <= 0")
    except ValueError:
        pass

    # M-04: ServingMetricsReport row validation (open-loop requires qps; closed-loop requires concurrency)
    rep_ok = ServingMetricsReport(
        mode="fast", framework="vllm", model="m", gpu="mi300x", parallel="tp8",
        results=[{"workload_mode": "open-loop", "qps": 2.0, "concurrency": None, "interactivity": 1.0, "tot_tok_s_gpu": 100.0}],
    )
    rep_ok.strict_validate()
    for bad_row in (
        {"workload_mode": "open-loop", "qps": None, "interactivity": 1.0},
        {"workload_mode": "closed-loop", "concurrency": None, "interactivity": 1.0},
    ):
        rep_bad = ServingMetricsReport(mode="fast", framework="vllm", model="m", gpu="mi300x", parallel="tp8", results=[bad_row])
        try:
            rep_bad.strict_validate()
            raise AssertionError(f"invalid serving row should be rejected: {bad_row}")
        except ValueError:
            pass

    # M-03: KernelSimCache resolves an absolute calibration path instead of relying on cwd auto-search
    with tempfile.TemporaryDirectory() as td:
        cache_obj = KernelSimCache(threads=1, workers=1, tmp_dir=td)
        assert cache_obj.no_cal is False
        assert os.path.isabs(cache_obj.cal_file) and os.path.isfile(cache_obj.cal_file)
        assert cache_obj._cal_sig not in ("default", "nocal")

    # M-08: unknown host memory is distinguished from a real 4.0/2.5 GB host
    orig_host, orig_cg = rp._detect_host_mem_gb, rp._detect_cgroup_mem_gb
    try:
        rp._detect_host_mem_gb = lambda: (0.0, 0.0)
        rp._detect_cgroup_mem_gb = lambda: (None, None)
        h_unknown = rp.detect_host_resources()
        assert h_unknown["mem_known"] is False
        p_unknown = rp.plan_simulation_resources(cpus_override=16)
        assert p_unknown.worker_concurrency == 1 and p_unknown.threads_per_sim == 4
        assert p_unknown.mem_known is False and "mem unknown" in p_unknown.summary_str()
        rp._detect_host_mem_gb = lambda: (64.0, 40.0)
        h_known = rp.detect_host_resources()
        assert h_known["mem_known"] is True and h_known["total_mem_gb"] == 64.0
        p_known = rp.plan_simulation_resources(cpus_override=16)
        assert p_known.worker_concurrency == 8 and p_known.mem_known is True
    finally:
        rp._detect_host_mem_gb, rp._detect_cgroup_mem_gb = orig_host, orig_cg
    print("PASS [review_m03_m04_m08]: strict contracts, absolute cal path, unknown-memory conservative plan")


def test_p0_p3_die_system_io_and_network():
    """P0-P3: die topology / contracts, L1 compute+memio co-sim, L2 collectives, scale-out network."""
    import copy
    import math
    from contracts import (
        build_system_topology, SystemTopology, ComputeTrace, ComputeOp,
        MemRequestStream, MemRequest, FabricMessageStream, FabricMessage, CommOp,
        IoPerfReport, GPU_ARCH_SPECS,
    )
    from modules.microarch.python.compute import run_compute_trace
    from modules.microarch.python.memio import simulate_memio, _RouteCache
    from modules.kernel_isa import L2IoEngine, format_io_report_markdown
    from modules.kernel_isa.src.l2_io import plan_collective

    # ---- P0: physical arch preset + die-aware topology -------------------
    assert GPU_ARCH_SPECS["mi300x"]["hbm_peak_gbps"] == 5300.0
    assert GPU_ARCH_SPECS["mi355x"]["hbm_peak_gbps"] == 8000.0
    assert GPU_ARCH_SPECS["mi300x"]["xcds"] == 8 and GPU_ARCH_SPECS["mi300x"]["iods"] == 4
    assert GPU_ARCH_SPECS["mi355x"]["xcds"] == 8 and GPU_ARCH_SPECS["mi355x"]["iods"] == 2

    t8 = build_system_topology("mi300x", gpus=8).strict_validate()
    assert len(t8.dies_by_kind("xcd")) == 64 and len(t8.dies_by_kind("iod")) == 32
    xgmi8 = [ln for ln in t8.links if ln.kind == "xgmi"]
    assert len(xgmi8) == 28, f"8-GPU UBB should be a K8 full mesh (28 links), got {len(xgmi8)}"
    assert all(ln.bidirectional for ln in xgmi8)
    r2 = SystemTopology.from_dict(t8.to_dict(), strict=True)
    assert len(r2.dies) == len(t8.dies) and len(r2.links) == len(t8.links)
    bad = t8.to_dict()
    bad["links"] = bad["links"] + [dict(bad["links"][0])]  # duplicate link id
    try:
        SystemTopology.from_dict(bad, strict=True)
        raise AssertionError("duplicate link id must fail validation")
    except ValueError:
        pass

    t16n = build_system_topology("mi355x", gpus=16, nodes=2, gpus_per_node=8)
    assert len(t16n.dies_by_kind("nic")) == 16
    assert any(ln.kind == "rdma" for ln in t16n.links)
    t128 = build_system_topology("mi355x", gpus=128, nodes=16, gpus_per_node=8)
    sw_tiers = {d.metadata.get("tier") for d in t128.dies if d.kind == "switch"}
    assert {"leaf", "spine"} <= sw_tiers
    route_128 = _RouteCache(t128).route(0, 127, protocol="auto", msg_id="m")
    rdma_hops = [e for e in route_128 if e["kind"] == "rdma"]
    assert len(rdma_hops) >= 3, f"16-node route should cross leaf->spine->leaf: {route_128}"
    assert [e["kind"] for e in route_128][0] == "pcie" and route_128[-1]["kind"] == "pcie"

    # ---- P1-compute: per-die compute pipeline ----------------------------
    t355 = build_system_topology("mi355x", gpus=8)
    op_one = ComputeOp(op_id="g1", op_type="gemm", m=4096, n=4096, k=7168, precision="fp8")
    trace_one = ComputeTrace(ops=[op_one]).strict_validate()
    cu_one = run_compute_trace(trace_one, t355)
    expected_us = (2 * 4096 * 4096 * 7168) / (5033.2 * 0.85 * 1e12) * 1e6
    assert abs(cu_one["compute_us"] - expected_us) < 1.5, (cu_one["compute_us"], expected_us)
    assert len(cu_one["die_metrics"]) == 64
    trace_grp = ComputeTrace(ops=[
        ComputeOp(op_id="a", m=4096, n=4096, k=7168, precision="fp8", group_id="g"),
        ComputeOp(op_id="b", m=4096, n=4096, k=7168, precision="fp8", group_id="g"),
    ])
    assert abs(run_compute_trace(trace_grp, t355)["compute_us"] - cu_one["compute_us"]) < 1.0, "group ops must run concurrently"

    # ---- P1-memio: memory hierarchy + flow/packet fabric -----------------
    hbm_req = MemRequestStream(requests=[
        MemRequest(req_id="hbm1", bytes=64 * 1024 * 1024, target="hbm", source_die="gpu0-xcd0"),
        MemRequest(req_id="l2_1", bytes=16 * 1024 * 1024, target="l2", source_die="gpu0-xcd0"),
    ]).strict_validate()
    rm = simulate_memio(t355, mem_stream=hbm_req, fidelity="flow")
    # 64MB through XCD->IOD SDF (2.46 TB/s) + per-IOD HBM (8TB/s*0.85/2 = 3.4TB/s)
    assert 40.0 < rm["metadata"]["io_makespan_us"] < 55.0, rm["metadata"]["io_makespan_us"]
    assert any(dm["hbm_bytes"] >= 64 * 1024 * 1024 for dm in rm["die_metrics"])
    assert any(dm["l2_bytes"] >= 16 * 1024 * 1024 for dm in rm["die_metrics"])
    IoPerfReport.from_dict(rm, strict=True)

    msg_small = FabricMessageStream(messages=[
        FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=64 * 1024, protocol="xgmi")
    ])
    rf = simulate_memio(t8, fabric_stream=msg_small, fidelity="flow")
    rp = simulate_memio(t8, fabric_stream=msg_small, fidelity="packet")
    assert rf["metadata"]["io_makespan_us"] > 1.0 and rp["metadata"]["io_makespan_us"] >= rf["metadata"]["io_makespan_us"] * 0.95
    assert rp["metadata"]["num_packets"] > 0 and not rp["metadata"]["packet_mode_fallback"]
    assert all(lm["utilization_pct"] <= 100.0 for lm in rf["link_metrics"])

    # Many-to-one incast triggers ECN/PFC metrics; tiny credit window triggers credit stalls
    incast = FabricMessageStream(messages=[
        FabricMessage(msg_id=f"inc-{g}", src_gpu=g, dst_gpu=0, size_bytes=256 * 1024, protocol="rdma")
        for g in range(1, 8)
    ])
    ri = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002)
    assert sum(lm["ecn_marks"] for lm in ri["link_metrics"]) > 0
    assert sum(lm["pfc_pause_us"] for lm in ri["link_metrics"]) > 0.0
    t_lim = copy.deepcopy(t8)
    for ln in t_lim.links:
        if ln.kind == "rdma":
            ln.credit_bytes = 4096
    r_lim = simulate_memio(
        t_lim,
        fabric_stream=FabricMessageStream(messages=[FabricMessage(msg_id="x", src_gpu=0, dst_gpu=1, size_bytes=64 * 1024, protocol="rdma")]),
        fidelity="packet",
    )
    r_free = simulate_memio(
        t8,
        fabric_stream=FabricMessageStream(messages=[FabricMessage(msg_id="x", src_gpu=0, dst_gpu=1, size_bytes=64 * 1024, protocol="rdma")]),
        fidelity="packet",
    )
    assert sum(lm["credit_stalls"] for lm in r_lim["link_metrics"]) > 0
    assert r_lim["total_us"] > r_free["total_us"]

    # ---- P2: L2-io collective planner + engine ---------------------------
    eng = L2IoEngine(arch="mi355x", gpus=8, gpus_per_node=8)
    r_two = eng.evaluate("allreduce", 16 * 1024 * 1024, algo="twoshot")
    r_one = eng.evaluate("allreduce", 16 * 1024 * 1024, algo="oneshot")
    assert r_two["metadata"]["algo"] == "twoshot" and len(r_two["phases_us"]) == 2
    assert r_two["total_us"] < r_one["total_us"] * 0.5, f"twoshot should beat oneshot on 8-GPU 16MB: {r_two['total_us']} vs {r_one['total_us']}"
    # per-link full-mesh twoshot: 2 * (S/N) / link_bw = 2 * 2MB / 57.8GB/s ~ 72.5us
    assert 65.0 < r_two["total_us"] < 85.0, r_two["total_us"]
    assert all(lm["kind"] in ("xgmi",) for lm in r_two["link_metrics"] if lm["tx_bytes"] > 0)

    r_a2a = eng.evaluate("alltoall", 16 * 1024 * 1024)
    assert r_a2a["total_us"] >= r_two["total_us"] * 0.5 and len(r_a2a["phases_us"]) == 1
    r_ov = eng.evaluate("allreduce", 16 * 1024 * 1024, compute_us=1000.0, overlap=True)
    assert r_ov["total_us"] == 1000.0 and r_ov["exposed_io_us"] == 0.0
    r_ex = eng.evaluate("allreduce", 16 * 1024 * 1024, compute_us=10.0, overlap=True)
    assert abs(r_ex["exposed_io_us"] - (r_ex["metadata"]["io_makespan_us"] - 10.0)) < 1e-4

    eng64 = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8)
    r_ar64 = eng64.evaluate("allreduce", 16 * 1024 * 1024)
    # Hierarchical now runs true step-wise RHD across the 8 nodes: 1 intra RS + 3 RS + 3 AG + 1 intra AG.
    assert r_ar64["metadata"]["algo"] == "hierarchical" and len(r_ar64["phases_us"]) == 8
    assert r_ar64["metadata"]["plan_metadata"].get("inter_algo") == "rhd"
    kinds64 = {lm["kind"] for lm in r_ar64["link_metrics"] if lm["tx_bytes"] > 0}
    assert "rdma" in kinds64 and "xgmi" in kinds64 and "pcie" in kinds64

    comm_op, plan = plan_collective(eng64.topology, "alltoall", 16 * 1024 * 1024, topk=8)
    assert comm_op.metadata["dedup_gamma"] < 1.0 and comm_op.metadata["multi_node"] is True
    r_a2a64 = eng64.evaluate("alltoall", 16 * 1024 * 1024, topk=8)
    assert r_a2a64["total_us"] > r_ar64["total_us"] * 0.5

    # PD KV transfer chunking: default 1 MiB chunks
    _, kv_plan = plan_collective(t16n, "pd_kv_transfer", 3 * 1024 * 1024 + 123,
                                 participants=[0, 8], metadata={"pairs": [[0, 8]]})
    kv_msgs = [m for ph in kv_plan for m in ph["messages"]]
    assert len(kv_msgs) == 4 and all(m.kind == "kv" and m.protocol == "rdma" for m in kv_msgs)

    # fast_oracle bridge returns the full IoPerfReport contract
    fast = CalibratedAnalyticCache()
    r_sys = fast.run_system_comm("mi355x-8g", 16 * 1024 * 1024, mode="allreduce", num_gpus=8, gpus_per_node=8)
    IoPerfReport.from_dict(r_sys, strict=True)
    assert r_sys["metadata"]["algo"] in ("twoshot", "oneshot")

    # ---- P3: scale-out network (multi-rail 800G vs 400G, leaf/spine) -----
    e355 = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8, nics_per_gpu=4)
    e300 = L2IoEngine(arch="mi300x", gpus=64, nodes=8, gpus_per_node=8, nics_per_gpu=4)
    r355 = e355.evaluate("alltoall", 4 * 1024 * 1024, topk=8)
    r300 = e300.evaluate("alltoall", 4 * 1024 * 1024, topk=8)
    assert r355["total_us"] < r300["total_us"], f"MI355X 800G rails should beat MI300X 400G: {r355['total_us']} vs {r300['total_us']}"
    r128 = L2IoEngine(arch="mi355x", gpus=128, nodes=16, gpus_per_node=8).evaluate(
        "sendrecv", 4 * 1024 * 1024, participants=[0, 127], metadata={"src_gpu": 0, "dst_gpu": 127}, protocol="rdma",
    )
    assert r128["total_us"] > r355["total_us"] * 0.1 and any(lm["kind"] == "rdma" for lm in r128["link_metrics"])
    md = format_io_report_markdown(r355)
    assert "Bottleneck Links" in md and "Top Die Traffic" in md
    print(
        f"PASS [p0_p3_die_system_io]: topo {t8.summary()}; compute={cu_one['compute_us']:.1f}us; "
        f"mem_hbm={rm['metadata']['io_makespan_us']:.1f}us; AR twoshot/oneshot={r_two['total_us']:.1f}/{r_one['total_us']:.1f}us; "
        f"64g AR/A2A={r_ar64['total_us']:.1f}/{r_a2a64['total_us']:.1f}us; 4-rail A2A MI355X/MI300X={r355['total_us']:.1f}/{r300['total_us']:.1f}us"
    )

def test_io_followup_coherence_dcqcn_collectives_calibration_and_cpp():
    """Follow-up #1-#5: C++ IO engine, coherence/atomics, collective detail, DCQCN, calibration_io."""
    import copy
    import json
    import os
    import tempfile
    from contracts import (
        build_system_topology, FabricMessageStream, FabricMessage,
        MemRequestStream, MemRequest, IoPerfReport,
    )
    from contracts.topology import load_io_calibration
    from modules.microarch.python.memio import simulate_memio, find_cpp_io_binary
    from modules.kernel_isa import L2IoEngine
    from modules.kernel_isa.src.l2_io import plan_collective

    # ---- #5 calibration_io.json: provenance + overrides + strict validation ----
    cal = load_io_calibration()
    assert cal["enabled"] == 1 and cal["_meta"]["status"] == "loaded" and len(cal["_meta"]["sha256"]) == 64
    for key in ("sdf_bandwidth_gbps", "pcie_wire_eff", "nic_wire_eff", "switch_lat_us", "nic_hop_lat_us", "coherence", "dcqcn"):
        prov = cal["provenance"].get(key)
        assert isinstance(prov, dict) and prov.get("source") and prov.get("status") == "uncalibrated_estimate", key
    t_cal = build_system_topology("mi355x", gpus=8)
    ic = t_cal.metadata["io_calibration"]
    assert ic["enabled"] is True and ic["sha256"] == cal["_meta"]["sha256"]
    assert "sdf_lanes" in ic["arch_overrides"] and "switch_lat_us" in ic["arch_overrides"]
    assert abs(t_cal.metadata["arch_spec"]["sdf_bandwidth_gbps"] - 8 * 128 * 2.4) < 1e-6
    with tempfile.TemporaryDirectory() as td:
        p_cal = os.path.join(td, "cal_io.json")
        with open(p_cal, "w", encoding="utf-8") as f:
            json.dump({
                "schema_version": "1.0", "enabled": 1,
                "defaults": {"coherence": {"line_bytes": 64}},
                "arch": {"mi355x": {"switch_lat_us": 1.23, "pcie_wire_eff": 0.5, "sdf_lanes": 4}},
                "provenance": {"switch_lat_us": {"source": "unit-test-microbench", "status": "microbenchmark"}},
            }, f)
        t_ov = build_system_topology("mi355x", gpus=8, io_cal_path=p_cal)
        assert abs(t_ov.metadata["arch_spec"]["switch_lat_us"] - 1.23) < 1e-9
        assert abs(t_ov.metadata["arch_spec"]["pcie_wire_eff"] - 0.5) < 1e-9
        assert abs(t_ov.metadata["arch_spec"]["sdf_bandwidth_gbps"] - 4 * 128 * 2.4) < 1e-6
        assert all(abs(ln.wire_efficiency - 0.5) < 1e-9 for ln in t_ov.links if ln.kind == "pcie")
        assert t_ov.metadata["io_calibration"]["sha256"] != t_cal.metadata["io_calibration"]["sha256"]
        t_nocal = build_system_topology("mi355x", gpus=8, no_io_cal=True)
        assert t_nocal.metadata["io_calibration"]["status"] == "disabled"
        assert abs(t_nocal.metadata["arch_spec"]["switch_lat_us"] - 0.7) < 1e-9
        bad_cal = os.path.join(td, "bad.json")
        with open(bad_cal, "w", encoding="utf-8") as f:
            json.dump({"arch": {"mi355x": {"not_a_real_io_knob": 1}}}, f)
        try:
            build_system_topology("mi355x", gpus=8, io_cal_path=bad_cal)
            raise AssertionError("unknown calibration_io override must be rejected")
        except ValueError:
            pass

    # ---- #2 coherence / remote atomics ----
    t8 = build_system_topology("mi300x", gpus=8)
    mem = MemRequestStream(requests=[
        MemRequest(req_id="r0", bytes=256, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0", metadata={"address": 0x10000}),
        MemRequest(req_id="w1", bytes=256, target="remote_gpu", target_gpu=0, kind="write", source_gpu=1, source_die="gpu1-xcd0", metadata={"address": 0x10000}),
        MemRequest(req_id="r2", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=2, source_die="gpu2-xcd0", metadata={"address": 0x10000}),
        MemRequest(req_id="a3", bytes=8, target="remote_gpu", target_gpu=3, kind="atomic", atomic_op="add", source_gpu=2, source_die="gpu2-xcd0", metadata={"address": 0x20000}),
    ], metadata={"coherence_protocol": "directory"})
    coh = simulate_memio(t8, mem_stream=mem, fidelity="flow", backend="python")
    cs = coh["metadata"]["coherence"]
    assert cs["enabled"] and cs["protocols"] == ["directory"]
    assert cs["directory_lookups"] == 6 and cs["invalidations"] == 2 and cs["dirty_recalls"] == 1 and cs["snoops"] == 0
    assert cs["remote_atomics"] == 1 and cs["local_atomics"] == 0 and cs["atomic_ops"] == 1
    # enhanced model adds probe-filter hit/miss latency and directory-shard conflict penalty
    # round 3: multi-level probe filter (L0 region + L1 line) updates penalty to 1.684 us
    assert abs(cs["coherence_penalty_us"] - 1.684) < 1e-6 and abs(cs["atomic_penalty_us"] - 0.77) < 1e-6
    assert cs["probe_filter_hits"] > 0 and cs["probe_filter_misses"] > 0
    flow_by_id = {fe["flow_id"]: fe for fe in coh["metadata"]["flow_summary"]}
    assert flow_by_id["mem:r2"]["latency_us"] > flow_by_id["mem:r2"]["coherence_us"] > 0.0
    assert flow_by_id["mem:a3"]["extra_us"] >= 0.84
    IoPerfReport.from_dict(coh, strict=True)
    # snoop protocol broadcasts writes to all peers and invalidates the sharer
    mem_snoop = MemRequestStream(requests=[
        MemRequest(req_id="sr0", bytes=128, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0", metadata={"address": 0x20000}),
        MemRequest(req_id="sw1", bytes=128, target="remote_gpu", target_gpu=0, kind="write", source_gpu=1, source_die="gpu1-xcd0", metadata={"address": 0x20000}),
    ], metadata={"coherence_protocol": "snoop"})
    sn = simulate_memio(t8, mem_stream=mem_snoop, fidelity="flow")
    cs2 = sn["metadata"]["coherence"]
    assert cs2["protocols"] == ["snoop"] and cs2["snoop_broadcasts"] == 7 and cs2["invalidations"] == 1 and cs2["directory_lookups"] == 0
    # opt-in: default remains coherence-free
    plain = simulate_memio(t8, mem_stream=MemRequestStream(requests=[
        MemRequest(req_id="p0", bytes=128, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0", metadata={"address": 0x30000}),
    ]), fidelity="flow")
    assert plain["metadata"]["coherence"]["enabled"] is False and plain["metadata"]["coherence"]["coherence_penalty_us"] == 0.0

    # ---- #3 collective detail: ring/tree/RHD step phases, multi-rail stripes ----
    e8 = L2IoEngine(arch="mi355x", gpus=8, gpus_per_node=8)
    r_ring = e8.evaluate("allreduce", 16 * 1024 * 1024, algo="ring")
    assert len(r_ring["phases_us"]) == 14 and r_ring["metadata"]["phase_names"][0].endswith("rs_step0")
    r_tree = e8.evaluate("allreduce", 16 * 1024 * 1024, algo="tree")
    assert len(r_tree["phases_us"]) == 6 and any("broadcast_level" in x for x in r_tree["metadata"]["phase_names"])
    r_rhd = e8.evaluate("allreduce", 16 * 1024 * 1024, algo="rhd")
    assert len(r_rhd["phases_us"]) == 6 and any("rhd_ag_step" in x for x in r_rhd["metadata"]["phase_names"])
    assert r_rhd["total_us"] < r_ring["total_us"] < r_tree["total_us"]

    e64 = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8)
    r_hier = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="hierarchical")
    assert r_hier["metadata"]["plan_metadata"]["inter_algo"] == "rhd" and len(r_hier["phases_us"]) == 8

    # multi-rail fine-grained striping (4 x 800G NICs per GPU)
    op_plan, plan64 = plan_collective(e64.topology, "allreduce", 16 * 1024 * 1024, algo="hierarchical")
    e64r = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8, nics_per_gpu=4)
    op_plan_r, plan64r = plan_collective(e64r.topology, "allreduce", 16 * 1024 * 1024, algo="hierarchical")
    rdma_msgs = [m for ph in plan64r for m in ph["messages"] if m.protocol == "rdma"]
    rail_counts = {r: sum(1 for m in rdma_msgs if m.metadata.get("rail") == r) for r in range(4)}
    assert all(v > 0 for v in rail_counts.values()), f"RDMA messages must spread across rails: {rail_counts}"
    # large RDMA messages are striped across all 4 rails
    big_msgs = [m for m in rdma_msgs if m.metadata.get("phase_name") == "inter_rhd_rs_step0"]
    assert any("stripe_index" in m.metadata for m in big_msgs)
    r_hier_r = e64r.evaluate("allreduce", 16 * 1024 * 1024, algo="hierarchical")
    assert r_hier_r["total_us"] < r_hier["total_us"] * 0.8, f"4-rail striping should cut time: {r_hier_r['total_us']} vs {r_hier['total_us']}"

    # ---- #4 DCQCN ECN-driven sender rate reduction ----
    incast = FabricMessageStream(messages=[
        FabricMessage(msg_id=f"inc-{g}", src_gpu=g, dst_gpu=0, size_bytes=256 * 1024, protocol="rdma")
        for g in range(1, 8)
    ])
    r_on = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                          dcqcn=True, backend="python")
    r_off = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                           dcqcn=False, backend="python")
    d_on, d_off = r_on["metadata"]["dcqcn"], r_off["metadata"]["dcqcn"]
    assert d_on["enabled"] and d_on["rate_reductions"] > 0 and d_on["cnp_received"] > 0
    assert d_on["flows_congested"] == 7 and 0.0 < d_on["avg_rate_drop_pct"] <= 100.0
    assert d_on["min_final_rate_gbps"] < 44.0 and d_on["total_cnp_sent"] > 0
    assert d_off["enabled"] is False and d_off["rate_reductions"] == 0 and d_off["cnp_received"] == 0
    assert r_on["total_us"] > r_off["total_us"], "sender throttling should not make congested flow faster than unthrottled"
    # no congestion => no rate reduction
    quiet = FabricMessageStream(messages=[FabricMessage(msg_id="q", src_gpu=0, dst_gpu=1, size_bytes=64 * 1024, protocol="xgmi")])
    rq = simulate_memio(t8, fabric_stream=quiet, fidelity="packet", dcqcn=True, backend="python")
    assert rq["metadata"]["dcqcn"]["rate_reductions"] == 0 and rq["metadata"]["dcqcn"]["avg_rate_drop_pct"] == 0.0

    # ---- #1 C++ IO trace engine parity (runs when a native binary is available) ----
    cpp_bin = find_cpp_io_binary()
    if cpp_bin:
        cases = [
            ("flow", t8, incast, False),
            ("packet", t8, incast, False),
            ("packet", t8, incast, True),
            ("packet", t8, quiet, True),
        ]
        for fid, topo, stream, dc in cases:
            py = simulate_memio(topo, fabric_stream=stream, fidelity=fid, ecn_delay_us=0.001, pfc_delay_us=0.002,
                                dcqcn=dc, backend="python")
            cp = simulate_memio(topo, fabric_stream=stream, fidelity=fid, ecn_delay_us=0.001, pfc_delay_us=0.002,
                                dcqcn=dc, backend="cpp", cpp_bin=cpp_bin)
            assert cp["metadata"]["engine"] == "cpp" and cp["metadata"]["cpp_fallback_reason"] == ""
            assert abs(cp["metadata"]["io_makespan_us"] - py["metadata"]["io_makespan_us"]) < 1e-4, (fid, dc)
            assert cp["metadata"]["num_packets"] == py["metadata"]["num_packets"]
            assert cp["metadata"]["dcqcn"].get("rate_reductions") == py["metadata"]["dcqcn"].get("rate_reductions")
            assert cp["metadata"]["dcqcn"].get("cnp_received", 0) == py["metadata"]["dcqcn"].get("cnp_received", 0)
            lcp = {x["link_id"]: (x["tx_bytes"], x["ecn_marks"], x["credit_stalls"]) for x in cp["link_metrics"]}
            lpy = {x["link_id"]: (x["tx_bytes"], x["ecn_marks"], x["credit_stalls"]) for x in py["link_metrics"]}
            assert lcp == lpy, f"C++/Python link telemetry mismatch on {fid}/{dc}"
        # coherence + atomic flows also execute through the C++ trace engine
        cp_coh = simulate_memio(t8, mem_stream=mem, fidelity="packet", backend="cpp", cpp_bin=cpp_bin, dcqcn=False)
        py_coh = simulate_memio(t8, mem_stream=mem, fidelity="packet", backend="python", dcqcn=False)
        assert cp_coh["metadata"]["engine"] == "cpp"
        assert cp_coh["metadata"]["coherence"] == py_coh["metadata"]["coherence"]
        assert abs(cp_coh["metadata"]["io_makespan_us"] - py_coh["metadata"]["io_makespan_us"]) < 1e-4
        # auto mode uses the C++ engine for packet fidelity
        auto = simulate_memio(t8, fabric_stream=quiet, fidelity="packet", backend="auto", dcqcn=True)
        assert auto["metadata"]["engine"] == "cpp"
    print("PASS [io_followup]: calibration_io provenance/override, directory/snoop coherence + remote atomics, "
          "ring/tree/RHD phases + multi-rail striping, DCQCN rate control"
          + (", C++ IO engine parity" if cpp_bin else ", C++ engine skipped on this platform"))


def test_io_followup_round2_coherence_cosim_autotune_dcqcn_calibration():
    """Round 2: co-sim timeline, MESI/MOESI+atomics, autotune/rail failure, DCQCN/PFC details, calibration import."""
    import copy
    import json
    import os
    import tempfile
    from contracts import (
        build_system_topology, set_link_failures, ComputeTrace, ComputeOp,
        FabricMessageStream, FabricMessage, MemRequestStream, MemRequest,
        IoPerfReport,
    )
    from modules.microarch.python.memio import simulate_memio, find_cpp_io_binary
    from modules.microarch.python.cosim import simulate_cosim, build_cosim_trace, tasks_from_compute_trace
    from modules.kernel_isa import L2IoEngine
    from tools.calibrate_io import apply_measurements, axis2_axis7_io_regression

    cpp_bin = find_cpp_io_binary()

    # ---- #1 joint compute/comm co-simulation on one timeline ----
    topo2 = build_system_topology("mi355x", gpus=2)
    fs = FabricMessageStream(messages=[
        FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=4 * 1024 * 1024, protocol="xgmi")
    ])
    tasks = [
        {"task_id": "t0", "gpu": 0, "duration_us": 100.0},
        {"task_id": "t1", "gpu": 0, "duration_us": 100.0, "depends_on": ["t0"]},
    ]
    r_async = simulate_cosim(topo2, compute_tasks=tasks, fabric_stream=fs, flow_launch="after_compute", backend="python")
    assert abs(r_async["flows"][0]["start_us"] - 200.0) < 1e-6, f"after_compute must launch at t1 end (200us): {r_async['flows']}"
    assert abs(r_async["total_us"] - (200.0 + r_async["comm_active_us"])) < 1e-4
    assert abs(r_async["compute_busy_us"] - 200.0) < 1e-6
    assert abs(r_async["overlap_us"]) < 1e-6 and abs(r_async["comm_exposed_us"] - r_async["comm_active_us"]) < 1e-6
    # Pipelined overlap: t0 releases m0 at t0 end (100us), overlapping fully with t1 [100, 200]
    tasks_pipe = [
        {"task_id": "t0", "gpu": 0, "duration_us": 100.0, "flows_end": ["msg:m0"]},
        {"task_id": "t1", "gpu": 0, "duration_us": 100.0, "depends_on": ["t0"]},
    ]
    r_pipe = simulate_cosim(topo2, compute_tasks=tasks_pipe, fabric_stream=fs, flow_launch="manual", backend="python")
    assert abs(r_pipe["flows"][0]["start_us"] - 100.0) < 1e-6
    assert abs(r_pipe["total_us"] - 200.0) < 1e-6
    assert abs(r_pipe["overlap_us"] - r_pipe["comm_active_us"]) < 1e-6 and r_pipe["overlap_us"] > 60.0
    assert r_pipe["comm_exposed_us"] == 0.0 and r_pipe["speedup"] > 1.3
    r_conc = simulate_cosim(topo2, compute_tasks=tasks, fabric_stream=fs, flow_launch="concurrent", backend="python")
    assert r_conc["flows"][0]["start_us"] == 0.0 and r_conc["overlap_us"] > 60.0
    r_sync = simulate_cosim(topo2, compute_tasks=tasks, fabric_stream=fs, flow_launch="manual",
                            flow_deps={"msg:m0": ["t0"]}, sync_after_comm=True, backend="python")
    assert abs(r_sync["overlap_us"]) < 1e-6 and r_sync["comm_exposed_us"] > 60.0
    assert abs(r_sync["tasks"][1]["start_us"] - r_sync["flows"][0]["end_us"]) < 1e-6
    # cycle-derived tasks (`cycles / freq_ghz / 1000` us) and ComputeTrace conversion
    tr = ComputeTrace(ops=[
        ComputeOp(op_id="g0", m=4096, n=4096, k=7168, precision="fp8"),
        ComputeOp(op_id="g1", m=4096, n=4096, k=7168, precision="fp8"),
    ])
    cyc_tasks = tasks_from_compute_trace(tr, topo2, cycles_by_gpu={0: 18030, 1: 18030})
    assert len(cyc_tasks) == 2 and abs(cyc_tasks[0]["duration_us"] - 18030 / (2.4 * 1000.0)) < 1e-4
    r_tr = simulate_cosim(topo2, compute_trace=tr, fabric_stream=fs, flow_launch="concurrent", backend="auto")
    assert r_tr["total_us"] > 0.0 and len(r_tr["tasks"]) >= 1
    if cpp_bin:
        r_async_cpp = simulate_cosim(topo2, compute_tasks=tasks, fabric_stream=fs, flow_launch="after_compute",
                                     backend="cpp", cpp_bin=cpp_bin)
        assert r_async_cpp["engine"] == "cpp"
        assert abs(r_async_cpp["total_us"] - r_async["total_us"]) < 1e-4
        assert abs(r_async_cpp["overlap_us"] - r_async["overlap_us"]) < 1e-4
        r_pipe_cpp = simulate_cosim(topo2, compute_tasks=tasks_pipe, fabric_stream=fs, flow_launch="manual",
                                    backend="cpp", cpp_bin=cpp_bin)
        assert abs(r_pipe_cpp["total_us"] - r_pipe["total_us"]) < 1e-4
        assert abs(r_pipe_cpp["overlap_us"] - r_pipe["overlap_us"]) < 1e-4
        r_sync_cpp = simulate_cosim(topo2, compute_tasks=tasks, fabric_stream=fs, flow_launch="manual",
                                    flow_deps={"msg:m0": ["t0"]}, sync_after_comm=True,
                                    backend="cpp", cpp_bin=cpp_bin)
        assert abs(r_sync_cpp["total_us"] - r_sync["total_us"]) < 1e-4
        assert abs(r_sync_cpp["overlap_us"]) < 1e-4

    # ---- #2 coherence: MESI/MOESI, sharding/probe filter/overflow, atomics ordering/contention, pipelining ----
    t8 = build_system_topology("mi300x", gpus=8)
    def _coh_run(proto, reqs, topo=t8):
        ms = MemRequestStream(requests=reqs, metadata={"coherence_protocol": proto})
        rep = simulate_memio(topo, mem_stream=ms, fidelity="flow", backend="python")
        IoPerfReport.from_dict(rep, strict=True)
        return rep["metadata"]["coherence"], rep

    # MESI vs MOESI on the same sequence: exclusive read -> remote read -> remote write -> shared read
    seq = [
        MemRequest(req_id="r0", bytes=128, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                   coherence="mesi", metadata={"address": 0x80000, "exclusive": True}),
        MemRequest(req_id="r1", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=1,
                   source_die="gpu1-xcd0", coherence="mesi", metadata={"address": 0x80000}),
        MemRequest(req_id="w2", bytes=128, target="remote_gpu", target_gpu=0, kind="write", source_gpu=1,
                   source_die="gpu1-xcd0", coherence="mesi", metadata={"address": 0x80000}),
        MemRequest(req_id="r3", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=2,
                   source_die="gpu2-xcd0", coherence="mesi", metadata={"address": 0x80000}),
        MemRequest(req_id="r4", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=3,
                   source_die="gpu3-xcd0", coherence="mesi", metadata={"address": 0x80000}),
    ]
    mesi, rep_mesi = _coh_run("mesi", seq)
    trans = mesi["state_transitions"]
    assert "I->E" in trans and "E->S" in trans and "S->M" in trans and "M->S" in trans
    assert mesi["writebacks"] >= 1 and mesi["downgrades"] >= 1
    assert mesi["probe_filter_levels"] == 2 and mesi["probe_filter_hits"] > 0 and mesi["probe_filter_misses"] > 0
    assert mesi["directory_shards"] == 16
    assert mesi["coherence_penalty_us"] > 0.0
    # rebuild requests with coherence=moesi
    seq_moesi = [MemRequest.from_dict({**r.to_dict(), "coherence": "moesi"}) for r in seq]
    moesi, _ = _coh_run("moesi", seq_moesi)
    assert "M->O" in moesi["state_transitions"] or moesi["owned_supply"] > 0
    assert moesi["owned_supply"] >= 1 and moesi["writebacks"] < mesi["writebacks"]

    # directory overflow fallback + probe filter with tiny capacity
    topo_ov = build_system_topology("mi300x", gpus=8)
    topo_ov.metadata["io_calibration"] = copy.deepcopy(topo_ov.metadata["io_calibration"])
    topo_ov.metadata["io_calibration"]["coherence"]["dir_capacity_lines"] = 4
    ov_reqs = [
        MemRequest(req_id=f"ov{i}", bytes=256, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                   coherence="mesi", metadata={"address": 0x100000 + i * 0x4000})
        for i in range(4)
    ]
    ov, _ = _coh_run("mesi", ov_reqs, topo=topo_ov)
    assert ov["directory_overflows"] > 0 and ov["overflow_fallbacks"] > 0

    # atomics: ordering/fence, per-line contention serialization, CAS rollback
    atomic_reqs = [
        MemRequest(req_id="a0", bytes=8, target="remote_gpu", target_gpu=1, kind="atomic", atomic_op="add",
                   memory_order="relaxed", source_gpu=0, source_die="gpu0-xcd0", coherence="mesi",
                   metadata={"address": 0x30000}),
        MemRequest(req_id="a1", bytes=8, target="remote_gpu", target_gpu=1, kind="atomic", atomic_op="cas",
                   memory_order="seq_cst", fence=True, source_gpu=2, source_die="gpu2-xcd0", coherence="mesi",
                   metadata={"address": 0x30000, "cas_attempts": 2}),
        MemRequest(req_id="a2", bytes=8, target="remote_gpu", target_gpu=1, kind="atomic", atomic_op="fadd",
                   memory_order="acq_rel", source_gpu=3, source_die="gpu3-xcd0", coherence="mesi",
                   metadata={"address": 0x30000, "cas_contended_fail": True}),
    ]
    ac, rep_ac = _coh_run("mesi", atomic_reqs)
    assert ac["remote_atomics"] == 3 and ac["atomic_contention"] >= 1
    assert ac["atomic_rollbacks"] >= 1 and ac["atomic_serialization_us"] > 0.0
    assert ac["fence_count"] == 1 and ac["atomic_order_penalty_us"] > 0.0
    assert ac["memory_orders"].get("seq_cst") == 1 and ac["memory_orders"].get("acq_rel") == 1
    assert ac["atomic_penalty_us"] > 0.77 * 3

    # bulk request pipelining reduces serial coherence penalty vs linear scaling
    def _bulk_pen(lines):
        ms = MemRequestStream(requests=[MemRequest(
            req_id=f"b{lines}", bytes=lines * 128, target="hbm", kind="read", source_gpu=0,
            source_die="gpu0-xcd0", coherence="mesi", metadata={"address": 0x900000})],
            metadata={"coherence_protocol": "mesi"})
        return simulate_memio(t8, mem_stream=ms, fidelity="flow")["metadata"]["coherence"]
    small = _bulk_pen(4096)
    big = _bulk_pen(32768)
    assert big["overflow_scaled_lines"] == 32768 - 4096 and big["coherence_pipeline_width"] == 16
    linear_bound = small["coherence_penalty_us"] * (32768.0 / 4096.0)
    assert big["coherence_penalty_us"] < linear_bound * 0.5, (big["coherence_penalty_us"], linear_bound)
    assert abs(big["coherence_penalty_us"] - small["coherence_penalty_us"] * (4096 + (32768 - 4096) / 16.0) / 4096.0) < 0.05

    # ---- #3 autotune, adaptive rail/failure degradation ----
    e64 = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8)
    r_auto = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune")
    at = r_auto["metadata"]["autotune"]
    assert at["enabled"] and at["selected"] == r_auto["metadata"]["algo"]
    assert len(at["candidates"]) >= 3
    assert at["best_us"] <= min(c["total_us"] for c in at["candidates"]) + 1e-9
    assert all(c["algo"] == at["selected"] and abs(c["total_us"] - at["best_us"]) < 1e-9 for c in at["candidates"] if c["algo"] == at["selected"])
    e8 = L2IoEngine(arch="mi355x", gpus=8, gpus_per_node=8)
    r_auto8 = e8.evaluate("allreduce", 16 * 1024 * 1024, autotune=True)
    assert r_auto8["metadata"]["autotune"]["selected"] in ("twoshot", "ring", "rhd", "tree", "oneshot")

    # adaptive rail degradation on link failure
    t4 = build_system_topology("mi355x", gpus=64, nodes=8, gpus_per_node=8, nics_per_gpu=4)
    r4 = L2IoEngine(topology=t4).evaluate("alltoall", 4 * 1024 * 1024, topk=8)
    t4f = build_system_topology("mi355x", gpus=64, nodes=8, gpus_per_node=8, nics_per_gpu=4)
    failed = [ln.id for ln in t4f.links if ln.kind == "rdma" and ("-r2-" in ln.id or "-r3-" in ln.id)]
    set_link_failures(t4f, failed)
    r4f = L2IoEngine(topology=t4f).evaluate("alltoall", 4 * 1024 * 1024, topk=8)
    assert r4f["total_us"] > r4["total_us"], (r4f["total_us"], r4["total_us"])
    used_rdma = [lm for lm in r4f["link_metrics"] if lm["kind"] == "rdma" and lm["tx_bytes"] > 0]
    assert used_rdma and all("-r2-" not in lm["link_id"] and "-r3-" not in lm["link_id"] for lm in used_rdma)
    # same-node auto protocol falls back from failed xGMI to RDMA path
    t2f = build_system_topology("mi300x", gpus=2)
    set_link_failures(t2f, [ln.id for ln in t2f.links if ln.kind == "xgmi"])
    r2f = L2IoEngine(topology=t2f).evaluate("allreduce", 4 * 1024 * 1024, algo="oneshot", protocol="auto")
    kinds_f = {lm["kind"] for lm in r2f["link_metrics"] if lm["tx_bytes"] > 0}
    assert "rdma" in kinds_f and "pcie" in kinds_f and r2f["total_us"] > 0.0

    # ---- #4 DCQCN/PFC details: probabilistic ECN, dynamic alpha, CNP suppression, real pause frames + watchdog ----
    incast = FabricMessageStream(messages=[
        FabricMessage(msg_id=f"inc-{g}", src_gpu=g, dst_gpu=0, size_bytes=256 * 1024, protocol="rdma")
        for g in range(1, 8)
    ])
    r_on = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                          dcqcn=True, backend="python")
    r_off = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                           dcqcn=False, backend="python")
    d_on, d_off = r_on["metadata"]["dcqcn"], r_off["metadata"]["dcqcn"]
    assert d_on["ecn_mode"] == "probabilistic" and d_on["alpha_g"] == 0.125 and d_on["alpha_init"] == 0.2
    assert d_on["rate_reductions"] > 0 and d_on["cnp_received"] > 0 and d_on["flows_congested"] == 7
    assert d_on["cnp_suppressed"] > 0 and d_on["pfc_pause_frames"] > 0
    assert d_off["pfc_pause_frames"] > 0 and d_off["pfc_watchdog_hits"] > 0
    assert r_on["total_us"] > r_off["total_us"]
    # probabilistic vs threshold ECN mark counts (same seed/flow set, deterministic)
    topo_p = build_system_topology("mi300x", gpus=8)
    topo_p.metadata["io_calibration"] = copy.deepcopy(topo_p.metadata["io_calibration"])
    topo_p.metadata["io_calibration"]["dcqcn"].update({"ecn_max_prob": 0.1})
    r_low = simulate_memio(topo_p, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                           dcqcn=False, backend="python")
    topo_h = build_system_topology("mi300x", gpus=8)
    topo_h.metadata["io_calibration"] = copy.deepcopy(topo_h.metadata["io_calibration"])
    topo_h.metadata["io_calibration"]["dcqcn"].update({"ecn_mode": "threshold"})
    r_thr = simulate_memio(topo_h, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                           dcqcn=False, backend="python")
    marks_low = sum(lm["ecn_marks"] for lm in r_low["link_metrics"])
    marks_thr = sum(lm["ecn_marks"] for lm in r_thr["link_metrics"])
    marks_prob = sum(lm["ecn_marks"] for lm in r_off["link_metrics"])
    assert 0 < marks_low < marks_prob <= marks_thr

    # C++ parity on the enhanced DCQCN/PFC/coherence path
    if cpp_bin:
        for dc in (False, True):
            py = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                                dcqcn=dc, backend="python")
            cp = simulate_memio(t8, fabric_stream=incast, fidelity="packet", ecn_delay_us=0.001, pfc_delay_us=0.002,
                                dcqcn=dc, backend="cpp", cpp_bin=cpp_bin)
            assert cp["metadata"]["engine"] == "cpp"
            assert abs(cp["metadata"]["io_makespan_us"] - py["metadata"]["io_makespan_us"]) < 1e-4
            for k in ("rate_reductions", "cnp_received", "rate_recoveries", "total_cnp_sent", "cnp_suppressed",
                      "pfc_pause_frames", "pfc_watchdog_hits"):
                assert cp["metadata"]["dcqcn"].get(k, 0) == py["metadata"]["dcqcn"].get(k, 0), (dc, k)
            assert abs(cp["metadata"]["dcqcn"].get("avg_rate_drop_pct", 0.0) - py["metadata"]["dcqcn"].get("avg_rate_drop_pct", 0.0)) < 0.01
            lcp = {x["link_id"]: (x["tx_bytes"], x["ecn_marks"], x["credit_stalls"], x.get("pfc_pause_frames"))
                   for x in cp["link_metrics"]}
            lpy = {x["link_id"]: (x["tx_bytes"], x["ecn_marks"], x["credit_stalls"], x.get("pfc_pause_frames"))
                   for x in py["link_metrics"]}
            assert lcp == lpy
        cp_coh = simulate_memio(t8, mem_stream=MemRequestStream(requests=atomic_reqs, metadata={"coherence_protocol": "mesi"}),
                                fidelity="packet", backend="cpp", cpp_bin=cpp_bin, dcqcn=False)
        py_coh = simulate_memio(t8, mem_stream=MemRequestStream(requests=atomic_reqs, metadata={"coherence_protocol": "mesi"}),
                                fidelity="packet", backend="python", dcqcn=False)
        assert cp_coh["metadata"]["coherence"] == py_coh["metadata"]["coherence"]
        assert abs(cp_coh["metadata"]["io_makespan_us"] - py_coh["metadata"]["io_makespan_us"]) < 1e-4

    # ---- #5 calibration microbenchmark import + provenance + Axis2/7 IO regression ----
    base_cal_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                                 "modules", "microarch", "config", "calibration_io.json")
    with open(base_cal_path, "r", encoding="utf-8") as f:
        base_cal = json.load(f)
    meas = {
        "sdf_bandwidth_gbps": 2600.0, "pcie_wire_eff": 0.90, "nic_wire_eff": 0.86,
        "nic_hop_lat_us": 1.05, "switch_lat_us": 0.62,
        "coherence.dir_lookup_lat_us": 0.027, "coherence.atomic_remote_lat_us": 0.60,
    }
    cal2 = apply_measurements(base_cal, meas, "mi355x", host="unit-test-mi355x", measured_at="2026-12-16T00:00:00Z",
                              commands=["rocm-bandwidth-test", "ib_write_bw"])
    assert cal2["provenance"]["switch_lat_us"]["status"] == "microbenchmark"
    assert cal2["provenance"]["switch_lat_us"]["host"] == "unit-test-mi355x"
    assert cal2["provenance"]["coherence"]["status"] == "microbenchmark"
    assert cal2["arch"]["mi355x"]["switch_lat_us"] == 0.62 and cal2["arch"]["mi355x"]["sdf_bandwidth_gbps"] == 2600.0
    assert cal2["defaults"]["coherence"]["dir_lookup_lat_us"] == 0.027
    with tempfile.TemporaryDirectory() as td:
        cal_path = os.path.join(td, "calibration_io_measured.json")
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump(cal2, f)
        t_m = build_system_topology("mi355x", gpus=8, io_cal_path=cal_path)
        assert t_m.metadata["arch_spec"]["switch_lat_us"] == 0.62
        assert t_m.metadata["arch_spec"]["sdf_bandwidth_gbps"] == 2600.0
        assert t_m.metadata["io_calibration"]["provenance"]["switch_lat_us"]["status"] == "microbenchmark"
        assert t_m.metadata["io_calibration"]["sha256"] != build_system_topology("mi355x", gpus=8).metadata["io_calibration"]["sha256"]
        reg_default = axis2_axis7_io_regression()
        reg_cal = axis2_axis7_io_regression(cal_path)
        assert reg_cal["axis2_io"]["calibration"] != reg_default["axis2_io"]["calibration"]
        assert reg_cal["axis2_io"]["tp_allreduce_us"] > 0 and reg_cal["axis2_io"]["dp_ep_alltoall_us"] > 0
        assert reg_cal["axis7_io"]["pd_kv_transfer_32mb_us"] > 0 and reg_cal["axis7_io"]["latency_p99_us"] >= 0
        try:
            apply_measurements(base_cal, {"not_a_measurement": 1.0}, "mi355x")
            raise AssertionError("unknown measurement key must be rejected")
        except ValueError:
            pass
    print("PASS [io_followup_round2]: joint compute/comm co-sim (+C++ parity), MESI/MOESI + sharding/probe-filter/overflow/"
          "atomic ordering/contention/rollback/pipelining, autotune + adaptive rail failure, "
          "probabilistic ECN + dynamic alpha + CNP suppression + PFC frames/watchdog, microbenchmark calibration import + Axis2/7 regression")


def test_io_followup_round3_cycle_scoreboard_coherence_queue_model_autotune_dcqcn_pfc():
    """Round 3: cycle-clock scoreboard co-sim + packet feedback, directory HW queues / multi-level
    ProFO / SC-TSO-RCpc checks, multi-objective autotune + cache + energy calibration, QCN state
    machine / PFC priority + deadlock + switch shared buffer (Python/C++ parity)."""
    import copy
    import json
    import math
    import os
    import subprocess
    import tempfile
    from contracts import (
        build_system_topology, ComputeTrace, ComputeOp, FabricMessageStream, FabricMessage,
        MemRequestStream, MemRequest, IoPerfReport,
    )
    from modules.microarch.python.memio import simulate_memio, find_cpp_io_binary
    from modules.microarch.python.cosim import simulate_cosim
    from modules.kernel_isa import L2IoEngine
    from modules.kernel_isa.src.l2_io import engine as l2_engine_mod
    from tools.calibrate_io import (
        apply_measurements, axis2_axis7_io_regression,
    )

    cpp_bin = find_cpp_io_binary()

    # ---- #1 cycle-exact kernel scoreboard co-sim + packet/credit feedback + shared clock ----
    t2 = build_system_topology("mi355x", gpus=2)
    fs = FabricMessageStream(messages=[
        FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=4 * 1024 * 1024, protocol="xgmi")
    ])
    t_load = [
        {"task_id": "ld", "gpu": 0, "duration_us": 20.0, "wait_flows": ["msg:m0"], "load_issue_us": 0.0},
        {"task_id": "use", "gpu": 0, "duration_us": 50.0, "depends_on": ["ld"]},
    ]
    r_sb = simulate_cosim(t2, compute_tasks=t_load, fabric_stream=fs, flow_launch="manual", backend="python")
    ld, use = r_sb["tasks"]
    assert abs(ld["stall_us"] - (r_sb["flows"][0]["end_us"] - 20.0)) < 1e-5 and ld["stalled"]
    assert abs(use["start_us"] - r_sb["flows"][0]["end_us"]) < 1e-6
    assert abs(r_sb["metadata"]["scoreboard_stall_us"] - ld["stall_us"]) < 1e-5
    # cycle clock quantizes events to the 1/(freq*1000) us grid; cycles are integers
    r_cyc = simulate_cosim(t2, compute_tasks=t_load, fabric_stream=fs, flow_launch="manual",
                           clock="cycle", backend="python")
    assert r_cyc["metadata"]["clock"] == "cycle" and r_cyc["metadata"]["total_cycles"] > 0
    cp_us = r_cyc["metadata"]["freq_ghz"] * 1000.0
    for t in r_cyc["tasks"]:
        for key in ("start_us", "end_us", "stall_us"):
            assert abs(t[key] * cp_us - round(t[key] * cp_us)) < 1e-3, (t, key)
    # packet/credit feedback fixed point: converged flow end matches packet engine end
    r_pkt = simulate_cosim(t2, compute_tasks=t_load, fabric_stream=fs, flow_launch="manual",
                           clock="cycle", fabric_fidelity="packet", fabric_dcqcn=False,
                           max_iterations=8, backend="python")
    pf = r_pkt["metadata"]["packet_feedback"]
    assert pf["converged"] and pf["iterations"] >= 1 and pf["packet_mode_fallback"] is False
    check_stream = FabricMessageStream(messages=[
        FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=4 * 1024 * 1024,
                      protocol="xgmi", ready_us=r_pkt["flows"][0]["release_us"])
    ])
    p_only = simulate_memio(t2, fabric_stream=check_stream, fidelity="packet", dcqcn=False, backend="python")
    p_end = p_only["metadata"]["flow_summary"][0]["end_us"]
    # xGMI links use 128B MTU (one cache line per packet)
    assert pf["num_packets"] == p_only["metadata"]["num_packets"] == 4 * 1024 * 1024 // 128
    assert abs(r_pkt["tasks"][0]["end_us"] - max(20.0, p_end)) < 1e-4
    # contended packet feedback (8-to-1 incast) converges to a different (larger) makespan than flow mode
    t8 = build_system_topology("mi300x", gpus=8)
    incast = FabricMessageStream(messages=[
        FabricMessage(msg_id=f"inc-{g}", src_gpu=g, dst_gpu=0, size_bytes=256 * 1024, protocol="rdma")
        for g in range(1, 8)
    ])
    inc_tasks = [
        {"task_id": f"g{g}", "gpu": g, "duration_us": 5.0, "wait_flows": [f"msg:inc-{g}"]}
        for g in range(1, 8)
    ]
    r_inc_flow = simulate_cosim(t8, compute_tasks=inc_tasks, fabric_stream=incast, flow_launch="manual",
                                fabric_fidelity="flow", backend="python")
    r_inc_pkt = simulate_cosim(t8, compute_tasks=inc_tasks, fabric_stream=incast, flow_launch="manual",
                               fabric_fidelity="packet", fabric_dcqcn=True, max_iterations=10, backend="python")
    ipf = r_inc_pkt["metadata"]["packet_feedback"]
    assert ipf["converged"] and ipf["iterations"] <= 10
    assert r_inc_pkt["metadata"]["scoreboard_stalls"] >= 1
    assert ipf["dcqcn"]["enabled"] is True
    if cpp_bin:
        for clk in ("us", "cycle"):
            py = simulate_cosim(t2, compute_tasks=t_load, fabric_stream=fs, flow_launch="manual",
                                clock=clk, backend="python")
            cp = simulate_cosim(t2, compute_tasks=t_load, fabric_stream=fs, flow_launch="manual",
                                clock=clk, backend="cpp", cpp_bin=cpp_bin)
            assert cp["engine"] == "cpp"
            assert abs(cp["total_us"] - py["total_us"]) < 1e-3
            assert abs(cp["metadata"]["scoreboard_stall_us"] - py["metadata"]["scoreboard_stall_us"]) < 1e-3
            assert cp["metadata"]["scoreboard_stalls"] == py["metadata"]["scoreboard_stalls"]
            if clk == "cycle":
                assert cp["metadata"]["total_cycles"] == py["metadata"]["total_cycles"]
            assert abs(cp["tasks"][0]["end_us"] - py["tasks"][0]["end_us"]) < 1e-3
        # shared cycle clock + cycle-exact packet/credit fabric feedback into kernel scoreboard
        base_args = [cpp_bin, "--arch", "mi300x", "--gpus", "2", "--xcds", "1", "--cus", "2",
                     "--waves", "1", "--backend", "cpu", "--workload", "gemm", "--remote", "5",
                     "--window", "5000"]
        with tempfile.TemporaryDirectory() as td_fb:
            routes_fb = os.path.join(td_fb, "constrained_routes.json")
            with open(routes_fb, "w", encoding="utf-8") as rf:
                json.dump({
                    "schema_version": "hsim.fabric_topology.v1",
                    "params": {"dcqcn": False, "pfc": False, "qos_vc_isolation": True},
                    "links": [
                        {"id": "xgmi:0-1", "kind": "xgmi", "bw_gbps": 5.0, "latency_us": 2.0,
                         "credit_bytes": 512, "mtu_bytes": 128},
                        {"id": "xgmi:1-0", "kind": "xgmi", "bw_gbps": 5.0, "latency_us": 2.0,
                         "credit_bytes": 512, "mtu_bytes": 128},
                    ],
                    "routes": [
                        {"src_gpu": 0, "dst_gpu": 1, "hops": ["xgmi:0-1"]},
                        {"src_gpu": 1, "dst_gpu": 0, "hops": ["xgmi:1-0"]},
                    ],
                }, rf)
            p0 = subprocess.run(base_args + ["--fabric-topology", routes_fb],
                                capture_output=True, text=True, timeout=180)
            p1 = subprocess.run(base_args, capture_output=True, text=True, timeout=180)
        assert p0.returncode == 0 and p1.returncode == 0
        out0, out1 = p0.stdout, p1.stdout
        assert "[FabricTopology]" in out0 and "stalled 16" in out0
        assert "credit_stall_cycles=0" not in out0
        assert "fabric_extra_lat_cycles=0" not in out0
        cyc_fb = int(out0.split("sim cycles ")[1].split(" ")[0])
        cyc_base = int(out1.split("sim cycles ")[1].split(" ")[0])
        assert cyc_fb > cyc_base

    # ---- #2 coherence: directory HW queue, multi-level probe filter, memory consistency ----
    topo_q = build_system_topology("mi300x", gpus=8)
    topo_q.metadata["io_calibration"] = copy.deepcopy(topo_q.metadata["io_calibration"])
    topo_q.metadata["io_calibration"]["coherence"].update({"dir_queue_depth": 4, "dir_queue_service_us": 0.05})
    q_reqs = [
        MemRequest(req_id=f"q{i}", bytes=128, target="hbm", kind="read", source_gpu=0,
                   source_die="gpu0-xcd0", coherence="mesi",
                   metadata={"address": 0x400000 + (i % 4) * 128})
        for i in range(96)
    ]
    cq = simulate_memio(topo_q, mem_stream=MemRequestStream(requests=q_reqs, metadata={"coherence_protocol": "mesi"}),
                        fidelity="flow")["metadata"]["coherence"]
    assert cq["dir_queue_depth"] == 4 and cq["dir_queue_full_stalls"] > 0
    assert cq["dir_backpressure_us"] > 0.0 and cq["max_dir_queue_wait_us"] > 0.0
    assert cq["dir_shard_queue_len_peak"] >= 4
    # multi-level probe filter: L0 region hit when requester is the only GPU caching in the region
    pf_reqs = [
        MemRequest(req_id="p0", bytes=128, target="hbm", kind="write", source_gpu=0, source_die="gpu0-xcd0",
                   coherence="mesi", metadata={"address": 0x500000, "exclusive": True}),
        MemRequest(req_id="p1", bytes=128, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                   coherence="mesi", metadata={"address": 0x500000}),
        MemRequest(req_id="p2", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=1,
                   source_die="gpu1-xcd0", coherence="mesi", metadata={"address": 0x500000}),
        MemRequest(req_id="p3", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=1,
                   source_die="gpu1-xcd0", coherence="mesi", metadata={"address": 0x500000}),
    ]
    cp = simulate_memio(topo_q, mem_stream=MemRequestStream(requests=pf_reqs, metadata={"coherence_protocol": "mesi"}),
                        fidelity="flow")["metadata"]["coherence"]
    assert cp["probe_filter_levels"] == 2 and len(cp["probe_filter_level_hits"]) == 2
    assert cp["probe_filter_hits"] == cp["probe_filter_l0_hits"] + cp["probe_filter_l1_hits"]
    assert cp["probe_filter_l0_hits"] >= 1 and cp["probe_filter_l1_lookups"] >= 1
    assert cp["probe_filter_level_hits"][0] == cp["probe_filter_l0_hits"]
    assert cp["probe_filter_hierarchy"] == "l0_region_per_gpu,l1_line_per_shard"

    t8 = build_system_topology("mi300x", gpus=8)
    def _mm(model, reqs):
        c = simulate_memio(t8, mem_stream=MemRequestStream(
            requests=reqs, metadata={"coherence_protocol": "mesi", "memory_model": model}),
            fidelity="flow")["metadata"]["coherence"]
        return c
    # TSO: store then load to a different address can bypass the buffered store
    tso_reqs = [
        MemRequest(req_id="w0", bytes=64, target="hbm", kind="write", source_gpu=0, source_die="gpu0-xcd0",
                   metadata={"address": 0x1000}),
        MemRequest(req_id="r1", bytes=64, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                   ready_us=0.01, metadata={"address": 0x2000, "observed_after": ["w0"]}),
    ]
    c_tso = _mm("tso", tso_reqs)
    assert c_tso["memory_model"] == "tso" and c_tso["store_buffer_bypasses"] >= 1
    assert c_tso["store_buffer_drain_us"] >= 0.05 and c_tso["memory_model_pass"]
    c_sc = _mm("sc", tso_reqs)
    assert c_sc["model_order_penalty_us"] > 0.0 and c_sc["memory_model_pass"] and c_sc["model_violations"] == 0
    # future observed write: SC violation; TSO allowed as store-buffer bypass; RCpc allowed for relaxed read
    bad_reqs = [
        MemRequest(req_id="r0", bytes=64, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                   metadata={"address": 0x3000, "observed_after": ["w1"]}),
        MemRequest(req_id="w1", bytes=64, target="hbm", kind="write", source_gpu=1, source_die="gpu1-xcd0",
                   ready_us=1.0, metadata={"address": 0x3000}),
    ]
    c_sc_bad = _mm("sc", bad_reqs)
    assert c_sc_bad["model_violations"] == 1 and c_sc_bad["memory_model_pass"] is False
    assert c_sc_bad["model_violation_examples"][0]["req_id"] == "r0"
    c_tso_bad = _mm("tso", bad_reqs)
    assert c_tso_bad["model_violations"] == 0 and c_tso_bad["store_buffer_bypasses"] >= 1
    c_rcpc_bad = _mm("rcpc", bad_reqs)
    assert c_rcpc_bad["model_violations"] == 0 and c_rcpc_bad["rcpc_reorder_events"] >= 1
    # acquire load observing a future remote write is an RCpc violation; relaxed load is not
    acq_reqs = [MemRequest(req_id="r0", bytes=64, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                           memory_order="acquire", metadata={"address": 0x3000, "observed_after": ["w1"]}),
                MemRequest(req_id="w1", bytes=64, target="hbm", kind="write", source_gpu=1, source_die="gpu1-xcd0",
                           ready_us=1.0, metadata={"address": 0x3000})]
    c_rcpc_acq = _mm("rcpc", acq_reqs)
    assert c_rcpc_acq["model_violations"] == 1 and c_rcpc_acq["memory_model_pass"] is False
    # default remains model-free / backward compatible
    c_def = simulate_memio(t8, mem_stream=MemRequestStream(requests=tso_reqs, metadata={"coherence_protocol": "mesi"}),
                           fidelity="flow")["metadata"]["coherence"]
    assert c_def["memory_model"] == "none" and c_def["model_order_penalty_us"] == 0.0
    IoPerfReport.from_dict(simulate_memio(
        t8, mem_stream=MemRequestStream(requests=bad_reqs, metadata={"coherence_protocol": "mesi", "memory_model": "sc"}),
        fidelity="flow"), strict=True)

    # ---- #3 multi-objective autotune + cache + energy calibration ----
    e64 = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8)
    l2_engine_mod._AUTOTUNE_CACHE.clear()
    r_lat = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune", objective="latency")
    at_lat = r_lat["metadata"]["autotune"]
    assert at_lat["objective"] == "latency" and at_lat["selected"] in ("hierarchical", "rhd", "ring")
    assert at_lat["cache_hit"] is False and at_lat["autotune_fidelity"] == "flow"
    for c in at_lat["candidates"]:
        assert c["energy_uj"] > 0.0 and c["throughput_gbps"] > 0.0
        assert c["latency_p99_us"] >= c["latency_p50_us"] >= 0.0
    assert set(at_lat["pareto_frontier"]) <= {c["algo"] for c in at_lat["candidates"]}
    assert "hierarchical" in at_lat["pareto_frontier"]
    r_lat2 = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune", objective="latency")
    assert r_lat2["metadata"]["autotune"]["cache_hit"] is True
    assert r_lat2["metadata"]["autotune"]["selected"] == at_lat["selected"]
    assert abs(r_lat2["total_us"] - r_lat["total_us"]) < 1e-9
    r_energy = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune", objective="energy")
    at_en = r_energy["metadata"]["autotune"]
    assert at_en["cache_hit"] is False
    assert at_en["selected"] == min(at_en["candidates"], key=lambda c: c["energy_uj"])["algo"]
    r_tail = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune", objective="tail")
    at_tail = r_tail["metadata"]["autotune"]
    assert at_tail["objective"] == "tail"
    assert at_tail["selected"] == min(at_tail["candidates"], key=lambda c: c["latency_p99_us"])["algo"]
    r_bal = e64.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune", objective="balanced",
                         weights={"latency": 0.4, "tail": 0.2, "energy": 0.3, "throughput": 0.1})
    at_bal = r_bal["metadata"]["autotune"]
    assert at_bal["objective"] == "balanced" and at_bal["weights"]["energy"] == 0.3
    assert at_bal["selected"] in {c["algo"] for c in at_bal["candidates"]}
    # persistent autotune cache round-trip
    with tempfile.TemporaryDirectory() as td:
        cache_path = os.path.join(td, "autotune_cache.json")
        l2_engine_mod._AUTOTUNE_CACHE.clear()
        e8 = L2IoEngine(arch="mi355x", gpus=8, gpus_per_node=8)
        a1 = e8.evaluate("allreduce", 4 * 1024 * 1024, algo="autotune", autotune_cache_path=cache_path)
        assert a1["metadata"]["autotune"]["cache_hit"] is False and os.path.isfile(cache_path)
        l2_engine_mod._AUTOTUNE_CACHE.clear()
        a2 = e8.evaluate("allreduce", 4 * 1024 * 1024, algo="autotune", autotune_cache_path=cache_path)
        assert a2["metadata"]["autotune"]["cache_hit"] is True
        assert a2["metadata"]["autotune"]["selected"] == a1["metadata"]["autotune"]["selected"]
        with open(cache_path, "r", encoding="utf-8") as f:
            disk = json.load(f)
        assert isinstance(disk, dict) and len(disk) >= 1
    # flow pre-screen + packet/DCQCN re-evaluation of top-k candidates
    e16 = L2IoEngine(arch="mi355x", gpus=16, nodes=2, gpus_per_node=8)
    r_short = e16.evaluate("allreduce", 256 * 1024, algo="autotune",
                           autotune_fidelity="shortlist_packet", autotune_topk=2, use_autotune_cache=False)
    at_s = r_short["metadata"]["autotune"]
    assert at_s["autotune_fidelity"] == "shortlist_packet"
    shortlisted = [c for c in at_s["candidates"] if c["shortlisted"]]
    assert 1 <= len(shortlisted) <= 2
    assert all(c["fidelity"] == "packet" for c in shortlisted)
    assert any(c["fidelity"] == "flow" and not c["shortlisted"] for c in at_s["candidates"])
    assert at_s["selected"] in {c["algo"] for c in shortlisted}
    assert r_short["fidelity"] == "flow"  # final run re-evaluated at requested fidelity

    # Energy model calibration + validation
    base_cal_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                                 "modules", "microarch", "config", "calibration_io.json")
    with open(base_cal_path, "r", encoding="utf-8") as f:
        base_cal = json.load(f)
    meas = {"energy.pj_per_byte.rdma": 3.5}
    cal_en = apply_measurements(base_cal, meas, "mi355x", host="unit-fabric", measured_at="2026-12-16T01:00:00Z",
                                commands=["energy-microbench"])
    assert cal_en["provenance"]["energy"]["status"] == "microbenchmark"
    assert cal_en["defaults"]["energy"]["pj_per_byte"]["rdma"] == 3.5
    try:
        apply_measurements(base_cal, {"energy.pj_per_byte.not_a_link": 1.0}, "mi355x")
        raise AssertionError("invalid measurement must be rejected")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as td:
        cal_path = os.path.join(td, "cal_en.json")
        with open(cal_path, "w", encoding="utf-8") as f:
            json.dump(cal_en, f)
        e_cal = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8, io_cal_path=cal_path)
        r_auto_cal = e_cal.evaluate("allreduce", 16 * 1024 * 1024, algo="autotune", objective="energy",
                                    use_autotune_cache=False)
        en_rows = {c["algo"]: c["energy_uj"] for c in r_auto_cal["metadata"]["autotune"]["candidates"]}
        en_default = {c["algo"]: c["energy_uj"] for c in at_en["candidates"]}
        assert en_rows["hierarchical"] != en_default["hierarchical"]
        reg = axis2_axis7_io_regression(cal_path)
        assert reg["axis7_io"]["hierarchical_allreduce_16mb_us"] > 0.0

    # ---- #4 DCQCN QCN state machine + PFC priority/deadlock + switch shared buffer ----
    t16 = build_system_topology("mi355x", gpus=16, nodes=2, gpus_per_node=8)
    t16.metadata["io_calibration"] = copy.deepcopy(t16.metadata["io_calibration"])
    t16.metadata["io_calibration"]["dcqcn"].update({
        "pfc_headroom_bytes": 65536, "shared_buffer_pool_bytes": 120000,
        "pfc_quantum_us": 0.3, "pfc_watchdog_us": 1.0,
    })
    incast16 = [FabricMessage(msg_id=f"a{g}", src_gpu=g, dst_gpu=8, size_bytes=1024 * 1024,
                              protocol="rdma", metadata={"pfc_priority": g % 2}) for g in range(0, 8)]
    incast16 += [FabricMessage(msg_id=f"b{g}", src_gpu=g, dst_gpu=0, size_bytes=1024 * 1024,
                               protocol="rdma", metadata={"pfc_priority": g % 2}) for g in range(8, 16)]
    stream16 = FabricMessageStream(messages=incast16)
    r_q = simulate_memio(t16, fabric_stream=stream16, fidelity="packet", ecn_delay_us=0.001,
                         pfc_delay_us=0.002, dcqcn=True, backend="python")
    dq = r_q["metadata"]["dcqcn"]
    assert dq["qcn_state_machine"] is True and dq["fast_recovery_bytes"] == 65536
    assert dq["fast_recovery_transitions"] > 0 and dq["fast_recovery_exits"] > 0
    assert dq["active_increase_steps"] > 0 and dq["hyper_increase_entries"] > 0
    assert dq["pfc_priority_aware"] is True and dq["pfc_priorities_seen"] == [0, 1]
    assert set(dq["pfc_pause_frames_by_priority"].keys()) == {"0", "1"}
    assert sum(dq["pfc_pause_frames_by_priority"].values()) == dq["pfc_pause_frames"]
    assert dq["pfc_xoff_frames"] > 0 and dq["pfc_xon_frames"] > 0
    assert dq["switch_count"] >= 1 and dq["switch_buffer_peak_bytes"] > 0
    assert dq["switch_buffer_headroom_hits"] > 0 and dq["switch_buffer_pool_hits"] > 0
    assert dq["pfc_deadlock_events"] > 0 and dq["pfc_deadlock_cycles"] > 0.0
    # priority-unaware mode collapses all PFC frames onto priority 0
    t16_u = build_system_topology("mi355x", gpus=16, nodes=2, gpus_per_node=8)
    t16_u.metadata["io_calibration"] = copy.deepcopy(t16_u.metadata["io_calibration"])
    t16_u.metadata["io_calibration"]["dcqcn"].update({
        "pfc_headroom_bytes": 65536, "shared_buffer_pool_bytes": 120000,
        "pfc_quantum_us": 0.3, "pfc_watchdog_us": 1.0, "pfc_priority_aware": 0,
    })
    dq_u = simulate_memio(t16_u, fabric_stream=stream16, fidelity="packet", ecn_delay_us=0.001,
                          pfc_delay_us=0.002, dcqcn=True, backend="python")["metadata"]["dcqcn"]
    assert dq_u["pfc_priority_aware"] is False
    assert set(dq_u["pfc_pause_frames_by_priority"].keys()) == {"0"}
    assert dq_u["pfc_pause_frames"] == dq_u["pfc_pause_frames_by_priority"]["0"]
    # QCN state machine disabled: no fast-recovery / hyper-increase transitions
    t16_q = build_system_topology("mi355x", gpus=16, nodes=2, gpus_per_node=8)
    t16_q.metadata["io_calibration"] = copy.deepcopy(t16_q.metadata["io_calibration"])
    t16_q.metadata["io_calibration"]["dcqcn"].update({
        "pfc_headroom_bytes": 65536, "shared_buffer_pool_bytes": 120000,
        "pfc_quantum_us": 0.3, "pfc_watchdog_us": 1.0, "qcn_state_machine": 0,
    })
    dq_off = simulate_memio(t16_q, fabric_stream=stream16, fidelity="packet", ecn_delay_us=0.001,
                            pfc_delay_us=0.002, dcqcn=True, backend="python")["metadata"]["dcqcn"]
    assert dq_off["qcn_state_machine"] is False
    assert dq_off["fast_recovery_transitions"] == 0 and dq_off["hyper_increase_entries"] == 0
    # C++ parity for QCN / PFC priority / deadlock / switch buffer
    if cpp_bin:
        cp_q = simulate_memio(t16, fabric_stream=stream16, fidelity="packet", ecn_delay_us=0.001,
                              pfc_delay_us=0.002, dcqcn=True, backend="cpp", cpp_bin=cpp_bin)
        dcp = cp_q["metadata"]["dcqcn"]
        assert cp_q["metadata"]["engine"] == "cpp"
        assert abs(cp_q["metadata"]["io_makespan_us"] - r_q["metadata"]["io_makespan_us"]) < 1e-4
        for k in ("pfc_pause_frames", "pfc_watchdog_hits", "fast_recovery_transitions",
                  "fast_recovery_exits", "active_increase_steps", "hyper_increase_entries",
                  "hyper_increase_steps", "pfc_xoff_frames", "pfc_xon_frames",
                  "pfc_deadlock_events", "pfc_deadlock_watchdog_breaks", "switch_count",
                  "switch_buffer_peak_bytes", "switch_buffer_headroom_hits", "switch_buffer_pool_hits",
                  "pfc_priorities_seen", "pfc_pause_frames_by_priority"):
            assert dcp.get(k) == dq.get(k), (k, dcp.get(k), dq.get(k))
        assert abs(float(dcp.get("pfc_deadlock_cycles", 0.0)) - float(dq.get("pfc_deadlock_cycles", 0.0))) < 1e-4
        assert abs(float(dcp.get("avg_rate_drop_pct", 0.0)) - float(dq.get("avg_rate_drop_pct", 0.0))) < 1e-2
        lcp = {x["link_id"]: (x["tx_bytes"], x["ecn_marks"], x["credit_stalls"], x.get("pfc_pause_frames"))
               for x in cp_q["link_metrics"]}
        lpy = {x["link_id"]: (x["tx_bytes"], x["ecn_marks"], x["credit_stalls"], x.get("pfc_pause_frames"))
               for x in r_q["link_metrics"]}
        assert lcp == lpy

    print("PASS [io_followup_round3]: cycle-clock scoreboard co-sim (+wait_flows/C++ parity) + packet/credit fixed-point "
          "feedback + shared-clock FabricFeedback kernel test; directory HW queue/backpressure + multi-level probe "
          "filter + SC/TSO/RCpc checks; multi-objective autotune (latency/tail/energy/balanced, Pareto, shortlist_packet, "
          "persistent cache) + energy microbenchmark calibration; QCN state machine + PFC priority/deadlock/switch "
          "shared buffer with C++ parity")


def test_operator_supply_chain_atom_tilelang_rocm_libs():
    """Operator catalog: SGLang-ATOM plugin dispatch, TileLang gap-fill, hipBLASLt/FlashAttention/Triton fallback."""
    from modules.kernel_isa import (
        CalibratedAnalyticCache,
        evaluate_extended_operator_suite,
        estimate_operator_work,
        list_atom_plugins,
        list_available_operators,
        list_backends,
        register_atom_plugin,
        clear_custom_atom_plugins,
        resolve_operator_backend,
    )

    # 1) Catalog surface: ATOM plugins + TileLang + ROCm base libraries + new operator roles
    backend_ids = {b["backend"] for b in list_backends()}
    assert {"aiter", "mori", "rccl", "hip", "tilelang", "hipblaslt", "flash_attn_rocm", "triton_amd"}.issubset(backend_ids)
    atom_plugin_names = {p["name"] for p in list_atom_plugins()}
    assert {"aiter", "mori", "rccl", "hip_dispatch", "triton_dispatch"}.issubset(atom_plugin_names)
    roles = {op["role"] for op in list_available_operators()}
    assert {
        "gemm_fp8", "gemm_bf16", "fmha_prefill", "paged_attn", "mla_decode", "fmoe_fp8",
        "activation", "glue_rmsnorm", "glue_layernorm", "glue_rope_kv", "kv_cache",
        "quant_fp8", "dequant", "dsa_indexer", "sampling", "glue_moe_align", "embedding",
        "allreduce", "alltoall",
    }.issubset(roles)

    # 2) ATOM dispatch: integrated AITER path wins; metadata marks via_atom/provider=atom
    r_gemm = resolve_operator_backend("gemm_fp8", arch="mi300x", precision="fp8", profile={"use_atom": True})
    assert r_gemm["supported"] and r_gemm["backend"] == "aiter"
    assert r_gemm["provider"] == "atom" and r_gemm["via_atom"] is True and r_gemm["plugin"] == "aiter"

    # 3) AITER lacks BF16 FMoE variant on gfx950 -> ATOM/custom TileLang gap-fill
    r_bf16_moe = resolve_operator_backend("fmoe_bf16", arch="mi355x", precision="bf16", profile={"use_atom": True})
    assert r_bf16_moe["supported"] and r_bf16_moe["backend"] in ("tilelang", "triton_amd")
    assert "aiter" not in r_bf16_moe["fallback_chain"]

    # 4) TileLang custom kernels fill activation gap and can be profiled-preferred for BF16 FA
    r_act = resolve_operator_backend("activation", arch="mi300x", precision="bf16", profile={"use_atom": True})
    assert r_act["backend"] == "tilelang" and "tilelang_activation_amd" in r_act["kernel_name"]
    r_fa_tl = resolve_operator_backend(
        "fmha_prefill", arch="mi300x", precision="bf16",
        profile={"use_atom": True, "prefer_tilelang_roles": ["fmha_prefill"]},
    )
    assert r_fa_tl["backend"] == "tilelang" and r_fa_tl["selected_by"] == "profile_preference"
    # Disabling TileLang falls back to ROCm libraries / ATOM dispatch
    r_act_hip = resolve_operator_backend(
        "activation", arch="mi300x", precision="bf16",
        profile={"use_atom": True, "use_tilelang": False},
    )
    assert r_act_hip["backend"] in ("hip", "triton_amd", "pytorch")

    # 5) Underlying library fallback: disable custom/ATOM paths -> hipBLASLt / FlashAttention-ROCm
    r_blas = resolve_operator_backend(
        "gemm_fp8", arch="mi300x", precision="fp8",
        profile={"use_atom": False, "use_tilelang": False, "disabled_backends": ["aiter", "mori", "triton_amd"]},
    )
    assert r_blas["supported"] and r_blas["backend"] == "hipblaslt"
    r_fa = resolve_operator_backend(
        "fmha_prefill", arch="mi300x", precision="bf16",
        profile={"use_atom": False, "use_tilelang": False, "disabled_backends": ["aiter", "triton_amd"]},
    )
    assert r_fa["supported"] and r_fa["backend"] == "flash_attn_rocm"

    # 6) Runtime-extensible ATOM plugin registry takes priority inside ATOM dispatch
    register_atom_plugin(
        "custom_hip_gemm_v2", "hip", roles=["gemm_fp8"], arches=["gfx942"],
        precisions=["fp8"], kernel="atom_custom_hip_gemm_v2", priority=200,
    )
    try:
        r_custom = resolve_operator_backend("gemm_fp8", arch="mi300x", precision="fp8", profile={"use_atom": True})
        assert r_custom["backend"] == "hip" and r_custom["kernel_name"] == "atom_custom_hip_gemm_v2"
        assert r_custom["via_atom"] is True
    finally:
        clear_custom_atom_plugins()

    # 7) Extended operator workload + fast-mode backend-aware latency
    w = estimate_operator_work("activation", {"M": 512, "H": 7168, "kind": "swiglu", "precision": "bf16"})
    assert w["hbm_bytes"] > 0 and w["valu_ops"] > 0 and w["sfu_ops"] > 0
    fast = CalibratedAnalyticCache()
    t_tl = fast.run_operator("mi300x-hf", "activation", params={"M": 64, "H": 1024, "kind": "swiglu", "precision": "bf16"}, backend="tilelang")["us"]
    t_pt = fast.run_operator("mi300x-hf", "activation", params={"M": 64, "H": 1024, "kind": "swiglu", "precision": "bf16"}, backend="pytorch")["us"]
    assert 0.0 < t_tl <= t_pt

    # 8) Extended suite emits positive latencies + backend metadata for all new op types
    rep = evaluate_extended_operator_suite(gpu_key="mi300x", mode="fast")
    assert len(rep.records) == 9
    op_types = {r["op_type"] for r in rep.records}
    assert {"activation", "norm", "rope", "kv_cache", "quant", "dsa_indexer", "sampling", "moe_align", "embedding"}.issubset(op_types)
    assert all(r["latency_us"] > 0.0 for r in rep.records)
    assert all(r["metadata"].get("selected_backend") for r in rep.records)

    # 8b) Regression: suite="full" combines default (7) + extended (9) = 16 ops
    rep_full = evaluate_operator_suite(gpu_key="mi300x", mode="fast", suite="full")
    assert len(rep_full.records) == 16

    # 8c) Regression: atom_hip alias -> hip (not clobbered to atom), disabled_custom_ops "-rms_norm",
    # disabled_backends alias normalization ("triton" -> triton_amd) & "atom" leaving standalone hip intact,
    # custom ATOM plugin explicit match + attempts recording, kv_cache swap 2x read bytes
    r_atom_hip = resolve_operator_backend("activation", arch="mi300x", precision="bf16", backend="atom_hip")
    assert r_atom_hip["supported"] and r_atom_hip["backend"] == "hip" and r_atom_hip["selected_by"] == "explicit"

    r_dis_norm = resolve_operator_backend(
        "glue_rmsnorm", arch="mi300x", precision="bf16",
        profile={"use_atom": True, "use_tilelang": True, "disabled_custom_ops": ["-rms_norm"]},
    )
    assert r_dis_norm["supported"] and r_dis_norm["backend"] not in ("aiter", "hip", "tilelang", "mori")

    r_dis_triton = resolve_operator_backend(
        "activation", arch="mi300x", precision="bf16",
        profile={"use_atom": False, "use_tilelang": False, "disabled_backends": ["triton", "hip"]},
    )
    assert r_dis_triton["supported"] and r_dis_triton["backend"] == "pytorch"

    r_dis_atom = resolve_operator_backend(
        "activation", arch="mi300x", precision="bf16",
        profile={"use_atom": False, "use_tilelang": False, "disabled_backends": ["atom"]},
    )
    assert r_dis_atom["supported"] and r_dis_atom["backend"] == "hip"

    register_atom_plugin(
        "custom_hip_gemm_v2", "hip", roles=["gemm_fp8"], arches=["gfx942"],
        precisions=["fp8"], kernel="atom_custom_hip_gemm_v2", priority=200,
    )
    try:
        r_exp = resolve_operator_backend("gemm_fp8", arch="mi300x", precision="fp8", backend="atom:custom_hip_gemm_v2")
        assert r_exp["supported"] and r_exp["kernel_name"] == "atom_custom_hip_gemm_v2"
        assert r_exp["selected_by"] == "explicit"
        assert any(a.get("kernel") == "atom_custom_hip_gemm_v2" for a in r_exp["attempts"])
    finally:
        clear_custom_atom_plugins()

    w_kv_read = estimate_operator_work("kv_cache", {"seqs": 4, "kv_len": 1024, "kv_heads": 8, "head_dim": 128, "kv_bpe": 2.0, "mode": "read"})
    w_kv_swap = estimate_operator_work("kv_cache", {"seqs": 4, "kv_len": 1024, "kv_heads": 8, "head_dim": 128, "kv_bpe": 2.0, "mode": "swap"})
    assert abs(w_kv_swap["hbm_bytes"] - 2.0 * w_kv_read["hbm_bytes"]) < 1e-6

    # 8d) Regression: _eval_topk honors backend traits
    t_tk_aiter = fast.run_real_co("mi300x-hf", "gfx942_topk_per_row_decode_asm_top_k_per_row_decode.co", 32, 4, 1,
                                  op_meta={"op_type": "topk", "M": 512, "n_routed": 256, "topk": 8, "backend": "aiter"})["us"]
    t_tk_pt = fast.run_real_co("mi300x-hf", "gfx942_topk_per_row_decode_asm_top_k_per_row_decode.co", 32, 4, 1,
                               op_meta={"op_type": "topk", "M": 512, "n_routed": 256, "topk": 8, "backend": "pytorch"})["us"]
    assert t_tk_pt > t_tk_aiter

    # 9) Cycle mode synthesizes L1 .htr trace for new catalog operator & scales non-AITER real_co backend
    cyc = KernelSimCache(fidelity="fast", threads=2, workers=1)
    rc = cyc.run_operator(
        "mi300x-hf", "norm",
        params={"M": 16, "H": 1024, "kind": "rmsnorm", "precision": "bf16"},
        backend="tilelang", cus=32,
    )
    assert rc["us"] > 0.0 and rc["cycles"] > 0
    import json
    from modules.kernel_isa import get_gpu_config
    g300 = get_gpu_config("mi300x")
    rc_aiter = cyc.run_real_co("mi300x-hf", g300["gemm_fp8"], 8, 4, 2, scale_ctas_cap=304,
                               op_meta={"op_type": "gemm", "M": 128, "N": 1024, "K": 256, "backend": "aiter"})
    rc_pt = cyc.run_real_co("mi300x-hf", g300["gemm_fp8"], 8, 4, 2, scale_ctas_cap=304,
                            op_meta={"op_type": "gemm", "M": 128, "N": 1024, "K": 256, "backend": "pytorch"})
    assert rc_pt["us"] > rc_aiter["us"] and rc_pt["cycles"] > rc_aiter["cycles"]

    # 10) Custom HW JSON regression (fast_oracle + layer_probe)
    from modules.kernel_isa.src.layer_probe import _resolve_gpu_hw_metrics
    g355 = get_gpu_config("mi355x")
    hw_native = _resolve_gpu_hw_metrics("mi355x", g355, {}, "fp8")
    assert hw_native["hbm_peak_gbs"] >= 7999.0 and hw_native["fp8_tflops"] >= 5000.0 and hw_native["tdp_watts"] == 1400.0
    hw_custom = _resolve_gpu_hw_metrics("mi355x", g355, {"gpu": {"cus": 512, "clock_ghz": 2.5, "hbm_peak_gbps": 10000.0, "waves_per_cu": 40, "tdp_watts": 1600.0}}, "fp8")
    assert hw_custom["cus"] == 512.0 and hw_custom["hbm_peak_gbs"] == 10000.0 and hw_custom["max_waves_cu"] == 40.0

    with tempfile.TemporaryDirectory() as td:
        chw_path = os.path.join(td, "custom_hw.json")
        with open(chw_path, "w", encoding="utf-8") as f:
            json.dump({"schema": "heterosim_custom_hw_v1", "gpu": {"cus": 512, "hbm_stream_eff": 0.50, "hbm_gb": 512.0}}, f)
        old_env = os.environ.get("HSIM_CUSTOM_HW_JSON")
        os.environ["HSIM_CUSTOM_HW_JSON"] = chw_path
        try:
            f_custom = CalibratedAnalyticCache()
            hw355 = f_custom._hw("mi355x-hf")
            assert hw355["cus"] == 512
            assert f_custom._effective_cap(hw355, 256) == 512
            assert hw355["hbm_scatter_eff"] <= hw355["hbm_stream_eff"]
        finally:
            if old_env is None:
                os.environ.pop("HSIM_CUSTOM_HW_JSON", None)
            else:
                os.environ["HSIM_CUSTOM_HW_JSON"] = old_env
    print(
        f"PASS [operator_supply_chain]: backends={sorted(backend_ids)}, roles={len(roles)}, "
        f"act_tilelang={t_tl:.2f}us < pytorch={t_pt:.2f}us, cycle_norm={rc['us']:.2f}us/{rc['cycles']}cyc"
    )


def test_multi_kernel_selection_stub_guard_and_mla_unroll():
    from modules.kernel_isa.src.isa_extractor import _select_target_kernel, is_stub_co_metadata

    # 0-VGPR stub detection must NOT false-positive on PK14__hip_bfloat16 parameter types
    assert is_stub_co_metadata([{"kernel_name": "empty_gfx950_stub", "vgprs": 0}]) is True
    assert is_stub_co_metadata([{"kernel_name": "_ZN5aiter10flush_cacheEv", "vgprs": 16}]) is True
    assert is_stub_co_metadata([
        {"kernel_name": "_ZN5aiter9mxfp4_moe17quant_kernel_implILi256EEEviPK14__hip_bfloat16Ph", "vgprs": 8}
    ]) is False

    # Multi-kernel MORI combine must prefer bf16_p2p over giant 486KB fp8_blockwise
    entries = [
        {"kernel_name": "EpCombineIntraNodeKernel_bf16_p2p", "vgprs": 129, "lds_bytes": 0},
        {"kernel_name": "EpCombineIntraNodeKernel_bf16_nop2p", "vgprs": 129, "lds_bytes": 0},
        {"kernel_name": "EpCombineIntraNodeKernel_bf16_nop2p_fp8_blockwise", "vgprs": 160, "lds_bytes": 0},
    ]
    funcs = [
        ("EpCombineIntraNodeKernel_bf16_p2p", 0, 28784),
        ("EpCombineIntraNodeKernel_bf16_nop2p", 0x7000, 30384),
        ("EpCombineIntraNodeKernel_bf16_nop2p_fp8_blockwise", 0x15b00, 486220),
    ]
    meta, chosen = _select_target_kernel("/tmp/mori_ep_intranode_combine_gfx942_jit.co", entries, funcs)
    assert meta["kernel_name"] == "EpCombineIntraNodeKernel_bf16_p2p"
    assert chosen is not None and chosen[0] == "EpCombineIntraNodeKernel_bf16_p2p"

    # Real-kernel preference over utility symbol when filtered by family name
    meta2, chosen2 = _select_target_kernel(
        "/tmp/librccl_gfx942_fb.co",
        [
            {"kernel_name": "ncclDevKernel_AllGather_RING_SIMPLE", "vgprs": 64, "lds_bytes": 0},
            {"kernel_name": "flush_icache_AllGather", "vgprs": 0, "lds_bytes": 0},
        ],
        [
            ("ncclDevKernel_AllGather_RING_SIMPLE", 0, 4096),
            ("flush_icache_AllGather", 0x2000, 8192),
        ],
        kernel_filter="AllGather",
    )
    assert meta2["kernel_name"] == "ncclDevKernel_AllGather_RING_SIMPLE"
    assert chosen2 is not None and chosen2[0] == "ncclDevKernel_AllGather_RING_SIMPLE"

    # MLA Decode FLOP-conservation unroll correction (only when catalog .co exists)
    cat_co = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs", "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co",
    )
    mla_co = "mla_a8w8_qh16_qseqlen2_gqaratio16.co"
    if os.path.isfile(os.path.join(cat_co, mla_co)):
        c = KernelSimCache()
        c.co_dir = cat_co
        eff = c._resolve_effective_loop_iters(
            mla_co, 4, 136, op_meta={"op_type": "mla_decode", "kv_len": 8704, "kv_lora": 512, "qk_rope": 64}
        )
        assert 60.0 <= eff <= 76.0, f"Expected ~68 effective MLA loop iters, got {eff}"


if __name__ == "__main__":
    test_fast_mode_all_operators()
    test_cycle_mode_real_co_and_compare()
    test_review_regression_fixes()
    test_first_principles_hardware_physics()
    test_cycle_vs_fast_parity_and_multinode_rdma()
    test_dynamic_resource_planner_and_parallel_bit_exactness()
    test_review_contracts_calibration_and_resource_planner_fixes()
    test_p0_p3_die_system_io_and_network()
    test_io_followup_coherence_dcqcn_collectives_calibration_and_cpp()
    test_io_followup_round2_coherence_cosim_autotune_dcqcn_calibration()
    test_io_followup_round3_cycle_scoreboard_coherence_queue_model_autotune_dcqcn_pfc()
    test_operator_supply_chain_atom_tilelang_rocm_libs()
    test_multi_kernel_selection_stub_guard_and_mla_unroll()
    print("ALL kernel_isa standalone tests PASSED")
