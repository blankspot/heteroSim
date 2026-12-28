#!/usr/bin/env python3
"""Standalone tests for Layer 4 (serving): cycle DES, fast steady-state, MTP, QuickReduce, and analyzer."""
from __future__ import annotations

import copy
import os
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import ServingMetricsReport, WorkloadSpec
from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle
from modules.serving import analyze_serving_report, compare_serving_modes, run_serving_simulation


def test_cycle_and_fast_serving_consistency():
    bundle = build_framework_bundle(
        mode="fast",
        profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="ep8",
    )
    oracle = create_operator_oracle(mode="fast")
    wl = WorkloadSpec(concurrencies=[9, 17, 28], isl=8192, osl=1024, num_requests=0)

    rep_cycle = run_serving_simulation(bundle, wl, oracle, mode="cycle")
    rep_fast = run_serving_simulation(bundle, wl, oracle, mode="fast")

    # Both modes must show monotonic interactivity drop and throughput increase as concurrency grows
    for name, rep in (("cycle", rep_cycle), ("fast", rep_fast)):
        inters = [r["interactivity"] for r in rep.results]
        tputs = [r["tot_tok_s_gpu"] for r in rep.results]
        assert inters[0] > inters[1] > inters[2], f"{name} interactivity not monotonic: {inters}"
        assert tputs[0] < tputs[1] < tputs[2], f"{name} throughput not monotonic: {tputs}"

    comp = compare_serving_modes(rep_cycle, rep_fast)
    analysis = analyze_serving_report(rep_cycle)
    assert analysis["points"] == 3
    assert comp["inter_mape_pct"] < 10.0, f"cycle vs fast interactivity MAPE too high: {comp['inter_mape_pct']}%"
    assert comp["tot_mape_pct"] < 15.0, f"cycle vs fast total-tok/s MAPE too high: {comp['tot_mape_pct']}%"

    # Verify dual-mode return schema parity (modules/serving/docs/README.md Checklist #2)
    cyc_keys = set(rep_cycle.results[0].keys())
    fast_keys = set(rep_fast.results[0].keys())
    assert cyc_keys == fast_keys, f"Dual-mode metric schema drift: cycle-only={cyc_keys - fast_keys}, fast-only={fast_keys - cyc_keys}"

    # Verify DSA Indexer bytes/tok matches per-layer HBM budget in adapter.py
    from modules.framework_graph.src.adapter import compute_model_hbm_budget, load_model_spec
    from modules.serving.src.pd_disagg import compute_kv_transfer_bytes
    glm = load_model_spec("glm-5.3-fp8")
    hb_glm = compute_model_hbm_budget(glm, "mi300x", parallel="ep8", kv_scale_overhead_ratio=0.0)
    assert compute_kv_transfer_bytes(glm, 1) == hb_glm["kv_bytes_per_tok_per_gpu"], (
        f"DSA KV transfer mismatch: {compute_kv_transfer_bytes(glm, 1)} vs {hb_glm['kv_bytes_per_tok_per_gpu']}"
    )

    # Verify WorkloadSpec(warmup_reqs=None) auto-warmup & workload_dist='gamma'
    wl_gamma = WorkloadSpec(concurrencies=[4], isl=1024, osl=64, num_requests=16, warmup_reqs=None, workload_dist="gamma")
    rep_gamma = run_serving_simulation(bundle, wl_gamma, oracle, mode="cycle")
    assert rep_gamma.results[0]["interactivity"] > 0.0 and rep_gamma.results[0]["measured_reqs"] < 16

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "serving.json")
        rep_cycle.to_json(p)
        loaded = ServingMetricsReport.from_json(p)
        assert loaded.mode == "cycle" and len(loaded.results) == 3

    print(
        f"PASS [cycle_vs_fast]: inter_MAPE={comp['inter_mape_pct']}%, "
        f"tot_MAPE={comp['tot_mape_pct']}%, fast_speedup={comp['fast_speedup_x']}x"
    )


def test_mtp_and_quickreduce_in_both_modes():
    oracle = create_operator_oracle(mode="fast")
    bundle = build_framework_bundle(
        mode="fast",
        profile="sglang_mi300x_dsv3_mtp_v050",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="tp8",
    )
    for mode in ("cycle", "fast"):
        r0 = run_serving_simulation(
            bundle, WorkloadSpec(concurrencies=[8], isl=2048, osl=256, num_requests=16, mtp_k=0), oracle, mode=mode
        )
        r2 = run_serving_simulation(
            bundle, WorkloadSpec(concurrencies=[8], isl=2048, osl=256, num_requests=16, mtp_k=2, mtp_alpha=0.80), oracle, mode=mode
        )
        speedup = r2.results[0]["tot_tok_s_gpu"] / r0.results[0]["tot_tok_s_gpu"]
        assert speedup > 1.15, f"MTP speedup too low in {mode} mode: {speedup:.2f}x"
        print(f"PASS [mtp_{mode}]: speedup={speedup:.2f}x")

    # QuickReduce INT3 > INT4 > NONE on 2x MI355X TP=2
    qr_base = build_framework_bundle(
        mode="fast",
        profile="vllm_mi355x_quickreduce_v0202",
        model="qwen3-235b-a22b",
        gpu="mi355x",
        parallel="tp2",
    )
    for mode in ("cycle", "fast"):
        tputs = {}
        for q in ("none", "int4", "int3"):
            b = copy.deepcopy(qr_base)
            b.framework_profile["quick_reduce_quant"] = q
            rep = run_serving_simulation(
                b, WorkloadSpec(concurrencies=[32], isl=4096, osl=32, num_requests=32), oracle, mode=mode
            )
            tputs[q] = rep.results[0]["out_tok_s_gpu"]
        assert tputs["int3"] > tputs["int4"] > tputs["none"], f"QR order broken in {mode}: {tputs}"
        print(f"PASS [quickreduce_{mode}]: none={tputs['none']:.2f} < int4={tputs['int4']:.2f} < int3={tputs['int3']:.2f}")




def test_production_serving_mechanisms():
    from modules.serving.src.kv_cache import KVCachePool, Request

    # 1. Refcounted RadixCache / Paged APC shared prefix deduplication & LRU eviction
    pool = KVCachePool(max_tokens=1024, block_size=16, high_watermark=1.0, enable_prefix_sharing=True)
    r1 = Request(req_id=0, arrival_ms=0.0, isl=512, osl=64, prefix_hit_tokens=384, prefilled_tokens=384, prefix_group=0)
    r2 = Request(req_id=1, arrival_ms=1.0, isl=512, osl=64, prefix_hit_tokens=384, prefilled_tokens=384, prefix_group=0)
    assert pool.ensure_request_blocks(r1, 512)
    used_after_r1 = pool.used_blocks
    assert pool.ensure_request_blocks(r2, 512)
    # r2 reuses r1's 24 shared prefix blocks and only allocates 8 private blocks!
    assert pool.used_blocks == used_after_r1 + 8, f"Expected shared prefix dedup (+8 blocks), got {pool.used_blocks - used_after_r1}"
    pool.release_request(r1)
    pool.release_request(r2)
    assert pool.shared_blocks == 24 and pool.used_blocks == 24, "Unreferenced shared prefix should remain cached"
    # Allocate a large non-sharing request -> must evict cached unreferenced prefix blocks via LRU
    r3 = Request(req_id=2, arrival_ms=2.0, isl=960, osl=32, prefix_hit_tokens=0, prefilled_tokens=0, prefix_group=1)
    assert pool.ensure_request_blocks(r3, 960) and pool.evictions == 1

    # 2. Per-rank HIP Graph bucketing on DP8+EP8 high concurrency (conc=160 -> 20 seqs/rank <= 256!)
    oracle = create_operator_oracle(mode="fast")
    bundle_sg = build_framework_bundle(
        mode="fast",
        profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="ep8",
    )
    rep_hi = run_serving_simulation(
        bundle_sg,
        WorkloadSpec(concurrencies=[160], isl=2048, osl=128, num_requests=160, mtp_k=1, warmup_reqs=0),
        oracle,
        mode="cycle",
    )
    assert rep_hi.results[0]["graph_hit_pct"] > 50.0, f"DP8 conc=160 (20/rank) should stay in HIP Graph, got {rep_hi.results[0]['graph_hit_pct']}%"
    assert rep_hi.hbm_budget["draft_weights_per_gpu_gb"] == bundle_sg.hbm_budget["draft_weights_per_gpu_gb"]

    # 3. Hybrid 3D topology tp8_ep8 + vLLM V1 vs SGLang scheduling & open-loop fixed-point
    bundle_hyb = build_framework_bundle(
        mode="cycle",
        profile="vllm_mi300x_glm53_dp8ep8_v028",
        model="glm-5.3-fp8",
        gpu="mi300x",
        parallel="tp8_ep8",
    )
    rep_hyb_c = run_serving_simulation(
        bundle_hyb, WorkloadSpec(concurrencies=[16], isl=4096, osl=64, num_requests=16, warmup_reqs=0), oracle, mode="cycle"
    )
    rep_hyb_f = run_serving_simulation(
        bundle_hyb, WorkloadSpec(concurrencies=[16], isl=4096, osl=64, num_requests=16, warmup_reqs=0), oracle, mode="fast"
    )
    assert rep_hyb_c.results[0]["tot_tok_s_gpu"] > 0 and rep_hyb_f.results[0]["tot_tok_s_gpu"] > 0

    rep_ol_f = run_serving_simulation(
        bundle_sg,
        WorkloadSpec(workload_mode="open-loop", qps=4.0, concurrencies=[16], isl=4096, osl=256, num_requests=24),
        oracle,
        mode="fast",
    )
    assert rep_ol_f.results[0]["ttft_p99_ms"] >= rep_ol_f.results[0]["ttft_p50_ms"] > 0

    # 4. Recompute preemption preserves generated tokens & records recomputed_tokens (forced small KV pool)
    tight_bundle = copy.deepcopy(bundle_sg)
    tight_bundle.hbm_budget = dict(bundle_sg.hbm_budget)
    tight_bundle.hbm_budget["max_tokens_per_gpu"] = 4300
    tight_bundle.hbm_budget["total_cluster_kv_tokens"] = 4300 * tight_bundle.hbm_budget["dp_ranks"]
    rep_preempt = run_serving_simulation(
        tight_bundle,
        WorkloadSpec(concurrencies=[16], isl=2048, osl=256, num_requests=20, warmup_reqs=0),
        oracle,
        mode="cycle",
    )
    r0 = rep_preempt.results[0]
    assert r0["measured_reqs"] == 20 and r0["out_tok_s_gpu"] > 0 and r0["itl_p99_ms"] >= r0["itl_p50_ms"]
    assert r0["preemptions"] > 0 and r0["recomputed_tokens"] > 0
    print(
        f"PASS [production_serving_mechanisms]: prefix_dedup+LRU, DP8_hi_conc_graph={rep_hi.results[0]['graph_hit_pct']:.1f}%, "
        f"tp8_ep8_hybrid, open_loop_FP, recompute_preempt(n={r0['preemptions']}, recomp_tok={r0['recomputed_tokens']})"
    )


def test_mixed_precision_and_unfused_mla_physics():
    oracle = create_operator_oracle(mode="fast")
    bundle_unfused = build_framework_bundle(
        mode="fast",
        profile="sglang_mi350x_kimi_k25_v059",
        model="kimi-k2.5",
        gpu="mi350x",
        parallel="tp4",
    )
    # Kimi-K2.5 real mixed-precision checkpoint: BF16 attention + INT4 MoE experts
    assert bundle_unfused.model_spec["attn_precision"] == "bf16"
    assert bundle_unfused.model_spec["moe_precision"] == "int4"
    # Unfused decode MLA emits explicit decode-only HBM glue ops in Layer 3 graph
    glue_names = [op["name"] for op in bundle_unfused.execution_graph["moe_layer_ops"] if op.get("op_type") == "glue"]
    assert "mla_unfused_q_concat_hbm" in glue_names and "mla_unfused_out_transpose_hbm" in glue_names

    from modules.framework_graph import build_graph_from_model_spec

    bundle_fused = copy.deepcopy(bundle_unfused)
    bundle_fused.framework_profile["fused_decode_mla"] = True
    topo = bundle_unfused.execution_graph["topology"]
    bundle_fused.execution_graph = build_graph_from_model_spec(
        bundle_fused.model_spec,
        framework=bundle_fused.framework,
        parallel=bundle_fused.parallel,
        tp_size=topo["attn_tp_size"],
        dp_size=topo["dp_size"],
        ep_size=topo["ep_size"],
        gfx_arch="gfx950",
        profile=bundle_fused.framework_profile,
        topology=topo,
    )
    wl = WorkloadSpec(concurrencies=[1], isl=1000, osl=256, num_requests=5)
    r_unfused = run_serving_simulation(bundle_unfused, wl, oracle, mode="fast").results[0]["out_tok_s_gpu"]
    r_fused = run_serving_simulation(bundle_fused, wl, oracle, mode="fast").results[0]["out_tok_s_gpu"]
    assert r_fused > r_unfused > 0.0, f"Expected fused MLA ({r_fused}) > unfused ({r_unfused})"
    print(f"PASS [mixed_prec_unfused_mla]: kimi-k2.5 unfused={r_unfused*4:.1f} < fused={r_fused*4:.1f} tok/s")


def test_zipf_moe_routing_and_eplb():
    from modules.serving.src.moe_routing import compute_moe_routing_stats

    # 1. Zipf alpha > 0 creates strictly higher straggler imbalance than uniform alpha = 0
    s_unif = compute_moe_routing_stats(num_tokens=256, n_routed=256, topk=8, ep_size=64, zipf_alpha=0.0, eplb_enabled=False)
    s_zipf = compute_moe_routing_stats(num_tokens=256, n_routed=256, topk=8, ep_size=64, zipf_alpha=0.50, eplb_enabled=False)
    assert s_unif["static_imbalance"] == 1.0
    assert s_zipf["static_imbalance"] > 2.0, f"Expected strong EP64 Zipf static imbalance without EPLB, got {s_zipf['static_imbalance']:.2f}"
    assert s_zipf["straggler_skew"] > s_unif["straggler_skew"]

    # 2. EPLB with redundant experts monotonically reduces bottleneck straggler load on EP64 & EP128
    s_eplb0 = compute_moe_routing_stats(num_tokens=256, n_routed=256, topk=8, ep_size=64, zipf_alpha=0.50, eplb_enabled=True, eplb_redundant_experts=0)
    s_eplb32 = compute_moe_routing_stats(num_tokens=256, n_routed=256, topk=8, ep_size=64, zipf_alpha=0.50, eplb_enabled=True, eplb_redundant_experts=32)
    s_eplb64 = compute_moe_routing_stats(num_tokens=256, n_routed=256, topk=8, ep_size=64, zipf_alpha=0.50, eplb_enabled=True, eplb_redundant_experts=64)
    assert s_zipf["straggler_skew"] > s_eplb0["straggler_skew"] > s_eplb32["straggler_skew"] >= s_eplb64["straggler_skew"]

    # 3. Finite-sample Multinomial skew naturally decreases as batch size grows (decode -> prefill)
    s_dec = compute_moe_routing_stats(num_tokens=16, n_routed=256, topk=8, ep_size=8, zipf_alpha=0.45, eplb_enabled=False)
    s_pf = compute_moe_routing_stats(num_tokens=4096, n_routed=256, topk=8, ep_size=8, zipf_alpha=0.45, eplb_enabled=False)
    assert s_dec["straggler_skew"] > s_pf["straggler_skew"] > 1.0
    print(
        f"PASS [zipf_moe_eplb]: EP64_skew(noEPLB={s_zipf['straggler_skew']:.2f} > EPLB0={s_eplb0['straggler_skew']:.2f} > "
        f"EPLB32={s_eplb32['straggler_skew']:.2f} >= EPLB64={s_eplb64['straggler_skew']:.2f}), "
        f"EP8(dec={s_dec['straggler_skew']:.2f} > pf={s_pf['straggler_skew']:.2f})"
    )


def test_multinode_64_128_gpu_serving():
    oracle = create_operator_oracle(mode="fast")

    # Compare 8-GPU (1 node) vs 64-GPU (8 nodes, dp64_ep64) vs 128-GPU (16 nodes, dp128_ep128) on MI355X DeepSeek-R1
    b8 = build_framework_bundle(mode="fast", profile="sglang", model="deepseek-r1-671b", gpu="mi355x", parallel="ep8")
    b64 = build_framework_bundle(mode="fast", profile="sglang", model="deepseek-r1-671b", gpu="mi355x", parallel="dp64_ep64")
    b128 = build_framework_bundle(mode="fast", profile="sglang", model="deepseek-r1-671b", gpu="mi355x", parallel="dp128_ep128")
    b64_eplb = copy.deepcopy(b64)
    b64_eplb.framework_profile["eplb_enabled"] = True
    b64_eplb.framework_profile["eplb_num_redundant_experts"] = 64

    # Scale cluster concurrency linearly with GPU count (32 seqs/GPU -> conc 256 / 2048 / 4096)
    r8 = run_serving_simulation(b8, WorkloadSpec(concurrencies=[256], isl=4096, osl=512), oracle, mode="fast").results[0]
    r64 = run_serving_simulation(b64, WorkloadSpec(concurrencies=[2048], isl=4096, osl=512), oracle, mode="fast").results[0]
    r64_eplb = run_serving_simulation(b64_eplb, WorkloadSpec(concurrencies=[2048], isl=4096, osl=512), oracle, mode="fast").results[0]
    r128 = run_serving_simulation(b128, WorkloadSpec(concurrencies=[4096], isl=4096, osl=512), oracle, mode="fast").results[0]

    # Cluster output tok/s scales strongly from 8 -> 64 -> 128 GPUs while RDMA comm share increases above 8 GPUs
    assert r8["output_tok_s"] < r64["output_tok_s"] < r128["output_tok_s"]
    assert r64["avg_comm_share_pct"] > r8["avg_comm_share_pct"], (
        f"Expected higher inter-node RDMA comm share on 64 GPUs ({r64['avg_comm_share_pct']}%) vs 8 GPUs ({r8['avg_comm_share_pct']}%)"
    )
    # In compute-active 64-GPU EP64 serving (32 seqs/GPU), EPLB redundant experts slash straggler skew and boost throughput
    assert r64_eplb["moe_straggler_skew"] < r64["moe_straggler_skew"]
    assert r64_eplb["output_tok_s"] > r64["output_tok_s"]

    # Also validate Pipeline Parallelism 64-GPU topology (tp8_pp8)
    b_pp = build_framework_bundle(mode="fast", profile="vllm", model="deepseek-r1-671b", gpu="mi355x", parallel="tp8_pp8")
    assert b_pp.hbm_budget["pp_size"] == 8 and b_pp.hbm_budget["num_nodes"] == 8
    r_pp = run_serving_simulation(b_pp, WorkloadSpec(concurrencies=[64], isl=4096, osl=512), oracle, mode="fast").results[0]
    assert r_pp["output_tok_s"] > 0 and r_pp["interactivity"] > 0

    print(
        f"PASS [multinode_64_128_gpu]: 8g={r8['output_tok_s']:.0f} tok/s (comm={r8['avg_comm_share_pct']:.1f}%), "
        f"64g={r64['output_tok_s']:.0f} (EPLB={r64_eplb['output_tok_s']:.0f}, comm={r64['avg_comm_share_pct']:.1f}%), "
        f"128g={r128['output_tok_s']:.0f} tok/s, tp8_pp8={r_pp['output_tok_s']:.0f} tok/s"
    )


def test_triton_w4a16_vs_flydsl_kimi_k25():
    oracle = create_operator_oracle(mode="fast")
    b_trit = build_framework_bundle(
        mode="fast",
        profile="sglang_mi350x_kimi_k25_v059",
        model="kimi-k2.5",
        gpu="mi350x",
        parallel="tp4",
    )
    b_fly = copy.deepcopy(b_trit)
    b_fly.framework_profile["moe_kernel_backend"] = "flydsl"

    wl = WorkloadSpec(concurrencies=[1, 16], isl=1000, osl=1000, num_requests=32)
    res_trit = run_serving_simulation(b_trit, wl, oracle, mode="fast").results
    res_fly = run_serving_simulation(b_fly, wl, oracle, mode="fast").results

    # Real SGLang v0.5.9 (Triton W4A16): C=1 ~27.1 tok/s, C=16 ~77.5 tok/s; FlyDSL boosts >1.8x
    c1_trit = res_trit[0]["out_tok_s_gpu"] * 4.0
    c16_trit = res_trit[1]["out_tok_s_gpu"] * 4.0
    c1_fly = res_fly[0]["out_tok_s_gpu"] * 4.0
    c16_fly = res_fly[1]["out_tok_s_gpu"] * 4.0
    assert 18.0 <= c1_trit <= 45.0, f"Kimi Triton W4A16 C=1 out of expected band: {c1_trit:.1f}"
    assert 55.0 <= c16_trit <= 125.0, f"Kimi Triton W4A16 C=16 out of expected band: {c16_trit:.1f}"
    assert c1_fly > c1_trit * 1.6 and c16_fly > c16_trit * 2.5
    print(
        f"PASS [triton_w4a16_vs_flydsl]: Kimi-K2.5 Triton(C1={c1_trit:.1f}, C16={c16_trit:.1f}) "
        f"vs FlyDSL(C1={c1_fly:.1f}, C16={c16_fly:.1f} tok/s)"
    )


def test_pd_disaggregation_multinode():
    from modules.framework_graph import load_framework_profile, load_model_spec
    from modules.kernel_isa import GPU_REGISTRY
    from modules.serving.src.pd_disagg import (
        DisaggregatedPDServingModel,
        compute_kv_transfer_bytes,
        recommend_pd_split,
    )

    oracle = create_operator_oracle(mode="fast")
    m_dsr1 = load_model_spec("deepseek-r1-671b", precision="fp8", kv_dtype="fp8")
    m_llama = load_model_spec("llama-3.3-70b", precision="fp8", kv_dtype="fp8")
    g355 = dict(GPU_REGISTRY["mi355x"], name_key="mi355x", num_gpus=8)
    prof = load_framework_profile("sglang")

    # 1. MLA latent KV transfer is >4x smaller than GQA Llama-3.3-70B KV transfer
    kv_mla = compute_kv_transfer_bytes(m_dsr1, 8192)
    kv_gqa = compute_kv_transfer_bytes(m_llama, 8192)
    assert kv_gqa > kv_mla * 4.0

    # 2. Layer-pipelined KV transfer hides >90% of bulk KV RDMA latency
    pd_pipe = DisaggregatedPDServingModel(
        oracle, m_dsr1, g355, prof, num_prefill_instances=4, num_decode_instances=5,
        prefill_parallel="ep8", decode_parallel="ep8", mtp_k=1, kv_transfer_mode="layer_pipelined",
    )
    pd_bulk = DisaggregatedPDServingModel(
        oracle, m_dsr1, g355, prof, num_prefill_instances=4, num_decode_instances=5,
        prefill_parallel="ep8", decode_parallel="ep8", mtp_k=1, kv_transfer_mode="bulk",
    )
    r_pipe = pd_pipe.run(decode_concurrency_per_inst=96, isl=8192, osl=1024)
    r_bulk = pd_bulk.run(decode_concurrency_per_inst=96, isl=8192, osl=1024)
    assert r_pipe["total_gpus"] == 72 and r_pipe["tot_tok_s_gpu"] > 1500.0
    net = r_pipe.get("kv_network", {})
    assert net.get("source") == "l2_io/l1_memio" and net.get("total_us", 0.0) > 0.0
    assert net.get("top_links") and "mi355x-72g" in net.get("topology", "")
    assert r_pipe["kv_exposed_ms"] < r_bulk["kv_exposed_ms"] * 0.15

    # 3. Automatic P:D ratio optimizer allocates more Prefill nodes for 8K/1K than for long-CoT 2K/4K
    opt_pf = recommend_pd_split(oracle, m_dsr1, g355, prof, total_nodes=8, decode_concurrency_per_inst=128, isl=8192, osl=1024, mtp_k=1)
    opt_cot = recommend_pd_split(oracle, m_dsr1, g355, prof, total_nodes=8, decode_concurrency_per_inst=128, isl=2048, osl=4096, mtp_k=1)
    assert opt_pf["best"]["num_prefill_instances"] > opt_cot["best"]["num_prefill_instances"]
    print(
        f"PASS [pd_disaggregation]: MLA={kv_mla/1e6:.0f}MB vs GQA={kv_gqa/1e6:.0f}MB, "
        f"72g_4P5D={r_pipe['tot_tok_s_gpu']:.0f} tok/s/g @ {r_pipe['interactivity']:.1f}u, "
        f"opt_8k1k={opt_pf['best']['num_prefill_instances']}P+{opt_pf['best']['num_decode_instances']}D vs "
        f"opt_2k4k={opt_cot['best']['num_prefill_instances']}P+{opt_cot['best']['num_decode_instances']}D"
    )


def test_kv_lru_eviction_prefix_miss():
    from modules.serving.src.kv_cache import KVCachePool, Request

    pool = KVCachePool(max_tokens=1600, block_size=64, high_watermark=0.95, enable_prefix_sharing=True)
    r0 = Request(req_id=0, arrival_ms=0.0, isl=1024, osl=64, prefix_hit_tokens=512, prefilled_tokens=512, prefix_group=0)
    assert pool.ensure_request_blocks(r0, 1024)
    pool.release_request(r0)
    assert pool.has_cached_prefix(0)

    # Pressure pool with a different prefix group so group 0 is LRU-evicted
    r1 = Request(req_id=1, arrival_ms=10.0, isl=1408, osl=64, prefix_hit_tokens=512, prefilled_tokens=512, prefix_group=1)
    assert pool.ensure_request_blocks(r1, 1408)
    assert pool.evictions >= 1 and not pool.has_cached_prefix(0)
    # Next request for group 0 detects the eviction miss and clears it once consumed
    assert pool.consume_eviction_miss(0) is True
    assert pool.eviction_misses == 1
    assert pool.consume_eviction_miss(0) is False
    print("PASS [kv_lru_eviction_prefix_miss]: LRU eviction triggers authentic prefix miss on next arrival")


def test_review_serving_fixes():
    """H-03 deadlock error, H-04 open-loop identity, M-01 DP bucket padding, M-02 MTP override, M-07 vLLM new_token_ratio."""
    import copy as _copy
    from modules.framework_graph import (
        build_graph_from_model_spec,
        load_framework_profile,
        load_model_spec,
    )
    from modules.kernel_isa import get_gpu_config
    from modules.serving.analyzer import format_markdown_report
    from modules.serving.src.step_oracle import HeteroSimStepOracle

    bundle = build_framework_bundle(
        mode="fast", profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b", gpu="mi300x", parallel="ep8",
    )
    oracle = create_operator_oracle(mode="fast")

    # H-03: request larger than per-rank KV capacity must fail fast with ValueError, never hang
    try:
        run_serving_simulation(
            bundle,
            WorkloadSpec(concurrencies=[1], isl=3_000_000, osl=16, num_requests=1, warmup_reqs=0),
            oracle,
            mode="cycle",
        )
        raise AssertionError("H-03: oversized ISL should raise ValueError in DES")
    except ValueError as exc:
        assert "KV" in str(exc) and "capacity" in str(exc)

    # H-04: open-loop evaluates one QPS point; concurrencies is not a sweep axis, qps is the identity
    wl_ol = WorkloadSpec(workload_mode="open-loop", qps=4.0, concurrencies=[16, 32], isl=1024, osl=128, num_requests=24)
    rep_ol_f = run_serving_simulation(bundle, wl_ol, oracle, mode="fast")
    rep_ol_c = run_serving_simulation(bundle, wl_ol, oracle, mode="cycle")
    for rep in (rep_ol_f, rep_ol_c):
        assert len(rep.results) == 1, f"open-loop must not sweep concurrencies: {rep.results}"
        r = rep.results[0]
        assert r["workload_mode"] == "open-loop" and r["qps"] == 4.0
        assert r["concurrency"] is None and r["point_label"] == "QPS=4"
        assert r["requested_concurrency"] >= 1 and r["eff_concurrency"] > 0
        rep.strict_validate()
    comp_ol = compare_serving_modes(rep_ol_c, rep_ol_f)
    assert comp_ol["matched_points"] == 1 and comp_ol["rows"][0]["point_label"] == "QPS=4"
    analysis = analyze_serving_report(rep_ol_f)
    assert analysis["table"][0]["point_label"] == "QPS=4"
    assert "QPS=4" in format_markdown_report(analysis)

    # M-01: DP>1 decode graph padding reaches operator M (per-rank bucket 4, not unpadded 3)
    class _Rec:
        oracle_mode = "fast"
        def __init__(self):
            self.Ms = []
            self.sim_calls = 0
            self.cache_hits = 0
        def run_real_co(self, arch, co, ctas, waves, loop_iters, scale_ctas_cap=304, sharing_mode="private", grid_dim=None, op_meta=None):
            self.sim_calls += 1
            if op_meta and op_meta.get("op_type") in ("gemm", "bmm"):
                self.Ms.append(op_meta.get("M"))
            return {"us": 1.0}
        def run_mla_stage1_stage2_persistent(self, *a, **k):
            self.sim_calls += 1
            return 1.0
        def run_glue_stream(self, *a, **k):
            self.sim_calls += 1
            return 1.0
        def run_operator(self, *a, **k):
            self.sim_calls += 1
            return {"us": 1.0}
        def run_xgmi_comm(self, *a, **k):
            self.sim_calls += 1
            return 1.0

    dense_model = load_model_spec("llama-3.3-70b", precision="fp8", kv_dtype="bf16")
    dense_prof = _copy.deepcopy(load_framework_profile("vllm"))
    dense_prof.update({"hip_graph_mode": "full_decode_only", "hip_graph_buckets": [4, 8], "enable_mixed_chunk": False, "max_running_requests": 256})
    for par, c, maxr, expected_m in [("tp1", 6, 6, 8), ("dp2_tp4", 6, 3, 4)]:
        gpu_cfg = get_gpu_config("mi355x", eff_gpus=1 if par == "tp1" else 8)
        g = build_graph_from_model_spec(dense_model, framework="vllm", parallel=par, gfx_arch="gfx950", profile=dense_prof)
        cache_probe = _Rec()
        so = HeteroSimStepOracle(cache_probe, dense_model, gpu_cfg, dense_prof, parallel=par, mtp_k=0, exec_graph=g, topology=g["topology"])
        res = so.eval_step(c, maxr, 0, 0, 256, 0)
        assert res["graph_mode"] == "full_graph"
        assert set(cache_probe.Ms) == {expected_m}, f"M-01 {par}: expected only bucket {expected_m}, got {sorted(set(cache_probe.Ms))}"

    # M-02: explicit --mtp-k overrides profile spec_num_steps=2/draft_tokens=3 (k=1 must differ from k=2)
    mtp_bundle = build_framework_bundle(
        mode="fast", profile="sglang_mi300x_dsv3_mtp_v050",
        model="deepseek-r1-671b", gpu="mi300x", parallel="tp8",
    )
    gpu8 = get_gpu_config("mi300x", eff_gpus=8)
    step_ms = {}
    for k in (0, 1, 2):
        so = HeteroSimStepOracle(
            oracle, mtp_bundle.model_spec, gpu8, mtp_bundle.framework_profile,
            parallel="tp8", mtp_k=k, mtp_alpha=0.8,
            exec_graph=mtp_bundle.execution_graph, topology=mtp_bundle.execution_graph["topology"],
        )
        r = so.eval_step(16, 16, 0, 0, 4096, 0)
        assert r["use_mtp"] is (k > 0)
        step_ms[k] = r["step_ms"]
    assert step_ms[0] < step_ms[1] < step_ms[2], f"M-02 mtp_k steps not distinct: {step_ms}"

    # M-07: vLLM V1 unified_chunked keeps fixed new_token_ratio; SGLang prefill-prioritized decays
    vllm_bundle = build_framework_bundle(
        mode="fast", profile="vllm_mi300x_glm53_dp8ep8_v028",
        model="glm-5.3-fp8", gpu="mi300x", parallel="tp8",
    )
    wl_small = WorkloadSpec(concurrencies=[4], isl=256, osl=64, num_requests=8, warmup_reqs=0)
    rep_vllm = run_serving_simulation(vllm_bundle, wl_small, oracle, mode="cycle")
    assert rep_vllm.results[0]["new_token_ratio_final"] == 1.0, "vLLM unified_chunked must not decay new_token_ratio"
    rep_sg = run_serving_simulation(bundle, wl_small, oracle, mode="cycle")
    assert rep_sg.results[0]["new_token_ratio_final"] < 0.70, "SGLang prefill-prioritized should decay new_token_ratio"
    print(
        f"PASS [review_serving_fixes]: H-03 fast-fail, H-04 open-loop QPS point, M-01 DP M={expected_m}, "
        f"M-02 step_ms={step_ms}, M-07 vLLM ratio=1.0/SGLang={rep_sg.results[0]['new_token_ratio_final']}"
    )


def test_review_alignment_gates():
    """H-05/M-06: per-point ceilings, exact Axis2 workload, SMOKE flag, SKIPPED axes never PASS."""
    import modules.serving.src.alignment_suite as suite

    orig_run_des = suite._run_des
    try:
        def fake_fail(cache, model_key, gpu_key, profile, parallel, concurrency, isl, osl, **kw):
            if parallel == "tp8":
                out = 100.0
            else:
                out = 600.0 if osl > 4096 else 74.0
            return ({"output_tok_s": out, "preemptions": 0}, {"total_cluster_kv_tokens": 1000})
        suite._run_des = fake_fail
        r_fail = suite.run_axis2_glm53_topology(None)
        assert r_fail["accuracy_ok"] is False, f"+353pp error must fail Axis 2 gate: {r_fail}"
        assert r_fail["worst_abs_err_pp"] > 50.0
        r_smoke = suite.run_axis2_glm53_topology(None, fast_smoke=True)
        assert r_smoke["accuracy_ok"] is False and r_smoke["status"] == "SMOKE"
        assert r_smoke["cases"][0]["workload_matches_reference"] is False
        # Exact measured workload must be used in normal mode
        assert (r_fail["cases"][0]["run_concurrency"], r_fail["cases"][0]["run_osl"]) == (128, 32768)

        def fake_ok(cache, model_key, gpu_key, profile, parallel, concurrency, isl, osl, **kw):
            if parallel == "tp8":
                out = 100.0
            else:
                out = 247.0 if osl > 4096 else 74.0
            return ({"output_tok_s": out, "preemptions": 0}, {"total_cluster_kv_tokens": 1000})
        suite._run_des = fake_ok
        r_ok = suite.run_axis2_glm53_topology(None)
        assert r_ok["accuracy_ok"] is True and r_ok["status"] == "PASS"
    finally:
        suite._run_des = orig_run_des

    # Unselected axes must render as SKIPPED, never PASS / 0.0%
    with tempfile.TemporaryDirectory() as td:
        md = os.path.join(td, "report.md")
        report = {
            "mode": "analytic", "elapsed_s": 0.1, "oracle_sim_calls": 1,
            "selected_axes": [0],
            "axis0": {"all_passed": True, "accuracy_ok": True, "cases": []},
        }
        for i in range(1, 8):
            report[f"axis{i}"] = {"status": "SKIPPED", "accuracy_ok": None, "cases": []}
        suite.write_markdown_report(report, md)
        text = open(md, encoding="utf-8").read()
        assert "SKIPPED AXES" in text
        for i in range(1, 8):
            row = next(l for l in text.splitlines() if l.startswith(f"| Axis {i}:"))
            assert "| SKIPPED | SKIPPED |" in row and "PASS" not in row, f"Axis {i} skipped row leaked PASS: {row}"
    print("PASS [review_alignment_gates]: Axis2 per-point 50pp ceiling, exact C=128/OSL=32768, SMOKE & SKIPPED semantics")


if __name__ == "__main__":
    test_cycle_and_fast_serving_consistency()
    test_mtp_and_quickreduce_in_both_modes()
    test_production_serving_mechanisms()
    test_mixed_precision_and_unfused_mla_physics()
    test_zipf_moe_routing_and_eplb()
    test_multinode_64_128_gpu_serving()
    test_triton_w4a16_vs_flydsl_kimi_k25()
    test_pd_disaggregation_multinode()
    test_kv_lru_eviction_prefix_miss()
    test_review_serving_fixes()
    test_review_alignment_gates()
    print("ALL serving standalone tests PASSED")
