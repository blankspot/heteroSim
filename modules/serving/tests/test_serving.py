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


if __name__ == "__main__":
    test_cycle_and_fast_serving_consistency()
    test_mtp_and_quickreduce_in_both_modes()
    test_production_serving_mechanisms()
    print("ALL serving standalone tests PASSED")
