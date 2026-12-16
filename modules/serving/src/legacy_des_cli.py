#!/usr/bin/env python3
"""Legacy CLI wrapper for serving_des.py forwarding to modular Layer 1-4 implementations."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa import (
    GPU_REGISTRY,
    INFERENCEX_REF,
    KernelSimCache,
    apply_manifest_to_gpu,
    compute_moe_stage1_ctas,
)
from modules.framework_graph import (
    calibrate_profile_from_rocprofv3,
    compute_model_hbm_budget,
    extract_framework_profile,
    load_framework_profile,
    load_model_spec,
    pad_to_hip_graph_bucket,
)
from modules.serving import (
    DPClusterKVCache,
    HeteroSimStepOracle,
    KVCachePool,
    Request,
    SingleNodeServingDES,
)

def main():
    ap = argparse.ArgumentParser(description="Single-Node SGLang/vLLM/MoRI Serving DES on HeteroSim-GPU")
    ap.add_argument("--repo", default=".", help="Path to HeteroSim-GPU repo root")
    ap.add_argument("--framework", default="sglang", help="Framework preset ('sglang', 'vllm') or path to framework_profile.json")
    ap.add_argument("--from-docker", default="", help="Extract framework profile directly from Docker image (zero GPU)")
    ap.add_argument("--from-rootfs", default="", help="Extract framework profile from local unpacked rootfs / site-packages")
    ap.add_argument("--launch-cmd", default="", help="Overlay real sglang.launch_server / vllm serve CLI flags & inline env")
    ap.add_argument("--probe-python", action="store_true", help="Enable CPU-only Python introspection inside Docker image")
    ap.add_argument("--compare-frameworks", action="store_true", help="Compare SGLang vs vLLM side-by-side")
    ap.add_argument("--model", default="deepseek-r1-671b", help="Model preset or path to HuggingFace config.json")
    ap.add_argument("--precision", default="fp8", choices=["fp8", "bf16", "fp4"])
    ap.add_argument("--kv-dtype", default="", help="Override KV cache dtype (fp8 | bf16)")
    ap.add_argument("--gpu", default="mi300x", choices=list(GPU_REGISTRY.keys()))
    ap.add_argument("--parallel", default="ep8", help="Parallel topology (e.g. ep8, tp8, tp4, tp2, tp1, dp8ep8)")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--fidelity", default="fast", choices=["fast", "cycle"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--manifest", default="", help="Path to kernel_manifest.json from offline_co_collector.py")
    ap.add_argument("--graph-json", default="", help="Path to execution_graph.json from framework_dryrun_tracer.py")
    ap.add_argument("--cache-json", default="", help="Persist/reuse HeteroSim per-kernel cache JSON")
    ap.add_argument("--cal-file", default="", help="Path to calibration.json")
    ap.add_argument("--no-cal", action="store_true", help="Disable all empirical calibration (pure architectural run)")
    ap.add_argument("--workload-dist", default="inferencex", choices=["inferencex", "uniform10", "fixed", "gamma"],
                    help="Request length distribution: inferencex (80-100%%), uniform10 (+-10%%), fixed, or gamma")
    ap.add_argument("--rocprofv3-cal", default="", help="Optional rocprofv3 *_kernel_trace.csv to calibrate host dispatch gaps")
    ap.add_argument("--mode", default="closed-loop", choices=["closed-loop", "open-loop"])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--qps", type=float, default=2.0, help="Arrival rate (req/s) for open-loop mode")
    ap.add_argument("--num-requests", type=int, default=0,
                    help="Total requests per run (0 = auto: 12x concurrency for inferencex, else max(24, 3x concurrency))")
    ap.add_argument("--isl", type=int, default=8192)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--prefix-hit-rate", type=float, default=0.0, help="Fraction of ISL hitting Radix/APC prefix cache (0.0-0.95)")
    ap.add_argument("--mtp-k", type=int, default=1)
    ap.add_argument("--mtp-alpha", type=float, default=0.80)
    ap.add_argument("--chunk-size", type=int, default=0, help="Override chunked_prefill_size (0 = framework default)")
    ap.add_argument("--mori-overlap", default="", choices=["", "serial", "tbo-sdma"], help="Override MoRI-EP overlap mode")
    ap.add_argument("--mori-quant", default="", choices=["", "bf16", "fp8-blockwise", "fp8-direct-cast"])
    ap.add_argument("--out-json", default="", help="Optional path to dump structured results JSON")
    args = ap.parse_args()

    repo_root = os.path.abspath(args.repo)
    bname = "heterosim_gpu" if args.backend == "gpu" else "heterosim_cpu"
    bin_path = os.path.join(repo_root, "modules", "microarch", bname)
    if not os.path.exists(bin_path):
        bin_path = os.path.join(repo_root, bname)
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"Binary not found: {bin_path}. Run `make heterosim_cpu` first.")

    model = load_model_spec(args.model, precision=args.precision, kv_dtype=args.kv_dtype or None)
    gpu = dict(GPU_REGISTRY[args.gpu])
    gpu["name_key"] = args.gpu

    if args.manifest:
        if not os.path.exists(args.manifest):
            raise FileNotFoundError(f"Manifest not found: {args.manifest}")
        apply_manifest_to_gpu(gpu, args.manifest, verbose=True)

    default_cal = os.path.join(repo_root, "modules", "microarch", "config", "calibration.json")
    if not os.path.exists(default_cal):
        default_cal = os.path.join(repo_root, "calibration.json")
    cal_file = args.cal_file if args.cal_file else (default_cal if os.path.exists(default_cal) else "")

    fw_list = ["sglang", "vllm"] if args.compare_frameworks else [args.framework]
    all_results = []
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="hsim_des_") as tmp:
        cache = KernelSimCache(
            repo_root, bin_path, backend=args.backend, threads=args.threads, tmp_dir=tmp,
            fidelity=args.fidelity, cache_json=args.cache_json, cal_file=cal_file, no_cal=args.no_cal
        )

        for fw_spec in fw_list:
            if (args.from_docker or args.from_rootfs or args.launch_cmd) and not args.compare_frameworks:
                fw_hint = fw_spec if fw_spec in ("sglang", "vllm") else ""
                prof = extract_framework_profile(
                    from_docker=args.from_docker,
                    from_rootfs=args.from_rootfs,
                    framework_hint=fw_hint,
                    launch_cmd=args.launch_cmd,
                    probe_python=args.probe_python,
                )
            else:
                prof = load_framework_profile(fw_spec)

            if args.rocprofv3_cal:
                prof = calibrate_profile_from_rocprofv3(prof, args.rocprofv3_cal)
            if args.chunk_size > 0:
                prof["chunked_prefill_size"] = args.chunk_size
            if args.mori_overlap:
                prof["mori_overlap_mode"] = args.mori_overlap
            if args.mori_quant:
                prof["mori_quant"] = args.mori_quant

            exec_graph = None
            if args.graph_json and os.path.exists(args.graph_json):
                with open(args.graph_json, "r") as gf:
                    exec_graph = json.load(gf)
                print(f"[Graph IR] Loaded {args.graph_json} (source={exec_graph.get('source')}, "
                      f"dense_ops={len(exec_graph.get('dense_layer_ops', []))}, "
                      f"moe_ops={len(exec_graph.get('moe_layer_ops', []))})")
            oracle = HeteroSimStepOracle(
                cache, model, gpu, prof, parallel=args.parallel, mtp_k=args.mtp_k, mtp_alpha=args.mtp_alpha,
                exec_graph=exec_graph
            )
            des = SingleNodeServingDES(oracle, model, gpu, prof, parallel=args.parallel)
            hb = des.hbm_budget

            print("=" * 144)
            print(f"[{prof['display_name']}] {model['name']} ({model['attn_type'].upper()}, {model['num_layers']}L) "
                  f"| {des.topology['world_size']}x {args.gpu.upper()} ({args.parallel.upper()}) | {args.isl}/{args.osl} "
                  f"| PrefixHit={args.prefix_hit_rate*100:.0f}% | Chunk={prof['chunked_prefill_size']} "
                  f"| Mixed={prof.get('enable_mixed_chunk')} | DP_LB={prof.get('dp_lb_policy')} "
                  f"| EPLB={prof.get('eplb_enabled')} | MoRI={prof['mori_overlap_mode']}/{prof['mori_quant']} | MTP-K={args.mtp_k}")
            print(f"HBM Budget/GPU: Usable {hb['hbm_usable_gb']} GB | Weights {hb['weights_per_gpu_gb']} GB | "
                  f"KV Pool {hb['kv_pool_per_gpu_gb']} GB ({hb['kv_bytes_per_tok_per_gpu']/1024:.1f} KB/tok) | "
                  f"Cluster KV Cap: {hb['total_cluster_kv_tokens']:,} tok (block={prof['kv_block_size']}, preempt={prof.get('preemption_mode')})")
            print("-" * 144)
            print(f"{'Conc':>5} | {'EffC':>5} | {'User(t/s)':>9} | {'Tot/Chip':>8} | {'Out/Chip':>8} | "
                  f"{'TTFT50':>7} | {'ITL50':>6} | {'ITL99':>6} | "
                  f"{'Graph%':>6} | {'Mix%':>5} | {'Host%':>5} | {'KV%':>5} | {'Preempt':>7} | {'DPImb':>5} | {'Comm%':>5}")
            print("-" * 144)

            for conc in args.concurrencies:
                n_req = args.num_requests if args.num_requests > 0 else (conc * 12 if args.workload_dist == "inferencex" else max(24, conc * 3))
                r = des.run(
                    mode=args.mode, concurrency=conc, qps=args.qps,
                    num_requests=n_req, isl=args.isl, osl=args.osl,
                    prefix_hit_rate=args.prefix_hit_rate,
                    workload_dist=args.workload_dist,
                )
                all_results.append(r)
                g_pct = r["graph_hit_pct"] + r["piecewise_pct"]
                print(f"{conc:>5} | {r['eff_concurrency']:>5.1f} | {r['interactivity']:>9.1f} | {r['tot_tok_s_gpu']:>8.1f} | {r['out_tok_s_gpu']:>8.1f} | "
                      f"{r['ttft_p50_ms']:>6.0f}ms | {r['itl_p50_ms']:>5.1f} | {r['itl_p99_ms']:>5.1f} | "
                      f"{g_pct:>5.1f}% | {r['mixed_step_pct']:>4.1f}% | {r['host_bound_pct']:>4.1f}% | "
                      f"{r['peak_kv_pct']:>4.1f}% | {r['preemptions']:>7d} | {r['dp_imbalance_ratio']:>4.2f}x | {r['avg_comm_share_pct']:>4.1f}%")
            print("-" * 144)
            print(f"Oracle Stats: {oracle.oracle_calls} unique step shapes, {oracle.oracle_hits} step cache hits | "
                  f"HeteroSim runs: {cache.sim_calls} (cache hits: {cache.cache_hits})\n")

        cache.save_cache()

    if args.model == "deepseek-r1-671b" and args.gpu in INFERENCEX_REF:
        print(f"SemiAnalysis InferenceX Reference (DeepSeek-R1 8k/1k FP8 on {args.gpu.upper()}):")
        for ref in INFERENCEX_REF[args.gpu]:
            print(f"  Conc={ref['concurrency']:>4} -> User={ref['interactivity']:>5.1f} tok/s | Tot/Chip={ref['tok_s_chip']:>5} tok/s")

    print(f"\nTotal wall time: {time.perf_counter() - t0:.2f} s")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved JSON report -> {args.out_json}")


if __name__ == "__main__":
    main()
