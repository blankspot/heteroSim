#!/usr/bin/env python3
"""
orchestrator/cli.py — Top-level CLI for HeteroSim-GPU 4-Layer Orchestrator.

Subcommands:
  - run       : Execute 4-layer E2E pipeline with per-module cycle/fast mode control
  - compare   : Compare two per-module mode combinations side-by-side
  - benchmark : Run 8-axis alignment benchmark suite (Axis 0 audit + Axis 1-5 physics + Axis 6-7 blind validation)
  - inspect   : Summarize an existing e2e_report.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

if __package__ in (None, ""):
    _repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from contracts import E2EPipelineReport, ServingMetricsReport
    from modules.serving.analyzer import analyze_serving_report
    from orchestrator.comparator import compare_pipeline_runs, format_comparison_markdown
    from orchestrator.config import MODE_PRESETS, parse_modes_string, resolve_pipeline_config
    from orchestrator.pipeline import HeteroSimOrchestrator
else:
    from contracts import E2EPipelineReport, ServingMetricsReport
    from modules.serving.analyzer import analyze_serving_report
    from .comparator import compare_pipeline_runs, format_comparison_markdown
    from .config import MODE_PRESETS, parse_modes_string, resolve_pipeline_config
    from .pipeline import HeteroSimOrchestrator


def _add_common_pipeline_args(p: argparse.ArgumentParser):
    p.add_argument("--config", default="", help="Path to PipelineConfig JSON file")
    p.add_argument("--preset", default="", choices=[""] + sorted(MODE_PRESETS.keys()))
    p.add_argument("--modes", default="", help="Comma-separated per-module modes, e.g. kernel_isa=cycle,serving=fast")
    p.add_argument("--framework-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--kernel-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--microarch-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--serving-mode", default=None, choices=["cycle", "fast"])
    p.add_argument("--profile", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--gpu", default=None)
    p.add_argument("--parallel", default=None)
    p.add_argument("--precision", default=None)
    p.add_argument("--kv-dtype", default=None)
    p.add_argument("--launch-cmd", default=None)
    p.add_argument("--from-docker", default=None)
    p.add_argument("--from-rootfs", default=None)
    p.add_argument("--rocprofv3-csv", default=None)
    p.add_argument("--dryrun-pack-dir", default=None, help="Directory of offline dry-run probe bundle (R-02)")
    p.add_argument("--sglang-src", default=None, help="Path to extracted SGLang srt source archive (.tar.gz) or directory for symbolic L3 tracing")
    dryrun_grp = p.add_mutually_exclusive_group()
    dryrun_grp.add_argument("--enable-pytorch-dryrun", dest="enable_pytorch_dryrun", action="store_true", default=None, help="Enable PyTorch meta-tensor dry-run tracer in L3 (R-02)")
    dryrun_grp.add_argument("--no-pytorch-dryrun", dest="enable_pytorch_dryrun", action="store_false", help="Disable PyTorch meta-tensor dry-run tracer in L3")
    p.add_argument("--manifest", default=None)
    p.add_argument("--cal-file", default=None)
    cal_grp = p.add_mutually_exclusive_group()
    cal_grp.add_argument("--no-cal", dest="no_cal", action="store_true", default=None, help="Force disable microarch calibration")
    cal_grp.add_argument("--with-cal", dest="no_cal", action="store_false", help="Enable microarch calibration (overrides config JSON)")
    p.add_argument("--backend", default=None, choices=["cpu"])
    p.add_argument("--threads", type=int, default=None, help="OpenMP threads per microarch worker (0=auto)")
    p.add_argument("--workers", type=int, default=None, help="Concurrent microarch workers (0=auto)")
    p.add_argument("--cache-json", default=None)
    p.add_argument("--gpus-per-node", type=int, default=None, help="GPUs per node domain (0=auto from HW/IO spec or 8)")
    p.add_argument("--io-mode", default=None, choices=["microarch", "scalar"], help="L2-IO / L1-memio / Scale-Up IO microarch collective fidelity (microarch | scalar)")
    p.add_argument("--io-algo", default=None, help="Collective algorithm (auto, ring, tree, rhd, oneshot, twoshot, hierarchical, autotune)")
    cosim_grp = p.add_mutually_exclusive_group()
    cosim_grp.add_argument("--enable-cosim", dest="enable_cosim", action="store_true", default=None, help="Enable L1 compute+IO co-simulation overlap (R-01)")
    cosim_grp.add_argument("--no-enable-cosim", dest="enable_cosim", action="store_false", help="Disable L1 compute+IO co-simulation overlap")
    ftopo_grp = p.add_mutually_exclusive_group()
    ftopo_grp.add_argument("--fabric-topology", dest="fabric_topology", action="store_true", default=None, help="Enable multi-hop fabric topology routing in L1-memio (R-01)")
    ftopo_grp.add_argument("--no-fabric-topology", dest="fabric_topology", action="store_false", help="Disable multi-hop fabric topology routing")
    loops_grp = p.add_mutually_exclusive_group()
    loops_grp.add_argument("--all-loops", dest="all_loops", action="store_true", default=None, help="Expand all loops (not just primary loop) in L2 cycle CFG extraction")
    loops_grp.add_argument("--no-all-loops", dest="all_loops", action="store_false", help="Restrict L2 cycle CFG extraction to primary loop")
    ms_grp = p.add_mutually_exclusive_group()
    ms_grp.add_argument("--with-microscope", dest="with_microscope", action="store_true", default=None, help="Run extracted 4b/4c/4d microscope suite (Stage 3.5 sidecar) using resolved workload points")
    ms_grp.add_argument("--no-with-microscope", dest="with_microscope", action="store_false", help="Disable Stage 3.5 microscope suite")
    st_grp = p.add_mutually_exclusive_group()
    st_grp.add_argument("--strict-layer-trace", dest="strict_layer_trace", action="store_true", default=None, help="Enable strict L4->L3->L2->L1 trace/ablation/Perfetto execution (default on --preset full-cycle)")
    st_grp.add_argument("--no-strict-layer-trace", dest="strict_layer_trace", action="store_false", help="Disable strict L4->L1 trace/ablation mode")
    ls_grp = p.add_mutually_exclusive_group()
    ls_grp.add_argument("--lockstep-layer", dest="lockstep_layer", action="store_true", default=None, help="Enable arbitrary N-GPU cross-layer continuous real .co lockstep execution (Stage 4e)")
    ls_grp.add_argument("--no-lockstep-layer", dest="lockstep_layer", action="store_false", help="Disable Stage 4e cross-layer continuous lockstep execution")
    p.add_argument("--lockstep-gpus", type=int, default=None, help="Arbitrary GPU count N>=2 for cross-layer lockstep mode (0=inherit world_size)")
    p.add_argument("--lockstep-scope", default=None, choices=["decode", "prefill", "both"], help="Layer phase scope for cross-layer lockstep simulation")
    p.add_argument("--lockstep-layers", default=None, help="Model layers to simulate in lockstep (representative | all | dense | moe | e.g. 0,3 or 0-2,3,60)")
    p.add_argument("--lockstep-addr-trace", default=None, help="Optional rocprofv3 dynamic VA trace JSON/CSV to override static peer bindings in lockstep mode")
    p.add_argument(
        "--lockstep-precision",
        dest="lockstep_precision",
        default=None,
        choices=["exhaustive", "standard"],
        help="Full-lockstep precision tier: exhaustive (default in cycle mode: full grid, zero comm sampling) or standard (wave-quantized CTA & 64 MiB steady comm sampling)",
    )
    fg_grp = p.add_mutually_exclusive_group()
    fg_grp.add_argument("--full-grid", dest="lockstep_full_grid", action="store_true", default=None, help="Instantiate all real CTAs in N-GPU lockstep (alias for --lockstep-precision exhaustive)")
    fg_grp.add_argument("--no-full-grid", dest="lockstep_full_grid", action="store_false", help="Use wave-quantized CTAs + steady comm sampling in lockstep (alias for --lockstep-precision standard)")
    p.add_argument("--megamoe-fused", dest="lockstep_megamoe_fused", default=None, choices=["auto", "on", "off"], help="FlyDSL MegaMoE v2 persistent tile-pipelined fused mode (auto=MI355X only)")
    au_grp = p.add_mutually_exclusive_group()
    au_grp.add_argument("--allow-unlocked", dest="allow_unlocked", action="store_true", default=None, help="Dev-only: allow unresolved operators in Kernel Lock (emits critical disclosure; default fail-fast)")
    au_grp.add_argument("--no-allow-unlocked", dest="allow_unlocked", action="store_false", help="Strict fail-fast Kernel Lock mode (default)")
    p.add_argument("--batch-tokens", type=int, default=None, help="Explicit per-rank batch tokens point for 4b/4c/4d microscope & full-cycle (0=auto from L4 hotspots)")
    p.add_argument("--workload-points-json", default=None, help="JSON file listing specific workload points for extracted 4b/4c/4d and strict full-cycle")
    l2w_grp = p.add_mutually_exclusive_group()
    l2w_grp.add_argument("--l2-warm-residency", dest="l2_warm_residency", action="store_true", default=None, help="Enable cross-operator L2/MALL warm activation residency (R-05)")
    l2w_grp.add_argument("--no-l2-warm-residency", dest="l2_warm_residency", action="store_false", help="Disable cross-operator L2/MALL warm activation residency (R-05)")
    mso_grp = p.add_mutually_exclusive_group()
    mso_grp.add_argument("--multi-stream-overlap", dest="multi_stream_overlap", action="store_true", default=None, help="Enable multi-stream compute+comm overlap in step oracle (R-05)")
    mso_grp.add_argument("--no-multi-stream-overlap", dest="multi_stream_overlap", action="store_false", help="Disable multi-stream compute+comm overlap in step oracle (R-05)")
    p.add_argument("--deployment-mode", default=None, choices=["colocated", "pd_disaggregated"], help="Serving deployment mode (R-07)")
    p.add_argument("--prefill-instances", type=int, default=None, help="Prefill instance count in PD disaggregated mode (R-07)")
    p.add_argument("--decode-instances", type=int, default=None, help="Decode instance count in PD disaggregated mode (R-07)")
    p.add_argument("--prefill-parallel", default=None, help="Parallelism for prefill pool in PD mode")
    p.add_argument("--decode-parallel", default=None, help="Parallelism for decode pool in PD mode")
    p.add_argument("--kv-transfer-mode", default=None, choices=["layer_pipelined", "blocking"], help="KV cache transfer mode in PD disaggregated serving")
    p.add_argument("--arch-override-json", default=None, help="Custom GPU architecture override JSON forwarded to C++ heterosim_cpu (R-03)")
    p.add_argument("--addrstream-path", default=None, help="Address-stream JSON trace path for L1-cache/MALL replay (R-05)")
    p.add_argument(
        "--sim-tuning-json",
        default=None,
        help="Inline JSON or file path overriding L4-L1 subjective tuning coefficients (moe_routing_model, moe_zipf_alpha, skew_prefill_mean, skew_decode_mean, eplb_skew_reduction_factor, l2_warm_residency_bonus, multi_stream_overlap_factor, lockstep_skew_factor, isa_eta_scale, etc.)",
    )
    p.add_argument("--workload-matrix-json", default="", help="JSON file with list of (isl, osl[, qps]) buckets for single-process matrix run (R-10)")
    p.add_argument("--concurrencies", type=int, nargs="+", default=None)
    p.add_argument("--isl", type=int, default=None)
    p.add_argument("--osl", type=int, default=None)
    p.add_argument("--num-requests", type=int, default=None)
    p.add_argument("--warmup-reqs", type=str, default=None, help="Warmup requests: 'auto' (or -1) for DES auto warmup, 0 to disable, or positive integer")
    dt_grp = p.add_mutually_exclusive_group()
    dt_grp.add_argument("--drain-tail", dest="drain_tail", action="store_true", default=None, help="Enable closed-loop tail drain after steady-state measurement window (default: off)")
    dt_grp.add_argument("--no-drain-tail", dest="drain_tail", action="store_false", help="Stop immediately when steady-state window finishes without draining tail concurrency (default)")
    p.add_argument("--workload-dist", default=None, choices=["fixed", "inferencex", "gamma"])
    p.add_argument("--mtp-k", type=int, default=None)
    p.add_argument("--mtp-alpha", type=float, default=None)
    p.add_argument("--prefix-hit-rate", type=float, default=None)
    p.add_argument("--workload-mode", default=None, choices=["closed-loop", "open-loop"])
    p.add_argument("--qps", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--accel-tier",
        default="zero_loss",
        choices=["zero_loss", "near_lossless"],
        help="Simulation acceleration tier (default: zero_loss; near_lossless enables opt-in <=1%% micro-loss L4 M3 surrogate)",
    )
    p.add_argument("--out-dir", default="")


def _build_cfg_from_args(args):
    sim_tuning_dict = None
    raw_st = getattr(args, "sim_tuning_json", None) or os.environ.get("HSIM_SIM_TUNING_JSON", "")
    if raw_st:
        raw_st_s = str(raw_st).strip()
        if raw_st_s.startswith("{"):
            sim_tuning_dict = json.loads(raw_st_s)
        elif os.path.isfile(raw_st_s):
            with open(raw_st_s, "r", encoding="utf-8") as _f:
                sim_tuning_dict = json.load(_f)
    overrides = {
        "profile": args.profile,
        "model": args.model,
        "gpu": args.gpu,
        "parallel": args.parallel,
        "precision": args.precision,
        "kv_dtype": args.kv_dtype,
        "launch_cmd": args.launch_cmd,
        "from_docker": args.from_docker,
        "from_rootfs": args.from_rootfs,
        "rocprofv3_csv": args.rocprofv3_csv,
        "dryrun_pack_dir": args.dryrun_pack_dir,
        "sglang_src": args.sglang_src,
        "enable_pytorch_dryrun": args.enable_pytorch_dryrun,
        "manifest_path": args.manifest,
        "cal_file": args.cal_file,
        "no_cal": args.no_cal,
        "backend": args.backend,
        "threads": args.threads,
        "workers": args.workers,
        "cache_json": args.cache_json,
        "gpus_per_node": args.gpus_per_node,
        "io_mode": args.io_mode,
        "io_algo": args.io_algo,
        "enable_cosim": args.enable_cosim,
        "fabric_topology": args.fabric_topology,
        "all_loops": args.all_loops,
        "with_microscope": args.with_microscope,
        "strict_layer_trace": args.strict_layer_trace,
        "lockstep_layer": args.lockstep_layer,
        "lockstep_gpus": args.lockstep_gpus,
        "lockstep_scope": args.lockstep_scope,
        "lockstep_layers": args.lockstep_layers,
        "lockstep_addr_trace": args.lockstep_addr_trace,
        "lockstep_precision": args.lockstep_precision,
        "lockstep_full_grid": args.lockstep_full_grid,
        "lockstep_megamoe_fused": args.lockstep_megamoe_fused,
        "allow_unlocked": args.allow_unlocked,
        "batch_tokens": args.batch_tokens,
        "workload_points_json": args.workload_points_json,
        "l2_warm_residency": args.l2_warm_residency,
        "multi_stream_overlap": args.multi_stream_overlap,
        "deployment_mode": args.deployment_mode,
        "prefill_instances": args.prefill_instances,
        "decode_instances": args.decode_instances,
        "prefill_parallel": args.prefill_parallel,
        "decode_parallel": args.decode_parallel,
        "kv_transfer_mode": args.kv_transfer_mode,
        "arch_override_json": args.arch_override_json,
        "addrstream_path": args.addrstream_path,
        "sim_tuning": sim_tuning_dict if isinstance(sim_tuning_dict, dict) else None,
        "out_dir": args.out_dir or None,
    }
    cfg = resolve_pipeline_config(
        config_path=args.config,
        preset=args.preset,
        modes_str=args.modes,
        framework_mode=args.framework_mode,
        kernel_mode=args.kernel_mode,
        microarch_mode=args.microarch_mode,
        serving_mode=args.serving_mode,
        overrides=overrides,
    )
    wl = cfg.workload
    if args.concurrencies is not None:
        wl.concurrencies = args.concurrencies
    if args.isl is not None:
        wl.isl = args.isl
    if args.osl is not None:
        wl.osl = args.osl
    if args.num_requests is not None:
        wl.num_requests = args.num_requests
    if args.warmup_reqs is not None:
        raw_w = str(args.warmup_reqs).strip().lower()
        if raw_w in ("auto", "none", "-1"):
            wl.warmup_reqs = None
        else:
            wl.warmup_reqs = int(raw_w)
    if args.drain_tail is not None:
        wl.drain_tail = bool(args.drain_tail)
    if args.workload_dist is not None:
        wl.workload_dist = args.workload_dist
    if args.mtp_k is not None:
        wl.mtp_k = args.mtp_k
    if args.mtp_alpha is not None:
        wl.mtp_alpha = args.mtp_alpha
    if args.prefix_hit_rate is not None:
        wl.prefix_hit_rate = args.prefix_hit_rate
    if args.workload_mode is not None:
        wl.workload_mode = args.workload_mode
    if args.qps is not None:
        wl.qps = args.qps
    if args.seed is not None:
        wl.seed = args.seed
    wl.__post_init__()
    return cfg


def _merge_surrogate_disclosures_into_e2e(e2e: E2EPipelineReport, out_dir: str) -> None:
    """Propagate L4 M3 surrogate disclosures emitted in serving results to E2E report."""
    sv_results = (e2e.serving_report or {}).get("results") or []
    extra = []
    for row in sv_results:
        if isinstance(row, dict) and isinstance(row.get("execution_disclosures"), list):
            extra.extend(row["execution_disclosures"])
    if not extra:
        return
    from contracts.execution_disclosure import merge_disclosures, summarize_disclosures

    existing = (e2e.execution_disclosures or {}).get("entries") or []
    merged = merge_disclosures(existing, extra)
    summary = summarize_disclosures(merged)
    summary["stages_disclosed"] = sorted(k for k, v in summary["by_stage"].items() if v > 0)
    if isinstance(e2e.execution_disclosures, dict) and "g3_sensitivity_envelope" in e2e.execution_disclosures:
        summary["g3_sensitivity_envelope"] = e2e.execution_disclosures["g3_sensitivity_envelope"]
    e2e.execution_disclosures = summary
    if out_dir:
        p_e2e = os.path.join(out_dir, "e2e_report.json")
        if os.path.isfile(p_e2e):
            with open(p_e2e, "w", encoding="utf-8") as f:
                json.dump(e2e.to_dict(), f, indent=2, ensure_ascii=False)
                f.write("\n")


def cmd_run(args) -> int:
    cfg = _build_cfg_from_args(args)
    tier = str(getattr(args, "accel_tier", "zero_loss") or "zero_loss").strip().lower()
    prev_tier = os.environ.get("HSIM_ACCEL_TIER")
    prev_en = os.environ.get("HSIM_ENABLE_L4_SURROGATE")
    try:
        if tier == "near_lossless":
            os.environ["HSIM_ACCEL_TIER"] = "near_lossless"
            os.environ["HSIM_ENABLE_L4_SURROGATE"] = "1"
        else:
            os.environ.pop("HSIM_ACCEL_TIER", None)
            os.environ.pop("HSIM_ENABLE_L4_SURROGATE", None)
        orch = HeteroSimOrchestrator(cfg)
        matrix_path = getattr(args, "workload_matrix_json", "") or ""
        if matrix_path:
            with open(matrix_path, "r", encoding="utf-8") as f:
                raw_matrix = json.load(f)
            buckets = raw_matrix.get("buckets", raw_matrix) if isinstance(raw_matrix, dict) else raw_matrix
            e2e = orch.run_matrix(buckets if isinstance(buckets, list) else [], out_dir=cfg.out_dir)
        else:
            e2e = orch.run()
        if tier == "near_lossless":
            _merge_surrogate_disclosures_into_e2e(e2e, cfg.out_dir)
    finally:
        if prev_tier is None:
            os.environ.pop("HSIM_ACCEL_TIER", None)
        else:
            os.environ["HSIM_ACCEL_TIER"] = prev_tier
        if prev_en is None:
            os.environ.pop("HSIM_ENABLE_L4_SURROGATE", None)
        else:
            os.environ["HSIM_ENABLE_L4_SURROGATE"] = prev_en
    sv_rep = ServingMetricsReport.from_dict(e2e.serving_report)
    sv_analysis = analyze_serving_report(sv_rep)
    print(HeteroSimOrchestrator.format_e2e_markdown(e2e, sv_analysis))
    if cfg.out_dir:
        print(f"Artifacts saved to: {cfg.out_dir}")
    return 0


def cmd_compare(args) -> int:
    base_cfg = _build_cfg_from_args(args)
    cfg_a = copy.deepcopy(base_cfg)
    cfg_b = copy.deepcopy(base_cfg)
    cfg_a.modes = parse_modes_string(args.modes_a, base=cfg_a.modes)
    cfg_b.modes = parse_modes_string(args.modes_b, base=cfg_b.modes)
    # Note: CycleKernelOracle cache keys already include (fidelity, no_cal, all_loops, cal_sig),
    # so Run A and Run B safely share base_cfg.cache_json without cross-fidelity contamination.
    if args.out_dir:
        cfg_a.out_dir = os.path.join(args.out_dir, "run_a")
        cfg_b.out_dir = os.path.join(args.out_dir, "run_b")
    else:
        cfg_a.out_dir = ""
        cfg_b.out_dir = ""

    tier = str(getattr(args, "accel_tier", "zero_loss") or "zero_loss").strip().lower()
    prev_tier = os.environ.get("HSIM_ACCEL_TIER")
    prev_en = os.environ.get("HSIM_ENABLE_L4_SURROGATE")
    try:
        if tier == "near_lossless":
            os.environ["HSIM_ACCEL_TIER"] = "near_lossless"
            os.environ["HSIM_ENABLE_L4_SURROGATE"] = "1"
        else:
            os.environ.pop("HSIM_ACCEL_TIER", None)
            os.environ.pop("HSIM_ENABLE_L4_SURROGATE", None)
        rep_a = HeteroSimOrchestrator(cfg_a).run()
        rep_b = HeteroSimOrchestrator(cfg_b).run()
        if tier == "near_lossless":
            _merge_surrogate_disclosures_into_e2e(rep_a, cfg_a.out_dir)
            _merge_surrogate_disclosures_into_e2e(rep_b, cfg_b.out_dir)
    finally:
        if prev_tier is None:
            os.environ.pop("HSIM_ACCEL_TIER", None)
        else:
            os.environ["HSIM_ACCEL_TIER"] = prev_tier
        if prev_en is None:
            os.environ.pop("HSIM_ENABLE_L4_SURROGATE", None)
        else:
            os.environ["HSIM_ENABLE_L4_SURROGATE"] = prev_en
    comp = compare_pipeline_runs(rep_a, rep_b, label_a=args.label_a, label_b=args.label_b)
    md = format_comparison_markdown(comp)
    print(md)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "comparison.json"), "w", encoding="utf-8") as f:
            json.dump(comp, f, indent=2, ensure_ascii=False)
            f.write("\n")
        with open(os.path.join(args.out_dir, "comparison.md"), "w", encoding="utf-8") as f:
            f.write(md)
    return 0


def cmd_benchmark(args) -> int:
    from modules.serving.src import alignment_suite

    suite_argv = [
        "--mode", "heterosim" if args.kernel_mode == "cycle" else "analytic",
        "--fidelity", args.microarch_mode,
        "--serving-mode", args.serving_mode,
        "--axes", args.axes,
        "--threads", str(max(0, int(args.threads))),
        "--out-dir", args.out_dir,
    ]
    if args.no_cal:
        suite_argv.append("--no-cal")
    if args.fast_axis2:
        suite_argv.append("--fast-axis2")
    if args.cache_json:
        suite_argv += ["--cache-json", args.cache_json]
    old_argv = sys.argv
    rc = 0
    try:
        sys.argv = ["alignment_suite"] + suite_argv
        ret = alignment_suite.main()
        if isinstance(ret, int):
            rc = ret
    except SystemExit as exc:
        if isinstance(exc.code, int):
            rc = exc.code
        elif exc.code is not None:
            rc = 1
    finally:
        sys.argv = old_argv
    return rc


def cmd_inspect(args) -> int:
    e2e = E2EPipelineReport.from_json(args.report)
    sv_rep = ServingMetricsReport.from_dict(e2e.serving_report)
    sv_analysis = analyze_serving_report(sv_rep)
    print(HeteroSimOrchestrator.format_e2e_markdown(e2e, sv_analysis))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="HeteroSim-GPU 4-Layer Top-Level Orchestrator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run end-to-end 4-layer simulation with per-module modes")
    _add_common_pipeline_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="Compare two per-module mode combinations")
    _add_common_pipeline_args(p_cmp)
    p_cmp.add_argument("--modes-a", required=True, help="Modes for Run A (e.g. serving=cycle,kernel_isa=fast)")
    p_cmp.add_argument("--modes-b", required=True, help="Modes for Run B (e.g. serving=fast,kernel_isa=fast)")
    p_cmp.add_argument("--label-a", default="Run-A")
    p_cmp.add_argument("--label-b", default="Run-B")
    p_cmp.set_defaults(func=cmd_compare)

    p_bm = sub.add_parser("benchmark", help="Run 8-axis alignment suite (Axis 0 audit + Axis 1-7 physics & blind validation)")
    p_bm.add_argument("--kernel-mode", default="cycle", choices=["cycle", "fast"])
    p_bm.add_argument("--microarch-mode", default="cycle", choices=["cycle", "fast"])
    p_bm.add_argument("--serving-mode", default="cycle", choices=["cycle", "fast"])
    p_bm.add_argument("--axes", default="0,1,2,3,4,5,6,7")
    p_bm.add_argument("--threads", type=int, default=0, help="OpenMP threads per worker (0=auto)")
    p_bm.add_argument("--no-cal", action="store_true")
    p_bm.add_argument("--fast-axis2", action="store_true", help="Truncated Axis 2 smoke check (C=64, OSL=4096; marks Axis 2 SMOKE)")
    p_bm.add_argument("--cache-json", default="")
    p_bm.add_argument("--out-dir", default="runs/alignment_out")
    p_bm.set_defaults(func=cmd_benchmark)

    p_ins = sub.add_parser("inspect", help="Inspect an existing e2e_report.json")
    p_ins.add_argument("report", help="Path to e2e_report.json")
    p_ins.set_defaults(func=cmd_inspect)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
