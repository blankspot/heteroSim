"""tests/test_layer_coverage.py — layer-by-layer comprehensive coverage tests.

Complements the per-module suites (`modules/*/tests`, `orchestrator/tests`) with entry-point
and contract/error-path coverage for every layer:

  L0  contracts            schema validation, error paths, topology/calibration loading
  L1  microarch (python)   CLI, runner/analyzer, compute/memio/cosim error paths
  L1  microarch (C++)      CLI guards, IO/cosim stream error handling, trace file run
  L2  kernel_isa           CLIs, registry/planner/collector/trace-gen/extractor helpers
  L3  framework_graph      CLI, adapter/dryrun/image-extractor helpers
  L4  serving              CLI, alignment-suite helpers/report, legacy CLIs
  OR  orchestrator         CLI run/compare/inspect/benchmark(axis 0), `python -m orchestrator`
  TL  tools                calibrate_io CLI variants + backward-compat shims
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import runpy
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _capture(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*args, **kwargs)
    return rc, buf.getvalue()


# ---------------------------------------------------------------------------
# L0 contracts
# ---------------------------------------------------------------------------
def test_layer0_contracts():
    from contracts import (
        CommOp, ComputeOp, ComputeTrace, FabricMessage, FabricMessageStream,
        IoPerfReport, MemRequest, MemRequestStream, SystemTopology,
        build_system_topology, set_link_failures,
    )
    from contracts.topology import get_arch_spec, load_io_calibration
    from modules.microarch.python.memio import simulate_memio

    t8 = build_system_topology("mi300x", gpus=8)
    assert t8.validate() is t8
    rt = SystemTopology.from_dict(t8.to_dict())
    assert rt.validate() is rt
    assert rt.gpus == t8.gpus and len(rt.links) == len(t8.links) and len(rt.dies) == len(t8.dies)

    def _bad(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        raise AssertionError("expected exception was not raised")

    _bad(lambda: MemRequest(req_id="", bytes=8).validate())
    _bad(lambda: MemRequest(req_id="a", bytes=0).validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, target="nope").validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, kind="nope").validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, count=0).validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, ready_us=-1).validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, coherence="nope").validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, line_bytes=-1).validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, kind="atomic", atomic_op="nope").validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, memory_order="nope").validate())
    _bad(lambda: MemRequest(req_id="a", bytes=8, fence="yes").validate())
    _bad(lambda: FabricMessage(msg_id="m", size_bytes=-1).validate())
    _bad(lambda: FabricMessage(msg_id="m", protocol="nope").validate())
    _bad(lambda: FabricMessage(msg_id="m", ready_us=-1).validate())
    _bad(lambda: CommOp(comm_id="c", collective="nope").validate())
    _bad(lambda: CommOp(comm_id="c", protocol="nope").validate())
    _bad(lambda: MemRequestStream(requests=[{"req_id": "x"}]).validate())
    _bad(lambda: FabricMessageStream(messages=[{"msg_id": "x"}]).validate())
    _bad(lambda: ComputeOp(op_id="").validate())

    # round-trips
    r = MemRequest(req_id="r0", bytes=128, target="remote_gpu", target_gpu=1, kind="atomic",
                   atomic_op="cas", memory_order="seq_cst", fence=True, coherence="moesi")
    assert MemRequest.from_dict(r.to_dict()).to_dict() == r.to_dict()
    m = FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=1024, protocol="rdma",
                      metadata={"rail": 1, "pfc_priority": 3})
    assert FabricMessage.from_dict(m.to_dict()).to_dict() == m.to_dict()
    op = ComputeOp(op_id="op0", m=8, n=8, k=8, precision="fp8", group_id="g", gpu_index=1)
    assert op.effective_flops() == 2 * 8 * 8 * 8
    ComputeTrace(ops=[op]).validate()
    rep = simulate_memio(t8, mem_stream=MemRequestStream(requests=[r], metadata={"coherence_protocol": "moesi"}),
                         fidelity="flow")
    IoPerfReport.from_dict(rep, strict=True)
    from contracts.schemas import SCHEMA_VERSION
    _bad(lambda: IoPerfReport.from_dict({"total_us": -1.0, "schema_version": SCHEMA_VERSION},
                                        strict=True).validate())

    # topology variants / calibration loading
    t_noscale = build_system_topology("mi300x", gpus=2, include_scale_out=False)
    assert t_noscale.nodes == 1 and not t_noscale.dies_by_kind("switch")
    t_rail = build_system_topology("mi355x", gpus=16, nodes=2, gpus_per_node=8, nics_per_gpu=2)
    assert len(t_rail.dies_by_kind("nic")) == 32
    t_nocal = build_system_topology("mi300x", gpus=2, no_io_cal=True)
    assert t_nocal.metadata["io_calibration"]["status"] == "disabled"
    cal = load_io_calibration()
    assert cal["_meta"]["status"] in ("loaded", "missing_default") and isinstance(cal["_meta"]["sha256"], str)
    assert load_io_calibration(enabled=False)["_meta"]["status"] == "disabled"
    _bad(lambda: load_io_calibration(os.path.join(REPO_ROOT, "nope_cal.json")), FileNotFoundError)
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("{not json")
        _bad(lambda: load_io_calibration(bad))
        bad2 = os.path.join(td, "bad2.json")
        with open(bad2, "w", encoding="utf-8") as f:
            json.dump({"arch": {"mi300x": {"xgmi_raw_gbs": -1}}}, f)
        _bad(lambda: load_io_calibration(bad2))
    spec = get_arch_spec("mi355x")
    assert spec["clock_ghz"] > 0 and spec["xgmi_raw_gbs"] > 0
    # link failure marking / clearing
    xg = [ln.id for ln in t8.links if ln.kind == "xgmi"][:2]
    set_link_failures(t8, xg)
    assert all(ln.metadata.get("failed") for ln in t8.links if ln.id in xg)
    set_link_failures(t8, [], clear=True)
    assert not any(ln.metadata.get("failed") for ln in t8.links)
    assert t8.metadata["failed_links"] == []
    print("PASS [layer0_contracts]: schema validation/error paths, round-trips, topology + calibration loading")


# ---------------------------------------------------------------------------
# L1 microarch (python)
# ---------------------------------------------------------------------------
def test_layer1_microarch_python():
    from contracts import (
        ComputeOp, ComputeTrace, FabricMessage, FabricMessageStream, MemRequest,
        MemRequestStream, build_system_topology,
    )
    from modules.microarch.python import cli as micro_cli
    from modules.microarch.python.compute import run_compute_trace
    from modules.microarch.python.cosim import (
        build_cosim_trace, format_cosim_markdown, simulate_cosim, tasks_from_compute_trace,
    )
    from modules.microarch.python.memio import find_cpp_io_binary, simulate_memio
    from modules.microarch.python.runner import MicroarchRunner, TraceJob, find_binary

    t8 = build_system_topology("mi300x", gpus=8)

    def _bad(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        raise AssertionError("expected exception was not raised")

    # compute submodule (groups / die subsets / explicit durations)
    tr = ComputeTrace(ops=[
        ComputeOp(op_id="g0", m=1024, n=1024, k=1024, precision="fp8", gpu_index=0),
        ComputeOp(op_id="g1", m=1024, n=1024, k=1024, precision="fp8", gpu_index=1),
        ComputeOp(op_id="c0", op_type="custom", flops=1e12, precision="bf16", group_id="grp"),
        ComputeOp(op_id="c1", op_type="glue", duration_us=3.5, gpu_index=0),
    ])
    res = run_compute_trace(tr, t8)
    assert res["ops"] and res["total_us"] > 0
    tasks = tasks_from_compute_trace(tr, t8)
    assert tasks and all("task_id" in t for t in tasks)

    # memio error paths + fallback + snoop protocol + cpp backend guard
    fs = FabricMessageStream(messages=[FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1,
                                                     size_bytes=65536, protocol="xgmi")])
    _bad(lambda: simulate_memio(t8, fabric_stream=fs, fidelity="bogus"))
    _bad(lambda: simulate_memio(t8, fabric_stream=fs, backend="bogus"))
    _bad(lambda: simulate_memio(t8, mem_stream=MemRequestStream(requests=[
        MemRequest(req_id="r", bytes=128)], metadata={"coherence_protocol": "mesi"}), coherence="bogus"))
    _bad(lambda: simulate_memio(t8, mem_stream=MemRequestStream(requests=[
        MemRequest(req_id="r", bytes=128)], metadata={"memory_model": "bogus"})))
    cpp_bin = find_cpp_io_binary()
    if cpp_bin:
        cp = simulate_memio(t8, fabric_stream=fs, fidelity="packet", backend="cpp", cpp_bin=cpp_bin)
        assert cp["metadata"]["engine"] == "cpp"
    else:
        _bad(lambda: simulate_memio(t8, fabric_stream=fs, backend="cpp", cpp_bin="/nonexistent/bin"),
             FileNotFoundError)
    fb = simulate_memio(t8, fabric_stream=fs, fidelity="packet", max_packets=4)
    assert fb["metadata"]["packet_mode_fallback"] and fb["metadata"]["packet_mode_fallback_info"]
    sn = simulate_memio(t8, mem_stream=MemRequestStream(requests=[
        MemRequest(req_id="s0", bytes=128, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0",
                   metadata={"address": 0x20000}),
        MemRequest(req_id="s1", bytes=128, target="remote_gpu", target_gpu=0, kind="write", source_gpu=1,
                   source_die="gpu1-xcd0", metadata={"address": 0x20000}),
    ], metadata={"coherence_protocol": "snoop"}), fidelity="flow")
    assert sn["metadata"]["coherence"]["snoop_broadcasts"] > 0

    # cosim error paths / markdown / python fallback note
    _bad(lambda: simulate_cosim(t8, fabric_stream=fs, flow_launch="bogus"))
    _bad(lambda: simulate_cosim(t8, fabric_stream=fs, clock="bogus"))
    _bad(lambda: simulate_cosim(t8, fabric_stream=fs, fabric_fidelity="bogus"))
    _bad(lambda: simulate_cosim(t8, compute_tasks=[{"task_id": "t", "gpu": 0, "duration_us": 1.0,
                                                    "depends_on": ["missing"]}], flow_launch="manual"))
    if not cpp_bin:
        _bad(lambda: simulate_cosim(t8, fabric_stream=fs, backend="cpp", cpp_bin="/nonexistent/bin"),
             FileNotFoundError)
    r = simulate_cosim(t8, compute_tasks=[{"task_id": "t0", "gpu": 0, "duration_us": 10.0,
                                           "wait_flows": ["msg:m0"]}],
                       fabric_stream=fs, flow_launch="manual", clock="cycle", backend="python")
    md = format_cosim_markdown(r)
    assert "Scoreboard" in md and "Tasks" in md and "Flows" in md
    trace = build_cosim_trace(t8, fabric_stream=fs, compute_tasks=[], clock="us")
    assert trace["params"]["clock"] == "us" and trace["schema_version"]

    # runner / CLI (needs the compiled binary)
    bin_path = find_binary("cpu") or find_cpp_io_binary()
    if bin_path:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "metrics.json")
            md_path = os.path.join(td, "report.md")
            rc, txt = _capture(micro_cli.main, [
                "--mode", "fast", "--arch", "toy", "--workload", "attn", "--bin", bin_path,
                "--threads", "2", "--out", out, "--analyze", "--report-md", md_path,
            ])
            assert rc == 0 and os.path.isfile(out) and os.path.isfile(md_path)
            with open(out, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            assert metrics["cycles"] > 0
            rc2, txt2 = _capture(micro_cli.main, [
                "--mode", "fast", "--arch", "toy", "--workload", "attn", "--bin", bin_path,
                "--threads", "2", "--compare-modes",
            ])
            assert rc2 == 0 and "cycle" in txt2.lower()
        runner = MicroarchRunner(bin_path=bin_path, backend="cpu", threads=2)
        job = TraceJob(arch="toy", mode="fast", workload="attn", backend="cpu", threads=2)
        m = runner.run(job, include_raw_stdout=True)
        assert m.cycles > 0 and isinstance(runner.build_command(job), list)
    else:
        print("SKIP [layer1_microarch_python]: heterosim_cpu binary not found (runner/CLI part)")
    print("PASS [layer1_microarch_python]: compute/memio/cosim error paths, snoop, packet fallback, runner + CLI")


# ---------------------------------------------------------------------------
# L1 microarch (C++ engine CLI guards)
# ---------------------------------------------------------------------------
def test_layer1_cpp_engine():
    from modules.microarch.python.memio import find_cpp_io_binary
    import subprocess
    bin_path = find_cpp_io_binary()
    if not bin_path:
        print("SKIP [layer1_cpp_engine]: binary not found")
        return
    p = subprocess.run([bin_path, "--help"], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "--fabric-feedback" in p.stdout and "--cosim-stream" in p.stdout
    p = subprocess.run([bin_path, "--io-fidelity", "bogus", "--io-stream", "nope.json"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode != 0 and "io-fidelity" in (p.stderr + p.stdout)
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("{oops")
        p = subprocess.run([bin_path, "--io-stream", bad], capture_output=True, text=True, timeout=60)
        assert p.returncode != 0 and "invalid IO trace JSON" in (p.stderr + p.stdout)
        p = subprocess.run([bin_path, "--cosim-stream", bad], capture_output=True, text=True, timeout=60)
        assert p.returncode != 0 and "invalid co-sim trace JSON" in (p.stderr + p.stdout)
        p = subprocess.run([bin_path, "--arch", "bogus-arch"], capture_output=True, text=True, timeout=60)
        assert p.returncode != 0
        # trace-file run (.htr) through the CLI
        htr = os.path.join(td, "tiny.htr")
        with open(htr, "w", encoding="utf-8") as f:
            f.write("WG gpu=0\n  WAVE\n    LD 0x100000 1 0 -1 -1\n    WAITCNT 0 -1\n    EXIT\n  ENDWAVE\nENDWG\n")
        p = subprocess.run([bin_path, "--backend", "cpu", "--arch", "toy", "--trace", htr, "--threads", "2"],
                           capture_output=True, text=True, timeout=300)
        assert p.returncode == 0 and "sim cycles" in p.stdout
    print("PASS [layer1_cpp_engine]: help/flags, IO+cosim JSON guards, arch guard, .htr trace run")


# ---------------------------------------------------------------------------
# L2 kernel_isa
# ---------------------------------------------------------------------------
def test_layer2_kernel_isa():
    import argparse
    import ast
    from modules.kernel_isa import L2IoEngine
    from modules.kernel_isa import cli as kernel_cli
    from modules.kernel_isa import io_cli
    from modules.kernel_isa.src import co_collector, gpu_registry, isa_extractor, trace_gen
    from modules.kernel_isa.src.resource_planner import (
        _env_float, _env_int, detect_host_resources, plan_simulation_resources,
    )

    # io_cli (json + out-dir + autotune objective)
    with tempfile.TemporaryDirectory() as td:
        rc, txt = _capture(io_cli.main, [
            "--arch", "mi300x", "--gpus", "8", "--collective", "allreduce", "--bytes", "64K",
            "--algo", "autotune", "--objective", "energy", "--no-autotune-cache", "--json",
            "--out-dir", td,
        ])
        assert rc == 0
        payload = json.loads(txt[txt.index("{"):])
        assert payload["metadata"]["autotune"]["objective"] == "energy"
        assert os.path.isfile(os.path.join(td, "io_report.json")) and os.path.isfile(os.path.join(td, "io_report.md"))
        rc, txt = _capture(io_cli.main, ["--arch", "mi300x", "--gpus", "8", "--collective", "alltoall",
                                         "--bytes", "4096", "--topk", "4"])
        assert rc == 0 and "Collective / Algo" in txt
    assert io_cli._parse_bytes("4K") == 4096 and io_cli._parse_bytes("2M") == 2 * 1024 * 1024

    # review H-2 regression: autotune cache key must include the full plan fingerprint
    from modules.kernel_isa.src.l2_io import engine as l2_engine_mod
    l2_engine_mod._AUTOTUNE_CACHE.clear()
    e8 = L2IoEngine(arch="mi300x", gpus=8)
    sr_a = e8.evaluate("sendrecv", 65536, participants=[0, 1],
                       metadata={"src_gpu": 0, "dst_gpu": 1}, autotune=True)
    l2_engine_mod._AUTOTUNE_CACHE.clear()
    sr_b = e8.evaluate("sendrecv", 65536, participants=[0, 1],
                       metadata={"src_gpu": 1, "dst_gpu": 0}, autotune=True)
    at_a, at_b = sr_a["metadata"]["autotune"], sr_b["metadata"]["autotune"]
    assert at_a["cache_key"] != at_b["cache_key"] and at_a["plan_digest"] != at_b["plan_digest"]
    l2_engine_mod._AUTOTUNE_CACHE.clear()
    bc_a = e8.evaluate("broadcast", 65536, participants=[0, 1, 2, 3], metadata={"root_gpu": 0}, autotune=True)
    l2_engine_mod._AUTOTUNE_CACHE.clear()
    bc_b = e8.evaluate("broadcast", 65536, participants=[0, 1, 2, 3], metadata={"root_gpu": 3}, autotune=True)
    assert bc_a["metadata"]["autotune"]["cache_key"] != bc_b["metadata"]["autotune"]["cache_key"]
    assert isinstance(at_a.get("errors"), list) and at_a.get("cache_write_error", "") == ""

    # kernel_isa standalone CLI (fast analytic + extended/full + listing flags)
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "kernel.json")
        md = os.path.join(td, "kernel.md")
        rc, txt = _capture(kernel_cli.main, ["--mode", "fast", "--gpu", "mi355x", "--out", out,
                                             "--analyze", "--report-md", md])
        assert rc == 0 and os.path.isfile(out) and os.path.isfile(md)
        assert os.path.isfile(os.path.splitext(out)[0] + "_analysis.json")
        rc_ext, txt_ext = _capture(kernel_cli.main, ["--mode", "fast", "--gpu", "mi300x", "--suite", "extended"])
        assert rc_ext == 0 and len(json.loads(txt_ext)["records"]) == 9
        rc_both, txt_both = _capture(kernel_cli.main, ["--list-operators", "--list-backends", "--gpu", "mi355x"])
        both_obj = json.loads(txt_both)
        assert rc_both == 0 and isinstance(both_obj.get("operators"), list) and isinstance(both_obj.get("backends"), list)

    # layer_probe end-to-end (fast + optional L1 heterosim_cpu sample when binary exists)
    from modules.framework_graph import build_framework_bundle
    from modules.kernel_isa.src.layer_probe import run_layer_probe
    with tempfile.TemporaryDirectory() as td:
        bpath = os.path.join(td, "bundle.json")
        bundle = build_framework_bundle(
            profile="sglang",
            model="deepseek-r1-671b",
            gpu="mi355x",
            parallel="ep8",
            mode="fast",
        )
        bundle.to_json(bpath)
        probe_fast = run_layer_probe(bpath, l2_mode="fast", l1_mode="fast", isl=2048, osl=512, concurrency=8)
        assert probe_fast["l1_summary"]["peak_tflops"] >= 5000.0
        assert probe_fast["l1_summary"]["eff_hbm_gbs"] >= 6000.0
        assert len(probe_fast["l2_summary"]["operators"]) >= 6
        from modules.microarch.python.runner import find_binary
        if find_binary(backend="cpu") and os.path.isfile(find_binary(backend="cpu")):
            probe_cyc = run_layer_probe(bpath, l2_mode="cycle", l1_mode="fast", isl=2048, osl=512, concurrency=8, threads=2)
            assert probe_cyc["l1_summary"]["telemetry_source"] == "heterosim_cpu"
            assert probe_cyc["l1_summary"]["cycle_hw_counters"] is not None
            assert probe_cyc["l1_summary"]["cycle_hw_counters"]["cycles"] > 0

        # L2/L1 CFG inspector (static gfx942/gfx950 + L1 cycle overlay)
        from modules.kernel_isa import extract_kernel_cfg
        cfg_static = extract_kernel_cfg("gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co", loop_iters=4)
        assert cfg_static["metadata"]["cfg_blocks"] >= 3
        assert cfg_static["metadata"]["total_insts"] > 100
        assert len(cfg_static["edges"]) >= cfg_static["metadata"]["cfg_blocks"] - 1
        assert cfg_static["htr_preview"]["total_lines"] > 20
        if find_binary(backend="cpu") and os.path.isfile(find_binary(backend="cpu")):
            cfg_l1 = extract_kernel_cfg(
                "fmoe_stage1_fp8_128x128_pf3.co",
                loop_iters=4,
                run_l1_sim=True,
                arch="mi300x",
                fidelity="cycle",
                ctas=2,
                threads=2,
                out_dir=td,
            )
            assert cfg_l1["l1_overlay"] is not None
            assert cfg_l1["l1_overlay"]["cycles"] > 0
            assert cfg_l1["l1_overlay"]["sqc_hit_pct"] > 0
            assert os.path.isfile(os.path.join(td, "cfg_graph.json"))
            assert os.path.isfile(os.path.join(td, "cfg_trace.htr"))

    # gpu_registry
    g = gpu_registry.get_gpu_config("mi300x", 4)
    assert g["num_gpus"] == 4 and g["name_key"] == "mi300x"
    assert gpu_registry.get_gpu_config("mi350x")["name"] == "AMD Instinct MI350X"
    try:
        gpu_registry.get_gpu_config("nope")
        raise AssertionError("unknown GPU preset must raise")
    except KeyError:
        pass
    assert isinstance(gpu_registry.resolve_co_path("missing.co"), str)
    assert gpu_registry.load_e2e_cal("", no_cal=True)["enabled"] is False
    ctas, tiles = gpu_registry.compute_moe_stage1_ctas(8, 4, 512, 128)
    assert ctas > 0 and tiles >= 1
    try:
        gpu_registry.compute_moe_stage1_ctas(8, 4, 512, 128, co_name="fmoe_g1u0_fp8.co")
        raise AssertionError("non-g1u1 kernel with fused gate/up must raise")
    except ValueError:
        pass
    assert gpu_registry._infer_co_precision("a8w8_gemm.co") == "fp8"
    assert gpu_registry._infer_co_precision("gemm_f4.co") == "fp4"
    assert gpu_registry._infer_co_precision("plain.co") == "bf16"
    manifest = gpu_registry.default_manifest_path()
    if os.path.isfile(manifest):
        gg = gpu_registry.get_gpu_config("mi300x")
        with contextlib.redirect_stdout(io.StringIO()):
            gpu_registry.apply_manifest_to_gpu(gg, manifest, roles=("gemm_fp8",), allow_mismatch=True, verbose=False)

    # resource planner
    host = detect_host_resources()
    assert "detected_cpus" in host and "total_mem_gb" in host
    plan = plan_simulation_resources(threads_override=2, workers_override=1, mem_budget_gb_override=8.0,
                                     fidelity="cycle", cpus_override=4, avail_mem_gb_override=6.0,
                                     total_mem_gb_override=8.0)
    assert plan.threads_per_sim == 2 and plan.worker_concurrency == 1 and plan.mem_known
    assert plan.target_total_threads == 2 and "w×" in plan.summary_str()
    assert plan.to_dict()["target_total_threads"] == 2
    plan2 = plan_simulation_resources(cpus_override=16, avail_mem_gb_override=32.0, total_mem_gb_override=64.0)
    assert plan2.worker_concurrency >= 1 and plan2.threads_per_sim >= 1
    os.environ["HETEROSIM_THREADS"] = "3"
    os.environ["HETEROSIM_WORKERS"] = "2"
    try:
        plan3 = plan_simulation_resources(cpus_override=16, avail_mem_gb_override=32.0, total_mem_gb_override=64.0)
        assert plan3.threads_per_sim == 3 and plan3.worker_concurrency == 2
    finally:
        os.environ.pop("HETEROSIM_THREADS", None)
        os.environ.pop("HETEROSIM_WORKERS", None)
    assert _env_int("HETEROSIM_MISSING", 7) == 7 and _env_float("HETEROSIM_MISSING", 1.5) == 1.5

    # offline .co collector (pure helpers)
    assert co_collector.normalize_arch("  GFX942 ") == "gfx942"
    assert co_collector.detect_co_arch("/nonexistent/file.co") == "gfx942"
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "kernel_gfx950_fp8_128x128.co")
        with open(p, "wb") as f:
            f.write(b"\x00" * 128)
        assert co_collector.detect_co_arch(p) == "gfx950"
        info = co_collector.classify_co(p)
        assert info["precision"] == "fp8" and info["tile_bm"] == 128
    assert co_collector.role_constraint_violations({"arch": "gfx942", "role": "unknown"}) == []
    assert co_collector.role_constraint_violations({"arch": "gfx942", "role": "gemm_fp8", "precision": "bf16"})
    assert co_collector.check_role_constraints({"arch": "gfx942", "role": "gemm_fp8", "precision": "fp8"})
    kernels = [
        {"arch": "gfx942", "role": "gemm_fp8", "filename": "a_fp8_blockscale.co", "precision": "fp8",
         "audit": {"ok": True, "unk_opcodes": 0, "mfma_static": 8}},
        {"arch": "gfx942", "role": "gemm_fp8", "filename": "b_fp8.co", "precision": "fp8",
         "audit": {"ok": True, "unk_opcodes": 0, "mfma_static": 4}},
        {"arch": "gfx942", "role": "gemm_fp8", "filename": "bad.co", "precision": "fp8",
         "audit": {"ok": False, "unk_opcodes": 3, "mfma_static": 9}},
    ]
    best = co_collector.select_best_by_role(kernels, "gfx942")
    assert best["gemm_fp8"]["filename"] == "a_fp8_blockscale.co"

    # trace generator
    assert trace_gen.map_mfma_idx("v_mfma_f32_16x16x32_fp8") == 5
    assert trace_gen.map_mfma_idx("v_mfma_f32_16x16x16_bf16") == 3
    assert trace_gen.map_mfma_idx("v_mfma_f32_16x16x4_f32") == 7
    assert trace_gen.extract_mem_mods("sc0 sc1 nt") == "sc0 sc1 nt"
    with tempfile.TemporaryDirectory() as td:
        asm = os.path.join(td, "k.s")
        with open(asm, "w", encoding="utf-8") as f:
            f.write("\n".join([
                "s_barrier",
                "buffer_load_dwordx4 v[0:3], s[4:7], 0 offen",
                "s_waitcnt vmcnt(0) lgkmcnt(0)",
                "ds_read_b128 v[4:7] offset:0",
                "v_mfma_f32_16x16x32_fp8 a[0:3], v[0:1], v[2:3], a[0:3]",
                "global_store_dwordx4 v[8:11], v[0:3], s[8:11] sc1 nt",
                "buffer_atomic_add_f32 v12, s[16:19], 0 glc",
                "s_endpgm",
            ]) + "\n")
        ops = trace_gen.parse_asm_to_ops(asm)
        assert ops and any(o[0] == "MFMA" for o in ops) and any(o[0] == "BARRIER" for o in ops)
        out = os.path.join(td, "conv.htr")
        args = argparse.Namespace(asm=asm, out=out, gpus=1, ctas=2, waves=2, repeat=2, mfma=5,
                                  op="fmha", kv=4)
        with contextlib.redirect_stdout(io.StringIO()):
            trace_gen.emit_from_asm(args)
        assert os.path.isfile(out) and "WG gpu=0" in open(out, encoding="utf-8").read()
        for op in ("fmha", "gemm", "moe"):
            pth = os.path.join(td, f"{op}.htr")
            with contextlib.redirect_stdout(io.StringIO()):
                trace_gen.emit_parametric(argparse.Namespace(asm="", out=pth, gpus=2, ctas=4, waves=2,
                                                             repeat=2, mfma=5, op=op, kv=4))
            assert os.path.isfile(pth)
        old_argv = sys.argv
        try:
            sys.argv = ["aiter_trace_gen.py", "--op", "gemm", "--gpus", "1", "--ctas", "2", "--waves", "1",
                        "--kv", "2", "-o", os.path.join(td, "cli.htr")]
            with contextlib.redirect_stdout(io.StringIO()):
                trace_gen.main()
        finally:
            sys.argv = old_argv
        assert os.path.isfile(os.path.join(td, "cli.htr"))

    # ISA extractor helpers + rocprofv3 ingestion (CSV variants)
    assert isa_extractor.map_reg("v", 3) == 3 and isa_extractor.map_reg("a", 1) == 257
    assert isa_extractor.map_reg("s", 4) == 516
    assert isa_extractor.extract_regs("v[0:3], s[4:7], a12") == [0, 512 + 4, 256 + 12]
    assert isa_extractor.vmem_nlines("buffer_load_dwordx4") == 8
    assert isa_extractor.vmem_nlines("global_load_dword") == 2
    assert isa_extractor.parse_cache_mods("sc1 nt glc") == ["sc0", "sc1", "nt"]
    assert isa_extractor.extract_srd_and_offset("v0, s[8:11], offset:64") == (2, 64)
    assert isa_extractor.decode_sopp_branch_target(100, 0x0002) == 100 + 4 + 2 * 4
    assert isa_extractor.decode_sopp_branch_target(100, 0xFFFE) == 100 + 4 - 2 * 4
    assert isa_extractor._parse_agent_gpu("Agent 3") == 3 and isa_extractor._parse_agent_gpu(5) == 5
    assert isa_extractor.load_rocprofv3_data("/nonexistent")["kernel_meta"] == {}
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "run_kernel_trace.csv"), "w", encoding="utf-8") as f:
            f.write("kernel_name,grid_size_x,grid_size_y,grid_size_z,workgroup_size_x,"
                    "start_timestamp,end_timestamp,vgpr_count,accum_vgpr_count,lds_block_size\n")
            f.write("gemm_kernel,256,1,1,256,1000,5000,32,16,4096\n")
        with open(os.path.join(td, "run_memory_allocation_trace.csv"), "w", encoding="utf-8") as f:
            f.write("operation,address,allocation_size,agent_id\n")
            f.write("alloc,0x1000,65536,Agent 0\nfree,0x1000,65536,Agent 0\nalloc,0x2000,131072,Agent 1\n")
        with open(os.path.join(td, "run_memory_copy_trace.csv"), "w", encoding="utf-8") as f:
            f.write("direction,source_agent_id,destination_agent_id,bytes\n")
            f.write("DeviceToHost,Agent 0,Agent 1,4096\n")
        with open(os.path.join(td, "dyn_addrs.csv"), "w", encoding="utf-8") as f:
            f.write("cta,wave,addr\n0,0,0x1000\n1,0,0x2000\n")
        res = isa_extractor.load_rocprofv3_data(td)
        assert res["kernel_meta"]["kernel_name"] == "gemm_kernel" and res["kernel_meta"]["ctas"] > 0
        assert len(res["allocations"]) == 1 and res["mem_copies"][0]["bytes"] == 4096
        assert (0, 0) in res["dyn_addrs"] and len(res["sources"]) == 4
        cal_file = os.path.join(td, "cal.json")
        with open(cal_file, "w", encoding="utf-8") as f:
            json.dump({"extractor": {"early_exit_prob": 0.2}}, f)
        assert isa_extractor.load_extractor_cal(cal_file)["early_exit_prob"] == 0.2
        assert isa_extractor.load_extractor_cal("")["early_exit_prob"] == 0.05
    print("PASS [layer2_kernel_isa]: io_cli/kernel CLI, registry, resource planner, co collector, trace-gen, extractor")


# ---------------------------------------------------------------------------
# L3 framework_graph
# ---------------------------------------------------------------------------
def test_layer3_framework_graph():
    import ast
    from modules.framework_graph import cli as fw_cli
    from modules.framework_graph.src import adapter, dryrun_tracer, image_extractor

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "bundle.json")
        md = os.path.join(td, "bundle.md")
        rc, txt = _capture(fw_cli.main, [
            "--mode", "fast", "--profile", "inferencex_dsr1_mi300x_sglang_v0519",
            "--model", "deepseek-r1-671b", "--gpu", "mi300x", "--parallel", "ep8",
            "--out", out, "--analyze", "--report-md", md,
        ])
        assert rc == 0 and os.path.isfile(out) and os.path.isfile(md)
        with open(out, "r", encoding="utf-8") as f:
            bundle = json.load(f)
        assert bundle["mode"] == "fast" and bundle["framework"] == "sglang" and bundle["gpu"] == "mi300x"
        assert bundle["model_spec"]["H"] > 0 and bundle["hbm_budget"]["max_tokens_per_gpu"] > 0
        assert bundle["execution_graph"]["topology"]["world_size"] >= 1

    rc, txt = _capture(fw_cli.main, ["--audit-profiles"])
    audit = json.loads(txt)
    assert rc == (0 if audit["passed"] else 1) and isinstance(audit.get("profiles", audit.get("cases", [])), list)

    # adapter helpers
    spec = adapter.load_model_spec("deepseek-r1-671b")
    assert spec["H"] > 0 and spec["attn_type"] in ("mla", "gqa")
    spec_fp4 = adapter.load_model_spec("deepseek-r1-671b", precision="fp4", kv_dtype="fp8")
    assert spec_fp4["weight_precision"] == "fp4" and spec_fp4["kv_dtype_bytes"] == 1.0
    try:
        adapter.load_model_spec("no-such-model")
        raise AssertionError("unknown model must raise")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as td:
        cfg = os.path.join(td, "config.json")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"hidden_size": 2048, "num_hidden_layers": 8, "num_attention_heads": 16,
                       "num_key_value_heads": 2, "intermediate_size": 8192, "n_routed_experts": 16,
                       "num_experts_per_tok": 2, "kv_lora_rank": 512, "q_lora_rank": 1536,
                       "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
                       "vocab_size": 32000, "architectures": ["TinyForCausalLM"],
                       "num_nextn_predict_layers": 1}, f)
        hf = adapter.load_model_spec(cfg, precision="fp8", kv_dtype="bf16")
        assert hf["attn_type"] == "mla" and hf["moe_layers"] > 0 and hf["mtp_has_eh_proj"]
    for par in ("tp8", "ep8", "tp1"):
        topo = adapter.resolve_parallel_topology(par, num_gpus=8)
        assert topo["attn_tp_size"] >= 1 and topo["ep_size"] >= 1
    topo_dp = adapter.resolve_parallel_topology("dp8_ep8", num_gpus=8)
    assert topo_dp["dp_size"] >= 1
    prof = adapter.load_framework_profile("sglang")
    assert "framework" in prof or "hip_graph_mode" in prof
    try:
        adapter.load_framework_profile("nope-framework")
        raise AssertionError("unknown framework profile must raise")
    except ValueError:
        pass
    assert adapter.pad_to_hip_graph_bucket(5, [1, 4, 8]) == 8
    assert adapter.pad_to_hip_graph_bucket(9, [1, 4, 8]) is None
    assert adapter.pad_to_hip_graph_bucket(5, []) == 5
    assert adapter.estimate_hip_graph_workspace_gb({"hip_graph_mode": "none"}) == 0.0
    assert adapter.estimate_hip_graph_workspace_gb(
        {"hip_graph_mode": "full_decode_only", "hip_graph_buckets": list(range(16))}) > 0.0
    assert adapter.estimate_spec_draft_weight_gb(spec, {"spec_algorithm": "none"}) == 0.0
    assert adapter.estimate_spec_draft_weight_gb(spec, {"spec_algorithm": "nextn"},
                                                 {"attn_tp_size": 1, "ep_size": 8, "moe_tp_size": 1}) >= 0.0
    p2, diag = adapter.calibrate_profile_from_rocprofv3_with_diag(dict(prof), "/nonexistent.csv")
    assert diag["applied"] is False and isinstance(p2, dict)

    # dryrun tracer (model-spec driven graph, both frameworks)
    g = dryrun_tracer.build_graph_from_model_spec(spec, framework="sglang", parallel="ep8")
    assert isinstance(g, (dict, list)) or hasattr(g, "ops")
    g2 = dryrun_tracer.build_graph_from_model_spec(spec, framework="vllm", parallel="tp8")
    assert g2 is not None

    # image extractor helpers
    assert image_extractor._safe_literal(ast.parse("1", mode="eval").body) == 1
    assert image_extractor._safe_literal(ast.parse("[1, 2]", mode="eval").body) == [1, 2]
    assert image_extractor._safe_literal(ast.parse("some_call(1)", mode="eval").body) is None
    sb = image_extractor._generate_sglang_graph_buckets(64)
    vb = image_extractor._generate_vllm_graph_buckets(64)
    assert sb[0] == 1 and sb[-1] == 64 and vb[-1] == 64 and len(sb) >= 4 and len(vb) >= 4
    assert image_extractor._truthy("Yes") and not image_extractor._truthy("0")
    out, prov = {}, {}
    image_extractor.apply_env_overlay(out, prov, {
        "SGLANG_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MLA": "true", "VLLM_ALL2ALL_BACKEND": "MORI",
        "SGLANG_DISABLE_CUDAGRAPH": "1", "VLLM_USE_V2_MODEL_RUNNER": "true",
    })
    assert out["use_aiter"] is True and out["moe_a2a_backend"] == "mori" and out["hip_graph_mode"] == "none"
    ov, pv, env = image_extractor.parse_launch_command(
        "SGLANG_USE_AITER=1 python3 -m sglang.launch_server --model-path /m --tp 8 --enable-torch-compile")
    assert env.get("SGLANG_USE_AITER") == "1" and isinstance(ov, dict) and isinstance(pv, dict)
    ov2, _, env2 = image_extractor.parse_launch_command(
        "VLLM_ROCM_USE_AITER=1 vllm serve /m --tensor-parallel-size 8 --enable-torch-compile")
    assert env2.get("VLLM_ROCM_USE_AITER") == "1" and isinstance(ov2, dict)
    assert image_extractor.parse_launch_command("") == ({}, {}, {})
    assert image_extractor._detect_framework_name(launch_cmd="vllm serve x") == "vllm"
    assert image_extractor._detect_framework_name(launch_cmd="python -m sglang.launch_server") == "sglang"
    with tempfile.TemporaryDirectory() as td:
        py = os.path.join(td, "mod.py")
        with open(py, "w", encoding="utf-8") as f:
            f.write("CONST_A = 4\nPATTERNS = ['a', 'b']\nclass Cfg:\n    x = 1\n    y = -2\n")
        cd = image_extractor._extract_class_defaults(py, ["Cfg"])
        mc = image_extractor._extract_module_constants_and_patterns(py)
        assert isinstance(cd, dict) and isinstance(mc, dict)
    print("PASS [layer3_framework_graph]: CLI + profile audit, adapter/dryrun/image-extractor helpers")


# ---------------------------------------------------------------------------
# L4 serving
# ---------------------------------------------------------------------------
def test_layer4_serving():
    from modules.serving import cli as sv_cli
    from modules.serving.src import alignment_suite, legacy_des_cli, legacy_e2e_sim
    from modules.microarch.python.memio import find_cpp_io_binary

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "serving.json")
        md = os.path.join(td, "serving.md")
        rc, txt = _capture(sv_cli.main, [
            "--mode", "fast", "--oracle-mode", "fast", "--gpu", "mi300x", "--parallel", "ep8",
            "--concurrencies", "1", "--num-requests", "4", "--isl", "1024", "--osl", "64",
            "--out", out, "--analyze", "--report-md", md,
        ])
        assert rc == 0 and os.path.isfile(out) and os.path.isfile(md)
        rc, txt = _capture(sv_cli.main, [
            "--mode", "fast", "--oracle-mode", "fast", "--gpu", "mi300x", "--parallel", "ep8",
            "--concurrencies", "1", "--num-requests", "4", "--isl", "1024", "--osl", "64",
            "--compare-modes",
        ])
        assert rc == 0 and "cycle" in txt.lower()

    assert alignment_suite._pct_err(110.0, 100.0) == 10.0 and alignment_suite._pct_err(1.0, 0) == 0.0
    assert alignment_suite._vals_match(True, 1) and alignment_suite._vals_match(1.0, 1)
    assert alignment_suite._vals_match(["A", "b"], ["a", "B"]) and not alignment_suite._vals_match(1, 2)
    pts = [(100.0, 10.0), (50.0, 20.0), (10.0, 40.0)]
    assert alignment_suite._interp_pareto_at_interactivity(pts, 200.0) == 10.0
    assert alignment_suite._interp_pareto_at_interactivity(pts, 1.0) == 40.0
    mid = alignment_suite._interp_pareto_at_interactivity(pts, 75.0)
    assert 10.0 < mid < 20.0
    a0 = alignment_suite.run_axis0_launch_audit()
    assert a0["axis"] and isinstance(a0["cases"], list) and a0["cases"]
    with tempfile.TemporaryDirectory() as td:
        md = os.path.join(td, "align.md")
        rep = {
            "mode": "analytic", "elapsed_s": 1.25, "oracle_sim_calls": 0,
            "selected_axes": [0], "overall_accuracy_ok": False,
            "axis0": a0,
            "axis1": {"status": "SKIPPED"}, "axis2": {"status": "SKIPPED"},
            "axis3": {"status": "SKIPPED"}, "axis4": {"status": "SKIPPED"},
            "axis5": {"status": "SKIPPED"}, "axis6": {"status": "SKIPPED"},
            "axis7": {"status": "SKIPPED"},
        }
        alignment_suite.write_markdown_report(rep, md)
        assert os.path.isfile(md) and "Axis 0" in open(md, encoding="utf-8").read()

    # legacy CLIs (small workloads, fast fidelity)
    bin_path = find_cpp_io_binary()
    if bin_path:
        with tempfile.TemporaryDirectory() as td:
            outj = os.path.join(td, "legacy_des.json")
            old_argv = sys.argv
            try:
                sys.argv = ["serving_des.py", "--repo", REPO_ROOT, "--framework", "sglang", "--model",
                            "deepseek-r1-671b", "--gpu", "mi300x", "--parallel", "ep8", "--fidelity", "fast",
                            "--threads", "2", "--concurrencies", "1", "--num-requests", "2", "--isl", "1024",
                            "--osl", "64", "--mtp-k", "0", "--out-json", outj]
                with contextlib.redirect_stdout(io.StringIO()):
                    legacy_des_cli.main()
            finally:
                sys.argv = old_argv
            assert os.path.isfile(outj)
        old_argv = sys.argv
        try:
            sys.argv = ["deepseek_r1_e2e_sim.py", "--repo", REPO_ROOT, "--model", "deepseek-r1-671b",
                        "--gpu", "mi300x", "--parallel", "ep8", "--fidelity", "fast", "--threads", "2",
                        "--isl", "1024", "--osl", "64", "--mtp-k", "0", "--concurrencies", "1"]
            with contextlib.redirect_stdout(io.StringIO()):
                legacy_e2e_sim.main()
        finally:
            sys.argv = old_argv
    else:
        print("SKIP [layer4_serving]: legacy CLIs need heterosim_cpu binary")
    print("PASS [layer4_serving]: serving CLI (fast/compare), alignment-suite helpers/report, legacy CLIs")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def test_layer_orchestrator():
    from orchestrator import cli as orch_cli
    from orchestrator.config import MODE_PRESETS, parse_modes_string, resolve_pipeline_config

    modes = parse_modes_string("fg=fast,ki=fast,ma=fast,sv=cycle")
    assert modes.serving == "cycle" and modes.framework_graph == "fast"
    assert parse_modes_string("", base=modes).to_dict() == modes.to_dict()
    for bad in ("serving", "nope=fast", "serving=bogus"):
        try:
            parse_modes_string(bad)
            raise AssertionError(f"invalid mode override must raise: {bad}")
        except ValueError:
            pass
    cfg = resolve_pipeline_config(preset="full-fast")
    assert cfg.modes.serving == "fast" and set(MODE_PRESETS) >= {"full-fast", "fast-des"}
    try:
        resolve_pipeline_config(preset="nope")
        raise AssertionError("unknown preset must raise")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        rc, txt = _capture(orch_cli.main, [
            "run", "--preset", "full-fast", "--concurrencies", "1", "--num-requests", "4",
            "--isl", "1024", "--osl", "64", "--out-dir", td,
        ])
        assert rc == 0
        reports = [f for f in os.listdir(td) if f.endswith("e2e_report.json")]
        assert reports, os.listdir(td)
        report_path = os.path.join(td, reports[0])
        rc, txt = _capture(orch_cli.main, ["inspect", report_path])
        assert rc == 0 and txt.strip()
        rc, txt = _capture(orch_cli.main, [
            "compare", "--modes-a", "serving=fast", "--modes-b", "serving=fast",
            "--concurrencies", "1", "--num-requests", "4", "--isl", "1024", "--osl", "64",
            "--out-dir", os.path.join(td, "cmp"),
        ])
        assert rc == 0 and os.path.isfile(os.path.join(td, "cmp", "comparison.json"))
        rc, txt = _capture(orch_cli.main, [
            "benchmark", "--kernel-mode", "fast", "--microarch-mode", "fast", "--serving-mode", "fast",
            "--axes", "0", "--threads", "0", "--fast-axis2", "--out-dir", os.path.join(td, "bench"),
        ])
        assert rc == 0
        old_argv = sys.argv
        try:
            sys.argv = ["orchestrator", "inspect", report_path]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    runpy.run_module("orchestrator.__main__", run_name="__main__")
            except SystemExit as exc:
                assert exc.code in (0, None)
        finally:
            sys.argv = old_argv
    print("PASS [layer_orchestrator]: config/mode parsing, CLI run/inspect/compare/benchmark(0), python -m orchestrator")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def test_layer_tools():
    from tools import calibrate_io as cal_mod

    rc, txt = _capture(cal_mod.main, ["--template", "--template-arch", "mi300x"])
    assert rc == 0 and json.loads(txt)["arch"] == "mi300x"
    rc, txt = _capture(cal_mod.main, ["--sharp-template"])
    assert rc == 0 and "sharp.reduce_gbps" in json.loads(txt)["measurements"]
    with tempfile.TemporaryDirectory() as td:
        meas = os.path.join(td, "meas.json")
        with open(meas, "w", encoding="utf-8") as f:
            json.dump({"arch": "mi355x", "host": "unit", "measurements": {
                "switch_lat_us": 0.66, "sharp.reduce_gbps": 900.0, "energy.pj_per_byte.rdma": 3.2,
            }}, f)
        out = os.path.join(td, "cal.json")
        rc, txt = _capture(cal_mod.main, ["--measurements", meas, "--out", out])
        assert rc == 0 and os.path.isfile(out)
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["provenance"]["switch_lat_us"]["status"] == "microbenchmark"
        rc, txt = _capture(cal_mod.main, ["--measurements", meas, "--dry-run"])
        assert rc == 0 and "dry-run" in txt
        bad = os.path.join(td, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            json.dump({"arch": "mi355x", "measurements": {"nope": 1.0}}, f)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cal_mod.main(["--measurements", bad, "--out", out])
            raise AssertionError("unknown measurement key must fail")
        except ValueError:
            pass
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cal_mod.main(["--measurements", meas])
            raise AssertionError("missing --out must fail")
        except SystemExit:
            pass
    rc, txt = _capture(cal_mod.main, ["--regress-axis2-axis7", "--no-io-cal"])
    assert rc == 0 and "axis2_io" in json.loads(txt)

    # backward-compatibility shims forward to their implementation modules
    shims = [
        "aiter_eval", "aiter_isa_extractor", "aiter_trace_gen", "alignment_benchmark_suite",
        "cal_sensitivity", "cfg_rocprofv3_eval", "check_golden", "cycle_calibration_eval",
        "deepseek_r1_e2e_sim", "framework_adapter", "framework_dryrun_tracer",
        "framework_image_extractor", "offline_co_collector", "p2_profile_validation",
        "serving_des", "test_framework_image_extractor", "v41_mixed_eval", "xgmi_aiter_eval",
    ]
    for name in shims:
        path = os.path.join(REPO_ROOT, "tools", f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"_shim_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod is not None
    print("PASS [layer_tools]: calibrate_io CLI (template/sharp/dry-run/out/errors/regression) + %d shims" % len(shims))


def test_layer_frontend_server_guards():
    """Static guards for the Express 5 production route (review H-1) and env overrides (L-10)."""
    path = os.path.join(REPO_ROOT, "server.ts")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "app.get('*'" not in src and 'app.get("*")' not in src, "Express 5 rejects the bare '*' wildcard route"
    assert "process.env.PORT" in src and "HETEROSIM_HOST" in src
    assert "res.sendFile(path.join(distDir, 'index.html'))" in src
    assert "calibration_io.json" in src and "sanitizeParallel" in src and "weight_bytes_per_param" in src
    print("PASS [layer_frontend_server]: Express 5 SPA fallback + PORT/HOST/REPO_ROOT + custom IO cal merge + parallel/model metadata guards")


def test_architecture_review_r01_to_r10():
    """Regression suite covering Architecture Review items R-01 through R-10."""
    import ast
    import subprocess
    from contracts import WorkloadSpec, audit_calibration_provenance, match_inferencex_reference
    from modules.framework_graph import build_framework_bundle
    from modules.kernel_isa import compute_asset_coverage, create_operator_oracle
    from modules.kernel_isa.src import gpu_registry
    from modules.microarch.python.memio import find_cpp_io_binary
    from modules.serving.src.step_oracle import HeteroSimStepOracle
    from orchestrator.config import resolve_pipeline_config
    from orchestrator.pipeline import HeteroSimOrchestrator

    # R-09: AST static import guardrail — core L4 serving modules must NOT import L2/L3 directly
    # (standalone multi-layer CLI/benchmark harnesses are explicitly allowlisted)
    serving_src_dir = os.path.join(REPO_ROOT, "modules", "serving", "src")
    multi_layer_harnesses = {"alignment_suite.py", "legacy_des_cli.py", "legacy_e2e_sim.py"}
    forbidden_prefixes = ("modules.framework_graph", "modules.kernel_isa")
    for fname in sorted(os.listdir(serving_src_dir)):
        if not fname.endswith(".py") or fname in multi_layer_harnesses:
            continue
        fpath = os.path.join(serving_src_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fpath)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"R-09 violation in {fname}: direct import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"R-09 violation in {fname}: direct from-import {node.module}"
                )

    # R-04: Strict InferenceX reference matching
    sample_rows = [{"concurrency": 17, "interactivity": 16.0, "tot_tok_s_gpu": 160.0}]
    ok_ref = match_inferencex_reference(
        results=sample_rows,
        gpu="mi300x", model_name="deepseek-r1-671b", parallel="ep8",
        isl=8192, osl=1024, workload_mode="closed-loop",
        prefix_hit_rate=0.0, deployment_mode="colocated",
    )
    assert ok_ref["matched"] is True and ok_ref["reference"] is not None
    for kwargs in (
        {"isl": 2048},
        {"osl": 512},
        {"prefix_hit_rate": 0.5},
        {"workload_mode": "open-loop"},
        {"deployment_mode": "pd_disaggregated"},
    ):
        params = dict(
            results=sample_rows,
            gpu="mi300x", model_name="deepseek-r1-671b", parallel="ep8",
            isl=8192, osl=1024, workload_mode="closed-loop",
            prefix_hit_rate=0.0, deployment_mode="colocated",
        )
        params.update(kwargs)
        bad_ref = match_inferencex_reference(**params)
        assert bad_ref["matched"] is False and bad_ref.get("ref_mismatch_reason")

    # R-06: Real .co asset coverage & allreduce_rmsnorm binding
    cov = compute_asset_coverage("mi300x")
    assert cov["real_co_ops"] > 0 and 0.0 < cov["real_co_pct"] <= 100.0
    assert "allreduce_rmsnorm" in cov["bound_real_roles"] or "allreduce_rmsnorm_qnt" in cov["bound_real_roles"]
    mi300_cfg = gpu_registry.get_gpu_config("mi300x")
    assert "allreduce_rmsnorm" in mi300_cfg and mi300_cfg["allreduce_rmsnorm"].endswith(".co")

    # R-08: Calibration provenance audit
    prov = audit_calibration_provenance()
    assert prov["measured_count"] >= 0 and prov["estimated_count"] >= 0
    assert 0.0 <= prov["measured_pct"] <= 100.0

    # R-01: Closed-loop L2-IO + Co-Sim wired through Orchestrator -> L4 Serving
    cfg_io = resolve_pipeline_config(
        preset="full-fast",
        io_mode="flow",
        io_algo="ring",
        enable_cosim=True,
        fabric_topology=True,
        workload=WorkloadSpec(concurrencies=[8], num_requests=4, isl=1024, osl=64),
    )
    rep_io = HeteroSimOrchestrator(cfg_io).run()
    io_sim = rep_io.kernel_summary.get("io_simulation")
    assert io_sim and io_sim["io_mode"] == "flow" and io_sim["enable_cosim"] is True
    assert io_sim["io_comm_calls"] > 0
    assert rep_io.kernel_summary.get("asset_coverage") is not None
    assert rep_io.kernel_summary.get("calibration_provenance") is not None

    # R-02: Offline dryrun_pack_dir propagates graph_source, sim_overrides, isa_path_manifest
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "deepseek_exec_info.json"), "w", encoding="utf-8") as f:
            json.dump({
                "sim_overrides": {"moe_a2a_backend": "mori", "decode_attention_backend": "aiter"},
                "model": "deepseek-r1-671b",
            }, f)
        os.makedirs(os.path.join(td, "isa_path"), exist_ok=True)
        with open(os.path.join(td, "isa_path", "isa_path.json"), "w", encoding="utf-8") as f:
            json.dump({"roles": {"gemm_fp8": "mock_gemm.co"}}, f)
        fb = build_framework_bundle(
            profile="sglang", model="deepseek-r1-671b", gpu="mi300x", parallel="ep8",
            mode="fast", dryrun_pack_dir=td,
        )
        assert fb.graph_source == "dryrun_pack"
        assert fb.sim_overrides.get("moe_a2a_backend") == "mori"
        assert fb.isa_path_manifest and "roles" in fb.isa_path_manifest

    # R-03: C++ --arch-override-json + cycle_oracle cache signature differentiation
    bin_path = find_cpp_io_binary()
    with tempfile.TemporaryDirectory() as td:
        ov_path = os.path.join(td, "arch_override.json")
        with open(ov_path, "w", encoding="utf-8") as f:
            json.dump({"freq_ghz": 3.2, "clock_ghz": 3.2, "num_cus": 304}, f)
        if bin_path:
            p_base = subprocess.run(
                [bin_path, "--backend", "cpu", "--arch", "mi300x", "--fidelity", "fast", "--workload", "attn", "--threads", "2"],
                capture_output=True, text=True, timeout=60,
            )
            p_ov = subprocess.run(
                [bin_path, "--backend", "cpu", "--arch", "mi300x", "--fidelity", "fast", "--workload", "attn",
                 "--threads", "2", "--arch-override-json", ov_path],
                capture_output=True, text=True, timeout=60,
            )
            assert p_base.returncode == 0 and p_ov.returncode == 0
            assert "arch override" in (p_ov.stderr + p_ov.stdout).lower() or "sim cycles" in p_ov.stdout.lower()
        cyc_default = create_operator_oracle(mode="cycle", bin_path=bin_path or "")
        cyc_custom = create_operator_oracle(
            mode="cycle", bin_path=bin_path or "", arch_override_json=ov_path
        )
        assert cyc_default._cal_sig != cyc_custom._cal_sig

    # R-05: L2/MALL warm residency & multi-stream overlap toggles alter step latency
    fb_r5 = build_framework_bundle(
        profile="sglang", model="deepseek-r1-671b", gpu="mi300x", parallel="ep8", mode="fast"
    )
    fast_orc = create_operator_oracle(mode="fast")
    step_on = HeteroSimStepOracle(
        fast_orc, fb_r5.model_spec, mi300_cfg, fb_r5.framework_profile,
        parallel=fb_r5.parallel, l2_warm_residency=True, multi_stream_overlap=True,
    )
    step_off = HeteroSimStepOracle(
        fast_orc, fb_r5.model_spec, mi300_cfg, fb_r5.framework_profile,
        parallel=fb_r5.parallel, l2_warm_residency=False, multi_stream_overlap=False,
    )
    t_on = step_on.eval_step(32, 4, 0, 0, 4096, 0)
    t_off = step_off.eval_step(32, 4, 0, 0, 4096, 0)
    assert t_on["step_ms"] > 0 and t_off["step_ms"] > 0 and t_on["step_ms"] != t_off["step_ms"]

    # R-07: Multi-node PD disaggregation through Orchestrator
    cfg_pd = resolve_pipeline_config(
        preset="full-fast",
        deployment_mode="pd_disaggregated",
        prefill_instances=2,
        decode_instances=4,
        kv_transfer_mode="layer_pipelined",
        workload=WorkloadSpec(concurrencies=[16], isl=2048, osl=256),
    )
    rep_pd = HeteroSimOrchestrator(cfg_pd).run()
    pd_rows = rep_pd.serving_report["results"]
    assert pd_rows and pd_rows[0].get("deployment_mode") == "pd_disaggregated"
    assert "prefill_util" in pd_rows[0] and "bottleneck_stage" in pd_rows[0]

    # R-10: Single-process workload matrix batch mode
    cfg_mat = resolve_pipeline_config(
        preset="full-fast",
        workload=WorkloadSpec(concurrencies=[8], num_requests=4, isl=1024, osl=64),
    )
    rep_mat = HeteroSimOrchestrator(cfg_mat).run_matrix([
        {"id": "short", "label": "1K/64", "isl": 1024, "osl": 64},
        {"id": "med", "label": "2K/128", "isl": 2048, "osl": 128},
    ])
    assert rep_mat.kernel_summary.get("matrix_buckets_executed") == 2
    bucket_ids = {r.get("bucket_id") for r in rep_mat.serving_report["results"]}
    assert bucket_ids == {"short", "med"}

    print("PASS [architecture_review_r01_to_r10]: R-01..R-10 end-to-end & AST import guardrails verified")


if __name__ == "__main__":
    test_layer0_contracts()
    test_layer1_microarch_python()
    test_layer1_cpp_engine()
    test_layer2_kernel_isa()
    test_layer3_framework_graph()
    test_layer4_serving()
    test_layer_orchestrator()
    test_layer_tools()
    test_layer_frontend_server_guards()
    test_architecture_review_r01_to_r10()
    print("ALL layer coverage tests PASSED")
