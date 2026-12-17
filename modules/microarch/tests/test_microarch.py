#!/usr/bin/env python3
"""Standalone unit & integration tests for Layer 1 (microarch)."""
from __future__ import annotations

import json
import os
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import (
    ComputeOp, ComputeTrace, FabricMessage, FabricMessageStream,
    MemRequest, MemRequestStream, MicroarchMetrics, TraceJob, build_system_topology,
)
from modules.microarch import (
    MicroarchRunner, analyze_microarch_metrics, compare_microarch_modes,
    run_compute_trace, simulate_cosim, simulate_memio,
)


def test_dual_mode_execution_and_analysis():
    runner = MicroarchRunner(threads=2)
    extra = ["--xcds", "2", "--cus", "4", "--experts", "8", "--tokens", "8", "--topk", "2"]

    m_fast = runner.run(TraceJob(arch="mi300x-hf", mode="fast", workload="moe-decode", extra_args=extra))
    m_cycle = runner.run(TraceJob(arch="mi300x-hf", mode="cycle", workload="moe-decode", extra_args=extra))
    m_nocal = runner.run(TraceJob(arch="mi300x-hf", mode="fast", workload="moe-decode", no_cal=True, extra_args=extra))

    assert m_fast.cycles > 0 and m_fast.wall_us > 0 and m_fast.insts == 11520
    assert m_cycle.cycles > 0 and m_cycle.wall_us > 0 and m_cycle.insts == 11520
    assert m_nocal.cycles > 0 and m_nocal.cycles != m_fast.cycles, "no_cal should differ from calibrated run"

    analysis = analyze_microarch_metrics(m_cycle)
    assert "primary_bottleneck" in analysis["diagnosis"]
    assert analysis["summary"]["cycles"] == m_cycle.cycles

    comp = compare_microarch_modes(m_cycle, m_fast)
    assert comp["cycle_cycles"] == m_cycle.cycles
    assert comp["fast_cycles"] == m_fast.cycles

    # Round-trip JSON contract test
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "metrics.json")
        m_cycle.to_json(p)
        loaded = MicroarchMetrics.from_json(p)
        assert loaded.cycles == m_cycle.cycles and loaded.mode == "cycle"
    print(f"PASS [dual_mode]: cycle={m_cycle.cycles} cyc, fast={m_fast.cycles} cyc, no_cal={m_nocal.cycles} cyc")


def test_htr_trace_execution():
    runner = MicroarchRunner(threads=2)
    htr = os.path.join(os.path.dirname(__file__), "frfcfs_stress.htr")
    m = runner.run(TraceJob(
        arch="mi300x-hf",
        mode="cycle",
        htr_path=htr,
        extra_args=["--xcds", "1", "--cus", "16", "--waves", "8"],
    ))
    assert m.cycles > 0 and m.hbm > 0 and m.host_engine_ms > 0
    print(f"PASS [htr_trace]: cycles={m.cycles}, hbm={m.hbm}, engine_ms={m.host_engine_ms}")


def test_review_regression_fixes():
    # 1. New presets mi350x-hf (1000W CDNA4 2.2 GHz) and mi325x-hf (1000W CDNA3 2.1 GHz)
    runner = MicroarchRunner(threads=2)
    extra = ["--xcds", "2", "--cus", "4", "--experts", "8", "--tokens", "8", "--topk", "2"]
    m350 = runner.run(TraceJob(arch="mi350x-hf", mode="fast", workload="moe-decode", extra_args=extra))
    m325 = runner.run(TraceJob(arch="mi325x-hf", mode="fast", workload="moe-decode", extra_args=extra))
    assert m350.cycles > 0 and abs(m350.dvfs_freq_ghz - 2.2) < 0.05
    assert m325.cycles > 0 and abs(m325.dvfs_freq_ghz - 2.1) < 0.05

    # 2. TraceJob(no_cal=False) overrides MicroarchRunner(no_cal=True)
    nocal_runner = MicroarchRunner(threads=2, no_cal=True)
    m_inherited_nocal = nocal_runner.run(TraceJob(arch="mi300x-hf", mode="fast", workload="moe-decode", extra_args=extra))
    m_override_cal = nocal_runner.run(TraceJob(arch="mi300x-hf", mode="fast", workload="moe-decode", no_cal=False, extra_args=extra))
    assert m_inherited_nocal.cycles != m_override_cal.cycles

    # 3. --fidelity in extra_args must not override TraceJob.mode
    cmd = runner.build_command(TraceJob(arch="mi300x-hf", mode="fast", workload="moe-decode", extra_args=["--fidelity", "cycle"]))
    assert cmd.count("--fidelity") == 1 and cmd[cmd.index("--fidelity") + 1] == "fast"

    # 4. eff_window() <= 0 must be rejected cleanly by Config::validate() (no infinite loop)
    bad_err = ""
    with tempfile.TemporaryDirectory() as td:
        bad_cal = os.path.join(td, "zero_win_cal.json")
        with open(bad_cal, "w", encoding="utf-8") as cf:
            json.dump({"enabled": 1, "microarch": {"noc_lat_cal": 0, "l2_lat_cal": 0}}, cf)
        try:
            runner.run(TraceJob(arch="mi300x-hf", mode="cycle", workload="moe-decode", cal_file=bad_cal))
        except RuntimeError as exc:
            bad_err = str(exc)
    assert "eff_window()" in bad_err, f"Expected Config::validate() eff_window() error, got: {bad_err!r}"
    # 4b. CBR BR_LOOP + epilogue LD must reset loop_addr_off identically in fast & cycle modes
    with tempfile.TemporaryDirectory() as td:
        cbr_htr = os.path.join(td, "cbr_loop_epilogue.htr")
        with open(cbr_htr, "w", encoding="utf-8") as hf:
            hf.write("WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n")
            hf.write("LABEL L0\nLD 0x10000000 1 0 -1 -1\nWAITCNT 0 -1\nCBR L0 loop=3 stride=128\n")
            hf.write("LD 0x20000000 1 1 -1 -1\nWAITCNT 0 -1\nEXIT\nENDWAVE\nENDWG\n")
        mf = runner.run(TraceJob(arch="mi300x-hf", mode="fast", htr_path=cbr_htr, extra_args=["--xcds", "1", "--cus", "1", "--waves", "4"]))
        mc = runner.run(TraceJob(arch="mi300x-hf", mode="cycle", htr_path=cbr_htr, extra_args=["--xcds", "1", "--cus", "1", "--waves", "4"]))
        assert mf.l1_miss == mc.l1_miss == 4, f"CBR loop epilogue address mismatch: fast={mf.l1_miss} cycle={mc.l1_miss}"
    assert m350.power_w > 0.0 and m325.power_w > 0.0, "Expected estimated power_w > 0 when DVFS enabled"

    # 5. Analyzer classifies RAW/VSCNT/IFETCH stalls properly
    fake_raw = MicroarchMetrics(arch="mi300x-hf", mode="cycle", cycles=100, wall_us=1.0, stalls={"raw": 55.0, "vmcnt": 10.0})
    assert analyze_microarch_metrics(fake_raw)["diagnosis"]["primary_bottleneck"] == "data_dependency_raw_waw"
    fake_vscnt = MicroarchMetrics(arch="mi300x-hf", mode="cycle", cycles=100, wall_us=1.0, stalls={"vscnt": 48.0})
    assert analyze_microarch_metrics(fake_vscnt)["diagnosis"]["primary_bottleneck"] == "memory_latency_or_bandwidth"
    fake_ifetch = MicroarchMetrics(arch="mi300x-hf", mode="cycle", cycles=100, wall_us=1.0, stalls={"ifetch": 30.0})
    assert analyze_microarch_metrics(fake_ifetch)["diagnosis"]["primary_bottleneck"] == "instruction_fetch_frontend"
    print("PASS [review_regression_fixes]: presets, no_cal override, fidelity guard, eff_window guard, analyzer stalls")


def test_l1_compute_memio_cosim_consistency():
    # 1. Uncalibrated base preset (mi300x) does not auto-force --cal-file, matching raw binary
    runner = MicroarchRunner(threads=2)
    cmd_base = runner.build_command(TraceJob(arch="mi300x", mode="fast", workload="attn"))
    assert "--cal-file" not in cmd_base, f"Uncalibrated preset should not force --cal-file: {cmd_base}"
    cmd_hf = runner.build_command(TraceJob(arch="mi300x-hf", mode="fast", workload="attn"))
    assert "--cal-file" in cmd_hf

    # 2. L1-compute uses aligned MI355X 2.40 GHz FP8 peak (5033.2 TFLOPS)
    topo = build_system_topology("mi355x", gpus=2)
    tr = ComputeTrace(ops=[ComputeOp(op_id="g0", m=4096, n=4096, k=7168, precision="fp8")])
    comp = run_compute_trace(tr, topo)
    assert abs(comp["compute_us"] - ((2 * 4096 * 4096 * 7168) / (5033.2 * 0.85 * 1e12) * 1e6)) < 1.5

    # 3. Snoop dirty recall count must not double-count, and calibration_io string/bool overrides apply
    topo.metadata["io_calibration"]["coherence"]["memory_model"] = "sc"
    topo.metadata["io_calibration"]["dcqcn"]["qcn_state_machine"] = False
    ms = MemRequestStream(requests=[
        MemRequest(req_id="w0", bytes=128, target="hbm", kind="write", source_gpu=0,
                   source_die="gpu0-xcd0", coherence="snoop", metadata={"address": 0x4000}),
        MemRequest(req_id="r1", bytes=128, target="remote_gpu", target_gpu=0, kind="read", source_gpu=1,
                   source_die="gpu1-xcd0", coherence="snoop", metadata={"address": 0x4000}),
    ])
    rep = simulate_memio(topo, mem_stream=ms, fidelity="packet", backend="python")
    coh = rep["metadata"]["coherence"]
    assert coh["dirty_recalls"] == 1, f"Expected single dirty_recall on snoop read, got {coh['dirty_recalls']}"
    assert coh["memory_model"] == "sc", f"calibration_io coherence.memory_model must apply, got {coh['memory_model']}"
    assert rep["metadata"]["dcqcn"]["qcn_state_machine"] is False

    # 4. Co-sim flows_end launches at task end (not task start) identically in Python and C++
    fs = FabricMessageStream(messages=[
        FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=2 * 1024 * 1024, protocol="xgmi")
    ])
    tasks = [{"task_id": "t0", "gpu": 0, "duration_us": 50.0}]
    r_py = simulate_cosim(topo, compute_tasks=tasks, fabric_stream=fs, flow_launch="after_compute", backend="python")
    r_cpp = simulate_cosim(topo, compute_tasks=tasks, fabric_stream=fs, flow_launch="after_compute", backend="cpp")
    assert abs(r_py["flows"][0]["start_us"] - 50.0) < 1e-6 and abs(r_py["overlap_us"]) < 1e-6
    assert abs(r_cpp["flows"][0]["start_us"] - 50.0) < 1e-6 and abs(r_cpp["total_us"] - r_py["total_us"]) < 1e-4
    print("PASS [l1_compute_memio_cosim_consistency]: base preset cal, MI355X peak, snoop/cal overrides, cosim flows_end")


def test_htr_remote_peer_and_fabric_topology():
    """P0/P1: htr `peer=` / ADDRSTREAM peer remote detection + SystemTopology fabric feedback."""
    from modules.microarch.python.fabric_topology import build_route_table, write_fabric_topology

    topo = build_system_topology("mi355x", gpus=8, gpus_per_node=8)
    table = build_route_table(topo)
    assert len(table["routes"]) == 56, f"expected 56 ordered 8-GPU routes, got {len(table['routes'])}"
    r01 = next(r for r in table["routes"] if r["src"] == 0 and r["dst"] == 1)
    assert [h["kind"] for h in r01["hops"]] == ["xgmi"], f"intra-node pair must use one xGMI hop: {r01}"
    assert table["params"]["ecn_min_us"] > 0 and table["params"]["ecn_max_us"] > table["params"]["ecn_min_us"]

    topo16 = build_system_topology("mi355x", gpus=16, gpus_per_node=8)
    t16 = build_route_table(topo16)
    r09 = next(r for r in t16["routes"] if r["src"] == 0 and r["dst"] == 9)
    assert [h["kind"] for h in r09["hops"]] == ["pcie", "rdma", "rdma", "pcie"], f"cross-node path: {r09}"

    runner = MicroarchRunner(threads=2)
    with tempfile.TemporaryDirectory() as td:
        routes_path = os.path.join(td, "fabric_routes.json")
        write_fabric_topology(routes_path, topo)

        peer_htr = os.path.join(td, "peer.htr")
        with open(peer_htr, "w", encoding="utf-8") as f:
            f.write(
                "WG gpu=0 xcd=0 vgprs=48 lds=0\n"
                "WAVE\n"
                "LD 0x10000000 4 sc0 peer=1\n"
                "WAITCNT 0 -1\n"
                "ST 0x10000000 1 sc1 peer=1\n"
                "WAITCNT 0 -1\n"
                "EXIT\n"
                "ENDWAVE\n"
                "WAVE\n"
                "ADDRSTREAM peer=2 0x20000000 0x20000080 0x20000100 0x20000180\n"
                "LD 0x30000000 4 sc0\n"
                "WAITCNT 0 -1\n"
                "EXIT\n"
                "ENDWAVE\n"
                "ENDWG\n"
            )
        m = runner.run(
            TraceJob(arch="mi355x-8g", mode="fast", htr_path=peer_htr,
                     extra_args=["--fabric-topology", routes_path]),
            include_raw_stdout=True,
        )
        assert m.remote >= 8, f"`peer=` / ADDRSTREAM peer must produce remote requests, got {m.remote}"
        assert "[FabricTopology]" in m.raw_stdout and "unrouted=0" in m.raw_stdout, m.raw_stdout[-800:]
        assert "[FabricLink]" in m.raw_stdout, "per-link fabric metrics must be reported"

        # Loop / template offsets must never carry into the home-GPU field (top of the gpu0 VA window).
        local_htr = os.path.join(td, "local.htr")
        with open(local_htr, "w", encoding="utf-8") as f:
            f.write(
                "WG gpu=0 xcd=0 vgprs=48 lds=0\n"
                "WAVE\n"
                "LOOP 8 4096\n"
                "LD 0xffffff000 1 sc0\n"
                "WAITCNT 0 -1\n"
                "ENDLOOP\n"
                "EXIT\n"
                "ENDWAVE\n"
                "ENDWG\n"
            )
        m_local = runner.run(TraceJob(arch="mi355x-8g", mode="fast", htr_path=local_htr))
        assert m_local.remote == 0, f"loop offsets must stay inside the issuing GPU: remote={m_local.remote}"
    print("PASS [htr_remote_peer_and_fabric_topology]: peer=/ADDRSTREAM peer, route table, topology fabric feedback")


def test_p2_atomic_and_p3a_event_sdma():
    """P2 (IF atomic unit / scope downgrade / capability table) + P3-A (event waits, SDMA, signals)."""
    from modules.microarch.python.fabric_topology import write_fabric_topology
    from modules.microarch.python.htr_memio_bridge import htr_to_streams

    runner = MicroarchRunner(threads=2)
    topo = build_system_topology("mi355x", gpus=8, gpus_per_node=8)
    with tempfile.TemporaryDirectory() as td:
        routes = os.path.join(td, "fabric_routes.json")
        write_fabric_topology(routes, topo)

        def write(name, text):
            p = os.path.join(td, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            return p

        def run(htr, extra):
            return runner.run(
                TraceJob(arch="mi355x-8g", mode="fast", htr_path=htr, extra_args=extra),
                include_raw_stdout=True,
            )

        atomic_htr = write("atomic.htr",
            "WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine\n"
            "WAVE\nATOMIC 0x10000000 1 sc1 op=add dtype=i32 scope=system peer=1\nWAITCNT 0 -1\nEXIT\nENDWAVE\n"
            "WAVE\nATOMIC 0x10000000 1 sc1 op=add dtype=i32 scope=system peer=1\nWAITCNT 0 -1\nEXIT\nENDWAVE\n"
            "ENDWG\n")
        m = run(atomic_htr, ["--fabric-topology", routes, "--atomic-if-exec", "24"])
        assert "[Atomic] if_reqs=2" in m.raw_stdout, m.raw_stdout[-600:]
        assert "[FabricAtomic] if_atomic_reqs=2" in m.raw_stdout
        assert m.remote >= 2

        coarse_htr = write("coarse.htr",
            "WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=coarse\n"
            "WAVE\nATOMIC 0x10000000 1 sc1 op=add dtype=i32 scope=system peer=1\nWAITCNT 0 -1\nEXIT\nENDWAVE\n"
            "ENDWG\n")
        m_c = run(coarse_htr, ["--fabric-topology", routes, "--atomic-if-exec", "24"])
        assert "[Atomic] if_reqs=0 downgraded=1" in m_c.raw_stdout, m_c.raw_stdout[-600:]

        unsup_htr = write("unsup.htr",
            "WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine\n"
            "WAVE\nATOMIC 0x10000000 1 sc1 op=min dtype=f32 scope=system peer=1\nWAITCNT 0 -1\nEXIT\nENDWAVE\n"
            "ENDWG\n")
        m_u = run(unsup_htr, ["--fabric-topology", routes])
        assert "[Atomic]" in m_u.raw_stdout and "unsupported=1" in m_u.raw_stdout

        evt_htr = write("evt.htr",
            "WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine\n"
            "WAVE\nLABEL spin\nLD 0x20000000 1 sc0\nCBR spin wait=0x20000000 until=1 op=ge\nALU\nEXIT\nENDWAVE\n"
            "WAVE\nALU\nATOMIC 0x20000000 1 op=inc dtype=i32 scope=system signal=1\nWAITCNT 0 -1\nEXIT\nENDWAVE\n"
            "ENDWG\n")
        m_e = run(evt_htr, [])
        assert "[Events] waits=1 wakes=1 timeouts=0" in m_e.raw_stdout, m_e.raw_stdout[-600:]

        sdma_htr = write("sdma.htr",
            "WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine\n"
            "WAVE\nSDMA 0x10000000 0x30000000 65536 peer=1 signal=0x20000000:1\nALU\nALU\n"
            "LABEL spin\nCBR spin wait=0x20000000 until=1 op=ge\nALU\nSDMA_QUIET\nEXIT\nENDWAVE\n"
            "ENDWG\n")
        m_s = run(sdma_htr, ["--fabric-topology", routes, "--sdma-doorbell", "200"])
        assert "[SDMA] ops=1 bytes=65536" in m_s.raw_stdout, m_s.raw_stdout[-600:]
        assert "wakes=1" in m_s.raw_stdout

        ext_htr = write("ext.htr",
            "WG gpu=0 xcd=0 vgprs=48 lds=0\n"
            "WAVE\nLABEL spin\nCBR spin wait=0x20000000 until=1 op=ge\nEXIT\nENDWAVE\n"
            "ENDWG\n")
        sig = write("sig.json", '[{"cycle": 5000, "addr": "0x20000000", "value": 1, "op": "set"}]')
        m_x = run(ext_htr, ["--signal-events", sig])
        assert "wakes=1" in m_x.raw_stdout and m_x.cycles >= 5000, m_x.raw_stdout[-600:]

        # Contract-level bridge: remote system-scope atomics -> MemRequest(atomic, seq_cst, moesi)
        ms, fs, summ = htr_to_streams(atomic_htr)
        assert summ["atomics"] == 2 and summ["system_scope_atomics"] == 2 and summ["downgraded_atomics"] == 0
        assert all(r.kind == "atomic" and r.target == "remote_gpu" and r.memory_order == "seq_cst" for r in ms.requests)
        assert len(fs.messages) == 2
        _, _, s_c = htr_to_streams(coarse_htr)
        assert s_c["downgraded_atomics"] == 1
        _, _, s_u = htr_to_streams(unsup_htr)
        assert s_u["unsupported_if_atomics"] == 1
        _, _, s_s = htr_to_streams(sdma_htr)
        assert s_s["sdma_ops"] == 1
    print("PASS [p2_atomic_p3a_event_sdma]: IF atomic unit, coarse downgrade, capability table, event waits, SDMA, signals, bridge")


def test_review_new_modules_fixes():
    """Verify fixes from code review: runner fabric_telemetry parsing, compact TEMPLATE htr_memio_bridge, registry hints, dryrun_pack --no-emit-htr."""
    from modules.framework_graph.src.kernel_registry_probe import DEEPSEEK_REGISTRY_HINTS
    from modules.microarch.python.fabric_topology import write_fabric_topology
    from modules.microarch.python.htr_memio_bridge import evaluate_htr_memio, htr_to_streams

    # 1. Duplicate rope_and_kv_append key fixed
    assert len(DEEPSEEK_REGISTRY_HINTS.get("rope_and_kv_append") or []) >= 2, (
        f"rope_and_kv_append hints should be non-empty, got {DEEPSEEK_REGISTRY_HINTS.get('rope_and_kv_append')}"
    )

    # 2. Compact TEMPLATE / WAVE_FROM / LOOP .htr parsed by htr_memio_bridge + runner fabric_telemetry parsed
    topo = build_system_topology("mi355x", gpus=4, gpus_per_node=4)
    runner = MicroarchRunner(threads=2)
    with tempfile.TemporaryDirectory() as td:
        compact_htr = os.path.join(td, "compact_tpl.htr")
        with open(compact_htr, "w", encoding="utf-8") as f:
            f.write(
                "TEMPLATE w0\n"
                "LOOP 2 128\n"
                "LD 0x10000000 2 sc0\n"
                "ENDLOOP\n"
                "ATOMIC 0x20000000 1 sc1 op=add dtype=i32 scope=system\n"
                "WAITCNT 0 -1\n"
                "EXIT\n"
                "ENDTEMPLATE\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0 granularity=fine\n"
                "WAVE_FROM w0 off0=0x0 peer=1\n"
                "WAVE_FROM w0 off0=0x1000 peer=2\n"
                "ENDWG\n"
            )
        ms, fs, summ = htr_to_streams(compact_htr, num_gpus=4)
        assert summ["vmem_ops"] == 6, f"Expected 2 waves x (2 LD + 1 ATOMIC) = 6 vmem_ops, got {summ}"
        assert summ["remote_ops"] == 6 and summ["system_scope_atomics"] == 2
        assert len(fs.messages) == 6
        rep = evaluate_htr_memio(compact_htr, topo, fidelity="flow")
        assert rep["htr_summary"]["vmem_ops"] == 6

        routes = os.path.join(td, "fabric_routes.json")
        write_fabric_topology(routes, topo)
        m = runner.run(TraceJob(
            arch="mi355x-8g", mode="fast", htr_path=compact_htr,
            extra_args=["--fabric-topology", routes, "--atomic-if-exec", "24"],
        ))
        ft = m.fabric_telemetry
        assert "topology" in ft and ft["topology"]["routes"] == 12
        assert ft["topology"]["remote_reqs"] >= 6
        assert "fabric_atomic" in ft and ft["fabric_atomic"]["if_atomic_reqs"] == 2
        assert "links" in ft and len(ft["links"]) >= 1

        # 3. dryrun_pack host-local with emit_htr=False must not error on primary_loop
        from tools.dryrun_pack import build_dryrun_pack
        pack_dir = os.path.join(td, "pack_no_htr")
        pack = build_dryrun_pack(
            image="", model="deepseek-r1-671b", gpu="mi300x", gpus=8, parallel="ep8",
            framework="sglang", out_dir=pack_dir, probe_python=False, container_dryrun=False,
            emit_htr=False, isa_path=False,
        )
        roles = pack["l2"]["roles"]
        for rname, rinfo in roles.items():
            assert "primary_loop_error" not in rinfo, f"Unexpected primary_loop_error on {rname}: {rinfo}"
        assert pack["elapsed_s"] >= 0.0
    print("PASS [review_new_modules_fixes]: registry hints, compact TEMPLATE bridge, runner fabric_telemetry, dryrun_pack --no-emit-htr")


if __name__ == "__main__":
    test_dual_mode_execution_and_analysis()
    test_htr_trace_execution()
    test_review_regression_fixes()
    test_l1_compute_memio_cosim_consistency()
    test_htr_remote_peer_and_fabric_topology()
    test_p2_atomic_and_p3a_event_sdma()
    test_review_new_modules_fixes()
    print("ALL microarch standalone tests PASSED")
