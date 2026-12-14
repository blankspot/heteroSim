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

from contracts import MicroarchMetrics, TraceJob
from modules.microarch import MicroarchRunner, analyze_microarch_metrics, compare_microarch_modes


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


if __name__ == "__main__":
    test_dual_mode_execution_and_analysis()
    test_htr_trace_execution()
    test_review_regression_fixes()
    print("ALL microarch standalone tests PASSED")
