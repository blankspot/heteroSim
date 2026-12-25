#!/usr/bin/env python3
"""End-to-end tests for top-level orchestrator: per-module mode switching, compare, and artifact persistence."""
from __future__ import annotations

import os
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import E2EPipelineReport, ModuleModes, PipelineConfig, WorkloadSpec
from orchestrator import HeteroSimOrchestrator, compare_pipeline_runs, resolve_pipeline_config
from orchestrator.comparator import format_comparison_markdown


def test_per_module_mode_routing_and_artifacts():
    cfg_default = resolve_pipeline_config()
    assert cfg_default.modes.to_dict() == {
        "framework_graph": "cycle", "kernel_isa": "cycle", "microarch": "cycle", "serving": "cycle"
    }
    assert cfg_default.io_mode == "microarch" and cfg_default.lockstep_layer is True

    with tempfile.TemporaryDirectory() as td:
        cfg_fast = resolve_pipeline_config(
            preset="full-fast",
            overrides={
                "profile": "inferencex_dsr1_mi300x_sglang_v0519",
                "model": "deepseek-r1-671b",
                "gpu": "mi300x",
                "parallel": "ep8",
                "out_dir": os.path.join(td, "full_fast"),
            },
        )
        cfg_fast.workload = WorkloadSpec(concurrencies=[9, 17], isl=8192, osl=1024, num_requests=18)

        cfg_mixed = resolve_pipeline_config(
            preset="full-fast",
            modes_str="framework_graph=cycle,kernel_isa=fast,microarch=fast,serving=cycle",
            overrides={
                "profile": "inferencex_dsr1_mi300x_sglang_v0519",
                "model": "deepseek-r1-671b",
                "gpu": "mi300x",
                "parallel": "ep8",
                "out_dir": os.path.join(td, "mixed_des"),
            },
        )
        cfg_mixed.workload = WorkloadSpec(concurrencies=[9, 17], isl=8192, osl=1024, num_requests=18)

        rep_fast = HeteroSimOrchestrator(cfg_fast).run()
        rep_mixed = HeteroSimOrchestrator(cfg_mixed).run()

        assert rep_fast.modes == {"framework_graph": "fast", "kernel_isa": "fast", "microarch": "fast", "serving": "fast"}
        assert rep_mixed.modes == {"framework_graph": "cycle", "kernel_isa": "fast", "microarch": "fast", "serving": "cycle"}
        assert rep_fast.kernel_summary.get("effective_gpus") == 8, f"Expected 8 GPUs, got {rep_fast.kernel_summary}"
        assert rep_mixed.kernel_summary.get("effective_gpus") == 8, f"Expected 8 GPUs under cycle L3, got {rep_mixed.kernel_summary}"

        # Check all expected stage artifacts exist both in-memory and in persisted e2e_report.json
        reloaded = E2EPipelineReport.from_json(rep_mixed.artifacts["e2e_report"])
        assert reloaded.modes["serving"] == "cycle"
        assert isinstance(rep_mixed.kernel_summary.get("io_topology"), dict)
        assert "dies" in rep_mixed.kernel_summary["io_topology"] and "links" in rep_mixed.kernel_summary["io_topology"]
        for k in ("framework_bundle", "serving_report", "e2e_report", "e2e_report_md"):
            assert os.path.exists(rep_mixed.artifacts[k]), f"Missing artifact: {k}"
            assert reloaded.artifacts.get(k) == rep_mixed.artifacts[k], f"Persisted e2e_report.json missing artifact key: {k}"

        comp = compare_pipeline_runs(rep_mixed, rep_fast, "mixed-DES", "full-fast")
        assert len(comp["rows"]) == 2
        print(
            f"PASS [per_module_modes]: mixed_DES={rep_mixed.total_elapsed_s:.3f}s vs "
            f"full_fast={rep_fast.total_elapsed_s:.4f}s (inter_MAPE={comp['inter_mape_pct']}%)"
        )


def test_config_json_loading():
    cfg_path = os.path.join(REPO_ROOT, "orchestrator", "configs", "full_fast.json")
    cfg = resolve_pipeline_config(config_path=cfg_path, serving_mode="cycle")
    assert cfg.modes.serving == "cycle" and cfg.modes.kernel_isa == "fast"
    rep = HeteroSimOrchestrator(cfg).run()
    assert len(rep.serving_report["results"]) == 3
    print("PASS [config_json_override]: loaded full_fast.json + overrode serving=cycle")


def test_validation_and_comparator_edge_cases():
    # Reject unknown override key
    try:
        resolve_pipeline_config(overrides={"nonexistent_key": 123})
        raise AssertionError("Expected ValueError for unknown override key")
    except ValueError:
        pass

    # Reject invalid workload parameters
    try:
        WorkloadSpec(workload_mode="closed_loop")
        raise AssertionError("Expected ValueError for invalid workload_mode")
    except ValueError:
        pass

    # Comparator handles zero baseline & disjoint points without blowing up
    ra = E2EPipelineReport(
        modes={}, config={}, total_elapsed_s=1.0,
        serving_report={"results": [{"concurrency": 8, "interactivity": 0.0, "tot_tok_s_gpu": 100.0}]},
    )
    rb = E2EPipelineReport(
        modes={}, config={}, total_elapsed_s=0.5,
        serving_report={"results": [{"concurrency": 8, "interactivity": 50.0, "tot_tok_s_gpu": 110.0}, {"concurrency": 16, "interactivity": 40.0, "tot_tok_s_gpu": 200.0}]},
    )
    comp = compare_pipeline_runs(ra, rb, "A", "B")
    assert comp["matched_points"] == 1
    assert comp["rows"][0]["inter_diff_pct"] is None
    assert comp["inter_mape_pct"] is None
    assert comp["tot_mape_pct"] == 10.0
    assert comp["unmatched_b"] == ["16"]
    md = format_comparison_markdown(comp)
    assert "N/A" in md and "TTFT P50" in md
    print("PASS [validation_and_comparator_edge_cases]")


def test_open_loop_qps_comparator_keys():
    """H-04: open-loop results join by QPS only; same-QPS cross-mode compare matches, different QPS stays unmatched."""
    ra = E2EPipelineReport(
        modes={"serving": "cycle"}, config={}, total_elapsed_s=2.0,
        serving_report={"results": [
            {"workload_mode": "open-loop", "qps": 4.0, "concurrency": None, "point_label": "QPS=4",
             "eff_concurrency": 18.0, "interactivity": 100.0, "tot_tok_s_gpu": 500.0, "ttft_p50_ms": 10.0},
        ]},
    )
    rb = E2EPipelineReport(
        modes={"serving": "fast"}, config={}, total_elapsed_s=0.2,
        serving_report={"results": [
            {"workload_mode": "open-loop", "qps": 4.0, "concurrency": None, "point_label": "QPS=4",
             "eff_concurrency": 17.0, "interactivity": 90.0, "tot_tok_s_gpu": 450.0, "ttft_p50_ms": 11.0},
        ]},
    )
    rc = E2EPipelineReport(
        modes={"serving": "fast"}, config={}, total_elapsed_s=0.2,
        serving_report={"results": [
            {"workload_mode": "open-loop", "qps": 2.0, "concurrency": None, "point_label": "QPS=2",
             "eff_concurrency": 6.0, "interactivity": 140.0, "tot_tok_s_gpu": 300.0, "ttft_p50_ms": 9.0},
        ]},
    )
    same = compare_pipeline_runs(ra, rb, "cycle@4qps", "fast@4qps")
    assert same["matched_points"] == 1 and same["unmatched_a"] == [] and same["unmatched_b"] == []
    assert same["rows"][0]["point_label"] == "QPS=4"
    diff = compare_pipeline_runs(ra, rc, "4qps", "2qps")
    assert diff["matched_points"] == 0
    assert diff["unmatched_a"] == ["QPS=4"] and diff["unmatched_b"] == ["QPS=2"]
    # Duplicate concurrency inputs in open-loop mode must not create duplicate points
    cfg = resolve_pipeline_config(
        preset="full-fast",
        overrides={"profile": "inferencex_dsr1_mi300x_sglang_v0519", "model": "deepseek-r1-671b",
                   "gpu": "mi300x", "parallel": "ep8"},
    )
    cfg.workload.workload_mode = "open-loop"
    cfg.workload.qps = 4.0
    cfg.workload.concurrencies = [16, 32]
    cfg.workload.isl = 512
    cfg.workload.osl = 32
    cfg.workload.num_requests = 12
    out = HeteroSimOrchestrator(cfg).run()
    rows = out.serving_report["results"]
    assert len(rows) == 1 and rows[0]["qps"] == 4.0 and rows[0]["point_label"] == "QPS=4"
    print("PASS [open_loop_qps_comparator_keys]: same-QPS matched=1, diff-QPS unmatched by QPS, no duplicate sweep points")


if __name__ == "__main__":
    test_per_module_mode_routing_and_artifacts()
    test_config_json_loading()
    test_validation_and_comparator_edge_cases()
    test_open_loop_qps_comparator_keys()
    print("ALL orchestrator end-to-end tests PASSED")
