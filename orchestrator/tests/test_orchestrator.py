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


def test_per_module_mode_routing_and_artifacts():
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

        # Check all expected stage artifacts exist and reload cleanly
        for k in ("framework_bundle", "serving_report", "e2e_report", "e2e_report_md"):
            assert os.path.exists(rep_mixed.artifacts[k]), f"Missing artifact: {k}"
        reloaded = E2EPipelineReport.from_json(rep_mixed.artifacts["e2e_report"])
        assert reloaded.modes["serving"] == "cycle"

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


if __name__ == "__main__":
    test_per_module_mode_routing_and_artifacts()
    test_config_json_loading()
    print("ALL orchestrator end-to-end tests PASSED")
