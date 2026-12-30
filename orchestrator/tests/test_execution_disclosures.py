#!/usr/bin/env python3
"""Tests for L4->L3->L2->L1 execution disclosures and template publish/gather gap reporting."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import E2EPipelineReport, ModuleModes, PipelineConfig, WorkloadSpec
from contracts.execution_disclosure import SCHEMA as DISCLOSURE_SCHEMA
from modules.framework_graph.src.pipeline import build_framework_bundle
from modules.kernel_isa.src.execution_binding import resolve_template_payload_policy
from modules.kernel_isa.src.lockstep_layer import (
    _binding_check_summary,
    _lockstep_execution_disclosures,
    _template_payload_summary,
)
from orchestrator import HeteroSimOrchestrator


class TestExecutionDisclosures(unittest.TestCase):
    def test_l3_disclosures_present_on_rule_spec_bundle(self) -> None:
        bundle = build_framework_bundle(mode="fast")
        ed = (bundle.provenance or {}).get("execution_disclosures") or {}
        self.assertEqual(ed.get("schema"), DISCLOSURE_SCHEMA)
        codes = {e["code"] for e in ed.get("entries") or []}
        self.assertIn("l3.rule_spec_dag_fallback", codes)
        self.assertIn("l3.analytic_hbm_budget_model", codes)
        by_code = {e["code"]: e for e in ed["entries"]}
        self.assertEqual(by_code["l3.rule_spec_dag_fallback"]["kind"], "fallback")

    def test_template_policy_discloses_basis_mismatch(self) -> None:
        tp = resolve_template_payload_policy(
            comm_ir={"validation": {"peer_bytes_per_wave": 8064, "peer_mem_ops_per_wave": 42}},
            payload_bytes_per_rank=65536,
            num_peers=7,
            grid_ctas_per_rank=2,
            waves_per_cta=2,
        )
        self.assertEqual(tp["mode"], "supplement")
        self.assertTrue(tp["basis_mismatch"])
        self.assertIn("BASIS MISMATCH", tp["unit_note"])
        self.assertEqual(tp["gap_bytes"], 65536 - 8064)

    def test_lockstep_disclosures_and_template_summary_fields(self) -> None:
        tp = resolve_template_payload_policy(
            comm_ir={"validation": {"peer_bytes_per_wave": 8064, "peer_mem_ops_per_wave": 42},
                     "primitive_counts": {"put_signal": 3}},
            payload_bytes_per_rank=65536,
            num_peers=7,
            grid_ctas_per_rank=2,
            waves_per_cta=2,
            policy="comm_ir_gap",
        )
        comm_lm = {
            "name": "L0_dispatch",
            "role": "comm",
            "binding_mode": "real_co_static_peer",
            "co_source": "flydsl_dispatch.co",
            "comm_pattern": "ep_dispatch",
            "payload_bytes_per_rank": 65536,
            "va_binding": {"source": "canonical_flat_va"},
            "binding_check": {
                "schema": "hsim.binding_check.v2",
                "ok": True,
                "plan_id": "whole_binary_cfg_v1",
                "whole_binary": True,
                "peer_binding": "uniform_round_robin",
                "va_binding_source": "canonical_flat_va",
                "replaced_spin_cbrs": 2,
                "unmatched_spin_cbrs": [11],
                "wait_binding_source": "comm_ir_folded_waits",
                "spin_wait_bindings": [{"until_source": "peers_fallback"}],
                "launch_geometry": {"provenance": "model_default", "ctas_per_gpu": 2, "waves_per_cta": 2},
                "template_policy": tp,
                "contract": {"ok": True, "violations": [], "checks": {}},
            },
        }
        comp_lm = {
            "name": "L0_fmoe",
            "role": "compute",
            "binding_mode": "synthetic_fallback",
            "co_source": "synthetic_fallback",
            "co_source_spec": "role_fallback:moe",
            "op_type": "fmoe",
        }
        lifted_meta = [comp_lm, comm_lm]
        kernel_summaries = [
            {
                "name": comp_lm["name"],
                "role": "compute",
                "co_source": comp_lm["co_source"],
                "co_source_spec": comp_lm["co_source_spec"],
                "binding_mode": comp_lm["binding_mode"],
            },
            {
                "name": comm_lm["name"],
                "role": "comm",
                "co_source": comm_lm["co_source"],
                "binding_mode": "real_co_static_peer",
                "binding_check": _binding_check_summary(comm_lm["binding_check"]),
            },
        ]
        disc = _lockstep_execution_disclosures(
            kernel_summaries, lifted_meta, phase="decode", num_gpus=8, skew_factor=1.45
        )
        self.assertEqual(disc["schema"], DISCLOSURE_SCHEMA)
        codes = {e["code"] for e in disc["entries"]}
        self.assertIn("l1.template_scaffold.L0_dispatch", codes)
        self.assertIn("l1.template_gap_basis_mismatch.L0_dispatch", codes)
        self.assertIn("l1.unmatched_spin_cbrs.L0_dispatch", codes)
        self.assertIn("l1.peer_binding_uniform.L0_dispatch", codes)
        self.assertIn("l1.compute_srd_va_anchor_heuristic", codes)
        self.assertIn("l2.kernel_source_fallback", codes)
        self.assertGreater(disc["by_stage"]["L1"], 0)
        self.assertGreater(disc["by_stage"]["L2"], 0)

        tps = _template_payload_summary(kernel_summaries)
        self.assertEqual(tps["by_mode"].get("supplement"), 1)
        self.assertEqual(tps["total_gap_bytes"], tp["gap_bytes"])
        self.assertEqual(tps["per_kernel"][0]["name"], "L0_dispatch")

    def test_orchestrator_e2e_persists_and_renders_disclosures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            from orchestrator.config import resolve_pipeline_config

            cfg = resolve_pipeline_config(
                preset="full-fast",
                overrides={
                    "profile": "inferencex_dsr1_mi300x_sglang_v0519",
                    "model": "deepseek-r1-671b",
                    "gpu": "mi300x",
                    "parallel": "ep8",
                    "workload": WorkloadSpec(concurrencies=[2], isl=512, osl=32, num_requests=4, warmup_reqs=0),
                    "out_dir": td,
                },
            )
            rep = HeteroSimOrchestrator(cfg).run()
            ed = rep.execution_disclosures
            self.assertEqual(ed.get("schema"), DISCLOSURE_SCHEMA)
            self.assertGreater(ed.get("count", 0), 0)
            self.assertGreater(ed["by_stage"]["L4"], 0)
            self.assertGreater(ed["by_stage"]["L3"], 0)
            self.assertGreater(ed["by_stage"]["L2"], 0)
            self.assertEqual(
                rep.kernel_summary["execution_disclosures_summary"]["count"], ed["count"]
            )

            reloaded = E2EPipelineReport.from_json(rep.artifacts["e2e_report"])
            self.assertEqual(reloaded.execution_disclosures["count"], ed["count"])

            # Exercise the template-gap markdown table path with a representative summary
            reloaded.kernel_summary["lockstep_layer"] = {
                "template_payload_summary": {
                    "by_mode": {"supplement": 1},
                    "total_payload_bytes_per_rank": 65536,
                    "total_real_peer_bytes_static_basis": 8064,
                    "total_gap_bytes": 57472,
                    "total_template_data_bytes_estimate": 57344,
                    "basis_warning": "unit test basis note",
                    "per_kernel": [{
                        "name": "L0_dispatch", "mode": "supplement",
                        "payload_bytes_per_rank": 65536, "real_peer_bytes": 8064,
                        "gap_bytes": 57472, "template_data_bytes_estimate": 57344,
                        "publish_inst_lines": 1, "publish_repeat": 1,
                        "gather_inst_lines": 1, "gather_repeat": 1,
                        "signal_dedup": "not_applied_flag_va_unmapped",
                    }],
                }
            }
            from contracts import ServingMetricsReport
            from modules.serving import analyze_serving_report
            sv_analysis = analyze_serving_report(ServingMetricsReport.from_dict(reloaded.serving_report))
            md = HeteroSimOrchestrator.format_e2e_markdown(reloaded, sv_analysis)
            self.assertIn("Execution Disclosures", md)
            self.assertIn("模板 publish/gather 差额落点", md)
            self.assertIn("L0_dispatch", md)
            self.assertIn("57472", md)
            with open(rep.artifacts["e2e_report_md"], "r", encoding="utf-8") as f:
                disk_md = f.read()
            self.assertIn("Execution Disclosures", disk_md)

    def test_parametric_real_co_eliminates_basis_mismatch(self) -> None:
        sample_ops = [
            {"op": "LABEL", "name": "L0"},
            {"op": "LD", "nlines": 4, "mods": ["sc0"]},
            {"op": "ST", "nlines": 4, "mods": ["sc0", "sc1"]},
            {"op": "CBR", "target": "L0", "mode": "loop", "trip": 4},
            {"op": "EXIT"},
        ]
        tp = resolve_template_payload_policy(
            comm_ir={"validation": {"peer_bytes_per_wave": 1024, "peer_mem_ops_per_wave": 2},
                     "primitive_counts": {"put_signal": 1}},
            payload_bytes_per_rank=65536,
            num_peers=7,
            grid_ctas_per_rank=2,
            waves_per_cta=4,
            policy="parametric_real_co",
            ops=sample_ops,
        )
        self.assertEqual(tp["mode"], "parametric_real_co")
        self.assertFalse(tp["basis_mismatch"])
        self.assertEqual(tp["gap_bytes"], 0)
        self.assertEqual(tp["publish_inst_lines"], 0)
        self.assertEqual(tp["gather_inst_lines"], 0)
        self.assertGreater(tp["real_dynamic_peer_bytes_per_rank"], 0)

        comm_lm = {
            "name": "L0_param_dispatch",
            "role": "comm",
            "binding_mode": "real_co_static_peer",
            "co_source": "flydsl_dispatch.co",
            "comm_pattern": "ep_dispatch",
            "payload_bytes_per_rank": 65536,
            "va_binding": {"source": "canonical_flat_va"},
            "binding_check": {
                "schema": "hsim.binding_check.v2",
                "ok": True,
                "plan_id": "whole_binary_cfg_v1",
                "whole_binary": True,
                "peer_binding": "routing_weighted",
                "va_binding_source": "canonical_flat_va",
                "replaced_spin_cbrs": 1,
                "unmatched_spin_cbrs": [],
                "wait_binding_source": "comm_ir.folded_waits->block_pc",
                "signal_anchor": {"anchor_idx": 10, "first_wait_idx": 20, "placement": "cfg_dominator_in_place"},
                "spin_wait_bindings": [{"until_source": "peers_fallback"}],
                "launch_geometry": {"provenance": "exact_arch_co", "ctas_per_gpu": 2, "waves_per_cta": 4},
                "template_policy": tp,
                "contract": {"ok": True, "violations": [], "checks": {"causal_signal_placement": True}},
            },
        }
        ks = [{
            "name": "L0_param_dispatch",
            "role": "comm",
            "co_source": "flydsl_dispatch.co",
            "binding_mode": "real_co_static_peer",
            "binding_check": _binding_check_summary(comm_lm["binding_check"]),
        }]
        disc = _lockstep_execution_disclosures(ks, [comm_lm], phase="decode", num_gpus=8)
        codes = {e["code"] for e in disc["entries"]}
        self.assertIn("l1.template_scaffold.L0_param_dispatch", codes)
        self.assertNotIn("l1.template_gap_basis_mismatch.L0_param_dispatch", codes)
        self.assertNotIn("l1.signal_pre_body_hoisted.L0_param_dispatch", codes)

    def test_severity_and_direction_classification_and_summary(self) -> None:
        from contracts.execution_disclosure import disclosure, summarize_disclosures

        e1 = disclosure("L1", "l1.signal_pre_body_hoisted.x", "bias", "hoisted")
        self.assertEqual(e1["severity"], "critical")
        self.assertEqual(e1["direction"], "optimistic")
        e2 = disclosure("L1", "l1.flydsl_persistent_split_granularity", "approximation", "split")
        self.assertEqual(e2["severity"], "major")
        self.assertEqual(e2["direction"], "pessimistic")
        e3 = disclosure("L1", "l1.nested_loop_budget_cap.x", "approximation", "cap")
        self.assertEqual(e3["severity"], "info")
        self.assertEqual(e3["direction"], "uncertain")

        s = summarize_disclosures([e1, e2, e3])
        self.assertEqual(s["by_severity"], {"critical": 1, "major": 1, "info": 1})
        self.assertEqual(s["by_direction"], {"optimistic": 1, "pessimistic": 1, "uncertain": 1})
        with self.assertRaises(ValueError):
            disclosure("L1", "bad.sev", "bias", "d", severity="extreme")
        with self.assertRaises(ValueError):
            disclosure("L1", "bad.dir", "bias", "d", direction="sideways")

    def test_g3_sensitivity_envelope_in_e2e_report_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            from orchestrator.config import resolve_pipeline_config

            cfg = resolve_pipeline_config(
                preset="full-fast",
                overrides={
                    "profile": "inferencex_dsr1_mi300x_sglang_v0519",
                    "model": "deepseek-r1-671b",
                    "gpu": "mi300x",
                    "parallel": "ep8",
                    "workload": WorkloadSpec(concurrencies=[2], isl=512, osl=32, num_requests=4, warmup_reqs=0),
                    "out_dir": td,
                },
            )
            rep = HeteroSimOrchestrator(cfg).run()
            ed = rep.execution_disclosures
            self.assertIn("by_severity", ed)
            self.assertIn("by_direction", ed)
            g3 = ed.get("g3_sensitivity_envelope") or {}
            self.assertEqual(g3.get("schema"), "hsim.g3_sensitivity_envelope.v1")
            self.assertGreater(g3.get("active_axes_count", 0), 0)
            self.assertLessEqual(g3["rss_delta_pct"]["lower"], 0.0)
            self.assertGreaterEqual(g3["rss_delta_pct"]["upper"], 0.0)
            with open(rep.artifacts["e2e_report_md"], "r", encoding="utf-8") as f:
                md = f.read()
            self.assertIn("G3 缺失真实硬件假设敏感性区间", md)
            self.assertIn("| 阶段 | 严重度 | 方向 |", md)

    def test_image_graph_adapters_and_mtp_nextn_from_refreshed_catalog(self) -> None:
        import json
        from modules.framework_graph.src.image_graph import (
            _GRAPH_ADAPTERS,
            build_image_execution_graph,
            list_graph_adapters,
            register_graph_adapter,
        )

        self.assertIn("sglang_deepseek", list_graph_adapters())
        try:
            register_graph_adapter("dummy_test", lambda **kw: {"graph_structure": "dummy"})
            self.assertIn("dummy_test", list_graph_adapters())
            self.assertEqual(
                build_image_execution_graph(model_spec={}, adapter="dummy_test"),
                {"graph_structure": "dummy"},
            )
        finally:
            _GRAPH_ADAPTERS.pop("dummy_test", None)

        cat_dir = os.path.join(
            REPO_ROOT, "runs", "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
        )
        info_p = os.path.join(cat_dir, "dryrun", "deepseek_exec_info.json")
        if not os.path.isfile(info_p):
            self.skipTest("local image catalog not present")
        with open(info_p, "r", encoding="utf-8") as f:
            info = json.load(f)
        if not info.get("call_plans"):
            self.skipTest("call_plans not refreshed yet")
        with open(os.path.join(cat_dir, "dryrun", "runtime_probe.json"), "r", encoding="utf-8") as f:
            probe = json.load(f)
        with open(os.path.join(cat_dir, "dryrun", "framework_profile.json"), "r", encoding="utf-8") as f:
            prof = json.load(f)
        g = build_image_execution_graph(
            model_spec={
                "name": "deepseek-r1-671b", "hidden_size": 7168, "num_hidden_layers": 61,
                "num_routed_experts": 256, "num_experts_per_tok": 8, "vocab_size": 129280,
            },
            profile=prof, runtime_probe=probe, deepseek_exec_info=info,
            parallel="ep8", gfx_arch="gfx942",
        )
        self.assertIsNotNone(g)
        self.assertEqual(g["graph_structure"], "image_source_dag")
        self.assertGreaterEqual(len(g.get("mtp_draft_ops") or []), 3)
        self.assertTrue(g["image_graph"]["mtp_nextn_available"])
        self.assertTrue(g["image_graph"]["mixed_batch_supported"])

        old_cat = os.environ.get("HSIM_IMAGE_CATALOG_DIR")
        os.environ["HSIM_IMAGE_CATALOG_DIR"] = cat_dir
        try:
            bundle = build_framework_bundle(mode="fast")
        finally:
            if old_cat is None:
                os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            else:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
        ed = (bundle.provenance or {}).get("execution_disclosures") or {}
        codes = {e["code"] for e in ed.get("entries") or []}
        self.assertTrue(
            bool(codes & {"l3.image_branch_static_resolution", "l3.image_symbolic_execution"}),
            f"Expected image-source resolution disclosure in {codes}",
        )
        self.assertNotIn("l3.rule_spec_dag_fallback", codes)


if __name__ == "__main__":
    unittest.main()
