#!/usr/bin/env python3
"""End-to-end information-flow integrity & error-source elimination tests (P0 + P1 + P2)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import PipelineConfig, WorkloadSpec, build_system_topology
from contracts.schemas import ModuleModes
from modules.framework_graph.src.image_graph import build_image_execution_graph
import argparse
from modules.serving.src.step_oracle import HeteroSimStepOracle
from modules.microarch.python.fabric_topology import write_fabric_topology
from orchestrator.cli import _add_common_pipeline_args, _build_cfg_from_args
from orchestrator.pipeline import HeteroSimOrchestrator


class TestInformationFlowIntegrity(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0: Bidirectional CLI flag forwarding, warmup_reqs=auto, gpus_per_node
    # ------------------------------------------------------------------
    def test_cli_negative_flags_warmup_auto_and_gpus_per_node(self) -> None:
        parser = argparse.ArgumentParser()
        _add_common_pipeline_args(parser)
        args = parser.parse_args([
            "--preset", "full-cycle",
            "--no-enable-cosim",
            "--no-fabric-topology",
            "--no-l2-warm-residency",
            "--no-multi-stream-overlap",
            "--no-all-loops",
            "--no-with-microscope",
            "--no-strict-layer-trace",
            "--full-grid",
            "--warmup-reqs", "auto",
            "--gpus-per-node", "16",
            "--megamoe-fused", "on",
            "--batch-tokens", "64",
        ])
        cfg = _build_cfg_from_args(args)
        self.assertFalse(cfg.enable_cosim)
        self.assertFalse(cfg.fabric_topology)
        self.assertFalse(cfg.l2_warm_residency)
        self.assertFalse(cfg.multi_stream_overlap)
        self.assertFalse(cfg.all_loops)
        self.assertFalse(cfg.with_microscope)
        self.assertFalse(cfg.strict_layer_trace)
        self.assertTrue(cfg.lockstep_full_grid)
        self.assertIsNone(cfg.workload.warmup_reqs)
        self.assertEqual(cfg.gpus_per_node, 16)
        self.assertEqual(cfg.lockstep_megamoe_fused, "on")
        self.assertEqual(cfg.batch_tokens, 64)

        args_zero = parser.parse_args(["--preset", "full-fast", "--warmup-reqs", "0", "--no-full-grid"])
        cfg_zero = _build_cfg_from_args(args_zero)
        self.assertEqual(cfg_zero.workload.warmup_reqs, 0)
        self.assertFalse(cfg_zero.lockstep_full_grid)

    # ------------------------------------------------------------------
    # P1: L3 & L4 precision propagation + dynamic L2+MALL micro-overlap
    # ------------------------------------------------------------------
    def test_image_graph_no_hardcoded_weight_bpe_1_and_dispatch_prec(self) -> None:
        from modules.framework_graph.tests.test_image_graph import _MODEL, _RT, _plans_for_tests

        m_bf16 = dict(_MODEL)
        m_bf16["weight_precision"] = "bf16"
        m_bf16["attn_precision"] = "bf16"
        m_bf16["moe_precision"] = "bf16"
        m_bf16["weight_bytes_per_param"] = 2.0
        g_bf16 = build_image_execution_graph(
            model_spec=m_bf16,
            profile={
                "framework": "sglang",
                "use_aiter": True,
                "fused_decode_mla": True,
                "moe_a2a_backend": "mori",
                "aiter_fmoe_2stage": True,
                "tp_size": 1,
                "dp_size": 8,
                "ep_size": 8,
                "enable_dp_attention": True,
            },
            runtime_probe=dict(_RT),
            deepseek_exec_info={"call_plans": _plans_for_tests(), "call_plan_files": {}, "files": []},
            parallel="ep8",
            gfx_arch="gfx942",
        )
        self.assertIsNotNone(g_bf16)
        all_ops = list(g_bf16.get("dense_layer_ops") or []) + list(g_bf16.get("moe_layer_ops") or [])
        self.assertGreater(len(all_ops), 5)
        for op in all_ops:
            # No op should silently force weight_bpe=1.0
            self.assertNotEqual(op.get("weight_bpe"), 1.0, f"Hardcoded weight_bpe=1.0 found on {op}")
        disp_ops = [op for op in all_ops if op.get("op_type") == "comm_ep_dispatch"]
        self.assertGreater(len(disp_ops), 0)
        for dop in disp_ops:
            self.assertEqual((dop.get("params") or {}).get("precision"), "bf16")

    def test_step_oracle_precision_derivation_dispatch_quant_and_custom_l2_mall(self) -> None:
        base_model = {
            "name": "deepseek-r1-671b",
            "H": 7168,
            "n_layers": 61,
            "n_dense": 3,
            "n_moe": 58,
            "n_routed": 256,
            "topk": 8,
            "moe_precision": "fp8",
            "weight_precision": "fp8",
            "weight_bytes_per_param": 1.03125,
            "act_bpe": 2.0,
        }
        gpu_default = {"name": "mi300x", "gfx_arch": "gfx942", "num_gpus": 8, "l2_mb": 32.0, "mall_mb": 256.0}
        gpu_custom = {"name": "custom_big", "gfx_arch": "gfx942", "num_gpus": 8, "l2_mb": 128.0, "mall_mb": 512.0}

        so_default = HeteroSimStepOracle(cache=None, model=dict(base_model), gpu=gpu_default, profile={}, parallel="ep8")
        so_custom = HeteroSimStepOracle(cache=None, model=dict(base_model), gpu=gpu_custom, profile={}, parallel="ep8")

        # _resolve_precision must derive BPE from prec_override when bpe_override is None
        pr_bf16, bpe_bf16 = so_default._resolve_precision("moe", "bf16", None)
        pr_fp8, bpe_fp8 = so_default._resolve_precision("moe", "fp8", None)
        pr_fp4, bpe_fp4 = so_default._resolve_precision("moe", "fp4", None)
        self.assertEqual(pr_bf16, "bf16")
        self.assertAlmostEqual(bpe_bf16, 2.0)
        self.assertEqual(pr_fp8, "fp8")
        self.assertAlmostEqual(bpe_fp8, 1.03125)
        self.assertEqual(pr_fp4, "fp4")
        self.assertAlmostEqual(bpe_fp4, 0.53125)

        # _resolve_dispatch_quant must NOT hardcode FP8 1.0B
        dt_bf16, db_bf16 = so_default._resolve_dispatch_quant({"precision": "bf16"})
        dt_fp8, db_fp8 = so_default._resolve_dispatch_quant({"precision": "fp8"})
        dt_fp4, db_fp4 = so_default._resolve_dispatch_quant({"precision": "fp4"})
        self.assertEqual(dt_bf16, "bf16")
        self.assertAlmostEqual(db_bf16, 2.0)
        self.assertEqual(dt_fp8, "fp8")
        self.assertAlmostEqual(db_fp8, 1.0)
        self.assertEqual(dt_fp4, "fp4")
        self.assertAlmostEqual(db_fp4, 0.53125)
        self.assertGreater(db_bf16, db_fp8)
        self.assertGreater(db_fp8, db_fp4)

        # _resolve_l2_mall_bytes must reflect custom GPU L2+MALL instead of hardcoded 288 MB
        self.assertAlmostEqual(so_default._resolve_l2_mall_bytes(), 288.0 * 1024 * 1024)
        self.assertAlmostEqual(so_custom._resolve_l2_mall_bytes(), 640.0 * 1024 * 1024)

    # ------------------------------------------------------------------
    # P1: Real Scale-Up topologies & >8 gpus_per_node in contracts/topology.py
    # ------------------------------------------------------------------
    def test_topology_supports_16_gpus_per_node_and_real_scaleup_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 16 GPUs/node NVSwitch topology
            cal_sw = os.path.join(td, "io_nvswitch.json")
            with open(cal_sw, "w", encoding="utf-8") as f:
                json.dump({
                    "enabled": 1,
                    "arch": {"mi300x": {
                        "scale_up_topology": "nvswitch",
                        "gpus_per_node": 16,
                        "xgmi_links_per_gpu": 18,
                        "xgmi_raw_gbs": 50.0,
                        "scale_up_switch_lat_us": 0.2,
                        "scale_up_packet_loss_rate": 0.01,
                        "scale_up_retry_lat_us": 1.5,
                    }},
                }, f)
            topo_sw = build_system_topology(arch="mi300x", gpus=16, nodes=1, gpus_per_node=16, io_cal_path=cal_sw)
            self.assertEqual(topo_sw.gpus_per_node, 16)
            self.assertEqual(topo_sw.nodes, 1)
            die_ids = {d.id for d in topo_sw.dies}
            self.assertIn("scaleup-sw-n0", die_ids)
            sw_links = [lk for lk in topo_sw.links if lk.dst == "scaleup-sw-n0" or lk.src == "scaleup-sw-n0"]
            self.assertEqual(len(sw_links), 16)  # 16 bidirectional GPU<->switch links
            self.assertTrue(all(lk.bidirectional for lk in sw_links))

            # Ring topology on 8 GPUs: each GPU connects only to 2 neighbors (8 bidirectional links)
            cal_ring = os.path.join(td, "io_ring.json")
            with open(cal_ring, "w", encoding="utf-8") as f:
                json.dump({"enabled": 1, "arch": {"mi300x": {"scale_up_topology": "ring", "xgmi_links_per_gpu": 2, "xgmi_raw_gbs": 64.0}}}, f)
            topo_ring = build_system_topology(arch="mi300x", gpus=8, nodes=1, gpus_per_node=8, io_cal_path=cal_ring)
            ring_xgmi = [lk for lk in topo_ring.links if lk.kind == "xgmi"]
            self.assertEqual(len(ring_xgmi), 8)
            self.assertTrue(all(lk.bidirectional for lk in ring_xgmi))

            # Geometric packet-loss retransmission physics
            cal_no_loss = os.path.join(td, "io_noloss.json")
            with open(cal_no_loss, "w", encoding="utf-8") as f:
                json.dump({"enabled": 1, "arch": {"mi300x": {"xgmi_raw_gbs": 100.0, "xgmi_prop_us": 0.5, "scale_up_packet_loss_rate": 0.0}}}, f)
            cal_loss = os.path.join(td, "io_loss.json")
            with open(cal_loss, "w", encoding="utf-8") as f:
                json.dump({
                    "enabled": 1,
                    "arch": {"mi300x": {
                        "xgmi_raw_gbs": 100.0,
                        "xgmi_prop_us": 0.5,
                        "scale_up_packet_loss_rate": 0.1,
                        "scale_up_retry_lat_us": 2.0,
                    }},
                }, f)
            t0 = build_system_topology(arch="mi300x", gpus=4, nodes=1, gpus_per_node=4, io_cal_path=cal_no_loss)
            t1 = build_system_topology(arch="mi300x", gpus=4, nodes=1, gpus_per_node=4, io_cal_path=cal_loss)
            l0 = next(lk for lk in t0.links if lk.kind == "xgmi")
            l1 = next(lk for lk in t1.links if lk.kind == "xgmi")
            self.assertAlmostEqual(l1.bandwidth_gbps, l0.bandwidth_gbps * 0.9, places=2)
            # Expected retrans delta = (0.1 / 0.9) * (2.0 + 2 * 0.5) = 0.3333 us
            self.assertAlmostEqual(l1.latency_us - l0.latency_us, (0.1 / 0.9) * (2.0 + 2.0 * 0.5), places=3)

    # ------------------------------------------------------------------
    # P1: C++ heterosim_cpu custom HW JSON + fractional HBM burst + no double-counted fabric latency
    # ------------------------------------------------------------------
    def test_cpp_engine_custom_hw_override_and_fabric_no_double_counting(self) -> None:
        bin_path = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")
        self.assertTrue(os.path.isfile(bin_path), "heterosim_cpu binary missing")

        def _parse_cycles(stdout: str) -> int:
            m = re.search(r"cycles[=:\s]+(\d+)", stdout)
            self.assertIsNotNone(m, f"Could not parse cycles from:\n{stdout}")
            return int(m.group(1))

        with tempfile.TemporaryDirectory() as td:
            # 1. Fractional HBM burst sensitivity at high bandwidth (>8 TB/s where integer burst used to saturate at 1!)
            hw_slow = os.path.join(td, "hw_slow.json")
            hw_fast = os.path.join(td, "hw_fast.json")
            with open(hw_slow, "w", encoding="utf-8") as f:
                json.dump({"gpu": {"hbm_peak_gbps": 4000.0, "hbm_stream_eff": 0.85, "l2_mb_total": 32.0, "mall_mb": 256.0}}, f)
            with open(hw_fast, "w", encoding="utf-8") as f:
                json.dump({"gpu": {"hbm_peak_gbps": 16000.0, "hbm_stream_eff": 0.95, "l2_mb_total": 96.0, "mall_mb": 512.0}}, f)

            trace_p = os.path.join(REPO_ROOT, "modules", "microarch", "tests", "frfcfs_stress.htr")
            r_slow = subprocess.check_output([
                bin_path, "--arch", "mi300x-hf", "--xcds", "1", "--cus", "16", "--waves", "8",
                "--trace", trace_p, "--fidelity", "cycle", "--arch-override-json", hw_slow,
            ], text=True)
            r_fast = subprocess.check_output([
                bin_path, "--arch", "mi300x-hf", "--xcds", "1", "--cus", "16", "--waves", "8",
                "--trace", trace_p, "--fidelity", "cycle", "--arch-override-json", hw_fast,
            ], text=True)
            c_slow = _parse_cycles(r_slow)
            c_fast = _parse_cycles(r_fast)
            self.assertLess(c_fast, c_slow, f"Expected faster HBM/L2 custom HW ({c_fast}) < slower ({c_slow})")

            # 2. FabricFeedbackBackend must reflect real fabric latency without legacy ST_LINK double-counting
            cal_fast = os.path.join(td, "cal_fast.json")
            cal_slow = os.path.join(td, "cal_slow.json")
            with open(cal_fast, "w", encoding="utf-8") as f:
                json.dump({"enabled": 1, "arch": {"mi300x": {"xgmi_raw_gbs": 400.0, "xgmi_prop_us": 0.05}}}, f)
            with open(cal_slow, "w", encoding="utf-8") as f:
                json.dump({"enabled": 1, "arch": {"mi300x": {"xgmi_raw_gbs": 20.0, "xgmi_prop_us": 3.0}}}, f)
            topo_fast_p = os.path.join(td, "topo_fast.json")
            topo_slow_p = os.path.join(td, "topo_slow.json")
            write_fabric_topology(topo_fast_p, build_system_topology(arch="mi300x", gpus=2, nodes=1, gpus_per_node=2, io_cal_path=cal_fast))
            write_fabric_topology(topo_slow_p, build_system_topology(arch="mi300x", gpus=2, nodes=1, gpus_per_node=2, io_cal_path=cal_slow))

            # Create a valid remote-read HTR trace (explicit peer=1 on LD instruction)
            rem_htr = os.path.join(td, "rem_probe.htr")
            with open(rem_htr, "w", encoding="utf-8") as f:
                f.write(
                    "WG gpu=0 xcd=0 vgprs=48 lds=0\n"
                    "WAVE\n"
                    "LD 0x10000000 1 sc0 peer=1\n"
                    "WAITCNT 0 -1\n"
                    "EXIT\n"
                    "ENDWAVE\n"
                    "ENDWG\n"
                )
            rf = subprocess.check_output([
                bin_path, "--arch", "mi300x-8g", "--gpus", "2", "--xcds", "1", "--cus", "1", "--waves", "1",
                "--trace", rem_htr, "--fabric-topology", topo_fast_p,
            ], text=True)
            rs = subprocess.check_output([
                bin_path, "--arch", "mi300x-8g", "--gpus", "2", "--xcds", "1", "--cus", "1", "--waves", "1",
                "--trace", rem_htr, "--fabric-topology", topo_slow_p,
            ], text=True)
            self.assertIn("[FabricTopology]", rf)
            self.assertIn("[FabricTopology]", rs)
            cf = _parse_cycles(rf)
            cs = _parse_cycles(rs)
            self.assertLess(cf, cs, f"Expected fast fabric ({cf} cyc) < slow fabric ({cs} cyc)")
            mf_g0 = re.search(r"G0=(\d+)", rf)
            ms_g0 = re.search(r"G0=(\d+)", rs)
            mf_lat = re.search(r"fabric_extra_lat_cycles=(\d+)", rf)
            ms_lat = re.search(r"fabric_extra_lat_cycles=(\d+)", rs)
            self.assertIsNotNone(mf_g0)
            self.assertIsNotNone(ms_g0)
            self.assertIsNotNone(mf_lat)
            self.assertIsNotNone(ms_lat)
            g0_fast, g0_slow = int(mf_g0.group(1)), int(ms_g0.group(1))
            lat_fast, lat_slow = int(mf_lat.group(1)), int(ms_lat.group(1))
            self.assertLess(lat_fast, 200)
            self.assertGreater(lat_slow, 6000)
            # Fast fabric (0.05us ~ 106 cyc) must NOT suffer legacy ~1000-cycle ST_LINK double-counting!
            self.assertLess(g0_fast, 1200, f"Fast fabric G0 cycles ({g0_fast}) appears to still double-count legacy ST_LINK latency!")
            self.assertGreater(g0_slow - g0_fast, 5800)

    # ------------------------------------------------------------------
    # P2: Offline image ingest unlimited max_cos + truncation & proxy disclosures
    # ------------------------------------------------------------------
    def test_disclosures_include_ingest_truncation_proxy_and_custom_hw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cat_dir = os.path.join(td, "cat")
            os.makedirs(cat_dir, exist_ok=True)
            with open(os.path.join(cat_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "schema": "hsim.image_catalog.v1",
                    "ingest_diagnostics": {
                        "packing_skips": {"budget_files": 2, "budget_mb": 0, "fatbin_tu_cap": 5},
                        "fatbin_truncation": {"max_cos_per_lib": 256, "files_truncated": 1, "tus_dropped": 5},
                        "triton_aot_proxy_roles": ["glue_rmsnorm", "glue_quant"],
                    },
                }, f)
            hw_p = os.path.join(td, "custom_hw.json")
            with open(hw_p, "w", encoding="utf-8") as f:
                json.dump({"gpu": {"l2_mb_total": 64.0, "hbm_peak_gbps": 8000.0}, "io": {"gpus_per_node": 16}}, f)

            cfg = PipelineConfig(
                modes=ModuleModes(framework_graph="fast", kernel_isa="cycle", microarch="cycle", serving="fast"),
                dryrun_pack_dir=cat_dir,
            )
            orch = HeteroSimOrchestrator(cfg)
            old_cat = os.environ.get("HSIM_IMAGE_CATALOG_DIR")
            old_hw = os.environ.get("HSIM_CUSTOM_HW_JSON")
            os.environ["HSIM_IMAGE_CATALOG_DIR"] = cat_dir
            os.environ["HSIM_CUSTOM_HW_JSON"] = hw_p
            try:
                entries = orch._collect_oracle_and_lockstep_disclosures(
                    bundle=None,
                    kernel_summary={"lockstep_layer": {"l4_applied_steps": 3}},
                    oracle=None,
                )
            finally:
                if old_cat is None:
                    os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
                else:
                    os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
                if old_hw is None:
                    os.environ.pop("HSIM_CUSTOM_HW_JSON", None)
                else:
                    os.environ["HSIM_CUSTOM_HW_JSON"] = old_hw

            by_code = {e["code"]: e for e in entries}
            self.assertIn("l4.closed_loop_lockstep_bucketing_and_caching", by_code)
            buck_detail = by_code["l4.closed_loop_lockstep_bucketing_and_caching"]["detail"]
            self.assertNotIn("<=64", buck_detail)
            self.assertIn("256, 512", buck_detail)
            self.assertIn("l2.static_cfg_synthetic_va", by_code)
            self.assertIn("l1.lookahead_window_causality", by_code)
            self.assertIn("l1.event_wait_zero_poll_traffic", by_code)
            self.assertIn("l2.image_ingest_truncation", by_code)
            self.assertEqual(by_code["l2.image_ingest_truncation"]["quantification"]["fatbin_tus_dropped"], 5)
            self.assertIn("l2.triton_aot_proxy_kernels", by_code)
            self.assertEqual(
                by_code["l2.triton_aot_proxy_kernels"]["quantification"]["triton_aot_proxy_roles"],
                ["glue_quant", "glue_rmsnorm"],
            )
            self.assertIn("l1.custom_hw_and_io_overrides_active", by_code)


if __name__ == "__main__":
    unittest.main()
