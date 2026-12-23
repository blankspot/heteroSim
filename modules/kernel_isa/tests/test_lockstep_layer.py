"""
Integration & unit tests for Arbitrary N-GPU, Full-Payload,
Cross-Layer Continuous Lockstep Real `.co` Execution.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from modules.kernel_isa.src.lockstep_layer import (
    lift_real_co_for_lockstep,
    resolve_real_co_for_role,
    run_lockstep_layer_simulation,
    write_lockstep_fabric_routes,
)
from orchestrator.config import resolve_pipeline_config


class TestLockstepLayer(unittest.TestCase):
    def test_preset_isolation_full_cycle_vs_lockstep_layer(self) -> None:
        fc = resolve_pipeline_config(preset="full-cycle")
        self.assertFalse(fc.lockstep_layer)
        self.assertEqual(fc.modes.microarch, "cycle")
        self.assertTrue(fc.strict_layer_trace)

        ls = resolve_pipeline_config(preset="lockstep-layer")
        self.assertTrue(ls.lockstep_layer)
        self.assertEqual(ls.modes.microarch, "cycle")
        self.assertTrue(ls.strict_layer_trace)
        self.assertTrue(ls.with_microscope)

    def test_real_co_resolution_and_rocprofv3_override_provenance(self) -> None:
        co_path, co_name = resolve_real_co_for_role("allreduce_rmsnorm", "mi300x")
        self.assertTrue(os.path.isfile(co_path), f"Expected real .co binary, got {co_path}")
        self.assertTrue(co_name.endswith(".co"))

        with tempfile.TemporaryDirectory() as td:
            htr_static = os.path.join(td, "static.htr")
            meta_static = lift_real_co_for_lockstep(
                co_path=co_path,
                out_htr_path=htr_static,
                kernel_name="test_ar",
                role="comm",
                num_gpus=4,
                per_rank_ctas=[2, 2, 2, 2],
                waves_per_cta=2,
                xcds_per_gpu=1,
            )
            self.assertEqual(meta_static["binding_mode"], "real_co_static_peer")
            self.assertGreater(meta_static["lifted_signal_ops"], 0)
            self.assertGreater(meta_static["lifted_spin_waits"], 0)

            dummy_trace = os.path.join(td, "rocprofv3_va.json")
            with open(dummy_trace, "w", encoding="utf-8") as f:
                json.dump({"events": []}, f)
            htr_override = os.path.join(td, "override.htr")
            meta_override = lift_real_co_for_lockstep(
                co_path=co_path,
                out_htr_path=htr_override,
                kernel_name="test_ar_ov",
                role="comm",
                num_gpus=4,
                per_rank_ctas=[2, 2, 2, 2],
                waves_per_cta=2,
                xcds_per_gpu=1,
                addr_trace_path=dummy_trace,
            )
            self.assertEqual(meta_override["binding_mode"], "real_co_rocprofv3")

    def test_4gpu_continuous_lockstep_skew_and_l2_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = run_lockstep_layer_simulation(
                out_dir=td,
                num_gpus=4,
                gpus_per_node=8,
                gpu_arch="mi300x",
                batch_tokens=16,
                hidden_dim=7168,
                phase="decode",
                skew_factor=2.0,
                fidelity="cycle",
                xcds_override=1,
                cus_override=2,
                max_ctas_per_rank=2,
                timeout_sec=120,
            )
            self.assertEqual(report["schema"], "hsim.lockstep_layer_report.v1")
            self.assertEqual(report["num_gpus"], 4)
            self.assertEqual(report["num_nodes"], 1)
            self.assertFalse(report["multi_node"])
            self.assertGreaterEqual(report["kernel_count"], 4)
            self.assertGreaterEqual(report["real_co_kernels"], 4)
            self.assertGreater(report["total_cycles"], 0)
            self.assertGreater(report["total_us"], 0.0)
            self.assertEqual(len(report["records"]), report["kernel_count"] * 4)

            # Verify continuous global clock & cross-kernel skew propagation
            k1_records = [r for r in report["records"] if r["kernel_idx"] == 1]
            self.assertEqual(len(k1_records), 4)
            self.assertTrue(all(r["start_cycle"] > 0 for r in k1_records))
            self.assertGreater(report["max_arrival_skew_us"], 0.0)

            # Verify early GPU accumulates causal barrier wait in comm kernel
            comm_kidxs = {k["index"] for k in report["kernels"] if k["role"] == "comm"}
            comm_records = [r for r in report["records"] if r["kernel_idx"] in comm_kidxs]
            self.assertGreater(len(comm_records), 0)
            self.assertTrue(any(r["stall_event"] > 0 for r in comm_records))
            self.assertGreater(report["total_remote_lines"], 0)

            # Verify cross-kernel L2/MALL cache preservation (no L2 flush between kernels)
            self.assertGreater(
                report["cross_kernel_l2_hits"] + report["cross_kernel_ic_hits"], 0
            )

            # Verify Perfetto JSON export
            self.assertTrue(os.path.isfile(report["perfetto_path"]))
            with open(report["perfetto_path"], "r", encoding="utf-8") as f:
                pf = json.load(f)
            self.assertIn("traceEvents", pf)
            self.assertGreater(len(pf["traceEvents"]), 0)

    def test_16gpu_multinode_scale_out_lockstep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            routes_path = os.path.join(td, "routes16.json")
            topo = write_lockstep_fabric_routes(
                routes_path, gpu_arch="mi300x", num_gpus=16, gpus_per_node=8
            )
            self.assertEqual(topo["num_gpus"], 16)
            self.assertEqual(topo["num_nodes"], 2)
            self.assertTrue(topo["multi_node"])

            report = run_lockstep_layer_simulation(
                out_dir=os.path.join(td, "run16"),
                num_gpus=16,
                gpus_per_node=8,
                gpu_arch="mi300x",
                batch_tokens=16,
                hidden_dim=7168,
                phase="decode",
                skew_factor=1.6,
                fidelity="cycle",
                xcds_override=1,
                cus_override=2,
                max_ctas_per_rank=1,
                timeout_sec=180,
            )
            self.assertEqual(report["num_gpus"], 16)
            self.assertEqual(report["num_nodes"], 2)
            self.assertTrue(report["multi_node"])
            self.assertEqual(len(report["records"]), report["kernel_count"] * 16)
            gpu_ids = {r["gpu_id"] for r in report["records"]}
            self.assertEqual(gpu_ids, set(range(16)))
            self.assertGreater(report["total_remote_lines"], 0)
            self.assertTrue(os.path.isfile(report["report_path"]))

    def test_heterogeneous_dense_and_moe_layer_plan_and_execution(self):
        from modules.kernel_isa.src.lockstep_layer import resolve_lockstep_layer_plan

        rep_plan = resolve_lockstep_layer_plan("representative", num_layers=61, dense_layers=3, moe_layers=58)
        self.assertEqual(rep_plan, [{"index": 0, "kind": "dense"}, {"index": 3, "kind": "moe"}])

        all_plan = resolve_lockstep_layer_plan("all", num_layers=61, dense_layers=3, moe_layers=58)
        self.assertEqual(len(all_plan), 61)
        self.assertEqual(sum(1 for x in all_plan if x["kind"] == "dense"), 3)
        self.assertEqual(sum(1 for x in all_plan if x["kind"] == "moe"), 58)

        custom_plan = resolve_lockstep_layer_plan("0-2,3,60", num_layers=61, dense_layers=3, moe_layers=58)
        self.assertEqual([x["index"] for x in custom_plan], [0, 1, 2, 3, 60])

        with tempfile.TemporaryDirectory(prefix="hsim_lockstep_het_") as tmpdir:
            report = run_lockstep_layer_simulation(
                out_dir=tmpdir,
                num_gpus=4,
                gpus_per_node=8,
                gpu_arch="mi300x",
                batch_tokens=16,
                hidden_dim=4096,
                phase="decode",
                fidelity="cycle",
                layers_spec="representative",
                num_layers=61,
                dense_layers=3,
                moe_layers=58,
                xcds_override=2,
                cus_override=2,
                max_ctas_per_rank=2,
            )
            self.assertEqual(report["layers_spec"], "representative")
            self.assertEqual(report["selected_layers"], [{"index": 0, "kind": "dense"}, {"index": 3, "kind": "moe"}])
            self.assertEqual(report["kernel_count"], 10)
            self.assertEqual(report["kernels"][3]["layer_idx"], 0)
            self.assertEqual(report["kernels"][3]["layer_kind"], "dense")
            self.assertIn("dense_ffn", report["kernels"][3]["name"])
            self.assertEqual(report["kernels"][8]["layer_idx"], 3)
            self.assertEqual(report["kernels"][8]["layer_kind"], "moe")
            self.assertIn("moe_grouped_gemm", report["kernels"][8]["name"])


if __name__ == "__main__":
    unittest.main()
