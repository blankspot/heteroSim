import ast
import json
import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.comm_ir import annotate_cfg_with_comm_ir
from modules.kernel_isa.src.io_modeling_studio import (
    build_perfetto_trace,
    generate_routing_schedule,
    IoStudyConfig,
    run_io_cosim_study,
    run_verification_suite,
)
import tools.hsim_image_ingest as ingest_mod


class TestIoModelingDesignV02(unittest.TestCase):
    def test_s0_extractor_scripts_valid_ast(self):
        ast.parse(ingest_mod._CONTAINER_INGEST_PY)
        ast.parse(ingest_mod._CONTAINER_BIND_PY)
        self.assertIn("comm_inventory", ingest_mod._CONTAINER_INGEST_PY)
        self.assertIn("has_dwarf", ingest_mod._CONTAINER_INGEST_PY)

    def test_s3_comm_ir_spin_wait_and_write_through(self):
        blocks = [
            {
                "id": "BB0",
                "ops": [
                    {"op": "ATOMIC", "detail": "srd=1 off=0x0 lines=1 [sc1]"},
                    {"op": "ST", "detail": "srd=2 off=0x80 lines=4 [sc0]"},
                    {"op": "WAITCNT", "detail": "vmcnt=0 lgkmcnt=15"},
                    {"op": "BARRIER", "detail": "s_barrier"},
                ],
            },
            {
                "id": "BB1",
                "ops": [
                    {"op": "LD", "detail": "srd=3 off=0x0 lines=1 [sc1]"},
                    {"op": "SALU", "detail": "dst=1 s0=2"},
                    {"op": "CBR", "detail": "-> BB1 [prob=0.50]"},
                ],
            },
            {
                "id": "BB2",
                "ops": [
                    {"op": "LD", "detail": "srd=0 off=0x0 lines=2"},
                ],
            },
        ]
        edges = [{"from": "BB1", "to": "BB1", "is_back_edge": True}]
        out = annotate_cfg_with_comm_ir(
            blocks,
            edges,
            co_filename="aiter_megamoe_fused_fp8_gfx950.co",
            kernel_role="fmoe_fp8",
            transport="lsa",
            has_dwarf=False,
            lds_bytes=154 * 1024,
        )
        self.assertEqual(out["kernel_family"], "aiter_megamoe")
        self.assertTrue(out["is_comm_kernel"])
        self.assertEqual(out["validation"]["folded_spin_waits"], 1)
        self.assertEqual(out["validation"]["write_through_stores"], 1)
        self.assertTrue(out["validation"]["write_through_saves_device_release"])
        # Principle 3: unattributed SRD 0 load in comm kernel without DWARF must be flagged
        self.assertGreaterEqual(out["validation"]["unresolved_count"], 1)
        self.assertIn("154.0 KiB", out["validation"]["co_residency_warning"])

    def test_s4_routing_schedule_hot_and_eplb(self):
        c_hot = IoStudyConfig(routing_dist="hot_experts", eplb_enabled=False, tokens_per_rank=64)
        c_eplb = IoStudyConfig(routing_dist="hot_experts", eplb_enabled=True, redundant_experts=32, tokens_per_rank=64)
        r_hot = generate_routing_schedule(c_hot)
        r_eplb = generate_routing_schedule(c_eplb)
        self.assertGreater(r_hot["physical_expert_max_mean"], r_eplb["physical_expert_max_mean"])
        self.assertGreaterEqual(r_hot["rank_incast_max_mean"], r_eplb["rank_incast_max_mean"])

    def test_s5_s6_cosim_and_all_verifications_pass(self):
        study = run_io_cosim_study({
            "hardware_id": "cdna4_mi355x_xgmi",
            "kernel_path": "aiter_megamoe_fused",
            "phase": "decode",
            "routing_dist": "hot_experts",
        })
        self.assertGreater(study["result"]["total_us"], 0.0)
        self.assertGreater(study["result"]["overlap_ratio_pct"], 50.0)
        self.assertGreaterEqual(len(study["comparisons"]), 2)

        ver = run_verification_suite(study["config"])
        self.assertEqual(ver["summary"]["self_checks_passed"], ver["summary"]["self_checks_total"])
        self.assertEqual(ver["summary"]["anchors_aligned"], ver["summary"]["anchors_total"])

    def test_s7_perfetto_trace_export(self):
        trace = build_perfetto_trace({"num_ranks": 4, "kernel_path": "aiter_megamoe_fused"})
        self.assertIn("traceEvents", trace)
        self.assertGreater(len(trace["traceEvents"]), 20)
        # Ensure JSON serializable
        encoded = json.dumps(trace)
        self.assertIn("shadow_sync_epoch_wait_until", encoded)

    def test_comm_ir_cfg_inspector_schema_and_signal_store(self) -> None:
        blocks = [
            {
                "id": "bb_50",
                "inst_count": 4,
                "sample_ops": [
                    {"op": "ST", "detail": "srd=0 off=0x1c00 lines=2 [sc0 sc1]"},
                    {"op": "WAITCNT", "detail": "vmcnt=0 lgkmcnt=0"},
                ],
            },
            {
                "id": "bb_53",
                "inst_count": 9,
                "sample_ops": [
                    {"op": "LD", "detail": "srd=0 off=0x1d00 lines=2 [sc0 sc1]"},
                    {"op": "WAITCNT", "detail": "vmcnt=0"},
                    {"op": "CBR", "detail": "-> bb_53 [loop trip=4]"},
                ],
            },
            {
                "id": "bb_copy",
                "inst_count": 10,
                "sample_ops": [
                    {"op": "LD", "detail": "srd=0 off=0x0 lines=4"},
                    {"op": "ST", "detail": "srd=0 off=0x80 lines=4"},
                    {"op": "CBR", "detail": "-> bb_copy [loop trip=4]"},
                ],
            },
        ]
        edges = [
            {"src": "bb_53", "dst": "bb_53", "kind": "loop_back", "is_back_edge": True},
            {"src": "bb_copy", "dst": "bb_copy", "kind": "loop_back", "is_back_edge": True},
        ]
        res = annotate_cfg_with_comm_ir(
            blocks, edges, co_filename="module_quick_all_reduce_gfx942_fatbin.co"
        )
        self.assertEqual(res["kernel_family"], "custom_allreduce")
        self.assertEqual(res["primitive_counts"].get("put_signal"), 1)
        self.assertEqual(res["primitive_counts"].get("wait_until"), 1)
        self.assertEqual(res["primitive_counts"].get("quiet"), 2)
        # Only bb_53 is folded as spin-wait; bb_copy (plain LD+ST memcpy) is NOT folded
        self.assertEqual(len(res["folded_waits"]), 1)
        self.assertEqual(res["folded_waits"][0]["block_id"], "bb_53")

    def test_comm_ir_local_sc0_atomic_in_compute_kernel_stays_local(self) -> None:
        blocks = [
            {
                "id": "bb_0",
                "inst_count": 4,
                "sample_ops": [
                    {"op": "ATOMIC", "detail": "srd=0 off=0x0 lines=1 [sc0]"},
                    {"op": "LD", "detail": "srd=1 off=0x0 lines=8"},
                ],
            }
        ]
        res = annotate_cfg_with_comm_ir(blocks, [], co_filename="fmoe_b16.co")
        self.assertFalse(res["is_comm_kernel"])
        self.assertEqual(res["validation"]["peer_mem_ops_per_wave"], 0)
        self.assertEqual(res["primitive_counts"].get("put_signal", 0), 0)
        self.assertEqual(res["primitive_counts"].get("atomic_ret"), 1)

    def test_extract_kernel_cfg_includes_comm_ir_without_error(self) -> None:
        import glob
        import os
        from modules.kernel_isa.src.cfg_inspector import default_co_dir, extract_kernel_cfg

        cos = sorted(glob.glob(os.path.join(default_co_dir(), "*.co")))
        if not cos:
            self.skipTest("No built-in .co kernels available")
        res = extract_kernel_cfg(cos[0], loop_iters=2)
        self.assertIn("comm_ir", res)
        self.assertEqual(res["comm_ir"]["schema"], "hsim.comm_ir.v1")
        self.assertIn("kernarg_metadata", res)
        self.assertIn("metadata", res)
        self.assertGreater(res["metadata"]["cfg_blocks"], 0)

    def test_hsaco_meta_and_comm_ir_kernarg_attribution(self) -> None:
        from modules.kernel_isa.src.cfg_inspector import default_co_dir
        from modules.kernel_isa.src.hsaco_meta import parse_hsaco_metadata, summarize_hsaco_meta

        ar_co = os.path.join(default_co_dir(), "all_reduce.co")
        if not os.path.isfile(ar_co):
            self.skipTest("all_reduce.co not present")
        meta = parse_hsaco_metadata(ar_co)
        self.assertTrue(meta["is_elf64"])
        self.assertGreaterEqual(len(meta["kernels"]), 1)
        s = summarize_hsaco_meta(meta)
        self.assertTrue(s["has_metadata"])
        self.assertEqual(s["ptr_form"], "pointer_table")
        self.assertEqual(s["role_counts"].get("flag_region"), 8)
        self.assertEqual(s["lds_bytes"], 65536)

        # Upgraded comm_ir uses kernarg metadata provenance instead of blindly marking local loads as peer
        blocks = [
            {
                "id": "bb_0",
                "inst_count": 3,
                "sample_ops": [
                    {"op": "LD", "detail": "srd=1 off=0x0 lines=4"},
                    {"op": "ST", "detail": "srd=2 off=0x0 lines=1 [sc1]"},
                    {"op": "LD", "detail": "srd=3 off=0x0 lines=2 [sc0]"},
                ],
            }
        ]
        ir = annotate_cfg_with_comm_ir(blocks, [], co_filename="all_reduce.co", hsaco_meta=meta)
        self.assertEqual(ir["provenance"], "hsaco_kernarg_meta")
        self.assertEqual(ir["confidence"], "high")
        self.assertEqual(ir["validation"]["peer_mem_ops_per_wave"], 2)
        self.assertEqual(ir["validation"]["local_mem_ops_per_wave"], 1)

    def test_hardware_profile_consistency(self) -> None:
        from modules.kernel_isa.src.io_modeling_studio import HARDWARE_PROFILES

        self.assertEqual(HARDWARE_PROFILES["cdna3_mi300x_xgmi"]["sdma_engines_per_gpu"], 16)
        self.assertAlmostEqual(HARDWARE_PROFILES["cdna4_mi355x_xgmi"]["per_link_uni_gbps"], 76.8, places=2)

    def test_microarch_io_study_and_verification_suite(self) -> None:
        from modules.kernel_isa.src.io_modeling_studio import (
            run_microarch_io_study,
            run_microarch_verification_suite,
        )

        study = run_microarch_io_study({
            "hardware_id": "cdna4_mi355x_xgmi",
            "kernel_path": "aiter_megamoe_fused",
            "num_ranks": 4,
            "use_write_through_sync": True,
        })
        self.assertEqual(study["engine"], "microarch")
        self.assertGreater(study["result"]["cycles"], 0)
        self.assertGreater(study["result"]["fabric_telemetry"]["persistent"]["tickets"], 0)
        self.assertGreater(study["result"]["fabric_telemetry"]["persistent"]["tiles"], 0)

        ver = run_microarch_verification_suite({"hardware_id": "cdna4_mi355x_xgmi"})
        self.assertEqual(ver["engine"], "microarch")
        for chk in ver["checks"]:
            self.assertEqual(chk["status"], "pass", f"Check failed: {chk}")


if __name__ == "__main__":
    unittest.main()

