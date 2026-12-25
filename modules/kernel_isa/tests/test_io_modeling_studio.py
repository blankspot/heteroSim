import ast
import json
import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.comm_ir import annotate_cfg_with_comm_ir
from modules.kernel_isa.src.io_calibration_interfaces import (
    CpuProxyEventSourceStub,
    GdaNicTransportStub,
    apply_b1_b7_to_hardware_profile,
    export_astrasim3_workload,
    export_rtl_packet_compare,
    fit_va_trace_csv,
    parse_rocprof_att_code_json,
    scaleup_b1_b7_template,
    validate_b1_b7_measurements,
)
from modules.kernel_isa.src.io_image_extractor import (
    build_model_layer_graph,
    load_extracted_image_profiles,
    load_extracted_real_comm_ir,
    lookup_flydsl_megamoe_tuning,
    lower_comm_ir_to_htr,
)
from modules.kernel_isa.src.io_modeling_studio import (
    HARDWARE_PROFILES,
    IoStudyConfig,
    build_perfetto_trace,
    generate_routing_schedule,
    run_io_cosim_study,
    run_verification_suite,
)
import tools.hsim_image_ingest as ingest_mod

SAMPLE_DIR = os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "sample_rocprofv3")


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


class TestIoImageExtractor(unittest.TestCase):
    def test_loaded_profiles_have_real_flydsl_and_mori_data(self) -> None:
        prof = load_extracted_image_profiles()
        self.assertTrue(prof.get("present", True))
        self.assertEqual(prof["schema"], "hsim.io_image_ground_truth.v1")
        self.assertGreater(len(prof["flydsl_megamoe_tuning"]["dispatch"]), 10)
        self.assertGreater(len(prof["flydsl_megamoe_tuning"]["combine"]), 10)
        self.assertTrue(prof["flydsl_kernel_signatures"]["uses_atomic_add_grid_barrier"])
        self.assertTrue(prof["flydsl_kernel_signatures"]["uses_epoch_formula"])
        self.assertTrue(prof["mori_epv2_signatures"]["uses_cco_window"])
        self.assertIn("offTokOff", prof["mori_epv2_signatures"]["window_offset_fields"])
        self.assertIn("EpWaitEq", prof["mori_epv2_signatures"]["spin_wait_helpers"])
        self.assertIn("9 .debug_*", prof["dwarf_probe"]["device_dwarf_unbundle_note"])

    def test_flydsl_lookup_bucket_roundup(self) -> None:
        # Exact DeepSeek-V3/R1 fp8_ocp rule in MI355X EP8 tuning table: (7168, topk=8, local_expert_num=32)
        res_exact = lookup_flydsl_megamoe_tuning("dispatch", "fp8", 7168, 8, 32, local_expert_num=32)
        self.assertEqual(res_exact["source"], "flydsl_gfx950_mi355x_IntraNode_ep8.json")
        self.assertEqual(res_exact["resolved_dtype"], "fp8_ocp")
        self.assertTrue(res_exact["matched_exact"])
        self.assertGreaterEqual(res_exact["bucket_num_tokens"], 32)
        self.assertGreater(res_exact["block_num"], 0)
        self.assertGreater(res_exact["warp_num_per_block"], 0)

        # Round-up test: 17 tokens should map to a bucket >= 17
        res_mid = lookup_flydsl_megamoe_tuning("dispatch", "fp4", 7168, 6, 17, local_expert_num=48)
        self.assertTrue(res_mid["matched_exact"])
        self.assertEqual(res_mid["bucket_num_tokens"], 32)
        self.assertEqual(res_mid["block_num"], 80)

        # Combine always uses bf16
        res_comb = lookup_flydsl_megamoe_tuning("combine", "fp8", 7168, 6, 8, local_expert_num=48)
        self.assertEqual(res_comb["resolved_dtype"], "bf16")
        self.assertEqual(res_comb["block_num"], 64)

    def test_model_layer_graphs_and_custom_hf_config(self) -> None:
        for model_id in ("deepseek-v3-r1", "deepseek-v4-flash", "kimi-k2.5", "qwen3-235b"):
            g_fused = build_model_layer_graph(model_id, ep_size=8, tp_size=1, fused_megamoe=True)
            self.assertTrue(g_fused["validation"]["validation_passed"])
            self.assertEqual(g_fused["validation"]["comm_node_count"], 1)

            g_staged = build_model_layer_graph(model_id, ep_size=8, tp_size=2, fused_megamoe=False)
            self.assertTrue(g_staged["validation"]["validation_passed"])
            self.assertEqual(g_staged["validation"]["comm_node_count"], 3)

        custom = build_model_layer_graph(
            "custom-moe",
            hf_config={"hidden_size": 4096, "num_routed_experts": 64, "num_experts_per_tok": 4, "moe_intermediate_size": 1024},
            ep_size=8,
            fused_megamoe=True,
        )
        self.assertTrue(custom["validation"]["validation_passed"])
        self.assertEqual(custom["parallelism"]["local_experts_per_rank"], 8)


class TestIoCalibrationInterfaces(unittest.TestCase):
    def test_va_trace_fitter_on_real_samples(self) -> None:
        coal_csv = os.path.join(SAMPLE_DIR, "omniprobe_addr_coalesced.csv")
        scat_csv = os.path.join(SAMPLE_DIR, "omniprobe_addr_moe_scatter.csv")
        coal = fit_va_trace_csv(coal_csv)
        scat = fit_va_trace_csv(scat_csv)

        self.assertEqual(coal["schema"], "hsim.va_calibration.v1")
        self.assertEqual(coal["tier"], "fitted")
        self.assertEqual(coal["inferred_va_mode"], "structured")
        self.assertEqual(coal["dominant_stride_bytes"], 128)
        self.assertGreater(coal["coalesced_sequential_ratio"], 0.9)

        self.assertEqual(scat["inferred_va_mode"], "random_offset")
        self.assertLess(scat["coalesced_sequential_ratio"], 0.2)
        self.assertEqual(scat["pa_mapping_hook"]["status"], "placeholder_requires_real_hardware")

    def test_parse_rocprof_att_code_json_on_real_sample(self) -> None:
        att_path = os.path.join(SAMPLE_DIR, "real_rcv_att", "code.json")
        res = parse_rocprof_att_code_json(att_path)
        self.assertEqual(res["schema"], "hsim.att_calibration.v1")
        self.assertEqual(res["att_mode"], "pc_sampling")
        self.assertGreater(res["instruction_rows"], 100)
        self.assertGreater(res["pc_issued"], 0)
        self.assertGreater(res["pc_stalled"], 0)
        self.assertGreater(res["derived_metrics"]["pc_stalled_ratio"], 0.0)
        self.assertGreaterEqual(len(res["stall_reasons_histogram"]), 10)
        self.assertTrue(len(res["opcode_class_breakdown"]) >= 3)
        self.assertIn("waitcnt_stall_share", res["derived_metrics"])

    def test_b1_b7_template_validation_and_provenance(self) -> None:
        tmpl = scaleup_b1_b7_template("mi355x")
        self.assertEqual(tmpl["status"], "uncalibrated_estimate")
        chk = validate_b1_b7_measurements(tmpl)
        self.assertTrue(chk["valid"], chk["errors"])
        self.assertGreater(chk["derived"]["nuna_dispersion_measured"], 1.0)
        self.assertGreater(chk["derived"]["release_fence_delta_us"], 0.0)
        self.assertGreater(chk["derived"]["sdma_4stage_total_us"], 0.0)

        # Applying uncalibrated payload fails when require_microbenchmark=True
        hw_base = HARDWARE_PROFILES["cdna4_mi355x_xgmi"]
        with self.assertRaises(ValueError):
            apply_b1_b7_to_hardware_profile(hw_base, tmpl, require_microbenchmark=True)

        # Applying valid microbenchmark updates provenance
        tmpl_real = json.loads(json.dumps(tmpl))
        tmpl_real["status"] = "microbenchmark"
        tmpl_real["benchmarks"]["B4_B5_sdma_vs_lsa_threshold"]["crossover_bytes"] = 131072
        hw_cal = apply_b1_b7_to_hardware_profile(hw_base, tmpl_real, require_microbenchmark=True)
        self.assertEqual(hw_cal["calibration_provenance"]["status"], "microbenchmark")
        self.assertEqual(hw_cal["sdma_crossover_bytes"], 131072)

        # Reject invalid payload (max < min and missing section)
        bad = json.loads(json.dumps(tmpl))
        bad["benchmarks"]["B1_nuna_remote_atomic"]["max_lat_ns"] = 10.0
        bad["benchmarks"].pop("B7_kfd_sdma_busy")
        bad_chk = validate_b1_b7_measurements(bad)
        self.assertFalse(bad_chk["valid"])
        self.assertTrue(len(bad_chk["errors"]) >= 1)

    def test_stubs_and_exporters(self) -> None:
        gda = GdaNicTransportStub(nic_gbps=100.0, qp_count=16)
        contract = gda.describe_contract()
        self.assertEqual(contract["status"], "interface_stub_unimplemented")
        self.assertIn("post_wq", contract["required_hooks"])

        cpu = CpuProxyEventSourceStub()
        cpu.add_event(cycle=5000, addr_hex="0xfc0000000", value=1, note="late")
        cpu.add_event(cycle=1000, addr_hex="0xfc0000000", value=1, note="early")
        ev_list = cpu.to_signal_events_json()
        self.assertEqual([e["cycle"] for e in ev_list], [1000, 5000])

        study = run_io_cosim_study({"hardware_id": "cdna4_mi355x_xgmi", "kernel_path": "aiter_megamoe_fused"})
        self.assertIn("extracted_tuning", study["result"])
        astra = export_astrasim3_workload(study)
        self.assertEqual(astra["schema"], "hsim.astrasim3_crosscheck.v1")
        self.assertEqual(len(astra["rank_tracks"]), 8)
        ops = [p["op"] for p in astra["rank_tracks"][0]["primitives"]]
        self.assertIn("put", ops)
        self.assertIn("put_signal", ops)
        self.assertIn("wait_until", ops)
        self.assertIn("fence", ops)

        rtl = export_rtl_packet_compare(study)
        self.assertEqual(rtl["schema"], "hsim.rtl_packet_compare.v1")
        self.assertIn("vc_id", rtl["expected_rtl_diff_fields"])

    def test_microarch_perfetto_export(self) -> None:
        trace = build_perfetto_trace(
            {
                "hardware_id": "cdna4_mi355x_xgmi",
                "kernel_path": "aiter_megamoe_fused",
                "num_ranks": 4,
                "use_write_through_sync": True,
            },
            engine="microarch",
        )
        self.assertEqual(trace["metadata"]["engine"], "microarch")
        self.assertGreater(trace["metadata"]["cycles"], 0)
        self.assertGreater(len(trace["traceEvents"]), 10)
        mt = trace["metadata"]["microarch_telemetry"]
        self.assertEqual(mt["fabric_telemetry"]["events"]["timeouts"], 0)
        self.assertGreater(mt["fabric_telemetry"]["persistent"]["tickets"], 0)

    def test_calibrate_io_cli_flags(self) -> None:
        cli = [sys.executable, os.path.join(REPO_ROOT, "tools", "calibrate_io.py")]
        env = {**os.environ, "PYTHONPATH": REPO_ROOT}

        p1 = subprocess.run(cli + ["--scaleup-template", "--arch", "mi355x"], env=env, capture_output=True, text=True, check=True)
        j1 = json.loads(p1.stdout)
        self.assertEqual(j1["schema"], "hsim.scaleup_io_benchmarks.v1")

        p2 = subprocess.run(
            cli + ["--fit-va", os.path.join(SAMPLE_DIR, "omniprobe_addr_coalesced.csv")],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(p2.stdout)["inferred_va_mode"], "structured")

        p3 = subprocess.run(
            cli + ["--parse-att", os.path.join(SAMPLE_DIR, "real_rcv_att", "code.json")],
            env=env, capture_output=True, text=True, check=True,
        )
        j3 = json.loads(p3.stdout)
        self.assertGreater(j3["pc_issued"], 0)
        self.assertGreater(j3["pc_stalled"], 0)

    def test_real_dwarf_comm_ir_and_lowering(self) -> None:
        import tempfile
        from modules.microarch import MicroarchRunner
        from contracts import TraceJob

        ir = load_extracted_real_comm_ir()
        self.assertEqual(ir["schema"], "hsim.io_image_ground_truth.v1")
        self.assertGreater(ir["all_reduce_co"]["counts"]["total_insts"], 500)
        self.assertIn("pointer_table", ir["all_reduce_co"]["pointer_forms_detected"])
        self.assertGreaterEqual(ir["mori_epv2_dwarf"]["dwarf_anchor_count"], 6)
        self.assertEqual(ir["mori_epv2_dwarf"]["cross_check_agreement_pct"], 100.0)
        self.assertEqual(ir["sglang_mori_audit"]["mori_epv2_combine_mode"], "p2p_read_gather")

        runner = MicroarchRunner(threads=2)
        with tempfile.TemporaryDirectory() as td:
            for key, hw_id, expect_unified in (
                ("all_reduce_co", "cdna4_mi355x_xgmi", True),
                ("mori_epv2_dwarf", "cdna3_mi300x_xgmi", True),
                ("mori_epv2_dwarf", "cdna4_mi355x_xgmi", False),
            ):
                b = lower_comm_ir_to_htr(key, os.path.join(td, f"{key}_{hw_id}"), num_ranks=4, hw_id=hw_id)
                if expect_unified:
                    self.assertEqual(b["frontend"], "unified_co_backbone_v1", (key, hw_id))
                    self.assertTrue((b.get("binding_check") or {}).get("ok"), (key, hw_id))
                else:
                    self.assertIn(b["frontend"], ("unified_co_backbone_v1", "legacy_count_fallback"), (key, hw_id))
                if key == "all_reduce_co":
                    self.assertIn("all_reduce", str(b.get("co_source") or ""))
                m = runner.run(TraceJob(
                    arch=b["cpu_arch"], mode="fast", htr_path=b["htr_path"],
                    extra_args=["--fabric-topology", b["routes_path"]],
                ))
                ev = (m.fabric_telemetry or {}).get("events") or {}
                self.assertEqual(ev.get("timeouts", 0), 0)
                self.assertEqual(ev.get("waits", 0), ev.get("wakes", 0))
                self.assertGreater(m.remote, 0)

            from modules.kernel_isa.src.comm_htr_builder import build_comm_htr_bundle
            from modules.kernel_isa.src.io_modeling_studio import (
                HARDWARE_PROFILES,
                generate_routing_schedule,
                synthesize_va_layout,
            )
            cfg_ar = IoStudyConfig(hardware_id="cdna3_mi300x_xgmi", kernel_path="custom_allreduce_1stage", num_ranks=4)
            hw_ar = HARDWARE_PROFILES[cfg_ar.hardware_id]
            rt_ar = generate_routing_schedule(cfg_ar)
            va_ar = synthesize_va_layout(cfg_ar, hw_ar, rt_ar)
            b_co = build_comm_htr_bundle(
                cfg_ar, hw_ar, rt_ar, va_ar, os.path.join(td, "htr_co"),
                sim_scale="full", max_ranks=4, use_real_co_backbone=True,
            )
            self.assertEqual(b_co["frontend"], "unified_co_backbone_v1")
            self.assertTrue((b_co.get("binding_check") or {}).get("ok"))

    def test_microarch_10_check_suite(self) -> None:
        from modules.kernel_isa.src.io_modeling_studio import run_microarch_verification_suite
        res = run_microarch_verification_suite({"hardware_id": "cdna4_mi355x_xgmi"})
        self.assertEqual(res["summary"]["total"], 10)
        self.assertEqual(res["summary"]["passed"], 10, res["checks"])

    def test_lsa_sdma_crossover_nuna_b1_and_unified_report(self) -> None:
        from modules.kernel_isa.src.io_modeling_studio import _run_one_microarch_case

        # True C++ LSA vs SDMA crossover: 4 KB favors LSA, 2 MB favors SDMA
        c_sdma = IoStudyConfig(hardware_id="cdna4_mi355x_xgmi", kernel_path="sdma_4stage_bench", transport="sdma", num_ranks=4)
        c_lsa = IoStudyConfig(hardware_id="cdna4_mi355x_xgmi", kernel_path="sdma_4stage_bench", transport="lsa", num_ranks=4)
        m_sd_4k = _run_one_microarch_case(c_sdma, sdma_msg_bytes=4096)
        m_ls_4k = _run_one_microarch_case(c_lsa, sdma_msg_bytes=4096)
        m_sd_2m = _run_one_microarch_case(c_sdma, sdma_msg_bytes=2 * 1024 * 1024)
        m_ls_2m = _run_one_microarch_case(c_lsa, sdma_msg_bytes=2 * 1024 * 1024)
        self.assertLessEqual(m_ls_4k["cycles"], m_sd_4k["cycles"])
        self.assertLess(m_sd_2m["cycles"], m_ls_2m["cycles"])

        # Strict end-to-end NUNA B1 cycle reduction on 4-IOD MI300X
        nu_b = _run_one_microarch_case(IoStudyConfig(
            hardware_id="cdna3_mi300x_xgmi", kernel_path="nuna_b1_bench", num_ranks=4, address_port_hash="low_bits_baseline"
        ))
        nu_l = _run_one_microarch_case(IoStudyConfig(
            hardware_id="cdna3_mi300x_xgmi", kernel_path="nuna_b1_bench", num_ranks=4, address_port_hash="nuna_locality_aware"
        ))
        self.assertLess(nu_l["cycles"], nu_b["cycles"])

        # Unified validation & DSE report schema & key invariants
        rep_path = os.path.join(REPO_ROOT, "modules", "kernel_isa", "config", "io_validation_and_dse.json")
        self.assertTrue(os.path.exists(rep_path))
        with open(rep_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["schema"], "hsim.io_validation_and_dse.v1")
        self.assertEqual(rep["status"], "uncalibrated_estimate")
        dse = rep["dse"]
        self.assertEqual(len(dse["topology_model_matrix"]), 24)
        self.assertEqual(len(dse["megamoe_heatmap"]), 20)
        self.assertEqual(len(dse["qos_kv_boundary"]), 10)
        self.assertTrue(all(r["speedup"] > 1.0 for r in dse["megamoe_heatmap"]))
        self.assertTrue(all(r["isolated_vc0_queue"] <= r["shared_vc0_queue"] for r in dse["qos_kv_boundary"]))


if __name__ == "__main__":
    unittest.main()

