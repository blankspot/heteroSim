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
        from contracts import PipelineConfig
        from orchestrator.config import MODE_PRESETS

        self.assertEqual(set(MODE_PRESETS.keys()), {"full-cycle", "full-fast"})

        # Default PipelineConfig() and resolve_pipeline_config() are L4->L1 full-cycle with Stage 4e lockstep
        for cfg in (PipelineConfig(), resolve_pipeline_config(), resolve_pipeline_config(preset="full-cycle")):
            self.assertEqual(cfg.modes.framework_graph, "cycle")
            self.assertEqual(cfg.modes.kernel_isa, "cycle")
            self.assertEqual(cfg.modes.microarch, "cycle")
            self.assertEqual(cfg.modes.serving, "cycle")
            self.assertEqual(cfg.io_mode, "microarch")
            self.assertEqual(cfg.io_algo, "autotune")
            self.assertTrue(cfg.enable_cosim)
            self.assertTrue(cfg.fabric_topology)
            self.assertTrue(cfg.all_loops)
            self.assertTrue(cfg.lockstep_layer)
            self.assertEqual(cfg.lockstep_scope, "both")
            self.assertFalse(cfg.no_cal)
            self.assertFalse(cfg.enable_pytorch_dryrun)
            self.assertTrue(cfg.strict_layer_trace)
            self.assertTrue(cfg.with_microscope)

        fc_no_ls = resolve_pipeline_config(preset="full-cycle", overrides={"lockstep_layer": False})
        self.assertFalse(fc_no_ls.lockstep_layer)

        # Standalone full-fast disables all heavy cycle/lockstep/microscope features
        ff = resolve_pipeline_config(preset="full-fast")
        self.assertEqual(ff.modes.framework_graph, "fast")
        self.assertEqual(ff.modes.kernel_isa, "fast")
        self.assertEqual(ff.modes.microarch, "fast")
        self.assertEqual(ff.modes.serving, "fast")
        self.assertEqual(ff.io_mode, "scalar")
        self.assertFalse(ff.enable_cosim)
        self.assertFalse(ff.fabric_topology)
        self.assertFalse(ff.all_loops)
        self.assertFalse(ff.with_microscope)
        self.assertFalse(ff.strict_layer_trace)
        self.assertFalse(ff.lockstep_layer)

        # Removed intermediate presets must raise ValueError
        for removed in ("deep-cycle", "lockstep-layer", "fast-des", "hybrid-co", "hybrid-co-fast-serving"):
            with self.assertRaises(ValueError):
                resolve_pipeline_config(preset=removed)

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

    def test_closed_loop_feedback_zero_double_counting_and_layer_isolation(self):
        from modules.kernel_isa.src.lockstep_layer import (
            apply_lockstep_closed_loop_to_step,
            extract_lockstep_layer_feedback,
        )

        mock_report = {
            "phase": "decode",
            "layers_spec": "representative",
            "num_gpus": 8,
            "total_us": 290.0,
            "max_arrival_skew_us": 16.0,
            "cross_kernel_cache_hit_rate_pct": 95.0,
            "kernels": [
                {"name": "L0_mla_qkv_gemm", "role": "compute", "layer_idx": 0, "layer_kind": "dense", "arrival_skew_us": 0.0, "median_dur_us": 20.0, "max_dur_us": 21.0, "l2_hit": 800, "ic_hit": 100, "hbm": 100},
                {"name": "L0_attn_ar", "role": "comm", "layer_idx": 0, "layer_kind": "dense", "arrival_skew_us": 12.0, "median_dur_us": 20.0, "max_dur_us": 24.0, "l2_hit": 900, "ic_hit": 50, "hbm": 50},
                {"name": "L3_moe_gemm", "role": "compute", "layer_idx": 3, "layer_kind": "moe", "arrival_skew_us": 2.0, "median_dur_us": 25.0, "max_dur_us": 26.0, "l2_hit": 900, "ic_hit": 50, "hbm": 50},
                {"name": "L3_moe_comb", "role": "comm", "layer_idx": 3, "layer_kind": "moe", "arrival_skew_us": 10.0, "median_dur_us": 18.0, "max_dur_us": 22.0, "l2_hit": 920, "ic_hit": 40, "hbm": 40},
            ],
        }
        fb = extract_lockstep_layer_feedback(mock_report)
        self.assertTrue(fb["valid"])
        self.assertIn("dense", fb["by_kind"])
        self.assertIn("moe", fb["by_kind"])
        self.assertAlmostEqual(fb["by_kind"]["dense"]["mean_comm_arrival_skew_us"], 12.0, places=3)
        self.assertAlmostEqual(fb["by_kind"]["moe"]["mean_comm_arrival_skew_us"], 10.0, places=3)

        # Case 1: EP8 where dense layer has comm=0 (DP-replicated), MoE has comm=40us with TBO=False
        d_layer = {"proj": 100.0, "attn": 120.0, "ffn": 200.0, "glue": 18.0, "comm": 0.0, "l2_warm_saved_us": 2.0, "tbo_active": False}
        m_layer = {"proj": 100.0, "attn": 120.0, "ffn": 250.0, "glue": 27.0, "comm": 40.0, "l2_warm_saved_us": 3.0, "tbo_active": False}
        adj = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_layer, n_d=3, n_m=58, feedback=fb)
        self.assertTrue(adj["applied"])
        # Heuristic L2 warm discount (3*2 + 58*3 = 180 us) must be stripped completely (zero double-counting)
        self.assertAlmostEqual(adj["heuristic_l2_stripped_us"], 180.0, places=3)
        # Dense comm=0 => zero phantom comm skew added for dense; MoE adds 58 * (10.0 + 0.5 * 4.0) = 696.0 us
        self.assertAlmostEqual(adj["lockstep_skew_added_us"], 696.0, places=2)
        self.assertAlmostEqual(adj["tot_comm"], 58 * 40.0 + 696.0, places=2)
        # With TBO enabled on MoE, skew overhead is halved (0.5x double-buffering overlap)
        m_tbo = dict(m_layer, tbo_active=True)
        adj_tbo = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_tbo, n_d=3, n_m=58, feedback=fb)
        self.assertAlmostEqual(adj_tbo["lockstep_skew_added_us"], 348.0, places=2)

        # Case 2: Dense-only feedback must leave MoE layers completely untouched
        dense_only_fb = dict(fb, by_kind={"dense": fb["by_kind"]["dense"]})
        adj_d = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_layer, n_d=3, n_m=58, feedback=dense_only_fb)
        self.assertEqual(adj_d["covered_dense_layers"], 3)
        self.assertEqual(adj_d["covered_moe_layers"], 0)
        self.assertAlmostEqual(adj_d["heuristic_l2_stripped_us"], 6.0, places=3)
        self.assertAlmostEqual(adj_d["tot_comm"], 58 * 40.0, places=2)

    def test_closed_loop_lockstep_inside_l4_changes_serving_latency_and_reuses_report(self):
        from contracts import ModuleModes, PipelineConfig, WorkloadSpec
        from orchestrator.pipeline import HeteroSimOrchestrator

        with tempfile.TemporaryDirectory(prefix="hsim_cl4e_off_") as td_off, tempfile.TemporaryDirectory(
            prefix="hsim_cl4e_on_"
        ) as td_on:
            cfg_off = PipelineConfig(
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                modes=ModuleModes(framework_graph="fast", kernel_isa="fast", microarch="fast", serving="fast"),
                workload=WorkloadSpec(isl=1024, osl=64, concurrencies=[16], num_requests=16),
                io_mode="scalar",
                enable_cosim=False,
                fabric_topology=False,
                all_loops=False,
                with_microscope=False,
                strict_layer_trace=False,
                out_dir=td_off,
                lockstep_layer=False,
            )
            cfg_on = PipelineConfig(
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                modes=ModuleModes(framework_graph="fast", kernel_isa="fast", microarch="fast", serving="fast"),
                workload=WorkloadSpec(isl=1024, osl=64, concurrencies=[16], num_requests=16),
                io_mode="scalar",
                enable_cosim=False,
                fabric_topology=False,
                all_loops=False,
                with_microscope=False,
                strict_layer_trace=False,
                out_dir=td_on,
                lockstep_layer=True,
                lockstep_gpus=4,
                lockstep_scope="decode",
                lockstep_layers="representative",
            )
            rep_off = HeteroSimOrchestrator(cfg_off).run()
            rep_on = HeteroSimOrchestrator(cfg_on).run()

            ls_summary = rep_on.kernel_summary.get("lockstep_layer") or {}
            self.assertTrue(ls_summary.get("closed_loop"), f"Expected closed_loop=True, got {ls_summary}")
            self.assertEqual(ls_summary.get("feedback_mode"), "closed_loop_4e_lockstep")
            self.assertGreaterEqual(int(ls_summary.get("l4_lockstep_calls", 0)), 1)
            self.assertGreaterEqual(int(ls_summary.get("l4_applied_steps", 0)), 1)

            # Final E2E serving metrics (ITL/TPOT / interactivity / throughput) must differ measurably
            r_off = rep_off.serving_report["results"][0]
            r_on = rep_on.serving_report["results"][0]
            itl_off = float(r_off.get("itl_mean_ms", r_off.get("tpot_ms", 0.0)))
            itl_on = float(r_on.get("itl_mean_ms", r_on.get("tpot_ms", 0.0)))
            self.assertNotAlmostEqual(
                itl_off,
                itl_on,
                places=3,
                msg=f"Closed-loop Stage 4e must affect final ITL/TPOT: off={itl_off} vs on={itl_on}",
            )
            # Stage 3.5 consolidated report must record closed_loop_4e_lockstep without double-counting
            ms_path = rep_on.artifacts.get("microscope_report")
            self.assertTrue(ms_path and os.path.isfile(ms_path))
            with open(ms_path, "r", encoding="utf-8") as f:
                ms_doc = json.load(f)
            self.assertEqual(ms_doc["accounting"]["feedback_mode"], "closed_loop_4e_lockstep")
            self.assertEqual(ms_doc["accounting"]["double_counting_guard"], "passed")
            self.assertTrue(ms_doc["lockstep_layer"].get("closed_loop"))


class TestBindingContractP1(unittest.TestCase):
    def test_va_region_mapping_and_weighted_peer_selection(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import _resolve_va_binding, _weighted_peers

        va = {"regions": [
            {"buffer_id": "symmetric_heap", "base_va": "0x0000_7f80_0000_0000", "aligned_across_ranks": True},
            {"buffer_id": "flag_region", "base_va": "0x0000_7fc0_0000_0000", "aligned_across_ranks": True},
        ]}
        bind = _resolve_va_binding(va, comm_stage_id=1, rank=3)
        self.assertEqual(bind["source"], "synthesize_va_layout")
        self.assertEqual(bind["symmetric_heap_base"], 0x80_0000_0000)
        self.assertEqual(bind["flag_base"], 0xc0_0000_0000)
        self.assertGreaterEqual(bind["causal_flag_stage_off"], bind["flag_base"] + 0x0400_0000)
        self.assertNotEqual(bind["causal_flag_stage_off"], bind["flag_stage_off"])
        self.assertEqual(bind["flag_self_base"], bind["causal_flag_stage_off"] + 3 * 0x10000)

        peers = [0, 1, 2, 3]
        uniform, _ = _weighted_peers(peers, [1.0] * 4, count=64)
        hot, _ = _weighted_peers(peers, [0.1, 20.0, 0.1, 0.1], count=64)
        self.assertGreater(hot.count(1), uniform.count(1))

    def test_no_spin_allreduce_lifting_keeps_full_binary_and_reports_binding_check(self) -> None:
        va = {"regions": [
            {"buffer_id": "symmetric_heap", "base_va": "0x0000_7f80_0000_0000", "aligned_across_ranks": True},
            {"buffer_id": "flag_region", "base_va": "0x0000_7fc0_0000_0000", "aligned_across_ranks": True},
        ]}
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "ar.htr")
            meta = lift_real_co_for_lockstep(
                co_path="",
                out_htr_path=out,
                kernel_name="synthetic_ar",
                role="comm",
                num_gpus=4,
                per_rank_ctas=[2] * 4,
                comm_stage_id=0,
                peer_traffic_matrix=[[1.0] * 4 for _ in range(4)],
                va_layout=va,
            )
            chk = meta["binding_check"]
            self.assertEqual(chk["schema"], "hsim.binding_check.v2")
            self.assertTrue(chk["ok"])
            self.assertEqual(chk["peer_binding"], "routing_weighted")
            self.assertEqual(chk["va_binding_source"], "synthesize_va_layout")
            self.assertEqual(chk["split_idx"], chk["real_inst_count"])
            self.assertEqual(chk["pre_inst_count"] + chk["post_inst_count"], chk["real_inst_count"] - 1)
            self.assertEqual(chk["dropped_branch_ops"], 0)
            self.assertEqual(chk["plan_id"], "pre_post_split_v1")
            self.assertFalse(chk["whole_binary"])
            self.assertTrue(chk["contract"]["ok"])
            with open(out, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn(f"0x{meta['va_binding']['symm_stage_off']:x}", txt)
            self.assertIn(f"0x{meta['va_binding']['flag_self_base']:x}", txt)


class TestUniversalBindingInterfaces(unittest.TestCase):
    def test_explicit_comm_kernel_selection_policy(self) -> None:
        from modules.kernel_isa.src.execution_binding import select_comm_kernel

        cands = [
            {"filename": "flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co", "arch": "gfx942", "has_binary": True},
            {"filename": "flydsl_ep_intranode_dispatch_fp8_gfx942_jit.co", "arch": "gfx942", "has_binary": True},
            {"filename": "mori_ep_intranode_dispatch_gfx942_jit.co", "arch": "gfx942", "has_binary": True},
            {"filename": "flydsl_ep_intranode_dispatch_bf16_gfx950_jit.co", "arch": "gfx950", "has_binary": True},
        ]
        sel = select_comm_kernel(cands, backend="flydsl", dtype="fp8", stage="dispatch", arch="gfx942")
        self.assertEqual(sel.chosen["filename"], "flydsl_ep_intranode_dispatch_fp8_gfx942_jit.co")
        self.assertIn("dtype_exact", sel.reasons)
        self.assertIn("arch_exact", sel.reasons)
        self.assertEqual(sel.provenance, "explicit_l4_selection")
        self.assertFalse(sel.runtime_determined)

        mori = select_comm_kernel(cands, backend="mori", stage="dispatch", arch="gfx942")
        self.assertEqual(mori.chosen["filename"], "mori_ep_intranode_dispatch_gfx942_jit.co")
        # L4 backend aliases (e.g. megamoe) must resolve to the image's flydsl kernels.
        alias = select_comm_kernel(cands, backend="megamoe", dtype="fp8", stage="dispatch", arch="gfx942")
        self.assertEqual(alias.chosen["filename"], "flydsl_ep_intranode_dispatch_fp8_gfx942_jit.co")
        self.assertFalse(alias.runtime_determined)
        custom = select_comm_kernel(cands, scorer=lambda c: 10.0 if "gfx950" in c["filename"] else 0.0)
        self.assertIn("gfx950", custom.chosen["filename"])

        # No backend from L4/image -> multiple candidates -> runtime determined, not guessed
        undecided = select_comm_kernel(cands, dtype="fp8", stage="dispatch", arch="gfx942")
        self.assertTrue(undecided.runtime_determined)
        self.assertEqual(undecided.unresolved_reason, "backend_not_specified_by_l4_or_image")
        self.assertGreaterEqual(undecided.candidate_count, 2)

    def test_sync_structure_classification_and_contract_refusal(self) -> None:
        from modules.kernel_isa.src.execution_binding import (
            BindingContractError,
            classify_sync_structure,
            validate_binding_contract,
        )

        ops = [
            {"op": "LABEL", "name": "spin"},
            {"op": "LD", "mods": ["sc0"]},
            {"op": "CBR", "target": "spin"},
            {"op": "ATOMIC"},
            {"op": "EXIT"},
        ]
        ss = classify_sync_structure(ops)
        self.assertEqual(ss.kind, "single_spin_cbr")
        self.assertEqual(ss.first_spin_idx, 2)
        self.assertEqual(ss.recommended_split_idx, 2)
        self.assertEqual(ss.atomic_after_split, 1)

        contract = validate_binding_contract(
            ["CBR spin wait=0x1000"], dropped_branch_ops=3, strict=False,
        )
        self.assertFalse(contract.ok)
        self.assertFalse(contract.checks["instruction_conservation"])
        with self.assertRaises(BindingContractError):
            validate_binding_contract(["CBR spin wait=0x1000"], dropped_branch_ops=3, strict=True)

        comm_ir = {
            "annotations": [
                {"addr_class": "peer", "buffer_id": "symmetric_heap"},
                {"addr_class": "sync_var", "buffer_id": "flag_region"},
            ],
            "unresolved_mem_ops": [],
        }
        ok = validate_binding_contract(["ATOMIC 0x1000 1 sc1 signal=1"], comm_ir=comm_ir, strict=True)
        self.assertTrue(ok.ok)
        self.assertTrue(ok.comm_ir_consumed)

    def test_launch_geometry_provenance_precedence(self) -> None:
        from modules.kernel_isa.src.execution_binding import geometry_precedence, resolve_launch_geometry

        self.assertEqual(
            geometry_precedence(),
            ["exact_arch_co", "exact_arch_tuning", "grid_lambda_ast", "extrapolated_arch_tuning", "model_default"],
        )
        g1 = resolve_launch_geometry(
            co_meta={"arch": "gfx942", "waves_per_block": 8, "reqd_workgroup_size": [512, 1, 1]},
            arch="gfx942",
        )
        self.assertEqual(g1.provenance, "exact_arch_co")
        self.assertEqual(g1.waves_per_cta, 8)
        g2 = resolve_launch_geometry(tuning_rows=[{"gpu_arch": "gfx950", "block_num": 80}], arch="gfx942")
        self.assertEqual(g2.provenance, "extrapolated_arch_tuning")
        g3 = resolve_launch_geometry(arch="gfx942")
        self.assertEqual(g3.provenance, "model_default")


class TestBackendPolicyAndWholeBinaryPlan(unittest.TestCase):
    CATALOG_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
    )

    def test_comm_backend_policy_covers_multi_primitive_families(self) -> None:
        from modules.kernel_isa.src.execution_binding import (
            COMM_ROLE_FAMILIES,
            resolve_comm_backend_policy,
        )

        pol = resolve_comm_backend_policy(
            server_args={"moe_a2a_backend": "none", "tp_size": 8, "ep_size": 8},
            framework_profile={"moe_a2a_backend": "mori", "enable_aiter_allreduce_fusion": True},
            launch_cmd="python3 -m sglang.launch_server --moe-a2a-backend deepep --disable-custom-all-reduce",
        )
        rb = pol["role_backend"]
        self.assertEqual(rb["moe_a2a"], "deepep")       # launch_cmd wins over profile/server_args
        self.assertEqual(rb["allreduce"], "rccl")      # disable_custom_all_reduce
        for role in COMM_ROLE_FAMILIES:
            self.assertIn(role, rb)
        # Without L4 fields or image facts, collective backends are runtime-determined
        # (no invented default), and become RCCL only from comm_inventory facts.
        self.assertEqual(rb["allgather"], "")
        self.assertEqual(pol["sources"]["allgather"], "runtime_determined")
        self.assertEqual(rb["p2p"], "")
        pol_img = resolve_comm_backend_policy(
            server_args={"moe_a2a_backend": "mori"},
            comm_inventory={"components": [{"component": "RCCL", "form": "binary"}]},
            available_backends=["mori", "rccl"],
        )
        self.assertEqual(pol_img["role_backend"]["moe_a2a"], "mori")
        self.assertEqual(pol_img["role_backend"]["allgather"], "rccl")
        self.assertEqual(pol_img["sources"]["allgather"], "image_implementation(rccl_component)")

        pol2 = resolve_comm_backend_policy(server_args={"moe_a2a_backend": "none"})
        self.assertEqual(pol2["role_backend"]["moe_a2a"], "")
        self.assertEqual(pol2["sources"]["moe_a2a"], "explicit_none(server_args)")

    def test_alltoall_is_not_fabricated_when_image_has_no_primitive(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import resolve_real_co_for_role

        old = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        try:
            co_path, co_name = resolve_real_co_for_role("alltoall", "mi300x")
        finally:
            if old is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old
        self.assertEqual((co_path, co_name), ("", ""))

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_whole_binary_plan_keeps_real_cfg_and_comm_ir_same_ops(self) -> None:
        co = os.path.join(self.CATALOG_DIR, "co", "flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "dispatch.htr")
            meta = lift_real_co_for_lockstep(
                co_path=co, out_htr_path=out, kernel_name="dispatch", role="comm",
                num_gpus=8, per_rank_ctas=[2] * 8, gfx_arch="gfx942", strict_binding=True,
            )
            chk = meta["binding_check"]
            self.assertEqual(chk["plan_id"], "whole_binary_cfg_v1")
            self.assertTrue(chk["whole_binary"])
            self.assertEqual(chk["dropped_branch_ops"], 0)
            self.assertTrue(chk["ok"])
            self.assertTrue(chk["contract"]["ok"])
            self.assertGreater(chk["comm_ir"]["annotation_count"], 0)
            self.assertEqual(chk["comm_ir"]["unresolved_count"], 0)
            self.assertEqual(chk["comm_ir"]["source"], "same_ops_route_a")
            self.assertEqual(chk["comm_ir"]["provenance"], "dwarf_inline")
            self.assertGreater(len(chk["spin_wait_bindings"]), 0)
            with open(out, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("spin_gate_", txt)
            self.assertIn("wait=0x", txt)

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_mori_dispatch_replaces_only_folded_wait_cbrs(self) -> None:
        co = os.path.join(self.CATALOG_DIR, "co", "mori_ep_intranode_dispatch_gfx942_jit.co")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "mori_dispatch.htr")
            meta = lift_real_co_for_lockstep(
                co_path=co, out_htr_path=out, kernel_name="mori_dispatch", role="comm",
                num_gpus=8, per_rank_ctas=[2] * 8, gfx_arch="gfx942", strict_binding=True,
                # This test asserts the Low-Latency variant's 8 spin CBRs (3 folded waits, 5 loops).
                explicit_symbol="EpDispatchIntraNodeLLKernel_bf16",
            )
            chk = meta["binding_check"]
            self.assertEqual(chk["plan_id"], "whole_binary_cfg_v1")
            self.assertEqual(chk["dropped_branch_ops"], 0)
            self.assertTrue(chk["ok"])
            # Without legacy fake sc0 injection onto plain LDs, MORI dispatch decodes strictly
            # the 3 genuine folded wait_until spin-CBRs (0 false data-copy-loop spins):
            # the binder replaces all 3 real barrier waits cleanly.
            self.assertEqual(len(chk["sync_structure"]["spin_cbrs"]), 3)
            self.assertEqual(chk["replaced_spin_cbrs"], 3)
            self.assertEqual(len(chk["unmatched_spin_cbrs"]), 0)
            self.assertEqual(chk["wait_binding_source"], "comm_ir.folded_waits->block_pc")
            self.assertTrue(
                all(b.get("source") == "comm_ir.folded_waits->block_pc" for b in chk["spin_wait_bindings"])
            )

    def test_l4_bound_co_hint_wins_over_selection(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import (
            get_last_comm_selection,
            resolve_comm_kernel_selection,
        )

        bound_rel = os.path.join("modules", "kernel_isa", "assets", "real_aiter_co", "all_reduce.co")
        bound_abs = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            bound_rel,
        )
        if not os.path.isfile(bound_abs):
            self.skipTest("bound_co asset not present")
        sel = resolve_comm_kernel_selection(
            "allreduce", "mi300x",
            comm_hints={"bound_co": bound_abs, "co_role": "allreduce_rmsnorm", "op_name": "attn_allreduce_1stage"},
        )
        self.assertIsNotNone(sel.chosen)
        self.assertEqual(os.path.basename(sel.chosen["path"]), "all_reduce.co")
        self.assertEqual(sel.provenance, "l4_bound_co")
        last = get_last_comm_selection() or {}
        self.assertEqual(last.get("provenance"), "l4_bound_co")
        self.assertFalse(last.get("runtime_determined"))

    def test_comm_plan_from_l4_execution_graph_covers_dispatch_and_tp(self) -> None:
        from modules.kernel_isa.src.execution_binding import (
            build_comm_hints_from_plan,
            build_comm_plan_from_execution_graph,
        )

        ep8_graph = {
            "parallel": "ep8",
            "dense_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "dense_down_proj", "op_type": "gemm"},
            ],
            "moe_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "aiter_topk_softmax", "op_type": "topk"},
                {"name": "mori_ep_dispatch_a2a", "op_type": "comm_ep_dispatch", "co_role": "mori_comm",
                 "params": {"backend": "mori", "mori_quant": "bf16", "topk": 8, "H": 7168}},
                {"name": "aiter_fmoe_fp8_stage1", "op_type": "fmoe"},
                {"name": "aiter_fmoe_fp8_stage2", "op_type": "fmoe_s2"},
                {"name": "mori_ep_combine_a2a", "op_type": "comm_ep_combine", "co_role": "mori_comm",
                 "params": {"backend": "mori", "mori_quant": "bf16", "topk": 8, "H": 7168}},
                {"name": "shared_expert_down", "op_type": "gemm"},
            ],
        }
        ep = build_comm_plan_from_execution_graph(ep8_graph)
        self.assertEqual(ep["schema"], "hsim.lockstep_comm_plan.v1")
        self.assertEqual(ep["source"], "l4_execution_graph")
        self.assertEqual(ep["comm_op_counts"], {"dense": 0, "moe": 2})
        disp, comb = ep["layers"]["moe"]
        self.assertEqual((disp["role"], disp["stage"], disp["pattern"], disp["anchor"]),
                         ("moe_a2a", "dispatch", "ep_dispatch", "before_ffn"))
        # L4 params (backend=mori, mori_quant=bf16) become selection hints.
        self.assertEqual(disp["hint"]["backend"], "mori")
        self.assertEqual(disp["hint"]["dtype"], "bf16")
        self.assertEqual(disp["hint"]["stage"], "dispatch")
        self.assertEqual((comb["role"], comb["stage"], comb["pattern"], comb["anchor"]),
                         ("moe_a2a", "combine", "ep_combine", "after_ffn"))
        hints = build_comm_hints_from_plan(ep)
        self.assertIs(hints["layer_comm_plan"], ep)
        self.assertEqual(hints["moe_a2a_dispatch"]["op_name"], "mori_ep_dispatch_a2a")
        self.assertEqual(hints["moe_a2a_backend"], "mori")

        tp8_graph = {
            "parallel": "tp8",
            "dense_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "attn_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
                {"name": "dense_down_proj", "op_type": "gemm"},
                {"name": "ffn_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
            ],
            "moe_layer_ops": [
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "attn_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
                {"name": "aiter_fmoe_fp8_stage2", "op_type": "fmoe_s2"},
                {"name": "shared_expert_down", "op_type": "gemm"},
                {"name": "moe_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
            ],
        }
        tp = build_comm_plan_from_execution_graph(tp8_graph)
        self.assertEqual(tp["comm_op_counts"], {"dense": 2, "moe": 2})
        self.assertEqual([e["anchor"] for e in tp["layers"]["dense"]], ["after_attn", "after_ffn"])
        self.assertEqual([e["pattern"] for e in tp["layers"]["dense"]], ["allreduce", "allreduce"])
        self.assertEqual([e["anchor"] for e in tp["layers"]["moe"]], ["after_attn", "after_ffn"])
        self.assertEqual([e["op_name"] for e in tp["layers"]["moe"]],
                         ["attn_tp_allreduce", "moe_tp_allreduce"])

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_l4_comm_plan_drives_dispatch_and_allreduce_kernel_sequence(self) -> None:
        from modules.kernel_isa.src.execution_binding import (
            build_comm_hints_from_plan,
            build_comm_plan_from_execution_graph,
        )
        from modules.kernel_isa.src.lockstep_layer import build_default_layer_kernels

        ep8_graph = {
            "parallel": "ep8",
            "dense_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "dense_down_proj", "op_type": "gemm"},
            ],
            "moe_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "moe_router_gemm", "op_type": "gemm"},
                {"name": "aiter_topk_softmax", "op_type": "topk"},
                {"name": "mori_ep_dispatch_a2a", "op_type": "comm_ep_dispatch", "co_role": "mori_comm",
                 "params": {"backend": "mori", "mori_quant": "bf16", "topk": 8, "H": 7168}},
                {"name": "aiter_fmoe_fp8_stage1", "op_type": "fmoe"},
                {"name": "aiter_fmoe_fp8_stage2", "op_type": "fmoe_s2"},
                {"name": "mori_ep_combine_a2a", "op_type": "comm_ep_combine", "co_role": "mori_comm",
                 "params": {"backend": "mori", "mori_quant": "bf16", "topk": 8, "H": 7168}},
                {"name": "shared_expert_down", "op_type": "gemm"},
            ],
        }
        tp8_graph = {
            "parallel": "tp8",
            "dense_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "attn_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
                {"name": "dense_down_proj", "op_type": "gemm"},
                {"name": "ffn_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
            ],
            "moe_layer_ops": [
                {"name": "mla_core_attention", "op_type": "mla_attn"},
                {"name": "o_proj", "op_type": "gemm"},
                {"name": "attn_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
                {"name": "aiter_fmoe_fp8_stage2", "op_type": "fmoe_s2"},
                {"name": "shared_expert_down", "op_type": "gemm"},
                {"name": "moe_tp_allreduce", "op_type": "comm_tp_allreduce", "co_role": "allreduce"},
            ],
        }
        old = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        os.environ["HSIM_IMAGE_CATALOG_DIR"] = self.CATALOG_DIR
        try:
            ep_plan = build_comm_plan_from_execution_graph(ep8_graph)
            ep_specs = build_default_layer_kernels(
                num_gpus=8, batch_tokens=32, hidden_dim=7168, top_k=8, dtype="fp8",
                phase="decode", gpu_arch="mi300x", max_ctas_per_rank=2,
                layer_plan=[{"index": 0, "kind": "dense"}, {"index": 3, "kind": "moe"}],
                comm_hints=build_comm_hints_from_plan(ep_plan), comm_plan=ep_plan,
            )
            # EP8: L4 dense layer has no comm -> no invented allreduce.
            self.assertEqual(
                [s["role"] for s in ep_specs if s["layer_kind"] == "dense"],
                ["compute", "compute", "compute"],
            )
            moe = [s for s in ep_specs if s["layer_kind"] == "moe"]
            self.assertEqual([s["role"] for s in moe],
                             ["compute", "compute", "comm", "compute", "comm"])
            self.assertEqual(moe[2]["comm_pattern"], "ep_dispatch")
            self.assertEqual(moe[2]["l4_op_name"], "mori_ep_dispatch_a2a")
            self.assertEqual(moe[2]["l4_anchor"], "before_ffn")
            self.assertIn("mori_ep_intranode_dispatch", os.path.basename(moe[2]["co_path"]))
            self.assertEqual(moe[4]["comm_pattern"], "ep_combine")
            self.assertEqual(moe[4]["l4_op_name"], "mori_ep_combine_a2a")
            self.assertEqual(moe[4]["l4_anchor"], "after_ffn")
            self.assertIn("mori_ep_intranode_combine", os.path.basename(moe[4]["co_path"]))
            self.assertFalse(any("allreduce" in s["name"] for s in ep_specs))

            tp_plan = build_comm_plan_from_execution_graph(tp8_graph)
            tp_specs = build_default_layer_kernels(
                num_gpus=8, batch_tokens=32, hidden_dim=7168, top_k=8, dtype="fp8",
                phase="decode", gpu_arch="mi300x", max_ctas_per_rank=2,
                layer_plan=[{"index": 0, "kind": "dense"}, {"index": 3, "kind": "moe"}],
                comm_hints=build_comm_hints_from_plan(tp_plan), comm_plan=tp_plan,
            )
            tp_dense = [s["name"] for s in tp_specs if s["layer_kind"] == "dense"]
            tp_moe = [s["name"] for s in tp_specs if s["layer_kind"] == "moe"]
            self.assertEqual(tp_dense, [
                "L0_mla_qkv_gemm", "L0_mla_attention", "L0_attn_tp_allreduce",
                "L0_dense_ffn_gemm", "L0_ffn_tp_allreduce",
            ])
            self.assertEqual(tp_moe, [
                "L3_mla_qkv_gemm", "L3_mla_attention", "L3_attn_tp_allreduce",
                "L3_moe_grouped_gemm", "L3_moe_tp_allreduce",
            ])
            self.assertTrue(all(s["comm_pattern"].startswith("allreduce")
                                for s in tp_specs if s["role"] == "comm"))
            self.assertFalse(any(s.get("comm_pattern", "").startswith("ep_") for s in tp_specs))
        finally:
            os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            if old is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_image_source_layer_op_plan_drives_full_lockstep_sequence(self) -> None:
        from modules.kernel_isa.src.execution_binding import (
            build_comm_hints_from_plan,
            build_comm_plan_from_execution_graph,
            build_layer_op_plan_from_execution_graph,
        )
        from modules.kernel_isa.src.lockstep_layer import build_default_layer_kernels

        def _op(name, op_type, co_role="", **params):
            return {"name": name, "op_type": op_type, "parallel_scope": "dp_rank",
                    "co_role": co_role, "params": params}

        graph = {
            "source": "image_source_dag:sglang@test", "graph_structure": "image_source_dag",
            "dense_layer_ops": [
                _op("input_rmsnorm_fp8_quant", "glue", "glue_rmsnorm", bytes_per_tok=14336),
                _op("fused_qkv_a_proj_with_mqa", "gemm", "gemm_fp8", N=2112, K=7168, precision="fp8"),
                _op("o_proj", "gemm", "gemm_fp8", N=7168, K=16384, precision="fp8"),
                _op("dense_down_proj", "gemm", "gemm_fp8", N=7168, K=18432, precision="fp8"),
            ],
            "moe_layer_ops": [
                _op("input_rmsnorm_fp8_quant", "glue", "glue_rmsnorm", bytes_per_tok=14336),
                _op("fused_qkv_a_proj_with_mqa", "gemm", "gemm_fp8", N=2112, K=7168, precision="fp8"),
                _op("moe_router_gemm", "gemm", "gemm_bf16", N=256, K=7168, precision="bf16"),
                _op("aiter_biased_grouped_topk", "topk", "topk", n_routed=256, topk=8),
                _op("mori_ep_dispatch_a2a", "comm_ep_dispatch", "mori_comm",
                    topk=8, H=7168, ngpu=8, backend="mori", mori_quant="bf16"),
                _op("aiter_fmoe_fp8_stage1", "fmoe", "fmoe_fp8_s1", n_routed=256, topk=8,
                    experts_per_gpu=32, moe_inter_local=2048, H=7168, precision="fp8"),
                _op("aiter_fmoe_fp8_stage2", "fmoe_s2", "fmoe_fp8_s2", n_routed=256, topk=8,
                    experts_per_gpu=32, moe_inter_local=2048, H=7168, precision="fp8"),
                _op("mori_ep_combine_a2a", "comm_ep_combine", "mori_comm",
                    topk=8, H=7168, ngpu=8, backend="mori", mori_quant="bf16"),
            ],
            "prefill_dense_layer_ops": [], "prefill_moe_layer_ops": [], "tail_ops": [],
        }
        comm_plan = build_comm_plan_from_execution_graph(graph)
        self.assertEqual(comm_plan["source"], "l4_execution_graph")
        layer_plan = build_layer_op_plan_from_execution_graph(graph)
        self.assertEqual(layer_plan["source"], "image_source_dag")
        hints = build_comm_hints_from_plan(comm_plan)
        hints["layer_op_plan"] = layer_plan

        old = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        os.environ["HSIM_IMAGE_CATALOG_DIR"] = self.CATALOG_DIR
        try:
            specs = build_default_layer_kernels(
                num_gpus=8, batch_tokens=32, hidden_dim=7168, top_k=8, dtype="fp8",
                phase="decode", gpu_arch="mi300x", max_ctas_per_rank=2,
                layer_plan=[{"index": 0, "kind": "dense"}, {"index": 3, "kind": "moe"}],
                comm_hints=hints,
            )
        finally:
            os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            if old is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old
        dense = [s["name"] for s in specs if s["layer_kind"] == "dense"]
        self.assertEqual(dense, [
            "L0_input_rmsnorm_fp8_quant", "L0_fused_qkv_a_proj_with_mqa",
            "L0_o_proj", "L0_dense_down_proj",
        ])
        moe = [s for s in specs if s["layer_kind"] == "moe"]
        self.assertEqual([s["name"] for s in moe], [
            "L3_input_rmsnorm_fp8_quant", "L3_fused_qkv_a_proj_with_mqa",
            "L3_moe_router_gemm", "L3_aiter_biased_grouped_topk",
            "L3_mori_ep_dispatch_a2a", "L3_aiter_fmoe_fp8_stage1",
            "L3_aiter_fmoe_fp8_stage2", "L3_mori_ep_combine_a2a",
        ])
        self.assertEqual(moe[4]["comm_pattern"], "ep_dispatch")
        self.assertEqual(moe[4]["role"], "comm")
        self.assertEqual(moe[7]["comm_pattern"], "ep_combine")
        # compute ops carry image graph provenance and deterministic Kernel Lock resolution
        self.assertEqual(moe[1]["graph_plan_source"], "image_source_dag")
        self.assertTrue(
            str(moe[1]["co_source"]).startswith("kernel_lock:"),
            f"Expected kernel_lock:* co_source, got {moe[1].get('co_source')!r}",
        )
        self.assertTrue(all(s.get("co_path") for s in moe))
        # no legacy hardcoded 3-stage template kernels
        self.assertFalse(any("mla_qkv_gemm" in s["name"] or "mla_attention" == s["name"].split("_", 1)[-1] for s in specs))

    def test_ep_dispatch_template_uses_routing_weighted_recv(self) -> None:
        import re

        from modules.kernel_isa.src.lockstep_layer import lift_real_co_for_lockstep

        mat = [
            [0.0, 10.0, 0.2, 0.2],
            [0.2, 0.0, 0.2, 0.2],
            [0.2, 0.2, 0.0, 0.2],
            [10.0, 0.2, 0.2, 0.0],
        ]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "dispatch.htr")
            meta = lift_real_co_for_lockstep(
                co_path="", out_htr_path=out, kernel_name="dispatch", role="comm",
                num_gpus=4, per_rank_ctas=[2] * 4, comm_pattern="ep_dispatch",
                payload_bytes_per_rank=65536, peer_traffic_matrix=mat, strict_binding=True,
            )
            self.assertEqual(meta["comm_pattern"], "ep_dispatch")
            self.assertEqual(meta["comm_pattern_family"], "a2a")
            self.assertTrue(meta["comm_semantics"]["send_weighted"])
            self.assertTrue(meta["comm_semantics"]["recv_weighted"])
            self.assertFalse(meta["comm_semantics"]["second_stage_broadcast"])
            self.assertTrue(meta["binding_check"]["ok"])
            with open(out, "r", encoding="utf-8") as f:
                txt = f.read()
            seg = re.search(r"TEMPLATE comm_r0_lead\n(.*?)ENDTEMPLATE", txt, re.S).group(1)
            recv = {int(peer): int(n) for n, peer in re.findall(r"^LD 0x\S+ (\d+) (?:sc0|nt) peer=(\d+)", seg, re.M)}
            send = {int(peer): int(n) for n, peer in re.findall(r"^ST 0x\S+ (\d+) \S+ peer=(\d+)", seg, re.M)}
            # Hot outgoing peer (1) gets the largest publish, hot incoming peer (3) the largest receive.
            self.assertGreater(send[1], send[2])
            self.assertEqual(send[2], send[3])
            self.assertGreater(recv[3], recv[1])
            self.assertEqual(recv[1], recv[2])

    def test_launch_geometry_does_not_confuse_blockdim_with_griddim(self) -> None:
        from modules.kernel_isa.src.execution_binding import resolve_launch_geometry

        g_co = resolve_launch_geometry(
            co_meta={"arch": "gfx942", "reqd_workgroup_size": [512, 1, 1]},
            arch="gfx942",
            fallback_ctas=4,
            fallback_waves=2,
        )
        self.assertEqual(g_co.waves_per_cta, 8)
        self.assertEqual(g_co.ctas_per_gpu, 4)
        self.assertEqual(g_co.block_provenance, "exact_arch_co")
        self.assertEqual(g_co.grid_provenance, "model_default")

        g_both = resolve_launch_geometry(
            co_meta={"arch": "gfx942", "reqd_workgroup_size": [512, 1, 1]},
            tuning_rows=[{"gpu_arch": "gfx942", "block_num": 32}],
            arch="gfx942",
            fallback_ctas=4,
            fallback_waves=2,
        )
        self.assertEqual(g_both.ctas_per_gpu, 32)
        self.assertEqual(g_both.waves_per_cta, 8)
        self.assertEqual(g_both.block_provenance, "exact_arch_co")
        self.assertEqual(g_both.grid_provenance, "exact_arch_tuning")
        self.assertEqual(g_both.provenance, "exact_arch_co")

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_whole_binary_causal_signal_dominator_and_parametric_real_co(self) -> None:
        co_files = [
            "flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co",
            "flydsl_ep_intranode_combine_bf16_fp8bw_gfx942_jit.co",
            "mori_ep_intranode_dispatch_gfx942_jit.co",
        ]
        with tempfile.TemporaryDirectory() as td:
            for fn in co_files:
                co = os.path.join(self.CATALOG_DIR, "co", fn)
                out = os.path.join(td, f"{fn}.htr")
                meta = lift_real_co_for_lockstep(
                    co_path=co, out_htr_path=out, kernel_name=fn, role="comm",
                    num_gpus=8, per_rank_ctas=[2] * 8, waves_per_cta=4,
                    gfx_arch="gfx942", strict_binding=True,
                    explicit_symbol=(
                        "EpDispatchIntraNodeLLKernel_bf16"
                        if fn == "mori_ep_intranode_dispatch_gfx942_jit.co"
                        else ""
                    ),
                )
                chk = meta["binding_check"]
                self.assertEqual(chk["plan_id"], "whole_binary_cfg_v1", fn)
                self.assertEqual(chk["dropped_branch_ops"], 0, fn)
                self.assertTrue(chk["ok"], fn)
                self.assertTrue(chk["contract"]["ok"], fn)
                self.assertTrue(chk["contract"]["checks"].get("causal_signal_placement"), fn)
                sa = chk["signal_anchor"]
                self.assertEqual(sa["placement"], "cfg_dominator_in_place", fn)
                self.assertGreater(sa["anchor_idx"], 0, fn)
                tp = chk["template_policy"]
                self.assertEqual(tp["mode"], "parametric_real_co", fn)
                self.assertFalse(tp["basis_mismatch"], fn)
                self.assertEqual(tp["publish_inst_lines"], 0, fn)
                self.assertEqual(tp["gather_inst_lines"], 0, fn)
                self.assertEqual(tp["gap_bytes"], 0, fn)
                if fn == "mori_ep_intranode_dispatch_gfx942_jit.co":
                    self.assertGreater(len(chk["uniformized_barrier_cbrs"]), 0, fn)
                if fn == "flydsl_ep_intranode_combine_bf16_fp8bw_gfx942_jit.co":
                    self.assertGreater(chk["normalized_loop_cbrs"], 0, fn)

    def test_nested_loop_normalizer_caps_combinatorial_blowup(self) -> None:
        from modules.kernel_isa.src.execution_binding import normalize_nested_loop_cbrs

        # 4-deep nested trip=4 loops plus a duplicate latch sharing header L0
        ops = [
            {"op": "LABEL", "name": "L0"},
            {"op": "LABEL", "name": "L1"},
            {"op": "LABEL", "name": "L2"},
            {"op": "LABEL", "name": "L3"},
            {"op": "ALU", "dst": 0, "s0": 0, "s1": 0},
            {"op": "CBR", "target": "L3", "mode": "loop", "trip": 4},  # idx 5
            {"op": "CBR", "target": "L2", "mode": "loop", "trip": 4},  # idx 6
            {"op": "CBR", "target": "L1", "mode": "loop", "trip": 4},  # idx 7
            {"op": "CBR", "target": "L0", "mode": "loop", "trip": 4},  # idx 8 (dup latch)
            {"op": "CBR", "target": "L0", "mode": "loop", "trip": 4},  # idx 9 (closing latch)
        ]
        ov = normalize_nested_loop_cbrs(ops, max_effective_iters=8)
        self.assertEqual(ov[8], 1)  # duplicate earlier latch deduped to 1
        prod = 1
        for i in (5, 6, 7, 9):
            prod *= ov[i]
        self.assertLessEqual(prod, 8)
        self.assertEqual(ov[9], 4)  # outermost keeps 4
        self.assertEqual(ov[7], 2)  # next nested gets 2 (4*2=8)
        self.assertEqual(ov[6], 1)  # deeper loops capped to 1
        self.assertEqual(ov[5], 1)

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_mori_dispatch_unmatched_spins_classified_as_data_copy_loops(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import _lockstep_execution_disclosures

        co = os.path.join(self.CATALOG_DIR, "co", "mori_ep_intranode_dispatch_gfx942_jit.co")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "mori_d.htr")
            meta = lift_real_co_for_lockstep(
                co_path=co, out_htr_path=out, kernel_name="mori_d", role="comm",
                num_gpus=8, per_rank_ctas=[2] * 8, gfx_arch="gfx942", strict_binding=True,
                # This test asserts the Low-Latency variant's 5 unmatched data_copy_loop spins.
                explicit_symbol="EpDispatchIntraNodeLLKernel_bf16",
            )
            chk = meta["binding_check"]
            cls_map = chk["sync_structure"]["unmatched_spin_classifications"]
            # Orthogonal pointer attribution removes fake sc0 injection onto plain data-copy LDs,
            # eliminating the 5 false unmatched data-copy-loop spin CBRs completely.
            self.assertEqual(len(cls_map), 0)
            self.assertEqual(chk["replaced_spin_cbrs"], 3)
            disc = _lockstep_execution_disclosures(
                [{"name": "mori_d", "role": "comm", "co_source": meta["co_source"], "binding_check": chk}],
                [meta], phase="decode", num_gpus=8,
            )
            by_code = {e["code"]: e for e in disc["entries"]}
            self.assertNotIn("l1.unmatched_spin_cbrs.mori_d", by_code)

    @unittest.skipUnless(os.path.isdir(os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "runs", "image_catalogs",
        "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "co")),
        "real extracted image catalog not present")
    def test_multinode_transport_binding_and_internode_co_disclosure(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import _lockstep_execution_disclosures

        co = os.path.join(self.CATALOG_DIR, "co", "flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "disp16.htr")
            meta = lift_real_co_for_lockstep(
                co_path=co, out_htr_path=out, kernel_name="disp16", role="comm",
                num_gpus=16, gpus_per_node=8, per_rank_ctas=[2] * 16,
                gfx_arch="gfx942", strict_binding=True,
            )
            cs = meta["comm_semantics"]
            self.assertTrue(cs["multi_node"])
            self.assertEqual(cs["transport_binding"], "xgmi_plus_rdma_bulk")
            self.assertGreater(cs["internode_peer_ops"], 0)
            self.assertTrue(cs["internode_co_mismatch"])
            with open(out, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("vc=bulk", txt)
            disc = _lockstep_execution_disclosures(
                [{"name": "disp16", "role": "comm", "co_source": meta["co_source"], "binding_check": meta["binding_check"]}],
                [meta], phase="decode", num_gpus=16,
            )
            by_code = {e["code"]: e for e in disc["entries"]}
            self.assertIn("l2.internode_co_missing.disp16", by_code)
            self.assertEqual(by_code["l2.internode_co_missing.disp16"]["kind"], "fallback")

    def test_tbo_measured_skew_scale_overrides_heuristic_half(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import apply_lockstep_closed_loop_to_step

        d_layer = {"proj": 100.0, "attn": 100.0, "ffn": 100.0, "glue": 10.0, "comm": 0.0, "l2_warm_saved_us": 0.0, "tbo_active": False}
        m_layer = {"proj": 100.0, "attn": 100.0, "ffn": 100.0, "glue": 10.0, "comm": 40.0, "l2_warm_saved_us": 0.0, "tbo_active": True}
        fb_heur = {
            "valid": True, "cross_kernel_cache_hit_rate_pct": 90.0,
            "by_kind": {"moe": {"simulated_layers": 1, "mean_comm_arrival_skew_us": 10.0, "mean_comm_finish_tail_us": 0.0, "mean_l2_mall_hit_rate_pct": 90.0}},
        }
        adj_heur = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_layer, n_d=0, n_m=10, feedback=fb_heur)
        self.assertEqual(adj_heur["tbo_scale_source"], "heuristic_half_overlap")
        self.assertAlmostEqual(adj_heur["lockstep_skew_added_us"], 50.0, places=3)

        fb_meas = {
            "valid": True, "cross_kernel_cache_hit_rate_pct": 90.0,
            "by_kind": {"moe": {"simulated_layers": 1, "mean_comm_arrival_skew_us": 10.0, "mean_comm_finish_tail_us": 0.0, "mean_l2_mall_hit_rate_pct": 90.0, "tbo_measured_skew_scale": 0.35}},
        }
        adj_meas = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_layer, n_d=0, n_m=10, feedback=fb_meas)
        self.assertEqual(adj_meas["tbo_scale_source"], "cpp_dual_stream_measured")
        self.assertAlmostEqual(adj_meas["lockstep_skew_added_us"], 35.0, places=3)

    def test_run_g3_sensitivity_sweep_cpp_bounds(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import run_g3_sensitivity_sweep

        with tempfile.TemporaryDirectory() as td:
            res = run_g3_sensitivity_sweep(
                out_dir=td,
                num_gpus=4,
                gpu_arch="mi300x",
                batch_tokens=16,
                hidden_dim=7168,
                phase="decode",
                fidelity="fast",
                xcds_override=1,
                cus_override=2,
                max_ctas_per_rank=2,
                include_flush_l2=False,
            )
        env = res["envelope"]
        self.assertEqual(env["schema"], "hsim.g3_sensitivity_envelope.v1")
        self.assertEqual(env["basis"], "cpp_lockstep_sweep")
        self.assertGreater(res["nominal_us"], 0.0)
        self.assertGreaterEqual(res["skew_high_us"], res["skew_low_us"] * 0.9)

    def test_p7a_image_launch_geometry_k_tiles_and_moe_routing(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import (
            compute_k_tile_sampling,
            resolve_image_comm_launch_geometry,
            resolve_moe_routing_distribution,
        )

        # FlyDSL Standalone EP image default geometries (128x4 dispatch, 128x8 combine)
        g_disp = resolve_image_comm_launch_geometry(
            role="moe_a2a", stage="dispatch", backend="flydsl", gpu_arch="mi300x",
        )
        self.assertEqual(g_disp["ctas"], 128)
        self.assertEqual(g_disp["waves"], 4)
        self.assertIn("flydsl", g_disp["source"])

        g_comb = resolve_image_comm_launch_geometry(
            role="moe_a2a", stage="combine", backend="flydsl", gpu_arch="mi300x",
        )
        self.assertEqual(g_comb["ctas"], 128)
        self.assertEqual(g_comb["waves"], 8)
        self.assertIn("flydsl", g_comb["source"])

        # Steady-state K-loop sampling
        k_fp8 = compute_k_tile_sampling(7168, "fp8")
        self.assertEqual(k_fp8["tile_k"], 256)
        self.assertEqual(k_fp8["k_tiles"], 28)
        self.assertEqual(k_fp8["sim_loop_iters"], 8)
        self.assertAlmostEqual(k_fp8["k_tile_scale"], 3.5, places=4)

        k_bf16 = compute_k_tile_sampling(512, "bf16")
        self.assertEqual(k_bf16["tile_k"], 128)
        self.assertEqual(k_bf16["k_tiles"], 4)
        self.assertEqual(k_bf16["sim_loop_iters"], 4)
        self.assertAlmostEqual(k_bf16["k_tile_scale"], 1.0, places=4)

        # First-principles MoE routing + explicit matrix override
        rt = resolve_moe_routing_distribution(
            num_gpus=8, batch_tokens=64, num_routed_experts=256, top_k=8,
        )
        self.assertEqual(rt["source"], "moe_routing_first_principles")
        self.assertEqual(len(rt["src_dst_matrix"]), 8)
        self.assertEqual(len(rt["src_dst_matrix"][0]), 8)
        self.assertEqual(len(rt["per_rank_tokens"]), 8)
        self.assertGreaterEqual(rt["straggler_skew"], 1.0)

        custom_mat = [[0.0 if i == j else 10.0 * (j + 1) for j in range(4)] for i in range(4)]
        rt_exp = resolve_moe_routing_distribution(num_gpus=4, routing_matrix=custom_mat)
        self.assertEqual(rt_exp["source"], "explicit_routing_matrix")
        self.assertEqual(len(rt_exp["src_dst_matrix"]), 4)
        self.assertGreater(rt_exp["per_rank_ratios"][3], rt_exp["per_rank_ratios"][0])

        # Representative CTA + io_scale vs --full-grid
        co_path, _ = resolve_real_co_for_role("allreduce_rmsnorm", "mi300x")
        self.assertTrue(os.path.isfile(co_path))
        with tempfile.TemporaryDirectory() as td:
            htr_rep = os.path.join(td, "rep.htr")
            meta_rep = lift_real_co_for_lockstep(
                co_path=co_path,
                out_htr_path=htr_rep,
                kernel_name="ar_rep",
                role="comm",
                num_gpus=8,
                per_rank_ctas=[128] * 8,
                waves_per_cta=4,
                xcds_per_gpu=4,
                loop_iters=1,
                comm_pattern="allreduce_1stage",
                payload_bytes_per_rank=65536,
                full_grid=False,
                rep_ctas_per_xcd=2,
            )
            self.assertTrue(meta_rep["rep_cta_reduction_active"])
            self.assertFalse(meta_rep["full_grid"])
            self.assertEqual(meta_rep["target_ctas_per_rank"], 128)
            self.assertEqual(meta_rep["sim_ctas_per_rank"], 8)
            with open(htr_rep, "r", encoding="utf-8") as f:
                rep_txt = f.read()
            self.assertIn("io_scale=", rep_txt)

            htr_full = os.path.join(td, "full.htr")
            meta_full = lift_real_co_for_lockstep(
                co_path=co_path,
                out_htr_path=htr_full,
                kernel_name="ar_full",
                role="comm",
                num_gpus=4,
                per_rank_ctas=[16] * 4,
                waves_per_cta=2,
                xcds_per_gpu=4,
                loop_iters=1,
                comm_pattern="allreduce_1stage",
                payload_bytes_per_rank=65536,
                full_grid=True,
            )
            self.assertFalse(meta_full["rep_cta_reduction_active"])
            self.assertTrue(meta_full["full_grid"])
            self.assertEqual(meta_full["sim_ctas_per_rank"], 16)
            with open(htr_full, "r", encoding="utf-8") as f:
                full_txt = f.read()
            self.assertNotIn("io_scale=", full_txt)

    def test_p7b_megamoe_v2_auto_dispatch_and_direct_l4_replacement(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import (
            _lockstep_execution_disclosures,
            apply_lockstep_closed_loop_to_step,
            resolve_megamoe_fused_mode,
        )

        # Auto dispatch: MI300X standalone, MI355X fused, explicit overrides respected
        self.assertFalse(resolve_megamoe_fused_mode("mi300x", "auto", "flydsl"))
        self.assertTrue(resolve_megamoe_fused_mode("mi355x", "auto", "flydsl"))
        self.assertFalse(resolve_megamoe_fused_mode("mi355x", "auto", "mori"))
        self.assertTrue(resolve_megamoe_fused_mode("mi300x", "on", "flydsl"))
        self.assertFalse(resolve_megamoe_fused_mode("mi355x", "off", "flydsl"))

        # No false l1.flydsl_persistent_split_granularity disclosure on MI300X standalone EP
        d_mi300 = _lockstep_execution_disclosures(
            kernel_summaries=[],
            lifted_meta=[
                {"role": "compute", "name": "gemm"},
                {"role": "comm", "name": "disp", "co_source": "flydsl_dispatch_intranode"},
            ],
            gpu_arch="mi300x",
        )
        self.assertFalse(
            any(e.get("code") == "l1.flydsl_persistent_split_granularity" for e in (d_mi300.get("entries") or []))
        )

        # Direct L4 replacement for MegaMoE v2 fused stages
        d_layer = {"proj": 10.0, "attn": 20.0, "ffn": 30.0, "glue": 5.0, "comm": 4.0, "l2_warm_saved_us": 1.0}
        m_layer = {"proj": 10.0, "attn": 20.0, "ffn": 80.0, "glue": 6.0, "comm": 50.0, "l2_warm_saved_us": 2.0}
        fb = {
            "valid": True,
            "cross_kernel_cache_hit_rate_pct": 50.0,
            "by_kind": {
                "moe": {
                    "megamoe_fused_active": True,
                    "mean_megamoe_fused_ffn_comm_us": 105.0,
                    "mean_l2_mall_hit_rate_pct": 50.0,
                    "mean_skew_overhead_us": 7.5,
                },
            },
        }
        adj = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_layer, n_d=1, n_m=4, feedback=fb)
        self.assertTrue(adj["applied"])
        self.assertEqual(adj["moe_ffn_comm_source"], "cpp_megamoe_v2_fused_direct")
        self.assertAlmostEqual(adj["megamoe_fused_replaced_us"], 4 * 105.0, places=3)
        self.assertAlmostEqual(adj["tot_ffn"], 30.0 + 4 * 105.0, places=3)
        self.assertAlmostEqual(adj["tot_comm"], 4.0, places=3)

    def test_p7b_8gpu_megamoe_v2_fused_live_lockstep(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import extract_lockstep_layer_feedback

        with tempfile.TemporaryDirectory() as td:
            rep = run_lockstep_layer_simulation(
                out_dir=td,
                num_gpus=8,
                gpu_arch="mi300x",
                batch_tokens=64,
                hidden_dim=7168,
                top_k=8,
                dtype="fp8",
                phase="decode",
                fidelity="fast",
                layers_spec="3",
                xcds_override=4,
                cus_override=4,
                megamoe_fused="on",
            )
        self.assertGreater(int(rep["total_remote_lines"]), 0)
        self.assertGreater(int(rep["total_event_wait_cycles"]), 0)
        fb = extract_lockstep_layer_feedback(rep)
        moe_fb = (fb.get("by_kind") or {}).get("moe") or {}
        self.assertTrue(bool(moe_fb.get("megamoe_fused_active")), f"Expected megamoe_fused_active in {moe_fb}")
        self.assertGreater(float(moe_fb.get("mean_megamoe_fused_ffn_comm_us") or 0.0), 0.0)

    def test_direction_b_unified_stage4e_xcd_io_warp_phases_and_accounting(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import (
            apply_lockstep_closed_loop_to_step,
            build_default_layer_kernels,
        )

        # 1) QuickReduce wire compression scales down dense AllReduce payload when >= threshold
        specs_raw = build_default_layer_kernels(
            num_gpus=4, batch_tokens=128, hidden_dim=7168, phase="decode",
            gpu_arch="mi300x", layer_plan=[{"index": 0, "kind": "dense"}],
            quick_reduce_quant="none",
        )
        specs_qr = build_default_layer_kernels(
            num_gpus=4, batch_tokens=128, hidden_dim=7168, phase="decode",
            gpu_arch="mi300x", layer_plan=[{"index": 0, "kind": "dense"}],
            quick_reduce_quant="int4", quick_reduce_threshold_bytes=1048576,
        )
        raw_ar = next(s for s in specs_raw if s.get("role") == "comm")
        qr_ar = next(s for s in specs_qr if s.get("role") == "comm")
        self.assertLess(int(qr_ar["payload_bytes_per_rank"]), int(raw_ar["payload_bytes_per_rank"]))

        # 2) Live 4-GPU unified Stage 4e emits xcd_io and warp_phases directly
        with tempfile.TemporaryDirectory() as td:
            rep = run_lockstep_layer_simulation(
                out_dir=td,
                num_gpus=4,
                gpu_arch="mi300x",
                batch_tokens=32,
                hidden_dim=7168,
                top_k=8,
                dtype="fp8",
                phase="decode",
                fidelity="cycle",
                layers_spec="representative",
                xcds_override=2,
                cus_override=4,
                max_ctas_per_rank=4,
            )
        self.assertIsInstance(rep.get("xcd_io"), dict)
        self.assertTrue(rep["xcd_io"].get("enabled"))
        self.assertEqual(rep["xcd_io"].get("n_iods"), 4)
        self.assertIsInstance(rep.get("warp_phases"), list)
        self.assertGreater(len(rep["warp_phases"]), 0)

        # 3) apply_lockstep_closed_loop_to_step: hit_pct=0.0 must NOT fall back to global_ck_hit,
        #    and comm_skipped_for_lockstep uses direct Stage 4e comm + preserves uncovered_comm_us.
        d_layer = {
            "proj": 10.0, "attn": 20.0, "ffn": 30.0, "glue": 10.0, "comm": 3.5,
            "uncovered_comm_us": 3.5, "comm_skipped_for_lockstep": True,
            "has_collective_comm": True, "l2_warm_saved_us": 2.0,
        }
        m_layer = {
            "proj": 10.0, "attn": 20.0, "ffn": 60.0, "glue": 10.0, "comm": 0.0,
            "uncovered_comm_us": 0.0, "comm_skipped_for_lockstep": True,
            "has_collective_comm": True, "l2_warm_saved_us": 2.0,
        }
        fb = {
            "valid": True,
            "cross_kernel_cache_hit_rate_pct": 80.0,
            "by_kind": {
                "dense": {
                    "simulated_layers": 1,
                    "mean_l2_mall_hit_rate_pct": 0.0,
                    "mean_comm_arrival_skew_us": 1.0,
                    "mean_comm_finish_tail_us": 0.0,
                    "total_comm_arrival_skew_us": 1.0,
                    "total_comm_finish_tail_us": 0.0,
                    "mean_comm_max_dur_us": 25.0,
                    "total_comm_max_dur_us": 25.0,
                },
                "moe": {
                    "simulated_layers": 1,
                    "mean_l2_mall_hit_rate_pct": 50.0,
                    "mean_comm_arrival_skew_us": 4.0,
                    "mean_comm_finish_tail_us": 2.0,
                    "total_comm_arrival_skew_us": 4.0,
                    "total_comm_finish_tail_us": 2.0,
                    "mean_comm_max_dur_us": 40.0,
                    "total_comm_max_dur_us": 40.0,
                },
            },
        }
        adj = apply_lockstep_closed_loop_to_step(d_layer=d_layer, m_layer=m_layer, n_d=2, n_m=3, feedback=fb)
        self.assertTrue(adj["applied"])
        self.assertEqual(adj["comm_source"], "stage4e_direct_measured")
        # Dense has genuine 0.0% L2 hit -> 0 L2 savings (glue_unwarmed = 12.0 * 2 = 24.0)
        # MoE has 50% hit -> default coeff 0.18 * 0.5 = 0.09 savings per layer on 12.0 = 1.08 us -> 10.92 * 3 = 32.76
        self.assertAlmostEqual(adj["tot_glue"], 24.0 + 32.76, places=3)
        # Direct comm = 2*25 + 3*40 = 170.0 plus uncovered QuickReduce 2*3.5 = 7.0 -> 177.0
        self.assertAlmostEqual(adj["tot_comm"], 177.0, places=3)
        self.assertAlmostEqual(adj["uncovered_comm_preserved_us"], 7.0, places=3)

    def test_direction_b_token_buckets_cache_key_lru_and_negative_cache(self) -> None:
        from unittest.mock import patch
        from modules.kernel_isa.src.io_oracle_mixin import L2IoCoSimMixin

        _bucket_lockstep_tokens = L2IoCoSimMixin._bucket_lockstep_tokens

        # Fine decode & prefill buckets (preserve small batches 1/2/4/8/16 without 32x distortion)
        self.assertEqual(_bucket_lockstep_tokens(1, "decode"), 1)
        self.assertEqual(_bucket_lockstep_tokens(2, "decode"), 2)
        self.assertEqual(_bucket_lockstep_tokens(4, "decode"), 4)
        self.assertEqual(_bucket_lockstep_tokens(7, "decode"), 8)
        self.assertEqual(_bucket_lockstep_tokens(16, "decode"), 16)
        self.assertEqual(_bucket_lockstep_tokens(256, "prefill"), 512)
        self.assertEqual(_bucket_lockstep_tokens(512, "prefill"), 512)
        self.assertNotEqual(_bucket_lockstep_tokens(512, "prefill"), _bucket_lockstep_tokens(1024, "prefill"))

        class _DummyOracle(L2IoCoSimMixin):
            def __init__(self) -> None:
                self._init_io_cosim(
                    lockstep_layer=True,
                    lockstep_scope="both",
                    lockstep_full_grid=False,
                )
                self.cal_file = "cal_a.json"
                self.no_cal = False

        o = _DummyOracle()
        o._lockstep_cache_max = 8
        calls = {"n": 0}

        def _fake_fail(**kwargs):
            calls["n"] += 1
            raise RuntimeError("simulated_lockstep_failure")

        with patch("modules.kernel_isa.src.lockstep_layer.run_lockstep_layer_simulation", side_effect=_fake_fail):
            r1 = o.eval_lockstep_layer_closed_loop(gpu_arch="mi300x", num_gpus=8, phase="decode", batch_tokens=16)
            r2 = o.eval_lockstep_layer_closed_loop(gpu_arch="mi300x", num_gpus=8, phase="decode", batch_tokens=16)
        self.assertIsNone(r1)
        self.assertIsNone(r2)
        self.assertEqual(calls["n"], 1, "Negative cache must prevent retry storm on identical failing key")

        # Verify different gpus_per_node / quick_reduce_quant / batch_tokens produce distinct cache keys & LRU evicts oldest
        o._lockstep_neg_cache.clear()
        calls["n"] = 0

        def _fake_ok(**kwargs):
            calls["n"] += 1
            return {
                "phase": kwargs.get("phase", "decode"),
                "batch_tokens": kwargs.get("batch_tokens", 16),
                "total_cycles": 1000, "total_us": 10.0, "max_arrival_skew_us": 1.0,
                "cross_kernel_cache_hit_rate_pct": 50.0,
                "records": [],
                "effective_freq_ghz": 1.7, "xcd_io": {"enabled": True, "n_iods": 4}, "warp_phases": [],
                "kernels": [
                    {
                        "name": "L0_comm_ar", "kind": "comm", "layer_idx": 0, "layer_kind": "dense",
                        "arrival_skew_us": 0.5, "finish_tail_us": 0.2, "max_dur_us": 15.0,
                        "l2_hits": 100, "ic_hits": 20, "hbm_cnt": 80,
                    },
                    {
                        "name": "L1_comm_a2a", "kind": "comm", "layer_idx": 1, "layer_kind": "moe",
                        "arrival_skew_us": 1.0, "finish_tail_us": 0.5, "max_dur_us": 25.0,
                        "l2_hits": 90, "ic_hits": 10, "hbm_cnt": 100,
                    },
                ],
            }

        test_cases = [
            (8, "none", 1), (4, "none", 1), (8, "int4", 1), (4, "int4", 1),
            (8, "none", 2), (4, "none", 2), (8, "int4", 2), (4, "int4", 2),
            (8, "none", 4), (4, "none", 4),
        ]
        with patch("modules.kernel_isa.src.lockstep_layer.run_lockstep_layer_simulation", side_effect=_fake_ok):
            for idx, (gpn, qr, btok) in enumerate(test_cases):
                res = o.eval_lockstep_layer_closed_loop(
                    gpu_arch="mi300x", num_gpus=8, gpus_per_node=gpn,
                    phase="decode", batch_tokens=btok, quick_reduce_quant=qr,
                )
                self.assertTrue(res.get("valid"), f"iter {idx} should succeed")
        self.assertEqual(calls["n"], len(test_cases))
        self.assertLessEqual(len(o._lockstep_cache), 8)
        summ = o.lockstep_telemetry_summary()
        self.assertTrue(summ.get("unified_stage4e_comm"))

    def test_proportional_compute_cta_scaling_and_skew_restore(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import (
            _scale_compute_ctas_proportional,
            build_default_layer_kernels,
            extract_lockstep_layer_feedback,
        )

        # Proportional scaling keeps skew ratio intact
        raw = [1000, 1500, 2000, 3000, 1000, 1200, 1800, 4000]
        sim, scale = _scale_compute_ctas_proportional(raw, 64)
        self.assertEqual(max(sim), 64)
        self.assertAlmostEqual(scale, 4000.0 / 64.0, places=4)
        self.assertAlmostEqual(max(sim) / float(min(sim)), 4.0, delta=0.1)

        # Non-full-grid prefill tok=8192 caps compute CTAs to 64/rank while preserving skew
        specs = build_default_layer_kernels(
            num_gpus=8, batch_tokens=8192, hidden_dim=7168, phase="prefill",
            gpu_arch="mi300x", full_grid=False, max_ctas_per_rank=0, skew_factor=1.6,
        )
        moe_sp = [s for s in specs if s.get("name", "").endswith("moe_grouped_gemm")]
        self.assertTrue(moe_sp)
        self.assertLessEqual(max(moe_sp[0]["per_rank_ctas"]), 64)
        self.assertGreater(float(moe_sp[0].get("cta_scale", 1.0)), 1.0)
        self.assertGreater(max(moe_sp[0]["per_rank_ctas"]), min(moe_sp[0]["per_rank_ctas"]))

        # extract_lockstep_layer_feedback restores arrival_skew_us by preceding compute cta_scale
        mock_rep = {
            "phase": "prefill",
            "layers_spec": "representative",
            "num_gpus": 8,
            "total_us": 100.0,
            "cross_kernel_cache_hit_rate_pct": 50.0,
            "kernels": [
                {
                    "layer_idx": 3, "layer_kind": "moe", "role": "compute",
                    "max_dur_us": 20.0, "median_dur_us": 15.0, "arrival_skew_us": 0.0,
                    "cta_scale": 10.0, "l2_hit": 50, "ic_hit": 50, "hbm": 100,
                },
                {
                    "layer_idx": 3, "layer_kind": "moe", "role": "comm",
                    "max_dur_us": 30.0, "median_dur_us": 28.0, "arrival_skew_us": 2.5,
                    "cta_scale": 1.0, "l2_hit": 20, "ic_hit": 10, "hbm": 70,
                },
            ],
        }
        fb = extract_lockstep_layer_feedback(mock_rep)
        self.assertAlmostEqual(fb["by_kind"]["moe"]["mean_comm_arrival_skew_us"], 25.0, places=3)
        self.assertAlmostEqual(fb["by_kind"]["moe"]["mean_comm_max_dur_us"], 30.0, places=3)

    def test_pure_compute_single_gpu_collapse_and_timeout_fail_fast(self) -> None:
        import inspect
        import io as _io
        from contextlib import redirect_stderr
        from unittest.mock import patch
        from modules.kernel_isa.src.lockstep_layer import run_lockstep_layer_simulation
        from modules.microarch.python.runner import SimulationTimeoutError
        from modules.kernel_isa.src.io_oracle_mixin import L2IoCoSimMixin

        # Default lockstep timeout must be 7200s
        sig = inspect.signature(run_lockstep_layer_simulation)
        self.assertEqual(sig.parameters["timeout_sec"].default, 7200)

        # Pure-compute specs (0 comm kernels) collapse to 1 GPU when not full_grid
        with tempfile.TemporaryDirectory() as td:
            specs = [
                {
                    "name": "pure_comp_0", "role": "compute", "layer_idx": 0, "layer_kind": "dense",
                    "co_path": "", "per_rank_ctas": [2] * 8, "waves_per_cta": 1, "loop_iters": 1,
                },
                {
                    "name": "pure_comp_1", "role": "compute", "layer_idx": 0, "layer_kind": "dense",
                    "co_path": "", "per_rank_ctas": [2] * 8, "waves_per_cta": 1, "loop_iters": 1,
                },
            ]
            rep = run_lockstep_layer_simulation(
                out_dir=td, num_gpus=8, gpu_arch="mi300x", kernel_specs=specs,
                fidelity="fast", full_grid=False,
            )
            self.assertEqual(rep["num_gpus"], 8)
            self.assertEqual(rep.get("sim_gpus"), 1)
            entries = (rep.get("disclosures") or {}).get("entries") or []
            self.assertTrue(any(e.get("code") == "l2.lockstep.pure_compute_single_gpu_collapse" for e in entries))

        # SimulationTimeoutError must fail fast (NOT be swallowed into negative cache)
        class _DummyOracle(L2IoCoSimMixin):
            def __init__(self) -> None:
                self._init_io_cosim(
                    lockstep_layer=True,
                    lockstep_scope="decode",
                    lockstep_full_grid=False,
                )
                self.threads = 1
                self.bin_path = ""
                self.cal_file = ""
                self.no_cal = True

        o = _DummyOracle()
        err_buf = _io.StringIO()
        with patch.dict(os.environ, {"HETEROSIM_PROGRESS": "1"}):
            with patch(
                "modules.kernel_isa.src.lockstep_layer.run_lockstep_layer_simulation",
                side_effect=SimulationTimeoutError("timed out after 7200s"),
            ):
                with redirect_stderr(err_buf):
                    with self.assertRaises(SimulationTimeoutError):
                        o.eval_lockstep_layer_closed_loop(
                            gpu_arch="mi300x", num_gpus=8, phase="decode", batch_tokens=32,
                        )
        self.assertEqual(len(o._lockstep_neg_cache), 0)
        self.assertIn("多卡跨层锁步 (8G decode tok=32)", err_buf.getvalue())

    def test_infer_lockstep_kernel_filter_multi_kernel_cos(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import _infer_lockstep_kernel_filter

        self.assertEqual(
            _infer_lockstep_kernel_filter(
                "/tmp/mori_ep_intranode_combine_gfx942_jit.co",
                kernel_name="mori_ep_combine_a2a",
                role="comm",
                comm_policy={"mori_quant": "bf16"},
            ),
            "EpCombineIntraNodeKernel_bf16_p2p",
        )
        self.assertEqual(
            _infer_lockstep_kernel_filter(
                "/tmp/mori_ep_intranode_combine_gfx942_jit.co",
                kernel_name="mori_ep_combine_a2a",
                role="comm",
                comm_policy={"mori_quant": "fp8-blockwise"},
            ),
            "EpCombineIntraNodeKernel_bf16_nop2p_fp8_blockwise",
        )
        self.assertEqual(
            _infer_lockstep_kernel_filter(
                "/tmp/mori_ep_intranode_dispatch_gfx942_jit.co",
                kernel_name="mori_ep_dispatch_a2a",
                role="comm",
                dtype="fp8",
            ),
            "EpDispatchIntraNodeKernel_fp8_fnuz",
        )
        self.assertEqual(
            _infer_lockstep_kernel_filter(
                "/tmp/librccl_gfx942_fb.co",
                kernel_name="dense_dp_allgather",
                role="comm",
                comm_pattern="allgather",
            ),
            "AllGather",
        )
        self.assertEqual(
            _infer_lockstep_kernel_filter(
                "/tmp/librccl_gfx942_fb.co",
                kernel_name="dense_tp_reduce_scatter",
                role="comm",
                comm_pattern="reduce_scatter",
            ),
            "ReduceScatter",
        )

    def test_lockstep_skew_bucket_quantizes_small_jitter_to_avoid_redundant_reruns(self) -> None:
        from unittest.mock import patch
        from modules.kernel_isa.src.io_oracle_mixin import L2IoCoSimMixin

        class _StubOracle(L2IoCoSimMixin):
            def __init__(self) -> None:
                self._init_io_cosim(
                    lockstep_layer=True,
                    lockstep_scope="both",
                    lockstep_full_grid=False,
                )
                self.threads = 1
                self.bin_path = ""
                self.cal_file = ""
                self.no_cal = True

        o = _StubOracle()
        seen_skews: List[float] = []

        def _fake_sim(**kwargs):
            seen_skews.append(float(kwargs.get("skew_factor", 0.0)))
            return {
                "schema": "hsim.lockstep_layer.v1",
                "total_us": 100.0,
                "phase": kwargs.get("phase", "prefill"),
                "kernels": [],
                "cross_kernel_cache_hit_rate_pct": 10.0,
            }

        with patch("modules.kernel_isa.src.lockstep_layer.run_lockstep_layer_simulation", side_effect=_fake_sim):
            for sk in (1.16, 1.17, 1.19, 1.22, 1.25, 1.35):
                o.eval_lockstep_layer_closed_loop(
                    gpu_arch="mi300x", num_gpus=8, phase="prefill", batch_tokens=128, skew_factor=sk,
                )
            # Explicit user skew override triggers a distinct simulation bucket
            o.lockstep_skew_override = 1.75
            o.eval_lockstep_layer_closed_loop(
                gpu_arch="mi300x", num_gpus=8, phase="prefill", batch_tokens=128, skew_factor=1.75,
            )
        self.assertEqual(seen_skews, [1.45, 1.75])

    def test_cfg_barrier_uniformity_postdom_signal_anchor_and_flag_disjoint(self) -> None:
        from modules.kernel_isa.src.execution_binding import (
            audit_comm_htr_contract,
            find_barrier_spanning_prob_cbrs,
            find_causal_signal_anchor,
        )

        # 1. Early EXIT before first_wait: post-dominator proof MUST hoist signal anchor to index 0
        ops_early_exit = [
            {"op": "ALU"},                                        # 0
            {"op": "CBR", "mode": "prob", "target": "L_early"},   # 1
            {"op": "ST"},                                         # 2
            {"op": "LABEL", "name": "L_wait"},                    # 3
            {"op": "LD", "mods": ["sc0"]},                        # 4
            {"op": "CBR", "mode": "prob", "target": "L_wait"},    # 5 (wait op)
            {"op": "EXIT"},                                       # 6
            {"op": "LABEL", "name": "L_early"},                   # 7
            {"op": "EXIT"},                                       # 8
        ]
        # Index 2 is NOT post-dominated (CBR at 1 can jump to L_early -> EXIT at 8); must hoist <= 1!
        anc = find_causal_signal_anchor(ops_early_exit, wait_op_indices=[5])
        self.assertLessEqual(anc["anchor_idx"], 1)

        # 2. No wait ops + mid-function EXIT: MUST hoist before mid-function EXIT (never place at n-1!)
        ops_no_wait_mid_exit = [
            {"op": "ALU"},                                        # 0
            {"op": "CBR", "mode": "prob", "target": "L_tail"},    # 1
            {"op": "ST"},                                         # 2
            {"op": "EXIT"},                                       # 3
            {"op": "LABEL", "name": "L_tail"},                    # 4
            {"op": "ALU"},                                        # 5
            {"op": "EXIT"},                                       # 6
        ]
        anc2 = find_causal_signal_anchor(ops_no_wait_mid_exit, wait_op_indices=[])
        self.assertLessEqual(anc2["anchor_idx"], 1)

        # 3. Backward prob CBR spanning a BARRIER & diamond if/else early-exit bypassing BARRIER
        ops_cfg_bar = [
            {"op": "LABEL", "name": "L_top"},                     # 0
            {"op": "CBR", "mode": "prob", "target": "L_bypass"},  # 1 (diamond bypass of BARRIER at 2)
            {"op": "BARRIER"},                                    # 2
            {"op": "CBR", "mode": "prob", "target": "L_top"},     # 3 (backward prob CBR spanning BARRIER at 2)
            {"op": "LABEL", "name": "L_bypass"},                  # 4
            {"op": "EXIT"},                                       # 5
        ]
        span_cbrs = find_barrier_spanning_prob_cbrs(ops_cfg_bar)
        self.assertIn(1, span_cbrs)
        self.assertIn(3, span_cbrs)

        # 4. Causal flag address-space disjointness audit catches overlap & approves disjoint ranges
        htr_overlap = [
            "WG gpu=0 xcd=0",
            "  WAVE_FROM comm_lead off4=0x0 flag_off=0x0",
            "  ST 0xfc0000000 1 1 2 sc1 peer=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
            "  ATOMIC 0xfc0000000 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
            "  CBR spin wait=0xfc0000000 until=1 op=ge",
        ]
        bad_audit = audit_comm_htr_contract(htr_overlap, strict=False)
        self.assertFalse(bad_audit.ok)
        self.assertFalse(bad_audit.checks["causal_flag_disjoint"])

        htr_disjoint = [
            "WG gpu=0 xcd=0",
            "  WAVE_FROM comm_lead off4=0x1000 flag_off=0x1000",
            "  ST 0xfc0000000 1 1 2 sc1 peer=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
            "  ATOMIC 0xfc4200000 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
            "  CBR spin wait=0xfc4200000 until=1 op=ge",
        ]
        ok_audit = audit_comm_htr_contract(htr_disjoint, strict=False)
        self.assertTrue(ok_audit.checks["causal_flag_disjoint"])

    def test_decode_mtp_qseqlen2_tok256_not_misclassified_as_prefill_attn(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import _resolve_image_op_geometry

        op = {
            "name": "mla_core_attn",
            "op_type": "mla_attn",
            "params": {"heads_local": 128, "kv_lora": 512, "qk_rope": 64, "kv_bpe": 1.03125},
        }
        co_fake = "/tmp/mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co"
        c128, _, _, _ = _resolve_image_op_geometry(
            op, co_path=co_fake, batch_tokens=128, hidden_dim=7168, top_k=8,
            kv_len=16384, elem_b=2, waves_per_cta=4, full_grid=True,
            fallback_loop_iters=1, phase="decode",
        )
        c256, _, _, _ = _resolve_image_op_geometry(
            op, co_path=co_fake, batch_tokens=256, hidden_dim=7168, top_k=8,
            kv_len=16384, elem_b=2, waves_per_cta=4, full_grid=True,
            fallback_loop_iters=1, phase="decode",
        )
        c256_pre, _, _, _ = _resolve_image_op_geometry(
            op, co_path=co_fake, batch_tokens=256, hidden_dim=7168, top_k=8,
            kv_len=16384, elem_b=2, waves_per_cta=4, full_grid=True,
            fallback_loop_iters=1, phase="prefill",
        )
        # Decode MTP qseqlen2 packs 2 query tokens per sequence CTA: M=128 -> 64 seqs -> 512 CTAs,
        # M=256 -> 128 seqs -> 1024 CTAs (2x scaling), distinct from Prefill MHA (ceil(256/128)*128 = 256 CTAs).
        self.assertEqual(c128, 512)
        self.assertEqual(c256, 1024)
        self.assertEqual(c256_pre, 256)

    def test_comm_critical_dur_avoids_arrival_skew_double_counting_and_overscaling(self) -> None:
        from modules.kernel_isa.src.lockstep_layer import (
            _extract_full_step_profile_from_report,
            summarize_lockstep_engine_output,
        )

        # 2 ranks, 1000 MHz => 1000 cycles = 1 us
        # Rank 0 finishes FMoE at 300 us (enters combine early, waits 100 us for Rank 1, then transfers 125 us -> dur=225 us)
        # Rank 1 finishes FMoE at 400 us (enters combine late, waits 0 us, then transfers 125 us -> dur=125 us)
        # With comm_payload_scale=4.0:
        #   r_xfer = 125 us -> flr=25 + (125-25)*4 = 425 us (arrival wait 100 us MUST NOT be multiplied by 4x!)
        #   max_dur_us = 100 + 425 = 525 us (NOT 25 + 200*4 = 825 us!)
        #   critical_dur_us = 425 us (non-overlapping post-arrival collective time!)
        raw_json = {
            "effective_freq_ghz": 1.0,
            "num_gpus": 2,
            "total_cycles": 525000,
            "kernels": [
                {"name": "L3_fmoe", "role": "compute"},
                {"name": "L3_mori_combine", "role": "comm"},
            ],
            "records": [
                {"kernel_idx": 0, "gpu_id": 0, "start_us": 0.0, "end_us": 300.0, "dur_us": 300.0, "l2_hit": 100, "ic_hit": 0, "hbm": 10},
                {"kernel_idx": 0, "gpu_id": 1, "start_us": 0.0, "end_us": 400.0, "dur_us": 400.0, "l2_hit": 100, "ic_hit": 0, "hbm": 10},
                {"kernel_idx": 1, "gpu_id": 0, "start_us": 300.0, "end_us": 525.0, "dur_us": 225.0, "l2_hit": 10, "ic_hit": 0, "hbm": 10, "tx_bytes": 1000},
                {"kernel_idx": 1, "gpu_id": 1, "start_us": 400.0, "end_us": 525.0, "dur_us": 125.0, "l2_hit": 10, "ic_hit": 0, "hbm": 10, "tx_bytes": 1000},
            ],
        }
        lifted = [
            {"layer_idx": 3, "layer_kind": "moe", "op_type": "fmoe", "cta_scale": 1.0, "k_tile_scale": 1.0},
            {"layer_idx": 3, "layer_kind": "moe", "op_type": "mori_ep_combine", "comm_payload_scale": 4.0, "payload_bytes_per_rank": 4000},
        ]
        rep = summarize_lockstep_engine_output(
            raw_json, lifted, {}, gpu_arch="mi300x", phase="prefill", batch_tokens=8192,
        )
        k_comb = rep["kernels"][1]
        self.assertAlmostEqual(k_comb["arrival_skew_us"], 100.0, places=2)
        self.assertAlmostEqual(k_comb["max_dur_us"], 525.0, places=2)
        self.assertAlmostEqual(k_comb["critical_dur_us"], 425.0, places=2)

        prof = _extract_full_step_profile_from_report(rep)
        moe = prof["by_kind"]["moe"]
        # FMoE (400 us) + combine critical_dur_us (425 us) = 825 us (no +100 us double-count of rank-0 wait!)
        self.assertAlmostEqual(moe["ffn"], 400.0, places=2)
        self.assertAlmostEqual(moe["comm"], 425.0, places=2)
        self.assertAlmostEqual(moe["layer_total_us"], 825.0, places=2)

        # Verify CDNA3 occupancy formula in standard CTA reconstruction matches C++ compute_grid_occupancy():
        # vgprs=512, lds=0, waves_per_cta=2 => max_w_simd=1, vg_cap=(4*1)//2=2 WGs/CU => conc_ctas=608 on MI300X.
        # For sim_ctas=64 -> tgt_ctas=1216 (exactly 2 waves at 608 conc_ctas), wave_ratio=2.0 (NOT 4.0!).
        rep_occ = {
            "gpu_arch": "mi300x",
            "kv_len": 2048,
            "batch_tokens": 512,
            "kernels": [
                {
                    "name": "L3_q_b_proj",
                    "role": "compute",
                    "layer_idx": 3,
                    "layer_kind": "moe",
                    "op_type": "gemm",
                    "op_category": "proj",
                    "min_start_us": 0.0,
                    "max_end_us": 100.0,
                    "max_dur_us": 100.0,
                    "median_dur_us": 100.0,
                    "launch_overhead_us": 0.0,
                    "loop_body_frac": 0.8,
                    "cta_scale": 19.0,
                    "k_tile_scale": 1.0,
                    "sim_ctas_per_rank": 64,
                    "target_ctas_per_rank": 1216,
                    "vgprs": 512,
                    "lds_bytes": 0,
                    "waves_per_cta": 2,
                    "l2_hit": 1000,
                    "ic_hit": 0,
                    "hbm": 0,
                },
            ],
        }
        prof_occ = _extract_full_step_profile_from_report(rep_occ)
        # hbm_frac=0 => intra_wave_mult=1.0 => eff_d = 100.0 * wave_ratio(2.0) = 200.0 us!
        self.assertAlmostEqual(prof_occ["by_kind"]["moe"]["proj"], 200.0, places=2)

        # Verify fp8_quant ops classify as glue (not proj) and alt_shared overlap credit is attributed
        # proportionally per category rather than draining glue wait time out of routed FFN.
        from modules.kernel_isa.src.lockstep_layer import _classify_op_step_category
        self.assertEqual(_classify_op_step_category("glue", "L3_down_proj_fp8_quant", "compute"), "glue")
        self.assertEqual(_classify_op_step_category("glue", "L3_shared_expert_act_swiglu", "compute"), "glue")
        self.assertEqual(_classify_op_step_category("gemm", "L3_o_proj", "compute"), "proj")

        rep_ov = {
            "gpu_arch": "mi300x",
            "kv_len": 2048,
            "batch_tokens": 128,
            "kernels": [
                {"name": "L3_fmoe", "role": "compute", "stream": "main", "layer_idx": 3, "layer_kind": "moe", "op_type": "fmoe",
                 "min_start_us": 0.0, "max_end_us": 400.0, "max_dur_us": 400.0, "cta_scale": 1.0, "k_tile_scale": 1.0},
                {"name": "L3_shared_expert_down_proj", "role": "compute", "stream": "alt_shared", "layer_idx": 3, "layer_kind": "moe", "op_type": "gemm",
                 "min_start_us": 0.0, "max_end_us": 100.0, "max_dur_us": 100.0, "cta_scale": 1.0, "k_tile_scale": 1.0},
                {"name": "L3_down_proj_fp8_quant", "role": "compute", "stream": "alt_shared", "layer_idx": 3, "layer_kind": "moe", "op_type": "glue",
                 "min_start_us": 100.0, "max_end_us": 300.0, "max_dur_us": 200.0, "cta_scale": 1.0, "k_tile_scale": 1.0},
            ],
        }
        prof_ov = _extract_full_step_profile_from_report(rep_ov)["by_kind"]["moe"]
        # Both alt_shared ops (100 us ffn + 200 us glue = 300 us) are 100% hidden inside L3_fmoe (400 us makespan).
        # Routed ffn MUST stay 400 us (NOT 400 - 200 = 200 us!) and glue must be credited back to 0 us.
        self.assertAlmostEqual(prof_ov["ffn"], 400.0, places=2)
        self.assertAlmostEqual(prof_ov["glue"], 0.0, places=2)
        self.assertAlmostEqual(prof_ov["layer_total_us"], 400.0, places=2)


if __name__ == "__main__":
    unittest.main()
