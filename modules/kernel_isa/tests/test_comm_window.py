"""
Unit & integration tests for Hybrid Comm-Window Lockstep v3:
- Uploaded ROCm image catalog auto-resolution & MORI EP / All-Reduce tuning
- Warp Specialization 4-role wave planning & per-phase telemetry
- Per-XCD representative CTA compute reduction + full-CTA IO payload conservation
- XCD -> IOD affinity mapping, cross-IOD hops & egress port queueing
- Representative-layer arrival-offset response surface (monotonicity, permutation invariance, causality)
- Option A L2/MALL-only feedback (no skew double counting)
- MoE per-rank routed token conservation (EPLB & non-EPLB)
"""
from __future__ import annotations

import os
import tempfile
import unittest

from modules.kernel_isa.src.comm_window import (
    CommWindowAnchor,
    CommWindowResponseSurface,
    lift_comm_window_trace,
    plan_warp_specialization,
    resolve_active_image_catalog_dir,
    resolve_comm_window_spec,
    run_comm_window_lockstep,
)
from modules.kernel_isa.src.lockstep_layer import apply_lockstep_closed_loop_to_step
from modules.serving.src.moe_routing import compute_moe_routing_stats


UPLOADED_CATALOG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "runs",
    "image_catalogs",
    "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
)


class TestCommWindowV3(unittest.TestCase):
    def test_catalog_resolution_and_tuning_provenance(self) -> None:
        cat = resolve_active_image_catalog_dir(
            UPLOADED_CATALOG if os.path.isdir(UPLOADED_CATALOG) else ""
        )
        spec_disp = resolve_comm_window_spec(
            op_kind="comm_ep_dispatch",
            gpu_arch="mi300x",
            num_gpus=8,
            batch_tokens=64,
            hidden_dim=7168,
            dtype="fp8",
            payload_bytes_per_rank=2 * 1024 * 1024,
            image_catalog_dir=cat,
        )
        spec_comb = resolve_comm_window_spec(
            op_kind="comm_ep_combine",
            gpu_arch="mi300x",
            num_gpus=8,
            batch_tokens=64,
            hidden_dim=7168,
            dtype="bf16",
            payload_bytes_per_rank=4 * 1024 * 1024,
            image_catalog_dir=cat,
        )
        spec_ar = resolve_comm_window_spec(
            op_kind="comm_tp_allreduce",
            gpu_arch="mi300x",
            num_gpus=8,
            batch_tokens=64,
            hidden_dim=7168,
            dtype="bf16",
            payload_bytes_per_rank=1024 * 1024,
            image_catalog_dir=cat,
        )

        self.assertTrue(os.path.isfile(spec_disp["co_path"]))
        self.assertTrue(os.path.isfile(spec_comb["co_path"]))
        self.assertTrue(os.path.isfile(spec_ar["co_path"]))
        self.assertEqual(spec_disp["comm_pattern"], "alltoall_dispatch")
        self.assertEqual(spec_comb["comm_pattern"], "alltoall_combine")
        self.assertEqual(spec_ar["comm_pattern"], "allreduce_2stage")
        if os.path.isdir(UPLOADED_CATALOG):
            self.assertEqual(spec_disp["co_source_kind"], "uploaded_image_catalog")
            self.assertEqual(spec_disp["launch_source"], "image_mori_tuning_json")
            self.assertEqual(spec_comb["launch_source"], "image_mori_tuning_json")
            self.assertGreater(spec_disp["measured_latency_us"], 0.0)
            self.assertGreater(spec_disp["ctas"], 8)

    def test_l4_backend_and_bound_co_drive_comm_window_selection(self) -> None:
        cat = resolve_active_image_catalog_dir(
            gfx_arch="gfx942",
            explicit_dir=UPLOADED_CATALOG if os.path.isdir(UPLOADED_CATALOG) else "",
        )
        if not cat:
            self.skipTest("uploaded image catalog not present")
        common = dict(
            gpu_arch="mi300x", num_gpus=8, batch_tokens=32, hidden_dim=7168,
            dtype="bf16", payload_bytes_per_rank=65536, image_catalog_dir=cat,
        )
        disp_fly = resolve_comm_window_spec(op_kind="comm_ep_dispatch", backend="flydsl", **common)
        comb_fly = resolve_comm_window_spec(op_kind="comm_ep_combine", backend="flydsl", **common)
        self.assertIn("flydsl_ep_intranode_dispatch", disp_fly["co_basename"])
        self.assertIn("flydsl_ep_intranode_combine", comb_fly["co_basename"])
        # MORI tuning geometry must NOT be applied to a FlyDSL kernel.
        self.assertEqual(disp_fly["launch_source"], "heuristic_payload_fallback")
        self.assertEqual(disp_fly["backend_requested"], "flydsl")

        disp_mori = resolve_comm_window_spec(op_kind="comm_ep_dispatch", backend="mori", **common)
        self.assertIn("mori_ep_intranode_dispatch", disp_mori["co_basename"])
        self.assertEqual(disp_mori["launch_source"], "image_mori_tuning_json")

        # L4 execution_graph bound_co wins over image probing.
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        bound_abs = os.path.join(repo_root, "modules", "kernel_isa", "assets", "real_aiter_co", "all_reduce.co")
        if os.path.isfile(bound_abs):
            ar = resolve_comm_window_spec(
                op_kind="comm_tp_allreduce", **common,
                comm_hints={"bound_co": bound_abs, "co_role": "allreduce"},
            )
            self.assertEqual(ar["co_basename"], "all_reduce.co")
            self.assertEqual(ar["co_source_kind"], "l4_bound_co")

    def test_warp_specialization_role_allocation(self) -> None:
        sample_ops_disp = [
            {"op": "ST"}, {"op": "ST"}, {"op": "ATOMIC"}, {"op": "LD"},
        ]
        plan_disp = plan_warp_specialization(
            waves_per_cta=6,
            comm_pattern="alltoall_dispatch",
            real_ops=sample_ops_disp,
            kernel_type="IntraNode",
        )
        rc = plan_disp["role_counts"]
        self.assertGreaterEqual(rc["warp_sender"], 1)
        self.assertGreaterEqual(rc["warp_signal"], 1)
        self.assertGreaterEqual(rc["warp_receiver"], 1)
        self.assertEqual(sum(rc.values()), plan_disp["sim_waves_per_cta"])

        sample_ops_comb = [
            {"op": "ST"}, {"op": "ATOMIC"}, {"op": "LD"}, {"op": "ALU"}, {"op": "ALU"},
        ]
        plan_comb = plan_warp_specialization(
            waves_per_cta=8,
            comm_pattern="alltoall_combine",
            real_ops=sample_ops_comb,
            kernel_type="IntraNode",
        )
        rc2 = plan_comb["role_counts"]
        self.assertGreaterEqual(rc2["warp_sender"], 1)
        self.assertGreaterEqual(rc2["warp_signal"], 1)
        self.assertGreaterEqual(rc2["warp_receiver"], 1)
        self.assertGreaterEqual(rc2["warp_reducer"], 1)
        self.assertEqual(sum(rc2.values()), plan_comb["sim_waves_per_cta"])

    def test_per_xcd_cta_reduction_payload_conservation_and_xcd_iod_queueing(self) -> None:
        cat = UPLOADED_CATALOG if os.path.isdir(UPLOADED_CATALOG) else ""
        payload_b = 512 * 1024
        spec = resolve_comm_window_spec(
            op_kind="comm_ep_dispatch",
            gpu_arch="mi300x",
            num_gpus=4,
            batch_tokens=64,
            hidden_dim=7168,
            dtype="fp8",
            payload_bytes_per_rank=payload_b,
            image_catalog_dir=cat,
        )
        with tempfile.TemporaryDirectory(prefix="hsim_test_cw_") as td:
            htr_path = os.path.join(td, "disp.htr")
            lifted = lift_comm_window_trace(
                spec=spec,
                out_htr_path=htr_path,
                num_gpus=4,
                payload_bytes_per_rank=payload_b,
                rep_cta_per_xcd=True,
            )
            self.assertTrue(lifted["rep_cta_reduction_active"])
            self.assertEqual(lifted["sim_ctas_per_rank"], spec["xcds_per_gpu"])
            self.assertGreater(lifted["cta_reduction_factor"], 1.0)

            rep = run_comm_window_lockstep(
                spec=spec,
                num_gpus=4,
                gpus_per_node=4,
                payload_bytes_per_rank=payload_b,
                arrival_offsets_us=[0.0, 1.5, 3.0, 6.0],
                fidelity="cycle",
                threads=2,
                rep_cta_per_xcd=True,
                out_dir=os.path.join(td, "run"),
                trace_path_override=htr_path,
                lifted_meta_override=lifted,
            )

        self.assertEqual(rep["num_gpus"], 4)
        self.assertGreater(rep["max_end_rel_us"], 6.0)
        # XCD -> IOD counters & egress port queueing populated
        xcd_io = rep["xcd_io"]
        self.assertTrue(xcd_io["enabled"])
        self.assertGreater(xcd_io["total_reqs"], 0)
        self.assertGreater(xcd_io["local_iod_reqs"], 0)
        self.assertGreater(xcd_io["cross_iod_reqs"], 0)
        self.assertEqual(len(xcd_io["by_iod"]), int(spec["n_iods"]))
        self.assertEqual(len(xcd_io["by_xcd"]), int(spec["xcds_per_gpu"]))
        self.assertGreater(xcd_io["avg_iod_queue_us_per_req"], 0.0)
        # Payload conservation: 4 GPUs * (3/4 remote peers) * 512KB ~= 1.5MB
        self.assertGreaterEqual(xcd_io["total_tx_bytes"], int(payload_b * 4 * 0.70))
        # Warp specialization phases recorded
        phase_roles = {p["role"] for p in rep["warp_phases"]}
        self.assertIn("warp_sender", phase_roles)
        self.assertIn("warp_signal", phase_roles)
        self.assertIn("warp_receiver", phase_roles)

    def test_response_surface_monotonicity_permutation_and_causality(self) -> None:
        a0 = CommWindowAnchor(
            label="zero",
            skew_us=0.0,
            sorted_offsets_us=[0.0, 0.0, 0.0, 0.0],
            sorted_ends_us=[40.0, 40.5, 41.0, 41.5],
            finish_tail_us=0.5,
        )
        a1 = CommWindowAnchor(
            label="typical",
            skew_us=6.0,
            sorted_offsets_us=[0.0, 2.0, 4.0, 6.0],
            sorted_ends_us=[44.0, 44.5, 45.2, 46.0],
            finish_tail_us=0.8,
        )
        a2 = CommWindowAnchor(
            label="straggler",
            skew_us=15.0,
            sorted_offsets_us=[0.0, 0.0, 0.0, 15.0],
            sorted_ends_us=[52.0, 52.5, 53.0, 54.0],
            finish_tail_us=1.0,
        )
        surf = CommWindowResponseSurface(
            spec={"op_kind": "comm_ep_dispatch", "op_q": "mori_ep_dispatch_a2a"},
            num_gpus=4,
            anchors=[a0, a1, a2],
            payload_bytes_per_rank=1024 * 1024,
            fitted_layer_count=58,
        )

        # 1. Rank-permutation invariance
        e_orig = surf.evaluate([10.0, 14.0, 11.0, 16.0])
        e_perm = surf.evaluate([16.0, 10.0, 14.0, 11.0])
        self.assertAlmostEqual(max(e_orig["end_us_by_gpu"]), max(e_perm["end_us_by_gpu"]), places=4)
        self.assertAlmostEqual(e_orig["end_us_by_gpu"][0], e_perm["end_us_by_gpu"][1], places=4)
        self.assertAlmostEqual(e_orig["end_us_by_gpu"][3], e_perm["end_us_by_gpu"][0], places=4)

        # 2. Monotonicity w.r.t. arrival skew & causality
        e_low = surf.evaluate([100.0, 100.0, 100.0, 100.0])
        e_mid = surf.evaluate([100.0, 102.0, 104.0, 106.0])
        e_hi = surf.evaluate([100.0, 100.0, 100.0, 130.0])
        self.assertLess(max(e_low["end_us_by_gpu"]), max(e_mid["end_us_by_gpu"]))
        self.assertLess(max(e_mid["end_us_by_gpu"]), max(e_hi["end_us_by_gpu"]))
        for arr, end in zip([100.0, 100.0, 100.0, 130.0], e_hi["end_us_by_gpu"]):
            self.assertGreaterEqual(end, arr)
        self.assertGreaterEqual(max(e_hi["end_us_by_gpu"]), 130.0)

    def test_option_a_l2_only_feedback_prevents_skew_double_counting(self) -> None:
        d_layer = {"proj": 100.0, "attn": 120.0, "ffn": 180.0, "glue": 40.0, "comm": 0.0, "l2_warm_saved_us": 4.0}
        m_layer = {"proj": 100.0, "attn": 120.0, "ffn": 240.0, "glue": 50.0, "comm": 95.0, "l2_warm_saved_us": 5.0}
        feedback = {
            "valid": True,
            "cross_kernel_cache_hit_rate_pct": 92.0,
            "by_kind": {
                "dense": {
                    "simulated_layers": 1,
                    "mean_l2_mall_hit_rate_pct": 90.0,
                    "mean_comm_arrival_skew_us": 0.0,
                    "mean_comm_finish_tail_us": 0.0,
                },
                "moe": {
                    "simulated_layers": 1,
                    "mean_l2_mall_hit_rate_pct": 93.0,
                    "mean_comm_arrival_skew_us": 18.0,
                    "mean_comm_finish_tail_us": 4.0,
                },
            },
        }
        adj_std = apply_lockstep_closed_loop_to_step(
            d_layer=d_layer,
            m_layer=m_layer,
            n_d=3,
            n_m=58,
            feedback=feedback,
            comm_window_active=False,
        )
        adj_cw = apply_lockstep_closed_loop_to_step(
            d_layer=d_layer,
            m_layer=m_layer,
            n_d=3,
            n_m=58,
            feedback=feedback,
            comm_window_active=True,
        )
        self.assertTrue(adj_std["applied"])
        self.assertTrue(adj_cw["applied"])
        self.assertGreater(adj_std["lockstep_skew_added_us"], 0.0)
        self.assertEqual(adj_cw["lockstep_skew_added_us"], 0.0)
        self.assertAlmostEqual(adj_cw["tot_comm"], 58 * 95.0, places=4)
        self.assertGreater(adj_cw["lockstep_l2_saved_us"], 0.0)

    def test_moe_routing_per_rank_token_conservation(self) -> None:
        for eplb in (False, True):
            st = compute_moe_routing_stats(
                num_tokens=64,
                n_routed=256,
                topk=8,
                ep_size=8,
                eplb_enabled=eplb,
                eplb_redundant_experts=32 if eplb else 0,
            )
            routed = st["per_rank_routed_tokens"]
            ratios = st["per_rank_load_ratios"]
            self.assertEqual(len(routed), 8)
            self.assertEqual(len(ratios), 8)
            self.assertAlmostEqual(sum(routed), 64.0 * 8.0, delta=0.5)
            self.assertAlmostEqual(max(ratios), 1.0, places=4)
            self.assertGreater(min(ratios), 0.05)
            self.assertAlmostEqual(
                max(routed) / (sum(routed) / 8.0), st["straggler_skew"], places=3
            )

    def test_one_way_remote_signal_arrives_before_sender_rtt(self) -> None:
        """Remote flag signal must fire at one-way destination commit cycle (d.arrive_t < sender RTT d.t)."""
        import json
        import subprocess
        from modules.kernel_isa.src.comm_window import resolve_heterosim_binary
        from modules.kernel_isa.src.gpu_registry import GPU_SHIFT

        hbin = resolve_heterosim_binary()
        flag_off = 0x0FC0800000
        flag_va_g1 = (1 << GPU_SHIFT) | flag_off
        sym_off = 0x0800000000
        htr = (
            f"WG gpu=0 xcd=0 vgprs=32 lds=0 granularity=fine\n"
            f"  WAVE\n"
            f"    ST 0x{sym_off:x} 4 sc1 peer=1 vc=bulk\n"
            f"    FENCE scope=system sem=rel\n"
            f"    WAITCNT 0 -1\n"
            f"    ATOMIC 0x{flag_off:x} 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1 vc=lat\n"
            f"    WAITCNT 0 -1\n"
            f"    EXIT\n"
            f"  ENDWAVE\n"
            f"ENDWG\n"
            f"WG gpu=1 xcd=0 vgprs=32 lds=0 granularity=fine\n"
            f"  WAVE\n"
            f"    LABEL spin_rx\n"
            f"    CBR spin_rx wait=0x{flag_va_g1:x} until=1 op=ge\n"
            f"    FENCE scope=system sem=acq\n"
            f"    ST 0x{flag_off:x} 1 sc1 peer=1 signal=0 vc=lat\n"
            f"    LD 0x{sym_off:x} 4 sc0 peer=1\n"
            f"    WAITCNT 0 -1\n"
            f"    EXIT\n"
            f"  ENDWAVE\n"
            f"ENDWG\n"
        )
        with tempfile.TemporaryDirectory(prefix="hsim_test_1way_") as td:
            htr_path = os.path.join(td, "oneway.htr")
            manifest_path = os.path.join(td, "manifest.json")
            out_json = os.path.join(td, "out.json")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(htr)
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({
                    "schema": "hsim.lockstep_manifest.v1",
                    "mode": "comm_window",
                    "gpus": 2,
                    "kernels": [{
                        "name": "oneway_sig",
                        "role": "comm",
                        "trace": htr_path,
                        "arrival_offset_cyc_by_gpu": [0, 0],
                        "start_delay_cyc": 0,
                        "launch_cyc": 0,
                        "flush_l1": True,
                        "flush_l2": False,
                    }],
                }, f)
            proc = subprocess.run(
                [
                    hbin, "--arch", "mi300x-hf", "--gpus", "2", "--xcds", "1", "--cus", "2",
                    "--fidelity", "cycle", "--lockstep-manifest", manifest_path,
                    "--lockstep-out", out_json,
                ],
                capture_output=True, text=True, check=True, timeout=60,
            )
            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        wf = data.get("wake_flows") or []
        self.assertGreaterEqual(len(wf), 1)
        recs = {int(r["gpu_id"]): r for r in (data.get("records") or [])}
        g0_end = int(recs[0]["end_cycle"])
        sig_cyc = int(wf[0]["signal_cycle"])
        wake_cyc = int(wf[0]["wake_cycle"])
        # One-way signal fires at destination commit, strictly before sender's full RTT WAITCNT finishes
        self.assertEqual(int(wf[0]["src_gpu"]), 0)
        self.assertEqual(int(wf[0]["dst_gpu"]), 1)
        self.assertGreater(sig_cyc, 0)
        self.assertLess(sig_cyc, g0_end)
        self.assertGreaterEqual(wake_cyc, sig_cyc)
        # Receiver's aligned local read of sender's pushed lines hits destination MALL (ic_hit > 0)
        self.assertGreater(int(recs[1].get("ic_hit", 0)), 0)

    def test_decoupled_data_ctrl_alignment_early_exit_and_event_default(self) -> None:
        """Verify aligned (src,dst) slots, rel/acq fences, flag clear, zero-token early-exit, and event default."""
        from modules.kernel_isa.src.comm_window import _xgmi_port_iod

        # 1. Unified peer->IOD distribution matches hsim_model.h xgmi_port_iod_n
        mi300x_counts = [0, 0, 0, 0]
        for peer in range(1, 8):
            mi300x_counts[_xgmi_port_iod(0, peer, 4)] += 1
        self.assertEqual(mi300x_counts, [2, 2, 2, 1])

        mi350x_counts = [0, 0]
        for peer in range(1, 8):
            mi350x_counts[_xgmi_port_iod(0, peer, 2)] += 1
        self.assertEqual(mi350x_counts, [4, 3])

        # 2. Lifted comm trace with sparse routing (0 -> 2 has 0 tokens) & default event-driven wait
        spec = resolve_comm_window_spec(
            op_kind="comm_ep_dispatch",
            gpu_arch="mi300x",
            num_gpus=4,
            batch_tokens=32,
            hidden_dim=7168,
            dtype="fp8",
            payload_bytes_per_rank=128 * 1024,
        )
        sparse_mat = [
            [0.0, 10.0, 0.0, 10.0],
            [10.0, 0.0, 10.0, 10.0],
            [10.0, 10.0, 0.0, 10.0],
            [10.0, 10.0, 10.0, 0.0],
        ]
        with tempfile.TemporaryDirectory(prefix="hsim_test_align_") as td:
            htr_ev = os.path.join(td, "ev.htr")
            lifted_ev = lift_comm_window_trace(
                spec=spec,
                out_htr_path=htr_ev,
                num_gpus=4,
                payload_bytes_per_rank=128 * 1024,
                peer_traffic_matrix=sparse_mat,
                rep_cta_per_xcd=True,
            )
            with open(htr_ev, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertEqual(lifted_ev["wait_mode"], "event")
            self.assertEqual(lifted_ev["frontend"], "unified_co_backbone_v1")
            self.assertEqual(lifted_ev["binding_check"]["schema"], "hsim.binding_check.v2")
            self.assertIsNotNone(lifted_ev["binding_check"]["comm_ir"])
            self.assertTrue(lifted_ev["per_sender_pipelining"])
            self.assertTrue(lifted_ev["aligned_sym_slots"])
            self.assertTrue(lifted_ev["full_duplex_concurrent_rx_tx"])
            # Event-driven default has NO poll= on CBR wait=
            self.assertNotIn(" poll=", txt)
            # Release fence + WAITCNT + acquire fence + flag clear (signal=0)
            self.assertIn("FENCE scope=system sem=rel\nWAITCNT 0 -1", txt)
            self.assertIn("FENCE scope=system sem=acq", txt)
            self.assertIn("signal=0 vc=lat", txt)
            # Receiver runs concurrently without WG BARRIER
            self.assertNotIn("\nBARRIER\n", txt)
            # Rank 0 template skips data-plane ST to peer=2 (0 tokens), still sends control-plane flag
            r0_sender = txt.split("TEMPLATE cw_r0_iod0_sender\n")[1].split("ENDTEMPLATE")[0]
            self.assertNotIn("peer=2 vc=bulk", r0_sender)
            # Rank 2 receiver skips local LD for peer=0 (0 tokens) after clearing its flag
            r2_recv = txt.split("TEMPLATE cw_r2_iod0_receiver\n")[1].split("ENDTEMPLATE")[0]
            self.assertIn("LABEL spin_r_0_2_0_0", r2_recv)
            blk_from_0 = r2_recv.split("LABEL spin_r_0_2_0_0\n")[1].split("LABEL ")[0]
            self.assertIn("signal=0 vc=lat", blk_from_0)
            self.assertNotIn("LD 0x", blk_from_0)

            # Optional poll_cyc > 0 still works when explicitly requested
            htr_poll = os.path.join(td, "poll.htr")
            lifted_poll = lift_comm_window_trace(
                spec=spec,
                out_htr_path=htr_poll,
                num_gpus=4,
                payload_bytes_per_rank=128 * 1024,
                poll_cyc=64,
            )
            with open(htr_poll, "r", encoding="utf-8") as f:
                txt_poll = f.read()
            self.assertEqual(lifted_poll["wait_mode"], "poll")
            self.assertIn(" poll=64", txt_poll)

    def test_concurrent_multi_cu_io_scale_saturates_fabric_and_iod(self) -> None:
        """Higher concurrent CU multiplicity (io_scale=8.0 vs 1.0) must increase cycles, tx_bytes & IOD queueing."""
        import json
        import subprocess
        from modules.kernel_isa.src.comm_window import resolve_heterosim_binary
        from modules.kernel_isa.src.gpu_registry import GPU_SHIFT
        from modules.kernel_isa.src.lockstep_layer import write_lockstep_fabric_routes

        hbin = resolve_heterosim_binary()

        def _run_scale(io_scale: float, td: str) -> dict:
            routes_path = os.path.join(td, f"routes_{io_scale}.json")
            write_lockstep_fabric_routes(routes_path, gpu_arch="mi300x", num_gpus=4, gpus_per_node=4)
            htr_path = os.path.join(td, f"scale_{io_scale}.htr")
            lines = []
            for r in range(4):
                peers = [p for p in range(4) if p != r]
                for x in range(4):
                    lines.append(f"WG gpu={r} xcd={x} vgprs=32 lds=0 granularity=fine io_scale={io_scale:.1f}")
                    # Wave 0: sender
                    lines.append("  WAVE")
                    for p in peers:
                        off = 0x0800000000 + (x * 4 + r) * 64 * 128
                        lines.append(f"    ST 0x{off:x} 16 sc1 peer={p} vc=bulk")
                    lines.append("    FENCE scope=system sem=rel")
                    lines.append("    WAITCNT 0 -1")
                    for p in peers:
                        fo = 0x0FC0800000 + (p * 32 + r * 4 + x) * 128
                        lines.append(f"    ATOMIC 0x{fo:x} 1 sc1 op=add dtype=i32 scope=system peer={p} signal=1 vc=lat")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                    # Wave 1: concurrent receiver
                    lines.append("  WAVE")
                    for p in peers:
                        fo = 0x0FC0800000 + (r * 32 + p * 4 + x) * 128
                        fva = (r << GPU_SHIFT) | fo
                        lines.append(f"    LABEL s_{r}_{x}_{p}")
                        lines.append(f"    CBR s_{r}_{x}_{p} wait=0x{fva:x} until=1 op=ge")
                        lines.append("    FENCE scope=system sem=acq")
                        lines.append(f"    ST 0x{fo:x} 1 sc1 peer={r} signal=0 vc=lat")
                        off = 0x0800000000 + (x * 4 + p) * 64 * 128
                        lines.append(f"    LD 0x{off:x} 16 sc0 peer={r}")
                    lines.append("    WAITCNT 0 -1")
                    lines.append("    EXIT")
                    lines.append("  ENDWAVE")
                    lines.append("ENDWG")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            manifest_path = os.path.join(td, f"manifest_{io_scale}.json")
            out_json = os.path.join(td, f"out_{io_scale}.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({
                    "schema": "hsim.lockstep_manifest.v1",
                    "mode": "comm_window",
                    "gpus": 4,
                    "kernels": [{
                        "name": f"scale_{io_scale}",
                        "role": "comm",
                        "trace": htr_path,
                        "arrival_offset_cyc_by_gpu": [0, 0, 0, 0],
                        "start_delay_cyc": 0,
                        "launch_cyc": 0,
                        "flush_l1": True,
                        "flush_l2": False,
                    }],
                }, f)
            subprocess.run(
                [
                    hbin, "--arch", "mi300x-hf", "--gpus", "4", "--xcds", "4", "--cus", "4",
                    "--fidelity", "cycle", "--fabric-topology", routes_path,
                    "--nuna-iods", "4", "--nuna-port-hash", "2", "--nuna-iod-queue", "1",
                    "--lockstep-manifest", manifest_path, "--lockstep-out", out_json,
                ],
                capture_output=True, text=True, check=True, timeout=60,
            )
            with open(out_json, "r", encoding="utf-8") as f:
                return json.load(f)

        with tempfile.TemporaryDirectory(prefix="hsim_test_multicu_") as td:
            d1 = _run_scale(1.0, td)
            d8 = _run_scale(8.0, td)

        # All 4 GPUs * 4 XCDs = 16 WGs complete cleanly with causal wakes (subsequent pipelined peers arrive while reading earlier peers)
        self.assertGreaterEqual(len(d1.get("wake_flows") or []), 1)
        self.assertGreaterEqual(len(d8.get("wake_flows") or []), 1)
        self.assertTrue(all(int(r.get("ctas_completed", 0)) == 4 for r in d1["records"]))
        self.assertTrue(all(int(r.get("ctas_completed", 0)) == 4 for r in d8["records"]))
        c1 = max(int(r["end_cycle"]) for r in d1["records"])
        c8 = max(int(r["end_cycle"]) for r in d8["records"])
        tx1 = sum(int(r.get("tx_bytes", 0)) for r in d1.get("xcd_io_stats", []))
        tx8 = sum(int(r.get("tx_bytes", 0)) for r in d8.get("xcd_io_stats", []))
        iq1 = sum(float(r.get("iod_queue_us", 0.0)) for r in d1.get("xcd_io_stats", []))
        iq8 = sum(float(r.get("iod_queue_us", 0.0)) for r in d8.get("xcd_io_stats", []))
        self.assertGreater(c8, c1)
        self.assertGreater(tx8, tx1 * 4)
        self.assertGreater(iq8, iq1)


if __name__ == "__main__":
    unittest.main()
