import unittest

from modules.kernel_isa.src.comm_timeline import (
    build_stage4d_comm_timeline,
    build_stage4e_comm_timeline,
)
from modules.kernel_isa.src.io_modeling_studio import build_perfetto_trace
from modules.kernel_isa.src.lockstep_layer import (
    export_lockstep_perfetto,
    run_lockstep_layer_simulation,
)


class TestCommTimelineAndPerfetto(unittest.TestCase):
    def test_stage4d_comm_timeline_and_enriched_perfetto(self):
        study = {
            "engine": "microarch",
            "hardware": {"id": "mi300x", "arch": "gfx942", "clock_ghz": 1.8},
            "config": {
                "hardware_id": "mi300x",
                "kernel_path": "mori_ep_dispatch_a2a",
                "num_ranks": 8,
                "fidelity": "cycle",
            },
            "kernel_meta": {"path": "mori_ep_dispatch_a2a"},
            "result": {
                "cycles": 36000,
                "wall_us": 20.0,
                "remote": 4096,
                "l2_hit": 1200,
                "ic_hit": 400,
                "hbm": 600,
                "bundle_meta": {
                    "num_ranks_simulated": 8,
                    "active_ranks": list(range(8)),
                    "sim_scale": "full_8_rank",
                },
                "stalls": {
                    "vmcnt": 5200,
                    "event": 7100,
                    "fence": 1400,
                },
                "fabric_telemetry": {
                    "fence": {"insts": 16, "wb_lines": 128, "stall_cycles": 1400},
                    "events": {"waits": 8, "wakes": 8},
                    "qos": {"vc0_queue_cycles": 1800, "vc1_queue_cycles": 950},
                },
            },
        }
        tl = build_stage4d_comm_timeline(study, {"num_ranks": 8, "kernel_path": "mori_ep_dispatch_a2a"})
        self.assertEqual(tl["source"], "stage_4d_io")
        self.assertGreaterEqual(len(tl["operators"]), 1)
        op0 = tl["operators"][0]
        self.assertEqual(len(op0["ranks"]), 8)
        self.assertGreater(len(op0["flows"]), 0)
        self.assertGreater(max(op0["counters"]["fabric_bw_gbps"]), 0.0)

        trace = build_perfetto_trace(study)
        events = trace.get("traceEvents", [])
        x_events = [e for e in events if e.get("ph") == "X"]
        flow_starts = [e for e in events if e.get("ph") == "s"]
        flow_ends = [e for e in events if e.get("ph") == "f"]
        counters = [e for e in events if e.get("ph") == "C"]

        # Must decompose beyond a single monolithic bar per rank (8 ranks x >= 4 phases = >= 32 X events)
        self.assertGreaterEqual(len(x_events), 32)
        self.assertGreater(len(flow_starts), 0)
        self.assertEqual(len(flow_starts), len(flow_ends))
        self.assertGreater(len(counters), 0)

    def test_stage4e_comm_timeline_and_enriched_perfetto(self):
        import json
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_lockstep_layer_simulation(
                out_dir=tmpdir,
                layers_spec="3",
                num_gpus=4,
                gpu_arch="mi300x",
                batch_tokens=8,
                phase="decode",
                fidelity="fast",
                max_ctas_per_rank=2,
            )
            tl = report.get("comm_blocking_timeline") or build_stage4e_comm_timeline(report)
            self.assertEqual(tl["source"], "stage_4e_lockstep")
            self.assertGreaterEqual(len(tl["operators"]), 1)

            perfetto_path = os.path.join(tmpdir, "test_lockstep_perfetto.json")
            export_lockstep_perfetto(report, perfetto_path)
            with open(perfetto_path, "r", encoding="utf-8") as f:
                trace = json.load(f)

        events = trace.get("traceEvents", [])
        x_events = [e for e in events if e.get("ph") == "X"]
        flow_starts = [e for e in events if e.get("ph") == "s"]
        counters = [e for e in events if e.get("ph") == "C"]

        # Phased sub-events should exceed raw record count
        self.assertGreater(len(x_events), len(report.get("records", [])))
        self.assertGreater(len(flow_starts), 0)
        self.assertGreater(len(counters), 0)
        # Zero duration inflation: no event may exceed total_us + 0.05 us
        total_us = float(report.get("total_us", 0.0))
        if total_us > 0.0:
            max_end = max((float(e["ts"]) + float(e["dur"]) for e in x_events), default=0.0)
            self.assertLessEqual(max_end, total_us + 0.05)

    def test_stage4d_real_mori_ep_hw_timers(self):
        from modules.kernel_isa.src.io_modeling_studio import run_microarch_io_study

        raw_cfg = {
            "hardware_id": "cdna3_mi300x_xgmi",
            "kernel_path": "mori_ep_staged",
            "num_ranks": 8,
            "routing_dist": "hot_experts",
        }
        study = run_microarch_io_study(raw_cfg, sim_scale="full", max_ranks=8, fidelity="fast")
        res = study["result"]
        hw_tl = res.get("hw_timeline")
        self.assertIsInstance(hw_tl, dict)
        self.assertEqual(hw_tl.get("schema"), "hsim.hw_timeline.v1")
        self.assertAlmostEqual(float(hw_tl.get("freq_ghz", 0.0)), 2.1, places=2)
        self.assertGreater(int(hw_tl.get("stall_event_cycles", 0)), int(hw_tl.get("ev_waits", 0)))

        # Verify real OP_PHASE markers captured dispatch, moe_gemm, and combine phases
        seen_phases = {
            p.get("name")
            for pg in (hw_tl.get("per_gpu") or [])
            for p in (pg.get("phases") or [])
        }
        for required_phase in ("dispatch_io", "dispatch_wait", "moe_gemm", "combine_io"):
            self.assertIn(required_phase, seen_phases)

        # Verify zero-fitting Perfetto trace invariants
        trace = build_perfetto_trace(raw_cfg, engine="microarch", study=study, max_ranks=8)
        meta = trace.get("metadata") or {}
        self.assertEqual(meta.get("timer_source"), "cpp_hw_timers")
        self.assertAlmostEqual(float(meta.get("clock_ghz", 0.0)), 2.1, places=2)

        total_us = float(hw_tl["total_us"])
        events = trace.get("traceEvents") or []
        x_events = [e for e in events if e.get("ph") == "X"]
        self.assertTrue(len(x_events) >= 24)
        max_end = max(float(e["ts"]) + float(e["dur"]) for e in x_events)
        self.assertLessEqual(max_end, total_us + 0.01)

        # tid=4 must contain real VMEM stall events when stall_vmcnt > 0
        if any(int(pg.get("stall_vmcnt", 0)) > 0 for pg in hw_tl.get("per_gpu") or []):
            tid4_events = [e for e in x_events if e.get("tid") == 4]
            self.assertGreater(len(tid4_events), 0)

        # Every cross-GPU flow arrow must obey causality: ts_s <= ts_f <= total_us
        starts = {e["id"]: float(e["ts"]) for e in events if e.get("ph") == "s"}
        ends = {e["id"]: float(e["ts"]) for e in events if e.get("ph") == "f"}
        self.assertEqual(set(starts.keys()), set(ends.keys()))
        self.assertGreater(len(starts), 0)
        for fid, ts_s in starts.items():
            ts_f = ends[fid]
            self.assertLessEqual(ts_s, ts_f + 1e-4)
            self.assertLessEqual(ts_f, total_us + 0.01)

        # Per-GPU tx_bytes sum must match C++ topology tx_bytes (no 4.5x overcount)
        topo_tx = int(((res.get("fabric_telemetry") or {}).get("topology") or {}).get("tx_bytes", 0))
        sum_tx = sum(int(pg.get("tx_bytes", 0)) for pg in hw_tl.get("per_gpu") or [])
        if topo_tx > 0:
            self.assertAlmostEqual(sum_tx, topo_tx, delta=max(128, int(topo_tx * 0.01)))


if __name__ == "__main__":
    unittest.main()
