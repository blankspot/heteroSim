"""Round 4 P1 tests: L4 overlap DAG (no 0.65), AST grid eval, occupancy, buckets & multi-stream HTR."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest

from modules.kernel_isa.src.execution_binding import (
    GEOMETRY_PRECEDENCE,
    eval_grid_expr_ast,
    geometry_precedence,
)
from modules.kernel_isa.src.hsaco_meta import summarize_hsaco_meta, theoretical_waves_per_cu
from modules.kernel_isa.src.lockstep_layer import (
    _default_heterosim_bin,
    build_multistream_htr_program,
    format_claim_ticket_line,
    format_claim_tile_line,
    format_htr_header,
    format_phase_line,
)
from modules.serving.src.step_oracle import (
    HeteroSimStepOracle,
    _compute_stream_graph_overlap_us,
)


def _make_dummy_cache():
    class _DummyCache:
        def __init__(self):
            self.last_io_meta = None

        def run_xgmi_comm(self, multi_arch, nbytes, mode="allreduce", num_gpus=8, **kwargs):
            return float(nbytes) / 1e6 + 5.0

        def run_glue_stream(self, arch, total_bytes, valu_per_line=4, cus=304, tag="glue", **kwargs):
            return 1.0

    return _DummyCache()


def _make_oracle(exec_graph=None, profile=None, cache=None):
    gpu = {
        "name": "MI300X",
        "single_arch": "mi300x",
        "multi_arch": "mi300x-8g",
        "gfx_arch": "gfx942",
        "num_gpus": 8,
        "cus": 304,
        "l2_mb_per_xcd": 4.0,
        "xcds": 8,
        "mall_mb": 256.0,
    }
    model = {
        "H": 7168,
        "n_routed": 256,
        "topk": 8,
        "num_layers": 1,
        "dense_layers": 0,
        "moe_layers": 1,
        "vocab": 129280,
    }
    prof = dict(profile or {})
    return HeteroSimStepOracle(
        cache=cache or _make_dummy_cache(),
        model=model,
        gpu=gpu,
        profile=prof,
        parallel="ep8",
        exec_graph=exec_graph,
        l2_warm_residency=False,
        multi_stream_overlap=True,
    )


def _make_inline_body(addr_base: str, repeats: int = 8) -> str:
    return (
        "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
        "WAVE\n"
        f"  LOOP {repeats} 256\n"
        f"    LD {addr_base} 4 nt\n"
        "    ALU 1 0 0\n"
        "  ENDLOOP\n"
        "  WAITCNT 0 -1\n"
        "  EXIT\n"
        "ENDWAVE\n"
        "ENDWG"
    )


class TestGeometryOccupancyAndBuckets(unittest.TestCase):
    def test_step_oracle_overlap_dag_vs_065_fallback(self) -> None:
        seg_concurrent = {
            "schema": "hsim.stream_event_graph.v1",
            "streams": [
                {"name": "main", "priority": 0},
                {"name": "comm", "priority": -1},
                {"name": "alt_shared", "priority": 0},
            ],
            "nodes": [
                {
                    "kernel_id": "router_topk",
                    "stream": "main",
                    "role": "compute",
                    "wait_events": [],
                    "record_events": ["ev_route_done", "ev_shared_start"],
                },
                {
                    "kernel_id": "shared_expert_mlp",
                    "stream": "alt_shared",
                    "role": "compute",
                    "wait_events": ["ev_shared_start"],
                    "record_events": ["ev_shared_done"],
                },
                {
                    "kernel_id": "moe_dispatch",
                    "stream": "comm",
                    "role": "comm",
                    "wait_events": ["ev_route_done"],
                    "record_events": ["ev_disp_done"],
                },
                {
                    "kernel_id": "moe_fmoe_s1_s2",
                    "stream": "main",
                    "role": "compute",
                    "wait_events": ["ev_disp_done"],
                    "record_events": [],
                },
                {
                    "kernel_id": "residual_add_norm",
                    "stream": "main",
                    "role": "compute",
                    "wait_events": ["ev_shared_done"],
                    "record_events": [],
                },
            ],
            "overlap_summary": {"shared_expert_alt_stream": True},
        }
        # Shared=20 us on alt_shared runs fully in parallel with routed=50 us on main.
        # DAG serial sum = 70 us, critical path = 50 us => exact savings = 20.0 us (NOT 13.0 = 20 * 0.65).
        self.assertAlmostEqual(_compute_stream_graph_overlap_us(seg_concurrent, 20.0, 50.0, comm_us=0.0), 20.0, places=5)

        oracle_dag = _make_oracle(exec_graph={"stream_event_graph": seg_concurrent})
        _, ffn_out, _, ms_saved = oracle_dag._apply_layer_micro_overlap(16, 7168, 0.0, 70.0, 20.0, 50.0)
        self.assertAlmostEqual(ms_saved, 20.0, places=5)
        self.assertAlmostEqual(ffn_out, 50.0, places=5)
        self.assertFalse(oracle_dag._used_tbo_065_fallback)
        self.assertFalse(
            any(d.get("code") == "l4.tbo_heuristic_overlap_065" for d in oracle_dag.get_execution_disclosures())
        )

        # When stream_event_graph includes comm_us=10 us concurrent with alt_shared, savings expand cleanly.
        self.assertAlmostEqual(_compute_stream_graph_overlap_us(seg_concurrent, 20.0, 50.0, comm_us=10.0), 20.0, places=5)

        # Serialized graph (shared must wait for routed) => 0.0 overlap savings.
        seg_serial = {
            "schema": "hsim.stream_event_graph.v1",
            "streams": [{"name": "main", "priority": 0}, {"name": "alt_shared", "priority": 0}],
            "nodes": [
                {"kernel_id": "moe_fmoe", "stream": "main", "role": "compute", "wait_events": [], "record_events": ["ev_r"]},
                {"kernel_id": "shared_expert_mlp", "stream": "alt_shared", "role": "compute", "wait_events": ["ev_r"], "record_events": []},
            ],
        }
        self.assertAlmostEqual(_compute_stream_graph_overlap_us(seg_serial, 20.0, 50.0), 0.0, places=5)

        # Cyclic graph => safe 0.0 (no hang).
        seg_cycle = {
            "schema": "hsim.stream_event_graph.v1",
            "streams": [{"name": "a"}, {"name": "b"}],
            "nodes": [
                {"kernel_id": "shared_expert", "stream": "a", "role": "compute", "wait_events": ["ev_b"], "record_events": ["ev_a"]},
                {"kernel_id": "moe_fmoe", "stream": "b", "role": "compute", "wait_events": ["ev_a"], "record_events": ["ev_b"]},
            ],
        }
        self.assertAlmostEqual(_compute_stream_graph_overlap_us(seg_cycle, 20.0, 50.0), 0.0, places=5)

        # Absent stream_event_graph => 0.65 fallback + disclosure recorded (deduplicated).
        oracle_fb = _make_oracle(exec_graph=None, profile={})
        _, ffn_fb, _, ms_fb = oracle_fb._apply_layer_micro_overlap(16, 7168, 0.0, 70.0, 20.0, 50.0)
        self.assertAlmostEqual(ms_fb, 20.0 * 0.65, places=5)
        self.assertAlmostEqual(ffn_fb, 70.0 - 13.0, places=5)
        self.assertTrue(oracle_fb._used_tbo_065_fallback)
        oracle_fb._apply_layer_micro_overlap(16, 7168, 0.0, 70.0, 20.0, 50.0)
        tbo_discs = [d for d in oracle_fb.get_execution_disclosures() if d.get("code") == "l4.tbo_heuristic_overlap_065"]
        self.assertEqual(len(tbo_discs), 1)
        self.assertEqual(tbo_discs[0]["kind"], "heuristic")
        self.assertEqual(tbo_discs[0]["severity"], "major")
        self.assertEqual(tbo_discs[0]["direction"], "uncertain")

    def test_step_oracle_capture_buckets_and_custom_ar_thresholds(self) -> None:
        exec_graph = {
            "graph_capture_and_jit": {"capture_buckets": [1, 4, 16, 64]},
            "comm_micro_mechanisms": {
                "custom_all_reduce": {
                    "one_to_two_stage_threshold_bytes": 262144,
                    "quick_reduce_threshold_bytes": 524288,
                }
            },
        }
        seen_meta = {}

        class _CaptureCache:
            def run_xgmi_comm(self, multi_arch, nbytes, mode="allreduce", num_gpus=8, **kwargs):
                if mode == "allreduce":
                    seen_meta["nbytes"] = nbytes
                return 10.0

            def run_collective_io(self, multi_arch, nbytes, **kwargs):
                seen_meta["metadata"] = kwargs.get("metadata")
                return {"us": 10.0}

            io_mode = "microarch"

            def run_glue_stream(self, *args, **kwargs):
                return 1.0

        oracle = _make_oracle(
            exec_graph=exec_graph,
            profile={"hip_graph_buckets": [2, 8], "quick_reduce_quant": "int4"},
            cache=_CaptureCache(),
        )
        self.assertEqual(oracle._resolve_capture_buckets(), [1, 4, 16, 64])
        self.assertEqual(oracle._resolve_custom_ar_thresholds(), (262144, 524288))
        oracle._sim_tp_allreduce("mi300x-8g", 600000, tokens_per_rank=16, hidden_dim=7168)
        self.assertEqual(seen_meta["metadata"]["one_to_two_stage_threshold_bytes"], 262144)
        self.assertEqual(seen_meta["metadata"]["quick_reduce_threshold_bytes"], 524288)

        # Fallback to profile defaults when absent on exec_graph
        oracle_def = _make_oracle(exec_graph=None, profile={"hip_graph_buckets": [2, 8]})
        self.assertEqual(oracle_def._resolve_capture_buckets(), [2, 8])
        self.assertEqual(oracle_def._resolve_custom_ar_thresholds(), (524288, 1048576))

    def test_geometry_precedence_and_safe_eval_grid_expr_ast(self) -> None:
        self.assertIn("grid_lambda_ast", GEOMETRY_PRECEDENCE)
        self.assertEqual(
            GEOMETRY_PRECEDENCE,
            ("exact_arch_co", "exact_arch_tuning", "grid_lambda_ast", "extrapolated_arch_tuning", "model_default"),
        )
        self.assertEqual(geometry_precedence(), list(GEOMETRY_PRECEDENCE))

        self.assertEqual(eval_grid_expr_ast({"kind": "const", "value": [8, 4, 2]}, {}), (8, 4, 2))
        self.assertEqual(eval_grid_expr_ast({"kind": "cdiv_1d", "n": "M", "tile": 64}, {"M": 130}), (3, 1, 1))
        self.assertEqual(
            eval_grid_expr_ast({"kind": "cdiv_2d", "tile_m": 64, "tile_n": 128, "split_k": 2}, {"M": 129, "N": 300}),
            (3, 3, 2),
        )
        self.assertEqual(
            eval_grid_expr_ast(
                {"kind": "cdiv_3d", "tile_m": 64, "tile_n": 128, "tile_k": 32},
                {"M": 128, "N": 257, "K": 65},
            ),
            (2, 3, 3),
        )
        # Nested arithmetic expression AST
        nested = {
            "kind": "tuple",
            "dims": [
                {
                    "op": "min",
                    "args": [
                        {"op": "cdiv", "a": {"op": "add", "a": "M", "b": {"op": "sub", "a": "PAD", "b": 1}}, "b": 64},
                        {"op": "max", "args": [4, {"op": "mul", "a": 2, "b": "X"}]},
                    ],
                },
                {"op": "cdiv", "left": "N", "right": 128},
                1,
            ],
        }
        self.assertEqual(eval_grid_expr_ast(nested, {"M": 1000, "PAD": 25, "X": 3, "N": 512}), (6, 4, 1))

        with self.assertRaises(ValueError):
            eval_grid_expr_ast({"op": "__import__", "args": ["os"]}, {})
        with self.assertRaises(ValueError):
            eval_grid_expr_ast({"op": "eval", "args": ["1+1"]}, {})
        with self.assertRaises(ValueError):
            eval_grid_expr_ast({"kind": "cdiv_1d", "n": 10, "tile": 0}, {})
        with self.assertRaises(ValueError):
            eval_grid_expr_ast({"kind": "const", "value": True}, {})

    def test_hsaco_occupancy_gfx942_vs_gfx950_and_private_bytes_spill(self) -> None:
        # 157696 B (~154 KiB) MegaMoE LDS: 0 WGs fit on gfx942 (64 KiB), 1 WG fits on gfx950 (160 KiB).
        occ_942 = theoretical_waves_per_cu(
            "gfx942", vgpr_count=64, sgpr_count=64, agpr_count=0, lds_bytes=157696,
            wavefront_size=64, max_flat_workgroup_size=256,
        )
        occ_950 = theoretical_waves_per_cu(
            "gfx950", vgpr_count=64, sgpr_count=64, agpr_count=0, lds_bytes=157696,
            wavefront_size=64, max_flat_workgroup_size=256,
        )
        self.assertEqual(occ_942["hw"]["lds_per_cu"], 65536)
        self.assertEqual(occ_950["hw"]["lds_per_cu"], 163840)
        self.assertEqual(occ_942["theoretical_waves_per_cu"], 0)
        self.assertEqual(occ_942["limiting_factor"], "lds")
        self.assertEqual(occ_950["theoretical_waves_per_cu"], 4)

        summary = summarize_hsaco_meta({
            "has_dwarf": False,
            "kernels": [{
                "name": "spill_kernel",
                "ptr_form": "srd_buffer_desc",
                "role_counts": {"local_buffer": 2},
                "lds_bytes": 16384,
                "private_bytes": 128,
                "vgpr_count": 128,
                "sgpr_count": 64,
                "agpr_count": 64,
                "wavefront_size": 64,
                "max_flat_workgroup_size": 256,
                "kernarg_segment_size": 64,
                "args": [],
            }],
        })
        self.assertEqual(summary["private_bytes"], 128)
        self.assertGreater(summary["private_bytes"], 0)
        self.assertEqual(summary["agpr_count"], 64)

    def test_format_htr_header_optional_fields(self) -> None:
        hdr = format_htr_header(
            schema_ver=2, arch="gfx950", gpus=8, name="megamoe_s1",
            grid=304, block=256, waves_per_wg=4, k_tile_scale=0.5,
        )
        self.assertIn("HEADER schema_ver=2", hdr)
        self.assertIn("arch=gfx950", hdr)
        self.assertIn("gpus=8", hdr)
        self.assertIn("grid=304", hdr)
        self.assertIn("block=256", hdr)
        self.assertIn("waves_per_wg=4", hdr)
        self.assertIn("k_tile_scale=0.5", hdr)
        self.assertIn("name=megamoe_s1", hdr)

    def test_e2e_multistream_htr_program_heterosim_cpu(self) -> None:
        hbin = _default_heterosim_bin()
        self.assertTrue(os.path.isfile(hbin) and os.access(hbin, os.X_OK), f"missing {hbin}")

        seg = {
            "schema": "hsim.stream_event_graph.v1",
            "streams": [
                {"name": "main", "priority": 0},
                {"name": "comm", "priority": -1},
                {"name": "alt_shared", "priority": 0},
            ],
            "nodes": [
                {"kernel_id": "k_route", "stream": "main", "role": "compute", "wait_events": [], "record_events": ["ev_route"]},
                {"kernel_id": "k_comm", "stream": "comm", "role": "comm", "wait_events": ["ev_route"], "record_events": ["ev_comm"]},
                {"kernel_id": "k_shared", "stream": "alt_shared", "role": "compute", "wait_events": ["ev_route"], "record_events": ["ev_shared"]},
                {"kernel_id": "k_join", "stream": "main", "role": "compute", "wait_events": ["ev_comm", "ev_shared"], "record_events": []},
            ],
        }
        inline_traces = {
            "k_route": _make_inline_body("0x10000000", 4),
            "k_comm": _make_inline_body("0x20000000", 12),
            "k_shared": _make_inline_body("0x30000000", 12),
            "k_join": _make_inline_body("0x40000000", 4),
        }
        prog_text = build_multistream_htr_program(
            seg, inline_traces, arch="mi300x-hf", gpus=1, launch_cyc=0, name="r4_ms_inline",
        )
        for tok in ("HEADER schema_ver=2", "STREAM main", "STREAM comm", "STREAM alt_shared", "EVENT_WAIT", "EVENT_RECORD", "ENDKERNEL"):
            self.assertIn(tok, prog_text)

        with tempfile.TemporaryDirectory() as td:
            prog_path = os.path.join(td, "ms_inline.htr")
            out_json = os.path.join(td, "ms_inline_out.json")
            with open(prog_path, "w", encoding="utf-8") as f:
                f.write(prog_text)
            proc = subprocess.run(
                [hbin, "--arch", "mi300x-hf", "--gpus", "1", "--xcds", "1", "--cus", "4",
                 "--trace", prog_path, "--lockstep-out", out_json],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, f"inline ms failed:\n{proc.stdout}\n{proc.stderr}")
            with open(out_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertGreater(rep["concurrent_overlap_cycles"], 0)
            serial_sum = sum((r["end_cycle"] - r["start_cycle"]) + r["launch_overhead_cycles"] for r in rep["records"])
            self.assertLess(rep["total_cycles"], serial_sum)
            self.assertEqual(int((rep.get("totals") or {}).get("ev_timeouts", 0)), 0)

            # Also verify external trace= + event_style="kv"
            ext_traces = {}
            for kid, body in inline_traces.items():
                kp = os.path.join(td, f"{kid}.htr")
                with open(kp, "w", encoding="utf-8") as f:
                    f.write(body + "\n")
                ext_traces[kid] = kp
            prog_kv = build_multistream_htr_program(
                seg, ext_traces, arch="mi300x-hf", gpus=1, launch_cyc=0, name="r4_ms_kv", event_style="kv",
            )
            self.assertIn("trace=", prog_kv)
            self.assertIn("wait=ev_route", prog_kv)
            self.assertIn("record=ev_comm", prog_kv)
            kv_path = os.path.join(td, "ms_kv.htr")
            kv_out = os.path.join(td, "ms_kv_out.json")
            with open(kv_path, "w", encoding="utf-8") as f:
                f.write(prog_kv)
            proc2 = subprocess.run(
                [hbin, "--arch", "mi300x-hf", "--gpus", "1", "--xcds", "1", "--cus", "4",
                 "--trace", kv_path, "--lockstep-out", kv_out],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
            )
            self.assertEqual(proc2.returncode, 0, f"kv ms failed:\n{proc2.stdout}\n{proc2.stderr}")
            with open(kv_out, "r", encoding="utf-8") as f:
                rep2 = json.load(f)
            self.assertGreater(rep2["concurrent_overlap_cycles"], 0)
            self.assertEqual(int((rep2.get("totals") or {}).get("ev_timeouts", 0)), 0)

    def test_e2e_claim_ticket_tile_phase_helpers(self) -> None:
        hbin = _default_heterosim_bin()
        self.assertTrue(os.path.isfile(hbin) and os.access(hbin, os.X_OK), f"missing {hbin}")

        lines = [format_htr_header(schema_ver=2, arch="mi300x-hf", gpus=1, name="claim_helper_test", grid=4, block=64)]
        for u in range(4):
            lines.extend([
                f"WG gpu=0 xcd={u % 2} vgprs=64 lds=157696",
                "WAVE",
                "  " + format_phase_line("role_claim"),
                "  " + format_claim_ticket_line(
                    0x70000000, owner=f"own_{u}", producer=f"prod_{u}", consumer=f"cons_{u}", producers=1
                ),
                f"  LABEL own_{u}",
                "  ALU",
                f"  BR loop_{u}",
                f"  LABEL prod_{u}",
                "  ST 0x20000000 1 sc0",
                f"  BR loop_{u}",
                f"  LABEL cons_{u}",
                "  ALU",
                f"  LABEL loop_{u}",
                "  " + format_phase_line("tile_work"),
                "  " + format_claim_tile_line(
                    0x70000100, done=f"done_{u}", tiles=3, stride=4096, xcd_stripe=0
                ),
                "  LD 0x10000000 2 nt",
                "  WAITCNT 0 -1",
                f"  BR loop_{u}",
                f"  LABEL done_{u}",
                "  EXIT",
                "ENDWAVE",
                "ENDWG",
            ])
        htr_text = "\n".join(lines) + "\n"

        with tempfile.TemporaryDirectory() as td:
            plan_path = os.path.join(td, "plan.json")
            htr_path = os.path.join(td, "claim.htr")
            with open(plan_path, "w", encoding="utf-8") as f:
                json.dump({"tiles": [{"expected_sends": 2, "dst_gpu": 0, "weight_off": 4096 * i} for i in range(8)]}, f)
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(htr_text)
            for fidelity in ("fast", "cycle"):
                proc = subprocess.run(
                    [hbin, "--arch", "mi300x-hf", "--gpus", "1", "--xcds", "2",
                     "--routing-plan", plan_path, "--trace", htr_path, "--fidelity", fidelity],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, f"claim ({fidelity}) failed:\n{proc.stdout}\n{proc.stderr}")
                self.assertIn("[Persistent] tickets=4 tiles=7", proc.stdout, f"missing persistent summary ({fidelity}):\n{proc.stdout}")
                self.assertIn("timeouts=0", proc.stdout, f"unexpected timeouts ({fidelity}):\n{proc.stdout}")
                self.assertIn("[Header] schema_ver=2 arch=mi300x-hf grid=4 block=64", proc.stdout)
                self.assertIn("PHASE role_claim", htr_text)
                self.assertIn("PHASE tile_work", htr_text)


if __name__ == "__main__":
    unittest.main()
