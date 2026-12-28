"""Round 10 high-concurrency C=1024-4096 serving accuracy and multi-stream physics tests."""
from __future__ import annotations

import json
import os
import resource
import tempfile
import unittest

from contracts import WorkloadSpec
from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle, get_gpu_config
from modules.kernel_isa.src.kernel_store import CATALOG_SCHEMA_V2, KernelStore
from modules.kernel_isa.src.lockstep_layer import (
    format_wg_line,
    resolve_kernel_geometry_attrs,
    run_multistream_moe_layer_lockstep,
)
from modules.serving import run_serving_simulation
from modules.serving.src.step_oracle import HeteroSimStepOracle
from orchestrator.pipeline import _hydrate_bundle_from_catalog_v2


def _make_67_capture_buckets() -> list[int]:
    """Generate 67 sorted unique capture buckets spanning [1, 512]."""
    return sorted(list(range(1, 4)) + list(range(8, 513, 8)))


def _write_v2_high_conc_catalog(
    cat_dir: str,
    *,
    capture_buckets: list[int] | None = None,
    replay_cyc: int | None = 800,
    eager_cyc: int | None = 6000,
    moe_scheduling_mode: str = "wave_quantized",
    include_geom_entries: bool = True,
) -> dict:
    buckets = list(capture_buckets) if capture_buckets is not None else _make_67_capture_buckets()
    regions = [
        {"region_id": "weights_local", "base": 0x100000000, "size": 0x100000000, "domain": "local"},
        {"region_id": "symm_heap_xgmi", "base": 0x200000000, "size": 0x100000000, "domain": "xgmi"},
        {"region_id": "rdma_buf", "base": 0x300000000, "size": 0x080000000, "domain": "rdma"},
        {"region_id": "host_stage", "base": 0x400000000, "size": 0x040000000, "domain": "host"},
        {"region_id": "sharp_coll", "base": 0x500000000, "size": 0x020000000, "domain": "sharp"},
    ]
    gcj = {
        "capture_mode": "full_decode_only",
        "capture_buckets": buckets,
        "pad_strategy": "pad_to_next_bucket",
        "replay_launch_overhead_cyc": replay_cyc,
        "eager_fallback_launch_overhead_cyc": eager_cyc,
        "fusion_passes": {"fused_decode_mla": True, "fused_qkv_a_proj": False},
    }
    seg = {
        "schema": "hsim.stream_event_graph.v1",
        "streams": ["main", "alt_shared", "comm"],
        "dag_acyclic": True,
        "nodes": [
            {
                "id": "n_dispatch",
                "name": "moe_a2a_dispatch",
                "stream": "comm",
                "record_events": ["ev_disp_done"],
                "wait_events": [],
            },
            {
                "id": "n_shared",
                "name": "shared_expert_ffn",
                "stream": "alt_shared",
                "record_events": ["ev_shared_done"],
                "wait_events": [],
            },
            {
                "id": "n_routed",
                "name": "routed_moe_ffn",
                "stream": "main",
                "record_events": ["ev_routed_done"],
                "wait_events": ["ev_disp_done"],
            },
            {
                "id": "n_combine",
                "name": "moe_a2a_combine",
                "stream": "comm",
                "record_events": [],
                "wait_events": ["ev_routed_done", "ev_shared_done"],
            },
        ],
    }
    sched_counts = {moe_scheduling_mode: 16} if moe_scheduling_mode else {}
    geom_entries = []
    if include_geom_entries:
        geom_entries = [
            {
                "kernel_id": "test_high_occ_gemm.co",
                "arch": "gfx942",
                "vgpr_count": 64,
                "sgpr_count": 32,
                "agpr_count": 16,
                "lds_bytes": 16384,
                "private_bytes": 0,
                "xcd_swizzle": "round_robin",
                "scheduling_mode": moe_scheduling_mode,
                "theoretical_waves_per_cu": 8.0,
            },
            {
                "kernel_id": "test_low_occ_gemm.co",
                "arch": "gfx942",
                "vgpr_count": 224,
                "sgpr_count": 96,
                "agpr_count": 64,
                "lds_bytes": 65536,
                "private_bytes": 64,
                "xcd_swizzle": "chunk_xcd",
                "scheduling_mode": moe_scheduling_mode,
                "theoretical_waves_per_cu": 2.0,
            },
        ]
    catalog = {
        "schema": CATALOG_SCHEMA_V2,
        "catalog_id": f"test_r10_highconc_{moe_scheduling_mode}",
        "gfx_arch": "gfx942",
        "memory_topology": {"regions": regions},
        "comm_micro_mechanisms": {
            "custom_all_reduce": {
                "one_to_two_stage_threshold_bytes": 262144,
                "quick_reduce_threshold_bytes": 524288,
            },
            "sdma": {
                "enabled_default": True,
                "min_bytes_threshold": 65536,
                "engines_per_gpu": 16,
            },
        },
        "graph_capture_and_jit": gcj,
        "stream_event_graph": seg,
        "kernel_geometry_v2": {
            "source_precedence": ["elf_note", "metadata"],
            "summary": {
                "moe_scheduling_mode": moe_scheduling_mode,
                "has_persistent_moe": moe_scheduling_mode in ("persistent_tile", "persistent_ticket"),
                "scheduling_modes": sched_counts,
            },
            "entries": geom_entries,
        },
        "memory_patterns": {
            "entries": [
                {
                    "kernel_id": "test_high_occ_gemm.co",
                    "global_load_pattern": "coalesced",
                    "load_stride_lines": 1,
                    "weight_preshuffle": True,
                }
            ]
        },
    }
    os.makedirs(cat_dir, exist_ok=True)
    with open(os.path.join(cat_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
    with open(os.path.join(cat_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
        json.dump({"entries": []}, f)
    return catalog


def _make_ep8_bundle(cat_dir: str | None = None):
    bundle = build_framework_bundle(
        mode="fast",
        profile="sglang",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="ep8",
        precision="fp8",
        kv_dtype="fp8",
    )
    bundle.framework_profile.pop("graph_capture_and_jit", None)
    bundle.execution_graph.pop("graph_capture_and_jit", None)
    bundle.framework_profile.pop("stream_event_graph", None)
    bundle.execution_graph.pop("stream_event_graph", None)
    bundle.framework_profile.pop("kernel_geometry_summary", None)
    bundle.execution_graph.pop("kernel_geometry_summary", None)
    bundle.framework_profile.pop("persistent_moe_scheduling", None)
    bundle.execution_graph.pop("persistent_moe_scheduling", None)
    if cat_dir:
        _hydrate_bundle_from_catalog_v2(bundle, cat_dir)
    return bundle


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class TestMultigpuHighConcAccuracy(unittest.TestCase):
    def test_01_graph_capture_buckets_and_launch_overhead(self) -> None:
        buckets = _make_67_capture_buckets()
        self.assertEqual(len(buckets), 67)
        self.assertEqual(min(buckets), 1)
        self.assertEqual(max(buckets), 512)

        with tempfile.TemporaryDirectory(prefix="hsim_r10_gcj_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            _write_v2_high_conc_catalog(
                cat_dir,
                capture_buckets=buckets,
                replay_cyc=800,
                eager_cyc=6000,
            )
            bundle = _make_ep8_bundle(cat_dir)
            gcj = bundle.framework_profile["graph_capture_and_jit"]
            self.assertEqual(gcj["capture_mode"], "full_decode_only")
            self.assertEqual(gcj["pad_strategy"], "pad_to_next_bucket")
            self.assertEqual(gcj["replay_launch_overhead_cyc"], 800)
            self.assertEqual(gcj["eager_fallback_launch_overhead_cyc"], 6000)
            self.assertEqual(len(gcj["capture_buckets"]), 67)

            # Live symbolic tracer value must NOT be overwritten during hydration
            bundle_live = _make_ep8_bundle(cat_dir=None)
            bundle_live.execution_graph["graph_capture_and_jit"] = {
                "capture_mode": "piecewise",
                "replay_launch_overhead_cyc": 1234,
            }
            _hydrate_bundle_from_catalog_v2(bundle_live, cat_dir)
            live_gcj = bundle_live.execution_graph["graph_capture_and_jit"]
            self.assertEqual(live_gcj["capture_mode"], "piecewise")
            self.assertEqual(live_gcj["replay_launch_overhead_cyc"], 1234)
            self.assertEqual(live_gcj["eager_fallback_launch_overhead_cyc"], 6000)
            self.assertEqual(len(live_gcj["capture_buckets"]), 67)

            gpu_cfg = get_gpu_config("mi300x", eff_gpus=8)
            oracle_l2 = create_operator_oracle(mode="fast", microarch_mode="fast")
            so = HeteroSimStepOracle(
                oracle_l2,
                bundle.model_spec,
                gpu_cfg,
                bundle.framework_profile,
                parallel="ep8",
                exec_graph=bundle.execution_graph,
                multi_stream_overlap=True,
            )
            pol = so._resolve_graph_capture_policy()
            self.assertTrue(pol["has_graph_capture_spec"])
            self.assertEqual(pol["replay_launch_overhead_cyc"], 800)
            self.assertEqual(pol["eager_fallback_launch_overhead_cyc"], 6000)

            # Evaluate 8-GPU EP8 (dp_size=8) with per-rank batch tokens 32, 512 vs 513, 1024, 4096
            results = {}
            for tok_rank in (32, 512, 513, 1024, 4096):
                res = so.eval_step(
                    dec_seqs=tok_rank * 8,
                    dec_seqs_max_rank=tok_rank,
                    pf_tokens=0,
                    pf_tok_max_rank=0,
                    avg_dec_kv=256.0,
                    avg_pf_kv=0.0,
                    skew_factor=1.25,
                )
                results[tok_rank] = res

            clk_ghz = results[32]["gpu_clock_ghz"]
            exp_replay_ms = 800 / (clk_ghz * 1e6)
            exp_eager_ms = 6000 / (clk_ghz * 1e6)

            for tok_rank in (32, 512):
                r = results[tok_rank]
                self.assertEqual(r["graph_mode"], "full_graph")
                self.assertTrue(r["graph_replay"])
                self.assertFalse(r["eager_fallback"])
                self.assertFalse(r["graph_bucket_overflow"])
                self.assertEqual(r["graph_launch_overhead_cyc"], 800)
                self.assertAlmostEqual(r["graph_launch_overhead_ms"], exp_replay_ms, places=9)

            for tok_rank in (513, 1024, 4096):
                r = results[tok_rank]
                self.assertEqual(r["graph_mode"], "eager")
                self.assertFalse(r["graph_replay"])
                self.assertTrue(r["eager_fallback"])
                self.assertTrue(r["graph_bucket_overflow"])
                self.assertEqual(r["graph_launch_overhead_cyc"], 6000)
                self.assertAlmostEqual(r["graph_launch_overhead_ms"], exp_eager_ms, places=9)

            # Measurable launch-overhead and dispatch step across 512 -> 513
            delta_launch_ms = results[513]["graph_launch_overhead_ms"] - results[512]["graph_launch_overhead_ms"]
            self.assertAlmostEqual(delta_launch_ms, (6000 - 800) / (clk_ghz * 1e6), places=9)
            self.assertGreater(results[513]["dispatch_ms"], results[512]["dispatch_ms"])

            # Verify bucket overflow triggers default eager fallback even when explicit cycle counts are None
            cat_no_cyc = os.path.join(td, "catalog_no_cyc")
            _write_v2_high_conc_catalog(
                cat_no_cyc,
                capture_buckets=buckets,
                replay_cyc=None,
                eager_cyc=None,
            )
            bundle_no_cyc = _make_ep8_bundle(cat_no_cyc)
            so_no_cyc = HeteroSimStepOracle(
                oracle_l2,
                bundle_no_cyc.model_spec,
                gpu_cfg,
                bundle_no_cyc.framework_profile,
                parallel="ep8",
                exec_graph=bundle_no_cyc.execution_graph,
            )
            r512_nc = so_no_cyc.eval_step(512 * 8, 512, 0, 0, 256.0, 0.0, skew_factor=1.25)
            r513_nc = so_no_cyc.eval_step(513 * 8, 513, 0, 0, 256.0, 0.0, skew_factor=1.25)
            self.assertEqual(r512_nc["graph_launch_overhead_cyc"], 0)
            self.assertTrue(r513_nc["eager_fallback"])
            self.assertTrue(r513_nc["graph_bucket_overflow"])
            self.assertGreater(r513_nc["graph_launch_overhead_cyc"], 0)
            self.assertGreater(r513_nc["dispatch_ms"], r512_nc["dispatch_ms"])

            # Missing graph_capture_and_jit emits disclosure and preserves legacy behavior
            bundle_def = _make_ep8_bundle(cat_dir=None)
            so_def = HeteroSimStepOracle(
                oracle_l2,
                bundle_def.model_spec,
                gpu_cfg,
                bundle_def.framework_profile,
                parallel="ep8",
                exec_graph=bundle_def.execution_graph,
            )
            r_def = so_def.eval_step(32 * 8, 32, 0, 0, 256.0, 0.0, skew_factor=1.25)
            self.assertNotIn("graph_launch_overhead_cyc", r_def)
            disc_codes = {d.get("code") for d in so_def.get_execution_disclosures()}
            self.assertIn("l4.graph_capture_default_fallback", disc_codes)

    def test_02_real_stream_event_graph_no_065_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_r10_seg_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            _write_v2_high_conc_catalog(cat_dir)
            bundle = _make_ep8_bundle(cat_dir)
            gpu_cfg = get_gpu_config("mi300x", eff_gpus=8)
            oracle_l2 = create_operator_oracle(mode="fast", microarch_mode="fast")
            so = HeteroSimStepOracle(
                oracle_l2,
                bundle.model_spec,
                gpu_cfg,
                bundle.framework_profile,
                parallel="ep8",
                exec_graph=bundle.execution_graph,
                multi_stream_overlap=True,
            )
            _, _, _, ms_saved = so._apply_layer_micro_overlap(
                32, 7168, 5.0, 30.0, 12.0, 20.0, comm_us=8.0
            )
            self.assertFalse(so._used_tbo_065_fallback)
            self.assertGreater(ms_saved, 0.0)
            res = so.eval_step(256, 32, 0, 0, 512.0, 0.0, skew_factor=1.3)
            self.assertFalse(so._used_tbo_065_fallback)
            self.assertGreaterEqual(res["multi_stream_saved_ms"], 0.0)
            disc_codes = {d.get("code") for d in so.get_execution_disclosures()}
            self.assertNotIn("l4.tbo_heuristic_overlap_065", disc_codes)

    def test_03_persistent_tile_straggler_mitigation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_r10_pmoe_") as td:
            gpu_cfg = get_gpu_config("mi300x", eff_gpus=8)
            oracle_l2 = create_operator_oracle(mode="fast", microarch_mode="fast")
            out = {}
            discs = {}
            for mode in ("wave_quantized", "persistent_tile", "persistent_ticket"):
                cat_dir = os.path.join(td, f"cat_{mode}")
                _write_v2_high_conc_catalog(cat_dir, moe_scheduling_mode=mode)
                bundle = _make_ep8_bundle(cat_dir)
                self.assertIn("kernel_geometry_summary", bundle.framework_profile)
                self.assertIn("persistent_moe_scheduling", bundle.framework_profile)
                so = HeteroSimStepOracle(
                    oracle_l2,
                    bundle.model_spec,
                    gpu_cfg,
                    bundle.framework_profile,
                    parallel="ep8",
                    exec_graph=bundle.execution_graph,
                    multi_stream_overlap=True,
                )
                out[mode] = so.eval_step(
                    dec_seqs=512 * 8,
                    dec_seqs_max_rank=512,
                    pf_tokens=0,
                    pf_tok_max_rank=0,
                    avg_dec_kv=512.0,
                    avg_pf_kv=0.0,
                    skew_factor=1.6,
                )
                discs[mode] = {d.get("code") for d in so.get_execution_disclosures()}

            # Step oracle quantizes skew_factor >= 1.35 to bucket 1.45 in memoized non-strict mode
            self.assertAlmostEqual(out["wave_quantized"]["moe_straggler_skew"], 1.45, places=3)
            self.assertNotIn("l4.moe_persistent_straggler_mitigation", discs["wave_quantized"])

            for pmode in ("persistent_tile", "persistent_ticket"):
                self.assertGreaterEqual(out[pmode]["moe_straggler_skew"], 1.0)
                self.assertLess(out[pmode]["moe_straggler_skew"], out["wave_quantized"]["moe_straggler_skew"])
                self.assertLessEqual(out[pmode]["step_ms"], out["wave_quantized"]["step_ms"])
                self.assertIn("l4.moe_persistent_straggler_mitigation", discs[pmode])

            self.assertLessEqual(
                out["persistent_ticket"]["moe_straggler_skew"],
                out["persistent_tile"]["moe_straggler_skew"],
            )
            print(
                f"\n[r10_persistent_moe] wave_skew={out['wave_quantized']['moe_straggler_skew']} "
                f"tile_skew={out['persistent_tile']['moe_straggler_skew']} "
                f"ticket_skew={out['persistent_ticket']['moe_straggler_skew']} "
                f"wave_ms={out['wave_quantized']['step_ms']:.3f} "
                f"tile_ms={out['persistent_tile']['step_ms']:.3f}"
            )

    def test_04_multistream_moe_layer_lockstep(self) -> None:
        def _ep8_inline_body(addr_base: str, repeats: int, *, wg_extra: str = "") -> str:
            blocks = []
            for g in range(8):
                wg_hdr = f"WG gpu={g} xcd={g} vgprs=64 sgprs=32 lds=16384"
                if wg_extra:
                    wg_hdr = wg_extra.format(gpu=g, xcd=g)
                blocks.append(
                    f"{wg_hdr}\n"
                    "WAVE\n"
                    f"  LOOP {repeats} 256\n"
                    f"    LD {addr_base} 4 nt\n"
                    "    ALU 2 0 0\n"
                    "  ENDLOOP\n"
                    "  WAITCNT 0 -1\n"
                    "  EXIT\n"
                    "ENDWAVE\n"
                    "ENDWG"
                )
            return "\n".join(blocks)

        with tempfile.TemporaryDirectory(prefix="hsim_r10_ms_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            _write_v2_high_conc_catalog(cat_dir, moe_scheduling_mode="persistent_tile")
            ks = KernelStore.load(cat_dir, include_builtin=False)
            seg = {
                "schema": "hsim.stream_event_graph.v1",
                "streams": [
                    {"name": "main", "priority": 0},
                    {"name": "comm", "priority": -1},
                    {"name": "alt_shared", "priority": 0},
                ],
                "nodes": [
                    {"kernel_id": "k_dispatch", "stream": "comm", "role": "comm", "wait_events": [], "record_events": ["ev_disp"]},
                    {"kernel_id": "k_shared", "stream": "alt_shared", "role": "compute", "wait_events": [], "record_events": ["ev_shared"]},
                    {"kernel_id": "k_routed", "stream": "main", "role": "compute", "wait_events": ["ev_disp"], "record_events": ["ev_routed"]},
                    {"kernel_id": "k_combine", "stream": "comm", "role": "comm", "wait_events": ["ev_routed", "ev_shared"], "record_events": []},
                ],
            }
            kernel_traces = {
                "k_dispatch": _ep8_inline_body("0x200000000", 8),
                "k_shared": _ep8_inline_body("0x100000000", 16),
                "k_routed": _ep8_inline_body("0x100100000", 12),
                "k_combine": _ep8_inline_body("0x200100000", 8),
            }
            res = run_multistream_moe_layer_lockstep(
                seg,
                kernel_traces,
                arch="mi300x-hf",
                gpus=8,
                launch_cyc=0,
                memory_regions=ks.lookup_memory_regions(),
                kernel_store=ks,
                fidelity="cycle",
                timeout=120,
            )
            self.assertEqual(res["rc"], 0, f"multistream lockstep failed:\n{res['stdout']}\n{res['stderr']}")
            self.assertEqual(int(res["ev_timeouts"]), 0)
            self.assertGreater(int(res["concurrent_overlap_cycles"]), 0)
            self.assertGreater(int(res["total_cycles"]), 0)
            prog = res.get("program_htr", "")
            self.assertIn("REGION ", prog)
            for dom in ("local", "xgmi", "rdma", "host", "sharp"):
                self.assertIn(f"domain={dom}", prog)
            print(
                f"\n[r10_ms_lockstep_ep8] rc={res['rc']} total_cycles={res['total_cycles']} "
                f"overlap_cycles={res['concurrent_overlap_cycles']} ev_timeouts={res['ev_timeouts']} "
                f"streams={res['streams_active']}"
            )

    def test_05_real_wg_occupancy_geometry_attrs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_r10_wg_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            _write_v2_high_conc_catalog(cat_dir, moe_scheduling_mode="persistent_tile")
            ks = KernelStore.load(cat_dir, include_builtin=False)

            hi_attrs = resolve_kernel_geometry_attrs("test_high_occ_gemm.co", kernel_store=ks)
            lo_attrs = resolve_kernel_geometry_attrs("test_low_occ_gemm.co", kernel_store=ks)
            self.assertEqual(hi_attrs["vgpr_count"], 64)
            self.assertEqual(hi_attrs["sgpr_count"], 32)
            self.assertEqual(hi_attrs["lds_bytes"], 16384)
            self.assertEqual(hi_attrs["theoretical_waves_per_cu"], 8.0)

            self.assertEqual(lo_attrs["vgpr_count"], 224)
            self.assertEqual(lo_attrs["sgpr_count"], 96)
            self.assertEqual(lo_attrs["lds_bytes"], 65536)
            self.assertEqual(lo_attrs["theoretical_waves_per_cu"], 2.0)

            hi_wg = format_wg_line(0, cta_idx=3, xcds_per_gpu=8, kernel_id="test_high_occ_gemm.co", kernel_store=ks)
            lo_wg = format_wg_line(0, cta_idx=3, xcds_per_gpu=8, kernel_id="test_low_occ_gemm.co", kernel_store=ks)
            self.assertIn("vgprs=64", hi_wg)
            self.assertIn("sgprs=32", hi_wg)
            self.assertIn("lds=16384", hi_wg)
            self.assertIn("vgprs=224", lo_wg)
            self.assertIn("sgprs=96", lo_wg)
            self.assertIn("lds=65536", lo_wg)

            # Verify real occupancy sensitivity in heterosim_cpu when multiple WGs share 1 XCD
            seg_single = {
                "schema": "hsim.stream_event_graph.v1",
                "streams": [{"name": "main", "priority": 0}],
                "nodes": [
                    {"kernel_id": "k_occ", "stream": "main", "role": "compute", "wait_events": [], "record_events": []},
                ],
            }

            def _make_multi_wg_trace(kernel_id: str, n_wgs: int = 8) -> str:
                parts = []
                for idx in range(n_wgs):
                    wg = format_wg_line(0, xcd=0, cta_idx=idx, xcds_per_gpu=1, kernel_id=kernel_id, kernel_store=ks)
                    parts.append(
                        f"{wg}\n"
                        "WAVE\n"
                        "  LOOP 16 256\n"
                        "    LD 0x100000000 4 nt\n"
                        "    ALU 2 0 0\n"
                        "  ENDLOOP\n"
                        "  WAITCNT 0 -1\n"
                        "  EXIT\n"
                        "ENDWAVE\n"
                        "ENDWG"
                    )
                return "\n".join(parts)

            r_hi = run_multistream_moe_layer_lockstep(
                seg_single,
                {"k_occ": _make_multi_wg_trace("test_high_occ_gemm.co", n_wgs=160)},
                arch="mi300x-hf",
                gpus=1,
                memory_regions=ks.lookup_memory_regions(),
                kernel_store=ks,
                fidelity="cycle",
            )
            r_lo = run_multistream_moe_layer_lockstep(
                seg_single,
                {"k_occ": _make_multi_wg_trace("test_low_occ_gemm.co", n_wgs=160)},
                arch="mi300x-hf",
                gpus=1,
                memory_regions=ks.lookup_memory_regions(),
                kernel_store=ks,
                fidelity="cycle",
            )
            self.assertEqual(r_hi["rc"], 0)
            self.assertEqual(r_lo["rc"], 0)
            self.assertGreater(r_hi["total_cycles"], 0)
            self.assertLess(
                r_hi["total_cycles"],
                r_lo["total_cycles"],
                "High-occupancy WG (vgprs=64, lds=16384) must complete faster than low-occupancy WG (vgprs=224, lds=65536)",
            )
            print(
                f"\n[r10_wg_occ] hi_occ_cycles={r_hi['total_cycles']} lo_occ_cycles={r_lo['total_cycles']} "
                f"hi_wg='{hi_wg}' lo_wg='{lo_wg}'"
            )

    def test_06_high_conc_c4096_ep8_des_bounded_rss(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_r10_c4096_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            _write_v2_high_conc_catalog(
                cat_dir,
                capture_buckets=_make_67_capture_buckets(),
                replay_cyc=800,
                eager_cyc=6000,
                moe_scheduling_mode="persistent_tile",
            )
            bundle = _make_ep8_bundle(cat_dir)
            # Allow 512 active requests per DP rank across 8 DP ranks => 4096 cluster concurrency
            bundle.framework_profile["max_running_requests"] = 512
            bundle.framework_profile["chunked_prefill_size"] = 8192
            bundle.framework_profile["max_prefill_tokens"] = 16384
            # Ensure HBM budget fits 4096 short-context sequences comfortably on EP8 MI300X
            gpu_cfg = get_gpu_config("mi300x", eff_gpus=8)
            oracle_l2 = create_operator_oracle(mode="fast", microarch_mode="fast")
            wl = WorkloadSpec(
                isl=128,
                osl=4,
                concurrencies=[4096],
                num_requests=4096,
                warmup_reqs=0,
                workload_mode="closed-loop",
                workload_dist="fixed",
            )
            sv_report = run_serving_simulation(
                bundle=bundle,
                workload=wl,
                oracle=oracle_l2,
                mode="cycle",
                gpu_cfg=gpu_cfg,
                multi_stream_overlap=True,
            )
            rss_mb = _peak_rss_mb()
            self.assertEqual(len(sv_report.results), 1)
            row = sv_report.results[0]
            self.assertEqual(int(row["concurrency"]), 4096)
            self.assertGreater(float(row["ttft_p50_ms"]), 0.0)
            self.assertGreater(float(row["itl_mean_ms"]), 0.0)
            self.assertGreater(float(row["out_tok_s_gpu"]), 0.0)
            self.assertIn("max_active_seqs", row)
            self.assertIn("graph_replay_steps", row)
            self.assertIn("eager_fallback_steps", row)
            self.assertGreater(int(row["max_active_seqs"]), 0)
            self.assertGreater(int(row["graph_replay_steps"]) + int(row["eager_fallback_steps"]), 0)
            self.assertLess(rss_mb, 2048.0, f"Peak RSS exceeded 2048 MB: {rss_mb:.1f} MB")
            print(
                f"\n[r10_c4096_ep8] peak_rss_mb={rss_mb:.1f} "
                f"max_active_seqs={row['max_active_seqs']} "
                f"graph_replay_steps={row['graph_replay_steps']} "
                f"eager_fallback_steps={row['eager_fallback_steps']} "
                f"ttft_p50_ms={row['ttft_p50_ms']:.2f} "
                f"itl_mean_ms={row['itl_mean_ms']:.2f} "
                f"out_tok_s_gpu={row['out_tok_s_gpu']:.2f} "
                f"moe_straggler_skew={row['moe_straggler_skew']}"
            )

    def test_07_real_catalog_e2e_precision_regression(self) -> None:
        """Round 13 E2E regression on real SGLang v0.5.19 catalog + full_src.tar.gz."""
        import subprocess
        import sys

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cat_src = os.path.join(
            repo_root,
            "runs",
            "image_catalogs",
            "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
        )
        sgl_src = os.path.join(repo_root, "import_image", "full_src.tar.gz")
        ingest_script = os.path.join(repo_root, "tools", "hsim_image_ingest.py")
        if not (os.path.isdir(cat_src) and os.path.isfile(sgl_src) and os.path.isfile(ingest_script)):
            self.skipTest("Local real SGLang catalog or full_src.tar.gz fixture not present")

        with tempfile.TemporaryDirectory(prefix="hsim_r13_real_e2e_") as td:
            cat_v2_dir = os.path.join(td, "catalog_v2")
            proc = subprocess.run(
                [
                    sys.executable,
                    ingest_script,
                    "--upgrade-catalog",
                    cat_src,
                    "--sglang-src",
                    sgl_src,
                    "--out-dir",
                    cat_v2_dir,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"upgrade failed:\n{proc.stderr[-500:]}")

            old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            try:
                bundle = build_framework_bundle(
                    model="deepseek-r1-671b",
                    gpu="mi300x",
                    parallel="ep8",
                    mode="cycle",
                    sglang_src=sgl_src,
                    l4_context={"batch_tokens": 1024, "capture": True},
                )
            finally:
                if old_cat is not None:
                    os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat

            _hydrate_bundle_from_catalog_v2(bundle, cat_v2_dir)

            # 1. execution_disclosures is a valid hsim.execution_disclosure.v1 dict with consistent counts
            ed = bundle.provenance.get("execution_disclosures")
            self.assertIsInstance(ed, dict)
            self.assertEqual(ed.get("schema"), "hsim.execution_disclosure.v1")
            entries = ed.get("entries")
            self.assertIsInstance(entries, list)
            self.assertEqual(ed.get("count"), len(entries))
            self.assertGreater(ed.get("count"), 0)
            for key in ("by_stage", "by_kind", "by_severity", "by_direction"):
                self.assertIsInstance(ed.get(key), dict)
                self.assertEqual(sum(ed[key].values()), ed["count"], f"{key} sum mismatch")
            self.assertEqual(bundle.execution_disclosures["count"], ed["count"])

            # 2. Standard AITER FMoE EP8 must NOT falsely enable persistent_ticket scheduling
            pms = bundle.framework_profile.get("persistent_moe_scheduling")
            self.assertIsInstance(pms, dict)
            self.assertFalse(pms.get("enabled"), f"Unexpected persistent MoE enabled: {pms}")
            self.assertEqual(pms.get("mode"), "wave_quantized")

            # 3. Real stream_event_graph detects shared_expert_alt_stream with alt_shared stream + edges
            seg = bundle.execution_graph.get("stream_event_graph")
            self.assertIsInstance(seg, dict)
            self.assertTrue(seg.get("dag_acyclic"))
            self.assertTrue((seg.get("overlap_summary") or {}).get("shared_expert_alt_stream"))
            stream_names = {
                s["name"] if isinstance(s, dict) else str(s)
                for s in (seg.get("streams") or [])
            }
            self.assertIn("alt_shared", stream_names)
            nodes_by_id = {n.get("kernel_id"): n for n in (seg.get("nodes") or []) if isinstance(n, dict)}
            self.assertIn("shared_expert_mlp", nodes_by_id)
            self.assertEqual(nodes_by_id["shared_expert_mlp"].get("stream"), "alt_shared")
            self.assertIn("ev_shared_start", nodes_by_id["shared_expert_mlp"].get("wait_events") or [])
            self.assertIn("ev_shared_done", nodes_by_id["shared_expert_mlp"].get("record_events") or [])

            # 4. 67 capture buckets loaded; step oracle switches 512 -> 513/1024 cleanly; no 0.65 fallback
            gcj = bundle.framework_profile.get("graph_capture_and_jit") or {}
            buckets = gcj.get("capture_buckets") or []
            self.assertEqual(len(buckets), 67)

            gpu_cfg = get_gpu_config("mi300x", eff_gpus=8)
            oracle_l2 = create_operator_oracle(mode="fast", microarch_mode="fast")
            so = HeteroSimStepOracle(
                oracle_l2,
                bundle.model_spec,
                gpu_cfg,
                bundle.framework_profile,
                parallel="ep8",
                exec_graph=bundle.execution_graph,
                multi_stream_overlap=True,
            )
            r512 = so.eval_step(512 * 8, 512, 0, 0, 256.0, 0.0, skew_factor=1.6)
            r513 = so.eval_step(513 * 8, 513, 0, 0, 256.0, 0.0, skew_factor=1.6)
            r1024 = so.eval_step(1024 * 8, 1024, 0, 0, 256.0, 0.0, skew_factor=1.6)
            self.assertFalse(so._used_tbo_065_fallback)
            self.assertEqual(r512["graph_mode"], "full_graph")
            self.assertTrue(r512["graph_replay"])
            self.assertFalse(r512["eager_fallback"])
            for r_eager in (r513, r1024):
                self.assertEqual(r_eager["graph_mode"], "eager")
                self.assertFalse(r_eager["graph_replay"])
                self.assertTrue(r_eager["eager_fallback"])
                self.assertTrue(r_eager["graph_bucket_overflow"])
            self.assertGreater(r1024["graph_launch_overhead_cyc"], r512["graph_launch_overhead_cyc"])
            disc_codes = {d.get("code") for d in so.get_execution_disclosures()}
            self.assertNotIn("l4.moe_persistent_straggler_mitigation", disc_codes)
            self.assertNotIn("l4.tbo_heuristic_overlap_065", disc_codes)

            # 5. Explicit FlyDSL MegaMoE DOES enable persistent_moe_scheduling
            old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            try:
                bundle_mm = build_framework_bundle(
                    model="deepseek-r1-671b",
                    gpu="mi300x",
                    parallel="ep8",
                    mode="cycle",
                    sglang_src=sgl_src,
                    l4_context={"batch_tokens": 1024, "capture": True, "moe_a2a_backend": "megamoe"},
                )
            finally:
                if old_cat is not None:
                    os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
            _hydrate_bundle_from_catalog_v2(bundle_mm, cat_v2_dir)
            pms_mm = bundle_mm.framework_profile.get("persistent_moe_scheduling") or {}
            self.assertTrue(pms_mm.get("enabled"), f"Expected MegaMoE persistent scheduling enabled: {pms_mm}")
            self.assertIn(pms_mm.get("mode"), ("persistent_tile", "persistent_ticket"))
            so_mm = HeteroSimStepOracle(
                oracle_l2,
                bundle_mm.model_spec,
                gpu_cfg,
                bundle_mm.framework_profile,
                parallel="ep8",
                exec_graph=bundle_mm.execution_graph,
                multi_stream_overlap=True,
            )
            r_mm = so_mm.eval_step(512 * 8, 512, 0, 0, 256.0, 0.0, skew_factor=1.6)
            self.assertLess(r_mm["moe_straggler_skew"], r512["moe_straggler_skew"])
            mm_discs = {d.get("code") for d in so_mm.get_execution_disclosures()}
            self.assertIn("l4.moe_persistent_straggler_mitigation", mm_discs)

            # 6. Explicit shared_experts_fusion=True or shared_expert_alt_stream=False stays disabled
            old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            try:
                bundle_fused = build_framework_bundle(
                    model="deepseek-r1-671b",
                    gpu="mi300x",
                    parallel="ep8",
                    mode="cycle",
                    sglang_src=sgl_src,
                    l4_context={"batch_tokens": 32, "capture": True, "shared_experts_fusion": True},
                )
            finally:
                if old_cat is not None:
                    os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
            _hydrate_bundle_from_catalog_v2(bundle_fused, cat_v2_dir)
            fused_ov = (bundle_fused.execution_graph.get("stream_event_graph") or {}).get("overlap_summary") or {}
            self.assertFalse(fused_ov.get("shared_expert_alt_stream"))


if __name__ == "__main__":
    unittest.main()
