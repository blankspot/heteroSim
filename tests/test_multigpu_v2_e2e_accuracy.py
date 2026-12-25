"""End-to-end verification of image_catalog v2 hydration into 8-GPU EP8 DES and lockstep emission."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from contracts import WorkloadSpec, execution_disclosure
from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle, get_gpu_config
from modules.kernel_isa.src.kernel_store import CATALOG_SCHEMA_V2, KernelStore
from modules.kernel_isa.src.lockstep_layer import build_region_headers, lift_real_co_for_lockstep
from modules.serving import run_serving_simulation
from modules.serving.src.step_oracle import HeteroSimStepOracle
from orchestrator.pipeline import _hydrate_bundle_from_catalog_v2


def _write_v2_catalog(cat_dir: str) -> dict:
    """Create a minimal image_catalog v2 directory with 5-domain regions and custom metadata."""
    regions = [
        {"region_id": "weights_local", "base": 0x100000000, "size": 0x100000000, "domain": "local"},
        {"region_id": "symm_heap_xgmi", "base": 0x200000000, "size": 0x100000000, "domain": "xgmi"},
        {"region_id": "rdma_buf", "base": 0x300000000, "size": 0x080000000, "domain": "rdma"},
        {"region_id": "host_stage", "base": 0x400000000, "size": 0x040000000, "domain": "host"},
        {"region_id": "sharp_coll", "base": 0x500000000, "size": 0x020000000, "domain": "sharp"},
    ]
    capture_buckets = [1, 2, 4, 8, 12, 24, 48, 96, 192, 384, 768, 1024]
    comm_micro_mechanisms = {
        "custom_all_reduce": {
            "one_to_two_stage_threshold_bytes": 262144,
            "quick_reduce_threshold_bytes": 524288,
            "oneshot_threshold_bytes": 131072,
        },
        "oneshot_p2p_thresholds_bytes": [131072, 262144],
    }
    stream_event_graph = {
        "schema": "hsim.stream_event_graph.v1",
        "streams": ["main", "alt_shared", "comm"],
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
                "record_events": [],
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
    memory_patterns = {
        "entries": [
            {
                "kernel_id": "test_ep8_gemm.co",
                "global_load_pattern": "strided",
                "load_stride_lines": 4,
                "global_store_pattern": "coalesced",
                "store_stride_lines": 1,
                "lds_pattern": "bank_conflict",
            }
        ]
    }
    disc_entry = execution_disclosure(
        "L2",
        "l2.test_v2_catalog_disclosure",
        "sampling",
        "Test v2 extraction disclosure merged into bundle",
        affects=["memory_latency"],
        source="tests/test_multigpu_v2_e2e_accuracy.py",
    )
    catalog = {
        "schema": CATALOG_SCHEMA_V2,
        "catalog_id": "test_v2_ep8",
        "gfx_arch": "gfx942",
        "memory_topology": {"regions": regions},
        "comm_micro_mechanisms": comm_micro_mechanisms,
        "stream_event_graph": stream_event_graph,
        "graph_capture_and_jit": {"capture_buckets": capture_buckets},
        "memory_patterns": memory_patterns,
        "extraction_disclosures": {"entries": [disc_entry]},
    }
    os.makedirs(cat_dir, exist_ok=True)
    with open(os.path.join(cat_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
    with open(os.path.join(cat_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
        json.dump({"entries": []}, f)
    return catalog


class TestMultigpuV2E2EAccuracy(unittest.TestCase):
    def test_v2_hydration_drives_ep8_1024_des_and_lockstep_emission(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_v2_e2e_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            expected = _write_v2_catalog(cat_dir)

            bundle = build_framework_bundle(
                mode="fast",
                profile="sglang",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                precision="fp8",
                kv_dtype="fp8",
            )
            # Strip any pre-populated stream_event_graph / buckets / thresholds to verify hydration fills them
            bundle.framework_profile.pop("stream_event_graph", None)
            bundle.execution_graph.pop("stream_event_graph", None)
            bundle.framework_profile.pop("graph_capture_and_jit", None)
            bundle.execution_graph.pop("graph_capture_and_jit", None)
            bundle.framework_profile.pop("comm_micro_mechanisms", None)
            bundle.execution_graph.pop("comm_micro_mechanisms", None)
            bundle.framework_profile.pop("memory_topology", None)
            bundle.execution_graph.pop("memory_topology", None)

            res = _hydrate_bundle_from_catalog_v2(bundle, cat_dir)
            self.assertTrue(res["hydrated"])
            self.assertEqual(res["schema"], CATALOG_SCHEMA_V2)

            # Verify hydrated keys on bundle
            self.assertEqual(
                bundle.framework_profile["graph_capture_and_jit"]["capture_buckets"],
                expected["graph_capture_and_jit"]["capture_buckets"],
            )
            self.assertEqual(
                bundle.framework_profile["comm_micro_mechanisms"]["custom_all_reduce"]["one_to_two_stage_threshold_bytes"],
                262144,
            )
            self.assertEqual(
                bundle.framework_profile["comm_micro_mechanisms"]["custom_all_reduce"]["quick_reduce_threshold_bytes"],
                524288,
            )
            self.assertIn("alt_shared", bundle.execution_graph["stream_event_graph"]["streams"])
            self.assertEqual(len(bundle.execution_graph["memory_topology"]["regions"]), 5)

            # Verify disclosure deduplication/merge into bundle.execution_disclosures and provenance
            disc_entries = bundle.execution_disclosures.get("entries", [])
            ids = [e.get("code") for e in disc_entries if isinstance(e, dict)]
            self.assertIn("l2.test_v2_catalog_disclosure", ids)
            self.assertEqual(ids.count("l2.test_v2_catalog_disclosure"), 1)
            self.assertEqual(bundle.provenance["execution_disclosures"]["count"], len(disc_entries))

            # Calling hydration again must remain idempotent and never duplicate disclosures
            _hydrate_bundle_from_catalog_v2(bundle, cat_dir)
            ids_after = [e.get("code") for e in bundle.execution_disclosures.get("entries", []) if isinstance(e, dict)]
            self.assertEqual(ids_after.count("l2.test_v2_catalog_disclosure"), 1)

            # Drive HeteroSimStepOracle directly to verify threshold, bucket, and alt_shared stream_event_graph consumption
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
            self.assertEqual(so._resolve_capture_buckets(), expected["graph_capture_and_jit"]["capture_buckets"])
            self.assertEqual(so._resolve_custom_ar_thresholds(), (262144, 524288))
            ov_res = so._apply_layer_micro_overlap(32, 7168, 5.0, 20.0, 12.0, 18.0, comm_us=10.0)
            self.assertFalse(so._used_tbo_065_fallback)
            self.assertIsInstance(ov_res, tuple)
            self.assertGreaterEqual(float(ov_res[0]), 0.0)

            # Drive 8-GPU EP8 1024-concurrency DES simulation
            wl = WorkloadSpec(
                isl=256,
                osl=4,
                concurrencies=[1024],
                num_requests=16,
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
            self.assertEqual(len(sv_report.results), 1)
            row = sv_report.results[0]
            self.assertEqual(int(row["concurrency"]), 1024)
            self.assertGreater(float(row["out_tok_s_gpu"]), 0.0)
            self.assertGreater(float(row["ttft_p50_ms"]), 0.0)

            # Verify 5-domain REGION headers & memory_patterns flow into lockstep HTR emission
            ks = KernelStore.load(cat_dir, include_builtin=False)
            self.assertTrue(ks.is_v2_catalog)
            region_lines = build_region_headers(kernel_store=ks)
            self.assertEqual(len(region_lines), 5)
            joined_regions = "\n".join(region_lines)
            for dom in ("local", "xgmi", "rdma", "host", "sharp"):
                self.assertIn(f"domain={dom}", joined_regions)

            mem_pat = ks.lookup_kernel_memory_pattern("test_ep8_gemm.co")
            self.assertIsNotNone(mem_pat)
            out_htr = os.path.join(td, "ep8_lockstep_v2.htr")
            lift_real_co_for_lockstep(
                co_path="",
                out_htr_path=out_htr,
                kernel_name="test_ep8_gemm",
                role="compute",
                num_gpus=8,
                per_rank_ctas=[1] * 8,
                waves_per_cta=1,
                xcds_per_gpu=8,
                loop_iters=1,
                kernel_store=ks,
                memory_regions=ks.lookup_memory_regions(),
                memory_pattern=mem_pat,
            )
            with open(out_htr, "r", encoding="utf-8") as f:
                htr_text = f.read()
            for dom in ("local", "xgmi", "rdma", "host", "sharp"):
                self.assertIn(f"domain={dom}", htr_text)
            self.assertIn("pattern=strided", htr_text)
            self.assertIn("stride=4", htr_text)

    def test_hydration_preserves_live_stream_event_graph(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_v2_live_") as td:
            cat_dir = os.path.join(td, "catalog_v2")
            _write_v2_catalog(cat_dir)

            bundle = build_framework_bundle(
                mode="fast",
                profile="sglang",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                precision="fp8",
                kv_dtype="fp8",
            )
            live_seg = {
                "schema": "hsim.stream_event_graph.v1",
                "streams": ["main", "live_custom_stream"],
                "nodes": [
                    {"id": "live_n0", "name": "shared_expert", "stream": "live_custom_stream", "record_events": [], "wait_events": []},
                ],
            }
            bundle.execution_graph["stream_event_graph"] = live_seg

            _hydrate_bundle_from_catalog_v2(bundle, cat_dir)
            # Must NOT overwrite live symbolic tracer result
            self.assertEqual(bundle.execution_graph["stream_event_graph"]["streams"], ["main", "live_custom_stream"])


if __name__ == "__main__":
    unittest.main()
