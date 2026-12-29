"""Tests for Round 4 L3 multi-stream event graph & graph capture/JIT AST extractor."""
from __future__ import annotations

import io
import os
import tarfile
import tempfile
import unittest
from typing import Any, Dict, List

from modules.framework_graph.src.image_graph import build_image_execution_graph
from modules.framework_graph.src.pipeline import build_framework_bundle
from modules.framework_graph.src.symbolic_tracer import (
    SymEvent,
    SymStream,
    _SymCudaRuntime,
    build_stream_event_graph,
    build_symbolic_execution_graph,
    extract_graph_capture_and_jit,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_CATALOG_SRC_CAND = os.path.join(
    REPO_ROOT, "runs", "image_catalogs",
    "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d", "dryrun", "sglang_srt_src.tar.gz",
)
SAMPLE_SRC = (
    _CATALOG_SRC_CAND
    if os.path.isfile(_CATALOG_SRC_CAND)
    else os.path.join(REPO_ROOT, "import_image", "full_src.tar.gz")
)


def _check_dag_acyclic(seg: Dict[str, Any]) -> bool:
    nodes = list(seg.get("nodes") or [])
    ids = [n["kernel_id"] for n in nodes]
    if len(ids) != len(set(ids)):
        return False
    adj: Dict[str, List[str]] = {nid: [] for nid in ids}
    indeg: Dict[str, int] = {nid: 0 for nid in ids}

    def add_edge(u: str, v: str) -> None:
        if u != v and v not in adj[u]:
            adj[u].append(v)
            indeg[v] += 1

    last_on_stream: Dict[str, str] = {}
    recorder: Dict[str, str] = {}
    for n in nodes:
        nid = n["kernel_id"]
        sname = n["stream"]
        if sname in last_on_stream:
            add_edge(last_on_stream[sname], nid)
        last_on_stream[sname] = nid
        for ev in n.get("record_events") or []:
            recorder[ev] = nid

    for n in nodes:
        nid = n["kernel_id"]
        for ev in n.get("wait_events") or []:
            if ev not in recorder:
                return False
            add_edge(recorder[ev], nid)

    q = [nid for nid in ids if indeg[nid] == 0]
    seen = 0
    while q:
        u = q.pop(0)
        seen += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return seen == len(ids)


def _sample_moe_rows() -> List[Dict[str, Any]]:
    return [
        {"seq": 1, "layer_id": 3, "layer_kind": "moe", "module": "layer3/self_attn",
         "kind": "kernel", "op": "aiter.mla_decode_fwd", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
        {"seq": 2, "layer_id": 3, "layer_kind": "moe", "module": "layer3/mlp/shared_experts/gate_up_proj",
         "kind": "kernel", "op": "triton_gemm_a8w8_blockscale", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
        {"seq": 3, "layer_id": 3, "layer_kind": "moe", "module": "layer3/mlp/gate",
         "kind": "kernel", "op": "aiter_dsv3_router_gemm", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
        {"seq": 4, "layer_id": 3, "layer_kind": "moe", "module": "layer3/mlp/topk",
         "kind": "kernel", "op": "aiter.biased_grouped_topk", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
        {"seq": 5, "layer_id": 3, "layer_kind": "moe", "module": "layer3/mlp/experts",
         "kind": "comm", "op": "mori.ep_dispatch(intranode, EP8, FP8)", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
        {"seq": 6, "layer_id": 3, "layer_kind": "moe", "module": "layer3/mlp/experts",
         "kind": "kernel", "op": "aiter.fused_moe(FP8, 32)", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
        {"seq": 7, "layer_id": 3, "layer_kind": "moe", "module": "layer3/mlp/experts",
         "kind": "comm", "op": "mori.ep_combine(intranode, EP8, BF16)", "stream": "main", "stream_priority": 0,
         "wait_events": [], "record_events": [], "launch_context": ""},
    ]


def _make_synthetic_sglang_tar(tar_path: str, files: Dict[str, str]) -> None:
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel, content in files.items():
            data = content.encode("utf-8")
            ti = tarfile.TarInfo(name=f"sglang_srt/{rel}")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


class TestSymbolicStreamEventGraph(unittest.TestCase):
    def test_sym_stream_and_event_primitives(self) -> None:
        rows: List[Dict[str, Any]] = []
        rt = _SymCudaRuntime(rows_ref=rows)
        self.assertEqual(rt.current_stream().name, "main")

        s_comm = rt.Stream("comm", priority=-1)
        s_alt = rt.Stream("alt_shared", priority=0)
        self.assertIsInstance(s_comm, SymStream)
        self.assertEqual(s_comm.priority, -1)

        ev = rt.Event("ev_route_done")
        self.assertIsInstance(ev, SymEvent)
        self.assertFalse(ev.query())

        # Log first op on main and record event
        s_name, s_prio, waits, recs, lctx = rt.consume_op_sync_state()
        rows.append({"seq": 1, "stream": s_name, "stream_priority": s_prio,
                     "wait_events": waits, "record_events": recs, "launch_context": lctx})
        rt.on_op_logged(s_name, 0)
        ev.record()
        self.assertTrue(ev.query())
        self.assertEqual(ev.recorded_stream, "main")
        self.assertIn("ev_route_done", rows[0]["record_events"])

        # Switch stream via context manager and wait_event
        with rt.stream(s_comm):
            self.assertEqual(rt.current_stream().name, "comm")
            s_comm.wait_event(ev)
            with rt.launch_context("ep_dispatch"):
                s_name, s_prio, waits, recs, lctx = rt.consume_op_sync_state()
                rows.append({"seq": 2, "stream": s_name, "stream_priority": s_prio,
                             "wait_events": waits, "record_events": recs, "launch_context": lctx})
                rt.on_op_logged(s_name, 1)
                ev_disp = s_comm.record_event()
        self.assertEqual(rt.current_stream().name, "main")
        self.assertEqual(rows[1]["stream"], "comm")
        self.assertEqual(rows[1]["stream_priority"], -1)
        self.assertEqual(rows[1]["wait_events"], ["ev_route_done"])
        self.assertEqual(rows[1]["launch_context"], "ep_dispatch")
        self.assertIn(ev_disp.name, rows[1]["record_events"])

        # Test wait_stream & direct `with stream:` context manager
        with s_alt:
            self.assertEqual(rt.current_stream().name, "alt_shared")
            s_alt.wait_stream(s_comm)
            _, _, waits_alt, _, _ = rt.consume_op_sync_state()
            self.assertTrue(any(w.startswith("ev_sync_comm_to_alt_shared") for w in waits_alt))
        self.assertEqual(rt.current_stream().name, "main")

    def test_build_stream_event_graph_shared_expert_alt_stream(self) -> None:
        seg = build_stream_event_graph(
            _sample_moe_rows(),
            shared_expert_alt_stream=True,
            tbo_enabled=False,
            sbo_enabled=True,
            pd_kv_layer_push=False,
        )
        self.assertEqual(seg["schema"], "hsim.stream_event_graph.v1")
        self.assertEqual(seg["source"], "symbolic_tracer_stream_intercept")
        stream_names = {s["name"] for s in seg["streams"]}
        self.assertTrue({"main", "comm", "alt_shared"}.issubset(stream_names))
        self.assertTrue(seg["overlap_summary"]["shared_expert_alt_stream"])
        self.assertTrue(seg["overlap_summary"]["sbo_enabled"])
        self.assertFalse(seg["overlap_summary"]["tbo_enabled"])
        self.assertFalse(seg["overlap_summary"]["pd_kv_layer_push"])

        by_id = {n["kernel_id"]: n for n in seg["nodes"]}
        self.assertEqual(by_id["moe_dispatch"]["stream"], "comm")
        self.assertEqual(by_id["moe_dispatch"]["role"], "comm")
        self.assertEqual(by_id["shared_expert_mlp"]["stream"], "alt_shared")
        self.assertEqual(by_id["shared_expert_mlp"]["role"], "compute")

        # Verify exact required event edges
        self.assertIn("ev_route_done", by_id["router_topk"]["record_events"])
        self.assertIn("ev_shared_start", by_id["router_topk"]["record_events"])
        self.assertIn("ev_route_done", by_id["moe_dispatch"]["wait_events"])
        self.assertIn("ev_shared_start", by_id["shared_expert_mlp"]["wait_events"])
        self.assertIn("ev_disp_done", by_id["moe_dispatch"]["record_events"])
        self.assertIn("ev_disp_done", by_id["moe_fmoe"]["wait_events"])
        self.assertIn("ev_shared_done", by_id["shared_expert_mlp"]["record_events"])
        self.assertIn("ev_shared_done", by_id["residual_add_norm"]["wait_events"])

        pairs = {(p["a"], p["b"]) for p in seg["concurrent_pairs"]}
        self.assertIn(("shared_expert_mlp", "moe_dispatch"), pairs)
        self.assertIn(("shared_expert_mlp", "moe_fmoe"), pairs)
        self.assertIn(("shared_expert_mlp", "moe_combine"), pairs)
        self.assertTrue(seg["dag_acyclic"])
        self.assertTrue(_check_dag_acyclic(seg))

    def test_build_stream_event_graph_tbo_and_pd_kv_layer_push(self) -> None:
        seg_tbo = build_stream_event_graph(
            _sample_moe_rows(),
            tbo_enabled=True,
            shared_expert_alt_stream=True,
            pd_kv_layer_push=True,
        )
        self.assertTrue(seg_tbo["overlap_summary"]["tbo_enabled"])
        self.assertTrue(seg_tbo["overlap_summary"]["pd_kv_layer_push"])
        stream_names = {s["name"] for s in seg_tbo["streams"]}
        self.assertTrue({"main", "comm", "alt_shared", "kv_xfer"}.issubset(stream_names))
        by_id = {n["kernel_id"]: n for n in seg_tbo["nodes"]}
        self.assertIn("tbo_mb0_dispatch", by_id)
        self.assertIn("tbo_mb1_dispatch", by_id)
        self.assertEqual(by_id["kv_push_sdma"]["stream"], "kv_xfer")
        self.assertEqual(by_id["kv_push_sdma"]["vc"], "bulk")
        self.assertGreater(len(seg_tbo["concurrent_pairs"]), 0)
        self.assertTrue(seg_tbo["dag_acyclic"])
        self.assertTrue(_check_dag_acyclic(seg_tbo))

        seg_kv = build_stream_event_graph(_sample_moe_rows(), pd_kv_layer_push=True)
        self.assertTrue(seg_kv["overlap_summary"]["pd_kv_layer_push"])
        kv_by_id = {n["kernel_id"]: n for n in seg_kv["nodes"]}
        self.assertIn("ev_kv_ready_L", kv_by_id["qkv_mla_attn"]["record_events"])
        self.assertIn("ev_kv_ready_L", kv_by_id["kv_push_sdma"]["wait_events"])
        self.assertEqual(kv_by_id["kv_push_sdma"]["vc"], "bulk")
        self.assertTrue(seg_kv["dag_acyclic"])
        self.assertTrue(_check_dag_acyclic(seg_kv))

    def test_extract_graph_capture_and_jit_synthetic_tar_no_eval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sentinel = os.path.join(td, "pwned.txt")
            tar_path = os.path.join(td, "synthetic_sglang.tar.gz")
            runner_code = (
                "import triton\n"
                "import triton.language as tl\n"
                "DEFAULT_CAPTURE_MODE = 'full_decode_only'\n"
                f"open({sentinel!r}, 'w').write('should_never_run')\n"
                "def _get_capture_bs(max_bs=64):\n"
                "    capture_bs = [1, 2, 4, 8]\n"
                "    capture_bs += list(range(16, max_bs + 1, 16))\n"
                "    return capture_bs\n"
                "@triton.jit\n"
                "def fused_mla_kernel(x_ptr):\n"
                "    pass\n"
            )
            server_args_code = (
                "class ServerArgs:\n"
                "    capture_mode: str = 'full_decode_only'\n"
                "    enable_aiter_allreduce_fusion: bool = True\n"
                "    cuda_graph_bs = [1, 2, 4, 8, 12, 16, 24, 32]\n"
                "    # fused_qkv_a_proj_with_mqa / SGLANG_ROCM_FUSED_DECODE_MLA\n"
                "    FLAG_ROPE = 'SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION'\n"
            )
            _make_synthetic_sglang_tar(tar_path, {
                "cuda_graph_runner.py": runner_code,
                "server_args.py": server_args_code,
            })

            res = extract_graph_capture_and_jit(tar_path)
            self.assertFalse(os.path.exists(sentinel), "AST extractor must NEVER execute source!")
            self.assertTrue(res["source_available"])
            self.assertEqual(res["capture_mode"], "full_decode_only")
            self.assertEqual(res["pad_strategy"], "pad_to_next_bucket")
            self.assertEqual(res["capture_buckets"], [1, 2, 4, 8, 12, 16, 24, 32, 48, 64])
            self.assertTrue(res["fusion_passes"]["fused_qkv_a_proj_with_mqa"])
            self.assertTrue(res["fusion_passes"]["fused_decode_mla"])
            self.assertTrue(res["fusion_passes"]["fused_mla_rope"])
            self.assertTrue(res["fusion_passes"]["aiter_allreduce_fusion"])
            jit_names = {j["name"] for j in res["jit_inventory"]}
            self.assertIn("fused_mla_kernel", jit_names)
            self.assertIsNone(res["disclosure"])

            # Missing source returns clean default with disclosure metadata
            miss = extract_graph_capture_and_jit(os.path.join(td, "does_not_exist.tar.gz"))
            self.assertFalse(miss["source_available"])
            self.assertEqual(miss["capture_buckets"], [])
            self.assertEqual(miss["disclosure"]["code"], "l3.graph_capture_source_unavailable")

    def test_propagation_into_image_graph_and_framework_bundle(self) -> None:
        from modules.framework_graph.tests.test_image_graph import _MODEL, _RT, _c, _plans_for_tests

        plans = _plans_for_tests()
        plans["DeepseekMLARocmForwardMixin.forward_absorb_rocm_prepare"] = [
            _c("get_attn_tp_context().fetch_qkv_latent", 101),
            _c("fused_qk_rmsnorm_bf16", 102),
            _c("self.q_b_proj", 103),
            _c("rocm_absorb_q_bmm", 104),
            _c("self.rotary_emb", 105),
        ]
        plans["DeepseekMLARocmForwardMixin.forward_absorb_rocm_core"] = [
            _c("self.attn_mqa", 201),
            _c("rocm_absorb_v_bmm", 202),
            _c("self.o_proj", 203),
        ]
        seg = build_stream_event_graph(_sample_moe_rows(), shared_expert_alt_stream=True)
        gcj = {
            "capture_mode": "full_decode_only",
            "capture_buckets": [1, 2, 4, 8, 16, 32],
            "pad_strategy": "pad_to_next_bucket",
            "fusion_passes": {
                "fused_qkv_a_proj_with_mqa": True,
                "fused_decode_mla": False,
                "fused_mla_rope": True,
                "aiter_allreduce_fusion": False,
            },
            "jit_inventory": [],
        }
        g = build_image_execution_graph(
            model_spec=dict(_MODEL),
            profile={
                "framework": "sglang", "use_aiter": True, "fused_decode_mla": False,
                "moe_a2a_backend": "mori", "aiter_fmoe_2stage": True,
            },
            runtime_probe=dict(_RT),
            deepseek_exec_info={
                "call_plans": plans,
                "call_plan_files": {},
                "files": [],
                "stream_event_graph": seg,
                "graph_capture_and_jit": gcj,
            },
            parallel="ep8",
            gfx_arch="gfx942",
        )
        self.assertIsNotNone(g)
        self.assertEqual(g["stream_event_graph"]["schema"], "hsim.stream_event_graph.v1")
        self.assertEqual(g["graph_capture_and_jit"]["capture_buckets"], [1, 2, 4, 8, 16, 32])

        if os.path.isfile(SAMPLE_SRC):
            old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
            try:
                bundle = build_framework_bundle(
                    mode="cycle",
                    model="deepseek-r1-671b",
                    gpu="mi300x",
                    parallel="ep8",
                    sglang_src=SAMPLE_SRC,
                    l4_context={
                        "batch_tokens": 32,
                        "capture": True,
                        "fused_decode_mla": False,
                        "shared_expert_alt_stream": True,
                        "pd_kv_layer_push": True,
                    },
                )
            finally:
                if old_cat is not None:
                    os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
            eg = bundle.execution_graph
            self.assertIn("stream_event_graph", eg)
            self.assertIn("graph_capture_and_jit", eg)
            self.assertEqual(eg["stream_event_graph"]["schema"], "hsim.stream_event_graph.v1")
            self.assertTrue(eg["stream_event_graph"]["dag_acyclic"])
            self.assertTrue(_check_dag_acyclic(eg["stream_event_graph"]))
            self.assertTrue(eg["stream_event_graph"]["overlap_summary"]["shared_expert_alt_stream"])
            self.assertTrue(eg["stream_event_graph"]["overlap_summary"]["pd_kv_layer_push"])
            self.assertTrue(bundle.provenance.get("has_stream_event_graph"))
            self.assertIn("stream_event_graph", bundle.framework_profile)
            self.assertIn("graph_capture_and_jit", bundle.framework_profile)

            # Verify direct call also preserves exact schema
            sg = build_symbolic_execution_graph(
                SAMPLE_SRC,
                model_spec=dict(bundle.model_spec),
                profile=dict(bundle.framework_profile),
                parallel="ep8",
                gfx_arch="gfx942",
                l4_context={"batch_tokens": 32, "shared_expert_alt_stream": False},
            )
            self.assertIn("stream_event_graph", sg)
            self.assertIn("graph_capture_and_jit", sg)


if __name__ == "__main__":
    unittest.main()
