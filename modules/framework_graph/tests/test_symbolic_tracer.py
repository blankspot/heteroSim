"""Tests for L3 SGLang symbolic execution tracer integrated with L4 inputs."""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
import unittest

from modules.framework_graph.src.image_graph import build_image_execution_graph
from modules.framework_graph.src.pipeline import build_framework_bundle
from modules.framework_graph.src.symbolic_tracer import write_symbolic_trace_csv
from modules.kernel_isa import create_operator_oracle
from modules.serving.src.step_oracle import HeteroSimStepOracle
from orchestrator.cli import _add_common_pipeline_args, _build_cfg_from_args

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
REF_EP8_CSV = os.path.join(REPO_ROOT, "import_image", "ops_ep8.csv")


class TestSymbolicTracer(unittest.TestCase):
    def test_ep8_symbolic_trace_matches_reference_ops_and_shapes(self) -> None:
        if not os.path.isfile(SAMPLE_SRC) or not os.path.isfile(REF_EP8_CSV):
            self.skipTest("import_image/full_src.tar.gz or ops_ep8.csv not present")
        old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        try:
            bundle = build_framework_bundle(
                mode="cycle",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                sglang_src=SAMPLE_SRC,
                l4_context={"batch_tokens": 32, "capture": True, "fused_decode_mla": False},
            )
        finally:
            if old_cat is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat

        self.assertEqual(bundle.provenance.get("graph_method"), "image_source_symbolic_exec")
        self.assertEqual(bundle.provenance.get("graph_structure"), "image_source_dag")
        eg = bundle.execution_graph
        sym = (eg.get("image_graph") or {}).get("symbolic_trace") or {}
        raw_rows = sym.get("raw_rows") or []

        with open(REF_EP8_CSV, "r", encoding="utf-8-sig") as f:
            ref_rows = list(csv.DictReader(f))
        self.assertEqual(len(raw_rows), len(ref_rows))
        self.assertEqual([r["op"] for r in raw_rows], [r["op"] for r in ref_rows])
        self.assertEqual([r["inputs"] for r in raw_rows], [r["inputs"] for r in ref_rows])

        dense = eg.get("dense_layer_ops") or []
        dense_by_name = {o["name"]: o for o in dense}
        self.assertIn("fused_qkv_a_proj_with_mqa", dense_by_name)
        self.assertIn("dense_dp_allgather", dense_by_name)
        self.assertIn("dense_tp_reduce_scatter", dense_by_name)
        self.assertEqual(dense_by_name["dense_gate_up_proj"]["params"]["N"], 4608)
        self.assertEqual(dense_by_name["dense_gate_up_proj"]["params"]["K"], 7168)
        self.assertEqual(dense_by_name["dense_gate_up_proj"]["params"]["m_multiplier"], 8.0)
        self.assertEqual(dense_by_name["mla_w_vc_bmm"]["params"]["precision"], "bf16")

        moe = eg.get("moe_layer_ops") or []
        moe_by_name = {o["name"]: o for o in moe}
        self.assertEqual(moe_by_name["mori_ep_dispatch_a2a"]["params"]["precision"], "fp8")
        self.assertEqual(moe_by_name["mori_ep_combine_a2a"]["params"]["mori_quant"], "bf16")
        self.assertEqual(moe_by_name["aiter_fmoe_fp8_stage1"]["params"]["experts_per_gpu"], 32)
        self.assertIn("aiter_fmoe_fp8_stage2", moe_by_name)

        disc_codes = {
            e.get("code") for e in ((bundle.provenance.get("execution_disclosures") or {}).get("entries") or [])
        }
        self.assertIn("l3.image_symbolic_execution", disc_codes)

    def test_l4_parameter_sensitivity_batch_dense_tp_ep1_capture(self) -> None:
        if not os.path.isfile(SAMPLE_SRC):
            self.skipTest("import_image/full_src.tar.gz not present")
        old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        from modules.framework_graph.src.symbolic_tracer import build_symbolic_execution_graph

        try:
            b64 = build_framework_bundle(
                mode="cycle",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                sglang_src=SAMPLE_SRC,
                l4_context={"batch_tokens": 64, "moe_dense_tp_size": 1, "capture": False, "fused_decode_mla": False},
            )
        finally:
            if old_cat is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat

        eg_ep1 = build_symbolic_execution_graph(
            SAMPLE_SRC,
            model_spec=dict(b64.model_spec),
            profile=dict(b64.framework_profile),
            parallel="ep1",
            gfx_arch="gfx942",
            topology={"parallel": "ep1", "ep_size": 1, "tp_size": 1, "attn_tp_size": 1, "dp_size": 1, "enable_dp_attention": False},
            l4_context={"batch_tokens": 16, "capture": True, "fused_decode_mla": False},
        )

        d64 = b64.execution_graph["dense_layer_ops"]
        d64_names = [o["name"] for o in d64]
        self.assertNotIn("dense_dp_allgather", d64_names)
        self.assertNotIn("dense_tp_reduce_scatter", d64_names)
        gu = next(o for o in d64 if o["name"] == "dense_gate_up_proj")
        self.assertEqual(gu["params"]["N"], 36864)
        self.assertEqual(gu["params"]["m_multiplier"], 1.0)
        rows64 = b64.execution_graph["image_graph"]["symbolic_trace"]["raw_rows"]
        self.assertTrue(any("64x7168" in r["inputs"] for r in rows64))
        l4_in = b64.execution_graph["image_graph"]["symbolic_trace"]["l4_inputs"]
        self.assertFalse(l4_in["capture"])
        self.assertEqual(l4_in["batch"], 64)

        m_ep1 = eg_ep1["moe_layer_ops"]
        m_ep1_names = [o["name"] for o in m_ep1]
        self.assertNotIn("mori_ep_dispatch_a2a", m_ep1_names)
        self.assertNotIn("mori_ep_combine_a2a", m_ep1_names)
        self.assertNotIn("shared_expert_gate_up_proj", m_ep1_names)
        rows_ep1 = eg_ep1["image_graph"]["symbolic_trace"]["raw_rows"]
        self.assertTrue(any("16x7168" in r["inputs"] for r in rows_ep1))

    def test_l4_step_oracle_consumes_symbolic_execution_graph(self) -> None:
        if not os.path.isfile(SAMPLE_SRC):
            self.skipTest("import_image/full_src.tar.gz not present")
        old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        try:
            bundle = build_framework_bundle(
                mode="fast",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="ep8",
                sglang_src=SAMPLE_SRC,
                l4_context={"batch_tokens": 32, "capture": True, "fused_decode_mla": False},
            )
        finally:
            if old_cat is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
        from modules.kernel_isa import get_gpu_config

        cache = create_operator_oracle(mode="fast", microarch_mode="fast")
        gpu_cfg = get_gpu_config("mi300x", eff_gpus=8)
        oracle = HeteroSimStepOracle(
            cache, bundle.model_spec, gpu_cfg, bundle.framework_profile,
            parallel="ep8", exec_graph=bundle.execution_graph,
        )
        res = oracle.eval_step(256, 32, 0, 0, 1024, 0)
        self.assertGreater(res["step_ms"], 0.0)
        self.assertGreater(res["gpu_ms"], 0.0)
        self.assertGreater(res["comm_ms"], 0.0)

    def test_ast_image_graph_unfused_mla_includes_fused_qkv_a_proj(self) -> None:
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
        g = build_image_execution_graph(
            model_spec=dict(_MODEL),
            profile={
                "framework": "sglang", "use_aiter": True, "fused_decode_mla": False,
                "moe_a2a_backend": "mori", "aiter_fmoe_2stage": True,
            },
            runtime_probe=dict(_RT),
            deepseek_exec_info={"call_plans": plans, "call_plan_files": {}, "files": []},
            parallel="ep8",
            gfx_arch="gfx942",
        )
        self.assertIsNotNone(g)
        dense_names = [o["name"] for o in g["dense_layer_ops"]]
        self.assertIn("fused_qkv_a_proj_with_mqa", dense_names)
        self.assertLess(dense_names.index("fused_qkv_a_proj_with_mqa"), dense_names.index("q_a_layernorm"))

    def test_orchestrator_cli_sglang_src_and_csv_export(self) -> None:
        p = argparse.ArgumentParser()
        _add_common_pipeline_args(p)
        args = p.parse_args(["--sglang-src", "path/to/src.tar.gz"])
        cfg = _build_cfg_from_args(args)
        self.assertEqual(cfg.sglang_src, "path/to/src.tar.gz")

        with tempfile.TemporaryDirectory() as td:
            out_csv = os.path.join(td, "sym.csv")
            write_symbolic_trace_csv([
                {"seq": 1, "module": "layer0/input_layernorm", "kind": "kernel",
                 "op": "aiter.rmsnorm2d_fwd", "inputs": "32x7168:bf16",
                 "outputs": "32x7168:bf16", "source": "layernorm.py:724"},
            ], out_csv)
            with open(out_csv, "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)

    def test_all_four_phases_decode_prefill_tail_mtp_execute_symbolically(self) -> None:
        if not os.path.isfile(SAMPLE_SRC):
            self.skipTest("catalog dryrun/sglang_srt_src.tar.gz not present")
        old_cat = os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
        try:
            bundle = build_framework_bundle(
                mode="cycle",
                model="deepseek-r1-671b",
                gpu="mi300x",
                parallel="dp8ep8",
                sglang_src=SAMPLE_SRC,
                launch_cmd="--moe-a2a-backend mori",
            )
        finally:
            if old_cat is not None:
                os.environ["HSIM_IMAGE_CATALOG_DIR"] = old_cat
        eg = bundle.execution_graph
        sym = (eg.get("image_graph") or {}).get("symbolic_trace") or {}
        self.assertEqual(
            sym.get("phase_methods"),
            {"decode": "symbolic_exec", "prefill": "symbolic_exec", "tail": "symbolic_exec", "mtp": "symbolic_exec"},
        )
        self.assertEqual(sym.get("phase_trace_errors"), {})
        for lk in ("dense_layer_ops", "moe_layer_ops", "prefill_dense_layer_ops", "prefill_moe_layer_ops", "tail_ops", "mtp_draft_ops"):
            ops = eg.get(lk) or []
            self.assertGreater(len(ops), 0, f"{lk} empty")
            self.assertTrue(all(o.get("symbolic_trace_seq") for o in ops), f"{lk} has non-symbolic ops")
        pf_attn = next(o for o in eg["prefill_moe_layer_ops"] if o["name"] == "mla_core_attention")
        self.assertEqual(pf_attn["co_role"], "fmha_prefill")
        self.assertEqual(pf_attn["params"]["qk_head_dim"], 192)
        self.assertEqual(pf_attn["params"]["v_dim"], 128)
        self.assertIn("flash_attn_varlen_func", (pf_attn.get("image_source") or {}).get("call", ""))
        mtp_names = [o["name"] for o in eg["mtp_draft_ops"]]
        for req in ("mtp_embed_tokens", "mtp_enorm", "mtp_hnorm", "mtp_eh_proj", "mtp_decoder_layer_proxy", "mtp_shared_head_norm", "mtp_shared_head_lm_head"):
            self.assertIn(req, mtp_names)
        tail_names = [o["name"] for o in eg["tail_ops"]]
        for req in ("final_rmsnorm", "lm_head_proj", "sampler_verify"):
            self.assertIn(req, tail_names)


if __name__ == "__main__":
    unittest.main()
