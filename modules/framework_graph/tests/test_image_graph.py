"""Unit tests for image-source execution graph extraction (SGLang DeepSeek path).

The graph structure/order must come from the image's SGLang source call plans and
runtime flags; these tests verify the branch resolution for the active paths
(decode fused MLA, prefill MHA ROCm, MoE a2a/normal/megamoe + shared-expert fusion).
"""
from __future__ import annotations

import os
import tempfile
import unittest

from modules.framework_graph.src.image_graph import (
    build_image_execution_graph,
    extract_source_graph_plans,
    is_image_graph,
)


def _c(name: str, line: int = 1):
    return {"call": name, "line": line}


def _plans_for_tests():
    return {
        "DeepseekV2DecoderLayer.forward": [
            _c("self.layer_communicator.prepare_attn_and_capture_last_layer_outputs", 10),
            _c("self.self_attn", 20),
            _c("self.layer_communicator.prepare_mlp", 30),
            _c("self.mlp", 40),
            _c("self.layer_communicator.postprocess_layer", 50),
        ],
        "DeepseekMLAFusedRopeRocmForwardMixin.forward_absorb_fused_mla_rope_prepare": [
            _c("self.fused_qkv_a_proj_with_mqa", 11),
            _c("self.q_a_layernorm", 12),
            _c("self.q_b_proj", 13),
            _c("self.w_kc.to", 14),
            _c("self.kv_a_layernorm", 15),
            _c("self.rotary_emb", 16),  # only taken when rope fusion disabled
        ],
        "DeepseekMLAFusedRopeRocmForwardMixin.forward_absorb_fused_mla_rope_core": [
            _c("decode_attention_fwd_grouped_rope", 21),
            _c("self.w_vc.to", 22),
            _c("self.o_proj", 23),
        ],
        "DeepseekMHARocmForwardMixin.forward_normal_rocm_prepare": [
            _c("get_attn_tp_context().fetch_qkv_latent", 31),
            _c("self.q_a_layernorm", 32),
            _c("self.q_b_proj", 33),
            _c("self.kv_a_layernorm", 34),
            _c("self.rotary_emb", 35),
            _c("self._set_mla_kv_buffer_rocm", 36),
            _c("self.kv_b_proj", 37),
        ],
        "DeepseekMHAForwardMixin.forward_normal_core": [
            _c("self.attn_mha", 41),
            _c("self.o_proj", 42),
        ],
        "DeepseekV2AttentionMLA.prepare_qkv_latent": [
            _c("self.fused_qkv_a_proj_with_mqa", 51),
        ],
        "DeepseekV2MLP.forward": [
            _c("self.gate_up_proj", 61),
            _c("self.act_fn", 62),
            _c("self.down_proj", 63),
        ],
        "DeepseekV2MoE.forward_deepep": [
            _c("self.gate", 71),
            _c("self._forward_shared_experts", 72),
            _c("self.topk", 73),
            _c("self.experts", 74),
            _c("tensor_model_parallel_all_reduce", 75),
        ],
        "DeepseekV2MoE.forward_normal": [
            _c("self._forward_shared_experts", 81),
            _c("self.gate", 82),
            _c("self.topk", 83),
            _c("self.experts", 84),
            _c("tensor_model_parallel_all_reduce", 85),
        ],
        "module.forward_mega_moe": [
            _c("moe._forward_shared_experts", 91),
            _c("_run_mega_routed", 92),
        ],
        "module._run_mega_routed": [
            _c("moe.gate", 93),
            _c("moe.topk", 94),
            _c("deep_gemm.mega_moe_pre_dispatch", 95),
            _c("deep_gemm.mega_moe", 96),
        ],
        "LayerCommunicator.prepare_attn": [_c("self.input_layernorm", 101)],
        "LayerCommunicator.prepare_mlp": [_c("self.post_attention_layernorm", 102)],
        "DeepseekV2Model.forward": [_c("self.norm", 103)],
        "DeepseekV2ForCausalLM.forward": [_c("self.logits_processor", 104)],
    }


_MODEL = {
    "name": "DeepSeek-R1 671B", "attn_type": "mla", "num_layers": 61, "dense_layers": 3, "moe_layers": 58,
    "H": 7168, "n_heads": 128, "n_kv_heads": 128, "head_dim": 128,
    "q_lora": 1536, "kv_lora": 512, "qk_nope": 128, "qk_rope": 64, "v_dim": 128, "kv_compressed": 576,
    "dense_inter": 18432, "moe_inter": 2048, "n_routed": 256, "topk": 8, "n_shared": 1, "vocab": 129280,
    "weight_bytes_per_param": 1.0, "weight_precision": "fp8", "attn_precision": "fp8",
    "moe_precision": "fp8", "kv_dtype_bytes": 1.0,
}
_RT = {
    "framework": "sglang", "image_ref": "lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915",
    "image_digest": "sha256:test", "versions": {"sglang": "0.5.19.dev20260915+g1895cabfa8"},
    "env_vars": {"SGLANG_USE_AITER": "1", "SGLANG_ROCM_FUSED_DECODE_MLA": "1"},
    "server_args": {"attention_backend": None, "moe_a2a_backend": "none"},
}


def _build(parallel: str, a2a: str, extra_profile=None):
    profile = {
        "framework": "sglang", "use_aiter": True, "fused_decode_mla": True,
        "moe_a2a_backend": a2a, "aiter_fmoe_2stage": True,
    }
    if extra_profile:
        profile.update(extra_profile)
    return build_image_execution_graph(
        model_spec=_MODEL, profile=profile, runtime_probe=_RT,
        deepseek_exec_info={"call_plans": _plans_for_tests(), "call_plan_files": {}, "files": []},
        parallel=parallel, gfx_arch="gfx942",
    )


class TestImageGraph(unittest.TestCase):
    def test_extract_source_graph_plans_from_source_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "models", "deepseek_v2.py")
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            with open(mp, "w", encoding="utf-8") as f:
                f.write(
                    "class DeepseekV2MLP:\n"
                    "    def forward(self, x):\n"
                    "        g = self.gate_up_proj(x)\n"
                    "        a = self.act_fn(g)\n"
                    "        return self.down_proj(a)\n"
                    "class DeepseekV2MoE:\n"
                    "    def forward_deepep(self, x):\n"
                    "        r = self.gate(x)\n"
                    "        t = self.topk(x)\n"
                    "        return self.experts(x)\n"
                )
            facts = extract_source_graph_plans(td)
        self.assertTrue(facts["available"])
        self.assertIn("DeepseekV2MLP.forward", facts["call_plans"])
        calls = [c["call"] for c in facts["call_plans"]["DeepseekV2MLP.forward"]]
        self.assertEqual(calls, ["self.gate_up_proj", "self.act_fn", "self.down_proj"])
        self.assertEqual(facts["call_plan_files"]["DeepseekV2MoE.forward_deepep"], "models/deepseek_v2.py")

    def test_ep8_mori_decode_matches_image_source_path(self) -> None:
        g = _build("ep8", "mori")
        self.assertTrue(is_image_graph(g))
        dense = [o["name"] for o in g["dense_layer_ops"]]
        moe = [o["name"] for o in g["moe_layer_ops"]]
        # Decode fused-rope ROCm MLA path; fused qkv_a projection + q_a/kv_a layernorm,
        # bmm absorb ops, rope fused into attention (no separate rotary_emb).
        self.assertEqual(
            dense[:10],
            ["input_rmsnorm_fp8_quant", "fused_qkv_a_proj_with_mqa", "q_a_layernorm", "q_b_proj",
             "mla_w_kc_bmm", "kv_a_layernorm", "mla_core_attention", "mla_w_vc_bmm", "o_proj",
             "post_attn_rmsnorm_fp8_quant"],
        )
        self.assertNotIn("rotary_emb", dense)
        self.assertNotIn("attn_tp_allreduce", dense)
        # EP8/mori -> forward_deepep, DeepEP-class disables shared-expert fusion -> separate
        # shared experts before topk; dispatch precedes fmoe and combine follows it.
        self.assertEqual(
            moe[10:],
            ["moe_router_gemm", "shared_expert_gate_up_proj", "shared_expert_act_swiglu",
             "shared_expert_down_proj", "aiter_biased_grouped_topk", "mori_ep_dispatch_a2a",
             "aiter_fmoe_fp8_stage1", "aiter_fmoe_fp8_stage2", "mori_ep_combine_a2a"],
        )
        self.assertNotIn("moe_tp_allreduce", moe)
        # Prefill variant uses MHA ROCm path with prepare_qkv_latent fused projection.
        pf = [o["name"] for o in g["prefill_dense_layer_ops"]]
        self.assertEqual(pf[:9], [
            "input_rmsnorm_fp8_quant", "fused_qkv_a_proj_with_mqa", "q_a_layernorm", "q_b_proj",
            "kv_a_layernorm", "rotary_emb", "kv_cache_append", "kv_b_proj", "mla_core_attention",
        ])
        decisions = {d["branch"]: d["resolved"] for d in g["image_graph"]["branch_decisions"]}
        self.assertEqual(decisions["attention.decode"], "MLA_FUSED_ROPE_ROCM")
        self.assertEqual(decisions["moe.forward"], "forward_deepep")
        self.assertEqual(decisions["moe.shared_expert_fusion"], "separate")

    def test_tp8_normal_moe_fuses_shared_experts_and_adds_allreduce(self) -> None:
        g = _build("tp8", "none")
        dense = [o["name"] for o in g["dense_layer_ops"]]
        moe = [o["name"] for o in g["moe_layer_ops"]]
        self.assertIn("attn_tp_allreduce", dense)
        self.assertIn("ffn_tp_allreduce", dense)
        # non-a2a backend -> forward_normal, shared expert fused into MoE kernel (no separate ops)
        self.assertFalse(any(n.startswith("shared_expert") for n in moe))
        self.assertEqual(moe[11:], [
            "moe_router_gemm", "aiter_biased_grouped_topk", "aiter_fmoe_fp8_stage1",
            "aiter_fmoe_fp8_stage2", "moe_tp_allreduce",
        ])
        self.assertIn("attn_tp_allreduce", moe)
        decisions = {d["branch"]: d["resolved"] for d in g["image_graph"]["branch_decisions"]}
        self.assertEqual(decisions["moe.forward"], "forward_normal")
        self.assertEqual(decisions["moe.shared_expert_fusion"], "fused_into_moe_kernel")

    def test_megamoe_selects_flydsl_dispatch_combine(self) -> None:
        g = _build("ep8", "megamoe")
        moe = [o["name"] for o in g["moe_layer_ops"]]
        self.assertIn("flydsl_ep_dispatch_a2a", moe)
        self.assertIn("flydsl_ep_combine_a2a", moe)
        self.assertFalse(any(n.startswith("shared_expert") for n in moe))
        decisions = {d["branch"]: d["resolved"] for d in g["image_graph"]["branch_decisions"]}
        self.assertEqual(decisions["moe.forward"], "forward_mega_moe")

    def test_missing_source_plans_returns_none_not_rule_preset(self) -> None:
        g = build_image_execution_graph(
            model_spec=_MODEL, profile={"moe_a2a_backend": "mori"}, runtime_probe=_RT,
            deepseek_exec_info={}, parallel="ep8", gfx_arch="gfx942",
        )
        self.assertIsNone(g)

    def test_framework_pipeline_uses_image_source_graph_from_catalog_dryrun(self) -> None:
        import json
        from modules.framework_graph.src.pipeline import build_framework_bundle

        with tempfile.TemporaryDirectory() as td:
            dry = os.path.join(td, "dryrun")
            os.makedirs(dry, exist_ok=True)
            with open(os.path.join(dry, "framework_profile.json"), "w", encoding="utf-8") as f:
                json.dump({"framework": "sglang", "use_aiter": True, "fused_decode_mla": True,
                           "moe_a2a_backend": "none"}, f)
            with open(os.path.join(dry, "runtime_probe.json"), "w", encoding="utf-8") as f:
                json.dump(_RT, f)
            with open(os.path.join(dry, "deepseek_exec_info.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": "hsim.deepseek_exec_info.v1",
                           "call_plans": _plans_for_tests(), "call_plan_files": {},
                           "source_files": ["models/deepseek_v2.py"],
                           "sim_overrides": {"moe_a2a_backend": "none"}}, f)
            with open(os.path.join(dry, "dryrun_pack.json"), "w", encoding="utf-8") as f:
                json.dump({"schema": "hsim.dryrun_pack.v1"}, f)
            old = os.environ.get("HSIM_IMAGE_CATALOG_DIR")
            os.environ["HSIM_IMAGE_CATALOG_DIR"] = td
            try:
                bundle = build_framework_bundle(
                    mode="fast", model="deepseek-r1-671b", gpu="mi300x", parallel="ep8",
                    launch_cmd="--moe-a2a-backend mori",
                )
            finally:
                if old is None:
                    os.environ.pop("HSIM_IMAGE_CATALOG_DIR", None)
                else:
                    os.environ["HSIM_IMAGE_CATALOG_DIR"] = old
        self.assertEqual(bundle.graph_source, "image_source")
        self.assertEqual(bundle.provenance.get("graph_method"), "image_source_ast")
        ev = bundle.execution_graph
        self.assertEqual(ev.get("graph_structure"), "image_source_dag")
        dense = [o["name"] for o in ev.get("dense_layer_ops", [])]
        moe = [o["name"] for o in ev.get("moe_layer_ops", [])]
        self.assertIn("fused_qkv_a_proj_with_mqa", dense)
        self.assertNotIn("q_a_proj", dense)  # legacy rule preset op replaced by image path
        self.assertIn("mori_ep_dispatch_a2a", moe)
        self.assertLess(moe.index("mori_ep_dispatch_a2a"), moe.index("aiter_fmoe_fp8_stage1"))
        self.assertLess(moe.index("aiter_fmoe_fp8_stage1"), moe.index("mori_ep_combine_a2a"))
        self.assertIn("prefill_dense_layer_ops", ev)
        self.assertEqual(ev.get("image_graph", {}).get("source_files"), ["models/deepseek_v2.py"])

    def test_dp_ep_comm_ops_use_mori_fallback_and_mtp_composite_flag(self) -> None:
        plans = _plans_for_tests()
        plans["DeepseekModelNextN.forward"] = [_c("self.enorm", 1), _c("self.eh_proj", 2), _c("self.decoder", 3), _c("self.shared_head", 4)]
        g = build_image_execution_graph(
            model_spec=_MODEL,
            profile={"framework": "sglang", "use_aiter": True, "fused_decode_mla": True, "moe_a2a_backend": "none", "use_mori": True},
            runtime_probe=_RT,
            deepseek_exec_info={"schema": "hsim.deepseek_exec_info.v1", "call_plans": plans, "call_plan_files": {}, "source_files": ["models/deepseek_v2.py"]},
            parallel="dp8ep8",
            gfx_arch="gfx942",
        )
        self.assertIsNotNone(g)
        pf_moe = [o["name"] for o in g["prefill_moe_layer_ops"]]
        self.assertIn("mori_ep_dispatch_a2a", pf_moe)
        self.assertIn("mori_ep_combine_a2a", pf_moe)
        dec_dense = [o["name"] for o in g["dense_layer_ops"]]
        pf_dense = [o["name"] for o in g["prefill_dense_layer_ops"]]
        self.assertIn("dense_dp_allgather", dec_dense)
        self.assertIn("dense_tp_reduce_scatter", dec_dense)
        self.assertIn("dense_dp_allgather", pf_dense)
        self.assertIn("dense_tp_reduce_scatter", pf_dense)
        mtp_proxy = next(o for o in g["mtp_draft_ops"] if o["name"] == "mtp_decoder_layer_proxy")
        self.assertTrue(mtp_proxy.get("is_composite_layer"))
        self.assertEqual(mtp_proxy.get("reuses_layer_kind"), "moe")
        pf_attn = next(o for o in g["prefill_moe_layer_ops"] if o["name"] == "mla_core_attention")
        self.assertEqual(pf_attn.get("co_role"), "fmha_prefill")


if __name__ == "__main__":
    unittest.main()
