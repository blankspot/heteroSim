#!/usr/bin/env python3
"""Standalone tests for Layer 3 (framework_graph): dual modes, profile audit, rootfs AST extraction."""
from __future__ import annotations

import os
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import FrameworkBundle
from modules.framework_graph import (
    analyze_framework_bundle,
    audit_all_profiles,
    build_framework_bundle,
    compare_framework_modes,
)


def test_profile_launch_audit():
    audit = audit_all_profiles()
    assert audit["total_profiles"] >= 7, f"Expected >=7 profiles, got {audit['total_profiles']}"
    assert audit["passed"], f"Profile audit failed: {audit}"
    print(f"PASS [profile_audit]: {audit['total_profiles']}/{audit['total_profiles']} profiles passed")


def test_dual_mode_bundle_and_hbm_topology():
    b_fast = build_framework_bundle(
        mode="fast",
        profile="vllm_mi300x_glm53_dp8ep8_v028",
        model="glm-5.3-fp8",
        gpu="mi300x",
        parallel="ep8",
    )
    b_cycle = build_framework_bundle(
        mode="cycle",
        profile="vllm_mi300x_glm53_dp8ep8_v028",
        model="glm-5.3-fp8",
        gpu="mi300x",
        parallel="ep8",
    )
    b_tp8 = build_framework_bundle(
        mode="fast",
        profile="vllm_mi300x_glm53_dp8ep8_v028",
        model="glm-5.3-fp8",
        gpu="mi300x",
        parallel="tp8",
    )

    assert b_fast.hbm_budget["total_cluster_kv_tokens"] > b_tp8.hbm_budget["total_cluster_kv_tokens"] * 5.0
    assert len(b_fast.execution_graph["moe_layer_ops"]) > 0
    assert b_cycle.provenance["extraction_method"] == "profile_plus_strict_launch_parse"

    analysis = analyze_framework_bundle(b_cycle)
    assert analysis["graph_summary"]["moe_layer_op_count"] > 0
    comp = compare_framework_modes(b_cycle, b_fast)
    # Do NOT assert that cycle/fast op counts are identical by design (Review H-02). Instead assert
    # the shared rule-DAG topology/contract and that provenance honestly labels the graph structure.
    assert comp["cycle_graph_ops"] > 0 and comp["fast_graph_ops"] > 0
    assert b_cycle.execution_graph["topology"] == b_fast.execution_graph["topology"]
    assert b_cycle.provenance.get("graph_structure") == "rule_spec_dag"
    assert b_fast.provenance.get("graph_structure") == "rule_spec_dag"
    assert not comp["profile_field_diffs"], f"H-01 profile drift between cycle/fast: {comp['profile_field_diffs']}"

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "bundle.json")
        b_cycle.to_json(p)
        loaded = FrameworkBundle.from_json(p)
        assert loaded.framework == b_cycle.framework and loaded.mode == "cycle"
    print(
        f"PASS [dual_mode_bundle]: EP8 KV={b_fast.hbm_budget['total_cluster_kv_tokens']:,} "
        f"vs TP8 KV={b_tp8.hbm_budget['total_cluster_kv_tokens']:,}"
    )


def test_rootfs_ast_extraction_cycle_mode():
    with tempfile.TemporaryDirectory() as td:
        sg_file = os.path.join(td, "sglang", "srt", "server_args.py")
        os.makedirs(os.path.dirname(sg_file), exist_ok=True)
        with open(sg_file, "w", encoding="utf-8") as f:
            f.write(
                "class ServerArgs:\n"
                "    page_size: int = 16\n"
                "    chunked_prefill_size: int = 8192\n"
                "    enable_mixed_chunk: bool = True\n"
                "    mem_fraction_static: float = 0.88\n"
            )
        b = build_framework_bundle(
            mode="cycle",
            from_rootfs=td,
            launch_cmd="SGLANG_ROCM_FUSED_DECODE_MLA=0 python3 -m sglang.launch_server --tp 4 --page-size 16",
            model="qwen3-235b-a22b",
            gpu="mi300x",
            parallel="tp4",
        )
        assert b.provenance["extraction_method"] == "rootfs_ast"
        assert b.framework_profile["kv_block_size"] == 16
        assert b.framework_profile["fused_decode_mla"] is False
    print("PASS [rootfs_ast_cycle]: extracted page_size=16, fused_decode_mla=False")




def test_review_regression_fixes():
    from modules.framework_graph.src.adapter import (
        FRAMEWORK_PROFILES,
        compute_model_hbm_budget,
        load_model_spec,
        resolve_parallel_topology,
    )

    # 1. Framework mechanism differentiation: SGLang (TBO, full_decode_only, 1 piece) vs vLLM V1 (serial/DBO off, piecewise, 2 pieces)
    assert FRAMEWORK_PROFILES["sglang"]["tbo_enabled"] is True
    assert FRAMEWORK_PROFILES["vllm"]["tbo_enabled"] is False
    assert FRAMEWORK_PROFILES["vllm"]["mori_overlap_mode"] == "serial"
    assert FRAMEWORK_PROFILES["vllm"]["graph_pieces_per_layer"] == 2
    assert FRAMEWORK_PROFILES["sglang"]["graph_pieces_per_layer"] == 1

    # 2. Orthogonal 3D topology: TP8+EP8 hybrid and DP2+TP4+EP8 + uppercase GPU name normalization
    m_ds = load_model_spec("deepseek-r1-671b")
    topo_hyb = resolve_parallel_topology("tp8_ep8", model=m_ds)
    assert topo_hyb["attn_tp_size"] == 8 and topo_hyb["ep_size"] == 8 and topo_hyb["dp_size"] == 1
    topo_3d = resolve_parallel_topology("dp2_tp4_ep8", model=m_ds)
    assert topo_3d["attn_tp_size"] == 4 and topo_3d["dp_size"] == 2 and topo_3d["ep_size"] == 8
    hbm_upper = compute_model_hbm_budget(m_ds, "MI355X", parallel="tp4", num_gpus=4)
    assert hbm_upper["hbm_usable_gb"] > 250.0 and hbm_upper["dp_ranks"] == 1

    # 3. vLLM disabled_custom_ops (-rms_norm, -quant_fp8) -> unfused norm+quant + piecewise eager_split on attention + bf16 gemm_role
    b_vllm = build_framework_bundle(
        mode="cycle",
        profile="vllm_mi355x_qwen3_235b_v0101",
        model="qwen3-235b-a22b",
        gpu="mi355x",
        parallel="tp8",
        precision="bf16",
    )
    moe_ops = b_vllm.execution_graph["moe_layer_ops"]
    names = [op["name"] for op in moe_ops]
    assert "input_rmsnorm" in names and "input_fp8_quant" in names, f"Expected unfused norm+quant, got {names[:4]}"
    attn_op = next(op for op in moe_ops if op["op_type"] == "gqa_attn")
    assert attn_op["graph_capture"] == "eager_split", "vLLM piecewise mode must mark attention as eager_split"
    assert attn_op.get("prefill_co_role") == "fmha_prefill", "Attention node should declare prefill FMHA role for Kernel Lock"
    gemm_roles = {op["co_role"] for op in moe_ops if op["op_type"] == "gemm"}
    assert gemm_roles == {"gemm_bf16"}, f"Expected gemm_bf16 role, got {gemm_roles}"
    ar_ops = [op for op in moe_ops if op["op_type"] == "comm_tp_allreduce"]
    assert all(op["params"].get("quick_reduce_quant") == "int4" for op in ar_ops)
    an_vllm = analyze_framework_bundle(b_vllm)
    assert an_vllm["graph_summary"]["dag_valid"] is True

    # 4. SGLang cycle mode: full_decode graph capture, MTP draft ops, kv_cache_dtype sync, bool flag false
    b_sg = build_framework_bundle(
        mode="cycle",
        profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="auto",
    )
    assert b_sg.execution_graph["topology"]["dp_size"] == 8 and b_sg.execution_graph["topology"]["ep_size"] == 8
    assert len(b_sg.execution_graph.get("mtp_draft_ops", [])) > 0
    assert b_sg.hbm_budget["draft_weights_per_gpu_gb"] > 0.0
    sg_attn = next(op for op in b_sg.execution_graph["moe_layer_ops"] if op["op_type"] == "mla_attn")
    assert sg_attn["graph_capture"] == "full_decode", "SGLang must capture full decode incl. attention"

    b_kimi = build_framework_bundle(
        mode="cycle",
        profile="sglang_mi350x_kimi_k25_v059",
        model="kimi-k2.5",
        gpu="mi350x",
        parallel="tp4",
        launch_cmd="SGLANG_USE_AITER=1 python3 -m sglang.launch_server --tp 4 --kv-cache-dtype fp8_e4m3 --enable-mixed-chunk false",
    )
    assert b_kimi.framework_profile["enable_mixed_chunk"] is False
    assert b_kimi.model_spec["kv_dtype_bytes"] == 1.0
    print("PASS [review_regression_fixes]: SGLang vs vLLM mechanisms, 3D topology, DAG IR, unfused custom_ops, MTP draft HBM")


def test_review_h01_h02_h06_fixes():
    """H-01 fast/cycle launch_command materialization equivalence; H-02 honest graph labels; H-06 calibration write-back."""
    import tempfile
    from modules.framework_graph import build_framework_bundle, load_framework_profile

    profiles = {
        "inferencex_dsr1_mi300x_sglang_v0519": ("deepseek-r1-671b", "mi300x", None),
        "vllm_mi300x_glm53_dp8ep8_v028": ("glm-5.3-fp8", "mi300x", None),
        "vllm_mi355x_quickreduce_v0202": ("qwen3-235b-a22b", "mi355x", None),
        "vllm_mi355x_dsr1_fp8_v0101": ("deepseek-r1-671b", "mi355x", None),
        "vllm_mi355x_qwen3_235b_v0101": ("qwen3-235b-a22b", "mi355x", None),
        "sglang_mi350x_kimi_k25_v059": ("kimi-k2.5", "mi350x", None),
        "sglang_mi300x_dsv3_mtp_v050": ("deepseek-r1-671b", "mi300x", "fp8"),
    }
    # H-01: parallel=auto must resolve IDENTICALLY for fast & cycle across all 7 measured profiles
    for prof, (model, gpu, prec) in profiles.items():
        kw = dict(profile=prof, model=model, gpu=gpu, parallel="auto")
        if prec:
            kw["precision"] = prec
        bf = build_framework_bundle(mode="fast", **kw)
        bc = build_framework_bundle(mode="cycle", **kw)
        assert bf.execution_graph["topology"] == bc.execution_graph["topology"], f"H-01 topology drift on {prof}"
        assert bf.hbm_budget["total_cluster_kv_tokens"] == bc.hbm_budget["total_cluster_kv_tokens"], f"H-01 KV drift on {prof}"
        keys = ("tp_size", "dp_size", "ep_size", "enable_dp_attention", "enable_expert_parallel", "quantization")
        for k in keys:
            assert bf.framework_profile.get(k) == bc.framework_profile.get(k), f"H-01 profile field {k} drift on {prof}"
        assert bc.provenance.get("parsed_launch_overrides"), f"profile {prof} should parse launch_command"
    # H-06: rocprofv3 calibration must be written back, and failures must not claim calibration
    with tempfile.TemporaryDirectory() as td:
        good = os.path.join(td, "k.csv")
        with open(good, "w", encoding="utf-8") as f:
            f.write("Kernel_Name,Start_Timestamp,End_Timestamp\n")
            t = 0
            for i in range(8):
                f.write(f"k{i},{t},{t + 1000}\n")
                t += 2500
        b_cal = build_framework_bundle(
            mode="fast", profile="vllm_mi355x_qwen3_235b_v0101", model="qwen3-235b-a22b",
            gpu="mi355x", parallel="tp8", rocprofv3_csv=good,
        )
        assert b_cal.framework_profile.get("host_eager_us_per_kernel") == 1.5
        assert b_cal.framework_profile.get("calibrated_from_rocprofv3") == "k.csv"
        assert b_cal.provenance.get("rocprofv3_calibrated") is True
        assert b_cal.provenance.get("rocprofv3_calibration", {}).get("applied") is True

        bad = os.path.join(td, "bad.csv")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("Kernel_Name,Start_Timestamp,End_Timestamp\nk0,0,1000\n")
        b_bad = build_framework_bundle(
            mode="fast", profile="vllm_mi355x_qwen3_235b_v0101", model="qwen3-235b-a22b",
            gpu="mi355x", parallel="tp8", rocprofv3_csv=bad,
        )
        assert "calibrated_from_rocprofv3" not in b_bad.framework_profile
        assert b_bad.provenance.get("rocprofv3_calibrated") is False
        assert "insufficient" in b_bad.provenance.get("rocprofv3_calibration_skipped_reason", "")

        # H-02: cycle with rocprof CSV keeps rule DAG but labels provenance honestly
        b_cyc = build_framework_bundle(
            mode="cycle", profile="vllm_mi355x_qwen3_235b_v0101", model="qwen3-235b-a22b",
            gpu="mi355x", parallel="tp8", rocprofv3_csv=good,
        )
        assert b_cyc.provenance["graph_method"] == "rule_dag_with_rocprof_summary"
        assert b_cyc.provenance["graph_structure"] == "rule_spec_dag"
        assert b_cyc.provenance["trace_metadata_only"] is True
        assert b_cyc.execution_graph["trace_metadata_only"] is True
        assert b_cyc.execution_graph["source"].startswith("rule_dag_with_rocprof_summary:")
    print("PASS [review_h01_h02_h06]: fast/cycle auto topology & KV identical on 7 profiles; honest graph labels; rocprof calibration written back")


if __name__ == "__main__":
    test_profile_launch_audit()
    test_dual_mode_bundle_and_hbm_topology()
    test_rootfs_ast_extraction_cycle_mode()
    test_review_regression_fixes()
    test_review_h01_h02_h06_fixes()
    print("ALL framework_graph standalone tests PASSED")
