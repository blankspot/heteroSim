#!/usr/bin/env python3
"""
test_framework_image_extractor.py — Fast, thorough verification of zero-GPU SGLang / vLLM / AITER
image feature extraction, execution graph fusion binding, and HeteroSim-GPU DES simulation.
"""
import json
import os
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.abspath(os.path.join(MODULE_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa import GPU_REGISTRY, default_manifest_path
from modules.framework_graph import (
    build_graph_from_model_spec,
    extract_framework_profile,
    load_model_spec,
)
from modules.serving import HeteroSimStepOracle, SingleNodeServingDES


class FastAnalyticCache:
    """Fast deterministic stand-in for KernelSimCache so unit tests validate full DES logic in <1s."""

    def __init__(self):
        self.oracle_mode = "fast"
        self.sim_calls = 0
        self.cache_hits = 0

    def run_real_co(self, arch, co_name, ctas, waves, loop_iters, scale_ctas_cap=304,
                    sharing_mode="private", grid_dim=None, op_meta=None):
        self.sim_calls += 1
        waves_eff = max(1.0, ctas / float(max(1, scale_ctas_cap)))
        return {"us": round(12.0 + waves_eff * max(1, loop_iters) * 1.8, 3)}

    def run_mla_stage1_stage2_persistent(self, arch, co_name, ctas, waves, kv_iters,
                                         reduce_bytes, cus=304, grid_dim=None, op_meta=None):
        self.sim_calls += 1
        waves_eff = max(1.0, ctas / float(max(1, cus)))
        return round(18.0 + waves_eff * max(1, kv_iters) * 2.1 + reduce_bytes / 1e7, 3)

    def run_glue_stream(self, arch, nbytes, valu_per_line=4, cus=304, tag="glue", backend="", op_meta=None):
        self.sim_calls += 1
        return round(4.0 + (nbytes / 3.5e6) * (1.0 + 0.05 * valu_per_line), 3)

    def run_operator(self, arch, op_type, params=None, backend="", cus=304, **kwargs):
        self.sim_calls += 1
        return {"us": 5.0}

    def run_xgmi_comm(self, multi_arch, nbytes, mode="alltoall", num_gpus=8, **kwargs):
        self.sim_calls += 1
        return round(8.0 + nbytes / 4.0e5, 3)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _build_mock_sglang_rootfs(root):
    _write(os.path.join(root, "sglang-0.5.19.dist-info/METADATA"), "Name: sglang\nVersion: 0.5.19\n")
    _write(os.path.join(root, "aiter-0.1.4.dist-info/METADATA"), "Name: aiter\nVersion: 0.1.4\n")
    _write(os.path.join(root, "sglang/srt/server_args.py"), """
from dataclasses import dataclass

@dataclass
class ServerArgs:
    page_size: int = 1
    mem_fraction_static: float = 0.88
    kv_cache_dtype: str = "fp8_e4m3"
    schedule_conservativeness: float = 1.0
    disable_radix_cache: bool = False
    chunked_prefill_size: int = 8192
    max_prefill_tokens: int = 16384
    max_running_requests: int = 512
    enable_mixed_chunk: bool = False
    schedule_policy: str = "lpm"
    disable_overlap_schedule: bool = False
    enable_two_batch_overlap: bool = True
    tbo_token_distribution_threshold: float = 0.48
    disable_cuda_graph: bool = False
    cuda_graph_max_bs: int = 256
    speculative_algorithm: str = "NEXTN"
    speculative_num_steps: int = 1
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int = 2
    load_balance_method: str = "round_robin"
    enable_eplb: bool = False
    ep_num_redundant_experts: int = 0
    eplb_rebalance_num_iterations: int = 1000
    moe_a2a_backend: str = "mori"
    deepep_mode: str = "normal"
    attention_backend: str = "aiter"
""")
    _write(os.path.join(root, "sglang/srt/managers/scheduler.py"), """
class Scheduler:
    def __init__(self):
        self.init_new_token_ratio = 0.7
        self.min_new_token_ratio = 0.2
        self.retract_ratio = 0.25
    def retract_decode(self):
        pass
    def prepare_dp_attn_batch(self):
        pass
""")
    _write(os.path.join(root, "sglang/srt/model_executor/cuda_graph_runner.py"), """
DEFAULT_CUDA_GRAPH_BS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256]
""")
    _write(os.path.join(root, "sglang/srt/speculative/eagle_worker.py"), """
class EagleDraftCudaGraphRunner:
    def verify_tree(self):
        pass
""")
    _write(os.path.join(root, "sglang/srt/models/deepseek_v2.py"), """
class DeepseekV2Attention:
    def forward(self):
        return "fused_qkv_a_proj fused_allreduce_rmsnorm"
""")
    _write(os.path.join(root, "aiter/configs/tuned_fmoe.csv"),
           "token,model_dim,inter_dim,expert,topk,stage,block_m,kernelName\n"
           "16,7168,2048,256,8,2,32,fmoe_2stages_fp8\n"
           "64,7168,2048,256,8,2,64,fmoe_2stages_fp8\n"
           "128,7168,2048,256,8,2,64,fmoe_2stages_fp8\n")


def _build_mock_vllm_rootfs(root):
    _write(os.path.join(root, "vllm-0.9.1.dist-info/METADATA"), "Name: vllm\nVersion: 0.9.1\n")
    _write(os.path.join(root, "vllm/config/cache.py"), """
class CacheConfig:
    block_size: int = 16
    gpu_memory_utilization: float = 0.90
    cache_dtype: str = "fp8"
    enable_prefix_caching: bool = True
""")
    _write(os.path.join(root, "vllm/config/scheduler.py"), """
class SchedulerConfig:
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 256
    enable_chunked_prefill: bool = True
    long_prefill_token_threshold: int = 4096
    async_scheduling: bool = True
    policy: str = "fcfs"
""")
    _write(os.path.join(root, "vllm/config/compilation.py"), """
class CompilationConfig:
    cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    max_cudagraph_capture_size: int = 256
""")
    _write(os.path.join(root, "vllm/config/speculative.py"), """
class SpeculativeConfig:
    method: str = "deepseek_mtp"
    num_speculative_tokens: int = 1
    disable_by_batch_size: int = 64
""")
    _write(os.path.join(root, "vllm/config/parallel.py"), """
class ParallelConfig:
    enable_eplb: bool = False
    num_redundant_experts: int = 0
    step_interval: int = 1000
    all2all_backend: str = "mori"
""")
    _write(os.path.join(root, "vllm/v1/core/sched/scheduler.py"), """
class Scheduler:
    def schedule(self):
        preempted_req = running.pop()
        return preempted_req
""")
    _write(os.path.join(root, "vllm/v1/engine/core_client.py"), """
def choose_dp_rank(reqs_in_flight):
    return min(range(len(reqs_in_flight)), key=lambda i: reqs_in_flight[i])
""")


def main():
    with tempfile.TemporaryDirectory(prefix="hsim_fw_test_") as td:
        sg_root = os.path.join(td, "sglang_rootfs")
        vl_root = os.path.join(td, "vllm_rootfs")
        _build_mock_sglang_rootfs(sg_root)
        _build_mock_vllm_rootfs(vl_root)

        # 1. Test SGLang AST + AITER CSV + launch_cmd overlay via CLI
        sg_cmd = (
            "SGLANG_USE_AITER=1 python3 -m sglang.launch_server "
            "--model-path deepseek-ai/DeepSeek-R1 --page-size 64 --mem-fraction-static 0.85 "
            "--chunked-prefill-size 8192 --load-balance-method shortest_queue "
            "--enable-eplb --ep-num-redundant-experts 32 --eplb-rebalance-num-iterations 200 "
            "--speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-eagle-topk 2 "
            "--speculative-num-draft-tokens 4 --moe-a2a-backend mori"
        )
        sg_prof_path = os.path.join(td, "sg_prof.json")
        p_cli = subprocess.run([
            sys.executable, os.path.join(MODULE_DIR, "src", "image_extractor.py"),
            "--from-rootfs", sg_root, "--launch-cmd", sg_cmd, "--out", sg_prof_path,
        ], capture_output=True, text=True, check=True)
        sg_prof = json.load(open(sg_prof_path))
        assert sg_prof["framework"] == "sglang"
        assert sg_prof["extracted_versions"]["sglang"] == "0.5.19"
        assert sg_prof["kv_block_size"] == 64 and "launch_cmd" in sg_prof["feature_provenance"]["kv_block_size"]
        assert sg_prof["enable_mixed_chunk"] is False and "image_ast" in sg_prof["feature_provenance"]["enable_mixed_chunk"]
        assert sg_prof["preemption_mode"] == "retract_batch" and sg_prof["retract_fraction"] == 0.25
        assert sg_prof["dp_lb_policy"] == "shortest_queue"
        assert sg_prof["eplb_enabled"] is True and sg_prof["eplb_num_redundant_experts"] == 32
        assert sg_prof["spec_num_steps"] == 2 and sg_prof["spec_eagle_topk"] == 2 and sg_prof["spec_num_draft_tokens"] == 4
        assert sg_prof["aiter_fmoe_2stage"] is True and sg_prof["aiter_fmoe_block_m"] == 64
        assert sg_prof["fused_qkv_a_proj"] is True and sg_prof["fused_allreduce_rmsnorm"] is True
        print(f"[PASS 1] SGLang AST + AITER CSV + launch_cmd extraction "
              f"(coverage={sg_prof['extraction_metadata']['coverage_pct']}%)")

        # 2. Test vLLM V1 AST + JSON CLI flags
        vl_cmd = (
            "VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MLA=1 vllm serve deepseek-ai/DeepSeek-R1 "
            "--block-size 16 --gpu-memory-utilization 0.90 --max-num-batched-tokens 8192 "
            "--speculative-config '{\"method\":\"deepseek_mtp\",\"num_speculative_tokens\":1,\"disable_by_batch_size\":8}'"
        )
        vl_prof = extract_framework_profile(from_rootfs=vl_root, launch_cmd=vl_cmd)
        assert vl_prof["framework"] == "vllm"
        assert vl_prof["extracted_versions"]["vllm"] == "0.9.1"
        assert vl_prof["kv_block_size"] == 16
        assert vl_prof["prefix_cache_type"] == "paged_apc"
        assert vl_prof["preemption_mode"] == "recompute_lifo"
        assert vl_prof["enable_mixed_chunk"] is True
        assert vl_prof["hip_graph_mode"] == "full_and_piecewise"
        assert vl_prof["spec_disable_by_batch_size"] == 8
        assert vl_prof["dp_lb_policy"] == "shortest_queue"
        print(f"[PASS 2] vLLM V1 AST + JSON launch_cmd extraction "
              f"(coverage={vl_prof['extraction_metadata']['coverage_pct']}%)")

        # 3. Test Execution Graph IR reflects fusion & EPLB & AITER tile
        model = load_model_spec("deepseek-r1-671b")
        graph_out = os.path.join(td, "exec_graph.json")
        subprocess.run([
            sys.executable, os.path.join(MODULE_DIR, "src", "dryrun_tracer.py"),
            "--mode", "hf-config", "--framework", "sglang", "--framework-profile", sg_prof_path,
            "--model", "deepseek-r1-671b", "--parallel", "ep8", "--arch", "gfx942",
            "--manifest", default_manifest_path(),
            "--out", graph_out,
        ], capture_output=True, text=True, check=True)
        graph = json.load(open(graph_out))
        op_names = [op["name"] for op in graph["moe_layer_ops"]]
        assert "fused_qkv_a_proj_with_mqa" in op_names
        fmoe_op = [op for op in graph["moe_layer_ops"] if op["op_type"] == "fmoe"][0]
        assert fmoe_op["params"]["experts_per_gpu"] == (256 + 32) // 8
        assert fmoe_op["params"]["aiter_fmoe_block_m"] == 64
        assert graph["framework_features"]["eplb_enabled"] is True
        print("[PASS 3] Execution Graph IR fused_qkv_a_proj + EPLB experts_per_gpu + AITER block_m=64")

        # 4. Full DES behavioral verification (KV, Spec, Batching, Mixed-Chunk, DP LB, EPLB)
        gpu = dict(GPU_REGISTRY["mi300x"])
        gpu["name_key"] = "mi300x"
        cache = FastAnalyticCache()

        sg_oracle = HeteroSimStepOracle(cache, model, gpu, sg_prof, parallel="ep8", mtp_k=1, exec_graph=graph)
        sg_des = SingleNodeServingDES(sg_oracle, model, gpu, sg_prof, parallel="ep8", seed=42)
        sg_res = sg_des.run(concurrency=16, num_requests=48, isl=4096, osl=256, prefix_hit_rate=0.25)

        vl_oracle = HeteroSimStepOracle(cache, model, gpu, vl_prof, parallel="ep8", mtp_k=1)
        vl_des = SingleNodeServingDES(vl_oracle, model, gpu, vl_prof, parallel="ep8", seed=42)
        vl_res = vl_des.run(concurrency=16, num_requests=32, isl=4096, osl=256, prefix_hit_rate=0.25)

        assert sg_res["mixed_step_pct"] == 0.0, f"SGLang enable_mixed_chunk=False should have 0% mixed steps, got {sg_res['mixed_step_pct']}"
        assert vl_res["mixed_step_pct"] > 0.0, f"vLLM enable_mixed_chunk=True should have >0% mixed steps, got {vl_res['mixed_step_pct']}"
        assert vl_res["spec_disabled_pct"] == 0.0, "vLLM disable_by_batch_size=8 at ep8 conc=16 (2/rank <= 8) should keep spec enabled"
        vl_prof_lowcap = dict(vl_prof, spec_disable_by_batch_size=1)
        vl_des_lowcap = SingleNodeServingDES(
            HeteroSimStepOracle(cache, model, gpu, vl_prof_lowcap, parallel="ep8", mtp_k=1),
            model, gpu, vl_prof_lowcap, parallel="ep8", seed=42
        )
        vl_res_lowcap = vl_des_lowcap.run(concurrency=16, num_requests=32, isl=4096, osl=256, prefix_hit_rate=0.25)
        assert vl_res_lowcap["spec_disabled_pct"] > 0.0, "vLLM disable_by_batch_size=1 at ep8 conc=16 (2/rank > 1) should disable spec"
        assert sg_res["eplb_rebalances"] >= 1, "SGLang EPLB rebalance interval=200 should trigger periodic rebalances"
        assert sg_res["hbm_budget"]["weights_per_gpu_gb"] > vl_res["hbm_budget"]["weights_per_gpu_gb"], \
            "SGLang EPLB (+32 redundant experts) should increase per-GPU weight footprint"
        print("[PASS 4] End-to-End DES Behavioral Checks:")
        print(f"  SGLang (EPLB+32, non-mixed, block=64): User={sg_res['interactivity']:.1f} tok/s | "
              f"Graph={sg_res['graph_hit_pct']:.1f}% | Mix={sg_res['mixed_step_pct']:.1f}% | "
              f"EPLB_rebal={sg_res['eplb_rebalances']} | Weights={sg_res['hbm_budget']['weights_per_gpu_gb']}GB | DPImb={sg_res['dp_imbalance_ratio']:.2f}x")
        print(f"  vLLM V1 (mixed, block=16, spec_cap=8): User={vl_res['interactivity']:.1f} tok/s | "
              f"Graph+PW={vl_res['graph_hit_pct']+vl_res['piecewise_pct']:.1f}% | Mix={vl_res['mixed_step_pct']:.1f}% | "
              f"SpecOff={vl_res['spec_disabled_pct']:.1f}% | Weights={vl_res['hbm_budget']['weights_per_gpu_gb']}GB | DPImb={vl_res['dp_imbalance_ratio']:.2f}x")

        # 5. Probe overlay: SGLang 0.5.19+ declares ServerArgs as a msgspec.Struct (not a dataclass),
        #    so the CPU-only probe feeds scalar defaults via inspect.signature -> _apply_probe_overlay.
        from modules.framework_graph.src.image_extractor import _apply_probe_overlay
        ext_p, prv_p = {}, {}
        probe = {
            "versions": {"sglang": "0.5.19.dev20260915+g1895cabfa8", "aiter": "0.1.21.dev48"},
            "server_args": {
                "page_size": 64, "mem_fraction_static": 0.85, "chunked_prefill_size": 8192,
                "max_running_requests": 1280, "enable_mixed_chunk": False, "schedule_policy": "fcfs",
                "disable_radix_cache": False, "disable_overlap_schedule": False,
                "enable_two_batch_overlap": False, "disable_cuda_graph": False,
                "load_balance_method": "auto", "speculative_algorithm": "NEXTN",
                "speculative_num_steps": 1, "speculative_eagle_topk": 1, "speculative_num_draft_tokens": 2,
                "enable_eplb": False, "ep_num_redundant_experts": 0, "eplb_rebalance_num_iterations": 1000,
            },
        }
        fw_ver_p, aiter_ver_p = _apply_probe_overlay(ext_p, prv_p, probe, "sglang")
        assert fw_ver_p.startswith("0.5.19") and aiter_ver_p.startswith("0.1.21")
        assert ext_p["kv_block_size"] == 64 and ext_p["spec_algorithm"] == "nextn"
        assert ext_p["prefix_cache_type"] == "radix" and ext_p["tbo_enabled"] is False
        assert "dp_lb_policy" not in ext_p, "neutral 'auto' load-balance default must not be recorded as a policy"
        assert prv_p["kv_block_size"].startswith("python_probe:ServerArgs.page_size")
        print("[PASS 5] Probe overlay (msgspec Struct ServerArgs defaults + package versions)")

        # 6. SGLang exec probe: cuda-graph phase rules + decode bucket generator (pure functions)
        from modules.framework_graph.src.sglang_exec_probe import (
            _Src,
            extract_cuda_graph,
            generate_decode_cuda_graph_batch_sizes,
            generate_prefill_cuda_graph_batch_sizes,
        )
        bs_spec = generate_decode_cuda_graph_batch_sizes(64, speculative=True, disable_padding=False)
        assert bs_spec[0] == 1 and bs_spec[-1] == 64 and max(bs_spec) == 64 and 9 not in bs_spec
        bs_nospec = generate_decode_cuda_graph_batch_sizes(64, speculative=False, disable_padding=False)
        assert 12 in bs_nospec and 16 in bs_nospec and 64 in bs_nospec
        assert generate_decode_cuda_graph_batch_sizes(8, disable_padding=True) == list(range(1, 9))
        assert generate_prefill_cuda_graph_batch_sizes(64) == [4, 8, 12, 16, 20, 24, 28, 32, 48, 64]
        cg_info = extract_cuda_graph(
            _Src("/nonexistent"),
            {"enable_dp_attention": True, "moe_a2a_backend": "mori", "spec_algorithm": "nextn"},
            {"cuda_graph_max_bs_decode": 64},
            "--enable-dp-attention --moe-a2a-backend mori", gpu="mi300x",
        )
        assert cg_info["effective"]["prefill"]["backend"] == "disabled"
        assert cg_info["effective"]["prefill"]["first_matched_disable_rule"] == "DP attention"
        assert cg_info["effective"]["decode"]["backend"] == "full"
        assert cg_info["sim_overrides"]["hip_graph_mode"] == "full_decode_only"
        assert cg_info["sim_overrides"]["hip_graph_buckets"][-1] == 64
        assert cg_info["runtime_filter"]["alignment"] == 1
        assert cg_info["runtime_filter"]["estimated_capture_count"] == len(cg_info["buckets"]["decode"]["bs"])
        assert cg_info["sim_overrides"]["moe_a2a_backend"] == "mori"
        print("[PASS 6] SGLang exec probe: HIP cuda-graph rules + decode bucket generators")

        # 7. kernel registry inventory: HIP filter + name-hint annotation (pure functions)
        from modules.framework_graph.src.kernel_registry_probe import (
            annotate_ops, build_inventory, summarize,
        )
        fake_reg = {
            "ok": True, "sglang_version": "0.5.19.test",
            "ops": ["layernorm.rmsnorm", "quantization.per_token_group_quant_8bit", "activation.gelu_and_mul"],
            "specs": [
                {"op": "layernorm.rmsnorm", "group": "layernorm", "name": "rmsnorm", "backend": "torch",
                 "target": "sglang.kernels.ops.layernorm:_RMSNORM.forward_native", "caps": [],
                 "dtypes": ["bfloat16"], "desc": ""},
                {"op": "layernorm.rmsnorm", "group": "layernorm", "name": "rmsnorm", "backend": "aiter",
                 "target": "sglang.kernels.ops.layernorm:_RMSNORM.forward_aiter", "caps": [{"device": "hip"}],
                 "dtypes": ["bfloat16"], "desc": ""},
                {"op": "quantization.per_token_group_quant_8bit", "group": "quantization",
                 "name": "per_token_group_quant_8bit", "backend": "triton",
                 "target": "sglang.kernels.ops.quantization.fp8_kernel:per_token_group_quant_8bit",
                 "caps": [], "dtypes": [], "desc": ""},
                {"op": "activation.gelu_and_mul", "group": "activation", "name": "gelu_and_mul",
                 "backend": "aot", "target": "sgl_kernel:gelu_and_mul", "caps": [{"device": "cuda"}],
                 "dtypes": [], "desc": ""},
            ],
        }
        inv = build_inventory(fake_reg)
        assert inv["n_ops"] == 3 and inv["n_specs"] == 4 and inv["hip_n_ops"] == 2
        assert inv["hip_by_backend"] == {"torch": 1, "aiter": 1, "triton": 1}
        ann = annotate_ops(inv, ["input_rmsnorm_fp8_quant", "sampler_verify", "unknown_op_xyz"])
        assert ann["input_rmsnorm_fp8_quant"]["source"] == "explicit"
        assert set(ann["input_rmsnorm_fp8_quant"]["registry_ops"]) == {
            "layernorm.rmsnorm", "quantization.per_token_group_quant_8bit"}
        assert any("aiter" in e["hip_backends"] for e in ann["input_rmsnorm_fp8_quant"]["entries"]
                   if e["op"] == "layernorm.rmsnorm")
        assert all(not e["hip_backends"] for e in ann["sampler_verify"]["entries"])
        assert ann["unknown_op_xyz"]["source"] == "none"
        sm = summarize(inv, ann)
        assert sm["annotated_ops"] == 3 and sm["annotated_with_registry_op"] == 1
        print("[PASS 7] kernel registry probe: HIP filter + DeepSeek op hint annotation")

        print("\n=== ALL FRAMEWORK EXTRACTION & END-TO-END DES TESTS PASSED ===")


if __name__ == "__main__":
    main()
