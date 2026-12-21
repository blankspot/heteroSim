#!/usr/bin/env python3
"""
framework_image_extractor.py — Zero-GPU SGLang / vLLM / AITER Docker Image Feature Extractor
for HeteroSim-GPU End-to-End Serving Simulation.

Extracts accuracy-critical inference framework execution behaviors directly from a
SGLang or vLLM Docker image (or local unpacked rootfs / site-packages) WITHOUT a GPU:
  1. KV Cache & Memory Management:
       page_size / block_size, prefix_cache_type (radix vs paged_apc), kv_cache_dtype,
       mem_fraction_static / gpu_memory_utilization, preemption_mode (retract_batch vs
       recompute_lifo), retract_fraction, init_new_token_ratio, schedule_conservativeness.
  2. Speculative Decoding (MTP / NEXTN / EAGLE / EAGLE3 / Draft):
       spec_algorithm, spec_num_steps, spec_eagle_topk, spec_num_draft_tokens,
       spec_disable_by_batch_size, mtp_on_mixed_step, spec_draft_graph_enabled.
  3. Batching, Scheduling & Graph Capture:
       scheduler_policy (lpm / fcfs / unified_chunked / prefill_prioritized_chunked),
       enable_mixed_chunk, chunked_prefill_size, max_prefill_tokens, max_running_requests,
       max_num_batched_tokens, long_prefill_token_threshold, overlap_scheduler,
       hip_graph_mode (full_decode_only / piecewise / full_and_piecewise / none),
       hip_graph_buckets, dp_attn_sync_mode, tbo_enabled, tbo_min_batch_size.
  4. Load Balancing (DP Routing + MoE EPLB):
       dp_lb_policy (round_robin / shortest_queue / minimum_tokens / cache_aware),
       eplb_enabled, eplb_num_redundant_experts, eplb_rebalance_interval,
       moe_a2a_backend (mori / deepep_normal / deepep_low_latency), mori_overlap_mode, mori_quant.
  5. Kernel & Fusion Features (AITER / sgl_kernel / vLLM ROCm):
       use_aiter, aiter_mla, aiter_moe, aiter_paged_attn, aiter_fmoe_2stage,
       fused_allreduce_rmsnorm, fused_qk_norm, AITER tuned CSV tile rules.

Extraction Precedence (highest -> lowest):
  1. Explicit `--launch-cmd` CLI flags & inline env vars
  2. Docker image environment variables (`docker inspect` Config.Env)
  3. Live CPU-only Python introspection inside container (optional `--probe-python`)
  4. Static AST parsing of framework Python source & AITER tuned CSV configs
  5. Framework baseline defaults (`FRAMEWORK_PROFILES`)

Every parameter carries a `feature_provenance` tag recording its exact extraction source.
"""
import argparse
import ast
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# ---------------------------------------------------------------------------
# 1. AST Static Extraction Utilities (Zero Execution, Zero GPU)
# ---------------------------------------------------------------------------
def _safe_literal(node):
    """Safely evaluate simple AST literals (constants, lists, tuples, negative numbers, dicts)."""
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except Exception:
        pass
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _safe_literal(node.operand)
        if isinstance(v, (int, float)):
            return -v
    if isinstance(node, ast.Call):
        # Handle dataclasses.field(default=...) or field(default_factory=...)
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name == "field":
            for kw in node.keywords:
                if kw.arg == "default":
                    return _safe_literal(kw.value)
        # Handle Enum-like expressions e.g. CUDAGraphMode.FULL_AND_PIECEWISE
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _extract_class_defaults(py_path, target_classes):
    """
    Parse a Python file via AST and extract class attribute defaults and
    `parser.add_argument("--...", default=...)` defaults.
    Returns dict: {field_name: value}.
    """
    found = {}
    if not py_path or not os.path.isfile(py_path):
        return found
    try:
        with open(py_path, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read(), filename=py_path)
    except SyntaxError:
        return found

    target_set = set(target_classes) if target_classes else None

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if target_set is None or node.name in target_set:
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        if stmt.value is not None:
                            val = _safe_literal(stmt.value)
                            if val is not None:
                                found[stmt.target.id] = val
                    elif isinstance(stmt, ast.Assign):
                        val = _safe_literal(stmt.value)
                        if val is not None:
                            for t in stmt.targets:
                                if isinstance(t, ast.Name):
                                    found[t.id] = val
        elif isinstance(node, ast.Call):
            # Also catch argparse add_argument("--foo-bar", ..., default=...)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                flag_name = None
                for arg in node.args:
                    v = _safe_literal(arg)
                    if isinstance(v, str) and v.startswith("--"):
                        flag_name = v.lstrip("-").replace("-", "_")
                        break
                if flag_name:
                    for kw in node.keywords:
                        if kw.arg == "default":
                            dv = _safe_literal(kw.value)
                            if dv is not None and flag_name not in found:
                                found[flag_name] = dv
    return found


def _extract_module_constants_and_patterns(py_path):
    """Extract top-level numeric/string/list constants and self.<attr> = <literal> assignments."""
    found = {}
    if not py_path or not os.path.isfile(py_path):
        return found
    try:
        with open(py_path, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        tree = ast.parse(src, filename=py_path)
    except Exception:
        return found

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            val = _safe_literal(node.value)
            if val is None:
                continue
            for t in node.targets:
                if isinstance(t, ast.Name):
                    found[t.id] = val
                elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    found[t.attr] = val
    return found


def _find_first_file(root_dir, relative_candidates):
    """Locate the first existing file matching any candidate suffix under root_dir."""
    if not root_dir or not os.path.isdir(root_dir):
        return None
    for rel in relative_candidates:
        direct = os.path.join(root_dir, rel)
        if os.path.isfile(direct):
            return direct
    # Fallback walk for nested site-packages / dist-packages
    norm_cands = [c.replace("\\", "/") for c in relative_candidates]
    for dirpath, _, fnames in os.walk(root_dir):
        for fn in fnames:
            full = os.path.join(dirpath, fn)
            rel_full = full.replace("\\", "/")
            for cand in norm_cands:
                if rel_full.endswith("/" + cand) or rel_full == cand:
                    return full
    return None


def _detect_pkg_version(root_dir, pkg_name):
    """Detect package version from .dist-info/METADATA or __init__.py / version.py without importing."""
    if not root_dir or not os.path.isdir(root_dir):
        return None
    pkg_low = pkg_name.lower().replace("-", "_")
    for dirpath, dirnames, fnames in os.walk(root_dir):
        bn = os.path.basename(dirpath).lower().replace("-", "_")
        if bn.startswith(pkg_low) and bn.endswith(".dist_info") and "METADATA" in fnames:
            try:
                with open(os.path.join(dirpath, "METADATA"), "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.startswith("Version:"):
                            return line.split(":", 1)[1].strip()
            except OSError:
                pass
    ver_file = _find_first_file(root_dir, [f"{pkg_name}/version.py", f"{pkg_name}/_version.py", f"{pkg_name}/__init__.py"])
    if ver_file:
        try:
            with open(ver_file, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read(4096)
            m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", txt)
            if m:
                return m.group(1)
        except OSError:
            pass
    return None


def _generate_sglang_graph_buckets(max_bs):
    """Mirror SGLang's cuda_graph_runner.py default batch size bucket schedule up to max_bs."""
    max_bs = max(1, int(max_bs))
    # SGLang standard: [1, 2, 4, 8] + range(16, min(max_bs, 160)+1, 8) + range(160, max_bs+1, 16)
    # Newer SGLang v0.5+: dense [1, 2, 4, 8, 12, 16, 24, ...] or step=8 up to 256
    bs = [1, 2, 4]
    if max_bs >= 8:
        bs.append(8)
    for b in range(16, min(max_bs, 160) + 1, 8):
        bs.append(b)
    for b in range(176, max_bs + 1, 16):
        bs.append(b)
    bs = sorted(set(b for b in bs if b <= max_bs))
    if max_bs not in bs:
        bs.append(max_bs)
    return bs


def _generate_vllm_graph_buckets(max_bs):
    """Mirror vLLM V1 compilation.py default cudagraph_capture_sizes up to max_bs."""
    max_bs = max(1, int(max_bs))
    bs = [1, 2, 4, 8]
    for b in range(16, min(max_bs, 256) + 1, 8):
        bs.append(b)
    for b in range(272, max_bs + 1, 16):
        bs.append(b)
    bs = sorted(set(b for b in bs if b <= max_bs))
    if max_bs not in bs:
        bs.append(max_bs)
    return bs


# ---------------------------------------------------------------------------
# 2. Framework-Specific Source Tree Extractors
# ---------------------------------------------------------------------------
def _record(out, prov, key, value, source_tag):
    if value is not None:
        out[key] = value
        prov[key] = source_tag


def extract_sglang_from_tree(root_dir):
    """Extract SGLang behavioral parameters from Python source tree via AST."""
    out = {}
    prov = {}

    # 2.1 ServerArgs
    sa_path = _find_first_file(root_dir, [
        "sglang/srt/server_args.py",
        "srt/server_args.py",
        "server_args.py",
    ])
    if sa_path:
        src_tag = f"image_ast:{os.path.basename(sa_path)}"
        sa = _extract_class_defaults(sa_path, ["ServerArgs"])

        # KV Cache & Memory
        if "page_size" in sa and isinstance(sa["page_size"], int):
            _record(out, prov, "kv_block_size", max(1, sa["page_size"]), src_tag)
        if "mem_fraction_static" in sa and isinstance(sa["mem_fraction_static"], (int, float)):
            _record(out, prov, "gpu_mem_utilization", float(sa["mem_fraction_static"]), src_tag)
        if "kv_cache_dtype" in sa and isinstance(sa["kv_cache_dtype"], str):
            _record(out, prov, "kv_cache_dtype", sa["kv_cache_dtype"], src_tag)
        if "disable_radix_cache" in sa and isinstance(sa["disable_radix_cache"], bool):
            _record(out, prov, "prefix_cache_enabled", not sa["disable_radix_cache"], src_tag)
            _record(out, prov, "prefix_cache_type", "none" if sa["disable_radix_cache"] else "radix", src_tag)
        if "schedule_conservativeness" in sa and isinstance(sa["schedule_conservativeness"], (int, float)):
            _record(out, prov, "schedule_conservativeness", float(sa["schedule_conservativeness"]), src_tag)

        # Batching & Scheduling
        if "chunked_prefill_size" in sa and isinstance(sa["chunked_prefill_size"], int) and sa["chunked_prefill_size"] > 0:
            _record(out, prov, "chunked_prefill_size", int(sa["chunked_prefill_size"]), src_tag)
        if "max_prefill_tokens" in sa and isinstance(sa["max_prefill_tokens"], int) and sa["max_prefill_tokens"] > 0:
            _record(out, prov, "max_prefill_tokens", int(sa["max_prefill_tokens"]), src_tag)
        if "max_running_requests" in sa and isinstance(sa["max_running_requests"], int) and sa["max_running_requests"] > 0:
            _record(out, prov, "max_running_requests", int(sa["max_running_requests"]), src_tag)
        if "enable_mixed_chunk" in sa and isinstance(sa["enable_mixed_chunk"], bool):
            _record(out, prov, "enable_mixed_chunk", sa["enable_mixed_chunk"], src_tag)
        if "schedule_policy" in sa and isinstance(sa["schedule_policy"], str):
            _record(out, prov, "queue_policy", sa["schedule_policy"].lower(), src_tag)
        if "disable_overlap_schedule" in sa and isinstance(sa["disable_overlap_schedule"], bool):
            _record(out, prov, "overlap_scheduler", not sa["disable_overlap_schedule"], src_tag)
        if "enable_two_batch_overlap" in sa and isinstance(sa["enable_two_batch_overlap"], bool):
            _record(out, prov, "tbo_enabled", sa["enable_two_batch_overlap"], src_tag)
            _record(out, prov, "mori_overlap_mode", "tbo-sdma" if sa["enable_two_batch_overlap"] else "serial", src_tag)
        if "tbo_token_distribution_threshold" in sa and isinstance(sa["tbo_token_distribution_threshold"], (int, float)):
            _record(out, prov, "tbo_token_distribution_threshold", float(sa["tbo_token_distribution_threshold"]), src_tag)

        # Graph capture
        if "disable_cuda_graph" in sa and sa["disable_cuda_graph"] is True:
            _record(out, prov, "hip_graph_mode", "none", src_tag)
        elif "enable_piecewise_cuda_graph" in sa and sa["enable_piecewise_cuda_graph"] is True:
            _record(out, prov, "hip_graph_mode", "full_and_piecewise", src_tag)
        else:
            _record(out, prov, "hip_graph_mode", "full_decode_only", src_tag)

        if "cuda_graph_bs" in sa and isinstance(sa["cuda_graph_bs"], list) and sa["cuda_graph_bs"]:
            _record(out, prov, "hip_graph_buckets", sorted(int(x) for x in sa["cuda_graph_bs"]), src_tag)
        elif "cuda_graph_max_bs" in sa and isinstance(sa["cuda_graph_max_bs"], int) and sa["cuda_graph_max_bs"] > 0:
            _record(out, prov, "hip_graph_buckets", _generate_sglang_graph_buckets(sa["cuda_graph_max_bs"]), src_tag)

        # Speculative decoding
        if "speculative_algorithm" in sa and isinstance(sa["speculative_algorithm"], str):
            _record(out, prov, "spec_algorithm", sa["speculative_algorithm"].lower(), src_tag)
        if "speculative_num_steps" in sa and isinstance(sa["speculative_num_steps"], int):
            _record(out, prov, "spec_num_steps", int(sa["speculative_num_steps"]), src_tag)
        if "speculative_eagle_topk" in sa and isinstance(sa["speculative_eagle_topk"], int):
            _record(out, prov, "spec_eagle_topk", int(sa["speculative_eagle_topk"]), src_tag)
        if "speculative_num_draft_tokens" in sa and isinstance(sa["speculative_num_draft_tokens"], int):
            _record(out, prov, "spec_num_draft_tokens", int(sa["speculative_num_draft_tokens"]), src_tag)

        # Load balancing & EPLB & MoE A2A
        if "load_balance_method" in sa and isinstance(sa["load_balance_method"], str):
            _record(out, prov, "dp_lb_policy", sa["load_balance_method"].lower(), src_tag)
        if "enable_eplb" in sa and isinstance(sa["enable_eplb"], bool):
            _record(out, prov, "eplb_enabled", sa["enable_eplb"], src_tag)
        if "ep_num_redundant_experts" in sa and isinstance(sa["ep_num_redundant_experts"], int):
            _record(out, prov, "eplb_num_redundant_experts", int(sa["ep_num_redundant_experts"]), src_tag)
        if "eplb_rebalance_num_iterations" in sa and isinstance(sa["eplb_rebalance_num_iterations"], int):
            _record(out, prov, "eplb_rebalance_interval", int(sa["eplb_rebalance_num_iterations"]), src_tag)
        if "moe_a2a_backend" in sa and isinstance(sa["moe_a2a_backend"], str):
            _record(out, prov, "moe_a2a_backend", sa["moe_a2a_backend"].lower(), src_tag)
        if "deepep_mode" in sa and isinstance(sa["deepep_mode"], str):
            _record(out, prov, "deepep_mode", sa["deepep_mode"].lower(), src_tag)
        if "attention_backend" in sa and isinstance(sa["attention_backend"], str):
            _record(out, prov, "attention_backend", sa["attention_backend"].lower(), src_tag)
        if "enable_dp_attention" in sa and isinstance(sa["enable_dp_attention"], bool):
            _record(out, prov, "enable_dp_attention", sa["enable_dp_attention"], src_tag)
        if "disable_cuda_graph_padding" in sa and isinstance(sa["disable_cuda_graph_padding"], bool):
            _record(out, prov, "disable_cuda_graph_padding", sa["disable_cuda_graph_padding"], src_tag)

    # 2.2 Scheduler internals (new_token_ratio, retract_decode fraction, mixed chunk behavior)
    sched_path = _find_first_file(root_dir, [
        "sglang/srt/managers/scheduler.py",
        "srt/managers/scheduler.py",
        "scheduler.py",
    ])
    if sched_path:
        src_tag = f"image_ast:{os.path.basename(sched_path)}"
        sc = _extract_module_constants_and_patterns(sched_path)
        if "init_new_token_ratio" in sc and isinstance(sc["init_new_token_ratio"], (int, float)):
            _record(out, prov, "init_new_token_ratio", float(sc["init_new_token_ratio"]), src_tag)
        if "min_new_token_ratio" in sc and isinstance(sc["min_new_token_ratio"], (int, float)):
            _record(out, prov, "min_new_token_ratio", float(sc["min_new_token_ratio"]), src_tag)
        try:
            with open(sched_path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            if "retract_decode" in txt:
                _record(out, prov, "preemption_mode", "retract_batch", src_tag)
                # Detect retract ratio e.g. `len(reqs) * 0.25` or `retract_ratio = 0.25`
                m = re.search(r"retract_(?:ratio|fraction)\s*=\s*([0-9.]+)", txt)
                if m:
                    _record(out, prov, "retract_fraction", float(m.group(1)), src_tag)
                else:
                    _record(out, prov, "retract_fraction", 0.25, src_tag)
            if "prepare_dp_attn_batch" in txt or "dp_attention" in txt:
                _record(out, prov, "dp_attn_sync_mode", "mode_align", src_tag)
        except OSError:
            pass

    # 2.3 CUDA/HIP Graph runner bucket extraction
    cgr_path = _find_first_file(root_dir, [
        "sglang/srt/model_executor/cuda_graph_runner.py",
        "srt/model_executor/cuda_graph_runner.py",
        "cuda_graph_runner.py",
    ])
    if cgr_path:
        src_tag = f"image_ast:{os.path.basename(cgr_path)}"
        cg = _extract_module_constants_and_patterns(cgr_path)
        for k in ("DEFAULT_CUDA_GRAPH_BS", "capture_bs", "cuda_graph_bs"):
            if k in cg and isinstance(cg[k], list) and len(cg[k]) >= 4 and all(isinstance(x, int) for x in cg[k]):
                _record(out, prov, "hip_graph_buckets", sorted(cg[k]), src_tag)
                break

    # 2.4 DataParallelController load balancing method
    dpc_path = _find_first_file(root_dir, [
        "sglang/srt/managers/data_parallel_controller.py",
        "srt/managers/data_parallel_controller.py",
    ])
    if dpc_path:
        src_tag = f"image_ast:{os.path.basename(dpc_path)}"
        dpc = _extract_module_constants_and_patterns(dpc_path)
        if "load_balance_method" in dpc and isinstance(dpc["load_balance_method"], str) and "dp_lb_policy" not in out:
            _record(out, prov, "dp_lb_policy", dpc["load_balance_method"].lower(), src_tag)

    # 2.5 Speculative EAGLE/NEXTN worker behavior
    eagle_path = _find_first_file(root_dir, [
        "sglang/srt/speculative/eagle_worker.py",
        "srt/speculative/eagle_worker.py",
    ])
    if eagle_path:
        src_tag = f"image_ast:{os.path.basename(eagle_path)}"
        try:
            with open(eagle_path, "r", encoding="utf-8", errors="ignore") as f:
                etxt = f.read()
            if "EagleDraftCudaGraphRunner" in etxt or "cuda_graph_runner" in etxt:
                _record(out, prov, "spec_draft_graph_enabled", True, src_tag)
            if "verify_tree" in etxt or "tree_mask" in etxt or "build_tree_kernel" in etxt:
                _record(out, prov, "spec_tree_verify", True, src_tag)
        except OSError:
            pass

    # 2.6 Model fusion patterns (DeepSeek / Qwen / Llama)
    ds_path = _find_first_file(root_dir, [
        "sglang/srt/models/deepseek_v2.py",
        "srt/models/deepseek_v2.py",
        "sglang/srt/models/qwen3_moe.py",
        "sglang/srt/models/qwen2_moe.py",
        "sglang/srt/models/llama.py",
    ])
    if ds_path:
        src_tag = f"image_ast:{os.path.basename(ds_path)}"
        try:
            with open(ds_path, "r", encoding="utf-8", errors="ignore") as f:
                mtxt = f.read()
            if "fused_allreduce_rmsnorm" in mtxt or "allreduce_rmsnorm" in mtxt:
                _record(out, prov, "fused_allreduce_rmsnorm", True, src_tag)
            if "fused_qkv_a_proj" in mtxt or "qkv_a_proj_with_mqa" in mtxt:
                _record(out, prov, "fused_qkv_a_proj", True, src_tag)
        except OSError:
            pass

    return out, prov


def extract_vllm_from_tree(root_dir):
    """Extract vLLM (V1/V0) behavioral parameters from Python source tree via AST."""
    out = {}
    prov = {}

    # 2.1 CacheConfig
    cache_path = _find_first_file(root_dir, [
        "vllm/config/cache.py",
        "vllm/config.py",
    ])
    if cache_path:
        src_tag = f"image_ast:{os.path.basename(cache_path)}"
        cc = _extract_class_defaults(cache_path, ["CacheConfig"])
        if "block_size" in cc and isinstance(cc["block_size"], int):
            _record(out, prov, "kv_block_size", max(1, cc["block_size"]), src_tag)
        if "gpu_memory_utilization" in cc and isinstance(cc["gpu_memory_utilization"], (int, float)):
            _record(out, prov, "gpu_mem_utilization", float(cc["gpu_memory_utilization"]), src_tag)
        if "cache_dtype" in cc and isinstance(cc["cache_dtype"], str):
            _record(out, prov, "kv_cache_dtype", cc["cache_dtype"], src_tag)
        if "enable_prefix_caching" in cc and isinstance(cc["enable_prefix_caching"], bool):
            _record(out, prov, "prefix_cache_enabled", cc["enable_prefix_caching"], src_tag)
            _record(out, prov, "prefix_cache_type", "paged_apc" if cc["enable_prefix_caching"] else "none", src_tag)

    # 2.2 SchedulerConfig
    sched_cfg_path = _find_first_file(root_dir, [
        "vllm/config/scheduler.py",
        "vllm/config.py",
    ])
    if sched_cfg_path:
        src_tag = f"image_ast:{os.path.basename(sched_cfg_path)}"
        sc = _extract_class_defaults(sched_cfg_path, ["SchedulerConfig"])
        if "max_num_batched_tokens" in sc and isinstance(sc["max_num_batched_tokens"], int) and sc["max_num_batched_tokens"] > 0:
            _record(out, prov, "chunked_prefill_size", int(sc["max_num_batched_tokens"]), src_tag)
            _record(out, prov, "max_num_batched_tokens", int(sc["max_num_batched_tokens"]), src_tag)
        if "max_num_seqs" in sc and isinstance(sc["max_num_seqs"], int) and sc["max_num_seqs"] > 0:
            _record(out, prov, "max_running_requests", int(sc["max_num_seqs"]), src_tag)
        if "enable_chunked_prefill" in sc and isinstance(sc["enable_chunked_prefill"], bool):
            _record(out, prov, "enable_mixed_chunk", sc["enable_chunked_prefill"], src_tag)
        if "long_prefill_token_threshold" in sc and isinstance(sc["long_prefill_token_threshold"], int):
            _record(out, prov, "long_prefill_token_threshold", int(sc["long_prefill_token_threshold"]), src_tag)
        if "async_scheduling" in sc and isinstance(sc["async_scheduling"], bool):
            _record(out, prov, "overlap_scheduler", sc["async_scheduling"], src_tag)
        if "policy" in sc and isinstance(sc["policy"], str):
            _record(out, prov, "queue_policy", sc["policy"].lower(), src_tag)

    # 2.3 CompilationConfig / CUDAGraphConfig
    comp_path = _find_first_file(root_dir, [
        "vllm/config/compilation.py",
        "vllm/config/cudagraph.py",
    ])
    if comp_path:
        src_tag = f"image_ast:{os.path.basename(comp_path)}"
        comp = _extract_class_defaults(comp_path, ["CompilationConfig", "CUDAGraphConfig"])
        if "cudagraph_mode" in comp and isinstance(comp["cudagraph_mode"], str):
            cm = comp["cudagraph_mode"].lower()
            if "full_and_piecewise" in cm:
                _record(out, prov, "hip_graph_mode", "full_and_piecewise", src_tag)
            elif "piecewise" in cm:
                _record(out, prov, "hip_graph_mode", "piecewise", src_tag)
            elif "full" in cm:
                _record(out, prov, "hip_graph_mode", "full_decode_only", src_tag)
            elif "none" in cm:
                _record(out, prov, "hip_graph_mode", "none", src_tag)
        if "cudagraph_capture_sizes" in comp and isinstance(comp["cudagraph_capture_sizes"], list) and comp["cudagraph_capture_sizes"]:
            _record(out, prov, "hip_graph_buckets", sorted(int(x) for x in comp["cudagraph_capture_sizes"]), src_tag)
        elif "max_cudagraph_capture_size" in comp and isinstance(comp["max_cudagraph_capture_size"], int):
            _record(out, prov, "hip_graph_buckets", _generate_vllm_graph_buckets(comp["max_cudagraph_capture_size"]), src_tag)
        if "splitting_ops" in comp and isinstance(comp["splitting_ops"], list):
            _record(out, prov, "piecewise_splitting_ops", [str(x) for x in comp["splitting_ops"]], src_tag)
            _record(out, prov, "graph_pieces_per_layer", max(1, len(comp["splitting_ops"]) + 1), src_tag)
        if "custom_ops" in comp and isinstance(comp["custom_ops"], list):
            disabled_ops = [str(x) for x in comp["custom_ops"] if str(x).startswith("-")]
            if disabled_ops:
                _record(out, prov, "disabled_custom_ops", disabled_ops, src_tag)

    # 2.4 SpeculativeConfig
    spec_path = _find_first_file(root_dir, [
        "vllm/config/speculative.py",
        "vllm/config.py",
    ])
    if spec_path:
        src_tag = f"image_ast:{os.path.basename(spec_path)}"
        sp = _extract_class_defaults(spec_path, ["SpeculativeConfig"])
        if "method" in sp and isinstance(sp["method"], str):
            _record(out, prov, "spec_algorithm", sp["method"].lower(), src_tag)
        if "num_speculative_tokens" in sp and isinstance(sp["num_speculative_tokens"], int):
            _record(out, prov, "spec_num_steps", int(sp["num_speculative_tokens"]), src_tag)
            _record(out, prov, "spec_num_draft_tokens", int(sp["num_speculative_tokens"]) + 1, src_tag)
        if "disable_by_batch_size" in sp and isinstance(sp["disable_by_batch_size"], int):
            _record(out, prov, "spec_disable_by_batch_size", int(sp["disable_by_batch_size"]), src_tag)

    # 2.5 ParallelConfig & EPLB
    par_path = _find_first_file(root_dir, [
        "vllm/config/parallel.py",
        "vllm/config.py",
    ])
    if par_path:
        src_tag = f"image_ast:{os.path.basename(par_path)}"
        pc = _extract_class_defaults(par_path, ["ParallelConfig", "EPLBConfig"])
        if "enable_eplb" in pc and isinstance(pc["enable_eplb"], bool):
            _record(out, prov, "eplb_enabled", pc["enable_eplb"], src_tag)
        if "num_redundant_experts" in pc and isinstance(pc["num_redundant_experts"], int):
            _record(out, prov, "eplb_num_redundant_experts", int(pc["num_redundant_experts"]), src_tag)
        if "step_interval" in pc and isinstance(pc["step_interval"], int):
            _record(out, prov, "eplb_rebalance_interval", int(pc["step_interval"]), src_tag)
        if "all2all_backend" in pc and isinstance(pc["all2all_backend"], str):
            _record(out, prov, "moe_a2a_backend", pc["all2all_backend"].lower(), src_tag)
        if "enable_dbo" in pc and isinstance(pc["enable_dbo"], bool):
            _record(out, prov, "dbo_enabled", pc["enable_dbo"], src_tag)
            _record(out, prov, "tbo_enabled", pc["enable_dbo"], src_tag)
            _record(out, prov, "mori_overlap_mode", "tbo-sdma" if pc["enable_dbo"] else "serial", src_tag)
        if "enable_expert_parallel" in pc and isinstance(pc["enable_expert_parallel"], bool):
            _record(out, prov, "enable_expert_parallel", pc["enable_expert_parallel"], src_tag)

    # 2.6 V1 Scheduler & DP Coordinator
    v1_sched = _find_first_file(root_dir, [
        "vllm/v1/core/sched/scheduler.py",
        "vllm/core/scheduler.py",
    ])
    if v1_sched:
        src_tag = f"image_ast:{os.path.basename(v1_sched)}"
        try:
            with open(v1_sched, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            if "preempted_req" in txt or "running.pop()" in txt:
                _record(out, prov, "preemption_mode", "recompute_lifo", src_tag)
            _record(out, prov, "scheduler_policy", "unified_chunked", src_tag)
            is_v1 = ("/v1/" in v1_sched.replace("\\", "/"))
            _record(out, prov, "vllm_engine_version", "v1" if is_v1 else "v0", src_tag)
        except OSError:
            pass

    dp_client = _find_first_file(root_dir, [
        "vllm/v1/engine/core_client.py",
        "vllm/v1/engine/coordinator.py",
    ])
    if dp_client:
        src_tag = f"image_ast:{os.path.basename(dp_client)}"
        try:
            with open(dp_client, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            if "min(" in txt and ("reqs_in_flight" in txt or "num_waiting" in txt or "wave" in txt):
                _record(out, prov, "dp_lb_policy", "shortest_queue", src_tag)
            elif "num_tokens" in txt:
                _record(out, prov, "dp_lb_policy", "minimum_tokens", src_tag)
        except OSError:
            pass

    return out, prov


def extract_aiter_configs_from_tree(root_dir):
    """Parse AITER tuned GEMM / FMoE CSV tables inside image to extract tile, splitK, & 2-stage rules."""
    out = {}
    prov = {}
    if not root_dir or not os.path.isdir(root_dir):
        return out, prov

    gemm_rows = 0
    fmoe_rows = 0
    fmoe_2stage_votes = 0
    fmoe_1stage_votes = 0
    fmoe_block_m_vals = []
    gemm_rules = []
    fmoe_rules = []
    csv_files_seen = []

    def _to_int(v, default=0):
        try:
            s = str(v).strip()
            return int(float(s)) if s else default
        except Exception:
            return default

    for dirpath, _, fnames in os.walk(root_dir):
        for fn in sorted(fnames):
            if not fn.endswith(".csv"):
                continue
            low = fn.lower()
            dir_low = dirpath.lower()
            if "aiter" not in dir_low and not low.startswith("tuned_"):
                continue
            if not any(k in low for k in ("tuned_gemm", "tuned_fmoe", "fmoe", "gemm_a8w8", "gemm_a4w4")):
                continue
            full = os.path.join(dirpath, fn)
            csv_files_seen.append(fn)
            try:
                with open(full, "r", encoding="utf-8", errors="ignore", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if "fmoe" in low:
                            fmoe_rows += 1
                            # v0.5.19+ AITER tuned_fmoe.csv uses explicit `run_1stage` (0 = 2-stage kernel pair)
                            r1 = row.get("run_1stage")
                            run_1s = None
                            if r1 is not None and str(r1).strip() in ("0", "1"):
                                run_1s = int(str(r1).strip())
                                if run_1s == 0:
                                    fmoe_2stage_votes += 1
                                else:
                                    fmoe_1stage_votes += 1
                            else:
                                st = str(row.get("stage", row.get("is_2stage", row.get("kernelName", "")))).lower()
                                if "2stage" in st or st in ("2", "true", "1"):
                                    fmoe_2stage_votes += 1
                                    run_1s = 0
                            bm = _to_int(row.get("block_m") or row.get("block_size_M") or row.get("BM"), 0)
                            if bm > 0:
                                fmoe_block_m_vals.append(bm)
                            if len(fmoe_rules) < 300:
                                kspl = _to_int(row.get("ksplit") or row.get("splitK") or row.get("split_k"), 0)
                                kname = str(row.get("kernelName1") or row.get("kernelName") or "").strip()[:120]
                                if bm > 0 or kspl > 0 or kname:
                                    fmoe_rules.append({
                                        "token": _to_int(row.get("token") or row.get("M") or row.get("m"), 0),
                                        "model_dim": _to_int(row.get("model_dim") or row.get("H"), 0),
                                        "inter_dim": _to_int(row.get("inter_dim") or row.get("N"), 0),
                                        "expert": _to_int(row.get("expert") or row.get("E"), 0),
                                        "topk": _to_int(row.get("topk") or row.get("top_k"), 0),
                                        "block_m": bm,
                                        "ksplit": kspl,
                                        "run_1stage": run_1s,
                                        "kernel_name": kname,
                                    })
                        elif "gemm" in low:
                            gemm_rows += 1
                            if len(gemm_rules) < 300:
                                m_v = _to_int(row.get("M") or row.get("m"), 0)
                                n_v = _to_int(row.get("N") or row.get("n"), 0)
                                k_v = _to_int(row.get("K") or row.get("k"), 0)
                                sk_v = _to_int(row.get("splitK") or row.get("split_k") or row.get("ksplit"), 0)
                                bm_v = _to_int(row.get("block_m") or row.get("BM"), 0)
                                kname = str(row.get("kernelName") or row.get("kernel") or "").strip()[:120]
                                if m_v > 0 or n_v > 0:
                                    gemm_rules.append({
                                        "m": m_v,
                                        "n": n_v,
                                        "k": k_v,
                                        "splitk": sk_v,
                                        "block_m": bm_v,
                                        "kernel_name": kname,
                                    })
            except Exception:
                continue

    if csv_files_seen:
        src_tag = f"aiter_csv:{','.join(csv_files_seen[:4])}"
        _record(out, prov, "use_aiter", True, src_tag)
        _record(out, prov, "aiter_tuned_gemm_entries", gemm_rows, src_tag)
        _record(out, prov, "aiter_tuned_fmoe_entries", fmoe_rows, src_tag)
        if gemm_rules:
            _record(out, prov, "aiter_gemm_rules", gemm_rules, src_tag)
        if fmoe_rules:
            _record(out, prov, "aiter_fmoe_rules", fmoe_rules, src_tag)
        if fmoe_rows > 0:
            if fmoe_1stage_votes > 0:
                _record(out, prov, "aiter_fmoe_2stage", fmoe_2stage_votes > fmoe_1stage_votes, src_tag)
            elif fmoe_2stage_votes > 0:
                _record(out, prov, "aiter_fmoe_2stage", True, src_tag)
        if fmoe_block_m_vals:
            fmoe_block_m_vals.sort()
            _record(out, prov, "aiter_fmoe_block_m", fmoe_block_m_vals[len(fmoe_block_m_vals) // 2], src_tag)

    return out, prov


def extract_backend_plugins_from_tree(root_dir):
    """
    Detect operator supply-chain plugins in a rootfs/image: SGLang-ATOM plugin layer,
    TileLang custom kernels, hipBLASLt / FlashAttention-ROCm / Triton-AMD base libraries.
    """
    out = {}
    prov = {}
    if not root_dir or not os.path.isdir(root_dir):
        return out, prov

    detected = set()
    tilelang_roles = set()
    tilelang_files = []
    atom_files = []
    _kw_roles = [
        (("flash", "fmha"), "fmha_prefill"),
        (("rmsnorm", "rms_norm"), "glue_rmsnorm"),
        (("layernorm", "layer_norm"), "glue_layernorm"),
        (("swiglu", "silu", "geglu", "gelu", "activation", "act"), "activation"),
        (("rope", "rotary"), "glue_rope_kv"),
        (("kv_cache", "kvcache", "paged_kv"), "kv_cache"),
        (("quant", "fp8"), "quant_fp8"),
        (("dequant",), "dequant"),
        (("mla",), "mla_decode"),
        (("fmoe", "moe"), "fmoe_fp8"),
        (("topk", "top_k"), "topk"),
        (("sampler", "sampling"), "sampling"),
        (("indexer", "dsa"), "dsa_indexer"),
        (("attention", "paged_attn"), "paged_attn"),
    ]
    _pkg_markers = {
        "atom": ("atom", "atom_plugin", "atom_plugins"),
        "tilelang": ("tilelang",),
        "hipblaslt": ("hipblaslt",),
        "flash_attn_rocm": ("flash_attn", "flash-attn", "flash_attn_rocm"),
        "triton_amd": ("triton",),
        "aiter": ("aiter",),
        "mori": ("mori",),
        "rccl": ("rccl",),
    }
    scanned = 0
    max_files = 20000
    for dirpath, dirnames, fnames in os.walk(root_dir):
        if scanned >= max_files:
            break
        dir_low = dirpath.lower().replace("\\", "/")
        base_dir = os.path.basename(dir_low)
        for pkg, markers in _pkg_markers.items():
            for mk in markers:
                if base_dir == mk or base_dir.startswith(mk + "_") or base_dir.startswith(mk + "-") or base_dir.startswith(mk + "."):
                    if pkg == "atom":
                        atom_files.append(dirpath)
                    detected.add(pkg)
                    break
                if pkg in ("hipblaslt", "flash_attn_rocm", "aiter", "mori", "rccl") and ("/" + mk + "/" in "/" + dir_low + "/" or mk + "-" in base_dir):
                    detected.add(pkg)
                    break
        for fn in sorted(fnames):
            scanned += 1
            low = fn.lower()
            full = os.path.join(dirpath, fn)
            if low == "metadata" and base_dir.endswith(".dist-info"):
                for pkg, markers in _pkg_markers.items():
                    if any(base_dir.startswith(mk.replace("-", "_")) or base_dir.startswith(mk) for mk in markers):
                        detected.add(pkg)
            if low.endswith((".so", ".a", ".h", ".hpp")) and "hipblaslt" in low:
                detected.add("hipblaslt")
            if low.endswith((".so",)) and ("rccl" in low):
                detected.add("rccl")
            if low.endswith(".py") and scanned < max_files:
                is_candidate = ("tilelang" in dir_low) or ("tilelang" in low) or ("atom" in dir_low)
                if not is_candidate:
                    continue
                try:
                    if os.path.getsize(full) > 2 * 1024 * 1024:
                        continue
                    with open(full, "r", encoding="utf-8", errors="ignore") as f:
                        src = f.read()
                except OSError:
                    continue
                if "tilelang" in src.lower() and any(
                    k in src for k in ("@tilelang.jit", "import tilelang", "tilelang.language", "T.prim_func", "@tl.jit")
                ):
                    detected.add("tilelang")
                    tilelang_files.append(os.path.basename(full))
                    hint = (low + " " + dir_low).lower()
                    for kws, role in _kw_roles:
                        if any(kw in hint for kw in kws):
                            tilelang_roles.add(role)
                            break
                if "atom" in dir_low and ("register" in src.lower() or "backend" in src.lower()):
                    detected.add("atom")

    src_tag = "rootfs_backend_scan"
    if detected:
        _record(out, prov, "detected_operator_backends", sorted(detected), src_tag)
        if "atom" in detected:
            _record(out, prov, "use_atom", True, src_tag)
        if "tilelang" in detected:
            _record(out, prov, "use_tilelang", True, src_tag)
            if tilelang_roles:
                _record(out, prov, "tilelang_kernels", sorted(tilelang_roles), src_tag)
            _record(out, prov, "tilelang_kernel_files", sorted(set(tilelang_files))[:64], src_tag)
        if "hipblaslt" in detected:
            _record(out, prov, "use_hipblaslt", True, src_tag)
        if "flash_attn_rocm" in detected:
            _record(out, prov, "use_flash_attn_rocm", True, src_tag)
        if "triton_amd" in detected:
            _record(out, prov, "use_triton_amd", True, src_tag)
        if "mori" in detected:
            _record(out, prov, "use_mori", True, src_tag)
        if "rccl" in detected:
            _record(out, prov, "use_rccl", True, src_tag)
        if atom_files:
            _record(out, prov, "atom_plugin_files", sorted({os.path.basename(x) for x in atom_files})[:32], src_tag)
    return out, prov


# ---------------------------------------------------------------------------
# 3. Environment Variable & Launch Command Overlays
# ---------------------------------------------------------------------------
def _truthy(val):
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def apply_env_overlay(out, prov, env_map, source_tag="image_env"):
    """Map ROCm/SGLang/vLLM/AITER/MoRI environment variables onto profile parameters."""
    if not env_map:
        return
    if "SGLANG_USE_AITER" in env_map:
        v = _truthy(env_map["SGLANG_USE_AITER"])
        _record(out, prov, "use_aiter", v, f"{source_tag}:SGLANG_USE_AITER")
        _record(out, prov, "aiter_mla", v, f"{source_tag}:SGLANG_USE_AITER")
        _record(out, prov, "aiter_moe", v, f"{source_tag}:SGLANG_USE_AITER")
    if "VLLM_ROCM_USE_AITER" in env_map:
        v = _truthy(env_map["VLLM_ROCM_USE_AITER"])
        _record(out, prov, "use_aiter", v, f"{source_tag}:VLLM_ROCM_USE_AITER")
    for env_k, prof_k in [
        ("VLLM_ROCM_USE_AITER_MLA", "aiter_mla"),
        ("VLLM_ROCM_USE_AITER_MOE", "aiter_moe"),
        ("VLLM_ROCM_USE_AITER_PAGED_ATTN", "aiter_paged_attn"),
        ("VLLM_ROCM_USE_AITER_RMSNORM", "fused_allreduce_rmsnorm"),
        ("SGLANG_ENABLE_TORCH_COMPILE", "torch_compile_enabled"),
    ]:
        if env_k in env_map:
            _record(out, prov, prof_k, _truthy(env_map[env_k]), f"{source_tag}:{env_k}")
    if "VLLM_ALL2ALL_BACKEND" in env_map:
        _record(out, prov, "moe_a2a_backend", env_map["VLLM_ALL2ALL_BACKEND"].lower(), f"{source_tag}:VLLM_ALL2ALL_BACKEND")
    if "SGLANG_MORI_QUANT" in env_map:
        _record(out, prov, "mori_quant", env_map["SGLANG_MORI_QUANT"].lower(), f"{source_tag}:SGLANG_MORI_QUANT")
    if "SGLANG_DP_ROUTING_POLICY" in env_map:
        _record(out, prov, "dp_lb_policy", env_map["SGLANG_DP_ROUTING_POLICY"].lower(), f"{source_tag}:SGLANG_DP_ROUTING_POLICY")
    for env_k in ("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "ROCM_QUICK_REDUCE_QUANTIZATION"):
        if env_k in env_map:
            _record(out, prov, "quick_reduce_quant", env_map[env_k].strip().lower(), f"{source_tag}:{env_k}")
    if "SGLANG_ROCM_FUSED_DECODE_MLA" in env_map:
        _record(out, prov, "fused_decode_mla", _truthy(env_map["SGLANG_ROCM_FUSED_DECODE_MLA"]), f"{source_tag}:SGLANG_ROCM_FUSED_DECODE_MLA")
    if "VLLM_ROCM_USE_AITER_FP8BMM" in env_map:
        _record(out, prov, "aiter_fp8bmm", _truthy(env_map["VLLM_ROCM_USE_AITER_FP8BMM"]), f"{source_tag}:VLLM_ROCM_USE_AITER_FP8BMM")
    for env_k in ("VLLM_USE_AITER_UNIFIED_ATTENTION", "VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION"):
        if env_k in env_map:
            _record(out, prov, "aiter_unified_attention", _truthy(env_map[env_k]), f"{source_tag}:{env_k}")
    for env_k, prof_k in [
        ("VLLM_ROCM_USE_AITER_MHA", "aiter_mha"),
        ("VLLM_ROCM_USE_AITER_FP4BMM", "aiter_fp4bmm"),
        ("VLLM_USE_AITER_TRITON_ROPE", "aiter_triton_rope"),
        ("VLLM_USE_AITER_TRITON_LINEAR", "aiter_triton_linear"),
        ("VLLM_V1_USE_PREFILL_DECODE_ATTENTION", "vllm_prefill_decode_attention"),
    ]:
        if env_k in env_map:
            _record(out, prov, prof_k, _truthy(env_map[env_k]), f"{source_tag}:{env_k}")
    if "VLLM_USE_V2_MODEL_RUNNER" in env_map:
        _record(out, prov, "vllm_model_runner", "v2" if _truthy(env_map["VLLM_USE_V2_MODEL_RUNNER"]) else "v1", f"{source_tag}:VLLM_USE_V2_MODEL_RUNNER")
    if "SGLANG_DISABLE_CUDAGRAPH" in env_map and _truthy(env_map["SGLANG_DISABLE_CUDAGRAPH"]):
        _record(out, prov, "hip_graph_mode", "none", f"{source_tag}:SGLANG_DISABLE_CUDAGRAPH")
    # Operator supply-chain backend switches: SGLang-ATOM / TileLang / ROCm base libraries
    for env_k, prof_k in [
        ("SGLANG_USE_ATOM", "use_atom"),
        ("SGLANG_ROCM_USE_ATOM", "use_atom"),
        ("ATOM_ENABLED", "use_atom"),
        ("SGLANG_USE_TILELANG", "use_tilelang"),
        ("VLLM_ROCM_USE_TILELANG", "use_tilelang"),
        ("TILELANG_ENABLED", "use_tilelang"),
        ("VLLM_ROCM_USE_HIPBLASLT", "use_hipblaslt"),
        ("HIPBLASLT_ENABLED", "use_hipblaslt"),
        ("VLLM_ROCM_USE_FLASH_ATTN", "use_flash_attn_rocm"),
        ("FLASH_ATTN_ROCM_ENABLED", "use_flash_attn_rocm"),
        ("VLLM_USE_TRITON_FLASH_ATTN", "use_triton_amd"),
        ("SGLANG_USE_TRITON", "use_triton_amd"),
        ("VLLM_USE_TRITON", "use_triton_amd"),
    ]:
        if env_k in env_map:
            _record(out, prov, prof_k, _truthy(env_map[env_k]), f"{source_tag}:{env_k}")
    for env_k, prof_k in [
        ("ATOM_PLUGINS", "atom_plugins"),
        ("SGLANG_TILELANG_KERNELS", "tilelang_kernels"),
        ("TILELANG_KERNELS", "tilelang_kernels"),
        ("PREFER_TILELANG_ROLES", "prefer_tilelang_roles"),
        ("DISABLED_BACKENDS", "disabled_backends"),
    ]:
        if env_k in env_map:
            vals = [x.strip().lower().replace("-", "_") for x in env_map[env_k].split(",") if x.strip()]
            _record(out, prov, prof_k, vals, f"{source_tag}:{env_k}")
    if "OPERATOR_BACKENDS" in env_map:
        try:
            import json as _json
            ob = _json.loads(env_map["OPERATOR_BACKENDS"])
            if isinstance(ob, dict):
                _record(out, prov, "operator_backends", ob, f"{source_tag}:OPERATOR_BACKENDS")
        except Exception:
            pass


def parse_launch_command(launch_cmd):
    """
    Parse a real SGLang (`python3 -m sglang.launch_server ...`) or vLLM (`vllm serve ...`)
    launch command string into inline env vars and normalized profile overrides.
    """
    if not launch_cmd or not launch_cmd.strip():
        return {}, {}, {}

    tokens = shlex.split(launch_cmd)
    inline_env = {}
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        k, v = tokens[idx].split("=", 1)
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            inline_env[k] = v
            idx += 1
        else:
            break

    def _is_flag_tok(t):
        if not t.startswith("-") or t == "-":
            return False
        return re.match(r"^-\d+(?:\.\d+)?$", t) is None
    
    flags = {}
    rest = tokens[idx:]
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok[2:].split("=", 1)
                flags[k.replace("-", "_")] = v
                i += 1
            else:
                k = tok[2:].replace("-", "_")
                vals = []
                j = i + 1
                while j < len(rest) and not _is_flag_tok(rest[j]):
                    vals.append(rest[j])
                    j += 1
                if not vals:
                    flags[k] = True
                elif len(vals) == 1:
                    flags[k] = vals[0]
                else:
                    flags[k] = vals
                i = j
        elif tok in ("-tp", "-dp", "-ep", "-pp"):
            k = tok[1:]
            if i + 1 < len(rest) and not rest[i + 1].startswith("-"):
                flags[k] = rest[i + 1]
                i += 2
            else:
                flags[k] = True
                i += 1
        else:
            i += 1

    overrides = {}
    prov = {}
    tag = "launch_cmd"

    def _int(k):
        try:
            return int(flags[k])
        except Exception:
            return None

    def _float(k):
        try:
            return float(flags[k])
        except Exception:
            return None

    def _bool(k):
        v = flags.get(k)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            low = v.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
        return None

    # KV Cache & Memory
    if "page_size" in flags:
        _record(overrides, prov, "kv_block_size", _int("page_size"), f"{tag}:--page-size")
    if "block_size" in flags:
        _record(overrides, prov, "kv_block_size", _int("block_size"), f"{tag}:--block-size")
    if "mem_fraction_static" in flags:
        _record(overrides, prov, "gpu_mem_utilization", _float("mem_fraction_static"), f"{tag}:--mem-fraction-static")
    if "gpu_memory_utilization" in flags:
        _record(overrides, prov, "gpu_mem_utilization", _float("gpu_memory_utilization"), f"{tag}:--gpu-memory-utilization")
    if "kv_cache_dtype" in flags:
        _record(overrides, prov, "kv_cache_dtype", str(flags["kv_cache_dtype"]).lower(), f"{tag}:--kv-cache-dtype")
    if "schedule_conservativeness" in flags:
        _record(overrides, prov, "schedule_conservativeness", _float("schedule_conservativeness"), f"{tag}:--schedule-conservativeness")
    if flags.get("disable_radix_cache") is True:
        _record(overrides, prov, "prefix_cache_enabled", False, f"{tag}:--disable-radix-cache")
        _record(overrides, prov, "prefix_cache_type", "none", f"{tag}:--disable-radix-cache")
    if flags.get("no_enable_prefix_caching") is True:
        _record(overrides, prov, "prefix_cache_enabled", False, f"{tag}:--no-enable-prefix-caching")
        _record(overrides, prov, "prefix_cache_type", "none", f"{tag}:--no-enable-prefix-caching")
    if flags.get("enable_prefix_caching") is True:
        _record(overrides, prov, "prefix_cache_enabled", True, f"{tag}:--enable-prefix-caching")

    # Batching & Scheduling
    if "chunked_prefill_size" in flags:
        _record(overrides, prov, "chunked_prefill_size", _int("chunked_prefill_size"), f"{tag}:--chunked-prefill-size")
    if "max_num_batched_tokens" in flags:
        v = _int("max_num_batched_tokens")
        _record(overrides, prov, "chunked_prefill_size", v, f"{tag}:--max-num-batched-tokens")
        _record(overrides, prov, "max_num_batched_tokens", v, f"{tag}:--max-num-batched-tokens")
    if "max_prefill_tokens" in flags:
        _record(overrides, prov, "max_prefill_tokens", _int("max_prefill_tokens"), f"{tag}:--max-prefill-tokens")
    if "max_running_requests" in flags:
        _record(overrides, prov, "max_running_requests", _int("max_running_requests"), f"{tag}:--max-running-requests")
    if "max_num_seqs" in flags:
        _record(overrides, prov, "max_running_requests", _int("max_num_seqs"), f"{tag}:--max-num-seqs")
    if "enable_mixed_chunk" in flags and _bool("enable_mixed_chunk") is not None:
        _record(overrides, prov, "enable_mixed_chunk", _bool("enable_mixed_chunk"), f"{tag}:--enable-mixed-chunk")
    if _bool("disable_mixed_chunk") is True:
        _record(overrides, prov, "enable_mixed_chunk", False, f"{tag}:--disable-mixed-chunk")
    if "enable_chunked_prefill" in flags and _bool("enable_chunked_prefill") is not None:
        _record(overrides, prov, "enable_mixed_chunk", _bool("enable_chunked_prefill"), f"{tag}:--enable-chunked-prefill")
    if _bool("no_enable_chunked_prefill") is True or _bool("disable_chunked_prefill") is True:
        _record(overrides, prov, "enable_mixed_chunk", False, f"{tag}:--no-enable-chunked-prefill")
    if "max_model_len" in flags and _int("max_model_len") is not None:
        _record(overrides, prov, "max_model_len", _int("max_model_len"), f"{tag}:--max-model-len")
    if "quantization" in flags and isinstance(flags["quantization"], str):
        _record(overrides, prov, "quantization", flags["quantization"].strip().lower(), f"{tag}:--quantization")
    if _bool("disable_cuda_graph_padding") is True:
        _record(overrides, prov, "disable_cuda_graph_padding", True, f"{tag}:--disable-cuda-graph-padding")
    if "long_prefill_token_threshold" in flags:
        _record(overrides, prov, "long_prefill_token_threshold", _int("long_prefill_token_threshold"), f"{tag}:--long-prefill-token-threshold")
    if "schedule_policy" in flags:
        _record(overrides, prov, "queue_policy", str(flags["schedule_policy"]).lower(), f"{tag}:--schedule-policy")
    if flags.get("disable_overlap_schedule") is True:
        _record(overrides, prov, "overlap_scheduler", False, f"{tag}:--disable-overlap-schedule")
    if flags.get("async_scheduling") is True:
        _record(overrides, prov, "overlap_scheduler", True, f"{tag}:--async-scheduling")
    if flags.get("no_async_scheduling") is True:
        _record(overrides, prov, "overlap_scheduler", False, f"{tag}:--no-async-scheduling")

    # Graph capture
    if flags.get("disable_cuda_graph") is True or flags.get("enforce_eager") is True:
        _record(overrides, prov, "hip_graph_mode", "none", f"{tag}:--disable-cuda-graph/--enforce-eager")
    if flags.get("enable_piecewise_cuda_graph") is True:
        _record(overrides, prov, "hip_graph_mode", "full_and_piecewise", f"{tag}:--enable-piecewise-cuda-graph")
    if "cuda_graph_bs" in flags:
        raw_bs = flags["cuda_graph_bs"]
        if isinstance(raw_bs, list):
            bs_list = [int(x) for x in raw_bs if str(x).isdigit()]
        else:
            bs_list = [int(x) for x in re.split(r"[,\s]+", str(raw_bs)) if x.isdigit()]
        if bs_list:
            _record(overrides, prov, "hip_graph_buckets", sorted(bs_list), f"{tag}:--cuda-graph-bs")
    elif "cuda_graph_max_bs" in flags:
        mb = _int("cuda_graph_max_bs")
        if mb:
            _record(overrides, prov, "hip_graph_buckets", _generate_sglang_graph_buckets(mb), f"{tag}:--cuda-graph-max-bs")

    if "compilation_config" in flags and isinstance(flags["compilation_config"], str):
        try:
            cc = json.loads(flags["compilation_config"])
            if "cudagraph_mode" in cc:
                cm = str(cc["cudagraph_mode"]).lower()
                if "full_and_piecewise" in cm:
                    cm_norm = "full_and_piecewise"
                elif "piecewise" in cm:
                    cm_norm = "piecewise"
                elif cm == "full" or "full_decode" in cm:
                    cm_norm = "full_decode_only"
                elif "none" in cm:
                    cm_norm = "none"
                else:
                    cm_norm = cm
                _record(overrides, prov, "hip_graph_mode", cm_norm, f"{tag}:--compilation-config")
            if "cudagraph_capture_sizes" in cc and isinstance(cc["cudagraph_capture_sizes"], list):
                _record(overrides, prov, "hip_graph_buckets", sorted(int(x) for x in cc["cudagraph_capture_sizes"]), f"{tag}:--compilation-config")
            if "custom_ops" in cc and isinstance(cc["custom_ops"], list):
                cops = [str(x).strip() for x in cc["custom_ops"]]
                _record(overrides, prov, "compilation_custom_ops", cops, f"{tag}:--compilation-config")
                disabled = [x for x in cops if x.startswith("-")]
                if disabled:
                    _record(overrides, prov, "disabled_custom_ops", disabled, f"{tag}:--compilation-config")
                if "-rms_norm" in cops:
                    _record(overrides, prov, "fused_allreduce_rmsnorm", False, f"{tag}:--compilation-config")
                if "-quant_fp8" in cops:
                    _record(overrides, prov, "custom_quant_fp8", False, f"{tag}:--compilation-config")
        except Exception:
            pass

    # Parallelism flags (TP / DP / EP)
    for fk in ("tp", "tp_size", "tensor_parallel_size"):
        if fk in flags and _int(fk) is not None:
            _record(overrides, prov, "tp_size", _int(fk), f"{tag}:--{fk.replace('_', '-')}")
    for fk in ("dp", "dp_size", "data_parallel_size"):
        if fk in flags and _int(fk) is not None:
            _record(overrides, prov, "dp_size", _int(fk), f"{tag}:--{fk.replace('_', '-')}")
    for fk in ("ep", "ep_size"):
        if fk in flags and _int(fk) is not None:
            _record(overrides, prov, "ep_size", _int(fk), f"{tag}:--{fk.replace('_', '-')}")
    if "data_parallel_size_local" in flags and _int("data_parallel_size_local") is not None:
        _record(overrides, prov, "data_parallel_size_local", _int("data_parallel_size_local"), f"{tag}:--data-parallel-size-local")
    if _bool("enable_expert_parallel") is True:
        _record(overrides, prov, "enable_expert_parallel", True, f"{tag}:--enable-expert-parallel")
    if _bool("enable_dp_attention") is True:
        _record(overrides, prov, "enable_dp_attention", True, f"{tag}:--enable-dp-attention")

    # Speculative Decoding
    if "speculative_algorithm" in flags:
        _record(overrides, prov, "spec_algorithm", str(flags["speculative_algorithm"]).lower(), f"{tag}:--speculative-algorithm")
    if "speculative_num_steps" in flags:
        _record(overrides, prov, "spec_num_steps", _int("speculative_num_steps"), f"{tag}:--speculative-num-steps")
    if "speculative_eagle_topk" in flags:
        _record(overrides, prov, "spec_eagle_topk", _int("speculative_eagle_topk"), f"{tag}:--speculative-eagle-topk")
    if "speculative_num_draft_tokens" in flags:
        _record(overrides, prov, "spec_num_draft_tokens", _int("speculative_num_draft_tokens"), f"{tag}:--speculative-num-draft-tokens")
    if "speculative_draft_model_path" in flags and isinstance(flags["speculative_draft_model_path"], str):
        _record(overrides, prov, "spec_draft_model_path", flags["speculative_draft_model_path"], f"{tag}:--speculative-draft-model-path")
    if "speculative_config" in flags and isinstance(flags["speculative_config"], str):
        try:
            sc = json.loads(flags["speculative_config"])
            if "method" in sc:
                _record(overrides, prov, "spec_algorithm", str(sc["method"]).lower(), f"{tag}:--speculative-config")
            if "num_speculative_tokens" in sc:
                nst = int(sc["num_speculative_tokens"])
                _record(overrides, prov, "spec_num_steps", nst, f"{tag}:--speculative-config")
                _record(overrides, prov, "spec_num_draft_tokens", nst + 1, f"{tag}:--speculative-config")
            if "disable_by_batch_size" in sc:
                _record(overrides, prov, "spec_disable_by_batch_size", int(sc["disable_by_batch_size"]), f"{tag}:--speculative-config")
        except Exception:
            pass

    # Load Balancing, EPLB & MoE A2A
    if "load_balance_method" in flags:
        _record(overrides, prov, "dp_lb_policy", str(flags["load_balance_method"]).lower(), f"{tag}:--load-balance-method")
    if flags.get("enable_eplb") is True:
        _record(overrides, prov, "eplb_enabled", True, f"{tag}:--enable-eplb")
    if "ep_num_redundant_experts" in flags:
        _record(overrides, prov, "eplb_num_redundant_experts", _int("ep_num_redundant_experts"), f"{tag}:--ep-num-redundant-experts")
    if "eplb_rebalance_num_iterations" in flags:
        _record(overrides, prov, "eplb_rebalance_interval", _int("eplb_rebalance_num_iterations"), f"{tag}:--eplb-rebalance-num-iterations")
    if "eplb_config" in flags and isinstance(flags["eplb_config"], str):
        try:
            ec = json.loads(flags["eplb_config"])
            if "num_redundant_experts" in ec:
                _record(overrides, prov, "eplb_num_redundant_experts", int(ec["num_redundant_experts"]), f"{tag}:--eplb-config")
            if "step_interval" in ec:
                _record(overrides, prov, "eplb_rebalance_interval", int(ec["step_interval"]), f"{tag}:--eplb-config")
        except Exception:
            pass
    if "moe_a2a_backend" in flags:
        _record(overrides, prov, "moe_a2a_backend", str(flags["moe_a2a_backend"]).lower(), f"{tag}:--moe-a2a-backend")
    if "all2all_backend" in flags:
        _record(overrides, prov, "moe_a2a_backend", str(flags["all2all_backend"]).lower(), f"{tag}:--all2all-backend")
    if "deepep_mode" in flags:
        _record(overrides, prov, "deepep_mode", str(flags["deepep_mode"]).lower(), f"{tag}:--deepep-mode")
    if "enable_two_batch_overlap" in flags and _bool("enable_two_batch_overlap") is not None:
        v_tbo = _bool("enable_two_batch_overlap")
        _record(overrides, prov, "tbo_enabled", v_tbo, f"{tag}:--enable-two-batch-overlap")
        _record(overrides, prov, "mori_overlap_mode", "tbo-sdma" if v_tbo else "serial", f"{tag}:--enable-two-batch-overlap")
    if _bool("disable_two_batch_overlap") is True:
        _record(overrides, prov, "tbo_enabled", False, f"{tag}:--disable-two-batch-overlap")
        _record(overrides, prov, "mori_overlap_mode", "serial", f"{tag}:--disable-two-batch-overlap")
    if "enable_dbo" in flags and _bool("enable_dbo") is not None:
        v_dbo = _bool("enable_dbo")
        _record(overrides, prov, "dbo_enabled", v_dbo, f"{tag}:--enable-dbo")
        _record(overrides, prov, "tbo_enabled", v_dbo, f"{tag}:--enable-dbo")
        _record(overrides, prov, "mori_overlap_mode", "tbo-sdma" if v_dbo else "serial", f"{tag}:--enable-dbo")
    if "dbo_decode_token_threshold" in flags and _int("dbo_decode_token_threshold") is not None:
        _record(overrides, prov, "dbo_decode_token_threshold", _int("dbo_decode_token_threshold"), f"{tag}:--dbo-decode-token-threshold")
    if "attention_backend" in flags:
        _record(overrides, prov, "attention_backend", str(flags["attention_backend"]).lower(), f"{tag}:--attention-backend")

    apply_env_overlay(overrides, prov, inline_env, source_tag="launch_cmd_env")
    return overrides, prov, inline_env


# ---------------------------------------------------------------------------
# 4. Docker Container Zero-GPU Copy + Optional CPU Python Introspection
# ---------------------------------------------------------------------------
_DOCKER_COPY_CANDIDATES = [
    # SGLang
    "/usr/local/lib/python3.12/dist-packages/sglang/srt",
    "/usr/local/lib/python3.10/dist-packages/sglang/srt",
    "/opt/venv/lib/python3.12/site-packages/sglang/srt",
    "/sgl-workspace/sglang/python/sglang/srt",
    # vLLM
    "/usr/local/lib/python3.12/dist-packages/vllm/config",
    "/usr/local/lib/python3.12/dist-packages/vllm/v1",
    "/usr/local/lib/python3.12/dist-packages/vllm/engine",
    "/usr/local/lib/python3.10/dist-packages/vllm/config",
    "/usr/local/lib/python3.10/dist-packages/vllm/v1",
    "/opt/venv/lib/python3.12/site-packages/vllm/config",
    "/opt/venv/lib/python3.12/site-packages/vllm/v1",
    "/vllm-workspace/vllm/config",
    "/vllm-workspace/vllm/v1",
    # AITER configs
    "/usr/local/lib/python3.12/dist-packages/aiter/configs",
    "/usr/local/lib/python3.10/dist-packages/aiter/configs",
    "/opt/aiter/aiter/configs",
    # lmsysorg/sglang-rocm:* images keep AITER as an editable checkout under /sgl-workspace
    "/sgl-workspace/aiter/aiter/configs",
]


def _run_cpu_python_probe_in_docker(image, framework):
    """
    Optional CPU-only Python introspection inside container (`--probe-python`).

    Zero GPU is available in the dry-run container, so this probe never requires
    ROCm/CUDA devices:
      * package versions come from `importlib.metadata` (works even when `import aiter`
        fails on `rocminfo` in a GPU-less container);
      * SGLang v0.5.19+ declares `ServerArgs` as a `msgspec.Struct` (not a dataclass),
        so scalar defaults are read through `inspect.signature(cls)` (dataclass path kept);
      * vLLM config classes keep the dataclass path;
      * path/env facts (AITER tuned CSV count, GPU_ARCH env, tilelang/mori roots) are added
        so the caller can tell whether operator supply-chain plugins exist in the image.
    """
    probe_code = r"""
import json, os, inspect, dataclasses
import importlib.metadata as md

res = {}

def _ver(names):
    for n in names:
        try:
            return md.version(n)
        except Exception:
            pass
    return None

_versions = {
    "sglang": _ver(["sglang"]),
    "vllm": _ver(["vllm"]),
    "aiter": _ver(["amd-aiter", "aiter"]),
    "torch": _ver(["torch"]),
    "triton": _ver(["triton", "pytorch-triton-rocm"]),
    "tilelang": _ver(["tilelang"]),
    "mori": _ver(["amd-mori", "mori"]),
    "sgl_kernel": _ver(["sglang-kernel", "sgl-kernel"]),
    "flash_attn": _ver(["flash-attn", "flash_attn"]),
}
res["versions"] = {k: v for k, v in _versions.items() if v}

for pkg in ("sglang", "vllm"):
    try:
        m = __import__(pkg)
        res[pkg + "_version"] = getattr(m, "__version__", None) or _versions.get(pkg) or "installed"
    except Exception as e:
        res[pkg + "_err"] = type(e).__name__ + ": " + str(e)[:100]

def _field_defaults(cls):
    out = {}
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if f.default is not dataclasses.MISSING and isinstance(f.default, (int, float, str, bool)):
                out[f.name] = f.default
        return out
    try:
        sig = inspect.signature(cls)
    except Exception as e:
        res.setdefault("probe_errors", []).append(cls.__name__ + ": " + type(e).__name__ + ": " + str(e)[:80])
        return out
    for name, p in sig.parameters.items():
        d = p.default
        if d is not inspect.Parameter.empty and isinstance(d, (int, float, str, bool)):
            out[name] = d
    res.setdefault("field_counts", {})[cls.__name__] = len(sig.parameters)
    return out

if "sglang_version" in res:
    try:
        from sglang.srt.server_args import ServerArgs
        res["server_args"] = _field_defaults(ServerArgs)
    except Exception as e:
        res["sglang_probe_err"] = type(e).__name__ + ": " + str(e)[:100]
if "vllm_version" in res:
    try:
        from vllm.config import CacheConfig, SchedulerConfig, CompilationConfig
        for cls in (CacheConfig, SchedulerConfig, CompilationConfig):
            res[cls.__name__] = _field_defaults(cls)
    except Exception as e:
        res["vllm_probe_err"] = type(e).__name__ + ": " + str(e)[:100]

for env_k in ("GPU_ARCH", "GPU_ARCH_LIST", "AITER_ROCM_ARCH", "PYTORCH_ROCM_ARCH", "ROCM_PATH"):
    if os.environ.get(env_k):
        res.setdefault("env", {})[env_k] = os.environ[env_k]
res["paths"] = {
    "aiter_dir": os.path.isdir("/sgl-workspace/aiter"),
    "aiter_configs_n": (len(os.listdir("/sgl-workspace/aiter/aiter/configs")) if os.path.isdir("/sgl-workspace/aiter/aiter/configs") else 0),
    "tilelang_dir": os.path.isdir("/opt/tilelang"),
    "mori_dir": os.path.isdir("/sgl-workspace/mori"),
}
print("__HSIM_PROBE_JSON__" + json.dumps(res))
"""
    cmd = [
        "docker", "run", "--rm",
        "-e", "HIP_VISIBLE_DEVICES=",
        "-e", "CUDA_VISIBLE_DEVICES=",
        "--entrypoint", "python3",
        image, "-c", probe_code,
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if p.returncode == 0 and p.stdout.strip():
            marker = "__HSIM_PROBE_JSON__"
            for line in reversed(p.stdout.strip().splitlines()):
                if line.startswith(marker):
                    return json.loads(line[len(marker):])
            for line in reversed(p.stdout.strip().splitlines()):
                if line.strip().startswith("{"):
                    return json.loads(line.strip())
    except Exception:
        pass
    return {}


def _apply_probe_overlay(extracted, prov, probe_data, fw):
    """
    Merge CPU-only Python probe results (SGLang `ServerArgs` / vLLM config class defaults,
    package versions) into the profile dicts. Returns (fw_ver, aiter_ver).
    """
    if not probe_data:
        return None, None
    versions = probe_data.get("versions") or {}
    tag = "python_probe"

    def _pick_ver(*keys):
        for k in keys:
            v = versions.get(k) or probe_data.get(f"{k}_version")
            if v and str(v).lower() not in ("unknown", "installed"):
                return v
        return None

    fw_ver = _pick_ver(fw)
    aiter_ver = _pick_ver("aiter")
    sa_p = probe_data.get("server_args")
    if not isinstance(sa_p, dict) or not sa_p:
        return fw_ver, aiter_ver

    # (ServerArgs field, profile key, type coercion)
    _direct = [
        ("page_size", "kv_block_size", int),
        ("mem_fraction_static", "gpu_mem_utilization", float),
        ("kv_cache_dtype", "kv_cache_dtype", str),
        ("schedule_conservativeness", "schedule_conservativeness", float),
        ("chunked_prefill_size", "chunked_prefill_size", int),
        ("max_prefill_tokens", "max_prefill_tokens", int),
        ("max_running_requests", "max_running_requests", int),
        ("enable_mixed_chunk", "enable_mixed_chunk", bool),
        ("schedule_policy", "queue_policy", str),
        ("enable_eplb", "eplb_enabled", bool),
        ("ep_num_redundant_experts", "eplb_num_redundant_experts", int),
        ("eplb_rebalance_num_iterations", "eplb_rebalance_interval", int),
        ("load_balance_method", "dp_lb_policy", str),
        ("speculative_algorithm", "spec_algorithm", str),
        ("speculative_num_steps", "spec_num_steps", int),
        ("speculative_eagle_topk", "spec_eagle_topk", int),
        ("speculative_num_draft_tokens", "spec_num_draft_tokens", int),
        ("enable_two_batch_overlap", "tbo_enabled", bool),
    ]
    for src_k, dst_k, cast in _direct:
        if src_k not in sa_p or sa_p[src_k] is None:
            continue
        v = sa_p[src_k]
        try:
            if cast is int:
                if isinstance(v, bool) or not isinstance(v, int):
                    continue
                v = int(v)
                if v <= 0 and dst_k != "eplb_num_redundant_experts":
                    continue
            elif cast is float:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                v = float(v)
            elif cast is bool:
                if not isinstance(v, bool):
                    continue
            elif cast is str:
                if not isinstance(v, str):
                    continue
                v = v.strip().lower()
                if not v:
                    continue
        except Exception:
            continue
        if dst_k == "dp_lb_policy" and v in ("auto", "none"):
            continue
        if dst_k == "spec_algorithm" and v in ("none", ""):
            continue
        _record(extracted, prov, dst_k, v, f"{tag}:ServerArgs.{src_k}")

    # Boolean-derived fields
    if isinstance(sa_p.get("disable_radix_cache"), bool):
        off = sa_p["disable_radix_cache"]
        _record(extracted, prov, "prefix_cache_enabled", not off, f"{tag}:ServerArgs.disable_radix_cache")
        _record(extracted, prov, "prefix_cache_type", "none" if off else "radix", f"{tag}:ServerArgs.disable_radix_cache")
    if isinstance(sa_p.get("disable_overlap_schedule"), bool):
        _record(extracted, prov, "overlap_scheduler", not sa_p["disable_overlap_schedule"], f"{tag}:ServerArgs.disable_overlap_schedule")
    if isinstance(sa_p.get("enable_two_batch_overlap"), bool):
        _record(extracted, prov, "mori_overlap_mode", "tbo-sdma" if sa_p["enable_two_batch_overlap"] else "serial", f"{tag}:ServerArgs.enable_two_batch_overlap")
    if isinstance(sa_p.get("disable_cuda_graph"), bool):
        mode = "none" if sa_p["disable_cuda_graph"] else "full_decode_only"
        _record(extracted, prov, "hip_graph_mode", mode, f"{tag}:ServerArgs.disable_cuda_graph")
    if isinstance(sa_p.get("moe_a2a_backend"), str) and sa_p["moe_a2a_backend"].strip().lower() not in ("", "none"):
        _record(extracted, prov, "moe_a2a_backend", sa_p["moe_a2a_backend"].strip().lower(), f"{tag}:ServerArgs.moe_a2a_backend")
    return fw_ver, aiter_ver


# ---------------------------------------------------------------------------
# 5. Unified Orchestrator: Build Complete Extracted Framework Profile
# ---------------------------------------------------------------------------
def _detect_framework_name(root_dir=None, image=None, env_map=None, launch_cmd=""):
    hints = " ".join([
        str(image or ""),
        str(launch_cmd or ""),
        " ".join((env_map or {}).keys()),
    ]).lower()
    if root_dir and os.path.isdir(root_dir):
        if _find_first_file(root_dir, ["sglang/srt/server_args.py", "srt/server_args.py"]):
            return "sglang"
        if _find_first_file(root_dir, ["vllm/config/scheduler.py", "vllm/v1/core/sched/scheduler.py", "vllm/config/cache.py"]):
            return "vllm"
    if "vllm" in hints and "sglang" not in hints:
        return "vllm"
    return "sglang"


def extract_framework_profile(
    from_docker="",
    from_rootfs="",
    framework_hint="",
    launch_cmd="",
    probe_python=False,
    probe_data=None,
):
    """
    Extract a complete, provenance-tracked framework behavior profile from a Docker image
    and/or local rootfs + optional launch command, with zero GPU required.

    `probe_data` lets a caller that already ran `_run_cpu_python_probe_in_docker` reuse the
    result instead of launching the container a second time.
    """
    try:
        from .adapter import load_framework_profile
    except ImportError:
        from adapter import load_framework_profile

    env_map = {}
    docker_meta = {}
    probe_data = dict(probe_data) if probe_data else {}
    extracted = {}
    prov = {}

    tmp_ctx = None
    scan_dir = from_rootfs

    try:
        if from_docker:
            if not shutil.which("docker"):
                raise RuntimeError("`docker` CLI not found in PATH; use `--from-rootfs <dir>` on air-gapped hosts.")
            # 1) docker inspect (zero container startup)
            raw = subprocess.check_output(["docker", "inspect", from_docker], text=True)
            info = json.loads(raw)[0]
            for kv in (info.get("Config", {}).get("Env", []) or []):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    env_map[k] = v
            docker_meta = {
                "image": from_docker,
                "image_id": info.get("Id", "")[:24],
                "created": info.get("Created", ""),
                "entrypoint": info.get("Config", {}).get("Entrypoint"),
                "cmd": info.get("Config", {}).get("Cmd"),
            }

            # 2) docker create + docker cp (zero GPU, no container execution)
            tmp_ctx = tempfile.TemporaryDirectory(prefix="hsim_fw_extract_")
            scan_dir = tmp_ctx.name
            cid = subprocess.check_output(["docker", "create", from_docker], text=True).strip()
            try:
                for idx, cpath in enumerate(_DOCKER_COPY_CANDIDATES):
                    parts = cpath.strip("/").split("/")
                    rel_tail = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
                    dst_target = os.path.join(scan_dir, rel_tail)
                    if os.path.exists(dst_target):
                        continue
                    os.makedirs(os.path.dirname(dst_target), exist_ok=True)
                    subprocess.run(
                        ["docker", "cp", f"{cid}:{cpath}", dst_target],
                        capture_output=True, text=True,
                    )
            finally:
                subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

            # 3) Optional CPU-only Python introspection inside image
            if probe_python and not probe_data:
                probe_data = _run_cpu_python_probe_in_docker(from_docker, framework_hint)

        fw = framework_hint.lower().strip() if framework_hint else _detect_framework_name(
            root_dir=scan_dir, image=from_docker, env_map=env_map, launch_cmd=launch_cmd
        )
        profile = load_framework_profile(fw)

        # Layer 1: Static AST extraction from framework source tree + AITER CSVs
        if scan_dir and os.path.isdir(scan_dir):
            if fw == "sglang":
                ast_vals, ast_prov = extract_sglang_from_tree(scan_dir)
            else:
                ast_vals, ast_prov = extract_vllm_from_tree(scan_dir)
            extracted.update(ast_vals)
            prov.update(ast_prov)

            aiter_vals, aiter_prov = extract_aiter_configs_from_tree(scan_dir)
            extracted.update(aiter_vals)
            prov.update(aiter_prov)

            backend_vals, backend_prov = extract_backend_plugins_from_tree(scan_dir)
            extracted.update(backend_vals)
            prov.update(backend_prov)

            fw_ver = _detect_pkg_version(scan_dir, fw)
            aiter_ver = _detect_pkg_version(scan_dir, "aiter")
            atom_ver = _detect_pkg_version(scan_dir, "atom")
            tilelang_ver = _detect_pkg_version(scan_dir, "tilelang")
            triton_ver = _detect_pkg_version(scan_dir, "triton")
            hipblaslt_ver = _detect_pkg_version(scan_dir, "hipblaslt")
        else:
            fw_ver = None
            aiter_ver = None
            atom_ver = None
            tilelang_ver = None
            triton_ver = None
            hipblaslt_ver = None

        # Layer 2: Live CPU Python probe (if enabled & succeeded)
        if probe_data:
            _p_fw_ver, _p_aiter_ver = _apply_probe_overlay(extracted, prov, probe_data, fw)
            if _p_fw_ver:
                fw_ver = _p_fw_ver
            if _p_aiter_ver:
                aiter_ver = _p_aiter_ver
            # vLLM config classes must only shape a vLLM profile: SGLang ROCm images also ship a
            # vllm package for comparison, and letting its CacheConfig/SchedulerConfig leak into a
            # SGLang profile silently overrides e.g. overlap_scheduler / kv_cache_dtype.
            if fw == "vllm":
                for cls_name, field_map in [
                    ("CacheConfig", [("block_size", "kv_block_size"), ("gpu_memory_utilization", "gpu_mem_utilization"),
                                     ("cache_dtype", "kv_cache_dtype"), ("enable_prefix_caching", "prefix_cache_enabled")]),
                    ("SchedulerConfig", [("max_num_batched_tokens", "chunked_prefill_size"), ("max_num_seqs", "max_running_requests"),
                                         ("enable_chunked_prefill", "enable_mixed_chunk"), ("async_scheduling", "overlap_scheduler")]),
                    ("CompilationConfig", [("cudagraph_mode", "hip_graph_mode")]),
                ]:
                    vp = probe_data.get(cls_name, {})
                    if isinstance(vp, dict):
                        for src_k, dst_k in field_map:
                            if src_k in vp and vp[src_k] is not None:
                                _record(extracted, prov, dst_k, vp[src_k], f"python_probe:{cls_name}.{src_k}")

        # Layer 3: Docker image environment variables
        apply_env_overlay(extracted, prov, env_map, source_tag="image_env")

        # Layer 4: Explicit launch command CLI flags & inline env vars (highest precedence)
        cmd_overrides, cmd_prov, inline_env = parse_launch_command(launch_cmd)
        extracted.update(cmd_overrides)
        prov.update(cmd_prov)

        # Merge extracted values into base framework profile
        for k, v in extracted.items():
            profile[k] = v

        # Track provenance for every key in profile
        tracked_keys = [
            "kv_block_size", "prefix_cache_type", "prefix_cache_enabled", "kv_cache_dtype",
            "gpu_mem_utilization", "preemption_mode", "retract_fraction", "init_new_token_ratio",
            "schedule_conservativeness", "scheduler_policy", "queue_policy", "enable_mixed_chunk",
            "chunked_prefill_size", "max_prefill_tokens", "max_running_requests",
            "long_prefill_token_threshold", "overlap_scheduler", "hip_graph_mode", "hip_graph_buckets",
            "dp_attn_sync_mode", "tbo_enabled", "tbo_min_batch_size", "spec_algorithm",
            "spec_num_steps", "spec_eagle_topk", "spec_num_draft_tokens", "spec_disable_by_batch_size",
            "mtp_on_mixed_step", "spec_draft_graph_enabled", "dp_lb_policy", "eplb_enabled",
            "eplb_num_redundant_experts", "eplb_rebalance_interval", "moe_a2a_backend",
            "mori_overlap_mode", "mori_quant", "use_aiter", "aiter_mla", "aiter_moe",
            "aiter_fmoe_2stage", "fused_allreduce_rmsnorm",
            "quick_reduce_quant", "fused_decode_mla", "aiter_fp8bmm", "aiter_unified_attention",
            "use_atom", "atom_plugins", "use_tilelang", "tilelang_kernels",
            "prefer_tilelang_roles", "use_mori", "use_rccl", "use_hip",
            "use_hipblaslt", "use_flash_attn_rocm", "use_triton_amd", "disabled_backends",
            "operator_backends", "detected_operator_backends",
            "tp_size", "dp_size", "enable_expert_parallel",
        ]
        full_prov = {}
        extracted_count = 0
        for tk in tracked_keys:
            if tk in prov:
                full_prov[tk] = prov[tk]
                extracted_count += 1
            else:
                full_prov[tk] = "framework_default"

        _pv = probe_data.get("versions", {}) if probe_data else {}
        profile["framework"] = fw
        profile["extracted_versions"] = {
            fw: fw_ver or "unknown",
            "aiter": aiter_ver or "unknown",
            "atom": (atom_ver or ("detected" if "atom" in (extracted.get("detected_operator_backends") or []) else "unknown")),
            "tilelang": (tilelang_ver or _pv.get("tilelang") or ("detected" if "tilelang" in (extracted.get("detected_operator_backends") or []) else "unknown")),
            "triton": (triton_ver or _pv.get("triton") or ("detected" if "triton_amd" in (extracted.get("detected_operator_backends") or []) else "unknown")),
            "hipblaslt": (hipblaslt_ver or ("detected" if "hipblaslt" in (extracted.get("detected_operator_backends") or []) else "unknown")),
        }
        if _pv.get("torch"):
            profile["extracted_versions"]["torch"] = _pv["torch"]
        if _pv.get("mori"):
            profile["extracted_versions"]["mori"] = _pv["mori"]
        if _pv.get("sgl_kernel"):
            profile["extracted_versions"]["sgl_kernel"] = _pv["sgl_kernel"]
        profile["extraction_metadata"] = {
            "source_docker_image": from_docker or None,
            "source_rootfs": os.path.abspath(from_rootfs) if from_rootfs else None,
            "launch_command": launch_cmd or None,
            "docker_meta": docker_meta or None,
            "detected_env": {
                k: v for k, v in {**env_map, **inline_env}.items()
                if any(p in k for p in ("AITER", "MORI", "VLLM", "SGLANG", "ROCM", "HIP", "DEEPEP", "ATOM", "TILELANG", "TRITON", "HIPBLAS", "FLASH", "OPERATOR_BACKENDS", "DISABLED_BACKENDS"))
            },
            "extracted_fields": extracted_count,
            "total_tracked_fields": len(tracked_keys),
            "coverage_pct": round(100.0 * extracted_count / max(1, len(tracked_keys)), 1),
        }
        profile["feature_provenance"] = full_prov
        return profile
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    ap = argparse.ArgumentParser(
        description="Zero-GPU SGLang / vLLM / AITER Docker Image Feature Extractor for HeteroSim-GPU"
    )
    ap.add_argument("--from-docker", default="", help="Docker image name (e.g. lmsysorg/sglang:v0.5.19-rocm700-mi30x)")
    ap.add_argument("--from-rootfs", default="", help="Path to local unpacked rootfs or Python site-packages")
    ap.add_argument("--framework", default="", choices=["", "sglang", "vllm"], help="Force framework type (auto-detected if empty)")
    ap.add_argument("--launch-cmd", default="", help="Optional real launch command string to overlay CLI flags & inline env")
    ap.add_argument("--probe-python", action="store_true", help="Also run CPU-only Python introspection inside Docker container")
    ap.add_argument("--out", default="runs/extracted_framework_profile.json", help="Output profile JSON path")
    args = ap.parse_args()

    if not args.from_docker and not args.from_rootfs and not args.launch_cmd:
        ap.error("Provide at least one of --from-docker, --from-rootfs, or --launch-cmd.")

    prof = extract_framework_profile(
        from_docker=args.from_docker,
        from_rootfs=args.from_rootfs,
        framework_hint=args.framework,
        launch_cmd=args.launch_cmd,
        probe_python=args.probe_python,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2)

    meta = prof["extraction_metadata"]
    print(f"Exported extracted framework profile -> {args.out}")
    print(f"  Framework : {prof['framework']} (ver={prof['extracted_versions'].get(prof['framework'])}) | AITER={prof['extracted_versions'].get('aiter')}")
    print(f"  Coverage  : {meta['extracted_fields']}/{meta['total_tracked_fields']} fields ({meta['coverage_pct']}%) extracted from image/CLI")
    print(f"  KV Cache  : block={prof['kv_block_size']} | prefix={prof['prefix_cache_type']} (on={prof.get('prefix_cache_enabled', True)}) | "
          f"mem_util={prof['gpu_mem_utilization']} | preempt={prof['preemption_mode']} (retract={prof.get('retract_fraction', 0.25)})")
    print(f"  Batching  : policy={prof['scheduler_policy']} | queue={prof.get('queue_policy')} | mixed_chunk={prof.get('enable_mixed_chunk')} | "
          f"chunk={prof['chunked_prefill_size']} | graph={prof['hip_graph_mode']} ({len(prof['hip_graph_buckets'])} buckets)")
    print(f"  Spec Dec  : algo={prof.get('spec_algorithm')} | steps={prof.get('spec_num_steps')} | topk={prof.get('spec_eagle_topk')} | "
          f"draft_toks={prof.get('spec_num_draft_tokens')} | disable_bs={prof.get('spec_disable_by_batch_size')}")
    print(f"  Load Bal  : dp_lb={prof.get('dp_lb_policy')} | eplb={prof.get('eplb_enabled')} (redundant={prof.get('eplb_num_redundant_experts')}) | "
          f"a2a={prof.get('moe_a2a_backend')} | overlap={prof.get('mori_overlap_mode')}")


if __name__ == "__main__":
    main()
