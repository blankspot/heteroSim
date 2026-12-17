#!/usr/bin/env python3
"""
framework_adapter.py — SGLang / vLLM / MoRI Framework Profile & HuggingFace Model Adapter
for HeteroSim-GPU Single-Node Serving Simulation.

Bridges real inference framework configurations, Docker image extracted profiles,
and HuggingFace `config.json` files to HeteroSim-GPU's instruction-level cost oracle
without requiring an AMD GPU.
"""
import csv
import json
import math
import os
import re
import shutil
import subprocess

# ---------------------------------------------------------------------------
# 1. Built-in Model Presets & HuggingFace config.json Dynamic Loader
# ---------------------------------------------------------------------------
BUILTIN_MODELS = {
    "deepseek-r1-671b": {
        "name": "DeepSeek-R1 671B",
        "attn_type": "mla",
        "num_layers": 61,
        "dense_layers": 3,
        "moe_layers": 58,
        "H": 7168,
        "n_heads": 128,
        "n_kv_heads": 128,
        "head_dim": 128,
        "q_lora": 1536,
        "kv_lora": 512,
        "qk_nope": 128,
        "qk_rope": 64,
        "v_dim": 128,
        "kv_compressed": 576,
        "dense_inter": 18432,
        "moe_inter": 2048,
        "n_routed": 256,
        "topk": 8,
        "n_shared": 1,
        "vocab": 129280,
        "weight_bytes_per_param": 1.0,  # FP8
        "weight_precision": "fp8",
        "attn_precision": "fp8",
        "moe_precision": "fp8",
        "kv_dtype_bytes": 1.0,          # FP8 KV cache (or 2.0 for BF16)
        "total_params_b": 671.0,
        "mtp_has_eh_proj": True,
        "mtp_layer_type": "moe",
    },
    "qwen3-235b-a22b": {
        "name": "Qwen3-235B-A22B",
        "attn_type": "gqa",
        "num_layers": 94,
        "dense_layers": 0,
        "moe_layers": 94,
        "H": 4096,
        "n_heads": 64,
        "n_kv_heads": 4,
        "head_dim": 128,
        "q_lora": 0,
        "kv_lora": 0,
        "qk_nope": 128,
        "qk_rope": 0,
        "v_dim": 128,
        "kv_compressed": 0,
        "dense_inter": 12288,
        "moe_inter": 1536,
        "n_routed": 128,
        "topk": 8,
        "n_shared": 0,
        "vocab": 151936,
        "weight_bytes_per_param": 1.0,  # FP8
        "weight_precision": "fp8",
        "attn_precision": "fp8",
        "moe_precision": "fp8",
        "kv_dtype_bytes": 2.0,          # BF16 KV cache
        "total_params_b": 235.0,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "moe",
    },
    "llama-3.1-70b": {
        "name": "Llama-3.1-70B",
        "attn_type": "gqa",
        "num_layers": 80,
        "dense_layers": 80,
        "moe_layers": 0,
        "H": 8192,
        "n_heads": 64,
        "n_kv_heads": 8,
        "head_dim": 128,
        "q_lora": 0,
        "kv_lora": 0,
        "qk_nope": 128,
        "qk_rope": 0,
        "v_dim": 128,
        "kv_compressed": 0,
        "dense_inter": 28672,
        "moe_inter": 0,
        "n_routed": 0,
        "topk": 0,
        "n_shared": 0,
        "vocab": 128256,
        "weight_bytes_per_param": 1.0,  # FP8
        "weight_precision": "fp8",
        "attn_precision": "fp8",
        "moe_precision": "fp8",
        "kv_dtype_bytes": 2.0,
        "total_params_b": 70.6,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "dense",
    },
    "llama-3.3-70b": {
        "name": "Llama-3.3-70B-Instruct",
        "attn_type": "gqa",
        "num_layers": 80,
        "dense_layers": 80,
        "moe_layers": 0,
        "H": 8192,
        "n_heads": 64,
        "n_kv_heads": 8,
        "head_dim": 128,
        "q_lora": 0,
        "kv_lora": 0,
        "qk_nope": 128,
        "qk_rope": 0,
        "v_dim": 128,
        "kv_compressed": 0,
        "dense_inter": 28672,
        "moe_inter": 0,
        "n_routed": 0,
        "topk": 0,
        "n_shared": 0,
        "vocab": 128256,
        "weight_bytes_per_param": 1.0,  # FP8
        "weight_precision": "fp8",
        "attn_precision": "fp8",
        "moe_precision": "fp8",
        "kv_dtype_bytes": 1.0,          # FP8 KV cache in InferenceX vLLM
        "total_params_b": 70.6,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "dense",
    },
    "glm-5.3-fp8": {
        "name": "GLM-5.3-FP8 (744B MoE + MLA + DSA)",
        "attn_type": "mla",
        "num_layers": 78,
        "dense_layers": 0,
        "moe_layers": 78,
        "H": 7168,
        "n_heads": 64,
        "n_kv_heads": 64,
        "head_dim": 128,
        "q_lora": 2048,
        "kv_lora": 512,
        "qk_nope": 128,
        "qk_rope": 64,
        "v_dim": 128,
        "kv_compressed": 576,
        "dense_inter": 18432,
        "moe_inter": 1728,
        "n_routed": 256,
        "topk": 8,
        "n_shared": 1,
        "vocab": 151552,
        "weight_bytes_per_param": 1.0,  # FP8 weights
        "weight_precision": "fp8",
        "attn_precision": "fp8",
        "moe_precision": "fp8",
        "kv_dtype_bytes": 1.0,          # FP8 latent KV cache
        "dsa_topk_tokens": 2048,        # DeepSeek Sparse Attention top-k cap
        "dsa_indexer_bytes_per_tok": 128,
        "total_params_b": 744.0,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "moe",
    },
    "qwen2.5-72b": {
        "name": "Qwen2.5-72B-Instruct",
        "attn_type": "gqa",
        "num_layers": 80,
        "dense_layers": 80,
        "moe_layers": 0,
        "H": 8192,
        "n_heads": 64,
        "n_kv_heads": 8,
        "head_dim": 128,
        "q_lora": 0,
        "kv_lora": 0,
        "qk_nope": 128,
        "qk_rope": 0,
        "v_dim": 128,
        "kv_compressed": 0,
        "dense_inter": 29568,
        "moe_inter": 0,
        "n_routed": 0,
        "topk": 0,
        "n_shared": 0,
        "vocab": 152064,
        "weight_bytes_per_param": 2.0,  # BF16
        "weight_precision": "bf16",
        "attn_precision": "bf16",
        "moe_precision": "bf16",
        "kv_dtype_bytes": 2.0,
        "total_params_b": 72.7,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "dense",
    },
    "qwen3-32b": {
        "name": "Qwen3-32B",
        "attn_type": "gqa",
        "num_layers": 64,
        "dense_layers": 64,
        "moe_layers": 0,
        "H": 5120,
        "n_heads": 64,
        "n_kv_heads": 8,
        "head_dim": 128,
        "q_lora": 0,
        "kv_lora": 0,
        "qk_nope": 128,
        "qk_rope": 0,
        "v_dim": 128,
        "kv_compressed": 0,
        "dense_inter": 25600,
        "moe_inter": 0,
        "n_routed": 0,
        "topk": 0,
        "n_shared": 0,
        "vocab": 151936,
        "weight_bytes_per_param": 2.0,  # BF16
        "weight_precision": "bf16",
        "attn_precision": "bf16",
        "moe_precision": "bf16",
        "kv_dtype_bytes": 2.0,
        "total_params_b": 32.8,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "dense",
    },
    "kimi-k2.5": {
        "name": "Kimi-K2.5 (MoE + MLA)",
        "attn_type": "mla",
        "num_layers": 61,
        "dense_layers": 1,
        "moe_layers": 60,
        "H": 7168,
        "n_heads": 64,
        "n_kv_heads": 64,
        "head_dim": 128,
        "q_lora": 1536,
        "kv_lora": 512,
        "qk_nope": 128,
        "qk_rope": 64,
        "v_dim": 128,
        "kv_compressed": 576,
        "dense_inter": 18432,
        "moe_inter": 2048,
        "n_routed": 384,
        "topk": 8,
        "n_shared": 1,
        "vocab": 163840,
        "weight_bytes_per_param": 0.5625,       # Routed MoE W4A16 INT4 group-32 (0.5B + 2B/32 scale)
        "weight_precision": "int4",
        "attn_precision": "bf16",               # Real Kimi-K2.5 compressed-tensors keeps Attn/Dense/Shared/LM-head in BF16
        "moe_precision": "int4",                # Routed MoE experts quantized to INT4 W4A16
        "attn_weight_bytes_per_param": 2.0,
        "moe_weight_bytes_per_param": 0.5625,
        "kv_dtype_bytes": 2.0,
        "total_params_b": 1000.0,
        "mtp_has_eh_proj": False,
        "mtp_layer_type": "moe",
    },
}

GPU_HBM_GB = {
    "mi300x": 192.0,
    "mi325x": 256.0,
    "mi350x": 288.0,
    "mi355x": 288.0,
}


def load_hf_config(config_path, precision="fp8", kv_dtype="bf16"):
    """
    Parse a HuggingFace `config.json` (DeepSeek-V3/R1, Qwen2/3-MoE, Llama-3/4, Mixtral, etc.)
    into HeteroSim's unified model specification dict.
    """
    with open(config_path, "r") as f:
        cfg = json.load(f)

    # Handle multimodal wrappers (e.g. text_config)
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg = cfg["text_config"]

    num_layers = int(cfg.get("num_hidden_layers", 32))
    H = int(cfg.get("hidden_size", 4096))
    n_heads = int(cfg.get("num_attention_heads", 32))
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", H // max(1, n_heads)))
    vocab = int(cfg.get("vocab_size", 128256))

    # Detect MLA vs GQA
    kv_lora = int(cfg.get("kv_lora_rank", 0) or 0)
    q_lora = int(cfg.get("q_lora_rank", 0) or 0)
    qk_nope = int(cfg.get("qk_nope_head_dim", head_dim) or head_dim)
    qk_rope = int(cfg.get("qk_rope_head_dim", 0) or 0)
    v_dim = int(cfg.get("v_head_dim", head_dim) or head_dim)
    attn_type = "mla" if kv_lora > 0 else "gqa"
    kv_compressed = (kv_lora + qk_rope) if attn_type == "mla" else 0

    # Detect MoE vs Dense
    n_routed = int(
        cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or 0
    )
    topk = int(
        cfg.get("num_experts_per_tok")
        or cfg.get("top_k")
        or (2 if n_routed > 0 else 0)
    )
    n_shared = int(cfg.get("n_shared_experts", 0) or 0)
    first_k_dense = int(cfg.get("first_k_dense_replace", 0) or 0)
    if n_routed > 0:
        dense_layers = min(num_layers, first_k_dense)
        moe_layers = num_layers - dense_layers
    else:
        dense_layers = num_layers
        moe_layers = 0

    dense_inter = int(cfg.get("intermediate_size", H * 4))
    moe_inter = int(cfg.get("moe_intermediate_size", dense_inter))

    # Estimate total parameter count (in billions) for HBM weight budgeting
    if attn_type == "mla":
        attn_params = (
            H * q_lora + q_lora * n_heads * (qk_nope + qk_rope)
            + H * kv_compressed + kv_lora * n_heads * (qk_nope + v_dim)
            + n_heads * v_dim * H
        )
    else:
        attn_params = (
            H * n_heads * head_dim
            + 2 * H * n_kv_heads * head_dim
            + n_heads * head_dim * H
        )
    dense_ffn_params = 3 * H * dense_inter
    moe_ffn_params = (
        (n_routed + n_shared) * 3 * H * moe_inter + H * n_routed
        if n_routed > 0 else dense_ffn_params
    )
    embed_params = 2 * vocab * H
    total_params = (
        embed_params
        + dense_layers * (attn_params + dense_ffn_params)
        + moe_layers * (attn_params + moe_ffn_params)
    )

    _prec_map = {"int4": 0.5625, "fp4": 0.53125, "mxfp4": 0.53125, "fp6": 0.78125, "fp8": 1.0, "int8": 1.0, "bf16": 2.0, "fp16": 2.0}
    norm_prec = precision.lower().strip()
    if norm_prec == "mxfp4":
        norm_prec = "fp4"
    wb = _prec_map.get(norm_prec, 1.0)
    kb = {"fp8": 1.0, "bf16": 2.0, "fp16": 2.0}.get(kv_dtype.lower(), 2.0)

    arch_list = cfg.get("architectures", [])
    model_name = cfg.get("_name_or_path") or (arch_list[0] if arch_list else os.path.basename(os.path.dirname(os.path.abspath(config_path))))
    has_mtp = int(cfg.get("num_nextn_predict_layers", 0) or 0) > 0

    return {
        "name": str(model_name),
        "attn_type": attn_type,
        "num_layers": num_layers,
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
        "H": H,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "q_lora": q_lora,
        "kv_lora": kv_lora,
        "qk_nope": qk_nope,
        "qk_rope": qk_rope,
        "v_dim": v_dim,
        "kv_compressed": kv_compressed,
        "dense_inter": dense_inter,
        "moe_inter": moe_inter,
        "n_routed": n_routed,
        "topk": topk,
        "n_shared": n_shared,
        "vocab": vocab,
        "weight_bytes_per_param": wb,
        "weight_precision": norm_prec,
        "attn_precision": norm_prec,
        "moe_precision": norm_prec,
        "kv_dtype_bytes": kb,
        "total_params_b": round(total_params / 1e9, 2),
        "mtp_has_eh_proj": has_mtp,
        "mtp_layer_type": "moe" if moe_layers > 0 else "dense",
    }


def load_model_spec(model_name_or_path, precision=None, kv_dtype=None):
    """Load model spec from either built-in preset or HuggingFace config.json path."""
    if os.path.isfile(model_name_or_path):
        spec = load_hf_config(model_name_or_path, precision=precision or "fp8", kv_dtype=kv_dtype or "bf16")
    elif os.path.isdir(model_name_or_path) and os.path.isfile(os.path.join(model_name_or_path, "config.json")):
        spec = load_hf_config(os.path.join(model_name_or_path, "config.json"), precision=precision or "fp8", kv_dtype=kv_dtype or "bf16")
    elif model_name_or_path in BUILTIN_MODELS:
        spec = dict(BUILTIN_MODELS[model_name_or_path])
        if precision:
            _prec_map = {"int4": 0.5625, "fp4": 0.53125, "mxfp4": 0.53125, "fp6": 0.78125, "fp8": 1.0, "int8": 1.0, "bf16": 2.0, "fp16": 2.0}
            p_low = precision.lower().strip()
            if p_low == "mxfp4":
                p_low = "fp4"
            if p_low in _prec_map:
                spec["weight_bytes_per_param"] = _prec_map[p_low]
                spec["weight_precision"] = p_low
                spec["attn_precision"] = p_low
                spec["moe_precision"] = p_low
                spec["attn_weight_bytes_per_param"] = _prec_map[p_low]
                spec["moe_weight_bytes_per_param"] = _prec_map[p_low]
        if kv_dtype:
            spec["kv_dtype_bytes"] = {"fp8": 1.0, "bf16": 2.0, "fp16": 2.0}.get(kv_dtype.lower(), spec["kv_dtype_bytes"])
    else:
        raise ValueError(f"Unknown model '{model_name_or_path}'. Provide a preset {list(BUILTIN_MODELS.keys())} or path to config.json.")
    return spec




def resolve_parallel_topology(parallel="ep8", num_gpus=8, profile=None, model=None, gpus_per_node=None):
    """
    Resolve orthogonal 4D single-node or multi-node parallelism topology
    (Attention TP x DP x MoE EP x MoE TP x Pipeline Parallel PP).

    Supports:
      - Legacy strings: "tp1", "tp2", "tp4", "tp8", "ep8", "ep4"
      - Hybrid single-node: "tp8_ep8", "dp2_tp4_ep8"
      - Multi-node 16/32/64/128+ GPU: "ep64", "ep128", "dp64_ep64", "dp128_ep128",
        "dp16_tp4_ep64", "dp32_tp4_ep128", "dp8_tp8_ep64", "dp16_tp8_ep128", "tp8_pp8", "tp8_pp16"
      - "auto": derive directly from launch_cmd / AST-extracted profile flags
        (tp_size, dp_size, ep_size, pp_size, enable_expert_parallel, enable_dp_attention).
    """
    prof = profile or {}
    par_s = str(parallel or "ep8").lower().strip()
    warnings_list = []
    gpn = max(1, int(gpus_per_node if gpus_per_node is not None else (prof.get("gpus_per_node") or 8)))

    if par_s == "auto":
        tp = max(1, int(prof.get("tp_size") or 1))
        dp = max(1, int(prof.get("dp_size") or 1))
        pp = max(1, int(prof.get("pp_size") or 1))
        enable_dp_attn = bool(prof.get("enable_dp_attention", False))
        enable_ep = bool(prof.get("enable_expert_parallel", False)) or (prof.get("ep_size") is not None)
        if enable_dp_attn and dp > 1:
            # SGLang DP-Attention (--tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention)
            attn_tp = max(1, tp // dp) if tp >= dp else 1
            world_stage = max(tp, dp, int(prof.get("ep_size") or dp))
            ep = int(prof.get("ep_size") or (world_stage if enable_ep else 1))
            moe_tp = max(1, world_stage // ep) if ep > 1 else tp
        else:
            attn_tp = tp
            world_stage = attn_tp * dp
            if enable_ep:
                ep = int(prof.get("ep_size") or world_stage)
                moe_tp = max(1, world_stage // ep)
            else:
                ep = 1
                moe_tp = attn_tp
        world = world_stage * pp
        mode_tag = f"dp{dp}_tp{attn_tp}_ep{ep}" if (dp > 1 or ep > 1) else f"tp{attn_tp}"
        if pp > 1:
            mode_tag = f"{mode_tag}_pp{pp}"
    else:
        m_dp = re.search(r"dp(\d+)", par_s)
        m_tp = re.search(r"tp(\d+)", par_s)
        m_ep = re.search(r"ep(\d+)", par_s)
        m_pp = re.search(r"pp(\d+)", par_s)
        if not (m_dp or m_tp or m_ep or m_pp):
            raise ValueError(
                f"Invalid parallel topology '{parallel}'; expected 'tp<N>', 'ep<N>', 'tp<N>_ep<M>', 'dp<D>_tp<T>_ep<E>[_pp<P>]', or 'auto'"
            )
        pp = int(m_pp.group(1)) if m_pp else 1
        if pp < 1:
            raise ValueError(f"Invalid PP size in '{parallel}'")
        if m_tp and not m_ep and not m_dp:
            attn_tp = int(m_tp.group(1))
            if attn_tp < 1:
                raise ValueError(f"Invalid TP size in '{parallel}'")
            dp = 1
            ep = 1
            moe_tp = attn_tp
            world_stage = attn_tp
            enable_dp_attn = False
        elif m_ep and not m_tp and not m_dp:
            ep = int(m_ep.group(1))
            if ep < 1:
                raise ValueError(f"Invalid EP size in '{parallel}'")
            attn_tp = 1
            dp = ep
            moe_tp = 1
            world_stage = ep
            enable_dp_attn = (dp > 1)
        else:
            attn_tp = int(m_tp.group(1)) if m_tp else 1
            dp = int(m_dp.group(1)) if m_dp else 1
            world_stage = max(attn_tp * dp, int(m_ep.group(1)) if m_ep else 1)
            ep = int(m_ep.group(1)) if m_ep else 1
            moe_tp = max(1, world_stage // ep) if ep > 1 else attn_tp
            enable_dp_attn = (dp > 1)
        world = world_stage * pp
        mode_tag = par_s

        # Record advisory warning when explicit `parallel` diverges from parsed launch_cmd flags
        p_tp = prof.get("tp_size")
        p_dp = prof.get("dp_size")
        if p_tp is not None and p_dp is not None and not prof.get("enable_dp_attention"):
            if int(p_tp) != attn_tp or int(p_dp) != dp:
                warnings_list.append(
                    f"explicit parallel='{parallel}' overrides launch_cmd topology (tp={p_tp}, dp={p_dp})"
                )

    num_nodes = max(1, int(math.ceil(world / float(gpn))))

    if model:
        n_heads = int(model.get("n_heads", 0) or 0)
        n_kv_heads = int(model.get("n_kv_heads", 0) or 0)
        n_routed = int(model.get("n_routed", 0) or 0)
        num_layers = int(model.get("num_layers", 0) or 0)
        if n_heads > 0 and n_heads % attn_tp != 0:
            warnings_list.append(f"n_heads={n_heads} not divisible by attn_tp={attn_tp}")
        if model.get("attn_type") == "mla" and n_heads > 0:
            heads_local = n_heads // max(1, attn_tp)
            if heads_local < 16 or (heads_local % 16 != 0):
                warnings_list.append(
                    f"AITER MLA heads_local={heads_local} (n_heads={n_heads}/attn_tp={attn_tp}) is not a multiple of 16"
                )
        elif n_kv_heads > 0 and attn_tp > n_kv_heads:
            warnings_list.append(f"GQA attn_tp={attn_tp} > n_kv_heads={n_kv_heads} (KV heads replicated across TP ranks)")
        if n_routed > 0 and ep > 1 and (n_routed % ep != 0):
            warnings_list.append(f"n_routed={n_routed} not divisible by ep_size={ep}")
        if pp > 1 and num_layers > 0 and num_layers < pp:
            warnings_list.append(f"pp_size={pp} exceeds model num_layers={num_layers}")

    return {
        "parallel": mode_tag,
        "attn_tp_size": attn_tp,
        "dp_size": dp,
        "ep_size": ep,
        "moe_tp_size": moe_tp,
        "pp_size": pp,
        "world_size": world,
        "gpus_per_node": gpn,
        "num_nodes": num_nodes,
        "is_multi_node": num_nodes > 1,
        "enable_dp_attention": enable_dp_attn,
        "is_tp_attn": attn_tp > 1,
        "is_ep_moe": ep > 1,
        "warnings": warnings_list,
    }


def estimate_spec_draft_weight_gb(model, profile, topology=None):
    """
    Estimate per-GPU HBM footprint (GiB) of speculative draft model (e.g. DeepSeek-V3 NextN),
    properly sharded across the active parallelism topology (TP/EP).
    """
    explicit = profile.get("spec_draft_weight_gb")
    if explicit is not None and float(explicit) > 0.0:
        return float(explicit)
    algo = str(profile.get("spec_algorithm", "none") or "none").lower().strip()
    if algo in ("none", "", "ngram"):
        return 0.0
    topo = topology or {"attn_tp_size": 1, "ep_size": 1, "moe_tp_size": 1}
    attn_tp = max(1, int(topo.get("attn_tp_size", 1)))
    ep_size = max(1, int(topo.get("ep_size", 1)))
    moe_tp = max(1, int(topo.get("moe_tp_size", attn_tp)))

    H = model["H"]
    wb = float(model.get("weight_bytes_per_param", 1.0))
    if model.get("attn_type") == "mla":
        attn_p = (
            H * model["q_lora"] + model["q_lora"] * model["n_heads"] * (model["qk_nope"] + model["qk_rope"])
            + H * model["kv_compressed"] + model["kv_lora"] * model["n_heads"] * (model["qk_nope"] + model["v_dim"])
            + model["n_heads"] * model["v_dim"] * H
        )
    else:
        attn_p = H * model["n_heads"] * model["head_dim"] + 2 * H * model["n_kv_heads"] * model["head_dim"] + model["n_heads"] * model["head_dim"] * H

    if model.get("mtp_layer_type") == "moe" and model.get("n_routed", 0) > 0:
        routed_p = model["n_routed"] * 3 * H * model["moe_inter"]
        shared_p = model.get("n_shared", 0) * 3 * H * model["moe_inter"]
        ffn_p_gpu = (routed_p / float(ep_size * moe_tp)) + (shared_p / float(attn_tp))
    else:
        ffn_p_gpu = (3 * H * model["dense_inter"]) / float(attn_tp)

    eh_p_gpu = ((2 * H * H) / float(attn_tp)) if model.get("mtp_has_eh_proj", False) else 0.0
    draft_bytes = ((attn_p / float(attn_tp)) + ffn_p_gpu + eh_p_gpu) * wb
    return round(draft_bytes / (1024 ** 3), 2)


def estimate_hip_graph_workspace_gb(profile):
    """Estimate HBM memory pool reserved by captured HIP/CUDA Graph buckets (framework-aware)."""
    gmode = str(profile.get("hip_graph_mode", "none") or "none").lower()
    if gmode in ("none", "eager", ""):
        return 0.0
    buckets = profile.get("hip_graph_buckets") or []
    n_b = len(buckets) if buckets else 16
    pieces = int(profile.get("graph_pieces_per_layer", 2 if "piecewise" in gmode else 1))
    # Empirical ~35-55 MB per captured bucket for full graph, ~25 MB per piecewise bucket
    gb_per_bucket = 0.045 if gmode == "full_decode_only" else (0.030 * min(2, pieces))
    return round(min(12.0, n_b * gb_per_bucket), 2)


def compute_model_hbm_budget(
    model,
    gpu_name,
    parallel="ep8",
    num_gpus=8,
    gpu_mem_util=0.90,
    eplb_num_redundant_experts=0,
    activation_headroom_gb=14.0,
    kv_scale_overhead_ratio=0.0,
    spec_draft_weight_gb=0.0,
    topology=None,
    hip_graph_workspace_gb=0.0,
    framework="",
):
    """
    Compute per-GPU usable KV cache capacity (in tokens) from physical HBM specs.
    Handles MLA compressed KV vs GQA KV, orthogonal 3D topologies (TP / EP / TP+EP / DP+TP+EP),
    EPLB redundant expert replicas, FP8 KV scale overhead, HIP Graph workspace, and Draft weights.
    """
    gkey = str(gpu_name).lower().strip()
    if gkey not in GPU_HBM_GB:
        raise ValueError(f"Unknown GPU '{gpu_name}' in compute_model_hbm_budget; expected one of {sorted(GPU_HBM_GB.keys())}")
    hbm_gb_eff = float(GPU_HBM_GB[gkey])
    custom_hw_path = os.environ.get("HSIM_CUSTOM_HW_JSON", "").strip()
    if custom_hw_path and os.path.exists(custom_hw_path):
        try:
            with open(custom_hw_path, "r", encoding="utf-8") as _f:
                _chw = json.load(_f)
            _custom_hbm = float((_chw.get("gpu") or _chw).get("hbm_gb", 0) or 0)
            if _custom_hbm > 0:
                hbm_gb_eff = _custom_hbm
        except Exception:
            pass
    total_hbm_bytes = hbm_gb_eff * (1024 ** 3)
    hbm_bytes = total_hbm_bytes * gpu_mem_util
    wb = model.get("weight_bytes_per_param", 1.0)
    H = model["H"]

    topo = topology or resolve_parallel_topology(parallel=parallel, num_gpus=num_gpus, model=model)
    attn_tp = max(1, int(topo["attn_tp_size"]))
    dp_ranks = max(1, int(topo["dp_size"]))
    ep_size = max(1, int(topo["ep_size"]))
    moe_tp = max(1, int(topo["moe_tp_size"]))
    pp_size = max(1, int(topo.get("pp_size", 1)))

    # Approximate per-GPU weight footprint using orthogonal 4D sharding (TP x DP x EP x PP)
    if model["attn_type"] == "mla":
        attn_p = (
            H * model["q_lora"] + model["q_lora"] * model["n_heads"] * (model["qk_nope"] + model["qk_rope"])
            + H * model["kv_compressed"] + model["kv_lora"] * model["n_heads"] * (model["qk_nope"] + model["v_dim"])
            + model["n_heads"] * model["v_dim"] * H
        )
    else:
        attn_p = H * model["n_heads"] * model["head_dim"] + 2 * H * model["n_kv_heads"] * model["head_dim"] + model["n_heads"] * model["head_dim"] * H

    dense_ffn_p = 3 * H * model["dense_inter"]
    eff_routed = model["n_routed"] + (max(0, int(eplb_num_redundant_experts)) if model["n_routed"] > 0 else 0)
    routed_ffn_p = eff_routed * 3 * H * model["moe_inter"]
    shared_ffn_p = model["n_shared"] * 3 * H * model["moe_inter"]
    embed_p = 2 * model["vocab"] * H

    attn_wb = float(model.get("attn_weight_bytes_per_param", wb))
    moe_wb = float(model.get("moe_weight_bytes_per_param", wb))
    # Under PP > 1, worst-case stage holds ceil(layers / pp_size) layers + 1 embedding/LM-head table
    embed_stage_p = (embed_p / float(attn_tp)) if pp_size <= 1 else (0.5 * embed_p / float(attn_tp))
    dense_layers_stage = model["dense_layers"] / float(pp_size)
    moe_layers_stage = model["moe_layers"] / float(pp_size)
    non_routed_params_per_gpu = (
        embed_stage_p
        + dense_layers_stage * (attn_p + dense_ffn_p) / float(attn_tp)
        + moe_layers_stage * (attn_p / float(attn_tp) + shared_ffn_p / float(attn_tp))
    )
    routed_params_per_gpu = moe_layers_stage * (routed_ffn_p / float(ep_size * moe_tp))

    draft_bytes = max(0.0, float(spec_draft_weight_gb)) * (1024 ** 3)
    weight_bytes_per_gpu = non_routed_params_per_gpu * attn_wb + routed_params_per_gpu * moe_wb + draft_bytes

    # Framework-aware memory pool semantics:
    # - vLLM `gpu_memory_utilization` caps total (weights + KV + activations + piecewise graph pool)
    # - SGLang `mem_fraction_static` caps static pool (weights + KV + small static workspace),
    #   since (1 - mem_fraction_static) is already reserved for dynamic activations & CUDA graphs.
    fw_low = str(framework or "").lower().strip()
    graph_ws_bytes = max(0.0, float(hip_graph_workspace_gb)) * (1024 ** 3)
    if fw_low == "sglang":
        # Avoid double-subtracting full dynamic activation headroom on top of (1 - mem_fraction_static)
        unreserved_gb = hbm_gb_eff * max(0.0, 1.0 - float(gpu_mem_util))
        eff_act_gb = max(4.0, float(activation_headroom_gb) - min(8.0, unreserved_gb * 0.35))
        activation_headroom_bytes = eff_act_gb * (1024 ** 3)
    else:
        activation_headroom_bytes = max(2.0, float(activation_headroom_gb)) * (1024 ** 3) + graph_ws_bytes

    kv_pool_bytes_per_gpu = hbm_bytes - weight_bytes_per_gpu - activation_headroom_bytes
    if kv_pool_bytes_per_gpu <= 0:
        raise ValueError(
            f"HBM OOM on {gpu_name} ({parallel}): usable={hbm_bytes/(1024**3):.1f} GiB < "
            f"weights={weight_bytes_per_gpu/(1024**3):.1f} GiB + act/graph={activation_headroom_bytes/(1024**3):.1f} GiB"
        )

    kv_bpe = model.get("kv_dtype_bytes", 1.0 if model["attn_type"] == "mla" else 2.0)
    scale_mult = 1.0 + max(0.0, float(kv_scale_overhead_ratio))
    dsa_extra = float(model.get("dsa_indexer_bytes_per_tok", 0.0))
    layers_per_stage = max(1.0, model["num_layers"] / float(pp_size))
    if model["attn_type"] == "mla":
        kv_bytes_per_tok_per_gpu = layers_per_stage * (model["kv_compressed"] * kv_bpe * scale_mult + dsa_extra)
    else:
        kv_heads_local = max(1, model["n_kv_heads"] // attn_tp)
        kv_bytes_per_tok_per_gpu = layers_per_stage * 2 * kv_heads_local * model["head_dim"] * kv_bpe * scale_mult

    max_tokens_per_gpu = int(kv_pool_bytes_per_gpu // max(1.0, kv_bytes_per_tok_per_gpu))
    total_cluster_kv_tokens = max_tokens_per_gpu * dp_ranks

    return {
        "hbm_usable_gb": round(hbm_bytes / (1024 ** 3), 2),
        "weights_per_gpu_gb": round(weight_bytes_per_gpu / (1024 ** 3), 2),
        "draft_weights_per_gpu_gb": round(draft_bytes / (1024 ** 3), 2),
        "activation_and_graph_gb": round(activation_headroom_bytes / (1024 ** 3), 2),
        "kv_pool_per_gpu_gb": round(kv_pool_bytes_per_gpu / (1024 ** 3), 2),
        "kv_bytes_per_tok_per_gpu": int(round(kv_bytes_per_tok_per_gpu)),
        "max_tokens_per_gpu": max_tokens_per_gpu,
        "total_cluster_kv_tokens": total_cluster_kv_tokens,
        "dp_ranks": dp_ranks,
        "attn_tp_size": attn_tp,
        "ep_size": ep_size,
        "moe_tp_size": moe_tp,
        "pp_size": pp_size,
        "num_nodes": int(topo.get("num_nodes", 1)),
        "gpus_per_node": int(topo.get("gpus_per_node", 8)),
        "eplb_num_redundant_experts": int(eplb_num_redundant_experts),
    }


# ---------------------------------------------------------------------------
# 2. Inference Framework Profiles (SGLang vs vLLM V1 + MoRI-EP)
# ---------------------------------------------------------------------------
FRAMEWORK_PROFILES = {
    "sglang": {
        "framework": "sglang",
        "display_name": "SGLang (ROCm + AITER + MoRI-EP)",
        # Batching & Scheduling
        "scheduler_policy": "prefill_prioritized_chunked",
        "queue_policy": "lpm",  # lpm (Longest Prefix Match) | fcfs
        "enable_mixed_chunk": False,  # SGLang default: separate pure-prefill vs pure-decode unless --enable-mixed-chunk
        "chunked_prefill_size": 4096,
        "max_prefill_tokens": 16384,
        "max_running_requests": 256,
        "long_prefill_token_threshold": 0,
        "overlap_scheduler": True,
        "hip_graph_mode": "full_decode_only",
        "graph_pieces_per_layer": 1,
        "enable_dp_attention": False,
        "dbo_enabled": False,
        "hip_graph_buckets": [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256],
        "dp_attn_sync_mode": "mode_align",  # mode_align | pad_to_max_rank | independent
        # KV Cache & Memory
        "prefix_cache_type": "radix",
        "prefix_cache_enabled": True,
        "kv_block_size": 1,
        "kv_cache_dtype": "auto",
        "kv_scale_overhead_ratio": 0.0,
        "preemption_mode": "retract_batch",  # retract_batch (SGLang) | recompute_lifo (vLLM)
        "retract_fraction": 0.25,
        "init_new_token_ratio": 0.70,
        "schedule_conservativeness": 1.0,
        "kv_high_watermark": 0.96,
        "gpu_mem_utilization": 0.90,
        "activation_headroom_gb": 14.0,
        # Speculative Decoding
        "spec_algorithm": "none",  # none | nextn | eagle | eagle3 | mtp | draft_model
        "spec_num_steps": 1,
        "spec_eagle_topk": 1,
        "spec_num_draft_tokens": 2,
        "spec_disable_by_batch_size": 0,  # 0 = never auto-disable
        "spec_tree_verify": False,
        "spec_draft_graph_enabled": True,
        "spec_extra_kv_slots": 0,
        "mtp_on_mixed_step": False,
        # Load Balancing & MoE / Comm
        "dp_lb_policy": "round_robin",  # round_robin | shortest_queue | minimum_tokens | cache_aware
        "eplb_enabled": False,
        "eplb_num_redundant_experts": 0,
        "eplb_rebalance_interval": 1000,
        "eplb_skew_reduction_factor": 0.45,
        "eplb_rebalance_overhead_ms": 12.0,
        "moe_a2a_backend": "mori",
        "tbo_enabled": True,
        "tbo_min_batch_size": 2,
        "mori_overlap_mode": "tbo-sdma",
        "mori_quant": "bf16",  # SGLang typical config (InferenceX MI300X EP8/TP8 asset mori_quant=bf16)
        # Kernel & Fusion / Host Dispatch
        "use_aiter": True,
        "aiter_mla": True,
        "aiter_moe": True,
        "aiter_paged_attn": True,
        "aiter_fmoe_2stage": True,
        "fused_allreduce_rmsnorm": False,
        "fused_qkv_a_proj": False,
        "fused_decode_mla": True,
        "quick_reduce_quant": "none",
        "quick_reduce_threshold_bytes": 1048576,
        "aiter_unified_attention": False,
        "aiter_fp8bmm": True,
        # Operator supply chain: SGLang-ATOM plugin dispatch + TileLang custom + ROCm base libs
        "use_atom": True,
        "atom_plugins": ["aiter", "mori", "rccl", "hip_dispatch", "triton_dispatch"],
        "use_tilelang": True,
        "tilelang_kernels": [],
        "prefer_tilelang_roles": [],
        "use_mori": True,
        "use_rccl": True,
        "use_hip": True,
        "use_hipblaslt": True,
        "use_flash_attn_rocm": True,
        "use_triton_amd": True,
        "disabled_backends": [],
        "operator_backends": {},
        "disabled_custom_ops": [],
        "host_prep_base_us": 320.0,
        "host_prep_per_seq_us": 10.0,
        "host_sync_us": 40.0,
        "host_hip_graph_us_per_kernel": 0.35,
        "host_eager_us_per_kernel": 6.0,
        "host_piecewise_us_per_kernel": 2.0,
        "kernels_per_layer": 14,
        "kernels_fixed": 4,
        "draft_kernels": 18,
        "skew_decode_mean": 1.25,
        "skew_decode_std": 0.18,
        "skew_prefill_mean": 1.15,
        "moe_routing_model": "zipf_eplb",
        "moe_zipf_alpha": 0.45,
        "gpus_per_node": 8,
        "inter_node_nic_gbps": None,
    },
    "vllm": {
        "framework": "vllm",
        "display_name": "vLLM V1 (ROCm + AITER + MoRI-EP)",
        # Batching & Scheduling
        "scheduler_policy": "unified_chunked",
        "queue_policy": "fcfs",
        "enable_mixed_chunk": True,  # vLLM V1 unified chunked prefill mixes prefill + decode
        "chunked_prefill_size": 8192,
        "max_prefill_tokens": 8192,
        "max_running_requests": 256,
        "long_prefill_token_threshold": 0,
        "overlap_scheduler": True,
        "hip_graph_mode": "piecewise",
        "graph_pieces_per_layer": 2,
        "vllm_engine_version": "v1",
        "vllm_model_runner": "v1",
        "enable_dp_attention": False,
        "hip_graph_buckets": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256],
        "dp_attn_sync_mode": "pad_to_max_rank",
        # KV Cache & Memory
        "prefix_cache_type": "paged_apc",
        "prefix_cache_enabled": True,
        "kv_block_size": 16,
        "kv_cache_dtype": "auto",
        "kv_scale_overhead_ratio": 0.0,
        "preemption_mode": "recompute_lifo",
        "retract_fraction": 0.0,
        "init_new_token_ratio": 1.0,
        "schedule_conservativeness": 1.0,
        "kv_high_watermark": 0.95,
        "gpu_mem_utilization": 0.90,
        "activation_headroom_gb": 14.0,
        # Speculative Decoding
        "spec_algorithm": "none",
        "spec_num_steps": 1,
        "spec_eagle_topk": 1,
        "spec_num_draft_tokens": 2,
        "spec_disable_by_batch_size": 64,  # vLLM auto-disables spec decode above large batch
        "spec_tree_verify": False,
        "spec_draft_graph_enabled": False,
        "spec_extra_kv_slots": 0,
        "mtp_on_mixed_step": False,
        # Load Balancing & MoE / Comm
        "dp_lb_policy": "shortest_queue",
        "eplb_enabled": False,
        "eplb_num_redundant_experts": 0,
        "eplb_rebalance_interval": 1000,
        "eplb_skew_reduction_factor": 0.45,
        "eplb_rebalance_overhead_ms": 14.0,
        "moe_a2a_backend": "mori",
        "tbo_enabled": False,
        "dbo_enabled": False,
        "tbo_min_batch_size": 2,
        "mori_overlap_mode": "serial",
        "mori_quant": "fp8-blockwise",
        # Kernel & Fusion / Host Dispatch
        "use_aiter": True,
        "aiter_mla": True,
        "aiter_moe": True,
        "aiter_paged_attn": True,
        "aiter_fmoe_2stage": True,
        "fused_allreduce_rmsnorm": False,
                "fused_qkv_a_proj": False,
        "fused_decode_mla": True,
        "quick_reduce_quant": "none",
        "quick_reduce_threshold_bytes": 1048576,
        "aiter_unified_attention": False,
        "aiter_fp8bmm": True,
        # vLLM V1 on ROCm: ATOM plugin layer is SGLang-specific; base AITER/TileLang/ROCm libs enabled
        "use_atom": False,
        "atom_plugins": ["aiter", "mori", "rccl", "hip_dispatch", "triton_dispatch"],
        "use_tilelang": True,
        "tilelang_kernels": [],
        "prefer_tilelang_roles": [],
        "use_mori": True,
        "use_rccl": True,
        "use_hip": True,
        "use_hipblaslt": True,
        "use_flash_attn_rocm": True,
        "use_triton_amd": True,
        "disabled_backends": [],
        "operator_backends": {},
        "disabled_custom_ops": [],
        "host_prep_base_us": 460.0,
        "host_prep_per_seq_us": 16.0,
        "host_sync_us": 55.0,
        "host_hip_graph_us_per_kernel": 0.40,
        "host_eager_us_per_kernel": 6.2,
        "host_piecewise_us_per_kernel": 1.65,
        "kernels_per_layer": 15,
        "kernels_fixed": 5,
        "draft_kernels": 19,
        "skew_decode_mean": 1.28,
        "skew_decode_std": 0.20,
        "skew_prefill_mean": 1.15,
        "moe_routing_model": "zipf_eplb",
        "moe_zipf_alpha": 0.45,
        "gpus_per_node": 8,
        "inter_node_nic_gbps": None,
    },
}


def default_profiles_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "profiles")


def load_framework_profile(name_or_path):
    """Load built-in framework profile ('sglang'/'vllm'), profile name in assets/profiles/, or JSON file."""
    cand_path = name_or_path
    if not os.path.isfile(cand_path):
        pdir = default_profiles_dir()
        for probe in (
            os.path.join(pdir, name_or_path),
            os.path.join(pdir, f"{name_or_path}.json"),
        ):
            if os.path.isfile(probe):
                cand_path = probe
                break
    if os.path.isfile(cand_path):
        with open(cand_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        base_name = data.get("framework", "sglang")
        prof = dict(FRAMEWORK_PROFILES.get(base_name, FRAMEWORK_PROFILES["sglang"]))
        prof.update(data)
        return prof
    key = name_or_path.lower().strip()
    if key not in FRAMEWORK_PROFILES:
        raise ValueError(f"Unknown framework '{name_or_path}'. Choose from {list(FRAMEWORK_PROFILES.keys())} or pass a JSON file.")
    return dict(FRAMEWORK_PROFILES[key])


def pad_to_hip_graph_bucket(batch_tokens, buckets):
    """Return the padded batch size for HIP Graph capture, or None if exceeding max bucket."""
    if not buckets:
        return batch_tokens
    for b in buckets:
        if batch_tokens <= b:
            return b
    return None


def calibrate_profile_from_rocprofv3_with_diag(profile, kernel_trace_csv):
    """
    Same as `calibrate_profile_from_rocprofv3`, but returns `(profile, diag)` so callers can
    record whether calibration was actually applied and why it was skipped.
    """
    diag = {"source": os.path.basename(kernel_trace_csv) if kernel_trace_csv else "", "applied": False}
    if not kernel_trace_csv or not os.path.exists(kernel_trace_csv):
        diag["reason"] = "file not found"
        return profile, diag
    intervals = []
    with open(kernel_trace_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            s = row.get("Start_Timestamp") or row.get("BeginNs") or row.get("start_timestamp")
            e = row.get("End_Timestamp") or row.get("EndNs") or row.get("end_timestamp")
            if s and e:
                try:
                    intervals.append((int(s), int(e)))
                except ValueError:
                    pass
    diag["samples"] = len(intervals)
    if len(intervals) < 4:
        diag["reason"] = f"insufficient samples ({len(intervals)} < 4)"
        return profile, diag
    intervals.sort()
    gaps_us = []
    for i in range(1, len(intervals)):
        gap_ns = intervals[i][0] - intervals[i - 1][1]
        if 0 < gap_ns < 50_000:  # ignore step-level idle gaps (> 50 us)
            gaps_us.append(gap_ns / 1000.0)
    if not gaps_us:
        diag["reason"] = "no usable inter-kernel gaps (< 50 us)"
        return profile, diag
    gaps_us.sort()
    med_gap = gaps_us[len(gaps_us) // 2]
    out = dict(profile)
    if med_gap < 1.5:
        out["host_hip_graph_us_per_kernel"] = round(med_gap, 3)
        diag["field"] = "host_hip_graph_us_per_kernel"
    else:
        out["host_eager_us_per_kernel"] = round(med_gap, 3)
        diag["field"] = "host_eager_us_per_kernel"
    out["calibrated_from_rocprofv3"] = os.path.basename(kernel_trace_csv)
    diag.update({
        "applied": True,
        "samples": len(intervals),
        "gaps": len(gaps_us),
        "median_gap_us": round(med_gap, 3),
        "value_us": round(med_gap, 3),
    })
    return out, diag


def calibrate_profile_from_rocprofv3(profile, kernel_trace_csv):
    """Backward-compatible wrapper returning only the (possibly updated) profile."""
    out, _ = calibrate_profile_from_rocprofv3_with_diag(profile, kernel_trace_csv)
    return out


def inspect_docker_framework_metadata(image, launch_cmd="", probe_python=False):
    """
    Deeply inspect a SGLang / vLLM / AITER / MoRI Docker image without needing an AMD GPU
    by delegating to `framework_image_extractor.extract_framework_profile`.
    """
    if not shutil.which("docker"):
        return None
    try:
        from .image_extractor import extract_framework_profile
        return extract_framework_profile(
            from_docker=image,
            launch_cmd=launch_cmd,
            probe_python=probe_python,
        )
    except Exception:
        # Lightweight fallback: docker inspect Env only
        try:
            raw = subprocess.check_output(["docker", "inspect", image], text=True)
            info = json.loads(raw)[0]
        except Exception:
            return None

        env_list = info.get("Config", {}).get("Env", []) or []
        env_map = {}
        for kv in env_list:
            if "=" in kv:
                k, v = kv.split("=", 1)
                env_map[k] = v

        img_low = image.lower()
        if "sglang" in img_low or any("SGLANG" in k for k in env_map):
            fw = "sglang"
        elif "vllm" in img_low or any("VLLM" in k for k in env_map):
            fw = "vllm"
        else:
            fw = "sglang"

        prof = load_framework_profile(fw)
        prof["source_docker_image"] = image
        prof["detected_env"] = {
            k: v for k, v in env_map.items()
            if any(p in k for p in ("AITER", "MORI", "VLLM", "SGLANG", "ROCM", "HIP"))
        }
        return prof
