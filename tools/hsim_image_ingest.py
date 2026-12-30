#!/usr/bin/env python3
"""
hsim_image_ingest.py — Standalone Zero-Dependency Offline Docker Image Extractor for HeteroSim-GPU.

Run this script on ANY CPU-only machine that has Docker and your local ROCm inference image
(for example: lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915). No GPU and no pip packages
are required on the host!

Single-Pass Model & Topology-Aware Workflow (Recommended):
  Option A — Direct CLI flags (TP / DP / EP / PP / Hybrid — NO weight files needed):
    python3 tools/hsim_image_ingest.py image-ingest \\
      --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \\
      --arch gfx942 --model deepseek-r1-671b --parallel ep8 --pack-mode curated \\
      --out sglang_v0519_gfx942_catalog.tar.gz

    # Or pure TP8 / hybrid / explicit numeric flags / server launch command:
    python3 tools/hsim_image_ingest.py image-ingest \\
      --image <YOUR_IMAGE> --model llama-3.3-70b --parallel tp8 --out llama70b_tp8.tar.gz
    python3 tools/hsim_image_ingest.py image-ingest \\
      --image <YOUR_IMAGE> --launch-cmd "python3 -m sglang.launch_server --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention"

  Option B — Import model, parallel topology, gfx_arch & required co_roles from an upstream artifact:
    python3 tools/hsim_image_ingest.py image-ingest \\
      --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \\
      --from-bundle runs/01_framework_bundle.json --pack-mode curated \\
      --out sglang_v0519_catalog.tar.gz

    `--from-bundle` accepts a `01_framework_bundle.json`, a standardized `profile.json`, or a
    `dryrun_pack` directory. When EP is disabled (e.g. `tp8` or Dense), MORI/FlyDSL EP compilation
    is skipped automatically and matching `N{hidden_dim}` AllReduce kernels are boosted in Pass 0.

  Option C — L4 workload as default parameters (manual CLI flags always win):
    python3 tools/hsim_image_ingest.py image-ingest \\
      --image <YOUR_IMAGE> --from-l4 runs/dryrun_pack.json --pack-mode curated \\
      --out catalog.tar.gz
    # Precedence: manual CLI > L4 workload (--from-l4 > --from-bundle embedded L4 >
    # HSIM_MODEL/HSIM_PARALLEL/HSIM_CONCURRENCIES/HSIM_BATCH_TOKENS/... env)
    # > L3 bundle > extractor built-in defaults.

  Optional Tier 2 (Incremental backfill from `missing_kernels.json`):
    python3 tools/hsim_image_ingest.py model-bind \\
      --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \\
      --arch gfx942 --model deepseek-r1-671b --missing-json missing_kernels.json \\
      --out model_bind_backfill.tar.gz
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional

SCRIPT_VERSION = "2.0.0"
CATALOG_SCHEMA = "hsim.image_catalog.v2"
CATALOG_COMPAT_SCHEMAS = ["hsim.image_catalog.v1"]
STORE_SCHEMA = "hsim.kernel_store.v1"

# Standalone model shape presets mirroring modules/framework_graph/src/adapter.py
# so this script stays zero-dependency when downloaded and run on another machine.
_BUILTIN_MODEL_SHAPES: Dict[str, Dict[str, Any]] = {
    "deepseek-r1-671b": {
        "hidden_dim": 7168,
        "n_routed_experts": 256,
        "experts_per_token": 8,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    },
    "qwen3-235b-a22b": {
        "hidden_dim": 4096,
        "n_routed_experts": 128,
        "experts_per_token": 8,
        "head_dim": 128,
        "kv_lora_rank": 0,
        "qk_rope_head_dim": 0,
    },
    "glm-5.3-fp8": {
        "hidden_dim": 7168,
        "n_routed_experts": 256,
        "experts_per_token": 8,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    },
    "kimi-k2.5": {
        "hidden_dim": 7168,
        "n_routed_experts": 384,
        "experts_per_token": 8,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
    },
    "llama-3.1-70b": {
        "hidden_dim": 8192,
        "n_routed_experts": 0,
        "experts_per_token": 0,
        "head_dim": 128,
        "kv_lora_rank": 0,
        "qk_rope_head_dim": 0,
    },
    "llama-3.3-70b": {
        "hidden_dim": 8192,
        "n_routed_experts": 0,
        "experts_per_token": 0,
        "head_dim": 128,
        "kv_lora_rank": 0,
        "qk_rope_head_dim": 0,
    },
    "qwen2.5-72b": {
        "hidden_dim": 8192,
        "n_routed_experts": 0,
        "experts_per_token": 0,
        "head_dim": 128,
        "kv_lora_rank": 0,
        "qk_rope_head_dim": 0,
    },
    "qwen3-32b": {
        "hidden_dim": 5120,
        "n_routed_experts": 0,
        "experts_per_token": 0,
        "head_dim": 128,
        "kv_lora_rank": 0,
        "qk_rope_head_dim": 0,
    },
}

_MODEL_ALIASES: Dict[str, str] = {
    "deepseek-r1": "deepseek-r1-671b",
    "deepseek-v3": "deepseek-r1-671b",
    "dsr1": "deepseek-r1-671b",
    "qwen3-235b": "qwen3-235b-a22b",
    "glm-5.3": "glm-5.3-fp8",
}


def resolve_model_shape_spec(model_arg: str = "", ep_size: int = 8) -> Dict[str, Any]:
    """Resolve model shape fields from a built-in preset or HuggingFace config.json (no weights needed)."""
    ep = max(1, int(ep_size or 8))
    raw = str(model_arg or "").strip()

    if not raw:
        base = dict(_BUILTIN_MODEL_SHAPES["deepseek-r1-671b"])
        model_id = "deepseek-r1-671b"
        source = "default_deepseek_r1"
        explicit = False
    else:
        cfg_path = ""
        if os.path.isfile(raw):
            cfg_path = raw
        elif os.path.isdir(raw) and os.path.isfile(os.path.join(raw, "config.json")):
            cfg_path = os.path.join(raw, "config.json")

        if cfg_path:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg.get("text_config"), dict):
                cfg = cfg["text_config"]
            hidden_dim = int(cfg.get("hidden_size") or 7168)
            n_heads = int(cfg.get("num_attention_heads") or 64)
            head_dim = int(cfg.get("head_dim") or (hidden_dim // max(1, n_heads)))
            n_routed = int(
                cfg.get("n_routed_experts")
                or cfg.get("num_experts")
                or cfg.get("num_local_experts")
                or 0
            )
            experts_per_tok = int(
                cfg.get("num_experts_per_tok")
                or cfg.get("top_k")
                or (2 if n_routed > 0 else 0)
            )
            kv_lora = int(cfg.get("kv_lora_rank") or 0)
            qk_rope = int(cfg.get("qk_rope_head_dim") or 0)
            base = {
                "hidden_dim": hidden_dim,
                "n_routed_experts": n_routed,
                "experts_per_token": experts_per_tok,
                "head_dim": head_dim,
                "kv_lora_rank": kv_lora,
                "qk_rope_head_dim": qk_rope,
            }
            # Derive a host-path-free model_id slug
            mt = str(cfg.get("model_type") or "").strip()
            abs_cfg = os.path.abspath(cfg_path)
            parent_name = os.path.basename(os.path.dirname(abs_cfg))
            stem = os.path.splitext(os.path.basename(abs_cfg))[0]
            if mt:
                model_id = mt
            elif stem.lower() != "config":
                model_id = stem
            else:
                model_id = parent_name or "custom-hf-model"
            model_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_id).strip("-_").lower() or "custom-hf-model"
            source = "hf_config_json"
            explicit = True
        else:
            key = _MODEL_ALIASES.get(raw.lower(), raw.lower())
            if key not in _BUILTIN_MODEL_SHAPES:
                raise ValueError(
                    f"Unknown --model '{raw}'. Pass a built-in preset {sorted(_BUILTIN_MODEL_SHAPES.keys())} "
                    "or a path to a HuggingFace config.json (no weight files needed)."
                )
            base = dict(_BUILTIN_MODEL_SHAPES[key])
            model_id = key
            source = "builtin_preset"
            explicit = True

    hidden_dim = int(base["hidden_dim"])
    n_routed = int(base["n_routed_experts"])
    experts_per_tok = int(base["experts_per_token"])
    head_dim = int(base["head_dim"])
    kv_lora = int(base["kv_lora_rank"])
    qk_rope = int(base["qk_rope_head_dim"])
    is_moe = bool(n_routed > 0)
    is_mla = bool(kv_lora > 0)
    experts_per_rank = max(1, n_routed // ep) if is_moe else 0
    scale_dim = max(1, (hidden_dim + 127) // 128)
    rope_head_dim = qk_rope if (is_mla and qk_rope > 0) else head_dim
    required_glue_roles = ["glue_rmsnorm", "glue_quant", "glue_rope_kv"] + (
        ["glue_moe_align"] if is_moe else []
    )
    return {
        "model_id": model_id,
        "source": source,
        "explicit": explicit,
        "hidden_dim": hidden_dim,
        "n_routed_experts": n_routed,
        "experts_per_token": experts_per_tok,
        "head_dim": head_dim,
        "kv_lora_rank": kv_lora,
        "qk_rope_head_dim": qk_rope,
        "is_moe": is_moe,
        "is_mla": is_mla,
        "ep_size": ep,
        "experts_per_rank": experts_per_rank,
        "scale_dim": scale_dim,
        "rope_head_dim": rope_head_dim,
        "required_glue_roles": required_glue_roles,
    }


def _match_model_hint(text: str) -> str:
    """Match a free-form model string/path against built-in preset IDs and aliases."""
    low = str(text or "").lower()
    if not low:
        return ""
    for pat, target in (
        ("deepseek-r1", "deepseek-r1-671b"),
        ("deepseek_r1", "deepseek-r1-671b"),
        ("dsr1", "deepseek-r1-671b"),
        ("deepseek-v3", "deepseek-r1-671b"),
        ("deepseek_v3", "deepseek-r1-671b"),
        ("dsv3", "deepseek-r1-671b"),
        ("qwen3-235b", "qwen3-235b-a22b"),
        ("qwen3_235b", "qwen3-235b-a22b"),
        ("glm-5.3", "glm-5.3-fp8"),
        ("glm53", "glm-5.3-fp8"),
        ("glm_5", "glm-5.3-fp8"),
        ("kimi-k2.5", "kimi-k2.5"),
        ("kimi_k2", "kimi-k2.5"),
        ("kimi-k2", "kimi-k2.5"),
        ("llama-3.3-70b", "llama-3.3-70b"),
        ("llama3.3-70b", "llama-3.3-70b"),
        ("llama-3.1-70b", "llama-3.1-70b"),
        ("llama3.1-70b", "llama-3.1-70b"),
        ("qwen2.5-72b", "qwen2.5-72b"),
        ("qwen3-32b", "qwen3-32b"),
    ):
        if pat in low:
            return target
    return ""


def _infer_arch_from_text(text: str) -> str:
    low = str(text or "").lower()
    m = re.search(r"gfx[0-9][0-9a-f]{2,3}", low)
    if m:
        return m.group(0)
    if "mi355" in low or "mi350" in low:
        return "gfx950"
    if "mi300" in low or "mi325" in low:
        return "gfx942"
    return ""


def _canonical_parallel_tag(tp: int, dp: int, ep: int, pp: int) -> str:
    if ep > 1 and dp == ep and tp == 1:
        tag = f"ep{ep}"
    elif ep == 1 and dp == 1:
        tag = f"tp{tp}"
    elif dp == 1 and ep > 1:
        tag = f"tp{tp}_ep{ep}"
    else:
        parts = []
        if dp > 1:
            parts.append(f"dp{dp}")
        if tp > 1 or not parts:
            parts.append(f"tp{tp}")
        if ep > 1:
            parts.append(f"ep{ep}")
        tag = "_".join(parts)
    if pp > 1:
        tag = f"{tag}_pp{pp}"
    return tag


def parse_launch_cmd_topology(launch_cmd: str) -> Dict[str, Any]:
    """Parse TP/DP/EP/PP/model flags from a SGLang or vLLM launch command (stdlib only)."""
    out: Dict[str, Any] = {
        "has_topology_flags": False,
        "tp_size": None,
        "dp_size": None,
        "ep_size": None,
        "pp_size": None,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "model_hint": "",
    }
    raw = str(launch_cmd or "").strip()
    if not raw:
        return out
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()

    def _int_val(s: str) -> Optional[int]:
        try:
            v = int(s)
            return v if v >= 1 else None
        except Exception:
            return None

    flag_map = {
        "--tp-size": "tp_size",
        "--tensor-parallel-size": "tp_size",
        "--tp": "tp_size",
        "-tp": "tp_size",
        "--dp-size": "dp_size",
        "--data-parallel-size": "dp_size",
        "--dp": "dp_size",
        "-dp": "dp_size",
        "--ep-size": "ep_size",
        "--expert-parallel-size": "ep_size",
        "--ep": "ep_size",
        "--pp-size": "pp_size",
        "--pipeline-parallel-size": "pp_size",
        "--pp": "pp_size",
    }
    model_flags = ("--model-path", "--model", "--served-model-name")

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        key, eq_val = (tok.split("=", 1) + [None])[:2] if "=" in tok else (tok, None)
        if key in flag_map:
            val_s = eq_val if eq_val is not None else (tokens[i + 1] if i + 1 < n else "")
            if eq_val is None and i + 1 < n:
                i += 1
            iv = _int_val(val_s)
            if iv is not None:
                out[flag_map[key]] = iv
                out["has_topology_flags"] = True
        elif key == "--enable-expert-parallel":
            out["enable_expert_parallel"] = True
            out["has_topology_flags"] = True
        elif key == "--enable-dp-attention":
            out["enable_dp_attention"] = True
            out["has_topology_flags"] = True
        elif key in model_flags and not out["model_hint"]:
            val_s = eq_val if eq_val is not None else (tokens[i + 1] if i + 1 < n else "")
            if eq_val is None and i + 1 < n:
                i += 1
            out["model_hint"] = _match_model_hint(val_s)
        elif key == "serve" and i > 0 and "vllm" in tokens[i - 1].lower() and i + 1 < n and not tokens[i + 1].startswith("-") and not out["model_hint"]:
            out["model_hint"] = _match_model_hint(tokens[i + 1])
            i += 1
        i += 1
    return out


def _parse_parallel_string(par_str: str) -> Dict[str, Any]:
    """Parse parallel topology string mirroring modules/framework_graph/src/adapter.py."""
    par_s = str(par_str or "").lower().strip()
    m_dp = re.search(r"dp(\d+)", par_s)
    m_tp = re.search(r"tp(\d+)", par_s)
    m_ep = re.search(r"ep(\d+)", par_s)
    m_pp = re.search(r"pp(\d+)", par_s)
    if not (m_dp or m_tp or m_ep or m_pp):
        raise ValueError(
            f"Invalid --parallel '{par_str}'; expected 'tp<N>', 'ep<N>', 'tp<N>_ep<M>', "
            "'dp<D>_tp<T>_ep<E>[_pp<P>]', or 'auto'."
        )
    pp = int(m_pp.group(1)) if m_pp else 1
    if pp < 1:
        raise ValueError(f"Invalid PP size in --parallel '{par_str}'")
    if m_tp and not m_ep and not m_dp:
        attn_tp = int(m_tp.group(1))
        if attn_tp < 1:
            raise ValueError(f"Invalid TP size in --parallel '{par_str}'")
        dp = 1
        ep = 1
        moe_tp = attn_tp
        world_stage = attn_tp
        enable_dp_attn = False
    elif m_ep and not m_tp and not m_dp:
        ep = int(m_ep.group(1))
        if ep < 1:
            raise ValueError(f"Invalid EP size in --parallel '{par_str}'")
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
    return {
        "parallel": par_s,
        "tp_size": attn_tp,
        "dp_size": dp,
        "ep_size": ep,
        "moe_tp_size": moe_tp,
        "pp_size": pp,
        "world_size": world,
        "enable_dp_attention": enable_dp_attn,
    }


def _resolve_topology_from_profile_flags(prof: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Derive topology dict from SGLang/vLLM profile flags (mirrors parallel='auto')."""
    if not isinstance(prof, dict):
        return None
    has_any = any(
        prof.get(k) is not None
        for k in ("tp_size", "dp_size", "ep_size", "pp_size")
    ) or bool(prof.get("enable_expert_parallel")) or bool(prof.get("enable_dp_attention"))
    if not has_any:
        return None
    tp = max(1, int(prof.get("tp_size") or 1))
    dp = max(1, int(prof.get("dp_size") or 1))
    pp = max(1, int(prof.get("pp_size") or 1))
    enable_dp_attn = bool(prof.get("enable_dp_attention", False))
    enable_ep = bool(prof.get("enable_expert_parallel", False)) or (prof.get("ep_size") is not None)
    if enable_dp_attn and dp > 1:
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
    return {
        "parallel": _canonical_parallel_tag(attn_tp, dp, ep, pp),
        "tp_size": attn_tp,
        "dp_size": dp,
        "ep_size": ep,
        "moe_tp_size": moe_tp,
        "pp_size": pp,
        "world_size": world,
        "enable_dp_attention": enable_dp_attn,
    }


def _collect_required_roles_from_graph(exec_graph: Any) -> List[str]:
    roles: set[str] = set()
    if not isinstance(exec_graph, dict):
        return []
    for key in ("dense_layer_ops", "moe_layer_ops", "ops"):
        ops = exec_graph.get(key)
        if not isinstance(ops, list):
            continue
        for op in ops:
            if not isinstance(op, dict):
                continue
            for rk in ("co_role", "prefill_co_role"):
                rv = str(op.get(rk) or "").strip()
                if rv:
                    roles.add(rv)
    return sorted(roles)


def load_upstream_bundle_context(bundle_path: str) -> Dict[str, Any]:
    """Load model, parallel topology, gfx_arch & required co_roles from a FrameworkBundle, profile JSON, or dryrun_pack dir."""
    raw_p = str(bundle_path or "").strip()
    if not raw_p or not os.path.exists(raw_p):
        raise ValueError(f"--from-bundle path not found: {raw_p}")

    bundle_source = os.path.basename(os.path.abspath(raw_p)) or "upstream_bundle"
    obj: Dict[str, Any] = {}
    fw_prof: Dict[str, Any] = {}
    exec_graph: Dict[str, Any] = {}

    if os.path.isdir(raw_p):
        for fn in ("framework_profile.json", "profile.json"):
            fp = os.path.join(raw_p, fn)
            if os.path.isfile(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    fw_prof = loaded
                break
        for fn in ("execution_graph.json", "exec_graph.json"):
            fp = os.path.join(raw_p, fn)
            if os.path.isfile(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    exec_graph = loaded
                break
        for fn in ("01_framework_bundle.json", "framework_bundle.json"):
            fp = os.path.join(raw_p, fn)
            if os.path.isfile(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    obj = loaded
                    if not fw_prof and isinstance(loaded.get("framework_profile"), dict):
                        fw_prof = loaded["framework_profile"]
                    if not exec_graph and isinstance(loaded.get("execution_graph"), dict):
                        exec_graph = loaded["execution_graph"]
                break
    else:
        with open(raw_p, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"--from-bundle JSON must be an object: {bundle_source}")
        obj = loaded
        if isinstance(loaded.get("framework_profile"), dict):
            fw_prof = loaded["framework_profile"]
        else:
            fw_prof = loaded
        if isinstance(loaded.get("execution_graph"), dict):
            exec_graph = loaded["execution_graph"]

    prov = obj.get("provenance") if isinstance(obj.get("provenance"), dict) else {}
    fp_prov = fw_prof.get("provenance") if isinstance(fw_prof.get("provenance"), dict) else {}
    eff_prov = prov if prov else fp_prov

    gfx_arch = str(obj.get("gfx_arch") or "").lower().strip()
    if not gfx_arch:
        gfx_arch = _infer_arch_from_text(str(eff_prov.get("hardware") or ""))

    model_dict: Optional[Dict[str, Any]] = None
    ms_raw = obj.get("model_spec")
    if isinstance(ms_raw, dict) and (ms_raw.get("H") or ms_raw.get("hidden_size")):
        h_dim = int(ms_raw.get("H") or ms_raw.get("hidden_size") or 7168)
        n_heads = int(ms_raw.get("n_heads") or ms_raw.get("num_attention_heads") or 64)
        h_hd = int(ms_raw.get("head_dim") or (h_dim // max(1, n_heads)))
        n_r = int(ms_raw.get("n_routed") if "n_routed" in ms_raw else (ms_raw.get("n_routed_experts") or 0))
        topk = int(ms_raw.get("topk") if "topk" in ms_raw else (ms_raw.get("experts_per_token") or (2 if n_r > 0 else 0)))
        kv_l = int(ms_raw.get("kv_lora") if "kv_lora" in ms_raw else (ms_raw.get("kv_lora_rank") or 0))
        qk_r = int(ms_raw.get("qk_rope") if "qk_rope" in ms_raw else (ms_raw.get("qk_rope_head_dim") or 0))
        raw_name = str(ms_raw.get("name") or ms_raw.get("model_id") or _match_model_hint(str(eff_prov.get("model") or "")) or "bundle-model")
        model_id = _match_model_hint(raw_name) or (re.sub(r"[^a-zA-Z0-9._-]+", "-", raw_name).strip("-_").lower() or "bundle-model")
        model_dict = {
            "model_id": model_id,
            "hidden_dim": h_dim,
            "n_routed_experts": n_r,
            "experts_per_token": topk,
            "head_dim": h_hd,
            "kv_lora_rank": kv_l,
            "qk_rope_head_dim": qk_r,
        }

    model_hint = ""
    if not model_dict:
        model_hint = _match_model_hint(str(eff_prov.get("model") or ""))
        if not model_hint:
            lc_info = parse_launch_cmd_topology(str(eff_prov.get("launch_command") or ""))
            model_hint = lc_info.get("model_hint") or ""

    topo: Optional[Dict[str, Any]] = None
    prov_topo = prov.get("topology") if isinstance(prov.get("topology"), dict) else None
    if prov_topo and any(prov_topo.get(k) is not None for k in ("attn_tp_size", "tp_size", "ep_size", "dp_size")):
        tp = max(1, int(prov_topo.get("attn_tp_size") or prov_topo.get("tp_size") or 1))
        dp = max(1, int(prov_topo.get("dp_size") or 1))
        ep = max(1, int(prov_topo.get("ep_size") or 1))
        pp = max(1, int(prov_topo.get("pp_size") or 1))
        moe_tp = max(1, int(prov_topo.get("moe_tp_size") or tp))
        world = max(1, int(prov_topo.get("world_size") or (max(tp * dp, ep) * pp)))
        topo = {
            "parallel": str(prov_topo.get("parallel") or _canonical_parallel_tag(tp, dp, ep, pp)).lower(),
            "tp_size": tp,
            "dp_size": dp,
            "ep_size": ep,
            "moe_tp_size": moe_tp,
            "pp_size": pp,
            "world_size": world,
            "enable_dp_attention": bool(prov_topo.get("enable_dp_attention", dp > 1)),
        }
    if not topo and obj.get("parallel"):
        par_val = str(obj.get("parallel")).strip()
        if par_val.lower() != "auto":
            try:
                topo = _parse_parallel_string(par_val)
            except ValueError:
                pass
    if not topo:
        topo = _resolve_topology_from_profile_flags(fw_prof)
    if not topo:
        lc_cmd = str(eff_prov.get("launch_command") or "")
        if lc_cmd:
            lc = parse_launch_cmd_topology(lc_cmd)
            if lc.get("has_topology_flags"):
                topo = _resolve_topology_from_profile_flags(lc)

    required_roles = _collect_required_roles_from_graph(exec_graph)
    return {
        "bundle_source": bundle_source,
        "gfx_arch": gfx_arch,
        "model_dict": model_dict,
        "model_hint": model_hint,
        "topology": topo,
        "bundle_required_roles": required_roles,
    }


# ---------------------------------------------------------------------------
# L4 workload input layer (default parameter source, unless explicitly filled).
# Precedence (highest -> lowest):
#   1. manual CLI flags (--model/--parallel/--*-size/--launch-cmd/--arch)
#   2. L4 workload input (--from-l4 > --from-bundle embedded L4 > HSIM_* env)
#   3. L3 bundle (--from-bundle model_spec / topology / gfx_arch / co_roles)
#   4. extractor built-in defaults (only when nothing above was filled)
# ---------------------------------------------------------------------------
_L4_WORKLOAD_FIELDS = (
    "model", "arch", "gpu", "parallel", "launch_cmd",
    "concurrencies", "batch_tokens", "isl", "osl", "num_requests",
    "mtp_k", "mtp_alpha", "workload_mode", "qps", "seed",
    "tp_size", "dp_size", "ep_size", "pp_size",
)
_L4_ENV_MAP = {
    "HSIM_MODEL": "model",
    "HSIM_GPU": "gpu",
    "HSIM_ARCH": "arch",
    "HSIM_PARALLEL": "parallel",
    "HSIM_LAUNCH_CMD": "launch_cmd",
    "HSIM_CONCURRENCIES": "concurrencies",
    "HSIM_BATCH_TOKENS": "batch_tokens",
    "HSIM_ISL": "isl",
    "HSIM_OSL": "osl",
    "HSIM_NUM_REQS": "num_requests",
    "HSIM_NUM_REQUESTS": "num_requests",
    "HSIM_MTP_K": "mtp_k",
    "HSIM_MTP_ALPHA": "mtp_alpha",
    "HSIM_WORKLOAD_MODE": "workload_mode",
    "HSIM_QPS": "qps",
    "HSIM_SEED": "seed",
}
_L4_INT_FIELDS = ("batch_tokens", "isl", "osl", "num_requests", "mtp_k", "seed",
                  "tp_size", "dp_size", "ep_size", "pp_size")
_L4_FLOAT_FIELDS = ("mtp_alpha", "qps")


def _l4_filled(val: Any) -> bool:
    if val is None or val == "":
        return False
    if isinstance(val, (list, tuple, dict, set)) and len(val) == 0:
        return False
    return True


def _l4_to_int(val: Any) -> Optional[int]:
    if not _l4_filled(val):
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def _l4_to_float(val: Any) -> Optional[float]:
    if not _l4_filled(val):
        return None
    try:
        return float(str(val).strip())
    except (TypeError, ValueError):
        return None


def _l4_to_int_list(val: Any) -> Optional[List[int]]:
    if not _l4_filled(val):
        return None
    if isinstance(val, (list, tuple)):
        toks = [str(x) for x in val]
    else:
        toks = re.split(r"[\s,]+", str(val).strip())
    out = [_l4_to_int(t) for t in toks if str(t).strip()]
    out = [int(x) for x in out if x is not None and x > 0]
    return out or None


def _normalize_l4_workload(raw: Dict[str, Any], source: str) -> Dict[str, Any]:
    """Normalize one L4 workload dict into typed fields + per-field provenance."""
    out: Dict[str, Any] = {"source": source, "fields": {}, "field_sources": {}}
    if not isinstance(raw, dict):
        return out
    for k in _L4_WORKLOAD_FIELDS:
        v = raw.get(k)
        if not _l4_filled(v):
            continue
        if k == "concurrencies":
            v = _l4_to_int_list(v)
        elif k in _L4_INT_FIELDS:
            v = _l4_to_int(v)
        elif k in _L4_FLOAT_FIELDS:
            v = _l4_to_float(v)
        elif isinstance(v, str):
            v = v.strip()
        if _l4_filled(v):
            out["fields"][k] = v
            out["field_sources"][k] = source
    return out


def _extract_l4_from_obj(obj: Dict[str, Any], source: str) -> Dict[str, Any]:
    """Extract L4 workload fields from dryrun_pack / PipelineConfig / WorkloadSpec / bundle JSON."""
    if not isinstance(obj, dict):
        return _normalize_l4_workload({}, source)
    raw: Dict[str, Any] = {}
    tgt = obj.get("target") if isinstance(obj.get("target"), dict) else {}
    l4 = obj.get("l4") if isinstance(obj.get("l4"), dict) else {}
    wl = l4.get("workload") if isinstance(l4.get("workload"), dict) else {}
    sa = l4.get("serving_assumptions") if isinstance(l4.get("serving_assumptions"), dict) else {}

    # Direct workload containers (WorkloadSpec / PipelineConfig.workload / l4.workload)
    for container in (obj.get("l4_workload"), obj.get("workload"), wl, obj):
        if not isinstance(container, dict):
            continue
        for k in _L4_WORKLOAD_FIELDS:
            if _l4_filled(container.get(k)) and not _l4_filled(raw.get(k)):
                raw[k] = container.get(k)

    # dryrun_pack / pipeline target fields (L4 input snapshot)
    for k in ("model", "gpu", "gfx_arch", "parallel", "launch_cmd"):
        if not _l4_filled(raw.get(k)) and _l4_filled(tgt.get(k)):
            raw[k] = tgt.get(k)
    if not _l4_filled(raw.get("arch")) and _l4_filled(tgt.get("gfx_arch")):
        raw["arch"] = tgt.get("gfx_arch")
    if not _l4_filled(raw.get("arch")) and _l4_filled(raw.get("gpu")):
        raw["arch"] = _infer_arch_from_text(str(raw["gpu"]))
    # serving_assumptions carry effective topology but only as L4 topology fallback
    for k in ("tp_size", "dp_size", "ep_size", "pp_size"):
        if not _l4_filled(raw.get(k)) and sa.get(k) is not None:
            raw[k] = sa.get(k)
    return _normalize_l4_workload(raw, source)


def load_l4_workload_context(path: str) -> Dict[str, Any]:
    """Load L4 workload parameters from an explicit file or directory (--from-l4)."""
    raw_p = str(path or "").strip()
    if not raw_p:
        return _normalize_l4_workload({}, "l4_none")
    if not os.path.exists(raw_p):
        raise ValueError(f"--from-l4 path not found: {raw_p}")
    src = f"l4_file:{os.path.basename(os.path.abspath(raw_p))}"
    if os.path.isdir(raw_p):
        for fn in ("l4_workload.json", "workload.json", "workload_spec.json",
                   "dryrun_pack.json", "pipeline_config.json"):
            fp = os.path.join(raw_p, fn)
            if os.path.isfile(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                return _extract_l4_from_obj(loaded, f"{src}/{fn}")
        return _normalize_l4_workload({}, src)
    with open(raw_p, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"--from-l4 JSON must be an object: {raw_p}")
    return _extract_l4_from_obj(loaded, src)


def parse_l4_workload_env(environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Read HSIM_* L4 workload environment defaults (only filled entries)."""
    env = os.environ if environ is None else environ
    raw: Dict[str, Any] = {}
    for env_k, field in _L4_ENV_MAP.items():
        v = env.get(env_k)
        if _l4_filled(v):
            raw[field] = v
    if not _l4_filled(raw.get("arch")) and _l4_filled(raw.get("gpu")):
        raw["arch"] = _infer_arch_from_text(str(raw["gpu"]))
    return _normalize_l4_workload(raw, "l4_env:HSIM_*")


def _merge_l4_contexts(*ctxs: Dict[str, Any]) -> Dict[str, Any]:
    """Merge L4 contexts highest-priority first; keep per-field provenance."""
    merged: Dict[str, Any] = {"source": "l4_none", "fields": {}, "field_sources": {}}
    for ctx in ctxs:
        if not ctx:
            continue
        for k, v in (ctx.get("fields") or {}).items():
            if k not in merged["fields"] and _l4_filled(v):
                merged["fields"][k] = v
                merged["field_sources"][k] = (ctx.get("field_sources") or {}).get(k, ctx.get("source", "l4"))
    if merged["fields"]:
        merged["source"] = "+".join(sorted(set(merged["field_sources"].values())))
    return merged


def resolve_ingest_target_spec(
    model_arg: str = "",
    parallel: str = "",
    tp_size: Optional[int] = None,
    dp_size: Optional[int] = None,
    ep_size: Optional[int] = None,
    pp_size: Optional[int] = None,
    launch_cmd: str = "",
    from_bundle: str = "",
    arch_arg: str = "",
    from_l4: str = "",
    use_l4_env: bool = True,
) -> Dict[str, Any]:
    """Resolve model shape + parallel topology + L4 workload defaults (zero host paths).

    Strict precedence (highest -> lowest):
      manual CLI flags > L4 workload (--from-l4 > --from-bundle embedded L4 > HSIM_* env)
      > L3 bundle > extractor built-in defaults.
    """
    bundle_ctx: Dict[str, Any] = {}
    if str(from_bundle or "").strip():
        bundle_ctx = load_upstream_bundle_context(from_bundle)

    # L4 workload is the default parameter layer unless the field was not filled.
    l4_from_bundle = load_l4_workload_context(str(from_bundle or "")) if os.path.isdir(str(from_bundle or "")) else _normalize_l4_workload({}, "l4_none")
    l4_ctx = _merge_l4_contexts(
        load_l4_workload_context(from_l4),
        l4_from_bundle,
        parse_l4_workload_env() if use_l4_env else _normalize_l4_workload({}, "l4_env_disabled"),
    )
    l4_fields = l4_ctx["fields"]
    field_sources: Dict[str, str] = dict(l4_ctx["field_sources"])

    # Effective launch command: manual CLI > L4 workload (never merged half-and-half)
    eff_launch_cmd = str(launch_cmd or "").strip()
    if eff_launch_cmd:
        field_sources["launch_cmd"] = "manual_cli"
    elif _l4_filled(l4_fields.get("launch_cmd")):
        eff_launch_cmd = str(l4_fields["launch_cmd"]).strip()
    lc_info = parse_launch_cmd_topology(eff_launch_cmd)

    # 1. Resolve model shape: manual CLI > L4 workload > L3 bundle > launch_cmd > built-in
    raw_model = str(model_arg or "").strip()
    if raw_model:
        mspec = resolve_model_shape_spec(raw_model, ep_size=1)
        field_sources["model"] = "manual_cli"
    elif _l4_filled(l4_fields.get("model")):
        mspec = resolve_model_shape_spec(str(l4_fields["model"]), ep_size=1)
        mspec["source"] = "l4_workload"
    elif bundle_ctx.get("model_dict"):
        md = bundle_ctx["model_dict"]
        n_r = int(md["n_routed_experts"])
        h_dim = int(md["hidden_dim"])
        h_hd = int(md["head_dim"])
        kv_l = int(md["kv_lora_rank"])
        qk_r = int(md["qk_rope_head_dim"])
        is_moe = bool(n_r > 0)
        is_mla = bool(kv_l > 0)
        mspec = {
            "model_id": str(md["model_id"]),
            "source": "from_bundle",
            "explicit": True,
            "hidden_dim": h_dim,
            "n_routed_experts": n_r,
            "experts_per_token": int(md["experts_per_token"]),
            "head_dim": h_hd,
            "kv_lora_rank": kv_l,
            "qk_rope_head_dim": qk_r,
            "is_moe": is_moe,
            "is_mla": is_mla,
            "ep_size": 1,
            "experts_per_rank": n_r if is_moe else 0,
            "scale_dim": max(1, (h_dim + 127) // 128),
            "rope_head_dim": qk_r if (is_mla and qk_r > 0) else h_hd,
            "required_glue_roles": ["glue_rmsnorm", "glue_quant", "glue_rope_kv"] + (["glue_moe_align"] if is_moe else []),
        }
    elif bundle_ctx.get("model_hint"):
        mspec = resolve_model_shape_spec(bundle_ctx["model_hint"], ep_size=1)
        mspec["source"] = "from_bundle"
    elif lc_info.get("model_hint"):
        mspec = resolve_model_shape_spec(lc_info["model_hint"], ep_size=1)
        mspec["source"] = "launch_cmd"
    else:
        mspec = resolve_model_shape_spec("", ep_size=1)

    is_moe = bool(mspec["is_moe"])
    n_routed = int(mspec["n_routed_experts"])

    # 2. Resolve parallel topology with strict precedence:
    #    model_default < from_bundle < l4_workload < launch_cmd < --parallel < explicit --*-size
    topo: Optional[Dict[str, Any]] = None
    parallel_source = "model_default"

    if bundle_ctx.get("topology"):
        topo = dict(bundle_ctx["topology"])
        parallel_source = "from_bundle"

    l4_par = str(l4_fields.get("parallel") or "").strip()
    l4_topo: Optional[Dict[str, Any]] = None
    if l4_par and l4_par.lower() != "auto":
        try:
            l4_topo = _parse_parallel_string(l4_par)
        except ValueError:
            l4_topo = None
    if l4_topo is None and any(_l4_filled(l4_fields.get(k)) for k in ("tp_size", "dp_size", "ep_size", "pp_size")):
        l4_topo = _resolve_topology_from_profile_flags(l4_fields)
    if l4_topo:
        topo = l4_topo
        parallel_source = "l4_workload"

    if lc_info.get("has_topology_flags"):
        lc_topo = _resolve_topology_from_profile_flags(lc_info)
        if lc_topo:
            topo = lc_topo
            parallel_source = "launch_cmd" if str(launch_cmd or "").strip() else "l4_workload:launch_cmd"

    par_str = str(parallel or "").strip()
    if par_str and par_str.lower() != "auto":
        topo = _parse_parallel_string(par_str)
        parallel_source = "cli_parallel"

    has_num_flags = any(x is not None for x in (tp_size, dp_size, ep_size, pp_size))
    if has_num_flags:
        if topo is None:
            if ep_size is not None and tp_size is None and dp_size is None:
                eff_ep = max(1, int(ep_size))
                eff_tp = 1
                eff_dp = eff_ep if eff_ep > 1 else 1
                eff_pp = max(1, int(pp_size)) if pp_size is not None else 1
                eff_enable_dp = (eff_dp > 1)
            elif tp_size is not None and ep_size is None and dp_size is None:
                eff_tp = max(1, int(tp_size))
                eff_ep = 1
                eff_dp = 1
                eff_pp = max(1, int(pp_size)) if pp_size is not None else 1
                eff_enable_dp = False
            else:
                eff_tp = max(1, int(tp_size)) if tp_size is not None else 1
                eff_dp = max(1, int(dp_size)) if dp_size is not None else 1
                eff_ep = max(1, int(ep_size)) if ep_size is not None else 1
                eff_pp = max(1, int(pp_size)) if pp_size is not None else 1
                eff_enable_dp = (eff_dp > 1)
        else:
            eff_tp = max(1, int(tp_size)) if tp_size is not None else int(topo["tp_size"])
            eff_dp = max(1, int(dp_size)) if dp_size is not None else int(topo["dp_size"])
            eff_ep = max(1, int(ep_size)) if ep_size is not None else int(topo["ep_size"])
            eff_pp = max(1, int(pp_size)) if pp_size is not None else int(topo["pp_size"])
            eff_enable_dp = bool(topo.get("enable_dp_attention", eff_dp > 1))
        world_stage = max(eff_tp * eff_dp, eff_ep)
        moe_tp = max(1, world_stage // eff_ep) if eff_ep > 1 else eff_tp
        topo = {
            "parallel": _canonical_parallel_tag(eff_tp, eff_dp, eff_ep, eff_pp),
            "tp_size": eff_tp,
            "dp_size": eff_dp,
            "ep_size": eff_ep,
            "moe_tp_size": moe_tp,
            "pp_size": eff_pp,
            "world_size": world_stage * eff_pp,
            "enable_dp_attention": eff_enable_dp,
        }
        parallel_source = "cli_flags"

    if topo is None:
        if is_moe:
            topo = {
                "parallel": "ep8",
                "tp_size": 1,
                "dp_size": 8,
                "ep_size": 8,
                "moe_tp_size": 1,
                "pp_size": 1,
                "world_size": 8,
                "enable_dp_attention": True,
            }
        else:
            topo = {
                "parallel": "tp8",
                "tp_size": 8,
                "dp_size": 1,
                "ep_size": 1,
                "moe_tp_size": 8,
                "pp_size": 1,
                "world_size": 8,
                "enable_dp_attention": False,
            }

    tp = max(1, int(topo["tp_size"]))
    dp = max(1, int(topo["dp_size"]))
    ep = max(1, int(topo["ep_size"]))
    pp = max(1, int(topo["pp_size"]))
    moe_tp = max(1, int(topo["moe_tp_size"]))
    world = max(1, int(topo["world_size"]))
    uses_ep = bool(is_moe and ep > 1)
    uses_tp_ar = bool(tp > 1 or moe_tp > 1)
    experts_per_rank = max(1, n_routed // ep) if uses_ep else (n_routed if is_moe else 0)

    bundle_roles = list(bundle_ctx.get("bundle_required_roles") or [])
    req_glue = list(mspec["required_glue_roles"])
    for r in bundle_roles:
        if r.startswith("glue_") and r not in req_glue:
            req_glue.append(r)

    arch_from_l4 = str(l4_fields.get("arch") or "").lower().strip()
    resolved_arch = (
        str(arch_arg or "").lower().strip()
        or arch_from_l4
        or str(bundle_ctx.get("gfx_arch") or "").lower().strip()
        or "gfx942"
    )

    # Field-level provenance of the effective target spec (manual CLI always wins).
    manual_overrides = []
    for flag, val in (("model", model_arg), ("parallel", parallel), ("launch_cmd", launch_cmd),
                      ("arch", arch_arg), ("tp_size", tp_size), ("dp_size", dp_size),
                      ("ep_size", ep_size), ("pp_size", pp_size)):
        if _l4_filled(val) and not (flag == "parallel" and str(val).strip().lower() == "auto"):
            manual_overrides.append(flag)
            field_sources[flag] = "manual_cli"
    _model_src = mspec.get("source", "extractor_default")
    field_sources.setdefault("model", "extractor_default" if str(_model_src).startswith("default_") else str(_model_src))
    if str(parallel_source).startswith("cli_") or parallel_source == "launch_cmd":
        field_sources["parallel"] = "manual_cli"
    elif str(parallel_source).startswith("l4_workload"):
        field_sources["parallel"] = "l4_workload"
    else:
        field_sources["parallel"] = str(parallel_source)
    if "arch" not in field_sources:
        field_sources["arch"] = (
            "l4_workload" if arch_from_l4 else
            ("from_bundle" if bundle_ctx.get("gfx_arch") else "extractor_default")
        )

    mspec.update({
        "parallel": str(topo["parallel"]),
        "parallel_source": parallel_source,
        "tp_size": tp,
        "dp_size": dp,
        "ep_size": ep,
        "moe_tp_size": moe_tp,
        "pp_size": pp,
        "world_size": world,
        "enable_dp_attention": bool(topo.get("enable_dp_attention", dp > 1)),
        "uses_ep": uses_ep,
        "uses_tp_allreduce": uses_tp_ar,
        "experts_per_rank": experts_per_rank,
        "required_glue_roles": req_glue,
        "bundle_required_roles": bundle_roles,
        "resolved_arch": resolved_arch,
        "l4_workload": dict(l4_fields),
        "l4_workload_field_sources": dict(l4_ctx["field_sources"]),
        "l4_workload_source": l4_ctx["source"],
        "input_precedence": {
            "order": ["manual_cli", "l4_workload", "l3_bundle", "extractor_default"],
            "field_sources": dict(field_sources),
            "manual_overrides": manual_overrides,
            "parallel_source": parallel_source,
            "l4_workload_source": l4_ctx["source"],
        },
        **({"bundle_source": bundle_ctx["bundle_source"]} if bundle_ctx.get("bundle_source") else {}),
    })
    return mspec


# ---------------------------------------------------------------------------
# Shared stdlib-only HIP Fatbin (.so / .a / .o) & AMDGPU ELF Metadata Helper.
# Used identically on host (_scan_local_rootfs + unit tests) and injected into
# both Tier-1 (_CONTAINER_INGEST_PY) and Tier-2 (_CONTAINER_BIND_PY) container
# probes so .so/.a unpacking works seamlessly everywhere (zero GPU/HIP init).
# ---------------------------------------------------------------------------
_FATBIN_HELPER_PY = r'''
import hashlib as _fb_hashlib
import os as _fb_os
import shutil as _fb_shutil
import struct as _fb_struct
import subprocess as _fb_sp
import tempfile as _fb_tf
import zlib as _fb_zlib

_AMDGPU_MACH_MAP = {
    0x28: "gfx900",
    0x2A: "gfx902",
    0x2C: "gfx906",
    0x2E: "gfx908",
    0x3F: "gfx90a",
    0x40: "gfx90a",
    0x46: "gfx940",
    0x47: "gfx941",
    0x4C: "gfx942",
    0x4F: "gfx950",
    0x32: "gfx1030",
    0x41: "gfx1100",
    0x48: "gfx1200",
    0x4E: "gfx1201",
}


def _mp_unpack(buf, pos=0):
    """Minimal pure-Python MsgPack decoder for AMDHSA NT_AMDGPU_METADATA notes."""
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            out[k] = v
        return out, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        out = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            out.append(v)
        return out, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos:pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]
        return buf[pos + 1:pos + 1 + n], pos + 1 + n
    if b == 0xC5:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2:pos + 2 + n], pos + 2 + n
    if b == 0xC6:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4:pos + 4 + n], pos + 4 + n
    if b == 0xCA:
        return _fb_struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return _fb_struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return _fb_struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return _fb_struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return _fb_struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return _fb_struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return _fb_struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return _fb_struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return _fb_struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b == 0xD9:
        n = buf[pos]
        return buf[pos + 1:pos + 1 + n].decode("utf-8", errors="replace"), pos + 1 + n
    if b == 0xDA:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        return buf[pos + 2:pos + 2 + n].decode("utf-8", errors="replace"), pos + 2 + n
    if b == 0xDB:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        return buf[pos + 4:pos + 4 + n].decode("utf-8", errors="replace"), pos + 4 + n
    if b == 0xDC:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDD:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = []
        for _ in range(n):
            v, pos = _mp_unpack(buf, pos)
            out.append(v)
        return out, pos
    if b == 0xDE:
        n = _fb_struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            out[k] = v
        return out, pos
    if b == 0xDF:
        n = _fb_struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out = {}
        for _ in range(n):
            k, pos = _mp_unpack(buf, pos)
            v, pos = _mp_unpack(buf, pos)
            out[k] = v
        return out, pos
    raise ValueError(f"Unsupported MsgPack tag 0x{b:02x}")


def inspect_amdgpu_co_bytes(raw_bytes):
    """Pure-Python ELF64 AMDGPU metadata inspector (NT_AMDGPU_METADATA MsgPack + .symtab/.dynsym + DWARF)."""
    info = {
        "is_amdgpu": False,
        "elf_arch": "",
        "has_dwarf": False,
        "lds_bytes": 0,
        "vgpr_count": 0,
        "agpr_count": 0,
        "sgpr_count": 0,
        "private_bytes": 0,
        "wave_size": 64,
        "max_flat_workgroup_size": 0,
        "reqd_workgroup_size": [],
        "kernarg_segment_size": 0,
        "waves_per_block": 0,
        "kernels": [],
    }
    if not raw_bytes or len(raw_bytes) < 64 or raw_bytes[:4] != b"\x7fELF" or raw_bytes[4] != 2 or raw_bytes[5] != 1:
        return info
    e_machine = _fb_struct.unpack_from("<H", raw_bytes, 18)[0]
    e_flags = _fb_struct.unpack_from("<I", raw_bytes, 48)[0]
    info["is_amdgpu"] = (e_machine == 224)
    info["elf_arch"] = _AMDGPU_MACH_MAP.get(e_flags & 0xFF, "")
    e_phoff = _fb_struct.unpack_from("<Q", raw_bytes, 32)[0]
    e_shoff = _fb_struct.unpack_from("<Q", raw_bytes, 40)[0]
    e_phentsize, e_phnum = _fb_struct.unpack_from("<HH", raw_bytes, 54)
    e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", raw_bytes, 58)

    note_slices = []
    sections = {}
    if e_shoff and e_shentsize >= 64 and 0 < e_shnum < 4096 and e_shstrndx < e_shnum:
        shstr_hdr = e_shoff + e_shstrndx * e_shentsize
        if shstr_hdr + 40 <= len(raw_bytes):
            shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", raw_bytes, shstr_hdr + 24)
            shstr = raw_bytes[shstr_off:shstr_off + min(shstr_sz, 524288)]
            for i in range(e_shnum):
                off = e_shoff + i * e_shentsize
                if off + 64 > len(raw_bytes):
                    break
                sh_name, sh_type = _fb_struct.unpack_from("<II", raw_bytes, off)
                sh_offset, sh_size = _fb_struct.unpack_from("<QQ", raw_bytes, off + 24)
                sh_entsize = _fb_struct.unpack_from("<Q", raw_bytes, off + 56)[0]
                end_nm = shstr.find(b"\x00", sh_name)
                sname = shstr[sh_name:end_nm].decode("ascii", errors="ignore") if end_nm != -1 else ""
                sections[sname] = (i, sh_type, sh_offset, sh_size, sh_entsize)
                if sname in (".debug_info", ".debug_line"):
                    info["has_dwarf"] = True
                if (sh_type == 7 or sname == ".note") and sh_offset + sh_size <= len(raw_bytes):
                    note_slices.append((sh_offset, sh_size))

    if not note_slices and e_phoff and e_phnum and e_phentsize >= 56:
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 40 > len(raw_bytes):
                break
            p_type = _fb_struct.unpack_from("<I", raw_bytes, off)[0]
            if p_type == 4:
                p_offset = _fb_struct.unpack_from("<Q", raw_bytes, off + 8)[0]
                p_filesz = _fb_struct.unpack_from("<Q", raw_bytes, off + 32)[0]
                if p_offset + p_filesz <= len(raw_bytes):
                    note_slices.append((p_offset, p_filesz))

    kernels = []
    for n_off, n_sz in note_slices:
        p = n_off
        end = n_off + n_sz
        while p + 12 <= end:
            namesz, descsz, ntype = _fb_struct.unpack_from("<III", raw_bytes, p)
            p += 12
            name = raw_bytes[p:p + namesz].rstrip(b"\x00")
            p += (namesz + 3) & ~3
            desc = raw_bytes[p:p + descsz]
            p += (descsz + 3) & ~3
            if ntype == 32 and name == b"AMDGPU" and desc:
                try:
                    meta, _ = _mp_unpack(desc, 0)
                    if isinstance(meta, dict) and isinstance(meta.get("amdhsa.kernels"), list):
                        for k in meta["amdhsa.kernels"]:
                            if not isinstance(k, dict):
                                continue
                            kname = str(k.get(".name") or k.get(".symbol") or "").replace(".kd", "")
                            ksym = str(k.get(".symbol") or kname).replace(".kd", "")
                            if not kname:
                                continue
                            reqd_wg = k.get(".reqd_workgroup_size")
                            reqd_list = [int(x) for x in reqd_wg if isinstance(x, (int, float))] if isinstance(reqd_wg, (list, tuple)) else []
                            max_wg = int(k.get(".max_flat_workgroup_size", 0) or 0)
                            karg_sz = int(k.get(".kernarg_segment_size", 0) or 0)
                            wsize = int(k.get(".wavefront_size", 64) or 64)
                            eff_threads = 0
                            if reqd_list:
                                p_t = 1
                                for d in reqd_list:
                                    p_t *= max(1, d)
                                eff_threads = p_t
                            elif max_wg > 0:
                                eff_threads = max_wg
                            kernels.append({
                                "name": kname,
                                "symbol": ksym,
                                "vgpr_count": int(k.get(".vgpr_count", 0) or 0),
                                "agpr_count": int(k.get(".agpr_count", 0) or 0),
                                "sgpr_count": int(k.get(".sgpr_count", 0) or 0),
                                "lds_bytes": int(k.get(".group_segment_fixed_size", 0) or 0),
                                "private_bytes": int(k.get(".private_segment_fixed_size", 0) or 0),
                                "wave_size": wsize,
                                "max_flat_workgroup_size": max_wg,
                                "reqd_workgroup_size": reqd_list,
                                "kernarg_segment_size": karg_sz,
                                "waves_per_block": max(1, eff_threads // max(1, wsize)) if eff_threads > 0 else 0,
                            })
                except Exception:
                    pass

    # Fallback: read STT_FUNC symbols in .text if .note had no amdhsa.kernels
    if not kernels and ".text" in sections:
        text_idx = sections[".text"][0]
        for s_sec, str_sec in ((".symtab", ".strtab"), (".dynsym", ".dynstr")):
            if s_sec in sections and str_sec in sections:
                _, _, s_off, s_sz, s_ent = sections[s_sec]
                _, _, st_off, st_sz, _ = sections[str_sec]
                if s_ent < 24 or s_off + s_sz > len(raw_bytes) or st_off + st_sz > len(raw_bytes):
                    continue
                for pos in range(s_off, s_off + s_sz, s_ent):
                    st_name, st_info, _, st_shndx, _, st_size = _fb_struct.unpack_from("<IBBHQQ", raw_bytes, pos)
                    if st_shndx == text_idx and (st_info & 0xF) == 2 and st_size > 0:
                        end_s = raw_bytes.find(b"\x00", st_off + st_name, st_off + st_sz)
                        if end_s != -1:
                            nm = raw_bytes[st_off + st_name:end_s].decode("utf-8", errors="replace").replace(".kd", "")
                            if nm:
                                kernels.append({
                                    "name": nm,
                                    "symbol": nm,
                                    "vgpr_count": 0,
                                    "agpr_count": 0,
                                    "sgpr_count": 0,
                                    "lds_bytes": 0,
                                    "private_bytes": 0,
                                    "wave_size": 64,
                                    "max_flat_workgroup_size": 0,
                                    "reqd_workgroup_size": [],
                                    "kernarg_segment_size": 0,
                                    "waves_per_block": 0,
                                })
                if kernels:
                    break

    info["kernels"] = kernels
    if kernels:
        info["vgpr_count"] = max(k["vgpr_count"] for k in kernels)
        info["agpr_count"] = max(k["agpr_count"] for k in kernels)
        info["sgpr_count"] = max(k["sgpr_count"] for k in kernels)
        info["lds_bytes"] = max(k["lds_bytes"] for k in kernels)
        info["private_bytes"] = max(k.get("private_bytes", 0) for k in kernels)
        info["wave_size"] = kernels[0].get("wave_size", 64) or 64
        info["max_flat_workgroup_size"] = max(k.get("max_flat_workgroup_size", 0) for k in kernels)
        info["kernarg_segment_size"] = max(k.get("kernarg_segment_size", 0) for k in kernels)
        for k in kernels:
            if k.get("reqd_workgroup_size"):
                info["reqd_workgroup_size"] = k["reqd_workgroup_size"]
                break
        info["waves_per_block"] = max(k.get("waves_per_block", 0) for k in kernels)
    return info


def _parse_uncompressed_clang_bundles(buf, target_arch):
    """Extract ALL AMDGPU ELF objects matching target_arch from uncompressed __CLANG_OFFLOAD_BUNDLE__ blocks."""
    out = []
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    pos = 0
    n = len(buf)
    while pos < n:
        mpos = buf.find(magic, pos)
        if mpos == -1 or mpos + 32 > n:
            break
        num_bundles = _fb_struct.unpack_from("<Q", buf, mpos + 24)[0]
        if num_bundles == 0 or num_bundles > 256:
            pos = mpos + 24
            continue
        cur = mpos + 32
        max_end = mpos + 32
        for _ in range(num_bundles):
            if cur + 24 > n:
                break
            b_off, b_sz, t_len = _fb_struct.unpack_from("<QQQ", buf, cur)
            cur += 24
            if cur + t_len > n or t_len > 1024:
                break
            triple = buf[cur:cur + t_len].decode("ascii", errors="ignore").lower()
            cur += t_len
            end_b = mpos + b_off + b_sz
            if end_b <= n and end_b > max_end:
                max_end = end_b
            if target_arch in triple and ("amdgcn" in triple or "hip" in triple) and b_sz > 64 and end_b <= n:
                cand = buf[mpos + b_off:end_b]
                if cand[:4] == b"\x7fELF":
                    out.append(cand)
        pos = max(mpos + 32, max_end)
    return out


def _decompress_ccob_blocks(buf, target_arch):
    """Extract AMDGPU ELFs from LLVM Compressed Offload Bundles (CCOB v1/v2/v3, zlib or zstd)."""
    out = []
    ccob_zstd_slices = []
    pos = 0
    n = len(buf)
    while pos < n:
        mpos = buf.find(b"CCOB", pos)
        if mpos == -1 or mpos + 16 > n:
            break
        ver, method = _fb_struct.unpack_from("<HH", buf, mpos + 4)
        if ver not in (1, 2, 3) or method not in (0, 1):
            pos = mpos + 4
            continue
        if ver == 1:
            if mpos + 12 > n:
                break
            uncomp_sz = _fb_struct.unpack_from("<I", buf, mpos + 8)[0]
            hdr_len = 12
            total_sz = 0
        elif ver == 2:
            if mpos + 24 > n:
                break
            total_sz, uncomp_sz = _fb_struct.unpack_from("<II", buf, mpos + 8)
            hdr_len = 24
        else:  # ver == 3
            if mpos + 32 > n:
                break
            total_sz, uncomp_sz = _fb_struct.unpack_from("<QQ", buf, mpos + 8)
            hdr_len = 32

        if uncomp_sz <= 32:
            pos = mpos + 4
            continue
        end_pos = (mpos + total_sz) if (total_sz > hdr_len and mpos + total_sz <= n) else n
        if uncomp_sz > 256 * 1024 * 1024:
            # Large multi-arch CCOB (e.g. librccl.so 2.4 GB uncompressed): delegate directly to clang-offload-bundler
            if method == 1 and total_sz > hdr_len and mpos + total_sz <= n:
                ccob_zstd_slices.append(buf[mpos:mpos + total_sz])
            pos = end_pos if (total_sz > hdr_len and end_pos > mpos) else (mpos + hdr_len)
            continue
        payload = buf[mpos + hdr_len:end_pos]
        decompressed = None
        if method == 0:  # zlib
            try:
                dobj = _fb_zlib.decompressobj()
                decompressed = dobj.decompress(payload, uncomp_sz + 1024)
            except Exception:
                try:
                    decompressed = _fb_zlib.decompress(payload)
                except Exception:
                    decompressed = None
        elif method == 1:  # zstd
            try:
                import zstandard as _zstd  # type: ignore
                dctx = _zstd.ZstdDecompressor()
                decompressed = dctx.decompress(payload, max_output_size=uncomp_sz + 1024)
            except Exception:
                decompressed = None
            if decompressed is None:
                # Pure-stdlib ctypes fallback using system libzstd.so.1 inside ROCm containers
                try:
                    import ctypes as _ct
                    _zl = _ct.CDLL("libzstd.so.1")
                    _zl.ZSTD_decompress.argtypes = [_ct.c_void_p, _ct.c_size_t, _ct.c_void_p, _ct.c_size_t]
                    _zl.ZSTD_decompress.restype = _ct.c_size_t
                    _zl.ZSTD_isError.argtypes = [_ct.c_size_t]
                    _zl.ZSTD_isError.restype = _ct.c_uint
                    _dst = _ct.create_string_buffer(uncomp_sz + 64)
                    _r = _zl.ZSTD_decompress(_dst, uncomp_sz + 64, payload, len(payload))
                    if not _zl.ZSTD_isError(_r) and _r > 0:
                        decompressed = _dst.raw[:_r]
                except Exception:
                    decompressed = None
            if decompressed is None and total_sz > hdr_len and mpos + total_sz <= n:
                ccob_zstd_slices.append(buf[mpos:mpos + total_sz])

        if decompressed:
            out.extend(_parse_uncompressed_clang_bundles(decompressed, target_arch))
        pos = end_pos if (total_sz > hdr_len and end_pos > mpos) else (mpos + hdr_len)
    return out, ccob_zstd_slices


def _read_elf_fatbin_sections_from_bytes(data, max_sec_bytes=128 * 1024 * 1024):
    """Return list of raw bytes for .hip_fatbin sections in an ELF64 buffer (or [] if none)."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    e_shoff = _fb_struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", data, 58)
    if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shnum > 8192 or e_shstrndx >= e_shnum:
        return []
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    if shstr_hdr + 40 > len(data):
        return []
    shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", data, shstr_hdr + 24)
    shstr = data[shstr_off:shstr_off + min(shstr_sz, 524288)]
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 40 > len(data):
            break
        sh_name = _fb_struct.unpack_from("<I", data, off)[0]
        end_nm = shstr.find(b"\x00", sh_name)
        sname = shstr[sh_name:end_nm] if end_nm != -1 else b""
        if sname in (b".hip_fatbin", b".hipFatBinSegment", b"__hip_fatbin"):
            fb_off, fb_sz = _fb_struct.unpack_from("<QQ", data, off + 24)
            if 64 < fb_sz <= max_sec_bytes and fb_off + fb_sz <= len(data):
                secs.append(data[fb_off:fb_off + fb_sz])
    return secs


def _inspect_elf_section_summary(filepath, top_k=8):
    """Return list of (section_name, size_bytes) sorted by size desc for ELF64 diagnostics."""
    secs = []
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return []
            e_shoff = _fb_struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", hdr, 58)
            if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shnum > 8192 or e_shstrndx >= e_shnum:
                return []
            f.seek(e_shoff)
            sh_tbl = f.read(e_shnum * e_shentsize)
            shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", sh_tbl, e_shstrndx * e_shentsize + 24)
            f.seek(shstr_off)
            shstr = f.read(min(shstr_sz, 524288))
            for i in range(e_shnum):
                off = i * e_shentsize
                sh_name = _fb_struct.unpack_from("<I", sh_tbl, off)[0]
                end_nm = shstr.find(b"\x00", sh_name)
                sname = shstr[sh_name:end_nm].decode("ascii", errors="ignore") if end_nm != -1 else ""
                _, sh_sz = _fb_struct.unpack_from("<QQ", sh_tbl, off + 24)
                if sname and sh_sz > 0:
                    secs.append((sname, sh_sz))
    except Exception:
        return []
    secs.sort(key=lambda t: -t[1])
    return secs[:top_k]


def _probe_elf_fatbin_sections(filepath):
    """Fast <1ms ELF64 header probe returning list of (section_name, offset, size) for HIP/LLVM offload sections."""
    found = []
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return []
            e_shoff = _fb_struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = _fb_struct.unpack_from("<HHH", hdr, 58)
            if not e_shoff or e_shentsize < 64 or e_shnum == 0 or e_shnum > 8192 or e_shstrndx >= e_shnum:
                return []
            f.seek(e_shoff)
            sh_tbl = f.read(e_shnum * e_shentsize)
            shstr_off, shstr_sz = _fb_struct.unpack_from("<QQ", sh_tbl, e_shstrndx * e_shentsize + 24)
            f.seek(shstr_off)
            shstr = f.read(min(shstr_sz, 524288))
            for i in range(e_shnum):
                off = i * e_shentsize
                sh_name = _fb_struct.unpack_from("<I", sh_tbl, off)[0]
                end_nm = shstr.find(b"\x00", sh_name)
                sname = shstr[sh_name:end_nm] if end_nm != -1 else b""
                if sname in (b".hip_fatbin", b".hipFatBinSegment", b"__hip_fatbin", b".llvm.offloading", b".gnu.offload_lto"):
                    fb_off, fb_sz = _fb_struct.unpack_from("<QQ", sh_tbl, off + 24)
                    if fb_sz > 64:
                        found.append((sname.decode("ascii", errors="ignore"), fb_off, fb_sz))
    except Exception:
        return []
    return found


def _read_elf_fatbin_sections_from_file(filepath, max_sec_bytes=1024 * 1024 * 1024):
    """Fast <1ms ELF64 header check; reads ONLY .hip_fatbin / offload section bytes if present."""
    meta = _probe_elf_fatbin_sections(filepath)
    if not meta:
        return []
    secs = []
    try:
        with open(filepath, "rb") as f:
            for _sname, fb_off, fb_sz in meta:
                if 64 < fb_sz <= max_sec_bytes:
                    f.seek(fb_off)
                    secs.append(f.read(fb_sz))
    except Exception:
        return []
    return secs


def _iter_ar_fatbin_sections(ar_path, max_archive_bytes=256 * 1024 * 1024):
    """Parse Unix `ar` archive (.a) and return .hip_fatbin slices from member .o files."""
    secs = []
    try:
        sz = _fb_os.path.getsize(ar_path)
        if sz < 68 or sz > max_archive_bytes:
            return []
        with open(ar_path, "rb") as f:
            if f.read(8) != b"!<arch>\n":
                return []
            pos = 8
            while pos + 60 <= sz:
                f.seek(pos)
                hdr = f.read(60)
                if len(hdr) < 60 or hdr[58:60] != b"`\n":
                    break
                name = hdr[:16].decode("ascii", errors="ignore").strip()
                try:
                    m_sz = int(hdr[48:58].decode("ascii", errors="ignore").strip())
                except ValueError:
                    break
                data_start = pos + 60
                if m_sz > 64 and name not in ("/", "//", "/SYM64/"):
                    f.seek(data_start)
                    head4 = f.read(4)
                    if head4 == b"\x7fELF":
                        f.seek(data_start)
                        member_bytes = f.read(m_sz)
                        secs.extend(_read_elf_fatbin_sections_from_bytes(member_bytes))
                pos = data_start + m_sz + (m_sz & 1)
    except Exception:
        return []
    return secs


def _find_rocm_tool(names):
    for nm in names:
        for d in ("/opt/rocm/bin", "/opt/rocm/llvm/bin", "/usr/bin"):
            cand = _fb_os.path.join(d, nm)
            if _fb_os.path.isfile(cand) and _fb_os.access(cand, _fb_os.X_OK):
                return cand
        hit = _fb_shutil.which(nm)
        if hit:
            return hit
    return ""


def _unbundle_via_rocm_tools(filepath, target_arch, zstd_slices=None, max_cos=256):
    """Fallback using ROCm roc-obj-extract (multi-TU native) or clang-offload-bundler on CCOB slices."""
    extracted = []
    limit = None if (max_cos is None or int(max_cos) <= 0) else int(max_cos)
    roc_extract = _find_rocm_tool(("roc-obj-extract",))
    if roc_extract and filepath:
        tmpd = _fb_tf.mkdtemp(prefix="hsim_rocobj_")
        try:
            _fb_sp.run(
                [roc_extract, "-o", tmpd, filepath],
                stdout=_fb_sp.DEVNULL,
                stderr=_fb_sp.DEVNULL,
                timeout=90,
                check=False,
            )
            for fn in sorted(_fb_os.listdir(tmpd)):
                if limit is not None and len(extracted) >= limit:
                    break
                fp = _fb_os.path.join(tmpd, fn)
                if not _fb_os.path.isfile(fp) or _fb_os.path.getsize(fp) <= 64:
                    continue
                low_fn = fn.lower()
                raw = open(fp, "rb").read()
                if raw[:4] != b"\x7fELF":
                    continue
                einfo = inspect_amdgpu_co_bytes(raw)
                if not einfo["is_amdgpu"]:
                    continue
                if (target_arch in low_fn) or (einfo["elf_arch"] == target_arch):
                    extracted.append(raw)
        except Exception:
            pass
        finally:
            _fb_shutil.rmtree(tmpd, ignore_errors=True)
        if extracted and not zstd_slices:
            return extracted

    bundler = _find_rocm_tool(("clang-offload-bundler",))
    if not bundler:
        return extracted

    llvm_strip = _find_rocm_tool(("llvm-strip",))
    inputs = list(zstd_slices or [])
    tmp_files = []
    try:
        if not inputs and filepath:
            probe_paths = [filepath]
        else:
            probe_paths = []
            slice_iter = inputs if limit is None else inputs[:limit]
            for sl in slice_iter:
                tf = _fb_tf.NamedTemporaryFile(suffix=".fatbin", delete=False)
                tf.write(sl)
                tf.close()
                tmp_files.append(tf.name)
                probe_paths.append(tf.name)
        for p_in in probe_paths:
            if limit is not None and len(extracted) >= limit:
                break
            try:
                out_lst = _fb_sp.check_output(
                    [bundler, "--type=o", f"--input={p_in}", "--list"],
                    stderr=_fb_sp.DEVNULL,
                    text=True,
                    timeout=30,
                )
            except Exception:
                continue
            targets = [ln.strip() for ln in out_lst.splitlines() if target_arch in ln.lower() and "amdgcn" in ln.lower()]
            # Prefer xnack- over xnack+ when both exist to avoid duplicating identical 50MB RCCL ELFs
            xnack_minus = [t for t in targets if "xnack-" in t.lower()]
            if xnack_minus and len(targets) > 1:
                targets = xnack_minus[:1]
            for tgt in targets:
                if limit is not None and len(extracted) >= limit:
                    break
                tf_out = _fb_tf.NamedTemporaryFile(suffix=".co", delete=False)
                tf_out.close()
                tmp_files.append(tf_out.name)
                try:
                    _fb_sp.check_call(
                        [bundler, "--type=o", "--unbundle", f"--targets={tgt}", f"--input={p_in}", f"--output={tf_out.name}"],
                        stdout=_fb_sp.DEVNULL,
                        stderr=_fb_sp.DEVNULL,
                        timeout=90,
                    )
                    if _fb_os.path.isfile(tf_out.name) and _fb_os.path.getsize(tf_out.name) > 64:
                        # Strip massive DWARF .debug_* sections (>40MB ELFs such as librccl.so 230MB -> 51MB)
                        # while keeping 100% of .text, .symtab, and .note metadata intact.
                        if llvm_strip and _fb_os.path.getsize(tf_out.name) > 40 * 1024 * 1024:
                            tf_s = _fb_tf.NamedTemporaryFile(suffix=".stripped.co", delete=False)
                            tf_s.close()
                            tmp_files.append(tf_s.name)
                            try:
                                _fb_sp.check_call(
                                    [llvm_strip, "--strip-debug", "-o", tf_s.name, tf_out.name],
                                    stdout=_fb_sp.DEVNULL,
                                    stderr=_fb_sp.DEVNULL,
                                    timeout=60,
                                )
                                if _fb_os.path.isfile(tf_s.name) and _fb_os.path.getsize(tf_s.name) > 64:
                                    tf_out_use = tf_s.name
                                else:
                                    tf_out_use = tf_out.name
                            except Exception:
                                tf_out_use = tf_out.name
                        else:
                            tf_out_use = tf_out.name
                        raw = open(tf_out_use, "rb").read()
                        if raw[:4] == b"\x7fELF":
                            extracted.append(raw)
                except Exception:
                    pass
    finally:
        for p in tmp_files:
            try:
                _fb_os.unlink(p)
            except OSError:
                pass
    return extracted


def extract_all_fatbin_cos_for_arch(filepath, target_arch, max_cos=256, trunc_out=None):
    """
    Extract ALL target_arch AMDGPU ELF (.co) translation units from a HIP .so/.a/.o file.
    Returns list of (tu_index, raw_co_bytes, elf_info) deduplicated by SHA-256.
    Pass max_cos<=0 for unlimited extraction. If trunc_out dict is provided, records
    exact dropped_tus when limit truncates additional unique target_arch TUs.
    Fast <1ms exit for host-only .so libraries without .hip_fatbin.
    """
    t_arch = target_arch.lower().strip()
    limit = None if (max_cos is None or int(max_cos) <= 0) else int(max_cos)
    low_p = filepath.lower()
    has_oversized_fb = False
    if low_p.endswith(".a"):
        fb_secs = _iter_ar_fatbin_sections(filepath, max_archive_bytes=1024 * 1024 * 1024)
    else:
        fb_meta = _probe_elf_fatbin_sections(filepath)
        has_oversized_fb = any(sz > 1024 * 1024 * 1024 for _, _, sz in fb_meta)
        fb_secs = _read_elf_fatbin_sections_from_file(filepath) if fb_meta else []
        # Also scan .rodata of MORI / MegaMoE / FlyDSL .so files for embedded CCOB / __CLANG_OFFLOAD_BUNDLE__
        if not fb_secs and any(w in low_p for w in ("mori", "megamoe", "mega_moe", "flydsl", "dispatch", "combine")):
            try:
                f_sz = _fb_os.path.getsize(filepath)
                if 64 < f_sz <= 128 * 1024 * 1024:
                    raw_all = open(filepath, "rb").read()
                    if b"__CLANG_OFFLOAD_BUNDLE__" in raw_all or b"CCOB" in raw_all:
                        fb_secs.append(raw_all)
            except Exception:
                pass

    if not fb_secs and not has_oversized_fb:
        return []

    raw_cos = []
    zstd_slices = []
    for sec in fb_secs:
        raw_cos.extend(_parse_uncompressed_clang_bundles(sec, t_arch))
        ccob_cos, z_sl = _decompress_ccob_blocks(sec, t_arch)
        raw_cos.extend(ccob_cos)
        zstd_slices.extend(z_sl)

    # If .hip_fatbin existed (including oversized or zstd CCOB in ROCm 7.0), invoke roc-obj-extract / bundler
    if not raw_cos or zstd_slices or has_oversized_fb:
        # When tracking truncation with a finite limit, probe +1 to detect overflow accurately
        probe_limit = (limit + 1) if (limit is not None and trunc_out is not None) else limit
        raw_cos.extend(_unbundle_via_rocm_tools(filepath, t_arch, zstd_slices=zstd_slices, max_cos=probe_limit))

    deduped = []
    seen_sha = set()
    dropped_tus = 0
    for raw in raw_cos:
        if len(raw) <= 64 or raw[:4] != b"\x7fELF":
            continue
        h = _fb_hashlib.sha256(raw).hexdigest()
        if h in seen_sha:
            continue
        einfo = inspect_amdgpu_co_bytes(raw)
        if not einfo["is_amdgpu"]:
            continue
        if einfo["elf_arch"] and einfo["elf_arch"] != t_arch:
            continue
        seen_sha.add(h)
        if limit is not None and len(deduped) >= limit:
            dropped_tus += 1
            if trunc_out is None:
                break
            continue
        deduped.append((len(deduped), raw, einfo))
    if isinstance(trunc_out, dict):
        trunc_out["limit"] = limit or 0
        trunc_out["extracted_tus"] = len(deduped)
        trunc_out["dropped_tus"] = dropped_tus
    return deduped
'''

_FATBIN_NS: Dict[str, Any] = {}
exec(compile(_FATBIN_HELPER_PY, "<hsim_fatbin_helper>", "exec"), _FATBIN_NS)


def inspect_amdgpu_co_bytes(raw_bytes: bytes) -> Dict[str, Any]:
    return _FATBIN_NS["inspect_amdgpu_co_bytes"](raw_bytes)


def extract_all_fatbin_cos_for_arch(
    filepath: str,
    target_arch: str,
    max_cos: int = 256,
    trunc_out: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    return _FATBIN_NS["extract_all_fatbin_cos_for_arch"](
        filepath, target_arch, max_cos=max_cos, trunc_out=trunc_out
    )


# ---------------------------------------------------------------------------
# Shared stdlib-only Host-Code & Config Extractor (Compute + IO).
# Extracts real launch geometry (CTAs / block_num / warp_num_per_block /
# threads_per_block / splitK / num_kv_splits / block_m / shmem_heap_gb)
# directly from SGLang / vLLM / AITER / MORI / FlyDSL host Python, C++/HIP,
# CSV tuning tables, and JSON configs inside the inference image.
# Runs identically inside Docker container probes AND local rootfs scans.
# ---------------------------------------------------------------------------
_HOST_SPEC_HELPER_PY = r'''
import ast as _hs_ast
import csv as _hs_csv
import json as _hs_json
import os as _hs_os
import re as _hs_re

_HS_SKIP_DIRS = {"__pycache__", ".git", "tests", "test", "docs", "examples", "benchmarks", "benchmark", "node_modules"}

_HS_COMMON_LLM_DIMS = {
    128, 256, 512, 576, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4096,
    5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384, 18432, 24576, 28672,
}


def _hs_safe_int(val, default=0):
    try:
        s = str(val).strip()
        if not s:
            return default
        if s.lower().startswith("0x"):
            return int(s, 16)
        return int(float(s))
    except Exception:
        return default


def _hs_parse_bytes_expr(expr):
    """Parse common Python/C++ byte-size expressions like `4 * 1024**3`, `6 << 30`, `'8G'`, `4294967296` -> GB."""
    if not expr:
        return 0.0
    s = str(expr).strip().strip("'\"")
    if not s:
        return 0.0
    m_unit = _hs_re.match(r"^(\d+(?:\.\d+)?)\s*([gGmMkK][iI]?[bB]?)$", s)
    if m_unit:
        num = float(m_unit.group(1))
        u = m_unit.group(2).lower()
        if u.startswith("g"):
            return round(num, 3)
        if u.startswith("m"):
            return round(num / 1024.0, 3)
        if u.startswith("k"):
            return round(num / (1024.0 * 1024.0), 6)
    m_pow = _hs_re.search(r"(\d+(?:\.\d+)?)\s*\*\s*(?:1024\s*\*\*\s*3|1024\s*\*\s*1024\s*\*\s*1024|1\s*<<\s*30)", s)
    if m_pow:
        return round(float(m_pow.group(1)), 3)
    m_sh = _hs_re.search(r"(\d+)\s*<<\s*30", s)
    if m_sh:
        return round(float(m_sh.group(1)), 3)
    m_mb = _hs_re.search(r"(\d+(?:\.\d+)?)\s*\*\s*(?:1024\s*\*\*\s*2|1024\s*\*\s*1024|1\s*<<\s*20)", s)
    if m_mb:
        return round(float(m_mb.group(1)) / 1024.0, 3)
    m_num = _hs_re.match(r"^(\d+(?:\.\d+)?)$", s)
    if m_num:
        v = float(m_num.group(1))
        if v >= 1e8:  # raw bytes
            return round(v / float(1024 ** 3), 3)
        if 128 <= v <= 131072:  # MB
            return round(v / 1024.0, 3)
        if 0.25 <= v <= 64.0:  # GB
            return round(v, 3)
    return 0.0


def _hs_parse_hip_launches(txt, rel_path, max_hits=16):
    """Extract hipLaunchKernelGGL(...) and kernel<<<grid, block>>> launch expressions from C++/HIP host code."""
    hits = []
    # Pattern 1: hipLaunchKernelGGL(kernel, dim3(gx...), dim3(bx...), smem, stream, ...)
    for m in _hs_re.finditer(
        r"hipLaunchKernelGGL\s*\(\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,",
        txt,
    ):
        hits.append({
            "kernel": m.group(1).strip()[:96],
            "grid_expr": m.group(2).strip()[:96],
            "block_expr": m.group(3).strip()[:96],
            "file": rel_path,
        })
        if len(hits) >= max_hits:
            return hits
    # Pattern 2: KernelName<<<grid, block...>>>
    for m in _hs_re.finditer(
        r"([A-Za-z_][A-Za-z0-9_:<>]*)\s*<<<\s*([^,>\n]+?)\s*,\s*([^,>\n]+?)(?:,[^>\n]*)?>>>",
        txt,
    ):
        hits.append({
            "kernel": m.group(1).strip()[:96],
            "grid_expr": m.group(2).strip()[:96],
            "block_expr": m.group(3).strip()[:96],
            "file": rel_path,
        })
        if len(hits) >= max_hits:
            return hits
    # Pattern 3: MORI KernelRegistry::Launch(name, grid_x, block_x, smem, ...)
    for m in _hs_re.finditer(
        r"reg\.Launch\s*\(\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,",
        txt,
    ):
        hits.append({
            "kernel": m.group(1).strip()[:96],
            "grid_expr": m.group(2).strip()[:96],
            "block_expr": m.group(3).strip()[:96],
            "file": rel_path,
        })
        if len(hits) >= max_hits:
            return hits
    # Pattern 4: hipModuleLaunchKernel(func, gx, gy, gz, bx, by, bz, ...)
    for m in _hs_re.finditer(
        r"hipModuleLaunchKernel\s*\(\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,\s*[^,\n]+?\s*,\s*[^,\n]+?\s*,\s*([^,\n]+?)\s*,",
        txt,
    ):
        hits.append({
            "kernel": m.group(1).strip()[:96],
            "grid_expr": m.group(2).strip()[:96],
            "block_expr": m.group(3).strip()[:96],
            "file": rel_path,
        })
        if len(hits) >= max_hits:
            return hits
    return hits


def _hs_parse_mori_tuning_json(txt, rel_path, target_arch):
    """Parse a MORI tuning_configs/*.json file and normalize rule fields (warp_per_block -> warp_num_per_block)."""
    try:
        jobj = _hs_json.loads(txt)
    except Exception:
        return None, []
    if not isinstance(jobj, dict):
        return None, []
    phase = str(jobj.get("phase") or "").lower().strip()
    if phase not in ("dispatch", "combine"):
        return None, []
    raw_rules = jobj.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        return None, []
    gpu_arch = str(jobj.get("gpu_arch") or "").lower().strip()
    gpu_model = str(jobj.get("gpu_model") or "").lower().strip()
    kernel_type = str(jobj.get("kernel_type") or "").strip()
    ep_size = _hs_safe_int(jobj.get("ep_size"), 0)
    out = []
    for r in raw_rules:
        if not isinstance(r, dict):
            continue
        bnum = _hs_safe_int(r.get("block_num"), 0)
        wpb = _hs_safe_int(r.get("warp_num_per_block") or r.get("warp_per_block"), 0)
        if bnum <= 0 or wpb <= 0:
            continue
        out.append({
            "gpu_arch": gpu_arch or target_arch,
            "gpu_model": gpu_model,
            "kernel_type": kernel_type,
            "ep_size": ep_size,
            "phase": phase,
            "dtype": str(r.get("dtype") or "").lower().strip(),
            "num_tokens": _hs_safe_int(r.get("num_tokens") or r.get("tokens"), 0),
            "hidden_dim": _hs_safe_int(r.get("hidden_dim"), 0),
            "zero_copy": bool(r.get("zero_copy", False)),
            "quant_type": str(r.get("quant_type") or "").strip(),
            "block_num": bnum,
            "rdma_block_num": _hs_safe_int(r.get("rdma_block_num"), 0),
            "warp_num_per_block": wpb,
            "threads_per_block": wpb * 64,
            "bandwidth_gbps": float(r["bandwidth_gbps"]) if isinstance(r.get("bandwidth_gbps"), (int, float)) else 0.0,
            "latency_us": float(r["latency_us"]) if isinstance(r.get("latency_us"), (int, float)) else 0.0,
            "source_file": rel_path,
        })
    return phase, out


def _hs_parse_mori_v2_schedules(txt, rel_path):
    """Safely parse MORI v2 Python schedule tuples (max_tok, disp_b, disp_w, comb_b, comb_w) & defaults."""
    out = {"schedules": {}, "defaults": {}, "source_files": []}
    try:
        tree = _hs_ast.parse(txt)
    except Exception:
        return out
    found = False
    for node in tree.body:
        if isinstance(node, _hs_ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], _hs_ast.Name):
            name = node.targets[0].id
            if name.endswith("_SCHEDULE"):
                try:
                    val = _hs_ast.literal_eval(node.value)
                    if isinstance(val, (tuple, list)) and val and isinstance(val[0], (tuple, list)) and len(val[0]) >= 5:
                        rows = []
                        for row in val:
                            if len(row) >= 5:
                                rows.append({
                                    "max_tokens": int(row[0]) if isinstance(row[0], int) else None,
                                    "dispatch_block_num": int(row[1]),
                                    "dispatch_warp_num_per_block": int(row[2]),
                                    "combine_block_num": int(row[3]),
                                    "combine_warp_num_per_block": int(row[4]),
                                })
                        if rows:
                            out["schedules"][name] = rows
                            found = True
                except Exception:
                    pass
            elif name.endswith("_DEFAULT") and isinstance(node.value, _hs_ast.Call):
                d = {}
                for kw in node.value.keywords:
                    if kw.arg in ("dispatch_block_num", "combine_block_num", "warp_num_per_block", "combine_warp_num_per_block"):
                        try:
                            d[kw.arg] = int(_hs_ast.literal_eval(kw.value))
                        except Exception:
                            pass
                if d:
                    out["defaults"][name] = d
                    found = True
        elif isinstance(node, _hs_ast.FunctionDef) and node.name == "_hip_default":
            for sub in _hs_ast.walk(node):
                if isinstance(sub, _hs_ast.Return) and isinstance(sub.value, _hs_ast.Call):
                    d = {}
                    for kw in sub.value.keywords:
                        if kw.arg in ("dispatch_block_num", "combine_block_num", "warp_num_per_block", "combine_warp_num_per_block"):
                            try:
                                d[kw.arg] = int(_hs_ast.literal_eval(kw.value))
                            except Exception:
                                pass
                    if d:
                        out["defaults"]["_HIP_DEFAULT"] = d
                        found = True
    if found:
        out["source_files"].append(rel_path)
    return out


def _hs_parse_megamoe_stage_configs(txt, rel_path):
    """Safely extract FlyDSL MegaMoE TOKEN_BUCKETS and dispatch CU selection functions via AST/exec subset."""
    out = {"source": rel_path, "token_buckets": [], "dispatch_cu_by_bucket": {}}
    try:
        tree = _hs_ast.parse(txt)
        ns = {}
        wanted_funcs = {"_fixed_dispatch_cu", "_compact_dispatch_cu", "_large_dispatch_cu", "_scale_dispatch_cu"}
        for node in tree.body:
            if isinstance(node, _hs_ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], _hs_ast.Name):
                nm = node.targets[0].id
                if nm in ("TOKEN_BUCKETS", "P2P_FP8_MIN_MTPR", "FIXED_SLOT_MAX_MTPR", "MAX_MTPR_CLASS", "REFERENCE_EXPERTS_PER_RANK", "EXPERT_CONFIG_GRANULARITY"):
                    try:
                        ns[nm] = _hs_ast.literal_eval(node.value)
                    except Exception:
                        pass
            elif isinstance(node, _hs_ast.FunctionDef) and node.name in wanted_funcs:
                mod = _hs_ast.Module(body=[node], type_ignores=[])
                exec(compile(mod, rel_path, "exec"), {"__builtins__": {"min": min, "max": max, "int": int}}, ns)
        buckets = list(ns.get("TOKEN_BUCKETS") or [])
        if buckets:
            out["token_buckets"] = [int(b) for b in buckets if isinstance(b, int)]
            for fn_key, label in (
                ("_fixed_dispatch_cu", "fixed"),
                ("_compact_dispatch_cu", "compact"),
                ("_large_dispatch_cu", "large"),
            ):
                fn_obj = ns.get(fn_key)
                if callable(fn_obj):
                    rows = []
                    for b in out["token_buckets"]:
                        try:
                            rows.append({"tokens": b, "dispatch_cu": int(fn_obj(b))})
                        except Exception:
                            pass
                    if rows:
                        out["dispatch_cu_by_bucket"][label] = rows
    except Exception:
        pass
    return out


def _hs_extract_int_assignments(txt, key_patterns):
    """Return list of positive ints assigned to any matching variable/kwarg name."""
    vals = []
    for pat in key_patterns:
        for m in _hs_re.finditer(pat, txt):
            v = _hs_safe_int(m.group(1), 0)
            if v > 0:
                vals.append(v)
    return vals


def extract_host_launch_specs(search_roots, target_arch="gfx942", target_ep_size=8, target_hidden_dim=7168):
    """
    Scan inference-image host source trees (Python, C++/HIP, CSV, JSON) to extract real
    Compute and IO launch geometry and runtime parameters.
    """
    t_arch = str(target_arch or "gfx942").lower().strip()
    t_ep = max(1, _hs_safe_int(target_ep_size, 8))
    t_hidden = max(1, _hs_safe_int(target_hidden_dim, 7168))
    mori_ep = {
        "present": False,
        "block_num_default": 0,
        "block_num_dispatch": 0,
        "block_num_combine": 0,
        "warp_num_per_block": 0,
        "rdma_block_num": 0,
        "num_qp_per_pe": 0,
        "max_num_inp_token_per_rank": 0,
        "max_token_type_size": 0,
        "use_external_inp_buf": None,
        "quant_type": "",
        "shmem_heap_gb": 0.0,
        "kernel_types": [],
        "configs_by_mode": {},
        "tuning_tables": {"files": [], "dispatch": [], "combine": []},
        "v2_schedules": {"schedules": {}, "defaults": {}, "source_files": []},
        "hip_launches": [],
        "sources": [],
    }
    custom_ar = {
        "present": False,
        "max_blocks": 0,
        "threads_per_block": 0,
        "two_stage_threshold_bytes": 0,
        "quick_reduce_quant_modes": [],
        "hip_launches": [],
        "sources": [],
    }
    flydsl_mm = {
        "present": False,
        "gpu_arch": "",
        "arch_matched": False,
        "files": [],
        "dispatch": [],
        "combine": [],
        "stage_configs": {},
    }
    aiter_gemm = {
        "present": False,
        "total_rows": 0,
        "files": [],
        "rules": [],
    }
    aiter_fmoe = {
        "present": False,
        "total_rows": 0,
        "files": [],
        "default_2stage": None,
        "median_block_m": 0,
        "rules": [],
    }
    mla_attn = {
        "present": False,
        "num_kv_splits_default": 0,
        "max_kv_splits": 0,
        "page_size": 0,
        "threads_per_block": 0,
        "qo_tile": 0,
        "kv_tile": 0,
        "sources": [],
    }
    fused_moe_host = {
        "present": False,
        "default_block_m": 0,
        "block_m_candidates": [],
        "doweight_stage1": None,
        "use_nt": None,
        "ksplit_default": 0,
        "sources": [],
    }
    elem_host = {
        "rmsnorm_threads_per_block": 0,
        "rope_threads_per_block": 0,
        "topk_threads_per_block": 0,
        "quant_threads_per_block": 0,
        "sources": [],
    }

    seen_real = set()
    fmoe_2stage_votes = 0
    fmoe_1stage_votes = 0
    fmoe_bm_samples = []
    gemm_seen_keys = set()
    fmoe_seen_keys = set()
    mori_ktypes = set()
    mori_tune_seen = set()
    mori_tune_files_seen = set()
    mori_tune_raw = {"dispatch": [], "combine": []}
    qr_modes = set()
    fmoe_bm_cands = set()

    def _read_bounded(fp, max_bytes=2 * 1024 * 1024):
        try:
            if _hs_os.path.getsize(fp) > max_bytes:
                return ""
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception:
            return ""

    for root in (search_roots or []):
        if not root or not _hs_os.path.isdir(root):
            continue
        rp = _hs_os.path.realpath(root)
        if rp in seen_real:
            continue
        seen_real.add(rp)

        for dp, dnames, fnames in _hs_os.walk(rp):
            dnames[:] = [d for d in dnames if d not in _HS_SKIP_DIRS]
            dp_low = dp.lower()
            for fn in sorted(fnames):
                low = fn.lower()
                fp = _hs_os.path.join(dp, fn)
                if _hs_os.path.islink(fp):
                    continue
                rel = _hs_os.path.relpath(fp, rp).replace("\\", "/")

                # ----------------------------------------------------------
                # 1. IO: MORI-EP host Python & C++/HIP dispatch_combine
                # ----------------------------------------------------------
                is_mori_file = (
                    low.endswith((".py", ".hpp", ".h", ".cpp", ".hip", ".cu"))
                    and (
                        "moriep" in low
                        or "mori_ep" in low
                        or ("mori" in dp_low and ("dispatch_combine" in low or "dispatch_combine" in dp_low or "ep_" in low or "shmem" in low))
                    )
                )
                if is_mori_file:
                    txt = _read_bounded(fp)
                    if txt:
                        mori_ep["present"] = True
                        if len(mori_ep["sources"]) < 24 and rel not in mori_ep["sources"]:
                            mori_ep["sources"].append(rel)

                        for kt in _hs_re.findall(r"EpDispatchCombineKernelType\.([A-Za-z0-9_]+)", txt):
                            mori_ktypes.add(kt)

                        # Extract named EpDispatchCombineConfig(...) / mode-specific blocks
                        for m_cfg in _hs_re.finditer(r"EpDispatchCombineConfig\s*\(([^)]{1,1200})\)", txt, flags=_hs_re.DOTALL):
                            body = m_cfg.group(1)
                            bnum = _hs_extract_int_assignments(body, [r"\bblock_num\s*=\s*(\d+)", r"\bblockNum\s*=\s*(\d+)"])
                            wnum = _hs_extract_int_assignments(body, [r"\bwarp_num_per_block\s*=\s*(\d+)", r"\bwarpNumPerBlock\s*=\s*(\d+)"])
                            rnum = _hs_extract_int_assignments(body, [r"\brdma_block_num\s*=\s*(\d+)", r"\brdmaBlockNum\s*=\s*(\d+)"])
                            qnum = _hs_extract_int_assignments(body, [r"\bnum_qp_per_pe\s*=\s*(\d+)", r"\bnumQpPerPe\s*=\s*(\d+)"])
                            m_kt = _hs_re.search(r"EpDispatchCombineKernelType\.([A-Za-z0-9_]+)", body)
                            mode_key = m_kt.group(1).lower() if m_kt else "default"
                            # Detect decode/prefill/low_latency context lines before call
                            ctx_start = max(0, m_cfg.start() - 240)
                            ctx = txt[ctx_start:m_cfg.start()].lower()
                            if mode_key == "default":
                                if "low_latency" in ctx or "decode" in ctx:
                                    mode_key = "decode"
                                elif "prefill" in ctx or "normal" in ctx:
                                    mode_key = "prefill"
                            entry_cfg = mori_ep["configs_by_mode"].get(mode_key, {})
                            if bnum:
                                entry_cfg["block_num"] = bnum[0]
                            if wnum:
                                entry_cfg["warp_num_per_block"] = wnum[0]
                            if rnum:
                                entry_cfg["rdma_block_num"] = rnum[0]
                            if qnum:
                                entry_cfg["num_qp_per_pe"] = qnum[0]
                            entry_cfg["source"] = rel
                            if any(k in entry_cfg for k in ("block_num", "warp_num_per_block", "rdma_block_num")):
                                mori_ep["configs_by_mode"][mode_key] = entry_cfg

                        # Extract SGLang moriep.py EpMode.(INTRA_NODE|INTER_NODE|LOW_LATENCY): EpDispatchConfig(...)
                        for m_epd in _hs_re.finditer(
                            r"EpMode\.(INTRA_NODE|INTER_NODE|LOW_LATENCY)\s*:\s*EpDispatchConfig\s*\(([^)]{1,600})\)",
                            txt,
                            flags=_hs_re.DOTALL,
                        ):
                            mode_map = {
                                "INTRA_NODE": "intranode",
                                "INTER_NODE": "internode",
                                "LOW_LATENCY": "low_latency",
                            }
                            mk = mode_map.get(m_epd.group(1), m_epd.group(1).lower())
                            body = m_epd.group(2)
                            bnum = _hs_extract_int_assignments(body, [r"\bblock_num\s*=\s*(\d+)"])
                            wnum = _hs_extract_int_assignments(body, [r"\bwarp_num_per_block\s*=\s*(\d+)"])
                            rnum = _hs_extract_int_assignments(body, [r"\brdma_block_num\s*=\s*(\d+)"])
                            entry_cfg = mori_ep["configs_by_mode"].get(mk, {})
                            if bnum:
                                entry_cfg["block_num"] = bnum[0]
                            if wnum:
                                entry_cfg["warp_num_per_block"] = wnum[0]
                            if rnum:
                                entry_cfg["rdma_block_num"] = rnum[0]
                            entry_cfg["source"] = rel
                            if any(k in entry_cfg for k in ("block_num", "warp_num_per_block", "rdma_block_num")):
                                mori_ep["configs_by_mode"][mk] = entry_cfg

                        # Capture SGLang moriep.py FP4 override (small < 128 vs large >= 128)
                        m_fp4 = _hs_re.search(
                            r"num_max_dispatch_tokens_per_rank\s*<\s*128\s*:\s*\n\s*block_num\s*=\s*(\d+)\s*\n\s*warp_num_per_block\s*=\s*(\d+)\s*\n\s*else\s*:\s*\n\s*block_num\s*=\s*(\d+)\s*\n\s*warp_num_per_block\s*=\s*(\d+)",
                            txt,
                        )
                        if m_fp4:
                            mori_ep["configs_by_mode"]["fp4_small"] = {
                                "block_num": int(m_fp4.group(1)),
                                "warp_num_per_block": int(m_fp4.group(2)),
                                "source": rel,
                            }
                            mori_ep["configs_by_mode"]["fp4_large"] = {
                                "block_num": int(m_fp4.group(3)),
                                "warp_num_per_block": int(m_fp4.group(4)),
                                "source": rel,
                            }

                        # Parse MORI v2 Python tuning schedules
                        if low in ("tuning_configs.py", "hip_tuning_configs.py") and "dispatch_combine_v2" in dp_low:
                            v2s = _hs_parse_mori_v2_schedules(txt, rel)
                            if v2s["schedules"]:
                                mori_ep["v2_schedules"]["schedules"].update(v2s["schedules"])
                            if v2s["defaults"]:
                                mori_ep["v2_schedules"]["defaults"].update(v2s["defaults"])
                            for sf in v2s["source_files"]:
                                if sf not in mori_ep["v2_schedules"]["source_files"]:
                                    mori_ep["v2_schedules"]["source_files"].append(sf)

                        # General field extraction across Python & C++ headers
                        disp_b = _hs_extract_int_assignments(txt, [
                            r"\bdispatch_block_num\s*[:=]\s*(\d+)",
                            r"\bdispatchBlockNum\s*[:=]\s*(\d+)",
                        ])
                        comb_b = _hs_extract_int_assignments(txt, [
                            r"\bcombine_block_num\s*[:=]\s*(\d+)",
                            r"\bcombineBlockNum\s*[:=]\s*(\d+)",
                        ])
                        gen_b = _hs_extract_int_assignments(txt, [
                            r"\bblock_num\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bblockNum\s*=\s*(\d+)",
                            r"\bblock_num\s*,\s*(\d+)",
                        ])
                        if disp_b and not mori_ep["block_num_dispatch"]:
                            mori_ep["block_num_dispatch"] = disp_b[0]
                        if comb_b and not mori_ep["block_num_combine"]:
                            mori_ep["block_num_combine"] = comb_b[0]
                        if gen_b and not mori_ep["block_num_default"]:
                            # Prefer SGLang moriep.py override over generic C++ default
                            mori_ep["block_num_default"] = gen_b[0]
                        elif gen_b and "moriep" in low:
                            mori_ep["block_num_default"] = gen_b[0]

                        warps = _hs_extract_int_assignments(txt, [
                            r"\bwarp_num_per_block\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bwarpNumPerBlock\s*=\s*(\d+)",
                        ])
                        if warps and (not mori_ep["warp_num_per_block"] or "moriep" in low):
                            mori_ep["warp_num_per_block"] = warps[0]

                        rdma_b = _hs_extract_int_assignments(txt, [
                            r"\brdma_block_num\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\brdmaBlockNum\s*=\s*(\d+)",
                        ])
                        if rdma_b and not mori_ep["rdma_block_num"]:
                            mori_ep["rdma_block_num"] = rdma_b[0]

                        qps = _hs_extract_int_assignments(txt, [
                            r"\bnum_qp_per_pe\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bnumQpPerPe\s*=\s*(\d+)",
                        ])
                        if qps and not mori_ep["num_qp_per_pe"]:
                            mori_ep["num_qp_per_pe"] = qps[0]

                        max_tok = _hs_extract_int_assignments(txt, [
                            r"\bmax_num_inp_token_per_rank\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bmaxNumInpTokenPerRank\s*=\s*(\d+)",
                        ])
                        if max_tok and not mori_ep["max_num_inp_token_per_rank"]:
                            mori_ep["max_num_inp_token_per_rank"] = max_tok[0]

                        tok_sz = _hs_extract_int_assignments(txt, [
                            r"\bmax_token_type_size\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bmaxTokenTypeSize\s*=\s*(\d+)",
                        ])
                        if tok_sz and not mori_ep["max_token_type_size"]:
                            mori_ep["max_token_type_size"] = tok_sz[0]

                        m_ext = _hs_re.search(r"\buse_external_inp_buf\s*=\s*(True|False|true|false)", txt)
                        if m_ext and mori_ep["use_external_inp_buf"] is None:
                            mori_ep["use_external_inp_buf"] = m_ext.group(1).lower() == "true"

                        m_qt = _hs_re.search(r"\bquant_type\s*=\s*['\"]([A-Za-z0-9_]+)['\"]", txt)
                        if m_qt and not mori_ep["quant_type"]:
                            mori_ep["quant_type"] = m_qt.group(1)

                        # SHMEM heap size extraction (env var default or constant)
                        if mori_ep["shmem_heap_gb"] <= 0:
                            for _hp_pat in (
                                r"(?:getenv|environ\.get)\s*\(\s*['\"](?:SGLANG_MORI_SHMEM_HEAP_SIZE|MORI_SHMEM_HEAP_SIZE|SHMEM_HEAP_SIZE)['\"]\s*,\s*([^)\n]+)\)",
                                r"(?:SGLANG_MORI_SHMEM_HEAP_SIZE|MORI_SHMEM_HEAP_SIZE|SHMEM_HEAP_SIZE|shmem_heap_size|static_heap_size)\s*[:=]\s*([^\n,);]+)",
                            ):
                                for m_hp in _hs_re.finditer(_hp_pat, txt):
                                    gb = _hs_parse_bytes_expr(m_hp.group(1))
                                    if gb > 0:
                                        mori_ep["shmem_heap_gb"] = gb
                                        break
                                if mori_ep["shmem_heap_gb"] > 0:
                                    break

                        if low.endswith((".hpp", ".h", ".cpp", ".hip", ".cu")) and len(mori_ep["hip_launches"]) < 24:
                            mori_ep["hip_launches"].extend(
                                _hs_parse_hip_launches(txt, rel, max_hits=24 - len(mori_ep["hip_launches"]))
                            )

                # ----------------------------------------------------------
                # 1b. IO: MORI Tuning Config JSONs (mori/ops/tuning_configs/*.json)
                # ----------------------------------------------------------
                if low.endswith(".json") and ("tuning_configs" in dp_low or "tuning_config" in low) and "mori" in (dp_low + "/" + low):
                    txt = _read_bounded(fp)
                    if txt:
                        ph, rules = _hs_parse_mori_tuning_json(txt, rel, t_arch)
                        if ph and rules:
                            mori_ep["present"] = True
                            fp_real = _hs_os.path.realpath(fp)
                            if fp_real not in mori_tune_files_seen:
                                mori_tune_files_seen.add(fp_real)
                                mori_ep["tuning_tables"]["files"].append(rel)
                            for rr in rules:
                                rkey = (
                                    rr["gpu_arch"], rr["gpu_model"], rr["kernel_type"],
                                    rr["ep_size"], rr["dtype"], rr["num_tokens"],
                                    rr["hidden_dim"], rr["zero_copy"], rr["quant_type"],
                                )
                                if rkey not in mori_tune_seen:
                                    mori_tune_seen.add(rkey)
                                    mori_tune_raw[ph].append(rr)

                # ----------------------------------------------------------
                # 2. IO: AITER / SGLang Custom All-Reduce & QuickReduce
                # ----------------------------------------------------------
                is_ar_file = (
                    low.endswith((".py", ".cu", ".hip", ".cpp", ".h", ".hpp", ".cuh"))
                    and any(k in low for k in ("custom_all_reduce", "quick_all_reduce", "all_reduce"))
                    and any(k in (dp_low + "/" + low) for k in ("aiter", "sglang", "vllm", "communication", "distributed", "kernels"))
                )
                if is_ar_file:
                    txt = _read_bounded(fp)
                    if txt:
                        custom_ar["present"] = True
                        if len(custom_ar["sources"]) < 16 and rel not in custom_ar["sources"]:
                            custom_ar["sources"].append(rel)
                        blks = _hs_extract_int_assignments(txt, [
                            r"\bmax_blocks\s*=\s*(\d+)",
                            r"\bkMaxBlocks\s*=\s*(\d+)",
                            r"\bMAX_BLOCKS\s*=\s*(\d+)",
                            r"\bblocks\s*=\s*min\s*\([^,\n]+,\s*(\d+)\)",
                            r"\bblocks\s*=\s*(\d+)",
                            r"dim3\s+grid\s*\(\s*(\d+)\s*[,)]",
                        ])
                        if blks and not custom_ar["max_blocks"]:
                            custom_ar["max_blocks"] = blks[0]
                        thrs = _hs_extract_int_assignments(txt, [
                            r"\bthreads_per_block\s*=\s*(\d+)",
                            r"\bthreads\s*=\s*(\d+)",
                            r"\bkThreads\s*=\s*(\d+)",
                            r"\bBLOCK_SIZE\s*=\s*(\d+)",
                            r"dim3\s+block\s*\(\s*(\d+)\s*[,)]",
                        ])
                        for t in thrs:
                            if 64 <= t <= 1024 and t % 64 == 0:
                                if not custom_ar["threads_per_block"]:
                                    custom_ar["threads_per_block"] = t
                                break
                        for m_th in _hs_re.finditer(
                            r"(?:two_stage_threshold|one_stage_max_bytes|max_size_for_1stage|MAX_ALLREDUCE_SIZE|2stage_threshold)\s*=\s*([^\n;#]+)",
                            txt,
                        ):
                            expr = m_th.group(1).strip()
                            m_mul = _hs_re.match(r"^(\d+)\s*\*\s*(\d+)(?:\s*\*\s*(\d+))?", expr)
                            if m_mul:
                                v = int(m_mul.group(1)) * int(m_mul.group(2)) * (int(m_mul.group(3)) if m_mul.group(3) else 1)
                                if v >= 1024 and not custom_ar["two_stage_threshold_bytes"]:
                                    custom_ar["two_stage_threshold_bytes"] = v
                            else:
                                v = _hs_safe_int(expr, 0)
                                if v >= 1024 and not custom_ar["two_stage_threshold_bytes"]:
                                    custom_ar["two_stage_threshold_bytes"] = v
                        for qm in _hs_re.findall(r"\b(FP8|INT8|INT6|INT4|FP16|BF16)\b", txt):
                            if "quick" in low or "qr_" in txt.lower():
                                qr_modes.add(qm)
                        if low.endswith((".cu", ".hip", ".cpp", ".hpp", ".h", ".cuh")) and len(custom_ar["hip_launches"]) < 12:
                            custom_ar["hip_launches"].extend(
                                _hs_parse_hip_launches(txt, rel, max_hits=12 - len(custom_ar["hip_launches"]))
                            )

                # ----------------------------------------------------------
                # 3. IO: FlyDSL MegaMoE Tuning JSON & Stage1/Stage2 Configs
                # ----------------------------------------------------------
                if low.endswith(".json") and ("flydsl" in low or "mega_moe" in dp_low or "megamoe" in low):
                    txt = _read_bounded(fp)
                    if txt:
                        try:
                            jobj = _hs_json.loads(txt)
                        except Exception:
                            jobj = None
                        if isinstance(jobj, dict) and (isinstance(jobj.get("dispatch"), list) or isinstance(jobj.get("combine"), list)):
                            flydsl_mm["present"] = True
                            if rel not in flydsl_mm["files"]:
                                flydsl_mm["files"].append(rel)
                            file_arch = str(jobj.get("gpu_arch") or "").lower().strip()
                            prefer = (t_arch in low) or (file_arch == t_arch) or (not flydsl_mm["dispatch"] and not flydsl_mm["combine"])
                            if prefer:
                                flydsl_mm["gpu_arch"] = file_arch or ("gfx950" if "gfx950" in low else ("gfx942" if "gfx942" in low else ""))
                                flydsl_mm["arch_matched"] = (t_arch in low) or (file_arch == t_arch)
                                if isinstance(jobj.get("dispatch"), list):
                                    flydsl_mm["dispatch"] = jobj["dispatch"][:64]
                                if isinstance(jobj.get("combine"), list):
                                    flydsl_mm["combine"] = jobj["combine"][:64]
                if low == "mega_moe_config.py" and ("mega_moe" in dp_low or "flydsl" in dp_low):
                    txt = _read_bounded(fp)
                    if txt:
                        sc = _hs_parse_megamoe_stage_configs(txt, rel)
                        if sc.get("token_buckets"):
                            flydsl_mm["present"] = True
                            if rel not in flydsl_mm["files"]:
                                flydsl_mm["files"].append(rel)
                            flydsl_mm["stage_configs"] = sc

                # ----------------------------------------------------------
                # 4. Compute: AITER Tuned GEMM & FMoE CSV Tables
                # ----------------------------------------------------------
                if low.endswith(".csv") and (
                    any(k in low for k in ("tuned_gemm", "tuned_fmoe", "gemm_a8w8", "gemm_a4w4", "a8w8_blockscale"))
                    or ("aiter" in dp_low and ("gemm" in low or "fmoe" in low))
                ):
                    try:
                        if _hs_os.path.getsize(fp) <= 8 * 1024 * 1024:
                            with open(fp, "r", encoding="utf-8", errors="ignore", newline="") as cf:
                                reader = _hs_csv.DictReader(cf)
                                is_fmoe_csv = "fmoe" in low
                                if is_fmoe_csv:
                                    aiter_fmoe["present"] = True
                                    if rel not in aiter_fmoe["files"]:
                                        aiter_fmoe["files"].append(rel)
                                else:
                                    aiter_gemm["present"] = True
                                    if rel not in aiter_gemm["files"]:
                                        aiter_gemm["files"].append(rel)
                                for row in reader:
                                    if not isinstance(row, dict):
                                        continue
                                    if is_fmoe_csv:
                                        aiter_fmoe["total_rows"] += 1
                                        r1_raw = row.get("run_1stage")
                                        run_1stage = None
                                        if r1_raw is not None and str(r1_raw).strip() in ("0", "1"):
                                            run_1stage = int(str(r1_raw).strip())
                                            if run_1stage == 0:
                                                fmoe_2stage_votes += 1
                                            else:
                                                fmoe_1stage_votes += 1
                                        else:
                                            st = str(row.get("stage", row.get("is_2stage", row.get("kernelName", row.get("kernelName1", ""))))).lower()
                                            if "2stage" in st or st in ("2", "true"):
                                                fmoe_2stage_votes += 1
                                                run_1stage = 0
                                        bm = _hs_safe_int(row.get("block_m") or row.get("block_size_M") or row.get("BM"), 0)
                                        if bm > 0:
                                            fmoe_bm_samples.append(bm)
                                        if len(aiter_fmoe["rules"]) < 500:
                                            tok = _hs_safe_int(row.get("token") or row.get("M") or row.get("m"), 0)
                                            mdim = _hs_safe_int(row.get("model_dim") or row.get("H") or row.get("hidden_size"), 0)
                                            idim = _hs_safe_int(row.get("inter_dim") or row.get("N") or row.get("intermediate_size"), 0)
                                            exp = _hs_safe_int(row.get("expert") or row.get("E") or row.get("num_experts"), 0)
                                            topk = _hs_safe_int(row.get("topk") or row.get("top_k"), 0)
                                            kspl = _hs_safe_int(row.get("ksplit") or row.get("splitK") or row.get("split_k"), 0)
                                            cu_n = _hs_safe_int(row.get("cu_num"), 0)
                                            kname = str(row.get("kernelName1") or row.get("kernelName") or "").strip()[:120]
                                            fkey = (tok, mdim, idim, exp, topk)
                                            if (bm > 0 or kspl > 0 or kname) and fkey not in fmoe_seen_keys:
                                                fmoe_seen_keys.add(fkey)
                                                aiter_fmoe["rules"].append({
                                                    "token": tok,
                                                    "model_dim": mdim,
                                                    "inter_dim": idim,
                                                    "expert": exp,
                                                    "topk": topk,
                                                    "block_m": bm,
                                                    "ksplit": kspl,
                                                    "run_1stage": run_1stage,
                                                    "cu_num": cu_n,
                                                    "kernel_name": kname,
                                                    "file": fn,
                                                })
                                    else:
                                        aiter_gemm["total_rows"] += 1
                                        if len(aiter_gemm["rules"]) < 500:
                                            m_v = _hs_safe_int(row.get("M") or row.get("m"), 0)
                                            n_v = _hs_safe_int(row.get("N") or row.get("n"), 0)
                                            k_v = _hs_safe_int(row.get("K") or row.get("k"), 0)
                                            sk_v = _hs_safe_int(row.get("splitK") or row.get("split_k") or row.get("ksplit"), 0)
                                            bm_v = _hs_safe_int(row.get("block_m") or row.get("BM"), 0)
                                            cu_n = _hs_safe_int(row.get("cu_num"), 0)
                                            kname = str(row.get("kernelName") or row.get("kernel") or "").strip()[:120]
                                            dtype_s = str(row.get("dtype") or row.get("in_dtype") or "").strip()[:24]
                                            gkey = (m_v, n_v, k_v, dtype_s)
                                            interesting = (
                                                sk_v > 1
                                                or bm_v > 0
                                                or (n_v in _HS_COMMON_LLM_DIMS or k_v in _HS_COMMON_LLM_DIMS)
                                                or len(aiter_gemm["rules"]) < 120
                                            )
                                            if interesting and (m_v > 0 or n_v > 0) and gkey not in gemm_seen_keys:
                                                gemm_seen_keys.add(gkey)
                                                aiter_gemm["rules"].append({
                                                    "m": m_v,
                                                    "n": n_v,
                                                    "k": k_v,
                                                    "splitk": sk_v,
                                                    "block_m": bm_v,
                                                    "cu_num": cu_n,
                                                    "dtype": dtype_s,
                                                    "kernel_name": kname,
                                                    "file": fn,
                                                })
                    except Exception:
                        pass

                # ----------------------------------------------------------
                # 5. Compute: MLA / FlashAttention Host Launch Parameters
                # ----------------------------------------------------------
                is_mla_file = (
                    low.endswith((".py", ".cu", ".hip", ".cpp", ".hpp"))
                    and ("mla" in low or ("aiter_backend" in low and "attention" in dp_low))
                )
                if is_mla_file:
                    txt = _read_bounded(fp)
                    if txt:
                        mla_attn["present"] = True
                        if len(mla_attn["sources"]) < 16 and rel not in mla_attn["sources"]:
                            mla_attn["sources"].append(rel)
                        kvs = _hs_extract_int_assignments(txt, [
                            r"\bnum_kv_splits\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bkv_splits\s*=\s*(\d+)",
                        ])
                        if kvs and not mla_attn["num_kv_splits_default"]:
                            mla_attn["num_kv_splits_default"] = kvs[0]
                        mkvs = _hs_extract_int_assignments(txt, [
                            r"\bmax_kv_splits\s*=\s*(\d+)",
                            r"\bMAX_KV_SPLITS\s*=\s*(\d+)",
                            r"min\s*\([^,\n]*kv_splits[^,\n]*,\s*(\d+)\)",
                        ])
                        if mkvs and not mla_attn["max_kv_splits"]:
                            mla_attn["max_kv_splits"] = mkvs[0]
                        ps = _hs_extract_int_assignments(txt, [r"\bpage_size\s*(?::\s*int\s*)?=\s*(\d+)"])
                        if ps and not mla_attn["page_size"]:
                            mla_attn["page_size"] = ps[0]
                        thrs = _hs_extract_int_assignments(txt, [
                            r"\bthreads_per_block\s*=\s*(\d+)",
                            r"\bBLOCK_SIZE\s*=\s*(\d+)",
                            r"dim3\s+block\s*\(\s*(\d+)",
                        ])
                        for t in thrs:
                            if 64 <= t <= 1024 and t % 64 == 0 and not mla_attn["threads_per_block"]:
                                mla_attn["threads_per_block"] = t
                                break
                        qo = _hs_extract_int_assignments(txt, [r"\b(?:qo_tile|BLOCK_M|sub_q)\s*=\s*(\d+)"])
                        if qo and not mla_attn["qo_tile"]:
                            mla_attn["qo_tile"] = qo[0]
                        kv = _hs_extract_int_assignments(txt, [r"\b(?:kv_tile|BLOCK_N)\s*=\s*(\d+)"])
                        if kv and not mla_attn["kv_tile"]:
                            mla_attn["kv_tile"] = kv[0]

                # ----------------------------------------------------------
                # 6. Compute: FusedMoE Host Launch Parameters
                # ----------------------------------------------------------
                is_fmoe_host = (
                    low.endswith(".py")
                    and ("fused_moe" in low or "fmoe" in low)
                    and any(k in (dp_low + "/" + low) for k in ("aiter", "sglang", "vllm", "moe"))
                )
                if is_fmoe_host:
                    txt = _read_bounded(fp)
                    if txt:
                        fused_moe_host["present"] = True
                        if len(fused_moe_host["sources"]) < 16 and rel not in fused_moe_host["sources"]:
                            fused_moe_host["sources"].append(rel)
                        bms = _hs_extract_int_assignments(txt, [
                            r"\bblock_size_M\s*(?::\s*int\s*)?=\s*(\d+)",
                            r"\bblock_m\s*(?::\s*int\s*)?=\s*(\d+)",
                        ])
                        for b in bms:
                            if b in (16, 32, 64, 128, 256):
                                fmoe_bm_cands.add(b)
                                if not fused_moe_host["default_block_m"]:
                                    fused_moe_host["default_block_m"] = b
                        m_dw = _hs_re.search(r"\bdoweight_stage1\s*(?::\s*bool\s*)?=\s*(True|False)", txt)
                        if m_dw and fused_moe_host["doweight_stage1"] is None:
                            fused_moe_host["doweight_stage1"] = m_dw.group(1) == "True"
                        m_nt = _hs_re.search(r"\buse_nt\s*(?::\s*bool\s*)?=\s*(True|False)", txt)
                        if m_nt and fused_moe_host["use_nt"] is None:
                            fused_moe_host["use_nt"] = m_nt.group(1) == "True"
                        ks = _hs_extract_int_assignments(txt, [r"\bksplit\s*(?::\s*int\s*)?=\s*(\d+)"])
                        if ks and not fused_moe_host["ksplit_default"]:
                            fused_moe_host["ksplit_default"] = ks[0]

                # ----------------------------------------------------------
                # 7. Compute: Elementwise / RMSNorm / RoPE / TopK / Quant Host
                # ----------------------------------------------------------
                is_elem_file = (
                    low.endswith((".py", ".cu", ".hip", ".cpp"))
                    and any(k in low for k in ("rmsnorm", "rms_norm", "rotary", "rope", "topk", "quant"))
                    and any(k in (dp_low + "/" + low) for k in ("aiter", "sglang", "vllm", "kernels", "ops"))
                )
                if is_elem_file:
                    txt = _read_bounded(fp)
                    if txt:
                        thrs = _hs_extract_int_assignments(txt, [
                            r"\bthreads_per_block\s*=\s*(\d+)",
                            r"\bBLOCK_SIZE\s*=\s*(\d+)",
                            r"\bnum_threads\s*=\s*(\d+)",
                            r"dim3\s+block\s*\(\s*(\d+)",
                        ])
                        valid_t = [t for t in thrs if 64 <= t <= 1024 and t % 64 == 0]
                        if valid_t:
                            t0 = valid_t[0]
                            if ("rmsnorm" in low or "rms_norm" in low) and not elem_host["rmsnorm_threads_per_block"]:
                                elem_host["rmsnorm_threads_per_block"] = t0
                                elem_host["sources"].append(rel)
                            elif ("rope" in low or "rotary" in low) and not elem_host["rope_threads_per_block"]:
                                elem_host["rope_threads_per_block"] = t0
                                elem_host["sources"].append(rel)
                            elif "topk" in low and not elem_host["topk_threads_per_block"]:
                                elem_host["topk_threads_per_block"] = t0
                                elem_host["sources"].append(rel)
                            elif "quant" in low and not elem_host["quant_threads_per_block"]:
                                elem_host["quant_threads_per_block"] = t0
                                elem_host["sources"].append(rel)

    # Finalize derived summaries
    # Prefer consistent (block_num, warp_num_per_block) pair from intranode mode when parsed
    _intra_cfg = mori_ep["configs_by_mode"].get("intranode")
    if isinstance(_intra_cfg, dict) and int(_intra_cfg.get("block_num") or 0) > 0:
        mori_ep["block_num_default"] = int(_intra_cfg["block_num"])
        if int(_intra_cfg.get("warp_num_per_block") or 0) > 0:
            mori_ep["warp_num_per_block"] = int(_intra_cfg["warp_num_per_block"])
    if not mori_ep["block_num_dispatch"]:
        mori_ep["block_num_dispatch"] = mori_ep["block_num_default"]
    if not mori_ep["block_num_combine"]:
        mori_ep["block_num_combine"] = mori_ep["block_num_default"]
    for _ph in ("dispatch", "combine"):
        _rows = mori_tune_raw[_ph]
        if _rows:
            # Prefer exact target_arch, target EP size, target hidden_dim, IntraNode/IntraNodeLL
            _rows.sort(key=lambda r: (
                0 if r["gpu_arch"] == t_arch else 1,
                0 if r["ep_size"] == t_ep else 1,
                0 if r["hidden_dim"] == t_hidden else 1,
                0 if r["kernel_type"] in ("IntraNode", "IntraNodeLL") else 1,
                r["num_tokens"],
            ))
            mori_ep["tuning_tables"][_ph] = _rows[:256]
    mori_ep["kernel_types"] = sorted(mori_ktypes)
    custom_ar["quick_reduce_quant_modes"] = sorted(qr_modes)
    fused_moe_host["block_m_candidates"] = sorted(fmoe_bm_cands)
    if fmoe_bm_samples:
        fmoe_bm_samples.sort()
        aiter_fmoe["median_block_m"] = fmoe_bm_samples[len(fmoe_bm_samples) // 2]
    if fmoe_1stage_votes > 0 or fmoe_2stage_votes > 0:
        aiter_fmoe["default_2stage"] = (fmoe_2stage_votes >= fmoe_1stage_votes)

    return {
        "schema": "hsim.host_launch_specs.v1",
        "target_arch": t_arch,
        "io": {
            "mori_ep": mori_ep,
            "custom_all_reduce": custom_ar,
            "flydsl_megamoe": flydsl_mm,
        },
        "compute": {
            "aiter_gemm": aiter_gemm,
            "aiter_fmoe": aiter_fmoe,
            "mla_attention": mla_attn,
            "fused_moe_host": fused_moe_host,
            "elementwise_host": elem_host,
        },
    }
'''

_HOST_SPEC_NS: Dict[str, Any] = {}
exec(compile(_HOST_SPEC_HELPER_PY, "<hsim_host_spec_helper>", "exec"), _HOST_SPEC_NS)


def extract_host_launch_specs(
    search_roots: List[str],
    target_arch: str = "gfx942",
    target_ep_size: int = 8,
    target_hidden_dim: int = 7168,
) -> Dict[str, Any]:
    return _HOST_SPEC_NS["extract_host_launch_specs"](
        search_roots,
        target_arch=target_arch,
        target_ep_size=target_ep_size,
        target_hidden_dim=target_hidden_dim,
    )


# Shared stdlib-only binding helper: executed by the host AND injected verbatim
# into the container probe so `image-ingest --image` and `--rootfs` emit identical
# structured three-layer parallel binding evidence.
_PARALLEL_BINDING_HELPER_PY = r'''
from typing import Any, Dict, List, Optional

_PARALLEL_DIM_SPEC: Dict[str, Dict[str, Any]] = {
    "tp": {
        "server_args": ("tp_size", "moe_dense_tp_size", "disable_custom_all_reduce",
                        "enable_aiter_allreduce_fusion", "enable_flashinfer_allreduce_fusion",
                        "enable_tp_lm_head_all_to_all", "enable_attn_tp_input_scattered",
                        "disable_attn_tp_gather", "enable_layernorm_sp"),
        "primitives": ("all_reduce", "allreduce", "all_gather", "allgather",
                       "reduce_scatter", "reducescatter"),
        "component_match": ("all-reduce", "rccl", "mori"),
        "co_match": ("allreduce", "all_reduce", "qr_reduce", "rccl"),
    },
    "ep": {
        "server_args": ("ep_size", "moe_a2a_backend", "deepep_mode", "deepep_v2_mode",
                        "ep_dispatch_algorithm", "enable_eplb", "ep_num_redundant_experts",
                        "moe_dp_size", "moe_runner_backend", "elastic_ep_backend",
                        "w4a4_mxfp4_megamoe", "enable_fused_moe_sum_all_reduce"),
        "primitives": ("moe_dispatch", "moe_combine", "all_to_all", "alltoall"),
        "component_match": ("mori-ep", "megamoe", "deepep", "rocshmem"),
        "co_match": ("flydsl_ep", "mori_ep", "dispatch", "combine"),
    },
    "dp": {
        "server_args": ("dp_size", "enable_dp_attention", "enable_dp_lm_head",
                        "enable_dp_attention_local_control_broadcast", "dwdp_size",
                        "mm_enable_dp_encoder"),
        "primitives": (),
        "component_match": (),
        "co_match": (),
    },
    "pp": {
        "server_args": ("pp_size", "pp_async_batch_depth", "pp_max_micro_batch_size"),
        "primitives": ("p2p", "send", "recv"),
        "component_match": ("rccl",),
        "co_match": (),
    },
    "cp_sp": {
        "server_args": ("attn_cp_size", "dcp_size", "enable_prefill_cp", "cp_strategy",
                        "dcp_comm_backend", "enable_cp_decode_attn_tp",
                        "enable_layernorm_sp", "enable_dsa_cache_layer_split"),
        "primitives": ("all_gather", "allgather", "reduce_scatter", "reducescatter", "broadcast"),
        "component_match": ("rccl",),
        "co_match": (),
    },
}

_COLLECTIVE_PRIMITIVE_KEYS = (
    "all_reduce", "all_gather", "reduce_scatter", "all_to_all",
    "broadcast", "p2p", "moe_dispatch", "moe_combine",
)


def derive_parallel_binding(
    comm_inventory: Dict[str, Any],
    host_launch_specs: Dict[str, Any],
    kernel_entries: List[Dict[str, Any]],
    server_args_defaults: Dict[str, Any],
    gfx_arch: str,
    model_spec: Optional[Dict[str, Any]] = None,
    registry_ops: Optional[List[Dict[str, Any]]] = None,
    parallel_dims: Optional[List[str]] = None,
    ingest_diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Derive three-layer runtime-binding facts from one extracted image.

    Layers:
      requested       : effective L4 workload + L3 bundle + manual CLI inputs (with provenance)
      activated       : .co binaries / JIT outputs / tuning rows actually packed this run
      image_supported : static capabilities found in the image (all parallel dims & primitives)

    Pure function over extraction outputs, called identically by both catalog writers.
    """
    comps = (comm_inventory or {}).get("components") or []
    api_hits = sorted({str(h).lower() for c in comps for h in (c.get("api_hits") or [])})
    sa = server_args_defaults or {}
    ops = registry_ops or []
    registry_names = [str(o.get("name") or "") for o in ops if isinstance(o, dict)]

    # 1. Every real communication .co binary, tagged by parallel dimension / backend.
    co_variants: List[Dict[str, Any]] = []
    for e in (kernel_entries or []):
        fn = str(e.get("filename") or "")
        low = fn.lower()
        src_tag = str(e.get("source") or "").lower()
        role = str(e.get("role") or "").lower()
        # Only real packed/compiled .co binaries are runtime-binding candidates;
        # .so host symbols indexed under comm roles are not GPU kernels.
        if not fn.endswith(".co") or not e.get("has_binary"):
            continue
        extra = e.get("extra") or {}
        variant = extra.get("flydsl_variant") or extra.get("mori_phase") or None
        dims = [d for d, spec in _PARALLEL_DIM_SPEC.items()
                if any(w in low for w in spec["co_match"])]
        if not dims and not variant:
            continue
        if "flydsl" in src_tag or "flydsl_ep" in low:
            backend = "flydsl"
        elif "mori" in src_tag or "mori_ep" in low:
            backend = "mori"
        elif "rccl" in src_tag or "rccl" in low:
            backend = "rccl"
        elif "quick" in low or "quickreduce" in low:
            backend = "aiter_quick_ar"
        elif "allreduce" in low or "all_reduce" in low or "comm_allreduce" in role or "allreduce_rmsnorm" in role:
            backend = "aiter_custom_ar"
        else:
            backend = "unknown"
        co_variants.append({
            "filename": fn,
            "role": e.get("role"),
            "parallel_dims": sorted(dims),
            "backend": backend,
            "variant": variant,
            "precision": e.get("precision"),
            "arch": e.get("arch"),
            "arch_matched": (str(e.get("arch") or "") == gfx_arch),
            "geometry_source": "co_compile_attr",
            "waves_per_block": int(e.get("waves_per_block") or 0),
            "reqd_workgroup_size": list(e.get("reqd_workgroup_size") or []),
            "kernarg_segment_size": int(e.get("kernarg_segment_size") or 0),
            "has_dwarf": bool(e.get("has_dwarf")),
            "origin_path": e.get("origin_path") or extra.get("origin_source") or "",
        })
    co_variants.sort(key=lambda x: (x["filename"]))

    # 2. Collective primitive evidence from registry AST scan + comm_inventory api_hits.
    primitives: Dict[str, Any] = {}
    for key in _COLLECTIVE_PRIMITIVE_KEYS:
        aliases = (key, key.replace("_", ""))
        hits = [n for n in registry_names if any(a in n.lower() for a in aliases)]
        api = [h for h in api_hits if any(a in h for a in aliases)]
        comp_names = [c.get("component") for c in comps
                      if any(a in h for h in (c.get("api_hits") or []) for a in aliases)]
        primitives[key] = {
            "registry_op_count": len(hits),
            "registry_op_names": hits[:24],
            "comm_api_hits": api,
            "comm_components": comp_names,
            "present": bool(hits or api or comp_names),
        }
    # Strict: only an explicit alltoall collective API counts; MoE dispatch/combine
    # over LSA store+atomic is tracked separately (it is NOT an alltoall launch).
    alltoall_present = any("alltoall" in h or "all_to_all" in h for h in api_hits)

    # 3. Parallel-dimension evidence: what this image supports (independent of CLI).
    dims_out: Dict[str, Any] = {}
    active_dims = list(parallel_dims) if parallel_dims else list(_PARALLEL_DIM_SPEC.keys())
    for dim in active_dims:
        spec = _PARALLEL_DIM_SPEC.get(dim)
        if not spec:
            continue
        sa_keys = [k for k in spec["server_args"] if k in sa]
        prim_hits = {}
        alias_map = {"allreduce": "all_reduce", "allgather": "all_gather",
                     "reducescatter": "reduce_scatter", "alltoall": "all_to_all"}
        for pk in spec["primitives"]:
            base = alias_map.get(pk, pk)
            if base in primitives and primitives[base]["present"]:
                prim_hits[base] = primitives[base]["registry_op_count"]
        comp_names = [c.get("component") for c in comps
                      if any(w in str(c.get("component") or "").lower() for w in spec["component_match"])]
        dim_cos = [v["filename"] for v in co_variants if dim in v["parallel_dims"]]
        dims_out[dim] = {
            "server_args_keys": {k: sa[k] for k in sa_keys},
            "server_args_key_count": len(sa_keys),
            "collective_primitives": prim_hits,
            "comm_components": comp_names,
            "co_variants": dim_cos,
            "supported_in_image": bool(sa_keys or prim_hits or comp_names or dim_cos),
        }

    io = (host_launch_specs or {}).get("io") or {}
    fd = io.get("flydsl_megamoe") or {}
    mr = io.get("mori_ep") or {}
    car = io.get("custom_all_reduce") or {}
    ms = model_spec or {}
    invoked = {k: ms.get(k) for k in (
        "parallel", "parallel_source", "tp_size", "dp_size", "ep_size", "moe_tp_size",
        "pp_size", "world_size", "enable_dp_attention", "uses_ep", "uses_tp_allreduce",
        "experts_per_rank", "resolved_arch",
    ) if k in ms}
    sa_probe = {
        k: sa.get(k) for k in (
            "tp_size", "dp_size", "ep_size", "pp_size", "dcp_size", "attn_cp_size",
            "moe_dp_size", "dwdp_size", "enable_dp_attention", "enable_prefill_cp",
            "moe_a2a_backend", "moe_runner_backend", "disable_custom_all_reduce",
            "enable_aiter_allreduce_fusion", "enable_flashinfer_allreduce_fusion",
            "tbo_token_distribution_threshold",
        )
    }
    geometry_precedence = [
        "co_compile_attr (arch_matched .co)",
        "arch_matched_tuning",
        "extrapolated_arch_tuning",
        "model_default",
    ]
    tuning_arch_match = {
        "flydsl": {
            "present": bool(fd.get("present")),
            "gpu_arch": fd.get("gpu_arch"),
            "arch_matched": bool(fd.get("arch_matched")),
            "dispatch_rows": len(fd.get("dispatch") or []),
            "combine_rows": len(fd.get("combine") or []),
        },
        "mori": {
            "present": bool(mr.get("present")),
            "tuning_dispatch_rows": len(((mr.get("tuning_tables") or {}).get("dispatch") or [])),
            "tuning_combine_rows": len(((mr.get("tuning_tables") or {}).get("combine") or [])),
        },
        "custom_all_reduce": {
            "present": bool(car.get("present")),
            "max_blocks": car.get("max_blocks"),
            "threads_per_block": car.get("threads_per_block"),
            "two_stage_threshold_bytes": car.get("two_stage_threshold_bytes"),
        },
    }

    # Layer 1 — requested: effective L4 workload / L3 bundle / manual CLI inputs.
    prec = ms.get("input_precedence") or {}
    l4 = ms.get("l4_workload") or {}
    diag = ingest_diagnostics or {}
    invoked_dims: List[str] = []
    if int(ms.get("tp_size") or 1) > 1 or int(ms.get("moe_tp_size") or 1) > 1:
        invoked_dims.append("tp")
    if int(ms.get("ep_size") or 1) > 1:
        invoked_dims.append("ep")
    if int(ms.get("dp_size") or 1) > 1:
        invoked_dims.append("dp")
    if int(ms.get("pp_size") or 1) > 1:
        invoked_dims.append("pp")
    requested = {
        "source_precedence": ["manual_cli", "l4_workload", "l3_bundle", "extractor_default"],
        "field_sources": dict(prec.get("field_sources") or {}),
        "manual_overrides": list(prec.get("manual_overrides") or []),
        "topology": invoked,
        "active_parallel_dims": invoked_dims,
        "l4_workload": dict(l4),
        "l4_workload_field_sources": dict(ms.get("l4_workload_field_sources") or {}),
        "l4_workload_source": str(ms.get("l4_workload_source") or "l4_none"),
        "required_co_roles": sorted(set(
            [str(r) for r in (ms.get("bundle_required_roles") or []) if r]
            + [str(r) for r in (ms.get("required_glue_roles") or []) if r]
        )),
        "tuning_context": {
            "target_ep_size": int(ms.get("ep_size") or 1),
            "target_hidden_dim": int(ms.get("hidden_dim") or 0),
            "target_batch_tokens": l4.get("batch_tokens"),
            "target_concurrencies": l4.get("concurrencies"),
            "gfx_arch": gfx_arch,
        },
    }

    # Layer 2 — activated: .co binaries / JIT outputs / tuning rows from THIS extraction.
    activated_by_dim: Dict[str, Any] = {}
    for dim in invoked_dims:
        dim_variants = [v for v in co_variants if dim in v["parallel_dims"]]
        activated_by_dim[dim] = {
            "co_count": len(dim_variants),
            "co_filenames": [v["filename"] for v in dim_variants],
            "backends": sorted({v["backend"] for v in dim_variants if v["backend"] != "unknown"}),
            "arch_matched_count": sum(1 for v in dim_variants if v["arch_matched"]),
        }
    jit_ok: List[Dict[str, Any]] = []
    for attempt_key in ("hipcc_attempts", "flydsl_jit_attempts", "triton_aot_attempts"):
        for a in (diag.get(attempt_key) or []):
            if isinstance(a, dict) and (a.get("ok") or a.get("success")):
                jit_ok.append({
                    "stage": attempt_key,
                    **{k: a.get(k) for k in ("file", "component", "kernels", "has_dwarf", "role", "arch") if k in a},
                })
    compute = (host_launch_specs or {}).get("compute") or {}
    activated = {
        "gfx_arch": gfx_arch,
        "packed_co_variant_count": len(co_variants),
        "co_binding_variants": co_variants,
        "activated_by_dim": activated_by_dim,
        "tuning_rows": {
            "flydsl_dispatch_rows": len(fd.get("dispatch") or []),
            "flydsl_combine_rows": len(fd.get("combine") or []),
            "mori_dispatch_rows": len(((mr.get("tuning_tables") or {}).get("dispatch") or [])),
            "mori_combine_rows": len(((mr.get("tuning_tables") or {}).get("combine") or [])),
            "aiter_gemm_rules": len((compute.get("aiter_gemm") or {}).get("rules") or []),
            "aiter_fmoe_rules": len((compute.get("aiter_fmoe") or {}).get("rules") or []),
        },
        "tuning_arch_match": tuning_arch_match,
        "jit_compiled_co": jit_ok,
        "bundle_role_coverage": diag.get("bundle_role_coverage"),
    }

    # Layer 3 — image_supported: static capability inventory of this image only.
    image_supported = {
        "parallel_dimensions_supported": dims_out,
        "collective_primitives": primitives,
        "comm_api_hits": api_hits,
        "api_hits_source": "comm_inventory.components[].api_hits",
        "alltoall_primitive_present": alltoall_present,
        "server_args_default_probe": sa_probe,
        "server_args_default_probe_provenance": (
            "server_args_default (image probe; NOT runtime launch command)"
        ),
        "geometry_precedence": geometry_precedence,
    }

    _par_src = str(prec.get("parallel_source") or ms.get("parallel_source") or "model_default")
    _manual = list(prec.get("manual_overrides") or [])
    invoked_source_desc = _par_src + (f" (manual overrides: {','.join(_manual)})" if _manual else "")
    return {
        "schema": "hsim.parallel_binding.v2",
        "gfx_arch": gfx_arch,
        "requested": requested,
        "activated": activated,
        "image_supported": image_supported,
        # Backward-compatible flat aliases (v1 consumers)
        "invoked_topology": invoked,
        "invoked_topology_source": invoked_source_desc,
        "server_args_default_probe": sa_probe,
        "server_args_default_probe_provenance": image_supported["server_args_default_probe_provenance"],
        "parallel_dimensions_supported": dims_out,
        "collective_primitives": primitives,
        "comm_api_hits": api_hits,
        "api_hits_source": "comm_inventory.components[].api_hits",
        "alltoall_primitive_present": alltoall_present,
        "tuning_arch_match": tuning_arch_match,
        "co_binding_variants": co_variants,
        "geometry_precedence": geometry_precedence,
    }
'''


_PARALLEL_BINDING_NS: Dict[str, Any] = {}
exec(compile(_PARALLEL_BINDING_HELPER_PY, "<hsim_parallel_binding_helper>", "exec"), _PARALLEL_BINDING_NS)
_PARALLEL_DIM_SPEC = _PARALLEL_BINDING_NS["_PARALLEL_DIM_SPEC"]
_COLLECTIVE_PRIMITIVE_KEYS = _PARALLEL_BINDING_NS["_COLLECTIVE_PRIMITIVE_KEYS"]


def derive_parallel_binding(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _PARALLEL_BINDING_NS["derive_parallel_binding"](*args, **kwargs)


# ---------------------------------------------------------------------------
# Embedded zero-dependency image_catalog v2 P0 extractor (stdlib only)
# Extracts memory_topology, comm_micro_mechanisms, and extraction_disclosures
# using static AST/regex scans with zero GPU dependency and zero eval().
# ---------------------------------------------------------------------------
_CATALOG_V2_HELPER_PY = r'''
import ast as _v2_ast
from collections import deque as _v2_deque
import math as _v2_math
import os as _v2_os
import re as _v2_re
import tarfile as _v2_tarfile

_V2_SCAN_EXTS = (".py", ".h", ".hpp", ".cuh", ".hip", ".cu", ".cc", ".cpp")
_V2_SKIP_DIRS = ("__pycache__", ".git", "node_modules", "tests", "test", "docs", "benchmarks")
_V2_MAX_SCAN_FILES = 600
_V2_MAX_FILE_BYTES = 512 * 1024

_V2_ENV_PREFIXES = ("NCCL_", "RCCL_", "MORI_", "MSCCLPP_", "AITER_", "SGLANG_", "VLLM_")
_V2_ENV_EXACT = ("HSA_ENABLE_SDMA",)
_V2_ENV_DENY_TOKENS = (
    "TOKEN", "KEY", "SECRET", "PASS", "AUTH", "CRED", "COOKIE",
    "PROXY", "URL", "HOME", "PATH", "CACHE_DIR", "TMP", "USER", "HOST",
)


def _v2_rel_source(fp, root):
    try:
        rel = _v2_os.path.relpath(fp, root).replace(_v2_os.sep, "/")
    except Exception:
        rel = _v2_os.path.basename(fp)
    parts = [p for p in rel.split("/") if p and p != "." and p != ".."]
    if len(parts) > 4:
        parts = parts[-4:]
    return "/".join(parts) or _v2_os.path.basename(fp)


def _v2_iter_source_files(search_roots, max_files=_V2_MAX_SCAN_FILES):
    seen = set()
    count = 0
    for root in (search_roots or []):
        if not root or not _v2_os.path.isdir(root):
            continue
        root_real = _v2_os.path.realpath(root)
        for dp, dns, fns in _v2_os.walk(root_real):
            dns[:] = sorted(d for d in dns if d not in _V2_SKIP_DIRS and not d.startswith("."))
            for fn in sorted(fns):
                low = fn.lower()
                if not low.endswith(_V2_SCAN_EXTS):
                    continue
                fp = _v2_os.path.join(dp, fn)
                if fp in seen:
                    continue
                seen.add(fp)
                try:
                    sz = _v2_os.path.getsize(fp)
                except OSError:
                    continue
                if sz <= 0 or sz > _V2_MAX_FILE_BYTES:
                    continue
                yield fp, root_real
                count += 1
                if count >= max_files:
                    return


def _v2_safe_int_literal(expr_str):
    """Safely evaluate simple integer/multiply/shift AST expressions (no eval())."""
    s = str(expr_str or "").strip()
    if not s:
        return None
    s = _v2_re.sub(r"[uUlL]+$", "", s)
    try:
        node = _v2_ast.parse(s, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n):
        if isinstance(n, _v2_ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return int(n.value)
        if isinstance(n, _v2_ast.UnaryOp) and isinstance(n.op, _v2_ast.UAdd):
            v = _eval(n.operand)
            return v
        if isinstance(n, _v2_ast.BinOp):
            lv = _eval(n.left)
            rv = _eval(n.right)
            if lv is None or rv is None:
                return None
            if isinstance(n.op, _v2_ast.Mult):
                return lv * rv
            if isinstance(n.op, _v2_ast.LShift) and 0 <= rv <= 40:
                return lv << rv
            if isinstance(n.op, _v2_ast.Add):
                return lv + rv
        return None

    val = _eval(node)
    if val is not None and val > 0:
        return int(val)
    return None


def _v2_is_safe_env_value(val):
    if val is None:
        return False
    s = str(val).strip()
    if not s or len(s) > 128:
        return False
    if s.startswith(("/", "~", "file://")):
        return False
    if any(tok in s for tok in ("/home/", "/root/", "/Users/", "/tmp/", ":\\")):
        return False
    return True


def _v2_filter_env_snapshot(env_dict):
    out = {}
    if not isinstance(env_dict, dict):
        return out
    for k in sorted(env_dict.keys()):
        ks = str(k).strip()
        if not ks:
            continue
        ku = ks.upper()
        if ku not in _V2_ENV_EXACT and not any(ku.startswith(p) for p in _V2_ENV_PREFIXES):
            continue
        if any(tok in ku for tok in _V2_ENV_DENY_TOKENS):
            continue
        v = env_dict.get(k)
        if _v2_is_safe_env_value(v):
            out[ks] = str(v).strip()
    return out


def _v2_scan_text_signals(search_roots):
    signals = {
        "kv_source": "",
        "kv_page_size": 0,
        "mori_source": "",
        "mori_shmem_gb": 0.0,
        "rdma_source": "",
        "host_source": "",
        "sdma_source": "",
        "sdma_enabled_default": None,
        "sdma_min_bytes": 0,
        "sdma_engines_per_gpu": 0,
        "sdma_queue_depth": 0,
        "sdma_uses_bcst": False,
        "sdma_uses_atomic": False,
        "ar_two_stage_threshold": 0,
        "ar_quick_reduce_threshold": 0,
        "ar_quick_reduce_modes": [],
        "ar_fused_rmsnorm": None,
        "ar_max_blocks": 0,
        "ar_threads_per_block": 0,
        "rccl_mscclpp_present": False,
        "ll_max_bytes": 0,
        "ll128_max_bytes": 0,
    }
    qr_modes = set()

    for fp, root_real in _v2_iter_source_files(search_roots):
        fn_low = _v2_os.path.basename(fp).lower()
        rel_src = _v2_rel_source(fp, root_real)
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError:
            continue
        if not text:
            continue
        low = text.lower()

        # Memory regions
        if not signals["kv_source"] and ("memory_pool" in fn_low or "kv_cache" in low or "paged_kv" in low):
            if any(k in low for k in ("kv_pool", "token_to_kv_pool", "kv_cache", "block_size", "page_size")):
                signals["kv_source"] = rel_src
        if not signals["kv_page_size"] and ("memory_pool" in fn_low or "kv" in fn_low or "attention" in fn_low):
            m_ps = _v2_re.search(r"(?:page_size|block_size)\s*[:=]\s*(\d+)", text)
            if m_ps:
                pv = int(m_ps.group(1))
                if pv in (1, 8, 16, 32, 64, 128, 256):
                    signals["kv_page_size"] = pv

        if not signals["mori_source"] and ("mori" in fn_low or "shmem" in fn_low):
            if any(k in low for k in ("shmem_heap", "symm_heap", "epdispatchconfig", "mori_shmem")):
                signals["mori_source"] = rel_src
        if not signals["mori_shmem_gb"]:
            m_sh = _v2_re.search(r"shmem_heap_gb\s*[:=]\s*(\d+(?:\.\d+)?)", text, _v2_re.I)
            if m_sh:
                try:
                    gv = float(m_sh.group(1))
                    if 0.25 <= gv <= 256.0:
                        signals["mori_shmem_gb"] = gv
                except ValueError:
                    pass

        if not signals["rdma_source"] and any(k in low for k in ("ibv_reg_mr", "rdma_mr", "mooncake", "nixl", "internode_mr", "roce")):
            signals["rdma_source"] = rel_src

        if not signals["host_source"] and any(k in low for k in ("hiphostmalloc", "cudahostalloc", "cpu_offload", "host_pinned", "pinned_memory")):
            signals["host_source"] = rel_src

        # SDMA micro-mechanisms
        if any(k in low for k in ("enable_sdma", "hsa_enable_sdma", "sdma_put", "sdma_bcst", "sdma_atomic", "hipmemcpypeerasync")):
            if not signals["sdma_source"]:
                signals["sdma_source"] = rel_src
            if signals["sdma_enabled_default"] is None:
                m_en = _v2_re.search(r"enable_sdma\s*[:=]\s*(true|false|True|False|1|0)", text)
                if m_en:
                    signals["sdma_enabled_default"] = m_en.group(1).lower() in ("true", "1")
            if not signals["sdma_min_bytes"]:
                m_thr = _v2_re.search(r"sdma_(?:min_bytes|threshold(?:_bytes)?)\s*[:=]\s*([0-9xXa-fA-F_ *+<]+)", text)
                if m_thr:
                    tv = _v2_safe_int_literal(m_thr.group(1))
                    if tv and 64 <= tv <= 64 * 1024 * 1024:
                        signals["sdma_min_bytes"] = tv
            if not signals["sdma_engines_per_gpu"]:
                m_eng = _v2_re.search(r"(?:sdma_engines|engines_per_gpu|num_sdma_engines)\s*[:=]\s*(\d+)", text)
                if m_eng:
                    ev = int(m_eng.group(1))
                    if 1 <= ev <= 64:
                        signals["sdma_engines_per_gpu"] = ev
            if not signals["sdma_queue_depth"]:
                m_qd = _v2_re.search(r"(?:sdma_queue_depth|queue_depth)\s*[:=]\s*(\d+)", text)
                if m_qd:
                    qv = int(m_qd.group(1))
                    if 4 <= qv <= 4096:
                        signals["sdma_queue_depth"] = qv
            if "sdma_bcst" in low or "broadcast_sdma" in low:
                signals["sdma_uses_bcst"] = True
            if "sdma_atomic" in low or "put_signal" in low:
                signals["sdma_uses_atomic"] = True

        # Custom All-Reduce & QuickReduce
        is_ar_file = any(k in fn_low for k in ("all_reduce", "allreduce", "quick_reduce", "quickreduce")) or (
            "custom_all_reduce" in low or "quick_reduce" in low
        )
        if is_ar_file:
            if not signals["ar_two_stage_threshold"]:
                m_2s = _v2_re.search(
                    r"(?:one_to_two_stage_threshold_bytes|two_stage_threshold_bytes|two_stage_threshold)\s*[:=]\s*([0-9xXa-fA-F_ *+<]+)",
                    text,
                )
                if m_2s:
                    tv = _v2_safe_int_literal(m_2s.group(1))
                    if tv and 1024 <= tv <= 256 * 1024 * 1024:
                        signals["ar_two_stage_threshold"] = tv
            if not signals["ar_quick_reduce_threshold"]:
                m_qr = _v2_re.search(
                    r"(?:quick_reduce_threshold_bytes|quick_reduce_threshold|qr_threshold_bytes)\s*[:=]\s*([0-9xXa-fA-F_ *+<]+)",
                    text,
                )
                if m_qr:
                    tv = _v2_safe_int_literal(m_qr.group(1))
                    if tv and 1024 <= tv <= 256 * 1024 * 1024:
                        signals["ar_quick_reduce_threshold"] = tv
            if "quick_reduce" in low or "quickreduce" in low or "qr_" in fn_low:
                for qmode in ("int4", "fp4", "int3", "int6", "int8"):
                    if _v2_re.search(rf"\b{qmode}\b", low):
                        qr_modes.add(qmode)
            if signals["ar_fused_rmsnorm"] is None:
                if "fused_allreduce_rmsnorm" in low or ("allreduce" in low and "rmsnorm" in low and "fused" in low):
                    signals["ar_fused_rmsnorm"] = True
            if not signals["ar_max_blocks"]:
                m_mb = _v2_re.search(r"(?:max_blocks|kMaxBlocks)\s*[:=]\s*(\d+)", text)
                if m_mb:
                    mv = int(m_mb.group(1))
                    if 1 <= mv <= 1024:
                        signals["ar_max_blocks"] = mv
            if not signals["ar_threads_per_block"]:
                m_tpb = _v2_re.search(r"(?:threads_per_block|kThreadsPerBlock)\s*[:=]\s*(\d+)", text)
                if m_tpb:
                    tv = int(m_tpb.group(1))
                    if 64 <= tv <= 1024:
                        signals["ar_threads_per_block"] = tv

        # Collectives (RCCL / MSCCL++)
        if any(k in low for k in ("rccl_mscclpp", "mscclpp", "librccl", "nccldevkernel")):
            signals["rccl_mscclpp_present"] = True
        if not signals["ll_max_bytes"]:
            m_ll = _v2_re.search(r"(?:ll_max_bytes|NCCL_PROTO_LL_MAX)\s*[:=]\s*([0-9xXa-fA-F_ *+<]+)", text)
            if m_ll:
                lv = _v2_safe_int_literal(m_ll.group(1))
                if lv and 1024 <= lv <= 16 * 1024 * 1024:
                    signals["ll_max_bytes"] = lv
        if not signals["ll128_max_bytes"]:
            m_ll128 = _v2_re.search(r"(?:ll128_max_bytes|NCCL_PROTO_LL128_MAX)\s*[:=]\s*([0-9xXa-fA-F_ *+<]+)", text)
            if m_ll128:
                lv = _v2_safe_int_literal(m_ll128.group(1))
                if lv and 1024 <= lv <= 64 * 1024 * 1024:
                    signals["ll128_max_bytes"] = lv

    signals["ar_quick_reduce_modes"] = sorted(qr_modes)
    return signals


def extract_memory_topology(search_roots, model_spec=None, host_launch_specs=None, comm_inventory=None, env_dict=None):
    """Extract canonical + image-scanned multi-domain memory_topology for image_catalog.v2."""
    sig = _v2_scan_text_signals(search_roots)
    mori_io = ((host_launch_specs or {}).get("io") or {}).get("mori_ep") or {}
    shmem_gb = float(mori_io.get("shmem_heap_gb") or sig.get("mori_shmem_gb") or 0.0)
    if shmem_gb <= 0.0:
        ip = (comm_inventory or {}).get("init_params") or {}
        shmem_gb = float(ip.get("mori_shmem_static_heap_gb") or 0.0)
    if shmem_gb > 0.0:
        symm_size_bytes = int(max(1.0, min(64.0, shmem_gb)) * (1024 ** 3))
    else:
        symm_size_bytes = 0x0400000000

    kv_region = {
        "region_id": "kv_pool_paged",
        "base": "0x0400000000",
        "size": "0x0200000000",
        "domain": "local",
        "gpu": -1,
        "align_bytes": 2097152,
        "aligned_across_ranks": False,
        "page_size_tokens": int(sig["kv_page_size"] or 64),
        "layout": "paged_5d_or_mla",
        "grp_slot": 3,
        "vc_default": "lat",
        "source": sig["kv_source"] or "canonical_layout",
    }

    regions = [
        {
            "region_id": "weights_local",
            "base": "0x0100000000",
            "size": "0x0100000000",
            "domain": "local",
            "gpu": -1,
            "align_bytes": 2097152,
            "aligned_across_ranks": False,
            "grp_slot": 0,
            "vc_default": "lat",
            "source": "canonical_layout",
        },
        {
            "region_id": "activations_local",
            "base": "0x0200000000",
            "size": "0x0200000000",
            "domain": "local",
            "gpu": -1,
            "align_bytes": 2097152,
            "aligned_across_ranks": False,
            "grp_slot": 1,
            "vc_default": "lat",
            "source": "canonical_layout",
        },
        kv_region,
        {
            "region_id": "mori_symm_heap",
            "base": "0x0800000000",
            "size": f"0x{symm_size_bytes:010x}",
            "domain": "xgmi",
            "gpu": -1,
            "align_bytes": 2097152,
            "aligned_across_ranks": True,
            "grp_slot": 2,
            "vc_default": "lat",
            "source": sig["mori_source"] or "canonical_layout",
        },
        {
            "region_id": "rdma_mr_pool",
            "base": "0x0C00000000",
            "size": "0x0200000000",
            "domain": "rdma",
            "gpu": -1,
            "align_bytes": 4096,
            "aligned_across_ranks": False,
            "grp_slot": 6,
            "vc_default": "bulk",
            "source": sig["rdma_source"] or "canonical_layout",
        },
        {
            "region_id": "host_pinned_pool",
            "base": "0x0E00000000",
            "size": "0x0100000000",
            "domain": "host",
            "gpu": -1,
            "align_bytes": 4096,
            "aligned_across_ranks": False,
            "grp_slot": 6,
            "vc_default": "bulk",
            "source": sig["host_source"] or "canonical_layout",
        },
        {
            "region_id": "sync_flags",
            "base": "0x0FC0000000",
            "size": "0x0010000000",
            "domain": "xgmi",
            "gpu": -1,
            "align_bytes": 4096,
            "aligned_across_ranks": True,
            "grp_slot": 7,
            "vc_default": "lat",
            "source": "canonical_layout",
        },
    ]

    return {
        "gpu_shift": 40,
        "page_shift_default": 12,
        "channel_interleave_bytes": 256,
        "regions": regions,
    }


def extract_comm_micro_mechanisms(search_roots, host_launch_specs=None, comm_inventory=None, env_dict=None):
    """Extract SDMA, custom_all_reduce, and collective micro-mechanisms for image_catalog.v2."""
    sig = _v2_scan_text_signals(search_roots)
    env_in = env_dict if isinstance(env_dict, dict) else {}
    env_snap = _v2_filter_env_snapshot(env_in)

    ar_io = ((host_launch_specs or {}).get("io") or {}).get("custom_all_reduce") or {}
    comps = (comm_inventory or {}).get("components") or []
    comp_rccl = any(
        isinstance(c, dict)
        and any(k in str(c.get("component") or "").lower() for k in ("rccl", "msccl"))
        and str(c.get("form") or "absent") != "absent"
        for c in comps
    )

    hsa_sdma_env = str(env_in.get("HSA_ENABLE_SDMA") or "").strip().lower()
    if hsa_sdma_env in ("1", "true", "yes"):
        sdma_enabled = True
    elif hsa_sdma_env in ("0", "false", "no"):
        sdma_enabled = False
    elif sig["sdma_enabled_default"] is not None:
        sdma_enabled = bool(sig["sdma_enabled_default"])
    else:
        sdma_enabled = False

    one_to_two_thresh = int(ar_io.get("two_stage_threshold_bytes") or sig["ar_two_stage_threshold"] or 524288)
    qr_thresh = int(sig["ar_quick_reduce_threshold"] or 1048576)
    qr_modes = list(sig["ar_quick_reduce_modes"])
    fused_rmsnorm = bool(sig["ar_fused_rmsnorm"]) if sig["ar_fused_rmsnorm"] is not None else False
    max_blocks = int(ar_io.get("max_blocks") or sig["ar_max_blocks"] or 36)
    threads_per_block = int(ar_io.get("threads_per_block") or sig["ar_threads_per_block"] or 512)

    return {
        "sdma": {
            "enabled_default": sdma_enabled,
            "env_gate": "HSA_ENABLE_SDMA",
            "min_bytes_threshold": int(sig["sdma_min_bytes"] or 16384),
            "engines_per_gpu": int(sig["sdma_engines_per_gpu"] or 16),
            "queue_depth": int(sig["sdma_queue_depth"] or 64),
            "uses_bcst": bool(sig["sdma_uses_bcst"]),
            "uses_atomic_signal": bool(sig["sdma_uses_atomic"] or True),
            "signal_vc": "lat",
            "data_vc": "bulk",
        },
        "custom_all_reduce": {
            "one_to_two_stage_threshold_bytes": one_to_two_thresh,
            "quick_reduce_threshold_bytes": qr_thresh,
            "quick_reduce_modes": qr_modes,
            "fused_rmsnorm": fused_rmsnorm,
            "max_blocks": max_blocks,
            "threads_per_block": threads_per_block,
        },
        "collectives": {
            "rccl_mscclpp_present": bool(comp_rccl or sig["rccl_mscclpp_present"]),
            "protocol_thresholds": {
                "ll_max_bytes": int(sig["ll_max_bytes"] or 65536),
                "ll128_max_bytes": int(sig["ll128_max_bytes"] or 524288),
            },
            "env_snapshot": env_snap,
        },
    }


def build_extraction_disclosures(source="image_ingest", extra_entries=None):
    """Build hsim.execution_disclosure.v1 static boundary disclosure record (design §2.7)."""
    schema = "hsim.execution_disclosure.v1"
    entries = [
        {
            "schema": schema,
            "stage": "L4",
            "code": "l4.static_routing_distribution",
            "kind": "approximation",
            "severity": "major",
            "direction": "uncertain",
            "detail": "Dynamic MoE token routing skew and EPLB rebalancing depend on live traffic; static image extraction cannot capture runtime routing.",
            "affects": ["moe_dispatch", "moe_combine", "moe_fmoe"],
            "quantification": {},
            "source": str(source),
        },
        {
            "schema": schema,
            "stage": "L1",
            "code": "l1.steady_clock_no_thermal_throttle",
            "kind": "scope_limit",
            "severity": "info",
            "direction": "optimistic",
            "detail": "Simulation assumes steady nominal clock without transient SMU DVFS/TDP thermal throttling or power noise.",
            "affects": ["all_kernels", "latency", "throughput"],
            "quantification": {},
            "source": str(source),
        },
        {
            "schema": schema,
            "stage": "L1",
            "code": "l1.isolated_fabric_no_bg_traffic",
            "kind": "scope_limit",
            "severity": "info",
            "direction": "optimistic",
            "detail": "Simulation models an isolated interconnect fabric without multi-tenant background congestion, ECMP hash collisions, or transient PFC/ECN.",
            "affects": ["xgmi", "rdma", "p99_latency"],
            "quantification": {},
            "source": str(source),
        },
        {
            "schema": schema,
            "stage": "L1",
            "code": "l1.nic_switch_firmware_opaque",
            "kind": "approximation",
            "severity": "major",
            "direction": "uncertain",
            "detail": "Closed NIC/switch firmware behaviors (ACK coalescing, adaptive routing, buffer thresholds) are not recoverable from container images.",
            "affects": ["rdma", "collective_tail_latency"],
            "quantification": {},
            "source": str(source),
        },
        {
            "schema": schema,
            "stage": "L2",
            "code": "l2.jit_specialization_runtime_determined",
            "kind": "fallback",
            "severity": "critical",
            "direction": "uncertain",
            "detail": "Runtime-triggered JIT kernel specializations depend on live input shapes and driver state; untriggered kernels require Tier-2 backfill.",
            "affects": ["jit_kernels", "kernel_binding"],
            "quantification": {},
            "source": str(source),
        },
        {
            "schema": schema,
            "stage": "L4",
            "code": "l4.kv_block_fragmentation_sampled",
            "kind": "sampling",
            "severity": "major",
            "direction": "uncertain",
            "detail": "Dynamic KV cache block fragmentation and prefix-cache hit rates depend on live request lifetimes and eviction order.",
            "affects": ["paged_attention", "mla_decode", "kv_xfer"],
            "quantification": {},
            "source": str(source),
        },
    ]
    if extra_entries:
        seen = {(e["stage"], e["code"]) for e in entries}
        for ee in extra_entries:
            if not isinstance(ee, dict):
                continue
            key = (str(ee.get("stage") or ""), str(ee.get("code") or ""))
            if key not in seen:
                seen.add(key)
                entries.append(ee)
    return {
        "schema": schema,
        "count": len(entries),
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# P1/P2 image_catalog v2 extractors (stdlib-only, zero eval(), zero GPU):
#   - extract_kernel_geometry_v2
#   - extract_memory_patterns
#   - extract_graph_capture_and_jit
#   - extract_stream_event_graph
# ---------------------------------------------------------------------------

_V2_ARCH_OCC_LIMITS = {
    "gfx942": {
        "lds_per_cu": 65536,
        "vgpr_per_simd": 512,
        "sgpr_per_simd": 800,
        "barriers_per_cu": 16,
        "simds_per_cu": 4,
        "max_waves_per_cu": 32,
        "max_waves_per_simd": 8,
        "vgpr_granule": 8,
        "sgpr_granule": 16,
        "lds_granule": 512,
    },
    "gfx950": {
        "lds_per_cu": 163840,
        "vgpr_per_simd": 512,
        "sgpr_per_simd": 800,
        "barriers_per_cu": 16,
        "simds_per_cu": 4,
        "max_waves_per_cu": 32,
        "max_waves_per_simd": 8,
        "vgpr_granule": 8,
        "sgpr_granule": 16,
        "lds_granule": 512,
    },
}


def _v2_align_up(val, granule):
    v = max(0, int(val or 0))
    if v <= 0 or granule <= 1:
        return v
    return ((v + granule - 1) // granule) * granule


def _v2_theoretical_waves_per_cu(
    arch,
    vgpr_count=0,
    sgpr_count=0,
    agpr_count=0,
    lds_bytes=0,
    wavefront_size=64,
    max_flat_workgroup_size=256,
):
    """Pure-stdlib occupancy calculator matching modules/kernel_isa/src/hsaco_meta.py."""
    arch_key = str(arch or "gfx942").lower().strip()
    hw = _V2_ARCH_OCC_LIMITS.get(arch_key) or _V2_ARCH_OCC_LIMITS["gfx942"]

    wf_size = max(1, int(wavefront_size or 64))
    wg_size = max(1, int(max_flat_workgroup_size or 256))
    waves_per_wg = max(1, int(_v2_math.ceil(wg_size / float(wf_size))))

    simds = hw["simds_per_cu"]
    max_waves_cu = hw["max_waves_per_cu"]
    max_waves_simd = hw["max_waves_per_simd"]
    barriers = hw["barriers_per_cu"]
    lds_cap = hw["lds_per_cu"]
    vgpr_cap = hw["vgpr_per_simd"]
    sgpr_cap = hw["sgpr_per_simd"]

    max_waves_by_wg_limit = min(max_waves_cu, barriers * waves_per_wg)

    lds_b = max(0, int(lds_bytes or 0))
    if lds_b > 0:
        lds_alloc = _v2_align_up(lds_b, hw["lds_granule"])
        max_wg_by_lds = lds_cap // lds_alloc if lds_alloc > 0 else max_waves_cu
        max_waves_by_lds = min(max_waves_cu, max_wg_by_lds * waves_per_wg)
    else:
        max_waves_by_lds = max_waves_cu

    eff_vgpr = max(0, int(vgpr_count or 0)) + max(0, int(agpr_count or 0))
    if eff_vgpr > 0:
        vgpr_alloc = _v2_align_up(eff_vgpr, hw["vgpr_granule"])
        waves_simd_vgpr = min(max_waves_simd, vgpr_cap // vgpr_alloc) if vgpr_alloc > 0 else max_waves_simd
        max_waves_by_vgpr = waves_simd_vgpr * simds
    else:
        max_waves_by_vgpr = max_waves_cu

    sgpr_n = max(0, int(sgpr_count or 0))
    if sgpr_n > 0:
        sgpr_alloc = _v2_align_up(sgpr_n, hw["sgpr_granule"])
        waves_simd_sgpr = min(max_waves_simd, sgpr_cap // sgpr_alloc) if sgpr_alloc > 0 else max_waves_simd
        max_waves_by_sgpr = waves_simd_sgpr * simds
    else:
        max_waves_by_sgpr = max_waves_cu

    raw_limits = {
        "lds": max_waves_by_lds,
        "vgpr": max_waves_by_vgpr,
        "sgpr": max_waves_by_sgpr,
        "wg_limit": max_waves_by_wg_limit,
    }
    raw_min = min(raw_limits.values())
    max_wgs = raw_min // waves_per_wg
    active_waves = max_wgs * waves_per_wg

    limiting_factor = "wg_limit"
    for key in ("lds", "vgpr", "sgpr", "wg_limit"):
        if raw_limits[key] == raw_min:
            limiting_factor = key
            break

    return int(active_waves), limiting_factor


def _v2_norm_rel_tar_path(name):
    norm = str(name or "").replace("\\", "/").lstrip("./")
    for pfx in ("sglang/srt/", "python/sglang/srt/", "sglang_srt/", "srt/"):
        idx = norm.find(pfx)
        if idx != -1:
            return norm[idx + len(pfx):]
    return norm


def _v2_read_source_targets(src_or_roots, target_suffixes, max_file_bytes=2 * 1024 * 1024):
    """Safely read target Python source files from directory(s) or a .tar.gz/.tgz/.tar archive."""
    if not src_or_roots:
        return {}
    sources = src_or_roots if isinstance(src_or_roots, (list, tuple)) else [src_or_roots]
    suffixes = tuple(str(s).replace("\\", "/").lstrip("/").lower() for s in target_suffixes)
    out = {}

    def _matches(rel_p):
        rl = rel_p.lower()
        for sfx in suffixes:
            if rl == sfx or rl.endswith("/" + sfx):
                return sfx
        return ""

    for src in sources:
        if not src:
            continue
        s_str = str(src)
        if _v2_os.path.isfile(s_str) and s_str.lower().endswith((".tar.gz", ".tgz", ".tar")):
            try:
                with _v2_tarfile.open(s_str, "r:*") as tf:
                    for m in tf.getmembers():
                        if not m.isfile() or m.issym() or m.islnk():
                            continue
                        if m.size <= 0 or m.size > max_file_bytes:
                            continue
                        norm = _v2_norm_rel_tar_path(m.name)
                        if ".." in norm.split("/"):
                            continue
                        hit = _matches(norm)
                        if not hit:
                            continue
                        # Prefer more specific relative key; skip vendor backend overrides
                        if "hardware_backend/" in norm.lower():
                            continue
                        if hit in out and "/" not in hit and "/" in norm:
                            continue
                        if norm in out:
                            continue
                        fh = tf.extractfile(m)
                        if fh is None:
                            continue
                        try:
                            out[norm] = fh.read().decode("utf-8", errors="ignore")
                        except Exception:
                            pass
            except Exception:
                pass
        elif _v2_os.path.isdir(s_str):
            root_real = _v2_os.path.realpath(s_str)
            for dp, dns, fns in _v2_os.walk(root_real):
                dns[:] = sorted(d for d in dns if d not in _V2_SKIP_DIRS and not d.startswith("."))
                if "hardware_backend" in dp.replace(_v2_os.sep, "/").split("/"):
                    continue
                for fn in sorted(fns):
                    if not fn.lower().endswith(".py"):
                        continue
                    fp = _v2_os.path.join(dp, fn)
                    rel = _v2_norm_rel_tar_path(_v2_os.path.relpath(fp, root_real))
                    hit = _matches(rel)
                    if not hit or rel in out:
                        continue
                    try:
                        if _v2_os.path.getsize(fp) > max_file_bytes:
                            continue
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            out[rel] = f.read()
                    except OSError:
                        pass
    return out


def _v2_scan_disagg_and_jit(src_or_roots, jit_limit=160):
    """Lightweight bounded scan for disaggregation/ stream signals and @triton.jit / load_inline."""
    sources = src_or_roots if isinstance(src_or_roots, (list, tuple)) else [src_or_roots]
    disagg_info = {
        "files_scanned": 0,
        "kv_xfer_hits": 0,
        "layer_push_hits": 0,
        "stream_hits": 0,
        "sample_files": [],
    }
    jit_items = []
    seen_jit = set()
    triton_def_re = _v2_re.compile(r"@(?:triton|tl)\.jit[^\n]*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)")
    load_inline_re = _v2_re.compile(r"\bload_inline\s*\(")
    skip_vendor = ("hardware_backend/npu/", "hardware_backend/musa/", "hardware_backend/xpu/", "hardware_backend/ascend/", "tests/", "test/")

    def _inspect_text(rel, txt):
        rl = rel.lower()
        if any(sv in rl for sv in skip_vendor):
            return
        if "disaggregation/" in rl:
            disagg_info["files_scanned"] += 1
            tl = txt.lower()
            has_kv = ("kv_xfer" in tl or "kv_transfer" in tl or "transfer_kv" in tl or "push_kv" in tl or "send_kv" in tl)
            has_lp = ("layer_push" in tl or "kv_layer_push" in tl or "layer_by_layer" in tl or "per_layer" in tl)
            has_st = ("cuda.stream" in tl or "stream(" in tl or "alt_stream" in tl or "transfer_stream" in tl)
            if has_kv:
                disagg_info["kv_xfer_hits"] += 1
            if has_lp:
                disagg_info["layer_push_hits"] += 1
            if has_st:
                disagg_info["stream_hits"] += 1
            if (has_kv or has_lp) and len(disagg_info["sample_files"]) < 8:
                disagg_info["sample_files"].append(rel)
        if len(jit_items) < jit_limit:
            if "@triton.jit" in txt or "@tl.jit" in txt:
                for m in triton_def_re.finditer(txt):
                    fn_name = m.group(1)
                    key = (rel, fn_name, "triton.jit")
                    if key not in seen_jit:
                        seen_jit.add(key)
                        ln = txt.count("\n", 0, m.start()) + 1
                        jit_items.append({"kind": "triton.jit", "name": fn_name, "file": rel, "line": ln})
                        if len(jit_items) >= jit_limit:
                            break
            if len(jit_items) < jit_limit and "load_inline(" in txt:
                m_li = load_inline_re.search(txt)
                if m_li:
                    key = (rel, "load_inline", 0)
                    if key not in seen_jit:
                        seen_jit.add(key)
                        ln = txt.count("\n", 0, m_li.start()) + 1
                        jit_items.append({"kind": "load_inline", "name": "load_inline", "file": rel, "line": ln})

    for src in sources:
        if not src:
            continue
        s_str = str(src)
        if _v2_os.path.isfile(s_str) and s_str.lower().endswith((".tar.gz", ".tgz", ".tar")):
            try:
                with _v2_tarfile.open(s_str, "r:*") as tf:
                    for m in tf.getmembers():
                        if not m.isfile() or m.issym() or m.islnk() or m.size <= 0 or m.size > 384 * 1024:
                            continue
                        norm = _v2_norm_rel_tar_path(m.name)
                        if not norm.lower().endswith(".py"):
                            continue
                        if ".." in norm.split("/"):
                            continue
                        fh = tf.extractfile(m)
                        if fh is None:
                            continue
                        try:
                            txt = fh.read().decode("utf-8", errors="ignore")
                        except Exception:
                            continue
                        _inspect_text(norm, txt)
            except Exception:
                pass
        elif _v2_os.path.isdir(s_str):
            root_real = _v2_os.path.realpath(s_str)
            seen_f = 0
            for dp, dns, fns in _v2_os.walk(root_real):
                dns[:] = sorted(d for d in dns if d not in _V2_SKIP_DIRS and not d.startswith("."))
                for fn in sorted(fns):
                    if not fn.lower().endswith(".py"):
                        continue
                    fp = _v2_os.path.join(dp, fn)
                    seen_f += 1
                    if seen_f > 2500:
                        break
                    try:
                        if _v2_os.path.getsize(fp) > 384 * 1024:
                            continue
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            txt = f.read()
                    except OSError:
                        continue
                    rel = _v2_norm_rel_tar_path(_v2_os.path.relpath(fp, root_real))
                    _inspect_text(rel, txt)
    return disagg_info, jit_items


def _v2_scan_swizzle_hints(search_roots):
    """Detect default GROUP_SIZE_M / xcd_stripe / persistent kernel hints from source roots."""
    hints = {
        "group_size_m": 0,
        "xcd_stripe": False,
        "persistent_ticket": False,
        "persistent_tile": False,
    }
    if not search_roots:
        return hints
    sources = search_roots if isinstance(search_roots, (list, tuple)) else [search_roots]
    for fp, _root in _v2_iter_source_files(sources, max_files=240):
        low_fn = _v2_os.path.basename(fp).lower()
        if not any(k in low_fn for k in ("gemm", "moe", "fmoe", "triton", "flydsl", "mla", "attn", "swizzle")):
            continue
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except OSError:
            continue
        if not hints["group_size_m"]:
            m_gm = _v2_re.search(r"\bGROUP_SIZE_M\b\s*[:=]\s*(\d+)", txt)
            if m_gm:
                gv = int(m_gm.group(1))
                if 1 <= gv <= 64:
                    hints["group_size_m"] = gv
        tl = txt.lower()
        if "xcd_stripe" in tl or "chiplet_transform" in tl or "swizzle_xcd" in tl or "pid_xcd" in tl:
            hints["xcd_stripe"] = True
        if "claim_ticket" in tl or "persistent_ticket" in tl or "atomic_ticket" in tl:
            hints["persistent_ticket"] = True
        if "persistent" in tl and ("tile_id" in tl or "num_sms" in tl or "num_cus" in tl or "while (" in tl):
            hints["persistent_tile"] = True
    return hints


def _v2_detect_xcd_swizzle(kernel_name, role, swizzle_hints):
    kl = str(kernel_name or "").lower()
    rl = str(role or "").lower()
    is_gemm_like = rl.startswith(("gemm_", "fmoe_", "fmha_")) or any(t in kl for t in ("gemm", "fmoe", "ck2stages", "mfma"))
    m_gm = _v2_re.search(r"(?:group_?m|gm)[_]?(\d+)", kl)
    gm = int(m_gm.group(1)) if m_gm and 1 <= int(m_gm.group(1)) <= 64 else 0
    has_swizzle_tok = any(t in kl for t in ("swizzle", "nswizzle", "chiplet", "xcd"))
    if has_swizzle_tok and "nswizzle0" not in kl:
        return {
            "kind": "group_m",
            "group_size_m": gm or int(swizzle_hints.get("group_size_m") or 8),
            "xcd_stripe": True,
        }
    if is_gemm_like and swizzle_hints.get("xcd_stripe"):
        return {
            "kind": "group_m",
            "group_size_m": int(swizzle_hints.get("group_size_m") or 8),
            "xcd_stripe": True,
        }
    if gm > 0 and is_gemm_like:
        return {"kind": "group_m", "group_size_m": gm, "xcd_stripe": False}
    return None


def _v2_detect_scheduling_mode(kernel_name, role, split_k=False, swizzle_hints=None):
    kl = str(kernel_name or "").lower()
    rl = str(role or "").lower()
    if any(t in kl for t in ("ticket", "megamoe", "streamk", "stream_k")):
        return "persistent_ticket"
    if any(t in kl for t in ("persistent", "allreduce_1stage", "allreduce_2stage", "mori_dispatch", "mori_combine")) or rl in ("mori_comm", "comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt"):
        return "persistent_tile"
    if split_k:
        return "wave_quantized"
    if swizzle_hints and swizzle_hints.get("persistent_tile") and rl.startswith("fmoe_"):
        return "persistent_tile"
    return "wave_quantized"


def _v2_build_grid_expr_ast(role, tile_m, tile_n, tile_k, split_k):
    rl = str(role or "").lower()
    tm = int(tile_m or 0)
    tn = int(tile_n or 0)
    tk = int(tile_k or 0)
    if rl in ("comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt"):
        return {"kind": "const", "value": [36, 1, 1]}
    if rl == "mori_comm":
        return {"kind": "const", "value": [64, 1, 1]}
    if rl in ("mla_decode", "mla_decode_mtp", "paged_attn"):
        if tm > 0 and tn > 0:
            return {"kind": "cdiv_3d", "m": "M", "n": "N", "k": "K", "tile_m": tm, "tile_n": tn, "tile_k": tk or 1}
        return {"kind": "cdiv_3d", "m": "B", "n": "H", "k": "S", "tile_m": 1, "tile_n": 1, "tile_k": 1}
    if rl.startswith(("gemm_", "fmoe_")) or (tm > 0 and tn > 0):
        node = {
            "kind": "cdiv_2d",
            "tile_m": tm if tm > 0 else 64,
            "tile_n": tn if tn > 0 else 128,
        }
        if split_k:
            node["split_k"] = 2
        return node
    if rl == "fmha_prefill":
        return {"kind": "cdiv_3d", "m": "M", "n": "H", "k": "B", "tile_m": tm if tm > 0 else 128, "tile_n": 1, "tile_k": 1}
    return {"kind": "cdiv_1d", "n": "N", "tile": tm if tm > 0 else 128}


def _v2_infer_tile_from_name(name):
    m = _v2_re.search(r"(\d{2,3})x(\d{2,3})(?:x(\d{2,3}))?", str(name or ""))
    if not m:
        return 0, 0, 0
    tm = int(m.group(1))
    tn = int(m.group(2))
    tk = int(m.group(3)) if m.group(3) else 0
    if tm in (16, 32, 48, 64, 96, 128, 160, 192, 224, 256) and tn in (16, 32, 48, 64, 96, 128, 160, 192, 224, 256):
        return tm, tn, tk
    return 0, 0, 0


def extract_kernel_geometry_v2(entries, arch="gfx942", host_launch_specs=None, search_roots=None):
    """Build compact kernel_geometry_v2 entries for all kernels + unique tuning rules."""
    arch_default = str(arch or "gfx942").lower().strip()
    swizzle_hints = _v2_scan_swizzle_hints(search_roots)
    out = []
    covered_names = set()
    lim_counts = {}
    sched_counts = {}

    for idx, e in enumerate(entries or []):
        if not isinstance(e, dict):
            continue
        k_arch = str(e.get("arch") or arch_default).lower().strip()
        role = str(e.get("role") or "other")
        sym = str(e.get("symbol") or "")
        fn = str(e.get("filename") or "")
        kid = str(e.get("id") or sym or fn or f"kernel_{idx}")
        vgpr = int(e.get("vgpr_count") or 0)
        sgpr = int(e.get("sgpr_count") or 0)
        agpr = int(e.get("agpr_count") or 0)
        lds = int(e.get("lds_bytes") or 0)
        priv = int(e.get("private_bytes") or 0)
        wf = int(e.get("wave_size") or 64) or 64
        max_wg = int(e.get("max_flat_workgroup_size") or 0)
        tm = int(e.get("tile_m") or 0)
        tn = int(e.get("tile_n") or 0)
        tk = int(e.get("tile_k") or 0)
        if tm == 0 or tn == 0:
            im, in_, ik = _v2_infer_tile_from_name(sym or fn)
            tm = tm or im
            tn = tn or in_
            tk = tk or ik
        split_k = bool(e.get("split_k", False))
        eff_wg = max_wg if max_wg > 0 else 256
        theo_waves, lim = _v2_theoretical_waves_per_cu(
            k_arch,
            vgpr_count=vgpr,
            sgpr_count=sgpr,
            agpr_count=agpr,
            lds_bytes=lds,
            wavefront_size=wf,
            max_flat_workgroup_size=eff_wg,
        )
        has_co_meta = bool(e.get("has_binary") or vgpr > 0 or sgpr > 0 or lds > 0)
        geom_src = "exact_arch_co" if has_co_meta else ("exact_arch_tuning" if (tm > 0 and tn > 0) else "model_default")
        sched = _v2_detect_scheduling_mode(sym or fn, role, split_k=split_k, swizzle_hints=swizzle_hints)
        swz = _v2_detect_xcd_swizzle(sym or fn, role, swizzle_hints)
        g_ast = _v2_build_grid_expr_ast(role, tm, tn, tk, split_k)

        rec = {
            "kernel_id": kid,
            "arch": k_arch,
            "vgpr_count": vgpr,
            "sgpr_count": sgpr,
            "agpr_count": agpr,
            "lds_bytes": lds,
            "private_bytes": priv,
            "wavefront_size": wf,
            "max_flat_workgroup_size": eff_wg,
            "theoretical_waves_per_cu": theo_waves,
            "limiting_factor": lim,
            "scheduling_mode": sched,
            "grid_expr_ast": g_ast,
            "source": geom_src,
        }
        if swz is not None:
            rec["xcd_swizzle"] = swz
        if tm > 0:
            rec["tile_m"] = tm
        if tn > 0:
            rec["tile_n"] = tn
        if tk > 0:
            rec["tile_k"] = tk

        out.append(rec)
        if sym:
            covered_names.add(sym)
        if fn:
            covered_names.add(fn)
        lim_counts[lim] = lim_counts.get(lim, 0) + 1
        sched_counts[sched] = sched_counts.get(sched, 0) + 1

    # Merge unique tuning rules from host_launch_specs (AITER GEMM / FMoE CSVs)
    tuning_added = 0
    compute_specs = (host_launch_specs or {}).get("compute") or {}
    for spec_key, role_hint in (("aiter_gemm", "gemm_fp8"), ("aiter_fmoe", "fmoe_fp8")):
        rules = (compute_specs.get(spec_key) or {}).get("rules") or []
        seen_rule_k = set()
        for r in rules:
            if not isinstance(r, dict):
                continue
            kname = str(r.get("kernel_name") or "").strip()
            if not kname or kname in covered_names or kname in seen_rule_k:
                continue
            seen_rule_k.add(kname)
            tm, tn, tk = _v2_infer_tile_from_name(kname)
            bm = int(r.get("block_m") or 0)
            if bm > 0:
                tm = bm
            split_k = int(r.get("splitk") or r.get("ksplit") or 0) > 1
            cu_num = int(r.get("cu_num") or 0)
            exact_cu = (arch_default == "gfx942" and cu_num in (256, 304)) or (arch_default == "gfx950" and cu_num in (256, 304, 320))
            t_src = "exact_arch_tuning" if exact_cu else "extrapolated_arch_tuning"
            sched = _v2_detect_scheduling_mode(kname, role_hint, split_k=split_k, swizzle_hints=swizzle_hints)
            swz = _v2_detect_xcd_swizzle(kname, role_hint, swizzle_hints)
            g_ast = _v2_build_grid_expr_ast(role_hint, tm, tn, tk, split_k)
            rec = {
                "kernel_id": kname,
                "arch": arch_default,
                "vgpr_count": 0,
                "sgpr_count": 0,
                "agpr_count": 0,
                "lds_bytes": 0,
                "private_bytes": 0,
                "wavefront_size": 64,
                "max_flat_workgroup_size": 256,
                "theoretical_waves_per_cu": 32,
                "limiting_factor": "wg_limit",
                "scheduling_mode": sched,
                "grid_expr_ast": g_ast,
                "source": t_src,
            }
            if swz is not None:
                rec["xcd_swizzle"] = swz
            if tm > 0:
                rec["tile_m"] = tm
            if tn > 0:
                rec["tile_n"] = tn
            if tk > 0:
                rec["tile_k"] = tk
            out.append(rec)
            tuning_added += 1
            lim_counts["wg_limit"] = lim_counts.get("wg_limit", 0) + 1
            sched_counts[sched] = sched_counts.get(sched, 0) + 1

    return {
        "source_precedence": [
            "exact_arch_co",
            "exact_arch_tuning",
            "grid_lambda_ast",
            "extrapolated_arch_tuning",
            "model_default",
        ],
        "count": len(out),
        "tuning_rules_added": tuning_added,
        "summary": {
            "total_entries": len(out),
            "limiting_factors": lim_counts,
            "scheduling_modes": sched_counts,
            "xcd_swizzle_entries": sum(1 for x in out if "xcd_swizzle" in x),
            "agpr_nonzero_entries": sum(1 for x in out if x.get("agpr_count", 0) > 0),
            "private_bytes_nonzero_entries": sum(1 for x in out if x.get("private_bytes", 0) > 0),
        },
        "entries": out,
    }


def _v2_infer_single_memory_pattern(entry):
    """Pure-stdlib analog of isa_extractor.infer_memory_pattern_profile for catalog entries."""
    role = str(entry.get("role") or "other")
    fn = str(entry.get("filename") or "")
    sym = str(entry.get("symbol") or "")
    kid = str(entry.get("id") or sym or fn or "unknown")
    klow = f"{role} {fn} {sym}".lower()
    lds_bytes = int(entry.get("lds_bytes") or 0)
    has_co = bool(entry.get("has_binary"))

    weight_preshuffle = any(
        tok in klow
        for tok in ("preshuffle", "bpreshuffle", "b_preshuffle", "w_shuffle", "shuffled_weight", "shuffle_weight", "n_16_k_32")
    )

    if any(tok in klow for tok in ("mla_compressed", "compressed_kv", "kv_lora", "qk_rope", "absorbed_mla", "decode_mla", "mla_decode", "mla")):
        kv_layout = "mla_compressed_kv"
    elif any(tok in klow for tok in ("paged_5d", "paged_kv", "5d_kv", "paged_attention", "paged_attn", "block_table", "paged")):
        kv_layout = "paged_5d_kv"
    else:
        kv_layout = None

    explicit_unswizzled = any(tok in klow for tok in ("unswizzle", "unswizzled", "no_swizzle", "without_swizzle"))
    lds_xor_swizzle = (
        not explicit_unswizzled
        and lds_bytes > 0
        and any(tok in klow for tok in ("xor_swizzle", "swizzle", "fmha", "ck_tile", "mfma"))
        and "nswizzle0" not in klow
    )

    if lds_bytes >= 16384 or any(tok in klow for tok in ("b128", "r128", "mfma", "fmha", "gemm_fp8", "gemm_bf16")):
        lds_width = "r128"
    elif lds_bytes >= 4096 or "b64" in klow:
        lds_width = "b64"
    else:
        lds_width = "b32"

    if lds_xor_swizzle:
        lds_pattern = "coalesced"
    elif explicit_unswizzled or any(tok in klow for tok in ("transpose", "bank_conflict", "strided")):
        lds_pattern = "strided"
    else:
        lds_pattern = "coalesced"

    is_moe_gather = any(
        tok in klow
        for tok in ("moe_align", "permute", "unpermute", "topk_ids", "token_gather", "fmoe", "moe_s1", "stage1", "ep_dispatch", "ep_combine")
    )
    if is_moe_gather:
        global_load_pattern = "gather(16)"
    elif kv_layout == "paged_5d_kv":
        global_load_pattern = "gather(16)"
    elif kv_layout == "mla_compressed_kv":
        global_load_pattern = "gather(8)"
    elif weight_preshuffle:
        global_load_pattern = "coalesced"
    elif any(tok in klow for tok in ("broadcast", "bias_only", "scale_load")):
        global_load_pattern = "broadcast"
    elif any(tok in klow for tok in ("strided", "transpose")):
        global_load_pattern = "strided"
    else:
        global_load_pattern = "coalesced"

    if any(tok in klow for tok in ("ep_dispatch", "ep_combine", "unpermute", "scatter", "moe_s2")):
        global_store_pattern = "gather(16)"
    elif any(tok in klow for tok in ("strided", "transpose")):
        global_store_pattern = "strided"
    else:
        global_store_pattern = "coalesced"

    load_stride_lines = 2 if global_load_pattern == "strided" else 1
    store_stride_lines = 2 if global_store_pattern == "strided" else 1

    non_trivial = (
        global_load_pattern != "coalesced"
        or global_store_pattern != "coalesced"
        or lds_xor_swizzle
        or weight_preshuffle
        or kv_layout is not None
        or load_stride_lines > 1
        or store_stride_lines > 1
        or lds_pattern != "coalesced"
    )
    rec = {
        "kernel_id": kid,
        "role": role,
        "global_load_pattern": global_load_pattern,
        "global_store_pattern": global_store_pattern,
        "load_stride_lines": load_stride_lines,
        "store_stride_lines": store_stride_lines,
        "lds_width": lds_width,
        "lds_pattern": lds_pattern,
        "lds_xor_swizzle": lds_xor_swizzle,
        "weight_preshuffle": weight_preshuffle,
        "confidence": "source_verified" if (has_co and weight_preshuffle) else "disasm_heuristic",
    }
    if kv_layout is not None:
        rec["kv_layout"] = kv_layout
    return rec, non_trivial


def extract_memory_patterns(entries, search_roots=None):
    """Build memory_patterns section aligned with isa_extractor.infer_memory_pattern_profile."""
    out = []
    seen_roles = set()
    by_load = {}
    by_store = {}
    by_kv = {}
    by_role = {}
    xor_cnt = 0
    preshuffle_cnt = 0
    sv_cnt = 0
    dh_cnt = 0

    for e in (entries or []):
        if not isinstance(e, dict):
            continue
        rec, non_trivial = _v2_infer_single_memory_pattern(e)
        role = rec["role"]
        # Emit all non-trivial kernels + first representative entry per role
        if non_trivial or role not in seen_roles:
            seen_roles.add(role)
            out.append(rec)
            lp = rec["global_load_pattern"]
            sp = rec["global_store_pattern"]
            by_load[lp] = by_load.get(lp, 0) + 1
            by_store[sp] = by_store.get(sp, 0) + 1
            by_role[role] = by_role.get(role, 0) + 1
            kv = rec.get("kv_layout")
            if kv:
                by_kv[kv] = by_kv.get(kv, 0) + 1
            if rec["lds_xor_swizzle"]:
                xor_cnt += 1
            if rec["weight_preshuffle"]:
                preshuffle_cnt += 1
            if rec["confidence"] == "source_verified":
                sv_cnt += 1
            else:
                dh_cnt += 1

    return {
        "schema": "hsim.memory_patterns.v1",
        "count": len(out),
        "summary": {
            "total_indexed_kernels": len(entries or []),
            "emitted_entries": len(out),
            "roles_covered": len(by_role),
            "by_load_pattern": by_load,
            "by_store_pattern": by_store,
            "by_kv_layout": by_kv,
            "by_role": by_role,
            "lds_xor_swizzle_count": xor_cnt,
            "weight_preshuffle_count": preshuffle_cnt,
            "source_verified_count": sv_cnt,
            "disasm_heuristic_count": dh_cnt,
        },
        "entries": out,
    }


def _v2_safe_eval_int_or_list_ast(node, env, max_len=4096):
    """Safely evaluate integer / list-of-int AST literals without eval()."""
    if isinstance(node, _v2_ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return int(node.value)
        return None
    if isinstance(node, _v2_ast.Name):
        return env.get(node.id)
    if isinstance(node, _v2_ast.UnaryOp) and isinstance(node.op, _v2_ast.USub):
        v = _v2_safe_eval_int_or_list_ast(node.operand, env, max_len=max_len)
        return -v if isinstance(v, int) else None
    if isinstance(node, _v2_ast.UnaryOp) and isinstance(node.op, _v2_ast.UAdd):
        v = _v2_safe_eval_int_or_list_ast(node.operand, env, max_len=max_len)
        return v if isinstance(v, int) else None
    if isinstance(node, (_v2_ast.List, _v2_ast.Tuple)):
        out = []
        for el in node.elts:
            v = _v2_safe_eval_int_or_list_ast(el, env, max_len=max_len)
            if not isinstance(v, int):
                return None
            out.append(v)
            if len(out) > max_len:
                return None
        return out
    if isinstance(node, _v2_ast.BinOp):
        lv = _v2_safe_eval_int_or_list_ast(node.left, env, max_len=max_len)
        rv = _v2_safe_eval_int_or_list_ast(node.right, env, max_len=max_len)
        if isinstance(node.op, _v2_ast.Add):
            if isinstance(lv, int) and isinstance(rv, int):
                return lv + rv
            if isinstance(lv, list) and isinstance(rv, list) and len(lv) + len(rv) <= max_len:
                return lv + rv
        elif isinstance(node.op, _v2_ast.Sub) and isinstance(lv, int) and isinstance(rv, int):
            return lv - rv
        elif isinstance(node.op, _v2_ast.Mult) and isinstance(lv, int) and isinstance(rv, int):
            return lv * rv
        elif isinstance(node.op, _v2_ast.FloorDiv) and isinstance(lv, int) and isinstance(rv, int) and rv != 0:
            return lv // rv
        return None
    if isinstance(node, _v2_ast.Call) and isinstance(node.func, _v2_ast.Name):
        fn = node.func.id
        if fn == "list" and len(node.args) == 1:
            return _v2_safe_eval_int_or_list_ast(node.args[0], env, max_len=max_len)
        if fn == "range" and 1 <= len(node.args) <= 3:
            rargs = []
            for a in node.args:
                av = _v2_safe_eval_int_or_list_ast(a, env, max_len=max_len)
                if not isinstance(av, int):
                    return None
                rargs.append(av)
            try:
                r = range(*rargs)
            except ValueError:
                return None
            if len(r) > max_len:
                return None
            return list(r)
        if fn == "sorted" and len(node.args) == 1:
            sv = _v2_safe_eval_int_or_list_ast(node.args[0], env, max_len=max_len)
            return sorted(sv) if isinstance(sv, list) else None
    return None


def extract_graph_capture_and_jit(sglang_src):
    """Extract HIP/CUDA graph capture buckets, fusion passes, and JIT inventory (zero eval())."""
    default_fusions = {
        "fused_qkv_a_proj_with_mqa": False,
        "fused_decode_mla": False,
        "fused_mla_rope": False,
        "aiter_allreduce_fusion": False,
    }
    target_files = (
        "cuda_graph_runner.py",
        "model_executor/cuda_graph_runner.py",
        "model_executor/runner/base_cuda_graph_runner.py",
        "model_executor/runner/decode_cuda_graph_runner.py",
        "arg_groups/cuda_graph_hook.py",
        "arg_groups/fields/exec_.py",
        "server_args.py",
        "models/deepseek_v2.py",
        "models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_rocm.py",
    )
    texts = _v2_read_source_targets(sglang_src, target_files)
    if not texts:
        return {
            "capture_mode": "unknown",
            "capture_buckets": [],
            "pad_strategy": "none",
            "replay_launch_overhead_cyc": None,
            "eager_fallback_launch_overhead_cyc": None,
            "fusion_passes": dict(default_fusions),
            "jit_inventory": [],
            "source_available": False,
            "source_files": [],
        }

    bucket_var_tokens = (
        "capture_bs",
        "cuda_graph_bs",
        "batch_sizes_to_capture",
        "cudagraph_capture_sizes",
        "capture_sizes",
        "default_bs",
    )
    capture_buckets = []
    capture_mode = ""
    pad_strategy = ""
    fusions = dict(default_fusions)
    jit_inventory = []
    seen_jit = set()

    for rel, code in sorted(texts.items()):
        if "fused_qkv_a_proj_with_mqa" in code:
            fusions["fused_qkv_a_proj_with_mqa"] = True
        if "SGLANG_ROCM_FUSED_DECODE_MLA" in code or "fused_decode_mla" in code:
            fusions["fused_decode_mla"] = True
        if "SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION" in code or "forward_absorb_fused_mla_rope" in code:
            fusions["fused_mla_rope"] = True
        if _v2_re.search(r"enable_aiter_allreduce_fusion\s*(?::\s*[^=]+)?=\s*True", code):
            fusions["aiter_allreduce_fusion"] = True

        low = code.lower()
        if not pad_strategy:
            if "pad_to_next_bucket" in low or "bisect_left" in low or "cuda_graph_bs" in low or "capture_bs" in low:
                pad_strategy = "pad_to_next_bucket"
            elif "pad_to_multiple" in low:
                pad_strategy = "pad_to_multiple"

        try:
            tree = _v2_ast.parse(code, filename=rel)
        except SyntaxError:
            continue

        env = {}
        ast_capture_mode = ""
        fn_body_ids = set()
        for n_fn in _v2_ast.walk(tree):
            if isinstance(n_fn, _v2_ast.FunctionDef):
                for ch in _v2_ast.walk(n_fn):
                    if ch is not n_fn:
                        fn_body_ids.add(id(ch))

        for node in _v2_ast.walk(tree):
            target_name = ""
            value_node = None
            if isinstance(node, _v2_ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if isinstance(tgt, _v2_ast.Name):
                    target_name = tgt.id
                    value_node = node.value
                elif isinstance(tgt, _v2_ast.Attribute):
                    target_name = tgt.attr
                    value_node = node.value
            elif isinstance(node, _v2_ast.AnnAssign) and node.value is not None:
                tgt = node.target
                if isinstance(tgt, _v2_ast.Name):
                    target_name = tgt.id
                    value_node = node.value
                elif isinstance(tgt, _v2_ast.Attribute):
                    target_name = tgt.attr
                    value_node = node.value
            elif isinstance(node, _v2_ast.AugAssign) and isinstance(node.op, _v2_ast.Add) and id(node) not in fn_body_ids:
                tgt = node.target
                nm = tgt.id if isinstance(tgt, _v2_ast.Name) else (tgt.attr if isinstance(tgt, _v2_ast.Attribute) else "")
                if nm and nm in env:
                    rhs = _v2_safe_eval_int_or_list_ast(node.value, env)
                    if isinstance(env[nm], list) and isinstance(rhs, list):
                        merged = env[nm] + rhs
                        if len(merged) <= 4096:
                            env[nm] = merged
                            if any(tok in nm.lower() for tok in bucket_var_tokens):
                                capture_buckets.extend(x for x in merged if x > 0)

            if target_name and value_node is not None and id(node) not in fn_body_ids:
                val = _v2_safe_eval_int_or_list_ast(value_node, env)
                if val is not None:
                    env[target_name] = val
                    if isinstance(val, list) and any(tok in target_name.lower() for tok in bucket_var_tokens):
                        is_dense = len(val) > 32 and val == list(range(val[0], val[0] + len(val)))
                        if not is_dense:
                            capture_buckets.extend(x for x in val if x > 0)
                if not ast_capture_mode and "capture_mode" in target_name.lower():
                    if isinstance(value_node, _v2_ast.Constant) and isinstance(value_node.value, str):
                        cand = value_node.value.strip().lower()
                        if cand in ("full_decode_only", "piecewise", "breakable", "none", "full"):
                            ast_capture_mode = cand
            elif target_name and value_node is not None and "capture_mode" in target_name.lower() and not ast_capture_mode:
                if isinstance(value_node, _v2_ast.Constant) and isinstance(value_node.value, str):
                    cand = value_node.value.strip().lower()
                    if cand in ("full_decode_only", "piecewise", "breakable", "none", "full"):
                        ast_capture_mode = cand

            if isinstance(node, _v2_ast.FunctionDef):
                fn_low = node.name.lower()
                if any(tok in fn_low for tok in ("capture_bs", "batch_sizes_to_capture", "decode_cuda_graph_batch_sizes")):
                    fn_env = dict(env)
                    defaults = node.args.defaults
                    args_tail = node.args.args[-len(defaults):] if defaults else []
                    for default_arg, arg_node in zip(defaults, args_tail):
                        dv = _v2_safe_eval_int_or_list_ast(default_arg, fn_env)
                        if dv is not None:
                            fn_env[arg_node.arg] = dv
                    fn_env.setdefault("max_bs", 512)
                    for stmt in _v2_ast.walk(node):
                        if isinstance(stmt, _v2_ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], _v2_ast.Name):
                            nm = stmt.targets[0].id
                            is_unpadded_range = (
                                isinstance(stmt.value, _v2_ast.Call)
                                and isinstance(stmt.value.func, _v2_ast.Name)
                                and stmt.value.func.id == "list"
                                and len(stmt.value.args) == 1
                                and isinstance(stmt.value.args[0], _v2_ast.Call)
                                and isinstance(stmt.value.args[0].func, _v2_ast.Name)
                                and stmt.value.args[0].func.id == "range"
                                and len(stmt.value.args[0].args) == 2
                            )
                            sv = None if is_unpadded_range else _v2_safe_eval_int_or_list_ast(stmt.value, fn_env)
                            if sv is not None:
                                fn_env[nm] = sv
                                if isinstance(sv, list) and any(tok in nm.lower() for tok in bucket_var_tokens):
                                    is_dense = len(sv) > 32 and sv == list(range(sv[0], sv[0] + len(sv)))
                                    if not is_dense and "spec" not in _v2_ast.dump(stmt.value).lower():
                                        capture_buckets.extend(x for x in sv if x > 0)
                        elif isinstance(stmt, _v2_ast.AugAssign) and isinstance(stmt.op, _v2_ast.Add) and isinstance(stmt.target, _v2_ast.Name):
                            rhs = _v2_safe_eval_int_or_list_ast(stmt.value, fn_env)
                            lhs = fn_env.get(stmt.target.id)
                            if isinstance(lhs, list) and isinstance(rhs, list):
                                fn_env[stmt.target.id] = lhs + rhs
                        elif isinstance(stmt, _v2_ast.Return) and stmt.value is not None:
                            rv = _v2_safe_eval_int_or_list_ast(stmt.value, fn_env)
                            if isinstance(rv, list) and rv:
                                is_dense = len(rv) > 32 and rv == list(range(rv[0], rv[0] + len(rv)))
                                if not is_dense:
                                    capture_buckets.extend(x for x in rv if x > 0)

                for dec in node.decorator_list:
                    dec_txt = ""
                    if isinstance(dec, _v2_ast.Attribute):
                        dec_txt = f"{getattr(dec.value, 'id', '')}.{dec.attr}"
                    elif isinstance(dec, _v2_ast.Call) and isinstance(dec.func, _v2_ast.Attribute):
                        dec_txt = f"{getattr(dec.func.value, 'id', '')}.{dec.func.attr}"
                    elif isinstance(dec, _v2_ast.Name):
                        dec_txt = dec.id
                    if dec_txt in ("triton.jit", "tl.jit", "torch.compile", "jit"):
                        key = (rel, node.name, dec_txt)
                        if key not in seen_jit:
                            seen_jit.add(key)
                            jit_inventory.append({
                                "kind": dec_txt,
                                "name": node.name,
                                "file": rel,
                                "line": int(getattr(node, "lineno", 0)),
                            })

            if isinstance(node, _v2_ast.Call):
                call_txt = ""
                if isinstance(node.func, _v2_ast.Attribute):
                    call_txt = f"{getattr(node.func.value, 'id', '')}.{node.func.attr}"
                elif isinstance(node.func, _v2_ast.Name):
                    call_txt = node.func.id
                if call_txt in ("torch.compile", "load_inline"):
                    ln = int(getattr(node, "lineno", 0))
                    key = (rel, call_txt, ln)
                    if key not in seen_jit:
                        seen_jit.add(key)
                        jit_inventory.append({
                            "kind": call_txt,
                            "name": call_txt,
                            "file": rel,
                            "line": ln,
                        })

        if ast_capture_mode and not capture_mode:
            capture_mode = ast_capture_mode
        elif not capture_mode:
            if "full_decode_only" in code:
                capture_mode = "full_decode_only"
            elif "piecewise" in code and "cuda_graph_hook" in rel:
                capture_mode = "piecewise"
            elif "breakable" in code and "cuda_graph" in rel and "not implemented" not in low:
                capture_mode = "breakable"

    # Enrich jit_inventory with bounded @triton.jit / load_inline scan across sglang_srt/
    _disagg_unused, extra_jit = _v2_scan_disagg_and_jit(sglang_src, jit_limit=160)
    for item in extra_jit:
        key = (item["file"], item["name"], item["kind"])
        if key not in seen_jit:
            seen_jit.add(key)
            jit_inventory.append(item)
            if len(jit_inventory) >= 200:
                break

    buckets = sorted({int(b) for b in capture_buckets if isinstance(b, int) and b > 0})
    if not capture_mode:
        capture_mode = "full_decode_only" if buckets else "unknown"
    if not pad_strategy:
        pad_strategy = "pad_to_next_bucket" if buckets else "none"

    return {
        "capture_mode": capture_mode,
        "capture_buckets": buckets,
        "pad_strategy": pad_strategy,
        "replay_launch_overhead_cyc": None,
        "eager_fallback_launch_overhead_cyc": None,
        "fusion_passes": fusions,
        "jit_inventory": jit_inventory,
        "source_available": True,
        "source_files": sorted(texts.keys()),
    }


def _v2_kahn_dag_acyclic(nodes):
    """Verify DAG acyclicity over program-order stream edges and event wait/record edges using Kahn topo-sort."""
    n = len(nodes)
    if n <= 1:
        return True
    id_to_idx = {}
    rec_owner = {}
    last_on_stream = {}
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    edges_seen = set()

    def _add_edge(u, v):
        if u == v or (u, v) in edges_seen:
            return
        edges_seen.add((u, v))
        adj[u].append(v)
        indeg[v] += 1

    for i, node in enumerate(nodes):
        kid = str(node.get("kernel_id") or f"n{i}")
        id_to_idx[kid] = i
        stream = str(node.get("stream") or "main")
        if stream in last_on_stream:
            _add_edge(last_on_stream[stream], i)
        last_on_stream[stream] = i
        for ev in (node.get("record_events") or []):
            evs = str(ev)
            if evs not in rec_owner:
                rec_owner[evs] = i

    for i, node in enumerate(nodes):
        for ev in (node.get("wait_events") or []):
            evs = str(ev)
            if evs in rec_owner:
                _add_edge(rec_owner[evs], i)

    q = _v2_deque(i for i in range(n) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == n


def extract_stream_event_graph(sglang_src, comm_inventory=None):
    """Statically extract hsim.stream_event_graph.v1 DAG from SGLang dirs or tarballs."""
    target_files = (
        "layers/moe/token_dispatcher/moriep.py",
        "models/deepseek_v2.py",
        "batch_overlap/two_batch_overlap.py",
        "batch_overlap/single_batch_overlap.py",
    )
    texts = _v2_read_source_targets(sglang_src, target_files)
    disagg_info, _jit_unused = _v2_scan_disagg_and_jit(sglang_src, jit_limit=0)

    evidence = {}
    alt_stream_hits = 0
    comm_stream_hits = 0
    tbo_hits = 0
    sbo_hits = 0
    event_sync_hits = 0

    for rel, code in sorted(texts.items()):
        c_alt = len(_v2_re.findall(r"\balt_stream\b", code))
        c_comm = len(_v2_re.findall(r"\b_?comm_stream\b", code))
        c_tbo = len(_v2_re.findall(r"\b(?:tbo|two_batch_overlap)\b", code, _v2_re.I))
        c_sbo = len(_v2_re.findall(r"\b(?:sbo|single_batch_overlap)\b", code, _v2_re.I))
        c_ev = len(_v2_re.findall(r"\b(?:wait_event|record_event|wait_stream)\b", code))
        alt_stream_hits += c_alt
        comm_stream_hits += c_comm
        tbo_hits += c_tbo
        sbo_hits += c_sbo
        event_sync_hits += c_ev
        evidence[rel] = {
            "alt_stream": c_alt,
            "comm_stream": c_comm,
            "tbo": c_tbo,
            "sbo": c_sbo,
            "event_sync": c_ev,
        }

    shared_expert_alt_stream = alt_stream_hits > 0
    comm_stream_present = comm_stream_hits > 0 or bool(
        isinstance(comm_inventory, dict)
        and any(
            isinstance(c, dict) and str(c.get("form") or "absent") != "absent"
            for c in (comm_inventory.get("components") or [])
        )
    )
    tbo_enabled = tbo_hits > 0
    sbo_enabled = sbo_hits > 0
    pd_kv_layer_push = bool(disagg_info["layer_push_hits"] > 0 or (disagg_info["kv_xfer_hits"] > 0 and disagg_info["stream_hits"] > 0))

    if not texts and disagg_info["files_scanned"] == 0:
        return {
            "schema": "hsim.stream_event_graph.v1",
            "source": "static_source_unavailable",
            "streams": [{"name": "main", "priority": 0}],
            "nodes": [
                {
                    "kernel_id": "qkv_mla_attn",
                    "stream": "main",
                    "role": "compute",
                    "wait_events": [],
                    "record_events": [],
                    "vc": "lat",
                },
                {
                    "kernel_id": "moe_fmoe",
                    "stream": "main",
                    "role": "compute",
                    "wait_events": [],
                    "record_events": [],
                    "vc": "lat",
                },
            ],
            "overlap_summary": {
                "shared_expert_alt_stream": False,
                "tbo_enabled": False,
                "sbo_enabled": False,
                "pd_kv_layer_push": False,
            },
            "concurrent_pairs": [],
            "dag_acyclic": True,
            "static_evidence": {"files": {}, "disaggregation": disagg_info},
        }

    stream_priorities = {"main": 0}
    if comm_stream_present or shared_expert_alt_stream or tbo_enabled or sbo_enabled:
        stream_priorities["comm"] = -1
    if shared_expert_alt_stream:
        stream_priorities["alt_shared"] = 0
    if pd_kv_layer_push:
        stream_priorities["kv_xfer"] = 1

    nodes = []
    concurrent_pairs = []

    if tbo_enabled:
        tbo_nodes = [
            {"kernel_id": "tbo_mb0_qkv_attn", "stream": "main", "role": "compute", "wait_events": [], "record_events": ["ev_tbo_mb0_attn_done"], "vc": "lat", "launch_context": "tbo_microbatch_0"},
            {"kernel_id": "tbo_mb0_dispatch", "stream": "comm", "role": "comm", "wait_events": ["ev_tbo_mb0_attn_done"], "record_events": ["ev_tbo_mb0_disp_done"], "vc": "lat", "launch_context": "tbo_microbatch_0"},
            {"kernel_id": "tbo_mb1_qkv_attn", "stream": "main", "role": "compute", "wait_events": [], "record_events": ["ev_tbo_mb1_attn_done"], "vc": "lat", "launch_context": "tbo_microbatch_1"},
            {"kernel_id": "tbo_mb0_fmoe", "stream": "main", "role": "compute", "wait_events": ["ev_tbo_mb0_disp_done"], "record_events": ["ev_tbo_mb0_moe_done"], "vc": "lat", "launch_context": "tbo_microbatch_0"},
            {"kernel_id": "tbo_mb1_dispatch", "stream": "comm", "role": "comm", "wait_events": ["ev_tbo_mb1_attn_done"], "record_events": ["ev_tbo_mb1_disp_done"], "vc": "lat", "launch_context": "tbo_microbatch_1"},
            {"kernel_id": "tbo_mb0_combine", "stream": "comm", "role": "comm", "wait_events": ["ev_tbo_mb0_moe_done"], "record_events": ["ev_tbo_mb0_comb_done"], "vc": "lat", "launch_context": "tbo_microbatch_0"},
            {"kernel_id": "tbo_mb1_fmoe", "stream": "main", "role": "compute", "wait_events": ["ev_tbo_mb1_disp_done"], "record_events": ["ev_tbo_mb1_moe_done"], "vc": "lat", "launch_context": "tbo_microbatch_1"},
            {"kernel_id": "tbo_mb1_combine", "stream": "comm", "role": "comm", "wait_events": ["ev_tbo_mb1_moe_done"], "record_events": ["ev_tbo_mb1_comb_done"], "vc": "lat", "launch_context": "tbo_microbatch_1"},
        ]
        if shared_expert_alt_stream:
            tbo_nodes[0]["record_events"].append("ev_shared_start")
            tbo_nodes.append({"kernel_id": "shared_expert_mlp", "stream": "alt_shared", "role": "compute", "wait_events": ["ev_shared_start"], "record_events": ["ev_shared_done"], "vc": "lat", "launch_context": "alt_shared"})
            concurrent_pairs.append({"a": "shared_expert_mlp", "stream_a": "alt_shared", "b": "tbo_mb0_dispatch", "stream_b": "comm", "reason": "shared_expert_alt_stream"})
        if pd_kv_layer_push:
            tbo_nodes[0]["record_events"].append("ev_kv_ready_L")
            tbo_nodes.append({"kernel_id": "kv_push_sdma", "stream": "kv_xfer", "role": "comm", "wait_events": ["ev_kv_ready_L"], "record_events": ["ev_kv_done_L"], "vc": "bulk", "launch_context": "pd_kv_xfer"})
            concurrent_pairs.append({"a": "kv_push_sdma", "stream_a": "kv_xfer", "b": "tbo_mb0_fmoe", "stream_b": "main", "reason": "pd_kv_layer_push"})
        end_waits = ["ev_tbo_mb0_comb_done", "ev_tbo_mb1_comb_done"]
        if shared_expert_alt_stream:
            end_waits.append("ev_shared_done")
        tbo_nodes.append({"kernel_id": "residual_add_norm", "stream": "main", "role": "compute", "wait_events": end_waits, "record_events": [], "vc": "lat", "launch_context": ""})
        nodes = tbo_nodes
        concurrent_pairs.extend([
            {"a": "tbo_mb1_qkv_attn", "stream_a": "main", "b": "tbo_mb0_dispatch", "stream_b": "comm", "reason": "tbo_two_batch_overlap"},
            {"a": "tbo_mb0_fmoe", "stream_a": "main", "b": "tbo_mb1_dispatch", "stream_b": "comm", "reason": "tbo_two_batch_overlap"},
            {"a": "tbo_mb1_fmoe", "stream_a": "main", "b": "tbo_mb0_combine", "stream_b": "comm", "reason": "tbo_two_batch_overlap"},
        ])
    else:
        attn_node = {"kernel_id": "qkv_mla_attn", "stream": "main", "role": "compute", "wait_events": [], "record_events": [], "vc": "lat"}
        router_node = {"kernel_id": "router_topk", "stream": "main", "role": "compute", "wait_events": [], "record_events": [], "vc": "lat"}
        nodes.append(attn_node)
        if pd_kv_layer_push:
            attn_node["record_events"].append("ev_kv_ready_L")
            nodes.append({"kernel_id": "kv_push_sdma", "stream": "kv_xfer", "role": "comm", "wait_events": ["ev_kv_ready_L"], "record_events": ["ev_kv_done_L"], "vc": "bulk", "launch_context": "pd_kv_xfer"})
        nodes.append(router_node)
        use_comm = comm_stream_present or shared_expert_alt_stream or sbo_enabled
        if use_comm:
            router_node["record_events"].append("ev_route_done")
        if shared_expert_alt_stream:
            router_node["record_events"].append("ev_shared_start")
        if use_comm:
            nodes.append({"kernel_id": "moe_dispatch", "stream": "comm", "role": "comm", "wait_events": ["ev_route_done"], "record_events": ["ev_disp_done"], "vc": "lat"})
        if shared_expert_alt_stream:
            nodes.append({"kernel_id": "shared_expert_mlp", "stream": "alt_shared", "role": "compute", "wait_events": ["ev_shared_start"], "record_events": ["ev_shared_done"], "vc": "lat"})
        nodes.append({"kernel_id": "moe_fmoe", "stream": "main", "role": "compute", "wait_events": ["ev_disp_done"] if use_comm else [], "record_events": ["ev_moe_done"] if use_comm else [], "vc": "lat"})
        res_waits = []
        if use_comm:
            nodes.append({"kernel_id": "moe_combine", "stream": "comm", "role": "comm", "wait_events": ["ev_moe_done"], "record_events": ["ev_comb_done"], "vc": "lat"})
            res_waits.append("ev_comb_done")
        if shared_expert_alt_stream:
            res_waits.append("ev_shared_done")
        nodes.append({"kernel_id": "residual_add_norm", "stream": "main", "role": "compute", "wait_events": res_waits, "record_events": [], "vc": "lat"})
        if shared_expert_alt_stream:
            if use_comm:
                concurrent_pairs.append({"a": "shared_expert_mlp", "stream_a": "alt_shared", "b": "moe_dispatch", "stream_b": "comm", "reason": "shared_expert_alt_stream"})
            concurrent_pairs.append({"a": "shared_expert_mlp", "stream_a": "alt_shared", "b": "moe_fmoe", "stream_b": "main", "reason": "shared_expert_alt_stream"})
            if use_comm:
                concurrent_pairs.append({"a": "shared_expert_mlp", "stream_a": "alt_shared", "b": "moe_combine", "stream_b": "comm", "reason": "shared_expert_alt_stream"})
        if pd_kv_layer_push:
            concurrent_pairs.append({"a": "kv_push_sdma", "stream_a": "kv_xfer", "b": "router_topk", "stream_b": "main", "reason": "pd_kv_layer_push"})
            concurrent_pairs.append({"a": "kv_push_sdma", "stream_a": "kv_xfer", "b": "moe_fmoe", "stream_b": "main", "reason": "pd_kv_layer_push"})

    is_acyclic = _v2_kahn_dag_acyclic(nodes)
    streams = [{"name": s_name, "priority": int(prio)} for s_name, prio in stream_priorities.items()]
    return {
        "schema": "hsim.stream_event_graph.v1",
        "source": "static_source_stream_scan",
        "streams": streams,
        "nodes": nodes,
        "overlap_summary": {
            "shared_expert_alt_stream": bool(shared_expert_alt_stream),
            "tbo_enabled": bool(tbo_enabled),
            "sbo_enabled": bool(sbo_enabled),
            "pd_kv_layer_push": bool(pd_kv_layer_push),
        },
        "concurrent_pairs": concurrent_pairs,
        "dag_acyclic": bool(is_acyclic),
        "static_evidence": {
            "files": evidence,
            "disaggregation": disagg_info,
            "totals": {
                "alt_stream": alt_stream_hits,
                "comm_stream": comm_stream_hits,
                "tbo": tbo_hits,
                "sbo": sbo_hits,
                "event_sync": event_sync_hits,
            },
        },
    }
'''

_CATALOG_V2_NS: Dict[str, Any] = {}
exec(compile(_CATALOG_V2_HELPER_PY, "<hsim_catalog_v2_helper>", "exec"), _CATALOG_V2_NS)


def extract_memory_topology(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["extract_memory_topology"](*args, **kwargs)


def extract_comm_micro_mechanisms(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["extract_comm_micro_mechanisms"](*args, **kwargs)


def build_extraction_disclosures(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["build_extraction_disclosures"](*args, **kwargs)


def extract_kernel_geometry_v2(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["extract_kernel_geometry_v2"](*args, **kwargs)


def extract_memory_patterns(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["extract_memory_patterns"](*args, **kwargs)


def extract_graph_capture_and_jit(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["extract_graph_capture_and_jit"](*args, **kwargs)


def extract_stream_event_graph(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return _CATALOG_V2_NS["extract_stream_event_graph"](*args, **kwargs)


# ---------------------------------------------------------------------------
# Embedded zero-dependency L3/L4 dry-run framework probe helper (stdlib only)
# Produces dryrun/{runtime_probe,framework_profile,deepseek_exec_info,dryrun_pack}.json
# matching HeteroSim's `modules/framework_graph/src/pipeline.py` loader schema.
# ---------------------------------------------------------------------------
_DRYRUN_L3_HELPER_PY = r'''
import ast
import os

_DRYRUN_ENV_PREFIXES = (
    "SGLANG_", "VLLM_", "AITER_", "MORI_", "ROCM_", "HIP_",
    "RCCL_", "NCCL_", "TORCH_", "TRITON_", "HSA_",
)
_DRYRUN_GPU_MEM_GB = {"mi300x": 192, "mi325x": 256, "mi350x": 288, "mi355x": 288}


def _dr_filter_env(env_dict):
    out = {}
    for k, v in (env_dict or {}).items():
        ks = str(k)
        if any(ks.startswith(p) for p in _DRYRUN_ENV_PREFIXES):
            out[ks] = str(v)
    return out


def _dr_read_text(path):
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def _dr_parse_launch_cmd(launch_cmd):
    import shlex as _shlex
    flags = {}
    inline_env = {}
    if not launch_cmd or not str(launch_cmd).strip():
        return flags, inline_env
    try:
        tokens = _shlex.split(str(launch_cmd))
    except Exception:
        tokens = str(launch_cmd).split()
    bool_flags = {
        "--enable-dp-attention": ("enable_dp_attention", True),
        "--enable-two-batch-overlap": ("tbo_enabled", True),
        "--disable-cuda-graph": ("disable_cuda_graph", True),
        "--disable-cuda-graph-padding": ("disable_cuda_graph_padding", True),
        "--disable-prefill-cuda-graph": ("disable_prefill_cuda_graph", True),
        "--enable-torch-compile": ("enable_torch_compile", True),
        "--enable-eplb": ("eplb_enabled", True),
        "--disable-radix-cache": ("prefix_cache_enabled", False),
        "--disable-prefix-caching": ("prefix_cache_enabled", False),
        "--enable-mixed-chunk": ("enable_mixed_chunk", True),
        "--enable-chunked-prefill": ("enable_mixed_chunk", True),
        "--disable-overlap-schedule": ("overlap_scheduler", False),
    }
    int_flags = {
        "--tp-size": "tp_size",
        "--tensor-parallel-size": "tp_size",
        "--dp-size": "dp_size",
        "--data-parallel-size": "dp_size",
        "--ep-size": "ep_size",
        "--pp-size": "pp_size",
        "--pipeline-parallel-size": "pp_size",
        "--page-size": "page_size",
        "--block-size": "kv_block_size",
        "--chunked-prefill-size": "chunked_prefill_size",
        "--max-num-batched-tokens": "chunked_prefill_size",
        "--max-prefill-tokens": "max_prefill_tokens",
        "--max-running-requests": "max_running_requests",
        "--max-num-seqs": "max_running_requests",
        "--cuda-graph-max-bs": "cuda_graph_max_bs",
        "--cuda-graph-max-bs-decode": "cuda_graph_max_bs_decode",
        "--eplb-num-redundant-experts": "eplb_num_redundant_experts",
        "--speculative-num-steps": "spec_num_steps",
        "--speculative-eagle-topk": "spec_eagle_topk",
        "--speculative-num-draft-tokens": "spec_num_draft_tokens",
    }
    float_flags = {
        "--mem-fraction-static": "gpu_mem_utilization",
        "--gpu-memory-utilization": "gpu_mem_utilization",
    }
    str_flags = {
        "--moe-a2a-backend": "moe_a2a_backend",
        "--kv-cache-dtype": "kv_cache_dtype",
        "--quantization": "quantization",
        "--speculative-algorithm": "spec_algorithm",
        "--dp-lb-policy": "dp_lb_policy",
        "--load-balance-method": "dp_lb_policy",
    }
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if "=" in tok and not tok.startswith("-"):
            ek, ev = tok.split("=", 1)
            if ek and all(ch.isupper() or ch.isdigit() or ch == "_" for ch in ek):
                if any(ek.startswith(p) for p in _DRYRUN_ENV_PREFIXES):
                    inline_env[ek] = ev
            i += 1
            continue
        if "=" in tok and tok.startswith("--"):
            k, v = tok.split("=", 1)
        else:
            k, v = tok, None
        if k in bool_flags:
            fk, fv = bool_flags[k]
            flags[fk] = fv
            i += 1
            continue
        if k in int_flags:
            val = v if v is not None else (tokens[i + 1] if i + 1 < len(tokens) else None)
            if val is not None:
                try:
                    flags[int_flags[k]] = int(val)
                except ValueError:
                    pass
                i += 1 if v is not None else 2
                continue
        if k in float_flags:
            val = v if v is not None else (tokens[i + 1] if i + 1 < len(tokens) else None)
            if val is not None:
                try:
                    flags[float_flags[k]] = float(val)
                except ValueError:
                    pass
                i += 1 if v is not None else 2
                continue
        if k in str_flags:
            val = v if v is not None else (tokens[i + 1] if i + 1 < len(tokens) else None)
            if val is not None:
                flags[str_flags[k]] = str(val).strip().lower()
                i += 1 if v is not None else 2
                continue
        i += 1
    return flags, inline_env


def _dr_gen_decode_buckets(max_bs, speculative=False, disable_padding=False):
    max_bs = max(1, int(max_bs))
    if disable_padding:
        return [1]
    bs = [1, 2, 4]
    if max_bs >= 8:
        bs.append(8)
    for b in range(16, min(max_bs, 160) + 1, 8):
        bs.append(b)
    for b in range(176, max_bs + 1, 16):
        bs.append(b)
    if speculative:
        for extra in (12, 20, 28):
            if extra <= max_bs and extra not in bs:
                bs.append(extra)
    return sorted({b for b in bs if b <= max_bs})


def _dr_infer_gpu_mem_gb(target_arch, model_spec):
    a = str(target_arch or "").lower()
    if "950" in a or "355" in a or "350" in a:
        return 288
    if "325" in a:
        return 256
    return _DRYRUN_GPU_MEM_GB.get(str((model_spec or {}).get("gpu") or "mi300x").lower(), 192)


_DR_NOISE_CALLS = {
    "len", "int", "float", "bool", "str", "list", "dict", "set", "tuple", "min", "max", "sum",
    "range", "enumerate", "zip", "sorted", "isinstance", "issubclass", "hasattr", "getattr",
    "setattr", "super", "print", "type", "abs", "round", "any", "all", "next", "iter", "repr",
    "__import__", "id", "eval", "exec",
}

_DR_PLAN_SPECS = {
    "models/deepseek_v2.py": {
        "DeepseekV2DecoderLayer": ["forward"],
        "DeepseekV2AttentionMLA": [
            "forward", "forward_prepare", "forward_core", "prepare_qkv_latent",
            "forward_absorb_fused_mla_rope_prepare", "forward_absorb_fused_mla_rope_core",
            "forward_absorb_rocm_prepare", "forward_absorb_rocm_core",
            "forward_normal_rocm_prepare", "forward_normal_rocm_core",
            "forward_normal_one_shot_rocm_prepare", "forward_normal_one_shot_rocm_core",
            "forward_absorb_prepare", "forward_absorb_core",
        ],
        "DeepseekV2MoE": [
            "forward", "forward_normal", "forward_normal_dual_stream", "forward_deepep",
            "op_gate", "op_select_experts", "op_dispatch_a", "op_dispatch_b", "op_experts",
            "op_combine_a", "op_combine_b", "op_shared_experts", "op_output",
        ],
        "DeepseekV2MLP": ["forward"],
        "MoEGate": ["forward"],
        "DeepseekV2Model": ["forward"],
        "DeepseekV2ForCausalLM": ["forward"],
    },
    "models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_rocm.py": {
        "DeepseekMLAFusedRopeRocmForwardMixin": [
            "forward_absorb_fused_mla_rope_prepare", "forward_absorb_fused_mla_rope_core",
        ],
    },
    "models/deepseek_common/attention_forward_methods/forward_mha_rocm.py": {
        "DeepseekMHARocmForwardMixin": [
            "forward_normal_rocm_prepare", "forward_normal_one_shot_rocm_prepare",
            "_set_mla_kv_buffer_rocm",
        ],
    },
    "models/deepseek_common/attention_forward_methods/forward_mha.py": {
        "DeepseekMHAForwardMixin": ["forward_normal_core"],
    },
    "models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": {
        "DeepseekMLARocmForwardMixin": ["forward_absorb_rocm_prepare", "forward_absorb_rocm_core"],
    },
    "layers/communicator.py": {
        "LayerCommunicator": ["prepare_attn", "prepare_mlp", "postprocess_layer"],
    },
    "layers/moe/mega_moe.py": {"__module__": ["forward_mega_moe", "_run_mega_routed"]},
    "models/deepseek_nextn.py": {
        "DeepseekModelNextN": ["forward"],
        "DeepseekV3ForCausalLMNextN": ["forward"],
    },
}


def _dr_dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dr_dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _dr_dotted(node.func)
    if isinstance(node, ast.Subscript):
        return _dr_dotted(node.value)
    return ""


def _dr_func_calls(fn):
    calls = []
    for n in sorted((x for x in ast.walk(fn) if isinstance(x, ast.Call)),
                    key=lambda x: (getattr(x, "lineno", 0), getattr(x, "col_offset", 0))):
        d = _dr_dotted(n.func)
        if not d:
            continue
        if "." not in d and d in _DR_NOISE_CALLS:
            continue
        calls.append({"call": d, "line": int(getattr(n, "lineno", 0))})
    return calls


def _dr_extract_call_plans(srt_dir):
    """Extract image-source forward call plans (class/method -> ordered calls + line)."""
    out = {"call_plans": {}, "call_plan_files": {}, "files": []}
    if not srt_dir or not os.path.isdir(srt_dir):
        return out
    for rel, cls_map in _DR_PLAN_SPECS.items():
        p = os.path.join(srt_dir, rel)
        if not os.path.isfile(p):
            continue
        txt = _dr_read_text(p)
        if not txt:
            continue
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            continue
        out["files"].append(rel)
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for cname, mnames in cls_map.items():
            if cname == "__module__":
                for mname in mnames:
                    fn = funcs.get(mname)
                    if fn is not None:
                        key = "module." + mname
                        out["call_plans"][key] = _dr_func_calls(fn)
                        out["call_plan_files"][key] = rel
                continue
            node = classes.get(cname)
            if node is None:
                continue
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in mnames:
                    key = cname + "." + fn.name
                    out["call_plans"][key] = _dr_func_calls(fn)
                    out["call_plan_files"][key] = rel
    return out


def _dr_extract_sglang_srt_probe(srt_dir, sa, profile, env_vars, cmd_flags, target_arch, model_spec):
    if not srt_dir or not os.path.isdir(srt_dir):
        return None
    ds_v2 = os.path.join(srt_dir, "models", "deepseek_v2.py")
    ds_nextn = os.path.join(srt_dir, "models", "deepseek_nextn.py")
    cgc_p = os.path.join(srt_dir, "model_executor", "cuda_graph_config.py")
    hook_p = os.path.join(srt_dir, "arg_groups", "cuda_graph_hook.py")
    mem_p = os.path.join(srt_dir, "arg_groups", "memory_hook.py")
    draft_p = os.path.join(srt_dir, "speculative", "eagle_draft_cuda_graph_runner.py")

    ds_v2_txt = _dr_read_text(ds_v2)
    ds_nextn_txt = _dr_read_text(ds_nextn)
    cgc_txt = _dr_read_text(cgc_p)
    hook_txt = _dr_read_text(hook_p)
    mem_txt = _dr_read_text(mem_p)
    draft_txt = _dr_read_text(draft_p)

    # 1. Model structure classes (AST-safe)
    classes_found = {}
    if ds_v2_txt:
        try:
            tree = ast.parse(ds_v2_txt)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)][:20]
                    classes_found[node.name] = methods
        except SyntaxError:
            pass

    # 2. torch.compile effective state
    tc_eff = bool(cmd_flags.get("enable_torch_compile", profile.get("enable_torch_compile", sa.get("enable_torch_compile", False))))

    # 3. CUDA/HIP graph config (mirrors sglang_exec_probe.py)
    dp_attn = bool(cmd_flags.get("enable_dp_attention", profile.get("enable_dp_attention", sa.get("enable_dp_attention", False))))
    a2a = str(cmd_flags.get("moe_a2a_backend", profile.get("moe_a2a_backend", sa.get("moe_a2a_backend", "none"))) or "none").lower()
    eplb = bool(cmd_flags.get("eplb_enabled", profile.get("eplb_enabled", sa.get("enable_eplb", False))))
    pp_size = int(cmd_flags.get("pp_size", (model_spec or {}).get("pp_size") or sa.get("pp_size") or 1) or 1)
    tp_size = int(cmd_flags.get("tp_size", (model_spec or {}).get("tp_size") or sa.get("tp_size") or 1) or 1)
    dp_size = int(cmd_flags.get("dp_size", (model_spec or {}).get("dp_size") or sa.get("dp_size") or 1) or 1)
    disable_dec = bool(cmd_flags.get("disable_cuda_graph", sa.get("disable_cuda_graph", False)))
    disable_pf = bool(cmd_flags.get("disable_prefill_cuda_graph", sa.get("disable_prefill_cuda_graph", False)))
    disable_pad = bool(cmd_flags.get("disable_cuda_graph_padding", sa.get("disable_cuda_graph_padding", False)))

    pf_rules = [
        ("DP attention", dp_attn),
        ("full torch.compile mode", tc_eff),
        ("pipeline parallelism (pp_size > 1)", pp_size > 1),
        ("non-CUDA hardware (HIP/ROCm)", True),
        ("MoE A2A backend", a2a not in ("none", "")),
        ("expert distribution recorder", eplb),
    ]
    first_pf_rule = next((name for name, hit in pf_rules if hit), None)
    dec_backend = "disabled" if disable_dec else "full"
    pf_backend = "disabled" if (disable_pf or first_pf_rule) else "tc_piecewise"
    if dec_backend == "disabled" and pf_backend == "disabled":
        sim_gmode = "none"
    elif dec_backend != "disabled" and pf_backend == "disabled":
        sim_gmode = "full_decode_only"
    elif dec_backend == "disabled":
        sim_gmode = "piecewise"
    else:
        sim_gmode = "full_and_piecewise"

    gpu_mem_gb = _dr_infer_gpu_mem_gb(target_arch, model_spec)
    dec_max_bs = cmd_flags.get("cuda_graph_max_bs_decode", cmd_flags.get("cuda_graph_max_bs", sa.get("cuda_graph_max_bs_decode")))
    if dec_max_bs is None:
        dec_max_bs = 512 if gpu_mem_gb >= 160 else (256 if gpu_mem_gb >= 90 else 160)
        dec_max_bs_src = f"memory_hook_rule(gpu_mem={gpu_mem_gb}GiB)"
    else:
        dec_max_bs = int(dec_max_bs)
        dec_max_bs_src = "launch_cmd_or_server_args"
    spec_algo = str(cmd_flags.get("spec_algorithm", profile.get("spec_algorithm", sa.get("speculative_algorithm", "none"))) or "none").lower()
    speculative = spec_algo not in ("none", "")
    raw_buckets = _dr_gen_decode_buckets(dec_max_bs, speculative=speculative, disable_padding=disable_pad)

    attn_tp = max(1, tp_size // max(1, dp_size)) if dp_attn else max(1, tp_size)
    tbo = bool(cmd_flags.get("tbo_enabled", profile.get("tbo_enabled", sa.get("enable_two_batch_overlap", False))))
    gathered = bool(dp_attn or a2a not in ("none", ""))
    alignment = (2 if tbo else 1) * (attn_tp if gathered else 1)
    est_bs = [b for b in raw_buckets if b % max(1, alignment) == 0] or list(raw_buckets)
    draft_graph_ok = bool(speculative and "EAGLEDraftCudaGraphRunner" in draft_txt and dec_backend != "disabled")

    sim_overrides = {
        "hip_graph_mode": sim_gmode,
        "hip_graph_buckets": est_bs,
        "disable_cuda_graph_padding": disable_pad,
        "spec_draft_graph_enabled": draft_graph_ok,
        "moe_a2a_backend": a2a,
    }
    if "enable_dp_attention" in cmd_flags or "enable_dp_attention" in sa:
        sim_overrides["enable_dp_attention"] = dp_attn
    if "tbo_enabled" in cmd_flags or "enable_two_batch_overlap" in sa:
        sim_overrides["tbo_enabled"] = tbo
    if "quantization" in profile and profile["quantization"]:
        sim_overrides["quantization"] = profile["quantization"]
    if "kv_cache_dtype" in profile and profile["kv_cache_dtype"]:
        sim_overrides["kv_cache_dtype"] = profile["kv_cache_dtype"]
    if "page_size" in profile and profile["page_size"]:
        sim_overrides["page_size"] = int(profile["page_size"])
    sim_overrides["cuda_graph_max_bs"] = int(dec_max_bs)

    _src_plans = _dr_extract_call_plans(srt_dir)
    return {
        "schema": "hsim.deepseek_exec_info.v1",
        "model": str((model_spec or {}).get("model_id") or "deepseek-r1-671b"),
        "gfx_arch": str(target_arch or "gfx942"),
        "source": {"srt_root": "embedded_image_scan", "embedded_in_image_catalog": True},
        "call_plans": _src_plans.get("call_plans") or {},
        "call_plan_files": _src_plans.get("call_plan_files") or {},
        "source_files": _src_plans.get("files") or [],
        "model_structure": {
            "model_class": "DeepseekV3ForCausalLM" if "DeepseekV3ForCausalLM" in classes_found else ("DeepseekV2ForCausalLM" if "DeepseekV2ForCausalLM" in classes_found else ""),
            "classes": classes_found,
            "has_nextn": "DeepseekV3ForCausalLMNextN" in ds_nextn_txt,
        },
        "torch_compile": {"effective": {"enabled": tc_eff}},
        "cuda_graph": {
            "source_found": {"cuda_graph_config.py": bool(cgc_txt), "cuda_graph_hook.py": bool(hook_txt), "memory_hook.py": bool(mem_txt)},
            "effective": {
                "platform": "hip",
                "decode": {"backend": dec_backend},
                "prefill": {"backend": pf_backend, "first_matched_disable_rule": first_pf_rule},
            },
            "buckets": {
                "decode": {"max_bs": int(dec_max_bs), "max_bs_source": dec_max_bs_src, "count": len(raw_buckets), "bs": raw_buckets},
            },
            "runtime_filter": {"alignment": alignment, "estimated_capture_bs": est_bs},
        },
        "speculative": {
            "algorithm": spec_algo,
            "draft_graph_runner": "EAGLEDraftCudaGraphRunner" if "EAGLEDraftCudaGraphRunner" in draft_txt else "",
            "draft_graph_enabled": draft_graph_ok,
        },
        "sim_overrides": sim_overrides,
        "gaps": [
            {"item": "runtime clamp of decode capture list by req_to_token_pool.size", "why": "requires GPU memory profiling at startup"},
            {"item": "per-kernel durations and ATT hit counts", "why": "requires GPU execution"},
        ],
    }


def extract_embedded_dryrun_pack(
    *,
    framework="sglang",
    sgl_dir="",
    vllm_dir="",
    versions=None,
    server_args_defaults=None,
    model_spec=None,
    target_arch="gfx942",
    image_ref="",
    image_digest="",
    launch_cmd="",
    env_dict=None,
):
    sa = dict(server_args_defaults or {})
    cmd_flags, inline_env = _dr_parse_launch_cmd(launch_cmd)
    env_vars = _dr_filter_env(env_dict or {})
    env_vars.update(inline_env)

    profile = {}
    prov = {}

    def _put(key, val, src):
        if val is None or val == "":
            return
        profile[key] = val
        prov[key] = src

    _put("framework", str(framework or "sglang").lower(), "image_detect")
    fw_ver = (versions or {}).get(str(framework or "sglang").lower())
    if fw_ver:
        _put("framework_version", str(fw_ver), "image_versions")
    if launch_cmd:
        _put("launch_cmd", str(launch_cmd), "cli_launch_cmd")

    # Map ServerArgs defaults -> normalized L3/L4 profile fields (never invent bogus zeros)
    _sa_map = (
        ("page_size", "page_size", int),
        ("page_size", "kv_block_size", int),
        ("block_size", "kv_block_size", int),
        ("kv_cache_dtype", "kv_cache_dtype", str),
        ("quantization", "quantization", str),
        ("mem_fraction_static", "gpu_mem_utilization", float),
        ("gpu_memory_utilization", "gpu_mem_utilization", float),
        ("chunked_prefill_size", "chunked_prefill_size", int),
        ("max_num_batched_tokens", "chunked_prefill_size", int),
        ("max_prefill_tokens", "max_prefill_tokens", int),
        ("max_running_requests", "max_running_requests", int),
        ("max_num_seqs", "max_running_requests", int),
        ("load_balance_method", "dp_lb_policy", str),
        ("enable_eplb", "eplb_enabled", bool),
        ("eplb_num_redundant_experts", "eplb_num_redundant_experts", int),
        ("moe_a2a_backend", "moe_a2a_backend", str),
        ("enable_dp_attention", "enable_dp_attention", bool),
        ("enable_two_batch_overlap", "tbo_enabled", bool),
        ("enable_mixed_chunk", "enable_mixed_chunk", bool),
        ("speculative_algorithm", "spec_algorithm", str),
        ("speculative_num_steps", "spec_num_steps", int),
        ("speculative_eagle_topk", "spec_eagle_topk", int),
        ("speculative_num_draft_tokens", "spec_num_draft_tokens", int),
        ("cuda_graph_max_bs", "cuda_graph_max_bs", int),
        ("cuda_graph_max_bs_decode", "cuda_graph_max_bs", int),
        ("disable_cuda_graph_padding", "disable_cuda_graph_padding", bool),
    )
    for sa_k, prof_k, cast in _sa_map:
        if sa_k in sa and sa[sa_k] is not None and sa[sa_k] != "":
            try:
                val = cast(sa[sa_k])
                if cast is str:
                    val = val.strip().lower()
                if val in ("auto", "none") and prof_k in ("quantization", "kv_cache_dtype"):
                    continue
                if cast in (int, float) and val <= 0 and prof_k in ("page_size", "kv_block_size", "chunked_prefill_size", "max_prefill_tokens", "max_running_requests", "cuda_graph_max_bs"):
                    continue
                _put(prof_k, val, f"server_args:{sa_k}")
            except (TypeError, ValueError):
                pass

    if "disable_radix_cache" in sa and sa["disable_radix_cache"] is not None:
        _put("prefix_cache_enabled", not bool(sa["disable_radix_cache"]), "server_args:disable_radix_cache")
    if "disable_overlap_schedule" in sa and sa["disable_overlap_schedule"] is not None:
        _put("overlap_scheduler", not bool(sa["disable_overlap_schedule"]), "server_args:disable_overlap_schedule")

    # Apply safe env overrides
    if "SGLANG_ROCM_FUSED_DECODE_MLA" in env_vars:
        _put("fused_decode_mla", env_vars["SGLANG_ROCM_FUSED_DECODE_MLA"] not in ("0", "false", "False"), "env:SGLANG_ROCM_FUSED_DECODE_MLA")
    if "SGLANG_USE_AITER" in env_vars:
        _put("use_aiter", env_vars["SGLANG_USE_AITER"] not in ("0", "false", "False"), "env:SGLANG_USE_AITER")
    if "VLLM_ROCM_USE_AITER" in env_vars:
        _put("use_aiter", env_vars["VLLM_ROCM_USE_AITER"] not in ("0", "false", "False"), "env:VLLM_ROCM_USE_AITER")

    # Launch command flags override ServerArgs & env
    for k, v in cmd_flags.items():
        if k in ("tp_size", "dp_size", "ep_size", "pp_size", "disable_cuda_graph", "disable_prefill_cuda_graph", "cuda_graph_max_bs_decode", "enable_torch_compile"):
            continue
        _put(k, v, "cli_launch_cmd")
    if "cuda_graph_max_bs_decode" in cmd_flags:
        _put("cuda_graph_max_bs", int(cmd_flags["cuda_graph_max_bs_decode"]), "cli_launch_cmd")
    if "page_size" in cmd_flags and "kv_block_size" not in cmd_flags:
        _put("kv_block_size", int(cmd_flags["page_size"]), "cli_launch_cmd")

    srt_dir = os.path.join(sgl_dir, "srt") if (sgl_dir and os.path.isdir(os.path.join(sgl_dir, "srt"))) else (sgl_dir if (sgl_dir and os.path.isdir(os.path.join(sgl_dir, "models"))) else "")
    exec_info = _dr_extract_sglang_srt_probe(srt_dir, sa, profile, env_vars, cmd_flags, target_arch, model_spec) if srt_dir else None

    if exec_info is None:
        fallback_ov = {}
        for ok in (
            "moe_a2a_backend", "enable_dp_attention", "tbo_enabled", "quantization",
            "kv_cache_dtype", "page_size", "cuda_graph_max_bs", "disable_cuda_graph_padding",
        ):
            if ok in profile and profile[ok] is not None:
                fallback_ov[ok] = profile[ok]
        if cmd_flags.get("disable_cuda_graph"):
            fallback_ov["hip_graph_mode"] = "none"
        if fallback_ov:
            exec_info = {
                "schema": "hsim.deepseek_exec_info.v1",
                "model": str((model_spec or {}).get("model_id") or "deepseek-r1-671b"),
                "gfx_arch": str(target_arch or "gfx942"),
                "source": {"srt_root": "", "embedded_in_image_catalog": True, "mode": "server_args_and_launch_cmd"},
                "sim_overrides": fallback_ov,
                "gaps": [{"item": "sglang/srt AST probe skipped (directory absent)", "why": "not an SGLang image or minimal rootfs"}],
            }

    if exec_info and isinstance(exec_info.get("sim_overrides"), dict):
        for ok, ov in exec_info["sim_overrides"].items():
            if ok not in profile and ov is not None:
                _put(ok, ov, "embedded_exec_probe")

    profile["feature_provenance"] = prov

    runtime_probe = {
        "schema": "hsim.runtime_probe.v1",
        "framework": str(framework or "sglang").lower(),
        "versions": dict(versions or {}),
        "image_ref": str(image_ref or ""),
        "image_digest": str(image_digest or ""),
        "gfx_arch": str(target_arch or "gfx942"),
        "pkg_roots": {k: v for k, v in (("sglang", sgl_dir), ("vllm", vllm_dir)) if v},
        "env_vars": env_vars,
        "server_args": sa,
    }
    sim_ov_keys = sorted(list(((exec_info or {}).get("sim_overrides") or {}).keys()))
    files_map = {
        "runtime_probe.json": runtime_probe,
        "framework_profile.json": profile,
    }
    if exec_info is not None:
        files_map["deepseek_exec_info.json"] = exec_info
    dryrun_pack_idx = {
        "schema": "hsim.dryrun_pack.v1",
        "embedded_in_image_catalog": True,
        "target": {
            "framework": str(framework or "sglang").lower(),
            "model": str((model_spec or {}).get("model_id") or "deepseek-r1-671b"),
            "gfx_arch": str(target_arch or "gfx942"),
            "image_ref": str(image_ref or ""),
        },
        "files": sorted(list(files_map.keys()) + ["dryrun_pack.json"]),
        "sim_overrides_keys": sim_ov_keys,
        "gaps": list((exec_info or {}).get("gaps") or []),
    }
    files_map["dryrun_pack.json"] = dryrun_pack_idx

    summary = {
        "embedded": True,
        "rel_dir": "dryrun",
        "files": sorted(list(files_map.keys())),
        "sim_overrides_keys": sim_ov_keys,
        "has_framework_profile": True,
        "has_exec_probe": exec_info is not None,
        "has_runtime_probe": True,
    }
    return files_map, summary
'''

_DRYRUN_L3_NS: Dict[str, Any] = {}
exec(compile(_DRYRUN_L3_HELPER_PY, "<hsim_dryrun_l3_helper>", "exec"), _DRYRUN_L3_NS)


def extract_embedded_dryrun_pack(**kwargs: Any):
    return _DRYRUN_L3_NS["extract_embedded_dryrun_pack"](**kwargs)


# ---------------------------------------------------------------------------
# Embedded container-side probe script (runs inside `docker run --rm ...`)
# Uses ONLY Python stdlib + optional container packages (sglang/aiter/triton).
# NEVER initializes GPU / HIP / ROCR runtime — 100% CPU-safe!
# Builds the final .tar.gz / .json directly inside container and chowns ONLY
# that single output file to HOST_UID:HOST_GID so host cleanup never hits
# PermissionError on root-owned subdirectories.
# ---------------------------------------------------------------------------
_CONTAINER_INGEST_PY = r'''
import ast
import hashlib
import importlib.util
import io
import json
import os
import re
import struct
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

OUT_DIR = sys.argv[1]
OUT_BASENAME = sys.argv[2]
TARGET_ARCH = sys.argv[3].lower().strip()
PACK_MODE = sys.argv[4].lower().strip()
MAX_CO_FILES = int(sys.argv[5])
MAX_CO_BYTES = int(sys.argv[6]) * 1024 * 1024
IMAGE_REF = sys.argv[7]
IMAGE_DIGEST = sys.argv[8]
CATALOG_ID = sys.argv[9]
HOST_UID = int(sys.argv[10])
HOST_GID = int(sys.argv[11])
MODEL_SPEC = json.loads(sys.argv[12]) if len(sys.argv) > 12 and sys.argv[12].strip() else {}
ENABLE_TRITON_AOT = (sys.argv[13] != "0") if len(sys.argv) > 13 else True
LAUNCH_CMD = sys.argv[14] if len(sys.argv) > 14 else ""
FATBIN_MAX_COS = int(sys.argv[15]) if len(sys.argv) > 15 and str(sys.argv[15]).strip() else 256

__HSIM_INGEST_CONSTANTS__
__HSIM_PARALLEL_BINDING_HELPER__
__HSIM_CATALOG_V2_HELPER__

MODEL_ID = str(MODEL_SPEC.get("model_id") or "deepseek-r1-671b")
MODEL_HIDDEN_DIM = int(MODEL_SPEC.get("hidden_dim") or 7168)
MODEL_PARALLEL = str(MODEL_SPEC.get("parallel") or (f"ep{int(MODEL_SPEC.get('ep_size') or 8)}" if bool(MODEL_SPEC.get("is_moe", True)) else "tp8"))
MODEL_TP_SIZE = max(1, int(MODEL_SPEC.get("tp_size") or 1))
MODEL_DP_SIZE = max(1, int(MODEL_SPEC.get("dp_size") or 1))
MODEL_EP_SIZE = max(1, int(MODEL_SPEC.get("ep_size") or 8))
MODEL_MOE_TP_SIZE = max(1, int(MODEL_SPEC.get("moe_tp_size") or MODEL_TP_SIZE))
MODEL_PP_SIZE = max(1, int(MODEL_SPEC.get("pp_size") or 1))
MODEL_N_ROUTED = int(MODEL_SPEC.get("n_routed_experts") if "n_routed_experts" in MODEL_SPEC else 256)
MODEL_IS_MOE = bool(MODEL_SPEC.get("is_moe") if "is_moe" in MODEL_SPEC else (MODEL_N_ROUTED > 0))
MODEL_USES_EP = bool(MODEL_SPEC.get("uses_ep") if "uses_ep" in MODEL_SPEC else (MODEL_IS_MOE and MODEL_EP_SIZE > 1))
MODEL_USES_TP_AR = bool(MODEL_SPEC.get("uses_tp_allreduce") if "uses_tp_allreduce" in MODEL_SPEC else (MODEL_TP_SIZE > 1 or MODEL_MOE_TP_SIZE > 1))
MODEL_EXPERTS_PER_RANK = int(
    MODEL_SPEC.get("experts_per_rank") or (max(1, MODEL_N_ROUTED // MODEL_EP_SIZE) if MODEL_USES_EP else (MODEL_N_ROUTED if MODEL_IS_MOE else 0))
)
MODEL_EXPERTS_PER_TOKEN = int(MODEL_SPEC.get("experts_per_token") or (8 if MODEL_IS_MOE else 0))
MODEL_HEAD_DIM = int(MODEL_SPEC.get("head_dim") or 128)
MODEL_ROPE_HD = int(MODEL_SPEC.get("rope_head_dim") or MODEL_HEAD_DIM or 128)
MODEL_SCALE_DIM = int(MODEL_SPEC.get("scale_dim") or max(1, (MODEL_HIDDEN_DIM + 127) // 128))
BUNDLE_REQUIRED_ROLES = sorted({str(r) for r in (MODEL_SPEC.get("bundle_required_roles") or []) if r})
REQUIRED_GLUE_ROLES = list(
    MODEL_SPEC.get("required_glue_roles")
    or (["glue_rmsnorm", "glue_quant", "glue_rope_kv"] + (["glue_moe_align"] if MODEL_IS_MOE else []))
)
for _br in BUNDLE_REQUIRED_ROLES:
    if _br.startswith("glue_") and _br not in REQUIRED_GLUE_ROLES:
        REQUIRED_GLUE_ROLES.append(_br)

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

t0 = time.time()


def log(msg):
    dt = time.time() - t0
    print(f"  [{dt:5.1f}s] {msg}", file=sys.stderr, flush=True)


_GFX_RE = re.compile(r"gfx[0-9][0-9a-f]{2,3}")
_SKIP_DIRS = {"__pycache__", ".git", "tests", "test", "docs", "examples", "benchmarks", "benchmark"}

# Fast C-level keyword tuples for scanning ELF string tables (no regex backtracking)
_SO_KEYWORDS = (
    b"rmsnorm", b"layernorm", b"rotary", b"_rope", b"rope_", b"moe_align", b"fused_moe",
    b"fmoe", b"per_token_group_quant", b"quant", b"topk", b"mla_decode",
    b"allreduce", b"all_reduce", b"fused_ar", b"qr_all_reduce", b"devicecomms", b"ranksignals",
    b"mori", b"deepep", b"deep_ep", b"shmem", b"alltoall", b"megamoe",
    b"paged_attn", b"flash_attn", b"sampler", b"silu_and_mul", b"gelu", b"gemm",
)
_NOISE_SO_SUBSTRS = (
    b"pyproperty", b"pybind11", b"pyinit_", b"hipgetdeviceproperties",
    b"hiplaunch", b"__cxa_", b"_zgv", b"_zti", b"_zts", b"_ztv", b"_zzn",
    b"basic_string", b"allocator", b"char_traits",
    b"_mori_log_logger", b"log_logger", b"spdlog", b"shared_ptr", b"unique_ptr",
    b"epdispatchcombinehandle", b"epdispatchcombineconfig",
)
_IDENT_BYTES = frozenset(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)


def _is_noise_sym_bytes(raw_sym):
    low = raw_sym.lower()
    for bad in _NOISE_SO_SUBSTRS:
        if bad in low:
            return True
    if raw_sym.endswith((b"D0Ev", b"D1Ev", b"D2Ev", b"C1Ev", b"C2Ev", b"C2ERKS_")):
        return True
    return False


def extract_explicit_gfx(text):
    m = _GFX_RE.search(text.lower())
    return m.group(0) if m else ""


def infer_meta(filename, symbol="", default_arch=""):
    raw = (os.path.basename(filename) + " " + (symbol or "")).lower()
    explicit_gfx = extract_explicit_gfx(raw)
    arch = default_arch.lower().strip()
    if explicit_gfx:
        arch = explicit_gfx
    elif "mi350" in raw or "mi355" in raw:
        arch = "gfx950"
    elif "mi300" in raw or "mi325" in raw:
        arch = "gfx942"
    elif not arch:
        arch = "shared"

    if any(k in raw for k in ("mxfp4", "fp4", "f4gemm", "f4f6")):
        prec = "fp4"
    elif any(k in raw for k in ("fp6", "f6gemm", "f6f4")):
        prec = "fp6"
    elif re.search(r"(?:^|[^a-z0-9])(int4|i4)(?:$|[^a-z0-9])", raw):
        prec = "int4"
    elif any(k in raw for k in ("fp8", "f8_", "a8w8", "i8fp8", "fp8gemm", "f8f8")):
        prec = "fp8"
    elif any(k in raw for k in ("int8", "i8gemm", "pertokeni8")):
        prec = "int8"
    elif any(k in raw for k in ("bf16", "b16", "fp16", "f16")):
        prec = "bf16"
    else:
        prec = "fp8"

    role = "other"
    if any(k in raw for k in ("allgather", "all_gather", "nccldevkernel_allgather", "nccldevfunc_allgather", "allgather6")):
        role = "allgather"
    elif any(k in raw for k in ("reducescatter", "reduce_scatter", "nccldevkernel_reducescatter", "nccldevfunc_reducescatter")):
        role = "reduce_scatter"
    elif any(k in raw for k in ("allreduce", "all_reduce", "fused_ar_", "qr_all_reduce", "nccldevkernel_allreduce", "nccldevfunc_allreduce", "cross_device_reduce", "rccl_allreduce")):
        if "qnt" in raw or "quant" in raw:
            role = "allreduce_rmsnorm_qnt"
        elif "rmsnorm" in raw or "layernorm" in raw:
            role = "allreduce_rmsnorm"
        else:
            role = "comm_allreduce"
    elif any(k in raw for k in (
        "mori", "deepep", "deep_ep", "megamoe", "alltoall", "all_to_all",
        "ep_dispatch", "ep_combine", "dispatch_intra", "dispatch_inter",
        "combine_intra", "combine_inter", "rocshmem", "shmem_put", "shmem_get",
        "nccldevkernel_sendrecv",
    )):
        role = "mori_comm"
    elif "rccl" in raw or "nccldevkernel" in raw or "nccldevfunc" in raw:
        role = "comm_allreduce"
    elif (
        "concat_and_cache" in raw
        or "reshape_and_cache" in raw
        or "kv_cache" in raw
        or "module_cache" in raw
    ):
        role = "glue_rope_kv"
    elif any(
        k in raw
        for k in (
            "mla_metadata",
            "get_mla_metadata",
            "pa_metadata",
            "ps_metadata",
            "mla_reduce",
            "parsephilox",
        )
    ):
        role = "other"
    elif "mla" in raw:
        m_qs = re.search(r"qseqlen(\d+)", raw)
        qsl = int(m_qs.group(1)) if m_qs else 1
        role = "mla_decode_mtp" if qsl > 1 else "mla_decode"
    elif ("fmha" in raw or "fwd_hd" in raw or "flash_attn" in raw) and not re.search(r"(?:^|[^a-z0-9])bwd(?:$|[^a-z0-9])", raw):
        role = "fmha_prefill"
    elif re.search(r"(?:^|[^a-z])pa_", raw) or "paged_attn" in raw or "paged_attention" in raw or "reduce_pa" in raw:
        role = "paged_attn"
    elif any(k in raw for k in ("fmoe", "fused_moe", "moe_stage", "moe_ck2stages", "kernel_moe_gemm")):
        if "stage2" in raw or "s2" in raw:
            role = f"fmoe_{prec}_s2" if prec in ("fp8", "bf16", "int4", "int8", "fp4") else "fmoe_fp8_s2"
        elif "stage1" in raw:
            role = f"fmoe_{prec}_s1" if prec in ("fp8", "bf16", "int4", "int8", "fp4") else "fmoe_fp8_s1"
        else:
            role = f"fmoe_{prec}" if prec in ("fp8", "bf16", "int4", "int8", "fp4") else "fmoe_fp8"
    elif "topk" in raw or "biased_grouped_topk" in raw:
        role = "topk"
    elif "rmsnorm" in raw or "rms_norm" in raw or "layernorm" in raw or "fused_add_rms" in raw:
        role = "glue_rmsnorm"
    elif re.search(r"(?:^|[^a-z])rope(?:[^a-z]|$)|_rope|rope_", raw) or "rotary" in raw or "kv_cache" in raw or "reshape_and_cache" in raw or "concat_and_cache" in raw:
        role = "glue_rope_kv"
    elif "moe_align" in raw or "align_block_size" in raw or "moe_sum" in raw or "moe_permute" in raw or "moe_sort" in raw:
        role = "glue_moe_align"
    elif (
        any(k in raw for k in ("swiglu", "silu_and_mul", "gelu_and_mul", "act_and_mul", "module_activation", "activation_kernel"))
        and "quant" not in raw
    ):
        role = "glue_activation"
    elif any(k in raw for k in ("quant", "dequant", "per_token_group_quant", "scaled_fp8")):
        role = "glue_quant"
    elif any(k in raw for k in ("catarraybatchedcopy", "vectorized_elementwise_kernel", "unrolled_elementwise_kernel", "direct_copy_kernel", "copy_kernel", "mulfunctor", "cudafunctor_add")):
        role = "glue_stream"
    elif any(k in raw for k in ("sampler", "verify_tree", "greedy", "top_k_top_p", "rejection_sample", "spec_decode")):
        role = "glue_sampler"
    elif any(k in raw for k in ("gemm", "flatmm", "tensile", "cijk_", "bpreshuffle", "f8_block_scale", "a8w8_", "a16w8_", "w8a8")):
        if "splitk" in raw or "m128_splitk" in raw:
            role = f"gemm_{prec}_skinny" if prec == "fp8" else f"gemm_{prec}"
        else:
            role = f"gemm_{prec}"

    tile_m = tile_n = tile_k = 0
    m3 = re.search(r"(?:_|^)(\d{2,3})x(\d{2,3})x(\d{2,3})(?:_|\.|$)", raw)
    if m3:
        tile_m, tile_n, tile_k = int(m3.group(1)), int(m3.group(2)), int(m3.group(3))
    else:
        m2 = re.search(r"(?:_|^)(\d{2,3})x(\d{2,3})(?:_|\.|$)", raw)
        if m2:
            tile_m, tile_n, tile_k = int(m2.group(1)), int(m2.group(2)), 128
        else:
            ms = re.search(r"subgu_(\d{2,3})", raw)
            if ms:
                tile_m, tile_n, tile_k = 32, int(ms.group(1)), 128

    split_k = "splitk" in raw or "split_k" in raw
    m_hd = re.search(r"hd(\d{2,3})", raw)
    head_dim = int(m_hd.group(1)) if m_hd else 0
    m_qs = re.search(r"qseqlen(\d+)", raw)
    q_seqlen = int(m_qs.group(1)) if m_qs else (1 if "mla" in raw else 0)
    m_gqa = re.search(r"gqaratio(\d+)|gqa(\d+)", raw)
    gqa_ratio = int(m_gqa.group(1) or m_gqa.group(2)) if m_gqa else 0

    return {
        "arch": arch,
        "role": role,
        "precision": prec,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "split_k": split_k,
        "head_dim": head_dim,
        "q_seqlen": q_seqlen,
        "gqa_ratio": gqa_ratio,
    }


def _read_elf64_strtabs(filepath, max_strtab_bytes=8 * 1024 * 1024):
    """Read only SHT_STRTAB sections (.dynstr/.strtab) of an ELF64 .so in milliseconds."""
    chunks = []
    total = 0
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                return None
            e_shoff = struct.unpack_from("<Q", hdr, 40)[0]
            e_shentsize, e_shnum = struct.unpack_from("<HH", hdr, 58)
            if not e_shoff or e_shentsize < 40 or e_shnum == 0 or e_shnum > 4096:
                return None
            f.seek(e_shoff)
            sh_table = f.read(e_shnum * e_shentsize)
            for i in range(e_shnum):
                off = i * e_shentsize
                if off + 40 > len(sh_table):
                    break
                sh_type = struct.unpack_from("<I", sh_table, off + 4)[0]
                if sh_type != 3:  # SHT_STRTAB
                    continue
                sh_offset, sh_size = struct.unpack_from("<QQ", sh_table, off + 24)
                if sh_size <= 0 or sh_size > max_strtab_bytes or (total + sh_size) > max_strtab_bytes:
                    continue
                f.seek(sh_offset)
                chunks.append(f.read(sh_size))
                total += sh_size
        return chunks
    except Exception:
        return None


def scan_so_symbols_fast(filepath, max_hits=24):
    """Ultra-fast ELF64 string-table symbol scan (milliseconds even on 100MB+ .so files)."""
    sym_hits = set()
    strtabs = _read_elf64_strtabs(filepath)
    if strtabs:
        for tab in strtabs:
            low_tab = tab.lower()
            for kw in _SO_KEYWORDS:
                pos = 0
                per_kw = 0
                while per_kw < 6:
                    idx = low_tab.find(kw, pos)
                    if idx == -1:
                        break
                    start = tab.rfind(b"\x00", 0, idx) + 1
                    end = tab.find(b"\x00", idx + len(kw))
                    if end == -1:
                        end = min(len(tab), idx + 120)
                    pos = end + 1
                    if 6 <= (end - start) <= 120:
                        raw_sym = tab[start:end]
                        if not _is_noise_sym_bytes(raw_sym) and all(b in _IDENT_BYTES for b in raw_sym):
                            sym_hits.add(raw_sym.decode("ascii"))
                            per_kw += 1
                            if len(sym_hits) >= max_hits:
                                return sorted(sym_hits)
        return sorted(sym_hits)

    # Non-ELF fallback using C-speed bytes.find on bounded slice
    try:
        with open(filepath, "rb") as f:
            blob = f.read(4 * 1024 * 1024)
    except Exception:
        return []
    low_blob = blob.lower()
    n = len(blob)
    for kw in _SO_KEYWORDS:
        pos = 0
        per_kw = 0
        while per_kw < 4:
            idx = low_blob.find(kw, pos)
            if idx == -1:
                break
            s = idx
            e = idx + len(kw)
            s_min = max(0, s - 64)
            while s > s_min and blob[s - 1] in _IDENT_BYTES:
                s -= 1
            e_max = min(n, e + 64)
            while e < e_max and blob[e] in _IDENT_BYTES:
                e += 1
            pos = e
            if 6 <= (e - s) <= 120:
                raw_sym = blob[s:e]
                if not _is_noise_sym_bytes(raw_sym):
                    sym_hits.add(raw_sym.decode("ascii", errors="ignore"))
                    per_kw += 1
                    if len(sym_hits) >= max_hits:
                        return sorted(sym_hits)
    return sorted(sym_hits)


__HSIM_FATBIN_HELPER__

__HSIM_HOST_SPEC_HELPER__

__HSIM_DRYRUN_L3_HELPER__


def find_pkg_dir(pkg_name):
    """Resolve package directory even for PEP 660 editable installs & common ROCm container workspaces."""
    try:
        spec = importlib.util.find_spec(pkg_name)
        if spec:
            locs = list(spec.submodule_search_locations or [])
            for loc in locs:
                if loc and os.path.isdir(loc):
                    return os.path.realpath(loc)
            if spec.origin and os.path.isfile(spec.origin):
                return os.path.realpath(os.path.dirname(spec.origin))
    except Exception:
        pass
    # Fallback 1: importlib.metadata direct_url.json (handles PEP 660 editable installs cleanly)
    try:
        import importlib.metadata as im
        dist = im.distribution(pkg_name)
        du_txt = dist.read_text("direct_url.json")
        if du_txt:
            du = json.loads(du_txt)
            url = str(du.get("url") or "")
            if url.startswith("file://"):
                root = url[7:]
                for cand in (
                    os.path.join(root, pkg_name),
                    os.path.join(root, "python", pkg_name),
                    os.path.join(root, "src", pkg_name),
                    root,
                ):
                    if os.path.isdir(cand):
                        return os.path.realpath(cand)
    except Exception:
        pass
    # Fallback 2: common container workspaces (e.g. /sgl-workspace/sglang, /sgl-workspace/aiter, /sgl-workspace/mori)
    for ws in ("/sgl-workspace", "/workspace", "/app", "/opt", "/root"):
        for cand in (
            os.path.join(ws, pkg_name, "python", pkg_name),
            os.path.join(ws, pkg_name, pkg_name),
            os.path.join(ws, pkg_name),
        ):
            if os.path.isdir(cand):
                return os.path.realpath(cand)
    return ""


def pkg_version(pkg_name):
    try:
        import importlib.metadata as im
        return im.version(pkg_name)
    except Exception:
        return ""


# 1. Versions & Framework Detection
log("Step 1/5: Detecting framework & ROCm package versions...")
versions = {}
for pkg in ("sglang", "vllm", "torch", "aiter", "sgl_kernel", "triton", "flash_attn", "mori", "deep_ep", "flydsl"):
    v = pkg_version(pkg)
    if v:
        versions[pkg] = v

rocm_ver = ""
for p in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
    if os.path.isfile(p):
        try:
            rocm_ver = open(p, "r", encoding="utf-8").read().strip()
            break
        except Exception:
            pass
if rocm_ver:
    versions["rocm"] = rocm_ver

sgl_dir = find_pkg_dir("sglang")
aiter_dir = find_pkg_dir("aiter")
aiter_meta_dir = find_pkg_dir("aiter_meta")
sglk_dir = find_pkg_dir("sgl_kernel")
mori_dir = find_pkg_dir("mori") or find_pkg_dir("mori_ep")
deepep_dir = find_pkg_dir("deep_ep") or find_pkg_dir("deepep")
flydsl_dir = find_pkg_dir("flydsl")
framework = "sglang" if ("sglang" in versions or sgl_dir) else ("vllm" if ("vllm" in versions or find_pkg_dir("vllm")) else "rocm")
log(f"  Detected framework={framework}, versions={versions}")
log(f"  Resolved dirs: sglang={sgl_dir or '-'}, aiter={aiter_dir or '-'}, aiter_meta={aiter_meta_dir or '-'}, mori={mori_dir or '-'}, deep_ep={deepep_dir or '-'}")


def _inspect_elf_dwarf_and_meta(raw_bytes):
    """Pure-Python ELF64 AMDGPU metadata (NT_AMDGPU_METADATA MsgPack + DWARF + .symtab)."""
    einfo = inspect_amdgpu_co_bytes(raw_bytes)
    return {
        "has_dwarf": bool(einfo.get("has_dwarf")),
        "lds_bytes": int(einfo.get("lds_bytes", 0)),
        "vgpr_count": int(einfo.get("vgpr_count", 0)),
        "agpr_count": int(einfo.get("agpr_count", 0)),
        "sgpr_count": int(einfo.get("sgpr_count", 0)),
        "private_bytes": int(einfo.get("private_bytes", 0)),
        "wave_size": int(einfo.get("wave_size", 64) or 64),
        "max_flat_workgroup_size": int(einfo.get("max_flat_workgroup_size", 0)),
        "reqd_workgroup_size": list(einfo.get("reqd_workgroup_size") or []),
        "kernarg_segment_size": int(einfo.get("kernarg_segment_size", 0)),
        "waves_per_block": int(einfo.get("waves_per_block", 0)),
        "kernels": einfo.get("kernels") or [],
    }


def _scan_comm_stack_inventory():
    """S0 Comm Stack Inventory: audit MORI-EP/CCO, ROCm DeepEP, AITER MegaMoE, Custom All-Reduce, rocSHMEM."""
    comm_api_pat = re.compile(
        r"\b(put_signal|signal_wait_until|wait_signal|shmem_put|shmem_get|sdma_put|quiet|fence|atomicAdd|atomic_add|all_reduce|allreduce|dispatch|combine)\b"
    )
    def _probe_dir_quick(root, max_files=120):
        src_files = 0
        bin_files = 0
        api_hits = set()
        markers = set()
        git_commit = ""
        if not root or not os.path.isdir(root):
            return {"present": False, "src_files": 0, "bin_files": 0, "api_hits": [], "markers": [], "commit": ""}
        for cand_git in (os.path.join(root, ".git", "HEAD"), os.path.join(os.path.dirname(root), ".git", "HEAD")):
            if os.path.isfile(cand_git):
                try:
                    git_commit = open(cand_git, "r", encoding="utf-8", errors="ignore").read().strip()[:40]
                    break
                except Exception:
                    pass
        scanned = 0
        for dp, dnames, fnames in os.walk(root):
            dnames[:] = [d for d in dnames if d not in _SKIP_DIRS]
            for fn in fnames:
                low = fn.lower()
                if low.endswith((".py", ".cu", ".hip", ".cpp", ".h", ".hpp")):
                    src_files += 1
                    if scanned < max_files:
                        scanned += 1
                        try:
                            fp = os.path.join(dp, fn)
                            if os.path.getsize(fp) <= 256_000:
                                txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                                for m in comm_api_pat.finditer(txt):
                                    api_hits.add(m.group(1))
                                low_txt = txt.lower()
                                for mk in ("epv1", "epv2", "mori_cco", "mori-cco", "mori_shmem", "megamoe", "flydsl", "custom_all_reduce", "rocshmem", "sdma", "lsa", "gda", "stride4g", "symm_heap"):
                                    if mk in low_txt:
                                        markers.add(mk)
                        except Exception:
                            pass
                elif low.endswith((".so", ".co", ".hsaco")):
                    bin_files += 1
        return {
            "present": True,
            "src_files": src_files,
            "bin_files": bin_files,
            "api_hits": sorted(api_hits)[:24],
            "markers": sorted(markers),
            "commit": git_commit,
        }

    aiter_probe_roots = [aiter_dir]
    if aiter_dir:
        aiter_parent = os.path.dirname(aiter_dir)
        for sub in ("csrc", "hsa"):
            cand = os.path.join(aiter_parent, sub)
            if os.path.isdir(cand):
                aiter_probe_roots.append(cand)
    if aiter_meta_dir and os.path.isdir(aiter_meta_dir):
        aiter_probe_roots.append(aiter_meta_dir)

    mori_probe_roots = []
    if mori_dir:
        mori_probe_roots.append(mori_dir)
        mori_repo = os.path.dirname(os.path.dirname(mori_dir)) if os.path.basename(os.path.dirname(mori_dir)) == "python" else os.path.dirname(mori_dir)
        for sub in ("src", "build", "include"):
            cand = os.path.join(mori_repo, sub)
            if os.path.isdir(cand):
                mori_probe_roots.append(cand)
    for ws_mori in ("/sgl-workspace/mori/build", "/workspace/mori/build", "/app/mori/build"):
        if os.path.isdir(ws_mori) and ws_mori not in mori_probe_roots:
            mori_probe_roots.append(ws_mori)
    mori_info = {"present": False, "src_files": 0, "bin_files": 0, "api_hits": set(), "markers": set(), "commit": ""}
    for r in mori_probe_roots:
        sub_inf = _probe_dir_quick(r, max_files=140)
        if sub_inf["present"]:
            mori_info["present"] = True
            mori_info["src_files"] += sub_inf["src_files"]
            mori_info["bin_files"] += sub_inf["bin_files"]
            mori_info["api_hits"].update(sub_inf["api_hits"])
            mori_info["markers"].update(sub_inf["markers"])
            if sub_inf["commit"] and not mori_info["commit"]:
                mori_info["commit"] = sub_inf["commit"]
    mori_info["api_hits"] = sorted(mori_info["api_hits"])[:32]
    mori_info["markers"] = sorted(mori_info["markers"])
    deepep_info = _probe_dir_quick(deepep_dir)
    aiter_info = {"present": False, "src_files": 0, "bin_files": 0, "api_hits": set(), "markers": set(), "commit": ""}
    for r in aiter_probe_roots:
        sub_inf = _probe_dir_quick(r, max_files=140)
        if sub_inf["present"]:
            aiter_info["present"] = True
            aiter_info["src_files"] += sub_inf["src_files"]
            aiter_info["bin_files"] += sub_inf["bin_files"]
            aiter_info["api_hits"].update(sub_inf["api_hits"])
            aiter_info["markers"].update(sub_inf["markers"])
            if sub_inf["commit"] and not aiter_info["commit"]:
                aiter_info["commit"] = sub_inf["commit"]
    aiter_info["api_hits"] = sorted(aiter_info["api_hits"])[:32]
    aiter_info["markers"] = sorted(aiter_info["markers"])
    sgl_comm_info = _probe_dir_quick(os.path.join(sgl_dir, "srt", "distributed") if sgl_dir else "", max_files=80)
    rocshmem_present = any(os.path.exists(p) for p in ("/opt/rocm/lib/librocshmem.a", "/opt/rocm/lib/librocshmem.so", "/opt/rocm/include/rocshmem"))
    rccl_present = any(os.path.exists(p) for p in ("/opt/rocm/lib/librccl.so", "/usr/lib/x86_64-linux-gnu/librccl.so"))

    def _form(info):
        if not info["present"]:
            return "absent"
        if info["src_files"] > 0 and info["bin_files"] > 0:
            return "source+binary"
        return "source" if info["src_files"] > 0 else "binary"

    mori_markers = set(mori_info["markers"])
    aiter_markers = set(aiter_info["markers"])
    has_megamoe = bool(flydsl_dir) or "megamoe" in aiter_markers or "flydsl" in aiter_markers
    has_custom_ar = "custom_all_reduce" in aiter_markers or "all_reduce" in set(aiter_info["api_hits"]) or "allreduce" in set(sgl_comm_info["api_hits"])
    has_quick_ar = "quick_all_reduce" in aiter_markers or any(
        os.path.exists(os.path.join(aiter_dir or "", p))
        for p in ("jit/build/module_quick_all_reduce.so", "ops/communication.py")
    )

    rows = [
        {
            "component": "MORI-EP",
            "role": "EP dispatch & combine (intranode / internode)",
            "form": _form(mori_info),
            "version_or_commit": versions.get("mori") or mori_info["commit"] or ("detected" if mori_info["present"] else "absent"),
            "involves_comm": True,
            "transports": [t for t in ("LSA", "SDMA", "GDA") if t.lower() in mori_markers] or (["LSA", "SDMA"] if mori_info["present"] else []),
            "extract_method": "Source+AST" if mori_info["src_files"] > 0 else ("ISA-fallback" if mori_info["present"] else "n/a"),
            "confidence": "high" if mori_info["src_files"] > 0 else ("low" if mori_info["present"] else "none"),
            "ep_variant": "EPv2 (MORI-CCO)" if ("epv2" in mori_markers or "mori_cco" in mori_markers) else ("EPv1 (MORI-SHMEM)" if mori_info["present"] else "unknown"),
            "api_hits": mori_info["api_hits"],
        },
        {
            "component": "MORI-CCO",
            "role": "Symmetric memory window & device-initiated LSA/SDMA/GDA API",
            "form": _form(mori_info) if ("mori_cco" in mori_markers or "lsa" in mori_markers or mori_info["present"]) else "absent",
            "version_or_commit": versions.get("mori") or mori_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA", "SDMA", "GDA"] if mori_info["present"] else [],
            "extract_method": "Source+AST" if mori_info["src_files"] > 0 else "ISA-fallback",
            "confidence": "high" if ("mori_cco" in mori_markers or "stride4g" in mori_markers) else ("medium" if mori_info["present"] else "none"),
            "api_hits": mori_info["api_hits"],
        },
        {
            "component": "ROCm DeepEP",
            "role": "Intranode channel producer/consumer ring buffer over xGMI",
            "form": _form(deepep_info),
            "version_or_commit": versions.get("deep_ep") or deepep_info["commit"] or ("detected" if deepep_info["present"] else "absent"),
            "involves_comm": True,
            "transports": ["LSA (xGMI)"] if deepep_info["present"] else [],
            "extract_method": "Source+AST" if deepep_info["src_files"] > 0 else "ISA-fallback",
            "confidence": "high" if deepep_info["src_files"] > 0 else ("low" if deepep_info["present"] else "none"),
            "api_hits": deepep_info["api_hits"],
        },
        {
            "component": "AITER MegaMoE",
            "role": "Single FlyDSL persistent kernel fusing dispatch + GEMM1/2 + combine",
            "form": ("source+binary" if has_megamoe else "absent"),
            "version_or_commit": versions.get("flydsl") or versions.get("aiter") or aiter_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA (write-through store + atomic)"] if has_megamoe else [],
            "extract_method": "MLIR/FlyDSL+DWARF" if has_megamoe else "n/a",
            "confidence": "high" if has_megamoe else "none",
            "api_hits": [a for a in aiter_info["api_hits"] if a in ("dispatch", "combine", "atomicAdd", "atomic_add", "fence")] if has_megamoe else [],
        },
        {
            "component": "AITER Custom All-Reduce",
            "role": "1-stage / 2-stage peer load/store & fused All-Reduce + RMSNorm",
            "form": _form(aiter_info) if has_custom_ar else "absent",
            "version_or_commit": versions.get("aiter") or aiter_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA (peer load/store)"] if has_custom_ar else [],
            "extract_method": "Source+AST+Fatbin" if aiter_info["src_files"] > 0 else "ISA-fallback",
            "confidence": "high" if has_custom_ar else "none",
            "api_hits": [a for a in aiter_info["api_hits"] if "all" in a or "fence" in a],
        },
        {
            "component": "AITER Quick All-Reduce",
            "role": "DeviceComms P2P FP16/BF16/INT8 quick all-reduce + RMSNorm",
            "form": _form(aiter_info) if has_quick_ar else "absent",
            "version_or_commit": versions.get("aiter") or aiter_info["commit"] or "absent",
            "involves_comm": True,
            "transports": ["LSA (DeviceComms xGMI)"] if has_quick_ar else [],
            "extract_method": "Source+Fatbin" if has_quick_ar else "n/a",
            "confidence": "high" if has_quick_ar else "none",
            "api_hits": ["qr_all_reduce", "DeviceComms::allreduce"] if has_quick_ar else [],
        },
        {
            "component": "rocSHMEM",
            "role": "OpenSHMEM-style device API (IPC / RO / GDA backends)",
            "form": "binary" if rocshmem_present else "absent",
            "version_or_commit": rocm_ver if rocshmem_present else "absent",
            "involves_comm": True,
            "transports": ["IPC", "RO", "GDA"] if rocshmem_present else [],
            "extract_method": "DWARF/ISA-fallback" if rocshmem_present else "n/a",
            "confidence": "medium" if rocshmem_present else "none",
            "api_hits": [],
        },
        {
            "component": "RCCL",
            "role": "ROCm Collective Communications Library (Ring/Tree/MSCCL++)",
            "form": "binary" if rccl_present else "absent",
            "version_or_commit": rocm_ver if rccl_present else "absent",
            "involves_comm": True,
            "transports": ["xGMI", "SDMA", "RDMA"] if rccl_present else [],
            "extract_method": "Library-ABI" if rccl_present else "n/a",
            "confidence": "high" if rccl_present else "none",
            "api_hits": [],
        },
    ]
    detected_names = [r["component"] for r in rows if r["form"] != "absent"]
    log(f"  S0 Comm Stack detected ({len(detected_names)}/{len(rows)}): {', '.join(detected_names) or 'none'}")
    return {
        "schema": "hsim.comm_inventory.v1",
        "components": rows,
        "init_params": {
            "mori_shmem_static_heap_gb": 4.0,
            "recommended_transport": "LSA+SDMA" if mori_info["present"] else "LSA",
            "megamoe_detected": has_megamoe,
            "sglang_distributed_api_hits": sgl_comm_info["api_hits"],
        },
    }

comm_inventory = _scan_comm_stack_inventory()

# 1b. Unified Compute + IO Host-Code & Config Extraction
log("Step 1b/5: Extracting Compute & IO host launch configs (MORI-EP, AllReduce, FlyDSL, AITER CSVs, MLA, FusedMoE)...")
host_spec_roots = []
for _r in (
    sgl_dir,
    aiter_dir,
    os.path.dirname(aiter_dir) if aiter_dir else "",
    aiter_meta_dir,
    mori_dir,
    os.path.dirname(os.path.dirname(mori_dir)) if (mori_dir and os.path.basename(os.path.dirname(mori_dir)) == "python") else (os.path.dirname(mori_dir) if mori_dir else ""),
    sglk_dir,
    "/sgl-workspace/mori",
    "/sgl-workspace/aiter",
    "/sgl-workspace/sglang/python/sglang",
):
    if _r and os.path.isdir(_r):
        _rp = os.path.realpath(_r)
        if _rp not in host_spec_roots:
            host_spec_roots.append(_rp)
host_launch_specs = extract_host_launch_specs(
    host_spec_roots,
    target_arch=TARGET_ARCH,
    target_ep_size=MODEL_EP_SIZE,
    target_hidden_dim=MODEL_HIDDEN_DIM,
)
_extracted_shmem_gb = float((host_launch_specs.get("io") or {}).get("mori_ep", {}).get("shmem_heap_gb") or 0.0)
if _extracted_shmem_gb > 0:
    comm_inventory["init_params"]["mori_shmem_static_heap_gb"] = _extracted_shmem_gb
    comm_inventory["init_params"]["mori_shmem_heap_source"] = "image_host_code"
else:
    comm_inventory["init_params"]["mori_shmem_heap_source"] = "default_fallback"
log(
    f"  Host specs: MORI(block_num={host_launch_specs['io']['mori_ep']['block_num_default']}, warps={host_launch_specs['io']['mori_ep']['warp_num_per_block']}, "
    f"tune_disp={len(host_launch_specs['io']['mori_ep']['tuning_tables']['dispatch'])}, tune_comb={len(host_launch_specs['io']['mori_ep']['tuning_tables']['combine'])}, "
    f"modes={sorted(host_launch_specs['io']['mori_ep']['configs_by_mode'].keys())}), "
    f"AR(blocks={host_launch_specs['io']['custom_all_reduce']['max_blocks']}, thr={host_launch_specs['io']['custom_all_reduce']['threads_per_block']}), "
    f"GEMM_CSV={host_launch_specs['compute']['aiter_gemm']['total_rows']}, FMoE_CSV={host_launch_specs['compute']['aiter_fmoe']['total_rows']}, "
    f"MLA(kv_splits={host_launch_specs['compute']['mla_attention']['num_kv_splits_default']})"
)

# 2. ServerArgs AST extraction (CPU-safe, no GPU import)
log("Step 2/5: Extracting ServerArgs defaults & operator registry...")
server_args_defaults = {}
def _extract_server_args_from_file(py_path, require_server_args_name=False):
    if not os.path.isfile(py_path):
        return
    try:
        tree = ast.parse(open(py_path, "r", encoding="utf-8", errors="ignore").read())
    except Exception:
        return
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if require_server_args_name and node.name != "ServerArgs":
            continue
        for stmt in node.body:
            target_name = None
            val_node = None
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                ann_src = ""
                try:
                    ann_src = ast.unparse(stmt.annotation)
                except Exception:
                    ann_src = ""
                if ann_src.startswith("Derived["):
                    continue
                target_name = stmt.target.id
                val_node = stmt.value
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target_name = stmt.targets[0].id
                val_node = stmt.value
            if not target_name or target_name.startswith("_") or val_node is None:
                continue
            if isinstance(val_node, ast.Call):
                for kw in val_node.keywords:
                    if kw.arg == "default":
                        val_node = kw.value
                        break
            try:
                val = ast.literal_eval(val_node)
                if isinstance(val, (str, int, float, bool, type(None))):
                    server_args_defaults[target_name] = val
            except Exception:
                pass

if sgl_dir:
    _extract_server_args_from_file(os.path.join(sgl_dir, "srt", "server_args.py"), require_server_args_name=True)
    fields_dir = os.path.join(sgl_dir, "srt", "arg_groups", "fields")
    if os.path.isdir(fields_dir):
        for fn in sorted(os.listdir(fields_dir)):
            if fn.endswith(".py") and not fn.startswith("_"):
                _extract_server_args_from_file(os.path.join(fields_dir, fn), require_server_args_name=False)

# 3. Registry inventory (AST/regex scan of sglang/srt/layers + sgl_kernel)
registry_ops = []
reg_roots = []
if sgl_dir:
    reg_roots.append(("sglang", os.path.join(sgl_dir, "srt", "layers")))
    kdir = os.path.join(sgl_dir, "kernels")
    if os.path.isdir(kdir):
        reg_roots.append(("sglang.kernels", kdir))
if sglk_dir:
    reg_roots.append(("sgl_kernel", sglk_dir))

seen_reg = set()
_REG_DEF_RE = re.compile(
    r"def\s+([a-zA-Z0-9_]*(?:gemm|moe|mla|attn|rmsnorm|rope|quant|topk|allreduce|alltoall|sampler|cache)[a-zA-Z0-9_]*)\s*\("
)
for mod_label, root in reg_roots:
    if not os.path.isdir(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            fp = os.path.join(dirpath, fn)
            try:
                if os.path.getsize(fp) > 512_000:
                    continue
                src = open(fp, "r", encoding="utf-8", errors="ignore").read()
                for m in _REG_DEF_RE.finditer(src):
                    op_nm = m.group(1)
                    if op_nm.startswith("_") or op_nm in seen_reg:
                        continue
                    seen_reg.add(op_nm)
                    registry_ops.append({
                        "name": op_nm,
                        "module": mod_label,
                        "file": os.path.relpath(fp, root),
                    })
                    if len(registry_ops) >= 600:
                        break
            except Exception:
                pass
        if len(registry_ops) >= 600:
            break

# 4. Scan target-arch .co / .hsaco binaries and unpack ALL HIP .so/.a fatbins
log(f"Step 3/5: Scanning {TARGET_ARCH} .co/.hsaco kernels & unpacking HIP .so/.a fatbins...")
search_dirs = []
seen_roots = set()
def _add_search(tag, path_cand):
    if path_cand and os.path.isdir(path_cand):
        rp = os.path.realpath(path_cand)
        if rp not in seen_roots:
            seen_roots.add(rp)
            search_dirs.append((tag, rp))

if aiter_dir:
    _add_search("aiter_co", aiter_dir)
    _add_search("aiter_co", os.path.join(os.path.dirname(aiter_dir), "hsa"))
    _add_search("aiter_co", os.path.join(aiter_dir, "jit", "build"))
if aiter_meta_dir:
    _add_search("aiter_co", aiter_meta_dir)
    _add_search("aiter_co", os.path.join(aiter_meta_dir, "hsa"))
for ws_hsa in (
    "/sgl-workspace/aiter", "/sgl-workspace/aiter/hsa", "/workspace/aiter/hsa", "/app/aiter/hsa",
    "/sgl-workspace/aiter/aiter/jit/build", "/root/.aiter",
):
    _add_search("aiter_co", ws_hsa)
if mori_dir:
    _add_search("mori_co", mori_dir)
    mori_parent = os.path.dirname(os.path.dirname(mori_dir)) if os.path.basename(os.path.dirname(mori_dir)) == "python" else os.path.dirname(mori_dir)
    _add_search("mori_co", mori_parent)
    _add_search("mori_co", os.path.join(mori_parent, "build"))
for ws_mori in (
    "/sgl-workspace/mori", "/sgl-workspace/mori/build",
    "/workspace/mori", "/workspace/mori/build",
    "/app/mori", "/app/mori/build",
    "/root/.mori", "/root/.cache/mori", "/tmp/mori_jit",
):
    _add_search("mori_co", ws_mori)
if flydsl_dir:
    _add_search("flydsl_co", flydsl_dir)
    _add_search("flydsl_co", os.path.dirname(flydsl_dir))
for ws_fly in (
    "/sgl-workspace/flydsl", "/workspace/flydsl", "/app/flydsl",
    "/root/.flydsl", "/root/.cache/flydsl", "/tmp/flydsl",
):
    _add_search("flydsl_co", ws_fly)
if deepep_dir:
    _add_search("deepep_co", deepep_dir)
    _add_search("deepep_co", os.path.join(os.path.dirname(deepep_dir), "build"))
if sglk_dir:
    _add_search("sgl_kernel_so", sglk_dir)
if sgl_dir:
    _add_search("sglang_co", sgl_dir)
for triton_cache in ("/root/.triton", "/tmp/.triton"):
    _add_search("triton_cache", triton_cache)
for rocm_sub, src_tag in (
    ("/opt/rocm/lib/hipblaslt/library", "hipblaslt"),
    ("/opt/rocm/lib/rocblas/library", "rocblas"),
):
    _add_search(src_tag, rocm_sub)

# Explicit high-value ROCm collective / activation / ATen binary files (.so / .a) to unbundle if present
explicit_comm_libs = []
for comm_lib, comm_tag in (
    ("/opt/rocm/lib/librccl.so", "rccl_comm"),
    ("/opt/rocm/lib/librocshmem.a", "rocshmem_comm"),
    ("/opt/rocm/lib/librocshmem.so", "rocshmem_comm"),
    ("/sgl-workspace/aiter/aiter/jit/module_activation.so", "aiter_co"),
):
    if os.path.isfile(comm_lib):
        explicit_comm_libs.append((comm_tag, os.path.realpath(comm_lib)))
# Locate libtorch_hip.so dynamically (no hardcoded venv version) for real ATen glue_stream kernels
try:
    import torch as _t_mod
    _lt_cand = os.path.join(os.path.dirname(_t_mod.__file__), "lib", "libtorch_hip.so")
    if os.path.isfile(_lt_cand):
        explicit_comm_libs.append(("torch_aten_so", os.path.realpath(_lt_cand)))
except Exception:
    for _lt_glob in ("/opt/venv/lib/python*/site-packages/torch/lib/libtorch_hip.so", "/usr/local/lib/python*/dist-packages/torch/lib/libtorch_hip.so"):
        import glob as _lt_g
        for _hit in _lt_g.glob(_lt_glob):
            if os.path.isfile(_hit):
                explicit_comm_libs.append(("torch_aten_so", os.path.realpath(_hit)))
                break

entries = []
co_candidates = []  # (priority, src_abs_or_None, entry_idx, raw_bytes_or_None, companion_roles)
seen_paths = set()
seen_so_keys = set()
skipped_wrong_arch = 0
so_scanned = 0
fatbin_extracted = 0
fatbin_so_unpacked = 0


def _classify_fatbin_tu(so_fn, elf_info):
    """Classify an unbundled AMDGPU .co TU using its real NT_AMDGPU_METADATA / .symtab kernel names."""
    kernels = elf_info.get("kernels") or []
    _util_toks = ("flush_icache", "flush_cache", "__ockl_", "__assert_fail", "_zn14__hip_bfloat16", "_znk14__hip_bfloat16")
    role_priority = {
        "mori_comm": 100,
        "allreduce_rmsnorm_qnt": 98,
        "allreduce_rmsnorm": 97,
        "allgather": 96,
        "reduce_scatter": 95,
        "comm_allreduce": 94,
        "mla_decode_mtp": 92,
        "mla_decode": 91,
        "fmha_prefill": 90,
        "paged_attn": 89,
        "fmoe_fp8_s2": 88,
        "fmoe_fp8_s1": 87,
        "fmoe_fp8": 86,
        "fmoe_bf16": 85,
        "topk": 84,
        "glue_activation": 83,
        "glue_rmsnorm": 82,
        "glue_rope_kv": 81,
        "glue_moe_align": 80,
        "glue_quant": 79,
        "glue_sampler": 78,
        "glue_stream": 77,
        "gemm_fp8": 75,
        "gemm_fp8_skinny": 74,
        "gemm_bf16": 73,
    }
    by_role = {}
    for k in kernels:
        kn = k.get("name") or k.get("symbol") or ""
        if not kn:
            continue
        kn_low = kn.lower()
        if any(t in kn_low for t in _util_toks):
            continue
        km = infer_meta(so_fn, symbol=kn, default_arch=TARGET_ARCH)
        if km["role"] == "other":
            km = infer_meta(kn, symbol=kn, default_arch=TARGET_ARCH)
        r = km["role"]
        # Prefer RING_SIMPLE / swiglu / cat / copy / mul / add canonical symbols inside each role bucket
        cand_rank = (
            1 if ("ring_simple" in kn_low or "swiglu" in kn_low or "catarray" in kn_low or "copy_kernel" in kn_low or "mulfunctor" in kn_low or "cudafunctor_add" in kn_low) else 0,
            1 if int(k.get("vgpr_count", 0) or 0) > 0 else 0,
        )
        if r not in by_role or cand_rank > by_role[r][2]:
            by_role[r] = (km, kn, cand_rank)
    if not by_role:
        fm = infer_meta(so_fn, default_arch=TARGET_ARCH)
        return fm, "", []
    non_other = [(r, (v[0], v[1])) for r, v in by_role.items() if r != "other"]
    if non_other:
        non_other.sort(key=lambda rv: (-role_priority.get(rv[0], 50), rv[0]))
        prim_role, (prim_meta, prim_sym) = non_other[0]
        companions = [(r, vm, vsym) for r, (vm, vsym) in non_other[1:]]
        return prim_meta, prim_sym, companions
    _, (prim_meta, prim_sym, _) = next(iter(by_role.items()))
    return prim_meta, prim_sym, []


diag_so_probes = []
diag_so_seen = set()
diag_rocm_tools = {
    "roc_obj_extract": _find_rocm_tool(("roc-obj-extract",)),
    "clang_offload_bundler": _find_rocm_tool(("clang-offload-bundler",)),
    "hipcc": _find_rocm_tool(("hipcc",)),
}
log(f"  ROCm tools: roc-obj-extract={diag_rocm_tools['roc_obj_extract'] or 'MISSING'}, clang-offload-bundler={diag_rocm_tools['clang_offload_bundler'] or 'MISSING'}, hipcc={diag_rocm_tools['hipcc'] or 'MISSING'}")


fatbin_truncation_events = []
fatbin_tus_dropped = 0


def _ingest_fatbin_file(fp, fn, src_tag, rel_origin, max_cos=None):
    global fatbin_extracted, fatbin_so_unpacked, fatbin_tus_dropped
    is_watch_lib = (
        src_tag in ("mori_co", "flydsl_co", "deepep_co")
        or any(w in fn.lower() for w in ("mori", "megamoe", "mega_moe", "flydsl", "dispatch", "combine", "deepep"))
    )
    req_max = FATBIN_MAX_COS if max_cos is None else int(max_cos)
    if req_max <= 0 or FATBIN_MAX_COS <= 0:
        eff_max_cos = 0
    else:
        eff_max_cos = max(req_max, 256) if is_watch_lib else req_max
    fb_probe = _probe_elf_fatbin_sections(fp) if not fn.lower().endswith(".a") else []
    _trunc = {}
    tus = extract_all_fatbin_cos_for_arch(fp, TARGET_ARCH, max_cos=eff_max_cos, trunc_out=_trunc)
    if int(_trunc.get("dropped_tus") or 0) > 0:
        _dropped = int(_trunc["dropped_tus"])
        fatbin_tus_dropped += _dropped
        fatbin_truncation_events.append({
            "file": fn,
            "source": src_tag,
            "limit": eff_max_cos,
            "extracted_tus": int(_trunc.get("extracted_tus") or len(tus)),
            "dropped_tus": _dropped,
        })
        log(f"    [FATBIN-TRUNC] {fn}: extracted {len(tus)} TUs, truncated {_dropped} additional {TARGET_ARCH} TUs (cap={eff_max_cos}; pass --max-cos 0 for unlimited)")
    if is_watch_lib:
        try:
            f_mb = os.path.getsize(fp) / (1024 * 1024)
        except OSError:
            f_mb = 0.0
        fb_desc = ", ".join(f"{sn}={sz/(1024*1024):.2f}MB" for sn, _, sz in fb_probe) if fb_probe else "NONE"
        top_secs = _inspect_elf_section_summary(fp, top_k=6) if not fn.lower().endswith(".a") else []
        top_desc = ", ".join(f"{sn}:{sz//1024}KB" for sn, sz in top_secs)
        tu_summary = []
        for _ti, _cb, _ei in tus[:6]:
            _kn = [k.get("name") or k.get("symbol") or "" for k in (_ei.get("kernels") or [])]
            _dc = [x for x in _kn if "dispatch" in x.lower() or "combine" in x.lower() or "megamoe" in x.lower()]
            tu_summary.append(f"tu{_ti}:{len(_cb)/1024:.0f}KB({len(_kn)}k,dc={len(_dc)})")
        log(f"    [DIAG-SO] {fn} ({f_mb:.2f} MB) | fatbin=[{fb_desc}] | extracted={len(tus)} {TARGET_ARCH} TUs {tu_summary} | top_secs=[{top_desc}]")
        _ds_key = (fn, round(f_mb, 3))
        if _ds_key not in diag_so_seen:
            diag_so_seen.add(_ds_key)
            diag_so_probes.append({
                "file": fn,
                "path": fp,
                "size_mb": round(f_mb, 3),
                "fatbin_sections": [{"name": sn, "size_bytes": sz} for sn, _, sz in fb_probe],
                "top_elf_sections": [{"name": sn, "size_bytes": sz} for sn, sz in top_secs],
                "extracted_tus": len(tus),
                "tu_sizes_kb": [round(len(_cb) / 1024.0, 1) for _, _cb, _ in tus[:16]],
                "sample_kernels": [
                    (k.get("name") or k.get("symbol") or "")
                    for _, _, _ei in tus[:4]
                    for k in (_ei.get("kernels") or [])[:6]
                ][:24],
            })
    if not tus:
        return
    fatbin_so_unpacked += 1
    stem_base = re.sub(r"(\.abi3|\.cpython-[^./]+)?(\.so(\.[0-9]+)*|\.a)$", "", fn, flags=re.IGNORECASE)
    stem_base = re.sub(r"[^a-zA-Z0-9._-]", "_", stem_base)
    for tu_idx, co_bytes, elf_info in tus:
        # Reject all-zero-VGPR stub TUs (e.g. flush_cache-only TUs or empty _gfx950 stubs inside gfx942 fatbins)
        _tu_ks = elf_info.get("kernels") or []
        if _tu_ks and all(int(k.get("vgpr_count", 0) or 0) <= 0 for k in _tu_ks):
            continue
        fmeta, prim_sym, companions = _classify_fatbin_tu(fn, elf_info)
        # Drop utility-only TUs with no meaningful kernel role
        if fmeta["role"] == "other" and any(t in (prim_sym or "").lower() for t in ("flush_icache", "flush_cache")):
            continue
        # For giant libtorch_hip.so, keep only glue_stream ATen TUs (cat/copy/mul/add) to stay compact
        if src_tag == "torch_aten_so" and fmeta["role"] != "glue_stream":
            continue
        max_tu_bytes = 256 * 1024 * 1024
        if len(co_bytes) > max_tu_bytes:
            log(f"    [SKIP-SIZE] Oversized fatbin TU from {fn} ({len(co_bytes)/(1024*1024):.1f} MB > {max_tu_bytes//(1024*1024)} MB cap)")
            continue
        fatbin_extracted += 1
        sym_slug = re.sub(r"[^a-zA-Z0-9_]", "_", prim_sym)[:28].strip("_") if prim_sym else ""
        suffix = f"_{sym_slug}_tu{tu_idx}" if (sym_slug and len(tus) > 1) else (f"_tu{tu_idx}" if len(tus) > 1 else "")
        co_fn = f"{stem_base}{suffix}_{TARGET_ARCH}_fb.co"
        k_names = [k.get("name") or k.get("symbol") or "" for k in (elf_info.get("kernels") or []) if (k.get("name") or k.get("symbol"))]
        src_label = (
            "mori_fatbin_co" if src_tag == "mori_co"
            else "flydsl_fatbin_co" if src_tag == "flydsl_co"
            else "deepep_fatbin_co" if src_tag == "deepep_co"
            else "aiter_fatbin_co" if src_tag == "aiter_co"
            else "sgl_kernel_fatbin_co" if src_tag == "sgl_kernel_so"
            else f"{src_tag}_fatbin_co"
        )
        fentry = {
            "id": f"{CATALOG_ID}:fatbin:{len(entries)}",
            "filename": co_fn,
            "arch": TARGET_ARCH,
            "role": fmeta["role"],
            "precision": fmeta["precision"],
            "source": src_label,
            "rel_path": "",
            "origin_path": rel_origin,
            "has_binary": False,
            "tile_m": fmeta["tile_m"],
            "tile_n": fmeta["tile_n"],
            "tile_k": fmeta["tile_k"],
            "split_k": fmeta["split_k"],
            "head_dim": fmeta["head_dim"],
            "q_seqlen": fmeta["q_seqlen"],
            "gqa_ratio": fmeta["gqa_ratio"],
            "size_bytes": len(co_bytes),
            "sha256": "",
            "symbol": prim_sym,
            "has_dwarf": bool(elf_info.get("has_dwarf")),
            "lds_bytes": int(elf_info.get("lds_bytes", 0)),
            "vgpr_count": int(elf_info.get("vgpr_count", 0)),
            "sgpr_count": int(elf_info.get("sgpr_count", 0)),
            "wave_size": int(elf_info.get("wave_size", 64) or 64),
            "extra": {
                "source_kind": "hip_fatbin",
                "origin_library": fn,
                "tu_index": tu_idx,
                "kernel_count": len(k_names),
                "kernels": k_names[:32],
            },
        }
        fidx = len(entries)
        entries.append(fentry)
        r = fmeta["role"]
        if r in ("mori_comm", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt", "comm_allreduce"):
            prio = 185
        elif r.startswith(("glue_", "topk", "mla_", "fmoe_", "fmha_", "paged_", "gemm_")):
            prio = 170
        else:
            prio = 110
        if src_tag in ("mori_co", "deepep_co", "aiter_co", "sgl_kernel_so"):
            prio += 10
        if MODEL_USES_TP_AR and r in ("comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt") and f"n{MODEL_HIDDEN_DIM}" in co_fn.lower():
            prio += 45
            fentry["extra"]["tp_ar_hidden_match"] = True
        if BUNDLE_REQUIRED_ROLES and r in BUNDLE_REQUIRED_ROLES:
            prio += 25
        if r == "glue_stream" and any(k in (prim_sym or "").lower() for k in ("catarray", "copy_kernel", "mulfunctor", "cudafunctor_add")):
            prio += 15
        if r in ("allgather", "reduce_scatter"):
            prio += 20
        co_candidates.append((prio, None, fidx, co_bytes, companions))


for src_tag, root in search_dirs:
    if not os.path.isdir(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS
            and not (extract_explicit_gfx(d) and extract_explicit_gfx(d) != TARGET_ARCH)
        ]
        dir_gfx = extract_explicit_gfx(dirpath)
        if dir_gfx and dir_gfx != TARGET_ARCH:
            continue

        for fn in sorted(filenames):
            low_fn = fn.lower()
            is_co = low_fn.endswith((".co", ".hsaco"))
            is_so_or_a = (
                (not is_co)
                and (
                    low_fn.endswith(".so")
                    or ".so." in low_fn
                    or (low_fn.endswith(".a") and src_tag in ("mori_co", "flydsl_co", "deepep_co", "aiter_co"))
                )
                and src_tag in ("aiter_co", "sgl_kernel_so", "sglang_co", "mori_co", "flydsl_co", "deepep_co", "triton_cache")
            )
            if not is_co and not is_so_or_a:
                continue

            # Fast pre-filter: skip any file explicitly tagged for another gfx arch BEFORE stat/read
            fn_gfx = extract_explicit_gfx(low_fn)
            if fn_gfx and fn_gfx != TARGET_ARCH:
                skipped_wrong_arch += 1
                continue
            # In hipblaslt/rocblas, require explicit TARGET_ARCH tag in filename or dirpath
            if src_tag in ("hipblaslt", "rocblas") and fn_gfx != TARGET_ARCH and dir_gfx != TARGET_ARCH:
                skipped_wrong_arch += 1
                continue

            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            rp_fp = os.path.realpath(fp)
            if rp_fp in seen_paths:
                continue
            seen_paths.add(rp_fp)

            if is_co:
                try:
                    sz = os.path.getsize(fp)
                except OSError:
                    continue
                if sz <= 64:
                    continue
                meta = infer_meta(fn, default_arch=TARGET_ARCH if (dir_gfx == TARGET_ARCH or fn_gfx == TARGET_ARCH) else "")
                if meta["arch"] not in (TARGET_ARCH, "shared"):
                    skipped_wrong_arch += 1
                    continue
                rel_src = os.path.relpath(fp, root)
                entry = {
                    "id": f"{CATALOG_ID}:{src_tag}:{len(entries)}",
                    "filename": fn,
                    "arch": meta["arch"],
                    "role": meta["role"],
                    "precision": meta["precision"],
                    "source": src_tag,
                    "rel_path": "",
                    "origin_path": rel_src,
                    "has_binary": False,
                    "tile_m": meta["tile_m"],
                    "tile_n": meta["tile_n"],
                    "tile_k": meta["tile_k"],
                    "split_k": meta["split_k"],
                    "head_dim": meta["head_dim"],
                    "q_seqlen": meta["q_seqlen"],
                    "gqa_ratio": meta["gqa_ratio"],
                    "size_bytes": sz,
                    "sha256": "",
                    "symbol": "",
                }
                idx = len(entries)
                entries.append(entry)

                # Priority favors AITER / MORI / DeepEP / SGLang .co over generic ROCm Tensile .hsaco
                prio = 0
                if src_tag in ("aiter_co", "mori_co", "flydsl_co", "deepep_co"):
                    prio += 95
                elif src_tag in ("sglang_co", "triton_cache"):
                    prio += 70
                elif src_tag == "hipblaslt":
                    prio += 20
                elif src_tag == "rocblas":
                    prio += 10
                if meta["arch"] == TARGET_ARCH:
                    prio += 15
                if entry["role"] != "other":
                    prio += 30
                if entry["role"].startswith(("glue_", "fmoe_", "mla_", "gemm_fp8", "allreduce", "comm_", "mori_", "topk", "fmha_", "paged_")):
                    prio += 25
                if MODEL_USES_TP_AR and entry["role"] in ("comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt") and f"n{MODEL_HIDDEN_DIM}" in fn.lower():
                    prio += 45
                    entry.setdefault("extra", {})["tp_ar_hidden_match"] = True
                if BUNDLE_REQUIRED_ROLES and entry["role"] in BUNDLE_REQUIRED_ROLES:
                    prio += 25
                if sz <= 512 * 1024:
                    prio += 12
                elif sz <= 2 * 1024 * 1024:
                    prio += 5
                co_candidates.append((prio, fp, idx, None, []))

            elif is_so_or_a:
                so_scanned += 1
                rel_origin = os.path.relpath(fp, root)
                if not low_fn.endswith(".a"):
                    sym_hits = scan_so_symbols_fast(fp, max_hits=24)
                    for sym in sym_hits:
                        k_so = (fn, sym)
                        if k_so in seen_so_keys:
                            continue
                        seen_so_keys.add(k_so)
                        meta = infer_meta(fn, symbol=sym, default_arch=TARGET_ARCH)
                        if meta["role"] == "other":
                            continue
                        if meta["arch"] not in (TARGET_ARCH, "shared"):
                            continue
                        entries.append({
                            "id": f"{CATALOG_ID}:so:{len(entries)}",
                            "filename": f"{fn}::{sym}",
                            "arch": meta["arch"],
                            "role": meta["role"],
                            "precision": meta["precision"],
                            "source": "mori_so" if src_tag == "mori_co" else ("sgl_kernel_so" if "sgl" in src_tag else "aiter_so"),
                            "rel_path": "",
                            "origin_path": rel_origin,
                            "has_binary": False,
                            "tile_m": meta["tile_m"],
                            "tile_n": meta["tile_n"],
                            "tile_k": meta["tile_k"],
                            "split_k": meta["split_k"],
                            "head_dim": meta["head_dim"],
                            "q_seqlen": meta["q_seqlen"],
                            "gqa_ratio": meta["gqa_ratio"],
                            "size_bytes": 0,
                            "sha256": "",
                            "symbol": sym,
                        })
                # Unbundle ALL real TARGET_ARCH .co translation units from any .so/.a containing .hip_fatbin!
                _ingest_fatbin_file(fp, fn, src_tag, rel_origin, max_cos=FATBIN_MAX_COS)

# Also unbundle ROCm collective libraries (librccl.so / librocshmem.a) with generous per-lib TU cap (or unlimited if --max-cos 0)
for comm_tag, comm_fp in explicit_comm_libs:
    if comm_fp in seen_paths:
        continue
    seen_paths.add(comm_fp)
    so_scanned += 1
    _comm_cap = 0 if FATBIN_MAX_COS <= 0 else max(128, FATBIN_MAX_COS)
    _ingest_fatbin_file(comm_fp, os.path.basename(comm_fp), comm_tag, comm_fp, max_cos=_comm_cap)

# Step 3b: Image-wide forensic audit for MORI (dispatch/combine) & MegaMoE / FlyDSL
log("Step 3b/5: Running image-wide forensic audit for MORI (dispatch/combine) & MegaMoE / FlyDSL...")
audit_roots = []
for _ar in (
    "/sgl-workspace", "/workspace", "/app", "/root", "/tmp",
    "/opt/mori", "/opt/flydsl", "/opt/aiter",
    mori_dir, flydsl_dir, aiter_dir, sgl_dir, sglk_dir,
    *[p for p in sys.path if p and ("site-packages" in p or "dist-packages" in p)],
):
    if _ar and os.path.isdir(_ar):
        _rp = os.path.realpath(_ar)
        if _rp not in audit_roots and not any(_rp.startswith(existing + os.sep) for existing in audit_roots):
            audit_roots.append(_rp)

mori_audit = {"co_files": [], "so_a_files": [], "bc_mlir_files": [], "hip_cu_files": [], "py_json_files": []}
megamoe_audit = {"co_files": [], "so_a_files": [], "bc_mlir_files": [], "hip_cu_files": [], "py_json_files": []}
audit_seen = set()
for _ar in audit_roots:
    for _dp, _dns, _fns in os.walk(_ar):
        _dns[:] = [d for d in _dns if d not in (".git", "__pycache__", "node_modules", ".cache/pip")]
        _dp_low = _dp.lower()
        for _fn in sorted(_fns):
            _low = _fn.lower()
            _full_low = _dp_low + "/" + _low
            is_mori_hit = ("mori" in _full_low) or ("dispatch_combine" in _full_low) or ("ep_dispatch" in _low) or ("ep_combine" in _low)
            is_mega_hit = ("megamoe" in _full_low) or ("mega_moe" in _full_low) or ("flydsl" in _full_low)
            if not is_mori_hit and not is_mega_hit:
                continue
            _fp = os.path.join(_dp, _fn)
            if os.path.islink(_fp):
                continue
            _rp = os.path.realpath(_fp)
            if _rp in audit_seen:
                continue
            audit_seen.add(_rp)
            try:
                _sz = os.path.getsize(_rp)
            except OSError:
                _sz = 0
            _rec = {"path": _rp, "size_kb": round(_sz / 1024.0, 1)}
            def _bucket_and_ingest(bucket_dict, tag_label):
                if _low.endswith((".co", ".hsaco")):
                    bucket_dict["co_files"].append(_rec)
                    if _rp not in seen_paths and _sz > 64:
                        seen_paths.add(_rp)
                        _meta = infer_meta(_fn, default_arch=TARGET_ARCH)
                        if _meta["arch"] in (TARGET_ARCH, "shared"):
                            _e = {
                                "id": f"{CATALOG_ID}:audit_{tag_label}:{len(entries)}",
                                "filename": _fn,
                                "arch": _meta["arch"],
                                "role": "mori_comm" if tag_label == "mori" else (_meta["role"] if _meta["role"] != "other" else "fmoe_fp8"),
                                "precision": _meta["precision"],
                                "source": f"{tag_label}_audit_co",
                                "rel_path": "",
                                "origin_path": _rp,
                                "has_binary": False,
                                "tile_m": _meta["tile_m"], "tile_n": _meta["tile_n"], "tile_k": _meta["tile_k"],
                                "split_k": _meta["split_k"], "head_dim": _meta["head_dim"],
                                "q_seqlen": _meta["q_seqlen"], "gqa_ratio": _meta["gqa_ratio"],
                                "size_bytes": _sz, "sha256": "", "symbol": "",
                            }
                            _idx = len(entries)
                            entries.append(_e)
                            co_candidates.append((215, _rp, _idx, None, []))
                            log(f"    [AUDIT-FOUND-CO] Ingested newly discovered {tag_label} .co: {_rp} ({_sz/1024:.1f} KB)")
                elif _low.endswith(".so") or ".so." in _low or _low.endswith(".a"):
                    _fb = _probe_elf_fatbin_sections(_rp) if not _low.endswith(".a") else []
                    _rec_so = {**_rec, "fatbin_mb": round(sum(s for _, _, s in _fb) / (1024 * 1024), 2)}
                    bucket_dict["so_a_files"].append(_rec_so)
                    if _rp not in seen_paths:
                        seen_paths.add(_rp)
                        _watch_cap = 0 if FATBIN_MAX_COS <= 0 else max(256, FATBIN_MAX_COS)
                        _ingest_fatbin_file(_rp, _fn, "mori_co" if tag_label == "mori" else "flydsl_co", _rp, max_cos=_watch_cap)
                elif _low.endswith((".bc", ".mlir", ".ll", ".o")):
                    if len(bucket_dict["bc_mlir_files"]) < 40:
                        bucket_dict["bc_mlir_files"].append(_rec)
                elif _low.endswith((".hip", ".cu", ".cpp", ".hpp", ".h")):
                    if any(w in _full_low for w in ("dispatch", "combine", "megamoe", "mega_moe", "ep_", "kernel")):
                        if len(bucket_dict["hip_cu_files"]) < 40:
                            bucket_dict["hip_cu_files"].append(_rec)
                elif _low.endswith((".py", ".json", ".csv")):
                    if any(w in _full_low for w in ("dispatch", "combine", "megamoe", "mega_moe", "moriep", "flydsl", "tuning")):
                        if len(bucket_dict["py_json_files"]) < 40:
                            bucket_dict["py_json_files"].append(_rec)
            if is_mori_hit:
                _bucket_and_ingest(mori_audit, "mori")
            if is_mega_hit:
                _bucket_and_ingest(megamoe_audit, "megamoe")

log("  === [FORENSIC AUDIT] MORI Dispatch/Combine & MegaMoE / FlyDSL ===")
log(f"    MORI files found: .co/.hsaco={len(mori_audit['co_files'])}, .so/.a={len(mori_audit['so_a_files'])}, .bc/.mlir/.o={len(mori_audit['bc_mlir_files'])}, dispatch/combine .hip/.hpp={len(mori_audit['hip_cu_files'])}, .py/.json={len(mori_audit['py_json_files'])}")
for _item in mori_audit["co_files"][:12]:
    log(f"      MORI .co : {_item['path']} ({_item['size_kb']} KB)")
for _item in mori_audit["so_a_files"][:15]:
    log(f"      MORI .so : {_item['path']} ({_item['size_kb']} KB, fatbin={_item.get('fatbin_mb', 0)} MB)")
for _item in mori_audit["hip_cu_files"][:10]:
    log(f"      MORI src : {_item['path']} ({_item['size_kb']} KB)")
log(f"    MegaMoE/FlyDSL files found: .co/.hsaco={len(megamoe_audit['co_files'])}, .so/.a={len(megamoe_audit['so_a_files'])}, .bc/.mlir/.o={len(megamoe_audit['bc_mlir_files'])}, .hip/.hpp={len(megamoe_audit['hip_cu_files'])}, .py/.json={len(megamoe_audit['py_json_files'])}")
for _item in megamoe_audit["co_files"][:12]:
    log(f"      MegaMoE .co : {_item['path']} ({_item['size_kb']} KB)")
for _item in megamoe_audit["so_a_files"][:12]:
    log(f"      MegaMoE .so : {_item['path']} ({_item['size_kb']} KB, fatbin={_item.get('fatbin_mb', 0)} MB)")
for _item in megamoe_audit["bc_mlir_files"][:8]:
    log(f"      MegaMoE ir  : {_item['path']} ({_item['size_kb']} KB)")
for _item in megamoe_audit["py_json_files"][:10]:
    log(f"      MegaMoE py  : {_item['path']} ({_item['size_kb']} KB)")

# Also check if MORI EP dispatch/combine device .co binaries are still missing (MORI EPv1/v2 runtime-JIT)
# and compile targeted DeepSeek-R1 EP8 dispatch & combine TUs via CPU-only `hipcc --genco -g` (with DWARF!).
def _has_mori_ep_phase_co(phase_kw):
    for _prio, _fp, _idx, _ib, _comp in co_candidates:
        _e = entries[_idx]
        if _e.get("role") != "mori_comm" and "mori" not in (_e.get("filename") or "").lower():
            continue
        _klist = ((_e.get("extra") or {}).get("kernels") or [])
        _hay = f"{_e.get('filename', '')} {_e.get('symbol', '')} {' '.join(_klist)}".lower()
        if phase_kw in _hay:
            return True
    return False


def _unbundle_hipcc_genco_bytes(raw_path, target_arch):
    """Unbundle __CLANG_OFFLOAD_BUNDLE__ / CCOB output from `hipcc --genco` into raw AMDGPU ELF64 bytes."""
    raw = open(raw_path, "rb").read()
    if raw[:4] == b"\x7fELF":
        einfo = inspect_amdgpu_co_bytes(raw)
        if einfo.get("is_amdgpu"):
            return raw, einfo
    cands = []
    cands.extend(_parse_uncompressed_clang_bundles(raw, target_arch))
    ccob_cos, z_sl = _decompress_ccob_blocks(raw, target_arch)
    cands.extend(ccob_cos)
    if not cands or z_sl:
        cands.extend(_unbundle_via_rocm_tools(raw_path, target_arch, zstd_slices=z_sl, max_cos=32))
    for cb in cands:
        if len(cb) > 64 and cb[:4] == b"\x7fELF":
            einfo = inspect_amdgpu_co_bytes(cb)
            if einfo.get("is_amdgpu") and einfo.get("kernels"):
                return cb, einfo
    return b"", {}


hipcc_attempts = []
flydsl_jit_attempts = []
_need_disp = not _has_mori_ep_phase_co("dispatch")
_need_comb = not _has_mori_ep_phase_co("combine")
if not MODEL_USES_EP:
    hipcc_attempts.append({"component": "mori_ep_intranode", "ok": False, "skipped": True, "reason": f"ep_disabled:{MODEL_PARALLEL}(ep={MODEL_EP_SIZE},moe={MODEL_IS_MOE})"})
    log(f"    [DIAG-MORI-JIT] Skipped: EP disabled (parallel={MODEL_PARALLEL}, ep_size={MODEL_EP_SIZE}, is_moe={MODEL_IS_MOE})")
elif _need_disp or _need_comb:
    _hipcc = diag_rocm_tools["hipcc"]
    _mori_src_roots = []
    for _mr in (
        (os.path.dirname(os.path.dirname(mori_dir)) if (mori_dir and os.path.basename(os.path.dirname(mori_dir)) == "python") else (os.path.dirname(mori_dir) if mori_dir else "")),
        os.path.join(mori_dir, "_jit-sources") if mori_dir else "",
        mori_dir,
        "/sgl-workspace/mori",
        "/workspace/mori",
        "/app/mori",
    ):
        if _mr and os.path.isdir(_mr):
            _rp = os.path.realpath(_mr)
            if _rp not in _mori_src_roots:
                _mori_src_roots.append(_rp)

    _mori_jit_root = next(
        (_r for _r in _mori_src_roots if os.path.isfile(os.path.join(_r, "src", "ops", "kernels", "ep_common.hip"))),
        "",
    )
    log(f"    [DIAG-MORI-JIT] Missing MORI AOT .co (dispatch={_need_disp}, combine={_need_comb}). hipcc={_hipcc or 'MISSING'}, mori_jit_root={_mori_jit_root or 'NONE'}")

    _compile_jobs = []
    if _hipcc and _mori_jit_root:
        if _need_disp:
            _disp_src = (
                '#include "src/ops/kernels/ep_common.hip"\n'
                'MORI_DEFINE_GPU_STATES\n'
                'WRAP_BOOL_ENTRY(EpDispatchIntraNodeKernel, bf16, hip_bfloat16, false)\n'
                'MORI_FP8_FNUZ(WRAP_BOOL_ENTRY(EpDispatchIntraNodeKernel, fp8_fnuz, __hip_fp8_e4m3_fnuz, false))\n'
                'MORI_FP8_OCP(WRAP_BOOL_ENTRY(EpDispatchIntraNodeKernel, fp8_ocp, __hip_fp8_e4m3, false))\n'
                'WRAP_BOOL(EpDispatchIntraNodeLLKernel, bf16, hip_bfloat16, false)\n'
                'MORI_FP8_FNUZ(WRAP_BOOL(EpDispatchIntraNodeLLKernel, fp8_fnuz, __hip_fp8_e4m3_fnuz, false))\n'
                'MORI_FP8_OCP(WRAP_BOOL(EpDispatchIntraNodeLLKernel, fp8_ocp, __hip_fp8_e4m3, false))\n'
            )
            _compile_jobs.append(("dispatch", f"mori_ep_intranode_dispatch_{TARGET_ARCH}_jit.co", _disp_src, "src/ops/kernels/ep_intranode.hip (targeted dispatch)"))
        if _need_comb:
            _comb_src = (
                '#include "src/ops/kernels/ep_common.hip"\n'
                'MORI_DEFINE_GPU_STATES\n'
                'WRAP_BOOL3_ENTRY(EpCombineIntraNodeKernel, bf16_p2p, hip_bfloat16, true, false, false)\n'
                'WRAP_BOOL3_ENTRY(EpCombineIntraNodeKernel, bf16_nop2p, hip_bfloat16, false, false, false)\n'
                'MORI_FP8_ANY(WRAP_BOOL4_ENTRY(EpCombineIntraNodeKernel, bf16_nop2p_fp8_blockwise, hip_bfloat16, false, false, false, true))\n'
            )
            _compile_jobs.append(("combine", f"mori_ep_intranode_combine_{TARGET_ARCH}_jit.co", _comb_src, "src/ops/kernels/ep_intranode.hip (targeted combine)"))

        def _run_mori_compile(job):
            _phase, _co_fn, _src_code, _origin_label = job
            _src_fp = os.path.join(OUT_DIR, f"_mori_jit_{_phase}_{os.getpid()}.hip")
            _out_hsaco = os.path.join(OUT_DIR, f"_mori_jit_{_phase}_{os.getpid()}.hsaco")
            _t0 = time.time()
            try:
                with open(_src_fp, "w", encoding="utf-8") as _sf:
                    _sf.write(_src_code)
                _inc_flags = []
                for _inc in (os.path.join(_mori_jit_root, "include"), _mori_jit_root, "/opt/rocm/include"):
                    if os.path.isdir(_inc):
                        _inc_flags.extend(["-I", _inc])
                _extra_defs = ["-DHIP_ENABLE_GFX950_OCP_BUILTINS=1"] if "gfx950" in TARGET_ARCH else []
                _cmd = [
                    _hipcc, "--genco", f"--offload-arch={TARGET_ARCH}",
                    "-std=c++17", "-O2", "-g",
                    "-D__HIP_PLATFORM_AMD__", "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
                    *_extra_defs, *_inc_flags, _src_fp, "-o", _out_hsaco,
                ]
                _res = subprocess.run(_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=150, check=False)
                _err_snip = (_res.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()[:8]
                _dt = round(time.time() - _t0, 2)
                if _res.returncode == 0 and os.path.isfile(_out_hsaco) and os.path.getsize(_out_hsaco) > 64:
                    _co_bytes, _einfo = _unbundle_hipcc_genco_bytes(_out_hsaco, TARGET_ARCH)
                    if _co_bytes and _einfo.get("kernels"):
                        return (True, _phase, _co_fn, _origin_label, _co_bytes, _einfo, _dt, [])
                    return (False, _phase, _co_fn, _origin_label, b"", {}, _dt, ["no_amdgpu_kernels_after_unbundle"])
                return (False, _phase, _co_fn, _origin_label, b"", {}, _dt, _err_snip)
            except Exception as _exc:
                return (False, _phase, _co_fn, _origin_label, b"", {}, round(time.time() - _t0, 2), [str(_exc)])
            finally:
                for _tmp in (_src_fp, _out_hsaco):
                    try:
                        if os.path.exists(_tmp):
                            os.unlink(_tmp)
                    except OSError:
                        pass

        with ThreadPoolExecutor(max_workers=max(1, len(_compile_jobs))) as _pool:
            _results = list(_pool.map(_run_mori_compile, _compile_jobs))
        for _ok, _phase, _co_fn, _origin_label, _co_bytes, _einfo, _dt, _err_snip in _results:
            if _ok:
                _fmeta, _psym, _comp = _classify_fatbin_tu(_co_fn, _einfo)
                _k_names = [k.get("name") or k.get("symbol") or "" for k in _einfo["kernels"] if (k.get("name") or k.get("symbol"))]
                _fentry = {
                    "id": f"{CATALOG_ID}:mori_jit:{len(entries)}",
                    "filename": _co_fn,
                    "arch": TARGET_ARCH,
                    "role": "mori_comm",
                    "precision": "fp8" if _phase == "dispatch" else "bf16",
                    "source": "mori_hipcc_jit_co",
                    "rel_path": "",
                    "origin_path": _origin_label,
                    "has_binary": False,
                    "tile_m": 0, "tile_n": 0, "tile_k": 0, "split_k": False,
                    "head_dim": 0, "q_seqlen": 0, "gqa_ratio": 0,
                    "size_bytes": len(_co_bytes),
                    "sha256": "",
                    "symbol": _psym or (_k_names[0] if _k_names else ""),
                    "has_dwarf": bool(_einfo.get("has_dwarf")),
                    "lds_bytes": int(_einfo.get("lds_bytes", 0)),
                    "vgpr_count": int(_einfo.get("vgpr_count", 0)),
                    "agpr_count": int(_einfo.get("agpr_count", 0)),
                    "sgpr_count": int(_einfo.get("sgpr_count", 0)),
                    "private_bytes": int(_einfo.get("private_bytes", 0)),
                    "wave_size": int(_einfo.get("wave_size", 64) or 64),
                    "max_flat_workgroup_size": int(_einfo.get("max_flat_workgroup_size", 0)),
                    "reqd_workgroup_size": list(_einfo.get("reqd_workgroup_size") or []),
                    "kernarg_segment_size": int(_einfo.get("kernarg_segment_size", 0)),
                    "waves_per_block": int(_einfo.get("waves_per_block", 0)),
                    "extra": {
                        "source_kind": "hipcc_offline_jit",
                        "mori_phase": _phase,
                        "origin_source": _origin_label,
                        "kernel_count": len(_k_names),
                        "kernels": _k_names[:64],
                        "compile_elapsed_s": _dt,
                    },
                }
                _fidx = len(entries)
                entries.append(_fentry)
                co_candidates.append((230, None, _fidx, _co_bytes, _comp))
                hipcc_attempts.append({"phase": _phase, "file": _co_fn, "ok": True, "kernels": len(_k_names), "has_dwarf": bool(_einfo.get("has_dwarf")), "size_kb": round(len(_co_bytes) / 1024.0, 1), "elapsed_s": _dt})
                log(f"    [DIAG-MORI-JIT] Compiled via CPU hipcc --genco -g in {_dt}s: {_co_fn} ({len(_k_names)} kernels, dwarf={_einfo.get('has_dwarf')}, {len(_co_bytes)/1024:.1f} KB)")
            else:
                hipcc_attempts.append({"phase": _phase, "file": _co_fn, "ok": False, "elapsed_s": _dt, "stderr_head": _err_snip})
                log(f"    [DIAG-MORI-JIT] hipcc failed on {_co_fn} ({_dt}s): {' | '.join(_err_snip[:3])}")
    elif _hipcc:
        # Fallback: scan for standalone ep_*.hip files if ep_common.hip layout is different
        _hip_srcs = []
        for _root in _mori_src_roots:
            for _dp, _dns, _fns in os.walk(_root):
                _dns[:] = [d for d in _dns if d not in _SKIP_DIRS and d != "tests" and d != "test"]
                for _fn in sorted(_fns):
                    _low = _fn.lower()
                    if _low.endswith((".hip", ".cu")) and any(w in (_dp.lower() + "/" + _low) for w in ("ep_intranode", "ep_internode", "ep_async_ll", "ep_local_expert_count", "dispatch_combine", "ep_dispatch", "ep_combine")):
                        _hip_srcs.append((_root, os.path.join(_dp, _fn)))
        for _mroot, _hip_fp in _hip_srcs[:2]:
            _out_co = os.path.join(OUT_DIR, f"_mori_jit_fb_{os.getpid()}.hsaco")
            try:
                _res = subprocess.run(
                    [_hipcc, "--genco", f"--offload-arch={TARGET_ARCH}", "-O2", "-g", "-std=c++17", "-D__HIP_PLATFORM_AMD__", "-DHIP_ENABLE_WARP_SYNC_BUILTINS", f"-I{os.path.join(_mroot, 'include')}", f"-I{_mroot}", _hip_fp, "-o", _out_co],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, check=False,
                )
                if _res.returncode == 0 and os.path.isfile(_out_co) and os.path.getsize(_out_co) > 64:
                    _co_bytes, _einfo = _unbundle_hipcc_genco_bytes(_out_co, TARGET_ARCH)
                    if _co_bytes and _einfo.get("kernels"):
                        _fmeta, _psym, _comp = _classify_fatbin_tu(os.path.basename(_hip_fp), _einfo)
                        _k_names = [k.get("name") or k.get("symbol") or "" for k in _einfo["kernels"] if (k.get("name") or k.get("symbol"))]
                        _co_fn = f"mori_{os.path.splitext(os.path.basename(_hip_fp))[0]}_{TARGET_ARCH}_jit.co"
                        _fidx = len(entries)
                        entries.append({
                            "id": f"{CATALOG_ID}:mori_jit:{_fidx}", "filename": _co_fn, "arch": TARGET_ARCH,
                            "role": "mori_comm", "precision": _fmeta.get("precision") or "bf16",
                            "source": "mori_hipcc_jit_co", "rel_path": "", "origin_path": os.path.relpath(_hip_fp, _mroot),
                            "has_binary": False, "tile_m": 0, "tile_n": 0, "tile_k": 0, "split_k": False,
                            "head_dim": 0, "q_seqlen": 0, "gqa_ratio": 0, "size_bytes": len(_co_bytes),
                            "sha256": "", "symbol": _psym or (_k_names[0] if _k_names else ""),
                            "has_dwarf": bool(_einfo.get("has_dwarf")), "lds_bytes": int(_einfo.get("lds_bytes", 0)),
                            "vgpr_count": int(_einfo.get("vgpr_count", 0)), "sgpr_count": int(_einfo.get("sgpr_count", 0)),
                            "wave_size": int(_einfo.get("wave_size", 64) or 64),
                            "extra": {"source_kind": "hipcc_offline_jit", "kernel_count": len(_k_names), "kernels": _k_names[:64]},
                        })
                        co_candidates.append((230, None, _fidx, _co_bytes, _comp))
                        hipcc_attempts.append({"file": _hip_fp, "ok": True, "kernels": len(_k_names)})
            except Exception as _exc:
                hipcc_attempts.append({"file": _hip_fp, "ok": False, "error": str(_exc)})
            finally:
                try:
                    if os.path.exists(_out_co):
                        os.unlink(_out_co)
                except OSError:
                    pass

# Compile AITER FlyDSL intranode dispatch/combine kernels CPU-only (no GPU, bypasses rocminfo cleanly)
_flydsl_kernel_py = os.path.join(aiter_dir, "ops", "flydsl", "kernels", "flydsl_dispatch_combine_intranode_kernel.py") if aiter_dir else ""
if _flydsl_kernel_py and os.path.isfile(_flydsl_kernel_py) and not MODEL_USES_EP:
    flydsl_jit_attempts.append({"component": "flydsl_dispatch_combine_intranode_kernel", "ok": False, "skipped": True, "reason": f"ep_disabled:{MODEL_PARALLEL}(ep={MODEL_EP_SIZE},moe={MODEL_IS_MOE})"})
    log(f"    [DIAG-FLYDSL-JIT] Skipped: EP disabled (parallel={MODEL_PARALLEL}, ep_size={MODEL_EP_SIZE}, is_moe={MODEL_IS_MOE})")
elif _flydsl_kernel_py and os.path.isfile(_flydsl_kernel_py):
    import shutil as _shutil
    import tempfile as _tempfile
    _flydsl_tmp = _tempfile.mkdtemp(prefix="hsim_flydsl_jit_")
    try:
        _flydsl_env = dict(os.environ)
        _flydsl_env.update({
            "COMPILE_ONLY": "1",
            "FLYDSL_GPU_ARCH": TARGET_ARCH,
            "ARCH": TARGET_ARCH,
            "GPU_ARCHS": TARGET_ARCH,
            "CU_NUM": "256" if "gfx950" in TARGET_ARCH else "304",
            "MORI_GPU_ARCHS": TARGET_ARCH,
            "MORI_DEVICE_NIC": "mlx5",
            "MORI_DEBUG_INFO": "1",
            "FLYDSL_DEBUG_ENABLE_DEBUG_INFO": "1",
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
        })
        _flydsl_model_cfg = json.dumps({
            "npes": MODEL_EP_SIZE,
            "experts_per_rank": max(1, MODEL_EXPERTS_PER_RANK),
            "experts_per_token": max(1, MODEL_EXPERTS_PER_TOKEN),
            "hidden_dim": MODEL_HIDDEN_DIM,
            "scale_dim": MODEL_SCALE_DIM,
        })
        _flydsl_child = r"""
import inspect, json, os, re, sys, time, types
import torch

aiter_pkg_dir, target_arch, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
mcfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].strip() else {}
_npes = int(mcfg.get("npes") or 8)
_epr = int(mcfg.get("experts_per_rank") or 32)
_ept = int(mcfg.get("experts_per_token") or 8)
_hdim = int(mcfg.get("hidden_dim") or 7168)
_sdim = int(mcfg.get("scale_dim") or max(1, (_hdim + 127) // 128))

# Register lightweight namespace package stubs so aiter/__init__.py -> chip_info -> rocminfo never runs
for _mn, _mp in (
    ("aiter", aiter_pkg_dir),
    ("aiter.ops", os.path.join(aiter_pkg_dir, "ops")),
    ("aiter.ops.flydsl", os.path.join(aiter_pkg_dir, "ops", "flydsl")),
    ("aiter.ops.flydsl.kernels", os.path.join(aiter_pkg_dir, "ops", "flydsl", "kernels")),
):
    if _mn not in sys.modules:
        _pkg = types.ModuleType(_mn)
        _pkg.__path__ = [_mp]
        sys.modules[_mn] = _pkg

def _decode_mlir_elf(ir_text):
    for m in re.finditer(r'"((?:\\7[fF]ELF)(?:[^"\\]|\\.)*)"', ir_text):
        raw_s = m.group(1)
        out = bytearray()
        i, n = 0, len(raw_s)
        while i < n:
            if raw_s[i] == "\\" and i + 2 < n:
                hx = raw_s[i + 1 : i + 3]
                if all(c in "0123456789abcdefABCDEF" for c in hx):
                    out.append(int(hx, 16))
                    i += 3
                    continue
                elif raw_s[i + 1] in ("\\", '"'):
                    out.append(ord(raw_s[i + 1]))
                    i += 2
                    continue
            elif raw_s[i] == "\\" and i + 1 < n and raw_s[i + 1] in ("\\", '"'):
                out.append(ord(raw_s[i + 1]))
                i += 2
                continue
            out.append(ord(raw_s[i]))
            i += 1
        if len(out) > 64 and bytes(out[:4]) == b"\x7fELF":
            return bytes(out)
    return b""

results = []
try:
    from aiter.ops.flydsl.kernels import flydsl_dispatch_combine_intranode_kernel as fk
except Exception as _imp_err:
    print(json.dumps([{"phase": "import", "ok": False, "error": str(_imp_err)[:300]}]))
    sys.exit(0)

fp8_dt = torch.float8_e4m3fn if "gfx950" in target_arch else torch.float8_e4m3fnuz
variants = [
    ("dispatch", "dispatch_bf16", "bf16", f"flydsl_ep_intranode_dispatch_bf16_{target_arch}_jit.co", fk.make_dispatch_jit, dict(
        rank=0, npes=_npes, experts_per_rank=_epr, experts_per_token=_ept, hidden_dim=_hdim,
        max_tok_per_rank=4096, block_num=96, warp_num_per_block=8, data_type=torch.bfloat16,
    )),
    ("dispatch", "dispatch_fp8", "fp8", f"flydsl_ep_intranode_dispatch_fp8_{target_arch}_jit.co", fk.make_dispatch_jit, dict(
        rank=0, npes=_npes, experts_per_rank=_epr, experts_per_token=_ept, hidden_dim=_hdim,
        max_tok_per_rank=4096, block_num=96, warp_num_per_block=8, data_type=fp8_dt,
        scale_dim=_sdim, scale_type_size=4,
    )),
    ("combine", "combine_bf16", "bf16", f"flydsl_ep_intranode_combine_bf16_{target_arch}_jit.co", fk.make_combine_jit, dict(
        rank=0, npes=_npes, experts_per_token=_ept, hidden_dim=_hdim,
        max_tok_per_rank=4096, block_num=32, warp_num_per_block=8, data_type=torch.bfloat16,
    )),
    ("combine", "combine_bf16_fp8bw", "fp8", f"flydsl_ep_intranode_combine_bf16_fp8bw_{target_arch}_jit.co", fk.make_combine_jit, dict(
        rank=0, npes=_npes, experts_per_token=_ept, hidden_dim=_hdim,
        max_tok_per_rank=4096, block_num=32, warp_num_per_block=8, data_type=torch.bfloat16,
        skip_stage1=True, blockwise_fp8_transport=True,
    )),
]

for phase, variant, prec, fn, maker, kw in variants:
    t0 = time.time()
    rec = {"phase": phase, "variant": variant, "precision": prec, "filename": fn, "ok": False}
    try:
        jf = maker(**kw)
        sig = inspect.signature(jf.func)
        args = [0 for name in sig.parameters if name != "stream"]
        jf(*args)
        lc = getattr(jf, "_last_compiled", None)
        if not lc or len(lc) < 2 or not hasattr(lc[1], "_ir_text"):
            rec["error"] = "no_last_compiled_ir"
        else:
            elf_bytes = _decode_mlir_elf(lc[1]._ir_text)
            if not elf_bytes:
                rec["error"] = "no_elf_blob_in_mlir_ir"
            else:
                out_fp = os.path.join(out_dir, fn)
                with open(out_fp, "wb") as f:
                    f.write(elf_bytes)
                rec["ok"] = True
                rec["path"] = out_fp
                rec["size_bytes"] = len(elf_bytes)
    except Exception as exc:
        rec["error"] = str(exc)[:300]
    rec["elapsed_s"] = round(time.time() - t0, 2)
    results.append(rec)

print(json.dumps(results))
"""
        _fres = subprocess.run(
            [sys.executable, "-c", _flydsl_child, aiter_dir, TARGET_ARCH, _flydsl_tmp, _flydsl_model_cfg],
            env=_flydsl_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
            check=False,
        )
        _fout_lines = (_fres.stdout or b"").decode("utf-8", errors="replace").strip().splitlines()
        _frecs = None
        for _ln in reversed(_fout_lines):
            _ln = _ln.strip()
            if _ln.startswith("[") and _ln.endswith("]"):
                try:
                    _frecs = json.loads(_ln)
                    break
                except Exception:
                    pass
        if isinstance(_frecs, list):
            for _fr in _frecs:
                if _fr.get("ok") and _fr.get("path") and os.path.isfile(_fr["path"]):
                    with open(_fr["path"], "rb") as _ff:
                        _fbytes = _ff.read()
                    _feinfo = _inspect_elf_dwarf_and_meta(_fbytes)
                    _fk_names = [k.get("name") or k.get("symbol") or "" for k in (_feinfo.get("kernels") or []) if (k.get("name") or k.get("symbol"))]
                    if _fk_names:
                        _fidx = len(entries)
                        _fco_fn = _fr["filename"]
                        entries.append({
                            "id": f"{CATALOG_ID}:flydsl_jit:{_fidx}",
                            "filename": _fco_fn,
                            "arch": TARGET_ARCH,
                            "role": "mori_comm",
                            "precision": _fr.get("precision") or "bf16",
                            "source": "flydsl_mlir_jit_co",
                            "rel_path": "",
                            "origin_path": "aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py",
                            "has_binary": False,
                            "tile_m": 0, "tile_n": 0, "tile_k": 0, "split_k": False,
                            "head_dim": 0, "q_seqlen": 0, "gqa_ratio": 0,
                            "size_bytes": len(_fbytes),
                            "sha256": "",
                            "symbol": _fk_names[0],
                            "has_dwarf": bool(_feinfo.get("has_dwarf")),
                            "lds_bytes": int(_feinfo.get("lds_bytes", 0)),
                            "vgpr_count": int(_feinfo.get("vgpr_count", 0)),
                            "agpr_count": int(_feinfo.get("agpr_count", 0)),
                            "sgpr_count": int(_feinfo.get("sgpr_count", 0)),
                            "private_bytes": int(_feinfo.get("private_bytes", 0)),
                            "wave_size": int(_feinfo.get("wave_size", 64) or 64),
                            "max_flat_workgroup_size": int(_feinfo.get("max_flat_workgroup_size", 0)),
                            "reqd_workgroup_size": list(_feinfo.get("reqd_workgroup_size") or []),
                            "kernarg_segment_size": int(_feinfo.get("kernarg_segment_size", 0)),
                            "waves_per_block": int(_feinfo.get("waves_per_block", 0)),
                            "extra": {
                                "source_kind": "flydsl_mlir_offline_jit",
                                "flydsl_phase": _fr.get("phase"),
                                "flydsl_variant": _fr.get("variant"),
                                "compile_elapsed_s": _fr.get("elapsed_s"),
                                "kernel_count": len(_fk_names),
                                "kernels": _fk_names[:64],
                                "bypass_method": "COMPILE_ONLY=1 + aiter namespace stubs (no rocminfo)",
                            },
                        })
                        co_candidates.append((225, None, _fidx, _fbytes, []))
                        flydsl_jit_attempts.append({
                            "component": _fco_fn,
                            "variant": _fr.get("variant"),
                            "ok": True,
                            "kernels": len(_fk_names),
                            "has_dwarf": bool(_feinfo.get("has_dwarf")),
                            "size_kb": round(len(_fbytes) / 1024.0, 1),
                            "elapsed_s": _fr.get("elapsed_s"),
                        })
                        log(f"    [DIAG-FLYDSL-JIT] Compiled via CPU MLIR COMPILE_ONLY=1 in {_fr.get('elapsed_s')}s: {_fco_fn} ({len(_fk_names)} kernels, dwarf={_feinfo.get('has_dwarf')}, {len(_fbytes)/1024:.1f} KB)")
                    else:
                        flydsl_jit_attempts.append({"component": _fr.get("filename"), "variant": _fr.get("variant"), "ok": False, "error": "no_amdgpu_kernels_in_elf"})
                else:
                    flydsl_jit_attempts.append({"component": _fr.get("filename") or _fr.get("phase"), "variant": _fr.get("variant"), "ok": False, "error": _fr.get("error", "unknown")})
                    log(f"    [DIAG-FLYDSL-JIT] Failed {_fr.get('variant') or _fr.get('phase')}: {_fr.get('error', '')[:180]}")
        else:
            _ferr = (_fres.stderr or b"").decode("utf-8", errors="replace").strip()[-240:]
            flydsl_jit_attempts.append({"component": "flydsl_dispatch_combine_intranode_kernel", "ok": False, "rc": _fres.returncode, "error": _ferr or "no_json_output"})
            log(f"    [DIAG-FLYDSL-JIT] Subprocess failed rc={_fres.returncode}: {_ferr[:180]}")
    except Exception as _fe:
        flydsl_jit_attempts.append({"component": "flydsl_dispatch_combine_intranode_kernel", "ok": False, "error": str(_fe)[:240]})
        log(f"    [DIAG-FLYDSL-JIT] CPU-only FlyDSL compile error: {str(_fe)[:180]}")
    finally:
        try:
            _shutil.rmtree(_flydsl_tmp, ignore_errors=True)
        except OSError:
            pass

# Step 3d: CPU-only Real AITER Dispatch Recorder + Triton Blockscale GEMM AOT Compiler
dispatch_tables_payload = {
    "schema": "hsim.dispatch_tables.v1",
    "target_arch": TARGET_ARCH,
    "image_ref": IMAGE_REF,
    "image_digest": IMAGE_DIGEST,
    "triton_gemm_a8w8_blockscale": {},
    "triton_aot_gemm_cos": [],
    "aiter_fmoe": {},
    "tuned_csvs": {},
    "mla_decode": {},
    "fmha_prefill": {},
}
golden_dispatch_payload = {
    "schema": "hsim.golden_dispatch.v1",
    "target_arch": TARGET_ARCH,
    "image_digest": IMAGE_DIGEST,
    "samples": [],
}
if PACK_MODE in ("curated", "full") and aiter_dir and os.path.isdir(aiter_dir):
    import tempfile as _dt_tmp_mod
    import shutil as _dt_shutil
    _dt_tmp = _dt_tmp_mod.mkdtemp(prefix="hsim_aiter_dispatch_")
    try:
        _dt_cu = 256 if "gfx950" in TARGET_ARCH else 304
        _dt_h = int(MODEL_SPEC.get("hidden_dim") or 7168)
        _dt_e_tot = int(MODEL_SPEC.get("n_routed_experts") or 256)
        _dt_e_loc = int(MODEL_SPEC.get("experts_per_rank") or max(1, _dt_e_tot // max(1, int(MODEL_SPEC.get("ep_size") or 8))))
        _dt_topk = int(MODEL_SPEC.get("experts_per_token") or 8)
        _dt_script = os.path.join(_dt_tmp, "record_aiter_dispatch.py")
        _dt_code = (
            "import csv, glob, json, os, subprocess, sys, time\n"
            "target_arch = sys.argv[1]\n"
            "target_cu = int(sys.argv[2])\n"
            "out_dir = sys.argv[3]\n"
            "aiter_dir = sys.argv[4]\n"
            "m_spec = json.loads(sys.argv[5])\n"
            "_orig_run = subprocess.run\n"
            "def _fake_run(cmd, *a, **kw):\n"
            "    if cmd and 'rocminfo' in str(cmd[0]):\n"
            "        out = f'Agent 1\\n  Device Type:             GPU\\n  Name:                    {target_arch}\\n  Compute Unit:            {target_cu}\\n'\n"
            "        if not kw.get('text') and not kw.get('universal_newlines'):\n"
            "            out = out.encode()\n"
            "        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr='' if kw.get('text') else b'')\n"
            "    return _orig_run(cmd, *a, **kw)\n"
            "subprocess.run = _fake_run\n"
            "import torch\n"
            "class _FP:\n"
            "    name = 'AMD Instinct MI355X' if '950' in target_arch else 'AMD Instinct MI300X'\n"
            "    gcnArchName = f'{target_arch}:sramecc+:xnack-'\n"
            "    multi_processor_count = target_cu\n"
            "    major = 9; minor = 5 if '950' in target_arch else 4\n"
            "    total_memory = 192 * (1024**3); warp_size = 64\n"
            "torch.cuda.is_available = lambda: True\n"
            "torch.cuda.device_count = lambda: 8\n"
            "torch.cuda.current_device = lambda: 0\n"
            "torch.cuda.get_device_properties = lambda dev=0: _FP()\n"
            "torch.cuda.get_device_name = lambda dev=0: _FP.name\n"
            "import triton\n"
            "from triton.backends.compiler import GPUTarget\n"
            "class _FD:\n"
            "    def get_current_target(self): return GPUTarget('hip', target_arch, 64)\n"
            "    def get_current_device(self): return 0\n"
            "    def get_device_properties(self, dev=0): return {'max_shared_mem': 65536, 'multiprocessor_count': target_cu, 'warpSize': 64}\n"
            "triton.runtime.driver.set_active(_FD())\n"
            "import aiter\n"
            "from aiter.jit.utils import chip_info\n"
            "chip_info.get_cu_num = lambda: target_cu\n"
            "M_BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]\n"
            "H = int(m_spec.get('hidden_dim') or 7168)\n"
            "shapes = [\n"
            "    ('qkv_a', 2112, H), ('q_b', 24576, 1536), ('kv_b', 32768, 512), ('o_proj', H, 16384),\n"
            "    ('dense_gu_tp1', 36864, H), ('dense_gu_tp8', 4608, H),\n"
            "    ('dense_dn_tp1', H, 18432), ('dense_dn_tp8', H, 2304),\n"
            "    ('shared_gu', 4096, H), ('shared_dn', H, 2048),\n"
            "]\n"
            "out_data = {'triton_gemm_a8w8_blockscale': {}, 'triton_aot_gemm_cos': [], 'aiter_fmoe': {}, 'tuned_csvs': {}, 'golden': [], 'errors': []}\n"
            "# 1) Triton GEMM A8W8 blockscale config lookup + CPU AOT compile\n"
            "try:\n"
            "    from aiter.ops.triton.utils import gemm_config_utils as gcu\n"
            "    from aiter.ops.triton._triton_kernels.gemm.basic import gemm_a8w8_blockscale as tk\n"
            "    from triton.compiler import ASTSource, compile as triton_compile\n"
            "    kern = tk._gemm_a8w8_blockscale_kernel\n"
            "    while not isinstance(kern, triton.runtime.JITFunction) and hasattr(kern, 'fn'):\n"
            "        kern = kern.fn\n"
            "    compiled_by_sig = {}\n"
            "    fp8_tt = '*fp8e4nv' if '950' in target_arch else '*fp8e4b8'\n"
            "    base_sig = {\n"
            "        'a_ptr': fp8_tt, 'b_ptr': fp8_tt, 'c_ptr': '*bf16',\n"
            "        'a_scale_ptr': '*fp32', 'b_scale_ptr': '*fp32',\n"
            "        'M': 'i32', 'N': 'i32', 'K': 'i32',\n"
            "        'stride_am': 'i32', 'stride_ak': 'i32', 'stride_bk': 'i32', 'stride_bn': 'i32',\n"
            "        'stride_ck': 'i32', 'stride_cm': 'i32', 'stride_cn': 'i32',\n"
            "        'stride_ascale_m': 'i32', 'stride_ascale_k': 'i32',\n"
            "        'stride_bscale_k': 'i32', 'stride_bscale_n': 'i32',\n"
            "    }\n"
            "    base_sig = {k: v for k, v in base_sig.items() if k in kern.arg_names}\n"
            "    for sname, N, K in shapes:\n"
            "        for M in M_BUCKETS:\n"
            "            res = gcu.get_gemm_config('GEMM-A8W8_BLOCKSCALE', M, N, K)\n"
            "            cfg = res[0] if isinstance(res, tuple) else res\n"
            "            bm = int(cfg.get('BLOCK_SIZE_M', 128))\n"
            "            bn = int(cfg.get('BLOCK_SIZE_N', 128))\n"
            "            bk = int(cfg.get('BLOCK_SIZE_K', 128))\n"
            "            gm = int(cfg.get('GROUP_SIZE_M', 1))\n"
            "            nw = int(cfg.get('num_warps', 4))\n"
            "            ns = int(cfg.get('num_stages', 2))\n"
            "            ks = int(cfg.get('NUM_KSPLIT', 1) or 1)\n"
            "            csig = (bm, bn, bk, gm, nw, ns, ks)\n"
            "            if csig not in compiled_by_sig:\n"
            "                co_fn = f'triton_gemm_a8w8_bs_m{bm}_n{bn}_k{bk}_w{nw}_s{ns}_ks{ks}_{target_arch}_aot.co'\n"
            "                consts = {\n"
            "                    'GROUP_K': 128, 'GROUP_N': 128,\n"
            "                    'BLOCK_SIZE_M': bm, 'BLOCK_SIZE_N': bn, 'BLOCK_SIZE_K': bk,\n"
            "                    'GROUP_SIZE_M': gm, 'NUM_KSPLIT': ks,\n"
            "                    'SPLITK_BLOCK_SIZE': max(128, K // max(1, ks)),\n"
            "                    'EVEN_K': True, 'GRID_MN': max(1, (N + bn - 1) // bn),\n"
            "                    'cache_modifier': str(cfg.get('cache_modifier') or ''),\n"
            "                    'num_stages': ns,\n"
            "                }\n"
            "                consts = {k: v for k, v in consts.items() if k in kern.arg_names}\n"
            "                try:\n"
            "                    comp = triton_compile(\n"
            "                        ASTSource(fn=kern, signature=base_sig, constexprs=consts),\n"
            "                        target=GPUTarget('hip', target_arch, 64),\n"
            "                        options={'num_warps': nw, 'num_stages': ns},\n"
            "                    )\n"
            "                    hsaco = comp.asm.get('hsaco') or comp.asm.get('cubin') or b''\n"
            "                    if hsaco:\n"
            "                        co_abs = os.path.join(out_dir, co_fn)\n"
            "                        with open(co_abs, 'wb') as wf:\n"
            "                            wf.write(hsaco)\n"
            "                        compiled_by_sig[csig] = {\n"
            "                            'co_filename': co_fn, 'path': co_abs, 'symbol': comp.name,\n"
            "                            'tile_m': bm, 'tile_n': bn, 'tile_k': bk,\n"
            "                            'num_warps': nw, 'num_stages': ns, 'split_k': ks > 1, 'num_ksplit': ks,\n"
            "                            'size_bytes': len(hsaco),\n"
            "                        }\n"
            "                        out_data['triton_aot_gemm_cos'].append(compiled_by_sig[csig])\n"
            "                except Exception as ce:\n"
            "                    out_data['errors'].append(f'triton_compile {csig}: {ce}')\n"
            "                    compiled_by_sig[csig] = {'co_filename': '', 'symbol': '', 'tile_m': bm, 'tile_n': bn, 'tile_k': bk}\n"
            "            cinfo = compiled_by_sig[csig]\n"
            "            key = f'{M}:{N}:{K}'\n"
            "            entry = {\n"
            "                'M': M, 'N': N, 'K': K, 'shape_name': sname,\n"
            "                'block_m': bm, 'block_n': bn, 'block_k': bk, 'group_m': gm,\n"
            "                'num_warps': nw, 'num_stages': ns, 'num_ksplit': ks,\n"
            "                'co_filename': cinfo.get('co_filename', ''), 'symbol': cinfo.get('symbol', ''),\n"
            "            }\n"
            "            out_data['triton_gemm_a8w8_blockscale'][key] = entry\n"
            "            if M in (1, 16, 32, 128, 256, 2048, 8192):\n"
            "                out_data['golden'].append({'family': 'triton_gemm_a8w8_blockscale', 'key': key, 'expected': entry})\n"
            "except Exception as e:\n"
            "    out_data['errors'].append(f'triton_gemm: {type(e).__name__}: {e}')\n"
            "# 2) AITER FusedMoE get_2stage_cfgs\n"
            "try:\n"
            "    from aiter import fused_moe, ActivationType, QuantType\n"
            "    fp8_dt = torch.float8_e4m3fn if '950' in target_arch else torch.float8_e4m3fnuz\n"
            "    e_tot = int(m_spec.get('n_routed_experts') or 256)\n"
            "    e_loc = int(m_spec.get('experts_per_rank') or 32)\n"
            "    topk = int(m_spec.get('experts_per_token') or 8)\n"
            "    for n_exp in sorted({e_loc, e_tot}):\n"
            "        for tok in M_BUCKETS:\n"
            "            c = fused_moe.get_2stage_cfgs(\n"
            "                token=tok, model_dim=H, inter_dim=2048, expert=n_exp, topk=topk,\n"
            "                dtype=torch.bfloat16, q_dtype_a=fp8_dt, q_dtype_w=fp8_dt,\n"
            "                q_type=QuantType.per_1x128, use_g1u1=True, activation=ActivationType.Silu,\n"
            "                doweight_stage1=False, hidden_pad=0, intermediate_pad=0, is_shuffled=True,\n"
            "            )\n"
            "            s1_fn = getattr(getattr(c, 'stage1', None), 'func', None)\n"
            "            s2_fn = getattr(getattr(c, 'stage2', None), 'func', None)\n"
            "            s1_kw = getattr(getattr(c, 'stage1', None), 'keywords', {}) or {}\n"
            "            s2_kw = getattr(getattr(c, 'stage2', None), 'keywords', {}) or {}\n"
            "            fkey = f'{tok}:{H}:2048:{n_exp}:{topk}:fp8_per1x128'\n"
            "            fent = {\n"
            "                'token': tok, 'model_dim': H, 'inter_dim': 2048, 'expert': n_exp, 'topk': topk,\n"
            "                'block_m': int(c.block_m), 'ksplit': int(c.ksplit), 'run_1stage': bool(c.run_1stage),\n"
            "                'stage1_func': getattr(s1_fn, '__name__', ''), 'stage1_kernel': str(s1_kw.get('kernelName', '')),\n"
            "                'stage2_func': getattr(s2_fn, '__name__', ''), 'stage2_kernel': str(s2_kw.get('kernelName', '')),\n"
            "            }\n"
            "            out_data['aiter_fmoe'][fkey] = fent\n"
            "            if tok in (1, 16, 64, 256, 2048, 8192):\n"
            "                out_data['golden'].append({'family': 'aiter_fmoe', 'key': fkey, 'expected': fent})\n"
            "except Exception as e:\n"
            "    out_data['errors'].append(f'aiter_fmoe: {type(e).__name__}: {e}')\n"
            "# 3) Full filtered tuned CSV tables (no 500-row truncation, filtered by target arch / cu_num)\n"
            "try:\n"
            "    cfg_root = os.path.join(aiter_dir, 'configs')\n"
            "    csv_targets = [\n"
            "        'model_configs/a8w8_blockscale_tuned_gemm_ds_v3.csv',\n"
            "        'model_configs/a8w8_blockscale_bpreshuffle_tuned_gemm_dsv3.csv',\n"
            "        'model_configs/a8w8_blockscale_tuned_fmoe_ds_v3.csv',\n"
            "        'bf16_tuned_gemm.csv',\n"
            "        'bf16_tuned_batched_gemm.csv',\n"
            "    ]\n"
            "    for rel in csv_targets:\n"
            "        fp = os.path.join(cfg_root, rel)\n"
            "        if not os.path.isfile(fp):\n"
            "            continue\n"
            "        kept = []\n"
            "        with open(fp, 'r', encoding='utf-8', errors='replace') as cf:\n"
            "            for r in csv.DictReader(cf):\n"
            "                g = str(r.get('gfx', '') or '').strip().lower()\n"
            "                cu = str(r.get('cu_num', '') or '').strip()\n"
            "                if g and g != target_arch:\n"
            "                    continue\n"
            "                if cu and cu not in (str(target_cu), '80') and not g:\n"
            "                    continue\n"
            "                kept.append({k: v for k, v in r.items() if k in ('gfx','cu_num','M','N','K','token','model_dim','inter_dim','expert','topk','libtype','kernelId','splitK','block_m','ksplit','run_1stage','kernelName','kernelName1','kernelName2','q_type','dtype') and v != ''})\n"
            "        out_data['tuned_csvs'][rel] = kept\n"
            "except Exception as e:\n"
            "    out_data['errors'].append(f'tuned_csvs: {type(e).__name__}: {e}')\n"
            "res_path = os.path.join(out_dir, 'dispatch_result.json')\n"
            "with open(res_path, 'w', encoding='utf-8') as rf:\n"
            "    json.dump(out_data, rf)\n"
            "print(json.dumps({'ok': True, 'triton_cos': len(out_data['triton_aot_gemm_cos']), 'triton_rules': len(out_data['triton_gemm_a8w8_blockscale']), 'fmoe_rules': len(out_data['aiter_fmoe']), 'csv_tables': {k: len(v) for k, v in out_data['tuned_csvs'].items()}, 'golden': len(out_data['golden']), 'errors': out_data['errors']}))\n"
        )
        with open(_dt_script, "w", encoding="utf-8") as _df:
            _df.write(_dt_code)
        _dt_res = subprocess.run(
            [sys.executable, _dt_script, TARGET_ARCH, str(_dt_cu), _dt_tmp, aiter_dir, json.dumps(MODEL_SPEC)],
            capture_output=True, timeout=180,
        )
        _dt_out = (_dt_res.stdout or b"").decode("utf-8", errors="replace").strip().splitlines()
        _dt_res_json = os.path.join(_dt_tmp, "dispatch_result.json")
        if os.path.isfile(_dt_res_json):
            with open(_dt_res_json, "r", encoding="utf-8") as _rf:
                _dr = json.load(_rf)
            dispatch_tables_payload["triton_gemm_a8w8_blockscale"] = _dr.get("triton_gemm_a8w8_blockscale") or {}
            dispatch_tables_payload["aiter_fmoe"] = _dr.get("aiter_fmoe") or {}
            dispatch_tables_payload["tuned_csvs"] = _dr.get("tuned_csvs") or {}
            golden_dispatch_payload["samples"] = _dr.get("golden") or []
            _dt_aot_meta = []
            for _tc in (_dr.get("triton_aot_gemm_cos") or []):
                _tpath = _tc.get("path") or ""
                if not _tpath or not os.path.isfile(_tpath):
                    continue
                with open(_tpath, "rb") as _tf:
                    _tbytes = _tf.read()
                if len(_tbytes) < 64 or _tbytes[:4] != b"\x7fELF":
                    continue
                _teinfo = _inspect_elf_dwarf_and_meta(_tbytes)
                _tco_fn = _tc["co_filename"]
                _tsym = _tc.get("symbol") or ((_teinfo.get("kernels") or [{}])[0].get("name") or "")
                _tidx = len(entries)
                entries.append({
                    "id": f"{CATALOG_ID}:triton_aot_gemm:{_tidx}",
                    "filename": _tco_fn,
                    "arch": TARGET_ARCH,
                    "role": "gemm_fp8",
                    "precision": "fp8",
                    "source": "triton_aot_gemm_co",
                    "rel_path": "",
                    "origin_path": "aiter/ops/triton/_triton_kernels/gemm/basic/gemm_a8w8_blockscale.py (CPU AOT)",
                    "has_binary": False,
                    "tile_m": int(_tc.get("tile_m", 128)),
                    "tile_n": int(_tc.get("tile_n", 128)),
                    "tile_k": int(_tc.get("tile_k", 128)),
                    "split_k": bool(_tc.get("split_k", False)),
                    "head_dim": 0,
                    "q_seqlen": 0,
                    "gqa_ratio": 0,
                    "size_bytes": len(_tbytes),
                    "sha256": "",
                    "symbol": _tsym,
                    "has_dwarf": bool(_teinfo.get("has_dwarf")),
                    "lds_bytes": int(_teinfo.get("lds_bytes", 0)),
                    "vgpr_count": int(_teinfo.get("vgpr_count", 0)),
                    "agpr_count": int(_teinfo.get("agpr_count", 0)),
                    "sgpr_count": int(_teinfo.get("sgpr_count", 0)),
                    "private_bytes": int(_teinfo.get("private_bytes", 0)),
                    "wave_size": int(_teinfo.get("wave_size", 64) or 64),
                    "max_flat_workgroup_size": int(_teinfo.get("max_flat_workgroup_size", 0)),
                    "reqd_workgroup_size": list(_teinfo.get("reqd_workgroup_size") or []),
                    "kernarg_segment_size": int(_teinfo.get("kernarg_segment_size", 0)),
                    "waves_per_block": int(_tc.get("num_warps", 4)),
                    "extra": {
                        "source_kind": "triton_aot_gemm_blockscale",
                        "num_warps": int(_tc.get("num_warps", 4)),
                        "num_stages": int(_tc.get("num_stages", 2)),
                        "num_ksplit": int(_tc.get("num_ksplit", 1)),
                        "kernels": [_tsym] if _tsym else [],
                    },
                })
                co_candidates.append((240, None, _tidx, _tbytes, []))
                _dt_aot_meta.append({k: v for k, v in _tc.items() if k != "path"})
            dispatch_tables_payload["triton_aot_gemm_cos"] = _dt_aot_meta
            # Canonical MLA Decode multi-kernel sequences & Prefill FMHA dispatch
            dispatch_tables_payload["mla_decode"] = {
                "fp8:qsl1": ["module_mla_metadata_gfx942_fb.co", "gfx942_mla_a8w8_qh16_qseqlen1_gqaratio16_ps.co", "module_mla_reduce_gfx942_fb.co"],
                "fp8:qsl2": ["module_mla_metadata_gfx942_fb.co", "mla_a8w8_qh16_qseqlen2_gqaratio16_ps.co", "module_mla_reduce_gfx942_fb.co"],
                "fp8:qsl4": ["module_mla_metadata_gfx942_fb.co", "mla_a8w8_qh16_qseqlen4_gqaratio16_ps.co", "module_mla_reduce_gfx942_fb.co"],
                "bf16:qsl1": ["module_mla_metadata_gfx942_fb.co", "mla_dec_stage1_bf16_a16w16_subQ16_mqa16.co", "module_mla_reduce_gfx942_fb.co"],
            }
            dispatch_tables_payload["fmha_prefill"] = {
                "192:128:bf16": "fwd_hd192x128_bf16_rtz.co",
                "128:128:fp8": "fwd_hd128_fp8.co",
                "128:128:bf16": "fwd_hd128_bf16_rtz.co",
            }
            log(f"  [DISPATCH-RECORD] Recorded AITER dispatch: triton_aot_cos={len(_dt_aot_meta)}, triton_rules={len(dispatch_tables_payload['triton_gemm_a8w8_blockscale'])}, fmoe_rules={len(dispatch_tables_payload['aiter_fmoe'])}, csvs={ {k: len(v) for k, v in dispatch_tables_payload['tuned_csvs'].items()} }, golden={len(golden_dispatch_payload['samples'])}, errs={_dr.get('errors') or []}")
        else:
            _derr = (_dt_res.stderr or b"").decode("utf-8", errors="replace").strip()[-300:]
            log(f"  [WARN] [DISPATCH-RECORD] subprocess failed rc={_dt_res.returncode}: {_derr}")
    except Exception as _dexc:
        log(f"  [WARN] [DISPATCH-RECORD] error: {str(_dexc)[:240]}")
    finally:
        try:
            _dt_shutil.rmtree(_dt_tmp, ignore_errors=True)
        except OSError:
            pass

# Step 3c: Pass-1 CPU-only Triton AOT compilation for any required glue_* roles still missing
triton_aot_attempts = []
if PACK_MODE in ("curated", "full") and ENABLE_TRITON_AOT:
    covered_candidate_roles = set()
    for _prio, _fp, _idx, _ib, _comps in co_candidates:
        covered_candidate_roles.add(entries[_idx]["role"])
        for _cr, _cm, _csym in (_comps or []):
            covered_candidate_roles.add(_cr)
    missing_glue_roles = [r for r in REQUIRED_GLUE_ROLES if r not in covered_candidate_roles]
    if missing_glue_roles:
        log(f"  [TRITON-AOT] Missing glue roles after scan: {missing_glue_roles}; attempting CPU-only Triton AOT for {MODEL_ID}...")
        try:
            import triton
            import triton.language as tl
            from triton.backends.compiler import GPUTarget

            def _pow2_clamp(val, lo, hi):
                p = 1
                while p < val and p < hi:
                    p <<= 1
                return max(lo, min(hi, p))

            _t_target = GPUTarget("hip", TARGET_ARCH, 64)

            @triton.jit
            def _hsim_rmsnorm_kernel(X, W, Y, stride, N: tl.constexpr, BLOCK: tl.constexpr):
                row = tl.program_id(0)
                cols = tl.arange(0, BLOCK)
                mask = cols < N
                x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
                rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1e-6)
                tl.store(Y + row * stride + cols, (x * rms * w).to(tl.bfloat16), mask=mask)

            @triton.jit
            def _hsim_fp8_quant_kernel(X, Y, S, N: tl.constexpr, BLOCK: tl.constexpr):
                row = tl.program_id(0)
                cols = tl.arange(0, BLOCK)
                mask = cols < N
                x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(x), axis=0)
                scale = tl.maximum(amax / 448.0, 1e-6)
                tl.store(S + row, scale)
                tl.store(Y + row * N + cols, (x / scale).to(tl.float8e4b8), mask=mask)

            @triton.jit
            def _hsim_rope_kv_kernel(Q, COS, SIN, OUT, HD: tl.constexpr, BLOCK: tl.constexpr):
                row = tl.program_id(0)
                half = HD // 2
                offs = tl.arange(0, BLOCK)
                mask = offs < half
                q0 = tl.load(Q + row * HD + offs, mask=mask, other=0.0).to(tl.float32)
                q1 = tl.load(Q + row * HD + half + offs, mask=mask, other=0.0).to(tl.float32)
                c = tl.load(COS + row * half + offs, mask=mask, other=1.0).to(tl.float32)
                s = tl.load(SIN + row * half + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(OUT + row * HD + offs, (q0 * c - q1 * s).to(tl.bfloat16), mask=mask)
                tl.store(OUT + row * HD + half + offs, (q1 * c + q0 * s).to(tl.bfloat16), mask=mask)

            @triton.jit
            def _hsim_moe_align_kernel(IDS, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
                pid = tl.program_id(0)
                offs = pid * BLOCK + tl.arange(0, BLOCK)
                mask = offs < N
                v = tl.load(IDS + offs, mask=mask, other=0)
                tl.store(OUT + offs, v, mask=mask)

            _rms_n = max(64, MODEL_HIDDEN_DIM)
            _rms_blk = _pow2_clamp(_rms_n, 64, 1024)
            _rope_hd = max(32, MODEL_ROPE_HD)
            if _rope_hd % 2 != 0:
                _rope_hd += 1
            _rope_blk = _pow2_clamp(_rope_hd // 2, 32, 128)
            _align_n = max(256, max(16, MODEL_N_ROUTED) * 16)

            _aot_candidates = {
                "glue_rmsnorm": ("bf16", f"triton_aot_rmsnorm_{TARGET_ARCH}.co", _hsim_rmsnorm_kernel, {"X": "*bf16", "W": "*bf16", "Y": "*bf16", "stride": "i32"}, {"N": _rms_n, "BLOCK": _rms_blk}),
                "glue_quant": ("fp8", f"triton_aot_fp8_quant_{TARGET_ARCH}.co", _hsim_fp8_quant_kernel, {"X": "*bf16", "Y": "*fp8e4b8", "S": "*fp32"}, {"N": 128, "BLOCK": 128}),
                "glue_rope_kv": ("bf16", f"triton_aot_rope_kv_{TARGET_ARCH}.co", _hsim_rope_kv_kernel, {"Q": "*bf16", "COS": "*fp32", "SIN": "*fp32", "OUT": "*bf16"}, {"HD": _rope_hd, "BLOCK": _rope_blk}),
                "glue_moe_align": ("int32", f"triton_aot_moe_align_{TARGET_ARCH}.co", _hsim_moe_align_kernel, {"IDS": "*i32", "OUT": "*i32"}, {"N": _align_n, "BLOCK": 256}),
            }

            for _role in missing_glue_roles:
                _spec = _aot_candidates.get(_role)
                if not _spec:
                    continue
                _prec, _out_fn, _fn_obj, _sig, _consts = _spec
                try:
                    _src = triton.compiler.ASTSource(fn=_fn_obj, signature=_sig, constexprs=_consts)
                    _compiled = triton.compile(_src, target=_t_target)
                    _hsaco = _compiled.asm.get("hsaco")
                    if isinstance(_hsaco, (bytes, bytearray)) and len(_hsaco) > 64:
                        _raw_bytes = bytes(_hsaco)
                        _teinfo = _inspect_elf_dwarf_and_meta(_raw_bytes)
                        _tk_names = [k.get("name") or k.get("symbol") or "" for k in (_teinfo.get("kernels") or []) if (k.get("name") or k.get("symbol"))]
                        _tidx = len(entries)
                        entries.append({
                            "id": f"{CATALOG_ID}:triton_aot:{_tidx}",
                            "filename": _out_fn,
                            "arch": TARGET_ARCH,
                            "role": _role,
                            "precision": _prec,
                            "source": "triton_aot",
                            "rel_path": "",
                            "origin_path": "triton_aot_pass1",
                            "has_binary": False,
                            "tile_m": 0, "tile_n": 0, "tile_k": 0, "split_k": False,
                            "head_dim": _rope_hd if _role == "glue_rope_kv" else 0,
                            "q_seqlen": 0, "gqa_ratio": 0,
                            "size_bytes": len(_raw_bytes),
                            "sha256": "",
                            "symbol": _tk_names[0] if _tk_names else "",
                            "has_dwarf": bool(_teinfo.get("has_dwarf")),
                            "lds_bytes": int(_teinfo.get("lds_bytes", 0)),
                            "vgpr_count": int(_teinfo.get("vgpr_count", 0)),
                            "agpr_count": int(_teinfo.get("agpr_count", 0)),
                            "sgpr_count": int(_teinfo.get("sgpr_count", 0)),
                            "private_bytes": int(_teinfo.get("private_bytes", 0)),
                            "wave_size": int(_teinfo.get("wave_size", 64) or 64),
                            "max_flat_workgroup_size": int(_teinfo.get("max_flat_workgroup_size", 0)),
                            "reqd_workgroup_size": list(_teinfo.get("reqd_workgroup_size") or []),
                            "kernarg_segment_size": int(_teinfo.get("kernarg_segment_size", 0)),
                            "waves_per_block": int(_teinfo.get("waves_per_block", 0)),
                            "extra": {
                                "source_kind": "triton_aot_pass1",
                                "is_proxy_kernel": True,
                                "model_id": MODEL_ID,
                                "consts": _consts,
                            },
                        })
                        co_candidates.append((215, None, _tidx, _raw_bytes, []))
                        triton_aot_attempts.append({"role": _role, "filename": _out_fn, "ok": True, "is_proxy_kernel": True, "size_kb": round(len(_raw_bytes) / 1024.0, 1), "consts": _consts})
                        log(f"    [DIAG-TRITON-AOT] Compiled {_role}: {_out_fn} ({len(_raw_bytes)/1024:.1f} KB, consts={_consts})")
                    else:
                        triton_aot_attempts.append({"role": _role, "filename": _out_fn, "ok": False, "error": "empty_hsaco"})
                except Exception as _te:
                    triton_aot_attempts.append({"role": _role, "filename": _out_fn, "ok": False, "error": str(_te)[:240]})
                    log(f"    [DIAG-TRITON-AOT] Failed {_role}: {str(_te)[:180]}")
        except Exception as _timp:
            triton_aot_attempts.append({"role": "import", "ok": False, "error": str(_timp)[:240]})
            log(f"    [DIAG-TRITON-AOT] Triton unavailable for Pass-1 AOT: {str(_timp)[:180]}")

log(f"  Indexed {len(entries)} {TARGET_ARCH} kernels ({len(co_candidates)} .co/.hsaco candidates, {fatbin_extracted} fatbin .co TUs unbundled from {fatbin_so_unpacked} .so/.a libs, {so_scanned} .so/.a scanned, {skipped_wrong_arch} non-{TARGET_ARCH} skipped)")

# 5. Select curated / full .co binaries with 3-pass role-guarantee + shape diversity
_max_co_files_label = "unlimited" if MAX_CO_FILES <= 0 else str(MAX_CO_FILES)
_max_co_mb_label = "unlimited" if MAX_CO_BYTES <= 0 else f"{MAX_CO_BYTES // (1024*1024)} MB"
log(f"Step 4/5: Selecting up to {_max_co_files_label} .co binaries (budget {_max_co_mb_label}, mode={PACK_MODE})...")
packed_co_count = 0
packed_co_bytes = 0
selected_co_files = []  # (src_fp_or_None, safe_fn, raw_bytes_or_None)
skip_stats = {"size_cap": 0, "budget_mb": 0, "budget_files": 0, "dup_sha": 0, "read_err": 0, "fatbin_tu_cap": fatbin_tus_dropped}

if PACK_MODE in ("curated", "full") and co_candidates:
    co_candidates.sort(key=lambda t: (-t[0], entries[t[2]]["size_bytes"]))
    seen_sha = set()
    seen_role_prec = {}
    seen_sig = {}
    used_names = set()

    # Pass 0: Guarantee at least 2 real .co binaries per (role, precision)
    # Pass 1: Maximize shape/tile diversity (up to 2 per role+prec+tile+splitK+qseqlen)
    # Pass 2: Fill remaining budget in priority order
    pass_modes = ("role", "shape", "fill") if PACK_MODE == "curated" else ("fill",)
    for pmode in pass_modes:
        for prio, fp, idx, inline_bytes, companions in co_candidates:
            if MAX_CO_FILES > 0 and packed_co_count >= MAX_CO_FILES:
                skip_stats["budget_files"] += 1
                break
            if MAX_CO_BYTES > 0 and packed_co_bytes >= MAX_CO_BYTES:
                skip_stats["budget_mb"] += 1
                break
            e = entries[idx]
            if e["has_binary"]:
                continue
            sz = e["size_bytes"]
            max_single_bytes = 256 * 1024 * 1024
            if sz > max_single_bytes:
                if pmode == pass_modes[-1]:
                    skip_stats["size_cap"] += 1
                    log(f"    [SKIP-SIZE] {e['filename']} ({sz/(1024*1024):.1f} MB > 256 MB)")
                continue
            if MAX_CO_BYTES > 0 and (packed_co_bytes + sz) > MAX_CO_BYTES:
                if pmode == pass_modes[-1]:
                    skip_stats["budget_mb"] += 1
                continue

            rp = (e["role"], e["precision"])
            sig = (e["role"], e["precision"], e["tile_m"], e["tile_n"], e["split_k"], e["q_seqlen"], e["head_dim"])
            if pmode == "role":
                # Also admit offline-compiled comm/glue/Triton-GEMM binaries, dispatch-pinned kernels, hidden-matched TP AllReduce, and companion roles
                is_jit_synthesized = e.get("source") in ("mori_hipcc_jit_co", "flydsl_mlir_jit_co", "triton_aot", "triton_aot_gemm_co")
                _fn_pin_low = str(e.get("filename") or "").lower()
                is_dispatch_pinned = any(
                    tok in _fn_pin_low
                    for tok in (
                        "fwd_hd192x128_bf16_rtz",
                        "fwd_hd128_fp8",
                        "module_mla_metadata",
                        "module_mla_reduce",
                        "module_activation",
                        "module_cache",
                    )
                )
                is_tp_ar_target = MODEL_USES_TP_AR and bool((e.get("extra") or {}).get("tp_ar_hidden_match"))
                role_floor = 6 if e["role"] in ("mori_comm", "comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt", "allgather", "reduce_scatter", "glue_stream") else (4 if e["role"] in ("glue_activation", "fmoe_fp8_s1", "fmoe_fp8_s2") else 2)
                needs_prim = is_jit_synthesized or is_dispatch_pinned or is_tp_ar_target or (e["role"] != "other" and seen_role_prec.get(rp, 0) < role_floor)
                needs_comp = any(seen_role_prec.get((cr, cm["precision"]), 0) < (4 if cr in ("allgather", "reduce_scatter", "comm_allreduce", "glue_activation") else 2) for cr, cm, _ in (companions or []))
                if not needs_prim and not needs_comp:
                    continue
            elif pmode == "shape":
                if seen_sig.get(sig, 0) >= 2:
                    continue

            try:
                if inline_bytes is not None:
                    data_bytes = inline_bytes
                else:
                    with open(fp, "rb") as f:
                        data_bytes = f.read()
                digest = hashlib.sha256(data_bytes).hexdigest()
            except Exception:
                continue
            if digest in seen_sha:
                continue
            seen_sha.add(digest)
            seen_role_prec[rp] = seen_role_prec.get(rp, 0) + 1
            seen_sig[sig] = seen_sig.get(sig, 0) + 1

            safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", e["filename"])
            if not safe_fn.endswith((".co", ".hsaco")):
                safe_fn += ".co"
            if safe_fn in used_names:
                stem, ext = os.path.splitext(safe_fn)
                safe_fn = f"{stem}_{packed_co_count}{ext}"
            used_names.add(safe_fn)

            elf_meta = _inspect_elf_dwarf_and_meta(data_bytes)
            e["filename"] = safe_fn
            e["rel_path"] = f"co/{safe_fn}"
            e["has_binary"] = True
            e["sha256"] = digest
            e["has_dwarf"] = elf_meta["has_dwarf"]
            e["lds_bytes"] = elf_meta["lds_bytes"]
            e["vgpr_count"] = elf_meta["vgpr_count"]
            e["agpr_count"] = elf_meta["agpr_count"]
            e["sgpr_count"] = elf_meta["sgpr_count"]
            e["private_bytes"] = elf_meta["private_bytes"]
            e["wave_size"] = elf_meta["wave_size"]
            e["max_flat_workgroup_size"] = elf_meta["max_flat_workgroup_size"]
            e["reqd_workgroup_size"] = elf_meta["reqd_workgroup_size"]
            e["kernarg_segment_size"] = elf_meta["kernarg_segment_size"]
            e["waves_per_block"] = elf_meta["waves_per_block"]
            if not e.get("symbol") and elf_meta.get("kernels"):
                e["symbol"] = elf_meta["kernels"][0].get("name", "")
            selected_co_files.append((fp, safe_fn, inline_bytes))
            packed_co_count += 1
            packed_co_bytes += sz

            # Emit zero-copy companion role entries for multi-kernel fatbin .co TUs
            for comp_role, comp_meta, comp_sym in (companions or []):
                crp = (comp_role, comp_meta["precision"])
                seen_role_prec[crp] = seen_role_prec.get(crp, 0) + 1
                entries.append({
                    "id": f"{CATALOG_ID}:fatbin_sym:{len(entries)}",
                    "filename": safe_fn,
                    "arch": TARGET_ARCH,
                    "role": comp_role,
                    "precision": comp_meta["precision"],
                    "source": e["source"],
                    "rel_path": f"co/{safe_fn}",
                    "origin_path": e.get("origin_path", ""),
                    "has_binary": True,
                    "tile_m": comp_meta["tile_m"],
                    "tile_n": comp_meta["tile_n"],
                    "tile_k": comp_meta["tile_k"],
                    "split_k": comp_meta["split_k"],
                    "head_dim": comp_meta["head_dim"],
                    "q_seqlen": comp_meta["q_seqlen"],
                    "gqa_ratio": comp_meta["gqa_ratio"],
                    "size_bytes": sz,
                    "sha256": digest,
                    "symbol": comp_sym,
                    "has_dwarf": elf_meta["has_dwarf"],
                    "lds_bytes": elf_meta["lds_bytes"],
                    "vgpr_count": elf_meta["vgpr_count"],
                    "agpr_count": elf_meta["agpr_count"],
                    "sgpr_count": elf_meta["sgpr_count"],
                    "private_bytes": elf_meta["private_bytes"],
                    "wave_size": elf_meta["wave_size"],
                    "max_flat_workgroup_size": elf_meta["max_flat_workgroup_size"],
                    "reqd_workgroup_size": elf_meta["reqd_workgroup_size"],
                    "kernarg_segment_size": elf_meta["kernarg_segment_size"],
                    "waves_per_block": elf_meta["waves_per_block"],
                    "extra": e.get("extra", {}),
                })

role_counts = {}
packed_role_counts = {}
for e in entries:
    role_counts[e["role"]] = role_counts.get(e["role"], 0) + 1
    if e["has_binary"]:
        packed_role_counts[e["role"]] = packed_role_counts.get(e["role"], 0) + 1

bundle_role_coverage = None
if BUNDLE_REQUIRED_ROLES:
    _b_cov = [r for r in BUNDLE_REQUIRED_ROLES if packed_role_counts.get(r, 0) > 0]
    _b_mis = [r for r in BUNDLE_REQUIRED_ROLES if packed_role_counts.get(r, 0) == 0]
    bundle_role_coverage = {"required": BUNDLE_REQUIRED_ROLES, "covered": _b_cov, "missing": _b_mis}
    log(f"  [BUNDLE-COVERAGE] {len(_b_cov)}/{len(BUNDLE_REQUIRED_ROLES)} required co_roles packed; missing={_b_mis}")

skipped_comm_candidates = []
_packed_shas = set(seen_sha) if PACK_MODE in ("curated", "full") and co_candidates else set()
_packed_fn_set = {e.get("filename") for e in entries if e.get("has_binary")}
for _prio, _fp, _idx, _ib, _comp in co_candidates:
    _e = entries[_idx]
    if _e.get("has_binary"):
        continue
    # Skip duplicates whose content SHA or filename is already packed
    if _e.get("filename") in _packed_fn_set:
        continue
    try:
        if _ib is not None:
            _cand_sha = hashlib.sha256(_ib).hexdigest()
            if _cand_sha in _packed_shas:
                continue
        elif _fp and os.path.isfile(_fp):
            _cand_sha = hashlib.sha256(open(_fp, "rb").read()).hexdigest()
            if _cand_sha in _packed_shas:
                continue
    except Exception:
        pass
    _hay = f"{_e.get('filename', '')} {_e.get('role', '')} {_e.get('symbol', '')}".lower()
    if any(w in _hay for w in ("mori", "megamoe", "mega_moe", "flydsl", "dispatch", "combine", "allreduce")):
        skipped_comm_candidates.append({
            "filename": _e.get("filename"),
            "role": _e.get("role"),
            "size_mb": round(int(_e.get("size_bytes") or 0) / (1024 * 1024), 2),
            "reason": "budget_mb" if (packed_co_bytes + int(_e.get("size_bytes") or 0)) > MAX_CO_BYTES else ("budget_files" if packed_co_count >= MAX_CO_FILES else "dup_sha_or_curated"),
        })

diag_verdict = []
_mori_jit_ok = [a for a in hipcc_attempts if a.get("ok")]
_mori_fb_total = sum(float(x.get("fatbin_mb") or 0) for x in mori_audit["so_a_files"])
if _mori_jit_ok:
    _jit_desc = ", ".join(f"{a.get('file')} ({a.get('kernels', 0)}k, dwarf={a.get('has_dwarf', False)})" for a in _mori_jit_ok)
    diag_verdict.append(f"Compiled {len(_mori_jit_ok)} MORI EP dispatch/combine .co binary(s) via CPU-only hipcc --genco -g: {_jit_desc}.")
elif mori_audit["co_files"]:
    diag_verdict.append(f"Image contains {len(mori_audit['co_files'])} prebuilt MORI .co/.hsaco file(s).")
elif _mori_fb_total > 0:
    diag_verdict.append(f"MORI .so libraries contain {_mori_fb_total:.2f} MB total .hip_fatbin across {len(mori_audit['so_a_files'])} libs.")
else:
    diag_verdict.append(
        f"Image has {len(mori_audit['so_a_files'])} MORI .so/.a libs with 0 MB AOT .hip_fatbin and offline hipcc compilation did not succeed."
    )
_mt = host_launch_specs["io"]["mori_ep"]["tuning_tables"]
if _mt["dispatch"] or _mt["combine"]:
    diag_verdict.append(
        f"Extracted {len(_mt['dispatch'])} MORI dispatch and {len(_mt['combine'])} combine tuning rules from {len(_mt['files'])} JSON files."
    )
_flydsl_jit_ok = [a for a in flydsl_jit_attempts if a.get("ok")]
_mega_fb_total = sum(float(x.get("fatbin_mb") or 0) for x in megamoe_audit["so_a_files"])
if _flydsl_jit_ok:
    _fjit_desc = ", ".join(f"{a.get('component')} ({a.get('kernels', 0)}k, dwarf={a.get('has_dwarf', False)})" for a in _flydsl_jit_ok)
    diag_verdict.append(f"Compiled {len(_flydsl_jit_ok)} FlyDSL EP dispatch/combine .co binary(s) via CPU MLIR COMPILE_ONLY=1: {_fjit_desc}.")
elif megamoe_audit["co_files"] or _mega_fb_total > 0:
    diag_verdict.append(f"MegaMoE/FlyDSL has {len(megamoe_audit['co_files'])} .co files and {_mega_fb_total:.2f} MB .so fatbin.")
elif megamoe_audit["py_json_files"] or megamoe_audit["bc_mlir_files"]:
    diag_verdict.append(
        f"MegaMoE/FlyDSL has NO precompiled .co/.so fatbins in image — only {len(megamoe_audit['py_json_files'])} Python/JSON files & {len(megamoe_audit['bc_mlir_files'])} MLIR/BC files (FlyDSL compiles MegaMoE kernels dynamically via MLIR->AMDGPU JIT at runtime)."
    )
else:
    diag_verdict.append("No MegaMoE / FlyDSL files found anywhere in the image.")
for _v in diag_verdict:
    log(f"  [VERDICT] {_v}")
if skipped_comm_candidates:
    log(f"  [SKIP-COMM] {len(skipped_comm_candidates)} comm/MORI/MegaMoE candidates were not packed: {skipped_comm_candidates[:8]}")
log(f"  [PACK-SUMMARY] packed={packed_co_count} ({packed_co_bytes/(1024*1024):.2f}/{MAX_CO_BYTES/(1024*1024):.0f} MB), skips={skip_stats}")

ingest_diagnostics = {
    "rocm_tools": diag_rocm_tools,
    "mori_so_probes": diag_so_probes[:40],
    "mori_audit": {
        "co_count": len(mori_audit["co_files"]),
        "so_a_count": len(mori_audit["so_a_files"]),
        "bc_mlir_count": len(mori_audit["bc_mlir_files"]),
        "hip_cu_count": len(mori_audit["hip_cu_files"]),
        "py_json_count": len(mori_audit["py_json_files"]),
        "co_files": mori_audit["co_files"][:20],
        "so_a_files": mori_audit["so_a_files"][:25],
        "hip_cu_files": mori_audit["hip_cu_files"][:15],
        "py_json_files": mori_audit["py_json_files"][:15],
    },
    "megamoe_audit": {
        "co_count": len(megamoe_audit["co_files"]),
        "so_a_count": len(megamoe_audit["so_a_files"]),
        "bc_mlir_count": len(megamoe_audit["bc_mlir_files"]),
        "hip_cu_count": len(megamoe_audit["hip_cu_files"]),
        "py_json_count": len(megamoe_audit["py_json_files"]),
        "co_files": megamoe_audit["co_files"][:20],
        "so_a_files": megamoe_audit["so_a_files"][:20],
        "bc_mlir_files": megamoe_audit["bc_mlir_files"][:15],
        "py_json_files": megamoe_audit["py_json_files"][:15],
    },
    "hipcc_attempts": hipcc_attempts,
    "flydsl_jit_attempts": flydsl_jit_attempts,
    "triton_aot_attempts": triton_aot_attempts,
    "triton_aot_proxy_roles": [a.get("role") for a in triton_aot_attempts if a.get("ok") and a.get("role")],
    "fatbin_truncation": {
        "max_cos_per_lib": FATBIN_MAX_COS,
        "files_truncated": len(fatbin_truncation_events),
        "tus_dropped": fatbin_tus_dropped,
        "details": fatbin_truncation_events[:32],
    },
    **({"bundle_role_coverage": bundle_role_coverage} if bundle_role_coverage else {}),
    "packing_skips": skip_stats,
    "skipped_comm_candidates": skipped_comm_candidates[:20],
    "verdict": diag_verdict,
}

memory_topology = extract_memory_topology(
    host_spec_roots,
    model_spec=MODEL_SPEC,
    host_launch_specs=host_launch_specs,
    comm_inventory=comm_inventory,
    env_dict=dict(os.environ),
)
comm_micro_mechanisms = extract_comm_micro_mechanisms(
    host_spec_roots,
    host_launch_specs=host_launch_specs,
    comm_inventory=comm_inventory,
    env_dict=dict(os.environ),
)
extraction_disclosures = build_extraction_disclosures(source="image_ingest")
_v2_src_roots = [sgl_dir] if sgl_dir else list(host_spec_roots)
stream_event_graph = extract_stream_event_graph(_v2_src_roots, comm_inventory=comm_inventory)
kernel_geometry_v2 = extract_kernel_geometry_v2(
    entries,
    arch=TARGET_ARCH,
    host_launch_specs=host_launch_specs,
    search_roots=host_spec_roots,
)
memory_patterns = extract_memory_patterns(entries, search_roots=host_spec_roots)
graph_capture_and_jit = extract_graph_capture_and_jit(_v2_src_roots)

catalog_meta = {
    "schema": CATALOG_SCHEMA,
    "compat_schemas": ["hsim.image_catalog.v1"],
    "extractor_version": SCRIPT_VERSION,
    "pack_kind": "image_ingest",
    "catalog_id": CATALOG_ID,
    "image_ref": IMAGE_REF,
    "image_digest": IMAGE_DIGEST,
    "gfx_arch": TARGET_ARCH,
    "pack_mode": PACK_MODE,
    "framework": framework,
    "model_spec": MODEL_SPEC,
    "versions": versions,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "elapsed_s": round(time.time() - t0, 2),
    "server_args_count": len(server_args_defaults),
    "server_args_defaults": server_args_defaults,
    "memory_topology": memory_topology,
    "comm_micro_mechanisms": comm_micro_mechanisms,
    "stream_event_graph": stream_event_graph,
    "kernel_geometry_v2": kernel_geometry_v2,
    "memory_patterns": memory_patterns,
    "graph_capture_and_jit": graph_capture_and_jit,
    "comm_inventory": comm_inventory,
    "host_launch_specs": host_launch_specs,
    "parallel_binding": derive_parallel_binding(
        comm_inventory, host_launch_specs, entries, server_args_defaults, TARGET_ARCH,
        MODEL_SPEC, registry_ops, ingest_diagnostics=ingest_diagnostics,
    ),
    "ingest_diagnostics": ingest_diagnostics,
    "extraction_disclosures": extraction_disclosures,
    "stats": {
        "total_indexed_kernels": len(entries),
        "packed_co_binaries": packed_co_count,
        "packed_co_mb": round(packed_co_bytes / (1024.0 * 1024.0), 2),
        "registry_ops_count": len(registry_ops),
        "role_counts": role_counts,
        "packed_role_counts": packed_role_counts,
        "dwarf_enabled_co": sum(1 for e in entries if e.get("has_dwarf")),
        "gemm_tuned_rules": len(host_launch_specs["compute"]["aiter_gemm"]["rules"]),
        "fmoe_tuned_rules": len(host_launch_specs["compute"]["aiter_fmoe"]["rules"]),
        "kernel_geometry_v2_count": int(kernel_geometry_v2.get("count") or 0),
        "memory_patterns_count": int(memory_patterns.get("count") or 0),
        "capture_buckets_count": len(graph_capture_and_jit.get("capture_buckets") or []),
        "stream_event_nodes_count": len(stream_event_graph.get("nodes") or []),
    },
}

# 5b. Embedded L3/L4 dry-run framework probe (zero-dependency, stdlib-only)
dryrun_pack_files = {}
try:
    dryrun_pack_files, dryrun_summary = extract_embedded_dryrun_pack(
        framework=framework,
        sgl_dir=sgl_dir or "",
        vllm_dir=find_pkg_dir("vllm") or "",
        versions=versions,
        server_args_defaults=server_args_defaults,
        model_spec=MODEL_SPEC,
        target_arch=TARGET_ARCH,
        image_ref=IMAGE_REF,
        image_digest=IMAGE_DIGEST,
        launch_cmd=LAUNCH_CMD,
        env_dict=dict(os.environ),
    )
    catalog_meta["dryrun_pack"] = dryrun_summary
    log(f"  Embedded L3 dry-run pack: files={dryrun_summary['files']}, sim_overrides={dryrun_summary['sim_overrides_keys']}")
except Exception as _dr_exc:
    log(f"  [WARN] Embedded L3 dry-run pack skipped: {_dr_exc}")

# 6. Write single output bundle directly into /hsim_out and chown to host user
log(f"Step 5/5: Writing output bundle {OUT_BASENAME} ({packed_co_count} .co files, {catalog_meta['stats']['packed_co_mb']} MB raw)...")
final_out = os.path.join(OUT_DIR, OUT_BASENAME)
ks_payload = {"schema": "hsim.kernel_store.v1", "catalog_id": CATALOG_ID, "entries": entries}
reg_payload = {"framework": framework, "versions": versions, "ops": registry_ops}

if OUT_BASENAME.lower().endswith(".json"):
    bundle = {
        "schema": CATALOG_SCHEMA,
        "compat_schemas": ["hsim.image_catalog.v1"],
        "image_catalog": catalog_meta,
        "kernel_store": ks_payload,
        "sglang_kernels_registry": reg_payload,
        **({"dryrun_pack_files": dryrun_pack_files} if dryrun_pack_files else {}),
    }
    with open(final_out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
else:
    def _add_json_bytes(tar_obj, arcname, obj):
        raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
        ti = tarfile.TarInfo(name=arcname)
        ti.size = len(raw)
        ti.mode = 0o644
        ti.mtime = int(time.time())
        tar_obj.addfile(ti, io.BytesIO(raw))

    with tarfile.open(final_out, "w:gz", compresslevel=6) as tar:
        _add_json_bytes(tar, "image_catalog.json", catalog_meta)
        _add_json_bytes(tar, "kernel_store.json", ks_payload)
        _add_json_bytes(tar, "sglang_kernels_registry.json", reg_payload)
        _add_json_bytes(tar, "dispatch_tables.json", dispatch_tables_payload)
        _add_json_bytes(tar, "golden_dispatch.json", golden_dispatch_payload)
        for _df_name, _df_obj in dryrun_pack_files.items():
            _add_json_bytes(tar, f"dryrun/{_df_name}", _df_obj)
        if framework == "sglang" and sgl_dir:
            _srt_root = os.path.join(sgl_dir, "srt") if os.path.isdir(os.path.join(sgl_dir, "srt")) else sgl_dir
            if os.path.isfile(os.path.join(_srt_root, "models", "deepseek_v2.py")):
                _sbuf = io.BytesIO()
                _sfiles = 0
                with tarfile.open(fileobj=_sbuf, mode="w:gz", compresslevel=6) as _star:
                    for _sub in ("models", "layers", "speculative", "model_executor", "arg_groups", "batch_overlap", "distributed"):
                        _sp = os.path.join(_srt_root, _sub)
                        if not os.path.isdir(_sp):
                            continue
                        for _dp, _dns, _fns in os.walk(_sp):
                            _dns[:] = [d for d in _dns if d != "__pycache__"]
                            for _fn in _fns:
                                if not _fn.endswith(".py"):
                                    continue
                                _fp = os.path.join(_dp, _fn)
                                _rel = os.path.relpath(_fp, _srt_root).replace(os.sep, "/")
                                try:
                                    _star.add(_fp, arcname=f"sglang_srt/{_rel}", recursive=False)
                                    _sfiles += 1
                                except Exception:
                                    pass
                    # Also extract sglang/kernels and aiter/aiter .py directly from image (no external full_src.tar.gz needed)
                    for _arc_prefix, _extra_root in (
                        ("sglang_kernels", os.path.join(sgl_dir, "kernels")),
                        ("aiter", aiter_dir or ""),
                    ):
                        if not _extra_root or not os.path.isdir(_extra_root):
                            continue
                        for _dp, _dns, _fns in os.walk(_extra_root):
                            _dns[:] = [d for d in _dns if d != "__pycache__"]
                            for _fn in _fns:
                                if not _fn.endswith(".py"):
                                    continue
                                _fp = os.path.join(_dp, _fn)
                                _rel = os.path.relpath(_fp, _extra_root).replace(os.sep, "/")
                                try:
                                    _star.add(_fp, arcname=f"{_arc_prefix}/{_rel}", recursive=False)
                                    _sfiles += 1
                                except Exception:
                                    pass
                if _sfiles > 0:
                    _sbytes = _sbuf.getvalue()
                    _sti = tarfile.TarInfo(name="dryrun/sglang_srt_src.tar.gz")
                    _sti.size = len(_sbytes)
                    _sti.mode = 0o644
                    _sti.mtime = int(time.time())
                    tar.addfile(_sti, io.BytesIO(_sbytes))
        for src_fp, safe_fn, inline_bytes in selected_co_files:
            try:
                if inline_bytes is not None:
                    ti = tarfile.TarInfo(name=f"co/{safe_fn}")
                    ti.size = len(inline_bytes)
                    ti.mode = 0o644
                    ti.mtime = int(time.time())
                    tar.addfile(ti, io.BytesIO(inline_bytes))
                else:
                    tar.add(src_fp, arcname=f"co/{safe_fn}", recursive=False)
            except Exception:
                pass

try:
    os.chmod(final_out, 0o644)
    if HOST_UID >= 0 and HOST_GID >= 0:
        os.chown(final_out, HOST_UID, HOST_GID)
except Exception:
    pass

log(f"Done in {time.time() - t0:.1f}s.")
print(json.dumps({
    **catalog_meta["stats"],
    "server_args_count": catalog_meta["server_args_count"],
    "comm_detected": [c["component"] for c in comm_inventory["components"] if c["form"] != "absent"],
}))
'''


# ---------------------------------------------------------------------------
# Embedded Tier-2 model-bind probe (backfills missing_kernels.json inside Docker)
# Writes a single .tar.gz bundle directly into /hsim_out and chowns it to host user.
# ---------------------------------------------------------------------------
_CONTAINER_BIND_PY = r'''
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

OUT_DIR = sys.argv[1]
OUT_BASENAME = sys.argv[2]
TARGET_ARCH = sys.argv[3].lower().strip()
MISSING_JSON = sys.argv[4]
IMAGE_REF = sys.argv[5]
MODEL_NAME = sys.argv[6]
MAX_CO_BYTES = int(sys.argv[7]) * 1024 * 1024
HOST_UID = int(sys.argv[8])
HOST_GID = int(sys.argv[9])
MODEL_SPEC = json.loads(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10].strip() else {}
MODEL_HIDDEN_DIM = int(MODEL_SPEC.get("hidden_dim") or 7168)
MODEL_N_ROUTED = int(MODEL_SPEC.get("n_routed_experts") if "n_routed_experts" in MODEL_SPEC else 256)
MODEL_HEAD_DIM = int(MODEL_SPEC.get("head_dim") or 128)
MODEL_ROPE_HD = int(MODEL_SPEC.get("rope_head_dim") or MODEL_HEAD_DIM or 128)

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

t0 = time.time()
_GFX_RE = re.compile(r"gfx[0-9][0-9a-f]{2,3}")
_SKIP_DIRS = {"__pycache__", ".git", "tests", "test", "docs", "examples"}


def log(msg):
    print(f"  [{time.time() - t0:5.1f}s] {msg}", file=sys.stderr, flush=True)


def extract_explicit_gfx(text):
    m = _GFX_RE.search(text.lower())
    return m.group(0) if m else ""


raw_missing = json.load(open(MISSING_JSON, "r", encoding="utf-8"))
requests = raw_missing.get("missing_requests") if isinstance(raw_missing, dict) else (raw_missing if isinstance(raw_missing, list) else [])
wanted_roles = {str(r.get("role") or "").lower() for r in requests if isinstance(r, dict) and r.get("role")}
log(f"Requested {len(wanted_roles)} missing roles for {TARGET_ARCH}: {sorted(wanted_roles)}")


__HSIM_FATBIN_HELPER__


def find_pkg_dir(pkg_name):
    try:
        spec = importlib.util.find_spec(pkg_name)
        if spec and spec.submodule_search_locations:
            return os.path.realpath(list(spec.submodule_search_locations)[0])
        if spec and spec.origin and os.path.isfile(spec.origin):
            return os.path.realpath(os.path.dirname(spec.origin))
    except Exception:
        pass
    for ws in ("/sgl-workspace", "/workspace", "/app", "/opt"):
        for cand in (
            os.path.join(ws, pkg_name, "python", pkg_name),
            os.path.join(ws, pkg_name, pkg_name),
            os.path.join(ws, pkg_name),
        ):
            if os.path.isdir(cand):
                return os.path.realpath(cand)
    return ""


def role_keywords(role):
    mapping = {
        "glue_rmsnorm": ("rmsnorm", "rms_norm", "layernorm", "fused_add_rms"),
        "glue_rope_kv": ("rope", "rotary", "kv_cache", "reshape_and_cache", "concat_and_cache"),
        "glue_moe_align": ("moe_align", "align_block", "moe_sum", "moe_permute", "moe_sort"),
        "glue_quant": ("quant", "per_token_group_quant", "scaled_fp8", "silu_and_mul", "gelu_and_mul"),
        "glue_sampler": ("sampler", "greedy", "verify_tree", "top_k_top_p", "rejection_sample"),
        "mori_comm": ("mori", "alltoall", "all_to_all", "ep_dispatch", "ep_combine", "dispatch_intra", "dispatch_inter", "combine_intra", "combine_inter", "rocshmem", "shmem_put", "shmem_get", "deepep", "deep_ep"),
        "comm_allreduce": ("allreduce", "all_reduce", "rccl", "nccldevkernel_allreduce", "cross_device_reduce"),
        "allreduce_rmsnorm": ("allreduce", "all_reduce", "fused_ar"),
        "allreduce_rmsnorm_qnt": ("allreduce", "all_reduce", "qnt", "quant"),
        "fmoe_fp8_s2": ("fmoe", "stage2", "2stages"),
        "fmoe_fp8": ("fmoe", "fused_moe", "stage1"),
        "mla_decode": ("mla",),
        "mla_decode_mtp": ("mla", "qseqlen"),
        "fmha_prefill": ("fmha", "fwd_hd", "flash_attn"),
        "paged_attn": ("pa_", "paged_attn", "paged_attention"),
        "topk": ("topk", "biased_grouped_topk"),
        "gemm_fp8": ("fp8gemm", "a8w8", "blockscale", "bpreshuffle", "w8a8"),
        "gemm_bf16": ("bf16gemm",),
    }
    return mapping.get(role, (role,))


# 1. Search target-arch .co/.hsaco AND unbundle .so/.a fatbins across aiter, mori, deep_ep, sgl_kernel, sglang, ROCm
aiter_d = find_pkg_dir("aiter")
mori_d = find_pkg_dir("mori") or find_pkg_dir("mori_ep")
deepep_d = find_pkg_dir("deep_ep") or find_pkg_dir("deepep")
cand_roots = [
    aiter_d,
    os.path.join(os.path.dirname(aiter_d), "hsa") if aiter_d else "",
    os.path.join(aiter_d, "jit", "build") if aiter_d else "",
    "/sgl-workspace/aiter/aiter/jit/build",
    "/root/.aiter",
    mori_d,
    os.path.join(os.path.dirname(os.path.dirname(mori_d)) if os.path.basename(os.path.dirname(mori_d)) == "python" else os.path.dirname(mori_d), "build") if mori_d else "",
    "/sgl-workspace/mori/build",
    deepep_d,
    find_pkg_dir("sgl_kernel"),
    find_pkg_dir("sglang"),
    "/root/.triton",
    "/opt/rocm/lib/hipblaslt/library",
]
roots = []
seen_r = set()
for d in cand_roots:
    if d and os.path.isdir(d):
        rp = os.path.realpath(d)
        if rp not in seen_r:
            seen_r.add(rp)
            roots.append(rp)

entries = []
packed_bytes = 0
seen_sha = set()
used_names = set()
co_payloads = []  # (safe_fn, bytes)
satisfied_roles = set()
fatbin_unbundled = 0


def _pack_co_bytes(raw_bytes, base_fn, matched_role, source_tag, symbol="", elf_info=None):
    global packed_bytes
    sz = len(raw_bytes)
    max_single_bytes = 256 * 1024 * 1024
    if sz <= 64 or sz > max_single_bytes or (packed_bytes + sz) > MAX_CO_BYTES:
        return False
    h = hashlib.sha256(raw_bytes).hexdigest()
    safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", base_fn)
    if not safe_fn.endswith((".co", ".hsaco")):
        safe_fn += ".co"
    if h in seen_sha:
        # Still allow companion role entry referencing already-packed binary
        existing = next((e for e in entries if e.get("sha256") == h), None)
        if existing and not any(e["role"] == matched_role and e.get("sha256") == h for e in entries):
            entries.append({
                "id": f"bind:{matched_role}:{len(entries)}",
                "filename": existing["filename"],
                "arch": TARGET_ARCH,
                "role": matched_role,
                "precision": "fp8",
                "source": source_tag,
                "rel_path": existing["rel_path"],
                "has_binary": True,
                "size_bytes": sz,
                "sha256": h,
                "symbol": symbol,
            })
            satisfied_roles.add(matched_role)
            return True
        return False
    seen_sha.add(h)
    if safe_fn in used_names:
        stem, ext = os.path.splitext(safe_fn)
        safe_fn = f"{stem}_{len(entries)}{ext}"
    used_names.add(safe_fn)
    einfo = elf_info or inspect_amdgpu_co_bytes(raw_bytes)
    co_payloads.append((safe_fn, raw_bytes))
    packed_bytes += sz
    entries.append({
        "id": f"bind:{matched_role}:{len(entries)}",
        "filename": safe_fn,
        "arch": TARGET_ARCH,
        "role": matched_role,
        "precision": "fp8",
        "source": source_tag,
        "rel_path": f"co/{safe_fn}",
        "has_binary": True,
        "size_bytes": sz,
        "sha256": h,
        "symbol": symbol or (einfo["kernels"][0]["name"] if einfo.get("kernels") else ""),
        "has_dwarf": bool(einfo.get("has_dwarf")),
        "lds_bytes": int(einfo.get("lds_bytes", 0)),
        "vgpr_count": int(einfo.get("vgpr_count", 0)),
        "sgpr_count": int(einfo.get("sgpr_count", 0)),
    })
    satisfied_roles.add(matched_role)
    return True


seen_files = set()
for root in roots:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and not (extract_explicit_gfx(d) and extract_explicit_gfx(d) != TARGET_ARCH)
        ]
        if packed_bytes >= MAX_CO_BYTES:
            break
        dir_gfx = extract_explicit_gfx(dirpath)
        if dir_gfx and dir_gfx != TARGET_ARCH:
            continue
        for fn in sorted(filenames):
            low_fn = fn.lower()
            is_co = low_fn.endswith((".co", ".hsaco"))
            is_so_or_a = (not is_co) and (low_fn.endswith(".so") or ".so." in low_fn or low_fn.endswith(".a"))
            if not is_co and not is_so_or_a:
                continue
            fn_gfx = extract_explicit_gfx(low_fn)
            if fn_gfx and fn_gfx != TARGET_ARCH:
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            rp_fp = os.path.realpath(fp)
            if rp_fp in seen_files:
                continue
            seen_files.add(rp_fp)

            if is_co:
                low = low_fn + " " + dirpath.lower()
                matched_role = ""
                for r in wanted_roles:
                    if any(kw in low for kw in role_keywords(r)):
                        matched_role = r
                        break
                if not matched_role:
                    continue
                try:
                    raw_bytes = open(fp, "rb").read()
                except Exception:
                    continue
                _pack_co_bytes(raw_bytes, fn, matched_role, "model_bind_co")
            elif is_so_or_a:
                tus = extract_all_fatbin_cos_for_arch(fp, TARGET_ARCH, max_cos=256)
                if not tus:
                    continue
                stem_base = re.sub(r"(\.abi3|\.cpython-[^./]+)?(\.so(\.[0-9]+)*|\.a)$", "", fn, flags=re.IGNORECASE)
                for tu_idx, raw_bytes, einfo in tus:
                    k_names = [k.get("name") or k.get("symbol") or "" for k in (einfo.get("kernels") or [])]
                    haystack = (low_fn + " " + " ".join(k_names)).lower()
                    matched_pairs = []
                    for r in wanted_roles:
                        kws = role_keywords(r)
                        hit_sym = ""
                        for kn in k_names:
                            if any(kw in kn.lower() for kw in kws):
                                hit_sym = kn
                                break
                        if hit_sym or any(kw in haystack for kw in kws):
                            matched_pairs.append((r, hit_sym))
                    if not matched_pairs:
                        continue
                    fatbin_unbundled += 1
                    for mr, msym in matched_pairs:
                        out_name = f"{stem_base}_tu{tu_idx}_{TARGET_ARCH}_fb.co"
                        _pack_co_bytes(raw_bytes, out_name, mr, "model_bind_fatbin_co", symbol=msym, elf_info=einfo)

# Check ROCm collective libraries if comm roles are still missing
if any(r in wanted_roles and r not in satisfied_roles for r in ("mori_comm", "comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt")):
    for comm_lib in ("/opt/rocm/lib/librccl.so", "/opt/rocm/lib/librocshmem.a", "/opt/rocm/lib/librocshmem.so"):
        if not os.path.isfile(comm_lib):
            continue
        tus = extract_all_fatbin_cos_for_arch(os.path.realpath(comm_lib), TARGET_ARCH, max_cos=128)
        stem_base = os.path.splitext(os.path.basename(comm_lib))[0]
        for tu_idx, raw_bytes, einfo in tus:
            k_names = [k.get("name") or k.get("symbol") or "" for k in (einfo.get("kernels") or [])]
            haystack = (stem_base + " " + " ".join(k_names)).lower()
            for r in wanted_roles:
                if r in ("mori_comm", "comm_allreduce", "allreduce_rmsnorm", "allreduce_rmsnorm_qnt"):
                    if any(kw in haystack for kw in role_keywords(r)):
                        fatbin_unbundled += 1
                        _pack_co_bytes(raw_bytes, f"{stem_base}_tu{tu_idx}_{TARGET_ARCH}_fb.co", r, "model_bind_fatbin_co", symbol=(k_names[0] if k_names else ""), elf_info=einfo)

# Backfill MORI EP dispatch & combine via CPU-only hipcc --genco -g if still missing
_bind_hipcc = _find_rocm_tool(("hipcc",))
if "mori_comm" in wanted_roles and _bind_hipcc:
    _have_disp = any("dispatch" in (e.get("filename", "") + " " + e.get("symbol", "")).lower() for e in entries if e.get("role") == "mori_comm")
    _have_comb = any("combine" in (e.get("filename", "") + " " + e.get("symbol", "")).lower() for e in entries if e.get("role") == "mori_comm")
    _mori_jit_root = ""
    for _cand_r in (
        (os.path.dirname(os.path.dirname(mori_d)) if (mori_d and os.path.basename(os.path.dirname(mori_d)) == "python") else (os.path.dirname(mori_d) if mori_d else "")),
        os.path.join(mori_d, "_jit-sources") if mori_d else "",
        "/sgl-workspace/mori", "/workspace/mori", "/app/mori",
    ):
        if _cand_r and os.path.isfile(os.path.join(_cand_r, "src", "ops", "kernels", "ep_common.hip")):
            _mori_jit_root = os.path.realpath(_cand_r)
            break
    if _mori_jit_root and (not _have_disp or not _have_comb):
        _jobs = []
        if not _have_disp:
            _jobs.append(("dispatch", f"mori_ep_intranode_dispatch_{TARGET_ARCH}_jit.co",
                '#include "src/ops/kernels/ep_common.hip"\nMORI_DEFINE_GPU_STATES\n'
                'WRAP_BOOL_ENTRY(EpDispatchIntraNodeKernel, bf16, hip_bfloat16, false)\n'
                'MORI_FP8_FNUZ(WRAP_BOOL_ENTRY(EpDispatchIntraNodeKernel, fp8_fnuz, __hip_fp8_e4m3_fnuz, false))\n'
                'MORI_FP8_OCP(WRAP_BOOL_ENTRY(EpDispatchIntraNodeKernel, fp8_ocp, __hip_fp8_e4m3, false))\n'
                'WRAP_BOOL(EpDispatchIntraNodeLLKernel, bf16, hip_bfloat16, false)\n'
                'MORI_FP8_FNUZ(WRAP_BOOL(EpDispatchIntraNodeLLKernel, fp8_fnuz, __hip_fp8_e4m3_fnuz, false))\n'
                'MORI_FP8_OCP(WRAP_BOOL(EpDispatchIntraNodeLLKernel, fp8_ocp, __hip_fp8_e4m3, false))\n'))
        if not _have_comb:
            _jobs.append(("combine", f"mori_ep_intranode_combine_{TARGET_ARCH}_jit.co",
                '#include "src/ops/kernels/ep_common.hip"\nMORI_DEFINE_GPU_STATES\n'
                'WRAP_BOOL3_ENTRY(EpCombineIntraNodeKernel, bf16_p2p, hip_bfloat16, true, false, false)\n'
                'WRAP_BOOL3_ENTRY(EpCombineIntraNodeKernel, bf16_nop2p, hip_bfloat16, false, false, false)\n'
                'MORI_FP8_ANY(WRAP_BOOL4_ENTRY(EpCombineIntraNodeKernel, bf16_nop2p_fp8_blockwise, hip_bfloat16, false, false, false, true))\n'))
        def _bind_compile(job):
            _ph, _fn, _src = job
            _sp = os.path.join(OUT_DIR, f"_bind_mori_{_ph}_{os.getpid()}.hip")
            _op = os.path.join(OUT_DIR, f"_bind_mori_{_ph}_{os.getpid()}.hsaco")
            try:
                open(_sp, "w", encoding="utf-8").write(_src)
                _extra = ["-DHIP_ENABLE_GFX950_OCP_BUILTINS=1"] if "gfx950" in TARGET_ARCH else []
                _r = subprocess.run(
                    [_bind_hipcc, "--genco", f"--offload-arch={TARGET_ARCH}", "-std=c++17", "-O2", "-g",
                     "-D__HIP_PLATFORM_AMD__", "-DHIP_ENABLE_WARP_SYNC_BUILTINS", *_extra,
                     "-I", os.path.join(_mori_jit_root, "include"), "-I", _mori_jit_root, _sp, "-o", _op],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=150, check=False,
                )
                if _r.returncode == 0 and os.path.isfile(_op) and os.path.getsize(_op) > 64:
                    _raw = open(_op, "rb").read()
                    _cands = [ _raw ] if _raw[:4] == b"\x7fELF" else (
                        _parse_uncompressed_clang_bundles(_raw, TARGET_ARCH)
                        + _decompress_ccob_blocks(_raw, TARGET_ARCH)[0]
                        + _unbundle_via_rocm_tools(_op, TARGET_ARCH, max_cos=32)
                    )
                    for _cb in _cands:
                        if _cb[:4] == b"\x7fELF":
                            _ei = inspect_amdgpu_co_bytes(_cb)
                            if _ei.get("is_amdgpu") and _ei.get("kernels"):
                                return (_fn, _cb, _ei)
            except Exception:
                pass
            finally:
                for _t in (_sp, _op):
                    try:
                        if os.path.exists(_t):
                            os.unlink(_t)
                    except OSError:
                        pass
            return None
        with ThreadPoolExecutor(max_workers=max(1, len(_jobs))) as _pool:
            for _res in _pool.map(_bind_compile, _jobs):
                if _res:
                    _fn, _cb, _ei = _res
                    _knames = [k.get("name") or k.get("symbol") or "" for k in _ei["kernels"]]
                    _pack_co_bytes(_cb, _fn, "mori_comm", "mori_hipcc_jit_co", symbol=(_knames[0] if _knames else ""), elf_info=_ei)

# 2. Optional CPU-only Triton AOT compilation for still-missing glue kernels
triton_compiled = []
triton_proxy_roles = []
try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    target = GPUTarget("hip", TARGET_ARCH, 64)

    @triton.jit
    def _hsim_rmsnorm_kernel(X, W, Y, stride, N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1e-6)
        tl.store(Y + row * stride + cols, (x * rms * w).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hsim_fp8_quant_kernel(X, Y, S, N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-6)
        tl.store(S + row, scale)
        tl.store(Y + row * N + cols, (x / scale).to(tl.float8e4b8), mask=mask)

    @triton.jit
    def _hsim_rope_kv_kernel(Q, COS, SIN, OUT, HD: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        half = HD // 2
        offs = tl.arange(0, BLOCK)
        mask = offs < half
        q0 = tl.load(Q + row * HD + offs, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(Q + row * HD + half + offs, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(COS + row * half + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(SIN + row * half + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + row * HD + offs, (q0 * c - q1 * s).to(tl.bfloat16), mask=mask)
        tl.store(OUT + row * HD + half + offs, (q1 * c + q0 * s).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hsim_moe_align_kernel(IDS, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(IDS + offs, mask=mask, other=0)
        tl.store(OUT + offs, v, mask=mask)

    def _pow2_clamp(val, lo, hi):
        p = 1
        while p < val and p < hi:
            p <<= 1
        return max(lo, min(hi, p))

    _rms_n = max(64, MODEL_HIDDEN_DIM)
    _rms_blk = _pow2_clamp(_rms_n, 64, 1024)
    _rope_hd = max(32, MODEL_ROPE_HD)
    if _rope_hd % 2 != 0:
        _rope_hd += 1
    _rope_blk = _pow2_clamp(_rope_hd // 2, 32, 128)
    _align_n = max(256, max(16, MODEL_N_ROUTED) * 16)

    aot_specs = []
    if "glue_rmsnorm" in wanted_roles and "glue_rmsnorm" not in satisfied_roles:
        aot_specs.append(("glue_rmsnorm", "bf16", f"triton_aot_rmsnorm_{TARGET_ARCH}.co", _hsim_rmsnorm_kernel, {"X": "*bf16", "W": "*bf16", "Y": "*bf16", "stride": "i32"}, {"N": _rms_n, "BLOCK": _rms_blk}))
    if "glue_quant" in wanted_roles and "glue_quant" not in satisfied_roles:
        aot_specs.append(("glue_quant", "fp8", f"triton_aot_fp8_quant_{TARGET_ARCH}.co", _hsim_fp8_quant_kernel, {"X": "*bf16", "Y": "*fp8e4b8", "S": "*fp32"}, {"N": 128, "BLOCK": 128}))
    if "glue_rope_kv" in wanted_roles and "glue_rope_kv" not in satisfied_roles:
        aot_specs.append(("glue_rope_kv", "bf16", f"triton_aot_rope_kv_{TARGET_ARCH}.co", _hsim_rope_kv_kernel, {"Q": "*bf16", "COS": "*fp32", "SIN": "*fp32", "OUT": "*bf16"}, {"HD": _rope_hd, "BLOCK": _rope_blk}))
    if "glue_moe_align" in wanted_roles and "glue_moe_align" not in satisfied_roles:
        aot_specs.append(("glue_moe_align", "int32", f"triton_aot_moe_align_{TARGET_ARCH}.co", _hsim_moe_align_kernel, {"IDS": "*i32", "OUT": "*i32"}, {"N": _align_n, "BLOCK": 256}))

    for role, prec, out_fn, fn_obj, sig, consts in aot_specs:
        try:
            src = triton.compiler.ASTSource(fn=fn_obj, signature=sig, constexprs=consts)
            compiled = triton.compile(src, target=target)
            hsaco = compiled.asm.get("hsaco")
            if isinstance(hsaco, (bytes, bytearray)) and len(hsaco) > 64:
                raw_bytes = bytes(hsaco)
                co_payloads.append((out_fn, raw_bytes))
                h = hashlib.sha256(raw_bytes).hexdigest()
                entries.append({
                    "id": f"bind:triton:{role}",
                    "filename": out_fn,
                    "arch": TARGET_ARCH,
                    "role": role,
                    "precision": prec,
                    "source": "triton_aot",
                    "rel_path": f"co/{out_fn}",
                    "has_binary": True,
                    "size_bytes": len(raw_bytes),
                    "sha256": h,
                    "extra": {"source_kind": "triton_aot_model_bind", "is_proxy_kernel": True},
                })
                triton_compiled.append(out_fn)
                triton_proxy_roles.append(role)
        except Exception:
            pass
except Exception:
    pass

meta = {
    "schema": "hsim.image_catalog.v1",
    "pack_kind": "model_bind",
    "image_ref": IMAGE_REF,
    "model": MODEL_NAME,
    "gfx_arch": TARGET_ARCH,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "elapsed_s": round(time.time() - t0, 2),
    "requested_roles": sorted(wanted_roles),
    "triton_aot_compiled": triton_compiled,
    "triton_aot_proxy_roles": triton_proxy_roles,
    "fatbin_unbundled_cos": fatbin_unbundled,
    "stats": {
        "total_indexed_kernels": len(entries),
        "packed_co_binaries": sum(1 for e in entries if e["has_binary"]),
        "packed_co_mb": round(sum(e["size_bytes"] for e in entries) / (1024.0 * 1024.0), 2),
    },
}

final_out = os.path.join(OUT_DIR, OUT_BASENAME)


def _add_bytes(tar_obj, arcname, raw):
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(raw)
    ti.mode = 0o644
    ti.mtime = int(time.time())
    tar_obj.addfile(ti, io.BytesIO(raw))


with tarfile.open(final_out, "w:gz", compresslevel=6) as tar:
    _add_bytes(tar, "image_catalog.json", json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
    _add_bytes(tar, "kernel_store.json", json.dumps({"schema": "hsim.kernel_store.v1", "entries": entries}, indent=2, ensure_ascii=False).encode("utf-8"))
    for safe_fn, raw_bytes in co_payloads:
        _add_bytes(tar, f"co/{safe_fn}", raw_bytes)

try:
    os.chmod(final_out, 0o644)
    if HOST_UID >= 0 and HOST_GID >= 0:
        os.chown(final_out, HOST_UID, HOST_GID)
except Exception:
    pass

log(f"Backfill bundle written in {time.time() - t0:.1f}s.")
print(json.dumps(meta["stats"]))
'''


def _slugify(text: str, max_len: int = 56) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", text.strip())
    s = re.sub(r"_+", "_", s).strip("._-")
    return (s or "image_catalog")[:max_len]


def _host_uid_gid() -> tuple[int, int]:
    uid = os.getuid() if hasattr(os, "getuid") else -1
    gid = os.getgid() if hasattr(os, "getgid") else -1
    return uid, gid


def _inspect_docker_digest(image: str) -> str:
    try:
        out = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        ).strip()
        return out
    except Exception:
        return ""


def _create_tar_gz(src_dir: str, out_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with tarfile.open(out_path, "w:gz", compresslevel=6) as tar:
        for dirpath, _, filenames in os.walk(src_dir):
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                arcname = os.path.relpath(full, src_dir).replace(os.sep, "/")
                tar.add(full, arcname=arcname, recursive=False)
    return os.path.getsize(out_path)


def _run_docker_streaming(cmd: List[str]) -> tuple[int, str]:
    """Run docker command streaming progress from stderr in real time while capturing stdout JSON."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=None,  # stream container progress directly to user's terminal!
        text=True,
    )
    stdout_text, _ = proc.communicate()
    return proc.returncode or 0, (stdout_text or "").strip()


def cmd_image_ingest(args: argparse.Namespace) -> int:
    if not args.image and not args.rootfs:
        print("Error: specify either --image <docker-image> or --rootfs <dir>", file=sys.stderr)
        return 2

    try:
        model_spec = resolve_ingest_target_spec(
            model_arg=getattr(args, "model", ""),
            parallel=getattr(args, "parallel", ""),
            tp_size=getattr(args, "tp_size", None),
            dp_size=getattr(args, "dp_size", None),
            ep_size=getattr(args, "ep_size", None),
            pp_size=getattr(args, "pp_size", None),
            launch_cmd=getattr(args, "launch_cmd", ""),
            from_bundle=getattr(args, "from_bundle", ""),
            arch_arg=getattr(args, "arch", ""),
            from_l4=getattr(args, "from_l4", ""),
            use_l4_env=not bool(getattr(args, "no_l4_env", False)),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    enable_triton_aot = not bool(getattr(args, "no_triton_aot", False))

    arch = str(model_spec.pop("resolved_arch", "") or "gfx942").lower().strip()
    pack_mode = args.pack_mode.lower().strip()
    digest = _inspect_docker_digest(args.image) if args.image else ""
    short_hash = hashlib.sha256((digest or args.image or args.rootfs).encode()).hexdigest()[:8]
    base_tag = (args.image.split("/")[-1] if args.image else os.path.basename(os.path.abspath(args.rootfs)))
    catalog_id = _slugify(args.catalog_id or f"{base_tag}_{arch}_{short_hash}")

    out_path = args.out or f"{catalog_id}.tar.gz"
    if pack_mode == "index" and not args.out:
        out_path = f"{catalog_id}_index.json"
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs) or "."
    out_basename = os.path.basename(out_abs)
    os.makedirs(out_dir, exist_ok=True)

    host_uid, host_gid = _host_uid_gid()

    if args.image:
        print(f"[Pass-1 image-ingest v{SCRIPT_VERSION}] Probing Docker image (CPU-only): {args.image}", flush=True)
        print(f"  arch={arch}  pack_mode={pack_mode}  max_co={args.max_co_files} ({args.max_co_mb} MB)  catalog_id={catalog_id}", flush=True)
        print(
            f"  model={model_spec['model_id']} (source={model_spec['source']}, H={model_spec['hidden_dim']}, moe={model_spec['is_moe']}, triton_aot={enable_triton_aot})  "
            f"parallel={model_spec['parallel']} (tp={model_spec['tp_size']}, dp={model_spec['dp_size']}, ep={model_spec['ep_size']}, pp={model_spec['pp_size']}, "
            f"uses_ep={model_spec['uses_ep']}, uses_tp_ar={model_spec['uses_tp_allreduce']}, parallel_source={model_spec['parallel_source']})",
            flush=True,
        )
        print(
            f"  input_precedence={json.dumps(model_spec['input_precedence'], ensure_ascii=False)}",
            flush=True,
        )
        print(
            f"  l4_workload={json.dumps(model_spec['l4_workload'], ensure_ascii=False)}",
            flush=True,
        )
        runner_name = f".hsim_ingest_runner_{os.getpid()}.py"
        runner_host_path = os.path.join(out_dir, runner_name)
        expanded_script = (
            _CONTAINER_INGEST_PY
            .replace("__HSIM_FATBIN_HELPER__", _FATBIN_HELPER_PY)
            .replace("__HSIM_HOST_SPEC_HELPER__", _HOST_SPEC_HELPER_PY)
            .replace("__HSIM_DRYRUN_L3_HELPER__", _DRYRUN_L3_HELPER_PY)
            .replace("__HSIM_PARALLEL_BINDING_HELPER__", _PARALLEL_BINDING_HELPER_PY)
            .replace("__HSIM_CATALOG_V2_HELPER__", _CATALOG_V2_HELPER_PY)
            .replace("__HSIM_INGEST_CONSTANTS__", "\n".join([
                f"SCRIPT_VERSION = {SCRIPT_VERSION!r}",
                f"CATALOG_SCHEMA = {CATALOG_SCHEMA!r}",
                f"STORE_SCHEMA = {STORE_SCHEMA!r}",
            ]))
        )
        with open(runner_host_path, "w", encoding="utf-8") as rf:
            rf.write(expanded_script)
        try:
            os.chmod(runner_host_path, 0o644)
        except OSError:
            pass
        cmd = [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python3",
            "-v",
            f"{out_dir}:/hsim_out",
            args.image,
            f"/hsim_out/{runner_name}",
            "/hsim_out",
            out_basename,
            arch,
            pack_mode,
            str(args.max_co_files),
            str(args.max_co_mb),
            args.image,
            digest,
            catalog_id,
            str(host_uid),
            str(host_gid),
            json.dumps(model_spec),
            "1" if enable_triton_aot else "0",
            str(getattr(args, "launch_cmd", "") or ""),
            str(getattr(args, "max_cos", 256)),
        ]
        try:
            rc, stdout_summary = _run_docker_streaming(cmd)
        finally:
            try:
                if os.path.exists(runner_host_path):
                    os.remove(runner_host_path)
            except OSError:
                pass
        if rc != 0:
            print(f"[ERROR] Docker probe exited with code {rc}", file=sys.stderr)
            return rc
        if stdout_summary:
            print(f"  Container probe summary: {stdout_summary}", flush=True)
        # Single-entrypoint unified 0-GPU call-stack memory & multi-stream extraction (Compute + Comm 7-class mem_class)
        enable_unified_probe = (
            not bool(getattr(args, "no_unified_mem_probe", False))
            and pack_mode != "index"
            and out_abs.lower().endswith(".tar.gz")
            and os.path.isfile(out_abs)
        )
        if enable_unified_probe:
            try:
                _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if _repo_root not in sys.path:
                    sys.path.insert(0, _repo_root)
                from modules.kernel_isa.src.unified_attribution import run_unified_callstack_extraction

                print(f"[Pass-2 unified-callstack-probe] Running 0-GPU Compute+Comm 7-class mem_class & multi-stream extraction...", flush=True)
                with tempfile.TemporaryDirectory(prefix="hsim_unified_merge_") as _ustg:
                    with tarfile.open(out_abs, "r:gz") as _tf:
                        _tf.extractall(_ustg)
                    _ws = max(1, int(model_spec.get("world_size") or 8))
                    _ures = run_unified_callstack_extraction(
                        catalog_dir=_ustg,
                        image=args.image,
                        world_size=_ws,
                    )
                    _cov = _ures.get("coverage_summary") or {}
                    _cat_p = os.path.join(_ustg, "image_catalog.json")
                    if os.path.isfile(_cat_p):
                        with open(_cat_p, "r", encoding="utf-8") as _cf:
                            _cat = json.load(_cf)
                        _cat.setdefault("stats", {})["unified_mem_attribution"] = _cov
                        _cat["unified_mem_attribution_summary"] = {
                            "schema": _ures.get("schema"),
                            "coverage": _cov,
                            "memory_layout_gib": (_ures.get("memory_layout") or {}).get("accounted_owned_gpu_gib", 0.0),
                            "stream_events_captured": len(_ures.get("recorded_stream_events") or []),
                        }
                        with open(_cat_p, "w", encoding="utf-8") as _cf:
                            json.dump(_cat, _cf, indent=2, ensure_ascii=False)
                    _create_tar_gz(_ustg, out_abs)
                    print(
                        f"  Unified attribution merged: comm={_cov.get('comm_cos', 0)} "
                        f"({_cov.get('comm_high_conf_avg_pct', 0.0):.1f}% hi-conf), "
                        f"compute={_cov.get('compute_cos', 0)} "
                        f"({_cov.get('compute_high_conf_avg_pct', 0.0):.1f}% hi-conf), "
                        f"streams={_cov.get('stream_events_captured', 0)}",
                        flush=True,
                    )
            except ImportError:
                print("  [info] Standalone mode (modules/ not on host): skipping Pass-2 unified call-stack probe.", flush=True)
            except Exception as _uexc:
                print(f"  [warn] Pass-2 unified call-stack probe skipped: {_uexc}", flush=True)
        sz = os.path.getsize(out_abs)
    else:
        # Local rootfs walk (for unpacked tarballs / unit testing)
        print(f"[Tier-1 image-ingest v{SCRIPT_VERSION}] Scanning local rootfs: {args.rootfs}", flush=True)
        with tempfile.TemporaryDirectory(prefix="hsim_ingest_") as staging:
            _scan_local_rootfs(
                rootfs=os.path.abspath(args.rootfs),
                out_dir=staging,
                arch=arch,
                pack_mode=pack_mode,
                max_co_files=args.max_co_files,
                max_co_mb=args.max_co_mb,
                catalog_id=catalog_id,
                model_spec=model_spec,
                launch_cmd=str(getattr(args, "launch_cmd", "") or ""),
                max_cos=int(getattr(args, "max_cos", 256)),
                framework=str(getattr(args, "framework", "auto") or "auto"),
                gpu_backend=str(getattr(args, "gpu_backend", "auto") or "auto"),
                explicit_arch=str(getattr(args, "arch", "") or "").strip(),
            )
            if out_abs.lower().endswith(".json"):
                with open(os.path.join(staging, "image_catalog.json"), "r", encoding="utf-8") as _cf:
                    cat = json.load(_cf)
                with open(os.path.join(staging, "kernel_store.json"), "r", encoding="utf-8") as _kf:
                    ks = json.load(_kf)
                dryrun_files_json: Dict[str, Any] = {}
                dr_dir = os.path.join(staging, "dryrun")
                if os.path.isdir(dr_dir):
                    for fn in sorted(os.listdir(dr_dir)):
                        if fn.endswith(".json"):
                            with open(os.path.join(dr_dir, fn), "r", encoding="utf-8") as _df:
                                dryrun_files_json[fn] = json.load(_df)
                bundle = {
                    "schema": CATALOG_SCHEMA,
                    "image_catalog": cat,
                    "kernel_store": ks,
                    "sglang_kernels_registry": {},
                    **({"dryrun_pack_files": dryrun_files_json} if dryrun_files_json else {}),
                }
                with open(out_abs, "w", encoding="utf-8") as f:
                    json.dump(bundle, f, indent=2, ensure_ascii=False)
                sz = os.path.getsize(out_abs)
            else:
                sz = _create_tar_gz(staging, out_abs)

    print(f"\n[OK] Wrote Image Catalog bundle: {out_path} ({sz / (1024 * 1024):.2f} MB)")
    print("Next step: Open HeteroSim-GPU Web UI -> Profiles & Kernels -> Upload Image Catalog -> select this file.")
    return 0


def _infer_host_meta(filename: str, symbol: str = "", default_arch: str = "") -> Dict[str, Any]:
    try:
        from modules.kernel_isa.src.kernel_store import infer_kernel_metadata
        return infer_kernel_metadata(filename, symbol=symbol, default_arch=default_arch)
    except Exception:
        raw = f"{os.path.basename(filename)} {symbol}".lower()
        role = "other"
        if any(k in raw for k in ("allreduce", "all_reduce", "rccl_allreduce")):
            role = "allreduce_rmsnorm" if "rmsnorm" in raw else "comm_allreduce"
        elif any(k in raw for k in ("mori", "deepep", "alltoall", "ep_dispatch", "ep_combine", "rocshmem")):
            role = "mori_comm"
        elif "mla" in raw:
            role = "mla_decode"
        elif "fmoe" in raw or "fused_moe" in raw:
            role = "fmoe_fp8"
        elif "rmsnorm" in raw or "rms_norm" in raw:
            role = "glue_rmsnorm"
        elif "rope" in raw or "rotary" in raw or "kv_cache" in raw:
            role = "glue_rope_kv"
        elif "moe_align" in raw or "moe_sort" in raw:
            role = "glue_moe_align"
        elif "quant" in raw:
            role = "glue_quant"
        elif "gemm" in raw:
            role = "gemm_fp8"
        return {"arch": default_arch or "shared", "role": role, "precision": "fp8", "tile_m": 0, "tile_n": 0, "tile_k": 0, "split_k": False, "head_dim": 0, "q_seqlen": 0, "gqa_ratio": 0}


def _load_ingest_adapters():
    """Import sibling `ingest_adapters` module cleanly for script and package invocations."""
    try:
        from tools import ingest_adapters as _ia
        return _ia
    except Exception:
        _tools_dir = os.path.dirname(os.path.abspath(__file__))
        if _tools_dir not in sys.path:
            sys.path.insert(0, _tools_dir)
        import ingest_adapters as _ia
        return _ia


def _scan_local_rootfs(
    rootfs: str,
    out_dir: str,
    arch: str,
    pack_mode: str,
    max_co_files: int,
    max_co_mb: int,
    catalog_id: str,
    model_spec: Optional[Dict[str, Any]] = None,
    launch_cmd: str = "",
    max_cos: int = 256,
    framework: str = "auto",
    gpu_backend: str = "auto",
    explicit_arch: str = "",
) -> None:
    fw_req = str(framework or "auto").lower().strip()
    be_req = str(gpu_backend or "auto").lower().strip()
    if fw_req != "sglang" or be_req != "amdgcn":
        _ia = _load_ingest_adapters()
        _arch_hint = explicit_arch or (arch if str(arch or "").lower().startswith("sm_") else "auto")
        det_fw, det_be, det_arch = _ia.detect_framework_and_backend(
            rootfs,
            framework=fw_req,
            backend=be_req,
            arch=_arch_hint,
        )
        if det_fw == "vllm" or det_be == "cuda":
            eff_arch = det_arch if (be_req == "cuda" or det_be == "cuda" or not explicit_arch) else arch
            cat_v2, store_v2 = _ia.build_catalog_v2_from_rootfs(
                rootfs,
                framework=det_fw,
                backend=det_be,
                arch=eff_arch,
                catalog_id=catalog_id,
            )
            htr_traces = _ia.extract_cuda_htr_traces(rootfs, arch=eff_arch) if det_be == "cuda" else None
            _ia.write_catalog_v2_bundle(out_dir, cat_v2, store_v2, htr_traces=htr_traces)
            return

    gfx_re = re.compile(r"gfx[0-9][0-9a-f]{2,3}")
    co_out = os.path.join(out_dir, "co")
    os.makedirs(co_out, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    packed_files = 0
    packed_bytes = 0
    fatbin_unpacked_cos = 0
    max_bytes = max_co_mb * 1024 * 1024 if max_co_mb > 0 else 0
    seen_sha: set[str] = set()
    used_names: set[str] = set()
    skip_stats: Dict[str, int] = {"size_cap": 0, "budget_mb": 0, "budget_files": 0, "dup_sha": 0, "read_err": 0, "fatbin_tu_cap": 0}
    fatbin_truncation_events: List[Dict[str, Any]] = []

    def _emit_packed_co(raw_bytes: bytes, base_fn: str, source_tag: str, origin_rel: str, tu_idx: int = -1) -> None:
        nonlocal packed_files, packed_bytes
        sz = len(raw_bytes)
        if sz <= 64:
            return
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_sha:
            skip_stats["dup_sha"] += 1
            return
        einfo = inspect_amdgpu_co_bytes(raw_bytes)
        k_list = einfo.get("kernels") or []
        k_names = [str(k.get("name") or k.get("symbol") or "") for k in k_list if (k.get("name") or k.get("symbol"))]

        # Classify per-kernel roles inside the ELF so multi-kernel .so fatbin TUs cover every role
        role_hits: List[tuple[Dict[str, Any], str]] = []
        seen_r: set[str] = set()
        for kn in k_names:
            km = _infer_host_meta(kn, symbol=kn, default_arch=arch)
            if km["role"] == "other":
                km = _infer_host_meta(base_fn, symbol=kn, default_arch=arch)
            r = km["role"]
            if r != "other" and r not in seen_r:
                seen_r.add(r)
                role_hits.append((km, kn))
        if not role_hits:
            km = _infer_host_meta(base_fn, symbol=(k_names[0] if k_names else ""), default_arch=arch)
            role_hits.append((km, k_names[0] if k_names else ""))

        rel_p = ""
        has_bin = False
        safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", base_fn)
        if not safe_fn.endswith((".co", ".hsaco")):
            safe_fn += ".co"
        files_ok = (max_co_files <= 0) or (packed_files < max_co_files)
        bytes_ok = (max_bytes <= 0) or ((packed_bytes + sz) <= max_bytes)
        if pack_mode in ("curated", "full") and files_ok and bytes_ok:
            if safe_fn in used_names:
                stem, ext = os.path.splitext(safe_fn)
                safe_fn = f"{stem}_{packed_files}{ext}"
            used_names.add(safe_fn)
            dst = os.path.join(co_out, safe_fn)
            with open(dst, "wb") as wf:
                wf.write(raw_bytes)
            rel_p = f"co/{safe_fn}"
            has_bin = True
            seen_sha.add(digest)
            packed_files += 1
            packed_bytes += sz
        elif pack_mode in ("curated", "full"):
            if not files_ok:
                skip_stats["budget_files"] += 1
            elif not bytes_ok:
                skip_stats["budget_mb"] += 1

        for km, sym in role_hits:
            entries.append({
                "id": f"{catalog_id}:rootfs:{len(entries)}",
                "filename": safe_fn if has_bin else base_fn,
                "arch": einfo.get("elf_arch") or km.get("arch") or arch,
                "role": km.get("role", "other"),
                "precision": km.get("precision", "fp8"),
                "source": source_tag,
                "rel_path": rel_p,
                "origin_path": origin_rel,
                "has_binary": has_bin,
                "tile_m": km.get("tile_m", 0),
                "tile_n": km.get("tile_n", 0),
                "tile_k": km.get("tile_k", 0),
                "split_k": km.get("split_k", False),
                "head_dim": km.get("head_dim", 0),
                "q_seqlen": km.get("q_seqlen", 0),
                "gqa_ratio": km.get("gqa_ratio", 0),
                "size_bytes": sz,
                "sha256": digest if has_bin else "",
                "symbol": sym,
                "has_dwarf": bool(einfo.get("has_dwarf")),
                "lds_bytes": int(einfo.get("lds_bytes", 0)),
                "vgpr_count": int(einfo.get("vgpr_count", 0)),
                "agpr_count": int(einfo.get("agpr_count", 0)),
                "sgpr_count": int(einfo.get("sgpr_count", 0)),
                "private_bytes": int(einfo.get("private_bytes", 0)),
                "wave_size": int(einfo.get("wave_size", 64) or 64),
                "max_flat_workgroup_size": int(einfo.get("max_flat_workgroup_size", 0)),
                "reqd_workgroup_size": list(einfo.get("reqd_workgroup_size") or []),
                "kernarg_segment_size": int(einfo.get("kernarg_segment_size", 0)),
                "waves_per_block": int(einfo.get("waves_per_block", 0)),
                "extra": {
                    "source_kind": "hip_fatbin" if tu_idx >= 0 else "native_co",
                    "tu_index": tu_idx,
                    "kernel_count": len(k_names),
                    "kernels": k_names[:32],
                },
            })

    for dirpath, _, filenames in os.walk(rootfs):
        m_dir = gfx_re.search(dirpath.lower())
        if m_dir and m_dir.group(0) != arch:
            continue
        for fn in sorted(filenames):
            low_fn = fn.lower()
            is_co = low_fn.endswith((".co", ".hsaco"))
            is_so_or_a = (not is_co) and (low_fn.endswith(".so") or ".so." in low_fn or low_fn.endswith(".a"))
            if not is_co and not is_so_or_a:
                continue
            m_fn = gfx_re.search(low_fn)
            if m_fn and m_fn.group(0) != arch:
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp):
                continue
            rel_origin = os.path.relpath(fp, rootfs)
            if is_co:
                try:
                    with open(fp, "rb") as _rf:
                        raw = _rf.read()
                except OSError:
                    continue
                _emit_packed_co(raw, fn, "aiter_co", rel_origin, tu_idx=-1)
            elif is_so_or_a:
                _rf_trunc: Dict[str, Any] = {}
                tus = extract_all_fatbin_cos_for_arch(fp, arch, max_cos=max_cos, trunc_out=_rf_trunc)
                if int(_rf_trunc.get("dropped_tus") or 0) > 0:
                    _d = int(_rf_trunc["dropped_tus"])
                    skip_stats["fatbin_tu_cap"] += _d
                    fatbin_truncation_events.append({
                        "file": fn,
                        "source": "rootfs",
                        "limit": max_cos,
                        "extracted_tus": int(_rf_trunc.get("extracted_tus") or len(tus)),
                        "dropped_tus": _d,
                    })
                if not tus:
                    continue
                stem_base = re.sub(r"(\.abi3|\.cpython-[^./]+)?(\.so(\.[0-9]+)*|\.a)$", "", fn, flags=re.IGNORECASE)
                src_tag = (
                    "mori_fatbin_co" if "mori" in low_fn or "mori" in dirpath.lower()
                    else "rccl_fatbin_co" if "rccl" in low_fn
                    else "rocshmem_fatbin_co" if "rocshmem" in low_fn
                    else "sgl_kernel_fatbin_co" if "sgl" in low_fn or "sgl_kernel" in dirpath.lower()
                    else "aiter_fatbin_co"
                )
                for tu_idx, raw_co, _einfo in tus:
                    fatbin_unpacked_cos += 1
                    suffix = f"_tu{tu_idx}" if len(tus) > 1 else ""
                    co_fn = f"{stem_base}{suffix}_{arch}_fb.co"
                    _emit_packed_co(raw_co, co_fn, src_tag, rel_origin, tu_idx=tu_idx)

    host_launch_specs = extract_host_launch_specs(
        [rootfs],
        target_arch=arch,
        target_ep_size=int((model_spec or {}).get("ep_size") or 8),
        target_hidden_dim=int((model_spec or {}).get("hidden_dim") or 7168),
    )
    mori_spec = (host_launch_specs.get("io") or {}).get("mori_ep") or {}
    ar_spec = (host_launch_specs.get("io") or {}).get("custom_all_reduce") or {}
    flydsl_spec = (host_launch_specs.get("io") or {}).get("flydsl_megamoe") or {}

    has_ar = bool(ar_spec.get("present")) or any(
        e["role"] in ("allreduce_rmsnorm", "allreduce_rmsnorm_qnt", "comm_allreduce") or "allreduce" in e["filename"].lower()
        for e in entries
    )
    has_mori = bool(mori_spec.get("present")) or any(
        e["role"] == "mori_comm" or "mori" in e["filename"].lower()
        for e in entries
    )
    has_megamoe = bool(flydsl_spec.get("present"))
    shmem_gb = float(mori_spec.get("shmem_heap_gb") or 0.0)
    comm_components = [
        {
            "component": "AITER Custom All-Reduce",
            "role": "1-stage / 2-stage peer load/store & fused All-Reduce + RMSNorm",
            "form": "source+binary" if (ar_spec.get("present") and has_ar) else ("binary" if has_ar else "absent"),
            "version_or_commit": "rootfs-scan",
            "involves_comm": True,
            "transports": ["LSA (peer load/store)"] if has_ar else [],
            "extract_method": "Source+ISA-fatbin" if (ar_spec.get("present") and has_ar) else ("ISA-fatbin" if has_ar else "ISA-fallback"),
            "confidence": "high" if has_ar else "none",
            "api_hits": [],
        },
        {
            "component": "MORI-EP / MoE All-to-All",
            "role": "EP dispatch/combine & symmetric-heap collective kernels",
            "form": "source+binary" if (mori_spec.get("present") and has_mori) else ("binary" if has_mori else "absent"),
            "version_or_commit": "rootfs-scan",
            "involves_comm": True,
            "transports": ["LSA / SDMA / RDMA"] if has_mori else [],
            "extract_method": "Source+ISA-fatbin" if (mori_spec.get("present") and has_mori) else ("ISA-fatbin" if has_mori else "ISA-fallback"),
            "confidence": "high" if has_mori else "none",
            "api_hits": [],
        },
    ]
    comm_inventory = {
        "schema": "hsim.comm_inventory.v1",
        "components": comm_components,
        "init_params": {
            "mori_shmem_static_heap_gb": shmem_gb if shmem_gb > 0 else 4.0,
            "mori_shmem_heap_source": "image_host_code" if shmem_gb > 0 else "default_fallback",
            "recommended_transport": "LSA+SDMA" if has_mori else "LSA",
            "megamoe_detected": has_megamoe,
        },
    }
    server_args_defaults: Dict[str, Any] = {}
    ingest_diagnostics = {
        "packing_skips": skip_stats,
        "fatbin_truncation": {
            "max_cos_per_lib": max_cos,
            "files_truncated": len(fatbin_truncation_events),
            "tus_dropped": skip_stats["fatbin_tu_cap"],
            "details": fatbin_truncation_events[:32],
        },
        "triton_aot_proxy_roles": [],
    }
    memory_topology = extract_memory_topology(
        [rootfs],
        model_spec=model_spec,
        host_launch_specs=host_launch_specs,
        comm_inventory=comm_inventory,
        env_dict={},
    )
    comm_micro_mechanisms = extract_comm_micro_mechanisms(
        [rootfs],
        host_launch_specs=host_launch_specs,
        comm_inventory=comm_inventory,
        env_dict={},
    )
    extraction_disclosures = build_extraction_disclosures(source="image_ingest_rootfs")
    # Locate SGLang/vLLM source dirs before running stream/graph extraction
    sgl_dir_rf = ""
    vllm_dir_rf = ""
    for dp, dns, fns in os.walk(rootfs):
        base_dp = os.path.basename(dp)
        if not sgl_dir_rf and base_dp == "sglang" and os.path.isdir(os.path.join(dp, "srt")):
            sgl_dir_rf = dp
        elif not sgl_dir_rf and base_dp == "srt" and os.path.isdir(os.path.join(dp, "models")):
            sgl_dir_rf = os.path.dirname(dp)
        if not vllm_dir_rf and base_dp == "vllm" and "engine" in dns:
            vllm_dir_rf = dp
        if sgl_dir_rf and vllm_dir_rf:
            break
    _rf_src_roots = [sgl_dir_rf] if sgl_dir_rf else [rootfs]
    stream_event_graph = extract_stream_event_graph(_rf_src_roots, comm_inventory=comm_inventory)
    kernel_geometry_v2 = extract_kernel_geometry_v2(
        entries,
        arch=arch,
        host_launch_specs=host_launch_specs,
        search_roots=[rootfs],
    )
    memory_patterns = extract_memory_patterns(entries, search_roots=[rootfs])
    graph_capture_and_jit = extract_graph_capture_and_jit(_rf_src_roots)
    cat = {
        "schema": CATALOG_SCHEMA,
        "compat_schemas": list(CATALOG_COMPAT_SCHEMAS),
        "extractor_version": SCRIPT_VERSION,
        "pack_kind": "image_ingest",
        "catalog_id": catalog_id,
        "image_ref": f"rootfs://{os.path.basename(rootfs)}",
        "image_digest": "",
        "gfx_arch": arch,
        "pack_mode": pack_mode,
        "framework": "sglang",
        **({"model_spec": model_spec} if model_spec else {}),
        "versions": {},
        "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "memory_topology": memory_topology,
        "comm_micro_mechanisms": comm_micro_mechanisms,
        "stream_event_graph": stream_event_graph,
        "kernel_geometry_v2": kernel_geometry_v2,
        "memory_patterns": memory_patterns,
        "graph_capture_and_jit": graph_capture_and_jit,
        "comm_inventory": comm_inventory,
        "host_launch_specs": host_launch_specs,
        "parallel_binding": derive_parallel_binding(
            comm_inventory, host_launch_specs, entries, server_args_defaults, arch,
            model_spec, [], ingest_diagnostics=ingest_diagnostics,
        ),
        "ingest_diagnostics": ingest_diagnostics,
        "extraction_disclosures": extraction_disclosures,
        "stats": {
            "total_indexed_kernels": len(entries),
            "packed_co_binaries": packed_files,
            "packed_co_mb": round(packed_bytes / (1024.0 * 1024.0), 2),
            "fatbin_unpacked_cos": fatbin_unpacked_cos,
            "registry_ops_count": 0,
            "dwarf_enabled_co": sum(1 for e in entries if e.get("has_dwarf")),
            "gemm_tuned_rules": len(host_launch_specs["compute"]["aiter_gemm"]["rules"]),
            "fmoe_tuned_rules": len(host_launch_specs["compute"]["aiter_fmoe"]["rules"]),
            "kernel_geometry_v2_count": int(kernel_geometry_v2.get("count") or 0),
            "memory_patterns_count": int(memory_patterns.get("count") or 0),
            "capture_buckets_count": len(graph_capture_and_jit.get("capture_buckets") or []),
            "stream_event_nodes_count": len(stream_event_graph.get("nodes") or []),
        },
    }
    # Embedded L3/L4 dry-run pack from local rootfs (detect sglang/srt or vllm)
    fw_rf = "sglang" if sgl_dir_rf else ("vllm" if vllm_dir_rf else "sglang")
    cat["framework"] = fw_rf
    dr_files, dr_summary = extract_embedded_dryrun_pack(
        framework=fw_rf,
        sgl_dir=sgl_dir_rf,
        vllm_dir=vllm_dir_rf,
        versions={},
        server_args_defaults={},
        model_spec=model_spec,
        target_arch=arch,
        image_ref=f"rootfs://{os.path.basename(rootfs)}",
        image_digest="",
        launch_cmd=launch_cmd,
        env_dict={},
    )
    dr_out = os.path.join(out_dir, "dryrun")
    os.makedirs(dr_out, exist_ok=True)
    for fn, obj in dr_files.items():
        with open(os.path.join(dr_out, fn), "w", encoding="utf-8") as _df:
            json.dump(obj, _df, indent=2, ensure_ascii=False)
    if fw_rf == "sglang" and sgl_dir_rf:
        _srt_rf = os.path.join(sgl_dir_rf, "srt") if os.path.isdir(os.path.join(sgl_dir_rf, "srt")) else sgl_dir_rf
        if os.path.isfile(os.path.join(_srt_rf, "models", "deepseek_v2.py")):
            _srt_arc = os.path.join(dr_out, "sglang_srt_src.tar.gz")
            _sfiles_rf = 0
            try:
                with tarfile.open(_srt_arc, "w:gz", compresslevel=6) as _star:
                    for _sub in ("models", "layers", "speculative", "model_executor", "arg_groups", "batch_overlap", "distributed"):
                        _sp = os.path.join(_srt_rf, _sub)
                        if not os.path.isdir(_sp):
                            continue
                        for _dp, _dns, _fns in os.walk(_sp):
                            _dns[:] = [d for d in _dns if d != "__pycache__"]
                            for _fn in _fns:
                                if not _fn.endswith(".py"):
                                    continue
                                _fp = os.path.join(_dp, _fn)
                                _rel = os.path.relpath(_fp, _srt_rf).replace(os.sep, "/")
                                _star.add(_fp, arcname=f"sglang_srt/{_rel}", recursive=False)
                                _sfiles_rf += 1
                if _sfiles_rf > 0:
                    dr_summary["sglang_srt_src"] = "dryrun/sglang_srt_src.tar.gz"
            except Exception:
                pass
    cat["dryrun_pack"] = dr_summary
    with open(os.path.join(out_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(cat, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": STORE_SCHEMA, "catalog_id": catalog_id, "entries": entries}, f, indent=2)


def cmd_model_bind(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.missing_json):
        print(f"Error: missing JSON file not found: {args.missing_json}", file=sys.stderr)
        return 2

    try:
        model_spec = resolve_ingest_target_spec(
            model_arg=getattr(args, "model", ""),
            parallel=getattr(args, "parallel", ""),
            tp_size=getattr(args, "tp_size", None),
            dp_size=getattr(args, "dp_size", None),
            ep_size=getattr(args, "ep_size", None),
            pp_size=getattr(args, "pp_size", None),
            launch_cmd=getattr(args, "launch_cmd", ""),
            from_bundle=getattr(args, "from_bundle", ""),
            arch_arg=getattr(args, "arch", ""),
            from_l4=getattr(args, "from_l4", ""),
            use_l4_env=not bool(getattr(args, "no_l4_env", False)),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    arch = str(model_spec.pop("resolved_arch", "") or "gfx942").lower().strip()
    print(f"  input_precedence={json.dumps(model_spec['input_precedence'], ensure_ascii=False)}", flush=True)
    out_path = args.out or f"model_bind_{_slugify(model_spec['model_id'])}_{arch}.tar.gz"
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs) or "."
    out_basename = os.path.basename(out_abs)
    os.makedirs(out_dir, exist_ok=True)
    host_uid, host_gid = _host_uid_gid()

    print(f"[Tier-2 model-bind v{SCRIPT_VERSION}] Backfilling missing kernels from: {args.image}", flush=True)
    runner_name = f".hsim_bind_runner_{os.getpid()}.py"
    runner_host_path = os.path.join(out_dir, runner_name)
    with open(runner_host_path, "w", encoding="utf-8") as rf:
        rf.write(_CONTAINER_BIND_PY.replace("__HSIM_FATBIN_HELPER__", _FATBIN_HELPER_PY))
    try:
        os.chmod(runner_host_path, 0o644)
    except OSError:
        pass
    cmd = [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "python3",
        "-v",
        f"{out_dir}:/hsim_out",
        "-v",
        f"{os.path.abspath(args.missing_json)}:/hsim_in/missing.json:ro",
        args.image,
        f"/hsim_out/{runner_name}",
        "/hsim_out",
        out_basename,
        arch,
        "/hsim_in/missing.json",
        args.image,
        model_spec["model_id"],
        str(args.max_co_mb),
        str(host_uid),
        str(host_gid),
        json.dumps(model_spec),
    ]
    try:
        rc, stdout_summary = _run_docker_streaming(cmd)
    finally:
        try:
            if os.path.exists(runner_host_path):
                os.remove(runner_host_path)
        except OSError:
            pass
    if rc != 0:
        print(f"[ERROR] Docker model-bind exited with code {rc}", file=sys.stderr)
        return rc
    if stdout_summary:
        print(f"  Backfill summary: {stdout_summary}", flush=True)

    sz = os.path.getsize(out_abs)
    print(f"\n[OK] Wrote Tier-2 backfill pack: {out_path} ({sz / (1024 * 1024):.2f} MB)")
    print("Next step: Open HeteroSim-GPU Web UI -> Profiles & Kernels -> Merge into your Image Catalog.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hsim_image_ingest.py",
        description=f"HeteroSim-GPU Standalone Offline Image Extractor v{SCRIPT_VERSION} (Zero Host Dependencies)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("image-ingest", help="Pass-1: Extract image catalog & KernelStore from a local ROCm Docker image (CPU-only)")
    p1.add_argument("--image", default="", help="Docker image reference, e.g. lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915")
    p1.add_argument("--rootfs", default="", help="Optional unpacked rootfs directory instead of Docker")
    p1.add_argument("--arch", default="", help="Target GPU arch (e.g. gfx942, gfx950, sm_90, sm_100; auto-detected if omitted)")
    p1.add_argument("--framework", choices=["auto", "sglang", "vllm"], default="auto", help="Framework adapter for offline rootfs extraction (default: auto)")
    p1.add_argument("--gpu-backend", choices=["auto", "amdgcn", "cuda"], default="auto", help="GPU backend adapter for offline rootfs extraction (default: auto)")
    p1.add_argument("--model", default="", help="Model preset (e.g. deepseek-r1-671b, qwen3-235b-a22b) or HuggingFace config.json path (no weights needed; defaults to bundle or deepseek-r1-671b)")
    p1.add_argument("--parallel", default="", help="Parallel topology: tp8, ep8, tp8_ep8, dp2_tp4_ep8, tp8_pp2, auto")
    p1.add_argument("--tp-size", type=int, default=None, help="Override Tensor Parallel size")
    p1.add_argument("--dp-size", type=int, default=None, help="Override Data Parallel size")
    p1.add_argument("--ep-size", type=int, default=None, help="Override Expert Parallel size")
    p1.add_argument("--pp-size", type=int, default=None, help="Override Pipeline Parallel size")
    p1.add_argument("--launch-cmd", default="", help="Server launch command (SGLang/vLLM) to auto-parse TP/DP/EP/PP flags")
    p1.add_argument("--from-bundle", default="", help="Upstream 01_framework_bundle.json, standardized profile.json, or dryrun_pack dir to auto-import model, parallel topology, gfx_arch, and required co_roles")
    p1.add_argument("--from-l4", default="", help="L4 workload input (dryrun_pack.json / PipelineConfig / WorkloadSpec / l4_workload.json / dir). Used as default parameters unless overridden by manual CLI flags")
    p1.add_argument("--no-l4-env", action="store_true", help="Ignore HSIM_* environment L4 workload defaults")
    p1.add_argument("--no-triton-aot", action="store_true", help="Disable Pass-1 CPU-only Triton AOT compilation for missing glue_* kernels")
    p1.add_argument("--no-unified-mem-probe", action="store_true", help="Disable Pass-2 0-GPU unified call-stack Compute+Comm mem_class & stream extraction")
    p1.add_argument("--pack-mode", choices=["index", "curated", "full"], default="curated", help="index (~200KB JSON) | curated (diverse .co) | full (all .co up to budget)")
    p1.add_argument("--max-co-files", type=int, default=800, help="Maximum .co binaries to bundle in curated/full mode (0 = unlimited; default: 800)")
    p1.add_argument("--max-co-mb", type=int, default=512, help="Maximum total MB of .co binaries to bundle (0 = unlimited; default: 512)")
    p1.add_argument("--max-cos", type=int, default=256, help="Maximum fatbin .co translation units extracted per .so/.a library (0 = unlimited; default: 256)")
    p1.add_argument("--catalog-id", default="", help="Optional custom catalog ID slug")
    p1.add_argument("--out", default="", help="Output path (.tar.gz or .json)")
    p1.set_defaults(func=cmd_image_ingest)

    p2 = sub.add_parser("model-bind", help="Optional Tier-2: Incremental backfill for missing_kernels.json via Docker + Triton AOT")
    p2.add_argument("--image", required=True, help="Docker image reference")
    p2.add_argument("--missing-json", required=True, help="Path to missing_kernels.json exported from CLI audit or UI")
    p2.add_argument("--model", default="", help="Model preset or HuggingFace config.json path (no weights needed; defaults to L4 workload > bundle > deepseek-r1-671b)")
    p2.add_argument("--parallel", default="", help="Parallel topology: tp8, ep8, tp8_ep8, dp2_tp4_ep8, tp8_pp2, auto")
    p2.add_argument("--tp-size", type=int, default=None, help="Override Tensor Parallel size")
    p2.add_argument("--dp-size", type=int, default=None, help="Override Data Parallel size")
    p2.add_argument("--ep-size", type=int, default=None, help="Override Expert Parallel size")
    p2.add_argument("--pp-size", type=int, default=None, help="Override Pipeline Parallel size")
    p2.add_argument("--launch-cmd", default="", help="Server launch command (SGLang/vLLM) to auto-parse TP/DP/EP/PP flags")
    p2.add_argument("--from-bundle", default="", help="Upstream 01_framework_bundle.json, standardized profile.json, or dryrun_pack dir")
    p2.add_argument("--from-l4", default="", help="L4 workload input (dryrun_pack.json / PipelineConfig / WorkloadSpec / l4_workload.json / dir)")
    p2.add_argument("--no-l4-env", action="store_true", help="Ignore HSIM_* environment L4 workload defaults")
    p2.add_argument("--arch", default="", help="Target AMDGPU gfx arch (auto-detected from --from-bundle if omitted, else gfx942)")
    p2.add_argument("--max-co-mb", type=int, default=512, help="Maximum total MB of backfilled .co binaries (default: 512)")
    p2.add_argument("--out", default="", help="Output .tar.gz path")
    p2.set_defaults(func=cmd_model_bind)

    return ap


def cmd_upgrade_catalog(
    catalog_dir: str,
    sglang_src: str = "",
    out_dir: str = "",
    in_place: bool = False,
) -> int:
    """Upgrade an existing v1/v2 catalog directory to populate ALL 6 image_catalog v2 domains."""
    src_abs = os.path.abspath(catalog_dir)
    cat_path = os.path.join(src_abs, "image_catalog.json")
    ks_path = os.path.join(src_abs, "kernel_store.json")
    if not os.path.isdir(src_abs) or not os.path.isfile(cat_path) or not os.path.isfile(ks_path):
        print(f"Error: catalog directory must contain image_catalog.json and kernel_store.json: {catalog_dir}", file=sys.stderr)
        return 2

    if not in_place and not out_dir:
        print("Error: specify either --out-dir <dir> or --in-place when using --upgrade-catalog.", file=sys.stderr)
        return 2

    dst_abs = src_abs if in_place else os.path.abspath(out_dir)
    if not in_place and os.path.realpath(dst_abs) == os.path.realpath(src_abs):
        print("Error: --out-dir matches source catalog dir; pass --in-place to mutate in place.", file=sys.stderr)
        return 2

    t0 = time.time()
    with open(cat_path, "r", encoding="utf-8") as f:
        cat = json.load(f)
    with open(ks_path, "r", encoding="utf-8") as f:
        ks = json.load(f)

    entries = list(ks.get("entries") or [])
    arch = str(cat.get("gfx_arch") or "gfx942").lower().strip()
    host_launch_specs = cat.get("host_launch_specs") if isinstance(cat.get("host_launch_specs"), dict) else {}
    comm_inventory = cat.get("comm_inventory") if isinstance(cat.get("comm_inventory"), dict) else {}
    model_spec = cat.get("model_spec") if isinstance(cat.get("model_spec"), dict) else None

    # Auto-discover dryrun/sglang_srt_src.tar.gz inside source catalog if --sglang-src omitted
    resolved_src = str(sglang_src or "").strip()
    if not resolved_src:
        cand_tar = os.path.join(src_abs, "dryrun", "sglang_srt_src.tar.gz")
        if os.path.isfile(cand_tar):
            resolved_src = cand_tar
    src_roots_dir: List[str] = [resolved_src] if (resolved_src and os.path.isdir(resolved_src)) else []

    # Prepare destination directory (copy co/, dryrun/, registry when writing to --out-dir)
    if not in_place:
        os.makedirs(dst_abs, exist_ok=True)
        for sub in ("co", "dryrun"):
            s_sub = os.path.join(src_abs, sub)
            d_sub = os.path.join(dst_abs, sub)
            if os.path.isdir(s_sub):
                if os.path.exists(d_sub):
                    shutil.rmtree(d_sub)
                shutil.copytree(s_sub, d_sub)
        reg_src = os.path.join(src_abs, "sglang_kernels_registry.json")
        if os.path.isfile(reg_src):
            shutil.copy2(reg_src, os.path.join(dst_abs, "sglang_kernels_registry.json"))

    # Rescan packed .co binaries (read-only) to backfill agpr_count & private_bytes
    co_cache: Dict[str, Dict[str, Any]] = {}
    agpr_nonzero = 0
    priv_nonzero = 0
    rescanned_cos = 0
    for e in entries:
        if not isinstance(e, dict):
            continue
        rel_p = str(e.get("rel_path") or "").replace("\\", "/").lstrip("/")
        if e.get("has_binary") and rel_p:
            if rel_p not in co_cache:
                co_fp = os.path.join(src_abs, *rel_p.split("/"))
                if os.path.isfile(co_fp) and os.path.getsize(co_fp) <= 64 * 1024 * 1024:
                    try:
                        with open(co_fp, "rb") as _cf:
                            co_cache[rel_p] = inspect_amdgpu_co_bytes(_cf.read())
                        rescanned_cos += 1
                    except OSError:
                        co_cache[rel_p] = {}
                else:
                    co_cache[rel_p] = {}
            info = co_cache[rel_p]
            if info.get("is_amdgpu"):
                for k_field in ("agpr_count", "private_bytes"):
                    if info.get(k_field) is not None:
                        e[k_field] = int(info.get(k_field, 0) or 0)
                for k_field in ("vgpr_count", "sgpr_count", "lds_bytes", "max_flat_workgroup_size", "kernarg_segment_size", "waves_per_block"):
                    if not e.get(k_field) and info.get(k_field):
                        e[k_field] = int(info[k_field])
        if int(e.get("agpr_count") or 0) > 0:
            agpr_nonzero += 1
        if int(e.get("private_bytes") or 0) > 0:
            priv_nonzero += 1

    # Extract all 6 v2 domains + extraction_disclosures
    env_snap_in = {}
    memory_topology = extract_memory_topology(
        src_roots_dir,
        model_spec=model_spec,
        host_launch_specs=host_launch_specs,
        comm_inventory=comm_inventory,
        env_dict=env_snap_in,
    )
    comm_micro_mechanisms = extract_comm_micro_mechanisms(
        src_roots_dir,
        host_launch_specs=host_launch_specs,
        comm_inventory=comm_inventory,
        env_dict=env_snap_in,
    )
    stream_event_graph = extract_stream_event_graph(resolved_src, comm_inventory=comm_inventory)
    kernel_geometry_v2 = extract_kernel_geometry_v2(
        entries,
        arch=arch,
        host_launch_specs=host_launch_specs,
        search_roots=src_roots_dir,
    )
    memory_patterns = extract_memory_patterns(entries, search_roots=src_roots_dir)
    graph_capture_and_jit = extract_graph_capture_and_jit(resolved_src)
    extraction_disclosures = build_extraction_disclosures(source="upgrade_catalog")

    cat["schema"] = CATALOG_SCHEMA
    cat["compat_schemas"] = ["hsim.image_catalog.v1"]
    cat["extractor_version"] = SCRIPT_VERSION
    cat["upgraded_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cat["memory_topology"] = memory_topology
    cat["comm_micro_mechanisms"] = comm_micro_mechanisms
    cat["stream_event_graph"] = stream_event_graph
    cat["kernel_geometry_v2"] = kernel_geometry_v2
    cat["memory_patterns"] = memory_patterns
    cat["graph_capture_and_jit"] = graph_capture_and_jit
    cat["extraction_disclosures"] = extraction_disclosures

    stats = dict(cat.get("stats") or {})
    stats.update({
        "total_indexed_kernels": len(entries),
        "kernel_geometry_v2_count": int(kernel_geometry_v2.get("count") or 0),
        "memory_patterns_count": int(memory_patterns.get("count") or 0),
        "capture_buckets_count": len(graph_capture_and_jit.get("capture_buckets") or []),
        "jit_inventory_count": len(graph_capture_and_jit.get("jit_inventory") or []),
        "stream_event_nodes_count": len(stream_event_graph.get("nodes") or []),
        "stream_event_dag_acyclic": bool(stream_event_graph.get("dag_acyclic")),
        "memory_topology_regions": len(memory_topology.get("regions") or []),
        "extraction_disclosures_count": int(extraction_disclosures.get("count") or 0),
        "rescanned_co_binaries": rescanned_cos,
        "agpr_nonzero_entries": agpr_nonzero,
        "private_bytes_nonzero_entries": priv_nonzero,
        "v2_domains_populated": 6,
    })
    cat["stats"] = stats

    ks["entries"] = entries
    with open(os.path.join(dst_abs, "kernel_store.json"), "w", encoding="utf-8") as f:
        json.dump(ks, f, indent=2, ensure_ascii=False)
    with open(os.path.join(dst_abs, "image_catalog.json"), "w", encoding="utf-8") as f:
        json.dump(cat, f, indent=2, ensure_ascii=False)

    cat_json_mb = os.path.getsize(os.path.join(dst_abs, "image_catalog.json")) / (1024.0 * 1024.0)
    elapsed_s = round(time.time() - t0, 2)
    summary = {
        "schema": cat["schema"],
        "catalog_id": cat.get("catalog_id", ""),
        "out_dir_basename": os.path.basename(dst_abs),
        "elapsed_s": elapsed_s,
        "image_catalog_mb": round(cat_json_mb, 2),
        "memory_topology_regions": len(memory_topology.get("regions") or []),
        "comm_sdma_engines": int((comm_micro_mechanisms.get("sdma") or {}).get("engines_per_gpu") or 0),
        "comm_ar_2stage_bytes": int((comm_micro_mechanisms.get("custom_all_reduce") or {}).get("one_to_two_stage_threshold_bytes") or 0),
        "stream_event_streams": len(stream_event_graph.get("streams") or []),
        "stream_event_nodes": len(stream_event_graph.get("nodes") or []),
        "stream_event_concurrent_pairs": len(stream_event_graph.get("concurrent_pairs") or []),
        "stream_event_dag_acyclic": bool(stream_event_graph.get("dag_acyclic")),
        "stream_event_overlap": stream_event_graph.get("overlap_summary") or {},
        "kernel_geometry_v2_count": int(kernel_geometry_v2.get("count") or 0),
        "kernel_geometry_v2_tuning_added": int(kernel_geometry_v2.get("tuning_rules_added") or 0),
        "memory_patterns_count": int(memory_patterns.get("count") or 0),
        "capture_mode": graph_capture_and_jit.get("capture_mode"),
        "capture_buckets_count": len(graph_capture_and_jit.get("capture_buckets") or []),
        "fusion_passes": graph_capture_and_jit.get("fusion_passes") or {},
        "jit_inventory_count": len(graph_capture_and_jit.get("jit_inventory") or []),
        "extraction_disclosures_count": int(extraction_disclosures.get("count") or 0),
        "rescanned_co_binaries": rescanned_cos,
        "agpr_nonzero_entries": agpr_nonzero,
        "private_bytes_nonzero_entries": priv_nonzero,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if any(a == "--upgrade-catalog" or a.startswith("--upgrade-catalog=") for a in raw_argv):
        up = argparse.ArgumentParser(
            prog="hsim_image_ingest.py --upgrade-catalog",
            description="Upgrade an existing v1/v2 image catalog directory to populate all 6 image_catalog v2 domains.",
        )
        up.add_argument("--upgrade-catalog", required=True, help="Existing catalog directory (image_catalog.json + kernel_store.json + co/ + dryrun/)")
        up.add_argument("--sglang-src", default="", help="Optional SGLang source dir or tarball (.tar.gz); auto-discovers dryrun/sglang_srt_src.tar.gz if omitted")
        up.add_argument("--out-dir", default="", help="Destination directory for upgraded catalog (required unless --in-place)")
        up.add_argument("--in-place", action="store_true", help="Mutate the source catalog directory in place")
        uargs = up.parse_args(raw_argv)
        return cmd_upgrade_catalog(
            catalog_dir=uargs.upgrade_catalog,
            sglang_src=uargs.sglang_src,
            out_dir=uargs.out_dir,
            in_place=bool(uargs.in_place),
        )
    ap = build_parser()
    args = ap.parse_args(raw_argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
