#!/usr/bin/env python3
"""
framework_dryrun_tracer.py — Real Inference Framework Dry-Run Computation Graph & Operator Tracer
for HeteroSim-GPU (Zero AMD GPU Required).

Honesty contract (see HeteroSim_CodeReview H-02):
  Both `--mode sglang-dryrun`/`vllm-dryrun` and `--mode rocprofv3` keep the **rule-synthesized
  spec DAG** (`build_graph_from_model_spec`) as the graph structure. The PyTorch meta pass only
  dispatches a synthetic operator probe (not the framework's real `forward()`), and the rocprof
  CSV only contributes per-op call/duration metadata. Outputs are labelled
  `graph_structure="rule_spec_dag"` and `trace_metadata_only=True`; they must not be presented as
  a captured real operator/fusion sequence.
  1. `--mode sglang-dryrun` / `--mode vllm-dryrun`:
       Runs inside the SGLang/vLLM Docker image on CPU using PyTorch `torch.device("meta")` +
       `TorchDispatchMode` AND live/AST framework feature extraction (`framework_image_extractor.py`).
  2. `--mode rocprofv3`:
       Parses an AMD `rocprofv3` `*_kernel_trace.csv` kernel summary and annotates matching DAG ops.
  3. `--mode hf-config`:
       Synthesizes the exact same `execution_graph.json` op-DAG schema from any HuggingFace
       `config.json`, optionally enriched with `--from-docker`, `--from-rootfs`, `--launch-cmd`,
       or `--framework-profile`.

The resulting `execution_graph.json` is consumed directly by `tools/serving_des.py --graph-json`.
"""
import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    from .adapter import load_framework_profile, load_model_spec, resolve_parallel_topology
    from .image_extractor import extract_framework_profile
except ImportError:
    from adapter import load_framework_profile, load_model_spec, resolve_parallel_topology
    from image_extractor import extract_framework_profile


# ---------------------------------------------------------------------------
# 1. Unified Operator Graph Schema Helpers
# ---------------------------------------------------------------------------
def _make_op(name, op_type, parallel_scope, co_role="", **params):
    return {
        "name": name,
        "op_type": op_type,               # gemm | bmm | mla_absorb | mla_attn | gqa_attn | fmoe | topk | glue | comm_ep_dispatch | comm_ep_combine | comm_tp_allreduce
        "parallel_scope": parallel_scope, # dp_rank | tp_rank | ep_cluster
        "co_role": co_role,
        "params": params,
    }


def _bind_manifest(ops, manifest_path, gfx_arch, fmoe_block_m_override=None):
    """Bind each op in the graph to its exact verified `.co` filename from kernel_manifest.json."""
    if not manifest_path or not os.path.exists(manifest_path):
        return ops
    with open(manifest_path, "r") as f:
        mdata = json.load(f)
    best = mdata.get("best_by_arch", {}).get(gfx_arch, {})
    for op in ops:
        role = op.get("co_role", "")
        if role and role in best:
            op["bound_co"] = best[role]["path"]
            if best[role].get("tile_bm"):
                op["tile"] = [best[role]["tile_bm"], best[role]["tile_bn"], best[role]["tile_bk"]]
        prole = op.get("prefill_co_role", "")
        if prole and prole in best:
            op["bound_prefill_co"] = best[prole]["path"]
        if op.get("op_type") == "fmoe" and fmoe_block_m_override:
            op.setdefault("params", {})["aiter_fmoe_block_m"] = int(fmoe_block_m_override)
    return ops


def _resolve_profile(framework, framework_profile="", from_docker="", from_rootfs="", launch_cmd=""):
    if from_docker or from_rootfs or launch_cmd:
        return extract_framework_profile(
            from_docker=from_docker,
            from_rootfs=from_rootfs,
            framework_hint=framework,
            launch_cmd=launch_cmd,
        )
    if framework_profile:
        return load_framework_profile(framework_profile)
    return load_framework_profile(framework)


# ---------------------------------------------------------------------------
# 2. Mode A: Live PyTorch Meta-Device + TorchDispatchMode Framework Dry-Run
# ---------------------------------------------------------------------------
def trace_via_pytorch_meta_dryrun(framework, model_path_or_config, parallel="ep8",
                                  tp_size=8, dp_size=8, ep_size=8,
                                  gfx_arch="gfx942", manifest_path="",
                                  profile=None, launch_cmd=""):
    """
    Execute a real PyTorch `meta`-device dry-run inside a SGLang or vLLM environment
    using `TorchDispatchMode` to capture dispatched operators & shapes, AND introspect
    the live framework package's source tree for KV/spec/batching/LB/AITER features.
    """
    try:
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
    except ImportError:
        raise RuntimeError(
            "PyTorch is not installed in this Python environment. Run this command inside your "
            "SGLang/vLLM Docker container on CPU (zero GPU needed), e.g.:\n"
            "  docker run --rm -v $PWD:/work lmsysorg/sglang:v0.5.19-rocm700-mi30x \\\n"
            "    python3 /work/tools/framework_dryrun_tracer.py --mode sglang-dryrun "
            "--model /path/to/config.json --out /work/tools/execution_graph.json"
        )

    traced_ops = []

    class HeteroSimDispatchTracer(TorchDispatchMode):
        """Intercepts every ATen / AITER / sgl_kernel / vLLM / MoRI op on meta tensors."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = str(func)
            shapes = []
            dtypes = []
            for a in args:
                if isinstance(a, torch.Tensor):
                    shapes.append(list(a.shape))
                    dtypes.append(str(a.dtype).replace("torch.", ""))
            traced_ops.append({
                "aten_op": op_name,
                "input_shapes": shapes,
                "dtypes": dtypes,
            })
            return func(*args, **kwargs)

    fw_version = "unknown"
    fw_live = False
    pkg_root = ""
    if framework == "sglang":
        try:
            import sglang
            fw_version = getattr(sglang, "__version__", "unknown")
            pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(sglang.__file__)))
            fw_live = True
        except ImportError:
            pass
    elif framework == "vllm":
        try:
            import vllm
            fw_version = getattr(vllm, "__version__", "unknown")
            pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(vllm.__file__)))
            fw_live = True
        except ImportError:
            pass

    # If live package is present and caller didn't pass a pre-extracted profile, extract from live site-packages
    if profile is None and pkg_root and os.path.isdir(pkg_root):
        profile = extract_framework_profile(from_rootfs=pkg_root, framework_hint=framework, launch_cmd=launch_cmd)
    elif profile is None:
        profile = load_framework_profile(framework)

    model = load_model_spec(model_path_or_config)
    H = model["H"]
    topo = resolve_parallel_topology(parallel=parallel, num_gpus=max(tp_size, dp_size, ep_size), profile=profile, model=model)
    attn_tp = topo["attn_tp_size"]
    eff_tp = topo["attn_tp_size"]
    eff_ep = topo["ep_size"]
    moe_tp = topo["moe_tp_size"]
    heads_local = max(1, model["n_heads"] // attn_tp)
    probe_M = 16
    fused_qkv_a = bool(profile.get("fused_qkv_a_proj", False))
    
    # Execute actual PyTorch meta-tensor forward pass (Attention + FFN/MoE + LM-Head) under TorchDispatchMode
    with torch.device("meta"), HeteroSimDispatchTracer():
        x = torch.empty((probe_M, H), dtype=torch.bfloat16)
        _ = torch.nn.functional.rms_norm(x, (H,)) if hasattr(torch.nn.functional, "rms_norm") else x * x
        dt = torch.float8_e4m3fn if (hasattr(torch, "float8_e4m3fn") and model.get("weight_bytes_per_param", 1.0) <= 1.0) else torch.bfloat16
        if model["attn_type"] == "mla":
            if fused_qkv_a:
                w_qkva = torch.empty((H, model["q_lora"] + model["kv_compressed"]), dtype=dt)
                _ = torch.mm(x.to(dt), w_qkva)
                q_lat = torch.empty((probe_M, model["q_lora"]), dtype=dt)
            else:
                w_qa = torch.empty((H, model["q_lora"]), dtype=dt)
                q_lat = torch.mm(x.to(dt), w_qa)
                w_kva = torch.empty((H, model["kv_compressed"]), dtype=dt)
                _ = torch.mm(x.to(dt), w_kva)
            w_qb = torch.empty((model["q_lora"], heads_local * (model["qk_nope"] + model["qk_rope"])), dtype=dt)
            _ = torch.mm(q_lat, w_qb)
            q_nope = torch.empty((heads_local, probe_M, model["qk_nope"]), dtype=dt)
            w_uk = torch.empty((heads_local, model["qk_nope"], model["kv_lora"]), dtype=dt)
            _ = torch.bmm(q_nope, w_uk)
            out_lat = torch.empty((heads_local, probe_M, model["kv_lora"]), dtype=dt)
            w_uv = torch.empty((heads_local, model["kv_lora"], model["v_dim"]), dtype=dt)
            _ = torch.bmm(out_lat, w_uv)
            w_o = torch.empty((heads_local * model["v_dim"], H), dtype=dt)
            _ = torch.mm(torch.empty((probe_M, heads_local * model["v_dim"]), dtype=dt), w_o)
        else:
            kv_h = max(1, model["n_kv_heads"] // attn_tp)
            w_qkv = torch.empty((H, (heads_local + 2 * kv_h) * model["head_dim"]), dtype=dt)
            _ = torch.mm(x.to(dt), w_qkv)
            w_o = torch.empty((heads_local * model["head_dim"], H), dtype=dt)
            _ = torch.mm(torch.empty((probe_M, heads_local * model["head_dim"]), dtype=dt), w_o)
    
        if model.get("n_routed", 0) > 0:
            _ = torch.mm(x.to(dt), torch.empty((H, model["n_routed"]), dtype=dt))
            moe_inter_l = max(1, model["moe_inter"] // moe_tp)
            _ = torch.mm(x.to(dt), torch.empty((H, 2 * moe_inter_l), dtype=dt))
            _ = torch.mm(torch.empty((probe_M, moe_inter_l), dtype=dt), torch.empty((moe_inter_l, H), dtype=dt))
            if model.get("n_shared", 0) > 0:
                sh_inter_l = max(1, (model["n_shared"] * model["moe_inter"]) // attn_tp)
                _ = torch.mm(x.to(dt), torch.empty((H, 2 * sh_inter_l), dtype=dt))
                _ = torch.mm(torch.empty((probe_M, sh_inter_l), dtype=dt), torch.empty((sh_inter_l, H), dtype=dt))
        else:
            dense_inter_l = max(1, model["dense_inter"] // attn_tp)
            _ = torch.mm(x.to(dt), torch.empty((H, 2 * dense_inter_l), dtype=dt))
            _ = torch.mm(torch.empty((probe_M, dense_inter_l), dtype=dt), torch.empty((dense_inter_l, H), dtype=dt))
    
        vocab_l = max(1, model["vocab"] // attn_tp)
        _ = torch.mm(x.to(dt), torch.empty((H, vocab_l), dtype=dt))

    graph = build_graph_from_model_spec(
        model, framework=framework, parallel=parallel,
        tp_size=eff_tp, dp_size=topo["dp_size"], ep_size=eff_ep,
        gfx_arch=gfx_arch, manifest_path=manifest_path,
        profile=profile,
    )
    graph["source"] = f"rule_dag_with_aten_probe:{framework}@{fw_version}" + ("(live_pkg)" if fw_live else "(meta_mirror)")
    graph["graph_structure"] = "rule_spec_dag"
    graph["trace_metadata_only"] = True
    graph["aten_probe_scope"] = "synthetic_meta_op_probe_not_framework_forward"
    graph["raw_traced_aten_ops"] = traced_ops
    # Bind traced ATen op counts onto matching DAG nodes
    mm_cnt = sum(1 for t in traced_ops if "mm" in t["aten_op"] and "bmm" not in t["aten_op"])
    bmm_cnt = sum(1 for t in traced_ops if "bmm" in t["aten_op"])
    for key in ("dense_layer_ops", "moe_layer_ops"):
        for op in graph.get(key, []):
            if op["op_type"] == "gemm":
                op.setdefault("params", {})["traced_mm_ops"] = mm_cnt
            elif op["op_type"] == "bmm":
                op.setdefault("params", {})["traced_bmm_ops"] = bmm_cnt
    return graph


# ---------------------------------------------------------------------------
# 3. Mode B: Direct Extraction from Real `rocprofv3` Kernel Trace CSV
# ---------------------------------------------------------------------------
def trace_from_rocprofv3_csv(csv_path, model_path_or_config, framework="sglang",
                             parallel="ep8", gfx_arch="gfx942", manifest_path="",
                             profile=None):
    """
    Parse a real AMD `rocprofv3` `*_kernel_trace.csv` captured while running SGLang/vLLM
    on MI300X/MI355X, count real dispatched kernel families, and bind them to execution_graph.json.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"rocprofv3 kernel trace not found: {csv_path}")

    kernel_counts = {}
    kernel_dur_us = {}
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kname = row.get("Kernel_Name") or row.get("Name") or row.get("kernel_name") or ""
            if not kname:
                continue
            short = kname.split("(")[0].strip()
            kernel_counts[short] = kernel_counts.get(short, 0) + 1
            s = row.get("Start_Timestamp") or row.get("BeginNs")
            e = row.get("End_Timestamp") or row.get("EndNs")
            if s and e:
                try:
                    dur = max(0.0, (int(e) - int(s)) / 1000.0)
                    kernel_dur_us[short] = kernel_dur_us.get(short, 0.0) + dur
                except ValueError:
                    pass

    model = load_model_spec(model_path_or_config)
    graph = build_graph_from_model_spec(
        model, framework=framework, parallel=parallel,
        gfx_arch=gfx_arch, manifest_path=manifest_path,
        profile=profile,
    )
    graph["source"] = f"rule_dag_with_rocprof_summary:{os.path.basename(csv_path)}"
    graph["graph_structure"] = "rule_spec_dag"
    graph["trace_metadata_only"] = True
    graph["rocprofv3_note"] = "kernel call/duration summary annotates rule DAG ops; graph topology is not rebuilt from trace"
    graph["rocprofv3_kernel_summary"] = [
        {"kernel": k, "calls": kernel_counts[k], "total_us": round(kernel_dur_us.get(k, 0.0), 2)}
        for k in sorted(kernel_counts, key=lambda x: -kernel_counts[x])[:30]
    ]
    # Bind observed rocprofv3 kernel call counts and durations onto matching DAG ops
    fam_kw = {
        "gemm": ("gemm", "cublas", "hipblas", "ck_tile"),
        "fmoe": ("fmoe", "moe_stage1", "fused_moe"),
        "fmoe_s2": ("stage2", "fmoe_2stages", "moe_stage2"),
        "mla_attn": ("mla", "fmha", "flash_attn"),
        "gqa_attn": ("pa_", "paged_attn", "fmha", "flash_attn"),
        "topk": ("topk",),
        "comm_ep_dispatch": ("mori", "deepep", "alltoall", "dispatch"),
        "comm_ep_combine": ("mori", "deepep", "alltoall", "combine"),
        "comm_tp_allreduce": ("allreduce", "quickreduce", "rccl"),
    }
    for key in ("dense_layer_ops", "moe_layer_ops"):
        for op in graph.get(key, []):
            kws = fam_kw.get(op["op_type"], ())
            if not kws:
                continue
            matched_calls = sum(cnt for k, cnt in kernel_counts.items() if any(w in k.lower() for w in kws))
            matched_us = sum(kernel_dur_us.get(k, 0.0) for k in kernel_counts if any(w in k.lower() for w in kws))
            if matched_calls > 0:
                n_layers = max(1, int(model.get("num_layers", 1)))
                op.setdefault("params", {})["rocprofv3_calls_per_layer"] = round(matched_calls / float(n_layers), 2)
                op["params"]["rocprofv3_total_calls"] = matched_calls
                op["params"]["rocprofv3_avg_us_per_call"] = round(matched_us / float(matched_calls), 3)
                op["params"]["rocprofv3_total_us"] = round(matched_us, 2)
    return graph


# ---------------------------------------------------------------------------
# 4. Mode C: Canonical Execution Graph IR Builder (consumed by serving_des.py)
# ---------------------------------------------------------------------------
def _default_tile_for_op(op: Dict[str, Any]) -> List[int]:
    """Resolve L3 kernel tile dimensions [BM, BN, BK] for launch geometry derivation."""
    if isinstance(op.get("tile"), (list, tuple)) and len(op["tile"]) >= 3:
        return [max(1, int(op["tile"][0])), max(1, int(op["tile"][1])), max(1, int(op["tile"][2]))]
    otype = str(op.get("op_type") or "")
    prec = str(op.get("precision") or "fp8").lower()
    if otype in ("fmoe", "fmoe_s2"):
        bm = int(op.get("block_m") or 64)
        return [max(16, bm), 128, 64 if prec in ("fp8", "fp4", "int8") else 32]
    if otype == "mla_absorb":
        return [64, 64, 64]
    if prec in ("fp4", "mxfp4"):
        return [128, 128, 128]
    if prec in ("fp8", "int8"):
        return [128, 128, 64]
    return [128, 128, 32]


def compute_l3_launch_geometry(
    op: Dict[str, Any],
    model: Optional[Dict[str, Any]] = None,
    prof: Optional[Dict[str, Any]] = None,
    gfx_arch: str = "gfx942",
    batch_tokens: int = 16,
    seq_len: int = 2048,
    cus: int = 304,
    host_specs: Optional[Dict[str, Any]] = None,
    catalog_dir: str = "",
) -> Dict[str, Any]:
    """Compute authoritative L3 launch geometry (grid, block, threads, waves) for an op.

    Consults extracted image host configs (`host_launch_specs` from active Image Catalog /
    `io_image_ground_truth.json`) for MORI-EP, Custom All-Reduce, AITER tuned GEMM/FMoE CSVs,
    MLA Attention, and Elementwise ops before falling back to analytical L3 derivations.
    """
    # Preserve already-captured dry-run trace launch geometry if present
    existing = op.get("launch_geometry")
    if isinstance(existing, dict) and existing.get("source") == "l3_dryrun_trace":
        return dict(existing)

    # Lazily load active image host launch specs (cached by catalog mtime)
    _ks = None
    _specs = host_specs
    try:
        from modules.kernel_isa.src import kernel_store as _ks  # type: ignore
        if _specs is None:
            _specs = _ks.load_host_launch_specs(catalog_dir=catalog_dir)
    except Exception:
        _ks = None
        _specs = None

    is_cuda = str(gfx_arch or "").lower().startswith(("sm_", "h100", "h200", "b200", "gb200"))
    wf_size = 32 if is_cuda else 64
    otype = str(op.get("op_type") or "")
    op_name = str(op.get("name") or "")
    params = op.get("params") if isinstance(op.get("params"), dict) else {}
    m_spec = model or {}
    H = max(1, int(params.get("H") or op.get("H") or m_spec.get("H", 7168)))
    M = max(1, int(batch_tokens))
    tile = _default_tile_for_op(op)
    bm, bn, bk = tile[0], tile[1], tile[2]

    gx, gy, gz = 1, 1, 1
    bx, by, bz = 256, 1, 1
    smem = 32768
    geom_source = "l3_framework_graph"
    host_detail = ""
    tuned_kernel = ""

    if otype == "gemm":
        N = max(1, int(params.get("N") or op.get("N") or H))
        K = max(1, int(params.get("K") or op.get("K") or H))
        gemm_rule = _ks.lookup_aiter_gemm_rule(M, N, K, host_specs=_specs) if (_ks and _specs) else None
        if gemm_rule:
            if gemm_rule.get("block_m", 0) > 0:
                bm = int(gemm_rule["block_m"])
                tile = [bm, bn, bk]
            if gemm_rule.get("kernel_name"):
                tuned_kernel = str(gemm_rule["kernel_name"])
        m_tiles = max(1, math.ceil(M / float(bm)))
        n_tiles = max(1, math.ceil(N / float(bn)))
        base_ctas = m_tiles * n_tiles
        base_k = max(1, math.ceil(K / float(bk)))
        if gemm_rule and int(gemm_rule.get("split_k") or 0) > 0:
            split_k = int(gemm_rule["split_k"])
            geom_source = str(gemm_rule["source"])
            host_detail = str(gemm_rule.get("detail") or "")
        else:
            split_k = 1
            if M <= 16 and base_ctas < cus and base_k >= 8:
                split_k = min(8, max(1, cus // max(1, base_ctas)), max(1, base_k // 2))
            if gemm_rule:
                geom_source = str(gemm_rule["source"])
                host_detail = str(gemm_rule.get("detail") or "")
        gx, gy, gz = m_tiles, n_tiles, split_k
        bx = 256
        prec_s = str(params.get("precision") or op.get("precision") or "").lower()
        smem = 65536 if prec_s in ("fp8", "fp4") else 32768
    elif otype in ("fmoe", "fmoe_s2"):
        n_exp = max(1, int(params.get("experts_per_gpu") or op.get("experts_per_gpu") or 16))
        topk = max(1, int(params.get("topk") or op.get("topk") or m_spec.get("topk", 8)))
        inter = max(1, int(params.get("moe_inter_local") or op.get("moe_inter_local") or m_spec.get("moe_inter", 2048)))
        total_exp = int(m_spec.get("n_routed_experts") or n_exp)
        fmoe_rule = _ks.lookup_aiter_fmoe_rule(M, H, inter, experts=total_exp, topk=topk, host_specs=_specs) if (_ks and _specs) else None
        ksplit = 1
        if fmoe_rule:
            if int(fmoe_rule.get("block_m") or 0) > 0:
                bm = int(fmoe_rule["block_m"])
                tile = [bm, bn, bk]
            if int(fmoe_rule.get("ksplit") or 0) > 1:
                ksplit = int(fmoe_rule["ksplit"])
            if fmoe_rule.get("kernel_name"):
                tuned_kernel = str(fmoe_rule["kernel_name"])
            geom_source = str(fmoe_rule["source"])
            host_detail = str(fmoe_rule.get("detail") or "")
        n_dim = (2 * inter) if otype == "fmoe" else H
        active_exp = min(n_exp, max(1, M * topk))
        toks_per_exp = max(1, math.ceil((M * topk) / float(active_exp)))
        gx = max(1, active_exp * math.ceil(toks_per_exp / float(bm)))
        gy = max(1, math.ceil(n_dim / float(bn)))
        gz = ksplit
        bx = 256
        smem = 65536
    elif otype in ("mla_attn", "gqa_attn"):
        heads_local = max(1, int(params.get("heads_local") or op.get("heads_local") or m_spec.get("n_heads", 16)))
        mla_cfg = (_ks.lookup_mla_launch_config(M, seq_len, host_specs=_specs) if (_ks and _specs and otype == "mla_attn") else None)
        if mla_cfg:
            split_kv = max(1, int(mla_cfg["num_kv_splits"]))
            bx = int(mla_cfg["threads_per_block"]) if int(mla_cfg.get("threads_per_block") or 0) > 0 else (256 if M > 64 else 128)
            geom_source = str(mla_cfg["source"])
            host_detail = str(mla_cfg.get("detail") or "")
        else:
            split_kv = max(1, min(16, math.ceil(seq_len / 512.0))) if M <= 64 else 1
            bx = 256 if M > 64 else 128
        gx = max(1, M)
        gy = heads_local
        gz = split_kv
        smem = 65536 if M > 64 else 32768
    elif otype in ("mla_absorb", "bmm"):
        heads_local = max(1, int(params.get("heads_local") or params.get("B") or op.get("heads_local") or m_spec.get("n_heads", 16)))
        kv_lora = max(1, int(params.get("kv_lora") or params.get("N") or op.get("kv_lora") or m_spec.get("kv_lora", 512)))
        gx = max(1, math.ceil(M / float(bm)))
        gy = max(1, math.ceil(kv_lora / float(bn)))
        gz = heads_local
        bx = 256
        smem = 32768
    elif otype in ("comm_ep_dispatch", "comm_ep_combine"):
        ngpu = max(2, int(params.get("ngpu") or op.get("ngpu") or 8))
        phase = "combine" if "combine" in otype else "dispatch"
        mori_dtype = str(params.get("precision") or op.get("precision") or "bf16")
        mori_cfg = _ks.lookup_mori_launch_config(
            phase=phase, ngpu=ngpu, batch_tokens=M, host_specs=_specs,
            hidden_dim=H, dtype=mori_dtype, arch=str(gfx_arch or ""),
        ) if (_ks and _specs) else None
        if mori_cfg:
            gx = max(1, int(mori_cfg["ctas"]))
            bx = max(64, int(mori_cfg["threads_per_block"]))
            geom_source = str(mori_cfg["source"])
            host_detail = str(mori_cfg.get("detail") or "")
        else:
            gx = min(64, max(8, ngpu * 4))
            bx = 256
        gy, gz = 1, 1
        smem = 16384
    elif otype in ("comm_tp_allreduce", "comm_allreduce"):
        ngpu = max(2, int(params.get("ngpu") or op.get("ngpu") or 8))
        msg_bytes = int(M * H * 2)
        ar_cfg = _ks.lookup_allreduce_launch_config(msg_bytes=msg_bytes, ngpu=ngpu, host_specs=_specs) if (_ks and _specs) else None
        if ar_cfg:
            gx = max(1, int(ar_cfg["ctas"]))
            bx = max(64, int(ar_cfg["threads_per_block"]))
            geom_source = str(ar_cfg["source"])
            host_detail = str(ar_cfg.get("detail") or "")
        else:
            gx = min(64, max(8, ngpu * 4))
            bx = 256
        gy, gz = 1, 1
        smem = 16384
    elif otype == "topk":
        gx = max(1, M)
        gy, gz = 1, 1
        ew_hit = _ks.lookup_elementwise_threads(op_name, otype, host_specs=_specs) if (_ks and _specs) else None
        if ew_hit:
            bx, host_detail = ew_hit
            geom_source = "image_host_elementwise"
        else:
            bx = 256
        smem = 8192
    else:
        # Elementwise / RMSNorm / RoPE / Quant / Layout copy
        gx = max(1, M)
        gy = max(1, math.ceil(H / 4096.0))
        gz = 1
        ew_hit = _ks.lookup_elementwise_threads(op_name, otype, host_specs=_specs) if (_ks and _specs) else None
        if ew_hit:
            bx, host_detail = ew_hit
            geom_source = "image_host_elementwise"
        else:
            bx = 512 if H >= 4096 else 256
        smem = 8192

    threads_per_block = int(bx * by * bz)
    total_blocks = int(gx * gy * gz)
    waves_per_block = max(1, math.ceil(threads_per_block / float(wf_size)))
    out_geom: Dict[str, Any] = {
        "grid": [int(gx), int(gy), int(gz)],
        "block": [int(bx), int(by), int(bz)],
        "threads_per_block": threads_per_block,
        "total_blocks": total_blocks,
        "total_threads": int(total_blocks * threads_per_block),
        "wavefront_size": wf_size,
        "waves_per_block": waves_per_block,
        "tile": tile,
        "shared_mem_bytes": int(smem),
        "ref_batch_tokens": M,
        "source": geom_source,
    }
    if host_detail:
        out_geom["host_spec_detail"] = host_detail
    if tuned_kernel:
        out_geom["tuned_kernel"] = tuned_kernel
    return out_geom


def resolve_l3_launch_geometry_for_batch(
    op: Dict[str, Any],
    batch_tokens: int,
    model: Optional[Dict[str, Any]] = None,
    gfx_arch: str = "gfx942",
    seq_len: int = 2048,
    cus: int = 304,
) -> Dict[str, Any]:
    """Scale an L3-exported OperatorNode's launch_geometry to active batch M while preserving
    L3's exported block/thread/wave/tile contract."""
    base = op.get("launch_geometry")
    geom = compute_l3_launch_geometry(
        op,
        model=model,
        gfx_arch=gfx_arch,
        batch_tokens=max(1, int(batch_tokens)),
        seq_len=seq_len,
        cus=cus,
    )
    if isinstance(base, dict):
        # Strictly preserve L3-exported block dimensions, wavefront width, and provenance
        if isinstance(base.get("block"), list) and len(base["block"]) == 3:
            bx, by, bz = [max(1, int(v)) for v in base["block"]]
            tpb = bx * by * bz
            wf = max(1, int(base.get("wavefront_size") or geom["wavefront_size"]))
            geom["block"] = [bx, by, bz]
            geom["threads_per_block"] = tpb
            geom["wavefront_size"] = wf
            geom["waves_per_block"] = max(1, math.ceil(tpb / float(wf)))
            geom["total_threads"] = int(geom["total_blocks"] * tpb)
        if base.get("source"):
            geom["source"] = str(base["source"])
    return geom


def _annotate_dag_ops(ops, prefix, prof, model=None, gfx_arch="gfx942"):
    """
    Upgrade an ordered op list into an explicit DAG with `op_id`, `deps`,
    framework-authentic `graph_capture` (SGLang Full Decode Graph vs vLLM V1 Piecewise Graph
    splitting at Attention ops), `stream`/`overlap_group` (SGLang TBO vs vLLM DBO),
    and authoritative L3 `launch_geometry` (grid, block, threads, waves).
    Also attaches operator supply-chain backend policy metadata (ATOM/TileLang/ROCm libs).
    """
    gmode = str(prof.get("hip_graph_mode", "full_decode_only") or "full_decode_only").lower()
    tbo_on = bool(prof.get("tbo_enabled", False)) and (prof.get("mori_overlap_mode", "serial") == "tbo-sdma")
    dbo_on = bool(prof.get("dbo_enabled", False))
    overlap_tag = "tbo_mb" if tbo_on else ("dbo_mb" if dbo_on else "")

    annotated = []
    prev_main_id = None
    post_attn_id = None
    for idx, raw_op in enumerate(ops):
        op = dict(raw_op)
        oid = f"{prefix}_{idx:02d}_{op['name']}"
        op["op_id"] = oid
        otype = op["op_type"]

        # Graph capture policy: SGLang captures full decode (incl. attention) in 1 graph;
        # vLLM V1 Piecewise/Full+Piecewise splits the graph at Attention ops (`eager_split`).
        if gmode in ("none", "eager", ""):
            op["graph_capture"] = "eager"
        elif gmode == "full_decode_only":
            op["graph_capture"] = "full_decode"
        elif gmode in ("piecewise", "full_and_piecewise"):
            if otype in ("mla_attn", "gqa_attn"):
                op["graph_capture"] = "eager_split"
            else:
                op["graph_capture"] = "piecewise_graph"
        else:
            op["graph_capture"] = gmode

        # Stream & compute-communication overlap metadata
        if otype in ("comm_ep_dispatch", "comm_ep_combine") and overlap_tag:
            op["stream"] = "comm_sdma"
            op["overlap_group"] = overlap_tag
        else:
            op["stream"] = "compute_main"
            if overlap_tag and otype in ("mla_attn", "gqa_attn", "fmoe", "fmoe_s2"):
                op["overlap_group"] = overlap_tag

        # Data dependency edges: shared experts fork from post-attention hidden state
        if op["name"] == "shared_expert_gate_up" and post_attn_id is not None:
            op["deps"] = [post_attn_id]
        else:
            op["deps"] = [prev_main_id] if prev_main_id is not None else []

        if "post_attn" in op["name"] or "fused_attn_tp_allreduce_rmsnorm" in op["name"]:
            post_attn_id = oid
        if not op["name"].startswith("shared_expert_"):
            prev_main_id = oid
        # Supply-chain hints: explicit per-role/per-op backend overrides win; otherwise
        # downstream L2/L4 resolution applies ATOM -> TileLang -> ROCm base library policy.
        role = op.get("co_role", "")
        ob_map = prof.get("operator_backends") or {}
        hint = ""
        if isinstance(ob_map, dict):
            hint = ob_map.get(role) or ob_map.get(op["name"]) or ob_map.get(otype) or ""
        if hint:
            op["kernel_backend_hint"] = hint
        elif otype in ("mla_attn", "gqa_attn") and prof.get("prefer_tilelang_roles"):
            if role in set(prof.get("prefer_tilelang_roles") or []) or otype in set(prof.get("prefer_tilelang_roles") or []):
                op["kernel_backend_hint"] = "tilelang"
        # Authoritative L3 Launch Geometry (Grid / Block / Threads / Waves) exported to L2/L1
        op["launch_geometry"] = compute_l3_launch_geometry(
            op, model=model, prof=prof, gfx_arch=gfx_arch, batch_tokens=16, seq_len=2048
        )
        op["prefill_launch_geometry"] = compute_l3_launch_geometry(
            op, model=model, prof=prof, gfx_arch=gfx_arch, batch_tokens=2048, seq_len=4096
        )
        annotated.append(op)
    return annotated


def build_graph_from_model_spec(model, framework="sglang", parallel="ep8",
                                tp_size=8, dp_size=8, ep_size=8,
                                gfx_arch="gfx942", manifest_path="",
                                profile=None, topology=None):
    """
    Build the exact per-layer operator DAG (`dense_layer_ops`, `moe_layer_ops`, `tail_ops`,
    `mtp_draft_ops`) incorporating 3D parallelism topology, framework fusion/unfusion
    (`disabled_custom_ops`, `fused_qkv_a_proj`, `fused_allreduce_rmsnorm`, `fused_decode_mla`,
    `aiter_fp8bmm`, `quick_reduce_quant`, `mori_quant`), SGLang vs vLLM graph capture semantics,
    and AITER/EPLB/speculative features.
    """
    prof = profile or load_framework_profile(framework)
    H = model["H"]
    topo = topology or resolve_parallel_topology(
        parallel=parallel, num_gpus=max(tp_size, dp_size, ep_size), profile=prof, model=model
    )
    attn_tp = topo["attn_tp_size"]
    eff_ep = topo["ep_size"]
    moe_tp = topo["moe_tp_size"]
    is_tp_attn = topo["is_tp_attn"]
    is_ep_moe = topo["is_ep_moe"]
    attn_scope = "tp_rank" if is_tp_attn else "dp_rank"
    heads_local = max(1, model["n_heads"] // attn_tp)

    wb = float(model.get("weight_bytes_per_param", 1.0))
    attn_wb = float(model.get("attn_weight_bytes_per_param", wb))
    moe_wb = float(model.get("moe_weight_bytes_per_param", wb))
    kv_bpe = float(model.get("kv_dtype_bytes", 1.0 if model["attn_type"] == "mla" else 2.0))

    def _infer_prec(explicit, bpe):
        if explicit:
            p = str(explicit).lower().strip()
            return "fp4" if p == "mxfp4" else p
        if bpe <= 0.54:
            return "fp4"
        if bpe <= 0.60:
            return "int4"
        if bpe <= 0.80:
            return "fp6"
        if bpe >= 1.8:
            return "bf16"
        return "fp8"

    attn_prec = _infer_prec(model.get("attn_precision") or model.get("weight_precision"), attn_wb)
    moe_prec = _infer_prec(model.get("moe_precision") or model.get("weight_precision"), moe_wb)

    _gemm_role_map = {
        "fp4": "gemm_fp4",
        "fp6": "gemm_fp6",
        "bf16": "gemm_bf16",
        "fp16": "gemm_bf16",
        "int8": "gemm_int8",
        "fp8": "gemm_fp8",
        "int4": "gemm_bf16",
    }
    _fmoe_role_map = {
        "int4": "fmoe_int4",
        "bf16": "fmoe_bf16",
        "fp16": "fmoe_bf16",
        "int8": "fmoe_int8",
        "fp8": "fmoe_fp8",
        "fp4": "fmoe_fp8",
    }
    gemm_role = _gemm_role_map.get(attn_prec, "gemm_fp8")
    fmoe_role = _fmoe_role_map.get(moe_prec, "fmoe_fp8")
    fmoe_s2_role = "fmoe_fp8_s2" if moe_prec == "fp8" else fmoe_role

    disabled_ops = {str(x).strip().lower() for x in (prof.get("disabled_custom_ops") or [])}
    unfused_norm_quant = (
        ("-rms_norm" in disabled_ops)
        or ("-quant_fp8" in disabled_ops)
        or (prof.get("custom_quant_fp8") is False)
    )
    fused_ar_rms = bool(prof.get("fused_allreduce_rmsnorm", False)) and ("-rms_norm" not in disabled_ops)
    fused_qkv_a = bool(prof.get("fused_qkv_a_proj", False))
    fused_decode_mla = bool(prof.get("fused_decode_mla", True))
    aiter_fp8bmm = bool(prof.get("aiter_fp8bmm", True))
    fmoe_2stage = bool(prof.get("aiter_fmoe_2stage", True))
    fmoe_bm_override = prof.get("aiter_fmoe_block_m")
    a2a_backend = prof.get("moe_a2a_backend", "mori")
    mori_quant = str(prof.get("mori_quant", "bf16") or "bf16").lower()
    qr_quant = str(prof.get("quick_reduce_quant", "none") or "none").lower()
    qr_thresh = int(prof.get("quick_reduce_threshold_bytes", 1048576))

    def _norm_quant_ops(prefix_name):
        if unfused_norm_quant:
            return [
                _make_op(f"{prefix_name}_rmsnorm", "glue", attn_scope, "glue_rmsnorm",
                         bytes_per_tok=H * 4, valu_per_line=4, tag="rmsnorm_unfused", fused_quant=False),
                _make_op(f"{prefix_name}_fp8_quant", "glue", attn_scope, "",
                         bytes_per_tok=H * 3, valu_per_line=4, tag="fp8_quant_unfused", fused_quant=False),
            ]
        return [
            _make_op(f"{prefix_name}_rmsnorm_fp8_quant", "glue", attn_scope, "glue_rmsnorm",
                     bytes_per_tok=H * 2, valu_per_line=6, tag="rmsnorm_qnt", fused_quant=True),
        ]

    # Common Attention + Projection ops for every layer
    attn_ops = _norm_quant_ops("input")
    if model["attn_type"] == "mla":
        if fused_qkv_a:
            attn_ops.append(
                _make_op("fused_qkv_a_proj_with_mqa", "gemm", attn_scope, gemm_role,
                         N=model["q_lora"] + model["kv_compressed"], K=H,
                         precision=attn_prec, weight_bpe=attn_wb)
            )
        else:
            attn_ops += [
                _make_op("q_a_proj", "gemm", attn_scope, gemm_role, N=model["q_lora"], K=H,
                         precision=attn_prec, weight_bpe=attn_wb),
                _make_op("kv_a_proj_with_mqa", "gemm", attn_scope, gemm_role, N=model["kv_compressed"], K=H,
                         precision=attn_prec, weight_bpe=attn_wb),
            ]
        mla_attn_op = _make_op(
            "mla_core_attention", "mla_attn", attn_scope, "mla_decode",
            heads_local=heads_local, v_dim=model["v_dim"],
            kv_lora=model["kv_lora"], qk_nope=model["qk_nope"], qk_rope=model["qk_rope"],
            kv_bpe=kv_bpe, fused_decode_mla=fused_decode_mla,
            **({"dsa_topk_tokens": int(model["dsa_topk_tokens"])} if model.get("dsa_topk_tokens") else {}),
        )
        mla_attn_op["prefill_co_role"] = "fmha_prefill"
        attn_ops += [
            _make_op("q_b_proj", "gemm", attn_scope, gemm_role,
                     N=heads_local * (model["qk_nope"] + model["qk_rope"]), K=model["q_lora"],
                     precision=attn_prec, weight_bpe=attn_wb),
            _make_op("rope_and_kv_append", "glue", attn_scope, "glue_rope_kv",
                     bytes_per_tok=model["kv_compressed"] * 2 + H // 2, valu_per_line=8, tag="rope_kv"),
            _make_op("mla_kv_b_or_absorb", "mla_absorb", attn_scope, gemm_role,
                     heads_local=heads_local, kv_lora=model["kv_lora"], qk_nope=model["qk_nope"],
                     v_dim=model["v_dim"], aiter_fp8bmm=aiter_fp8bmm,
                     precision=attn_prec, weight_bpe=attn_wb),
        ]
        if not fused_decode_mla:
            # Physical unfused decode MLA intermediate tensor materialization (q_nope@W_UK concat q_pe -> HBM)
            attn_ops.append(
                _make_op("mla_unfused_q_concat_hbm", "glue", attn_scope, "",
                         bytes_per_tok=heads_local * (model["kv_lora"] + model["qk_rope"]) * 4,
                         valu_per_line=4, tag="mla_unfused_q_concat", phase="decode_only")
            )
        attn_ops.append(mla_attn_op)
        if not fused_decode_mla:
            # Physical unfused decode MLA intermediate output transpose/materialization before W_UV BMM
            attn_ops.append(
                _make_op("mla_unfused_out_transpose_hbm", "glue", attn_scope, "",
                         bytes_per_tok=heads_local * model["kv_lora"] * 4,
                         valu_per_line=4, tag="mla_unfused_out_transpose", phase="decode_only")
            )
        attn_ops.append(
            _make_op("o_proj", "gemm", attn_scope, gemm_role, N=H, K=heads_local * model["v_dim"],
                     precision=attn_prec, weight_bpe=attn_wb)
        )
    else:
        kv_heads_local = max(1, model["n_kv_heads"] // attn_tp)
        gqa_attn_op = _make_op(
            "gqa_core_attention", "gqa_attn", attn_scope, "paged_attn",
            heads_local=heads_local, kv_heads_local=kv_heads_local, head_dim=model["head_dim"],
            kv_bpe=kv_bpe,
        )
        gqa_attn_op["prefill_co_role"] = "fmha_prefill"
        attn_ops += [
            _make_op("qkv_proj", "gemm", attn_scope, gemm_role,
                     N=(heads_local + 2 * kv_heads_local) * model["head_dim"], K=H,
                     precision=attn_prec, weight_bpe=attn_wb),
            _make_op("rope_and_kv_append", "glue", attn_scope, "glue_rope_kv",
                     bytes_per_tok=2 * kv_heads_local * model["head_dim"] * 2 + H // 2, valu_per_line=8, tag="rope_kv"),
            gqa_attn_op,
            _make_op("o_proj", "gemm", attn_scope, gemm_role, N=H, K=heads_local * model["head_dim"],
                     precision=attn_prec, weight_bpe=attn_wb),
        ]

    tp_ar_extra = {"quick_reduce_quant": qr_quant, "quick_reduce_threshold_bytes": qr_thresh} if qr_quant != "none" else {}
    if is_tp_attn and fused_ar_rms:
        attn_ops.append(
            _make_op("fused_attn_tp_allreduce_rmsnorm", "comm_tp_allreduce", "tp_rank", "allreduce_rmsnorm",
                     bytes_per_tok=H * 2, fused_rmsnorm=True, **tp_ar_extra)
        )
    else:
        if is_tp_attn:
            attn_ops.append(_make_op("attn_tp_allreduce", "comm_tp_allreduce", "tp_rank", "allreduce",
                                     bytes_per_tok=H * 2, **tp_ar_extra))
        attn_ops.extend(_norm_quant_ops("post_attn"))

    # Dense FFN layer ops
    dense_inter_local = max(1, model["dense_inter"] // attn_tp)
    dense_ffn_ops = [
        _make_op("dense_gate_up_proj", "gemm", attn_scope, gemm_role, N=2 * dense_inter_local, K=H,
                 precision=attn_prec, weight_bpe=attn_wb),
        _make_op("dense_down_proj", "gemm", attn_scope, gemm_role, N=H, K=dense_inter_local,
                 precision=attn_prec, weight_bpe=attn_wb),
    ]
    if is_tp_attn:
        dense_ffn_ops.append(_make_op("ffn_tp_allreduce", "comm_tp_allreduce", "tp_rank", "allreduce",
                                      bytes_per_tok=H * 2, **tp_ar_extra))

    # MoE FFN layer ops (supports pure TP, pure EP, TP+EP hybrid, and DP+TP+EP)
    moe_ffn_ops = []
    if model["n_routed"] > 0:
        eplb_extra = int(prof.get("eplb_num_redundant_experts", 0)) if prof.get("eplb_enabled", False) else 0
        eff_routed = model["n_routed"] + max(0, eplb_extra)
        experts_per_gpu = max(1, eff_routed // eff_ep) if is_ep_moe else eff_routed
        moe_inter_local = max(1, model["moe_inter"] // moe_tp)
        shared_inter_local = (model["n_shared"] * model["moe_inter"]) // attn_tp
        moe_scope = "ep_cluster" if is_ep_moe else "tp_rank"

        moe_ffn_ops += [
            _make_op("moe_router_gemm", "gemm", attn_scope, gemm_role, N=model["n_routed"], K=H,
                     precision=attn_prec, weight_bpe=attn_wb),
            _make_op("aiter_topk_softmax", "topk", attn_scope, "topk", n_routed=model["n_routed"], topk=model["topk"]),
            _make_op("moe_align_block_size", "glue", attn_scope, "glue_moe_align",
                     bytes_per_tok=model["topk"] * H, valu_per_line=3, tag="moe_align"),
            _make_op("moe_layout_copy", "glue", attn_scope, "glue_moe_align",
                     bytes_per_tok=model["topk"] * H * 2, valu_per_line=1, tag="aten_copy_layout"),
        ]
        if is_ep_moe:
            if mori_quant == "fp8-blockwise":
                moe_ffn_ops.append(
                    _make_op("mori_fp8_blockwise_quant", "glue", attn_scope, "",
                             bytes_per_tok=model["topk"] * H * 2, valu_per_line=12, tag="mori_fp8_blockwise")
                )
            elif mori_quant == "fp8-direct-cast":
                moe_ffn_ops.append(
                    _make_op("mori_fp8_direct_cast_quant", "glue", attn_scope, "",
                             bytes_per_tok=model["topk"] * H * 2, valu_per_line=3, tag="mori_fp8_direct_cast")
                )
            moe_ffn_ops.append(
                _make_op(f"{a2a_backend}_ep_dispatch_a2a", "comm_ep_dispatch", "ep_cluster", "mori_comm",
                         topk=model["topk"], H=H, ngpu=eff_ep, backend=a2a_backend, mori_quant=mori_quant)
            )
        moe_ffn_ops.append(
            _make_op(f"aiter_{fmoe_role}_stage1", "fmoe", moe_scope, fmoe_role,
                     n_routed=model["n_routed"], topk=model["topk"],
                     experts_per_gpu=experts_per_gpu, moe_inter_local=moe_inter_local, H=H,
                     is_2stage=fmoe_2stage, precision=moe_prec, weight_bpe=moe_wb)
        )
        if fmoe_2stage:
            moe_ffn_ops.append(
                _make_op(f"aiter_{fmoe_role}_stage2", "fmoe_s2", moe_scope, fmoe_s2_role,
                         n_routed=model["n_routed"], topk=model["topk"],
                         experts_per_gpu=experts_per_gpu, moe_inter_local=moe_inter_local, H=H,
                         precision=moe_prec, weight_bpe=moe_wb)
            )
        if is_ep_moe:
            moe_ffn_ops.append(
                _make_op(f"{a2a_backend}_ep_combine_a2a", "comm_ep_combine", "ep_cluster", "mori_comm",
                         topk=model["topk"], H=H, ngpu=eff_ep, backend=a2a_backend, mori_quant=mori_quant)
            )
        if shared_inter_local > 0:
            moe_ffn_ops += [
                _make_op("shared_expert_gate_up", "gemm", attn_scope, gemm_role, N=2 * shared_inter_local, K=H,
                         precision=attn_prec, weight_bpe=attn_wb),
                _make_op("shared_expert_down", "gemm", attn_scope, gemm_role, N=H, K=shared_inter_local,
                         precision=attn_prec, weight_bpe=attn_wb),
            ]
        if moe_tp > 1 or (is_tp_attn and not is_ep_moe):
            moe_ffn_ops.append(_make_op("moe_tp_allreduce", "comm_tp_allreduce", "tp_rank", "allreduce",
                                        bytes_per_tok=H * 2, **tp_ar_extra))

    dense_layer_ops = _annotate_dag_ops(
        _bind_manifest(list(attn_ops) + list(dense_ffn_ops), manifest_path, gfx_arch, fmoe_bm_override),
        "dense", prof, model=model, gfx_arch=gfx_arch,
    )
    moe_layer_ops = _annotate_dag_ops(
        _bind_manifest(list(attn_ops) + list(moe_ffn_ops), manifest_path, gfx_arch, fmoe_bm_override),
        "moe", prof, model=model, gfx_arch=gfx_arch,
    )

    vocab_local = max(1, model["vocab"] // attn_tp)
    tail_ops = _annotate_dag_ops(
        _bind_manifest([
            _make_op("lm_head_proj", "gemm", attn_scope, gemm_role, N=vocab_local, K=H,
                     precision=attn_prec, weight_bpe=attn_wb),
            _make_op("sampler_verify", "glue", attn_scope, "", bytes_per_tok=vocab_local * 2, valu_per_line=4, tag="sample_verify"),
        ], manifest_path, gfx_arch),
        "tail", prof, model=model, gfx_arch=gfx_arch,
    )

    spec_algo = str(prof.get("spec_algorithm", "none") or "none").lower().strip()
    mtp_draft_ops = []
    if spec_algo not in ("none", "", "ngram"):
        draft_raw = []
        if model.get("mtp_has_eh_proj", False):
            draft_raw.append(_make_op("mtp_eh_norm", "glue", attn_scope, "glue_rmsnorm", bytes_per_tok=H * 4, valu_per_line=6, tag="mtp_eh_norm"))
            draft_raw.append(_make_op("mtp_eh_proj", "gemm", attn_scope, gemm_role, N=H, K=2 * H,
                                      precision=attn_prec, weight_bpe=attn_wb))
        draft_template = moe_layer_ops if (model.get("mtp_layer_type") == "moe" and moe_layer_ops) else dense_layer_ops
        draft_raw.extend([dict(op) for op in draft_template])
        draft_raw.extend([dict(op) for op in tail_ops])
        mtp_draft_ops = _annotate_dag_ops(
            _bind_manifest(draft_raw, manifest_path, gfx_arch, fmoe_bm_override),
            "draft", prof, model=model, gfx_arch=gfx_arch,
        )

    return {
        "schema_version": "1.2",
        "source": f"hf_config_graph:{framework}:{model['name']}",
        "framework": framework,
        "parallel": parallel,
        "topology": topo,
        "gfx_arch": gfx_arch,
        "model": model,
        "framework_features": {
            "kv_block_size": prof.get("kv_block_size", 1),
            "prefix_cache_type": prof.get("prefix_cache_type", "radix"),
            "enable_mixed_chunk": prof.get("enable_mixed_chunk", False),
            "hip_graph_mode": prof.get("hip_graph_mode", "full_decode_only"),
            "graph_pieces_per_layer": prof.get("graph_pieces_per_layer", 2 if "piecewise" in str(prof.get("hip_graph_mode", "")).lower() else 1),
            "dp_lb_policy": prof.get("dp_lb_policy", "round_robin"),
            "eplb_enabled": prof.get("eplb_enabled", False),
            "eplb_num_redundant_experts": prof.get("eplb_num_redundant_experts", 0),
            "spec_algorithm": prof.get("spec_algorithm", "none"),
            "spec_num_steps": prof.get("spec_num_steps", 1),
            "spec_eagle_topk": prof.get("spec_eagle_topk", 1),
            "spec_num_draft_tokens": prof.get("spec_num_draft_tokens", 2),
            "moe_a2a_backend": a2a_backend,
            "mori_overlap_mode": prof.get("mori_overlap_mode", "serial"),
            "mori_quant": mori_quant,
            "tbo_enabled": prof.get("tbo_enabled", False),
            "dbo_enabled": prof.get("dbo_enabled", False),
            "quick_reduce_quant": qr_quant,
            "fused_allreduce_rmsnorm": fused_ar_rms,
            "fused_qkv_a_proj": fused_qkv_a,
            "fused_decode_mla": fused_decode_mla,
            "aiter_fp8bmm": aiter_fp8bmm,
            "disabled_custom_ops": sorted(disabled_ops),
            "aiter_fmoe_2stage": fmoe_2stage,
            "operator_supply_chain": {
                "use_atom": bool(prof.get("use_atom", False)),
                "atom_plugins": list(prof.get("atom_plugins") or []),
                "use_tilelang": prof.get("use_tilelang", None),
                "tilelang_kernels": list(prof.get("tilelang_kernels") or []),
                "prefer_tilelang_roles": list(prof.get("prefer_tilelang_roles") or []),
                "use_hipblaslt": bool(prof.get("use_hipblaslt", True)),
                "use_flash_attn_rocm": bool(prof.get("use_flash_attn_rocm", True)),
                "use_triton_amd": bool(prof.get("use_triton_amd", True)),
                "disabled_backends": list(prof.get("disabled_backends") or []),
                "operator_backends": dict(prof.get("operator_backends") or {}),
            },
        },
        "dense_layers": model["dense_layers"],
        "moe_layers": model["moe_layers"],
        "dense_layer_ops": dense_layer_ops,
        "moe_layer_ops": moe_layer_ops,
        "tail_ops": tail_ops,
        "mtp_draft_ops": mtp_draft_ops,
    }


def main():
    ap = argparse.ArgumentParser(description="Framework Dry-Run Computation Graph & Operator Tracer for HeteroSim-GPU")
    ap.add_argument("--mode", default="hf-config", choices=["sglang-dryrun", "vllm-dryrun", "rocprofv3", "hf-config"],
                    help="Graph extraction mode")
    ap.add_argument("--framework", default="sglang", choices=["sglang", "vllm"])
    ap.add_argument("--framework-profile", default="", help="Path to extracted framework_profile.json")
    ap.add_argument("--from-docker", default="", help="Optional Docker image to extract framework features from (zero GPU)")
    ap.add_argument("--from-rootfs", default="", help="Optional local rootfs/site-packages dir to extract framework features from")
    ap.add_argument("--launch-cmd", default="", help="Optional launch command to overlay CLI flags & inline env")
    ap.add_argument("--model", default="deepseek-r1-671b", help="Model preset or path to HuggingFace config.json")
    ap.add_argument("--parallel", default="ep8", help="Parallel topology (e.g. ep8, tp8, tp4, tp2, tp1, dp8ep8, tp8_ep8, tp8_pp8)")
    ap.add_argument("--arch", default="gfx942", help="Target AMD gfx arch (gfx942 | gfx950)")
    ap.add_argument("--manifest", default=os.path.join("modules", "kernel_isa", "assets", "kernel_manifest.json"),
                    help="Path to kernel_manifest.json")
    ap.add_argument("--rocprofv3-csv", default="", help="Path to rocprofv3 *_kernel_trace.csv (for --mode rocprofv3)")
    ap.add_argument("--out", default=os.path.join("runs", "execution_graph.json"), help="Output execution_graph.json path")
    args = ap.parse_args()

    prof = _resolve_profile(
        framework=args.framework,
        framework_profile=args.framework_profile,
        from_docker=args.from_docker,
        from_rootfs=args.from_rootfs,
        launch_cmd=args.launch_cmd,
    ) if (args.framework_profile or args.from_docker or args.from_rootfs or args.launch_cmd) else None

    if args.mode in ("sglang-dryrun", "vllm-dryrun"):
        fw = "sglang" if args.mode == "sglang-dryrun" else "vllm"
        graph = trace_via_pytorch_meta_dryrun(
            framework=fw, model_path_or_config=args.model,
            parallel=args.parallel, gfx_arch=args.arch, manifest_path=args.manifest,
            profile=prof, launch_cmd=args.launch_cmd,
        )
    elif args.mode == "rocprofv3":
        graph = trace_from_rocprofv3_csv(
            csv_path=args.rocprofv3_csv, model_path_or_config=args.model,
            framework=args.framework, parallel=args.parallel,
            gfx_arch=args.arch, manifest_path=args.manifest,
            profile=prof,
        )
    else:
        model = load_model_spec(args.model)
        graph = build_graph_from_model_spec(
            model, framework=args.framework, parallel=args.parallel,
            gfx_arch=args.arch, manifest_path=args.manifest,
            profile=prof,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(graph, f, indent=2)

    print(f"Exported execution graph -> {args.out}")
    print(f"  Source: {graph['source']} | Parallel: {graph['parallel']} | Arch: {graph['gfx_arch']}")
    print(f"  Dense layers: {graph['dense_layers']} ({len(graph['dense_layer_ops'])} ops/layer) | "
          f"MoE layers: {graph['moe_layers']} ({len(graph['moe_layer_ops'])} ops/layer) | "
          f"Tail ops: {len(graph['tail_ops'])}")


if __name__ == "__main__":
    main()
