"""
modules/kernel_isa/src/mori_megamoe_extractor.py — Real MORI EPv2 / AITER FlyDSL MegaMoE Extractor
& S2 Model Layer Templates.

Extracts real tuning tables and protocol signatures from a local inference Docker image
(default: `lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915`) and caches them in
`modules/kernel_isa/config/extracted_image_profiles.json` so runtime simulation never
requires Docker.

Also implements S2 Model Layer Templates (`attention -> tp_allreduce -> router ->
ep_dispatch -> expert_gemm -> ep_combine -> residual`, or fused MegaMoE) driven by
HuggingFace-style `config.json` parameters with static comm-node & tuning validation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_IMAGE = "lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915"
DEFAULT_OUT_PATH = os.path.join(
    REPO_ROOT, "modules", "kernel_isa", "config", "extracted_image_profiles.json"
)

# ---------------------------------------------------------------------------
# S2 Model Layer Templates (HF config.json-aligned defaults)
# ---------------------------------------------------------------------------
MODEL_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "deepseek-v3-r1": {
        "model_id": "deepseek-v3-r1",
        "label": "DeepSeek-V3 / R1 (671B MoE)",
        "hidden_size": 7168,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hidden_layers": 61,
        "dtype": "fp8",
        "source": "public HF config.json defaults",
    },
    "deepseek-v4-flash": {
        "model_id": "deepseek-v4-flash",
        "label": "DeepSeek-V4 Flash (FlyDSL EP8)",
        "hidden_size": 7168,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hidden_layers": 48,
        "dtype": "fp8_ocp",
        "source": "aligned with FlyDSL gfx950 EP8 local_expert_num=48 topk=6",
    },
    "kimi-k2.5": {
        "model_id": "kimi-k2.5",
        "label": "Kimi-K2.5 / K2.6 (MoE)",
        "hidden_size": 7168,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "num_hidden_layers": 61,
        "dtype": "fp8",
        "source": "public MoE architecture template",
    },
    "qwen3-235b": {
        "model_id": "qwen3-235b",
        "label": "Qwen3-235B-A22B (MoE)",
        "hidden_size": 4096,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "n_shared_experts": 0,
        "num_hidden_layers": 94,
        "dtype": "bf16",
        "source": "public HF config.json defaults",
    },
}


# ---------------------------------------------------------------------------
# Docker Ground-Truth Extractor
# ---------------------------------------------------------------------------
def _extract_script() -> str:
    return r"""
import json, os, re, subprocess, tempfile

def read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def git_rev(path):
    if not os.path.exists(path):
        return ""
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""

flydsl_tuning_path = "/sgl-workspace/aiter/aiter/ops/flydsl/kernels/mega_moe_tuning_config/flydsl_gfx950_mi355x_IntraNode_ep8.json"
flydsl_kernel_path = "/sgl-workspace/aiter/aiter/ops/flydsl/kernels/flydsl_dispatch_combine_intranode_kernel.py"
mori_epv2_path = "/sgl-workspace/mori/src/ops/dispatch_combine_v2/ep_intranode_kernel.hpp"
mori_cco_path = "/sgl-workspace/mori/include/mori/cco/cco.hpp"
sdma_dir = "/sgl-workspace/mori/examples/sdma"

flydsl_tuning = {}
if os.path.exists(flydsl_tuning_path):
    with open(flydsl_tuning_path, "r", encoding="utf-8") as f:
        flydsl_tuning = json.load(f)

fk = read_text(flydsl_kernel_path)
flydsl_sigs = {
    "source_path": flydsl_kernel_path,
    "present": bool(fk),
    "uses_atomic_add_grid_barrier": "atomic_add_global_at" in fk and "addr_disp_grid_bar" in fk,
    "uses_epoch_formula": bool(re.search(r"epoch\s*\+\s*1.*block_num|\(\s*epoch\s*\+\s*1\s*\)\s*\*\s*block_num", fk)),
    "has_release_fence": "release" in fk.lower() and "fence" in fk.lower(),
    "has_acquire_fence": "acquire" in fk.lower() and "fence" in fk.lower(),
    "barrier_symbols": sorted(set(re.findall(r"addr_[a-zA-Z0-9_]*bar[a-zA-Z0-9_]*", fk)))[:12],
    "sync_snippets": [
        line.strip() for line in fk.splitlines()
        if any(tok in line for tok in ("atomic_add_global_at", "addr_disp_grid_bar", "addr_comb_grid_bar", "s_waitcnt", "fence"))
    ][:18],
}

ep2 = read_text(mori_epv2_path)
offset_fields = sorted(set(re.findall(r"args\.(off[A-Za-z0-9_]+)", ep2)))
mori_epv2_sigs = {
    "source_path": mori_epv2_path,
    "present": bool(ep2),
    "uses_cco_window": "ccoWindow_t" in ep2,
    "peer_helper": "EpPeer" in ep2,
    "local_helper": "EpLocal" in ep2,
    "spin_wait_helpers": sorted(set(re.findall(r"\b(EpWait[A-Za-z0-9_]+)\b", ep2))),
    "uses_system_scope_relaxed_wait": "__HIP_MEMORY_SCOPE_SYSTEM" in ep2 and "__ATOMIC_RELAXED" in ep2,
    "uses_warp_copy": "WarpCopy" in ep2,
    "window_offset_fields": offset_fields,
    "has_grid_barrier": "gridBarrier" in ep2,
    "has_fetch_add_token_slot": "__hip_atomic_fetch_add" in ep2 and "offTokOff" in ep2,
    "combine_modes": sorted(set(re.findall(r"\b(combine[A-Za-z0-9_]*|kHidden|kTopk)\b", ep2)))[:12],
}

cco_text = read_text(mori_cco_path)
sdma_files = sorted(os.listdir(sdma_dir)) if os.path.isdir(sdma_dir) else []
sdma_bw_text = read_text(os.path.join(sdma_dir, "sdma_bw_kernel.cpp"))
sdma_lat_text = read_text(os.path.join(sdma_dir, "sdma_latency_kernel.cpp"))
sdma_coll_dir = "/sgl-workspace/mori/examples/collective"
sdma_coll_files = sorted(
    f for f in os.listdir(sdma_coll_dir) if "sdma" in f.lower()
) if os.path.isdir(sdma_coll_dir) else []

mori_sdma_sigs = {
    "sdma_examples_dir": sdma_dir,
    "sdma_example_files": sdma_files[:20],
    "sdma_collective_files": sdma_coll_files[:20],
    "bw_kernel_present": bool(sdma_bw_text),
    "latency_kernel_present": bool(sdma_lat_text),
    "uses_put_or_copy_api": sorted(set(re.findall(r"\b(put|putWithSignal|sdma_put|PutWithSignal|submitPacket|issueCopy|RingBuffer)\b", sdma_bw_text + "\n" + sdma_lat_text)))[:16],
}

# Offline device-DWARF unbundling probe (no GPU required)
dwarf_probe = {
    "clang_offload_bundler_present": os.path.exists("/opt/rocm/llvm/bin/clang-offload-bundler"),
    "hipcc_present": os.path.exists("/opt/rocm/bin/hipcc"),
    "sample_bundle_list": "",
    "device_dwarf_unbundle_note": "",
}
with tempfile.TemporaryDirectory() as td:
    src = os.path.join(td, "probe.hip")
    co = os.path.join(td, "probe.co")
    unbundled = os.path.join(td, "probe_gfx942.elf")
    with open(src, "w", encoding="utf-8") as f:
        f.write('#include <hip/hip_runtime.h>\nextern "C" __global__ void p(float* x) { if (threadIdx.x == 0) x[0] = 1.0f; }\n')
    try:
        subprocess.run(
            ["/opt/rocm/bin/hipcc", "-g", "-O2", "--genco", "--offload-arch=gfx942", src, "-o", co],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30
        )
        target_elf = co
        if dwarf_probe["clang_offload_bundler_present"]:
            list_proc = subprocess.run(
                ["/opt/rocm/llvm/bin/clang-offload-bundler", "--list", "--type=o", f"--input={co}"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15
            )
            if list_proc.returncode == 0:
                lst = list_proc.stdout.strip()
                dwarf_probe["sample_bundle_list"] = lst
                if "hipv4-amdgcn-amd-amdhsa--gfx942" in lst:
                    subprocess.run(
                        [
                            "/opt/rocm/llvm/bin/clang-offload-bundler", "--unbundle",
                            "--type=o", "--targets=hipv4-amdgcn-amd-amdhsa--gfx942",
                            f"--input={co}", f"--output={unbundled}",
                        ],
                        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15
                    )
                    target_elf = unbundled
            else:
                dwarf_probe["sample_bundle_list"] = "raw_elf64_code_object (not a clang-offload bundle)"
        sec = subprocess.check_output(
            ["/opt/rocm/llvm/bin/llvm-readelf", "-S", target_elf],
            text=True, stderr=subprocess.STDOUT, timeout=15
        )
        dwarf_secs = [ln.strip() for ln in sec.splitlines() if ".debug_" in ln]
        dwarf_probe["device_dwarf_sections"] = dwarf_secs[:12]
        dwarf_probe["device_dwarf_unbundle_note"] = (
            f"Code object ({'unbundled' if target_elf == unbundled else 'direct --genco ELF64'}) contains {len(dwarf_secs)} .debug_* sections."
            if dwarf_secs else "Code object has no .debug_* sections."
        )
    except Exception as exc:
        dwarf_probe["device_dwarf_unbundle_note"] = f"probe_error: {exc}"

out = {
    "source_commits": {
        "sglang": git_rev("/sgl-workspace/sglang"),
        "aiter": git_rev("/sgl-workspace/aiter"),
        "mori": git_rev("/sgl-workspace/mori"),
    },
    "flydsl_megamoe_tuning": flydsl_tuning,
    "flydsl_kernel_signatures": flydsl_sigs,
    "mori_epv2_signatures": mori_epv2_sigs,
    "mori_cco_present": bool(cco_text),
    "mori_sdma_signatures": mori_sdma_sigs,
    "dwarf_probe": dwarf_probe,
}
print(json.dumps(out))
"""


def extract_from_docker_image(
    image: str = DEFAULT_IMAGE,
    out_path: str = DEFAULT_OUT_PATH,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Run offline container inspection and persist extracted profiles JSON."""
    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "bash",
        "-e", "HIP_VISIBLE_DEVICES=",
        image,
        "-lc", "python3 - <<'PYEOF'\n" + _extract_script() + "\nPYEOF",
    ]
    proc = subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    payload = json.loads(proc.stdout)
    result = {
        "schema": "hsim.extracted_image_profiles.v1",
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "source_image": image,
        "provenance": "docker_image_static_extraction",
        **payload,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return result


# ---------------------------------------------------------------------------
# Offline Loader & FlyDSL Tuning Lookup
# ---------------------------------------------------------------------------
_CACHE: Dict[str, Dict[str, Any]] = {}


def load_extracted_image_profiles(path: str = DEFAULT_OUT_PATH) -> Dict[str, Any]:
    """Load cached container-extracted profiles (no Docker required at runtime)."""
    if path in _CACHE:
        return _CACHE[path]
    if not os.path.exists(path):
        return {
            "schema": "hsim.extracted_image_profiles.v1",
            "present": False,
            "source_image": "",
            "source_commits": {},
            "flydsl_megamoe_tuning": {"dispatch": [], "combine": []},
            "flydsl_kernel_signatures": {"present": False},
            "mori_epv2_signatures": {"present": False},
            "mori_sdma_signatures": {},
            "dwarf_probe": {},
        }
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("present", True)
    _CACHE[path] = data
    return data


def _normalize_flydsl_dtype(dtype: str, phase: str) -> str:
    # Per FlyDSL tuning JSON notes: combine_dtype is ALWAYS bf16.
    if phase == "combine":
        return "bf16"
    d = str(dtype or "").lower().strip()
    if d == "fp8":
        return "fp8_ocp"
    return d


def lookup_flydsl_megamoe_tuning(
    phase: str,
    dtype: str,
    hidden_dim: int,
    topk: int,
    num_tokens: int,
    local_expert_num: int = 48,
    zero_copy: bool = False,
    profiles_path: str = DEFAULT_OUT_PATH,
) -> Dict[str, Any]:
    """Lookup best (block_num, warp_num_per_block) from extracted MI355X EP8 FlyDSL table.

    Rounds `num_tokens` up to the smallest bucket >= runtime `num_tokens`, matching the
    lookup semantics documented inside `flydsl_gfx950_mi355x_IntraNode_ep8.json`.
    """
    prof = load_extracted_image_profiles(profiles_path)
    tuning = prof.get("flydsl_megamoe_tuning") or {}
    phase_norm = "combine" if str(phase).lower() == "combine" else "dispatch"
    rules: List[Dict[str, Any]] = list(tuning.get(phase_norm) or [])
    dtype_norm = _normalize_flydsl_dtype(dtype, phase_norm)

    def _matches_shape(row: Dict[str, Any], require_exact_experts: bool, require_exact_zc: bool) -> bool:
        if str(row.get("dtype", "")).lower() != dtype_norm:
            return False
        if int(row.get("hidden_dim", -1)) != int(hidden_dim):
            return False
        if int(row.get("topk", -1)) != int(topk):
            return False
        if require_exact_experts and int(row.get("local_expert_num", -1)) != int(local_expert_num):
            return False
        if phase_norm == "combine" and require_exact_zc and bool(row.get("zero_copy", False)) != bool(zero_copy):
            return False
        return True

    candidates = [r for r in rules if _matches_shape(r, True, True)]
    match_tier = "exact_shape"
    if not candidates:
        candidates = [r for r in rules if _matches_shape(r, False, True)]
        match_tier = "shape_relaxed_experts"
    if not candidates:
        candidates = [r for r in rules if _matches_shape(r, False, False)]
        match_tier = "shape_relaxed_experts_zc"

    if candidates:
        candidates.sort(key=lambda r: int(r.get("num_tokens", 0)))
        picked = next((r for r in candidates if int(r.get("num_tokens", 0)) >= int(num_tokens)), candidates[-1])
        bucket = int(picked.get("num_tokens", 0))
        return {
            "source": "flydsl_gfx950_mi355x_IntraNode_ep8.json",
            "phase": phase_norm,
            "requested_dtype": dtype,
            "resolved_dtype": dtype_norm,
            "requested_num_tokens": int(num_tokens),
            "bucket_num_tokens": bucket,
            "block_num": int(picked["block_num"]),
            "warp_num_per_block": int(picked["warp_num_per_block"]),
            "local_expert_num": int(picked.get("local_expert_num", local_expert_num)),
            "zero_copy": bool(picked.get("zero_copy", zero_copy)),
            "matched_exact": (match_tier == "exact_shape" and bucket >= int(num_tokens)),
            "match_tier": match_tier,
        }

    # Heuristic fallback when shape is outside the extracted MI355X EP8 table
    fallback_blocks = 80 if int(num_tokens) <= 64 else 128
    fallback_warps = 4
    return {
        "source": "heuristic_fallback",
        "phase": phase_norm,
        "requested_dtype": dtype,
        "resolved_dtype": dtype_norm,
        "requested_num_tokens": int(num_tokens),
        "bucket_num_tokens": int(num_tokens),
        "block_num": fallback_blocks,
        "warp_num_per_block": fallback_warps,
        "local_expert_num": int(local_expert_num),
        "zero_copy": bool(zero_copy),
        "matched_exact": False,
        "match_tier": "fallback_unmatched",
    }


# ---------------------------------------------------------------------------
# S2 Model Layer Templates & Static Validation
# ---------------------------------------------------------------------------
def build_model_layer_graph(
    model_id: str,
    hf_config: Optional[Dict[str, Any]] = None,
    ep_size: int = 8,
    tp_size: int = 1,
    tokens_per_rank: int = 32,
    fused_megamoe: bool = True,
    profiles_path: str = DEFAULT_OUT_PATH,
) -> Dict[str, Any]:
    """Build a statically validated S2 MoE transformer layer graph from template or HF config."""
    base = dict(MODEL_TEMPLATES.get(model_id, MODEL_TEMPLATES["deepseek-v3-r1"]))
    if hf_config:
        for dst, keys in (
            ("hidden_size", ("hidden_size", "hidden_dim")),
            ("n_routed_experts", ("n_routed_experts", "num_routed_experts", "num_experts")),
            ("num_experts_per_tok", ("num_experts_per_tok", "top_k", "topk")),
            ("moe_intermediate_size", ("moe_intermediate_size", "moe_inter_dim", "intermediate_size")),
            ("n_shared_experts", ("n_shared_experts", "num_shared_experts")),
            ("num_hidden_layers", ("num_hidden_layers",)),
        ):
            for k in keys:
                if k in hf_config and hf_config[k] is not None:
                    base[dst] = int(hf_config[k])
                    break
        if hf_config.get("dtype"):
            base["dtype"] = str(hf_config["dtype"])
        if model_id not in MODEL_TEMPLATES:
            base["model_id"] = model_id
            base["label"] = f"Custom HF Config ({model_id})"
            base["source"] = "user hf_config"

    ep = max(1, int(ep_size))
    tp = max(1, int(tp_size))
    hidden = int(base["hidden_size"])
    experts = int(base["n_routed_experts"])
    topk = int(base["num_experts_per_tok"])
    local_experts = max(1, experts // ep)
    dtype = str(base.get("dtype", "fp8"))

    disp_tuning = lookup_flydsl_megamoe_tuning(
        "dispatch", dtype, hidden, topk, tokens_per_rank, local_expert_num=local_experts, profiles_path=profiles_path
    )
    comb_tuning = lookup_flydsl_megamoe_tuning(
        "combine", dtype, hidden, topk, tokens_per_rank, local_expert_num=local_experts, profiles_path=profiles_path
    )

    nodes: List[Dict[str, Any]] = [
        {"id": "attention", "kind": "compute", "op": "mla_or_gqa_attention", "is_comm": False},
    ]
    if tp > 1:
        nodes.append({
            "id": "tp_allreduce_attn",
            "kind": "comm",
            "op": "custom_allreduce_1stage",
            "is_comm": True,
            "ranks": tp,
            "bytes_per_rank": int(tokens_per_rank * hidden * (2 if dtype == "bf16" else 1)),
        })
    nodes.append({"id": "router", "kind": "compute", "op": "moe_topk_router", "is_comm": False, "topk": topk})

    if fused_megamoe:
        nodes.append({
            "id": "megamoe_persistent_dispatch_gemm_combine",
            "kind": "fused_compute_comm",
            "op": "aiter_megamoe_fused",
            "is_comm": True,
            "ranks": ep,
            "block_num": disp_tuning["block_num"],
            "warps_per_block": disp_tuning["warp_num_per_block"],
            "local_experts": local_experts,
            "shared_experts": int(base.get("n_shared_experts", 0)),
        })
    else:
        nodes.extend([
            {
                "id": "ep_dispatch",
                "kind": "comm",
                "op": "mori_ep_dispatch",
                "is_comm": True,
                "ranks": ep,
                "block_num": disp_tuning["block_num"],
                "warps_per_block": disp_tuning["warp_num_per_block"],
            },
            {
                "id": "expert_gemm",
                "kind": "compute",
                "op": "grouped_moe_gemm1_gemm2",
                "is_comm": False,
                "local_experts": local_experts,
                "moe_intermediate_size": int(base["moe_intermediate_size"]),
            },
            {
                "id": "ep_combine",
                "kind": "comm",
                "op": "mori_ep_combine",
                "is_comm": True,
                "ranks": ep,
                "block_num": comb_tuning["block_num"],
                "warps_per_block": comb_tuning["warp_num_per_block"],
            },
        ])
    nodes.append({"id": "residual", "kind": "compute", "op": "residual_rmsnorm", "is_comm": False})

    edges = [[nodes[i]["id"], nodes[i + 1]["id"]] for i in range(len(nodes) - 1)]
    comm_nodes = [n for n in nodes if n["is_comm"]]
    expected_comm = (1 if tp > 1 else 0) + (1 if fused_megamoe else 2)
    expected_waves = disp_tuning["block_num"] * disp_tuning["warp_num_per_block"]
    validation_passed = (
        len(comm_nodes) == expected_comm
        and expected_waves > 0
        and experts >= ep
        and topk <= experts
    )

    return {
        "schema": "hsim.model_layer_graph.v1",
        "model": base,
        "parallelism": {"ep_size": ep, "tp_size": tp, "local_experts_per_rank": local_experts},
        "tokens_per_rank": int(tokens_per_rank),
        "fused_megamoe": bool(fused_megamoe),
        "nodes": nodes,
        "edges": edges,
        "tuning_match": {"dispatch": disp_tuning, "combine": comb_tuning},
        "validation": {
            "comm_node_count": len(comm_nodes),
            "expected_comm_nodes": expected_comm,
            "expected_waves_per_rank": expected_waves,
            "validation_passed": validation_passed,
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Extract MORI EPv2 / AITER FlyDSL MegaMoE ground truth")
    ap.add_argument("--extract-from-image", default="", help="Docker image tag to extract from")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output JSON path")
    ap.add_argument("--lookup", action="store_true", help="Print sample FlyDSL lookup JSON")
    ap.add_argument("--model-graph", default="", help="Print S2 layer graph for model_id")
    args = ap.parse_args(argv)

    if args.extract_from_image:
        res = extract_from_docker_image(args.extract_from_image, args.out)
        print(json.dumps({
            "ok": True,
            "out": args.out,
            "source_commits": res.get("source_commits"),
            "dispatch_rules": len((res.get("flydsl_megamoe_tuning") or {}).get("dispatch") or []),
            "combine_rules": len((res.get("flydsl_megamoe_tuning") or {}).get("combine") or []),
            "dwarf_probe": res.get("dwarf_probe"),
        }, indent=2))
        return 0
    if args.model_graph:
        print(json.dumps(build_model_layer_graph(args.model_graph), indent=2))
        return 0
    if args.lookup:
        print(json.dumps(lookup_flydsl_megamoe_tuning("dispatch", "fp8", 7168, 6, 32), indent=2))
        return 0
    prof = load_extracted_image_profiles(args.out)
    print(json.dumps({
        "present": prof.get("present", True),
        "source_image": prof.get("source_image"),
        "source_commits": prof.get("source_commits"),
        "dispatch_rules": len((prof.get("flydsl_megamoe_tuning") or {}).get("dispatch") or []),
        "combine_rules": len((prof.get("flydsl_megamoe_tuning") or {}).get("combine") or []),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
