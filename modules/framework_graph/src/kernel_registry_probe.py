#!/usr/bin/env python3
"""
kernel_registry_probe.py — CPU-only inventory of SGLang's unified ``sglang.kernels`` registry.

Since SGLang 0.5.19 the ``sglang.kernels`` namespace registers every kernel implementation
as lightweight :class:`KernelSpec` metadata (op id, provenance backend, import target,
device capabilities, dtypes). Importing ``sglang.kernels.ops`` never imports torch,
triton, aiter or sgl_kernel and never compiles anything, so the whole inventory can be
enumerated inside the framework container on a CPU-only host.

What this gives the dry-run pack (no GPU, no weights):
  * official operator ids ``<group>.<name>`` and their registered backends
    (torch / torch_compile / jit / aot / triton / aiter / ...);
  * target import paths (``module:attr``) for downstream ISA extraction;
  * per-backend device capabilities (which backends are HIP-eligible);
  * a cross-check / hint table for the framework ops already discovered by
    ``sglang_exec_probe`` / ``isa_path_pack``.

Note: the registry is a *metadata inventory*, not device code. Core DeepSeek-R1 compute
(AITER CK GEMM / MLA / FMoE) is called directly and is not registered here; the registry
mainly covers glue/quant/topk/sampling/kvcache/speculative ops.

CLI:
  python3 -m modules.framework_graph.src.kernel_registry_probe \\
      --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \\
      --isa-json runs/dryrun_pack_ep8_mi300x/isa_path/isa_path.json \\
      --out runs/dryrun_pack_ep8_mi300x/sglang_kernels_registry.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

SCHEMA = "sglang_kernels_registry.v1"

# Metadata-only probe executed inside the container. Must not import torch/aiter.
_PROBE_CODE = r"""
import json, time
t0 = time.time()
out = {"ok": False}
try:
    import sglang
    try:
        import importlib.metadata as _md
        out["sglang_version"] = _md.version("sglang")
    except Exception:
        out["sglang_version"] = getattr(sglang, "__version__", "") or ""
    import sglang.kernels.ops  # registers metadata only
    from sglang.kernels.registry import registry
    specs = []
    for s in registry.all_specs():
        caps = []
        for c in (s.capabilities or []):
            dev = getattr(c, "device", None)
            caps.append({
                "device": getattr(dev, "value", str(dev)),
                "min_cuda_arch": list(getattr(c, "min_cuda_arch", None) or []),
                "max_cuda_arch": list(getattr(c, "max_cuda_arch", None) or []),
            })
        fs = getattr(s, "format_signature", None)
        specs.append({
            "op": s.op,
            "group": s.group,
            "name": s.name,
            "backend": getattr(s.backend, "value", str(s.backend)),
            "target": s.target,
            "caps": caps,
            "dtypes": list(getattr(fs, "supported_dtypes", ()) or ()) if fs else [],
            "desc": (s.description or "")[:140],
        })
    ops = registry.ops()
    out["n_ops"] = len(ops)
    out["n_specs"] = len(specs)
    out["ops"] = ops
    out["specs"] = specs
    out["elapsed_s"] = round(time.time() - t0, 2)
    out["ok"] = True
except Exception as e:
    import traceback
    out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["tb"] = traceback.format_exc()[-800:]
print("REGISTRY_JSON_BEGIN")
print(json.dumps(out, ensure_ascii=False))
print("REGISTRY_JSON_END")
"""

# Explicit op-name -> registry op-id hints for the DeepSeek-R1 execution path.
# Only hints: the registry tells which implementations exist; ISA extraction still binds
# the actual compiled symbol / ELF.
DEEPSEEK_REGISTRY_HINTS = {
    "input_rmsnorm_fp8_quant": ["layernorm.rmsnorm", "quantization.per_token_group_quant_8bit"],
    "post_attn_rmsnorm_fp8_quant": ["layernorm.rmsnorm", "quantization.per_token_group_quant_8bit"],
    "mtp_eh_norm": ["layernorm.rmsnorm"],
    "rope_and_kv_append": ["attention.mla_quantize_and_rope_for_fp8", "kvcache.reshape_and_cache_flash"],
    "moe_align_block_size": ["moe.moe_align_block_size"],
    "sampler_verify": ["speculative.verify_tree_greedy_kernel_triton"],
    "mori_dispatch_fp8_quant": [
        "quantization.per_token_group_quant_8bit",
        "quantization.sgl_per_token_group_quant_8bit",
    ],
    # No direct registry entry (direct AITER / sgl_kernel calls or MoRI comm):
    "moe_layout_copy": [],
    "rope_and_kv_append": [],
    "aiter_topk_softmax": [],
    "mori_ep_dispatch_a2a": [],
    "mori_ep_combine_a2a": [],
    "attn_silu_quant": ["activation.silu_and_mul"],
}

# Keyword fallback for ops not listed above (conservative: needs a unique registry name token).
_KEYWORD_RULES = [
    ("rmsnorm", ["layernorm.rmsnorm"]),
    ("moe_align", ["moe.moe_align_block_size"]),
    ("topk_softmax", ["moe.topk_softmax"]),
    ("topk", ["moe.topk_softmax"]),
    ("silu", ["activation.silu_and_mul"]),
    ("gelu", ["activation.gelu_and_mul"]),
]


def probe_sglang_kernels(image: str, timeout: int = 120) -> dict:
    """Run the metadata-only registry probe in ``image`` (CPU-only, no GPU required)."""
    if not image:
        return {"ok": False, "error": "no image given"}
    cmd = [
        "docker", "run", "--rm",
        "-e", "HIP_VISIBLE_DEVICES=",
        "-e", "CUDA_VISIBLE_DEVICES=",
        "--entrypoint", "python3", image, "-c", _PROBE_CODE,
    ]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    txt = p.stdout or ""
    if "REGISTRY_JSON_BEGIN" in txt and "REGISTRY_JSON_END" in txt:
        body = txt.split("REGISTRY_JSON_BEGIN", 1)[1].split("REGISTRY_JSON_END", 1)[0].strip()
        try:
            data = json.loads(body)
        except Exception as exc:
            return {"ok": False, "error": f"json parse failed: {exc}; stderr={p.stderr[-300:]}"}
        data["probe_elapsed_s"] = round(time.time() - t0, 2)
        return data
    return {
        "ok": False,
        "error": f"registry probe produced no JSON (rc={p.returncode}): {(p.stderr or p.stdout)[-400:]}",
    }


def _hip_specs(spec: dict) -> list:
    """Filter specs to those usable on HIP (empty caps = unrestricted)."""
    out = []
    for s in spec.get("specs", []):
        caps = s.get("caps") or []
        if not caps or any(c.get("device") == "hip" for c in caps):
            out.append(s)
    return out


def build_inventory(data: dict) -> dict:
    """Derive compact summaries (HIP view, backend/group counts) from raw probe output."""
    specs = data.get("specs", [])
    hip = _hip_specs(data)
    by_group, hip_by_group, by_backend, hip_by_backend = {}, {}, {}, {}
    for s in specs:
        by_group[s["group"]] = by_group.get(s["group"], 0) + 1
        by_backend[s["backend"]] = by_backend.get(s["backend"], 0) + 1
    for s in hip:
        hip_by_group[s["group"]] = hip_by_group.get(s["group"], 0) + 1
        hip_by_backend[s["backend"]] = hip_by_backend.get(s["backend"], 0) + 1
    hip_view = {}
    for s in hip:
        hip_view.setdefault(s["op"], []).append({
            "backend": s["backend"], "target": s["target"],
            "dtypes": s.get("dtypes") or [], "caps": [c.get("device") for c in s.get("caps") or []],
        })
    return {
        "schema": SCHEMA,
        "ok": bool(data.get("ok")),
        "sglang_version": data.get("sglang_version", ""),
        "n_ops": len(data.get("ops", [])) or data.get("n_ops", 0),
        "n_specs": len(specs),
        "hip_n_ops": len(hip_view),
        "by_group": by_group,
        "hip_by_group": hip_by_group,
        "by_backend": by_backend,
        "hip_by_backend": hip_by_backend,
        "hip": hip_view,
        "specs": specs,
        "ops": data.get("ops", []),
        "elapsed_s": data.get("elapsed_s"),
        "probe_elapsed_s": data.get("probe_elapsed_s"),
        "error": data.get("error"),
    }


def annotate_ops(inv: dict, op_names: list) -> dict:
    """Map framework op names to likely registry op ids + HIP-eligible backend details."""
    hip = inv.get("hip", {})
    out = {}
    for name in op_names:
        hits = DEEPSEEK_REGISTRY_HINTS.get(name)
        source = "explicit"
        if hits is None:
            hits = []
            low = name.lower()
            for kw, cands in _KEYWORD_RULES:
                if kw in low:
                    hits = cands
                    source = "keyword"
                    break
            else:
                source = "none"
        entries = []
        for op in hits:
            if op in hip:
                entries.append({
                    "op": op, "found": True,
                    "hip_backends": [x["backend"] for x in hip[op]],
                    "targets": [x["target"] for x in hip[op]],
                })
            else:
                entries.append({"op": op, "found": False, "hip_backends": [], "targets": [],
                                "note": "not registered / not HIP-eligible"})
        out[name] = {"source": source, "registry_ops": hits, "entries": entries}
    return out


def summarize(inv: dict, annotations: dict | None = None) -> dict:
    ann = annotations or {}
    matched = sum(1 for v in ann.values()
                  if any(e.get("found") for e in v.get("entries", [])))
    with_hip = sum(1 for v in ann.values() if any(e.get("hip_backends") for e in v.get("entries", [])))
    return {
        "file": "sglang_kernels_registry.json",
        "sglang_version": inv.get("sglang_version"),
        "n_ops": inv.get("n_ops"),
        "n_specs": inv.get("n_specs"),
        "hip_n_ops": inv.get("hip_n_ops"),
        "by_group": inv.get("by_group", {}),
        "hip_by_group": inv.get("hip_by_group", {}),
        "hip_by_backend": inv.get("hip_by_backend", {}),
        "annotated_ops": len(ann),
        "annotated_with_registry_op": matched,
        "annotated_with_hip_backend": with_hip,
        "annotations": ann,
        "note": "metadata-only inventory (no ELF); core AITER CK GEMM/MLA/FMoE are not registered here",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Enumerate SGLang unified kernel registry (CPU-only)")
    ap.add_argument("--image", required=True, help="framework docker image (e.g. lmsysorg/sglang-rocm:...)")
    ap.add_argument("--out", default="", help="write full inventory + annotations JSON")
    ap.add_argument("--isa-json", default="", help="optional isa_path.json to annotate framework ops")
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args(argv)

    data = probe_sglang_kernels(args.image, timeout=args.timeout)
    inv = build_inventory(data)
    if not inv.get("ok"):
        print("FAILED:", inv.get("error"))
        return 1
    names = []
    if args.isa_json and os.path.exists(args.isa_json):
        with open(args.isa_json, encoding="utf-8") as f:
            isa = json.load(f)
        names = [e.get("name") for e in (isa.get("framework_ops") or [])
                 + (isa.get("aux_kernels") or []) if e.get("name")]
    ann = annotate_ops(inv, names)
    if args.out:
        inv["annotations"] = ann
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(inv, f, ensure_ascii=False, indent=1)
    print(json.dumps({
        "ok": True,
        "sglang_version": inv["sglang_version"],
        "n_ops": inv["n_ops"], "n_specs": inv["n_specs"], "hip_n_ops": inv["hip_n_ops"],
        "hip_by_backend": inv["hip_by_backend"],
        "annotated": len(ann),
        "matched": sum(1 for v in ann.values() if v.get("registry_ops")),
        "out": args.out,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
