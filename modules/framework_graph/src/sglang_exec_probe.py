#!/usr/bin/env python3
"""
sglang_exec_probe.py — Zero-GPU DeepSeek-R1 execution introspector for SGLang images.

Goal: extract as much *simulation-relevant* execution information as possible from a
SGLang Docker image (or an extracted `sglang/srt` source tree) WITHOUT a GPU, and emit it
in the vocabulary consumed by the HeteroSim-GPU layers:

  L4 (serving)  reads `framework_profile`: hip_graph_mode, hip_graph_buckets,
                disable_cuda_graph_padding, spec_draft_graph_enabled, spec_*, fused_decode_mla, ...
                and walks `execution_graph.{dense,moe}_layer_ops` by `op_type` + `params`.
  L3 (framework) owns `framework_profile` + `execution_graph` (this probe refines profile fields
                with facts derived from the real SGLang source).
  L2 (kernel_isa) consumes the per-op `co_role` / `params` / `bound_co`.
  L1 (microarch) consumes `.htr` traces generated from those `.co` roles.

What is extracted (all from SGLang 0.5.19-rocm700-mi30x source, static AST/regex, no GPU):
  1. DeepSeek model classes & forward call order  (models/deepseek_v2.py, models/deepseek_nextn.py)
  2. Operator/kernel inventory actually referenced in the DeepSeek path (sgl_kernel / aiter / torch ops)
  3. torch.compile mechanism & effective state (compilation/*.py, decode_full patch_model, tc_piecewise)
  4. CUDA/HIP graph config: per-phase backend defaults, incompatibility rules, effective state for the
     given launch flags (SGLang 0.5.19 Phase/Backend CudaGraphConfig), exact decode capture buckets
  5. speculative decoding (NEXTN/MTP) draft model & graph facts
  6. `sim_overrides`: fields to write back into framework_profile so L4 sees what SGLang will really do

Honesty: this is static extraction + CPU-safe probe.  Anything that needs device execution
(kernel durations, ATT hit counts, real addresses) is listed under `gaps`.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCHEMA = "hsim.deepseek_exec_info.v1"

_GPU_MEM_GB = {"mi300x": 192, "mi325x": 256, "mi350x": 288, "mi355x": 288}


# ---------------------------------------------------------------------------
# 0. Source tree acquisition
# ---------------------------------------------------------------------------
_DOCKER_SRT_CANDIDATES = (
    "/sgl-workspace/sglang/python/sglang/srt",
    "/opt/venv/lib/python3.10/site-packages/sglang/srt",
    "/usr/local/lib/python3.10/dist-packages/sglang/srt",
    "/usr/local/lib/python3.12/dist-packages/sglang/srt",
)


def copy_srt_tree_from_docker(image, dest_root=None):
    """Copy the image's `sglang/srt` source tree to a temp dir. Returns (root_dir, srt_dir)."""
    root = dest_root or tempfile.mkdtemp(prefix="hsim_sgl_srt_")
    srt_dir = ""
    if dest_root and os.path.isdir(os.path.join(dest_root, "srt")):
        return root, os.path.join(dest_root, "srt")
    cid = subprocess.check_output(["docker", "create", image], text=True).strip()
    try:
        for cpath in _DOCKER_SRT_CANDIDATES:
            r = subprocess.run(["docker", "cp", f"{cid}:{cpath}", os.path.join(root, "srt")],
                               capture_output=True, text=True)
            if r.returncode == 0 and os.path.isdir(os.path.join(root, "srt")):
                srt_dir = os.path.join(root, "srt")
                break
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    if not srt_dir:
        raise RuntimeError(f"could not locate sglang/srt inside image {image!r}")
    return root, srt_dir


# ---------------------------------------------------------------------------
# 1. AST helpers: classes, forward call order, submodule tables
# ---------------------------------------------------------------------------
class _Src:
    def __init__(self, srt_dir):
        self.srt = srt_dir
        self._cache = {}

    def path(self, rel):
        return os.path.join(self.srt, rel)

    def text(self, rel):
        if rel not in self._cache:
            try:
                with open(self.path(rel), "r", encoding="utf-8", errors="ignore") as f:
                    self._cache[rel] = f.read()
            except OSError:
                self._cache[rel] = ""
        return self._cache[rel]

    def tree(self, rel):
        t = self._cache.get(("tree", rel))
        if t is None:
            try:
                t = ast.parse(self.text(rel))
            except SyntaxError:
                t = None
            self._cache[("tree", rel)] = t
        return t

    def classes(self, rel):
        t = self.tree(rel)
        out = {}
        if t is None:
            return out
        for node in t.body:
            if isinstance(node, ast.ClassDef):
                out[node.name] = node
        return out


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        b = _dotted(node.value)
        return f"{b}.{node.attr}" if b else node.attr
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    if isinstance(node, ast.Subscript):
        return _dotted(node.value)
    return ""


_NOISE_CALLS = {
    "len", "int", "float", "bool", "str", "list", "dict", "set", "tuple", "min", "max", "sum",
    "range", "enumerate", "zip", "sorted", "isinstance", "issubclass", "hasattr", "getattr",
    "setattr", "super", "print", "type", "abs", "round", "any", "all", "next", "iter", "repr",
    "__import__", "id",
}


def _func_calls(fn):
    """All Call nodes in source order -> [{call, line}]. Keeps dotted calls + known root calls."""
    calls = []
    for n in sorted((x for x in ast.walk(fn) if isinstance(x, ast.Call)),
                    key=lambda x: (getattr(x, "lineno", 0), getattr(x, "col_offset", 0))):
        d = _dotted(n.func)
        if not d:
            continue
        root = d.split(".")[0]
        if "." not in d and d in _NOISE_CALLS:
            continue
        calls.append({"call": d, "line": int(getattr(n, "lineno", 0))})
    return calls


def _key_calls(calls):
    """Keep calls that represent framework submodule / kernel / torch-op invocations."""
    keep = []
    for c in calls:
        d = c["call"]
        if d.startswith("self.") or d.split(".")[0] in ("torch", "F", "aiter", "sgl_kernel", "triton",
                                                         "flash_attn", "tilelang", "torch.ops") \
                or d.startswith("torch.ops"):
            keep.append(c)
    return keep


def _init_attr_assigns(fn):
    """`self.<attr> = <something>` inside __init__ -> {attr: rhs_dotted}."""
    out = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            d = _dotted(n.value)
            for t in n.targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    out.setdefault(t.attr, d)
    return out


_PLAN_METHODS = [
    ("DeepseekV2ForCausalLM", ["forward"]),
    ("DeepseekV2Model", ["forward"]),
    ("DeepseekV2DecoderLayer", ["forward"]),
    ("DeepseekV2AttentionMLA", ["forward", "forward_prepare", "forward_core"]),
    ("DeepseekV2MoE", ["forward", "forward_normal", "forward_deepep"]),
    ("DeepseekV2MLP", ["forward"]),
    ("MoEGate", ["forward"]),
    ("DeepseekModelNextN", ["forward"]),
    ("DeepseekV3ForCausalLMNextN", ["forward"]),
]


def extract_model_structure(src: _Src, model="deepseek-r1-671b"):
    rel = "models/deepseek_v2.py"
    rel_nextn = "models/deepseek_nextn.py"
    cls_v2 = src.classes(rel)
    cls_nextn = src.classes(rel_nextn)
    if not cls_v2:
        return {"available": False, "reason": f"{rel} not found under srt tree"}

    classes_out = {}
    for name, node in cls_v2.items():
        methods = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(item.name)
        classes_out[name] = {
            "bases": [_dotted(b) for b in node.bases],
            "line": int(node.lineno),
            "methods": methods,
            "doc": (ast.get_docstring(node) or "").split("\n")[0][:120],
        }
    for name, node in cls_nextn.items():
        classes_out[f"{name}[nextn]"] = {
            "bases": [_dotted(b) for b in node.bases],
            "line": int(node.lineno),
            "methods": [i.name for i in node.body if isinstance(i, (ast.FunctionDef, ast.AsyncFunctionDef))],
            "doc": (ast.get_docstring(node) or "").split("\n")[0][:120],
        }

    # Submodule tables from __init__ (used to know projected GEMMs / MoE parts / norms)
    submodules = {}
    for cname in ("DeepseekV2DecoderLayer", "DeepseekV2AttentionMLA", "DeepseekV2MoE", "MoEGate",
                  "DeepseekV2MLP", "DeepseekV2Model", "DeepseekV2ForCausalLM"):
        node = cls_v2.get(cname)
        if node is None:
            continue
        init = next((i for i in node.body if isinstance(i, ast.FunctionDef) and i.name == "__init__"), None)
        if init is not None:
            submodules[cname] = _init_attr_assigns(init)

    # Forward call plans (source-ordered key calls) for the DeepSeek-R1 path
    plans = {}
    for cname, mnames in _PLAN_METHODS:
        node = cls_v2.get(cname) or cls_nextn.get(cname)
        if node is None:
            continue
        for m in mnames:
            fn = next((i for i in node.body if isinstance(i, ast.FunctionDef) and i.name == m), None)
            if fn is not None:
                plans[f"{cname}.{m}"] = _key_calls(_func_calls(fn))

    # Architecture dispatch: which class serves DeepSeek-R1 in this SGLang version
    model_class = "DeepseekV3ForCausalLM" if "DeepseekV3ForCausalLM" in cls_v2 else "DeepseekV2ForCausalLM"
    if model_class == "DeepseekV3ForCausalLM":
        # DeepseekV3ForCausalLM is a thin subclass of DeepseekV2ForCausalLM in deepseek_v2.py
        model_class_bases = classes_out.get(model_class, {}).get("bases", [])
    else:
        model_class_bases = classes_out.get(model_class, {}).get("bases", [])

    return {
        "available": True,
        "files": {"model": "models/deepseek_v2.py", "nextn": "models/deepseek_nextn.py"},
        "model_class": model_class,
        "model_class_bases": model_class_bases,
        "classes": classes_out,
        "submodules": submodules,
        "forward_plans": plans,
    }


# ---------------------------------------------------------------------------
# 2. Kernel / operator inventory (custom + torch) referenced by the DeepSeek path
# ---------------------------------------------------------------------------
_DEEPSEEK_SCAN_GLOBS = [
    "models/deepseek_v2.py",
    "models/deepseek_nextn.py",
    "models/deepseek_common/attention_forward_methods/*.py",
    "models/deepseek_common/*.py",
    "layers/attention/aiter_backend.py",
    "layers/attention/aiter_mla_gluon.py",
    "layers/attention/aiter_utils.py",
    "layers/moe/fused_moe_triton/*.py",
    "layers/moe/topk.py",
    "layers/moe/__init__.py",
    "layers/layernorm.py",
    "layers/activation.py",
    "layers/rotary_embedding.py",
]

_RE_SGLKERNEL_OP = re.compile(r"torch\.ops\.sgl_kernel\.([A-Za-z0-9_]+)")
_RE_TORCHOPS = re.compile(r"torch\.ops\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)")
_RE_AITER_CALL = re.compile(r"\baiter\.([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*)\s*\(")
_RE_FROM_IMPORT = re.compile(r"^[ \t]*from\s+(aiter[A-Za-z0-9_.]*|sgl_kernel|flash_attn)\s+import\s+([^\n#(]+)", re.MULTILINE)
_RE_TORCH_FUNC = re.compile(r"\b(?:torch\.nn\.functional|\bF)\.([a-z_][a-z0-9_]*)\s*\(")
_RE_TORCH_OP = re.compile(r"\btorch\.(mm|bmm|matmul|addmm|linear|rms_norm|softmax|topk|argmax|einsum)\s*\(")


def _classify_op(name):
    n = name.lower()
    table = [
        ("moe", ("fmoe", "moe_align", "moe_sort", "moe_sum", "fused_moe", "moe")),
        ("topk", ("topk", "top_k", "grouped_topk", "biased_grouped_topk")),
        ("attention", ("mla", "fmha", "paged_attn", "flash_attn", "paged_attention", "dsa", "attention")),
        ("comm", ("allreduce", "all_reduce", "reduce_scatter", "all_gather", "allgather", "all_to_all", "alltoall",
                  "dispatch", "combine", "mori", "nccl")),
        ("norm", ("rmsnorm", "rms_norm", "layernorm", "layer_norm", "norm")),
        ("rope", ("rope", "rotary")),
        ("quant", ("quant", "fp8", "fp4", "w8a8", "a8w8", "int8", "int4", "blockscale", "scale")),
        ("gemm", ("gemm", "matmul", "linear", "bmm")),
    ]
    for cat, kws in table:
        if any(k in n for k in kws):
            return cat
    return "other"


def extract_kernel_inventory(src: _Src):
    files = []
    for pat in _DEEPSEEK_SCAN_GLOBS:
        files.extend(sorted(glob.glob(src.path(pat))))
    files = [f for f in dict.fromkeys(files) if os.path.isfile(f)]
    ops = {}

    def _rec(name, kind, rel, lineno):
        key = f"{kind}:{name}"
        rec = ops.setdefault(key, {"name": name, "kind": kind, "category": _classify_op(name), "sites": []})
        site = f"{os.path.relpath(rel, src.srt).replace(os.sep, '/')}:{lineno}"
        if site not in rec["sites"] and len(rec["sites"]) < 4:
            rec["sites"].append(site)

    for f in files:
        try:
            txt = src.text(os.path.relpath(f, src.srt).replace(os.sep, "/"))
        except Exception:
            continue
        for m in _RE_SGLKERNEL_OP.finditer(txt):
            _rec("sgl_kernel." + m.group(1), "custom", f, txt.count("\n", 0, m.start()) + 1)
        for m in _RE_TORCHOPS.finditer(txt):
            if m.group(1) == "sgl_kernel":
                continue
            _rec(f"{m.group(1)}.{m.group(2)}", "torch_op", f, txt.count("\n", 0, m.start()) + 1)
        for m in _RE_AITER_CALL.finditer(txt):
            _rec("aiter." + m.group(1), "custom", f, txt.count("\n", 0, m.start()) + 1)
        for m in _RE_TORCH_FUNC.finditer(txt):
            _rec("F." + m.group(1), "torch", f, txt.count("\n", 0, m.start()) + 1)
        for m in _RE_TORCH_OP.finditer(txt):
            _rec("torch." + m.group(1), "torch", f, txt.count("\n", 0, m.start()) + 1)
        for m in _RE_FROM_IMPORT.finditer(txt):
            mod, names = m.group(1), m.group(2)
            for nm in [x.strip() for x in names.replace("(", " ").split(",") if x.strip()]:
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nm) and nm not in ("*", "as"):
                    _rec(f"{mod}.{nm}".replace("aiter.ops.", "aiter."), "import", f,
                         txt.count("\n", 0, m.start()) + 1)

    by_cat = {}
    for rec in ops.values():
        by_cat.setdefault(rec["category"], []).append(rec["name"])
    return {
        "scanned_files": len(files),
        "ops": sorted(ops.values(), key=lambda r: (r["category"], r["name"])),
        "by_category": {k: sorted(set(v)) for k, v in sorted(by_cat.items())},
    }


# ---------------------------------------------------------------------------
# 3. torch.compile
# ---------------------------------------------------------------------------
_DEFAULT_COMPILE_MODE = "max-autotune-no-cudagraphs"


def extract_torch_compile(src: _Src, profile, sa_defaults, launch_cmd):
    sa_defaults = sa_defaults or {}
    deco = src.text("compilation/torch_compile_decoration.py")
    compile_py = src.text("compilation/compile.py")
    piecewise = src.text("model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py")
    m_mode = re.search(r'SGLANG_TORCH_COMPILE_MODE"\s*,\s*"([^"]+)"', deco)
    mode_default = m_mode.group(1) if m_mode else _DEFAULT_COMPILE_MODE

    # effective switch for this launch
    cmd = launch_cmd or ""
    enabled = bool(sa_defaults.get("enable_torch_compile", False))
    reason = "ServerArgs default enable_torch_compile=False"
    if "--enable-torch-compile" in cmd or re.search(r"SGLANG_ENABLE_TORCH_COMPILE\s*=\s*[\"']?(1|true|True)", cmd):
        enabled, reason = True, "enabled by launch command"
    elif profile and profile.get("enable_torch_compile"):
        enabled, reason = True, "enabled in extracted framework profile"

    # split ops registered in the DeepSeek attention path
    split_ops = []
    for rel in ("models/deepseek_common/attention_forward_methods/forward_mla.py",
                "layers/radix_attention.py"):
        t = src.tree(rel)
        if t is None:
            continue
        for node in ast.walk(t):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = [ast.unparse(d) if hasattr(ast, "unparse") else "" for d in node.decorator_list]
                if any("register_split_op" in d for d in decs):
                    split_ops.append(f"{rel}:{node.name}")

    return {
        "effective": {"enabled": enabled, "reason": reason},
        "server_args_defaults": {
            "enable_torch_compile": bool(sa_defaults.get("enable_torch_compile", False)),
            "enable_torch_compile_debug_mode": bool(sa_defaults.get("enable_torch_compile_debug_mode", False)),
            "torch_compile_max_bs": int(sa_defaults.get("torch_compile_max_bs", 32) or 32),
        },
        "env_defaults": {
            "SGLANG_TORCH_COMPILE_MODE": mode_default,
            "SGLANG_TORCH_DYNAMIC_SHAPE": False,
        },
        "mechanisms": {
            "decode_full_path": {
                "file": "compilation/torch_compile_decoration.py",
                "api": "patch_model(model, enable_compile, num_tokens, tp_group)",
                "what_is_compiled": "torch.compile(torch.no_grad()(model.forward), mode=$SGLANG_TORCH_COMPILE_MODE, dynamic=...)",
                "applied_in": "model_executor/runner/decode_cuda_graph_runner.py (DecodeCudaGraphRunner capture loop)",
                "condition": "enable_torch_compile and decode graph backend == full (batch within torch_compile_max_bs compile buckets)",
            },
            "prefill_piecewise_path": {
                "file": "model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py",
                "api": "install_torch_compiled(...) on language_model.model.forward",
                "compiler_knob": "cuda_graph_config.prefill.tc_compiler (default 'eager' i.e. no inductor compile)",
                "compile_module": "compilation/compile.py:install_torch_compiled -> torch.compile(...)",
            },
            "inductor_dynamo_flags": [
                "torch._inductor.config.coordinate_descent_tuning = True",
                "torch._inductor.config.triton.unique_kernel_names = True",
                "torch._inductor.config.fx_graph_cache = True",
                "torch._dynamo.config.accumulated_cache_size_limit = 1024",
            ],
            "inductor_combo_kernels_when_compiler_inductor": True,
            "split_ops_in_deepseek_attn_path": split_ops,
        },
        "source_found": {"torch_compile_decoration.py": bool(deco), "compile.py": bool(compile_py),
                         "tc_piecewise_cuda_graph_backend.py": bool(piecewise)},
    }


# ---------------------------------------------------------------------------
# 4. CUDA/HIP graph (SGLang 0.5.19 CudaGraphConfig: Phase decode/prefill x Backend)
# ---------------------------------------------------------------------------
def generate_decode_cuda_graph_batch_sizes(max_bs, speculative=True, disable_padding=False):
    """Mirror of arg_groups/cuda_graph_hook.py:generate_decode_cuda_graph_batch_sizes (sglang 0.5.19)."""
    max_bs = int(max_bs)
    if disable_padding:
        bs = list(range(1, max_bs + 1))
    elif not speculative:
        bs = ([1, 2, 4, 8, 12] + list(range(16, 257, 8)) + list(range(272, 512, 16))
              + list(range(512, max_bs + 1, 32)))
    else:
        bs = (list(range(1, 9, 1)) + list(range(10, 33, 2)) + list(range(40, 65, 4))
              + list(range(72, 257, 8)) + list(range(272, max_bs + 1, 16)))
    bs = [b for b in bs if b <= max_bs]
    if max_bs not in bs:
        bs.append(max_bs)
    return bs


def generate_prefill_cuda_graph_batch_sizes(max_bs):
    """Mirror of arg_groups/cuda_graph_hook.py:generate_prefill_cuda_graph_batch_sizes (sglang 0.5.19)."""
    max_bs = int(max_bs)
    bs = (list(range(4, 33, 4)) + list(range(48, 257, 16)) + list(range(288, 513, 32))
          + list(range(576, 1024 + 1, 64)) + list(range(1280, 4096 + 1, 256))
          + list(range(4608, max_bs + 1, 512)))
    return [s for s in bs if s <= max_bs]


def extract_cuda_graph(src: _Src, profile, sa_defaults, launch_cmd, gpu="mi300x"):
    profile = profile or {}
    sa = sa_defaults or {}
    hook_txt = src.text("arg_groups/cuda_graph_hook.py")
    mem_txt = src.text("arg_groups/memory_hook.py")
    cgc_txt = src.text("model_executor/cuda_graph_config.py")
    cmd = launch_cmd or ""

    # --- defaults on this platform -----------------------------------------
    # cuda_graph_config.py: decode default = Backend.FULL; prefill default = BREAKABLE on CUDA else TC_PIECEWISE.
    # This image is a ROCm/HIP build -> prefill default tc_piecewise.
    platform_is_hip = True
    default_decode_backend = "full"
    default_prefill_backend = "tc_piecewise"

    def _launch_flag(name):
        return bool(re.search(r"(?:^|\s)" + re.escape(name) + r"(?:\s|$|=)", cmd))

    # Signal precedence: explicit launch flag > profile value that was actually extracted
    # (provenance != "framework_default") > ServerArgs default from the CPU probe.
    # This keeps the probe immune to the standardized profile's framework_default bias
    # (e.g. framework_profile defaults moe_a2a_backend to "mori" even for a TP8 launch
    #  that never passed --moe-a2a-backend, where SGLang really uses "none").
    def _signal(key, flag=None, sa_key=None, default=None):
        if flag:
            m = re.search(re.escape(flag) + r"(?:[=\s]+([A-Za-z0-9_]+))?", cmd)
            if m and (m.group(0).strip() == flag or m.group(1)):
                if m.group(1) is None:
                    return True
                return m.group(1)
        prov = (profile.get("feature_provenance") or {}).get(key)
        if prov not in (None, "framework_default") and profile.get(key) is not None:
            return profile.get(key)
        if sa_key and sa_key in sa:
            return sa[sa_key]
        if profile.get(key) is not None and prov != "framework_default":
            return profile.get(key)
        return default

    enable_dp_attention = bool(
        profile.get("enable_dp_attention", False) or _launch_flag("--enable-dp-attention")
    )
    a2a_raw = _signal("moe_a2a_backend", flag="--moe-a2a-backend", sa_key="moe_a2a_backend", default="none")
    a2a = str(a2a_raw or "none").lower()
    enable_torch_compile = bool(sa.get("enable_torch_compile", False)) or _launch_flag("--enable-torch-compile")
    pp_size = 1
    m_pp = re.search(r"--pp-size[=\s]+(\d+)", cmd)
    if m_pp:
        pp_size = int(m_pp.group(1))
    disable_decode_graph = bool(sa.get("disable_cuda_graph", False)) or bool(sa.get("disable_decode_cuda_graph", False)) \
        or _launch_flag("--disable-cuda-graph") or _launch_flag("--disable-decode-cuda-graph")
    disable_prefill_graph = bool(sa.get("disable_prefill_cuda_graph", False)) or _launch_flag("--disable-prefill-cuda-graph")
    disable_padding = bool(sa.get("disable_cuda_graph_padding", False)) or _launch_flag("--disable-cuda-graph-padding")
    eplb_raw = _signal("eplb_enabled", flag="--enable-eplb", sa_key="enable_eplb", default=False)
    eplb = bool(eplb_raw)

    # --- prefill backend compatibility (disable_tc_piecewise_cudagraph_if_incompatible) ---
    # Ordered rules mirrored from arg_groups/cuda_graph_hook.py (sglang 0.5.19). Only rules whose
    # inputs are known statically are evaluated; others are reported as not_evaluated.
    rules = [
        ("model-arch blacklist", None),  # needs ModelConfig.is_piecewise_cuda_graph_disabled_model
        ("DP attention", enable_dp_attention),
        ("full torch.compile mode", enable_torch_compile),
        ("pipeline parallelism (pp_size > 1)", pp_size > 1),
        ("non-CUDA hardware (HIP/NPU/CPU/MPS/XPU)", platform_is_hip),
        ("OOT platform without piecewise support", None),
        ("MoE A2A backend", a2a not in ("none", "")),
        ("LoRA", False),
        ("multimodal model", None),
        ("GGUF quantization", None),
        ("DLLM (diffusion LLM)", False),
        ("CPU offload / hierarchical cache", False),
        ("deterministic inference", False),
        ("PD disaggregation", False),
        ("symmetric memory", False),
        ("expert distribution recorder", eplb),
        ("context parallel (attn_cp_size > 1)", False),
        ("CUDA graph debug mode", bool(sa.get("debug_cuda_graph", False))),
        ("decode context parallel (dcp_size > 1)", False),
    ]
    prefill_disable_rule = None
    for name, val in rules:
        if val is True:
            prefill_disable_rule = name
            break

    if disable_prefill_graph:
        prefill_backend_eff, prefill_reason = "disabled", "explicit --disable-prefill-cuda-graph / ServerArgs.disable_prefill_cuda_graph"
    elif prefill_disable_rule:
        prefill_backend_eff, prefill_reason = "disabled", f"auto-disabled by rule: {prefill_disable_rule}"
    elif default_prefill_backend == "WILL_NOT_HAPPEN":
        prefill_backend_eff, prefill_reason = "disabled", ""
    else:
        prefill_backend_eff, prefill_reason = default_prefill_backend, "default (no disabling rule matched)"

    if disable_decode_graph:
        decode_backend_eff, decode_reason = "disabled", "explicit --disable-cuda-graph / ServerArgs.disable_cuda_graph"
    else:
        decode_backend_eff, decode_reason = default_decode_backend, "default (Backend.FULL); no disable rule applies"

    # --- bucket sizes -------------------------------------------------------
    gpu_mem_gb = _GPU_MEM_GB.get(str(gpu).lower(), 192)
    # memory_hook.handle_gpu_memory_settings: gpu_mem >= 160 GiB -> decode max_bs = 512 (B200/MI300 class)
    decode_max_bs = sa.get("cuda_graph_max_bs_decode")
    decode_max_bs_src = "ServerArgs.cuda_graph_max_bs_decode"
    if decode_max_bs is None:
        m = re.search(r"--cuda-graph-max-bs-decode[=\s]+(\d+)", cmd)
        if m:
            decode_max_bs, decode_max_bs_src = int(m.group(1)), "launch flag"
        else:
            decode_max_bs = 512 if gpu_mem_gb >= 160 else (256 if gpu_mem_gb >= 90 else (160 if gpu_mem_gb >= 60 else 8))
            decode_max_bs_src = f"memory_hook.handle_gpu_memory_settings (gpu_mem={gpu_mem_gb} GiB -> {decode_max_bs})"
    spec_algo = str(profile.get("spec_algorithm") or "none").lower()
    speculative = spec_algo not in ("none", "")
    decode_buckets = generate_decode_cuda_graph_batch_sizes(decode_max_bs, speculative=speculative,
                                                            disable_padding=disable_padding)

    # Runtime filter applied by model_executor/runner/base_cuda_graph_runner.py:get_batch_sizes_to_capture:
    #   capture_bs = [bs for bs in decode.bs if bs * alignment_width % alignment == 0 and bs <= num_max_requests]
    # alignment = get_cuda_graph_batch_size_alignment():
    #   (tbo ? *2) * (require_gathered_buffer() ? attn_tp_size : 1) aligned with attn_cp_size.
    # With DP attention attn_tp_size == 1; for TP-only dense-MoE-a2a=false configs attn_tp_gather is off ->
    # alignment stays 1.  num_max_requests = req_to_token_pool.size (GPU memory profiling -> runtime only).
    attn_tp_size = int(profile.get("attn_tp_size", 1) or 1)
    tp_size = int(profile.get("tp_size", 1) or 1)
    dp_size = int(profile.get("dp_size", 1) or 1)
    if attn_tp_size <= 1:
        m_tp = re.search(r"--tp-size[=\s]+(\d+)", cmd)
        m_dp = re.search(r"--dp-size[=\s]+(\d+)", cmd)
        if m_tp:
            tp_size = int(m_tp.group(1))
        if m_dp:
            dp_size = int(m_dp.group(1))
        attn_tp_size = max(1, tp_size // dp_size) if enable_dp_attention else max(1, tp_size)
    attn_cp_size = int(profile.get("attn_cp_size", 1) or 1)
    tbo = bool(profile.get("tbo_enabled", False))
    # Mirror utils/common.py: require_mlp_tp_gather()/require_attn_tp_gather()/require_gathered_buffer()
    # (moe_dense_tp_size is None in our configs; dp attention => mlp gather path).
    _a2a_or_dense_set = a2a not in ("none", "") or bool(profile.get("moe_dense_tp_size"))
    mlp_gather = bool(enable_dp_attention)
    attn_gather = (_a2a_or_dense_set and ((dp_size < tp_size) if enable_dp_attention else True))
    gathered_buffer = mlp_gather or attn_gather
    alignment = 2 if tbo else 1
    if gathered_buffer:
        alignment *= max(1, attn_tp_size)
    if alignment % max(1, attn_cp_size) != 0:
        alignment *= max(1, attn_cp_size)
    alignment_width = 1
    est_capture_bs = [b for b in decode_buckets if (b * alignment_width) % alignment == 0]
    if not est_capture_bs:
        est_capture_bs = list(decode_buckets)

    # prefill max_bs: 2048 for MLA backend (memory_hook comment), else chunked_prefill_size
    prefill_max_bs = 2048
    prefill_buckets = generate_prefill_cuda_graph_batch_sizes(prefill_max_bs)

    # --- SGLang -> HeteroSim L4 vocabulary mapping -------------------------
    # step_oracle.py consumes: hip_graph_mode in {none/eager, full_decode_only, piecewise, full_and_piecewise}
    if decode_backend_eff == "disabled" and prefill_backend_eff == "disabled":
        sim_gmode = "none"
    elif decode_backend_eff != "disabled" and prefill_backend_eff == "disabled":
        sim_gmode = "full_decode_only"
    elif decode_backend_eff == "disabled" and prefill_backend_eff != "disabled":
        sim_gmode = "piecewise"
    else:
        sim_gmode = "full_and_piecewise" if decode_backend_eff == "full" else "piecewise"

    # draft model graph: EAGLEDraftCudaGraphRunner subclasses DecodeCudaGraphRunner
    draft_runner_txt = src.text("speculative/eagle_draft_cuda_graph_runner.py")
    draft_graph_available = "EAGLEDraftCudaGraphRunner" in draft_runner_txt and "DecodeCudaGraphRunner" in draft_runner_txt
    spec_draft_graph_enabled = bool(speculative and draft_graph_available and decode_backend_eff != "disabled")

    sim_overrides = {
        "hip_graph_mode": sim_gmode,
        # L4 pads batches to the *effective* captured set, i.e. after get_batch_sizes_to_capture's
        # alignment filter (identical to the configured list when alignment == 1).
        "hip_graph_buckets": est_capture_bs,
        "disable_cuda_graph_padding": disable_padding,
        "spec_draft_graph_enabled": spec_draft_graph_enabled,
        # Resolved a2a backend (ServerArgs default "none" when the launch cmd never enabled mori/deepep)
        "moe_a2a_backend": a2a,
    }
    return {
        "sglang_model": {
            "cuda_graph_config_class": "sglang.srt.model_executor.cuda_graph_config.CudaGraphConfig",
            "phases": {"decode": "decode", "prefill": "prefill"},
            "backends": {"full": "full", "breakable": "breakable", "tc_piecewise": "tc_piecewise", "disabled": "disabled"},
            "platform_defaults": {"decode": default_decode_backend, "prefill": default_prefill_backend,
                                   "note": "prefill defaults to tc_piecewise on HIP (cuda_graph_config.default_prefill_backend), breakable on CUDA"},
            "source_found": {"cuda_graph_config.py": bool(cgc_txt), "cuda_graph_hook.py": bool(hook_txt),
                              "memory_hook.py": bool(mem_txt)},
        },
        "effective": {
            "platform": "hip",
            "decode": {"backend": decode_backend_eff, "reason": decode_reason},
            "prefill": {"backend": prefill_backend_eff, "reason": prefill_reason,
                         "first_matched_disable_rule": prefill_disable_rule,
                         "rule_evaluation": {n: v for n, v in rules}},
            "signals": {
                "enable_dp_attention": enable_dp_attention, "moe_a2a_backend": a2a,
                "enable_torch_compile": enable_torch_compile, "pp_size": pp_size,
                "eplb_enabled": eplb, "disable_cuda_graph_padding": disable_padding,
                "speculative_algorithm": spec_algo,
            },
        },
        "buckets": {
            "decode": {
                "max_bs": decode_max_bs, "max_bs_source": decode_max_bs_src,
                "speculative": speculative, "disable_padding": disable_padding,
                "bs": decode_buckets, "count": len(decode_buckets),
                "generator": "arg_groups/cuda_graph_hook.py:generate_decode_cuda_graph_batch_sizes (sglang 0.5.19)",
            },
            "prefill": {
                "max_bs": prefill_max_bs, "bs": prefill_buckets, "count": len(prefill_buckets),
                "note": "only used if prefill backend != disabled; MLA default prefill max_bs=2048",
                "generator": "arg_groups/cuda_graph_hook.py:generate_prefill_cuda_graph_batch_sizes (sglang 0.5.19)",
            },
        },
        "runtime_filter": {
            # base_cuda_graph_runner.py:get_batch_sizes_to_capture
            "alignment": alignment,
            "alignment_width": alignment_width,
            "attn_tp_size": attn_tp_size,
            "tbo": tbo,
            "gathered_buffer": gathered_buffer,
            "estimated_capture_bs": est_capture_bs,
            "estimated_capture_count": len(est_capture_bs),
            "removed_by_alignment": len(decode_buckets) - len(est_capture_bs),
            "runtime_only_unknown": "num_max_requests = req_to_token_pool.size (GPU memory profiling) clamps "
                                    "bs <= ceil_align(pool_size, alignment) and appends that value if larger; "
                                    "otherwise the effective list equals estimated_capture_bs",
        },
        "spec_draft_graph": {
            "available_runner": "speculative/eagle_draft_cuda_graph_runner.py:EAGLEDraftCudaGraphRunner",
            "enabled": spec_draft_graph_enabled,
        },
        "sim_overrides": sim_overrides,
    }


# ---------------------------------------------------------------------------
# 5. Speculative decoding (NEXTN / MTP) facts
# ---------------------------------------------------------------------------
def extract_speculative(src: _Src, profile, sa_defaults):
    profile = profile or {}
    sa = sa_defaults or {}
    algo = str(profile.get("spec_algorithm") or "none").lower()
    nextn_cls = src.classes("models/deepseek_nextn.py")
    draft_runner = src.text("speculative/eagle_draft_cuda_graph_runner.py")
    return {
        "algorithm": algo,
        "num_steps": profile.get("spec_num_steps"),
        "eagle_topk": profile.get("spec_eagle_topk"),
        "num_draft_tokens": profile.get("spec_num_draft_tokens"),
        "draft_model": {
            "class": "DeepseekV3ForCausalLMNextN" if "DeepseekV3ForCausalLMNextN" in nextn_cls else "",
            "model_class": "DeepseekModelNextN" if "DeepseekModelNextN" in nextn_cls else "",
            "file": "models/deepseek_nextn.py",
            "layers": 1,
            "note": "DeepSeek-R1 MTP draft layer (shares embed_tokens & lm_head with target; 1 MoE layer)",
        },
        "draft_graph_runner": "speculative/eagle_draft_cuda_graph_runner.py:EAGLEDraftCudaGraphRunner" if draft_runner else "",
        "server_args_defaults": {
            "speculative_algorithm": sa.get("speculative_algorithm"),
            "speculative_num_steps": sa.get("speculative_num_steps"),
            "speculative_eagle_topk": sa.get("speculative_eagle_topk"),
            "speculative_num_draft_tokens": sa.get("speculative_num_draft_tokens"),
        },
    }


# ---------------------------------------------------------------------------
# 6. Compose
# ---------------------------------------------------------------------------
def build_deepseek_exec_info(srt_dir=None, image=None, model="deepseek-r1-671b", gpu="mi300x",
                             profile=None, probe=None, launch_cmd=""):
    tmp_root = None
    if not srt_dir:
        if not image:
            raise ValueError("either srt_dir or image is required")
        tmp_root, srt_dir = copy_srt_tree_from_docker(image)
    try:
        src = _Src(srt_dir)
        sa_defaults = (probe or {}).get("server_args") or {}
        model_info = extract_model_structure(src, model=model)
        kernels = extract_kernel_inventory(src)
        tcompile = extract_torch_compile(src, profile, sa_defaults, launch_cmd)
        cgraph = extract_cuda_graph(src, profile, sa_defaults, launch_cmd, gpu=gpu)
        spec = extract_speculative(src, profile, sa_defaults)
        try:
            from .image_graph import extract_source_graph_plans as _extract_src_plans
        except ImportError:
            from image_graph import extract_source_graph_plans as _extract_src_plans
        _src_plans = _extract_src_plans(srt_dir) if srt_dir else {}
        return {
            "schema": SCHEMA,
            "model": model,
            "gpu": gpu,
            "source": {"image": image or "", "srt_root": srt_dir},
            "model_structure": model_info,
            "call_plans": (_src_plans.get("call_plans") or {}) if isinstance(_src_plans, dict) else {},
            "call_plan_files": (_src_plans.get("call_plan_files") or {}) if isinstance(_src_plans, dict) else {},
            "source_files": (_src_plans.get("files") or []) if isinstance(_src_plans, dict) else [],
            "kernel_inventory": kernels,
            "torch_compile": tcompile,
            "cuda_graph": cgraph,
            "speculative": spec,
            "sim_overrides": cgraph["sim_overrides"],
            "gaps": [
                {"item": "runtime clamp of the decode capture list by req_to_token_pool.size / capture OOM",
                 "why": "configured & alignment-filtered bucket list is derived on host (deterministic formula); "
                        "only the final bs <= ceil_align(pool_size, alignment) clamp and per-bucket capture success "
                        "need GPU memory profiling at startup"},
                {"item": "torch.compile graph breaks / inductor kernel count",
                 "why": "N/A for this launch config when enable_torch_compile=false (decode graph captures the "
                        "eager forward); if enabled, they require a real dynamo/inductor compile on the target "
                        "GPU + initialized distributed groups"},
                {"item": "per-kernel durations and ATT hit counts", "why": "requires GPU execution"},
            ],
        }
    finally:
        if tmp_root:
            shutil.rmtree(tmp_root, ignore_errors=True)


def apply_overrides_to_profile(profile, exec_info):
    """Write the L4-relevant sim fields back into a framework_profile dict (returns copy)."""
    out = dict(profile or {})
    prov = dict(out.get("feature_provenance") or {})
    for k, v in (exec_info.get("sim_overrides") or {}).items():
        out[k] = v
        prov[k] = "sglang_exec_probe:cuda_graph"
    # A SGLang run with FULL decode graph + eager prefill has no piecewise pieces.
    gmode = (exec_info.get("sim_overrides") or {}).get("hip_graph_mode")
    if gmode == "full_decode_only":
        out["graph_pieces_per_layer"] = 1
        prov["graph_pieces_per_layer"] = "sglang_exec_probe:cuda_graph"
    out["feature_provenance"] = prov
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-GPU DeepSeek-R1 execution introspector for SGLang images")
    ap.add_argument("--image", default="", help="SGLang image (e.g. lmsysorg/sglang-rocm:v0.5.19-...)")
    ap.add_argument("--srt-dir", default="", help="Existing extracted sglang/srt directory (skips docker copy)")
    ap.add_argument("--model", default="deepseek-r1-671b")
    ap.add_argument("--gpu", default="mi300x")
    ap.add_argument("--profile", default="", help="framework_profile.json from dryrun/image_extractor")
    ap.add_argument("--probe", default="", help="runtime_probe.json from dryrun_pack")
    ap.add_argument("--launch-cmd", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    profile = json.load(open(a.profile)) if a.profile and os.path.isfile(a.profile) else {}
    probe = json.load(open(a.probe)) if a.probe and os.path.isfile(a.probe) else {}
    info = build_deepseek_exec_info(srt_dir=a.srt_dir or None, image=a.image or None, model=a.model,
                                    gpu=a.gpu, profile=profile, probe=probe, launch_cmd=a.launch_cmd)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"[deepseek-exec-probe] -> {a.out}")
    ms = info["model_structure"]
    cg = info["cuda_graph"]["effective"]
    print(f"  model_class={ms.get('model_class')} classes={len(ms.get('classes', {}))} "
          f"kernels={len(info['kernel_inventory']['ops'])}")
    print(f"  cuda_graph: decode={cg['decode']['backend']} prefill={cg['prefill']['backend']} "
          f"({cg['prefill'].get('first_matched_disable_rule')})")
    print(f"  sim_overrides: hip_graph_mode={info['sim_overrides']['hip_graph_mode']} "
          f"buckets={len(info['sim_overrides']['hip_graph_buckets'])}")
    print(f"  torch.compile: enabled={info['torch_compile']['effective']['enabled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
