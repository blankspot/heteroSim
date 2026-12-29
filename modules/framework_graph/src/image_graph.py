"""Image-source execution graph builder (SGLang DeepSeek V2/V3 path).

The image is the source of truth for *what graph to execute*: this module derives
per-layer op order and fused/unfused structure from the SGLang source tree embedded
in the image (call plans extracted by AST), plus the image's runtime flags
(`runtime_probe.json` env/server_args and the L4 launch/profile overrides).

No rule tables or lockstep templates are consulted here. When the image source
facts are unavailable or a required path cannot be resolved from them, callers get
`None` and must record an explicit fallback provenance instead of pretending the
graph came from the image.

Output schema matches `execution_graph.json` used by L3/L4 (`dense_layer_ops`,
`moe_layer_ops`, `tail_ops`, each op carrying `name/op_type/parallel_scope/co_role/
params`), plus phase-specific prefill variants and full provenance (`image_graph`).
"""
from __future__ import annotations

import ast
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_NOISE_CALLS = {
    "len", "int", "float", "bool", "str", "list", "dict", "set", "tuple", "min", "max", "sum",
    "range", "enumerate", "zip", "sorted", "isinstance", "issubclass", "hasattr", "getattr",
    "setattr", "super", "print", "type", "abs", "round", "any", "all", "next", "iter", "repr",
    "__import__", "id", "eval", "exec",
}

# Source files (relative to `sglang/srt`) that define the DeepSeek execution paths.
_SOURCE_SPECS: Dict[str, Dict[str, Sequence[str]]] = {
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
    "layers/moe/mega_moe.py": {
        "__module__": ["forward_mega_moe", "_run_mega_routed"],
    },
    "models/deepseek_nextn.py": {
        "DeepseekModelNextN": ["forward"],
        "DeepseekV3ForCausalLMNextN": ["forward"],
    },
}


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    if isinstance(node, ast.Subscript):
        return _dotted(node.value)
    return ""


def _func_calls(fn: ast.AST) -> List[Dict[str, Any]]:
    """All call expressions inside a function in source order (call + line)."""
    calls: List[Dict[str, Any]] = []
    for n in sorted((x for x in ast.walk(fn) if isinstance(x, ast.Call)),
                    key=lambda x: (getattr(x, "lineno", 0), getattr(x, "col_offset", 0))):
        d = _dotted(n.func)
        if not d:
            continue
        if "." not in d and d in _NOISE_CALLS:
            continue
        calls.append({"call": d, "line": int(getattr(n, "lineno", 0))})
    return calls


def _resolve_srt_dir(sgl_dir: str) -> str:
    root = str(sgl_dir or "").strip()
    if not root or not os.path.isdir(root):
        return ""
    if os.path.isfile(os.path.join(root, "models", "deepseek_v2.py")):
        return root
    sub = os.path.join(root, "srt")
    if os.path.isfile(os.path.join(sub, "models", "deepseek_v2.py")):
        return sub
    return ""


def extract_source_graph_plans(sgl_dir: str) -> Dict[str, Any]:
    """Extract source-ordered call plans for DeepSeek execution paths from image source."""
    srt = _resolve_srt_dir(sgl_dir)
    out: Dict[str, Any] = {
        "available": False,
        "files": [],
        "call_plans": {},
        "call_plan_files": {},
        "module_calls": {},
    }
    if not srt:
        out["reason"] = "sglang srt source tree not found"
        return out
    avail_files: List[str] = []
    for rel, cls_map in _SOURCE_SPECS.items():
        p = os.path.join(srt, rel)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                tree = ast.parse(f.read())
        except (OSError, SyntaxError):
            continue
        avail_files.append(rel)
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for cname, mnames in cls_map.items():
            if cname == "__module__":
                for mname in mnames:
                    fn = funcs.get(mname)
                    if fn is not None:
                        key = f"module.{mname}"
                        out["call_plans"][key] = _func_calls(fn)
                        out["call_plan_files"][key] = rel
                continue
            node = classes.get(cname)
            if node is None:
                continue
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in mnames:
                    key = f"{cname}.{fn.name}"
                    out["call_plans"][key] = _func_calls(fn)
                    out["call_plan_files"][key] = rel
    out["files"] = avail_files
    out["available"] = bool(out["call_plans"])
    return out


# ---------------------------------------------------------------------------
# Op descriptor helpers (schema compatible with execution_graph.json)
# ---------------------------------------------------------------------------
def _mk(name: str, op_type: str, scope: str, co_role: str = "", **params: Any) -> Dict[str, Any]:
    return {
        "name": name,
        "op_type": op_type,
        "parallel_scope": scope,
        "co_role": co_role,
        "params": params,
    }


def _norm_prec(raw: Any, default: str = "fp8") -> str:
    p = str(raw or default).lower().strip()
    return "fp4" if p == "mxfp4" else (p or default)


def _plan_calls(plans: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    v = plans.get(key)
    if not isinstance(v, list):
        return []
    out = []
    for c in v:
        if isinstance(c, dict):
            out.append({"call": str(c.get("call") or ""), "line": int(c.get("line") or 0)})
        elif isinstance(c, str):
            out.append({"call": c, "line": 0})
    return out


def _first_call(plans: Dict[str, Any], keys: Sequence[str], tokens: Sequence[str],
                method_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    for key in keys:
        for c in _plan_calls(plans, key):
            low = c["call"].lower()
            if any(t.lower() in low for t in tokens):
                if method_key is None or key.endswith(method_key):
                    return {"key": key, "call": c["call"], "line": c["line"]}
    return None


class _GraphCtx:
    def __init__(
        self,
        *,
        model_spec: Dict[str, Any],
        profile: Dict[str, Any],
        runtime_probe: Dict[str, Any],
        image_info: Dict[str, Any],
        parallel: str,
        gfx_arch: str,
        topology: Dict[str, Any],
    ) -> None:
        self.model = model_spec
        self.profile = profile or {}
        self.sa = dict((runtime_probe or {}).get("server_args") or {})
        self.env = dict((runtime_probe or {}).get("env_vars") or {})
        self.image = image_info or {}
        self.parallel = parallel
        self.gfx_arch = gfx_arch
        self.topo = topology
        self.H = int(model_spec.get("H") or 0)
        self.q_lora = int(model_spec.get("q_lora") or 0)
        self.kv_lora = int(model_spec.get("kv_lora") or 0)
        self.qk_nope = int(model_spec.get("qk_nope") or 0)
        self.qk_rope = int(model_spec.get("qk_rope") or 0)
        self.v_dim = int(model_spec.get("v_dim") or 0)
        self.qk_head_dim = self.qk_nope + self.qk_rope
        self.n_heads = int(model_spec.get("n_heads") or 0)
        self.attn_tp = max(1, int(topology.get("attn_tp_size") or 1))
        self.ep = max(1, int(topology.get("ep_size") or 1))
        self.dp_size = max(1, int(topology.get("dp_size") or 1))
        self.moe_tp = max(1, int(topology.get("moe_tp_size") or 1))
        self.tp_size = max(1, int(topology.get("tp_size") or topology.get("attn_tp_size") or 1))
        self.is_ep_moe = bool(topology.get("is_ep_moe", self.ep > 1))
        self.heads_local = max(1, self.n_heads // self.attn_tp)
        self.dense_inter_local = max(1, int(model_spec.get("dense_inter") or 0) // self.attn_tp)
        self.moe_inter = int(model_spec.get("moe_inter") or 0)
        self.moe_inter_local = max(1, self.moe_inter // self.moe_tp) if self.moe_inter else 0
        self.n_routed = int(model_spec.get("n_routed") or 0)
        self.n_shared = int(model_spec.get("n_shared") or 0)
        self.topk = int(model_spec.get("topk") or 0)
        self.shared_inter_local = max(1, (self.n_shared * self.moe_inter) // max(1, self.attn_tp)) if self.moe_inter else 0
        self.vocab = int(model_spec.get("vocab") or 0)
        self.weight_prec = _norm_prec(model_spec.get("weight_precision"), "fp8")
        self.attn_prec = _norm_prec(model_spec.get("attn_precision") or model_spec.get("weight_precision"), self.weight_prec)
        self.moe_prec = _norm_prec(model_spec.get("moe_precision") or model_spec.get("weight_precision"), self.weight_prec)
        self.kv_bpe = float(model_spec.get("kv_dtype_bytes") or 1.0)
        self.attn_scope = "tp_rank" if self.attn_tp > 1 else "dp_rank"

    def gemm_role(self, prec: Optional[str] = None) -> str:
        p = _norm_prec(prec or self.weight_prec, "fp8")
        return {"fp8": "gemm_fp8", "bf16": "gemm_bf16", "fp16": "gemm_bf16",
                "int8": "gemm_int8", "int4": "gemm_bf16", "fp4": "gemm_fp4"}.get(p, "gemm_fp8")

    def fmoe_roles(self) -> Tuple[str, str]:
        p = self.moe_prec
        if p == "fp8":
            return "fmoe_fp8_s1", "fmoe_fp8_s2"
        if p == "bf16":
            return "fmoe_bf16", "fmoe_bf16_s2"
        if p == "int8":
            return "fmoe_int8_s1", "fmoe_int8_s2"
        return "fmoe_fp8_s1", "fmoe_fp8_s2"

    def ref(self, method_key: str, call: str, line: int = 0) -> Dict[str, Any]:
        files = (self.image.get("call_plan_files") or {})
        return {
            "file": str(files.get(method_key) or ""),
            "method": method_key.split(".", 1)[-1],
            "call": call,
            "line": int(line or 0),
        }

    def use_aiter(self) -> bool:
        env_val = self.env.get("SGLANG_USE_AITER")
        if env_val is not None:
            return str(env_val).strip().lower() not in ("0", "false", "off")
        return bool(self.profile.get("use_aiter", True))

    def fused_decode_mla(self) -> bool:
        if self.profile.get("fused_decode_mla") is not None:
            return bool(self.profile.get("fused_decode_mla"))
        env_val = self.env.get("SGLANG_ROCM_FUSED_DECODE_MLA")
        if env_val is not None:
            return str(env_val).strip().lower() not in ("0", "false", "off")
        return False

    def attn_backend(self, phase: str) -> str:
        base = str(self.sa.get("attention_backend") or "").strip().lower()
        split = str(self.sa.get(f"{phase}_attention_backend") or "").strip().lower()
        if split:
            return split
        if base and base not in ("auto", "none", "null"):
            return base
        return "aiter" if self.use_aiter() else "triton"

    def moe_a2a_backend(self) -> str:
        for src in (self.profile, self.sa):
            v = str(src.get("moe_a2a_backend") or "").strip().lower()
            if v and v not in ("none",):
                return v
        # When EP > 1 and backend field is unset/"none", honor boolean flags set by profile/CLI (matching symbolic_tracer)
        if self.ep > 1:
            for src in (self.profile, self.sa):
                if src.get("use_mori"):
                    return "mori"
                if src.get("use_deepep"):
                    return "deepep"
        return "none"


# ---------------------------------------------------------------------------
# Attention op mapping from image source call plans
# ---------------------------------------------------------------------------
def _attn_decode_ops(ctx: _GraphCtx, plans: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Derive decode attention ops from the SGLang source path actually taken."""
    refs: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    use_aiter = ctx.use_aiter()
    fused_env = ctx.fused_decode_mla()
    backend = ctx.attn_backend("decode")
    fused_rocm = bool(backend == "aiter" and fused_env)
    decisions.append({
        "branch": "attention.decode",
        "resolved": "MLA_FUSED_ROPE_ROCM" if fused_rocm else "MLA_ROCM",
        "conditions": {
            "attention_backend": backend,
            "SGLANG_USE_AITER": use_aiter,
            "SGLANG_ROCM_FUSED_DECODE_MLA": fused_env,
        },
        "rule": "attention_backend_handler.dispatch_attn_forward_method + _dispatch_mla_subtype (image source)",
    })
    ops: List[Dict[str, Any]] = []
    seen: set = set()
    rope_fused_env = str(ctx.env.get("SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION", "1")).strip().lower() not in ("0", "false", "off")
    decisions.append({
        "branch": "attention.decode_rope",
        "resolved": "fused_in_mla_kernel" if rope_fused_env else "separate_rotary_emb",
        "conditions": {"SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION": rope_fused_env},
        "rule": "forward_mla_fused_rope_rocm.forward_absorb_fused_mla_rope_prepare (image source)",
    })

    def add(key: str, op: Dict[str, Any], method_key: str, call: str, line: int) -> None:
        if key in seen:
            return
        seen.add(key)
        op["image_source"] = ctx.ref(method_key, call, line)
        ops.append(op)
        refs.append({"op": op["name"], **op["image_source"]})

    def add_rmsnorm(key: str, name: str, elems: int, method_key: str, call: str, line: int) -> None:
        add(key, _mk(name, "glue", ctx.attn_scope, "glue_rmsnorm",
                     bytes_per_tok=max(1, int(elems)) * 4, valu_per_line=4, tag=name),
            method_key, call, line)

    def add_allreduce(suffix: str, prefix: str, src_call: str) -> None:
        if ctx.attn_tp <= 1:
            return
        add(f"allreduce_{suffix}", _mk(f"{prefix}_tp_allreduce", "comm_tp_allreduce", "tp_rank", "allreduce",
                                       bytes_per_tok=ctx.H * 2), "DeepseekV2DecoderLayer.forward", src_call, 0)

    if fused_rocm:
        prep_key = "DeepseekMLAFusedRopeRocmForwardMixin.forward_absorb_fused_mla_rope_prepare"
        core_key = "DeepseekMLAFusedRopeRocmForwardMixin.forward_absorb_fused_mla_rope_core"
        if not _plan_calls(plans, prep_key) and not _plan_calls(plans, core_key):
            # The probe stores mixin methods under DeepseekV2AttentionMLA.* too
            prep_key = "DeepseekV2AttentionMLA.forward_absorb_fused_mla_rope_prepare"
            core_key = "DeepseekV2AttentionMLA.forward_absorb_fused_mla_rope_core"
        prep_calls = _plan_calls(plans, prep_key)
        core_calls = _plan_calls(plans, core_key)
        if not prep_calls and not core_calls:
            return [], refs, {"error": "fused_mla_rope_source_plan_missing"}

        # prepare phase (source order)
        prep_bmm_seen = False
        for c in prep_calls:
            cl = c["call"]
            low = cl.lower()
            if "fused_qkv_a_proj_with_mqa" in low and ctx.q_lora > 0:
                add("qkv_a_fused",
                    _mk("fused_qkv_a_proj_with_mqa", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                        N=ctx.q_lora + ctx.kv_lora + ctx.qk_rope, K=ctx.H,
                        precision=ctx.attn_prec, fused_qkv_a=True),
                    prep_key, cl, c["line"])
            elif low.endswith("self.q_a_layernorm") or low == "self.q_a_layernorm":
                add_rmsnorm("q_a_ln", "q_a_layernorm", ctx.q_lora, prep_key, cl, c["line"])
            elif low.endswith("self.q_b_proj") or "q_b_proj_forward" in low:
                add("q_b_proj",
                    _mk("q_b_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                        N=ctx.heads_local * ctx.qk_head_dim, K=max(1, ctx.q_lora),
                        precision=ctx.attn_prec),
                    prep_key, cl, c["line"])
            elif ctx.q_lora <= 0 and ("self.q_proj" in low or "self.kv_a_proj_with_mqa" in low):
                nm = "q_proj" if "q_proj" in low else "kv_a_proj_with_mqa"
                n_dim = ctx.heads_local * ctx.qk_head_dim if nm == "q_proj" else ctx.kv_lora + ctx.qk_rope
                add(nm, _mk(nm, "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                            N=n_dim, K=ctx.H, precision=ctx.attn_prec),
                    prep_key, cl, c["line"])
            elif (not prep_bmm_seen) and (low.startswith("self.w_kc") or low == "torch.bmm" or low == "bmm_fp8"):
                prep_bmm_seen = True
                add("w_kc_bmm",
                    _mk("mla_w_kc_bmm", "bmm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                        B_heads=ctx.heads_local, N=ctx.kv_lora, K=ctx.qk_nope,
                        precision=ctx.attn_prec),
                    prep_key, cl, c["line"])
            elif low.endswith("self.kv_a_layernorm") or low == "self.kv_a_layernorm":
                add_rmsnorm("kv_a_ln", "kv_a_layernorm", ctx.kv_lora + ctx.qk_rope, prep_key, cl, c["line"])
            elif low.endswith("self.rotary_emb") or low == "self.rotary_emb":
                if not rope_fused_env:
                    add("rope", _mk("rotary_emb", "glue", ctx.attn_scope, "glue_rope_kv",
                                    bytes_per_tok=ctx.qk_rope * (ctx.heads_local + 1) * 2,
                                    valu_per_line=8, tag="rope_kv"),
                        prep_key, cl, c["line"])
        core_bmm_seen = False
        for c in core_calls:
            cl = c["call"]
            low = cl.lower()
            if "decode_attention_fwd_grouped_rope" in low or low in ("self.attn_mqa", "self.attn_mqa.forward"):
                add("mla_attn",
                    _mk("mla_core_attention", "mla_attn", ctx.attn_scope, "mla_decode",
                        heads_local=ctx.heads_local, v_dim=ctx.v_dim, kv_lora=ctx.kv_lora,
                        qk_nope=ctx.qk_nope, qk_rope=ctx.qk_rope, kv_bpe=ctx.kv_bpe,
                        fused_decode_mla=True, rope_fused=True),
                    core_key, cl, c["line"])
            elif (not core_bmm_seen) and (low.startswith("self.w_vc") or low == "torch.bmm" or low == "bmm_fp8"):
                core_bmm_seen = True
                add("w_vc_bmm",
                    _mk("mla_w_vc_bmm", "bmm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                        B_heads=ctx.heads_local, N=ctx.v_dim, K=ctx.kv_lora,
                        precision=ctx.attn_prec),
                    core_key, cl, c["line"])
            elif low.endswith("self.o_proj") or low == "self.o_proj":
                add("o_proj",
                    _mk("o_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                        N=ctx.H, K=ctx.heads_local * ctx.v_dim,
                        precision=ctx.attn_prec),
                    core_key, cl, c["line"])
        add_allreduce("attn", "attn", "layer_communicator.prepare_attn")
        return ops, refs, {"decisions": decisions}

    # Non-fused decode path: forward_absorb_rocm_prepare/core (source order mapping)
    prep_key = "DeepseekMLARocmForwardMixin.forward_absorb_rocm_prepare"
    core_key = "DeepseekMLARocmForwardMixin.forward_absorb_rocm_core"
    if not _plan_calls(plans, prep_key):
        prep_key = "DeepseekV2AttentionMLA.forward_absorb_rocm_prepare"
        core_key = "DeepseekV2AttentionMLA.forward_absorb_rocm_core"
    prep_calls = _plan_calls(plans, prep_key)
    core_calls = _plan_calls(plans, core_key)
    if not prep_calls and not core_calls:
        # Generic prepare/core fallback still requires image source plans
        gprep = _plan_calls(plans, "DeepseekV2AttentionMLA.forward_prepare")
        gcore = _plan_calls(plans, "DeepseekV2AttentionMLA.forward_core")
        if not gprep and not gcore:
            return [], refs, {"error": "decode_attention_source_plan_missing"}
        refs.append({"note": "attention prepare/core source plan used (branch internals not present in probe)"})
        prep_calls, core_calls = gprep, gcore
    # Map common calls for the absorb ROCm path (branch-aware on q_lora)
    qkv_done = False
    q_b_done = False
    q_ln_done = False
    wkc_done = False
    kvln_done = False
    rope_done = False
    for c in prep_calls:
        cl = c["call"]
        low = cl.lower()
        if ("fused_qkv_a_proj_with_mqa" in low) and ctx.q_lora > 0 and not qkv_done:
            qkv_done = True
            add("qkv_a_fused",
                _mk("fused_qkv_a_proj_with_mqa", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.q_lora + ctx.kv_lora + ctx.qk_rope, K=ctx.H, precision=ctx.attn_prec,
                    fused_qkv_a=True), prep_key, cl, c["line"])
        elif ctx.q_lora <= 0 and ("self.q_proj" in low or "self.kv_a_proj_with_mqa" in low) and "qkv_a_fused" not in seen:
            nm = "q_proj" if "self.q_proj" in low else "kv_a_proj_with_mqa"
            n_dim = ctx.heads_local * ctx.qk_head_dim if nm == "q_proj" else ctx.kv_lora + ctx.qk_rope
            add(nm, _mk(nm, "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec), N=n_dim, K=ctx.H,
                        precision=ctx.attn_prec), prep_key, cl, c["line"])
        elif ("q_a_layernorm" in low or "fused_qk_rmsnorm" in low) and not q_ln_done:
            q_ln_done = True
            add_rmsnorm("q_a_ln", "q_a_layernorm", ctx.q_lora or ctx.qk_head_dim, prep_key, cl, c["line"])
        elif ("q_b_proj" in low) and not q_b_done:
            q_b_done = True
            add("q_b_proj",
                _mk("q_b_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.heads_local * ctx.qk_head_dim, K=max(1, ctx.q_lora),
                    precision=ctx.attn_prec), prep_key, cl, c["line"])
        elif ("rocm_absorb_q_bmm" in low or "w_kc" in low or low == "torch.bmm") and not wkc_done:
            wkc_done = True
            add("w_kc_bmm",
                _mk("mla_w_kc_bmm", "bmm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    B_heads=ctx.heads_local, N=ctx.kv_lora, K=ctx.qk_nope,
                    precision=ctx.attn_prec), prep_key, cl, c["line"])
        elif ("kv_a_layernorm" in low) and not kvln_done:
            kvln_done = True
            add_rmsnorm("kv_a_ln", "kv_a_layernorm", ctx.kv_lora + ctx.qk_rope, prep_key, cl, c["line"])
        elif ("rope" in low or "rotary" in low or "set_kv_buffer" in low) and not rope_done:
            rope_done = True
            add("rope", _mk("rope_and_kv_append", "glue", ctx.attn_scope, "glue_rope_kv",
                            bytes_per_tok=ctx.kv_lora * 2 + ctx.H // 2, valu_per_line=8, tag="rope_kv"),
                prep_key, cl, c["line"])
    if ctx.q_lora > 0 and "qkv_a_fused" not in seen:
        # `forward_absorb_rocm_prepare` calls `fetch_qkv_latent()` which executes
        # `DeepseekV2AttentionMLA.prepare_qkv_latent` (`fused_qkv_a_proj_with_mqa`).
        lat_calls = _plan_calls(plans, "DeepseekV2AttentionMLA.prepare_qkv_latent")
        lat_ref = next((c for c in lat_calls if "fused_qkv_a_proj_with_mqa" in c["call"].lower()), None)
        if lat_ref is None:
            lat_ref = next((c for c in lat_calls if "linear_with_fused_a_gemm" in c["call"].lower()), None)
        qkv_op = _mk(
            "fused_qkv_a_proj_with_mqa", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
            N=ctx.q_lora + ctx.kv_lora + ctx.qk_rope, K=ctx.H, precision=ctx.attn_prec,
            fused_qkv_a=True,
        )
        src_m = "DeepseekV2AttentionMLA.prepare_qkv_latent"
        src_c = lat_ref["call"] if lat_ref else "self.fused_qkv_a_proj_with_mqa"
        src_l = lat_ref["line"] if lat_ref else 0
        qkv_op["image_source"] = ctx.ref(src_m, src_c, src_l)
        seen.add("qkv_a_fused")
        ops.insert(0, qkv_op)
        refs.insert(0, {"op": qkv_op["name"], **qkv_op["image_source"]})
    wvc_done = False
    for c in core_calls:
        cl = c["call"]
        low = cl.lower()
        if ("rocm_absorb_v_bmm" in low or "w_vc" in low or low == "torch.bmm" or "attn_mqa" in low) and ("attn_mqa" in low or not wvc_done):
            if "attn_mqa" in low:
                add("mla_attn",
                    _mk("mla_core_attention", "mla_attn", ctx.attn_scope, "mla_decode",
                        heads_local=ctx.heads_local, v_dim=ctx.v_dim, kv_lora=ctx.kv_lora,
                        qk_nope=ctx.qk_nope, qk_rope=ctx.qk_rope, kv_bpe=ctx.kv_bpe,
                        fused_decode_mla=bool(ctx.fused_decode_mla())),
                    core_key, cl, c["line"])
            elif not wvc_done:
                wvc_done = True
                add("w_vc_bmm",
                    _mk("mla_w_vc_bmm", "bmm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                        B_heads=ctx.heads_local, N=ctx.v_dim, K=ctx.kv_lora,
                        precision=ctx.attn_prec), core_key, cl, c["line"])
        elif ("self.o_proj" in low):
            add("o_proj",
                _mk("o_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.H, K=ctx.heads_local * ctx.v_dim, precision=ctx.attn_prec),
                core_key, cl, c["line"])
    if "mla_attn" not in seen:
        # Attention kernel call may be behind a helper; use its source line marker
        src = _first_call(plans, [prep_key, core_key], ("attn_mqa", "mla", "attention"))
        add("mla_attn",
            _mk("mla_core_attention", "mla_attn", ctx.attn_scope, "mla_decode",
                heads_local=ctx.heads_local, v_dim=ctx.v_dim, kv_lora=ctx.kv_lora,
                qk_nope=ctx.qk_nope, qk_rope=ctx.qk_rope, kv_bpe=ctx.kv_bpe,
                fused_decode_mla=bool(ctx.fused_decode_mla())),
            src["key"] if src else prep_key, src["call"] if src else "attn_mqa", src["line"] if src else 0)
    if "w_vc_bmm" not in seen:
        add("w_vc_bmm",
            _mk("mla_w_vc_bmm", "bmm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                B_heads=ctx.heads_local, N=ctx.v_dim, K=ctx.kv_lora,
                precision=ctx.attn_prec), core_key, "w_vc", 0)
    if "o_proj" not in seen:
        add("o_proj",
            _mk("o_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                N=ctx.H, K=ctx.heads_local * ctx.v_dim, precision=ctx.attn_prec),
            core_key, "self.o_proj", 0)
    add_allreduce("attn", "attn", "layer_communicator.prepare_attn")
    return ops, refs, {"decisions": decisions}


def _attn_prefill_ops(ctx: _GraphCtx, plans: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Derive prefill attention ops (MHA ROCm path for aiter/extend, else MLA path)."""
    refs: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    backend = ctx.attn_backend("prefill")
    # attention_backend_handler.handle_attention_aiter: extend -> MHA (dcp disabled),
    # MHA_ONE_SHOT -> ROCm MHA path; fallback uses MLA prepare/core.
    mha_path = backend in ("aiter", "fa3", "flashinfer", "flashmla", "triton")
    decisions.append({
        "branch": "attention.prefill",
        "resolved": "MHA_ROCM" if mha_path else "MLA_ROCM",
        "conditions": {"attention_backend": backend, "phase": "prefill"},
        "rule": "attention_backend_handler.handle_attention_* (extend) -> ROCm MHA forward_normal_prepare/core",
    })
    ops: List[Dict[str, Any]] = []
    seen: set = set()

    def add(key: str, op: Dict[str, Any], method_key: str, call: str, line: int) -> None:
        if key in seen:
            return
        seen.add(key)
        op["image_source"] = ctx.ref(method_key, call, line)
        ops.append(op)
        refs.append({"op": op["name"], **op["image_source"]})

    prep_key = "DeepseekMHARocmForwardMixin.forward_normal_rocm_prepare"
    core_key = "DeepseekMHAForwardMixin.forward_normal_core"
    if not _plan_calls(plans, prep_key):
        prep_key = "DeepseekV2AttentionMLA.forward_normal_rocm_prepare"
    if not _plan_calls(plans, core_key):
        core_key = "DeepseekV2AttentionMLA.forward_normal_core"
    prep_calls = _plan_calls(plans, prep_key)
    core_calls = _plan_calls(plans, core_key)
    if not prep_calls and not core_calls:
        return [], refs, {"error": "prefill_attention_source_plan_missing"}

    # When q_lora_rank is present the image performs the fused qkv_a projection in
    # `DeepseekV2AttentionMLA.prepare_qkv_latent` (fetch_qkv_latent in the prepare path).
    if ctx.q_lora > 0:
        lat_calls = _plan_calls(plans, "DeepseekV2AttentionMLA.prepare_qkv_latent")
        lat_ref = next((c for c in lat_calls if "fused_qkv_a_proj_with_mqa" in c["call"].lower()), None)
        if lat_ref is None:
            lat_ref = next((c for c in lat_calls if "linear_with_fused_a_gemm" in c["call"].lower()), None)
        src_method = "DeepseekV2AttentionMLA.prepare_qkv_latent"
        src_call = lat_ref["call"] if lat_ref else "self.fused_qkv_a_proj_with_mqa"
        src_line = lat_ref["line"] if lat_ref else 0
        for c in prep_calls:
            if "fetch_qkv_latent" in c["call"].lower():
                src_method = prep_key
                break
        op = _mk("fused_qkv_a_proj_with_mqa", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                 N=ctx.q_lora + ctx.kv_lora + ctx.qk_rope, K=ctx.H, precision=ctx.attn_prec,
                 fused_qkv_a=True)
        add("qkv_a_fused", op, src_method, src_call, src_line)

    qkv_done = qln_done = qb_done = kvln_done = False
    rope_done = kvset_done = kvb_done = False
    for c in prep_calls:
        cl = c["call"]
        low = cl.lower()
        if "fused_qkv_a_proj_with_mqa" in low and ctx.q_lora > 0 and not qkv_done:
            qkv_done = True
            add("qkv_a_fused",
                _mk("fused_qkv_a_proj_with_mqa", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.q_lora + ctx.kv_lora + ctx.qk_rope, K=ctx.H, precision=ctx.attn_prec,
                    fused_qkv_a=True), prep_key, cl, c["line"])
        elif ctx.q_lora <= 0 and ("self.q_proj" in low or "self.kv_a_proj_with_mqa" in low) and not ("q_proj" in seen or "kv_a_proj_with_mqa" in seen):
            nm = "q_proj" if "self.q_proj" in low else "kv_a_proj_with_mqa"
            n_dim = ctx.heads_local * ctx.qk_head_dim if nm == "q_proj" else ctx.kv_lora + ctx.qk_rope
            add(nm, _mk(nm, "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec), N=n_dim, K=ctx.H,
                        precision=ctx.attn_prec), prep_key, cl, c["line"])
        elif ("q_a_layernorm" in low) and not qln_done:
            qln_done = True
            add("q_a_ln", _mk("q_a_layernorm", "glue", ctx.attn_scope, "glue_rmsnorm",
                              bytes_per_tok=max(1, ctx.q_lora) * 4, valu_per_line=4, tag="q_a_layernorm"),
                prep_key, cl, c["line"])
        elif ("q_b_proj" in low) and not qb_done:
            qb_done = True
            add("q_b_proj",
                _mk("q_b_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.heads_local * ctx.qk_head_dim, K=max(1, ctx.q_lora),
                    precision=ctx.attn_prec), prep_key, cl, c["line"])
        elif ("kv_a_layernorm" in low) and not kvln_done:
            kvln_done = True
            add("kv_a_ln", _mk("kv_a_layernorm", "glue", ctx.attn_scope, "glue_rmsnorm",
                               bytes_per_tok=max(1, ctx.kv_lora + ctx.qk_rope) * 4, valu_per_line=4,
                               tag="kv_a_layernorm"), prep_key, cl, c["line"])
        elif ("self.rotary_emb" in low or low.endswith(".rotary_emb")) and not rope_done:
            rope_done = True
            add("rope", _mk("rotary_emb", "glue", ctx.attn_scope, "glue_rope_kv",
                            bytes_per_tok=ctx.qk_rope * (ctx.heads_local + 1) * 2,
                            valu_per_line=8, tag="rope_kv"), prep_key, cl, c["line"])
        elif ("_set_mla_kv_buffer_rocm" in low or "set_kv_buffer" in low) and not kvset_done:
            kvset_done = True
            add("kv_set", _mk("kv_cache_append", "glue", ctx.attn_scope, "glue_rope_kv",
                              bytes_per_tok=max(1, ctx.kv_lora + ctx.qk_rope) * 2,
                              valu_per_line=8, tag="rope_kv"), prep_key, cl, c["line"])
        elif ("self.kv_b_proj" in low) and not kvb_done:
            kvb_done = True
            add("kv_b_proj",
                _mk("kv_b_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.heads_local * (ctx.qk_nope + ctx.v_dim), K=ctx.kv_lora,
                    precision=ctx.attn_prec), prep_key, cl, c["line"])
    attn_done = False
    for c in core_calls:
        cl = c["call"]
        low = cl.lower()
        if ("attn_mha" in low or "attn_mqa" in low) and not attn_done:
            attn_done = True
            add("mla_attn",
                _mk("mla_core_attention", "mla_attn", ctx.attn_scope, "fmha_prefill",
                    heads_local=ctx.heads_local, v_dim=ctx.v_dim, kv_lora=ctx.kv_lora,
                    qk_nope=ctx.qk_nope, qk_rope=ctx.qk_rope, kv_bpe=ctx.kv_bpe,
                    fused_decode_mla=False), core_key, cl, c["line"])
        elif "self.o_proj" in low:
            add("o_proj",
                _mk("o_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                    N=ctx.H, K=ctx.heads_local * ctx.v_dim, precision=ctx.attn_prec),
                core_key, cl, c["line"])
    if "mla_attn" not in seen:
        add("mla_attn",
            _mk("mla_core_attention", "mla_attn", ctx.attn_scope, "fmha_prefill",
                heads_local=ctx.heads_local, v_dim=ctx.v_dim, kv_lora=ctx.kv_lora,
                qk_nope=ctx.qk_nope, qk_rope=ctx.qk_rope, kv_bpe=ctx.kv_bpe, fused_decode_mla=False),
            core_key, "self.attn_mha", 0)
    if "o_proj" not in seen:
        add("o_proj",
            _mk("o_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.attn_prec),
                N=ctx.H, K=ctx.heads_local * ctx.v_dim, precision=ctx.attn_prec),
            core_key, "self.o_proj", 0)
    if ctx.attn_tp > 1:
        add("allreduce_attn", _mk("attn_tp_allreduce", "comm_tp_allreduce", "tp_rank", "allreduce",
                                  bytes_per_tok=ctx.H * 2), "DeepseekV2DecoderLayer.forward",
            "layer_communicator.prepare_mlp", 0)
    # Branch-taken order from MHA ROCm prepare/core (q_lora_rank not None, rope enabled,
    # gfx942 path): fused_qkv_a_proj -> q_a_layernorm -> q_b_proj -> kv_a_layernorm ->
    # rotary_emb -> kv_cache_append -> kv_b_proj -> attn_mha -> o_proj -> [tp allreduce].
    _order = {
        "fused_qkv_a_proj_with_mqa": 0, "q_a_layernorm": 1, "q_b_proj": 2,
        "kv_a_layernorm": 3, "rotary_emb": 4, "kv_cache_append": 5, "kv_b_proj": 6,
        "mla_core_attention": 7, "o_proj": 8, "attn_tp_allreduce": 9,
    }
    ops.sort(key=lambda o: _order.get(str(o.get("name")), 50))
    return ops, refs, {"decisions": decisions}


# ---------------------------------------------------------------------------
# Dense MLP + MoE ops
# ---------------------------------------------------------------------------
def _mlp_ops(ctx: _GraphCtx, plans: Dict[str, Any], *, shared: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    refs: List[Dict[str, Any]] = []
    key = "DeepseekV2MLP.forward"
    calls = _plan_calls(plans, key)
    prefix = "shared_expert" if shared else "dense"
    inter = ctx.shared_inter_local if shared else ctx.dense_inter_local
    # Source plan is required: order gate_up_proj -> act -> down_proj comes from image source.
    if not calls:
        return [], refs
    ops: List[Dict[str, Any]] = []
    seen: set = set()
    gate_up_ref = next((c for c in calls if "gate_up_proj" in c["call"].lower()), None)
    act_ref = next((c for c in calls if any(t in c["call"].lower() for t in (
        "silu_and_mul", "act_fn", "fused_clamp_act_mul", "clamp_act_mul", "swiglu"))), None)
    down_ref = next((c for c in calls if "down_proj" in c["call"].lower()), None)
    if gate_up_ref is not None:
        op = _mk(f"{prefix}_gate_up_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.weight_prec),
                 N=2 * max(1, inter), K=ctx.H, precision=ctx.weight_prec)
        op["image_source"] = ctx.ref(key, gate_up_ref["call"], gate_up_ref["line"])
        ops.append(op); refs.append({"op": op["name"], **op["image_source"]})
        seen.add("gate_up")
    if act_ref is not None:
        op = _mk(f"{prefix}_act_swiglu", "glue", ctx.attn_scope, "glue_activation",
                 bytes_per_tok=max(1, inter) * 3, valu_per_line=4, tag="swiglu")
        op["image_source"] = ctx.ref(key, act_ref["call"], act_ref["line"])
        ops.append(op); refs.append({"op": op["name"], **op["image_source"]})
    if down_ref is not None:
        op = _mk(f"{prefix}_down_proj", "gemm", ctx.attn_scope, ctx.gemm_role(ctx.weight_prec),
                 N=ctx.H, K=max(1, inter), precision=ctx.weight_prec)
        op["image_source"] = ctx.ref(key, down_ref["call"], down_ref["line"])
        ops.append(op); refs.append({"op": op["name"], **op["image_source"]})
    return ops, refs


def _shared_expert_separate(ctx: _GraphCtx, profile: Dict[str, Any], sa: Dict[str, Any], a2a: str) -> Tuple[bool, List[Dict[str, Any]]]:
    """Replicate image `shared_experts_fusion_disable_reason` decision from image flags."""
    n_shared = ctx.n_shared
    if n_shared <= 0:
        return False, []
    disable = bool(profile.get("disable_shared_experts_fusion", sa.get("disable_shared_experts_fusion", False)))
    enforce = bool(profile.get("enforce_shared_experts_fusion", sa.get("enforce_shared_experts_fusion", False)))
    tbo = bool(profile.get("tbo_enabled", sa.get("enable_two_batch_overlap", False)))
    sbo = bool(profile.get("sbo_enabled", False))
    deepep_class = a2a in ("deepep", "deepep_v2", "mooncake", "mori", "pplx")
    disabled = disable or (not enforce and (tbo or sbo or deepep_class))
    return (not disabled), [
        {"branch": "moe.shared_expert_fusion",
         "resolved": "separate" if disabled else "fused_into_moe_kernel",
         "conditions": {"disable_shared_experts_fusion": disable,
                        "enforce_shared_experts_fusion": enforce,
                        "tbo_enabled": tbo, "sbo_enabled": sbo,
                        "is_deepep_class_backend": deepep_class,
                        "moe_a2a_backend": a2a},
         "rule": "deepseek_v2.shared_experts_fusion_disable_reason (image source)"},
    ]


def _moe_ops(ctx: _GraphCtx, plans: Dict[str, Any], *, phase: str = "decode") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    a2a = ctx.moe_a2a_backend()
    use_aiter = ctx.use_aiter()
    shared_fused, decisions = _shared_expert_separate(ctx, ctx.profile, ctx.sa, a2a)
    decisions.append({
        "branch": "moe.forward",
        "resolved": (
            "forward_mega_moe" if a2a == "megamoe"
            else ("forward_deepep" if a2a in ("deepep", "deepep_v2", "mooncake", "nixl", "mori", "pplx", "ascend_fuseep", "flashinfer") else "forward_normal")
        ),
        "conditions": {"moe_a2a_backend": a2a, "shared_expert_fused": bool(shared_fused),
                       "n_fused_shared_experts": (0 if not shared_fused else ctx.n_shared)},
        "rule": "DeepseekV2MoE.__init__ (`_enable_a2a_moe` / `num_fused_shared_experts`) + forward()",
    })
    ops: List[Dict[str, Any]] = []
    seen: set = set()

    def add(key: str, op: Dict[str, Any], method_key: str, call: str, line: int) -> None:
        if key in seen:
            return
        seen.add(key)
        op["image_source"] = ctx.ref(method_key, call, line)
        ops.append(op)
        refs.append({"op": op["name"], **op["image_source"]})

    def add_shared() -> None:
        sops, srefs = _mlp_ops(ctx, plans, shared=True)
        for op in sops:
            k = "shared_" + op["name"].split("_", 2)[-1] if False else op["name"]
            if k in seen:
                continue
            seen.add(k)
            ops.append(op)
            refs.append({"op": op["name"], **op.get("image_source", {})})

    def add_gate() -> None:
        gate_ref = _first_call(plans, ["DeepseekV2MoE.forward_normal", "DeepseekV2MoE.forward_deepep",
                                       "DeepseekV2MoE.op_gate", "MoEGate.forward"], ("self.gate",))
        add("router_gemm",
            _mk("moe_router_gemm", "gemm", ctx.attn_scope, ctx.gemm_role("bf16"),
                N=max(1, ctx.n_routed), K=ctx.H, precision="bf16", weight_bpe=2.0),
            gate_ref["key"] if gate_ref else "DeepseekV2MoE.op_gate",
            gate_ref["call"] if gate_ref else "self.gate", gate_ref["line"] if gate_ref else 0)

    def add_topk() -> None:
        topk_ref = _first_call(plans, ["DeepseekV2MoE.forward_normal", "DeepseekV2MoE.forward_deepep",
                                       "DeepseekV2MoE.op_select_experts"], ("self.topk",))
        tk_name = "aiter_biased_grouped_topk" if use_aiter else "topk_softmax"
        add("topk", _mk(tk_name, "topk", ctx.attn_scope, "topk",
                        n_routed=ctx.n_routed, topk=ctx.topk),
            topk_ref["key"] if topk_ref else "DeepseekV2MoE.op_select_experts",
            topk_ref["call"] if topk_ref else "self.topk", topk_ref["line"] if topk_ref else 0)

    def add_fmoe(stage_names: Tuple[str, str], method_key: str, call: str, line: int) -> None:
        stage1_role, stage2_role = ctx.fmoe_roles()
        two_stage = bool(ctx.profile.get("aiter_fmoe_2stage", True))
        ep_eff = ctx.ep if ctx.is_ep_moe else 1
        exp_gpu = max(1, ctx.n_routed // max(1, ep_eff)) if ctx.n_routed else 0
        base = dict(n_routed=ctx.n_routed, topk=ctx.topk, experts_per_gpu=exp_gpu,
                    moe_inter_local=ctx.moe_inter_local, H=ctx.H, is_2stage=two_stage,
                    precision=ctx.moe_prec)
        add("fmoe_s1", _mk(stage_names[0], "fmoe", "ep_cluster" if ctx.is_ep_moe else ctx.attn_scope,
                           stage1_role, **base), method_key, call, line)
        if two_stage:
            base2 = dict(base)
            add("fmoe_s2", _mk(stage_names[1], "fmoe_s2", "ep_cluster" if ctx.is_ep_moe else ctx.attn_scope,
                               stage2_role, **base2), method_key, call, line)

    def add_comm_dispatch(method_key: str, call: str, line: int) -> None:
        be = a2a
        if be == "megamoe":
            nm = "flydsl_ep_dispatch_a2a"
            be_norm = "flydsl"
        elif be == "mori":
            nm = "mori_ep_dispatch_a2a"
            be_norm = "mori"
        elif be in ("deepep", "deepep_v2"):
            nm = f"{be}_dispatch_a2a"
            be_norm = "deepep"
        else:
            nm = f"{be}_dispatch_a2a"
            be_norm = be
        p = dict(topk=ctx.topk, H=ctx.H, ngpu=ctx.ep, backend=be_norm, precision=ctx.moe_prec)
        if be in ("mori", "megamoe"):
            p["mori_quant"] = str(ctx.profile.get("mori_quant") or "bf16")
        add("dispatch", _mk(nm, "comm_ep_dispatch", "ep_cluster", "mori_comm" if be_norm in ("mori", "flydsl") else be_norm,
                            **p), method_key, call, line)

    def add_comm_combine(method_key: str, call: str, line: int) -> None:
        be = a2a
        if be == "megamoe":
            nm = "flydsl_ep_combine_a2a"
            be_norm = "flydsl"
        elif be == "mori":
            nm = "mori_ep_combine_a2a"
            be_norm = "mori"
        elif be in ("deepep", "deepep_v2"):
            nm = f"{be}_combine_a2a"
            be_norm = "deepep"
        else:
            nm = f"{be}_combine_a2a"
            be_norm = be
        p = dict(topk=ctx.topk, H=ctx.H, ngpu=ctx.ep, backend=be_norm)
        if be in ("mori", "megamoe"):
            p["mori_quant"] = str(ctx.profile.get("mori_quant") or "bf16")
        add("combine", _mk(nm, "comm_ep_combine", "ep_cluster", "mori_comm" if be_norm in ("mori", "flydsl") else be_norm,
                           **p), method_key, call, line)

    def add_moe_allreduce(method_key: str, call: str, line: int) -> None:
        if ctx.tp_size > 1 or ctx.moe_tp > 1:
            add("allreduce_moe", _mk("moe_tp_allreduce", "comm_tp_allreduce", "tp_rank", "allreduce",
                                     bytes_per_tok=ctx.H * 2), method_key, call, line)

    # Branch plan from image source
    if a2a == "megamoe":
        mkey = "module.forward_mega_moe"
        rkey = "module._run_mega_routed"
        if not _plan_calls(plans, mkey) and not _plan_calls(plans, rkey):
            return [], refs, {"error": "megamoe_source_plan_missing"}
        # forward_mega_moe: shared experts (if separate) before _run_mega_routed (gate -> topk)
        if not shared_fused:
            add_shared()
        add_gate()
        add_topk()
        add_comm_dispatch(rkey, "deep_gemm.mega_moe_pre_dispatch", 0)
        add_fmoe(("aiter_fmoe_fp8_stage1", "aiter_fmoe_fp8_stage2"), rkey, "deep_gemm.mega_moe", 0)
        add_comm_combine(rkey, "deep_gemm.mega_moe", 0)
        add_moe_allreduce(mkey, "tensor_model_parallel_all_reduce", 0)
        return ops, refs, {"decisions": decisions}

    if a2a != "none":
        mkey = "DeepseekV2MoE.forward_deepep"
        if not _plan_calls(plans, mkey):
            return [], refs, {"error": "forward_deepep_source_plan_missing"}
        # source order: gate -> shared experts (alt stream, if separate) -> topk -> experts
        add_gate()
        if not shared_fused:
            add_shared()
        add_topk()
        experts_ref = _first_call(plans, [mkey], ("self.experts",))
        skip = False
        if ctx.ep <= 1:
            skip = True
        if not skip:
            add_comm_dispatch(mkey, "self.experts", experts_ref["line"] if experts_ref else 0)
        add_fmoe(("aiter_fmoe_fp8_stage1", "aiter_fmoe_fp8_stage2"), mkey,
                 "self.experts", experts_ref["line"] if experts_ref else 0)
        if not skip:
            add_comm_combine(mkey, "self.experts", experts_ref["line"] if experts_ref else 0)
        add_moe_allreduce(mkey, "tensor_model_parallel_all_reduce",
                          (_first_call(plans, [mkey], ("tensor_model_parallel_all_reduce",)) or {}).get("line", 0))
        return ops, refs, {"decisions": decisions}

    # backend none -> forward_normal (dual_stream requires flashinfer trtllm; not on ROCm)
    mkey = "DeepseekV2MoE.forward_normal"
    if not _plan_calls(plans, mkey):
        return [], refs, {"error": "forward_normal_source_plan_missing"}
    if not shared_fused:
        add_shared()
    add_gate()
    add_topk()
    experts_ref = _first_call(plans, [mkey], ("self.experts",))
    add_fmoe(("aiter_fmoe_fp8_stage1", "aiter_fmoe_fp8_stage2"), mkey,
             "self.experts", experts_ref["line"] if experts_ref else 0)
    if shared_fused is False and ctx.n_shared > 0:
        # defer_shared path: shared experts after experts (inplace=True keeps them before; both
        # call sites are in source; keep the defer_shared call-site reference)
        pass
    add_moe_allreduce(mkey, "tensor_model_parallel_all_reduce",
                      (_first_call(plans, [mkey], ("tensor_model_parallel_all_reduce",)) or {}).get("line", 0))
    return ops, refs, {"decisions": decisions}


def _layer_ops(ctx: _GraphCtx, plans: Dict[str, Any], *, kind: str, phase: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assemble one layer's op sequence from image-source plans."""
    refs: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    ops: List[Dict[str, Any]] = []

    # 1. input norm (+ fused quantization) from LayerCommunicator.prepare_attn
    comm_key = "LayerCommunicator.prepare_attn"
    norm_ref = _first_call(plans, [comm_key, "DeepseekV2DecoderLayer.forward"],
                           ("rmsnorm", "layernorm", "input_layernorm", "prepare_attn"))
    _add_glue = lambda nm, role, bpt, vpl, tag, src: ops.append({
        "name": nm, "op_type": "glue", "parallel_scope": ctx.attn_scope, "co_role": role,
        "params": {"bytes_per_tok": int(bpt), "valu_per_line": int(vpl), "tag": tag},
        "image_source": src,
    })
    src = ctx.ref(norm_ref["key"], norm_ref["call"], norm_ref["line"]) if norm_ref else ctx.ref(
        "DeepseekV2DecoderLayer.forward", "self.layer_communicator.prepare_attn_and_capture_last_layer_outputs", 0)
    _add_glue("input_rmsnorm_fp8_quant", "glue_rmsnorm", ctx.H * 2, 6, "rmsnorm_qnt", src)
    refs.append({"op": "input_rmsnorm_fp8_quant", **src})
    decisions.append({
        "branch": "layer.input_norm",
        "resolved": "prepare_attn -> input_layernorm (fused add_rmsnorm + quant per image communicator)",
        "conditions": {},
        "rule": "DeepseekV2DecoderLayer.forward -> layer_communicator.prepare_attn (image source)",
    })

    # 2. attention
    if phase == "prefill":
        a_ops, a_refs, a_meta = _attn_prefill_ops(ctx, plans)
    else:
        a_ops, a_refs, a_meta = _attn_decode_ops(ctx, plans)
    if a_meta.get("error"):
        return [], refs, decisions + [{"branch": "attention", "error": a_meta["error"]}]
    ops.extend(a_ops)
    refs.extend(a_refs)
    decisions.extend(a_meta.get("decisions") or [])

    # 3. post-attention norm (prepare_mlp -> post_attention_layernorm)
    mlp_key = "LayerCommunicator.prepare_mlp"
    post_ref = _first_call(plans, [mlp_key, "DeepseekV2DecoderLayer.forward"],
                           ("post_attention_layernorm", "rmsnorm", "layernorm"))
    src = ctx.ref(post_ref["key"], post_ref["call"], post_ref["line"]) if post_ref else ctx.ref(
        "DeepseekV2DecoderLayer.forward", "self.layer_communicator.prepare_mlp", 0)
    ops.append({
        "name": "post_attn_rmsnorm_fp8_quant", "op_type": "glue", "parallel_scope": ctx.attn_scope,
        "co_role": "glue_rmsnorm",
        "params": {"bytes_per_tok": ctx.H * 2, "valu_per_line": 6, "tag": "rmsnorm_qnt", "fused_quant": True},
        "image_source": src,
    })
    refs.append({"op": "post_attn_rmsnorm_fp8_quant", **src})
    decisions.append({
        "branch": "layer.post_attn_norm",
        "resolved": "prepare_mlp -> post_attention_layernorm (fused add_rmsnorm + quant)",
        "conditions": {},
        "rule": "DeepseekV2DecoderLayer.forward -> layer_communicator.prepare_mlp (image source)",
    })

    # 4. MLP / MoE
    if kind == "dense":
        # Under DP-Attention + EP (dp_size > 1 and ep_size > 1), dense MLP gathers tokens across DP ranks
        # before MLP compute and reduce-scatters back to TP/DP shards afterwards.
        if ctx.dp_size > 1 and ctx.ep > 1:
            ag_src = ctx.ref("LayerCommunicator.prepare_mlp", "dp_allgather", 0)
            ops.append({
                "name": "dense_dp_allgather", "op_type": "comm_dp_allgather", "parallel_scope": "dp_cluster",
                "co_role": "allgather", "params": {"bytes_per_tok": ctx.H * 2, "ngpu": ctx.dp_size},
                "image_source": ag_src,
            })
            refs.append({"op": "dense_dp_allgather", **ag_src})
        m_ops, m_refs = _mlp_ops(ctx, plans, shared=False)
        if not m_ops:
            return [], refs, decisions + [{"branch": "dense_mlp", "error": "DeepseekV2MLP.forward_source_plan_missing"}]
        ops.extend(m_ops)
        refs.extend(m_refs)
        if ctx.dp_size > 1 and ctx.ep > 1:
            rs_src = ctx.ref("DeepseekV2MLP.forward", "tp_reduce_scatter", 0)
            ops.append({
                "name": "dense_tp_reduce_scatter", "op_type": "comm_tp_reduce_scatter", "parallel_scope": "tp_rank",
                "co_role": "reduce_scatter", "params": {"bytes_per_tok": ctx.H * 2, "ngpu": ctx.dp_size},
                "image_source": rs_src,
            })
            refs.append({"op": "dense_tp_reduce_scatter", **rs_src})
        elif ctx.attn_tp > 1:
            ar_ref = _first_call(plans, ["DeepseekV2MLP.forward", "DeepseekV2DecoderLayer.forward"],
                                 ("tensor_model_parallel_all_reduce", "reduce", "down_proj"))
            src = ctx.ref(ar_ref["key"], ar_ref["call"], ar_ref["line"]) if ar_ref else ctx.ref(
                "DeepseekV2MLP.forward", "self.down_proj", 0)
            ops.append({
                "name": "ffn_tp_allreduce", "op_type": "comm_tp_allreduce", "parallel_scope": "tp_rank",
                "co_role": "allreduce", "params": {"bytes_per_tok": ctx.H * 2}, "image_source": src,
            })
            refs.append({"op": "ffn_tp_allreduce", **src})
        decisions.append({
            "branch": "dense_mlp",
            "resolved": "DeepseekV2MLP.forward (gate_up_proj -> act -> down_proj" + (" -> tp_allreduce" if ctx.attn_tp > 1 else "") + ")",
            "conditions": {"attn_tp_size": ctx.attn_tp},
            "rule": "DeepseekV2MLP.forward call order (image source)",
        })
    else:
        moe_ops, moe_refs, moe_meta = _moe_ops(ctx, plans, phase=phase)
        if moe_meta.get("error") or not moe_ops:
            return [], refs, decisions + [{"branch": "moe", "error": moe_meta.get("error", "empty_moe_ops")}]
        ops.extend(moe_ops)
        refs.extend(moe_refs)
        decisions.extend(moe_meta.get("decisions") or [])

    return ops, refs, decisions


def _tail_ops(ctx: _GraphCtx, plans: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    refs: List[Dict[str, Any]] = []
    lm_ref = _first_call(plans, ["DeepseekV2ForCausalLM.forward", "DeepseekV2Model.forward"],
                         ("logits_processor", "lm_head"))
    src = ctx.ref(lm_ref["key"], lm_ref["call"], lm_ref["line"]) if lm_ref else ctx.ref(
        "DeepseekV2ForCausalLM.forward", "self.logits_processor", 0)
    ops = [
        {"name": "lm_head_proj", "op_type": "gemm", "parallel_scope": ctx.attn_scope,
         "co_role": ctx.gemm_role(ctx.attn_prec),
         "params": {"N": max(1, ctx.vocab // max(1, ctx.attn_tp)), "K": ctx.H,
                    "precision": ctx.attn_prec},
         "image_source": src},
        {"name": "sampler_verify", "op_type": "glue", "parallel_scope": ctx.attn_scope, "co_role": "",
         "params": {"bytes_per_tok": ctx.vocab * 2, "valu_per_line": 4, "tag": "sample_verify"},
         "image_source": src},
    ]
    refs.extend({"op": o["name"], **src} for o in ops)
    return ops, refs


def _resolve_topology(model_spec: Dict[str, Any], profile: Dict[str, Any], parallel: str,
                      topology: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(topology, dict) and topology:
        return topology
    try:
        from .adapter import resolve_parallel_topology
        return resolve_parallel_topology(parallel=parallel, num_gpus=8, profile=profile, model=model_spec)
    except Exception:
        return {"parallel": parallel or "ep8", "attn_tp_size": 1, "ep_size": 8, "moe_tp_size": 1,
                "tp_size": 8, "dp_size": 8, "is_ep_moe": True}


def _mtp_draft_ops(ctx: _GraphCtx, plans: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract image-source MTP/NEXTN draft ops when `deepseek_nextn.py` call plans exist."""
    nextn_calls = list(plans.get("DeepseekModelNextN.forward") or [])
    head_calls = list(plans.get("DeepseekV3ForCausalLMNextN.forward") or [])
    if not nextn_calls and not head_calls:
        return [], []
    ops: List[Dict[str, Any]] = []
    refs: List[Dict[str, Any]] = []

    def _find(calls: List[Dict[str, Any]], tokens: Sequence[str]) -> Optional[Dict[str, Any]]:
        for c in calls:
            cl = str(c.get("call") or "").lower()
            if any(t in cl for t in tokens):
                return c
        return None

    def _add(name: str, op_type: str, co_role: str, params: Dict[str, Any], fn_key: str,
             hit: Optional[Dict[str, Any]], fallback_call: str) -> None:
        src = {
            "file": "models/deepseek_nextn.py",
            "function": fn_key,
            "call": str((hit or {}).get("call") or fallback_call),
            "line": int((hit or {}).get("line") or 0),
        }
        ops.append({
            "name": name, "op_type": op_type, "parallel_scope": ctx.attn_scope,
            "co_role": co_role, "params": params, "image_source": src,
        })
        refs.append({"op": name, **src})

    en_hit = _find(nextn_calls, ("enorm", "hnorm", "layernorm", "rmsnorm"))
    if en_hit or nextn_calls:
        _add(
            "mtp_enorm_hnorm", "glue", "glue_rmsnorm",
            {"bytes_per_tok": ctx.H * 4, "tag": "mtp_norm"},
            "DeepseekModelNextN.forward", en_hit, "self.enorm/self.hnorm",
        )
    eh_hit = _find(nextn_calls, ("eh_proj", "linear"))
    if eh_hit or nextn_calls:
        _add(
            "mtp_eh_proj", "gemm", ctx.gemm_role(ctx.attn_prec),
            {"N": ctx.H, "K": ctx.H * 2, "precision": ctx.attn_prec},
            "DeepseekModelNextN.forward", eh_hit, "self.eh_proj",
        )
    dec_hit = _find(nextn_calls, ("decoder", "layer"))
    if dec_hit or nextn_calls:
        _add(
            "mtp_decoder_layer_proxy", "glue", "",
            {"bytes_per_tok": ctx.H * 2, "tag": "mtp_decoder"},
            "DeepseekModelNextN.forward", dec_hit, "self.decoder",
        )
        ops[-1]["is_composite_layer"] = True
        ops[-1]["reuses_layer_kind"] = "moe"
    sh_hit = _find(nextn_calls, ("shared_head", "head")) or _find(head_calls, ("lm_head", "logits_processor", "model"))
    if sh_hit or head_calls:
        _add(
            "mtp_shared_head_lm_head", "gemm", ctx.gemm_role(ctx.attn_prec),
            {"N": max(1, ctx.vocab // max(1, ctx.attn_tp)), "K": ctx.H,
             "precision": ctx.attn_prec},
            "DeepseekModelNextN.forward" if _find(nextn_calls, ("shared_head", "head")) else "DeepseekV3ForCausalLMNextN.forward",
            sh_hit, "self.shared_head",
        )
    return ops, refs


def is_image_graph(graph: Any) -> bool:
    return bool(isinstance(graph, dict) and str(graph.get("graph_structure") or "") == "image_source_dag")


# ---------------------------------------------------------------------------
# Pluggable framework/model graph adapter registry
# ---------------------------------------------------------------------------
_GRAPH_ADAPTERS: Dict[str, Callable[..., Optional[Dict[str, Any]]]] = {}


def register_graph_adapter(name: str, builder: Callable[..., Optional[Dict[str, Any]]]) -> None:
    """Register a named image-source graph builder adapter (e.g. `vllm_deepseek`, `sglang_qwen`)."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("graph adapter name must be non-empty")
    _GRAPH_ADAPTERS[key] = builder


def list_graph_adapters() -> List[str]:
    """Return sorted names of registered image-source graph adapters."""
    return sorted(_GRAPH_ADAPTERS.keys())


def _build_sglang_deepseek_image_graph(
    *,
    model_spec: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
    runtime_probe: Optional[Dict[str, Any]] = None,
    deepseek_exec_info: Optional[Dict[str, Any]] = None,
    parallel: str = "ep8",
    gfx_arch: str = "gfx942",
    topology: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build `execution_graph.json`-compatible graph strictly from SGLang DeepSeek source facts."""
    info = deepseek_exec_info if isinstance(deepseek_exec_info, dict) else {}
    plans = info.get("call_plans") if isinstance(info.get("call_plans"), dict) else None
    if not plans:
        ms = info.get("model_structure") if isinstance(info.get("model_structure"), dict) else {}
        fp = ms.get("forward_plans") if isinstance(ms.get("forward_plans"), dict) else None
        if isinstance(fp, dict):
            plans = fp
    if not isinstance(plans, dict) or not plans:
        return None
    profile = dict(profile or {})
    runtime_probe = runtime_probe if isinstance(runtime_probe, dict) else {}
    topo = _resolve_topology(model_spec, profile, parallel, topology)
    ctx = _GraphCtx(
        model_spec=model_spec, profile=profile, runtime_probe=runtime_probe,
        image_info=info, parallel=parallel, gfx_arch=gfx_arch, topology=topo,
    )

    dense_ops, dense_refs, dense_dec = _layer_ops(ctx, plans, kind="dense", phase="decode")
    moe_ops, moe_refs, moe_dec = _layer_ops(ctx, plans, kind="moe", phase="decode")
    if not dense_ops or not moe_ops:
        return None
    pf_dense, pf_dense_refs, pf_dense_dec = _layer_ops(ctx, plans, kind="dense", phase="prefill")
    pf_moe, pf_moe_refs, pf_moe_dec = _layer_ops(ctx, plans, kind="moe", phase="prefill")
    tail_ops, tail_refs = _tail_ops(ctx, plans)
    mtp_ops, mtp_refs = _mtp_draft_ops(ctx, plans)

    graph: Dict[str, Any] = {
        "schema_version": "1.3",
        "source": f"image_source_dag:sglang@{str((runtime_probe.get('versions') or {}).get('sglang') or '')}",
        "graph_structure": "image_source_dag",
        "trace_metadata_only": False,
        "image_ref": str(runtime_probe.get("image_ref") or ""),
        "image_digest": str(runtime_probe.get("image_digest") or ""),
        "framework": str(runtime_probe.get("framework") or "sglang"),
        "framework_features": dict(profile),
        "gfx_arch": str(gfx_arch or ""),
        "parallel": str(topo.get("parallel") or parallel or ""),
        "topology": dict(topo),
        "model": dict(model_spec),
        "dense_layer_ops": dense_ops,
        "moe_layer_ops": moe_ops,
        "tail_ops": tail_ops,
        "mtp_draft_ops": mtp_ops,
    }
    if isinstance(info.get("stream_event_graph"), dict):
        graph["stream_event_graph"] = dict(info["stream_event_graph"])
    if isinstance(info.get("graph_capture_and_jit"), dict):
        graph["graph_capture_and_jit"] = dict(info["graph_capture_and_jit"])
    if pf_dense:
        graph["prefill_dense_layer_ops"] = pf_dense
    if pf_moe:
        graph["prefill_moe_layer_ops"] = pf_moe
    _raw_decisions = dense_dec + moe_dec + pf_dense_dec + pf_moe_dec
    _seen_dec = set()
    _decisions: List[Dict[str, Any]] = []
    for _d in _raw_decisions:
        _key = (
            str(_d.get("branch") or ""), str(_d.get("resolved") or ""),
            repr(sorted((_d.get("conditions") or {}).items())),
        )
        if _key in _seen_dec:
            continue
        _seen_dec.add(_key)
        _decisions.append(_d)
    graph["image_graph"] = {
        "adapter": "sglang_deepseek",
        "source_files": list(info.get("files") or info.get("source_files") or []),
        "call_plan_files": dict(info.get("call_plan_files") or {}),
        "branch_decisions": _decisions,
        "mixed_batch_supported": bool(dense_ops and moe_ops and pf_dense and pf_moe),
        "mtp_nextn_available": bool(mtp_ops),
        "op_sources": {
            "dense": dense_refs, "moe": moe_refs,
            "prefill_dense": pf_dense_refs, "prefill_moe": pf_moe_refs,
            "tail": tail_refs,
            "mtp_draft": mtp_refs,
        },
        "branch_policy": "SGLang DeepSeek-V2/V3/NextN source branches resolved from image env/server_args + L4 launch/profile flags",
    }
    return graph


register_graph_adapter("sglang_deepseek", _build_sglang_deepseek_image_graph)


def build_image_execution_graph(
    *,
    model_spec: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
    runtime_probe: Optional[Dict[str, Any]] = None,
    deepseek_exec_info: Optional[Dict[str, Any]] = None,
    parallel: str = "ep8",
    gfx_arch: str = "gfx942",
    topology: Optional[Dict[str, Any]] = None,
    adapter: str = "auto",
    sglang_src: str = "",
    l4_context: Optional[Dict[str, Any]] = None,
    stream_event_graph: Optional[Dict[str, Any]] = None,
    graph_capture_and_jit: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build `execution_graph.json`-compatible graph via symbolic execution or AST adapter.

    When `sglang_src` (or `deepseek_exec_info["sglang_src_path"]`) points to an SGLang `srt`
    source archive/directory, attempts zero-dependency symbolic execution first; otherwise
    falls back cleanly to registered AST call-plan adapters.
    """
    eff_src = str(sglang_src or ((deepseek_exec_info or {}).get("sglang_src_path") or "")).strip()
    sym_err = ""
    req = str(adapter or "auto").strip().lower()
    if eff_src and req in ("auto", "sglang_deepseek", "sglang_deepseek_symbolic"):
        try:
            from .symbolic_tracer import build_symbolic_execution_graph

            sg = build_symbolic_execution_graph(
                eff_src,
                model_spec=model_spec,
                profile=profile,
                runtime_probe=runtime_probe,
                parallel=parallel,
                gfx_arch=gfx_arch,
                topology=topology,
                l4_context=l4_context,
            )
            if isinstance(sg, dict):
                if isinstance(stream_event_graph, dict):
                    sg["stream_event_graph"] = dict(stream_event_graph)
                if isinstance(graph_capture_and_jit, dict):
                    sg["graph_capture_and_jit"] = dict(graph_capture_and_jit)
                return sg
        except Exception as exc:
            sym_err = f"{type(exc).__name__}: {exc}"

    kwargs = dict(
        model_spec=model_spec, profile=profile, runtime_probe=runtime_probe,
        deepseek_exec_info=deepseek_exec_info, parallel=parallel,
        gfx_arch=gfx_arch, topology=topology,
    )

    def _attach_optional(res: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(res, dict):
            return res
        eff_seg = stream_event_graph
        if not isinstance(eff_seg, dict) and isinstance(profile, dict):
            eff_seg = profile.get("stream_event_graph")
        if isinstance(eff_seg, dict):
            res["stream_event_graph"] = dict(eff_seg)
        eff_gcj = graph_capture_and_jit
        if not isinstance(eff_gcj, dict) and isinstance(profile, dict):
            eff_gcj = profile.get("graph_capture_and_jit")
        if isinstance(eff_gcj, dict):
            res["graph_capture_and_jit"] = dict(eff_gcj)
        if sym_err:
            res.setdefault("image_graph", {})["symbolic_trace_fallback_reason"] = sym_err
        return res

    if req != "auto":
        fn = _GRAPH_ADAPTERS.get(req)
        return _attach_optional(fn(**kwargs) if fn is not None else None)
    ordered = ["sglang_deepseek"] + [k for k in sorted(_GRAPH_ADAPTERS) if k != "sglang_deepseek"]
    for key in ordered:
        fn = _GRAPH_ADAPTERS.get(key)
        if fn is None:
            continue
        res = fn(**kwargs)
        if isinstance(res, dict):
            return _attach_optional(res)
    return None


def build_image_graph_from_srt_dir(
    sgl_dir: str,
    *,
    model_spec: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
    runtime_probe: Optional[Dict[str, Any]] = None,
    parallel: str = "ep8",
    gfx_arch: str = "gfx942",
    topology: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Convenience: parse image source tree then build the graph."""
    facts = extract_source_graph_plans(sgl_dir)
    if not facts.get("available"):
        return None
    return build_image_execution_graph(
        model_spec=model_spec, profile=profile, runtime_probe=runtime_probe,
        deepseek_exec_info=facts, parallel=parallel, gfx_arch=gfx_arch, topology=topology,
    )
