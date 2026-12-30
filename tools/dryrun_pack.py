#!/usr/bin/env python3
"""
dryrun_pack.py — Zero-GPU dry-run capture pack for HeteroSim-GPU L1~L4 simulation.

Given one SGLang/vLLM Docker image, one launch command and one 8-GPU parallelism topology,
this tool pre-collects everything the four simulator layers can consume without an AMD GPU:

  <out-dir>/
    dryrun_pack.json          # index: target, L1/L2/L3/L4 plans, gaps, provenance
    runtime_probe.json        # CPU-only container probe: versions, ServerArgs defaults, image paths
    framework_profile.json    # L3: framework profile (image AST + image env + python probe + launch cmd)
    execution_graph.json      # L3: per-layer DAG (+ container ATen meta-probe annotations, honestly labelled)
    framework_bundle.json     # L3: FrameworkBundle (topology, HBM/KV budget, DAG, provenance)
    traces/<role>.htr         # L1/L2: compact .htr traces per bound .co role (optional, default on)
    isa_path/                 # L1/L2: full execution-path ISA pack (isa_path.json + co/ + htr/), all backends
    sglang_kernels_registry.json # L2: sglang.kernels metadata inventory (245 ops; backends/targets; HIP view)
    report.md                 # human-readable summary

Layers:
  L1 (microarch)      : gpu_config (CU/freq/role->.co), .htr traces, primary-loop facts
  L2 (kernel_isa)     : per-role .co binding/audit, per-op parameters (shapes, precision, scope)
  L3 (framework_graph): profile + DAG + bundle (HBM/KV budget, topology, provenance)
  L4 (serving)        : workload + serving assumptions derived from profile/budget

Honesty contract: this is a *dry-run* (no kernel executes). Kernel durations, per-PC hit counts
and real per-wave addresses cannot be produced without a GPU; the pack lists them under `gaps`
with the exact on-GPU commands that would fill them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SCHEMA = "hsim.dryrun_pack.v1"

GPU_GFX = {
    "mi300x": "gfx942", "mi325x": "gfx942",
    "mi350x": "gfx950", "mi355x": "gfx950",
}


def _log(msg):
    print(f"[dryrun-pack] {msg}", flush=True)


def _sha256(path, limit=16 * 1024 * 1024):
    try:
        if os.path.getsize(path) > limit:
            return ""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return ""


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def _resolve_existing(rel_or_name, extra_dirs=()):
    """Resolve a manifest path (repo-relative, absolute, or bare filename) to an existing file."""
    if not rel_or_name:
        return ""
    if os.path.isabs(rel_or_name) and os.path.isfile(rel_or_name):
        return rel_or_name
    cands = [
        os.path.join(REPO_ROOT, rel_or_name),
        os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "real_aiter_co", os.path.basename(rel_or_name)),
        os.path.join(REPO_ROOT, "tools", "real_aiter_co", os.path.basename(rel_or_name)),
    ]
    for d in extra_dirs:
        cands.append(os.path.join(d, os.path.basename(rel_or_name)))
    for c in cands:
        if os.path.isfile(c):
            return c
    return ""


# ---------------------------------------------------------------------------
# L3: container dry-run (ATen meta probe via TorchDispatchMode)
# ---------------------------------------------------------------------------
def _run_container_sglang_dryrun(image, out_json_abs, model, parallel, arch, manifest_rel,
                                 launch_cmd, framework="sglang", timeout_s=420):
    """Run tools/framework_dryrun_tracer.py inside the image (CPU-only) and write the graph JSON."""
    rel_out = os.path.relpath(out_json_abs, REPO_ROOT).replace("\\", "/")
    mode = "sglang-dryrun" if framework == "sglang" else "vllm-dryrun"
    base_cmd = [
        "docker", "run", "--rm",
        "-e", "HOME=/tmp",
        "-v", f"{REPO_ROOT}:/work", "-w", "/work",
        "--entrypoint", "python3", image,
        "/work/tools/framework_dryrun_tracer.py", "--mode", mode,
        "--model", str(model), "--parallel", str(parallel), "--arch", str(arch),
        "--manifest", f"/work/{manifest_rel}", "--out", f"/work/{rel_out}",
    ]
    if launch_cmd:
        base_cmd += ["--launch-cmd", launch_cmd]

    # Prefer running as the host uid so the container does not leave root-owned files behind.
    user_cmd = base_cmd[:3] + ["--user", f"{os.getuid()}:{os.getgid()}"] + base_cmd[3:]
    last_err = ""
    for cmd in (user_cmd, base_cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:  # docker missing / timeout
            last_err = f"{type(exc).__name__}: {exc}"
            continue
        if p.returncode == 0 and os.path.isfile(out_json_abs):
            return {"ok": True, "output": out_json_abs, "stderr_tail": (p.stderr or "")[-400:]}
        last_err = f"rc={p.returncode}: {(p.stderr or p.stdout or '')[-500:]}"
    return {"ok": False, "error": last_err}


def _run_isa_path_pack(image, out_dir_abs, gfx, timeout_s=1200):
    """Run modules/kernel_isa/src/isa_path_pack.py inside the image (zero GPU) to build a .co + .htr
    for EVERY operator on the execution path (aiter/sgl_kernel/triton/hipcc/torch ATen/rocBLAS)."""
    rel_out = os.path.relpath(out_dir_abs, REPO_ROOT).replace("\\", "/")
    base_cmd = [
        "docker", "run", "--rm",
        "-e", "HOME=/tmp",
        "-v", f"{REPO_ROOT}:/work", "-w", "/work",
        "--entrypoint", "python3", image,
        "/work/modules/kernel_isa/src/isa_path_pack.py",
        "--pack-dir", rel_out, "--arch", gfx, "--image", image,
        "--cache-dir", "runs/_isa_cache",
    ]
    user_cmd = base_cmd[:3] + ["--user", f"{os.getuid()}:{os.getgid()}"] + base_cmd[3:]
    last_err = ""
    for cmd in (user_cmd, base_cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            continue
        if p.returncode == 0:
            jp = os.path.join(out_dir_abs, "isa_path", "isa_path.json")
            if os.path.isfile(jp):
                try:
                    with open(jp, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception as exc:
                    last_err = f"cannot parse isa_path.json: {exc}"
                    continue
        last_err = f"rc={p.returncode}: {(p.stderr or p.stdout or '')[-600:]}"
    return {"error": last_err}


# ---------------------------------------------------------------------------
# L2 / L1 plan
# ---------------------------------------------------------------------------
def _collect_l2_l1_plan(bundle_dict, manifest_path, out_dir, gpu, gpus, emit_htr=True,
                        htr_ctas=16, htr_waves=4, htr_loop_iters=2, gpu_cfg=None):
    eg = bundle_dict.get("execution_graph") or {}
    gfx = bundle_dict.get("gfx_arch") or "gfx942"

    manifest = {}
    if manifest_path and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}
    best = (manifest.get("best_by_arch") or {}).get(gfx, {})
    by_path = {}
    by_name = {}
    for role, ent in best.items():
        p = str(ent.get("path") or "").replace("\\", "/")
        if p:
            by_path[p] = (role, ent)
        fn = ent.get("filename") or os.path.basename(p)
        if fn:
            by_name[fn] = (role, ent)

    isa = None
    try:
        from modules.kernel_isa.src import isa_extractor as isa  # noqa: F401
    except Exception as exc:
        if emit_htr:
            _log(f"WARN: isa_extractor unavailable, skip .htr emission: {exc}")
        isa = None

    trace_dir = os.path.join(out_dir, "traces")

    def _entry_for(bound):
        ent = None
        norm = str(bound or "").replace("\\", "/")
        if norm in by_path:
            ent = by_path[norm]
        else:
            bn = os.path.basename(norm)
            if bn in by_name:
                ent = by_name[bn]
        return ent

    ops_out = []
    roles = {}
    for grp in ("dense_layer_ops", "moe_layer_ops", "tail_ops", "mtp_draft_ops"):
        for op in (eg.get(grp) or []):
            pairs = [(op.get("co_role") or "", op.get("bound_co") or "")]
            if op.get("prefill_co_role") or op.get("bound_prefill_co"):
                pairs.append((op.get("prefill_co_role") or "", op.get("bound_prefill_co") or ""))
            # If the manifest has no role entry, fall back to the role->.co filename mapping
            # carried by kernel_isa gpu_registry (e.g. fmoe_fp8_s2 -> fmoe_stage1_fp8_128x128_pf3.co).
            pairs_fb = []
            for role, bound in pairs:
                fb = ""
                if not bound and role and isinstance((gpu_cfg or {}).get(role), str):
                    cand = gpu_cfg.get(role)
                    if cand.endswith(".co") and _resolve_existing(cand):
                        fb = cand
                pairs_fb.append((role, bound, fb))
            main_role, main_bound, main_fb = pairs_fb[0]
            eff_main_bound = main_bound or main_fb
            rec = {
                "group": grp,
                "name": op.get("name"),
                "op_type": op.get("op_type"),
                "parallel_scope": op.get("parallel_scope"),
                "co_role": op.get("co_role") or "",
                "bound_co": eff_main_bound,
                "binding_source": ("manifest" if main_bound else ("gpu_registry_fallback" if main_fb else "")),
                "bound_co_exists": bool(eff_main_bound and _resolve_existing(eff_main_bound)),
                "tile": op.get("tile"),
                "params": op.get("params") or {},
            }
            if op.get("prefill_co_role") or op.get("bound_prefill_co"):
                pr_role, pr_bound, pr_fb = pairs_fb[1]
                rec["prefill_co_role"] = pr_role
                rec["bound_prefill_co"] = pr_bound or pr_fb
                rec["bound_prefill_co_exists"] = bool((pr_bound or pr_fb) and _resolve_existing(pr_bound or pr_fb))
            ops_out.append(rec)

            for role, bound, fb in pairs_fb:
                eff = bound or fb
                if not role and not eff:
                    continue
                key = role or os.path.basename(eff)
                ent = roles.setdefault(key, {"role": key, "bound_co": eff, "ops": []})
                if eff and not ent["bound_co"]:
                    ent["bound_co"] = eff
                if op.get("name") and op["name"] not in ent["ops"]:
                    ent["ops"].append(op["name"])

    roles_out = {}
    for key in sorted(roles):
        ent = roles[key]
        bound = ent["bound_co"]
        path = _resolve_existing(bound)
        item = {
            "role": key,
            "bound_co": bound,
            "exists": bool(path),
            "ops": ent["ops"],
        }
        if path:
            item["resolved_path"] = os.path.relpath(path, REPO_ROOT).replace("\\", "/")
            item["size_bytes"] = os.path.getsize(path)
        m = _entry_for(bound)
        if m:
            mrole, ment = m
            item["manifest_role"] = mrole
            for k in ("tile_bm", "tile_bn", "tile_bk", "precision", "mla_qh", "head_dim", "q_seqlen"):
                if ment.get(k) is not None:
                    item[k] = ment.get(k)
            if isinstance(ment.get("audit"), dict):
                item["audit"] = ment["audit"]
        if path and isa is not None:
            try:
                item["primary_loop"] = isa.inspect_co_primary_loop(path)
            except Exception as exc:
                item["primary_loop_error"] = f"{type(exc).__name__}: {exc}"
            if emit_htr:
                try:
                    os.makedirs(trace_dir, exist_ok=True)
                    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
                    htr_path = os.path.join(trace_dir, f"{safe}.htr")
                    meta, ops, summary = isa.parse_co_file_cached(
                        path, loop_iters=htr_loop_iters, cfg_mode=True, primary_loop_only=True
                    )
                    isa.emit_htr(
                        htr_path, meta, ops, gpus=1, ctas_per_gpu=htr_ctas,
                        waves_per_cta=htr_waves, compact=True,
                    )
                    item["htr"] = os.path.relpath(htr_path, out_dir).replace("\\", "/")
                    item["htr_bytes"] = os.path.getsize(htr_path)
                    item["htr_kernel"] = meta.get("kernel_name")
                    item["isa_summary"] = {
                        k: v for k, v in summary.items()
                        if isinstance(v, (int, float, bool, str))
                    }
                except Exception as exc:
                    item["htr_error"] = f"{type(exc).__name__}: {exc}"
        roles_out[key] = item

    compute_types = {"gemm", "bmm", "mla_absorb", "mla_attn", "gqa_attn", "fmoe", "fmoe_s2", "topk",
                     "comm_tp_allreduce", "comm_ep_dispatch", "comm_ep_combine"}
    missing_bound = sorted({o["name"] for o in ops_out
                            if o["op_type"] in compute_types and not o["bound_co"]})
    missing_files = sorted({k for k, v in roles_out.items()
                            if v["bound_co"] and not v["exists"]})
    no_co_roles = sorted({o["co_role"] for o in ops_out
                          if o["op_type"] in compute_types and not o["bound_co"]})

    return {
        "manifest": os.path.relpath(manifest_path, REPO_ROOT).replace("\\", "/") if manifest_path else "",
        "gfx_arch": gfx,
        "roles": roles_out,
        "ops": ops_out,
        "coverage": {
            "ops_total": len(ops_out),
            "ops_with_bound_co": sum(1 for o in ops_out if o["bound_co"]),
            "ops_with_existing_co": sum(1 for o in ops_out if o["bound_co_exists"]),
            "roles_total": len(roles_out),
            "roles_with_existing_co": sum(1 for v in roles_out.values() if v["exists"]),
            "roles_missing_files": missing_files,
            "compute_ops_without_bound_co": missing_bound,
            "compute_roles_without_bound_co": no_co_roles,
        },
        "l1_inputs": {
            "gpu": gpu,
            "gpus": gpus,
            "gfx_arch": gfx,
            "htr_params": {"ctas": htr_ctas, "waves": htr_waves, "loop_iters": htr_loop_iters,
                           "compact": True, "cfg": True, "primary_loop_only": True},
            "traces": {k: os.path.join("traces", os.path.basename(v["htr"]))
                       for k, v in roles_out.items() if v.get("htr")},
        },
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _write_report(path, pack):
    t = pack["target"]
    l3 = pack["l3"]
    l2 = pack["l2"]
    cov = l2.get("coverage", {})
    gpu = (pack.get("l1") or {}).get("inputs", {})
    lines = [
        f"# Dry-run capture pack — {t.get('framework')} | {t.get('model')} | {t.get('gpu')} × {t.get('gpus')} | {t.get('parallel')}",
        "",
        f"- Image: `{t.get('image')}`",
        f"- Launch command: `{t.get('launch_cmd')}`",
        f"- Generated: {pack.get('generated_at')}",
        "",
        "## L3 Framework / graph",
        f"- Framework versions: `{json.dumps(l3.get('framework_versions', {}), ensure_ascii=False)}`",
        f"- Profile coverage: {l3.get('profile_coverage', {}).get('extracted_fields')}/{l3.get('profile_coverage', {}).get('total_tracked_fields')} "
        f"({l3.get('profile_coverage', {}).get('coverage_pct')}%)",
        f"- Graph: `{l3.get('graph_source')}` | ATen probe ops: {l3.get('aten_probe_ops')}",
        f"- Topology: attn_tp={l3.get('topology', {}).get('attn_tp_size')} dp={l3.get('topology', {}).get('dp_size')} "
        f"ep={l3.get('topology', {}).get('ep_size')} moe_tp={l3.get('topology', {}).get('moe_tp_size')} pp={l3.get('topology', {}).get('pp_size')}",
        "",
        "## HBM / KV budget (per GPU)",
        "| metric | value |",
        "| :--- | ---: |",
    ]
    de = l3.get("deepseek_exec")
    for k in ("hbm_usable_gb", "weights_per_gpu_gb", "activation_and_graph_gb", "kv_pool_per_gpu_gb",
              "kv_bytes_per_tok_per_gpu", "max_tokens_per_gpu", "total_cluster_kv_tokens"):
        if k in (l3.get("hbm_budget") or {}):
            lines.append(f"| {k} | {l3['hbm_budget'][k]} |")
    if de:
        lines += [
            "",
            "## DeepSeek-R1 execution details (source-static, zero GPU)",
            f"- model class: `{de.get('model_class')}` | classes: {de.get('classes')} | ops in DeepSeek path: {de.get('kernels_total')}",
            f"- torch.compile: enabled={de.get('torch_compile_enabled')}",
            f"- HIP graph: decode=`{de.get('hip_graph_decode_backend')}` prefill=`{de.get('hip_graph_prefill_backend')}` "
            f"(rule: {de.get('hip_graph_prefill_disable_rule')}) -> sim `hip_graph_mode={de.get('sim_hip_graph_mode')}`, "
            f"{de.get('hip_graph_buckets_count')} decode buckets",
            f"- spec draft graph: {de.get('spec_draft_graph_enabled')} (see deepseek_exec_info.json for details)",
        ]
    lines += [
        "",
        "## L2 Kernel ISA plan",
        f"- ops: {cov.get('ops_with_bound_co')}/{cov.get('ops_total')} bound to `.co` "
        f"({cov.get('ops_with_existing_co')} with existing files)",
        f"- roles: {cov.get('roles_with_existing_co')}/{cov.get('roles_total')} with existing `.co` files",
        "",
        "| role | .co | exists | MFMA/iter | FLOPs/iter/wave | K/dst | .htr |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :--- |",
    ]
    for role, v in sorted(l2.get("roles", {}).items()):
        pl = v.get("primary_loop") or {}
        lines.append(
            f"| {role} | {os.path.basename(v.get('bound_co') or '') or '—'} | {'Y' if v.get('exists') else 'N'} "
            f"| {pl.get('prim_mfma_count', '—')} | {pl.get('prim_mfma_flops_per_wave', '—')} "
            f"| {pl.get('prim_k_per_dst', '—')} | {v.get('htr', '—')} |"
        )
    if cov.get("compute_ops_without_bound_co"):
        lines += ["", f"- ops without bound `.co`: `{', '.join(cov['compute_ops_without_bound_co'])}`"]
    if cov.get("roles_missing_files"):
        lines += [f"- roles with missing `.co` file: `{', '.join(cov['roles_missing_files'])}`"]

    isa = pack.get("isa_path")
    if isa and isa.get("summary"):
        s = isa["summary"]
        ctx = isa.get("context") or {}
        mm = ctx.get("model") or {}
        mc = ctx.get("mori") or {}
        tq = ctx.get("triton_quant") or {}
        lines += [
            "",
            "## ISA path — every execution-path op (all backends, zero GPU)",
            f"- instantiation context: model H={mm.get('H')} topk={mm.get('topk')} n_routed={mm.get('n_routed')} "
            f"precision={mm.get('precision')} ({mm.get('weight_dtype')} weights / {mm.get('hidden_dtype')} activations) "
            f"a2a={mm.get('a2a_backend')} tp/dp/ep={mm.get('tp')}/{mm.get('dp')}/{mm.get('ep')} dp_attn={mm.get('enable_dp_attention')}",
            f"- MoRI config: dispatch=`{mc.get('dispatch_kernel') or '—'}` (quant={mc.get('dispatch_quant')}) "
            f"combine=`{mc.get('combine_kernel') or '—'}` (mode={mc.get('combine_mode')}) "
            f"nic={mc.get('nic')} define=`{mc.get('nic_define') or 'none (mlx5 default)'}` "
            f"env={json.dumps(ctx.get('env_used', {}), ensure_ascii=False)}",
            f"- Triton quant spec: `{json.dumps(tq.get('instantiation', {}), ensure_ascii=False)}`",
            f"- framework ops: {s.get('framework_ops_with_htr')}/{s.get('framework_ops_unique')} with `.htr` "
            f"(unresolved={s.get('framework_ops_unresolved')}, no_kernel={s.get('framework_ops_no_kernel')}) | "
            f"aux kernels: {s.get('aux_kernels_with_htr', 0)}/{s.get('aux_kernels', 0)}",
            f"- ATen ops: {s.get('aten_ops_with_htr')}/{s.get('aten_ops_unique')} with `.htr` "
            f"(dtype/keyword specializations={s.get('aten_specializations')}, no_kernel={s.get('aten_ops_no_kernel')}, "
            f"unresolved={s.get('aten_ops_unresolved')})",
            f"- device objects: {s.get('total_co_files')} ({s.get('total_co_bytes', 0) // 1024} KB) | "
            f"`.htr` files: {s.get('total_htr')} ({s.get('total_htr_bytes', 0) // 1024} KB) | "
            f"decode mean={s.get('mean_decode_pct')}% ({s.get('decode_100pct_htr')}/{s.get('decoded_kernels')} kernels 100%)",
            f"- backends: `{json.dumps(s.get('by_backend', {}), ensure_ascii=False)}`",
            "",
            "| op | backend | source / kernel (short) | insts | decode% | .htr |",
            "| :--- | :--- | :--- | ---: | ---: | :--- |",
        ]
        for e in ((isa.get("framework_ops") or []) + (isa.get("aux_kernels") or [])
                  + (isa.get("aten_ops") or [])):
            kshort = os.path.basename(e.get("chosen_kernel") or e.get("kernel_symbol") or e.get("source") or "")
            lines.append(
                f"| {e.get('name')} | {e.get('backend')} | {kshort[:52] or '—'} | "
                f"{e.get('n_insts', '—')} | {e.get('decoded_pct', '—')} | {e.get('htr', '—')} |"
            )
        ig = isa.get("gaps") or []
        if ig:
            lines += ["", "ISA path gaps:"]
            for g in ig:
                lines.append(f"- `{g.get('op')}`: {str(g.get('reason'))[:220]}")
    elif isa and isa.get("error"):
        lines += ["", "## ISA path — failed", f"- error: {str(isa.get('error'))[:400]}"]
    kr = (pack.get("l3") or {}).get("sglang_kernels_registry")
    if kr and kr.get("n_ops"):
        lines += [
            "",
            "## SGLang unified kernel registry (metadata only, CPU-only probe)",
            f"- sglang `{kr.get('sglang_version')}`: {kr.get('n_ops')} ops / {kr.get('n_specs')} specs, "
            f"{kr.get('hip_n_ops')} HIP-eligible ops",
            f"- HIP backends: `{json.dumps(kr.get('hip_by_backend', {}), ensure_ascii=False)}`",
            f"- DeepSeek path ops matched: {kr.get('annotated_with_registry_op')}/{kr.get('annotated_ops')} "
            f"(with HIP backend: {kr.get('annotated_with_hip_backend')})",
            "",
            "| framework op | candidate registry op(s) — name hints, HIP backends |",
            "| :--- | :--- |",
        ]
        for name, a in (kr.get("annotations") or {}).items():
            if not a.get("registry_ops"):
                continue
            cells = []
            for e in a.get("entries", []):
                hb = ",".join(e.get("hip_backends") or []) or "—"
                cells.append(f"{e['op']} ({hb})")
            lines.append(f"| {name} | {'; '.join(cells)} |")
        lines += ["", f"- note: {kr.get('note')}"]
    lines += ["", "## L1 Microarch inputs",
              f"- htr_params: `{json.dumps(gpu.get('htr_params', {}), ensure_ascii=False)}`",
              f"- gpu: `{gpu.get('gpu')}` × {gpu.get('gpus')} ({gpu.get('gfx_arch')})",
              ""]
    lines += ["## L4 Serving inputs", "```json", json.dumps(pack.get("l4", {}), indent=2, ensure_ascii=False), "```", ""]
    gaps = pack.get("gaps") or []
    if gaps:
        lines += ["## Gaps (need a real GPU)", ""]
        for g in gaps:
            lines.append(f"- **{g.get('item')}**: {g.get('why')}")
            if g.get("how_to_fill"):
                lines.append(f"  - fill: `{g['how_to_fill']}`")
        lines.append("")
    lines += ["## Artifacts", ""]
    for k, v in (pack.get("artifacts") or {}).items():
        lines.append(f"- `{k}`: `{v}`")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _launch_parallel_flags(launch_cmd):
    """Best-effort extraction of parallelism flags from a framework launch command (for traceability)."""
    txt = launch_cmd or ""
    flags = {}
    for k, pat in (("tp", r"--tp-size[=\s]+(\d+)"), ("dp", r"--dp-size[=\s]+(\d+)"),
                   ("ep", r"--ep-size[=\s]+(\d+)"), ("pp", r"--pp-size[=\s]+(\d+)")):
        m = re.search(pat, txt)
        if m:
            flags[k] = int(m.group(1))
    if "--enable-dp-attention" in txt:
        flags["enable_dp_attention"] = True
    return flags


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def build_dryrun_pack(
    image,
    model="deepseek-r1-671b",
    gpu="mi300x",
    gpus=8,
    parallel="ep8",
    launch_cmd="",
    framework="",
    precision=None,
    kv_dtype=None,
    manifest_path="",
    out_dir="runs/dryrun_pack",
    probe_python=True,
    container_dryrun=True,
    emit_htr=True,
    htr_ctas=16,
    htr_waves=4,
    htr_loop_iters=2,
    concurrencies=None,
    isl=8192,
    osl=1024,
    workload_dist="inferencex",
    num_requests=0,
    mtp_k=1,
    mtp_alpha=0.80,
    prefix_hit_rate=0.0,
    seed=42,
    workload_mode="closed-loop",
    arch="",
    isa_path=True,
    isa_path_timeout=1200,
):
    from modules.framework_graph.src.image_extractor import (
        _run_cpu_python_probe_in_docker,  # zero-GPU CPU probe re-used for the runtime_probe.json dump
        extract_framework_profile,
    )
    from modules.framework_graph.src.dryrun_tracer import build_graph_from_model_spec
    from modules.framework_graph.src.adapter import load_model_spec
    from modules.framework_graph.src.pipeline import build_framework_bundle

    t0 = time.perf_counter()
    gpu_key = (gpu or "mi300x").lower().strip()
    gfx = (arch or GPU_GFX.get(gpu_key, "gfx942")).strip()
    fw = (framework or ("vllm" if ("vllm" in image.lower() and "sglang" not in image.lower()) else "sglang")).lower()
    if not manifest_path:
        cand = os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "kernel_manifest.json")
        manifest_path = cand if os.path.isfile(cand) else ""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    target = {
        "image": image, "model": model, "gpu": gpu_key, "gfx_arch": gfx, "gpus": int(gpus),
        "parallel": parallel, "framework": fw, "launch_cmd": launch_cmd,
        "launch_parallel_flags": _launch_parallel_flags(launch_cmd),
        "precision": precision, "kv_dtype": kv_dtype, "arch": arch or gfx,
    }
    _log(f"target: image={image} model={model} gpu={gpu_key} gpus={gpus} parallel={parallel}")

    # --- Step 1: CPU-only runtime probe inside the image -------------------
    probe = {}
    if probe_python and image:
        _log("step 1/7: CPU-only runtime probe in container ...")
        probe = _run_cpu_python_probe_in_docker(image, fw) or {}
        probe_path = os.path.join(out_dir, "runtime_probe.json")
        _write_json(probe_path, probe)
        _log(f"  versions={json.dumps(probe.get('versions', {}), ensure_ascii=False)}")
        _log(f"  server_args fields={len(probe.get('server_args') or {})} "
             f"field_counts={probe.get('field_counts')}")

    # --- Step 2: Framework profile (AST + env + probe + launch cmd) -------
    _log("step 2/7: extract framework profile (docker AST + env + probe + launch cmd) ...")
    if image:
        try:
            profile = extract_framework_profile(
                from_docker=image, launch_cmd=launch_cmd, probe_python=bool(probe),
                probe_data=probe or None, framework_hint=fw,
            )
        except Exception as exc:  # image without docker access? fall back to launch-cmd-only defaults
            _log(f"WARN: docker profile extraction failed ({type(exc).__name__}: {exc}); falling back to launch-cmd only")
            profile = extract_framework_profile(launch_cmd=launch_cmd, framework_hint=fw)
    else:
        profile = extract_framework_profile(launch_cmd=launch_cmd, framework_hint=fw)
    profile_path = os.path.join(out_dir, "framework_profile.json")
    _write_json(profile_path, profile)
    _log(f"  coverage={profile.get('extraction_metadata', {}).get('coverage_pct')}% "
         f"versions={json.dumps(profile.get('extracted_versions', {}), ensure_ascii=False)}")

    # --- Step 2b: DeepSeek-R1 execution details (aligned with L3/L4 vocabulary) -------------
    deepseek_info = None
    deepseek_summary = {}
    if "deepseek" in str(model).lower() and fw == "sglang" and image:
        _log("step 2b/7: DeepSeek-R1 execution probe (model structure, ops, torch.compile, HIP graph) ...")
        try:
            from modules.framework_graph.src.sglang_exec_probe import (
                apply_overrides_to_profile, build_deepseek_exec_info,
            )
            deepseek_info = build_deepseek_exec_info(
                image=image, model=model, gpu=gpu_key, profile=profile, probe=probe, launch_cmd=launch_cmd,
            )
            _write_json(os.path.join(out_dir, "deepseek_exec_info.json"), deepseek_info)
            profile = apply_overrides_to_profile(profile, deepseek_info)
            _write_json(profile_path, profile)
            cg = deepseek_info["cuda_graph"]["effective"]
            deepseek_summary = {
                "file": "deepseek_exec_info.json",
                "model_class": deepseek_info["model_structure"].get("model_class"),
                "classes": len(deepseek_info["model_structure"].get("classes", {})),
                "kernels_total": len(deepseek_info["kernel_inventory"]["ops"]),
                "torch_compile_enabled": deepseek_info["torch_compile"]["effective"]["enabled"],
                "hip_graph_decode_backend": cg["decode"]["backend"],
                "hip_graph_prefill_backend": cg["prefill"]["backend"],
                "hip_graph_prefill_disable_rule": cg["prefill"].get("first_matched_disable_rule"),
                "hip_graph_buckets_count": len(deepseek_info["sim_overrides"]["hip_graph_buckets"]),
                "sim_hip_graph_mode": deepseek_info["sim_overrides"]["hip_graph_mode"],
                "spec_draft_graph_enabled": deepseek_info["sim_overrides"]["spec_draft_graph_enabled"],
            }
            _log(f"  deepseek exec: class={deepseek_summary['model_class']} prefill_graph={cg['prefill']['backend']} "
                 f"({cg['prefill'].get('first_matched_disable_rule')}) sim_mode={deepseek_summary['sim_hip_graph_mode']} "
                 f"buckets={deepseek_summary['hip_graph_buckets_count']} torch_compile={deepseek_summary['torch_compile_enabled']}")
        except Exception as exc:
            _log(f"  WARN: deepseek exec probe failed: {type(exc).__name__}: {exc}")
            deepseek_summary = {"error": f"{type(exc).__name__}: {exc}"}

    # --- Step 3: Container dry-run (ATen meta probe) -----------------------
    graph = None
    graph_source = ""
    dryrun_meta = {"attempted": False}
    if container_dryrun and image:
        _log("step 3/7: container dry-run (sglang/vllm meta probe) ...")
        dryrun_meta["attempted"] = True
        tmp_graph = os.path.join(out_dir, "execution_graph.json")
        res = _run_container_sglang_dryrun(
            image=image, out_json_abs=tmp_graph, model=model, parallel=parallel, arch=gfx,
            manifest_rel=os.path.relpath(manifest_path, REPO_ROOT).replace("\\", "/") if manifest_path else "",
            launch_cmd=launch_cmd, framework=fw,
        )
        dryrun_meta.update(res)
        if res.get("ok"):
            try:
                with open(tmp_graph, "r", encoding="utf-8") as f:
                    graph = json.load(f)
                graph_source = str(graph.get("source", "container_dryrun"))
                _log(f"  dry-run graph OK: source={graph_source} aten_probe_ops={len(graph.get('raw_traced_aten_ops') or [])}")
            except Exception as exc:
                _log(f"  WARN: cannot parse container dry-run graph: {exc}")
                graph = None
        else:
            _log(f"  WARN: container dry-run failed: {str(res.get('error'))[:300]}")
    else:
        dryrun_meta["skipped"] = True

    # --- Step 4: FrameworkBundle (L3 契约) ---------------------------------
    _log("step 4/7: build FrameworkBundle ...")
    bundle = build_framework_bundle(
        mode="cycle", model=model, gpu=gpu_key, parallel=parallel,
        precision=precision, kv_dtype=kv_dtype,
        launch_cmd=launch_cmd, from_docker=image if image else "",
        manifest_path=manifest_path, enable_pytorch_dryrun=False,
        precomputed_profile=profile,
    )
    if graph is None:
        graph = dict(bundle.execution_graph or {})
        if not graph:
            ms = load_model_spec(model, precision=precision, kv_dtype=kv_dtype)
            graph = build_graph_from_model_spec(
                ms, framework=fw, parallel=parallel, gfx_arch=gfx,
                manifest_path=manifest_path, profile=profile,
            )
        graph_source = "rule_spec_dag(host_synth; dryrun_unavailable)"
        prov_reason = dryrun_meta.get("error") or "container_dryrun_disabled"
        bundle.provenance["graph_fallback_reason"] = str(prov_reason)[:300]
    else:
        bundle.provenance["graph_method"] = "rule_dag_with_aten_probe(container)"
        bundle.provenance["graph_structure"] = str(graph.get("graph_structure", "rule_spec_dag"))
        bundle.provenance["trace_metadata_only"] = bool(graph.get("trace_metadata_only", True))
    bundle.execution_graph = graph
    graph_path = os.path.join(out_dir, "execution_graph.json")
    _write_json(graph_path, graph)
    bundle_path = os.path.join(out_dir, "framework_bundle.json")
    try:
        bundle.to_json(bundle_path)
    except Exception:
        _write_json(bundle_path, bundle.to_dict() if hasattr(bundle, "to_dict") else getattr(bundle, "__dict__", {}))
    bd = bundle.to_dict() if hasattr(bundle, "to_dict") else dict(getattr(bundle, "__dict__", {}))
    _log(f"  bundle: topology={json.dumps((bd.get('execution_graph') or {}).get('topology', {}), ensure_ascii=False)}")

    # --- L1 gpu_config (also used as role->.co fallback binding for L2) ----
    gpu_cfg = {}
    try:
        from modules.kernel_isa.src.gpu_registry import get_gpu_config
        gpu_cfg = get_gpu_config(gpu_key, eff_gpus=int(gpus)) or {}
    except Exception as exc:
        gpu_cfg = {"error": f"{type(exc).__name__}: {exc}"}

    # --- Step 5: L2/L1 plan (kernel roles, .co audit, .htr traces) --------
    _log("step 5/7: L2/L1 plan (.co roles, primary loops, .htr traces) ...")
    l2l1 = _collect_l2_l1_plan(
        bd, manifest_path, out_dir, gpu_key, gpus, emit_htr=emit_htr,
        htr_ctas=htr_ctas, htr_waves=htr_waves, htr_loop_iters=htr_loop_iters,
        gpu_cfg=gpu_cfg,
    )

    # --- L4 serving plan ---------------------------------------------------
    hbm = bd.get("hbm_budget") or {}
    topo = (bd.get("execution_graph") or {}).get("topology") or {}
    conc = list(concurrencies) if concurrencies else [4, 8, 16, 32, 64]
    l4 = {
        "workload": {
            "workload_mode": workload_mode, "concurrencies": conc, "isl": int(isl), "osl": int(osl),
            "workload_dist": workload_dist, "num_requests": int(num_requests),
            "mtp_k": mtp_k, "mtp_alpha": mtp_alpha, "prefix_hit_rate": prefix_hit_rate, "seed": seed,
        },
        "serving_assumptions": {
            "max_running_requests": profile.get("max_running_requests"),
            "chunked_prefill_size": profile.get("chunked_prefill_size"),
            "max_prefill_tokens": profile.get("max_prefill_tokens"),
            "kv_block_size": profile.get("kv_block_size"),
            "hip_graph_mode": profile.get("hip_graph_mode"),
            "hip_graph_buckets": profile.get("hip_graph_buckets"),
            "spec_algorithm": profile.get("spec_algorithm"),
            "spec_num_steps": profile.get("spec_num_steps"),
            "spec_eagle_topk": profile.get("spec_eagle_topk"),
            "spec_num_draft_tokens": profile.get("spec_num_draft_tokens"),
            "tbo_enabled": profile.get("tbo_enabled"),
            "mori_overlap_mode": profile.get("mori_overlap_mode"),
            "mori_quant": profile.get("mori_quant"),
            "quick_reduce_quant": profile.get("quick_reduce_quant"),
            "dp_lb_policy": profile.get("dp_lb_policy"),
            "eplb_enabled": profile.get("eplb_enabled"),
            "eplb_num_redundant_experts": profile.get("eplb_num_redundant_experts"),
            "max_tokens_per_gpu": hbm.get("max_tokens_per_gpu"),
            "total_cluster_kv_tokens": hbm.get("total_cluster_kv_tokens"),
            "kv_pool_per_gpu_gb": hbm.get("kv_pool_per_gpu_gb"),
            "weights_per_gpu_gb": hbm.get("weights_per_gpu_gb"),
            "world_size": topo.get("world_size", int(gpus)),
            "dp_size": topo.get("dp_size"), "ep_size": topo.get("ep_size"),
            "tp_size": topo.get("attn_tp_size"), "moe_tp_size": topo.get("moe_tp_size"),
            "pp_size": topo.get("pp_size"),
            "dp_ranks": hbm.get("dp_ranks"),
        },
    }

    # --- Gaps (things only real GPU execution can provide) ----------------
    launch_sh = launch_cmd or f"python3 -m sglang.launch_server --model-path <model> <parallel flags>"
    gaps = [
        {
            "item": "kernel durations / per-op hardware timing",
            "why": "dry-run never launches kernels; L3/L4 currently use rule DAG + Calibrated profiles",
            "how_to_fill": f"rocprofv3 --kernel-trace --memory-allocation-trace --memory-copy-trace -o runs/rocprof_ep8 -- {launch_sh}; "
                           f"then feed --rocprofv3 runs/rocprof_ep8 --kernel-filter <kernel>",
        },
        {
            "item": "per-PC hit counts (branch probability / loop trip counts)",
            "why": "ATT needs SQTT hardware; without it isa_extractor falls back to default_branch_prob=0.25 / --loop-iters",
            "how_to_fill": f"rocprofv3 --att --kernel-include-regex '<kernel>' -- {launch_sh}; then feed the ui_output_agent_* dir to isa_extractor --rocprofv3",
        },
        {
            "item": "real per-wave dynamic addresses",
            "why": "trace uses synthetic layout when no allocations/dynamic VA are provided",
            "how_to_fill": "rocprofv3 --memory-allocation-trace ... (allocations) and/or omniprobe AddressLogger VA csv -> isa_extractor --rocprofv3",
        },
        {
            "item": "achieved TFLOPS / HBM GB/s / CU utilization",
            "why": "requires the real engine; .htr traces in traces/ are structural inputs for L1 microarch simulation",
            "how_to_fill": "run heterosim_cpu with --trace traces/<role>.htr (or cycle_oracle with --rocprofv3), or compare to rocprofv3 timings above",
        },
    ]

    elapsed = round(time.perf_counter() - t0, 3)
    artifacts = {
        "dryrun_pack": "dryrun_pack.json",
        "report": "report.md",
    }
    if probe_python:
        artifacts["runtime_probe"] = "runtime_probe.json"
    if deepseek_info:
        artifacts["deepseek_exec_info"] = "deepseek_exec_info.json"
    artifacts.update({
        "framework_profile": "framework_profile.json",
        "execution_graph": "execution_graph.json",
        "framework_bundle": "framework_bundle.json",
    })
    if l2l1["l1_inputs"].get("traces"):
        artifacts["traces_dir"] = "traces"

    pack = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target": target,
        "artifacts": artifacts,
        "elapsed_s": elapsed,
        "runtime_probe": {
            "file": "runtime_probe.json" if probe_python else "",
            "versions": probe.get("versions", {}) if probe else {},
            "env": probe.get("env", {}) if probe else {},
            "paths": probe.get("paths", {}) if probe else {},
            "probe_errors": (probe.get("probe_errors") or []) + (
                [probe.get("sglang_probe_err")] if probe.get("sglang_probe_err") else []
            ),
        },
        "l3": {
            "profile": "framework_profile.json",
            "execution_graph": "execution_graph.json",
            "framework_bundle": "framework_bundle.json",
            "extraction_method": (bd.get("provenance") or {}).get("extraction_method"),
            "graph_source": graph_source,
            "graph_method": (bd.get("provenance") or {}).get("graph_method"),
            "graph_structure": str(graph.get("graph_structure", "rule_spec_dag")),
            "trace_metadata_only": bool(graph.get("trace_metadata_only", True)),
            "aten_probe_ops": len(graph.get("raw_traced_aten_ops") or []),
            "container_dryrun": {k: v for k, v in dryrun_meta.items() if k != "output"},
            "framework_versions": profile.get("extracted_versions", {}),
            "profile_coverage": profile.get("extraction_metadata", {}),
            "topology": topo,
            "hbm_budget": hbm,
            "framework_features": graph.get("framework_features", {}),
            "layer_counts": {
                "dense_layers": graph.get("dense_layers"),
                "moe_layers": graph.get("moe_layers"),
                "dense_layer_ops": len(graph.get("dense_layer_ops") or []),
                "moe_layer_ops": len(graph.get("moe_layer_ops") or []),
                "tail_ops": len(graph.get("tail_ops") or []),
                "mtp_draft_ops": len(graph.get("mtp_draft_ops") or []),
            },
            "deepseek_exec": deepseek_summary or None,
        },
        "l2": {
            "manifest": l2l1["manifest"],
            "coverage": l2l1["coverage"],
            "roles": l2l1["roles"],
            "ops": l2l1["ops"],
        },
        "l1": {
            "gpu_config": gpu_cfg,
            "inputs": l2l1["l1_inputs"],
        },
        "l4": l4,
        "gaps": gaps,
    }

    pack_path = os.path.join(out_dir, "dryrun_pack.json")
    if isa_path and image and container_dryrun:
        _write_json(pack_path, pack)  # preliminary: provides L2 op->.co bindings to isa_path_pack
        _log("step 6/7: full execution-path ISA pack (aiter/sgl_kernel/triton/hipcc/torch/hipblaslt) ...")
        isa = _run_isa_path_pack(image, out_dir, gfx, timeout_s=isa_path_timeout)
        if isa.get("error"):
            _log(f"WARN: isa_path pack failed: {str(isa['error'])[:400]}")
            pack["isa_path"] = {"error": isa["error"]}
        else:
            s = isa.get("summary", {})
            pack["isa_path"] = {
                "file": "isa_path/isa_path.json",
                "context": isa.get("context") or {},
                "summary": s,
                "framework_ops": isa.get("framework_ops", []),
                "aux_kernels": isa.get("aux_kernels", []),
                "aten_ops": isa.get("aten_ops", []),
                "gaps": isa.get("gaps", []),
            }
            artifacts["isa_path"] = "isa_path/isa_path.json"
            artifacts["isa_path_dir"] = "isa_path"
            _log(f"  ISA path: framework {s.get('framework_ops_with_htr')}/{s.get('framework_ops_unique')} htr, "
                 f"aten {s.get('aten_ops_with_htr')}/{s.get('aten_ops_unique')} htr, "
                 f"backends={json.dumps(s.get('by_backend', {}), ensure_ascii=False)}")
    if image and container_dryrun:
        _log("step 7/7: sglang.kernels registry inventory (CPU-only metadata) ...")
        try:
            from modules.framework_graph.src.kernel_registry_probe import (
                annotate_ops, build_inventory, probe_sglang_kernels, summarize,
            )
            reg = build_inventory(probe_sglang_kernels(image, timeout=120))
        except Exception as exc:  # fail-soft: registry inventory is optional enrichment
            reg = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if reg.get("ok"):
            isa_ops = []
            for grp in ("framework_ops", "aux_kernels"):
                isa_ops.extend((pack.get("isa_path") or {}).get(grp) or [])
            names = [e.get("name") for e in isa_ops if e.get("name")]
            if not names:
                # Fallback when --no-isa-path is used: annotate unique L2 ops from the execution graph
                names = list(dict.fromkeys(o.get("name") for o in (l2l1.get("ops") or []) if o.get("name")))
            ann = annotate_ops(reg, names)
            for e in isa_ops:
                a = ann.get(e.get("name"))
                if a:
                    e["registry"] = a
            reg["annotations"] = ann
            _write_json(os.path.join(out_dir, "sglang_kernels_registry.json"), reg)
            artifacts["sglang_kernels_registry"] = "sglang_kernels_registry.json"
            pack["l3"]["sglang_kernels_registry"] = summarize(reg, ann)
            _log(f"  kernel registry: {reg.get('n_ops')} ops / {reg.get('n_specs')} specs "
                 f"({reg.get('hip_n_ops')} HIP ops), annotated {len(ann)} ops, "
                 f"matched {sum(1 for v in ann.values() if v.get('registry_ops'))}")
        else:
            pack["l3"]["sglang_kernels_registry"] = {"error": str(reg.get("error"))[:300]}
            _log(f"  WARN kernel registry unavailable: {str(reg.get('error'))[:200]}")
    elapsed = round(time.perf_counter() - t0, 3)
    pack["elapsed_s"] = elapsed
    _write_json(pack_path, pack)
    _write_report(os.path.join(out_dir, "report.md"), pack)
    _log(f"done in {elapsed}s -> {pack_path}")
    return pack


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Zero-GPU dry-run capture pack (L1~L4 simulation inputs) from a framework Docker image or host spec"
    )
    ap.add_argument("--image", default="", help="Optional framework Docker image (omit for host-local zero-Docker pack)")
    ap.add_argument("--model", default="deepseek-r1-671b", help="Built-in preset or HF config.json path")
    ap.add_argument("--gpu", default="mi300x", help="mi300x | mi325x | mi350x | mi355x")
    ap.add_argument("--gpus", type=int, default=8, help="Total GPUs in the target deployment (default 8)")
    ap.add_argument("--parallel", default="ep8", help="Parallel topology, e.g. ep8, tp8, dp8ep8, tp8_ep8")
    ap.add_argument("--launch-cmd", default="", help="Real framework launch command (env vars + CLI flags)")
    ap.add_argument("--framework", default="", choices=["", "sglang", "vllm"])
    ap.add_argument("--precision", default=None)
    ap.add_argument("--kv-dtype", default=None)
    ap.add_argument("--arch", default="", help="gfx arch override (default from --gpu)")
    ap.add_argument("--manifest", default="", help="kernel_manifest.json path (default: modules/kernel_isa/assets/kernel_manifest.json)")
    ap.add_argument("--out-dir", default="runs/dryrun_pack")
    ap.add_argument("--pack-tar", default="", help="Optional output .tar.gz archive path for offline cross-host upload")
    ap.add_argument("--no-probe", action="store_true", help="Skip CPU-only container probe (runtime_probe.json)")
    ap.add_argument("--no-container-dryrun", action="store_true", help="Skip running dryrun tracer inside container")
    ap.add_argument("--no-emit-htr", action="store_true", help="Do not emit compact .htr traces into traces/")
    ap.add_argument("--no-isa-path", action="store_true",
                    help="Skip the full execution-path ISA pack (isa_path/: .co + .htr for every op/backend)")
    ap.add_argument("--isa-path-timeout", type=int, default=1200,
                    help="Timeout seconds for the container-side isa_path_pack run (default 1200)")
    ap.add_argument("--htr-ctas", type=int, default=16)
    ap.add_argument("--htr-waves", type=int, default=4)
    ap.add_argument("--htr-loop-iters", type=int, default=2)
    ap.add_argument("--concurrencies", type=int, nargs="+", default=None)
    ap.add_argument("--isl", type=int, default=8192)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--workload-dist", default="inferencex")
    ap.add_argument("--num-requests", type=int, default=0)
    ap.add_argument("--mtp-k", type=int, default=1)
    ap.add_argument("--mtp-alpha", type=float, default=0.80)
    ap.add_argument("--prefix-hit-rate", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workload-mode", default="closed-loop", choices=["closed-loop", "open-loop"])
    args = ap.parse_args(argv)

    pack = build_dryrun_pack(
        image=args.image, model=args.model, gpu=args.gpu, gpus=args.gpus, parallel=args.parallel,
        launch_cmd=args.launch_cmd, framework=args.framework, precision=args.precision,
        kv_dtype=args.kv_dtype, manifest_path=args.manifest, out_dir=args.out_dir,
        probe_python=not args.no_probe, container_dryrun=not args.no_container_dryrun,
        emit_htr=not args.no_emit_htr, htr_ctas=args.htr_ctas, htr_waves=args.htr_waves,
        htr_loop_iters=args.htr_loop_iters, concurrencies=args.concurrencies,
        isl=args.isl, osl=args.osl, workload_dist=args.workload_dist,
        num_requests=args.num_requests, mtp_k=args.mtp_k, mtp_alpha=args.mtp_alpha,
        prefix_hit_rate=args.prefix_hit_rate, seed=args.seed, workload_mode=args.workload_mode,
        arch=args.arch, isa_path=not args.no_isa_path, isa_path_timeout=args.isa_path_timeout,
    )
    t = pack["target"]
    l3 = pack["l3"]
    cov = pack["l2"]["coverage"]
    print("")
    print(f"Dry-run pack summary: {t['framework']} | {t['model']} | {t['gpu']} x {t['gpus']} | {t['parallel']}")
    print(f"  L3 profile coverage : {l3['profile_coverage'].get('extracted_fields')}/{l3['profile_coverage'].get('total_tracked_fields')} "
          f"({l3['profile_coverage'].get('coverage_pct')}%) | graph={l3['graph_source']}")
    print(f"  L3 HBM budget       : weights/gpu={l3['hbm_budget'].get('weights_per_gpu_gb')} GB | kv_pool/gpu={l3['hbm_budget'].get('kv_pool_per_gpu_gb')} GB "
          f"| max_tokens/gpu={l3['hbm_budget'].get('max_tokens_per_gpu')}")
    print(f"  L2 .co roles        : {cov.get('roles_with_existing_co')}/{cov.get('roles_total')} exist | "
          f"ops bound {cov.get('ops_with_bound_co')}/{cov.get('ops_total')}")
    print(f"  L1 traces           : {len(pack['l1']['inputs'].get('traces') or {})} .htr files")
    isa = pack.get("isa_path") or {}
    if isa.get("summary"):
        s = isa["summary"]
        print(f"  ISA path (all ops)  : framework {s.get('framework_ops_with_htr')}/{s.get('framework_ops_unique')} .htr | "
              f"ATen {s.get('aten_ops_with_htr')}/{s.get('aten_ops_unique')} .htr | {s.get('total_htr')} traces | "
              f"decode mean {s.get('mean_decode_pct')}%")
    print(f"  outputs             : {os.path.join(os.path.abspath(args.out_dir), 'dryrun_pack.json')}")
    if args.pack_tar:
        import tarfile as _tarfile
        tar_abs = os.path.abspath(args.pack_tar)
        os.makedirs(os.path.dirname(tar_abs) or ".", exist_ok=True)
        src_root = os.path.abspath(args.out_dir)
        with _tarfile.open(tar_abs, "w:gz", compresslevel=6) as _tf:
            for _dp, _, _fns in os.walk(src_root):
                for _fn in sorted(_fns):
                    _full = os.path.join(_dp, _fn)
                    _ext = os.path.splitext(_fn)[1].lower()
                    if _ext not in (".json", ".jsonl", ".co", ".hsaco", ".htr", ".htrb", ".txt", ".md", ".csv", ".log"):
                        continue
                    _arc = os.path.relpath(_full, src_root).replace(os.sep, "/")
                    _tf.add(_full, arcname=_arc, recursive=False)
        _mb = os.path.getsize(tar_abs) / (1024.0 * 1024.0)
        print(f"  packed archive      : {tar_abs} ({_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
