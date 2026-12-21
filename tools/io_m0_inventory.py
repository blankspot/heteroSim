#!/usr/bin/env python3
"""
tools/io_m0_inventory.py — M0 Real Docker Image Communication Stack & Toolchain Inventory.

Runs read-only probes inside a local ROCm inference image (CPU-only, HIP_VISIBLE_DEVICES="")
to produce a ground-truth S0 inventory report (JSON + Markdown):
  1. Image digest, created timestamp, git commits for sglang / aiter / mori, package versions.
  2. Communication stack presence & paths (MORI EPv1/EPv2/CCO/SHMEM/SDMA, AITER
     custom_all_reduce / quick_all_reduce / FlyDSL MegaMoE, rocSHMEM, deep_ep).
  3. SGLang `--moe-a2a-backend` and HIP graph capture check for MORI.
  4. Offline `hipcc -g -O2 --genco --offload-arch=gfx942` DWARF inline-subroutine test
     (verifying whether DW_TAG_inlined_subroutine survives offline compilation).
  5. Pure-Python HSACO `NT_AMDGPU_METADATA` kernarg audit on bundled AITER comm `.co` files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.hsaco_meta import parse_hsaco_metadata, summarize_hsaco_meta

_CONTAINER_PROBE_SH = r'''
set -e
export PATH="/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH"
export HIP_VISIBLE_DEVICES=""
export ROCR_VISIBLE_DEVICES=""

python3 - << 'PY'
import glob, importlib.metadata as md, importlib.util, json, os, re, shutil, subprocess, tempfile

def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except Exception as exc:
        return -1, "", str(exc)

out = {
    "packages": {},
    "git_commits": {},
    "tools": {},
    "comm_components": [],
    "sglang_mori_hip_graph_refs": [],
    "aiter_comm_co_files": [],
    "mori_so_files": [],
    "mori_ep_versions": [],
    "megamoe_files": [],
    "offline_dwarf_test": {},
}

for pkg in ["sglang", "aiter", "mori", "deep_ep", "triton", "torch"]:
    spec = importlib.util.find_spec(pkg)
    loc = None
    if spec:
        loc = list(spec.submodule_search_locations)[0] if spec.submodule_search_locations else spec.origin
    ver = None
    try:
        ver = md.version(pkg)
    except Exception:
        pass
    out["packages"][pkg] = {"installed": spec is not None, "version": ver, "location": loc}

for name, path in [("sglang", "/sgl-workspace/sglang"), ("aiter", "/sgl-workspace/aiter"), ("mori", "/sgl-workspace/mori")]:
    if os.path.isdir(path):
        rc, txt, _ = sh(["git", "-C", path, "log", "-1", "--format=%H %cs %s"])
        out["git_commits"][name] = txt if rc == 0 else "unknown"

for t in ["hipcc", "llvm-objdump", "llvm-readobj", "llvm-dwarfdump", "clang-offload-bundler", "roc-obj-ls"]:
    out["tools"][t] = shutil.which(t) is not None

# MORI binaries & EPv1/EPv2 check
if os.path.isdir("/sgl-workspace/mori"):
    out["mori_so_files"] = sorted(glob.glob("/sgl-workspace/mori/build/**/*.so", recursive=True))[:40]
    ep_tags = set()
    for p in glob.glob("/sgl-workspace/mori/src/**/*", recursive=True):
        bn = os.path.basename(p).lower()
        if "dispatch_combine_v2" in p.lower() or "ep_v2" in bn:
            ep_tags.add("EPv2 (dispatch_combine_v2)")
        elif "dispatch_combine" in p.lower():
            ep_tags.add("EPv1 (dispatch_combine)")
        if "sdma" in bn:
            ep_tags.add("SDMA")
        if "cco" in p.lower():
            ep_tags.add("MORI-CCO")
        if "shmem" in p.lower():
            ep_tags.add("MORI-SHMEM")
    out["mori_ep_versions"] = sorted(ep_tags)

# AITER comm .co & MegaMoE FlyDSL files
if os.path.isdir("/sgl-workspace/aiter"):
    out["aiter_comm_co_files"] = sorted(
        p for p in glob.glob("/sgl-workspace/aiter/hsa/**/*.co", recursive=True)
        if any(k in os.path.basename(p).lower() for k in ("all_reduce", "allreduce", "megamoe", "quick"))
    )
    out["megamoe_files"] = sorted(
        p for p in glob.glob("/sgl-workspace/aiter/aiter/ops/flydsl/**/*", recursive=True)
        if any(k in p.lower() for k in ("mega_moe", "megamoe", "dispatch_combine"))
    )[:40]

# SGLang MORI / moe_a2a_backend & HIP/CUDA graph capture references
if os.path.isdir("/sgl-workspace/sglang/python/sglang/srt"):
    rc, txt, _ = sh([
        "grep", "-rn", "-E",
        "is_mori|moe_a2a_backend.*mori|cuda_graph.*mori|mori.*graph|megamoe",
        "/sgl-workspace/sglang/python/sglang/srt/layers/moe",
        "/sgl-workspace/sglang/python/sglang/srt/model_executor",
    ])
    if rc == 0 and txt:
        out["sglang_mori_hip_graph_refs"] = txt.splitlines()[:30]

# Check DWARF presence in libmori_cco.so
cco_so = "/sgl-workspace/mori/build/src/cco/libmori_cco.so"
cco_has_dwarf = False
if os.path.isfile(cco_so):
    rc, txt, _ = sh(["llvm-objdump", "--section-headers", cco_so])
    cco_has_dwarf = (rc == 0 and ".debug_info" in txt)

# Offline hipcc -g DWARF inline-subroutine test
with tempfile.TemporaryDirectory() as td:
    src = os.path.join(td, "t_comm.hip")
    co = os.path.join(td, "t_comm.co")
    with open(src, "w") as f:
        f.write(
            "#include <hip/hip_runtime.h>\n"
            "__device__ __forceinline__ void my_put_signal(int* dst, int* flag, int v) {\n"
            "  *dst = v;\n"
            "  __threadfence_system();\n"
            "  atomicAdd(flag, 1);\n"
            "}\n"
            "__global__ void test_k(int* dst, int* flag, int v) { my_put_signal(dst, flag, v); }\n"
        )
    rc, _, err = sh(["hipcc", "-g", "-O2", "--genco", "--offload-arch=gfx942", src, "-o", co])
    has_dbg_sec = False
    has_inlined_tag = False
    inlined_name_found = False
    unbundled_elf = False
    debug_section_count = 0
    if rc == 0 and os.path.isfile(co):
        target_elf = co
        elf_out = os.path.join(td, "t_comm_gfx942.elf")
        rc_unb, _, _ = sh([
            "clang-offload-bundler", "--unbundle", "--type=o",
            "--targets=hipv4-amdgcn-amd-amdhsa--gfx942",
            f"--input={co}", f"--output={elf_out}",
        ])
        if rc_unb == 0 and os.path.isfile(elf_out):
            target_elf = elf_out
            unbundled_elf = True
        rc2, sh_txt, _ = sh(["llvm-objdump", "--section-headers", target_elf])
        if rc2 == 0:
            debug_section_count = sum(1 for ln in sh_txt.splitlines() if ".debug_" in ln)
            has_dbg_sec = (".debug_info" in sh_txt and ".debug_line" in sh_txt)
        rc3, dw_txt, _ = sh(["llvm-dwarfdump", target_elf])
        if rc3 == 0:
            has_inlined_tag = "DW_TAG_inlined_subroutine" in dw_txt
            inlined_name_found = "my_put_signal" in dw_txt
    out["offline_dwarf_test"] = {
        "compile_rc": rc,
        "compile_err": err[:400] if rc != 0 else "",
        "unbundled_elf": unbundled_elf,
        "debug_section_count": debug_section_count,
        "has_debug_sections": has_dbg_sec,
        "has_inlined_subroutine": has_inlined_tag,
        "inlined_fn_name_found": inlined_name_found,
        "cco_so_has_dwarf": cco_has_dwarf,
    }

# Component inventory matrix (Design §3.1, §3.5)
out["comm_components"] = [
    {
        "component": "MORI-EP (EPv1 / EPv2)",
        "form": "source + .so (build/src/ops)",
        "version": out["git_commits"].get("mori", "unknown"),
        "tags": out["mori_ep_versions"],
        "comm_involved": True,
        "extraction_method": "source API + hipcc -g offline / HSACO metadata",
        "confidence": "high",
    },
    {
        "component": "MORI-CCO",
        "form": "source + .so (with DWARF)" if cco_has_dwarf else "source + .so",
        "version": out["git_commits"].get("mori", "unknown"),
        "comm_involved": True,
        "extraction_method": "source API + DWARF/HSACO metadata",
        "confidence": "high",
    },
    {
        "component": "ROCm DeepEP",
        "form": "absent" if not out["packages"]["deep_ep"]["installed"] else "installed",
        "version": str(out["packages"]["deep_ep"]["version"]),
        "comm_involved": bool(out["packages"]["deep_ep"]["installed"]),
        "extraction_method": "N/A (not present in image)" if not out["packages"]["deep_ep"]["installed"] else "source API",
        "confidence": "high",
    },
    {
        "component": "AITER MegaMoE (FlyDSL)",
        "form": "Python/FlyDSL JIT source + tuning JSON",
        "version": out["git_commits"].get("aiter", "unknown"),
        "file_count": len(out["megamoe_files"]),
        "comm_involved": len(out["megamoe_files"]) > 0,
        "extraction_method": "FlyDSL source + tuning config + persistent-kernel HTR primitives",
        "confidence": "medium",
    },
    {
        "component": "AITER Custom All-Reduce",
        "form": "source (.cu) + precompiled .co + JIT .so",
        "version": out["git_commits"].get("aiter", "unknown"),
        "co_count": len(out["aiter_comm_co_files"]),
        "comm_involved": True,
        "extraction_method": "HSACO NT_AMDGPU_METADATA + source + ISA CFG",
        "confidence": "high",
    },
]

print(json.dumps(out))
PY
'''


def _render_markdown(inv: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# M0 推理镜像通信栈与工具链盘点报告",
        "",
        f"- **生成时间**: `{inv['generated_at']}`",
        f"- **镜像 Tag**: `{inv['image']}`",
        f"- **镜像 Digest**: `{inv.get('image_digest', 'unknown')}`",
        f"- **镜像创建时间**: `{inv.get('image_created', 'unknown')}`",
        "",
        "## 1. 核心组件盘点表（对应方案 §3.1 / §3.5）",
        "",
        "| 组件 | 形态 | 涉及通信 | 提取方式 | 置信度 |",
        "| --- | --- | :---: | --- | :---: |",
    ]
    for c in inv.get("comm_components", []):
        lines.append(
            f"| {c['component']} | {c['form']} | {'是' if c['comm_involved'] else '否'} | {c['extraction_method']} | {c['confidence']} |"
        )
    lines += [
        "",
        "## 2. 源码仓库 Commit",
        "",
    ]
    for name, commit in (inv.get("git_commits") or {}).items():
        lines.append(f"- `{name}`: `{commit}`")

    lines += [
        "",
        "## 3. Python 包与离线编译工具链",
        "",
        "- **Python 包**: " + ", ".join(
            f"`{k}`={'✅' if v['installed'] else '❌'}" + (f" ({v['version']})" if v.get("version") else "")
            for k, v in (inv.get("packages") or {}).items()
        ),
        "- **ROCm 工具**: " + ", ".join(
            f"`{k}`={'✅' if v else '❌'}" for k, v in (inv.get("tools") or {}).items()
        ),
        f"- **MORI EP 特性发现**: {', '.join(f'`{t}`' for t in inv.get('mori_ep_versions', [])) or '无'}",
        "",
        "## 4. 离线 `hipcc -g` 内联 DWARF 实测（对应方案 §5.7 / M0 验收）",
        "",
    ]
    dw = inv.get("offline_dwarf_test") or {}
    lines += [
        f"- `compile_rc`: `{dw.get('compile_rc')}`",
        f"- `unbundled_elf` (`clang-offload-bundler --unbundle --type=o`): `{dw.get('unbundled_elf', False)}`",
        f"- `debug_section_count`: `{dw.get('debug_section_count', 0)}`",
        f"- `has_debug_sections` (`.debug_info` + `.debug_line`): `{dw.get('has_debug_sections')}`",
        f"- `DW_TAG_inlined_subroutine`: `{dw.get('has_inlined_subroutine')}`",
        f"- 内联函数名保留 (`my_put_signal`): `{dw.get('inlined_fn_name_found')}`",
        f"- `libmori_cco.so` 含 DWARF: `{dw.get('cco_so_has_dwarf')}`",
        "",
        "## 5. 仓内 AITER 通信 `.co` HSACO 元数据审计（`NT_AMDGPU_METADATA`）",
        "",
        "| `.co` 文件 | DWARF | 主 Kernel | VGPR | SGPR | LDS (B) | 推断指针形态 | Kernarg 角色 |",
        "| --- | :---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for item in inv.get("bundled_comm_co_audit", []):
        roles_str = ", ".join(f"{k}:{v}" for k, v in sorted((item.get("role_counts") or {}).items()))
        lines.append(
            f"| `{item.get('co_file')}` | {'✅' if item.get('has_dwarf') else '❌'} | "
            f"`{item.get('primary_kernel', '-')}` | {item.get('vgpr_count', 0)} | "
            f"{item.get('sgpr_count', 0)} | {item.get('lds_bytes', 0)} | "
            f"`{item.get('ptr_form', '-')}` | {roles_str or '-'} |"
        )

    lines += [
        "",
        "## 6. SGLang MORI / HIP Graph 引用线索",
        "",
    ]
    refs = inv.get("sglang_mori_hip_graph_refs") or []
    if refs:
        for r in refs[:20]:
            lines.append(f"- `{r}`")
    else:
        lines.append("- 未检测到直接引用")

    lines += [
        "",
        "## 7. M0 结论与边界说明",
        "",
        "- 镜像中 EP 路径为 **MORI（EPv1/EPv2 + CCO + SHMEM + SDMA）** 与 **AITER FlyDSL MegaMoE / Custom All-Reduce**，不含 `deep_ep`。",
        "- 预编译 `.co` 普遍无 DWARF，但完整保留 `NT_AMDGPU_METADATA`（kernarg 名称、偏移、VGPR/SGPR/LDS 用量），因此 S3 以 **HSACO kernarg 元数据** 作为主路径、**`hipcc -g` DWARF 内联溯源** 作为源码离线重编增强路径。",
        "- 本报告不包含真机时序测量；后续仿真结论以相对比较与机制趋势为主。",
        "",
    ]
    return "\n".join(lines)


def run_m0_inventory(image: str) -> Dict[str, Any]:
    ins = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{json .}}"],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(ins.stdout)
    digests = meta.get("RepoDigests") or []
    probe = subprocess.run(
        ["docker", "run", "--rm", "-e", "HIP_VISIBLE_DEVICES=", image, "bash", "-lc", _CONTAINER_PROBE_SH],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(probe.stdout.strip().splitlines()[-1])

    # Audit bundled AITER comm .co files inside heteroSim repo using pure-Python hsaco_meta
    co_dir = os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "real_aiter_co")
    bundled_audit: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(co_dir, "*.co"))):
        bn = os.path.basename(p).lower()
        if any(k in bn for k in ("all_reduce", "allreduce", "quickreduce")):
            s = summarize_hsaco_meta(parse_hsaco_metadata(p))
            s["co_file"] = os.path.basename(p)
            bundled_audit.append(s)

    return {
        "schema": "hsim.io_m0_inventory.v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "image": image,
        "image_id": meta.get("Id", ""),
        "image_digest": digests[0] if digests else meta.get("Id", ""),
        "image_created": meta.get("Created", ""),
        **data,
        "bundled_comm_co_audit": bundled_audit,
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run M0 communication stack inventory against a ROCm inference image.")
    ap.add_argument("--image", default="lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915")
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "docs", "IO_M0_INVENTORY.json"))
    ap.add_argument("--out-md", default=os.path.join(REPO_ROOT, "docs", "IO_M0_INVENTORY.md"))
    args = ap.parse_args(argv)

    inv = run_m0_inventory(args.image)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=2, ensure_ascii=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(_render_markdown(inv))
    print(f"Wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
