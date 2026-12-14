#!/usr/bin/env python3
"""
offline_co_collector.py — Zero-AMD-GPU Offline AMDGPU `.co` / HSACO Collector & Verifier
for HeteroSim-GPU v1.7+.

Collects real compiled AMDGPU code objects (`.co` / `.hsaco`) on a CPU-only (or NVIDIA) host
without `/dev/kfd` or an AMD GPU, classifies them by operator role & tile metadata, audits
100% opcode decoding via `aiter_isa_extractor.py --cfg`, and writes `kernel_manifest.json`
for direct consumption by `deepseek_r1_e2e_sim.py --manifest`.

Supported offline sources:
  1. --scan-dir <path>      : Scan local AITER / hipBLASLt / TensileLite / custom `.co` dirs
  2. --from-docker <image>  : Extract AITER + hipBLASLt `.co` from a ROCm/SGLang/vLLM image
                              via `docker create` + `docker cp` (no GPU required)
  3. --compile-hip <files>  : Offline cross-compile HIP/MoRI/vLLM/SGLang `.hip`/`.cu` kernels
                              via `hipcc --offload-arch=<arch>` + `clang-offload-bundler`
  4. --compile-triton <spec>: Offline AOT-compile Triton kernels via `GPUTarget("hip", arch, 64)`
"""
import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile


# ---------------------------------------------------------------------------
# 1. Architecture & Operator-Role Classifier
# ---------------------------------------------------------------------------
ARCH_ALIASES = {
    "mi300x": "gfx942",
    "mi325x": "gfx942",
    "mi355x": "gfx950",
    "mi350x": "gfx950",
}

def normalize_arch(arch):
    a = arch.lower().strip()
    return ARCH_ALIASES.get(a, a)


EF_AMDGPU_MACH_MAP = {
    0x2C: "gfx908",
    0x30: "gfx90a",
    0x3F: "gfx940",
    0x40: "gfx941",
    0x4C: "gfx942",
    0x4F: "gfx950",
}

def detect_co_arch(filepath):
    """Infer target gfx arch from ELF64 e_flags (EF_AMDGPU_MACH) first, then filename/strings."""
    try:
        with open(filepath, "rb") as f:
            hdr = f.read(64)
        if len(hdr) >= 52 and hdr[:4] == b"\x7fELF" and hdr[4] == 2:
            e_machine = struct.unpack_from("<H", hdr, 18)[0]
            e_flags = struct.unpack_from("<I", hdr, 48)[0]
            if e_machine == 0xE0:  # EM_AMDGPU
                mach = e_flags & 0xFF
                if mach in EF_AMDGPU_MACH_MAP:
                    return EF_AMDGPU_MACH_MAP[mach]
    except OSError:
        pass
    low = filepath.lower()
    m = re.search(r"(gfx\d{3,4}[a-z]?)", low)
    if m:
        return m.group(1)
    try:
        with open(filepath, "rb") as f:
            blob = f.read(65536)
        m2 = re.search(rb"gfx\d{3,4}[a-z]?", blob)
        if m2:
            return m2.group(0).decode("ascii", errors="ignore")
    except OSError:
        pass
    return "gfx942"


def classify_co(filepath):
    """
    Classify a `.co` binary into a semantic operator role and extract tile/head metadata.
    Returns dict: {role, tile_bm, tile_bn, tile_bk, mla_qh, is_splitk, is_2stage, precision}
    """
    bn = os.path.basename(filepath).lower()
    m_hd = re.search(r"hd(\d+)", bn)
    m_qs = re.search(r"qseqlen(\d+)", bn)
    info = {
        "role": "other",
        "tile_bm": None,
        "tile_bn": None,
        "tile_bk": 128,
        "mla_qh": None,
        "head_dim": int(m_hd.group(1)) if m_hd else None,
        "q_seqlen": int(m_qs.group(1)) if m_qs else None,
        "is_sparse": ("sparse" in bn),
        "is_splitk": ("splitk" in bn or "split_k" in bn),
        "is_stage1_only": ("stage1" in bn and "2stage" not in bn),
        "is_2stage": ("2stage" in bn or "stage2" in bn),
        "precision": "bf16",
    }

    # Precision detection
    if any(k in bn for k in ("f4", "fp4", "mxfp4")):
        info["precision"] = "fp4"
    elif any(k in bn for k in ("f6", "fp6")):
        info["precision"] = "fp6"
    elif any(k in bn for k in ("fp8", "f8_", "a8w8", "i8fp8")):
        info["precision"] = "fp8"
    elif any(k in bn for k in ("i8", "int8", "int4")):
        info["precision"] = "int8"

    # Tile dimensions (e.g., 128x128, 80x128, 96x128, 64x64)
    m_tile = re.search(r"(\d{2,3})x(\d{2,3})(?:x(\d{2,3}))?", bn)
    if m_tile:
        info["tile_bm"] = int(m_tile.group(1))
        info["tile_bn"] = int(m_tile.group(2))
        if m_tile.group(3):
            info["tile_bk"] = int(m_tile.group(3))

    # Role classification
    if "mla" in bn:
        m_qh = re.search(r"qh(\d+)", bn)
        info["mla_qh"] = int(m_qh.group(1)) if m_qh else 16
        qs = info["q_seqlen"]
        if (qs is not None and qs > 1) or "mtp" in bn:
            info["role"] = "mla_decode_mtp"
        else:
            info["role"] = "mla_decode"
    elif "fmha" in bn or ("fwd_" in bn and "hd" in bn):
        info["role"] = "fmha_bwd" if "bwd" in bn else "fmha_prefill"
    elif "fmoe" in bn or "moe" in bn:
        if info["precision"] == "fp8":
            info["role"] = "fmoe_fp8"
        elif info["precision"] == "fp4":
            info["role"] = "fmoe_fp4"
        else:
            info["role"] = "fmoe_other"
    elif "topk" in bn:
        info["role"] = "topk"
    elif "allreduce" in bn or "all_reduce" in bn:
        info["role"] = "allreduce_rmsnorm" if ("rmsnorm" in bn or "layernorm" in bn) else "allreduce"
    elif "rmsnorm" in bn or "layernorm" in bn:
        info["role"] = "glue_rmsnorm"
    elif "rope" in bn or "rotary" in bn or "kv_cache" in bn:
        info["role"] = "glue_rope_kv"
    elif "align" in bn or "scatter" in bn or "permute" in bn:
        info["role"] = "glue_moe_align"
    elif "pa_" in bn or "paged" in bn:
        info["role"] = "pa_reduce" if "reduce" in bn else "paged_attn"
    elif "gemm" in bn or "flatmm" in bn or "c_ijk" in bn or "f8_block_scale" in bn:
        # Distinguish skinny-M / split-K decode GEMM vs standard large-tile GEMM
        is_skinny = (
            info["is_splitk"] or
            re.search(r"_m([1-9]|[12]\d|32)\b", bn) is not None or
            (info["tile_bm"] is not None and info["tile_bm"] <= 64)
        )
        if info["precision"] == "fp4":
            info["role"] = "gemm_fp4_skinny" if is_skinny else "gemm_fp4"
        elif info["precision"] == "fp6":
            info["role"] = "gemm_fp6"
        elif info["precision"] == "fp8":
            info["role"] = "gemm_fp8_skinny" if is_skinny else "gemm_fp8"
        elif info["precision"] == "int8":
            info["role"] = "gemm_int8"
        else:
            info["role"] = "gemm_bf16"
    elif "mori" in bn:
        info["role"] = "mori_comm"

    return info


# ---------------------------------------------------------------------------
# 2. Offline Collectors (No AMD GPU Required)
# ---------------------------------------------------------------------------
def collect_from_dir(scan_dir, out_dir, target_arch, copy_files=False):
    collected = []
    if not os.path.isdir(scan_dir):
        print(f"[WARN] scan-dir not found: {scan_dir}")
        return collected
    for root, _, fnames in os.walk(scan_dir):
        for fn in sorted(fnames):
            if not fn.endswith((".co", ".hsaco")):
                continue
            src = os.path.join(root, fn)
            arch = detect_co_arch(src)
            if target_arch != "all" and arch != target_arch:
                continue
            dst = src
            if copy_files:
                os.makedirs(out_dir, exist_ok=True)
                dst = os.path.join(out_dir, fn)
                if os.path.abspath(src) != os.path.abspath(dst):
                    shutil.copy2(src, dst)
            collected.append((dst, arch, "local_scan"))
    return collected


def collect_from_docker(image, out_dir, target_arch, max_hipblaslt=20):
    """
    Extract AITER and hipBLASLt `.co` binaries from a ROCm/SGLang/vLLM Docker image
    WITHOUT running a container or needing an AMD GPU (`docker create` + `docker cp`).
    """
    if not shutil.which("docker"):
        print("[WARN] `docker` CLI not found; skipping --from-docker.")
        return []
    os.makedirs(out_dir, exist_ok=True)
    cid = None
    collected = []
    try:
        cid = subprocess.check_output(["docker", "create", image], text=True).strip()
        # Standard paths inside ROCm / SGLang / vLLM / AITER containers
        container_paths = [
            f"/usr/local/lib/python3.12/dist-packages/aiter/hsa/{target_arch}",
            f"/usr/local/lib/python3.10/dist-packages/aiter/hsa/{target_arch}",
            f"/opt/aiter/hsa/{target_arch}",
            "/opt/rocm/lib/hipblaslt/library",
            "/usr/local/lib/python3.12/dist-packages/sgl_kernel",
            "/usr/local/lib/python3.10/dist-packages/sgl_kernel",
            "/usr/local/lib/python3.12/dist-packages/vllm",
            "/usr/local/lib/python3.10/dist-packages/vllm",
            "/usr/local/lib/python3.12/dist-packages/mori",
            "/usr/local/lib/python3.10/dist-packages/mori",
            "/app/mori",
        ]
        with tempfile.TemporaryDirectory(prefix="docker_co_") as tmp:
            for idx, cp_path in enumerate(container_paths):
                sub = os.path.join(tmp, f"src_{idx}")
                p = subprocess.run(["docker", "cp", f"{cid}:{cp_path}", sub], capture_output=True, text=True)
                if p.returncode != 0:
                    continue
                is_hipblaslt = ("hipblaslt" in cp_path)
                count = 0
                bundler = shutil.which("clang-offload-bundler") or "/opt/rocm/llvm/bin/clang-offload-bundler"
                is_fw_pkg = any(k in cp_path for k in ("sgl_kernel", "/vllm", "/mori"))
                for root, _, fnames in os.walk(sub):
                    for fn in sorted(fnames):
                        if fn.endswith((".co", ".hsaco")):
                            if target_arch != "all" and target_arch not in fn.lower() and target_arch not in root.lower():
                                continue
                            if is_hipblaslt and count >= max_hipblaslt:
                                break
                            src_f = os.path.join(root, fn)
                            dst = os.path.join(out_dir, f"{'hipblaslt_' if is_hipblaslt else ''}{fn}")
                            shutil.copy2(src_f, dst)
                            collected.append((dst, target_arch, f"docker:{image}"))
                            count += 1
                        elif is_fw_pkg and fn.endswith(".so") and os.path.exists(bundler):
                            src_f = os.path.join(root, fn)
                            stem = os.path.splitext(fn)[0]
                            dst = os.path.join(out_dir, f"{target_arch}_{stem}.co")
                            ub_cmd = [
                                bundler, "-unbundle", "-type=o",
                                f"-targets=hipv4-amdgcn-amd-amdhsa--{target_arch}",
                                f"-input={src_f}", f"-output={dst}",
                            ]
                            p_ub = subprocess.run(ub_cmd, capture_output=True, text=True)
                            if p_ub.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0:
                                collected.append((dst, target_arch, f"docker_so:{image}:{fn}"))
                                count += 1
    except Exception as e:
        print(f"[WARN] Docker extraction failed ({image}): {e}")
    finally:
        if cid:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
    return collected


def compile_hip_offline(hip_files, out_dir, target_arch, extra_flags=None):
    """
    Offline cross-compile HIP/MoRI/vLLM/SGLang `.hip`/`.cu` kernels on a CPU-only machine
    using `hipcc --offload-arch=<target_arch>` + `clang-offload-bundler --unbundle`.
    """
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    bundler = shutil.which("clang-offload-bundler") or "/opt/rocm/llvm/bin/clang-offload-bundler"
    if not os.path.exists(hipcc):
        print(f"[WARN] hipcc not found ({hipcc}); install ROCm compiler package for --compile-hip.")
        return []
    os.makedirs(out_dir, exist_ok=True)
    collected = []
    for src in hip_files:
        if not os.path.exists(src):
            print(f"[WARN] HIP source not found: {src}")
            continue
        stem = os.path.splitext(os.path.basename(src))[0]
        obj_path = os.path.join(out_dir, f"{target_arch}_{stem}.o")
        co_path = os.path.join(out_dir, f"{target_arch}_{stem}.co")
        cmd = [hipcc, "-O3", "-c", f"--offload-arch={target_arch}", src, "-o", obj_path] + (extra_flags or [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"[WARN] hipcc compile failed for {src}:\n{p.stderr[:400]}")
            continue
        if os.path.exists(bundler):
            ub_cmd = [
                bundler, "-unbundle", "-type=o",
                f"-targets=hipv4-amdgcn-amd-amdhsa--{target_arch}",
                f"-input={obj_path}", f"-output={co_path}",
            ]
            p2 = subprocess.run(ub_cmd, capture_output=True, text=True)
            if p2.returncode == 0 and os.path.exists(co_path) and os.path.getsize(co_path) > 0:
                os.remove(obj_path)
                collected.append((co_path, target_arch, f"hipcc:{src}"))
                continue
        # Fallback: HeteroSim's aiter_isa_extractor.py also unwraps __CLANG_OFFLOAD_BUNDLE__ directly
        shutil.move(obj_path, co_path)
        collected.append((co_path, target_arch, f"hipcc_bundle:{src}"))
    return collected


def compile_triton_offline(triton_specs, out_dir, target_arch):
    """
    Offline AOT-compile Triton Python kernels for AMD GPUs on a CPU-only host via:
      triton.compile(ASTSource(...), target=GPUTarget("hip", target_arch, 64))
    `triton_specs` items have format: `path/to/mod.py:kernel_fn:signature_json`
    """
    try:
        import importlib.util
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except ImportError:
        print("[WARN] `triton` Python package not installed; skipping --compile-triton.")
        return []

    os.makedirs(out_dir, exist_ok=True)
    target = GPUTarget("hip", target_arch, 64)
    collected = []
    for spec in triton_specs:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            print(f"[WARN] Invalid --compile-triton spec (expected file.py:fn[:sig_json]): {spec}")
            continue
        mod_path, fn_name = parts[0], parts[1]
        sig = json.loads(parts[2]) if len(parts) == 3 else {}
        try:
            sp = importlib.util.spec_from_file_location("triton_aot_mod", mod_path)
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
            fn = getattr(mod, fn_name)
            src = ASTSource(fn=fn, signature=sig)
            compiled = triton.compile(src, target=target)
            co_path = os.path.join(out_dir, f"{target_arch}_triton_{fn_name}.co")
            with open(co_path, "wb") as f:
                f.write(compiled.asm["hsaco"])
            collected.append((co_path, target_arch, f"triton_aot:{mod_path}:{fn_name}"))
        except Exception as e:
            print(f"[WARN] Triton AOT failed for {spec}: {e}")
    return collected


# ---------------------------------------------------------------------------
# 3. ISA Decode Health Audit via `aiter_isa_extractor.py --cfg`
# ---------------------------------------------------------------------------
def verify_co_with_extractor(extractor_path, co_path, tmp_dir):
    out_htr = os.path.join(tmp_dir, "audit.htr")
    cmd = [
        sys.executable, extractor_path,
        "--from-co", co_path, "--cfg", "--primary-loop-only",
        "--ctas", "4", "--waves", "4", "--loop-iters", "2",
        "--out", out_htr,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr or p.stdout).strip()[:200]}

    out = p.stdout
    def grab_int(pat, default=0):
        m = re.search(pat, out)
        return int(m.group(1)) if m else default

    def grab_float(pat, default=100.0):
        m = re.search(pat, out)
        return float(m.group(1)) if m else default

    return {
        "ok": True,
        "vgprs": grab_int(r"vgprs=(\d+)"),
        "lds_bytes": grab_int(r"lds=(\d+)"),
        "cfg_blocks": grab_int(r"blocks=(\d+)"),
        "cfg_loops": grab_int(r"loops=(\d+)"),
        "decoded_pct": grab_float(r"\(([0-9.]+)%\)"),
        "unk_opcodes": grab_int(r"unk=(\d+)"),
        "mfma_static": grab_int(r"MFMA=(\d+)"),
        "vmem_static": grab_int(r"LD=(\d+)") + grab_int(r"ST=(\d+)") + grab_int(r"ASYNC=(\d+)"),
    }


# Hard semantic constraints per (arch, role) to prevent silent precision/shape swaps.
ROLE_CONSTRAINTS = {
    ("gfx942", "gemm_fp8"):        {"precision": "fp8"},
    ("gfx942", "gemm_fp8_skinny"): {"precision": "fp8"},
    ("gfx942", "mla_decode"):      {"precision": "fp8", "q_seqlen": (None, 1), "mla_qh": 16},
    ("gfx942", "mla_decode_mtp"):  {"precision": "fp8", "q_seqlen_min": 2, "mla_qh": 16},
    ("gfx942", "fmha_prefill"):    {"allow_sparse": False, "head_dim": 128},
    ("gfx942", "fmoe_fp8"):        {"precision": "fp8", "allow_stage1_only": False},
    ("gfx942", "paged_attn"):      {"precision": "bf16"},
    ("gfx950", "gemm_fp8"):        {"precision": "fp8"},
    ("gfx950", "gemm_fp8_skinny"): {"precision": "fp8"},
    ("gfx950", "gemm_fp4"):        {"precision": "fp4", "allow_mixed_fp6": False},
    ("gfx950", "mla_decode"):      {"precision": "fp8", "q_seqlen": (None, 1), "mla_qh": 64},
    ("gfx950", "mla_decode_mtp"):  {"precision": "fp8", "q_seqlen_min": 2, "mla_qh": 16},
    ("gfx950", "fmha_prefill"):    {"precision": "fp8", "allow_sparse": False, "head_dim": 256},
    ("gfx950", "fmoe_fp8"):        {"precision": "fp8", "allow_stage1_only": False},
    ("gfx950", "paged_attn"):      {"precision": ("bf16", "int8")},
}


def role_constraint_violations(k):
    """Return list of hard precision/shape constraint violations for (arch, role); empty means compliant."""
    cons = ROLE_CONSTRAINTS.get((k["arch"], k["role"]))
    if not cons:
        return []
    errs = []
    if "precision" in cons:
        allowed = cons["precision"] if isinstance(cons["precision"], tuple) else (cons["precision"],)
        if k.get("precision") not in allowed:
            errs.append(f"precision={k.get('precision')} not in {allowed}")
    if "q_seqlen" in cons:
        allowed = cons["q_seqlen"] if isinstance(cons["q_seqlen"], tuple) else (cons["q_seqlen"],)
        if k.get("q_seqlen") not in allowed:
            errs.append(f"q_seqlen={k.get('q_seqlen')} not in {allowed}")
    if "q_seqlen_min" in cons:
        qs = k.get("q_seqlen")
        if qs is None or qs < cons["q_seqlen_min"]:
            errs.append(f"q_seqlen={qs} < {cons['q_seqlen_min']}")
    if "head_dim" in cons and k.get("head_dim") != cons["head_dim"]:
        errs.append(f"head_dim={k.get('head_dim')} != {cons['head_dim']}")
    if "mla_qh" in cons and k.get("mla_qh") != cons["mla_qh"]:
        errs.append(f"mla_qh={k.get('mla_qh')} != {cons['mla_qh']}")
    if cons.get("allow_sparse") is False and k.get("is_sparse"):
        errs.append("sparse variant excluded from default dense role")
    if cons.get("allow_stage1_only") is False and k.get("is_stage1_only"):
        errs.append("stage1-only kernel excluded from fused role")
    if cons.get("allow_mixed_fp6") is False and any(t in k.get("filename", "").lower() for t in ("f4f6", "f6f4", "fp6")):
        errs.append("mixed fp4/fp6 kernel excluded from pure gemm_fp4 role")
    return errs


def check_role_constraints(k):
    """Return True iff kernel `k` satisfies hard precision/shape constraints for its (arch, role)."""
    return len(role_constraint_violations(k)) == 0


def select_best_by_role(kernels, arch):
    """Pick the best decode-clean AND role-constraint-compliant `.co` per role for a given arch."""
    by_role = {}
    for k in kernels:
        if k["arch"] != arch:
            continue
        if not k["audit"].get("ok", False) or k["audit"].get("unk_opcodes", 0) > 0:
            continue
        if not k.get("role_match", check_role_constraints(k)):
            continue
        role = k["role"]
        score = (
            1000 if k["audit"]["unk_opcodes"] == 0 else 0,
            100 if "blockscale" in k["filename"].lower() or "v4" in k["filename"].lower() else 0,
            k["audit"].get("mfma_static", 0),
        )
        if role not in by_role or score > by_role[role][0]:
            by_role[role] = (score, k)
    return {role: item[1] for role, item in sorted(by_role.items())}


# ---------------------------------------------------------------------------
# 4. Main CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Offline AMDGPU .co Collector & Verifier for HeteroSim-GPU v1.7+")
    ap.add_argument("--repo", default=".", help="Path to HeteroSim-GPU repo root")
    ap.add_argument("--arch", default="all", help="Target arch: gfx942, gfx950, mi300x, mi355x, or all")
    ap.add_argument("--scan-dir", action="append", default=[], help="Local directory of .co/.hsaco files to scan")
    ap.add_argument("--from-docker", default="", help="ROCm/SGLang/vLLM Docker image to extract .co from (no GPU needed)")
    ap.add_argument("--compile-hip", nargs="*", default=[], help="HIP/MoRI C++ source files to offline cross-compile")
    ap.add_argument("--compile-triton", nargs="*", default=[], help="Triton specs (file.py:fn[:sig_json]) to AOT compile")
    ap.add_argument("--out-dir", default="tools/collected_co", help="Directory to store newly extracted/compiled .co files")
    ap.add_argument("--manifest", "--out", dest="manifest", default="", help="Output manifest JSON path")
    ap.add_argument("--no-verify", action="store_true", help="Skip ISA decode audit via aiter_isa_extractor.py")
    ap.add_argument("--export-framework-profile", default="", help="Export detected framework_profile.json from --from-docker image")
    args = ap.parse_args()

    repo_root = os.path.abspath(args.repo)
    extractor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "isa_extractor.py")
    target_arch = "all" if args.arch.lower() == "all" else normalize_arch(args.arch)
    out_dir = os.path.join(repo_root, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir

    module_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_co = os.path.join(module_dir, "assets", "real_aiter_co")
    if not os.path.isdir(default_co):
        default_co = os.path.join(repo_root, "tools", "real_aiter_co")
    if not args.scan_dir and not args.from_docker and not args.compile_hip and not args.compile_triton:
        args.scan_dir = [default_co]

    raw_items = []
    for d in args.scan_dir:
        raw_items.extend(collect_from_dir(d, out_dir, target_arch, copy_files=False))
    if args.from_docker:
        raw_items.extend(collect_from_docker(args.from_docker, out_dir, target_arch if target_arch != "all" else "gfx942"))
        if args.export_framework_profile:
            print(
                "[WARN] --export-framework-profile moved to Layer 3 to keep Layer 2 decoupled. "
                "Run: python3 -m modules.framework_graph.cli --mode cycle --from-docker <image> --out <path>",
                file=sys.stderr,
            )
    if args.compile_hip:
        raw_items.extend(compile_hip_offline(args.compile_hip, out_dir, target_arch if target_arch != "all" else "gfx942"))
    if args.compile_triton:
        raw_items.extend(compile_triton_offline(args.compile_triton, out_dir, target_arch if target_arch != "all" else "gfx942"))

    # Deduplicate by absolute path
    seen = set()
    unique_items = []
    for p, arch, src in raw_items:
        ap_path = os.path.abspath(p)
        if ap_path not in seen:
            seen.add(ap_path)
            unique_items.append((ap_path, arch, src))

    kernels = []
    arches_found = set()
    with tempfile.TemporaryDirectory(prefix="co_audit_") as tmp:
        for co_path, arch, src in unique_items:
            arches_found.add(arch)
            meta = classify_co(co_path)
            audit = {"ok": True, "unk_opcodes": 0} if args.no_verify else verify_co_with_extractor(extractor, co_path, tmp)
            entry = {
                "filename": os.path.basename(co_path),
                "path": os.path.relpath(co_path, repo_root),
                "arch": arch,
                "source": src,
                **meta,
                "audit": audit,
            }
            viols = role_constraint_violations(entry)
            entry["role_match"] = (len(viols) == 0)
            if viols: entry["role_reject_reasons"] = viols
            kernels.append(entry)

    best_by_arch = {}
    for arch in sorted(arches_found):
        best_by_arch[arch] = select_best_by_role(kernels, arch)

    manifest = {
        "version": "1.7+",
        "total_kernels": len(kernels),
        "decode_ok": sum(1 for k in kernels if k["audit"].get("ok") and k["audit"].get("unk_opcodes", 0) == 0),
        "role_ok": sum(1 for k in kernels if k["audit"].get("ok") and k["audit"].get("unk_opcodes", 0) == 0 and k.get("role_match")),
        "best_by_arch": best_by_arch,
        "kernels": kernels,
    }

    default_manifest = os.path.join(module_dir, "assets", "kernel_manifest.json")
    if not args.manifest:
        manifest_path = default_manifest if os.path.isdir(os.path.dirname(default_manifest)) else os.path.join(repo_root, "tools", "kernel_manifest.json")
    else:
        manifest_path = os.path.join(repo_root, args.manifest) if not os.path.isabs(args.manifest) else args.manifest
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("=" * 96)
    print(f"Offline AMDGPU .co Collector Complete -> {manifest_path}")
    print(f"Total: {manifest['total_kernels']} kernels | Decode OK (unk=0): {manifest['decode_ok']}/{manifest['total_kernels']} | Role-consistent: {manifest['role_ok']}/{manifest['total_kernels']}")
    print("=" * 96)
    for arch in sorted(best_by_arch.keys()):
        print(f"\n[{arch}] Auto-Selected Best Kernel per Role:")
        for role, k in best_by_arch[arch].items():
            a = k["audit"]
            tile_str = f"{k['tile_bm']}x{k['tile_bn']}x{k['tile_bk']}" if k["tile_bm"] else "-"
            print(f"  {role:<18} -> {k['filename']:<62} | tile={tile_str:<11} | vgpr={a.get('vgprs',0):<3} | loops={a.get('cfg_loops',0):<3} | unk={a.get('unk_opcodes',0)}")


if __name__ == "__main__":
    main()
