#!/usr/bin/env python3
"""
modules/kernel_isa/src/isa_path_pack.py — Full Execution-Path ISA Pack (zero-GPU, container-side).

Builds a device code object (`.co`) and a HeteroSim trace (`.htr`) for EVERY operator on the
inferred execution path, not just the core compute kernels:

  * asset_co      : curated `.co` in modules/kernel_isa/assets (GEMM / MLA / FMHA / FMoE / topK)
  * aiter_so      : AITER prebuilt HIP modules (`aiter/jit/module_*.so`, `.hip_fatbin` bundles)
  * sgl_kernel_so : SGLang custom kernels (`sgl_kernel/common_ops*.so`, multi-bundle `.hip_fatbin`)
  * triton_aot    : Triton kernels AOT-compiled offline via GPUTarget("hip", arch, 64)
  * hipcc         : MoRI `.hip` kernels cross-compiled with `hipcc --genco --offload-arch=<arch>`
  * torch_aten    : ATen kernels extracted from libtorch_hip.so ("CCOB" zstd-compressed bundles)
  * rocblas       : rocBLAS Tensile gfx942 code object for eager torch.mm / torch.bmm
  * no_kernel     : allocator / metadata-only ops (no device kernel on steady path)

Runs INSIDE the SGLang/ROCm container with the repo mounted at /work:

    python3 modules/kernel_isa/src/isa_path_pack.py \
        --pack-dir runs/dryrun_pack_ep8_mi300x --arch gfx942 --image <image>

Outputs (under <pack-dir>/isa_path/):
  isa_path.json  : per-op bindings, provenance, decode stats, ISA mix, gaps
  co/*.co|hsaco  : extracted / compiled device code objects
  htr/*.htr      : one trace per unique execution-path op with a device kernel
"""
import argparse
import ast
import ctypes
import datetime
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ISA_EXTRACTOR = os.path.join(REPO_ROOT, "modules", "kernel_isa", "src", "isa_extractor.py")
MANIFEST = os.path.join(REPO_ROOT, "modules", "kernel_isa", "assets", "kernel_manifest.json")


def _log(msg):
    print(f"[isa_path] {msg}", flush=True)


# ===========================================================================
# 1. Low-level ELF / bundle / CCOB helpers
# ===========================================================================
def elf_funcs_bytes(blob):
    """Return [(symbol_name, size)] for STT_FUNC symbols of an ELF64 device object."""
    if len(blob) < 64 or blob[:4] != b"\x7fELF" or blob[4] != 2:
        return []
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shentsize = struct.unpack_from("<H", blob, 58)[0]
    e_shnum = struct.unpack_from("<H", blob, 60)[0]
    if not e_shoff or not e_shnum:
        return []
    secs = []
    for k in range(e_shnum):
        o = e_shoff + k * e_shentsize
        _, typ, _, _, off, size, link, _, _, entsize = struct.unpack_from("<IIQQQQIIQQ", blob, o)
        secs.append((typ, off, size, link))
    out = []
    for typ, off, size, link in secs:
        if typ != 2 or link >= len(secs):  # SHT_SYMTAB
            continue
        _, soff, ssize, _ = secs[link]
        strdat = blob[soff:soff + ssize]
        n = size // 24
        for j in range(n):
            st_name, st_info, _, _, _, st_size = struct.unpack_from("<IBBHQQ", blob, off + j * 24)
            if ((st_info & 0xF) == 2) and st_size > 0 and st_name < len(strdat):
                end = strdat.find(b"\x00", st_name)
                if end > st_name:
                    nm = strdat[st_name:end].decode("ascii", "ignore")
                    if nm:
                        out.append((nm, int(st_size)))
    return out


def elf_funcs_file(path):
    try:
        with open(path, "rb") as f:
            return elf_funcs_bytes(f.read())
    except OSError:
        return []


_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def parse_clang_bundles(raw):
    """Parse one or more concatenated clang-offload-bundler blobs.
    Returns a list of bundles; each bundle = [(target_id, payload_bytes), ...]."""
    res = []
    pos = 0
    while True:
        i = raw.find(_BUNDLE_MAGIC, pos)
        if i < 0:
            break
        try:
            n = struct.unpack_from("<Q", raw, i + 24)[0]
            if n <= 0 or n > 64:
                pos = i + 4
                continue
            p = i + 32
            ents = []
            for _ in range(n):
                off, size, idlen = struct.unpack_from("<QQQ", raw, p)
                p += 24
                tid = raw[p:p + idlen].decode("ascii", "ignore")
                p += idlen
                ents.append((tid, off, size))
            end = max(a + b for _, a, b in ents)
            if any(("hip" in tid or "amdgcn" in tid) for tid, _, _ in ents) and all(
                a + b <= len(raw) for _, a, b in ents
            ):
                res.append([(tid, raw[i + a:i + a + b]) for tid, a, b in ents])
                pos = i + end
            else:
                pos = i + 4
        except Exception:
            pos = i + 4
    return res


class _Zstd:
    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            lib = ctypes.CDLL("libzstd.so.1")
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_findFrameCompressedSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_findFrameCompressedSize.restype = ctypes.c_size_t
            lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            cls._lib = lib
        return cls._lib


def iter_ccob_bundles(fatbin):
    """Yield decompressed clang-bundle blobs from a PyTorch `.hip_fatbin` (CCOB zstd stream)."""
    z = _Zstd.lib()
    off = 0
    while True:
        i = fatbin.find(b"CCOB", off)
        if i < 0 or i + 24 > len(fatbin):
            break
        _ver, _comp = struct.unpack_from("<HH", fatbin, i + 4)
        _csz, usz = struct.unpack_from("<II", fatbin, i + 8)
        buf = ctypes.create_string_buffer(fatbin[i + 24:])
        fs = z.ZSTD_findFrameCompressedSize(buf, len(fatbin) - i - 24)
        if z.ZSTD_isError(fs):
            off = i + 4
            continue
        out = ctypes.create_string_buffer(usz + 64)
        r = z.ZSTD_decompress(out, usz + 64, buf, fs)
        if not z.ZSTD_isError(r):
            yield out.raw[:r]
        off = i + 24 + int(fs)


def dump_hip_fatbin(so_path, dest):
    """Extract the `.hip_fatbin` section from a shared object (objcopy, with pure-python fallback)."""
    p = subprocess.run(
        ["objcopy", "--dump-section", f".hip_fatbin={dest}", so_path],
        capture_output=True, text=True, timeout=120,
    )
    ok = p.returncode == 0 and os.path.exists(dest) and os.path.getsize(dest) > 0
    if ok:
        return dest
    # pure-python ELF section fallback
    try:
        with open(so_path, "rb") as f:
            blob = f.read()
        e_shoff = struct.unpack_from("<Q", blob, 40)[0]
        e_shentsize = struct.unpack_from("<H", blob, 58)[0]
        e_shnum = struct.unpack_from("<H", blob, 60)[0]
        e_shstrndx = struct.unpack_from("<H", blob, 62)[0]
        shstr_off = struct.unpack_from("<Q", blob, e_shoff + e_shstrndx * e_shentsize + 24)[0]
        shstr_sz = struct.unpack_from("<Q", blob, e_shoff + e_shstrndx * e_shentsize + 32)[0]
        shstr = blob[shstr_off:shstr_off + shstr_sz]
        for k in range(e_shnum):
            o = e_shoff + k * e_shentsize
            nm_off = struct.unpack_from("<I", blob, o)[0]
            end = shstr.find(b"\x00", nm_off)
            nm = shstr[nm_off:end].decode("ascii", "ignore")
            if nm == ".hip_fatbin":
                off, size = struct.unpack_from("<QQ", blob, o + 24)
                with open(dest, "wb") as f:
                    f.write(blob[off:off + size])
                return dest
    except Exception:
        pass
    return None


def _find_first(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return ""


# ===========================================================================
# 2. CoStore: extraction + trace generation
# ===========================================================================
class CoStore:
    def __init__(self, out_dir, arch, cache_dir="", repo_root=REPO_ROOT):
        self.out_dir = os.path.abspath(out_dir)
        self.co_dir = os.path.join(self.out_dir, "co")
        self.htr_dir = os.path.join(self.out_dir, "htr")
        os.makedirs(self.co_dir, exist_ok=True)
        os.makedirs(self.htr_dir, exist_ok=True)
        self.arch = arch
        self.repo_root = repo_root
        self.cache_dir = os.path.abspath(cache_dir) if cache_dir else os.path.join(self.out_dir, "_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.tmp = tempfile.mkdtemp(prefix="isa_path_")
        self._so_elfs = {}
        self._materialized = {}
        self._htr_memo = {}
        self._torch_index = None
        self._torch_entries_meta = []
        self._torch_bin = os.path.join(self.cache_dir, f"torch_blobs_{self.arch}.bin")
        self.htr_ctas = 1
        self.htr_waves = 1

    def cleanup(self):
        if self.tmp and os.path.isdir(self.tmp):
            shutil.rmtree(self.tmp, ignore_errors=True)

    def _tag(self, s):
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:100]

    def co_funcs(self, co_path, blob=None):
        """Kernel symbols of a device ELF; falls back to AMDHSA metadata notes when .symtab is absent."""
        funcs = elf_funcs_bytes(blob) if blob is not None else elf_funcs_file(co_path)
        if funcs:
            return funcs
        try:
            if os.path.dirname(ISA_EXTRACTOR) not in sys.path:
                sys.path.insert(0, os.path.dirname(ISA_EXTRACTOR))
            import isa_extractor as _ie
            entries = _ie._extract_all_co_metadata(co_path)
            return [(e.get("kernel_name", ""), int(e.get("vgprs", 64)) * 16 + int(e.get("lds_bytes", 0)))
                    for e in entries if e.get("kernel_name")]
        except Exception:
            return []

    def write_co(self, tag, data, ext=".co"):
        path = os.path.join(self.co_dir, self._tag(tag) + ext)
        with open(path, "wb") as f:
            f.write(data)
        return path

    # ---- shared-object bundle extraction ---------------------------------
    def elfs_from_so(self, so_path, tag=""):
        if so_path in self._so_elfs:
            return self._so_elfs[so_path]
        tag = tag or os.path.splitext(os.path.basename(so_path))[0]
        fb = os.path.join(self.tmp, self._tag(tag) + ".hip_fatbin")
        if not dump_hip_fatbin(so_path, fb):
            self._so_elfs[so_path] = []
            return []
        with open(fb, "rb") as f:
            data = f.read()
        bundles = []
        if data[:4] == b"CCOB":
            for raw in iter_ccob_bundles(data):
                bundles.extend(parse_clang_bundles(raw))
        else:
            bundles.extend(parse_clang_bundles(data))
        elfs = []
        for bi, entries in enumerate(bundles):
            for tid, payload in entries:
                if "amdgcn" in tid and self.arch in tid and payload[:4] == b"\x7fELF":
                    co = self.write_co(f"{tag}_b{bi}", payload)
                    elfs.append({"co": co, "target": tid, "symbols": elf_funcs_bytes(payload), "index": bi})
        self._so_elfs[so_path] = elfs
        return elfs

    # ---- select a kernel symbol across extracted ELFs --------------------
    @staticmethod
    def pick_func(elfs, patterns):
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            cands = []
            for e in elfs:
                for name, size in e["symbols"]:
                    if rx.search(name):
                        cands.append((size, e, name))
            if cands:
                # exact (case-insensitive) symbol name first, then larger code size
                cands.sort(key=lambda x: (0 if x[2].lower() == pat.lower() else 1, -x[0], x[2]))
                size, e, name = cands[0]
                return e["co"], name, size, len(elfs)
        return None

    # ---- isa_extractor -> .htr ------------------------------------------
    def make_htr(self, co_path, kernel_filter, tag, extra_args=None):
        key = (os.path.abspath(co_path), kernel_filter or "")
        if key in self._htr_memo:
            return self._htr_memo[key]
        htr = os.path.join(self.htr_dir, self._tag(tag) + ".htr")
        cmd = [
            sys.executable, ISA_EXTRACTOR, "--from-co", co_path, "--out", htr,
            "--cfg", "--ctas", str(self.htr_ctas), "--waves", str(self.htr_waves), "--loop-iters", "2",
        ]
        if kernel_filter:
            cmd += ["--kernel", kernel_filter]
        if extra_args:
            cmd += list(extra_args)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            res = {"ok": False, "error": "isa_extractor timeout", "htr": ""}
            self._htr_memo[key] = res
            return res
        out = p.stdout + "\n" + p.stderr
        res = {"ok": p.returncode == 0 and os.path.exists(htr) and os.path.getsize(htr) > 0,
               "htr": htr if os.path.exists(htr) else "", "elapsed_s": round(time.time() - t0, 2)}
        m = re.search(r"CDNA3/4 Binary\s*:\s*(\d+)/(\d+)\s*\(([\d.]+)%\)", out)
        if m:
            res["decoded_insts"] = int(m.group(1))
            res["total_insts"] = int(m.group(2))
            res["decoded_pct"] = float(m.group(3))
        m = re.search(r"AMDHSA Metadata\s*:\s*vgprs=(\d+),\s*lds=(\d+)\s*B", out)
        if m:
            res["vgprs"] = int(m.group(1))
            res["lds_bytes"] = int(m.group(2))
        m = re.search(r"Static ISA Mix\s*:\s*MFMA=(\d+)\s*\|\s*VALU=(\d+).*?SFU=(\d+)\s*\|\s*LDS=(\d+)\s*\|\s*LD=(\d+)\s*\|\s*ST=(\d+)", out)
        if m:
            res["isa_mix"] = {"MFMA": int(m.group(1)), "VALU": int(m.group(2)), "SFU": int(m.group(3)),
                              "LDS": int(m.group(4)), "LD": int(m.group(5)), "ST": int(m.group(6))}
        m = re.search(r"Multi-Branch CFG:\s*blocks=(\d+)", out)
        if m:
            res["cfg_blocks"] = int(m.group(1))
        m = re.search(r"kernel=(.+?)\)\s*$", out, re.M)
        if m:
            res["chosen_kernel"] = m.group(1)
        if not res["ok"]:
            res["error"] = (p.stderr or p.stdout)[-300:]
        self._htr_memo[key] = res
        return res

    # ======================================================================
    # Source resolvers
    # ======================================================================
    def resolve_aiter_so(self, module_name, patterns, tag):
        cands = [
            os.path.join("/sgl-workspace/aiter/aiter/jit", module_name),
        ]
        cands += sorted(glob.glob(f"/opt/venv/lib/python*/site-packages/aiter/jit/{module_name}"))
        cands += sorted(glob.glob(f"/usr/local/lib/python*/dist-packages/aiter/jit/{module_name}"))
        so = next((c for c in cands if os.path.isfile(c)), "")
        if not so:
            return None, f"aiter module not found: {module_name}"
        elfs = self.elfs_from_so(so, self._tag("aiter_" + module_name))
        if not elfs:
            return None, f"no {self.arch} ELF in {so}"
        sel = self.pick_func(elfs, patterns)
        if not sel:
            return None, f"kernel {patterns} not found in {module_name}"
        co, sym, sz, nelf = sel
        return {"backend": "aiter_so", "source": f"aiter/jit/{module_name}", "co": co,
                "kernel_symbol": sym, "func_size": sz, "elfs_in_so": nelf, "kernel_filter": sym}, None

    def resolve_sgl_kernel_so(self, patterns, tag):
        so = _find_first([
            "/opt/venv/lib/python*/site-packages/sglang_kernel-*/sgl_kernel/common_ops*.so",
            "/usr/local/lib/python*/dist-packages/sglang_kernel-*/sgl_kernel/common_ops*.so",
            "/usr/local/lib/python*/site-packages/sgl_kernel/common_ops*.so",
        ])
        if not so:
            return None, "sgl_kernel common_ops*.so not found"
        elfs = self.elfs_from_so(so, "sgl_kernel")
        if not elfs:
            return None, f"no {self.arch} ELF in {so}"
        sel = self.pick_func(elfs, patterns)
        if not sel:
            return None, f"kernel {patterns} not found in sgl_kernel ({len(elfs)} bundles)"
        co, sym, sz, nelf = sel
        return {"backend": "sgl_kernel_so", "source": "sgl_kernel/common_ops.so", "co": co,
                "kernel_symbol": sym, "func_size": sz, "elfs_in_so": nelf, "kernel_filter": sym}, None

    def resolve_triton(self, spec, tag):
        mod_file = spec["file"]
        fn_name = spec["fn"]
        if not os.path.isfile(mod_file):
            return None, f"triton source missing: {mod_file}"
        options = spec.get("options") or {}
        try:
            src = open(mod_file, encoding="utf-8").read()
            tree = ast.parse(src)
            node = None
            for n in ast.walk(tree):
                if isinstance(n, ast.FunctionDef) and n.name == fn_name:
                    node = n
                    break
            if node is None:
                return None, f"triton fn {fn_name} not found in {mod_file}"
            code = ast.get_source_segment(src, node)
            tmp_py = os.path.join(self.tmp, f"triton_{self._tag(fn_name)}.py")
            with open(tmp_py, "w", encoding="utf-8") as f:
                f.write("import triton\nimport triton.language as tl\n@triton.jit\n" + code + "\n")
            sp = importlib.util.spec_from_file_location("triton_aot_" + self._tag(fn_name), tmp_py)
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
            fn = getattr(mod, fn_name)
            import triton
            from triton.backends.compiler import GPUTarget
            from triton.compiler import ASTSource
        except Exception as exc:
            return None, f"triton load failed: {type(exc).__name__}: {exc}"
        target = GPUTarget("hip", self.arch, 64)
        sigs = spec.get("signature_variants") or [spec["signature"]]
        last_err = ""
        for sig in sigs:
            try:
                src_obj = ASTSource(fn=fn, signature=sig, constexprs=spec.get("constexprs") or {})
                compiled = triton.compile(src_obj, target=target, options=options or None)
                hsaco = compiled.asm["hsaco"]
                co = self.write_co(f"{tag}_triton", hsaco, ext=".hsaco")
                funcs = elf_funcs_bytes(hsaco)
                sym = max(funcs, key=lambda x: x[1])[0] if funcs else fn_name
                return {"backend": "triton_aot",
                        "source": f"{os.path.basename(mod_file)}:{fn_name}",
                        "co": co, "kernel_symbol": sym, "func_size": len(hsaco), "elfs_in_so": 1,
                        "kernel_filter": sym,
                        "instantiation": {"signature": sig, "constexprs": spec.get("constexprs") or {},
                                          "options": options}}, None
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
        return None, f"triton compile failed: {last_err}"

    def compile_mori(self, spec, tag):
        src = spec["source"]
        if not os.path.isfile(src):
            return None, f"mori source missing: {src}"
        extra = [str(x) for x in (spec.get("flags") or [])]
        flags = [
            "hipcc", "--genco", f"--offload-arch={self.arch}", "-std=c++17", "-O2",
            "-D__HIP_PLATFORM_AMD__", "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
            "-I/sgl-workspace/mori/include", "-I/sgl-workspace/mori",
            "-I/sgl-workspace/mori/3rdparty/spdlog/include",
        ] + extra
        h = hashlib.sha1((" ".join(flags) + str(os.path.getmtime(src))).encode()).hexdigest()[:10]
        stem = os.path.splitext(os.path.basename(src))[0]
        cached = os.path.join(self.cache_dir, f"mori_{stem}_{self.arch}_{h}.hsaco")
        if not (os.path.exists(cached) and os.path.getsize(cached) > 0):
            tmp_out = cached + ".tmp"
            os.makedirs(self.cache_dir, exist_ok=True)
            try:
                p = subprocess.run(flags + [src, "-o", tmp_out], capture_output=True, text=True, timeout=600)
            except subprocess.TimeoutExpired:
                return None, "hipcc timeout"
            if p.returncode != 0 or not os.path.exists(tmp_out) or os.path.getsize(tmp_out) == 0:
                return None, f"hipcc failed: {(p.stderr or p.stdout)[-300:]}"
            os.replace(tmp_out, cached)
        blob = open(cached, "rb").read()
        co = self.write_co(f"{tag}_mori", blob, ext=".hsaco")
        funcs = self.co_funcs(co, blob)
        sel = self.pick_func([{"co": co, "symbols": funcs}], spec["kernel"])
        if not sel:
            return None, f"mori kernel {spec['kernel']} not found ({len(funcs)} funcs)"
        co2, sym, sz, _ = sel
        return {"backend": "hipcc_mori", "source": f"mori/{os.path.basename(src)}", "co": co2,
                "kernel_symbol": sym, "func_size": sz, "elfs_in_so": 1, "kernel_filter": sym}, None

    # ---- PyTorch ATen kernels from libtorch_hip.so CCOB stream ------------
    def _torch_lib(self):
        cands = sorted(glob.glob("/opt/venv/lib/python*/site-packages/torch/lib/libtorch_hip.so"))
        cands += sorted(glob.glob("/usr/local/lib/python*/site-packages/torch/lib/libtorch_hip.so"))
        return next((c for c in cands if os.path.isfile(c)), "")

    def _torch_entries(self):
        """Yield (entry_idx, {target_id: elf_bytes}) for libtorch_hip.so CCOB entries."""
        lib = self._torch_lib()
        if not lib:
            return
        fb = os.path.join(self.tmp, "libtorch_hip.hip_fatbin")
        if not os.path.exists(fb):
            if not dump_hip_fatbin(lib, fb):
                return
        with open(fb, "rb") as f:
            data = f.read()
        idx = 0
        for raw in iter_ccob_bundles(data):
            elfs = {}
            for bundle in parse_clang_bundles(raw):
                for tid, payload in bundle:
                    if "amdgcn" in tid and self.arch in tid and payload[:4] == b"\x7fELF":
                        elfs[tid] = payload
            yield idx, elfs
            idx += 1

    def torch_index(self):
        if self._torch_index is not None:
            return self._torch_index
        lib = self._torch_lib()
        if not lib:
            self._torch_index = {}
            return {}
        st = os.stat(lib)
        cache_file = os.path.join(self.cache_dir, f"torch_index_{self.arch}.json")
        if os.path.exists(cache_file) and os.path.exists(self._torch_bin):
            try:
                d = json.load(open(cache_file))
                if (d.get("lib_size") == st.st_size and d.get("lib_mtime") == int(st.st_mtime)
                        and d.get("entries")):
                    self._torch_index = d.get("funcs", {})
                    self._torch_entries_meta = d.get("entries") or []
                    return self._torch_index
            except Exception:
                pass
        t0 = time.time()
        funcs = {}
        entries_meta = []
        tmp_bin = self._torch_bin + ".tmp"
        with open(tmp_bin, "wb") as fb_out:
            for idx, elfs in self._torch_entries():
                blob = next(iter(elfs.values()), b"") if elfs else b""
                off = fb_out.tell()
                if blob:
                    fb_out.write(blob)
                entries_meta.append([off, len(blob)])
                for name, size in elf_funcs_bytes(blob):
                    prev = funcs.get(name)
                    if prev is None or size > prev[1]:
                        funcs[name] = [idx, size]
        os.replace(tmp_bin, self._torch_bin)
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"lib_size": st.st_size, "lib_mtime": int(st.st_mtime),
                           "funcs": funcs, "entries": entries_meta}, f)
        except OSError:
            pass
        _log(f"  torch index: {len(funcs)} ATen kernels / {len(entries_meta)} CCOB entries "
             f"from libtorch_hip.so in {time.time()-t0:.1f}s")
        self._torch_index = funcs
        self._torch_entries_meta = entries_meta
        return funcs

    def _torch_entry_bytes(self, entry):
        if entry < 0 or entry >= len(self._torch_entries_meta):
            return b""
        off, size = self._torch_entries_meta[entry]
        if size <= 0:
            return b""
        with open(self._torch_bin, "rb") as f:
            f.seek(off)
            return f.read(size)

    def resolve_torch(self, patterns, tag):
        funcs = self.torch_index()
        if not funcs:
            return None, "libtorch_hip.so / torch index unavailable"
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            cands = [(sz, nm, entry) for nm, (entry, sz) in funcs.items() if rx.search(nm)]
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[0], x[1]))
            sz, nm, entry = cands[0]
            co_key = f"torch_e{entry}"
            if co_key in self._materialized:
                co = self._materialized[co_key]
            else:
                blob = self._torch_entry_bytes(entry)
                if not blob:
                    continue
                co = self.write_co(co_key, blob)
                self._materialized[co_key] = co
            return {"backend": "torch_aten", "source": "libtorch_hip.so", "co": co,
                    "kernel_symbol": nm, "func_size": sz, "elfs_in_so": entry + 1,
                    "kernel_filter": nm}, None
        return None, f"no ATen kernel matches {patterns}"

    def resolve_hipblaslt_fp8(self, tag, patterns=None):
        bar = "B8NF8NS"
        arch = self.arch or "gfx942"
        patterns = patterns or [rf"Cijk_Ailk_Bljk_{bar}", rf"Cijk_Ailk_Bjlk_{bar}", r"Cijk.*B8NF8N", r"Cijk"]
        cands = sorted(glob.glob(f"/opt/rocm/lib/hipblaslt/library/*F8NF8N*{arch}*.co"))
        cands += sorted(glob.glob(f"/opt/rocm/lib/hipblaslt/library/*B8N*{arch}*.co"))
        cands += sorted(glob.glob(f"/opt/rocm/lib/hipblaslt/library/*F8*{arch}*.co"))
        # Deduplicate while preserving preference order
        cands = list(dict.fromkeys(cands))
        for f in cands:
            try:
                data = open(f, "rb").read()
            except OSError:
                continue
            elfs = []
            for raw in iter_ccob_bundles(data):
                for bundle in parse_clang_bundles(raw):
                    for tid, blob in bundle:
                        if "amdgcn" in tid and arch in tid and blob[:4] == b"\x7fELF":
                            elfs.append(blob)
            if not elfs:
                continue
            # pick the first ELF that contains a matching FP8 Cijk kernel
            for blob in elfs:
                co = self.write_co(f"{tag}_hipblaslt", blob)
                funcs = self.co_funcs(co, blob)
                sel = self.pick_func([{"co": co, "symbols": funcs}], patterns)
                if sel:
                    _co, sym, sz, _ = sel
                    return {"backend": "hipblaslt", "source": os.path.basename(f), "co": _co,
                            "kernel_symbol": sym, "func_size": sz, "elfs_in_so": len(elfs),
                            "kernel_filter": sym,
                            "instantiation": {"dtype": "float8_e4m3fnuz",
                                              "arch": arch,
                                              "layout": "Ailk_Bjlk" if "Ailk_Bjlk" in sym else "Ailk_Bljk",
                                              "tensile_library": os.path.basename(f)}}, None
        return None, f"no hipBLASLt FP8 {arch} code object found"

    def resolve_rocblas(self, tag, patterns=None):
        arch = self.arch or "gfx942"
        patterns = patterns or ["Cijk_Ailk_Bljk_BBS", "Cijk.*BBS", "Cijk"]
        cands = sorted(glob.glob(f"/opt/rocm/lib/rocblas/library/TensileLibrary_Type_BB_HPA_*Ailk_Bljk*{arch}*.hsaco"))
        cands += sorted(glob.glob(f"/opt/rocm/lib/rocblas/library/TensileLibrary_Type_BB_HPA_*{arch}*.hsaco"))
        cands += sorted(glob.glob(f"/opt/rocm/lib/rocblas/library/Kernels.so-*{arch}*.hsaco"))
        cands = list(dict.fromkeys(cands))
        for f in cands:
            try:
                blob = open(f, "rb").read()
            except OSError:
                continue
            funcs = self.co_funcs(f, blob)
            if not funcs:
                continue
            sel = self.pick_func([{"co": f, "symbols": funcs}], patterns)
            if sel:
                _co_src, sym, sz, _ = sel
                co = self.write_co(f"{tag}_rocblas", blob)
                return {"backend": "rocblas", "source": os.path.basename(f), "co": co,
                        "kernel_symbol": sym, "func_size": sz, "elfs_in_so": 1, "kernel_filter": sym}, None
        return None, f"no rocBLAS {arch} BF16 GEMM code object found"

    def resolve_asset_co(self, rel_or_name):
        cands = []
        if os.path.isabs(rel_or_name):
            cands.append(rel_or_name)
        else:
            cands.append(os.path.join(self.repo_root, rel_or_name))
            cands.append(os.path.join(self.repo_root, "modules/kernel_isa/assets", rel_or_name))
            cands.append(os.path.join(self.repo_root, "modules/kernel_isa/assets/real_aiter_co",
                                      os.path.basename(rel_or_name)))
        for c in cands:
            if os.path.isfile(c):
                return {"backend": "asset_co", "source": os.path.relpath(c, self.repo_root), "co": c,
                        "kernel_symbol": "", "func_size": 0, "elfs_in_so": 1}, None
        return None, f"asset .co not found: {rel_or_name}"


# ===========================================================================
# 3. Declarative source map for ops that are not bound to a curated `.co`
# ===========================================================================
def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _dtype_kind(d):
    s = str(d or "").lower()
    if "float8" in s or "fp8" in s:
        return "fp8"
    if "bfloat16" in s or "bf16" in s:
        return "bf16"
    if "float16" in s or "half" in s or "fp16" in s:
        return "fp16"
    if "float32" in s or s == "float":
        return "fp32"
    return "other"


def _parse_launch_env(cmd):
    env = {}
    for m in re.finditer(r"(?:^|\s)(?:export\s+)?([A-Z][A-Z0-9_]{1,})=([^\s]+)", cmd or ""):
        env.setdefault(m.group(1), m.group(2).strip("'\""))
    return env


def _flag_int(cmd, name):
    m = re.search(r"--" + re.escape(name) + r"[=\s]+(\d+)", cmd or "")
    return int(m.group(1)) if m else None


def _triton_quant_spec(ctx):
    """Instantiate SGLang's Triton per-group fp8 quant kernel from the actual model/launch config."""
    gs = int(ctx.get("quant_group_size") or 128)
    block = _next_pow2(gs)
    warps = min(max(block // 256, 1), 8)
    in_tok = {"bf16": "*bf16", "fp16": "*fp16", "fp32": "*fp32"}.get(ctx.get("hidden_dtype", "bf16"), "*bf16")
    sig = {"y_ptr": in_tok, "y_q_ptr": "*fp8e4b8", "y_s_ptr": "*fp32", "y_stride": "i32",
           "N": "i32", "eps": "fp32", "bit8_min": "fp32", "bit8_max": "fp32"}
    alt = dict(sig)
    alt["y_q_ptr"] = "*u8"
    return {
        "kind": "triton",
        "file": "/sgl-workspace/sglang/python/sglang/kernels/ops/quantization/fp8_kernel.py",
        "fn": "_per_token_group_quant_8bit",
        "signature": sig,
        "signature_variants": [sig, alt],
        "constexprs": {"BLOCK": block},
        "options": {"num_warps": warps, "num_stages": 1},
        "instantiation": {"group_size": gs, "BLOCK": block, "num_warps": warps, "num_stages": 1,
                          "input": ctx.get("hidden_dtype", "bf16"), "output": "fp8e4b8"},
    }


def load_isa_context(pack_dir):
    """Derive instantiation parameters from the pack's profile / launch command / env / graph."""
    def _load(fn):
        p = os.path.join(pack_dir, fn)
        if os.path.isfile(p):
            try:
                return json.load(open(p, encoding="utf-8"))
            except Exception:
                return {}
        return {}

    prof = _load("framework_profile.json")
    graph = _load("execution_graph.json")
    pack = _load("dryrun_pack.json")
    probe = _load("runtime_probe.json")
    target = pack.get("target") or {}
    cmd = target.get("launch_cmd") or ""
    if not cmd:
        cmd = ((prof.get("provenance") or {}).get("launch_command") or "")
    image_env = dict(probe.get("env") or {})
    cmd_env = _parse_launch_env(cmd)
    env = dict(image_env)
    env.update(cmd_env)

    # model / parallelism dimensions from the graph ops (no weight files needed)
    H = topk = n_routed = None
    for grp in ("dense_layer_ops", "moe_layer_ops", "tail_ops", "mtp_draft_ops"):
        for o in graph.get(grp) or []:
            p = o.get("params") or {}
            if H is None and "H" in p:
                H = int(p["H"])
            if topk is None and "topk" in p:
                topk = int(p["topk"])
            if n_routed is None and "n_routed" in p:
                n_routed = int(p["n_routed"])
            if H is None and o.get("op_type") in ("gemm", "mla_absorb") and "K" in p:
                H = int(p["K"])
    if H is None:
        H = 7168
    if topk is None:
        topk = 8
    if n_routed is None:
        n_routed = 256

    tp = _flag_int(cmd, "tp-size") or (target.get("launch_parallel_flags") or {}).get("tp") or 8
    dp = _flag_int(cmd, "dp-size") or (target.get("launch_parallel_flags") or {}).get("dp") or 1
    ep = _flag_int(cmd, "ep-size") or (target.get("launch_parallel_flags") or {}).get("ep") or 1
    if ep == 1 and "ep" in str(target.get("parallel") or "").lower():
        m = re.search(r"ep(\d+)", str(target.get("parallel")))
        if m:
            ep = int(m.group(1))
    enable_dp_attn = bool(prof.get("enable_dp_attention")) or ("--enable-dp-attention" in cmd)

    # ATen dtype profile from the actual traced meta ops
    aten_meta = {}
    for r in graph.get("raw_traced_aten_ops") or []:
        nm = r.get("aten_op")
        if nm:
            aten_meta.setdefault(nm, []).append({"dtypes": list(r.get("dtypes") or []),
                                                 "shapes": r.get("input_shapes") or []})

    # precision: DeepSeek-R1 is FP8 weights (bf16 activations); verify via traced mm dtypes / profile
    prec = str(prof.get("precision") or "").lower()
    mm_dts = [d for r in aten_meta.get("aten.mm.default") or [] for d in (r.get("dtypes") or [])]
    if any("float8" in str(d).lower() for d in mm_dts):
        prec = "fp8"
    if prec not in ("fp8", "bf16", "fp16"):
        prec = "fp8" if ("deepseek" in str(target.get("model") or prof.get("model") or "").lower()) else "bf16"
    hidden_dtype = "bf16" if prec in ("fp8", "bf16") else prec
    weight_dtype = "float8_e4m3fn" if prec == "fp8" else "bfloat16"

    a2a = str(prof.get("moe_a2a_backend") or "").lower()
    if "mori" in cmd.lower():
        a2a = "mori"
    is_mori = a2a == "mori"

    # SGLang MoriEPDispatcherNormal.set_quant_config: FP8 weights -> dispatch fp8 (per_1x128 quant), combine bf16
    # (SGLANG_MORI_DISPATCH_DTYPE / SGLANG_MORI_COMBINE_DTYPE can override)
    disp_env = str(env.get("SGLANG_MORI_DISPATCH_DTYPE", "")).lower()
    if disp_env in ("bf16", "bf16_dispatch"):
        dispatch_dtype = "bf16"
    elif disp_env in ("fp8", "fp8_dispatch"):
        dispatch_dtype = "fp8_fnuz"
    else:
        dispatch_dtype = "fp8_fnuz" if (is_mori and prec == "fp8") else "bf16"

    comb_env = str(env.get("SGLANG_MORI_COMBINE_DTYPE", "")).lower()
    mori_quant = str(prof.get("mori_quant") or "bf16").lower()
    if comb_env in ("bf16", "fp8", "fp8_direct_cast"):
        combine_mode = comb_env
    else:
        combine_mode = "fp8" if mori_quant in ("fp8-blockwise", "fp8") else "bf16"

    # per-token-group quant size (DeepSeek-R1 FP8 blockwise weight_block_size=[128,128])
    gs = 128
    for k in ("quant_group_size", "fp8_group_size", "weight_block_size"):
        v = prof.get(k)
        if isinstance(v, int) and v > 0:
            gs = v
        elif isinstance(v, (list, tuple)) and v and str(v[-1]).isdigit():
            gs = int(v[-1])
    if int(H) % gs != 0:
        for cand in (128, 64, 32):
            if int(H) % cand == 0:
                gs = cand
                break

    # MoRI NIC define (mori/cmake/MoriDetectDevice.cmake): bnxt -> MORI_DEVICE_NIC_BNXT, ionic -> _IONIC, mlx5 -> none
    nic = str(env.get("MORI_DEVICE_NIC") or "mlx5").lower()
    if nic not in ("mlx5", "bnxt", "ionic"):
        nic = "mlx5"
    nic_define = {"bnxt": "MORI_DEVICE_NIC_BNXT", "ionic": "MORI_DEVICE_NIC_IONIC"}.get(nic, "")
    mori_flags = [f"-D{nic_define}"] if nic_define else []

    # MoRI combine kernel (SGLang sets use_external_inp_buf=True -> _nop2p)
    if combine_mode == "fp8":
        comb_sfx = "bf16_nop2p_fp8_blockwise"
        if int(H) % 512 == 0 and int(topk) in (8, 9) and int(ep) > 4:
            scale_dim = int(env.get("MORI_FP8_COMBINE_SCALE_DIM", 56) or 56)
            block_elems = (int(H) + scale_dim - 1) // max(1, scale_dim)
            if block_elems in (128, 256):
                comb_sfx = f"bf16_nop2p_fp8_blockwise_noweight_block{block_elems}_vec8" + ("_top9" if int(topk) == 9 else "")
    elif combine_mode == "fp8_direct_cast":
        comb_sfx = "bf16_nop2p_fp8cast"
    else:
        comb_sfx = "bf16_nop2p"

    ctx = {
        "launch_cmd": cmd,
        "env_used": {k: env.get(k) for k in ("SGLANG_USE_AITER", "MORI_DEVICE_NIC", "MORI_ENABLE_SDMA",
                                             "SGLANG_MORI_DISPATCH_DTYPE", "SGLANG_MORI_COMBINE_DTYPE",
                                             "MORI_FP8_COMBINE_SCALE_DIM") if env.get(k) is not None},
        "model": {
            "H": int(H), "topk": int(topk), "n_routed": int(n_routed), "precision": prec,
            "weight_dtype": weight_dtype, "hidden_dtype": hidden_dtype,
            "a2a_backend": a2a or "none", "tp": tp, "dp": dp, "ep": ep,
            "enable_dp_attention": enable_dp_attn, "quant_group_size": gs,
            "quant_group_size_source": "DeepSeek-R1 FP8 blockwise default 128 (H=7168 divisible)",
        },
        "mori": {
            "enabled": is_mori,
            "quant": mori_quant,
            "dispatch_dtype": dispatch_dtype,
            "dispatch_kernel": f"EpDispatchIntraNodeKernel_{dispatch_dtype}" if is_mori else "",
            "dispatch_quant": ("aiter_per_group_quant" if dispatch_dtype == "fp8_fnuz" else "none") if is_mori else "none",
            "combine_mode": combine_mode,
            "combine_kernel": f"EpCombineIntraNodeKernel_{comb_sfx}" if is_mori else "",
            "nic": nic,
            "nic_define": nic_define,
            "hipcc_flags": mori_flags,
            "use_external_inp_buf": True,
            "overlap_mode": prof.get("mori_overlap_mode"),
            "source_note": ("SGLang MoriEPDispatcherNormal: FP8 weights -> set_quant_config dispatch=fp8(per_1x128) combine=bf16; "
                            "NIC define from mori/cmake/MoriDetectDevice.cmake; default mlx5 requires no define"),
        },
        "hidden_dtype": hidden_dtype,
        "quant_group_size": gs,
        "aten_meta": aten_meta,
    }
    ctx["triton_quant"] = _triton_quant_spec(ctx)

    # auxiliary kernels on the real path: MoRI dispatch fp8 quant (aiter per_group_quant_hip -> module_quant)
    aux_specs = []
    if is_mori and dispatch_dtype == "fp8_fnuz":
        aux_specs.append({
            "name": "mori_dispatch_fp8_quant",
            "reason": "SGLang MoriEPDispatcherNormal.dispatch_a: fp8 weights => DispatchDtype.fp8, "
                      "get_hip_quant(QuantType.per_1x128)=per_group_quant_hip(group_size=128) -> module_quant",
            "instantiation": {"op": "per_group_quant_hip", "group_size": gs, "input": "bf16", "output": "fp8e4b8",
                              "call": "dynamic_per_token_scaled_quant(y, x.view(-1, group_size), scale)"},
            "spec": {"kind": "aiter_so", "module": "module_quant.so",
                     "kernel": ["dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32",
                                "dynamic_per_token_scaled_quant_kernel.*DF16bDB8_Li32",
                                "dynamic_per_token_scaled_quant_kernel.*DF16b.*DB8",
                                "dynamic_per_token_scaled_quant_kernel"],
                     "instantiation": {"group_size": gs, "input": "bf16", "output": "fp8e4b8",
                                       "block": 32}},
        })
    ctx["aux_specs"] = aux_specs
    return ctx


FRAMEWORK_SOURCES = {
    "input_rmsnorm_fp8_quant": [
        {"kind": "aiter_so", "module": "module_rmsnorm.so",
         "kernel": ["rmsnorm_quant_opus", "rmsnorm2d_fwd", "rmsnorm"]},
    ],
    "post_attn_rmsnorm_fp8_quant": [
        {"kind": "aiter_so", "module": "module_rmsnorm.so",
         "kernel": ["rmsnorm_quant_opus", "rmsnorm2d_fwd", "rmsnorm"]},
    ],
    "mtp_eh_norm": [
        {"kind": "aiter_so", "module": "module_rmsnorm.so",
         "kernel": ["rmsnorm_quant_opus", "rmsnorm2d_fwd", "rmsnorm"]},
    ],
    "rope_and_kv_append": [
        {"kind": "sgl_kernel_so", "kernel": ["rotary_embedding_kernel.*bfloat16", "rotary_embedding_kernel"]},
        {"kind": "aiter_so", "module": "module_rope_1c_cached_positions_offsets_fwd.so", "kernel": ["OpCachedFwd"]},
    ],
    "moe_align_block_size": [
        {"kind": "sgl_kernel_so", "kernel": ["moe_align_block_size_kernelIi", "moe_align_block_size_kernel"]},
        {"kind": "aiter_so", "module": "module_moe_sorting.so", "kernel": ["MoeSorting"]},
    ],
    "moe_layout_copy": [
        {"kind": "sgl_kernel_so", "kernel": ["count_and_sort_expert_tokens_kernelIi", "count_and_sort_expert_tokens_kernel"]},
        {"kind": "aiter_so", "module": "module_moe_sorting.so", "kernel": ["MoeSorting"]},
    ],
    "mori_fp8_blockwise_quant": [
        {"kind": "aiter_so", "module": "module_quant.so",
         "kernel": ["dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32",
                    "dynamic_per_token_scaled_quant_kernel.*DF16bDB8_Li32",
                    "dynamic_per_token_scaled_quant_kernel.*DF16b.*DB8",
                    "dynamic_per_token_scaled_quant_kernel"]},
    ],
    "sampler_verify": [
        {"kind": "sgl_kernel_so", "kernel": ["VerifyTreeGreedy", "build_tree_efficient"]},
        {"kind": "aiter_so", "module": "module_sample.so", "kernel": ["random_sample_kernel", "sample"]},
    ],
    "mori_ep_dispatch_a2a": [
        {"kind": "hipcc_mori", "source": "/sgl-workspace/mori/src/ops/kernels/ep_intranode.hip",
         "kernel": ["EpDispatchIntraNodeKernel_bf16", "EpDispatchIntraNodeKernel", "EpDispatch"]},
    ],
    "mori_ep_combine_a2a": [
        {"kind": "hipcc_mori", "source": "/sgl-workspace/mori/src/ops/kernels/ep_intranode.hip",
         "kernel": ["EpCombineIntraNodeKernel_bf16_nop2p", "EpCombineIntraNodeKernel", "EpCombine"]},
    ],
}


def _aten_source_specs(op, dtype):
    k = _dtype_kind(dtype)
    if op == "aten.empty.memory_format":
        return [{"kind": "no_kernel", "note": "host-side caching allocator (no device kernel on steady path)"}]
    if op == "aten._to_copy.default":
        py = {
            "bf16": ["direct_copy_kernel_cuda.*BFloat16", "float8_copy_kernel_cuda.*N3c108BFloat16",
                     "copy.*BFloat16", "copy_kernel_cuda"],
            "fp32": ["direct_copy_kernel_cuda.*EUlfE", "float8_copy_kernel_cuda.*EUlfE3",
                     "copy_kernel_cuda.*EUlf", "copy_kernel_cuda"],
        }.get(k, ["copy_kernel_cuda"])
        return [{"kind": "torch_aten", "patterns": py}]
    if op == "aten.pow.Tensor_Scalar":
        py = {
            "fp32": ["pow_tensor_scalar_kernel_implIffE", "pow_tensor_scalar_kernel_implIf"],
            "bf16": ["pow_tensor_scalar_kernel_implIN3c108BFloat16ES5_", "pow_tensor_scalar_kernel_implIN3c108BFloat16"],
        }.get(k, ["pow_tensor_scalar_kernel_impl"])
        return [{"kind": "torch_aten", "patterns": py}]
    if op == "aten.mean.dim":
        py = {
            "fp32": ["reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_7MeanOpsIffffE", "ReduceOpIfNS0_7MeanOpsIffffE", "MeanOpsIfff", "MeanOpsIf"],
            "bf16": ["ReduceOpIN3c108BFloat16ENS0_7MeanOpsIS4_ffS4_EE", "ReduceOpIN3c108BFloat16ENS0_7MeanOps", "MeanOps.*BFloat16"],
        }.get(k, ["reduce_kernel.*Mean", "reduce_kernel"])
        return [{"kind": "torch_aten", "patterns": py}]
    if op == "aten.add_.Scalar":
        py = {
            "fp32": ["vectorized_templated_elementwise_kernel.*CUDAFunctor_addIfE", "vectorized_templated_elementwise_kernel", "CUDAFunctor_addIfE"],
            "bf16": ["CUDAFunctor_addIN3c108BFloat16E", "CUDAFunctor_addIN3c108BFloat16"],
        }.get(k, ["CUDAFunctor_add"])
        return [{"kind": "torch_aten", "patterns": py}]
    if op == "aten.rsqrt.default":
        py = {
            "fp32": ["rsqrt_kernel_cuda.*EUlfE", "rsqrt_kernel_cuda.*EUlf", "rsqrt_kernel_cuda"],
            "bf16": ["rsqrt_kernel_cuda.*N3c108BFloat16"],
        }.get(k, ["rsqrt_kernel_cuda"])
        return [{"kind": "torch_aten", "patterns": py}]
    if op == "aten.mul.Tensor":
        py = {
            "fp32": ["vectorized_templated_elementwise_kernel.*BinaryFunctorIfff.*MulFunctorIfE", "BinaryFunctorIfff.*MulFunctorIfE", "MulFunctorIfE"],
            "bf16": ["binary_internal10MulFunctorIN3c108BFloat16E", "MulFunctor.*BFloat16", "vectorized_elementwise_kernel"],
        }.get(k, ["MulFunctor", "vectorized_elementwise_kernel"])
        return [{"kind": "torch_aten", "patterns": py}]
    if op in ("aten.mm.default", "aten.bmm.default"):
        if k == "fp8":
            return [{"kind": "hipblaslt_fp8", "instantiation": {"dtype": "float8_e4m3fnuz", "layout": "Ailk_Blk"}}]
        if k == "bf16":
            return [{"kind": "rocblas", "instantiation": {"dtype": "bfloat16", "layout": "Ailk_Bljk"}}]
        return [{"kind": "rocblas"}, {"kind": "hipblaslt_fp8"}]
    return []


def _load_pack_ops(pack_dir):
    g_path = os.path.join(pack_dir, "execution_graph.json")
    if not os.path.isfile(g_path):
        raise SystemExit(f"missing {g_path}")
    graph = json.load(open(g_path, encoding="utf-8"))
    l2_bound = {}
    p_path = os.path.join(pack_dir, "dryrun_pack.json")
    if os.path.isfile(p_path):
        try:
            p = json.load(open(p_path, encoding="utf-8"))
            for o in (p.get("l2") or {}).get("ops", []):
                if o.get("bound_co"):
                    l2_bound[o.get("name")] = o.get("bound_co")
        except Exception:
            pass
    fw = {}
    for grp in ("dense_layer_ops", "moe_layer_ops", "tail_ops", "mtp_draft_ops"):
        for o in graph.get(grp) or []:
            nm = o.get("name")
            if not nm:
                continue
            rec = fw.setdefault(nm, {
                "name": nm, "op_type": o.get("op_type"), "co_role": o.get("co_role") or "",
                "bound_co": "", "groups": [], "params": o.get("params") or {},
            })
            if grp not in rec["groups"]:
                rec["groups"].append(grp)
            if o.get("bound_co") and not rec["bound_co"]:
                rec["bound_co"] = o["bound_co"]
            if nm in l2_bound and not rec["bound_co"]:
                rec["bound_co"] = l2_bound[nm]
            if not rec["co_role"] and o.get("co_role"):
                rec["co_role"] = o["co_role"]
    aten = []
    seen = set()
    for r in graph.get("raw_traced_aten_ops") or []:
        nm = r.get("aten_op")
        if nm and nm not in seen:
            seen.add(nm)
            aten.append(nm)
    return fw, aten


def _aten_variants(meta_list):
    order, cnt = [], {}
    for r in meta_list or []:
        dt = tuple(r.get("dtypes") or [])
        if dt not in cnt:
            cnt[dt] = 0
            order.append(dt)
        cnt[dt] += 1
    order.sort(key=lambda d: (-cnt[d], [str(x) for x in d]))
    return [{"dtypes": list(d), "count": cnt[d]} for d in order]


def _resolve_op(store, rec, is_aten=False, dtype="", ctx=None, override_specs=None):
    """Resolve one op record to a binding dict or a gap dict."""
    name = rec["name"]
    gaps = []
    tag = ("aten_" if is_aten else "") + name.split(".")[0].replace("aten_", "")
    if dtype:
        tag += "_" + (_dtype_kind(dtype) or "dtype")

    if not is_aten:
        bco = rec.get("bound_co") or ""
        if bco:
            b, err = store.resolve_asset_co(bco)
            if b:
                return b, None
            gaps.append(err)
        role = rec.get("co_role") or ""
        if role and not bco:
            try:
                m = json.load(open(MANIFEST, encoding="utf-8"))
                ent = ((m.get("best_by_arch") or {}).get(store.arch) or {}).get(role)
                if ent and ent.get("path"):
                    b, err = store.resolve_asset_co(ent["path"])
                    if b:
                        b["source"] = f"manifest:{role}"
                        return b, None
                    gaps.append(err)
            except Exception:
                pass
        specs = override_specs
        if specs is None and ctx:
            mori = ctx.get("mori") or {}
            if name == "mori_ep_dispatch_a2a" and mori.get("enabled"):
                specs = [{"kind": "hipcc_mori", "source": "/sgl-workspace/mori/src/ops/kernels/ep_intranode.hip",
                          "kernel": [mori["dispatch_kernel"], "EpDispatchIntraNodeKernel", "EpDispatch"],
                          "flags": mori.get("hipcc_flags") or [],
                          "instantiation": {"mori_nic": mori.get("nic"), "nic_define": mori.get("nic_define"),
                                            "dispatch_dtype": mori.get("dispatch_dtype"),
                                            "source_note": mori.get("source_note")}}]
            elif name == "mori_ep_combine_a2a" and mori.get("enabled"):
                specs = [{"kind": "hipcc_mori", "source": "/sgl-workspace/mori/src/ops/kernels/ep_intranode.hip",
                          "kernel": [mori["combine_kernel"], "EpCombineIntraNodeKernel", "EpCombine"],
                          "flags": mori.get("hipcc_flags") or [],
                          "instantiation": {"mori_nic": mori.get("nic"), "nic_define": mori.get("nic_define"),
                                            "combine_mode": mori.get("combine_mode"),
                                            "use_external_inp_buf": mori.get("use_external_inp_buf"),
                                            "source_note": mori.get("source_note")}}]
            elif name == "mori_fp8_blockwise_quant":
                specs = [{"kind": "aiter_so", "module": "module_quant.so",
                          "kernel": ["dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32",
                                     "dynamic_per_token_scaled_quant_kernel.*DF16bDB8_Li32",
                                     "dynamic_per_token_scaled_quant_kernel.*DF16b.*DB8",
                                     "dynamic_per_token_scaled_quant_kernel"],
                          "instantiation": {"group_size": ctx.get("quant_group_size"),
                                            "input": ctx.get("hidden_dtype"), "output": "fp8e4b8"}},
                         ctx.get("triton_quant")] + (FRAMEWORK_SOURCES.get(name) or [])
        if specs is None:
            specs = FRAMEWORK_SOURCES.get(name) or []
    else:
        specs = override_specs if override_specs is not None else _aten_source_specs(name, dtype)

    for spec in specs:
        kind = spec.get("kind")
        if kind == "no_kernel":
            return {"backend": "no_kernel", "source": spec.get("note", "no device kernel"),
                    "co": "", "kernel_symbol": "", "func_size": 0, "no_kernel": True}, None
        if kind == "aiter_so":
            b, err = store.resolve_aiter_so(spec["module"], spec["kernel"], tag)
        elif kind == "sgl_kernel_so":
            b, err = store.resolve_sgl_kernel_so(spec["kernel"], tag)
        elif kind == "triton":
            b, err = store.resolve_triton(spec, tag)
        elif kind == "hipcc_mori":
            b, err = store.compile_mori(spec, tag)
        elif kind == "torch_aten":
            b, err = store.resolve_torch(spec["patterns"], tag)
        elif kind == "rocblas":
            b, err = store.resolve_rocblas(tag)
        elif kind == "hipblaslt_fp8":
            b, err = store.resolve_hipblaslt_fp8(tag)
        else:
            b, err = None, f"unknown source kind: {kind}"
        if b:
            if spec.get("instantiation") and "instantiation" not in b:
                b["instantiation"] = spec["instantiation"]
            if is_aten and dtype and "instantiation" not in b:
                b["instantiation"] = {"dtype": dtype}
            return b, None
        gaps.append(f"{kind}: {err}")
    return None, {"op": name, "op_type": rec.get("op_type"), "reason": "; ".join(gaps) or "no source rule"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Full execution-path ISA pack (container side, zero GPU)")
    ap.add_argument("--pack-dir", required=True, help="dryrun_pack output dir (contains execution_graph.json)")
    ap.add_argument("--out-subdir", default="isa_path")
    ap.add_argument("--arch", default="gfx942")
    ap.add_argument("--image", default="", help="provenance only")
    ap.add_argument("--cache-dir", default="", help="shared build/index cache (default: <pack>/isa_path/_cache)")
    ap.add_argument("--htr-ctas", type=int, default=1, help="CTAs to expand in each .htr (1 = pure per-wave ISA stream)")
    ap.add_argument("--htr-waves", type=int, default=1, help="waves to expand in each .htr (1 = pure per-wave ISA stream)")
    args = ap.parse_args(argv)

    t0 = time.time()
    pack_dir = os.path.abspath(args.pack_dir)
    out_dir = os.path.join(pack_dir, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)
    store = CoStore(out_dir=out_dir, arch=args.arch, cache_dir=args.cache_dir)
    store.htr_ctas = max(1, int(args.htr_ctas))
    store.htr_waves = max(1, int(args.htr_waves))

    fw, aten = _load_pack_ops(pack_dir)
    ctx = load_isa_context(pack_dir)
    _log(f"pack={os.path.relpath(pack_dir, REPO_ROOT)} arch={args.arch} framework_ops={len(fw)} aten_ops={len(aten)}")
    _log(f"  context: H={ctx['model']['H']} topk={ctx['model']['topk']} prec={ctx['model']['precision']} "
         f"a2a={ctx['model']['a2a_backend']} mori_dispatch={ctx['mori']['dispatch_kernel'] or '-'} "
         f"mori_combine={ctx['mori']['combine_kernel'] or '-'} nic={ctx['mori']['nic']}"
         + (f" (define={ctx['mori']['nic_define']})" if ctx['mori']['nic_define'] else " (no NIC define)")
         + f" triton={ctx['triton_quant']['instantiation']}")

    fw_out, aten_out, aux_out, gaps = [], [], [], []
    by_backend = {}
    all_htr = set()

    for i, name in enumerate(sorted(fw)):
        rec = fw[name]
        binding, gap = _resolve_op(store, rec, is_aten=False, ctx=ctx)
        entry = {"name": name, "op_type": rec.get("op_type"), "co_role": rec.get("co_role"),
                 "groups": rec.get("groups"), "params": rec.get("params")}
        if binding is None:
            entry["backend"] = "unresolved"
            gaps.append(gap)
            fw_out.append(entry)
            continue
        entry.update({
            "backend": binding["backend"], "source": binding["source"],
            "kernel_symbol": binding.get("kernel_symbol", ""), "func_size": binding.get("func_size"),
            "co": os.path.relpath(binding["co"], out_dir) if binding.get("co") else "",
        })
        if binding.get("instantiation"):
            entry["instantiation"] = binding["instantiation"]
        by_backend[binding["backend"]] = by_backend.get(binding["backend"], 0) + 1
        if binding.get("co") and not binding.get("no_kernel"):
            h = store.make_htr(binding["co"], binding.get("kernel_filter") or "", name)
            if h.get("htr"):
                all_htr.add(os.path.abspath(h["htr"]))
            entry.update({
                "htr": os.path.relpath(h["htr"], out_dir) if h.get("htr") else "",
                "decoded_pct": h.get("decoded_pct"), "n_insts": h.get("decoded_insts"),
                "vgprs": h.get("vgprs"), "lds_bytes": h.get("lds_bytes"),
                "isa_mix": h.get("isa_mix"), "chosen_kernel": h.get("chosen_kernel", ""),
            })
            if not h.get("ok"):
                gaps.append({"op": name, "op_type": rec.get("op_type"), "reason": "htr failed: " + str(h.get("error", ""))[:200]})
            _log(f"  [{i+1}/{len(fw)}] {name} -> {binding['backend']} {os.path.basename(binding['co'])} "
                 f"kernel={h.get('chosen_kernel', '')[:70]} decode={h.get('decoded_pct')}% insts={h.get('decoded_insts')}")
        fw_out.append(entry)

    # auxiliary kernels on the real path (e.g. aiter per-group quant before MoRI fp8 dispatch)
    for spec_rec in ctx.get("aux_specs") or []:
        rec = {"name": spec_rec["name"], "op_type": "aux"}
        binding, gap = _resolve_op(store, rec, is_aten=False, ctx=ctx, override_specs=[spec_rec["spec"]])
        entry = {"name": spec_rec["name"], "op_type": "aux", "reason": spec_rec.get("reason", "")}
        if binding is None:
            entry["backend"] = "unresolved"
            gaps.append(gap)
            aux_out.append(entry)
            continue
        entry.update({
            "backend": binding["backend"], "source": binding["source"],
            "kernel_symbol": binding.get("kernel_symbol", ""), "func_size": binding.get("func_size"),
            "co": os.path.relpath(binding["co"], out_dir) if binding.get("co") else "",
            "instantiation": binding.get("instantiation") or spec_rec.get("instantiation"),
        })
        by_backend[binding["backend"]] = by_backend.get(binding["backend"], 0) + 1
        h = store.make_htr(binding["co"], binding.get("kernel_filter") or "", spec_rec["name"])
        if h.get("htr"):
            all_htr.add(os.path.abspath(h["htr"]))
        entry.update({
            "htr": os.path.relpath(h["htr"], out_dir) if h.get("htr") else "",
            "decoded_pct": h.get("decoded_pct"), "n_insts": h.get("decoded_insts"),
            "vgprs": h.get("vgprs"), "lds_bytes": h.get("lds_bytes"),
            "isa_mix": h.get("isa_mix"), "chosen_kernel": h.get("chosen_kernel", ""),
        })
        if not h.get("ok"):
            gaps.append({"op": spec_rec["name"], "op_type": "aux", "reason": "htr failed: " + str(h.get("error", ""))[:200]})
        _log(f"  [aux] {spec_rec['name']} -> {binding['backend']} {os.path.basename(binding['co'])} "
             f"kernel={h.get('chosen_kernel', '')[:70]} decode={h.get('decoded_pct')}% insts={h.get('decoded_insts')}")
        aux_out.append(entry)

    for i, name in enumerate(aten):
        variants_meta = _aten_variants(ctx["aten_meta"].get(name))
        if not variants_meta:
            variants_meta = [{"dtypes": [], "count": 1}]
        entry = {"name": name, "op_type": "aten",
                 "dtype_primary": variants_meta[0]["dtypes"][0] if variants_meta[0]["dtypes"] else "",
                 "variants": []}
        multi = len(variants_meta) > 1
        primary_ok = False
        for vi, vm in enumerate(variants_meta[:4]):
            dtype = vm["dtypes"][0] if vm["dtypes"] else ""
            vtag = f"{name}__{_dtype_kind(dtype)}" if multi and dtype else name
            binding, gap = _resolve_op(store, {"name": name, "op_type": "aten"}, is_aten=True, dtype=dtype, ctx=ctx)
            v = {"dtypes": vm["dtypes"], "count": vm["count"]}
            if binding is None:
                v["backend"] = "unresolved"
                if vi == 0:
                    entry["backend"] = "unresolved"
                    gaps.append(gap)
                entry["variants"].append(v)
                continue
            v.update({
                "backend": binding["backend"], "source": binding["source"],
                "kernel_symbol": binding.get("kernel_symbol", ""), "func_size": binding.get("func_size"),
                "co": os.path.relpath(binding["co"], out_dir) if binding.get("co") else "",
            })
            if binding.get("instantiation"):
                v["instantiation"] = binding["instantiation"]
            if vi == 0:
                by_backend[binding["backend"]] = by_backend.get(binding["backend"], 0) + 1
            if binding.get("co") and not binding.get("no_kernel"):
                h = store.make_htr(binding["co"], binding.get("kernel_filter") or "", vtag)
                if h.get("htr"):
                    all_htr.add(os.path.abspath(h["htr"]))
                v.update({
                    "htr": os.path.relpath(h["htr"], out_dir) if h.get("htr") else "",
                    "decoded_pct": h.get("decoded_pct"), "n_insts": h.get("decoded_insts"),
                    "vgprs": h.get("vgprs"), "lds_bytes": h.get("lds_bytes"),
                    "isa_mix": h.get("isa_mix"), "chosen_kernel": h.get("chosen_kernel", ""),
                })
                if not h.get("ok"):
                    gaps.append({"op": f"{name}[{dtype}]", "op_type": "aten",
                                 "reason": "htr failed: " + str(h.get("error", ""))[:200]})
                _log(f"  [aten {i+1}/{len(aten)}{('/'+_dtype_kind(dtype)) if multi else ''}] {name} -> {binding['backend']} "
                     f"{os.path.basename(binding['co'])} kernel={h.get('chosen_kernel', '')[:60]} "
                     f"decode={h.get('decoded_pct')}% insts={h.get('decoded_insts')}")
            entry["variants"].append(v)
            if vi == 0:
                primary_ok = True
                for k in ("backend", "source", "kernel_symbol", "co", "htr", "decoded_pct", "n_insts",
                          "vgprs", "lds_bytes", "isa_mix", "chosen_kernel", "instantiation"):
                    if k in v:
                        entry[k] = v[k]
        if not primary_ok and entry.get("backend") != "unresolved":
            entry["backend"] = "unresolved"
        aten_out.append(entry)

    def _count_htr(lst):
        return sum(1 for e in lst if e.get("htr"))

    def _count_nokernel(lst):
        return sum(1 for e in lst if e.get("backend") == "no_kernel")

    def _count_unresolved(lst):
        return sum(1 for e in lst if e.get("backend") == "unresolved")

    dec_pcts = []
    for e in fw_out + aten_out + aux_out:
        if isinstance(e.get("decoded_pct"), (int, float)):
            dec_pcts.append(e["decoded_pct"])
        for v in e.get("variants") or []:
            if isinstance(v.get("decoded_pct"), (int, float)):
                dec_pcts.append(v["decoded_pct"])
    htr_files = sorted(all_htr)
    co_files = sorted(glob.glob(os.path.join(store.co_dir, "*")))
    summary = {
        "framework_ops_unique": len(fw_out),
        "framework_ops_with_htr": _count_htr(fw_out),
        "framework_ops_no_kernel": _count_nokernel(fw_out),
        "framework_ops_unresolved": _count_unresolved(fw_out),
        "aten_ops_unique": len(aten_out),
        "aten_ops_with_htr": _count_htr(aten_out),
        "aten_ops_no_kernel": _count_nokernel(aten_out),
        "aten_ops_unresolved": _count_unresolved(aten_out),
        "aten_specializations": sum(len(e.get("variants") or []) for e in aten_out),
        "aux_kernels": len(aux_out),
        "aux_kernels_with_htr": _count_htr(aux_out),
        "total_htr": len(htr_files),
        "total_htr_bytes": sum(os.path.getsize(p) for p in htr_files if os.path.exists(p)),
        "total_co_files": len(co_files),
        "total_co_bytes": sum(os.path.getsize(p) for p in co_files),
        "by_backend": by_backend,
        "decoded_kernels": len(dec_pcts),
        "mean_decode_pct": round(sum(dec_pcts) / len(dec_pcts), 2) if dec_pcts else None,
        "decode_100pct_htr": sum(1 for x in dec_pcts if x >= 99.95),
    }
    public_ctx = {
        "launch_cmd": ctx.get("launch_cmd"),
        "env_used": ctx.get("env_used"),
        "model": ctx.get("model"),
        "mori": ctx.get("mori"),
        "triton_quant": {k: v for k, v in (ctx.get("triton_quant") or {}).items() if k != "signature_variants"},
        "aten_dtype_primary": {e["name"]: (e.get("variants") or [{}])[0].get("dtypes") for e in aten_out},
    }
    out = {
        "schema": "heterosim.isa_path.v2",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "arch": args.arch,
        "image": args.image,
        "pack_dir": os.path.relpath(pack_dir, REPO_ROOT) if pack_dir.startswith(REPO_ROOT) else pack_dir,
        "elapsed_s": round(time.time() - t0, 2),
        "context": public_ctx,
        "summary": summary,
        "framework_ops": fw_out,
        "aux_kernels": aux_out,
        "aten_ops": aten_out,
        "gaps": gaps,
    }
    jp = os.path.join(out_dir, "isa_path.json")
    try:
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        _log(f"done {out['elapsed_s']}s: {json.dumps(summary, ensure_ascii=False)}")
        _log(f"-> {os.path.relpath(jp, REPO_ROOT) if jp.startswith(REPO_ROOT) else jp}")
    finally:
        store.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
