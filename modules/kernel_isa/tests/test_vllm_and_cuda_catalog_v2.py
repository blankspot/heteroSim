"""Round 5 P2 tests: Modular vLLM FrameworkAdapter & CUDA sm_90/sm_100 GpuBackendAdapter."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts.execution_disclosure import (
    SCHEMA as DISCLOSURE_SCHEMA,
    STATIC_BOUNDARY_CODES,
)
from modules.kernel_isa.src.kernel_store import (
    KernelStore,
    load_host_launch_specs,
)
from tools.ingest_adapters import (
    AmdgcnBackendAdapter,
    CudaBackendAdapter,
    SGLangAdapter,
    VllmAdapter,
    build_catalog_v2_from_rootfs,
    extract_cuda_htr_traces,
    write_catalog_v2_bundle,
)

SIM_BIN = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")

_SAMPLE_VLLM_CONFIG_PY = """
from dataclasses import dataclass, field
from typing import List

@dataclass
class CompilationConfig:
    cudagraph_mode: str = "FULL_DECODE_ONLY"
    cudagraph_capture_sizes: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])
    enable_fusion: bool = True
"""

_SAMPLE_VLLM_ALL2ALL_PY = """
all2all_backend = "deepep_low_latency"
VLLM_ALL2ALL_BACKEND = "deepep_low_latency"
num_sms = 32
warps_per_block = 8
rdma_block_num = 8
max_num_tokens_per_rank = 128
enable_sdma = True
two_stage_threshold_bytes = 524288
"""

_SAMPLE_VLLM_TRITON_MOE_JSON = {
    "1": {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 4,
        "num_warps": 4,
        "num_stages": 2,
    },
    "16": {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 3,
    },
    "64": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 4,
    },
}

_SAMPLE_CUOBJDUMP_RES_USAGE = """
Fatbin elf code:
================
arch = sm_90
code version = [1,7]
producer = <unknown>
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:16
 Function _Z18flash_wgmma_kernelPf:
  REG:64 STACK:16 SHARED:49152 LOCAL:0 CONSTANT[0]:384 CONSTANT[2]:128 SURFACE:1 TEXTURE:2
 Function _Z16tiny_elem_kernelPf:
  REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:360
"""

_SAMPLE_NVDISASM_SASS = """
Function _Z18flash_wgmma_kernelPf
/*0000*/                   LDG.E.128 R4, [R2.64] ;
/*0010*/                   CP.ASYNC.CG.SHARED.GLOBAL [R8], [R10.64], 0x10 ;
/*0020*/                   LDGDEPBAR ;
/*0030*/                   DEPBAR.LE SB0, 0x0 ;
/*0040*/                   STS.64 [R12], R4 ;
/*0050*/                   LDS.128 R16, [R12] ;
/*0060*/                   BAR.SYNC 0x0 ;
/*0070*/                   WGMMA.MMA_ASYNC.SYNC.ALIGNED.M64N64K16.F32.F16.F16 R20, desc[UR4], desc[UR6] ;
/*0080*/                   HMMA.16816.F16 R24, R16, R18, R24 ;
/*0090*/                   UTMA.LDG.2D [R28], [R30] ;
/*00a0*/                   ATOMG.E.ADD.F32.SYS R32, [R34.64], R36 ;
/*00b0*/                   REDG.E.ADD.U32 [R34.64], R38 ;
/*00c0*/                   STG.E.128 [R40.64], R20 ;
/*00d0*/              @P0  EXIT ;
"""


def _assert_static_disclosures_complete(tc: unittest.TestCase, catalog: dict) -> None:
    disc = catalog.get("extraction_disclosures")
    tc.assertIsInstance(disc, dict)
    tc.assertEqual(disc.get("schema"), DISCLOSURE_SCHEMA)
    entries = disc.get("entries") or []
    tc.assertEqual(disc.get("count"), len(entries))
    codes = {str(e.get("code") or "") for e in entries}
    for req_code in STATIC_BOUNDARY_CODES:
        tc.assertIn(req_code, codes, f"Missing static boundary disclosure code: {req_code}")
    for e in entries:
        tc.assertEqual(e.get("schema"), DISCLOSURE_SCHEMA)
        tc.assertIn(e.get("stage"), ("L1", "L2", "L3", "L4"))
        tc.assertTrue(e.get("detail"))


def _make_vllm_rootfs(root: str) -> None:
    cfg_dir = os.path.join(root, "vllm")
    a2a_dir = os.path.join(root, "vllm", "distributed", "device_communicators")
    moe_dir = os.path.join(root, "vllm", "model_executor", "layers", "fused_moe", "configs")
    os.makedirs(a2a_dir, exist_ok=True)
    os.makedirs(moe_dir, exist_ok=True)
    with open(os.path.join(cfg_dir, "config.py"), "w", encoding="utf-8") as f:
        f.write(_SAMPLE_VLLM_CONFIG_PY)
    with open(os.path.join(a2a_dir, "all2all.py"), "w", encoding="utf-8") as f:
        f.write(_SAMPLE_VLLM_ALL2ALL_PY)
    moe_fn = "E=256,N=256,device_name=AMD_Instinct_MI300X.json"
    with open(os.path.join(moe_dir, moe_fn), "w", encoding="utf-8") as f:
        json.dump(_SAMPLE_VLLM_TRITON_MOE_JSON, f, indent=2)


def _make_cuda_rootfs(root: str) -> None:
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "cuobjdump_res_usage.txt"), "w", encoding="utf-8") as f:
        f.write(_SAMPLE_CUOBJDUMP_RES_USAGE)
    with open(os.path.join(root, "flash_wgmma_kernel.sass"), "w", encoding="utf-8") as f:
        f.write(_SAMPLE_NVDISASM_SASS)


class TestVllmAndCudaCatalogV2(unittest.TestCase):
    def test_no_eval_exec_or_host_path_leaks_in_adapters(self) -> None:
        adapters_path = os.path.join(REPO_ROOT, "tools", "ingest_adapters.py")
        with open(adapters_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("/home/" + "work01", src)
        self.assertNotIn("Anti" + "gravity", src)

        tree = ast.parse(src)
        forbidden = {"eval", "exec", "compile"}
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden:
                hits.append((node.func.id, node.lineno))
        self.assertEqual(hits, [], f"Forbidden dynamic call(s) found in ingest_adapters.py: {hits}")

    def test_sglang_and_amdgcn_adapter_conventions(self) -> None:
        sgl = SGLangAdapter()
        res = sgl.extract({"sglang/srt/server_args.py": "class ServerArgs: pass"})
        self.assertTrue(res["delegated"])
        self.assertIn("server_args", res["delegated_hooks"])
        self.assertTrue(sgl.detect({"sglang/srt/server_args.py": ""}))

        amd = AmdgcnBackendAdapter()
        s942 = amd.arch_spec("gfx942")
        s950 = amd.arch_spec("gfx950")
        self.assertEqual(s942["wavefront_size"], 64)
        self.assertEqual(s942["lds_bytes_per_cu"], 65536)
        self.assertEqual(s950["lds_bytes_per_cu"], 163840)
        self.assertEqual(tuple(s942["binary_exts"]), (".co", ".hsaco"))
        self.assertGreater(
            amd.theoretical_waves_per_cu(lds_bytes=32768, max_flat_workgroup_size=256, arch="gfx950"),
            amd.theoretical_waves_per_cu(lds_bytes=32768, max_flat_workgroup_size=256, arch="gfx942"),
        )

    def test_vllm_rootfs_catalog_v2_and_offline_kernel_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vllm_dir = os.path.join(tmp, "vllm_rootfs")
            bundle_dir = os.path.join(tmp, "vllm_bundle")
            _make_vllm_rootfs(vllm_dir)

            self.assertTrue(VllmAdapter().detect(vllm_dir))
            cat, store = build_catalog_v2_from_rootfs(
                vllm_dir,
                framework="auto",
                backend="auto",
                arch="gfx942",
                catalog_id="vllm_mi300x_v2",
            )
            self.assertEqual(cat["schema"], "hsim.image_catalog.v2")
            self.assertEqual(cat["framework"], "vllm")
            self.assertEqual(cat["gpu_backend"], "amdgcn")
            self.assertEqual(cat["gfx_arch"], "gfx942")
            self.assertEqual(store["schema"], "hsim.kernel_store.v1")

            # Verify graph_capture_and_jit
            gcj = cat["graph_capture_and_jit"]
            self.assertEqual(gcj["capture_buckets"], [1, 2, 4, 8, 16, 32, 64])
            self.assertEqual(gcj["capture_mode"], "full_decode_only")
            self.assertTrue(gcj["fusion_passes"].get("enable_fusion"))

            # Verify all2all communicator extraction
            a2a = cat["comm_micro_mechanisms"]["all2all"]
            self.assertTrue(a2a["present"])
            self.assertEqual(a2a["default_backend"], "deepep_low_latency")
            self.assertEqual(a2a["block_num"], 32)
            self.assertEqual(a2a["warp_num_per_block"], 8)
            self.assertTrue(a2a["enable_sdma"])
            self.assertEqual(a2a["two_stage_threshold_bytes"], 524288)
            self.assertTrue(cat["comm_micro_mechanisms"]["sdma"]["enabled_default"])

            # Verify Triton MoE tuning configs normalized into kernel_geometry_v2
            g_entries = cat["kernel_geometry_v2"]["entries"]
            self.assertEqual(len(g_entries), 3)
            tok16 = next(g for g in g_entries if g["token_bucket"] == 16)
            self.assertEqual(tok16["BLOCK_SIZE_M"], 32)
            self.assertEqual(tok16["BLOCK_SIZE_N"], 128)
            self.assertEqual(tok16["BLOCK_SIZE_K"], 128)
            self.assertEqual(tok16["num_warps"], 8)
            self.assertEqual(tok16["num_stages"], 3)
            self.assertEqual(tok16["group_size_m"], 8)
            self.assertEqual(tok16["experts"], 256)
            self.assertEqual(tok16["inter_dim"], 256)

            _assert_static_disclosures_complete(self, cat)

            # Pure offline KernelStore.load(..., include_builtin=False) contract
            write_catalog_v2_bundle(bundle_dir, cat, store)
            ks = KernelStore.load(bundle_dir, include_builtin=False)
            self.assertTrue(ks.is_v2_catalog)
            self.assertEqual(ks.lookup_capture_buckets(), [1, 2, 4, 8, 16, 32, 64])
            domains = {r["domain"] for r in ks.lookup_memory_regions()}
            self.assertTrue({"local", "xgmi", "rdma", "host"}.issubset(domains))
            self.assertEqual(ks.lookup_comm_micro_mechanisms()["all2all"]["default_backend"], "deepep_low_latency")

            # Verify host_launch_specs load without IO ground truth fallback
            hls = load_host_launch_specs(bundle_dir, include_io_ground_truth=False)
            self.assertTrue(hls["compute"]["aiter_fmoe"]["present"])
            self.assertEqual(len(hls["compute"]["aiter_fmoe"]["rules"]), 3)
            self.assertEqual(hls["io"]["mori_ep"]["block_num_default"], 32)

            # Verify dict-of-files extraction works identically
            mem_res = VllmAdapter().extract({
                "vllm/config.py": _SAMPLE_VLLM_CONFIG_PY,
                "vllm/distributed/device_communicators/all2all.py": _SAMPLE_VLLM_ALL2ALL_PY,
                "vllm/model_executor/layers/fused_moe/configs/E=256,N=256,device_name=AMD_Instinct_MI300X.json": json.dumps(_SAMPLE_VLLM_TRITON_MOE_JSON),
            })
            self.assertEqual(mem_res["graph_capture_and_jit"]["capture_buckets"], [1, 2, 4, 8, 16, 32, 64])
            self.assertEqual(len(mem_res["kernel_geometry_v2"]["entries"]), 3)

    def test_cuda_sm90_and_sm100_res_usage_sass_htr_and_sim_smoke(self) -> None:
        cuda = CudaBackendAdapter()
        self.assertEqual(cuda.arch_spec("sm_100")["family"], "Blackwell")
        sm100_entries = cuda.parse_cuobjdump_res_usage(_SAMPLE_CUOBJDUMP_RES_USAGE, arch="sm_100")
        self.assertEqual(len(sm100_entries), 2)

        with tempfile.TemporaryDirectory() as tmp:
            cuda_dir = os.path.join(tmp, "cuda_rootfs")
            bundle_dir = os.path.join(tmp, "cuda_bundle")
            _make_cuda_rootfs(cuda_dir)

            self.assertTrue(cuda.detect(cuda_dir))
            cat, store = build_catalog_v2_from_rootfs(
                cuda_dir,
                framework="auto",
                backend="auto",
                arch="sm_90",
                catalog_id="cuda_sm90_v2",
            )
            self.assertEqual(cat["schema"], "hsim.image_catalog.v2")
            self.assertEqual(cat["gpu_backend"], "cuda")
            self.assertEqual(cat["gfx_arch"], "sm_90")

            # Verify cuobjdump -res-usage parsing
            g_entries = cat["kernel_geometry_v2"]["entries"]
            self.assertEqual(len(g_entries), 2)
            wgmma = next(g for g in g_entries if "flash_wgmma_kernel" in g["symbol"])
            self.assertEqual(wgmma["reg_count"], 64)
            self.assertEqual(wgmma["stack_bytes"], 16)
            self.assertEqual(wgmma["shared_bytes"], 49152)
            self.assertEqual(wgmma["local_bytes"], 0)
            self.assertEqual(wgmma["constant_bytes"], 512)
            self.assertEqual(wgmma["surface_count"], 1)
            self.assertEqual(wgmma["texture_count"], 2)
            self.assertEqual(wgmma["wavefront_size"], 32)
            # 49152B SMEM -> floor(233472 / 49152) = 4 blocks * 4 warps/block = 16 warps/SM
            self.assertEqual(wgmma["theoretical_warps_per_sm"], 16)

            tiny = next(g for g in g_entries if "tiny_elem_kernel" in g["symbol"])
            self.assertEqual(tiny["theoretical_warps_per_sm"], 64)

            # Verify SASS -> unified HTR translation
            htr_traces = extract_cuda_htr_traces(cuda_dir, arch="sm_90")
            self.assertIn("flash_wgmma_kernel_sm_90.htr", htr_traces)
            htr_text = htr_traces["flash_wgmma_kernel_sm_90.htr"]
            for op in ("LD ", "ST ", "ATOMIC ", "BARRIER", "MFMA ", "LDS ", "ASYNC ", "SDMA ", "WAITCNT ", "EXIT"):
                self.assertIn(op, htr_text, f"Expected HTR op '{op}' missing from:\n{htr_text}")

            # Verify disclosures completeness (6 standard + CUDA translation disclosure)
            _assert_static_disclosures_complete(self, cat)
            disc_codes = {e["code"] for e in cat["extraction_disclosures"]["entries"]}
            self.assertIn("l2.cuda_sass_htr_translation", disc_codes)

            # Pure offline KernelStore.load(..., include_builtin=False) contract
            write_catalog_v2_bundle(bundle_dir, cat, store, htr_traces=htr_traces)
            ks = KernelStore.load(bundle_dir, include_builtin=False)
            self.assertTrue(ks.is_v2_catalog)
            self.assertEqual(len(ks.entries), 2)
            htr_entry = next(e for e in ks.entries if e.filename.endswith(".htr"))
            self.assertTrue(htr_entry.has_binary)
            self.assertEqual(htr_entry.arch, "sm_90")

            # Smoke run translated HTR trace through heterosim_cpu
            self.assertTrue(os.path.isfile(SIM_BIN), f"heterosim_cpu not found at {SIM_BIN}")
            proc = subprocess.run(
                [SIM_BIN, "--arch", "mi300x", "--trace", htr_entry.abs_path],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"heterosim_cpu failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            m = re.search(r"cycles[=:\s]+(\d+)", proc.stdout) or re.search(r"Total cycles\s*:\s*(\d+)", proc.stdout)
            self.assertIsNotNone(m, f"Could not parse cycles from heterosim_cpu output:\n{proc.stdout}")
            self.assertGreater(int(m.group(1)), 0)

    def test_cli_hsim_image_ingest_rootfs_flags(self) -> None:
        ingest_py = os.path.join(REPO_ROOT, "tools", "hsim_image_ingest.py")
        unpack_py = os.path.join(REPO_ROOT, "tools", "safe_catalog_unpack.py")
        with tempfile.TemporaryDirectory() as tmp:
            vllm_dir = os.path.join(tmp, "vllm_rootfs")
            cuda_dir = os.path.join(tmp, "cuda_rootfs")
            _make_vllm_rootfs(vllm_dir)
            _make_cuda_rootfs(cuda_dir)

            vllm_out = os.path.join(tmp, "vllm_out.json")
            p_vllm = subprocess.run(
                [
                    sys.executable, ingest_py, "image-ingest",
                    "--rootfs", vllm_dir,
                    "--framework", "vllm",
                    "--gpu-backend", "auto",
                    "--arch", "gfx942",
                    "--out", vllm_out,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_vllm.returncode, 0, f"CLI vllm failed:\n{p_vllm.stdout}\n{p_vllm.stderr}")
            with open(vllm_out, "r", encoding="utf-8") as f:
                bundle = json.load(f)
            self.assertEqual(bundle["image_catalog"]["framework"], "vllm")
            self.assertEqual(bundle["image_catalog"]["graph_capture_and_jit"]["capture_buckets"], [1, 2, 4, 8, 16, 32, 64])

            cuda_tar = os.path.join(tmp, "cuda_sm90.tar.gz")
            p_cuda = subprocess.run(
                [
                    sys.executable, ingest_py, "image-ingest",
                    "--rootfs", cuda_dir,
                    "--framework", "auto",
                    "--gpu-backend", "cuda",
                    "--arch", "sm_90",
                    "--out", cuda_tar,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_cuda.returncode, 0, f"CLI cuda failed:\n{p_cuda.stdout}\n{p_cuda.stderr}")
            cat_root = os.path.join(tmp, "unpacked")
            p_unp = subprocess.run(
                [
                    sys.executable, unpack_py,
                    "--input", cuda_tar,
                    "--orig-name", "cuda_sm90.tar.gz",
                    "--catalogs-root", cat_root,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_unp.returncode, 0, f"safe_catalog_unpack failed:\n{p_unp.stdout}\n{p_unp.stderr}")
            unp_info = json.loads(p_unp.stdout.strip())
            cat_dir = os.path.join(cat_root, unp_info["catalog_id"])
            ks = KernelStore.load(cat_dir, include_builtin=False)
            self.assertTrue(ks.is_v2_catalog)
            self.assertEqual(ks.catalog_meta["gfx_arch"], "sm_90")
            self.assertEqual(ks.catalog_meta.get("gpu_backend"), "cuda")
            self.assertIsInstance(ks.catalog_meta.get("gpu_backend_spec"), dict)
            self.assertEqual(len(ks.catalog_meta["kernel_geometry_v2"]["entries"]), 2)
            _assert_static_disclosures_complete(self, ks.catalog_meta)
            # Confirm co/*.htr and gpu_backend survive safe_catalog_unpack
            self.assertTrue(any(e.has_binary and e.filename.endswith(".htr") for e in ks.entries))
            self.assertTrue(os.path.isfile(os.path.join(cat_dir, "co", "flash_wgmma_kernel_sm_90.htr")))

            # Also confirm .htrb traces under co/ and gpu_backend survive safe_catalog_unpack
            import io
            import tarfile
            with tarfile.open(cuda_tar, "r:gz") as tf:
                names = tf.getnames()
                self.assertIn("co/flash_wgmma_kernel_sm_90.htr", names)
                raw_cat = json.loads(tf.extractfile("image_catalog.json").read().decode("utf-8"))
                raw_ks = json.loads(tf.extractfile("kernel_store.json").read().decode("utf-8"))
                self.assertEqual(raw_cat["gpu_backend"], "cuda")
                htr_meta = next(e for e in raw_ks["entries"] if e["filename"].endswith(".htr"))
                self.assertTrue(htr_meta["has_binary"])

            htrb_tar = os.path.join(tmp, "cuda_htrb.tar.gz")
            htrb_cat = dict(raw_cat, catalog_id="cuda_htrb_v2")
            htrb_bytes = b"HTRB\x01\x00\x00\x00"
            htrb_ks = {
                "schema": raw_ks["schema"],
                "catalog_id": "cuda_htrb_v2",
                "entries": [{
                    "filename": "synth_kernel_sm_90.htrb",
                    "rel_path": "co/synth_kernel_sm_90.htrb",
                    "arch": "sm_90",
                    "has_binary": True,
                    "source": "cuda_sass_htr",
                }],
            }
            with tarfile.open(htrb_tar, "w:gz") as tf:
                for name, payload in (
                    ("image_catalog.json", json.dumps(htrb_cat).encode("utf-8")),
                    ("kernel_store.json", json.dumps(htrb_ks).encode("utf-8")),
                    ("co/synth_kernel_sm_90.htrb", htrb_bytes),
                ):
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(payload)
                    tf.addfile(ti, io.BytesIO(payload))
            p_htrb = subprocess.run(
                [
                    sys.executable, unpack_py,
                    "--input", htrb_tar,
                    "--orig-name", "cuda_htrb.tar.gz",
                    "--catalogs-root", cat_root,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_htrb.returncode, 0, f"safe_catalog_unpack .htrb failed:\n{p_htrb.stdout}\n{p_htrb.stderr}")
            htrb_dir = os.path.join(cat_root, "cuda_htrb_v2")
            ks_htrb = KernelStore.load(htrb_dir, include_builtin=False)
            self.assertEqual(ks_htrb.catalog_meta.get("gpu_backend"), "cuda")
            self.assertTrue(os.path.isfile(os.path.join(htrb_dir, "co", "synth_kernel_sm_90.htrb")))
            self.assertTrue(any(e.has_binary and e.filename == "synth_kernel_sm_90.htrb" for e in ks_htrb.entries))


if __name__ == "__main__":
    unittest.main()
