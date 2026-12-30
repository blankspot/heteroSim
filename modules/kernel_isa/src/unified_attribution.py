"""Unified Call-Stack Memory & Kernel Attribution Engine (`hsim.unified_mem_attribution.v1`).

Replaces disconnected Python-only / HIP-only / static-.co approaches with ONE
unified single-pass extraction following the true call stack inside the target
ROCm container (CPU-only, zero GPU):

    Python framework scopes (SGLang Weights / FP8 MLA KV Pool / Activations / AITER / MoRI / FlyDSL)
        ↓  (same process & unified virtual address space)
    C++ libraries (`libmori_shmem`, `libmori_ops`, `module_custom_all_reduce`,
                   `module_quick_all_reduce`, `librccl`)
        ↓  (intercepted by `libfake_hip.so` + virtual 8xMI300X KFD sysfs)
    HIP Runtime (real allocation APIs, exact PTE mtype flags, IPC peer alias tables,
                 device module globals `globalGpuStates`, exact `kernarg` snapshots)
        ↓  (injected directly as T1 authority seeds into CDNA3 dataflow taint)
    `.co` Binary Analysis (`ptr_taint.py` with `v_writelane`/`v_readlane`, `scratch_*`,
                           `s_getpc_b64`, and LDS/MUBUF SRD propagation)
        ↓
    Unified Catalog Contract (`<catalog>/dryrun/unified_mem_attribution.json`)
      • 192 GiB unified HBM memory map
      • Per-kernel Per-PC attribution + confidence breakdown
      • Inferred communication mechanics (push/pull, sync barriers, cache-bypass physics)
      • Explicit honest disclosure of remaining T4 PCs & workload-dynamic boundaries
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .ptr_taint import analyze_co_mem_attribution, summarize_attribution_for_report


PROBE_SRC_DIR = Path(__file__).resolve().parent / "unified_mem_probe"
DEFAULT_IMAGE = "lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915"


# Container execution script:
#   1. Generates synthetic 8x MI300X KFD sysfs topology for RCCL `alt_rsmi.cc`
#   2. Extracts exact `amdhsa.kernels` arg schemas from embedded fatbins
#   3. Compiles `libfake_hip.so` and `probe_unified_cpp`
#   4. Executes unified C++ (MoRI + FlyDSL Shmem + RCCL) & Python->C++ (SGLang Memory +
#      AITER CustomAllreduce + AITER QuickAllReduce) probes under `LD_PRELOAD=libfake_hip.so`
CONTAINER_EXTRACTION_SCRIPT = r"""
set -euo pipefail

PROBE_DIR=/probe_src
OUT_DIR=/tmp/unified_probe_out
KFD_ROOT=/tmp/fake_kfd_sysfs
mkdir -p "$OUT_DIR" /tmp/fake_bin /tmp/fake_hsaco_dir "$KFD_ROOT/nodes"
touch /tmp/fake_hsaco_dir/ep_intranode.hsaco

# 0. Fake rocminfo for any helper checking GPU arch
cat > /tmp/fake_bin/rocminfo <<'EOF'
#!/bin/sh
echo "ROCk module is loaded"
echo "Agent 2"
echo "  Name:                    gfx942"
echo "  Marketing Name:          AMD Instinct MI300X"
EOF
chmod +x /tmp/fake_bin/rocminfo
export PATH="/tmp/fake_bin:$PATH"
export PYTORCH_ROCM_ARCH="gfx942"

# 1. Build virtual 8x MI300X KFD sysfs topology (2 CPU NUMA + 8 gfx942 GPUs + xGMI mesh)
python3 - <<'PYEOF'
import os
from pathlib import Path

root = Path("/tmp/fake_kfd_sysfs")
ws = int(os.environ.get("HSIM_WORLD_SIZE", "8"))

# Nodes 0..1: CPU NUMA nodes
for cpu_id in range(2):
    nd = root / "nodes" / str(cpu_id)
    (nd / "io_links").mkdir(parents=True, exist_ok=True)
    (nd / "mem_banks").mkdir(parents=True, exist_ok=True)
    (nd / "gpu_id").write_text("0\n")
    (nd / "properties").write_text(
        f"cpu_cores_count 64\n"
        f"simd_count 0\n"
        f"mem_banks_count 1\n"
        f"caches_count 0\n"
        f"io_links_count {ws // 2 + 1}\n"
        f"p2p_links_count 0\n"
        f"cpu_core_id_base {cpu_id * 64}\n"
        f"simd_id_base 0\n"
        f"max_waves_per_simd 0\n"
        f"lds_size_in_kb 0\n"
        f"gds_size_in_kb 0\n"
        f"num_gws 0\n"
        f"wave_front_size 0\n"
        f"array_count 0\n"
        f"simd_arrays_per_engine 0\n"
        f"cu_per_simd_array 0\n"
        f"simd_per_cu 0\n"
        f"max_slots_scratch_cu 0\n"
        f"gfx_target_version 0\n"
        f"vendor_id 0\n"
        f"device_id 0\n"
        f"location_id 0\n"
        f"domain 0\n"
        f"drm_render_minor 0\n"
        f"hive_id 0\n"
        f"num_sdma_engines 0\n"
        f"num_sdma_xgmi_engines 0\n"
        f"num_sdma_queues_per_engine 0\n"
        f"num_cp_queues 0\n"
        f"max_engine_clk_ccompute 2500\n"
    )
    (nd / "mem_banks" / "0").mkdir(parents=True, exist_ok=True)
    (nd / "mem_banks" / "0" / "properties").write_text(
        "heap_type 0\nsize_in_bytes 549755813888\nflags 0\nwidth 64\nmem_clk_max 4800\n"
    )
    link_idx = 0
    # Link to other CPU NUMA
    other_cpu = 1 - cpu_id
    (nd / "io_links" / str(link_idx)).mkdir(parents=True, exist_ok=True)
    (nd / "io_links" / str(link_idx) / "properties").write_text(
        f"type 11\nversion_major 0\nversion_minor 0\nnode_from {cpu_id}\nnode_to {other_cpu}\n"
        f"weight 20\nmin_latency 0\nmax_latency 0\nmin_bandwidth 64000\nmax_bandwidth 64000\nrecommended_transfer_size 0\nflags 0\n"
    )
    link_idx += 1
    for g in range(ws):
        if (0 if g < ws // 2 else 1) == cpu_id:
            (nd / "io_links" / str(link_idx)).mkdir(parents=True, exist_ok=True)
            (nd / "io_links" / str(link_idx) / "properties").write_text(
                f"type 2\nversion_major 0\nversion_minor 0\nnode_from {cpu_id}\nnode_to {2 + g}\n"
                f"weight 20\nmin_latency 0\nmax_latency 0\nmin_bandwidth 64000\nmax_bandwidth 64000\nrecommended_transfer_size 0\nflags 0\n"
            )
            link_idx += 1

# Nodes 2..(2+ws-1): 8x MI300X gfx942 GPUs
for g in range(ws):
    node_id = 2 + g
    numa_cpu = 0 if g < (ws // 2) else 1
    pci_bus = (g + 1) * 0x10
    loc_id = pci_bus << 8  # matches hipDeviceGetPCIBusId 0000:%02x:00.0
    nd = root / "nodes" / str(node_id)
    (nd / "io_links").mkdir(parents=True, exist_ok=True)
    (nd / "mem_banks").mkdir(parents=True, exist_ok=True)
    (nd / "gpu_id").write_text(f"{10000 + g}\n")
    (nd / "properties").write_text(
        f"cpu_cores_count 0\n"
        f"simd_count 1216\n"
        f"mem_banks_count 1\n"
        f"caches_count 0\n"
        f"io_links_count {ws}\n"
        f"p2p_links_count {ws - 1}\n"
        f"cpu_core_id_base 0\n"
        f"simd_id_base {2147487744 + g * 2048}\n"
        f"max_waves_per_simd 8\n"
        f"lds_size_in_kb 64\n"
        f"gds_size_in_kb 0\n"
        f"num_gws 64\n"
        f"wave_front_size 64\n"
        f"array_count 8\n"
        f"simd_arrays_per_engine 1\n"
        f"cu_per_simd_array 38\n"
        f"simd_per_cu 4\n"
        f"max_slots_scratch_cu 32\n"
        f"gfx_target_version 90402\n"
        f"vendor_id 4098\n"
        f"device_id 29857\n"
        f"location_id {loc_id}\n"
        f"domain 0\n"
        f"drm_render_minor {128 + g}\n"
        f"hive_id 123456789\n"
        f"num_sdma_engines 2\n"
        f"num_sdma_xgmi_engines 14\n"
        f"num_sdma_queues_per_engine 8\n"
        f"num_cp_queues 24\n"
        f"max_engine_clk_fcompute 2100\n"
        f"local_mem_size 206158430208\n"
        f"fw_version 100\n"
        f"capability 238236480\n"
    )
    (nd / "mem_banks" / "0").mkdir(parents=True, exist_ok=True)
    (nd / "mem_banks" / "0" / "properties").write_text(
        "heap_type 1\nsize_in_bytes 206158430208\nflags 0\nwidth 8192\nmem_clk_max 1300\n"
    )
    # Link 0: PCIe to host NUMA CPU
    (nd / "io_links" / "0").mkdir(parents=True, exist_ok=True)
    (nd / "io_links" / "0" / "properties").write_text(
        f"type 2\nversion_major 0\nversion_minor 0\nnode_from {node_id}\nnode_to {numa_cpu}\n"
        f"weight 20\nmin_latency 0\nmax_latency 0\nmin_bandwidth 64000\nmax_bandwidth 64000\nrecommended_transfer_size 0\nflags 0\n"
    )
    # Links 1..(ws-1): xGMI3 direct mesh to all peer GPUs (type 11 = XGMI)
    li = 1
    for p in range(ws):
        if p == g:
            continue
        (nd / "io_links" / str(li)).mkdir(parents=True, exist_ok=True)
        (nd / "io_links" / str(li) / "properties").write_text(
            f"type 11\nversion_major 0\nversion_minor 0\nnode_from {node_id}\nnode_to {2 + p}\n"
            f"weight 15\nmin_latency 0\nmax_latency 0\nmin_bandwidth 64000\nmax_bandwidth 64000\nrecommended_transfer_size 0\nflags 1\n"
        )
        li += 1
print(f"[kfd_sysfs] Generated virtual {ws}x MI300X KFD topology at {root}")
PYEOF

# 2. Extract exact AMDGPU kernel arg schemas from embedded fatbins
python3 - <<'PYEOF'
import os, re, subprocess, tempfile, yaml
from pathlib import Path

targets = [
    "/sgl-workspace/aiter/aiter/jit/module_custom_all_reduce.so",
    "/sgl-workspace/aiter/aiter/jit/module_quick_all_reduce.so",
    "/sgl-workspace/aiter/aiter/jit/module_deepgemm_opus.so",
    "/sgl-workspace/aiter/aiter/jit/module_moe_asm.so",
    "/sgl-workspace/aiter/aiter/jit/module_moe_sorting.so",
    "/sgl-workspace/aiter/aiter/jit/module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage1.so",
    "/sgl-workspace/aiter/aiter/jit/module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage2.so",
    "/sgl-workspace/aiter/aiter/jit/module_mla_metadata.so",
    "/sgl-workspace/aiter/aiter/jit/module_mla_reduce.so",
    "/sgl-workspace/aiter/aiter/jit/module_fmha_v3_fwd.so",
    "/sgl-workspace/aiter/aiter/jit/module_activation.so",
    "/sgl-workspace/aiter/aiter/jit/module_cache.so",
    "/sgl-workspace/aiter/aiter/jit/module_quant.so",
    "/sgl-workspace/aiter/aiter/jit/module_norm.so",
    "/sgl-workspace/aiter/aiter/jit/module_pos_encoding.so",
    "/sgl-workspace/aiter/aiter/jit/module_sample.so",
    "/opt/rocm/lib/librccl.so",
]
bundler = "/opt/rocm/llvm/bin/clang-offload-bundler"
readobj = "/opt/rocm/llvm/bin/llvm-readobj"
lines = []

def parse_yaml_kernels(text: str):
    out = []
    for m in re.finditer(r"AMDGPU Metadata:\s*(---\n.*?\n\.\.\.)", text, re.S):
        try:
            doc = yaml.safe_load(m.group(1))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        for k in doc.get("amdhsa.kernels", []) or []:
            nm = k.get(".name") or str(k.get(".symbol", "")).removesuffix(".kd")
            ksz = int(k.get(".kernarg_segment_size", 0) or 0)
            args = [
                {
                    "offset": int(a.get(".offset", 0) or 0),
                    "size": int(a.get(".size", 0) or 0),
                    "value_kind": str(a.get(".value_kind", "by_value")),
                }
                for a in (k.get(".args", []) or [])
            ]
            if nm:
                out.append({"name": nm, "kernarg_size": ksz, "args": args})
    return out

with tempfile.TemporaryDirectory() as td:
    for so in targets:
        if not os.path.exists(so):
            continue
        try:
            fb = os.path.join(td, Path(so).name + ".fatbin")
            subprocess.run(["objcopy", "--dump-section", f".hip_fatbin={fb}", so, "/dev/null"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raw_fb = Path(fb).read_bytes()
            magic = b"__CLANG_OFFLOAD_BUNDLE__"
            offs = []
            pos = 0
            while True:
                p = raw_fb.find(magic, pos)
                if p < 0:
                    break
                offs.append(p)
                pos = p + len(magic)
            if not offs:
                offs = [0]
            offs.append(len(raw_fb))
            for bi in range(len(offs) - 1):
                chunk_p = os.path.join(td, f"{Path(so).name}_b{bi}.bin")
                Path(chunk_p).write_bytes(raw_fb[offs[bi]:offs[bi+1]])
                ls = subprocess.run([bundler, "--list", "-type=o", f"-input={chunk_p}"],
                                    capture_output=True, text=True)
                gfx_targets = [t.strip() for t in ls.stdout.splitlines() if "gfx942" in t]
                for gt in gfx_targets:
                    co_p = os.path.join(td, f"{Path(so).name}_b{bi}.co")
                    ub = subprocess.run(
                        [bundler, "--unbundle", "-type=o", f"-targets={gt}", f"-input={chunk_p}", f"-output={co_p}"],
                        capture_output=True, text=True
                    )
                    if ub.returncode == 0 and os.path.exists(co_p) and os.path.getsize(co_p) > 64:
                        ro = subprocess.run([readobj, "--notes", co_p], capture_output=True, text=True)
                        if "amdhsa.kernels" in ro.stdout:
                            for k in parse_yaml_kernels(ro.stdout):
                                explicit = [a for a in k["args"] if not a["value_kind"].startswith("hidden_")]
                                spec = ",".join(f"{a['offset']}:{a['size']}:{a['value_kind']}" for a in explicit)
                                if k["name"]:
                                    lines.append(f"{k['name']}\t{k['kernarg_size']}\t{spec}")
        except Exception as e:
            print(f"[schema] warning on {so}: {e}")

# Also extract AMDGPU arg schemas from catalog comm/compute/JIT .co files
cat_co_dir = Path("/catalog_co")
if cat_co_dir.is_dir():
    for co_p in sorted(cat_co_dir.glob("*.co")):
        try:
            ro = subprocess.run([readobj, "--notes", str(co_p)], capture_output=True, text=True)
            if "amdhsa.kernels" in ro.stdout:
                for k in parse_yaml_kernels(ro.stdout):
                    explicit = [a for a in k["args"] if not a["value_kind"].startswith("hidden_")]
                    spec = ",".join(f"{a['offset']}:{a['size']}:{a['value_kind']}" for a in explicit)
                    if k["name"]:
                        lines.append(f"{k['name']}\t{k['kernarg_size']}\t{spec}")
        except Exception:
            pass

seen = {}
for ln in lines:
    nm = ln.split("\t", 1)[0]
    if nm not in seen:
        seen[nm] = ln
Path("/tmp/unified_probe_out/kernel_arg_schema.txt").write_text("\n".join(seen.values()) + "\n")
print(f"[schema] Extracted {len(seen)} exact AMDGPU kernel arg schemas")
PYEOF

# 3. Compile libfake_kfd.so, libfake_hip.so & probe_unified_cpp inside container
gcc -shared -fPIC -O2 -Wall -o "$OUT_DIR/libfake_kfd.so" "$PROBE_DIR/libfake_kfd.c" -ldl

gcc -shared -fPIC -O2 -Wall -Wno-unused-function \
    -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include \
    -Wl,--version-script="$PROBE_DIR/fake_hip.map" \
    -o "$OUT_DIR/libfake_hip.so" "$PROBE_DIR/libfake_hip.c" -ldl -lpthread

g++ -O2 -std=c++20 \
    -D__HIP_PLATFORM_AMD__ \
    -I/opt/rocm/include \
    -I/sgl-workspace/mori/include \
    -I/sgl-workspace/mori/3rdparty/spdlog/include \
    -L/sgl-workspace/mori/python/mori \
    -L/opt/rocm/lib \
    -Wl,-rpath,/sgl-workspace/mori/python/mori:/opt/rocm/lib \
    -o "$OUT_DIR/probe_unified_cpp" "$PROBE_DIR/probe_unified_cpp.cpp" \
    -lmori_ops -lmori_shmem -lmori_application -lamdhip64 -ldl -lpthread

g++ -shared -fPIC -O2 -std=c++20 \
    -D__HIP_PLATFORM_AMD__ \
    -I/opt/rocm/include \
    -I/sgl-workspace/mori/include \
    -I/sgl-workspace/mori/3rdparty/spdlog/include \
    -L/sgl-workspace/mori/python/mori \
    -L/opt/rocm/lib \
    -Wl,-rpath,/sgl-workspace/mori/python/mori:/opt/rocm/lib \
    -o "$OUT_DIR/libfake_mori_boot.so" "$PROBE_DIR/fake_mori_boot.cpp" \
    -lmori_shmem -lmori_application -lamdhip64
echo "[build] Compiled libfake_kfd.so + libfake_hip.so + libfake_mori_boot.so + probe_unified_cpp cleanly"

# 4. Run unified C++ (MoRI + FlyDSL Shmem + RCCL) & Python->C++ (SGLang + AITER CAR/QAR + FlyDSL JIT)
rm -f "$OUT_DIR/unified_cpp.jsonl" "$OUT_DIR/unified_py.jsonl"
export HSIM_KERNEL_ARG_SCHEMA="$OUT_DIR/kernel_arg_schema.txt"
export HSIM_FAKE_HIP_WORLD_SIZE="${HSIM_WORLD_SIZE:-8}"
export HSIM_FAKE_KFD_SYSFS="$KFD_ROOT"

MORI_DISABLE_TOPO=1 \
MORI_ROCM_SMI_PATH="$OUT_DIR/libfake_hip.so" \
HSIM_FAKE_HIP_LOG="$OUT_DIR/unified_cpp.jsonl" \
LD_PRELOAD="$OUT_DIR/libfake_kfd.so:$OUT_DIR/libfake_hip.so" \
timeout 30 "$OUT_DIR/probe_unified_cpp" \
    --world-size "${HSIM_WORLD_SIZE:-8}" \
    --max-tokens "${HSIM_MAX_TOKENS:-1024}" \
    --batch-tokens "${HSIM_BATCH_TOKENS:-256}" \
    --hsaco /tmp/fake_hsaco_dir \
    > "$OUT_DIR/unified_cpp_stdout.txt" 2>&1 || true

HSIM_PROBE_PY_MODE=comm \
FLYDSL_GPU_ARCH=gfx942 \
MORI_GPU_ARCHS=gfx942 \
MORI_DISABLE_TOPO=1 \
MORI_ROCM_SMI_PATH="$OUT_DIR/libfake_hip.so" \
HSIM_FAKE_MORI_BOOT_SO="$OUT_DIR/libfake_mori_boot.so" \
HSIM_FAKE_HIP_LOG="$OUT_DIR/unified_py.jsonl" \
HSIM_CAR_MAX_MB="${HSIM_CAR_MAX_MB:-64}" \
HSIM_QR_MAX_MB="${HSIM_QR_MAX_MB:-64}" \
HSIM_KV_DTYPE="${HSIM_KV_DTYPE:-fp8_e4m3fnuz}" \
LD_PRELOAD="$OUT_DIR/libfake_hip.so" \
timeout 90 /opt/venv/bin/python3 "$PROBE_DIR/probe_unified_py.py" \
    > "$OUT_DIR/unified_py_stdout.txt" 2>&1 || true

HSIM_PROBE_PY_MODE=compute \
FLYDSL_GPU_ARCH=gfx942 \
MORI_GPU_ARCHS=gfx942 \
MORI_DISABLE_TOPO=1 \
MORI_ROCM_SMI_PATH="$OUT_DIR/libfake_hip.so" \
HSIM_FAKE_HIP_LOG="$OUT_DIR/unified_py_compute.jsonl" \
LD_PRELOAD="$OUT_DIR/libfake_hip.so" \
timeout 60 /opt/venv/bin/python3 "$PROBE_DIR/probe_unified_py.py" \
    > "$OUT_DIR/unified_py_compute_stdout.txt" 2>&1 || true

cp -f "$OUT_DIR/unified_cpp.jsonl" "$OUT_DIR/unified_py.jsonl" "$OUT_DIR/unified_py_compute.jsonl" \
      "$OUT_DIR/unified_cpp_stdout.txt" "$OUT_DIR/unified_py_stdout.txt" "$OUT_DIR/unified_py_compute_stdout.txt" \
      "$OUT_DIR/kernel_arg_schema.txt" \
      /out/ 2>/dev/null || true
"""


def _parse_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def _consolidate_stream(
    events: List[Dict[str, Any]], source_tag: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_id: Dict[int, Dict[str, Any]] = {}
    launches: List[Dict[str, Any]] = []
    mod_globals: List[Dict[str, Any]] = []
    stream_events: List[Dict[str, Any]] = []
    for ev in events:
        et = ev.get("event", "")
        if et == "alloc":
            rec = dict(ev)
            rec["probe_source"] = source_tag
            rec["freed"] = False
            rec["events"] = ["alloc"]
            by_id[int(ev["id"])] = rec
        elif et in ("ipc_export", "vmm_map", "vmm_set_access", "vmm_export"):
            rid = int(ev["id"])
            if rid in by_id:
                by_id[rid]["domain"] = ev["domain"]
                by_id[rid]["mtype"] = ev["mtype"]
                by_id[rid]["ipc_shared"] = ev["ipc_shared"]
                by_id[rid]["is_vmm"] = ev.get("is_vmm", by_id[rid].get("is_vmm", False))
                by_id[rid]["size_bytes"] = ev.get("size_bytes", by_id[rid]["size_bytes"])
                by_id[rid]["events"].append(et)
        elif et == "free":
            rid = int(ev["id"])
            if rid in by_id:
                by_id[rid]["freed"] = True
                by_id[rid]["events"].append("free")
        elif et == "kernel_launch":
            rec = dict(ev)
            rec["probe_source"] = source_tag
            launches.append(rec)
        elif et == "module_global_write":
            rec = dict(ev)
            rec["probe_source"] = source_tag
            mod_globals.append(rec)
        elif et in ("stream_create", "event_record", "stream_wait_event"):
            rec = dict(ev)
            rec["probe_source"] = source_tag
            stream_events.append(rec)
    return [by_id[k] for k in sorted(by_id.keys())], launches, mod_globals, stream_events


def _build_seeds_from_launch(
    launch: Dict[str, Any],
    world_size: int = 8,
    ptr_annotations: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Convert raw `libfake_hip.so` `kernarg_hits` (+ Python tensor annotations) into T1 seeds for `ptr_taint.py`."""
    seeds: List[Dict[str, Any]] = []
    comp_low = str(launch.get("component") or "").lower()
    is_flydsl = "flydsl" in comp_low
    ann_map = ptr_annotations or {}

    for h in launch.get("kernarg_hits", []):
        off = int(h["kernarg_offset"])
        dom = str(h.get("domain") or "local").lower()
        mt = str(h.get("mtype") or "rw").lower()
        ptr_hex = str(h.get("ptr_hex") or "").lower()
        ann = ann_map.get(ptr_hex) or {}
        tagged_role = str(h.get("role") or "").lower().strip()
        arg_name = str(h.get("tensor_name") or ann.get("name") or "")
        ann_is_sync = bool(ann.get("is_sync", False))
        ann_sz = int(ann.get("size_bytes") or h.get("size_bytes") or 0)

        ind = h.get("indirect_hits") or []
        remote_ind = [x for x in ind if str(x.get("domain", "")).lower() in ("xgmi", "rdma")]

        is_peer_table = False
        self_slots = int(h.get("peer_table_self_slots", 0))
        peer_slots = int(h.get("peer_table_peer_slots", 0))

        if remote_ind:
            is_peer_table = True
            dom = str(remote_ind[0]["domain"]).lower()
            mtypes = [str(x["mtype"]).lower() for x in remote_ind]
            mt = "uc" if "uc" in mtypes else mtypes[0]
            role = "flag_sync" if (is_flydsl and ann_is_sync) else "symm_data"
            if self_slots + peer_slots > 0 and peer_slots > 0:
                rfrac = float(peer_slots) / float(self_slots + peer_slots)
            else:
                # Uniform 1/W self + (W-1)/W peer table
                rfrac = float(max(1, world_size - 1)) / float(max(2, world_size))
        elif dom in ("xgmi", "rdma"):
            # Direct IPC/uncached pointer:
            # In FlyDSL IntraNode EP, ALL cross-GPU traffic uses explicit `_p2p_*` int64[W] tables;
            # direct `peer_of_id == 0` pointers into the 4 GiB symmetric heap (`shmem_*`) address
            # THIS rank's local HBM slice with hardware PTE `mtype="uc"` (local MALL bypass, remote_frac=0).
            is_alias = int(h.get("peer_of_id", 0)) > 0
            if is_flydsl and not is_alias:
                dom = "local"
                role = "local_meta" if ann_is_sync else "local_act"
                rfrac = 0.0
            else:
                role = "flag_sync" if (mt == "uc" and "custom_all_reduce" in comp_low) else "symm_data"
                rfrac = 1.0 if is_alias else (float(max(1, world_size - 1)) / float(max(2, world_size)))
        elif tagged_role in ("local_act", "local_weight", "moe_weight", "kv_cache", "meta_scale", "local_meta", "host_io"):
            role = tagged_role
            rfrac = 0.0
        else:
            if is_flydsl and ann:
                role = "local_meta" if (ann_is_sync or ann_sz < 65536 or any(k in arg_name.lower() for k in ("idx", "wts", "map", "bar", "ctr", "flag", "count", "recv"))) else "local_act"
            else:
                role = "local_act" if int(h.get("size_bytes", 0)) >= 65536 else "local_meta"
            rfrac = 0.0

        seed: Dict[str, Any] = {
            "kernarg_offset": off,
            "slot_size": 8,
            "domain": dom,
            "mtype": mt,
            "role": role,
            "remote_frac": round(rfrac, 4),
            "is_peer_table": is_peer_table,
            "self_slots": self_slots,
            "peer_slots": peer_slots,
            "va_region_id": int(h.get("region_id", 0)),
            "alloc_api": str(h.get("alloc_api", "")),
            "hip_flags_hex": str(h.get("hip_flags_hex", "0x0")),
            "scope_path": str(h.get("scope_path", "")),
            "size_bytes": ann_sz,
        }
        if arg_name:
            seed["arg_name"] = arg_name
        seeds.append(seed)
    return seeds


def _build_module_global_seeds(mod_globals: List[Dict[str, Any]], world_size: int = 8) -> List[Dict[str, Any]]:
    seeds: List[Dict[str, Any]] = []
    for mg in mod_globals:
        sym = str(mg.get("symbol") or "").strip()
        if not sym:
            continue
        emb = mg.get("embedded_ptrs") or []
        rem = [p for p in emb if str(p.get("domain", "")).lower() in ("xgmi", "rdma")]
        if rem:
            mtypes = [str(p["mtype"]).lower() for p in rem]
            seeds.append(
                {
                    "symbol": sym,
                    "domain": str(rem[0]["domain"]).lower(),
                    "mtype": "uc" if "uc" in mtypes else mtypes[0],
                    "role": "symm_data",
                    "remote_frac": round(float(max(1, world_size - 1)) / float(max(2, world_size)), 4),
                    "embedded_ptr_count": len(emb),
                    "remote_ptr_count": len(rem),
                }
            )
        else:
            seeds.append(
                {
                    "symbol": sym,
                    "domain": "local",
                    "mtype": "rw",
                    "role": "local_meta",
                    "remote_frac": 0.0,
                    "embedded_ptr_count": len(emb),
                    "remote_ptr_count": 0,
                }
            )
    return seeds


def _infer_comm_protocol(
    co_name: str,
    symbol: str,
    pattern: str,
    attr_res: Dict[str, Any],
    matched_launch: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Infer high-level communication protocol mechanics from Per-PC attribution + launch state."""
    by_pc = attr_res.get("by_pc") or {}
    peer_ld = [a for a in by_pc.values() if a.is_peer_data and a.op in ("LD", "ASYNC")]
    peer_st = [a for a in by_pc.values() if a.is_peer_data and a.op == "ST"]
    peer_sync = [a for a in by_pc.values() if a.is_peer_sync]
    atomics = [a for a in by_pc.values() if a.op == "ATOMIC"]
    local_ops = [a for a in by_pc.values() if not a.is_peer]
    scratch_ops = [a for a in by_pc.values() if a.tier == "T2_scratch_stack"]

    if peer_st and peer_ld:
        if len(peer_st) >= 3 * len(peer_ld):
            direction = "push_dominant_write_then_local_read"
        elif len(peer_ld) >= 3 * len(peer_st):
            direction = "pull_dominant_remote_gather"
        else:
            direction = "bidirectional_push_pull"
    elif peer_st:
        direction = "push_write"
    elif peer_ld:
        direction = "pull_read"
    else:
        direction = "local_only_or_unresolved"

    data_mtypes: Dict[str, int] = {}
    sync_mtypes: Dict[str, int] = {}
    local_mtypes: Dict[str, int] = {}
    for a in by_pc.values():
        if a.is_peer_data:
            data_mtypes[a.pte_mtype] = data_mtypes.get(a.pte_mtype, 0) + 1
        elif a.is_peer_sync:
            sync_mtypes[a.pte_mtype] = sync_mtypes.get(a.pte_mtype, 0) + 1
        else:
            local_mtypes[a.pte_mtype] = local_mtypes.get(a.pte_mtype, 0) + 1

    dom_data_mt = max(data_mtypes.items(), key=lambda kv: kv[1])[0] if data_mtypes else "none"
    if dom_data_mt == "uc":
        cache_physics = "MALL-bypassing uncached remote xGMI (direct to peer HBM; hipDeviceMallocUncached)"
    elif dom_data_mt == "nc":
        cache_physics = "Coarse-grain non-coherent IPC remote xGMI (eligible for peer MALL caching; plain hipMalloc + IPC)"
    elif dom_data_mt == "cc":
        cache_physics = "Fine-grain coherent remote access"
    else:
        cache_physics = "No remote data plane detected"

    low = (co_name + " " + symbol).lower()
    if "dispatch" in low and "mori" in low:
        proto_summary = "MoRI IntraNode EP Dispatch: each rank packs local tokens (FP8 + scales + weights), writes directly into peer ranks' uncached (uc) symmetric heap over xGMI, updates per-peer recv counters/atomics, then barrier-syncs."
    elif "combine" in low and "mori" in low:
        proto_summary = "MoRI IntraNode EP Combine: each rank gathers/reduces expert outputs from peer ranks' uncached (uc) symmetric heap over xGMI (weighted BF16 accumulation), synchronized via uncached symmetric barriers/flags."
    elif "2stage" in low or ("custom_all_reduce" in low and "1stage" not in low):
        proto_summary = "AITER CustomAllreduce 2-Stage (Reduce-Scatter + All-Gather): Stage 1 pulls shards from peers' cached IPC input pools (nc) and writes reduced shards into uncached (uc) tmp/meta buffer; Stage 2 gathers reduced shards across peers using uncached (uc) RankSignals barriers."
    elif "1stage" in low or "allreduce_layernorm" in low or "allreduce_rmsnorm" in low:
        proto_summary = "AITER 1-Stage AllReduce (+ fused Norm): loads peer pointers into LDS via DMA, pulls directly from all peers' cached IPC input pools (nc) over xGMI, sums in registers, optionally fuses RMSNorm/LayerNorm, and writes local output (rw)."
    elif "quick" in low or "twoshot" in low:
        proto_summary = "AITER QuickAllReduce Two-Shot (CodecFP / CodecQ4): quantizes & pushes chunks to peers' single unified uncached (uc) IPC dbuffer, rotates per-block d_flag_color barrier (local rw + remote uc flags), then gathers & dequantizes into local output (rw)."
    elif "flydsl" in low and "dispatch" in low:
        proto_summary = "FlyDSL IntraNode EP Dispatch: reads local tokens/indices/weights/scales (rw), reserves remote slots via atomic p2p_tok_off (xgmi/uc), P2P-pushes 16B v4i32 chunks into peers' uncached (uc) symmetric heap via int64[8] p2p tables, then signals p2p_recv_num (xgmi/uc) and polls local shmem_recv_num (local/uc)."
    elif "flydsl" in low and "combine" in low and "fp8bw" in low:
        proto_summary = "FlyDSL IntraNode EP Combine (Fused GEMM2+Combine, skip_stage1 + blockwise FP8 1x32): upstream fused GEMM2 already P2P-pushed FP8 chunks into peers' uncached symmetric heap; this kernel executes Stage 2 CrossDeviceBarrier (p2p_xdb_mem xgmi/uc + shmem_xdb_mem local/uc) and Stage 3 local uncached HBM dequant + WarpAccum (128x local/uc loads -> 8x local/uc stores)."
    elif "flydsl" in low and "combine" in low:
        proto_summary = "FlyDSL IntraNode EP Combine (3-Stage): Stage 1 reads local expert outputs (rw) and P2P-pushes via p2p_tok into peers' uncached (uc) symmetric heap over xGMI; Stage 2 runs CrossDeviceBarrier (p2p_xdb_mem xgmi/uc + shmem_xdb_mem local/uc); Stage 3 reads local uncached shmem_comb_inp (64x local/uc loads) and WarpAccum-writes local shmem_comb_out (8x local/uc stores)."
    elif "flydsl" in low:
        proto_summary = "FlyDSL IntraNode EP Dispatch/Combine: allocates 12 symmetric buffers via mori_shmem_create_tensor on the shared 4 GiB uncached (uc) symmetric heap + local counters (rw), streaming 16B v4i32 chunks across xGMI."
    elif "rccl" in low:
        proto_summary = "RCCL Collective Kernel: ring/tree multi-channel collective over xGMI/PCIe using RCCL channel FIFO & LL/LL128/Simple sync primitives."
    else:
        proto_summary = f"Communication kernel ({pattern})"

    rfracs = [a.remote_frac for a in by_pc.values() if a.is_peer_data and a.remote_frac > 0.0]
    avg_rfrac = round(sum(rfracs) / len(rfracs), 4) if rfracs else 0.0

    return {
        "protocol_summary": proto_summary,
        "transport_direction": direction,
        "peer_data_ld_ops": len(peer_ld),
        "peer_data_st_ops": len(peer_st),
        "peer_sync_ops": len(peer_sync),
        "atomic_ops": len(atomics),
        "local_vmem_ops": len(local_ops),
        "scratch_stack_ops": len(scratch_ops),
        "data_plane_mtypes": data_mtypes,
        "sync_plane_mtypes": sync_mtypes,
        "local_mtypes": local_mtypes,
        "cache_coherence_physics": cache_physics,
        "avg_peer_data_remote_frac": avg_rfrac,
        "launch_geometry": {
            "grid": matched_launch.get("grid"),
            "block": matched_launch.get("block"),
            "shared_mem": matched_launch.get("shared_mem"),
            "launch_api": matched_launch.get("launch_api"),
            "kernel_name": matched_launch.get("kernel_name"),
        }
        if matched_launch
        else None,
    }


# ---------------------------------------------------------------------------
# Catalog Matching & Main Unified Extraction Entry Point
# ---------------------------------------------------------------------------

def _match_launch_for_co(co_name: str, launches: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Match a catalog `.co` binary to its captured unified call-stack launch (returning (launch, kernel_filter))."""
    low = co_name.lower()
    if "mori_ep_intranode_dispatch" in low:
        for ln in launches:
            if "EpDispatchIntraNodeKernel" in ln.get("kernel_name", ""):
                return ln, ""
    if "mori_ep_intranode_combine" in low:
        for ln in launches:
            if "EpCombineIntraNodeKernel" in ln.get("kernel_name", ""):
                return ln, ""
    if "module_custom_all_reduce" in low:
        for ln in launches:
            if "cross_device_reduce_2stage_naive" in ln.get("kernel_name", ""):
                return ln, ln.get("kernel_name", "")
    if "allreduce_layernorm" in low or "allreduce_rmsnorm" in low:
        # Match CustomAllreduce data/signal pool mtype (nc data + uc signal) from real CAR launch
        for ln in launches:
            if "cross_device_reduce_2stage_naive" in ln.get("kernel_name", ""):
                return ln, ""
    if "quick_all_reduce" in low or "quickreduce" in low:
        for ln in launches:
            if "allreduce_prototype_twoshot" in ln.get("kernel_name", "") and "CodecFP" in ln.get("kernel_name", ""):
                return ln, ln.get("kernel_name", "")
    if "flydsl_ep_intranode_dispatch_fp8" in low:
        for ln in launches:
            if ln.get("component") == "flydsl_ep_dispatch_fp8" and ln.get("launch_api") == "hipModuleLaunchKernel":
                return ln, ""
    if "flydsl_ep_intranode_dispatch_bf16" in low:
        for ln in launches:
            if ln.get("component") == "flydsl_ep_dispatch_bf16" and ln.get("launch_api") == "hipModuleLaunchKernel":
                return ln, ""
    if "flydsl_ep_intranode_combine_bf16_fp8bw" in low:
        for ln in launches:
            if ln.get("component") == "flydsl_ep_combine_bf16_fp8bw" and ln.get("launch_api") == "hipModuleLaunchKernel":
                return ln, ""
    if "flydsl_ep_intranode_combine_bf16" in low:
        for ln in launches:
            if ln.get("component") == "flydsl_ep_combine_bf16" and ln.get("launch_api") == "hipModuleLaunchKernel":
                return ln, ""
    if "librccl" in low and "onerank" in low:
        for ln in launches:
            if ln.get("component") == "rccl" and ln.get("kernarg_hits"):
                return ln, str(ln.get("kernel_name") or "")

    # Compute `.co` matching against captured compute launches (T1_callstack_va)
    compute_launches = [
        ln for ln in launches
        if str(ln.get("component") or "").startswith("compute_") and ln.get("kernarg_hits")
    ]
    # 1. Exact kernel symbol prefix match (e.g. fatbin TU filename embeds mangled symbol prefix)
    for ln in compute_launches:
        kn = str(ln.get("kernel_name") or "")
        if not kn:
            continue
        kn_low = kn.lower()
        if kn_low[:24] in low:
            return ln, kn
    # 2. Module/family match for compute fatbins
    family_rules = (
        ("module_deepgemm_opus", "compute_deepgemm_fp8_blockscale", "gemm_a8w8"),
        ("module_deepgemm_opus", "compute_deepgemm_bf16", "gemm_a16w16"),
        ("module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulweightstage1", "compute_moe_ck2stages_fp8", "stage1"),
        ("module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulweightstage2", "compute_moe_ck2stages_fp8", "stage2"),
        ("module_moe_asm", "compute_moe_gate_and_sort", "moe_fused_gate"),
        ("module_moe_sorting", "compute_moe_gate_and_sort", "moe_sorting"),
        ("module_mla_reduce", "compute_mla_reduce_v1", "mla_reduce"),
        ("module_activation", "compute_shared_expert_silu_quant", "act_and_mul"),
        ("module_quant", "compute_shared_expert_silu_quant", "quant"),
        ("module_cache", "compute_concat_and_cache_mla", "concat_and_cache"),
        ("module_pos_encoding", "compute_rope_fwd", "rotary_embedding"),
        ("module_norm", "compute_layernorm_add", "layernorm"),
        ("module_sample", "compute_tail_greedy_sample", "sample"),
        ("fmha_v3", "compute_fmha_v3_fwd", ""),
    )
    for co_pat, comp_nm, sym_hint in family_rules:
        if co_pat in low:
            for ln in compute_launches:
                if ln.get("component") == comp_nm:
                    kn = str(ln.get("kernel_name") or "")
                    if not sym_hint or sym_hint in kn.lower() or sym_hint in low:
                        return ln, kn
            for ln in compute_launches:
                if ln.get("component") == comp_nm:
                    return ln, str(ln.get("kernel_name") or "")
    return None, ""


def _build_allreduce_handasm_seeds(car_launch: Dict[str, Any], world_size: int = 8) -> List[Dict[str, Any]]:
    """Map CustomAllreduce's real IPC data pool (`nc`) onto hand-assembled `allreduce_*_N8192.co` GPU_DATA_ADDR (+0x00)."""
    # In `allreduce_layernorm_N8192.co` & `allreduce_rmsnorm_N8192.co`, offset +0x00 is `GPU_DATA_ADDR`
    # (pointer to the 8-GPU IPC input pool table = RankData*, whose indirect entries are `xgmi/nc`!).
    for h in car_launch.get("kernarg_hits", []):
        if int(h.get("kernarg_offset", -1)) == 0:
            s = _build_seeds_from_launch({"component": "custom_all_reduce", "kernarg_hits": [h]}, world_size=world_size)
            if s:
                s[0]["arg_name"] = "GPU_DATA_ADDR"
                return s
    return []


def run_unified_callstack_extraction(
    *,
    catalog_dir: str | Path,
    image: str = DEFAULT_IMAGE,
    world_size: int = 8,
    max_tokens: int = 1024,
    batch_tokens: int = 256,
    car_max_mb: int = 64,
    qr_max_mb: int = 64,
    kv_dtype: str = "fp8_e4m3fnuz",
    gpu_hbm_gb: float = 192.0,
) -> Dict[str, Any]:
    """Execute the single-pass unified Python->C++->HIP->.co extraction and save into `catalog_dir/dryrun/`."""
    t0 = time.perf_counter()
    cat_p = Path(catalog_dir).resolve()
    co_dir = cat_p / "co"
    dryrun_dir = cat_p / "dryrun"
    raw_dir = dryrun_dir / "unified_probe_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Single-pass container execution (Python + C++ + Fake-HIP + Virtual KFD Sysfs)
    t_docker0 = time.perf_counter()
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{PROBE_SRC_DIR}:/probe_src:ro",
        "-v", f"{co_dir}:/catalog_co:ro",
        "-v", f"{raw_dir}:/out:rw",
        "-e", f"HSIM_WORLD_SIZE={world_size}",
        "-e", f"HSIM_MAX_TOKENS={max_tokens}",
        "-e", f"HSIM_BATCH_TOKENS={batch_tokens}",
        "-e", f"HSIM_CAR_MAX_MB={car_max_mb}",
        "-e", f"HSIM_QR_MAX_MB={qr_max_mb}",
        "-e", f"HSIM_KV_DTYPE={kv_dtype}",
        image,
        "bash", "-c", CONTAINER_EXTRACTION_SCRIPT,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    docker_ms = (time.perf_counter() - t_docker0) * 1000.0

    cpp_regs, cpp_launches, cpp_mod_globals, cpp_stream_evs = _consolidate_stream(
        _parse_jsonl(raw_dir / "unified_cpp.jsonl"), "unified_cpp"
    )
    py_regs, py_launches, py_mod_globals, py_stream_evs = _consolidate_stream(
        _parse_jsonl(raw_dir / "unified_py.jsonl"), "unified_py"
    )
    comp_regs, comp_launches, comp_mod_globals, comp_stream_evs = _consolidate_stream(
        _parse_jsonl(raw_dir / "unified_py_compute.jsonl"), "unified_py_compute"
    )
    py_launches = py_launches + comp_launches
    py_mod_globals = py_mod_globals + comp_mod_globals
    py_stream_evs = py_stream_evs + comp_stream_evs

    # Filter out PyTorch internal tensor-initialization fill kernels under `flydsl_ep_alloc`
    py_launches = [
        l for l in py_launches
        if not (l.get("component") in ("flydsl_ep_alloc", "flydsl_shmem_init") and l.get("launch_api") == "hipLaunchKernel")
    ]

    cpp_stdout = (raw_dir / "unified_cpp_stdout.txt").read_text(encoding="utf-8", errors="replace") if (raw_dir / "unified_cpp_stdout.txt").exists() else ""
    py_stdout = (raw_dir / "unified_py_stdout.txt").read_text(encoding="utf-8", errors="replace") if (raw_dir / "unified_py_stdout.txt").exists() else ""
    comp_stdout = (raw_dir / "unified_py_compute_stdout.txt").read_text(encoding="utf-8", errors="replace") if (raw_dir / "unified_py_compute_stdout.txt").exists() else ""
    py_status: Dict[str, Any] = {}
    try:
        idx = py_stdout.find("{")
        if idx >= 0:
            py_status = json.loads(py_stdout[idx:])
    except Exception:
        py_status = {"raw": py_stdout[-800:]}
    try:
        cidx = comp_stdout.find("{")
        if cidx >= 0:
            comp_parsed = json.loads(comp_stdout[cidx:])
            if isinstance(comp_parsed, dict):
                py_status.update(comp_parsed)
        elif comp_stdout.strip():
            py_status["compute_operators_stdout_tail"] = comp_stdout[-800:]
    except Exception:
        py_status["compute_operators_stdout_tail"] = comp_stdout[-800:]
    flydsl_ptr_annotations = (
        (py_status.get("flydsl_ep_jit") or {}).get("ptr_annotations")
        if isinstance(py_status, dict)
        else {}
    ) or {}

    all_regions: List[Dict[str, Any]] = []
    gid = 1
    for r in py_regs + cpp_regs:
        rc = dict(r)
        rc["global_id"] = gid
        gid += 1
        all_regions.append(rc)
    all_launches = py_launches + cpp_launches
    all_mod_globals = py_mod_globals + cpp_mod_globals
    all_stream_events = py_stream_evs + cpp_stream_evs
    mod_global_seeds = _build_module_global_seeds(all_mod_globals, world_size=world_size)

    # Memory layout summary (192 GiB HBM breakdown by component & mtype).
    # `flydsl_shmem_init` runs in the Python child process and mirrors `mori_shmem_init`'s
    # single 4 GiB symmetric heap (shared in a real SGLang process), so exclude it from
    # the summed HBM total to avoid double-counting the 4 GiB heap.
    mem_by_comp: Dict[str, Dict[str, Any]] = {}
    for r in all_regions:
        comp = str(r.get("component") or "unknown")
        if comp == "flydsl_shmem_init":
            continue
        c = mem_by_comp.setdefault(
            comp,
            {
                "owned_gpu_regions": 0,
                "peer_ipc_aliases": 0,
                "host_regions": 0,
                "owned_gpu_bytes": 0,
                "owned_gpu_gib": 0.0,
                "ipc_shared_regions": 0,
                "mtypes_owned": {},
                "apis": {},
                "key_regions": [],
            },
        )
        api = str(r.get("api") or "unknown")
        c["apis"][api] = c["apis"].get(api, 0) + 1
        if int(r.get("gpu", 0)) < 0:
            c["host_regions"] += 1
        elif api == "hipIpcOpenMemHandle":
            c["peer_ipc_aliases"] += 1
        else:
            sz = int(r.get("size_bytes", 0))
            c["owned_gpu_regions"] += 1
            c["owned_gpu_bytes"] += sz
            mt = str(r.get("mtype") or "unknown")
            c["mtypes_owned"][mt] = c["mtypes_owned"].get(mt, 0) + 1
            if r.get("ipc_shared"):
                c["ipc_shared_regions"] += 1
            if sz >= 1024 * 1024 or r.get("ipc_shared") or r.get("is_module_global"):
                c["key_regions"].append(
                    {
                        "name": r.get("name") or r.get("caller_sym") or api,
                        "role": r.get("role") or "",
                        "size_bytes": sz,
                        "size_mib": round(sz / (1024 * 1024), 3),
                        "domain": r.get("domain"),
                        "mtype": mt,
                        "ipc_shared": bool(r.get("ipc_shared")),
                        "api": api,
                        "hip_flags_hex": r.get("hip_flags_hex", "0x0"),
                        "base_hex": r.get("base_hex"),
                    }
                )
    total_owned_bytes = 0
    for c in mem_by_comp.values():
        c["owned_gpu_gib"] = round(c["owned_gpu_bytes"] / (1024 ** 3), 4)
        total_owned_bytes += c["owned_gpu_bytes"]

    # Phase 2: Feed captured T1 kernarg + module_global seeds directly into upgraded `ptr_taint.py`
    # across BOTH Communication AND Compute `.co` binaries in `catalog_dir/co/` (unified 7-class mem_class!).
    t_taint0 = time.perf_counter()
    kernel_attributions: Dict[str, Any] = {}
    comm_co_files: List[Path] = []
    compute_co_files: List[Path] = []
    if co_dir.is_dir():
        for fn in sorted(os.listdir(co_dir)):
            if not fn.endswith(".co"):
                continue
            low = fn.lower()
            if any(
                k in low
                for k in (
                    "mori_ep_", "custom_all_reduce", "quick_all_reduce", "quickreduce",
                    "allreduce_layernorm", "allreduce_rmsnorm", "flydsl_ep_", "librccl",
                )
            ):
                comm_co_files.append(co_dir / fn)
            elif any(
                k in low
                for k in (
                    "fp8gemm_", "bf16gemm_", "i8gemm_", "f4gemm_", "gemm_a8w8", "flatmm_",
                    "fmoe_", "mla_", "fwd_hd", "pa_", "asm_top_k",
                    "module_deepgemm_opus", "module_moe_asm", "module_moe_sorting",
                    "module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128",
                    "module_mla_reduce", "module_mla_metadata", "module_activation",
                    "module_cache", "module_quant", "module_norm", "module_smoothquant",
                    "module_pos_encoding", "module_sample",
                    "module_fused_qk_norm_rope", "triton_gemm_a8w8",
                )
            ):
                compute_co_files.append(co_dir / fn)

    def _attribute_co(co_p: Path, is_comm: bool) -> None:
        fn = co_p.name
        low = fn.lower()
        if is_comm:
            pat = (
                "ep_dispatch" if "dispatch" in low
                else ("ep_combine" if "combine" in low
                      else ("allreduce" if ("allreduce" in low or "rccl" in low or "quick" in low) else "alltoall"))
            )
        else:
            pat = (
                "moe" if ("fmoe" in low or "moe_" in low)
                else ("mla" if ("mla" in low or "pa_" in low or "fwd_hd" in low or "fmha" in low)
                      else ("gemm" if ("gemm" in low or "flatmm" in low) else "compute"))
            )
        matched_launch, kfilter = _match_launch_for_co(fn, all_launches)
        if matched_launch is not None:
            if is_comm and ("allreduce_layernorm" in low or "allreduce_rmsnorm" in low):
                ka_seeds = _build_allreduce_handasm_seeds(matched_launch, world_size=world_size)
            else:
                ka_seeds = _build_seeds_from_launch(
                    matched_launch,
                    world_size=world_size,
                    ptr_annotations=flydsl_ptr_annotations if "flydsl" in low else None,
                )
        else:
            ka_seeds = []

        use_mg_seeds = mod_global_seeds if (is_comm and ("mori" in low or "flydsl" in low)) else None

        res = analyze_co_mem_attribution(
            str(co_p),
            kernel_filter=kfilter,
            comm_pattern=pat,
            is_comm_kernel=is_comm,
            unified_kernarg_seeds=ka_seeds if ka_seeds else None,
            module_global_seeds=use_mg_seeds,
            auto_load_catalog_seeds=False,
        )
        summary = summarize_attribution_for_report(res)
        proto = _infer_comm_protocol(fn, str(res.get("symbol") or kfilter), pat, res, matched_launch) if is_comm else {
            "op_family": pat,
            "mem_class_counts": summary.get("mem_class_counts") or {},
            "launch_geometry": {
                "grid": matched_launch.get("grid"),
                "block": matched_launch.get("block"),
                "shared_mem": matched_launch.get("shared_mem"),
                "stream_id": matched_launch.get("stream_id", 0),
                "kernel_name": matched_launch.get("kernel_name"),
            } if matched_launch else None,
        }

        kernel_attributions[fn] = {
            "co_filename": fn,
            "kernel_kind": "comm" if is_comm else "compute",
            "symbol": res.get("symbol") or kfilter,
            "comm_pattern": pat,
            "unified_callstack_seeded": bool(ka_seeds),
            "kernarg_seed_count": len(ka_seeds),
            "kernarg_seeds": ka_seeds,
            "summary": summary,
            "inferred_protocol": proto,
            "by_pc": {str(pc): a.to_dict() for pc, a in (res.get("by_pc") or {}).items()},
        }

    for co_p in comm_co_files:
        _attribute_co(co_p, is_comm=True)
    for co_p in compute_co_files:
        try:
            _attribute_co(co_p, is_comm=False)
        except Exception:
            continue

    taint_ms = (time.perf_counter() - t_taint0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate coverage metrics across Comm + Compute
    comm_k = [k for k in kernel_attributions.values() if k.get("kernel_kind") == "comm"]
    comp_k = [k for k in kernel_attributions.values() if k.get("kernel_kind") == "compute"]
    coverage_summary = {
        "total_attributed_cos": len(kernel_attributions),
        "comm_cos": len(comm_k),
        "compute_cos": len(comp_k),
        "comm_high_conf_avg_pct": round(sum(float(k["summary"].get("high_confidence_pct", 0.0)) for k in comm_k) / max(1, len(comm_k)), 1),
        "compute_high_conf_avg_pct": round(sum(float(k["summary"].get("high_confidence_pct", 0.0)) for k in comp_k) / max(1, len(comp_k)), 1),
        "compute_t1_seeded_cos": sum(1 for k in comp_k if k.get("unified_callstack_seeded")),
        "stream_events_captured": len(all_stream_events),
    }

    rccl_launches = [l for l in all_launches if l.get("component") == "rccl"]
    rccl_ok = len(rccl_launches) > 0 or ("ncclAllReduce rc=0" in cpp_stdout)

    # Honest runtime-dynamic & coverage disclosures
    disclosures: List[Dict[str, str]] = [
        {
            "category": "workload_dynamic_boundary",
            "detail": "Dynamic token-to-expert routing skew (topk_ids), paged-KV block_table locality, spin-wait iteration counts, and cross-node RDMA congestion depend on live workload/cluster inputs and are supplied by L3/L4 rather than frozen in static image extraction.",
        },
        {
            "category": "self_vs_peer_uniform_prior",
            "detail": f"Multi-rank peer pointer tables (SymmMemObj/RankData/dbuffer_list) carry uniform prior remote_frac={(world_size - 1) / max(1, world_size):.4f} (1/{world_size} local self, {world_size - 1}/{world_size} peer xGMI); L4 routing matrices override this when skew_factor > 1.",
        },
    ]
    if not rccl_ok:
        disclosures.append(
            {
                "category": "rccl_probe_status",
                "detail": "librccl.so did not complete full kernel launch inside the CPU-only container; RCCL .co kernels fall back to static CDNA3 analysis with explicit low-confidence disclosure.",
            }
        )

    payload = {
        "schema": "hsim.unified_mem_attribution.v2",
        "compat_schemas": ["hsim.unified_mem_attribution.v1"],
        "image": image,
        "catalog_dir": str(cat_p),
        "timing_ms": {
            "total_ms": round(total_ms, 2),
            "container_callstack_probe_ms": round(docker_ms, 2),
            "cdna3_taint_propagation_ms": round(taint_ms, 2),
        },
        "config": {
            "world_size": world_size,
            "gpu_hbm_gb": gpu_hbm_gb,
            "kv_dtype": kv_dtype,
            "max_tokens_per_rank": max_tokens,
            "batch_tokens": batch_tokens,
            "custom_ar_max_size_bytes": car_max_mb * 1024 * 1024,
            "quick_ar_max_size_mb": qr_max_mb,
        },
        "coverage_summary": coverage_summary,
        "probe_status": {
            "docker_returncode": proc.returncode,
            "rccl_launched": rccl_ok,
            "kernel_launches_captured": len(all_launches),
            "module_globals_captured": len(all_mod_globals),
            "stream_events_captured": len(all_stream_events),
            "python_components": py_status,
            "cpp_stdout": cpp_stdout,
            "docker_stderr_tail": proc.stderr[-1000:] if proc.stderr else "",
        },
        "memory_layout": {
            "gpu_hbm_total_gib": gpu_hbm_gb,
            "accounted_owned_gpu_bytes": total_owned_bytes,
            "accounted_owned_gpu_gib": round(total_owned_bytes / (1024 ** 3), 4),
            "unallocated_headroom_gib": round(max(0.0, gpu_hbm_gb - total_owned_bytes / (1024 ** 3)), 4),
            "by_component": mem_by_comp,
        },
        "recorded_stream_events": all_stream_events,
        "module_globals": all_mod_globals,
        "module_global_seeds": mod_global_seeds,
        "kernel_launches": all_launches,
        "kernels": kernel_attributions,
        "va_regions": all_regions,
        "disclosures": disclosures,
    }

    out_path = dryrun_dir / "unified_mem_attribution.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Zero-Cost Cached Loader for L2 (`ptr_taint.py` / `lockstep_layer.py`)
# ---------------------------------------------------------------------------

_CATALOG_ATTR_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}


def load_catalog_unified_attribution(catalog_dir: str | Path) -> Optional[Dict[str, Any]]:
    key = str(Path(catalog_dir).resolve())
    if key in _CATALOG_ATTR_CACHE:
        return _CATALOG_ATTR_CACHE[key]
    p = Path(key) / "dryrun" / "unified_mem_attribution.json"
    if not p.is_file():
        _CATALOG_ATTR_CACHE[key] = None
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") in (
            "hsim.unified_mem_attribution.v1",
            "hsim.unified_mem_attribution.v2",
        ):
            _CATALOG_ATTR_CACHE[key] = data
            return data
    except Exception:
        pass
    _CATALOG_ATTR_CACHE[key] = None
    return None


def get_unified_attribution_for_co(co_path: str | Path) -> Optional[Dict[str, Any]]:
    """Return the precomputed per-PC unified attribution entry for a `.co` binary if present."""
    p = Path(co_path).resolve()
    if p.parent.name != "co":
        return None
    data = load_catalog_unified_attribution(p.parent.parent)
    if not data:
        return None
    k_entry = (data.get("kernels") or {}).get(p.name)
    return k_entry if isinstance(k_entry, dict) else None


def get_unified_seeds_for_co(
    co_path: str | Path,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]:
    """Auto-discover `<catalog>/dryrun/unified_mem_attribution.json` from any `.co` path."""
    p = Path(co_path).resolve()
    if p.parent.name != "co":
        return None, None
    data = load_catalog_unified_attribution(p.parent.parent)
    if not data:
        return None, None
    k_entry = (data.get("kernels") or {}).get(p.name)
    ka_seeds = list(k_entry.get("kernarg_seeds") or []) if isinstance(k_entry, dict) else []
    mg_seeds = list(data.get("module_global_seeds") or [])
    low = p.name.lower()
    use_mg = mg_seeds if (mg_seeds and ("mori" in low or "flydsl" in low)) else None
    return (ka_seeds if ka_seeds else None), use_mg


def main() -> None:
    ap = argparse.ArgumentParser(description="Run unified single-pass call-stack memory & kernel attribution extraction.")
    ap.add_argument(
        "--catalog-dir",
        default="runs/image_catalogs/sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
    )
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=256)
    ap.add_argument("--car-max-mb", type=int, default=64)
    ap.add_argument("--qr-max-mb", type=int, default=64)
    args = ap.parse_args()

    res = run_unified_callstack_extraction(
        catalog_dir=args.catalog_dir,
        image=args.image,
        world_size=args.world_size,
        max_tokens=args.max_tokens,
        batch_tokens=args.batch_tokens,
        car_max_mb=args.car_max_mb,
        qr_max_mb=args.qr_max_mb,
    )
    print(f"=== Unified Extraction Done in {res['timing_ms']['total_ms']:.1f} ms ===")
    print(f"Launches captured: {res['probe_status']['kernel_launches_captured']} | Module globals: {res['probe_status']['module_globals_captured']} | RCCL launched: {res['probe_status']['rccl_launched']}")
    print("\n--- Memory Layout (192 GiB MI300X) ---")
    for comp, info in res["memory_layout"]["by_component"].items():
        print(f"  {comp:26s}: {info['owned_gpu_gib']:7.3f} GiB ({info['owned_gpu_regions']:3d} owned + {info['peer_ipc_aliases']:2d} peer IPC) mtypes={info['mtypes_owned']}")
    cov = res.get("coverage_summary") or {}
    print(f"\n--- Coverage Summary: {cov} ---")
    print("\n--- Comm Kernel Attribution Confidence ---")
    for fn, k in res["kernels"].items():
        if k.get("kernel_kind") != "comm":
            continue
        sm = k["summary"]
        pr = k["inferred_protocol"]
        print(
            f"  {fn:52s} | seeded={str(k['unified_callstack_seeded']):5s} | vmem={sm['total_vmem_ops']:3d} "
            f"| hi_conf={sm['high_confidence_pct']:5.1f}% ({sm['primary_tier']}) "
            f"| data_mt={pr.get('data_plane_mtypes')} sync_mt={pr.get('sync_plane_mtypes')}"
        )
    print("\n--- Compute Kernel Attribution Sample (T1 / T3) ---")
    comp_shown = 0
    for fn, k in res["kernels"].items():
        if k.get("kernel_kind") != "compute":
            continue
        sm = k["summary"]
        if k.get("unified_callstack_seeded") or (sm.get("high_confidence_pct", 0.0) >= 90.0 and comp_shown < 12):
            comp_shown += 1
            print(
                f"  {fn:56s} | seeded={str(k['unified_callstack_seeded']):5s} | vmem={sm['total_vmem_ops']:3d} "
                f"| hi_conf={sm['high_confidence_pct']:5.1f}% ({sm['primary_tier']}) "
                f"| mc={sm.get('mem_class_counts')}"
            )
    print("\n--- C++ Probe Stdout ---")
    print(res["probe_status"]["cpp_stdout"])


if __name__ == "__main__":
    main()
