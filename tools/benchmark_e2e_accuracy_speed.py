#!/usr/bin/env python3
"""End-to-end validation benchmark covering extraction accuracy, L1/L2/L4 speed, and cache parity.

Benchmarks:
  B1  Real SGLang image_catalog v2 upgrade coverage (skipped cleanly if local fixture absent)
  B2  L2 10-job batch: cold CLI vs --server single vs run_microarch_batch() Batch RPC (bit-exact)
  B3  Multi-GPU L1: --backend-serial t=1 vs parallel Z2+Z3 t=2/t=4 (2GPUx4XCD mem-heavy)
      + unified 8-GPU multi-stream MoE lockstep via lockstep_layer.run_multistream_moe_layer_lockstep()
  B4  8-GPU EP8 high-concurrency DES (C=1024, and C=4096 unless --quick):
      Layer 1 exact vs Layer 2 M3 piecewise surrogate (error %, hit_rate %, speedup, peak RSS MB)
  B5  Persistent SQLite WAL cache: cold miss vs L2 hit latency and bit-exact parity
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.framework_graph import build_framework_bundle
from modules.kernel_isa import create_operator_oracle, get_gpu_config
from modules.kernel_isa.src.cycle_oracle import KernelSimCache
from modules.kernel_isa.src.kernel_store import CATALOG_SCHEMA_V2, KernelStore
from modules.kernel_isa.src.lockstep_layer import run_multistream_moe_layer_lockstep
from modules.kernel_isa.src.persistent_cache import PersistentSimCache
from modules.microarch.python import runner
from modules.serving.src.des_engine import SingleNodeServingDES
from modules.serving.src.step_oracle import HeteroSimStepOracle
from modules.serving.src.step_surrogate import CODE_L4_M3_PIECEWISE_SURROGATE

DEFAULT_REAL_CATALOG_REL = os.path.join(
    "runs",
    "image_catalogs",
    "sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d",
)
DEFAULT_REAL_SRC_REL = os.path.join("import_image", "full_src.tar.gz")
INGEST_SCRIPT = os.path.join(REPO_ROOT, "tools", "hsim_image_ingest.py")
SIM_BIN = runner.find_binary("cpu")


def _strip_host_timing(text: str) -> str:
    text = re.sub(r"\|\s+host\s+[0-9.]+\s+ms", "| host <T> ms", text)
    text = re.sub(r"host_ms=[0-9.]+", "host_ms=<T>", text)
    text = re.sub(r"elapsed_s=[0-9.]+", "elapsed_s=<T>", text)
    return text


def _rel_err_pct(actual: float, ref: float) -> float:
    if ref == 0.0:
        return 0.0 if actual == 0.0 else 100.0
    return abs(actual - ref) / abs(ref) * 100.0


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _compare_metrics(a: Any, b: Any) -> Optional[str]:
    for field in (
        "cycles", "wall_us", "insts", "ctas", "reqs", "ipc",
        "l1_hit", "l1_merge", "l1_miss", "l1_bypass",
        "l2_hit", "l2_merge", "l2_wb", "ic_hit", "hbm", "remote",
        "simt_div", "oc_dispatched", "rf_rd_bank_conflicts", "rf_wb_bank_conflicts",
        "power_w", "stalls", "inst_mix", "fabric_telemetry",
    ):
        if getattr(a, field) != getattr(b, field):
            return field
    return None


def bench_b1_real_catalog_v2() -> Dict[str, Any]:
    """B1: Real SGLang image_catalog v2 upgrade coverage into a temporary directory."""
    cat_src = os.path.join(REPO_ROOT, DEFAULT_REAL_CATALOG_REL)
    sgl_src = os.path.join(REPO_ROOT, DEFAULT_REAL_SRC_REL)
    if not (os.path.isdir(cat_src) and os.path.isfile(sgl_src)):
        return {
            "status": "skipped",
            "reason": "real SGLang catalog or source archive not present",
            "catalog_rel": DEFAULT_REAL_CATALOG_REL,
            "sglang_src_rel": DEFAULT_REAL_SRC_REL,
        }

    with tempfile.TemporaryDirectory(prefix="hsim_b1_catv2_") as td:
        out_dir = os.path.join(td, "upgraded_v2")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                INGEST_SCRIPT,
                "--upgrade-catalog",
                cat_src,
                "--sglang-src",
                sgl_src,
                "--out-dir",
                out_dir,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        upgrade_s = time.perf_counter() - t0
        if proc.returncode != 0:
            return {
                "status": "error",
                "rc": proc.returncode,
                "stderr_tail": proc.stderr[-500:],
            }

        cat_json_path = os.path.join(out_dir, "image_catalog.json")
        catalog_bytes = os.path.getsize(cat_json_path)
        t1 = time.perf_counter()
        ks = KernelStore.load(out_dir, include_builtin=False)
        load_s = time.perf_counter() - t1

        with open(cat_json_path, "r", encoding="utf-8") as f:
            raw_cat = json.load(f)

        regions = ks.lookup_memory_regions()
        domains = sorted({str(r.get("domain", "")) for r in regions if r.get("domain")})
        gcj = ks.lookup_graph_capture_and_jit()
        capture_buckets = gcj.get("capture_buckets", [])
        fusion_passes = gcj.get("fusion_passes", {})
        jit_inv = gcj.get("jit_inventory", [])
        seg = ks.lookup_stream_event_graph() or {}
        seg_streams = seg.get("streams", [])
        seg_nodes = seg.get("nodes", [])
        seg_acyclic = bool(seg.get("dag_acyclic", False))

        geom_entries = (raw_cat.get("kernel_geometry_v2") or {}).get("entries", [])
        agpr_pos = sum(1 for e in geom_entries if int(e.get("agpr_count") or 0) > 0)
        priv_pos = sum(1 for e in geom_entries if int(e.get("private_bytes") or 0) > 0)
        waves_pos = sum(1 for e in geom_entries if float(e.get("theoretical_waves_per_cu") or 0) > 0)

        mp_entries = (raw_cat.get("memory_patterns") or {}).get("entries", [])
        preshuffle = sum(1 for e in mp_entries if bool(e.get("weight_preshuffle")))
        gather_or_moe = sum(
            1
            for e in mp_entries
            if "gather" in str(e.get("global_load_pattern", "")).lower()
            or "gather" in str(e.get("global_store_pattern", "")).lower()
            or "moe" in str(e.get("kernel_id", "")).lower()
        )
        kv_or_mla = sum(1 for e in mp_entries if bool(e.get("kv_layout")))

        return {
            "status": "ok",
            "schema": raw_cat.get("schema", ""),
            "upgrade_s": round(upgrade_s, 4),
            "load_s": round(load_s, 4),
            "catalog_json_mb": round(catalog_bytes / (1024 * 1024), 2),
            "store_entries": len(ks.entries),
            "regions": len(regions),
            "domains": domains,
            "capture_buckets": len(capture_buckets),
            "fusion_passes_enabled": sum(1 for v in fusion_passes.values() if v),
            "fusion_passes_total": len(fusion_passes),
            "jit_inventory": len(jit_inv),
            "stream_event_graph": {
                "streams": len(seg_streams),
                "nodes": len(seg_nodes),
                "dag_acyclic": seg_acyclic,
            },
            "kernel_geometry_v2": {
                "count": len(geom_entries),
                "waves_pos": waves_pos,
                "agpr_gt_0": agpr_pos,
                "private_bytes_gt_0": priv_pos,
            },
            "memory_patterns": {
                "count": len(mp_entries),
                "preshuffle": preshuffle,
                "gather_or_moe": gather_or_moe,
                "kv_or_mla": kv_or_mla,
            },
        }


def _build_b2_jobs(td: str) -> List[Tuple[str, List[str], str, str]]:
    htr_small = os.path.join(td, "small.htr")
    with open(htr_small, "w", encoding="utf-8") as f:
        f.write(
            "HEADER schema_ver=2 arch=mi300x-hf grid=2 block=64 k_tile_scale=1.0 name=b2_small\n"
            "REGION 0x30000000 0x1000000 domain=rdma gpu=1\n"
            "TEMPLATE t1\n"
            "  LD 0x10000000 4 nt\n"
            "  ALU 1 0 0\n"
            "  ST 0x30000000 2 sc0 grp=0\n"
            "  WAITCNT 0 -1\n"
            "  EXIT\n"
            "ENDTEMPLATE\n"
            "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
            "  WAVE_FROM t1 peers=1 scales=1.5\n"
            "ENDWG\n"
            "WG gpu=1 xcd=0 vgprs=32 lds=0\n"
            "  WAVE_FROM t1 peers=0 scales=1.0\n"
            "ENDWG\n"
        )
    htr_loop = os.path.join(td, "loop.htr")
    with open(htr_loop, "w", encoding="utf-8") as f:
        f.write(
            "HEADER schema_ver=2 arch=mi355x grid=4 block=64 k_tile_scale=2.0 name=b2_loop\n"
            "WG gpu=0 xcd=0 vgprs=64 lds=4096\n"
            "  WAVE\n"
            "    LOOP 8 64\n"
            "      LD 0x20000000 4 nt\n"
            "      ALU 2 1 0\n"
            "      ST 0x20001000 4 wb\n"
            "    ENDLOOP\n"
            "    WAITCNT 0 -1\n"
            "    EXIT\n"
            "  ENDWAVE\n"
            "ENDWG\n"
        )
    return [
        ("gemm_mi300x_cycle", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "cycle", "--workload", "gemm", "--xcds", "1", "--cus", "4", "--no-cal"], "mi300x", "cycle"),
        ("gemm_mi300x_fast", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "fast", "--workload", "gemm", "--xcds", "1", "--cus", "4", "--no-cal"], "mi300x", "fast"),
        ("attn_mi355x_cycle", [SIM_BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "2", "--fidelity", "cycle", "--workload", "attn", "--xcds", "1", "--cus", "4", "--no-cal"], "mi355x", "cycle"),
        ("moe_mi300x_fast", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "fast", "--workload", "moe", "--xcds", "1", "--cus", "4", "--no-cal"], "mi300x", "fast"),
        ("htr_small_2gpu_cycle", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--threads", "2", "--fidelity", "cycle", "--xcds", "1", "--cus", "4", "--sym", "0", "--gpus", "2", "--no-cal", "--trace", htr_small], "mi300x-hf", "cycle"),
        ("htr_small_2gpu_fast", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--threads", "2", "--fidelity", "fast", "--xcds", "1", "--cus", "4", "--sym", "0", "--gpus", "2", "--no-cal", "--trace", htr_small], "mi300x-hf", "fast"),
        ("htr_loop_mi355x_cycle", [SIM_BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "2", "--fidelity", "cycle", "--xcds", "1", "--cus", "4", "--no-cal", "--trace", htr_loop], "mi355x", "cycle"),
        ("htr_loop_mi300x_cycle", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "cycle", "--xcds", "1", "--cus", "4", "--no-cal", "--trace", htr_loop], "mi300x", "cycle"),
        ("gemm_mi355x_cycle_t1", [SIM_BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "1", "--fidelity", "cycle", "--workload", "gemm", "--xcds", "1", "--cus", "2", "--no-cal"], "mi355x", "cycle"),
        ("attn_mi300x_cycle_t1", [SIM_BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "1", "--fidelity", "cycle", "--workload", "attn", "--xcds", "1", "--cus", "2", "--no-cal"], "mi300x", "cycle"),
    ]


def bench_b2_l2_batch_rpc() -> Dict[str, Any]:
    """B2: L2 10-job batch comparing cold CLI, --server single, and Batch RPC."""
    if not os.path.isfile(SIM_BIN):
        return {"status": "skipped", "reason": "missing heterosim_cpu binary"}

    with tempfile.TemporaryDirectory(prefix="hsim_b2_rpc_") as td:
        jobs = _build_b2_jobs(td)
        cmds = [cmd for _n, cmd, _a, _m in jobs]

        cold_env = os.environ.copy()
        cold_env["OMP_WAIT_POLICY"] = "PASSIVE"
        cold_env["HSIM_DISABLE_SERVER"] = "1"

        srv_env = os.environ.copy()
        srv_env["OMP_WAIT_POLICY"] = "PASSIVE"
        srv_env.pop("HSIM_DISABLE_SERVER", None)

        try:
            t0 = time.perf_counter()
            cold_res = [runner.run_microarch_cmd(c, env=cold_env) for c in cmds]
            cold_ms = (time.perf_counter() - t0) * 1000.0

            runner._SERVER_POOL.reset_for_reuse()
            t1 = time.perf_counter()
            srv_cold_res = [runner.run_microarch_cmd(c, env=srv_env) for c in cmds]
            srv_inc_spawn_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            srv_warm_res = [runner.run_microarch_cmd(c, env=srv_env) for c in cmds]
            srv_warm_ms = (time.perf_counter() - t2) * 1000.0

            runner._SERVER_POOL.reset_for_reuse()
            t3 = time.perf_counter()
            bat_cold_res = runner.run_microarch_batch(cmds, env=srv_env)
            bat_inc_spawn_ms = (time.perf_counter() - t3) * 1000.0

            t4 = time.perf_counter()
            bat_warm_res = runner.run_microarch_batch(cmds, env=srv_env)
            bat_warm_ms = (time.perf_counter() - t4) * 1000.0
        finally:
            runner.shutdown_server_pool()

        bit_exact = True
        mismatch_detail = ""
        for (name, _cmd, arch, mode), pc, ps, psw, pb, pbw in zip(
            jobs, cold_res, srv_cold_res, srv_warm_res, bat_cold_res, bat_warm_res
        ):
            if any(p.returncode != 0 for p in (pc, ps, psw, pb, pbw)):
                bit_exact = False
                mismatch_detail = f"nonzero rc on {name}"
                break
            ref_out = _strip_host_timing(pc.stdout)
            if (
                _strip_host_timing(ps.stdout) != ref_out
                or _strip_host_timing(pb.stdout) != ref_out
                or _strip_host_timing(pbw.stdout) != ref_out
            ):
                bit_exact = False
                mismatch_detail = f"stdout mismatch on {name}"
                break
            mc = runner.parse_microarch_output(pc.stdout, arch, mode)
            ms = runner.parse_microarch_output(ps.stdout, arch, mode)
            mb = runner.parse_microarch_output(pb.stdout, arch, mode)
            diff_s = _compare_metrics(mc, ms)
            diff_b = _compare_metrics(mc, mb)
            if diff_s or diff_b:
                bit_exact = False
                mismatch_detail = f"metric mismatch on {name}: {diff_s or diff_b}"
                break

        return {
            "status": "ok" if bit_exact else "error",
            "jobs": len(jobs),
            "bit_exact": bit_exact,
            "mismatch_detail": mismatch_detail,
            "cold_ms": round(cold_ms, 2),
            "server_single_incl_spawn_ms": round(srv_inc_spawn_ms, 2),
            "server_single_warm_ms": round(srv_warm_ms, 2),
            "batch_rpc_incl_spawn_ms": round(bat_inc_spawn_ms, 2),
            "batch_rpc_warm_ms": round(bat_warm_ms, 2),
            "speedup_single_warm_vs_cold": round(cold_ms / max(1e-6, srv_warm_ms), 2),
            "speedup_batch_warm_vs_cold": round(cold_ms / max(1e-6, bat_warm_ms), 2),
            "speedup_batch_warm_vs_single_warm": round(srv_warm_ms / max(1e-6, bat_warm_ms), 2),
        }


def _write_mem_heavy_2gpu_4xcd_trace(path: str) -> None:
    chunks = ["HEADER schema_ver=2 arch=mi300x-hf grid=64 block=256 k_tile_scale=1.0 name=b3_mem_heavy"]
    gpus, xcds, ctas_per_xcd = 2, 4, 8
    for g in range(gpus):
        peer = (g + 1) % gpus
        for x in range(xcds):
            for c in range(ctas_per_xcd):
                chunks.append(f"WG gpu={g} xcd={x} vgprs=32 lds=0")
                for w in range(4):
                    chunks.append("WAVE")
                    base = ((x * ctas_per_xcd + c) * 4 + w) * 64 * 128
                    for k in range(16):
                        la = 0x10000000 + base + k * 512
                        sa = 0x28000000 + base + k * 512
                        chunks.append(f"  LD v{k % 4} 0x{la:x} 4")
                        if (k & 3) == 0:
                            chunks.append(f"  LD v4 0x{0x40000000 + base + k * 256:x} 2 peer={peer}")
                        chunks.append(f"  ST 0x{sa:x} v{k % 4} 2")
                        chunks.append(f"  ALU v{5 + (k % 2)} v{k % 4} v4")
                    chunks.append("  WAITCNT 0 -1")
                    chunks.append("  EXIT")
                    chunks.append("ENDWAVE")
                chunks.append("ENDWG")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(chunks) + "\n")


def _write_regions_catalog(cat_dir: str) -> None:
    regions = [
        {"region_id": "weights_local", "base": 0x100000000, "size": 0x100000000, "domain": "local"},
        {"region_id": "symm_heap_xgmi", "base": 0x200000000, "size": 0x100000000, "domain": "xgmi"},
        {"region_id": "rdma_buf", "base": 0x300000000, "size": 0x080000000, "domain": "rdma"},
        {"region_id": "host_stage", "base": 0x400000000, "size": 0x040000000, "domain": "host"},
        {"region_id": "sharp_coll", "base": 0x500000000, "size": 0x020000000, "domain": "sharp"},
    ]
    os.makedirs(cat_dir, exist_ok=True)
    with open(os.path.join(cat_dir, "image_catalog.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": CATALOG_SCHEMA_V2, "gfx_arch": "gfx942", "memory_topology": {"regions": regions}}, f)
    with open(os.path.join(cat_dir, "kernel_store.json"), "w", encoding="utf-8") as f:
        json.dump({"entries": []}, f)


def bench_b3_multigpu_l1() -> Dict[str, Any]:
    """B3: Multi-GPU L1 Z2+Z3 thread scaling + unified 8-GPU multi-stream MoE lockstep."""
    if not os.path.isfile(SIM_BIN):
        return {"status": "skipped", "reason": "missing heterosim_cpu binary"}

    with tempfile.TemporaryDirectory(prefix="hsim_b3_l1_") as td:
        trace_path = os.path.join(td, "mem_2g_4x.htr")
        _write_mem_heavy_2gpu_4xcd_trace(trace_path)

        env = os.environ.copy()
        env["OMP_WAIT_POLICY"] = "PASSIVE"
        env["HSIM_DISABLE_SERVER"] = "1"

        def _run_cfg(label: str, extra_flags: List[str], threads: int) -> Tuple[float, float, Any]:
            cmd = [
                SIM_BIN,
                "--backend", "cpu",
                "--arch", "mi300x-hf",
                "--gpus", "2",
                "--xcds", "4",
                "--cus", "4",
                "--no-cal",
                "--fidelity", "cycle",
                "--threads", str(threads),
                "--trace", trace_path,
                *extra_flags,
            ]
            # 3-run median to reduce OS scheduling jitter
            wall_samples: List[float] = []
            eng_samples: List[float] = []
            last_metrics = None
            for _ in range(3):
                t0 = time.perf_counter()
                proc = runner.run_microarch_cmd(cmd, env=env)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if proc.returncode != 0:
                    raise RuntimeError(f"B3 {label} failed: {proc.stderr}\n{proc.stdout}")
                last_metrics = runner.parse_microarch_output(proc.stdout, "mi300x-hf", "cycle")
                wall_samples.append(wall_ms)
                eng_samples.append(float(last_metrics.host_engine_ms or wall_ms))
            wall_samples.sort()
            eng_samples.sort()
            return eng_samples[1], wall_samples[1], last_metrics

        ser_eng_ms, ser_wall_ms, m_ser = _run_cfg("serial_t1", ["--backend-serial"], 1)
        p2_eng_ms, p2_wall_ms, m_p2 = _run_cfg("par_t2", [], 2)
        p4_eng_ms, p4_wall_ms, m_p4 = _run_cfg("par_t4", [], 4)

        bit_exact_p2 = _compare_metrics(m_ser, m_p2) is None
        bit_exact_p4 = _compare_metrics(m_ser, m_p4) is None

        # Unified 8-GPU multi-stream MoE lockstep
        cat_dir = os.path.join(td, "cat_v2")
        _write_regions_catalog(cat_dir)
        ks = KernelStore.load(cat_dir, include_builtin=False)

        def _ep8_body(addr_base: str, repeats: int) -> str:
            blocks = []
            for g in range(8):
                blocks.append(
                    f"WG gpu={g} xcd={g} vgprs=64 sgprs=32 lds=16384\n"
                    "WAVE\n"
                    f"  LOOP {repeats} 256\n"
                    f"    LD {addr_base} 4 nt\n"
                    "    ALU 2 0 0\n"
                    "  ENDLOOP\n"
                    "  WAITCNT 0 -1\n"
                    "  EXIT\n"
                    "ENDWAVE\n"
                    "ENDWG"
                )
            return "\n".join(blocks)

        seg = {
            "schema": "hsim.stream_event_graph.v1",
            "streams": [
                {"name": "main", "priority": 0},
                {"name": "comm", "priority": -1},
                {"name": "alt_shared", "priority": 0},
            ],
            "nodes": [
                {"kernel_id": "k_dispatch", "stream": "comm", "role": "comm", "wait_events": [], "record_events": ["ev_disp"]},
                {"kernel_id": "k_shared", "stream": "alt_shared", "role": "compute", "wait_events": [], "record_events": ["ev_shared"]},
                {"kernel_id": "k_routed", "stream": "main", "role": "compute", "wait_events": ["ev_disp"], "record_events": ["ev_routed"]},
                {"kernel_id": "k_combine", "stream": "comm", "role": "comm", "wait_events": ["ev_routed", "ev_shared"], "record_events": []},
            ],
        }
        traces = {
            "k_dispatch": _ep8_body("0x200000000", 8),
            "k_shared": _ep8_body("0x100000000", 16),
            "k_routed": _ep8_body("0x100100000", 12),
            "k_combine": _ep8_body("0x200100000", 8),
        }
        try:
            ms_res = run_multistream_moe_layer_lockstep(
                seg,
                traces,
                arch="mi300x-hf",
                gpus=8,
                launch_cyc=0,
                memory_regions=ks.lookup_memory_regions(),
                kernel_store=ks,
                fidelity="cycle",
                timeout=120,
            )
        finally:
            runner.shutdown_server_pool()

        return {
            "status": "ok" if (bit_exact_p2 and bit_exact_p4 and ms_res["rc"] == 0 and int(ms_res["ev_timeouts"]) == 0) else "error",
            "z2_z3_2gpu_4xcd_mem_heavy": {
                "cycles": m_ser.cycles,
                "serial_t1_engine_ms": round(ser_eng_ms, 2),
                "par_t2_engine_ms": round(p2_eng_ms, 2),
                "par_t4_engine_ms": round(p4_eng_ms, 2),
                "speedup_t2": round(ser_eng_ms / max(1e-6, p2_eng_ms), 2),
                "speedup_t4": round(ser_eng_ms / max(1e-6, p4_eng_ms), 2),
                "serial_t1_wall_ms": round(ser_wall_ms, 2),
                "par_t2_wall_ms": round(p2_wall_ms, 2),
                "par_t4_wall_ms": round(p4_wall_ms, 2),
                "bit_exact_t2": bit_exact_p2,
                "bit_exact_t4": bit_exact_p4,
            },
            "multistream_8gpu_moe_lockstep": {
                "rc": ms_res["rc"],
                "total_cycles": int(ms_res["total_cycles"]),
                "concurrent_overlap_cycles": int(ms_res["concurrent_overlap_cycles"]),
                "ev_timeouts": int(ms_res["ev_timeouts"]),
                "streams_active": ms_res["streams_active"],
            },
        }


def _run_b4_concurrency(conc: int, num_requests: int, warmup_reqs: int, osl: int) -> Dict[str, Any]:
    bundle = build_framework_bundle(
        mode="fast",
        profile="inferencex_dsr1_mi300x_sglang_v0519",
        model="deepseek-r1-671b",
        gpu="mi300x",
        parallel="ep8",
        precision="fp8",
        kv_dtype="fp8",
    )
    prof = dict(bundle.framework_profile)
    oracle_base = create_operator_oracle(mode="fast")
    oracle_sur = create_operator_oracle(mode="fast")
    gpu_base = oracle_base.get_gpu_config(bundle.gpu, eff_gpus=8)
    gpu_sur = oracle_sur.get_gpu_config(bundle.gpu, eff_gpus=8)
    gpu_base["num_gpus"] = 8
    gpu_sur["num_gpus"] = 8

    so_base = HeteroSimStepOracle(
        oracle_base, bundle.model_spec, gpu_base, prof, parallel="ep8", mtp_k=0,
        enable_l4_surrogate=False,
    )
    so_sur = HeteroSimStepOracle(
        oracle_sur, bundle.model_spec, gpu_sur, prof, parallel="ep8", mtp_k=0,
        enable_l4_surrogate=True,
        surrogate_audit_rate=0.05,
        surrogate_error_budget=0.01,
        surrogate_seed=42,
    )
    hbm_budget = {
        "dp_ranks": 1,
        "max_tokens_per_gpu": max(512000, conc * (128 + osl) * 2),
        "total_cluster_kv_tokens": max(512000, conc * (128 + osl) * 2),
    }

    des_base = SingleNodeServingDES(
        so_base, bundle.model_spec, gpu_base, prof, parallel="ep8", seed=42, hbm_budget=hbm_budget
    )
    des_sur = SingleNodeServingDES(
        so_sur, bundle.model_spec, gpu_sur, prof, parallel="ep8", seed=42, hbm_budget=hbm_budget
    )

    t0 = time.perf_counter()
    res_base = des_base.run(
        mode="closed-loop", concurrency=conc, num_requests=num_requests, isl=128, osl=osl, warmup_reqs=warmup_reqs
    )
    base_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_sur = des_sur.run(
        mode="closed-loop", concurrency=conc, num_requests=num_requests, isl=128, osl=osl, warmup_reqs=warmup_reqs
    )
    sur_s = time.perf_counter() - t1

    m3_entries = [
        d for d in res_sur.get("execution_disclosures", [])
        if d.get("code") == CODE_L4_M3_PIECEWISE_SURROGATE
    ]
    q = m3_entries[0]["quantification"] if m3_entries else {}

    ttft_err = _rel_err_pct(float(res_sur["ttft_p50_ms"]), float(res_base["ttft_p50_ms"]))
    tpot_err = _rel_err_pct(float(res_sur["itl_mean_ms"]), float(res_base["itl_mean_ms"]))
    out_tput_err = _rel_err_pct(float(res_sur["out_tok_s_gpu"]), float(res_base["out_tok_s_gpu"]))
    tot_tput_err = _rel_err_pct(float(res_sur["tot_tok_s_gpu"]), float(res_base["tot_tok_s_gpu"]))

    return {
        "concurrency": conc,
        "num_requests": num_requests,
        "osl": osl,
        "ttft_p50_err_pct": round(ttft_err, 4),
        "tpot_mean_err_pct": round(tpot_err, 4),
        "out_tput_err_pct": round(out_tput_err, 4),
        "tot_tput_err_pct": round(tot_tput_err, 4),
        "hit_rate_pct": round(float(q.get("hit_rate_pct", 0.0)), 2),
        "surrogate_hits": int(q.get("surrogate_hits", 0)),
        "total_queries": int(q.get("total_queries", 0)),
        "audits": int(q.get("audit_count", 0)),
        "audit_p95_err_pct": round(float(q.get("audit_p95_err_pct", 0.0)), 4),
        "audit_max_err_pct": round(float(q.get("audit_max_err_pct", 0.0)), 4),
        "fallbacks": int(q.get("auto_fallback_count", 0)),
        "base_s": round(base_s, 4),
        "sur_s": round(sur_s, 4),
        "speedup": round(base_s / max(1e-6, sur_s), 2),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }


def bench_b4_ep8_des(quick: bool = False) -> Dict[str, Any]:
    """B4: 8-GPU EP8 high-concurrency DES (C=1024, and C=4096 when not --quick)."""
    cases: List[Dict[str, Any]] = []
    cases.append(_run_b4_concurrency(conc=1024, num_requests=1280, warmup_reqs=128, osl=32))
    if not quick:
        cases.append(_run_b4_concurrency(conc=4096, num_requests=4352, warmup_reqs=256, osl=16))
    ok = all(
        c["ttft_p50_err_pct"] <= 1.0
        and c["tpot_mean_err_pct"] <= 1.0
        and c["out_tput_err_pct"] <= 1.0
        and c["tot_tput_err_pct"] <= 1.0
        for c in cases
    )
    return {"status": "ok" if ok else "error", "cases": cases}


def bench_b5_sqlite_wal_cache() -> Dict[str, Any]:
    """B5: Persistent SQLite WAL cache miss vs L2 hit latency and bit-exact parity."""
    if not os.path.isfile(SIM_BIN):
        return {"status": "skipped", "reason": "missing heterosim_cpu binary"}

    with tempfile.TemporaryDirectory(prefix="hsim_b5_wal_") as td:
        cache_dir = os.path.join(td, "wal_cache")
        traces: List[str] = []
        for i in range(5):
            tp = os.path.join(td, f"job_{i}.htr")
            with open(tp, "w", encoding="utf-8") as f:
                f.write(
                    f"HEADER schema_ver=2 arch=mi300x grid=1 block=64 k_tile_scale=1.0 name=b5_{i}\n"
                    "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                    "  WAVE\n"
                    f"    LOOP {4 + i} 128\n"
                    f"      LD 0x{0x10000000 + i * 0x10000:x} 4 nt\n"
                    "      WAITCNT 0 -1\n"
                    "      ALU 2 1 0\n"
                    f"      ST 0x{0x11000000 + i * 0x10000:x} 4 wb\n"
                    "    ENDLOOP\n"
                    "    WAITCNT 0 -1\n"
                    "    EXIT\n"
                    "  ENDWAVE\n"
                    "ENDWG\n"
                )
            traces.append(tp)

        prev_dir = os.environ.get("HSIM_PERSISTENT_CACHE_DIR")
        os.environ["HSIM_PERSISTENT_CACHE_DIR"] = cache_dir
        pcache_a = None
        pcache_b = None
        cache_a = None
        cache_b = None
        try:
            pcache_a = PersistentSimCache(cache_dir=cache_dir)
            cache_a = KernelSimCache(fidelity="cycle", threads=2, persistent_cache=pcache_a)

            miss_results = []
            t0 = time.perf_counter()
            for idx, tp in enumerate(traces):
                miss_results.append(
                    cache_a.run_htr("mi300x-hf", tp, cache_key=("b5_wal", idx), cache_htrb=False)
                )
            miss_total_ms = (time.perf_counter() - t0) * 1000.0
            stats_a = pcache_a.stats()

            # Fresh KernelSimCache + fresh PersistentSimCache instance simulating new process L2 hit
            pcache_b = PersistentSimCache(cache_dir=cache_dir)
            cache_b = KernelSimCache(fidelity="cycle", threads=2, persistent_cache=pcache_b)

            hit_results = []
            t1 = time.perf_counter()
            for idx, tp in enumerate(traces):
                hit_results.append(
                    cache_b.run_htr("mi300x-hf", tp, cache_key=("b5_wal", idx), cache_htrb=False)
                )
            hit_total_ms = (time.perf_counter() - t1) * 1000.0
            stats_b = pcache_b.stats()
        finally:
            if cache_a is not None:
                cache_a.close()
            if cache_b is not None:
                cache_b.close()
            if pcache_a is not None:
                pcache_a.close()
            if pcache_b is not None:
                pcache_b.close()
            runner.shutdown_server_pool()
            if prev_dir is None:
                os.environ.pop("HSIM_PERSISTENT_CACHE_DIR", None)
            else:
                os.environ["HSIM_PERSISTENT_CACHE_DIR"] = prev_dir

        bit_exact = miss_results == hit_results
        n_jobs = len(traces)
        return {
            "status": "ok" if (bit_exact and stats_b["hits"] >= n_jobs) else "error",
            "jobs": n_jobs,
            "bit_exact": bit_exact,
            "miss_total_ms": round(miss_total_ms, 2),
            "hit_total_ms": round(hit_total_ms, 3),
            "miss_per_job_ms": round(miss_total_ms / n_jobs, 2),
            "hit_per_job_ms": round(hit_total_ms / n_jobs, 3),
            "speedup": round(miss_total_ms / max(1e-6, hit_total_ms), 2),
            "l2_puts": int(stats_a.get("puts", 0)),
            "l2_hits": int(stats_b.get("hits", 0)),
            "db_bytes": int(stats_b.get("db_bytes", 0)),
        }


def _print_summary(report: Dict[str, Any]) -> None:
    print("=== HeteroSim E2E Accuracy & Speed Benchmark ===")
    print(f"mode={'quick' if report['quick'] else 'full'} | total_wall_s={report['total_wall_s']:.2f}s")

    b1 = report["B1_real_catalog_v2"]
    print("\n[B1] Real SGLang image_catalog v2 coverage:")
    if b1["status"] == "ok":
        seg = b1["stream_event_graph"]
        gm = b1["kernel_geometry_v2"]
        mp = b1["memory_patterns"]
        print(
            f"  status=ok schema={b1['schema']} upgrade_s={b1['upgrade_s']:.3f}s "
            f"load_s={b1['load_s']:.3f}s size={b1['catalog_json_mb']:.2f}MB"
        )
        print(
            f"  store_entries={b1['store_entries']} regions={b1['regions']} domains={b1['domains']} "
            f"capture_buckets={b1['capture_buckets']} jit_inventory={b1['jit_inventory']}"
        )
        print(
            f"  stream_event_graph: streams={seg['streams']} nodes={seg['nodes']} dag_acyclic={seg['dag_acyclic']}"
        )
        print(
            f"  kernel_geometry_v2: count={gm['count']} waves>0={gm['waves_pos']} "
            f"agpr>0={gm['agpr_gt_0']} private_bytes>0={gm['private_bytes_gt_0']}"
        )
        print(
            f"  memory_patterns: count={mp['count']} preshuffle={mp['preshuffle']} "
            f"gather_or_moe={mp['gather_or_moe']} kv_or_mla={mp['kv_or_mla']}"
        )
    else:
        print(f"  status={b1['status']} ({b1.get('reason', b1.get('stderr_tail', ''))})")

    b2 = report["B2_l2_10job_batch"]
    print("\n[B2] L2 10-job batch (cold vs --server single vs Batch RPC):")
    if b2["status"] != "skipped":
        print(
            f"  status={b2['status']} bit_exact={b2['bit_exact']} | "
            f"cold={b2['cold_ms']:.1f}ms | single_warm={b2['server_single_warm_ms']:.1f}ms "
            f"({b2['speedup_single_warm_vs_cold']:.2f}x) | batch_warm={b2['batch_rpc_warm_ms']:.1f}ms "
            f"({b2['speedup_batch_warm_vs_cold']:.2f}x vs cold, "
            f"{b2['speedup_batch_warm_vs_single_warm']:.2f}x vs single)"
        )
    else:
        print(f"  status=skipped ({b2.get('reason', '')})")

    b3 = report["B3_multigpu_l1"]
    print("\n[B3] Multi-GPU L1 (Z2+Z3 scaling + 8-GPU multi-stream MoE lockstep):")
    if b3["status"] != "skipped":
        z = b3["z2_z3_2gpu_4xcd_mem_heavy"]
        ms = b3["multistream_8gpu_moe_lockstep"]
        print(
            f"  2GPUx4XCD mem-heavy (cycles={z['cycles']}): "
            f"serial_t1={z['serial_t1_engine_ms']:.2f}ms (wall {z['serial_t1_wall_ms']:.2f}ms) | "
            f"par_t2={z['par_t2_engine_ms']:.2f}ms ({z['speedup_t2']:.2f}x, wall {z['par_t2_wall_ms']:.2f}ms, exact={z['bit_exact_t2']}) | "
            f"par_t4={z['par_t4_engine_ms']:.2f}ms ({z['speedup_t4']:.2f}x, wall {z['par_t4_wall_ms']:.2f}ms, exact={z['bit_exact_t4']})"
        )
        print(
            f"  8-GPU multi-stream MoE lockstep: rc={ms['rc']} total_cycles={ms['total_cycles']} "
            f"concurrent_overlap_cycles={ms['concurrent_overlap_cycles']} "
            f"ev_timeouts={ms['ev_timeouts']} streams={ms['streams_active']}"
        )
    else:
        print(f"  status=skipped ({b3.get('reason', '')})")

    b4 = report["B4_ep8_des_m3"]
    print("\n[B4] 8-GPU EP8 High-Concurrency DES (Layer 1 exact vs Layer 2 M3 surrogate):")
    for c in b4["cases"]:
        print(
            f"  C={c['concurrency']} (reqs={c['num_requests']}, osl={c['osl']}): "
            f"TTFT_P50_err={c['ttft_p50_err_pct']:.4f}% TPOT_err={c['tpot_mean_err_pct']:.4f}% "
            f"Tput_out/tot_err={c['out_tput_err_pct']:.4f}%/{c['tot_tput_err_pct']:.4f}% | "
            f"hit_rate={c['hit_rate_pct']:.2f}% ({c['surrogate_hits']}/{c['total_queries']}) "
            f"audits={c['audits']} p95={c['audit_p95_err_pct']:.4f}% fallbacks={c['fallbacks']} | "
            f"base={c['base_s']:.4f}s sur={c['sur_s']:.4f}s ({c['speedup']:.2f}x) "
            f"peak_rss={c['peak_rss_mb']:.1f}MB"
        )

    b5 = report["B5_sqlite_wal_cache"]
    print("\n[B5] Persistent SQLite WAL cache (miss vs L2 hit):")
    if b5["status"] != "skipped":
        print(
            f"  status={b5['status']} bit_exact={b5['bit_exact']} jobs={b5['jobs']} "
            f"miss={b5['miss_total_ms']:.2f}ms ({b5['miss_per_job_ms']:.2f}ms/job) | "
            f"hit={b5['hit_total_ms']:.3f}ms ({b5['hit_per_job_ms']:.3f}ms/job) "
            f"speedup={b5['speedup']:.1f}x l2_hits={b5['l2_hits']} db_bytes={b5['db_bytes']}"
        )
    else:
        print(f"  status=skipped ({b5.get('reason', '')})")


def main() -> int:
    parser = argparse.ArgumentParser(description="HeteroSim end-to-end accuracy and speed benchmark.")
    parser.add_argument("--quick", action="store_true", help="Skip C=4096 DES case for fast smoke verification.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    try:
        b1 = bench_b1_real_catalog_v2()
        b2 = bench_b2_l2_batch_rpc()
        b3 = bench_b3_multigpu_l1()
        b4 = bench_b4_ep8_des(quick=args.quick)
        b5 = bench_b5_sqlite_wal_cache()
    finally:
        runner.shutdown_server_pool()

    report = {
        "quick": bool(args.quick),
        "total_wall_s": round(time.perf_counter() - t_start, 3),
        "B1_real_catalog_v2": b1,
        "B2_l2_10job_batch": b2,
        "B3_multigpu_l1": b3,
        "B4_ep8_des_m3": b4,
        "B5_sqlite_wal_cache": b5,
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_summary(report)

    statuses = [
        b1["status"],
        b2["status"],
        b3["status"],
        b4["status"],
        b5["status"],
    ]
    return 0 if all(s in ("ok", "skipped") for s in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
