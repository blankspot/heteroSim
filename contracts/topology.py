"""
contracts/topology.py — Published CDNA3/CDNA4 physical parameters and die-aware
`SystemTopology` builders (MI300X / MI325X / MI350X / MI355X).

Physical sources (queried 2026-12-16):
  - AMD Instinct MI300X datasheet / platform page:
      8 XCD + 4 IOD chiplets, 304 CUs, 192 GB HBM3, 5.3 TB/s, 256 MB Infinity Cache,
      CDNA3 2.1 GHz, 750 W TBP; xGMI3 / fabric wire parameters aligned with repo
      `hsim_arch.h` (64 GB/s raw per directed link, 7 peers per GPU, 128/170 wire eff).
  - AMD Instinct MI350/MI355X datasheet / platform page:
      8 XCD + 2 IOD chiplets, 256 CUs, 288 GB HBM3E, 8.0 TB/s, 2.3 TB / 64 TB/s platform,
      peak 153 GB/s Infinity Fabric link (76.8 GB/s unidirectional), 800G-class NIC/rail
      (100 GB/s raw, 0.88 wire eff), 1400 W liquid-cooled MI355X.
  - MI325X: CDNA3 304 CUs, 256 GB HBM3E 6.0 TB/s, 1000 W.
Parameters not covered by public datasheets (SDF width, IOD hop, credit windows, switch
latency) are anchored to existing `modules/microarch/src/hsim_arch.h` / `fast_oracle.py`
and labelled in the preset metadata so they can be re-calibrated independently.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional

from .system import DieSpec, LinkSpec, SystemTopology

GPU_ARCH_SPECS: Dict[str, Dict[str, Any]] = {
    "mi300x": {
        "gfx_arch": "gfx942",
        "cdna_gen": 3,
        "xcds": 8,
        "iods": 4,
        "xcds_per_iod": 2,
        "cus": 304,
        "cu_per_xcd": 38,
        "clock_ghz": 2.10,
        "l2_mb_per_xcd": 4.0,
        "l2_slices_per_xcd": 16,
        "mall_mb": 256.0,
        "l2_bw_gbps": 34406.0,
        "mall_bw_gbps": 17203.0,
        "hbm_gen": "HBM3",
        "hbm_gb": 192.0,
        "hbm_stacks": 8,
        "hbm_channels": 128,
        "hbm_peak_gbps": 5300.0,
        "hbm_stream_eff": 0.85,
        "hbm_lat_ns": 360.0,
        "sdf_lanes": 4,
        "iod_hop_lat_us": 0.026,          # 55 clk @ 2.1 GHz
        "xgmi_links_per_gpu": 7,
        "xgmi_raw_gbs": 64.0,             # 64 GB/s per directed link
        "xgmi_wire_eff": 128.0 / 170.0,   # 128B payload + 32B IF hdr/CRC + RS-FEC
        "xgmi_prop_us": 0.45,
        "xgmi_credit_bytes": 65536,       # 512 x 128B credit window
        "nics_per_gpu": 1,
        "nic_raw_gbs": 50.0,              # 400G RoCEv2 / NDR IB (50 GB/s)
        "nic_wire_eff": 0.88,
        "nic_hop_lat_us": 1.4,            # NIC + leaf switch one-way (excl. PCIe)
        "nic_mtu_bytes": 4096,
        "nic_credit_bytes": 1 << 20,
        "pcie_gbps": 64.0,                # PCIe Gen5 x16 ~128 GB/s bidir -> 64 GB/s/dir
        "pcie_lat_us": 0.8,
        "pcie_wire_eff": 0.92,
        "switch_lat_us": 0.8,
        "tdp_w": 750.0,
        "compute_peak_tflops": {
            "bf16": 1307.4, "fp16": 1307.4, "fp8": 2614.9, "int8": 2614.9,
            "fp6": 1307.4, "fp4": 1307.4, "tf32": 653.7, "fp32": 163.4, "fp64": 81.7,
        },
        "source": (
            "AMD Instinct MI300X product/platform pages (8 XCD + 4 IOD, 192GB HBM3, 5.3TB/s, "
            "256MB Infinity Cache, 304 CU, 2.1GHz); fabric params aligned to hsim_arch.h"
        ),
    },
    "mi325x": {
        "gfx_arch": "gfx942",
        "cdna_gen": 3,
        "xcds": 8,
        "iods": 4,
        "xcds_per_iod": 2,
        "cus": 304,
        "cu_per_xcd": 38,
        "clock_ghz": 2.10,
        "l2_mb_per_xcd": 4.0,
        "l2_slices_per_xcd": 16,
        "mall_mb": 256.0,
        "l2_bw_gbps": 34406.0,
        "mall_bw_gbps": 17203.0,
        "hbm_gen": "HBM3E",
        "hbm_gb": 256.0,
        "hbm_stacks": 8,
        "hbm_channels": 128,
        "hbm_peak_gbps": 6000.0,
        "hbm_stream_eff": 0.85,
        "hbm_lat_ns": 350.0,
        "sdf_lanes": 4,
        "iod_hop_lat_us": 0.026,
        "xgmi_links_per_gpu": 7,
        "xgmi_raw_gbs": 64.0,
        "xgmi_wire_eff": 128.0 / 170.0,
        "xgmi_prop_us": 0.45,
        "xgmi_credit_bytes": 65536,
        "nics_per_gpu": 1,
        "nic_raw_gbs": 50.0,
        "nic_wire_eff": 0.88,
        "nic_hop_lat_us": 1.4,
        "nic_mtu_bytes": 4096,
        "nic_credit_bytes": 1 << 20,
        "pcie_gbps": 64.0,
        "pcie_lat_us": 0.8,
        "pcie_wire_eff": 0.92,
        "switch_lat_us": 0.8,
        "tdp_w": 1000.0,
        "compute_peak_tflops": {
            "bf16": 1307.4, "fp16": 1307.4, "fp8": 2614.9, "int8": 2614.9,
            "fp6": 1307.4, "fp4": 1307.4, "tf32": 653.7, "fp32": 163.4, "fp64": 81.7,
        },
        "source": "AMD Instinct MI325X (CDNA3, 256GB HBM3E 6.0TB/s, 1000W); fabric aligned to hsim_arch.h",
    },
    "mi350x": {
        "gfx_arch": "gfx950",
        "cdna_gen": 4,
        "xcds": 8,
        "iods": 2,
        "xcds_per_iod": 4,
        "cus": 256,
        "cu_per_xcd": 32,
        "clock_ghz": 2.20,
        "l2_mb_per_xcd": 4.0,
        "l2_slices_per_xcd": 16,
        "mall_mb": 256.0,
        "l2_bw_gbps": 36045.0,
        "mall_bw_gbps": 18022.0,
        "hbm_gen": "HBM3E",
        "hbm_gb": 288.0,
        "hbm_stacks": 8,
        "hbm_channels": 128,
        "hbm_peak_gbps": 8000.0,
        "hbm_stream_eff": 0.85,
        "hbm_lat_ns": 340.0,
        "sdf_lanes": 8,
        "iod_hop_lat_us": 0.022,          # 48 clk @ 2.2 GHz
        "xgmi_links_per_gpu": 7,
        "xgmi_raw_gbs": 76.8,
        "xgmi_wire_eff": 128.0 / 170.0,
        "xgmi_prop_us": 0.45,
        "xgmi_credit_bytes": 65536,
        "nics_per_gpu": 1,
        "nic_raw_gbs": 100.0,             # 800G-class RoCEv2/XDR class (100 GB/s)
        "nic_wire_eff": 0.88,
        "nic_hop_lat_us": 1.2,
        "nic_mtu_bytes": 4096,
        "nic_credit_bytes": 1 << 20,
        "pcie_gbps": 64.0,
        "pcie_lat_us": 0.8,
        "pcie_wire_eff": 0.92,
        "switch_lat_us": 0.7,
        "tdp_w": 1000.0,
        "compute_peak_tflops": {
            "bf16": 2306.9, "fp16": 2306.9, "fp8": 4613.7, "int8": 4613.7,
            "fp6": 9227.5, "fp4": 9227.5, "tf32": 1153.4, "fp32": 157.3, "fp64": 78.6,
        },
        "source": "AMD Instinct MI350X (CDNA4, 288GB HBM3E 8.0TB/s, 1000W, 2.2GHz); fabric aligned to hsim_arch.h",
    },
    "mi355x": {
        "gfx_arch": "gfx950",
        "cdna_gen": 4,
        "xcds": 8,
        "iods": 2,
        "xcds_per_iod": 4,
        "cus": 256,
        "cu_per_xcd": 32,
        "clock_ghz": 2.40,
        "l2_mb_per_xcd": 4.0,
        "l2_slices_per_xcd": 16,
        "mall_mb": 256.0,
        "l2_bw_gbps": 39322.0,
        "mall_bw_gbps": 19661.0,
        "hbm_gen": "HBM3E",
        "hbm_gb": 288.0,
        "hbm_stacks": 8,
        "hbm_channels": 128,
        "hbm_peak_gbps": 8000.0,
        "hbm_stream_eff": 0.85,
        "hbm_lat_ns": 330.0,
        "sdf_lanes": 8,
        "iod_hop_lat_us": 0.020,          # 48 clk @ 2.4 GHz
        "xgmi_links_per_gpu": 7,
        "xgmi_raw_gbs": 76.8,             # 153 GB/s peak link (bidirectional)
        "xgmi_wire_eff": 128.0 / 170.0,
        "xgmi_prop_us": 0.45,
        "xgmi_credit_bytes": 65536,
        "nics_per_gpu": 1,
        "nic_raw_gbs": 100.0,             # 800G-class NIC per GPU (100 GB/s)
        "nic_wire_eff": 0.88,
        "nic_hop_lat_us": 1.2,
        "nic_mtu_bytes": 4096,
        "nic_credit_bytes": 1 << 20,
        "pcie_gbps": 64.0,
        "pcie_lat_us": 0.8,
        "pcie_wire_eff": 0.92,
        "switch_lat_us": 0.7,
        "tdp_w": 1400.0,
        "compute_peak_tflops": {
            "bf16": 2516.6, "fp16": 2516.6, "fp8": 5033.2, "int8": 5033.2,
            "fp6": 10066.3, "fp4": 10066.3, "tf32": 1258.3, "fp32": 171.6, "fp64": 85.8,
        },
        "source": "AMD Instinct MI355X product/platform pages (8 XCD + 2 IOD, 288GB HBM3E 8.0TB/s, 153GB/s IF link); fabric aligned to hsim_arch.h",
    },
}


_IO_CAL_CACHE: Dict[tuple, Dict[str, Any]] = {}

# Arch keys that calibration_io.json may override (kept explicit for auditability).
IO_CAL_OVERRIDABLE_KEYS = (
    "sdf_lanes", "sdf_wire_eff", "sdf_bandwidth_gbps", "sdf_credit_bytes", "iod_hop_lat_us",
    "xgmi_raw_gbs", "xgmi_wire_eff", "xgmi_prop_us", "xgmi_credit_bytes",
    "nic_raw_gbs", "nic_wire_eff", "nic_hop_lat_us", "nic_mtu_bytes", "nic_credit_bytes",
    "pcie_gbps", "pcie_lat_us", "pcie_wire_eff", "switch_lat_us",
    "hbm_stream_eff", "hbm_lat_ns", "l2_bw_gbps",
)


def default_io_cal_path() -> str:
    env = os.environ.get("HSIM_IO_CAL_FILE", "").strip()
    if env:
        return os.path.abspath(env)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.join(repo_root, "modules", "microarch", "config", "calibration_io.json")


def load_io_calibration(path: Optional[str] = None, enabled: bool = True) -> Dict[str, Any]:
    """Load and validate `calibration_io.json` (independent IO/fabric calibration).

    Returns a dict with `enabled`, `arch`, `defaults` (coherence/DCQCN), `provenance`
    and a `_meta` block carrying the resolved path and SHA-256 digest.  An explicitly
    supplied missing/invalid file raises; a missing default installation file degrades
    to built-in architecture values with `_meta.status == "missing_default"`.
    """
    if not enabled:
        return {
            "enabled": False, "arch": {}, "defaults": {}, "provenance": {},
            "_meta": {"status": "disabled", "path": "", "sha256": ""},
        }
    explicit = bool(path)
    resolved = os.path.abspath(path) if path else default_io_cal_path()
    if not os.path.isfile(resolved):
        if explicit:
            raise FileNotFoundError(f"calibration_io file not found: {resolved}")
        return {
            "enabled": False, "arch": {}, "defaults": {}, "provenance": {},
            "_meta": {"status": "missing_default", "path": resolved, "sha256": ""},
        }
    with open(resolved, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    cache_key = (resolved, digest)
    if cache_key in _IO_CAL_CACHE:
        return _IO_CAL_CACHE[cache_key]
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"calibration_io {resolved}: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"calibration_io {resolved}: top-level value must be an object")
    arch_tbl = data.get("arch", {})
    if not isinstance(arch_tbl, dict):
        raise ValueError(f"calibration_io {resolved}: 'arch' must be an object")
    defaults = data.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError(f"calibration_io {resolved}: 'defaults' must be an object")
    for arch_key, ov in arch_tbl.items():
        if arch_key not in GPU_ARCH_SPECS:
            raise ValueError(f"calibration_io {resolved}: unknown arch {arch_key!r}")
        if not isinstance(ov, dict):
            raise ValueError(f"calibration_io {resolved}: arch.{arch_key} must be an object")
        for k, v in ov.items():
            if k not in IO_CAL_OVERRIDABLE_KEYS:
                raise ValueError(f"calibration_io {resolved}: unsupported override arch.{arch_key}.{k}")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ValueError(f"calibration_io {resolved}: arch.{arch_key}.{k} must be a positive number")
    out = {
        "enabled": 1 if data.get("enabled", 1) else 0,
        "arch": arch_tbl,
        "defaults": defaults,
        "provenance": data.get("provenance", {}) if isinstance(data.get("provenance"), dict) else {},
        "_meta": {"status": "loaded", "path": resolved, "sha256": digest},
    }
    _IO_CAL_CACHE[cache_key] = out
    return out


def _calibrated_spec(key: str, io_cal: Optional[Dict[str, Any]]) -> tuple:
    spec = dict(GPU_ARCH_SPECS[key])
    applied: List[str] = []
    if io_cal and io_cal.get("enabled", 0):
        for k, v in (io_cal.get("arch", {}).get(key, {}) or {}).items():
            spec[k] = v
            applied.append(k)
    return spec, applied


def get_arch_spec(arch: str, io_cal_path: Optional[str] = None, no_io_cal: bool = False) -> Dict[str, Any]:
    key = str(arch or "").strip().lower()
    if key not in GPU_ARCH_SPECS:
        raise ValueError(f"Unknown GPU arch {arch!r}; expected one of {sorted(GPU_ARCH_SPECS)}")
    cal = load_io_calibration(io_cal_path, enabled=not no_io_cal)
    spec, _ = _calibrated_spec(key, cal)
    return spec


def set_link_failures(topology: SystemTopology, link_ids, clear: bool = False) -> SystemTopology:
    """Mark fabric links as failed/down (or restore them) for failure-degradation studies.

    `_RouteCache` skips failed links and performs adaptive rail fallback on the remaining
    healthy paths.  Link IDs are the `LinkSpec.id` values (e.g. `rdma-nic-gpu0-r0-leaf0`).
    """
    cur = set((topology.metadata or {}).get("failed_links", []) or [])
    if clear:
        cur.clear()
    for lid in link_ids or []:
        cur.add(str(lid))
    topology.metadata = dict(topology.metadata or {})
    topology.metadata["failed_links"] = sorted(cur)
    for ln in topology.links:
        if ln.id in cur:
            ln.metadata = dict(ln.metadata or {})
            ln.metadata["failed"] = True
        elif clear:
            ln.metadata = dict(ln.metadata or {})
            ln.metadata.pop("failed", None)
    return topology


def build_system_topology(
    arch: str = "mi300x",
    gpus: int = 8,
    nodes: Optional[int] = None,
    gpus_per_node: int = 8,
    nics_per_gpu: Optional[int] = None,
    rail_nic_gbps: Optional[float] = None,
    include_scale_out: bool = True,
    io_cal_path: Optional[str] = None,
    no_io_cal: bool = False,
) -> SystemTopology:
    """Build a die-aware topology for `arch` with intra-package / xGMI / RDMA-rail links.

    IO/fabric parameters are calibrated through `modules/microarch/config/calibration_io.json`
    unless `no_io_cal=True` or `io_cal_path` points at an alternative file.
    """
    key = str(arch or "").strip().lower()
    if key not in GPU_ARCH_SPECS:
        raise ValueError(f"Unknown GPU arch {arch!r}; expected one of {sorted(GPU_ARCH_SPECS)}")
    io_cal = load_io_calibration(io_cal_path, enabled=not no_io_cal)
    spec, cal_applied = _calibrated_spec(key, io_cal)
    gpus = int(gpus)
    if gpus < 1:
        raise ValueError("gpus must be >= 1")
    gpn = int(gpus_per_node)
    if gpn < 1 or gpn > 8:
        raise ValueError("gpus_per_node must be in 1..8 (UBB 8-GPU OAM full mesh)")
    nodes = int(nodes) if nodes else int(math.ceil(gpus / float(gpn)))
    if nodes < 1 or nodes * gpn < gpus:
        nodes = int(math.ceil(gpus / float(gpn)))
    xcds = int(spec["xcds"])
    iods = int(spec["iods"])
    cus_per_xcd = int(spec["cu_per_xcd"])
    xcds_per_iod = int(spec["xcds_per_iod"])
    clock = float(spec["clock_ghz"])
    if "sdf_bandwidth_gbps" in spec:
        sdf_bw = float(spec["sdf_bandwidth_gbps"])
    else:
        sdf_bw = float(spec["sdf_lanes"]) * 128.0 * clock * float(spec.get("sdf_wire_eff", 1.0))
    nics = int(nics_per_gpu if nics_per_gpu is not None else spec["nics_per_gpu"])
    nics = max(1, min(8, nics))
    nic_raw = float(rail_nic_gbps if rail_nic_gbps is not None else spec["nic_raw_gbs"])
    nic_wire_eff = float(spec["nic_wire_eff"])

    dies: List[DieSpec] = []
    links: List[LinkSpec] = []

    for g in range(gpus):
        node_id = g // gpn
        pkg = f"node{node_id}-gpu{g}"
        for i in range(xcds):
            dies.append(DieSpec(
                id=f"gpu{g}-xcd{i}", kind="xcd", gpu_index=g, node_id=node_id, package_id=pkg,
                cus=cus_per_xcd, l2_slices=int(spec["l2_slices_per_xcd"]), clock_ghz=clock,
                metadata={"l2_mb": float(spec["l2_mb_per_xcd"]), "sdf_lanes": int(spec["sdf_lanes"])},
            ))
        for j in range(iods):
            dies.append(DieSpec(
                id=f"gpu{g}-iod{j}", kind="iod", gpu_index=g, node_id=node_id, package_id=pkg,
                hbm_stacks=max(1, int(spec["hbm_stacks"]) // iods),
                hbm_channels=max(1, int(spec["hbm_channels"]) // iods),
                memory_gb=float(spec["hbm_gb"]) / float(iods),
                clock_ghz=clock,
                metadata={"iod_index": j, "hbm_gen": spec["hbm_gen"]},
            ))
        for r in range(nics):
            dies.append(DieSpec(
                id=f"gpu{g}-nic{r}", kind="nic", gpu_index=g, node_id=node_id, package_id=pkg,
                clock_ghz=clock,
                metadata={
                    "rail": r, "raw_gbps": nic_raw, "wire_eff": nic_wire_eff,
                    "mtu_bytes": int(spec["nic_mtu_bytes"]), "protocol": "rocev2",
                },
            ))
        # XCD <-> home IOD die links (SDF)
        for i in range(xcds):
            home_iod = min(iods - 1, i // xcds_per_iod)
            links.append(LinkSpec(
                id=f"die-gpu{g}-xcd{i}-iod{home_iod}",
                src=f"gpu{g}-xcd{i}", dst=f"gpu{g}-iod{home_iod}", kind="die",
                bandwidth_gbps=sdf_bw, latency_us=float(spec["iod_hop_lat_us"]),
                wire_efficiency=1.0, mtu_bytes=128,
                credit_bytes=int(spec.get("sdf_credit_bytes", 262144)),
                bidirectional=True, protocol="sdf",
                metadata={"sdf_lanes": int(spec["sdf_lanes"])},
            ))
        # IOD <-> NIC PCIe links
        for r in range(nics):
            links.append(LinkSpec(
                id=f"pcie-gpu{g}-nic{r}", src=f"gpu{g}-iod0", dst=f"gpu{g}-nic{r}", kind="pcie",
                bandwidth_gbps=float(spec["pcie_gbps"]), latency_us=float(spec["pcie_lat_us"]),
                wire_efficiency=float(spec["pcie_wire_eff"]), mtu_bytes=4096,
                credit_bytes=512 * 1024, bidirectional=True, protocol="pcie",
            ))

    # Intra-node full-mesh xGMI between GPUs of the same node (7 peers per GPU for 8-GPU UBB)
    for n in range(nodes):
        g0 = n * gpn
        gs = [g for g in range(g0, min(gpus, g0 + gpn))]
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a, b = gs[i], gs[j]
                links.append(LinkSpec(
                    id=f"xgmi-n{n}-g{a}-g{b}",
                    src=f"gpu{a}-iod0", dst=f"gpu{b}-iod0", kind="xgmi",
                    bandwidth_gbps=float(spec["xgmi_raw_gbs"]),
                    latency_us=float(spec["xgmi_prop_us"]),
                    wire_efficiency=float(spec["xgmi_wire_eff"]),
                    mtu_bytes=128, credit_bytes=int(spec["xgmi_credit_bytes"]),
                    bidirectional=True, protocol="xgmi3",
                    metadata={"gpus_per_node": gpn},
                ))

    # Scale-out rail-optimized fat-tree: GPU NIC -> rail leaf -> (spine) -> rail leaf -> NIC
    if include_scale_out:
        leaves_per_rail = max(1, int(math.ceil(nodes / 8.0)))
        spines_per_rail = 2 if leaves_per_rail > 1 else 0
        for r in range(nics):
            for l in range(leaves_per_rail):
                dies.append(DieSpec(
                    id=f"leaf-r{r}-l{l}", kind="switch", gpu_index=-1, node_id=-1,
                    package_id="fabric", metadata={"tier": "leaf", "rail": r},
                ))
            if spines_per_rail:
                for sp in range(spines_per_rail):
                    dies.append(DieSpec(
                        id=f"spine-r{r}-s{sp}", kind="switch", gpu_index=-1, node_id=-1,
                        package_id="fabric", metadata={"tier": "spine", "rail": r},
                    ))
            for g in range(gpus):
                node_id = g // gpn
                leaf_l = min(leaves_per_rail - 1, node_id // 8)
                links.append(LinkSpec(
                    id=f"rdma-nic-gpu{g}-r{r}-leaf{leaf_l}",
                    src=f"gpu{g}-nic{r}", dst=f"leaf-r{r}-l{leaf_l}", kind="rdma",
                    bandwidth_gbps=nic_raw, latency_us=float(spec["nic_hop_lat_us"]),
                    wire_efficiency=nic_wire_eff, mtu_bytes=int(spec["nic_mtu_bytes"]),
                    credit_bytes=int(spec["nic_credit_bytes"]),
                    bidirectional=True, protocol="rocev2",
                    metadata={"rail": r, "node": node_id},
                ))
            if spines_per_rail:
                fd_agg = nic_raw * max(2.0, min(8.0, float(gpn)))
                for l in range(leaves_per_rail):
                    for sp in range(spines_per_rail):
                        links.append(LinkSpec(
                            id=f"rdma-leaf-r{r}-l{l}-spine{sp}",
                            src=f"leaf-r{r}-l{l}", dst=f"spine-r{r}-s{sp}", kind="rdma",
                            bandwidth_gbps=fd_agg, latency_us=float(spec["switch_lat_us"]),
                            wire_efficiency=nic_wire_eff, mtu_bytes=int(spec["nic_mtu_bytes"]),
                            credit_bytes=int(spec["nic_credit_bytes"]) * 4,
                            bidirectional=True, protocol="rocev2",
                            metadata={"rail": r, "tier": "spine"},
                        ))

    metadata = {
        "arch_spec": {
            "gfx_arch": spec["gfx_arch"], "cdna_gen": spec["cdna_gen"],
            "xcds": xcds, "iods": iods, "cus": int(spec["cus"]), "clock_ghz": clock,
            "tdp_w": float(spec["tdp_w"]),
            "hbm_gb": float(spec["hbm_gb"]), "hbm_peak_gbps": float(spec["hbm_peak_gbps"]),
            "hbm_stream_eff": float(spec["hbm_stream_eff"]), "hbm_lat_ns": float(spec["hbm_lat_ns"]),
            "l2_bw_gbps": float(spec["l2_bw_gbps"]), "mall_bw_gbps": float(spec["mall_bw_gbps"]),
            "l2_mb_per_xcd": float(spec["l2_mb_per_xcd"]), "mall_mb": float(spec["mall_mb"]),
            "xgmi_raw_gbs": float(spec["xgmi_raw_gbs"]),
            "xgmi_wire_eff": float(spec["xgmi_wire_eff"]),
            "xgmi_prop_us": float(spec["xgmi_prop_us"]),
            "xgmi_credit_bytes": int(spec["xgmi_credit_bytes"]),
            "sdf_lanes": int(spec["sdf_lanes"]),
            "sdf_wire_eff": float(spec.get("sdf_wire_eff", 1.0)),
            "sdf_bandwidth_gbps": sdf_bw,
            "iod_hop_lat_us": float(spec["iod_hop_lat_us"]),
            "nic_hop_lat_us": float(spec["nic_hop_lat_us"]),
            "nic_mtu_bytes": int(spec["nic_mtu_bytes"]),
            "nic_credit_bytes": int(spec["nic_credit_bytes"]),
            "pcie_gbps": float(spec["pcie_gbps"]),
            "pcie_lat_us": float(spec["pcie_lat_us"]),
            "pcie_wire_eff": float(spec["pcie_wire_eff"]),
            "switch_lat_us": float(spec["switch_lat_us"]),
            "compute_peak_tflops": dict(spec["compute_peak_tflops"]),
            "nics_per_gpu": nics, "nic_raw_gbs": nic_raw, "nic_wire_eff": nic_wire_eff,
            "source": spec["source"],
        },
        "io_calibration": {
            "enabled": bool(io_cal.get("enabled", 0)),
            "status": io_cal["_meta"]["status"],
            "path": io_cal["_meta"]["path"],
            "sha256": io_cal["_meta"]["sha256"],
            "arch_overrides": cal_applied,
            "coherence": dict((io_cal.get("defaults", {}) or {}).get("coherence", {}) or {}),
            "dcqcn": dict((io_cal.get("defaults", {}) or {}).get("dcqcn", {}) or {}),
            "sharp": dict((io_cal.get("defaults", {}) or {}).get("sharp", {}) or {}),
            "energy": dict((io_cal.get("defaults", {}) or {}).get("energy", {}) or {}),
            "provenance": dict(io_cal.get("provenance", {}) or {}),
        },
        "topology": {
            "name": f"{key}-{gpus}g-n{nodes}",
            "gpus": gpus, "nodes": nodes, "gpus_per_node": gpn,
            "scale_out": bool(include_scale_out),
            "rails": nics if include_scale_out else 0,
            "leaves_per_rail": max(1, int(math.ceil(nodes / 8.0))) if include_scale_out else 0,
        },
    }
    topo = SystemTopology(
        name=f"{key}-{gpus}g-n{nodes}",
        gpu_arch=key,
        gpus=gpus,
        nodes=nodes,
        gpus_per_node=gpn,
        dies=dies,
        links=links,
        metadata=metadata,
    )
    topo.validate()
    return topo


def build_scaleup_switch_topology(
    arch: str = "mi355x",
    gpus: int = 8,
    per_gpu_bw_gbps: float = 900.0,
    switch_lat_us: float = 0.725,
    credit_bytes: int = 1 << 20,
    mtu_bytes: int = 256,
    wire_efficiency: float = 0.90,
    io_cal_path: Optional[str] = None,
    no_io_cal: bool = False,
) -> SystemTopology:
    """Build a single-hop NVLink-class scale-up switch topology on the unified SystemTopology graph."""
    base = build_system_topology(
        arch=arch,
        gpus=gpus,
        gpus_per_node=min(8, max(1, int(gpus))),
        include_scale_out=False,
        io_cal_path=io_cal_path,
        no_io_cal=no_io_cal,
    )
    # Remove direct xGMI full-mesh links and replace with a single-hop scale-up switch die.
    kept_links = [ln for ln in base.links if ln.kind != "xgmi"]
    sw_id = "scaleup-sw0"
    dies = list(base.dies) + [
        DieSpec(
            id=sw_id,
            kind="switch",
            gpu_index=-1,
            node_id=0,
            package_id="scaleup-switch",
            clock_ghz=float((base.metadata.get("arch_spec") or {}).get("clock_ghz", 2.4)),
            metadata={"role": "scaleup_nvlink_switch", "gpus": int(gpus)},
        )
    ]
    for g in range(int(gpus)):
        kept_links.append(LinkSpec(
            id=f"sw-g{g}-{sw_id}",
            src=f"gpu{g}-iod0",
            dst=sw_id,
            kind="xgmi",
            bandwidth_gbps=float(per_gpu_bw_gbps),
            latency_us=float(switch_lat_us),
            wire_efficiency=float(wire_efficiency),
            mtu_bytes=int(mtu_bytes),
            credit_bytes=int(credit_bytes),
            bidirectional=True,
            protocol="xgmi3",
            metadata={"scaleup_switch": True},
        ))
    meta = dict(base.metadata or {})
    meta["topology"] = dict(meta.get("topology") or {})
    meta["topology"]["scaleup_switch"] = True
    meta["topology"]["name"] = f"{arch}-{gpus}g-switch"
    topo = SystemTopology(
        name=f"{arch}-{gpus}g-switch",
        gpu_arch=base.gpu_arch,
        gpus=base.gpus,
        nodes=1,
        gpus_per_node=base.gpus,
        dies=dies,
        links=kept_links,
        metadata=meta,
    )
    topo.validate()
    return topo


__all__ = [
    "GPU_ARCH_SPECS",
    "IO_CAL_OVERRIDABLE_KEYS",
    "default_io_cal_path",
    "load_io_calibration",
    "get_arch_spec",
    "set_link_failures",
    "build_system_topology",
    "build_scaleup_switch_topology",
]
