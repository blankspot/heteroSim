#!/usr/bin/env python3
"""tools/calibrate_io.py — import hardware microbenchmark measurements into calibration_io.json.

The tool is intentionally measurement-source driven: run the microbenchmarks in
`docs/IO_CALIBRATION_RUNBOOK.md` on the target MI300X/MI355X + NIC/switch platform, save
their results as a measurements JSON (or use `--template`), then import them.  Every
updated parameter receives provenance status `microbenchmark` plus host/date/command.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts.topology import IO_CAL_OVERRIDABLE_KEYS  # noqa: E402

DEFAULT_CAL = os.path.join(REPO_ROOT, "modules", "microarch", "config", "calibration_io.json")
ARCH_KEYS = set(IO_CAL_OVERRIDABLE_KEYS)
DEFAULTS_SECTIONS = ("coherence", "dcqcn", "sharp", "energy")


def measurement_template(arch: str = "mi355x") -> Dict[str, Any]:
    return {
        "arch": arch,
        "host": "<hostname / platform>",
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "method": {
            "sdf_bandwidth_gbps": "rocm-bandwidth-test / hipBandwidth on-device STREAM kernel",
            "pcie_wire_eff": "pinned host<->device copy microbenchmark (32-64MB)",
            "nic_wire_eff": "perftest ib_write_bw / rdma_write_bw at 4KB..1MB",
            "switch_lat_us": "empty-message RDMA RTT minus NIC/PCIe/wire latency",
            "nic_hop_lat_us": "small-message RDMA RTT/2 across two nodes",
            "coherence.*": "pointer-chase / atomic / coherence microbenchmarks",
            "sharp.*": "in-network reduction throughput/buffer microbenchmark (if supported)",
        },
        "commands": [
            "rocm-bandwidth-test --source 0 --destination 1 --bidirectional",
            "ib_write_bw -d <mlx5_x> -x <gpu_affinity> -s 65536 -q 8 <peer>",
            "ib_write_lat -d <mlx5_x> -s 64 <peer>",
        ],
        "measurements": {
            "sdf_bandwidth_gbps": 2457.6,
            "pcie_wire_eff": 0.92,
            "nic_wire_eff": 0.88,
            "nic_hop_lat_us": 1.2,
            "switch_lat_us": 0.7,
            "xgmi_wire_eff": 0.7529,
            "coherence.dir_lookup_lat_us": 0.030,
            "coherence.inval_lat_us": 0.100,
            "coherence.snoop_lat_us": 0.450,
            "coherence.dirty_recall_lat_us": 0.550,
            "coherence.atomic_local_lat_us": 0.120,
            "coherence.atomic_remote_lat_us": 0.650,
            "sharp.reduce_gbps": 800.0,
            "sharp.buffer_bytes": 4194304,
            "sharp.latency_us": 0.7,
            "sharp.units_per_switch": 8,
            "sharp.mtu_bytes": 65536,
        },
    }


def sharp_microbenchmark_template(arch: str = "mi355x") -> Dict[str, Any]:
    """Measurement template targeting SHARP / in-network reduction fabric parameters."""
    return {
        "arch": arch,
        "host": "<hostname / switch-fabric testbed>",
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "method": {
            "sharp.reduce_gbps": "SHARP/switch-reduction collective bandwidth (e.g. perftest sharp allreduce 4-64MB)",
            "sharp.buffer_bytes": "sweep message/buffer until reduction throughput saturates; record per-unit buffer",
            "sharp.latency_us": "empty/small-message reduction latency minus NIC/wire one-way latency",
            "sharp.units_per_switch": "number of concurrent reduction engines per switch port group (vendor spec / concurrency sweep)",
            "sharp.mtu_bytes": "reduction-unit packet/frame size from capture or vendor datasheet",
        },
        "commands": [
            "ib_write_bw -d <mlx5_x> -s 65536 -q 8 <peer>",
            "perftest sharp / switch-reduce microbenchmark over 2..N nodes (see docs/IO_CALIBRATION_RUNBOOK.md)",
        ],
        "measurements": {
            "sharp.reduce_gbps": 800.0,
            "sharp.buffer_bytes": 4194304,
            "sharp.latency_us": 0.7,
            "sharp.units_per_switch": 8,
            "sharp.mtu_bytes": 65536,
        },
    }


SHARP_INT_KEYS = {"sharp.units_per_switch", "sharp.buffer_bytes", "sharp.mtu_bytes"}


def _validate_positive(key: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
        raise ValueError(f"measurement {key!r} must be a positive number, got {val!r}")
    return float(val)


def apply_measurements(
    cal: Dict[str, Any],
    measurements: Dict[str, Any],
    arch: str,
    *,
    host: str = "",
    measured_at: Optional[str] = None,
    commands: Optional[List[str]] = None,
    status: str = "microbenchmark",
) -> Dict[str, Any]:
    """Return a copy of `cal` with validated microbenchmark measurements applied."""
    if arch not in cal.get("arch", {}):
        raise ValueError(f"unknown arch {arch!r} in calibration_io")
    out = copy.deepcopy(cal)
    out.setdefault("arch", {}).setdefault(arch, {})
    out.setdefault("defaults", {})
    out.setdefault("provenance", {})
    prov = out["provenance"]
    stamp = measured_at or datetime.now(timezone.utc).isoformat()
    cmd_list = list(commands or [])
    applied: List[str] = []
    for raw_key, raw_val in (measurements or {}).items():
        key = str(raw_key).strip()
        if "." in key:
            section, sub = key.split(".", 1)
            if section not in DEFAULTS_SECTIONS:
                raise ValueError(f"unknown measurement section {section!r} in {key!r}")
            out["defaults"].setdefault(section, {})
            if section == "energy" and sub.startswith("pj_per_byte."):
                kind = sub.split(".", 1)[1]
                eb = out["defaults"].setdefault("energy", {}).setdefault("pj_per_byte", {})
                if not eb:
                    raise ValueError(
                        f"cannot apply {key!r}: calibration file has no defaults.energy.pj_per_byte table "
                        "(add an energy.pj_per_byte map to the base calibration first)"
                    )
                if kind not in eb:
                    raise ValueError(
                        f"unknown measurement key {key!r}; known link kinds: {sorted(eb.keys())}"
                    )
                eb[kind] = _validate_positive(key, raw_val)
                pkey = "energy"
            else:
                if sub not in out["defaults"][section]:
                    raise ValueError(f"unknown measurement key {key!r}")
                cur = out["defaults"][section][sub]
                if isinstance(cur, str):
                    out["defaults"][section][sub] = str(raw_val)
                elif isinstance(cur, bool):
                    out["defaults"][section][sub] = 1 if bool(raw_val) else 0
                else:
                    v = _validate_positive(key, raw_val)
                    if key in SHARP_INT_KEYS:
                        if abs(v - round(v)) > 1e-9:
                            raise ValueError(f"measurement {key!r} must be an integer, got {raw_val!r}")
                        v = int(round(v))
                    out["defaults"][section][sub] = v
                pkey = section
        else:
            if key not in ARCH_KEYS:
                raise ValueError(f"unknown arch measurement key {key!r}; expected one of {sorted(ARCH_KEYS)}")
            out["arch"][arch][key] = _validate_positive(key, raw_val)
            pkey = key
        old = prov.get(pkey) if isinstance(prov.get(pkey), dict) else {}
        merged = dict(old)
        merged.update({
            "status": status,
            "source": f"hardware microbenchmark on {host or 'unspecified host'} ({stamp})",
            "measured_at": stamp,
            "host": host or "unspecified",
            "method": merged.get("method") or "target-platform microbenchmark",
        })
        if cmd_list:
            merged["commands"] = cmd_list
        prov[pkey] = merged
        applied.append(key)
    out["calibration_runs"] = list(out.get("calibration_runs", []) or []) + [{
        "arch": arch, "host": host or "unspecified", "measured_at": stamp,
        "applied": applied, "commands": cmd_list, "status": status,
    }]
    return out


def calibrate_file(
    base_path: str, measurements_path: str, out_path: str, arch: Optional[str] = None,
    host: Optional[str] = None, status: str = "microbenchmark",
) -> Dict[str, Any]:
    with open(base_path, "r", encoding="utf-8") as f:
        cal = json.load(f)
    with open(measurements_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    target_arch = arch or m.get("arch") or "mi355x"
    out = apply_measurements(
        cal, m.get("measurements", {}), target_arch,
        host=host or m.get("host", ""), measured_at=m.get("measured_at"),
        commands=m.get("commands", []), status=status,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return out


def axis2_axis7_io_regression(cal_path: Optional[str] = None, no_io_cal: bool = False) -> Dict[str, Any]:
    """Compact IO-level Axis 2 / Axis 7 regression using the L1/L2 IO engine.

    - Axis 2: MI300X 8-GPU single-node GLM-style topology crossover proxy: TP AllReduce
      (twoshot) vs DP/EP direct AllToAll under the selected IO calibration.
    - Axis 7: MI355X 72-GPU PD-disaggregated KV transfer & SHARP AllReduce over scale-out fabric.
    """
    from modules.kernel_isa import L2IoEngine
    e2 = L2IoEngine(arch="mi300x", gpus=8, nodes=1, gpus_per_node=8, io_cal_path=cal_path, no_io_cal=no_io_cal)
    ar = e2.evaluate("allreduce", 16 * 1024 * 1024, algo="twoshot")
    a2a = e2.evaluate("alltoall", 16 * 1024 * 1024, topk=8)
    e7 = L2IoEngine(arch="mi355x", gpus=72, nodes=9, gpus_per_node=8, io_cal_path=cal_path, no_io_cal=no_io_cal)
    kv = e7.evaluate("pd_kv_transfer", 32 * 1024 * 1024, participants=[0, 71],
                     metadata={"pairs": [[0, 71]]}, protocol="rdma")
    sharp = e7.evaluate("allreduce", 16 * 1024 * 1024, algo="sharp")
    sharp_meta = sharp.get("metadata", {}).get("sharp", {})
    sharp_prov = (e7.topology.metadata.get("io_calibration", {}).get("provenance", {}) or {}).get("sharp", {})
    return {
        "axis2_io": {
            "arch": "mi300x", "gpus": 8,
            "tp_allreduce_us": round(float(ar["total_us"]), 3),
            "dp_ep_alltoall_us": round(float(a2a["total_us"]), 3),
            "alltoall_vs_allreduce_pct": round(
                (float(a2a["total_us"]) - float(ar["total_us"])) / max(1e-9, float(ar["total_us"])) * 100.0, 2),
            "calibration": e2.topology.metadata.get("io_calibration", {}).get("sha256", ""),
        },
        "axis7_io": {
            "arch": "mi355x", "gpus": 72,
            "pd_kv_transfer_32mb_us": round(float(kv["total_us"]), 3),
            "latency_p99_us": round(float(kv.get("latency_p99_us", 0.0)), 3),
            "bottleneck": (kv.get("bottlenecks") or [""])[0],
            "calibration": e7.topology.metadata.get("io_calibration", {}).get("sha256", ""),
            "sharp_allreduce_16mb_us": round(float(sharp["total_us"]), 3),
            "sharp_reduce_gbps": float(sharp_meta.get("switch_reduce_gbps", 0.0)),
            "sharp_units_per_switch": int(sharp_meta.get("units_per_switch", 0)),
            "sharp_provenance_status": str(sharp_prov.get("status", "unknown")),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Import IO microbenchmarks into calibration_io.json")
    ap.add_argument("--base", default=DEFAULT_CAL)
    ap.add_argument("--measurements", default="", help="Measurements JSON (see --template)")
    ap.add_argument("--out", default="", help="Output calibration JSON file (required unless --dry-run)")
    ap.add_argument("--arch", default="", help="Target arch (default: measurements.arch or mi355x)")
    ap.add_argument("--host", default="", help="Target host label")
    ap.add_argument("--status", default="microbenchmark")
    ap.add_argument("--template", action="store_true", help="Print a measurements template JSON and exit")
    ap.add_argument("--template-arch", default="mi355x")
    ap.add_argument("--sharp-template", action="store_true", help="Print SHARP fabric microbenchmark template JSON and exit")
    ap.add_argument("--scaleup-template", action="store_true", help="Print B1-B7 scale-up IO microbenchmark template JSON and exit")
    ap.add_argument("--validate-scaleup", default="", help="Validate a B1-B7 scale-up IO benchmark JSON file and exit")
    ap.add_argument("--fit-va", default="", help="Fit S4 VA parameters from an omniprobe/rocprofv3 address CSV and exit")
    ap.add_argument("--parse-att", default="", help="Parse rocprofv3 --att code.json into stall calibration JSON and exit")
    ap.add_argument("--regress-axis2-axis7", action="store_true", help="Run IO-level Axis 2/7 regression")
    ap.add_argument("--io-cal-file", default="", help="Calibration file for --regress-axis2-axis7")
    ap.add_argument("--no-io-cal", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate and print summary without writing")
    args = ap.parse_args(argv)
    if args.template:
        print(json.dumps(measurement_template(args.template_arch), indent=2, ensure_ascii=False))
        return 0
    if args.sharp_template:
        print(json.dumps(sharp_microbenchmark_template(args.template_arch), indent=2, ensure_ascii=False))
        return 0
    if args.scaleup_template:
        from modules.kernel_isa.src.io_calibration_interfaces import scaleup_b1_b7_template
        print(json.dumps(scaleup_b1_b7_template(args.arch or args.template_arch), indent=2, ensure_ascii=False))
        return 0
    if args.validate_scaleup:
        from modules.kernel_isa.src.io_calibration_interfaces import validate_b1_b7_measurements
        with open(args.validate_scaleup, "r", encoding="utf-8") as f:
            payload = json.load(f)
        res = validate_b1_b7_measurements(payload)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("valid") else 1
    if args.fit_va:
        from modules.kernel_isa.src.io_calibration_interfaces import fit_va_trace_csv
        print(json.dumps(fit_va_trace_csv(args.fit_va), indent=2, ensure_ascii=False))
        return 0
    if args.parse_att:
        from modules.kernel_isa.src.io_calibration_interfaces import parse_rocprof_att_code_json
        print(json.dumps(parse_rocprof_att_code_json(args.parse_att), indent=2, ensure_ascii=False))
        return 0
    if args.regress_axis2_axis7:
        res = axis2_axis7_io_regression(args.io_cal_file or None, no_io_cal=bool(args.no_io_cal))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if not args.measurements:
        ap.error("--measurements is required unless --template/--sharp-template/--scaleup-template/--validate-scaleup/--fit-va/--parse-att/--regress-axis2-axis7 is used")
    if not args.out and not args.dry_run:
        ap.error("--out is required (or pass --dry-run)")
    with open(args.base, "r", encoding="utf-8") as f:
        cal = json.load(f)
    with open(args.measurements, "r", encoding="utf-8") as f:
        m = json.load(f)
    target = args.arch or m.get("arch") or "mi355x"
    out = apply_measurements(cal, m.get("measurements", {}), target,
                             host=args.host or m.get("host", ""), measured_at=m.get("measured_at"),
                             commands=m.get("commands", []), status=args.status)
    if not args.dry_run:
        parent = os.path.dirname(os.path.abspath(args.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
            f.write("\n")
    summary = {
        "arch": target, "out": args.out or "(dry-run)", "applied": out.get("calibration_runs", [])[-1]["applied"],
        "provenance": {k: v.get("status") for k, v in out.get("provenance", {}).items() if isinstance(v, dict)},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
