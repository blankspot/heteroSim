#!/usr/bin/env python3
"""
modules/microarch/tests/cal_sensitivity.py — Calibration parameter ±10% sensitivity ranking for HeteroSim-GPU.
Perturbs each C++-consumed microarch AND power_dvfs calibration coefficient by ±10% and ranks
its impact on simulated wall-clock time (us, including SMU DVFS throttling) and cycles.
"""
import argparse
import copy
import json
import os
import re
import subprocess
import tempfile

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))


def _default_bin():
    for p in (os.path.join(MODULE_DIR, "heterosim_cpu"), os.path.join(REPO_ROOT, "heterosim_cpu")):
        if os.path.exists(p):
            return p
    return os.path.join(MODULE_DIR, "heterosim_cpu")


def _default_cal():
    for p in (os.path.join(MODULE_DIR, "config", "calibration.json"), os.path.join(REPO_ROOT, "calibration.json")):
        if os.path.exists(p):
            return p
    return os.path.join(MODULE_DIR, "config", "calibration.json")


def run_metrics(bin_path, cal_path, extra_args, xcds=2, cus=4, tdp=None):
    cmd = [bin_path, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", str(xcds), "--cus", str(cus)]
    if tdp is not None:
        cmd += ["--tdp", str(tdp)]
    if cal_path:
        cmd += ["--cal-file", cal_path]
    else:
        cmd += ["--no-cal"]
    cmd += extra_args
    out = subprocess.check_output(cmd, text=True)
    m = re.search(r"sim cycles (\d+) \(([\d.]+) us @ ([\d.]+) GHz\)", out)
    if not m:
        raise RuntimeError(f"Failed to parse sim cycles/time/freq from output:\n{out}")
    return int(m.group(1)), float(m.group(2)), float(m.group(3))


def main():
    ap = argparse.ArgumentParser(description="Calibration ±10% sensitivity analysis (microarch + power_dvfs)")
    ap.add_argument("--bin", default=_default_bin())
    ap.add_argument("--cal", default=_default_cal())
    ap.add_argument("--workload", default="fmha", choices=["fmha", "moe-decode", "moe-prefill", "gemm"])
    args = ap.parse_args()

    if args.workload == "fmha":
        w_args = ["--workload", "fmha", "--kv", "8", "--ctas", "12"]
    elif args.workload == "moe-decode":
        w_args = ["--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2"]
    elif args.workload == "gemm":
        w_args = ["--workload", "gemm", "--ctas", "304", "--mfma", "5"]
    else:
        w_args = ["--workload", "moe-prefill", "--experts", "8", "--tokens", "16", "--topk", "2"]

    with open(args.cal) as f:
        base_cal = json.load(f)

    # Build a fast MFMA-saturated 304-CU FP8 trace so SMU TDP DVFS throttling genuinely engages (< 2.1 GHz)
    with tempfile.TemporaryDirectory() as td:
        dvfs_htr = os.path.join(td, "dvfs_mfma_304cu.htr")
        with open(dvfs_htr, "w", encoding="utf-8") as hf:
            hf.write("# 304-CU high-MFMA-utilization trace to exercise SMU TDP DVFS throttling\n")
            for cu in range(304):
                hf.write(f"WG gpu=0 xcd={cu % 8} vgprs=64 lds=0\n")
                for w in range(4):
                    hf.write("WAVE\n")
                    hf.write("LOOP 8 0\n")
                    for m_i, mfma_idx in enumerate((1, 3, 5, 9)):
                        hf.write(f"MFMA {mfma_idx} {256 + m_i * 4} 0 4\n")
                    hf.write("ALU 8 0 1\n")
                    hf.write("ENDLOOP\nEXIT\nENDWAVE\n")
                hf.write("ENDWG\n")
        dvfs_w_args = ["--trace", dvfs_htr]

        base_cyc, base_us, base_ghz = run_metrics(args.bin, args.cal, w_args)
        nc_cyc, nc_us, nc_ghz = run_metrics(args.bin, None, w_args)
        dvfs_base_cyc, dvfs_base_us, dvfs_base_ghz = run_metrics(args.bin, args.cal, dvfs_w_args, xcds=8, cus=38)
        print(f"=== Calibration Sensitivity ({args.workload}) ===")
        print(f"Microarch Baseline (cal=on) : {base_cyc} cyc | {base_us:.3f} us @ {base_ghz:.3f} GHz")
        print(f"Microarch Pure arch (--no-cal): {nc_cyc} cyc ({100.0*(nc_cyc-base_cyc)/base_cyc:+.2f}%) | "
              f"{nc_us:.3f} us ({100.0*(nc_us-base_us)/base_us:+.2f}%) @ {nc_ghz:.3f} GHz")
        print(f"Power/DVFS Baseline (304-CU MFMA): {dvfs_base_cyc} cyc | {dvfs_base_us:.3f} us @ {dvfs_base_ghz:.3f} GHz\n")

        results = []
        for section in ("microarch", "power_dvfs"):
            is_pwr = (section == "power_dvfs")
            b_cyc = dvfs_base_cyc if is_pwr else base_cyc
            b_us = dvfs_base_us if is_pwr else base_us
            sec_w_args = dvfs_w_args if is_pwr else w_args
            sec_xcds = 8 if is_pwr else 2
            sec_cus = 38 if is_pwr else 4
            for key, val in base_cal.get(section, {}).items():
                if key == "dvfs_enabled" or not isinstance(val, (int, float)) or val == 0:
                    continue
                deltas = []
                for mult in (0.9, 1.1):
                    mod = copy.deepcopy(base_cal)
                    new_val = max(1, int(round(val * mult))) if isinstance(val, int) else round(val * mult, 6)
                    if new_val == val:
                        new_val = val + (1 if mult > 1 else -1)
                    mod[section][key] = new_val
                    p = os.path.join(td, f"{section}_{key}_{mult}.json")
                    with open(p, "w") as f:
                        json.dump(mod, f)
                    cyc, us, ghz = run_metrics(args.bin, p, sec_w_args, xcds=sec_xcds, cus=sec_cus)
                    d_cyc_pct = 100.0 * (cyc - b_cyc) / b_cyc
                    d_us_pct = 100.0 * (us - b_us) / b_us
                    deltas.append((cyc - b_cyc, d_cyc_pct, us - b_us, d_us_pct))
                max_abs = max(abs(deltas[0][3]), abs(deltas[1][3]), abs(deltas[0][1]), abs(deltas[1][1]))
                results.append((max_abs, f"{section}.{key}", val, deltas[0], deltas[1]))

    results.sort(key=lambda x: -x[0])
    print(f"{'Parameter':<34} {'Base':>7} | {'-10% time / cyc':>22} | {'+10% time / cyc':>22}")
    print("-" * 92)
    for _, key, val, d_lo, d_hi in results:
        v_str = f"{val:g}" if isinstance(val, float) else str(val)
        print(f"{key:<34} {v_str:>7} | {d_lo[3]:+6.2f}% / {d_lo[1]:+6.2f}% cyc | {d_hi[3]:+6.2f}% / {d_hi[1]:+6.2f}% cyc")


if __name__ == "__main__":
    main()
