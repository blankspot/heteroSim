#!/usr/bin/env python3
"""
modules/microarch/tests/check_golden.py — Golden baseline numerical regression checker for HeteroSim-GPU.
Verifies key metrics (cycles, insts, L1/L2/IC/HBM) against modules/microarch/tests/golden/baseline.json so
modeling regressions that preserve window invariance are still caught immediately.
"""
import argparse
import json
import os
import re
import subprocess
import sys

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))

CASES = [
    {"name": "toy_default", "args": []},
    {"name": "toy_isa1", "args": ["--isa", "1"]},
    {"name": "mi300x_basic", "args": ["--arch", "mi300x", "--xcds", "2", "--cus", "4"]},
    {"name": "mi300x_hf_fmha", "args": ["--arch", "mi300x-hf", "--xcds", "2", "--cus", "4", "--workload", "fmha", "--kv", "8", "--ctas", "12"]},
    {"name": "mi300x_hf_moe_decode_fast", "args": ["--arch", "mi300x-hf", "--xcds", "2", "--cus", "4", "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2"]},
    {"name": "mi300x_hf_moe_decode_cycle", "args": ["--arch", "mi300x-hf", "--xcds", "2", "--cus", "4", "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2", "--fidelity", "cycle"]},
    {"name": "mi300x_hf_2gpu_fmha", "args": ["--arch", "mi300x-hf", "--gpus", "2", "--xcds", "2", "--cus", "2", "--workload", "fmha", "--kv", "8", "--ctas", "8"]},
]


def parse_metrics(out):
    m_cyc = re.search(r"sim cycles (\d+)", out)
    m_ins = re.search(r"insts (\d+) \| CTAs (\d+) \| reqs->data plane (\d+)", out)
    m_mem = re.search(r"L1 hit (\d+) merge (\d+) miss (\d+) bypass (\d+) \| L2 hit (\d+) merge (\d+) wb (\d+) \| IC hit (\d+) \| HBM (\d+)", out)
    if not (m_cyc and m_ins and m_mem):
        raise RuntimeError(f"Failed to parse simulator output:\n{out}")
    return {
        "cycles": int(m_cyc.group(1)),
        "insts": int(m_ins.group(1)),
        "ctas": int(m_ins.group(2)),
        "reqs": int(m_ins.group(3)),
        "l1_hit": int(m_mem.group(1)),
        "l1_merge": int(m_mem.group(2)),
        "l1_miss": int(m_mem.group(3)),
        "l1_bypass": int(m_mem.group(4)),
        "l2_hit": int(m_mem.group(5)),
        "l2_merge": int(m_mem.group(6)),
        "l2_wb": int(m_mem.group(7)),
        "ic_hit": int(m_mem.group(8)),
        "hbm": int(m_mem.group(9)),
    }


def main():
    ap = argparse.ArgumentParser(description="Golden baseline regression check")
    default_bin = os.path.join(MODULE_DIR, "heterosim_cpu")
    if not os.path.exists(default_bin):
        default_bin = os.path.join(REPO_ROOT, "heterosim_cpu")
    ap.add_argument("--bin", default=default_bin)
    ap.add_argument("--golden", default=os.path.join(MODULE_DIR, "tests", "golden", "baseline.json"))
    ap.add_argument("--update", action="store_true", help="Record current outputs as golden baseline")
    args = ap.parse_args()

    actual = {}
    for c in CASES:
        cmd = [args.bin, "--backend", "cpu"] + c["args"]
        out = subprocess.check_output(cmd, text=True)
        actual[c["name"]] = parse_metrics(out)

    if args.update:
        os.makedirs(os.path.dirname(args.golden), exist_ok=True)
        with open(args.golden, "w") as f:
            json.dump(actual, f, indent=2)
            f.write("\n")
        print(f"Updated golden baseline: {args.golden} ({len(actual)} cases)")
        return 0

    with open(args.golden) as f:
        expected = json.load(f)

    cases = {k: v for k, v in expected.items() if not k.startswith("_")}
    failed = 0
    for name, exp in cases.items():
        got = actual.get(name)
        if got is None:
            print(f"FAIL [{name}]: missing from current run", file=sys.stderr)
            failed += 1
            continue
        diffs = [f"{k}: got {got[k]} != exp {exp[k]}" for k in exp if got.get(k) != exp[k]]
        if diffs:
            print(f"FAIL [{name}]: " + "; ".join(diffs), file=sys.stderr)
            failed += 1
        else:
            print(f"PASS [{name}]: cycles={got['cycles']} insts={got['insts']} hbm={got['hbm']}")

    if failed:
        print(f"\nGolden regression FAILED ({failed}/{len(cases)} cases)", file=sys.stderr)
        return 1
    print(f"\nGolden regression PASSED ({len(cases)}/{len(cases)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
