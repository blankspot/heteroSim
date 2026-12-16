#!/usr/bin/env python3
"""
modules/microarch/tests/cycle_calibration_eval.py — HeteroSim-GPU (Cycle Mode) Calibration & Microbenchmark Suite.
Validates:
  1. VGPR 4-Bank Conflict Microbenchmark (same-bank vs spread-bank 3-src VALU/MFMA)
  2. SQC Hardware Next-Line Prefetcher (sqc_pf=0 vs sqc_pf=2)
  3. HBM3 Out-of-Order FR-FCFS vs FIFO Controller
  4. SIMT Divergent Branch Serialization (uniform vs div=1)
  5. Steady-State Real ROCm/aiter .co Kernels (--loop-iters 32, Fast vs Cycle + rocprofv3-aligned Stall Breakdown)
"""
import argparse
import os
import re
import subprocess
import tempfile

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
BIN = os.path.join(MODULE_DIR, "heterosim_cpu_chk")
for _cand in (
    os.path.join(MODULE_DIR, "heterosim_cpu_chk"),
    os.path.join(REPO_ROOT, "heterosim_cpu_chk"),
    os.path.join(MODULE_DIR, "heterosim_cpu"),
    os.path.join(REPO_ROOT, "heterosim_cpu"),
):
    if os.path.exists(_cand):
        BIN = _cand
        break


def run_cmd(args):
    out = subprocess.check_output(args, text=True)
    cyc = int(re.search(r"sim cycles (\d+)", out).group(1))
    host = float(re.search(r"host ([\d.]+) ms", out).group(1))
    tflops_m = re.search(r"\[Roofline[^\]]*\] ([\d.]+) TFLOPS \(MFMA util ([\d.]+)%\)", out)
    tflops = float(tflops_m.group(1)) if tflops_m else 0.0
    mfma_u = float(tflops_m.group(2)) if tflops_m else 0.0
    st = re.search(r"\[(Stalls[^\]]*)\] (.*)", out)
    oc = re.search(r"\[OperandCollector\] (.*)", out)
    sqc = re.search(r"\[SQC/sL1/SIMT\] (.*)", out)
    return {
        "cycles": cyc,
        "host_ms": host,
        "tflops": tflops,
        "mfma_util": mfma_u,
        "stalls": st.group(2) if st else "",
        "oc": oc.group(1) if oc else "",
        "sqc": sqc.group(1) if sqc else "",
    }


def write_micro_htr(path, body_lines, ctas=8, waves=4):
    with open(path, "w") as f:
        for _ in range(ctas):
            f.write("WG gpu=0 vgprs=64 lds=0\n")
            for _ in range(waves):
                f.write("WAVE\n")
                for ln in body_lines:
                    f.write(ln + "\n")
                f.write("EXIT\nENDWAVE\n")
            f.write("ENDWG\n")


def bench_vgpr_bank_conflict():
    print("\n=== [1] VGPR 4-Bank Conflict Microbenchmark (Same-Bank vs Spread-Bank) ===")
    # 3-src ALU instructions:
    #   Same-bank:   src0=0 (B0), src1=4 (B0), src2=8 (B0) -> 3-way conflict on Bank 0
    #   Spread-bank: src0=0 (B0), src1=1 (B1), src2=2 (B2) -> 0 bank conflicts
    same_lines = ["LOOP 128 0"] + [f"ALU {16 + (k % 16)} 0 4 src2=8" for k in range(8)] + ["ENDLOOP"]
    spread_lines = ["LOOP 128 0"] + [f"ALU {16 + (k % 16)} 0 1 src2=2" for k in range(8)] + ["ENDLOOP"]
    with tempfile.TemporaryDirectory() as td:
        p_same = os.path.join(td, "same.htr")
        p_spread = os.path.join(td, "spread.htr")
        write_micro_htr(p_same, same_lines)
        write_micro_htr(p_spread, spread_lines)
        r_spread = run_cmd([BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", "1", "--cus", "2",
                            "--trace", p_spread, "--fidelity", "cycle", "--sqc", "0"])
        r_same = run_cmd([BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", "1", "--cus", "2",
                          "--trace", p_same, "--fidelity", "cycle", "--sqc", "0"])
        delta = 100.0 * (r_same["cycles"] - r_spread["cycles"]) / r_spread["cycles"]
        print(f"  Spread-Bank (B0,B1,B2): {r_spread['cycles']} cyc | {r_spread['oc']}")
        print(f"  Same-Bank   (B0,B0,B0): {r_same['cycles']} cyc ({delta:+.1f}%) | {r_same['oc']}")


def bench_simt_divergence():
    print("\n=== [2] SIMT Divergent Branch Serialization Microbenchmark ===")
    body_uniform = [
        "LOOP 32 0",
        "CBR L_RECONV prob=0.5",
        "ALU 10 1 2",
        "ALU 11 10 3",
        "ALU 12 11 4",
        "ALU 13 12 5",
        "LABEL L_RECONV",
        "ALU 14 6 7",
        "ENDLOOP",
    ]
    body_div = [ln.replace("prob=0.5", "prob=0.5 div=1") for ln in body_uniform]
    with tempfile.TemporaryDirectory() as td:
        p_u = os.path.join(td, "u.htr")
        p_d = os.path.join(td, "d.htr")
        write_micro_htr(p_u, body_uniform)
        write_micro_htr(p_d, body_div)
        ru = run_cmd([BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", "1", "--cus", "2",
                      "--trace", p_u, "--fidelity", "cycle", "--sqc", "0"])
        rd = run_cmd([BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", "1", "--cus", "2",
                      "--trace", p_d, "--fidelity", "cycle", "--sqc", "0"])
        print(f"  Uniform CBR  : {ru['cycles']} cyc | {ru['sqc']}")
        print(f"  Divergent CBR: {rd['cycles']} cyc ({100.0*(rd['cycles']-ru['cycles'])/ru['cycles']:+.1f}%) | {rd['sqc']}")


def bench_hbm_frfcfs():
    print("\n=== [3] HBM3 Out-of-Order FR-FCFS vs FIFO Controller ===")
    r_fifo = run_cmd([BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", "2", "--cus", "4",
                      "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2",
                      "--fidelity", "cycle", "--hbm-frfcfs", "0"])
    r_fr = run_cmd([BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--xcds", "2", "--cus", "4",
                    "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2",
                    "--fidelity", "cycle", "--hbm-frfcfs", "1"])
    print(f"  HBM FIFO    : {r_fifo['cycles']} cyc")
    print(f"  HBM FR-FCFS : {r_fr['cycles']} cyc ({100.0*(r_fr['cycles']-r_fifo['cycles'])/r_fifo['cycles']:+.2f}%)")


def bench_steady_state_aiter():
    print("\n=== [4] Steady-State Real ROCm/aiter .co (--loop-iters 32): Fast vs Cycle (SQC PF=2) ===")
    kernels = [
        ("fp8gemm_128x128 (gfx942)", "modules/kernel_isa/assets/real_aiter_co/fp8gemm_bf16_blockscale_BpreShuffle_128x128.co", "mi300x-hf"),
        ("fmha_v3_fwd (gfx942)",     "modules/kernel_isa/assets/real_aiter_co/fwd_hd128_bf16_causal_rtna.co",                 "mi300x-hf"),
        ("fmoe_fp8_g1u1 (gfx942)",   "modules/kernel_isa/assets/real_aiter_co/fmoe_fp8_blockscale_g1u1_subGU_256.co",         "mi300x-hf"),
        ("mla_v4_a8w8 (gfx950)",     "modules/kernel_isa/assets/real_aiter_co/mla_v4_a8w8_qh64_ps_gfx950.co",                 "mi355x-hf"),
    ]
    with tempfile.TemporaryDirectory() as td:
        for name, co, arch in kernels:
            htr = os.path.join(td, f"{name.split()[0]}.htr")
            subprocess.run([
                "python3", os.path.join(REPO_ROOT, "modules", "kernel_isa", "src", "isa_extractor.py"),
                "--from-co", os.path.join(REPO_ROOT, co), "--cfg", "--primary-loop-only", "--loop-iters", "32",
                "--ctas", "16", "--waves", "4", "--out", htr
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rf = run_cmd([BIN, "--backend", "cpu", "--arch", arch, "--xcds", "2", "--cus", "4",
                          "--trace", htr, "--fidelity", "fast"])
            rc_nopf = run_cmd([BIN, "--backend", "cpu", "--arch", arch, "--xcds", "2", "--cus", "4",
                               "--trace", htr, "--fidelity", "cycle", "--sqc-pf", "0"])
            rc = run_cmd([BIN, "--backend", "cpu", "--arch", arch, "--xcds", "2", "--cus", "4",
                          "--trace", htr, "--fidelity", "cycle", "--sqc-pf", "2"])
            pf_gain = 100.0 * (rc["cycles"] - rc_nopf["cycles"]) / rc_nopf["cycles"]
            slow = rc["host_ms"] / max(0.1, rf["host_ms"])
            print(f"\n[{name}]")
            print(f"  Fast (v1.8)       : {rf['cycles']:7d} cyc | {rf['tflops']:5.1f} TFLOPS (MFMA {rf['mfma_util']:4.1f}%) | {rf['host_ms']:.1f} ms")
            print(f"  Cycle (pf=0)      : {rc_nopf['cycles']:7d} cyc | {rc_nopf['tflops']:5.1f} TFLOPS (MFMA {rc_nopf['mfma_util']:4.1f}%)")
            print(f"  Cycle (pf=2, v2.0): {rc['cycles']:7d} cyc | {rc['tflops']:5.1f} TFLOPS (MFMA {rc['mfma_util']:4.1f}%) | PF delta {pf_gain:+.1f}% | host {slow:.2f}x")
            print(f"  Stalls-Cycle      : {rc['stalls']}")
            print(f"  OperandCollector  : {rc['oc']}")
            print(f"  SQC/sL1/SIMT      : {rc['sqc']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="HeteroSim-GPU Cycle Mode Calibration Suite")
    ap.add_argument("--bin", default=BIN, help="Path to heterosim_cpu_chk binary")
    args = ap.parse_args()
    BIN = args.bin
    bench_vgpr_bank_conflict()
    bench_simt_divergence()
    bench_hbm_frfcfs()
    bench_steady_state_aiter()
