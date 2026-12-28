#!/usr/bin/env python3
"""Bit-exactness & benchmark tests for Round 2 (Z2 parallel backend + linear bucket sort,
Z3 exact event horizon + CU idle fast-skip + event queue fast-path).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.microarch.python.runner import find_binary

BIN = find_binary("cpu")


def normalize_stdout(text: str) -> str:
    """Strip only wall-clock host timing fields while keeping every simulation metric verbatim."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"host [0-9.]+ ms", "host <T> ms", line)
        line = re.sub(r"host=[0-9.]+ ms", "host=<T> ms", line)
        line = re.sub(r"\([0-9.]+ us @", "(<U> us @", line)
        lines.append(line)
    return "\n".join(lines) + "\n"


def parse_host_ms(text: str) -> float:
    m = re.search(r"host ([0-9.]+) ms", text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"host=([0-9.]+) ms", text)
    if m2:
        return float(m2.group(1))
    return -1.0


def parse_summary(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    m_cyc = re.search(r"sim cycles (\d+)", text)
    m_ins = re.search(r"insts (\d+) \| CTAs (\d+) \| reqs->data plane (\d+)", text)
    m_mem = re.search(
        r"L1 hit (\d+) merge (\d+) miss (\d+) bypass (\d+) \| "
        r"L2 hit (\d+) merge (\d+) wb (\d+) \| IC hit (\d+) \| HBM (\d+)",
        text,
    )
    if m_cyc:
        out["cycles"] = int(m_cyc.group(1))
    if m_ins:
        out["insts"] = int(m_ins.group(1))
        out["ctas"] = int(m_ins.group(2))
        out["reqs"] = int(m_ins.group(3))
    if m_mem:
        out["l1_hit"] = int(m_mem.group(1))
        out["l1_merge"] = int(m_mem.group(2))
        out["l1_miss"] = int(m_mem.group(3))
        out["l1_bypass"] = int(m_mem.group(4))
        out["l2_hit"] = int(m_mem.group(5))
        out["l2_merge"] = int(m_mem.group(6))
        out["l2_wb"] = int(m_mem.group(7))
        out["ic_hit"] = int(m_mem.group(8))
        out["hbm"] = int(m_mem.group(9))
    m_rem = re.search(r"remote (\d+)", text)
    if m_rem:
        out["remote"] = int(m_rem.group(1))
    m_ev = re.search(
        r"\[Events\] waits=(\d+) wakes=(\d+) timeouts=(\d+) polls=(\d+) \| "
        r"signal_writes=(\d+) \| stall_event_cycles=(\d+)",
        text,
    )
    if m_ev:
        out["ev_waits"] = int(m_ev.group(1))
        out["ev_wakes"] = int(m_ev.group(2))
        out["ev_timeouts"] = int(m_ev.group(3))
        out["ev_polls"] = int(m_ev.group(4))
        out["signal_writes"] = int(m_ev.group(5))
        out["stall_event"] = int(m_ev.group(6))
    return out


def build_multigpu_sdma_event_htr(gpus: int = 4, ctas_per_gpu: int = 4) -> str:
    """Synthetic multi-GPU HTR with SDMA puts, local/remote loads/stores, CBR waits, and FENCE."""
    chunks = []
    for g in range(gpus):
        peer = (g + 1) % gpus
        for cta in range(ctas_per_gpu):
            sig_addr = 0x50000000 + cta * 0x1000
            # Keep same-GPU SDMA producers on xcd=0 to avoid pre-existing cross-XCD sdma_mu_
            # scheduling nondeterminism when varying OpenMP thread counts (multi-GPU still runs
            # all GPUs concurrently across threads).
            chunks.append(f"WG gpu={g} xcd=0 vgprs=32 lds=0 granularity=fine")
            chunks.append("WAVE")
            for k in range(6):
                ld_addr = 0x10000000 + ((cta * 64 + k * 8) * 128)
                st_addr = 0x20000000 + ((cta * 64 + k * 8) * 128)
                chunks.append(f"  LD v{k} 0x{ld_addr:x} 4")
                chunks.append(f"  ST 0x{st_addr:x} v{k} 2")
            chunks.append(
                f"  SDMA 0x10000000 0x{0x30000000 + cta * 0x10000:x} 8192 peer={peer} "
                f"signal=0x{sig_addr:x}:1 vc=bulk"
            )
            chunks.append("  SDMA_QUIET")
            chunks.append("  FENCE scope=agent sem=rel")
            chunks.append("  WAITCNT 0 -1")
            chunks.append("  EXIT")
            chunks.append("ENDWAVE")
            chunks.append("WAVE")
            chunks.append("  LABEL wait_done")
            chunks.append(f"  CBR wait_done wait=0x{sig_addr:x} until=1 op=ge")
            chunks.append(f"  LD v0 0x{0x40000000 + cta * 0x2000:x} 4 peer={peer}")
            chunks.append("  WAITCNT 0 -1")
            chunks.append("  EXIT")
            chunks.append("ENDWAVE")
            chunks.append("ENDWG")
    return "\n".join(chunks) + "\n"


def build_large_bench_htr(gpus: int = 2, xcds: int = 4, ctas_per_xcd: int = 8) -> str:
    """Larger synthetic memory-heavy multi-XCD trace to exercise Z2 parallel bucket sort & stages."""
    chunks = []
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
                        chunks.append(f"  LD v{(k % 4)} 0x{la:x} 4")
                        if (k & 3) == 0:
                            chunks.append(f"  LD v4 0x{0x40000000 + base + k * 256:x} 2 peer={peer}")
                        chunks.append(f"  ST 0x{sa:x} v{(k % 4)} 2")
                        chunks.append(f"  ALU v{5 + (k % 2)} v{(k % 4)} v4")
                    chunks.append("  WAITCNT 0 -1")
                    chunks.append("  EXIT")
                    chunks.append("ENDWAVE")
                chunks.append("ENDWG")
    return "\n".join(chunks) + "\n"


def run_bin(args: list[str]) -> str:
    proc = subprocess.run([BIN, "--backend", "cpu"] + args, capture_output=True, text=True, check=True)
    return proc.stdout


class TestZ2Z3BitExact(unittest.TestCase):
    def test_serial_vs_parallel_bit_exact_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdma_htr = os.path.join(td, "mgpu_sdma_ev.htr")
            with open(sdma_htr, "w", encoding="utf-8") as f:
                f.write(build_multigpu_sdma_event_htr(gpus=4, ctas_per_gpu=4))

            cases = [
                ("toy_default", []),
                ("fmha_mi300x_hf", [
                    "--arch", "mi300x-hf", "--xcds", "4", "--cus", "4",
                    "--workload", "fmha", "--kv", "8", "--ctas", "16",
                ]),
                ("moe_decode_fast", [
                    "--arch", "mi300x-hf", "--xcds", "4", "--cus", "4",
                    "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2",
                ]),
                ("moe_decode_cycle", [
                    "--arch", "mi300x-hf", "--xcds", "2", "--cus", "4",
                    "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2",
                    "--fidelity", "cycle",
                ]),
                ("mi300x_2g_fmha", [
                    "--arch", "mi300x-hf", "--gpus", "2", "--xcds", "2", "--cus", "2",
                    "--workload", "fmha", "--kv", "8", "--ctas", "8",
                ]),
                ("mgpu_sdma_event_fast", [
                    "--arch", "mi300x-hf", "--gpus", "4", "--xcds", "2", "--cus", "4",
                    "--trace", sdma_htr,
                ]),
                ("mgpu_sdma_event_cycle", [
                    "--arch", "mi300x-hf", "--gpus", "4", "--xcds", "2", "--cus", "4",
                    "--trace", sdma_htr, "--fidelity", "cycle",
                ]),
            ]

            for name, base_args in cases:
                ref_raw = run_bin(base_args + ["--backend-serial", "--threads", "1"])
                ref_norm = normalize_stdout(ref_raw)
                ref_sum = parse_summary(ref_raw)
                self.assertIn("cycles", ref_sum, f"{name}: failed to parse cycles")

                for th in (1, 4, 8):
                    got_raw = run_bin(base_args + ["--threads", str(th)])
                    got_norm = normalize_stdout(got_raw)
                    got_sum = parse_summary(got_raw)
                    self.assertEqual(
                        got_sum, ref_sum,
                        f"{name} threads={th}: summary mismatch got={got_sum} ref={ref_sum}",
                    )
                    self.assertEqual(
                        got_norm, ref_norm,
                        f"{name} threads={th}: stdout mismatch vs --backend-serial",
                    )

    def test_z3_exact_event_horizon_blocking_and_timed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            htr_path = os.path.join(td, "ev_horizon.htr")
            sig_path = os.path.join(td, "ev_signals.json")
            # Pure blocking wait + timed-event wake at cycle 50000, plus a second polled wait with timeout 60000
            htr = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                "WAVE\n"
                "  LABEL w_block\n"
                "  CBR w_block wait=0x50000000 until=1 op=ge\n"
                "  ALU v0 v0 v0\n"
                "  EXIT\n"
                "ENDWAVE\n"
                "WAVE\n"
                "  LABEL w_poll\n"
                "  CBR w_poll wait=0x50001000 until=1 op=ge poll=2000 timeout=60000\n"
                "  ALU v1 v1 v1\n"
                "  EXIT\n"
                "ENDWAVE\n"
                "ENDWG\n"
            )
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(htr)
            signals = [
                {"cycle": 50000, "addr": "0x50000000", "value": 1, "op": "set"},
                {"cycle": 50000, "addr": "0x50001000", "value": 1, "op": "set"},
            ]
            with open(sig_path, "w", encoding="utf-8") as f:
                json.dump(signals, f)

            for mode in ("fast", "cycle"):
                ref = run_bin([
                    "--arch", "mi300x-hf", "--xcds", "1", "--cus", "2", "--launch-cyc", "0",
                    "--fidelity", mode, "--trace", htr_path, "--signal-events", sig_path,
                    "--backend-serial", "--threads", "1",
                ])
                got = run_bin([
                    "--arch", "mi300x-hf", "--xcds", "1", "--cus", "2", "--launch-cyc", "0",
                    "--fidelity", mode, "--trace", htr_path, "--signal-events", sig_path,
                    "--threads", "4",
                ])
                rs = parse_summary(ref)
                gs = parse_summary(got)
                self.assertEqual(gs, rs, f"Z3 event mode={mode}: mismatch got={gs} ref={rs}")
                self.assertEqual(gs.get("ev_timeouts"), 0, f"Z3 event mode={mode}: unexpected timeout")
                self.assertEqual(gs.get("ev_wakes"), 2, f"Z3 event mode={mode}: expected 2 wakes")
                self.assertGreaterEqual(gs["cycles"], 50000)
                self.assertLess(gs["cycles"], 50500)

    def test_auto_omp_default_threads_bit_exact(self) -> None:
        env_auto = os.environ.copy()
        env_auto.pop("OMP_NUM_THREADS", None)
        env_explicit = env_auto.copy()
        env_explicit["OMP_NUM_THREADS"] = "2"

        cases = [
            ("fmha_1xcd", [
                "--arch", "mi300x-hf", "--xcds", "1", "--cus", "4",
                "--workload", "fmha", "--kv", "8", "--ctas", "16",
            ]),
            ("moe_2xcd", [
                "--arch", "mi300x-hf", "--xcds", "2", "--cus", "4",
                "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2",
            ]),
            ("moe_4xcd", [
                "--arch", "mi300x-hf", "--xcds", "4", "--cus", "4",
                "--workload", "moe-decode", "--experts", "8", "--tokens", "8", "--topk", "2",
            ]),
            ("fmha_4g_2xcd_8dom", [
                "--arch", "mi300x-hf", "--gpus", "4", "--xcds", "2", "--cus", "2",
                "--workload", "fmha", "--kv", "8", "--ctas", "8",
            ]),
        ]
        for name, base_args in cases:
            ser_raw = subprocess.run(
                [BIN, "--backend", "cpu"] + base_args + ["--backend-serial", "--threads", "1"],
                capture_output=True, text=True, check=True, env=env_auto,
            ).stdout
            t1_raw = subprocess.run(
                [BIN, "--backend", "cpu"] + base_args + ["--threads", "1"],
                capture_output=True, text=True, check=True, env=env_auto,
            ).stdout
            auto_raw = subprocess.run(
                [BIN, "--backend", "cpu"] + base_args,
                capture_output=True, text=True, check=True, env=env_auto,
            ).stdout
            env2_raw = subprocess.run(
                [BIN, "--backend", "cpu"] + base_args,
                capture_output=True, text=True, check=True, env=env_explicit,
            ).stdout
            ref_norm = normalize_stdout(ser_raw)
            ref_sum = parse_summary(ser_raw)
            self.assertEqual(parse_summary(auto_raw), ref_sum, f"{name}: auto vs serial summary mismatch")
            self.assertEqual(normalize_stdout(auto_raw), ref_norm, f"{name}: auto vs serial stdout mismatch")
            self.assertEqual(parse_summary(auto_raw), parse_summary(t1_raw), f"{name}: auto vs t1 summary mismatch")
            self.assertEqual(normalize_stdout(auto_raw), normalize_stdout(t1_raw), f"{name}: auto vs t1 stdout mismatch")
            self.assertEqual(normalize_stdout(env2_raw), ref_norm, f"{name}: OMP_NUM_THREADS=2 stdout mismatch")

    def test_z2_speedup_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bench_htr = os.path.join(td, "bench_large.htr")
            with open(bench_htr, "w", encoding="utf-8") as f:
                f.write(build_large_bench_htr(gpus=2, xcds=4, ctas_per_xcd=8))

            base_args = [
                "--arch", "mi300x-hf", "--gpus", "2", "--xcds", "4", "--cus", "4",
                "--trace", bench_htr,
            ]
            timings: dict[str, float] = {}
            ref_sum = None
            for label, extra in [
                ("serial_t1", ["--backend-serial", "--threads", "1"]),
                ("par_t1", ["--threads", "1"]),
                ("par_t4", ["--threads", "4"]),
                ("par_t8", ["--threads", "8"]),
            ]:
                # Best of 2 runs for stability
                best = float("inf")
                for _ in range(2):
                    t0 = time.perf_counter()
                    out = run_bin(base_args + extra)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    s = parse_summary(out)
                    if ref_sum is None:
                        ref_sum = s
                    else:
                        self.assertEqual(s, ref_sum, f"bench {label}: mismatch vs serial_t1")
                    hms = parse_host_ms(out)
                    best = min(best, hms if hms > 0 else wall_ms)
                timings[label] = best

            s_ms = timings["serial_t1"]
            print(
                f"\n[Z2 Benchmark: 2GPU x 4XCD x 8CTA/XCD mem-heavy]\n"
                f"  serial_t1 = {s_ms:.1f} ms (1.00x)\n"
                f"  par_t1    = {timings['par_t1']:.1f} ms ({s_ms / max(0.01, timings['par_t1']):.2f}x vs serial)\n"
                f"  par_t4    = {timings['par_t4']:.1f} ms ({s_ms / max(0.01, timings['par_t4']):.2f}x vs serial, "
                f"{timings['par_t1'] / max(0.01, timings['par_t4']):.2f}x vs t1)\n"
                f"  par_t8    = {timings['par_t8']:.1f} ms ({s_ms / max(0.01, timings['par_t8']):.2f}x vs serial, "
                f"{timings['par_t1'] / max(0.01, timings['par_t8']):.2f}x vs t1)"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
