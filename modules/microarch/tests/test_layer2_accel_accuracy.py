#!/usr/bin/env python3
"""Accuracy, hard-gate safety, and disclosure tests for Layer 2 opt-in acceleration (M1/M2/M4)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "heterosim_cpu"


def run_sim(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [str(BIN), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def parse_cycles(stdout: str) -> int:
    m = re.search(r"sim cycles (\d+)", stdout)
    if not m:
        raise AssertionError(f"Could not find 'sim cycles' in output:\n{stdout}")
    return int(m.group(1))


def parse_insts(stdout: str) -> int:
    m = re.search(r"insts (\d+)", stdout)
    if not m:
        raise AssertionError(f"Could not find 'insts' in output:\n{stdout}")
    return int(m.group(1))


def parse_windows(stdout: str) -> int:
    m = re.search(r"windows (\d+)", stdout)
    if not m:
        raise AssertionError(f"Could not find 'windows' in output:\n{stdout}")
    return int(m.group(1))


def parse_ctas(stdout: str) -> int:
    m = re.search(r"CTAs (\d+)", stdout)
    if not m:
        raise AssertionError(f"Could not find 'CTAs' in output:\n{stdout}")
    return int(m.group(1))


def parse_host_ms(stdout: str) -> float:
    m = re.search(r"host ([0-9.]+) ms", stdout)
    if not m:
        raise AssertionError(f"Could not find 'host ... ms' in output:\n{stdout}")
    return float(m.group(1))


def parse_disclosures_stdout(stdout: str) -> list[dict]:
    m = re.search(r"\[AccelL2JSON\] (\{.*\})", stdout)
    if not m:
        raise AssertionError(f"Could not find [AccelL2JSON] in output:\n{stdout}")
    obj = json.loads(m.group(1))
    assert "layer2_disclosures" in obj, obj
    return list(obj["layer2_disclosures"])


def rel_err_pct(approx: float, exact: float) -> float:
    if exact == 0:
        return 0.0 if approx == 0 else 100.0
    return abs(approx - exact) / abs(exact) * 100.0


def write_compute_loop_trace(path: Path, n_ctas: int = 8, waves: int = 4, iters: int = 600) -> None:
    lines = [f"HEADER waves_per_wg={waves}"]
    for cta in range(n_ctas):
        lines.append("WG 0")
        for w in range(waves):
            base = (cta * waves + w) * 0x10000
            lines.append(f"WAVE {w}")
            lines.append(f"LD 0x{base + 0x1000:x} 2 1 -1 -1")
            lines.append("WAITCNT 0 255")
            lines.append(f"LOOP {iters} 0x0")
            lines.append(f"LD 0x{base + 0x2000:x} 2 2 -1 -1")
            lines.append("WAITCNT 0 255")
            lines.append("MFMA 0 4 1 2")
            lines.append("MFMA 0 20 1 2")
            lines.append("ALU 40 4 20")
            lines.append("ALU 41 40 4")
            lines.append("ENDLOOP")
            lines.append(f"ST 0x{base + 0x3000:x} 1 41 -1")
            lines.append("WAITCNT 0 255")
            lines.append("EXIT")
            lines.append("ENDWAVE")
        lines.append("ENDWG")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comm_atomic_trace(path: Path, iters: int = 120) -> None:
    lines = [
        "HEADER waves_per_wg=1",
        "WG 0",
        "WAVE 0",
        f"LOOP {iters} 0x0",
        "LD 0x10000 1 1 -1 -1",
        "WAITCNT 0 255",
        "ALU 2 1 1",
        "ATOMIC 0x20000 1 -1 2 -1 scope=device op=add dtype=i32",
        "WAITCNT 0 255",
        "ENDLOOP",
        "EXIT",
        "ENDWAVE",
        "ENDWG",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comm_sdma_trace(path: Path, iters: int = 120) -> None:
    lines = [
        "HEADER waves_per_wg=1",
        "WG 0",
        "WAVE 0",
        f"LOOP {iters} 0x0",
        "ALU 1 0 0",
        "SDMA 0x10000 0x20000 4096 domain=local",
        "SDMA_QUIET",
        "ENDLOOP",
        "EXIT",
        "ENDWAVE",
        "ENDWG",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comm_event_wait_trace(path: Path, sig_path: Path, iters: int = 120) -> None:
    lines = [
        "HEADER waves_per_wg=1",
        "WG 0",
        "WAVE 0",
        "LABEL wait_lbl",
        "CBR wait_lbl wait=0x50000 until=1 op=ge poll=64 timeout=4000",
        f"LOOP {iters} 0x0",
        "LD 0x10000 1 1 -1 -1",
        "WAITCNT 0 255",
        "ALU 2 1 1",
        "ENDLOOP",
        "EXIT",
        "ENDWAVE",
        "ENDWG",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sig_path.write_text(
        json.dumps([{"cycle": 800, "addr": "0x50000", "value": 1, "op": "set"}]),
        encoding="utf-8",
    )


def write_comm_domain_trace(path: Path, domain: str, iters: int = 120) -> None:
    lines = [
        "HEADER waves_per_wg=1",
        "WG 0",
        "WAVE 0",
        f"LOOP {iters} 0x0",
        f"LD 0x10000 1 1 -1 -1 domain={domain}",
        "WAITCNT 0 255",
        "ALU 2 1 1",
        "ENDLOOP",
        "EXIT",
        "ENDWAVE",
        "ENDWG",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_multistream_trace(path: Path) -> None:
    lines = [
        "HEADER ver=2 gpus=1 name=ms_test",
        "STREAM s0",
        "KERNEL k0 stream=s0 record=ev0",
        "WG 0",
        "WAVE 0",
        "ALU 1 0 0",
        "EXIT",
        "ENDWAVE",
        "ENDWG",
        "ENDKERNEL",
        "STREAM s1",
        "KERNEL k1 stream=s1 wait=ev0",
        "WG 0",
        "WAVE 0",
        "ALU 2 0 0",
        "EXIT",
        "ENDWAVE",
        "ENDWG",
        "ENDKERNEL",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class Layer2AccelAccuracyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BIN.exists():
            raise RuntimeError(f"Binary not found: {BIN}")
        cls.td = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.td.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()

    def test_default_has_no_layer2_output(self) -> None:
        tl = self.tmp / "default_tl.json"
        r = run_sim([
            "--arch", "mi300x", "--xcds", "4", "--cus", "4",
            "--workload", "fmha", "--kv", "8", "--ctas", "16",
            "--timeline-out", str(tl),
        ])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("[AccelL2]", r.stdout)
        self.assertNotIn("[AccelL2JSON]", r.stdout)
        data = json.loads(tl.read_text(encoding="utf-8"))
        self.assertNotIn("layer2_disclosures", data)

    def test_cli_validation(self) -> None:
        for bad in ["0", "3", "6", "16", "-2"]:
            r = run_sim(["--arch", "mi300x", "--xcds", "4", "--cus", "2", "--adaptive-xcd-scale", bad])
            self.assertNotEqual(r.returncode, 0, f"Expected failure for --adaptive-xcd-scale {bad}")
        for bad in ["0.5", "0.99", "2.01", "4.0", "nan", "inf", "abc"]:
            r = run_sim(["--arch", "mi300x", "--xcds", "4", "--cus", "2", "--fast-window", bad])
            self.assertNotEqual(r.returncode, 0, f"Expected failure for --fast-window {bad}")

    def test_m1_compute_loop_accuracy_speedup_and_disclosure(self) -> None:
        tr = self.tmp / "compute_loop.htr"
        tl = self.tmp / "m1_tl.json"
        write_compute_loop_trace(tr, n_ctas=4, waves=4, iters=600)
        base = run_sim([
            "--arch", "mi300x", "--xcds", "1", "--cus", "4", "--waves", "4",
            "--gpus", "1", "--trace", str(tr),
        ])
        self.assertEqual(base.returncode, 0, base.stderr)
        m1 = run_sim([
            "--arch", "mi300x", "--xcds", "1", "--cus", "4", "--waves", "4",
            "--gpus", "1", "--trace", str(tr),
            "--steady-early-stop",
            "--timeline-out", str(tl),
        ])
        self.assertEqual(m1.returncode, 0, m1.stderr)

        c_base = parse_cycles(base.stdout)
        c_m1 = parse_cycles(m1.stdout)
        w_base = parse_windows(base.stdout)
        w_m1 = parse_windows(m1.stdout)
        err = rel_err_pct(c_m1, c_base)
        self.assertLessEqual(err, 1.0, f"M1 cycle error {err:.4f}% > 1.0% (base={c_base}, m1={c_m1})")
        self.assertLess(w_m1, w_base * 0.5, f"M1 should reduce windows sharply ({w_m1} vs {w_base})")

        self.assertIn("m1_steady_state_early_stop", m1.stdout)
        ds = parse_disclosures_stdout(m1.stdout)
        self.assertEqual(len(ds), 1)
        d = ds[0]
        self.assertEqual(d["policy"], "M1")
        self.assertIn("m1_steady_state_early_stop", d["code"])
        self.assertLess(d["sampled_iters"], d["total_iters"])
        self.assertLess(d["cv_max"], 0.005)
        self.assertGreater(d["extrapolated_cycles"], 0)

        tl_json = json.loads(tl.read_text(encoding="utf-8"))
        self.assertIn("layer2_disclosures", tl_json)
        self.assertEqual(tl_json["layer2_disclosures"][0]["code"], "l1.accel.m1_steady_state_early_stop")
        print(
            f"[PASS M1 compute] exact={c_base} m1={c_m1} err={err:.4f}% "
            f"windows={w_base}->{w_m1} ({w_base / max(1, w_m1):.2f}x) "
            f"sampled={d['sampled_iters']}/{d['total_iters']} cv_max={d['cv_max']:.6f}"
        )

    def test_m1_hard_skips_comm_sync_zero_diff(self) -> None:
        cases = []
        p_atom = self.tmp / "comm_atomic.htr"
        write_comm_atomic_trace(p_atom)
        cases.append(("atomic", ["--trace", str(p_atom)], []))

        p_sdma = self.tmp / "comm_sdma.htr"
        write_comm_sdma_trace(p_sdma)
        cases.append(("sdma", ["--trace", str(p_sdma)], []))

        p_ev = self.tmp / "comm_event.htr"
        p_sig = self.tmp / "comm_sig.json"
        write_comm_event_wait_trace(p_ev, p_sig)
        cases.append(("cbr_event", ["--trace", str(p_ev), "--signal-events", str(p_sig)], []))

        for dom in ("xgmi", "rdma", "sharp"):
            p_dom = self.tmp / f"comm_{dom}.htr"
            write_comm_domain_trace(p_dom, dom)
            cases.append((f"dom_{dom}", ["--trace", str(p_dom)], []))

        p_ms = self.tmp / "multistream.htr"
        write_multistream_trace(p_ms)
        cases.append(("multistream", ["--trace", str(p_ms)], []))

        for name, extra, _ in cases:
            common = ["--arch", "mi300x", "--xcds", "1", "--cus", "2", "--waves", "2", "--gpus", "1", *extra]
            base = run_sim(common)
            self.assertEqual(base.returncode, 0, f"{name} base failed: {base.stderr}")
            m1 = run_sim([*common, "--steady-early-stop"])
            self.assertEqual(m1.returncode, 0, f"{name} m1 failed: {m1.stderr}")
            c_base = parse_cycles(base.stdout)
            c_m1 = parse_cycles(m1.stdout)
            self.assertEqual(c_m1, c_base, f"M1 {name} must have 0.00% diff ({c_m1} vs {c_base})")
            self.assertIn("m1_skipped_comm_sync", m1.stdout, f"M1 {name} missing disclosure")
            ds = parse_disclosures_stdout(m1.stdout)
            self.assertTrue(any("m1_skipped_comm_sync" in d["code"] for d in ds), ds)
            print(f"[PASS M1 skip:{name}] cycles={c_base} diff=0.00% code={ds[0]['code']}")

    def test_m2_symmetric_compute_accuracy_and_disclosure(self) -> None:
        common = [
            "--arch", "mi300x", "--gpus", "1", "--xcds", "4", "--cus", "4", "--waves", "4",
            "--workload", "fmha", "--kv", "12", "--ctas", "32", "--remote", "0",
        ]
        base = run_sim(common)
        self.assertEqual(base.returncode, 0, base.stderr)
        m2 = run_sim([*common, "--adaptive-xcd-scale", "2"])
        self.assertEqual(m2.returncode, 0, m2.stderr)

        c_base = parse_cycles(base.stdout)
        c_m2 = parse_cycles(m2.stdout)
        err = rel_err_pct(c_m2, c_base)
        self.assertLessEqual(err, 1.0, f"M2 cycle error {err:.4f}% > 1.0% (base={c_base}, m2={c_m2})")
        self.assertEqual(parse_insts(m2.stdout), parse_insts(base.stdout))
        self.assertEqual(parse_ctas(m2.stdout), parse_ctas(base.stdout))

        ds = parse_disclosures_stdout(m2.stdout)
        d = ds[0]
        self.assertEqual(d["policy"], "M2")
        self.assertEqual(d["code"], "l1.accel.m2_adaptive_xcd_scale")
        self.assertEqual(d["scale"], 2)
        self.assertEqual(d["active_xcds"], 2)
        self.assertEqual(d["orig_xcds"], 4)
        print(
            f"[PASS M2 fmha S=2] exact={c_base} m2={c_m2} err={err:.4f}% "
            f"host={parse_host_ms(base.stdout):.1f}ms->{parse_host_ms(m2.stdout):.1f}ms"
        )

    def test_m2_hard_skips_comm_and_indivisible_zero_diff(self) -> None:
        p_atom = self.tmp / "m2_atomic.htr"
        write_comm_atomic_trace(p_atom)
        common_atom = ["--arch", "mi300x", "--gpus", "1", "--xcds", "4", "--cus", "2", "--waves", "2", "--trace", str(p_atom)]
        base_a = run_sim(common_atom)
        m2_a = run_sim([*common_atom, "--adaptive-xcd-scale", "2"])
        self.assertEqual(base_a.returncode, 0, base_a.stderr)
        self.assertEqual(m2_a.returncode, 0, m2_a.stderr)
        self.assertEqual(parse_cycles(m2_a.stdout), parse_cycles(base_a.stdout))
        ds_a = parse_disclosures_stdout(m2_a.stdout)
        self.assertIn("m2_skipped_comm_sync", ds_a[0]["code"])

        # Indivisible XCD count (3 % 2 != 0)
        common_odd = [
            "--arch", "mi300x", "--gpus", "1", "--xcds", "3", "--cus", "2", "--waves", "4",
            "--workload", "fmha", "--kv", "8", "--ctas", "12", "--remote", "0",
        ]
        base_o = run_sim(common_odd)
        m2_o = run_sim([*common_odd, "--adaptive-xcd-scale", "2"])
        self.assertEqual(base_o.returncode, 0, base_o.stderr)
        self.assertEqual(m2_o.returncode, 0, m2_o.stderr)
        self.assertEqual(parse_cycles(m2_o.stdout), parse_cycles(base_o.stdout))
        ds_o = parse_disclosures_stdout(m2_o.stdout)
        self.assertEqual(ds_o[0]["code"], "l1.accel.m2_skipped_xcd_not_divisible")

        # Multi-GPU explicit sym=0
        common_mg = [
            "--arch", "mi300x", "--gpus", "2", "--sym", "0", "--xcds", "2", "--cus", "2", "--waves", "4",
            "--workload", "fmha", "--kv", "6", "--ctas", "8", "--remote", "0",
        ]
        base_mg = run_sim(common_mg)
        m2_mg = run_sim([*common_mg, "--adaptive-xcd-scale", "2"])
        self.assertEqual(base_mg.returncode, 0, base_mg.stderr)
        self.assertEqual(m2_mg.returncode, 0, m2_mg.stderr)
        self.assertEqual(parse_cycles(m2_mg.stdout), parse_cycles(base_mg.stdout))
        ds_mg = parse_disclosures_stdout(m2_mg.stdout)
        self.assertIn("m2_skipped_comm_sync", ds_mg[0]["code"])
        print("[PASS M2 skips] atomic/indivisible/multi-gpu all 0.00% diff with disclosures")

    def test_m4_compute_accuracy_and_event_fallback_zero_diff(self) -> None:
        tr = self.tmp / "m4_compute.htr"
        write_compute_loop_trace(tr, n_ctas=4, waves=4, iters=300)
        common = ["--arch", "mi300x", "--xcds", "1", "--cus", "4", "--waves", "4", "--gpus", "1", "--trace", str(tr)]
        base = run_sim(common)
        m4 = run_sim([*common, "--fast-window", "2.0"])
        self.assertEqual(base.returncode, 0, base.stderr)
        self.assertEqual(m4.returncode, 0, m4.stderr)
        c_base = parse_cycles(base.stdout)
        c_m4 = parse_cycles(m4.stdout)
        w_base = parse_windows(base.stdout)
        w_m4 = parse_windows(m4.stdout)
        err = rel_err_pct(c_m4, c_base)
        self.assertLessEqual(err, 1.0, f"M4 cycle error {err:.4f}% > 1.0% (base={c_base}, m4={c_m4})")
        self.assertLess(w_m4, w_base, f"M4 should reduce window count ({w_m4} vs {w_base})")

        ds = parse_disclosures_stdout(m4.stdout)
        d = ds[0]
        self.assertEqual(d["policy"], "M4")
        self.assertEqual(d["fast_window_mult"], 2.0)
        self.assertGreater(d["fast_windows"], 0)
        self.assertEqual(d["fallback_to_1x_events"], 0)
        print(
            f"[PASS M4 compute] exact={c_base} m4={c_m4} err={err:.4f}% "
            f"windows={w_base}->{w_m4} ({w_base / max(1, w_m4):.2f}x)"
        )

        # Event/wait trace must auto-drop to 1.0x with 0.00% diff
        p_ev = self.tmp / "m4_event.htr"
        p_sig = self.tmp / "m4_sig.json"
        write_comm_event_wait_trace(p_ev, p_sig)
        common_ev = [
            "--arch", "mi300x", "--xcds", "1", "--cus", "2", "--waves", "2", "--gpus", "1",
            "--trace", str(p_ev), "--signal-events", str(p_sig),
        ]
        base_ev = run_sim(common_ev)
        m4_ev = run_sim([*common_ev, "--fast-window", "2.0"])
        self.assertEqual(base_ev.returncode, 0, base_ev.stderr)
        self.assertEqual(m4_ev.returncode, 0, m4_ev.stderr)
        self.assertEqual(parse_cycles(m4_ev.stdout), parse_cycles(base_ev.stdout))
        ds_ev = parse_disclosures_stdout(m4_ev.stdout)
        self.assertEqual(ds_ev[0]["policy"], "M4")
        self.assertEqual(ds_ev[0]["fast_windows"], 0)
        self.assertGreater(ds_ev[0]["fallback_to_1x_events"], 0)
        print(
            f"[PASS M4 event fallback] cycles={parse_cycles(base_ev.stdout)} diff=0.00% "
            f"fallback_to_1x_events={ds_ev[0]['fallback_to_1x_events']}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
