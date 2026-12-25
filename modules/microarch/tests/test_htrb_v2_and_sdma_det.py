"""Tests for Round 7: SDMA cross-XCD determinism, .htrb v2 64B-aligned mmap, and waiter indexing."""
from __future__ import annotations

import os
import re
import struct
import sys
import tempfile
import time
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
MICROARCH_DIR = os.path.dirname(TESTS_DIR)
MODULES_DIR = os.path.dirname(MICROARCH_DIR)
REPO_ROOT = os.path.dirname(MODULES_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.microarch.python import htrb_codec, runner

BIN = runner.find_binary("cpu")


def _strip_host_timing(text: str, trace_path: str = "") -> str:
    """Normalize only host wall-clock timing (and optional trace path) printed by heterosim_cpu."""
    text = re.sub(r"\|\s+host\s+[0-9.]+\s+ms", "| host <T> ms", text)
    text = re.sub(r"host_ms=[0-9.]+", "host_ms=<T>", text)
    text = re.sub(r"elapsed_s=[0-9.]+", "elapsed_s=<T>", text)
    if trace_path:
        text = text.replace(trace_path, "<TRACE>")
    return text


def _run_cold(cmd: list[str], extra_env: dict[str, str] | None = None) -> tuple[str, float]:
    env = os.environ.copy()
    env["HSIM_DISABLE_SERVER"] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    proc = runner.run_microarch_cmd(cmd, env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(f"cmd failed rc={proc.returncode}: {cmd}\nstderr={proc.stderr}\nstdout={proc.stdout}")
    return proc.stdout, dt


def _parse_cycles(stdout: str) -> int:
    m = re.search(r"cycles\s+(\d+)", stdout)
    if not m:
        m = re.search(r"cycles=(\d+)", stdout)
    if not m:
        raise AssertionError(f"cannot parse cycles from stdout:\n{stdout}")
    return int(m.group(1))


def _write_multi_xcd_sdma_htr(path: str) -> None:
    lines = [
        "HEADER schema_ver=2 arch=mi300x grid=8 block=64 name=sdma_cross_xcd_det",
    ]
    # 4 XCDs on the same GPU (gpu=0) concurrently issuing SDMA / SDMA_BCST / SDMA_ATOMIC / SDMA_QUIET
    # against peer GPU 1 and GPU 2, exercising cross-XCD engine pool & quiet ordering determinism.
    for xcd in range(4):
        for wg_i in range(2):
            base = 0x10000000 + (xcd * 2 + wg_i) * 0x100000
            lines.append(f"WG gpu=0 xcd={xcd} vgprs=32 lds=0")
            lines.append("  WAVE")
            for k in range(3):
                src = base + k * 0x4000
                dst = 0x30000000 + (xcd * 4 + k) * 0x10000
                lines.append(f"    SDMA 0x{src:x} 0x{dst:x} 16384 peer=1 vc=bulk signal=0xfc0000{xcd:02x}{k:02x}:1")
            lines.append(
                f"    SDMA_BCST 0x{base:x} 0x{0x40000000 + xcd * 0x10000:x} "
                f"0x{0x41000000 + xcd * 0x10000:x} 8192 peer=1 peer2=2 vc=bulk"
            )
            lines.append(f"    SDMA_ATOMIC 0xfc0001{xcd:02x}{wg_i:02x} peer=1 signal=1 vc=lat")
            lines.append("    SDMA_QUIET")
            lines.append("    ALU 4 1 0")
            lines.append("    EXIT")
            lines.append("  ENDWAVE")
            lines.append("ENDWG")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_rich_htr_for_htrb(path: str, repeat_wgs: int = 16) -> None:
    lines = [
        "HEADER schema_ver=2 arch=mi300x grid=16 block=128 k_tile_scale=1.5 name=htrb_v2_parity",
        "REGION 0x30000000 0x02000000 domain=xgmi gpu=1",
        "TEMPLATE t_main",
        "  PHASE load_phase",
        "  LD 0x10000000 4 nt pattern=strided stride=256",
        "  LD 0x10010000 4 sc0 pattern=gather(4)",
        "  ADDRTABLE pc=0x0 0x10000000 0x10000200 0x10000400 0x10000600",
        "  PHASE compute_phase",
        "  ALU 6 2 1",
        "  MFMA 8 1 0",
        "  ST 0x30000000 2 sc0 grp=0",
        "  WAITCNT 0 -1",
        "  EXIT",
        "ENDTEMPLATE",
    ]
    for i in range(repeat_wgs):
        xcd = i % 4
        lines.append(f"WG gpu=0 xcd={xcd} vgprs=64 lds=4096")
        lines.append(f"  WAVE_FROM t_main off0=0x{i * 4096:x} peers=1 scales=1.0")
        lines.append("  WAVE")
        lines.append("    ADDRTABLE pc=0x0 0x20000000 0x20000100 0x20000200 0x20000300")
        # Include enough instructions so the compiled .htrb v2 file comfortably exceeds 4096 bytes (mmap path).
        for j in range(16):
            pat = "broadcast" if (j % 3 == 0) else ("strided" if (j % 3 == 1) else "gather(2)")
            extra = " stride=128" if pat == "strided" else ""
            lines.append(f"    LD 0x{0x20000000 + j * 1024 + i * 64:x} 2 nt pattern={pat}{extra}")
            lines.append("    ALU 2 1 0")
        lines.append("    ST 0x20040000 4 sc0")
        lines.append("    WAITCNT 0 -1")
        lines.append("    EXIT")
        lines.append("  ENDWAVE")
        lines.append("ENDWG")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


@unittest.skipUnless(os.path.isfile(BIN), f"missing binary {BIN}")
class TestHtrbV2AndSdmaDet(unittest.TestCase):
    def test_01_same_gpu_cross_xcd_sdma_thread_count_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            htr = os.path.join(td, "sdma_det.htr")
            _write_multi_xcd_sdma_htr(htr)
            for mode in ("fast", "cycle"):
                common = [
                    BIN, "--backend", "cpu", "--arch", "mi300x",
                    "--fidelity", mode, "--xcds", "4", "--cus", "4",
                    "--gpus", "3", "--sym", "0", "--sdma-engines", "2",
                    "--sdma-ctrl-cyc", "40", "--sdma-doorbell", "120",
                    "--sdma-tlb-cyc", "60", "--sdma-signal-cyc", "80",
                    "--no-cal", "--trace", htr,
                ]
                out_serial, _ = _run_cold(common + ["--backend-serial", "--threads", "1"])
                ref = _strip_host_timing(out_serial)
                ref_cyc = _parse_cycles(out_serial)
                self.assertGreater(ref_cyc, 0)
                for th in (1, 4, 8):
                    out_par, _ = _run_cold(common + ["--threads", str(th)])
                    self.assertEqual(
                        _strip_host_timing(out_par),
                        ref,
                        f"SDMA cross-XCD mismatch in mode={mode} threads={th} vs serial_t1",
                    )

    def test_02_htrb_v2_header_alignment_and_roundtrip_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            htr = os.path.join(td, "rich.htr")
            htrb_v1 = os.path.join(td, "rich_v1.htrb")
            htrb_v2 = os.path.join(td, "rich_v2.htrb")
            _write_rich_htr_for_htrb(htr, repeat_wgs=16)

            # Compile v1 (compat) and v2 (default)
            env_v1 = os.environ.copy()
            env_v1["HSIM_DISABLE_SERVER"] = "1"
            env_v1["HSIM_HTRB_VER"] = "1"
            p1 = runner.run_microarch_cmd([BIN, "--trace", htr, "--compile-htrb", htrb_v1], env=env_v1)
            self.assertEqual(p1.returncode, 0, p1.stderr)

            env_v2 = os.environ.copy()
            env_v2["HSIM_DISABLE_SERVER"] = "1"
            env_v2.pop("HSIM_HTRB_VER", None)
            p2 = runner.run_microarch_cmd([BIN, "--trace", htr, "--compile-htrb", htrb_v2], env=env_v2)
            self.assertEqual(p2.returncode, 0, p2.stderr)

            # Verify magic, versions, header size, and 64B section alignment
            self.assertTrue(htrb_codec.is_htrb(htrb_v1))
            self.assertTrue(htrb_codec.is_htrb(htrb_v2))
            self.assertEqual(htrb_codec.htrb_version(htrb_v1), 1)
            self.assertEqual(htrb_codec.htrb_version(htrb_v2), 2)

            v2_size = os.path.getsize(htrb_v2)
            self.assertGreaterEqual(v2_size, 4096, "v2 test file should exceed mmap threshold (4096B)")
            with open(htrb_v2, "rb") as f:
                hdr_bytes = f.read(64)
            self.assertEqual(len(hdr_bytes), 64)
            magic, ver, flags, inst_sz, ext_sz, n_ph, n_tm, n_wg, rsv, inst_off, ext_off, meta_off, file_bytes = (
                struct.unpack("<4sHHIIIIIIQQQQ", hdr_bytes)
            )
            self.assertEqual(magic, b"HTRB")
            self.assertEqual(ver, 2)
            self.assertEqual(flags & 1, 1)
            self.assertEqual(inst_sz, 48)
            self.assertEqual(ext_sz, 80)
            self.assertEqual(n_tm, 1)
            self.assertEqual(n_wg, 16)
            self.assertEqual(rsv, 0)
            self.assertEqual(inst_off % 64, 0)
            self.assertEqual(ext_off % 64, 0)
            self.assertEqual(meta_off % 64, 0)
            self.assertLessEqual(inst_off, ext_off)
            self.assertLessEqual(ext_off, meta_off)
            self.assertEqual(file_bytes, v2_size)

            # Verify bit-exact parity: .htr == .htrb v1 == .htrb v2 (mmap) == .htrb v2 (read fallback)
            base_cmd = [
                BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2",
                "--fidelity", "cycle", "--xcds", "4", "--cus", "4",
                "--gpus", "2", "--sym", "0", "--no-cal",
            ]
            out_htr, t_htr = _run_cold(base_cmd + ["--trace", htr])
            out_v1, t_v1 = _run_cold(base_cmd + ["--trace", htrb_v1])
            out_v2_mmap, t_v2_mmap = _run_cold(base_cmd + ["--trace", htrb_v2])
            out_v2_read, t_v2_read = _run_cold(
                base_cmd + ["--trace", htrb_v2],
                extra_env={"HSIM_HTRB_NO_MMAP": "1"},
            )
            ref = _strip_host_timing(out_htr, htr)
            self.assertEqual(_strip_host_timing(out_v1, htrb_v1), ref)
            self.assertEqual(_strip_host_timing(out_v2_mmap, htrb_v2), ref)
            self.assertEqual(_strip_host_timing(out_v2_read, htrb_v2), ref)

            # Verify compile-only timing (isolates loader overhead)
            dummy_out = os.path.join(td, "recomp.htrb")
            _, lt_htr = _run_cold([BIN, "--trace", htr, "--compile-htrb", dummy_out])
            _, lt_v1 = _run_cold([BIN, "--trace", htrb_v1, "--compile-htrb", dummy_out])
            _, lt_v2_mmap = _run_cold([BIN, "--trace", htrb_v2, "--compile-htrb", dummy_out])
            _, lt_v2_read = _run_cold(
                [BIN, "--trace", htrb_v2, "--compile-htrb", dummy_out],
                extra_env={"HSIM_HTRB_NO_MMAP": "1"},
            )
            print(
                f"[htrb_v2_bench] size_htr={os.path.getsize(htr)}B size_v1={os.path.getsize(htrb_v1)}B "
                f"size_v2={v2_size}B | sim_s: htr={t_htr:.4f} v1={t_v1:.4f} v2_mmap={t_v2_mmap:.4f} v2_read={t_v2_read:.4f} "
                f"| load_s: htr={lt_htr:.4f} v1={lt_v1:.4f} v2_mmap={lt_v2_mmap:.4f} v2_read={lt_v2_read:.4f}"
            )

    def test_03_waiter_indexing_mixed_blocking_and_polled_det(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sig = os.path.join(td, "sigs.json")
            with open(sig, "w", encoding="utf-8") as f:
                f.write(
                    '[{"cycle": 1200, "addr": "0x50000100", "value": 1, "op": "set"},'
                    ' {"cycle": 2400, "addr": "0x50000200", "value": 1, "op": "set"}]'
                )
            lines = ["HEADER schema_ver=2 arch=mi300x grid=4 block=64 name=waiter_idx_det"]
            for i in range(4):
                addr = 0x50000100 if i < 2 else 0x50000200
                poll = " poll=64" if (i % 2 == 1) else ""
                timeout = " timeout=5000" if (i == 3) else ""
                lines += [
                    f"WG gpu=0 xcd={i} vgprs=32 lds=0",
                    "  WAVE",
                    f"    LABEL spin_{i}",
                    f"    CBR spin_{i} wait=0x{addr:x} until=1 op=ge{poll}{timeout}",
                    "    ALU 2 1 0",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ]
            htr = os.path.join(td, "waiters.htr")
            with open(htr, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            base_cmd = [
                BIN, "--backend", "cpu", "--arch", "mi300x", "--fidelity", "cycle",
                "--xcds", "4", "--cus", "4", "--no-cal", "--signal-events", sig, "--trace", htr,
            ]
            out_s, _ = _run_cold(base_cmd + ["--backend-serial", "--threads", "1"])
            cyc = _parse_cycles(out_s)
            self.assertGreaterEqual(cyc, 2400)
            for th in (1, 4):
                out_p, _ = _run_cold(base_cmd + ["--threads", str(th)])
                self.assertEqual(_strip_host_timing(out_p), _strip_host_timing(out_s))


if __name__ == "__main__":
    unittest.main(verbosity=2)
