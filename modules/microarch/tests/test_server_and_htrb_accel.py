"""Tests for Round 1 Acceleration: Z1 persistent server pool, Z4 default .htrb cache, Z5 caches."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
from unittest import mock

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
MICROARCH_DIR = os.path.dirname(TESTS_DIR)
MODULES_DIR = os.path.dirname(MICROARCH_DIR)
REPO_ROOT = os.path.dirname(MODULES_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.microarch.python import htrb_codec, runner
from modules.kernel_isa.src.lockstep_layer import run_lockstep_layer_simulation

BIN = runner.find_binary("cpu")


def _strip_host_timing(text: str) -> str:
    """Normalize only host wall-clock timing fields printed by heterosim_cpu."""
    text = re.sub(r"\|\s+host\s+[0-9.]+\s+ms", "| host <T> ms", text)
    text = re.sub(r"host_ms=[0-9.]+", "host_ms=<T>", text)
    text = re.sub(r"elapsed_s=[0-9.]+", "elapsed_s=<T>", text)
    return text


def _build_heterogeneous_jobs(td: str) -> list[tuple[str, list[str], str, str]]:
    """Create 10 heterogeneous heterosim_cpu invocations across arches/modes/traces."""
    htr_small = os.path.join(td, "small.htr")
    with open(htr_small, "w", encoding="utf-8") as f:
        f.write(
            "HEADER schema_ver=2 arch=mi300x-hf grid=2 block=64 k_tile_scale=1.0 name=srv_small\n"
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
            "HEADER schema_ver=2 arch=mi355x grid=4 block=64 k_tile_scale=2.0 name=srv_loop\n"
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

    jobs: list[tuple[str, list[str], str, str]] = [
        ("gemm_mi300x_cycle", [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "cycle", "--workload", "gemm", "--xcds", "1", "--cus", "4", "--no-cal"], "mi300x", "cycle"),
        ("gemm_mi300x_fast", [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "fast", "--workload", "gemm", "--xcds", "1", "--cus", "4", "--no-cal"], "mi300x", "fast"),
        ("attn_mi355x_cycle", [BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "2", "--fidelity", "cycle", "--workload", "attn", "--xcds", "1", "--cus", "4", "--no-cal"], "mi355x", "cycle"),
        ("moe_mi300x_fast", [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "fast", "--workload", "moe", "--xcds", "1", "--cus", "4", "--no-cal"], "mi300x", "fast"),
        ("htr_small_2gpu_cycle", [BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--threads", "2", "--fidelity", "cycle", "--xcds", "1", "--cus", "4", "--sym", "0", "--gpus", "2", "--no-cal", "--trace", htr_small], "mi300x-hf", "cycle"),
        ("htr_small_2gpu_fast", [BIN, "--backend", "cpu", "--arch", "mi300x-hf", "--threads", "2", "--fidelity", "fast", "--xcds", "1", "--cus", "4", "--sym", "0", "--gpus", "2", "--no-cal", "--trace", htr_small], "mi300x-hf", "fast"),
        ("htr_loop_mi355x_cycle", [BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "2", "--fidelity", "cycle", "--xcds", "1", "--cus", "4", "--no-cal", "--trace", htr_loop], "mi355x", "cycle"),
        ("htr_loop_mi300x_cycle", [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "2", "--fidelity", "cycle", "--xcds", "1", "--cus", "4", "--no-cal", "--trace", htr_loop], "mi300x", "cycle"),
        ("gemm_mi355x_cycle_t1", [BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "1", "--fidelity", "cycle", "--workload", "gemm", "--xcds", "1", "--cus", "2", "--no-cal"], "mi355x", "cycle"),
        ("attn_mi300x_cycle_t1", [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "1", "--fidelity", "cycle", "--workload", "attn", "--xcds", "1", "--cus", "2", "--no-cal"], "mi300x", "cycle"),
    ]
    return jobs


@unittest.skipUnless(os.path.isfile(BIN), f"missing binary {BIN}")
class TestServerAndHtrbAccel(unittest.TestCase):
    def tearDown(self) -> None:
        runner._SERVER_POOL.reset_for_reuse()

    def test_01_server_vs_cold_10_jobs_bit_exact_and_speedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jobs = _build_heterogeneous_jobs(td)
            self.assertEqual(len(jobs), 10)

            cold_env = os.environ.copy()
            cold_env["OMP_WAIT_POLICY"] = "PASSIVE"
            cold_env["HSIM_DISABLE_SERVER"] = "1"

            srv_env = os.environ.copy()
            srv_env["OMP_WAIT_POLICY"] = "PASSIVE"
            srv_env.pop("HSIM_DISABLE_SERVER", None)

            # Warm up one server process start separately or measure steady-state + cold
            cold_results = []
            t_cold_0 = time.perf_counter()
            for name, cmd, arch, mode in jobs:
                p = runner.run_microarch_cmd(cmd, env=cold_env)
                cold_results.append((name, p, arch, mode))
            t_cold = time.perf_counter() - t_cold_0

            # Run via persistent server pool (includes initial daemon spawn)
            runner._SERVER_POOL.reset_for_reuse()
            srv_results = []
            t_srv_0 = time.perf_counter()
            for name, cmd, arch, mode in jobs:
                p = runner.run_microarch_cmd(cmd, env=srv_env)
                srv_results.append((name, p, arch, mode))
            t_srv = time.perf_counter() - t_srv_0

            # Also measure warm steady-state server batch
            t_srv_warm_0 = time.perf_counter()
            for _name, cmd, _arch, _mode in jobs:
                pw = runner.run_microarch_cmd(cmd, env=srv_env)
                self.assertEqual(pw.returncode, 0)
            t_srv_warm = time.perf_counter() - t_srv_warm_0

            for (c_name, c_p, arch, mode), (s_name, s_p, _sa, _sm) in zip(cold_results, srv_results):
                self.assertEqual(c_name, s_name)
                self.assertEqual(c_p.returncode, 0, f"{c_name} cold failed: {c_p.stderr}\n{c_p.stdout}")
                self.assertEqual(s_p.returncode, 0, f"{s_name} server failed: {s_p.stderr}\n{s_p.stdout}")
                self.assertEqual(_strip_host_timing(s_p.stdout), _strip_host_timing(c_p.stdout), f"stdout mismatch on {c_name}")
                self.assertEqual(_strip_host_timing(s_p.stderr), _strip_host_timing(c_p.stderr), f"stderr mismatch on {c_name}")

                m_c = runner.parse_microarch_output(c_p.stdout, arch, mode)
                m_s = runner.parse_microarch_output(s_p.stdout, arch, mode)
                for field in (
                    "cycles", "wall_us", "insts", "ctas", "reqs", "ipc",
                    "l1_hit", "l1_merge", "l1_miss", "l1_bypass",
                    "l2_hit", "l2_merge", "l2_wb", "ic_hit", "hbm", "remote",
                    "simt_div", "oc_dispatched", "rf_rd_bank_conflicts", "rf_wb_bank_conflicts",
                    "power_w", "stalls", "inst_mix", "fabric_telemetry",
                ):
                    self.assertEqual(getattr(m_s, field), getattr(m_c, field), f"{c_name}.{field} mismatch")

            speedup_inc_spawn = (t_cold / t_srv) if t_srv > 0 else 0.0
            speedup_warm = (t_cold / t_srv_warm) if t_srv_warm > 0 else 0.0
            print(
                f"\n[BENCH Z1] 10 heterogeneous jobs: cold={t_cold*1000:.1f}ms, "
                f"server(incl spawn)={t_srv*1000:.1f}ms ({speedup_inc_spawn:.2f}x), "
                f"server(warm)={t_srv_warm*1000:.1f}ms ({speedup_warm:.2f}x)"
            )

    def test_02_server_error_and_recovery_resilience(self) -> None:
        env = os.environ.copy()
        env["OMP_WAIT_POLICY"] = "PASSIVE"
        env.pop("HSIM_DISABLE_SERVER", None)

        good_cmd = [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "1", "--fidelity", "fast", "--workload", "gemm", "--xcds", "1", "--cus", "2", "--no-cal"]
        bad_cmd = [BIN, "--definitely-invalid-flag-xyz", "--trace", "/nonexistent/file.htr"]

        p1 = runner.run_microarch_cmd(good_cmd, env=env)
        self.assertEqual(p1.returncode, 0)

        p_bad = runner.run_microarch_cmd(bad_cmd, env=env)
        self.assertNotEqual(p_bad.returncode, 0)

        # Next valid request must still succeed cleanly with identical cycles
        p2 = runner.run_microarch_cmd(good_cmd, env=env)
        self.assertEqual(p2.returncode, 0)
        m1 = runner.parse_microarch_output(p1.stdout, "mi300x", "fast")
        m2 = runner.parse_microarch_output(p2.stdout, "mi300x", "fast")
        self.assertEqual(m1.cycles, m2.cycles)

        # Verify fallback on dead worker mid-stream
        with mock.patch.object(runner._ServerWorker, "request", side_effect=BrokenPipeError("simulated crash")):
            p_fb = runner.run_microarch_cmd(good_cmd, env=env)
            self.assertEqual(p_fb.returncode, 0)
            m_fb = runner.parse_microarch_output(p_fb.stdout, "mi300x", "fast")
            self.assertEqual(m_fb.cycles, m1.cycles)

    def test_03_lockstep_default_emit_htrb_roundtrip_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            htrb_cache = os.path.join(td, "htrb_cache")
            out_htrb = os.path.join(td, "run_htrb")
            out_htr = os.path.join(td, "run_htr")

            with mock.patch.dict(os.environ, {"HSIM_HTRB_CACHE_DIR": htrb_cache}, clear=False):
                os.environ.pop("HSIM_DISABLE_HTRB", None)
                rep_htrb = run_lockstep_layer_simulation(
                    out_dir=out_htrb,
                    num_gpus=4,
                    gpus_per_node=8,
                    gpu_arch="mi300x",
                    batch_tokens=16,
                    hidden_dim=7168,
                    phase="decode",
                    skew_factor=2.0,
                    fidelity="cycle",
                    xcds_override=1,
                    cus_override=2,
                    max_ctas_per_rank=2,
                    timeout_sec=120,
                    bin_path=BIN,
                )

            with open(os.path.join(out_htrb, "lockstep_manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertTrue(
                all(str(k["trace"]).endswith(".htrb") and htrb_codec.is_htrb(k["trace"]) for k in manifest["kernels"]),
                "default emit_htrb=True should emit valid .htrb entries in manifest",
            )

            with mock.patch.dict(os.environ, {"HSIM_DISABLE_HTRB": "1"}, clear=False):
                rep_htr = run_lockstep_layer_simulation(
                    out_dir=out_htr,
                    num_gpus=4,
                    gpus_per_node=8,
                    gpu_arch="mi300x",
                    batch_tokens=16,
                    hidden_dim=7168,
                    phase="decode",
                    skew_factor=2.0,
                    fidelity="cycle",
                    xcds_override=1,
                    cus_override=2,
                    max_ctas_per_rank=2,
                    timeout_sec=120,
                    bin_path=BIN,
                )

            self.assertEqual(rep_htrb["total_cycles"], rep_htr["total_cycles"])
            self.assertEqual(rep_htrb["kernel_count"], rep_htr["kernel_count"])
            self.assertEqual(len(rep_htrb["records"]), len(rep_htr["records"]))
            for r_b, r_t in zip(rep_htrb["records"], rep_htr["records"]):
                self.assertEqual(r_b["start_cycle"], r_t["start_cycle"])
                self.assertEqual(r_b["end_cycle"], r_t["end_cycle"])
                self.assertEqual(r_b["stall_event"], r_t["stall_event"])

    def test_04_get_or_compile_htrb_content_hash_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_dir = os.path.join(td, "cache")
            htr_a = os.path.join(td, "a.htr")
            htr_b = os.path.join(td, "b.htr")
            content = (
                "HEADER schema_ver=2 arch=mi300x-hf grid=1 block=64 k_tile_scale=1.0 name=cache_t\n"
                "WG gpu=0 xcd=0 vgprs=16 lds=0\n"
                "  WAVE\n    ALU 1 0 0\n    EXIT\n  ENDWAVE\n"
                "ENDWG\n"
            )
            with open(htr_a, "w", encoding="utf-8") as f:
                f.write(content)
            with open(htr_b, "w", encoding="utf-8") as f:
                f.write(content)

            real_compile = htrb_codec.compile_htr_to_htrb
            with mock.patch.object(htrb_codec, "compile_htr_to_htrb", wraps=real_compile) as spy:
                p1 = htrb_codec.get_or_compile_htrb(htr_a, cache_dir=cache_dir, sim_bin=BIN)
                p2 = htrb_codec.get_or_compile_htrb(htr_b, cache_dir=cache_dir, sim_bin=BIN)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(p1, p2)
                self.assertTrue(htrb_codec.is_htrb(p1))

            with mock.patch.dict(os.environ, {"HSIM_DISABLE_HTRB": "1"}, clear=False):
                self.assertEqual(htrb_codec.get_or_compile_htrb(htr_a, cache_dir=cache_dir, sim_bin=BIN), htr_a)

    def test_05_file_sig_cache_hardlink_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "trace_orig.htr")
            link = os.path.join(td, "trace_hardlink.htr")
            with open(src, "wb") as f:
                f.write(b"HEADER schema_ver=2 arch=mi300x\n" * 64)
            os.link(src, link)

            with runner._RESULT_CACHE_LOCK:
                runner._FILE_SIG_CACHE.clear()

            sig1 = runner._file_signature(src)
            self.assertTrue(sig1)

            with mock.patch.object(runner.hashlib, "sha1", side_effect=AssertionError("sha1 must not run on hardlink cache hit")):
                sig2 = runner._file_signature(link)
            self.assertEqual(sig1, sig2)

    def test_06_lockstep_cache_max_env_default(self) -> None:
        from modules.kernel_isa.src.io_oracle_mixin import L2IoCoSimMixin

        class _Dummy(L2IoCoSimMixin):
            pass

        d = _Dummy()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HSIM_LOCKSTEP_CACHE_MAX", None)
            d._init_io_cosim()
            self.assertEqual(d._lockstep_cache_max, 4096)

        with mock.patch.dict(os.environ, {"HSIM_LOCKSTEP_CACHE_MAX": "256"}, clear=False):
            d._init_io_cosim()
            self.assertEqual(d._lockstep_cache_max, 256)

        with mock.patch.dict(os.environ, {"HSIM_LOCKSTEP_CACHE_MAX": "4"}, clear=False):
            d._init_io_cosim()
            self.assertEqual(d._lockstep_cache_max, 16)

        with mock.patch.dict(os.environ, {"HSIM_LOCKSTEP_CACHE_MAX": "notanint"}, clear=False):
            d._init_io_cosim()
            self.assertEqual(d._lockstep_cache_max, 4096)

    def test_07_server_pool_key_isolation_and_bounds(self) -> None:
        pool = runner.MicroarchServerPool(max_per_key=2, max_total=3)
        k1 = pool._make_key(BIN, os.getcwd(), {"HSIM_FOO": "1", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin"})
        k2 = pool._make_key(BIN, os.getcwd(), {"HSIM_FOO": "2", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin"})
        k3 = pool._make_key(BIN, os.getcwd(), {"HSIM_FOO": "1", "OMP_NUM_THREADS": "4", "PATH": "/usr/bin"})
        k4 = pool._make_key(BIN, "/tmp", {"HSIM_FOO": "1", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin"})
        k5 = pool._make_key(BIN, os.getcwd(), {"HSIM_FOO": "1", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin"})
        self.assertEqual(k1, k5)
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k1, k4)
        self.assertEqual(pool.max_per_key, 2)
        self.assertEqual(pool.max_total, 3)
        pool.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
