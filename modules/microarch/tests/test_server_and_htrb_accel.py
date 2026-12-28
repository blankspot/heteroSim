"""Tests for Round 1 Acceleration: Z1 persistent server pool, Z4 default .htrb cache, Z5 caches."""
from __future__ import annotations

import json
import os
import re
import shutil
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

    def test_08_batch_rpc_10_jobs_bit_exact_and_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jobs = _build_heterogeneous_jobs(td)
            cmds = [cmd for _name, cmd, _arch, _mode in jobs]
            self.assertEqual(len(cmds), 10)

            cold_env = os.environ.copy()
            cold_env["OMP_WAIT_POLICY"] = "PASSIVE"
            cold_env["HSIM_DISABLE_SERVER"] = "1"

            srv_env = os.environ.copy()
            srv_env["OMP_WAIT_POLICY"] = "PASSIVE"
            srv_env.pop("HSIM_DISABLE_SERVER", None)

            t_cold_0 = time.perf_counter()
            cold_results = [runner.run_microarch_cmd(cmd, env=cold_env) for cmd in cmds]
            t_cold = time.perf_counter() - t_cold_0

            runner._SERVER_POOL.reset_for_reuse()
            t_srv_0 = time.perf_counter()
            srv_results = [runner.run_microarch_cmd(cmd, env=srv_env) for cmd in cmds]
            t_srv = time.perf_counter() - t_srv_0

            t_srv_warm_0 = time.perf_counter()
            srv_warm_results = [runner.run_microarch_cmd(cmd, env=srv_env) for cmd in cmds]
            t_srv_warm = time.perf_counter() - t_srv_warm_0

            runner._SERVER_POOL.reset_for_reuse()
            real_req_batch = runner._ServerWorker.request_batch
            with mock.patch.object(runner._ServerWorker, "request_batch", autospec=True, side_effect=real_req_batch) as spy_batch:
                t_bat_0 = time.perf_counter()
                bat_results = runner.run_microarch_batch(cmds, env=srv_env)
                t_bat = time.perf_counter() - t_bat_0
                self.assertEqual(spy_batch.call_count, 1)

                t_bat_warm_0 = time.perf_counter()
                bat_warm_results = runner.run_microarch_batch(cmds, env=srv_env)
                t_bat_warm = time.perf_counter() - t_bat_warm_0
                self.assertEqual(spy_batch.call_count, 2)

            self.assertEqual(len(bat_results), len(jobs))
            self.assertEqual(len(bat_warm_results), len(jobs))
            for (name, _cmd, arch, mode), p_c, p_s, p_sw, p_b, p_bw in zip(
                jobs, cold_results, srv_results, srv_warm_results, bat_results, bat_warm_results
            ):
                for label, proc in (
                    ("cold", p_c),
                    ("single", p_s),
                    ("single_warm", p_sw),
                    ("batch", p_b),
                    ("batch_warm", p_bw),
                ):
                    self.assertEqual(proc.returncode, 0, f"{name} ({label}) failed: {proc.stderr}\n{proc.stdout}")
                norm_c_out = _strip_host_timing(p_c.stdout)
                norm_c_err = _strip_host_timing(p_c.stderr)
                self.assertEqual(_strip_host_timing(p_s.stdout), norm_c_out, f"single stdout mismatch on {name}")
                self.assertEqual(_strip_host_timing(p_b.stdout), norm_c_out, f"batch stdout mismatch on {name}")
                self.assertEqual(_strip_host_timing(p_bw.stdout), norm_c_out, f"batch_warm stdout mismatch on {name}")
                self.assertEqual(_strip_host_timing(p_s.stderr), norm_c_err, f"single stderr mismatch on {name}")
                self.assertEqual(_strip_host_timing(p_b.stderr), norm_c_err, f"batch stderr mismatch on {name}")

                m_c = runner.parse_microarch_output(p_c.stdout, arch, mode)
                m_s = runner.parse_microarch_output(p_s.stdout, arch, mode)
                m_b = runner.parse_microarch_output(p_b.stdout, arch, mode)
                for field in (
                    "cycles", "wall_us", "insts", "ctas", "reqs", "ipc",
                    "l1_hit", "l1_merge", "l1_miss", "l1_bypass",
                    "l2_hit", "l2_merge", "l2_wb", "ic_hit", "hbm", "remote",
                    "simt_div", "oc_dispatched", "rf_rd_bank_conflicts", "rf_wb_bank_conflicts",
                    "power_w", "stalls", "inst_mix", "fabric_telemetry",
                ):
                    self.assertEqual(getattr(m_b, field), getattr(m_c, field), f"{name}.{field} batch vs cold mismatch")
                    self.assertEqual(getattr(m_b, field), getattr(m_s, field), f"{name}.{field} batch vs single mismatch")

            print(
                f"\n[BENCH R11 BATCH-RPC] 10 heterogeneous jobs: "
                f"cold={t_cold*1000:.1f}ms | "
                f"single={t_srv*1000:.1f}ms (warm {t_srv_warm*1000:.1f}ms, {t_cold/t_srv_warm:.2f}x) | "
                f"batch={t_bat*1000:.1f}ms (warm {t_bat_warm*1000:.1f}ms, {t_cold/t_bat_warm:.2f}x vs cold, {t_srv_warm/t_bat_warm:.2f}x vs single)"
            )

    def test_09_batch_rpc_mixed_valid_invalid_and_raw_isolation(self) -> None:
        cold_env = os.environ.copy()
        cold_env["OMP_WAIT_POLICY"] = "PASSIVE"
        cold_env["HSIM_DISABLE_SERVER"] = "1"

        srv_env = os.environ.copy()
        srv_env["OMP_WAIT_POLICY"] = "PASSIVE"
        srv_env.pop("HSIM_DISABLE_SERVER", None)

        good_a = [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "1", "--fidelity", "cycle", "--workload", "gemm", "--xcds", "1", "--cus", "2", "--no-cal"]
        bad_cli = [BIN, "--definitely-invalid-flag-xyz", "--trace", "/nonexistent/file.htr"]
        good_b = [BIN, "--backend", "cpu", "--arch", "mi355x", "--threads", "1", "--fidelity", "fast", "--workload", "attn", "--xcds", "1", "--cus", "2", "--no-cal"]

        cold_a = runner.run_microarch_cmd(good_a, env=cold_env)
        cold_b = runner.run_microarch_cmd(good_b, env=cold_env)
        self.assertEqual(cold_a.returncode, 0)
        self.assertEqual(cold_b.returncode, 0)

        bat = runner.run_microarch_batch([good_a, bad_cli, good_b, good_a], env=srv_env)
        self.assertEqual(len(bat), 4)
        self.assertEqual(bat[0].returncode, 0)
        self.assertNotEqual(bat[1].returncode, 0)
        self.assertEqual(bat[2].returncode, 0)
        self.assertEqual(bat[3].returncode, 0)
        self.assertEqual(_strip_host_timing(bat[0].stdout), _strip_host_timing(cold_a.stdout))
        self.assertEqual(_strip_host_timing(bat[2].stdout), _strip_host_timing(cold_b.stdout))
        self.assertEqual(_strip_host_timing(bat[3].stdout), _strip_host_timing(cold_a.stdout))

        # Raw NDJSON protocol edge cases: nested --server, non-object, empty obj, non-string argv, cmd inside batch
        worker = runner._ServerWorker(BIN, ("raw",), srv_env, os.getcwd())
        try:
            empty_resp = worker._send_and_recv({"batch": []}, timeout=30.0, timeout_cmd=[BIN])
            self.assertEqual(empty_resp, {"results": []})

            mixed_payload = {
                "batch": [
                    {"argv": good_a[1:]},
                    {"argv": ["--server"]},
                    123,
                    {},
                    {"argv": [42]},
                    {"argv": ["a\x00b"]},
                    {"cmd": "quit"},
                    {"argv": good_b[1:]},
                ]
            }
            resp = worker._send_and_recv(mixed_payload, timeout=30.0, timeout_cmd=[BIN])
            results = resp["results"]
            self.assertEqual(len(results), 8)
            self.assertEqual(results[0]["rc"], 0)
            self.assertEqual(_strip_host_timing(results[0]["stdout"]), _strip_host_timing(cold_a.stdout))
            for slot in (1, 2, 3, 4, 5, 6):
                self.assertEqual(results[slot]["rc"], 2, f"slot {slot} should be rejected with rc=2: {results[slot]}")
            self.assertEqual(results[7]["rc"], 0)
            self.assertEqual(_strip_host_timing(results[7]["stdout"]), _strip_host_timing(cold_b.stdout))
        finally:
            worker.close(graceful=True)

    def test_10_batch_rpc_fallbacks(self) -> None:
        self.assertEqual(runner.run_microarch_batch([]), [])

        good = [BIN, "--backend", "cpu", "--arch", "mi300x", "--threads", "1", "--fidelity", "fast", "--workload", "gemm", "--xcds", "1", "--cus", "2", "--no-cal"]
        ref = runner.run_microarch_cmd(good)
        self.assertEqual(ref.returncode, 0)
        ref_out = _strip_host_timing(ref.stdout)

        # 1) HSIM_DISABLE_SERVER=1 falls back without using request_batch
        with mock.patch.dict(os.environ, {"HSIM_DISABLE_SERVER": "1"}, clear=False):
            with mock.patch.object(runner._ServerWorker, "request_batch", side_effect=AssertionError("must not call batch RPC")):
                res = runner.run_microarch_batch([good, good])
        self.assertEqual(len(res), 2)
        self.assertEqual([r.returncode for r in res], [0, 0])
        self.assertEqual(_strip_host_timing(res[0].stdout), ref_out)
        self.assertEqual(_strip_host_timing(res[1].stdout), ref_out)

        # 2) Heterogeneous binaries fall back to per-command run_microarch_cmd
        with tempfile.TemporaryDirectory() as td:
            bin_copy = os.path.join(td, "heterosim_cpu_alt")
            shutil.copy2(BIN, bin_copy)
            os.chmod(bin_copy, 0o755)
            good_alt = [bin_copy] + good[1:]
            env = os.environ.copy()
            env.pop("HSIM_DISABLE_SERVER", None)
            with mock.patch.object(runner._ServerWorker, "request_batch", side_effect=AssertionError("must not batch heterogeneous binaries")):
                res_het = runner.run_microarch_batch([good, good_alt], env=env)
            self.assertEqual([r.returncode for r in res_het], [0, 0])
            self.assertEqual(_strip_host_timing(res_het[0].stdout), ref_out)
            self.assertEqual(_strip_host_timing(res_het[1].stdout), ref_out)

        # 3) Server pipe crash during request_batch falls back cleanly
        env = os.environ.copy()
        env.pop("HSIM_DISABLE_SERVER", None)
        with mock.patch.object(runner._ServerWorker, "request_batch", side_effect=BrokenPipeError("simulated crash")):
            res_fb = runner.run_microarch_batch([good, good], env=env)
        self.assertEqual([r.returncode for r in res_fb], [0, 0])
        self.assertEqual(_strip_host_timing(res_fb[0].stdout), ref_out)
        self.assertEqual(_strip_host_timing(res_fb[1].stdout), ref_out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
