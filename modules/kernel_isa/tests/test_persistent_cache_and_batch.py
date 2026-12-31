#!/usr/bin/env python3
"""Tests for PersistentSimCache (SQLite WAL L2 cache) and KernelSimCache.eval_htr_batch()."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.cycle_oracle import KernelSimCache
from modules.kernel_isa.src.persistent_cache import (
    PersistentSimCache,
    build_key_parts,
    catalog_content_sig,
    file_content_sig,
)


def _write_mini_htr(path: str, *, loop_iters: int = 2, addr_base: int = 0x10000000, alu_count: int = 2) -> str:
    lines = [
        "# Mini test trace for persistent cache and batch parity",
        "WG gpu=0 xcd=0 vgprs=32 lds=0",
        "  WAVE",
        f"    LOOP {int(loop_iters)} 128",
        f"      LD 0x{addr_base:x} 1 0",
        "      WAITCNT 0 -1",
    ]
    for i in range(int(alu_count)):
        lines.append(f"      ALU {1 + (i & 1)} 0 0")
    lines += [
        f"      ST 0x{addr_base + 0x01000000:x} 1 1",
        "    ENDLOOP",
        "    WAITCNT 0 -1",
        "    EXIT",
        "  ENDWAVE",
        "ENDWG",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


class TestPersistentSimCache(unittest.TestCase):
    def test_default_off_no_db_created(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_off_") as td:
            target_dir = os.path.join(td, "should_not_exist")
            with mock.patch.dict(os.environ, {"HSIM_PERSISTENT_CACHE_DIR": ""}, clear=False):
                env_clean = os.environ.copy()
                env_clean.pop("HSIM_PERSISTENT_CACHE_DIR", None)
                with mock.patch.dict(os.environ, env_clean, clear=True):
                    cache = PersistentSimCache()
                    self.assertFalse(cache.enabled)
                    kp = build_key_parts(
                        binary_sig="b1", catalog_sig="c1", cal_sig="cal1", topo_sig="t1", job_key="j1"
                    )
                    self.assertIsNone(cache.get("ns", kp))
                    cache.put("ns", kp, {"cycles": 42})
                    self.assertIsNone(cache.get("ns", kp))
                    self.assertEqual(cache.prune(max_entries=10), 0)
                    cache.clear()
                    st = cache.stats()
                    self.assertFalse(st["enabled"])
                    self.assertEqual(st["hits"], 0)
                    self.assertEqual(st["puts"], 0)
                    self.assertEqual(st["entries"], 0)
                    self.assertEqual(st["db_bytes"], 0)
                    self.assertFalse(os.path.exists(target_dir))
                    self.assertEqual(os.listdir(td), [])

    def test_cross_process_hit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_xproc_") as td:
            kp = build_key_parts(
                binary_sig="bin_abc123",
                catalog_sig="cat_v1",
                cal_sig="cal_v1",
                topo_sig="mi300x-8g",
                job_key=["htr", "gemm_small", 4, 2],
            )
            payload = {"cycles": 123456, "us": 58.788, "freq_ghz": 2.1, "hbm_lines": 512, "remote": 0}
            env = os.environ.copy()
            env["HSIM_PERSISTENT_CACHE_DIR"] = td
            env["PYTHONPATH"] = REPO_ROOT

            # Subprocess A populates cache
            code_a = (
                "import json, sys\n"
                "from modules.kernel_isa.src.persistent_cache import PersistentSimCache\n"
                "c = PersistentSimCache()\n"
                "kp = json.loads(sys.argv[1])\n"
                "val = json.loads(sys.argv[2])\n"
                "assert c.get('cycle_htr', kp) is None\n"
                "c.put('cycle_htr', kp, val)\n"
                "st = c.stats()\n"
                "c.close()\n"
                "print(json.dumps(st))\n"
            )
            pa = subprocess.run(
                [sys.executable, "-c", code_a, json.dumps(kp), json.dumps(payload)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            st_a = json.loads(pa.stdout.strip())
            self.assertEqual(st_a["puts"], 1)
            self.assertEqual(st_a["misses"], 1)
            self.assertEqual(st_a["entries"], 1)
            self.assertGreater(st_a["db_bytes"], 0)

            # Fresh subprocess B reads cache and gets exact hit with hits == 1
            code_b = (
                "import json, sys\n"
                "from modules.kernel_isa.src.persistent_cache import PersistentSimCache\n"
                "c = PersistentSimCache()\n"
                "kp = json.loads(sys.argv[1])\n"
                "val = c.get('cycle_htr', kp)\n"
                "st = c.stats()\n"
                "c.close()\n"
                "print(json.dumps({'val': val, 'stats': st}))\n"
            )
            pb = subprocess.run(
                [sys.executable, "-c", code_b, json.dumps(kp)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            res_b = json.loads(pb.stdout.strip())
            self.assertEqual(res_b["val"], payload)
            self.assertEqual(res_b["stats"]["hits"], 1)
            self.assertEqual(res_b["stats"]["misses"], 0)

    def test_invalidation_on_sig_changes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_inv_") as td:
            cache = PersistentSimCache(cache_dir=td)
            try:
                base = build_key_parts(
                    binary_sig="bin_v1",
                    catalog_sig="cat_v1",
                    cal_sig="cal_v1",
                    topo_sig="topo_v1",
                    job_key=("op", 1, 2),
                )
                cache.put("oracle", base, {"us": 10.5})
                self.assertEqual(cache.get("oracle", base), {"us": 10.5})

                for field, mutated in (
                    ("binary_sig", "bin_v2"),
                    ("catalog_sig", "cat_v2"),
                    ("cal_sig", "cal_v2"),
                    ("topo_sig", "topo_v2"),
                    ("schema_ver", "hsim_l2_v2"),
                    ("job_key", ("op", 1, 3)),
                ):
                    kp_mod = dict(base)
                    kp_mod[field] = mutated
                    self.assertIsNone(
                        cache.get("oracle", kp_mod),
                        f"Expected cache miss when {field} changed to {mutated!r}",
                    )
            finally:
                cache.close()

    def test_multithread_wal_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_mt_") as td:
            cache = PersistentSimCache(cache_dir=td)
            errors: list[BaseException] = []
            barrier = threading.Barrier(8)
            n_threads = 8
            n_ops = 40

            def worker(tid: int) -> None:
                try:
                    barrier.wait(timeout=10.0)
                    for i in range(n_ops):
                        kp = build_key_parts(
                            binary_sig="bin_mt",
                            catalog_sig="cat_mt",
                            cal_sig="cal_mt",
                            topo_sig="mi300x-hf",
                            job_key={"tid": tid, "i": i},
                        )
                        val = {"tid": tid, "i": i, "cycles": tid * 1000 + i}
                        cache.put("mt_ns", kp, val)
                        got = cache.get("mt_ns", kp)
                        if got != val:
                            raise AssertionError(f"Mismatch for tid={tid}, i={i}: got={got}, expected={val}")
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=30.0)
            try:
                self.assertEqual(errors, [], f"Concurrent WAL errors: {errors}")
                st = cache.stats()
                self.assertEqual(st["entries"], n_threads * n_ops)
                self.assertEqual(st["puts"], n_threads * n_ops)
                self.assertEqual(st["hits"], n_threads * n_ops)
                self.assertGreater(st["db_bytes"], 0)
            finally:
                cache.close()

    def test_prune_and_clear(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_prune_") as td:
            cache = PersistentSimCache(cache_dir=td)
            try:
                for i in range(25):
                    kp = build_key_parts(binary_sig="b", catalog_sig="c", cal_sig="cal", topo_sig="t", job_key=i)
                    cache.put("ns", kp, {"i": i})
                self.assertEqual(cache.stats()["entries"], 25)
                removed = cache.prune(max_entries=10)
                self.assertEqual(removed, 15)
                self.assertEqual(cache.stats()["entries"], 10)
                cache.clear()
                self.assertEqual(cache.stats()["entries"], 0)
            finally:
                cache.close()

    def test_corrupt_and_readonly_degrade_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_bad_") as td:
            # 1. Corrupt DB file
            db_path = os.path.join(td, "hsim_l2_cache.sqlite3")
            with open(db_path, "wb") as f:
                f.write(b"NOT A VALID SQLITE DATABASE" * 64)
            cache_corrupt = PersistentSimCache(cache_dir=td)
            try:
                kp = build_key_parts(binary_sig="b", catalog_sig="c", cal_sig="cal", topo_sig="t", job_key="k")
                self.assertIsNone(cache_corrupt.get("ns", kp))
                cache_corrupt.put("ns", kp, {"v": 1})
                st = cache_corrupt.stats()
                self.assertEqual(st["entries"], 0)
            finally:
                cache_corrupt.close()

        with tempfile.TemporaryDirectory(prefix="hsim_pc_ro_") as td:
            # 2. Read-only path (file where directory is expected)
            blocker_file = os.path.join(td, "not_a_dir")
            with open(blocker_file, "w", encoding="utf-8") as f:
                f.write("blocker")
            cache_ro = PersistentSimCache(cache_dir=blocker_file)
            try:
                kp = build_key_parts(binary_sig="b", catalog_sig="c", cal_sig="cal", topo_sig="t", job_key="k")
                self.assertIsNone(cache_ro.get("ns", kp))
                cache_ro.put("ns", kp, {"v": 2})
                self.assertEqual(cache_ro.stats()["entries"], 0)
            finally:
                cache_ro.close()

            # 3. Read-only directory (only effective when not running as root)
            if os.geteuid() != 0:
                ro_dir = os.path.join(td, "ro_dir")
                os.makedirs(ro_dir)
                os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
                try:
                    cache_ro2 = PersistentSimCache(cache_dir=ro_dir)
                    kp = build_key_parts(binary_sig="b", catalog_sig="c", cal_sig="cal", topo_sig="t", job_key="k")
                    self.assertIsNone(cache_ro2.get("ns", kp))
                    cache_ro2.put("ns", kp, {"v": 3})
                    self.assertEqual(cache_ro2.stats()["entries"], 0)
                    cache_ro2.close()
                finally:
                    os.chmod(ro_dir, stat.S_IRWXU)

    def test_file_and_catalog_sigs_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_pc_sig_") as td:
            cat_dir = os.path.join(td, "cat")
            os.makedirs(cat_dir)
            cat_json = os.path.join(cat_dir, "image_catalog.json")
            with open(cat_json, "w", encoding="utf-8") as f:
                json.dump({"v": 1}, f)
            s1 = catalog_content_sig(cat_dir)
            f1 = file_content_sig(cat_json)
            with open(cat_json, "w", encoding="utf-8") as f:
                json.dump({"v": 2, "extra": True}, f)
            s2 = catalog_content_sig(cat_dir)
            f2 = file_content_sig(cat_json)
            self.assertNotEqual(s1, s2)
            self.assertNotEqual(f1, f2)


class TestOraclePersistentCacheAndBatch(unittest.TestCase):
    def test_lockstep_l2_persistent_cache(self) -> None:
        from modules.kernel_isa.src import lockstep_layer

        with tempfile.TemporaryDirectory(prefix="hsim_ls_l2_") as td:
            cache_dir = os.path.join(td, "l2cache")
            pc = PersistentSimCache(cache_dir=cache_dir)
            fake_rep = {"phase": "decode", "batch_tokens": 16, "step_us": 123.4}
            fake_fb = {"applied": True, "lockstep_delta_pct": -1.5, "step_us": 123.4}
            try:
                oracle_a = KernelSimCache(
                    lockstep_layer=True,
                    lockstep_gpus=8,
                    lockstep_scope="decode",
                    persistent_cache=pc,
                )
                oracle_b = KernelSimCache(
                    lockstep_layer=True,
                    lockstep_gpus=8,
                    lockstep_scope="decode",
                    persistent_cache=pc,
                )
                with mock.patch.object(lockstep_layer, "run_lockstep_layer_simulation", return_value=fake_rep) as m_sim, \
                     mock.patch.object(lockstep_layer, "extract_lockstep_layer_feedback", return_value=fake_fb):
                    r1 = oracle_a.eval_lockstep_layer_closed_loop(
                        gpu_arch="mi300x", num_gpus=8, phase="decode", batch_tokens=16
                    )
                    self.assertEqual(r1, fake_fb)
                    self.assertEqual(m_sim.call_count, 1)

                    # Fresh oracle with empty in-memory LRU must hit persistent L2
                    r2 = oracle_b.eval_lockstep_layer_closed_loop(
                        gpu_arch="mi300x", num_gpus=8, phase="decode", batch_tokens=16
                    )
                    self.assertEqual(r2, fake_fb)
                    self.assertEqual(m_sim.call_count, 1)
                    self.assertEqual(oracle_b.lockstep_hits, 1)
                    self.assertEqual(pc.stats()["hits"], 1)
            finally:
                pc.close()

    def test_cycle_oracle_persistent_cache_cross_instance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_cy_l2_") as td:
            htr_path = _write_mini_htr(os.path.join(td, "mini.htr"), loop_iters=3, alu_count=4)
            cache_dir = os.path.join(td, "l2")
            pc = PersistentSimCache(cache_dir=cache_dir)
            oracle_a = KernelSimCache(fidelity="fast", threads=2, persistent_cache=pc)
            oracle_b = KernelSimCache(fidelity="fast", threads=2, persistent_cache=pc)
            try:
                key = ("test_htr_l2", "mini", 3, 4)
                r1 = oracle_a.run_htr("mi300x-hf", htr_path, cache_key=key, cache_htrb=False)
                self.assertEqual(oracle_a.sim_calls, 1)
                self.assertGreater(r1["cycles"], 0)

                r2 = oracle_b.run_htr("mi300x-hf", htr_path, cache_key=key, cache_htrb=False)
                self.assertEqual(oracle_b.sim_calls, 0)
                self.assertEqual(oracle_b.cache_hits, 1)
                self.assertEqual(r1, r2)
                self.assertEqual(pc.stats()["hits"], 1)
            finally:
                oracle_a.close()
                oracle_b.close()
                pc.close()

    def test_eval_htr_batch_parity_and_fallback(self) -> None:
        from modules.microarch.python import runner as runner_mod

        with tempfile.TemporaryDirectory(prefix="hsim_batch_") as td:
            jobs = []
            for idx, (iters, alus) in enumerate(((1, 1), (2, 2), (3, 4), (4, 1), (2, 6))):
                p = _write_mini_htr(
                    os.path.join(td, f"j{idx}.htr"),
                    loop_iters=iters,
                    addr_base=0x10000000 + idx * 0x00100000,
                    alu_count=alus,
                )
                jobs.append({
                    "arch": "mi300x-hf",
                    "htr_path": p,
                    "cache_key": ("batch_test", idx, iters, alus),
                    "cache_htrb": False,
                })
            # Include a duplicate cache_key to verify in-batch deduplication
            jobs.append(dict(jobs[1]))

            oracle_single = KernelSimCache(fidelity="fast", threads=2)
            oracle_batch = KernelSimCache(fidelity="fast", threads=2)
            oracle_fallback = KernelSimCache(fidelity="fast", threads=2)
            try:
                single_results = [
                    oracle_single.run_htr(
                        j["arch"], j["htr_path"], cache_key=j["cache_key"], cache_htrb=False
                    )
                    for j in jobs
                ]
                batch_results = oracle_batch.eval_htr_batch(jobs)
                self.assertEqual(batch_results, single_results)
                self.assertEqual(oracle_batch.sim_calls, 5)
                self.assertEqual(oracle_batch.cache_hits, 1)

                # Verify graceful fallback when run_microarch_batch is absent
                orig_batch = getattr(runner_mod, "run_microarch_batch", None)
                if orig_batch is not None:
                    with mock.patch.object(runner_mod, "run_microarch_batch", new=None):
                        fb_results = oracle_fallback.eval_htr_batch(jobs)
                else:
                    fb_results = oracle_fallback.eval_htr_batch(jobs)
                self.assertEqual(fb_results, single_results)
                self.assertEqual(oracle_fallback.sim_calls, 5)
                has_batch_rpc = callable(orig_batch)
                print(
                    f"INFO [eval_htr_batch]: batch_rpc_available={has_batch_rpc}, "
                    f"jobs={len(jobs)}, unique_sims={oracle_batch.sim_calls}"
                )
            finally:
                oracle_single.close()
                oracle_batch.close()
                oracle_fallback.close()

    def test_modeling_code_sig_invalidates_oracle_cache_and_binary_freshness(self) -> None:
        from modules.kernel_isa.src.persistent_cache import build_oracle_key_parts, modeling_code_sig
        from modules.microarch.python.runner import check_binary_freshness

        with tempfile.TemporaryDirectory(prefix="hsim_code_sig_") as td:
            py_a = os.path.join(td, "lockstep_layer.py")
            with open(py_a, "w", encoding="utf-8") as f:
                f.write("x = 1\n")
            sig1 = modeling_code_sig([py_a])
            self.assertTrue(sig1.startswith("py:"))

            with open(py_a, "w", encoding="utf-8") as f:
                f.write("x = 2  # updated formula\n")
            sig2 = modeling_code_sig([py_a])
            self.assertNotEqual(sig1, sig2)

            # build_oracle_key_parts auto-embeds modeling_code_sig() and invalidates cache when code_sig changes
            cache = PersistentSimCache(cache_dir=os.path.join(td, "db"))
            try:
                kp_auto = build_oracle_key_parts(job_key=("k", 1))
                self.assertIn("code_sig", kp_auto)
                self.assertTrue(kp_auto["code_sig"].startswith("py:"))
                kp1 = build_oracle_key_parts(job_key=("k", 1), code_sig=sig1)
                kp2 = build_oracle_key_parts(job_key=("k", 1), code_sig=sig2)
                cache.put("lockstep", kp1, {"us": 100.0})
                self.assertEqual(cache.get("lockstep", kp1), {"us": 100.0})
                self.assertIsNone(cache.get("lockstep", kp2))
            finally:
                cache.close()

            # Stale binary freshness check: older binary vs newer C++ header
            fake_bin = os.path.join(td, "heterosim_cpu")
            fake_src = os.path.join(td, "hsim_core.h")
            with open(fake_bin, "wb") as f:
                f.write(b"bin")
            with open(fake_src, "w", encoding="utf-8") as f:
                f.write("// src\n")
            os.utime(fake_bin, (1000.0, 1000.0))
            os.utime(fake_src, (1100.0, 1100.0))
            msg = check_binary_freshness(fake_bin, src_paths=[fake_src], warn=False)
            self.assertIsNotNone(msg)
            self.assertIn("older than C++ source", msg or "")
            with mock.patch.dict(os.environ, {"HSIM_STRICT_BINARY_FRESHNESS": "1"}):
                with self.assertRaises(RuntimeError):
                    check_binary_freshness(fake_bin, src_paths=[fake_src], warn=False)
            # Fresh binary returns None
            os.utime(fake_bin, (1200.0, 1200.0))
            self.assertIsNone(check_binary_freshness(fake_bin, src_paths=[fake_src], warn=False))


if __name__ == "__main__":
    unittest.main()
