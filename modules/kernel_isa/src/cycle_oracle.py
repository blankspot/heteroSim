"""
modules/kernel_isa/src/cycle_oracle.py — Layer 2 `cycle` mode OperatorOracle (`KernelSimCache`).

Mechanism-strict operator & collective communication cost model:
  - Extracts real AMDGPU `.co` binaries via `isa_extractor.py --cfg --primary-loop-only`
  - Uses exact two-point finite difference (L1=2, L2=4) + wave quantization
  - Executes generated `.htr` traces on Layer 1 (`modules/microarch`) in the configured
    microarch mode (`cycle` or `fast`)
  - Synthesizes faithful 8-GPU xGMI3 traces for AllReduce, All-to-All, and barrier sync.
"""
from __future__ import annotations

import atexit
import hashlib
import shutil
import json
import math
import os
import re
import subprocess
import sys
import tempfile

from .gpu_registry import (
    GPU_SHIFT,
    LINE_BYTES,
    MODULE_DIR,
    REPO_ROOT,
    default_co_dir,
    resolve_co_path,
)


def _default_microarch_bin(repo_root: str, backend: str = "cpu") -> str:
    name = "heterosim_gpu" if backend == "gpu" else "heterosim_cpu"
    cands = [
        os.path.join(repo_root, "modules", "microarch", name),
        os.path.join(repo_root, name),
    ]
    for p in cands:
        if os.path.exists(p) and os.access(p, os.X_OK):
            return p
    return cands[0]


class KernelSimCache:
    """Layer 2 cycle-mode OperatorOracle backed by real `.co` ISA extraction + Layer 1 microarch."""

    oracle_mode = "cycle"

    def __init__(
        self,
        repo_root: str = "",
        bin_path: str = "",
        backend: str = "cpu",
        threads: int = 4,
        tmp_dir: str | None = None,
        fidelity: str = "fast",
        cache_json: str = "",
        cal_file: str = "",
        no_cal: bool = False,
        all_loops: bool = False,
        strict_monotonic: bool = False,
        unrolled_iters_override=None,
    ):
        self.repo_root = repo_root or REPO_ROOT
        self.backend = backend
        self.bin_path = bin_path or _default_microarch_bin(self.repo_root, backend=backend)
        self.extractor = os.path.join(MODULE_DIR, "src", "isa_extractor.py")
        self.co_dir = default_co_dir()
        self.threads = int(threads)
        self.fidelity = fidelity  # microarch mode: "fast" | "cycle"
        self.cache_json = cache_json
        self.cal_file = cal_file
        self.no_cal = bool(no_cal)
        self.all_loops = bool(all_loops)
        self.strict_monotonic = bool(strict_monotonic)
        self.unrolled_iters_override = dict(unrolled_iters_override or {})
        self.unrolled_provenance = {}
        self.non_monotonic_warnings = []
        self._owns_tmp_dir = (tmp_dir is None)
        self.tmp_dir = tmp_dir or tempfile.mkdtemp(prefix="hsim_kernel_isa_")
        if self._owns_tmp_dir:
            atexit.register(self.close)
        self._cal_sig = self._compute_cal_sig()
        self._zero_loop_cos = set()
        self.cache = {}
        self.sim_calls = 0
        self.cache_hits = 0
        if self.cache_json and os.path.exists(self.cache_json):
            try:
                with open(self.cache_json, "r", encoding="utf-8") as cf:
                    raw = json.load(cf)
                for k_str, v in raw.items():
                    self.cache[tuple(json.loads(k_str))] = v
            except Exception:
                pass

    def _compute_cal_sig(self) -> str:
        if self.no_cal:
            return "nocal"
        if self.cal_file and os.path.exists(self.cal_file):
            try:
                with open(self.cal_file, "rb") as f:
                    return hashlib.md5(f.read()).hexdigest()[:8]
            except OSError:
                return os.path.basename(self.cal_file)
        return "default"

    def close(self):
        if getattr(self, "_owns_tmp_dir", False) and self.tmp_dir and os.path.isdir(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            self._owns_tmp_dir = False

    def save_cache(self):
        if not self.cache_json:
            return
        parent = os.path.dirname(os.path.abspath(self.cache_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        out = {json.dumps(list(k)): v for k, v in self.cache.items()}
        tmp_p = f"{self.cache_json}.tmp.{os.getpid()}"
        with open(tmp_p, "w", encoding="utf-8") as cf:
            json.dump(out, cf)
        os.replace(tmp_p, self.cache_json)

    def _parse_sim_output(self, out: str) -> dict:
        m_cyc = re.search(r"sim cycles (\d+) \(([0-9.]+) us", out)
        if not m_cyc:
            raise RuntimeError(f"Failed to parse microarch simulation output:\n{out[:500]}")
        def grab(pat, default=0.0):
            m = re.search(pat, out)
            return float(m.group(1)) if m else default
        return {
            "cycles": int(m_cyc.group(1)),
            "us": float(m_cyc.group(2)),
            "freq_ghz": grab(r"@ ([0-9.]+) GHz", 2.1),
            "hbm_lines": int(grab(r"HBM (\d+)")),
            "remote": int(grab(r"remote (\d+)")),
        }

    def run_htr(self, arch: str, htr_path: str, cache_key=None) -> dict:
        if cache_key and cache_key in self.cache:
            self.cache_hits += 1
            return self.cache[cache_key]
        cmd = [
            self.bin_path,
            "--arch", arch,
            "--backend", self.backend,
            "--threads", str(self.threads),
            "--fidelity", self.fidelity,
            "--launch-cyc", "0",
            "--trace", htr_path,
        ]
        if self.no_cal:
            cmd.append("--no-cal")
        elif self.cal_file:
            cmd += ["--cal-file", self.cal_file]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"Microarch execution failed: {p.stderr}\n{p.stdout}")
        res = self._parse_sim_output(p.stdout)
        self.sim_calls += 1
        if cache_key:
            self.cache[cache_key] = res
        return res

    def _run_co_exact(
        self,
        arch,
        co_name,
        sim_ctas,
        waves,
        sim_loops,
        sharing_mode="private",
        grid_dim=None,
    ):
        gdim_str = ",".join(str(x) for x in grid_dim) if grid_dim else ""
        key = ("co_exact", arch, co_name, sim_ctas, waves, sim_loops, sharing_mode, gdim_str, self.fidelity, self.no_cal, self.all_loops, self._cal_sig)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        co_path = resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)
        tag = hashlib.md5(str(key).encode()).hexdigest()[:10]
        htr_path = os.path.join(self.tmp_dir, f"co_{tag}.htr")
        cmd = [
            sys.executable,
            self.extractor,
            "--from-co", co_path,
            "--cfg",
            "--ctas", str(sim_ctas),
            "--waves", str(waves),
            "--loop-iters", str(sim_loops),
            "--sharing-mode", sharing_mode,
            "--out", htr_path,
        ]
        if not self.all_loops:
            cmd.insert(4, "--primary-loop-only")
        if gdim_str:
            cmd += ["--grid-dim", gdim_str]
        if self.cal_file and not self.no_cal:
            cmd += ["--cal-file", self.cal_file]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"Extractor failed on {co_name}: {p.stderr}\n{p.stdout}")
        res = self.run_htr(arch, htr_path)
        m_lp = re.search(r"loops=(\d+)", p.stdout)
        m_mf = re.search(r"MFMA=(\d+)", p.stdout)
        res["cfg_loops"] = int(m_lp.group(1)) if m_lp else 0
        res["mfma_static"] = int(m_mf.group(1)) if m_mf else 0
        try:
            os.remove(htr_path)
        except OSError:
            pass
        self.cache[key] = res
        self.save_cache()
        return res

    def _infer_unrolled_iters(self, co_name, mfma_static):
        bn = os.path.basename(co_name)
        if bn in self.unrolled_iters_override:
            val = max(1.0, float(self.unrolled_iters_override[bn]))
            self.unrolled_provenance[bn] = (val, "manual_override")
            return val
        m_k = re.search(r"_k(\d+)", bn.lower())
        if m_k:
            val = max(1.0, float(int(m_k.group(1))) / 128.0)
            self.unrolled_provenance[bn] = (val, f"filename:_k{m_k.group(1)}/128")
            return val
        val = max(1.0, float(mfma_static) / 32.0)
        self.unrolled_provenance[bn] = (val, f"heuristic:mfma_static({mfma_static})/32")
        return val

    def _run_co_wave(self, arch, co_name, sim_ctas, waves, loop_iters, sharing_mode="private", grid_dim=None):
        if co_name in self._zero_loop_cos:
            r0 = self._run_co_exact(arch, co_name, sim_ctas, waves, 1, sharing_mode=sharing_mode, grid_dim=grid_dim)
            baked = self._infer_unrolled_iters(co_name, r0.get("mfma_static", 64))
            scale = float(loop_iters) / baked
            return r0["us"] * scale, r0["freq_ghz"], int(r0.get("cycles", 0) * scale)
        if loop_iters <= 4:
            r = self._run_co_exact(
                arch, co_name, sim_ctas, waves, loop_iters,
                sharing_mode=sharing_mode, grid_dim=grid_dim,
            )
            if r.get("cfg_loops", 1) == 0:
                self._zero_loop_cos.add(co_name)
                baked = self._infer_unrolled_iters(co_name, r.get("mfma_static", 64))
                scale = float(loop_iters) / baked
                return r["us"] * scale, r["freq_ghz"], int(r.get("cycles", 0) * scale)
            return r["us"], r["freq_ghz"], r.get("cycles", 0)
        r1 = self._run_co_exact(
            arch, co_name, sim_ctas, waves, 2,
            sharing_mode=sharing_mode, grid_dim=grid_dim,
        )
        if r1.get("cfg_loops", 1) == 0:
            self._zero_loop_cos.add(co_name)
            baked = self._infer_unrolled_iters(co_name, r1.get("mfma_static", 64))
            return r1["us"] * (float(loop_iters) / baked), r1["freq_ghz"], int(r1.get("cycles", 0) * float(loop_iters) / baked)
        r2 = self._run_co_exact(
            arch, co_name, sim_ctas, waves, 4,
            sharing_mode=sharing_mode, grid_dim=grid_dim,
        )
        if r2["us"] < r1["us"]:
            msg = (
                f"Non-monotonic 2-pt finite-diff on {os.path.basename(co_name)} "
                f"(arch={arch}, ctas={sim_ctas}): T(4)={r2['us']:.3f}us < T(2)={r1['us']:.3f}us"
            )
            if self.strict_monotonic:
                raise ValueError(msg)
            self.non_monotonic_warnings.append(msg)
            print(f"[WARN] {msg}; falling back to conservative linear upper bound T(2)/2 per iter", file=sys.stderr)
            dt_iter = r1["us"] / 2.0
            t_fixed = 0.0
            dc_iter = r1.get("cycles", 0) / 2.0
            c_fixed = 0.0
        else:
            dt_iter = (r2["us"] - r1["us"]) / 2.0
            t_fixed = max(0.0, r1["us"] - 2.0 * dt_iter)
            dc_iter = max(0.0, (r2.get("cycles", 0) - r1.get("cycles", 0)) / 2.0)
            c_fixed = max(0.0, r1.get("cycles", 0) - 2.0 * dc_iter)
        return t_fixed + loop_iters * dt_iter, r2["freq_ghz"], int(c_fixed + loop_iters * dc_iter)

    def run_real_co(
        self,
        arch,
        co_name,
        ctas,
        waves,
        loop_iters,
        scale_ctas_cap=304,
        sharing_mode="private",
        grid_dim=None,
    ):
        ctas = max(1, int(ctas))
        loop_iters = max(1, int(loop_iters))
        cap = max(1, int(scale_ctas_cap))
        full_waves = ctas // cap
        tail_ctas = ctas % cap
        total_us = 0.0
        total_cycles = 0
        freq_ghz = 2.1
        if full_waves > 0:
            fw_us, freq_ghz, fw_cyc = self._run_co_wave(
                arch, co_name, cap, waves, loop_iters,
                sharing_mode=sharing_mode, grid_dim=grid_dim,
            )
            total_us += full_waves * fw_us
            total_cycles += full_waves * fw_cyc
        if tail_ctas > 0:
            tw_us, freq_ghz, tw_cyc = self._run_co_wave(
                arch, co_name, tail_ctas, waves, loop_iters,
                sharing_mode=sharing_mode, grid_dim=grid_dim,
            )
            total_us += tw_us
            total_cycles += tw_cyc
        return {"us": total_us, "freq_ghz": freq_ghz, "cycles": total_cycles}

    def run_mla_stage1_stage2_persistent(
        self,
        arch,
        co_name,
        mla_ctas,
        waves,
        kv_iters,
        reduce_bytes,
        cus=304,
        grid_dim=None,
    ):
        sim_ctas = min(max(1, int(mla_ctas)), max(1, int(cus)))
        sim_loops = min(max(1, int(kv_iters)), 4)
        gdim_str = ",".join(str(x) for x in grid_dim) if grid_dim else ""
        key = ("mla_pers", arch, co_name, sim_ctas, waves, sim_loops, reduce_bytes, gdim_str, cus, self.fidelity, self.no_cal, self.all_loops, self._cal_sig)
        if key in self.cache:
            self.cache_hits += 1
            pers = self.cache[key]
        else:
            co_path = resolve_co_path(co_name, co_dir=self.co_dir, repo_root=self.repo_root)
            tag = hashlib.md5(str(key).encode()).hexdigest()[:10]
            s1_path = os.path.join(self.tmp_dir, f"mla_s1_{tag}.htr")
            s2_path = os.path.join(self.tmp_dir, f"mla_s2_{tag}.htr")
            cmd = [
                sys.executable, self.extractor, "--from-co", co_path, "--cfg",
                "--ctas", str(sim_ctas), "--waves", str(waves), "--loop-iters", str(sim_loops),
                "--sharing-mode", "mla-stage1", "--out", s1_path,
            ]
            if not self.all_loops:
                cmd.insert(4, "--primary-loop-only")
            if gdim_str:
                cmd += ["--grid-dim", gdim_str]
            if self.cal_file and not self.no_cal:
                cmd += ["--cal-file", self.cal_file]
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Infer Stage-1 output ST base region from s1_path so Stage-2 genuinely hits persistent L2
            s1_st_base = 0x18000000
            try:
                with open(s1_path, "r", encoding="utf-8") as s1f:
                    for ln in s1f:
                        if ln.startswith("ST 0x"):
                            s1_st_base = int(ln.split()[1], 16) & ~0x3FFFFFF
                        elif ln.startswith("ENDWAVE"):
                            break
            except OSError:
                pass
            tot_lines = max(8, int(math.ceil(reduce_bytes / LINE_BYTES)))
            r_ctas = min(cus, max(8, tot_lines // 64))
            r_lines_w = max(1, min(16, tot_lines // (r_ctas * 4)))
            with open(s2_path, "w", encoding="utf-8") as f:
                f.write("# MLA Stage 2 Persistent-L2 Reduce\n")
                for c in range(r_ctas):
                    f.write(f"WG gpu=0 xcd={c % 8} vgprs=48 sgprs=32 lds=2048\n")
                    for w in range(4):
                        f.write("WAVE\n")
                        src_addr = s1_st_base + (c % max(1, sim_ctas)) * 65536 + w * 4096
                        dst_addr = 0x60000000 + (c * 4 + w) * r_lines_w * LINE_BYTES
                        f.write(f"LOOP {r_lines_w} {LINE_BYTES}\n")
                        f.write(f"LD 0x{src_addr:x} 1 0 -1 -1\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("ALU 1 0 0\nALU 2 1 0\nALU 3 2 1\n")
                        f.write(f"ST 0x{dst_addr:x} 1 3 -1\n")
                        f.write("ENDLOOP\nWAITCNT 0 -1\nEXIT\nENDWAVE\n")
                    f.write("ENDWG\n")
            run_cmd_l = [
                self.bin_path, "--arch", arch, "--backend", self.backend,
                "--threads", str(self.threads), "--fidelity", self.fidelity,
                "--launch-cyc", "0", "--trace", f"{s1_path},{s2_path}",
            ]
            if self.no_cal:
                run_cmd_l.append("--no-cal")
            elif self.cal_file:
                run_cmd_l += ["--cal-file", self.cal_file]
            out = subprocess.check_output(run_cmd_l, text=True)
            k2_part = out.split("Kernel 2/2")[1] if "Kernel 2/2" in out else out
            m_us = re.search(r"sim cycles \d+ \(([0-9.]+) us", k2_part)
            s2_us_base = float(m_us.group(1)) if m_us else 1.0
            iter_scale = float(max(1, tot_lines // (r_ctas * 4))) / float(r_lines_w)
            pers = {"s2_us": s2_us_base * iter_scale}
            self.sim_calls += 1
            for fp in (s1_path, s2_path):
                try:
                    os.remove(fp)
                except OSError:
                    pass
            self.cache[key] = pers
            self.save_cache()
        s1_res = self.run_real_co(
            arch, co_name, mla_ctas, waves, kv_iters,
            scale_ctas_cap=cus, sharing_mode="mla-stage1", grid_dim=grid_dim,
        )
        return s1_res["us"] + pers["s2_us"]

    def run_glue_stream(self, arch, total_bytes, valu_per_line=4, cus=304, tag="glue"):
        total_lines = max(8, int(math.ceil(total_bytes / LINE_BYTES)))
        ctas = min(cus, max(8, total_lines // 64))
        waves = 4
        lines_per_wave = max(1, total_lines // (ctas * waves))
        sim_iters = min(lines_per_wave, 16)
        iter_scale = float(lines_per_wave) / float(sim_iters)

        key = ("glue", arch, tag, ctas, sim_iters, valu_per_line, self.fidelity, self.no_cal, self._cal_sig)
        if key in self.cache:
            self.cache_hits += 1
            base = self.cache[key]
        else:
            htr_path = os.path.join(self.tmp_dir, f"glue_{tag}_{ctas}_{sim_iters}.htr")
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(f"# Non-AITER Glue Kernel ({tag}): {total_bytes} B\n")
                for c in range(ctas):
                    f.write(f"WG gpu=0 xcd={c % 8} vgprs=48 lds=2048\n")
                    for w in range(waves):
                        f.write("WAVE\n")
                        base_in = 0x10000000 + (c * waves + w) * sim_iters * LINE_BYTES
                        base_out = 0x50000000 + (c * waves + w) * sim_iters * LINE_BYTES
                        f.write(f"LOOP {sim_iters} {LINE_BYTES}\n")
                        f.write(f"LD 0x{base_in:x} 1 0\n")
                        f.write("WAITCNT 0 -1\n")
                        for v in range(valu_per_line):
                            f.write(f"ALU {1 + (v & 3)} 0 {v & 1}\n")
                        f.write(f"ST 0x{base_out:x} 1 1\n")
                        f.write("ENDLOOP\n")
                        f.write("WAITCNT 0 -1\nEXIT\nENDWAVE\n")
                    f.write("ENDWG\n")
            base = self.run_htr(arch, htr_path)
            self.cache[key] = base
            self.save_cache()
            try:
                os.remove(htr_path)
            except OSError:
                pass

        return base["us"] * iter_scale

    def run_xgmi_comm(self, multi_arch, msg_bytes, mode="allreduce"):
        msg_bytes = max(4096, int(msg_bytes))
        bucket = max(4096, ((msg_bytes + 65535) // 65536) * 65536) if msg_bytes > 65536 else msg_bytes
        key = ("comm", multi_arch, mode, bucket, self.fidelity, self.no_cal, self._cal_sig)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]["us"]

        htr_path = os.path.join(self.tmp_dir, f"comm_{mode}_{bucket}.htr")
        waves_per_wg = 4
        lines_per_op = 4
        bytes_per_op = lines_per_op * LINE_BYTES

        if mode == "allreduce" and bucket <= 512 * 1024:
            cus_per_gpu = 32 if bucket <= 256 * 1024 else 48
            total_ops = max(1, (bucket + bytes_per_op - 1) // bytes_per_op)
            ops_per_wave = max(1, (total_ops + cus_per_gpu * waves_per_wg - 1) // (cus_per_gpu * waves_per_wg))
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(f"# Custom OneShot P2P AllReduce ({bucket} B)\n")
                for src in range(8):
                    lbase = (src << GPU_SHIFT) + 0x10000000
                    for u in range(cus_per_gpu):
                        f.write(f"WG gpu={src} xcd={u % 8} vgprs=48 lds=0\n")
                        for w in range(waves_per_wg):
                            f.write("WAVE\n")
                            w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                            if w == 0 and u < 7:
                                peer = (src + 1 + u) % 8
                                f.write(f"ATOMIC 0x{(peer << GPU_SHIFT) + 0x10000 + src * 128:x} 1 sc1\n")
                                f.write("WAITCNT 0 -1\n")
                            f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                            f.write(f"LD 0x{lbase + w_off:x} {lines_per_op} sc0\n")
                            for p in range(1, 8):
                                peer = (src + p) % 8
                                f.write(f"LD 0x{(peer << GPU_SHIFT) + 0x10000000 + w_off:x} {lines_per_op} sc0\n")
                            f.write("WAITCNT 4 -1\nALU\nALU\n")
                            f.write(f"ST 0x{lbase + 0x08000000 + w_off:x} {lines_per_op}\n")
                            f.write("ENDLOOP\nWAITCNT 0 -1\nEXIT\nENDWAVE\n")
                        f.write("ENDWG\n")
        elif mode == "xgpu_barrier":
            wgs_per_gpu = 32
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write("# 8-GPU xGMI3 grid_sync + XGpuSync Epoch Barrier (barrier.cuh)\n")
                for src in range(8):
                    lbar = (src << GPU_SHIFT) + 0x00020000
                    for u in range(wgs_per_gpu):
                        f.write(f"WG gpu={src} xcd={u % 8} vgprs=48 lds=0\n")
                        for w in range(waves_per_wg):
                            f.write("WAVE\n")
                            if w == 0:
                                f.write(f"ATOMIC 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                f.write(f"LD 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                if u == 0:
                                    for p in range(1, 8):
                                        peer = (src + p) % 8
                                        f.write(f"ST 0x{(peer << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\n")
                                    f.write("WAITCNT 0 -1\n")
                                peer = (src + 1 + (u % 7)) % 8
                                f.write(f"LD 0x{(peer << GPU_SHIFT) + 0x00030000 + peer * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                            f.write("EXIT\nENDWAVE\n")
                        f.write("ENDWG\n")
        elif mode in ("petit_direct_push", "petit_combine_sync"):
            per_peer_bytes = max(bytes_per_op, bucket // 7)
            cus_per_peer = 4 if per_peer_bytes <= 1024 * 1024 else 8
            ops_peer = max(1, (per_peer_bytes + bytes_per_op - 1) // bytes_per_op)
            ops_per_wave = max(1, (ops_peer + cus_per_peer * waves_per_wg - 1) // (cus_per_peer * waves_per_wg))
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(f"# 8-GPU xGMI3 {mode} ({bucket} B, {per_peer_bytes} B/peer)\n")
                for src in range(8):
                    lbar = (src << GPU_SHIFT) + 0x00020000
                    for dst in range(8):
                        if dst == src:
                            continue
                        rbase = (dst << GPU_SHIFT) + (src << 26)
                        rticket = (dst << GPU_SHIFT) + 0x00040000 + src * 128
                        for u in range(cus_per_peer):
                            f.write(f"WG gpu={src} xcd={(dst + u) % 8} vgprs=48 lds=0\n")
                            for w in range(waves_per_wg):
                                f.write("WAVE\n")
                                w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                                f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                                f.write(f"ST 0x{rbase + w_off:x} {lines_per_op} sc1\nWAITCNT 4 -1\n")
                                f.write("ENDLOOP\nWAITCNT 0 -1\n")
                                if w == 0:
                                    if mode == "petit_direct_push":
                                        f.write(f"ATOMIC 0x{rticket:x} 1 sc1\nWAITCNT 0 -1\n")
                                        f.write(f"LD 0x{(src << GPU_SHIFT) + 0x00040000 + dst * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                    else:
                                        f.write(f"ATOMIC 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                        f.write(f"ST 0x{(dst << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                        f.write(f"LD 0x{(dst << GPU_SHIFT) + 0x00030000 + dst * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                f.write("EXIT\nENDWAVE\n")
                            f.write("ENDWG\n")
        else:
            if mode == "allreduce":
                per_peer_bytes = max(bytes_per_op, (bucket * 2) // 8)
            else:
                # msg_bytes is already the (N-1)/N remote all-to-all volume distributed across 7 peers
                per_peer_bytes = max(bytes_per_op, bucket // 7)
            cus_per_peer = 4 if per_peer_bytes <= 1024 * 1024 else 8
            ops_peer = max(1, (per_peer_bytes + bytes_per_op - 1) // bytes_per_op)
            ops_per_wave = max(1, (ops_peer + cus_per_peer * waves_per_wg - 1) // (cus_per_peer * waves_per_wg))
            with open(htr_path, "w", encoding="utf-8") as f:
                f.write(f"# 8-GPU xGMI3 {mode} ({bucket} B, {per_peer_bytes} B/peer)\n")
                for src in range(8):
                    lbar = (src << GPU_SHIFT) + 0x00020000
                    for dst in range(8):
                        if dst == src:
                            continue
                        rbase = (dst << GPU_SHIFT) + (src << 26)
                        for u in range(cus_per_peer):
                            f.write(f"WG gpu={src} xcd={(dst + u) % 8} vgprs=48 lds=0\n")
                            for w in range(waves_per_wg):
                                f.write("WAVE\n")
                                w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                                f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                                f.write(f"ST 0x{rbase + w_off:x} {lines_per_op} sc0\nWAITCNT 4 -1\n")
                                f.write("ENDLOOP\nWAITCNT 0 -1\n")
                                if w == 0 and u == 0:
                                    f.write(f"ATOMIC 0x{lbar:x} 1 sc1\nWAITCNT 0 -1\n")
                                    f.write(f"ST 0x{(dst << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\nWAITCNT 0 -1\n")
                                f.write("EXIT\nENDWAVE\n")
                            f.write("ENDWG\n")

        res = self.run_htr(multi_arch, htr_path, cache_key=key)
        self.save_cache()
        try:
            os.remove(htr_path)
        except OSError:
            pass
        return res["us"]
