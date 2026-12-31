"""Controlled C++ L1 verification for 7-class `mem_class` telemetry, cross-class cache evictions,
HBM FR-FCFS read/write turnaround interference, and shared cross-IOD SDF Ring contention
under concurrent multi-stream execution (`Shared Expert [weight+act]` || `MoRI EP [symm_data+symm_flag]`).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_BIN = REPO_ROOT / "modules" / "microarch" / "heterosim_cpu"
SIM_CHK_BIN = REPO_ROOT / "modules" / "microarch" / "heterosim_cpu_chk"


def _build_contention_program(concurrent: bool) -> str:
    """Emit a 2-GPU multi-stream HTR program stressing shared MALL, HBM FR-FCFS, and SDF Ring."""
    lines = [
        "HEADER schema_ver=2 arch=gfx942 gpus=2 name=mem_class_contention",
        "REGION 0x0100000000 0x0100000000 domain=local mtype=rw mclass=weight",
        "REGION 0x0200000000 0x0100000000 domain=local mtype=rw mclass=act",
        "REGION 0x0400000000 0x0100000000 domain=local mtype=rw mclass=kv_cache",
        "REGION 0x0800000000 0x0100000000 domain=xgmi mtype=nc mclass=symm_data",
        "REGION 0x0fc0000000 0x0010000000 domain=xgmi mtype=uc mclass=symm_flag",
        "",
    ]
    # Helper: line index = (k << 11) | k hashes to L2 set 0 (swizzle_set(line, 2048, 11) == 0);
    # stride 4 MiB (0x400000) maps to the exact same MALL set & HBM channel on MI300X!
    # Kernel 0 (main): warm ACT lines in L2 set 0 & MALL set 0 before concurrent phase
    lines += [
        "STREAM main",
        "KERNEL k0_act_producer stream=main role=compute launch_cyc=200",
    ]
    for g in range(2):
        for cta in range(4):
            lines.append(f"WG gpu={g} xcd={cta % 4} vgprs=64 sgprs=32 lds=8192")
            lines.append("WAVE")
            for i in range(16):
                # Map directly into L2 set 0 and MALL set 0 across 16 ways
                l2_set0_off = (((i + 1) << 11) | (i + 1)) * 128
                mall_set0_off = i * 0x400000
                va_l2 = 0x0200000000 + l2_set0_off
                va_mall = 0x0240000000 + mall_set0_off
                lines.append(f"ST 0x{va_l2:x} 1 0 1 peer={g} mclass=act")
                lines.append(f"ST 0x{va_mall:x} 1 0 1 peer={g} mclass=act")
            lines.append("WAITCNT 0 0 0")
            lines.append("EXIT")
            lines.append("ENDWAVE")
            lines.append("ENDWG")
    lines.append("ENDKERNEL")
    lines.append("EVENT_RECORD ev_act_ready stream=main")
    lines.append("")

    # Kernel 1 (alt_shared): Shared Expert + KV Cache streaming reads (WEIGHT + KV_CACHE + ACT)
    # Deliberately maps 20 WEIGHT/KV lines onto L2 set 0 & MALL set 0 to evict warm ACT lines
    lines.append("STREAM alt_shared")
    lines.append("EVENT_WAIT ev_act_ready stream=alt_shared")
    lines.append("KERNEL k1_shared_expert stream=alt_shared role=compute launch_cyc=200")
    for g in range(2):
        for cta in range(8):
            lines.append(f"WG gpu={g} xcd={cta % 4} vgprs=64 sgprs=32 lds=8192")
            lines.append("WAVE")
            for i in range(20):
                l2_off_w = (((32 + cta * 24 + i) << 11) | ((32 + cta * 24 + i) & 2047)) * 128
                mall_off_w = (32 + cta * 24 + i) * 0x400000
                kv_off = (((256 + cta * 24 + i) << 11) | ((256 + cta * 24 + i) & 2047)) * 128
                w_va = 0x0100000000 + l2_off_w
                w_mall_va = 0x0140000000 + (mall_off_w & 0x3FFFFFFF)
                kv_va = 0x0400000000 + kv_off
                a_va = 0x0200000000 + (((((i % 16) + 1) << 11) | ((i % 16) + 1)) * 128)
                lines.append(f"LD 0x{w_va:x} 1 0 1 -1 peer={g} mclass=weight")
                lines.append(f"LD 0x{w_mall_va:x} 2 2 1 -1 peer={g} mclass=weight")
                lines.append(f"LD 0x{kv_va:x} 2 4 1 -1 peer={g} mclass=kv_cache")
                lines.append(f"LD 0x{a_va:x} 1 8 1 -1 peer={g} mclass=act")
            lines.append("WAITCNT 0 0 0")
            lines.append("EXIT")
            lines.append("ENDWAVE")
            lines.append("ENDWG")
    lines.append("ENDKERNEL")
    lines.append("EVENT_RECORD ev_shared_done stream=alt_shared")
    lines.append("")

    # Kernel 2 (comm): MoRI EP P2P writes (SYMM_DATA nc + SYMM_FLAG uc) across GPUs
    lines.append("STREAM comm")
    if concurrent:
        lines.append("EVENT_WAIT ev_act_ready stream=comm")
    else:
        lines.append("EVENT_WAIT ev_shared_done stream=comm")
    lines.append("KERNEL k2_mori_ep_push stream=comm role=comm launch_cyc=200")
    for g in range(2):
        peer = 1 - g
        for cta in range(8):
            lines.append(f"WG gpu={g} xcd={cta % 4} vgprs=64 sgprs=32 lds=8192")
            lines.append("WAVE")
            for i in range(24):
                # Stride 4 MiB hits MALL set 0 on destination peer GPU
                s_va = 0x0800000000 + ((cta * 24 + i) * 0x400000)
                lines.append(f"ST 0x{s_va:x} 4 0 1 peer={peer} domain=xgmi mtype=nc vc=bulk mclass=symm_data")
            f_va = 0x0FC0000000 + cta * 128
            lines.append(f"ATOMIC 0x{f_va:x} 1 0 1 -1 peer={peer} domain=xgmi mtype=uc vc=lat scope=system mclass=symm_flag")
            lines.append("WAITCNT 0 0 0")
            lines.append("EXIT")
            lines.append("ENDWAVE")
            lines.append("ENDWG")
    lines.append("ENDKERNEL")
    return "\n".join(lines) + "\n"


class TestMemClassContention(unittest.TestCase):
    @unittest.skipUnless(SIM_BIN.is_file(), "heterosim_cpu binary not built")
    def test_multistream_io_contention_and_eviction_matrix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hsim_mc_test_") as td:
            prog_conc = Path(td) / "conc.htr"
            out_conc = Path(td) / "conc_out.json"
            prog_ser = Path(td) / "ser.htr"
            out_ser = Path(td) / "ser_out.json"
            prog_conc.write_text(_build_contention_program(concurrent=True), encoding="utf-8")
            prog_ser.write_text(_build_contention_program(concurrent=False), encoding="utf-8")

            base_args = [
                "--backend", "cpu",
                "--arch", "mi300x-8g",
                "--gpus", "2",
                "--xcds", "4",
                "--cus", "4",
                "--sym", "0",
                "--fidelity", "cycle",
                "--threads", "2",
            ]
            r_conc = subprocess.run(
                [str(SIM_BIN)] + base_args + ["--trace", str(prog_conc), "--lockstep-out", str(out_conc)],
                capture_output=True, text=True, check=True,
            )
            r_ser = subprocess.run(
                [str(SIM_BIN)] + base_args + ["--trace", str(prog_ser), "--lockstep-out", str(out_ser)],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(r_conc.returncode, 0)
            self.assertEqual(r_ser.returncode, 0)

            j_conc = json.loads(out_conc.read_text(encoding="utf-8"))
            j_ser = json.loads(out_ser.read_text(encoding="utf-8"))

            # 1. Multi-stream concurrency produces real overlap and shorter total makespan than serial
            self.assertGreater(j_conc["concurrent_overlap_cycles"], 0)
            self.assertEqual(j_ser["concurrent_overlap_cycles"], 0)
            self.assertLess(j_conc["total_cycles"], j_ser["total_cycles"])

            # 2. mem_class_telemetry populated across all active classes
            mc = j_conc.get("mem_class_telemetry")
            self.assertIsInstance(mc, dict)
            pc = mc["per_class"]
            self.assertEqual(
                mc["classes"],
                ["act", "weight", "moe_weight", "kv_cache", "meta_scale", "symm_data", "symm_flag", "host_io"],
            )
            self.assertGreater(pc["weight"]["hbm_rd_bytes"], 0)
            self.assertGreater(pc["kv_cache"]["hbm_rd_bytes"], 0)
            self.assertGreater(pc["symm_data"]["hbm_wr_bytes"], 0)
            self.assertGreater(pc["symm_data"]["xgmi_tx_bytes"], 0)
            self.assertGreater(pc["symm_flag"]["ic_bypass_uc"], 0)

            # 3. Cross-IOD SDF Ring contention captures BOTH local AND xGMI cross-IOD requests
            self.assertGreater(pc["symm_data"]["noc_cross_iod_reqs"], 0)
            self.assertGreater(pc["act"]["noc_cross_iod_reqs"] + pc["weight"]["noc_cross_iod_reqs"], 0)

            # 4. HBM FR-FCFS read/write turnaround contention is non-zero under concurrent compute + comm
            tot_wr_turns = sum(int(pc[c]["hbm_wr_drain_turns"]) for c in mc["classes"])
            self.assertGreater(tot_wr_turns, 0)

            # 5. Cross-class eviction matrices exist with exact 8x8 shape and non-zero cross-class evictions
            l2_mat = mc["l2_evict_matrix"]
            ic_mat = mc["ic_evict_matrix"]
            self.assertEqual(len(l2_mat), 8)
            self.assertEqual(len(ic_mat), 8)
            off_diag_l2 = sum(l2_mat[i][j] for i in range(8) for j in range(8) if i != j)
            off_diag_ic = sum(ic_mat[i][j] for i in range(8) for j in range(8) if i != j)
            self.assertGreater(off_diag_l2, 0)
            self.assertGreater(off_diag_ic, 0)

            # 6. Strict window-invariance + HSIM_CHECK_ORDER verification on shared xGMI/local SDF Ring
            if SIM_CHK_BIN.is_file():
                out_w1 = Path(td) / "conc_w1.json"
                out_wdef = Path(td) / "conc_wdef.json"
                subprocess.run(
                    [str(SIM_CHK_BIN)] + base_args + ["--window", "1", "--trace", str(prog_conc), "--lockstep-out", str(out_w1)],
                    capture_output=True, text=True, check=True,
                )
                subprocess.run(
                    [str(SIM_CHK_BIN)] + base_args + ["--trace", str(prog_conc), "--lockstep-out", str(out_wdef)],
                    capture_output=True, text=True, check=True,
                )
                j_w1 = json.loads(out_w1.read_text(encoding="utf-8"))
                j_wd = json.loads(out_wdef.read_text(encoding="utf-8"))
                self.assertEqual(j_w1["total_cycles"], j_wd["total_cycles"])
                self.assertEqual(j_w1["mem_class_telemetry"], j_wd["mem_class_telemetry"])

    def test_unknown_store_does_not_wrap_explicit_signal_counter(self) -> None:
        """Regression test: plain ST (unknown payload) touching a signal address between
        explicit ATOMIC signal=1 writes must never overwrite signal_val_ with UINT64_MAX
        and cause UINT64_MAX + 1 == 0 wraparound / spin-wait deadlock."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory() as td:
            htr = Path(td) / "sig_nowrap.htr"
            out_json = Path(td) / "sig_nowrap_out.json"
            # GPU 0 writes ATOMIC signal=1, then plain ST (no signal=), then second ATOMIC signal=1
            # to GPU 1's flag 0x10fc0410000; GPU 1 waits for until=2 after a brief delay.
            htr.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=128 waves_per_wg=2",
                    "REGION 0xfc0000000 0x10000000 domain=xgmi",
                    "WG gpu=0 xcd=0",
                    "  WAVE",
                    "    ATOMIC 0xfc0410000 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    ST 0xfc0410000 1 1 2 sc1 peer=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    ATOMIC 0xfc0410000 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    EXIT",
                    "  ENDWAVE",
                    "  WAVE",
                    "    NOP 8",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                    "WG gpu=1 xcd=0",
                    "  WAVE",
                    "    NOP 400",
                    "    LABEL wait_flag",
                    "    CBR wait_flag wait=0x10fc0410000 until=2 op=ge",
                    "    BARRIER",
                    "    EXIT",
                    "  ENDWAVE",
                    "  WAVE",
                    "    BARRIER",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ]) + "\n",
                encoding="utf-8",
            )
            r = subprocess.run(
                [
                    str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-hf", "--gpus", "2",
                    "--xcds", "1", "--cus", "4", "--sym", "0", "--fidelity", "cycle",
                    "--threads", "2", "--trace", str(htr), "--lockstep-out", str(out_json),
                ],
                capture_output=True, text=True, timeout=10, check=True,
            )
            self.assertNotIn("deadlock", r.stderr.lower())

    def test_uniform_prob_branch_prevents_intra_wg_barrier_deadlock(self) -> None:
        """Workgroup-uniform CBR (uniform=1) hashes on (wg_seed, byte_pc, execs) so all waves
        in a workgroup take identical branch decisions across BARRIER even when Wave 0 has
        extra injected lead instructions shifting its instruction index cur_pc."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory() as td:
            htr = Path(td) / "uniform_bar.htr"
            lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=16 block=256 waves_per_wg=4",
                "REGION 0xfc0000000 0x10000000 domain=xgmi",
            ]
            for g in range(2):
                for c in range(8):
                    lines.append(f"WG gpu={g} xcd=0")
                    for w in range(4):
                        lines.append("  WAVE")
                        if w == 0:
                            # Shift cur_pc of wave 0 by +3 relative to waves 1..3 (mirrors comm lead injection)
                            lines.extend([
                                "    NOP 1 pc=0x04",
                                "    NOP 1 pc=0x08",
                                "    NOP 1 pc=0x0c",
                            ])
                        lines.extend([
                            "    CBR skip_bar prob=0.5000 pc=0x100 uniform=1",
                            "    ALU 1 0 0 pc=0x104",
                            "    BARRIER pc=0x108",
                            "    LABEL skip_bar",
                            "    CBR done_early prob=0.5000 pc=0x110 uniform=1",
                            "    BARRIER pc=0x114",
                            "    LABEL done_early",
                            "    EXIT pc=0x118",
                            "  ENDWAVE",
                        ])
                    lines.append("ENDWG")
            htr.write_text("\n".join(lines) + "\n", encoding="utf-8")

            for fid in ("cycle", "fast"):
                out_j = Path(td) / f"uni_{fid}.json"
                r = subprocess.run(
                    [
                        str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-hf", "--gpus", "2",
                        "--xcds", "1", "--cus", "4", "--sym", "0", "--fidelity", fid,
                        "--threads", "2", "--trace", str(htr), "--lockstep-out", str(out_j),
                    ],
                    capture_output=True, text=True, timeout=10, check=True,
                )
                self.assertNotIn("deadlock", r.stderr.lower())
                if out_j.is_file():
                    doc = json.loads(out_j.read_text(encoding="utf-8"))
                    self.assertEqual(doc.get("deadlock_guard_wakes", 0), 0)

    def test_multistream_fair_ace_round_robin_and_io_scale_isolation(self) -> None:
        """Multi-stream ACE scheduler must round-robin across per-stream queues (preventing
        a heavy compute stream from starving a concurrent comm stream) and must preserve each
        wave's own io_scale_x16 without cross-stream clobbering."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory() as td:
            comm_htr = Path(td) / "comm_s8.htr"
            comp_htr = Path(td) / "comp_s1.htr"
            prog_conc = Path(td) / "prog_conc.htr"
            prog_solo = Path(td) / "prog_solo.htr"

            # Comm kernel: io_scale=8.0, 2 CTAs/GPU, cross-GPU symm_data ST + ATOMIC signal=1 + wait
            c_lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=4 block=128 waves_per_wg=2",
                "REGION 0xf80000000 0x40000000 domain=xgmi",
                "REGION 0xfc0000000 0x10000000 domain=xgmi",
            ]
            for g in range(2):
                peer = 1 - g
                for ci in range(2):
                    c_lines.append(f"WG gpu={g} xcd=0 io_scale=8.0")
                    c_lines.extend([
                        "  WAVE",
                        f"    ST 0xf8000{ci}000 4 1 2 sc1 peer={peer} vc=lat domain=xgmi mclass=symm_data",
                        "    WAITCNT 0 -1",
                        f"    ATOMIC 0xfc041{ci}000 1 sc1 op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                        "    WAITCNT 0 -1",
                        "    LABEL spin_r",
                        f"    CBR spin_r wait=0x{(g << 40) | (0xfc0410000 + ci * 0x1000):x} until=1 op=ge",
                        "    BARRIER",
                        "    EXIT",
                        "  ENDWAVE",
                        "  WAVE",
                        "    BARRIER",
                        "    EXIT",
                        "  ENDWAVE",
                        "ENDWG",
                    ])
            comm_htr.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

            # Heavy compute kernel: io_scale=1.0, 16 CTAs/GPU (exceeds 2-CU resident capacity)
            k_lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=32 block=128 waves_per_wg=2",
            ]
            for g in range(2):
                for ci in range(16):
                    k_lines.append(f"WG gpu={g} xcd=0 io_scale=1.0")
                    for _ in range(2):
                        k_lines.extend([
                            "  WAVE",
                            f"    LD 0x{g:x}0001{ci:02x}00 2 1 2 nt mclass=weight",
                            "    WAITCNT 0 -1",
                            "    ALU 1 0 0",
                            "    NOP 40",
                            "    EXIT",
                            "  ENDWAVE",
                        ])
                    k_lines.append("ENDWG")
            comp_htr.write_text("\n".join(k_lines) + "\n", encoding="utf-8")

            prog_conc.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 name=ace_rr_conc",
                    "STREAM main",
                    f"KERNEL heavy_comp stream=main role=compute launch_cyc=0 flush_l1=0 trace={comp_htr}",
                    "STREAM comm",
                    f"KERNEL peer_comm stream=comm role=comm launch_cyc=0 flush_l1=0 trace={comm_htr}",
                ]) + "\n",
                encoding="utf-8",
            )
            prog_solo.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 name=ace_rr_solo",
                    "STREAM comm",
                    f"KERNEL peer_comm stream=comm role=comm launch_cyc=0 flush_l1=0 trace={comm_htr}",
                ]) + "\n",
                encoding="utf-8",
            )

            out_conc = Path(td) / "conc.json"
            out_solo = Path(td) / "solo.json"
            base = [
                str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                "--xcds", "1", "--cus", "2", "--sym", "0", "--fidelity", "cycle", "--threads", "2",
            ]
            r_conc = subprocess.run(
                base + ["--trace", str(prog_conc), "--lockstep-out", str(out_conc)],
                capture_output=True, text=True, timeout=15, check=True,
            )
            r_solo = subprocess.run(
                base + ["--trace", str(prog_solo), "--lockstep-out", str(out_solo)],
                capture_output=True, text=True, timeout=15, check=True,
            )
            self.assertNotIn("deadlock", r_conc.stderr.lower())
            self.assertNotIn("deadlock", r_solo.stderr.lower())
            j_conc = json.loads(out_conc.read_text(encoding="utf-8"))
            j_solo = json.loads(out_solo.read_text(encoding="utf-8"))
            self.assertEqual(j_conc["deadlock_guard_wakes"], 0)
            self.assertGreater(j_conc["concurrent_overlap_cycles"], 0)
            # Comm xGMI tx_bytes MUST be identical (io_scale=8.0 preserved, not clobbered to 1.0 by heavy_comp!)
            conc_xgmi = int(j_conc["mem_class_telemetry"]["per_class"]["symm_data"]["xgmi_tx_bytes"])
            solo_xgmi = int(j_solo["mem_class_telemetry"]["per_class"]["symm_data"]["xgmi_tx_bytes"])
            self.assertEqual(conc_xgmi, solo_xgmi)
            # 2 GPUs * 2 CTAs * 4 lines * 128B * io_scale(8.0) = 16384B (clobbered io_scale=1.0 would be 2048B)
            self.assertGreaterEqual(conc_xgmi, 16384)

    def test_multistream_cyclic_events_fail_fast_in_cpp(self) -> None:
        """Cyclic or unrecorded wait_events in a multi-stream lockstep program must fail fast
        at C++ entry with a clear diagnostic instead of spinning until timeout."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory() as td:
            k_htr = Path(td) / "tiny.htr"
            k_htr.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                    "WG gpu=0 xcd=0",
                    "  WAVE",
                    "    NOP 4",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                    "WG gpu=1 xcd=0",
                    "  WAVE",
                    "    NOP 4",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ]) + "\n",
                encoding="utf-8",
            )
            prog_cyc = Path(td) / "cyclic.htr"
            prog_cyc.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 name=cyclic_events",
                    "STREAM s0",
                    "EVENT_WAIT ev_b stream=s0",
                    f"KERNEL k0 stream=s0 role=compute launch_cyc=0 flush_l1=0 trace={k_htr}",
                    "EVENT_RECORD ev_a stream=s0",
                    "STREAM s1",
                    "EVENT_WAIT ev_a stream=s1",
                    f"KERNEL k1 stream=s1 role=comm launch_cyc=0 flush_l1=0 trace={k_htr}",
                    "EVENT_RECORD ev_b stream=s1",
                ]) + "\n",
                encoding="utf-8",
            )
            out_j = Path(td) / "cyc.json"
            r = subprocess.run(
                [
                    str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                    "--xcds", "1", "--cus", "2", "--sym", "0", "--fidelity", "cycle",
                    "--threads", "1", "--trace", str(prog_cyc), "--lockstep-out", str(out_j),
                ],
                capture_output=True, text=True, timeout=5,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("event DAG deadlock", r.stderr)

    def test_deadlock_guard_reports_nonzero_wakes_in_lockstep_json(self) -> None:
        """An unresolvable wait condition must report deadlock_guard_wakes > 0 in lockstep JSON
        and print DEADLOCK_GUARD diagnostics so callers can fail fast instead of masking corruption."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory() as td:
            bad_htr = Path(td) / "unsat.htr"
            bad_htr.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                    "REGION 0xfc0000000 0x10000000 domain=xgmi",
                    "WG gpu=0 xcd=0",
                    "  WAVE",
                    "    ATOMIC 0xfc0410000 1 sc1 op=add dtype=i32 scope=system peer=1 signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                    "WG gpu=1 xcd=0",
                    "  WAVE",
                    "    LABEL forever_wait",
                    "    CBR forever_wait wait=0x10fc0410000 until=5 op=ge",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ]) + "\n",
                encoding="utf-8",
            )
            prog = Path(td) / "prog_bad.htr"
            prog.write_text(
                "\n".join([
                    "HEADER schema_ver=2 arch=gfx942 gpus=2 name=unsat_wait",
                    f"KERNEL bad_comm role=comm launch_cyc=0 flush_l1=0 trace={bad_htr}",
                ]) + "\n",
                encoding="utf-8",
            )
            out_j = Path(td) / "bad_out.json"
            r = subprocess.run(
                [
                    str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                    "--xcds", "1", "--cus", "2", "--sym", "0", "--fidelity", "cycle",
                    "--threads", "2", "--trace", str(prog), "--lockstep-out", str(out_j),
                ],
                capture_output=True, text=True, timeout=10, check=True,
            )
            self.assertIn("DEADLOCK_GUARD:", r.stderr)
            doc = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertGreater(int(doc.get("deadlock_guard_wakes", 0)), 0)

    def test_early_loop_break_does_not_corrupt_causal_signal_addr(self) -> None:
        """Early break out of a CBR loop=N stride=1024 loop must unwind W.loop_addr_off
        (and explicit signal=1 writes must always target canonical in.addr) so peer barrier
        signals never miss their destination flag address."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory() as td:
            htr = Path(td) / "loop_break_sig.htr"
            lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                "REGION 0xfc0000000 0x10000000 domain=xgmi",
            ]
            for g in range(2):
                peer = 1 - g
                wait_va = (g << 40) | 0xfc0420000
                lines.extend([
                    f"WG gpu={g} xcd=0",
                    "  WAVE",
                    "    LABEL loop_top",
                    "    ALU 1 0 0",
                    "    CBR loop_break mask=0x2",  # iter 0: not taken; iter 1: BREAKS out with iters==1!
                    "    CBR loop_top loop=4 stride=1024",
                    "    LABEL loop_break",
                    f"    ATOMIC 0xfc0420000 1 sc1 op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    LABEL wait_peer",
                    f"    CBR wait_peer wait=0x{wait_va:x} until=1 op=ge",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ])
            htr.write_text("\n".join(lines) + "\n", encoding="utf-8")
            prog = Path(td) / "prog_lb.htr"
            prog.write_text(
                f"HEADER schema_ver=2 arch=gfx942 gpus=2 name=loop_break_sig\n"
                f"KERNEL k_lb role=comm launch_cyc=0 flush_l1=0 trace={htr}\n",
                encoding="utf-8",
            )
            for fid in ("cycle", "fast"):
                out_j = Path(td) / f"lb_{fid}.json"
                r = subprocess.run(
                    [
                        str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                        "--xcds", "1", "--cus", "2", "--sym", "0", "--fidelity", fid,
                        "--threads", "2", "--trace", str(prog), "--lockstep-out", str(out_j),
                    ],
                    capture_output=True, text=True, timeout=10, check=True,
                )
                self.assertNotIn("DEADLOCK_GUARD", r.stderr)
                doc = json.loads(out_j.read_text(encoding="utf-8"))
                self.assertEqual(int(doc.get("deadlock_guard_wakes", 0)), 0)

    def test_multistream_enforces_per_kernel_vgpr_lds_occupancy(self) -> None:
        """Multi-stream lockstep must enforce per-kernel VGPR/LDS CU occupancy
        (not flat uni_wgs_per_cu=8), while avoiding head-of-line blocking when a
        heavy 1-WG/CU compute kernel co-runs with a lightweight comm kernel."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory(prefix="hsim_occ_test_") as td:
            def _make_htr(path: Path, ctas_per_gpu: int, vgprs: int, lds: int) -> None:
                lines = [
                    f"HEADER schema_ver=2 arch=gfx942 gpus=2 grid={ctas_per_gpu * 2} block=128 waves_per_wg=2",
                ]
                for g in range(2):
                    for _ in range(ctas_per_gpu):
                        lines.append(f"WG gpu={g} xcd=0 vgprs={vgprs} sgprs=64 lds={lds}")
                        for _ in range(2):
                            lines.extend(["  WAVE", "    NOP 1000", "    EXIT", "  ENDWAVE"])
                        lines.append("ENDWG")
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            k1 = Path(td) / "heavy_1cta.htr"
            k4_heavy = Path(td) / "heavy_4cta.htr"
            k4_light = Path(td) / "light_4cta.htr"
            kcomm = Path(td) / "light_comm.htr"
            # vgprs=512 + lds=65536 => strictly 1 WG/CU on MI300X (64KB LDS / CU)
            _make_htr(k1, 1, vgprs=512, lds=65536)
            _make_htr(k4_heavy, 4, vgprs=512, lds=65536)
            # vgprs=32 + lds=0 => >= 4 WGs/CU, so all 4 CTAs execute concurrently in 1 wave
            _make_htr(k4_light, 4, vgprs=32, lds=0)

            c_lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                "REGION 0xfc0000000 0x10000000 domain=xgmi",
            ]
            for g in range(2):
                peer = 1 - g
                wait_va = (g << 40) | 0xfc0430000
                c_lines.extend([
                    f"WG gpu={g} xcd=0 vgprs=32 sgprs=16 lds=0",
                    "  WAVE",
                    f"    ATOMIC 0xfc0430000 1 sc1 op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    LABEL w_peer",
                    f"    CBR w_peer wait=0x{wait_va:x} until=1 op=ge",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ])
            kcomm.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

            p1 = Path(td) / "p1.htr"
            p4h = Path(td) / "p4h.htr"
            p4l = Path(td) / "p4l.htr"
            p4_conc = Path(td) / "p4_conc.htr"
            p1.write_text(
                f"HEADER schema_ver=2 arch=gfx942 gpus=2 name=occ_1\n"
                f"STREAM main\nKERNEL k_heavy stream=main role=compute launch_cyc=0 flush_l1=0 trace={k1}\n",
                encoding="utf-8",
            )
            p4h.write_text(
                f"HEADER schema_ver=2 arch=gfx942 gpus=2 name=occ_4h\n"
                f"STREAM main\nKERNEL k_heavy stream=main role=compute launch_cyc=0 flush_l1=0 trace={k4_heavy}\n",
                encoding="utf-8",
            )
            p4l.write_text(
                f"HEADER schema_ver=2 arch=gfx942 gpus=2 name=occ_4l\n"
                f"STREAM main\nKERNEL k_light stream=main role=compute launch_cyc=0 flush_l1=0 trace={k4_light}\n",
                encoding="utf-8",
            )
            p4_conc.write_text(
                f"HEADER schema_ver=2 arch=gfx942 gpus=2 name=occ_4_conc\n"
                f"STREAM main\nKERNEL k_heavy stream=main role=compute launch_cyc=0 flush_l1=0 trace={k4_heavy}\n"
                f"STREAM comm\nKERNEL k_comm stream=comm role=comm launch_cyc=0 flush_l1=0 trace={kcomm}\n",
                encoding="utf-8",
            )

            base = [
                str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                "--xcds", "1", "--cus", "1", "--sym", "0", "--fidelity", "cycle", "--threads", "2",
            ]
            o1, o4h, o4l, oc = Path(td) / "o1.json", Path(td) / "o4h.json", Path(td) / "o4l.json", Path(td) / "oc.json"
            for prog, outp in ((p1, o1), (p4h, o4h), (p4l, o4l), (p4_conc, oc)):
                subprocess.run(
                    base + ["--trace", str(prog), "--lockstep-out", str(outp)],
                    capture_output=True, text=True, timeout=10, check=True,
                )
            j1 = json.loads(o1.read_text(encoding="utf-8"))
            j4h = json.loads(o4h.read_text(encoding="utf-8"))
            j4l = json.loads(o4l.read_text(encoding="utf-8"))
            jc = json.loads(oc.read_text(encoding="utf-8"))

            d1 = max(r["end_cycle"] - r["start_cycle"] for r in j1["records"])
            d4h = max(r["end_cycle"] - r["start_cycle"] for r in j4h["records"])
            d4l = max(r["end_cycle"] - r["start_cycle"] for r in j4l["records"])
            # Light 4 CTAs run concurrently in 1 wave (~d1), while heavy 4 CTAs serialize into 4 waves (+3000 cyc!)
            self.assertLess(abs(d4l - d1), 100, f"expected light 4 CTAs in 1 wave (~d1={d1}), got d4l={d4l}")
            self.assertGreaterEqual(d4h - d1, 2900, f"expected heavy 4 CTAs in 4 waves (+3000 cyc), got d1={d1}, d4h={d4h}")
            self.assertEqual(int(jc.get("deadlock_guard_wakes", 0)), 0)

    def test_spmd_partner_ctas_no_fake_branch_divergence(self) -> None:
        """Partner CTAs across GPUs with the same local CTA index must hash uniform=1
        probabilistic CBRs identically (SPMD blockIdx semantics), avoiding synthetic
        cross-GPU sync stalls when arrival skew is zero."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory(prefix="hsim_spmd_cta_") as td:
            comm_htr = Path(td) / "spmd_comm.htr"
            lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=8 block=128 waves_per_wg=2",
                "REGION 0xfc0000000 0x10000000 domain=xgmi",
            ]
            # 4 local CTAs per GPU; each has 10 uniform=1 prob=0.5 branches gating a heavy NOP 800
            # before cross-GPU signal + wait on its local CTA flag slot.
            for g in range(2):
                peer = 1 - g
                for lc in range(4):
                    flag_off = lc * 0x80
                    sig_va = 0xfc0450000 + flag_off
                    wait_va = (g << 40) | sig_va
                    lines.append(f"WG gpu={g} xcd=0 vgprs=32 sgprs=32 lds=0")
                    for wi in range(2):
                        lines.append("  WAVE")
                        for bi in range(10):
                            pc_val = 0x1000 + bi * 0x20
                            lbl = f"skip_{g}_{lc}_{wi}_{bi}"
                            lines.append(f"    CBR {lbl} prob=0.5000 pc=0x{pc_val:x} uniform=1")
                            lines.append("    NOP 800")
                            lines.append(f"    LABEL {lbl}")
                        if wi == 0:
                            lines.append(
                                f"    ATOMIC 0x{sig_va:x} 1 sc1 op=add dtype=i32 scope=system "
                                f"peer={peer} signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag"
                            )
                            lines.append("    WAITCNT 0 -1")
                        lines.append(f"    LABEL spin_{g}_{lc}_{wi}")
                        lines.append(f"    CBR spin_{g}_{lc}_{wi} wait=0x{wait_va:x} until=1 op=ge")
                        lines.append("    EXIT")
                        lines.append("  ENDWAVE")
                    lines.append("ENDWG")
            comm_htr.write_text("\n".join(lines) + "\n", encoding="utf-8")

            mf = Path(td) / "mf.json"
            mf.write_text(json.dumps({
                "gpus": 2,
                "kernels": [{
                    "name": "spmd_sym_comm",
                    "role": "comm",
                    "trace": str(comm_htr),
                    "launch_cyc": 0,
                    "flush_l1": 0,
                    "flush_l2": 0,
                }],
            }), encoding="utf-8")
            out_j = Path(td) / "out.json"
            subprocess.run(
                [
                    str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                    "--xcds", "1", "--cus", "4", "--sym", "0", "--fidelity", "cycle", "--threads", "2",
                    "--lockstep-manifest", str(mf), "--lockstep-out", str(out_j),
                ],
                capture_output=True, text=True, timeout=15, check=True,
            )
            doc = json.loads(out_j.read_text(encoding="utf-8"))
            recs = sorted(doc["records"], key=lambda r: r["gpu_id"])
            self.assertEqual(len(recs), 2)
            # Identical SPMD branch paths => identical executed instruction counts and near-zero skew/wait.
            self.assertEqual(recs[0]["insts"], recs[1]["insts"])
            self.assertLess(abs(recs[0]["end_cycle"] - recs[1]["end_cycle"]), 100)
            for r in recs:
                self.assertLess(int(r["stall_event_wall"]), 150)

    def test_multistream_sync_wait_attribution_and_skew_window(self) -> None:
        """In multi-stream lockstep with genuine arrival skew:
        1) Concurrent compute kernels on another stream must have stall_event_wall == 0 and 0 wake_flows.
        2) Early-arriving GPU in the comm kernel gets true stall_event_wall and [ev_wait_start_cycle, ev_wait_end_cycle]
           inside its kernel span, while last-arriving GPU gets stall_event_wall == 0."""
        if not SIM_BIN.is_file():
            self.skipTest(f"missing simulator binary: {SIM_BIN}")

        with tempfile.TemporaryDirectory(prefix="hsim_ms_attr_") as td:
            # k0 (main): GPU 0 short (NOP 200), GPU 1 long (NOP 5200) -> 5000-cycle genuine arrival skew
            k0 = Path(td) / "k0_skew.htr"
            k0.write_text("\n".join([
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                "WG gpu=0 xcd=0 vgprs=32 sgprs=16 lds=0",
                "  WAVE", "    NOP 200", "    EXIT", "  ENDWAVE",
                "ENDWG",
                "WG gpu=1 xcd=0 vgprs=32 sgprs=16 lds=0",
                "  WAVE", "    NOP 5200", "    EXIT", "  ENDWAVE",
                "ENDWG",
            ]) + "\n", encoding="utf-8")

            # k1 (main): concurrent compute running on stream=main alongside k2 (stream=comm)
            k1 = Path(td) / "k1_compute.htr"
            k1.write_text("\n".join([
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                "WG gpu=0 xcd=0 vgprs=32 sgprs=16 lds=0",
                "  WAVE", "    NOP 7000", "    EXIT", "  ENDWAVE",
                "ENDWG",
                "WG gpu=1 xcd=0 vgprs=32 sgprs=16 lds=0",
                "  WAVE", "    NOP 7000", "    EXIT", "  ENDWAVE",
                "ENDWG",
            ]) + "\n", encoding="utf-8")

            # k2 (comm): starts after k0 via event ev_k0; does 1000 cyc work, signals peer, then waits at tail
            k2 = Path(td) / "k2_comm.htr"
            k2_lines = [
                "HEADER schema_ver=2 arch=gfx942 gpus=2 grid=2 block=64 waves_per_wg=1",
                "REGION 0xfc0000000 0x10000000 domain=xgmi",
            ]
            for g in range(2):
                peer = 1 - g
                wait_va = (g << 40) | 0xfc0460000
                k2_lines.extend([
                    f"WG gpu={g} xcd=0 vgprs=32 sgprs=16 lds=0",
                    "  WAVE",
                    "    NOP 1000",
                    f"    ATOMIC 0xfc0460000 1 sc1 op=add dtype=i32 scope=system peer={peer} signal=1 vc=lat domain=xgmi mtype=uc mclass=symm_flag",
                    "    WAITCNT 0 -1",
                    "    LABEL spin_tail",
                    f"    CBR spin_tail wait=0x{wait_va:x} until=1 op=ge",
                    "    EXIT",
                    "  ENDWAVE",
                    "ENDWG",
                ])
            k2.write_text("\n".join(k2_lines) + "\n", encoding="utf-8")

            mf = Path(td) / "mf_ms.json"
            mf.write_text(json.dumps({
                "gpus": 2,
                "kernels": [
                    {"name": "k0_skew", "role": "compute", "stream": "main", "trace": str(k0),
                     "launch_cyc": 0, "record_events": ["ev_k0"]},
                    {"name": "k1_compute", "role": "compute", "stream": "main", "trace": str(k1),
                     "launch_cyc": 0},
                    {"name": "k2_comm", "role": "comm", "stream": "comm", "trace": str(k2),
                     "launch_cyc": 0, "wait_events": ["ev_k0"]},
                ],
            }), encoding="utf-8")
            out_j = Path(td) / "out_ms.json"
            subprocess.run(
                [
                    str(SIM_BIN), "--backend", "cpu", "--arch", "mi300x-8g", "--gpus", "2",
                    "--xcds", "1", "--cus", "4", "--sym", "0", "--fidelity", "cycle", "--threads", "2",
                    "--lockstep-manifest", str(mf), "--lockstep-out", str(out_j),
                ],
                capture_output=True, text=True, timeout=15, check=True,
            )
            doc = json.loads(out_j.read_text(encoding="utf-8"))
            by_kg = {(r["kernel_idx"], r["gpu_id"]): r for r in doc["records"]}
            # Compute kernels k0 and k1 must NEVER receive comm sync waits!
            for k_idx in (0, 1):
                for g in (0, 1):
                    self.assertEqual(int(by_kg[(k_idx, g)]["stall_event_wall"]), 0)
            # Wake flows must be attributed exclusively to comm kernel k2 (index 2).
            wfs = doc.get("wake_flows") or []
            self.assertGreater(len(wfs), 0)
            self.assertTrue(all(int(w["kernel_idx"]) == 2 for w in wfs), f"misattributed wake_flows: {wfs}")
            # Comm kernel k2: early GPU 0 waits ~5000 cycles AFTER its 1000-cycle pre-wait work;
            # late GPU 1 arrives last and has 0 wait.
            r_g0 = by_kg[(2, 0)]
            r_g1 = by_kg[(2, 1)]
            self.assertGreater(int(r_g0["stall_event_wall"]), 3500)
            self.assertEqual(int(r_g1["stall_event_wall"]), 0)
            self.assertGreater(int(r_g0["ev_wait_start_cycle"]), int(r_g0["start_cycle"]) + 800)
            self.assertGreater(int(r_g0["ev_wait_end_cycle"]), int(r_g0["ev_wait_start_cycle"]))
            self.assertLessEqual(int(r_g0["ev_wait_end_cycle"]), int(r_g0["end_cycle"]))


if __name__ == "__main__":
    unittest.main()
