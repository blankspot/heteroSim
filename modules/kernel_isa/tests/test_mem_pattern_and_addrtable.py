"""
Round 5 P2 tests for memory `pattern=`, `lds_width`, preshuffle/XOR swizzle,
dependent-load `gather(K)`, Paged 5D KV `ADDRTABLE`, CFG surfacing, lockstep
wiring, end-to-end `heterosim_cpu` monotonicity, and `.htr` <-> `.htrb`
bit-exact roundtrip parity.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg
from modules.kernel_isa.src.gpu_registry import default_co_dir
from modules.kernel_isa.src.isa_extractor import (
    emit_htr,
    format_addrtable_line,
    infer_memory_pattern_profile,
)
from modules.kernel_isa.src.lockstep_layer import (
    format_paged_kv_addrtable,
    lift_real_co_for_lockstep,
)

SIM_BIN = os.path.join(REPO_ROOT, "modules", "microarch", "heterosim_cpu")


def _run_sim(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [SIM_BIN] + args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _parse_metrics(stdout: str) -> dict[str, int]:
    """Parse core L1/L2/IC/HBM/cycles/insts/pattern counters from heterosim_cpu stdout."""
    out: dict[str, int] = {}

    def _grab(name: str, pattern: str, default: int = 0) -> None:
        m = re.search(pattern, stdout)
        out[name] = int(m.group(1)) if m else default

    _grab("cycles", r"sim cycles (\d+)")
    _grab("insts", r"\binsts (\d+)\b")
    _grab("reqs", r"reqs->data plane (\d+)")
    _grab("l1_hit", r"L1 hit (\d+) merge \d+ miss \d+")
    _grab("l1_miss", r"L1 hit \d+ merge \d+ miss (\d+)")
    _grab("l2_hit", r"L2 hit (\d+) merge \d+")
    _grab("l2_merge", r"L2 hit \d+ merge (\d+)")
    _grab("ic_hit", r"IC hit (\d+)")
    _grab("hbm", r"\bHBM (\d+)\b")
    _grab("lds_conflicts", r"LDS conflict cyc (\d+)")
    _grab("gather_vmem", r"gather_vmem=(\d+)")
    _grab("addrtable_hits", r"addrtable_hits=(\d+)")
    return out


class TestMemPatternInference(unittest.TestCase):
    def test_01_fp8_preshuffle_gemm(self) -> None:
        prof = infer_memory_pattern_profile(
            "f8gemm_bpreshuffle_128x128_k32",
            disasm_lines=[
                "global_load_dwordx4 v[4:7], v2, s[0:1]",
                "ds_write_b128 v0, v[4:7]",
                "ds_read_b128 v[8:11], v1",
            ],
        )
        self.assertTrue(prof["weight_preshuffle"])
        self.assertEqual(prof["global_load_pattern"], "coalesced")
        self.assertEqual(prof["global_store_pattern"], "coalesced")
        self.assertEqual(prof["lds_width"], "r128")
        self.assertEqual(prof["confidence"], "disasm_heuristic")
        self.assertIsNone(prof["kv_layout"])

        # With source_hints -> source_verified
        prof_v = infer_memory_pattern_profile(
            "gemm_fp8_7168",
            source_hints={
                "weight_preshuffle": True,
                "global_load_pattern": "coalesced",
                "global_store_pattern": "strided",
                "store_stride_lines": 2,
                "lds_xor_swizzle": True,
                "lds_width": "r128",
            },
        )
        self.assertTrue(prof_v["weight_preshuffle"])
        self.assertEqual(prof_v["global_store_pattern"], "strided")
        self.assertEqual(prof_v["store_stride_lines"], 2)
        self.assertTrue(prof_v["lds_xor_swizzle"])
        self.assertEqual(prof_v["lds_pattern"], "coalesced")
        self.assertEqual(prof_v["confidence"], "source_verified")

    def test_02_moe_stage1_dependent_load_gather_and_clamp(self) -> None:
        disasm = [
            "global_load_dword v4, v2, s[0:1]",
            "s_waitcnt vmcnt(0)",
            "v_lshlrev_b32 v5, 4, v4",
            "global_load_dwordx4 v[8:11], v5, s[2:3]",
        ]
        prof = infer_memory_pattern_profile("fmoe_fp8_stage1", disasm_lines=disasm)
        self.assertEqual(prof["global_load_pattern"], "gather(16)")
        self.assertEqual(prof["confidence"], "disasm_heuristic")

        # Pure disasm dependent load without MoE name
        prof_dep = infer_memory_pattern_profile("custom_lookup_kernel", disasm_lines=disasm)
        self.assertEqual(prof_dep["global_load_pattern"], "gather(16)")

        # Clamping K into [1, 63]
        for raw_k, exp_k in ((0, 1), (-4, 1), (1, 1), (16, 16), (63, 63), (128, 63)):
            with self.subTest(raw_k=raw_k):
                p = infer_memory_pattern_profile(
                    "moe_stage1",
                    source_hints={"global_load_pattern": f"gather({raw_k})"},
                )
                self.assertEqual(p["global_load_pattern"], f"gather({exp_k})")
        p_hint = infer_memory_pattern_profile(
            "custom_k",
            disasm_lines=disasm,
            source_hints={"gather_k": 99},
        )
        self.assertEqual(p_hint["global_load_pattern"], "gather(63)")

    def test_03_paged_5d_kv_and_mla_compressed_kv(self) -> None:
        p_paged = infer_memory_pattern_profile(
            "paged_attention_v2_5d_kv",
            disasm_lines=["global_load_dwordx4 v[4:7], v2, s[0:1]"],
        )
        self.assertEqual(p_paged["kv_layout"], "paged_5d_kv")
        self.assertTrue(p_paged["global_load_pattern"].startswith("gather("))

        p_mla = infer_memory_pattern_profile(
            "decode_mla_compressed_kv",
            disasm_lines=["global_load_dwordx4 v[4:7], v2, s[0:1]"],
        )
        self.assertEqual(p_mla["kv_layout"], "mla_compressed_kv")
        self.assertEqual(p_mla["global_load_pattern"], "gather(8)")

    def test_04_lds_xor_swizzle_vs_unswizzled_strided(self) -> None:
        p_swz = infer_memory_pattern_profile(
            "lds_tile_load",
            disasm_lines=[
                "v_xor_b32 v3, v1, v2",
                "ds_read_b128 v[4:7], v3",
            ],
        )
        self.assertEqual(p_swz["lds_width"], "r128")
        self.assertTrue(p_swz["lds_xor_swizzle"])
        self.assertEqual(p_swz["lds_pattern"], "coalesced")

        p_unswz = infer_memory_pattern_profile(
            "lds_transpose_unswizzled",
            disasm_lines=[
                "v_lshlrev_b32 v3, 3, v1",
                "ds_read_b128 v[4:7], v3",
            ],
        )
        self.assertEqual(p_unswz["lds_width"], "r128")
        self.assertFalse(p_unswz["lds_xor_swizzle"])
        self.assertEqual(p_unswz["lds_pattern"], "strided")

    def test_05_addrtable_and_paged_kv_helpers(self) -> None:
        line = format_addrtable_line(0x40, [0x10000, 0x20000, 0x30000], peer=2)
        self.assertEqual(line, "ADDRTABLE pc=0x40 peer=2 0x10000 0x20000 0x30000")

        kv_line = format_paged_kv_addrtable(
            pc=0x80,
            block_table=[0, 5, 12],
            kv_base=0x0400000000,
            block_bytes=0x10000,
            peer=0,
        )
        self.assertEqual(
            kv_line,
            "ADDRTABLE pc=0x80 peer=0 0x400000000 0x400050000 0x4000c0000",
        )
        with self.assertRaises(ValueError):
            format_addrtable_line(0x40, [])
        with self.assertRaises(ValueError):
            format_paged_kv_addrtable(0x40, [], 0x1000, 0x100)
        with self.assertRaises(ValueError):
            format_paged_kv_addrtable(0x40, [1], 0x1000, 0)

    def test_06_emit_htr_mem_pattern_and_default_compat(self) -> None:
        meta = {"kernel_name": "fmoe_fp8_stage1", "vgprs": 64, "sgprs": 32, "lds_bytes": 16384}
        ops = [
            {"op": "LD", "srd_id": 0, "imm_off": 0, "nlines": 4, "dst": 0, "s0": 2, "s1": -1, "mods": [], "peer_off": 0},
            {"op": "LDS", "stride": 8, "dst": 4, "s0": 2, "s1": -1, "width": "b32"},
            {"op": "ST", "srd_id": 1, "imm_off": 0, "nlines": 4, "s0": 0, "s1": 2, "mods": [], "peer_off": 0},
            {"op": "EXIT"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_def = os.path.join(tmp, "def.htr")
            emit_htr(p_def, meta, ops, gpus=1, ctas_per_gpu=2, waves_per_cta=2, compact=True)
            with open(p_def, encoding="utf-8") as fh:
                txt_def = fh.read()
            self.assertNotIn("pattern=", txt_def)

            p_pat = os.path.join(tmp, "pat.htr")
            prof = {
                "global_load_pattern": "gather(16)",
                "global_store_pattern": "strided",
                "store_stride_lines": 4,
                "lds_width": "r128",
                "lds_pattern": "strided",
            }
            emit_htr(
                p_pat, meta, ops, gpus=1, ctas_per_gpu=2, waves_per_cta=2,
                compact=True, emit_mem_pattern=True, memory_pattern=prof,
            )
            with open(p_pat, encoding="utf-8") as fh:
                txt_pat = fh.read()
            self.assertIn("pattern=gather(16)", txt_pat)
            self.assertIn("pattern=strided stride=4", txt_pat)
            self.assertIn("LDS 8 4 2 -1 r128 pattern=strided", txt_pat)

            p_nc = os.path.join(tmp, "noncompact.htr")
            emit_htr(
                p_nc, meta, ops, gpus=1, ctas_per_gpu=1, waves_per_cta=1,
                compact=False, emit_mem_pattern=True, memory_pattern=prof,
            )
            with open(p_nc, encoding="utf-8") as fh:
                txt_nc = fh.read()
            self.assertIn("pattern=gather(16)", txt_nc)
            self.assertIn("pattern=strided stride=4", txt_nc)
            self.assertIn("LDS 8 4 2 -1 r128 pattern=strided", txt_nc)

    def test_07_cfg_inspector_and_lockstep_wiring(self) -> None:
        co_dir = default_co_dir()
        co_preshuf = os.path.join(co_dir, "f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co")
        self.assertTrue(os.path.isfile(co_preshuf), f"missing bundled co: {co_preshuf}")

        cfg = extract_kernel_cfg(co_preshuf, loop_iters=2)
        # Existing CFG keys preserved
        for key in ("metadata", "blocks", "edges", "kernarg_metadata", "comm_ir", "htr_preview"):
            self.assertIn(key, cfg)
        mp = cfg.get("memory_pattern_profile")
        self.assertIsInstance(mp, dict)
        self.assertTrue(mp["weight_preshuffle"])
        self.assertIn(mp["lds_width"], ("b32", "b64", "r128", "w128"))

        with tempfile.TemporaryDirectory() as tmp:
            h_def = os.path.join(tmp, "ls_def.htr")
            lift_real_co_for_lockstep(
                co_path=co_preshuf,
                out_htr_path=h_def,
                kernel_name="gemm_preshuffle",
                role="compute",
                num_gpus=2,
                per_rank_ctas=[2, 2],
                waves_per_cta=2,
                loop_iters=1,
            )
            with open(h_def, encoding="utf-8") as fh:
                t_def = fh.read()
            self.assertNotIn("pattern=", t_def)
            self.assertNotIn("ADDRTABLE ", t_def)

            h_pat = os.path.join(tmp, "ls_pat.htr")
            at_line = format_paged_kv_addrtable(0x100, [0, 7, 19], 0x0400000000, 0x10000)
            lift_real_co_for_lockstep(
                co_path=co_preshuf,
                out_htr_path=h_pat,
                kernel_name="gemm_preshuffle",
                role="compute",
                num_gpus=2,
                per_rank_ctas=[2, 2],
                waves_per_cta=2,
                loop_iters=1,
                memory_pattern={
                    "global_load_pattern": "gather(12)",
                    "global_store_pattern": "strided",
                    "store_stride_lines": 2,
                    "lds_pattern": "strided",
                    "lds_width": "r128",
                },
                addr_tables=[at_line],
            )
            with open(h_pat, encoding="utf-8") as fh:
                t_pat = fh.read()
            self.assertIn("pattern=gather(12)", t_pat)
            self.assertIn(at_line, t_pat)


@unittest.skipUnless(os.path.isfile(SIM_BIN) and os.access(SIM_BIN, os.X_OK), "heterosim_cpu not built")
class TestMemPatternAndAddrtableSim(unittest.TestCase):
    def _write_vmem_trace(self, path: str, pat_tok: str, *, extra_lines: list[str] | None = None, stride: int = 1) -> None:
        s_attr = f" stride={stride}" if stride > 1 else ""
        lines = [
            "HEADER schema_ver=2 arch=gfx942 gpus=1 grid=16 block=256 name=vmem_pat_test",
            "TEMPLATE w0",
        ]
        if extra_lines:
            lines.extend(extra_lines)
        for i in range(16):
            off = i * 0x2000
            lines.append(f"LD 0x{0x10000000 + off:x} 8 {(i % 8) * 4} 2 -1 pattern={pat_tok}{s_attr} pc=0x{(i + 1) * 8:x}")
        lines.extend([
            "WAITCNT 0 -1",
            "EXIT",
            "ENDTEMPLATE",
        ])
        for cta in range(16):
            lines.append(f"WG gpu=0 xcd={cta % 8} vgprs=64 sgprs=32 lds=16384")
            for w in range(4):
                lines.append(f"WAVE_FROM w0 off0=0x{(cta * 4 + w) * 0x10000:x}")
            lines.append("ENDWG")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def test_08_global_mem_pattern_monotonicity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics: dict[str, dict[str, int]] = {}
            specs = [
                ("broadcast", "broadcast", 1),
                ("coalesced", "coalesced", 1),
                ("strided", "strided", 8),
                ("gather16", "gather(16)", 1),
            ]
            for label, pat, st in specs:
                tr = os.path.join(tmp, f"{label}.htr")
                self._write_vmem_trace(tr, pat, stride=st)
                cp = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr, "--threads", "2"])
                self.assertEqual(cp.returncode, 0, f"{label} failed:\n{cp.stderr}")
                metrics[label] = _parse_metrics(cp.stdout)

            # broadcast issues 1 line per LD vs coalesced 8 lines -> strictly fewer reqs & cycles
            self.assertLess(metrics["broadcast"]["reqs"], metrics["coalesced"]["reqs"])
            self.assertLess(metrics["broadcast"]["cycles"], metrics["coalesced"]["cycles"])
            # gather(16) touches 16 distinct dispersed cachelines per LD -> strictly more reqs & HBM than coalesced
            self.assertGreater(metrics["gather16"]["reqs"], metrics["coalesced"]["reqs"])
            self.assertGreater(metrics["gather16"]["hbm"], metrics["coalesced"]["hbm"])
            self.assertGreater(metrics["gather16"]["cycles"], metrics["coalesced"]["cycles"])
            self.assertGreater(metrics["gather16"]["gather_vmem"], 0)
            # strided stride=8 touches dispersed cachelines -> distinct cycles/HBM vs coalesced
            self.assertNotEqual(
                (metrics["strided"]["cycles"], metrics["strided"]["hbm"], metrics["strided"]["l2_hit"]),
                (metrics["coalesced"]["cycles"], metrics["coalesced"]["hbm"], metrics["coalesced"]["l2_hit"]),
            )
            self.assertGreaterEqual(metrics["strided"]["cycles"], metrics["coalesced"]["cycles"])

    def test_09_lds_widths_and_bank_conflict_monotonicity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # For w128 (4 DWORDs/lane contiguous), conflict-free coalesced stride is 4;
            # b32/b64/r128 are conflict-free at stride 1 in the simulator's LDS model.
            for lw, base_stride in (("b32", 1), ("b64", 1), ("r128", 1), ("w128", 4)):
                with self.subTest(lds_width=lw):
                    tr_coal = os.path.join(tmp, f"lds_{lw}_coal.htr")
                    tr_str = os.path.join(tmp, f"lds_{lw}_str.htr")
                    for path, stride, pat in ((tr_coal, base_stride, "coalesced"), (tr_str, 8, "strided")):
                        lines = [
                            f"HEADER schema_ver=2 arch=gfx942 gpus=1 grid=8 block=256 name=lds_{lw}",
                            "TEMPLATE w0",
                        ]
                        for i in range(64):
                            lines.append(f"LDS {stride} {(i % 8) * 4} 2 -1 {lw} pattern={pat}")
                        lines.extend(["WAITCNT -1 0", "EXIT", "ENDTEMPLATE"])
                        for cta in range(8):
                            lines.append(f"WG gpu=0 xcd={cta % 8} vgprs=64 sgprs=32 lds=16384")
                            for w in range(4):
                                lines.append(f"WAVE_FROM w0 off0=0x{(cta * 4 + w) * 0x100:x}")
                            lines.append("ENDWG")
                        with open(path, "w", encoding="utf-8") as f:
                            f.write("\n".join(lines) + "\n")

                    cp_c = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr_coal, "--threads", "2"])
                    cp_s = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr_str, "--threads", "2"])
                    self.assertEqual(cp_c.returncode, 0, cp_c.stderr)
                    self.assertEqual(cp_s.returncode, 0, cp_s.stderr)
                    mc = _parse_metrics(cp_c.stdout)
                    ms = _parse_metrics(cp_s.stdout)
                    self.assertEqual(mc["lds_conflicts"], 0, f"expected 0 conflicts for {lw} stride={base_stride}: {mc}")
                    self.assertGreater(ms["lds_conflicts"], 0, f"expected >0 conflicts for {lw} stride=8: {ms}")
                    self.assertGreater(
                        ms["cycles"], mc["cycles"],
                        f"expected strided stride=8 bank-conflict slowdown for {lw}: coal={mc} str={ms}",
                    )

    def test_10_addrtable_changes_cache_behavior_and_htrb_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Build sequential trace (no ADDRTABLE) vs hot-reuse ADDRTABLE vs dispersed Paged-KV ADDRTABLE
            def _make_at_trace(path: str, addr_table_lines: list[str]) -> None:
                lines = [
                    "HEADER schema_ver=2 arch=gfx942 gpus=1 grid=8 block=256 name=addrtable_test",
                    "REGION 0x0400000000 0x0100000000 domain=local",
                    "TEMPLATE w0",
                ]
                lines.extend(addr_table_lines)
                for i in range(8):
                    pc = 0x100 + i * 0x10
                    lines.append(
                        f"LD 0x{0x0400000000 + i * 0x1000:x} 8 {(i % 4) * 4} 2 -1 pattern=gather(8) pc=0x{pc:x}"
                    )
                lines.extend([
                    "LDS 8 4 2 -1 r128 pattern=strided",
                    "WAITCNT 0 0",
                    "EXIT",
                    "ENDTEMPLATE",
                ])
                for cta in range(8):
                    lines.append(f"WG gpu=0 xcd={cta % 8} vgprs=64 sgprs=32 lds=16384")
                    for w in range(4):
                        lines.append(f"WAVE_FROM w0 off0=0x{(cta * 4 + w) * 0x1000:x}")
                    lines.append("ENDWG")
                with open(path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")

            tr_seq = os.path.join(tmp, "seq.htr")
            tr_hot = os.path.join(tmp, "hot_at.htr")
            tr_paged = os.path.join(tmp, "paged_at.htr")

            # Hot ADDRTABLE: every PC collapses onto the same 2 cachelines -> much higher L1/L2 hits
            hot_tables = [
                format_addrtable_line(0x100 + i * 0x10, [0x0400000000, 0x0400000080] * 4)
                for i in range(8)
            ]
            # Dispersed Paged KV ADDRTABLE across huge strides -> lower L1/L2 hits / more HBM
            paged_tables = [
                format_paged_kv_addrtable(
                    0x100 + i * 0x10,
                    [i * 13 + j * 97 for j in range(8)],
                    0x0400000000,
                    0x10000,
                )
                for i in range(8)
            ]

            _make_at_trace(tr_seq, [])
            _make_at_trace(tr_hot, hot_tables)
            _make_at_trace(tr_paged, paged_tables)

            cp_seq = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr_seq, "--threads", "1"])
            cp_hot = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr_hot, "--threads", "1"])
            cp_pgd = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr_paged, "--threads", "1"])
            self.assertEqual(cp_seq.returncode, 0, cp_seq.stderr)
            self.assertEqual(cp_hot.returncode, 0, cp_hot.stderr)
            self.assertEqual(cp_pgd.returncode, 0, cp_pgd.stderr)

            m_seq = _parse_metrics(cp_seq.stdout)
            m_hot = _parse_metrics(cp_hot.stdout)
            m_pgd = _parse_metrics(cp_pgd.stdout)

            # Hot ADDRTABLE must dramatically reduce HBM accesses / increase cache hits vs dispersed & sequential
            self.assertGreater(m_hot["addrtable_hits"], 0, f"hot={m_hot}")
            self.assertGreater(m_pgd["addrtable_hits"], 0, f"pgd={m_pgd}")
            self.assertEqual(m_seq["addrtable_hits"], 0, f"seq={m_seq}")
            self.assertLess(m_hot["hbm"], m_seq["hbm"], f"hot={m_hot} seq={m_seq}")
            self.assertLess(m_hot["hbm"], m_pgd["hbm"], f"hot={m_hot} pgd={m_pgd}")
            self.assertGreater(m_hot["l1_hit"] + m_hot["l2_hit"], m_pgd["l1_hit"] + m_pgd["l2_hit"])

            # End-to-end .htr <-> .htrb bit-exact roundtrip parity with pattern= and ADDRTABLE
            tr_pgd_htrb = os.path.join(tmp, "paged_at.htrb")
            cp_comp = _run_sim(["--trace", tr_paged, "--compile-htrb", tr_pgd_htrb])
            self.assertEqual(cp_comp.returncode, 0, cp_comp.stderr)
            self.assertTrue(os.path.isfile(tr_pgd_htrb))

            cp_htrb = _run_sim(["--arch", "mi300x-hf", "--fidelity", "cycle", "--trace", tr_pgd_htrb, "--threads", "1"])
            self.assertEqual(cp_htrb.returncode, 0, cp_htrb.stderr)
            m_htrb = _parse_metrics(cp_htrb.stdout)

            for field in (
                "cycles", "insts", "reqs", "l1_hit", "l1_miss",
                "l2_hit", "l2_merge", "ic_hit", "hbm", "lds_conflicts", "addrtable_hits",
            ):
                self.assertEqual(
                    m_htrb[field], m_pgd[field],
                    f".htr vs .htrb mismatch on {field}: htr={m_pgd} htrb={m_htrb}",
                )


if __name__ == "__main__":
    unittest.main()
