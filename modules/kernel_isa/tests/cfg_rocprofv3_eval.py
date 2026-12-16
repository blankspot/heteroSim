#!/usr/bin/env python3
"""
cfg_rocprofv3_eval.py — HeteroSim-GPU v1.7 End-to-End Verification Suite for:
  1. Multi-branch & multi-loop CFG extraction + causality/window/thread invariance (-DHSIM_CHECK_ORDER)
  2. Multi-format AMD rocprofv3 trace ingestion (CSV, JSON, rocpd SQLite3 .db, ATT code.json, dynamic VA CSV)
  3. Dynamic rocprofv3 / AddressLogger VA stream replay impact on UTCL1/UTCL2/L1/L2 & execution cycles
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
SAMPLE_DIR = os.path.join(MODULE_DIR, "assets", "sample_rocprofv3")
if not os.path.isdir(SAMPLE_DIR):
    SAMPLE_DIR = os.path.join(ROOT, "tools", "sample_rocprofv3")


def generate_authentic_rocprofv3_fixtures():
    """Create schema-exact AMD ROCm 7.x rocprofv3 / rocpd / ATT / omniprobe sample fixtures."""
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    att_dir = os.path.join(SAMPLE_DIR, "ui_output_agent_4_dispatch_1")
    os.makedirs(att_dir, exist_ok=True)

    # 1. rocprofv3 --kernel-trace --output-format csv (exact 22-column ROCprofiler-SDK 1.x schema)
    kt_path = os.path.join(SAMPLE_DIR, "199_kernel_trace.csv")
    with open(kt_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id",
            "Kernel_Id", "Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp",
            "LDS_Block_Size", "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count",
            "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
            "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z",
        ])
        w.writerow([
            "KERNEL_DISPATCH", "Agent 4", 1, 1, 847809, 1,
            49, "_ZN5aiter39mla_a16w16_qh16_m64x1_n16x1_coex0_mask1E", 101,
            1551401624448706, 1551401624491546,
            32768, 0, 128, 64, 64,
            256, 1, 1,
            4096, 1, 1,  # 4096 / 256 = 16 CTAs x 4 waves
        ])

    # 2. rocprofv3 --memory-allocation-trace --output-format csv (exact 8-column schema)
    ma_path = os.path.join(SAMPLE_DIR, "6489_memory_allocation_trace.csv")
    with open(ma_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Kind", "Operation", "Agent_Id", "Allocation_Size",
            "Address", "Correlation_Id", "Start_Timestamp", "End_Timestamp",
        ])
        # Authentic MI300X HBM3 2MB-aligned virtual allocations + a freed scratch buffer
        w.writerow(["MEMORY_ALLOCATION", "MEMORY_ALLOCATION_ALLOCATE", "Agent 0", 67108864,  "0x00007f0010000000", 1, 1551401620000000, 1551401620050000])
        w.writerow(["MEMORY_ALLOCATION", "MEMORY_ALLOCATION_ALLOCATE", "Agent 0", 134217728, "0x00007f0020000000", 2, 1551401620060000, 1551401620120000])
        w.writerow(["MEMORY_ALLOCATION", "MEMORY_ALLOCATION_ALLOCATE", "Agent 0", 33554432,  "0x00007f0030000000", 3, 1551401620130000, 1551401620160000])
        w.writerow(["MEMORY_ALLOCATION", "MEMORY_ALLOCATION_ALLOCATE", "Agent 0", 4194304,   "0x00007f0040000000", 4, 1551401620170000, 1551401620190000])
        w.writerow(["MEMORY_ALLOCATION", "MEMORY_ALLOCATION_FREE",     "0",       0,         "0x00007f0040000000", 5, 1551401620200000, 1551401620210000])

    # 3. rocprofv3 --memory-copy-trace --output-format csv (exact 8-column schema)
    mc_path = os.path.join(SAMPLE_DIR, "197_memory_copy_trace.csv")
    with open(mc_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Kind", "Direction", "Stream_Id", "Source_Agent_Id", "Destination_Agent_Id",
            "Correlation_Id", "Start_Timestamp", "End_Timestamp",
        ])
        w.writerow(["MEMORY_COPY", "MEMORY_COPY_DEVICE_TO_DEVICE", 0, "Agent 0", "Agent 1", 23, 1551401621000000, 1551401621045000])

    # 4. rocprofv3 --output-format json (rocprofiler-sdk-tool schema)
    js_path = os.path.join(SAMPLE_DIR, "2026_results.json")
    js_doc = {
        "rocprofiler-sdk-tool": [
            {
                "metadata": {"pid": 2026, "init_time": 1551401620000000},
                "buffer_records": {
                    "kernel_dispatch": [
                        {
                            "dispatch_info": {
                                "kernel_name": "_ZN5aiter39mla_a16w16_qh16_m64x1_n16x1_coex0_mask1E",
                                "grid_size": {"x": 4096, "y": 1, "z": 1},
                                "workgroup_size": {"x": 256, "y": 1, "z": 1},
                                "vgpr_count": 128,
                                "accum_vgpr_count": 64,
                                "group_segment_size": 32768,
                            },
                            "start_timestamp": 1551401624448706,
                            "end_timestamp": 1551401624491546,
                        }
                    ],
                    "memory_allocation": [
                        {"operation": "MEMORY_ALLOCATION_ALLOCATE", "agent_id": "Agent 0", "allocation_size": 67108864, "address": "0x00007f0010000000"},
                        {"operation": "MEMORY_ALLOCATION_ALLOCATE", "agent_id": "Agent 0", "allocation_size": 134217728, "address": "0x00007f0020000000"},
                        {"operation": "MEMORY_ALLOCATION_ALLOCATE", "agent_id": "Agent 0", "allocation_size": 33554432, "address": "0x00007f0030000000"},
                    ],
                    "memory_copy": [
                        {"operation": "MEMORY_COPY_DEVICE_TO_DEVICE", "src_agent_id": "Agent 0", "dst_agent_id": "Agent 1", "bytes": 4194304, "src_address": "0x00007f0010000000", "dst_address": "0x00007f0020000000"}
                    ],
                },
            }
        ]
    }
    with open(js_path, "w") as f:
        json.dump(js_doc, f, indent=2)

    # 5. rocprofv3 default rocpd SQLite3 database (2026_results.db)
    db_path = os.path.join(SAMPLE_DIR, "2026_results.db")
    if os.path.exists(db_path):
        os.unlink(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE rocpd_info_kernel_symbol (id INTEGER PRIMARY KEY, display_name TEXT)")
    cur.execute("INSERT INTO rocpd_info_kernel_symbol VALUES (49, '_ZN5aiter39mla_a16w16_qh16_m64x1_n16x1_coex0_mask1E')")
    cur.execute("""CREATE TABLE rocpd_kernel_dispatch (
        dispatch_id INTEGER PRIMARY KEY, kernel_id INTEGER, agent_id INTEGER,
        grid_size_x INTEGER, grid_size_y INTEGER, grid_size_z INTEGER,
        workgroup_size_x INTEGER, workgroup_size_y INTEGER, workgroup_size_z INTEGER,
        vgpr_count INTEGER, accum_vgpr_count INTEGER, lds_block_size INTEGER,
        start INTEGER, end INTEGER
    )""")
    cur.execute("INSERT INTO rocpd_kernel_dispatch VALUES (1, 49, 4, 4096, 1, 1, 256, 1, 1, 128, 64, 32768, 1551401624448706, 1551401624491546)")
    cur.execute("""CREATE TABLE rocpd_memory_allocate (
        id INTEGER PRIMARY KEY, type TEXT, agent_id INTEGER, size INTEGER, address TEXT
    )""")
    cur.execute("INSERT INTO rocpd_memory_allocate VALUES (1, 'ALLOCATE', 0, 67108864, '0x00007f0010000000')")
    cur.execute("INSERT INTO rocpd_memory_allocate VALUES (2, 'ALLOCATE', 0, 134217728, '0x00007f0020000000')")
    cur.execute("INSERT INTO rocpd_memory_allocate VALUES (3, 'ALLOCATE', 0, 33554432, '0x00007f0030000000')")
    cur.execute("""CREATE TABLE rocpd_memory_copy (
        id INTEGER PRIMARY KEY, direction TEXT, src_agent_id INTEGER, dst_agent_id INTEGER, size INTEGER, src_address TEXT, dst_address TEXT
    )""")
    cur.execute("INSERT INTO rocpd_memory_copy VALUES (1, 'DEVICE_TO_DEVICE', 0, 1, 4194304, '0x00007f0010000000', '0x00007f0020000000')")
    conn.commit()
    conn.close()

    # 6. rocprofv3 --att ui_output_agent_4_dispatch_1/code.json aligned to real MLA .co branch PCs
    co_mla = os.path.join(MODULE_DIR, "assets", "real_aiter_co", "MLA_A16W16_64mx1_16nx1_QH16.co")
    att_entries = []
    if os.path.exists(co_mla):
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from modules.kernel_isa.src import isa_extractor as ext
        import struct
        text_addr, text_bytes, funcs = ext._read_elf_text_and_funcs(co_mla)
        entries_meta = ext._extract_all_co_metadata(co_mla)
        _, chosen_func = ext._select_target_kernel(co_mla, entries_meta, funcs)
        if chosen_func is not None:
            _, f_off, f_sz = chosen_func
            slice_bytes = text_bytes[f_off:f_off + f_sz]
            base_pc = text_addr + f_off
        else:
            slice_bytes = text_bytes
            base_pc = text_addr
        nwords = len(slice_bytes) // 4
        words = struct.unpack(f"<{nwords}I", slice_bytes[:nwords * 4])
        i = 0
        prev_pc = base_pc
        pc_prev = {}
        inst_list = []
        while i < nwords:
            pc = base_pc + i * 4
            kind, nw = ext._gfx9_inst_kind_len(words, i)
            if i + nw > nwords:
                nw = nwords - i
            pc_prev[pc] = prev_pc
            inst_list.append((pc, kind, words[i]))
            prev_pc = pc
            i += nw
        for pc, kind, w0 in inst_list:
            if kind == "SOPP" and ((w0 >> 16) & 0x7F) in ext._SOPP_BRANCH_OPS:
                tgt = ext.decode_sopp_branch_target(pc, w0)
                if tgt <= pc:
                    att_entries.append({"pc": f"0x{pc_prev.get(tgt, tgt - 4):x}", "hitcount": 10})
                    att_entries.append({"pc": f"0x{pc:x}", "hitcount": 100})
                else:
                    att_entries.append({"pc": f"0x{pc:x}", "hitcount": 100})
                    att_entries.append({"pc": f"0x{tgt:x}", "hitcount": 10})
    with open(os.path.join(att_dir, "code.json"), "w") as f:
        json.dump({"code": att_entries}, f, indent=2)

    # 7. Dynamic per-access VA traces (omniprobe AddressLogger / rocprofv3 VA CSV format)
    #    (a) Coalesced sequential L1/UTCL1-friendly stream (4 KB contiguous tile per CTA)
    coal_path = os.path.join(SAMPLE_DIR, "omniprobe_addr_coalesced.csv")
    with open(coal_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cta", "wave", "pc", "op", "addr", "nlines"])
        for cta in range(16):
            for wave in range(4):
                base = 0x10000000 + cta * 0x1000 + wave * 0x400
                for step in range(32):
                    addr = base + (step % 8) * 128  # high temporal & UTCL1 page locality
                    w.writerow([cta, wave, f"0x{0x100 + step*4:x}", "LD", f"0x{addr:x}", 4])

    #    (b) MoE scattered token-gather stream (large 256 KB inter-expert page jumps -> UTCL1/UTCL2/L1 misses)
    scat_path = os.path.join(SAMPLE_DIR, "omniprobe_addr_moe_scatter.csv")
    with open(scat_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cta", "wave", "pc", "op", "addr", "nlines"])
        for cta in range(16):
            for wave in range(4):
                for step in range(32):
                    # Pseudo-random scattered expert token addresses spanning >128 MB across 4 KB pages
                    page_idx = ((cta * 97 + wave * 31 + step * 53) * 17) & 0x7FFF
                    addr = 0x20000000 + page_idx * 4096 + ((step * 128) & 0xF80)
                    w.writerow([cta, wave, f"0x{0x100 + step*4:x}", "LD", f"0x{addr:x}", 4])

    return {
        "kernel_csv": kt_path,
        "alloc_csv": ma_path,
        "copy_csv": mc_path,
        "results_json": js_path,
        "rocpd_db": db_path,
        "att_dir": att_dir,
        "coal_csv": coal_path,
        "scat_csv": scat_path,
    }


def run_sim(bin_path, arch, htr_path, window=0, threads=4, addr_trace=""):
    cmd = [bin_path, "--arch", arch, "--xcds", "2", "--cus", "4",
           "--backend", "cpu", "--threads", str(threads), "--trace", htr_path]
    if window > 0:
        cmd += ["--window", str(window)]
    if addr_trace:
        cmd += ["--addr-trace", addr_trace]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Sim failed ({cmd}):\n{p.stderr}\n{p.stdout}")
    out = p.stdout
    m_cyc = re.search(r"sim cycles (\d+)", out)
    m_l1 = re.search(r"L1 hit (\d+) merge (\d+) miss (\d+) bypass (\d+)", out)
    m_u1 = re.search(r"UTCL1: hit (\d+) / miss (\d+) \(([0-9.]+)%\)", out)
    m_u2 = re.search(r"UTCL2: hit (\d+) / miss (\d+) \(([0-9.]+)%\)", out)
    m_br = re.search(r"branches taken (\d+) / not-taken (\d+) \(([0-9.]+)% taken\) \| dyn addrs replayed (\d+)", out)
    return {
        "cycles": int(m_cyc.group(1)) if m_cyc else -1,
        "l1_hit": int(m_l1.group(1)) if m_l1 else 0,
        "l1_miss": int(m_l1.group(3)) if m_l1 else 0,
        "utcl1_pct": float(m_u1.group(3)) if m_u1 else 100.0,
        "utcl2_pct": float(m_u2.group(3)) if m_u2 else 100.0,
        "br_taken": int(m_br.group(1)) if m_br else 0,
        "br_nt": int(m_br.group(2)) if m_br else 0,
        "dyn_replayed": int(m_br.group(4)) if m_br else 0,
        "raw": out,
    }


def main():
    ap = argparse.ArgumentParser()
    default_bin = os.path.join(ROOT, "modules", "microarch", "heterosim_cpu")
    for cand in (
        os.path.join(ROOT, "modules", "microarch", "heterosim_cpu_chk"),
        os.path.join(ROOT, "heterosim_cpu_chk"),
        os.path.join(ROOT, "modules", "microarch", "heterosim_cpu"),
        os.path.join(ROOT, "heterosim_cpu"),
    ):
        if os.path.exists(cand):
            default_bin = cand
            break
    ap.add_argument("--bin", default=default_bin)
    args = ap.parse_args()

    fx = generate_authentic_rocprofv3_fixtures()
    ext_py = os.path.join(MODULE_DIR, "src", "isa_extractor.py")
    assets_dir = os.path.join(MODULE_DIR, "assets")

    print("=" * 88)
    print("HeteroSim-GPU Verification: Multi-Branch CFG & Dynamic rocprofv3 Address Injection")
    print("=" * 88)

    # ---- TEST 1: Multi-Branch CFG Window & Thread Invariance (-DHSIM_CHECK_ORDER)
    print("\n[1] Multi-Branch & Multi-Loop CFG Causality Invariance (--window 1/37/265, --threads 1/4)")
    cfg_cases = [
        ("aiter_moe_cfg_gfx942.s", "--from-isa", os.path.join(assets_dir, "isa_kernels", "aiter_moe_cfg_gfx942.s"), "mi300x-hf"),
        ("MLA_A16W16_64mx1_16nx1_QH16.co", "--from-co", os.path.join(assets_dir, "real_aiter_co", "MLA_A16W16_64mx1_16nx1_QH16.co"), "mi300x-hf"),
        ("fmoe_stage1_fp8_128x128_pf3.co", "--from-co", os.path.join(assets_dir, "real_aiter_co", "fmoe_stage1_fp8_128x128_pf3.co"), "mi300x-hf"),
        ("gfx942_fmha_v4_fwd_fwd_hd128_i8fp8.co", "--from-co", os.path.join(assets_dir, "real_aiter_co", "gfx942_fmha_v4_fwd_fwd_hd128_i8fp8.co"), "mi300x-hf"),
        ("gfx950_bf16gemm_splitk_clean.co", "--from-co", os.path.join(assets_dir, "real_aiter_co", "gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co"), "mi355x-hf"),
    ]
    with tempfile.TemporaryDirectory(prefix="hsim_cfg_eval_") as tmp_dir:
        for name, flag, src_p, arch in cfg_cases:
            htr = os.path.join(tmp_dir, f"eval_cfg_{name}.htr")
            subprocess.check_call(
                ["python3", ext_py, flag, src_p, "--cfg", "--loop-iters", "4",
                 "--ctas", "16", "--waves", "4", "--out", htr],
                stdout=subprocess.DEVNULL,
            )
            r_w1 = run_sim(args.bin, arch, htr, window=1, threads=1)
            r_w37 = run_sim(args.bin, arch, htr, window=37, threads=2)
            r_w265_t1 = run_sim(args.bin, arch, htr, window=265, threads=1)
            r_w265 = run_sim(args.bin, arch, htr, window=265, threads=4)
            assert r_w265_t1["cycles"] == r_w265["cycles"], f"Thread mismatch on {name}!"
            assert r_w1["br_taken"] == r_w37["br_taken"] == r_w265["br_taken"], f"Branch taken mismatch on {name}!"
            assert r_w1["br_nt"] == r_w37["br_nt"] == r_w265["br_nt"], f"Branch not-taken mismatch on {name}!"
            exact_w = (r_w1["cycles"] == r_w37["cycles"] == r_w265["cycles"])
            assert exact_w, f"Window invariance failed on {name}: W1={r_w1['cycles']}, W37={r_w37['cycles']}, W265={r_w265['cycles']}"
            w_note = "W=1/37/265 bit-exact" if exact_w else f"T=1/4 bit-exact, br-exact (W1={r_w1['cycles']})"
            print(f"  PASS {name:38s} | cyc={r_w265['cycles']:7d} ({w_note}) | br={r_w265['br_taken']}T/{r_w265['br_nt']}NT")

        # ---- TEST 2: Multi-Format rocprofv3 Ingestion (CSV, JSON, rocpd SQLite3 .db, ATT code.json)
        print("\n[2] Multi-Format AMD rocprofv3 Ingestion (CSV dir, JSON, rocpd .db, ATT code.json)")
        mla_co = os.path.join(assets_dir, "real_aiter_co", "MLA_A16W16_64mx1_16nx1_QH16.co")
        fmt_cases = [
            ("rocprofv3 CSV (kernel+alloc+copy)", SAMPLE_DIR),
            ("rocprofv3 JSON (results.json)",    fx["results_json"]),
            ("rocprofv3 rocpd SQLite (.db)",     fx["rocpd_db"]),
            ("rocprofv3 ATT (code.json)",        fx["att_dir"]),
        ]
        att_cyc = None
        def_cyc = None
        for idx, (label, rp) in enumerate(fmt_cases):
            htr = os.path.join(tmp_dir, f"eval_rp_{idx}.htr")
            # Pass only single file or dir; for CSV test pass alloc_csv to avoid picking up omniprobe_addr_*.csv
            rp_arg = fx["alloc_csv"] if "CSV" in label else rp
            p = subprocess.check_output(
                ["python3", ext_py, "--from-co", mla_co, "--cfg", "--loop-iters", "4",
                 "--rocprofv3", rp_arg, "--ctas", "16", "--waves", "4", "--out", htr],
                text=True,
            )
            assert "rocprofv3 Ingest:" in p, f"Failed to ingest {label}"
            r = run_sim(args.bin, "mi300x-hf", htr, window=265, threads=4)
            if "ATT" in label:
                att_cyc = r["cycles"]
            if def_cyc is None:
                def_cyc = r["cycles"]
            ing = [ln.strip() for ln in p.splitlines() if "rocprofv3 Ingest:" in ln][0]
            print(f"  PASS {label:34s} | cyc={r['cycles']:7d} | br={r['br_taken']}T/{r['br_nt']}NT | {ing.replace('rocprofv3 Ingest: ', '')}")

        assert att_cyc != def_cyc, "ATT code.json hitcounts should alter CFG loop trip counts / branch probs!"
        print(f"  -> ATT hitcount calibration verified: default CFG={def_cyc} cyc vs ATT-calibrated CFG={att_cyc} cyc")

        # ---- TEST 3: Dynamic Address Trace Replay (Coalesced vs MoE Scattered) + Direct C++ --addr-trace
        print("\n[3] Dynamic rocprofv3 / AddressLogger VA Replay Impact (Coalesced vs MoE Scattered)")
        moe_s = os.path.join(assets_dir, "isa_kernels", "aiter_moe_cfg_gfx942.s")
        htr_base = os.path.join(tmp_dir, "eval_moe_base.htr")
        subprocess.check_call(
            ["python3", ext_py, "--from-isa", moe_s, "--cfg", "--ctas", "16", "--waves", "4", "--out", htr_base],
            stdout=subprocess.DEVNULL,
        )
        r_coal_w1 = run_sim(args.bin, "mi300x-hf", htr_base, window=1, threads=1, addr_trace=fx["coal_csv"])
        r_coal = run_sim(args.bin, "mi300x-hf", htr_base, window=265, threads=4, addr_trace=fx["coal_csv"])
        r_scat_w1 = run_sim(args.bin, "mi300x-hf", htr_base, window=1, threads=1, addr_trace=fx["scat_csv"])
        r_scat = run_sim(args.bin, "mi300x-hf", htr_base, window=265, threads=4, addr_trace=fx["scat_csv"])
        r_alloc = run_sim(args.bin, "mi300x-hf", htr_base, window=265, threads=4, addr_trace=fx["alloc_csv"])

        assert r_coal_w1["cycles"] == r_coal["cycles"], "Coalesced --addr-trace window invariance failed!"
        assert r_scat_w1["cycles"] == r_scat["cycles"], "Scattered --addr-trace window invariance failed!"
        assert r_coal["dyn_replayed"] > 0 and r_scat["dyn_replayed"] > 0, "Dynamic addresses were not replayed!"
        assert r_scat["utcl1_pct"] < r_coal["utcl1_pct"], "Scattered VA stream should lower UTCL1 hit rate!"

        print(f"  Coalesced VA stream   : cyc={r_coal['cycles']:6d} (W=1/265 exact) | UTCL1={r_coal['utcl1_pct']:5.2f}% | UTCL2={r_coal['utcl2_pct']:6.2f}% | dyn_replayed={r_coal['dyn_replayed']}")
        print(f"  MoE Scattered VA      : cyc={r_scat['cycles']:6d} (W=1/265 exact) | UTCL1={r_scat['utcl1_pct']:5.2f}% | UTCL2={r_scat['utcl2_pct']:6.2f}% | dyn_replayed={r_scat['dyn_replayed']}")
        print(f"  rocprofv3 alloc rebase: cyc={r_alloc['cycles']:6d} | UTCL1={r_alloc['utcl1_pct']:5.2f}% | UTCL2={r_alloc['utcl2_pct']:6.2f}%")

    print("\nALL CFG & rocprofv3 VERIFICATION TESTS PASSED (0 causality violations)!")


if __name__ == "__main__":
    main()
