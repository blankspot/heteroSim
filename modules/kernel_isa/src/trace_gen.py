#!/usr/bin/env python3
"""
modules/kernel_isa/src/trace_gen.py — HeteroSim-GPU Trace Generator & AMD CDNA3 Disassembly Converter.

Modes:
  1. Generate parametric AITER operator traces (.htr):
       python3 modules/kernel_isa/src/trace_gen.py --op fmha --gpus 1 --ctas 24 --kv 16 --mfma 3 -o fmha.htr
       python3 modules/kernel_isa/src/trace_gen.py --op gemm --gpus 1 --ctas 24 --kv 16 --mfma 5 -o gemm_fp8.htr
       python3 modules/kernel_isa/src/trace_gen.py --op moe  --gpus 1 --ctas 32 --kv 8  --mfma 5 -o moe_fp8.htr
  2. Convert real AMD CDNA3 (gfx942) disassembly (`llvm-objdump -d` / `.s` from ROCm/aiter)
     into an executable .htr trace preserving sc0/sc1/nt, buffer_load..lds, ds_read_b128, and atomics:
       python3 modules/kernel_isa/src/trace_gen.py --asm kernel.s --gpus 1 --ctas 16 --waves 4 --repeat 8 -o kernel.htr
"""
import argparse
import re
import sys

MFMA_MAP = [
    ("32x32x8_f16", 0), ("16x16x16_f16", 1),
    ("32x32x8_bf16", 2), ("16x16x16_bf16", 3),
    ("32x32x16_fp8", 4), ("16x16x32_fp8", 5),
    ("32x32x2_f32", 6), ("16x16x4_f32", 7),
    ("16x16x4_f64", 8), ("16x16x64_fp4", 9), ("32x32x32_fp4", 10),
]

def map_mfma_idx(mnemonic: str) -> int:
    m = mnemonic.lower()
    for pat, idx in MFMA_MAP:
        if pat in m:
            return idx
    if "fp8" in m or "f8" in m:
        return 5
    if "bf16" in m:
        return 3
    return 1

def extract_mem_mods(rest: str) -> str:
    mods = []
    if re.search(r"\bsc0\b", rest):
        mods.append("sc0")
    if re.search(r"\bsc1\b", rest):
        mods.append("sc1")
    if re.search(r"\bnt\b", rest):
        mods.append("nt")
    return " ".join(mods)

def parse_asm_to_ops(asm_path: str):
    """Parse AMD CDNA3/GCN assembly lines into abstract HeteroSim v0.8 ops."""
    ops = []
    re_inst = re.compile(r"^\s*(?:[0-9a-fA-F]+:\s+)?([sv]_[a-z0-9_]+|ds_[a-z0-9_]+|buffer_[a-z0-9_]+|global_[a-z0-9_]+|flat_[a-z0-9_]+)\b(.*)$")
    re_vm = re.compile(r"vmcnt\((\d+)\)")
    re_lgkm = re.compile(r"lgkmcnt\((\d+)\)")
    with open(asm_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.split("//")[0].split(";")[0].strip()
            m = re_inst.match(line)
            if not m:
                continue
            mnem, rest = m.group(1).lower(), m.group(2).lower()
            if mnem == "s_barrier":
                ops.append(("BARRIER",))
            elif mnem == "s_waitcnt":
                vm = int(re_vm.search(rest).group(1)) if re_vm.search(rest) else -1
                lg = int(re_lgkm.search(rest).group(1)) if re_lgkm.search(rest) else -1
                ops.append(("WAITCNT", vm, lg))
            elif mnem.startswith("v_mfma_"):
                ops.append(("MFMA", map_mfma_idx(mnem)))
            elif mnem.startswith(("v_exp_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_log_")):
                ops.append(("SFU",))
            elif mnem.startswith("v_"):
                ops.append(("ALU",))
            elif mnem.startswith(("s_load_", "s_buffer_load_")):
                ops.append(("SMEM",))
            elif mnem.startswith("s_endpgm"):
                ops.append(("EXIT",))
            elif mnem.startswith("s_"):
                ops.append(("SALU",))
            elif mnem.startswith("ds_"):
                w = "r128" if ("read" in mnem and "b128" in mnem) else ("w128" if ("write" in mnem and "b128" in mnem) else ("b64" if "b64" in mnem else "b32"))
                st = 4 if "128" in w else (2 if w == "b64" else 1)
                ops.append(("LDS", st, w))
            elif mnem.startswith(("buffer_atomic_", "global_atomic_", "flat_atomic_")):
                nlines = 2 if ("x2" in mnem or "64" in mnem) else 1
                ops.append(("ATOMIC", nlines, extract_mem_mods(rest)))
            elif mnem.startswith(("buffer_load_", "global_load_", "flat_load_")):
                is_lds = bool(re.search(r"\blds\b", rest))
                nlines = 4 if "x4" in mnem else (2 if "x2" in mnem else 1)
                ops.append(("ASYNC" if is_lds else "LD", nlines, extract_mem_mods(rest)))
            elif mnem.startswith(("buffer_store_", "global_store_", "flat_store_")):
                nlines = 4 if "x4" in mnem else (2 if "x2" in mnem else 1)
                ops.append(("ST", nlines, extract_mem_mods(rest)))
    return ops

def emit_from_asm(args):
    ops = parse_asm_to_ops(args.asm)
    if not ops:
        sys.exit(f"No recognized CDNA3 instructions found in {args.asm}")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"# Converted from AMD CDNA3 ASM: {args.asm} ({len(ops)} insts/iter x {args.repeat})\n")
        for g in range(args.gpus):
            gb = g << 40
            for cta in range(args.ctas):
                f.write(f"WG gpu={g}\n")
                for w in range(args.waves):
                    f.write("  WAVE\n")
                    f.write(f"    LOOP {args.repeat} 0x{4 * 128:x}\n")
                    addr_off = (cta * args.waves + w) * 4 * 128
                    reg = 0
                    for op in ops:
                        tag = op[0]
                        if tag == "BARRIER":
                            f.write("      BARRIER\n")
                        elif tag == "WAITCNT":
                            f.write(f"      WAITCNT {op[1]} {op[2]}\n")
                        elif tag == "MFMA":
                            f.write(f"      MFMA {op[1]} {(reg % 16)} -1 -1\n")
                            reg += 1
                        elif tag in ("ALU", "SALU", "SFU", "SMEM"):
                            f.write(f"      {tag} {(reg % 16)} -1 -1\n")
                            reg += 1
                        elif tag == "LDS":
                            f.write(f"      LDS {op[1]} {(reg % 16)} -1 -1 {op[2]}\n")
                            reg += 1
                        elif tag == "ASYNC":
                            mod = f" {op[2]}" if op[2] else ""
                            f.write(f"      ASYNC 0x{gb + 0x10000000 + addr_off:x} {op[1]}{mod}\n")
                            addr_off += op[1] * 128
                        elif tag == "LD":
                            mod = f" {op[2]}" if op[2] else ""
                            f.write(f"      LD 0x{gb + 0x20000000 + addr_off:x} {op[1]} {(reg % 16)} -1 -1{mod}\n")
                            addr_off += op[1] * 128
                            reg += 1
                        elif tag == "ST":
                            mod = f" {op[2]}" if op[2] else ""
                            f.write(f"      ST 0x{gb + 0x40000000 + addr_off:x} {op[1]} -1 -1{mod}\n")
                            addr_off += op[1] * 128
                        elif tag == "ATOMIC":
                            mod = f" {op[2]}" if op[2] else ""
                            f.write(f"      ATOMIC 0x{gb + 0x50000000 + addr_off:x} {op[1]} -1 -1 -1{mod}\n")
                            addr_off += op[1] * 128
                    f.write("    ENDLOOP\n")
                    f.write("    EXIT\n")
                    f.write("  ENDWAVE\n")
                f.write("ENDWG\n")
    print(f"Wrote {args.out}: {args.gpus * args.ctas} WGs x {args.waves} waves from {args.asm}")

def emit_parametric(args):
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(f"# HeteroSim-GPU v0.8 AITER {args.op.upper()} trace\n")
        for g in range(args.gpus):
            gb = g << 40
            next_gb = ((g + 1) % max(args.gpus, 8)) << 40
            for cta in range(args.ctas):
                xcd = (cta // 4) % 8
                f.write(f"WG gpu={g} xcd={xcd}\n")
                head = cta // 4
                for w in range(args.waves):
                    f.write("  WAVE\n")
                    if args.op == "moe":
                        tok_addr = gb + 0x01000000 + ((cta + w) % 16) * 56 * 128
                        w_addr = gb + 0x20000000 + (cta // 4) * (16 << 20) + w * 512
                        out_addr = gb + 0x04000000 + ((cta + w) % 16) * 56 * 128
                        f.write("    SMEM 30 -1 -1\n")
                        f.write("    SALU 31 30 -1\n")
                        f.write(f"    LD 0x{tok_addr:x} 4 0 31 -1 stride=56\n")
                        f.write(f"    LOOP {args.kv} 0x{args.waves * 512:x}\n")
                        f.write(f"      ASYNC 0x{w_addr:x} 4 nt\n")
                        f.write("      WAITCNT 0 -1\n")
                        f.write("      BARRIER\n")
                        f.write("      LDS 4 2 -1 -1 r128\n")
                        f.write("      WAITCNT -1 0\n")
                        for k in range(4):
                            f.write(f"      MFMA {args.mfma} {6 + k} 0 2\n")
                        f.write("    ENDLOOP\n")
                        f.write("    SFU 10 6 -1\n")
                        f.write("    ALU 11 10 7\n")
                        f.write(f"    ATOMIC 0x{out_addr:x} 2 -1 11 -1 sc1\n")
                        f.write("    WAITCNT 0 -1\n")
                        f.write("    EXIT\n")
                    else:
                        q_addr = gb + 0x30000000 + (cta * args.waves + w) * 512
                        k_addr = gb + 0x10000000 + (head << 24) + w * 512
                        v_addr = gb + 0x20000000 + (head << 24) + w * 512
                        o_addr = gb + 0x40000000 + (cta * args.waves + w) * 512
                        f.write("    SMEM 30 -1 -1\n")
                        f.write("    SALU 31 30 -1\n")
                        f.write(f"    LD 0x{q_addr:x} 4 0 31 -1\n")
                        f.write(f"    LOOP {args.kv} 0x{args.waves * 512:x}\n")
                        f.write(f"      ASYNC 0x{k_addr:x} 4\n")
                        f.write(f"      ASYNC 0x{v_addr:x} 4\n")
                        f.write("      WAITCNT 0 -1\n")
                        f.write("      BARRIER\n")
                        f.write("      LDS 4 1 -1 -1 r128\n")
                        f.write("      LDS 4 2 -1 -1 r128\n")
                        f.write("      WAITCNT -1 0\n")
                        for k in range(4):
                            f.write(f"      MFMA {args.mfma} {4 + k} 0 1\n")
                        if args.op == "fmha":
                            f.write("      ALU 8 4 5\n")
                            for k in range(4):
                                f.write(f"      SFU {11 + k} 8 {4 + k}\n")
                            f.write("      SFU 17 11 12\n")
                        for k in range(4):
                            f.write(f"      MFMA {args.mfma} {20 + k} 17 2\n")
                        f.write("    ENDLOOP\n")
                        f.write(f"    ST 0x{o_addr:x} 4 23 -1\n")
                        if args.op == "gemm":
                            f.write(f"    ST 0x{next_gb + 0x48000000 + (cta * args.waves + w) * 512:x} 4 23 -1\n")
                        f.write("    WAITCNT 0 -1\n")
                        f.write("    EXIT\n")
                    f.write("  ENDWAVE\n")
                f.write("ENDWG\n")
    print(f"Wrote {args.out}: {args.gpus * args.ctas} WGs x {args.waves} waves (op={args.op}, kv={args.kv})")

def main():
    p = argparse.ArgumentParser(description="HeteroSim-GPU v0.8 AITER Trace Generator & ASM Converter")
    p.add_argument("--op", choices=["fmha", "gemm", "moe"], default="fmha")
    p.add_argument("--asm", type=str, default="", help="Path to AMD CDNA3 .s / llvm-objdump disassembly")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--ctas", type=int, default=16)
    p.add_argument("--waves", type=int, default=4)
    p.add_argument("--kv", type=int, default=16)
    p.add_argument("--repeat", type=int, default=4, help="Loop repeat count for --asm mode")
    p.add_argument("--mfma", type=int, default=5, help="MFMA index (3=16x16x16_bf16, 5=16x16x32_fp8)")
    p.add_argument("-o", "--out", type=str, required=True)
    args = p.parse_args()
    if args.asm:
        emit_from_asm(args)
    else:
        emit_parametric(args)

if __name__ == "__main__":
    main()
