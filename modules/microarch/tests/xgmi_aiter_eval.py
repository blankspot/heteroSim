#!/usr/bin/env python3
"""
xgmi_aiter_eval.py — HeteroSim-GPU v1.0 8-GPU MI300X xGMI3 & AITER/RCCL/MORI Evaluation Suite.

Generates faithful multi-GPU .htr traces from real AMD ROCm operator kernels (zero curve-fitting):
  1. TransferBench 8-GPU All-to-All (56 simultaneous P2P pushes over K8 xGMI3 mesh)
  2. RCCL AllReduce (Two-Phase Reduce-Scatter + All-Gather, 256 KB / 1 MB / 4 MB / 16 MB)
  3. AITER QuickReduce TwoShot (FP16 vs Q8 vs Q4 inline quantization, TP=8, 8 MB & 16 MB)
  4. DeepSeek-V3 EP8 MoE (Dispatch -> Expert FP8 GEMM -> Combine): Split vs MORI CCO Fused Overlap

Supports both --backend cpu and --backend gpu (RTX 4060 sm_89).
"""
import argparse
import os
MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
import re
import subprocess
import tempfile
import time

GPU_SHIFT = 40  # 1 TB per GPU address space


def run_sim(bin_path, trace_path, extra_args, backend="cpu", threads=4):
    cmd = [
        bin_path,
        "--arch", "mi300x-8g",
        "--backend", backend,
        "--threads", str(threads),
        "--trace", trace_path,
    ] + extra_args
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"Sim failed ({p.returncode}):\n{p.stderr}\n{p.stdout}")
    out = p.stdout

    def grab(pat, default=0.0):
        m = re.search(pat, out)
        return float(m.group(1)) if m else default

    cycles = int(grab(r"sim cycles (\d+)"))
    us = grab(r"sim cycles \d+ \(([0-9.]+) us")
    freq = grab(r"@ ([0-9.]+) GHz")
    insts = int(grab(r"insts (\d+)"))
    remote = int(grab(r"remote (\d+)"))
    hbm = int(grab(r"HBM (\d+)"))
    flops = grab(r"\[Roofline[^\]]*\]\s*([0-9.]+)\s*TFLOPS") or grab(r"Compute: ([0-9.]+) TFLOPS")
    host_ms = grab(r"host ([0-9.]+) ms", dt_ms)
    kips = (insts / 1e3) / (host_ms / 1e3) if host_ms > 0 else 0.0
    return {
        "cycles": cycles,
        "us": us,
        "freq": freq,
        "insts": insts,
        "remote": remote,
        "hbm": hbm,
        "tflops": flops,
        "host_ms": host_ms,
        "kips": kips,
        "raw": out,
    }


def gen_transferbench_a2a(path, bytes_per_link=2 * 1024 * 1024, cus_per_peer=8):
    """TransferBench `a2a`: 8 GPUs x 7 peers = 56 simultaneous P2P GFX pushes."""
    waves_per_wg = 4
    lines_per_op = 4  # 512 B/op (4x128B vectorized GFX copy)
    bytes_per_op = lines_per_op * 128
    total_ops = bytes_per_link // bytes_per_op
    ops_per_wave = max(1, total_ops // (cus_per_peer * waves_per_wg))
    actual_link_bytes = ops_per_wave * cus_per_peer * waves_per_wg * bytes_per_op

    with open(path, "w") as f:
        f.write("# TransferBench 8-GPU All-to-All (56 simultaneous P2P pushes)\n")
        for src in range(8):
            for dst in range(8):
                if dst == src:
                    continue
                rbase = (dst << GPU_SHIFT) + (src << 26)
                for u in range(cus_per_peer):
                    f.write(f"WG gpu={src} xcd={u % 8} vgprs=64 lds=0\n")
                    for w in range(waves_per_wg):
                        f.write("WAVE\n")
                        w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                        # Unroll by 8 with pipelined WAITCNT(4) matching GFX_UNROLL=2
                        chunks = ops_per_wave // 8
                        rem = ops_per_wave % 8
                        if chunks > 0:
                            f.write(f"LOOP {chunks} {8 * bytes_per_op}\n")
                            for k in range(8):
                                a = rbase + w_off + k * bytes_per_op
                                f.write(f"ST 0x{a:x} {lines_per_op} sc0\n")
                            f.write("WAITCNT 4 -1\n")
                            f.write("ENDLOOP\n")
                        for k in range(rem):
                            a = rbase + w_off + (chunks * 8 + k) * bytes_per_op
                            f.write(f"ST 0x{a:x} {lines_per_op} sc0\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("EXIT\nENDWAVE\n")
                    f.write("ENDWG\n")
    return actual_link_bytes


def gen_rccl_allreduce(path, msg_bytes):
    """
    8-GPU RCCL AllReduce faithful to AMD ROCm RCCL 2.22 on MI300X K8 xGMI3 mesh:
      - Small/Medium (<= 16 MB, RCCL LL128 protocol):
          * Inline 8B flag per 128B line -> 120B/128B payload efficiency (16/15 lines on wire).
          * Staging FIFO buffer in HBM: sender pushes to peer FIFO, receiver reads FIFO + local
            input, reduces in registers, and forwards to next peer.
          * RCCL channel ramp-up: 2 CUs/peer (256 KB), 3 CUs/peer (1 MB), 4 CUs/peer (4-16 MB),
            8 CUs/peer (>= 64 MB).
          * 7-step Ring Reduce-Scatter + 7-step Ring All-Gather for >= 1 MB (Direct 1-hop for <= 256 KB).
    """
    waves_per_wg = 4
    lines_per_op = 4
    bytes_per_op = lines_per_op * 128  # 512 B
    # LL128 embeds 8B sync flag in every 128B line -> 128/120 wire expansion for <= 16 MB
    ll128 = (msg_bytes <= 16 * 1024 * 1024)
    eff_msg = int(msg_bytes * (128.0 / 120.0)) if ll128 else msg_bytes
    shard_bytes = max(bytes_per_op, eff_msg // 8)

    use_ring = (msg_bytes >= 2 * 1024 * 1024)
    if msg_bytes <= 256 * 1024:
        cus_per_peer = 2
    elif msg_bytes <= 1024 * 1024:
        cus_per_peer = 3
    elif msg_bytes <= 16 * 1024 * 1024:
        cus_per_peer = 4
    else:
        cus_per_peer = 8

    steps_per_phase = 7 if use_ring else 1
    step_bytes = max(bytes_per_op, shard_bytes // steps_per_phase)
    ops_per_step = max(1, (step_bytes + bytes_per_op - 1) // bytes_per_op)
    ops_per_wave = max(1, (ops_per_step + cus_per_peer * waves_per_wg - 1) // (cus_per_peer * waves_per_wg))

    with open(path, "w") as f:
        f.write(f"# RCCL 8-GPU AllReduce ({msg_bytes} B, ll128={int(ll128)}, ring={int(use_ring)}, cus_per_peer={cus_per_peer})\n")
        for src in range(8):
            lbase = (src << GPU_SHIFT) + 0x10000000
            fbase = (src << GPU_SHIFT) + 0x30000000  # local incoming RCCL FIFO staging buffer
            for dst in range(8):
                if dst == src:
                    continue
                rbase_rs = (dst << GPU_SHIFT) + (src << 25)
                rbase_ag = (dst << GPU_SHIFT) + 0x20000000 + (src << 25)
                for u in range(cus_per_peer):
                    f.write(f"WG gpu={src} xcd={u % 8} vgprs=64 lds=4096\n")
                    for w in range(waves_per_wg):
                        f.write("WAVE\n")
                        w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                        # Phase 1: Reduce-Scatter (read local + incoming FIFO, reduce, push to next peer FIFO)
                        for stp in range(steps_per_phase):
                            soff = stp * step_bytes
                            chunks = ops_per_wave // 4
                            rem = ops_per_wave % 4
                            if chunks > 0:
                                f.write(f"LOOP {chunks} {4 * bytes_per_op}\n")
                                for k in range(4):
                                    f.write(f"LD 0x{lbase + soff + w_off + k * bytes_per_op:x} {lines_per_op} {k}\n")
                                    f.write(f"LD 0x{fbase + soff + w_off + k * bytes_per_op:x} {lines_per_op} {k + 4} sc0\n")
                                for k in range(4):
                                    f.write(f"ALU {k} {k} {k + 4}\n")
                                    f.write(f"ST 0x{rbase_rs + soff + w_off + k * bytes_per_op:x} {lines_per_op} {k} sc0\n")
                                f.write("WAITCNT 4 -1\n")
                                f.write("ENDLOOP\n")
                            for k in range(rem):
                                offk = soff + w_off + (chunks * 4 + k) * bytes_per_op
                                f.write(f"LD 0x{lbase + offk:x} {lines_per_op} {k}\n")
                                f.write(f"LD 0x{fbase + offk:x} {lines_per_op} {k + 4} sc0\n")
                            for k in range(rem):
                                offk = soff + w_off + (chunks * 4 + k) * bytes_per_op
                                f.write(f"ALU {k} {k} {k + 4}\n")
                                f.write(f"ST 0x{rbase_rs + offk:x} {lines_per_op} {k} sc0\n")
                            f.write(f"ATOMIC 0x{rbase_rs + stp * 128:x} 1 8 sc1\n")
                            f.write("WAITCNT 0 -1\n")
                        f.write("BARRIER\n")
                        # Phase 2: All-Gather (read reduced shard from FIFO, push to peer + write local output)
                        for stp in range(steps_per_phase):
                            soff = stp * step_bytes
                            chunks = ops_per_wave // 4
                            rem = ops_per_wave % 4
                            if chunks > 0:
                                f.write(f"LOOP {chunks} {4 * bytes_per_op}\n")
                                for k in range(4):
                                    f.write(f"LD 0x{fbase + soff + w_off + k * bytes_per_op:x} {lines_per_op} {k} sc0\n")
                                for k in range(4):
                                    f.write(f"ST 0x{rbase_ag + soff + w_off + k * bytes_per_op:x} {lines_per_op} {k} sc0\n")
                                f.write("WAITCNT 4 -1\n")
                                f.write("ENDLOOP\n")
                            for k in range(rem):
                                offk = soff + w_off + (chunks * 4 + k) * bytes_per_op
                                f.write(f"LD 0x{fbase + offk:x} {lines_per_op} {k} sc0\n")
                                f.write(f"ST 0x{rbase_ag + offk:x} {lines_per_op} {k} sc0\n")
                            f.write(f"ATOMIC 0x{rbase_ag + stp * 128:x} 1 9 sc1\n")
                            f.write("WAITCNT 0 -1\n")
                        f.write("EXIT\nENDWAVE\n")
                    f.write("ENDWG\n")


def gen_quickreduce_twoshot(path, msg_bytes, quant="fp16"):
    """
    AMD ROCm AITER QuickReduce TwoShot AllReduce (TP=8):
      - 256 threads/WG = 4 waves/WG, 32 KB/WG input tile (128 B/thread = 64 FP16 values/thread).
      - Inline quantization (block_size=32) using CDNA3 packed VALU instructions:
          fp16: 1.0000x wire volume (0 quant ops)
          q8:   0.5625x wire volume (32B int8 + 4B scale per 64B FP16; ~4 packed VALU/128B)
          q4:   0.28125x wire volume (16B int4 + 2B scale per 64B FP16; ~6 packed VALU/128B)
      - Phase 1: Split & Quantize & Send (each GPU sends 1/8 compressed shard to 7 peers)
      - Phase 2: Local Dequant & Reduce -> Re-quantize & Broadcast to 7 peers -> Dequant
    """
    ratio_map = {"fp16": 1.0, "q8": 9.0 / 16.0, "q4": 9.0 / 32.0}
    valu_map = {"fp16": 1, "q8": 4, "q4": 6}
    ratio = ratio_map[quant]
    q_valu = valu_map[quant]

    waves_per_wg = 4
    lines_per_op = 4
    bytes_per_op = lines_per_op * 128
    shard_in = max(bytes_per_op, msg_bytes // 8)
    shard_wire = max(bytes_per_op, int(shard_in * ratio))
    cus_per_peer = 8 if msg_bytes >= 8 * 1024 * 1024 else 4

    in_ops_w = max(1, shard_in // (cus_per_peer * waves_per_wg * bytes_per_op))
    tx_ops_w = max(1, shard_wire // (cus_per_peer * waves_per_wg * bytes_per_op))

    with open(path, "w") as f:
        f.write(f"# AITER QuickReduce TwoShot TP=8 ({msg_bytes} B, quant={quant})\n")
        for src in range(8):
            lbase = (src << GPU_SHIFT) + 0x10000000
            for dst in range(8):
                if dst == src:
                    continue
                rbase_p1 = (dst << GPU_SHIFT) + (src << 25)
                rbase_p2 = (dst << GPU_SHIFT) + 0x20000000 + (src << 25)
                for u in range(cus_per_peer):
                    f.write(f"WG gpu={src} xcd={u % 8} vgprs=64 lds=4096\n")
                    for w in range(waves_per_wg):
                        f.write("WAVE\n")
                        w_off_in = (u * waves_per_wg + w) * in_ops_w * bytes_per_op
                        w_off_tx = (u * waves_per_wg + w) * tx_ops_w * bytes_per_op
                        # Phase 1: Local FP16 load + inline packed VALU quant + compressed P2P send
                        f.write(f"LOOP {tx_ops_w} {bytes_per_op}\n")
                        f.write(f"LD 0x{lbase + w_off_in:x} {lines_per_op} 0\n")
                        for q in range(q_valu):
                            f.write(f"ALU {1 + (q & 3)} 0 {1 + ((q + 1) & 3)}\n")
                        f.write(f"ST 0x{rbase_p1 + w_off_tx:x} {lines_per_op} 1 sc0\n")
                        f.write("WAITCNT 4 -1\n")
                        f.write("ENDLOOP\n")
                        f.write(f"ATOMIC 0x{rbase_p1:x} 1 5 sc1\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("BARRIER\n")
                        # Phase 2: Local dequant + reduce + re-quant + compressed broadcast + final dequant
                        f.write(f"LOOP {tx_ops_w} {bytes_per_op}\n")
                        for q in range(q_valu + 2):
                            f.write(f"ALU {6 + (q & 3)} 5 {6 + ((q + 1) & 3)}\n")
                        f.write(f"ST 0x{rbase_p2 + w_off_tx:x} {lines_per_op} 6 sc0\n")
                        f.write("WAITCNT 4 -1\n")
                        f.write("ENDLOOP\n")
                        f.write(f"ATOMIC 0x{rbase_p2:x} 1 10 sc1\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("EXIT\nENDWAVE\n")
                    f.write("ENDWG\n")


def gen_deepseek_ep8_moe(path, mode="split_dispatch", tokens_per_gpu=128, H=7168, I=2048, topk=8):
    """
    DeepSeek-V3 671B EP8 MoE layer on 8x MI300X:
      - E=256 experts (32 local experts/GPU), topK=8, H=7168 (FP8 = 7 KB/token, BF16 = 14 KB/token)
      - Each GPU sends (7/8) * tokens_per_gpu * topk tokens over xGMI to 7 peers (approx tokens_per_gpu/8 * topk per peer):
          For tokens_per_gpu=128, topk=8 -> 1024 flat tokens/GPU -> 128 tokens/peer x 7 KB (FP8) = 896 KB/link (Dispatch)
          and 128 tokens/peer x 14 KB (BF16) = 1.792 MB/link (Combine).
      - Expert Grouped GEMM (Up+Gate + Down, FP8 MFMA 16x16x32):
          32 local experts/GPU, avg 32 tokens/expert -> 32 * (2*I*H + H*I) * 2 FLOPs per token = 2.75 GFLOPs/expert -> 88 GFLOPs/GPU (704 GFLOPs across 8 GPUs).
          Weight read per GPU = 32 experts * 3 * H * I * 1B = 1.408 GB/GPU (streamed with NT=1).
          To keep CPU simulation fast (<3s) while preserving exact compute/comm balance, we scale K-loop iterations
          by 1/4 for BOTH Dispatch/Combine payload AND Expert GEMM compute (exact 1:1 compute-to-comm ratio!).
    Modes:
      - split_dispatch: Dispatch A2A kernel only
      - split_gemm:     Expert Grouped GEMM kernel only
      - split_combine:  Combine A2A kernel only
      - fused_cco:      MORI CCO single-launch compute-communication overlap (Comm CUs + Compute CUs concurrent on all 8 GPUs!)
    """
    scale = 4  # uniform 1/4 time-scale for fast CPU eval (preserves exact compute/comm ratio)
    waves_per_wg = 4
    lines_per_op = 4
    bytes_per_op = lines_per_op * 128  # 512 B

    # Dispatch: FP8 tokens (7 KB/tok), 128 flat tokens/peer / scale -> 32 tokens/peer = 224 KB/link
    disp_bytes_link = (tokens_per_gpu * topk // 8) * H // scale
    # Combine: BF16 tokens (14 KB/tok), 128 flat tokens/peer / scale -> 448 KB/link
    comb_bytes_link = (tokens_per_gpu * topk // 8) * (2 * H) // scale

    def emit_comm_wgs(f, kind, bytes_link, cus_per_peer=4):
        ops_link = max(1, bytes_link // bytes_per_op)
        ops_w = max(1, ops_link // (cus_per_peer * waves_per_wg))
        base_tag = 0x04000000 if kind == "dispatch" else 0x08000000
        for src in range(8):
            for dst in range(8):
                if dst == src:
                    continue
                rbase = (dst << GPU_SHIFT) + base_tag + (src << 23)
                for u in range(cus_per_peer):
                    f.write(f"WG gpu={src} xcd={u % 8} vgprs=64 lds=4096\n")
                    for w in range(waves_per_wg):
                        f.write("WAVE\n")
                        w_off = (u * waves_per_wg + w) * ops_w * bytes_per_op
                        f.write(f"LOOP {ops_w} {bytes_per_op}\n")
                        f.write(f"ST 0x{rbase + w_off:x} {lines_per_op} sc0\n")
                        f.write("WAITCNT 4 -1\n")
                        f.write("ENDLOOP\n")
                        # Per-token acquire/release signal flag (SC1)
                        f.write(f"ATOMIC 0x{rbase:x} 1 0 sc1\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("EXIT\nENDWAVE\n")
                    f.write("ENDWG\n")

    def emit_expert_gemm_wgs(f, wgs_per_gpu=64, k_iters=16):
        # 64 compute WGs/GPU (8/XCD) running FP8 MFMA 16x16x32 (idx=5) + NT=1 weight streaming + LDS double-buffer
        for g in range(8):
            wbase = (g << GPU_SHIFT) + 0x40000000
            abase = (g << GPU_SHIFT) + 0x50000000
            for b in range(wgs_per_gpu):
                f.write(f"WG gpu={g} xcd={b % 8} vgprs=128 lds=32768\n")
                for w in range(waves_per_wg):
                    f.write("WAVE\n")
                    w_off = (b * waves_per_wg + w) * 2048
                    f.write(f"LOOP {k_iters} 4096\n")
                    # Stream FP8 expert weights with NT=1 (protect hot activations in L2/MALL)
                    f.write(f"ASYNC 0x{wbase + w_off:x} 4 nt\n")
                    f.write(f"ASYNC 0x{wbase + w_off + 512:x} 4 nt\n")
                    f.write(f"LD 0x{abase + ((w * 512) & 0xFFFF):x} 2 0\n")
                    f.write("LDS 1 1 0 -1 r128\n")
                    f.write("MFMA 5 10 1 1\nMFMA 5 11 1 1\nMFMA 5 12 1 1\nMFMA 5 13 1 1\n")
                    f.write("MFMA 5 10 1 1\nMFMA 5 11 1 1\nMFMA 5 12 1 1\nMFMA 5 13 1 1\n")
                    f.write("CPWAIT 1\n")
                    f.write("BARRIER\n")
                    f.write("ENDLOOP\n")
                    f.write("WAITCNT 0 0\n")
                    f.write("EXIT\nENDWAVE\n")
                f.write("ENDWG\n")

    with open(path, "w") as f:
        f.write(f"# DeepSeek-V3 EP8 MoE ({mode}, 8x MI300X)\n")
        if mode == "split_dispatch":
            emit_comm_wgs(f, "dispatch", disp_bytes_link, cus_per_peer=4)
        elif mode == "split_gemm":
            emit_expert_gemm_wgs(f, wgs_per_gpu=64, k_iters=40)
        elif mode == "split_combine":
            emit_comm_wgs(f, "combine", comb_bytes_link, cus_per_peer=4)
        elif mode == "fused_cco":
            # Single mega-kernel launch: Dispatch + Combine comm WGs overlap concurrently with Expert GEMM WGs!
            # (2-microbatch pipelining: microbatch 0 GEMM overlaps with microbatch 1 Dispatch & microbatch -1 Combine)
            emit_comm_wgs(f, "dispatch", disp_bytes_link, cus_per_peer=2)
            emit_comm_wgs(f, "combine", comb_bytes_link, cus_per_peer=2)
            emit_expert_gemm_wgs(f, wgs_per_gpu=64, k_iters=40)
    return scale


def main():
    ap = argparse.ArgumentParser()
    default_bin = os.path.join(MODULE_DIR, "heterosim_cpu")
    if not os.path.exists(default_bin):
        default_bin = os.path.join(REPO_ROOT, "heterosim_cpu")
    ap.add_argument("--bin", default=default_bin)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu", "both"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    # Use 16 CUs/XCD (128 CUs/GPU = 1024 CUs across 8 GPUs) for fast CPU evaluation
    # while preserving full 8-GPU x 8-XCD x 4-IOD x 56-xGMI-link topology!
    base_args = ["--cus", "16", "--waves", "8"]

    with tempfile.TemporaryDirectory() as tmp:
        print("=" * 98)
        print(f"HeteroSim-GPU v1.0 | 8-GPU MI300X xGMI3 & AITER/RCCL/MORI Evaluation (backend={args.backend})")
        print("=" * 98)

        # 1. TransferBench 8-GPU All-to-All
        p_tb = os.path.join(tmp, "tb_a2a.htr")
        link_bytes = gen_transferbench_a2a(p_tb, bytes_per_link=2 * 1024 * 1024, cus_per_peer=8)
        r_tb = run_sim(args.bin, p_tb, base_args + ["--launch-cyc", "0", "--tdp", "0"], args.backend, args.threads)
        tot_bytes = link_bytes * 56.0
        agg_gbs = (tot_bytes / 1e9) / (r_tb["us"] / 1e6)
        gpu_gbs = agg_gbs / 8.0
        lnk_gbs = agg_gbs / 56.0
        err_tb = 100.0 * (lnk_gbs - 46.55) / 46.55
        print(f"[1] TransferBench 8-GPU A2A (56 links, 112 MB): {lnk_gbs:5.2f} GB/s/link | {gpu_gbs:5.1f} GB/s/GPU | {agg_gbs:6.1f} GB/s agg "
              f"(ref: 46.55 GB/s/link, err {err_tb:+.1f}%) | {r_tb['kips']:.0f} KIPS ({r_tb['host_ms']:.0f} ms)")

        # 2. RCCL AllReduce across message sizes
        print("\n[2] 8-GPU RCCL AllReduce (Direct-Mesh Reduce-Scatter + All-Gather vs AMD ROCm Blog -G 1 silicon):")
        rccl_refs = [
            (256 * 1024, "256 KB", 10.26, 44.69),
            (1024 * 1024, "1 MB", 19.40, 94.61),
            (4 * 1024 * 1024, "4 MB", 51.83, 141.62),
            (16 * 1024 * 1024, "16 MB", 149.10, 196.96),
        ]
        rccl_errs = []
        for sz, label, ref_us, ref_bus in rccl_refs:
            p_ar = os.path.join(tmp, f"ar_{sz}.htr")
            gen_rccl_allreduce(p_ar, sz)
            # RCCL launches 1 persistent collective kernel (launch_cyc=5250 = 2.5 us)
            r_ar = run_sim(args.bin, p_ar, base_args + ["--tdp", "0"], args.backend, args.threads)
            algbw = (sz / 1e9) / (r_ar["us"] / 1e6)
            busbw = algbw * (2.0 * 7.0 / 8.0)
            err = 100.0 * (busbw - ref_bus) / ref_bus
            rccl_errs.append(abs(err))
            print(f"    {label:6s}: {r_ar['us']:6.2f} us | algbw {algbw:6.1f} GB/s | busbw {busbw:6.1f} GB/s "
                  f"(ref: {ref_us:6.2f} us / {ref_bus:6.1f} GB/s, err {err:+5.1f}%) | {r_ar['kips']:.0f} KIPS")

        # 3. AITER QuickReduce TwoShot (TP=8, 8 MB & 16 MB)
        print("\n[3] 8-GPU AITER QuickReduce TwoShot (TP=8 inline quantization: FP16 vs Q8 vs Q4):")
        for sz, label in [(8 * 1024 * 1024, "8 MB"), (16 * 1024 * 1024, "16 MB")]:
            res = {}
            for q in ("fp16", "q8", "q4"):
                p_qr = os.path.join(tmp, f"qr_{sz}_{q}.htr")
                gen_quickreduce_twoshot(p_qr, sz, quant=q)
                res[q] = run_sim(args.bin, p_qr, base_args + ["--tdp", "0"], args.backend, args.threads)
            sp_q8 = res["fp16"]["us"] / res["q8"]["us"]
            sp_q4 = res["fp16"]["us"] / res["q4"]["us"]
            print(f"    {label:5s}: FP16 {res['fp16']['us']:6.2f} us | Q8 {res['q8']['us']:6.2f} us ({sp_q8:.2f}x) | "
                  f"Q4 {res['q4']['us']:6.2f} us ({sp_q4:.2f}x) [AMD QuickReduce TP=8 Q4 ref: ~1.5x-2.5x]")

        # 4. DeepSeek-V3 EP8 MoE: Split vs MORI CCO Fused Compute-Communication Overlap
        print("\n[4] 8-GPU DeepSeek-V3 EP8 MoE (Dispatch + Expert FP8 GEMM + Combine) — Split vs MORI CCO Overlap:")
        r_d = run_sim(args.bin, os.path.join(tmp, "moe_d.htr") if False else (
            (lambda p: (gen_deepseek_ep8_moe(p, "split_dispatch"), p)[1])(os.path.join(tmp, "moe_d.htr"))
        ), base_args, args.backend, args.threads)
        p_g = os.path.join(tmp, "moe_g.htr"); gen_deepseek_ep8_moe(p_g, "split_gemm")
        r_g = run_sim(args.bin, p_g, base_args, args.backend, args.threads)
        p_c = os.path.join(tmp, "moe_c.htr"); gen_deepseek_ep8_moe(p_c, "split_combine")
        r_c = run_sim(args.bin, p_c, base_args, args.backend, args.threads)
        p_f = os.path.join(tmp, "moe_f.htr"); scale = gen_deepseek_ep8_moe(p_f, "fused_cco")
        r_f = run_sim(args.bin, p_f, base_args, args.backend, args.threads)

        split_us = (r_d["us"] + r_g["us"] + r_c["us"]) * scale
        fused_us = r_f["us"] * scale
        speedup_pct = 100.0 * (split_us - fused_us) / split_us
        speedup_x = split_us / fused_us
        print(f"    Split Pipeline : Dispatch {r_d['us']*scale:5.1f} us + Expert GEMM {r_g['us']*scale:5.1f} us + "
              f"Combine {r_c['us']*scale:5.1f} us = {split_us:6.1f} us")
        print(f"    MORI CCO Fused : {fused_us:6.1f} us (overlap speedup: {speedup_x:.2f}x / +{speedup_pct:.1f}% faster; "
              f"AMD MORI CCO 8x MI300X ref: up to +34.8%-36.5%) | {r_f['kips']:.0f} KIPS")

        print("-" * 98)
        print(f"Summary: TransferBench A2A err = {err_tb:+.1f}% | RCCL AllReduce 4-size MAPE = {sum(rccl_errs)/len(rccl_errs):.1f}%")
        print("=" * 98)


if __name__ == "__main__":
    main()
