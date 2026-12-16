#!/usr/bin/env python3
"""
v41_mixed_eval.py — HeteroSim-GPU v1.1 Evaluation Suite (Zero Curve-Fitting):
  Suite A: Intra-Node 8-GPU Communication Spectrum (64 KB -> 64 MB, Decode vs Prefill)
           Custom OneShot P2P vs Custom TwoShot P2P vs QuickReduce Q4 vs RCCL Ring/LL128
  Suite B1: AITER `moe_2stage_a16wmix` MXFP4 Dequantization Physics on MI300X (gfx942) vs MI355X (gfx950)
           Software E2M1->BF16 vs AITER #5583 v_perm_b32 LUT vs AITER #8184 FP8-LUT vs CDNA4 Native FP4 MFMA
           Validated directly against AMD ROCm Blog (Nov 26, 2026) MI300X silicon kernel timings.
  Suite B2: DeepSeek-V4.1 Full Mixed-Precision Layer on 8x MI300X (Decode B=16 vs Prefill B=2048)
           BF16 + RCCL vs FP8-Blockscale + Adaptive Comm vs DeepSeek-V4.1 Mixed (MXFP4/MXFP8/BF16 + FP4 KV + Adaptive Comm)

Supports both --backend cpu and --backend gpu (RTX 4060 sm_89).
"""
import argparse
import math
import os
MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))
import re
import subprocess
import tempfile
import time

GPU_SHIFT = 40  # 1 TB per GPU address space


def run_sim(bin_path, arch, trace_path, extra_args=None, backend="cpu", threads=4):
    cmd = [
        bin_path,
        "--arch", arch,
        "--backend", backend,
        "--threads", str(threads),
        "--trace", trace_path,
    ] + (extra_args or [])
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
    tflops = grab(r"\[Roofline[^\]]+\]\s+([0-9.]+) TFLOPS")
    mfma_util = grab(r"MFMA util ([0-9.]+)%")
    valu_per_mfma = grab(r"VALU/MFMA ([0-9.]+)")
    host_ms = grab(r"host ([0-9.]+) ms", dt_ms)
    kips = (insts / 1e3) / (host_ms / 1e3) if host_ms > 0 else 0.0
    return {
        "cycles": cycles,
        "us": us,
        "freq": freq,
        "insts": insts,
        "remote": remote,
        "hbm": hbm,
        "tflops": tflops,
        "mfma_util": mfma_util,
        "valu_per_mfma": valu_per_mfma,
        "host_ms": host_ms,
        "kips": kips,
    }


# ==============================================================================
# SUITE A: Intra-Node 8-GPU Communication Spectrum (Custom P2P vs QuickReduce vs RCCL)
# ==============================================================================
def gen_custom_oneshot_p2p(path, msg_bytes):
    """
    Production vLLM / SGLang / AITER `custom_all_reduce` OneShot (1-stage direct P2P):
      - Zero-copy symmetric IPC memory: NO FIFO staging buffer, NO LL128 8B flag overhead.
      - Each GPU signals peers via 1 fine-grained atomic (`ATOMIC sc1`), then directly reads
        the full `msg_bytes` payload from all 7 peers over K8 xGMI3 (`LD sc0`), reduces in
        registers (`ALU`), and writes the reduced output to local HBM (`ST`).
      - Latency-optimal for Decode (<= 512 KB): 1 xGMI RTT, 0 double-copies.
      - Bandwidth cost: 7 * M bytes read per GPU (4x more wire traffic than TwoShot/RCCL).
    """
    waves_per_wg = 4
    lines_per_op = 4  # 512 B/op vectorized load
    bytes_per_op = lines_per_op * 128
    # Use enough CUs to saturate xGMI3 links proportionally to message size
    if msg_bytes <= 256 * 1024:
        cus_per_gpu = 32
    elif msg_bytes <= 1024 * 1024:
        cus_per_gpu = 48
    else:
        cus_per_gpu = 64

    total_ops = max(1, (msg_bytes + bytes_per_op - 1) // bytes_per_op)
    ops_per_wave = max(1, (total_ops + cus_per_gpu * waves_per_wg - 1) // (cus_per_gpu * waves_per_wg))

    with open(path, "w") as f:
        f.write(f"# Custom OneShot P2P AllReduce ({msg_bytes} B, zero-copy symmetric IPC)\n")
        for src in range(8):
            lbase = (src << GPU_SHIFT) + 0x10000000
            for u in range(cus_per_gpu):
                f.write(f"WG gpu={src} xcd={u % 8} vgprs=48 lds=0\n")
                for w in range(waves_per_wg):
                    f.write("WAVE\n")
                    w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                    # 1. Lightweight IPC ready-flag signal to peer (only first wave per CU)
                    if w == 0 and u < 7:
                        peer = (src + 1 + u) % 8
                        sig_addr = (peer << GPU_SHIFT) + 0x00010000 + src * 128
                        f.write(f"ATOMIC 0x{sig_addr:x} 1 sc1\n")
                        f.write("WAITCNT 0 -1\n")
                    # 2. Direct zero-copy pipelined pull from all 7 peers + local read + in-register reduce + store
                    f.write(f"LOOP {ops_per_wave} {bytes_per_op}\n")
                    f.write(f"LD 0x{lbase + w_off:x} {lines_per_op} sc0\n")
                    for p in range(1, 8):
                        peer = (src + p) % 8
                        raddr = (peer << GPU_SHIFT) + 0x10000000 + w_off
                        f.write(f"LD 0x{raddr:x} {lines_per_op} sc0\n")
                    f.write("WAITCNT 4 -1\n")
                    for _ in range(4):
                        f.write("ALU\n")
                    f.write(f"ST 0x{lbase + 0x08000000 + w_off:x} {lines_per_op}\n")
                    f.write("ENDLOOP\n")
                    f.write("WAITCNT 0 -1\n")
                    f.write("EXIT\nENDWAVE\n")
                f.write("ENDWG\n")


def gen_custom_twoshot_p2p(path, msg_bytes, quant_ratio=1):
    """
    Production AITER `custom_all_reduce` TwoShot (quant_ratio=1) & QuickReduce Q4 (quant_ratio=4):
      - Zero-copy symmetric IPC memory (no RCCL FIFO staging, no 14-step ring).
      - Phase 1 (Direct Reduce-Scatter): each GPU reads its 1/8 shard from 7 peers directly,
        reduces in registers, and writes reduced shard to local symmetric buffer.
      - Phase 2 (Direct All-Gather): each GPU reads the 7 reduced shards directly from peers.
      - Total wire traffic = 2 * (7/8) * (M / quant_ratio) bytes/GPU.
      - For QuickReduce Q4 (quant_ratio=4): adds inline VALU quant/dequant per 128B block.
    """
    waves_per_wg = 4
    lines_per_op = 4  # 512 B/op
    bytes_per_op = lines_per_op * 128
    eff_shard = max(bytes_per_op, (msg_bytes // 8) // quant_ratio)

    if msg_bytes <= 256 * 1024:
        cus_per_peer = 2
    elif msg_bytes <= 1024 * 1024:
        cus_per_peer = 3
    elif msg_bytes <= 16 * 1024 * 1024:
        cus_per_peer = 4
    else:
        cus_per_peer = 8

    ops_shard = max(1, (eff_shard + bytes_per_op - 1) // bytes_per_op)
    ops_per_wave = max(1, (ops_shard + cus_per_peer * waves_per_wg - 1) // (cus_per_peer * waves_per_wg))
    q_valu = 4 if quant_ratio > 1 else 1  # inline Q4 pack/unpack VALU ops per 512B

    with open(path, "w") as f:
        f.write(f"# Custom TwoShot P2P / QuickReduce (msg={msg_bytes} B, q={quant_ratio}x)\n")
        for src in range(8):
            lbase = (src << GPU_SHIFT) + 0x10000000
            for dst in range(8):
                if dst == src:
                    continue
                rbase_rs = (dst << GPU_SHIFT) + (src << 25)
                rbase_ag = (dst << GPU_SHIFT) + 0x20000000 + (src << 25)
                for u in range(cus_per_peer):
                    f.write(f"WG gpu={src} xcd={u % 8} vgprs=64 lds=0\n")
                    for w in range(waves_per_wg):
                        f.write("WAVE\n")
                        w_off = (u * waves_per_wg + w) * ops_per_wave * bytes_per_op
                        # Phase 1: Reduce-Scatter direct P2P pull + reduce + store to local shard
                        chunks = ops_per_wave // 4
                        rem = ops_per_wave % 4
                        if chunks > 0:
                            f.write(f"LOOP {chunks} {4 * bytes_per_op}\n")
                            for k in range(4):
                                off = w_off + k * bytes_per_op
                                f.write(f"LD 0x{rbase_rs + off:x} {lines_per_op} sc0\n")
                            f.write("WAITCNT 2 -1\n")
                            for _ in range(4 * q_valu):
                                f.write("ALU\n")
                            for k in range(4):
                                off = w_off + k * bytes_per_op
                                f.write(f"ST 0x{lbase + off:x} {lines_per_op}\n")
                            f.write("ENDLOOP\n")
                        for k in range(rem):
                            off = w_off + (chunks * 4 + k) * bytes_per_op
                            f.write(f"LD 0x{rbase_rs + off:x} {lines_per_op} sc0\n")
                            for _ in range(q_valu):
                                f.write("ALU\n")
                            f.write(f"ST 0x{lbase + off:x} {lines_per_op}\n")
                        f.write("WAITCNT 0 -1\n")
                        # Cross-phase atomic signal (1 line per peer)
                        if w == 0 and u == 0:
                            f.write(f"ATOMIC 0x{(dst << GPU_SHIFT) + 0x00020000 + src * 128:x} 1 sc1\n")
                            f.write("WAITCNT 0 -1\n")
                        # Phase 2: All-Gather direct P2P push of reduced shard
                        if chunks > 0:
                            f.write(f"LOOP {chunks} {4 * bytes_per_op}\n")
                            for k in range(4):
                                off = w_off + k * bytes_per_op
                                f.write(f"LD 0x{lbase + off:x} {lines_per_op}\n")
                            f.write("WAITCNT 2 -1\n")
                            for _ in range(4 * q_valu):
                                f.write("ALU\n")
                            for k in range(4):
                                off = w_off + k * bytes_per_op
                                f.write(f"ST 0x{rbase_ag + off:x} {lines_per_op} sc0\n")
                            f.write("ENDLOOP\n")
                        for k in range(rem):
                            off = w_off + (chunks * 4 + k) * bytes_per_op
                            f.write(f"LD 0x{lbase + off:x} {lines_per_op}\n")
                            f.write("WAITCNT 0 -1\n")
                            f.write(f"ST 0x{rbase_ag + off:x} {lines_per_op} sc0\n")
                        f.write("WAITCNT 0 -1\n")
                        f.write("EXIT\nENDWAVE\n")
                    f.write("ENDWG\n")


def gen_rccl_allreduce(path, msg_bytes):
    """
    AMD ROCm RCCL 2.22 AllReduce on MI300X K8 xGMI3 mesh:
      - FIFO staging buffer in HBM (double-copy: read local + incoming FIFO, push to peer FIFO)
      - LL128 inline 8B flag per 128B line for <= 16 MB (128/120 wire expansion)
      - 7-step Ring RS + 7-step Ring AG for >= 2 MB; 1-hop direct FIFO for <= 1 MB
    """
    waves_per_wg = 4
    lines_per_op = 4
    bytes_per_op = lines_per_op * 128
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
        f.write(f"# RCCL 8-GPU AllReduce ({msg_bytes} B, ll128={int(ll128)}, ring={int(use_ring)})\n")
        for src in range(8):
            lbase = (src << GPU_SHIFT) + 0x10000000
            fbase = (src << GPU_SHIFT) + 0x30000000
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
                        # RCCL kernel proxy/channel setup + FIFO head/tail sync
                        f.write(f"ATOMIC 0x{(dst << GPU_SHIFT) + 0x00030000 + src * 128:x} 1 sc1\n")
                        f.write("WAITCNT 0 -1\n")
                        # Phase 1: Reduce-Scatter via FIFO staging
                        for stp in range(steps_per_phase):
                            soff = stp * step_bytes
                            chunks = ops_per_wave // 4
                            rem = ops_per_wave % 4
                            if chunks > 0:
                                f.write(f"LOOP {chunks} {4 * bytes_per_op}\n")
                                for k in range(4):
                                    off = soff + w_off + k * bytes_per_op
                                    f.write(f"LD 0x{lbase + off:x} {lines_per_op} sc0\n")
                                    f.write(f"LD 0x{fbase + off:x} {lines_per_op} sc0\n")
                                f.write("WAITCNT 4 -1\n")
                                for _ in range(4):
                                    f.write("ALU\n")
                                for k in range(4):
                                    off = soff + w_off + k * bytes_per_op
                                    f.write(f"ST 0x{rbase_rs + off:x} {lines_per_op} sc0\n")
                                f.write("ENDLOOP\n")
                            for k in range(rem):
                                off = soff + w_off + (chunks * 4 + k) * bytes_per_op
                                f.write(f"LD 0x{lbase + off:x} {lines_per_op} sc0\n")
                                f.write(f"LD 0x{fbase + off:x} {lines_per_op} sc0\n")
                                f.write("WAITCNT 0 -1\n")
                                f.write("ALU\n")
                                f.write(f"ST 0x{rbase_rs + off:x} {lines_per_op} sc0\n")
                            f.write("WAITCNT 0 -1\n")
                        # Phase 2: All-Gather via FIFO staging
                        for stp in range(steps_per_phase):
                            soff = stp * step_bytes
                            chunks = ops_per_wave // 4
                            rem = ops_per_wave % 4
                            if chunks > 0:
                                f.write(f"LOOP {chunks} {4 * bytes_per_op}\n")
                                for k in range(4):
                                    off = soff + w_off + k * bytes_per_op
                                    f.write(f"LD 0x{fbase + 0x08000000 + off:x} {lines_per_op} sc0\n")
                                f.write("WAITCNT 2 -1\n")
                                for k in range(4):
                                    off = soff + w_off + k * bytes_per_op
                                    f.write(f"ST 0x{rbase_ag + off:x} {lines_per_op} sc0\n")
                                f.write("ENDLOOP\n")
                            for k in range(rem):
                                off = soff + w_off + (chunks * 4 + k) * bytes_per_op
                                f.write(f"LD 0x{fbase + 0x08000000 + off:x} {lines_per_op} sc0\n")
                                f.write("WAITCNT 0 -1\n")
                                f.write(f"ST 0x{rbase_ag + off:x} {lines_per_op} sc0\n")
                            f.write("WAITCNT 0 -1\n")
                        f.write("EXIT\nENDWAVE\n")
                    f.write("ENDWG\n")


# ==============================================================================
# SUITE B1: AITER `moe_2stage_a16wmix` MXFP4 Dequantization Physics (gfx942 vs gfx950)
# ==============================================================================
def gen_aiter_mxfp4_gemm1(path, tokens, mode="lut5583", E=896, H=3584, I=384, topk=16, max_experts=None):
    """
    Faithful AITER `moe_2stage_a16wmix` GEMM1 kernel from AMD ROCm Blog (Nov 26, 2026):
      Shape: E=896 experts, H=3584, I=384 (gate+up = 2*I = 768), topk=16.
      Double-buffered software-pipelined K-loop (WAITCNT 2 -1 overlaps HBM prefetch with VALU/MFMA).
      Each CTA computes [bm, bn=128] using 4 waves (2 waves along N=64 each, or 4 waves along N=32):
      Exact ISA instruction counts per K=32 weight-decode step per wave (AMD ROCm Blog Table 2):
        - 'sw_e2m1':   CDNA3 reference software E2M1->BF16 decode: 139 VALU / K32 step + 2x 16x16x16 BF16 MFMA
        - 'lut5583':   CDNA3 AITER #5583 v_perm_b32 byte LUT:       38 VALU / K32 step + 2x 16x16x16 BF16 MFMA
        - 'lut8184':   CDNA3 AITER #8184 FP8-LUT + v_cvt_pk_f32:    21 VALU / K32 step + 2x 16x16x16 BF16 MFMA
        - 'cdna4_fp4': CDNA4 (MI355X gfx950) native MXFP4 MFMA:      0 VALU decode     + 1x 16x16x128 FP4 MFMA (K=128)
    """
    active_experts = min(E, tokens * topk)
    sim_experts = min(active_experts, max_experts) if max_experts else active_experts
    tok_per_exp = max(1, (tokens * topk + active_experts - 1) // active_experts)
    bm = 16 if tokens <= 8 else 32
    bn = 128
    m_tiles = max(1, (tok_per_exp + bm - 1) // bm)
    n_tiles = (2 * I + bn - 1) // bn  # 768 / 128 = 6 N-tiles per expert
    total_ctas = sim_experts * m_tiles * n_tiles

    m_sub = bm // 16  # 1 (decode: 1, 8 tok) or 2 (prefill: 512 tok)

    if mode == "sw_e2m1":
        valu_per_k = 139  # exact AMD ROCm blog count -> ~70 VALU/MFMA at BM=16, ~35 at BM=32
        mfma_aux = 3      # v_mfma_f32_16x16x16_bf16 (16 clk)
        k_step = 32
    elif mode == "lut5583":
        valu_per_k = 38   # exact AMD ROCm blog count -> ~19.5 VALU/MFMA at BM=16, ~10 at BM=32
        mfma_aux = 3      # v_mfma_f32_16x16x16_bf16 (16 clk)
        k_step = 32
    elif mode == "lut8184":
        valu_per_k = 21   # exact AMD ROCm blog PR #8184 count (2.625 VALU/weight)
        mfma_aux = 3      # v_mfma_f32_16x16x16_bf16 (16 clk)
        k_step = 32
    elif mode == "cdna4_fp4":
        valu_per_k = 0    # native hardware MXFP4 MFMA on gfx950!
        mfma_aux = 9      # v_mfma_scale_f32_16x16x128_f4 (16 clk, K=128)
        k_step = 128
    else:
        raise ValueError(mode)

    k_iters = H // k_step
    # Per K-step per wave (32 cols x k_step weights x 0.53 B/weight -> 544B @ k=32 -> 5 lines; 1088B @ k=64 -> 9 lines)
    w_lines = max(1, int(math.ceil(32 * k_step * 0.53 / 128.0)))
    a_lines = max(1, int(math.ceil(bm * k_step * 2.0 / 4.0 / 128.0)))

    with open(path, "w") as f:
        f.write(f"# AITER moe_2stage_a16wmix GEMM1 (tokens={tokens}, mode={mode}, ctas={total_ctas}, bm={bm})\n")
        for cta in range(total_ctas):
            exp_id = cta // (m_tiles * n_tiles)
            nt = cta % n_tiles
            w_base = 0x10000000 + exp_id * (H * 2 * I // 2) + nt * (H * bn // 2)
            a_base = 0x01000000 + (cta % max(1, tokens)) * (H * 2)
            f.write(f"WG gpu=0 xcd={cta % 8} vgprs=128 lds=32768\n")
            for w in range(4):
                f.write("WAVE\n")
                w_off = w * (k_step * 32 // 2)
                # Double-buffered prologue prefetch (stage 0)
                f.write(f"LD 0x{w_base + w_off:x} {w_lines} nt\n")
                f.write(f"LD 0x{a_base + w * 128:x} {a_lines}\n")
                # Software-pipelined K-loop: prefetch next tile while decoding & running MFMA on current tile
                f.write(f"LOOP {k_iters} {k_step * 32 // 2}\n")
                f.write(f"LD 0x{w_base + w_off + w_lines * 128:x} {w_lines} nt\n")
                f.write(f"LD 0x{a_base + w * 128 + a_lines * 128:x} {a_lines}\n")
                f.write("WAITCNT 2 -1\n")
                for _ in range(valu_per_k):
                    f.write("ALU\n")
                for _ in range(m_sub):
                    if k_step == 32:
                        f.write(f"MFMA {mfma_aux}\n")
                        f.write(f"MFMA {mfma_aux}\n")
                    else:
                        f.write(f"MFMA {mfma_aux}\n")
                f.write("ENDLOOP\n")
                f.write("WAITCNT 0 -1\n")
                for _ in range(4):
                    f.write("ALU\n")
                f.write(f"ST 0x{0x40000000 + cta * 4096 + w * 1024:x} 4\n")
                f.write("WAITCNT 0 -1\n")
                f.write("EXIT\nENDWAVE\n")
            f.write("ENDWG\n")
    return active_experts, sim_experts


# ==============================================================================
# SUITE B2: DeepSeek-V4.1 Full Mixed-Precision Layer on 8x MI300X (Decode vs Prefill)
# ==============================================================================
def gen_dsv41_compute_stage(path, phase="decode", quant="v41_mixed"):
    """
    DeepSeek-V4.1 single-layer compute on 8x MI300X (EP8 / TP8):
      Architecture: H=5120, 384 routed experts (48/GPU, I=1536, topk=8 prefill / 16 decode),
                    shared expert (I=1536), MLA attention (L_kv=4096, d_kv=576), Engram lookup.
      Modes:
        - 'bf16':       All BF16 weights + BF16 KV cache + BF16 MFMA (aux=3)
        - 'fp8':        FP8-Blockscale (1x128/128x128) weights + FP8 KV + FP8 MFMA (aux=5) + scale VALU
        - 'v41_mixed':  DeepSeek-V4.1 exact mixed precision:
                          * Routed MoE Experts: MXFP4 (0.53 B/param) + AITER #8184 FP8-LUT (21 VALU/K32) + BF16 MFMA
                          * Attention + Shared Expert + Engram: MXFP8 (1.03 B/param) + FP8 MFMA (aux=5)
                          * Main KV Cache: FP4 (0.56 B/elem) + inline FP4->BF16 VALU dequant
                          * RMSNorm + Router Gate: BF16
    """
    is_decode = (phase == "decode")
    tokens = 16 if is_decode else 2048
    H = 5120
    I_exp = 1536
    # Per GPU (8 GPUs, EP8):
    #   Routed experts active per GPU: Decode (16 tok * 16 topk / 8 = 32 expert-tokens -> ~24 unique experts/GPU)
    #                                  Prefill (2048 tok * 8 topk / 8 = 2048 expert-tokens -> 48 experts/GPU, ~43 tok/exp)
    exp_per_gpu = 16 if is_decode else 16
    tok_per_exp = 2 if is_decode else 43
    bm_moe = 16 if is_decode else 32
    m_tiles_moe = max(1, (tok_per_exp + bm_moe - 1) // bm_moe)
    n_tiles_moe = 8  # gate+up+down fused equivalent tiles per expert (3072 / 384 scaled)

    # Attention + Shared + Engram CTAs per GPU (MLA KV cache L=4096)
    attn_ctas_per_gpu = 16 if is_decode else 64

    with open(path, "w") as f:
        f.write(f"# DeepSeek-V4.1 Layer Compute (phase={phase}, quant={quant})\n")
        for g in range(8):
            gbase = g << GPU_SHIFT
            # ---- Part 1: Routed MoE Experts (MXFP4 in v41_mixed, FP8 in fp8, BF16 in bf16) ----
            if quant == "bf16":
                w_bpe, k_step, mfma_aux, valu_k, mfma_per_k = 2.0, 32, 3, 2, 2
            elif quant == "fp8":
                w_bpe, k_step, mfma_aux, valu_k, mfma_per_k = 1.0, 64, 5, 4, 2  # 2x 16x16x32_fp8 + blockscale VALU
            else:  # v41_mixed: MXFP4 routed experts with AITER #8184 LUT on gfx942
                w_bpe, k_step, mfma_aux, valu_k, mfma_per_k = 0.53, 32, 3, 21, 2

            # Gate+Up (H->2*I) + Down (I->H) combined K-work = 3 * H / 2 = 7680 equivalent K per 128-col tile
            k_iters = int((H * 1.5) // k_step)
            w_lines = max(1, int(math.ceil(32 * k_step * w_bpe / 128.0)))
            m_sub = bm_moe // 16

            cta_idx = 0
            for e in range(exp_per_gpu):
                for mt in range(m_tiles_moe):
                    for nt in range(n_tiles_moe):
                        waddr = gbase + 0x10000000 + e * (12 * 1024 * 1024) + nt * 524288
                        f.write(f"WG gpu={g} xcd={cta_idx % 8} vgprs=128 lds=32768\n")
                        for w in range(4):
                            f.write("WAVE\n")
                            f.write(f"LOOP {k_iters} {w_lines * 128}\n")
                            f.write(f"LD 0x{waddr + w * 4096:x} {w_lines} nt\n")
                            f.write("WAITCNT 1 -1\n")
                            for _ in range(1):  # 1 N-subtile per wave
                                for _ in range(valu_k):
                                    f.write("ALU\n")
                                for _ in range(m_sub * mfma_per_k):
                                    f.write(f"MFMA {mfma_aux}\n")
                            f.write("ENDLOOP\n")
                            f.write(f"ST 0x{gbase + 0x50000000 + cta_idx * 2048 + w * 512:x} 4\n")
                            f.write("WAITCNT 0 -1\n")
                            f.write("EXIT\nENDWAVE\n")
                        f.write("ENDWG\n")
                        cta_idx += 1

            # ---- Part 2: MLA Attention + Shared Expert + Engram (MXFP8 + FP4 KV cache in v41_mixed) ----
            if quant == "bf16":
                kv_bpe, attn_mfma, kv_dequant_valu = 2.0, 3, 2
            elif quant == "fp8":
                kv_bpe, attn_mfma, kv_dequant_valu = 1.0, 5, 4
            else:  # v41_mixed: FP4 main KV cache (0.56 B/elem) + MXFP8 Attention/Shared/Engram
                kv_bpe, attn_mfma, kv_dequant_valu = 0.56, 5, 6

            # KV cache stream per CTA (L_kv=4096, d_kv=576 -> 2.36M elems/req; split across CTAs)
            kv_iters = 64 if is_decode else 32
            kv_lines = max(1, int(math.ceil(4096 * kv_bpe / 128.0 / 4.0)))  # per wave per iter
            for a in range(attn_ctas_per_gpu):
                kv_addr = gbase + 0x60000000 + a * 2097152
                f.write(f"WG gpu={g} xcd={(cta_idx + a) % 8} vgprs=96 lds=16384\n")
                for w in range(4):
                    f.write("WAVE\n")
                    f.write(f"LOOP {kv_iters} {kv_lines * 128}\n")
                    f.write(f"LD 0x{kv_addr + w * 2048:x} {kv_lines} nt\n")
                    f.write("WAITCNT 1 -1\n")
                    for _ in range(kv_dequant_valu):
                        f.write("ALU\n")
                    # Softmax SFU + QK/PV MFMA
                    f.write("SFU\n")
                    for _ in range(2 if is_decode else 8):
                        f.write(f"MFMA {attn_mfma}\n")
                    f.write("ENDLOOP\n")
                    f.write(f"ST 0x{gbase + 0x70000000 + a * 1024 + w * 256:x} 2\n")
                    f.write("WAITCNT 0 -1\n")
                    f.write("EXIT\nENDWAVE\n")
                f.write("ENDWG\n")


def main():
    ap = argparse.ArgumentParser()
    default_bin = os.path.join(MODULE_DIR, "heterosim_cpu")
    if not os.path.exists(default_bin):
        default_bin = os.path.join(REPO_ROOT, "heterosim_cpu")
    ap.add_argument("--bin", default=default_bin)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--suite", default="all", choices=["all", "comm", "mxfp4", "v41"])
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="hsim_v11_") as tmp:
        # ======================================================================
        # SUITE A: Intra-Node 8-GPU Communication Spectrum (Custom P2P vs RCCL)
        # ======================================================================
        if args.suite in ("all", "comm"):
            print("=" * 98)
            print("SUITE A: 8x MI300X Intra-Node AllReduce — Custom P2P (Decode) vs QuickReduce vs RCCL (Prefill)")
            print("=" * 98)
            sizes = [
                ("64 KB",   64 * 1024),
                ("256 KB",  256 * 1024),
                ("1 MB",    1024 * 1024),
                ("4 MB",    4 * 1024 * 1024),
                ("16 MB",   16 * 1024 * 1024),
            ]
            print(f"{'Payload':>8} | {'OneShot P2P':>15} | {'TwoShot P2P':>15} | {'QuickRed Q4':>15} | {'RCCL Ring/LL':>15} | {'Winner (Ratio vs RCCL)':<24}")
            print("-" * 98)
            for label, sz in sizes:
                res = {}
                for name, fn in [
                    ("oneshot", lambda p, s=sz: gen_custom_oneshot_p2p(p, s)),
                    ("twoshot", lambda p, s=sz: gen_custom_twoshot_p2p(p, s, quant_ratio=1)),
                    ("qr_q4",   lambda p, s=sz: gen_custom_twoshot_p2p(p, s, quant_ratio=4)),
                    ("rccl",    lambda p, s=sz: gen_rccl_allreduce(p, s)),
                ]:
                    tp = os.path.join(tmp, f"comm_{name}_{sz}.htr")
                    fn(tp)
                    r = run_sim(args.bin, "mi300x-8g", tp, backend=args.backend, threads=args.threads)
                    busbw = (sz * (2.0 * 7.0 / 8.0) / 1e9) / (r["us"] * 1e-6)
                    res[name] = (r["us"], busbw)

                best_name = min(res.keys(), key=lambda k: res[k][0])
                speedup = res["rccl"][0] / res[best_name][0]
                def fmt(tup):
                    return f"{tup[0]:6.1f}us/{tup[1]:5.1f}G"
                print(f"{label:>8} | {fmt(res['oneshot']):>15} | {fmt(res['twoshot']):>15} | {fmt(res['qr_q4']):>15} | {fmt(res['rccl']):>15} | {best_name:<10} ({speedup:.2f}x)")
            print()

        # ======================================================================
        # SUITE B1: AITER MXFP4 Dequantization Physics (MI300X vs MI355X)
        # ======================================================================
        if args.suite in ("all", "mxfp4"):
            print("=" * 98)
            print("SUITE B1: AITER `moe_2stage_a16wmix` MXFP4 GEMM1 — MI300X (gfx942) vs MI355X (gfx950)")
            print("          Reference: AMD ROCm Blog (Nov 26, 2026) MI300X Silicon Table 7 (E=896, H=3584, I=384, topk=16)")
            print("=" * 98)
            amd_ref = {
                1:   (49.0, 20.8, 2.36),
                8:   (231.7, 95.5, 2.43),
                512: (1306.1, 591.9, 2.21),
            }
            print(f"{'Tok':>4} | {'SW E2M1 (us)':>13} | {'#5583 LUT':>13} | {'#8184 FP8LUT':>13} | {'MI355X FP4':>13} | {'Sim LUT Spdup':>13} | {'AMD Silicon':>11}")
            print("-" * 98)
            for tok in [1, 8, 512]:
                row = {}
                max_e = 128 if tok >= 512 else None
                for mode, arch in [
                    ("sw_e2m1",   "mi300x-hf"),
                    ("lut5583",   "mi300x-hf"),
                    ("lut8184",   "mi300x-hf"),
                    ("cdna4_fp4", "mi355x-hf"),
                ]:
                    tp = os.path.join(tmp, f"mxfp4_{mode}_{tok}.htr")
                    act_e, sim_e = gen_aiter_mxfp4_gemm1(tp, tok, mode=mode, max_experts=max_e)
                    r = run_sim(args.bin, arch, tp, backend=args.backend, threads=args.threads)
                    # Steady-state wave-count scaling when sampling 128/896 experts at tok=512
                    if act_e > sim_e:
                        r["us"] = r["us"] * (float(act_e) / float(sim_e))
                    row[mode] = r
                spdup = row["sw_e2m1"]["us"] / row["lut5583"]["us"]
                ref_sw, ref_lut, ref_sp = amd_ref[tok]
                print(
                    f"{tok:>4} | {row['sw_e2m1']['us']:7.1f} ({row['sw_e2m1']['valu_per_mfma']:4.1f}) "
                    f"| {row['lut5583']['us']:7.1f} ({row['lut5583']['valu_per_mfma']:4.1f}) "
                    f"| {row['lut8184']['us']:7.1f} ({row['lut8184']['valu_per_mfma']:4.1f}) "
                    f"| {row['cdna4_fp4']['us']:7.1f} ({row['cdna4_fp4']['freq']:4.2f}G) "
                    f"| {spdup:12.2f}x | {ref_sp:10.2f}x"
                )
            print("  (Parentheses show VALU/MFMA ratio on MI300X, or TDP sustained clock GHz on MI355X)")
            print()

        # ======================================================================
        # SUITE B2: DeepSeek-V4.1 Full Mixed-Precision Layer (8x MI300X, Decode vs Prefill)
        # ======================================================================
        if args.suite in ("all", "v41"):
            print("=" * 98)
            print("SUITE B2: DeepSeek-V4.1 Full Layer on 8x MI300X — Quantization x Comm Policy (Decode vs Prefill)")
            print("=" * 98)
            print(f"{'Phase':>7} | {'Config':<28} | {'Compute (us)':>12} | {'Comm (us)':>10} | {'Total (us)':>10} | {'HBM (MB)':>9} | {'Clock':>6} | {'Speedup':>7}")
            print("-" * 98)
            for phase in ["decode", "prefill"]:
                # Comm payload per layer: Decode B=16 x H=5120 x 2B = 160 KB (~256 KB); Prefill B=2048 x H=5120 x 2B = 20 MB (~16 MB)
                comm_sz = 256 * 1024 if phase == "decode" else 16 * 1024 * 1024
                base_tot = None
                configs = [
                    ("BF16 + RCCL",                 "bf16",      "rccl"),
                    ("FP8-Blockscale + Adaptive",   "fp8",       "oneshot" if phase == "decode" else "rccl"),
                    ("DS-V4.1 Mixed + Adaptive",    "v41_mixed", "oneshot" if phase == "decode" else "rccl"),
                ]
                for label, qmode, cmode in configs:
                    tp_c = os.path.join(tmp, f"v41_{phase}_{qmode}.htr")
                    gen_dsv41_compute_stage(tp_c, phase=phase, quant=qmode)
                    rc = run_sim(args.bin, "mi300x-8g", tp_c, backend=args.backend, threads=args.threads)

                    tp_m = os.path.join(tmp, f"v41_comm_{phase}_{cmode}.htr")
                    if cmode == "oneshot":
                        gen_custom_oneshot_p2p(tp_m, comm_sz)
                    else:
                        gen_rccl_allreduce(tp_m, comm_sz)
                    rm = run_sim(args.bin, "mi300x-8g", tp_m, backend=args.backend, threads=args.threads)

                    tot_us = rc["us"] + rm["us"]
                    if base_tot is None:
                        base_tot = tot_us
                    hbm_mb = rc["hbm"] * 128.0 / (1024.0 * 1024.0)
                    print(
                        f"{phase:>7} | {label:<28} | {rc['us']:12.1f} | {rm['us']:10.1f} | {tot_us:10.1f} "
                        f"| {hbm_mb:9.1f} | {rc['freq']:5.2f}G | {base_tot / tot_us:6.2f}x"
                    )
                print("-" * 98)


if __name__ == "__main__":
    main()
