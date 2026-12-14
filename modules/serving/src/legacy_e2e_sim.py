#!/usr/bin/env python3
"""
modules/serving/src/legacy_e2e_sim.py — Steady-state single-layer & full-step E2E evaluator
(preserved for backward compatibility with deepseek_r1_e2e_sim.py & p2_profile_validation.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa import (
    ARCH_E2E_KERNEL_COUNTS,
    DEFAULT_E2E_CAL,
    GPU_REGISTRY,
    INFERENCEX_REF,
    KernelSimCache,
    apply_manifest_to_gpu,
    compute_moe_stage1_ctas,
    load_e2e_cal,
)
from modules.kernel_isa.src.gpu_registry import GPU_SHIFT, LINE_BYTES, _infer_co_precision

MODEL_REGISTRY = {
    "deepseek-r1-671b": {
        "name": "DeepSeek-R1 671B",
        "num_layers": 61,
        "dense_layers": 3,
        "moe_layers": 58,
        "H": 7168,
        "n_heads": 128,
        "q_lora": 1536,
        "kv_lora": 512,
        "qk_nope": 128,
        "qk_rope": 64,
        "v_dim": 128,
        "kv_compressed": 576,
        "dense_inter": 18432,
        "moe_inter": 2048,
        "n_routed": 256,
        "topk": 8,
        "n_shared": 1,
        "vocab": 129280,
        "mtp_has_eh_proj": True,
        "mtp_layer_type": "moe",
    },
}


# ---------------------------------------------------------------------------
# 3. Single-Layer & Full-Model Step Evaluator (with Native MTP Support)
# ---------------------------------------------------------------------------
def simulate_single_layer(cache, model, gpu, mode, batch_seqs, q_seq_len, kv_len,
                          layer_type="moe", parallel="ep8", skew_factor=1.25,
                          overlap_mode="serial", mori_quant="bf16"):
    """
    Simulate 1 Transformer layer (dense or moe) for `batch_seqs` sequences, each
    contributing `q_seq_len` query tokens (q_seq_len=1 for normal decode, 1+K for MTP verify).
    Returns dict of per-component microsecond timings.
    """
    arch = gpu["single_arch"]
    multi_arch = gpu["multi_arch"]
    BM, BN, BK = gpu["gemm_tile"]
    cus = gpu["cus"]
    ngpu = gpu["num_gpus"]
    H = model["H"]

    total_tokens = batch_seqs * q_seq_len

    if parallel == "tp8":
        attn_tp = ngpu
        seqs_per_rank = batch_seqs
        tokens_per_rank = total_tokens
        experts_per_gpu = model["n_routed"]
        moe_inter_local = model["moe_inter"] // ngpu
        shared_inter_local = model["n_shared"] * model["moe_inter"] // ngpu
    else:  # DP + EP
        attn_tp = 1
        seqs_per_rank = max(1, int(math.ceil(batch_seqs / float(ngpu))))
        tokens_per_rank = seqs_per_rank * q_seq_len
        experts_per_gpu = model["n_routed"] // ngpu
        moe_inter_local = model["moe_inter"]
        shared_inter_local = model["n_shared"] * model["moe_inter"]

    def sim_gemm(M, N, K):
        m_tiles = max(1, math.ceil(M / BM))
        n_tiles = max(1, math.ceil(N / BN))
        base_ctas = m_tiles * n_tiles
        base_k = max(1, math.ceil(K / BK))
        if M <= 16 and base_ctas < cus and base_k >= 8:
            split_k = min(8, max(1, cus // base_ctas), max(1, base_k // 2))
            ctas = base_ctas * split_k
            k_iters = max(1, math.ceil(base_k / float(split_k)))
        else:
            ctas = base_ctas
            k_iters = base_k
        gemm_co = gpu.get("gemm_fp8_skinny", gpu["gemm_fp8"]) if M <= 16 else gpu["gemm_fp8"]
        return cache.run_real_co(
            arch, gemm_co, ctas, 4, k_iters, scale_ctas_cap=cus,
            sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1)
        )["us"]

    def sim_bmm(B_heads, M, N, K):
        # Batched MatMul for MLA Matrix Absorption (W_uk and W_uv per head)
        m_tiles = max(1, math.ceil(M / BM))
        n_tiles = max(1, math.ceil(N / BN))
        ctas = max(1, B_heads * m_tiles * n_tiles)
        k_iters = max(1, math.ceil(K / BK))
        gemm_co = gpu.get("gemm_fp8_skinny", gpu["gemm_fp8"]) if M <= 16 else gpu["gemm_fp8"]
        return cache.run_real_co(
            arch, gemm_co, ctas, 4, k_iters, scale_ctas_cap=cus,
            sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1)
        )["us"]

    # A. MLA Projections (scale with tokens_per_rank = seqs_per_rank * q_seq_len)
    M_a = tokens_per_rank
    heads_local = model["n_heads"] // attn_tp
    t_qa = sim_gemm(M_a, model["q_lora"], H)
    t_qb = sim_gemm(M_a, heads_local * (model["qk_nope"] + model["qk_rope"]), model["q_lora"])
    t_kva = sim_gemm(M_a, model["kv_compressed"], H)
    if mode == "prefill":
        t_kvb = sim_gemm(M_a, heads_local * (model["qk_nope"] + model["v_dim"]), model["kv_lora"])
    else:
        # Real AITER/SGLang MLA Decode Matrix Absorption:
        #   1) q_nope [B_heads, M_a, qk_nope] x W_uk [B_heads, qk_nope, kv_lora]
        #   2) out_latent [B_heads, M_a, kv_lora] x W_uv [B_heads, kv_lora, v_dim]
        t_wuk = sim_bmm(heads_local, M_a, model["kv_lora"], model["qk_nope"])
        t_wuv = sim_bmm(heads_local, M_a, model["v_dim"], model["kv_lora"])
        t_kvb = t_wuk + t_wuv
    t_oproj = sim_gemm(M_a, H, heads_local * model["v_dim"])
    mla_proj_us = t_qa + t_qb + t_kva + t_kvb + t_oproj

    # B. Core Attention
    if mode == "decode":
        # Key MTP physics: all `q_seq_len = 1 + K` query tokens of a sequence share ONE KV-cache read!
        use_mtp_co = (q_seq_len > 1 and gpu["mla_decode_mtp"] != gpu["mla_decode"])
        mla_co = gpu["mla_decode_mtp"] if use_mtp_co else gpu["mla_decode"]
        qh = 16 if use_mtp_co else gpu["mla_qh"]
        # When q_seq_len <= 4, AITER MLA packs all q_seq_len tokens into the same Q tile per sequence
        q_tile_mult = max(1, int(math.ceil(q_seq_len / 4.0)))
        head_groups = max(1, heads_local // qh)
        base_mla_ctas = max(1, seqs_per_rank * q_tile_mult * head_groups)
        total_kv_iters = max(1, int(math.ceil(kv_len / float(gpu["mla_base_kv"]))))
        kv_splits = min(32, max(1, cus // base_mla_ctas), max(1, total_kv_iters // 2))
        mla_ctas = base_mla_ctas * kv_splits
        kv_iters = max(1, int(math.ceil(total_kv_iters / float(kv_splits))))
        mla_gdim = (seqs_per_rank * q_tile_mult, head_groups, kv_splits)
        if kv_splits > 1:
            attn_us = cache.run_mla_stage1_stage2_persistent(
                arch, mla_co, mla_ctas, 4, kv_iters,
                M_a * heads_local * model["v_dim"] * 2 * kv_splits,
                cus=cus, grid_dim=mla_gdim
            )
        else:
            attn_us = cache.run_real_co(
                arch, mla_co, mla_ctas, 4, kv_iters, scale_ctas_cap=cus,
                sharing_mode="mla-stage1", grid_dim=mla_gdim
            )["us"]
    else:
        q_blocks = max(1, int(math.ceil(M_a / 128.0)))
        fmha_ctas = max(1, q_blocks * heads_local)
        kv_iters = max(1, int(math.ceil((kv_len * 0.5) / 64.0)))
        attn_us = cache.run_real_co(arch, gpu["fmha_prefill"], fmha_ctas, 4, kv_iters, scale_ctas_cap=cus)["us"]

    # C. FFN (Dense vs MoE)
    active_exp_local = 0
    if layer_type == "dense":
        dense_inter_local = model["dense_inter"] // (ngpu if parallel == "tp8" else 1)
        ffn_us = sim_gemm(M_a, 2 * dense_inter_local, H) + sim_gemm(M_a, H, dense_inter_local)
    else:
        router_gemm_us = sim_gemm(M_a, model["n_routed"], H)
        topk_ctas = max(1, int(math.ceil(M_a / 12.0)))
        topk_us = cache.run_real_co(arch, gpu["topk"], topk_ctas, 4, 1, scale_ctas_cap=cus)["us"]

        # Exact active experts under total_tokens = batch_seqs * (1 + K)
        total_routed = total_tokens * model["topk"]
        avg_tok_per_exp = total_routed / float(model["n_routed"])
        p_active = 1.0 - math.pow(1.0 - model["topk"] / float(model["n_routed"]), total_tokens)
        active_exp_local = max(1, int(math.ceil(experts_per_gpu * p_active)))
        eff_tok_per_exp = max(1, int(math.ceil((avg_tok_per_exp / max(p_active, 1e-6)) * skew_factor)))

        fm, fgu, fk = gpu.get("fmoe_tile", (32, 256, 128))
        m_tiles_exp = max(1, int(math.ceil(eff_tok_per_exp / float(fm))))
        fmoe_ctas_s1, _ = compute_moe_stage1_ctas(
            active_exp_local, m_tiles_exp, moe_inter_local, fgu,
            fused_gate_up_per_tile=gpu.get("fmoe_s1_fused_gu", True),
            co_name=gpu["fmoe_fp8"]
        )
        fmoe_k_s1 = max(1, int(math.ceil(H / float(fk))))
        fmoe_s1_us = cache.run_real_co(
            arch, gpu["fmoe_fp8"], fmoe_ctas_s1, 4, fmoe_k_s1, scale_ctas_cap=cus,
            sharing_mode="moe-decode", grid_dim=(m_tiles_exp, active_exp_local, 1)
        )["us"]

        if gpu.get("fmoe_2stage", True):
            s2m, s2n, s2k = gpu.get("fmoe_s2_tile", (32, 128, 128))
            m_tiles_s2 = max(1, int(math.ceil(eff_tok_per_exp / float(s2m))))
            n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
            fmoe_ctas_s2 = active_exp_local * m_tiles_s2 * n_tiles_s2
            fmoe_k_s2 = max(1, int(math.ceil(moe_inter_local / float(s2k))))
            s2_co = gpu.get("fmoe_fp8_s2", gpu["fmoe_fp8"])
            fmoe_s2_us = cache.run_real_co(
                arch, s2_co, fmoe_ctas_s2, 4, fmoe_k_s2, scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1)
            )["us"]
        else:
            fmoe_s2_us = 0.0

        shared_ffn_us = sim_gemm(M_a, 2 * shared_inter_local, H) + sim_gemm(M_a, H, shared_inter_local)
        ffn_us = router_gemm_us + topk_us + fmoe_s1_us + fmoe_s2_us + shared_ffn_us

    # D. Non-AITER Glue Kernels
    act_bytes = M_a * H * 2
    kv_append_bytes = M_a * model["kv_compressed"] * 2
    glue_us = (
        2.0 * cache.run_glue_stream(arch, act_bytes, valu_per_line=6, cus=cus, tag="rmsnorm_qnt") +
        cache.run_glue_stream(arch, kv_append_bytes + act_bytes // 4, valu_per_line=8, cus=cus, tag="rope_kv")
    )
    if layer_type == "moe":
        glue_us += cache.run_glue_stream(arch, M_a * model["topk"] * H, valu_per_line=3, cus=cus, tag="moe_align")
        glue_us += cache.run_glue_stream(arch, M_a * model["topk"] * H * 2, valu_per_line=1, cus=cus, tag="aten_copy_layout")
        if mori_quant == "fp8-blockwise":
            glue_us += cache.run_glue_stream(arch, M_a * model["topk"] * H * 2, valu_per_line=12, cus=cus, tag="mori_fp8_blockwise")
        elif mori_quant == "fp8-direct-cast":
            glue_us += cache.run_glue_stream(arch, M_a * model["topk"] * H * 2, valu_per_line=3, cus=cus, tag="mori_fp8_direct_cast")

    # E. Intra-Node xGMI3 Communication (Serial vs First-Principles TBO + Dedicated SDMA Overlap)
    raw_comm_us = 0.0
    if parallel == "tp8":
        ar_bytes = total_tokens * H * 2
        raw_comm_us = 2.0 * cache.run_xgmi_comm(multi_arch, ar_bytes, mode="allreduce")
        comm_us = raw_comm_us
    else:
        if layer_type == "dense":
            comm_us = 0.0
        else:
            dispatch_bytes = int(M_a * model["topk"] * H * 1.0 * ((ngpu - 1.0) / ngpu))
            comb_bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
            combine_bytes = int(M_a * model["topk"] * H * comb_bpe * ((ngpu - 1.0) / ngpu))
            disp_us = cache.run_xgmi_comm(multi_arch, dispatch_bytes, mode="alltoall")
            comb_us = cache.run_xgmi_comm(multi_arch, combine_bytes, mode="alltoall")
            raw_comm_us = disp_us + comb_us
            if overlap_mode == "tbo-sdma" and seqs_per_rank >= 2:
                # Two-Batch Overlap (TBO) with dedicated AMD SDMA engine (zero CU overhead):
                #   - Micro-batch 0 Dispatch overlaps with Micro-batch 1 (Attention + Shared FFN)
                #   - Micro-batch 0 Combine overlaps with Micro-batch 1 Routed MoE
                #   - Only non-hidden excess + 1 micro-batch fill/drain (0.5 * disp_mb + 0.5 * comb_mb) is exposed
                t_attn_shared = attn_us + (shared_ffn_us if layer_type == "moe" else 0.0)
                t_routed = (fmoe_s1_us + fmoe_s2_us) if layer_type == "moe" else 0.0
                exposed_disp = max(0.0, disp_us * 0.5 - t_attn_shared * 0.5) + disp_us * 0.5 * 0.5
                exposed_comb = max(0.0, comb_us * 0.5 - t_routed * 0.5) + comb_us * 0.5 * 0.5
                comm_us = min(raw_comm_us, exposed_disp + exposed_comb)
            else:
                comm_us = raw_comm_us

    # Track synthetic-trace portion (glue streams; MLA stage2 reduce is tracked inside attn when kv_splits>1)
    synthetic_us = glue_us
    return {
        "mla_proj": mla_proj_us,
        "attn": attn_us,
        "ffn": ffn_us,
        "fmoe_s1": fmoe_s1_us if layer_type == "moe" else 0.0,
        "fmoe_s2": fmoe_s2_us if layer_type == "moe" else 0.0,
        "glue": glue_us,
        "synthetic": synthetic_us,
        "comm": comm_us,
        "active_exp_local": active_exp_local,
    }


def simulate_petit_megamoe(cache, model, gpu, tok_per_rank, parallel="ep8", skew_factor=1.0):
    """
    First-principles Petit MegaMoE A4W4 (CDNA4 gfx950) simulator aligned to
    causalflow-ai/petit-kernel (mega_moe_two_stage_kernel.cuh + barrier.cuh):
      - Native CDNA4 MXFP4 kernel: gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co (BM=128, BK=128)
      - kStage1GroupN=256 (Gate+Up), kGroupN=256 (Down)
      - DirectPushTokenShuffle (SC1 L2-bypass xGMI3 push + ticket ATOMIC + WaitForLocalPlan LD)
      - Stage2 Direct-Push Combine + grid_sync<256> + XGpuSync epoch release/acquire over 56 xGMI3 links
    """
    arch = gpu["single_arch"]
    multi_arch = gpu["multi_arch"]
    cus = gpu["cus"]
    ngpu = gpu["num_gpus"]
    H = model["H"]
    inter = model["moe_inter"]
    topk = model["topk"]
    n_routed = model["n_routed"]
    exp_per_gpu = n_routed // ngpu if parallel == "ep8" else n_routed

    total_tok = tok_per_rank * ngpu if parallel == "ep8" else tok_per_rank
    p_act = 1.0 - math.pow(1.0 - topk / float(n_routed), total_tok)
    act_exp = max(1, int(math.ceil(exp_per_gpu * p_act)))
    avg_tok_exp = (total_tok * topk) / float(n_routed)
    eff_tok = max(1, int(math.ceil((avg_tok_exp / max(p_act, 1e-6)) * skew_factor)))

    # Match causalflow-ai/petit-kernel tile geometry: kGroupM=32, kStage1GroupN=256, kGroupN=256, kGroupDim=256
    co_f4 = "gfx950_f4gemm_bf16_per1x32Fp4_BpreShuffle_128x128.co"
    m_tiles = max(1, int(math.ceil(eff_tok / 32.0)))
    # Stage 1: Unfused GEMM over Gate+Up (2 * inter) with kStage1GroupN=256, kGroupDim=256
    s1_ctas, _ = compute_moe_stage1_ctas(
        act_exp, m_tiles, inter, 256, fused_gate_up_per_tile=False, co_name=co_f4
    )
    s1_k = max(1, int(math.ceil(H / 256.0)))
    t_s1 = cache.run_real_co(arch, co_f4, s1_ctas, 4, s1_k, scale_ctas_cap=cus,
                             sharing_mode="moe-decode", grid_dim=(m_tiles, act_exp, 1))["us"]

    # Stage 2: Down (H) with kGroupN=256, kGroupDim=256
    s2_ctas = act_exp * m_tiles * max(1, int(math.ceil(H / 256.0)))
    s2_k = max(1, int(math.ceil(inter / 256.0)))
    t_s2 = cache.run_real_co(arch, co_f4, s2_ctas, 4, s2_k, scale_ctas_cap=cus,
                             sharing_mode="moe-decode", grid_dim=(m_tiles, act_exp, 1))["us"]

    # Fine-grained 8-GPU xGMI3 DirectPushTokenShuffle + Stage2 Combine/XGpuSync (barrier.cuh)
    disp_b = int(tok_per_rank * topk * H * 0.5625 * ((ngpu - 1.0) / ngpu))
    comb_b = int(tok_per_rank * topk * H * 2.0 * ((ngpu - 1.0) / ngpu))
    t_bar = cache.run_xgmi_comm(multi_arch, 4096, mode="xgpu_barrier")
    t_disp = cache.run_xgmi_comm(multi_arch, disp_b, mode="petit_direct_push")
    t_comb = cache.run_xgmi_comm(multi_arch, comb_b, mode="petit_combine_sync")
    # Ticketed 32-token group pipelining overlaps part of bulk payload transfer behind S1/S2,
    # while irreducible epoch/barrier handoff (t_bar) remains on the critical path.
    t_disp_exp = t_bar + max(0.0, t_disp - t_bar) * 0.65
    t_comb_exp = t_bar + max(0.0, t_comb - t_bar) * 0.50
    t_comm = t_disp_exp + t_comb_exp
    return {
        "stage1_us": t_s1,
        "stage2_us": t_s2,
        "barrier_us": t_bar,
        "direct_push_us": t_disp,
        "combine_sync_us": t_comb,
        "comm_us": t_comm,
        "total_ms": (t_s1 + t_s2 + t_comm) / 1000.0,
    }


def simulate_full_step(cache, model, gpu, mode, batch_seqs, kv_len,
                       parallel="ep8", hip_graph=True, skew_factor=1.25,
                       mtp_k=0, mtp_alpha=0.80, e2e_cal=None, overlap_mode="serial", mori_quant="bf16"):
    """
    Simulate 1 full forward cycle (with optional MTP depth K >= 1 during decode).
      - Normal decode (mtp_k=0): q_seq_len=1, expected accepted tokens = 1.0.
      - MTP decode (mtp_k=K):
          1. Target verify pass: 61 layers at q_seq_len = 1 + K
          2. LM Head + Rejection Sampling verification at batch_seqs * (1 + K)
          3. K sequential MTP draft steps (eh_proj + 1 MoE layer + LM Head + Sample) at q_seq_len=1
          4. Expected accepted tokens = (1 - alpha^(K+1)) / (1 - alpha)
    """
    arch = gpu["single_arch"]
    BM, BN, BK = gpu["gemm_tile"]
    cus = gpu["cus"]
    ngpu = gpu["num_gpus"]
    H = model["H"]

    q_seq_len = (1 + mtp_k) if (mode == "decode" and mtp_k > 0) else 1
    d_layer = simulate_single_layer(
        cache, model, gpu, mode, batch_seqs, q_seq_len, kv_len,
        layer_type="dense", parallel=parallel, skew_factor=skew_factor, overlap_mode=overlap_mode, mori_quant=mori_quant
    )
    m_layer = simulate_single_layer(
        cache, model, gpu, mode, batch_seqs, q_seq_len, kv_len,
        layer_type="moe", parallel=parallel, skew_factor=skew_factor, overlap_mode=overlap_mode, mori_quant=mori_quant
    )

    # Helper for LM Head & eh_proj GEMM
    def sim_gemm(M, N, K):
        base_ctas = max(1, math.ceil(M / BM) * math.ceil(N / BN))
        base_k = max(1, math.ceil(K / BK))
        if M <= 16 and base_ctas < cus and base_k >= 8:
            split_k = min(8, max(1, cus // base_ctas), max(1, base_k // 2))
            ctas = base_ctas * split_k
            k_iters = max(1, math.ceil(base_k / float(split_k)))
        else:
            ctas = base_ctas
            k_iters = base_k
        gemm_co = gpu.get("gemm_fp8_skinny", gpu["gemm_fp8"]) if M <= 16 else gpu["gemm_fp8"]
        return cache.run_real_co(arch, gemm_co, ctas, 4, k_iters, scale_ctas_cap=cus)["us"]

    seqs_per_rank = batch_seqs if parallel == "tp8" else max(1, int(math.ceil(batch_seqs / float(ngpu))))
    M_target = seqs_per_rank * q_seq_len
    vocab_local = model["vocab"] // (ngpu if parallel == "tp8" else 1)

    lm_head_us = sim_gemm(M_target, vocab_local, H)
    sample_us = cache.run_glue_stream(arch, M_target * vocab_local * 2, valu_per_line=4, cus=cus, tag="sample_verify")

    n_d = model["dense_layers"]
    n_m = model["moe_layers"]
    tot_mla_proj = model["num_layers"] * m_layer["mla_proj"]
    tot_attn = model["num_layers"] * m_layer["attn"]
    tot_ffn = n_d * d_layer["ffn"] + n_m * m_layer["ffn"]
    tot_glue = n_d * d_layer["glue"] + n_m * m_layer["glue"] + lm_head_us + sample_us
    tot_synth = n_d * d_layer["synthetic"] + n_m * m_layer["synthetic"] + sample_us
    tot_comm = n_d * d_layer["comm"] + n_m * m_layer["comm"]

    ec = e2e_cal if e2e_cal is not None else DEFAULT_E2E_CAL
    # Host / HIP Graph dispatch overhead for target pass (counted once, never double-counted with C++ launch_cyc)
    kernels_target = model["num_layers"] * ec["kernels_per_layer"] + ec["kernels_fixed"]
    host_us = (ec["host_hip_graph_us"] if hip_graph else ec["host_eager_us"]) * kernels_target

    # ---- MTP Draft Module (K sequential 1-layer passes at q_seq_len = 1) ----
    mtp_draft_us = 0.0
    if mode == "decode" and mtp_k > 0:
        draft_layer = simulate_single_layer(
            cache, model, gpu, "decode", batch_seqs, 1, kv_len,
            layer_type=model["mtp_layer_type"], parallel=parallel, skew_factor=skew_factor, overlap_mode=overlap_mode, mori_quant=mori_quant
        )
        eh_proj_us = sim_gemm(seqs_per_rank, H, 2 * H) if model["mtp_has_eh_proj"] else 0.0
        eh_norm_us = cache.run_glue_stream(arch, seqs_per_rank * 2 * H * 2, valu_per_line=6, cus=cus, tag="mtp_eh_norm")
        draft_lm_us = sim_gemm(seqs_per_rank, vocab_local, H)
        draft_sample_us = cache.run_glue_stream(arch, seqs_per_rank * vocab_local * 2, valu_per_line=4, cus=cus, tag="mtp_sample")
        draft_host_us = (ec["host_hip_graph_us"] if hip_graph else ec["host_eager_us"]) * ec["draft_kernels"]
        one_draft_us = (
            eh_norm_us + eh_proj_us +
            draft_layer["mla_proj"] + draft_layer["attn"] + draft_layer["ffn"] +
            draft_layer["glue"] + draft_layer["comm"] +
            draft_lm_us + draft_sample_us + draft_host_us
        )
        mtp_draft_us = mtp_k * one_draft_us

    total_cycle_us = tot_mla_proj + tot_attn + tot_ffn + tot_glue + tot_comm + host_us + mtp_draft_us

    if mode == "decode" and mtp_k > 0:
        exp_accepted = (1.0 - math.pow(mtp_alpha, mtp_k + 1)) / (1.0 - mtp_alpha) if mtp_alpha < 0.9999 else float(mtp_k + 1)
    else:
        exp_accepted = 1.0

    return {
        "cycle_ms": total_cycle_us / 1000.0,
        "tpot_ms": (total_cycle_us / 1000.0) / exp_accepted,
        "exp_accepted": exp_accepted,
        "breakdown_ms": {
            "mla_proj": tot_mla_proj / 1000.0,
            "attn":     tot_attn / 1000.0,
            "ffn_moe":  tot_ffn / 1000.0,
            "glue_lm":  tot_glue / 1000.0,
            "comm":     tot_comm / 1000.0,
            "host":     host_us / 1000.0,
            "mtp_draft": mtp_draft_us / 1000.0,
        },
        "synthetic_pct": (100.0 * tot_synth / total_cycle_us) if total_cycle_us > 0 else 0.0,
        "active_exp_local": m_layer["active_exp_local"],
    }


# ---------------------------------------------------------------------------
# 4. Serving-Level 8k/1k Concurrency Sweep & InferenceX Comparison
# ---------------------------------------------------------------------------
def run_benchmark(args):
    model = MODEL_REGISTRY[args.model]
    gpu = dict(GPU_REGISTRY[args.gpu])
    if args.manifest and os.path.exists(args.manifest):
        apply_manifest_to_gpu(gpu, args.manifest, verbose=True)
    repo_root = os.path.abspath(args.repo)
    bname = "heterosim_gpu" if args.backend == "gpu" else "heterosim_cpu"
    bin_path = os.path.join(repo_root, "modules", "microarch", bname)
    if not os.path.exists(bin_path):
        bin_path = os.path.join(repo_root, bname)
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"Binary not found: {bin_path}. Run `make heterosim_cpu` first.")

    default_cal = os.path.join(repo_root, "modules", "microarch", "config", "calibration.json")
    if not os.path.exists(default_cal):
        default_cal = os.path.join(repo_root, "calibration.json")
    cal_file = args.cal_file if args.cal_file else (default_cal if os.path.exists(default_cal) else "")
    e2e_cal = load_e2e_cal(cal_file, no_cal=args.no_cal)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="hsim_e2e_") as tmp:
        cache = KernelSimCache(
            repo_root, bin_path, backend=args.backend, threads=args.threads, tmp_dir=tmp,
            fidelity=args.fidelity, cache_json=args.cache_json, cal_file=cal_file, no_cal=args.no_cal, all_loops=args.all_loops
        )
        isl, osl = args.isl, args.osl
        avg_kv_len = isl + osl // 2

        prefill_chunk = 4096
        pf = simulate_full_step(
            cache, model, gpu, mode="prefill", batch_seqs=prefill_chunk,
            kv_len=isl, parallel=args.parallel, hip_graph=False,
            skew_factor=e2e_cal["skew_prefill"], mtp_k=0, e2e_cal=e2e_cal,
            overlap_mode=args.overlap_mode, mori_quant=args.mori_quant
        )
        prefill_ms_per_req = pf["cycle_ms"] * (isl / float(prefill_chunk))

        mtp_tag = f"MTP-K={args.mtp_k} (alpha={args.mtp_alpha:.2f})" if args.mtp_k > 0 else "MTP=OFF"
        print("=" * 124)
        print(f"{model['name']} (FP8, {model['num_layers']}L) E2E Sim | {gpu['num_gpus']}x {args.gpu.upper()} ({args.parallel.upper()}, {isl}/{osl}) | {mtp_tag}")
        print(f"Engine: HeteroSim-GPU v2.0 (--primary-loop-only + 2-pt finite-diff + Split-K/KV + Native MTP, backend={args.backend}, fidelity={args.fidelity})")
        print("=" * 124)
        print(f"Prefill ({isl} tok, chunk={prefill_chunk}): {prefill_ms_per_req:.1f} ms/req "
              f"({isl / (prefill_ms_per_req / 1000.0) / gpu['num_gpus']:.0f} in-tok/s/chip)")
        print("-" * 124)
        print(f"{'Conc':>5} | {'Cyc(ms)':>7} | {'Acc':>4} | {'TPOT(ms)':>8} | {'User(t/s)':>9} | {'Tot/Chip':>8} | "
              f"{'Proj':>6} | {'Attn':>5} | {'MoE':>6} | {'Glue':>5} | {'Comm':>5} | {'MTPd':>5} | {'Synth%':>6} | {'ActExp':>6}")
        print("-" * 124)

        for conc in args.concurrencies:
            eff_skew = args.skew if args.skew > 0.0 else e2e_cal["skew_decode"]
            dec = simulate_full_step(
                cache, model, gpu, mode="decode", batch_seqs=conc,
                kv_len=avg_kv_len, parallel=args.parallel, hip_graph=True,
                skew_factor=eff_skew, mtp_k=args.mtp_k, mtp_alpha=args.mtp_alpha, e2e_cal=e2e_cal,
                overlap_mode=args.overlap_mode, mori_quant=args.mori_quant
            )
            eff_tpot_ms = dec["tpot_ms"] + (prefill_ms_per_req / float(osl))
            interactivity = 1000.0 / eff_tpot_ms
            out_tok_s_chip = (conc * interactivity) / float(gpu["num_gpus"])
            tot_tok_s_chip = out_tok_s_chip * ((isl + osl) / float(osl))

            b = dec["breakdown_ms"]
            print(f"{conc:>5} | {dec['cycle_ms']:>7.2f} | {dec['exp_accepted']:>4.2f} | {eff_tpot_ms:>8.2f} | "
                  f"{interactivity:>9.1f} | {tot_tok_s_chip:>8.1f} | "
                  f"{b['mla_proj']:>6.2f} | {b['attn']:>5.2f} | {b['ffn_moe']:>6.2f} | "
                  f"{b['glue_lm']:>5.2f} | {b['comm']:>5.2f} | {b['mtp_draft']:>5.2f} | {dec['synthetic_pct']:>5.1f}% | {dec['active_exp_local']:>6}")

        print("-" * 124)
        cache.save_cache()
        print(f"Sim Stats: {cache.sim_calls} unique HeteroSim runs, {cache.cache_hits} cache hits, "
              f"wall time {time.perf_counter() - t0:.2f} s\n")

        refs = INFERENCEX_REF.get(args.gpu, [])
        if refs:
            print(f"SemiAnalysis InferenceX Published Reference ({model['name']} 8k/1k FP8 on {args.gpu.upper()}):")
            print(f"  {'Target Interactivity':>20} | {'InferenceX Tot/Chip':>20} | {'InferenceX Conc':>16}")
            for r in refs:
                print(f"  {r['interactivity']:>16.1f} t/s | {r['tok_s_chip']:>16.0f} t/s | {r['concurrency']:>16}")


def main():
    ap = argparse.ArgumentParser(description="Model-Agnostic E2E LLM Inference Simulator on HeteroSim-GPU v1.7+")
    ap.add_argument("--repo", default=".", help="Path to HeteroSim-GPU repo root")
    ap.add_argument("--model", default="deepseek-r1-671b", choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--gpu", default="mi300x", choices=list(GPU_REGISTRY.keys()))
    ap.add_argument("--parallel", default="ep8", choices=["ep8", "tp8"])
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--fidelity", default="fast", choices=["fast", "cycle"], help="Simulation fidelity: fast (v1.8) or cycle (v2.0)")
    ap.add_argument("--cache-json", default="", help="Optional JSON file to persist/reuse per-kernel sim cache")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--isl", type=int, default=8192)
    ap.add_argument("--osl", type=int, default=1024)
    ap.add_argument("--mtp-k", type=int, default=1, help="MTP speculation depth K (0=off, 1=DeepSeek-R1 default)")
    ap.add_argument("--mtp-alpha", type=float, default=0.80, help="Per-token MTP acceptance probability")
    ap.add_argument("--cal-file", default="", help="Path to calibration.json (default: <repo>/calibration.json)")
    ap.add_argument("--no-cal", action="store_true", help="Disable all empirical calibration (pure architectural run)")
    ap.add_argument("--manifest", default="", help="Path to kernel_manifest.json from offline_co_collector.py")
    ap.add_argument("--skew", type=float, default=-1.0, help="Override MoE routing skew factor (e.g., 1.0 uniform, 3.5 GSM8K EP8 peak)")
    ap.add_argument("--overlap-mode", default="serial", choices=["serial", "tbo-sdma"],
                    help="EP comm overlap model: serial or first-principles TBO + dedicated SDMA")
    ap.add_argument("--mori-quant", default="bf16", choices=["bf16", "fp8-blockwise", "fp8-direct-cast"],
                    help="MoRI-EP combine quantization path (bf16 | fp8-blockwise | fp8-direct-cast)")
    ap.add_argument("--all-loops", action="store_true", help="Disable --primary-loop-only to simulate all CFG loops")
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[9, 17, 28, 64])
    args = ap.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
