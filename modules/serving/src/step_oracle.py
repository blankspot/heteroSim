"""
modules/serving/src/step_oracle.py — Single-step GPU + xGMI3/MoRI-EP timing oracle.
Consumes any Layer 2 OperatorOracle implementation (cycle KernelSimCache or fast CalibratedAnalyticCache).
"""
from __future__ import annotations

import math

from modules.framework_graph.src.adapter import pad_to_hip_graph_bucket, resolve_parallel_topology
from modules.kernel_isa.src.gpu_registry import compute_moe_stage1_ctas


_TOKEN_GRID = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
_PF_GRID    = [512, 1024, 2048, 4096, 8192, 16384]
_COMM_GRID  = [16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432, 67108864]

def _snap_grid(val, grid):
    v = int(val)
    for g in grid:
        if v <= g:
            return g
    return grid[-1]

def _quantize_bucket(val, step=8, lo=1):
    """Quantize integer dimensions onto a clean logarithmic grid for fast HeteroSim oracle caching."""
    v = max(lo, int(val))
    if step >= 1024:
        return int(math.ceil(v / float(step)) * step)
    return _snap_grid(v, _TOKEN_GRID)


class HeteroSimStepOracle:
    """
    Physical GPU + xGMI3/MoRI-EP step timing oracle backed by HeteroSim-GPU (`KernelSimCache`).
    Evaluates real mixed-batch or pure-phase steps (Prefill chunks + Decode sequences),
    supporting both MLA (DeepSeek-R1) and GQA (Qwen3/Llama) models and extracted framework behaviors.
    """

    def __init__(self, cache, model, gpu, profile, parallel="ep8", mtp_k=0, mtp_alpha=0.80, exec_graph=None, topology=None):
        self.cache = cache
        self.model = model
        self.gpu = gpu
        self.profile = profile
        self.topology = topology or (exec_graph.get("topology") if isinstance(exec_graph, dict) else None) or resolve_parallel_topology(
            parallel=parallel, num_gpus=int(gpu.get("num_gpus", 8)), profile=profile, model=model
        )
        self.parallel = self.topology["parallel"]
        self.attn_tp = max(1, int(self.topology["attn_tp_size"]))
        self.dp_size = max(1, int(self.topology["dp_size"]))
        self.ep_size = max(1, int(self.topology["ep_size"]))
        self.moe_tp = max(1, int(self.topology["moe_tp_size"]))
        self.is_tp = self.attn_tp > 1
        self.is_ep = self.ep_size > 1
        self.active_gpus = max(1, int(self.topology["world_size"]))
        self.mtp_k = mtp_k
        self.mtp_alpha = mtp_alpha
        self.exec_graph = exec_graph
        self.step_memo = {}
        self.oracle_calls = 0
        self.oracle_hits = 0

        if "paged_attn" not in self.gpu:
            self.gpu["paged_attn"] = (
                "gfx950_pa_pa_bf16_pertokenInt8_gqa16_1tg_4w_mtp_msk1_ps.co"
                if self.gpu["gfx_arch"] == "gfx950"
                else "pa_bf16_gqa8_mtp_msk1.co"
            )

    def _sim_gemm(self, M, N, K, co_override=""):
        arch = self.gpu["single_arch"]
        BM, BN, BK = self.gpu["gemm_tile"]
        cus = self.gpu["cus"]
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
        gemm_co = co_override if (co_override and M > 16) else (self.gpu.get("gemm_fp8_skinny", co_override or self.gpu["gemm_fp8"]) if M <= 16 else self.gpu["gemm_fp8"])
        return self.cache.run_real_co(
            arch, gemm_co, ctas, 4, k_iters, scale_ctas_cap=cus,
            sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1)
        )["us"]

    def _sim_bmm(self, B_heads, M, N, K, co_override=""):
        arch = self.gpu["single_arch"]
        BM, BN, BK = self.gpu["gemm_tile"]
        cus = self.gpu["cus"]
        m_tiles = max(1, math.ceil(M / BM))
        n_tiles = max(1, math.ceil(N / BN))
        ctas = max(1, B_heads * m_tiles * n_tiles)
        k_iters = max(1, math.ceil(K / BK))
        gemm_co = co_override if (co_override and M > 16) else (self.gpu.get("gemm_fp8_skinny", co_override or self.gpu["gemm_fp8"]) if M <= 16 else self.gpu["gemm_fp8"])
        return self.cache.run_real_co(
            arch, gemm_co, ctas, 4, k_iters, scale_ctas_cap=cus,
            sharing_mode="gemm-2d", grid_dim=(m_tiles, n_tiles, 1)
        )["us"]

    def _sim_tp_allreduce(self, multi_arch, ar_bytes):
        """
        Simulate TP AllReduce with QuickReduce inline quantization (NONE / INT4 / FP4 / INT3)
        and activation threshold (default 1 MB per AMD ROCm QuickReduce specification).
        At TP=2, INT3 reduces wire tile by ~22% over INT4; at TP>=4, sync floor dilutes bit-width gain.
        """
        qr_quant = str(self.profile.get("quick_reduce_quant", "none") or "none").lower()
        qr_thresh = int(self.profile.get("quick_reduce_threshold_bytes", 1048576))
        tp_gpus = max(2, self.attn_tp if self.attn_tp > 1 else self.active_gpus)
        ring_scale = ((tp_gpus - 1.0) / float(tp_gpus)) / (7.0 / 8.0)

        if qr_quant in ("int4", "fp4", "int3") and ar_bytes >= qr_thresh:
            # Effective wire compression: INT4 ~0.36x payload (1152B tile), INT3 ~0.28x (896B tile)
            # At TP>=4, multi-GPU synchronization overhead dominates so INT3 converges toward INT4
            if qr_quant == "int3" and tp_gpus == 2:
                comp_ratio = 0.28
                codec_us = 4.5
            else:
                comp_ratio = 0.36
                codec_us = 3.5
            sync_floor_us = 6.0 if tp_gpus == 2 else (14.0 + 2.0 * tp_gpus)
            eff_bytes = max(16384, int(ar_bytes * comp_ratio))
            raw_us = self.cache.run_xgmi_comm(multi_arch, eff_bytes, mode="allreduce") * ring_scale
            return max(sync_floor_us, raw_us + codec_us)
        return self.cache.run_xgmi_comm(multi_arch, max(16384, int(ar_bytes)), mode="allreduce") * ring_scale

    def _can_use_tbo(self, dec_seqs_rank, pf_tok_rank, dec_q_len=1):
        p = self.profile
        dbo_on = bool(p.get("dbo_enabled", False))
        tbo_on = bool(p.get("tbo_enabled", False)) and (p.get("mori_overlap_mode", "serial") == "tbo-sdma")
        if not (tbo_on or dbo_on):
            return False
        if dbo_on and not tbo_on:
            thresh = int(p.get("dbo_decode_token_threshold", 32) or 32)
            return (dec_seqs_rank * max(1, dec_q_len) + pf_tok_rank) >= thresh
        min_bs = int(p.get("tbo_min_batch_size", 2))
        return (dec_seqs_rank + (1 if pf_tok_rank > 0 else 0)) >= min_bs

    def _eval_graph_layer(self, ops, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                          pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor):
        """
        Execute a layer's traced operator DAG (schema v1.1/v1.2) node by node, honoring
        orthogonal 3D parallelism (attn_tp x dp x ep x moe_tp), exact `.co` bindings (decode + prefill),
        unfused custom_ops, aiter_fp8bmm, fused_decode_mla, EPLB redundant experts, and TBO/DBO overlap.
        """
        g = self.gpu
        arch = g["single_arch"]
        multi_arch = g["multi_arch"]
        cus = g["cus"]
        dp_ranks = self.dp_size
        ep_size = self.ep_size
        mori_quant = self.profile.get("mori_quant", "bf16")
        eplb_extra = int(self.profile.get("eplb_num_redundant_experts", 0)) if self.profile.get("eplb_enabled", False) else 0
    
        if dp_ranks <= 1:
            dec_seqs_rank = dec_seqs
            pf_tok_rank = pf_tokens
            M_a = max(1, total_tokens_padded)
        else:
            dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else (max(1, int(math.ceil(dec_seqs / float(dp_ranks)))) if dec_seqs > 0 else 0)
            pf_tok_rank = pf_tok_max_rank
            M_a = max(1, dec_seqs_rank * dec_q_len + pf_tok_rank)
    
        proj_us = attn_us = ffn_us = glue_us = comm_us = 0.0
        disp_us = comb_us = shared_ffn_us = routed_us = 0.0
        fmoe_s1_us = fmoe_s2_us = 0.0
        active_exp_local = 0
        tbo_active = False
    
        has_explicit_s2 = any(o.get("op_type") == "fmoe_s2" for o in ops)
        has_mori_quant_glue = any("mori_fp8" in o.get("name", "") for o in ops)
        dsa_topk = int(self.model.get("dsa_topk_tokens", 0) or 0)
        eff_dec_kv_len = min(dec_kv_len, dsa_topk) if (dsa_topk > 0 and dec_kv_len > dsa_topk) else dec_kv_len
    
        for op in ops:
            otype = op["op_type"]
            pr = op.get("params", {})
            co_override = op.get("bound_co", "")
            prefill_co = op.get("bound_prefill_co") or g["fmha_prefill"]
    
            if otype == "gemm":
                t = self._sim_gemm(M_a, pr["N"], pr["K"], co_override=co_override)
                if "shared_expert" in op["name"]:
                    shared_ffn_us += t
                    ffn_us += t
                elif any(k in op["name"] for k in ("dense_", "moe_router")):
                    ffn_us += t
                else:
                    proj_us += t
            elif otype == "bmm":
                proj_us += self._sim_bmm(pr.get("B_heads", 1), M_a, pr["N"], pr["K"], co_override=co_override)
            elif otype == "mla_absorb":
                hl = pr["heads_local"]
                fp8bmm_on = pr.get("aiter_fp8bmm", self.profile.get("aiter_fp8bmm", True))
                bmm_mult = 1.0 if fp8bmm_on else 1.15
                if pf_tok_rank > 0 and dec_seqs_rank == 0:
                    proj_us += self._sim_gemm(M_a, hl * (pr["qk_nope"] + pr["v_dim"]), pr["kv_lora"], co_override=co_override)
                else:
                    proj_us += bmm_mult * (
                        self._sim_bmm(hl, M_a, pr["kv_lora"], pr["qk_nope"], co_override=co_override)
                        + self._sim_bmm(hl, M_a, pr["v_dim"], pr["kv_lora"], co_override=co_override)
                    )
            elif otype == "mla_attn":
                hl = pr["heads_local"]
                op_dsa = int(pr.get("dsa_topk_tokens", dsa_topk) or 0)
                local_dec_kv = min(dec_kv_len, op_dsa) if (op_dsa > 0 and dec_kv_len > op_dsa) else eff_dec_kv_len
                if dec_seqs_rank > 0:
                    use_mtp_co = (dec_q_len > 1 and g["mla_decode_mtp"] != g["mla_decode"])
                    mla_co = g["mla_decode_mtp"] if use_mtp_co else (co_override or g["mla_decode"])
                    qh = 16 if use_mtp_co else g["mla_qh"]
                    q_tile_mult = max(1, int(math.ceil(dec_q_len / 4.0)))
                    head_groups = max(1, hl // qh)
                    base_ctas = max(1, dec_seqs_rank * q_tile_mult * head_groups)
                    tot_kv = max(1, int(math.ceil(local_dec_kv / float(g["mla_base_kv"]))))
                    kv_splits = min(32, max(1, cus // base_ctas), max(1, tot_kv // 2))
                    kv_iters = max(1, int(math.ceil(tot_kv / float(kv_splits))))
                    gdim = (dec_seqs_rank * q_tile_mult, head_groups, kv_splits)
                    if kv_splits > 1:
                        dec_t = self.cache.run_mla_stage1_stage2_persistent(
                            arch, mla_co, base_ctas * kv_splits, 4, kv_iters,
                            dec_seqs_rank * dec_q_len * hl * pr["v_dim"] * 2 * kv_splits, cus=cus, grid_dim=gdim
                        )
                    else:
                        dec_t = self.cache.run_real_co(
                            arch, mla_co, base_ctas, 4, kv_iters, scale_ctas_cap=cus, sharing_mode="mla-stage1", grid_dim=gdim
                        )["us"]
                    fused_mla = pr.get("fused_decode_mla", self.profile.get("fused_decode_mla", True))
                    if not fused_mla:
                        dec_t *= 1.35
                    attn_us += dec_t
                if pf_tok_rank > 0:
                    q_blocks = max(1, int(math.ceil(pf_tok_rank / 128.0)))
                    kv_iters = max(1, int(math.ceil((max(pf_kv_len, pf_tok_rank) * 0.5) / 64.0)))
                    attn_us += self.cache.run_real_co(arch, prefill_co, max(1, q_blocks * hl), 4, kv_iters, scale_ctas_cap=cus)["us"]
            elif otype == "gqa_attn":
                hl = pr["heads_local"]
                kvl = pr["kv_heads_local"]
                if dec_seqs_rank > 0:
                    pa_ctas = max(1, dec_seqs_rank * kvl * max(1, dec_q_len))
                    kv_iters = max(1, int(math.ceil(dec_kv_len / 16.0)))
                    attn_us += self.cache.run_real_co(arch, co_override or g["paged_attn"], pa_ctas, 4, kv_iters, scale_ctas_cap=cus)["us"]
                if pf_tok_rank > 0:
                    q_blocks = max(1, int(math.ceil(pf_tok_rank / 128.0)))
                    kv_iters = max(1, int(math.ceil((max(pf_kv_len, pf_tok_rank) * 0.5) / 64.0)))
                    attn_us += self.cache.run_real_co(arch, prefill_co, max(1, q_blocks * hl), 4, kv_iters, scale_ctas_cap=cus)["us"]
            elif otype == "topk":
                topk_ctas = max(1, int(math.ceil(M_a / 12.0)))
                ffn_us += self.cache.run_real_co(arch, co_override or g["topk"], topk_ctas, 4, 1, scale_ctas_cap=cus)["us"]
            elif otype == "fmoe":
                n_r, topk, exp_gpu, inter_l, H = pr["n_routed"], pr["topk"], pr["experts_per_gpu"], pr["moe_inter_local"], pr["H"]
                eff_routed = n_r + max(0, eplb_extra)
                tot_routed = total_tokens_padded * topk
                avg_tok = tot_routed / float(eff_routed)
                p_act = 1.0 - math.pow(1.0 - topk / float(eff_routed), total_tokens_padded)
                active_exp_local = max(1, int(math.ceil(exp_gpu * p_act)))
                eff_tok = max(1, int(math.ceil((avg_tok / max(p_act, 1e-6)) * skew_factor)))
                fm, fgu, fk = g.get("fmoe_tile", (32, 256, 128))
                if pr.get("aiter_fmoe_block_m"):
                    fm = int(pr["aiter_fmoe_block_m"])
                m_tiles = max(1, int(math.ceil(eff_tok / float(fm))))
                fmoe_co = co_override or g["fmoe_fp8"]
                fmoe_ctas_s1, _ = compute_moe_stage1_ctas(
                    active_exp_local, m_tiles, inter_l, fgu,
                    fused_gate_up_per_tile=g.get("fmoe_s1_fused_gu", True),
                    co_name=fmoe_co,
                )
                t_moe_s1 = self.cache.run_real_co(
                    arch, fmoe_co, fmoe_ctas_s1, 4,
                    max(1, int(math.ceil(H / float(fk)))), scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles, active_exp_local, 1)
                )["us"]
                t_moe_s2 = 0.0
                if (not has_explicit_s2) and self.profile.get("aiter_fmoe_2stage", g.get("fmoe_2stage", True)):
                    s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                    m_tiles_s2 = max(1, int(math.ceil(eff_tok / float(s2m))))
                    n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                    s2_co = g.get("fmoe_fp8_s2", g["fmoe_fp8"])
                    t_moe_s2 = self.cache.run_real_co(
                        arch, s2_co, active_exp_local * m_tiles_s2 * n_tiles_s2, 4,
                        max(1, int(math.ceil(inter_l / float(s2k)))), scale_ctas_cap=cus,
                        sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1)
                    )["us"]
                fmoe_s1_us += t_moe_s1
                fmoe_s2_us += t_moe_s2
                routed_us += (t_moe_s1 + t_moe_s2)
                ffn_us += (t_moe_s1 + t_moe_s2)
                if not has_mori_quant_glue and self.is_ep:
                    if mori_quant == "fp8-blockwise":
                        glue_us += self.cache.run_glue_stream(arch, M_a * topk * H * 2, valu_per_line=12, cus=cus, tag="mori_fp8_blockwise")
                    elif mori_quant == "fp8-direct-cast":
                        glue_us += self.cache.run_glue_stream(arch, M_a * topk * H * 2, valu_per_line=3, cus=cus, tag="mori_fp8_direct_cast")
            elif otype == "fmoe_s2":
                n_r, topk, exp_gpu, inter_l, H = pr["n_routed"], pr["topk"], pr["experts_per_gpu"], pr["moe_inter_local"], pr["H"]
                eff_routed = n_r + max(0, eplb_extra)
                tot_routed = total_tokens_padded * topk
                avg_tok = tot_routed / float(eff_routed)
                p_act = 1.0 - math.pow(1.0 - topk / float(eff_routed), total_tokens_padded)
                active_exp_local = max(1, int(math.ceil(exp_gpu * p_act)))
                eff_tok = max(1, int(math.ceil((avg_tok / max(p_act, 1e-6)) * skew_factor)))
                s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                m_tiles_s2 = max(1, int(math.ceil(eff_tok / float(s2m))))
                n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                t_moe_s2 = self.cache.run_real_co(
                    arch, co_override or g.get("fmoe_fp8_s2", g["fmoe_fp8"]),
                    active_exp_local * m_tiles_s2 * n_tiles_s2, 4,
                    max(1, int(math.ceil(inter_l / float(s2k)))), scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1)
                )["us"]
                fmoe_s2_us += t_moe_s2
                routed_us += t_moe_s2
                ffn_us += t_moe_s2
            elif otype == "glue":
                glue_us += self.cache.run_glue_stream(
                    arch, M_a * pr["bytes_per_tok"], valu_per_line=pr.get("valu_per_line", 4), cus=cus, tag=pr.get("tag", op["name"])
                )
            elif otype == "comm_ep_dispatch":
                ep_n = max(2, int(pr.get("ngpu", ep_size)))
                b = int(M_a * pr["topk"] * pr["H"] * 1.0 * ((ep_n - 1.0) / float(ep_n)))
                bq = _snap_grid(max(16384, b), _COMM_GRID)
                disp_us += self.cache.run_xgmi_comm(multi_arch, bq, mode="alltoall") * (0.25 + 0.75 * (b / float(bq)))
            elif otype == "comm_ep_combine":
                ep_n = max(2, int(pr.get("ngpu", ep_size)))
                bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
                b = int(M_a * pr["topk"] * pr["H"] * bpe * ((ep_n - 1.0) / float(ep_n)))
                bq = _snap_grid(max(16384, b), _COMM_GRID)
                comb_us += self.cache.run_xgmi_comm(multi_arch, bq, mode="alltoall") * (0.25 + 0.75 * (b / float(bq)))
            elif otype == "comm_tp_allreduce":
                b = M_a * pr["bytes_per_tok"]
                comm_us += self._sim_tp_allreduce(multi_arch, b)
    
        if disp_us + comb_us > 0.0:
            raw = disp_us + comb_us
            if self._can_use_tbo(dec_seqs_rank, pf_tok_rank, dec_q_len=dec_q_len):
                tbo_active = True
                exp_d = max(0.0, disp_us * 0.5 - (attn_us + shared_ffn_us) * 0.5) + disp_us * 0.25
                exp_c = max(0.0, comb_us * 0.5 - routed_us * 0.5) + comb_us * 0.25
                comm_us += min(raw, exp_d + exp_c)
            else:
                comm_us += raw
    
        return {
            "proj": proj_us, "attn": attn_us, "ffn": ffn_us,
            "fmoe_s1": fmoe_s1_us, "fmoe_s2": fmoe_s2_us,
            "glue": glue_us, "synthetic": glue_us, "comm": comm_us,
            "active_exp_local": active_exp_local, "tbo_active": tbo_active,
        }

    def _sim_layer_mixed(self, layer_type, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                         pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor):
        """
        Simulate 1 Transformer layer for a potentially mixed (Prefill + Decode) step:
          - Projections, FFN/MoE, Glue, MoRI-EP/AllReduce run on `total_tokens_padded`
          - Core Attention runs decode kernel on `dec_seqs` + prefill FMHA on `pf_tokens`
        """
        if self.exec_graph is not None:
            ops = self.exec_graph["dense_layer_ops"] if layer_type == "dense" else self.exec_graph["moe_layer_ops"]
            return self._eval_graph_layer(ops, total_tokens_padded, dec_seqs, dec_seqs_max_rank, dec_q_len, dec_kv_len,
                                          pf_tokens, pf_tok_max_rank, pf_kv_len, skew_factor)
        m = self.model
        g = self.gpu
        arch = g["single_arch"]
        multi_arch = g["multi_arch"]
        cus = g["cus"]
        ngpu = g["num_gpus"]
        H = m["H"]

        eplb_extra = int(self.profile.get("eplb_num_redundant_experts", 0)) if self.profile.get("eplb_enabled", False) else 0
        eff_routed = m["n_routed"] + (max(0, eplb_extra) if m["n_routed"] > 0 else 0)

        attn_tp = self.attn_tp
        dp_ranks = self.dp_size
        ep_size = self.ep_size
        moe_tp = self.moe_tp
        if dp_ranks <= 1:
            M_a = max(1, total_tokens_padded)
            dec_seqs_rank = dec_seqs
            pf_tok_rank = pf_tokens
        else:
            dec_seqs_rank = dec_seqs_max_rank if dec_seqs_max_rank > 0 else (max(1, int(math.ceil(dec_seqs / float(dp_ranks)))) if dec_seqs > 0 else 0)
            pf_tok_rank = pf_tok_max_rank
            M_a = max(1, dec_seqs_rank * dec_q_len + pf_tok_rank)
        experts_per_gpu = max(1, eff_routed // ep_size) if (eff_routed and self.is_ep) else eff_routed
        moe_inter_local = max(1, m["moe_inter"] // moe_tp) if m["moe_inter"] else 0
        shared_inter_local = (m["n_shared"] * m["moe_inter"] // attn_tp) if m["moe_inter"] else 0

        heads_local = max(1, m["n_heads"] // attn_tp)

        # A. Projections (MLA vs GQA)
        if m["attn_type"] == "mla":
            if self.profile.get("fused_qkv_a_proj", False):
                t_qa = self._sim_gemm(M_a, m["q_lora"] + m["kv_compressed"], H)
                t_kva = 0.0
            else:
                t_qa = self._sim_gemm(M_a, m["q_lora"], H)
                t_kva = self._sim_gemm(M_a, m["kv_compressed"], H)
            t_qb = self._sim_gemm(M_a, heads_local * (m["qk_nope"] + m["qk_rope"]), m["q_lora"])
            if pf_tok_rank > 0 and dec_seqs_rank == 0:
                t_kvb = self._sim_gemm(M_a, heads_local * (m["qk_nope"] + m["v_dim"]), m["kv_lora"])
            else:
                bmm_mult = 1.0 if self.profile.get("aiter_fp8bmm", True) else 1.15
                t_kvb = bmm_mult * (
                    self._sim_bmm(heads_local, M_a, m["kv_lora"], m["qk_nope"])
                    + self._sim_bmm(heads_local, M_a, m["v_dim"], m["kv_lora"])
                )
            t_oproj = self._sim_gemm(M_a, H, heads_local * m["v_dim"])
            proj_us = t_qa + t_qb + t_kva + t_kvb + t_oproj
        else:
            kv_heads_local = max(1, m["n_kv_heads"] // attn_tp)
            qkv_out = (heads_local + 2 * kv_heads_local) * m["head_dim"]
            proj_us = self._sim_gemm(M_a, qkv_out, H) + self._sim_gemm(M_a, H, heads_local * m["head_dim"])

        # B. Core Attention (Decode subset + Prefill chunk subset)
        attn_us = 0.0
        eff_dec_kv = min(dec_kv_len, int(m["dsa_topk_tokens"])) if m.get("dsa_topk_tokens", 0) > 0 else dec_kv_len
        if dec_seqs_rank > 0:
            if m["attn_type"] == "mla":
                use_mtp_co = (dec_q_len > 1 and g["mla_decode_mtp"] != g["mla_decode"])
                mla_co = g["mla_decode_mtp"] if use_mtp_co else g["mla_decode"]
                qh = 16 if use_mtp_co else g["mla_qh"]
                q_tile_mult = max(1, int(math.ceil(dec_q_len / 4.0)))
                head_groups = max(1, heads_local // qh)
                base_mla_ctas = max(1, dec_seqs_rank * q_tile_mult * head_groups)
                total_kv_iters = max(1, int(math.ceil(eff_dec_kv / float(g["mla_base_kv"]))))
                kv_splits = min(32, max(1, cus // base_mla_ctas), max(1, total_kv_iters // 2))
                mla_ctas = base_mla_ctas * kv_splits
                kv_iters = max(1, int(math.ceil(total_kv_iters / float(kv_splits))))
                mla_gdim = (dec_seqs_rank * q_tile_mult, head_groups, kv_splits)
                if kv_splits > 1:
                    attn_us += self.cache.run_mla_stage1_stage2_persistent(
                        arch, mla_co, mla_ctas, 4, kv_iters,
                        dec_seqs_rank * dec_q_len * heads_local * m["v_dim"] * 2 * kv_splits,
                        cus=cus, grid_dim=mla_gdim
                    )
                else:
                    attn_us += self.cache.run_real_co(
                        arch, mla_co, mla_ctas, 4, kv_iters, scale_ctas_cap=cus,
                        sharing_mode="mla-stage1", grid_dim=mla_gdim
                    )["us"]
                if not self.profile.get("fused_decode_mla", True):
                    # Unfused MLA decode fallback (e.g. SGLANG_ROCM_FUSED_DECODE_MLA=0 on MI350X)
                    attn_us *= 1.35
            else:
                kv_heads_local = max(1, m["n_kv_heads"] // attn_tp)
                pa_ctas = max(1, dec_seqs_rank * kv_heads_local * max(1, dec_q_len))
                kv_iters = max(1, int(math.ceil(dec_kv_len / 16.0)))
                attn_us += self.cache.run_real_co(
                    arch, g["paged_attn"], pa_ctas, 4, kv_iters, scale_ctas_cap=cus
                )["us"]

        if pf_tok_rank > 0:
            q_blocks = max(1, int(math.ceil(pf_tok_rank / 128.0)))
            fmha_ctas = max(1, q_blocks * heads_local)
            kv_iters = max(1, int(math.ceil((max(pf_kv_len, pf_tok_rank) * 0.5) / 64.0)))
            attn_us += self.cache.run_real_co(
                arch, g["fmha_prefill"], fmha_ctas, 4, kv_iters, scale_ctas_cap=cus
            )["us"]

        # C. FFN (Dense vs MoE)
        active_exp_local = 0
        shared_ffn_us = 0.0
        fmoe_s1_us = 0.0
        fmoe_s2_us = 0.0
        if layer_type == "dense" or m["n_routed"] <= 0:
            dense_inter_local = max(1, m["dense_inter"] // attn_tp)
            ffn_us = self._sim_gemm(M_a, 2 * dense_inter_local, H) + self._sim_gemm(M_a, H, dense_inter_local)
        else:
            router_gemm_us = self._sim_gemm(M_a, m["n_routed"], H)
            topk_ctas = max(1, int(math.ceil(M_a / 12.0)))
            topk_us = self.cache.run_real_co(arch, g["topk"], topk_ctas, 4, 1, scale_ctas_cap=cus)["us"]

            total_routed = total_tokens_padded * m["topk"]
            avg_tok_per_exp = total_routed / float(eff_routed)
            p_active = 1.0 - math.pow(1.0 - m["topk"] / float(eff_routed), total_tokens_padded)
            active_exp_local = max(1, int(math.ceil(experts_per_gpu * p_active)))
            eff_tok_per_exp = max(1, int(math.ceil((avg_tok_per_exp / max(p_active, 1e-6)) * skew_factor)))

            fm, fgu, fk = g.get("fmoe_tile", (32, 256, 128))
            if self.profile.get("aiter_fmoe_block_m"):
                fm = int(self.profile["aiter_fmoe_block_m"])
            m_tiles_exp = max(1, int(math.ceil(eff_tok_per_exp / float(fm))))
            fmoe_ctas_s1, _ = compute_moe_stage1_ctas(
                active_exp_local, m_tiles_exp, moe_inter_local, fgu,
                fused_gate_up_per_tile=g.get("fmoe_s1_fused_gu", True),
                co_name=g["fmoe_fp8"]
            )
            fmoe_k_s1 = max(1, int(math.ceil(H / float(fk))))
            fmoe_s1_us = self.cache.run_real_co(
                arch, g["fmoe_fp8"], fmoe_ctas_s1, 4, fmoe_k_s1, scale_ctas_cap=cus,
                sharing_mode="moe-decode", grid_dim=(m_tiles_exp, active_exp_local, 1)
            )["us"]

            if self.profile.get("aiter_fmoe_2stage", g.get("fmoe_2stage", True)):
                s2m, s2n, s2k = g.get("fmoe_s2_tile", (32, 128, 128))
                m_tiles_s2 = max(1, int(math.ceil(eff_tok_per_exp / float(s2m))))
                n_tiles_s2 = max(1, int(math.ceil(H / float(s2n))))
                fmoe_ctas_s2 = active_exp_local * m_tiles_s2 * n_tiles_s2
                fmoe_k_s2 = max(1, int(math.ceil(moe_inter_local / float(s2k))))
                s2_co = g.get("fmoe_fp8_s2", g["fmoe_fp8"])
                fmoe_s2_us = self.cache.run_real_co(
                    arch, s2_co, fmoe_ctas_s2, 4, fmoe_k_s2, scale_ctas_cap=cus,
                    sharing_mode="moe-decode", grid_dim=(m_tiles_s2, active_exp_local, 1)
                )["us"]

            if shared_inter_local > 0:
                shared_ffn_us = self._sim_gemm(M_a, 2 * shared_inter_local, H) + self._sim_gemm(M_a, H, shared_inter_local)
            ffn_us = router_gemm_us + topk_us + fmoe_s1_us + fmoe_s2_us + shared_ffn_us

        # D. Glue Kernels (RMSNorm/Quant, RoPE+KVAppend, MoE Align, MoRI Quant)
        mori_quant = self.profile.get("mori_quant", "fp8-blockwise")
        act_bytes = M_a * H * 2
        kv_vec = m["kv_compressed"] if m["attn_type"] == "mla" else (2 * max(1, m["n_kv_heads"] // attn_tp) * m["head_dim"])
        kv_append_bytes = M_a * kv_vec * 2
        disabled_ops = {str(x).strip().lower() for x in (self.profile.get("disabled_custom_ops") or [])}
        unfused_nq = ("-rms_norm" in disabled_ops) or ("-quant_fp8" in disabled_ops) or (self.profile.get("custom_quant_fp8") is False)
        rmsnorm_mult = 1.0 if (self.is_tp and self.profile.get("fused_allreduce_rmsnorm", False) and "-rms_norm" not in disabled_ops) else 2.0
        if unfused_nq:
            nq_us = rmsnorm_mult * (
                self.cache.run_glue_stream(arch, act_bytes * 2, valu_per_line=4, cus=cus, tag="rmsnorm_unfused")
                + self.cache.run_glue_stream(arch, int(act_bytes * 1.5), valu_per_line=4, cus=cus, tag="fp8_quant_unfused")
            )
        else:
            nq_us = rmsnorm_mult * self.cache.run_glue_stream(arch, act_bytes, valu_per_line=6, cus=cus, tag="rmsnorm_qnt")
        glue_us = nq_us + self.cache.run_glue_stream(arch, kv_append_bytes + act_bytes // 4, valu_per_line=8, cus=cus, tag="rope_kv")
        if layer_type == "moe" and m["n_routed"] > 0:
            glue_us += self.cache.run_glue_stream(arch, M_a * m["topk"] * H, valu_per_line=3, cus=cus, tag="moe_align")
            glue_us += self.cache.run_glue_stream(arch, M_a * m["topk"] * H * 2, valu_per_line=1, cus=cus, tag="aten_copy_layout")
            if mori_quant == "fp8-blockwise":
                glue_us += self.cache.run_glue_stream(arch, M_a * m["topk"] * H * 2, valu_per_line=12, cus=cus, tag="mori_fp8_blockwise")
            elif mori_quant == "fp8-direct-cast":
                glue_us += self.cache.run_glue_stream(arch, M_a * m["topk"] * H * 2, valu_per_line=3, cus=cus, tag="mori_fp8_direct_cast")

        # E. Intra-Node xGMI3 / QuickReduce / MoRI-EP Communication (3D topology-aware)
        comm_us = 0.0
        tbo_active = False
        if self.is_tp:
            ar_bytes = M_a * H * 2
            n_ar = 2.0 if (layer_type == "dense" or m["n_routed"] <= 0 or not self.is_ep or self.moe_tp > 1) else 1.0
            comm_us += n_ar * self._sim_tp_allreduce(multi_arch, ar_bytes)
        if self.is_ep and layer_type == "moe" and m["n_routed"] > 0:
            ep_n = max(2, ep_size)
            dispatch_bytes = int(M_a * m["topk"] * H * 1.0 * ((ep_n - 1.0) / float(ep_n)))
            comb_bpe = 2.0 if mori_quant == "bf16" else (1.008 if mori_quant == "fp8-blockwise" else 1.0)
            combine_bytes = int(M_a * m["topk"] * H * comb_bpe * ((ep_n - 1.0) / float(ep_n)))
            disp_b_q = _snap_grid(max(16384, dispatch_bytes), _COMM_GRID)
            comb_b_q = _snap_grid(max(16384, combine_bytes), _COMM_GRID)
            disp_us = self.cache.run_xgmi_comm(multi_arch, disp_b_q, mode="alltoall") * (0.25 + 0.75 * (dispatch_bytes / float(disp_b_q)))
            comb_us = self.cache.run_xgmi_comm(multi_arch, comb_b_q, mode="alltoall") * (0.25 + 0.75 * (combine_bytes / float(comb_b_q)))
            raw_comm_us = disp_us + comb_us
            if self._can_use_tbo(dec_seqs_rank, pf_tok_rank, dec_q_len=dec_q_len):
                tbo_active = True
                t_attn_shared = attn_us + shared_ffn_us
                t_routed = fmoe_s1_us + fmoe_s2_us
                exposed_disp = max(0.0, disp_us * 0.5 - t_attn_shared * 0.5) + disp_us * 0.25
                exposed_comb = max(0.0, comb_us * 0.5 - t_routed * 0.5) + comb_us * 0.25
                comm_us += min(raw_comm_us, exposed_disp + exposed_comb)
            else:
                comm_us += raw_comm_us

        return {
            "proj": proj_us,
            "attn": attn_us,
            "ffn": ffn_us,
            "fmoe_s1": fmoe_s1_us,
            "fmoe_s2": fmoe_s2_us,
            "glue": glue_us,
            "synthetic": glue_us,
            "comm": comm_us,
            "active_exp_local": active_exp_local,
            "tbo_active": tbo_active,
            }

    def eval_step(self, dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank, avg_dec_kv, avg_pf_kv, skew_factor):
        """
        Evaluate 1 full forward iteration (all layers + LM Head + optional Speculative/MTP draft +
        Framework HIP Graph / Piecewise / Eager dispatch + Overlap Host CPU scheduling).
        """
        p = self.profile
        m = self.model
        g = self.gpu
        ngpu = g["num_gpus"]
        cus = g["cus"]
        H = m["H"]

        is_pure_decode = (dec_seqs > 0 and pf_tokens == 0)
        is_mixed = (dec_seqs > 0 and pf_tokens > 0)

        # Speculative decoding activation check (honors vLLM disable_by_batch_size & mtp_on_mixed_step)
        spec_disable_bs = int(p.get("spec_disable_by_batch_size", 0) or 0)
        dec_bs_local = dec_seqs if self.dp_size <= 1 else (dec_seqs_max_rank if dec_seqs_max_rank > 0 else max(1, int(math.ceil(dec_seqs / float(self.dp_size)))) if dec_seqs > 0 else 0)
        spec_disabled_by_bs = (self.mtp_k > 0 and spec_disable_bs > 0 and dec_bs_local > spec_disable_bs)
        use_mtp = (
            (self.mtp_k > 0)
            and (not spec_disabled_by_bs)
            and (is_pure_decode or (is_mixed and p.get("mtp_on_mixed_step", False)))
        )

        spec_steps = max(self.mtp_k, int(p.get("spec_num_steps", self.mtp_k))) if use_mtp else 0
        spec_topk = max(1, int(p.get("spec_eagle_topk", 1)))
        spec_draft_toks = int(p.get("spec_num_draft_tokens", 1 + self.mtp_k))
        dec_q_len = max(1 + self.mtp_k, spec_draft_toks) if use_mtp else 1

        raw_tokens = dec_seqs * dec_q_len + pf_tokens
        raw_tokens_rank = (dec_bs_local * dec_q_len + pf_tok_max_rank) if self.dp_size > 1 else raw_tokens
        
        # Determine per-GPU HIP Graph mode & bucket padding (graph capture is per GPU / per DP rank!)
        cfg_gmode = str(p.get("hip_graph_mode", "full_decode_only") or "none").lower()
        no_graph_pad = bool(p.get("disable_cuda_graph_padding", False))
        graph_mode = "eager"
        padded_tokens = raw_tokens
        if cfg_gmode not in ("none", "eager", ""):
            if is_pure_decode:
                buckets = p.get("hip_graph_buckets", [])
                if no_graph_pad:
                    pb_rank = raw_tokens_rank if (not buckets or raw_tokens_rank in buckets) else None
                else:
                    pb_rank = pad_to_hip_graph_bucket(raw_tokens_rank, buckets)
                if pb_rank is not None:
                    graph_mode = "full_graph" if cfg_gmode in ("full_decode_only", "full_and_piecewise") else "piecewise"
                    if self.dp_size > 1:
                        pad_ratio = pb_rank / float(max(1, raw_tokens_rank))
                        padded_tokens = max(raw_tokens, int(math.ceil(raw_tokens * pad_ratio)))
                    else:
                        padded_tokens = pb_rank
            elif is_mixed and cfg_gmode in ("piecewise", "full_and_piecewise"):
                graph_mode = "piecewise"
                padded_tokens = raw_tokens

        q_tot = padded_tokens if padded_tokens <= 64 else _snap_grid(padded_tokens, _TOKEN_GRID)
        q_dec = dec_seqs if dec_seqs <= 32 else _snap_grid(dec_seqs, _TOKEN_GRID)
        q_dec_max = dec_seqs_max_rank if dec_seqs_max_rank <= 32 else _snap_grid(dec_seqs_max_rank, _TOKEN_GRID)
        q_pf = 0 if pf_tokens == 0 else _snap_grid(pf_tokens, _PF_GRID)
        q_pf_rank = 0 if pf_tok_max_rank == 0 else _snap_grid(pf_tok_max_rank, _PF_GRID)
        q_dkv = 0 if dec_seqs == 0 else _quantize_bucket(avg_dec_kv, step=2048, lo=2048)
        q_pkv = 0 if pf_tokens == 0 else _quantize_bucket(avg_pf_kv, step=2048, lo=2048)
        q_skew = 1.05 if skew_factor < 1.12 else (1.15 if skew_factor < 1.22 else (1.25 if skew_factor < 1.35 else 1.45))

        memo_key = (q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew, graph_mode, use_mtp)
        if memo_key in self.step_memo:
            self.oracle_hits += 1
            return self.step_memo[memo_key]

        self.oracle_calls += 1

        d_layer = (
            self._sim_layer_mixed("dense", q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew)
            if m["dense_layers"] > 0 else {"proj": 0, "attn": 0, "ffn": 0, "glue": 0, "comm": 0, "active_exp_local": 0}
        )
        m_layer = (
            self._sim_layer_mixed("moe", q_tot, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew)
            if m["moe_layers"] > 0 else d_layer
        )

        n_d = m["dense_layers"]
        n_m = m["moe_layers"]
        tot_proj = n_d * d_layer["proj"] + n_m * m_layer["proj"]
        tot_attn = n_d * d_layer["attn"] + n_m * m_layer["attn"]
        tot_ffn = n_d * d_layer["ffn"] + n_m * m_layer["ffn"]
        tot_glue = n_d * d_layer["glue"] + n_m * m_layer["glue"]
        tot_comm = n_d * d_layer["comm"] + n_m * m_layer["comm"]

        # LM Head + Sampling (computed for decode tokens + 1 last token per finishing prefill chunk)
        lm_tokens = max(1, q_dec * dec_q_len + (1 if q_pf > 0 else 0))
        lm_tok_rank = lm_tokens if self.dp_size <= 1 else max(1, q_dec_max * dec_q_len + (1 if q_pf_rank > 0 else 0))
        vocab_local = max(1, m["vocab"] // self.attn_tp)
        lm_head_us = self._sim_gemm(lm_tok_rank, vocab_local, H)
        sample_us = self.cache.run_glue_stream(g["single_arch"], lm_tok_rank * vocab_local * 2, valu_per_line=4, cus=cus, tag="sample_verify")
        tot_glue += lm_head_us + sample_us

        # Kernel dispatch overhead depends on Full HIP Graph vs Piecewise vs Eager
        kernels_target = m["num_layers"] * p["kernels_per_layer"] + p["kernels_fixed"]
        if graph_mode == "full_graph":
            per_k_us = p["host_hip_graph_us_per_kernel"]
        elif graph_mode == "piecewise":
            pieces_mult = max(1.0, float(p.get("graph_pieces_per_layer", 2)) / 2.0)
            per_k_us = p.get("host_piecewise_us_per_kernel", 1.8) * pieces_mult
        else:
            per_k_us = p["host_eager_us_per_kernel"]
        dispatch_us = kernels_target * per_k_us

        # Optional MTP / EAGLE / NEXTN Draft steps
        mtp_draft_us = 0.0
        if use_mtp:
            draft_tok_per_seq = max(1, spec_topk)
            draft_layer = self._sim_layer_mixed(
                m["mtp_layer_type"], max(1, q_dec * draft_tok_per_seq), q_dec, q_dec_max, draft_tok_per_seq, q_dkv, 0, 0, 0, q_skew
            )
            seqs_rank = (q_dec * draft_tok_per_seq) if self.dp_size <= 1 else max(1, q_dec_max * draft_tok_per_seq)
            eh_proj_us = self._sim_gemm(seqs_rank, H, 2 * H) if m.get("mtp_has_eh_proj") else 0.0
            eh_norm_us = self.cache.run_glue_stream(g["single_arch"], seqs_rank * 2 * H * 2, valu_per_line=6, cus=cus, tag="mtp_eh_norm")
            draft_lm_us = self._sim_gemm(seqs_rank, vocab_local, H)
            draft_sample_us = self.cache.run_glue_stream(g["single_arch"], seqs_rank * vocab_local * 2, valu_per_line=4, cus=cus, tag="mtp_sample")
            draft_in_graph = (graph_mode == "full_graph" and p.get("spec_draft_graph_enabled", True))
            draft_disp_us = p["draft_kernels"] * (p["host_hip_graph_us_per_kernel"] if draft_in_graph else p["host_eager_us_per_kernel"])
            one_draft_us = (
                eh_norm_us + eh_proj_us
                + draft_layer["proj"] + draft_layer["attn"] + draft_layer["ffn"]
                + draft_layer["glue"] + draft_layer["comm"]
                + draft_lm_us + draft_sample_us + draft_disp_us
            )
            mtp_draft_us = spec_steps * one_draft_us

        # DP-Attention cross-rank metadata synchronization (all-gather batch phase/token counts)
        dp_sync_mode = str(p.get("dp_attn_sync_mode", "mode_align") or "mode_align").lower()
        dp_sync_us = 0.0
        if self.dp_size > 1 and dp_sync_mode != "independent":
            dp_sync_us = 18.0 if dp_sync_mode == "mode_align" else 12.0
        gpu_us = tot_proj + tot_attn + tot_ffn + tot_glue + tot_comm + dispatch_us + mtp_draft_us + dp_sync_us

        # Host CPU scheduler/input preparation overhead (per-DP-rank worker!) & Overlap Scheduler
        num_active_seqs_rank = (dec_bs_local if self.dp_size > 1 else dec_seqs) + (1 if (pf_tok_max_rank if self.dp_size > 1 else pf_tokens) > 0 else 0)
        host_prep_us = p["host_prep_base_us"] + p["host_prep_per_seq_us"] * num_active_seqs_rank
        if is_mixed or pf_tokens > 0:
            host_prep_us += 180.0
        host_sync_us = p["host_sync_us"] + (dp_sync_us * 0.5 if self.dp_size > 1 else 0.0)

        if p.get("overlap_scheduler", True):
            step_us = max(gpu_us, host_prep_us) + host_sync_us
            host_bound = (host_prep_us > gpu_us)
        else:
            step_us = gpu_us + host_prep_us + host_sync_us
            host_bound = True

        res = {
            "step_ms": step_us / 1000.0,
            "gpu_ms": gpu_us / 1000.0,
            "host_prep_ms": host_prep_us / 1000.0,
            "dispatch_ms": dispatch_us / 1000.0,
            "comm_ms": tot_comm / 1000.0,
            "graph_mode": graph_mode,
            "host_bound": host_bound,
            "use_mtp": use_mtp,
            "spec_disabled_by_bs": spec_disabled_by_bs,
            "active_exp_local": m_layer["active_exp_local"],
            "tbo_active": bool(m_layer.get("tbo_active", False)),
            "dp_sync_ms": dp_sync_us / 1000.0,
            }
        self.step_memo[memo_key] = res
        return res


