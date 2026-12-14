; Real-style AMD CDNA3 (gfx942, MI300X) Multi-Branch / Nested-Loop CFG Kernel
; Demonstrates: early-exit CTA guard, nested outer/inner loops, conditional diamond epilogue,
; and dynamic rocprofv3 address stream compatibility.
.amdhsa_next_free_vgpr 96
.amdhsa_accum_offset 48
.amdhsa_group_segment_fixed_size 32768

aiter_moe_cfg_gfx942:
    ; Prologue: load expert routing metadata & check active-token guard
    s_load_dwordx4 s[0:3], s[8:9], 0x0
    s_waitcnt lgkmcnt(0)
    s_cmp_eq_u32 s0, 0
    ; @hsim_branch prob=0.10
    s_cbranch_scc1 .L_early_exit

    ; Outer loop: 3 active MoE experts per CTA (stride 4096 B per expert weight slab)
.L_expert_outer:
    ; Inner loop: 4 K-tile steps per expert (stride 512 B per K-tile)
.L_k_inner:
    ; @hsim_addr stream=W lines=4
    buffer_load_dwordx4 v[0:3], v40, s[0:3], 0 offen nt
    ; @hsim_addr stream=A lines=2
    buffer_load_dwordx2 v[4:5], v41, s[4:7], 0 offen
    s_waitcnt vmcnt(0)

    ds_write_b128 v42, v[4:7] offset:0
    s_waitcnt lgkmcnt(0)
    ds_read_b128 v[8:11], v42 offset:0
    s_waitcnt lgkmcnt(0)

    v_mfma_f32_16x16x32_fp8 a[0:3], v[0:1], v[8:9], a[0:3]
    v_mfma_f32_16x16x32_fp8 a[4:7], v[2:3], v[10:11], a[4:7]
    v_add_f32 v12, v8, v9
    s_sub_u32 s10, s10, 1
    ; @hsim_branch loop=4 stride=512
    s_cbranch_scc1 .L_k_inner

    ; Expert-level activation branch (SiLU fast-path vs gated-residual path via explicit 64-bit mask)
    s_bitcmp1_b32 s11, 0
    ; @hsim_branch mask=0xAAAAAAAAAAAAAAAA
    s_cbranch_scc1 .L_silu_fast

.L_gated_residual:
    v_exp_f32 v14, v12
    v_rcp_f32 v15, v14
    v_mul_f32 v16, v12, v15
    ; @hsim_addr stream=B lines=2
    buffer_load_dwordx2 v[18:19], v41, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    v_add_f32 v16, v16, v18
    s_branch .L_epilogue_merge

.L_silu_fast:
    v_exp_f32 v14, v12
    v_mul_f32 v16, v12, v14

.L_epilogue_merge:
    ; @hsim_addr stream=C lines=2
    buffer_store_dwordx2 v[16:17], v43, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
    s_sub_u32 s12, s12, 1
    ; @hsim_branch loop=3 stride=4096
    s_cbranch_scc1 .L_expert_outer

.L_early_exit:
    s_endpgm
