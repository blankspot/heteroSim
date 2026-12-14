; Real AMD CDNA3 (gfx942, MI300X) AMDGPU ISA — AITER #5583 `moe_2stage_a16wmix` MXFP4 GEMM1
; Uses v_perm_b32 byte-LUT decode (38 VALU / K32 step) + 2x v_mfma_f32_16x16x16_bf16
.amdhsa_next_free_vgpr 128
.amdhsa_accum_offset 64
.amdhsa_group_segment_fixed_size 32768

aiter_mxfp4_lut5583_gfx942:
    ; Double-buffered prologue prefetch
    ; @hsim_addr stream=W lines=5
    buffer_load_dwordx4 v[0:3], v40, s[0:3], 0 offen nt
    ; @hsim_addr stream=A lines=2
    buffer_load_dwordx2 v[4:5], v41, s[4:7], 0 offen
    s_waitcnt vmcnt(0)

    ; @hsim_loop 112 512
.L_k_loop:
    ; Prefetch next K32 weight (MXFP4 + e8m0 scale) & BF16 activation tile
    ; @hsim_addr stream=W lines=5
    buffer_load_dwordx4 v[6:9], v40, s[0:3], 512 offen nt
    ; @hsim_addr stream=A lines=2
    buffer_load_dwordx2 v[10:11], v41, s[4:7], 128 offen
    s_waitcnt vmcnt(2)

    ; Load shared BF16 activation tile from LDS (128-bit phase groups)
    ds_read_b128 v[12:15], v42 offset:0
    s_waitcnt lgkmcnt(0)

    ; AITER #5583 v_perm_b32 byte-LUT MXFP4 -> BF16 decode (38 VALU ops, real RAW chains)
    v_and_b32 v16, v0, 0x0f0f0f0f
    v_lshrrev_b32 v17, 4, v0
    v_and_b32 v17, v17, 0x0f0f0f0f
    v_perm_b32 v18, v30, v31, v16
    v_perm_b32 v19, v30, v31, v17
    v_lshlrev_b32 v20, 8, v18
    v_and_b32 v21, v18, 0x00ff00ff
    v_mul_f32 v22, v20, v28
    v_mul_f32 v23, v21, v28
    v_and_b32 v16, v1, 0x0f0f0f0f
    v_lshrrev_b32 v17, 4, v1
    v_and_b32 v17, v17, 0x0f0f0f0f
    v_perm_b32 v18, v30, v31, v16
    v_perm_b32 v19, v30, v31, v17
    v_lshlrev_b32 v20, 8, v18
    v_and_b32 v21, v18, 0x00ff00ff
    v_mul_f32 v24, v20, v28
    v_mul_f32 v25, v21, v28
    v_and_b32 v16, v2, 0x0f0f0f0f
    v_lshrrev_b32 v17, 4, v2
    v_and_b32 v17, v17, 0x0f0f0f0f
    v_perm_b32 v18, v30, v31, v16
    v_perm_b32 v19, v30, v31, v17
    v_lshlrev_b32 v20, 8, v18
    v_and_b32 v21, v18, 0x00ff00ff
    v_mul_f32 v26, v20, v28
    v_mul_f32 v27, v21, v28
    v_and_b32 v16, v3, 0x0f0f0f0f
    v_lshrrev_b32 v17, 4, v3
    v_and_b32 v17, v17, 0x0f0f0f0f
    v_perm_b32 v18, v30, v31, v16
    v_perm_b32 v19, v30, v31, v17
    v_lshlrev_b32 v20, 8, v18
    v_and_b32 v21, v18, 0x00ff00ff
    v_mul_f32 v22, v20, v28
    v_mul_f32 v23, v21, v28
    v_pack_b32_f16 v24, v22, v23
    v_pack_b32_f16 v25, v26, v27

    ; 2x v_mfma_f32_16x16x16_bf16 per K32 step (AGPR accumulation)
    v_mfma_f32_16x16x16_bf16 a[0:3], v[12:13], v[24:25], a[0:3]
    v_mfma_f32_16x16x16_bf16 a[0:3], v[14:15], v[22:23], a[0:3]
    s_add_u32 s10, s10, 1
    ; @hsim_endloop
    s_cbranch_scc1 .L_k_loop

    s_waitcnt vmcnt(0)
    ; Epilogue: AGPR->VGPR read + SiLU + BF16 store
    v_accvgpr_read_b32 v20, a0
    v_exp_f32 v21, v20
    v_rcp_f32 v22, v21
    v_mul_f32 v23, v20, v22
    ; @hsim_addr stream=C lines=4
    global_store_dwordx2 v[44:45], v[22:23], off
    s_waitcnt vmcnt(0)
    s_endpgm
