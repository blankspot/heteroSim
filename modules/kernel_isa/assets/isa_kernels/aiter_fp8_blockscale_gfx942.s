; Real AMD CDNA3 (gfx942, MI300X) AMDGPU ISA — AITER FP8-Blockscale (1x128 / 128x128) GEMM
; Uses direct buffer_load_to_lds + v_mfma_f32_16x16x32_fp8_fp8 + blockscale v_mul_f32
.amdhsa_next_free_vgpr 128
.amdhsa_accum_offset 64
.amdhsa_group_segment_fixed_size 49152

aiter_fp8_blockscale_gfx942:
    ; @hsim_addr stream=W lines=8
    buffer_load_dwordx4 v[0:3], v40, s[0:3], 0 offen lds
    ; @hsim_addr stream=A lines=4
    buffer_load_dwordx2 v[4:5], v41, s[4:7], 0 offen lds
    s_waitcnt vmcnt(0)
    s_barrier

    ; @hsim_loop 56 1024
.L_k_fp8:
    ; @hsim_addr stream=W lines=8
    buffer_load_dwordx4 v[0:3], v40, s[0:3], 1024 offen lds
    ; @hsim_addr stream=A lines=4
    buffer_load_dwordx2 v[4:5], v41, s[4:7], 512 offen lds
    ds_read_b128 v[10:13], v42 offset:0
    ds_read_b128 v[14:17], v43 offset:0
    s_waitcnt lgkmcnt(0)

    ; 2x native CDNA3 FP8 MFMA (K=64 total per K-block)
    v_mfma_f32_16x16x32_fp8_fp8 a[0:3], v[10:11], v[14:15], a[0:3]
    v_mfma_f32_16x16x32_fp8_fp8 a[4:7], v[12:13], v[16:17], a[4:7]

    ; Blockwise FP8 scale accumulation (4 VALU ops per 128-K block)
    v_mul_f32 v20, v24, v25
    v_fma_f32 v21, v20, v26, v21
    v_fma_f32 v22, v20, v27, v22
    v_fma_f32 v23, v20, v28, v23

    s_waitcnt vmcnt(2)
    s_barrier
    ; @hsim_endloop
    s_cbranch_scc1 .L_k_fp8

    s_waitcnt vmcnt(0)
    ; @hsim_addr stream=C lines=4
    global_store_dwordx2 v[44:45], v[21:22], off
    s_waitcnt vmcnt(0)
    s_endpgm
