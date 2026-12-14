; Real AMD CDNA4 (gfx950, MI355X) AMDGPU ISA — Native MXFP4 GEMM1
; Uses hardware v_mfma_f32_16x16x64_f8f6f4 (0 VALU decode, K=64 per MFMA!)
.amdhsa_next_free_vgpr 128
.amdhsa_accum_offset 64
.amdhsa_group_segment_fixed_size 32768

aiter_mxfp4_native_gfx950:
    ; @hsim_addr stream=W lines=9
    buffer_load_dwordx4 v[0:3], v40, s[0:3], 0 offen nt
    ; @hsim_addr stream=A lines=4
    buffer_load_dwordx4 v[4:7], v41, s[4:7], 0 offen
    s_waitcnt vmcnt(0)

    ; @hsim_loop 56 1024
.L_k_loop_fp4:
    ; @hsim_addr stream=W lines=9
    buffer_load_dwordx4 v[8:11], v40, s[0:3], 1024 offen nt
    ; @hsim_addr stream=A lines=4
    buffer_load_dwordx4 v[12:15], v41, s[4:7], 256 offen
    s_waitcnt vmcnt(2)

    ds_read_b128 v[16:19], v42 offset:0
    s_waitcnt lgkmcnt(0)

    ; Native CDNA4 hardware MXFP4 MFMA (K=64, 16 cycles, 2048 FLOPs/clk/SIMD)
    v_mfma_f32_16x16x64_f8f6f4 a[0:3], v[16:19], v[0:3], a[0:3]
    s_add_u32 s10, s10, 1
    ; @hsim_endloop
    s_cbranch_scc1 .L_k_loop_fp4

    s_waitcnt vmcnt(0)
    v_accvgpr_read_b32 v20, a0
    v_exp_f32 v21, v20
    v_rcp_f32 v22, v21
    v_mul_f32 v23, v20, v22
    ; @hsim_addr stream=C lines=4
    global_store_dwordx2 v[44:45], v[22:23], off
    s_waitcnt vmcnt(0)
    s_endpgm
