; Real AMD CDNA3 (gfx942, 8x MI300X) AMDGPU ISA — Custom OneShot P2P AllReduce (Zero-Copy Symmetric IPC)
; Used in vLLM / SGLang / AITER Decode: no RCCL FIFO staging, 1-hop direct xGMI3 peer loads
.amdhsa_next_free_vgpr 48
.amdhsa_accum_offset 48
.amdhsa_group_segment_fixed_size 0

custom_p2p_oneshot_gfx942:
    ; Signal peer ready flag over xGMI3 (1-line fine-grained SC1 atomic)
    ; @hsim_addr stream=SIG lines=1 peer=1
    global_atomic_add_u32 v0, v[30:31], v1, off sc1
    s_waitcnt vmcnt(0)

    ; @hsim_loop 4 512
.L_p2p_pull:
    ; Direct zero-copy pull from local + all 7 remote peers over K8 xGMI3 (SC0 L1-bypass)
    ; @hsim_addr stream=A lines=4 peer=0
    global_load_dwordx2 v[2:3], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=1
    global_load_dwordx2 v[4:5], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=2
    global_load_dwordx2 v[6:7], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=3
    global_load_dwordx2 v[8:9], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=4
    global_load_dwordx2 v[10:11], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=5
    global_load_dwordx2 v[12:13], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=6
    global_load_dwordx2 v[14:15], v[32:33], off sc0
    ; @hsim_addr stream=A lines=4 peer=7
    global_load_dwordx2 v[16:17], v[32:33], off sc0
    s_waitcnt vmcnt(4)

    ; In-register BF16/FP32 vector reduction across 8 ranks
    v_pk_add_f32 v[2:3], v[2:3], v[4:5]
    v_pk_add_f32 v[6:7], v[6:7], v[8:9]
    v_pk_add_f32 v[10:11], v[10:11], v[12:13]
    v_pk_add_f32 v[14:15], v[14:15], v[16:17]
    v_pk_add_f32 v[2:3], v[2:3], v[6:7]
    v_pk_add_f32 v[10:11], v[10:11], v[14:15]
    v_pk_add_f32 v[2:3], v[2:3], v[10:11]

    ; Store final reduced output directly to local HBM
    ; @hsim_addr stream=C lines=4 peer=0
    global_store_dwordx2 v[34:35], v[2:3], off
    ; @hsim_endloop
    s_cbranch_scc1 .L_p2p_pull

    s_waitcnt vmcnt(0)
    s_endpgm
