# HeteroSim-GPU Scale-Up IO 统一基线、验证与 DSE 报告

> 生成时间：`2026-12-21T05:55:12.227504+00:00`  
> 数据状态：`status = uncalibrated_estimate`（机器数据：`modules/kernel_isa/config/io_validation_and_dse.json`）  
> **边界声明**：在未导入目标平台真实 B1–B7 微基准前（见 [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md)），本报告仅用于**相对加速比、瓶颈排序与方向性趋势验证**，不承诺真机绝对微秒精度。

---

## Part I · M0 推理镜像通信栈、DWARF 解包与 S1→S3 核对基线

- **镜像**：`lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915`（Digest: `lmsysorg/sglang-rocm@sha256:567ced20e39ddb931d3d49a5a4fe9819e854ea6a7d1433b19d279d978be50121`）
- **源码提交**：`sglang=832ec39cc0` / `aiter=4ad998328` / `mori=879983bd`
- **FlyDSL MI355X EP8 调优表**：`41` dispatch + `45` combine 规则（缓存于 `modules/kernel_isa/config/io_image_ground_truth.json`）
- **离线 `hipcc -g` DWARF 解包**：`unbundled_elf=True` · `.debug_*` 段数 **`10`** · `DW_TAG_inlined_subroutine=True` · `my_put_signal=True` · `libmori_cco.so=True`
- **AITER `all_reduce.co`**：`763` 条 ISA，`s_load_dwordx2=17`，`load=8`，`store=8`，`atomic=16`，`valu_add_reduce=77`，指针形态 `['pointer_table', 'srd_buffer_desc']`
- **MORI EPv2 DWARF 内联锚点**：`8` 个锚点，一致率 **`100.0%`**，未归类访存 `0`
- **SGLang `moriep.py` 审计**：激活 `EPv1_shmem`，内核 `['AsyncLL', 'InterNodeV1', 'InterNodeV1LL', 'IntraNode']`，MORI EPv2 Combine **`p2p_read_gather`**（`ep_intranode_kernel.hpp:399-400 (EpPeer<T>(win, destPe, args.offOutTok))`）

| 组件 | 形态 | 涉及通信 | 提取方式 | 置信度 |
| :--- | :--- | :---: | :--- | :---: |
| MORI-EP (EPv1 / EPv2) | source + .so (build/src/ops) | 是 | source API + hipcc -g offline / HSACO metadata | high |
| MORI-CCO | source + .so (with DWARF) | 是 | source API + DWARF/HSACO metadata | high |
| ROCm DeepEP | absent | 否 | N/A (not present in image) | high |
| AITER MegaMoE (FlyDSL) | Python/FlyDSL JIT source + tuning JSON | 是 | FlyDSL source + tuning config + persistent-kernel HTR primitives | medium |
| AITER Custom All-Reduce | source (.cu) + precompiled .co + JIT .so | 是 | HSACO NT_AMDGPU_METADATA + source + ISA CFG | high |

| 仓内 AITER 通信 `.co` | DWARF | 主 Kernel | VGPR | SGPR | LDS (B) | 指针形态 | Kernarg 角色 |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- | :--- |
| `all_reduce.co` | ❌ | `allreduce_kernel_func` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, scalar:5, symmetric_heap:1 |
| `allreduce_rmsnorm_N8192.co` | ❌ | `allreduce_rmsnorm_N8192_kernel` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, local_buffer:4, scalar:6, symmetric_heap:1 |
| `allreduce_rmsnorm_qnt_N8192.co` | ❌ | `allreduce_rmsnorm_qnt_N8192_kernel` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, local_buffer:4, scalar:6, symmetric_heap:1 |
| `gfx942_allreduce_layernorm_N8192.co` | ❌ | `allreduce_layernorm_N8192_kernel` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, local_buffer:4, scalar:6, symmetric_heap:1 |

---

## Part II · M5/M6 C++ 微架构 10 项验证（10/10 PASS）与标定敏感性

| ID | 验证项 | 状态 | 实测输出 |
| :--- | :--- | :---: | :--- |
| `zero_io_limit` | Extreme Limit (--zero-io-limit 1) | **PASS** | `base=15852 cyc (remote=1728) vs zero_io=6888 cyc (fab_stall=0, fab_q=0)` |
| `peer_to_local_ablation` | Peer-to-Local Ablation (--force-peer-local 1) | **PASS** | `peer=15852 cyc (remote=1728) vs local=7928 cyc (remote=0)` |
| `fence_write_through_vs_release` | Write-Through WG Fence vs Agent Release Fence (Dirty L2 WB) | **PASS** | `wt=23696 cyc (wb=0) vs rel=26345 cyc (wb=132, fence_stall=5837)` |
| `causal_sync_and_persistent_claims` | Causal Signal Delivery & Persistent Ticket/Tile Claims | **PASS** | `waits=52 wakes=52 timeouts=0 | tickets=64 tiles=160` |
| `megamoe_fused_vs_staged_real` | MegaMoE Fused vs MORI-EP Staged (Real C++ Execution) | **PASS** | `fused=23696 cyc (9.87 us) vs staged=55839 cyc (23.27 us) -> 2.36x` |
| `qos_vc_isolation_kv_bulk` | QoS VC Isolation Under Concurrent Bulk KV SDMA | **PASS** | `iso=169603 cyc (vc0_q=16080410) vs shared=173191 cyc (vc0_q=20034204)` |
| `nuna_4iod_vs_2iod_dispersion` | NUNA 4-IOD (MI300X) vs 2-IOD (MI355X) & Locality-Aware Hash | **PASS** | `MI300X_4IOD(cyc=109714, cross=384, hop=30720) vs MI355X_2IOD(cyc=123552, cross=256, hop=15360) vs loc_hash(cyc=106974, cross=0)` |
| `sdma_4stage_crossover_and_cmds` | SDMA 4-Stage Non-Copy Share, LSA->SDMA Crossover & BCST/ATOMIC | **PASS** | `4KB(LSA=9240 vs SDMA=10724, nc=63.5%) | 2MB(LSA=1676760 vs SDMA=132512, nc=3.5%) | bcst=4 atomic=4` |
| `routing_skew_and_eplb_real` | Routing Skew (Hot 4@75% vs Uniform) & EPLB Incast Drop | **PASS** | `incast hot=4.27x vs uni=1.08x | expert skew hot=30.69x -> eplb=12.87x` |
| `real_allreduce_co_ir_execution` | Real Container all_reduce.co Comm-IR Lowered & Executed | **PASS** | `all_reduce_co base=13031 cyc vs zero_io=7011 cyc | waits=0 wakes=0 timeouts=0` |

### SDMA 4 阶段拆分与真实 LSA→SDMA 交叉曲线（实测交叉点：`16384 B`）

| 消息大小 | SDMA cyc | LSA cyc | 胜出 | SDMA vs LSA | ctrl | sched | copy | sync | 非拷贝占比 |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 KB | 10724 | 9240 | **LSA** | 0.86× | 1200 | 7200 | 6888 | 3600 | 63.5% |
| 16 KB | 11300 | 18948 | **SDMA** | 1.68× | 1200 | 7200 | 9192 | 3600 | 56.6% |
| 64 KB | 13604 | 57780 | **SDMA** | 4.25× | 1200 | 7200 | 18408 | 3600 | 39.5% |
| 256 KB | 22820 | 213600 | **SDMA** | 9.36× | 1200 | 7200 | 55272 | 3600 | 17.8% |
| 1024 KB | 59684 | 840720 | **SDMA** | 14.09× | 1200 | 7200 | 202728 | 3600 | 5.6% |
| 2048 KB | 108836 | 1676760 | **SDMA** | 15.41× | 1200 | 7200 | 399336 | 3600 | 2.9% |

### NUNA B1 多 IOD × 端口哈希 × NPS 矩阵

| 硬件 | IOD | 端口哈希 | NPS | Cycles | Local | Cross | Hop cyc | P50 | P99 | Max | Dispersion |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cdna3_mi300x_xgmi` | 4 | `low_bits_baseline` | NPS1 | 109714 | 128 | 384 | 30720 | 1011 | 1083 | 1101 | 1.158× |
| `cdna3_mi300x_xgmi` | 4 | `low_bits_baseline` | NPS2 | 108334 | 256 | 256 | 15360 | 1011 | 1023 | 1053 | 1.107× |
| `cdna3_mi300x_xgmi` | 4 | `nuna_locality_aware` | NPS1 | 106974 | 512 | 0 | 0 | 951 | 965 | 993 | 1.044× |
| `cdna3_mi300x_xgmi` | 4 | `nuna_locality_aware` | NPS2 | 106974 | 512 | 0 | 0 | 951 | 965 | 993 | 1.044× |
| `cdna4_mi355x_xgmi` | 2 | `low_bits_baseline` | NPS1 | 123552 | 256 | 256 | 15360 | 1146 | 1166 | 1188 | 1.094× |
| `cdna4_mi355x_xgmi` | 2 | `low_bits_baseline` | NPS2 | 122232 | 512 | 0 | 0 | 1086 | 1108 | 1128 | 1.039× |
| `cdna4_mi355x_xgmi` | 2 | `nuna_locality_aware` | NPS1 | 122232 | 512 | 0 | 0 | 1086 | 1108 | 1128 | 1.039× |
| `cdna4_mi355x_xgmi` | 2 | `nuna_locality_aware` | NPS2 | 122232 | 512 | 0 | 0 | 1086 | 1108 | 1128 | 1.039× |

### 双 Batch 重叠 · 敏感性扫频（`all_invariants_hold=True`）· ASTRA-sim 3.0 对齐（ρ = `1.0`）

- **双 Batch 重叠**：顺序 `56524 cyc (23.55 µs)` → 重叠 `31405 cyc (13.09 µs)`（**`1.8×`**）
- **NUNA `hop_cyc` ∈ {30,60,120}**：30: 108358→106974 / 60: 109714→106974 / 120: 112594→106974
- **SDMA `doorbell_cyc` ∈ {900,1800,3600}**：900: 4KB 54.9% vs 2MB 2.1% / 1800: 4KB 63.5% vs 2MB 2.9% / 3600: 4KB 73.6% vs 2MB 4.6%
- **MegaMoE 融合**：write_through: 23696 vs 55839 (2.36×) / agent_release: 26345 vs 55839 (2.12×)

| Kernel 路径 | 传输 | `heterosim_cpu` µs | 解析 µs | ASTRA-sim 原语/rank | 字节/rank |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `custom_allreduce_1stage` | `lsa` | 6.61 | 12.7 | 4 | 688128 |
| `custom_allreduce_2stage` | `lsa` | 7.83 | 15.71 | 4 | 344064 |
| `aiter_megamoe_fused` | `lsa` | 9.87 | 391.39 | 4 | 9956557 |
| `mori_ep_staged` | `lsa` | 23.27 | 484.01 | 4 | 9956557 |
| `mori_ep_staged` | `sdma` | 50.72 | 487.48 | 5 | 9956557 |

---

## Part III · Scale-Up 架构设计空间探索（DSE）

### 1. 4 模型模板 × 3 拓扑矩阵

| 模型 | 阶段 | 硬件拓扑 | Fused cyc (µs) | Staged cyc (µs) | 融合加速比 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `deepseek-v3-r1` | decode (32) | `cdna3_mi300x_xgmi` | 20754 (9.88) | 54433 (25.92) | **2.62×** |
| `deepseek-v3-r1` | decode (32) | `cdna4_mi355x_xgmi` | 23696 (9.87) | 55839 (23.27) | **2.36×** |
| `deepseek-v3-r1` | decode (32) | `scaleup_nvlink_switch` | 52475 (21.86) | 76766 (31.99) | **1.46×** |
| `deepseek-v3-r1` | prefill (512) | `cdna3_mi300x_xgmi` | 28641 (13.64) | 66689 (31.76) | **2.33×** |
| `deepseek-v3-r1` | prefill (512) | `cdna4_mi355x_xgmi` | 32541 (13.56) | 70107 (29.21) | **2.15×** |
| `deepseek-v3-r1` | prefill (512) | `scaleup_nvlink_switch` | 52501 (21.88) | 96199 (40.08) | **1.83×** |
| `deepseek-v4-flash` | decode (32) | `cdna3_mi300x_xgmi` | 20754 (9.88) | 54433 (25.92) | **2.62×** |
| `deepseek-v4-flash` | decode (32) | `cdna4_mi355x_xgmi` | 23696 (9.87) | 55839 (23.27) | **2.36×** |
| `deepseek-v4-flash` | decode (32) | `scaleup_nvlink_switch` | 52475 (21.86) | 76766 (31.99) | **1.46×** |
| `deepseek-v4-flash` | prefill (512) | `cdna3_mi300x_xgmi` | 28641 (13.64) | 66689 (31.76) | **2.33×** |
| `deepseek-v4-flash` | prefill (512) | `cdna4_mi355x_xgmi` | 32541 (13.56) | 70107 (29.21) | **2.15×** |
| `deepseek-v4-flash` | prefill (512) | `scaleup_nvlink_switch` | 52501 (21.88) | 96199 (40.08) | **1.83×** |
| `kimi-k2.5` | decode (32) | `cdna3_mi300x_xgmi` | 20754 (9.88) | 54433 (25.92) | **2.62×** |
| `kimi-k2.5` | decode (32) | `cdna4_mi355x_xgmi` | 23696 (9.87) | 55839 (23.27) | **2.36×** |
| `kimi-k2.5` | decode (32) | `scaleup_nvlink_switch` | 52475 (21.86) | 76766 (31.99) | **1.46×** |
| `kimi-k2.5` | prefill (512) | `cdna3_mi300x_xgmi` | 28641 (13.64) | 66689 (31.76) | **2.33×** |
| `kimi-k2.5` | prefill (512) | `cdna4_mi355x_xgmi` | 32541 (13.56) | 70107 (29.21) | **2.15×** |
| `kimi-k2.5` | prefill (512) | `scaleup_nvlink_switch` | 52501 (21.88) | 96199 (40.08) | **1.83×** |
| `qwen3-235b` | decode (32) | `cdna3_mi300x_xgmi` | 20722 (9.87) | 54005 (25.72) | **2.61×** |
| `qwen3-235b` | decode (32) | `cdna4_mi355x_xgmi` | 23664 (9.86) | 55839 (23.27) | **2.36×** |
| `qwen3-235b` | decode (32) | `scaleup_nvlink_switch` | 52443 (21.85) | 76766 (31.99) | **1.46×** |
| `qwen3-235b` | prefill (512) | `cdna3_mi300x_xgmi` | 28545 (13.59) | 59165 (28.17) | **2.07×** |
| `qwen3-235b` | prefill (512) | `cdna4_mi355x_xgmi` | 32445 (13.52) | 61495 (25.62) | **1.9×** |
| `qwen3-235b` | prefill (512) | `scaleup_nvlink_switch` | 52469 (21.86) | 83654 (34.86) | **1.59×** |

### 2. 链路带宽 / 单向延迟敏感性扫描

| 类型 | 阶段 | 硬件拓扑 | 倍率 | Cycles | Wall µs |
| :--- | :--- | :--- | ---: | ---: | ---: |
| BW | decode | `cdna4_mi355x_xgmi` | 0.5× | 23720 | 9.88 |
| BW | decode | `cdna4_mi355x_xgmi` | 1.0× | 23696 | 9.87 |
| BW | decode | `cdna4_mi355x_xgmi` | 1.5× | 23692 | 9.87 |
| BW | decode | `scaleup_nvlink_switch` | 0.5× | 52475 | 21.86 |
| BW | decode | `scaleup_nvlink_switch` | 1.0× | 52475 | 21.86 |
| BW | decode | `scaleup_nvlink_switch` | 1.5× | 52475 | 21.86 |
| BW | prefill | `cdna4_mi355x_xgmi` | 0.5× | 32629 | 13.6 |
| BW | prefill | `cdna4_mi355x_xgmi` | 1.0× | 32541 | 13.56 |
| BW | prefill | `cdna4_mi355x_xgmi` | 1.5× | 32525 | 13.55 |
| BW | prefill | `scaleup_nvlink_switch` | 0.5× | 52501 | 21.88 |
| BW | prefill | `scaleup_nvlink_switch` | 1.0× | 52501 | 21.88 |
| BW | prefill | `scaleup_nvlink_switch` | 1.5× | 52501 | 21.88 |
| LAT | decode | `cdna4_mi355x_xgmi` | 0.5× | 21536 | 8.97 |
| LAT | decode | `cdna4_mi355x_xgmi` | 1.0× | 23696 | 9.87 |
| LAT | decode | `cdna4_mi355x_xgmi` | 2.0× | 30920 | 12.88 |
| LAT | decode | `scaleup_nvlink_switch` | 0.5× | 31523 | 13.13 |
| LAT | decode | `scaleup_nvlink_switch` | 1.0× | 52475 | 21.86 |
| LAT | decode | `scaleup_nvlink_switch` | 2.0× | 97731 | 40.72 |
| LAT | prefill | `cdna4_mi355x_xgmi` | 0.5× | 29301 | 12.21 |
| LAT | prefill | `cdna4_mi355x_xgmi` | 1.0× | 32541 | 13.56 |
| LAT | prefill | `cdna4_mi355x_xgmi` | 2.0× | 43167 | 17.99 |
| LAT | prefill | `scaleup_nvlink_switch` | 0.5× | 31548 | 13.14 |
| LAT | prefill | `scaleup_nvlink_switch` | 1.0× | 52501 | 21.88 |
| LAT | prefill | `scaleup_nvlink_switch` | 2.0× | 97781 | 40.74 |

### 3. MegaMoE 融合 vs MORI-EP 分阶段热力图（MI355X）

| tokens/rank | 阶段 | 路由分布 | Rank Incast | Fused cyc | Staged cyc | 加速比 |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 8 | decode | `uniform` | 1.12× | 27206 | 59035 | **2.17×** |
| 8 | decode | `zipf` | 2.91× | 23696 | 55839 | **2.36×** |
| 8 | decode | `hot_experts` | 2.45× | 23696 | 55839 | **2.36×** |
| 8 | decode | `hot_experts_eplb` | 1.28× | 29400 | 61743 | **2.1×** |
| 32 | decode | `uniform` | 1.04× | 27197 | 58543 | **2.15×** |
| 32 | decode | `zipf` | 2.96× | 23696 | 55839 | **2.36×** |
| 32 | decode | `hot_experts` | 2.44× | 23696 | 55839 | **2.36×** |
| 32 | decode | `hot_experts_eplb` | 1.23× | 27197 | 61743 | **2.27×** |
| 128 | prefill | `uniform` | 1.03× | 29076 | 64695 | **2.23×** |
| 128 | prefill | `zipf` | 2.99× | 27197 | 58791 | **2.16×** |
| 128 | prefill | `hot_experts` | 2.42× | 27197 | 58791 | **2.16×** |
| 128 | prefill | `hot_experts_eplb` | 1.2× | 32546 | 64447 | **1.98×** |
| 512 | prefill | `uniform` | 1.02× | 37922 | 75763 | **2.0×** |
| 512 | prefill | `zipf` | 2.97× | 32541 | 70107 | **2.15×** |
| 512 | prefill | `hot_experts` | 2.43× | 32541 | 70107 | **2.15×** |
| 512 | prefill | `hot_experts_eplb` | 1.21× | 43334 | 78715 | **1.82×** |
| 2048 | prefill | `uniform` | 1.02× | 40156 | 78715 | **1.96×** |
| 2048 | prefill | `zipf` | 2.97× | 34776 | 78715 | **2.26×** |
| 2048 | prefill | `hot_experts` | 2.43× | 34776 | 78715 | **2.26×** |
| 2048 | prefill | `hot_experts_eplb` | 1.21× | 43995 | 78715 | **1.79×** |

### 4. Decode EP + 后台大块 KV 混跑 QoS 隔离边界

| 硬件拓扑 | 后台 KV GB/s | Shared cyc | Isolated cyc | Shared VC0 排队 | Isolated VC0 排队 | 降幅 | Shared P99 | Isolated P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cdna4_mi355x_xgmi` | 0 | 18559 | 18559 | 86368 | 86368 | **0.0%** | 2369 | 2369 |
| `cdna4_mi355x_xgmi` | 100 | 57771 | 54371 | 5282876 | 3869210 | **26.8%** | 42212 | 38702 |
| `cdna4_mi355x_xgmi` | 200 | 96171 | 92803 | 10198596 | 7939610 | **22.1%** | 80612 | 77102 |
| `cdna4_mi355x_xgmi` | 400 | 173191 | 169603 | 20034204 | 16080410 | **19.7%** | 157412 | 153902 |
| `cdna4_mi355x_xgmi` | 600 | 249771 | 246371 | 29859396 | 24221210 | **18.9%** | 234212 | 230702 |
| `scaleup_nvlink_switch` | 0 | 20851 | 20851 | 20682 | 20682 | **0.0%** | 3655 | 3655 |
| `scaleup_nvlink_switch` | 100 | 29243 | 29115 | 1094258 | 1078020 | **1.5%** | 12042 | 11915 |
| `scaleup_nvlink_switch` | 200 | 35383 | 35127 | 1880178 | 1847712 | **1.7%** | 18182 | 17928 |
| `scaleup_nvlink_switch` | 400 | 47663 | 47155 | 3452028 | 3386994 | **1.9%** | 30462 | 29954 |
| `scaleup_nvlink_switch` | 600 | 59943 | 59568 | 5023858 | 4926370 | **1.9%** | 42742 | 41980 |

### 5. 核心架构决策结论

1. **融合收益全范围稳健**：在 4 个模型模板及 8–2048 tokens/rank 下，动态缩放的 Persistent MegaMoE 相比分阶段 MORI-EP 均保持显著加速。
2. **单向延迟主导短消息关键路径**：融合 kernel 对单向延迟缩放（`0.5× → 2.0×`）高度敏感，decode 阶段需优先压低单跳延迟。
3. **QoS VC 隔离保护尾延迟**：后台 Bulk KV `100–600 GB/s` 下，xGMI Mesh 上 VC 隔离将 VC0 排队压降约 **19%–27%**。
4. **NUNA 优化随 IOD 数放大**：4-IOD 封装下 `locality_aware` 端口哈希与 `NPS2` 对跨 IOD 跳数、P99 与端到端周期改善远高于 2-IOD。
