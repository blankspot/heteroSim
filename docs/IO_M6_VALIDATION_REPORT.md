# HeteroSim-GPU IO 增强方案（v0.2）M5/M6 综合验证报告

> 生成时间：2026-12-21T05:39:33.428577+00:00  
> 数据状态：`status = uncalibrated_estimate`（全部由真实 C++ `heterosim_cpu` 与本地推理镜像静态提取生成）  
> **边界声明**：在未导入目标平台真实 B1–B7 微基准前，本报告仅验证**相对加速比、瓶颈排序与方向性趋势**，不承诺真机绝对微秒精度。

## 1. C++ 微架构 10 项机制验证（10/10 PASS）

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

## 2. 真实推理镜像 S1→S3 提取与 §3.5 核对结果

- **镜像**：`lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915`
- **源码提交**：`sglang=832ec39cc0` / `aiter=4ad998328` / `mori=879983bd`
- **AITER `all_reduce.co`**：共 `763` 条 ISA，`s_load_dwordx2=17`，`buffer/global_load=8`，`store=8`，`atomic=16`，`valu_add_reduce=77`；指针形态 `['pointer_table', 'srd_buffer_desc']`。
- **MORI EPv2 `-g` DWARF 内联锚点**：提取 `8` 个锚点，与纯 ISA 交叉校验一致率 **`100.0%`**，未归类访存 `0`。
- **SGLang `moriep.py` 审计**：激活代际 `EPv1_shmem`，内核类型 `['AsyncLL', 'InterNodeV1', 'InterNodeV1LL', 'IntraNode']`，MORI EPv2 Combine 模式 **`p2p_read_gather`**（`ep_intranode_kernel.hpp:399-400 (EpPeer<T>(win, destPe, args.offOutTok))`）。

## 3. M5 SDMA 4 阶段延迟拆分与真实 LSA→SDMA 交叉曲线（4 KB – 2 MB）

- 实测交叉点：**`16384 B`**

| 消息大小 | SDMA cyc | LSA cyc | 胜出 | SDMA vs LSA | ctrl | sched | copy | sync | 非拷贝占比 |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 KB | 10724 | 9240 | **LSA** | 0.86× | 1200 | 7200 | 6888 | 3600 | 63.5% |
| 16 KB | 11300 | 18948 | **SDMA** | 1.68× | 1200 | 7200 | 9192 | 3600 | 56.6% |
| 64 KB | 13604 | 57780 | **SDMA** | 4.25× | 1200 | 7200 | 18408 | 3600 | 39.5% |
| 256 KB | 22820 | 213600 | **SDMA** | 9.36× | 1200 | 7200 | 55272 | 3600 | 17.8% |
| 1024 KB | 59684 | 840720 | **SDMA** | 14.09× | 1200 | 7200 | 202728 | 3600 | 5.6% |
| 2048 KB | 108836 | 1676760 | **SDMA** | 15.41× | 1200 | 7200 | 399336 | 3600 | 2.9% |

## 4. M5 NUNA 多 IOD × 端口哈希 × NPS 矩阵

| 硬件 | IOD | 端口哈希 | NPS | Cycles | Local IOD | Cross IOD | Hop cyc | P50 | P99 | Max | Dispersion |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cdna3_mi300x_xgmi` | 4 | `low_bits_baseline` | NPS1 | 109714 | 128 | 384 | 30720 | 1011 | 1083 | 1101 | 1.158× |
| `cdna3_mi300x_xgmi` | 4 | `low_bits_baseline` | NPS2 | 108334 | 256 | 256 | 15360 | 1011 | 1023 | 1053 | 1.107× |
| `cdna3_mi300x_xgmi` | 4 | `nuna_locality_aware` | NPS1 | 106974 | 512 | 0 | 0 | 951 | 965 | 993 | 1.044× |
| `cdna3_mi300x_xgmi` | 4 | `nuna_locality_aware` | NPS2 | 106974 | 512 | 0 | 0 | 951 | 965 | 993 | 1.044× |
| `cdna4_mi355x_xgmi` | 2 | `low_bits_baseline` | NPS1 | 123552 | 256 | 256 | 15360 | 1146 | 1166 | 1188 | 1.094× |
| `cdna4_mi355x_xgmi` | 2 | `low_bits_baseline` | NPS2 | 122232 | 512 | 0 | 0 | 1086 | 1108 | 1128 | 1.039× |
| `cdna4_mi355x_xgmi` | 2 | `nuna_locality_aware` | NPS1 | 122232 | 512 | 0 | 0 | 1086 | 1108 | 1128 | 1.039× |
| `cdna4_mi355x_xgmi` | 2 | `nuna_locality_aware` | NPS2 | 122232 | 512 | 0 | 0 | 1086 | 1108 | 1128 | 1.039× |

## 5. M5 双 Batch 重叠（GEMM A + SDMA EP B）

- 顺序执行：`56524 cyc`（`23.55 µs`）
- 双 Batch 重叠：`31405 cyc`（`13.09 µs`）
- 实测加速比：**`1.8×`**

## 6. M6 不确定参数敏感性扫描（全范围不变量通过：`True`）

### 6.1 `nuna_hop_cyc` ∈ {30, 60, 120}

| hop_cyc | low_bits cyc | locality_aware cyc | locality 不差于基线 |
| ---: | ---: | ---: | :---: |
| 30 | 108358 | 106974 | PASS |
| 60 | 109714 | 106974 | PASS |
| 120 | 112594 | 106974 | PASS |

### 6.2 `sdma_doorbell_cyc` ∈ {900, 1800, 3600}

| doorbell_cyc | 4KB 非拷贝占比 | 2MB 非拷贝占比 | 趋势成立 |
| ---: | ---: | ---: | :---: |
| 900 | 54.9% | 2.1% | PASS |
| 1800 | 63.5% | 2.9% | PASS |
| 3600 | 73.6% | 4.6% | PASS |

### 6.3 MegaMoE 融合 vs 分阶段（Write-Through / Agent Release）

| 同步模式 | Fused cyc | Staged cyc | 加速比 | Fused 更优 |
| :--- | ---: | ---: | ---: | :---: |
| `write_through` | 23696 | 55839 | 2.36× | PASS |
| `agent_release` | 26345 | 55839 | 2.12× | PASS |

## 7. M6 ASTRA-sim 3.0 原语对齐与定性交叉校验（Spearman ρ = `1.0`）

| Kernel 路径 | 传输 | `heterosim_cpu` µs | 解析模型 µs | ASTRA-sim 原语数/rank | 字节/rank |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `custom_allreduce_1stage` | `lsa` | 6.61 | 12.7 | 4 | 688128 |
| `custom_allreduce_2stage` | `lsa` | 7.83 | 15.71 | 4 | 344064 |
| `aiter_megamoe_fused` | `lsa` | 9.87 | 391.39 | 4 | 9956557 |
| `mori_ep_staged` | `lsa` | 23.27 | 484.01 | 4 | 9956557 |
| `mori_ep_staged` | `sdma` | 50.72 | 487.48 | 5 | 9956557 |
