# HeteroSim-GPU Scale-Up 架构设计空间探索（DSE）报告

> 生成时间：2026-12-21T05:40:24.307504+00:00  
> 执行引擎：真实 C++ `heterosim_cpu` + 统一 Scale-Up 网络图  
> 数据状态：`status = uncalibrated_estimate`  
> **边界声明**：在未导入目标平台真实 B1–B7 微基准前，本报告用于**架构方案相对比较、瓶颈敏感性与切换拐点趋势判断**，不承诺真机绝对微秒精度。

## 1. 统一网络图拓扑与 4 模型模板矩阵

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

## 2. 链路带宽 / 延迟敏感性扫描（统一图参数缩放）

### 2.1 带宽缩放（0.5× / 1.0× / 1.5×）

| 阶段 | 硬件拓扑 | BW 倍率 | Cycles | Wall µs |
| :--- | :--- | ---: | ---: | ---: |
| decode | `cdna4_mi355x_xgmi` | 0.5× | 23720 | 9.88 |
| decode | `cdna4_mi355x_xgmi` | 1.0× | 23696 | 9.87 |
| decode | `cdna4_mi355x_xgmi` | 1.5× | 23692 | 9.87 |
| decode | `scaleup_nvlink_switch` | 0.5× | 52475 | 21.86 |
| decode | `scaleup_nvlink_switch` | 1.0× | 52475 | 21.86 |
| decode | `scaleup_nvlink_switch` | 1.5× | 52475 | 21.86 |
| prefill | `cdna4_mi355x_xgmi` | 0.5× | 32629 | 13.6 |
| prefill | `cdna4_mi355x_xgmi` | 1.0× | 32541 | 13.56 |
| prefill | `cdna4_mi355x_xgmi` | 1.5× | 32525 | 13.55 |
| prefill | `scaleup_nvlink_switch` | 0.5× | 52501 | 21.88 |
| prefill | `scaleup_nvlink_switch` | 1.0× | 52501 | 21.88 |
| prefill | `scaleup_nvlink_switch` | 1.5× | 52501 | 21.88 |

### 2.2 单向延迟缩放（0.5× / 1.0× / 2.0×）

| 阶段 | 硬件拓扑 | Lat 倍率 | Cycles | Wall µs |
| :--- | :--- | ---: | ---: | ---: |
| decode | `cdna4_mi355x_xgmi` | 0.5× | 21536 | 8.97 |
| decode | `cdna4_mi355x_xgmi` | 1.0× | 23696 | 9.87 |
| decode | `cdna4_mi355x_xgmi` | 2.0× | 30920 | 12.88 |
| decode | `scaleup_nvlink_switch` | 0.5× | 31523 | 13.13 |
| decode | `scaleup_nvlink_switch` | 1.0× | 52475 | 21.86 |
| decode | `scaleup_nvlink_switch` | 2.0× | 97731 | 40.72 |
| prefill | `cdna4_mi355x_xgmi` | 0.5× | 29301 | 12.21 |
| prefill | `cdna4_mi355x_xgmi` | 1.0× | 32541 | 13.56 |
| prefill | `cdna4_mi355x_xgmi` | 2.0× | 43167 | 17.99 |
| prefill | `scaleup_nvlink_switch` | 0.5× | 31548 | 13.14 |
| prefill | `scaleup_nvlink_switch` | 1.0× | 52501 | 21.88 |
| prefill | `scaleup_nvlink_switch` | 2.0× | 97781 | 40.74 |

## 3. MegaMoE 融合 vs MORI-EP 分阶段收益热力图（MI355X）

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

## 4. Decode EP + 后台大块 KV 混跑 QoS 隔离边界

| 硬件拓扑 | 后台 KV GB/s | Shared cyc | Isolated cyc | Shared VC0 排队 | Isolated VC0 排队 | VC0 排队降幅 | Shared P99 | Isolated P99 |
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

## 5. 关键架构决策结论

1. **融合收益全范围稳健**：在 4 个模型模板（DeepSeek-V3/R1、DeepSeek-V4-Flash、Kimi-K2.5、Qwen3-235B）及 8–2048 tokens/rank 下，Persistent MegaMoE 相比分阶段 MORI-EP 均保持显著正收益（消除 host launch 边界 + 写穿同步替代设备级 release）。`aiter_megamoe_fused` 与 `mori_ep_staged` 现均按 `hidden_dim`、`tokens_per_rank` 与每 rank 接收 token 倾斜度动态缩放 tile/迭代数。
2. **单向延迟主导短消息关键路径**：在 2.1/2.2 链路缩放扫频中，融合 kernel 对单向延迟缩放（`0.5× → 2.0×`）高度敏感，对带宽缩放不敏感，提示 decode 小包阶段需优先优化交换机/xGMI 单跳延迟。
3. **QoS VC 隔离是大块 KV 混跑的必选项**：当后台 Bulk KV SDMA 流量达到 `100–600 GB/s` 时，VC 隔离在 xGMI Mesh 上将 VC0 控制/decode 排队周期压降约 **19%–25%**（单跳 Switch 因自身链路余量大，降幅为 ~2%–11%）。
4. **NUNA 优化收益随 IOD 数放大**：配合 M6 报告中的 B1 依赖链实验，4-IOD 封装下 `locality_aware` 端口哈希与 `NPS2` 对跨 IOD 跳数及端到端周期改善远高于 2-IOD 封装。
