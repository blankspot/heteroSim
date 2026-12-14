# HeteroSim-GPU v2.9 全维度对齐回归报告

- 运行模式: `analytic`
- 总耗时: `2.38 s`
- 物理 Oracle 调用: `54353` 次

## 汇总状态

| 对齐维度 | 校验指标 | 趋势/烟雾测试 | 精度对齐门控 |
| :--- | :--- | :--- | :--- |
| Axis 0: 启动命令解析审计 | 7 份实测 Profile CLI/Env 提取与字段一致 | PASS | PASS |
| Axis 1: InferenceX DeepSeek-R1 | MI300X/MI355X 单调性 & MAPE<=25% (Inter=119.48%, Tot=64.97%) | PASS | FAIL |
| Axis 2: GLM-5.3 拓扑拐点 | DP8+EP8 vs TP=8 长/短上下文反转与符号一致 | PASS | PASS |
| Axis 3: QuickReduce 通信压缩 | INT3 > INT4 > NONE & 误差<=20% (INT4 MAPE=7.65%, INT3 MAPE=9.24%) | PASS | PASS |
| Axis 4: NEXTN MTP 投机解码 | 3200/800 加速比落入实测 1.2x-2.1x 区间 | PASS | PASS |
| Axis 5: Kimi-K2.5 MI350X TP=4 | C=1->C=16 扩展性 & 精度门控 (C1 err=+487.8%, scale err=+162.9%) | PASS | FAIL |

## 详细数值对比

### Axis 1: InferenceX DeepSeek-R1 (SGLang v0.5.19, 8K/1K)
| GPU | 并发 | 实测 Interactivity | 仿真 Interactivity | 误差% | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MI300X | 9 | 44.0 | 98.38 | +123.6% | 407 | 752.7 | +84.9% |
| MI300X | 17 | 33.0 | 80.23 | +143.1% | 592 | 1044.4 | +76.4% |
| MI300X | 28 | 23.0 | 62.26 | +170.7% | 706 | 1244.1 | +76.2% |
| MI355X | 44 | 44.0 | 61.83 | +40.5% | 2319 | 1801.7 | -22.3% |

### Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 (vLLM v0.28.0, 8x MI300X)
| 负载 | 实测 DP8+EP8 vs TP=8 | 仿真 DP8+EP8 vs TP=8 | 符号一致 | TP=8 KV容量(tok) | DP8+EP8 KV容量(tok) |
| :--- | ---: | ---: | :---: | ---: | ---: |
| 96K/32K (Long Context) | +147.0% | +19.9% | YES | 1,384,845 | 9,327,792 |
| 8K/1K (Short Context) | -26.0% | -4.0% | YES | 1,384,845 | 9,327,792 |

### Axis 3: QuickReduce NONE / INT4 / INT3 (vLLM 0.20.2rc1, 2x MI355X, TP=2)
| 模型 | 实测 INT4 加速 | 仿真 INT4 加速 | 误差% | 实测 INT3 加速 | 仿真 INT3 加速 | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-235b-a22b | 1.264x | 1.244x | -1.6% | 1.307x | 1.282x | -1.9% |
| qwen2.5-72b | 1.380x | 1.185x | -14.1% | 1.451x | 1.212x | -16.5% |
| qwen3-32b | 1.287x | 1.194x | -7.2% | 1.349x | 1.223x | -9.3% |

### Axis 4: DeepSeek-V3 NEXTN MTP (SGLang v0.5.0rc0, 8x MI300X, 3200/800)
| 并发 | 基线吞吐 (tok/s) | MTP 吞吐 (tok/s) | 仿真加速比 | 实测加速区间 |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 117.6 | 227.7 | 1.94x | 1.2x - 2.1x |
| 8 | 571.6 | 801.3 | 1.40x | 1.2x - 2.1x |
| 32 | 1430.9 | 2083.8 | 1.46x | 1.2x - 2.1x |

### Axis 5: Kimi-K2.5 TP=4 (SGLang v0.5.9, 4x MI350X)
- C=1 -> C=16 输出吞吐扩展倍率: 实测 `2.86x` vs 仿真 `7.52x` (误差 `+162.9%`; 仿真 C=1 `159.22` [ref `27.09`, `+487.8%`] -> C=16 `1196.72` [ref `77.48`, `+1444.5%`] tok/s)
- `SGLANG_ROCM_FUSED_DECODE_MLA=0` 关闭融合 MLA Decode 导致的单请求性能损失: `2.3%` （Unfused `159.22` vs Fused `162.96` tok/s）
