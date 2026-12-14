# HeteroSim-GPU v2.9 全维度对齐回归报告

- 运行模式: `analytic`
- 总耗时: `0.56 s`
- 物理 Oracle 调用: `1627` 次

## 汇总状态

| 对齐维度 | 校验指标 | 趋势/烟雾测试 | 精度对齐门控 |
| :--- | :--- | :--- | :--- |
| Axis 0: 启动命令解析审计 | 7 份实测 Profile CLI/Env 提取与字段一致 | PASS | PASS |
| Axis 1: InferenceX DeepSeek-R1 | MI300X/MI355X 单调性 & MAPE<=25% (Inter=15.23%, Tot=19.15%) | PASS | PASS |
| Axis 2: GLM-5.3 拓扑拐点 | DP8+EP8 vs TP=8 长/短上下文反转与符号一致 | PASS | PASS |
| Axis 3: QuickReduce 通信压缩 | INT3 > INT4 > NONE & 误差<=20% (INT4 MAPE=10.16%, INT3 MAPE=10.56%) | PASS | PASS |
| Axis 4: NEXTN MTP 投机解码 | 3200/800 加速比落入实测 1.2x-2.1x 区间 | PASS | PASS |
| Axis 5: Kimi-K2.5 MI350X TP=4 | C=1->C=16 扩展性 & 精度门控 (C1 err=+149.1%, scale err=+285.7%) | PASS | FAIL |

## 详细数值对比

### Axis 1: InferenceX DeepSeek-R1 (SGLang v0.5.19, 8K/1K)
| GPU | 并发 | 实测 Interactivity | 仿真 Interactivity | 误差% | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MI300X | 9 | 44.0 | 50.6 | +15.0% | 407 | 491.8 | +20.8% |
| MI300X | 17 | 33.0 | 34.42 | +4.3% | 592 | 640.3 | +8.2% |
| MI300X | 28 | 23.0 | 26.83 | +16.6% | 706 | 824.4 | +16.8% |
| MI355X | 44 | 44.0 | 33.01 | -25.0% | 2319 | 1604.1 | -30.8% |

### Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 (vLLM v0.28.0, 8x MI300X)
| 负载 | 实测 DP8+EP8 vs TP=8 | 仿真 DP8+EP8 vs TP=8 | 符号一致 | TP=8 KV容量(tok) | DP8+EP8 KV容量(tok) |
| :--- | ---: | ---: | :---: | ---: | ---: |
| 96K/32K (Long Context) | +147.0% | +182.6% | YES | 1,335,448 | 8,976,272 |
| 8K/1K (Short Context) | -26.0% | -23.3% | YES | 1,335,448 | 8,976,272 |

### Axis 3: QuickReduce NONE / INT4 / INT3 (vLLM 0.20.2rc1, 2x MI355X, TP=2)
| 模型 | 实测 INT4 加速 | 仿真 INT4 加速 | 误差% | 实测 INT3 加速 | 仿真 INT3 加速 | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-235b-a22b | 1.264x | 1.233x | -2.5% | 1.307x | 1.261x | -3.5% |
| qwen2.5-72b | 1.380x | 1.505x | +9.1% | 1.451x | 1.579x | +8.8% |
| qwen3-32b | 1.287x | 1.531x | +19.0% | 1.349x | 1.610x | +19.4% |

### Axis 4: DeepSeek-V3 NEXTN MTP (SGLang v0.5.0rc0, 8x MI300X, 3200/800)
| 并发 | 基线吞吐 (tok/s) | MTP 吞吐 (tok/s) | 仿真加速比 | 实测加速区间 |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 72.0 | 147.3 | 2.05x | 1.2x - 2.1x |
| 8 | 374.9 | 477.4 | 1.27x | 1.2x - 2.1x |
| 32 | 623.3 | 824.3 | 1.32x | 1.2x - 2.1x |

### Axis 5: Kimi-K2.5 TP=4 (SGLang v0.5.9, 4x MI350X)
- C=1 -> C=16 输出吞吐扩展倍率: 实测 `2.86x` vs 仿真 `11.03x` (误差 `+285.7%`; 仿真 C=1 `67.48` [ref `27.09`, `+149.1%`] -> C=16 `744.56` [ref `77.48`, `+861.0%`] tok/s)
- `SGLANG_ROCM_FUSED_DECODE_MLA=0` 关闭融合 MLA Decode 导致的单请求性能损失: `7.4%` （Unfused `67.48` vs Fused `72.49` tok/s）
