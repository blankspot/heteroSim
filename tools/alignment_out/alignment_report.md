# HeteroSim-GPU v2.9 全维度对齐回归报告

- 运行模式: `analytic`
- 总耗时: `24.35 s`
- 物理 Oracle 调用: `26351` 次

## 汇总状态

| 对齐维度 | 校验指标 | 趋势/烟雾测试 | 精度对齐门控 |
| :--- | :--- | :--- | :--- |
| Axis 0: 启动命令解析审计 | 7 份实测 Profile CLI/Env 提取与字段一致 | PASS | PASS |
| Axis 1: InferenceX DeepSeek-R1 | MI300X/MI355X 单调性 & MAPE<=25% (Inter=20.12%, Tot=24.49%) | PASS | PASS |
| Axis 2: GLM-5.3 拓扑拐点 | DP8+EP8 vs TP=8 长/短上下文反转与符号一致 | PASS | PASS |
| Axis 3: QuickReduce 通信压缩 | INT3 > INT4 > NONE & 误差<=20% (INT4 MAPE=13.25%, INT3 MAPE=13.51%) | PASS | PASS |
| Axis 4: NEXTN MTP 投机解码 | 3200/800 加速比落入实测 1.2x-2.1x 区间 | PASS | PASS |
| Axis 5: Kimi-K2.5 MI350X TP=4 | C=1->C=16 扩展性 & 精度门控 (C1 err=+25.5%, scale err=-14.3%) | PASS | PASS |
| Axis 6: 盲测 Llama-3.3-70B (InferenceX) | MI300X/MI355X FP8/FP4 8K/1K 帕累托盲测 (MAPE=10.62%) | PASS | PASS |
| Axis 7: 盲测 MI355X FP4/PD分离/FlyDSL | DeepSeek-R1 FP4/FP8 (MAPE=4.05%), 72卡 PD分离 & FlyDSL 加速 | PASS | PASS |

## 详细数值对比

### Axis 1: InferenceX DeepSeek-R1 (SGLang v0.5.19, 8K/1K)
| GPU | 并发 | 实测 Interactivity | 仿真 Interactivity | 误差% | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MI300X | 9 | 44.0 | 52.86 | +20.1% | 407 | 519.0 | +27.5% |
| MI300X | 17 | 33.0 | 37.24 | +12.8% | 592 | 696.6 | +17.7% |
| MI300X | 28 | 23.0 | 27.6 | +20.0% | 706 | 842.3 | +19.3% |
| MI355X | 44 | 44.0 | 31.91 | -27.5% | 2319 | 1543.4 | -33.5% |

### Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 (vLLM v0.28.0, 8x MI300X)
| 负载 | 实测 DP8+EP8 vs TP=8 | 仿真 DP8+EP8 vs TP=8 | 符号一致 | TP=8 KV容量(tok) | DP8+EP8 KV容量(tok) |
| :--- | ---: | ---: | :---: | ---: | ---: |
| 96K/32K (Long Context) | +147.0% | +279.9% | YES | 1,335,448 | 8,976,272 |
| 8K/1K (Short Context) | -26.0% | -21.0% | YES | 1,335,448 | 8,976,272 |

### Axis 3: QuickReduce NONE / INT4 / INT3 (vLLM 0.20.2rc1, 2x MI355X, TP=2)
| 模型 | 实测 INT4 加速 | 仿真 INT4 加速 | 误差% | 实测 INT3 加速 | 仿真 INT3 加速 | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-235b-a22b | 1.264x | 1.437x | +13.7% | 1.307x | 1.498x | +14.6% |
| qwen2.5-72b | 1.380x | 1.495x | +8.3% | 1.451x | 1.567x | +8.0% |
| qwen3-32b | 1.287x | 1.515x | +17.7% | 1.349x | 1.591x | +17.9% |

### Axis 4: DeepSeek-V3 NEXTN MTP (SGLang v0.5.0rc0, 8x MI300X, 3200/800)
| 并发 | 基线吞吐 (tok/s) | MTP 吞吐 (tok/s) | 仿真加速比 | 实测加速区间 |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 72.6 | 151.4 | 2.08x | 1.2x - 2.1x |
| 8 | 399.3 | 524.0 | 1.31x | 1.2x - 2.1x |
| 32 | 707.7 | 969.8 | 1.37x | 1.2x - 2.1x |

### Axis 5: Kimi-K2.5 TP=4 (SGLang v0.5.9, 4x MI350X)
- C=1 -> C=16 输出吞吐扩展倍率: 实测 `2.86x` vs 仿真 `2.45x` (误差 `-14.3%`; 仿真 C=1 `33.99` [ref `27.09`, `+25.5%`] -> C=16 `83.35` [ref `77.48`, `+7.6%`] tok/s)
- `SGLANG_ROCM_FUSED_DECODE_MLA=0` 关闭融合 MLA Decode 导致的单请求性能损失: `3.7%` （Unfused `33.99` vs Fused `35.25` tok/s）

### Axis 6: 盲测 — SemiAnalysis InferenceX Llama-3.3-70B (vLLM, 8K/1K)
| 配置与目标交互速度 | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% |
| :--- | ---: | ---: | ---: |
| MI300X FP8 (TP=4) @ 50u | 1482 | 1442.6 | -2.7% |
| MI355X FP8 (TP=4) @ 50u | 2613 | 2275.8 | -12.9% |
| MI355X FP4 (TP=4) @ 50u | 2878 | 3332.9 | +15.8% |
| MI355X FP4 (TP=4) @ 30u | 5337 | 4743.4 | -11.1% |

### Axis 7: 盲测 — MI355X DeepSeek-R1 FP4 vs FP8, 72卡 PD分离 & FlyDSL W4A16
- MI355X DeepSeek-R1 FP8 @ 66u (tok/s/chip): 实测 `807` vs 仿真 `817.3` (误差 `+1.3%`)
- MI355X DeepSeek-R1 FP4 @ 66u (tok/s/chip): 实测 `1848` vs 仿真 `1722.0` (误差 `-6.8%`) (FP4增益 `+110.7%` vs 实测 `+129%`)
- MI355X DeepSeek-R1 4P+5D Disagg (72g) vs Coloc @ ~50u: 仿真 PD分离 `2984.2` tok/s/chip @ `49.7` tok/s/user (vs 混布 `1086.0`, InferenceX实测 `2306`, 误差 `+29.4%`)
- Kimi-K2.5 FlyDSL vs Triton W4A16 Latency Reduction (4x MI350X): 仿真 TPOT 降低 `48.6%` (AMD实测 `69.0%`), TTFT 降低 `86.9%` (AMD实测 `65.0%`)
