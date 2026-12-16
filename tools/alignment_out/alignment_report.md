# HeteroSim-GPU v2.9 全维度对齐回归报告

- 运行模式: `analytic`
- 总耗时: `19.28 s`
- 物理 Oracle 调用: `29151` 次
- 已选轴: `[0, 1, 2, 3, 4, 5, 6, 7]` | **总体精度结论: `FAIL`**

## 汇总状态

| 对齐维度 | 校验指标 | 趋势/烟雾测试 | 精度对齐门控 |
| :--- | :--- | :--- | :--- |
| Axis 0: 启动命令解析审计 | 7 份实测 Profile CLI/Env 提取与字段一致 | PASS | PASS |
| Axis 1: InferenceX DeepSeek-R1 | MI300X/MI355X 单调性 & MAPE<=25% (Inter=20.12%, Tot=24.49%), 单点上限±25.0% (worst=33.45%) | PASS | FAIL |
| Axis 2: GLM-5.3 拓扑拐点 | 按实测口径 C=128/96K-32K vs 8K-1K 反转与符号一致; 最差绝对偏差=118.4pp (上限 50.0pp) | PASS | FAIL |
| Axis 3: QuickReduce 通信压缩 | INT3 > INT4 > NONE & 每点误差<=20% (coverage 3/5 models, skipped=['deepseek-v4-flash', 'minimax-m2.5']; INT4 MAPE=13.25%, INT3 MAPE=13.51%) | PASS | PASS |
| Axis 4: NEXTN MTP 投机解码 | 3200/256 加速比落入实测 3200/800 1.2x-2.1x 区间 | PASS | PASS |
| Axis 5: Kimi-K2.5 MI350X TP=4 | C=1->C=16 扩展性 & 精度门控 (C1 err=+25.6%, scale err=-14.3%) | PASS | PASS |
| Axis 6: 盲测 Llama-3.3-70B (InferenceX) | MI300X/MI355X FP8/FP4 8K/1K 帕累托盲测 (MAPE=10.62%) | PASS | PASS |
| Axis 7: 盲测 MI355X FP4/PD分离/FlyDSL | DeepSeek-R1 FP4/FP8 (MAPE=4.18%), 72卡 PD分离 & FlyDSL 加速 | PASS | PASS |

> 说明：`精度对齐门控` 同时检查逐点误差上限与 MAPE/趋势；`SKIPPED` 表示该轴未选中运行，不代表通过。仅当 8 轴全部选中且全部 PASS 时，总体结论才可能为 `ALL PASS`。

### Axis 1: InferenceX DeepSeek-R1 (SGLang v0.5.19, 8K/1K)
| GPU | 并发 | 实测 Interactivity | 仿真 Interactivity | 误差% | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% | 单点最差误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MI300X | 9 | 44.0 | 52.86 | +20.1% | 407 | 519.0 | +27.5% | 27.5% |
| MI300X | 17 | 33.0 | 37.24 | +12.8% | 592 | 696.6 | +17.7% | 17.7% |
| MI300X | 28 | 23.0 | 27.6 | +20.0% | 706 | 842.3 | +19.3% | 20.0% |
| MI355X | 44 | 44.0 | 31.91 | -27.5% | 2319 | 1543.4 | -33.5% | 33.5% |

### Axis 2: GLM-5.3-FP8 DP8+EP8 vs TP=8 (vLLM v0.28.0, 8x MI300X)
| 负载 | 运行口径 (C/ISL/OSL) | 参考口径 (C/ISL/OSL) | 实测 DP8+EP8 vs TP=8 | 仿真 DP8+EP8 vs TP=8 | 绝对偏差pp | 符号一致 | TP=8 KV容量(tok) | DP8+EP8 KV容量(tok) |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| 96K/32K (Long Context) | C=128/98304/32768 | C=128/98304/32768 | +147.0% | +28.6% | 118.4 | YES | 1,335,448 | 8,976,272 |
| 8K/1K (Short Context) | C=128/8192/1024 | C=128/8192/1024 | -26.0% | +22.9% | 48.9 | NO | 1,335,448 | 8,976,272 |

### Axis 3: QuickReduce NONE / INT4 / INT3 (vLLM 0.20.2rc1, 2x MI355X, TP=2)
运行口径: concurrency=128, isl=4096, osl=10, prompts=500; 覆盖模型 3/5，未覆盖（无内置模型规格）: ['deepseek-v4-flash', 'minimax-m2.5']
| 模型 | 实测 INT4 加速 | 仿真 INT4 加速 | 误差% | 实测 INT3 加速 | 仿真 INT3 加速 | 误差% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-235b-a22b | 1.264x | 1.437x | +13.7% | 1.307x | 1.498x | +14.6% |
| qwen2.5-72b | 1.380x | 1.495x | +8.3% | 1.451x | 1.567x | +8.0% |
| qwen3-32b | 1.287x | 1.515x | +17.7% | 1.349x | 1.591x | +17.9% |

### Axis 4: DeepSeek-V3 NEXTN MTP (SGLang v0.5.0rc0, 8x MI300X, 运行 3200/256 vs 实测 3200/800)
| 并发 | 基线吞吐 (tok/s) | MTP 吞吐 (tok/s) | 仿真加速比 | 实测加速区间 |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 72.6 | 151.4 | 2.09x | 1.2x - 2.1x |
| 8 | 399.3 | 524.0 | 1.31x | 1.2x - 2.1x |
| 32 | 707.7 | 969.8 | 1.37x | 1.2x - 2.1x |

### Axis 5: Kimi-K2.5 TP=4 (SGLang v0.5.9, 4x MI350X)
- C=1 -> C=16 输出吞吐扩展倍率: 实测 `2.86x` vs 仿真 `2.45x` (误差 `-14.3%`; 仿真 C=1 `34.04` [ref `27.09`, `+25.6%`] -> C=16 `83.35` [ref `77.48`, `+7.6%`] tok/s)
- `SGLANG_ROCM_FUSED_DECODE_MLA=0` 关闭融合 MLA Decode 导致的单请求性能损失: `3.6%` （Unfused `34.04` vs Fused `35.26` tok/s）

### Axis 6: 盲测 — SemiAnalysis InferenceX Llama-3.3-70B (vLLM, 8K/1K)
| 配置与目标交互速度 | 实测 Tot/Chip | 仿真 Tot/Chip | 误差% |
| :--- | ---: | ---: | ---: |
| MI300X FP8 (TP=4) @ 50u | 1482 | 1442.6 | -2.7% |
| MI355X FP8 (TP=4) @ 50u | 2613 | 2275.8 | -12.9% |
| MI355X FP4 (TP=4) @ 50u | 2878 | 3312.0 | +15.1% |
| MI355X FP4 (TP=4) @ 30u | 5337 | 4705.0 | -11.8% |

### Axis 7: 盲测 — MI355X DeepSeek-R1 FP4 vs FP8, 72卡 PD分离 & FlyDSL W4A16
- MI355X DeepSeek-R1 FP8 @ 66u (tok/s/chip): 实测 `807` vs 仿真 `817.3` (误差 `+1.3%`)
- MI355X DeepSeek-R1 FP4 @ 66u (tok/s/chip): 实测 `1848` vs 仿真 `1717.0` (误差 `-7.1%`) (FP4增益 `+110.1%` vs 实测 `+129%`)
- MI355X DeepSeek-R1 4P+5D Disagg (72g) vs Coloc @ ~50u: 仿真 PD分离 `2984.2` tok/s/chip @ `49.7` tok/s/user (vs 混布 `1086.0`, InferenceX实测 `2306`, 误差 `+29.4%`)
- Kimi-K2.5 FlyDSL vs Triton W4A16 Latency Reduction (4x MI350X): 仿真 TPOT 降低 `48.6%` (AMD实测 `69.0%`), TTFT 降低 `86.9%` (AMD实测 `65.0%`)
