# HeteroSim-GPU v2.9 推理框架全维度对齐与调参指南

本手册记录了 HeteroSim-GPU（v2.9）在**无 GPU 环境**下，面向 **SGLang** 与 **vLLM（AMD ROCm + AITER + MoRI / QuickReduce）** 的全维度对齐方案、7 份标准化实测基准 Profile、八轴自动化回归套件（Axis 0–7：`modules/serving/src/alignment_suite.py`，兼容入口 `tools/alignment_benchmark_suite.py` 与 `python3 -m orchestrator benchmark`）以及后期误差诊断与调参手册。

## 1. 整体对齐架构与误差解耦方法论

端到端推理指标（TTFT、TPOT/ITL、Interactivity、Output/Total Throughput）由五个子系统强耦合决定：

1. **算子物理计算模型**：GEMM / BMM / MLA / GQA PagedAttention / FusedMoE（真实 `.co` 指令级仿真或物理剖析模型）。
2. **互联通信模型**：节点内 xGMI3 TP AllReduce、QuickReduce 压缩（INT4/INT3/FP4 + 1 MB 激活阈值）、MoRI-EP All-to-All Dispatch/Combine 及 TBO 重叠。
3. **KV Cache 与显存预算模型**：权重切分（TP vs DP+EP）、MLA 压缩潜向量 vs GQA KV、DSA（DeepSeek Sparse Attention）Indexer 缓存、Block 粒度（`block_size=1/16/64`）、EPLB 冗余专家显存与抢占（SGLang `retract_batch` vs vLLM `recompute_lifo`）。
4. **批处理调度与 Host/Graph 开销**：连续批处理、Chunked Prefill、Mixed Chunk 开关、HIP Graph（`full_decode_only` / `piecewise` / `full_and_piecewise`）分桶填充与 CPU 调度开销。
5. **投机解码模型**：NEXTN / MTP / EAGLE3 步数、草案 token 数、树校验与大 batch 自动退避。

为避免“只靠单点吞吐凑常数系数”的黑盒调参，v2.9 引入 **Axis 0–Axis 7 八项解耦回归与盲测轴**（Axis 0 启动审计 + Axis 1–5 物理子模型解耦 + Axis 6–7 跨模型/跨架构盲测），每一轴锁定一个或多个核心子模型：

| 对齐轴 | 对应基准 Profile / 数据集 | 目标框架 / 硬件 | 解耦校验的核心子模型 |
| :--- | :--- | :--- | :--- |
| Axis 0 | 全部 7 份 `modules/framework_graph/assets/profiles/*.json` | SGLang & vLLM | 镜像提取器 CLI / Env 解析闭环 |
| Axis 1 | `inferencex_dsr1_mi300x_sglang_v0519.json` | SGLang v0.5.19 / 8× MI300X & MI355X | 端到端 Interactivity 与 Tot/Chip 并发曲线 |
| Axis 2 | `vllm_mi300x_glm53_dp8ep8_v028.json` | vLLM v0.28.0 / 8× MI300X | DP8+EP8 vs TP=8 长/短上下文拓扑拐点与 KV 容量墙 |
| Axis 3 | `vllm_mi355x_quickreduce_v0202.json` | vLLM 0.20.2rc1 / 2× MI355X | TP AllReduce 通信压缩（NONE / INT4 / INT3）与 1 MB 阈值 |
| Axis 4 | `sglang_mi300x_dsv3_mtp_v050.json` | SGLang v0.5.0rc0 / 8× MI300X | NEXTN MTP 投机解码加速比与批量膨胀效应（运行 3200/256 代理对比 3200/800 区间） |
| Axis 5 | `sglang_mi350x_kimi_k25_v059.json` | SGLang v0.5.9 / 4× MI350X | TP=4 并发扩展与 `SGLANG_ROCM_FUSED_DECODE_MLA=0` 退避敏感度 |
| Axis 6 | SemiAnalysis InferenceX Llama-3.3-70B（盲测） | vLLM / 4× MI300X & MI355X (TP=4) | 8K/1K FP8 & FP4 稳态帕累托吞吐盲测（`SteadyStateServingModel`） |
| Axis 7 | MI355X FP4/FP8、72 卡 PD 分离 & FlyDSL W4A16（盲测） | SGLang / vLLM / 8×–72× MI355X & 4× MI350X | FP4 vs FP8 增益、4P+5D PD 分离 KV RDMA 传输（`DisaggregatedPDServingModel`）与 FlyDSL 对比 Triton |

## 2. 标准化实测基准库（`modules/framework_graph/assets/profiles/`）

所有基准配置均以结构化 JSON 保存在 `modules/framework_graph/assets/profiles/`，包含 `provenance`（镜像 tag、ROCm/AITER 版本、原始启动命令、官方来源链接）、仿真器参数以及 `measured_reference` 实测真值表。

### 2.1 基准清单与版本栈总表

| Profile 文件名 | 框架与镜像 / 版本 | 硬件与拓扑 | 模型与精度 | 来源出处 |
| :--- | :--- | :--- | :--- | :--- |
| `inferencex_dsr1_mi300x_sglang_v0519.json` | `lmsysorg/sglang:v0.5.19-rocm700-mi30x` (ROCm 7.0.0) | 8× MI300X / MI355X (DP8+EP8) | DeepSeek-R1-0528 (FP8) | [SemiAnalysis InferenceX](https://github.com/SemiAnalysisAI/InferenceX) |
| `vllm_mi300x_glm53_dp8ep8_v028.json` | `vllm/vllm-openai-rocm:v0.28.0` + AITER PR#4365/5563 (ROCm 7.2.3) | 8× MI300X (DP8+EP8 vs TP=8) | GLM-5.3-FP8 (744B MoE+MLA+DSA) | [AMD ROCm Blog (Oct 2026)](https://rocm.blogs.amd.com/artificial-intelligence/glm53-mi300x-vllm/README.html) |
| `vllm_mi355x_quickreduce_v0202.json` | vLLM `0.20.2rc1` + ROCm `7.2.3` + AITER `0.1.13` + PyTorch `2.10.0` | 2× MI355X (TP=2) | Qwen3-235B / Qwen2.5-72B / Qwen3-32B / DeepSeek-V4-Flash / MiniMax-M2.5 | [AMD ROCm Blog (Jul 2026)](https://rocm.blogs.amd.com/artificial-intelligence/quick-reduce-3/README.html) |
| `vllm_mi355x_dsr1_fp8_v0101.json` | `rocm/7.x-preview:rocm7.2_preview_ubuntu_22.04_vlm_0.10.1_instinct_20251029` | 8× MI355X (TP=8 + QR INT4) | DeepSeek-R1 (FP8) | [AMD ROCm Blog (Dec 2025)](https://rocm.blogs.amd.com/artificial-intelligence/scaling-ai-inference/README.html) |
| `vllm_mi355x_qwen3_235b_v0101.json` | `amdsiloai/vllm:20251208-qwen3-1999bf5` | 8× MI355X (TP=8, FULL_AND_PIECEWISE) | Qwen3-235B-A22B-Instruct-2507 (BF16) | [AMD ROCm Blog (Dec 2025)](https://rocm.blogs.amd.com/artificial-intelligence/scaling-ai-inference/README.html) |
| `sglang_mi350x_kimi_k25_v059.json` | `lmsysorg/sglang:v0.5.9-rocm700-mi35x` (ROCm 7.0) | 4× MI350X (TP=4) | Kimi-K2.5 (MoE + MLA) | [SGLang Cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Moonshotai/Kimi-K2.5) |
| `sglang_mi300x_dsv3_mtp_v050.json` | `lmsysorg/sglang:v0.5.0rc0-rocm630-mi30x` (ROCm 6.3+) | 8× MI300X (TP=8 + NEXTN MTP) | DeepSeek-V3 + DeepSeek-V3-NextN | [AMD AI Developer Hub](https://rocm.docs.amd.com/projects/ai-developer-hub/en/latest/notebooks/inference/mtp.html) |

### 2.2 关键实测真值摘要

1. **GLM-5.3-FP8（8× MI300X，vLLM v0.28.0，C=128，128 prompts）**：
   - `96K/32K`：TP=8 输出 **431.8 tok/s**（中位 TPOT 26.8 ms） vs DP8+EP8 输出 **1,065.6 tok/s**（中位 TPOT 62.7 ms，**+147%**）。
   - `8K/1K`：TP=8 输出 **1,531.9 tok/s**（中位 TPOT 66.4 ms） vs DP8+EP8 输出 **1,125.6 tok/s**（中位 TPOT 81.2 ms，**-26%**）。
2. **QuickReduce 通信量化（2× MI355X，vLLM 0.20.2rc1，TP=2，4096/10，C=128）**：
   - `Qwen3-235B-A22B`：NONE `28.88 tok/s` → INT4 `36.50 tok/s` (**1.264×**) → INT3 `37.75 tok/s` (**1.307×**)。
   - `Qwen2.5-72B-Instruct`：NONE `20.06 tok/s` → INT4 `27.69 tok/s` (**1.380×**) → INT3 `29.11 tok/s` (**1.451×**)。
   - `Qwen3-32B`：NONE `37.94 tok/s` → INT4 `48.83 tok/s` (**1.287×**) → INT3 `51.20 tok/s` (**1.349×**)。
   - `DeepSeek-V4-Flash`：NONE `37.50 tok/s` → INT4 `40.55 tok/s` (**1.081×**) → INT3 `41.48 tok/s` (**1.106×**)。
   - `MiniMax-M2.5`：NONE `52.06 tok/s` → INT4 `62.67 tok/s` (**1.204×**) → INT3 `64.54 tok/s` (**1.240×**)。
3. **Kimi-K2.5（4× MI350X，SGLang v0.5.9，TP=4，1K/1K，`SGLANG_ROCM_FUSED_DECODE_MLA=0`）**：
   - `C=1`：Output **27.09 tok/s**，Total **66.24 tok/s**，Mean TTFT **563.50 ms**，Mean TPOT **35.61 ms**。
   - `C=16`：Output **77.48 tok/s**，Total **152.80 tok/s**，Mean TTFT **989.08 ms**，Mean TPOT **191.04 ms**。
4. **DeepSeek-V3 MTP（8× MI300X，SGLang v0.5.0rc0，3200/800，C=1..64）**：
   - 开启 `NEXTN (steps=2, topk=1, draft_tokens=3)` 后，端到端延迟与总吞吐提升 **1.2×–2.1×**。

## 3. 框架启动参数 → 仿真器内部变量映射

v2.9（并在 Schema v3.0 模块化架构中重构至 `modules/`）在 `modules/framework_graph/src/image_extractor.py`、`modules/framework_graph/src/adapter.py` 与 `modules/serving/src/`（`step_oracle.py` / `des_engine.py` / `kv_cache.py`，原 `tools/*.py` 保留薄转发入口）中补齐了以下直接决定精度的参数链路：

| 真实框架 CLI / 环境变量 | Profile 字段名 | 仿真器代码位置 | 物理建模效果 |
| :--- | :--- | :--- | :--- |
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE\|INT4\|INT3\|FP4` | `quick_reduce_quant` | `modules/serving/src/step_oracle.py: _sim_tp_allreduce()` | 仅当 `ar_bytes >= 1 MB` 时触发；INT4/FP4 线缆比 `5/16` (`0.3125×`)，INT3 线缆比 `4/16` (`0.25×`)，编解码通过 `run_glue_stream`（`codec_valu=6/10`）物理建模，并叠加 `xgpu_barrier` 同步耗时 |
| `SGLANG_ROCM_FUSED_DECODE_MLA=0` | `fused_decode_mla` | `modules/framework_graph/src/dryrun_tracer.py` & `modules/serving/src/step_oracle.py: _sim_mla_decode_op()` | 关闭融合 MLA decode 时强制 split-KV FP32 部分潜向量物化（`run_mla_stage1_stage2_persistent`），并追加两次 HBM 拼接/转置 glue（`mla_unfused_q_concat_hbm`、`mla_unfused_out_transpose_hbm`） |
| `--tensor-parallel-size 2/4/8` / `--enable-expert-parallel` | `parallel="tp2"\|"tp4"\|"tp8"\|"ep8"` | `modules/framework_graph/src/adapter.py: compute_model_hbm_budget()` & `modules/serving/src/step_oracle.py` | 泛化 TP2/TP4/TP8 权重与 KV 切分、ring 通信缩放及 DP8+EP8 独立 rank KV 池 |
| GLM-5.3 DSA 架构参数 | `dsa_topk_tokens`, `dsa_indexer_bytes_per_tok` | `modules/framework_graph/src/adapter.py`、`modules/serving/src/pd_disagg.py` & `step_oracle.py` | Decode 注意力长度受 `dsa_topk_tokens` 封顶，同时 HBM KV 预算与 PD KV 传输按每层每 token 128B 额外计入 Indexer 缓存 |
| `--block-size 1/16/64`, `--kv-cache-dtype fp8`, `--mem-fraction-static` | `kv_block_size`, `kv_cache_dtype`, `gpu_mem_utilization` | `modules/framework_graph/src/adapter.py` & `modules/serving/src/kv_cache.py` (`DPClusterKVCache`) | 决定单 rank KV 块数、碎片率与抢占触发点 |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":[...]}'` | `hip_graph_mode`, `disabled_custom_ops` | `modules/serving/src/step_oracle.py: eval_step()` | 控制纯 Decode Full Graph 与 Mixed Step Piecewise Graph 覆盖率及每 kernel CPU 发射开销 |
| `VLLM_ROCM_USE_AITER_FP8BMM=0`, `VLLM_USE_AITER_UNIFIED_ATTENTION=1` | `aiter_fp8bmm`, `aiter_unified_attention` | `image_extractor.py`、`dryrun_tracer.py` & `step_oracle.py` | `aiter_fp8bmm=0` 会把 MLA absorb W_UK/W_UV BMM 退回 BF16；`aiter_unified_attention` 当前作为提取元数据记录与透传 |

## 4. 八轴对齐回归套件（Axis 0–7）使用与门控语义

### 4.1 运行方式

```bash
# 1. 快速物理剖析模式（serving=cycle 约 22 s；serving=fast 约 1–2 s，适合每次修改调度/通信/KV 逻辑后的 CI 回归）
python3 -m orchestrator benchmark --kernel-mode fast --serving-mode cycle --out-dir tools/alignment_out
# 等价兼容脚本：python3 tools/alignment_benchmark_suite.py --mode analytic --out-dir tools/alignment_out

# 2. 真实 AMDGPU .co 指令级仿真模式（调用编译好的 heterosim_cpu，高精度标定）
python3 -m orchestrator benchmark --kernel-mode cycle --microarch-mode fast --serving-mode cycle --out-dir tools/alignment_out_real
# 等价兼容脚本：python3 tools/alignment_benchmark_suite.py --mode heterosim --out-dir tools/alignment_out_real

# 3. 无 GPU 提取真实镜像参数（宿主机装有 docker 即可，无需 GPU；注意输出到 runs/ 以免污染 assets/profiles/ 触发 Axis 0 审计）
python3 tools/framework_image_extractor.py \
  --from-docker vllm/vllm-openai-rocm:v0.28.0 \
  --launch-cmd "VLLM_ROCM_USE_AITER=1 vllm serve ... --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel" \
  --out runs/extracted_profile.json
```

### 4.2 门控语义与当前基线说明（不要手抄历史数字）

对齐套件把“趋势/烟雾”与“精度对齐”拆开报告，且**未选中的轴输出 `SKIPPED`，不写成 PASS 或 0.0% 误差**：

| 门控 | 语义 |
| :--- | :--- |
| `accuracy_ok`（Axis 0） | 全部标准化实测 Profile 的启动命令解析项 `>= 3` 且与 Profile 字段 0 冲突 |
| `accuracy_ok`（Axis 1） | 单调性 + Inter/Tot MAPE ≤ 25% + **逐点误差 ≤ 25%**（`worst_point_err_pct` 超限即 FAIL） |
| `accuracy_ok`（Axis 2） | 长上下文拐点成立 + 符号一致 + **每点 \|仿真Δ − 实测Δ\| ≤ 50pp**；负载严格取 `measured_reference` 的 C/ISL/OSL（C=128、96K/32K 与 8K/1K）。`--fast-axis2` 的截断运行标记为 `SMOKE` 且 `accuracy_ok=False` |
| `accuracy_ok`（Axis 3） | `INT3 > INT4 > NONE` 单调性 + 每点误差 ≤ 20%，并报告 `coverage_pct` 与 `skipped_models`（当前覆盖 3/5：缺少 `deepseek-v4-flash`、`minimax-m2.5` 的内置规格） |
| `accuracy_ok`（Axis 4） | 运行 `3200/256`（C=1/8/32）加速比严格落在 3200/800 实测区间 `[1.2x, 2.1x]` |
| `accuracy_ok`（Axis 5） | 按 `measured_reference` 的 `num_prompts`（10 / 80）运行；`sim_scale > 1.5`、`unfused_penalty_pct > 0` 且 `|c1_err| ≤ 35%`、`|scale_err| ≤ 35%` |
| `accuracy_ok`（Axis 6） | Llama-3.3-70B 稳态盲测（固定使用 `SteadyStateServingModel`）：`trend_ok` 且 `MAPE ≤ 20%` |
| `accuracy_ok`（Axis 7） | MI355X FP4/FP8（稳态）、72 卡 PD 分离（`DisaggregatedPDServingModel`）与 FlyDSL 单步盲测：`trend_ok`、`fp4_fp8_mape_pct ≤ 20%` 且 `|pd_err| ≤ 35%` |
| 总体结论 | 仅当 8 轴全部选中且全部 `accuracy_ok=True` 时 `overall_accuracy_ok=True`（显示 `ALL PASS`）；有任意轴 FAIL 显示 `FAIL`；未全选显示 `SKIPPED AXES`；全选且仅含 `SMOKE` 时显示 `INCOMPLETE`。说明：`--serving-mode cycle/fast` 作用于 Axis 1–5，Axis 6–7 使用稳态/PD/单步模型 |

当前（v2.9 修复后）`python3 -m orchestrator benchmark --kernel-mode fast --serving-mode cycle` 约 22 s，输出 `alignment_report.json/.md`；最新一次基线中 **Axis 1 与 Axis 2 因逐点误差超限被判 FAIL**（这是修复 H-05 后刻意保留的真实结论，而非回归失败），其余轴 PASS。请始终以新生成的 `alignment_report.json` 为准，不要在本指南中固化历史数值。

## 5. 后期误差诊断与调参手册（Tuning Playbook）

当你在接入新镜像、新模型或切换 `--mode heterosim` 后发现某项指标偏离实测时，按以下顺序定位与调整，**切勿直接修改端到端总系数**：

### 5.1 绝对延迟/吞吐整体偏快或偏慢（例如 Axis 1 整体偏高）
- **优先检查**：是否运行在 `--mode analytic` 而非 `--mode heterosim`。`analytic` 仅用于趋势与逻辑回归，真实周期精度必须通过 `KernelSimCache` 跑实际 AMDGPU `.co` 二进制。
- **若在 `heterosim` 模式下仍偏快**：
  - 检查 `modules/framework_graph/src/adapter.py`（`FRAMEWORK_PROFILES`）中定义并由 `modules/serving/src/step_oracle.py` 消费的 `host_prep_base_us`、`host_prep_per_seq_us`、`host_hip_graph_us_per_kernel`、`host_eager_us_per_kernel`（默认值：SGLang `320 / 10 / 0.35 / 6.0 us`，vLLM `460 / 16 / 0.40 / 6.2 us`；另有 `host_sync_us` 与 `host_piecewise_us_per_kernel`）。
  - 若有目标机器的 `rocprofv3` CSV 采样，`build_framework_bundle(..., rocprofv3_csv=...)` 会调用 `calibrate_profile_from_rocprofv3_with_diag()` 并把标定结果写回 `framework_profile`（`provenance.rocprofv3_calibrated=true/false` 及样本数/跳过原因可供审计）。

### 5.2 QuickReduce（INT4 / INT3）加速比偏小或偏大（Axis 3）
- **定位位置**：`modules/serving/src/step_oracle.py` 中的 `HeteroSimStepOracle._sim_tp_allreduce()`。
- **可调参数**：
  - `quick_reduce_threshold_bytes`（默认 `1048576` = 1 MB，低于该值不启用压缩）。
  - `comp_ratio`（当前 INT4/FP4=`5/16 = 0.3125`，INT3=`4/16 = 0.25`）：如果 Dense 模型在 TP=2 下实测加速比高于仿真，先检查底层 `run_xgmi_comm(..., mode="allreduce")` 的基线带宽是否偏高（导致通信占比被低估），再检查 block-32 编解码 `run_glue_stream` 的 `codec_valu`（当前 INT4/FP4=`6`，INT3=`10`）。
  - `xgpu_barrier`：`_sim_tp_allreduce()` 通过 `run_xgmi_comm(..., 64, mode="xgpu_barrier", num_gpus=tp_gpus)` 计入多卡同步下限，控制 TP=4 / TP=8 下 INT3 与 INT4 的收敛程度。

### 5.3 DP8+EP8 vs TP=8 拓扑拐点偏移（Axis 2）
- **现象**：短上下文 `8K/1K` 下仿真认为 DP8+EP8 比 TP=8 更快，但实测 TP=8 更快（-26%）。
- **根因定位**：
  1. **DP 负载不均（Straggler）**：DP8+EP8 每步以 8 个 DP rank 中负载最重的 rank 为准（`dec_seqs_max_rank`、`pf_tok_max_rank`），检查 `dp_lb_policy` 与 MoE 路由模型（默认 `moe_routing_model="zipf_eplb"`，通过 `moe_zipf_alpha` 默认 `0.45` 建模专家偏斜；仅当显式设置 `moe_routing_model="fixed_skew"` 时才生效 `skew_decode_mean`，默认 SGLang `1.25` / vLLM `1.28`）。
  2. **All-to-All vs AllReduce 相对代价**：检查 `mori_overlap_mode`（是否误开了 `tbo-sdma`，实际 vLLM v0.28.0 默认为 `serial`）以及 `mori_quant`（`bf16` vs `fp8-blockwise` 决定 combine 字节数相差 2×）。
  3. **长上下文测试长度**：验证 `96K/32K` 必须按实测口径（C=128、`osl=32768`）；若仅为快速烟雾检查使用 `--fast-axis2`（C=64、`osl=4096`），报告会标记 `SMOKE` 且不得据此给出精度 PASS 结论，避免 Prefill 占比过高掩盖 TP=8 在 Decode 阶段撞上 KV 容量墙的真实瓶颈。

### 5.4 投机解码（NEXTN / EAGLE3）加速比偏差（Axis 4）
- **定位位置**：`modules/serving/src/step_oracle.py` / `des_engine.py` 中的 `eval_step()`（Draft 步进与 `spec_disable_by_batch_size`）与 `_sample_mtp_accepted()`。
- **可调参数**：
  - `mtp_alpha`（单步接受率，默认 `0.80`）：不同任务差异大（代码/数学可达 `0.82–0.88`，开放对话常在 `0.65–0.75`）。
  - `draft_kernels`（默认 SGLang `18` / vLLM `19`）与 `spec_draft_graph_enabled`：若草案模型未进 HIP Graph，每步额外增加 Eager launch 延迟。
  - `mtp_on_mixed_step`：SGLang 默认 `False`（Mixed step 不跑投机），vLLM V1 可按需开启。

### 5.5 并发扩展倍率偏高（如 Axis 5 Kimi-K2.5 C=1→C=16）
- **定位位置**：`modules/serving/src/step_oracle.py` / `moe_routing.py` 中 `moe_zipf_alpha`（默认 `0.45`，或在 `moe_routing_model="fixed_skew"` 下使用 `skew_decode_mean`/`skew_decode_std`）、`fused_decode_mla` 与 `aiter_fmoe_block_m`。
- **调整方向**：
  - `fused_decode_mla=False` 当前在 `dryrun_tracer.py` / `step_oracle.py` 中通过强制 split-KV FP32 潜向量物化 + `mla_unfused_q_concat_hbm` / `mla_unfused_out_transpose_hbm` 两次 HBM glue 流建模；若在 MI350X 上实测非融合 MLA decode 耗时占比更高，可重点核对 `C=1` TPOT（`35.61 ms`）对应的 split-KV 切分数与 glue 字节数。
  - 若高并发（`C=16`）下 TPOT 恶化速度（实测 `35.61 → 191.04 ms`）快于仿真，重点检查 `eplb_enabled=False` 时的 `moe_zipf_alpha`（或 `fixed_skew` 下的 `skew_decode_mean`），以及 `chunked_prefill_size` 触发的 Prefill 抢占对 Decode ITL 的抖动贡献。
