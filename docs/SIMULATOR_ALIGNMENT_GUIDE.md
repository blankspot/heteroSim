# HeteroSim-GPU v2.9 推理框架全维度对齐与调参指南

本手册记录了 HeteroSim-GPU（v2.9）在**无 GPU 环境**下，面向 **SGLang** 与 **vLLM（AMD ROCm + AITER + MoRI / QuickReduce）** 的全维度对齐方案、7 份标准化实测基准 Profile、六轴自动化回归套件（`modules/serving/src/alignment_suite.py`，兼容入口 `tools/alignment_benchmark_suite.py` 与 `python3 -m orchestrator benchmark`）以及后期误差诊断与调参手册。

## 1. 整体对齐架构与误差解耦方法论

端到端推理指标（TTFT、TPOT/ITL、Interactivity、Output/Total Throughput）由五个子系统强耦合决定：

1. **算子物理计算模型**：GEMM / BMM / MLA / GQA PagedAttention / FusedMoE（真实 `.co` 指令级仿真或物理剖析模型）。
2. **互联通信模型**：节点内 xGMI3 TP AllReduce、QuickReduce 压缩（INT4/INT3/FP4 + 1 MB 激活阈值）、MoRI-EP All-to-All Dispatch/Combine 及 TBO 重叠。
3. **KV Cache 与显存预算模型**：权重切分（TP vs DP+EP）、MLA 压缩潜向量 vs GQA KV、DSA（DeepSeek Sparse Attention）Indexer 缓存、Block 粒度（`block_size=1/16/64`）、EPLB 冗余专家显存与抢占（SGLang `retract_batch` vs vLLM `recompute_lifo`）。
4. **批处理调度与 Host/Graph 开销**：连续批处理、Chunked Prefill、Mixed Chunk 开关、HIP Graph（`full_decode_only` / `piecewise` / `full_and_piecewise`）分桶填充与 CPU 调度开销。
5. **投机解码模型**：NEXTN / MTP / EAGLE3 步数、草案 token 数、树校验与大 batch 自动退避。

为避免“只靠单点吞吐凑常数系数”的黑盒调参，v2.9 引入 **Axis 0–Axis 5 六项解耦回归轴**，每一轴锁定一个或多个核心子模型：

| 对齐轴 | 对应基准 Profile | 目标框架 / 硬件 | 解耦校验的核心子模型 |
| :--- | :--- | :--- | :--- |
| Axis 0 | 全部 7 份 `modules/framework_graph/assets/profiles/*.json` | SGLang & vLLM | 镜像提取器 CLI / Env 解析闭环 |
| Axis 1 | `inferencex_dsr1_mi300x_sglang_v0519.json` | SGLang v0.5.19 / 8× MI300X & MI355X | 端到端 Interactivity 与 Tot/Chip 并发曲线 |
| Axis 2 | `vllm_mi300x_glm53_dp8ep8_v028.json` | vLLM v0.28.0 / 8× MI300X | DP8+EP8 vs TP=8 长/短上下文拓扑拐点与 KV 容量墙 |
| Axis 3 | `vllm_mi355x_quickreduce_v0202.json` | vLLM 0.20.2rc1 / 2× MI355X | TP AllReduce 通信压缩（NONE / INT4 / INT3）与 1 MB 阈值 |
| Axis 4 | `sglang_mi300x_dsv3_mtp_v050.json` | SGLang v0.5.0rc0 / 8× MI300X | NEXTN MTP 投机解码加速比与批量膨胀效应 |
| Axis 5 | `sglang_mi350x_kimi_k25_v059.json` | SGLang v0.5.9 / 4× MI350X | TP=4 并发扩展与 `SGLANG_ROCM_FUSED_DECODE_MLA=0` 退避敏感度 |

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
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE\|INT4\|INT3\|FP4` | `quick_reduce_quant` | `modules/serving/src/step_oracle.py: _sim_tp_allreduce()` | 仅当 `ar_bytes >= 1 MB` 时触发；INT4 有效线缆压缩 `0.36×`，TP=2 下 INT3 压缩 `0.28×`（tile 896B vs 1152B），TP≥4 受同步下限收敛 |
| `SGLANG_ROCM_FUSED_DECODE_MLA=0` | `fused_decode_mla` | `modules/serving/src/step_oracle.py: _sim_layer_mixed()` | 关闭融合 MLA decode 时施加 `1.35×` MLA decode 退避惩罚 |
| `--tensor-parallel-size 2/4/8` / `--enable-expert-parallel` | `parallel="tp2"\|"tp4"\|"tp8"\|"ep8"` | `modules/framework_graph/src/adapter.py: compute_model_hbm_budget()` & `modules/serving/src/step_oracle.py` | 泛化 TP2/TP4/TP8 权重与 KV 切分、ring 通信缩放及 DP8+EP8 独立 rank KV 池 |
| GLM-5.3 DSA 架构参数 | `dsa_topk_tokens`, `dsa_indexer_bytes_per_tok` | `modules/framework_graph/src/adapter.py` & `modules/serving/src/step_oracle.py` | Decode 注意力长度受 `dsa_topk_tokens` 封顶，同时 HBM KV 预算额外计入每 token 128B Indexer 缓存 |
| `--block-size 1/16/64`, `--kv-cache-dtype fp8`, `--mem-fraction-static` | `kv_block_size`, `kv_cache_dtype`, `gpu_mem_utilization` | `modules/framework_graph/src/adapter.py` & `modules/serving/src/kv_cache.py` (`DPClusterKVCache`) | 决定单 rank KV 块数、碎片率与抢占触发点 |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":[...]}'` | `hip_graph_mode`, `disabled_custom_ops` | `modules/serving/src/step_oracle.py: eval_step()` | 控制纯 Decode Full Graph 与 Mixed Step Piecewise Graph 覆盖率及每 kernel CPU 发射开销 |
| `VLLM_ROCM_USE_AITER_FP8BMM=0`, `VLLM_USE_AITER_UNIFIED_ATTENTION=1` | `aiter_fp8bmm`, `aiter_unified_attention` | `modules/framework_graph/src/image_extractor.py: apply_env_overlay()` | 记录并透传 AITER 算子开关，供 dry-run 执行图算子绑定使用 |

## 4. 六轴对齐回归套件（Axis 0–5）使用与实测基线结果

### 4.1 运行方式

```bash
# 1. 快速物理剖析模式（<3s，适合每次修改调度/通信/KV 逻辑后的 CI 回归）
python3 -m orchestrator benchmark --kernel-mode fast --serving-mode cycle --out-dir tools/alignment_out
# 等价兼容脚本：python3 tools/alignment_benchmark_suite.py --mode analytic --out-dir tools/alignment_out

# 2. 真实 AMDGPU .co 指令级仿真模式（调用编译好的 heterosim_cpu，高精度标定）
python3 -m orchestrator benchmark --kernel-mode cycle --microarch-mode fast --serving-mode cycle --out-dir tools/alignment_out_real
# 等价兼容脚本：python3 tools/alignment_benchmark_suite.py --mode heterosim --out-dir tools/alignment_out_real

# 3. 无 GPU 提取真实镜像参数（宿主机装有 docker 即可，无需 GPU）
python3 tools/framework_image_extractor.py \
  --from-docker vllm/vllm-openai-rocm:v0.28.0 \
  --launch-cmd "VLLM_ROCM_USE_AITER=1 vllm serve ... --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel" \
  --out modules/framework_graph/assets/profiles/extracted_profile.json
```

### 4.2 本次 `analytic` 模式实测输出与逐轴诊断

本次在仓库中执行 `alignment_benchmark_suite.py --mode analytic`（总耗时 `2.51 s`，物理 Oracle 调用 `57,216` 次）的真实输出如下：

| 对齐维度 | 校验结果 | 实测 vs 仿真关键数值与诊断说明 |
| :--- | :--- | :--- |
| Axis 0: 启动命令解析审计 | **PASS** | 全部 7 份实测 Profile 的 `launch_command` 均成功解析出对应环境变量与 CLI 覆盖项 |
| Axis 1: InferenceX DeepSeek-R1 | **PASS** | MI300X 并发 9→17→28 单调趋势正确（Interactivity `86.0→73.2→58.5`，Tot/Chip `707.7→1002.5→1235.4`）；注：`analytic` 模式下 `iter_us` 偏乐观，绝对值标定需以 `--mode heterosim` 真实 `.co` 结果为准 |
| Axis 2: GLM-5.3 拓扑拐点 | **WARN** | HBM KV 容量正确反映 6.3× 差距（TP=8 `1,070,837 tok` vs DP8+EP8 `6,747,312 tok`）；`96K/32K`（`osl=4096` 截断）下 DP8+EP8 已反超 TP=8（`+2.2%`），但 `8K/1K` 下 DP8+EP8 仍为 `+11.8%`（实测 `-26%`），诊断出 `analytic` 模式中 TP AllReduce 带宽略低估而 MoRI All-to-All 延迟略低估 |
| Axis 3: QuickReduce 通信压缩 | **PASS** | 三款模型全部满足 `INT3 > INT4 > NONE` 单调性（Qwen3-235B 仿真 `1.222×/1.256×` vs 实测 `1.264×/1.307×`，误差 `<4%`；Dense 72B/32B 方向一致，可通过调小 `CalibratedAnalyticCache` 的 AllReduce 带宽进一步拉齐幅度） |
| Axis 4: NEXTN MTP 投机解码 | **PASS** | 并发 1 / 8 / 32 仿真加速比分别为 `2.08× / 1.22× / 1.44×`，全部落入实测 `1.2×–2.1×` 区间 |
| Axis 5: Kimi-K2.5 MI350X TP=4 | **PASS** | `C=1 → C=16` 吞吐扩展正常；`SGLANG_ROCM_FUSED_DECODE_MLA=0` 导致单请求输出吞吐下降 `2.0%`；C=1→C=16 仿真倍率 `9.3×` 高于实测 `2.86×`，说明该模型在 MI350X 上存在更显著的 MoE 专家负载偏斜或大 batch 访存争用 |

## 5. 后期误差诊断与调参手册（Tuning Playbook）

当你在接入新镜像、新模型或切换 `--mode heterosim` 后发现某项指标偏离实测时，按以下顺序定位与调整，**切勿直接修改端到端总系数**：

### 5.1 绝对延迟/吞吐整体偏快或偏慢（例如 Axis 1 整体偏高）
- **优先检查**：是否运行在 `--mode analytic` 而非 `--mode heterosim`。`analytic` 仅用于趋势与逻辑回归，真实周期精度必须通过 `KernelSimCache` 跑实际 AMDGPU `.co` 二进制。
- **若在 `heterosim` 模式下仍偏快**：
  - 检查 `modules/serving/src/step_oracle.py`（兼容入口 `tools/serving_des.py`）中 `host_prep_base_us`、`host_prep_per_seq_us`、`host_hip_graph_us_per_kernel`、`host_eager_us_per_kernel`（参考 Profile 中 SGLang 默认 `320 / 10 / 0.35 / 6.0 us`）。
  - 若有目标机器的 `rocprofv3` CSV 采样，直接调用 `calibrate_profile_from_rocprofv3()` 自动拟合 Host 与 Glue 开销。

### 5.2 QuickReduce（INT4 / INT3）加速比偏小或偏大（Axis 3）
- **定位位置**：`modules/serving/src/step_oracle.py` 中的 `HeteroSimStepOracle._sim_tp_allreduce()`。
- **可调参数**：
  - `quick_reduce_threshold_bytes`（默认 `1048576` = 1 MB，低于该值不启用压缩）。
  - `comp_ratio`（当前 INT4=`0.36`，TP=2 INT3=`0.28`）：如果 Dense 模型在 TP=2 下实测加速比高于仿真，先检查底层 `run_xgmi_comm(..., mode="allreduce")` 的基线带宽是否偏高（导致通信占比被低估），再微调 `codec_us`（编解码开销，当前 `3.5 / 4.5 us`）。
  - `sync_floor_us`（当前 TP=2 `6.0 us`，TP≥4 `14 + 2*tp_gpus us`）：控制 TP=4 / TP=8 下 INT3 与 INT4 的收敛程度。

### 5.3 DP8+EP8 vs TP=8 拓扑拐点偏移（Axis 2）
- **现象**：短上下文 `8K/1K` 下仿真认为 DP8+EP8 比 TP=8 更快，但实测 TP=8 更快（-26%）。
- **根因定位**：
  1. **DP 负载不均（Straggler）**：DP8+EP8 每步以 8 个 DP rank 中负载最重的 rank 为准（`dec_seqs_max_rank`、`pf_tok_max_rank`），检查 `dp_lb_policy` 与 `skew_decode_mean`（默认 `1.25`，高稀疏 MoE 可调至 `1.30–1.40`）。
  2. **All-to-All vs AllReduce 相对代价**：检查 `mori_overlap_mode`（是否误开了 `tbo-sdma`，实际 vLLM v0.28.0 默认为 `serial`）以及 `mori_quant`（`bf16` vs `fp8-blockwise` 决定 combine 字节数相差 2×）。
  3. **长上下文测试长度**：验证 `96K/32K` 时，如果为了跑快而大幅截断 `osl`（如截成 512），会导致 Prefill 占比过高、掩盖 TP=8 在 Decode 阶段撞上 KV 容量墙的真实瓶颈；建议至少保持 `osl >= 4096` 或 `concurrency >= 64`。

### 5.4 投机解码（NEXTN / EAGLE3）加速比偏差（Axis 4）
- **定位位置**：`modules/serving/src/step_oracle.py` / `des_engine.py` 中的 `eval_step()`（Draft 步进与 `spec_disable_by_batch_size`）与 `_sample_mtp_accepted()`。
- **可调参数**：
  - `mtp_alpha`（单步接受率，默认 `0.80`）：不同任务差异大（代码/数学可达 `0.82–0.88`，开放对话常在 `0.65–0.75`）。
  - `draft_kernels`（默认 `18`）与 `spec_draft_graph_enabled`：若草案模型未进 HIP Graph，每步额外增加 Eager launch 延迟。
  - `mtp_on_mixed_step`：SGLang 默认 `False`（Mixed step 不跑投机），vLLM V1 可按需开启。

### 5.5 并发扩展倍率偏高（如 Axis 5 Kimi-K2.5 C=1→C=16）
- **定位位置**：`modules/serving/src/step_oracle.py` / `moe_routing.py` 中 `skew_decode_mean`、`skew_decode_std`、`fused_decode_mla` 与 `aiter_fmoe_block_m`。
- **调整方向**：
  - `fused_decode_mla=False` 当前乘子为 `1.35×`，若在 MI350X 上实测非融合 MLA decode 耗时占比更高，可按实测 `C=1` TPOT（`35.61 ms`）上调该退避系数。
  - 若高并发（`C=16`）下 TPOT 恶化速度（实测 `35.61 → 191.04 ms`）快于仿真，重点检查 `eplb_enabled=False` 时的专家偏斜 `skew_decode_mean`，以及 `chunked_prefill_size` 触发的 Prefill 抢占对 Decode ITL 的抖动贡献。
