# HeteroSim 8 卡环境最高精度仿真（Full-Cycle）端到端工作机制深度解析

> **文档基准（Baseline）**：`HEAD 3d18e8e`（Rounds 0–13 已合入验证）
> **适用范围**：8 卡 AMD Instinct（MI300X / MI325X / MI350X / MI355X）推理集群 `--preset full-cycle` 全周期最高精度仿真（兼顾跨生态 vLLM / CUDA `sm_90`/`sm_100` 离线资产契约适配）
> **路径约定**：全文仅使用仓库相对路径，零宿主绝对路径依赖
> **关联文档**：[ARCHITECTURE.md](./ARCHITECTURE.md) | [ORCHESTRATOR_USAGE.md](./ORCHESTRATOR_USAGE.md) | [HTR_IMAGE_EXTRACTION_ACCURACY_DESIGN.md](./HTR_IMAGE_EXTRACTION_ACCURACY_DESIGN.md) | [SIMULATION_ACCELERATION_DESIGN.md](./SIMULATION_ACCELERATION_DESIGN.md) | [COMMUNICATION_SIMULATION_GUIDE.md](./COMMUNICATION_SIMULATION_GUIDE.md) | [IO_NETWORK_DESIGN.md](./IO_NETWORK_DESIGN.md) | [IO_CALIBRATION_RUNBOOK.md](./IO_CALIBRATION_RUNBOOK.md) | [SIMULATOR_ALIGNMENT_GUIDE.md](./SIMULATOR_ALIGNMENT_GUIDE.md)

## 阅读与审计导读（L4 → L1 端到端走查顺序）

本文面向需要**逐层审计、校验精度边界或推进后续研发**的工程师与 AI Agent，严格按代码实际执行链路 **L4 → L3 → L2 → L1** 组织，并在每一章末尾（`2.6` / `3.5` / `4.5` / `5.5` / `6.6` / `7.5` / `8.5`）及第 10 章诚实记录当前已知不足与量化瓶颈：

1. **先看全局契约与主线（第 1 章）**：确认 `--preset full-cycle` 与 `--accel-tier zero_loss|near_lossless` 的边界、Stage 0→1→2→3→3.5→4 工件 Schema 以及 4e 闭环“防双计费”原则。
2. **自顶向下审计 L4 与 L3（第 2–3 章）**：核查 `des_engine.py` / `step_oracle.py` 如何消费 `image_catalog v2` 6 大域（特别是 `67` 个 capture buckets、`stream_event_graph` Kahn DAG 替代硬编码 `0.65`），以及 `symbolic_tracer.py` 与 `_hydrate_bundle_from_catalog_v2()` 的活跃 MoE 核精准匹配与披露合并逻辑。
3. **审计 L2 翻译与 8 卡跨层锁步（第 4–5 章）**：核查 `.co` ELF `.note`/MessagePack、5 级几何优先级、Comm-IR / `pattern=` / `ADDRTABLE`、Stage 4e 连续 `.co` 锁步构造、`multistream_moe` 统一时钟并发程序及常驻 NDJSON `MicroarchServerPool`。
4. **审计 L1 ABI、控制面与数据面（第 6–8 章）**：逐字节对照 `Inst=48B` / `InstExt=80B` / `MemReq=48B` / `Done=24B` / `AddrRegion=24B` / `WaveBinding=112B` / `HtrbV2Header=64B`、`run_window_cycle()` 6 级流水线、确定性 `SdmaEvent` 提交、`CpuBackend::advance()` 7-Stage 两级线性桶排序与 Bit-Exact 证明、`FabricFeedbackBackend` NUNA 双模型累加（Round 8 `nuna_total_pen` 修复）。
5. **落地核查、诚实基线与改进路线（第 9–10 章）**：直接执行 9.2 节消融与回归命令对照 Rounds 0–13 基线，通过 `hsim.execution_disclosure.v1` 定位已知回退与偏差（含 `alignment_report.md` 诚实 FAIL 项），按 P0→P2 路线图排期闭环。

## 目录

- [第 1 章：8 卡最高精度仿真（Full-Cycle）架构全景与编排主线](#第-1-章8-卡最高精度仿真full-cycle架构全景与编排主线) — *全景与编排*
- [第 2 章：L4 Serving 离散事件仿真（DES）与高并发批调度机制](#第-2-章l4-serving-离散事件仿真des与高并发批调度机制) — *L4 Serving DES*
- [第 3 章：L3 框架计算图、离线符号执行与 `image_catalog v2` 深度提取水合](#第-3-章l3-框架计算图离线符号执行与-image_catalog-v2-深度提取水合) — *L3 图与镜像提取*
- [第 4 章：L2 算子绑定、`.co` 反汇编剖析、CFG + Comm-IR 与访存模式提取](#第-4-章l2-算子绑定co-反汇编剖析cfg--comm-ir-与访存模式提取) — *L2 算子绑定与 ISA*
- [第 5 章：L2 8 卡跨层锁步（4e Lockstep）、统一多流 MoE 与 IO 协同仿真](#第-5-章l2-8-卡跨层锁步4e-lockstep统一多流-moe-与-io-协同仿真) — *L2 8 卡锁步与多流*
- [第 6 章：L1 HTR IR 语义规范、ABI 内存布局与 `.htrb` v2 零拷贝加载](#第-6-章l1-htr-ir-语义规范abi-内存布局与-htrb-v2-零拷贝加载) — *L1 HTR IR 与 ABI*
- [第 7 章：L1 控制面微架构执行引擎（CU 流水线、多流调度、事件因果与推进算法）](#第-7-章l1-控制面微架构执行引擎cu-流水线多流调度事件因果与推进算法) — *L1 控制面引擎*
- [第 8 章：L1 数据面（7-Stage 并行内存层次）、多卡 Fabric/NUNA 反馈与确定性证明](#第-8-章l1-数据面7-stage-并行内存层次多卡-fabricnuna-反馈与确定性证明) — *L1 数据面与 Fabric*
- [第 9 章：8 卡高精度仿真的逐层核查方法与诚实披露体系](#第-9-章8-卡高精度仿真的逐层核查方法与诚实披露体系) — *核查与诚实披露*
- [第 10 章：当前仿真器的系统性不足与下一步改进路线图](#第-10-章当前仿真器的系统性不足与下一步改进路线图) — *不足与路线图*

---

## 第 1 章：8 卡最高精度仿真（Full-Cycle）架构全景与编排主线

本章梳理 HeteroSim 4 层联合仿真器在最高精度模式（`--preset full-cycle`）下的顶层配置契约、Stage 0→1→2→3→4 编排闭环、各层工件 Schema 契约，以及 8 卡 DeepSeek-R1 671B（EP8 / TP8，MI300X `8×GPU×8 XCD×38 CU`）高并发（`C=1024–4096`）端到端数据流全景。

### 1.1 `--preset full-cycle` 配置契约与执行边界

顶层入口为 `orchestrator/cli.py`（子命令 `run`、`compare`、`benchmark`、`inspect`），预设解析由 `orchestrator/config.py` 中的 `MODE_PRESETS`、`PRESET_DEFAULTS` 和 `resolve_pipeline_config()` 完成；所有契约数据类定义在 `contracts/schemas.py`（当前 `SCHEMA_VERSION = "3.0"`）。

**严格概念边界说明**：
- **预设（Preset）**控制 4 个模块默认执行模式与高精度子系统开关，合法取值为 `full-cycle` 与 `full-fast`（`orchestrator/config.py:10-53`）。并不存在名为 `fast` 的 preset；`fast` 是单模块粒度模式值（通过 `--modes` 或 `--framework-mode`/`--kernel-mode`/`--microarch-mode`/`--serving-mode` 指定）。
- **加速层级（Acceleration Tier）**通过 `--accel-tier zero_loss|near_lossless` 独立控制（`orchestrator/cli.py:124-129`），默认值为 `zero_loss`（零精度损失，关闭所有有损代理）；仅当显式传入 `--accel-tier near_lossless` 时，CLI 才会设置环境变量 `HSIM_ACCEL_TIER=near_lossless` 与 `HSIM_ENABLE_L4_SURROGATE=1`，启用 L4 M3 分段代理模型（`≤ 1.0%` 微损预算 + 5% 精确审计 + 熔断回退），并在运行结束后由 `_merge_surrogate_disclosures_into_e2e()`（`orchestrator/cli.py:216-237`）将代理披露合并回 `e2e_report.json`。

| 配置项 / 字段 | `full-cycle`（默认最高精度） | `full-fast`（快速解析基线） | `--accel-tier near_lossless`（叠加选项） | 定义位置 |
| :--- | :---: | :---: | :---: | :--- |
| `modes.framework_graph` | `cycle` | `fast` | 保持所选 preset | `orchestrator/config.py:11-22` |
| `modes.kernel_isa` | `cycle` | `fast` | 保持所选 preset | `orchestrator/config.py:11-22` |
| `modes.microarch` | `cycle` | `fast` | 保持所选 preset | `orchestrator/config.py:11-22` |
| `modes.serving` | `cycle` | `fast` | 保持所选 preset | `orchestrator/config.py:11-22` |
| `io_mode` | `microarch` | `scalar` | 保持所选 preset | `orchestrator/config.py:31-52` |
| `io_algo` | `autotune` | `auto` | 保持所选 preset | `orchestrator/config.py:31-52` |
| `enable_cosim` | `True` | `False` | 保持所选 preset | `orchestrator/config.py:34,46` |
| `fabric_topology` | `True` | `False` | 保持所选 preset | `orchestrator/config.py:35,47` |
| `all_loops` | `True` | `False` | 保持所选 preset | `orchestrator/config.py:36,48` |
| `with_microscope` | `True` | `False` | 保持所选 preset | `orchestrator/config.py:37,49` |
| `strict_layer_trace` | `True` | `False` | 保持所选 preset | `orchestrator/config.py:38,50` |
| `lockstep_layer` | `True` | `False` | 保持所选 preset | `orchestrator/config.py:39,51` |
| `lockstep_scope` | `"both"`（Prefill+Decode） | `"decode"` | 保持所选 preset | `orchestrator/config.py:40,52` |
| `l2_warm_residency` | `True` | `True`（`PipelineConfig` 默认） | 保持所选 preset | `contracts/schemas.py:317` |
| `multi_stream_overlap` | `True` | `True`（`PipelineConfig` 默认） | 保持所选 preset | `contracts/schemas.py:318` |
| `lockstep_megamoe_fused` | `"auto"`（仅 MI355X 启用） | `"auto"` | 保持所选 preset | `contracts/schemas.py:312` |
| `lockstep_full_grid` | `False`（按 XCD 代表 CTA + `io_scale`） | `False` | 保持所选 preset | `contracts/schemas.py:311` |
| `HSIM_ENABLE_L4_SURROGATE` | 未设置（`zero_loss`） | 未设置（`zero_loss`） | `"1"`（启用 M3 代理） | `orchestrator/cli.py:242-251` |

> **CLI 覆写优先级**：`PipelineConfig` 默认值 < `--config` JSON < `--preset` < `--modes` < 逐模块 `--*-mode` < 具体开关（如 `--no-lockstep-layer`、`--full-grid`、`--megamoe-fused on|off`、`--lockstep-addr-trace`、`--sglang-src`、`--dryrun-pack-dir`）。`contracts/schemas.py:47-84` 对所有顶层契约对象执行主版本强校验（主版本不匹配抛 `ValueError`，次版本差异触发 `DeprecationWarning`）。

### 1.2 Stage 0→1→2→3→4 端到端闭环架构与工件契约

`HeteroSimOrchestrator.run()`（`orchestrator/pipeline.py:1672-1753`）与批量矩阵模式 `run_matrix()`（`orchestrator/pipeline.py:1755-1900`）按以下五个逻辑阶段串联全栈：

```mermaid
flowchart TD
    S0["Stage 0: 离线镜像提取与安全解包 (hsim_image_ingest.py v2.0.0 / safe_catalog_unpack.py)"]
    S1["Stage 1: L3 框架计算图与符号执行 (build_framework_bundle + _hydrate_bundle_from_catalog_v2)"]
    S2["Stage 2: L2 算子预言机与 L1 微架构初始化 (create_operator_oracle + build_system_topology)"]
    S3["Stage 3: L4 Serving 离散事件仿真 (SingleNodeServingDES + HeteroSimStepOracle)"]
    S3M["可选 M3 分段代理 (PiecewiseStepSurrogate, 仅 --accel-tier near_lossless)"]
    S35["Stage 3.5: 微观显微镜与 4e 锁步汇总 (4b/4c/4d + 4e_lockstep_layer)"]
    S4["Stage 4: 统一报告聚合与诚实披露 (_finalize_report + G3 敏感性区间)"]

    S0 -->|"image_catalog.json (v2) + kernel_store.json + co/*.co + dryrun/"| S1
    S1 -->|"01_framework_bundle.json (FrameworkBundle 3.0)"| S2
    S1 -->|"01_symbolic_ops.csv (55 算子)"| S4
    S2 -->|"OperatorOracle (KernelSimCache + SystemTopology + CommPolicy)"| S3
    S3 <-->|"eval_step() / query()"| S3M
    S3 <-->|"eval_lockstep_layer_closed_loop() (4e 真实 .co 闭环)"| S2
    S3 -->|"02_serving_report.json (ServingMetricsReport 3.0)"| S35
    S35 -->|"microscope_report.json + lockstep_layer_report.json + Perfetto"| S4
    S4 -->|"e2e_report.json + e2e_report.md"| OUT["审计与分析产物"]
```

各阶段核心输入、输出工件文件名与关键 Schema 版本总表：

| 阶段 | 负责模块 / 入口 | 关键输入 | 持久化工件文件名 | 关键 Schema / 版本 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | `tools/hsim_image_ingest.py` (`SCRIPT_VERSION = "2.0.0"`), `tools/ingest_adapters.py`, `tools/safe_catalog_unpack.py` | Docker 镜像 / rootfs / 已提取目录 + 可选 `sglang_srt_src.tar.gz` | `image_catalog.json`, `kernel_store.json`, `co/*.co`, `dryrun/*`, `sglang_kernels_registry.json` | `hsim.image_catalog.v2`（兼容 `v1`）、`hsim.kernel_store.v1`、`hsim.stream_event_graph.v1`、`hsim.memory_patterns.v1`、`hsim.host_launch_specs.v1`、`hsim.execution_disclosure.v1` |
| **Stage 1** | `modules/framework_graph/src/pipeline.py::build_framework_bundle()` + `orchestrator/pipeline.py::_hydrate_bundle_from_catalog_v2()` | `PipelineConfig`, `model_spec`, `profile`, `HSIM_IMAGE_CATALOG_DIR`, `l4_context` | `01_framework_bundle.json`, `01_symbolic_ops.csv`（仅符号追踪有行时产出） | `FrameworkBundle` `schema_version = "3.0"`；内嵌 `execution_graph` `schema_version = "1.3"` |
| **Stage 2** | `modules/kernel_isa/create_operator_oracle()` + `contracts/topology.py::build_system_topology()` | `FrameworkBundle`, `kernel_manifest.json`, `HSIM_CUSTOM_HW_JSON`, 通信策略与 hints | 内存态 `OperatorOracle`（可选持久化 SQLite WAL `PersistentSimCache`） | `TraceJob` / `MicroarchMetrics` / `KernelCostReport` `schema_version = "3.0"` |
| **Stage 3** | `modules/serving/src/des_engine.py::SingleNodeServingDES` + `step_oracle.py::HeteroSimStepOracle` | `FrameworkBundle`, `WorkloadSpec`, `OperatorOracle`, 可选 `PiecewiseStepSurrogate` | `02_serving_report.json` | `WorkloadSpec` / `ServingMetricsReport` `schema_version = "3.0"` |
| **Stage 3.5** | `orchestrator/pipeline.py::_run_stage35_microscope()` | `ServingMetricsReport`, `FrameworkBundle`, 预计算 4e 闭环锁步结果或独立运行 | `microscope/microscope_report.json`, `microscope/4e_lockstep_layer/lockstep_layer_report.json`, Perfetto JSON | `hsim.microscope_report.v1` |
| **Stage 4** | `orchestrator/pipeline.py::_finalize_report()` | 各阶段摘要、`execution_disclosures`（L4→L3→L2→L1）、G3 敏感性区间 | `e2e_report.json`, `e2e_report.md` | `E2EPipelineReport` `schema_version = "3.0"` + `hsim.execution_disclosure.v1` |

> **4e 闭环与防重复计费机制**：在 `full-cycle` 模式下，Stage 2 初始化 `OperatorOracle` 时即注入从 `bundle.execution_graph` 提取的 `lockstep_comm_policy` 与 `lockstep_comm_hints`（`orchestrator/pipeline.py:723-815`）。Stage 3 执行 `eval_step()` 时，若 `lockstep_covers_phase` 为真，`_sim_layer_mixed()` 会传参 `skip_strict_comm_for_lockstep=True`，跳过逐算子冗余微架构通信，仅保留 QuickReduce inline codec 与 64B barrier 等未被 4e 覆盖的开销（`modules/serving/src/step_oracle.py:2409-2455`），再由 `eval_lockstep_layer_closed_loop()` / `apply_lockstep_closed_loop()` 注入真实 C++ `.co` 锁步反馈（XCD→IOD 排队、ARRIVAL skew、L2/MALL 跨核驻留）。若 4e 失败或拒接，立即按需回退重新执行逐算子通信路径，保证**零双计费、零静默漏算**。

### 1.3 8 卡主场景端到端数据流全景（DeepSeek-R1 671B × MI300X）

以仓库默认主力场景 **DeepSeek-R1 671B / EP8（或 TP8）/ MI300X / `C=1024–4096`** 为例，硬件与负载关键参数来自 `contracts/topology.py:30-79` 与 `orchestrator/pipeline.py:660-721`：

- **物理拓扑（MI300X 8 卡单节点）**：单卡 `8 XCD × 38 CU = 304 CU`，`4 IOD`（`2 XCD/IOD`），主频 `2.10 GHz`，`192 GB HBM3`（`5300 GB/s` 峰值，8 栈 128 通道，流效率 `0.85`），`L2 = 4 MB/XCD × 8 = 32 MB`，`MALL (Infinity Cache) = 256 MB`（`L2+MALL` 合计 `288 MB` 参与 L4 暖驻留估算）。片间 `7` 条直连 `xGMI3` 链路（`64 GB/s` 原始单向，线效 `128/170`，单跳传播 `0.45 us`，`64 KiB` credit 窗口）。
- **并行与模型特征（EP8）**：`world_size = 8`，`attn_tp = 1`，`dp_size = 8`（DP-Attention），`ep_size = 8`，`moe_tp = 1`。256 个路由专家均分至 8 卡（每卡 32 物理专家，启用 EPLB 时叠加冗余槽位）；每次前向 `topk = 8`，共享专家与路由专家在 `SGLang` 源码支持 `alt_stream` 时通过 `alt_shared` 并发。
- **高并发数据流（`C=1024–4096`）**：
  1. **L3**：由 `symbolic_tracer.py` 符号执行镜像 `sglang_srt_src.tar.gz` 中的 `DeepseekV2DecoderLayer.forward()`，产出 55 行参考算子序列，同时生成 `hsim.stream_event_graph.v1`（含 `main`/`comm`/`alt_shared` 及可选 `kv_xfer` 流）与 `graph_capture_and_jit`（67 个 capture buckets：`[1..512]`）。随后 `_hydrate_bundle_from_catalog_v2()` 从 5,285 核 `image_catalog v2` 补齐缺失域，并通过活跃 MoE 核精准匹配防止误触发 `persistent_ticket`。
  2. **L4**：`SingleNodeServingDES` 按 `dp_lb_policy` 将请求分派至 8 个独立 DP Rank 调度器；每步对各 Rank 的 Decode/Prefill 批 token 计算 `raw_tokens_rank`：`≤ 512` 走 HIP Graph Replay（`replay_launch_overhead_cyc`），**超过 `512`（如 `513`、`1024`、`4096`）触发 `graph_bucket_overflow=True` 并切换 Eager Fallback**（`eager_fallback_launch_overhead_cyc`，缺省 `6000` 周期）。
  3. **L2/L1**：每步唯一 `(q_tot, q_tot_rank, q_dec, ..., graph_mode, use_mtp)` 键经 `step_memo`（singleflight 去重）穿透至 `KernelSimCache`（及可选 SQLite WAL L2 持久缓存）与 `heterosim_cpu`（支持 `--server` 批量 NDJSON RPC 与 Round 13 智能自动 OpenMP 线程上限）。8 卡连续层锁步（4e）在 C++ 同钟引擎内完成跨 XCD/IOD/xGMI3 争用与跨核 L2/MALL 驻留评估。

---

## 第 2 章：L4 Serving 离散事件仿真（DES）与高并发批调度机制

L4（`modules/serving/src/`）负责在真实框架调度语义下模拟请求到达、准入控制、KV 分页与前缀复用、重计算抢占、批步推进与指标聚合。`cycle` 模式对应 `SingleNodeServingDES`（`des_engine.py`），多节点 PD 分离对应 `DisaggregatedPDServingModel`（`pd_disagg.py`）。

### 2.1 请求生命周期与稳态窗口聚合

```mermaid
stateDiagram-v2
    [*] --> Arrived: "未来到达堆 pop (closed-loop 并发补货 / open-loop 泊松到达)"
    Arrived --> Waiting: "dp_lb_policy 选定 dp_rank, 检查 prefix eviction miss"
    Waiting --> Prefill: "can_admit() 且 ensure_request_blocks() 通过"
    Prefill --> Prefill: "Chunked Prefill 推进 chunk_budget (剩余 > 0)"
    Prefill --> Decode: "prefilled_tokens >= isl (记录 TTFT 与首 token)"
    Decode --> Decode: "MTP/EAGLE 投机采样发射 emit tokens, 记录逐 token ITL"
    Prefill --> Preempted: "统一预算/KV 不足触发抢占"
    Decode --> Preempted: "KV high_watermark 溢出 (recompute_lifo / retract_batch)"
    Preempted --> Waiting: "释放私有 KV & 减共享 refcount, 保留 generated_tokens, 插回队首"
    Decode --> Completed: "generated_tokens >= osl, 释放 KV 并触发 closed-loop 新请求"
    Completed --> [*]
```

- **稳态窗口无偏统计**（`des_engine.py:303-305, 650-715`）：当 `completed` 达到 `warmup_reqs` 时开启 `[win_start_ms, win_end_ms]`，在进入 drain-tail 前关闭，避免排空尾部低并发拉低吞吐或扭曲并发度。
- **核心输出指标口径**（`des_engine.py:678-790`）：
  - `ttft_p50_ms / p90 / p99`：稳态窗内完成请求的 `first_token_ms - arrival_ms` 向上取整分位数。
  - `itl_mean_ms / p50 / p90 / p99`：每次 Decode 步按 `emit` 均分 `(t_now - last_token_ms) / emit`，写入 `array('f')` 紧凑缓冲（总样本超 `2,000,000` 时按均匀 `stride` 下采样以压制内存峰值，Round 12/13 实测 `C=4096` 稳态 `peak_rss` 仅 `36.4–72.5 MB`）。
  - `interactivity`：`1000.0 / mean_itl`（tok/s/user）。
  - `out_tok_s_gpu` / `tot_tok_s_gpu`：稳态窗产出 token /（输入+产出 token）除以 `(wall_s × world_size)`。
  - 附加诊断：`graph_hit_pct`、`piecewise_pct`、`graph_replay_steps`、`eager_fallback_steps`、`preemptions`、`recomputed_tokens`、`peak_kv_pct`、`dp_imbalance_ratio`、`moe_straggler_skew`、`avg_comm_share_pct`。

### 2.2 `des_engine.py` 迭代调度主循环与策略差异

- **输入**：`mode`（`closed-loop|open-loop`）、`concurrency` / `qps`、`num_requests`、`isl` / `osl`、`workload_dist`（`fixed|inferencex|gamma`）、`prefix_hit_rate`、`warmup_reqs`。
- **内部实现要点**：入口先做**最小请求 KV 可容纳性快速失败校验**（`des_engine.py:165-183`），防止死循环。支持两种真实框架调度语义：
  - `unified_chunked`（vLLM V1 风格）：**Decode-First** 保护 ITL，剩余 token 预算先给运行中 Chunked Prefill，再准入等待队列；默认关闭动态 `new_token_ratio`。
  - `prefill_prioritized_chunked`（SGLang 风格）：**Prefill-First** 保护 TTFT，配合 `dp_attn_sync_mode="mode_align"`（任一 rank 跑 prefill 且未开 mixed-chunk 时全体对齐，确保纯 Decode 步保持 100% Full HIP Graph）与动态 `new_token_ratio`（健康时每步 `-0.005` 衰减至 `min_new_tok_ratio`，发生抢占时 `+0.15` 抬升至上限 `1.0`）。

```python
# des_engine.py::SingleNodeServingDES.run() 主循环精简伪码
while len(completed) < num_requests:
    # 1. 推进到达堆：按 dp_lb_policy (round_robin|shortest_queue|minimum_tokens|cache_aware) 分派 dp_rank
    while future_arrivals and future_arrivals[0].arrival_ms <= t_now:
        req = heappop(future_arrivals)
        req.dp_rank = _select_dp_rank(req, dp_ranks, running_map, waiting, rr_counter)
        if prefix_cache_enabled and kv_cluster.pool(req.dp_rank).consume_eviction_miss(req.prefix_group):
            req.prefilled_tokens = 0   # 该前缀曾被 LRU 驱逐，退回完整 prefill
        waiting.append(req)

    if win_start_ms is None and len(completed) >= warmup_reqs:
        win_start_ms = t_now
    if queue_policy == "lpm" and waiting_dirty:
        waiting.sort(key=lambda r: (0 if r.preempt_count > 0 else 1, -r.prefix_hit_tokens, r.arrival_ms))

    # 2. 按独立 per-DP-rank 调度器分配本步 Decode / Prefill 批次
    if policy == "unified_chunked":
        # vLLM V1: Decode 优先 -> 运行中 Prefill -> 新准入 Waiting
        schedule_decode_first_per_rank(per_rank_budget, kv_cluster, running_map, waiting)
    else:
        # SGLang: 新准入 Waiting -> 运行中 Prefill -> (mode_align 门控下) Decode
        schedule_prefill_first_per_rank(per_rank_budget, kv_cluster, running_map, waiting)

    # 动态 new_token_ratio 负反馈控制（SGLang 默认开启）
    if dynamic_new_tok_ratio:
        cur_new_tok_ratio = min(1.0, max(init_r, cur_new_tok_ratio + 0.15)) if any_retract else max(min_r, cur_new_tok_ratio - 0.005)

    if pf_tokens_step == 0 and dec_seqs_step == 0:
        handle_deadlock_or_preempt_victim_or_jump_arrival()

    # 3. 经 StepOracle（或可选 M3 Surrogate）评估单步耗时
    step_info = oracle.eval_step(
        dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
        avg_dec_kv, avg_pf_kv, skew_factor=_sample_skew(...), rank_pf=rank_pf, rank_dec=rank_dec,
    )
    dt_ms = step_info["step_ms"] + (eplb_overhead_ms if eplb_due else 0.0)
    t_now += dt_ms

    # 4. 推进 Prefill（重计算不覆盖 first_token_ms 与 last_token_ms，以真实体现抢占 ITL 尖峰）
    advance_prefills(scheduled_prefills, t_now, in_steady_window)
    # 5. 推进 Decode（随机 MTP 接受步长: eff_alpha = min(0.97, 1 - (1 - alpha)^sqrt(topk))）
    finished = advance_decodes(active_decodes, step_info["use_mtp"], t_now, in_steady_window)
    # 6. 退休请求、释放 KV、closed-loop 补货新请求并检查稳态窗结束
    retire_and_respawn(finished, kv_cluster, t_now, in_steady_window)
```

### 2.3 Paged KV Cache、MoE 路由倾斜与 PD 分离路径

1. **Paged KV Cache 与前缀复用**（`modules/serving/src/kv_cache.py`）：
   - `Request`（`kv_cache.py:13-53`）使用 `dataclass(eq=False)` 区分私有块 `kv_blocks_held` 与共享前缀引用 `shared_prefix_group`/`shared_prefix_blocks`；发生抢占时设 `recompute_target_tokens = isl + generated_tokens`，保留已流式输出的 `generated_tokens`。
   - `KVCachePool`（`kv_cache.py:55-225`）以 `total_blocks = max_tokens // block_size` 和 `high_watermark`（默认 `0.95`）管理单 DP Rank 物理显存：共享前缀采用 `refcount` 保护与 `last_touch` LRU 驱逐；被驱逐的 `prefix_group` 记录进 `_evicted_prefix_groups`，后续同组请求通过 `consume_eviction_miss()` 触发真实 Cache Miss。
   - `DPClusterKVCache`（`kv_cache.py:228-295`）为每个 DP Rank 维护独立 `KVCachePool`，真实刻画分片碎片、前缀亲和与跨卡不均衡；准入 `can_admit()` 预留 `rem_gen × new_token_ratio × 0.15 × conservativeness` 增长余量。

2. **8 卡 EP8 路由倾斜与 Persistent 缓解**（`modules/serving/src/moe_routing.py` + `step_oracle.py:904-1095`）：
   - 零经验拟合参数：专家热度服从 Zipf 幂律 $p_r \propto r^{-\alpha}$（默认 $\alpha=0.45$）。
   - **无 EPLB 静态放置**（`moe_routing.py:239-294`）：使用有限总体方差修正（FPC）与热点专家硬下界 $p_{\text{hot}}$ 计算最重 GPU 载荷份额 $p_{\max}$。
   - **EPLB 动态均衡**（`_eplb_pack_slots()`，`moe_routing.py:114-169`）：精确复现 DeepSeek-V3 贪心比例复制（选 $\arg\max_r p_r/m_r$ 放置 $R$ 个冗余槽位）+ 容量受限 LPT（Longest-Processing-Time-first）装箱。
   - **极值 Straggler 顺序统计**：采用 Acklam 有理逼近（误差 `< 1.15e-9`）与 Blom 正态次序统计量 $E[\max(Z_1,\dots,Z_{k_{\text{eff}}})]$ 给出瓶颈卡 `bottleneck_tokens`、`active_exp_local` 与连续 `straggler_skew`。
   - **Persistent MoE 有界缓解**（`step_oracle.py:904-964, 1069-1095`）：`wave_quantized` 因子为 `1.0`；仅当活跃 MoE 路径确认启用 `persistent_tile`（如 FlyDSL tile 流水线）或 `persistent_ticket` 时，对超出 `1.0` 的倾斜尾部分别乘以 `0.65` 与 `0.55`（下限钳位 `0.35`），即 $\text{skew}_{\text{mit}} = 1 + (\text{skew}_{\text{raw}} - 1) \times f$，并强制记录 `l4.moe_persistent_straggler_mitigation` 披露。

3. **PD 分离路径**（`modules/serving/src/pd_disagg.py`）：
   - 当 `--deployment-mode pd_disaggregated` 时启用 `DisaggregatedPDServingModel`，拆分为独立 Prefill Pool（`num_p_inst × prefill_parallel`，关闭 MTP）与 Decode Pool（`num_d_inst × decode_parallel`，纯 Full HIP Graph 零 Prefill 阻塞）。
   - `compute_kv_transfer_bytes()`（`pd_disagg.py:42-56`）精确计算 MLA（`L × ((kv_lora + qk_rope) × kv_bpe + dsa_idx)`）或 GQA KV 字节量，并委托给注入的 L2 `OperatorOracle.run_collective_io(..., mode="pd_kv_transfer", protocol="rdma")` 执行逐网卡导轨（1 NIC/GPU）流级/包级仿真，支持 `layer_pipelined`（仅暴露最后 1 层 RTT 尾延迟）与 `bulk` 两种模式。
   - 三级流水线流量守恒：$\lambda_{\text{cluster}} = \min(\lambda_P, \lambda_{\text{KV}}, \lambda_D)$，同步导出 `prefill_util`/`kv_rdma_util`/`decode_util` 与 `bottleneck_stage`，并提供 `recommend_pd_split()` 枚举最优 `(P, D)` 节点切分。

### 2.4 `HeteroSimStepOracle.eval_step()` 完整拆解与伪码

`HeteroSimStepOracle`（`modules/serving/src/step_oracle.py:212-2699`）是连接 L4 调度与 L2/L1 微架构的核心桥梁。其关键消费接口包括：

| 消费的 `image_catalog v2` 域 | 消费函数与行号 | 核心机制与回退保护 |
| :--- | :--- | :--- |
| **`graph_capture_and_jit`** | `_resolve_graph_capture_policy()` (`step_oracle.py:801-901`)、`eval_step()` (`2155-2182`)、`_eval_step_exact()` (`2482-2523`) | 读取 67 个 `capture_buckets`（`[1..512]`）及 `replay_launch_overhead_cyc` / `eager_fallback_launch_overhead_cyc`。`512→513` 触发 `graph_bucket_overflow=True` 切换 Eager（无显式 eager 周期时溢出默认 `6000` 周期），按 GPU `clock_ghz` 换算为 `launch_overhead_us` 叠加进 `dispatch_us`。缺失 spec 时记录 `l4.graph_capture_default_fallback`。 |
| **`comm_micro_mechanisms`** | `_resolve_custom_ar_thresholds()` (`step_oracle.py:966-987`) | 读取 `one_to_two_stage_threshold_bytes`（缺省 `524288` B）与 `quick_reduce_threshold_bytes`（缺省 `1048576` B），注入 AllReduce `io_meta` 驱动 1-stage/2-stage 与 QuickReduce 协议切换。 |
| **`stream_event_graph`** | `_compute_stream_graph_overlap_us()` (`step_oracle.py:84-210`)、`_apply_layer_micro_overlap()` (`989-1037`) | 存在合法 `hsim.stream_event_graph.v1` DAG 时，按同流 FIFO 序 + 跨流 `record_events → wait_events` 边执行 Kahn 拓扑排序与最长关键路径 Makespan，输出 `max(0, serial_sum - critical_path)`，**彻底替代硬编码 `0.65`**（`_used_tbo_065_fallback = False`）；仅当图缺失/为空/含环时回退 `min(shared, routed) * 0.65` 并记录 `l4.tbo_heuristic_overlap_065`。 |
| **`kernel_geometry_v2` / `persistent_moe_scheduling`** | `_resolve_moe_scheduling_mode()` (`step_oracle.py:904-964`) | 按 `persistent_moe_scheduling`（已由 `pipeline.py` 严格基于活跃 MoE 核匹配）解析 `wave_quantized` / `persistent_tile` / `persistent_ticket`。 |

```python
# step_oracle.py::HeteroSimStepOracle.eval_step() & _eval_step_exact() 关键主流程伪码
def eval_step(dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank, avg_dec_kv, avg_pf_kv, skew_factor, rank_pf, rank_dec):
    # 1. 判定阶段、MTP 投机开关 (spec_disable_by_batch_size) 与每 rank raw_tokens_rank
    use_mtp = (self.mtp_k > 0) and (not spec_disabled_by_bs) and (is_pure_decode or (is_mixed and mtp_on_mixed))
    dec_q_len = (1 + self.mtp_k) if use_mtp else 1
    raw_tokens_rank = dec_bs_local * dec_q_len + pf_tok_max_rank

    # 2. 解析 graph_capture_and_jit 策略与 bucket pad（每 GPU / DP rank 独立 capture）
    gc_policy = self._resolve_graph_capture_policy()
    if cfg_gmode not in ("none", "eager", "") and is_pure_decode:
        pb_rank = pad_to_hip_graph_bucket(raw_tokens_rank, gc_policy["capture_buckets"])
        if pb_rank is not None:
            graph_mode = "full_graph" if cfg_gmode in ("full_decode_only", "full_and_piecewise") else "piecewise"
            padded_tokens_rank = pb_rank
        else:
            graph_mode = "eager"   # 例如 67 buckets 最大 512，513 触发 eager fallback!

    # 3. 若启用 --accel-tier near_lossless，经 M3 分段代理拦截（5% 审计回调用 exact_fn）
    if self.surrogate is not None:
        return self.surrogate.query(features, exact_fn=self._eval_step_exact, ...)
    return self._eval_step_exact(...)

def _eval_step_exact(...):
    # 4. 构造量化缓存键 memo_key（strict_trace 下用精细网格）+ singleflight 锁去重并发调用
    memo_key = (q_tot, q_tot_rank, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew, q_rank_spread, graph_mode, use_mtp)
    if memo_key in self.step_memo:
        return self.step_memo[memo_key]

    # 5. 判断 Stage 4e 闭环锁步是否覆盖当前 phase（覆盖时跳过冗余逐算子通信防双计费）
    lockstep_covers_phase = (cache.lockstep_layer and active_gpus >= 2 and scope_matches(ls_phase) and oracle_mode == "cycle")
    d_layer = _sim_layer_mixed("dense", ..., skip_strict_comm_for_lockstep=lockstep_covers_phase)
    m_layer = _sim_layer_mixed("moe",   ..., skip_strict_comm_for_lockstep=lockstep_covers_phase)
    # 内部 _eval_graph_layer() 调用 _apply_layer_micro_overlap() 执行 Kahn DAG 重叠计算
    lm_head_us = _sim_gemm(lm_tok_rank, vocab_local, H)
    sample_us  = _glue_stream(arch, lm_tok_rank * vocab_local * 2, tag="sample_verify")

    # 6. 统一 Stage 4e 跨层连续真实 .co 锁步闭环反馈（失败则按需回退逐算子通信）
    if cache.lockstep_layer:
        fb_4e = cache.eval_lockstep_layer_closed_loop(phase=ls_phase, batch_tokens=ls_tok, skew_factor=ls_skew, ...)
        if fb_4e["valid"]:
            tot_proj, tot_attn, tot_ffn, tot_glue, tot_comm, tot_l2_saved_us = apply_lockstep_closed_loop(d_layer, m_layer, n_d, n_m, fb_4e)
    if lockstep_covers_phase and not lockstep_applied:
        tot_comm = recompute_strict_per_op_comm()

    # 7. 计算派发开销：基础 per-kernel host 开销 + graph_capture_and_jit 周期级阶跃开销
    dispatch_us = kernels_target * per_k_us
    gc_bucket_overflow = bool(gc_buckets and raw_tokens_rank > max(gc_buckets))
    if apply_gc_launch:
        launch_cyc = gc_replay_cyc if graph_mode == "full_graph" else (gc_eager_cyc or (6000 if gc_bucket_overflow else 0))
        dispatch_us += launch_cyc / (gpu_clk_ghz * 1000.0)

    # 8. 叠加 MTP Draft、PP>1 P2P、DP-Attention 同步、Host Overlap Scheduler
    gpu_us = tot_proj + tot_attn + tot_ffn + tot_glue + tot_comm + dispatch_us + mtp_draft_us + dp_sync_us
    step_us = (max(gpu_us, host_prep_us) + host_sync_us) if overlap_scheduler else (gpu_us + host_prep_us + host_sync_us)
    return cache_and_return(memo_key, step_us, comps, graph_replay_flags)
```

### 2.5 可选 M3 `PiecewiseStepSurrogate`（`step_surrogate.py`）

> 说明：在项目分层加速设计中，M3 分段代理属于 **Layer 2 有损微损加速（`--accel-tier near_lossless`，默认关闭）**，运行于 L4 `step_oracle.py` 拦截层。

1. **7 类不连续拐点隔离元组**（`regime_key()`，`step_surrogate.py:500-611`）：
   `(mode, bucket_id, tbo_on, qr_on, spec_on, oneshot_bucket, wave_tier)`
   其中 `mode = (phase, graph_mode, skew_explicit, rank_spread)`，共隔离 7 类物理/框架拐点：
   - **① phase / graph_mode / skew / rank_spread**（纯 Decode / 混合 / 纯 Prefill、Full Graph / Piecewise / Eager、显式 skew 覆写隔离、DP 负载方差分桶）；
   - **② HIP Graph Capture Bucket**（`bucket_id`：命中桶 ID、`> max_bucket` 与未命中严格分离）；
   - **③ TBO / DBO 激活阈值**（`tbo_min_batch_size` / `dbo_decode_token_threshold`）；
   - **④ QuickReduce 与 1→2 stage 通信字节阈值**（`qr_on` 位掩码）；
   - **⑤ Speculative `disable_by_batch_size` 开关**（`spec_on` 位掩码）；
   - **⑥ OneShot P2P 字节阈值桶**（默认 `256 KiB / 512 KiB`，`bisect_left` 对齐 `cycle_oracle.py`）；
   - **⑦ CU Wave 量化阶梯**（`attn_wave * 1024 + gemm_wave`）。
   不同拐点两侧的查询**绝不共享锚点，绝不跨拐点插值**。

2. **有界插值与外推拒绝**（`_predict_from_cell()`，`step_surrogate.py:662-971`）：
   - 连续特征 5 维 `(dec_seqs_rank, pf_tok_rank, avg_dec_kv, avg_pf_kv, skew_num)`，输出 10 维组件元组（`proj_ms`..`step_ms`）。
   - **O(1) 精确命中**：`exact_map.get(coords)` 直接返回预计算 `exact_out.copy()`。
   - **单锚点保护**：仅在 $L_\infty \le \text{max\_single\_anchor\_radius}$（`0.01`）内复用。
   - **O(1) 外推拒绝**：任一轴超出 `[lo, hi]` 相对距离 `> max_extrap_radius`（`0.02`）立即返回 `None` 触发精确回退并注册新锚点。
   - **分层快速插值**：1 维变化走线性插值、2 维变化走专用 `rows_2d` IDW、多维走单遍 $L_\infty$ 剪枝 + 最多 `max_neighbors=8` 加权 IDW，且均受 `max_interp_radius=0.12` 约束。

3. **5% 随机精确审计与熔断器**（`query()`，`step_surrogate.py:996-1071`）：
   - 每次代理命中以确定性 `audit_rate=0.05`（独立 `random.Random(seed)`）在**锁外**并行触发 `exact_fn()`。
   - 相对误差 `rel_err > error_budget`（`1.0%`）或滑动窗口（`audit_window=20`）P95 误差超预算时，将该 `_SmoothCell.tripped = True` 熔断，此后该 Cell 永久直通精确 Oracle，并计入 `auto_fallback_count` 与 `hsim.execution_disclosure.v1`（`l4.accel.m3_piecewise_surrogate`）。

4. **Round 13 热路径优化与 `C=4096` 实测开销**：
   - 优化内容：预计算全部拐点标量常量与 `frozenset` 桶集合；将 `_Anchor` 改为 `@dataclass(slots=True)`（内联 `c0..c4` 浮点字段与扁平 10 元组件元组、`exact_out`/`present_keys` 预构建）；`rows_1d`/`rows_2d` 增量 O(1) 维护；移除热路径 dict/f-string/lambda 分配。
   - 实测对比（来源：Round 12/13 验证基准 `tools/benchmark_e2e_accuracy_speed.py` B4 与 `modules/serving/tests/test_l4_piecewise_surrogate.py`）：

| 场景 / 指标 | Round 13 优化前 | Round 13 优化后 | 说明 |
| :--- | :---: | :---: | :--- |
| 孤立 2D（20 锚点）`surrogate.query()` | `~50 us/q` | **`5.16–5.78 us/q`** | **~10×** 自身热路径提速 |
| 全量 DES `sur_overhead`（`C=1024`/`4096`） | `50.1–61.9 us/q` | **`12.2–14.1 us/q`** | **3.8×–5.0×** 提速 |
| B4 `C=1024` 端到端（exact vs M3） | `1.57×` | **`1.69×`**（`0.1011s → 0.0600s`） | `TTFT_P50_err=0.0000%`, `TPOT_err=0.0090%`, `hit=81.00%`, `peak_rss=72.4 MB` |
| B4 `C=4096` 端到端（exact vs M3） | `0.92×` | **`0.95×`**（`0.0964s → 0.1018s`） | `TTFT_P50_err=0.0000%`, `TPOT_err=0.0000%`, `hit=85.20%`, `peak_rss=72.4 MB` |
| 单元测试 `C=4096 strict=True` | — | `hit=96.65%`, 误差 `≤ 0.39%` | `base=0.2564s`, `sur=0.2861s`（`0.90×`） |

> **为什么热态 `C=4096` 下 M3 仍为 `0.90×–0.95×`？** 实测定位表明：`fast` + `step_memo` 热态下 `BASE eval_step` 总共仅 `20.33 ms`（`21.31 us/call`），而 M3 路径中 `exact_fn`（70 次未命中+审计）占 `10.81 ms`，**`step_oracle.py` 在调用 `surrogate.query()` 之前构建 15 键 `features` dict 和 2 个闭包的开销高达 `8.88 ms`（`9.29 us/call`）**，给 `surrogate.query()` 只留下 `0.64 ms`（`0.67 us/call`）预算。在真实 `cycle` 模式（单步 ms 级）下代理收益会呈数量级放大，但在热态微基准中该前置分配已构成瓶颈。

### 2.6 本层当前不足与下一步改进

1. **`step_oracle.py` 查询前字典与闭包分配开销**：`eval_step()` 每次命中 M3 代理前都重建 `features` 字典与 `_run_exact`/`components_fn` 两个闭包（实测 `~9.29 us/call`），导致热态 `C=4096` 下端到端墙钟未能反超 `step_memo`。**下一步**：将 `surrogate.query()` 签名扩展为定长位置参数 fast-path（零 dict、零闭包），使 `C=4096` 全面实现 `sur_s < base_s`。
2. **解析回退边界**：当缺失 `graph_capture_and_jit` 时不叠加周期级 launch overhead（仅记录 `info` 级披露）；当缺失 `stream_event_graph` 时 `_apply_layer_micro_overlap()` 仍回退硬编码 `0.65`（已披露为 `major`）；`_resolve_graph_capture_policy()` 在溢出 bucket 但缺显式 `eager_fallback_launch_overhead_cyc` 时使用经验 `6000` 周期。**下一步**：将默认经验开销迁移至架构校准文件 `calibration_io.json` 并按真机微基准标定。
3. **动态 KV 碎片、Prefix 分布与在线路由漂移**：当前 `kv_cache.py` 用 `rid % (dp_ranks * 2)` 合成共享前缀分组，未建模真实多轮对话树状 Radix 长度偏斜与显存外碎片；`moe_routing.py` 用静态 Zipf + i.i.d. Multinomial 极值分布近似，无法捕获连续 token 语义驱动的突发热点漂移与 EPLB 窗口滞后。**下一步**：支持导入真实请求到达/前缀哈希/router-logits trace 做回放校准。
4. **TPOT / ITL 聚合与尾延迟口径**：`des_engine.py` 在单步内将 `emit` 个投机 token 的耗时均分 `(t_now - last_token_ms) / emit` 记入 ITL 采样，并且超 `2M` 样本后做等距 `stride` 下采样；在 `MTP + 高并发抢占` 混合场景下，流式吐字突发与极长尾 P99.9 可能被轻微平滑。**下一步**：增加可选逐 token 真实间隔模式与 T-Digest 流式分位数统计以消除采样误差与内存上限权衡。

---

## 第 3 章：L3 框架计算图、离线符号执行与 `image_catalog v2` 深度提取水合

L3（`modules/framework_graph/src/`）与离线提取工具链（`tools/`）负责把容器镜像 / SGLang 或 vLLM 源码 / `.co` 与 `.cubin` 二进制资产转化为**零绝对路径依赖、Schema 版本化、诚实披露边界**的 `FrameworkBundle` 与 `image_catalog v2`。

### 3.1 `symbolic_tracer.py` 零依赖符号执行与回退链

`modules/framework_graph/src/symbolic_tracer.py` 在**无 PyTorch、无 GPU、无 Docker** 的纯标准库环境下执行真实 SGLang `srt` Python `forward()` 代码：

1. **`_SourceLoader`（`symbolic_tracer.py:345-450`）**：直接从目录或压缩包 `sglang_srt_src.tar.gz` / `full_src.tar.gz` 按 AST 解析指定类与方法节点，剥离装饰器，保留原始行号，通过 `compile(..., flags=__future__.annotations.compiler_flag)` + `exec` 注入受控桩命名空间。
2. **`l4_context` 驱动参数注入**：`resolve_l4_symbolic_params()` 将 L4/L3 输入（`batch`、`ep`、`tp`、`dp`、`moe_dense_tp_size`、`capture`、`fused_decode_mla`、`gfx_arch`、`model_spec`）注入符号张量（仅携带 `shape` + `dtype`，不分配真实权重缓冲）与算子/集合通信桩。
3. **55 算子参考一致性（`ops_ep8.csv`）**：在 `deepseek-r1-671b` / `ep8` / `batch_tokens=32` / `capture=True` / `fused_decode_mla=False` 下，`test_symbolic_tracer.py` 验证产出 **55/55 行**与 `import_image/ops_ep8.csv` 在 `op` 序列与 `inputs` 形状上 100% 精确一致，同时在 `dense_layer_ops`、`moe_layer_ops` 中保留 `m_multiplier=8.0`、`N=4608, K=7168`、`experts_per_gpu=32`、FP8 dispatch / BF16 combine 等语义。
4. **`SymStream` / `SymEvent` 与 `_SymCudaRuntime`（`symbolic_tracer.py:31-244`）**：零依赖拦截 `torch.cuda.Stream` / `Event` / `stream()` 上下文、`wait_event()`、`wait_stream()` 与 `record_event()`，为每条算子记录 `stream`、`stream_priority`、`wait_events`、`record_events`、`launch_context`。
5. **`alt_stream` 真实探测与 Kahn DAG 校验**：
   - Round 13 新增 `_detect_source_shared_expert_alt_stream(src_path)`（`symbolic_tracer.py:2788-2795`）：直接扫描 `models/deepseek_v2.py` 是否同时存在 `alt_stream` 与 `torch.cuda.stream(self.alt_stream)`。在 `build_symbolic_execution_graph()`（`2833-2864`）中，仅当模型有共享专家（`n_shared_experts > 0`）、追踪行含 `shared_experts`、源码支持 `alt_stream`，且用户未在 `l4_context`/`profile` 显式覆写或启用 `shared_experts_fusion=True` 时置 `shared_expert_alt_stream=True`——**严格不改动 `run_sglang_deepseek_symbolic_trace()`，完整保留 55/55 CSV 一致性**。
   - `build_stream_event_graph()`（`symbolic_tracer.py:2006+`）构建 `hsim.stream_event_graph.v1`（覆盖 `main`/`comm`/`alt_shared`/`kv_xfer`、TBO 双微批、SBO 与并发对），并经 `_validate_stream_event_dag()`（`symbolic_tracer.py:1929-1975`）执行 Kahn 拓扑排序环检测，若检测到悬空 `wait_event` 或死锁环立即拒绝返回伪重叠数据。
6. **`image_graph.py` 与 `pipeline.py` 四级回退链**（`modules/framework_graph/src/pipeline.py:600-740`）：
   1. 优先：**`image_source_symbolic_exec`**（`symbolic_tracer.py` 符号执行 Decode + 同源 `image_graph.py` AST `call_plans` 补充 Prefill/Tail/MTP，标注 `l3.image_symbolic_execution`）；
   2. 次选：**`image_source_execution_graph`**（直接复用 `dryrun/` 中预构建的 `image_source_dag`）；
   3. 再次：**`image_source_ast`**（调用 `image_graph.build_image_execution_graph()` 基于 `deepseek_exec_info.call_plans` 静态映射，标注 `l3.image_branch_static_resolution`）；
   4. 兜底：**`dryrun_pack_execution_graph` → `rocprofv3`/`pytorch_dryrun`（`trace_metadata_only`）→ `rule_spec_dag`**（`build_graph_from_model_spec()`，标注 `l3.rule_spec_dag_fallback` 诚实披露）。

### 3.2 `tools/hsim_image_ingest.py`（`v2.0.0`）六大域提取与实测统计

`tools/hsim_image_ingest.py`（`SCRIPT_VERSION = "2.0.0"`, `CATALOG_SCHEMA = "hsim.image_catalog.v2"`, 兼容 `v1`）支持离线全量镜像扫描与增量原地/异地升级 `--upgrade-catalog`（`cmd_upgrade_catalog()`, 行 `9381-9540`）。全部 **6 个核心 `image_catalog v2` 数据域**加上伴随披露域 `extraction_disclosures` 如下：

| v2 域键名 | 提取函数与行号 | 提取内容与数据源 | 真实 SGLang 镜像 `--upgrade-catalog` 实测（B1 / R9） |
| :--- | :--- | :--- | :--- |
| `memory_topology` | `extract_memory_topology()` (`L3484`) | `gpu_shift=40`、`page_shift_default=12`、`channel_interleave_bytes=256`；按 `domain=local|xgmi|rdma|host|sharp` 构建 `regions[]`（权重/激活/Paged KV/MoRI 对称堆/RDMA MR/Host Pinned/Sync Flags/SHARP），解析 `shmem_heap_gb` 与 `kv_page_size` | **`7` 个 Regions**，覆盖 `['host', 'local', 'rdma', 'xgmi']` |
| `comm_micro_mechanisms` | `extract_comm_micro_mechanisms()` (`L3612`) | `sdma`（`enabled_default`/`HSA_ENABLE_SDMA`/`min_bytes_threshold`/`engines_per_gpu=16`/`queue_depth=64`/`signal_vc=lat`/`data_vc=bulk`）、`custom_all_reduce`（`one_to_two_stage_threshold_bytes`/`quick_reduce_threshold_bytes`/`max_blocks`/`threads_per_block`）、`collectives`（RCCL/MSCCL++、SHARP、LL/LL128 阈值与环境快照） | `sdma.engines_per_gpu=16`、`one_to_two_stage_threshold_bytes=524288` |
| `stream_event_graph` | `extract_stream_event_graph()` (`L4862`) + `_v2_kahn_dag_acyclic()` (`L4813`) | 扫描 `moriep.py`、`deepseek_v2.py`、`two_batch_overlap.py`、`single_batch_overlap.py` 与 PD KV 传输信号，静态生成流/节点/并发对并做 Kahn 无环校验 | **`4` 条流**、**`11` 个节点**、**`5` 对并发边**、`dag_acyclic=True` |
| `kernel_geometry_v2` | `extract_kernel_geometry_v2()` (`L4183`) | 汇总 `.co` ELF 元数据与调优规则（VGPR/SGPR/AGPR/LDS/`private_bytes`/`theoretical_waves_per_cu`/`limiting_factor`/`scheduling_mode`/`xcd_swizzle`/`grid_expr_ast`）；无 `eval()` | **`5,408` 条**（5,285 核 + 123 调优）；`waves>0`: **`4,718`**；800 个 `.co` 重扫：**`agpr>0=261`**、**`private_bytes>0=197`**；`wave_quantized=4,898`、`persistent_tile=295`、`persistent_ticket=215`、`xcd_swizzle=12` |
| `memory_patterns` | `extract_memory_patterns()` (`L4441`) | 推断 `global_load_pattern`/`global_store_pattern`（`coalesced`/`strided`/`gather(K)`/`broadcast`）、`lds_xor_swizzle`、`weight_preshuffle`、`kv_layout` 及置信度（`source_verified`/`disasm_heuristic`） | **`2,472` 条**（`preshuffle=801`、`gather_or_moe=1,633`、`kv_or_mla=119`；细项含 `lds_xor_swizzle=355`、`mla_compressed_kv=47`、`paged_5d_kv=72`） |
| `graph_capture_and_jit` | `extract_graph_capture_and_jit()` (`L4565`) | AST 安全提取 `capture_mode`、`capture_buckets`、`pad_strategy`、`fusion_passes`（4 项融合开关）、`jit_inventory` 及可选 replay/eager launch 周期 | `capture_mode=piecewise`、**`67` buckets**（`[1..512]`）、`pad_strategy=pad_to_next_bucket`、`jit_inventory=160` |
| `extraction_disclosures`（伴随） | `build_extraction_disclosures()` (`L3679`) | 显式标注静态离线提取无法观测的边界（动态 MoE 路由、热降频、背景拥塞、NIC/Switch 固件、JIT 特化、KV 碎片） | **`6` 条** `hsim.execution_disclosure.v1` |

> **实测性能**：基于真实 `sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d` + `full_src.tar.gz`，`--upgrade-catalog` 耗时 **`2.440–2.450 s`**（含重扫 `800` 个 `.co` 二进制），生成 `image_catalog.json` 体积 **`5.23 MB`**，包含 **`5,285`** 条 `kernel_store` 记录；纯净 `KernelStore.load(..., include_builtin=False)` 仅耗时 **`0.316–0.317 s`**。

### 3.3 跨生态适配器、安全解包白名单与 `KernelStore` O(1) 索引

1. **多框架与多 GPU 适配器**（`tools/ingest_adapters.py`, `ADAPTERS_VERSION = "2.0.0"`）：
   - `FrameworkAdapter` 协议：`SGLangAdapter`（`L463`）与 `VllmAdapter`（`L560`，解析 `EngineArgs`、`CompilationConfig`、`cudagraph_capture_sizes`、Triton MoE `configs/E=*,N=*.json` 与 `deepep_low_latency`）。
   - `GpuBackendAdapter` 协议：`AmdgcnBackendAdapter`（`L1045`，`gfx942`/`gfx950`）与 `CudaBackendAdapter`（`L1139`，Hopper `sm_90` / Blackwell `sm_100`），内置 `SASS_TO_HTR_OP_MAP`（`L98-115`：`LDG→LD`、`STG→ST`、`ATOMG/REDG→ATOMIC`、`BAR.SYNC→BARRIER`、`WGMMA/HMMA/MMA→MFMA`、`CP.ASYNC→ASYNC`、`TMA/UTMA→SDMA`、`DEPBAR→WAITCNT`、`EXIT→EXIT`），统一输出 `hsim.image_catalog.v2` 与 `.htr`/`.htrb` 资产。

2. **安全解包与白名单网关**（`tools/safe_catalog_unpack.py`）：
   - 严防路径穿越与恶意包：拒绝绝对路径、NUL 字节、`..`、符号链接、硬链接、FIFO 与设备节点；每个文件经 `os.path.realpath(dest).startswith(os.path.realpath(dest_dir) + os.sep)` 强约束。
   - **扩展名白名单**（`safe_catalog_unpack.py:39-42`）：`ALLOWED_EXTS = {".json", ".co", ".hsaco", ".htr", ".htrb", ".txt", ".md"}`，并额外允许精确路径 `dryrun/sglang_srt_src.tar.gz`（`_ALLOWED_DRYRUN_ARCHIVES`）。
   - 资源上限：`MAX_FILES = 20000`、`MAX_SINGLE_FILE_BYTES = 1024 MB`、`MAX_TOTAL_UNCOMPRESSED_BYTES = 8192 MB`。
   - 完整保留所有 v2 字段（`_V2_CATALOG_SECTIONS`：`compat_schemas`、`gpu_backend`、`gpu_backend_spec`、6 大域、`extraction_disclosures`、`parallel_binding`、`model_spec`）。

3. **`KernelStore` O(1) 延迟索引与 v1 兼容升级**（`modules/kernel_isa/src/kernel_store.py`）：
   - `_ensure_v2_catalog_defaults()`（`kernel_store.py:308-375`）：加载 `hsim.image_catalog.v1` 或缺字段旧目录时，自动补齐空 v2 容器并向 `compat_disclosures` 写入 `CODE_CATALOG_V1_COMPAT_UPGRADE`（`info` 级）。
   - **四级 O(1) 延迟哈希索引**（`_index_section_entries()` / `_lookup_indexed_entry()`，`kernel_store.py:386-435`）：首次查询 `lookup_kernel_geometry(kernel_id)` 或 `lookup_kernel_memory_pattern(kernel_id)` 时按 `(id(entries), len(entries))` 惰性构建 `exact` → `lower` → `base_lower` → `stem_lower`（剥离 `.co`/`.hsaco`/`.htr`/`.htrb`/`.cubin`/`.ptx` 后缀）四级字典，实测 1,000 次查询仅 **`0.0052 s`**。
   - 配套查询接口：`lookup_memory_regions()`、`lookup_comm_micro_mechanisms()`、`lookup_stream_event_graph()`、`lookup_graph_capture_and_jit()`、`lookup_capture_buckets()`。

### 3.4 `_hydrate_bundle_from_catalog_v2()` 精确水合逻辑伪码

`orchestrator/pipeline.py::_hydrate_bundle_from_catalog_v2()`（`L267-436`）在 Stage 1 构建完 `FrameworkBundle` 后运行，遵循**“补空不覆写实时符号追踪值”**原则，并在 Round 13 修复了两项关键真实镜像精度 Bug（活跃 MoE 核精准匹配、披露字典结构化合并）：

```python
# orchestrator/pipeline.py::_hydrate_bundle_from_catalog_v2() & _resolve_active_persistent_moe_scheduling()
def _hydrate_bundle_from_catalog_v2(bundle, catalog_dir):
    ks = KernelStore.load(catalog_dir, include_builtin=False)   # 惰性索引加载，非 v2 自动补默认壳

    # 1. comm_micro_mechanisms: 递归补齐缺失/None/空容器键 (_fill_missing_dict)
    fill_missing(bundle.framework_profile["comm_micro_mechanisms"], ks.lookup_comm_micro_mechanisms())
    fill_missing(bundle.execution_graph["comm_micro_mechanisms"],   ks.lookup_comm_micro_mechanisms())

    # 2. graph_capture_and_jit: 保留实时 symbolic_tracer 优先权，仅补齐空字段与 67 capture_buckets
    gcj = ks.lookup_graph_capture_and_jit()
    if not gcj.get("capture_buckets") and (buckets := ks.lookup_capture_buckets()):
        gcj["capture_buckets"] = buckets
    fill_missing_both(bundle, "graph_capture_and_jit", gcj)

    # 3. kernel_geometry_summary & 活跃核精准匹配的 persistent_moe_scheduling（Round 13 修复）
    kg_summary = ks.catalog_meta["kernel_geometry_v2"]["summary"]
    fill_missing_both(bundle, "kernel_geometry_summary", kg_summary)
    pms = _resolve_active_persistent_moe_scheduling(bundle, ks, kg_summary)
    #   优先级 1: 遍历活跃 MoE op 的 bound_co/kernel_id 调用 ks.lookup_kernel_geometry(kid)
    #             若命中 persistent_tile/persistent_ticket -> enabled=True
    #             （防止镜像级 5,408 核里含 510 个无关 persistent GEMM 误让 0/23 AITER FMoE 启用 persistent_ticket!）
    #   优先级 2: 检查活跃 moe_a2a_backend/moe_backend 是否包含 megamoe/flydsl_megamoe/flydsl
    #   优先级 3: 若活跃 MoE 核已命中且均非 persistent -> 显式锁定 mode="wave_quantized", enabled=False
    #   优先级 4: 尊重 kg_summary 中显式声明的 persistent_moe_scheduling / moe_scheduling_mode
    #   优先级 5: 默认 wave_quantized, enabled=False（绝不凭全镜像计数打开 persistent 缓解）
    fill_missing_both(bundle, "persistent_moe_scheduling", pms)

    # 4. stream_event_graph: 仅在两侧皆无效时整体拷入；否则仅补充缺失 overlap_summary 且绝不覆写用户显式开关
    cat_seg = ks.lookup_stream_event_graph()
    if valid(cat_seg):
        if not valid(eg.get("stream_event_graph")) and not valid(prof.get("stream_event_graph")):
            eg["stream_event_graph"] = prof["stream_event_graph"] = deepcopy(cat_seg)
        elif len(live_seg["streams"]) < len(cat_seg["streams"]):
            fill_overlap_summary_except(live_seg, cat_seg["overlap_summary"], explicit_overlap_overrides)

    # 5. memory_topology.regions
    fill_regions_if_empty(bundle, ks.lookup_memory_regions())

    # 6. 结构化合并 hsim.execution_disclosure.v1（Round 13 修复：拒绝当 raw list 覆盖）
    #    _normalize_disclosure_group() 兼容 summary dict / 单条 entry dict / iterable
    merged_list = merge_disclosures(
        normalize(bundle.provenance.get("execution_disclosures")),
        normalize(bundle.execution_disclosures),
        normalize(ks.compat_disclosures),
        normalize(ks.catalog_meta.get("extraction_disclosures")),
    )
    merged_summary = summarize_disclosures(merged_list)   # 重算 count, by_stage, by_kind, by_severity, by_direction
    bundle.provenance["execution_disclosures"] = merged_summary
    bundle.execution_disclosures = merged_summary
```

### 3.5 本层当前不足与下一步改进

1. **无 `llvm-objdump` 时 `.co` 反汇编受限**：当前 `cmd_upgrade_catalog()` 可通过内置 ELF `.note`/msgpack 解析回填 `vgpr_count`/`sgpr_count`/`agpr_count`/`lds_bytes`/`private_bytes`，但在无 ROCm 工具链的离线宿主上无法对二进制指令流做完整反汇编，`memory_patterns` 中部分记录仍依赖文件名/符号启发式（`disasm_heuristic` 而非 `source_verified`）。**下一步**：引入轻量级纯 Python AMDGCN 解码器子集覆盖核心 `global_load`/`ds_read`/`s_barrier`/`mfma` 指令模式判定。
2. **静态源码扫描与动态 JIT 盲区**：Triton / FlyDSL / CuteDSL 在运行期按真实形状、环境变量与硬件型号触发 JIT 特化，容器镜像内可能不存在未预热的 `.co`/`.cubin`；同样，`graph_capture_and_jit` 的 `replay`/`eager` 周期若未从微基准回填，仍为空值（依赖 L4 默认）。**下一步**：将 Tier-2 `model-bind` 自动化与运行期 `rocprofv3` / `cuobjdump` 回流打通，逐步降低 `jit_specialization_runtime_determined` 未知占比。
3. **非 SGLang 框架与真实 CUDA 镜像验证覆盖**：目前 `symbolic_tracer.py` 仅深度支持 SGLang DeepSeek V2/V3 前向；`VllmAdapter` 与 `CudaBackendAdapter`（`sm_90`/`sm_100`）已通过离线契约测试（`5/5 OK`），但尚未在真实大型 vLLM 生产容器镜像与真机 Hopper/Blackwell 集群完成端到端精度对标。**下一步**：补齐 `VllmSymbolicTracer` 与至少 1 份真实 `sm_90` 镜像目录的回归对拍。
4. **静态提取边界的动态数据接入**：`extraction_disclosures` 中披露的 6 类静态不可见维度（MoE 动态路由偏斜、热降频、多租户拥塞、NIC/Switch 固件、JIT 特化、KV 碎片）需依托真机 `IO_CALIBRATION_RUNBOOK` B1–B7 与真实 Trace 采集接口持续闭环收敛。

---

## 第 4 章：L2 算子绑定、`.co` 反汇编剖析、CFG + Comm-IR 与访存模式提取

L2（`modules/kernel_isa/src/`）是 HeteroSim 连接上层框架/模型图（L4/L3）与底层周期级微架构引擎（L1 `heterosim_cpu`）的“语义翻译与契约门禁层”。其核心职责是从真实预编译 AMDGPU HSACO `.co` 二进制中还原硬件寄存器/LDS 占用、基本块控制流（CFG）、通信原语（Comm-IR）与访存模式，在不重写计算指令的前提下生成严格受契约校验的 `.htr` / `.htrb` 迹，并通过单飞去重与跨进程缓存控制仿真成本。

### 4.1 几何优先级、安全 AST 求值与 `.co` ELF 元数据剖析

**输入**：真实 AMDGPU `.co` 二进制路径、`image_catalog` 中的调优表/几何条目、L4 启动参数字典 `vars_map`（如 `M`/`N`/`K`/`tile_m`/`tile_n`/`split_k`）、目标架构 `arch`（`gfx942` 或 `gfx950`）。

**内部实现**：

1. **5 级几何解析优先级（`modules/kernel_isa/src/execution_binding.py:42-48`）**

   `GEOMETRY_PRECEDENCE` 严格定义了启动几何的溯源等级，并在 `resolve_launch_geometry()`（`execution_binding.py:926-1010`）中将 `blockDim`（`block_provenance`）与 `gridDim`（`grid_provenance`）解耦——编译后的 `.co` ELF **只包含 `blockDim`（如 `reqd_workgroup_size`/`max_flat_workgroup_size`），绝不包含 `gridDim`（`ctas_per_gpu`）**：

   | 优先级 | `GEOMETRY_PRECEDENCE` 标签 | 典型数据来源 | 可决定的维度 | 溯源可信度 |
   |---:|---|---|---|---|
   | 1 | `exact_arch_co` | 目标架构匹配的 `.co` ELF `.note` 属性 | `waves_per_cta`（`blockDim`） | 最高（编译器固化） |
   | 2 | `exact_arch_tuning` | 镜像调优表同架构行（`gpu_arch == arch`） | `ctas_per_gpu`（`gridDim`）、可选 `waves_per_cta` | 高（镜像实测/调优） |
   | 3 | `grid_lambda_ast` | 由启动表达式提取的 JSON AST（经安全求值器） | `(grid_x, grid_y, grid_z)` | 高（参数化精确公式） |
   | 4 | `extrapolated_arch_tuning` | 缺架构标签或跨架构调优表行 | `ctas_per_gpu`（`gridDim`） | 中（外推，需披露） |
   | 5 | `model_default` | `fallback_ctas` / `fallback_waves` | 全部缺失维度 | 低（兜底） |

2. **安全 AST 网格求值 `eval_grid_expr_ast()`（`execution_binding.py:1671-1752`）**

   为彻底消除对镜像中 Python `lambda` 表达式执行 `eval()` / `exec()` 的代码注入风险，L2 采用纯白名单递归求值器将 AST 字典归约为 3D 整数网格 `(grid_x, grid_y, grid_z)`：

   ```text
   function eval_grid_expr_ast(expr_ast: dict, vars_map: dict[str, int]) -> (int, int, int):
       kind = lower(expr_ast.kind or expr_ast.op)
       match kind:
           case "const":
               if value is list/tuple of len 1..3: pad to 3 dims with 1; return max(1, dim)
               else: return (max(1, strict_int(value)), 1, 1)
           case "cdiv_1d":
               n = eval_scalar(expr_ast.n or lookup(N, n, M, m))
               t = eval_scalar(expr_ast.tile | tile_n | tile_m | block_size)   # t > 0
               return (max(1, ceil_div(n, t)), 1, 1)
           case "cdiv_2d":
               m, n = eval_scalar(m), eval_scalar(n)
               tm, tn = eval_scalar(tile_m | block_m), eval_scalar(tile_n | block_n)
               gz = eval_scalar(split_k) if present else vars_map.get("split_k", 1)
               return (max(1, ceil_div(m, tm)), max(1, ceil_div(n, tn)), max(1, gz))
           case "cdiv_3d":
               return (ceil_div(m, tm), ceil_div(n, tn), ceil_div(k, tk))   # each >= 1
           case "tuple" | "grid_3d":
               return 1..3 dims padded with 1 (each >= 1)
           case _:
               return (max(1, eval_scalar(expr_ast)), 1, 1)

   # _eval_scalar_ast 白名单: const, var, add, sub, mul, cdiv, min, max (拒绝 bool 与任意字符串)
   ```

3. **零依赖 ELF64 HSACO `.note` 解析（`modules/kernel_isa/src/hsaco_meta.py:392-523`）**

   `parse_hsaco_metadata()` 不依赖 `llvm-readobj` 或 GPU 驱动，直接按小端 ELF64 节表扫描：
   - 检测 `.debug_*` 节以标记 `has_dwarf`（存在 `.debug_info` 或 `.debug_line` 为 `True`）；
   - 扫描 `SHT_NOTE`（类型 `7`）或 `.note` 节，匹配 `name == "AMDGPU"` 且 `ntype == NT_AMDGPU_METADATA (32)`；
   - 通过内置纯 Python MessagePack 解码器 `_unpack_msgpack()`（`hsaco_meta.py:216-331`）读取 `amdhsa.kernels[]`，提取：
     - 寄存器与存储：`.vgpr_count`、`.sgpr_count`、`.agpr_count`、`.group_segment_fixed_size`（`lds_bytes`）、`.private_segment_fixed_size`（`private_bytes`，栈溢出处方指标）、`.wavefront_size`、`.max_flat_workgroup_size`、`.kernarg_segment_size`；
     - 参数角色与指针形态：过滤 `hidden_*` 与 `pad` 参数，经 `_classify_kernarg_role()` 归入 `flag_region`/`ring_buffer`/`peer_ptr_table`/`symmetric_heap`/`local_buffer`/`scalar`，并由 `_infer_ptr_form_from_args()` 判定 `flat_va_arith`、`pointer_table` 或 `srd_buffer_desc`。

4. **理论驻留波数 `theoretical_waves_per_cu()`（`hsaco_meta.py:67-149`）**

   硬件上限字典 `_ARCH_OCCUPANCY_LIMITS`（`hsaco_meta.py:30-57`）与 L1 C++ `modules/microarch/src/hsim_model.h` 对齐：

   | 架构参数 | `gfx942`（CDNA3 / MI300X） | `gfx950`（CDNA4 / MI355X） | 对齐粒度 |
   |---|---:|---:|---:|
   | `lds_per_cu` | `65536` B（64 KiB） | `163840` B（160 KiB） | `512` B |
   | `vgpr_per_simd`（统一 VGPR+AGPR） | `512` | `512` | `8` 寄存器 |
   | `sgpr_per_simd` | `800` | `800` | `16` 寄存器 |
   | `barriers_per_cu` / `simds_per_cu` | `16` / `4` | `16` / `4` | — |
   | `max_waves_per_cu` / `max_waves_per_simd` | `32` / `8` | `32` / `8` | — |

   计算流程按 4 项资源独立求上界：`max_waves_by_lds`（`align_up(lds_bytes, 512)`）、`max_waves_by_vgpr`（`eff_vgpr = vgpr_count + agpr_count`，按 `8` 对齐）、`max_waves_by_sgpr`（按 `16` 对齐）和 `max_waves_by_wg_limit`（`16 * waves_per_wg`），取最小值后向下整除 `waves_per_wg` 得到活跃 Workgroup 数与 `theoretical_waves_per_cu`。平局时按确定性优先级 `lds -> vgpr -> sgpr -> wg_limit` 报告 `limiting_factor`。

5. **Kernarg 到固定 `WaveBinding` 槽位映射 `suggest_wave_binding_groups()`（`hsaco_meta.py:152-213`）**

   按关键字特异性顺序（同步标志 → 环形缓冲 → Host/RDMA → 量化缩放 → KV 池 → 对称堆 → 权重 → 默认激活）将每个非标量指针参数映射到固定 `grp=0..7`（对应 C++ `kMaxGrps=8`）：

   | 槽位 `grp` | 语义角色 | 典型 kernarg 命名特征 |
   |---:|---|---|
   | `0` | `weights` | `weight`, `w_ptr`, `w1`, `w2`, `gate_up`, `down_proj`, `preshuffle`, `wq/wk/wv/wo` |
   | `1` | `activations` | 其余全局指针缓冲（默认兜底槽位） |
   | `2` | `symm_heap` | `win`, `shmem`, `symm`, `heap`, `gpu_data`, `comm_buf`, `peer_ptr`, `ipc`, `allreduce`, `scratch` |
   | `3` | `kv_pool` | `kv_cache`, `k_cache`, `v_cache`, `kv_pool`, `block_table`, `page_table`, `slot_mapping`, `mla_kv` |
   | `4` | `scales` | `scale`, `zp`, `zero_point`, `smooth_scale`, `a_scale`, `b_scale`, `w_scale`, `q_scale` |
   | `5` | `ring_buffer` | `ring`, `fifo`, `queue`, `head`, `tail`, `mailbox`, `proxy` |
   | `6` | `host_or_rdma` | `host`, `pinned`, `rdma`, `nic`, `roce`, `staging`, `offload`, `pcie`, `sharp`, `mr` |
   | `7` | `sync_flags` | `sig`, `flag`, `barrier`, `sync`, `cnt`, `counter`, `semaphore`, `ticket`, `done` |

**输出**：`LaunchGeometry`（含独立 `block_provenance`/`grid_provenance`）、`hsaco_meta` 摘要字典（含 `private_bytes`、`agpr_count`、`limiting_factor`）与 `Dict[str, int]` 槽位映射表。

### 4.2 Infinity Fabric 原子能力与绑定契约校验

**输入**：生成的 HTR 文本行序列 `emitted_lines`、`va_bind` 窗口布局、可选 `comm_ir`、`template_policy`、`signal_anchor`、`arch`、`strict`。

**内部实现**：

1. **硬件原子校验 `atomic_if_supported(op, dtype, arch)`（`execution_binding.py:165-232`）**

   精确镜像 C++ `modules/microarch/src/hsim_model.h:473-482` 的 CDNA3/CDNA4 Infinity Fabric 硬件原子矩阵：

   | 数据类型 `dtype`（含别名规范化） | 硬件原生支持的 `op` | 不支持时的回退策略 `fallback` |
   |---|---|---|
   | `i32` / `i64`（`int32`/`u32`/`b32`/`uint64` 等） | `add`, `min`, `max`, `cas`, `swap`, `inc`, `dec`, `and`, `or`, `xor` | `software_cas_loop` |
   | `f32`（`fp32`/`float32`/`float`） | 仅 `add` | `software_cas_loop` |
   | `f16x2` / `bf16x2`（`half2`/`pk_f16`/`pk_bf16`） | 仅 `add` | `software_cas_loop` |
   | `f64`（`fp64`/`float64`/`double`） | `add`, `min`, `max` | `software_cas_loop` |
   | 其他（含标量 `f16`/`bf16`） | 无 | 标量 `f16`/`bf16` 为 `local_reduce_then_f32_add`，其余为 `software_cas_loop` |

2. **全量绑定契约门禁 `validate_binding_contract()`（`execution_binding.py:1239-1452`）**

   任何违规项都会写入 `violations[]`（并在 `strict=True` 时直接抛出 `BindingContractError` 阻止写出非法 HTR）：
   - `instruction_conservation`：检查 CFG 切分阶段 `dropped_branch_ops == 0`；
   - `peer_va_region`：验证所有带 `peer=<r>` 的 `LD`/`ST`/`ATOMIC` 低 40 位偏移均落入合法的 `symmetric_heap`/`flag_region` VA 窗口；
   - `signal_wait_pairing`：若存在 `wait=0x...`，必须至少存在一条 `signal=1` 的生产者原语；
   - `region_domain_consistency`：逐行解析 `REGION <base> <size> domain=<d> [gpu=<g>]`，要求 `size > 0`、`domain ∈ {"local","xgmi","rdma","host","sharp"}`；`< 4 KiB` 未对齐发出告警；同 GPU 作用域内**地址区间重叠但 `domain` 不同**直接判定为契约违规；
   - `sdma_src_explicit` + RDMA 默认 `vc=bulk` 检查：对 `SDMA` / `SDMA_BCST` 强制校验首个源地址 `sdma_src` 非零（防止漏算本地 HBM/L2 读带宽）；当 `SDMA` 目的地址落在 `domain=rdma` 区间、未带 `signal=` 却显式指定 `vc=lat` 覆写默认 `vc=bulk` 时记录告警；
   - `atomic_if_supported`：扫描 HTR 中的 `ATOMIC`/`SDMA_ATOMIC`（含 `op=`/`dtype=`）以及 `comm_ir.annotations[]` 中的 `(atomic_op, atomic_dtype)` 并逐条校验；
   - `comm_ir_unresolved_zero` & `comm_ir_addr_class`：确认 `unresolved_mem_ops == 0`，且 `peer`/`sync_var` 与 `buffer_id`（`symmetric_heap`/`ring_buffer`/`flag_region`，或 `quiet` 原语）一致；
   - `template_policy_consistent`：确保 `real_only`/`parametric_real_co` 模式下外部脚手架 `publish_inst_lines == gather_inst_lines == gap_bytes == 0`；
   - `causal_signal_placement`：`whole_binary=True` 且存在支配锚点时，验证 `TEMPLATE comm_r0_lead` 中 `ATOMIC signal=1` 之前确有真实非 `FENCE`/`WAITCNT` 指令。

**输出**：`BindingContract`（`ok`, `strict`, `checks`, `violations`, `warnings`, `atomic_checks`, `comm_ir_consumed`）。

### 4.3 反汇编剖析 → CFG → Comm-IR → 访存模式提取流水线

**输入**：真实 `.co` 二进制（可选附加 `rocprofv3` 目录/JSON/CSV/rocpd `.db` 及上层 `from_bundle` 元数据）。

**内部实现**：

```mermaid
flowchart LR
    CO[".co ELF 二进制"] --> META["hsaco_meta.py (ELF .note / DWARF)"]
    CO --> DEC["isa_extractor.py (原生二进制解码 / objdump 辅助)"]
    DEC --> IR["指令 IR + PC / SRD / cache mods"]
    IR --> CFG["cfg_inspector.py (_build_basic_blocks + 循环推导)"]
    META --> COMM["comm_ir.py (annotate_cfg_with_comm_ir)"]
    CFG --> COMM
    COMM --> ANN["CommIrAnnotation (vc / sdma_src / atomic_op / atomic_dtype)"]
    IR --> PAT["infer_memory_pattern_profile()"]
    PAT --> PROF["preshuffle / XOR swizzle / lds_width / gather(1..63) / KV布局"]
    PROF --> HTR["emit_htr() + format_addrtable_line()"]
    ANN --> VAL["validate_binding_contract()"]
    HTR --> VAL
```

关键阶段说明：

1. **解码层（`modules/kernel_isa/src/isa_extractor.py:1040-1235`）**
   - `parse_co_file()` 默认采用**纯二进制 GFX9/CDNA3/CDNA4 精确解码器**（`_gfx9_inst_kind_len()` + `decode_vop3p_mai_words()` 解码 640 物理寄存器索引与 `aux` 类型，支持 offload-bundle 解包与多 kernel ELF 符号切片），避免传统 `llvm-objdump --mcpu=gfx90a` 对 CDNA3/CDNA4 新指令产生反汇编失步；
   - `disassemble_co()`（`isa_extractor.py:1040-1049`）保留 `llvm-objdump -d --triple=amdgcn-amd-amdhsa --mcpu=gfx90a` 辅助接口供文本反汇编检查；
   - `parse_co_file_cached()`（`isa_extractor.py:2010`）对解码结果做进程内缓存。

2. **CFG 基本块与循环推导（`modules/kernel_isa/src/cfg_inspector.py:121-230, 1368-1450`）**
   - `_build_basic_blocks()` 在 `LABEL` 边界与终止符（`BR`/`CBR`/`EXIT`）处切分基本块，统计 8 类指令混合比（`MFMA`/`VMEM`/`LDS`/`ALU`/`SALU`/`SYNC`/`CTRL`/`OTHER`），并将 `CBR(mode='loop')` 的 `trip` 转为回边期望概率 `trip / (trip + 1)`；
   - `_refine_loops_and_semantics()` 与 `execution_binding.py` 中的 `normalize_nested_loop_cbrs()` 配合，对嵌套循环回边做去重与 `DEFAULT_MAX_NESTED_LOOP_ITERS = 8` 乘积上限钳制，防止 `4^6 = 4096x` 指令爆炸；
   - `find_barrier_spanning_prob_cbrs()`（`execution_binding.py:1145`）扫描严格跨越 `BARRIER` 的概率前向分支，强制统一（`prob=0.0`）以杜绝波级分叉引发的 WG 内死锁。

3. **Comm-IR 通信语义叠加层（`modules/kernel_isa/src/comm_ir.py:55-115, 290-680`）**
   - 在不改动计算指令操作码的前提下，为通信 kernel 的每条访存/同步指令附加 `CommIrAnnotation`（含 8 种原语：`put`/`put_signal`/`get`/`wait_until`/`fence`/`quiet`/`atomic_ret`/`local_mem`）；
   - 通过 `_decode_cache_and_scope()` 将 CDNA3/CDNA4 缓存控制位解码为 `(cache_policy, scope, mem_type)`：`sc1` → `("write_through", "system", "fine_grained")`、`sc0` → `("write_through", "agent", ...)`、`nt` → `("non_temporal", "agent", "uncached")`、默认 → `("write_back", "workgroup", "cached")`；
   - 自动将“小块（`<=24` 条指令）+ 回边 + `LD`/`ATOMIC` + 无 `MFMA`”的忙等轮询折叠为 `WAIT_UNTIL`，保留符号化 `sync_id`、`cmp`（`GE`/`EQ`）与 `epoch_enabled`；
   - **`vc`、`sdma_src`、`atomic_op`/`atomic_dtype` 标注**：`classify_comm_vc()`（`comm_ir.py:88-107`）将 `SDMA_ATOMIC`/`ATOMIC`/`WAIT_UNTIL`/`WAITCNT`/`FENCE`/`BARRIER` 以及 `put_signal`/`atomic_ret`/`wait_until`/`fence`/`quiet` 归为低延迟通道 `"lat"`，将 `domain="rdma"` 与 `transport="sdma"` 的批量 `put`/`get` 归为 `"bulk"`；非信号 SDMA 载荷显式填入符号化 `sdma_src`（如 `"local.activations_src"` 或 `"peer.<buf>_src"`）；`ATOMIC` 标注携带 `atomic_op` 与 `atomic_dtype="i32"` 供 `check_comm_ir_atomics()` 校验；
   - 遵循“未知不隐式本地化”原则：在通信 kernel 中缺 DWARF 且经 `srd=0` 发射的全局加载会被记录到 `unresolved_mem_ops[]`。

   `CommIrAnnotation` 关键审计字段与语义如下：

   | 字段 | 取值示例 / 枚举 | 作用 |
   |---|---|---|
   | `primitive` | `put` / `put_signal` / `get` / `wait_until` / `fence` / `quiet` / `atomic_ret` / `local_mem` | 对齐 rocSHMEM / MORI-CCO / ASTRA-sim 3.0 的通信原语语义 |
   | `buffer_id` / `addr_class` | `symmetric_heap`/`flag_region`/`ring_buffer`；`local`/`peer`/`sync_var`/`ring_data`/`unresolved` | 驱动 VA 窗口归属与 `validate_binding_contract()` 契约检查 |
   | `access_pattern` | `pointer_table` / `flat_va_arith` / `srd_buffer_desc` | 描述对等指针寻址形式（优先取自 `.note` kernarg 元数据） |
   | `cache_policy` / `scope` | `write_through` / `write_back` / `non_temporal`；`workgroup` / `agent` / `system` | 区分是否触发 ~6 μs 设备级 L2 脏行回写 |
   | `vc` | `lat` / `bulk` | 映射到 L1 QoS 虚拟通道 `vc0`（低延迟信号）与 `vc1`（批量数据） |
   | `sdma_src` | `"local.activations_src"` / `"peer.<buf>_src"` / `""` | 为 SDMA 读端提供源缓冲归属，避免遗漏本地 HBM 争用 |
   | `atomic_op` / `atomic_dtype` | `"add"` / `"inc"`；`"i32"` | 供 `check_comm_ir_atomics()` 调用 `atomic_if_supported()` 校验 |
   | `provenance` / `confidence` | `dwarf_inline` / `hsaco_kernarg_meta` / `mlir_rocdl` / `isa_pattern`；`high`/`medium`/`low` | 诚实标识标注来源可信度，支撑 G0–G3 披露 |

   同时，`resolve_template_payload_policy()`（`execution_binding.py:1817-2009`）依据 `comm_ir` 实测对等字节与动态循环倍增系数决定通信模板脚手架裁剪策略：

   | `mode` | 触发条件 | 外部脚手架 `publish`/`gather`/`gap_bytes` | 口径一致性 |
   |---|---|---|---|
   | `parametric_real_co` | `policy="parametric_real_co"` 且存在真实 `.co` peer `LD`/`ST` | 全为 `0`（原位按 `peer_scale_factor` 缩放真实 ops） | **一致**（`basis_mismatch=False`） |
   | `real_only` | `comm_ir_gap` 且 `real_peer_bytes >= payload` | 全为 `0` | 静态口径提示 `basis_mismatch=True` |
   | `supplement` | `comm_ir_gap` 且 `0 < real_peer_bytes < payload` | 仅插入差额 `gap_bytes` 对应行 | 静态口径提示 `basis_mismatch=True` |
   | `template_only` | 无可用 `.co` peer 事实或 `policy="legacy"` | 保留完整旧版模板脚手架 | 兜底模式 |

4. **访存模式画像与 `ADDRTABLE` 输出（`isa_extractor.py:2076-2520`）**
   - `infer_memory_pattern_profile()` 综合算子名、反汇编文本与 `source_hints`（标记 `confidence` 为 `"source_verified"` 或 `"disasm_heuristic"`），通过寄存器污点追踪（`tainted_vgprs`）与常量步长追踪（`stride_tainted`，识别 `lshl`/`mul`）推断：
     - **`weight_preshuffle`**：检测 `preshuffle`/`bpreshuffle`/`n_16_k_32` 等权重重排特征（重排后全局加载倾向 `coalesced`）；
     - **`lds_xor_swizzle`**：检测 `v_xor_b32`/`s_xor_b32`/`swizzle_byte_offset`/`ds_xor`（开启 XOR swizzle 后 LDS 模式规整为 `coalesced`，显式 `unswizzled` 则为 `strided`）；
     - **`lds_width`**：按 `r128`（`ds_read_b128`/`ds_read2_b64`）> `w128`（`ds_write_b128`/`ds_write2_b64`）> `b64` > `b32` 推导 LDS 访存宽度；
     - **依赖加载与 `gather(K)` 钳制**：若全局加载地址 VGPR 命中 `tainted_vgprs`（间接寻址），或命中 MoE `permute`/`fmoe`/`ep_dispatch`、`paged_5d_kv`、`mla_compressed_kv`，则输出 `gather(K)`，并经 `_clamp_gather_k()` 严格钳制在 **`[1, 63]`**（与 C++ `hsim_trace.h:71` 对齐）；MLA 默认 `K=8`，其余默认 `K=16`；
     - **KV 布局分类**：区分 `mla_compressed_kv`（MLA 吸收/压缩 KV）与 `paged_5d_kv`（Paged Attention 5D 块表）；
   - `format_addrtable_line(pc, addrs, peer=None)`（`isa_extractor.py:2140-2150`）输出标准 HTR 行：
     `ADDRTABLE pc=0x<u32> [peer=<gpu>] 0x<addr0> 0x<addr1> ...`（匹配 `hsim_trace.h:790-820`）。

**输出**：`cfg` JSON（含基本块/边/循环元数据）、`comm_ir` JSON（`hsim.comm_ir.v1`）、访存模式字典（与 `image_catalog v2` `memory_patterns.entries[]` 同构）与带 `pattern=`/`ADDRTABLE` 的 `.htr` 迹。

### 4.4 `CycleOracle`（`KernelSimCache`）与跨进程 `PersistentSimCache`

**输入**：单条或批量 `.htr` 评估请求（`arch`, `htr_path`, `cache_key`, `fabric_topology`, `cache_htrb`）、二进制路径与校准文件签名。

**内部实现**：

1. **`KernelSimCache` 执行与批处理（`modules/kernel_isa/src/cycle_oracle.py:103-645`）**
   - **`run_htr()`（`cycle_oracle.py:456-507`）**：按 `cache_key` 经 `_singleflight_eval()` 做并发单飞去重（持有 `threading.Event`，避免多线程重复调用 L1）；单卡走 `_sim_sem`，多卡 `-8g` 走 `_comm_sim_sem`；自动为 `>= 262144` B 且位于 `tmp_dir` 之外的 `.htr` 触发 `.htrb` 编译缓存（可通过 `HSIM_DISABLE_HTRB=1` 关闭）。
   - **`eval_htr_batch()`（`cycle_oracle.py:509-645`）**：依次查询 ① 进程内 `self.cache` → ② 跨进程 `PersistentSimCache`（命名空间 `"cycle_htr"`）→ ③ **批内 `pending_by_key` 去重合并**（多个重复槽位共享同一待发命令并记录 `indices[]`）→ 将全部唯一未命中命令打包为**单次** `runner.run_microarch_batch()` NDJSON RPC（不可用时自动退化为逐条 `run_microarch_cmd()`），结果写回所有对应输出槽位、内存缓存与持久化缓存：

   ```text
   function KernelSimCache.eval_htr_batch(jobs):
       results = [None] * len(jobs); pending_by_key = {}; pending_slots = []
       for idx, job in enumerate(jobs):
           key = normalize_with_fabric_topo_tag(job.cache_key, use_topo)
           if key in self.cache:
               results[idx] = self.cache[key]; cache_hits += 1; continue
           if pc.enabled and (hit := pc.get("cycle_htr", build_key_parts(key))) is not None:
               self.cache[key] = hit; results[idx] = hit; cache_hits += 1; continue
           if key in pending_by_key:                   # 批内去重: 合并重复槽位
               pending_slots[pending_by_key[key]].indices.append(idx); cache_hits += 1; continue
           pending_by_key[key] = len(pending_slots)
           pending_slots.append(([idx], build_htr_cmd(job), key, pc_key_parts))
       if pending_slots:
           procs = run_microarch_batch([s.cmd for s in pending_slots])  # 单次 NDJSON batch RPC
           for slot, proc in zip(pending_slots, procs):
               res = _parse_sim_output(proc.stdout)
               for out_idx in slot.indices: results[out_idx] = res    # 回填全部重复槽位
               self.cache[slot.key] = res; pc.put("cycle_htr", slot.pc_key_parts, res)
       return results
   ```
   - **两点有限差分**：`_run_co_wave()` 对超过精确小整数上限的 `loop_iters` 使用 `(l1, l2) = (2, 4)`（`strict_layer_trace` 下为 `(4, 8)`）做两点有限差分，遇到非单调结果自动重试更暖配对 `(3, 6)` 或 `(6, 12)`。
   - **二进制 `.htrb` 内容哈希缓存 `get_or_compile_htrb()`（`modules/microarch/python/htrb_codec.py:67-116`）**：以 `"htrb_schema:<ver>\0" + raw_htr_bytes` 计算 SHA-256（当前默认 `HTRB_SCHEMA_VER = 2`，64 B 头 + 64 B 对齐 `Inst(48B)` / `InstExt(80B)` 供 POSIX `mmap` 零拷贝读取），落盘路径 `<cache_dir>/<sha256>.htrb`；编译时写入线程唯一临时文件 `.tmp.htrb` 后用 `os.replace()` 原子替换，确保多进程无半写损坏。

2. **跨进程 SQLite WAL 缓存 `PersistentSimCache`（`modules/kernel_isa/src/persistent_cache.py:22-560`）**
   - **默认关闭**：仅当显式传入 `cache_dir` 或设置 `HSIM_PERSISTENT_CACHE_DIR` 时启用，零额外磁盘副作用；
   - **复合内容寻址键（`build_key_parts()` / `compute_content_key()`，`persistent_cache.py:92-169`）**：对规范化 JSON 做 SHA-256：
     `(schema_ver="hsim_l2_v1", binary_sig, catalog_sig, cal_sig, topo_sig, job_key)`；
     其中 `file_content_sig()` 使用 `(st_dev, st_ino, st_size, st_mtime_ns)` 二级缓存文件内容哈希 `size:sha256[:24]`，`cal_sig` 同时融合 `calibration.json`、`arch_override_json`、`addrstream_path` 前 64 KiB 与额外标签（如 `strict_l1_v1_exact32_fd48`、`lockstep4e_*`）；
   - **并发与故障降级**：使用线程本地连接（`threading.local()`）、`PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA busy_timeout=5000` 与 `isolation_level=None` 自动提交；`last_access` 节流更新（每 60 s 写入一次减少写锁争用）；

   ```text
   function PersistentSimCache.get(namespace, key_parts):
       if not self.enabled: return None
       ck = sha256(canonical_json(schema_ver, binary_sig, catalog_sig, cal_sig, topo_sig, job_key))
       for attempt in 0..3:
           conn = open_thread_local_wal_conn()
           if conn is None:                   # 权限拒绝 / 只读FS / 损坏DB -> 记录 _disabled_reason 并永久降级
               return None
           try:
               row = SELECT value_json, last_access WHERE namespace=? AND cache_key=?
               if row is None: misses += 1; return None
               val = json.loads(row.value_json)
               if now - row.last_access >= 60s: UPDATE last_access = now (吞掉 SQLiteError)
               hits += 1; return val
           except OperationalError as e:
               if is_locked_or_busy(e) and attempt < 3: sleep(5ms * (attempt + 1)); continue
               drop_thread_conn(); break
           except (SQLiteError, OSError, ValueError):
               drop_thread_conn(); break
       misses += 1; return None               # 故障永远降级为 cache miss，绝不崩溃仿真
   ```

**输出**：解析后的 `{cycles, us, freq_ghz, hbm_lines, remote}` 指标字典、可复用的 `.htrb` v2 文件路径及 WAL 缓存遥测 `stats()`（`hits`/`misses`/`puts`/`entries`/`db_bytes`）。

### 4.5 本层当前不足与下一步改进

| 类别 | 当前具体不足（代码锚点） | 影响边界 | 下一步改进方向 |
|---|---|---|---|
| 离线工具链与指令表维护 | `disassemble_co()` 仍硬编码 `--mcpu=gfx90a` 调用外部 `llvm-objdump`（`isa_extractor.py:1044`）；原生二进制解码器需手工维护 CDNA3/CDNA4 新操作码表（如 `0xD3AD`/`0xD39A` 等） | 面对未收录的新一代 gfx950+ 指令易落入通用分类或宽度近似 | 补齐 ROCm 7.x gfx950 指令编码自动化回归测试；从 LLVM TargetDesc 自动生成操作码/寄存器宽度映射表 |
| DWARF 行号与源码属性覆盖缺口 | 生产环境预编译 `.co` 普遍剥离 `.debug_info`/`.debug_line`，导致 `comm_ir` 回退至 `hsaco_kernarg_meta` / `mlir_rocdl` / `isa_pattern` 启发式，并产生 `unresolved_mem_ops` | 无法将每条全局访存/自旋精准归因到源码变量名与精确循环语义 | 在镜像构建阶段保留最小 DWARF 或 MLIR/Triton Sidecar 属性清单，提升 `source_api`/`dwarf_inline` 覆盖率 |
| 动态 VA 迹缺乏真机 `rocprofv3` 输入 | 虽然 `isa_extractor.py` 已实现 `rocprofv3` JSON/CSV/rocpd/ATT 与 `ADDRSTREAM` 解析，但离线仿真默认无真机 AddressLogger 动态地址流，只能依赖静态 `canonical_flat_va` 与启发式 `gather(K)` | L2/MALL 命中率与跨银行冲突可能偏乐观或失真 | 在 MI300X/MI355X 实机采集典型 Decode/Prefill 与 EP 算子的 `rocprofv3 --att` + 动态 VA 采样流，建立回归语料库 |
| 静态字节预算口径差异 | `resolve_template_payload_policy()` 在旧 `comm_ir_gap` 模式下显式标记 `basis_mismatch=True`（静态指令字节未乘循环次数/CTA/活跃 lane）；仅 `parametric_real_co` 模式实现动态单位一致缩放 | 旧兼容路径下的 `gap_bytes` 仅作预算代理而非严格字节守恒 | 废弃 `comm_ir_gap` 作为默认计算口径，全面收敛到 `parametric_real_co` 并补充波内活跃线程掩码修正 |
| 异步与指针间址分析深度有限 | `infer_memory_pattern_profile()` 采用局部线性扫描与轻量 VGPR 污点传播，缺乏跨基本块 SSA 定义-使用链与符号地址表达式求解 | 复杂多级索引/条件偏移 kernel 的 `stride` 与 `gather(K)` 仍带启发式误差 | 引入基于基本块支配关系的轻量 SSA 值编号（VN）与循环归纳变量分析 |

---

## 第 5 章：L2 8 卡跨层锁步（4e Lockstep）、统一多流 MoE 与 IO 协同仿真

隔离的单算子仿真无法捕获真实 8 卡推理中的两类关键跨层物理效应：① **连续算子间的 L2/MALL 热复用与冷驱逐**；② **多 GPU 在集体通信屏障处的到达偏斜（Arrival Skew）、完成尾延迟（Finish Tail）与共享链路的即时拥塞**。L2 通过 `lockstep_layer.py` 将整层真实 `.co` 算子编译为单一进程内的 8 卡连续锁步程序（Stage 4e），并扩展出统一多流 MoE 并发锁步、IO 策略回灌 L4 闭环及常驻 NDJSON 引擎池。

### 5.1 8 卡跨层锁步（Stage 4e）端到端构造机制

**输入**：层配置（`num_gpus=8`, `gpus_per_node`, `gpu_arch`, `batch_tokens`, `hidden_dim`, `top_k`, `dtype`, `phase`, `skew_factor`）、`layers_spec`、可选 `memory_regions`、`kernel_store`、`comm_policy`/`comm_plan`、`full_grid`、`emit_htrb=True`。

**内部实现**：`run_lockstep_layer_simulation()`（`modules/kernel_isa/src/lockstep_layer.py:4968-5248`）首先生成 `lockstep_fabric_routes_*.json` 路由表，随后逐个算子调用 `lift_real_co_for_lockstep()`（`lockstep_layer.py:1743-2750`）或 `lift_megamoe_v2_fused_stages()`（`lockstep_layer.py:2947-3218`）产出 `.htr` 并默认编译为 `.htrb` v2，最后组装 `lockstep_manifest.json` 交由单进程 `heterosim_cpu --lockstep-manifest ... --lockstep-out ...` 在统一物理时钟上执行，并导出 `perfetto_lockstep_timeline.json` 与 `lockstep_layer_report.json`。

```mermaid
sequenceDiagram
    autonumber
    participant Py as "run_lockstep_layer_simulation()"
    participant Lift as "lift_real_co_for_lockstep()"
    participant G0 as "GPU 0..3 (xGMI 直接/近邻 IOD)"
    participant G1 as "GPU 4..7 (跨 IOD / 偏斜负载)"
    participant Fab as "L1 FabricFeedback / SyncFlags"

    Py->>Lift: "编译整层算子 (REGION + HEADER v2 + TEMPLATE)"
    Lift-->>Py: "生成 k000..kN .htrb v2 + lockstep_manifest.json"
    Py->>G0: "单进程启动 compute kernel (ACT_CHAIN 连续 VA)"
    Py->>G1: "单进程启动 compute kernel (偏斜 CTAs)"
    Note over G0,G1: "保留跨算子 L2/MALL 驻留 (flush_l2=false)"
    G0->>G0: "PHASE warp_sender: pre_ops (实测 .co 切片)"
    G1->>G1: "PHASE warp_sender: pre_ops (到达偏斜晚于 G0)"
    G0->>Fab: "FENCE scope=wg sem=rel + ATOMIC signal=1 vc=lat"
    G0->>Fab: "PHASE warp_receiver: CBR wait=flag_self until=7 op=ge"
    Note over G0,Fab: "G0 休眠等待，零空转 CPU 浪费"
    G1->>Fab: "FENCE + ATOMIC signal=1 vc=lat (到达齐集)"
    Fab-->>G0: "硬件事件唤醒所有等待 Wave"
    Fab-->>G1: "硬件事件唤醒所有等待 Wave"
    G0->>G1: "All-peer Gather / Routing-weighted A2A LD/ST"
    G1->>G0: "All-peer Gather / Routing-weighted A2A LD/ST"
    G0-->>Py: "lockstep_engine_out.json (逐卡逐算子起止周期/L2命中率)"
```

各构造原语与关键字段如下：

1. **头部与五域地址空间（`lockstep_layer.py:81-155, 228-257`）**
   - `format_htr_header()` 输出标准 v2 头：
     `HEADER schema_ver=2 arch=<gfx942|gfx950> gpus=<R> grid=<G> block=<B> waves_per_wg=<W> [k_tile_scale=<S>] name=<K>`。
   - `build_region_headers()` 按 **显式参数 → `kernel_store.lookup_memory_regions()` → Canonical 默认值** 的优先级输出 `REGION <base> <size> domain=<dom> [gpu=<g>]`，严格限定 5 个内存域 `VALID_MEM_DOMAINS`：`local`、`xgmi`、`rdma`、`host`、`sharp`；回退默认值时映射 `WEIGHT_BASE(0x01_00000000)` / `ACT_CHAIN_BASE(0x02_00000000)` 为 `local`，`SYMM_HEAP_BASE(0x08_00000000)` / `FLAG_BASE(0x0FC0000000)` 为 `xgmi`，并追加 `l2.region_headers_canonical_default` 披露。

2. **真实占用率与 XCD Swizzle（`lockstep_layer.py:316-464`）**
   - `resolve_kernel_geometry_attrs()` 从显式 `geometry` 或 `kernel_store.lookup_kernel_geometry()` 解析 `vgpr_count`、`sgpr_count`、`agpr_count`、`lds_bytes`、`private_bytes`、`xcd_swizzle`、`scheduling_mode`、`theoretical_waves_per_cu` 与 `grid_expr_ast`。
   - `_map_cta_to_xcd(cta_idx, xcds_per_gpu, xcd_swizzle)` 实现真实 XCD 分组交错：当 `group_m > 1` 且 `xcd_stripe=True` 时按 `(cta_idx // group_m) % xcds_per_gpu` 映射（提升 L2 权重局部性），否则回退为 `cta_idx % xcds_per_gpu`。
   - `format_wg_line()` 输出：`WG gpu=<r> xcd=<x> vgprs=<v> sgprs=<s> lds=<l> [granularity=fine|coarse] [io_scale=<f>]`。当 `not full_grid` 且目标通信 CTA 数超过 `xcds * rep_ctas_per_xcd` 时，通过代表 CTA + `io_scale` 守恒 100% 线上总字节负荷。

3. **`TEMPLATE` + 8 组 `WAVE_FROM` 参数化实例化（`lockstep_layer.py:1927-2007, 2444-2615`）**
   - **计算算子**：仅发出 1 份 `TEMPLATE w_compute` ... `ENDTEMPLATE`，随后在 `r = 0..7` 每个 GPU 的每个 CTA/Wave 上发射 `WAVE_FROM w_compute peer=<r> off0=0x<act> off1=0x<act> off2=0x<wt>`，将相同指令体实例化到 8 张卡且保证相邻算子间 `act_off` 确定性衔接以触发真实跨算子 L2/MALL 复用。
   - **通信算子**：按卡与波角色发出 `TEMPLATE comm_r<r>_lead` / `comm_r<r>_work`（共 `R` 组、8 卡即 8 组主从模板），对等体按 `order_peers_by_xcd_affinity()` 优先排列同 IOD 直连邻居；通过 `WAVE_FROM <tpl> off0=... off1=... off2=... flag_off=<u*128>` 为每个 WG 分配独立同步标志偏移，避免不同 CTA 相互污染计数器。

4. **SDMA 与 MegaMoE Persistent 原语（`lockstep_layer.py:158-314, 2947-3218`；`comm_htr_builder.py:472-540`）**
   - **`_format_sdma_line()`**：生成 `SDMA <src> <dst> <bytes>`、`SDMA_BCST <src> <dst1> <dst2> <bytes>` 或 `SDMA_ATOMIC <dst>`，并附加 `peer=`/`peer2=`/`grp=`/`domain=`/`vc=`/`signal=`。对 `SDMA`/`SDMA_BCST` **强制要求非零 `sdma_src`**（缺失时若传入 `disclosures` 则记 `l2.sdma_omitted_src` 披露，否则直接抛 `ValueError`）；`vc` 默认规则为：`SDMA_ATOMIC` 与非 RDMA/非广播的带 `signal` 指令走 `vc=lat`，其余（含 `domain=rdma`）走 `vc=bulk`。
   - **`CLAIM_TICKET` / `CLAIM_TILE` / `PHASE`（MegaMoE Persistent）**：
     - `format_claim_ticket_line()`：`CLAIM_TICKET 0x<flag> owner=<lbl> producer=<lbl> consumer=<lbl> producers=<P> [peer=<p>]` —— 对应真实 persistent kernel 中线程 0 动态抢票分配角色（0=owner，1..P=producer，其余=consumer），详见 `comm_htr_builder.py:506`；
     - `format_claim_tile_line()`：`CLAIM_TILE 0x<ctr> done=<lbl> tiles=<T> stride=<S> xcd_stripe=<0|1> [peer=<p>]` —— 按 XCD 条带动态认领 GEMM1/GEMM2 计算 tile，详见 `comm_htr_builder.py:528`；
     - `format_phase_line()`：`PHASE <phase_name>` —— 在 timeline 中精确切分 `warp_sender`/`warp_signal`/`warp_receiver`/`warp_reducer`/`megamoe_s1_dispatch`/`megamoe_s1_gemm1`/`megamoe_s2_gemm2_scatter`/`megamoe_s2_p2p_epilog`/`megamoe_s2_combine_reduce` 等子阶段。

5. **默认 `.htrb` v2 与 `pattern=` / `ADDRTABLE` 透传（`lockstep_layer.py:1174-1205, 1939-1973, 5136-5138`）**
   - `run_lockstep_layer_simulation()` 默认 `emit_htrb=True`（除非 `HSIM_DISABLE_HTRB=1`），调用 `get_or_compile_htrb()` 将每份算子 `.htr` 编译为 64 B 对齐的 `.htrb` v2 并写入 `lockstep_manifest.json` 的 `trace` 字段；
   - 计算与通信模板内部自动插入 `_format_addrtable_entries(addr_tables)`（含 Paged KV 专用 `format_paged_kv_addrtable()`）并在每条 `LD`/`ST`/`ASYNC`/`ATOMIC`/`LDS` 上透传 `_mem_pattern_attrs()` 产出的 `pattern=...` 与 `stride=...` 属性。

**输出**：`lockstep_manifest.json`、`lockstep_engine_out.json`、`perfetto_lockstep_timeline.json`、`lockstep_layer_report.json`（含 `comm_blocking_timeline`、到达偏斜、L2/MALL 命中率、契约摘要及诚实披露列表）。

### 5.2 统一多流 MoE 锁步执行（`run_multistream_moe_layer_lockstep`）

**输入**：`stream_event_graph`（含节点 `kernel_id`/`stream`/`role`/`wait_events`/`record_events`）、`kernel_traces`（内联 HTR 文本或外部 `.htr`/`.htrb` 路径）、`arch`、`gpus`、`memory_regions`、`fidelity`。

**内部实现（`lockstep_layer.py:491-727`）**：

1. `build_multistream_htr_program()` 将多流 DAG 编译为匹配 C++ `load_htr_program()`（`hsim_trace.h:1282-1450`）的单一物理时钟程序：
   - 先收集**已发出节点**的 `recorded_events` 集合，**自动剪除不存在录制端的悬空 `wait_events`**，保证部分子图永不死锁；
   - 依次发射 `HEADER schema_ver=2 ...`、`REGION ...`、流切换指令 `STREAM main` / `STREAM comm` / `STREAM alt_shared` / `STREAM kv_xfer`、流间依赖原语 `EVENT_WAIT <ev> stream=<s>` / `EVENT_RECORD <ev> stream=<s>` 以及 `KERNEL <id> stream=<s> role=<r> launch_cyc=<c> [trace=<path>]`（内联体包裹于 `ENDKERNEL`）。

   典型 `multistream_moe.htr` 结构示意如下：

   ```text
   HEADER schema_ver=2 arch=mi300x-hf gpus=8 name=multistream_moe_layer
   REGION 0x100000000 0x100000000 domain=local
   REGION 0x200000000 0x200000000 domain=local
   REGION 0x800000000 0x400000000 domain=xgmi
   REGION 0xfc0000000 0x10000000 domain=xgmi
   STREAM main
   KERNEL router_topk stream=main role=compute launch_cyc=0 trace=k000_router.htrb
   EVENT_RECORD ev_route_done stream=main
   STREAM comm
   EVENT_WAIT ev_route_done stream=comm
   KERNEL ep_dispatch stream=comm role=comm launch_cyc=0 trace=k001_dispatch.htrb
   EVENT_RECORD ev_disp_done stream=comm
   STREAM alt_shared
   EVENT_WAIT ev_route_done stream=alt_shared
   KERNEL shared_expert stream=alt_shared role=compute launch_cyc=0 trace=k002_shared.htrb
   STREAM kv_xfer
   KERNEL kv_bulk_sdma stream=kv_xfer role=comm launch_cyc=0 trace=k003_kv_sdma.htrb
   STREAM main
   EVENT_WAIT ev_disp_done stream=main
   KERNEL routed_moe_ffn stream=main role=compute launch_cyc=0 trace=k004_fmoe.htrb
   ```
2. `run_multistream_moe_layer_lockstep()` 写入 `multistream_moe.htr`，调用 `heterosim_cpu --sym 0 --fidelity <cycle|fast> --trace <prog> --lockstep-out <out.json>`，在**单一物理时钟**下让 Shared Expert（`alt_shared`）、Routed MoE（`main`）、EP 通信（`comm`）与背景 KV 传输（`kv_xfer`）真实争用同一组 CU、L2、HBM 与 xGMI 链路。
3. 从输出 JSON 提取 `total_cycles`、`concurrent_overlap_cycles` 与活跃流集合 `streams_active`，从 stdout `[Events] waits=... wakes=... timeouts=...` 正则解析事件唤醒/超时计数。

**实测特性**：在多流 MoE 并发锁步基准下，实测获得显著物理重叠周期 `concurrent_overlap_cycles = 1781..11942` 且事件屏障超时为 **`ev_timeouts = 0`**，证明 Shared Expert / Routed MoE / EP Comm 的 CU 与带宽争用已在 L1 单一时钟内真实耦合。

**输出**：`{total_cycles, concurrent_overlap_cycles, ev_timeouts, ev_wakes, streams_active, rc, disclosures, program_htr}`。

### 5.3 IO 策略解析与 L4 `step_oracle` 闭环回灌

**输入**：`KernelStore`（源自镜像 `image_catalog`）、消息字节数 `msg_bytes`、Stage 4e 报告提取的 `feedback` 字典、L4 `step_oracle` 的基线层耗时 `d_layer` / `m_layer`。

**内部实现**：

1. **策略解析 `_resolve_comm_policy_from_store()`（`modules/kernel_isa/src/io_oracle_mixin.py:89-201`）**

   从 `KernelStore.lookup_comm_micro_mechanisms()` 读取镜像真实通信阈值，缺失任意字段时按表回退并记录 `l2.comm_policy_default_fallback` 或 `l2.comm_policy_partial_fallback` 披露：

   | 镜像策略键路径 | 内部字段 | 默认回退值 | 物理作用 |
   |---|---|---|---|
   | `sdma.enabled_default` | `sdma_enabled` | `False` | 是否允许大消息卸载到 SDMA 引擎 |
   | `sdma.min_bytes_threshold` | `sdma_min_bytes` | `16384`（16 KiB） | 切换 `lsa -> sdma` 的最小字节阈值 |
   | `sdma.engines_per_gpu` | `sdma_engines_per_gpu` | `16` | 单卡可用 SDMA 引擎数 |
   | `collectives.protocol_thresholds.ll_max_bytes` | `ll_max_bytes` | `65536`（64 KiB） | `ll`（Low-Latency）协议上限 |
   | `collectives.protocol_thresholds.ll128_max_bytes` | `ll128_max_bytes` | `524288`（512 KiB） | `ll128` 协议上限（强约束 `>= ll_max_bytes`） |

   注：`custom_all_reduce` 的启动几何阈值（`max_blocks`/`threads`/stage 模式）由 `kernel_store.py:1008-1220` 与 `comm_window.py:6` 独立汇总；而禁用开关 `--disable-custom-all-reduce` 与融合开关 `--enable-aiter-allreduce-fusion` 在 `execution_binding.py:281, 357-362` 中决定角色后端在 `rccl` 与 `aiter_custom_ar` 间切换。

2. **传输与协议选择 `_select_transport_and_protocol()`（`io_oracle_mixin.py:204-224`）**
   - `transport = "sdma"` 当且仅当 `sdma_enabled == True` 且 `msg_bytes >= sdma_min_bytes`，否则 `"lsa"`；
   - 若 `requested_protocol == "auto"`：按 `msg_bytes <= ll_max_bytes` → `"ll"`、`<= ll128_max_bytes` → `"ll128"`、否则 `"simple"`。

3. **结果回灌 L4 `step_oracle` 零双计闭环（`io_oracle_mixin.py:1560-1580` → `lockstep_layer.py:5366-5566`）**

   L4 `step_oracle` 不直接 import L2 实现，而是通过依赖注入调用 `oracle.apply_lockstep_closed_loop()`，转调 `apply_lockstep_closed_loop_to_step()`，严格遵守 4 条“零双计”守恒规则：
   - **仅修改 Stage 4e 实际覆盖的层类型**（`dense` / `moe`），未覆盖层原样保留基线值；
   - **剥离启发式 L2 奖励并替换为实测命中率**：先加回 `l2_warm_saved_us` 恢复未预热 `glue_unwarmed`，再以显式 `is not None` 保护读取 C++ 实测 `mean_l2_mall_hit_rate_pct`（保留真实的 `0.0%`），按 `min(disc_cap=0.25, 0.18 * hit_frac)` 折算节省量；
   - **MegaMoE v2 Fused 直接整段替换**：若 `megamoe_fused_active=True`，以 `mean_megamoe_fused_ffn_comm_us` 整段替换 `tot_ffn`，仅保留未被覆盖的辅助通信 `uncovered_comm_us`；
   - **单一真相通信口径（Direction B）**：当 `comm_skipped_for_lockstep=True` 且未启用 `comm_window_active` 时，直接采用 Stage 4e 实测 `total_comm_max_dur_us` / `mean_comm_max_dur_us` × `tbo_scale` + `uncovered_comm_us`；否则在 L2 基线通信上叠加 `tbo_scale * (arrival_skew + 0.5 * finish_tail)`。

**输出**：`{applied, tot_proj, tot_attn, tot_ffn, tot_glue, tot_comm, tot_l2_saved_us, heuristic_l2_stripped_us, lockstep_l2_saved_us, lockstep_skew_added_us, comm_source, moe_ffn_comm_source, tbo_scale_source}`。

### 5.4 常驻引擎池 `MicroarchServerPool` 与 NDJSON 协议

**输入**：单条命令 `run_microarch_cmd(cmd, env, timeout, cwd)` 或批量命令 `run_microarch_batch(cmds, env, cwd, timeout)`。

**内部实现（`modules/microarch/python/runner.py:424-856`）**：

- **进程池容量与 Fork 安全**：默认单键上限 `_SERVER_POOL_MAX_PER_KEY = 4`、全局上限 `_SERVER_POOL_MAX_TOTAL = 8`；`_check_pid_locked()` 检测进程 fork 后立即清空父进程句柄，防止子进程误关父进程管道；通过 `atexit.register(shutdown_server_pool)` 在退出时发送 `{"cmd":"quit"}\n` 优雅关闭。
- **池键严格隔离 `_make_key()`（`runner.py:432-462, 579-583`）**：
  `key = ((realpath, st_dev, st_ino, st_size, st_mtime_ns), cwd_abs, (relevant_env_frozenset, extra_env_frozenset))`；
  其中环境变量前缀过滤集合为 `("HSIM_", "OMP_", "OPENMP_", "GOMP_")`，二进制重新编译（`ino`/`mtime_ns` 改变）或 OpenMP/HSIM 变量变更都会天然隔离到新 daemon，绝不串用旧状态。
- **NDJSON 协议格式**：
  - 单条请求：`{"argv": [...]}\n` → 响应：`{"rc": int, "stdout": str, "stderr": str}\n`；
  - 批量请求：`{"batch": [{"argv": [...]}, ...]}\n` → 响应：`{"results": [{"rc": int, "stdout": str, "stderr": str}, ...]}\n`（响应长度必须严格等于请求条数）。
- **断管重连与 Cold-CLI 回退伪码**：

```text
function MicroarchServerPool.run_cmd(cmd, env, timeout, cwd):
    if HSIM_DISABLE_SERVER == "1" or "--server" in cmd[1:] or key is None:
        return subprocess.run(cmd, capture_output=True, text=True)   # 直接 Cold-CLI
    worker = _acquire(cmd[0], key, cwd_abs, env)
    if worker is None:                                               # 达并发上限或 spawn 失败
        return subprocess.run(cmd, capture_output=True, text=True)   # Cold-CLI 回退
    healthy = False
    try:
        resp = worker.request(cmd[1:], timeout=timeout)              # select() + 非缓冲 os.read 64KB
        validate resp["rc"] and isinstance(stdout/stderr, str)
        healthy = True
        return CompletedProcess(cmd, int(resp["rc"]), resp["stdout"], resp["stderr"])
    except TimeoutExpired:
        _release(worker, healthy=False)                              # 终止异常 worker
        raise
    except (BrokenPipeError, EOFError, OSError, ValueError, JSONDecodeError):
        _release(worker, healthy=False)                              # 关闭断管/脏响应 worker
        return subprocess.run(cmd, capture_output=True, text=True)   # 单次无感 Cold-CLI 回退
    finally:
        if healthy: _release(worker, healthy=True)                   # 归还空闲池供复用

# run_batch(): 要求 len(cmds) > 1 且所有命令共享同一 first_key；任意异常时释放脏 worker 并逐条回退 _fallback_single()
```

**输出**：与 `subprocess.run()` 完全同构的 `subprocess.CompletedProcess`（或列表），上层无需感知常驻 daemon 与冷启动差异。

### 5.5 本层当前不足与下一步改进

| 类别 | 当前具体不足 | 影响边界 | 下一步改进方向 |
|---|---|---|---|
| 多卡非对称链路与跨机 RoCE 真实抓包对齐 | 跨节点（`num_gpus > gpus_per_node`）当前依据拓扑配置生成理想 PCIe → NIC → Leaf → Spine 路由与静态 `domain=rdma` 参数，缺乏真实多机 RoCEv2/IB 抓包（ECN/PFC 触发波形、背景业务流量、交换机哈希冲突）对齐 | 跨机 EP All-to-All 与长尾拥塞抖动仍属拓扑参数化估计（G3） | 接入实机 RoCEv2 `perftest`/RCCL-tests 抓包与 NIC PFC/ECN 计数器校准，补充链路级故障与非对称降速模型 |
| 完整 61/80 层多流自动图编译 | 当前 `run_multistream_moe_layer_lockstep()` 需由调用方提供代表层 `stream_event_graph`，生产路径默认依赖 `layers_spec="representative"` 代表层外推而非直接编译完整 61/80 层多流 DAG | 不同层间稀疏路由分布、KV 块表碎片度与异构专家热点差异难以在单代表层中完全体现 | 从 L4 `image_source_dag` 自动切分/导出全层多流 `STREAM`/`EVENT` 程序，并结合 `PersistentSimCache` 分块缓存未变化层 |
| L2→L4 闭环仍含局部启发式系数 | `apply_lockstep_closed_loop_to_step()` 中 L2 命中折扣 `disc_coeff=0.18`、`disc_cap=0.25` 及无双流实测时的 `tbo_scale=0.5` 仍为经验参数 | 当全层未全部纳入单进程 Stage 4e 执行时，边界折算引入小幅估计误差 | 随全层连续锁步与双流实测覆盖率提高，逐步用直接测得的总周期差替代折扣系数 |
| `MicroarchServerPool` 单批同键约束 | `run_microarch_batch()` 要求整批命令共享同一 `first_key`（相同二进制、cwd 与 `HSIM_*`/`OMP_*` 环境），异构批量请求会直接退化到逐条执行；且单批超时后会整批重跑 | 混合测试集或跨环境变量扫描无法充分享受批 RPC 红利 | 在池调度层按 `key` 自动分组（group-by-key）并行提交批量 RPC，并在部分超时时支持未完成子集增量重试 |

---

## 第 6 章：L1 HTR IR 语义规范、ABI 内存布局与 `.htrb` v2 零拷贝加载

本章以代码基线 `HEAD 3d18e8e` 为准，审计 HeteroSim L1 前端表示层（`modules/microarch/src/hsim_model.h`、`hsim_core.h`、`hsim_trace.h`、`main.cpp`）的核心结构体精确 ABI 内存布局、增强型 HTR（HeteroSim Trace IR）指令语义、多流程序加载器、`.htrb` v2 二进制零拷贝加载机制以及 `--server` 守护入口的资源隔离设计。

### 6.1 核心结构体精确 ABI 内存布局

L1 控制面与 L1 数据面（CPU/CUDA）之间，以及 `.htrb` 二进制磁盘格式与内存池之间，均依赖严格定长、可平凡拷贝（`std::is_trivially_copyable`）的 POD/聚合布局。下表数值已于当前基线通过 `g++ -std=c++17` 编译实测校验。

| 结构体 | 源码位置 | `sizeof` | `alignof` | `trivially_copyable` | 关键设计约束与字段摘要 |
|---|---|---:|---:|:---:|---|
| `Inst` | `modules/microarch/src/hsim_model.h:428-448` | **48 B** | 8 B | 是 | 热路径指令：`op`(1B)、5×宽度(5B)、`inst_bytes`/`exec_flags`(2B)、`nlines`(2B)、`dst/dst1/src0..3`(12B)、`aux`/`byte_pc`(8B)、`addr`(8B)、`ext_idx`(4B)；`static_assert(sizeof <= 48)` |
| `InstExt` | `modules/microarch/src/hsim_model.h:406-425` | **80 B** | 8 B | 是 | 冷路径扩展元数据：`wait_val`/`sdma_src`/`sdma_signal_addr`/`sdma_signal_val`/`dst_addr2`(40B)、`wait_timeout`/`claim_lbl0..2`/`claim_limit`/`claim_stride`(24B)、`wait_poll`/`peer_gpu2`(4B)、5×语义枚举字节(5B) + 尾部对齐填充(7B) |
| `MemReq` | `modules/microarch/src/hsim_model.h:457-474` | **48 B** | 8 B | 是 | 控制面→数据面请求：`addr`/`gseq`/`dep`(24B)、`t`/`ctx_id`(8B)、`cu`(2B)、`kind/stage/level/wb/flags/iod_rem/vc_class/domain`(8B)、`io_scale_x16`(2B) + 2B 隐式填充 + `arrive_t`(4B) = 48 B（注意注释未单列 2B 填充，实测 48 B 无误） |
| `Done` | `modules/microarch/src/hsim_model.h:476-485` | **24 B** | 8 B | 是 | 数据面→控制面回包：`gseq`(8B)、`t`/`ctx_id`(8B)、`level/remote/wb/iod_rem`(4B)、`arrive_t`(4B，填满原尾部 4B padding，保持 8B 对齐) |
| `AddrRegion` | `modules/microarch/src/hsim_model.h:270-275` | **24 B** | 8 B | 是 | `REGION` 内存域声明：`base`(8B)、`size`(8B)、`domain`(1B)、`gpu`(2B，`-1` 表示未绑定) + 对齐填充(5B) |
| `WaveBinding` | `modules/microarch/src/hsim_core.h:40-48` | **112 B** | 8 B | 是 | 模板实例绑定参数：`kMaxGrps=8`；`offs[8]`(64B)、`grp_peers[8]`(16B)、`grp_scale_x16[8]`(16B)、`flag_off`(8B)、`peer`(2B)、`active`(1B) + 尾部填充(5B) |
| `HtrbV2Header` | `modules/microarch/src/hsim_trace.h:198-212` | **64 B** | 8 B | 是 | `.htrb` v2 固定文件头：`magic[4]`(`HTRB`)、`version`/`flags`(4B)、`inst_size`/`ext_size`/`n_phases`/`n_tmpls`/`n_wgs`/`reserved`(24B)、`inst_sec_off`/`ext_sec_off`/`meta_sec_off`/`file_bytes`(32B)；`static_assert(sizeof == 64)` |
| `CacheLine` | `modules/microarch/src/hsim_model.h:490-494` | **16 B** | 8 B | 是 | L2/MALL 行状态：`tag`(8B)、`last_use`(4B，bit 31 为 `DIRTY_BIT`)、`ready`(4B) |
| `BankState` | `modules/microarch/src/hsim_model.h:503-510` | **32 B** | 8 B | 是 | HBM Bank 状态：`open_row`(8B)、`free_at/last/last_wr/act_t/hit_streak`(20B) + 4B 填充 |
| `HbmChanState` | `modules/microarch/src/hsim_model.h:512-522` | **64 B** | 8 B | 是 | HBM3 通道状态：精确占满单条 64B 缓存行，含 1/16-cycle `bus_free_subtick` 与 FR-FCFS 写排空位 |
| `XgmiLinkState` | `modules/microarch/src/hsim_model.h:524-531` | **2072 B** | 8 B | 是 | xGMI3 链路状态：`next_subtick`(8B)、`cred_ring[512]`(2048B)、4×`uint32_t`(16B) |

**冷热分离与ABI守卫机制**：
- **输入**：编译器/提取器构造的指令流与元数据。
- **内部实现**：`Inst` 仅保留控制面逐拍取指/依赖检查/发射所需的 48B 热字段；仅在 `CBR wait=`、`ATOMIC`、`SDMA*`、`CLAIM_*` 或显式 `signal=` 出现时，才向 `WaveTemplate::exts` 或 `Workgroup::wave_exts` 追加 `InstExt` 并回填 `Inst::ext_idx`。`hsim_model.h:449-451` 对 `Inst`、`InstExt` 施加了 `std::is_trivially_copyable` 静态断言，`hsim_trace.h:213` 对 `HtrbV2Header` 施加了 `sizeof == 64` 断言；同时 `parse_htrb_v2_buffer()`（`hsim_trace.h:565`）在加载期校验 `h.inst_size == sizeof(Inst)` 与 `h.ext_size == sizeof(InstExt)`，彻底阻断跨版本 ABI 错位静默解析。
- **输出**：可直接落盘为连续 Flat Pool、并由 POSIX `mmap()` 按原生指针类型重解释的二进制指令数组。

`Inst::exec_flags`（1B）与 `Inst::aux`（4B）复用位域编码以维持 48B 上限：

- `exec_flags`：bit 0 = `EXEC_DIV`（分歧分支）、bit 1 = `EXEC_RECONV`（重汇聚点）、bit 2 = `EXEC_VC_BULK`（`0=VC_LATENCY` / `1=VC_BULK`）、bits 3..5 = `MemDomain`（`0=DOM_AUTO`..`5=DOM_SHARP`）。
- `mem_aux()`（`hsim_model.h:61-66`）：bits 0..15 = `line_stride`、bits 16..17 = `MemPattern`、bits 18..23 = `gather_k`（1..63）、bits 24..31 = `MemFlags`（`MEM_SC0`/`MEM_SC1`/`MEM_NT`/`MEM_PARTIAL`）。
- `lds_aux()`（`hsim_model.h:44-49`）：bits 0..15 = `word_stride`、bits 16..17 = `LdsWidth`、bits 18..19 = `MemPattern`、bits 20..25 = `gather_k`。
- `branch_aux()`（`hsim_model.h:354-356`）：bits 0..23 = `target_pc`（16M 指令寻址上限）、bits 24..27 = `BranchMode`（`BR_PROB`/`BR_LOOP`/`BR_MASK`/`BR_EVENT`）。

### 6.2 增强 HTR IR 原语总表

`hsim_trace.h:908-1710` 定义了完整的文本 HTR IR 语法及降级（lowering）规则。下表按语义分层汇总全部核心原语：

| 分类 | 原语 / 语法 | 目标 `Op` / 结构 | 关键修饰符与内部语义 |
|---|---|---|---|
| **元信息与地址域** | `HEADER k=v ...` | `TraceHeader` | 支持 `schema_ver`/`arch`/`name`/`grid`/`block`/`waves_per_wg`/`gpus`/`k_tile_scale` |
| | `REGION <base> <size> [domain=...] [gpu=<g>]` | `AddrRegion` | 声明虚拟地址段所属传输域（`local/xgmi/rdma/host/sharp`）及默认归属 GPU |
| **模板与工作组** | `TEMPLATE <name>` ... `ENDTEMPLATE` | `WaveTemplate` | 抽取共享指令骨架并记录每条 VMEM 指令的 `addr_grps`（`0..7`，非 VMEM 为 `255`） |
| | `WAVE_FROM <name> [offs=...] [peers=...] [scales=...] [flag_off=...] [peer=...]` | `WaveBinding` | 零拷贝引用 `WaveTemplate` 并绑定最多 `kMaxGrps=8` 组地址偏移、目标 GPU 与 1/16 定点 IO 缩放（`grp_scale_x16`） |
| | `WG [gpu=...] [xcd=...] [vgprs=...] [sgprs=...] [lds=...] [granularity=coarse] [io_scale=...]` ... `ENDWG` | `Workgroup` | 定义 CTA 驻留、硬件占用资源（驱动 `occ_en`）、粗粒度内存语义（`granularity=coarse`）与代表 CTA IO 放大系数 |
| **访存与 LDS** | `LD <addr> <nl> [dst] [s0] [s1] ...` | `OP_LD` | 支持 `nt`/`slc`（`MEM_NT`）、`sc0`/`glc`（`MEM_SC0`）、`sc1`（`MEM_SC1`）、`stride=`、`grp=0..7`、`peer=`、`domain=`、`vc=`、`pattern=`、`signal=` |
| | `ST <addr> <nl> [s0] [s1] ...` | `OP_ST` | 与 `LD` 共享修饰符；`signal=` 设置 `has_explicit_signal=1` 以触发因果送达 |
| | `ASYNC <addr> <nl> ...` | `OP_CP_ASYNC` | 全局内存异步直写 LDS（绕过 VGPR 返回端口 `l1_vgpr_cpl`） |
| | `LDS <stride> [b32\|b64\|r128\|w128] [pattern=...] [dst] [s0] [s1]` | `OP_LDS` / `OP_LDS_ATOMIC` | 编码字步长、CDNA3/4 带宽模式与访存模式，驱动 `lds_cycles_cdna3()` bank 冲突建模 |
| **动态地址与模式** | `pattern=coalesced\|strided\|gather[(K)]\|broadcast` | `MemPattern` + `gather_k` | 控制扇区合并/展开与冲突度；`gather` 缺省 `K=0`（按 `nlines` 或默认步长 37 行展开） |
| | `ADDRTABLE pc=<hex> [peer=<g>] <a0> <a1> ...` | `addr_tables[pc]` | 按 `byte_pc`（回退指令索引）绑定的精确动态 VA 列表，优先级高于 `ADDRSTREAM` 与 `pattern=` |
| | `ADDRSTREAM [peer=<g>] <a0> <a1> ...` | `wave_addrs` | wave 级顺序回放的动态 VA 流，可由 `--addr-trace <csv>` 外部注入 |
| **SDMA 引擎** | `SDMA <src> <dst> <bytes> [peer=] [grp=] [domain=] [vc=] [signal=<addr>[:<val>]]` | `OP_SDMA` | **默认 `VC_BULK`（`vc=1`）**；`InstExt::sdma_src` 记录源地址以建模本地 HBM/L2 读争用 |
| | `SDMA_BCST <src> <dst1> <dst2> <bytes> [peer=] [peer2=] [signal=...]` | `OP_SDMA_BCST` | 1 源读 + 2 目的广播（第二目的走 `dst_addr2`/`peer_gpu2`，半载荷并发计入） |
| | `SDMA_ATOMIC <dst> [peer=] [domain=] [signal=<val>] [vc=]` | `OP_SDMA_ATOMIC` | **默认 `VC_LATENCY`（`vc=0`）**；完成后向目标地址执行 ADD 语义信号写入 |
| | `SDMA_QUIET` / `SDMA_POLL <addr> [until=] [op=] [timeout=]` | `OP_SDMA_QUIET` / `OP_CBRANCH(BR_EVENT)` | `SDMA_QUIET` 阻塞至本 GPU 所有在飞 SDMA 排空；`SDMA_POLL` 编译期降级为自循环 `BR_EVENT` |
| **同步与原子** | `FENCE [scope=wg\|agent\|system] [sem=acq\|rel\|acq_rel]` | `OP_FENCE` | 显式内存屏障；`acq` 失效本地 L1、`rel` 排空 XCD L2 脏行、`system` 叠加 `coh_probe_lat` |
| | `ATOMIC <addr> <nl> [op=...] [dtype=...] [scope=device\|system] [signal=...]` | `OP_ATOMIC` | 支持 10 种操作×6 种类型；`scope=system` 自动附加 `MEM_SC1`，受 `atomic_if_supported()` 校验 |
| **控制流与事件** | `CBR <label> wait=<addr> [until=<v>] [op=ge\|eq\|le\|ne] [poll=<c>] [timeout=<c>]` | `OP_CBRANCH(BR_EVENT)` | 事件驱动自旋等待；另支持 `prob=`（`BR_PROB`）、`loop=`/`stride=`（`BR_LOOP`）、`mask=`（`BR_MASK`）及语法糖 `LOOP`/`ENDLOOP` |
| **持久化与阶段** | `CLAIM_TICKET <addr> [owner=] [producer=] [consumer=] [producers=<N>] [peer=]` | `OP_CLAIM_TICKET` | 持久化核原子票据角色认领，按单线程到达序分派至 3 个目标标签 |
| | `CLAIM_TILE <addr> [done=] [tiles=<N>] [stride=<B>] [xcd_stripe=0\|1] [peer=]` | `OP_CLAIM_TILE` | 动态工作块认领；支持按 XCD 分片计数器（`xcd_stripe=1`）消除跨 XCD 争用 |
| | `PHASE <name>` | `OP_PHASE` | 零周期（`inst_bytes=0`）时间轴阶段标记，经 `PhaseRegistry::intern()` 驻留为整数 ID |
| **等待与控制** | `WAITCNT`/`DEPCTR`/`CPWAIT`/`SETPRIO`/`BARRIER`/`NOP`/`EXIT` | 对应 `Op` | `CPWAIT <n>` 降级为 `OP_WAITCNT(vm=n)`；`DEPCTR` 写入第 4 字节 `depctr` |
| **多流编排顶层** | `STREAM` / `KERNEL` / `ENDKERNEL` / `EVENT_RECORD` / `EVENT_WAIT` | `KernelDispatch` | 仅由 `load_htr_program()` 顶层解析，支持外部 `trace=` 或内联 `ENDKERNEL` 块 |

所有算术/访存/控制指令还统一支持周期级属性修饰符（`apply_cycle_attr()`，`hsim_trace.h:35-48`）：`src2=`/`src3=`/`dst1=`/`dw=`/`s0w=..s3w=`/`bytes=`（4..16B）/`pc=`/`div=`，为 L1 `cycle_mode` 的 Operand Collector、Scoreboard 与 SQC I-Cache 提供精确字段。

### 6.3 域名解析规则与 `load_htr_program()` 多流加载流程

#### `apply_region_and_domain()` 与 `apply_peer_inst()`

位于 `hsim_trace.h:111-141`，在解析每条 `LD`/`ST`/`ASYNC`/`ATOMIC`/`SDMA`/`SDMA_BCST`/`SDMA_ATOMIC` 指令后立即调用。

- **输入**：待完善指令 `Inst& ins`、指令级 `int& peer`、是否显式指定 `vc=` 的布尔值 `explicit_vc`、`REGION` 表 `regions`、`gpu_shift`。
- **内部实现**：
  ```cpp
  local_va = ins.addr & ((1ull << gpu_shift) - 1ull);
  if (ins.domain() == DOM_AUTO && !regions.empty()) {
    for (const auto& reg : regions) {
      if (local_va >= reg.base && local_va < reg.base + reg.size) {
        if (reg.domain != DOM_AUTO) ins.set_domain((MemDomain)reg.domain);
        if (peer < 0 && reg.gpu >= 0) peer = (int)reg.gpu;
        break;  // 首次命中即返回
      }
    }
  }
  // 跨节点 RDMA 默认归入 VC_BULK，避免阻塞延迟敏感的 decode/sync 同步包
  if (ins.domain() == DOM_RDMA && !explicit_vc) ins.set_vc_class(1u);
  ```
  随后 `apply_peer_inst()` 仅在指令高地址（`ins.addr & ~va_mask`）尚未指定目标 GPU 时，将 `peer << gpu_shift` 填入，确保显式高位地址永远不被 `REGION`/`peer=` 覆盖。而在模板/循环偏移计算时，`fold_remote_addr()` 仅对低 `gpu_shift` 位加偏移并屏蔽进位，防止远端目标 GPU ID 被偏移污染。
- **输出**：已填好 `domain`、`vc_class` 与高/低位地址语义的 `Inst`。

#### `load_htr_program()` 多流程序加载流程

位于 `hsim_trace.h:1739-1896`，负责识别顶层含 `KERNEL` 指令的多核/多流 HTR 程序文件（若为二进制 `.htrb` 或不含顶层 `KERNEL` 则直接返回 `false`，回退单核 `load_htr_trace()`）。

```mermaid
flowchart TD
  A["打开输入文件 (非 .htrb)"] --> B{"扫描顶层是否存在 KERNEL?"}
  B -- "否" --> C["返回 false (走单核 load_htr_trace)"]
  B -- "是" --> D["逐行解析: preamble / STREAM / EVENT_* / KERNEL"]
  D --> E["HEADER / REGION / TEMPLATE 追加至 preamble_lines"]
  D --> F["STREAM 切换 cur_stream"]
  D --> G["EVENT_WAIT ev 写入 pending_waits[stream]"]
  D --> H["EVENT_RECORD ev 追加至 last_kernel_on_stream[stream]"]
  D --> I{"KERNEL 是否含 trace=path?"}
  I -- "是" --> J["resolve_path + load_htr_trace (缓存加载)"]
  I -- "否 (内联块)" --> K["收集至 ENDKERNEL, 写临时文件并调用 load_htr_trace_uncached"]
  J --> L["消费 pending_waits[stream] 并注册 last_kernel_on_stream"]
  K --> L
  L --> M["输出 KernelDispatch 列表与 TraceHeader"]
```

- **解析缓存**（`hsim_trace.h:1703-1733`）：
  - **输入**：`path`、`gpu_shift` 及可选 `out_header`。
  - **内部实现**：以 `(path, file_size, mtime, gpu_shift)` 为键维护上限 32 条的线程安全进程内 `std::map` 缓存（满时驱逐 `cache.begin()`），每条 `CachedTrace` 同时持有 `std::shared_ptr<HtrbMmapRegion>` 保障映射生命周期不被提前 `munmap()`；命中时向调用方返回 `grid` 拷贝以保证调用方独立修改不影响缓存。
  - **输出**：完整 `std::vector<Workgroup>` 与可选 `TraceHeader`。

- **内联 `KERNEL` 块与多流事件绑定细节**（`hsim_trace.h:1770-1892`）：
  - **输入**：顶层含 `KERNEL` 指令的 `.htr` 多流程序文件。
  - **内部实现**：全局 `HEADER`、`REGION`、`TEMPLATE ... ENDTEMPLATE` 统一收集进 `preamble_lines`，供每个内联 `KERNEL ... ENDKERNEL` 块共享前置声明；`EVENT_WAIT ev [stream=s]` 入队 `pending_waits[s]`，并在该流下一条 `KERNEL` 发射时一次性迁入 `kd.wait_events`；`EVENT_RECORD ev [stream=s]` 追加至 `last_kernel_on_stream[s]` 对应 `KernelDispatch::record_events`；另支持直接在 `KERNEL` 行内联 `wait=`/`record=`/`role=`/`launch_cyc=`/`start_delay=`/`flush_l1=`/`flush_l2=`。
  - **输出**：可直接喂给 `Sim::run_lockstep()` 的 `std::vector<KernelDispatch>`（含 `stream`/`wait_events`/`record_events`）。

### 6.4 `.htrb` v2 二进制格式与零拷贝加载机制

为消除大 trace 文本解析开销，`.htrb` v2（`hsim_trace.h:177-810`）将所有指令与扩展记录聚合为连续的 64 字节对齐池，并在 POSIX 平台通过 `mmap()` 实现零拷贝映射读取。

```mermaid
flowchart LR
  H["HtrbV2Header (64 B, magic=HTRB, ver=2)"] --> P1["Inst[] Pool (inst_sec_off, 64B 对齐, 每项 48B)"]
  P1 --> Z1["0 填充至 64B 边界"]
  Z1 --> P2["InstExt[] Pool (ext_sec_off, 64B 对齐, 每项 80B)"]
  P2 --> Z2["0 填充至 64B 边界"]
  Z2 --> P3["Meta Section (meta_sec_off, 64B 对齐: pool计数 / Header / Phase表 / Template与WG描述符 / AddrTable)"]
```

**`meta_sec_off` 元数据段顺序布局**（`save_htrb_trace_v2()`, `hsim_trace.h:429-515`）：

| 顺序 | 字段内容 | 编码格式 | 备注 |
|---:|---|---|---|
| 1 | `inst_count` / `ext_count` | `2 × uint64_t`（16 B） | 预留并回填，供加载期核对 section 边界 |
| 2 | `TraceHeader`（当 `flags & 1`） | 定长字段 + `arch`/`name` 字符串 + `AddrRegion[]` | 每个 `AddrRegion` 24 B 原生二进制拷贝 |
| 3 | `phase_names[n_phases]` | `n_phases` 个 `(uint32_t len, bytes)` | 加载期经 `intern_phase()` 重映射为进程内 `OP_PHASE` ID |
| 4 | `templates[n_tmpls]` | `(ioff, ni, eoff, ne, n_grps, addr_grps[], addr_tables)` | 引用 `Inst[]`/`InstExt[]` 池的偏移切片，共享模板指针去重 |
| 5 | `workgroups[n_wgs]` | WG 属性 + `nw` 条 wave 描述（模板 ID+112B `WaveBinding`，或池切片）+ `wave_addrs[]` + `wave_addr_tables` | `WAVE_FROM` 共享模板时仅存 4B ID + 112B `WaveBinding`，显著缩减文件体积 |

**`load_htrb_trace_v2()` 三段式契约**（`hsim_trace.h:718-759`）：
- **输入**：`.htrb` 文件路径、`out_header` 与可选 `out_mmap`。
- **内部实现**：先 `::stat()` 获取 `fsz` 并校验 `>= sizeof(HtrbV2Header)`；当 `fsz >= kHtrbMmapMinBytes (4096 B)` 且未设 `HSIM_HTRB_NO_MMAP=1` 时，调用 `::open(O_RDONLY)` → `::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0)` → 立即 `::close(fd)`，并封装至 RAII `HtrbMmapRegion`；随后调用 `parse_htrb_v2_buffer()` 完成全部 64B 对齐、`inst_size`/`ext_size` 与偏移越界校验，以及切片装载。若文件 `< 4KB`、非 POSIX、显式禁用 mmap 或 `mmap` 失败，则平滑回退单次 `ifstream::read()`。
- **输出**：已校验的 `grid`、`TraceHeader` 以及绑定至缓存生命周期的 `shared_ptr<HtrbMmapRegion>`（析构时自动 `::munmap`）。

| 机制维度 | 实现细节（源码锚点） | 行为与环境变量控制 |
|---|---|---|
| **写盘默认版本** | `save_htrb_trace()`（`hsim_trace.h:551-556`） | 默认写 v2；设置 `HSIM_HTRB_VER=1` 回退 `save_htrb_trace_v1()` |
| **64B 对齐与边界校验** | `htrb_align64()` + `parse_htrb_v2_buffer()`（`hsim_trace.h:216, 558-608`） | 强校验 `(off & 63) == 0`、`inst_size/ext_size`、以及 `inst_count*48 <= ext_sec_off - inst_sec_off` 等全部越界条件 |
| **POSIX `mmap` 零拷贝** | `load_htrb_trace_v2()`（`hsim_trace.h:718-759`） | 文件大小 `>= kHtrbMmapMinBytes (4096 B)` 且未设 `HSIM_HTRB_NO_MMAP=1` 时，调用 `::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0)` 并立即 `::close(fd)` |
| **RAII 生命周期** | `struct HtrbMmapRegion`（`hsim_trace.h:177-196`） | 禁拷贝、可移动；析构及 `reset()` 调用 `::munmap(addr, len)`；由 `load_htr_trace()` 进程缓存的 `shared_ptr` 持有 |
| **安全回退路径** | `load_htrb_trace()`（`hsim_trace.h:748-812`） | 小于 4 KB、非 POSIX、设 `HSIM_HTRB_NO_MMAP=1` 或 `mmap` 失败时回退单次 `ifstream::read()`；检测到 `ver == 1` 自动走 v1 逐项反序列化，v2 自动分发至 `load_htrb_trace_v2()` |

### 6.5 `main.cpp` 执行入口、`--server` 协议与智能 OpenMP 线程上限

#### `--server` NDJSON 守护协议与状态隔离

`main.cpp:2875-3191` 实现常驻进程模式（`heterosim_cpu --server`），消除 Python 编排层高频 `fork/exec` 及进程内 `.htr`/`.htrb` 缓存冷启动开销：

1. **NDJSON 单条与批量协议**（`parse_server_request()`，`main.cpp:2875-2950`）：
   - 单条请求：`{"argv":["--trace","foo.htrb",...]}` → `{"rc":0,"stdout":"...","stderr":"..."}\n`
   - 批量请求：`{"batch":[["--trace",...],{"argv":[...]}]}` → `{"results":[{...},{...}]}\n`（禁止与 `argv`/`cmd` 混用；单条解析失败仅标记对应项 `valid=false`，不影响同批其余项）
   - 优雅退出：`{"cmd":"quit"}` 或 stdin EOF 均以退出码 `0` 退出；拒绝在请求体内嵌套 `--server`（返回 `rc=2`）。
   - 输出采用 `write_all_fd()`（`main.cpp:2952-2965`）循环处理 `EINTR` 与短写。
2. **`ServerItemGuard` 状态隔离**（`main.cpp:2998-3062`）：
   - **输入**：`orig_out`/`orig_err`（启动时 `::dup` 保存的真实 stdout/stderr fd）与初始 `default_omp_threads`。
   - **内部实现**：构造/析构时嵌入 `CliGlobalGuard` 调用 `reset_cli_globals()`（`main.cpp:1712-1718`），清零 `g_shared_clock`、`g_fabric_backend`、`g_signal_events`、`g_routing_plan` 及 `hsim::reset_sim_warning_flags()`（`br_overflow_warned_flag`/`atomic_if_warned_flag`）；同时在构造与析构阶段将 OpenMP 线程数恢复至 `default_omp_threads`，防止单次请求的 `--threads` 或自动上限泄漏至后续请求。
   - **无死锁捕获**：通过 `std::tmpfile()` 创建匿名磁盘/tmpfs 临时文件，经 `flush` + `clearerr` + `::dup2()` 重定向 `STDOUT_FILENO`/`STDERR_FILENO`；执行 `run_cli()` 后立即 `restore()` 并由 `read_all_tmpfile()` 一次性读回。因临时文件无固定容量管道上限，彻底杜绝大 JSON/诊断输出导致父子管道缓冲区死锁。

#### Round 13 智能默认 OpenMP 线程上限 `compute_auto_omp_threads()`

在 `main.cpp:1728-1731` 定义，并在 `main.cpp:2067`（常规配置校验后）与 `main.cpp:2330`（`M2` 缩减出 `c_sim` 后）两处调用：

```cpp
static int compute_auto_omp_threads(const Config& cfg, int max_threads) {
  const int domains = std::max(1, cfg.sim_gpus() * cfg.xcd_per_gpu);
  return std::min(std::max(1, max_threads), std::max(1, std::min(8, domains)));
}
```

- **触发条件**：仅在用户未显式传入 `--threads`（`threads == 0`）且环境未设置 `OMP_NUM_THREADS`（`!omp_env_explicit`）时生效。
- **工程收益**：高核数宿主机（如 64–128 核）默认创建的 OpenMP 线程池远大于单个模拟任务的实际 XCD 域数量（例如 1 GPU×8 XCD 或 1 GPU×4 XCD），每个窗口屏障（`#pragma omp parallel for`）都产生高额自旋等待与跨 NUMA 同步开销。将该上限钳制在 `min(8, sim_gpus * xcd_per_gpu)` 后，Round 13 实测取得 **22.3x / >60x** 的端到端加速提升，且因保持每 XCD 串行执行与屏障后确定性归并，结果 100% bit-exact。

### 6.6 本层当前不足与下一步改进

| 编号 | 当前不足与源码位置 | 工程影响 | 下一步改进方向 |
|---|---|---|---|
| **6.1** | `hsim_core.h` 内仍残留 **16 处** fatal `std::exit()`（`462/466/499/511/518/837/957/974/1206/1295/1301/1694/1827/1833/2268/5237`） | 在 `--server` 常驻进程模式下，任一异常请求（如缺少 `OP_EXIT`、deadlock、`ctx_id` 越界）会直接终止整个守护进程 | 将 `load()`/`run()`/`new_pend()` 等入口改为返回错误码或异常，由 `run_cli()` 统一捕获并转换为单条 NDJSON 错误响应 |
| **6.2** | `load_htr_program()` 解析内联 `KERNEL ... ENDKERNEL` 块时（`hsim_trace.h:1778-1792`）将文本写入 `/tmp/hsim_prog_k_*.htr` 再解析删除 | 引入磁盘 I/O 与潜在权限/残留文件风险 | 重构 `load_htr_trace_uncached()` 接受 `std::istream&` 参数，使用 `std::istringstream` 内存零落盘解析 |
| **6.3** | `.htrb` v2 虽实现 `mmap` 映射，但 `parse_htrb_v2_buffer()` 仍将切片 `memcpy` 进 `std::vector<Inst>` / `std::vector<InstExt>`（`hsim_trace.h:635-650`） | 大型多流 trace 在内存占用上仍产生一次副本，且未压缩重复指令模式 | 让 `WaveTemplate`/`Workgroup` 支持只读 `std::span<const Inst>` 直指 `mmap` 区间；对大 trace 引入可选 Zstd/LZ4 块压缩 |
| **6.4** | 当前 `.htrb` v2 写入仅存在于 C++ `save_htrb_trace_v2()`（需先经文本 `.htr` 或 `--compile-htrb`） | Python 前端提取流水线仍需先生成文本 `.htr` 再由 C++ 编译 | 在 Python 提取层提供直写 `.htrb` v2 的 `struct.pack` 编解码器（对齐 `Inst=48B`/`InstExt=80B`/`HtrbV2Header=64B`） |
| **6.5** | `load_dynamic_addr_trace()` 对 `rocprofv3 memory_allocation_trace.csv` 的重定位（`hsim_trace.h:1985-2040`）采用 `(va >> 26) & 0xF` 启发式 SRD 槽映射 | 对超过 16 个活跃分配或偏移回绕的核仅能保证分布级近似 | 结合 HSACO/运行期真实 SRD 基址表建立精确 `alloc_id → base` 映射 |

---

## 第 7 章：L1 控制面微架构执行引擎（CU 流水线、多流调度、事件因果与推进算法）

本章剖析 `modules/microarch/src/hsim_core.h` 中宿主 CPU 控制面的核心执行机制：窗口推进主循环、6 级 `cycle_mode` CU/SIMD 微架构流水线、确定性因果同步与 O(1) 事件索引、以及默认关闭的可选 Layer 2 加速控制器。

### 7.1 主推进循环：`Sim::run()`、`run_lockstep()` 与 `run_lockstep_multistream()`

HeteroSim L1 控制面采用**按 Lookahead 窗口（`W = Config::eff_window()`）分步的保守并行离散事件推进模型**（`hsim_model.h:229-233`：`min(l1_lat + 2*noc_lat + l2_lat, xgmi_prop_lat, --window)`，在 `sqc_en || sl1_en` 时不再计入 `l1_lat`）。三条主执行路径共享同一套核心时序不变量：

- **`Sim::run()`**（`hsim_core.h:607-1185`）：单核或多 CTA 网格执行（含 `M1`/`M4` 控制器接入）。
- **`Sim::run_lockstep()`**（`hsim_core.h:1259-1807`）：多核连续锁步执行，L2/MALL/TLB/HBM row-buffer 跨核常驻热态，各 GPU 独立按自身 CP/ACE 队列推进并自然传递上游到达偏斜。检测到任意不同 `stream` 或非空 `wait_events`/`record_events` 时自动分派至 `run_lockstep_multistream()`（`hsim_core.h:1281`）。
- **`Sim::run_lockstep_multistream()`**（`hsim_core.h:1810-2405`）：同一 GPU 上多条流并发共享 CU/L1/L2/HBM/互联（按所有核最大 `max_wg_size` 统一 `wgs_stride_` 槽位），跨流依赖经 `ev_done_t[g][ev]` 严格因果约束；仅当 `active_streams_on_gpu(g) == 0` 时才执行 L1 失效与 IO 窗口复位。

```mermaid
flowchart TD
  S["初始化 hw_state / ctx_[0..nx-1] / cycle = 0"] --> L{"仍有活跃 wave / 待发射 kernel?"}
  L -- "否" --> D["最多 8 轮 mem_->advance(INF32) 排空后端并汇总 Stats"]
  L -- "是" --> P1["单线程屏障前处理: drain_sig_writes -> drain_fence_reqs -> refresh_waiters -> process_events"]
  P1 --> P2["advance_streams (lockstep/multi-stream)"]
  P2 --> P3["deadlock 守卫: force_wake_deadlock"]
  P3 --> P4{"inflight == 0 且全阻塞/全等待发射?"}
  P4 -- "是" --> FF["零损快进 cycle = min(next_event_horizon, next_launch_h)"]
  P4 -- "否" --> ST["计算窗口步长 step (M4 乘子 -> launch_h 截断 -> exact_event_step)"]
  FF --> P1
  ST --> OMP["OpenMP 并行: for x in 0..nx-1 -> run_window(x, cycle, end)"]
  OMP --> SD["屏障后确定性提交: drain_sdma_evs()"]
  SD --> SR["收集各 XCD out[] -> sort_reqs_by_gseq(nr)"]
  SR --> BE["clock_->advance_to(end) -> mem_->advance(nr, end, done)"]
  BE --> AD["apply_done(d, tot) 回填 L1/SQC/MSHR/信号/CLAIM 返回"]
  AD --> M1{"M1 稳态检测达标 (CV < 0.5%)?"}
  M1 -- "是 (仅 run)" --> EXT["外推剩余迭代/CTA 并跳出"]
  M1 -- "否" --> L
  EXT --> D
```

- **输入**：`Config::eff_window()` 决定的Lookahead 上界、各 XCD 的 `ctx_[x]` 队列及（可选）多核 `KernelDispatch[]` 清单。
- **内部实现**：严格遵循“屏障前单线程因果归并 → OpenMP 按 XCD 静态无锁并行 → 屏障后确定性事件/SDMA 提交 → `gseq` 排序 → 数据面推进 → 回填完成”的周期不变式；以下伪码给出三条路径的统一骨架：

```text
while active():
  drain_sig_writes()            # 应用上窗口并行收集的未知写/显式信号
  drain_fence_reqs(tot)         # 执行 AGENT/SYSTEM 级 L2 脏行排空
  refresh_waiters()             # 将 XCD 本地 new_waiters 并入 waiters_ / 索引
  process_events(cycle)         # 触发到期事件并按索引唤醒等待 wave
  if lockstep: advance_streams(cycle)
  force_wake_deadlock(cycle)    # 仅在无在飞请求、无定时器、全阻塞时兜底
  if inflight_cnt_ == 0 and all_parked():
    cycle = min(next_event_horizon(cycle), next_launch_h); continue
  step = exact_event_step(cycle, maybe_m4_step(W), next_launch_h)
  end  = cycle + step
  #pragma omp parallel for schedule(static)
  for x in [0, nx):
    run_window(x, cycle, end)   # 每 XCD 独立 alignas(64) XCtx，零锁推进
  drain_sdma_evs()              # 屏障后按 (t, xcd, cu, wave, seq) 升序提交
  nr = concat_and_sort_by_gseq(ctx_[0..nx-1].out)
  clock_->advance_to(end)
  mem_->advance(nr, end, done)  # L1 数据面推进 (CPU 并行桶排序 / CUDA)
  for d in done: apply_done(d, tot)
  cycle = end
drain_backend_to_empty()
```

- **多流 `run_lockstep_multistream()` 关键调度逻辑**（`hsim_core.h:1810-2190`）：
  1. **槽位统一化**：取全部核最大 `max_wg_size`，令 `wgs_stride_ = uni_wgs_per_cu = clamp(waves_per_cu / max_wg_size, 1, 16)`，各流 CTA 共用 `ctx_[x].ms_cta_queue`。
  2. **跨流因果门控**：`schedule_next_on_stream(g, s, prev_end_t)` 检查 `kernels[k].wait_events` 是否全部在 `ev_done_t[g]` 中完成；未就绪则置 `waiting_event=true`，就绪后取 `dep_t = max(prev_end_t, max ev_done_t)` 并加上 `start_delay_cyc`、`launch_cyc`、`arrival_offset_cyc_by_gpu[g]`。
  3. **完成与重叠度统计**：每当核 `k` 的全部 XCD `k_alive_ctas[k] == 0` 且 `sdma_free_at(g) <= now_cyc`（若是该 GPU 最后一条活跃流还需 `gpu_inflight_[g] == 0`），记录 `ev_done_t[g][ev] = max(slot, end_t)` 并立即唤醒同 GPU 其余等待流；结束时用扫描线精确统计任意 GPU 上 `>= 2` 核并发重叠周期 `concurrent_overlap_cycles`。
- **输出**：全局汇总 `Stats`（以及 lockstep 路径的 `LockstepResult`：`records`、`wake_flows`、`phases`、`cross_kernel_l2_hits`/`cross_kernel_ic_hits`、`concurrent_overlap_cycles`）。

**三条执行路径对比**：

| 执行路径 | 触发条件 | L1 失效与 IO 窗口复位 | 跨核热态保留 | Layer 2 (`M1`/`M4`) |
|---|---|---|---|---|
| `Sim::run()` | 单核 / 单网格 | 启动前初始化 | — | 支持 `M1` 与 `M4` |
| `Sim::run_lockstep()` | 多核且同流、无事件边 | 每 GPU 切换核时按 `flush_l1` 清 L1 并复位 IO 窗口 | L2 / MALL / TLB / HBM 持续热态 | 禁用 `M1`，支持 `M4` |
| `Sim::run_lockstep_multistream()` | 多流或含 `wait_events`/`record_events` | 仅当 `active_streams_on_gpu(g) == 0` 时清 L1 与复位 | 同上 + 跨流并发共享 | 均回退并披露 `multi_stream` |

### 7.2 `run_window_cycle()` 单 CU/SIMD 微架构流水线详析

`run_window()`（`hsim_core.h:3114-3128`）按模式分发至 `run_window_cycle()`（`cycle_mode=1`）、`run_window_cdna()`（`isa=1`）或基础模式。`run_window_cycle()`（`hsim_core.h:4086-4625`）逆序模拟 6 级管线，确保单周期内数据推进无跨级穿越：

```mermaid
flowchart LR
  F["Stage 1-2: Fetch & Decode\n32B fetch packet -> 8-entry IBuffer\nSQC 64KB 8-way + next-line 预取"] --> IS["Stage 3: Scoreboard & Issue\n4-src RAW / WAW / OC WAR\n1 vec/SIMD/4clk + 1 co-issue"]
  IS --> OC["Stage 4: Operand Collector\n1R1W 4-Bank Read Arbiter\nVGPR/AGPR 分离, SGPR 专用端口"]
  OC --> EX["Stage 5: Execute Dispatch\nOldest-First (issue_seq)\nVMEM / LGKM 保序"]
  EX --> WB["Stage 6: Writeback Crossbar\n1R1W 4-Bank Write Arbiter\nMFMA wait_state 标记"]
```

| 流水线阶段 / 子模块 | 源码位置 | 精确微架构行为 |
|---|---|---|
| **Stage 6：Writeback Crossbar** | `hsim_core.h:4113-4161` | 维护独立 4-bank（可配 `rf_banks`）的 `vgpr_wr_used[4][16]`（reg 0..255）与 `agpr_wr_used[4][16]`（reg 256..511）。每条写回追踪本周期自占 bank（`self_vgpr`/`self_agpr`），避免 32×32 MFMA 多拍宽写被误计为写回冲突（`wb_bank_conflicts`）。完成写回时递减 `reg_pending_wr[r]` 并在归零后置 `reg_ready[r] = t` 与 `is_mfma_reg` 标记。 |
| **Stage 5：Execute Dispatch** | `hsim_core.h:4179-4211` | 按 `issue_seq` 升序（oldest-first）遍历已集齐源操作数的 `CollectorUnit`；限制每 SIMD 每周期最多派发 1 条 `OP_ALU`。对 VMEM 域与 LGKM 域分别强制执行同 wave 内老指令阻塞新指令，保证 `vmcnt`/`lgkmcnt` 程序序语义。 |
| **Stage 4：Operand Collector** | `hsim_core.h:4213-4242` | 1R1W 独立 VGPR/AGPR 读 bank 仲裁（oldest-first，每操作数每拍最多读 1 word）。SGPR（`<0` 或 `>=512`）走专用读端口直接清零 `rem_words`。MFMA 累加器（`src2`）命中 `is_mfma_reg(r)` 或 `r == dst` 时通过内部转发旁路（`oc_src_words()`, `hsim_core.h:3167`）。 |
| **Stage 3：Scoreboard & Issue** | `hsim_core.h:4244-4366` | `check_ready_cycle()` 检查：① 全 4 源区间 RAW + CDNA3/4 精确 wait-state（`wait_state_extra()`：`mfma_fwd_extra`/`mfma_valu_extra`/校准 `mfma_nonacc_extra`/`mfma_mem_extra`）；② 严格序区间 WAW（`reg_pending_wr[r] > 0`）；③ 针对在飞 OC 源操作数的 per-wave WAR 保护；④ `waitcnt`（unified `vm`/`lg`/`vs`/`depctr`）；⑤ `vmem_q_cap` 与 `l1_mshr` 预检查。调度支持 `GTO`（贪心保持 `last`）与 `LRR`（轮询）并按 `prio` 插入排序；每周期每活跃 SIMD 最多发 1 条 vector + 1 条 non-vector，且可从其他 SIMD co-issue 1 条空闲 non-vector 指令。 |
| **Stage 1-2：Fetch & Decode** | `hsim_core.h:4368-4499` | 每 CU 每周期选 1 个 wave（`fetch_rr` 轮询）取 **32B fetch packet** 入 `IBuffer`（最多 8 项）。遇未解决分支暂停投机取指，遇 `simt_stk` 重汇聚点先排空 `ibuf`/`oc_inflight` 再恢复 `exec_mask`。若启用 `sqc_en`，查共享 64KB 8-way SQC I-Cache（64B 行，按 `sqc_of_cu` 共享），miss 时发 `REQ_LD` 并按 `sqc_prefetch` 深度触发非阻塞 next-line 预取。 |

#### 功能单元端口仲裁（VALU / MFMA / SFU / SALU / SMEM / VMEM）

`exec_unit_ready_cycle()`（`hsim_core.h:3331-3366`）与发射侧 `lead = oc_min_lead(W, in)` 前瞻（`hsim_core.h:3306-3320`）共同实现发射间隔（II）与执行延迟分离：

- `OP_ALU`：若 `mfma_coexec=1`，受 `valu_port_free_[sl]` 仲裁；支持 `ALU_HALF`（2×）、`ALU_QUARTER`（4×）、`ALU_PK_F32`（双宽 2× 端口周期）。
- `OP_MMA`：独立受 `mma_free_[sl]`（按 `kMfma[idx]` 与 `cdna_gen` 计算 8..64 clk 周期）约束，`mfma_coexec=1` 时同步占用 `valu_port_free_[sl]`。
- `OP_SFU`：受 `sfu_free_[sl]`（间隔 `sfu_interval`）约束。
- `OP_SALU` / `OP_SMEM`：每 CU 独立 `salu_free` / `smem_pipe_free` 管线。
- `OP_LDS` / `OP_LDS_ATOMIC`：每 CU 共享 `smem_free_[cu]`。
- `OP_LD` / `OP_ST` / `OP_CP_ASYNC` / `OP_ATOMIC`：共享 `vmem_free_[cu]`；`OP_LD` 额外受 `vgpr_wb_free_[cu]`（`l1_vgpr_cpl`，`CP_ASYNC` 旁路）与 `l1_mshr` 约束；全部 VMEM 受 `vmem_q_cap` 队列深度反压。

#### LDS `b32`/`b64`/`r128`/`w128` 与 Bank Conflict 建模

`lds_cycles_cdna3()`（`hsim_model.h:1665-1758`）在 `exec_mask` 掩码感知下精确计算每相位组（phase group）的最大 bank 冲突度并累加总周期：

- **CDNA4（`banks=64`, `lanes=64`, 256 B/clk）**：按 `wpl = 1/2/4` 划分 `lpg = 64/32/16` lane 组，理想拍数为 **1 / 2 / 4**（2× CDNA3 带宽）；`LDS_W128` 关闭广播合并（`bcast=false`）。
- **CDNA3（`banks=32`, `lanes=64`, 128 B/clk）**：
  - `LDS_B32`：2 拍 × 32 lane（1 word/lane，开广播）。
  - `LDS_B64`：4 拍 × 16 lane（2 word/lane，开广播）。
  - `LDS_R128`：8 拍非连续 8-lane 相位组 `kR128[8][8]`（如第 0 组 `{0..3, 20..23}`，第 1 组 `{4..7, 16..19}`，精确还原 CDNA3 `ds_read_b128` 硬件交叉路由，4 word/lane，开广播）。
  - `LDS_W128`：8 拍连续 8-lane 相位组（4 word/lane，关闭广播合并）。

#### `pattern=` 扇区与请求放大（`resolve_vmem_lines()`）

`hsim_core.h:3421-3504` 按三级优先级解析每条 VMEM 指令的缓存行地址列表：
1. **`ADDRTABLE`（最高）**：按 `byte_pc`（或指令索引）命中动态地址表，取 `take_n` 条并按 `line_bytes` 对齐去重。
2. **`ADDRSTREAM` / `--addr-trace`**：从 wave 级顺序流取 `req_n` 条对齐去重，记录 `dyn_addr_replayed`/`dyn_addr_wraps`/`dyn_addr_unique`。
3. **压缩 `MemPattern`**：
   - `PAT_BROADCAST`：合并为 **1** 条 `static_eff_addr` 请求。
   - `PAT_GATHER`：展开为 `k = (gk > 0) ? gk : req_n` 条离散请求，步长为 `(lstep > 1) ? lstep : 37` 个缓存行（并计数 `gather_vmem_insts`）。
   - `PAT_COALESCED` / `PAT_STRIDED`：按 `lstep` 展开为 `req_n` 条缓存行；若 `lstep > 1`、`exec_mask != ~0ull` 或 `PAT_GATHER`，则自动置位 `MEM_PARTIAL` 标志（`hsim_core.h:3702, 4888`），触发 L2 store RMW。

#### XCD 级 CU 空转快进与精确 Stall 直方图记账

在 `run_window_cycle()` 每拍末尾（`hsim_core.h:4501-4625`），当 `xcd_all_idle == true`（本周期内该 XCD 所有 CU 均无写回、无活跃 OC、无发射且无取指进展）且 `t + 2 < s1` 时，引擎执行零损跳转：

- **输入**：所有活跃 CU 的 `wb_q`、`vmem_q_rel_`、`mshr_rel_`，及所有未结束 wave 的 `fetch_ready_t`、`barrier_ready`、`nop_until`、`ev_wake_t`、RAW 源寄存器 `reg_ready[r] + wait_state_extra`、`groups`/`lgkm` 完成时间、`simd_issue_free`/FU free 时间。
- **关键边界**：若某个 vector 指令在 `simd != active_simd` 上已经 `STALL_NONE`，则将 `min_wake` 钳制到下一个 `simd` 轮转拍 `t + ((simd + S - active_simd) % S)`，防止误跳过合法发射机会。
- **精确直方图记账**：令 `skip_span = (min_wake - 1) - t`（对应跳过区间 `[t+1, min_wake)`），按 `q = skip_span / S`、`rem = skip_span % S` 将准确拍数分配至每个 SIMD 槽位 `cnt = q + (off < rem ? 1 : 0)`，对各 SIMD 首选阻塞 wave 调用 `record_stall(X, fs, cnt)` 批量累加，随后置 `t = min_wake - 1` 使下轮 `++t` 恰好落在 `min_wake`。该优化**完全零误差**保持了全部 stall 直方图计数器。

### 7.3 因果同步与事件子系统

```mermaid
sequenceDiagram
  participant X0 as XCD 0 (OMP Thread)
  participant X1 as XCD 1 (OMP Thread)
  participant Bar as 单线程屏障 (Sim)
  participant Mem as 数据面 / SDMA Pool
  X0->>X0: 执行 OP_SDMA 写入 ctx_[0].sdma_evs
  X1->>X1: 执行 OP_SDMA_QUIET 设 at_fence=true 写入 ctx_[1].sdma_evs
  Note over X0,X1: OpenMP parallel for 屏障同步
  Bar->>Bar: drain_sdma_evs(): 合并并按 (t, xcd, cu, wave, seq) 升序排序
  Bar->>Mem: sdma_submit_staged() 分配同 GPU 最早空闲引擎
  Mem-->>Bar: 返回 end_t, 写入 X.sig / 解除 QUIET Wave at_fence
  Bar->>Bar: drain_sig_writes() -> dirty_sig_addrs_ / events_
  Bar->>Bar: process_events(now): O(1) 查 waiter_by_addr_ 唤醒目标 wave
```

#### `SdmaEvent` 与确定性 `drain_sdma_evs()`

并行窗口内，各 XCD 的 `OP_SDMA`/`OP_SDMA_BCST`/`OP_SDMA_ATOMIC`/`OP_SDMA_QUIET` 均不直接争抢共享 `sdma_mu_`，而是缓冲到线程私有的 `ctx_[x].sdma_evs`（`hsim_core.h:2613-2629`，含 `t/xcd/cu/wave/seq/kind/vc_class/has_sig/gpu/dst1/dst2/nbytes/addr/sig_addr/sig_val`）。屏障后 `drain_sdma_evs()`（`hsim_core.h:5939-5995`）严格按 `(t, xcd, cu, wave, seq)` 升序排序后串行提交至 `sdma_submit_staged()`，保证同 GPU 多 XCD 并发提交 SDMA 在任意 OpenMP 线程数下结果 100% **bit-exact**。其中远端完成信号遵循单向因果送达（`apply_done()`，`hsim_core.h:5405-5408`）：`sig_t = (d.remote && d.arrive_t > 0 && d.arrive_t <= d.t) ? d.arrive_t : d.t`。

#### `exact_event_step()` 与 O(1) 事件唤醒索引

- **精确步长截断**：`exact_event_step(cycle, step, next_launch_h)`（`hsim_core.h:5558-5567`）计算 `nh = min(next_event_horizon(cycle), next_launch_h)`：若 `cycle < nh < cycle + step` 则精确裁剪为 `nh - cycle`；若 `inflight_cnt_ == 0 && nh > cycle` 直接返回整步 `step`（不再无谓截断至 64）；仅在有在飞访存且无近期已知定时点时回退保守 `min(step, 64u)`。
- **O(1) 唤醒索引**（`hsim_core.h:5482-5650`）：
  - **输入**：本周期到达的 `events_`、屏障后注入的 `dirty_sig_addrs_` 以及已注册的 `waiters_`。
  - **内部实现**：
    - `waiter_by_addr_`（`unordered_map<uint64_t, vector<int>>`）：按监视地址 O(1) 定位等待 wave；
    - `dirty_sig_addrs_`：仅追踪本窗口发生变更的信号地址，无变更且未到定时器（`now < next_waiter_timer_`）则 `process_events()` 立即 O(1) 返回；
    - `timed_waiters_` + `next_waiter_timer_`：仅包含设有 `ev_poll > 0` 或 `ev_deadline != INF32` 的等待者；
    - 唤醒集合 `woken_buf_` 排序去重后按**严格升序 wave ID** 处理，确保 `wake_flows_` 与 `PhaseSpan` 完全确定。
  - **输出**：满足条件（`signal_cond` 为真或 `signal_unknown_`）或超时的 wave 解除 `ev_wait` 并推进 PC/取指重定向（`cycle_mode` 下清 `ibuf` 并加 `branch_flush_lat`）；仅轮询到期则回跳 `ev_tgt` 并计入 `ev_polls`。
- **死锁兜底**：`force_wake_deadlock()`（`hsim_core.h:5684-5738`）仅在无待发射 lockstep kernel、无在飞事件/访存、且所有存活 wave 均无超时保护而全部阻塞时，强制超时唤醒并清零三张索引表。

#### `CLAIM_TICKET` / `CLAIM_TILE`、`OP_FENCE` 与 `atomic_if_supported()`

- **`exec_claim()` + 返回分发**（`hsim_core.h:5409-5446, 5759-5789`）：两者均发出 `REQ_ATOMIC`（`MEM_SC1`，延迟信号）并将 wave 挂起于 `claim_wait = true`。单线程 `apply_done()` 按到达顺序递增 `claim_counters_[claim_key]`：
  - `CLAIM_TICKET`：`ticket == 0` 跳转 `claim_lbl0`（owner），`1 <= ticket <= claim_limit` 跳转 `claim_lbl1`（producer），其余跳转 `claim_lbl2`（consumer）。
  - `CLAIM_TILE`：`tile >= claim_limit` 跳转 `claim_lbl0`（done）；否则优先使用 `routing_plan_[tile].weight_off`，无规划时使用 `tile * claim_stride` 写入 `Wc.loop_addr_off`。启用 `xcd_stripe=1` 时将 `claim_key` 异或 `(x + 1) << 56` 实现每 XCD 独立分片队列。
- **`exec_fence()` + `drain_fence_reqs()`**（`hsim_core.h:5741-5757, 5791-5816`）：`FENCE_ACQ` 立即失效本 CU L1；`FENCE_WG` 施加 4 clk 延迟；`FENCE_REL` 挂起 `at_fence = true` 直至屏障后 `mem_->flush_xcd_l2_dirty()` 排空本 XCD 脏 L2 行；`FENCE_SYSTEM`（非 `zero_io_limit`）额外叠加 `coh_probe_lat`。
- **Infinity Fabric 原子能力矩阵**（`atomic_if_supported()`, `hsim_model.h:344-352`）：在 `effective_atomic_scope()` 判为 `ASCOPE_SYSTEM`（未受 `granularity_coarse` 降级）时校验硬件支持范围：

| 数据类型 (`AtomicDtype`) | Infinity Fabric 原生支持操作 (`atomic_if_supported()`) | 不支持时的行为 |
|---|---|---|
| `ADT_I32` / `ADT_I64` | 全部 10 种（`ADD/MIN/MAX/CAS/SWAP/INC/DEC/AND/OR/XOR`） | — |
| `ADT_F32` / `ADT_F16X2` / `ADT_BF16X2` | 仅 `ATOMIC_ADD` | 计数 `atomic_unsupported` 并输出一次警告，退化为普通 RMW |
| `ADT_F64` | 仅 `ATOMIC_ADD` / `ATOMIC_MIN` / `ATOMIC_MAX` | 同上 |

### 7.4 可选 Layer 2 控制机制（默认全部关闭）

三条控制面微损加速开关默认均关闭（`false` / `1` / `1.0`），确保默认路径 **100% bit-exact**；开启后每次运行均向 `Stats::layer2_disclosures` 写入结构化 `Layer2Disclosure` 审计记录（含 `policy`/`kind`/`skip_reason`/节省指标）。

| 机制 | CLI 参数与默认 | 内部工作机制（源码锚点） | 硬禁用与即时回退规则 |
|---|---|---|---|
| **M1** 稳态早停 | `--steady-early-stop`（默认关） | 在 `Sim::run()`（`hsim_core.h:666-765, 868-956`）识别主导循环（`trip >= 32`）或大量非驻留 CTA（`total >= max(12, 4*resident)`）；预热后连续收集 `kM1ReqWins=3` 个采样窗口，计算 `IPC`/`stall_frac`/`mem_rate`/`cyc_per_unit` 四项变异系数最大值 `cv_max`；当 **`cv_max < 0.005`（0.5%）** 且剩余单元充足时提前终止并线性外推周期与指标。 | 经 `detect_comm_sync_reason()`（`hsim_core.h:388-448`）与调用上下文硬禁用：① `multi_gpu` / `multi_gpu_target` / `multi_stream` / `lockstep` / `external_events`；② 指令含 **`OP_ATOMIC`、`OP_SDMA`/`OP_SDMA_BCST`/`OP_SDMA_ATOMIC`/`OP_SDMA_QUIET`、`OP_CLAIM_TICKET`/`OP_CLAIM_TILE`、`CBR BR_EVENT`**；③ 域名含 `DOM_XGMI`/`DOM_RDMA`/`DOM_SHARP` 或 `remote_peer_addr`/`remote_peer_binding`；④ 未达收敛阈值时自动跑完全量并披露 `cv_above_threshold`。 |
| **M2** 对称 XCD 缩减 | `--adaptive-xcd-scale <S>`（`S∈{1,2,4,8}`，默认 `1`） | 在 `main.cpp:2203-2318` 校验 `xcd_per_gpu` 与 `hbm_channels` 均被 `S` 整除且网格各 XCD CTA 数/wave 数/指令数严格对称后，构造缩减配置 `c_sim`（等比缩小 `xcd_per_gpu /= S`、`hbm_channels /= S` 与对应资源）仅仿真前 `nx/S` 个 XCD。 | 复用 M1 同源 `detect_comm_sync_reason()` 硬禁用清单，另硬禁用 `multi_gpu_lockstep`/`lockstep_program`/`multi_kernel`/`external_events` 及不整除/非对称网格。 |
| **M4** 加速窗口 | `--fast-window <mult>`（`1.0<=mult<=2.0`，默认 `1.0`） | 在无跨窗口同步风险时将窗口放大至 `round(W * mult)`（`hsim_core.h:767-809, 1581-1662`），减少 OpenMP 屏障与后端调度频次。 | 静态检测到 `events_` 或原子/`BR_EVENT` 指令直接锁死 `1.0x`；动态阶段只要存在 `has_pending_events()`、`!waiters_.empty()` 或 `m4_has_atomics()`，**即时回退 `1.0x`** 并累计 `fallback_to_1x_events`；`run_lockstep_multistream()` 中默认强制 `1.0x` 并写入回退披露。 |

**`detect_inst_comm_sync()` / `detect_comm_sync_reason()` 硬禁用判定源表**（`hsim_core.h:388-448`，`M1` 与 `M2` 共用单一真源）：

| 类别 | 触发条件 | 返回 `skip_reason` |
|---|---|---|
| 1. 原子操作 | `OP_ATOMIC` | `"op_atomic"` |
| 2. SDMA 搬运/同步 | `OP_SDMA` / `OP_SDMA_BCST` / `OP_SDMA_ATOMIC` / `OP_SDMA_QUIET` | `"op_sdma"` / `"op_sdma_bcst"` / `"op_sdma_atomic"` / `"op_sdma_quiet"` |
| 3. 持久化动态认领 | `OP_CLAIM_TICKET` / `OP_CLAIM_TILE` | `"op_claim_ticket"` / `"op_claim_tile"` |
| 4. 事件驱动等待 | `OP_CBRANCH` 且 `branch_mode == BR_EVENT` | `"cbr_event"` |
| 5. 跨芯片/跨节点域 | `DOM_XGMI` / `DOM_RDMA` / `DOM_SHARP` | `"dom_xgmi"` / `"dom_rdma"` / `"dom_sharp"` |
| 6. 远端地址/绑定 | `num_gpu > 1` 且非 `DOM_LOCAL` 的 VMEM `home_gpu != 0`，或 `WaveBinding.peer/grp_peers > 0` | `"remote_peer_addr"` / `"remote_peer_binding"` |
| 7. 多 GPU/多流上下文 | `sim_gpus() > 1` / `wg.target_gpu > 0` / `is_multi_stream` | `"multi_gpu"` / `"multi_gpu_target"` / `"multi_stream"` |

> 所有 Layer 2 禁用与回退记录均以统一 `Layer2Disclosure` JSON 结构输出至报告，确保精度边界对审计完全透明。

### 7.5 本层当前不足与下一步改进

| 编号 | 当前不足与源码位置 | 工程影响 | 下一步改进方向 |
|---|---|---|---|
| **7.1** | `run_window_cycle()` 的 Stage 3 候选遍历与闲置快进均在 CU 内逐 wave 线性扫描 `0..waves_per_cu`（`hsim_core.h:4340, 4520`） | 大 `waves_per_cu`（如 32/40）下每周期仍有较高控制面分支开销 | 引入每 CU/SIMD 的 **per-wave ready bitmask**（`uint64_t`），配合 `__builtin_ctzll` 在 O(1) 定位可发射 wave 并剪枝空转扫描 |
| **7.2** | `run_lockstep_multistream()` 采用全核最大 `max_wg_size` 统一槽位（`hsim_core.h:1853, 1877`）且未接入 `M1`/`M4` | 混跑小 WG（1–2 wave）与大 WG（4–8 wave）并发流时存在槽位对齐碎片 | 将 `WgState` 改为按位图动态连续分配 wave 区间，支持异构 `wg_size` 紧凑共驻 |
| **7.3** | 多流并发模式下对共享 L1/TCP、SQC I-Cache 与 CP/ACE 硬件发射队列（doorbell/HQD）仍采用简化切换策略（`hsim_core.h:2059-2065`） | 无法精确刻画并发计算流与通信流争用同一 CU 时产生的细粒度 L1 互驱逐与 CP 排队延迟 | 为每 GPU 增加多 HQD 队列仲裁模型及按 stream 标记的 L1/SQC 干扰统计计数器 |
| **7.4** | `OP_WAITCNT` 对 `vscnt` 与 `vmcnt` 虽区分了 `is_store`，但在 `exec_unit_ready_cycle` 与统一 `W.groups` 队列中仍共享线性头扫描（`hsim_core.h:3284-3298`） | 面对深度乱序 `s_waitcnt vmcnt(N) lgkmcnt(M)` 组合时，跨队列追踪粒度不够细 | 将 `vmcnt`（read）、`vscnt`（write）、`lgkmcnt`（LDS/SMEM）拆分为独立环形计数器，精确还原 CDNA3/4 乱序完成语义 |
| **7.5** | `exact_event_step()` 在 `inflight_cnt_ > 0` 且无近期已知事件/定时器时仍保守截断为 `min(step, 64u)`（`hsim_core.h:5566`） | 长等待通信核（如等待远端数千周期信号）在仍有零星本地访存时窗口切分过密 | 结合数据面后端暴露的 `min_pending_complete_t` 动态放宽截断上界，消除无效短窗口 |

---

## 第 8 章：L1 数据面（7-Stage 并行内存层次）、多卡 Fabric/NUNA 反馈与确定性证明

HeteroSim 的 L1 数据面采用“**时间窗口推进 + 7-Stage 分级线性桶排序 + 物理独立域无锁 OpenMP 并行 + 屏障后确定性转移归并**”架构，并在此之上通过 `FabricFeedbackBackend` 将多卡片外互联（xGMI3 / PCIe / RoCEv2 RDMA / SHARP）、片上跨 IOD NUNA 排队与原子 RMW 串行化闭环反馈至控制面 Wave 记分牌。本章严格以仓库 `HEAD 3d18e8e` 源码为准，逐级剖析其物理模型、并行算法、校准注入与确定性证明。

### 8.1 `CpuBackend::advance()` 7-Stage 逐级物理建模

- **输入（Input）**：本时间窗口新发射请求 `new_reqs: const std::vector<MemReq>&`（每条 48 B，含 `addr`/`gseq`/`t`/`cu`/`kind`/`flags`/`vc_class`/`domain`/`io_scale_x16`）、推进上界 `boundary`（`B`），以及上一窗口残留未完成请求池 `pool_`。
- **内部实现（Internal Implementation）**：`modules/microarch/src/hsim_backend.h` 中的 `CpuBackend::advance()` 以 `kNumStages = 7` 逐级处理 `Stage` 枚举 `ST_L2(0)` → `ST_NOC(1)` → `ST_XGMI_REQ(2)` → `ST_IC(3)` → `ST_HBM(4)` → `ST_NOC_RSP(5)` → `ST_LINK(6)`，并由 `ST_DONE(7)` 吐出完成事件、`ST_JOIN(8)` 处理 L2 MSHR 从属合并（见 `modules/microarch/src/hsim_model.h`）。所有延迟与带宽参数由 `Config` 与 `DevState` 驱动，CPU/CUDA 共用同一组 `HSIM_HD` 内联核心函数 `stage_segment()`。
- **输出（Output）**：完成事件列表 `done: std::vector<Done>&`（每条 24 B，含完成周期 `t`、命中层级 `level`、远端标记 `remote`、脏行写回标记 `wb`、跨 IOD 跳数 `iod_rem`、以及远端单向目的提交时间 `arrive_t`），未完成请求原地保留于 `pool_` 供下一窗口继续推进。

```mermaid
flowchart LR
  IN["new_reqs + pool_ (MemReq 48B)"] --> L2["ST_L2 (XCD L2 / MSHR / WB)"]
  L2 -->|"Hit / wb_alloc"| DONE["ST_DONE (Done 24B)"]
  L2 -->|"MSHR merge"| JOIN["ST_JOIN (依赖主请求填回)"]
  L2 -->|"Local cross-IOD (noc_flit_en)"| NOC["ST_NOC (2x2 IOD SDF Ring)"]
  L2 -->|"Remote (xgmi_en 或域覆盖)"| XREQ["ST_XGMI_REQ (VC0 请求 / 域覆盖)"]
  L2 -->|"Direct / Local same-IOD"| IC["ST_IC (MALL / Snoop Filter)"]
  L2 -.->|"Dirty evict (l2_wb_ic)"| WB["REQ_WB (gseq bit63=1)"]
  WB -.->|"cross-IOD"| NOC
  WB -.->|"same-IOD"| IC
  NOC --> IC
  XREQ --> IC
  IC -->|"MALL Hit (Local)"| DONE
  IC -->|"MALL Hit (Remote)"| LINK["ST_LINK (xGMI3 VC1 响应 / 域覆盖)"]
  IC -->|"Local cross-IOD Read"| NRSP["ST_NOC_RSP (回程 SDF Ring)"]
  IC -->|"MALL Miss"| HBM["ST_HBM (FR-FCFS / JEDEC FSM)"]
  HBM -->|"Remote (non-WB)"| LINK
  HBM -->|"Local cross-IOD Read"| NRSP
  HBM -->|"Local / WB"| DONE
  NRSP --> DONE
  LINK --> DONE
  JOIN --> DONE
  XREQ -.->|"combined_xgmi 合并至同一物理线"| LINK
```

#### 7-Stage 逐级物理参数与架构默认值表

下表列出 `modules/microarch/src/hsim_arch.h` 中 `mi300x-hf`/`mi300x-8g`（CDNA3, 2.1 GHz, 4 IOD）与 `mi355x-hf`/`mi355x-8g`（CDNA4, 2.4 GHz, 2 IOD）的精确架构默认值与物理行为（`ns_cyc(x)` 按 `freq_ghz / 2.1` 四舍五入缩放）：

| Stage | `stage_unit()` 物理归属 | 核心物理机制（`hsim_model.h`） | MI300X-hf / 8g 关键默认值 | MI355X-hf / 8g 关键默认值 | 出口转移条件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ST_L2 (0)` | `xcd * l2_channels + set % l2_channels`（若 `l2_channels=0` 则按 `set`） | `swizzle_set(line, l2_sets, 11)`；读/写/原子非对称通道占用（`l2_ch_cycles`/`l2_wr_cycles`/`l2_atomic_cycles`）；`MEM_NT` 流式立即驱逐；`MEM_SC1` 附加 `coh_probe_lat` 与 `sc1_atomic_mult`；`l2_wb_alloc=1` 对齐写不读分配 | `l2_sets=2048, ways=16` (4 MB/XCD), `l2_channels=16`, `l2_lat=65` (arch) / `45` (cal), `l2_wr_cycles=2`, `l2_wb_cycles=2`, `l2_atomic_cycles=4`, `l2_iod_cycles=2`, `l2_mshr=1` | 同几何（按 2.4 GHz 缩放延迟）, `xcd_per_iod=4`, `iod_hop_lat=48` | 命中或 `wb_alloc` → `ST_DONE`；MSHR 合并 → `ST_JOIN`；远端且 `xgmi_en` 或域覆盖 → `ST_XGMI_REQ`；本地跨 IOD 且 `noc_flit_en` → `ST_NOC`；其余 → `ST_IC` |
| `ST_NOC (1)` | `inst_of(src_gpu)` | `noc_route_ring()` XY 路由；请求/写 VC 独占 `noc_ring[0..63]`，按 `lane = ch % noc_sdf_lanes` 分散；仅写/原子/WB 占 1 flit，读请求仅计跳数传播延迟（避免虚高占用） | `n_iod=4` (2×2 环), `noc_sdf_lanes=4`, `iod_hop_lat=55` | `n_iod=2` (直连), `noc_sdf_lanes=8`, `iod_hop_lat=48` | 固定转入 `ST_IC` |
| `ST_XGMI_REQ (2)` | `src_gpu * num_gpu + home_gpu` | 若命中 `domain_link_override()`（`HOST`/`SHARP` 或无 `TopologyFabric` 的 `RDMA`）走简单串行链路；否则走双向 xGMI3 请求 VC：`xgmi_tx_packet()` 1/16 周期固定点串行化 + `kMaxXgmiCredits=512` 信用环 + RS-FEC 帧开销 + 反向 ACK 搭便车 `xgmi_ack_piggy_bytes` + 目的端入站 IOD 跳数 | `xgmi_raw_gbs=64.0`, `xgmi_prop_lat=945` (~450 ns), `xgmi_data_wire_bytes=170`, `xgmi_ctrl_wire_bytes=34`, `xgmi_credits=512` | `xgmi_raw_gbs=76.8`, `xgmi_prop_lat=1080`, `xgmi_data_wire_bytes=170`, `xgmi_ctrl_wire_bytes=34`, `xgmi_credits=512` | 固定转入 `ST_IC`（记录 `iod_rem` 为目的端入站跨 IOD 跳数） |
| `ST_IC (3)` | `inst_of(home)*hbm_channels + ch`（MALL Slice） | `ic_set_slot()` 按 `hbm_channel_req()`（256 B 交错 + 4 KB 页 XOR，NPS 模式分区）索引；`ic_xiod_cycles` 入站跨 IOD 争用；`ic_atomic_cycles` 系统原子串行化；`ic_sharers` 64 位 XCD 共享者位图支持 `MEM_SC1` 目录失效惩罚（`dir_inval_pen` / `dir_inval_base`） | `hbm_channels=128`, `ic_sets=1024, ways=16` (256 MB MALL), `ic_ch_cycles=2`, `ic_xiod_cycles=1`, `ic_atomic_cycles=4`, `dir_inval_base=80` | 同几何（按 2.4 GHz 缩放）, `dir_inval_base=68` | `REQ_WB` 命中 → `ST_DONE`；远端命中 → `ST_LINK`（写入 `arrive_t`）；本地跨 IOD 读命中 → `ST_NOC_RSP`；Miss → `ST_HBM` |
| `ST_HBM (4)` | `inst_of(home)*hbm_channels + ch` | 两种调度模式：`hbm_frfcfs_en=1` 时启用 **64-RDQ + 64-WRQ 乱序 FR-FCFS**（高低水位 `hi_wm=48`/`lo_wm=16`、`kFrWin=32`、同缓存行 RAW/WAR 冲突检查、`max_hits=16` 防饿死、返回 `REQ_ATOMIC` 走 RDQ 避让写排空）；`hbm_timing=1 && hbm_fsm=1` 时强制 JEDEC `tRCD`/`tRP`/`tRAS`/`tWR`/`tRRD_S`/`tRRD_L`/`tFAW`/`tCCD_S`/`tCCD_L`/`tRTW`/`tWTR`/`tREFI`/`tRFCpb` 全状态机；`hbm_burst_exact>0` 时启用 1/16 周期分数总线串行化 `hbm_bus_schedule()` | `hbm_banks=16, hbm_bg=4, row_lines=8, hbm_burst=7`, `tCL=32, tRCD=29, tRP=29, tCCD=4, tCCD_L=6, tRRD_S=5, tRRD_L=8, tFAW=24, tRTW=14, tWTR=16, tRAS=58, tWR=24, tREFI=8190, tRFCpb=200`, `hbm_ctrl=327` (arch) / `250` (cal) | `hbm_burst=5`, 其余 JEDEC 周期按 `2.4/2.1` 缩放 | 远端非 WB → `ST_LINK`（写入 `arrive_t`）；本地跨 IOD 读且 `noc_flit_en` → `ST_NOC_RSP`；其余 → `ST_DONE` |
| `ST_NOC_RSP (5)` | `inst_of(home_gpu)` | `noc_route_ring(..., is_rsp=true)`，独立响应环 `noc_ring[64..127]` 避免与请求环死锁或破坏阶段时序 | 同 `ST_NOC`（1 flit 128 B 读回包） | 同 `ST_NOC`（8 lanes/link） | 附加 `noc_lat` → `ST_DONE` |
| `ST_LINK (6)` | `xgmi_en` 时为 `home*num_gpu+src`（物理响应方向） | `domain_link_override()` 分支直接走域延迟；`xgmi_en` 分支与同方向请求共享 `d.xgmi_req[unit].next_subtick` 物理线串行器，仅读回（`REQ_LD`/`REQ_ASYNC`）携带 170 B 数据并消耗信用；`fabric_topo_en` 分支仅计本地回程 `fabric_lat + noc_lat`（杜绝与 `TopologyFabric` 双计费） | 同 `ST_XGMI_REQ` 链路参数 | 同 `ST_XGMI_REQ` 链路参数 | 附加 `src_hop + fabric_lat + noc_lat` → `ST_DONE` |

#### 关键机制：`combined_xgmi` 合并条件与脏行 `REQ_WB` 写回

1. **`combined_xgmi` 物理线合并条件**：在 `CpuBackend::advance()` 中定义：
   ```cpp
   const bool combined_xgmi = (c_.xgmi_en && c_.xgmi_prop_lat >= c_.eff_window());
   ```
   当单向 xGMI 传播延迟不小于有效时间窗口 `eff_window()` 时，单窗口内不可能同时发生同一条物理有向链路的请求与回包因果反转。此时跳过独立的 `ST_XGMI_REQ` 阶段循环，将其桶 `buckets_[ST_XGMI_REQ]` 并入 `ST_LINK` 一并按 `(unit, t, pool_idx)` 排序执行，并取 `stage_horizon(c_, ST_XGMI_REQ, B)` 作为统一视界，使双向流量在共享 `next_subtick` 物理线串行器上保持严格时间序。
2. **脏行 `REQ_WB` 写回派生**：在 `ST_L2` 未命中且驱逐带 `DIRTY_BIT` 的缓存行时，若 `c_.l2_wb_ic == 1`，暂不在并行 `stage_segment()` 内向 `pool_` 追加元素（避免向量扩容导致指针悬空），而是将受害者地址与到达时间写入按 `pool_` 索引对齐的侧缓冲 `wb_addr_[id]` / `wb_time_[id]`。待 `ST_L2` 屏障结束后串行扫描 `buckets_[ST_L2]`，调用 `make_wb_req()` 生成 `kind = REQ_WB`、`gseq = (1ull << 63) | src.gseq`、`ctx_id = NO_CTX` 的非阻塞写回请求压入 `pool_` 与目标桶（`ST_NOC` 或 `ST_IC`），并立即将 `d.wb_addr = nullptr; d.wb_time = nullptr;` 防止后续阶段误访已扩容缓冲。

---

### 8.2 两级线性时间桶排序、无锁 OpenMP 分域并行与 Bit-Exact 确定性证明

- **输入（Input）**：单阶段活跃请求索引桶 `buckets_[s]`（或 `combined_xgmi` 合并桶）及视界上界 `H = stage_horizon(c_, s, B)`。
- **内部实现（Internal Implementation）**：
  - **Level 1（单元分桶）**：提取 `(key = (unit << 32) | t, pool_idx)` 对。当请求数 `n_in >= 32` 且单元跨度 `u_span = max_unit - min_unit + 1 <= 65536` 时，执行 $O(N + U)$ 前缀和计数排序；稀疏大跨度退回 `std::sort`。
  - **Level 2（窄跨度时间戳排序）**：在每个 `unit` 连续区间 `[b, e)` 内先做一次单遍有序性检测。若无序且 `ulen >= 32 && t_span <= 8192`，执行 $O(M + T)$ 计数排序；对同时间戳平局 `t_cnt_[ti]..t_cnt_[ti+1]` 再校验并保证按 `pool_idx` 严格升序，随后截断所有 `t < H` 的条目形成 `UnitRange{unit, b, ke, first_t}`。
  - **物理独立域归组与无锁 OpenMP**：按 `owner_group(unit)` 将相邻 `UnitRange` 聚合成互不重叠的 `GroupRange`。仅当 `num_active_groups >= 2 && total_stage_reqs >= 64 && !c_.backend_serial` 时启用 `#pragma omp parallel for schedule(dynamic, 1)` 无锁并行调用 `stage_segment()`。
- **输出（Output）**：每个活跃单元的状态原地更新且互不干扰；屏障后按原始升序遍历 `unit_ranges_`，确定性归并转移桶并串行派生 `REQ_WB`。

#### 每阶段 `owner_group(unit)` 物理独立域归属表

| Stage | `owner_group(unit)` 定义 | 独占写入的 `DevState` 状态切片 | 无跨组数据竞争保证 |
| :--- | :--- | :--- | :--- |
| `ST_L2` | 若 `l2_channels > 0 && n_xcd() == 1` 取 `unit`（按通道）；否则取 `unit / l2_per_xcd`（按 XCD） | `l2[]`、`l2dep[]`、`l2ch[]`、`wb_addr[id]`、`wb_time[id]` | `l2_set_slot` 只由 `xcd` 与 `swizzle_set` 决定；单 XCD 下通道切片严格划分 set（`set % l2_channels`），多 XCD 下各 XCD 独立 |
| `ST_IC` | `unit / ic_per_slice`（按 `(home_gpu, hbm_ch)` MALL Slice） | `ic[]`、`ic_sharers[]`、`icch[]` | `ic_set_slot` 以 `(inst, ch)` 为前缀，同一 slice 内所有 sets 归属同一组 |
| `ST_HBM` | `unit`（`(home_gpu, hbm_ch)`） | `hbm_ch[unit]`、`banks[unit*hbm_banks .. +hbm_banks]` | 每个 HBM 通道独占自身命令/数据总线状态与全部 `hbm_banks` 个 Bank FSM |
| `ST_NOC` / `ST_NOC_RSP` | `unit`（`gpu_inst`） | `noc_ring[gpu_inst*128 .. +128]` | 单 GPU 的请求环 `[0..63]` 与响应环 `[64..127]` 按阶段完全分离 |
| `ST_XGMI_REQ` / `ST_LINK` | `unit`（有向物理链路） | `xgmi_req[unit]`、`xgmi_rsp[unit]`、`link[unit]` | 有向链路 `(src, dst)` 与物理线串行器按 `unit` 独占（`combined_xgmi` 亦仅在同一 `unit` 内合并） |

#### 伪码：`CpuBackend::advance()` 核心调度与屏障归并

```text
function CpuBackend.advance(new_reqs, B):
  pool.append(new_reqs)
  ensure capacity of wb_addr[], wb_time[] if l2_wb_ic
  clear buckets[0..kNumStages-1]
  for i in 0 .. pool.size()-1:
    buckets[pool[i].stage].push_back(i)

  combined_xgmi = (c.xgmi_en && c.xgmi_prop_lat >= c.eff_window())
  for s in 0 .. kNumStages-1:
    if combined_xgmi && s == ST_XGMI_REQ: continue
    H = stage_horizon(c, combined_xgmi && s==ST_LINK ? ST_XGMI_REQ : s, B)
    in_ids = (combined_xgmi && s==ST_LINK) ? concat(buckets[ST_XGMI_REQ], buckets[ST_LINK]) : buckets[s]
    if in_ids is non-empty:
      # Level 1: O(N+U) prefix-sum bucket by stage_unit() if N>=32 && u_span<=65536, else std::sort
      kv = build_and_sort_level1(in_ids)
      # Level 2: within each unit range [b, e), narrow counting sort (ulen>=32 && t_span<=8192)
      #          preserving ascending pool_idx on equal-t ties; truncate at t < H -> UnitRange[]
      unit_ranges, group_ranges = build_level2_and_groups(kv, H, owner_group)

      # Optional debug check: assert ur.first_t >= last_t_[s][ur.unit] (HSIM_CHECK_ORDER)
      if group_ranges.size() >= 2 && total_stage_reqs >= 64 && !c.backend_serial:
        #pragma omp parallel for schedule(dynamic, 1)
        for gr in group_ranges:
          for ur in unit_ranges[gr.u_beg .. gr.u_end):
            stage_segment(c, s, d, pool, idx, ur.b, ur.ke, H)
      else:
        for ur in unit_ranges:
          stage_segment(c, s, d, pool, idx, ur.b, ur.ke, H)

      # Barrier complete: deterministic transition merge in exact ascending bucket order
      for ur in unit_ranges:
        for k in ur.b .. ur.ke-1:
          id = idx[k]; ns = pool[id].stage
          if ns > s && ns < kNumStages: buckets[ns].push_back(id)

    if s == ST_L2 && c.l2_wb_ic:
      # Serial post-barrier REQ_WB spawn in ascending buckets[ST_L2] order
      for id in buckets[ST_L2]:
        if wb_addr[id] != NO_TAG:
          wb = make_wb_req(c, pool[id], wb_addr[id], wb_time[id])
          wb_addr[id] = NO_TAG; wb_time[id] = 0
          new_id = pool.size(); pool.push_back(wb)
          if wb.stage < kNumStages: buckets[wb.stage].push_back(new_id)
      d.wb_addr = nullptr; d.wb_time = nullptr

  if c.l2_mshr:
    collect primary fills (level in {3,4} && kind != REQ_WB), update l2_fill_update(),
    sort prim_ by (gseq, t), resolve ST_JOIN via lower_bound(dep)
  partition pool into done[] (stage == ST_DONE) and keep[] (swap back into pool)
```

#### Bit-Exact 确定性证明（4 条充分条件）

1. **输入全序不变性**：两级排序对任意 `(unit, t, pool_idx)` 生成唯一全序（平局强制按 `pool_idx` 升序）；由于 `pool_idx` 与 OpenMP 线程调度无关，输入给 `stage_segment()` 的序列在 `--threads 1`、`--threads 4`、`--backend-serial` 与不同 `window` 下恒同。
2. **状态划分严格正交**：如上表所示，同一阶段内任意两个不同 `GroupRange` 访问的 `DevState` 与 `pool_[id]` 索引集合两两不相交，且不写入任何共享容器（`buckets_`、`pool_` 扩容均在屏障外串行执行），因此多线程执行结果与按 `unit_ranges_` 串行执行在比特级完全等价。
3. **跨阶段归并与副作用串行化**：状态转移入桶、脏行 `REQ_WB` 派生（含 `gseq = (1ull<<63)|src.gseq` 分配）、以及 `ST_JOIN` 的 `prim_` 排序归并全部在 OpenMP 隐式屏障之后按固定升序执行，消除了任何线程抢占顺序噪声。
4. **窗口视界因果守卫**：`H = B + c.min_arrival(s)` 保证任何本窗口新产生的请求最早到达阶段 `s` 的时刻 $\ge H$，不可能插入已提交区间 $[0, H)$；`FR-FCFS` 额外以 `admit_limit() < H` 提前停顿并持久化 `frfcfs_state`（`wr_drain`）与 `BankState::hit_streak`。编译期宏 `-DHSIM_CHECK_ORDER`（二进制 `heterosim_cpu_chk`）在每次运行中实时断言 `ur.first_t >= last_t_[s][ur.unit]`，违例直接以退出码 `4` 终止。

---

### 8.3 `FabricFeedbackBackend`、`TopologyFabric` 与多卡 NUNA 双模型累加

- **输入（Input）**：控制面提交的远端 `MemReq`（`is_remote()==true`）、可选 `annotate_atomic()` 元数据、离线路由表 JSON（`--fabric-topology`），以及 SDMA 提交通道 `fabric_submit(now, src, dst, bytes, vc)`。
- **内部实现（Internal Implementation）**：`FabricFeedbackBackend`（`modules/microarch/src/hsim_backend.h`）以装饰器模式包裹 `CpuBackend` 并持有一把互斥锁 `mu_`，管理远端请求表 `req_info_`、`atomic_meta_`、全局 `TopologyFabric* topo_`（`modules/microarch/src/hsim_fabric.h`）或标量回退 `CycleFabric`，以及逐 `(GPU, IOD)` 的出/入站端口空闲时刻数组 `iod_egress_free_` / `iod_ingress_free_`。
- **输出（Output）**：修正后的 `Done::t` 与 `Done::arrive_t`（直接反压控制面 Wave 记分牌）、逐 GPU 计数 `GpuFabricCounters`、逐 XCD 计数 `XcdIoCounters`、时间桶 `FabricTimeBucket` 与远端延迟 P50/P99/Min/Max。

```mermaid
flowchart TD
  SIM["Sim 控制面 (Wave / SDMA)"] -->|"advance / fabric_submit / annotate_atomic"| FB["FabricFeedbackBackend (std::mutex mu_)"]
  FB -->|"1. 登记 req_info_ (io_scale_x16 -> payload bytes)"| CPU["CpuBackend::advance() (7-Stage)"]
  CPU -->|"2. 返回 Done[] (含 d.t, d.arrive_t)"| FB
  FB -->|"DOM_HOST / DOM_SHARP / src==dst"| SKIP["跳过 Fabric 提交 (防双计费)"]
  FB -->|"非 Host/Sharp 远端"| TOPO["TopologyFabric (hsim_fabric.h)"]
  TOPO -->|"IF 原子: submit_atomic()"| AT["对端 (dst, line) 串行 RMW + 回程"]
  TOPO -->|"普通数据: micro-burst <=8 切片"| HOP["多跳 FIFO + 信用窗口 + VC0/VC1 隔离 + ECN/DCQCN/PFC"]
  FB -->|"3. nuna_iods > 1"| NUNA["NUNA 计算: nuna_pen + iod_q (egress + ingress)"]
  HOP --> MERGE["4. 反馈合并 (topo 无 xGMI 累加 / 双模型取 max)"]
  AT --> MERGE
  NUNA --> MERGE
  MERGE -->|"更新 Done::t 与 Done::arrive_t"| SIM
```

#### MI300X 4-IOD `(2,2,2,1)` vs MI355X 2-IOD `(4,3)` 物理链路分布与 NUNA 排队

`hsim_model.h` 中 `xgmi_port_iod_n()` 与 `iod_physical_links_n()` 统一了 8 卡全互联 K8 拓扑下各 IOD 挂载的物理 xGMI 链路数（当 `nuna_port_hash == 2` 时启用精确亲和映射；`nuna_port_hash == 0` 按低地址位散列，`1` 为局部亲和）：

| 平台 | `nuna_iods` | IOD 间片上拓扑（`iod_hop_dist_n`） | 单跳延迟 `nuna_hop_cyc` / `iod_hop_lat` | 7 条 xGMI 物理链路在各 IOD 上的分布 | 对并发带宽与拥塞的影响 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **MI300X** (CDNA3) | `4` | 2×2 环曼哈顿距离：`0`（Local）/ `1`（邻接）/ `2`（对角） | `nuna_hop_cyc=60`（`iod_hop_lat=55`） | `(2, 2, 2, 1)`（IOD 3 仅 1 条物理链路） | IOD 3 在全互联突发下形成结构性热瓶颈，长距 2-hop 访问延迟离散度显著高于 2-IOD |
| **MI350X / MI355X** (CDNA4) | `2` | 2-IOD 直连：`0`（Local）/ `1`（跨 IOD） | `nuna_hop_cyc=60`（`iod_hop_lat=48`） | `(4, 3)`（每 IOD 带宽基数翻倍级集中） | 消除 2-hop 对角路径；相同并发下 `egress/ingress` 排队延迟与尾延迟离散度更低 |

**双向 IOD 端口排队建模**（`nuna_iod_queue_en == 1`）：
- **源端 Egress 排队**：按 `eg_links = iod_physical_links_n(nuna_iods, ng_u, src, egress_iod)` 计算 `eg_bw_bpc = (xgmi_raw_gbs * eg_links) / freq_ghz`，在 `iod_egress_free_[src * nuna_iods + egress_iod]` 上执行 FIFO 串行化，得到 `eg_end` 与出站排队延迟 `t_start - t_arr`。
- **目的端 Ingress 排队**：对端入站 IOD 为 `ingress_iod = xgmi_port_iod_n(nuna_iods, dst, src)`，到达时刻取 `t_in_arr = eg_end + xgmi_prop_lat`，在 `iod_ingress_free_[dst * nuna_iods + ingress_iod]` 上建模多卡 incast 汇入争用，累加至 `iod_q`。
- **跨 Kernel 持续性**：`reset_clocks_preserve_tags(prev_end_cycle)` 在 `prev_end_cycle > 0` 时将 `iod_egress_free_` 与 `iod_ingress_free_` 减去 `prev_end_cycle` 并截断于 `0`，使背靠背 Persistent Multi-Grid Kernel 保留真实的端口占用延续性。

#### Round 8 修复：`nuna_total_pen` 双模型累加传播（防漏算且无双计费）

在 Round 8 之前，双模型（`xgmi_en == 1` 与 `nuna_iods > 1` 同时开启）路径下，`fd += nuna_pen + iod_q` 仅作用于 `fd`，而在 `d.t > fd` 时 `max(fd, d.t)` 会**静默吞掉**片上 XCD→IOD 跳数与 IOD 端口排队开销（导致 `nuna_4iod_vs_2iod_dispersion` 回归断言 `188134 not less than 188134` 失败）。Round 8 在 `FabricFeedbackBackend::advance()` 中引入 `nuna_total_pen = nuna_pen + iod_q`，严格区分两种模式：

```text
nuna_total_pen = nuna_pen + iod_q
fd += nuna_total_pen

if (topo_ && c_.fabric_topo_en && !c_.xgmi_en):
  # 模式 A：TopologyFabric 权威接管链路延迟，CpuBackend 已跳过旧 ST_LINK/xGMI 延迟
  mem_ovh = (d.t > submit_t) ? (d.t - submit_t) : 0
  arr_ovh = (d.arrive_t > submit_t) ? (d.arrive_t - submit_t) : 0
  target_arr = fd + arr_ovh          # 零双计费：纯互联耗时 + 远端内存层次耗时
  target_t   = fd + mem_ovh
  d.arrive_t = min(target_arr, INF32 - 1) if target_arr > 0
  if target_t > d.t:
    fabric_extra_lat_cycles_ += target_t - d.t
    d.t = min(target_t, INF32 - 1)
else:
  # 模式 B：Legacy / 双模型（CpuBackend 含 xGMI+远端 HBM，但不含片上 XCD->IOD NUNA 跳/排队）
  target_arr = max(fd, d.arrive_t + nuna_total_pen)   # 累加保留 NUNA，不丢不重
  target_t   = max(fd, d.t + nuna_total_pen)
  if target_arr > 0 && (d.arrive_t == 0 || target_arr > d.arrive_t):
    d.arrive_t = min(target_arr, INF32 - 1)
  if target_t > d.t:
    fabric_extra_lat_cycles_ += target_t - d.t
    d.t = min(target_t, INF32 - 1)
```

此外，当代表性 CTA 启用 `io_scale_x16 > 16` 时，非原子远端传输会被拆分为 `n_bursts = clamp((io_scale_x16 + 8) >> 4, 1, 8)` 个错开 `kCuBurstStride = 2` 周期的微突发提交给 `TopologyFabric`，防止单个超大虚拟包人为制造 `vc=lat` 队头阻塞（HOL blocking）。

---

### 8.4 SDMA 4 阶段引擎、QoS 虚拟通道隔离、五传输域与校准注入

为避免混淆模块职责，下表与说明严格按仓库真实边界划分四大子组件：

1. **SDMA 4 阶段引擎池（`modules/microarch/src/hsim_core.h::sdma_submit_staged()`）**：每张 GPU 维护 `sdma_engines`（默认 `16` 个）独立引擎并选取最早空闲引擎 `E`；在 Round 7 之后，多 XCD 同 GPU 的 `OP_SDMA`/`BCST`/`ATOMIC`/`QUIET` 全部先写入 `XCtx::sdma_evs`，于 OpenMP 屏障后由 `drain_sdma_evs()` 按 `(t, xcd, cu, wave, seq)` 升序提交，确保跨线程 bit-exact。4 阶段记账如下：
   - **Stage 1（`ctrl`）**：命令环写入开销 `sdma_ctrl_cyc`（`--sdma-ctrl-cyc`）。
   - **Stage 2（`sched`）**：门铃延迟与引擎排队等待 `db + q_wait`，其中 `ready = t + ctrl + sdma_doorbell_cyc`，`q_wait = max(0, E.free_at - ready)`。
   - **Stage 3（`copy`）**：源/目的地址翻译 `sdma_tlb_cyc`（`--sdma-tlb-cyc`）+ 带宽服务时间 `svc = ceil(nbytes / (sdma_bw_gbs / freq_ghz))`（`sdma_bw_gbs==0` 时由本地 HBM 带宽的 25% 派生）；远端拷贝同步经 `mem_->fabric_submit(start + tlb, gpu, dst_gpu, nbytes, vc_class)` 折算互联完成时刻并取 `max`。
   - **Stage 4（`sync`）**：仅当 `has_signal == true` 时附加完成信号/原子递送开销 `sdma_signal_cyc`（`--sdma-signal-cyc`）。
2. **`vc0`（`lat`）/ `vc1`（`bulk`）QoS 虚拟通道隔离（`modules/microarch/src/hsim_fabric.h::TopologyFabric`）**：`Inst::exec_flags` 的 `EXEC_VC_BULK` 位决定 `vc_class`（`0` 为低延迟控制/同步/原子 `VC_LATENCY`，`1` 为批量 SDMA/KV 搬运 `VC_BULK`）。当 `qos_vc_isolation == true`（默认开启）时，每条 `Link` 维护独立空闲游标 `free_at_vc[2]` 与队列统计 `vc_queue_cycles[2]`，防止大包 `vc1` 队列拖垮 `vc0` 同步信号尾延迟；同时 `FabricFeedbackBackend::build_time_buckets()` 按 24 个时间桶分开汇报 `vc0_queue_cycles` 与 `vc1_queue_cycles`。
3. **离线流/包级 IO 引擎（`modules/microarch/src/hsim_io_engine.h`）**：独立于 `CpuBackend`，通过 `heterosim_cpu --io-stream trace.json --io-out out.json` 执行 `SystemTopology` 物化后的流/包级轨迹。支持 **FIFO 流模式**（`run_flow_mode`）与**离散事件包模式**（`run_packet_mode`，超 `max_packets=200000` 时报告 `packet_mode_fallback=true` 并回退），内置：
   - 完整 **DCQCN + 3 状态 QCN 状态机**（`Active(0)` / `Fast Recovery(1)` / `Hyper Increase(2)`、`alpha` 指数衰减、CNP 抑制窗口 `cnp_suppress_us`）；
   - **优先级感知 PFC、共享交换机缓存与死锁检测**（`pfc_headroom_bytes`、`shared_buffer_pool_bytes=64 MiB`、XOFF/XON 滞回 0.8 阈值、DFS 环路死锁检测与 `pfc_watchdog_us` 破除）。
4. **五种显式传输域（`MemDomain`，`modules/microarch/src/hsim_model.h`）**：由 HTR `REGION ... domain=...` 与 `Inst::exec_flags` bits `3..5` 编码，在 `is_remote()` 与 `domain_link_override()` 中分流：

| 传输域 (`MemDomain`) | 枚举值 | 路由归属 | 默认单向传播延迟（@ 2.1 GHz） | 默认每 128 B 行串行占用 | `FabricFeedbackBackend` 处理 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `local` (`DOM_LOCAL`) | `1` | 强制本地 GPU（`is_remote()=false`） | `l2_lat` / `ic_lat` / `hbm_*` | `l2_ch_cycles` / `hbm_burst` | 跳过远端提交 |
| `xgmi` (`DOM_XGMI`) | `2` | 片内/节点内 K8 xGMI3 | `xgmi_prop_lat=945`（MI300X） / `1080`（MI355X） | 170 B wire @ 64/76.8 GB/s | 进入 `TopologyFabric` 或 `CpuBackend` xGMI |
| `rdma` (`DOM_RDMA`) | `3` | 跨机 NIC-Leaf-Spine（`is_remote()=true`） | `rdma_lat=4200`（~2.0 us；有 `--fabric-topology` 时由路由表接管） | `rdma_line_cyc=6` | 经 `TopologyFabric` 计费（避免重复） |
| `host` (`DOM_HOST`) | `4` | PCIe Gen5 Host Pinned（`is_remote()=true`） | `host_pcie_lat=1800`（~860 ns） | `host_pcie_line_cyc=5` | 直接在 `CpuBackend` 计价，跳过 `TopologyFabric` |
| `sharp` (`DOM_SHARP`) | `5` | 交换机网内归约（`is_remote()=true`） | `sharp_lat=1400`（~670 ns） | `sharp_line_cyc=3` | 直接在 `CpuBackend` 计价，跳过 `TopologyFabric` |

5. **校准参数与架构常量分离注入（`hsim_calibration.h` + `hsim_arch.h`）**：
   - `hsim_arch.h` 在 `apply_arch()` 末尾调用 `snapshot_arch_latencies()` 备份纯硬件架构值（`arch_noc_lat`, `arch_l2_lat`, `arch_fabric_lat`, `arch_hbm_ctrl`, `arch_coh_probe_lat`, `arch_launch_cyc`, `arch_xgmi_ack_piggy_bytes`）。
   - `CalibrationConfig`（`modules/microarch/src/hsim_calibration.h`）隔离全部经验拟合项（子路径拆分延迟、`dir_inval_pen=35`、`sc1_atomic_mult=4`、`launch_cyc_cal=5250`、xGMI 反向 ACK 搭便车 `6 B`、FR-FCFS 水位 `48/16`、MFMA 额外停顿及 `PowerCal` CMOS TDP DVFS 权重）。
   - `--cal-file <json>` 经分区严格解析函数 `load_calibration_json()` 仅消费 `microarch` / `power_dvfs` 段（忽略 Python 专用段并告警未知键，防止误传空文件或指针文本静默回退）；`--no-cal` 调用 `disable_calibration()` 并恢复 `snapshot_arch_latencies()` 备份值以实现纯粹架构对比。IO 链路层标定流程（`calibration_io.json`、B1–B7 微基准套件、S4 VA 拟合、`rocprofv3 --att` 解析及 `uncalibrated_estimate` → `microbenchmark` 溯源规范）详见 [IO_CALIBRATION_RUNBOOK.md](./IO_CALIBRATION_RUNBOOK.md)。

---

### 8.5 本层当前不足与下一步改进

1. **`FabricFeedbackBackend` 粗粒度锁与动态哈希表开销**：`mu_` 互斥锁包裹了 `req_info_`（`std::unordered_map`）、`atomic_meta_` 与 `TopologyFabric` 全流程；在多 GPU 大规模并发突发（`req_info_.size() > 8192` 触发遍历清理）时易出现锁争用与缓存局部性抖动。下一步应改为按 `(src_gpu, dst_gpu)` 或 `(src_gpu, egress_iod)` 分片容器，或采用屏障后批提交无锁队列。
2. **`TopologyFabric` 与 `hsim_io_engine.h` 拥塞模型尚未完全同源**：离线 `hsim_io_engine.h` 已实现 3 状态 QCN 状态机、优先级感知 PFC 死锁环路检测与交换机共享缓存池，但在线 `TopologyFabric` 仍采用单阈值概率 ECN、简化 `alpha/2` 降速与上游单跳 `paused_until`；两者在强 incast 尾延迟下可能产生行为漂移，亟需抽离共享的 C++ 拥塞控制内核。
3. **xGMI3 物理线共享与采样上限妥协**：`ST_LINK` 分支当前让 `xgmi_rsp` 直接共享 `d.xgmi_req[unit].next_subtick`，虽近似捕获双向线争用，但未能精细建模仲裁公平性与突发反压；同时 `remote_lats_` 与 `fab_samples_` 均设置了 `65536` 硬上限（超出后按比例缩放时间桶），长窗口超大规模仿真中尾分位 P99 会产生采样截断误差。
4. **固件级黑盒与背景流量缺失**：当前均未建模 PCIe Root Complex / RoCEv2 NIC 固件级的自适应路由、ACK 聚合阈值与硬件重传定时器，也缺少多租户共享集群下的背景拥塞与 ECMP 哈希碰撞流量注入。

---

## 第 9 章：8 卡高精度仿真的逐层核查方法与诚实披露体系

### 9.1 面向人工与 AI 代码走查的 L4→L3→L2→L1 逐层核查清单

| 层级 | 核查项 | 对应仓库文件 | 期望不变量 | 失败排查入口 |
| :--- | :--- | :--- | :--- | :--- |
| **L4 服务层** | 图捕获分桶与启动开销注入 | `modules/serving/src/step_oracle.py`, `orchestrator/pipeline.py` | 存在 `graph_capture_and_jit` 时 `batch <= max(capture_buckets)` 走 replay 开销，超界（如 `512→513`）走 eager 回退并计数 `eager_fallback_steps` | 检查 `l4.graph_capture_default_fallback` 披露及 `test_multigpu_high_conc_accuracy.py` |
| **L4 服务层** | Persistent MoE 尾延迟折减边界 | `modules/serving/src/step_oracle.py` | `wave_quantized=1.0`, `persistent_tile=0.65`, `persistent_ticket=0.55` 仅缩减超额尾偏斜，不得压低均值至理论下界以下 | 检查 `l4.moe_persistent_straggler_mitigation` 与 `moe_straggler_skew` 字段 |
| **L4 服务层** | M3 分段代理误差门控与熔断 | `modules/serving/src/step_surrogate.py`, `modules/serving/src/des_engine.py` | 4 项核心指标误差 $\le 1.0\%$；严禁区间外外推；5% 在线审计触发超阈值时自动回退至 `exact_fn` | 运行 `modules/serving/tests/test_l4_piecewise_surrogate.py` 检查 `audits`/`fallbacks` |
| **L4 对齐层** | 8 轴端到端对齐门控诚实性 | `modules/serving/src/alignment_suite.py`, `tools/alignment_out/alignment_report.md` | 未选中轴标记 `SKIPPED`；`--fast-axis2` 仅标 `SMOKE` 不得判 PASS；仅 8 轴全选全过才输出 `ALL PASS` | 查看 `alignment_report.json` 中 `worst_point_err_pct` 与 `point_errors_ok` |
| **L3 图与镜像** | `image_catalog v2` 6 域完整性与安全解析 | `tools/hsim_image_ingest.py`, `tools/safe_catalog_unpack.py`, `modules/kernel_isa/src/kernel_store.py` | 6 域（`memory_topology`/`comm_micro_mechanisms`/`stream_event_graph`/`kernel_geometry_v2`/`memory_patterns`/`graph_capture_and_jit`）非空且零 `eval()`/`exec()`、零宿主绝对路径 | 运行 `test_real_catalog_v2_upgrade.py` 检查 5,285 核升级与 `dag_acyclic=True` |
| **L3 图与镜像** | 多流事件 DAG 替代硬编码 `0.65` | `modules/framework_graph/src/symbolic_tracer.py`, `modules/framework_graph/src/image_graph.py` | 存在真实 `alt_stream` / `TBO` / `SBO` / `kv_xfer` 事件流时 `_used_tbo_065_fallback == False`，DAG 经 Kahn 拓扑排序确认无环 | 检查 `l4.tbo_heuristic_overlap_065` 是否误触发及 `test_symbolic_stream_event_graph.py` |
| **L3 图与镜像** | 启动命令 ↔ Profile 往返一致性 | `modules/framework_graph/src/pipeline.py`, `modules/serving/src/alignment_suite.py` | Axis 0 全部 7 份实测 Profile 解析字段零失配（`mismatches == []`） | 运行 `alignment_suite.py --axes 0` |
| **L2 核函数与绑定** | `.htr` ↔ `.htrb` v2 无损往返与 mmap | `modules/microarch/src/hsim_trace.h`, `modules/microarch/python/htrb_codec.py` | `HtrbV2Header` 64 B、池段 64 B 对齐；`.htr == v1 == v2_mmap == v2_read` 在 `cycles`/`insts`/L1/L2/IC/HBM 上 0 差异 | 运行 `modules/microarch/tests/test_htrb_v2_and_sdma_det.py` |
| **L2 核函数与绑定** | 访存模式、`ADDRTABLE` 与多流锁步 | `modules/kernel_isa/src/isa_extractor.py`, `modules/kernel_isa/src/lockstep_layer.py`, `modules/kernel_isa/src/io_oracle_mixin.py` | `pattern=coalesced/strided/gather(K)/broadcast` 呈现单调时延差异；8 卡多流锁步 `ev_timeouts == 0` 且 5 域 `REGION` 完整 | 运行 `test_mem_pattern_and_addrtable.py` 与 `test_lockstep_layer.py` |
| **L2 核函数与绑定** | Batch RPC 状态隔离与持久缓存 | `modules/microarch/src/main.cpp`, `modules/microarch/python/runner.py`, `modules/kernel_isa/src/persistent_cache.py` | Batch 内非法子任务仅该槽位 `rc=2` 不污染其余任务；SQLite WAL 命中与冷跑逐指标 0 差异（仅剥离 `host <T> ms`） | 运行 `test_server_and_htrb_accel.py` 及 `benchmark_e2e_accuracy_speed.py` B2/B5 |
| **L1 数据面** | 窗口不变性与多线程 Bit-Exact | `modules/microarch/src/hsim_backend.h`, `modules/microarch/src/hsim_model.h`, `modules/microarch/src/main.cpp` | 跨窗口（`1/37/265`）、跨线程（`1/4`/auto）、`--backend-serial` 与 `--sym 0/1` 输出逐字符恒等 | 运行 `make check-invariance`、`make check-golden`、`test_z2_z3_bit_exact.py` |
| **L1 数据面** | 阶段时序单调性与反双计费 | `modules/microarch/src/hsim_backend.h`, `modules/microarch/src/hsim_fabric.h`, `modules/microarch/src/hsim_core.h` | `heterosim_cpu_chk` 零 `ORDER VIOLATION`（退出码 `4`）；`DOM_HOST`/`DOM_SHARP` 不重复提交 Fabric；双模型保留 `nuna_total_pen` | 运行 `make check-order`、`test_io_enhancements.py`、`test_io_modeling_studio.py` |
| **L1 数据面** | 物理消融单调性与校准隔离 | `modules/microarch/src/hsim_calibration.h`, `modules/microarch/src/hsim_arch.h` | `--zero-io-limit 1` 周期严格低于基线；`--force-peer-local 1` 消除 `remote` 计数；`--no-cal` 恢复架构快照且 `cal.enabled==0` | 使用 9.2 节消融命令逐项对照 |

---

### 9.2 关键消融、不变性与回归命令速查与实测基线

#### 常用验证与消融命令速查

```bash
# 1) 构建主程序与阶段时序检查二进制（须 0 warning）
make heterosim_cpu heterosim_cpu_chk

# 2) 全量回归门控（R13 起内置 auto-OMP 线程帽，无需手动设 OMP_NUM_THREADS=2）
make check-golden           # 7 组黄金基线逐指标精确比对
make check-invariance       # 8 组窗口/对称/多线程不变性检查（tests/regress.sh）
make check-order            # 8 组 HSIM_CHECK_ORDER 阶段时间戳单调性断言
make test-all               # 全栈回归（invariance + golden + microarch + kernel + framework + serving + orchestrator + layers）

# 3) L1 关键物理消融与确定性 A/B 对照
./heterosim_cpu --backend cpu --arch mi300x-8g --zero-io-limit 1 --trace <f.htr>      # 极值消融：零 HBM/IC/Fabric 延迟
./heterosim_cpu --backend cpu --arch mi300x-8g --force-peer-local 1 --trace <f.htr>   # 消融：远端访问重写为本地（检验远程敏感性）
./heterosim_cpu --backend cpu --arch mi300x-hf --backend-serial --trace <f.htr>       # 串行参考：关闭 OpenMP 域并行，做 Bit-Exact A/B
./heterosim_cpu --backend cpu --arch mi300x-hf --no-cal --trace <f.htr>               # 纯架构模式：剥离经验校准参数

# 4) 端到端精度与速度基准（B1–B5）与 IO 回归代理
PYTHONPATH=. python3 tools/benchmark_e2e_accuracy_speed.py                              # 完整 B1–B5（含 C=4096）
PYTHONPATH=. python3 tools/benchmark_e2e_accuracy_speed.py --quick --json             # 快速 JSON 模式
python3 tools/calibrate_io.py --regress-axis2-axis7 --io-cal-file modules/microarch/config/calibration_io.json
```

#### Rounds 0–13 实测性能与回归基线表（`HEAD 3d18e8e`）

以下数据均摘自仓库实际运行的 Round 12/13 验证记录与 `tools/benchmark_e2e_accuracy_speed.py` 输出（未限流 `unset OMP_NUM_THREADS`）：

| 基准项 | 关键指标与实测结果 | 对比/备注 |
| :--- | :--- | :--- |
| **Auto-OMP 默认线程帽**（R13） | `check-golden`: `4.24s` → **`0.19s`**（**22.3x**）；`check-invariance`: `>174s (超时)` → **`2.92s`**（**>60x**）；`check-order`: **`2.91s`** | `compute_auto_omp_threads` 上限 `min(8, sim_gpus()*xcd_per_gpu)`，1-XCD 下避免 14 线程屏障空转；4 组位精确检查全过 |
| **全量回归**（R13） | `make test-all && make check-order`: **`96.35s` ALL PASS** | 含 Golden 7/7、Invariance 8/8、Order 8/8、`io_enhancements` 15/15、`test_io_modeling_studio` 23/23、`test_multigpu_high_conc_accuracy` 7/7 |
| **B1 真实目录升级** | `hsim.image_catalog.v2` (`5.23 MB`), `upgrade_s=2.450s`, `load_s=0.316s`, `store_entries=5285`, `regions=7`, `capture_buckets=67`, `jit_inventory=160`, `stream_event_graph=(4 streams, 11 nodes, dag_acyclic=True)`, `kernel_geometry_v2=5408 (waves>0: 4718, agpr>0: 261, priv>0: 197)`, `memory_patterns=2472 (preshuffle=801, gather/moe=1633, kv/mla=119)` | R9–R13 稳定通过，零路径泄漏 |
| **B2 L2 10-Job Batch RPC** | `bit_exact=True`; `cold=318.2ms`, `single_warm=268.3ms (1.19x)`, `batch_warm=270.6ms (1.18x vs cold)` | `--server` NDJSON 批量协议隔离状态且与冷 CLI 逐字符一致 |
| **B3 多卡 L1 扩展与锁步** | 2GPU×4XCD (`cycles=46606`): `serial_t1=268.00ms`, `par_t2=157.00ms (1.71x, exact=True)`, `par_t4=109.90ms (2.44x, exact=True)`；8-GPU MoE 锁步: `rc=0, total_cycles=6817, overlap=1781, ev_timeouts=0` | R12 记录 `par_t4=2.69x–2.70x`；R13 复测 `2.44x`（受机器瞬态调度波动影响） |
| **B4 8-GPU EP8 DES (M3 代理)** | `C=1024`: 误差 `0.0000%/0.0090%/0%/0%`, `hit=81.00%`, `base=0.1011s → sur=0.0600s` (**`1.69x`**), `peak_rss=72.4MB`；`C=4096`: 误差 `0.0000%/0.0000%/0%/0%`, `hit=85.20%`, `base=0.0964s → sur=0.1018s` (**`0.95x`**), `peak_rss=72.4MB` | R13 将 `PiecewiseStepSurrogate` 自身开销从 `~50 us/q` 降至 `12–14 us/q`（独立 2D `5.2–5.8 us/q`）；热态 `C=4096` 未达 `<1x` 系因 `step_oracle.py` 预查询字典/闭包分配占 `~9.3 us/call` |
| **B5 SQLite WAL 持久缓存** | `bit_exact=True, jobs=5`: `miss=287.80ms → hit=0.364ms` (**`790.5x`**) | R12 区间 `750.1x–808.4x` |
| **R7 `.htrb` v2 校验** | `size_htr=18762B`, `v1=30996B`, `v2=31344B`; `.htr == v1 == v2_mmap == v2_read` | 64 B 对齐 `mmap` 零拷贝，单测 3/3 全过 |
| **R8 `nuna_total_pen` 修复** | `test_io_modeling_studio.py` 由 `20/23`（3 个 `nuna_4iod_vs_2iod_dispersion` 失败）恢复至 **`23/23` 全过** | 消除双模型吞掉 NUNA 跳/排队延迟的漏算 Bug |
| **R10 高并发占用与倾斜** | 160 WG 占用敏感性: `hi_occ=2646` vs `lo_occ=3184`；Persistent MoE 倾斜: `1.45 → 1.2925 (tile) / 1.2475 (ticket)` | `C=4096` EP8 单次 DES 实测 `peak_rss=36.5 MB` |

#### 当前诚实披露的 8 轴对齐现状（`tools/alignment_out/alignment_report.md`, `analytic` 模式）

为避免“只报绿灯不报红灯”，下表忠实记录仓库现存 `alignment_report.md`（总耗时 `19.28s`，29,151 次 Oracle 调用，**总体结论 `FAIL`**）的关键结果：

| 轴 | 维度 | 趋势/烟雾 | 精度门控 | 实测核心偏差（诚实披露） |
| :--- | :--- | :---: | :---: | :--- |
| Axis 0 | 启动命令解析审计（7 Profiles） | PASS | PASS | 字段往返一致，零失配 |
| Axis 1 | InferenceX DeepSeek-R1 (MI300X/MI355X) | PASS | **FAIL** | `Inter MAPE=20.12%`, `Tot MAPE=24.49%`；**MI355X C=44 单点 `Tot/Chip` 误差 `-33.5%`（超 ±25% 上限）** |
| Axis 2 | GLM-5.3-FP8 DP8+EP8 vs TP=8 (8x MI300X) | PASS | **FAIL** | 96K/32K 实测 `+147.0%` vs 仿真 `+28.6%`（差 **`118.4 pp`**）；**8K/1K 实测 `-26.0%` vs 仿真 `+22.9%`（符号相反）** |
| Axis 3 | QuickReduce INT4/INT3 (2x MI355X) | PASS | PASS | `INT4 MAPE=13.25%`, `INT3 MAPE=13.51%`；仅覆盖 3/5 模型（缺 `deepseek-v4-flash`/`minimax-m2.5`） |
| Axis 4 | NEXTN MTP 投机解码 (8x MI300X) | PASS | PASS | 加速比 `1.31x–2.09x` 落入 `1.2x–2.1x` 区间（运行口径 `3200/256` vs 实测 `3200/800`） |
| Axis 5 | Kimi-K2.5 TP=4 (4x MI350X) | PASS | PASS | `C=1` 误差 `+25.6%`，`C=1→16` 扩展倍率误差 `-14.3%`；关闭融合 MLA 损失 `3.6%` |
| Axis 6 | 盲测 Llama-3.3-70B (InferenceX) | PASS | PASS | `MAPE=10.62%`（MI300X FP8 `-2.7%`，MI355X FP4 `+15.1%/-11.8%`） |
| Axis 7 | 盲测 MI355X FP4 / 72 卡 PD 分离 / FlyDSL | PASS | PASS | R1 FP8 `+1.3%` / FP4 `-7.1%`；72 卡 PD 分离 `+29.4%`；FlyDSL TPOT 降 `48.6%`（实测 `69.0%`） |

---

### 9.3 执行披露体系（`hsim.execution_disclosure.v1`）核心代码速查

`contracts/execution_disclosure.py` 定义了零依赖的统一披露契约 `hsim.execution_disclosure.v1`，强制任何启发式、回退、采样与物理边界偏差以 `(stage, code, kind, severity, direction, detail, affects, quantification, source)` 结构化透出。`merge_disclosures()` 按 `(stage, code)` 去重；未显式传入时，`infer_severity()` 将 `bias` 或命中 `_CRITICAL_CODE_TOKENS` 的代码判为 `critical`，`fallback`/`heuristic`/`gap_compensation` 或命中 `_MAJOR_CODE_TOKENS` 判为 `major`，其余为 `info`；`infer_direction()` 据令牌自动标注 `optimistic` / `pessimistic` / `uncertain`。

| `code` | `stage` | `kind` | `severity` | `direction` | 触发条件与消解方式 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `l4.static_routing_distribution` | L4 | `approximation` | `major` | `uncertain` | 静态镜像无法获取动态 MoE 路由倾斜与 EPLB 重平衡；消解：导入线上/Trace token 分布 |
| `l4.kv_block_fragmentation_sampled` | L4 | `sampling` | `major` | `uncertain` | 动态 KV 块碎片与 Prefix-Cache 命中率依赖请求生命周期；消解：接入真实请求流回放 |
| `l4.tbo_heuristic_overlap_065` | L4 | `heuristic` | `major` | `uncertain` | 缺失 `stream_event_graph` 时退回 `0.65` 重叠系数；消解：启用 `--sglang-src` / 符号追踪生成 DAG |
| `l4.graph_capture_default_fallback` | L4 | `fallback` | `major` | `uncertain` | `graph_capture_and_jit` 缺失时采用默认桶/开销；消解：补齐 `image_catalog v2` 水合 |
| `l4.moe_persistent_straggler_mitigation` | L4 | `approximation` | `info` | `uncertain` | `persistent_tile`/`persistent_ticket` 启用固定系数 Tail 折减；消解：真机采集波尾直方图 |
| `l4.accel.m3_piecewise_surrogate` | L4 | `approximation` | `info` | `uncertain` | 启用 Layer 2 M3 分段代理加速；随记录附带 `hit_rate`/`audits`/`p95_err`/`fallbacks` |
| `l4.requested_vs_activated_co_gap` | L4 | `bias` | `critical` | `uncertain` | 配置请求的 `.co` 算子与实际激活数不一致；消解：检查镜像提取与内核绑定 |
| `l4.workload_distribution_synthesis` | L4 | `heuristic` | `major` | `uncertain` | 缺乏实测请求到达轨迹而合成到达分布；消解：输入真实 workload trace |
| `l3.rule_spec_dag_fallback` | L3 | `fallback` | `critical` | `uncertain` | 缺少符号执行图时退回规则化算子 DAG；消解：提供镜像源码或完整 catalog |
| `l3.parallel_topology_coercion` | L3 | `bias` | `critical` | `uncertain` | 传入并行拓扑与模型/卡数约束冲突被强制修正；消解：校正 `--tp`/`--dp`/`--ep` |
| `l3.static_profile_substitution` | L3 | `fallback` | `major` | `uncertain` | 目标版本 Profile 缺失而借用邻近版本静态配置；消解：补充对应 Profile JSON |
| `l3.rocprofv3_empirical_host_glue_calibration` | L3 | `approximation` | `info` | `uncertain` | host 胶水开销采用 `rocprofv3` 经验值；消解：在目标平台重新采集 |
| `l2.jit_specialization_runtime_determined` | L2 | `fallback` | `critical` | `uncertain` | 运行时 JIT 特化核函数静态未触发；消解：接入 Tier-2 回填或动态抓包 |
| `l2.catalog_v1_compat_upgrade` | L2 | `approximation` | `info` | `uncertain` | 读取旧版 v1 catalog 触发兼容升级；消解：运行 `hsim_image_ingest.py --upgrade-catalog` |
| `l2.comm_backend_runtime_determined_placeholder` | L2 | `heuristic` | `major` | `uncertain` | 通信后端选择依赖运行时环境未确定；消解：显式指定通信模式或提取阈值 |
| `l2.triton_aot_proxy_kernels` | L2 | `fallback` | `major` | `uncertain` | 缺失真实 Triton AOT `.co` 时使用代理核函数；消解：补提镜像产物 |
| `l2.region_headers_canonical_default` | L2 | `fallback` | `major` | `uncertain` | 未提供显式 `REGION` 头时回退规范默认域映射；消解：传入 v2 `memory_topology.regions` |
| `l2.lockstep_cta_loop_and_skew_model` | L2 | `heuristic` | `major` | `uncertain` | 锁步层对代表性 CTA 做循环展开与偏斜建模；消解：使用全量实测 `.htr` 回放 |
| `l1.steady_clock_no_thermal_throttle` | L1 | `scope_limit` | `info` | `optimistic` | 默认稳态标称时钟，不含瞬态 SMU 热降频与功耗抖动；消解：启用并校准 `PowerCal` DVFS |
| `l1.isolated_fabric_no_bg_traffic` | L1 | `scope_limit` | `info` | `optimistic` | 孤立网络无多租户背景拥塞与 ECMP 碰撞；消解：注入背景流轨迹 |
| `l1.nic_switch_firmware_opaque` | L1 | `approximation` | `major` | `uncertain` | NIC/交换机固件私有逻辑（ACK 聚合/自适应路由）不可从镜像获知；消解：真机微基准黑盒标定 |
| `l1.calibration_estimated_parameters` | L1 | `heuristic` | `major` | `uncertain` | 使用 `uncalibrated_estimate` 默认标定参数；消解：按 Runbook 替换为 `microbenchmark` |
| `l1.signal_not_deduped` | L1 | `bias` | `critical` | `pessimistic` | 多 CTA 信号写入未做去重导致放大通信计数；消解：修正 `HTR` 信号归属逻辑 |
| `l1.canonical_flat_va_layout` | L1 | `approximation` | `major` | `optimistic` | 采用平坦规范虚拟地址而无真实页表碎片/TLB 冲突；消解：接入 `--fit-va` 或回放 CSV |
| `l1.compute_srd_va_anchor_heuristic` | L1 | `heuristic` | `major` | `optimistic` | 缺少运行时指针值时以启发式锚点替代 SRD 基址；消解：挂载动态地址采样 |
| `l1.flydsl_persistent_split_granularity` | L1 | `approximation` | `major` | `pessimistic` | FlyDSL Persistent 核函数按静态切分粒度展开；消解：采集真实 tile claim 轨迹 |
| `l1.no_dynamic_va_trace_overlay` | L1 | `approximation` | `major` | `optimistic` | 未叠加 `omniprobe`/`rocprofv3` 动态地址回放；消解：提供真实 `ADDRTABLE` / CSV |
| `l1.event_wait_zero_poll_traffic` | L1 | `approximation` | `info` | `uncertain` | 自旋等待 `BR_EVENT` 在事件唤醒索引下未注入真实轮询总线读包；消解：按需打开轮询流量建模 |
| `l1.lookahead_window_causality` | L1 | `approximation` | `info` | `uncertain` | 依赖 `eff_window()` 视界假设，窗口外跨核因果受限于最小延迟下界 |
| `l1.microarch_fast_mode` | L1 | `approximation` | `info` | `uncertain` | 使用 `--fidelity fast` 而非全周期 `cycle` 模式；消解：切换 `--fidelity cycle` |

---

## 第 10 章：当前仿真器的系统性不足与下一步改进路线图

### 10.1 全栈系统性不足全景表

| 类别 | 具体不足 | 涉及层级/源码位置 | 量化症状或现实影响 |
| :--- | :--- | :--- | :--- |
| **物理边界** | 动态 MoE 路由偏斜、KV 块碎片/Prefix-Cache 命中率、瞬态 SMU 热降频与多租户背景网络流量无法由静态容器镜像恢复 | L4 / L1（`contracts/execution_disclosure.py`, `hsim_calibration.h`, `hsim_fabric.h`） | `alignment_report.md` 中 Axis 2 短上下文（8K/1K）仿真 `+22.9%` 与实测 `-26.0%` **符号反转**；极端突发尾延迟偏乐观 |
| **静态估计项** | 全部默认延迟拆分、xGMI 搭便车字节、FR-FCFS 水位与 `calibration_io.json` 均为 `uncalibrated_estimate`；`sdma_bw_gbs=0` 时粗略取本地 HBM 25% | L1 / L2（`hsim_calibration.h`, `modules/microarch/config/calibration_io.json`, `hsim_core.h`） | Axis 1 MI355X C=44 单点误差 **`-33.5%`**；Axis 7 FlyDSL TTFT 降幅 `86.9%` vs 实测 `65.0%`；只保证相对趋势，不承诺真机绝对微秒精度 |
| **工具链依赖** | 完整 `image_catalog v2`（含 `.co` `.note`/DWARF 与 67 桶捕获）强依赖源镜像/源码包（如 `sglang-rocm` + `full_src.tar.gz`）；运行态 JIT 特化与闭源 NIC/Switch 固件态缺失 | L3 / L2（`tools/hsim_image_ingest.py`, `modules/kernel_isa/src/hsaco_meta.py`） | 预编译 `.co` 无 `.debug_*` 段，只能拿元数据；Axis 3 缺少 `deepseek-v4-flash`/`minimax-m2.5` 内置规格（覆盖 3/5）；Cross-node RDMA 缺少真机 `perftest` 与 Switch 配置 |
| **软件实现妥协** | (1) `FabricFeedbackBackend::mu_` 粗锁 + `unordered_map` 与 `65536` 样本上限；(2) `TopologyFabric` 与 `hsim_io_engine.h` 双轨实现（QCN 3 状态与 PFC 死锁检测未同步到在线 Fabric）；(3) `step_oracle.py` 预查询构造 15 键字典+双闭包耗 `~9.3 us/call`；(4) `xgmi_rsp` 复用 `xgmi_req.next_subtick` | L1 / L4（`hsim_backend.h`, `hsim_fabric.h`, `hsim_io_engine.h`, `step_oracle.py`） | `C=4096` 热态下 M3 代理端到端墙钟 `0.95x`（未能反超基线）；极端多卡并发下采样时间桶截断 P99；强 incast 时在线与离线 IO 引擎拥塞结论易分叉 |
| **跨生态缺口** | 虽已预留 `gpu_backend="cuda"` 资产保留契约，但 L1 `hsim_model.h`/`hsim_arch.h` 仍深植 CDNA3/CDNA4（Wave64/MFMA/MALL/xGMI3）；NVIDIA Hopper/Blackwell（Warp32/WGMMA/NVLink/NVSwitch/TMA）与 vLLM V1 完整符号多流提取尚未闭环 | 全栈（`hsim_arch.h`, `modules/framework_graph/src/symbolic_tracer.py`, `modules/kernel_isa/src/kernel_store.py`） | 跨框架（vLLM/TensorRT-LLM）与跨卡厂（NVIDIA/AMD 混训或对比）尚无法做到与 SGLang+CDNA 同等的 cycle-exact 覆盖 |

---

### 10.2 分优先级改进路线图（P0 → P1 → P2）

```mermaid
flowchart LR
  P0["P0: 真机校准与精度闭合"] --> P1["P1: 多卡大并发与跨机真实性"]
  P1 --> P2["P2: 跨框架/跨 GPU 生态与零损极限性能"]
```

| 优先级 | 里程碑与具体改造项 | 涉及源码文件 | 预期精度 / 速度收益 | 验收方式与门控指标 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **1. MI300X / MI355X 真机 B1–B7 与 `calibration_io.json` 闭环标定**：采齐 `rocm-bandwidth-test`、B1–B7、`ib_write_bw/lat`、`rocprofv3 --att` 与 `omniprobe` VA CSV，将核心参数从 `uncalibrated_estimate` 升格为 `microbenchmark` 并闭合 `sdma_bw_gbs` | `modules/microarch/config/calibration_io.json`, `modules/microarch/src/hsim_calibration.h`, `tools/calibrate_io.py`, `modules/kernel_isa/src/io_calibration_interfaces.py` | 消除 MI355X C=44 **`-33.5%`** 系统偏差与 FlyDSL TTFT 过估；L1 单核/集合通信绝对误差显著收敛 | `calibrate_io.py --validate-scaleup` 100% 通过且 provenance 全为 `microbenchmark`；Axis 1 精度门控由 FAIL 转 **PASS**（单点 $\le 15\%$） |
| **P0** | **2. Axis 2 拓扑拐点与动态 MoE/KV 模型校准**：引入真实 KV 碎片率、动态 MoE 路由倾斜系数（Zipf/EPLB）及 TP=8 vs DP8+EP8 短上下文 AllReduce/Dispatch 协议差异，修复 8K/1K 符号反转 | `modules/serving/src/step_oracle.py`, `modules/serving/src/des_engine.py`, `modules/serving/src/alignment_suite.py`, `modules/framework_graph/src/adapter.py` | 修复 Axis 2 `96K/32K` **`118.4 pp`** 偏差与 `8K/1K` **`+22.9%` vs `-26.0%`** 符号错误；补齐 `deepseek-v4-flash`/`minimax-m2.5` 规格 | `alignment_suite.py` **8/8 轴全部 PASS**（`overall_accuracy_ok=True`），Axis 3 覆盖率升至 `5/5`（100%） |
| **P0** | **3. 消除 `step_oracle.py` 预查询分配热点**：用扁平元组键与预分配槽位替代 `eval_step()` 中每次构建 15 键 `features` 字典与双闭包的路径 | `modules/serving/src/step_oracle.py`, `modules/serving/src/step_surrogate.py` | 释放 `~9.3 us/call` 预查询开销，使热态 `C=4096` 端到端 M3 代理墙钟由 `0.95x` 跨过 **`1.5x–2.5x`** | `test_l4_piecewise_surrogate.py` 断言 `C=4096` 下 `sur_s < base_s` 且 4 项误差维持 $\le 1.0\%$ |
| **P1** | **4. 统一在线 `TopologyFabric` 与离线 `hsim_io_engine.h` 拥塞内核 + 细化 xGMI 双向仲裁**：将 3 状态 QCN 状态机、优先级感知 PFC 死锁检测与共享交换机缓存抽离为共享头文件；分离 xGMI 双向线仲裁公平性与反压 | `modules/microarch/src/hsim_fabric.h`, `modules/microarch/src/hsim_io_engine.h`, `modules/microarch/src/hsim_model.h` | 消除在线/离线拥塞行为分叉；提升跨机 RoCEv2 多轨 incast 与 8 卡双向 AllToAll 尾延迟（P99）真实性 | 新增交叉对账单测：同一轨迹下在线 `TopologyFabric` 与离线 `hsim_io_engine.h` 队延/ECN/PFC 误差 $\le 5\%$；`make check-order` 零违例 |
| **P1** | **5. 细粒度化 `FabricFeedbackBackend` 并发与去截断**：将单把 `mu_` 拆分为按 `(src_gpu, egress_iod)` 分片容器或屏障后批提交；用蓄水池采样/流式 HDR 直方图替代 `65536` 硬上限 | `modules/microarch/src/hsim_backend.h` | 显著降低 8 卡/64 卡大并发突发下的锁争用；消除长窗口仿真 P99 统计截断误差 | 多卡并发压力测试（8 GPU×8 XCD）墙钟下降 $\ge 25\%$；`--backend-serial` 与多线程保持 100% Bit-Exact |
| **P1** | **6. 背景网络流量、固件参数与运行时 `omniprobe`/DWARF 联动**：支持在 `TopologyFabric` 注入 ECMP 碰撞/背景噪声流，并将 `omniprobe` 地址 CSV 与 `GdaNicTransportStub` 接通闭环回放 | `modules/microarch/src/hsim_fabric.h`, `modules/kernel_isa/src/io_calibration_interfaces.py`, `modules/kernel_isa/src/lockstep_layer.py` | 消解 `l1.isolated_fabric_no_bg_traffic` 与 `l1.no_dynamic_va_trace_overlay` 关键披露项，逼近真实多租户集群尾延迟 | 支持 `--bg-traffic` JSON 注入并通过单调性回归；真实 VA 回放对比平坦 VA 可定量复现 TLB/Bank 冲突增量 |
| **P2** | **7. 跨框架与跨 GPU 生态闭环（vLLM V1 + CUDA Hopper/Blackwell）**：完善 vLLM V1 符号多流 DAG 提取；在 `hsim_arch.h`/`hsim_model.h` 引入 `Warp32`、TMA 异步张量拷贝、WGMMA 及 NVLink/NVSwitch 预设，补齐 Tier-2 JIT 回填 | `modules/microarch/src/hsim_arch.h`, `modules/microarch/src/hsim_model.h`, `modules/framework_graph/src/symbolic_tracer.py`, `tools/hsim_image_ingest.py` | 打通 SGLang/vLLM 与 AMD CDNA/NVIDIA Hopper-Blackwell 统一全周期对比能力 | 至少 1 套 vLLM V1 与 1 套 CUDA `sm_90`/`sm_100` 镜像通过 6 域提取与端到端精度门控（MAPE $\le 15\%$） |
| **P2** | **8. 零损极限性能与 CUDA 后端协同**：基于现有 `HSIM_HD` 核心打通并对齐 `make_gpu_backend()` 与 `CpuBackend` 的 Bit-Exact 校验，并拓展 Batch RPC 跨进程并行池与多节点 L1 分布式分片 | `modules/microarch/src/hsim_backend.h`, `modules/microarch/src/main.cpp`, `modules/microarch/python/runner.py`, `modules/microarch/Makefile` | 大规模 64–72 卡全周期仿真吞吐提升 **10x–50x**，同时保持零精度损失 | GPU/CPU 后端在 `check-golden` 与 `check-invariance` 上逐字段 0 差异；`benchmark_e2e_accuracy_speed.py` 全项达标 |
