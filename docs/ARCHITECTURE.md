# HeteroSim 总体架构、操作与标定指南

> 代码版本：`VERSION = 2.9` · 跨层 JSON 契约：`contracts.SCHEMA_VERSION = 3.0`  
> 本文档是 `docs/` 目录下唯一的全局技术文档，整合系统架构、端到端 8 卡 Full-Cycle 机制、离线镜像提取、IO/通信建模、分层加速、CLI/Orchestrator 操作、IO 标定手册与 8 轴对齐调参指南。各层细则见对应模块文档：[microarch](../modules/microarch/docs/README.md) · [kernel_isa](../modules/kernel_isa/docs/README.md) · [framework_graph](../modules/framework_graph/docs/README.md) · [serving](../modules/serving/docs/README.md)。

## 目录

1. [系统架构与四层解耦契约](#1-系统架构与四层解耦契约)
2. [8-GPU Full-Cycle 端到端数据流（Stage 0→4）](#2-8-gpu-full-cycle-端到端数据流stage-04)
3. [离线 Docker 镜像提取（`image_catalog v2`）与 KernelStore](#3-离线-docker-镜像提取image_catalog-v2与-kernelstore)
4. [IO、互联与多卡通信建模](#4-io互联与多卡通信建模)
5. [分层加速架构（零损 Z1–Z5 与受控微损 M1–M4）](#5-分层加速架构零损-z1z5-与受控微损-m1m4)
6. [CLI、Orchestrator 与 Web 工作台操作手册](#6-cli-orchestrator-与-web-工作台操作手册)
7. [IO 真机标定手册与 8 轴对齐调参指南](#7-io-真机标定手册与-8-轴对齐调参指南)
8. [全仓代码、工具与测试索引](#8-全仓代码工具与测试索引)
9. [8-GPU Full-Cycle 逐层核查清单、消融基线、披露体系与路线图](#9-8-gpu-full-cycle-逐层核查清单消融基线披露体系与路线图)

---

## 1. 系统架构与四层解耦契约

HeteroSim 按物理与软件边界解耦为 **4 个独立模块**、**1 个共享契约层（`contracts/`）** 与 **1 个顶层编排框架（`orchestrator/`）**：

```mermaid
flowchart TD
    ORCH["orchestrator/\n单模块 cycle/fast 编排 | 产物落盘 | compare | 8 轴对齐基准"]
    L3["Layer 3: modules/framework_graph\n镜像 AST/CLI/符号执行 | HBM/KV 预算 | DAG"]
    L2["Layer 2: modules/kernel_isa\n.co 反汇编 | OperatorOracle | Stage 4e 锁步 | L2-io"]
    L1["Layer 1: modules/microarch\nC++17/OpenMP CDNA3/4 与 8-GPU 互联引擎"]
    L4["Layer 4: modules/serving\nDES / 稳态服务仿真 | KV 块池 | PD 分离 | Axis 0–7"]

    ORCH --> L3 & L2 & L1 & L4
    L3 -- "FrameworkBundle (JSON)" --> L2
    L3 -- "FrameworkBundle (JSON)" --> L4
    L2 -- "TraceJob (HTR v2 / .htrb v2) -> MicroarchMetrics" --> L1
    L2 -- "OperatorOracle / Lockstep Feedback" --> L4
    L4 -- "ServingMetricsReport (JSON)" --> ORCH
```

### 1.1 单向依赖与双模式矩阵

- **严格无环依赖**：`contracts/` 零模块依赖；`microarch/` 零向上依赖；`kernel_isa/` 仅在 `cycle` 模式调用 `heterosim_cpu`；`framework_graph/` 零下游依赖；`serving/` 仅通过 `contracts.OperatorOracle` 获取算子与通信耗时。
- **运行依赖**：核心 Python 代码（`contracts/`、`orchestrator/`、`modules/`、`tools/`）仅依赖 **Python 3 标准库**；仅 `dryrun_tracer.py --enable-pytorch-dryrun` 需要可选依赖 `torch>=2.4.0` 与 `transformers>=4.44.0`；C++17/OpenMP 引擎编译产物（`heterosim_cpu` / `heterosim_cpu_chk`）不随仓库提交，需本地执行 `make heterosim_cpu` 构建。

| 层级 | 模块目录 | `cycle` 模式（严格机理） | `fast` 模式（快速/标定） | 模块文档 |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1** | `modules/microarch/` | `--fidelity cycle`（VGPR 4-Bank / SIMT / FR-FCFS） | `--fidelity fast` + `calibration.json` | [README](../modules/microarch/docs/README.md) |
| **Layer 2** | `modules/kernel_isa/` | 真实 `.co` 反汇编 + 两点差分 + Stage 4e 锁步下发 L1 | 第一性原理 Roofline / MLP / CMOS DVFS | [README](../modules/kernel_isa/docs/README.md) |
| **Layer 3** | `modules/framework_graph/` | 镜像源码符号执行 / AST 调用图 + 严格 CLI 解析 | 标准化 Profile JSON + 规则合成 DAG | [README](../modules/framework_graph/docs/README.md) |
| **Layer 4** | `modules/serving/` | `SingleNodeServingDES` 离散事件仿真 | `SteadyStateServingModel` 稳态平均场模型 | [README](../modules/serving/docs/README.md) |

---

## 2. 8-GPU Full-Cycle 端到端数据流（Stage 0→4）

### 2.1 内置预设与阶段工件

| 预设 | `framework_graph` | `kernel_isa` | `microarch` | `serving` | 默认开关（对齐 `orchestrator/configs/*.json`） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `full-fast` | `fast` | `fast` | `fast` | `fast` | `io_mode=scalar`, `lockstep_layer=false`, `concurrencies=[9,17,28]`, `mtp_k=1` |
| `full-cycle` | `cycle` | `cycle` | `cycle` | `cycle` | `io_mode=microarch`, `io_algo=autotune`, `enable_cosim=true`, `fabric_topology=true`, `all_loops=true`, `with_microscope=true`, `strict_layer_trace=true`, `lockstep_layer=true`, `lockstep_scope="both"`, `lockstep_layers="representative"`, `concurrencies=[9]`, `num_requests=18`, `mtp_k=1` |

`orchestrator` 按 Stage 0→1→1b（Kernel Lock）→2→3→3.5（Microscope）→4 执行，带 `--out-dir` 时落盘：
- `01_framework_bundle.json`（Layer 3 契约产物，4 阶段全符号执行计算图：`decode`/`prefill`/`tail`/`mtp`）
- `01b_kernel_lock.json`（Stage 1b 提取期 Kernel Lock 契约产物 `hsim.kernel_lock.v1`，将每个 `(op_name, phase, m_bucket)` 锁定为有序 `.co` 序列与设备内核符号，默认遇到 `unresolved` 快速失败；`--allow-unlocked` 为开发期显式开关并注入 `critical` 披露）
- `02_serving_report.json`（Layer 4 契约产物）
- `e2e_report.json` / `e2e_report.md`（端到端报告、`stage_timings_s` 与披露摘要）
- `microscope/microscope_report.json`（启用 `--with-microscope` 或 `full-cycle` 时产出 4b CFG、4c L1 消融、4d Scale-Up IO 与 Perfetto 时间线）

### 2.2 核心执行主线（L3 → Stage 1b Kernel Lock → L2 → Stage 4e Lockstep → L1 → L4）

1. **L3 4 阶段符号执行图构建与 `image_catalog v2` 水合**：
   - `symbolic_tracer.py` 对容器镜像内提取的真实 SGLang `srt` Python 源码（`dryrun/sglang_srt_src.tar.gz`，含 `sglang_srt/{models,layers,speculative}`、`sglang_kernels` 与 `aiter`，不依赖外部 `full_src.tar.gz`）零依赖符号执行全部 4 个推理阶段（**Decode**、**Prefill**、**Tail**、**MTP**），捕获 `SymStream`/`SymEvent` 多流 DAG；不可用时退回 `image_graph.py` 或 `dryrun_tracer.py`。
   - `orchestrator/pipeline.py::_hydrate_bundle_from_catalog_v2()` 从激活的 `KernelStore` 注入真实几何、核能力与持久化 MoE 调度元信息。
2. **Stage 1b 提取期 Kernel Lock（`contracts/kernel_lock.py` + `modules/kernel_isa/src/kernel_lock.py`）**：
   - `tools/hsim_image_ingest.py` 在 Docker 容器内纯 CPU 录制真实 AITER 调度表（`dispatch_tables.json`：`triton_gemm_a8w8_blockscale`、CPU AOT 编译的命中 Triton `.co`、`aiter.fused_moe.get_2stage_cfgs`、全量按架构过滤 `tuned_csvs`、MLA 3 核序列、FMHA Prefill 调度）与 `golden_dispatch.json` 黄金样例。
   - `build_kernel_lock_table()` 一次性锁定全部 4 阶段 × M 分桶算子（例如 Decode MLA 锁定 3 核有序序列 `[metadata, main, reduce]`；Prefill MLA 锁定 `fwd_hd192x128_bf16_rtz.co`；FMoE 按 `tok` 锁定 2-stage CK2Stages 或 1-stage `fused_moe_1stage`），并与 `golden_dispatch.json` 核验。
   - 下游所有仿真模块（`lockstep_layer.py`、`io_oracle_mixin.py`、`layer_probe.py`、`step_oracle.py`、`microscope.py`）和前端 UI（`ModelOperatorGraphPanel.tsx`）仅只读查表，旧仿真期启发式打分选核已彻底删除。
3. **L2 Stage 4e 连续锁步（`lockstep_layer.py`）**：
   - `execution_binding.py` 按 `exact_arch_co > exact_arch_tuning > grid_lambda_ast > extrapolated_arch_tuning > model_default` 确定发射几何与同步结构。
   - 默认非 `--lockstep-full-grid` 模式下使用**物理守恒的等比例 compute CTA 缩放**：每 rank compute CTA 封顶 `max(64, xcds * 8)`，comm CTA 不被计算上限裁剪，compute WG 上保持 `io_scale=1.0`，虚拟 CTA 地址按 `cta_scale` 步进，并在 `extract_lockstep_layer_feedback()` 中按 `cta_scale` 还原 `arrival_skew_us`。
   - **纯计算层单卡精确塌缩**：层内无通信算子时直接塌缩至 1-GPU 精确仿真，披露 `l2.lockstep.pure_compute_single_gpu_collapse`。
   - `comm_timeline.py` 直接消费 C++ 硬件计时 counter 输出逐卡阻塞/排队/通信相位与 Perfetto trace。
3. **L1 HTR v2、`.htrb` v2 与 7-Stage 数据平面**：
   - `isa_extractor.py::emit_htr()` 统一发射 `HEADER schema_ver=2`；二进制缓存仅保留 **`.htrb` v2**（64 字节对齐 POSIX `mmap` 零拷贝加载，旧 v1 格式已删除并拒绝加载）。
   - `CpuBackend::advance()` 采用 7-Stage 管道、两级线性时间桶排序与无锁 OpenMP 分域并行，保证窗口/线程/对称性 Bit-Exact 确定性。
   - 底层支持 4 传输域：`local`、`xgmi`、`rdma`、`host`（含 `TopologyFabric`、`FabricFeedbackBackend`、4 阶段 SDMA、显式 Fence、Persistent `CLAIM_TICKET`/`CLAIM_TILE`、QoS VC0/VC1 与 NUNA 多 IOD 路由）。

### 2.3 算子超时快速失败与诚实披露体系

- **7200s 算子仿真超时**：`modules/microarch/python/runner.py` 定义 `DEFAULT_OPERATOR_SIM_TIMEOUT_S = 7200` 与 `SimulationTimeoutError`。超时立即终止 `heterosim_cpu` 子进程，并经 `cycle_oracle.py`、`lockstep_layer.py`、`io_oracle_mixin.py`（通过 `_io_inflight_errors` 通知等待线程，绝不写入 `_lockstep_neg_cache`）、`pipeline.py`、`microscope.py` 快速失败抛出，`server.ts` 映射为 **HTTP 504**。
- **执行披露（`hsim.execution_disclosure.v1`）**：由 `contracts/execution_disclosure.py` 统一管理所有近似、回退、塌缩与加速开关（如 `l2.lockstep.pure_compute_single_gpu_collapse`、`l4.accel.m3_piecewise_surrogate`），禁止静默降级。


> **各层深度解析章节分布**（完整保留原 `8GPU_FULL_CYCLE_MECHANISM_DEEP_DIVE.md` 全部伪码、表格与 ABI）：
> - 第 2 章（L4 DES、`step_oracle.py`、M3 分段代理）：[modules/serving/docs/README.md](../modules/serving/docs/README.md)
> - 第 3 章（L3 `symbolic_tracer.py`、`image_catalog v2` 6 域、水合伪码）：[modules/framework_graph/docs/README.md](../modules/framework_graph/docs/README.md)
> - 第 4–5 章（L2 几何/ELF/Comm-IR/访存模式、Stage 4e 8 卡锁步、多流 MoE、`MicroarchServerPool`）：[modules/kernel_isa/docs/README.md](../modules/kernel_isa/docs/README.md)
> - 第 6–8 章（L1 HTR v2 & `.htrb` v2 ABI、CU 6 级流水线、7-Stage 并行数据面与确定性证明）：[modules/microarch/docs/README.md](../modules/microarch/docs/README.md)

本章梳理 HeteroSim 4 层联合仿真器在最高精度模式（`--preset full-cycle`）下的顶层配置契约、Stage 0→1→2→3→4 编排闭环、各层工件 Schema 契约，以及 8 卡 DeepSeek-R1 671B（EP8 / TP8，MI300X `8×GPU×8 XCD×38 CU`）高并发（`C=1024–4096`）端到端数据流全景。

### 2.1 `--preset full-cycle` 配置契约与执行边界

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

### 2.2 Stage 0→1→2→3→4 端到端闭环架构与工件契约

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

### 2.3 8 卡主场景端到端数据流全景（DeepSeek-R1 671B × MI300X）

以仓库默认主力场景 **DeepSeek-R1 671B / EP8（或 TP8）/ MI300X / `C=1024–4096`** 为例，硬件与负载关键参数来自 `contracts/topology.py:30-79` 与 `orchestrator/pipeline.py:660-721`：

- **物理拓扑（MI300X 8 卡单节点）**：单卡 `8 XCD × 38 CU = 304 CU`，`4 IOD`（`2 XCD/IOD`），主频 `2.10 GHz`，`192 GB HBM3`（`5300 GB/s` 峰值，8 栈 128 通道，流效率 `0.85`），`L2 = 4 MB/XCD × 8 = 32 MB`，`MALL (Infinity Cache) = 256 MB`（`L2+MALL` 合计 `288 MB` 参与 L4 暖驻留估算）。片间 `7` 条直连 `xGMI3` 链路（`64 GB/s` 原始单向，线效 `128/170`，单跳传播 `0.45 us`，`64 KiB` credit 窗口）。
- **并行与模型特征（EP8）**：`world_size = 8`，`attn_tp = 1`，`dp_size = 8`（DP-Attention），`ep_size = 8`，`moe_tp = 1`。256 个路由专家均分至 8 卡（每卡 32 物理专家，启用 EPLB 时叠加冗余槽位）；每次前向 `topk = 8`，共享专家与路由专家在 `SGLang` 源码支持 `alt_stream` 时通过 `alt_shared` 并发。
- **高并发数据流（`C=1024–4096`）**：
  1. **L3**：由 `symbolic_tracer.py` 符号执行镜像 `sglang_srt_src.tar.gz` 中的 `DeepseekV2DecoderLayer.forward()`，产出 55 行参考算子序列，同时生成 `hsim.stream_event_graph.v1`（含 `main`/`comm`/`alt_shared` 及可选 `kv_xfer` 流）与 `graph_capture_and_jit`（67 个 capture buckets：`[1..512]`）。随后 `_hydrate_bundle_from_catalog_v2()` 从 5,285 核 `image_catalog v2` 补齐缺失域，并通过活跃 MoE 核精准匹配防止误触发 `persistent_ticket`。
  2. **L4**：`SingleNodeServingDES` 按 `dp_lb_policy` 将请求分派至 8 个独立 DP Rank 调度器；每步对各 Rank 的 Decode/Prefill 批 token 计算 `raw_tokens_rank`：`≤ 512` 走 HIP Graph Replay（`replay_launch_overhead_cyc`），**超过 `512`（如 `513`、`1024`、`4096`）触发 `graph_bucket_overflow=True` 并切换 Eager Fallback**（`eager_fallback_launch_overhead_cyc`，缺省 `6000` 周期）。
  3. **L2/L1**：每步唯一 `(q_tot, q_tot_rank, q_dec, ..., graph_mode, use_mtp)` 键经 `step_memo`（singleflight 去重）穿透至 `KernelSimCache`（及可选 SQLite WAL L2 持久缓存）与 `heterosim_cpu`（支持 `--server` 批量 NDJSON RPC 与 Round 13 智能自动 OpenMP 线程上限）。8 卡连续层锁步（4e）在 C++ 同钟引擎内完成跨 XCD/IOD/xGMI3 争用与跨核 L2/MALL 驻留评估。

---
---

## 3. 离线 Docker 镜像提取（`image_catalog v2`）与 KernelStore

为避免在线仿真阻塞在 Docker 拉取或 JIT 编译上，采用 **Tier-1 离线入库 → 在线零阻塞选核 → Tier-2 按需回填** 三层解耦架构：

| 阶段 | 工具 / 模块 | 作用与产出 |
| :--- | :--- | :--- |
| **Tier-1 统一零 GPU 提取** | `tools/hsim_image_ingest.py image-ingest` | 唯一离线容器提取入口（零 GPU）：一次打包 `libfake_hip.so` + `probe_unified_py.py` + `ptr_taint.py` 进容器，统一提取 `.co` 目录、源码符号图、`dryrun/` 与 `dryrun/unified_mem_attribution.json`（覆盖 Compute + Comm 的 7 类 `mem_class` 访存归属与多流事件记录）；`tools/ingest_adapters.py` 提供跨框架适配 |
| **安全解包与入库** | `tools/safe_catalog_unpack.py` + `KernelStore` | 安全白名单解包 tar/json；`kernel_store.py` 按 `(arch, role, prec, M, N, K, q_seqlen, head_dim)` 做 O(1) Shape-Aware 选核与 Grid/Loop 缩放，输出 `exact_co` / `approx_tile_co` / `index_only` / `missing_co` 覆盖审计 |
| **Tier-2 增量回填** | `tools/hsim_image_ingest.py model-bind` | 基于仿真导出的 `missing_kernels.json` 补齐强依赖 Shape 的 Triton 胶水算子与缺失 `.co` 并增量合并到已有 Catalog |
| **全锁步单真源执行** | `--preset full-cycle` + `--lockstep-precision exhaustive\|standard` | `cycle` 模式下以多流全锁步为唯一真源（彻底移除“单卡孤立 StepOracle + 事后锁步修补”双轨缝合，失败即 fast-fail）；默认采用最高档位 `exhaustive`（全量 CTA + 全量 K 循环 + 零通信采样），支持一键切换 `standard`（CU 波次量化 + 循环体分离缩放 + 64 MiB/rank 通信采样） |

```bash
# Tier-1 提取示例（可在无 GPU 的 Docker 宿主机运行）
python3 tools/hsim_image_ingest.py image-ingest \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --arch gfx942 --pack-mode curated \
  --out sglang_gfx942_catalog.tar.gz

# Tier-2 缺失算子定向回填
python3 tools/hsim_image_ingest.py model-bind \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --model deepseek-r1-671b --arch gfx942 \
  --missing-json missing_kernels.json \
  --out model_bind_deepseek-r1-671b.tar.gz
```

---

## 4. IO、互联与多卡通信建模

### 4.1 Die 边界 Compute / IO 拆分

`contracts/system.py` 与 `contracts/topology.py` 定义 `SystemTopology`、`ComputeTrace`、`MemRequestStream`、`FabricMessageStream`、`IoPerfReport` 与 `build_scaleup_switch_topology()`（覆盖 MI300X / MI325X / MI350X / MI355X 及单跳 NVLink-class Scale-Up Switch）：

- **L1-compute**（`modules/microarch/python/compute.py`）：按 Die/XCD 评估算子时间线；C++ `heterosim_cpu` 负责逐 kernel 周期级仿真。
- **L1-memio**（`modules/microarch/python/memio.py` + `hsim_io_engine.h`）：per-XCD L2 slice、per-IOD HBM、SDF、PCIe、xGMI3、RDMA leaf/spine；支持 `flow` / `packet`、MESI/MOESI/directory/snoop、有界目录队列、L0+L1 Probe Filter、`sc|tso|rcpc|relaxed` 内存序、DCQCN/QCN、PFC 8 优先级死锁检测与交换机共享缓冲池。
- **L1-cosim**（`modules/microarch/python/cosim.py` + `hsim_cosim.h`）：联合 compute task 与 fabric flow 时间轴（`clock="us"|"cycle"`、`wait_flows`/`load_issue_us` 停顿与 `fabric_fidelity="packet"` 固定点反馈）。
- **L2-io**（`modules/kernel_isa/src/l2_io/`）：集合算法 phase 规划驱动 L1-memio。

### 4.2 Scale-Up 指令级通信与多节点集合算法

- **典型 Scale-Up 通信内核**（`comm_htr_builder.py` / `io_modeling_studio.py`）：
  - **QuickReduce / Custom All-Reduce**（1-stage / 2-stage）：`step_oracle.py::_sim_tp_allreduce()` 在 `ar_bytes >= 1 MB` 时激活 INT4/FP4（线缆比 `5/16`）与 INT3（线缆比 `4/16`）压缩，codec 通过 `run_glue_stream` 物理计费并叠加 `xgpu_barrier`。
  - **MoRI / MegaMoE**（`mori_ep_staged` / `aiter_megamoe_fused` / `deepep_intranode`）：基于 `CLAIM_TILE`、动态 `MFMA` 缩放、Warp Specialization 与 `ST ... signal=` 因果唤醒建模。
  - **4 阶段 SDMA、Fence、QoS VC 与 NUNA**：支持 `SDMA_POLL`/`SDMA_BCST`/`SDMA_ATOMIC`、`FENCE` 脏 L2 回写、`vc=lat|bulk` VC0/VC1 隔离与 2/4-IOD NUNA 路由。
- **多节点 Scale-Out 与 `autotune`**：
  - AllReduce 支持 `oneshot`、`twoshot`、`ring`、`tree`、`rhd`、`hierarchical`（跨节点逐步 RHD，非 2 的幂回退 ring step）；AllToAll 支持 `direct` / `hierarchical`（含 topk 去重 gamma）；AllGather/ReduceScatter 支持 `ring`；Broadcast 支持 `tree`；PD 分离通过 `pd_kv_transfer`（默认 1 MiB 分块 RDMA）评估 `kv_network`。
  - 多节点 `autotune` 候选集为 `hierarchical` / `rhd` / `ring`，支持 `objective=latency|throughput|tail|energy|balanced`、`flow|packet|shortlist_packet`、三维 Pareto 前沿与持久化缓存；多 rail RDMA 大消息按 `n_rails` 条带化并支持 `set_link_failures()` 绕行。

---

## 5. 分层加速架构（零损 Z1–Z5 与受控微损 M1–M4）

### 5.1 第一层：严格零损加速（Bit-Exact / Golden 不变）

| 编号 | 机制 | 实现位置 |
| :---: | :--- | :--- |
| **Z1** | 常驻 C++ Worker Daemon（`heterosim_cpu --server` NDJSON 协议） | `main.cpp`、`runner.py::MicroarchServerPool` |
| **Z2** | `CpuBackend::advance()` 无锁按硬件域 OpenMP 并行 + 两级线性时间桶排序 | `hsim_backend.h` |
| **Z3** | Ready-Bitmask、CU 下一唤醒时间跳步与精确 `next_event_horizon` 窗口推进 | `hsim_core.h` |
| **Z4** | `.htrb` v2 64B 对齐二进制缓存与 POSIX `mmap` 零拷贝模板共享（v1 已移除） | `hsim_trace.h`、`htrb_codec.py` |
| **Z5** | L2 批量调度与跨进程 SQLite WAL 内容寻址持久缓存（`HSIM_PERSISTENT_CACHE_DIR`） | `persistent_cache.py`、`cycle_oracle.py` |

### 5.2 第二层：受控 ≤1% 微损加速（默认 OFF，Opt-In 且显式披露）

| 编号 | 机制 | 保护与披露 |
| :---: | :--- | :--- |
| **M1** | 稳态循环早停 / SimPoint 采样 | 默认关闭，需显式开启 |
| **M2** | 自适应代表性 CTA / XCD 缩减 + 抽样回退 | 默认关闭；Stage 4e 默认采用物理守恒等比例 compute CTA 缩放（§2.2） |
| **M3** | L4 `PiecewiseStepSurrogate`（按 HIP Graph 桶/OneShot 阈值切分） | 5% 确定性随机精确审计 + 动态熔断，披露 `l4.accel.m3_piecewise_surrogate` |
| **M4** | 可选 `--fast-window` 窗口推进策略 | 默认关闭 |

---

## 6. CLI、Orchestrator 与 Web 工作台操作手册

### 6.1 `orchestrator` 核心命令

```bash
# 1) 快速全栈仿真（内置预设：full-fast / full-cycle）
python3 -m orchestrator run --preset full-fast --serving-mode cycle \
  --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --concurrencies 9 17 28 --out-dir runs/demo

# 2) 单模块混合模式（或使用 --modes kernel_isa=cycle,microarch=fast,serving=cycle）
python3 -m orchestrator run \
  --profile inferencex_dsr1_mi300x_sglang_v0519 --model deepseek-r1-671b \
  --gpu mi300x --parallel ep8 \
  --framework-mode cycle --kernel-mode fast --microarch-mode fast --serving-mode cycle \
  --concurrencies 9 17 28 --isl 8192 --osl 1024 --mtp-k 1 --mtp-alpha 0.80 \
  --out-dir runs/mi300x_mixed

# 3) 加载 JSON 配置并覆写单模块模式
python3 -m orchestrator run --config orchestrator/configs/full_fast.json --serving-mode cycle --with-cal --out-dir runs/from_json

# 4) 跨模式对比
python3 -m orchestrator compare \
  --profile inferencex_dsr1_mi300x_sglang_v0519 --model deepseek-r1-671b \
  --gpu mi300x --parallel ep8 --concurrencies 9 17 28 \
  --modes-a framework_graph=fast,kernel_isa=fast,microarch=fast,serving=cycle \
  --modes-b framework_graph=fast,kernel_isa=fast,microarch=fast,serving=fast \
  --label-a DES-cycle --label-b SteadyState-fast --out-dir runs/compare_serving

# 5) 8 轴对齐基准与查看已保存报告
python3 -m orchestrator benchmark --kernel-mode fast --serving-mode cycle --out-dir runs/align_fast_des
python3 -m orchestrator benchmark --kernel-mode cycle --microarch-mode fast --serving-mode cycle --cache-json /tmp/hsim_align_cache.json --out-dir runs/align_real_co
python3 -m orchestrator inspect runs/mi300x_mixed/e2e_report.json
```

> **默认值差异提示**：CLI 默认 `WorkloadSpec.mtp_k=0`，而 `orchestrator/configs/*.json` 为对齐实测默认配置 `"mtp_k": 1`；对比时请显式对齐 `--mtp-k`。低内存宿主机跑 `full-cycle` 建议加 `--workers 1 --threads 2` 或设置 `HETEROSIM_MEM_BUDGET_GB=1.5`。

### 6.2 手动无 UI Full-Cycle 闭环速查

```bash
# Stage 0: 构建引擎
make heterosim_cpu

# Stage 1: L3 生成 FrameworkBundle
python3 -m modules.framework_graph.cli --mode cycle --model deepseek-r1-671b --gpu mi300x --parallel ep8 --out runs/01_framework_bundle.json --analyze

# Stage 2: 离线镜像入库（可选，见 §3）并注入 HSIM_ACTIVE_CATALOG_ID
python3 tools/safe_catalog_unpack.py --help

# Stage 3: Full-Cycle 端到端仿真（可选 --lockstep-full-grid 或 --no-lockstep-layer）
python3 -m orchestrator run --preset full-cycle --out-dir runs/full_cycle_demo

# Stage 4: Scale-Up IO Studio 验证 / Perfetto / ASTRA-sim 3.0 导出
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine microarch
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine microarch
```

### 6.3 Web 工作台、自定义硬件覆写与 ETA 不变量

- 启动：`npm run dev`（前端 + `server.ts` API，支持 `/api/simulate`、`/api/lockstep-layer`、`/api/layers/{l1,l2,cfg,l3,l4}`、`/api/image-catalogs/*`、`/api/io-modeling/{run,verify,perfetto,astrasim3,m0-inventory}` 等）。
- **自定义硬件覆写**：`server.ts` 在用户自定义 GPU/互联参数时生成 `00_custom_hw_spec.json`（`HSIM_CUSTOM_HW_JSON`，顶层 `"gpu"` / `"io"`）与 `00_custom_io_cal.json`（`HSIM_IO_CAL_FILE`），分别被 L3 `adapter.py`、L2 `fast_oracle.py` 和 `contracts/topology.py` 消费。
- **进度与 ETA**：`DESServingEngine`（`des_engine.py`）通过节流 `progress_cb` 上报点内实时进度；`__HSIM_PROGRESS__` 输出明确 `kernel` 标签避免残留 `.co` 名称；`src/utils/imagePreflight.ts::computeProgressEta()` 强制保持 `totalEtaS >= pointEtaS` 单调不变量，剔除冷启动异常值，钳制 `pointElapsedS <= totalElapsedS`，且在完成度 `<20%` 时不提前外推。


---

### 完整无 UI 手动 CLI 仿真操作手册（整合自 `CLI_MANUAL_SIMULATION_GUIDE.md`）

### 1. 总览：闭环 `L4 → L3 → 镜像 → L2 → L1 → L4` Full-Cycle 主线

完全脱离 Web UI 的核心机制是：**统一负载/并发变量（Stage 0）+ 上游产物 JSON（`01_framework_bundle.json` / `dryrun_pack`）+ `export HSIM_IMAGE_CATALOG_DIR=<catalog_dir>` 逐层向下传递**，最后回到 L4 校验是否满足业务 SLA，不满足则回退调整并行模式或部署形态。

```mermaid
flowchart TD
    subgraph Main["主线流程 · Full-Cycle（§2，必走）"]
        direction TB
        S0["Stage 0 · L4 负载与并发输入<br/>export HSIM_MODEL / HSIM_PARALLEL / HSIM_CONCURRENCIES / HSIM_BATCH_TOKENS"]
        S1["Stage 1 · L3 框架配置与计算图 (cycle)<br/>modules.framework_graph.cli<br/>产出: runs/01_framework_bundle.json"]
        S2["Stage 2 · 镜像提取与激活<br/>hsim_image_ingest.py --from-bundle + safe_catalog_unpack.py<br/>产出: export HSIM_IMAGE_CATALOG_DIR"]
        S3["Stage 3 · 一键 Full-Cycle 端到端<br/>python3 -m orchestrator run --preset full-cycle<br/>产出: runs/e2e_full_cycle/e2e_report.json"]
        S4["闭环验收 · L4 SLA 检查<br/>不达标则回到 Stage 0 调整并行/并发/部署形态"]
        S0 ==>|"并行模式 / 模型 / ISL / OSL"| S1
        S1 ==>|"--from-bundle"| S2
        S2 ==>|"bundle + catalog"| S3
        S3 ==>|"TTFT / TPOT / 吞吐"| S4
    end

    subgraph Drill["单层显微镜与逐层手动拆解（§2 Stage 4，按需排查）"]
        direction TB
        D1["4a · L2 算子套集 (同源 CycleOracle)<br/>modules.kernel_isa.cli -> 02_l2_cycle.json"]
        D2["4b · L2 单核 CFG + Comm-IR (单核显微镜)<br/>cfg_inspector --from-bundle --batch-tokens -> cfg_trace.htr"]
        D3["4c · L1 C++ 微架构引擎 (单核显微镜)<br/>heterosim_cpu --trace cfg_trace.htr"]
        D4["4d · Scale-Up IO 协同 (多卡 IO 显微镜)<br/>io_modeling_studio --engine microarch --from-bundle --batch-tokens"]
        D5["4e · L4 服务级 DES (同源 DES，传相同 IO 开关)<br/>modules.serving.cli --bundle --io-mode microarch -> 03_serving_cycle.json"]
        D1 --> D2
        D2 -->|"cfg_trace.htr"| D3
        D3 --> D4
        D4 --> D5
    end

    subgraph Opt["可选额外功能（§3）"]
        direction TB
        O1["Dry-Run 探测包 (增强 Stage 1)<br/>tools/dryrun_pack.py -> deepseek_exec_info.json"]
        O2["Fast / 混合模式覆写 & A/B 对比<br/>orchestrator {--preset full-fast --modes ..., compare}"]
        O3["专项工具<br/>model-bind / --from-docker / isa_extractor / io_cli / PD 分离 / Open-loop"]
        O4["硬件标定与 8 轴回归<br/>calibrate_io.py / orchestrator benchmark / regress.sh"]
    end

    S2 -.->|"复用 bundle + catalog + HSIM_BATCH_TOKENS"| D1
    S1 -.-> O1
    S3 -.-> O2

    classDef mainNode fill:#1e3a5f,stroke:#58a6ff,stroke-width:2px,color:#f0f6fc;
    classDef drillNode fill:#1f2937,stroke:#8b949e,stroke-width:1px,color:#e6edf3;
    classDef optNode fill:#21262d,stroke:#6e7681,stroke-dasharray:4 3,stroke-width:1px,color:#c9d1d9;
    class S0,S1,S2,S3,S4 mainNode;
    class D1,D2,D3,D4,D5 drillNode;
    class O1,O2,O3,O4 optNode;
```

> **图例**：**粗实线（`==>`）+ 蓝框** = 必走 Full-Cycle 主线；**细实线（`-->`）+ 灰框** = 逐层手动拆解（替代 Stage 3 排查单层）；**虚线（`-.->`）+ 虚线框** = 可选额外功能（§3）。

#### 命令速查（主线 Full-Cycle vs 额外功能）

| 分类 | 阶段 / 目的 | CLI 入口 | 上游输入 → 下游输出 | 主要实现文件 |
|---|---|---|---|---|
| **主线** | Stage 0 · L4 负载与并发定义 | Shell `export HSIM_*` | 业务 SLA → 决定并行模式与 `batch_tokens` | — |
| **主线** | Stage 1 · L3 计算图与显存预算 | `python3 -m modules.framework_graph.cli --mode cycle` | `profile`/`config.json` + 负载 → `runs/01_framework_bundle.json` | `modules/framework_graph/cli.py` |
| **主线** | Stage 2 · 镜像提取与激活 | `tools/hsim_image_ingest.py image-ingest --from-bundle` + `safe_catalog_unpack.py` | Docker 镜像 + bundle → `HSIM_IMAGE_CATALOG_DIR` | `tools/hsim_image_ingest.py` |
| **主线** | Stage 3 · 一键 Full-Cycle 端到端 | `python3 -m orchestrator run --preset full-cycle` | bundle + catalog + 负载 → `runs/e2e_full_cycle/` | `orchestrator/pipeline.py` |
| **主线** | 4a · L2 全套算子 `cycle` | `python3 -m modules.kernel_isa.cli --mode cycle --microarch-mode cycle` | catalog + bundle → `runs/02_l2_cycle.json` | `modules/kernel_isa/cli.py` |
| **主线** | 4b · 单核 CFG + Comm-IR + `.htr` | `python3 -m modules.kernel_isa.src.cfg_inspector --from-bundle --fidelity cycle` | `.co` + bundle + `batch_tokens` → `cfg_graph.json` + `cfg_trace.htr` | `modules/kernel_isa/src/cfg_inspector.py` |
| **主线** | 4c · L1 C++ 微架构引擎 | `./modules/microarch/heterosim_cpu --fidelity cycle --trace ...` | `cfg_trace.htr` → 周期/stall/缓存/IO 指标 | `modules/microarch/src/hsim_core.h` |
| **主线** | 4d · Scale-Up IO 微架构协同 | `python3 -m modules.kernel_isa.src.io_modeling_studio --engine microarch --from-bundle` | catalog + bundle + `batch_tokens` → `io_microarch.json` | `modules/kernel_isa/src/io_modeling_studio.py` |
| **主线** | 4e · L4 服务级 DES 闭环验证 | `python3 -m modules.serving.cli --bundle ... --mode cycle --oracle-mode cycle --microarch-mode cycle` | `01_framework_bundle.json` + 负载 → `03_serving_cycle.json` | `modules/serving/cli.py` |
| 额外 | Fast / 混合模式与 A/B 对比 | `orchestrator run --preset {full-fast,full-cycle}` + `--modes` / `compare` | 见 §3.1 | `orchestrator/comparator.py` |
| 额外 | 直接传参镜像提取 / `model-bind` / `--from-docker` / `isa_extractor` / `io_cli` / `io_suite.py` / PD 分离 / Open-loop | 见 §3.2 | 见 §3.2 | 见本文档 §8 |
| 额外 | 硬件标定与 8 轴对齐回归 | `tools/calibrate_io.py` / `orchestrator benchmark` / `regress.sh` | 见 §3.3 | `modules/serving/src/alignment_suite.py` |

---

### 2. 主线实操：闭环 `L4 → L3 → 镜像 → L2 → L1 → L4` Full-Cycle 仿真

#### 前置检查
```bash
cd /path/to/heteroSim  # 进入仓库根目录

# 确认 C++ 微架构引擎可执行 & 查看内置资产
./modules/microarch/heterosim_cpu --help | head -n 5
ls modules/framework_graph/assets/profiles/
ls modules/microarch/config/calibration*.json
ls modules/kernel_isa/config/
```

---

#### Stage 0 · L4 业务负载与并发输入（决定并行模式与算子选择）

在动手生成计算图和提取镜像之前，**先定下目标业务场景与并发区间**——它直接影响后续三层的选择：
- **影响 L3 并行模式选型**：低并发追求最低 TPOT 通常选 `tp8`（减少 EP dispatch/combine 启动开销）；高并发/大 MoE 追求总吞吐与 KV 余量通常选 `ep8` / `dp+tp+ep` / PD 分离。
- **影响 L2 / IO 算子与调优表命中**：不同的活跃 `batch_tokens`（M）会命中不同的 AITER GEMM/FMoE tile（`block_m`/`split_k`）、不同的 MORI 调优表行（`block_num`/`warp_num_per_block`）以及低延迟核（`IntraNodeLL`）vs 高吞吐核（`IntraNode`）。

```bash
# 定义本次仿真的统一输入规格（后续 Stage 1~4 全部复用这组变量）
export HSIM_IMAGE="lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915"
export HSIM_PROFILE="modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json"
export HSIM_MODEL="deepseek-r1-671b"   # 或 ~2 KB 的 HuggingFace config.json 路径（无需权重）
export HSIM_GPU="mi300x"
export HSIM_PARALLEL="ep8"             # 低并发延迟优先可改 tp8；混合并行如 dp2_tp4_ep8
export HSIM_CONCURRENCIES="1 8 32"     # 目标并发扫描列表
export HSIM_BATCH_TOKENS=32            # 传给 L2/CFG/IO 的典型单步活跃 token 数
export HSIM_ISL=1024
export HSIM_OSL=512
export HSIM_NUM_REQS=32
export HSIM_MTP_K=1
export HSIM_MTP_ALPHA=0.80
```

> **模型 shape 从哪里来？（不需要权重文件）**
> - 模型维度（`hidden_size`、`num_hidden_layers`、`n_routed_experts`、`top_k`、`kv_lora_rank`、`moe_intermediate_size` 等）**不是**从 SGLang 源码提取，也**不需要**下载几百 GB 的模型权重（`*.safetensors`）。
> - 来源只有两种：① HeteroSim 内置规格表 `BUILTIN_MODELS`（`modules/framework_graph/src/adapter.py`），如 `deepseek-r1-671b`、`qwen3-235b-a22b`、`glm-5.3-fp8`、`kimi-k2.5`、`llama-3.3-70b`；② 用户传入的 HuggingFace `config.json`（仅约 2 KB 文本 JSON）。

---

#### Stage 1 · L3 框架配置、拓扑、显存预算与计算图（`--mode cycle`）

```bash
# 生成主线共享的上游产物 runs/01_framework_bundle.json（--mode cycle）
python3 -m modules.framework_graph.cli \
  --mode cycle \
  --profile "$HSIM_PROFILE" \
  --model "$HSIM_MODEL" \
  --gpu "$HSIM_GPU" --parallel "$HSIM_PARALLEL" \
  --out runs/01_framework_bundle.json --analyze --report-md runs/01_framework_report.md
```
- **输出**：`runs/01_framework_bundle.json`（含 `model_spec`、`provenance.topology`、`hbm_budget`、`execution_graph` 与全部 `co_role`）与 `runs/01_framework_report.md`。
- **检查点**：打开 `runs/01_framework_bundle.json`，核对并行切分（`tp_size`/`dp_size`/`ep_size`）、每卡权重显存、剩余 KV Cache 块数、`kv_block_size`、`hip_graph_mode`；若已激活 `HSIM_IMAGE_CATALOG_DIR`，核对算子 Launch 几何来源是否为 `image_mori_tuning_json` / `image_aiter_tuned_csv` / `image_host_allreduce`（而非 `heuristic`）。

##### 可选增强：`tools/dryrun_pack.py`（离线深度探测包）
> **v2.0.0 一体化提取**：`tools/hsim_image_ingest.py image-ingest` 已内置零依赖 L3/L4 框架探针，会自动在同一个 `.tar.gz` 内打包 `dryrun/{runtime_probe,framework_profile,deepseek_exec_info,dryrun_pack}.json`。跨主机场景下只需在镜像主机执行一次 `hsim_image_ingest.py`，将 `.tar.gz` 通过 Web UI 流式上传（最大 **2 GB**）或 `tools/safe_catalog_unpack.py` 解包至仿真主机，设置 `export HSIM_IMAGE_CATALOG_DIR=<catalog_dir>` 后，L3 会自动消费内嵌的 `dryrun/` 配置与 `sim_overrides`（显式 `--launch-cmd` 与 `--dryrun-pack-dir` 始终优先级最高）。

如果需要额外抽取 SGLang `execution_graph.json`、`sglang_kernels_registry.json` 与 `isa_path/` 全路径采集包，仍可运行 `dryrun_pack.py`（支持 `--pack-tar` 直接打包用于离线跨机上传）：
```bash
python3 tools/dryrun_pack.py \
  --model deepseek-r1 --gpu "$HSIM_GPU" --gpus 8 --parallel "$HSIM_PARALLEL" \
  --out-dir runs/dryrun_dsr1_mi300x --pack-tar runs/dryrun_dsr1_mi300x.tar.gz
```
- **5 类实际产出**：① `framework_profile.json` + `runtime_probe.json`；② `deepseek_exec_info.json`（SGLang+DeepSeek AST 剖析回写 `sim_overrides`）；③ `framework_bundle.json` + `execution_graph.json`；④ `isa_path/` + `traces/*.htr` + `sglang_kernels_registry.json`（可选）；⑤ `dryrun_pack.json` + `report.md`（明确列出无 GPU 拿不到的 `gaps` 及真机 `rocprofv3` 命令）。
- **关于 `--enable-pytorch-dryrun` 的诚实说明**：`dryrun_tracer.py` 中的该开关**并未真正执行** SGLang/vLLM 自己的 `model.forward()`，只在 `torch.device("meta")` 下运行一段手工合成的 `mm`/`bmm`/`rms_norm` 探针，图结构仍是 `rule_spec_dag`（`trace_metadata_only=True`），仅附加 `traced_mm_ops`/`traced_bmm_ops` 计数和 `raw_traced_aten_ops`。日常仿真**无需特意开启**。
- **职责分工**：`hsim_image_ingest.py`（`v2.0.0`）一次产出 L1/L2/IO `.co` 与内嵌 `dryrun/` 框架探针（适合镜像与仿真器分离的跨主机单包离线搬运）；`dryrun_pack.py` 在需要完整仓库侧 `execution_graph.json` / `isa_path/` 时作为增强包使用，通过 `--dryrun-pack-dir` 或 `--pack-tar` 离线上传串联。

---

#### Stage 2 · 镜像算子资产提取与激活（消费 Stage 1 → 输出 `HSIM_IMAGE_CATALOG_DIR`）

`hsim_image_ingest.py v2.0.0` 在**一次提取**内完成按真实模型和并行拓扑的自适应提取（含内嵌 L3/L4 `dryrun/` 框架探针，默认 `--max-co-mb 512`）：
- **启用 EP（`is_moe && ep_size > 1`）**：按目标 `(ep_size, experts_per_rank, hidden_dim, scale_dim)` 编译 MORI/FlyDSL 通信核并排序调优表；
- **纯 TP / Dense（`ep_size == 1`）**：自动跳过 MORI/FlyDSL EP 编译（大幅提速），并将匹配 `N{hidden_dim}` 的 AllReduce 核（如 `N8192`、`N7168`）提权到 Pass-0 必打包；
- **自动补全缺失 `glue_*`**：扫描完 `.co`/`.so` 后，对仍缺失的必需 `glue_*` 角色自动执行 CPU-only Triton AOT 编译。

```bash
# Step A (推荐，衔接 Stage 1): --from-bundle 自动继承 model、并行拓扑、gfx_arch 及 L3 DAG 所需全部 co_role
#   也支持传入 runs/dryrun_dsr1_mi300x 目录或标准化 profile.json（仍可用显式 --parallel/--tp-size 覆盖）
python3 tools/hsim_image_ingest.py image-ingest \
  --image "$HSIM_IMAGE" \
  --from-bundle runs/01_framework_bundle.json \
  --pack-mode curated \
  --out runs/sglang_catalog.tar.gz

# Step B: 安全解包到本地目录（等价于 Web UI 上传动作；输出 JSON 含 catalog_id）
python3 tools/safe_catalog_unpack.py \
  --input runs/sglang_catalog.tar.gz \
  --orig-name sglang_catalog.tar.gz \
  --catalogs-root runs/image_catalogs

# Step C: 注入当前 Shell 会话（所有下游 CLI 自动读取；替换 <catalog_id> 为 Step B 输出值）
export HSIM_IMAGE_CATALOG_DIR="$(pwd)/runs/image_catalogs/<catalog_id>"
```

**校验 `HSIM_IMAGE_CATALOG_DIR` 已正确生效（防静默回落）**：
```bash
python3 - << 'PY'
import os
from modules.kernel_isa.src.kernel_store import KernelStore, load_host_launch_specs, lookup_mori_launch_config
cat = os.environ["HSIM_IMAGE_CATALOG_DIR"]
st = KernelStore.load(cat, include_builtin=False)
specs = load_host_launch_specs(cat, include_io_ground_truth=False)
print("catalog_id:", specs["catalog_id"], "| entries:", len(st.entries), "| binaries:", sum(e.has_binary for e in st.entries))
print("dispatch_sel:", st.select_kernel("gfx942", "mori_comm", "bf16", op_name="mori_ep_dispatch_a2a").to_dict())
print("combine_sel :", st.select_kernel("gfx942", "mori_comm", "bf16", op_name="mori_ep_combine_a2a").to_dict())
print("tok32_disp  :", lookup_mori_launch_config("dispatch", ngpu=8, batch_tokens=32, hidden_dim=7168, dtype="bf16", arch="gfx942", host_specs=specs))
PY
```
**检查判据**：
- `catalog_id` 非空，且 `binaries > 0`；
- `dispatch_sel` / `combine_sel` 的 `match_tier == "exact_co"`，`co_filename` **不是** `GatherFragmentsKernel`；
- `tok32_disp["source"] == "image_mori_tuning_json"`（而非空或旧 ground-truth fallback）；
- 若使用了 `--from-bundle`，核对 `image_catalog.json` 内 `ingest_diagnostics.bundle_role_coverage.missing` 为空。

---

#### Stage 3 · 一键 Full-Cycle 端到端编排（统一最细粒度主线入口）

`--preset full-cycle` 自动开启仓库内**全部最细粒度引擎开关**（显式命令行参数仍可覆盖）：
- **4 层全 `cycle`**：`framework_graph=cycle` + `kernel_isa=cycle` + `microarch=cycle`（计算核严格 `heterosim_cpu --fidelity cycle`）+ `serving=cycle`（DES）；
- **`--all-loops`**：展开全部循环（不仅主循环）；
- **`--io-mode microarch --io-algo autotune`**：节点内集合通信联合调用 packet 级 `L2IoEngine` 与缓存化的 C++ `io_modeling_studio` 多卡微架构（NUNA 4-IOD/2-IOD、热点路由倾斜、EPLB、SDMA 4 阶段、Shadow Sync，扣除 `--zero-io-limit` 避免重复计费 GEMM）；
- **`--preset full-cycle`（唯一高保真严格闭环主线，与 `orchestrator/configs/full_cycle.json` 完全对齐）**：默认开启 `--with-microscope --strict-layer-trace --lockstep-layer --lockstep-scope both`（统一 Stage 4e 锁步单一口径；如需跳过可传 `--no-lockstep-layer`）：① 计算缓存键隔离（`_cal_sig` 附加 `strict_l1_v1_exact32_fd48`），L2→L1 打开 `--nuna-iods`（MI300X=4 / MI350X=2）`--nuna-port-hash 2 --nuna-iod-queue 1 --remote-lat-stats 1`，将精确循环上限放宽至 `32` 并启用稳态 `(4, 8)` 有限差分与细粒度 token/KV/skew 量化网格；② **统一 Stage 4e 连续多卡锁步单一口径**：当 Stage 4e 覆盖当前阶段时，L4 跳过重复的逐算子 strict 通信重算，由 Stage 4e 在单个 C++ `heterosim_cpu` 进程内以跨 kernel 连续时钟与热 L2/MALL 实测整层计算+通信、XCD→IOD 亲和排队（按实际 IOD 物理链路数 `2/2/2/1` 或 `4/3`）、MORI Warp Specialization 与 QuickReduce 线速压缩，同时保留 QuickReduce `codec_us + barrier_us` 未覆盖开销；支持原生多机路由（`num_gpus > gpus_per_node`）与 `--lockstep-full-grid` 全网格模式；若 Stage 4e 执行失败则自动按需回退 strict 通信并在结果中显式记录 `lockstep_fallback_reason`；③ Stage 3.5 Microscope 在单点 `run` 与批量 `run_matrix` 下均执行，Perfetto 时间线可直接导出；④ 内置 LRU 有界缓存、single-flight 失败负缓存与按 hash 隔离的并发工作目录，防止重试风暴与多卡并发覆盖；⑤ **默认校准与 dry-run 策略**：`no_cal=false`（开启 `calibration.json` 硬件机理级延迟与 SMU TDP DVFS 校准）；`enable_pytorch_dryrun=false`（若已有离线镜像探测包请显式传 `--dryrun-pack-dir`）；
- **口径与防双计**：Stage 4e 覆盖阶段下不再叠加旧版 Comm-Window v3 响应面或重复 strict 通信；FlyDSL MegaMoE v2 融合层直接整块替换 FFN+Comm 且零双计；关闭 Stage 4e（`--no-lockstep-layer`）时回退至 `L2IoEngine` + strict 4b/4c/4d 闭环口径（`max(T_local_4b4c, T_fabric) + beta_serial * min(...)`）；缺失 `.co` 算子记录至 `missing_operators.json` 并生成回退 `.htr` trace；
- **`--enable-cosim` + `--fabric-topology`**：计算/通信重叠（`flow_launch="concurrent"`，按重叠比例作用到闭环通信耗时）与多跳拓扑路由；注意 `cosim` 仅在 MoE 层 TBO（two-batch overlap）激活时才被调用（`step_oracle._eval_tbo_overlap_us`），小并发下 `tbo_active_pct=0`、`cosim_calls=0` 属正常；
- **统计提示**：`--num-requests` 过小（如 16 请求/并发 8）时 TTFT P50 会落在"补位请求"上而与 C=1 相同，建议 `--num-requests ≥ 并发×4` 并同时查看 P90/P99；
- **`cfg_comm_audit`**：自动对镜像 Catalog 中的关键通信核（`mori_ep_dispatch`/`combine`/`allreduce_rmsnorm`）执行快速 CFG/Comm-IR/DWARF/launch 溯源审计并写入 `e2e_report.json`。

```bash
# 一键最细粒度 Full-Cycle（自动开启 io_mode=microarch, all_loops, enable_cosim, fabric_topology）
python3 -m orchestrator run \
  --preset full-cycle \
  --profile "$HSIM_PROFILE" \
  --model "$HSIM_MODEL" --gpu "$HSIM_GPU" --parallel "$HSIM_PARALLEL" \
  --concurrencies $HSIM_CONCURRENCIES --isl "$HSIM_ISL" --osl "$HSIM_OSL" --num-requests "$HSIM_NUM_REQS" \
  --mtp-k "$HSIM_MTP_K" --mtp-alpha "$HSIM_MTP_ALPHA" \
  --cache-json runs/kernel_cache_mi300x.json \
  --out-dir runs/e2e_full_cycle

# 若需指定多核并行加速（0=自动按宿主机 CPU 核数调优）：
#   --threads 6 --workers 2

# 若 Stage 1 使用了 tools/dryrun_pack.py，可追加：
#   --dryrun-pack-dir runs/dryrun_dsr1_mi300x

# 查看汇总报告
python3 -m orchestrator inspect runs/e2e_full_cycle/e2e_report.json
```
- **主要输出**（`runs/e2e_full_cycle/`）：
  - `01_framework_bundle.json`：L3 框架配置、HBM 预算、DAG 算子列表与 Launch 几何；
  - `02_serving_report.json`：L4 每个并发点的 TTFT/TPOT/吞吐/抢占/KV 利用率明细；
  - `e2e_report.json` & `e2e_report.md`：4 层汇总报告、分阶段耗时与瓶颈诊断。
- **正确性检查**：确认 `e2e_report.json` 中各层实际执行的 `mode` 均为 `cycle`；若使用 `--dryrun-pack-dir`，确认 L3 bundle 中未报缺失文件；用 `--no-cal` 与 `--with-cal` 对比，观察校准修正幅度是否合理（通常 5%–30%）。

---

#### Stage 4 · 单层显微镜与逐层手动拆解（口径对照见下）

> **与 Stage 3（`--preset full-cycle`）的同源说明**：
> - **4a / 4e**：与 Stage 3 共享同一底层（`CycleOracle` / `run_serving_simulation`）；给 4e 传入与 Stage 3 相同的 `--io-mode microarch --io-algo autotune --enable-cosim --fabric-topology --all-loops` 后数值口径完全一致。
> - **4b / 4c / 4d**：是更聚焦的专项“显微镜”（4b/4c 看单个 `.co` 内部 CFG、Comm-IR 与单卡指令 stall 根因；4d 单独做 Scale-Up IO 架构对比与 Perfetto 时间线），不作为整模型服务吞吐的直接替代。

按 **4a → 4b → 4c → 4d → 4e** 顺序执行，每一步直接消费上游产物：

##### 4a · L2 算子套集评估（`--mode cycle --microarch-mode cycle`）
```bash
python3 -m modules.kernel_isa.cli \
  --mode cycle --microarch-mode cycle \
  --gpu "$HSIM_GPU" --suite full --operator-backend auto \
  --profile-json runs/01_framework_bundle.json \
  --cache-json runs/kernel_cache_mi300x.json \
  --out runs/02_l2_cycle.json --analyze --report-md runs/02_l2_cycle.md
```
- **检查点**：关键算子 `match_tier == "exact_co"`；核对 `cycles`、`wall_us`、`stalls` 与缓存命中状态。

##### 4b · L2 单核 CFG + Comm-IR + L1 仿真（上游自动推导 `loop_iters`/`ctas`/`waves_per_cta`）
`cfg_inspector` 自动从 **`--from-bundle`、`HSIM_IMAGE_CATALOG_DIR`（`image_catalog.json` / `tuning_configs`）与 AMDHSA ELF 元数据**获取 `loop_iters`、`ctas`、`waves_per_cta`；手动参数仍保留且优先级最高：
```bash
python3 -m modules.kernel_isa.src.cfg_inspector \
  --co "$HSIM_IMAGE_CATALOG_DIR/co/mori_ep_intranode_combine_gfx942_jit.co" \
  --kernel-filter EpCombineIntraNodeKernel_bf16_p2p \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --arch "$HSIM_GPU" --fidelity cycle --run-l1-sim \
  --out-dir runs/cfg_mori_comb_p2p --json > runs/cfg_mori_comb_p2p.json

# 手动覆盖示例（优先级最高，会覆盖上游自动推导值）：
#   --loop-iters 7 --ctas 32 --waves-per-cta 8
```
- **输出**：`runs/cfg_mori_comb_p2p/cfg_graph.json`、`runs/cfg_mori_comb_p2p/cfg_trace.htr`（**直接喂给 4c**）与 `runs/cfg_mori_comb_p2p.json`。
- **检查点**：
  - `metadata.launch_resolution`：核对 `loop_iters`、`ctas`、`waves_per_cta` 的取值及来源（`image_mori_tuning_json` / `l3_bundle_launch_geometry` / `upstream_mori_hidden_chunks` / `manual_cli`）；
  - `metadata.has_dwarf` 与 `comm_ir.provenance`（`dwarf_inline` + `confidence="high"` 最可靠；`isa_pattern` 仅启发式）；
  - **`comm_ir.validation.unresolved_count` 应为 `0`**（非 0 说明存在无法归属 local/peer 的全局访存）；
  - `comm_ir.validation.lds_kib` 核对真实 ELF（如 FlyDSL standalone intranode 为 `0.0 / 0.06 KiB`，不要误成 `154.0`）；
  - `metadata.loop_diagnostics.nested_aux_capped_loops`：大核（如 579 BB 的 MORI Combine）确认嵌套回边已封顶 `×1`（耗时应 <1s）。
- **约束提示**：`--fidelity cycle` 或 `waves_per_cta > 8` 时，`cfg_inspector` 会自动将 `mi300x`/`mi355x`/`mi350x` 映射为 `-hf`（`waves_per_cu=32`）并透传 `--nuna-iods / --nuna-port-hash 1 / --nuna-nps 1 / --remote-lat-stats 1`，可原样跑 `10`/`16` waves；若改用 `--fidelity fast`（`waves_per_cu=8`），自动解析出的 `waves_per_cta > 8` 会封顶到 `8`（标注 `waves_capped_for_fast_mode=true`）。

##### 4c · L1 C++ 微架构引擎直接运行（直接消费 4b 的 `cfg_trace.htr`）
```bash
# 1. cycle 模式 + NUNA 4-IOD + 远端延迟 P50/P99/Max + SDMA 4 阶段
./modules/microarch/heterosim_cpu \
  --backend cpu --arch "$HSIM_GPU" --fidelity cycle --threads 4 \
  --trace runs/cfg_mori_comb_p2p/cfg_trace.htr \
  --nuna-iods 4 --nuna-port-hash 1 --nuna-nps 1 \
  --remote-lat-stats 1 \
  --sdma-engines 16 --sdma-ctrl-cyc 300 --sdma-doorbell 1800 --sdma-tlb-cyc 450 --sdma-signal-cyc 900

# 2. 极限自检与消融
./modules/microarch/heterosim_cpu --backend cpu --arch "$HSIM_GPU" --fidelity cycle --trace runs/cfg_mori_comb_p2p/cfg_trace.htr --zero-io-limit 1
./modules/microarch/heterosim_cpu --backend cpu --arch "$HSIM_GPU" --fidelity cycle --trace runs/cfg_mori_comb_p2p/cfg_trace.htr --force-peer-local 1
```
- **检查点**：
  - 基础指标：`cycles`、`wall_us`、`insts`、`ctas`、`ipc`、`dvfs_freq_ghz`、`power_w`；
  - 缓存与访存：`l1_hit/miss`、`l2_hit/wb`、`hbm`、`remote`、`sqc_hit_pct`、`sl1_hit_pct`、`utcl1/utcl2_hit_pct`、`rf_rd/wb_bank_conflicts`；
  - 停顿分布（`stalls`）：`vmcnt`、`lgkm`、`barrier`、`mshr`、`vmemq`、`dep`、`pipe`；
  - IO 遥测：`remote_lat` P50/P99/Max 与 `dispersion`、fabric queue / ECN / PFC / QoS VC0/VC1 队列延迟。
  - **注意**：`--no-cal` 用于纯架构理论值对比；平时评估应保持默认加载 `modules/microarch/config/calibration.json`。

##### 4d · L2-IO / Scale-Up IO 协同仿真（消费 Stage 1 bundle + `HSIM_BATCH_TOKENS`）
`io_modeling_studio.py` 现在支持 `--from-bundle` 与 `--batch-tokens` 直接继承 `hardware_id`、`num_ranks`、`hidden_dim`、`num_experts`、`top_k`、`dtype` 和 `tokens_per_rank`（`--config-json` 中的字段优先级更高，用于覆盖研究参数如热点倾斜/哈希策略）：
```bash
# 仅放研究旋钮即可（模型/硬件/ranks/hidden_dim/tokens_per_rank 均从上游继承）
cat > runs/io_study_overrides.json << 'EOF'
{
  "kernel_path": "mori_ep_staged",
  "phase": "decode",
  "transport": "lsa",
  "routing_dist": "hot_experts",
  "eplb_enabled": false,
  "address_port_hash": "nuna_locality_aware",
  "cu_placement": "xcd_striped"
}
EOF

# 1. 真实 C++ heterosim_cpu 微架构级协同仿真（sim_scale 默认 full）
python3 -m modules.kernel_isa.src.io_modeling_studio \
  --action run --engine microarch \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --config-json runs/io_study_overrides.json > runs/io_microarch.json

# 2. 必跑 4 项自检（零延迟极限 / peer->local 消融 / VA 敏感性 / Shadow Sync 死锁审计）
python3 -m modules.kernel_isa.src.io_modeling_studio \
  --action verify --engine microarch \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --config-json runs/io_study_overrides.json

# 3. 导出 Perfetto Chrome Trace
python3 -m modules.kernel_isa.src.io_modeling_studio \
  --action perfetto --engine microarch \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --config-json runs/io_study_overrides.json > runs/io_perfetto.json
```
- **检查点**：`verify` 4 项全部 `pass`：
  1. `zero_lat_inf_bw`：`total_us` 严格收敛到 `compute_active_us`（`Δ < 0.05 µs`）；
  2. `ablation_peer_to_local`：peer 改为 local 后耗时必须下降（`Δ >= 0`）；
  3. `address_sensitivity`：结构化 vs 随机 VA 引起 MALL / IOD 哈希变化方向合理；
  4. `wait_sync_audit`：`wait_match_rate_pct == 100.0`、`deadlock_detected == false`、`livelock_detected == false`。
- 重点看 6 路 stall 拆分：`compute_active`、`wait_vmcnt`、`wait_release_ack`、`wait_flag_spin`、`wait_credit`、`wait_hbm`、`wait_inter_iod`、`kernel_launch`，以及 `overlap_ratio_pct`、`exposed_comm_us`。

##### 4e · L4 服务级 DES 闭环验证（回到 L4 校验 Stage 0 的 SLA 目标）
```bash
python3 -m modules.serving.cli \
  --bundle runs/01_framework_bundle.json \
  --mode cycle --oracle-mode cycle --microarch-mode cycle \
  --io-mode microarch --io-algo autotune --enable-cosim --fabric-topology --all-loops \
  --concurrencies $HSIM_CONCURRENCIES --isl "$HSIM_ISL" --osl "$HSIM_OSL" --num-requests "$HSIM_NUM_REQS" \
  --mtp-k "$HSIM_MTP_K" --mtp-alpha "$HSIM_MTP_ALPHA" --prefix-hit-rate 0.0 \
  --workload-mode closed-loop --seed 42 \
  --out runs/03_serving_cycle.json --analyze --report-md runs/03_serving_report.md
```
- **核心指标与闭环判断**：
  - 延迟指标：`TTFT` (mean / p50 / p99 ms)、`TPOT` / `ITL` (mean / p99 ms)、`Interactivity` (`1000 / TPOT` tok/s/user)；
  - 吞吐指标：`Output Throughput`、`Total Throughput` (tok/s & tok/s/GPU)；
  - 稳定性信号：KV Cache 峰值利用率（接近 95–100% 时关注 `preemptions` / `retract_batch` / `recompute_lifo` 导致的 TPOT 尖峰）；
  - 并发单调性：闭环下随着并发上升，吞吐通常先升后平、TTFT/TPOT 单调上升；若不满足 Stage 0 的 SLA 目标，回到 Stage 0 调整 `HSIM_PARALLEL`（如 `tp8` ↔ `ep8` ↔ `dp2_tp4_ep8`）或 PD 分离后重跑。

---

### 3. 额外功能与专项模式（Fast 模式 / 单层独立仿真 / 对比 / 标定 / 回归）

#### 3.1 Fast 模式、混合模式覆写与 A/B 对比
- **内置 Preset（仅两档）**：
  - `full-fast`：4 层全分析/稳态（最快，1–2s，看趋势；可叠加 `--serving-mode cycle` 跑快速 DES，或 `--modes kernel_isa=cycle,serving=cycle` 跑混合真实 `.co` + DES）
  - `full-cycle`：最高机理精度主线，开启 `strict_layer_trace`、Stage 3.5 Microscope 与统一 Stage 4e 跨层连续真实 `.co` 锁步（含 XCD→IOD 排队、Warp Specialization 与多机路由；可加 `--lockstep-full-grid` 关闭代表 CTA 缩放，或加 `--no-lockstep-layer` 关闭 Stage 4e）

```bash
# 1. 混合模式（真实 .co + DES，DeepSeek-R1, 8x MI300X, EP8）
python3 -m orchestrator run \
  --preset full-fast \
  --modes kernel_isa=cycle,microarch=fast,serving=cycle \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --gpu mi300x --parallel ep8 \
  --concurrencies 1 8 32 64 --isl 1024 --osl 512 --num-requests 64 \
  --io-mode packet --enable-cosim --fabric-topology \
  --out-dir runs/orch_dsr1_mi300x

# 2. 对比两种模式组合（如 L2 fast vs cycle）
python3 -m orchestrator compare \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --modes-a kernel_isa=fast,serving=cycle --label-a analytic \
  --modes-b kernel_isa=cycle,serving=cycle --label-b real_co \
  --concurrencies 8 32 --isl 1024 --osl 256 --num-requests 32 \
  --out-dir runs/orch_cmp

# 3. 单层 L2 / L4 模式对比（fast vs cycle）
python3 -m modules.kernel_isa.cli \
  --gpu mi300x --suite full --operator-backend auto \
  --cache-json runs/kernel_cache_mi300x.json \
  --compare-modes --out runs/l2_ops.json --report-md runs/l2_ops.md

python3 -m modules.serving.cli \
  --bundle runs/01_framework_bundle.json \
  --oracle-mode fast \
  --concurrencies 1 8 32 64 128 --isl 1024 --osl 512 --num-requests 128 \
  --mtp-k 2 --mtp-alpha 0.72 --prefix-hit-rate 0.0 \
  --workload-mode closed-loop --seed 42 \
  --compare-modes --out runs/l4_serving.json --analyze --report-md runs/l4_report.md
```

#### 3.2 独立镜像提取、单层工具与专项实验

##### 脱离 bundle 直接提取镜像 / 可选增量回填（`model-bind`）
```bash
# 直接传参（支持 ep8 / tp8 / dp2_tp4_ep8 / tp8_pp2 或细分 --tp-size/--dp-size/--ep-size/--pp-size）
python3 tools/hsim_image_ingest.py image-ingest \
  --image "$HSIM_IMAGE" --arch gfx942 --model llama-3.3-70b --parallel tp8 \
  --pack-mode curated --out runs/llama70b_tp8_catalog.tar.gz

# 直接粘贴 SGLang / vLLM 启动命令解析 TP/DP/EP/PP
python3 tools/hsim_image_ingest.py image-ingest \
  --image "$HSIM_IMAGE" --arch gfx942 \
  --launch-cmd "python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention"

# 可选增量补全（仅在最初未传 --model/--from-bundle 或切换新模型后仍发现个别缺失角色时使用）
python3 tools/hsim_image_ingest.py model-bind \
  --image "$HSIM_IMAGE" --arch gfx942 --model deepseek-r1-671b \
  --missing-json runs/missing_kernels.json --out runs/backfill_pack.tar.gz
python3 tools/safe_catalog_unpack.py \
  --input runs/backfill_pack.tar.gz --orig-name backfill_pack.tar.gz \
  --catalogs-root runs/image_catalogs --merge-catalog-id <catalog_id>
```

##### L3 / L2 / IO / L1 / L4 专项工具集
```bash
# L3: 离线从 Docker 镜像解析启动命令（不要直接覆盖 assets/profiles/）
python3 -m modules.framework_graph.cli \
  --from-docker "$HSIM_IMAGE" \
  --launch-cmd "SGLANG_MORI_DISPATCH_DTYPE=fp8 python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --tp-size 8 --ep-size 8 --moe-a2a-backend mori" \
  --out runs/l3_from_docker.json --analyze

# L3: 审计全部内置 Profile 的 CLI/Env 往返解析闭环
python3 -m modules.framework_graph.cli --audit-profiles

# L2: 查询支持的算子与后端（atom/aiter/mori/rccl/hip/tilelang/hipblaslt/flash_attn_rocm/triton_amd/pytorch）
python3 -m modules.kernel_isa.cli --list-operators
python3 -m modules.kernel_isa.cli --list-backends

# L2: 将 .co / .s / rocprofv3 ATT 转为独立 .htr trace（不跑 CFG 报告）
python3 -m modules.kernel_isa.src.isa_extractor \
  --from-co "$HSIM_IMAGE_CATALOG_DIR/co/flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co" \
  --cfg --loop-iters 7 --ctas 96 --waves 8 --htr-peer-attr \
  --out runs/flydsl_disp.htr

# L2b: 集合通信算法自动选型 + C++ packet 级评估（如 8x MI355X 16MB AllReduce）
python3 -m modules.kernel_isa.io_cli \
  --arch mi355x --gpus 8 --collective allreduce --bytes 16M \
  --algo autotune --objective latency --autotune-fidelity shortlist_packet \
  --fidelity packet --backend cpp --dcqcn --compute-us 120 --json

# L2b: IO analytic 模式 / verify / ASTRA-sim 3.0 导出 / M0+M5+M6 验证与 DSE 矩阵
python3 -m modules.kernel_isa.src.io_modeling_studio --action run --engine analytic --from-bundle runs/01_framework_bundle.json --config-json runs/io_study_overrides.json > runs/io_analytic.json
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine analytic --from-bundle runs/01_framework_bundle.json --config-json runs/io_study_overrides.json
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine analytic --from-bundle runs/01_framework_bundle.json --config-json runs/io_study_overrides.json > runs/io_astrasim3.json
python3 tools/io_suite.py validate
python3 tools/io_suite.py dse

# L1: 内置合成基准（stream / chase / tlb / lds / io / xgmi）& Python fabric 封装
./modules/microarch/heterosim_cpu --backend cpu --arch mi300x --fidelity cycle --bench xgmi
python3 -m modules.microarch.python.cli \
  --arch mi355x --trace runs/flydsl_disp.htr \
  --fabric-topology-arch mi355x --fabric-topology-gpus 8 --fabric-gpus-per-node 8 \
  --htr-memio-out runs/htr_memio.json \
  --compare-modes --analyze --out runs/l1_metrics.json --report-md runs/l1_report.md

# L4: PD 分离模式（Prefill 池 + Decode 池）
python3 -m orchestrator run \
  --preset full-fast --serving-mode cycle --model deepseek-r1 --gpu mi355x \
  --deployment-mode pd_disaggregated \
  --prefill-instances 4 --decode-instances 5 \
  --prefill-parallel ep8 --decode-parallel ep8 \
  --kv-transfer-mode layer_pipelined \
  --out-dir runs/orch_pd_mi355x

# L4: Open-loop 到达率压测（Poisson QPS）
python3 -m modules.serving.cli \
  --bundle runs/01_framework_bundle.json --mode cycle --oracle-mode fast \
  --workload-mode open-loop --qps 4.5 --isl 4096 --osl 512 --num-requests 120 \
  --out runs/l4_openloop.json

# L4: 稳态 fast 模式独立 CLI
python3 -m modules.serving.cli \
  --mode fast --oracle-mode fast --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --concurrencies 1 8 32 64 --isl 1024 --osl 1024 --out runs/dsr1_fast.json --analyze
```

#### 3.3 硬件标定、8 轴对齐验证与回归测试
```bash
# 1. 打印 B1-B7 Scale-Up IO 实测导入模板 / 校验并生成 calibration_io.json
python3 tools/calibrate_io.py --scaleup-template > runs/b1_b7_template.json
python3 tools/calibrate_io.py --validate-scaleup runs/b1_b7_template.json
python3 tools/calibrate_io.py --measurements runs/b1_b7_measured.json --arch mi300x --out runs/calibration_io_custom.json --dry-run

# 2. 从 rocprofv3 地址 trace 或 ATT code.json 拟合 VA 与 stall 标定参数
python3 tools/calibrate_io.py --fit-va path/to/addr_trace.csv
python3 tools/calibrate_io.py --parse-att path/to/code.json

# 3. 8 轴对齐回归套件（Axis 0-7）
# 3a. 快速回归（~22s，analytic）
python3 -m orchestrator benchmark --kernel-mode fast --serving-mode cycle --out-dir runs/align_analytic
# 3b. 真实 .co 指令级标定回归
python3 -m orchestrator benchmark --kernel-mode cycle --microarch-mode fast --serving-mode cycle --out-dir runs/align_real
# 3c. 只跑指定轴（未选中的轴输出 SKIPPED，不会误标 PASS）
python3 modules/serving/src/alignment_suite.py --mode analytic --axes 0,3,4 --out-dir runs/align_subset

# 4. 代码级单元测试与 C++ 回归
python3 -m unittest discover -s modules/kernel_isa/tests -p "test_*.py"
python3 -m unittest discover -s modules/framework_graph/tests -p "test_*.py"
python3 -m unittest discover -s modules/serving/tests -p "test_*.py"
python3 -m unittest discover -s orchestrator/tests -p "test_*.py"
bash regress.sh
```
- **8 轴门控含义**：`ALL PASS`（仅当 8 轴全选且全部 `accuracy_ok=True`）、`FAIL`（存在超阈值的轴，详见本文档 §7.3）、`SMOKE`（用了 `--fast-axis2` 截断）、`SKIPPED AXES`（未全选）。

---

### 4. 核心指标解读速查表（看什么、怎么判异常）

| 所属层 | 指标字段 | 物理意义 | 健康 / 合理信号 | 异常信号与常见根因 |
|---|---|---|---|---|
| **L3** | `kv_blocks` / `hbm_budget` | 可用 KV 块数与显存余量 | 符合 `TP/DP/EP` 切分与 `gpu_mem_utilization` | 异常偏小/为 0：误用了 TP1 或未开 EP 切分 |
| **L2** | `launch_resolution` | `loop_iters`/`ctas`/`waves_per_cta` 实际来源 | 来自上游调优表 / L3 bundle / ELF | 全部是 `default`：检查是否漏传 `--from-bundle` 或未设 `HSIM_IMAGE_CATALOG_DIR` |
| **L2** | `comm_ir.validation.unresolved_count` | 未归属 local/peer 的全局访存数 | **`0`** | `>0`：缺 DWARF（`-g`）或使用了未知 SRD 寻址模式 |
| **L2** | `loop_diagnostics.nested_aux_capped_loops` | 被封顶防止 `2^d` 爆炸的嵌套回边数 | 大核（>200 BB）>0 且耗时 <2s | 若为 0 且卡死 >30s：回边判定或前向环异常 |
| **L2** | `match_tier` (`KernelStore`) | `.co` 二进制匹配精度 | `exact_co`（至少关键算子） | `index_only` / `missing_co`：未设置 `HSIM_IMAGE_CATALOG_DIR`，或提取时未传 `--from-bundle`/`--model` |
| **L1** | `stalls.vmcnt` / `stalls.barrier` / `stalls.mshr` | 访存等待 / 同步等待 / MSHR 队列满 | 通信核以 `vmcnt` + `barrier` 为主；计算核以 `pipe`/`dep` 为主 | `barrier` 畸高：静态循环展开失衡或 `nop2p` 多阶段同步 |
| **L1** | `ipc` / `l2_hit` / `hbm` | 指令吞吐与片上缓存命中 | 符合算子特征（copy/comm IPC 低、GEMM 高） | `l1_hit==0` 且 `mshr` 极高：检查 trace 地址步长或 cache modifier (`nt`/`sc1`) |
| **IO** | `exposed_comm_us` / `overlap_ratio_pct` | 暴露在关键路径的通信与重叠率 | 大 batch prefill 重叠率 60%–85% | `overlap=0%`：检查是否误关 `--no-multi-stream-overlap` 或走了串行模式 |
| **IO** | `wait_flag_spin` / `wait_release_ack` | 自旋等待与写回释放栅栏开销 | 热点倾斜越高 `wait_flag_spin` 越大；write-through 显著降低 `wait_release_ack` | `deadlock_detected=true` 或 `wait_match_rate_pct < 100%` |
| **IO** | `remote_lat` P50/P99/Max & `dispersion` | 跨卡/跨 IOD 尾延迟离散度 | MI300X 4-IOD 离散度 > MI355X 2-IOD > Switch | 极端 P99 尖峰：hot_experts 未开 EPLB 或低位哈希撞同一 IOD |
| **L4** | `TTFT` / `TPOT` / `Interactivity` / `Tot tok/s` | 真实推理服务 SLA 与吞吐 | 随并发单调变大后吞吐饱和 | 与实测差 >25%：见 §6.5 偏差分析逐层排查 |

---

### 5. 与真实硬件运行的偏差来源与调参清单

**基本原则：在未导入目标集群真实 B1–B7 与 `calibration.json` 之前，所有仿真结果仅代表 `uncalibrated_estimate`（用于相对加速比、瓶颈排序与方案方向性验证），不能直接承诺真机绝对微秒精度。**

| 偏差来源 | 具体表现 | 影响层 | 排查 / 调整文件 |
|---|---|---|---|
| **1. `fast` (analytic) vs `cycle` (真实 `.co`)** | `fast` 模式用 roofline/解析公式估算，往往忽略指令发射、waitcnt 排水与 VGPR occupancy 限制，绝对延迟常偏乐观 | L2 / L4 | 精度对比务必走主线 `--preset full-cycle` / `--kernel-mode cycle`；缓存检查 `runs/kernel_cache_*.json` |
| **2. 静态 CFG `loop_iters` 与分支概率** | 静态 `.co` 没有真实运行时的 `token_num` / `hidden_dim` 分支结果，默认 `branch_prob=0.25`，嵌套回边已封顶 `×1`；**不能把 L1 `wall_us` 直接等价为真机 kernel 耗时** | L1 / L2 | 依据 `launch_resolution` 核对或手动 `--loop-iters` 覆盖；动态分支需喂 `--rocprofv3` ATT `code.json` 或 `--addr-trace` |
| **3. 单卡 L1 vs 多卡真实 xGMI 互联** | `cfg_inspector --run-l1-sim` 默认 `gpus=1`，**不包含跨卡 xGMI RTT、链路争用与远程原子排队** | L1 | 评估多卡通信必须走 `io_modeling_studio --engine microarch` 或 `heterosim_cpu --fabric-topology` |
| **4. `fast` 模式 `waves_per_cu=8` vs `cycle`/`-hf` 模式 `32`** | `heterosim_cpu` 在 `-hf` / `cycle` 模式下单 CU 槽位为 `32`（`cfg_inspector` 与 `microscope.py` 在 `cycle` 模式或 `waves_per_cta > 8` 时会自动映射至 `-hf`）；仅 `fast` 模式限制为 `8` | L1 | 高 wave 通信核（`wpb=10/16`）请优先使用主线 `--fidelity cycle` |
| **5. 未校准的 IO / NUNA / SDMA 参数** | 默认 `hop_cyc=60`、`sdma_doorbell=1800`、`base_fabric_rtt_us` 为公开资料与文献初值，不同 BIOS/固件/驱动版本会有差异 | IO | 用 `tools/calibrate_io.py` 导入目标机 B1–B7 实测生成 `calibration_io.json`；配置位于 `modules/microarch/config/calibration_io.json` |
| **6. Host / HIP Graph / 调度开销** | `full_decode_only` / `piecewise` 分桶填充与 Python CPU 发射间隙在低 batch decode 时占比极高（20–40%） | L4 | 检查 `modules/framework_graph/src/adapter.py` 中 `FRAMEWORK_PROFILES` 的 `host_prep_base_us`、`host_prep_per_seq_us`、`host_hip_graph_us_per_kernel`、`host_eager_us_per_kernel`；可传 `--rocprofv3-cal` 校准 |
| **7. MoE 路由倾斜与 EPLB 假设** | 实测流量常有 4 个热点专家吃 60–80% token；误用 `uniform` 会大幅低估 incast 尾延迟和 MegaMoE 融合收益 | IO / L4 | 在 `IoStudyConfig` 显式设 `routing_dist="hot_experts"` 或 `"zipf"` 与 `eplb_enabled` |
| **8. 特定实现口径与跨代调优表混用** | 例：FlyDSL `combine_bf16_fp8bw` 强制 `skip_stage1=True`（Stage 1 融在 GEMM2 epilogue），不可与独立完整版 MORI combine 直接比指令数；FlyDSL 调优表目前仅含 `gfx950` 而无 `gfx942` 实测值 | L2 / IO | 做 A/B 对比前先确认两边阶段边界与调优表 `gpu_arch` 一致 |
| **9. 校准 JSON 静默偏置或 ground-truth 混入** | 调试新镜像时若不传 `include_io_ground_truth=False`，`load_host_launch_specs` 会合并仓内旧镜像快照 | 全层 | 验证新镜像先用 `include_io_ground_truth=False` 和 `--no-cal` 对照基线 |

**偏差排查固定顺序（切忌直接改端到端总系数）**：
1. 先跑 `io_modeling_studio --action verify` + `orchestrator benchmark --axes 0` 确认物理自检与配置解析零错误；
2. 确认用的是主线真实 `.co` (`kernel_mode=cycle`) 且 `match_tier=exact_co`、`unresolved_count=0`；
3. 核对 Launch 几何（`ctas`/`warps`/`loop_iters`/`split_k`/`block_m`）的 `source` 是否来自上游真实调优表 / bundle；
4. 用 L1 单核对标 `rocprofv3` kernel duration → 再对标通信 RTT/带宽（`calibration_io.json`）→ 最后调 L4 `host_prep_*` / Graph / 抢占策略。

---
---

## 7. IO 真机标定手册与 8 轴对齐调参指南

### 7.1 `calibration_io.json` 标定流程与 Provenance 规则

仓库默认 `modules/microarch/config/calibration_io.json` 中全部参数均标记为 `status: "uncalibrated_estimate"`（仅用于相对加速比、瓶颈排序与趋势验证）。只有真实硬件微基准测量结果才允许写入 `status: "microbenchmark"` 并附 `host` / `measured_at` / `commands`。

**关键测量项**：`sdf_bandwidth_gbps`、`pcie_gbps` / `pcie_wire_eff`、`nic_raw_gbs` / `nic_wire_eff`、`nic_hop_lat_us`、`switch_lat_us`、`xgmi_wire_eff`、`coherence.{dir_lookup_lat_us,inval_lat_us,snoop_lat_us,dirty_recall_lat_us,atomic_local_lat_us,atomic_remote_lat_us}`、`energy.pj_per_byte.<kind>` 与 `dcqcn.*`。

```bash
# 1) 生成通用测量模板 / B1–B7 Scale-Up IO 微基准模板
python3 tools/calibrate_io.py --template --template-arch mi355x > meas_mi355x.json
python3 tools/calibrate_io.py --scaleup-template --arch mi355x > scaleup_b1_b7.json

# 2) 真机运行 STREAM / rocm-bandwidth-test / PCIe copy / ib_write_bw / ib_write_lat / 一致性原子微基准后回填并导入
python3 tools/calibrate_io.py --measurements meas_mi355x.json --dry-run
python3 tools/calibrate_io.py --base modules/microarch/config/calibration_io.json \
  --measurements meas_mi355x.json --out modules/microarch/config/calibration_io_mi355x_measured.json

# 3) Scale-Up B1–B7 校验、VA 拟合、ATT 解析与 Axis 2/7 IO 回归代理
python3 tools/calibrate_io.py --validate-scaleup scaleup_b1_b7.json
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_coalesced.csv
python3 tools/calibrate_io.py --parse-att modules/kernel_isa/assets/sample_rocprofv3/real_rcv_att/code.json
python3 tools/calibrate_io.py --regress-axis2-axis7 --io-cal-file modules/microarch/config/calibration_io_mi355x_measured.json

# 4) 统一 IO 验证与 DSE 套件（生成 modules/kernel_isa/config/io_validation_and_dse.json 与 runs/io_validation_and_dse.md）
python3 tools/io_suite.py all
```

> 跨节点 `GDA/NIC` 与 `CPU Proxy` 线程调度在 `io_calibration_interfaces.py` 中仅预留接口桩（`GdaNicTransportStub` / `CpuProxyEventSourceStub`），不在单机 L1 引擎内执行。

### 7.2 标准化实测基准库（`modules/framework_graph/assets/profiles/`）

| Profile 文件名 | 框架 / 硬件 | 模型与精度 |
| :--- | :--- | :--- |
| `inferencex_dsr1_mi300x_sglang_v0519.json` | SGLang v0.5.19 / 8× MI300X & MI355X (DP8+EP8) | DeepSeek-R1-0528 (FP8) |
| `vllm_mi300x_glm53_dp8ep8_v028.json` | vLLM v0.28.0 / 8× MI300X (DP8+EP8 vs TP=8) | GLM-5.3-FP8 (744B MoE+MLA+DSA) |
| `vllm_mi355x_quickreduce_v0202.json` | vLLM 0.20.2rc1 / 2× MI355X (TP=2) | Qwen3-235B / Qwen2.5-72B / Qwen3-32B 等 |
| `vllm_mi355x_dsr1_fp8_v0101.json` | vLLM 0.10.1 / 8× MI355X (TP=8 + QR INT4) | DeepSeek-R1 (FP8) |
| `vllm_mi355x_qwen3_235b_v0101.json` | vLLM 0.10.1 / 8× MI355X (TP=8, FULL_AND_PIECEWISE) | Qwen3-235B-A22B (BF16) |
| `sglang_mi350x_kimi_k25_v059.json` | SGLang v0.5.9 / 4× MI350X (TP=4) | Kimi-K2.5 (MoE + MLA) |
| `sglang_mi300x_dsv3_mtp_v050.json` | SGLang v0.5.0rc0 / 8× MI300X (TP=8 + NEXTN MTP) | DeepSeek-V3 + NextN |

### 7.3 框架参数 → 仿真器变量映射与 8 轴门控

| 框架 CLI / 环境变量 | Profile 字段 | 作用位置 | 建模效果 |
| :--- | :--- | :--- | :--- |
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE\|INT4\|INT3\|FP4` | `quick_reduce_quant` | `step_oracle.py::_sim_tp_allreduce()` | `ar_bytes >= 1 MB` 启用线缆压缩与 codec glue |
| `SGLANG_ROCM_FUSED_DECODE_MLA=0` | `fused_decode_mla` | `dryrun_tracer.py` / `step_oracle.py` | 强制 split-KV FP32 物化及两次 HBM glue |
| `--tensor-parallel-size` / `--enable-expert-parallel` | `parallel` | `adapter.py` / `step_oracle.py` | 权重/KV 切分与通信拓扑缩放 |
| DSA 参数 | `dsa_topk_tokens`, `dsa_indexer_bytes_per_tok` | `adapter.py` / `pd_disagg.py` / `step_oracle.py` | Decode 注意力长度封顶与 Indexer KV 预算 |
| `--block-size`, `--kv-cache-dtype`, `--mem-fraction-static` | `kv_block_size`, `kv_cache_dtype`, `gpu_mem_utilization` | `adapter.py` / `kv_cache.py` | 单 rank KV 块数、碎片与抢占触发点 |
| `--compilation-config` (`cudagraph_mode`, `custom_ops`) | `hip_graph_mode`, `disabled_custom_ops` | `step_oracle.py::eval_step()` | Full/Piecewise Graph 覆盖率与 launch 开销 |

| 对齐轴 | 校验对象 | 核心门控 |
| :--- | :--- | :--- |
| **Axis 0** | 全部 7 份实测 Profile | CLI/Env 解析项 `>= 3` 且 0 冲突 |
| **Axis 1** | DeepSeek-R1 8× MI300X/MI355X | 单调性 + Inter/Tot MAPE ≤ 25% + 逐点误差 ≤ 25% |
| **Axis 2** | GLM-5.3 DP8+EP8 vs TP=8（96K/32K & 8K/1K） | 长上下文拐点 + 符号一致 + 每点 \|仿真Δ−实测Δ\| ≤ 50pp（`--fast-axis2` 标记 `SMOKE`） |
| **Axis 3** | QuickReduce（2× MI355X TP=2） | `INT3 > INT4 > NONE` 且每点误差 ≤ 20% |
| **Axis 4** | DeepSeek-V3 NEXTN MTP | 3200/256 代理加速比落在 `[1.2x, 2.1x]` |
| **Axis 5** | Kimi-K2.5 TP=4 | `sim_scale > 1.5`、`unfused_penalty_pct > 0` 且 C1/扩展比误差 ≤ 35% |
| **Axis 6** | Llama-3.3-70B 稳态盲测 | `SteadyStateServingModel`：`trend_ok` 且 MAPE ≤ 20% |
| **Axis 7** | MI355X FP4/FP8、72 卡 PD 与 FlyDSL 盲测 | `trend_ok`、`fp4_fp8_mape_pct ≤ 20%` 且 \|PD 误差\| ≤ 35% |

> **调参顺序**（切勿凑端到端总系数）：整体偏快/偏慢 → 先确认是否用真实 `.co`（`kernel=cycle`）并核对 `host_prep_*` / `host_*_us_per_kernel`（或回灌 `rocprofv3` CSV）；QuickReduce 偏差 → 查 `quick_reduce_threshold_bytes`、`comp_ratio` 与 `codec_valu`；DP8+EP8 vs TP=8 拐点偏移 → 查 `moe_routing_model`/`moe_zipf_alpha`、`mori_overlap_mode` 与 `mori_quant`；MTP 偏差 → 查 `mtp_alpha`、`draft_kernels` 与 `spec_draft_graph_enabled`；高并发扩展比偏差 → 查 `fused_decode_mla` 与 `eplb_enabled`。

---

## 8. 全仓代码、工具与测试索引

| 路径 | 职责 | 对应测试 / 命令 |
| :--- | :--- | :--- |
| `contracts/{system,topology,oracle,schemas,serving_helpers,execution_disclosure}.py` | 跨层契约、物理拓扑、IO 标定与披露体系 | `make test-layers` |
| `modules/microarch/` | C++17/OpenMP 微架构/IO/Co-Sim/Fabric 引擎与 Python 桥（[文档](../modules/microarch/docs/README.md)） | `make heterosim_cpu check-invariance check-golden test-microarch` |
| `modules/kernel_isa/` | `.co` 反汇编、Oracle、Stage 4e 锁步、L2-io、Studio 与 KernelStore（[文档](../modules/kernel_isa/docs/README.md)） | `make test-kernel` |
| `modules/framework_graph/` | 镜像 AST/CLI/符号执行、HBM/KV 预算与 DAG（[文档](../modules/framework_graph/docs/README.md)） | `make test-framework` |
| `modules/serving/` | DES/稳态服务仿真、PD 分离与 Axis 0–7（[文档](../modules/serving/docs/README.md)） | `make test-serving` |
| `orchestrator/` | 端到端编排、`compare`、`benchmark`、`inspect` 与 Microscope | `make test-orchestrator` |
| `tools/calibrate_io.py` | 微基准导入、`--scaleup-template`、`--validate-scaleup`、`--fit-va`、`--parse-att`、`--regress-axis2-axis7` | `python3 tools/calibrate_io.py --help` |
| `tools/io_suite.py` | 统一 IO 验证与 DSE 套件（输出 `modules/kernel_isa/config/io_validation_and_dse.json` 与 `runs/io_validation_and_dse.md`） | `python3 tools/io_suite.py all` |
| `tools/dryrun_pack.py` | 无 GPU 框架 Profile、执行图与全执行路径 ISA 采集包 | `python3 tools/dryrun_pack.py --help` |
| `tools/hsim_image_ingest.py` / `tools/ingest_adapters.py` | 零依赖 Tier-1 `image-ingest` / Tier-2 `model-bind` 与跨框架适配 | `test_image_catalog_v2_p0.py` |
| `tools/safe_catalog_unpack.py` | 离线 Catalog 安全白名单解包与校验 | `test_kernel_store.py` |
| `tools/benchmark_e2e_accuracy_speed.py` | 端到端精度与速度基准脚本 | — |
| `server.ts` & `src/` | Web 工作台后端 API、前端可视化与 `computeProgressEta()` | `make test-frontend`（`npm run lint && npm test && npm run build`） |

---

## 9. 8-GPU Full-Cycle 逐层核查清单、消融基线、披露体系与路线图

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
| **L2 核函数与绑定** | `.htr` ↔ `.htrb` v2 无损往返与 mmap | `modules/microarch/src/hsim_trace.h`, `modules/microarch/python/htrb_codec.py` | `HtrbV2Header` 64 B、池段 64 B 对齐；仅支持 `.htrb` v2，`.htr == v2_mmap == v2_read` 在 `cycles`/`insts`/L1/L2/IC/HBM 上 0 差异（v1 已移除并拒绝加载） | 运行 `modules/microarch/tests/test_htrb_v2_and_sdma_det.py` |
| **L2 核函数与绑定** | 访存模式、`ADDRTABLE` 与多流锁步 | `modules/kernel_isa/src/isa_extractor.py`, `modules/kernel_isa/src/lockstep_layer.py`, `modules/kernel_isa/src/io_oracle_mixin.py` | `pattern=coalesced/strided/gather(K)/broadcast` 呈现单调时延差异；8 卡多流锁步 `ev_timeouts == 0` 且 4 域 `REGION` 完整 | 运行 `test_mem_pattern_and_addrtable.py` 与 `test_lockstep_layer.py` |
| **L2 核函数与绑定** | Batch RPC 状态隔离与持久缓存 | `modules/microarch/src/main.cpp`, `modules/microarch/python/runner.py`, `modules/kernel_isa/src/persistent_cache.py` | Batch 内非法子任务仅该槽位 `rc=2` 不污染其余任务；SQLite WAL 命中与冷跑逐指标 0 差异（仅剥离 `host <T> ms`） | 运行 `test_server_and_htrb_accel.py` 及 `benchmark_e2e_accuracy_speed.py` B2/B5 |
| **L1 数据面** | 窗口不变性与多线程 Bit-Exact | `modules/microarch/src/hsim_backend.h`, `modules/microarch/src/hsim_model.h`, `modules/microarch/src/main.cpp` | 跨窗口（`1/37/265`）、跨线程（`1/4`/auto）、`--backend-serial` 与 `--sym 0/1` 输出逐字符恒等 | 运行 `make check-invariance`、`make check-golden`、`test_z2_z3_bit_exact.py` |
| **L1 数据面** | 阶段时序单调性与反双计费 | `modules/microarch/src/hsim_backend.h`, `modules/microarch/src/hsim_fabric.h`, `modules/microarch/src/hsim_core.h` | `heterosim_cpu_chk` 零 `ORDER VIOLATION`（退出码 `4`）；`DOM_HOST` 不重复提交 Fabric；双模型保留 `nuna_total_pen` | 运行 `make check-order`、`test_io_enhancements.py`、`test_io_modeling_studio.py` |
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
| **R7 `.htrb` v2 校验** | `size_htr=18762B`, `v2=31344B`; `.htr == v2_mmap == v2_read`（v1 已删除并拒绝加载） | 64 B 对齐 `mmap` 零拷贝，单测全过 |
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
| `l2.lockstep.pure_compute_single_gpu_collapse` | L2 | `approximation` | `info` | `uncertain` | 纯计算层（无通信算子）在 Stage 4e 塌缩为 1-GPU 精确仿真以消除无效多卡冗余 |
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

---

### 9.4 当前仿真器的系统性不足与下一步改进路线图

#### 10.1 全栈系统性不足全景表

| 类别 | 具体不足 | 涉及层级/源码位置 | 量化症状或现实影响 |
| :--- | :--- | :--- | :--- |
| **物理边界** | 动态 MoE 路由偏斜、KV 块碎片/Prefix-Cache 命中率、瞬态 SMU 热降频与多租户背景网络流量无法由静态容器镜像恢复 | L4 / L1（`contracts/execution_disclosure.py`, `hsim_calibration.h`, `hsim_fabric.h`） | `alignment_report.md` 中 Axis 2 短上下文（8K/1K）仿真 `+22.9%` 与实测 `-26.0%` **符号反转**；极端突发尾延迟偏乐观 |
| **静态估计项** | 全部默认延迟拆分、xGMI 搭便车字节、FR-FCFS 水位与 `calibration_io.json` 均为 `uncalibrated_estimate`；`sdma_bw_gbs=0` 时粗略取本地 HBM 25% | L1 / L2（`hsim_calibration.h`, `modules/microarch/config/calibration_io.json`, `hsim_core.h`） | Axis 1 MI355X C=44 单点误差 **`-33.5%`**；Axis 7 FlyDSL TTFT 降幅 `86.9%` vs 实测 `65.0%`；只保证相对趋势，不承诺真机绝对微秒精度 |
| **工具链依赖** | 完整 `image_catalog v2`（含 `.co` `.note`/DWARF 与 67 桶捕获）强依赖源镜像/源码包（如 `sglang-rocm` + `full_src.tar.gz`）；运行态 JIT 特化与闭源 NIC/Switch 固件态缺失 | L3 / L2（`tools/hsim_image_ingest.py`, `modules/kernel_isa/src/hsaco_meta.py`） | 预编译 `.co` 无 `.debug_*` 段，只能拿元数据；Axis 3 缺少 `deepseek-v4-flash`/`minimax-m2.5` 内置规格（覆盖 3/5）；Cross-node RDMA 缺少真机 `perftest` 与 Switch 配置 |
| **软件实现妥协** | (1) `FabricFeedbackBackend::mu_` 粗锁 + `unordered_map` 与 `65536` 样本上限；(2) `TopologyFabric` 与 `hsim_io_engine.h` 双轨实现（QCN 3 状态与 PFC 死锁检测未同步到在线 Fabric）；(3) `step_oracle.py` 预查询构造 15 键字典+双闭包耗 `~9.3 us/call`；(4) `xgmi_rsp` 复用 `xgmi_req.next_subtick` | L1 / L4（`hsim_backend.h`, `hsim_fabric.h`, `hsim_io_engine.h`, `step_oracle.py`） | `C=4096` 热态下 M3 代理端到端墙钟 `0.95x`（未能反超基线）；极端多卡并发下采样时间桶截断 P99；强 incast 时在线与离线 IO 引擎拥塞结论易分叉 |
| **跨生态缺口** | 虽已预留 `gpu_backend="cuda"` 资产保留契约，但 L1 `hsim_model.h`/`hsim_arch.h` 仍深植 CDNA3/CDNA4（Wave64/MFMA/MALL/xGMI3）；NVIDIA Hopper/Blackwell（Warp32/WGMMA/NVLink/NVSwitch/TMA）与 vLLM V1 完整符号多流提取尚未闭环 | 全栈（`hsim_arch.h`, `modules/framework_graph/src/symbolic_tracer.py`, `modules/kernel_isa/src/kernel_store.py`） | 跨框架（vLLM/TensorRT-LLM）与跨卡厂（NVIDIA/AMD 混训或对比）尚无法做到与 SGLang+CDNA 同等的 cycle-exact 覆盖 |

---

#### 10.2 分优先级改进路线图（P0 → P1 → P2）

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
