# HeteroSim-GPU 模块化总体架构文档

> 版本说明：代码仓库当前发行版为 `VERSION` (`2.9`)，跨层 JSON 契约 Schema 版本为 `contracts.SCHEMA_VERSION` (`3.0`)。

## 1. 四层技术栈总览

HeteroSim-GPU 按物理与软件边界重构为 **4 个完全解耦的技术栈模块**、**1 个共享数据契约层（`contracts/`）** 与 **1 个顶层总体调度框架（`orchestrator/`）**：

```mermaid
flowchart TD
    ORCH["orchestrator/ 总体调度框架\n单模块 cycle/fast 模式配置 | 产物持久化 | 跨模式对比 | 8轴对齐(Axis 0-7)"]

    L3["Layer 3: modules/framework_graph\n推理框架 AST/CLI 提取 | HBM/KV 预算 | 计算图 DAG"]
    L2["Layer 2: modules/kernel_isa\n.co 收集/反汇编 | 算子成本 Oracle | xGMI3 通信"]
    L1["Layer 1: modules/microarch\nCDNA3/4 C++/CUDA 微架构与 8-GPU 互联引擎"]
    L4["Layer 4: modules/serving\n单节点服务调度 | KV 块池 | DES & 稳态服务仿真"]

    ORCH --> L3 & L2 & L1 & L4
    L3 -- "FrameworkBundle (JSON) -> GPU/拓扑装配" --> L2
    L3 -- "FrameworkBundle (JSON)" --> L4
    L2 -- "TraceJob (.htr) -> MicroarchMetrics" --> L1
    L2 -- "OperatorOracle (实时回调) / KernelCostReport (独立分析)" --> L4
    L4 -- "ServingMetricsReport (JSON)" --> ORCH
```

---

## 2. 各层模块与文档索引

| 层级 | 模块目录 | 核心语言 | `cycle` 模式（严格机理） | `fast` 模式（实测对齐/快速） | 设计文档 | 使用文档 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Layer 1** | `modules/microarch/` | C++17 / CUDA / Python | `--fidelity cycle`（VGPR 4-Bank / SIMT / FR-FCFS） | `--fidelity fast` + `modules/microarch/config/calibration.json` 实测微基准标定 | [DESIGN.md](../modules/microarch/docs/DESIGN.md) | [USAGE.md](../modules/microarch/docs/USAGE.md) |
| **Layer 2** | `modules/kernel_isa/` | Python + AMDGPU `.co` | 真实 `.co` CFG 反汇编 + 两点差分调用 Layer 1 | 校准 Roofline + QuickReduce/MoRI 解析模型 | [DESIGN.md](../modules/kernel_isa/docs/DESIGN.md) | [USAGE.md](../modules/kernel_isa/docs/USAGE.md) |
| **Layer 3** | `modules/framework_graph/` | Python | Docker/rootfs AST 提取 + 严格 CLI 解析 + Dry-Run/Trace | 标准化实测 Profile + HF Config 规则合成 DAG | [DESIGN.md](../modules/framework_graph/docs/DESIGN.md) | [USAGE.md](../modules/framework_graph/docs/USAGE.md) |
| **Layer 4** | `modules/serving/` | Python | `SingleNodeServingDES` 事件驱动离散事件仿真 | `SteadyStateServingModel` 稳态平均场快速模型 | [DESIGN.md](../modules/serving/docs/DESIGN.md) | [USAGE.md](../modules/serving/docs/USAGE.md) |
| **Top** | `orchestrator/` | Python | 任意单模块混合模式编排、跨模式对比与 8 轴对齐基准（Axis 0–7） | — | 本文档 | [ORCHESTRATOR_USAGE.md](ORCHESTRATOR_USAGE.md) |

---

## 3. 模块解耦与独立 Code Review 原则

1. **严格单向无环依赖**：
   - `contracts/`：零模块依赖，定义全部跨层 dataclass 与 `OperatorOracle` Protocol。
   - `modules/microarch/`：零依赖其他模块。
   - `modules/kernel_isa/`：仅在 `cycle` 模式下调用 `microarch` 可执行文件，`fast` 模式完全自包含。
   - `modules/framework_graph/`：零依赖 `microarch` / `serving`。
   - `modules/serving/`：通过 `OperatorOracle` 协议解耦算子耗时来源，可通过离线 `FrameworkBundle` JSON 独立运行。
2. **每层可独立运行与分析**：每个模块提供 `cli.py` + `analyzer.py` + `tests/test_<module>.py`，支持一键生成自身 JSON 产物、Markdown 诊断报告及 `cycle` vs `fast` 模式偏差分析。
3. **向后兼容**：根目录 `Makefile` 与 `tools/*.py` 均保留兼容入口/薄转发层；原微架构标定配置与回归脚本分别归档于 `modules/microarch/config/calibration.json` 与 `modules/microarch/tests/regress.sh`（通过根目录 `Makefile` 统一代理调用）。
4. **构建产物不入库**：`heterosim_cpu` / `heterosim_cpu_chk` / `heterosim_gpu` 等编译产物不提交到 Git（已列入 `.gitignore`）。首次运行真实 `.co` 或 cycle 路径前，请在 Linux/WSL 下执行 `make cpu`（等价 `make -C modules/microarch heterosim_cpu`）在本地生成；发布用二进制应通过 CI 构建产物或 GitHub Releases 附件分发，避免仓库内预编译二进制与源码不同步。

---

## 4. L1/L2 Compute / IO 拆分与网络仿真（P0–P3）

Layer 1 与 Layer 2 已在保持既有 C++ 周期级引擎与标量 `OperatorOracle` 兼容的前提下，按 **Die 边界** 拆出计算与 IO 子模块，并共享 `contracts/system.py`（`SystemTopology`、`ComputeTrace`、`MemRequestStream`、`FabricMessageStream`、`IoPerfReport`）与 `contracts/topology.py`（MI300X/MI325X/MI350X/MI355X 物理 arch pack）：

- **L1-compute**（`modules/microarch/python/compute.py`）：按 Die 评估 `ComputeTrace`；原 C++ `heterosim_cpu`/`runner.py` 继续负责逐 kernel 周期级仿真。
- **L1-memio**（`modules/microarch/python/memio.py`）：per-XCD L2 slice、per-IOD HBM 通道、XCD↔IOD SDF、PCIe、xGMI3、RDMA leaf/spine 网络；支持 `flow` 与 `packet` 两档保真度，输出链路利用率/排队/credit/ECN/PFC 与 Die 流量明细。
- **L2-compute**：既有 `fast_oracle.py` / `cycle_oracle.py` / `isa_extractor.py` / `operator_engine.py`。
- **L2-io**（`modules/kernel_isa/src/l2_io/`）：AllReduce / AllToAll / AllGather / ReduceScatter / PD KV 传输的算法与 phase 规划，驱动 L1-memio 输出 `IoPerfReport`；`CalibratedAnalyticCache.run_system_comm()` 提供集成入口，独立 CLI 为 `python3 -m modules.kernel_isa.io_cli`。

详细设计、参数来源、验证结果与已知限制见 [IO_NETWORK_DESIGN.md](IO_NETWORK_DESIGN.md)。

## 5. 第二轮 IO 能力增强（2026-12-16）

在 P0–P3 拆分基础上补齐 5 项能力：

- **C++ IO trace 引擎**：`modules/microarch/src/hsim_io_engine.h` + `heterosim_cpu --io-stream`，消费契约解析后的 routed flow，执行 flow/packet/credit/ECN/PFC/DCQCN 并输出链路与流级结果；Python `simulate_memio(..., backend="cpp"|"auto")` 可无缝切换。
- **一致性与远端原子**：`MemRequest` 新增 `coherence/line_bytes/atomic_op`；memio 实现 `directory` / `snoop` 目录与失效/脏召回/远端原子 RMW 计费，默认 `none` 保持兼容。
- **集合算法细化**：AllReduce 支持 ring/tree/RHD 逐步 phase；多节点 hierarchical 使用真实跨节点 RHD（非 2 的幂回退 ring step）；新增 SHARP 类 leaf/spine 网内归约；多 rail 大 RDMA 消息按 rail 条带化。
- **DCQCN**：packet 档 ECN→CNP→发送端降速/降窗与加性恢复、packet pacing，输出 `rate_reductions/cnp_received/avg_rate_drop_pct` 等指标。
- **IO 标定**：新增 `modules/microarch/config/calibration_io.json`，带字段级 `provenance`（source/unit/status）与 SHA-256；`build_system_topology` / `L2IoEngine` / `io_cli` 支持 `io_cal_path` 与 `no_io_cal`。

详细说明见 [IO_NETWORK_DESIGN.md](IO_NETWORK_DESIGN.md)。

## 6. 第三轮深化（2026-12-16）

- **联合 co-sim**：`modules/microarch/python/cosim.py` + `modules/microarch/src/hsim_cosim.h`（`heterosim_cpu --cosim-stream`）把周期换算的 compute task 与 fabric flow 放在同一事件时间轴，支持任务起止释放通信、任务/flow 依赖与精确 overlap/exposed/串行加速比统计。
- **一致性协议**：`mesi`/`moesi` 显式状态机、目录分片/容量溢出回退、多级 probe filter、原子内存序/fence/行级竞争/CAS 回滚；大块请求按 `coherence_pipeline_width` 折算。
- **集合与网络**：`algo="autotune"`/`--autotune` 运行时选优；SHARP 虚拟 `switch_reduce` 归约单元（吞吐/缓冲/多 slot 争用）；`set_link_failures()` + 自适应 rail 负载选择与故障回退。
- **DCQCN/PFC**：概率 ECN、动态 α、CNP 抑制、PFC pause 帧与 watchdog。
- **标定工作流**：`tools/calibrate_io.py` + `docs/IO_CALIBRATION_RUNBOOK.md`，把硬件微基准导入 `calibration_io.json` 并更新 provenance 为 `microbenchmark`。

## 7. 第四轮深化（2026-12-16）

- **Cycle 级联合与 Fabric 反馈**：`hsim_backend.h` 新增 `SharedCycleClock` + `CycleFabric` + `FabricFeedbackBackend`（`--fabric-feedback`），远程内存请求延迟直接反馈至 kernel scoreboard；`cosim.py`/`hsim_cosim.h` 支持 `clock="cycle"`、`wait_flows`/`load_issue_us` scoreboard 停顿及 `fabric_fidelity="packet"` 固定点迭代反馈。
- **一致性完整性**：有界目录硬件队列与背压、L0 region + L1 line 多级 Probe Filter、SC/TSO/RCpc 内存一致性模型与观测违例检查。
- **多目标 Autotune 与缓存**：`L2IoEngine.evaluate()` / `io_cli.py` 支持 `objective="latency"|"throughput"|"tail"|"energy"|"balanced"`、`autotune_fidelity="flow"|"packet"|"shortlist_packet"`、三维 Pareto 前沿与持久化缓存；`tools/calibrate_io.py` 新增 `--sharp-template` 与 `energy.pj_per_byte.<kind>` 标定。
- **QCN/PFC/共享缓冲**：QCN 状态机（active / fast_recovery / hyper_increase）、PFC 8 优先级隔离与 wait-for 环死锁检测、交换机共享缓冲池与 XOFF/XON 触发（Python/C++ 对拍一致）。

详细设计/数据见 [IO_NETWORK_DESIGN.md](IO_NETWORK_DESIGN.md) 与 [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md)。

## 8. 算子供给链与后端分发（ATOM / TileLang / ROCm 底层库）

- Layer 2 新增 `modules/kernel_isa/src/op_catalog.py` + `assets/operator_catalog.json`：覆盖 SGLang-ATOM 插件分发（aiter/mori/rccl + 优化 HIP/Triton 补位）、TileLang 自定义 AMD Wave64/LDS kernel、hipBLASLt / FlashAttention-ROCm / Triton-AMD / PyTorch 兜底链，并新增 activation/norm/rope/kv_cache/quant/dequant/dsa_indexer/sampling/moe_align/embedding 等算子。
- Layer 2 fast/cycle 双模式新增 `run_operator()`：fast 用后端 traits 修正 Roofline/Wave/DVFS 模型；cycle 按算子工作负载与后端特性合成 `.htr` 并在 Layer 1 执行；`OperatorOracle` 协议已同步。
- Layer 3 从镜像/rootfs/环境变量提取 `use_atom/use_tilelang/tilelang_kernels/prefer_tilelang_roles/operator_backends` 等开关；Layer 4 `HeteroSimStepOracle` 按 profile 解析逐算子后端并写入执行元数据，未显式覆盖时保持既有 AITER/MORI 中性结果。

## 9. 自定义硬件覆写与 UI 跨层诊断探针

- **自定义硬件与互联覆写**：Web 工作台（`server.ts`）在用户自定义 GPU 微架构或 IO 互联参数（或选择非原生 CDNA 预设）时，生成 `00_custom_hw_spec.json`（`HSIM_CUSTOM_HW_JSON`，含 `"gpu"` 与 `"io"` 字段）及基于 `calibration_io.json` 合并的 `00_custom_io_cal.json`（`HSIM_IO_CAL_FILE`），分别被 Layer 3 `adapter.py`（HBM 容量）、Layer 2 `fast_oracle.py`（算力/带宽/互联/CU 上限）与 `contracts/topology.py`（L2-io/L1-memio 链路参数）消费；未修改原生预设时不注入覆写，保持与 CLI 校准结果完全一致。
- **跨层诊断探针**：`modules/kernel_isa/src/layer_probe.py` 是面向 Web UI 的诊断分析工具（非核心仿真依赖链路），消费 L3 `FrameworkBundle`，调用 L2 `OperatorOracle`、L4 `HeteroSimStepOracle` 与（当 `--l2-mode cycle` 时）L1 `MicroarchRunner` 采样，输出 L2 逐算子 Roofline 分解与 L1 微架构遥测摘要。

---

## 10. Scale-Up 指令级 IO 增强（v0.2，2026-12-21）

面向单机 Scale-Up 域（CDNA3 4-IOD MI300X、CDNA4 2-IOD MI355X、单跳 NVLink-class Switch）完成了指令级通信与计算融合增强（未导入真机 B1–B7 实测值前，默认硬件参数均为 `uncalibrated_estimate`，结论仅用于相对趋势对比）：

- **契约与拓扑**：`contracts/topology.py` 新增 `build_scaleup_switch_topology()`，与 xGMI Mesh 共用同一 `SystemTopology` / `TopologyFabric` 图。
- **Layer 1 C++ 微架构引擎（`modules/microarch/`）**：因果信号投递（`ST ... signal=`）、显式 `OP_FENCE`（含脏 L2 回写刷出）、`OP_CLAIM_TICKET` / `OP_CLAIM_TILE`（`--routing-plan`）、多引擎 4 阶段 SDMA（`ctrl/sched/copy/sync` + `OP_SDMA_POLL` / `OP_SDMA_BCST` / `OP_SDMA_ATOMIC`）、QoS VC 隔离（`--qos-vc-isolation`）、NUNA 多 IOD 路由（`--nuna-iods` / `--nuna-port-hash` / `--nuna-nps` / `--nuna-hop-cyc`）、远端延迟分布（`--remote-lat-stats`）与极端自检开关（`--zero-io-limit` / `--force-peer-local`）。
- **Layer 2 提取与联合仿真（`modules/kernel_isa/`）**：
  - `hsaco_meta.py` / `comm_ir.py` / `cfg_inspector.py`：纯 Python HSACO `NT_AMDGPU_METADATA` kernarg 提取与置信度标注；
  - `mori_megamoe_extractor.py` + `config/extracted_image_profiles.json`：离线缓存 AITER FlyDSL MI355X EP8 调优表（41D/45C）与 S2 模型层模板；
  - `dwarf_comm_extractor.py` + `config/extracted_real_comm_ir.json`：真实 AITER `all_reduce.co`（763 条 ISA）与 MORI EPv2 `-g` 解包 DWARF 内联锚点（8 锚点，100% 一致）及 `.htr` 下沉；
  - `comm_htr_builder.py` & `io_modeling_studio.py`：支持 `analytic|microarch` 双引擎、10 项真实 C++ 验证、`sdma_4stage_bench` 真实交叉曲线、`nuna_b1_bench` 端到端依赖链、`dual_batch_overlap`、动态缩放的 `aiter_megamoe_fused` / `mori_ep_staged` 与真实 `microarch` Perfetto/ASTRA-sim 3.0 导出；
  - `io_calibration_interfaces.py`：S4 VA 轨迹拟合、ATT `code.json` 解析、B1–B7 微基准 Schema 与溯源校验、GDA/NIC 与 CPU Proxy 占位桩及 RTL 对比导出。
- **Web API/UI**：`server.ts` 扩展 `/api/io-modeling/{run,verify,perfetto}` 透传 `--engine` 并新增 `/api/io-modeling/astrasim3` 与 `/api/io-modeling/m0-inventory`；`IoModelingView.tsx` 接入引擎切换与实时 C++ 遥测面板。

---

## 11. 全仓模块、工具脚本与文档完整映射表

| 代码路径 | 职责摘要 | 对应文档 | 对应测试 / 报告 |
| :--- | :--- | :--- | :--- |
| `contracts/{system,topology,oracle,schemas,serving_helpers}.py` | 跨层契约、物理拓扑、IO 标定与共享辅助 | 本文档、[IO_NETWORK_DESIGN.md](IO_NETWORK_DESIGN.md) | `tests/test_layer_coverage.py` |
| `modules/microarch/src/*.{h,cpp,cu}` & `python/*.py` | C++17 微架构/IO/Co-Sim/Fabric/NUNA/SDMA 引擎与 Python 桥 | [DESIGN](../modules/microarch/docs/DESIGN.md) · [USAGE](../modules/microarch/docs/USAGE.md) | `make test-microarch` · `check-golden` · `check-invariance` |
| `modules/kernel_isa/src/*.py` & `cli.py` / `io_cli.py` | `.co` / HSACO / DWARF / FlyDSL 提取、Oracle、L2-io、Studio 与标定接口 | [DESIGN](../modules/kernel_isa/docs/DESIGN.md) · [USAGE](../modules/kernel_isa/docs/USAGE.md) | `make test-kernel` |
| `modules/framework_graph/src/*.py` & `cli.py` | 镜像/AST/CLI/Dry-Run 提取、HBM/KV 预算与 DAG 构建 | [DESIGN](../modules/framework_graph/docs/DESIGN.md) · [USAGE](../modules/framework_graph/docs/USAGE.md) | `make test-framework` |
| `modules/serving/src/*.py` & `cli.py` | DES/稳态服务仿真、PD 分离与 8 轴对齐套件 | [DESIGN](../modules/serving/docs/DESIGN.md) · [USAGE](../modules/serving/docs/USAGE.md) | `make test-serving` |
| `orchestrator/*.py` | 端到端混合模式编排、跨模式对比与矩阵扫描 | [ORCHESTRATOR_USAGE.md](ORCHESTRATOR_USAGE.md) | `make test-orchestrator` |
| `tools/calibrate_io.py` | 微基准导入、`--scaleup-template`、`--validate-scaleup`、`--fit-va`、`--parse-att` | [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md) · [IO_REAL_HARDWARE_INTERFACES.md](IO_REAL_HARDWARE_INTERFACES.md) | `test_layer_coverage.py` · `test_io_calibration_and_extractors.py` |
| `tools/io_m0_inventory.py` | 推理镜像通信栈盘点与离线 DWARF 解包验证 | [IO_M0_INVENTORY.md](IO_M0_INVENTORY.md) | `docs/IO_M0_INVENTORY.json` |
| `tools/io_m6_validation_report.py` | 10 项 C++ 验证、SDMA 交叉、NUNA B1 与敏感性报告 | [IO_M6_VALIDATION_REPORT.md](IO_M6_VALIDATION_REPORT.md) | `docs/IO_M6_VALIDATION_REPORT.json` |
| `tools/io_dse_report.py` | Scale-Up 拓扑/链路/MegaMoE/QoS 设计空间探索报告 | [IO_SCALEUP_DSE_REPORT.md](IO_SCALEUP_DSE_REPORT.md) | `docs/IO_SCALEUP_DSE_REPORT.json` |
| `tools/{dryrun_pack,hsim_image_ingest,safe_catalog_unpack}.py` | 离线镜像打包、KernelStore 入库与安全解包 | [ORCHESTRATOR_USAGE.md](ORCHESTRATOR_USAGE.md) | `test_kernel_store.py` |
| `tools/*.py`（18 个转发 shim） | 向后兼容历史入口脚本 | [README.md](../README.md) | `tests/test_layer_coverage.py` |
