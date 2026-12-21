# HeteroSim-GPU

面向 AMD Instinct（CDNA3 MI300X/MI325X，CDNA4 MI350X/MI355X）及单跳 NVLink-class Scale-Up Switch 的**四层解耦 LLM 推理仿真框架**（代码版本 `VERSION = 2.9`，跨层 JSON 契约 `contracts.SCHEMA_VERSION = 3.0`）。

---

## 1. 四层架构总览

| 层级 | 目录 | 核心职责 | 文档 |
| :--- | :--- | :--- | :--- |
| **契约层** | `contracts/` | `DieSpec` / `LinkSpec` / `SystemTopology`、`OperatorOracle`、`FrameworkBundle`、`IoPerfReport` 及 `build_scaleup_switch_topology` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| **Layer 1** | `modules/microarch/` | C++17/OpenMP（可选 CUDA）微架构仿真引擎 `heterosim_cpu`、因果同步/Fence/Persistent 领取/4 阶段 SDMA/QoS VC/NUNA 多 IOD 路由、L1-compute / L1-memio / L1-cosim | [DESIGN](modules/microarch/docs/DESIGN.md) · [USAGE](modules/microarch/docs/USAGE.md) |
| **Layer 2** | `modules/kernel_isa/` | AMDGPU `.co` / HSACO 元数据与 DWARF 锚点抽取、算子成本 Oracle（fast/cycle）、L2-io 集合通信、MORI/FlyDSL MegaMoE 抽取与 S4–S7 IO Modeling Studio | [DESIGN](modules/kernel_isa/docs/DESIGN.md) · [USAGE](modules/kernel_isa/docs/USAGE.md) |
| **Layer 3** | `modules/framework_graph/` | 无 GPU 推理框架（SGLang/vLLM/AITER/MoRI）AST/CLI/Dry-Run 提取、HBM/KV 预算建模与算子 DAG 构建 | [DESIGN](modules/framework_graph/docs/DESIGN.md) · [USAGE](modules/framework_graph/docs/USAGE.md) |
| **Layer 4** | `modules/serving/` | 单节点/多节点 PD 分离服务调度、KV 块池、DES (`cycle`) 与稳态平均场 (`fast`) 仿真及 8 轴对齐基准 | [DESIGN](modules/serving/docs/DESIGN.md) · [USAGE](modules/serving/docs/USAGE.md) |
| **调度层** | `orchestrator/` | 端到端混合模式编排、跨模式对比（`compare`）、8 轴对齐回归（`benchmark`）与单进程矩阵扫描 | [ORCHESTRATOR_USAGE.md](docs/ORCHESTRATOR_USAGE.md) |

---

## 2. 快速开始

```bash
# 1) 编译 C++ 微架构引擎（同时同步根目录 ./heterosim_cpu 与 modules/microarch/heterosim_cpu）
make heterosim_cpu

# 2) 运行全栈回归测试（Golden 7/7 + 窗口不变性 + 4 层单测 + IO 增强/标定/提取测试 + 分层护栏）
make test-all

# 3) 端到端推理仿真（orchestrator）
python3 -m orchestrator run --preset fast-des --model deepseek-r1-671b --gpu mi300x --parallel ep8 --concurrencies 9 17 28 --out-dir runs/demo

# 4) Scale-Up 指令级 IO Co-Sim Studio（支持 --engine analytic|microarch 与 --action run|verify|perfetto|astrasim3|inventory）
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine microarch

# 5) 真机微基准模板、VA 拟合与 ATT 解析 CLI
python3 tools/calibrate_io.py --scaleup-template --arch mi355x
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_coalesced.csv
python3 tools/calibrate_io.py --parse-att modules/kernel_isa/assets/sample_rocprofv3/real_rcv_att/code.json

# 6) 启动 Web 工作台（需先安装前端依赖）
npm run dev
```

---

## 3. `Makefile` 目标表

| 目标 | 说明 |
| :--- | :--- |
| `make heterosim_cpu` / `cpu` | 构建 `modules/microarch/heterosim_cpu` 并同步复制到根目录 `./heterosim_cpu` |
| `make heterosim_gpu` / `gpu` | 构建可选 CUDA 后端二进制 |
| `make check-golden` / `check-invariance` | 7 组黄金基线精确校验 / 8 组窗口与线程不变性校验 |
| `make check-order` / `asan` / `ubsan` | 因果序检查构建 / ASan / UBSan 内存安全检查 |
| `make test-microarch` | 运行 `test_microarch.py` 与 `test_io_enhancements.py` |
| `make test-kernel` | 运行 `test_kernel_isa.py`、`test_kernel_store.py`、`test_io_modeling_studio.py` 与 `test_io_calibration_and_extractors.py` |
| `make test-framework` / `test-serving` / `test-orchestrator` | 各层独立单元与集成测试 |
| `make test-layers` | 运行 `tests/test_layer_coverage.py`（含 `R-01..R-10` 与 AST 跨层导入护栏） |
| `make test-frontend` | 若存在 `node_modules`，执行 `npm run lint && npm test` |
| `make test-all` | 一键执行上述除前端外的全部构建检查与测试 |

---

## 4. `tools/` 工具分类表

### 独立工具脚本（7 个）

| 脚本 | 职责 |
| :--- | :--- |
| `tools/calibrate_io.py` | 导入微基准至 `calibration_io.json`；支持 `--template`、`--sharp-template`、`--scaleup-template`、`--validate-scaleup`、`--fit-va`、`--parse-att`、`--regress-axis2-axis7` |
| `tools/io_m0_inventory.py` | 从本地 ROCm 推理镜像生成 M0 通信栈盘点与离线 DWARF 解包验证报告（`docs/IO_M0_INVENTORY.{json,md}`） |
| `tools/io_m6_validation_report.py` | 运行真实 `heterosim_cpu` 生成 10 项机制验证、SDMA 交叉、NUNA B1 矩阵、敏感性扫描与 ASTRA-sim 3.0 对齐报告（`docs/IO_M6_VALIDATION_REPORT.{json,md}`） |
| `tools/io_dse_report.py` | 生成 Scale-Up 架构 DSE 报告（4 模型×3 拓扑、链路缩放、MegaMoE 热力图、QoS KV 混跑边界：`docs/IO_SCALEUP_DSE_REPORT.{json,md}`） |
| `tools/dryrun_pack.py` | 无 GPU 打包框架 Profile、执行图、SGLang registry 盘点与全执行路径 ISA 采集 |
| `tools/hsim_image_ingest.py` | 零依赖离线 Docker 镜像 Tier-1 核能力库提取（`image-ingest`）与 Tier-2 缺失算子回填（`model-bind`） |
| `tools/safe_catalog_unpack.py` | Web 工作台上传离线 Catalog 包的安全解包与校验工具 |

### 向后兼容转发层（18 个 Shim）

`aiter_eval.py`、`aiter_isa_extractor.py`、`aiter_trace_gen.py`、`alignment_benchmark_suite.py`、`cal_sensitivity.py`、`cfg_rocprofv3_eval.py`、`check_golden.py`、`cycle_calibration_eval.py`、`deepseek_r1_e2e_sim.py`、`framework_adapter.py`、`framework_dryrun_tracer.py`、`framework_image_extractor.py`、`offline_co_collector.py`、`p2_profile_validation.py`、`serving_des.py`、`test_framework_image_extractor.py`、`v41_mixed_eval.py`、`xgmi_aiter_eval.py`（均轻量转发到 `modules/*/src` 或 `modules/*/tests` 对应模块）。

> 根目录另保留 `run_inferencex_mi300x_steady.sh`（单节点 MI300X InferenceX 稳态复现入口）与符号链接 `regress.sh -> modules/microarch/tests/regress.sh`。

---

## 5. 文档索引（`docs/`）

- [ARCHITECTURE.md](docs/ARCHITECTURE.md)：四层总体架构、IO v0.2 增强及全仓代码↔工具↔文档映射总表
- [ARCHITECTURE_REVIEW.md](docs/ARCHITECTURE_REVIEW.md)：架构审视与 `R-01..R-10` 闭环记录（可视化版：`docs/ARCHITECTURE_REVIEW.html`）
- [ORCHESTRATOR_USAGE.md](docs/ORCHESTRATOR_USAGE.md)：`orchestrator` CLI、预设矩阵、8 轴对齐与离线 KernelStore 联调
- [IO_NETWORK_DESIGN.md](docs/IO_NETWORK_DESIGN.md)：L1/L2 Compute/IO 拆分与五轮网络仿真设计
- [IO_CALIBRATION_RUNBOOK.md](docs/IO_CALIBRATION_RUNBOOK.md)：`calibration_io.json` 真机标定操作手册
- [IO_REAL_HARDWARE_INTERFACES.md](docs/IO_REAL_HARDWARE_INTERFACES.md)：B1–B7 微基准、VA 拟合、ATT 解析、GDA/NIC 与 CPU Proxy 扩展接口文档
- [IO_M0_INVENTORY.md](docs/IO_M0_INVENTORY.md)：M0 推理镜像通信栈与工具链盘点报告（数据：`docs/IO_M0_INVENTORY.json`）
- [IO_M6_VALIDATION_REPORT.md](docs/IO_M6_VALIDATION_REPORT.md)：M5/M6 真实 C++ 10 项验证、LSA/SDMA 交叉、NUNA B1 与敏感性报告（数据：`docs/IO_M6_VALIDATION_REPORT.json`）
- [IO_SCALEUP_DSE_REPORT.md](docs/IO_SCALEUP_DSE_REPORT.md)：Scale-Up 拓扑、链路缩放、MegaMoE 热力图与 QoS 混跑 DSE 报告（数据：`docs/IO_SCALEUP_DSE_REPORT.json`）
- [SIMULATOR_ALIGNMENT_GUIDE.md](docs/SIMULATOR_ALIGNMENT_GUIDE.md)：仿真器物理对齐指南
