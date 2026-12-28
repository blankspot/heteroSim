# HeteroSim

面向 AMD Instinct（CDNA3 MI300X/MI325X，CDNA4 MI350X/MI355X）及单跳 NVLink-class Scale-Up Switch 的**四层解耦 LLM 推理仿真框架**（代码版本 `VERSION = 2.9`，跨层 JSON 契约 `contracts.SCHEMA_VERSION = 3.0`）。

---

## 1. 四层架构总览

| 层级 | 目录 | 核心职责 | 文档 |
| :--- | :--- | :--- | :--- |
| **契约层** | `contracts/` | `DieSpec` / `LinkSpec` / `SystemTopology`、`OperatorOracle`、`FrameworkBundle`、`IoPerfReport` 及 `build_scaleup_switch_topology` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| **Layer 1** | `modules/microarch/` | C++17/OpenMP 微架构仿真引擎 `heterosim_cpu`、HTR v2 / `.htrb` v2 零拷贝、因果同步/Fence/Persistent 领取/4 阶段 SDMA/QoS VC/NUNA、L1-compute / L1-memio / L1-cosim | [README](modules/microarch/docs/README.md) |
| **Layer 2** | `modules/kernel_isa/` | AMDGPU `.co` / HSACO 元数据与 DWARF 锚点抽取、算子成本 Oracle（fast/cycle）、Stage 4e 锁步、L2-io 集合通信、KernelStore 与 Scale-Up IO Modeling Studio | [README](modules/kernel_isa/docs/README.md) |
| **Layer 3** | `modules/framework_graph/` | 无 GPU 推理框架（SGLang/vLLM/AITER/MoRI）符号执行 / AST / CLI / Dry-Run 提取、HBM/KV 预算建模与算子 DAG 构建 | [README](modules/framework_graph/docs/README.md) |
| **Layer 4** | `modules/serving/` | 单节点/多节点 PD 分离服务调度、KV 块池、DES (`cycle`) 与稳态平均场 (`fast`) 仿真、可选 M3 分段代理及 8 轴对齐基准 | [README](modules/serving/docs/README.md) |
| **调度层** | `orchestrator/` | 端到端混合模式编排、跨模式对比（`compare`）、8 轴对齐回归（`benchmark`）与 Microscope | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |

---

## 2. 快速开始

```bash
# 1) 编译 C++ 微架构引擎（同步根目录 ./heterosim_cpu 与 modules/microarch/heterosim_cpu）
make heterosim_cpu

# 2) 运行全栈回归测试（Golden 7/7 + 窗口不变性 + 4 层单测 + 分层护栏）
make test-all

# 3) 端到端推理仿真（内置预设：full-fast / full-cycle）
python3 -m orchestrator run --preset full-fast --serving-mode cycle --model deepseek-r1-671b --gpu mi300x --parallel ep8 --concurrencies 9 17 28 --out-dir runs/demo

# 4) Scale-Up 指令级 IO Co-Sim Studio（--engine analytic|microarch；--action run|verify|perfetto|astrasim3|inventory）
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
| `make check-golden` / `check-invariance` | 7 组黄金基线精确校验 / 8 组窗口与线程不变性校验 |
| `make check-order` / `asan` / `ubsan` | 因果序检查构建 / ASan / UBSan 内存安全检查 |
| `make test-microarch` | 运行 Layer 1 单元测试与 IO/加速/一致性回归 |
| `make test-kernel` | 运行 Layer 2 单元测试、KernelStore 与 Studio 测试 |
| `make test-framework` / `test-serving` / `test-orchestrator` | 各层独立单元与集成测试 |
| `make test-layers` | 运行 `tests/test_layer_coverage.py`（跨层契约与 AST 导入护栏） |
| `make test-frontend` | 若存在 `node_modules`，执行 `npm run lint && npm test` |
| `make test-all` | 一键执行上述除前端外的全部构建检查与测试 |

---

## 4. `tools/` 工具列表（7 个脚本）

| 脚本 | 职责 |
| :--- | :--- |
| `tools/calibrate_io.py` | 导入微基准至 `calibration_io.json`；支持 `--template`、`--scaleup-template`、`--validate-scaleup`、`--fit-va`、`--parse-att`、`--regress-axis2-axis7` |
| `tools/io_suite.py` | 统一 IO 验证与 DSE 入口（`m0 \| validate \| dse \| all`）：输出 `runs/io_validation_and_dse.md` 与 `modules/kernel_isa/config/io_validation_and_dse.json` |
| `tools/dryrun_pack.py` | 无 GPU 打包框架 Profile、执行图、SGLang registry 盘点与全执行路径 ISA 采集 |
| `tools/hsim_image_ingest.py` | 零依赖离线 Docker 镜像 Tier-1 核能力库提取（`image-ingest`）与 Tier-2 缺失算子回填（`model-bind`） |
| `tools/ingest_adapters.py` | 离线镜像提取跨框架适配器 |
| `tools/safe_catalog_unpack.py` | Web 工作台上传离线 Catalog 包的安全解包与校验工具 |
| `tools/benchmark_e2e_accuracy_speed.py` | 端到端精度与速度基准脚本 |

> 根目录保留符号链接 `regress.sh -> modules/microarch/tests/regress.sh`。

---

## 5. 文档索引

- **项目总文档**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)（架构、8-GPU Full-Cycle 机制、镜像提取、IO/通信、分层加速、CLI/Orchestrator、IO 标定手册与 8 轴对齐调参指南）
- **模块文档**（每模块一份）：
  - [modules/microarch/docs/README.md](modules/microarch/docs/README.md)
  - [modules/kernel_isa/docs/README.md](modules/kernel_isa/docs/README.md)
  - [modules/framework_graph/docs/README.md](modules/framework_graph/docs/README.md)
  - [modules/serving/docs/README.md](modules/serving/docs/README.md)
