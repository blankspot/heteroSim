# HeteroSim-GPU 架构审视与缺口 Review 报告

> 对应可视化 HTML 版本：`docs/ARCHITECTURE_REVIEW.html`（Web 预览：`/docs/architecture-review.html`）  
> 配套全链路白皮书：`docs/INFERENCE_SIMULATION_FLOW.html`（Web 预览：`/docs/inference-simulation-flow.html`）  
> 审阅范围：`contracts/`、`modules/framework_graph/`（L3）、`modules/kernel_isa/`（L2）、`modules/microarch/`（L1）、`modules/serving/`（L4）、`orchestrator/pipeline.py`、`server.ts`（Contract Schema v3.0）

---

## 1. 审阅摘要（R-01 ~ R-10 已全部整改闭环）

| 严重度 | 数量 | 编号 | 核心主题 | 状态 |
| :--- | :---: | :--- | :--- | :---: |
| **P0 · 架构断链** | 2 | `R-01`, `R-02` | L2-IO / Co-Sim 与 L3 探针接入端到端 Orchestrator 主干 | **RESOLVED** |
| **P1 · 保真与泛化** | 4 | `R-03`, `R-04`, `R-05`, `R-06` | C++ `--arch-override-json`、严格参考对比、跨算子 L2 驻留/多流、`.co` 资产覆盖 | **RESOLVED** |
| **P2 · 扩展与工程** | 4 | `R-07`, `R-08`, `R-09`, `R-10` | PD 分离接入主入口、标定来源审计、跨层 import 护栏、单进程矩阵扫描 | **RESOLVED** |

---

## 2. 问题详细清单与整改落地（R-01 ~ R-10）

### R-01 [P0 · RESOLVED] `L1-memio / L2-io / Co-Sim / TopologyFabric` 接入端到端主干闭环
- **整改落地**：
  - 在 `contracts/oracle.py` 与 `modules/kernel_isa/src/io_oracle_mixin.py` 实现 `run_collective_io()`、`run_step_cosim()` 与 `io_telemetry_summary()`，并集成至 `FastKernelOracle` 与 `CycleKernelOracle`。
  - 在 `orchestrator/pipeline.py`、`orchestrator/cli.py`、`server.ts` 及前端 Simulator L2 面板打通 `--io-mode (scalar|flow|packet)`、`--io-algo`、`--enable-cosim`、`--fabric-topology`，在 Stage 2 之前构建 `SystemTopology` 注入 Oracle，并将 `io_simulation` 遥测写入 `kernel_summary` 与 UI 展示。
  - `modules/serving/src/step_oracle.py` 在 `io_mode != "scalar"` 或 `enable_cosim=True` 时通过 `run_collective_io` / `run_step_cosim` 驱动端到端通信与重叠耗时。

### R-02 [P0 · RESOLVED] L3 离线探针与 Dry-Run 回流主链
- **整改落地**：
  - `contracts/schemas.py::FrameworkBundle` 新增 `graph_source`、`sim_overrides`、`isa_path_manifest`。
  - `modules/framework_graph/src/pipeline.py` 支持 `dryrun_pack_dir`（加载 `sglang_exec_info.json` / `deepseek_exec_info.json` 与 `isa_path/isa_path.json` 并应用 `sim_overrides`）及 `enable_pytorch_dryrun`。
  - `orchestrator/pipeline.py`、`orchestrator/cli.py`、`server.ts`（修复 `enable_pytorch_dryrun: false` 硬编码）与前端 L3 配置/结果面板已全链路打通。

### R-03 [P1 · RESOLVED] 自定义 GPU 微架构支持 C++ `cycle` 仿真器
- **整改落地**：
  - C++ `modules/microarch/src/hsim_arch.h` 与 `main.cpp` 新增 `--arch-override-json <file>` 并重编 `heterosim_cpu`，动态覆写 CU 数、主频、HBM 带宽、L2/MALL 容量、MFMA 速率等参数。
  - `modules/kernel_isa/src/cycle_oracle.py` 支持 `arch_override_json` / `HSIM_CUSTOM_HW_JSON` 透传，并将覆写 JSON 哈希纳入 `cycle_cache` 缓存键。

### R-04 [P1 · RESOLVED] `InferenceX` 实测参考对比严格匹配
- **整改落地**：
  - 在 `contracts/serving_helpers.py` 实现 `match_inferencex_reference(...)`，严格校验 `(gpu, model_family, parallel, isl==8192, osl==1024, workload_mode=="closed-loop", prefix_hit_rate<=0.01, deployment_mode=="colocated")`。
  - 不命中时返回 `matched: false` 及 `ref_mismatch_reason`，由 `modules/serving/src/engine.py`、`server.ts` 及前端 Overall 面板明确提示原因。

### R-05 [P1 · RESOLVED] 跨算子 L2/MALL 热激活驻留、多流并发与地址流透传
- **整改落地**：
  - `modules/serving/src/step_oracle.py` 新增 `l2_warm_residency`（跨算子激活复用增益模型）与 `multi_stream_overlap`（独立流并发调度/带宽争用模型）。
  - `orchestrator`、`cycle_oracle.py`、`server.ts` 与前端 L2 面板新增 `--no-l2-warm-residency`、`--no-multi-stream-overlap` 及 `--addrstream-path`（`HSIM_ADDRSTREAM_JSON`）。

### R-06 [P1 · RESOLVED] 补齐 `.co` 通信/归一化算子绑定并透明化资产覆盖率
- **整改落地**：
  - `modules/kernel_isa/src/gpu_registry.py` 绑定 `allreduce_rmsnorm_N8192.co` 与 `allreduce_rmsnorm_qnt_N8192.co` 真实 `.co` 资产，并新增 `compute_asset_coverage()`。
  - 每次端到端仿真自动输出 `kernel_summary.asset_coverage`（`real_co_pct`、真实 `.co` / Triton / 合成角色明细），并在前端 L2 结果页展示。

### R-07 [P2 · RESOLVED] 多节点 PD 分离模型接入 Orchestrator 与 Web UI
- **整改落地**：
  - `modules/serving/src/engine.py`、`orchestrator/pipeline.py`、`orchestrator/cli.py`、`server.ts` 及前端 L4 面板全面接入 `DisaggregatedPDServingModel`。
  - 开放 `deployment_mode=colocated|pd_disaggregated`、`prefill_instances`、`decode_instances`、`prefill_parallel`、`decode_parallel`、`kv_transfer_mode=layer_pipelined|blocking`，L4 结果页展示 Prefill/RDMA KV/Decode 三阶段利用率与瓶颈表。

### R-08 [P2 · RESOLVED] 标定来源审计透明化
- **整改落地**：
  - 在 `contracts/serving_helpers.py` 实现 `audit_calibration_provenance()`，自动统计 `calibration.json` 与 `calibration_io.json` 中 `measured` 与 `estimated` 字段占比及置信提示，写入 `kernel_summary.calibration_provenance` 并在前端 L1 面板展示。

### R-09 [P2 · RESOLVED] 消除 L4 `serving` 对 L2/L3 的跨层直接导入并设立 AST 护栏
- **整改落地**：
  - 共享只读规格函数（`compute_model_hbm_budget`、`compute_moe_stage1_ctas` 等）已下沉至 `contracts/serving_helpers.py`，`modules/serving/src/*.py` 全面改为依赖 `contracts` 与 `OperatorOracle` 注入。
  - 在 `tests/test_layer_coverage.py` 新增 AST 静态导入检查，确保 `modules/serving/src/*.py` 零直接导入 `modules.framework_graph` 或 `modules.kernel_isa`。

### R-10 [P2 · RESOLVED] 单进程批量工作负载矩阵模式
- **整改落地**：
  - `orchestrator/pipeline.py` 新增 `HeteroSimOrchestrator.run_matrix(buckets, out_dir)`，`orchestrator/cli.py` 新增 `--workload-matrix-json <file>`。
  - `server.ts` `/api/simulate` 对多 `(ISL, OSL)` 桶与多 QPS 扫描改为单 Python 进程批量执行，跨桶共享 L3 图与 L2 `cycle_cache`。

---

## 3. 验证状态

- 全部核心模块单测与 `tests/test_layer_coverage.py`（含 `test_architecture_review_r01_to_r10` 回归与 AST 护栏）已通过。
- 前端 CLI 双向编解码单测（`src/utils/cliCodec.test.ts`）、TypeScript 编译、ESLint 与无头浏览器实测已闭环验证。
