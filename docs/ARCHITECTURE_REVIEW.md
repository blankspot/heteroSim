# HeteroSim-GPU 架构审视与缺口 Review 报告

> 对应可视化 HTML 版本：`docs/ARCHITECTURE_REVIEW.html`（Web 预览：`/docs/architecture-review.html`）  
> 配套全链路白皮书：`docs/INFERENCE_SIMULATION_FLOW.html`（Web 预览：`/docs/inference-simulation-flow.html`）  
> 审阅范围：`contracts/`、`modules/framework_graph/`（L3）、`modules/kernel_isa/`（L2）、`modules/microarch/`（L1）、`modules/serving/`（L4）、`orchestrator/pipeline.py`、`server.ts`（Contract Schema v3.0）

---

## 1. 审阅摘要

| 严重度 | 数量 | 编号 | 核心主题 |
| :--- | :---: | :--- | :--- |
| **P0 · 架构断链** | 2 | `R-01`, `R-02` | 新建的 L2-IO / Co-Sim 与 L3 探针尚未接入端到端 Orchestrator 主干 |
| **P1 · 保真与泛化** | 4 | `R-03`, `R-04`, `R-05`, `R-06` | 自定义 GPU 无法进 C++ `cycle`、参考对比过滤过宽、算子隔离假设与 `.co` 覆盖缺口 |
| **P2 · 扩展与工程** | 4 | `R-07`, `R-08`, `R-09`, `R-10` | PD 分离未接入主入口、标定实机闭环、跨层 import 边界、多桶扫描进程复用 |

---

## 2. 问题详细清单（R-01 ~ R-10）

### R-01 [P0 · 架构断链] `L1-memio / L2-io / Co-Sim / TopologyFabric` 尚未接入端到端主干闭环
- **代码定位**：
  - `orchestrator/pipeline.py:153-162` 调用 `create_operator_oracle(...)` 未透传 `fabric_topology=True`（`cycle_oracle.py:122` 默认 `False`）。
  - `orchestrator/pipeline.py:217-235` 仅调用 `build_system_topology` 生成静态 `io_topology` 摘要，未注入通信仿真。
  - `modules/serving/src/step_oracle.py:1143-1167` 仅调用标量 `oracle.run_xgmi_comm()`，TBO 重叠仍用启发式公式（`max(0, disp_us * 0.5 - t_attn_shared * 0.5) + disp_us * 0.25`），未接入 `L2IoEngine` 或 `cosim.py`。
- **影响**：用户在 UI/CLI 调整链路带宽、拥塞控制、丢包、Buffer 深度或自定义 SUE/UCLink 参数时，尚未驱动 E2E `TPOT / comm_us`。
- **整改建议**：在 `PipelineConfig` 增加 `io_mode`（`scalar | flow | packet`）与 `enable_cosim`，扩展 `OperatorOracle` 支持 `run_collective_io()` / `run_step_cosim()` 并替换 `step_oracle.py` 标量启发式。

### R-02 [P0 · 架构断链] L3 执行图仍以规则合成 DAG 为主，离线探针与 Dry-Run 尚未回流主链
- **代码定位**：
  - `modules/framework_graph/src/pipeline.py:217-283` 标注 `graph_structure="rule_spec_dag"`、`trace_metadata_only=True`，`rocprofv3_csv` 仅回填节点元数据不改写融合结构。
  - `orchestrator/pipeline.py:108-121` 未透传 `enable_pytorch_dryrun`（`server.ts:1501` 硬编码为 `false`）。
  - 新增的 `sglang_exec_probe.py`（`sim_overrides`）、`kernel_registry_probe.py`、`isa_path_pack.py` 仅在 `tools/dryrun_pack.py` 离线运行，未汇入 `FrameworkBundle`。
- **影响**：新推理镜像或实测探针产出的融合拓扑与算子映射无法自动驱动端到端仿真。
- **整改建议**：为 `FrameworkBundle` 增加 `graph_source` 与 `sim_overrides / isa_path_manifest` 字段，在 `orchestrator` 与 `server.ts` 打通 `--dryrun-pack-dir`。

### R-03 [P1 · 硬件泛化缺口] 自定义 GPU 微架构覆写仅支持 `fast` 模式，C++ `cycle` 仿真器无法消费
- **代码定位**：`HSIM_CUSTOM_HW_JSON` 仅被 `adapter.py`、`fast_oracle.py:357`、`layer_probe.py:41` 消费；C++ `modules/microarch/src/hsim_arch.h` 仍是编译期写死的 13 档预设，缺少 `--arch-override-json`。
- **影响**：自定义 GPU 架构在 `L1/L2=cycle` 模式下仍按相近基线 GPU 运行。
- **整改建议**：为 `hsim_microarch` 增加 `--arch-override-json` 动态覆写 CU/主频/缓存/HBM/MFMA 参数，并在 `cycle_oracle` 的缓存键中纳入硬件配置哈希。

### R-04 [P1 · 对齐逻辑缺陷] `InferenceX` 实测参考对比过滤条件过宽
- **代码定位**：`modules/serving/src/engine.py:134` 仅判断 `bundle.gpu in INFERENCEX_REF and "deepseek" in model_name`，未校验 `isl == 8192`、`osl == 1024`、`parallel == "ep8"` 与 `workload_mode == "closed-loop"`。
- **影响**：CLI 或非 8K/1K 场景下会错误计算 MAPE 对比表。
- **整改建议**：将参考对照键改为 `(gpu, model_family, parallel, isl, osl, workload_mode, kv_hit_rate)` 严格匹配，不命中时返回 `reference: null` 及原因。

### R-05 [P1 · 微架构保真度] L2 `cycle` 模式存在算子级隔离假设（无跨算子 L2/MALL 驻留与多流并行）
- **代码定位**：`step_oracle.py` 除 `run_mla_stage1_stage2_persistent` 外逐算子独立调用 `oracle.run_real_co(...)` 累加耗时，每个 kernel 冷启动；`cycle_oracle.py` 尚未端到端消费实测 `rocprofv3`/ATT 地址流。
- **影响**：忽略 Producer→Consumer 激活在 L2/MALL 的热复用，且低估多 HIP Stream 并发时的带宽争用。
- **整改建议**：在 `hsim_microarch` 支持 Step 级多 kernel 顺序/多流批处理脚本，保留 L2/MALL 热点状态并接入实测地址流采样。

### R-06 [P1 · 算子资产覆盖] `.co` 算子二进制覆盖不全
- **代码定位**：DeepSeek-R1 671B（MI300X EP8）32 个图层算子中 21 个绑定真实 `.co`（6/10 角色）；`mori_comm`（`mori_ep_dispatch_a2a` / `mori_ep_combine_a2a`）及 3 类胶水角色（`glue_rmsnorm`、`glue_rope_kv`、`glue_moe_align`）无原生 `.co` 回退至合成流；`gfx950` 上 BF16 FMoE 等变体依赖 Triton 回退。
- **影响**：低并发（conc=4~16）下胶水与通信内核占比显著，合成流会限制尾延迟绝对精度。
- **整改建议**：从 SGLang/AITER/MoRI 镜像抽取剩余 `.co/.hsaco` 纳入 `kernel_manifest.json`，目标将 DeepSeek-R1 原生覆盖率提升至 ≥90%。

### R-07 [P2 · 集群架构扩展] 多节点 PD 分离模型尚未接入顶层 Orchestrator 与 Web UI
- **代码定位**：`modules/serving/src/pd_disagg.py`（`DisaggregatedPDServingModel`）仅在 `alignment_suite.py`（Axis 7）与单测中调用，未进入 `PipelineConfig` / `orchestrator/pipeline.py` 与前端 Simulator。
- **整改建议**：开放 `deployment_mode: colocated | pd_disaggregated` 及 `prefill_nodes / decode_nodes / kv_transfer_link` 参数，并联动 R-01 的 RDMA 传输建模。

### R-08 [P2 · 标定闭环] 计算与网络两套标定仍含 `estimated` 字段
- **代码定位**：`calibration.json` 与 `calibration_io.json` 中多卡 IF Atomic 争用、跨机 RDMA DCQCN/PFC、部分 HIP Graph 禁用阈值仍为估算值。
- **整改建议**：按 `docs/IO_CALIBRATION_RUNBOOK.md` 在真机 MI300X/MI355X 采集 `rccl-tests` / `rocprofv3` 样本经 `tools/calibrate_io.py` 回写，并增加 `provenance: measured | estimated` 标注。

### R-09 [P2 · 架构边界] L4 `serving` 对 L2/L3 存在直接跨层导入
- **代码定位**：`modules/serving/src/step_oracle.py:12-18` 与 `engine.py:18-19` 直接 import 了 `modules.framework_graph.src.adapter` 与 `modules.kernel_isa.src.{gpu_registry, op_catalog}`。
- **整改建议**：将共享只读规格接口下沉至 `contracts/`，并在 `tests/test_layer_coverage.py` 增加 AST 静态导入护栏测试。

### R-10 [P2 · 工程性能] 多维 `(ISL, OSL)` / 多 QPS 扫描重复拉起完整 Python 进程
- **代码定位**：`server.ts:1707-1757` 对每个额外桶/QPS 重复 spawn 完整 `orchestrator`，重复构建 L3 图且跨桶不共享 `cycle_cache`。
- **整改建议**：在 `orchestrator` 新增 `--workload-matrix-json` 单进程批量求解模式，共享 L3 图与 `cycle_cache`，预期可将多桶 `cycle` 扫描总耗时降低 ≥60%。

---

## 3. 推荐三阶段整改路线

1. **Phase 1（P0 架构闭环）**：完成 `R-01`（L2-IO / Co-Sim 接入 E2E）与 `R-02`（`dryrun_pack` 回流 L3 主链）。
2. **Phase 2（P1 保真与泛化）**：完成 `R-03`（C++ `--arch-override-json`）、`R-04`（严格对照过滤）、`R-05`（Step 级多流与 L2 驻留）与 `R-06`（补齐 `.co` 二进制资产）。
3. **Phase 3（P2 扩展与工程治理）**：完成 `R-07`（PD 分离接入 UI/Orchestrator）、`R-08`（真机标定回写）、`R-09`（跨层导入护栏）与 `R-10`（单进程矩阵批量扫描）。
