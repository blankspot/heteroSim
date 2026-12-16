# Layer 4 (`serving`) 设计文档

## 1. 模块职责与技术栈边界

`modules/serving` 负责**单节点及多节点多 GPU（含 64/128 卡 EP/PP 与 PD 分离集群）服务级调度、KV Cache 块管理、投机解码与端到端推理指标（TTFT / TPOT / ITL / Interactivity / Throughput）仿真**，并承载面向 SGLang / vLLM 实测数据的 8 轴对齐回归套件。

- **负责**：
  - 请求生命周期状态机与分 DP Rank KV Cache 块池管理（`kv_cache.py`：`Request`, `KVCachePool`, `DPClusterKVCache`，支持 Radix/APC 块对齐前缀命中与 `retract_batch` / `recompute_lifo` 抢占）；
  - 单步前向时延评估（`step_oracle.py`：`HeteroSimStepOracle`，支持按 `ExecutionGraph` 逐节点执行或解析层模型、QuickReduce 1 MB 阈值压缩、MoRI TBO 重叠、HIP Graph 分桶、Host CPU Overlap Scheduler，以及按 Profile 解析 ATOM / TileLang / ROCm 算子后端并透传至 `OperatorOracle`）；
  - 双模式服务仿真引擎：
    - `cycle` 模式（`des_engine.py`：`SingleNodeServingDES`）— 严格事件驱动离散事件仿真；
    - `fast` 模式（`fast_engine.py`：`SteadyStateServingModel`）— 稳态平均场解析服务模型；
  - 统一契约入口（`engine.py`：`FrameworkBundle` + `WorkloadSpec` + `OperatorOracle` → `ServingMetricsReport`）；
  - 独立分析器（`analyzer.py`：容量/抢占/Host 瓶颈告警、InferenceX 实测误差与 `cycle` vs `fast` 偏差分析）及 8 轴对齐套件（`alignment_suite.py`，Axis 0–7）。
- **不负责**：
  - 底层 GPU 指令流水线、`.co` 反汇编与 xGMI3 微架构仿真（全部经由 `contracts.OperatorOracle` 抽象注入）；
  - 框架镜像与启动参数提取（由上游 `FrameworkBundle` 契约提供）。

---

## 2. 内部结构

```text
modules/serving/
├── src/
│   ├── kv_cache.py         # Request, KVCachePool, DPClusterKVCache
│   ├── moe_routing.py      # 第一性原理 Zipf + EPLB + 多项顺序统计量 MoE 路由负载偏斜模型
│   ├── step_oracle.py      # HeteroSimStepOracle (混合 Prefill+Decode 单步时延评估)
│   ├── des_engine.py       # cycle 模式：SingleNodeServingDES 事件驱动仿真器
│   ├── fast_engine.py      # fast 模式：SteadyStateServingModel 稳态快速服务模型
│   ├── pd_disagg.py        # DisaggregatedPDServingModel（多节点 PD 分离与 KV RDMA 传输模型）
│   ├── engine.py           # run_serving_simulation 统一契约驱动
│   ├── alignment_suite.py  # 8 轴全维度对齐回归套件（Axis 0–7；支持自由切换 serving/kernel/microarch 模式）
│   ├── legacy_des_cli.py   # 兼容旧 tools/serving_des.py 的 CLI 适配
│   └── legacy_e2e_sim.py   # 兼容旧 tools/deepseek_r1_e2e_sim.py 的稳态单步评测
├── cli.py                  # 独立 CLI 入口（消费 FrameworkBundle JSON）
├── analyzer.py             # 独立结果分析与 cycle vs fast 对比
└── tests/
    └── test_serving.py     # 双模式一致性、MTP 加速、QuickReduce 单调性独立回归
```

---

## 3. 双模式设计（`cycle` vs `fast`）

| 维度 | `cycle` 模式 (`SingleNodeServingDES`) | `fast` 模式 (`SteadyStateServingModel`) |
| :--- | :--- | :--- |
| **仿真机理** | 完整事件驱动状态机：逐请求到达（闭环/开环 Poisson）、DP 路由（`round_robin`/`shortest_queue`/`minimum_tokens`/`cache_aware`）、块级 KV 分配与抢占、Chunked/Mixed Prefill 切分、随机 MoE 负载偏斜与 MTP 逐 token 接受采样、EPLB 周期重平衡 | 平均场稳态模型：仅调用 2 次 `HeteroSimStepOracle`（代表 Decode 步 + 代表 Prefill/Mixed 块步），结合物理 KV 容量墙有效并发上限、DP Straggler 因子、期望 MTP 接受步数 $(1-\alpha^{K+1})/(1-\alpha)$ 与 Little's Law 推导稳态 TTFT/ITL/吞吐 |
| **Oracle 调用次数** | 数百至数千步迭代（带 step memoization） | 闭环 2–3 次步长评估（开环最多 4 轮不动点迭代 8–12 次），宿主机加速 **100×–450×** |
| **实测校准能力** | 忠实反映瞬态队列抖动、ITL P99 尖刺与抢占重算开销 | 支持通过 Profile 中 `serving_fast_cal`（`itl_scale`, `ttft_scale`, `throughput_scale`, `dp_straggler_extra`）精确对齐实测曲线 |
| **适用场景** | 精确评估排队尾延迟（P99 ITL/TTFT）、抢占行为、调度策略与动态负载 | 大规模并发/配置空间扫参、实时 What-If 探索、配合 `kernel_isa=cycle` 快速生成高精度曲线 |

---

## 4. 独立 Code Review 检查清单

1. **Oracle 抽象隔离**：`step_oracle.py` 只能调用 `OperatorOracle` 协议方法，不得直接依赖 `subprocess` 或 `heterosim_cpu`（算子 `.co` 名称优先来自 `execution_graph` / `gpu_registry`）。
2. **双模式指标 Schema 一致性**：`SingleNodeServingDES.run()` 与 `SteadyStateServingModel.run()` 必须返回一致的指标字段，确保下游分析器与调度框架无感知切换。
3. **关键物理单调性**：修改调度/通信逻辑后必须验证：并发升高时 Interactivity 单调下降、总吞吐单调上升（未撞 KV 墙前）、MTP 带来正向加速、QuickReduce 满足 `INT3 > INT4 > NONE`（`ar_bytes >= 1 MB`）。

---

## 5. PD 分离 KV 传输 Die 级网络明细（P2/P3）

`DisaggregatedPDServingModel.run()` 默认附带 `kv_network` 字段：通过 `L2IoEngine` 的 `pd_kv_transfer` 规划（默认 1 MiB 分块，RDMA 路径）在共享 `SystemTopology` 上评估 prefill GPU → decode GPU 的 KV 传输，返回 `total_us / exposed_io_us / latency_p99_us / bottlenecks / top_links / topology_summary`。原有标量 `kv_exposed_ms`、`cluster_kv_bw_gbs` 等物理流守恒指标保持不变；`recommend_pd_split()` 批量搜索时关闭该明细以控制开销。
