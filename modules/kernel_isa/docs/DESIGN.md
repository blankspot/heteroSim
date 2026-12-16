# Layer 2 (`kernel_isa`) 设计文档

## 1. 模块职责与技术栈边界

`modules/kernel_isa` 负责 **AMDGPU 二进制（`.co` / HSACO）与指令级抽取、单算子延迟建模以及节点内 xGMI3 集合通信建模**，向上层提供统一的 `OperatorOracle` 协议。

- **负责**：
  - 离线收集、架构识别（ELF64 `EF_AMDGPU_MACH`）、算子角色分类与 100% 指令解码审计（`co_collector.py` → `assets/kernel_manifest.json`）；
  - AMDGPU `.co` 反汇编、多分支 CFG 与主循环分析、`rocprofv3` / ATT / OmniProbe 动态地址注入，输出 `.htr` 轨迹（`isa_extractor.py`、`trace_gen.py`）；
  - GPU 硬件与默认 `.co` 映射表（`gpu_registry.py`：`mi300x` / `mi350x` / `mi355x`）；
  - 统一 `OperatorOracle` 双模式实现：
    - `cycle` 模式：`KernelSimCache`（真实 `.co` + 两点有限差分 + 下发 Layer 1 `microarch` 执行）；
    - `fast` 模式：`CalibratedAnalyticCache`（面向实测基准校准的算子与 xGMI3 快速剖析模型）；
  - 独立算子评测套件与 `KernelCostReport` 契约输出（`operator_engine.py`、`analyzer.py`）。
- **不负责**：
  - GPU 微架构时钟级流水线内部逻辑（委托 Layer 1 `microarch`）；
  - 框架启动参数解析、HBM/KV 预算与连续批处理调度（属于 Layer 3 / Layer 4）。

---

## 2. 内部结构

```text
modules/kernel_isa/
├── src/
│   ├── gpu_registry.py     # GPU_REGISTRY, manifest 校验覆写, MoE CTA 几何计算, 资产路径解析
│   ├── isa_extractor.py    # AMDGPU .co ELF/CFG 反汇编、rocprofv3/ATT 采集与 .htr 生成
│   ├── co_collector.py     # 无 GPU 离线 .co 收集/分类/审核与 kernel_manifest.json 生成
│   ├── trace_gen.py        # 汇编/参数化 .htr 轨迹生成器
│   ├── cycle_oracle.py     # KernelSimCache（cycle 模式 OperatorOracle）
│   ├── fast_oracle.py      # CalibratedAnalyticCache（fast 模式 OperatorOracle）
│   └── operator_engine.py  # create_operator_oracle 工厂 + evaluate_operator_suite 评测器
├── assets/
│   ├── real_aiter_co/      # 50+ 真实 gfx942 / gfx950 AITER .co 二进制
│   ├── isa_kernels/        # 汇编 kernel 样本
│   ├── kernel_manifest.json
│   └── sample_rocprofv3/   # rocprofv3 CSV/JSON/DB/ATT 样本
├── cli.py                  # 独立 CLI 入口
├── analyzer.py             # 独立算子分布分析与 cycle vs fast MAPE 对比
└── tests/                  # test_kernel_isa.py, cfg_rocprofv3_eval.py, p2_profile_validation.py
```

---

## 3. 双模式设计（`cycle` vs `fast`）

| 维度 | `cycle` 模式 (`KernelSimCache`) | `fast` 模式 (`CalibratedAnalyticCache`) |
| :--- | :--- | :--- |
| **算子执行机理** | 对真实 `.co` 执行 `isa_extractor.py --cfg --primary-loop-only`，采用精确两点差分（`L1=2, L2=4`）分离固定序言/尾声与单次归约斜率，结合 Wave 量化调用 Layer 1 `microarch` | 按硬件代数（`gfx942` vs `gfx950`）参数化建模：保留 Partial-Wave 缩放、算子类型权重（FusedMoE / MLA / PagedAttn / GEMM）与 HBM 有效带宽 |
| **MLA Decode** | 真实 Stage 1 `.co` + Stage 2 Reduce 在同一持久化 L2 仿真会话中串联执行 | 两阶段解析公式（Stage 1 Wave×KV 迭代 + Stage 2 HBM Reduce） |
| **集合通信（xGMI3）** | 合成 8-GPU xGMI3 `.htr`（OneShot P2P / Ring / Direct-Push / System-Scope Atomic Barrier），下发 Layer 1 `mi300x-8g` / `mi355x-8g` 仿真 | 区分 AllReduce 与 All-to-All 的有效带宽与同步延迟，支持外部 JSON 标定参数覆写 |
| **对 Layer 1 的依赖** | 依赖 Layer 1，并支持独立设置 Layer 1 为 `cycle` 或 `fast` | **零依赖 Layer 1**，纯 Python 微秒级执行（宿主机加速 >1000×） |

---

## 4. 数据契约

- **协议接口：`contracts.OperatorOracle`**
  - `run_real_co(arch, co_name, ctas, waves, loop_iters, scale_ctas_cap, sharing_mode, grid_dim) -> {"us": float, ...}`
  - `run_mla_stage1_stage2_persistent(...) -> float`
  - `run_glue_stream(...) -> float`
  - `run_xgmi_comm(multi_arch, msg_bytes, mode) -> float`
- **落盘契约：`KernelCostReport`**
  - 包含 `gpu`, `gfx_arch`, `mode`, `microarch_mode`, `records[]`（每算子 `name`, `op_type`, `latency_us`, `co_name`, `microarch_cycles`）, `sim_calls`, `cache_hits`, `elapsed_s`。

---

## 5. 独立 Code Review 检查清单

1. **两模式协议严格对齐**：新增算子方法必须同步更新 `contracts/oracle.py`、`cycle_oracle.py` 与 `fast_oracle.py`。
2. **Wave 量化与单调性**：`cycle_oracle.py` 的两点差分与 `fast_oracle.py` 的 partial-wave 曲线必须保证随 `ctas` 与 `loop_iters` 单调非减。
3. **资产路径自包含**：不得硬编码仓库根目录下的旧 `tools/` 路径，统一经 `gpu_registry.resolve_co_path()` 与 `default_manifest_path()` 解析。
4. **缓存键完整性**：`KernelSimCache` 缓存键必须包含 `fidelity`（microarch 模式）与 `no_cal`，避免不同微架构模式串缓存。

---

## 6. L2-compute / L2-io 子模块（P0–P3）

Layer 2 在既有算子 Oracle 路径（`fast_oracle.py` / `cycle_oracle.py` / `isa_extractor.py` / `operator_engine.py`，即 **L2-compute**）之外新增 **L2-io** 包（`src/l2_io/`）：

- `collectives.py`：`plan_collective()` 将集合通信语义转为 phase 化 `FabricMessage`：AllReduce（oneshot/twoshot/ring/hierarchical）、AllToAll（direct/hierarchical + topk 去重 gamma）、AllGather/ReduceScatter、SendRecv/Broadcast/Barrier、PD KV 分块传输。
- `engine.py`：`L2IoEngine.evaluate()` 逐 phase 调用 L1-memio（`modules.microarch.python.memio`），输出 `IoPerfReport`（phase 耗时、链路利用率/排队/credit/ECN/PFC、Die 流量、瓶颈、compute/comm 重叠）。
- 兼容接入：`CalibratedAnalyticCache.run_system_comm()` 保留原有 `run_xgmi_comm()` 标量接口不变；独立 CLI 为 `python3 -m modules.kernel_isa.io_cli`。

拓扑/物理参数与契约见 `contracts/system.py`、`contracts/topology.py` 与 `docs/IO_NETWORK_DESIGN.md`。

## 7. 第二轮集合算法与网络能力（2026-12-16）

- `l2_io/collectives.py`：
  - AllReduce 单节点新增 `ring`（RS/AG 各 N-1 个 step phase）、`tree`（逐层 reduce/broadcast phase）、`rhd`（log2(N) 步 RS + AG phase）；
  - 多节点 `hierarchical` 的跨节点部分改为真正的逐步 RHD（节点数非 2 的幂时回退逐步 ring），不再使用全对全 RDMA 近似；
  - 新增 `sharp`：intra xGMI RS → GPU→leaf（多 leaf 时 leaf→spine→leaf）网内归约 → leaf 广播回 GPU → intra AG；消息通过 `FabricMessage.src_die/dst_die` 直达 switch Die，并带 `in_network_reduce` 标记，memio 追加 switch 归约延迟；
  - 多 rail：`_split_msg` 为 RDMA 大消息按 `n_rails` 条带化（`metadata.rail` / `stripe_index`），route 优先消费 `rail_hint`；
  - AllGather/ReduceScatter 新增 `ring` 逐步 phase；Broadcast 支持 `tree`。
- `l2_io/engine.py`：支持 `backend=python|cpp|auto`、`dcqcn`、`coherence`、`max_packets`；报告 metadata 增加 `engine`、`cpp_fallback_reason`、`dcqcn`、`coherence`、`in_network_reduce_msgs`；`plan_metadata` 透传 `inter_algo/rhd_mode/in_network_reduction/n_rails/sharp_*`。
- `CalibratedAnalyticCache.run_system_comm()` 继续作为既有标量 Oracle 的桥接入口，返回完整 `IoPerfReport`。

## 8. 第三轮深化（2026-12-16）

- `l2_io/engine.py`：`evaluate(..., algo="autotune"|autotune=True)` 运行时评估候选集合并选择 flow 档最快算法，metadata 输出 `autotune`；报告汇总 `sharp` 交换归约单元指标。
- `l2_io/collectives.py`：SHARP 消息经 `FabricMessage.src_die/dst_die` 路由到 leaf/spine；`_build_flows` 按 `(switch_die, slot % units_per_switch)` 插入 `switch_reduce` 虚拟链路。
- `io_cli.py`：新增 `--autotune`；`--algo autotune` 同义；保留 `--backend cpp|auto`、`--dcqcn`、`--io-cal-file` 等。
- `modules/microarch/python/cosim.py` 提供联合时间轴 co-sim，可与 `L2IoEngine.plan()` 生成的 `FabricMessageStream` 组合使用。
