# Layer 1 (`microarch`) 设计文档

## 1. 模块职责与技术栈边界

`modules/microarch` 是 HeteroSim-GPU 最底层的**硬件微架构与多卡互联物理仿真引擎**（C++17 / OpenMP / 可选 CUDA + Python 契约封装）。

- **负责**：
  - AMD CDNA3（MI300X / MI325X，gfx942）与 CDNA4（MI350X / MI355X，gfx950）单卡及 8-GPU xGMI3 微架构仿真；
  - Compute Unit 流水线（VALU / SFU / MFMA / LDS / VMEM / SALU / SMEM / BAR）、波前调度（GTO / LRR）、寄存器堆与 Operand Collector；
  - 存储层次与一致性：UTCL1 / UTCL2 地址翻译、L1 (TCP) / L2 (TCC) / Infinity Cache (MALL) / HBM3(E) FR-FCFS 调度与跨 IOD Fabric；
  - 节点内多卡 xGMI3 P2P / Atomic / System-Scope Coherency (`SC0` / `SC1`)；
  - SMU TDP 动态频率/功耗模型（DVFS）。
- **不负责**：
  - AMDGPU `.co` 二进制反汇编与 CFG 抽取（属于 Layer 2 `kernel_isa`）；
  - LLM 算子组合、框架调度、KV Cache 管理（属于 Layer 3 / Layer 4）。
- **依赖关系**：C++ 引擎零外部依赖；Python 封装仅依赖 `contracts/`。

---

## 2. 内部结构

```text
modules/microarch/
├── Makefile                    # 独立构建与不变量/黄金基线回归
├── src/
│   ├── hsim_model.h            # 核心数据结构、指令与数据平面状态定义
│   ├── hsim_arch.h             # 硬件架构预设（toy / mi300x* / mi325x* / mi350x* / mi355x*，共 13 档）
│   ├── hsim_calibration.h      # 经验标定参数结构体与 JSON 加载器（与纯架构常量隔离）
│   ├── hsim_backend.h          # CPU Data-Plane 后端、SharedCycleClock 与 CycleFabric/FabricFeedbackBackend
│   ├── hsim_gpu.cu             # CUDA Data-Plane 后端
│   ├── hsim_core.h             # 窗口并行时间步进调度与流水线核心循环
│   ├── hsim_trace.h            # .htr 指令流与 rocprofv3 动态地址流加载器
│   ├── hsim_io_engine.h        # C++ Die 级 flow/packet IO 仿真与 DCQCN/QCN/PFC/共享缓冲引擎
│   ├── hsim_cosim.h            # C++ 联合 compute/comm 时间轴与 scoreboard/cycle-clock 引擎
│   └── main.cpp                # CLI 驱动、内置合成微基准与指标输出
├── config/
│   ├── calibration.json        # 硬件机理级标定参数（非按算子拟合）
│   └── calibration_io.json     # 独立 IO / 网络 / 一致性 / DCQCN / SHARP / 能耗标定参数（含 provenance）
├── python/
│   ├── runner.py               # MicroarchRunner：TraceJob -> MicroarchMetrics
│   ├── analyzer.py             # 独立瓶颈分析与 cycle vs fast 对比器
│   ├── compute.py              # L1-compute：按 Die 评估 ComputeTrace
│   ├── memio.py                # L1-memio：Die 级内存/互联/网络仿真、一致性协议与 C++ 桥接
│   ├── cosim.py                # L1-cosim：联合计算/通信时间轴、scoreboard 与 packet 固定点反馈
│   └── cli.py                  # 独立 CLI 入口
└── tests/                      # regress.sh, baseline.json, test_microarch.py 等
```

---

## 3. 双模式设计（`cycle` vs `fast`）

| 维度 | `cycle` 模式（严格基于工作机制） | `fast` 模式（实测校准快速仿真） |
| :--- | :--- | :--- |
| **底层开关** | `--fidelity cycle`（可配合 `--no-cal` 做纯白皮书架构实验） | `--fidelity fast` + `config/calibration.json` |
| **核心物理机制** | 精细建模 VGPR 4-Bank 读写端口冲突、Operand Collector 队列阻塞、SIMT 分支发散、FR-FCFS HBM Bank 行缓冲命中/冲突与精细 Scoreboard 停顿 | 聚合级流水线与记分牌模型，叠加基于 Chips&Cheese MI300X 指针追踪与 ROCm 微基准标定的子路径延迟及 SMU DVFS 功率模型 |
| **典型宿主机耗时** | 约 `2.5×–4×` 于 `fast` 模式 | 较快，适合被上层高频调用 |
| **适用场景** | 微架构瓶颈归因、指令调度/Bank 冲突验证、新硬件微架构探索 | 面向真实芯片测试结果对齐、大规模算子扫参 |

---

## 4. 数据契约（`contracts/schemas.py`）

- **输入：`TraceJob`**
  - `arch`: 架构预设（如 `mi300x-hf`, `mi300x-8g`, `mi355x-hf`）
  - `mode`: `"cycle" | "fast"`
  - `htr_path` 或 `workload`: 外部 `.htr` 轨迹文件或内置微基准名
  - `backend` (`"cpu" | "gpu"`), `threads`, `cal_file`, `no_cal`, `extra_args`
- **输出：`MicroarchMetrics`**
  - `cycles`, `wall_us`, `dvfs_freq_ghz`, `power_w`, `insts`, `ctas`, `reqs`, `ipc`
  - 缓存层次与微架构计数器：`l1_hit/merge/miss/bypass`, `l2_hit/merge/wb`, `ic_hit`, `hbm`, `remote`, `utcl1_hit_pct`, `utcl2_hit_pct`, `sqc_hit_pct`, `sl1_hit_pct`, `simt_div`, `oc_dispatched`, `rf_rd_bank_conflicts`, `rf_wb_bank_conflicts`
  - 停顿、指令构成与宿主机指标：`stalls`, `inst_mix`, `roofline`, `host_engine_ms`, `elapsed_host_s`, `raw_stdout`

---

## 5. 独立 Code Review 检查清单

1. **确定性与因果不变量**：修改 `hsim_core.h` / `hsim_backend.h` 后必须通过 `make -C modules/microarch check-invariance`，保证不同 `--window`、不同 `--threads`、`--sym 0/1` 下周期与内存计数器完全一致。
2. **架构常量与经验标定分离**：硬件白皮书规格放 `hsim_arch.h`，经验标定系数必须放 `hsim_calibration.h` + `config/calibration.json` 并保证 `--no-cal` 可一键清零。
3. **CPU / CUDA 后端一致性**：修改数据平面逻辑时需同时检查 `hsim_backend.h` 与 `hsim_gpu.cu`。
4. **零向上依赖**：`modules/microarch/` 禁止 import `kernel_isa`、`framework_graph`、`serving` 或 `orchestrator`。

---

## 6. L1-compute / L1-memio 子模块（P0–P3）

为把计算与 IO 以 Die 为边界解耦，Layer 1 在既有 C++ 周期级内核仿真之外新增两个 Python 子模块：

- `python/compute.py`（**L1-compute**）：消费 `contracts.ComputeTrace`，按 `precision` 峰值算力、效率、group 并发与目标 XCD 计算每 Die busy/util 与算子时间线；C++ `heterosim_cpu` + `runner.py` 继续作为逐 kernel 周期级计算后端。
- `python/memio.py`（**L1-memio**）：消费 `contracts.SystemTopology`、`MemRequestStream`、`FabricMessageStream`，实现 per-XCD L2 slice / per-IOD HBM 通道、XCD↔IOD SDF、PCIe、xGMI3、RDMA leaf/spine 路由；支持 flow 级 FIFO 与 packet 级 store-and-forward（MTU 分包、credit 流控、ECN/PFC 指标），输出 `IoPerfReport`。

详细契约与参数见 `docs/IO_NETWORK_DESIGN.md`。

## 7. C++ IO Trace 引擎与标定（第二轮）

- `src/hsim_io_engine.h`：C++ 加速的 die-aware flow/packet IO 引擎，输入由 `SystemTopology + MemRequestStream/FabricMessageStream` 经 Python 桥解析路由后的 JSON trace（`flows[].edges[]`、MTU/credit/带宽/延迟、`extra_us`），输出 `makespan_us / flow_latencies / flow_ends / links / dcqcn`。事件语义与 `modules/microarch/python/memio.py` 对齐（含 CREDIT 窗口、ECN/PFC、DCQCN 的 FLOW_SEND/CNP/ACK 事件）。入口：`heterosim_cpu --io-stream <trace.json> --io-fidelity flow|packet --io-out <out.json>`。
- `config/calibration_io.json`：独立 IO/网络标定文件，覆盖 SDF lane/带宽、xGMI、PCIe/NIC 有效效率、NIC/switch 延迟、一致性协议延迟、DCQCN、SHARP 与链路能耗参数，并为每项记录 `provenance`；由 `contracts/topology.py` 加载并写入 `SystemTopology.metadata.io_calibration`（SHA-256 可审计）。

## 8. 第三轮深化子模块（2026-12-16）

- `src/hsim_cosim.h`：联合 compute/comm co-sim 引擎，输入 `compute_tasks`（支持 `duration_us` 或 `cycles`/`freq_ghz`）与 `flows`（`attached`/`depends_on`/任务 `flows_start`/`flows_end`），在单一事件时间轴执行任务与 flow-level 链路时序，输出 overlap/exposed/serial/speedup 与任务/flow 时间线。CLI：`heterosim_cpu --cosim-stream <json> --cosim-out <json>`。
- `python/cosim.py`：`tasks_from_compute_trace()`（支持 `cycles_by_gpu`）、`build_cosim_trace()`（`flow_launch=after_compute|concurrent|manual`、`sync_after_comm`、`flow_deps`）、`simulate_cosim(..., backend=python|cpp|auto)`、`format_cosim_markdown()`。
- `python/memio.py`：MESI/MOESI 状态机、目录分片/溢出、Probe Filter、原子内存序/竞争/回滚、大块流水折算；概率 ECN/动态 α/CNP 抑制/PFC pause 帧与 watchdog；SHARP `switch_reduce` 虚拟归约单元；自适应 rail 负载选择与故障回退。
- `config/calibration_io.json`：新增 coherence/dcqcn/sharp/energy 细项；`tools/calibrate_io.py` 可把硬件微基准写入 provenance=`microbenchmark`。

## 9. 第四轮深化子模块（2026-12-16）

- **Cycle 级 Fabric→Scoreboard 反馈**：`src/hsim_backend.h` 新增 `SharedCycleClock`、`CycleFabric` 与 `FabricFeedbackBackend`（CLI：`--fabric-feedback <bw_gbps>,<lat_us>,<credit_bytes>,<mtu>`），将远程内存请求的 packet/credit 延迟直接反馈至内核 wave scoreboard。
- **Co-sim 周期时钟、Scoreboard 与 Packet 固定点反馈**：`python/cosim.py` + `src/hsim_cosim.h` 支持 `clock="us"|"cycle"`、`wait_flows`/`load_issue_us` 任务停顿统计以及 `fabric_fidelity="packet"` 迭代收敛反馈。
- **一致性完整性**：`python/memio.py` 新增有界目录硬件队列与背压、L0 region + L1 line 多级 Probe Filter 以及 `sc|tso|rcpc|relaxed` 内存一致性模型与观测违例检查。
- **QCN/PFC/交换机共享缓冲**：`python/memio.py` + `src/hsim_io_engine.h` 同步实现 QCN 状态机（active/fast_recovery/hyper_increase）、PFC 8 优先级隔离与 wait-for 环死锁检测、权威 `switch_dies` 共享缓冲池与 XOFF/XON 触发。
