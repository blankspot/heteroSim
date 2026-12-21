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
│   ├── hsim_fabric.h           # TopologyFabric 多跳路由、QoS VC0/VC1 隔离与 IF 原子串行化
│   └── main.cpp                # CLI 驱动、内置合成微基准与指标输出
├── config/
│   ├── calibration.json        # 硬件机理级标定参数（非按算子拟合）
│   └── calibration_io.json     # 独立 IO / 网络 / 一致性 / DCQCN / SHARP / 能耗标定参数（含 provenance）
├── python/
│   ├── runner.py               # MicroarchRunner：TraceJob -> MicroarchMetrics（含全部 fabric_telemetry 解析）
│   ├── analyzer.py             # 独立瓶颈分析与 cycle vs fast 对比器
│   ├── compute.py              # L1-compute：按 Die 评估 ComputeTrace
│   ├── memio.py                # L1-memio：Die 级内存/互联/网络仿真、一致性协议与 C++ 桥接
│   ├── cosim.py                # L1-cosim：联合计算/通信时间轴、scoreboard 与 packet 固定点反馈
│   ├── fabric_topology.py      # SystemTopology -> fabric_routes.json 导出器
│   ├── htr_memio_bridge.py     # .htr -> MemRequestStream/FabricMessageStream 翻译桥
│   └── cli.py                  # 独立 CLI 入口
└── tests/                      # regress.sh, baseline.json, test_microarch.py, test_io_enhancements.py 等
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
- **Topology 路由 Fabric（替换标量近似）**：`src/hsim_fabric.h` 新增 `TopologyFabric`，按 `(src_gpu,dst_gpu)` 消费 `python/fabric_topology.py` 从 `SystemTopology` 导出的路由表（xGMI3 直连或 IOD→PCIe→NIC→Leaf→(Spine)→Leaf→NIC→PCIe→IOD），逐跳建模 FIFO 串行化、MTU 分包 store-and-forward、credit 窗口与返还、基于排队时延的 ECN 标记、DCQCN 发送速率控制与 PFC 上游暂停，完成周期回写 `Done::t`。CLI：`--fabric-topology <routes.json>`（可选 `--fabric-dcqcn/--fabric-pfc` 覆盖 JSON 参数）；给出路由表时默认关闭核内聚合 xGMI 链路模型以避免重复计费（`--xgmi 1` 可同时保留）。输出 `[FabricTopology]` 聚合指标与 `[FabricLink]` 逐链路指标。
- **htr remote 地址生成（P0）**：`src/hsim_trace.h` 支持 `LD/ST/ASYNC/ATOMIC` 的 `peer=<gpu>` 修饰符、`ADDRSTREAM peer=<gpu>` 逐 wave 动态地址流，以及 `WAVE_FROM ... peer=<gpu>` 模板化 peer；模板/循环偏移统一经 `fold_remote_addr()` / `va_fold_off()` 在 VA 窗口内折叠，永不串入 `gpu << gpu_shift` home-GPU 字段，保证 `is_remote()` 与 `remote` 计数精确。`isa_extractor.py --htr-peer-attr` 可输出 `peer=` 形式（默认仍内嵌高位地址，保持既有轨迹逐位一致）。
- **P2 remote atomic / one-sided 同步**：`ATOMIC` 支持 `op=add|min|max|cas|swap|inc|dec|and|or|xor`、`dtype=i32|i64|f32|f64|f16x2|bf16x2`、`scope=device|system`（system 自动置 `sc1`）、`glc/slc/dlc`、`signal=<delta>`；`hsim_fabric.h::submit_atomic()` 按 `(dst_gpu, line)` 在 Infinity Fabric 原子单元串行化 RMW（请求 flit → 原子执行 → 响应 flit），符合 MI300/MI350 "all atomicRMW are forwarded out to the Infinity Fabric"；`hsim_core.h` 按 IF 能力表（整数/位运算、FP32 add、packed FP16/BF16 add、FP64 add/min/max）校验，不支持组合告警并降级为普通 RMW；`granularity=coarse`（或 `--coarse-granularity 1`）把 system-scope 降级为 device-scope。`python/htr_memio_bridge.py` 把同一 `.htr` 翻译为 `MemRequestStream/FabricMessageStream`（`kind=atomic`、`memory_order=seq_cst`、`coherence=moesi`、`fence`），复用 `memio.py` 的 MESI/MOESI、目录、Probe Filter 与原子竞争/CAS 回滚。
- **P3-A 事件驱动等待 + SDMA 引擎**：`hsim_core.h` 新增 signal 表、事件队列与 `BR_EVENT` 分支（`CBR <label> wait=<addr> until=<v> op=ge|eq|le|ne poll=<cyc> timeout=<cyc>`），wave 在分支处阻塞（`STALL_EVENT`）直到信号满足/轮询到期/超时；本地 `ST`（未知载荷视为满足）、`ATOMIC`（ADD delta）、SDMA 完成与 `--signal-events <json>` 外部注入都会触发唤醒；全部 wave 阻塞且无待触发事件、无超时时死锁保护强制唤醒。新增 `OP_SDMA/OP_SDMA_QUIET`（`SDMA <src> <dst> <nbytes> [peer=<gpu>] [signal=<addr>[:<val>]]`）建模 offload 拷贝引擎：doorbell 延迟、引擎串行化、远端 put 走拓扑 fabric，完成时写 signal/目标地址唤醒等待者；`SDMA_QUIET` 阻塞 wave 直到本 GPU 引擎排空。
- **Co-sim 周期时钟、Scoreboard 与 Packet 固定点反馈**：`python/cosim.py` + `src/hsim_cosim.h` 支持 `clock="us"|"cycle"`、`wait_flows`/`load_issue_us` 任务停顿统计以及 `fabric_fidelity="packet"` 迭代收敛反馈。
- **一致性完整性**：`python/memio.py` 新增有界目录硬件队列与背压、L0 region + L1 line 多级 Probe Filter 以及 `sc|tso|rcpc|relaxed` 内存一致性模型与观测违例检查。
- **QCN/PFC/交换机共享缓冲**：`python/memio.py` + `src/hsim_io_engine.h` 同步实现 QCN 状态机（active/fast_recovery/hyper_increase）、PFC 8 优先级隔离与 wait-for 环死锁检测、权威 `switch_dies` 共享缓冲池与 XOFF/XON 触发。

## 10. 第五轮增强：Scale-Up 因果同步、Fence、Persistent 领取、4 阶段 SDMA、QoS VC 与 NUNA（2026-12-21）

- **因果信号投递与空转快进**：`ST ... signal=<val>` 在 `apply_done()` 的真实到达周期 `d.t` 投递信号；当全部存活 wave 处于纯阻塞 `BR_EVENT` 时自动快进至下一个事件时刻。
- **显式 Fence 与脏 L2 回写**：新增 `OP_FENCE`（`FENCE scope=wg|agent|system sem=acq|rel|acq_rel`）；`CpuBackend::flush_xcd_l2_dirty()` 扫描并冲刷脏 L2 行至 `REQ_WB`，输出 `[Fence] ops/wb_lines/stall_cycles`。
- **Persistent Kernel 动态领取**：新增 `OP_CLAIM_TICKET` / `OP_CLAIM_TILE` 与 `--routing-plan <json>`，在单线程 `apply_done()` 按到达顺序确定性推进计数器与 XCD 分条带 tile，输出 `[Persistent] tickets/tiles`。
- **多引擎 4 阶段 SDMA 与扩展指令**：每 GPU `sdma_engines` 引擎池（默认 16，最早空闲调度），新增 `OP_SDMA_POLL`、`OP_SDMA_BCST`、`OP_SDMA_ATOMIC` 及 4 阶段参数（`--sdma-ctrl-cyc`/`--sdma-doorbell`/`--sdma-tlb-cyc`/`--sdma-signal-cyc`），输出 `[SDMAStages] ctrl/sched/copy/sync | bcst/atomic`。
- **QoS VC0/VC1 隔离**：`hsim_fabric.h` 支持 `qos_vc_isolation`（`--qos-vc-isolation 0|1`），按 `vc=lat` (VC0) 与 `vc=bulk` (VC1) 独立排队，输出 `[FabricQoS]`。
- **NUNA 多 IOD 路由与远端延迟分布**：`FabricFeedbackBackend` 新增 `--nuna-iods 2|4`、`--nuna-port-hash 0|1`、`--nuna-nps 1|2|4`、`--nuna-hop-cyc` 与 `--remote-lat-stats 1`，输出 `[NunaStats]` 与 `[RemoteLatency]`（min/p50/p99/max/dispersion）。
- **极端自检开关**：`--zero-io-limit 1` 与 `--force-peer-local 1`（所有新增开关默认 `0`，确保 7/7 golden 与窗口不变性完全一致）。
