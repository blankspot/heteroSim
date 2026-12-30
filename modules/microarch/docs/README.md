# Layer 1 (`microarch`) 设计与使用指南

## 1. 模块职责与边界

`modules/microarch` 是 HeteroSim 最底层的**硬件微架构与多卡互联物理仿真引擎**（纯 C++17 / OpenMP + Python 契约封装）。

- **负责**：
  - AMD CDNA3（MI300X / MI325X，`gfx942`）与 CDNA4（MI350X / MI355X，`gfx950`）单卡及 8-GPU xGMI3 微架构仿真；
  - CU 流水线（VALU / SFU / MFMA / LDS / VMEM / SALU / SMEM / BAR）、波前调度（GTO / LRR）、VGPR 4-Bank 端口与 Operand Collector；
  - 存储层次与一致性：UTCL1 / UTCL2、L1（TCP）/ L2（TCC）/ Infinity Cache（MALL）/ HBM3(E) FR-FCFS 与跨 IOD Fabric；
  - 多卡互联与 IO 引擎：`TopologyFabric` 多跳路由、`FabricFeedbackBackend`、4 传输域（`local` / `xgmi` / `rdma` / `host`）、因果同步/Fence/Persistent 动态领取、4 阶段 SDMA、QoS VC0/VC1 隔离与 NUNA 多 IOD 路由；
  - Python 契约桥：`L1-compute`、`L1-memio`、`L1-cosim`、`.htrb` v2 编解码与常驻 `--server` 进程池。
- **不负责**：AMDGPU `.co` 反汇编与 CFG 抽取（Layer 2 `kernel_isa`）、框架调度与 KV Cache（Layer 3 / Layer 4）。
- **依赖关系**：C++ 引擎零外部依赖；Python 封装仅依赖 `contracts/`（零向上依赖）。

---

## 2. 目录结构

```text
modules/microarch/
├── Makefile                    # 独立构建、黄金基线与不变性回归
├── src/
│   ├── hsim_model.h            # 核心数据结构、指令与数据平面状态定义
│   ├── hsim_arch.h             # 硬件预设（toy / mi300x* / mi325x* / mi350x* / mi355x*）
│   ├── hsim_calibration.h      # 经验标定参数结构体与 JSON 加载器
│   ├── hsim_backend.h          # CpuBackend 7-Stage 数据平面、SharedCycleClock 与 FabricFeedbackBackend
│   ├── hsim_core.h             # 窗口并行时间步进、事件因果队列与 CU 流水线核心
│   ├── hsim_trace.h            # HTR v2 文本流、.htrb v2 mmap 零拷贝加载与动态地址流
│   ├── hsim_io_engine.h        # C++ Die 级 flow/packet IO 与 DCQCN/QCN/PFC/共享缓冲引擎
│   ├── hsim_cosim.h            # C++ 联合 compute/comm 时间轴与 scoreboard/cycle-clock 引擎
│   ├── hsim_fabric.h           # TopologyFabric 多跳路由、QoS VC0/VC1 与 IF 原子串行化
│   └── main.cpp                # CLI 驱动、--server 常驻 NDJSON 协议与自动 OMP 线程上限
├── config/
│   ├── calibration.json        # 硬件机理级标定参数（非按算子拟合）
│   └── calibration_io.json     # 独立 IO/网络/一致性/DCQCN/能耗标定（含字段级 provenance）
├── python/
│   ├── runner.py               # MicroarchRunner、MicroarchServerPool 与 SimulationTimeoutError(7200s)
│   ├── analyzer.py             # 独立瓶颈分析与 cycle vs fast 对比器
│   ├── compute.py              # L1-compute：按 Die 评估 ComputeTrace
│   ├── memio.py                # L1-memio：Die 级内存/互联/一致性/DCQCN/PFC 仿真与 C++ 桥接
│   ├── cosim.py                # L1-cosim：联合计算/通信时间轴与 packet 固定点反馈
│   ├── fabric_topology.py      # SystemTopology -> fabric_routes.json 导出器
│   ├── htr_memio_bridge.py     # .htr -> MemRequestStream / FabricMessageStream 翻译桥
│   ├── htrb_codec.py           # .htrb v2 二进制编解码（64B 对齐，仅支持 v2）
│   └── cli.py                  # 独立 CLI 入口
└── tests/                      # regress.sh, check_golden.py, test_microarch.py, test_io_enhancements.py,
                                # test_htrb_v2_and_sdma_det.py, test_server_and_htrb_accel.py,
                                # test_z2_z3_bit_exact.py, test_layer2_accel_accuracy.py 等
```

---

## 3. 核心架构与当前机制

### 3.1 双模式与数据契约

| 维度 | `cycle` 模式（`--fidelity cycle`） | `fast` 模式（`--fidelity fast` + `calibration.json`） |
| :--- | :--- | :--- |
| **物理机制** | 精细建模 VGPR 4-Bank 读写端口冲突、Operand Collector、SIMT 分支发散、FR-FCFS 行缓冲与 Scoreboard 停顿 | 聚合级流水线与记分牌，叠加基于微基准标定的子路径延迟及 SMU DVFS 模型 |
| **适用场景** | 微架构瓶颈归因、Bank 冲突/调度验证、新微架构探索 | 真实芯片对齐与大规模算子扫参（可配合 `--no-cal` 使用纯规格参数） |

- **输入契约 `TraceJob`**：`arch`, `mode`, `htr_path`/`workload`, `backend` (`cpu`), `threads`, `cal_file`, `no_cal`, `extra_args`。
- **输出契约 `MicroarchMetrics`**：`cycles`, `wall_us`, `dvfs_freq_ghz`, `power_w`, `insts`, `ctas`, `reqs`, `ipc`, 缓存/翻译/Bank 计数器、`stalls`, `inst_mix`, `roofline`, `fabric_telemetry`, `host_engine_ms`, `elapsed_host_s`, `raw_stdout`。

### 3.2 HTR v2 IR 与 `.htrb` v2 零拷贝格式

- **HTR v2**：以 `HEADER schema_ver=2 arch=... gpus=... grid=... block=...` 开头，支持：
  - `peer=<gpu>` 显式远端目标与 `ADDRSTREAM peer=<gpu>` 逐 wave 动态地址流（通过 `fold_remote_addr()` 在 VA 窗口内折叠，防止串入 home-GPU 高位）；
  - `ATOMIC`（`op=add|min|max|cas|swap|inc|dec|and|or|xor`、`dtype=i32|i64|f32|f64|f16x2|bf16x2`、`scope=device|system`、`signal=`），在 `TopologyFabric::submit_atomic()` 中按 `(dst_gpu, line)` 于 Infinity Fabric 原子单元串行化 RMW，并按 IF 能力表校验；
  - 因果事件等待 `BR_EVENT`（`CBR <label> wait=<addr> until=<v> op=ge|eq|le|ne poll=<cyc> timeout=<cyc>`）与 `ST ... signal=<val>` 在 `apply_done()` 真实到达周期投递唤醒；
  - 显式 `FENCE scope=wg|agent|system sem=acq|rel|acq_rel`（触发 `CpuBackend::flush_xcd_l2_dirty()` 脏行回写）；
  - Persistent 动态领取 `CLAIM_TICKET` / `CLAIM_TILE`（配合 `--routing-plan <json>`）；
  - 4 阶段多引擎 SDMA（默认每 GPU 16 引擎）：`SDMA`、`SDMA_QUIET`、`SDMA_POLL`、`SDMA_BCST`、`SDMA_ATOMIC`（`ctrl`/`sched`/`copy`/`sync`）；
  - QoS 虚通道标签 `vc=lat`（VC0）/ `vc=bulk`（VC1）与正交 7 类访存语义标签 `mclass=act|weight|moe_weight|kv_cache|meta_scale|symm_data|symm_flag|host_io`、`mtype=rw|cc|nc|uc`。
- **`.htrb` v2**：仓库**仅支持 `.htrb` v2**（magic `HTRB`，version `2`，64 字节对齐 POSIX `mmap` 零拷贝加载）；legacy v1 已彻底删除并在加载时显式拒绝。

### 3.3 7-Stage 数据平面、访存与通信耦合建模、确定性与 Fabric/NUNA 遥测

- `CpuBackend::advance()` 采用两级线性时间桶排序与无锁 OpenMP 分域并行，确保不同 `--window`、`--threads` 与 `--sym` 下周期、`mem_class_telemetry` 与内存计数器 Bit-Exact 一致。
- **7 类 `mem_class` 耦合遥测与共享争用**：L2 / MALL / HBM FR-FCFS 均透传 `mem_class` 并统计每类命中率、HBM 行命中与读写切换 (`hbm_wr_drain_turns`)、8×8 跨类别驱逐矩阵 (`l2_evict_matrix` / `ic_evict_matrix`)；跨 IOD 的本地流量与 xGMI 出入流量共享同一 IOD SDF Ring 队列，真实耦合计算访存与集合通信带宽/排队时延。
- **因果同步安全**：`signal_write()` 采用 64 位饱和加且普通无 `signal=` 存储不再覆写 `signal_val_` 为 `UINT64_MAX`，彻底杜绝 `UINT64_MAX + 1 == 0` 溢出死锁；`force_wake_deadlock()` 同时覆盖 `ev_wait + at_barrier` 混合阻塞。
- **4 传输域**：`local` / `xgmi` / `rdma` / `host`（无网内归约专用域）。
- **`TopologyFabric`**：通过 `--fabric-topology <routes.json>` 接入逐跳 FIFO、MTU store-and-forward、credit 流控、ECN/DCQCN/PFC、`--qos-vc-isolation`（`[FabricQoS]`）；给出路由表时同步关闭核内聚合 xGMI（`c_sim.fabric_topo_en=1, c_sim.xgmi_en=0`）避免重复计费（`--xgmi 1` 可强制保留）。
- **NUNA 多 IOD 与延迟分位数**：`FabricFeedbackBackend` 支持 `--nuna-iods 2|4`、`--nuna-port-hash 0|1`、`--nuna-nps 1|2|4`、`--nuna-hop-cyc`、`--remote-lat-stats 1`，输出 `[NunaStats]` 与 `[RemoteLatency]`（min/p50/p99/max/dispersion）。
- **极端自检开关**：`--zero-io-limit 1` 与 `--force-peer-local 1`（所有新增开关默认 `0`，保证 7/7 golden 与不变性零偏移）。

### 3.4 L1-compute、L1-memio 与 L1-cosim

- `python/compute.py`（L1-compute）：消费 `ComputeTrace`，按 `precision` 峰值算力、效率与 XCD 并发输出每 Die busy/util。
- `python/memio.py` + `src/hsim_io_engine.h`（L1-memio）：per-XCD L2 slice、per-IOD HBM、SDF、PCIe、xGMI3、RDMA leaf/spine；支持 `flow`/`packet`、MESI/MOESI/directory/snoop、有界目录队列、L0+L1 Probe Filter、`none|relaxed|sc|tso|rcpc` 内存序与违例检测、概率 ECN/动态 α/QCN 状态机/PFC 8 优先级死锁检测与交换机共享缓冲池。
- `python/cosim.py` + `src/hsim_cosim.h`（L1-cosim）：单事件时间轴联合 compute task 与 fabric flow，支持 `clock="us"|"cycle"`、`wait_flows`/`load_issue_us` 停顿与 `fabric_fidelity="packet"` 迭代收敛反馈。

### 3.5 加速与超时保护

- **零损加速**：`heterosim_cpu --server` 常驻 NDJSON worker daemon（`MicroarchServerPool`）、Ready-Bitmask / `next_event_horizon` 精确跳步、无锁分域并行与线性时间桶、`.htrb` v2 零拷贝与 auto-OMP 线程上限。
- **可选微损开关**（默认关闭）：M1 稳态循环早停、M2 CTA/XCD 缩减、M4 `--fast-window`。
- **算子超时报错**：`runner.py` 定义 `DEFAULT_OPERATOR_SIM_TIMEOUT_S = 7200` 与 `SimulationTimeoutError`，超时立即终止子进程并向上快速失败抛出。

---

## 4. 构建、CLI、Python API 与验证

### 4.1 构建与回归

```bash
# 构建 CPU 主引擎与因果检查引擎（产物不入库，已列入 .gitignore）
make -C modules/microarch -j$(nproc) heterosim_cpu heterosim_cpu_chk

# 黄金基线与窗口/线程/对称性不变性
make -C modules/microarch check-invariance check-golden

# Python 单元测试与加速/一致性测试
python3 -m unittest modules/microarch/tests/test_microarch.py \
  modules/microarch/tests/test_io_enhancements.py \
  modules/microarch/tests/test_htrb_v2_and_sdma_det.py \
  modules/microarch/tests/test_server_and_htrb_accel.py \
  modules/microarch/tests/test_z2_z3_bit_exact.py \
  modules/microarch/tests/test_layer2_accel_accuracy.py

# 标定 ±10% 灵敏度与内存安全检查
make -C modules/microarch sensitivity asan ubsan
```

### 4.2 CLI 常用示例

```bash
# 1. cycle 模式运行内置微基准并输出瓶颈分析
python3 -m modules.microarch.python.cli \
  --mode cycle --arch mi300x-hf --workload moe-decode \
  --out runs/ma_cycle.json --analyze \
  -- --xcds 2 --cus 4 --experts 8 --tokens 8 --topk 2

# 2. 同屏对比 cycle 与 fast 模式
python3 -m modules.microarch.python.cli \
  --mode cycle --arch mi300x-hf --workload moe-decode \
  --compare-modes --analyze --report-md runs/ma_compare.md

# 3. 带 4 阶段 SDMA / QoS VC / NUNA 的外部 .htr 轨迹
./modules/microarch/heterosim_cpu --arch mi300x-8g --fidelity fast --threads 2 \
  --trace comm.htr --fabric-topology /tmp/fabric_routes.json \
  --routing-plan /tmp/routing_plan.json \
  --sdma-engines 16 --sdma-ctrl-cyc 300 --sdma-doorbell 1800 \
  --sdma-tlb-cyc 450 --sdma-signal-cyc 900 \
  --qos-vc-isolation 1 --nuna-iods 4 --nuna-port-hash 0 --nuna-nps 1 \
  --nuna-hop-cyc 60 --remote-lat-stats 1

# 4. 直接运行 C++ IO trace 引擎与 Co-Sim trace 引擎
./modules/microarch/heterosim_cpu --io-stream trace.json --io-fidelity packet --io-out io_out.json
./modules/microarch/heterosim_cpu --cosim-stream cosim.json --cosim-out cosim_out.json
```

主要 Python CLI 参数：`--mode`（`cycle|fast`）、`--arch`、`--workload`、`--trace`、`--threads`、`--bin`、`--cal-file`、`--no-cal`、`--extra`、`--out`、`--analyze`、`--compare-modes`、`--report-md`。

### 4.3 Python API 速查

```python
from contracts import build_system_topology, ComputeTrace, ComputeOp, MemRequestStream, MemRequest, FabricMessageStream, FabricMessage
from modules.microarch.python import run_compute_trace, simulate_memio, simulate_cosim
from modules.microarch.python.htr_memio_bridge import htr_to_streams, evaluate_htr_memio

topo = build_system_topology("mi355x", gpus=8)  # 自动加载 calibration_io.json
comp = run_compute_trace(ComputeTrace(ops=[ComputeOp(op_id="gemm", op_type="gemm", m=4096, n=4096, k=7168, precision="fp8")]), topo)
mem = simulate_memio(topo, mem_stream=MemRequestStream(requests=[
    MemRequest(req_id="r0", bytes=256, target="hbm", kind="read", source_gpu=0, source_die="gpu0-xcd0", coherence="moesi", metadata={"address": 0x10000}),
]), fidelity="packet", backend="auto", dcqcn=True)
fs = FabricMessageStream(messages=[FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=2*1024*1024, protocol="xgmi")])
cosim = simulate_cosim(topo, compute_tasks=[{"task_id": "t0", "gpu": 0, "duration_us": 40.0, "wait_flows": ["msg:m0"]}],
                       fabric_stream=fs, flow_launch="manual", clock="cycle", fabric_fidelity="packet")
```

---

## 5. Code Review 检查清单

1. **确定性与因果不变量**：修改 `hsim_core.h` / `hsim_backend.h` 后必须通过 `check-invariance` 与 `check-golden`。
2. **规格与标定隔离**：硬件白皮书规格放 `hsim_arch.h`，经验标定放 `hsim_calibration.h` + `config/calibration.json`（`--no-cal` 可清零）。
3. **仅支持 `.htrb` v2**：新增 HTR 字段需同步更新 `hsim_trace.h` 与 `python/htrb_codec.py`。
4. **零向上依赖**：禁止 import `kernel_isa`、`framework_graph`、`serving` 或 `orchestrator`。

系统总体架构、加速方案与真机标定手册见 [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)。

---

## 深度实现解析：L1 HTR IR 语义规范、ABI 内存布局与 `.htrb` v2 零拷贝加载（整合自 Full-Cycle 深度文档）

本章以代码基线 `HEAD 3d18e8e` 为准，审计 HeteroSim L1 前端表示层（`modules/microarch/src/hsim_model.h`、`hsim_core.h`、`hsim_trace.h`、`main.cpp`）的核心结构体精确 ABI 内存布局、增强型 HTR（HeteroSim Trace IR）指令语义、多流程序加载器、`.htrb` v2 二进制零拷贝加载机制以及 `--server` 守护入口的资源隔离设计。

### 6.1 核心结构体精确 ABI 内存布局

L1 控制面与 L1 数据面（CPU/CUDA）之间，以及 `.htrb` 二进制磁盘格式与内存池之间，均依赖严格定长、可平凡拷贝（`std::is_trivially_copyable`）的 POD/聚合布局。下表数值已于当前基线通过 `g++ -std=c++17` 编译实测校验。

| 结构体 | 源码位置 | `sizeof` | `alignof` | `trivially_copyable` | 关键设计约束与字段摘要 |
|---|---|---:|---:|:---:|---|
| `Inst` | `modules/microarch/src/hsim_model.h:428-448` | **48 B** | 8 B | 是 | 热路径指令：`op`(1B)、5×宽度(5B)、`inst_bytes`/`exec_flags`(2B)、`nlines`(2B)、`dst/dst1/src0..3`(12B)、`aux`/`byte_pc`(8B)、`addr`(8B)、`ext_idx`(4B)；`static_assert(sizeof <= 48)` |
| `InstExt` | `modules/microarch/src/hsim_model.h:406-425` | **80 B** | 8 B | 是 | 冷路径扩展元数据：`wait_val`/`sdma_src`/`sdma_signal_addr`/`sdma_signal_val`/`dst_addr2`(40B)、`wait_timeout`/`claim_lbl0..2`/`claim_limit`/`claim_stride`(24B)、`wait_poll`/`peer_gpu2`(4B)、5×语义枚举字节(5B) + 尾部对齐填充(7B) |
| `MemReq` | `modules/microarch/src/hsim_model.h:457-474` | **48 B** | 8 B | 是 | 控制面→数据面请求：`addr`/`gseq`/`dep`(24B)、`t`/`ctx_id`(8B)、`cu`(2B)、`kind/stage/level/wb/flags/iod_rem/vc_class/domain`(8B)、`io_scale_x16`(2B) + 2B 隐式填充 + `arrive_t`(4B) = 48 B（注意注释未单列 2B 填充，实测 48 B 无误） |
| `Done` | `modules/microarch/src/hsim_model.h:476-485` | **24 B** | 8 B | 是 | 数据面→控制面回包：`gseq`(8B)、`t`/`ctx_id`(8B)、`level/remote/wb/iod_rem`(4B)、`arrive_t`(4B，填满原尾部 4B padding，保持 8B 对齐) |
| `AddrRegion` | `modules/microarch/src/hsim_model.h:270-275` | **24 B** | 8 B | 是 | `REGION` 内存域声明：`base`(8B)、`size`(8B)、`domain`(1B)、`gpu`(2B，`-1` 表示未绑定) + 对齐填充(5B) |
| `WaveBinding` | `modules/microarch/src/hsim_core.h:40-48` | **112 B** | 8 B | 是 | 模板实例绑定参数：`kMaxGrps=8`；`offs[8]`(64B)、`grp_peers[8]`(16B)、`grp_scale_x16[8]`(16B)、`flag_off`(8B)、`peer`(2B)、`active`(1B) + 尾部填充(5B) |
| `HtrbV2Header` | `modules/microarch/src/hsim_trace.h:198-212` | **64 B** | 8 B | 是 | `.htrb` v2 固定文件头：`magic[4]`(`HTRB`)、`version`/`flags`(4B)、`inst_size`/`ext_size`/`n_phases`/`n_tmpls`/`n_wgs`/`reserved`(24B)、`inst_sec_off`/`ext_sec_off`/`meta_sec_off`/`file_bytes`(32B)；`static_assert(sizeof == 64)` |
| `CacheLine` | `modules/microarch/src/hsim_model.h:490-494` | **16 B** | 8 B | 是 | L2/MALL 行状态：`tag`(8B)、`last_use`(4B，bit 31 为 `DIRTY_BIT`)、`ready`(4B) |
| `BankState` | `modules/microarch/src/hsim_model.h:503-510` | **32 B** | 8 B | 是 | HBM Bank 状态：`open_row`(8B)、`free_at/last/last_wr/act_t/hit_streak`(20B) + 4B 填充 |
| `HbmChanState` | `modules/microarch/src/hsim_model.h:512-522` | **64 B** | 8 B | 是 | HBM3 通道状态：精确占满单条 64B 缓存行，含 1/16-cycle `bus_free_subtick` 与 FR-FCFS 写排空位 |
| `XgmiLinkState` | `modules/microarch/src/hsim_model.h:524-531` | **2072 B** | 8 B | 是 | xGMI3 链路状态：`next_subtick`(8B)、`cred_ring[512]`(2048B)、4×`uint32_t`(16B) |

**冷热分离与ABI守卫机制**：
- **输入**：编译器/提取器构造的指令流与元数据。
- **内部实现**：`Inst` 仅保留控制面逐拍取指/依赖检查/发射所需的 48B 热字段；仅在 `CBR wait=`、`ATOMIC`、`SDMA*`、`CLAIM_*` 或显式 `signal=` 出现时，才向 `WaveTemplate::exts` 或 `Workgroup::wave_exts` 追加 `InstExt` 并回填 `Inst::ext_idx`。`hsim_model.h:449-451` 对 `Inst`、`InstExt` 施加了 `std::is_trivially_copyable` 静态断言，`hsim_trace.h:213` 对 `HtrbV2Header` 施加了 `sizeof == 64` 断言；同时 `parse_htrb_v2_buffer()`（`hsim_trace.h:565`）在加载期校验 `h.inst_size == sizeof(Inst)` 与 `h.ext_size == sizeof(InstExt)`，彻底阻断跨版本 ABI 错位静默解析。
- **输出**：可直接落盘为连续 Flat Pool、并由 POSIX `mmap()` 按原生指针类型重解释的二进制指令数组。

`Inst::exec_flags`（1B）与 `Inst::aux`（4B）复用位域编码以维持 48B 上限：

- `exec_flags`：bit 0 = `EXEC_DIV`（分歧分支）、bit 1 = `EXEC_RECONV`（重汇聚点）、bit 2 = `EXEC_VC_BULK`（`0=VC_LATENCY` / `1=VC_BULK`）、bits 3..5 = `MemDomain`（`0=DOM_AUTO`..`4=DOM_HOST`）。
- `mem_aux()`（`hsim_model.h:61-66`）：bits 0..15 = `line_stride`、bits 16..17 = `MemPattern`、bits 18..23 = `gather_k`（1..63）、bits 24..31 = `MemFlags`（`MEM_SC0`/`MEM_SC1`/`MEM_NT`/`MEM_PARTIAL`）。
- `lds_aux()`（`hsim_model.h:44-49`）：bits 0..15 = `word_stride`、bits 16..17 = `LdsWidth`、bits 18..19 = `MemPattern`、bits 20..25 = `gather_k`。
- `branch_aux()`（`hsim_model.h:354-356`）：bits 0..23 = `target_pc`（16M 指令寻址上限）、bits 24..27 = `BranchMode`（`BR_PROB`/`BR_LOOP`/`BR_MASK`/`BR_EVENT`）。

### 6.2 增强 HTR IR 原语总表

`hsim_trace.h:908-1710` 定义了完整的文本 HTR IR 语法及降级（lowering）规则。下表按语义分层汇总全部核心原语：

| 分类 | 原语 / 语法 | 目标 `Op` / 结构 | 关键修饰符与内部语义 |
|---|---|---|---|
| **元信息与地址域** | `HEADER k=v ...` | `TraceHeader` | 支持 `schema_ver`/`arch`/`name`/`grid`/`block`/`waves_per_wg`/`gpus`/`k_tile_scale` |
| | `REGION <base> <size> [domain=...] [gpu=<g>]` | `AddrRegion` | 声明虚拟地址段所属传输域（`local/xgmi/rdma/host`）及默认归属 GPU |
| **模板与工作组** | `TEMPLATE <name>` ... `ENDTEMPLATE` | `WaveTemplate` | 抽取共享指令骨架并记录每条 VMEM 指令的 `addr_grps`（`0..7`，非 VMEM 为 `255`） |
| | `WAVE_FROM <name> [offs=...] [peers=...] [scales=...] [flag_off=...] [peer=...]` | `WaveBinding` | 零拷贝引用 `WaveTemplate` 并绑定最多 `kMaxGrps=8` 组地址偏移、目标 GPU 与 1/16 定点 IO 缩放（`grp_scale_x16`） |
| | `WG [gpu=...] [xcd=...] [vgprs=...] [sgprs=...] [lds=...] [granularity=coarse] [io_scale=...]` ... `ENDWG` | `Workgroup` | 定义 CTA 驻留、硬件占用资源（驱动 `occ_en`）、粗粒度内存语义（`granularity=coarse`）与代表 CTA IO 放大系数 |
| **访存与 LDS** | `LD <addr> <nl> [dst] [s0] [s1] ...` | `OP_LD` | 支持 `nt`/`slc`（`MEM_NT`）、`sc0`/`glc`（`MEM_SC0`）、`sc1`（`MEM_SC1`）、`stride=`、`grp=0..7`、`peer=`、`domain=`、`vc=`、`pattern=`、`signal=` |
| | `ST <addr> <nl> [s0] [s1] ...` | `OP_ST` | 与 `LD` 共享修饰符；`signal=` 设置 `has_explicit_signal=1` 以触发因果送达 |
| | `ASYNC <addr> <nl> ...` | `OP_CP_ASYNC` | 全局内存异步直写 LDS（绕过 VGPR 返回端口 `l1_vgpr_cpl`） |
| | `LDS <stride> [b32\|b64\|r128\|w128] [pattern=...] [dst] [s0] [s1]` | `OP_LDS` / `OP_LDS_ATOMIC` | 编码字步长、CDNA3/4 带宽模式与访存模式，驱动 `lds_cycles_cdna3()` bank 冲突建模 |
| **动态地址与模式** | `pattern=coalesced\|strided\|gather[(K)]\|broadcast` | `MemPattern` + `gather_k` | 控制扇区合并/展开与冲突度；`gather` 缺省 `K=0`（按 `nlines` 或默认步长 37 行展开） |
| | `ADDRTABLE pc=<hex> [peer=<g>] <a0> <a1> ...` | `addr_tables[pc]` | 按 `byte_pc`（回退指令索引）绑定的精确动态 VA 列表，优先级高于 `ADDRSTREAM` 与 `pattern=` |
| | `ADDRSTREAM [peer=<g>] <a0> <a1> ...` | `wave_addrs` | wave 级顺序回放的动态 VA 流，可由 `--addr-trace <csv>` 外部注入 |
| **SDMA 引擎** | `SDMA <src> <dst> <bytes> [peer=] [grp=] [domain=] [vc=] [signal=<addr>[:<val>]]` | `OP_SDMA` | **默认 `VC_BULK`（`vc=1`）**；`InstExt::sdma_src` 记录源地址以建模本地 HBM/L2 读争用 |
| | `SDMA_BCST <src> <dst1> <dst2> <bytes> [peer=] [peer2=] [signal=...]` | `OP_SDMA_BCST` | 1 源读 + 2 目的广播（第二目的走 `dst_addr2`/`peer_gpu2`，半载荷并发计入） |
| | `SDMA_ATOMIC <dst> [peer=] [domain=] [signal=<val>] [vc=]` | `OP_SDMA_ATOMIC` | **默认 `VC_LATENCY`（`vc=0`）**；完成后向目标地址执行 ADD 语义信号写入 |
| | `SDMA_QUIET` / `SDMA_POLL <addr> [until=] [op=] [timeout=]` | `OP_SDMA_QUIET` / `OP_CBRANCH(BR_EVENT)` | `SDMA_QUIET` 阻塞至本 GPU 所有在飞 SDMA 排空；`SDMA_POLL` 编译期降级为自循环 `BR_EVENT` |
| **同步与原子** | `FENCE [scope=wg\|agent\|system] [sem=acq\|rel\|acq_rel]` | `OP_FENCE` | 显式内存屏障；`acq` 失效本地 L1、`rel` 排空 XCD L2 脏行、`system` 叠加 `coh_probe_lat` |
| | `ATOMIC <addr> <nl> [op=...] [dtype=...] [scope=device\|system] [signal=...]` | `OP_ATOMIC` | 支持 10 种操作×6 种类型；`scope=system` 自动附加 `MEM_SC1`，受 `atomic_if_supported()` 校验 |
| **控制流与事件** | `CBR <label> wait=<addr> [until=<v>] [op=ge\|eq\|le\|ne] [poll=<c>] [timeout=<c>]` | `OP_CBRANCH(BR_EVENT)` | 事件驱动自旋等待；另支持 `prob=`（`BR_PROB`）、`loop=`/`stride=`（`BR_LOOP`）、`mask=`（`BR_MASK`）及语法糖 `LOOP`/`ENDLOOP` |
| **持久化与阶段** | `CLAIM_TICKET <addr> [owner=] [producer=] [consumer=] [producers=<N>] [peer=]` | `OP_CLAIM_TICKET` | 持久化核原子票据角色认领，按单线程到达序分派至 3 个目标标签 |
| | `CLAIM_TILE <addr> [done=] [tiles=<N>] [stride=<B>] [xcd_stripe=0\|1] [peer=]` | `OP_CLAIM_TILE` | 动态工作块认领；支持按 XCD 分片计数器（`xcd_stripe=1`）消除跨 XCD 争用 |
| | `PHASE <name>` | `OP_PHASE` | 零周期（`inst_bytes=0`）时间轴阶段标记，经 `PhaseRegistry::intern()` 驻留为整数 ID |
| **等待与控制** | `WAITCNT`/`DEPCTR`/`CPWAIT`/`SETPRIO`/`BARRIER`/`NOP`/`EXIT` | 对应 `Op` | `CPWAIT <n>` 降级为 `OP_WAITCNT(vm=n)`；`DEPCTR` 写入第 4 字节 `depctr` |
| **多流编排顶层** | `STREAM` / `KERNEL` / `ENDKERNEL` / `EVENT_RECORD` / `EVENT_WAIT` | `KernelDispatch` | 仅由 `load_htr_program()` 顶层解析，支持外部 `trace=` 或内联 `ENDKERNEL` 块 |

所有算术/访存/控制指令还统一支持周期级属性修饰符（`apply_cycle_attr()`，`hsim_trace.h:35-48`）：`src2=`/`src3=`/`dst1=`/`dw=`/`s0w=..s3w=`/`bytes=`（4..16B）/`pc=`/`div=`，为 L1 `cycle_mode` 的 Operand Collector、Scoreboard 与 SQC I-Cache 提供精确字段。

### 6.3 域名解析规则与 `load_htr_program()` 多流加载流程

#### `apply_region_and_domain()` 与 `apply_peer_inst()`

位于 `hsim_trace.h:111-141`，在解析每条 `LD`/`ST`/`ASYNC`/`ATOMIC`/`SDMA`/`SDMA_BCST`/`SDMA_ATOMIC` 指令后立即调用。

- **输入**：待完善指令 `Inst& ins`、指令级 `int& peer`、是否显式指定 `vc=` 的布尔值 `explicit_vc`、`REGION` 表 `regions`、`gpu_shift`。
- **内部实现**：
  ```cpp
  local_va = ins.addr & ((1ull << gpu_shift) - 1ull);
  if (ins.domain() == DOM_AUTO && !regions.empty()) {
    for (const auto& reg : regions) {
      if (local_va >= reg.base && local_va < reg.base + reg.size) {
        if (reg.domain != DOM_AUTO) ins.set_domain((MemDomain)reg.domain);
        if (peer < 0 && reg.gpu >= 0) peer = (int)reg.gpu;
        break;  // 首次命中即返回
      }
    }
  }
  // 跨节点 RDMA 默认归入 VC_BULK，避免阻塞延迟敏感的 decode/sync 同步包
  if (ins.domain() == DOM_RDMA && !explicit_vc) ins.set_vc_class(1u);
  ```
  随后 `apply_peer_inst()` 仅在指令高地址（`ins.addr & ~va_mask`）尚未指定目标 GPU 时，将 `peer << gpu_shift` 填入，确保显式高位地址永远不被 `REGION`/`peer=` 覆盖。而在模板/循环偏移计算时，`fold_remote_addr()` 仅对低 `gpu_shift` 位加偏移并屏蔽进位，防止远端目标 GPU ID 被偏移污染。
- **输出**：已填好 `domain`、`vc_class` 与高/低位地址语义的 `Inst`。

#### `load_htr_program()` 多流程序加载流程

位于 `hsim_trace.h:1739-1896`，负责识别顶层含 `KERNEL` 指令的多核/多流 HTR 程序文件（若为二进制 `.htrb` 或不含顶层 `KERNEL` 则直接返回 `false`，回退单核 `load_htr_trace()`）。

```mermaid
flowchart TD
  A["打开输入文件 (非 .htrb)"] --> B{"扫描顶层是否存在 KERNEL?"}
  B -- "否" --> C["返回 false (走单核 load_htr_trace)"]
  B -- "是" --> D["逐行解析: preamble / STREAM / EVENT_* / KERNEL"]
  D --> E["HEADER / REGION / TEMPLATE 追加至 preamble_lines"]
  D --> F["STREAM 切换 cur_stream"]
  D --> G["EVENT_WAIT ev 写入 pending_waits[stream]"]
  D --> H["EVENT_RECORD ev 追加至 last_kernel_on_stream[stream]"]
  D --> I{"KERNEL 是否含 trace=path?"}
  I -- "是" --> J["resolve_path + load_htr_trace (缓存加载)"]
  I -- "否 (内联块)" --> K["收集至 ENDKERNEL, 写临时文件并调用 load_htr_trace_uncached"]
  J --> L["消费 pending_waits[stream] 并注册 last_kernel_on_stream"]
  K --> L
  L --> M["输出 KernelDispatch 列表与 TraceHeader"]
```

- **解析缓存**（`hsim_trace.h:1703-1733`）：
  - **输入**：`path`、`gpu_shift` 及可选 `out_header`。
  - **内部实现**：以 `(path, file_size, mtime, gpu_shift)` 为键维护上限 32 条的线程安全进程内 `std::map` 缓存（满时驱逐 `cache.begin()`），每条 `CachedTrace` 同时持有 `std::shared_ptr<HtrbMmapRegion>` 保障映射生命周期不被提前 `munmap()`；命中时向调用方返回 `grid` 拷贝以保证调用方独立修改不影响缓存。
  - **输出**：完整 `std::vector<Workgroup>` 与可选 `TraceHeader`。

- **内联 `KERNEL` 块与多流事件绑定细节**（`hsim_trace.h:1770-1892`）：
  - **输入**：顶层含 `KERNEL` 指令的 `.htr` 多流程序文件。
  - **内部实现**：全局 `HEADER`、`REGION`、`TEMPLATE ... ENDTEMPLATE` 统一收集进 `preamble_lines`，供每个内联 `KERNEL ... ENDKERNEL` 块共享前置声明；`EVENT_WAIT ev [stream=s]` 入队 `pending_waits[s]`，并在该流下一条 `KERNEL` 发射时一次性迁入 `kd.wait_events`；`EVENT_RECORD ev [stream=s]` 追加至 `last_kernel_on_stream[s]` 对应 `KernelDispatch::record_events`；另支持直接在 `KERNEL` 行内联 `wait=`/`record=`/`role=`/`launch_cyc=`/`start_delay=`/`flush_l1=`/`flush_l2=`。
  - **输出**：可直接喂给 `Sim::run_lockstep()` 的 `std::vector<KernelDispatch>`（含 `stream`/`wait_events`/`record_events`）。

### 6.4 `.htrb` v2 二进制格式与零拷贝加载机制

为消除大 trace 文本解析开销，`.htrb` v2（`hsim_trace.h:177-810`）将所有指令与扩展记录聚合为连续的 64 字节对齐池，并在 POSIX 平台通过 `mmap()` 实现零拷贝映射读取。

```mermaid
flowchart LR
  H["HtrbV2Header (64 B, magic=HTRB, ver=2)"] --> P1["Inst[] Pool (inst_sec_off, 64B 对齐, 每项 48B)"]
  P1 --> Z1["0 填充至 64B 边界"]
  Z1 --> P2["InstExt[] Pool (ext_sec_off, 64B 对齐, 每项 80B)"]
  P2 --> Z2["0 填充至 64B 边界"]
  Z2 --> P3["Meta Section (meta_sec_off, 64B 对齐: pool计数 / Header / Phase表 / Template与WG描述符 / AddrTable)"]
```

**`meta_sec_off` 元数据段顺序布局**（`save_htrb_trace_v2()`, `hsim_trace.h:429-515`）：

| 顺序 | 字段内容 | 编码格式 | 备注 |
|---:|---|---|---|
| 1 | `inst_count` / `ext_count` | `2 × uint64_t`（16 B） | 预留并回填，供加载期核对 section 边界 |
| 2 | `TraceHeader`（当 `flags & 1`） | 定长字段 + `arch`/`name` 字符串 + `AddrRegion[]` | 每个 `AddrRegion` 24 B 原生二进制拷贝 |
| 3 | `phase_names[n_phases]` | `n_phases` 个 `(uint32_t len, bytes)` | 加载期经 `intern_phase()` 重映射为进程内 `OP_PHASE` ID |
| 4 | `templates[n_tmpls]` | `(ioff, ni, eoff, ne, n_grps, addr_grps[], addr_tables)` | 引用 `Inst[]`/`InstExt[]` 池的偏移切片，共享模板指针去重 |
| 5 | `workgroups[n_wgs]` | WG 属性 + `nw` 条 wave 描述（模板 ID+112B `WaveBinding`，或池切片）+ `wave_addrs[]` + `wave_addr_tables` | `WAVE_FROM` 共享模板时仅存 4B ID + 112B `WaveBinding`，显著缩减文件体积 |

**`load_htrb_trace_v2()` 三段式契约**（`hsim_trace.h:718-759`）：
- **输入**：`.htrb` 文件路径、`out_header` 与可选 `out_mmap`。
- **内部实现**：先 `::stat()` 获取 `fsz` 并校验 `>= sizeof(HtrbV2Header)`；当 `fsz >= kHtrbMmapMinBytes (4096 B)` 且未设 `HSIM_HTRB_NO_MMAP=1` 时，调用 `::open(O_RDONLY)` → `::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0)` → 立即 `::close(fd)`，并封装至 RAII `HtrbMmapRegion`；随后调用 `parse_htrb_v2_buffer()` 完成全部 64B 对齐、`inst_size`/`ext_size` 与偏移越界校验，以及切片装载。若文件 `< 4KB`、非 POSIX、显式禁用 mmap 或 `mmap` 失败，则平滑回退单次 `ifstream::read()`。
- **输出**：已校验的 `grid`、`TraceHeader` 以及绑定至缓存生命周期的 `shared_ptr<HtrbMmapRegion>`（析构时自动 `::munmap`）。

| 机制维度 | 实现细节（源码锚点） | 行为与环境变量控制 |
|---|---|---|
| **唯一格式版本** | `save_htrb_trace()`（`hsim_trace.h`） | **仅支持 `.htrb` v2**；legacy v1 已彻底删除，不再提供回退写入 |
| **64B 对齐与边界校验** | `htrb_align64()` + `parse_htrb_v2_buffer()`（`hsim_trace.h:216, 558-608`） | 强校验 `(off & 63) == 0`、`inst_size/ext_size`、以及 `inst_count*48 <= ext_sec_off - inst_sec_off` 等全部越界条件 |
| **POSIX `mmap` 零拷贝** | `load_htrb_trace_v2()`（`hsim_trace.h:718-759`） | 文件大小 `>= kHtrbMmapMinBytes (4096 B)` 且未设 `HSIM_HTRB_NO_MMAP=1` 时，调用 `::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0)` 并立即 `::close(fd)` |
| **RAII 生命周期** | `struct HtrbMmapRegion`（`hsim_trace.h:177-196`） | 禁拷贝、可移动；析构及 `reset()` 调用 `::munmap(addr, len)`；由 `load_htr_trace()` 进程缓存的 `shared_ptr` 持有 |
| **安全回退路径** | `load_htrb_trace()`（`hsim_trace.h`） | 小于 4 KB、非 POSIX、设 `HSIM_HTRB_NO_MMAP=1` 或 `mmap` 失败时回退单次 `ifstream::read()`；非 v2（含旧版 v1）文件直接拒绝加载并报错 |

### 6.5 `main.cpp` 执行入口、`--server` 协议与智能 OpenMP 线程上限

#### `--server` NDJSON 守护协议与状态隔离

`main.cpp:2875-3191` 实现常驻进程模式（`heterosim_cpu --server`），消除 Python 编排层高频 `fork/exec` 及进程内 `.htr`/`.htrb` 缓存冷启动开销：

1. **NDJSON 单条与批量协议**（`parse_server_request()`，`main.cpp:2875-2950`）：
   - 单条请求：`{"argv":["--trace","foo.htrb",...]}` → `{"rc":0,"stdout":"...","stderr":"..."}\n`
   - 批量请求：`{"batch":[["--trace",...],{"argv":[...]}]}` → `{"results":[{...},{...}]}\n`（禁止与 `argv`/`cmd` 混用；单条解析失败仅标记对应项 `valid=false`，不影响同批其余项）
   - 优雅退出：`{"cmd":"quit"}` 或 stdin EOF 均以退出码 `0` 退出；拒绝在请求体内嵌套 `--server`（返回 `rc=2`）。
   - 输出采用 `write_all_fd()`（`main.cpp:2952-2965`）循环处理 `EINTR` 与短写。
2. **`ServerItemGuard` 状态隔离**（`main.cpp:2998-3062`）：
   - **输入**：`orig_out`/`orig_err`（启动时 `::dup` 保存的真实 stdout/stderr fd）与初始 `default_omp_threads`。
   - **内部实现**：构造/析构时嵌入 `CliGlobalGuard` 调用 `reset_cli_globals()`（`main.cpp:1712-1718`），清零 `g_shared_clock`、`g_fabric_backend`、`g_signal_events`、`g_routing_plan` 及 `hsim::reset_sim_warning_flags()`（`br_overflow_warned_flag`/`atomic_if_warned_flag`）；同时在构造与析构阶段将 OpenMP 线程数恢复至 `default_omp_threads`，防止单次请求的 `--threads` 或自动上限泄漏至后续请求。
   - **无死锁捕获**：通过 `std::tmpfile()` 创建匿名磁盘/tmpfs 临时文件，经 `flush` + `clearerr` + `::dup2()` 重定向 `STDOUT_FILENO`/`STDERR_FILENO`；执行 `run_cli()` 后立即 `restore()` 并由 `read_all_tmpfile()` 一次性读回。因临时文件无固定容量管道上限，彻底杜绝大 JSON/诊断输出导致父子管道缓冲区死锁。

#### Round 13 智能默认 OpenMP 线程上限 `compute_auto_omp_threads()`

在 `main.cpp:1728-1731` 定义，并在 `main.cpp:2067`（常规配置校验后）与 `main.cpp:2330`（`M2` 缩减出 `c_sim` 后）两处调用：

```cpp
static int compute_auto_omp_threads(const Config& cfg, int max_threads) {
  const int domains = std::max(1, cfg.sim_gpus() * cfg.xcd_per_gpu);
  return std::min(std::max(1, max_threads), std::max(1, std::min(8, domains)));
}
```

- **触发条件**：仅在用户未显式传入 `--threads`（`threads == 0`）且环境未设置 `OMP_NUM_THREADS`（`!omp_env_explicit`）时生效。
- **工程收益**：高核数宿主机（如 64–128 核）默认创建的 OpenMP 线程池远大于单个模拟任务的实际 XCD 域数量（例如 1 GPU×8 XCD 或 1 GPU×4 XCD），每个窗口屏障（`#pragma omp parallel for`）都产生高额自旋等待与跨 NUMA 同步开销。将该上限钳制在 `min(8, sim_gpus * xcd_per_gpu)` 后，Round 13 实测取得 **22.3x / >60x** 的端到端加速提升，且因保持每 XCD 串行执行与屏障后确定性归并，结果 100% bit-exact。

### 6.6 本层当前不足与下一步改进

| 编号 | 当前不足与源码位置 | 工程影响 | 下一步改进方向 |
|---|---|---|---|
| **6.1** | `hsim_core.h` 内仍残留 **16 处** fatal `std::exit()`（`462/466/499/511/518/837/957/974/1206/1295/1301/1694/1827/1833/2268/5237`） | 在 `--server` 常驻进程模式下，任一异常请求（如缺少 `OP_EXIT`、deadlock、`ctx_id` 越界）会直接终止整个守护进程 | 将 `load()`/`run()`/`new_pend()` 等入口改为返回错误码或异常，由 `run_cli()` 统一捕获并转换为单条 NDJSON 错误响应 |
| **6.2** | `load_htr_program()` 解析内联 `KERNEL ... ENDKERNEL` 块时（`hsim_trace.h:1778-1792`）将文本写入 `/tmp/hsim_prog_k_*.htr` 再解析删除 | 引入磁盘 I/O 与潜在权限/残留文件风险 | 重构 `load_htr_trace_uncached()` 接受 `std::istream&` 参数，使用 `std::istringstream` 内存零落盘解析 |
| **6.3** | `.htrb` v2 虽实现 `mmap` 映射，但 `parse_htrb_v2_buffer()` 仍将切片 `memcpy` 进 `std::vector<Inst>` / `std::vector<InstExt>`（`hsim_trace.h:635-650`） | 大型多流 trace 在内存占用上仍产生一次副本，且未压缩重复指令模式 | 让 `WaveTemplate`/`Workgroup` 支持只读 `std::span<const Inst>` 直指 `mmap` 区间；对大 trace 引入可选 Zstd/LZ4 块压缩 |
| **6.4** | 当前 `.htrb` v2 写入仅存在于 C++ `save_htrb_trace_v2()`（需先经文本 `.htr` 或 `--compile-htrb`） | Python 前端提取流水线仍需先生成文本 `.htr` 再由 C++ 编译 | 在 Python 提取层提供直写 `.htrb` v2 的 `struct.pack` 编解码器（对齐 `Inst=48B`/`InstExt=80B`/`HtrbV2Header=64B`） |
| **6.5** | `load_dynamic_addr_trace()` 对 `rocprofv3 memory_allocation_trace.csv` 的重定位（`hsim_trace.h:1985-2040`）采用 `(va >> 26) & 0xF` 启发式 SRD 槽映射 | 对超过 16 个活跃分配或偏移回绕的核仅能保证分布级近似 | 结合 HSACO/运行期真实 SRD 基址表建立精确 `alloc_id → base` 映射 |

---

---

## 深度实现解析：L1 控制面微架构执行引擎（CU 流水线、多流调度、事件因果与推进算法）（整合自 Full-Cycle 深度文档）

本章剖析 `modules/microarch/src/hsim_core.h` 中宿主 CPU 控制面的核心执行机制：窗口推进主循环、6 级 `cycle_mode` CU/SIMD 微架构流水线、确定性因果同步与 O(1) 事件索引、以及默认关闭的可选 Layer 2 加速控制器。

### 7.1 主推进循环：`Sim::run()`、`run_lockstep()` 与 `run_lockstep_multistream()`

HeteroSim L1 控制面采用**按 Lookahead 窗口（`W = Config::eff_window()`）分步的保守并行离散事件推进模型**（`hsim_model.h:229-233`：`min(l1_lat + 2*noc_lat + l2_lat, xgmi_prop_lat, --window)`，在 `sqc_en || sl1_en` 时不再计入 `l1_lat`）。三条主执行路径共享同一套核心时序不变量：

- **`Sim::run()`**（`hsim_core.h:607-1185`）：单核或多 CTA 网格执行（含 `M1`/`M4` 控制器接入）。
- **`Sim::run_lockstep()`**（`hsim_core.h:1259-1807`）：多核连续锁步执行，L2/MALL/TLB/HBM row-buffer 跨核常驻热态，各 GPU 独立按自身 CP/ACE 队列推进并自然传递上游到达偏斜。检测到任意不同 `stream` 或非空 `wait_events`/`record_events` 时自动分派至 `run_lockstep_multistream()`（`hsim_core.h:1281`）。
- **`Sim::run_lockstep_multistream()`**（`hsim_core.h:1810-2405`）：同一 GPU 上多条流并发共享 CU/L1/L2/HBM/互联（按所有核最大 `max_wg_size` 统一 `wgs_stride_` 槽位），跨流依赖经 `ev_done_t[g][ev]` 严格因果约束；仅当 `active_streams_on_gpu(g) == 0` 时才执行 L1 失效与 IO 窗口复位。

```mermaid
flowchart TD
  S["初始化 hw_state / ctx_[0..nx-1] / cycle = 0"] --> L{"仍有活跃 wave / 待发射 kernel?"}
  L -- "否" --> D["最多 8 轮 mem_->advance(INF32) 排空后端并汇总 Stats"]
  L -- "是" --> P1["单线程屏障前处理: drain_sig_writes -> drain_fence_reqs -> refresh_waiters -> process_events"]
  P1 --> P2["advance_streams (lockstep/multi-stream)"]
  P2 --> P3["deadlock 守卫: force_wake_deadlock"]
  P3 --> P4{"inflight == 0 且全阻塞/全等待发射?"}
  P4 -- "是" --> FF["零损快进 cycle = min(next_event_horizon, next_launch_h)"]
  P4 -- "否" --> ST["计算窗口步长 step (M4 乘子 -> launch_h 截断 -> exact_event_step)"]
  FF --> P1
  ST --> OMP["OpenMP 并行: for x in 0..nx-1 -> run_window(x, cycle, end)"]
  OMP --> SD["屏障后确定性提交: drain_sdma_evs()"]
  SD --> SR["收集各 XCD out[] -> sort_reqs_by_gseq(nr)"]
  SR --> BE["clock_->advance_to(end) -> mem_->advance(nr, end, done)"]
  BE --> AD["apply_done(d, tot) 回填 L1/SQC/MSHR/信号/CLAIM 返回"]
  AD --> M1{"M1 稳态检测达标 (CV < 0.5%)?"}
  M1 -- "是 (仅 run)" --> EXT["外推剩余迭代/CTA 并跳出"]
  M1 -- "否" --> L
  EXT --> D
```

- **输入**：`Config::eff_window()` 决定的Lookahead 上界、各 XCD 的 `ctx_[x]` 队列及（可选）多核 `KernelDispatch[]` 清单。
- **内部实现**：严格遵循“屏障前单线程因果归并 → OpenMP 按 XCD 静态无锁并行 → 屏障后确定性事件/SDMA 提交 → `gseq` 排序 → 数据面推进 → 回填完成”的周期不变式；以下伪码给出三条路径的统一骨架：

```text
while active():
  drain_sig_writes()            # 应用上窗口并行收集的未知写/显式信号
  drain_fence_reqs(tot)         # 执行 AGENT/SYSTEM 级 L2 脏行排空
  refresh_waiters()             # 将 XCD 本地 new_waiters 并入 waiters_ / 索引
  process_events(cycle)         # 触发到期事件并按索引唤醒等待 wave
  if lockstep: advance_streams(cycle)
  force_wake_deadlock(cycle)    # 仅在无在飞请求、无定时器、全阻塞时兜底
  if inflight_cnt_ == 0 and all_parked():
    cycle = min(next_event_horizon(cycle), next_launch_h); continue
  step = exact_event_step(cycle, maybe_m4_step(W), next_launch_h)
  end  = cycle + step
  #pragma omp parallel for schedule(static)
  for x in [0, nx):
    run_window(x, cycle, end)   # 每 XCD 独立 alignas(64) XCtx，零锁推进
  drain_sdma_evs()              # 屏障后按 (t, xcd, cu, wave, seq) 升序提交
  nr = concat_and_sort_by_gseq(ctx_[0..nx-1].out)
  clock_->advance_to(end)
  mem_->advance(nr, end, done)  # L1 数据面推进 (CPU 并行桶排序 / CUDA)
  for d in done: apply_done(d, tot)
  cycle = end
drain_backend_to_empty()
```

- **多流 `run_lockstep_multistream()` 关键调度逻辑**（`hsim_core.h:1810-2190`）：
  1. **槽位统一化**：取全部核最大 `max_wg_size`，令 `wgs_stride_ = uni_wgs_per_cu = clamp(waves_per_cu / max_wg_size, 1, 16)`，各流 CTA 共用 `ctx_[x].ms_cta_queue`。
  2. **跨流因果门控**：`schedule_next_on_stream(g, s, prev_end_t)` 检查 `kernels[k].wait_events` 是否全部在 `ev_done_t[g]` 中完成；未就绪则置 `waiting_event=true`，就绪后取 `dep_t = max(prev_end_t, max ev_done_t)` 并加上 `start_delay_cyc`、`launch_cyc`、`arrival_offset_cyc_by_gpu[g]`。
  3. **完成与重叠度统计**：每当核 `k` 的全部 XCD `k_alive_ctas[k] == 0` 且 `sdma_free_at(g) <= now_cyc`（若是该 GPU 最后一条活跃流还需 `gpu_inflight_[g] == 0`），记录 `ev_done_t[g][ev] = max(slot, end_t)` 并立即唤醒同 GPU 其余等待流；结束时用扫描线精确统计任意 GPU 上 `>= 2` 核并发重叠周期 `concurrent_overlap_cycles`。
- **输出**：全局汇总 `Stats`（以及 lockstep 路径的 `LockstepResult`：`records`、`wake_flows`、`phases`、`cross_kernel_l2_hits`/`cross_kernel_ic_hits`、`concurrent_overlap_cycles`）。

**三条执行路径对比**：

| 执行路径 | 触发条件 | L1 失效与 IO 窗口复位 | 跨核热态保留 | Layer 2 (`M1`/`M4`) |
|---|---|---|---|---|
| `Sim::run()` | 单核 / 单网格 | 启动前初始化 | — | 支持 `M1` 与 `M4` |
| `Sim::run_lockstep()` | 多核且同流、无事件边 | 每 GPU 切换核时按 `flush_l1` 清 L1 并复位 IO 窗口 | L2 / MALL / TLB / HBM 持续热态 | 禁用 `M1`，支持 `M4` |
| `Sim::run_lockstep_multistream()` | 多流或含 `wait_events`/`record_events` | 仅当 `active_streams_on_gpu(g) == 0` 时清 L1 与复位 | 同上 + 跨流并发共享 | 均回退并披露 `multi_stream` |

### 7.2 `run_window_cycle()` 单 CU/SIMD 微架构流水线详析

`run_window()`（`hsim_core.h:3114-3128`）按模式分发至 `run_window_cycle()`（`cycle_mode=1`）、`run_window_cdna()`（`isa=1`）或基础模式。`run_window_cycle()`（`hsim_core.h:4086-4625`）逆序模拟 6 级管线，确保单周期内数据推进无跨级穿越：

```mermaid
flowchart LR
  F["Stage 1-2: Fetch & Decode\n32B fetch packet -> 8-entry IBuffer\nSQC 64KB 8-way + next-line 预取"] --> IS["Stage 3: Scoreboard & Issue\n4-src RAW / WAW / OC WAR\n1 vec/SIMD/4clk + 1 co-issue"]
  IS --> OC["Stage 4: Operand Collector\n1R1W 4-Bank Read Arbiter\nVGPR/AGPR 分离, SGPR 专用端口"]
  OC --> EX["Stage 5: Execute Dispatch\nOldest-First (issue_seq)\nVMEM / LGKM 保序"]
  EX --> WB["Stage 6: Writeback Crossbar\n1R1W 4-Bank Write Arbiter\nMFMA wait_state 标记"]
```

| 流水线阶段 / 子模块 | 源码位置 | 精确微架构行为 |
|---|---|---|
| **Stage 6：Writeback Crossbar** | `hsim_core.h:4113-4161` | 维护独立 4-bank（可配 `rf_banks`）的 `vgpr_wr_used[4][16]`（reg 0..255）与 `agpr_wr_used[4][16]`（reg 256..511）。每条写回追踪本周期自占 bank（`self_vgpr`/`self_agpr`），避免 32×32 MFMA 多拍宽写被误计为写回冲突（`wb_bank_conflicts`）。完成写回时递减 `reg_pending_wr[r]` 并在归零后置 `reg_ready[r] = t` 与 `is_mfma_reg` 标记。 |
| **Stage 5：Execute Dispatch** | `hsim_core.h:4179-4211` | 按 `issue_seq` 升序（oldest-first）遍历已集齐源操作数的 `CollectorUnit`；限制每 SIMD 每周期最多派发 1 条 `OP_ALU`。对 VMEM 域与 LGKM 域分别强制执行同 wave 内老指令阻塞新指令，保证 `vmcnt`/`lgkmcnt` 程序序语义。 |
| **Stage 4：Operand Collector** | `hsim_core.h:4213-4242` | 1R1W 独立 VGPR/AGPR 读 bank 仲裁（oldest-first，每操作数每拍最多读 1 word）。SGPR（`<0` 或 `>=512`）走专用读端口直接清零 `rem_words`。MFMA 累加器（`src2`）命中 `is_mfma_reg(r)` 或 `r == dst` 时通过内部转发旁路（`oc_src_words()`, `hsim_core.h:3167`）。 |
| **Stage 3：Scoreboard & Issue** | `hsim_core.h:4244-4366` | `check_ready_cycle()` 检查：① 全 4 源区间 RAW + CDNA3/4 精确 wait-state（`wait_state_extra()`：`mfma_fwd_extra`/`mfma_valu_extra`/校准 `mfma_nonacc_extra`/`mfma_mem_extra`）；② 严格序区间 WAW（`reg_pending_wr[r] > 0`）；③ 针对在飞 OC 源操作数的 per-wave WAR 保护；④ `waitcnt`（unified `vm`/`lg`/`vs`/`depctr`）；⑤ `vmem_q_cap` 与 `l1_mshr` 预检查。调度支持 `GTO`（贪心保持 `last`）与 `LRR`（轮询）并按 `prio` 插入排序；每周期每活跃 SIMD 最多发 1 条 vector + 1 条 non-vector，且可从其他 SIMD co-issue 1 条空闲 non-vector 指令。 |
| **Stage 1-2：Fetch & Decode** | `hsim_core.h:4368-4499` | 每 CU 每周期选 1 个 wave（`fetch_rr` 轮询）取 **32B fetch packet** 入 `IBuffer`（最多 8 项）。遇未解决分支暂停投机取指，遇 `simt_stk` 重汇聚点先排空 `ibuf`/`oc_inflight` 再恢复 `exec_mask`。若启用 `sqc_en`，查共享 64KB 8-way SQC I-Cache（64B 行，按 `sqc_of_cu` 共享），miss 时发 `REQ_LD` 并按 `sqc_prefetch` 深度触发非阻塞 next-line 预取。 |

#### 功能单元端口仲裁（VALU / MFMA / SFU / SALU / SMEM / VMEM）

`exec_unit_ready_cycle()`（`hsim_core.h:3331-3366`）与发射侧 `lead = oc_min_lead(W, in)` 前瞻（`hsim_core.h:3306-3320`）共同实现发射间隔（II）与执行延迟分离：

- `OP_ALU`：若 `mfma_coexec=1`，受 `valu_port_free_[sl]` 仲裁；支持 `ALU_HALF`（2×）、`ALU_QUARTER`（4×）、`ALU_PK_F32`（双宽 2× 端口周期）。
- `OP_MMA`：独立受 `mma_free_[sl]`（按 `kMfma[idx]` 与 `cdna_gen` 计算 8..64 clk 周期）约束，`mfma_coexec=1` 时同步占用 `valu_port_free_[sl]`。
- `OP_SFU`：受 `sfu_free_[sl]`（间隔 `sfu_interval`）约束。
- `OP_SALU` / `OP_SMEM`：每 CU 独立 `salu_free` / `smem_pipe_free` 管线。
- `OP_LDS` / `OP_LDS_ATOMIC`：每 CU 共享 `smem_free_[cu]`。
- `OP_LD` / `OP_ST` / `OP_CP_ASYNC` / `OP_ATOMIC`：共享 `vmem_free_[cu]`；`OP_LD` 额外受 `vgpr_wb_free_[cu]`（`l1_vgpr_cpl`，`CP_ASYNC` 旁路）与 `l1_mshr` 约束；全部 VMEM 受 `vmem_q_cap` 队列深度反压。

#### LDS `b32`/`b64`/`r128`/`w128` 与 Bank Conflict 建模

`lds_cycles_cdna3()`（`hsim_model.h:1665-1758`）在 `exec_mask` 掩码感知下精确计算每相位组（phase group）的最大 bank 冲突度并累加总周期：

- **CDNA4（`banks=64`, `lanes=64`, 256 B/clk）**：按 `wpl = 1/2/4` 划分 `lpg = 64/32/16` lane 组，理想拍数为 **1 / 2 / 4**（2× CDNA3 带宽）；`LDS_W128` 关闭广播合并（`bcast=false`）。
- **CDNA3（`banks=32`, `lanes=64`, 128 B/clk）**：
  - `LDS_B32`：2 拍 × 32 lane（1 word/lane，开广播）。
  - `LDS_B64`：4 拍 × 16 lane（2 word/lane，开广播）。
  - `LDS_R128`：8 拍非连续 8-lane 相位组 `kR128[8][8]`（如第 0 组 `{0..3, 20..23}`，第 1 组 `{4..7, 16..19}`，精确还原 CDNA3 `ds_read_b128` 硬件交叉路由，4 word/lane，开广播）。
  - `LDS_W128`：8 拍连续 8-lane 相位组（4 word/lane，关闭广播合并）。

#### `pattern=` 扇区与请求放大（`resolve_vmem_lines()`）

`hsim_core.h:3421-3504` 按三级优先级解析每条 VMEM 指令的缓存行地址列表：
1. **`ADDRTABLE`（最高）**：按 `byte_pc`（或指令索引）命中动态地址表，取 `take_n` 条并按 `line_bytes` 对齐去重。
2. **`ADDRSTREAM` / `--addr-trace`**：从 wave 级顺序流取 `req_n` 条对齐去重，记录 `dyn_addr_replayed`/`dyn_addr_wraps`/`dyn_addr_unique`。
3. **压缩 `MemPattern`**：
   - `PAT_BROADCAST`：合并为 **1** 条 `static_eff_addr` 请求。
   - `PAT_GATHER`：展开为 `k = (gk > 0) ? gk : req_n` 条离散请求，步长为 `(lstep > 1) ? lstep : 37` 个缓存行（并计数 `gather_vmem_insts`）。
   - `PAT_COALESCED` / `PAT_STRIDED`：按 `lstep` 展开为 `req_n` 条缓存行；若 `lstep > 1`、`exec_mask != ~0ull` 或 `PAT_GATHER`，则自动置位 `MEM_PARTIAL` 标志（`hsim_core.h:3702, 4888`），触发 L2 store RMW。

#### XCD 级 CU 空转快进与精确 Stall 直方图记账

在 `run_window_cycle()` 每拍末尾（`hsim_core.h:4501-4625`），当 `xcd_all_idle == true`（本周期内该 XCD 所有 CU 均无写回、无活跃 OC、无发射且无取指进展）且 `t + 2 < s1` 时，引擎执行零损跳转：

- **输入**：所有活跃 CU 的 `wb_q`、`vmem_q_rel_`、`mshr_rel_`，及所有未结束 wave 的 `fetch_ready_t`、`barrier_ready`、`nop_until`、`ev_wake_t`、RAW 源寄存器 `reg_ready[r] + wait_state_extra`、`groups`/`lgkm` 完成时间、`simd_issue_free`/FU free 时间。
- **关键边界**：若某个 vector 指令在 `simd != active_simd` 上已经 `STALL_NONE`，则将 `min_wake` 钳制到下一个 `simd` 轮转拍 `t + ((simd + S - active_simd) % S)`，防止误跳过合法发射机会。
- **精确直方图记账**：令 `skip_span = (min_wake - 1) - t`（对应跳过区间 `[t+1, min_wake)`），按 `q = skip_span / S`、`rem = skip_span % S` 将准确拍数分配至每个 SIMD 槽位 `cnt = q + (off < rem ? 1 : 0)`，对各 SIMD 首选阻塞 wave 调用 `record_stall(X, fs, cnt)` 批量累加，随后置 `t = min_wake - 1` 使下轮 `++t` 恰好落在 `min_wake`。该优化**完全零误差**保持了全部 stall 直方图计数器。

### 7.3 因果同步与事件子系统

```mermaid
sequenceDiagram
  participant X0 as XCD 0 (OMP Thread)
  participant X1 as XCD 1 (OMP Thread)
  participant Bar as 单线程屏障 (Sim)
  participant Mem as 数据面 / SDMA Pool
  X0->>X0: 执行 OP_SDMA 写入 ctx_[0].sdma_evs
  X1->>X1: 执行 OP_SDMA_QUIET 设 at_fence=true 写入 ctx_[1].sdma_evs
  Note over X0,X1: OpenMP parallel for 屏障同步
  Bar->>Bar: drain_sdma_evs(): 合并并按 (t, xcd, cu, wave, seq) 升序排序
  Bar->>Mem: sdma_submit_staged() 分配同 GPU 最早空闲引擎
  Mem-->>Bar: 返回 end_t, 写入 X.sig / 解除 QUIET Wave at_fence
  Bar->>Bar: drain_sig_writes() -> dirty_sig_addrs_ / events_
  Bar->>Bar: process_events(now): O(1) 查 waiter_by_addr_ 唤醒目标 wave
```

#### `SdmaEvent` 与确定性 `drain_sdma_evs()`

并行窗口内，各 XCD 的 `OP_SDMA`/`OP_SDMA_BCST`/`OP_SDMA_ATOMIC`/`OP_SDMA_QUIET` 均不直接争抢共享 `sdma_mu_`，而是缓冲到线程私有的 `ctx_[x].sdma_evs`（`hsim_core.h:2613-2629`，含 `t/xcd/cu/wave/seq/kind/vc_class/has_sig/gpu/dst1/dst2/nbytes/addr/sig_addr/sig_val`）。屏障后 `drain_sdma_evs()`（`hsim_core.h:5939-5995`）严格按 `(t, xcd, cu, wave, seq)` 升序排序后串行提交至 `sdma_submit_staged()`，保证同 GPU 多 XCD 并发提交 SDMA 在任意 OpenMP 线程数下结果 100% **bit-exact**。其中远端完成信号遵循单向因果送达（`apply_done()`，`hsim_core.h:5405-5408`）：`sig_t = (d.remote && d.arrive_t > 0 && d.arrive_t <= d.t) ? d.arrive_t : d.t`。

#### `exact_event_step()` 与 O(1) 事件唤醒索引

- **精确步长截断**：`exact_event_step(cycle, step, next_launch_h)`（`hsim_core.h:5558-5567`）计算 `nh = min(next_event_horizon(cycle), next_launch_h)`：若 `cycle < nh < cycle + step` 则精确裁剪为 `nh - cycle`；若 `inflight_cnt_ == 0 && nh > cycle` 直接返回整步 `step`（不再无谓截断至 64）；仅在有在飞访存且无近期已知定时点时回退保守 `min(step, 64u)`。
- **O(1) 唤醒索引**（`hsim_core.h:5482-5650`）：
  - **输入**：本周期到达的 `events_`、屏障后注入的 `dirty_sig_addrs_` 以及已注册的 `waiters_`。
  - **内部实现**：
    - `waiter_by_addr_`（`unordered_map<uint64_t, vector<int>>`）：按监视地址 O(1) 定位等待 wave；
    - `dirty_sig_addrs_`：仅追踪本窗口发生变更的信号地址，无变更且未到定时器（`now < next_waiter_timer_`）则 `process_events()` 立即 O(1) 返回；
    - `timed_waiters_` + `next_waiter_timer_`：仅包含设有 `ev_poll > 0` 或 `ev_deadline != INF32` 的等待者；
    - 唤醒集合 `woken_buf_` 排序去重后按**严格升序 wave ID** 处理，确保 `wake_flows_` 与 `PhaseSpan` 完全确定。
  - **输出**：满足条件（`signal_cond` 为真或 `signal_unknown_`）或超时的 wave 解除 `ev_wait` 并推进 PC/取指重定向（`cycle_mode` 下清 `ibuf` 并加 `branch_flush_lat`）；仅轮询到期则回跳 `ev_tgt` 并计入 `ev_polls`。
- **死锁兜底**：`force_wake_deadlock()`（`hsim_core.h:5684-5738`）仅在无待发射 lockstep kernel、无在飞事件/访存、且所有存活 wave 均无超时保护而全部阻塞时，强制超时唤醒并清零三张索引表。

#### `CLAIM_TICKET` / `CLAIM_TILE`、`OP_FENCE` 与 `atomic_if_supported()`

- **`exec_claim()` + 返回分发**（`hsim_core.h:5409-5446, 5759-5789`）：两者均发出 `REQ_ATOMIC`（`MEM_SC1`，延迟信号）并将 wave 挂起于 `claim_wait = true`。单线程 `apply_done()` 按到达顺序递增 `claim_counters_[claim_key]`：
  - `CLAIM_TICKET`：`ticket == 0` 跳转 `claim_lbl0`（owner），`1 <= ticket <= claim_limit` 跳转 `claim_lbl1`（producer），其余跳转 `claim_lbl2`（consumer）。
  - `CLAIM_TILE`：`tile >= claim_limit` 跳转 `claim_lbl0`（done）；否则优先使用 `routing_plan_[tile].weight_off`，无规划时使用 `tile * claim_stride` 写入 `Wc.loop_addr_off`。启用 `xcd_stripe=1` 时将 `claim_key` 异或 `(x + 1) << 56` 实现每 XCD 独立分片队列。
- **`exec_fence()` + `drain_fence_reqs()`**（`hsim_core.h:5741-5757, 5791-5816`）：`FENCE_ACQ` 立即失效本 CU L1；`FENCE_WG` 施加 4 clk 延迟；`FENCE_REL` 挂起 `at_fence = true` 直至屏障后 `mem_->flush_xcd_l2_dirty()` 排空本 XCD 脏 L2 行；`FENCE_SYSTEM`（非 `zero_io_limit`）额外叠加 `coh_probe_lat`。
- **Infinity Fabric 原子能力矩阵**（`atomic_if_supported()`, `hsim_model.h:344-352`）：在 `effective_atomic_scope()` 判为 `ASCOPE_SYSTEM`（未受 `granularity_coarse` 降级）时校验硬件支持范围：

| 数据类型 (`AtomicDtype`) | Infinity Fabric 原生支持操作 (`atomic_if_supported()`) | 不支持时的行为 |
|---|---|---|
| `ADT_I32` / `ADT_I64` | 全部 10 种（`ADD/MIN/MAX/CAS/SWAP/INC/DEC/AND/OR/XOR`） | — |
| `ADT_F32` / `ADT_F16X2` / `ADT_BF16X2` | 仅 `ATOMIC_ADD` | 计数 `atomic_unsupported` 并输出一次警告，退化为普通 RMW |
| `ADT_F64` | 仅 `ATOMIC_ADD` / `ATOMIC_MIN` / `ATOMIC_MAX` | 同上 |

### 7.4 可选 Layer 2 控制机制（默认全部关闭）

三条控制面微损加速开关默认均关闭（`false` / `1` / `1.0`），确保默认路径 **100% bit-exact**；开启后每次运行均向 `Stats::layer2_disclosures` 写入结构化 `Layer2Disclosure` 审计记录（含 `policy`/`kind`/`skip_reason`/节省指标）。

| 机制 | CLI 参数与默认 | 内部工作机制（源码锚点） | 硬禁用与即时回退规则 |
|---|---|---|---|
| **M1** 稳态早停 | `--steady-early-stop`（默认关） | 在 `Sim::run()`（`hsim_core.h:666-765, 868-956`）识别主导循环（`trip >= 32`）或大量非驻留 CTA（`total >= max(12, 4*resident)`）；预热后连续收集 `kM1ReqWins=3` 个采样窗口，计算 `IPC`/`stall_frac`/`mem_rate`/`cyc_per_unit` 四项变异系数最大值 `cv_max`；当 **`cv_max < 0.005`（0.5%）** 且剩余单元充足时提前终止并线性外推周期与指标。 | 经 `detect_comm_sync_reason()`（`hsim_core.h:388-448`）与调用上下文硬禁用：① `multi_gpu` / `multi_gpu_target` / `multi_stream` / `lockstep` / `external_events`；② 指令含 **`OP_ATOMIC`、`OP_SDMA`/`OP_SDMA_BCST`/`OP_SDMA_ATOMIC`/`OP_SDMA_QUIET`、`OP_CLAIM_TICKET`/`OP_CLAIM_TILE`、`CBR BR_EVENT`**；③ 域名含 `DOM_XGMI`/`DOM_RDMA` 或 `remote_peer_addr`/`remote_peer_binding`；④ 未达收敛阈值时自动跑完全量并披露 `cv_above_threshold`。 |
| **M2** 对称 XCD 缩减 | `--adaptive-xcd-scale <S>`（`S∈{1,2,4,8}`，默认 `1`） | 在 `main.cpp:2203-2318` 校验 `xcd_per_gpu` 与 `hbm_channels` 均被 `S` 整除且网格各 XCD CTA 数/wave 数/指令数严格对称后，构造缩减配置 `c_sim`（等比缩小 `xcd_per_gpu /= S`、`hbm_channels /= S` 与对应资源）仅仿真前 `nx/S` 个 XCD。 | 复用 M1 同源 `detect_comm_sync_reason()` 硬禁用清单，另硬禁用 `multi_gpu_lockstep`/`lockstep_program`/`multi_kernel`/`external_events` 及不整除/非对称网格。 |
| **M4** 加速窗口 | `--fast-window <mult>`（`1.0<=mult<=2.0`，默认 `1.0`） | 在无跨窗口同步风险时将窗口放大至 `round(W * mult)`（`hsim_core.h:767-809, 1581-1662`），减少 OpenMP 屏障与后端调度频次。 | 静态检测到 `events_` 或原子/`BR_EVENT` 指令直接锁死 `1.0x`；动态阶段只要存在 `has_pending_events()`、`!waiters_.empty()` 或 `m4_has_atomics()`，**即时回退 `1.0x`** 并累计 `fallback_to_1x_events`；`run_lockstep_multistream()` 中默认强制 `1.0x` 并写入回退披露。 |

**`detect_inst_comm_sync()` / `detect_comm_sync_reason()` 硬禁用判定源表**（`hsim_core.h:388-448`，`M1` 与 `M2` 共用单一真源）：

| 类别 | 触发条件 | 返回 `skip_reason` |
|---|---|---|
| 1. 原子操作 | `OP_ATOMIC` | `"op_atomic"` |
| 2. SDMA 搬运/同步 | `OP_SDMA` / `OP_SDMA_BCST` / `OP_SDMA_ATOMIC` / `OP_SDMA_QUIET` | `"op_sdma"` / `"op_sdma_bcst"` / `"op_sdma_atomic"` / `"op_sdma_quiet"` |
| 3. 持久化动态认领 | `OP_CLAIM_TICKET` / `OP_CLAIM_TILE` | `"op_claim_ticket"` / `"op_claim_tile"` |
| 4. 事件驱动等待 | `OP_CBRANCH` 且 `branch_mode == BR_EVENT` | `"cbr_event"` |
| 5. 跨芯片/跨节点域 | `DOM_XGMI` / `DOM_RDMA` | `"dom_xgmi"` / `"dom_rdma"` |
| 6. 远端地址/绑定 | `num_gpu > 1` 且非 `DOM_LOCAL` 的 VMEM `home_gpu != 0`，或 `WaveBinding.peer/grp_peers > 0` | `"remote_peer_addr"` / `"remote_peer_binding"` |
| 7. 多 GPU/多流上下文 | `sim_gpus() > 1` / `wg.target_gpu > 0` / `is_multi_stream` | `"multi_gpu"` / `"multi_gpu_target"` / `"multi_stream"` |

> 所有 Layer 2 禁用与回退记录均以统一 `Layer2Disclosure` JSON 结构输出至报告，确保精度边界对审计完全透明。

### 7.5 本层当前不足与下一步改进

| 编号 | 当前不足与源码位置 | 工程影响 | 下一步改进方向 |
|---|---|---|---|
| **7.1** | `run_window_cycle()` 的 Stage 3 候选遍历与闲置快进均在 CU 内逐 wave 线性扫描 `0..waves_per_cu`（`hsim_core.h:4340, 4520`） | 大 `waves_per_cu`（如 32/40）下每周期仍有较高控制面分支开销 | 引入每 CU/SIMD 的 **per-wave ready bitmask**（`uint64_t`），配合 `__builtin_ctzll` 在 O(1) 定位可发射 wave 并剪枝空转扫描 |
| **7.2** | `run_lockstep_multistream()` 采用全核最大 `max_wg_size` 统一槽位（`hsim_core.h:1853, 1877`）且未接入 `M1`/`M4` | 混跑小 WG（1–2 wave）与大 WG（4–8 wave）并发流时存在槽位对齐碎片 | 将 `WgState` 改为按位图动态连续分配 wave 区间，支持异构 `wg_size` 紧凑共驻 |
| **7.3** | 多流并发模式下对共享 L1/TCP、SQC I-Cache 与 CP/ACE 硬件发射队列（doorbell/HQD）仍采用简化切换策略（`hsim_core.h:2059-2065`） | 无法精确刻画并发计算流与通信流争用同一 CU 时产生的细粒度 L1 互驱逐与 CP 排队延迟 | 为每 GPU 增加多 HQD 队列仲裁模型及按 stream 标记的 L1/SQC 干扰统计计数器 |
| **7.4** | `OP_WAITCNT` 对 `vscnt` 与 `vmcnt` 虽区分了 `is_store`，但在 `exec_unit_ready_cycle` 与统一 `W.groups` 队列中仍共享线性头扫描（`hsim_core.h:3284-3298`） | 面对深度乱序 `s_waitcnt vmcnt(N) lgkmcnt(M)` 组合时，跨队列追踪粒度不够细 | 将 `vmcnt`（read）、`vscnt`（write）、`lgkmcnt`（LDS/SMEM）拆分为独立环形计数器，精确还原 CDNA3/4 乱序完成语义 |
| **7.5** | `exact_event_step()` 在 `inflight_cnt_ > 0` 且无近期已知事件/定时器时仍保守截断为 `min(step, 64u)`（`hsim_core.h:5566`） | 长等待通信核（如等待远端数千周期信号）在仍有零星本地访存时窗口切分过密 | 结合数据面后端暴露的 `min_pending_complete_t` 动态放宽截断上界，消除无效短窗口 |

---

---

## 深度实现解析：L1 数据面（7-Stage 并行内存层次）、多卡 Fabric/NUNA 反馈与确定性证明（整合自 Full-Cycle 深度文档）

HeteroSim 的 L1 数据面采用“**时间窗口推进 + 7-Stage 分级线性桶排序 + 物理独立域无锁 OpenMP 并行 + 屏障后确定性转移归并**”架构，并在此之上通过 `FabricFeedbackBackend` 将多卡片外互联（xGMI3 / PCIe / RoCEv2 RDMA）、片上跨 IOD NUNA 排队与原子 RMW 串行化闭环反馈至控制面 Wave 记分牌。本章严格以仓库 `HEAD 3d18e8e` 源码为准，逐级剖析其物理模型、并行算法、校准注入与确定性证明。

### 8.1 `CpuBackend::advance()` 7-Stage 逐级物理建模

- **输入（Input）**：本时间窗口新发射请求 `new_reqs: const std::vector<MemReq>&`（每条 48 B，含 `addr`/`gseq`/`t`/`cu`/`kind`/`flags`/`vc_class`/`domain`/`io_scale_x16`）、推进上界 `boundary`（`B`），以及上一窗口残留未完成请求池 `pool_`。
- **内部实现（Internal Implementation）**：`modules/microarch/src/hsim_backend.h` 中的 `CpuBackend::advance()` 以 `kNumStages = 7` 逐级处理 `Stage` 枚举 `ST_L2(0)` → `ST_NOC(1)` → `ST_XGMI_REQ(2)` → `ST_IC(3)` → `ST_HBM(4)` → `ST_NOC_RSP(5)` → `ST_LINK(6)`，并由 `ST_DONE(7)` 吐出完成事件、`ST_JOIN(8)` 处理 L2 MSHR 从属合并（见 `modules/microarch/src/hsim_model.h`）。所有延迟与带宽参数由 `Config` 与 `DevState` 驱动，CPU/CUDA 共用同一组 `HSIM_HD` 内联核心函数 `stage_segment()`。
- **输出（Output）**：完成事件列表 `done: std::vector<Done>&`（每条 24 B，含完成周期 `t`、命中层级 `level`、远端标记 `remote`、脏行写回标记 `wb`、跨 IOD 跳数 `iod_rem`、以及远端单向目的提交时间 `arrive_t`），未完成请求原地保留于 `pool_` 供下一窗口继续推进。

```mermaid
flowchart LR
  IN["new_reqs + pool_ (MemReq 48B)"] --> L2["ST_L2 (XCD L2 / MSHR / WB)"]
  L2 -->|"Hit / wb_alloc"| DONE["ST_DONE (Done 24B)"]
  L2 -->|"MSHR merge"| JOIN["ST_JOIN (依赖主请求填回)"]
  L2 -->|"Local cross-IOD (noc_flit_en)"| NOC["ST_NOC (2x2 IOD SDF Ring)"]
  L2 -->|"Remote (xgmi_en 或域覆盖)"| XREQ["ST_XGMI_REQ (VC0 请求 / 域覆盖)"]
  L2 -->|"Direct / Local same-IOD"| IC["ST_IC (MALL / Snoop Filter)"]
  L2 -.->|"Dirty evict (l2_wb_ic)"| WB["REQ_WB (gseq bit63=1)"]
  WB -.->|"cross-IOD"| NOC
  WB -.->|"same-IOD"| IC
  NOC --> IC
  XREQ --> IC
  IC -->|"MALL Hit (Local)"| DONE
  IC -->|"MALL Hit (Remote)"| LINK["ST_LINK (xGMI3 VC1 响应 / 域覆盖)"]
  IC -->|"Local cross-IOD Read"| NRSP["ST_NOC_RSP (回程 SDF Ring)"]
  IC -->|"MALL Miss"| HBM["ST_HBM (FR-FCFS / JEDEC FSM)"]
  HBM -->|"Remote (non-WB)"| LINK
  HBM -->|"Local cross-IOD Read"| NRSP
  HBM -->|"Local / WB"| DONE
  NRSP --> DONE
  LINK --> DONE
  JOIN --> DONE
  XREQ -.->|"combined_xgmi 合并至同一物理线"| LINK
```

#### 7-Stage 逐级物理参数与架构默认值表

下表列出 `modules/microarch/src/hsim_arch.h` 中 `mi300x-hf`/`mi300x-8g`（CDNA3, 2.1 GHz, 4 IOD）与 `mi355x-hf`/`mi355x-8g`（CDNA4, 2.4 GHz, 2 IOD）的精确架构默认值与物理行为（`ns_cyc(x)` 按 `freq_ghz / 2.1` 四舍五入缩放）：

| Stage | `stage_unit()` 物理归属 | 核心物理机制（`hsim_model.h`） | MI300X-hf / 8g 关键默认值 | MI355X-hf / 8g 关键默认值 | 出口转移条件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ST_L2 (0)` | `xcd * l2_channels + set % l2_channels`（若 `l2_channels=0` 则按 `set`） | `swizzle_set(line, l2_sets, 11)`；读/写/原子非对称通道占用（`l2_ch_cycles`/`l2_wr_cycles`/`l2_atomic_cycles`）；`MEM_NT` 流式立即驱逐；`MEM_SC1` 附加 `coh_probe_lat` 与 `sc1_atomic_mult`；`l2_wb_alloc=1` 对齐写不读分配 | `l2_sets=2048, ways=16` (4 MB/XCD), `l2_channels=16`, `l2_lat=65` (arch) / `45` (cal), `l2_wr_cycles=2`, `l2_wb_cycles=2`, `l2_atomic_cycles=4`, `l2_iod_cycles=2`, `l2_mshr=1` | 同几何（按 2.4 GHz 缩放延迟）, `xcd_per_iod=4`, `iod_hop_lat=48` | 命中或 `wb_alloc` → `ST_DONE`；MSHR 合并 → `ST_JOIN`；远端且 `xgmi_en` 或域覆盖 → `ST_XGMI_REQ`；本地跨 IOD 且 `noc_flit_en` → `ST_NOC`；其余 → `ST_IC` |
| `ST_NOC (1)` | `inst_of(src_gpu)` | `noc_route_ring()` XY 路由；请求/写 VC 独占 `noc_ring[0..63]`，按 `lane = ch % noc_sdf_lanes` 分散；仅写/原子/WB 占 1 flit，读请求仅计跳数传播延迟（避免虚高占用） | `n_iod=4` (2×2 环), `noc_sdf_lanes=4`, `iod_hop_lat=55` | `n_iod=2` (直连), `noc_sdf_lanes=8`, `iod_hop_lat=48` | 固定转入 `ST_IC` |
| `ST_XGMI_REQ (2)` | `src_gpu * num_gpu + home_gpu` | 若命中 `domain_link_override()`（`HOST` 或无 `TopologyFabric` 的 `RDMA`）走简单串行链路；否则走双向 xGMI3 请求 VC：`xgmi_tx_packet()` 1/16 周期固定点串行化 + `kMaxXgmiCredits=512` 信用环 + RS-FEC 帧开销 + 反向 ACK 搭便车 `xgmi_ack_piggy_bytes` + 目的端入站 IOD 跳数 | `xgmi_raw_gbs=64.0`, `xgmi_prop_lat=945` (~450 ns), `xgmi_data_wire_bytes=170`, `xgmi_ctrl_wire_bytes=34`, `xgmi_credits=512` | `xgmi_raw_gbs=76.8`, `xgmi_prop_lat=1080`, `xgmi_data_wire_bytes=170`, `xgmi_ctrl_wire_bytes=34`, `xgmi_credits=512` | 固定转入 `ST_IC`（记录 `iod_rem` 为目的端入站跨 IOD 跳数） |
| `ST_IC (3)` | `inst_of(home)*hbm_channels + ch`（MALL Slice） | `ic_set_slot()` 按 `hbm_channel_req()`（256 B 交错 + 4 KB 页 XOR，NPS 模式分区）索引；`ic_xiod_cycles` 入站跨 IOD 争用；`ic_atomic_cycles` 系统原子串行化；`ic_sharers` 64 位 XCD 共享者位图支持 `MEM_SC1` 目录失效惩罚（`dir_inval_pen` / `dir_inval_base`） | `hbm_channels=128`, `ic_sets=1024, ways=16` (256 MB MALL), `ic_ch_cycles=2`, `ic_xiod_cycles=1`, `ic_atomic_cycles=4`, `dir_inval_base=80` | 同几何（按 2.4 GHz 缩放）, `dir_inval_base=68` | `REQ_WB` 命中 → `ST_DONE`；远端命中 → `ST_LINK`（写入 `arrive_t`）；本地跨 IOD 读命中 → `ST_NOC_RSP`；Miss → `ST_HBM` |
| `ST_HBM (4)` | `inst_of(home)*hbm_channels + ch` | 两种调度模式：`hbm_frfcfs_en=1` 时启用 **64-RDQ + 64-WRQ 乱序 FR-FCFS**（高低水位 `hi_wm=48`/`lo_wm=16`、`kFrWin=32`、同缓存行 RAW/WAR 冲突检查、`max_hits=16` 防饿死、返回 `REQ_ATOMIC` 走 RDQ 避让写排空）；`hbm_timing=1 && hbm_fsm=1` 时强制 JEDEC `tRCD`/`tRP`/`tRAS`/`tWR`/`tRRD_S`/`tRRD_L`/`tFAW`/`tCCD_S`/`tCCD_L`/`tRTW`/`tWTR`/`tREFI`/`tRFCpb` 全状态机；`hbm_burst_exact>0` 时启用 1/16 周期分数总线串行化 `hbm_bus_schedule()` | `hbm_banks=16, hbm_bg=4, row_lines=8, hbm_burst=7`, `tCL=32, tRCD=29, tRP=29, tCCD=4, tCCD_L=6, tRRD_S=5, tRRD_L=8, tFAW=24, tRTW=14, tWTR=16, tRAS=58, tWR=24, tREFI=8190, tRFCpb=200`, `hbm_ctrl=327` (arch) / `250` (cal) | `hbm_burst=5`, 其余 JEDEC 周期按 `2.4/2.1` 缩放 | 远端非 WB → `ST_LINK`（写入 `arrive_t`）；本地跨 IOD 读且 `noc_flit_en` → `ST_NOC_RSP`；其余 → `ST_DONE` |
| `ST_NOC_RSP (5)` | `inst_of(home_gpu)` | `noc_route_ring(..., is_rsp=true)`，独立响应环 `noc_ring[64..127]` 避免与请求环死锁或破坏阶段时序 | 同 `ST_NOC`（1 flit 128 B 读回包） | 同 `ST_NOC`（8 lanes/link） | 附加 `noc_lat` → `ST_DONE` |
| `ST_LINK (6)` | `xgmi_en` 时为 `home*num_gpu+src`（物理响应方向） | `domain_link_override()` 分支直接走域延迟；`xgmi_en` 分支与同方向请求共享 `d.xgmi_req[unit].next_subtick` 物理线串行器，仅读回（`REQ_LD`/`REQ_ASYNC`）携带 170 B 数据并消耗信用；`fabric_topo_en` 分支仅计本地回程 `fabric_lat + noc_lat`（杜绝与 `TopologyFabric` 双计费） | 同 `ST_XGMI_REQ` 链路参数 | 同 `ST_XGMI_REQ` 链路参数 | 附加 `src_hop + fabric_lat + noc_lat` → `ST_DONE` |

#### 关键机制：`combined_xgmi` 合并条件与脏行 `REQ_WB` 写回

1. **`combined_xgmi` 物理线合并条件**：在 `CpuBackend::advance()` 中定义：
   ```cpp
   const bool combined_xgmi = (c_.xgmi_en && c_.xgmi_prop_lat >= c_.eff_window());
   ```
   当单向 xGMI 传播延迟不小于有效时间窗口 `eff_window()` 时，单窗口内不可能同时发生同一条物理有向链路的请求与回包因果反转。此时跳过独立的 `ST_XGMI_REQ` 阶段循环，将其桶 `buckets_[ST_XGMI_REQ]` 并入 `ST_LINK` 一并按 `(unit, t, pool_idx)` 排序执行，并取 `stage_horizon(c_, ST_XGMI_REQ, B)` 作为统一视界，使双向流量在共享 `next_subtick` 物理线串行器上保持严格时间序。
2. **脏行 `REQ_WB` 写回派生**：在 `ST_L2` 未命中且驱逐带 `DIRTY_BIT` 的缓存行时，若 `c_.l2_wb_ic == 1`，暂不在并行 `stage_segment()` 内向 `pool_` 追加元素（避免向量扩容导致指针悬空），而是将受害者地址与到达时间写入按 `pool_` 索引对齐的侧缓冲 `wb_addr_[id]` / `wb_time_[id]`。待 `ST_L2` 屏障结束后串行扫描 `buckets_[ST_L2]`，调用 `make_wb_req()` 生成 `kind = REQ_WB`、`gseq = (1ull << 63) | src.gseq`、`ctx_id = NO_CTX` 的非阻塞写回请求压入 `pool_` 与目标桶（`ST_NOC` 或 `ST_IC`），并立即将 `d.wb_addr = nullptr; d.wb_time = nullptr;` 防止后续阶段误访已扩容缓冲。

---

### 8.2 两级线性时间桶排序、无锁 OpenMP 分域并行与 Bit-Exact 确定性证明

- **输入（Input）**：单阶段活跃请求索引桶 `buckets_[s]`（或 `combined_xgmi` 合并桶）及视界上界 `H = stage_horizon(c_, s, B)`。
- **内部实现（Internal Implementation）**：
  - **Level 1（单元分桶）**：提取 `(key = (unit << 32) | t, pool_idx)` 对。当请求数 `n_in >= 32` 且单元跨度 `u_span = max_unit - min_unit + 1 <= 65536` 时，执行 $O(N + U)$ 前缀和计数排序；稀疏大跨度退回 `std::sort`。
  - **Level 2（窄跨度时间戳排序）**：在每个 `unit` 连续区间 `[b, e)` 内先做一次单遍有序性检测。若无序且 `ulen >= 32 && t_span <= 8192`，执行 $O(M + T)$ 计数排序；对同时间戳平局 `t_cnt_[ti]..t_cnt_[ti+1]` 再校验并保证按 `pool_idx` 严格升序，随后截断所有 `t < H` 的条目形成 `UnitRange{unit, b, ke, first_t}`。
  - **物理独立域归组与无锁 OpenMP**：按 `owner_group(unit)` 将相邻 `UnitRange` 聚合成互不重叠的 `GroupRange`。仅当 `num_active_groups >= 2 && total_stage_reqs >= 64 && !c_.backend_serial` 时启用 `#pragma omp parallel for schedule(dynamic, 1)` 无锁并行调用 `stage_segment()`。
- **输出（Output）**：每个活跃单元的状态原地更新且互不干扰；屏障后按原始升序遍历 `unit_ranges_`，确定性归并转移桶并串行派生 `REQ_WB`。

#### 每阶段 `owner_group(unit)` 物理独立域归属表

| Stage | `owner_group(unit)` 定义 | 独占写入的 `DevState` 状态切片 | 无跨组数据竞争保证 |
| :--- | :--- | :--- | :--- |
| `ST_L2` | 若 `l2_channels > 0 && n_xcd() == 1` 取 `unit`（按通道）；否则取 `unit / l2_per_xcd`（按 XCD） | `l2[]`、`l2dep[]`、`l2ch[]`、`wb_addr[id]`、`wb_time[id]` | `l2_set_slot` 只由 `xcd` 与 `swizzle_set` 决定；单 XCD 下通道切片严格划分 set（`set % l2_channels`），多 XCD 下各 XCD 独立 |
| `ST_IC` | `unit / ic_per_slice`（按 `(home_gpu, hbm_ch)` MALL Slice） | `ic[]`、`ic_sharers[]`、`icch[]` | `ic_set_slot` 以 `(inst, ch)` 为前缀，同一 slice 内所有 sets 归属同一组 |
| `ST_HBM` | `unit`（`(home_gpu, hbm_ch)`） | `hbm_ch[unit]`、`banks[unit*hbm_banks .. +hbm_banks]` | 每个 HBM 通道独占自身命令/数据总线状态与全部 `hbm_banks` 个 Bank FSM |
| `ST_NOC` / `ST_NOC_RSP` | `unit`（`gpu_inst`） | `noc_ring[gpu_inst*128 .. +128]` | 单 GPU 的请求环 `[0..63]` 与响应环 `[64..127]` 按阶段完全分离 |
| `ST_XGMI_REQ` / `ST_LINK` | `unit`（有向物理链路） | `xgmi_req[unit]`、`xgmi_rsp[unit]`、`link[unit]` | 有向链路 `(src, dst)` 与物理线串行器按 `unit` 独占（`combined_xgmi` 亦仅在同一 `unit` 内合并） |

#### 伪码：`CpuBackend::advance()` 核心调度与屏障归并

```text
function CpuBackend.advance(new_reqs, B):
  pool.append(new_reqs)
  ensure capacity of wb_addr[], wb_time[] if l2_wb_ic
  clear buckets[0..kNumStages-1]
  for i in 0 .. pool.size()-1:
    buckets[pool[i].stage].push_back(i)

  combined_xgmi = (c.xgmi_en && c.xgmi_prop_lat >= c.eff_window())
  for s in 0 .. kNumStages-1:
    if combined_xgmi && s == ST_XGMI_REQ: continue
    H = stage_horizon(c, combined_xgmi && s==ST_LINK ? ST_XGMI_REQ : s, B)
    in_ids = (combined_xgmi && s==ST_LINK) ? concat(buckets[ST_XGMI_REQ], buckets[ST_LINK]) : buckets[s]
    if in_ids is non-empty:
      # Level 1: O(N+U) prefix-sum bucket by stage_unit() if N>=32 && u_span<=65536, else std::sort
      kv = build_and_sort_level1(in_ids)
      # Level 2: within each unit range [b, e), narrow counting sort (ulen>=32 && t_span<=8192)
      #          preserving ascending pool_idx on equal-t ties; truncate at t < H -> UnitRange[]
      unit_ranges, group_ranges = build_level2_and_groups(kv, H, owner_group)

      # Optional debug check: assert ur.first_t >= last_t_[s][ur.unit] (HSIM_CHECK_ORDER)
      if group_ranges.size() >= 2 && total_stage_reqs >= 64 && !c.backend_serial:
        #pragma omp parallel for schedule(dynamic, 1)
        for gr in group_ranges:
          for ur in unit_ranges[gr.u_beg .. gr.u_end):
            stage_segment(c, s, d, pool, idx, ur.b, ur.ke, H)
      else:
        for ur in unit_ranges:
          stage_segment(c, s, d, pool, idx, ur.b, ur.ke, H)

      # Barrier complete: deterministic transition merge in exact ascending bucket order
      for ur in unit_ranges:
        for k in ur.b .. ur.ke-1:
          id = idx[k]; ns = pool[id].stage
          if ns > s && ns < kNumStages: buckets[ns].push_back(id)

    if s == ST_L2 && c.l2_wb_ic:
      # Serial post-barrier REQ_WB spawn in ascending buckets[ST_L2] order
      for id in buckets[ST_L2]:
        if wb_addr[id] != NO_TAG:
          wb = make_wb_req(c, pool[id], wb_addr[id], wb_time[id])
          wb_addr[id] = NO_TAG; wb_time[id] = 0
          new_id = pool.size(); pool.push_back(wb)
          if wb.stage < kNumStages: buckets[wb.stage].push_back(new_id)
      d.wb_addr = nullptr; d.wb_time = nullptr

  if c.l2_mshr:
    collect primary fills (level in {3,4} && kind != REQ_WB), update l2_fill_update(),
    sort prim_ by (gseq, t), resolve ST_JOIN via lower_bound(dep)
  partition pool into done[] (stage == ST_DONE) and keep[] (swap back into pool)
```

#### Bit-Exact 确定性证明（4 条充分条件）

1. **输入全序不变性**：两级排序对任意 `(unit, t, pool_idx)` 生成唯一全序（平局强制按 `pool_idx` 升序）；由于 `pool_idx` 与 OpenMP 线程调度无关，输入给 `stage_segment()` 的序列在 `--threads 1`、`--threads 4`、`--backend-serial` 与不同 `window` 下恒同。
2. **状态划分严格正交**：如上表所示，同一阶段内任意两个不同 `GroupRange` 访问的 `DevState` 与 `pool_[id]` 索引集合两两不相交，且不写入任何共享容器（`buckets_`、`pool_` 扩容均在屏障外串行执行），因此多线程执行结果与按 `unit_ranges_` 串行执行在比特级完全等价。
3. **跨阶段归并与副作用串行化**：状态转移入桶、脏行 `REQ_WB` 派生（含 `gseq = (1ull<<63)|src.gseq` 分配）、以及 `ST_JOIN` 的 `prim_` 排序归并全部在 OpenMP 隐式屏障之后按固定升序执行，消除了任何线程抢占顺序噪声。
4. **窗口视界因果守卫**：`H = B + c.min_arrival(s)` 保证任何本窗口新产生的请求最早到达阶段 `s` 的时刻 $\ge H$，不可能插入已提交区间 $[0, H)$；`FR-FCFS` 额外以 `admit_limit() < H` 提前停顿并持久化 `frfcfs_state`（`wr_drain`）与 `BankState::hit_streak`。编译期宏 `-DHSIM_CHECK_ORDER`（二进制 `heterosim_cpu_chk`）在每次运行中实时断言 `ur.first_t >= last_t_[s][ur.unit]`，违例直接以退出码 `4` 终止。

---

### 8.3 `FabricFeedbackBackend`、`TopologyFabric` 与多卡 NUNA 双模型累加

- **输入（Input）**：控制面提交的远端 `MemReq`（`is_remote()==true`）、可选 `annotate_atomic()` 元数据、离线路由表 JSON（`--fabric-topology`），以及 SDMA 提交通道 `fabric_submit(now, src, dst, bytes, vc)`。
- **内部实现（Internal Implementation）**：`FabricFeedbackBackend`（`modules/microarch/src/hsim_backend.h`）以装饰器模式包裹 `CpuBackend` 并持有一把互斥锁 `mu_`，管理远端请求表 `req_info_`、`atomic_meta_`、全局 `TopologyFabric* topo_`（`modules/microarch/src/hsim_fabric.h`）或标量回退 `CycleFabric`，以及逐 `(GPU, IOD)` 的出/入站端口空闲时刻数组 `iod_egress_free_` / `iod_ingress_free_`。
- **输出（Output）**：修正后的 `Done::t` 与 `Done::arrive_t`（直接反压控制面 Wave 记分牌）、逐 GPU 计数 `GpuFabricCounters`、逐 XCD 计数 `XcdIoCounters`、时间桶 `FabricTimeBucket` 与远端延迟 P50/P99/Min/Max。

```mermaid
flowchart TD
  SIM["Sim 控制面 (Wave / SDMA)"] -->|"advance / fabric_submit / annotate_atomic"| FB["FabricFeedbackBackend (std::mutex mu_)"]
  FB -->|"1. 登记 req_info_ (io_scale_x16 -> payload bytes)"| CPU["CpuBackend::advance() (7-Stage)"]
  CPU -->|"2. 返回 Done[] (含 d.t, d.arrive_t)"| FB
  FB -->|"DOM_HOST / src==dst"| SKIP["跳过 Fabric 提交 (防双计费)"]
  FB -->|"非 Host 远端"| TOPO["TopologyFabric (hsim_fabric.h)"]
  TOPO -->|"IF 原子: submit_atomic()"| AT["对端 (dst, line) 串行 RMW + 回程"]
  TOPO -->|"普通数据: micro-burst <=8 切片"| HOP["多跳 FIFO + 信用窗口 + VC0/VC1 隔离 + ECN/DCQCN/PFC"]
  FB -->|"3. nuna_iods > 1"| NUNA["NUNA 计算: nuna_pen + iod_q (egress + ingress)"]
  HOP --> MERGE["4. 反馈合并 (topo 无 xGMI 累加 / 双模型取 max)"]
  AT --> MERGE
  NUNA --> MERGE
  MERGE -->|"更新 Done::t 与 Done::arrive_t"| SIM
```

#### MI300X 4-IOD `(2,2,2,1)` vs MI355X 2-IOD `(4,3)` 物理链路分布与 NUNA 排队

`hsim_model.h` 中 `xgmi_port_iod_n()` 与 `iod_physical_links_n()` 统一了 8 卡全互联 K8 拓扑下各 IOD 挂载的物理 xGMI 链路数（当 `nuna_port_hash == 2` 时启用精确亲和映射；`nuna_port_hash == 0` 按低地址位散列，`1` 为局部亲和）：

| 平台 | `nuna_iods` | IOD 间片上拓扑（`iod_hop_dist_n`） | 单跳延迟 `nuna_hop_cyc` / `iod_hop_lat` | 7 条 xGMI 物理链路在各 IOD 上的分布 | 对并发带宽与拥塞的影响 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **MI300X** (CDNA3) | `4` | 2×2 环曼哈顿距离：`0`（Local）/ `1`（邻接）/ `2`（对角） | `nuna_hop_cyc=60`（`iod_hop_lat=55`） | `(2, 2, 2, 1)`（IOD 3 仅 1 条物理链路） | IOD 3 在全互联突发下形成结构性热瓶颈，长距 2-hop 访问延迟离散度显著高于 2-IOD |
| **MI350X / MI355X** (CDNA4) | `2` | 2-IOD 直连：`0`（Local）/ `1`（跨 IOD） | `nuna_hop_cyc=60`（`iod_hop_lat=48`） | `(4, 3)`（每 IOD 带宽基数翻倍级集中） | 消除 2-hop 对角路径；相同并发下 `egress/ingress` 排队延迟与尾延迟离散度更低 |

**双向 IOD 端口排队建模**（`nuna_iod_queue_en == 1`）：
- **源端 Egress 排队**：按 `eg_links = iod_physical_links_n(nuna_iods, ng_u, src, egress_iod)` 计算 `eg_bw_bpc = (xgmi_raw_gbs * eg_links) / freq_ghz`，在 `iod_egress_free_[src * nuna_iods + egress_iod]` 上执行 FIFO 串行化，得到 `eg_end` 与出站排队延迟 `t_start - t_arr`。
- **目的端 Ingress 排队**：对端入站 IOD 为 `ingress_iod = xgmi_port_iod_n(nuna_iods, dst, src)`，到达时刻取 `t_in_arr = eg_end + xgmi_prop_lat`，在 `iod_ingress_free_[dst * nuna_iods + ingress_iod]` 上建模多卡 incast 汇入争用，累加至 `iod_q`。
- **跨 Kernel 持续性**：`reset_clocks_preserve_tags(prev_end_cycle)` 在 `prev_end_cycle > 0` 时将 `iod_egress_free_` 与 `iod_ingress_free_` 减去 `prev_end_cycle` 并截断于 `0`，使背靠背 Persistent Multi-Grid Kernel 保留真实的端口占用延续性。

#### Round 8 修复：`nuna_total_pen` 双模型累加传播（防漏算且无双计费）

在 Round 8 之前，双模型（`xgmi_en == 1` 与 `nuna_iods > 1` 同时开启）路径下，`fd += nuna_pen + iod_q` 仅作用于 `fd`，而在 `d.t > fd` 时 `max(fd, d.t)` 会**静默吞掉**片上 XCD→IOD 跳数与 IOD 端口排队开销（导致 `nuna_4iod_vs_2iod_dispersion` 回归断言 `188134 not less than 188134` 失败）。Round 8 在 `FabricFeedbackBackend::advance()` 中引入 `nuna_total_pen = nuna_pen + iod_q`，严格区分两种模式：

```text
nuna_total_pen = nuna_pen + iod_q
fd += nuna_total_pen

if (topo_ && c_.fabric_topo_en && !c_.xgmi_en):
  # 模式 A：TopologyFabric 权威接管链路延迟，CpuBackend 已跳过旧 ST_LINK/xGMI 延迟
  mem_ovh = (d.t > submit_t) ? (d.t - submit_t) : 0
  arr_ovh = (d.arrive_t > submit_t) ? (d.arrive_t - submit_t) : 0
  target_arr = fd + arr_ovh          # 零双计费：纯互联耗时 + 远端内存层次耗时
  target_t   = fd + mem_ovh
  d.arrive_t = min(target_arr, INF32 - 1) if target_arr > 0
  if target_t > d.t:
    fabric_extra_lat_cycles_ += target_t - d.t
    d.t = min(target_t, INF32 - 1)
else:
  # 模式 B：Legacy / 双模型（CpuBackend 含 xGMI+远端 HBM，但不含片上 XCD->IOD NUNA 跳/排队）
  target_arr = max(fd, d.arrive_t + nuna_total_pen)   # 累加保留 NUNA，不丢不重
  target_t   = max(fd, d.t + nuna_total_pen)
  if target_arr > 0 && (d.arrive_t == 0 || target_arr > d.arrive_t):
    d.arrive_t = min(target_arr, INF32 - 1)
  if target_t > d.t:
    fabric_extra_lat_cycles_ += target_t - d.t
    d.t = min(target_t, INF32 - 1)
```

此外，当代表性 CTA 启用 `io_scale_x16 > 16` 时，非原子远端传输会被拆分为 `n_bursts = clamp((io_scale_x16 + 8) >> 4, 1, 8)` 个错开 `kCuBurstStride = 2` 周期的微突发提交给 `TopologyFabric`，防止单个超大虚拟包人为制造 `vc=lat` 队头阻塞（HOL blocking）。

---

### 8.4 SDMA 4 阶段引擎、QoS 虚拟通道隔离、四传输域与校准注入

为避免混淆模块职责，下表与说明严格按仓库真实边界划分四大子组件：

1. **SDMA 4 阶段引擎池（`modules/microarch/src/hsim_core.h::sdma_submit_staged()`）**：每张 GPU 维护 `sdma_engines`（默认 `16` 个）独立引擎并选取最早空闲引擎 `E`；在 Round 7 之后，多 XCD 同 GPU 的 `OP_SDMA`/`BCST`/`ATOMIC`/`QUIET` 全部先写入 `XCtx::sdma_evs`，于 OpenMP 屏障后由 `drain_sdma_evs()` 按 `(t, xcd, cu, wave, seq)` 升序提交，确保跨线程 bit-exact。4 阶段记账如下：
   - **Stage 1（`ctrl`）**：命令环写入开销 `sdma_ctrl_cyc`（`--sdma-ctrl-cyc`）。
   - **Stage 2（`sched`）**：门铃延迟与引擎排队等待 `db + q_wait`，其中 `ready = t + ctrl + sdma_doorbell_cyc`，`q_wait = max(0, E.free_at - ready)`。
   - **Stage 3（`copy`）**：源/目的地址翻译 `sdma_tlb_cyc`（`--sdma-tlb-cyc`）+ 带宽服务时间 `svc = ceil(nbytes / (sdma_bw_gbs / freq_ghz))`（`sdma_bw_gbs==0` 时由本地 HBM 带宽的 25% 派生）；远端拷贝同步经 `mem_->fabric_submit(start + tlb, gpu, dst_gpu, nbytes, vc_class)` 折算互联完成时刻并取 `max`。
   - **Stage 4（`sync`）**：仅当 `has_signal == true` 时附加完成信号/原子递送开销 `sdma_signal_cyc`（`--sdma-signal-cyc`）。
2. **`vc0`（`lat`）/ `vc1`（`bulk`）QoS 虚拟通道隔离（`modules/microarch/src/hsim_fabric.h::TopologyFabric`）**：`Inst::exec_flags` 的 `EXEC_VC_BULK` 位决定 `vc_class`（`0` 为低延迟控制/同步/原子 `VC_LATENCY`，`1` 为批量 SDMA/KV 搬运 `VC_BULK`）。当 `qos_vc_isolation == true`（默认开启）时，每条 `Link` 维护独立空闲游标 `free_at_vc[2]` 与队列统计 `vc_queue_cycles[2]`，防止大包 `vc1` 队列拖垮 `vc0` 同步信号尾延迟；同时 `FabricFeedbackBackend::build_time_buckets()` 按 24 个时间桶分开汇报 `vc0_queue_cycles` 与 `vc1_queue_cycles`。
3. **离线流/包级 IO 引擎（`modules/microarch/src/hsim_io_engine.h`）**：独立于 `CpuBackend`，通过 `heterosim_cpu --io-stream trace.json --io-out out.json` 执行 `SystemTopology` 物化后的流/包级轨迹。支持 **FIFO 流模式**（`run_flow_mode`）与**离散事件包模式**（`run_packet_mode`，超 `max_packets=200000` 时报告 `packet_mode_fallback=true` 并回退），内置：
   - 完整 **DCQCN + 3 状态 QCN 状态机**（`Active(0)` / `Fast Recovery(1)` / `Hyper Increase(2)`、`alpha` 指数衰减、CNP 抑制窗口 `cnp_suppress_us`）；
   - **优先级感知 PFC、共享交换机缓存与死锁检测**（`pfc_headroom_bytes`、`shared_buffer_pool_bytes=64 MiB`、XOFF/XON 滞回 0.8 阈值、DFS 环路死锁检测与 `pfc_watchdog_us` 破除）。
4. **四种显式传输域（`MemDomain`，`modules/microarch/src/hsim_model.h`）**：由 HTR `REGION ... domain=...` 与 `Inst::exec_flags` bits `3..5` 编码，在 `is_remote()` 与 `domain_link_override()` 中分流：

| 传输域 (`MemDomain`) | 枚举值 | 路由归属 | 默认单向传播延迟（@ 2.1 GHz） | 默认每 128 B 行串行占用 | `FabricFeedbackBackend` 处理 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `local` (`DOM_LOCAL`) | `1` | 强制本地 GPU（`is_remote()=false`） | `l2_lat` / `ic_lat` / `hbm_*` | `l2_ch_cycles` / `hbm_burst` | 跳过远端提交 |
| `xgmi` (`DOM_XGMI`) | `2` | 片内/节点内 K8 xGMI3 | `xgmi_prop_lat=945`（MI300X） / `1080`（MI355X） | 170 B wire @ 64/76.8 GB/s | 进入 `TopologyFabric` 或 `CpuBackend` xGMI |
| `rdma` (`DOM_RDMA`) | `3` | 跨机 NIC-Leaf-Spine（`is_remote()=true`） | `rdma_lat=4200`（~2.0 us；有 `--fabric-topology` 时由路由表接管） | `rdma_line_cyc=6` | 经 `TopologyFabric` 计费（避免重复） |
| `host` (`DOM_HOST`) | `4` | PCIe Gen5 Host Pinned（`is_remote()=true`） | `host_pcie_lat=1800`（~860 ns） | `host_pcie_line_cyc=5` | 直接在 `CpuBackend` 计价，跳过 `TopologyFabric` |

5. **校准参数与架构常量分离注入（`hsim_calibration.h` + `hsim_arch.h`）**：
   - `hsim_arch.h` 在 `apply_arch()` 末尾调用 `snapshot_arch_latencies()` 备份纯硬件架构值（`arch_noc_lat`, `arch_l2_lat`, `arch_fabric_lat`, `arch_hbm_ctrl`, `arch_coh_probe_lat`, `arch_launch_cyc`, `arch_xgmi_ack_piggy_bytes`）。
   - `CalibrationConfig`（`modules/microarch/src/hsim_calibration.h`）隔离全部经验拟合项（子路径拆分延迟、`dir_inval_pen=35`、`sc1_atomic_mult=4`、`launch_cyc_cal=5250`、xGMI 反向 ACK 搭便车 `6 B`、FR-FCFS 水位 `48/16`、MFMA 额外停顿及 `PowerCal` CMOS TDP DVFS 权重）。
   - `--cal-file <json>` 经分区严格解析函数 `load_calibration_json()` 仅消费 `microarch` / `power_dvfs` 段（忽略 Python 专用段并告警未知键，防止误传空文件或指针文本静默回退）；`--no-cal` 调用 `disable_calibration()` 并恢复 `snapshot_arch_latencies()` 备份值以实现纯粹架构对比。IO 链路层标定流程（`calibration_io.json`、B1–B7 微基准套件、S4 VA 拟合、`rocprofv3 --att` 解析及 `uncalibrated_estimate` → `microbenchmark` 溯源规范）详见 [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)。

---

### 8.5 本层当前不足与下一步改进

1. **`FabricFeedbackBackend` 粗粒度锁与动态哈希表开销**：`mu_` 互斥锁包裹了 `req_info_`（`std::unordered_map`）、`atomic_meta_` 与 `TopologyFabric` 全流程；在多 GPU 大规模并发突发（`req_info_.size() > 8192` 触发遍历清理）时易出现锁争用与缓存局部性抖动。下一步应改为按 `(src_gpu, dst_gpu)` 或 `(src_gpu, egress_iod)` 分片容器，或采用屏障后批提交无锁队列。
2. **`TopologyFabric` 与 `hsim_io_engine.h` 拥塞模型尚未完全同源**：离线 `hsim_io_engine.h` 已实现 3 状态 QCN 状态机、优先级感知 PFC 死锁环路检测与交换机共享缓存池，但在线 `TopologyFabric` 仍采用单阈值概率 ECN、简化 `alpha/2` 降速与上游单跳 `paused_until`；两者在强 incast 尾延迟下可能产生行为漂移，亟需抽离共享的 C++ 拥塞控制内核。
3. **xGMI3 物理线共享与采样上限妥协**：`ST_LINK` 分支当前让 `xgmi_rsp` 直接共享 `d.xgmi_req[unit].next_subtick`，虽近似捕获双向线争用，但未能精细建模仲裁公平性与突发反压；同时 `remote_lats_` 与 `fab_samples_` 均设置了 `65536` 硬上限（超出后按比例缩放时间桶），长窗口超大规模仿真中尾分位 P99 会产生采样截断误差。
4. **固件级黑盒与背景流量缺失**：当前均未建模 PCIe Root Complex / RoCEv2 NIC 固件级的自适应路由、ACK 聚合阈值与硬件重传定时器，也缺少多租户共享集群下的背景拥塞与 ECMP 哈希碰撞流量注入。

---


