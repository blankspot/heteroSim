# HeteroSim 仿真加速架构设计方案（零损与 ≤1% 微损分层加速）

> **文档状态**：架构设计方案（Design Proposal）  
> **适用范围**：HeteroSim 全栈分层仿真链路（L4 服务 DES → L3 图与层编排 → L2 算子/锁步 Oracle → L1 C++ 微架构数据面/控制面引擎）  
> **核心原则**：**第一层严格零精度损失（0.00% 偏差，Bit-Exact / Golden 不变）**；**第二层受控微损（严格 ≤1% 误差，显式门控、可回退、透明披露）**。

---

## 1. 端到端性能瓶颈剖析

### 1.1 全链路执行拓扑与耗时分布（L4 → L3 → L2 → L1）

HeteroSim 采用 L4（离散事件 serving 引擎 `modules/serving/src/des_engine.py`）→ L3/L2（`StepOracle` 与 `CycleOracle` / `lockstep_layer.py`）→ L1（C++ `heterosim_cpu` 微架构引擎）的分层架构。在大并发（1024–4096 并发请求）、长上下文及 8-GPU Stage 4e 跨层锁步闭环模式下，端到端仿真墙钟时间主要消耗在 **跨进程冷启动与文本 I/O**、**L1 数据面串行排序与执行**、**L1 控制面 stall 空转扫描** 以及 **L4 重复步评估与小容量缓存驱逐** 四个方面。

```mermaid
flowchart LR
    L4["L4 DES 引擎 (des_engine.py)"] -->|"每 step 调用 eval_step()"| SO["StepOracle (step_oracle.py)"]
    SO -->|"memo 未命中 / 锁步 4e"| L2["L2 CycleOracle & Lockstep (cycle_oracle.py / lockstep_layer.py)"]
    L2 -->|"文本 .htr 序列化 + subprocess.run()"| BIN["heterosim_cpu 冷启动 (main.cpp)"]
    BIN -->|"load_htr_trace() 文本解析"| CTRL["L1 控制面 run_window_cycle() (hsim_core.h)"]
    CTRL -->|"64-cycle 保守截断窗口"| DATA["L1 数据面 CpuBackend::advance() (hsim_backend.h)"]
    DATA -->|"7 Stage 串行 std::sort(kv_) + stage_segment()"| FB["FabricFeedbackBackend (std::mutex 串行锁)"]
    FB -->|"文本 stdout 正则解析 / JSON 落盘"| L2
```

> **结构尺寸基线（实测核验）**：经 C++17 编译验证，`modules/microarch/src/hsim_model.h` 中核心热路径结构体尺寸为：`sizeof(Inst) = 48B`、`sizeof(InstExt) = 80B`、`sizeof(MemReq) = 48B`（注：`hsim_model.h:592` 注释仍标注 `40 bytes`，实际因新增 `vc_class`、`domain`、`io_scale_x16`、`arrive_t` 为 `48B`）、`sizeof(Done) = 24B`、`sizeof(CacheLine) = 16B`。

### 1.2 基于真实代码位置的热点清单

| 编号 | 所在层级 | 代码位置 | 瓶颈机制与现象 | 对性能的主要影响 | 典型占比估算（8-GPU 4e / 高并发） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | L2→L1 边界 | `modules/kernel_isa/src/cycle_oracle.py:463,898`；`modules/kernel_isa/src/lockstep_layer.py:4340`；`modules/microarch/python/runner.py:486` | 每次调用均通过 `subprocess.run()` 拉起新的 `heterosim_cpu` 进程，反复经历 fork/exec、动态库加载、JSON 配置/校准文件/拓扑路由表解析、L2/IC/Bank 大数组分配与释放 | 单算子短核（10–100 µs 仿真时长）下，进程冷启动与初始化开销往往远高于真实仿真计算耗时 | 25%–55%（单算子与中短核主导） |
| **H2** | L1 数据面 | `modules/microarch/src/hsim_backend.h:168-226` | `CpuBackend::advance()` 按 7 个 Stage（`ST_L2`、`ST_NOC`、`ST_XGMI_REQ`、`ST_IC`、`ST_HBM`、`ST_NOC_RSP`、`ST_LINK`）外层串行循环，每个 Stage 内对全局 `kv_` 做全量 `std::sort()`（`O(N log N)`），并对各独立硬件单元 `unit` 串行调用 `stage_segment()` | 多核 CPU 仅在控制面 `run_window` 上使用 OpenMP，数据面完全单线程；大 `pool_` 与多 GPU 场景下排序和内存访问成为串行瓶颈 | 18%–35%（访存密集与多 GPU 核主导） |
| **H3** | L1 控制面（窗口截断） | `modules/microarch/src/hsim_core.h:595-599,1236-1241,1784-1789`；`hsim_core.h:4888-4898` | 当 `has_pending_events()` 为真但 `next_event_horizon(cycle)` 返回 `INF32`（例如纯阻塞事件等待且尚无明确未来唤醒时间）时，步长窗口被保守截断为 `std::min<uint32_t>(step, 64u)` | 长等待核（Barrier/CBR 通信同步、SDMA 等待）每 64 个周期就被迫退出并行窗口并触发一次 OpenMP 栅栏、`sort_reqs_by_gseq` 与 `CpuBackend::advance()` | 10%–25%（通信同步与长等待核主导） |
| **H4** | L1 控制面（空转扫描） | `modules/microarch/src/hsim_core.h:3604-3665` | `run_window_cycle()` 在 `[s0, s1)` 内逐周期 `for (uint32_t t = s0; t < s1; ++t)` 遍历所有 `cu_alive_[cu] != 0` 的 CU，即使全部 Wave 均处于 scoreboard / memory / event / barrier stall 状态仍每周期执行写回队列与仲裁检查 | 高延迟访存核（HBM/xGMI/RDMA stall 占比 60%–90%）存在大量无效周期扫描 | 12%–22%（`--fidelity cycle` 模式主导） |
| **H5** | L2→L1 I/O 与序列化 | `modules/kernel_isa/src/lockstep_layer.py:4156,4272-4274`；`modules/kernel_isa/src/cycle_oracle.py:494-525`；`modules/microarch/python/htrb_codec.py:1-51` | 尽管 `hsim_trace.h:173-457` 已实现 `.htrb` 二进制编解码（含 `save_htrb_trace`、`load_htrb_trace` 及 `file_is_htrb`）且 `main.cpp:1762,1917` 支持 `--compile-htrb`，但 `lockstep_layer.py:4156` 默认 `emit_htrb: bool = False`，且 `cycle_oracle.py` 每次生成临时文本 `.htr` 并在执行后 `os.remove()`，从未复用 `.htrb` | 文本格式化、落盘、C++ `ifstream` 逐行解析及 `std::unordered_map` 反复构造带来显著 CPU 与磁盘 I/O 开销，且 `compile_htr_to_htrb()` 自身还需额外启动一次 `subprocess.run()` | 8%–20%（大 grid / 多层 lockstep 主导） |
| **H6** | L4 DES 与缓存层 | `modules/serving/src/des_engine.py:529`；`modules/serving/src/step_oracle.py:1576-1710,1815-1862`；`modules/kernel_isa/src/io_oracle_mixin.py:181-184,1099-1115` | 1024–4096 高并发下 decode/mixed batch 规模持续波动，引发高频 `eval_step()` 调用；`strict_trace` 模式下 `step_memo` 分桶变细，且 `_lockstep_cache_max` 仅 `128`，导致缓存频繁 LRU 抖动与重复跨层锁步仿真；同时 `hsim_core.h:5371-5374` 的 `sort_reqs_by_gseq()` 存在边界隐患（见下） | 大量时间消耗在近似光滑区间内重复求解相同拓扑/算子组合，锁步缓存未命中会放大 H1–H5 的连锁开销 | 15%–40%（1024–4096 并发稳态场景） |
| **H7** | L1 数据面反馈锁 | `modules/microarch/src/hsim_backend.h:450-457,482-529,832-834` | `FabricFeedbackBackend` 在 `annotate_atomic()`（`450-455`，加锁 `452`）、`fabric_submit()`（`456-457`）与 `advance()`（`482-529+`，加锁 `483`，映射访问 `486-529`）中使用全局 `std::mutex mu_` 与 `std::unordered_map`（`req_info_`、`atomic_meta_`，成员声明见 `832-834`），且远端请求逐条提交 `TopologyFabric` | 多 XCD 并行提交原子注解或大批量远端流量时产生锁竞争与哈希表分配抖动 | 3%–10%（多 GPU 通信密集核） |

> **关键代码缺陷发现（需在 Z2/Z3 落地前同步修复）**：  
> 在 `modules/microarch/src/hsim_core.h:5368-5374` 的 `sort_reqs_by_gseq(std::vector<MemReq>& nr)` 中，当请求跨度超过 `65536` 周期或数量超过 `2^22` 时，代码递归调用了 `sort_reqs_by_gseq(nr)` 自身而非 `std::sort()`，这将导致无限递归与栈溢出。在放宽窗口截断（Z3）前必须将其修正为回退 `std::sort`。

### 1.3 瓶颈耦合效应分析

上述热点并非孤立存在，而是呈乘法放大：在 8-GPU 4e 闭环仿真中，L4 缓存一次未命中（H6）会触发 L2 构建 10–40 个 `.htr` 文本文件（H5），随即冷启动 `heterosim_cpu`（H1），在引擎内部因 64-cycle 截断（H3）放大窗口切分次数，每个窗口又在控制面空转扫描（H4）和数据面串行排序（H2）上重复消耗 CPU。因此加速设计必须坚持 **分层拆解、逐层消除**：先用第一层彻底砍掉无谓的零损工程开销，再用第二层在严格 ≤1% 误差边界内压缩有效计算量。

---

## 2. 第一层：严格零精度损失加速（0.00% 偏差，Bit-Exact / Golden 不变）

第一层所有优化均不改变任何微架构语义、事件先后顺序、仲裁规则、缓存替换状态或浮点舍入结果。**验收硬红线**：开启第一层全部优化（Z1–Z5）后，与基线在所有测试集上 **逐周期（cycles）、指令数（insts）、访存计数（L1/L2/IC/HBM）、遥测字段 Bit-Exact 一致**，`make check-golden` 100% 通过。

```mermaid
flowchart TD
    subgraph L4L2["L4 / L2 Python 控制层"]
        Z5["Z5 批量调度与持久化 Cache-Key"]
        Z4["Z4 默认 .htrb 缓存与内容哈希"]
    end
    subgraph IPC["零冷启动常驻 RPC 层"]
        Z1["Z1 heterosim_cpu --server 常驻进程池"]
    end
    subgraph L1["L1 C++ 微架构引擎"]
        Z3["Z3 Ready-Bitmask + 事件地平线跳步"]
        Z2["Z2 硬件域无锁 OpenMP + 线性桶排序"]
        BUF["MemReq 缓冲池与零分配复用"]
    end
    Z5 --> Z4 --> Z1
    Z1 -->|"mmap 只读模板 + 管道/SHM RPC"| Z3
    Z3 --> Z2 --> BUF
```

### 2.1 Z1：常驻 C++ Worker Daemon（`heterosim_cpu --server`）

**目标**：彻底消除 `cycle_oracle.py:463,898`、`lockstep_layer.py:4340` 及 `runner.py:486` 中每次仿真调用 `subprocess.run()` 的冷启动开销。

1. **进程池架构**：
   - 在 `modules/microarch/src/main.cpp` 新增 `--server` 长驻模式，支持通过 Unix Domain Socket 或二进制帧协议（stdin/stdout length-prefixed JSON header + 可选共享内存 payload）循环接收作业请求。
   - Python 侧在 `MicroarchRunner` / `CycleOracle` 中维护一个按 `(binary_sig, arch, cal_sig, topo_sig, fidelity)` 分组的常驻 Worker 进程池，池大小由 `resource_plan` 控制；进程退出或异常时自动透明重启并重试单次任务。
2. **启动期预加载与状态复位隔离**：
   - Worker 启动时一次性完成 `arch` 参数、校准文件 `calibration.json`、系统拓扑 `fabric_topology` 路由表与 `TopologyFabric` 对象初始化，并常驻只读缓存。
   - 每个请求执行前执行轻量级 `reset_job_state()`：仅复位仿真计数器、时钟、`cu_pipe_`、`waves_` 与后端状态，严格保证跨作业 **无状态污染**（与独立冷启动进程 Bit-Exact 等价）。
   - 对大数组（`l2_`、`ic_`、`banks_`、`hbm_ch_`）采用按需分配与 `memset` / 脏区回清，避免每次 `std::vector` 向 OS 申请/归还大页内存。
3. **缓冲池与零解析返回**：
   - 引擎内部复用 `MemReq`（48B）、`Done`（24B）、`pool_`、`keep_`、`buckets_[kNumStages]`、`kv_`、`idx_` 等工作缓冲，消除每作业/每窗口堆分配。
   - 响应结果直接输出结构化 JSON（或二进制固定字段摘要），取代 `runner.py:114-400` 中 `parse_microarch_output()` 的数十次正则表达式文本扫描。
4. **共享内存通道（可选增强）**：
   - 对于 Lockstep 多核清单（`lockstep_manifest.json`）及大 `.htrb` trace，通过 `memfd_create` / POSIX `shm_open` 传递只读缓冲区句柄，避免临时文件创建、落盘与删除。

### 2.2 Z2：`CpuBackend::advance()` 无锁按硬件域 OpenMP 并行 + 线性时间桶排序

**目标**：消除 `hsim_backend.h:168-226` 中数据面 7 阶段串行 `std::sort(kv_)` 和串行 `stage_segment()` 瓶颈，释放多核吞吐同时保持绝对确定性。

#### 2.2.1 7 个 Stage 的物理独立域分析（基于 `hsim_model.h:868-895`）

根据 `stage_unit(const Config& c, int s, const MemReq& r)` 的真实映射关系，每个 Stage 内部的读写状态完全按硬件单元隔离，**跨单元无任何共享可变状态**：

| Stage 编号 | 枚举名 | `stage_unit()` 物理独立域 | 读/写共享状态数组 | 跨单元冲突 | 并行切分粒度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | `ST_L2` | XCD × L2-channel（或 XCD × L2-set） | `l2_[xcd]`、`l2ch_[xcd]`、`l2dep_[xcd]` | 无跨 XCD 冲突 | 按 **XCD** 分区并行（`0..n_xcd()-1`） |
| 1 | `ST_NOC` | GPU（`inst_of(c, src)`） | `noc_ring_[gpu]` | 无跨 GPU 冲突 | 按 **GPU** 分区并行（`0..sim_gpus()-1`） |
| 2 | `ST_XGMI_REQ` | 有向链路 `(src_gpu, home_gpu)` | `xgmi_req_[src*G + home]` | 无跨有向链路冲突 | 按 **有向链路** 分区并行 |
| 3 | `ST_IC` | GPU × HBM-channel（或再细分 `ic_sets`） | `ic_[g,ch]`、`icch_[g,ch]`、`ic_sharers_[g,ch]` | 无跨 `(gpu, ch)` 冲突 | 按 **GPU × HBM-ch** 分区并行 |
| 4 | `ST_HBM` | GPU × HBM-channel | `banks_[g,ch,*]`、`hbm_ch_[g,ch]` | 无跨 `(gpu, ch)` 冲突 | 按 **GPU × HBM-ch** 分区并行 |
| 5 | `ST_NOC_RSP` | GPU（`inst_of(c, home)`） | `noc_ring_[home]` | 无跨 GPU 冲突 | 按 **GPU** 分区并行（`0..sim_gpus()-1`） |
| 6 | `ST_LINK` | 有向链路 `(home_gpu, src_gpu)`（或写请求反向） | `link_[dir]`、`xgmi_rsp_[dir]` | 无跨有向链路冲突 | 按 **有向链路** 分区并行 |

> **关键边界说明**：  
> - 当 `combined_xgmi == true`（`c_.xgmi_en && c_.xgmi_prop_lat >= c_.eff_window()`）时，`ST_XGMI_REQ` 与 `ST_LINK` 共享物理 wire 状态，此时按 `stage_unit` 的物理链路 ID `(u, v)` 合并分区即可保持无锁并行。  
> - `ST_L2` 完成后触发的脏行写回（`REQ_WB`）派生：每个线程将待派生的 `(wa, wt, src_id)` 写入**线程私有向量 `thread_wb_[tid]`**，在 `ST_L2` 屏障后的串行轻量归并阶段按 `src_id` 升序追加到 `pool_` 并推入下一 Stage 桶，避免并行 `push_back` 和 `wb_addr_` 指针失效。  
> - 推进到后续 Stage 的请求 ID 同理先写入线程私有 `thread_next_[tid][ns]`，Stage 屏障后按原始顺序确定性归并。  
> - `FabricFeedbackBackend` 内部（`hsim_backend.h:450-457,482-529,832-834`）将 `req_info_` / `atomic_meta_` 替换为按 `gseq` 分片或按 `src_gpu` 分区的无锁直写槽位（或线程局部缓冲 + `advance()` 入口确定性合并），消除全局 `std::mutex mu_`。

#### 2.2.2 线性时间两级桶排序（取代全局 `std::sort(kv_)`）

在每个 Stage 内，传统实现将全部请求打包为 `(unit << 32) | t` 后执行全局 `std::sort()`，复杂度为 $O(N \log N)$。改进方案为：

1. **一级分桶（按并行域/硬件 `unit` 计数分布）**：  
   由于 `unit` 上界是编译/启动期已知的小常数（如 `n_xcd() * l2_channels`、`sim_gpus() * hbm_channels`、`num_gpu * num_gpu`），单遍计数前缀和即可完成 $O(N + U)$ 分桶，并直接把同一独立域的数据连续排布供对应 OpenMP 线程消费。
2. **二级排序（域内按时间 `t` 计数/基数排序）**：  
   单一窗口内请求时间戳 `t` 通常落在窄区间 `[t_min, t_min + W_eff)` 内（典型跨度数百至数千周期）。当 `span <= 8192` 时，使用线程私有 `scratch` 做 **稳定计数排序**（按原始 `pool_idx` 升序遍历），时间复杂度 $O(n_u + \text{span})$；超过阈值时自动回退至 `std::sort`（键为 `(t, pool_idx)`）。
3. **协同修复**：将 `hsim_core.h:5371-5374` 中 `sort_reqs_by_gseq()` 的无限递归 bug 修正为 `std::sort(nr.begin(), nr.end(), ...)`。

#### 2.2.3 确定性与 Bit-Exact 证明

- **引理 1（稳定全序不变性）**：设基线全局排序的比较谓词为 $K(i) = (\text{unit}(i),\, t(i),\, i)$，其中 $i \in [0, |pool|)$ 为请求在 `pool_` 中的唯一索引。一级按 `unit` 精确分桶保证不同 `unit` 间的相对归属与基线一致；二级按输入升序扫描并采用稳定计数排序（相同 `t` 保持较小 `i` 在前），因此每个 `unit` 桶内的最终序列与基线全局 `std::sort` **逐元素完全相同**。
- **引理 2（无跨桶写冲突）**：在任意单一 Stage $s \in [0, 6]$ 内，由上表可知不同并行域（如不同 XCD、不同 `(gpu, ch)`、不同有向链路）访问的 `DevState` 数组下标集合两两不相交：$\text{WriteSet}(D_a) \cap \text{WriteSet}(D_b) = \emptyset \; (a \neq b)$。因此多线程并发执行 `stage_segment()` 不存在任何数据竞争（Race-Free）。
- **引理 3（跨 Stage 顺序与归并确定性）**：新派生 `REQ_WB` 及转移至下一 Stage $ns > s$ 的请求，均在屏障后按**固定的线程/桶升序与原始 `pool_idx` 升序**归并进 `pool_` 与 `buckets_[ns]`。因此进入下一 Stage 时，`pool_` 中全部元素及下标与单线程参考实现完全一致。
- **结论**：由归纳法，$s=0 \dots 6$ 全流程输出、`Done` 集合顺序（以及后续 `ST_JOIN`）与串行 `CpuBackend::advance()` 严格 **Bit-Exact 等价**。

### 2.3 Z3：Ready-Bitmask、CU 下一唤醒时间跳步与精确 `next_event_horizon` 窗口推进

**目标**：消除 `hsim_core.h:595-599,1236-1241,1784-1789` 的 64-cycle 保守截断，以及 `hsim_core.h:3604-3665` 在全 stall 期间的逐周期空转扫描。

1. **CU 级 `Ready-Bitmask` 与 `next_wake_cycle` 维护**：
   - 在 `CuPipeState` 中维护 64-bit / 分块 `ready_wave_mask`（就绪可发射 Wave 位图）和 `next_wake_t`（该 CU 上最早发生以下任意事件的时间戳）：
     - `wb_q` 中最早 `ready_t`；
     - 在途寄存器 `reg_ready[r]` 最早到期时间；
     - 发射端口（`mma_free_` / `sfu_free_` / `valu_port_free_` / `smem_free_` / `vmem_free_`）释放时间；
     - Barrier 集合或 `ev_wake_t` 轮询到期时间。
   - 当某 CU 满足 `ready_wave_mask == 0` 且 `wb_q.empty()`（或仅包含未来 `ready_t > t` 项）时，直接将该 CU 的时钟快进 `t = std::min(s1, cu.next_wake_t)`，跳过中间全部零状态变化周期。
   - 在 XCD 外层维护 `xcd_next_wake_t = min(cu.next_wake_t for alive cu)`；当整个 XCD 处于 stall 且无本周期可发射/写回动作时，直接跳至 `std::min(s1, xcd_next_wake_t)`。
2. **精确 `next_event_horizon` 替换保守 64-cycle 截断**：
   - 现状分析：`hsim_core.h:4889-4898` 的 `next_event_horizon(cycle)` 扫描 `events_` 和 `waiters_`，当没有已排队的定时事件且所有等待 Wave 为纯阻塞（`ev_wake_t == INF32`）时返回 `INF32`；外层循环随即错误地退化到 `std::min<uint32_t>(step, 64u)`。
   - 零损改进：引入精确事件地平线 `exact_horizon(cycle)`，综合考虑：
     1. 未来定时信号事件 `min_{e in events_, e.t > now} e.t`；
     2. 轮询等待到期与超时 `min_{w in waiters_} (min(w.ev_wake_t, w.ev_deadline))`；
     3. 下一 kernel 启动时间 `next_launch_horizon(cycle)`；
     4. 数据面最快可能返回边界 `min_inflight_arrival`（若 `inflight_cnt_ > 0` 则受限于当前后端窗口 `W`，因新产生的远端完成事件必然经过窗口边界反馈；若 `inflight_cnt_ == 0` 则无此限制，可直接跳步至下一信号或启动事件）。
   - 同时将 `events_` 从每次 `process_events()` 排序的 `std::vector` 升级为按 `(t, addr)` 排序的最小堆 `std::priority_queue`，并将 `waiters_` 按 `ev_addr` 建立倒排索引，使事件触发复杂度从 $O(|W_{\text{wait}}|)$ 降至 $O(|\text{awoken}|)$。
3. **零损保障**：跳步仅跨越**数学上确定不发生任何状态转换、不发射指令、不写入任何寄存器/端口/信号**的空洞周期；在到达 `next_wake_t` 或窗口边界时完整恢复逐周期仲裁，因此仿真结果与逐周期扫描严格 Bit-Exact。

### 2.4 Z4：默认启用 `.htrb` 二进制缓存与零拷贝模板共享

**目标**：激活已实现但默认关闭的 `.htrb` 二进制管线，消除重复文本序列化、磁盘写入与文本解析开销。

1. **默认开启 `.htrb` 输出与复用**：
   - 将 `modules/kernel_isa/src/lockstep_layer.py:4156` 的 `emit_htrb` 默认值由 `False` 改为 `True`（保留 `--no-htrb` 或环境变量开关用于人工文本调试）。
   - 在 `cycle_oracle.py` 的 `_run_co_exact` 与 MLA S1+S2 路径中，以内容哈希作为缓存键（包含 `co_sha1`、指令抽取参数、`sim_ctas`、`waves`、`sim_loops`、`sharing_mode`、`grid_dim`、`cal_sig`、`.htrb` schema 版本），将编译好的 `.htrb` 持久化于可配置缓存目录（如 `.hsim_cache/htrb/`），替代“每次写临时 `.htr` → 执行 → `os.remove()`”模式。
2. **消除 `compile_htr_to_htrb()` 二次进程启动**：
   - 当前 `modules/microarch/python/htrb_codec.py:29-46` 每次编译都要单独 `subprocess.run([sim_bin, "--trace", src, "--compile-htrb", dst])`。
   - 接入 Z1 `--server` 后，编译指令作为常驻 RPC 请求执行；更进一步，在 Python 侧 `isa_extractor.py` 中直接按与 C++ `static_assert` 锁定的 `Inst`（48B）/`InstExt`（80B）二进制布局写出 `.htrb`（使用 `struct.pack` 或 `numpy` 结构化数组），跳过中间 `.htr` 文本生成与解析。
3. **C++ 侧 `mmap` 只读模板共享**：
   - `hsim_trace.h:315-420` 目前通过 `std::ifstream` 逐块 `read()` 进 `std::vector<Inst>`。由于 `Inst` 和 `InstExt` 均已满足 `static_assert(std::is_trivially_copyable<...>::value)`（`hsim_model.h:586-587`），升级 `.htrb` v2 格式支持 64-byte 对齐的段表（section table）后，`load_htrb_trace()` 可直接 `mmap(PROT_READ, MAP_PRIVATE)` 映射模板指令数组 `std::span<const Inst>` 与 `std::span<const InstExt>`，实现 OS 页缓存跨进程共享与接近零拷贝加载（仅在存在 `OP_PHASE` 时建立轻量的局部索引映射表）。

### 2.5 Z5：L2 批量调度与持久化 Cache-Key 优化

**目标**：消除 L4/L3/L2 在单步和跨运行之间的重复构造、序列化及缓存驱逐。

1. **扩大并持久化 L2/锁步缓存**：
   - 将 `io_oracle_mixin.py:184` 中 `_lockstep_cache_max` 默认上限从 `128` 提升为可配置 `4096`（并支持基于磁盘 SQLite / JSONL 的跨进程持久化缓存），配合键规范化（如 `cal_file`、`addr_trace`、`topo` 使用内容签名而非绝对路径，避免不同工作目录导致伪未命中）。
   - `runner.py:32-56` 已有进程内 `_FILE_SIG_CACHE`（键为 `(abspath, st_size, st_mtime_ns)`），可进一步以 `(inode, st_size, st_mtime_ns)` 为快路径键并持久化至跨进程缓存文件，避免新进程或跨目录重命名/硬链接时重复读取大文件计算 SHA-1。
2. **批量提交与异步流水（Batch RPC）**：
   - 当 `StepOracle.eval_step()`（`step_oracle.py:1756-1780`）同时派发 dense 层、MoE 层、LM-Head 及算子作业时，支持向 Z1 `--server` 进程池打包发送 Batch 请求（单个 IPC 往返携带多个算子任务，在 C++ 端按 `resource_plan` 调度执行）。
3. **Trace 模板复用与增量补丁**：
   - 对于参数仅在 `loop_iters`、`payload_bytes`、`comm_stage_id` 上变化的算子，L2 复用同一只读 `.htrb` 模板文件，仅通过 RPC 元数据下发覆盖参数，避免为每个 batch bucket 重复生成完整 trace 文件。

---

## 3. 第二层：受控微损加速（严格 ≤1% 误差，显式门控与披露）

第二层针对**物理仿真本身的高迭代计算量**，通过稳态外推、对称缩减与代理模型进一步提速。与第一层不同，第二层**默认关闭（opt-in）**，启用后必须满足三大工程铁律：

1. **误差硬门控**：在基准回归集上端到端 TTFT、TPOT、Throughput 及关键核周期误差 **严格 ≤1.0%**；
2. **自动回退机制**：一旦运行时方差、抽样审计偏差或触发非光滑拐点，自动无感回退至第一层全量零损仿真；
3. **透明披露**：所有生效的微损策略、缩减比例、审计命中率及置信区间必须写入 `execution_disclosures`（对齐 `modules/kernel_isa/src/lockstep_layer.py:3455` 与 `modules/framework_graph/src/pipeline.py:217` 现有披露契约）。

```mermaid
stateDiagram-v2
    [*] --> Warmup: 启动 Kernel / Step
    Warmup --> Sampling: 完成预热窗口 (冷 L1/L2 填满)
    Sampling --> CheckSteady: 连续窗口方差检测
    CheckSteady --> Extrapolate: "方差 < 0.5% 且允许策略 (M1/M2/M3)"
    CheckSteady --> FullExact: "方差 >= 0.5% 或命中禁用规则 / 拐点"
    Extrapolate --> Audit: "定期抽样审计 (如 5% 随机精确回放)"
    Audit --> Extrapolate: "实测偏差 <= 1.0%"
    Audit --> FullExact: "实测偏差 > 1.0% (触发回退并记录披露)"
    FullExact --> [*]
    Extrapolate --> [*]
```

### 3.1 M1：稳态循环早停 / SimPoint 采样

**适用对象**：具有大量同构主循环迭代的高耗时计算核（如长 K-dim GEMM、长 KV 上下文 FlashAttention / MLA、大规约循环）。

1. **触发条件（全部满足方可早停）**：
   - 完成最小预热迭代（确保 SQC I-Cache、L1/L2/MALL Cache 及 HBM Row Buffer 离开冷启动瞬态）；
   - 连续 $W_{\text{cnt}} \ge 3$ 个采样窗口（每窗口覆盖完整周期或固定循环步数）内，关键微架构指标变异系数 $CV = \sigma / \mu < 0.5\%$：
     - 窗口 IPC（`insts / cycles`）；
     - 各类 Stall 占比（memory / scoreboard / barrier / RF bank conflict）；
     - 有效 HBM 与 L2 带宽利用率、L2 命中率；
   - 剩余迭代数 $R_{\text{rem}}$ 足够大（避免对尾块占比较高的短核提前截断）。
2. **外推公式**：
   $$T_{\text{total}} = T_{\text{measured\_head}} + \frac{R_{\text{rem}}}{R_{\text{win}}} \cdot T_{\text{steady\_win}} + T_{\text{tail\_epilogue}}$$
   其中尾块（epilogue / final drain / L2 脏写回）若存在显著非稳态行为，仍按单窗口或真实尾段单独计费。
3. **严格禁用黑名单（硬门控）**：
   - **禁止**作用于非均匀通信与同步核：包括但不限于 **MORI**、**AllReduce / AllToAll / ReduceScatter / AllGather**、**QuickReduce**、**Barrier / Spin-Wait（`OP_CBRANCH wait=` / `OP_SDMA_QUIET`）** 及 **MoE 动态路由 / Straggler 不均衡核**。原因：此类核的尾部到达偏斜（incast / credit exhaustion / 尾包延迟）决定了端到端 makespan，稳态采样无法捕获突变。
   - 当核内含 `OP_ATOMIC`、`OP_SDMA*`、`OP_CLAIM_TICKET` 或 `dom=xgmi|rdma|sharp` 时，引擎自动禁用 M1 并在 `execution_disclosures` 中标记 `m1_skipped_comm_sync`。

### 3.2 M2：自适应代表性 CTA / XCD 缩减 + 抽样回退

**适用对象**：大规模对称计算核（如 `full_grid` 模式下各 XCD/CTA 工作负载同构的 Dense GEMM、Norm、RoPE、Elementwise、均匀 Attention）。

1. **缩减与保真缩放机制**：
   - 将每个 GPU 上的对称 XCD 或 CTA 集合按缩减因子 $S \in \{2, 4, 8\}$ 缩减为代表性子集（例如 8 XCD 缩减至 2 个或 1 个代表 XCD）。
   - **带宽与共享资源份额严格守恒**：同步将分配给代表子集的 L2 容量、L2 通道数、HBM 通道份额、MALL/IC 容量与带宽上限按 $1/S$ 等比缩小，并保持代表子集内 CTA 的访存步长与 Bank 哈希分布不变；对于已存在的 `io_scale_x16` 字段（`hsim_model.h:607`），严格区分 **非原子数据流量缩放** 与 **1:1 因果原子同步计数**。
   - 保持跨核 L2 驻留状态时，按缩减后的比例对齐地址映射，防止跨核命中率虚高或虚低。
2. **自适应抽样回退（Auto-Fallback）**：
   - 默认按低比例（例如 5%–10% 或每类算子形状首次出现 + 周期性复查）运行全量零损仿真作为锚点。
   - 若代表性缩减结果与全量锚点偏差 $|\Delta T| / T > 0.8\%$（保留 0.2% 安全余量以锁死 ≤1% 总预算），立即将该算子签名加入全量白名单并自动回退至零损全量执行，同时写入 `execution_disclosures`。
3. **禁用条件**：非对称多卡负载、cross-IOD 端口哈希不均衡（如 MI300X 4-IOD 物理链路 `(2,2,2,1)` 不对称分布）或显式 `--strict-full-grid` 调试模式。

### 3.3 M3：L4 分段代理模型（带不连续点护栏）+ 5% 随机精确审计

**目标**：针对 L4 高并发（1024–4096）DES 中密集出现的 `eval_step()`（`des_engine.py:529` → `step_oracle.py:1576`）调用，在光滑参数区间内避免重复触发 L2/L1 仿真。

1. **显式隔离不连续拐点（Piecewise Discontinuity Guardrails）**：  
   推理服务的 step 耗时随 `(batch_tokens, dec_seqs, pf_tokens, avg_dec_kv, avg_pf_kv, skew)` 变化，但并非全局光滑函数，必须显式识别并按 **分段边界（knots）** 切片，**严禁跨拐点内插**：
   - **HIP Graph / CUDA Graph Capture Bucket 阶跃**：来自 `profile["hip_graph_buckets"]` 与 `pad_to_hip_graph_bucket()`（`step_oracle.py:1619-1623`），不同 bucket 间存在 padding 突变与 eager/piecewise/full_graph 派发开销跳变；
   - **通信与重叠协议切换阈值**：
     - `tbo_min_batch_size`（`step_oracle.py:785`）：TBO/DBO 重叠开关切换点；
     - `quick_reduce_threshold_bytes`（`step_oracle.py:631,665,1820`）：QuickReduce 量化协议启停阈值；
     - `spec_disable_by_batch_size`（`step_oracle.py:1592`）：投机解码（MTP/EAGLE）关闭拐点；
     - 小包 OneShot P2P AllReduce 阈值（`cycle_oracle.py:1186` 中 `bucket <= 512KB` / `256KB` CU 分档）；
     - SDMA / RDMA / xGMI 协议与分片切换点；
   - **GEMM / MoE Tile 波次（Wave Quantization）台阶**：当 CTA 总数跨越 GPU CU 整倍数（例如 MI300X 304 CU）或 MoE 激活专家数突变时形成的阶梯跳变。
2. **光滑子区间分段插值**：
   - 每个封闭光滑区域内仅维护稀疏精确锚点（经第一层零损引擎求解），使用多线性插值（分段低维网格）或轻量化单调样条预测 `proj`、`attn`、`ffn`、`glue`、`comm` 各分量耗时（而非仅拟合总和，保留瓶颈归因能力）。
   - 若请求点距离最近锚点超出允许外推半径或位于未建档子区间，强制走精确仿真并将结果增量为新锚点。
3. **5% 随机精确审计闭环**：
   - 在代理命中期间，按固定随机种子以 **5% 概率**（`audit_rate=0.05`）旁路代理模型，同步执行真实第一层零损评估，记录相对误差 $\epsilon = |T_{\text{surrogate}} - T_{\text{exact}}| / T_{\text{exact}}$。
   - **动态熔断**：若滑动窗口内（如连续 20 次审计）P95 误差或单次最大误差 $> 1.0\%$，立即自动缩小对应子区间网格步长或降级该区域回全量精确计算；审计统计量（审计次数、平均误差、P95/Max 误差、熔断次数）写入输出报告的 `execution_disclosures`。

### 3.4 M4：可选自适应 `--fast-window` 窗口推进策略

**目标**：在 `--fidelity fast` 或用户显式指定 `--fast-window` 时，放宽事件/同步反馈检查粒度以换取进一步的控制面-数据面同步开销削减。

1. **工作机制与误差界**：
   - 默认零损模式使用精确物理窗口 $W_{\text{eff}} = \min(\text{l1\_lat}+\text{noc\_lat}+\text{l2\_lat}, \dots)$（保证跨 Stage 因果无违背）。
   - 开启 `--fast-window <mult>`（推荐上限 `mult <= 2.0`，且仅在计算占比高、跨核细粒度自旋同步低的核上启用）时，允许在无原子/信号事件活跃期间将窗口倍增至 `W_eff * mult`，减少 OpenMP 并行区切换与 `advance()` 调用频次；一旦检测到 `events_` 非空、`waiters_` 非空或 `REQ_ATOMIC` 进入，立即瞬时切回 `1.0x` 精确窗口。
2. **适用条件与约束**：
   - 理论误差来源仅限于高并发访存请求在窗口边界的轻微到达顺序扰动；实测建议限制在平均周期偏差 `≤0.5%`–`≤1.0%` 的负载区间。
   - **严禁**用于 `--fidelity cycle` 黄金校验或 `make check-golden`。
3. **透明披露契约**：  
   启用任一第二层策略（M1–M4）时，报告 JSON 必须包含结构化 `execution_disclosures` 条目（示例如下，与 `lockstep_layer.py` 现有风格一致）：

```json
{
  "layer": "L1",
  "code": "l1.accel.m1_steady_state_early_stop",
  "kind": "approximation",
  "summary": "稳态循环早停已生效：连续 3 个窗口 IPC/stall/BW 方差 < 0.5%，未作用于通信同步核",
  "affects": ["cycles", "latency"],
  "quantification": {
    "policy": "M1+M3",
    "error_budget_pct": 1.0,
    "sampled_iters": 16,
    "total_iters": 128,
    "audit_rate": 0.05,
    "audit_p95_err_pct": 0.42,
    "auto_fallback_count": 0
  },
  "source": "hsim_core.steady_state_controller"
}
```

---

## 4. 综合加速收益预测、精度护栏与三阶段落地路线

### 4.1 加速收益预测矩阵

> 下表加速比基于第 1 节热点拆解模型的 **工程预估区间**（基准环境：多核 x86 CPU，8–16 线程；以当前冷启动 + 文本 `.htr` + 串行 `CpuBackend` 作为 `1.0x` 基线）。实际收益须在各阶段落地后通过统一 benchmark 实测更新。

| 场景维度 | 基线痛点主导项 | 第一层零损加速（Z1–Z5，0.00% 偏差） | 第一层 + 第二层（Z1–Z5 + M1–M4，≤1% 误差） | 主机内存变化（相对基线） |
| :--- | :--- | :--- | :--- | :--- |
| **L2 单算子（短/中核，1–10 ms 仿真）** | H1 冷启动 + H5 `.htr` 解析 + H2 排序 | **5x – 15x**（Z1 消除冷启动 + Z4 `.htrb` 零拷贝占主导） | **8x – 25x**（长循环 GEMM/Attn 叠加 M1/M2） | 单 Worker 常驻约 **+80–200 MB**（缓存 L2/IC 与模板），并发磁盘临时文件趋近 0 |
| **8-GPU Stage 4e 锁步层（多核联合 `.co`）** | H1 + H2 串行数据面 + H3 64-cyc 截断 + H4 空转 + H5 多文件 I/O + H7 反馈锁 | **4x – 10x**（Z2 并行后端 + Z3 跳步 + Z4 `.htrb` 协同生效） | **6x – 18x**（对称计算核叠加 M1/M2，通信核保持全量） | `.htrb` 模板 `mmap` 共享减少多副本驻留，整体内存 **-20% 至 -45%**（峰值随线程私有桶略有小幅缓冲） |
| **1024–4096 并发 Full-Cycle 端到端 DES** | H6 小缓存抖动 + 以上全链路叠加 | **8x – 20x**（Z5 大缓存/持久化 + Z1 进程池 + Z2/Z3/Z4） | **25x – 80x**（M3 光滑区间分段代理 + 5% 审计拦截绝大多数重复步） | `_lockstep_cache` 扩至 4096 项约 **+30–80 MB**，总端到端常驻内存可控在 **< 2 GB** |

> **收益衰减说明**：对于极短的单次独立 CLI 调试命令（仅运行 1 个算子且进程立即退出），Z1 常驻池无复用红利，主要收益来自 Z2/Z3/Z4（预期约 **2x – 4x**）；而在批量回归、DSE 扫描与 L4 全流程模拟中，收益将接近区间上限。

### 4.2 CI 精度护栏设计

为防止加速优化引入静默精度回归，CI 流水线拆分为两条强制门禁：

| 门禁层级 | 触发范围 | 校验命令与核心断言 | 失败动作 |
| :--- | :--- | :--- | :--- |
| **Layer 1 零损门禁（硬阻断）** | Z1–Z5 任意合入（PR 必跑） | 1. 运行 `make check-golden`（校验 `modules/microarch/tests/golden/baseline.json`）：**cycles、insts、L1/L2/IC/HBM、remote、fabric telemetry 100% Bit-Exact（0 偏差）**；<br>2. 运行 `make check-invariance`（多线程 1/4/8 线程结果严格一致）；<br>3. 增加 **Server vs Cold-CLI 一致性测试**：连续提交 10 个异构算子任务至 `--server`，输出必须与独立 `subprocess.run` 逐字段一致；<br>4. 增加 **Z2 并行 vs 串行 `CpuBackend` 对拍测试**（覆盖含 `REQ_WB`、`ST_JOIN`、`ST_HBM` FR-FCFS、`combined_xgmi` 全部边界）。 | 直接阻断合入，禁止跳过 |
| **Layer 2 ≤1% 微损门禁（必跑 + 审计）** | M1–M4 策略合入与 Nightly 回归 | 1. 全量微架构/L4 基准集对比 Layer 1 精确基线：**端到端 `TTFT`、`TPOT`、`Throughput` 相对偏差均 ≤1.0%**；<br>2. 通信同步核禁用断言：MORI / AllReduce / Barrier / QuickReduce 用例必须确认 M1/M2 **未触发**；<br>3. 拐点隔离断言：在 `hip_graph_buckets`、`tbo_min_batch_size`、`quick_reduce_threshold_bytes` 边界两侧验证 M3 **不跨拐点插值**；<br>4. 披露契约断言：启用任一 Layer 2 策略时，输出 JSON 必须包含非空 `execution_disclosures` 且含 `error_budget_pct`、`audit_rate`、`audit_p95_err_pct`。 | 超误差阈值或缺失披露立即失败，触发默认关闭策略 |

### 4.3 三阶段落地路线图

```mermaid
flowchart LR
    P1["Phase 1: 零损核心 (1-2 周)"] --> P2["Phase 2: 引擎内并行与事件跳步 (2-3 周)"] --> P3["Phase 3: 受控 <=1% 微损与代理审计 (2-4 周)"]
    P1 -.->|"门禁: check-golden Bit-Exact"| G1["里程碑 M1: 消除冷启动与文本 I/O"]
    P2 -.->|"门禁: 1/4/8 线程一致 + check-golden"| G2["里程碑 M2: 释放多核吞吐与跳步"]
    P3 -.->|"门禁: TTFT/TPOT/Tput <=1% + 披露"| G3["里程碑 M3: 高并发端到端提速"]
```

| 阶段 | 交付内容（按优先级排序） | 关键改动文件（预期） | 退出验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase 1：零损核心**<br>（消除外围 I/O 与冷启动） | 1. 修复 `hsim_core.h:5371-5374` `sort_reqs_by_gseq()` 无限递归 bug；<br>2. 实现 Z1 `heterosim_cpu --server` 常驻进程池与 `MemReq`/工作缓冲复用；<br>3. 启用 Z4（`emit_htrb=True` 默认值 + `.htrb` 内容哈希持久化缓存）；<br>4. 落地 Z5（`_lockstep_cache_max` 扩容至 4096、文件签名快路径缓存、Batch RPC）。 | `modules/microarch/src/hsim_core.h`<br>`modules/microarch/src/main.cpp`<br>`modules/microarch/python/runner.py`<br>`modules/microarch/python/htrb_codec.py`<br>`modules/kernel_isa/src/cycle_oracle.py`<br>`modules/kernel_isa/src/lockstep_layer.py`<br>`modules/kernel_isa/src/io_oracle_mixin.py` | `make check-golden` 与 `make check-invariance` 100% 通过；Server 与 Cold-CLI 输出完全一致；L2 单算子提速 **≥5x**。 |
| **Phase 2：引擎内并行与事件跳步**<br>（打通 L1 多核扩展性） | 1. 落地 Z2（`CpuBackend::advance()` 7 Stage 物理独立域 OpenMP 并行 + 两级线性时间桶排序 + `REQ_WB` 线程私有归并 + `FabricFeedbackBackend` 无锁化）；<br>2. 落地 Z3（`Ready-Bitmask`、CU/XCD `next_wake_t` 跳步、精确 `next_event_horizon` 取代 64-cycle 截断、事件最小堆与 `waiters_` 倒排索引）；<br>3. 完成 `.htrb` v2 64B 对齐段表与 C++ `mmap` 只读模板共享。 | `modules/microarch/src/hsim_backend.h`<br>`modules/microarch/src/hsim_model.h`<br>`modules/microarch/src/hsim_core.h`<br>`modules/microarch/src/hsim_trace.h` | 启用 `HSIM_CHECK_ORDER` 与 TSAN 无数据竞争；`make check-golden` 100% Bit-Exact；8-GPU 4e 锁步层端到端提速 **≥4x–10x**；多核线程扩展性显著提升。 |
| **Phase 3：受控 ≤1% 微损与代理审计**<br>（高并发 DSE 与 Full-Cycle） | 1. 落地 M1 稳态循环早停（含方差检测与通信同步核硬禁用）；<br>2. 落地 M2 自适应代表性 CTA/XCD 缩减与低比例锚点自动回退；<br>3. 落地 M3 L4 分段代理模型（隔离 HIP Graph Bucket / TBO / QuickReduce / Tile 台阶拐点）+ 5% 随机精确审计闭环；<br>4. 落地 M4 可选 `--fast-window` 与统一 `execution_disclosures` 透明披露字段。 | `modules/microarch/src/hsim_core.h`<br>`modules/serving/src/step_oracle.py`<br>`modules/serving/src/des_engine.py`<br>`modules/kernel_isa/src/lockstep_layer.py` | 1024–4096 并发 Full-Cycle 端到端 **TTFT / TPOT / Throughput 误差全部 ≤1.0%**；所有近似路径均有 `execution_disclosures` 与审计日志；端到端综合提速达 **25x–80x**。 |

---

## 5. 风险与回退矩阵

| 风险项 | 影响层级 | 缓解与应急回退方案 |
| :--- | :--- | :--- |
| `--server` 常驻进程某次作业残留脏状态 | Layer 1（Z1） | 设计周期性/每 $K$ 次作业可选重启参数；CI 内置“同进程连跑异构核 vs 独立进程”逐位比对测试；异常时单次透明降级至 Cold-CLI。 |
| `ST_L2` / `ST_HBM` 并行排序或桶合并破坏稳定序 | Layer 1（Z2） | 严格保留 `(unit, t, pool_idx)` 确定性全序；在 `HSIM_CHECK_ORDER` 构建与 `make check-golden` 下强制校验；提供 `--backend-serial` 编译/运行时切换开关。 |
| 精确 `next_event_horizon` 漏算异步信号触发点 | Layer 1（Z3） | 仅在 `inflight_cnt_ == 0` 时允许跨越完整窗口长度；否则始终以上界 `W` 兜底检查后端 `Done` 回调并保留 deadlock guard（`hsim_core.h:571`）。 |
| M1 误伤含尾部同步偏斜的混合算子 | Layer 2（M1） | 采用白名单式 op 检测：一旦静态或动态出现 `OP_ATOMIC` / `OP_SDMA*` / `OP_CBRANCH wait=` / 远端域指令立即禁用 M1。 |
| M3 在未识别拐点附近出现 >1% 偏差 | Layer 2（M3） | 5% 持续随机精确审计自动监控滑动窗口 P95/Max 误差；超 1.0% 立即熔断代理并自动细分该子区间，或一键通过环境变量切换纯 Layer 1 模式。 |

---

## 6. 实测基准与落地验收汇总（Round 0–12）

> [!IMPORTANT]
> **实测值与工程预估严格区分**：第 4 节表 4.1 给出的是方案设计阶段的**原始工程预估区间**；本节所有表格数据均为代码落地后通过可复现基准脚本 [`tools/benchmark_e2e_accuracy_speed.py`](../tools/benchmark_e2e_accuracy_speed.py) 与对应回归测试套件**实际测得**的精确数字。

> **可复现命令**：`PYTHONPATH=. python3 tools/benchmark_e2e_accuracy_speed.py`（支持 `--quick` 跳过 `C=4096` 与 `--json` 结构化输出；以下 Round 12 端到端基准总墙钟耗时 `7.32s`，退出后残留 `heterosim_cpu --server` 进程数为 `0`）。

### 6.1 第一层：严格零损加速实测汇总（Z1–Z5，Bit-Exact / Golden 不变）

| 优化项 | 落地提交 / 验证入口 | 实测工作负载 | 实测耗时 / 关键指标 | 相对基线加速比 | 精度校验结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Z1 常驻 `--server` 进程池** | `4db977e`、`test_server_and_htrb_accel.py`；Round 12 **B2** | 10 个异构算子作业（`mi300x`/`mi355x`、`fast`/`cycle`、单/双 GPU） | Round 1 首次：`cold=397.1ms` → `incl_spawn=277.6ms` / `warm=258.5ms`；<br>Round 12 B2：`cold=314.8ms` → `single_warm=252.9ms` | **1.24x**（B2 实测）<br>Round 1：**1.43x–1.54x** | **Bit-Exact**（`rc`/`stdout`/`stderr`/解析指标零差异，仅归一化 `host <T> ms`） |
| **Z2 并行后端 + 两级线性桶排序** | `efc4486`、`test_z2_z3_bit_exact.py`；Round 12 **B3** | 2GPU×4XCD×8CTA/XCD 访存密集核（4 wave/WG，含 `peer=` 远端读，`cycles=46606`） | Round 12 B3 引擎耗时（3 次中位数）：`serial_t1=269.00ms`（wall `299.14ms`）→ `par_t2=168.50ms`（wall `205.64ms`）→ `par_t4=100.10ms`（wall `133.47ms`）；<br>Round 2 另测 `large_4g_4x_fast`：`80.8ms → 27.4ms` | **1.60x**（`t=2`）<br>**2.69x**（`t=4`）<br>Round 2 最大：**2.95x** | **Bit-Exact**（`exact=True`；`check-invariance` 8/8、`check-order` 8/8） |
| **Z3 精确事件地平线 + CU 空闲跳步 + Waiter 倒排索引** | `efc4486`、`2bbe65c`；`test_z2_z3_bit_exact.py`、`test_htrb_v2_and_sdma_det.py` | 阻塞+轮询混合 `CBR wait=` 事件唤醒（`50000` cyc 定时触发）；同卡跨 XCD 并发 `SDMA`/`SDMA_QUIET` | `ev_timeouts=0`、`ev_wakes=2`，`cycles ∈ [50000, 50500)`；跨 XCD `serial_t1 == par_t1 == par_t4 == par_t8` | 与 Z2 叠加消除 64-cyc 空转截断 | **Bit-Exact**（0 差异，无死锁/漏唤醒） |
| **Z4 `.htrb` v2 64B 对齐 `mmap` 缓存** | `4db977e`、`2bbe65c`；`test_htrb_v2_and_sdma_det.py` | 含 `pattern=` 与 `ADDRTABLE` 的 `.htr` ↔ `.htrb` v1/v2 往返加载基准 | `size_htr=18762B`、`size_v1=30996B`、`size_v2=31344B`；<br>Round 7 `load_s`：`htr=0.0024s`、`v1=0.0012s`、`v2_mmap=0.0017s`、`v2_read=0.0011s` | 加载 **1.41x–2.18x**（小 trace）；消除重复 `.htr` 解析与二次编译进程 | **Bit-Exact**（`.htr == v1 == v2_mmap == v2_read`） |
| **Z5 Batch RPC + `_lockstep_cache_max` 扩容 (128→4096)** | `bd58d3c`、`test_server_and_htrb_accel.py`；Round 12 **B2** | 10 个异构作业单次 NDJSON `{"batch": [...]}` RPC | Round 11：`cold=318.7ms` → `single_warm=258.5ms` → `batch_warm=250.9ms`；<br>Round 12 B2：`cold=314.8ms` → `single_warm=252.9ms` → `batch_warm=253.2ms` | **1.24x–1.27x** vs cold（**1.00x–1.03x** vs single，消除 9 次 IPC 往返） | **Bit-Exact**（混合合法/非法 `argv` 槽位隔离 `rc=2`） |
| **Z5 Persistent SQLite WAL L2 缓存** | `bd58d3c`、`test_persistent_cache_and_batch.py`；Round 12 **B5** | 5 个 `.htr` `cycle` 作业，冷未命中 vs 新 `KernelSimCache` 实例 L2 命中 | `miss=283.79ms`（`56.76ms/job`）→ `hit=0.378ms`（`0.076ms/job`），`l2_hits=5`，`db_bytes=119296` | **750.1x**（跨实例/跨进程 L2 命中） | **Bit-Exact**（`bit_exact=True`；默认 OFF，8×40 线程安全） |

### 6.2 第二层：受控 ≤1% 微损加速实测汇总（M1–M4，默认 OFF / Opt-in）

| 策略 | 落地提交 / 验证入口 | 测试场景 | 精确基线 vs 加速结果 | 相对误差 | 加速比 / 关键指标 | 门控与披露状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M1 稳态循环早停** | `d0b2e48`、`test_layer2_accel_accuracy.py` | 计算核 `LOOP 600`（以及 7 类通信/同步核禁跑用例） | `exact=127674` → `m1=126575`（`sampled=183/600`，`cv_max=0.004854`） | **0.8608%**（≤1.0%） | 窗口数 `482 → 151`（**3.19x**） | `atomic`/`sdma`/`cbr_event`/`dom_xgmi`/`dom_rdma`/`dom_sharp`/`multistream` 全部 **0.00% 跳过**（`l1.accel.m1_skipped_comm_sync`） |
| **M2 自适应代表性 XCD 缩减** | `d0b2e48`、`test_layer2_accel_accuracy.py` | `fmha`（`S=2`，4→2 XCD） | `exact=27011` → `m2=27163`（缩放后 `insts`/`ctas` 精确对齐） | **0.5627%**（≤1.0%） | 3 次中位数：`206.3ms → 27.8ms`（单次有 OpenMP 抖动） | 含原子/不可整除/多 GPU 自动跳过（**0.00%** 偏差） |
| **M3 L4 分段代理（C=1024）** | `d0b2e48`、Round 12 **B4** | DeepSeek-R1-671B 8×MI300X EP8，`reqs=1280, isl=128, osl=32, warmup=128` | `base=0.0993s` → `sur=0.0634s`，`hit_rate=81.00%`（`179/221`），`audits=10`，`p95=0.0000%`，`fallbacks=0` | `TTFT P50`: **0.0000%**<br>`TPOT mean`: **0.0090%**<br>`Tput out/tot`: **0.0000% / 0.0000%** | **1.57x**（解析 fast Oracle 上）；Round 6：`1.52x–1.59x`（`TTFT=0.0557%`、`TPOT=0.0173%`） | 已隔离 7 类拐点 + 5% 审计熔断，发射 `l4.accel.m3_piecewise_surrogate` |
| **M3 L4 分段代理（C=4096）** | Round 12 **B4** | DeepSeek-R1-671B 8×MI300X EP8，`reqs=4352, isl=128, osl=16, warmup=256` | `base=0.0991s` → `sur=0.1073s`，`hit_rate=85.20%`（`259/304`），`audits=10`，`p95=0.0000%`，`fallbacks=0` | `TTFT P50`: **0.0000%**<br>`TPOT mean`: **0.0000%**<br>`Tput out/tot`: **0.0000% / 0.0000%** | **0.92x**（注：仅包裹低成本解析 fast Oracle 时代理建档开销≈单步耗时；见 6.4 差异分析） | 同上；`peak_rss=72.5MB` |
| **M4 `--fast-window 2.0`** | `d0b2e48`、`test_layer2_accel_accuracy.py` | 计算核 + 事件等待回退核 | `exact=65103` → `m4=65103`；事件核 `fallback_to_1x_events=65`、`fast_windows=0` | **0.0000%**（≤1.0%） | 窗口数 `246 → 123`（**2.00x**） | 遇事件/等待器/原子瞬时切回 `1.0x` |

### 6.3 高并发 DES 峰值 RSS 与 CI 门禁状态

| 指标 / 门禁项 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| **`C=4096` 8-GPU EP8 DES 峰值 RSS（Round 10，含 v2 几何与多流）** | **`36.4–36.5 MB`**（远低于 2 GB 上限） | `max_active_seqs=4096`、`graph_replay_steps=3`、`eager_fallback_steps=1177` |
| **`C=1024` + `C=4096` B4 同进程对比峰值 RSS（Round 12）** | **`72.5 MB`**（远低于 2 GB 上限） | 含 B1–B5 完整内存峰值（`benchmark_e2e_accuracy_speed.py`） |
| **C++ 构建（`-O3 -std=c++17 -Wall -Wextra -fopenmp` + `HSIM_CHECK_ORDER`）** | **0 warnings / 0 errors** | `heterosim_cpu` 与 `heterosim_cpu_chk` 均通过 |
| **Layer 1 零损门禁（Round 11 全量回归）** | `check-golden`: **7/7 PASS**；`check-invariance`: **8/8 PASS**；`check-order`: **8/8 PASS** | `OMP_NUM_THREADS=2 make test-all && make check-order` 全绿 |
| **Python 全栈测试（Round 11）** | `test-microarch` / `test-kernel`（含 `test_io_modeling_studio.py` 23/23）/ `test-framework` / `test-serving` / `test-orchestrator` / `test-layers` **ALL PASS** | `test_server_and_htrb_accel.py` 10/10；`test_persistent_cache_and_batch.py` 10/10 |

### 6.4 实测结果与第 4 节原始工程预估的差异说明

1. **Z1 常驻 `--server` 与 Batch RPC（实测 `1.24x–1.54x` vs 预估 `5x–15x`）**：表 4.1 预估针对“单核执行时间极短且重复调用大配置/大校准文件”的高频 L2 场景；而在 B2 的 10 作业合成基准中，C++ 自身单次仿真的物理计算时间已占大头（每作业 ~25ms），因此冷启动消除表现为稳健的 `1.24x–1.54x`。当叠加 **Z5 SQLite WAL 持久化 L2 缓存**（B5）命中已计算算子时，跨实例加速比实测跃升至 **`750.1x`**。
2. **M3 分段代理（实测 `0.92x–1.59x` vs 预估 `25x–80x`）**：Round 12 B4 中 L2 基线使用解析 fast Oracle（配合 `step_memo`，`C=4096` 全程 304 次查询仅耗时 `0.0991s`），单步评估开销已低于毫秒级，导致代理模型的分段分桶与审计开销在 `C=4096` 上抵消了收益（`0.92x`）；而在 Full-Cycle C++ 锁步模式（单步评估达数十至数百毫秒）下，81%–85% 代理命中率将直接转化为预期的高倍端到端加速。
3. **Z4 `.htrb` v2 二进制体积与耗时**：小型合成 trace（18.7 KB 文本）因固定对齐头部与 `InstExt`（80B）展开，`.htrb` v2（31.3 KB）体积略大于文本 `.htr`，但其加载时间稳定在 `1.1–1.7ms` 并支持 `mmap` 零拷贝共享；体积极大时才能体现文本解析与多副本内存节省优势。

