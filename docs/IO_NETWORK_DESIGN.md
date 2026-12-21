# HeteroSim-GPU L1/L2 计算与 IO 拆分及网络仿真设计（P0–P3）

> 版本：2.9 扩展设计（2026-12-16）  
> 范围：Layer 1 (`microarch`) 与 Layer 2 (`kernel_isa`) 按 Die 边界拆分 Compute / IO 子模块，并新增 Die 级内存、scale-up xGMI3 与 scale-out RDMA 网络仿真能力。

---

## 1. 设计目标与原则

1. **语义与物理分离**：L2 只描述“做什么”（算子、集合算法、分块、协议），L1 只决定“多久/占多少资源”（Die、L2 slice、HBM 通道、链路、队列、credit）。
2. **以 Die 为边界**：每个 XCD / IOD / NIC / Switch 都是 `DieSpec`，任何一条物理/逻辑连接都是 `LinkSpec`；L1/L2 共享同一份版本化 `SystemTopology`，禁止在 L2 里硬编码 GPU/交换机参数。
3. **先逻辑拆分、保留兼容**：新增子模块不与既有 C++ 周期级引擎、`OperatorOracle` 标量接口冲突；单 Die / 旧接口回归保持通过。
4. **多保真度**：L1-memio 提供 `flow`（默认，快速流级 FIFO/processor-sharing）与 `packet`（MTU 分包、store-and-forward、credit 流控、ECN/PFC 指标）两档；L2-io 算法可插拔。
5. **可审计**：所有结果带拓扑名、阶段耗时、链路利用率/排队/credit/ECN 与 Die 流量；物理参数集中管理并注明来源。

---

## 2. 总体结构（P0–P3）

```mermaid
flowchart TD
  L2C["L2-compute (fast_oracle / cycle_oracle / isa_extractor)"] --> CT["ComputeTrace"]
  L2C --> MRS["MemRequestStream"]
  L2I["L2-io (l2_io/collectives.py + engine.py)"] --> FMS["FabricMessageStream"]
  CT --> L1C["L1-compute (microarch/python/compute.py)"]
  MRS --> L1M["L1-memio (microarch/python/memio.py)"]
  FMS --> L1M
  TOPO["SystemTopology (contracts/topology.py)"] --> L1C & L1M & L2I
  L1C --> REP["IoPerfReport / structured result"]
  L1M --> REP
```

| 层级/子模块 | 位置 | 职责 | 不负责 |
| :--- | :--- | :--- | :--- |
| **契约层** | `contracts/system.py`、`contracts/topology.py` | `DieSpec`、`LinkSpec`、`SystemTopology`、`ComputeTrace`、`MemRequestStream`、`CommOp`/`FabricMessageStream`、`IoPerfReport`；MI300X/MI325X/MI350X/MI355X arch pack 与拓扑生成 | 任何时序/网络算法 |
| **L1-compute** | `modules/microarch/python/compute.py`；原有 C++ `heterosim_cpu` 与 `runner.py` 保留为 cycle 级 per-kernel 计算后端 | 按 Die 计算 `ComputeTrace` 的 FLOPs/峰值/效率、group 并发与 per-XCD busy/util | 内存/链路/通信语义 |
| **L1-memio** | `modules/microarch/python/memio.py` | per-XCD L2 带宽、per-IOD HBM 带宽、XCD↔IOD SDF、PCIe、xGMI3、RDMA leaf/spine 路由；flow/packet 仿真；link/Die 指标 | 集合算法/算子语义 |
| **L2-compute** | 既有 `fast_oracle.py` / `cycle_oracle.py` / `isa_extractor.py` / `operator_engine.py` | 算子语义、ISA/CFG、Roofline/wave、标量 Oracle 兼容接口 | 链路级排队与拥塞 |
| **L2-io** | `modules/kernel_isa/src/l2_io/`（`collectives.py`、`engine.py`） | 集合通信算法选择、phase 划分、消息生成、分块、多节点去重 gamma、计算/通信重叠评估 | 物理链路/队列时序 |

---

## 3. P0：拓扑与负载契约

### 3.1 契约字段

- `DieSpec`: `id`, `kind`（`xcd|iod|nic|switch`）, `gpu_index`, `node_id`, `package_id`, `cus`, `l2_slices`, `hbm_stacks`, `hbm_channels`, `memory_gb`, `clock_ghz`, `metadata`。
- `LinkSpec`: `id`, `src`, `dst`, `kind`（`noc|die|xgmi|pcie|rdma`）, `bandwidth_gbps`（每方向 raw GB/s）, `latency_us`, `wire_efficiency`, `mtu_bytes`, `credit_bytes`, `count`, `bidirectional`, `protocol`, `metadata`。
- `SystemTopology`: `name`, `gpu_arch`, `gpus`, `nodes`, `gpus_per_node`, `dies`, `links`, `metadata.arch_spec`（峰值算力/HBM/L2/xGMI/NIC 参数）；提供 `validate()`、`strict_validate()`、`from_json/to_json`、`gpu_iod_die()`、`gpu_nic_die()`、`directed_edges()`、`summary()`。
- 负载 IR：
  - `ComputeOp` / `ComputeTrace`：`op_id`, `op_type`, `m/n/k`, `flops`, `precision`, `layers`, `repeats`, `group_id`, `duration_us`, `die_ids`, `gpu_index`。
  - `MemRequest` / `MemRequestStream`：`req_id`, `bytes`, `target`（`l2|hbm|remote_gpu|remote_node`）, `kind`（`read|write|atomic`）, `source_die`, `source_gpu`, `target_gpu`, `op_id`, `count`, `ready_us`, `coherence`（`auto|none|directory|snoop|mesi|moesi`）, `line_bytes`, `atomic_op`, `memory_order`, `fence`, `metadata`。
  - `CommOp` / `FabricMessage` / `FabricMessageStream`：集合类型、参与者、算法、协议、`msg_bytes`、分块；每个消息带 `msg_id/comm_id/src_gpu/dst_gpu/size_bytes/protocol/phase/kind/ready_us`。
  - `IoPerfReport`：`fidelity`, `total_us`, `compute_us`, `exposed_io_us`, `phases_us`, `latency_p50/p99_us`, `link_metrics`, `die_metrics`, `bottlenecks`, `metadata`。

### 3.2 物理参数（`contracts/topology.py`）

| 参数 | MI300X | MI325X | MI350X | MI355X | 来源/说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 工艺/架构 | CDNA3 | CDNA3 | CDNA4 | CDNA4 | AMD 产品页 |
| XCD / IOD | 8 / 4 | 8 / 4 | 8 / 2 | 8 / 2 | AMD 产品页/平台页；`hsim_arch.h` 一致 |
| CU / 频率 | 304 / 2.10 GHz | 304 / 2.10 | 256 / 2.20 | 256 / 2.40 | AMD 产品页；频率含 boost 设定 |
| HBM | 192 GB HBM3, 5.3 TB/s | 256 GB HBM3E, 6.0 TB/s | 288 GB HBM3E, 8.0 TB/s | 288 GB HBM3E, 8.0 TB/s | AMD 产品页/平台页 |
| Infinity Cache / L2 | 256 MB / 4 MB per XCD | 同左 | 同左 | 同左 | AMD 产品页 + `hsim_arch.h` |
| xGMI 链路 | 7 links × 64 GB/s raw, 128/170 wire eff | 同左 | 7 × 76.8 GB/s | 7 × 76.8 GB/s（153 GB/s peak link） | `hsim_arch.h` / AMD 平台页；线效率含头/CRC/RS-FEC |
| NIC / rail | 默认 1 × 400G（50 GB/s, 0.88 eff） | 同左 | 1 × 800G（100 GB/s） | 1 × 800G（100 GB/s） | 原 `fast_oracle.py` 参数，可 `nics_per_gpu` 覆盖 |
| PCIe | Gen5 x16 64 GB/s/dir，0.92 eff | 同左 | 同左 | 同左 | PCIe 5.0 规格近似 |
| SDF XCD→IOD | 4 lanes × 128 B/clk ≈ 1.075 TB/s | 同左 | 8 lanes × 128 B/clk ≈ 2.25 TB/s | 8 lanes × 128 B/clk ≈ 2.46 TB/s | `hsim_arch.h` `noc_sdf_lanes` 推导 |
| 计算峰值（dense） | BF16 1307 / FP8 2615 TFLOPS | 同左 | BF16 2307 / FP8 4614 / FP4 9228 | BF16 2517 / FP8 5033 / FP4 10066 | 按 `fast_oracle.py` 每 CU 每周期 FLOPs 对齐 |

> **物理 IO 参数标定（`modules/microarch/config/calibration_io.json`）**：SDF lane/wire efficiency、xGMI、PCIe/NIC 有效效率、NIC/switch 跳延迟、HBM/L2 效率以及一致性/DCQCN 参数均可在该文件中按架构覆盖，每个字段在 `provenance` 中标注 `source / unit / status`（当前均为 `uncalibrated_estimate`，待硅片微基准替换为 `microbenchmark`）。`build_system_topology(..., io_cal_path=..., no_io_cal=False)` 加载并做严格校验（未知 arch/键、非正数、非法 JSON 均报错），结果写入 `topology.metadata.io_calibration`（含文件路径、SHA-256、实际覆盖键）。

---

## 4. P1：L1 拆分为 L1-compute 与 L1-memio

### 4.1 L1-compute（`modules/microarch/python/compute.py`）

- `flops` 为跨目标 Die 的总量；`die_ids` 为空时使用该 GPU 全部 XCD。
- 时长：`flops / (peak_tflops(precision) × efficiency × min(1, |target_dies|/N_xcd) × 1e6)`（等价于 `flops / (peak_effective_flops_s) × 1e6` us），`efficiency` 默认 0.85。
- 同一非空 `group_id` 的算子并发执行（组时长取 max），其余按 trace 顺序串行。
- 输出 per-Die `busy_us / compute_util_pct`、per-op 时间线、`achieved_tflops`。
- 原有 C++ `heterosim_cpu` + `MicroarchRunner` 继续负责逐 kernel 周期级微架构仿真；`compute.py` 负责系统级 Die 视角的 compute trace。

### 4.2 L1-memio（`modules/microarch/python/memio.py`）

- **路由**：在 `SystemTopology.directed_edges()` 上按协议做最短路径：
  - `xgmi`/同节点 `auto`：XCD→IOD→xGMI 直连对端 IOD；
  - `rdma`/跨节点 `auto`：IOD→PCIe→NIC(rail)→leaf→(spine)→leaf→NIC→PCIe→IOD；显式 `metadata["rail"]` 优先，否则按健康 rail 的最低负载（`rail_load`）自适应选择；支持 `FabricMessage.src_die/dst_die` 直接路由到交换机 Die（SHARP 网内归约）；
  - 内存请求：`l2` 映射到源 XCD 虚拟 L2 端口；`hbm` 经 XCD→IOD die link + per-IOD HBM 虚拟端口（带宽 `hbm_peak × eff / IOD 数`）；`remote_*` 转成 fabric 流。
- **flow 档**：每条消息在每跳链路按 FIFO 序列化，记录 `queue_delay`、`free_at`、`busy_us`、`tx_bytes`；credit 窗口折算为有效带宽上限（`credit_bytes / (2×latency)`）；超过 ECN/PFC 延迟阈值记 `ecn_marks / pfc_pause_us`。
- **packet 档**：按路径最小 MTU 分包，事件堆驱动 store-and-forward；每条链路有 `deque` 队列、串行服务、`credit_bytes` 窗口与信用返还事件；统计 `max_queue_bytes`、`credit_stalls/credit_stall_us`、`ecn_marks`、`pfc_pause_us`；包数超过 `max_packets` 自动回退 flow 并在 metadata 标注。
- **一致性/原子语义（opt-in，默认 `none` 保持旧行为）**：`MemRequest.coherence` 或流级 `coherence_protocol` / `simulate_memio(..., coherence="directory"|"snoop")` 启用。目录协议按 `(home_gpu, cache line)` 维护 sharer/owner/dirty：读触发目录查找，命中脏 owner 触发召回+snoop，写/原子操作向旧 sharer 发失效并计算 `inval_lat_us`；snoop 协议写操作广播到其余 GPU。`kind="atomic"` 额外按本地/远端原子 RMW 流水线计费（`atomic_local_lat_us` / `atomic_remote_lat_us`），并输出 `directory_lookups / snoops / snoop_broadcasts / invalidations / dirty_recalls / remote_atomics / local_atomics / atomic_ops / coherence_penalty_us / atomic_penalty_us`。超过 `max_tracked_lines` 时按行数比例折算并标注 `tracked_lines/total_lines`。
- **DCQCN（packet 档，可通过 `dcqcn=True/False` 或标定文件开关）**：发送端维护每流 `rate/cwnd/inflight`，按 `rate` 进行 packet pacing；链路排队超过 `ecn_delay_us` 时标记 ECN 并向源端回传 CNP，源端按 `alpha` 做乘性降速/降窗（`rate *= 1-alpha/2`）、每 RTT 做加性恢复；输出 `rate_reductions / cnp_received / rate_recoveries / flows_congested / total_cnp_sent / avg_rate_drop_pct / max_rate_drop_pct / final_rate_gbps`。`credit_bytes` 流控仍独立生效。
- **C++ 加速后端**：`simulate_memio(..., backend="python"|"cpp"|"auto")`。`cpp` 将已路由 flow（含 `extra_us`、MTU/credit/链路参数）写入 JSON trace，调用 `heterosim_cpu --io-stream <trace> --io-fidelity flow|packet --io-out <out>`；`modules/microarch/src/hsim_io_engine.h` 以相同事件语义执行 flow/packet/credit/ECN/PFC/DCQCN 并输出链路状态与流完成时间。`auto` 在 packet 档且本地存在可执行 `heterosim_cpu` 时走 C++，失败自动回退 Python 并在 `metadata.cpp_fallback_reason` 记录原因。
- **组合**：`simulate_memio(..., compute_us=..., overlap=True/False)` 计算 `total_us / exposed_io_us`；返回符合 `IoPerfReport` 契约的完整字典（链路指标、Die 指标、瓶颈列表、`coherence`、`dcqcn`、`engine`）。
- **“计费点”**：请求排队在发起链路、序列化在链路服务端、传播延迟在链路尾部；计算 stall 由 `compute_us` 与 IO makespan 的重叠关系结算，避免重复计时。

---

## 5. P2：L2-io 集合通信与 scale-up 互连

### 5.1 算法与 phase（`l2_io/collectives.py`）

| 集合 | 单节点算法 | 多节点算法 | 说明 |
| :--- | :--- | :--- | :--- |
| AllReduce | `oneshot`、`twoshot`、`ring`（RS/AG 各 N-1 个顺序 step phase）、`tree`（reduce-up/broadcast-down 逐层 phase）、`rhd`（递归折半倍增 log2(N) RS+AG 逐步 phase） | `hierarchical`：intra xGMI RS → inter RDMA **逐步 RHD**（节点数为 2 的幂；否则逐步 ring）→ intra xGMI AG；`sharp`：intra RS → GPU→leaf / leaf→spine 网内归约与广播 → intra AG；多 rail 大 RDMA 消息按 rail 条带化 | 自动选择：N≤2 或小消息用 oneshot，否则 twoshot；`auto` 多节点默认 hierarchical |
| AllToAll | `direct`（每对 `S/(N-1)`） | `hierarchical`：intra dispatch → inter RDMA dispatch/combine（含 topk 去重 gamma）→ intra forward | `gamma = min(1, max(1/topk, P_hit/(topk/N_nodes)))` |
| AllGather / ReduceScatter | `pairwise` / `ring`（逐步 phase） | 同左，自动走 xGMI/RDMA | 每条消息带 phase |
| SendRecv / Broadcast / Barrier | `sendrecv`、`flat`/`tree`（按层 phase）、`barrier` | 同左 | `p2p`→`sendrecv`，`xgpu_barrier`→`barrier` |
| PD KV Transfer | 按 pair 分块（默认 1 MiB chunk，`kind="kv"`，RDMA） | 同左 | 供 PD 分离 KV 传输详细网络评估 |

### 5.2 引擎（`l2_io/engine.py`）

- `L2IoEngine.evaluate(collective, msg_bytes, participants, compute_us, overlap, fidelity, dcqcn=None, coherence=None, backend="python", cpp_bin=None, ...)`：
  1. `plan_collective` 生成 `CommOp` 与 phase 消息；
  2. 逐 phase 调用 L1-memio（phase 间串行，phase 内并发共享链路队列），汇总 phase 耗时、link/die 指标、p50/p99 与瓶颈；
  3. 按 `overlap` 计算 `total_us / exposed_io_us`；
  4. 返回 `IoPerfReport.to_dict()`。
- 接入既有 Layer 2：`CalibratedAnalyticCache.run_system_comm(...)`（`fast_oracle.py`）可直接按 `multi_arch / num_gpus / gpus_per_node / mode / msg_bytes` 评估并返回完整 `IoPerfReport`；旧 `run_xgmi_comm()` 保持兼容。
- 独立 CLI：`python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --collective alltoall --bytes 16M --out-dir runs/io_out`；支持 `--algo sharp|rhd|tree|ring|autotune|flat`、`--autotune`、`--objective latency|throughput|tail|energy|balanced`、`--autotune-fidelity flow|packet|shortlist_packet`、`--autotune-topk`、`--autotune-cache/--no-autotune-cache`、`--backend cpp|auto`、`--dcqcn/--no-dcqcn`、`--io-cal-file`、`--no-io-cal`。

---

## 6. P3：Scale-out 网络与系统集成

- **拓扑**：每 GPU 可配置 `nics_per_gpu`（默认 1，可多 rail）；NIC 经 PCIe Gen5 接入 IOD；每 rail 独立 leaf 交换机，每 8 节点一组 leaf；>8 节点自动加入 spine 交换机（每 rail 2 台），形成 leaf-spine 多跳路径。64 卡（8 节点）单 leaf，128 卡（16 节点）走 `leaf→spine→leaf`。
- **拥塞/流控指标**：link 级 `utilization_pct`、`avg_queue_delay_us`、`max_queue_delay_us`、`credit_stalls/credit_stall_us`、`ecn_marks`、`cnp_sent`、`pfc_pause_us`、`max_queue_bytes`；Die 级 `tx/rx/hbm/l2/fabric_bytes`；`bottlenecks` 自动列 Top-5。packet 档默认按 `calibration_io.json` 开启 DCQCN 并输出 `metadata.dcqcn`；多 rail 通过 `nics_per_gpu` 与消息 `metadata.rail`/条带化实现细粒度映射。
- **C++ 大 trace 引擎**：`heterosim_cpu --io-stream trace.json --io-fidelity packet --io-out out.json` 可直接处理百万级 packet trace（与 Python 引擎逐字段一致：makespan、flow latency、link `tx_bytes/ecn_marks/credit_stalls`、DCQCN 计数）；`heterosim_cpu --help` 已列出参数。
- **集成点**：
  - `DisaggregatedPDServingModel.evaluate_kv_transfer_network()` 返回 KV 传输的 `total_us / latency_p99 / bottlenecks / top_links`，并写入 `run()["kv_network"]`；
  - `orchestrator` 的 `kernel_summary["io_topology"]` 与 `e2e_report.md` 输出 Die 拓扑摘要；
  - `microarch/__init__.py` 与 `microarch/python/__init__.py` 均导出 `ComputeEngine / run_compute_trace / simulate_memio / simulate_cosim / build_cosim_trace / tasks_from_compute_trace / format_cosim_markdown`；
  - `kernel_isa/__init__.py` 导出 `L2IoEngine / plan_collective / format_io_report_markdown`。

---

## 7. 验证结果（2026-12-16）

- WSL Ubuntu-24.04：`check-golden` 7/7、`test-microarch`、`test-kernel`（含新增 `p0_p3_die_system_io`）、`test-framework`、`test-serving`、`test-orchestrator` 全部 PASS（RC=0）。
- 代表性数值（可复现）：
  - MI355X 8 卡，GEMM `4096×4096×7168` FP8：compute = `56.2 us`（2.40 GHz 峰值 5033.2 TFLOPS × 0.85）；
  - MI355X 单卡 `64 MB` HBM + `16 MB` L2 内存流：`47.4 us`（XCD→IOD SDF 64 MB @2.46 TB/s + per-IOD HBM 64 MB @3.4 TB/s）；
  - 8 卡 16 MB AllReduce：twoshot `73.4 us` vs oneshot `290.6 us`（与 `2S/N / link_bw` 一致）；
  - 64 卡 16 MB AllReduce / AllToAll：hierarchical（双向逐步 RHD，8 phase）与 SHARP（4 phase，含 `switch_reduce` 虚拟链路）及 AllToAll（同时触及 xGMI/PCIe/RDMA）；
  - 4-rail 64 卡 AllToAll（4 MB）：MI355X `30.9 us` < MI300X `39.2 us`；
  - 128 卡 16 节点 SHARP：6 phase（含 `sharp_leaf_to_spine_reduce` / `sharp_spine_broadcast`）；
  - 一致性：directory（3 个请求/5 行 + 1 远端原子）`directory_lookups=6, invalidations=2, dirty_recalls=1, snoops=0, remote_atomics=1, coherence_penalty=1.684 us, atomic_penalty=0.77 us`；snoop 写广播 7 peers；
  - DCQCN（8 卡 7→1 incast 256KB RDMA，ecn 0.001us）：无 DCQCN `46.34 us` → 开启 `54.35 us`，`rate_reductions=201, cnp_received=387, avg_rate_drop_pct=84.5%`；
  - C++/Python 对拍：flow/packet/DCQCN/coherence+atomic 全部 `makespan` 误差 0，链路 `tx_bytes/ecn_marks/credit_stalls` 与 DCQCN 计数完全一致；16,384 packet trace Python `0.166 s` vs C++ `0.041 s`，64 卡 4-rail AllToAll packet（1.35M packets）由 C++ 引擎完成约 25 us 仿真；
  - 128 卡（16 节点）路径包含 `leaf→spine→leaf`（PCIe+RDMA×4 跳，单向传播延迟约 5.4 us）。
- `make test-all` 全量回归（含 `check-invariance`、`check-golden`、各层独立测试与 `test-layers`）已通过。

---

## 8. 历史限制演进状态（#1–#4 已在 §9–§10 落地，仅 #5 待真实硅片测量）

> 2026-12-16 第二轮落地了基础 C++ IO 引擎/一致性/集合/DCQCN/标定框架；随后第三轮（§9）与第四轮（§10）已解决原 #1–#4 的全部建模边界，当前**唯一待外部硬件补齐项为 #5**：

1. ~~C++ 集成边界~~（**已在 §9.1 & §10.1 解决**：`hsim_cosim.h`/`cosim.py`、`SharedCycleClock`、`CycleFabric`/`--fabric-feedback` 与 packet 固定点反馈已落地）。
2. ~~一致性协议抽象层级~~（**已在 §9.2 & §10.2 解决**：MESI/MOESI、目录硬件队列与背压、L0+L1 Probe Filter、SC/TSO/RCpc 内存模型与原子竞争/回滚已落地）。
3. ~~集合算法与 SHARP 粒度~~（**已在 §9.3 & §10.3 解决**：多目标 autotune + Pareto + 缓存、SHARP `switch_reduce` 虚拟归约单元与自适应 rail/故障降级已落地）。
4. ~~DCQCN/PFC 简化~~（**已在 §9.4 & §10.4 解决**：概率 ECN、动态 α、QCN 状态机、CNP 抑制、PFC 优先级/死锁检测/watchdog 与交换机共享缓冲 XOFF/XON 已落地）。
5. **参数标定状态（仍开放）**：`calibration_io.json` 提供字段级 provenance 与覆盖机制，但仓库默认值仍为 `uncalibrated_estimate`（SDF/PCIe/NIC/switch/一致性/DCQCN/SHARP/energy 初始值），需在目标 MI300X/MI355X + 实际 NIC/交换机上用 `docs/IO_CALIBRATION_RUNBOOK.md` 与 `tools/calibrate_io.py` 替换为 `microbenchmark`。

## 9. 第三轮深化（2026-12-16）

本轮针对第 8 节 #1–#5 的剩余限制继续深化：

### 9.1 联合计算/通信 co-simulation（#1）

- 新增 `modules/microarch/python/cosim.py` 与 C++ `src/hsim_cosim.h`（`heterosim_cpu --cosim-stream <json> --cosim-out <json>`）。
- 输入：`compute_tasks`（支持 `duration_us` 或内核周期换算 `cycles / freq_ghz / 1000`；`tasks_from_compute_trace()` 可由 `ComputeTrace` 或 `cycles_by_gpu` 内核周期输出生成）与 `flows`（支持任务 `flows_start` / `flows_end` 释放、任务/flow `depends_on` 依赖门控、`sync_after_comm` 同步语义）。
- 同一离散事件时间轴上调度任务与 flow-level 链路资源，输出 `total_us / compute_busy_us / compute_active_us / comm_active_us / overlap_us / comm_exposed_us / compute_only_us / serial_us / speedup` 及 task/flow 时间线。
- 相比 `max(compute_us, io_makespan)` 窗口模型，可表达“某任务结束后异步发起通信、后续任务与其重叠/等待”的细粒度关系；C++ 与 Python 后端结果一致。
- 边界：仍为 cycle 级任务时长 + flow 级链路时序的联合调度，尚未把每个 packet 事件反压到指令级 scoreboard（属于后续 cycle-exact packet/kernel 联合仿真）。

### 9.2 一致性协议深化（#2）

- `coherence` 新增 `mesi` / `moesi` 显式行级状态机（I/E/S/M/O）：记录 `state_transitions`、`writebacks`、`downgrades`、`owned_supply`；MOESI 下 M→O 保留脏 owner 并由 owner 供数。
- 目录分片：`dir_shards`、`dir_shard_conflicts`、`dir_shard_queue_us`、`dir_shard_conflict_penalty_us`；目录容量 `dir_capacity_lines` 溢出后转入 snoop 广播回退（`directory_overflows` / `overflow_fallbacks`）。
- 多级 Probe Filter：`probe_filter_levels`、`probe_filter_hits/misses/lat_us`。
- 原子语义：`MemRequest.memory_order`（`relaxed|acquire|release|acq_rel|seq_cst`）与 `fence`；按 `(home_gpu, line)` 做 RMW 串行化（`atomic_contention` / `atomic_serialization_us`），支持 CAS 重试回滚（`cas_attempts`/`cas_contended_fail` → `atomic_rollbacks`）。
- 大块请求：超过 `max_tracked_lines` 的剩余行按 `coherence_pipeline_width` 并行折算（`overflow_scaled_lines`），不再线性假设全串行。
- 标定：`calibration_io.json` 的 `defaults.coherence` 新增分片/容量/Probe Filter/原子竞争与回滚/内存序/流水宽度默认值（仍为 `uncalibrated_estimate`）。

### 9.3 集合算法 auto-tuning、SHARP 归约单元与自适应 rail（#3）

- `L2IoEngine.evaluate(..., algo="autotune")` 或 `autotune=True`（CLI `--autotune`）：运行时评估候选算法（多节点 AllReduce: hierarchical / sharp / rhd / ring；单节点: twoshot / ring / rhd / tree / oneshot；AllToAll、AllGather/ReduceScatter、Broadcast 同理）并选择 flow 档最优，输出 `metadata.autotune.{selected,best_us,candidates}`。
- SHARP 改为显式 `switch_reduce` 虚拟链路：按交换机 die + 归约单元编号建模，带 `reduce_gbps`（每单元）、`units_per_switch`、`buffer_bytes`（credit 窗口）、`latency_us`、`mtu_bytes`；报告 `metadata.sharp.{reduce_links,total_reduce_bytes,reduce_credit_stalls,reduce_queue_delay_sum_us,max_utilization_pct}`，可观察多 slot/多租户争用与小 buffer 背压。
- 自适应 rail 与故障降级：`set_link_failures(topology, link_ids)` 标记链路故障；`_RouteCache` 跳过 failed 链路，按 `rail_load` 选择最轻负载健康 rail，显式 stripe rail 失效时自动回退其余健康 rail；同节点 `auto` 协议在 xGMI 失效时回退 RDMA 路径。
- 默认计费结果（MI355X）：64 卡 16MB AllReduce hierarchical `305.5 us`、SHARP（8 单元）`239.7 us`、autotune 自动选 SHARP；单归约单元+256KB buffer 时 SHARP 退化到 `1631.3 us` 且 `reduce_credit_stalls=128`；4 rail 64 卡 AllToAll `30.9 us`，故障 2 条 rail 后 `50.4 us`。

### 9.4 DCQCN / PFC 细节（#4）

- 概率 ECN：`ecn_mode="probabilistic"`（默认）按 `(delay - ecn_min)/(ecn_max - ecn_min) * ecn_max_prob` 计算标记概率，使用 C++/Python 一致的整数哈希确定性采样；可切回 `threshold`。
- 动态 α：`alpha_init` / `alpha_g` / `alpha_decay_interval_us`，CNP 到达时更新 `α ← (1-g)α+g`，超时按 `(1-g)^n` 衰减；降速倍率改为 `1 - α/2`。
- CNP 抑制/定时器：每 flow `cnp_suppress_us` 内不重复发 CNP，统计 `cnp_suppressed`；`cnp_interval_us` 控制降速最小间隔。
- PFC 帧与 watchdog：排队超 `pfc_delay_us` 时按 `pfc_quantum_us` 向源端发真实 pause 帧并暂停其 `FLOW_SEND`；持续暂停超 `pfc_watchdog_us` 记 `pfc_watchdog_hits` 并截断暂停；`pfc_pause_us` 改为实际 pause 时间，新增 `pfc_pause_frames`。
- 指标：`metadata.dcqcn` 增加 `ecn_mode/alpha_init/alpha_g/cnp_suppress_us/cnp_suppressed/pfc_pause_frames/pfc_watchdog_hits`；链路指标增加 `cnp_suppressed/pfc_pause_frames/pfc_watchdog_hits`。C++/Python 对拍完全一致。

### 9.5 标定导入与 Axis 2/7 回归工具（#5）

- 新增 `tools/calibrate_io.py`：`--template` 生成测量模板；`apply_measurements()` 校验测量键/正值并写入 `arch.<arch>` 或 `defaults.{coherence,dcqcn,sharp}`，把对应 `provenance[*].status` 更新为 `microbenchmark` 并记录 host/时间/命令，追加 `calibration_runs`。
- 新增 `docs/IO_CALIBRATION_RUNBOOK.md`：给出 MI300X/MI355X STREAM、PCIe copy、perftest/ib_write_bw/lat、一致性/原子、SHARP 归约的测量步骤与字段映射。
- `--regress-axis2-axis7`：以 L1/L2 IO 引擎运行 Axis 2 代理（MI300X 8 卡 TP AllReduce vs DP/EP AllToAll）与 Axis 7 代理（MI355X 72 卡 PD KV 32MB RDMA 传输），输出校准 SHA 与指标，便于替换真实微基准后回归。
- 说明：当前仓库默认标定值仍为 `uncalibrated_estimate`；真实硬件测量需在目标平台运行上述基准后由工具导入，不能用合成值冒充 microbenchmark。

### 9.6 第三轮验证

- WSL Ubuntu-24.04：`check_golden` 7/7、`test_microarch`、`test_kernel_isa`（新增 `io_followup_round2`，含 C++/Python co-sim、MESI/MOESI/原子、autotune/SHARP/故障、DCQCN/PFC、标定导入对拍）、framework/serving/orchestrator 全部通过。
- 新增 C++ CLI：`heterosim_cpu --cosim-stream <trace.json> --cosim-out <out.json>`（与 `--io-stream` 共用 `hsim_io_engine.h` 数据结构）。

## 10. 第四轮深化（2026-12-16）：cycle 级联合、完整一致性机制、多目标调优与 QCN/PFC

本轮针对 §9 结尾列出的 4 项剩余边界继续实现：

### 10.1 cycle-exact packet/kernel 联合与共享周期时钟（#1）

- **共享周期时钟**：`hsim_backend.h` 新增 `SharedCycleClock`（`cycle / freq_ghz / advance_to / us_to_cycles`），`hsim_core.h` 的 `Sim` 通过 `set_shared_clock()` 在每个窗口边界 `cycle` 同步推进，kernel 发射/scoreboard 与内存数据面后端读取同一时钟。
- **packet/credit → scoreboard 反馈**：`hsim_backend.h` 新增 `CycleFabric`（整数周期域 packet 化 store-and-forward，按 `bw_gbps/freq_ghz` 折算 bytes/cycle，MTU 分包、传播周期、credit 窗口与返回值回收、`credit_stall_cycles`/`queue_cycles`）与 `FabricFeedbackBackend` 包装器：对每个远程 `MemReq`（`is_remote`）在内部后端完成周期上叠加 `CycleFabric::submit()` 的包/credit 完成周期，直接延长 `Done::t`，使依赖该数据的 wave 在 kernel scoreboard 上真实停顿。CLI：`--fabric-feedback <bw_gbps>,<lat_us>,<credit_bytes>,<mtu>`，输出 `[FabricFeedback]` 统计（`remote reqs / stalled / packets / credit_stall_cycles / queue_cycles / scoreboard_stall_cycles / fabric_makespan_cycle`）。
- **co-sim 周期时钟与 scoreboard**：`cosim.py` / `hsim_cosim.h` 新增 `clock="us"|"cycle"`（所有事件时间戳量化到 `1/(freq_ghz*1000) us` 整数周期网格，输出 `metadata.clock/freq_ghz/total_cycles`）；任务新增 `wait_flows` + `load_issue_us`：等待 flow 在任务开始后 `load_issue_us` 由本任务发起，任务在基础计算时长之后必须等全部等待 flow 完成才可退休，超额部分计入 `stall_us` 与 `metadata.scoreboard_stall_us / scoreboard_stalls / stalled_tasks`。
- **packet 固定点反馈**：`simulate_cosim(..., fabric_fidelity="packet", fabric_dcqcn=..., max_iterations=..., convergence_tol_us=...)` 以 flow 级时间线为初值，将每轮流释放时间送入 packet 引擎（含 credit/ECN/DCQCN/PFC），把 `flow_summary.end_us` 回写为任务 scoreboard 与下游 flow 的释放约束，迭代至任务/flow 时间戳与 flow 结束时间收敛；`metadata.packet_feedback` 记录 `iterations / converged / num_packets / dcqcn / last_delta_us`，最终 `link_metrics` 取 packet 引擎结果。C++/Python 在 us 与 cycle 两种时钟、`wait_flows` 场景下对拍一致（cycle 数完全相同）。

### 10.2 一致性协议完整性（#2）

- **目录硬件队列**：每个目录分片建模有界请求队列（`dir_queue_depth`、`dir_queue_service_us`）：同分片并发请求排队 `dir_shard_conflicts/dir_shard_queue_us/max_dir_queue_wait_us`，队列深度打满触发背压（`dir_queue_full_stalls`、`dir_backpressure_us`、`dir_backpressure_lat_us`），报告 `dir_shard_queue_len_peak`。
- **多级 Probe Filter 层次**：L0 为 per-GPU 粗粒度 region filter（`probe_filter_region_lines`），L0 命中（仅本 requester 在 region 内有缓存）直接跳过 L1；否则查 L1 per-line sharer filter（`probe_filter_l1_lat_us`），首次访问 compulsory miss 计入 `probe_filter_misses` 并附加 `probe_filter_miss_lat_us`；新增 `probe_filter_l0_hits / probe_filter_l1_hits / probe_filter_l0_lookups / probe_filter_l1_lookups / probe_filter_level_hits / probe_filter_hierarchy`。
- **内存一致性模型**：`MemRequestStream.metadata["memory_model"]` 或 cal `defaults.coherence.memory_model` 支持 `none|relaxed|sc|tso|rcpc`。模型施加的排序代价计入 flow `extra_us` 与 `memory_model_penalty_us`：SC 全序串行化（`model_order_lat_us`）；TSO 每 GPU store buffer（`tso_store_buffer_lat_us`，不同地址的 store→load 可 bypass，计入 `store_buffer_bypasses`，同地址需等待 drain）；RCpc 仅 acquire/release/fence 建立顺序，relaxed 访问可重排（`rcpc_reorder_events`）。同步支持观测轨迹检查：`MemRequest.metadata["observed_after"]` 列出被观测请求 id，按模型判定 `model_violations / model_violation_examples / memory_model_pass`。

### 10.3 集合/SHARP 多目标调优、缓存与标定（#3）

- **多目标 auto-tuning**：`L2IoEngine.evaluate(..., autotune=True, objective="latency"|"throughput"|"tail"|"energy"|"balanced", weights={...}, autotune_fidelity="flow"|"packet"|"shortlist_packet", autotune_topk=3, use_autotune_cache=True, autotune_cache_path=...)`。
  - 每个候选输出 `total_us / latency_p50_us / latency_p99_us / throughput_gbps / energy_uj / phases`；`energy_uj` 按链路 `tx_bytes × pj_per_byte[kind]` 计算（`defaults.energy.pj_per_byte` 可标定）。
  - `balanced` 使用归一化加权代价；所有目标均输出非支配 Pareto 前沿 `pareto_frontier`（(total_us, latency_p99_us, energy_uj) 三维），例如 MI355X 64 卡 16MB AllReduce：sharp 最优时延与能耗（网内归约减半跨节点 RDMA 跳数）、hierarchical 处于时延与 p99 折中点、ring 最优 p99。
  - `shortlist_packet`：先 flow 档筛选 top-k，再对入选者以 packet/DCQCN 复算并按 packet 指标选优；最终仍以请求的 fidelity 对选中算法复算。
  - 缓存：进程内 `_AUTOTUNE_CACHE` + 可选 JSON 持久化路径，key 包含拓扑/校准 SHA/故障链路/能耗表/collective/消息大小/参与者/topk/plan（含 `plan_digest`）/候选集/目标/权重/调优 fidelity/DCQCN/一致性/packet 参数；`metadata.autotune.cache_hit` 与 `errors`/`cache_write_error` 可观测。
- **SHARP/energy 标定**：`tools/calibrate_io.py` 新增 `sharp_microbenchmark_template()` 与 `--sharp-template`（`sharp.reduce_gbps/buffer_bytes/latency_us/units_per_switch/mtu_bytes`），`apply_measurements` 校验整数键与 `energy.pj_per_byte.<kind>` 嵌套键，provenance 置为 `microbenchmark`；`--regress-axis2-axis7` 输出 `sharp_allreduce_16mb_us / sharp_reduce_gbps / sharp_units_per_switch / sharp_provenance_status`。

### 10.4 QCN 状态机、PFC 优先级/死锁与交换机共享缓冲（#4）

- **QCN 定时器状态机**（`qcn_state_machine`，Python/C++ 同步）：每 flow 维护 `active / fast_recovery / hyper_increase` 状态、CNP 触发的 fast recovery（`fast_recovery_bytes` 字节计数后退出）、连续 `hyper_increase_rounds` 次加性恢复后进入 hyper increase（AI 步长 × `hyper_increase_ai_mult`）；统计 `fast_recovery_transitions / fast_recovery_exits / active_increase_steps / hyper_increase_entries / hyper_increase_steps`。
- **PFC 优先级**：flow 支持 `metadata["pfc_priority"]`（0..7）；pause 状态、帧节奏与统计按 (flow, priority) 独立（`pfc_priority_aware`，关闭时所有帧折算到 priority 0），`pfc_pause_frames_by_priority / pfc_priorities_seen` 可观察优先级隔离。
- **PFC 死锁检测**：在暂停事件上构建 `(priority, src_gpu) -> (priority, dst_gpu)` wait-for 图，检测到环即累计 `pfc_deadlock_events / pfc_deadlock_cycles`，watchdog 截断处于死锁环中 flow 的暂停时计 `pfc_deadlock_watchdog_breaks`。
- **交换机共享缓冲**：按拓扑权威交换机 Die（`topology.dies_by_kind("switch")` 透传为 `params.switch_dies`，仅在独立 C++ trace 缺失该字段时回退 `leaf*/spine*` 名称前缀）聚合队列占用（`switch_count / switch_buffer_peak_bytes`），支持共享池 `shared_buffer_pool_bytes` 与每优先级 headroom `pfc_headroom_bytes` 触发 PFC XOFF（`pfc_xoff_frames / switch_buffer_headroom_hits / switch_buffer_pool_hits`），占用回落至 80% 阈值以下产生 XON（`pfc_xon_frames`）。所有新增计数与 C++ 引擎逐项对拍一致。

### 10.5 验证

- WSL Ubuntu-24.04：`check_golden` 7/7、`test_microarch`、`test_kernel_isa`（新增 `io_followup_round3` 覆盖上述 4 项与 C++/Python 对拍）、framework_graph/framework_image_extractor/serving/orchestrator 全部通过。
- 典型数据：`--fabric-feedback "5,2.0,512,128"` 令 2 GPU 小规模 gemm 的 remote 请求 16/16 被 fabric 延迟，credit_stall_cycles=8163、scoreboard_stall_cycles=79188，kernel 周期 37420→51564；16 卡双向 incast 触发 `pfc_xoff_frames=2 / pfc_xon_frames=2 / switch_buffer_peak_bytes=2772992 / pfc_deadlock_events=19`，Python/C++ 完全一致。

---

## 11. 第五轮深化：Scale-Up 指令级 IO 增强与真机标定接口闭环（v0.2，2026-12-21）

在第四轮基础上，进一步完成单机 Scale-Up 通信融合（AITER Custom All-Reduce / MORI-EP / FlyDSL MegaMoE）的指令级执行、真实镜像提取与无真机验证闭环：

- **C++ L1 因果引擎与多 IOD/SDMA/QoS 扩展**：因果信号投递（`ST ... signal=`）、显式 `OP_FENCE`（含脏 L2 回写）、动态 `OP_CLAIM_TICKET` / `OP_CLAIM_TILE`、4 阶段 SDMA（`ctrl/sched/copy/sync`）+ `OP_SDMA_POLL`/`OP_SDMA_BCST`/`OP_SDMA_ATOMIC`、`TopologyFabric` VC0/VC1 QoS 隔离、`FabricFeedbackBackend` NUNA 多 IOD 路由（`NPS1/NPS2` × `low_bits_baseline`/`locality_aware`）及 `--remote-lat-stats` 延迟分布采集。
- **单跳 NVLink-class Switch**：`contracts/topology.py::build_scaleup_switch_topology()` 复用同一 `SystemTopology` / `TopologyFabric` 图模型对比 xGMI Mesh 与单跳交换机。
- **真实镜像ground-truth提取**：[io_image_extractor.py](../modules/kernel_isa/src/io_image_extractor.py) + 统一缓存 `modules/kernel_isa/config/io_image_ground_truth.json`（含 `lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915` M0 盘点、离线 DWARF 解包验证、FlyDSL MI355X EP8 41D/45C 调优表、真实 `all_reduce.co` 763 ISA 与 MORI EPv2 `-g` 8 个 DWARF 内联锚点 100% 匹配）。
- **验证报告与架构 DSE**：详见统一报告 [IO_VALIDATION_AND_DSE.md](IO_VALIDATION_AND_DSE.md)（Part I M0 盘点 · Part II M5/M6 10/10 机制验证/SDMA `16 KB` 交叉点/NUNA B1/敏感性/ASTRA-sim 3.0 · Part III 4 模型×3 拓扑/链路缩放/MegaMoE 热力图/QoS KV 混跑 DSE；数据：`modules/kernel_isa/config/io_validation_and_dse.json`）。
- **真机标定与范围外扩展接口**：详见 [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md)（第 5–9 节：B1–B7 Schema、VA CSV 拟合、ATT 解析、`GdaNicTransportStub`、`CpuProxyEventSourceStub` 与 RTL 对比导出）。
