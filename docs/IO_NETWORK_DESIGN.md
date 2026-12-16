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
  - `MemRequest` / `MemRequestStream`：`req_id`, `bytes`, `target`（`l2|hbm|remote_gpu|remote_node`）, `kind`, `source_die`, `source_gpu`, `target_gpu`, `op_id`, `count`, `ready_us`。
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
| SDF XCD→IOD | 4 lanes × 128 B/clk ≈ 1.075 TB/s | 同左 | 8 lanes ≈ 2.15 TB/s | 8 lanes ≈ 2.46 TB/s | `hsim_arch.h` `noc_sdf_lanes` 推导 |
| 计算峰值（dense） | BF16 1307 / FP8 2615 TFLOPS | 同左 | BF16 2307 / FP8 4614 / FP4 9228 | 同左 | 按 `fast_oracle.py` 每 CU 每周期 FLOPs 对齐 |

> 未由公开数据表直接给出的参数（SDF 宽度、IOD hop、credit 窗口、交换机延迟、rail 拓扑分组）来自仓库既有 C++ 微架构标定或显式假设，已在 `GPU_ARCH_SPECS[*]["source"]` 与文档标注，可后续按实测替换。

---

## 4. P1：L1 拆分为 L1-compute 与 L1-memio

### 4.1 L1-compute（`modules/microarch/python/compute.py`）

- `flops` 为跨目标 Die 的总量；`die_ids` 为空时使用该 GPU 全部 XCD。
- 时长：`flops / (peak_tflops(precision) × efficiency × 12)`，`efficiency` 默认 0.85。
- 同一非空 `group_id` 的算子并发执行（组时长取 max），其余按 trace 顺序串行。
- 输出 per-Die `busy_us / compute_util_pct`、per-op 时间线、`achieved_tflops`。
- 原有 C++ `heterosim_cpu` + `MicroarchRunner` 继续负责逐 kernel 周期级微架构仿真；`compute.py` 负责系统级 Die 视角的 compute trace。

### 4.2 L1-memio（`modules/microarch/python/memio.py`）

- **路由**：在 `SystemTopology.directed_edges()` 上按协议做最短路径：
  - `xgmi`/同节点 `auto`：XCD→IOD→xGMI 直连对端 IOD；
  - `rdma`/跨节点 `auto`：IOD→PCIe→NIC(rail)→leaf→(spine)→leaf→NIC→PCIe→IOD，多 rail 时按消息 ID 散列选 rail；
  - 内存请求：`l2` 映射到源 XCD 虚拟 L2 端口；`hbm` 经 XCD→IOD die link + per-IOD HBM 虚拟端口（带宽 `hbm_peak × eff / IOD 数`）；`remote_*` 转成 fabric 流。
- **flow 档**：每条消息在每跳链路按 FIFO 序列化，记录 `queue_delay`、`free_at`、`busy_us`、`tx_bytes`；credit 窗口折算为有效带宽上限（`credit_bytes / (2×latency)`）；超过 ECN/PFC 延迟阈值记 `ecn_marks / pfc_pause_us`。
- **packet 档**：按路径最小 MTU 分包，事件堆驱动 store-and-forward；每条链路有 `deque` 队列、串行服务、`credit_bytes` 窗口与信用返还事件；统计 `max_queue_bytes`、`credit_stalls/credit_stall_us`、`ecn_marks`、`pfc_pause_us`；包数超过 `max_packets` 自动回退 flow 并在 metadata 标注。
- **组合**：`simulate_memio(..., compute_us=..., overlap=True/False)` 计算 `total_us / exposed_io_us`；返回符合 `IoPerfReport` 契约的完整字典（链路指标、Die 指标、瓶颈列表）。
- **“计费点”**：请求排队在发起链路、序列化在链路服务端、传播延迟在链路尾部；计算 stall 由 `compute_us` 与 IO makespan 的重叠关系结算，避免重复计时。

---

## 5. P2：L2-io 集合通信与 scale-up 互连

### 5.1 算法与 phase（`l2_io/collectives.py`）

| 集合 | 单节点算法 | 多节点算法 | 说明 |
| :--- | :--- | :--- | :--- |
| AllReduce | `oneshot`（全对全直发）、`twoshot`（RS+AG 分片）、`ring` | `hierarchical`：intra xGMI RS → inter RDMA two-shot → intra xGMI AG（4 phase） | 自动选择：N≤2 或小消息用 oneshot，否则 twoshot |
| AllToAll | `direct`（每对 `S/(N-1)`） | `hierarchical`：intra dispatch → inter RDMA dispatch/combine（含 topk 去重 gamma）→ intra forward | `gamma = min(1, max(1/topk, P_hit/(topk/N_nodes)))` |
| AllGather / ReduceScatter | `pairwise` 分片（auto 协议） | 同左，自动走 xGMI/RDMA | 每条消息带 phase |
| SendRecv / Broadcast / Barrier | 显式消息 | 同左 | `p2p`→`sendrecv`，`xgpu_barrier`→`barrier` |
| PD KV Transfer | 按 pair 分块（默认 1 MiB chunk，`kind="kv"`，RDMA） | 同左 | 供 PD 分离 KV 传输详细网络评估 |

### 5.2 引擎（`l2_io/engine.py`）

- `L2IoEngine.evaluate(collective, msg_bytes, participants, compute_us, overlap, fidelity, ...)`：
  1. `plan_collective` 生成 `CommOp` 与 phase 消息；
  2. 逐 phase 调用 L1-memio（phase 间串行，phase 内并发共享链路队列），汇总 phase 耗时、link/die 指标、p50/p99 与瓶颈；
  3. 按 `overlap` 计算 `total_us / exposed_io_us`；
  4. 返回 `IoPerfReport.to_dict()`。
- 接入既有 Layer 2：`CalibratedAnalyticCache.run_system_comm(...)`（`fast_oracle.py`）可直接按 `multi_arch / num_gpus / gpus_per_node / mode / msg_bytes` 评估并返回完整 `IoPerfReport`；旧 `run_xgmi_comm()` 保持兼容。
- 独立 CLI：`python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --collective alltoall --bytes 16M --out-dir runs/io_out`。

---

## 6. P3：Scale-out 网络与系统集成

- **拓扑**：每 GPU 可配置 `nics_per_gpu`（默认 1，可多 rail）；NIC 经 PCIe Gen5 接入 IOD；每 rail 独立 leaf 交换机，每 8 节点一组 leaf；>8 节点自动加入 spine 交换机（每 rail 2 台），形成 leaf-spine 多跳路径。64 卡（8 节点）单 leaf，128 卡（16 节点）走 `leaf→spine→leaf`。
- **拥塞/流控指标**：link 级 `utilization_pct`、`avg_queue_delay_us`、`max_queue_delay_us`、`credit_stalls/credit_stall_us`、`ecn_marks`、`pfc_pause_us`、`max_queue_bytes`；Die 级 `tx/rx/hbm/l2/fabric_bytes`；`bottlenecks` 自动列 Top-5。
- **集成点**：
  - `DisaggregatedPDServingModel.evaluate_kv_transfer_network()` 返回 KV 传输的 `total_us / latency_p99 / bottlenecks / top_links`，并写入 `run()["kv_network"]`；
  - `orchestrator` 的 `kernel_summary["io_topology"]` 与 `e2e_report.md` 输出 Die 拓扑摘要；
  - `microarch/python/__init__.py` 导出 `ComputeEngine / run_compute_trace / simulate_memio`；
  - `kernel_isa/__init__.py` 导出 `L2IoEngine / plan_collective / format_io_report_markdown`。

---

## 7. 验证结果（2026-12-16）

- WSL Ubuntu-24.04：`check-golden` 7/7、`test-microarch`、`test-kernel`（含新增 `p0_p3_die_system_io`）、`test-framework`、`test-serving`、`test-orchestrator` 全部 PASS（RC=0）。
- 代表性数值（可复现）：
  - MI355X 8 卡，GEMM `4096×4096×7168` FP8：compute = `61.3 us`（峰值 4613.7 TFLOPS × 0.85）；
  - MI355X 单卡 `64 MB` HBM + `16 MB` L2 内存流：`47.4 us`（XCD→IOD SDF 64 MB @2.46 TB/s + per-IOD HBM 64 MB @3.4 TB/s）；
  - 8 卡 16 MB AllReduce：twoshot `73.4 us` vs oneshot `290.6 us`（与 `2S/N / link_bw` 一致）；
  - 64 卡 16 MB AllReduce / AllToAll：`218.0 / 343.4 us`（8 节点 hierarchical，同时触及 xGMI/PCIe/RDMA）；
  - 4-rail 64 卡 4 MB AllToAll：MI355X `34.6 us` < MI300X `44.3 us`（800G rail vs 400G rail）；
  - 128 卡（16 节点）路径包含 `leaf→spine→leaf`（PCIe+RDMA×4 跳，单向传播延迟约 5.4 us）。
- 现有微架构回归中 `--gpus 2 --window 1` 组合本身主机耗时较长（约 1 分钟级），在 10 分钟全量窗口中容易触顶；C++ 代码未变，`check-golden` 与全部 Python 模块测试已独立通过。

---

## 8. 已知限制与后续方向

1. **C++ 周期级后端尚未直接消费 `MemRequestStream/FabricMessageStream`**：当前 L1-compute 周期级仍由 `heterosim_cpu` 处理单 kernel；新 Die/网络模型在 Python 系统级实现。后续可将 `hsim_backend.h` 的 L2/HBM/xGMI 状态机与新 `memio` 契约对齐，由 C++ 处理超大规模 packet 级 trace。
2. **一致性/原子语义**：memio 暂未建模缓存一致性协议细节（目录/探测/失效）与远端原子事务；`MemRequest.kind=atomic` 仅作为请求类型进入带宽/队列模型。
3. **集合算法更细分**：当前 AllReduce 多节点使用全对全 RDMA shard 交换近似 recursive halving-doubling；后续可加入 ring/tree 的逐步 phase、多 rail 细粒度映射与网内归约（SHARP 类）。
4. **P3 拥塞控制**：packet 档已建模 credit 背压与 ECN/PFC 指标，但尚未实现完整 DCQCN 窗口响应；可在后续以 ECN 标记驱动发送端降速。
5. **参数标定**：SDF 带宽、PCIe/NIC 有效效率、交换机延迟为架构初始值；需按真实平台微基准独立标定（建议新增 `calibration_io.json` 来源字段）。
