# HeteroSim IO 标定手册（calibration_io.json）

> 目标平台：AMD Instinct MI300X / MI325X / MI350X / MI355X + 实际 xGMI / PCIe / NIC / 交换机。
> 工具：`tools/calibrate_io.py`；默认标定文件：`modules/microarch/config/calibration_io.json`。
> 原则：仓库内默认值全部标记为 `status: "uncalibrated_estimate"`，**只有真实硬件微基准测量结果才能写入 `status: "microbenchmark"`**，并记录 host / 时间 / 命令，保证可追溯。

## 1. 需要测量的参数与映射

| 参数键 | 物理含义 | 建议微基准 | 转换到 JSON |
| :--- | :--- | :--- | :--- |
| `sdf_bandwidth_gbps` | 每 XCD→IOD 方向有效带宽 | 单 GPU on-device STREAM（`rocm-bandwidth-test` / `hipBandwidth`，大 buffer 读写） | 取实测单 XCD/单卡本地带宽并按 lane 折算；或直接填实测值覆盖公式 |
| `pcie_gbps` / `pcie_wire_eff` | PCIe Gen5 有效载荷 | pinned host↔device copy（32–64 MB，双向） | `eff = 实测有效 GB/s / (64 × 方向数)`；保留 `pcie_gbps=64` |
| `nic_raw_gbs` / `nic_wire_eff` | 单 rail RDMA 有效带宽 | 两节点 `ib_write_bw` / `rdma_write_bw`，4KB–1MB 多消息、多 QP | `wire_eff = 实测单 rail GB/s / nic_raw_gbs` |
| `nic_hop_lat_us` | NIC + 1 个 leaf 跳单向延迟 | `ib_write_lat -s 64` 或 `rdma_lat` 测跨节点小消息 RTT | `(RTT - 对端软件/PCIe近似) / 2`，至少扣掉 PCIe 双向延迟 |
| `switch_lat_us` | leaf/spine 单跳延迟 | 同上，跨多跳/多 leaf 拓扑做差 | `(RTT_2leaf - RTT_1leaf) / 2` 或按交换机规格 |
| `xgmi_wire_eff` | xGMI3 有效载荷比例 | 8 卡 `all_reduce_perf` / RCCL 小中消息，或 `hsim_arch.h` 线效率 | `实测 GB/s / xgmi_raw_gbs` |
| `coherence.dir_lookup_lat_us` | 目录查找延迟 | pointer-chase + 多 GPU 共享行访问 | 消息 RTT 差分 |
| `coherence.inval_lat_us` | 单 sharer 失效确认 | 多 GPU 写共享行（每增加一个 sharer 的斜率） | 斜率/单目标失效时间 |
| `coherence.snoop_lat_us` | probe/snoop 延迟 | 读脏行/共享行探测微基准 | 从 MESI/MOESI 状态转换延迟反推 |
| `coherence.dirty_recall_lat_us` | 脏 owner 召回 | 跨 GPU 读写切换 RTT 差分 | 减去 snoop+inval 基础延迟 |
| `coherence.atomic_local_lat_us` / `coherence.atomic_remote_lat_us` | 本地/远端原子 RMW | 单 GPU / 跨 GPU 原子吞吐与延迟扫描 | 远端-本地差值即 remote 增量 |
| `sharp.reduce_gbps` / `sharp.buffer_bytes` / `sharp.latency_us` / `sharp.units_per_switch` / `sharp.mtu_bytes` | 交换机归约单元吞吐/缓冲/延迟/并发单元数/帧大小 | 如 fabric 支持 SHARP/网内归约：不同消息大小的 reduce 基准（可用 `--sharp-template` 生成模板）；否则用交换机规格并在 notes 说明 | 单 unit 有效归约 GB/s（支持浮点）、可缓存字节（整）、单次归约延迟、并发单元数（整）、MTU（整） |
| `energy.pj_per_byte.<kind>` | 链路单位字节传输能耗（`die`/`xgmi`/`pcie`/`rdma`/`hbm`/`l2`/`switch_reduce`） | 平台功耗差分或厂商每 bit pJ 规格 | 直接按链路类型写入 pJ/byte |
| `dcqcn.*` | 拥塞控制与 PFC/QCN 参数（`alpha_init`、`cnp_interval_us`、`ecn_mode`、`pfc_quantum_us` 等） | RoCEv2/IB 交换机配置与 incast 尾延迟微基准 | 按 `defaults.dcqcn` 键名覆盖 |

> 注意：`coherence_pipeline_width`、`dir_shards`、`dir_capacity_lines`、`probe_filter_*` 属于模型架构假设，若目标平台有对应微基准也可通过 `--measurements` 的 `coherence.*` 键覆盖。

## 2. 硬件测量步骤（示例）

```bash
# 0) 记录环境
rocm-smi --showproductname --showbus
hostname; date -u +%FT%TZ
ibv_devinfo | egrep 'hca_id|link_layer|active_mtu|rate'

# 1) 单 GPU / 8 GPU STREAM（HBM、SDF、xGMI）
rocm-bandwidth-test --source 0 --destination 1 --bidirectional
# 或 RCCL/hipBandwidth 大 buffer all-reduce / copy，记录 GB/s

# 2) PCIe host<->device 有效带宽
python3 - <<'PY'
import torch, time
n = 32 * 1024 * 1024
a = torch.empty(n, dtype=torch.uint8, pin_memory=True)
b = torch.empty(n, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize(); t = time.time()
for _ in range(20): b.copy_(a)
torch.cuda.synchronize(); dt = time.time() - t
print("pcie_eff_GBs", 20 * n / dt / 1e9)
PY

# 3) 两节点 RDMA 带宽/延迟（perftest / rdma-core）
ib_write_bw -d <mlx5_0> -x <gpu_affinity> -s 65536 -q 8 <peer_host> --report_gbits
ib_write_lat -d <mlx5_0> -s 64 <peer_host>
# 4KB/64KB/1MB 消息各测一轮，按消息大小拆分 NIC/PCIe/交换机开销

# 4) 一致性/原子微基准（示例）
#   - 两 GPU 交替写同一 128B 行，增加 sharer 数（2/4/8）测失效斜率
#   - 本地 vs 远端 atomicAdd/CAS 吞吐与指针追逐延迟
#   - 结果按上面公式换算成 us

# 5) SHARP/网内归约（若目标 fabric 支持）
#   用支持 SHARP 的 MPI/RCCL 测试 1MB/16MB/64MB allreduce 吞吐与首包延迟
#   无 SHARP 支持可跳过，保持 sharp.* 为 uncalibrated_estimate 并在报告说明
```

## 3. 生成测量 JSON 并导入

```bash
# 生成模板（按实际 arch 修改 host / measurements；SHARP 专项可用 --sharp-template）
python3 tools/calibrate_io.py --template --template-arch mi355x > meas_mi355x.json
python3 tools/calibrate_io.py --sharp-template --template-arch mi355x > meas_sharp.json

# 编辑 meas_mi355x.json：填真实测量值、host、commands、measured_at
# 预检（不写文件）
python3 tools/calibrate_io.py --measurements meas_mi355x.json --dry-run

# 生成独立标定文件（推荐保留原文件，使用 --io-cal-file 指定）
python3 tools/calibrate_io.py --base modules/microarch/config/calibration_io.json \
  --measurements meas_mi355x.json --out modules/microarch/config/calibration_io_mi355x_measured.json

# 用新的标定运行 IO 仿真
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 \
  --collective allreduce --bytes 16M --algo autotune \
  --io-cal-file modules/microarch/config/calibration_io_mi355x_measured.json

# 运行 Axis 2 / Axis 7 的 IO 回归代理（含 SHARP 16MB AllReduce 与 provenance 状态）
python3 tools/calibrate_io.py --regress-axis2-axis7 \
  --io-cal-file modules/microarch/config/calibration_io_mi355x_measured.json
```

## 4. Provenance 与验收

- 导入后，被更新字段的 `provenance[<key>].status` 必须为 `"microbenchmark"`，并带 `host / measured_at / source / commands`；
- `calibration_runs` 追加一条运行记录，`SystemTopology.metadata.io_calibration.sha256` 随文件内容变化，可用于对齐报告审计；
- 回归验收：
  1. `tools/calibrate_io.py --regress-axis2-axis7` 的 Axis 2（TP AllReduce vs DP/EP AllToAll）与 Axis 7（72 卡 PD KV 传输）指标有可解释变化；
  2. `pytest`/`test_kernel_isa.py` 全量通过；
  3. 如替换了默认文件，更新 `docs/IO_NETWORK_DESIGN.md` 记录测量平台与命令，并重跑既有 `orchestrator benchmark` 的 Axis 2 / Axis 7 检查。

## 5. IO 增强方案 v0.2：适用边界与溯源原则

> 本节及第 6–9 节合并自原 `IO_REAL_HARDWARE_INTERFACES.md`，定义**无真机环境下已预留的全部 Scale-Up 真机标定接口、采集命令、JSON Schema 与外部扩展契约**。
> 代码入口：[io_calibration_interfaces.py](../modules/kernel_isa/src/io_calibration_interfaces.py)、[calibrate_io.py](../tools/calibrate_io.py)、[io_image_extractor.py](../modules/kernel_isa/src/io_image_extractor.py)。

1. **相对趋势 vs 绝对精度声明**：在未导入目标平台真实微基准数据前，所有硬件 Profile 与默认参数均标记为 `status: "uncalibrated_estimate"`。此状态下仿真结果仅用于**方案相对加速比、瓶颈排序与方向性趋势验证**（如 MegaMoE 融合 vs 分阶段、Write-Through vs Agent Release、QoS VC 隔离、NUNA 多 IOD 离散度），**不承诺真机绝对微秒数精度**。
2. **溯源硬约束**：只有经目标 MI300X / MI355X 节点真实测得的数据，才允许将 JSON 中的 `status` 设为 `"microbenchmark"`，并记录 `host`、`measured_at` 与复现命令。`tools/calibrate_io.py` 会对数值正定性、字段完整性与边界范围执行校验。
3. **范围内 / 范围外**：
   - **已实现建模范围**：单机 Scale-Up 域（CDNA3 4-IOD MI300X、CDNA4 2-IOD MI355X、单跳 NVLink-class Switch）、设备发起 LSA/SDMA、Persistent MegaMoE、Write-Through / Release Fence、因果事件同步与 QoS VC 隔离。
   - **仅预留接口/占位（不在单机 L1 引擎内执行）**：跨节点 GDA/NIC 执行、CPU Proxy 线程调度、数值正确性校验、真机绝对时序。

`tools/calibrate_io.py` 新增参数速查：
- `--scaleup-template [--arch mi355x]`：输出 B1–B7 Scale-Up IO 微基准模板（`hsim.scaleup_io_benchmarks.v1`）；
- `--validate-scaleup <json>`：校验 B1–B7 实测文件并输出派生标定参数；
- `--fit-va <csv>`：从 `omniprobe` / `rocprofv3` 地址 CSV 拟合 S4 虚拟地址参数（`hsim.va_calibration.v1`）；
- `--parse-att <code.json>`：解析 `rocprofv3 --att` `code.json` 的停顿/延迟统计（`hsim.att_calibration.v1`）。

---

## 6. B1–B7 Scale-Up IO 微基准套件接口

### 6.1 基准列表与采集建议

| 编号 | JSON Section | 物理含义 | 真机推荐采集命令 / 来源 |
| :--- | :--- | :--- | :--- |
| **B1** | `B1_nuna_remote_atomic` | 逐 CU / 逐目标 IOD 远端原子延迟矩阵（NUNA 离散度） | `./hsim_b1_remote_atomic --gpus 0,1 --cu-sweep all --addrs 64` |
| **B2** | `B2_remote_load_inflight` | 远端 Load RTT 与 Little's Law 在途并发扫频 | `./hsim_b2_remote_load --gpus 0,1 --inflight 1,4,16,64,256` |
| **B3** | `B3_fence_release_vs_wt` | Write-Through (`sc0` + WG Fence) vs Agent Release Fence（含脏 L2 回写） | `./hsim_b3_fence_cost --dirty-lines 0,128,1024 --iters 10000` |
| **B4/B5** | `B4_B5_sdma_vs_lsa_threshold` | rocSHMEM / MORI / RCCL 下 SDMA 与 LSA 的时延/带宽交叉阈值 | `mpirun -np 8 ./sdma_bw --min 256 --max 67108864` |
| **B6** | `B6_sdma_4stage_latency` | SDMA 4 阶段延迟拆分（doorbell/submit、queue wait、DMA wire、signal complete） | `./sdma_latency --bytes 4096 --iters 5000 --stage-timers` |
| **B7** | `B7_kfd_sdma_busy` | 集合通信负载下 KFD sysfs SDMA 引擎忙占比 | `cat /sys/class/kfd/kfd/topology/nodes/*/sdma_*` |

> 容器镜像 `lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915` 的 `/sgl-workspace/mori/examples/sdma/` 中已包含 `sdma_bw_kernel.cpp`、`sdma_latency_kernel.cpp` 等源码，可直接作为 B4–B6 基准起点。

### 6.2 Schema（`hsim.scaleup_io_benchmarks.v1`）与 CLI 工作流

```bash
# 1) 生成带注释说明的默认模板（status="uncalibrated_estimate"）
python3 tools/calibrate_io.py --scaleup-template --arch mi355x > scaleup_b1_b7.json

# 2) 在真机执行 B1–B7 后回填实测值，并将 status 改为 "microbenchmark"

# 3) 校验并输出派生标定参数（nuna_dispersion_measured / release_fence_delta_us / sdma_crossover_bytes / sdma_4stage_total_us）
python3 tools/calibrate_io.py --validate-scaleup scaleup_b1_b7.json
```

Python API：`apply_b1_b7_to_hardware_profile(hw_profile, payload, require_microbenchmark=True)` 会返回带 `calibration_provenance` 的硬件配置副本，避免污染默认基线。

---

## 7. S4 虚拟地址（VA）轨迹拟合与 3 层 VA 接口

S4 支持三层虚拟地址建模：`analytic`（解析仿射） / `fitted`（统计拟合） / `replay`（实迹回放）。

### 7.1 地址 CSV 拟合命令

兼容 `omniprobe` / `rocprofv3` 导出的 CSV（列名 `cta,wave,pc,op,addr,nlines`，或回退列名 `address`/`va`）：

```bash
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_coalesced.csv
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_moe_scatter.csv
```

输出 Schema：`hsim.va_calibration.v1`，包含 `total_accesses`、`op_counts`、`unique_cachelines`、`unique_pages_4kb`、`unique_pages_2mb`、`dominant_stride_bytes`、`stride_histogram_top5`、`coalesced_sequential_ratio`、`reuse_distance_stats`（`p50`/`p90`/`mean`/`reused_fraction`）及推断模式 `inferred_va_mode`（`structured` / `random_offset`）。

### 7.2 页表 / VA→PA 映射占位接口

`pa_mapping_hook` 字段明确标注：真机上如需精确绑定 HBM Stack / IOD 通道哈希，需额外采集 KFD 物理页映射（`va_base`, `pa_base`, `size_bytes`, `page_size_bytes`, `gpu_node`, `hbm_bank_hash`）。

---

## 8. `rocprofv3 --att` 指令级停顿标定与扩展桩

### 8.1 `rocprofv3 --att` 采集与解析

```bash
# 真机采集示例（产出 att_out/**/code.json）
rocprofv3 --att --att-activity 8 --output-format json \
  -d ./att_out -- python3 your_kernel_bench.py

# 解析与映射
python3 tools/calibrate_io.py --parse-att modules/kernel_isa/assets/sample_rocprofv3/real_rcv_att/code.json
```

输出 Schema：`hsim.att_calibration.v1`，按 `header` 动态索引解析 `ISA`、`Hit`、`Latency`、`Stall`、`Idle`、`PC_Issued`、`PC_Stalled` 与 10 槽 `Stall_Reasons`，汇总为：
- `opcode_class_breakdown`（`mfma_valu` / `salu` / `waitcnt` / `global_load` / `global_store` / `atomic` / `lds` / `branch_spin` / `barrier_fence` / `other`）
- `stall_reasons_histogram`（10+ 维直方图）
- `derived_metrics`（`stall_to_latency_ratio`、`waitcnt_stall_share`、`mem_stall_share`、`estimated_non_k_issue_interval`）

### 8.2 跨节点 GDA / NIC 接口桩（`GdaNicTransportStub`）

```python
from modules.kernel_isa.src.io_calibration_interfaces import GdaNicTransportStub
stub = GdaNicTransportStub(nic_gbps=50.0, qp_count=8, cqe_lat_us=1.8, rdma_mtu_bytes=4096)
print(stub.describe_contract())
# required_hooks: post_wq, poll_cqe, nic_doorbell_lat_us, roce_dcqcn_feedback
```

### 8.3 CPU Proxy 外部事件注入桩（`CpuProxyEventSourceStub`）

直接生成 `heterosim_cpu --signal-events <file.json>` 消费的事件列表：

```python
from modules.kernel_isa.src.io_calibration_interfaces import CpuProxyEventSourceStub
src = CpuProxyEventSourceStub()
src.add_event(cycle=12000, addr_hex="0xfc0000000", value=1, note="cpu_proxy_rdma_cqe")
events_json = src.to_signal_events_json()
```

### 8.4 ASTRA-sim 3.0 原语导出（M5 交叉验证）

导出与 ASTRA-sim 3.0 设备发起通信原语对齐的轨迹（`put` / `put_signal` / `get` / `wait_until` / `fence` / `quiet`），Schema 为 `hsim.astrasim3_crosscheck.v1`：

```bash
# CLI
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine analytic
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine microarch

# HTTP API / Workbench UI
POST /api/io-modeling/astrasim3
```

### 8.5 RTL / 交换机报文对比导出（`export_rtl_packet_compare`）

输出 Schema `hsim.rtl_packet_compare.v1`，包含逐 Tag、逐 IOD、逐 VC 的汇总与 `fabric_telemetry`，并标注后续 RTL 对比所需字段（`vc_id`, `src_iod`, `dst_iod`, `pkt_bytes`, `flit_queue_cycles`, `e2e_lat_cycles`）。

---

## 9. 推理镜像基线刷新与离线 Device DWARF 探针

无 GPU 环境下即可从本地 Docker 镜像静态抽取最新源码提交号、AITER FlyDSL MegaMoE 调优表（MI355X EP8 dispatch/combine）、MORI EPv2 窗口偏移、自旋同步签名与真实 `all_reduce.co` / DWARF 锚点：

```bash
# 一键刷新统一镜像ground-truth缓存（modules/kernel_isa/config/io_image_ground_truth.json）
python3 modules/kernel_isa/src/io_image_extractor.py \
  --extract-from-image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915

# 运行统一 IO 验证与 DSE 套件（m0 | validate | dse | all）
python3 tools/io_suite.py all
```

统一验证与报告产物：[IO_VALIDATION_AND_DSE.md](./IO_VALIDATION_AND_DSE.md)（机器可读数据：[io_validation_and_dse.json](../modules/kernel_isa/config/io_validation_and_dse.json)）。

**Device DWARF 提取说明**：容器内 `hipcc -g -O2 --genco --offload-arch=gfx942` 产出的 `.co` 为 clang offload bundle；必须使用 `clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx942` 解包后才能用 `llvm-readelf -S` 看到完整的 9–10 个 `.debug_*` 段（`.debug_info` / `.debug_line` / `.debug_loclists` / `.debug_abbrev` 等）。预编译无调试信息的发布版 `.co`（如 AITER `hsa/gfx942/*.co`）仍可通过 `.note` (`NT_AMDGPU_METADATA` MessagePack) 由 [hsaco_meta.py](../modules/kernel_isa/src/hsaco_meta.py) 提取完整的 kernarg 与寄存器元信息。
