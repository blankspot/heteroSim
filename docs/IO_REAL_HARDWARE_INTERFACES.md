# HeteroSim-GPU IO 增强方案（v0.2）真机标定接口与扩展文档

> 本文档定义**无真机环境下已预留的全部真机标定接口、采集命令、JSON Schema 与外部扩展契约**，与 [IO_CALIBRATION_RUNBOOK.md](./IO_CALIBRATION_RUNBOOK.md) 配套使用。
> 代码入口：[io_calibration_interfaces.py](../modules/kernel_isa/src/io_calibration_interfaces.py)、[calibrate_io.py](../tools/calibrate_io.py)、[mori_megamoe_extractor.py](../modules/kernel_isa/src/mori_megamoe_extractor.py)。

---

## 1. 适用边界与溯源原则

1. **相对趋势 vs 绝对精度声明**：在未导入目标平台真实微基准数据前，所有硬件 Profile 与默认参数均标记为 `status: "uncalibrated_estimate"`。此状态下仿真结果仅用于**方案相对加速比、瓶颈排序与方向性趋势验证**（如 MegaMoE 融合 vs 分阶段、Write-Through vs Agent Release、QoS VC 隔离、NUNA 多 IOD 离散度），**不承诺真机绝对微秒数精度**。
2. **溯源硬约束**：只有经目标 MI300X / MI355X 节点真实测得的数据，才允许将 JSON 中的 `status` 设为 `"microbenchmark"`，并记录 `host`、`measured_at` 与复现命令。`tools/calibrate_io.py` 会对数值正定性、字段完整性与边界范围执行校验。
3. **范围内 / 范围外**：
   - **已实现建模范围**：单机 Scale-Up 域（CDNA3 4-IOD MI300X、CDNA4 2-IOD MI355X、单跳 NVLink-class Switch）、设备发起 LSA/SDMA、Persistent MegaMoE、Write-Through / Release Fence、因果事件同步与 QoS VC 隔离。
   - **仅预留接口/占位（不在单机 L1 引擎内执行）**：跨节点 GDA/NIC 执行、CPU Proxy 线程调度、数值正确性校验、真机绝对时序。

---

## 2. B1–B7 Scale-Up IO 微基准套件接口

### 2.1 基准列表与采集建议

| 编号 | JSON Section | 物理含义 | 真机推荐采集命令 / 来源 |
| :--- | :--- | :--- | :--- |
| **B1** | `B1_nuna_remote_atomic` | 逐 CU / 逐目标 IOD 远端原子延迟矩阵（NUNA 离散度） | `./hsim_b1_remote_atomic --gpus 0,1 --cu-sweep all --addrs 64` |
| **B2** | `B2_remote_load_inflight` | 远端 Load RTT 与 Little's Law 在途并发扫频 | `./hsim_b2_remote_load --gpus 0,1 --inflight 1,4,16,64,256` |
| **B3** | `B3_fence_release_vs_wt` | Write-Through (`sc0` + WG Fence) vs Agent Release Fence（含脏 L2 回写） | `./hsim_b3_fence_cost --dirty-lines 0,128,1024 --iters 10000` |
| **B4/B5** | `B4_B5_sdma_vs_lsa_threshold` | rocSHMEM / MORI / RCCL 下 SDMA 与 LSA 的时延/带宽交叉阈值 | `mpirun -np 8 ./sdma_bw --min 256 --max 67108864` |
| **B6** | `B6_sdma_4stage_latency` | SDMA 4 阶段延迟拆分（doorbell/submit、queue wait、DMA wire、signal complete） | `./sdma_latency --bytes 4096 --iters 5000 --stage-timers` |
| **B7** | `B7_kfd_sdma_busy` | 集合通信负载下 KFD sysfs SDMA 引擎忙占比 | `cat /sys/class/kfd/kfd/topology/nodes/*/sdma_*` |

> 容器镜像 `lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915` 的 `/sgl-workspace/mori/examples/sdma/` 中已包含 `sdma_bw_kernel.cpp`、`sdma_latency_kernel.cpp` 等源码，可直接作为 B4–B6 基准起点。

### 2.2 Schema（`hsim.scaleup_io_benchmarks.v1`）与 CLI 工作流

```bash
# 1) 生成带注释说明的默认模板（status="uncalibrated_estimate"）
python3 tools/calibrate_io.py --scaleup-template --arch mi355x > scaleup_b1_b7.json

# 2) 在真机执行 B1–B7 后回填实测值，并将 status 改为 "microbenchmark"

# 3) 校验并输出派生标定参数（nuna_dispersion_measured / release_fence_delta_us / sdma_crossover_bytes / sdma_4stage_total_us）
python3 tools/calibrate_io.py --validate-scaleup scaleup_b1_b7.json
```

Python API：`apply_b1_b7_to_hardware_profile(hw_profile, payload, require_microbenchmark=True)` 会返回带 `calibration_provenance` 的硬件配置副本，避免污染默认基线。

---

## 3. S4 虚拟地址（VA）轨迹拟合与 3 层 VA 接口

S4 支持三层虚拟地址建模：`analytic`（解析仿射） / `fitted`（统计拟合） / `replay`（实迹回放）。

### 3.1 地址 CSV 拟合命令

兼容 `omniprobe` / `rocprofv3` 导出的 CSV（列名 `cta,wave,pc,op,addr,nlines`，或回退列名 `address`/`va`）：

```bash
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_coalesced.csv
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_moe_scatter.csv
```

输出 Schema：`hsim.va_calibration.v1`，包含 `total_accesses`、`op_counts`、`unique_cachelines`、`unique_pages_4kb`、`unique_pages_2mb`、`dominant_stride_bytes`、`stride_histogram_top5`、`coalesced_sequential_ratio`、`reuse_distance_stats`（`p50`/`p90`/`mean`/`reused_fraction`）及推断模式 `inferred_va_mode`（`structured` / `random_offset`）。

### 3.2 页表 / VA→PA 映射占位接口

`pa_mapping_hook` 字段明确标注：真机上如需精确绑定 HBM Stack / IOD 通道哈希，需额外采集 KFD 物理页映射（`va_base`, `pa_base`, `size_bytes`, `page_size_bytes`, `gpu_node`, `hbm_bank_hash`）。

---

## 4. `rocprofv3 --att` 指令级停顿标定接口

### 4.1 真机采集命令示例

```bash
rocprofv3 --att --att-activity 8 --output-format json \
  -d ./att_out -- python3 your_kernel_bench.py
# 产出 att_out/**/code.json
```

### 4.2 解析与映射命令

```bash
python3 tools/calibrate_io.py --parse-att modules/kernel_isa/assets/sample_rocprofv3/real_rcv_att/code.json
```

输出 Schema：`hsim.att_calibration.v1`，按 `header` 动态索引解析 `ISA`、`Hit`、`Latency`、`Stall`、`Idle`、`PC_Issued`、`PC_Stalled` 与 10 槽 `Stall_Reasons`，汇总为：
- `opcode_class_breakdown`（`mfma_valu` / `salu` / `waitcnt` / `global_load` / `global_store` / `atomic` / `lds` / `branch_spin` / `barrier_fence` / `other`）
- `stall_reasons_histogram`（10+ 维直方图）
- `derived_metrics`（`stall_to_latency_ratio`、`waitcnt_stall_share`、`mem_stall_share`、`estimated_non_k_issue_interval`）

---

## 5. 范围外扩展桩与 M5 交叉验证导出

### 5.1 跨节点 GDA / NIC 接口桩（`GdaNicTransportStub`）

```python
from modules.kernel_isa.src.io_calibration_interfaces import GdaNicTransportStub
stub = GdaNicTransportStub(nic_gbps=50.0, qp_count=8, cqe_lat_us=1.8, rdma_mtu_bytes=4096)
print(stub.describe_contract())
# required_hooks: post_wq, poll_cqe, nic_doorbell_lat_us, roce_dcqcn_feedback
```

### 5.2 CPU Proxy 外部事件注入桩（`CpuProxyEventSourceStub`）

直接生成 `heterosim_cpu --signal-events <file.json>` 消费的事件列表：

```python
from modules.kernel_isa.src.io_calibration_interfaces import CpuProxyEventSourceStub
src = CpuProxyEventSourceStub()
src.add_event(cycle=12000, addr_hex="0xfc0000000", value=1, note="cpu_proxy_rdma_cqe")
events_json = src.to_signal_events_json()
```

### 5.3 ASTRA-sim 3.0 原语导出（M5 交叉验证）

导出与 ASTRA-sim 3.0 设备发起通信原语对齐的轨迹（`put` / `put_signal` / `get` / `wait_until` / `fence` / `quiet`），Schema 为 `hsim.astrasim3_crosscheck.v1`：

```bash
# CLI
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine analytic
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine microarch

# HTTP API / Workbench UI
POST /api/io-modeling/astrasim3
```

### 5.4 RTL / 交换机报文对比导出（`export_rtl_packet_compare`）

输出 Schema `hsim.rtl_packet_compare.v1`，包含逐 Tag、逐 IOD、逐 VC 的汇总与 `fabric_telemetry`，并标注后续 RTL 对比所需字段（`vc_id`, `src_iod`, `dst_iod`, `pkt_bytes`, `flit_queue_cycles`, `e2e_lat_cycles`）。

---

## 6. 推理镜像基线刷新与离线 Device DWARF 探针

无 GPU 环境下即可从本地 Docker 镜像静态抽取最新源码提交号、AITER FlyDSL MegaMoE 调优表（MI355X EP8 dispatch/combine）、MORI EPv2 窗口偏移与自旋同步签名：

```bash
# 刷新 M0 清单文档（IO_M0_INVENTORY.{json,md}）
python3 tools/io_m0_inventory.py

# 刷新 FlyDSL/MORI 离线缓存（modules/kernel_isa/config/extracted_image_profiles.json）
python3 modules/kernel_isa/src/mori_megamoe_extractor.py \
  --extract-from-image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --out modules/kernel_isa/config/extracted_image_profiles.json
```

**Device DWARF 提取说明**：容器内 `hipcc -g -O2 --genco --offload-arch=gfx942` 产出的 `.co` 为 clang offload bundle；必须使用 `clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx942` 解包后才能用 `llvm-readelf -S` 看到完整的 9 个 `.debug_*` 段（`.debug_info` / `.debug_line` / `.debug_loclists` / `.debug_abbrev` 等）。预编译无调试信息的发布版 `.co`（如 AITER `hsa/gfx942/*.co`）仍可通过 `.note` (`NT_AMDGPU_METADATA` MessagePack) 由 [hsaco_meta.py](../modules/kernel_isa/src/hsaco_meta.py) 提取完整的 kernarg 与寄存器元信息。
