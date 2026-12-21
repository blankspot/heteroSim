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

## 5. IO 增强方案 v0.2（Scale-Up B1–B7、VA 拟合、ATT 标定与外部扩展接口）

针对单机 Scale-Up 通信融合（AITER MegaMoE / MORI-EP / SDMA / QoS VC）的扩展真机标定接口、JSON Schema、采集命令与范围外扩展桩（GDA/NIC、CPU Proxy、ASTRA-sim 3.0 导出、RTL 报文对比），详见 [IO_REAL_HARDWARE_INTERFACES.md](./IO_REAL_HARDWARE_INTERFACES.md)。

`tools/calibrate_io.py` 新增参数速查：
- `--scaleup-template [--arch mi355x]`：输出 B1–B7 Scale-Up IO 微基准模板（`hsim.scaleup_io_benchmarks.v1`）；
- `--validate-scaleup <json>`：校验 B1–B7 实测文件并输出派生标定参数；
- `--fit-va <csv>`：从 `omniprobe` / `rocprofv3` 地址 CSV 拟合 S4 虚拟地址参数（`hsim.va_calibration.v1`）；
- `--parse-att <code.json>`：解析 `rocprofv3 --att` `code.json` 的停顿/延迟统计（`hsim.att_calibration.v1`）。
