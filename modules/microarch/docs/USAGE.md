# Layer 1 (`microarch`) 使用文档

## 1. 构建 C++/CUDA 引擎

```bash
# 构建 CPU 版本（默认 OpenMP 多线程）
make -C modules/microarch -j$(nproc) heterosim_cpu

# 可选：构建带因果顺序检查的版本或 CUDA 版本
make -C modules/microarch heterosim_cpu_chk
make -C modules/microarch heterosim_gpu ARCH=sm_89
```

> 说明：`heterosim_cpu` / `heterosim_cpu_chk` / `heterosim_gpu` 等均为编译产物，**不随仓库提交**（已列入仓库根 `.gitignore`），请先执行上面的构建命令生成后再运行相关测试或 CLI 命令。

---

## 2. 独立运行与结果分析（Python CLI）

通过 `modules.microarch.python.cli` 可独立运行内置微基准或任意 `.htr` 轨迹，并自动输出瓶颈分析报告：

```bash
# 1. 以 cycle 模式运行 MoE Decode 微基准并输出瓶颈分析
python3 -m modules.microarch.python.cli \
  --mode cycle \
  --arch mi300x-hf \
  --workload moe-decode \
  --out runs/ma_cycle.json \
  --analyze \
  -- --xcds 2 --cus 4 --experts 8 --tokens 8 --topk 2

# 2. 同时运行 cycle 与 fast 两种模式并生成对比报告
python3 -m modules.microarch.python.cli \
  --mode cycle \
  --arch mi300x-hf \
  --workload moe-decode \
  --compare-modes \
  --analyze \
  --report-md runs/ma_compare.md \
  -- --xcds 2 --cus 4 --experts 8 --tokens 8 --topk 2

# 3. 运行外部 .htr 轨迹并关闭经验标定（纯架构参数模式）
python3 -m modules.microarch.python.cli \
  --mode cycle \
  --arch mi300x-hf \
  --trace modules/microarch/tests/frfcfs_stress.htr \
  --no-cal \
  --analyze \
  -- --xcds 1 --cus 16 --waves 8
```

### 主要 CLI 参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--mode` | `fast` | 仿真模式：`cycle`（严格微架构机理）或 `fast`（实测校准快速模式） |
| `--arch` | `mi300x-hf` | 架构预设（`toy`, `mi300x[-hf|-8g]`, `mi325x[-hf|-8g]`, `mi350x[-hf|-8g]`, `mi355x[-hf|-8g]`） |
| `--workload` | `moe-decode` | 内置合成工作负载（`attn`, `fmha`, `mla`, `gemm`, `moe`, `moe-decode`, `moe-prefill`） |
| `--trace` | 空 | 外部 `.htr` 指令轨迹文件路径（设置后覆盖 `--workload`） |
| `--backend` | `cpu` | 数据平面后端：`cpu` 或 `gpu`（CUDA） |
| `--threads` | `4` | OpenMP 线程数 |
| `--bin` | 自动查找 | 显式指定 `heterosim_cpu` / `heterosim_gpu` 路径 |
| `--cal-file` | 校准预设自动定位 `config/calibration.json` | 经验标定 JSON 路径（非校准基础预设如 `toy`/`mi300x` 默认不强制施加标定） |
| `--no-cal` | `False` | 关闭经验标定，使用纯硬件架构规格 |
| `--extra` | 空 | 透传给底层二进制的额外参数（也支持在 `--` 之后传递） |
| `--out` | 空 | 落盘 `MicroarchMetrics` JSON（带 `--analyze` 或 `--compare-modes` 时同步生成 `*_analysis.json`） |
| `--analyze` | `False` | 运行 `analyzer.py` 输出缓存命中率、主导 Stall 与瓶颈类型诊断 |
| `--compare-modes` | `False` | 同时跑 `cycle` 与 `fast` 模式并输出偏差与宿主机加速比 |
| `--report-md` | 空 | 输出 Markdown 诊断/对比报告路径 |

---

## 3. 独立测试与回归验证

```bash
# 1. 窗口/线程/对称性不变量回归（8 组场景）
make -C modules/microarch check-invariance

# 2. 独立 Python 契约与双模式测试
python3 modules/microarch/tests/test_microarch.py

# 3. 校准参数 ±10% 灵敏度分析
make -C modules/microarch sensitivity

# 4. ASan / UBSan 内存安全检查
make -C modules/microarch asan ubsan
```

---

## 4. L1-compute / L1-memio Python API（P0–P3）

```python
from contracts import build_system_topology, ComputeTrace, ComputeOp, MemRequestStream, MemRequest
from modules.microarch.python import run_compute_trace, simulate_memio

topo = build_system_topology("mi355x", gpus=8)
trace = ComputeTrace(ops=[ComputeOp(op_id="gemm", op_type="gemm", m=4096, n=4096, k=7168, precision="fp8")])
comp = run_compute_trace(trace, topo)          # per-XCD compute_us / die_metrics
mem = simulate_memio(topo, mem_stream=MemRequestStream(requests=[
    MemRequest(req_id="hbm", bytes=64 * 1024 * 1024, target="hbm", source_die="gpu0-xcd0")
]), fidelity="flow")                           # link_metrics / die_metrics / bottlenecks
```

- `fidelity="flow"` 为默认快速流级模型；`fidelity="packet"` 启用 MTU 分包、credit 流控与 ECN/PFC 指标（包数超限自动回退 flow 并在 metadata 标注）。
- 集合通信/网络评测统一使用 `python3 -m modules.kernel_isa.io_cli`（见 Layer 2 使用文档）。

## 5. C++ IO Trace 引擎、标定与一致性/DCQCN（第二轮）

```bash
# 由 Python 契约桥自动选择 C++ 引擎（需先 make heterosim_cpu 或设置 HSIM_IO_BIN）
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --nics-per-gpu 4 \
  --collective alltoall --bytes 4M --topk 8 --fidelity packet --backend cpp --dcqcn

# 直接运行 C++ IO trace 引擎（trace 由 memio 的 export 逻辑生成）
./modules/microarch/heterosim_cpu --io-stream trace.json --io-fidelity packet --io-out io_out.json
```

```python
from contracts import build_system_topology, MemRequestStream, MemRequest
from modules.microarch.python import simulate_memio

topo = build_system_topology("mi300x", gpus=8)  # 自动加载 calibration_io.json；no_io_cal=True 可关闭
mem = MemRequestStream(requests=[
    MemRequest(req_id="r0", bytes=256, target="hbm", kind="read", source_gpu=0,
               source_die="gpu0-xcd0", coherence="directory", metadata={"address": 0x10000}),
    MemRequest(req_id="w1", bytes=256, target="remote_gpu", target_gpu=0, kind="write",
               source_gpu=1, source_die="gpu1-xcd0", coherence="directory", metadata={"address": 0x10000}),
], metadata={"coherence_protocol": "directory"})
r = simulate_memio(topo, mem_stream=mem, fidelity="packet", backend="auto")
print(r["metadata"]["coherence"], r["metadata"]["engine"])
```

- 一致性协议默认 `none`（保持旧结果）；可用 `MemRequest.coherence`、流级 `metadata["coherence_protocol"]` 或 `simulate_memio(..., coherence="auto"|"none"|"directory"|"snoop"|"mesi"|"moesi")` 开启。
- `MemRequest(kind="atomic", atomic_op="add")` 会按本地/远端原子 RMW 计费，并输出 `remote_atomics/local_atomics/atomic_penalty_us`。
- `dcqcn=True/False` 控制 packet 档 DCQCN，默认取 `calibration_io.json` 的 `defaults.dcqcn.enabled`。
- `calibration_io.json` 支持按架构覆盖 `sdf_lanes/sdf_wire_eff/sdf_bandwidth_gbps/pcie_wire_eff/nic_wire_eff/nic_hop_lat_us/switch_lat_us/...`；未知键或非正数会报错。

## 6. 联合 co-sim、一致性深化与标定导入（第三轮）

```python
from contracts import build_system_topology, FabricMessageStream, FabricMessage, ComputeTrace, ComputeOp
from modules.microarch.python import simulate_cosim

topo = build_system_topology("mi355x", gpus=2)
fs = FabricMessageStream(messages=[FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1,
                                                  size_bytes=4*1024*1024, protocol="xgmi")])
tasks = [
    {"task_id": "t0", "gpu": 0, "duration_us": 100.0},
    {"task_id": "t1", "gpu": 0, "duration_us": 100.0, "depends_on": ["t0"]},
]
r = simulate_cosim(topo, compute_tasks=tasks, fabric_stream=fs,
                   flow_launch="after_compute", backend="auto")
print(r["total_us"], r["compute_busy_us"], r["comm_active_us"], r["overlap_us"], r["speedup"])

# 用真实内核周期换算任务时长
tr = ComputeTrace(ops=[ComputeOp(op_id="g0", m=4096, n=4096, k=7168, precision="fp8")])
r2 = simulate_cosim(topo, compute_trace=tr, cycles_by_gpu={0: 18030, 1: 18030}, fabric_stream=fs,
                    flow_launch="concurrent")
```

```bash
# 直接运行 co-sim trace
./modules/microarch/heterosim_cpu --cosim-stream cosim.json --cosim-out cosim_out.json
```

- `flow_launch`: `after_compute`（附到源 GPU 最后一个任务结束后）、`concurrent`（附到首个任务开始，真实重叠）、`manual`（用 `flow_deps` 与任务 `depends_on`/`flows_*` 手控）；`sync_after_comm=True` 让后续任务等待前序任务产生的通信。
- 一致性：`MemRequest.coherence` 支持 `directory|snoop|mesi|moesi`；新增 `memory_order`（relaxed/acquire/release/acq_rel/seq_cst）与 `fence`；`metadata.atomic_ops/cas_attempts/cas_contended_fail` 可控制原子传输规模/CAS 重试。
- 标定导入：`python3 tools/calibrate_io.py --template --template-arch mi355x > meas.json`（SHARP 专项用 `--sharp-template`），填写实测值后 `python3 tools/calibrate_io.py --measurements meas.json --out measured_cal.json`，再用 `--io-cal-file measured_cal.json`；详见 `docs/IO_CALIBRATION_RUNBOOK.md`。
- 链路故障：`from contracts import set_link_failures`，标记后 `L2IoEngine`/`simulate_memio` 自动绕行健康 rail。

## 7. Cycle 级 Fabric 反馈、Co-sim Scoreboard 与一致性/PFC 扩展（第四轮）

```bash
# C++ 内核级远程访存 Fabric→Scoreboard 反馈（bw_gbps,lat_us,credit_bytes,mtu）
./modules/microarch/heterosim_cpu --arch mi300x-hf --gpus 2 --xcds 1 --cus 2 \
  --workload gemm --kv 4 --ctas 4 --fabric-feedback "5,2.0,512,128"
```

```bash
# P1：把 .htr 中 remote LD/ST/ATOMIC 接入 SystemTopology 路由表（xGMI / PCIe-NIC-Leaf-Spine）
PYTHONPATH=. python3 -c "
from contracts import build_system_topology
from modules.microarch.python.fabric_topology import write_fabric_topology
write_fabric_topology('/tmp/fabric_routes.json', build_system_topology('mi355x', gpus=8, gpus_per_node=8))
"
./modules/microarch/heterosim_cpu --arch mi355x-8g --fidelity fast --threads 4 \
  --trace fused_comm.htr --fabric-topology /tmp/fabric_routes.json
# 输出 [FabricTopology]（routes/remote reqs/packets/credit/queue/ECN/CNP/PFC/scoreboard_stall）与 [FabricLink] 逐链路指标
# 默认关闭核内聚合 xGMI 链路模型避免重复计费；需要同时保留时显式加 --xgmi 1
```

```bash
# P0：htr 侧显式 peer / 逐 wave 动态地址流（高位 gpu<<40 由解析器设置，触发 is_remote 与 remote 统计）
cat > /tmp/peer.htr <<'EOF'
WG gpu=0 xcd=0 vgprs=48 lds=0
WAVE
LD 0x10000000 32 sc0 peer=1        # 远端 GPU1 的本地 VA
WAITCNT 0 -1
ST 0x10000000 1 sc1 peer=1
WAITCNT 0 -1
EXIT
ENDWAVE
WAVE
ADDRSTREAM peer=2 0x20000000 0x20000080 0x20000100 0x20000180
LD 0x30000000 4 sc0                # 逐 wave 动态远端地址
WAITCNT 0 -1
EXIT
ENDWAVE
ENDWG
EOF
./modules/microarch/heterosim_cpu --arch mi355x-8g --fidelity fast --threads 2 --trace /tmp/peer.htr
# isa_extractor 亦可输出该形式：python3 modules/kernel_isa/src/isa_extractor.py --from-co k.co --cfg --htr-peer-attr --out k.htr
```

```bash
# P2：remote atomic 在 Infinity Fabric 原子单元执行（按 (dst_gpu, line) 串行化），system scope + 能力表校验
cat > /tmp/atomic.htr <<'EOF'
WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine
WAVE
ATOMIC 0x10000000 1 sc1 op=add dtype=i32 scope=system peer=1
WAITCNT 0 -1
EXIT
ENDWAVE
ENDWG
EOF
./modules/microarch/heterosim_cpu --arch mi355x-8g --fidelity fast --threads 2 \
  --atomic-if-exec 24 --trace /tmp/atomic.htr --fabric-topology /tmp/fabric_routes.json
# 输出 [Atomic] if_reqs=N downgraded=N unsupported=N 与 [FabricAtomic] if_atomic_reqs/serialize_cycles/exec_cycles
# coarse-grained 内存（granularity=coarse 或 --coarse-granularity 1）会把 system scope 降级为 device scope
```

```bash
# P3-A：事件驱动等待（signal/flag 自旋）+ SDMA offload 引擎 + 外部信号注入
cat > /tmp/fused.htr <<'EOF'
WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine
WAVE
SDMA 0x10000000 0x30000000 65536 peer=1 signal=0x20000000:1   # offload put + 完成信号
ALU
ALU
LABEL spin
CBR spin wait=0x20000000 until=1 op=ge                        # 阻塞直到信号到达（或 poll=/timeout=）
ALU
SDMA_QUIET                                                    # 等本 GPU SDMA 引擎排空
EXIT
ENDWAVE
ENDWG
EOF
./modules/microarch/heterosim_cpu --arch mi355x-8g --fidelity fast --threads 2 --sdma-doorbell 200 \
  --trace /tmp/fused.htr --fabric-topology /tmp/fabric_routes.json
# 输出 [Events] waits/wakes/timeouts/polls + signal_writes + stall_event_cycles，以及 [SDMA] ops/bytes/stall_cycles

# 跨 GPU / 跨 kernel 信号由外部时间线注入（也可由对端 kernel 的 ATOMIC/SDMA 产生）
echo '[{"cycle": 5000, "addr": "0x20000000", "value": 1, "op": "set"}]' > /tmp/sig.json
./modules/microarch/heterosim_cpu --arch mi355x-8g --fidelity fast --threads 2 \
  --trace /tmp/wait.htr --signal-events /tmp/sig.json
```

```python
# P2 契约级桥接：同一 .htr -> MemRequestStream / FabricMessageStream -> memio（MOESI / 原子竞争 / 目录）
from contracts import build_system_topology
from modules.microarch.python.htr_memio_bridge import htr_to_streams, evaluate_htr_memio

ms, fs, summary = htr_to_streams("/tmp/atomic.htr")      # atomic -> kind=atomic, seq_cst, moesi, fence
rep = evaluate_htr_memio("/tmp/atomic.htr", build_system_topology("mi355x", gpus=8), fidelity="flow")
print(summary, rep["total_us"])
```

```python
from contracts import build_system_topology, FabricMessageStream, FabricMessage
from modules.microarch import simulate_cosim

topo = build_system_topology("mi355x", gpus=2)
fs = FabricMessageStream(messages=[
    FabricMessage(msg_id="m0", src_gpu=0, dst_gpu=1, size_bytes=2 * 1024 * 1024,
                  protocol="xgmi", metadata={"pfc_priority": 3}),
])
tasks = [{"task_id": "t0", "gpu": 0, "duration_us": 40.0, "wait_flows": ["msg:m0"], "load_issue_us": 5.0}]
res = simulate_cosim(topo, compute_tasks=tasks, fabric_stream=fs,
                     flow_launch="manual", clock="cycle", fabric_fidelity="packet")
print(res["metadata"]["total_cycles"], res["metadata"]["scoreboard_stall_us"], res["metadata"]["packet_feedback"])
```

- 内存一致性模型可通过 `MemRequestStream.metadata["memory_model"]` 或 `calibration_io.json` 的 `defaults.coherence.memory_model` 配置（`none|relaxed|sc|tso|rcpc`）；`MemRequest.metadata["observed_after"]` 用于违例检测。
- PFC 优先级通过 `FabricMessage.metadata["pfc_priority"]`（0..7）指定，配合 `calibration_io.json` 的 `defaults.dcqcn` 控制 QCN 状态机、死锁检测与交换机共享缓冲池。

## 8. 第五轮新增 Scale-Up IO 增强参数与 `.htr` 原语（v0.2）

```bash
# 运行带 4 阶段 SDMA、QoS VC 隔离、NUNA 多 IOD 路由与远端延迟分位数统计的 .htr 轨迹
./modules/microarch/heterosim_cpu --arch mi300x-8g --fidelity fast --threads 2 \
  --trace comm.htr --fabric-topology /tmp/fabric_routes.json \
  --routing-plan /tmp/routing_plan.json \
  --sdma-engines 16 --sdma-ctrl-cyc 300 --sdma-doorbell 1800 --sdma-tlb-cyc 450 --sdma-signal-cyc 900 \
  --qos-vc-isolation 1 \
  --nuna-iods 4 --nuna-port-hash 0 --nuna-nps 1 --nuna-hop-cyc 60 \
  --remote-lat-stats 1
```

| 类别 | CLI 参数 / `.htr` 原语 | 输出遥测块 |
| :--- | :--- | :--- |
| 显式 Fence | `FENCE scope=wg\|agent\|system sem=acq\|rel\|acq_rel` | `[Fence] ops=... wb_lines=... stall_cycles=...` |
| Persistent 动态领取 | `CLAIM_TICKET`、`CLAIM_TILE` + `--routing-plan <json>` | `[Persistent] tickets=... tiles=...` |
| 4 阶段 SDMA 与扩展指令 | `SDMA_POLL`、`SDMA_BCST`、`SDMA_ATOMIC`、`--sdma-engines`、`--sdma-ctrl-cyc`、`--sdma-doorbell`、`--sdma-tlb-cyc`、`--sdma-signal-cyc` | `[SDMAStages] ctrl=... sched=... copy=... sync=... \| bcst=... atomic=...` |
| QoS VC 隔离 | `vc=lat\|bulk` + `--qos-vc-isolation 0\|1` | `[FabricQoS] isolation=... vc0_queue_cycles=... vc1_queue_cycles=...` |
| NUNA 多 IOD 与延迟分位数 | `--nuna-iods 2\|4`、`--nuna-port-hash 0\|1`、`--nuna-nps 1\|2\|4`、`--nuna-hop-cyc`、`--remote-lat-stats 1` | `[NunaStats]` 与 `[RemoteLatency] count=... min=... p50=... p99=... max=... dispersion=...` |
| 极端自检开关 | `--zero-io-limit 0\|1`、`--force-peer-local 0\|1` | （用于验证极限收敛与 peer→local 消融） |

> 所有新增参数默认 `0`（不影响既有 7/7 golden 与窗口不变性）；`runner.py` 会自动把上述 stdout 块解析进 `MicroarchMetrics.fabric_telemetry`。
