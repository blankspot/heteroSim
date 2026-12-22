# HeteroSim-GPU 通信仿真实现指南

> **适用范围**：说明项目内通信负载的由来、跨层传参路径，并以 **QuickReduce / Custom All-Reduce** 与 **MoRI / MegaMoE** 为例剖析具体仿真实现及与真机运行的偏差。
> **关联文档**：`docs/CLI_MANUAL_SIMULATION_GUIDE.md`、`docs/IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md`、`docs/ORCHESTRATOR_USAGE.md`

---

## 1. 通信负载的由来与跨层传参路径

### 1.1 通信负载从哪里来

项目中的通信负载不是写死的固定延时表，而是由 **L4 负载规格 + L3 并行拓扑 + 镜像算子资产** 共同推导：

1. **L4 业务负载（`WorkloadSpec` / `Serving`）**：
   - 输入并发度 `concurrencies`、`isl` / `osl`、`num_requests`、`mtp_k` / `mtp_alpha`。
   - DES 运行每一步动态产出当前活跃 `tokens_per_rank`（即 `M_a`）、`dec_seqs_rank`、`pf_tok_rank` 与 `phase`（`decode` / `prefill`）。
2. **L3 并行拓扑与计算图（`modules/framework_graph/`）**：
   - `resolve_parallel_topology()` 决定 `attn_tp_size`、`dp_size`、`ep_size`、`moe_tp_size`、`pp_size`、`gpus_per_node`、`num_nodes`。
   - 生成的 Transformer 层 DAG（`dense_layer_ops` / `moe_layer_ops`）自动插入三类通信算子：
     - `comm_tp_allreduce`（TP 注意力 / Dense FFN 归约）
     - `comm_ep_dispatch`（EP MoE 分发 All-to-All）
     - `comm_ep_combine`（EP MoE 汇总 All-to-All）
   - `framework_profile` 提供关键通信策略参数：`mori_quant`（如 `bf16` / `fp8-blockwise`）、`mori_overlap_mode`（`serial` / `tbo-sdma`）、`tbo_enabled`、`quick_reduce_quant`（`none` / `int4` / `fp4` / `int3`）、`quick_reduce_threshold_bytes`、`fused_allreduce_rmsnorm`、`eplb_enabled`。
3. **Docker 镜像提取资产（`HSIM_IMAGE_CATALOG_DIR`）**：
   - `tools/hsim_image_ingest.py` 提取：
     - 预编译或 CPU `hipcc --genco -g` 编译出的 MORI EP intranode `.co`（如 `mori_ep_intranode_dispatch_gfx942_jit.co`、`mori_ep_intranode_combine_gfx942_jit.co`）；
     - MORI JSON 调优规则（`block_num` / `warps` / `hidden_dim` / `dtype`）；
     - `allreduce_rmsnorm` 等 `.co` 二进制；
     - MegaMoE / FlyDSL Python 与 JSON 源码/调优表（镜像中通常**无**预编译 `.co`/`.so` fatbin，运行时由 MLIR→AMDGPU JIT 动态生成）。

---

### 1.2 跨层传参路径

```mermaid
flowchart TD
    L4["L4 Serving / WorkloadSpec<br/>concurrency, ISL/OSL, M_a, phase"]
    L3["L3 FrameworkBundle<br/>topology (tp/ep/dp/nodes), DAG ops, framework_profile"]
    CAT["Image Catalog (HSIM_IMAGE_CATALOG_DIR)<br/>.co, MORI tuning JSON, FlyDSL JSON"]
    SO["StepOracle (modules/serving/src/step_oracle.py)<br/>计算真实字节数 b 与 io_meta"]
    MIX["L2IoCoSimMixin (modules/kernel_isa/src/io_oracle_mixin.py)<br/>路由 scalar / flow / packet / microarch"]
    L2IO["L2IoEngine + memio.py<br/>多跳拓扑 + 帧头开销 + 自适应超包聚合"]
    HTR["comm_htr_builder.py / cfg_inspector.py<br/>生成 .htr + fabric_routes.json + routing_plan.json"]
    L1["L1 heterosim_cpu (单进程统一时钟)<br/>1 GPU (4b/4c) 或 8 GPU (4d/microarch/scalar)"]
    MS["orchestrator/microscope.py<br/>统一 point_context + 4b/4c/4d + 防双计 accounting"]

    L4 --> SO
    L3 --> SO
    CAT --> HTR
    CAT --> MS
    SO -->|"(msg_bytes, mode, num_gpus, topk, io_meta)"| MIX
    MIX -->|"flow / packet / microarch 线速部分"| L2IO
    MIX -->|"microarch 同步/围栏开销"| HTR
    MIX -->|"scalar (CycleOracle 下走 L1 8 卡)"| L1
    HTR --> L1
    L2IO -->|"packet_us + framing_us"| MIX
    L1 -->|"cycles, wall_us, stalls, fabric_telemetry"| MIX
    L3 --> MS
    L4 --> MS
    MS -->|"4b cfg_trace.htr -> 4c -> 4d Perfetto"| L1
```

#### 关键字节数公式（`modules/serving/src/step_oracle.py`）

- **`comm_ep_dispatch`**（默认 `fp8`，`1.0 B/elem`）：
  `b = int(M_a * topk * H * 1.0 * (ep_n - 1) / ep_n)`
- **`comm_ep_combine`**（由 `mori_quant` 决定：`bf16=2.0`, `fp8-blockwise=1.008`, `fp8=1.0`）：
  `b = int(M_a * topk * H * bpe * (ep_n - 1) / ep_n)`
- **`comm_tp_allreduce`**：
  `b = M_a * bytes_per_tok`；若启用 QuickReduce 且 `b >= quick_reduce_threshold_bytes`（默认 `1 MB`），线上传输量压缩为 `eff_bytes = b * comp_ratio`，同时本地 HBM 计入 inline codec 开销 `codec_bytes = b * (1 + 1 / tp_gpus)` 与一次 `xgpu_barrier`。
- **透传元数据 `io_meta`**：
  `phase`、`hidden_dim`、`num_experts`、`tokens_per_rank`、`dtype`、`dispatch_dtype`、`combine_dtype`、`eplb_enabled`。
- **避免重复缩放**：当 `io_mode == "microarch"` 时，`_sim_ep_alltoall()` 跳过 `_COMM_GRID` 量化折算，直接把真实字节数与 `io_meta` 传给下游。

#### 四种 `io_mode` 的底层实现差异

| `io_mode` | `CycleOracle` 实际执行引擎 | 适用场景 |
| :--- | :--- | :--- |
| `scalar` | 单节点 `<= gpn` 时直接生成 `comm_<mode>_g<N>.htr` 在 **L1 `heterosim_cpu` 8 卡统一时钟**上运行；跨节点叠加 RDMA 解析模型 | L1 通信参考基线（大载荷较慢） |
| `flow` | `L2IoEngine` → `simulate_memio(fidelity="flow")`，流体字节速率 FIFO | 快速拓扑/算法粗筛 |
| `packet` | `L2IoEngine` → `simulate_memio(fidelity="packet")`；超过 `max_packets` 时启用**自适应超包聚合（`adaptive_mtu_agg`）**不回退 `flow`，并在 `io_oracle_mixin` 边界叠加链路层帧头开销（xGMI `8B/128B=+6.25%`、RDMA `58B/4096B=+1.4%`） | 拥塞/credit/ECN/PFC 建模 |
| `microarch` (`deep-cycle`) | `T_fabric = packet_us(含帧头) + phase_sync_us`，其中 `sync_overhead_us` 由 8 卡 `heterosim_cpu`（`sim_scale="fast"`）做 `full - zero_io_limit` 后减去模拟单链传输耗时得出（`alltoall` 固定同步开销按对称 `0.5 / 0.5` 分摊，线速载荷仍按字节比）；内置 Level A/B 缓存与 single-flight 去重；Stage 3.5 `--with-microscope` 仅作旁路观察（`sidecar_observation_only`） | `deep-cycle` 默认口径 |
| `microarch` (`full-cycle` 闭环) | 在 L4 通信路径内**闭环执行** 4b/4c（真实 `.co`、`mi300x-hf`/`mi355x-hf` cycle、NUNA+SDMA + `--zero-io-limit 1` 提取纯本卡执行底盘 `T_local_4b4c` 与 `beta_serial = clamp(1 - vmcnt%/100, 0.15, 0.50)`）和 4d（8 卡 `sim_scale="full"` + **`fidelity="cycle"` 真全互连 all-to-all mesh**，EP8 走路由加权 `mori_ep_staged`，TP8 按 512 KB 阈值自动切换 `custom_allreduce_1stage`/`2stage`），按 **`max(T_local_4b4c, T_fabric) + beta_serial * min(T_local_4b4c, T_fabric)`** 直接驱动 L4 性能（`closed_loop_l4_driven`）；计算核同步隔离至 `strict_l1_v1_exact32_fd48` 缓存签名（精确循环上限 `32`/`16` + 稳态 `(4, 8)` 有限差分） | 严格 `full-cycle` 默认口径 |

> **单进程多卡与指令级因果等待**：`heterosim_cpu` 在 `sim_gpus() > 1` 时于**同一进程统一时钟**下并发推进 `WG gpu=0..7`。远端地址高位通过 `GPU_SHIFT` 编码目标卡号，穿越 `ST_L2 → ST_XGMI_REQ → ST_LINK` 后在**真实到达周期 `d.t`** 调用 `schedule_signal(d.t, addr, mode, val)`；`FENCE` 在 `W.at_fence` 期间暂停超前取指且保留已取指令缓冲不破坏 `fetch_pc`，`signal_write()` 清理未知信号态；接收端执行 `CBR <label> wait=<addr> until=<val> op=ge` 挂起（`W.ev_wait=true`，零忙等），由 `process_events(now)` 写信号并唤醒继续执行。`force_wake_deadlock()` 仅在无在途请求（`inflight_cnt_ == 0` 且 `mem_->pending() == 0`）且无待派发事件时触发，健康 8 卡全互连运行 `ev_timeouts == 0`。

---

## 2. 案例一：QuickReduce / Custom All-Reduce

### 2.1 在本项目中的仿真实现

项目在三个层面建模 QuickReduce / Custom All-Reduce：

1. **L4/L2 服务路径（`modules/serving/src/step_oracle.py::_sim_tp_allreduce()`）**：
   - 读取 `quick_reduce_quant`（`none` / `int4` / `fp4` / `int3`）与 `quick_reduce_threshold_bytes`（默认 `1048576` B）。
   - 未启用或低于阈值时直接调用 `_call_xgmi_comm(..., mode="allreduce", num_gpus=tp_gpus)`。
   - 启用且达到阈值时：
     - `int3`：`comp_ratio = 4/16`，`codec_valu = 10`；
     - `int4` / `fp4`：`comp_ratio = 5/16`，`codec_valu = 6`；
     - 计入三项之和：`comm_us(eff_bytes) + codec_us(b * (1 + 1/tp_gpus)) + barrier_us(xgpu_barrier, 64B)`。
   - 融合开关 `fused_allreduce_rmsnorm` 开启时减少一次独立 RMSNorm 开销。
2. **L1 `comm_allreduce` Trace（`modules/kernel_isa/src/cycle_oracle.py::run_xgmi_comm()`）**：
   - **小包 OneShot（`bucket <= 512 KB`）**：`cus_per_gpu = 32`（`<=256KB`）或 `48`（`<=512KB`）；每卡 `u < peers` 先发一次 `ATOMIC sc1` 同步，再循环做本地 `LD` + 对所有 `peer` 远端 `LD sc0` + 2 条 `ALU` + 本地 `ST`。
   - **大包 TwoShot（`bucket > 512 KB`）**：`per_peer_bytes = (bucket * 2) / n_gpu`，`cus_per_peer = 4`（`<=1MB`）或 `8`（`>1MB`），走 peer `ST/LD` + barrier。
   - **独立屏障 `xgpu_barrier`**：每卡 32 个 WG 做 `ATOMIC sc1` + `LD sc1` + `u==0` 广播 `ST sc1` + 轮询对端 flag。
3. **S4–S7 微架构研究路径（`modules/kernel_isa/src/comm_htr_builder.py` / `io_modeling_studio.py`）**：
   - `custom_allreduce_1stage`（`<= 512 KB`）：`sim_scale="full"`（`R > 2`）下启用真全互连 mesh（`mesh_all_to_all=True`，`_sim_wgs=8`，`payload_cap=32`），wave 0 向全部 `R-1` 个对端发出 `ST` + `FENCE` + `ATOMIC signal=1`，所有 wave 用 `CBR wait= until=R-1` 等待全部对端就绪后对全部 `R-1` 对端并行 `LD` 归约并写回本地；`sim_scale="fast"` 则使用轻量化单邻接握手。
   - `custom_allreduce_2stage`（`> 512 KB`）：在全互连 1-stage 基础上增加第二阶段全对端 Reduce-Scatter + All-Gather 载荷与同步。
   - `microarch_io` / 4d 中支持 `--zero-io-limit 1` 与 `--force-peer-local 1` 消融对照（`io_oracle_mixin.py` 对 `allreduce` 同样执行 `--zero-io-limit 1` 扣除，准确分离同步/围栏开销）。

### 2.2 与真实硬件运行的偏差

| 维度 | 本项目当前实现 | 真实 ROCm / MI300X 运行 | 影响 |
| :--- | :--- | :--- | :--- |
| **Inline 量化/解量化微架构** | QuickReduce codec 简化为 `_glue_stream(codec_bytes, valu_per_line)` 带宽流估算 | 真实 TwoShot QuickReduce 在寄存器内与 peer read/write、LDS 归约高度融合，并涉及 bit-pack/unpack 与 scale 计算 | 高精度下 codec 与通信的真实重叠可能被高估或低估（串行相加偏保守） |
| **真实 `.co` 指令流 vs 合成 `.htr`** | `full-cycle` 闭环已接入真实 `allreduce_rmsnorm` `.co` 提取本卡底盘 `T_local_4b4c`；`deep-cycle` / `scalar` 端到端默认走合成 `comm_allreduce_*.htr` | 实际执行 AITER/ROCm 编译器生成的真实寄存器分配、unroll、barrier 与 `buffer_load/global_store` 序列 | 非闭环模式下忽略真实 SGPR/VGPR occupancy 与指令发射气泡 |
| **CU / Wave 调度阈值** | `cycle_oracle.py` 在 `<=256KB/512KB` 和 `<=1MB` 处用阈值切换 `cus_per_gpu` / `cus_per_peer`（4→8）；`io_oracle_mixin.py` 与 `microscope.py` 在 `512 KB` 切换 `1stage`/`2stage` | 真实 SGLang/AITER 按 tuning table 与 GPU 型号动态选取 block/warp/vector 宽度 | 在 `512 KB` / `1 MB` 阈值附近可能出现小幅阶跃 |
| **通信拓扑模式** | `sim_scale="full"` 已升级为对全部 `N-1` 个 peer 的全互连 mesh 信号握手与拉取（`mesh_all_to_all=True`）；仅 `sim_scale="fast"` 保留轻量化环握手 | 真实 OneShot/TwoShot AllReduce 对全部 `N-1` 个 peer 并发做信号同步与拉取 | `full-cycle` 下已真实建模多对多并发同步尾延迟与 scoreboard 争用；`fast` 仍偏轻量 |
| **载荷缩放** | `comm_htr_builder.py` 的 `payload_lines` 上限在 `sim_scale="full"` 下为 `32`（`fast` 为 `16`，用于提炼同步/围栏与全互连争用开销，线速大载荷由 `L2IoEngine` 报文级仿真承担） | 真机按实际激活字节数全程跑完 | `microarch` 单独看 4d `wall_us` 时不能等价为大包端到端耗时，需以 `io_oracle_mixin` 的 `T_fabric`（及 `full-cycle` 闭环公式）为准 |
| **跨节点与 RoCEv2** | `n_total > gpn` 时退化为解析 RDMA 模型叠加单节点 xGMI | 真实多机含 NIC queue pair、PFC/DCQCN 实时闭环反馈、交换机微突发拥塞 | 多机尾延迟（P99）和拥塞退化不如单机贴近真机 |

---

## 3. 案例二：MoRI / MegaMoE Kernel

### 3.1 在本项目中的仿真实现

项目把 **MoRI-EP（分阶段）** 与 **AITER MegaMoE（FlyDSL 持久化融合）** 拆成两条明确路径：

#### A. `mori_ep_staged`（分阶段 Dispatch → GEMM1/2 → Combine）
- **镜像资产**：SGLang v0.5.19 镜像无预编译 MORI `.co`，`hsim_image_ingest.py` 在 CPU 上通过 `hipcc --genco -g` 编译出 `mori_ep_intranode_dispatch_gfx942_jit.co`（95 BBs, DWARF）与 `mori_ep_intranode_combine_gfx942_jit.co`（579 BBs, DWARF），并提取 256 条 dispatch + 256 条 combine JSON 调优规则（如 `block_num=96, warps=10`）。
- **L4/L2 端到端路径**：
  - `StepOracle` 分别调用 `_sim_ep_alltoall(..., phase="dispatch", dtype="fp8")` 与 `phase="combine", dtype=mori_quant`。
  - `io_mode="microarch"` 下跑 **8 卡 `mori_ep_staged`**（`sim_scale="full"` 时启用路由加权全互连 mesh：本地脏行 `ST` → 按路由权重向全部 `R-1` 对端发 `FP8` Dispatch `ST/SDMA` + `FENCE scope=agent sem=rel` + 向全部 `R-1` 对端发 `ATOMIC/SDMA_ATOMIC signal=1` → `CBR wait= until=R-1` → `BARRIER` → `NOP launch_gap_cyc` → `LOOP r_gemm_iters` GEMM → `FENCE` + `BARRIER` + `NOP launch_gap_cyc` → 按 `cfg.dtype` 向全部 `R-1` 对端做 Combine `LD/SDMA`）。
  - 提取 `sync_overhead_us = max(0, (wall_us - zero_io_wall_us) - sim_wire_us)`，`alltoall` 固定同步/启动开销按对称 `sync_phase_share = 0.5` 分摊给 Dispatch 与 Combine（线速传输仍按各自字节数走 `L2IoEngine` 报文仿真含帧头与自适应超包聚合）。
  - 若 `tbo_enabled=True` 且 `mori_overlap_mode="tbo-sdma"`，调用 `run_step_cosim(..., flow_launch="concurrent")` 计算重叠比例并作用到闭环 `disp_us`/`comb_us` 上。
- **L2/L1 显微镜路径（4b / 4c）**：
  - `cfg_inspector`（4b）从真实 `.co` 解析 CFG + Comm-IR，自动从 `HSIM_IMAGE_CATALOG_DIR` 的 MORI JSON 读取 `block_num`/`warps`，从 `hidden_dim` 推导 `loop_iters = ceil(hidden_dim * bpe / 2048)`；在 `fidelity="cycle"` 或 `waves_per_cta > 8` 时自动映射为 `mi300x-hf`/`mi355x-hf`（32 waves/CU）并透传 NUNA + `--remote-lat-stats 1`。
  - `orchestrator/microscope.py`（4c）在 `mi300x-hf`（32 waves/CU，不截断 `warps=10`）上直调 `heterosim_cpu --fidelity cycle`，开启 NUNA 4-IOD、SDMA 4 阶段、`--remote-lat-stats 1`，并将 `--zero-io-limit 1` 与 `--force-peer-local 1` 隔离在 `ablations` 下。

#### B. `aiter_megamoe_fused`（FlyDSL 持久化融合 MegaMoE）
- **镜像资产**：镜像内仅包含 40 个 Python/JSON 文件、**0 个预编译 `.co`/`.so`/`.mlir`/`.bc`**（FlyDSL 在运行时由 MLIR→AMDGPU JIT 动态生成）。
- **微架构 `.htr` 建模（`comm_htr_builder.py`）**：
  - `WG` 固定标注 `vgprs=128 lds=157696`（154 KiB LDS，用于反映 CDNA4 160 KiB CU 上的共驻阻断）。
  - 使用 **`CLAIM_TICKET`** 动态分配 `owner`（1 个）/ `producer`（2 个）/ `consumer`（其余）角色。
  - `consumer` 通过 `CBR wait=` 等待本卡 `ready_flag` ≥ 1，随后循环执行 **`CLAIM_TILE`**（支持 `xcd_stripe=1` 按 XCD 条带化认领）→ 权重 `LD nt` → `LDS` → `MFMA`。
  - 支持写穿透 `sc0 + FENCE scope=wg sem=rel` 与传统 `FENCE scope=agent sem=rel` 冲刷脏 L2 对比。
- **解析对比路径（`io_modeling_studio.py`）**：
  - `launch_overhead_us = kernel_launch_us * 0.85`（单次持久化启动 vs `mori_ep_staged` 的 `4.2x`）；
  - `base_overlap = 0.76`（decode）/ `0.72`（prefill），非均匀路由且无 EPLB 时上调至最高 `0.84` 反映动态 tile 认领对 straggler 的掩盖效果。

### 3.2 与真实硬件运行的偏差

| 维度 | 本项目当前实现 | 真实 ROCm / MI300X / MI355X 运行 | 影响 |
| :--- | :--- | :--- | :--- |
| **二进制保真度（MegaMoE/FlyDSL）** | 镜像无预编译 fatbin，MegaMoE 完全使用手写/合成的 `.htr` 抽象模板 | 运行时经 FlyDSL MLIR→LLVM→AMDGPU 编译出真实融合核，含真实指令排布与寄存器压力 | MegaMoE 只能用于**定性/机制对比**（持久化 vs 分阶段、WT vs Release Fence、倾斜鲁棒性），不能替代真机绝对周期 |
| **MORI `.co` 来源与编译差异** | 由 `hsim_image_ingest.py` 在 CPU 容器内调用 `hipcc --genco -g` 编出（`-g` 带 DWARF 便于提取 Comm-IR） | 真机运行时不带 `-g` 或使用特定 ROCm/架构优化标志及动态模板特化 | `-g` 会改变寄存器分配与指令调度；且 `cfg_inspector` 对 579 BB 的 Combine 核将嵌套辅助回边封顶 `×1` |
| **载荷采样与 8 卡保真度** | `full-cycle` 下 8 卡 multi-GPU 运行在 **`fidelity="cycle"` + 真全互连 all-to-all mesh**（`payload_lines <= 32`，`ev_timeouts == 0`），`sync_overhead_us` 已改为 `0.5/0.5` 对称分摊以消除小包 `fp8` dispatch 固定屏障低估；`deep-cycle` 为提速仍使用 `fidelity="fast"` + `payload_lines <= 16` | 真机在 8 卡上完整传输 `0.1–470 MB` 激活，伴随真实的 HBM FR-FCFS、L2/MALL 争用和完整指令级流水停顿 | 大载荷下的端到端线速耗时仍由 `L2IoEngine` 报文级仿真补足；若宿主机内存受限（如 4 GB），可通过 `HETEROSIM_MEM_BUDGET_GB` 串行调度避免 OOM |
| **TBO / Co-Sim 默认关闭** | `inferencex_dsr1_mi300x_sglang_v0519.json` 为 `mori_overlap_mode="serial"` 且未开 `tbo_enabled`，因此默认 `cosim_calls=0` | 若生产部署开启 TBO/DBO 或多流 overlap，通信与计算会显著重叠 | 对比开启了 TBO 的实测数据时，必须在 profile 中显式开启 `tbo_enabled` 与 `mori_overlap_mode="tbo-sdma"` |
| **路由倾斜与 EPLB 时序** | 使用 Zipf / Hot-Experts（4@75%）合成路由表；`rank_recv_tokens` 决定 `r_gemm_iters` 的 `skew_mult` | 真实模型按层、按输入文本动态产生 token→expert 分布，且 EPLB 按周期重排副本 | 无法逐 token 复现某个特定 prompt 的真实专家热点，仅反映统计分布下的负载不均 |
| **单卡 4b/4c 与 8 卡 4d 的边界** | 4b/4c 为单卡视角（`mi300x-hf`），没有真实 8 卡对等拥塞；4d 为 8 卡统一时钟但采用合成阶段模板 | 真机单次 kernel 执行同时承受本卡 CU/HBM 争用和 8 卡 xGMI fabric 拥塞 | `deep-cycle` 旁路下声明 `sidecar_observation_only`；`full-cycle` 闭环仅取 4b/4c 的 `--zero-io-limit 1` 本卡底盘与 4d+packet 的 `T_fabric` 通过 `max + beta_serial * min` 组合，严禁简单相加 |
| **Launch 参数与 `waves_per_cu`** | `cfg_inspector`（4b）与 `orchestrator/microscope.py`（4c）在 `fidelity="cycle"` 或 `waves_per_cta > 8` 时均已自动映射至 `mi300x-hf` / `mi355x-hf`（32 waves/CU），完整保留 `warps=10/16`；仅 `fast` 模式（8 waves/CU）下对自动解析值封顶 | 真实 MI300X 支持按 VGPR/LDS 占用动态驻留更多 waves | 高 wave 通信核（`warps=10/16`）请始终使用 `fidelity="cycle"`（`full-cycle` 默认） |

---

## 4. 关键实现文件索引

| 职责 | 仓库相对路径 |
| :--- | :--- |
| L4/L2 通信字节数计算、QuickReduce、TBO/Co-Sim 调用 | `modules/serving/src/step_oracle.py` |
| `scalar`/`flow`/`packet`/`microarch` 统一入口、帧头开销、Level A/B 缓存、字节比 `phase_share` | `modules/kernel_isa/src/io_oracle_mixin.py` |
| L2 集合通信编排与 `L2IoEngine` | `modules/kernel_isa/src/l2_io/engine.py`、`modules/kernel_isa/src/l2_io/collectives.py` |
| 流体 / 报文 / 自适应超包聚合 / C++ 对拍引擎 | `modules/microarch/python/memio.py`、`modules/microarch/src/hsim_io_engine.h` |
| `custom_allreduce_*`、`mori_ep_staged`、`aiter_megamoe_fused`、`deepep_intranode` `.htr` 生成 | `modules/kernel_isa/src/comm_htr_builder.py` |
| S4–S7 Scale-Up IO 建模、路由倾斜、VA 合成、Perfetto 导出 | `modules/kernel_isa/src/io_modeling_studio.py` |
| L1 `CycleOracle` 的 8 卡 `comm_*.htr` 生成 | `modules/kernel_isa/src/cycle_oracle.py` |
| 单核 `.co` CFG + Comm-IR + 上游 launch 参数推导 | `modules/kernel_isa/src/cfg_inspector.py` |
| L1 C++ 统一时钟、跨卡 `schedule_signal` / `CBR wait=`、死锁保护、HBM FR-FCFS | `modules/microarch/src/hsim_core.h`、`modules/microarch/src/hsim_model.h` |
| 可复用 4b/4c/4d 显微镜、统一 `point_context`、防双计守卫、缺失算子回退 | `orchestrator/microscope.py` |
| Docker 镜像提取 MORI `.co`、tuning JSON 与 FlyDSL 源码诊断 | `tools/hsim_image_ingest.py` |
