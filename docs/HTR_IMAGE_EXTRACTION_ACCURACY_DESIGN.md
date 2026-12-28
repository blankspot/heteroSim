# 基于增强 HTR IR 的镜像深度提取与高精度仿真设计方案

> **文档状态**：设计方案（v1.0）
> **基线代码版本**：`tools/hsim_image_ingest.py` `v1.15.0`、`hsim_model.h` `HSIM_VERSION "2.9"`、`hsim.image_catalog.v1`、`hsim.host_launch_specs.v1`
> **关联文档**：[IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md](IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md)、[COMMUNICATION_SIMULATION_GUIDE.md](COMMUNICATION_SIMULATION_GUIDE.md)、[IO_NETWORK_DESIGN.md](IO_NETWORK_DESIGN.md)
> **核心目标**：打通 **增强 HTR IR（P0/P1/P2）已实现的微架构表达能力** 与 **离线 Docker 镜像深度提取管道** 之间的语义断层，以 `image_catalog v2` 契约将多域内存拓扑、IO 引擎微机制、多流事件图、真实 Launch Geometry/Occupancy、访存模式与图捕获边界端到端注入 L3/L2/L1，并用 `execution_disclosures` 诚实标注物理边界。

---

## 1. 背景与能力缺口全景

经过多轮演进，HeteroSim 的 L1 C++ 仿真核心（`modules/microarch/src/hsim_model.h`、`hsim_core.h`、`hsim_trace.h`）已经具备覆盖 **多域互连、SDMA 卸载引擎、显式内存围栏、因果等待、Persistent Kernel 动态认领、访存模式编码、多流多核事件图与紧凑二进制 `.htrb` 序列化** 的完整增强 HTR IR（P0/P1/P2）能力。然而，镜像提取与 L3/L2 下降链路仍停留在“**算子链 + 部分 `.co`/调优表 + 静态默认模板**”阶段：大量底层 C++ 已经支持的关键原语在 Python 侧几乎没有从真实镜像提取并注入。

> **ABI 布局核对说明**：基于当前源码实测（64 位 Linux `g++ -std=c++17`），核心紧凑结构体字节大小为：`sizeof(Inst) = 48`（`hsim_model.h:562-587`）、`sizeof(InstExt) = 80`（`hsim_model.h:539-560`）、`sizeof(MemReq) = 48`（注：`hsim_model.h:592` 行内注释仍写作 `// 40 bytes`，实际含 `uint64_t` 对齐与 `io_scale_x16`/`arrive_t` 后为 `48` B）、`sizeof(Done) = 24`（`hsim_model.h:611-620`）、`sizeof(AddrRegion) = 24`（`hsim_model.h:341-346`）、`sizeof(WaveBinding) = 112`（`kMaxGrps = 8`，`hsim_core.h:27-35`）。

### 1.1 增强 HTR IR（P0/P1/P2）能力矩阵与当前提取覆盖度

| 阶段 | HTR IR 增强能力（源码精确定义） | 对应 C++ 语义与结构体位置 | 镜像内可提取信息源 | 当前提取覆盖度 | 关键缺口 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P0** | `HEADER` 元数据（`schema_ver=`、`arch=`、`name=`、`grid=`、`block=`、`waves_per_wg=`、`gpus=`、`k_tile_scale=`） | `TraceHeader`、`parse_header_kv()`（`hsim_model.h:349-360`、`hsim_trace.h:81-96`） | AITER `tuned_*.csv`、MORI `tuning_configs/*.json`、FlyDSL/Triton grid lambda、ELF `.note` | **部分**（`lockstep_layer.py` 已发射 `HEADER schema_ver=2 arch=... gpus=...`，缺少完整 `grid/block/k_tile_scale`） | 未将精确 `grid/block` 与 `k_tile_scale` 从镜像全路径贯穿到 `HEADER` |
| **P0** | `REGION <base> <size> [domain=local\|xgmi\|rdma\|host\|sharp] [gpu=<g>]` | `AddrRegion`（24 B）、`MemDomain`（`DOM_AUTO..DOM_SHARP`）、`apply_region_and_domain()`（`hsim_model.h:332-346`、`hsim_trace.h:98-118`） | `moriep.py` / `shmem` 对称堆分配、KV Pool 分配、Host Pinned、RDMA MR 注册、NCCL/RCCL SHARP 通信域 | **未覆盖**（Python 侧仅在 `lockstep_layer.py` 内联指令上局部打 `domain=`，未发射 `REGION` 声明） | 镜像中的缓冲布局、对齐粒度、多域归属与 `gpu=` 映射未结构化提取 |
| **P0** | `TEMPLATE` / `WAVE_FROM`（8 组参数绑定：`off0..7=`、`peer0..7=`、`scale0..7=`、`offs=`、`peers=`、`scales=`、`flag_off=`、`peer=`） | `WaveBinding`（112 B，`kMaxGrps = 8`，`hsim_core.h:27-35`、`hsim_trace.h:581-647`） | `hsaco_meta.py` 解析的 `.args`（最多 8 类活跃缓冲指针槽位）、路由权重表 | **部分**（`lockstep_layer.py` 已使用 `grp=2` 等少量组，未充分利用 8 组绑定区分权重/激活/KV/scale/flag/ring） | 缺少从 kernarg 语义到 `grp=0..7` 的自动映射器 |
| **P0** | `SDMA`（含 `sdma_src`）、`SDMA_BCST`、`SDMA_ATOMIC`、`SDMA_QUIET`、`SDMA_POLL` 与 `vc=lat\|bulk` | `InstExt::sdma_src`/`dst_addr2`/`peer_gpu2`、`EXEC_VC_BULK`（`hsim_model.h:314-327, 539-558`、`hsim_trace.h:975-1089`） | MORI/RCCL/MSCCL++ 源码、`enable_sdma`、环境变量阈值、`hipMemcpyPeerAsync`/SDMA 调度分支 | **极低**（仅 `comm_htr_builder.py:328, 564-567` 合成模板使用，真实镜像提取器未识别 SDMA 分支与 `sdma_src`） | 缺少从镜像源码/环境变量提取 SDMA 切换阈值、队列深度、源地址与 QoS VC 归属 |
| **P0** | `FENCE`（`scope=wg\|agent\|system`、`sem=acq\|rel\|acq_rel`）、`ATOMIC`（`op=`、`dtype=`、`scope=device\|system`、`signal=`）、`CBR wait=`（`until=`、`op=ge\|eq\|le\|ne`、`poll=`、`timeout=`） | `OP_FENCE`、`OP_ATOMIC`、`BR_EVENT`、`FenceScope`/`FenceSem`、`atomic_if_supported()`（`hsim_model.h:453-482`、`hsim_trace.h:738-789, 855-895, 1088-1109`） | `.co` 反汇编指令序列（`s_waitcnt`/`buffer_wbl2`/`global_atomic_*`）、DWARF `.debug_*` 行号、QuickReduce/MORI/RCCL 同步锚点 | **部分**（`comm_ir.py` + `lockstep_layer.py` 已实现基础识别与因果信号锚定） | `op=`/`dtype=`/`scope=` 与 `atomic_if_supported` 硬件能力校验未在提取阶段显式绑定 |
| **P1** | `CLAIM_TICKET`（`owner=`/`producer=`/`consumer=`/`producers=`）、`CLAIM_TILE`（`done=`/`tiles=`/`stride=`/`xcd_stripe=`）、`PHASE` | `OP_CLAIM_TICKET`、`OP_CLAIM_TILE`、`OP_PHASE`、`PhaseRegistry`（`hsim_model.h:319-321, 423-445, 548-550`、`hsim_trace.h:1110-1150, 1211-1219`） | FlyDSL MegaMoE persistent 源码、`dispatch_cu`/`TOKEN_BUCKETS`、Warp Specialization 分工、XCD swizzle 策略 | **极低**（仅合成模板发射，未从镜像 FlyDSL/Triton/HIP persistent kernel 自动推导角色与 tile stride） | Persistent kernel 静态拆解会丢失动态负载均衡与角色并发特性 |
| **P1** | `STREAM`、`KERNEL`、`ENDKERNEL`、`EVENT_RECORD`、`EVENT_WAIT`（多流多核并发编排） | `KernelDispatch`、`load_htr_program()`（`hsim_core.h:208-224`、`hsim_trace.h:1282-1450`） | `symbolic_tracer.py` 执行的框架 `forward()`、TBO/SBO、`alt_stream`、overlap scheduler、PD 分离 KV 传输流 | **未覆盖**（Python 侧零发射；`symbolic_tracer.py` 将 `alt_stream=None`、`_comm_stream=None` 硬置空） | `step_oracle.py:520` 被迫以硬编码 `0.65` 重叠系数替代真实多流事件依赖 |
| **P2** | `pattern=coalesced\|strided\|gather(K)\|broadcast` | `MemPattern`、`mem_aux()`、`lds_aux()`（`hsim_model.h:37-73`、`hsim_trace.h:59-79, 871-964`） | `.co` 反汇编访存地址步长/VGPR 间接寻址、AITER preshuffle 权重排布、LDS XOR swizzle、MoE token gather、Paged 5D KV cache | **未覆盖**（全仓库 Python 源码中 `pattern=` 发射数为 **0**） | 所有 Global/LDS 访存退化为默认 `PAT_COALESCED`，严重低估 Bank 冲突与 sector 放大 |
| **P2** | `ADDRTABLE pc=<hex> [peer=<gpu>] ...` 与 `ADDRSTREAM [peer=<gpu>] ...` | `WaveTemplate::addr_tables`、`Workgroup::wave_addr_tables`/`wave_addrs`（`hsim_trace.h:790-820, 1459-1621`）；`modules/microarch/python/htr_memio_bridge.py:93-103, 139, 254` 已支持解析 `ADDRTABLE` | 静态指针表/查找表、`rocprofv3` 动态 VA trace、PD/KV 块表采样 | **极低**（`isa_extractor.py` 仅支持可选内联 `ADDRSTREAM`；`comm_pattern=`/`access_pattern=` 仅作元数据，镜像提取侧发射 HTR IR `pattern=` / `ADDRTABLE` 数为 **0**） | 间接寻址算子（MoE gather、PagedAttention block table）缺少静态/采样地址表注入 |
| **P2** | `.htrb` 紧凑二进制编解码（Magic `HTRB`，`ver=1`，去重 Phase 字符串表与 `WaveTemplate` 表） | `save_htrb_trace()`、`load_htrb_trace()`、`file_is_htrb()`（`hsim_trace.h:173-457`） | 编译后 HTR 资产落盘缓存与 catalog 分发包（`safe_catalog_unpack.py` 需同步放行 `.htrb`） | **仅 C++ 实现**（Python 提取与缓存链路仍走文本 `.htr`） | 大规模多流多核 trace 文本解析与磁盘 I/O 成为吞吐瓶颈 |

### 1.2 能力缺口对仿真精度的量化影响评估

> 下表中的误差量级为机制级影响评估区间（取决于模型规模、Batch Token 数、EP/TP 拓扑及硬件代数），用于指导 P0/P1/P2 优先级排序。

| 缺失的提取维度 | 受影响的仿真指标 | 典型误差方向 | 定量影响量级（评估区间） | 主要触发场景 |
| :--- | :--- | :--- | :--- | :--- |
| **多域 `REGION` 与对齐/分页粒度** | 跨链 RTT、TLB/UTCL1 miss、NIC/PCIe 带宽争用 | **乐观偏低**（将 RDMA/Host/PCIe 误按 xGMI 或本地 HBM 计费） | 跨机/PD 延迟偏差 **2×–10×**；TLB 罚时偏差 **5%–15%** | 多机 EP、PD 分离 KV 传输、Host Offload、SHARP 归约 |
| **集合通信 `SDMA*` + `vc=` + 协议切换阈值** | 小包→大包交叉点、L2 读端口争用、并发混跑尾延迟 | **双向失真**（缺 `sdma_src` 低估本地争用；缺阈值导致 1-stage/2-stage 与 QuickReduce 错配） | 通信核耗时偏差 **15%–45%**；P99 尾延迟偏差 **20%–60%** | `16 KB–4 MB` 临界消息区间、KV 与 Decode Sync 混跑 |
| **多流并发与 `STREAM`/`EVENT_*` 同步图** | 共享专家与路由专家重叠、TBO/SBO 隐藏比例、Kernel 间泡影 | **不确定（依赖硬编码 `0.65`）** | 整层 MoE FFN 耗时偏差 **10%–30%**；TBO 收益高估/低估 **15%–35%** | DeepSeek-R1/V3 独立共享专家、SGLang TBO/SBO、PD 异步 KV |
| **真实 Launch Geometry、Occupancy 与 Persistent 调度** | Wave 驻留数、Tail Wave 效应、XCD 局部性、跨卡 straggler 掩盖 | **乐观或悲观**（按经验 `waves_per_cta=4` 与非 persistent 拆分） | 算子耗时偏差 **15%–40%**；小 Batch Decode（`M<=32`）偏差可达 **35%–70%** | 低并发 Decode、高 LDS 核（MegaMoE 154 KiB）、`gfx942` vs `gfx950` |
| **访存 `pattern=` 与 `ADDRTABLE`/`ADDRSTREAM`** | L1/L2 Cache 命中率、HBM 行命中率、LDS Bank Conflict 周期 | **严重乐观**（全按 `PAT_COALESCED` 理想合并） | 访存受限算子耗时低估 **20%–80%**；Gather/PagedAttention 偏差最高 **2×** | MoE token permute/gather、Paged 5D KV Cache、未 swizzle LDS transpose |
| **JIT / 图融合边界与 HIP/CUDA Graph Bucket** | Launch Overhead、Pad Token 浪费计算、Fallback 路径 | **系统性偏移**（忽略 Bucket Padding 或重复计算 Launch 开销） | 小 Batch E2E TPOT 偏差 **10%–35%** | `batch=1..32` 线上 Decode、未命中的动态 shape Fallback |

---

## 2. 七大镜像深度提取维度

本节逐一定义每个提取维度的 **目标 HTR IR 原语、镜像内具体信息源、静态提取算法、结构化产出与失败回退策略**。所有提取均遵守离线无 GPU 约束（`HIP_VISIBLE_DEVICES=`、`ROCR_VISIBLE_DEVICES=`、`CUDA_VISIBLE_DEVICES=`）。

### 2.1 多域内存拓扑与缓冲布局

**目标 HTR IR**：`REGION <base> <size> domain=<local|xgmi|rdma|host|sharp> gpu=<g>`（对应 `AddrRegion`、`MemDomain`，`hsim_model.h:332-346`），以及 `TEMPLATE`/`WAVE_FROM` 的 8 组缓冲绑定（`kMaxGrps = 8`）。

1. **五类内存域语义映射**：
   - `domain=local`：本地 HBM 权重区（现 `lockstep_layer.py` 默认 `WEIGHT_BASE = 0x0100000000`）、层间激活链区（`ACT_CHAIN_BASE = 0x0200000000`）与本地 Paged KV Cache Pool；
   - `domain=xgmi`：节点内对称堆（`SYMM_HEAP_BASE = 0x0800000000`）与跨卡 IPC 同步标志区（`FLAG_BASE = 0x0FC0000000`），配合 `gpu=<peer>` 编码 `gpu << gpu_shift`（默认 `gpu_shift = 40`）；
   - `domain=rdma`：跨节点 NIC/RoCEv2 注册的 Memory Region（MR，含 MORI/DeepEP/NVSHMEM 跨机缓冲与 Mooncake/NIXL PD KV 传输 MR）；
   - `domain=host`：Host Pinned 缓冲（`hipHostMalloc`/`cudaHostAlloc`、CPU proxy ring、L3 KV CPU Offload 区），走 PCIe Gen5 时序覆盖（`host_pcie_lat`/`host_pcie_line_cyc`，`hsim_model.h:193-194`）；
   - `domain=sharp`：交换机网内归约通信域（RCCL/NCCL SHARP/Tree-Switch 集合缓冲），走 `sharp_lat`/`sharp_line_cyc`（`hsim_model.h:195-196`）。
2. **镜像内提取来源**：
   - 框架内存分配代码 AST 扫描：如 SGLang `mem_cache/memory_pool.py`（KV Pool `dtype`、分页 `page_size`、对齐倍数）、`token_dispatcher/moriep.py`（`shmem_heap_gb`、`use_external_inp_buf`、`max_num_inp_token_per_rank`）；
   - 通信库 MR / Heap 源码与环境变量：MORI `MORI_SHMEM_HEAP_SIZE`、`RCCL_MSCCLPP_ENABLE`、`NCCL_SHARP_DISABLE`、Mooncake/NIXL 传输注册属性；
   - `.co` ELF kernarg 角色推断：增强 `modules/kernel_isa/src/hsaco_meta.py::_classify_kernarg_role()`，直接将 `.args` 中的 `flag_region`、`ring_buffer`、`peer_ptr_table`、`symmetric_heap`、`local_buffer` 映射到 `WAVE_FROM` 的固定组槽位（例如 `grp=0` 权重、`grp=1` 激活、`grp=2` 对称堆、`grp=3` KV Pool、`grp=4` scale、`grp=5` ring、`grp=6` host/RDMA 缓冲、`grp=7` sync flag），消除与 8 组上限（`WaveBinding::kMaxGrps = 8`）之间的手工硬编码。
3. **对齐与分页粒度**：
   - 提取缓冲起始对齐（`2 MiB` hugepage / `64 KiB` / `4 KiB` / `256 B` HBM channel 交错）、`page_size`（如 KV block 大小 `1`/`16`/`64` tokens）、`aligned_across_ranks` 布尔标志，与 `hsim_model.h` 中 `page_shift`（TLB/UTCL1 建模）和 `hbm_channel_raw()`（256B 交错 + 4KB page XOR swizzle）对齐。
   - 提取结果写入 `image_catalog v2` 的 `memory_topology.regions[]`，L2 在生成 `.htr`/`.htrb` 时先发射全量 `REGION` 头，确保 `apply_region_and_domain()`（`hsim_trace.h:107-120`）自动为每条 `LD`/`ST`/`ASYNC`/`ATOMIC`/`SDMA*` 补齐真实域标签，并在 `domain=rdma` 且未显式指定 `vc=` 时默认置 `vc=bulk`（`vc_class=1`）。

### 2.2 集合通信与 IO 引擎微机制

**目标 HTR IR**：`SDMA <src> <dst> <bytes> ...`（携带 `InstExt::sdma_src`）、`SDMA_BCST`、`SDMA_ATOMIC`、`SDMA_QUIET`、`SDMA_POLL`、`vc=lat|bulk`、`FENCE scope=wg|agent|system sem=acq|rel|acq_rel`、`ATOMIC op=... dtype=... scope=device|system signal=...`、`CBR <label> wait= until= op=ge|eq|le|ne poll= timeout=`。

1. **多通信栈统一提取策略**：
   - **MORI / FlyDSL（EP All-to-All 与 MegaMoE）**：除了现有 `hipcc --genco -g` 离线编译与 `tuning_configs/*.json` 提取外，增加对 `ep_common.hip`/`ep_intranode.hip`/`moriep.py` 的 AST + 正则扫描，抽取：
     - `enable_sdma` 默认值与 `sdma_put` / `ld_st_put` 切换条件（消息字节阈值、队列深度、每 GPU SDMA engine 数量）；
     - 源缓冲读取语义，确保发射 `SDMA` / `SDMA_BCST` 时必填真实 `sdma_src` 偏移（触发 C++ 端对本地 HBM/L2 读端口的真实争用，而非仅计远端写）；
     - `warp_sender` / `warp_signal` / `warp_receiver` / `warp_reducer` 的编译期宏与 `PHASE` 边界。
   - **RCCL / MSCCL++（TP/PP/DP/EP 通用集合）**：扫描 `librccl.so` / `mscclpp` 符号表与 `.hip_fatbin`、环境变量默认值及协议选择源码（LL / LL128 / Simple / Tree / Ring / SHARP），提取：
     - 协议切换字节阈值（`NCCL_PROTO`、`RCCL_LL128_ENABLE`、Tree/Ring 带宽-延迟交叉点）；
     - Channel / Workgroup 数上限、FIFO/Ring buffer 深度、`mscclpp` proxy vs device-initiated（`sm_put`/`put_signal`）路径判断；
     - `SDMA_BCST`（1 读 2 写树/环形广播场景）与 `SDMA_ATOMIC`（默认 `vc=lat`）的使用锚点。
   - **QuickReduce & Custom All-Reduce**：扫描 `custom_all_reduce.cuh`、`quick_reduce` 源码与 Python 包装器，精确提取：
     - `one_stage` ↔ `two_stage` 切换阈值（`two_stage_threshold_bytes`，避免与 `io_oracle_mixin.py` 硬编码的 `512 KB` 冲突）；
     - QuickReduce 量化模式（`int4`/`fp4`/`int3`）、激活阈值（`quick_reduce_threshold_bytes`，默认 `1 MB`）、block 量化粒度（如 32 元素）与是否启用 `fused_allreduce_rmsnorm`；
     - inline codec 对应的真实 `.co` 指令流（而非仅用 `step_oracle.py` 中的 `_glue_stream(codec_bytes, valu_per_line)` 带宽估算）。
2. **`.co` 反汇编、DWARF 符号与硬件原子能力校验**：
   - 保留离线编译的 `-g`（ROCm）/`-lineinfo`（CUDA）调试信息，通过 `hsaco_meta.py` + `llvm-objdump`（或未来 `nvdisasm`）提取：
     - 原子指令真实操作码与数据类型（映射至 `ATOMIC op=`、`dtype=` 与 `scope=`），并在绑定阶段调用与 `hsim_model.h:473-482` `atomic_if_supported()` 一致的规则校验目标芯片 Infinity Fabric 硬件原子支持（如 `f32`/`f16x2`/`bf16x2` 仅支持 `add`，不支持的组合触发软件回退/disclosure 告警）；
     - `s_waitcnt`/`buffer_wbl2`/`global_inv`/`atomic_cmpswap` 与 DWARF 源码行锚定，精确区分 `FENCE scope=wg|agent|system` 与 `sem=acq|rel|acq_rel`；
     - 通信流量 QoS 分类规则：控制信号、`SDMA_ATOMIC`、Decode `allreduce`/`ep_dispatch` 同步标记为 `vc=lat`（`EXEC_VC_BULK=0`）；`SDMA` 载荷、PD KV 传输、`domain=rdma` 大块流标记为 `vc=bulk`（`EXEC_VC_BULK=1`）。
3. **环境变量阈值快照**：
   - 在安全白名单前提下（禁止采集密钥/token/宿主机绝对路径），扩展 `dryrun/runtime_probe.json` 提取范围，覆盖 `NCCL_*`、`RCCL_*`、`MORI_*`、`MSCCLPP_*`、`AITER_*`、`SGLANG_*`、`VLLM_*`、`HSA_ENABLE_SDMA` 中所有影响协议/算法/阈值/通道数的环境变量及其默认值与源码读取点。

### 2.3 多流并发与事件同步图

**目标 HTR IR**：`STREAM <name>`、`KERNEL <name> stream=<s_name> role=<compute|comm> trace=<ref> launch_cyc=<c> start_delay=<d> flush_l1=<0|1> flush_l2=<0|1> wait=<ev> record=<ev> ... [ENDKERNEL]`、`EVENT_RECORD <ev> [stream=<s>]`、`EVENT_WAIT <ev> [stream=<s>]`（对应 `KernelDispatch` 与 `load_htr_program()`，`hsim_core.h:208-224`、`hsim_trace.h:1282-1450`）。

**当前痛点定位**：
- `modules/framework_graph/src/symbolic_tracer.py` 当前将多流对象全部置空或关闭：`alt_stream=None`（L943、L1123、L1317）、`_fuse_shared_experts_inside_sbo=False`（L1128、L1322）、`_can_dual_stream_graph=no`（L1134、L1329）、`enable_dispatch_shared_one_stream_overlap=no`（L1167）、`enable_combine_shared_two_stream_overlap=no`（L1168）、`_comm_stream=None`（L1236）。
- 由于 L3 图缺少真实的跨流边与事件依赖，`modules/serving/src/step_oracle.py:501-523` 中的 `_apply_layer_micro_overlap()`（调用点：L1237、L1551）被迫使用硬编码公式：
  `ms_saved_us = min(shared_ffn_us, routed_us) * 0.65`

**设计方案**：
1. **扩展 `symbolic_tracer.py` 拦截 Stream/Event 语义**：
   - 新增零依赖符号对象 `SymStream(name, priority)` 与 `SymEvent(name)`，在 `torch_ns` 中提供 `cuda.Stream`、`cuda.Event`、`cuda.current_stream()`、`cuda.stream(s)` 上下文管理器、`stream.wait_stream()`、`stream.wait_event()`、`event.record()` 与 `record_stream()`。
   - 在 `_log()` 记录的每条算子/通信节点上附加 `stream`、`wait_events[]`、`record_events[]`、`stream_priority`、`launch_context`（如 `tbo_microbatch_0`、`tbo_microbatch_1`、`pd_kv_xfer`）。
   - 根据镜像 `runtime_probe`/profile 与源码开关真实注入：
     - **Shared-Expert `alt_stream`**：当 `shared_experts_fusion_disable_reason` 判定分离且镜像存在 `alt_stream` 逻辑时，记录 `event_record(gate_done, main)` → `event_wait(gate_done, alt_stream)` → 共享专家 FFN（`alt_stream`）与路由 MoE Dispatch/Experts/Combine（`main`/`comm_stream`）并发 → `event_record(shared_done, alt_stream)` → `event_wait(shared_done, main)`；
     - **TBO / SBO 双批次与单/双流重叠**：解析 `SboFlags` 与 `forward_normal_dual_stream` / `enable_two_batch_overlap` 分支，输出微批 A/B 交错的 `STREAM` + `EVENT_*` DAG（而不是将 `enable_dispatch_shared_one_stream_overlap` 和 `enable_combine_shared_two_stream_overlap` 写死为 `no`）；
     - **Overlap Scheduler & Comm Stream**：拦截 `_comm_stream` 与异步 `async_finish` 标志，区分 `dispatch_a`/`dispatch_b`、`combine_a`/`combine_b` 两阶段之间的计算插入窗口；
     - **PD 分离 KV 传输流**：提取 Mooncake/NIXL/Prefill-Decode disaggregation 中的 KV 传输流（`stream=kv_xfer`，`vc=bulk`，`domain=rdma`）与层计算完成事件的逐层流水依赖（Layer-wise KV Push）。
2. **用真实事件图彻底替代 `0.65` 硬编码系数**：
   - 架构演进如下：`symbolic_tracer.py` 输出 `stream_event_graph` → `image_catalog v2` 固化 → L2 编译器直接生成多流 `.htr` Program（`STREAM`/`KERNEL`/`EVENT_RECORD`/`EVENT_WAIT`）→ L1 `heterosim_cpu` 在同一物理时钟下并发调度多流（真实体现 CU 槽位、L2/MALL、HBM 通道与 xGMI/RDMA 链路争用）。
   - 对于 fast/analytic 回退模式，`_apply_layer_micro_overlap()` 改为优先消费 L1/Co-Sim 对该 `stream_event_graph` 预计算的真实重叠率；仅在完全缺少流图事实时保留 `0.65` 兜底，并强制向 `execution_disclosures` 写入 `stage="L4"`、`kind="heuristic"`、`severity="major"` 的披露条目。

```mermaid
sequenceDiagram
    participant M as stream=main Compute
    participant C as stream=comm EP/Collective
    participant A as stream=alt_shared Shared Expert
    participant K as stream=kv_xfer PD KV RDMA
    M->>M: KERNEL qkv_mla_attn
    M->>K: EVENT_RECORD ev_kv_ready_L
    K->>K: KERNEL kv_push_sdma (vc=bulk, domain=rdma)
    M->>M: KERNEL router_topk
    M->>C: EVENT_RECORD ev_route_done
    M->>A: EVENT_RECORD ev_shared_start
    par Concurrent Multi-Stream Execution
        C->>C: KERNEL mori_ep_dispatch (vc=lat)
        C->>C: EVENT_RECORD ev_disp_done
    and Shared Expert on alt_stream
        A->>A: KERNEL shared_expert_mlp
        A->>M: EVENT_RECORD ev_shared_done
    end
    C->>M: EVENT_WAIT ev_disp_done
    M->>M: KERNEL moe_fmoe_s1_s2
    M->>C: EVENT_RECORD ev_moe_done
    C->>C: KERNEL mori_ep_combine
    C->>M: EVENT_RECORD ev_comb_done
    M->>M: EVENT_WAIT ev_shared_done
    M->>M: KERNEL residual_add_norm
```

### 2.4 真实 Launch Geometry、Occupancy 与 Persistent Kernel 调度

**目标 HTR IR**：`HEADER grid=<G> block=<B> waves_per_wg=<W> gpus=<N> k_tile_scale=<s>`、`WG gpu=<g> xcd=<x> vgprs=<v> sgprs=<s> lds=<bytes> granularity=<fine|coarse> io_scale=<f>`、`CLAIM_TICKET <flag> owner=<l0> producer=<l1> consumer=<l2> producers=<P> peer=<g>`、`CLAIM_TILE <ctr> done=<l0> tiles=<T> stride=<S> xcd_stripe=<0|1> peer=<g>`、`PHASE <role_name>`。

1. **三层几何信息融合（遵循 `execution_binding.py` `GEOMETRY_PRECEDENCE` 扩充）**：
   - **ELF 编译期资源（最高置信度硬件约束）**：`hsaco_meta.py` 已从 `NT_AMDGPU_METADATA` 提取 `.vgpr_count`、`.sgpr_count`、`.agpr_count`、`.group_segment_fixed_size`（LDS）、`.private_segment_fixed_size`（stack/spill！当前 `hsaco_meta.py:299` 已解析为 `private_bytes`，但 `summarize_hsaco_meta()` 尚未导出！）、`.wavefront_size`、`.max_flat_workgroup_size`、`.kernarg_segment_size`。结合目标芯片物理上限（CDNA3 `gfx942`：64 KiB LDS、512 VGPR/SIMD、800 SGPR/SIMD、16 barrier slots/CU；CDNA4 `gfx950`：160 KiB LDS；来自 `hsim_model.h:147-150`），在提取期直接计算理论最大每 CU 驻留 Wave/CTA 数并写入 `kernel_store`。
   - **调优表规则**：AITER `tuned_gemm*.csv` / `tuned_fmoe*.csv`（`m/n/k/splitk/block_m/kernel_name/run_1stage`）、MORI `tuning_configs/*.json`（`block_num`/`warp_num_per_block`/`rdma_block_num`）、FlyDSL `mega_moe_config.py`（`TOKEN_BUCKETS`、`dispatch_cu`、`stage_configs`）以及 vLLM Triton MoE `configs/E=*,N=*,device_name=*.json`（`BLOCK_SIZE_M`/`BLOCK_SIZE_N`/`BLOCK_SIZE_K`/`num_warps`/`num_stages`）。
   - **Grid Lambda 与 Runtime 计算公式**：用 AST 解析 Triton `@triton.jit` 启动点 `kernel[grid](...)` 中的 `lambda META: (triton.cdiv(M, META['BLOCK_M']), ...)`、FlyDSL launch wrapper 与 AITER C++ `dim3 grid(...)` 表达式，存储为安全的表达式 AST/模板 JSON（禁止 `eval` 任意代码），以便 L3 按任意运行时 `(M, N, K, seq_len, batch)` 精确求解真实 `(grid_x, grid_y, grid_z)`、`block` 与 `split_k`。
2. **XCD Swizzle 与 Persistent Kernel 建模**：
   - 从 Triton/AITER/FlyDSL 源码中提取 XCD/L2 Swizzle 映射策略（如 `GROUP_SIZE_M`、`pid` 到 `(pid_m, pid_n)` 的 swizzle 顺序、MI300X `xcd_per_gpu=8` 下的条带化因子），写入 `kernel_geometry.xcd_swizzle`，用于生成 `WG xcd=<x>` 映射与 `CLAIM_TILE xcd_stripe=1`。
   - 识别 Persistent Kernel（典型特征：固定 `grid <= cus`、内部含 `while (tile_id < total_tiles)` 循环或原子 ticket/counter 认领），在 `image_catalog v2` 中标注 `scheduling_mode: "persistent_ticket" | "persistent_tile" | "wave_quantized"`，直接指导 L2 生成 `CLAIM_TICKET`（角色分配 + `PHASE` 标记）与 `CLAIM_TILE`（动态任务窃取，真实再现对路由倾斜 straggler 的掩盖能力）。

### 2.5 访存模式、数据排布与 Bank/Coalescing 行为

**目标 HTR IR**：`LD/ST/ASYNC/ATOMIC ... pattern=<coalesced|strided|gather(K)|broadcast> [stride=<n>] [nt|sc0|sc1]`、`LDS/LDS_ATOMIC <word_stride> ... <b32|b64|r128|w128> pattern=<...>`、以及 `ADDRTABLE pc=<hex> [peer=<gpu>] <addr0> ...` / `ADDRSTREAM [peer=<gpu>] <addr0> ...`（`hsim_model.h:37-73`、`hsim_trace.h:59-79, 790-820, 871-964`）。

1. **四类经典访存模式与数据排布提取**：
   - **权重 Preshuffle（`bpreshuffle` / `shuffled_weight`）**：识别 AITER `.co` 文件名/符号/源码标志（如 `preshuffle`、`b_preshuffle`、`w_shuffle`、`(N/16, K/32, 16, 32)` 布局）。Preshuffle 将跨 K 维 strided 读取转化为合并向量加载（`pattern=coalesced` + 降低 `lds_bytes` 或绕过 LDS），若未识别会误判为 `strided` 或重复计入 LDS 搬运。
   - **LDS XOR Swizzle**：扫描 Triton/HIP/FlyDSL/AITER 源码与 `.co` 中 `ds_read_b128`/`ds_write_b128` 索引表达式（如 `col ^ (row >> s)`、`swizzle_byte_offset`、`xor` 掩码）以及 `LDS` 宽度（`b32`/`b64`/`r128`/`w128`，匹配 CDNA3 `LDS_R128` 8 组非连续 phase 与 `LDS_W128` 8 组连续 phase 建模，`hsim_model.h:31-36`）。存在有效 XOR swizzle 时标为 `pattern=coalesced`；检测到 2 的幂 stride 且无 swizzle 时标为 `pattern=strided` 并给出 `stride=<n>`，触发真实 Bank Conflict 序列化。
   - **MoE Token Gather / Scatter**：对 `moe_align_block_size`、`permute`、`unpermute`、MoE FFN Stage1 间接索引加载（`topk_ids[tok]`）及 EP Dispatch/Combine 非均匀接收，识别 `gather` 特征并根据平均每 warp 触及的独立 cacheline 数 `K`（范围 `1..63`，`parse_mem_pattern()` 钳制在 `1..63`，`hsim_trace.h:71`）发射 `pattern=gather(K)`；同时对广播读取（如 `scale`/router bias/单一共享权重）发射 `pattern=broadcast`。
   - **Paged 5D KV Cache**：从 SGLang/vLLM Attention 源码及参数提取 KV 布局签名（如 `(num_blocks, block_size, num_kv_heads, head_dim_div_x, x)` 的 5D Paged KV 或 MLA 压缩 KV `(num_blocks, block_size, kv_lora + qk_rope)`），记录 `block_size`、`vec_x`、`kv_dtype`（FP8/BF16/INT8）及每头/每页字节步长，生成对应 `pattern=gather(K)` + `ADDRTABLE`（典型 block table 采样索引，或可由运行时 `rocprofv3` `ADDRSTREAM` 覆写）。
2. **反汇编启发式 + 源码注解双源印证**：
   - 静态 `.co` 解码器（`isa_extractor.py`）识别地址寄存器来源：线程 ID 线性递增 → `coalesced`；常量跨距乘加 → `strided`；由另一条 `LD` 返回的索引寄存器二次寻址（dependent load）→ `gather(K)`；仅由标量寄存器 `s_load_*` 提供基址 → `broadcast`。
   - 结果统一写入 `image_catalog v2` 的 `kernel_memory_profiles[]`，并保留 `confidence`（`source_verified` | `disasm_heuristic`）。

### 2.6 JIT 产物、图融合 Pass 与 HIP Graph / CUDA Graph 捕获边界

镜像中决定运行时实际执行什么图的关键事实往往不在 `.co` 文件里，而在 Python/C++ 的图捕获与融合逻辑中：

1. **Capture Bucket 与 Padding 策略**：
   - 从 SGLang `cuda_graph_runner.py`（`capture_bs` 列表、`_get_capture_bs`、`max_bs`）、vLLM `CompilationConfig`/`cudagraph_capture_sizes` 及 `server_args_defaults` 提取精确的 Bucket 数组（例如 `[1, 2, 4, 8, 16, 24, 32, ..., 256]`），替换或校验 `contracts/serving_helpers.py:152` `pad_to_hip_graph_bucket()` 的默认输入。
   - 提取 Padding 行为（是否pad `M` 到最近 bucket、Attention metadata / RoPE 是否跳过 padding 槽位、MoE 是否用哑 expert ID 屏蔽 padding token）以及 `full_decode_only` / `piecewise`（分段捕获，Attention 走 eager）模式。
2. **Launch Overhead 消除与跨核切换策略**：
   - 捕获命中区间内的 Kernel 在真实硬件上由 Graph Replay 提交，Host launch 气泡大幅压缩（反映为 `KernelDispatch::launch_cyc` 降低或趋近硬件命令处理器背靠背派发延迟）；
   - 未命中 Bucket 或 Prefill/Extend 混合批进入 Eager Fallback，恢复完整 `launch_cyc`；
   - 提取 `flush_l1`/`flush_l2` 边界语义（默认跨 kernel 保持 L2/MALL，仅刷新每 CU vL1，`hsim_core.h:216-217`）。
3. **图融合 Pass 与 JIT 产物指纹**：
   - 提取框架级融合开关与 Pass 条件：`fused_qkv_a_proj_with_mqa`、`fused_decode_mla`、`SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION`、`enable_aiter_allreduce_fusion`、`torch.compile` / `inductor` 融合边界、Triton/FlyDSL AOT vs 运行时 JIT 缓存签名（`source_hash`、`compile_flags`、`arch`、`dtype`），明确标注哪些算子已有确定二进制、哪些仍属运行时 JIT（`jit_inventory[]`）。

### 2.7 物理边界与诚实披露

静态离线 Docker 镜像提取**不可能**获知全部运行时物理状态。为了杜绝“假装精确”，本方案沿用并扩展仓库既有契约 `contracts/execution_disclosure.py`（`SCHEMA = "hsim.execution_disclosure.v1"`），明确列出静态镜像不可确定项、披露级别及校准入口：

| 静态镜像无法确定的信息 | 为何不可提取 | `execution_disclosures` 字段规范（`kind` / `severity` / `direction`） | 推荐校准 / 覆盖入口 |
| :--- | :--- | :--- | :--- |
| **动态 MoE 路由分布与热点漂移** | 取决于线上真实 Prompt 分布与按周期触发的 EPLB 重排状态 | `kind="approximation"`, `severity="major"`, `direction="uncertain"`, `code="l4.static_routing_distribution"` | `step_oracle.py` Zipf/Multinomial 参数、`--addr-trace` 动态 VA CSV、`rocprofv3` 路由直方图导入 |
| **瞬态热降频（SMU DVFS / TDP）与背景电源噪声** | 取决于机房供电、散热、瞬时功耗脉冲及邻居作业干扰 | `kind="scope_limit"`, `severity="info"`, `direction="optimistic"`, `code="l1.steady_clock_no_thermal_throttle"` | `hsim_model.h` `tdp_watts`/`freq_ghz` 配置及真机 `rocm-smi`/`nvidia-smi` 稳态频率实测注入 |
| **共享集群瞬态网络拥塞与微突发** | 取决于跨租户背景流量、路由 ECMP 哈希碰撞与瞬态 PFC/ECN 状态 | `kind="scope_limit"`, `severity="info"`, `direction="optimistic"`, `code="l1.isolated_fabric_no_bg_traffic"` | `modules/microarch/config/calibration_io.json`、`tools/calibrate_io.py`、`TopologyFabric` 背景流注入 |
| **NIC / Switch 固件态与 RoCEv2 动态调参** | 隐藏在封闭固件、驱动运行时参数（ACK 聚合窗口、动态路由、自适应缓冲阈值）中 | `kind="approximation"`, `severity="major"`, `direction="uncertain"`, `code="l1.nic_switch_firmware_opaque"` | `docs/IO_CALIBRATION_RUNBOOK.md` B1–B7 微基准（`ib_write_bw/lat`、SHARP microbenchmark） |
| **编译期未触发的运行时 JIT 特化** | 依赖真实输入 shape、驱动版本或首次请求才编译出的 kernel 实例 | `kind="fallback"`（若回退替代核）, `severity="critical"`, `direction="uncertain"`, `code="l2.jit_specialization_runtime_determined"` | `hsim_image_ingest.py model-bind --missing-json missing_kernels.json` 增量回填；或真机 `.co` dump 注入 |
| **动态 KV Cache 碎片化与随机前缀命中率** | 取决于线上长对话生命周期、LRU/RadixAttention 淘汰顺序 | `kind="sampling"`, `severity="major"`, `direction="uncertain"`, `code="l4.kv_block_fragmentation_sampled"` | Serving 层 Radix/BlockManager 轨迹回放导出 `ADDRTABLE` / `ADDRSTREAM` |
| **硬编码多流重叠系数回退（仅缺流图时）** | 旧镜像未通过 `symbolic_tracer.py` 提取出 `stream_event_graph` | `kind="heuristic"`, `severity="major"`, `direction="uncertain"`, `code="l4.tbo_heuristic_overlap_065"` | 升级提取器生成 `stream_event_graph` 或开启 `enable_cosim` 联合仿真 |

---

## 3. 统一 `image_catalog v2` 资产契约与端到端数据流

`image_catalog v2` 在完全兼容 `v1` 字段（`host_launch_specs.v1`、`kernel_store.v1`）的基础上，新增 **6 个一等结构化顶级域**：`memory_topology`、`comm_micro_mechanisms`、`stream_event_graph`、`kernel_geometry_v2`、`memory_patterns` 与 `graph_capture_and_jit`（以及统一的 `extraction_disclosures`）。

### 3.1 端到端架构与绑定数据流

```mermaid
flowchart TD
    subgraph Img["离线推理镜像 (CPU-only 容器)"]
        SRC["框架源码 (SGLang / vLLM / TRT-LLM)"]
        LIBS["通信与算子库 (AITER / MORI / RCCL / MSCCL++ / Triton / FlyDSL)"]
        BINS["二进制与调优表 (.co / .so fatbin / .cubin / CSV / JSON / ENV)"]
    end

    subgraph Ext["分层深度提取器 (tools/hsim_image_ingest.py + plugins)"]
        E1["内存域与缓冲解析器 (AST + MR/Heap)"]
        E2["通信与 IO 提取器 (SDMA / 阈值 / DWARF / 原子校验)"]
        E3["符号流图追踪器 (symbolic_tracer.py Stream/Event)"]
        E4["几何与 Occupancy 解析器 (hsaco_meta + grid lambda + swizzle)"]
        E5["访存模式提取器 (preshuffle / XOR swizzle / gather / Paged KV)"]
        E6["图捕获与 JIT 清单 (capture buckets / fusion pass)"]
    end

    subgraph Cat["image_catalog v2 标准包 (.tar.gz)"]
        IC2["image_catalog.json (hsim.image_catalog.v2)"]
        KS2["kernel_store.json (hsim.kernel_store.v2)"]
        CO["co/* (.co / .hsaco / .htr / .htrb)"]
        DR["dryrun/* (runtime_probe / framework_profile / exec_graph)"]
    end

    subgraph Gate["安全解包与契约校验"]
        UNP["tools/safe_catalog_unpack.py (扩展白名单支持 .htrb)"]
    end

    subgraph Bind["L3 / L2 / L1 HTR IR 绑定与仿真"]
        L3["L3 Serving & Framework (step_oracle.py / image_graph.py)"]
        L2["L2 Kernel & Lockstep (kernel_store / cfg_inspector / execution_binding / lockstep_layer)"]
        L1["L1 Microarch (heterosim_cpu: hsim_trace.h + hsim_model.h + hsim_core.h)"]
        DISC["execution_disclosures (hsim.execution_disclosure.v1)"]
    end

    SRC --> E1 & E3 & E6
    LIBS --> E2 & E4 & E5
    BINS --> E2 & E4 & E5
    E1 & E2 & E3 & E4 & E5 & E6 --> IC2
    E4 & E5 --> KS2
    BINS --> CO
    E3 & E6 --> DR
    IC2 & KS2 & CO & DR --> UNP
    UNP --> L3 & L2
    L3 -->|"stream_event_graph + buckets + regions"| L2
    L2 -->|"HEADER + REGION + TEMPLATE/WAVE_FROM + SDMA* + STREAM/KERNEL/EVENT + pattern= + ADDRTABLE -> .htrb"| L1
    E1 & E2 & E3 & E4 & E5 & E6 --> DISC
    L3 & L2 & L1 --> DISC
```

### 3.2 `image_catalog v2` 核心 JSON Schema 草案

```json
{
  "schema": "hsim.image_catalog.v2",
  "compat_schemas": ["hsim.image_catalog.v1"],
  "extractor_version": "2.0.0",
  "catalog_id": "sglang_v0519_gfx942_v2",
  "image_ref": "<image_name>:<tag>",
  "gfx_arch": "gfx942",
  "framework": "sglang",
  "memory_topology": {
    "gpu_shift": 40,
    "page_shift_default": 12,
    "channel_interleave_bytes": 256,
    "regions": [
      {
        "region_id": "weights_local",
        "base": "0x0100000000",
        "size": "0x0100000000",
        "domain": "local",
        "gpu": -1,
        "align_bytes": 2097152,
        "aligned_across_ranks": false,
        "grp_slot": 0,
        "source": "canonical_layout"
      },
      {
        "region_id": "kv_pool_paged",
        "base": "0x0400000000",
        "size": "0x0200000000",
        "domain": "local",
        "gpu": -1,
        "align_bytes": 2097152,
        "page_size_tokens": 64,
        "layout": "paged_5d_or_mla",
        "grp_slot": 3,
        "source": "sglang/srt/mem_cache/memory_pool.py"
      },
      {
        "region_id": "mori_symm_heap",
        "base": "0x0800000000",
        "size": "0x0400000000",
        "domain": "xgmi",
        "gpu": -1,
        "align_bytes": 2097152,
        "aligned_across_ranks": true,
        "grp_slot": 2,
        "source": "moriep.py:EpDispatchConfig"
      },
      {
        "region_id": "rdma_mr_pool",
        "base": "0x0C00000000",
        "size": "0x0200000000",
        "domain": "rdma",
        "gpu": -1,
        "align_bytes": 4096,
        "vc_default": "bulk",
        "grp_slot": 6,
        "source": "mori_internode_mr_scan"
      },
      {
        "region_id": "sync_flags",
        "base": "0x0FC0000000",
        "size": "0x0010000000",
        "domain": "xgmi",
        "gpu": -1,
        "align_bytes": 4096,
        "aligned_across_ranks": true,
        "vc_default": "lat",
        "grp_slot": 7,
        "source": "all_reduce_meta_scan"
      }
    ]
  },
  "comm_micro_mechanisms": {
    "sdma": {
      "enabled_default": false,
      "env_gate": "HSA_ENABLE_SDMA",
      "min_bytes_threshold": 16384,
      "engines_per_gpu": 16,
      "queue_depth": 64,
      "uses_bcst": false,
      "uses_atomic_signal": true,
      "signal_vc": "lat",
      "data_vc": "bulk"
    },
    "custom_all_reduce": {
      "one_to_two_stage_threshold_bytes": 524288,
      "quick_reduce_threshold_bytes": 1048576,
      "quick_reduce_modes": ["int4", "fp4", "int3"],
      "fused_rmsnorm": true,
      "max_blocks": 36,
      "threads_per_block": 512
    },
    "collectives": {
      "rccl_mscclpp_present": true,
      "sharp_supported": false,
      "protocol_thresholds": {
        "ll_max_bytes": 65536,
        "ll128_max_bytes": 524288
      },
      "env_snapshot": {}
    }
  },
  "stream_event_graph": {
    "schema": "hsim.stream_event_graph.v1",
    "source": "symbolic_tracer_stream_intercept",
    "streams": [
      { "name": "main", "priority": 0 },
      { "name": "comm", "priority": -1 },
      { "name": "alt_shared", "priority": 0 },
      { "name": "kv_xfer", "priority": 1 }
    ],
    "nodes": [
      {
        "kernel_id": "moe_dispatch",
        "stream": "comm",
        "role": "comm",
        "wait_events": ["ev_route_done"],
        "record_events": ["ev_disp_done"],
        "vc": "lat"
      },
      {
        "kernel_id": "shared_expert_mlp",
        "stream": "alt_shared",
        "role": "compute",
        "wait_events": ["ev_shared_start"],
        "record_events": ["ev_shared_done"],
        "vc": "lat"
      }
    ],
    "overlap_summary": {
      "shared_expert_alt_stream": true,
      "tbo_enabled": false,
      "sbo_enabled": false,
      "pd_kv_layer_push": false
    }
  },
  "kernel_geometry_v2": {
    "source_precedence": ["exact_arch_co", "exact_arch_tuning", "grid_lambda_ast", "extrapolated_arch_tuning", "model_default"],
    "entries": [
      {
        "kernel_id": "gemm_fp8_7168",
        "arch": "gfx942",
        "vgpr_count": 128,
        "sgpr_count": 64,
        "agpr_count": 128,
        "lds_bytes": 65536,
        "private_bytes": 0,
        "wavefront_size": 64,
        "max_flat_workgroup_size": 256,
        "theoretical_waves_per_cu": 8,
        "xcd_swizzle": { "kind": "group_m", "group_size_m": 8, "xcd_stripe": true },
        "scheduling_mode": "wave_quantized",
        "grid_expr_ast": { "kind": "cdiv_2d", "tile_m": 64, "tile_n": 128, "split_k": 1 }
      }
    ]
  },
  "memory_patterns": {
    "entries": [
      {
        "kernel_id": "fmoe_fp8_s1",
        "global_load_pattern": "gather(16)",
        "global_store_pattern": "strided",
        "store_stride_lines": 2,
        "lds_width": "r128",
        "lds_pattern": "coalesced",
        "lds_xor_swizzle": true,
        "weight_preshuffle": true,
        "kv_layout": null,
        "addr_table_ref": "",
        "confidence": "source_verified"
      }
    ]
  },
  "graph_capture_and_jit": {
    "capture_mode": "full_decode_only",
    "capture_buckets": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256],
    "pad_strategy": "pad_to_next_bucket",
    "replay_launch_overhead_cyc": 800,
    "eager_fallback_launch_overhead_cyc": 6000,
    "fusion_passes": {
      "fused_qkv_a_proj_with_mqa": true,
      "fused_decode_mla": true,
      "fused_mla_rope": true,
      "aiter_allreduce_fusion": false
    },
    "jit_inventory": []
  },
  "host_launch_specs": { "schema": "hsim.host_launch_specs.v1", "...": "兼容保留" },
  "extraction_disclosures": { "schema": "hsim.execution_disclosure.v1", "entries": [] }
}
```

### 3.3 现有模块接口改动清单

| 模块路径 | 改动类型 | 具体接口与行为变更 | 向后兼容性 |
| :--- | :--- | :--- | :--- |
| `tools/safe_catalog_unpack.py` | 小改 | 文件扩展名白名单增加 `.htrb`，保留路径越界/软链/体积校验 | 100% 兼容 v1 |
| `tools/hsim_image_ingest.py` | 中改 | 升级 `CATALOG_SCHEMA = "hsim.image_catalog.v2"`；新增 6 个子提取函数（建议逐步拆至 `tools/ingest/` + 打包脚本保持单文件可下载）；扩展白名单环境变量快照 | 保留 `host_launch_specs.v1` |
| `modules/kernel_isa/src/hsaco_meta.py` | 小改 | `summarize_hsaco_meta()` 补导 `private_bytes`、`agpr_count`；增加 `suggest_wave_binding_groups()` 将 kernarg 映射至 `grp=0..7` | 新增字段，不破坏旧调用 |
| `modules/kernel_isa/src/kernel_store.py` | 中改 | 支持加载 `hsim.image_catalog.v2`；新增 `lookup_memory_regions()`、`lookup_comm_micro_mechanisms()`、`lookup_stream_event_graph()`、`lookup_kernel_memory_pattern()`、`lookup_capture_buckets()` | v1 目录自动补默认空域并写入 disclosure |
| `modules/framework_graph/src/symbolic_tracer.py` | 中改 | 新增 `SymStream`/`SymEvent` 上下文拦截；移除 `alt_stream=None`、`_comm_stream=None` 与 `SboFlags=no` 硬置空；每条 op 输出 `stream`/`wait_events`/`record_events` | 无流事件时行为与现版一致 |
| `modules/framework_graph/src/image_graph.py` | 小改 | 透传 `stream_event_graph`、`fusion_passes` 与 `capture_buckets` 至 `execution_graph.json` | 可选新增键 |
| `modules/kernel_isa/src/isa_extractor.py` | 中改 | 静态分析地址寄存器来源，标注 `pattern=`（`coalesced`/`strided`/`gather(K)`/`broadcast`）与 `lds_width`；支持发射 `ADDRTABLE` 与 `.htrb` 缓存 | 默认文本 `.htr` 仍支持 |
| `modules/kernel_isa/src/cfg_inspector.py` & `comm_ir.py` | 中改 | 消费 `memory_patterns` 与 `atomic_if_supported` 校验规则；区分 `FENCE scope/sem`、`SDMA` + `sdma_src` 与 `vc=lat|bulk` | 不改变现有 CFG JSON 主结构 |
| `modules/kernel_isa/src/execution_binding.py` | 小改 | 扩充 `GEOMETRY_PRECEDENCE` 纳入 `grid_lambda_ast`；扩展 `validate_binding_contract()` 校验 `REGION` 域归属、`sdma_src` 非空与原子能力合法性 | `strict=False` 默认仅告警 |
| `modules/kernel_isa/src/lockstep_layer.py` | 大改 | 发射完整 `HEADER`（含 `grid/block/k_tile_scale`）、`REGION` 头、8 组 `WAVE_FROM` 绑定、`STREAM`/`KERNEL`/`ENDKERNEL`/`EVENT_RECORD`/`EVENT_WAIT` 多流 program、`pattern=`/`ADDRTABLE` 及 `CLAIM_TICKET`/`CLAIM_TILE`；支持产出 `.htrb` | 支持 `--legacy-single-stream` 回退对照 |
| `modules/serving/src/step_oracle.py` | 中改 | 重构 `_apply_layer_micro_overlap()`（L501-523）：优先消费 `stream_event_graph` 计算的真实重叠或 Co-Sim 结果；仅在缺失流图时回退 `0.65` 并记录 `execution_disclosures`；接入 `capture_buckets` 与 `one_to_two_stage_threshold_bytes` | 保持外部签名兼容 |
| `modules/microarch/src/hsim_model.h` | 极小改 | 修正 L592 `struct MemReq` 过期注释（`40 bytes` → `48 bytes`）与相关文档对齐，无需破坏现有二进制布局 | 零 ABI 变化 |

---

## 4. 分阶段落地路线图与精度验证方案

```mermaid
flowchart LR
    P0["P0: IO 与通信深度提取 (REGION / SDMA* / vc / 阈值 / 原子校验)"]
    P1["P1: 多流事件图与 Geometry/Occupancy (STREAM/EVENT / 去 0.65 / grid lambda / CLAIM_*)"]
    P2["P2: 访存模式与跨生态适配 (pattern= / ADDRTABLE / .htrb / vLLM & CUDA)"]
    P0 --> P1 --> P2
```

### 4.1 阶段 P0：IO / 通信深度提取与契约地基

- **交付范围**：
  1. 升级 `image_catalog v2` 基础壳与 `safe_catalog_unpack.py` `.htrb` 白名单；
  2. 实现 `memory_topology.regions[]`（5 类 `domain=` + `gpu=` + 对齐/分页粒度）与 `lockstep_layer.py` `REGION` 头发射；
  3. 实现 `comm_micro_mechanisms`（MORI/RCCL/MSCCL++/QuickReduce 阈值、`SDMA` + `sdma_src`、`SDMA_BCST`/`SDMA_ATOMIC`、`vc=lat|bulk`、`env_snapshot`）；
  4. 接入 `atomic_if_supported()` 校验与 `grp=0..7` kernarg 自动槽位绑定；
  5. 修正 `hsim_model.h:592` `MemReq` 注释并在 `execution_disclosures` 增加静态边界条目。
- **验收指标**：
  - `include_builtin=False`、`include_io_ground_truth=False` 纯净加载下，`memory_topology.regions[]` 覆盖 `local`/`xgmi`/`rdma`/`host` 四类域（SHARP 视镜像支持情况），`validate_binding_contract(strict=True)` 零违规；
  - 所有发射的 `SDMA` / `SDMA_BCST` 指令 100% 携带非零 `sdma_src` 或显式 `execution_disclosures`；
  - `custom_all_reduce.one_to_two_stage_threshold_bytes` 与 `quick_reduce_threshold_bytes` 由镜像源码自动提取，零硬编码 `512 KB`/`1 MB` 覆盖冲突；
  - QoS 混跑验证：Decode `vc=lat` 通信 P99 延迟在叠加 `vc=bulk` KV 流时波动 `< 10%`。
- **回归用例**：
  - 新增 `test_image_catalog_v2_p0_io_regions`：验证 `REGION` 自动域名解析（特别是 `domain=rdma` 自动置 `vc=bulk`）、`SDMA` 含 `sdma_src` 与不含时的 HBM/L2 争用差异、以及 `atomic_if_supported` 拦截非法 `dtype/op`。
  - 回归现有 `check-golden` 7/7、`test-microarch` 与 `test-kernel`（确保 v1 目录向后兼容 0 回退）。

### 4.2 阶段 P1：多流事件图 + 真实 Launch Geometry / Occupancy

- **交付范围**：
  1. 扩展 `symbolic_tracer.py` 拦截 `Stream`/`Event`，产出 `stream_event_graph`（覆盖 `alt_stream` shared expert、TBO/SBO、`overlap scheduler`、PD KV `kv_xfer`）；
  2. `lockstep_layer.py` 输出真实多流 HTR program（`STREAM`/`KERNEL`/`ENDKERNEL`/`EVENT_RECORD`/`EVENT_WAIT`）；
  3. 重构 `step_oracle.py::_apply_layer_micro_overlap()`，在有流图时彻底替换硬编码 `0.65` 重叠系数；
  4. `hsaco_meta.py` 补导 `private_bytes`/`agpr_count` 并计算 `theoretical_waves_per_cu`；提取 Triton/FlyDSL `grid_expr_ast` 与 `xcd_swizzle`；
  5. 为 FlyDSL MegaMoE 绑定 `CLAIM_TICKET` / `CLAIM_TILE` + `PHASE` 与 `HEADER grid/block/k_tile_scale`；
  6. 提取 `graph_capture_and_jit`（`capture_buckets`、`pad_strategy`、`replay` vs `eager` launch overhead）。
- **验收指标**：
  - 对 SGLang DeepSeek-R1 EP8（独立共享专家启用）追踪结果：`stream_event_graph` 显式包含 `main`/`comm`/`alt_shared` 三条流及完整 `ev_route_done`/`ev_disp_done`/`ev_shared_done` 依赖边，`_apply_layer_micro_overlap()` 中硬编码 `0.65` 命中次数为 **0**；
  - `capture_buckets` 与镜像源码 AST 100% 一致，小 Batch（`M=1,3,7,17`）Padding 算力与 Launch Overhead 差异可量化输出；
  - `gfx942`（64 KiB LDS）与 `gfx950`（160 KiB LDS）下 `theoretical_waves_per_cu` 与硬件寄存器/LDS 限制公式误差为 **0**；
  - Persistent `CLAIM_TILE` 仿真在 Hot-Experts 倾斜路由（如 4@75%）下相对静态切分展现出预期 straggler 延迟收敛。
- **回归用例**：
  - 新增 `test_symbolic_stream_event_graph`：断言 `alt_stream` 与 TBO 双微批依赖环无死锁（`ev_timeouts == 0`）、与 `load_htr_program()` 解析端到端一致；
  - 新增 `test_geometry_occupancy_and_buckets`：验证 `grid_expr_ast`、`private_bytes` 溢出告警、`pad_to_hip_graph_bucket()` 与 `0.65` 回退 disclosure 触发；
  - 回归 `test-framework`、`test-serving`、`test-orchestrator`。

### 4.3 阶段 P2：访存模式、二进制 `.htrb` 加速与 vLLM/CUDA 跨生态适配

- **交付范围**：
  1. `isa_extractor.py` + 源码静态分析提取 `pattern=coalesced|strided|gather(K)|broadcast`、`lds_width`（`b32/b64/r128/w128`）、权重 `preshuffle`、LDS XOR swizzle、MoE token gather 与 Paged 5D KV cache 布局；
  2. 引入 `ADDRTABLE` 生成与 `save_htrb_trace()`/`.htrb` 缓存集成（含 `safe_catalog_unpack.py` 网关端到端验收）；
  3. 解耦提取器为 `FrameworkAdapter`（`sglang` / `vllm` / `trtllm`）+ `GpuBackend`（`amdgcn` / `cuda` / `htr_only`）：
     - **vLLM 适配**：解析 `EngineArgs`、`vllm/distributed/device_communicators/all2all.py`、Triton MoE `configs/E=*,N=*,device_name=*.json` 与 `cudagraph_capture_sizes`；
     - **CUDA（Hopper `sm_90` / Blackwell `sm_100`）适配**：通过 `cuobjdump -lelf/-xelf/-res-usage` 与 `nvdisasm -gi` 提取寄存器/SMEM/`num_sms`（DeepEP/NVSHMEM/NCCL）并翻译为统一 `.htr`/`.htrb`（`LDG`/`STG`/`ATOMG`/`BAR.SYNC`/`WGMMA` → `LD`/`ST`/`ATOMIC`/`BARRIER`/`MFMA`）。
- **验收指标**：
  - 关键算子（FP8 GEMM preshuffle、MoE stage1 gather、PagedAttention 5D KV、未 swizzle vs XOR swizzle LDS）在 L1 仿真中产生可区分的 Bank Conflict / L1-L2 命中率 / HBM Row Hit 变化，方向与硬件第一性原理 100% 一致；
  - 相同多流大规模 `.htr` 转换为 `.htrb` 后：磁盘体积下降 **>= 4×**，L1 加载解析耗时下降 **>= 5×**，关键仿真输出指标（cycles、remote_reqs、hit rates）误差为 **0**（比特级一致）；
  - 至少完成 1 个 **vLLM** 镜像与 1 个 **CUDA (`sm_90`)** 合成/离线样本的 `image_catalog v2` 纯净契约验收（`include_builtin=False`、`include_io_ground_truth=False`）。
- **回归用例**：
  - 新增 `test_mem_pattern_and_addrtable`：验证 `coalesced`/`strided`/`gather(K)`/`broadcast` 四模式及 `ADDRTABLE pc=<hex>` 在 C++ `heterosim_cpu` 中的周期与缓存指标单调性；
  - 新增 `test_htrb_roundtrip_parity`：`.htr` ↔ `.htrb` 往返转换在 `TraceHeader`、`AddrRegion`、`WaveTemplate`、`InstExt` 与 `addr_tables` 上逐字段零差异；
  - 新增 `test_vllm_and_cuda_catalog_v2_contract`：跨生态契约校验与 `execution_disclosures` 完整性检查。

### 4.4 总体精度验证闭环（对接真机基准）

每个阶段完成后，均须按以下闭环验证（严禁以合成估算冒充真机实测）：

1. **纯净离线契约检查**：`safe_catalog_unpack.py` + `KernelStore.load(..., include_builtin=False)` + `load_host_launch_specs(..., include_io_ground_truth=False)`；
2. **跨层守恒与消融自检**：`--zero-io-limit 1` 与 `--force-peer-local 1` 消融、流量字节守恒、多流无死锁（`ev_timeouts == 0`）；
3. **真机微基准锚定**：在目标硬件具备条件时，按 `docs/IO_CALIBRATION_RUNBOOK.md` B1–B7 流程采集真实带宽/延迟/原子/SHARP 与 `rocprofv3` 动态 VA 轨迹，通过 `tools/calibrate_io.py` 将 `calibration_io.json` 中 `uncalibrated_estimate` 逐步替换为 `microbenchmark`，并量化收敛前后的 P50/P99/TPOT 误差。

---

## 5. 实测提取覆盖与端到端精度验收汇总（Round 3–12）

> [!NOTE]
> 本节所有数据均来自 Round 3–11 落地代码与 Round 12 端到端验证基准 [`tools/benchmark_e2e_accuracy_speed.py`](../tools/benchmark_e2e_accuracy_speed.py) 的**真实运行测量结果**（离线无 GPU 环境，`import_image/` 与 `runs/image_catalogs/` 原始资产保持只读未改动）。

### 5.1 真实 SGLang 5,285 核 `image_catalog v2` 深度提取实测（Round 9 + Round 12 B1）

验证输入：`runs/image_catalogs/sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d` + `import_image/full_src.tar.gz`，经 `tools/hsim_image_ingest.py --upgrade-catalog` 升级至临时目录后通过 `KernelStore.load(..., include_builtin=False)` 严格纯净加载。

| 契约维度 | 实测统计值（Round 12 B1 / Round 9 复核） | 覆盖与校验结论 |
| :--- | :--- | :--- |
| **Schema 与性能** | `schema=hsim.image_catalog.v2`、`upgrade_s=2.440s`（Round 9：`2.68–2.76s`）、`load_s=0.317s`、`image_catalog.json=5.23 MB`、`store_entries=5285`、`geom_1k_lookup_s=0.0052s` | O(1) 分层哈希索引加载与检索；零绝对路径泄露 |
| **多域 `memory_topology`** | **`7` 个 Region**，覆盖 `['host', 'local', 'rdma', 'xgmi']` 四类内存域 | 通过 `safe_catalog_unpack.py` 完整保留，直接发射 `REGION` 头 |
| **通信 `comm_micro_mechanisms`** | SDMA 默认 `16` engines；Custom AllReduce `one_to_two_stage_threshold_bytes=524288`（含 QuickReduce 与协议切换阈值） | 消费端 `_resolve_comm_policy_from_store()` 直接读取，不再依赖硬编码 |
| **多流 `stream_event_graph`** | **`4` 条流**、**`11` 个节点**、**`5` 对并发边**、`dag_acyclic=True`（Kahn 拓扑排序验证）；覆盖 `shared_expert_alt_stream`、`tbo_enabled`、`sbo_enabled`、`pd_kv_layer_push` | 真实镜像流图存在时 `_used_tbo_065_fallback == False`，零 `0.65` 硬编码触发 |
| **几何 `kernel_geometry_v2`** | **`5408` 条记录**（5,285 核 + 123 调优规则）；`waves_per_cu > 0`: **`4718`**；800 个 `.co` 重扫：`agpr_count > 0`: **`261`**、`private_bytes > 0`: **`197`**；`grid_expr_ast` 校验 **`5408/5408`**；`wave_quantized=4898`、`persistent_tile=295`、`persistent_ticket=215`、`xcd_swizzle=12` | 完整补齐 `agpr_count` 与 `private_bytes` 溢出监控，零 `eval()` |
| **访存 `memory_patterns`** | **`2472` 条记录**（Round 12 B1：`preshuffle=801`、`gather_or_moe=1633`、`kv_or_mla=119`）；Round 9 细项：`coalesced=836`、`gather(16)=1592`、`gather(8)=40`、`strided=4`、`lds_xor_swizzle=355`、`mla_compressed_kv=47`、`paged_5d_kv=72` | 与 `isa_extractor` 及 L1 `pattern=` / `ADDRTABLE` 语义一致 |
| **图捕获 `graph_capture_and_jit`** | `capture_mode=piecewise`、**`67` 个 Capture Buckets**（`[1..512]`）、`pad_strategy=pad_to_next_bucket`、`4` 个 `fusion_passes`（3 项启用）、`jit_inventory=160` | 完整保留 JIT 与融合清单，驱动 L4 replay/eager 开销判定 |
| **边界披露 `extraction_disclosures`** | **`6` 条** `hsim.execution_disclosure.v1` 结构化条目 | 诚实标注动态路由、热降频、拥塞等静态不可见边界 |

### 5.2 端到端物理精度与多卡机制验证汇总（Round 8–12）

| 验证维度 | 入口与用例 | 实测关键指标 | 验收判定 |
| :--- | :--- | :--- | :--- |
| **8-GPU 多流 MoE 锁步重叠** | `lockstep_layer.run_multistream_moe_layer_lockstep()`；Round 12 **B3**、`test_multigpu_high_conc_accuracy.py` | 三流 EP8（`['comm', 'alt_shared', 'main']`）：`rc=0`、`total_cycles=6817`、`concurrent_overlap_cycles=1781`、`ev_timeouts=0`（5 域 `REGION` 发射）；<br>另 Round 10 四流冒烟测试（含 `kv_xfer`）：`total_cycles=20745`、`concurrent_overlap_cycles=11942`、`ev_timeouts=0` | **PASS**（真实 C++ 同钟资源争用与重叠，无死锁） |
| **真实 WG Occupancy 敏感性** | `resolve_kernel_geometry_attrs()` / `format_wg_line()`；`test_multigpu_high_conc_accuracy.py`（160 WGs） | 高驻留配置（`vgprs=64 sgprs=32 lds=16384`，理论 `8.0 waves/CU`）：**`2646` cycles**；<br>低驻留配置（`vgprs=224 sgprs=96 lds=65536`，理论 `2.0 waves/CU`）：**`3184` cycles** | **PASS**（单调性完全符合硬件物理约束） |
| **`512→513` Capture Bucket 阶跃** | `test_multigpu_high_conc_accuracy.py::test_01`（真实 67 bucket `[1..512]`） | `batch_tokens=32, 512` 走 `full_graph`（`replay_launch_overhead_cyc=800`）；<br>`batch_tokens=513, 1024, 4096` 触发 `graph_bucket_overflow=True` 转 `eager`（`eager_fallback_launch_overhead_cyc=6000`），`dispatch_ms` 呈现精确阶跃；缺失 spec 时触发 `l4.graph_capture_default_fallback` | **PASS**（精确按 bucket 边界切换 launch 开销） |
| **`persistent_tile` / `persistent_ticket` Straggler 缓解** | `test_multigpu_high_conc_accuracy.py::test_03`（EP8 偏斜路由） | `wave_quantized` 基准：`skew=1.45`（`64.232 ms`）；<br>`persistent_tile`：**`skew=1.2925`**（`64.065 ms`）；<br>`persistent_ticket`：**`skew=1.2475`**；均正确发射 `l4.moe_persistent_straggler_mitigation` 披露 | **PASS**（有界动态负载均衡收敛，透明披露） |
| **多 GPU NUNA 4-IOD vs 2-IOD 传播修复** | `e5a74c4`、`test_io_modeling_studio.py` | 修复 `FabricFeedbackBackend::advance()` 在 `xgmi_en` 分支漏加 `nuna_total_pen` 问题；回归套件 **`23/23 OK`**（含 `nuna_4iod_vs_2iod_dispersion`） | **PASS**（`check-golden` 7/7 同步保持零变化） |
| **vLLM 与 CUDA `sm_90`/`sm_100` 跨生态契约** | `0299174`、`2bbe65c`；`test_vllm_and_cuda_catalog_v2.py` | **5/5 OK**：验证 `VllmAdapter`（`CompilationConfig`、Triton MoE JSON、`deepep_low_latency`）与 `CudaBackendAdapter`（`sm_90` Hopper / `sm_100` Blackwell、`cuobjdump`/`nvdisasm` SASS→HTR 翻译）；确认 `safe_catalog_unpack.py` 完整保留 `gpu_backend`、`gpu_backend_spec` 以及 `co/*.htr` / `co/*.htrb` | **PASS**（`include_builtin=False` 纯净加载通过） |
| **高并发 `C=4096` EP8 DES 验证** | `test_multigpu_high_conc_accuracy.py::test_06` | `peak_rss_mb=36.4–36.5 MB`（`< 2048 MB`）、`max_active_seqs=4096`、`graph_replay_steps=3`、`eager_fallback_steps=1177`、`ttft_p50_ms=78.69`、`itl_mean_ms=10292.63`、`out_tok_s_gpu=33.21`、`moe_straggler_skew=1.1072` | **PASS**（有界内存，指标完整有效） |

### 5.3 后续真机锚定工作项

离线镜像提取与全栈 L1–L4 绑定闭环已完成（Round 3–12 全量回归 `make test-all && make check-order` 100% PASS）。剩余仅取决于真机硬件环境的校准项保持诚实披露（不以合成估算替代实测）：

1. 按 `docs/IO_CALIBRATION_RUNBOOK.md` B1–B7 在目标 MI300X/MI355X 节点采集真实带宽/RTT/原子/SHARP 数值并写入 `calibration_io.json`；
2. 采集真实 `rocprofv3` 动态 VA 轨迹以替换 Paged KV / MoE Gather 的代表性 `ADDRTABLE`；
3. 在具备 CUDA GPU 与真实 vLLM 容器镜像的环境上完成端到端实测对比（当前已完成离线 `sm_90`/`sm_100` 合成与契约验收）。

