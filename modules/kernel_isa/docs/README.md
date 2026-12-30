# Layer 2 (`kernel_isa`) 设计与使用指南

## 1. 模块职责与边界

`modules/kernel_isa` 负责 **AMDGPU 二进制（`.co` / HSACO）与指令级抽取、单算子成本建模（`OperatorOracle`）、8 卡跨层锁步（Stage 4e Lockstep）以及单节点 xGMI3 / 多节点 xGMI3+RDMA 集合通信建模**。

- **负责**：
  - 离线 `.co` 收集、架构识别与解码审计（`co_collector.py` → `assets/kernel_manifest.json`）；
  - `.co` 反汇编、多分支 CFG、动态地址注入与 HTR v2 生成（`isa_extractor.py`、`trace_gen.py`）；
  - 提取期确定性 **Kernel Lock（`kernel_lock.py` → `01b_kernel_lock.json`）**：消费镜像内 CPU 实录的 `dispatch_tables.json`、`golden_dispatch.json` 与 `kernel_store.json`，按 `(op_name, phase, m_bucket)` 锁定有序 `.co` 序列与设备内核符号（默认 fail-fast，`--allow-unlocked` 仅用于开发并产生 `critical` 披露）；
  - 算子几何与同步结构推导（`execution_binding.py`）、离线 Image Catalog v2 / KernelStore（`kernel_store.py`）、容器内全执行路径 ISA 采集（`isa_path_pack.py`）；
  - 双模式 `OperatorOracle`（`cycle_oracle.py` / `fast_oracle.py`）与跨进程 SQLite WAL 持久缓存（`persistent_cache.py`）；
  - Stage 4e 连续 N-GPU 跨层锁步执行（`lockstep_layer.py`）与硬件计时通信时间轴（`comm_timeline.py`）；
  - L2-io 集合规划与网络评测（`src/l2_io/`、`io_cli.py`）及 Scale-Up IO Co-Sim Studio（`io_modeling_studio.py`）；
  - 算子供给链后端解析（`op_catalog.py`：ATOM / TileLang / hipBLASLt / FlashAttention-ROCm / Triton-AMD / PyTorch）。
- **不负责**：GPU 微架构流水线内部逻辑（委托 Layer 1 `microarch`）、框架启动解析与连续批处理调度（Layer 3 / Layer 4）。

---

## 2. 目录结构

```text
modules/kernel_isa/
├── src/
│   ├── gpu_registry.py              # GPU_REGISTRY、manifest 覆写、MoE CTA 几何与资产路径解析
│   ├── isa_extractor.py             # .co ELF/CFG 反汇编、rocprofv3/ATT 采集与 HTR v2 emit_htr()
│   ├── co_collector.py              # 离线 .co 扫描/分类/审核与 kernel_manifest.json 生成
│   ├── trace_gen.py                 # 汇编/参数化 .htr 轨迹生成器
│   ├── cycle_oracle.py              # KernelSimCache（cycle 模式 OperatorOracle）
│   ├── fast_oracle.py               # CalibratedAnalyticCache（fast 模式 OperatorOracle）
│   ├── persistent_cache.py          # SQLite WAL 跨进程内容寻址持久缓存（HSIM_PERSISTENT_CACHE_DIR）
│   ├── op_catalog.py                # ATOM / TileLang / ROCm 底层库算子目录与后端解析
│   ├── operator_engine.py           # create_operator_oracle 工厂与算子评测套件
│   ├── layer_probe.py               # 面向 Web UI 的 L2/L1 诊断探针（只读消费 KernelLockTable）
│   ├── resource_planner.py          # CPU/RAM 感知的并发 worker 与 OMP 线程规划器
│   ├── kernel_lock.py               # Stage 1b 提取期确定性 Kernel Lock 解析器与 Golden 核验
│   ├── kernel_store.py              # Image Catalog v2 存储与 O(1) 几何/访存模式索引
│   ├── isa_path_pack.py             # 零 GPU 容器内全执行路径 ISA 采集打包器
│   ├── execution_binding.py         # 后端/同步结构/启动几何推导与绑定契约校验
│   ├── lockstep_layer.py            # Stage 4e N-GPU 连续跨层真实 .co 锁步与多流 MoE 锁步
│   ├── comm_timeline.py             # 统一通信阻塞/排队时间轴与 Perfetto 导出
│   ├── io_oracle_mixin.py           # L2-io / Co-Sim / DI 混入层与跨线程超时传播
│   ├── cfg_inspector.py             # .co CFG 控制流图提取（含 HSACO kernarg_metadata）
│   ├── hsaco_meta.py                # 纯 Python ELF64 NT_AMDGPU_METADATA 解析器
│   ├── comm_ir.py                   # 通信 IR 标注层
│   ├── comm_htr_builder.py          # 多 rank 指令级通信 .htr / routing_plan / fabric_routes 构建
│   ├── io_image_extractor.py        # 统一镜像提取（M0 盘点、FlyDSL、MORI DWARF 锚点）
│   ├── io_calibration_interfaces.py # VA CSV 拟合、ATT 解析、B1–B7 Schema、扩展桩与 ASTRA-sim 导出
│   ├── io_modeling_studio.py        # Scale-Up IO Co-Sim Studio（analytic|microarch 双引擎）
│   └── l2_io/                       # collectives.py, engine.py
├── config/
│   ├── io_image_ground_truth.json   # 统一离线 ground-truth 缓存
│   └── io_validation_and_dse.json   # tools/io_suite.py 生成的验证与 DSE 结果
├── assets/                          # real_aiter_co/, isa_kernels/, kernel_manifest.json,
│                                    # operator_catalog.json, sample_rocprofv3/
├── cli.py                           # 独立算子评测 CLI
├── io_cli.py                        # 独立 L2-io 集合与网络评测 CLI
├── analyzer.py                      # 算子分布与 cycle vs fast MAPE 对比
└── tests/                           # test_kernel_isa.py, test_kernel_store.py, test_lockstep_layer.py,
                                     # test_io_modeling_studio.py, test_image_catalog_v2_p0.py 等
```

---

## 3. 核心机制

### 3.1 双模式 `OperatorOracle` 与持久缓存

| 维度 | `cycle` 模式（`KernelSimCache`） | `fast` 模式（`CalibratedAnalyticCache`） |
| :--- | :--- | :--- |
| **执行机理** | 真实 `.co` 反汇编（`emit_htr()` 输出 `HEADER schema_ver=2`），两点差分（`L1=2, L2=4`）分离序言/尾声与单次迭代斜率，经 `MicroarchServerPool` 批量下发 Layer 1 | 第一性原理 Roofline（MI300X/MI325X/MI350X/MI355X）、主循环占空比、Little's Law MLP 与 CMOS DVFS（零依赖 Layer 1） |
| **缓存与超时** | 进程内缓存 + 可选 SQLite WAL `PersistentSimCache`（`HSIM_PERSISTENT_CACHE_DIR`）；`SimulationTimeoutError`（7200s）直接快速失败抛出，绝不写入负缓存 | 支持 `HSIM_CUSTOM_HW_JSON` 自定义硬件参数覆写 |
| **集合通信** | 合成 8-GPU xGMI3 `.htr` 下发 Layer 1，多节点叠加 RDMA 阶段 | 区分单节点 xGMI3 与多节点分层 xGMI3+RDMA；提供 `run_system_comm()` 桥接至 L2-io |

- **`contracts.OperatorOracle` 协议**：`run_real_co`、`run_mla_stage1_stage2_persistent`、`run_glue_stream`、`run_operator`、`run_xgmi_comm`（输出落盘契约 `KernelCostReport` / `OperatorCostRecord`）。

### 3.2 执行绑定、统一访存归属与多流全锁步执行（`lockstep_layer.py`）

- **`ptr_taint.py` & `unified_attribution.py` & `unified_mem_probe/`**：四级正交访存归属（T1 `libfake_hip.so` + `probe_unified_py.py` 0-GPU 动态 VA/调用栈 → T2 DWARF → T3 HSACO kernarg 污点 → T4 结构语义回退），对 Compute 与 Comm `.co` 统一标注 7 类 `mem_class` 与正交 `pte_mtype`。
- **`execution_binding.py`**：
  - `resolve_launch_geometry()` 遵循优先级 `exact_arch_co > exact_arch_tuning > grid_lambda_ast > extrapolated_arch_tuning > model_default`；
  - `classify_sync_structure()` 从 CFG 识别同步模式；`validate_binding_contract()` 在严格模式下校验 `comm_ir` / VA / 守恒契约；`build_layer_op_plan_from_execution_graph()` 统一覆盖 `dense` / `moe` / `tail` / `mtp`。
- **`lockstep_layer.py`**：
  - **7 区静态张量场（Static Tensor Arena）**：`WEIGHT_BASE` / `ACT_CHAIN_BASE` / `KV_POOL_BASE` / `MOE_WEIGHT_BASE` / `META_SCALE_BASE` / `SYMM_HEAP_BASE` / `FLAG_BASE` 物理隔离，其中因果同步标志 (`causal_flag_stage_off`) 位于 `FLAG_BASE + 0x04000000` 上半区，与真实 `.co` 非信号 `symm_flag` 访问 (`grp=4`) 严格不重叠；Paged KV Cache 按 `batch_tokens * kv_len * kv_bytes_per_tok_per_layer` 展开。
  - **双精度档位（`--lockstep-precision exhaustive|standard`）**：
    - `exhaustive`（`cycle` 模式默认最高档位）：`full_grid=True`，完整真实 CTA 网格、完整 K/KV 循环迭代（上限 256，`k_tile_scale=1.0`, `cta_scale=1.0`）与零通信负载采样。
    - `standard`（快速档位）：每 rank 计算 CTA 上限 `max(64, xcds * 8)`、最高 8 次稳态 K/KV 迭代采样，并在 `_extract_full_step_profile_from_report()` 中通过 `.co` 循环体权重 `loop_body_frac`（剥离 launch 与序言/尾声）+ 304/256-CU 波次量化与 HBM 填充争用精确还原。
  - **多流真并发与单真源步长提取**：MoE 层将共享专家放入 `alt_shared` 流，与 `comm` 流上的 MoRI EP 通信及 `main` 流上的路由 MoE 真正并发执行，在 `torch_add_` 节点通过事件汇合，并由 `eval_full_lockstep_step()` / `extract_full_lockstep_step_timing()` 直接向 Layer 4 提供完整步长与 7 类 `mem_class_telemetry`。
  - **跨线程超时快速失败与持久化缓存**：`io_oracle_mixin.py` 将 `SimulationTimeoutError` 传播给所有等待线程并绕过负缓存；`PersistentSimCache` 在 `_init_lock` 下串行初始化 SQLite WAL，避免多线程冷启动建库竞态。
  - `comm_timeline.py` 基于真实 C++ 硬件计时 counter 构建逐卡相位与 Perfetto 时间线。

### 3.3 L2-io 集合通信与网络引擎（`src/l2_io/`）

- **支持算法**：
  - AllReduce：`oneshot`、`twoshot`、`ring`、`tree`、`rhd`、`hierarchical`（多节点跨节点部分采用逐步 RHD，非 2 的幂回退 ring step）；
  - AllToAll：`direct`、`hierarchical`（含 topk 去重 gamma）；
  - AllGather / ReduceScatter：`ring`；Broadcast：`tree`；SendRecv / Barrier / PD KV 分块传输。
- **多目标 `autotune`**：多节点 AllReduce 候选集合为 `hierarchical` / `rhd` / `ring`；支持 `objective="latency|throughput|tail|energy|balanced"`、`autotune_fidelity="flow|packet|shortlist_packet"`、`autotune_topk`、三维 Pareto 前沿与持久化缓存。
- **网络能力**：multi-rail RDMA 条带化、链路故障绕行（`set_link_failures`）、`backend=python|cpp|auto`、`dcqcn`、`coherence`。

### 3.4 算子供给链、KernelStore 与镜像全路径提取

- **`op_catalog.py`**：支持 SGLang-ATOM 插件（`register_atom_plugin()`）、TileLang（Wave64 / LDS swizzle）、`hipblaslt` / `flash_attn_rocm` / `triton_amd` / `pytorch` 逐级兜底链，覆盖 `activation`、`norm`、`rope`、`kv_cache`、`quant`、`dequant`、`dsa_indexer`、`sampling`、`moe_align`、`moe_permute`、`embedding`。
- **`kernel_store.py`**：离线 Tier-1/Tier-2 Image Catalog v2 存储，O(1) Shape-Aware 选核并输出 `exact_co` / `approx_tile_co` / `index_only` / `missing_co` 审计。
- **`isa_path_pack.py`**：在容器内零 GPU 从 `asset_co`、`aiter_so`、`sgl_kernel_so`、`triton_aot`、`hipcc_mori`、`torch_aten`（libtorch CCOB zstd）、`hipblaslt` 与 `rocblas` 提取执行路径上全部算子的设备 ELF 与单 wave `.htr`。

### 3.5 Scale-Up IO Studio、HSACO/DWARF 与真机标定接口

- `hsaco_meta.py` / `comm_ir.py` / `io_image_extractor.py`：抽取 `NT_AMDGPU_METADATA`、FlyDSL MI355X EP8 调优表、真实 `all_reduce.co` 与 MORI EPv2 `-g` DWARF 内联锚点，缓存至 `config/io_image_ground_truth.json`。
- `comm_htr_builder.py` / `io_modeling_studio.py`：支持 `custom_allreduce_1stage/2stage`、`mori_ep_staged`、`deepep_intranode`、`aiter_megamoe_fused`、`mixed_kv_interference`、`sdma_4stage_bench`、`dual_batch_overlap`、`nuna_b1_bench`；提供 `analytic|microarch` 双引擎、10 项真实 C++ 验证及 Perfetto / ASTRA-sim 3.0 导出。
- `io_calibration_interfaces.py`：VA CSV 拟合、ATT `code.json` 解析、B1–B7 模板校验、`GdaNicTransportStub` 与 `CpuProxyEventSourceStub`。

---

## 4. CLI 使用与验证

```bash
# 1. 算子评测（fast / cycle / 对比）
python3 -m modules.kernel_isa.cli --mode fast --gpu mi300x --out runs/ki_fast.json --analyze
python3 -m modules.kernel_isa.cli --mode cycle --microarch-mode fast --gpu mi300x --threads 4 --compare-modes --report-md runs/ki_compare.md
python3 -m modules.kernel_isa.cli --mode fast --gpu mi355x --suite extended --operator-backend tilelang
python3 -m modules.kernel_isa.cli --list-operators
python3 -m modules.kernel_isa.cli --list-backends

# 2. L2-io 集合与网络评测（支持多目标 autotune 与 C++ packet 引擎）
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8 --collective allreduce --bytes 16M --algo twoshot
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --nics-per-gpu 4 \
  --collective alltoall --bytes 4M --topk 8 --fidelity packet --backend cpp --dcqcn
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 \
  --collective allreduce --bytes 16M --autotune --objective energy \
  --autotune-fidelity shortlist_packet --autotune-topk 3 --autotune-cache runs/autotune_cache.json

# 3. 离线 .co 扫描与反汇编
python3 modules/kernel_isa/src/co_collector.py --scan-dir modules/kernel_isa/assets/real_aiter_co --out modules/kernel_isa/assets/kernel_manifest.json
python3 modules/kernel_isa/src/isa_extractor.py --from-co modules/kernel_isa/assets/real_aiter_co/fp8gemm_bf16_blockscale_BpreShuffle_128x128.co --cfg --primary-loop-only --ctas 16 --waves 4 --loop-iters 2 --out /tmp/gemm_sample.htr

# 4. IO Modeling Studio、镜像 ground-truth 与统一验证套件
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine microarch
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine microarch
python3 modules/kernel_isa/src/io_image_extractor.py --extract-from-image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915
python3 tools/io_suite.py all

# 5. 标定工具 CLI（详细流程见 docs/ARCHITECTURE.md）
python3 tools/calibrate_io.py --scaleup-template --arch mi355x
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_coalesced.csv
python3 tools/calibrate_io.py --parse-att modules/kernel_isa/assets/sample_rocprofv3/real_rcv_att/code.json

# 6. 单元测试
make test-kernel
python3 -m unittest modules/kernel_isa/tests/test_lockstep_layer.py
```

---

## 5. Code Review 检查清单

1. **双模式协议一致**：新增算子方法同步更新 `contracts/oracle.py`、`cycle_oracle.py` 与 `fast_oracle.py`。
2. **单调性与缓存键完整性**：`cycle_oracle.py` 与 `fast_oracle.py` 随 `ctas`/`loop_iters` 单调非减；缓存键必须含 `fidelity` 与 `no_cal`，且绝不缓存超时错误。
3. **资产路径自包含**：统一经 `gpu_registry.resolve_co_path()` / `default_manifest_path()` 解析。

系统总体架构与真机标定说明见 [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)。

---

## 深度实现解析：L2 算子绑定、`.co` 反汇编剖析、CFG + Comm-IR 与访存模式提取（整合自 Full-Cycle 深度文档）

L2（`modules/kernel_isa/src/`）是 HeteroSim 连接上层框架/模型图（L4/L3）与底层周期级微架构引擎（L1 `heterosim_cpu`）的“语义翻译与契约门禁层”。其核心职责是从真实预编译 AMDGPU HSACO `.co` 二进制中还原硬件寄存器/LDS 占用、基本块控制流（CFG）、通信原语（Comm-IR）与访存模式，在不重写计算指令的前提下生成严格受契约校验的 `.htr` / `.htrb` 迹，并通过单飞去重与跨进程缓存控制仿真成本。

### 4.1 几何优先级、安全 AST 求值与 `.co` ELF 元数据剖析

**输入**：真实 AMDGPU `.co` 二进制路径、`image_catalog` 中的调优表/几何条目、L4 启动参数字典 `vars_map`（如 `M`/`N`/`K`/`tile_m`/`tile_n`/`split_k`）、目标架构 `arch`（`gfx942` 或 `gfx950`）。

**内部实现**：

1. **5 级几何解析优先级（`modules/kernel_isa/src/execution_binding.py:42-48`）**

   `GEOMETRY_PRECEDENCE` 严格定义了启动几何的溯源等级，并在 `resolve_launch_geometry()`（`execution_binding.py:926-1010`）中将 `blockDim`（`block_provenance`）与 `gridDim`（`grid_provenance`）解耦——编译后的 `.co` ELF **只包含 `blockDim`（如 `reqd_workgroup_size`/`max_flat_workgroup_size`），绝不包含 `gridDim`（`ctas_per_gpu`）**：

   | 优先级 | `GEOMETRY_PRECEDENCE` 标签 | 典型数据来源 | 可决定的维度 | 溯源可信度 |
   |---:|---|---|---|---|
   | 1 | `exact_arch_co` | 目标架构匹配的 `.co` ELF `.note` 属性 | `waves_per_cta`（`blockDim`） | 最高（编译器固化） |
   | 2 | `exact_arch_tuning` | 镜像调优表同架构行（`gpu_arch == arch`） | `ctas_per_gpu`（`gridDim`）、可选 `waves_per_cta` | 高（镜像实测/调优） |
   | 3 | `grid_lambda_ast` | 由启动表达式提取的 JSON AST（经安全求值器） | `(grid_x, grid_y, grid_z)` | 高（参数化精确公式） |
   | 4 | `extrapolated_arch_tuning` | 缺架构标签或跨架构调优表行 | `ctas_per_gpu`（`gridDim`） | 中（外推，需披露） |
   | 5 | `model_default` | `fallback_ctas` / `fallback_waves` | 全部缺失维度 | 低（兜底） |

2. **安全 AST 网格求值 `eval_grid_expr_ast()`（`execution_binding.py:1671-1752`）**

   为彻底消除对镜像中 Python `lambda` 表达式执行 `eval()` / `exec()` 的代码注入风险，L2 采用纯白名单递归求值器将 AST 字典归约为 3D 整数网格 `(grid_x, grid_y, grid_z)`：

   ```text
   function eval_grid_expr_ast(expr_ast: dict, vars_map: dict[str, int]) -> (int, int, int):
       kind = lower(expr_ast.kind or expr_ast.op)
       match kind:
           case "const":
               if value is list/tuple of len 1..3: pad to 3 dims with 1; return max(1, dim)
               else: return (max(1, strict_int(value)), 1, 1)
           case "cdiv_1d":
               n = eval_scalar(expr_ast.n or lookup(N, n, M, m))
               t = eval_scalar(expr_ast.tile | tile_n | tile_m | block_size)   # t > 0
               return (max(1, ceil_div(n, t)), 1, 1)
           case "cdiv_2d":
               m, n = eval_scalar(m), eval_scalar(n)
               tm, tn = eval_scalar(tile_m | block_m), eval_scalar(tile_n | block_n)
               gz = eval_scalar(split_k) if present else vars_map.get("split_k", 1)
               return (max(1, ceil_div(m, tm)), max(1, ceil_div(n, tn)), max(1, gz))
           case "cdiv_3d":
               return (ceil_div(m, tm), ceil_div(n, tn), ceil_div(k, tk))   # each >= 1
           case "tuple" | "grid_3d":
               return 1..3 dims padded with 1 (each >= 1)
           case _:
               return (max(1, eval_scalar(expr_ast)), 1, 1)

   # _eval_scalar_ast 白名单: const, var, add, sub, mul, cdiv, min, max (拒绝 bool 与任意字符串)
   ```

3. **零依赖 ELF64 HSACO `.note` 解析（`modules/kernel_isa/src/hsaco_meta.py:392-523`）**

   `parse_hsaco_metadata()` 不依赖 `llvm-readobj` 或 GPU 驱动，直接按小端 ELF64 节表扫描：
   - 检测 `.debug_*` 节以标记 `has_dwarf`（存在 `.debug_info` 或 `.debug_line` 为 `True`）；
   - 扫描 `SHT_NOTE`（类型 `7`）或 `.note` 节，匹配 `name == "AMDGPU"` 且 `ntype == NT_AMDGPU_METADATA (32)`；
   - 通过内置纯 Python MessagePack 解码器 `_unpack_msgpack()`（`hsaco_meta.py:216-331`）读取 `amdhsa.kernels[]`，提取：
     - 寄存器与存储：`.vgpr_count`、`.sgpr_count`、`.agpr_count`、`.group_segment_fixed_size`（`lds_bytes`）、`.private_segment_fixed_size`（`private_bytes`，栈溢出处方指标）、`.wavefront_size`、`.max_flat_workgroup_size`、`.kernarg_segment_size`；
     - 参数角色与指针形态：过滤 `hidden_*` 与 `pad` 参数，经 `_classify_kernarg_role()` 归入 `flag_region`/`ring_buffer`/`peer_ptr_table`/`symmetric_heap`/`local_buffer`/`scalar`，并由 `_infer_ptr_form_from_args()` 判定 `flat_va_arith`、`pointer_table` 或 `srd_buffer_desc`。

4. **理论驻留波数 `theoretical_waves_per_cu()`（`hsaco_meta.py:67-149`）**

   硬件上限字典 `_ARCH_OCCUPANCY_LIMITS`（`hsaco_meta.py:30-57`）与 L1 C++ `modules/microarch/src/hsim_model.h` 对齐：

   | 架构参数 | `gfx942`（CDNA3 / MI300X） | `gfx950`（CDNA4 / MI355X） | 对齐粒度 |
   |---|---:|---:|---:|
   | `lds_per_cu` | `65536` B（64 KiB） | `163840` B（160 KiB） | `512` B |
   | `vgpr_per_simd`（统一 VGPR+AGPR） | `512` | `512` | `8` 寄存器 |
   | `sgpr_per_simd` | `800` | `800` | `16` 寄存器 |
   | `barriers_per_cu` / `simds_per_cu` | `16` / `4` | `16` / `4` | — |
   | `max_waves_per_cu` / `max_waves_per_simd` | `32` / `8` | `32` / `8` | — |

   计算流程按 4 项资源独立求上界：`max_waves_by_lds`（`align_up(lds_bytes, 512)`）、`max_waves_by_vgpr`（`eff_vgpr = vgpr_count + agpr_count`，按 `8` 对齐）、`max_waves_by_sgpr`（按 `16` 对齐）和 `max_waves_by_wg_limit`（`16 * waves_per_wg`），取最小值后向下整除 `waves_per_wg` 得到活跃 Workgroup 数与 `theoretical_waves_per_cu`。平局时按确定性优先级 `lds -> vgpr -> sgpr -> wg_limit` 报告 `limiting_factor`。

5. **Kernarg 到固定 `WaveBinding` 槽位映射 `suggest_wave_binding_groups()`（`hsaco_meta.py:152-213`）**

   按关键字特异性顺序（同步标志 → 环形缓冲 → Host/RDMA → 量化缩放 → KV 池 → 对称堆 → 权重 → 默认激活）将每个非标量指针参数映射到固定 `grp=0..7`（对应 C++ `kMaxGrps=8`）：

   | 槽位 `grp` | 语义角色 | 典型 kernarg 命名特征 |
   |---:|---|---|
   | `0` | `weights` | `weight`, `w_ptr`, `w1`, `w2`, `gate_up`, `down_proj`, `preshuffle`, `wq/wk/wv/wo` |
   | `1` | `activations` | 其余全局指针缓冲（默认兜底槽位） |
   | `2` | `symm_heap` | `win`, `shmem`, `symm`, `heap`, `gpu_data`, `comm_buf`, `peer_ptr`, `ipc`, `allreduce`, `scratch` |
   | `3` | `kv_pool` | `kv_cache`, `k_cache`, `v_cache`, `kv_pool`, `block_table`, `page_table`, `slot_mapping`, `mla_kv` |
   | `4` | `scales` | `scale`, `zp`, `zero_point`, `smooth_scale`, `a_scale`, `b_scale`, `w_scale`, `q_scale` |
   | `5` | `ring_buffer` | `ring`, `fifo`, `queue`, `head`, `tail`, `mailbox`, `proxy` |
   | `6` | `host_or_rdma` | `host`, `pinned`, `rdma`, `nic`, `roce`, `staging`, `offload`, `pcie`, `mr` |
   | `7` | `sync_flags` | `sig`, `flag`, `barrier`, `sync`, `cnt`, `counter`, `semaphore`, `ticket`, `done` |

**输出**：`LaunchGeometry`（含独立 `block_provenance`/`grid_provenance`）、`hsaco_meta` 摘要字典（含 `private_bytes`、`agpr_count`、`limiting_factor`）与 `Dict[str, int]` 槽位映射表。

### 4.2 Infinity Fabric 原子能力与绑定契约校验

**输入**：生成的 HTR 文本行序列 `emitted_lines`、`va_bind` 窗口布局、可选 `comm_ir`、`template_policy`、`signal_anchor`、`arch`、`strict`。

**内部实现**：

1. **硬件原子校验 `atomic_if_supported(op, dtype, arch)`（`execution_binding.py:165-232`）**

   精确镜像 C++ `modules/microarch/src/hsim_model.h:473-482` 的 CDNA3/CDNA4 Infinity Fabric 硬件原子矩阵：

   | 数据类型 `dtype`（含别名规范化） | 硬件原生支持的 `op` | 不支持时的回退策略 `fallback` |
   |---|---|---|
   | `i32` / `i64`（`int32`/`u32`/`b32`/`uint64` 等） | `add`, `min`, `max`, `cas`, `swap`, `inc`, `dec`, `and`, `or`, `xor` | `software_cas_loop` |
   | `f32`（`fp32`/`float32`/`float`） | 仅 `add` | `software_cas_loop` |
   | `f16x2` / `bf16x2`（`half2`/`pk_f16`/`pk_bf16`） | 仅 `add` | `software_cas_loop` |
   | `f64`（`fp64`/`float64`/`double`） | `add`, `min`, `max` | `software_cas_loop` |
   | 其他（含标量 `f16`/`bf16`） | 无 | 标量 `f16`/`bf16` 为 `local_reduce_then_f32_add`，其余为 `software_cas_loop` |

2. **全量绑定契约门禁 `validate_binding_contract()`（`execution_binding.py:1239-1452`）**

   任何违规项都会写入 `violations[]`（并在 `strict=True` 时直接抛出 `BindingContractError` 阻止写出非法 HTR）：
   - `instruction_conservation`：检查 CFG 切分阶段 `dropped_branch_ops == 0`；
   - `peer_va_region`：验证所有带 `peer=<r>` 的 `LD`/`ST`/`ATOMIC` 低 40 位偏移均落入合法的 `symmetric_heap`/`flag_region` VA 窗口；
   - `signal_wait_pairing`：若存在 `wait=0x...`，必须至少存在一条 `signal=1` 的生产者原语；
   - `region_domain_consistency`：逐行解析 `REGION <base> <size> domain=<d> [gpu=<g>]`，要求 `size > 0`、`domain ∈ {"local","xgmi","rdma","host"}`；`< 4 KiB` 未对齐发出告警；同 GPU 作用域内**地址区间重叠但 `domain` 不同**直接判定为契约违规；
   - `sdma_src_explicit` + RDMA 默认 `vc=bulk` 检查：对 `SDMA` / `SDMA_BCST` 强制校验首个源地址 `sdma_src` 非零（防止漏算本地 HBM/L2 读带宽）；当 `SDMA` 目的地址落在 `domain=rdma` 区间、未带 `signal=` 却显式指定 `vc=lat` 覆写默认 `vc=bulk` 时记录告警；
   - `atomic_if_supported`：扫描 HTR 中的 `ATOMIC`/`SDMA_ATOMIC`（含 `op=`/`dtype=`）以及 `comm_ir.annotations[]` 中的 `(atomic_op, atomic_dtype)` 并逐条校验；
   - `comm_ir_unresolved_zero` & `comm_ir_addr_class`：确认 `unresolved_mem_ops == 0`，且 `peer`/`sync_var` 与 `buffer_id`（`symmetric_heap`/`ring_buffer`/`flag_region`，或 `quiet` 原语）一致；
   - `template_policy_consistent`：确保 `real_only`/`parametric_real_co` 模式下外部脚手架 `publish_inst_lines == gather_inst_lines == gap_bytes == 0`；
   - `causal_signal_placement`：`whole_binary=True` 且存在支配锚点时，验证 `TEMPLATE comm_r0_lead` 中 `ATOMIC signal=1` 之前确有真实非 `FENCE`/`WAITCNT` 指令。

**输出**：`BindingContract`（`ok`, `strict`, `checks`, `violations`, `warnings`, `atomic_checks`, `comm_ir_consumed`）。

### 4.3 反汇编剖析 → CFG → Comm-IR → 访存模式提取流水线

**输入**：真实 `.co` 二进制（可选附加 `rocprofv3` 目录/JSON/CSV/rocpd `.db` 及上层 `from_bundle` 元数据）。

**内部实现**：

```mermaid
flowchart LR
    CO[".co ELF 二进制"] --> META["hsaco_meta.py (ELF .note / DWARF)"]
    CO --> DEC["isa_extractor.py (原生二进制解码 / objdump 辅助)"]
    DEC --> IR["指令 IR + PC / SRD / cache mods"]
    IR --> CFG["cfg_inspector.py (_build_basic_blocks + 循环推导)"]
    META --> COMM["comm_ir.py (annotate_cfg_with_comm_ir)"]
    CFG --> COMM
    COMM --> ANN["CommIrAnnotation (vc / sdma_src / atomic_op / atomic_dtype)"]
    IR --> PAT["infer_memory_pattern_profile()"]
    PAT --> PROF["preshuffle / XOR swizzle / lds_width / gather(1..63) / KV布局"]
    PROF --> HTR["emit_htr() + format_addrtable_line()"]
    ANN --> VAL["validate_binding_contract()"]
    HTR --> VAL
```

关键阶段说明：

1. **解码层（`modules/kernel_isa/src/isa_extractor.py:1040-1235`）**
   - `parse_co_file()` 默认采用**纯二进制 GFX9/CDNA3/CDNA4 精确解码器**（`_gfx9_inst_kind_len()` + `decode_vop3p_mai_words()` 解码 640 物理寄存器索引与 `aux` 类型，支持 offload-bundle 解包与多 kernel ELF 符号切片），避免传统 `llvm-objdump --mcpu=gfx90a` 对 CDNA3/CDNA4 新指令产生反汇编失步；
   - `disassemble_co()`（`isa_extractor.py:1040-1049`）保留 `llvm-objdump -d --triple=amdgcn-amd-amdhsa --mcpu=gfx90a` 辅助接口供文本反汇编检查；
   - `parse_co_file_cached()`（`isa_extractor.py:2010`）对解码结果做进程内缓存。

2. **CFG 基本块与循环推导（`modules/kernel_isa/src/cfg_inspector.py:121-230, 1368-1450`）**
   - `_build_basic_blocks()` 在 `LABEL` 边界与终止符（`BR`/`CBR`/`EXIT`）处切分基本块，统计 8 类指令混合比（`MFMA`/`VMEM`/`LDS`/`ALU`/`SALU`/`SYNC`/`CTRL`/`OTHER`），并将 `CBR(mode='loop')` 的 `trip` 转为回边期望概率 `trip / (trip + 1)`；
   - `_refine_loops_and_semantics()` 与 `execution_binding.py` 中的 `normalize_nested_loop_cbrs()` 配合，对嵌套循环回边做去重与 `DEFAULT_MAX_NESTED_LOOP_ITERS = 8` 乘积上限钳制，防止 `4^6 = 4096x` 指令爆炸；
   - `find_barrier_spanning_prob_cbrs()`（`execution_binding.py:1145`）扫描严格跨越 `BARRIER` 的概率前向分支，强制统一（`prob=0.0`）以杜绝波级分叉引发的 WG 内死锁。

3. **Comm-IR 通信语义叠加层（`modules/kernel_isa/src/comm_ir.py:55-115, 290-680`）**
   - 在不改动计算指令操作码的前提下，为通信 kernel 的每条访存/同步指令附加 `CommIrAnnotation`（含 8 种原语：`put`/`put_signal`/`get`/`wait_until`/`fence`/`quiet`/`atomic_ret`/`local_mem`）；
   - 通过 `_decode_cache_and_scope()` 将 CDNA3/CDNA4 缓存控制位解码为 `(cache_policy, scope, mem_type)`：`sc1` → `("write_through", "system", "fine_grained")`、`sc0` → `("write_through", "agent", ...)`、`nt` → `("non_temporal", "agent", "uncached")`、默认 → `("write_back", "workgroup", "cached")`；
   - 自动将“小块（`<=24` 条指令）+ 回边 + `LD`/`ATOMIC` + 无 `MFMA`”的忙等轮询折叠为 `WAIT_UNTIL`，保留符号化 `sync_id`、`cmp`（`GE`/`EQ`）与 `epoch_enabled`；
   - **`vc`、`sdma_src`、`atomic_op`/`atomic_dtype` 标注**：`classify_comm_vc()`（`comm_ir.py:88-107`）将 `SDMA_ATOMIC`/`ATOMIC`/`WAIT_UNTIL`/`WAITCNT`/`FENCE`/`BARRIER` 以及 `put_signal`/`atomic_ret`/`wait_until`/`fence`/`quiet` 归为低延迟通道 `"lat"`，将 `domain="rdma"` 与 `transport="sdma"` 的批量 `put`/`get` 归为 `"bulk"`；非信号 SDMA 载荷显式填入符号化 `sdma_src`（如 `"local.activations_src"` 或 `"peer.<buf>_src"`）；`ATOMIC` 标注携带 `atomic_op` 与 `atomic_dtype="i32"` 供 `check_comm_ir_atomics()` 校验；
   - 遵循“未知不隐式本地化”原则：在通信 kernel 中缺 DWARF 且经 `srd=0` 发射的全局加载会被记录到 `unresolved_mem_ops[]`。

   `CommIrAnnotation` 关键审计字段与语义如下：

   | 字段 | 取值示例 / 枚举 | 作用 |
   |---|---|---|
   | `primitive` | `put` / `put_signal` / `get` / `wait_until` / `fence` / `quiet` / `atomic_ret` / `local_mem` | 对齐 rocSHMEM / MORI-CCO / ASTRA-sim 3.0 的通信原语语义 |
   | `buffer_id` / `addr_class` | `symmetric_heap`/`flag_region`/`ring_buffer`；`local`/`peer`/`sync_var`/`ring_data`/`unresolved` | 驱动 VA 窗口归属与 `validate_binding_contract()` 契约检查 |
   | `access_pattern` | `pointer_table` / `flat_va_arith` / `srd_buffer_desc` | 描述对等指针寻址形式（优先取自 `.note` kernarg 元数据） |
   | `cache_policy` / `scope` | `write_through` / `write_back` / `non_temporal`；`workgroup` / `agent` / `system` | 区分是否触发 ~6 μs 设备级 L2 脏行回写 |
   | `vc` | `lat` / `bulk` | 映射到 L1 QoS 虚拟通道 `vc0`（低延迟信号）与 `vc1`（批量数据） |
   | `sdma_src` | `"local.activations_src"` / `"peer.<buf>_src"` / `""` | 为 SDMA 读端提供源缓冲归属，避免遗漏本地 HBM 争用 |
   | `atomic_op` / `atomic_dtype` | `"add"` / `"inc"`；`"i32"` | 供 `check_comm_ir_atomics()` 调用 `atomic_if_supported()` 校验 |
   | `provenance` / `confidence` | `dwarf_inline` / `hsaco_kernarg_meta` / `mlir_rocdl` / `isa_pattern`；`high`/`medium`/`low` | 诚实标识标注来源可信度，支撑 G0–G3 披露 |

   同时，`resolve_template_payload_policy()`（`execution_binding.py:1817-2009`）依据 `comm_ir` 实测对等字节与动态循环倍增系数决定通信模板脚手架裁剪策略：

   | `mode` | 触发条件 | 外部脚手架 `publish`/`gather`/`gap_bytes` | 口径一致性 |
   |---|---|---|---|
   | `parametric_real_co` | `policy="parametric_real_co"` 且存在真实 `.co` peer `LD`/`ST` | 全为 `0`（原位按 `peer_scale_factor` 缩放真实 ops） | **一致**（`basis_mismatch=False`） |
   | `real_only` | `comm_ir_gap` 且 `real_peer_bytes >= payload` | 全为 `0` | 静态口径提示 `basis_mismatch=True` |
   | `supplement` | `comm_ir_gap` 且 `0 < real_peer_bytes < payload` | 仅插入差额 `gap_bytes` 对应行 | 静态口径提示 `basis_mismatch=True` |
   | `template_only` | 无可用 `.co` peer 事实或 `policy="legacy"` | 保留完整旧版模板脚手架 | 兜底模式 |

4. **访存模式画像与 `ADDRTABLE` 输出（`isa_extractor.py:2076-2520`）**
   - `infer_memory_pattern_profile()` 综合算子名、反汇编文本与 `source_hints`（标记 `confidence` 为 `"source_verified"` 或 `"disasm_heuristic"`），通过寄存器污点追踪（`tainted_vgprs`）与常量步长追踪（`stride_tainted`，识别 `lshl`/`mul`）推断：
     - **`weight_preshuffle`**：检测 `preshuffle`/`bpreshuffle`/`n_16_k_32` 等权重重排特征（重排后全局加载倾向 `coalesced`）；
     - **`lds_xor_swizzle`**：检测 `v_xor_b32`/`s_xor_b32`/`swizzle_byte_offset`/`ds_xor`（开启 XOR swizzle 后 LDS 模式规整为 `coalesced`，显式 `unswizzled` 则为 `strided`）；
     - **`lds_width`**：按 `r128`（`ds_read_b128`/`ds_read2_b64`）> `w128`（`ds_write_b128`/`ds_write2_b64`）> `b64` > `b32` 推导 LDS 访存宽度；
     - **依赖加载与 `gather(K)` 钳制**：若全局加载地址 VGPR 命中 `tainted_vgprs`（间接寻址），或命中 MoE `permute`/`fmoe`/`ep_dispatch`、`paged_5d_kv`、`mla_compressed_kv`，则输出 `gather(K)`，并经 `_clamp_gather_k()` 严格钳制在 **`[1, 63]`**（与 C++ `hsim_trace.h:71` 对齐）；MLA 默认 `K=8`，其余默认 `K=16`；
     - **KV 布局分类**：区分 `mla_compressed_kv`（MLA 吸收/压缩 KV）与 `paged_5d_kv`（Paged Attention 5D 块表）；
   - `format_addrtable_line(pc, addrs, peer=None)`（`isa_extractor.py:2140-2150`）输出标准 HTR 行：
     `ADDRTABLE pc=0x<u32> [peer=<gpu>] 0x<addr0> 0x<addr1> ...`（匹配 `hsim_trace.h:790-820`）。

**输出**：`cfg` JSON（含基本块/边/循环元数据）、`comm_ir` JSON（`hsim.comm_ir.v1`）、访存模式字典（与 `image_catalog v2` `memory_patterns.entries[]` 同构）与带 `pattern=`/`ADDRTABLE` 的 `.htr` 迹。

### 4.4 `CycleOracle`（`KernelSimCache`）与跨进程 `PersistentSimCache`

**输入**：单条或批量 `.htr` 评估请求（`arch`, `htr_path`, `cache_key`, `fabric_topology`, `cache_htrb`）、二进制路径与校准文件签名。

**内部实现**：

1. **`KernelSimCache` 执行与批处理（`modules/kernel_isa/src/cycle_oracle.py:103-645`）**
   - **`run_htr()`（`cycle_oracle.py:456-507`）**：按 `cache_key` 经 `_singleflight_eval()` 做并发单飞去重（持有 `threading.Event`，避免多线程重复调用 L1）；单卡走 `_sim_sem`，多卡 `-8g` 走 `_comm_sim_sem`；自动为 `>= 262144` B 且位于 `tmp_dir` 之外的 `.htr` 触发 `.htrb` v2 编译缓存（可通过 `HSIM_DISABLE_HTRB=1` 关闭）。单算子仿真超时由 `DEFAULT_OPERATOR_SIM_TIMEOUT_S = 7200` 强约束：超时抛出 `SimulationTimeoutError`，经 `io_oracle_mixin.py` 的 `_io_inflight_errors` 立即传播给等待线程，**绕过 `_lockstep_neg_cache` 且绝不写入持久缓存**，由 `server.ts` 映射为 HTTP 504。
   - **`eval_htr_batch()`（`cycle_oracle.py:509-645`）**：依次查询 ① 进程内 `self.cache` → ② 跨进程 `PersistentSimCache`（命名空间 `"cycle_htr"`）→ ③ **批内 `pending_by_key` 去重合并**（多个重复槽位共享同一待发命令并记录 `indices[]`）→ 将全部唯一未命中命令打包为**单次** `runner.run_microarch_batch()` NDJSON RPC（不可用时自动退化为逐条 `run_microarch_cmd()`），结果写回所有对应输出槽位、内存缓存与持久化缓存：

   ```text
   function KernelSimCache.eval_htr_batch(jobs):
       results = [None] * len(jobs); pending_by_key = {}; pending_slots = []
       for idx, job in enumerate(jobs):
           key = normalize_with_fabric_topo_tag(job.cache_key, use_topo)
           if key in self.cache:
               results[idx] = self.cache[key]; cache_hits += 1; continue
           if pc.enabled and (hit := pc.get("cycle_htr", build_key_parts(key))) is not None:
               self.cache[key] = hit; results[idx] = hit; cache_hits += 1; continue
           if key in pending_by_key:                   # 批内去重: 合并重复槽位
               pending_slots[pending_by_key[key]].indices.append(idx); cache_hits += 1; continue
           pending_by_key[key] = len(pending_slots)
           pending_slots.append(([idx], build_htr_cmd(job), key, pc_key_parts))
       if pending_slots:
           procs = run_microarch_batch([s.cmd for s in pending_slots])  # 单次 NDJSON batch RPC
           for slot, proc in zip(pending_slots, procs):
               res = _parse_sim_output(proc.stdout)
               for out_idx in slot.indices: results[out_idx] = res    # 回填全部重复槽位
               self.cache[slot.key] = res; pc.put("cycle_htr", slot.pc_key_parts, res)
       return results
   ```
   - **两点有限差分**：`_run_co_wave()` 对超过精确小整数上限的 `loop_iters` 使用 `(l1, l2) = (2, 4)`（`strict_layer_trace` 下为 `(4, 8)`）做两点有限差分，遇到非单调结果自动重试更暖配对 `(3, 6)` 或 `(6, 12)`。
   - **二进制 `.htrb` 内容哈希缓存 `get_or_compile_htrb()`（`modules/microarch/python/htrb_codec.py:67-116`）**：以 `"htrb_schema:<ver>\0" + raw_htr_bytes` 计算 SHA-256（当前默认 `HTRB_SCHEMA_VER = 2`，64 B 头 + 64 B 对齐 `Inst(48B)` / `InstExt(80B)` 供 POSIX `mmap` 零拷贝读取），落盘路径 `<cache_dir>/<sha256>.htrb`；编译时写入线程唯一临时文件 `.tmp.htrb` 后用 `os.replace()` 原子替换，确保多进程无半写损坏。

2. **跨进程 SQLite WAL 缓存 `PersistentSimCache`（`modules/kernel_isa/src/persistent_cache.py:22-560`）**
   - **默认关闭**：仅当显式传入 `cache_dir` 或设置 `HSIM_PERSISTENT_CACHE_DIR` 时启用，零额外磁盘副作用；
   - **复合内容寻址键（`build_key_parts()` / `compute_content_key()`，`persistent_cache.py:92-169`）**：对规范化 JSON 做 SHA-256：
     `(schema_ver="hsim_l2_v1", binary_sig, catalog_sig, cal_sig, topo_sig, job_key)`；
     其中 `file_content_sig()` 使用 `(st_dev, st_ino, st_size, st_mtime_ns)` 二级缓存文件内容哈希 `size:sha256[:24]`，`cal_sig` 同时融合 `calibration.json`、`arch_override_json`、`addrstream_path` 前 64 KiB 与额外标签（如 `strict_l1_v1_exact32_fd48`、`lockstep4e_*`）；
   - **并发与故障降级**：使用线程本地连接（`threading.local()`）、`PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA busy_timeout=5000` 与 `isolation_level=None` 自动提交；`last_access` 节流更新（每 60 s 写入一次减少写锁争用）；

   ```text
   function PersistentSimCache.get(namespace, key_parts):
       if not self.enabled: return None
       ck = sha256(canonical_json(schema_ver, binary_sig, catalog_sig, cal_sig, topo_sig, job_key))
       for attempt in 0..3:
           conn = open_thread_local_wal_conn()
           if conn is None:                   # 权限拒绝 / 只读FS / 损坏DB -> 记录 _disabled_reason 并永久降级
               return None
           try:
               row = SELECT value_json, last_access WHERE namespace=? AND cache_key=?
               if row is None: misses += 1; return None
               val = json.loads(row.value_json)
               if now - row.last_access >= 60s: UPDATE last_access = now (吞掉 SQLiteError)
               hits += 1; return val
           except OperationalError as e:
               if is_locked_or_busy(e) and attempt < 3: sleep(5ms * (attempt + 1)); continue
               drop_thread_conn(); break
           except (SQLiteError, OSError, ValueError):
               drop_thread_conn(); break
       misses += 1; return None               # 故障永远降级为 cache miss，绝不崩溃仿真
   ```

**输出**：解析后的 `{cycles, us, freq_ghz, hbm_lines, remote}` 指标字典、可复用的 `.htrb` v2 文件路径及 WAL 缓存遥测 `stats()`（`hits`/`misses`/`puts`/`entries`/`db_bytes`）。

### 4.5 本层当前不足与下一步改进

| 类别 | 当前具体不足（代码锚点） | 影响边界 | 下一步改进方向 |
|---|---|---|---|
| 离线工具链与指令表维护 | `disassemble_co()` 仍硬编码 `--mcpu=gfx90a` 调用外部 `llvm-objdump`（`isa_extractor.py:1044`）；原生二进制解码器需手工维护 CDNA3/CDNA4 新操作码表（如 `0xD3AD`/`0xD39A` 等） | 面对未收录的新一代 gfx950+ 指令易落入通用分类或宽度近似 | 补齐 ROCm 7.x gfx950 指令编码自动化回归测试；从 LLVM TargetDesc 自动生成操作码/寄存器宽度映射表 |
| DWARF 行号与源码属性覆盖缺口 | 生产环境预编译 `.co` 普遍剥离 `.debug_info`/`.debug_line`，导致 `comm_ir` 回退至 `hsaco_kernarg_meta` / `mlir_rocdl` / `isa_pattern` 启发式，并产生 `unresolved_mem_ops` | 无法将每条全局访存/自旋精准归因到源码变量名与精确循环语义 | 在镜像构建阶段保留最小 DWARF 或 MLIR/Triton Sidecar 属性清单，提升 `source_api`/`dwarf_inline` 覆盖率 |
| 动态 VA 迹缺乏真机 `rocprofv3` 输入 | 虽然 `isa_extractor.py` 已实现 `rocprofv3` JSON/CSV/rocpd/ATT 与 `ADDRSTREAM` 解析，但离线仿真默认无真机 AddressLogger 动态地址流，只能依赖静态 `canonical_flat_va` 与启发式 `gather(K)` | L2/MALL 命中率与跨银行冲突可能偏乐观或失真 | 在 MI300X/MI355X 实机采集典型 Decode/Prefill 与 EP 算子的 `rocprofv3 --att` + 动态 VA 采样流，建立回归语料库 |
| 静态字节预算口径差异 | `resolve_template_payload_policy()` 在旧 `comm_ir_gap` 模式下显式标记 `basis_mismatch=True`（静态指令字节未乘循环次数/CTA/活跃 lane）；仅 `parametric_real_co` 模式实现动态单位一致缩放 | 旧兼容路径下的 `gap_bytes` 仅作预算代理而非严格字节守恒 | 废弃 `comm_ir_gap` 作为默认计算口径，全面收敛到 `parametric_real_co` 并补充波内活跃线程掩码修正 |
| 异步与指针间址分析深度有限 | `infer_memory_pattern_profile()` 采用局部线性扫描与轻量 VGPR 污点传播，缺乏跨基本块 SSA 定义-使用链与符号地址表达式求解 | 复杂多级索引/条件偏移 kernel 的 `stride` 与 `gather(K)` 仍带启发式误差 | 引入基于基本块支配关系的轻量 SSA 值编号（VN）与循环归纳变量分析 |

---

---

## 深度实现解析：L2 8 卡跨层锁步（4e Lockstep）、统一多流 MoE 与 IO 协同仿真（整合自 Full-Cycle 深度文档）

隔离的单算子仿真无法捕获真实 8 卡推理中的两类关键跨层物理效应：① **连续算子间的 L2/MALL 热复用与冷驱逐**；② **多 GPU 在集体通信屏障处的到达偏斜（Arrival Skew）、完成尾延迟（Finish Tail）与共享链路的即时拥塞**。L2 通过 `lockstep_layer.py` 将整层真实 `.co` 算子编译为单一进程内的 8 卡连续锁步程序（Stage 4e），并扩展出统一多流 MoE 并发锁步、IO 策略回灌 L4 闭环及常驻 NDJSON 引擎池。

### 5.1 8 卡跨层锁步（Stage 4e）端到端构造机制

**输入**：层配置（`num_gpus=8`, `gpus_per_node`, `gpu_arch`, `batch_tokens`, `hidden_dim`, `top_k`, `dtype`, `phase`, `skew_factor`）、`layers_spec`、可选 `memory_regions`、`kernel_store`、`comm_policy`/`comm_plan`、`full_grid`、`emit_htrb=True`。

**内部实现**：`run_lockstep_layer_simulation()`（`modules/kernel_isa/src/lockstep_layer.py:4968-5248`）首先生成 `lockstep_fabric_routes_*.json` 路由表，随后逐个算子调用 `lift_real_co_for_lockstep()`（`lockstep_layer.py:1743-2750`）或 `lift_megamoe_v2_fused_stages()`（`lockstep_layer.py:2947-3218`）产出 `.htr` 并默认编译为 `.htrb` v2，最后组装 `lockstep_manifest.json` 交由单进程 `heterosim_cpu --lockstep-manifest ... --lockstep-out ...` 在统一物理时钟上执行，并导出 `perfetto_lockstep_timeline.json` 与 `lockstep_layer_report.json`。

```mermaid
sequenceDiagram
    autonumber
    participant Py as "run_lockstep_layer_simulation()"
    participant Lift as "lift_real_co_for_lockstep()"
    participant G0 as "GPU 0..3 (xGMI 直接/近邻 IOD)"
    participant G1 as "GPU 4..7 (跨 IOD / 偏斜负载)"
    participant Fab as "L1 FabricFeedback / SyncFlags"

    Py->>Lift: "编译整层算子 (REGION + HEADER v2 + TEMPLATE)"
    Lift-->>Py: "生成 k000..kN .htrb v2 + lockstep_manifest.json"
    Py->>G0: "单进程启动 compute kernel (ACT_CHAIN 连续 VA)"
    Py->>G1: "单进程启动 compute kernel (偏斜 CTAs)"
    Note over G0,G1: "保留跨算子 L2/MALL 驻留 (flush_l2=false)"
    G0->>G0: "PHASE warp_sender: pre_ops (实测 .co 切片)"
    G1->>G1: "PHASE warp_sender: pre_ops (到达偏斜晚于 G0)"
    G0->>Fab: "FENCE scope=wg sem=rel + ATOMIC signal=1 vc=lat"
    G0->>Fab: "PHASE warp_receiver: CBR wait=flag_self until=7 op=ge"
    Note over G0,Fab: "G0 休眠等待，零空转 CPU 浪费"
    G1->>Fab: "FENCE + ATOMIC signal=1 vc=lat (到达齐集)"
    Fab-->>G0: "硬件事件唤醒所有等待 Wave"
    Fab-->>G1: "硬件事件唤醒所有等待 Wave"
    G0->>G1: "All-peer Gather / Routing-weighted A2A LD/ST"
    G1->>G0: "All-peer Gather / Routing-weighted A2A LD/ST"
    G0-->>Py: "lockstep_engine_out.json (逐卡逐算子起止周期/L2命中率)"
```

各构造原语与关键字段如下：

1. **头部与四域地址空间（`lockstep_layer.py:81-155, 228-257`）**
   - `format_htr_header()` 输出标准 v2 头：
     `HEADER schema_ver=2 arch=<gfx942|gfx950> gpus=<R> grid=<G> block=<B> waves_per_wg=<W> [k_tile_scale=<S>] name=<K>`。
   - `build_region_headers()` 按 **显式参数 → `kernel_store.lookup_memory_regions()` → Canonical 默认值** 的优先级输出 `REGION <base> <size> domain=<dom> [gpu=<g>]`，严格限定 4 个内存域 `VALID_MEM_DOMAINS`：`local`、`xgmi`、`rdma`、`host`；回退默认值时映射 `WEIGHT_BASE(0x01_00000000)` / `ACT_CHAIN_BASE(0x02_00000000)` 为 `local`，`SYMM_HEAP_BASE(0x08_00000000)` / `FLAG_BASE(0x0FC0000000)` 为 `xgmi`，并追加 `l2.region_headers_canonical_default` 披露。

2. **真实占用率与 XCD Swizzle（`lockstep_layer.py:316-464`）**
   - `resolve_kernel_geometry_attrs()` 从显式 `geometry` 或 `kernel_store.lookup_kernel_geometry()` 解析 `vgpr_count`、`sgpr_count`、`agpr_count`、`lds_bytes`、`private_bytes`、`xcd_swizzle`、`scheduling_mode`、`theoretical_waves_per_cu` 与 `grid_expr_ast`。
   - `_map_cta_to_xcd(cta_idx, xcds_per_gpu, xcd_swizzle)` 实现真实 XCD 分组交错：当 `group_m > 1` 且 `xcd_stripe=True` 时按 `(cta_idx // group_m) % xcds_per_gpu` 映射（提升 L2 权重局部性），否则回退为 `cta_idx % xcds_per_gpu`。
   - `format_wg_line()` 输出：`WG gpu=<r> xcd=<x> vgprs=<v> sgprs=<s> lds=<l> [granularity=fine|coarse] [io_scale=<f>]`。在默认非 `--lockstep-full-grid` 模式下，**计算核**采用物理守恒的等比例 CTA 缩放（每 rank `eff_compute_cap = max(64, xcds * 8)` CTAs，`io_scale=1.0`，虚拟 CTA 地址按 `cta_scale` 步进，并在 `extract_lockstep_layer_feedback()` 中将 `arrival_skew_us` 按 `cta_scale` 还原）；**通信核**不被计算上限裁剪，超额部分通过代表 CTA + `io_scale` 守恒 100% 线上总字节负荷。**纯计算层**（无通信算子）自动塌缩为 1-GPU 精确仿真并披露 `l2.lockstep.pure_compute_single_gpu_collapse`。同时 `__HSIM_PROGRESS__` 输出显式 `kernel` 标签避免 UI 残留旧 `.co` 名称。

3. **`TEMPLATE` + 8 组 `WAVE_FROM` 参数化实例化（`lockstep_layer.py:1927-2007, 2444-2615`）**
   - **计算算子**：仅发出 1 份 `TEMPLATE w_compute` ... `ENDTEMPLATE`，随后在 `r = 0..7` 每个 GPU 的每个 CTA/Wave 上发射 `WAVE_FROM w_compute peer=<r> off0=0x<act> off1=0x<act> off2=0x<wt>`，将相同指令体实例化到 8 张卡且保证相邻算子间 `act_off` 确定性衔接以触发真实跨算子 L2/MALL 复用。
   - **通信算子**：按卡与波角色发出 `TEMPLATE comm_r<r>_lead` / `comm_r<r>_work`（共 `R` 组、8 卡即 8 组主从模板），对等体按 `order_peers_by_xcd_affinity()` 优先排列同 IOD 直连邻居；通过 `WAVE_FROM <tpl> off0=... off1=... off2=... flag_off=<u*128>` 为每个 WG 分配独立同步标志偏移，避免不同 CTA 相互污染计数器。

4. **SDMA 与 MegaMoE Persistent 原语（`lockstep_layer.py:158-314, 2947-3218`；`comm_htr_builder.py:472-540`）**
   - **`_format_sdma_line()`**：生成 `SDMA <src> <dst> <bytes>`、`SDMA_BCST <src> <dst1> <dst2> <bytes>` 或 `SDMA_ATOMIC <dst>`，并附加 `peer=`/`peer2=`/`grp=`/`domain=`/`vc=`/`signal=`。对 `SDMA`/`SDMA_BCST` **强制要求非零 `sdma_src`**（缺失时若传入 `disclosures` 则记 `l2.sdma_omitted_src` 披露，否则直接抛 `ValueError`）；`vc` 默认规则为：`SDMA_ATOMIC` 与非 RDMA/非广播的带 `signal` 指令走 `vc=lat`，其余（含 `domain=rdma`）走 `vc=bulk`。
   - **`CLAIM_TICKET` / `CLAIM_TILE` / `PHASE`（MegaMoE Persistent）**：
     - `format_claim_ticket_line()`：`CLAIM_TICKET 0x<flag> owner=<lbl> producer=<lbl> consumer=<lbl> producers=<P> [peer=<p>]` —— 对应真实 persistent kernel 中线程 0 动态抢票分配角色（0=owner，1..P=producer，其余=consumer），详见 `comm_htr_builder.py:506`；
     - `format_claim_tile_line()`：`CLAIM_TILE 0x<ctr> done=<lbl> tiles=<T> stride=<S> xcd_stripe=<0|1> [peer=<p>]` —— 按 XCD 条带动态认领 GEMM1/GEMM2 计算 tile，详见 `comm_htr_builder.py:528`；
     - `format_phase_line()`：`PHASE <phase_name>` —— 在 timeline 中精确切分 `warp_sender`/`warp_signal`/`warp_receiver`/`warp_reducer`/`megamoe_s1_dispatch`/`megamoe_s1_gemm1`/`megamoe_s2_gemm2_scatter`/`megamoe_s2_p2p_epilog`/`megamoe_s2_combine_reduce` 等子阶段。

5. **默认 `.htrb` v2 与 `pattern=` / `ADDRTABLE` 透传（`lockstep_layer.py:1174-1205, 1939-1973, 5136-5138`）**
   - `run_lockstep_layer_simulation()` 默认 `emit_htrb=True`（除非 `HSIM_DISABLE_HTRB=1`），调用 `get_or_compile_htrb()` 将每份算子 `.htr` 编译为 64 B 对齐的 `.htrb` v2 并写入 `lockstep_manifest.json` 的 `trace` 字段；
   - 计算与通信模板内部自动插入 `_format_addrtable_entries(addr_tables)`（含 Paged KV 专用 `format_paged_kv_addrtable()`）并在每条 `LD`/`ST`/`ASYNC`/`ATOMIC`/`LDS` 上透传 `_mem_pattern_attrs()` 产出的 `pattern=...` 与 `stride=...` 属性。

**输出**：`lockstep_manifest.json`、`lockstep_engine_out.json`、`perfetto_lockstep_timeline.json`、`lockstep_layer_report.json`（含 `comm_blocking_timeline`、到达偏斜、L2/MALL 命中率、契约摘要及诚实披露列表）。

### 5.2 统一多流 MoE 锁步执行（`run_multistream_moe_layer_lockstep`）

**输入**：`stream_event_graph`（含节点 `kernel_id`/`stream`/`role`/`wait_events`/`record_events`）、`kernel_traces`（内联 HTR 文本或外部 `.htr`/`.htrb` 路径）、`arch`、`gpus`、`memory_regions`、`fidelity`。

**内部实现（`lockstep_layer.py:491-727`）**：

1. `build_multistream_htr_program()` 将多流 DAG 编译为匹配 C++ `load_htr_program()`（`hsim_trace.h:1282-1450`）的单一物理时钟程序：
   - 先收集**已发出节点**的 `recorded_events` 集合，**自动剪除不存在录制端的悬空 `wait_events`**，保证部分子图永不死锁；
   - 依次发射 `HEADER schema_ver=2 ...`、`REGION ...`、流切换指令 `STREAM main` / `STREAM comm` / `STREAM alt_shared` / `STREAM kv_xfer`、流间依赖原语 `EVENT_WAIT <ev> stream=<s>` / `EVENT_RECORD <ev> stream=<s>` 以及 `KERNEL <id> stream=<s> role=<r> launch_cyc=<c> [trace=<path>]`（内联体包裹于 `ENDKERNEL`）。

   典型 `multistream_moe.htr` 结构示意如下：

   ```text
   HEADER schema_ver=2 arch=mi300x-hf gpus=8 name=multistream_moe_layer
   REGION 0x100000000 0x100000000 domain=local
   REGION 0x200000000 0x200000000 domain=local
   REGION 0x800000000 0x400000000 domain=xgmi
   REGION 0xfc0000000 0x10000000 domain=xgmi
   STREAM main
   KERNEL router_topk stream=main role=compute launch_cyc=0 trace=k000_router.htrb
   EVENT_RECORD ev_route_done stream=main
   STREAM comm
   EVENT_WAIT ev_route_done stream=comm
   KERNEL ep_dispatch stream=comm role=comm launch_cyc=0 trace=k001_dispatch.htrb
   EVENT_RECORD ev_disp_done stream=comm
   STREAM alt_shared
   EVENT_WAIT ev_route_done stream=alt_shared
   KERNEL shared_expert stream=alt_shared role=compute launch_cyc=0 trace=k002_shared.htrb
   STREAM kv_xfer
   KERNEL kv_bulk_sdma stream=kv_xfer role=comm launch_cyc=0 trace=k003_kv_sdma.htrb
   STREAM main
   EVENT_WAIT ev_disp_done stream=main
   KERNEL routed_moe_ffn stream=main role=compute launch_cyc=0 trace=k004_fmoe.htrb
   ```
2. `run_multistream_moe_layer_lockstep()` 写入 `multistream_moe.htr`，调用 `heterosim_cpu --sym 0 --fidelity <cycle|fast> --trace <prog> --lockstep-out <out.json>`，在**单一物理时钟**下让 Shared Expert（`alt_shared`）、Routed MoE（`main`）、EP 通信（`comm`）与背景 KV 传输（`kv_xfer`）真实争用同一组 CU、L2、HBM 与 xGMI 链路。
3. 从输出 JSON 提取 `total_cycles`、`concurrent_overlap_cycles` 与活跃流集合 `streams_active`，从 stdout `[Events] waits=... wakes=... timeouts=...` 正则解析事件唤醒/超时计数。

**实测特性**：在多流 MoE 并发锁步基准下，实测获得显著物理重叠周期 `concurrent_overlap_cycles = 1781..11942` 且事件屏障超时为 **`ev_timeouts = 0`**，证明 Shared Expert / Routed MoE / EP Comm 的 CU 与带宽争用已在 L1 单一时钟内真实耦合。

**输出**：`{total_cycles, concurrent_overlap_cycles, ev_timeouts, ev_wakes, streams_active, rc, disclosures, program_htr}`。

### 5.3 IO 策略解析与 L4 `step_oracle` 闭环回灌

**输入**：`KernelStore`（源自镜像 `image_catalog`）、消息字节数 `msg_bytes`、Stage 4e 报告提取的 `feedback` 字典、L4 `step_oracle` 的基线层耗时 `d_layer` / `m_layer`。

**内部实现**：

1. **策略解析 `_resolve_comm_policy_from_store()`（`modules/kernel_isa/src/io_oracle_mixin.py:89-201`）**

   从 `KernelStore.lookup_comm_micro_mechanisms()` 读取镜像真实通信阈值，缺失任意字段时按表回退并记录 `l2.comm_policy_default_fallback` 或 `l2.comm_policy_partial_fallback` 披露：

   | 镜像策略键路径 | 内部字段 | 默认回退值 | 物理作用 |
   |---|---|---|---|
   | `sdma.enabled_default` | `sdma_enabled` | `False` | 是否允许大消息卸载到 SDMA 引擎 |
   | `sdma.min_bytes_threshold` | `sdma_min_bytes` | `16384`（16 KiB） | 切换 `lsa -> sdma` 的最小字节阈值 |
   | `sdma.engines_per_gpu` | `sdma_engines_per_gpu` | `16` | 单卡可用 SDMA 引擎数 |
   | `collectives.protocol_thresholds.ll_max_bytes` | `ll_max_bytes` | `65536`（64 KiB） | `ll`（Low-Latency）协议上限 |
   | `collectives.protocol_thresholds.ll128_max_bytes` | `ll128_max_bytes` | `524288`（512 KiB） | `ll128` 协议上限（强约束 `>= ll_max_bytes`） |

   注：`custom_all_reduce` 的启动几何阈值（`max_blocks`/`threads`/stage 模式）由 `kernel_store.py:1008-1220` 独立汇总；而禁用开关 `--disable-custom-all-reduce` 与融合开关 `--enable-aiter-allreduce-fusion` 在 `execution_binding.py:281, 357-362` 中决定角色后端在 `rccl` 与 `aiter_custom_ar` 间切换。

2. **传输与协议选择 `_select_transport_and_protocol()`（`io_oracle_mixin.py:204-224`）**
   - `transport = "sdma"` 当且仅当 `sdma_enabled == True` 且 `msg_bytes >= sdma_min_bytes`，否则 `"lsa"`；
   - 若 `requested_protocol == "auto"`：按 `msg_bytes <= ll_max_bytes` → `"ll"`、`<= ll128_max_bytes` → `"ll128"`、否则 `"simple"`。

3. **结果回灌 L4 `step_oracle` 零双计闭环（`io_oracle_mixin.py:1560-1580` → `lockstep_layer.py:5366-5566`）**

   L4 `step_oracle` 不直接 import L2 实现，而是通过依赖注入调用 `oracle.apply_lockstep_closed_loop()`，转调 `apply_lockstep_closed_loop_to_step()`，严格遵守 4 条“零双计”守恒规则：
   - **仅修改 Stage 4e 实际覆盖的层类型**（`dense` / `moe`），未覆盖层原样保留基线值；
   - **剥离启发式 L2 奖励并替换为实测命中率**：先加回 `l2_warm_saved_us` 恢复未预热 `glue_unwarmed`，再以显式 `is not None` 保护读取 C++ 实测 `mean_l2_mall_hit_rate_pct`（保留真实的 `0.0%`），按 `min(disc_cap=0.25, 0.18 * hit_frac)` 折算节省量；
   - **MegaMoE v2 Fused 直接整段替换**：若 `megamoe_fused_active=True`，以 `mean_megamoe_fused_ffn_comm_us` 整段替换 `tot_ffn`，仅保留未被覆盖的辅助通信 `uncovered_comm_us`；
   - **单一真相通信口径（Direction B）**：当 `comm_skipped_for_lockstep=True` 时，直接采用 Stage 4e 实测 `total_comm_max_dur_us` / `mean_comm_max_dur_us` × `tbo_scale` + `uncovered_comm_us`；否则在 L2 基线通信上叠加 `tbo_scale * (arrival_skew + 0.5 * finish_tail)`。

**输出**：`{applied, tot_proj, tot_attn, tot_ffn, tot_glue, tot_comm, tot_l2_saved_us, heuristic_l2_stripped_us, lockstep_l2_saved_us, lockstep_skew_added_us, comm_source, moe_ffn_comm_source, tbo_scale_source}`。

### 5.4 常驻引擎池 `MicroarchServerPool` 与 NDJSON 协议

**输入**：单条命令 `run_microarch_cmd(cmd, env, timeout, cwd)` 或批量命令 `run_microarch_batch(cmds, env, cwd, timeout)`。

**内部实现（`modules/microarch/python/runner.py:424-856`）**：

- **进程池容量与 Fork 安全**：默认单键上限 `_SERVER_POOL_MAX_PER_KEY = 4`、全局上限 `_SERVER_POOL_MAX_TOTAL = 8`；`_check_pid_locked()` 检测进程 fork 后立即清空父进程句柄，防止子进程误关父进程管道；通过 `atexit.register(shutdown_server_pool)` 在退出时发送 `{"cmd":"quit"}\n` 优雅关闭。
- **池键严格隔离 `_make_key()`（`runner.py:432-462, 579-583`）**：
  `key = ((realpath, st_dev, st_ino, st_size, st_mtime_ns), cwd_abs, (relevant_env_frozenset, extra_env_frozenset))`；
  其中环境变量前缀过滤集合为 `("HSIM_", "OMP_", "OPENMP_", "GOMP_")`，二进制重新编译（`ino`/`mtime_ns` 改变）或 OpenMP/HSIM 变量变更都会天然隔离到新 daemon，绝不串用旧状态。
- **NDJSON 协议格式**：
  - 单条请求：`{"argv": [...]}\n` → 响应：`{"rc": int, "stdout": str, "stderr": str}\n`；
  - 批量请求：`{"batch": [{"argv": [...]}, ...]}\n` → 响应：`{"results": [{"rc": int, "stdout": str, "stderr": str}, ...]}\n`（响应长度必须严格等于请求条数）。
- **断管重连与 Cold-CLI 回退伪码**：

```text
function MicroarchServerPool.run_cmd(cmd, env, timeout, cwd):
    if HSIM_DISABLE_SERVER == "1" or "--server" in cmd[1:] or key is None:
        return subprocess.run(cmd, capture_output=True, text=True)   # 直接 Cold-CLI
    worker = _acquire(cmd[0], key, cwd_abs, env)
    if worker is None:                                               # 达并发上限或 spawn 失败
        return subprocess.run(cmd, capture_output=True, text=True)   # Cold-CLI 回退
    healthy = False
    try:
        resp = worker.request(cmd[1:], timeout=timeout)              # select() + 非缓冲 os.read 64KB
        validate resp["rc"] and isinstance(stdout/stderr, str)
        healthy = True
        return CompletedProcess(cmd, int(resp["rc"]), resp["stdout"], resp["stderr"])
    except TimeoutExpired:
        _release(worker, healthy=False)                              # 终止异常 worker
        raise
    except (BrokenPipeError, EOFError, OSError, ValueError, JSONDecodeError):
        _release(worker, healthy=False)                              # 关闭断管/脏响应 worker
        return subprocess.run(cmd, capture_output=True, text=True)   # 单次无感 Cold-CLI 回退
    finally:
        if healthy: _release(worker, healthy=True)                   # 归还空闲池供复用

# run_batch(): 要求 len(cmds) > 1 且所有命令共享同一 first_key；任意异常时释放脏 worker 并逐条回退 _fallback_single()
```

**输出**：与 `subprocess.run()` 完全同构的 `subprocess.CompletedProcess`（或列表），上层无需感知常驻 daemon 与冷启动差异。

### 5.5 本层当前不足与下一步改进

| 类别 | 当前具体不足 | 影响边界 | 下一步改进方向 |
|---|---|---|---|
| 多卡非对称链路与跨机 RoCE 真实抓包对齐 | 跨节点（`num_gpus > gpus_per_node`）当前依据拓扑配置生成理想 PCIe → NIC → Leaf → Spine 路由与静态 `domain=rdma` 参数，缺乏真实多机 RoCEv2/IB 抓包（ECN/PFC 触发波形、背景业务流量、交换机哈希冲突）对齐 | 跨机 EP All-to-All 与长尾拥塞抖动仍属拓扑参数化估计（G3） | 接入实机 RoCEv2 `perftest`/RCCL-tests 抓包与 NIC PFC/ECN 计数器校准，补充链路级故障与非对称降速模型 |
| 完整 61/80 层多流自动图编译 | 当前 `run_multistream_moe_layer_lockstep()` 需由调用方提供代表层 `stream_event_graph`，生产路径默认依赖 `layers_spec="representative"` 代表层外推而非直接编译完整 61/80 层多流 DAG | 不同层间稀疏路由分布、KV 块表碎片度与异构专家热点差异难以在单代表层中完全体现 | 从 L4 `image_source_dag` 自动切分/导出全层多流 `STREAM`/`EVENT` 程序，并结合 `PersistentSimCache` 分块缓存未变化层 |
| L2→L4 闭环仍含局部启发式系数 | `apply_lockstep_closed_loop_to_step()` 中 L2 命中折扣 `disc_coeff=0.18`、`disc_cap=0.25` 及无双流实测时的 `tbo_scale=0.5` 仍为经验参数 | 当全层未全部纳入单进程 Stage 4e 执行时，边界折算引入小幅估计误差 | 随全层连续锁步与双流实测覆盖率提高，逐步用直接测得的总周期差替代折扣系数 |
| `MicroarchServerPool` 单批同键约束 | `run_microarch_batch()` 要求整批命令共享同一 `first_key`（相同二进制、cwd 与 `HSIM_*`/`OMP_*` 环境），异构批量请求会直接退化到逐条执行；且单批超时后会整批重跑 | 混合测试集或跨环境变量扫描无法充分享受批 RPC 红利 | 在池调度层按 `key` 自动分组（group-by-key）并行提交批量 RPC，并在部分超时时支持未完成子集增量重试 |

---


