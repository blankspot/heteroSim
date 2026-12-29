# Layer 3 (`framework_graph`) 设计与使用指南

## 1. 模块职责与边界

`modules/framework_graph` 负责**无 GPU 环境下的推理框架行为提取、模型显存/KV 预算建模与算子计算图 DAG 构建**，向 Layer 4 (`serving`) 输出标准化的 `FrameworkBundle` 契约。

- **负责**：
  - SGLang / vLLM / AITER / MoRI Docker 镜像或 rootfs 源码 AST 提取及启动命令 CLI / 环境变量解析（`image_extractor.py`），含 ATOM / TileLang / hipBLASLt / FlashAttention-ROCm / Triton-AMD 后端供给链探测；
  - 零依赖符号执行真实 SGLang `srt` 前向方法，捕获多流 `SymStream`/`SymEvent` DAG（`symbolic_tracer.py`）；
  - 从镜像源码 AST 调用计划构建逐层算子图（`image_graph.py`）；
  - HF `config.json` 与内置大模型规格（MLA / GQA / DSA / MoE / MTP）、物理 HBM 权重切分与 KV 容量预算（TP/DP/EP/PP、EPLB、DSA Indexer 缓存、FP8 KV Scale、`HSIM_CUSTOM_HW_JSON` 覆写）（`adapter.py`）；
  - 规则 DAG + 可选 PyTorch `meta` dry-run / `rocprofv3` CSV 汇总标注与 Host/Glue 标定（`dryrun_tracer.py`）；
  - SGLang DeepSeek 前向与 HIP Graph 静态提取（`sglang_exec_probe.py`）及 `sglang.kernels` 注册表盘点（`kernel_registry_probe.py`）。
- **不负责**：`.co` 反汇编与算子耗时仿真（Layer 2 `kernel_isa`）、请求队列与离散事件调度（Layer 4 `serving`）。

---

## 2. 目录结构

```text
modules/framework_graph/
├── src/
│   ├── adapter.py               # BUILTIN_MODELS、FRAMEWORK_PROFILES、HBM/KV 预算建模
│   ├── image_extractor.py       # Docker/rootfs AST 提取与 CLI/Env 完整解析器
│   ├── image_graph.py           # 镜像源码 AST 调用计划图构建器
│   ├── symbolic_tracer.py       # 零依赖 SGLang srt 符号执行器（含 SymStream/SymEvent）
│   ├── dryrun_tracer.py         # 规则 DAG、可选 PyTorch meta 探测与 rocprofv3 标注
│   ├── kernel_registry_probe.py # 无 GPU 枚举 sglang.kernels 注册表元数据
│   ├── sglang_exec_probe.py     # 无 GPU 静态提取 DeepSeek 前向路径、HIP Graph 与 sim_overrides
│   └── pipeline.py              # build_framework_bundle(mode="cycle"|"fast") -> FrameworkBundle
├── assets/
│   ├── profiles/                # 7 份标准化实测框架基准 Profile JSON
│   └── execution_graph.json     # 预生成示例计算图
├── cli.py                       # 独立 CLI（含 --audit-profiles 与 --compare-modes）
├── analyzer.py                  # HBM 预算分解、DAG .co 覆盖率与 7 Profile 往返审计
└── tests/                       # test_framework_graph.py, test_framework_image_extractor.py,
                                 # test_image_graph.py, test_symbolic_tracer.py,
                                 # test_symbolic_stream_event_graph.py
```

---

## 3. 核心机制与契约

### 3.1 双模式（`cycle` vs `fast`）

| 维度 | `cycle` 模式 | `fast` 模式 |
| :--- | :--- | :--- |
| **配置提取** | 对 Docker 镜像/rootfs 执行 AST 提取并严格解析 `launch_cmd`（或重解析 `provenance.launch_command`） | 加载标准化 Profile JSON 后同样物化 `provenance.launch_command` 覆写，可选叠加 `rocprofv3` Host/Glue 标定 |
| **计算图构建** | 优先通过镜像源码链（`symbolic_tracer.py` / `image_graph.py`）推导真实调用序；无源码时诚实回退 `dryrun_tracer.py` 规则 DAG 并记录 `provenance.graph_method` | 按 HF 配置与框架融合开关毫秒级合成每层算子模板并绑定 `kernel_manifest.json` |

> 核心模块仅依赖 Python 3 标准库；仅 `--enable-pytorch-dryrun` 需要可选依赖 `torch>=2.4.0` 与 `transformers>=4.44.0`。

### 3.2 `contracts.FrameworkBundle` 输出契约

包含：`mode`, `framework`, `parallel`, `gpu`, `gfx_arch`, `elapsed_s`, `model_spec`, `framework_profile`, `hbm_budget`（`hbm_usable_gb`, `weights_per_gpu_gb`, `kv_pool_per_gpu_gb`, `max_tokens_per_gpu`, `total_cluster_kv_tokens`, `dp_ranks`）, `execution_graph`（`topology`, `dense_layer_ops[]`, `moe_layer_ops[]`, `tail_ops[]`, `mtp_draft_ops[]`）与 `provenance`。

---

## 4. CLI、离线 Dry-Run 打包与验证

### 4.1 独立 CLI

```bash
# 1. fast 模式加载实测 Profile
python3 -m modules.framework_graph.cli \
  --mode fast --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --out runs/fg_bundle.json --analyze

# 2. cycle 模式对 Docker 镜像执行 AST 提取与启动命令解析
python3 -m modules.framework_graph.cli \
  --mode cycle --from-docker vllm/vllm-openai-rocm:v0.28.0 \
  --launch-cmd "VLLM_ROCM_USE_AITER=1 vllm serve ... --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel" \
  --model glm-5.3-fp8 --gpu mi300x --parallel ep8 \
  --out runs/glm53_bundle.json --analyze

# 3. 对比双模式 / 审计全部 7 份实测 Profile
python3 -m modules.framework_graph.cli --mode cycle --profile inferencex_dsr1_mi300x_sglang_v0519 --compare-modes --analyze
python3 -m modules.framework_graph.cli --audit-profiles
```

主要参数：`--mode`（`cycle|fast`）、`--profile`、`--model`、`--gpu`、`--parallel`（支持 `ep8/tp8/tp4/tp2/tp1/dp8ep8/tp8_ep8/dp2_tp4_ep8/dp64_ep64/tp8_pp8/auto`）、`--precision`、`--kv-dtype`、`--from-docker`/`--from-rootfs`、`--launch-cmd`、`--enable-pytorch-dryrun`、`--manifest`、`--rocprofv3-csv`、`--out`、`--analyze`、`--compare-modes`、`--audit-profiles`、`--report-md`。

环境变量支持：`SGLANG_USE_ATOM`、`SGLANG_USE_TILELANG`、`SGLANG_TILELANG_KERNELS`、`PREFER_TILELANG_ROLES`、`DISABLED_BACKENDS`、`OPERATOR_BACKENDS`、`USE_HIPBLASLT`、`USE_FLASH_ATTN_ROCM`、`USE_TRITON_AMD` 及自定义 HBM 覆写 `HSIM_CUSTOM_HW_JSON`。

### 4.2 零 GPU Dry-Run 打包（`tools/dryrun_pack.py`）

```bash
python3 tools/dryrun_pack.py \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --model deepseek-r1-671b --gpu mi300x --gpus 8 --parallel ep8 \
  --launch-cmd "SGLANG_USE_AITER=1 python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1-0528 --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention --moe-a2a-backend mori --deepep-mode normal --mem-fraction-static 0.85 --chunked-prefill-size 8192 --max-running-requests 1280 --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 --trust-remote-code" \
  --out-dir runs/dryrun_pack_ep8_mi300x
```

产物包含：`runtime_probe.json`、`framework_profile.json`、`execution_graph.json`、`framework_bundle.json`、`deepseek_exec_info.json`、`sglang_kernels_registry.json`、`traces/<role>.htr`、`isa_path/{isa_path.json,co/*,htr/*.htr}`（`--no-isa-path` 可跳过）、`dryrun_pack.json` 与 `report.md`。

### 4.3 单元测试

```bash
make test-framework
```

---

## 5. Code Review 检查清单

1. **多并行拓扑泛化**：TP2/TP4/TP8 与 DP8+EP8 必须在 HBM 预算与 DAG 生成中保持一致，禁止硬编码 `tp8`。
2. **HBM OOM 保护**：权重 + 激活保留超出可用 HBM 时必须显式抛 `ValueError`。
3. **启动命令往返一致性**：新增 CLI/Env 映射后须通过 `--audit-profiles` 全量校验。
4. **零下游依赖**：`src/`、`cli.py`、`analyzer.py` 禁止 import `microarch`、`serving` 或 `orchestrator`。

系统总体架构与 `image_catalog v2` 水合流程见 [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)。

---

## 深度实现解析：L3 框架计算图、离线符号执行与 `image_catalog v2` 深度提取水合（整合自 Full-Cycle 深度文档）

L3（`modules/framework_graph/src/`）与离线提取工具链（`tools/`）负责把容器镜像 / SGLang 或 vLLM 源码 / `.co` 与 `.cubin` 二进制资产转化为**零绝对路径依赖、Schema 版本化、诚实披露边界**的 `FrameworkBundle` 与 `image_catalog v2`。

### 3.1 `symbolic_tracer.py` 零依赖符号执行与回退链

`modules/framework_graph/src/symbolic_tracer.py` 在**无 PyTorch、无 GPU、无 Docker** 的纯标准库环境下执行真实 SGLang `srt` Python `forward()` 代码：

1. **`_SourceLoader`（`symbolic_tracer.py:345-450`）**：直接从目录或镜像内提取的 `dryrun/sglang_srt_src.tar.gz`（包含 `sglang_srt/{models,layers,speculative}`、`sglang_kernels` 与 `aiter`，不依赖任何外部源码包）按 AST 解析指定类与方法节点，剥离装饰器，保留原始行号，通过 `compile(..., flags=__future__.annotations.compiler_flag)` + `exec` 注入受控桩命名空间。
2. **`l4_context` 驱动参数注入与 4 阶段全符号执行**：`resolve_l4_symbolic_params()` 将 L4/L3 输入（`batch`、`ep`、`tp`、`dp`、`moe_dense_tp_size`、`capture`、`fused_decode_mla`、`gfx_arch`、`model_spec`）注入符号张量与算子/集合通信桩，并在**全部 4 个阶段**执行真实 SGLang `forward()` 代码（`phase_methods = {decode, prefill, tail, mtp: "symbolic_exec"}`）：
   - **Decode**：`DeepseekV2DecoderLayer` Dense + MoE 前向（55 行参考对齐）；
   - **Prefill**：`forward_normal_chunked_kv_rocm_prepare` + `forward_normal_rocm_prepare` + `forward_normal_chunked_kv_core` + `AiterAttnBackend.forward_extend`（确认 `flash_attn_varlen_func(qk_head_dim=192, v_dim=128)`）；
   - **Tail**：`DeepseekV2Model` final norm + `LogitsProcessor._get_logits` + `Sampler`；
   - **MTP**：`models/deepseek_nextn.py::DeepseekModelNextN.forward` + `LogitsProcessor._get_logits`。
3. **55 算子参考一致性（`ops_ep8.csv`）**：在 `deepseek-r1-671b` / `ep8` / `batch_tokens=32` / `capture=True` / `fused_decode_mla=False` 下，`test_symbolic_tracer.py` 验证产出 **55/55 行**与 `import_image/ops_ep8.csv` 在 `op` 序列与 `inputs` 形状上 100% 精确一致，同时在 `dense_layer_ops`、`moe_layer_ops` 中保留 `m_multiplier=8.0`、`N=4608, K=7168`、`experts_per_gpu=32`、FP8 dispatch / BF16 combine 等语义。
4. **`SymStream` / `SymEvent` 与 `_SymCudaRuntime`（`symbolic_tracer.py:31-244`）**：零依赖拦截 `torch.cuda.Stream` / `Event` / `stream()` 上下文、`wait_event()`、`wait_stream()` 与 `record_event()`，为每条算子记录 `stream`、`stream_priority`、`wait_events`、`record_events`、`launch_context`。
5. **`alt_stream` 真实探测与 Kahn DAG 校验**：
   - Round 13 新增 `_detect_source_shared_expert_alt_stream(src_path)`（`symbolic_tracer.py:2788-2795`）：直接扫描 `models/deepseek_v2.py` 是否同时存在 `alt_stream` 与 `torch.cuda.stream(self.alt_stream)`。在 `build_symbolic_execution_graph()`（`2833-2864`）中，仅当模型有共享专家（`n_shared_experts > 0`）、追踪行含 `shared_experts`、源码支持 `alt_stream`，且用户未在 `l4_context`/`profile` 显式覆写或启用 `shared_experts_fusion=True` 时置 `shared_expert_alt_stream=True`——**严格不改动 `run_sglang_deepseek_symbolic_trace()`，完整保留 55/55 CSV 一致性**。
   - `build_stream_event_graph()`（`symbolic_tracer.py:2006+`）构建 `hsim.stream_event_graph.v1`（覆盖 `main`/`comm`/`alt_shared`/`kv_xfer`、TBO 双微批、SBO 与并发对），并经 `_validate_stream_event_dag()`（`symbolic_tracer.py:1929-1975`）执行 Kahn 拓扑排序环检测，若检测到悬空 `wait_event` 或死锁环立即拒绝返回伪重叠数据。
6. **`image_graph.py` 与 `pipeline.py` 四级回退链**（`modules/framework_graph/src/pipeline.py:600-740`）：
   1. 优先：**`image_source_symbolic_exec`**（`symbolic_tracer.py` 4 阶段全符号执行 Decode / Prefill / Tail / MTP，标注 `l3.image_symbolic_execution`，仅当单阶段符号执行失败时由 `image_graph.py` AST 补齐）；
   2. 次选：**`image_source_execution_graph`**（直接复用 `dryrun/` 中预构建的 `image_source_dag`）；
   3. 再次：**`image_source_ast`**（调用 `image_graph.build_image_execution_graph()` 基于 `deepseek_exec_info.call_plans` 静态映射，标注 `l3.image_branch_static_resolution`）；
   4. 兜底：**`dryrun_pack_execution_graph` → `rocprofv3`/`pytorch_dryrun`（`trace_metadata_only`）→ `rule_spec_dag`**（`build_graph_from_model_spec()`，标注 `l3.rule_spec_dag_fallback` 诚实披露）。

### 3.2 `tools/hsim_image_ingest.py`（`v2.0.0`）六大域提取与实测统计

`tools/hsim_image_ingest.py`（`SCRIPT_VERSION = "2.0.0"`, `CATALOG_SCHEMA = "hsim.image_catalog.v2"`, 兼容 `v1`）支持离线全量镜像扫描与增量原地/异地升级 `--upgrade-catalog`（`cmd_upgrade_catalog()`, 行 `9381-9540`）。全部 **6 个核心 `image_catalog v2` 数据域**加上伴随披露域 `extraction_disclosures` 如下：

| v2 域键名 | 提取函数与行号 | 提取内容与数据源 | 真实 SGLang 镜像 `--upgrade-catalog` 实测（B1 / R9） |
| :--- | :--- | :--- | :--- |
| `memory_topology` | `extract_memory_topology()` (`L3484`) | `gpu_shift=40`、`page_shift_default=12`、`channel_interleave_bytes=256`；按 `domain=local|xgmi|rdma|host` 构建 `regions[]`（权重/激活/Paged KV/MoRI 对称堆/RDMA MR/Host Pinned/Sync Flags），解析 `shmem_heap_gb` 与 `kv_page_size` | **`7` 个 Regions**，覆盖 `['host', 'local', 'rdma', 'xgmi']` |
| `comm_micro_mechanisms` | `extract_comm_micro_mechanisms()` (`L3612`) | `sdma`（`enabled_default`/`HSA_ENABLE_SDMA`/`min_bytes_threshold`/`engines_per_gpu=16`/`queue_depth=64`/`signal_vc=lat`/`data_vc=bulk`）、`custom_all_reduce`（`one_to_two_stage_threshold_bytes`/`quick_reduce_threshold_bytes`/`max_blocks`/`threads_per_block`）、`collectives`（RCCL/MSCCL++、LL/LL128 阈值与环境快照） | `sdma.engines_per_gpu=16`、`one_to_two_stage_threshold_bytes=524288` |
| `stream_event_graph` | `extract_stream_event_graph()` (`L4862`) + `_v2_kahn_dag_acyclic()` (`L4813`) | 扫描 `moriep.py`、`deepseek_v2.py`、`two_batch_overlap.py`、`single_batch_overlap.py` 与 PD KV 传输信号，静态生成流/节点/并发对并做 Kahn 无环校验 | **`4` 条流**、**`11` 个节点**、**`5` 对并发边**、`dag_acyclic=True` |
| `kernel_geometry_v2` | `extract_kernel_geometry_v2()` (`L4183`) | 汇总 `.co` ELF 元数据与调优规则（VGPR/SGPR/AGPR/LDS/`private_bytes`/`theoretical_waves_per_cu`/`limiting_factor`/`scheduling_mode`/`xcd_swizzle`/`grid_expr_ast`）；无 `eval()` | **`5,408` 条**（5,285 核 + 123 调优）；`waves>0`: **`4,718`**；800 个 `.co` 重扫：**`agpr>0=261`**、**`private_bytes>0=197`**；`wave_quantized=4,898`、`persistent_tile=295`、`persistent_ticket=215`、`xcd_swizzle=12` |
| `memory_patterns` | `extract_memory_patterns()` (`L4441`) | 推断 `global_load_pattern`/`global_store_pattern`（`coalesced`/`strided`/`gather(K)`/`broadcast`）、`lds_xor_swizzle`、`weight_preshuffle`、`kv_layout` 及置信度（`source_verified`/`disasm_heuristic`） | **`2,472` 条**（`preshuffle=801`、`gather_or_moe=1,633`、`kv_or_mla=119`；细项含 `lds_xor_swizzle=355`、`mla_compressed_kv=47`、`paged_5d_kv=72`） |
| `graph_capture_and_jit` | `extract_graph_capture_and_jit()` (`L4565`) | AST 安全提取 `capture_mode`、`capture_buckets`、`pad_strategy`、`fusion_passes`（4 项融合开关）、`jit_inventory` 及可选 replay/eager launch 周期 | `capture_mode=piecewise`、**`67` buckets**（`[1..512]`）、`pad_strategy=pad_to_next_bucket`、`jit_inventory=160` |
| `extraction_disclosures`（伴随） | `build_extraction_disclosures()` (`L3679`) | 显式标注静态离线提取无法观测的边界（动态 MoE 路由、热降频、背景拥塞、NIC/Switch 固件、JIT 特化、KV 碎片） | **`6` 条** `hsim.execution_disclosure.v1` |

> **实测性能**：基于镜像直出 `sglang-rocm_v0.5.19-rocm700-mi30x-20260915_gfx942_2ff42d`（含内嵌 `dryrun/sglang_srt_src.tar.gz`、`dispatch_tables.json`、`golden_dispatch.json` 及 12 个 CPU AOT Triton blockscale GEMM `.co`），`--upgrade-catalog` 耗时约 `2.5 s`；`KernelLockTable` 4 阶段全量锁定 `81/81` 算子（`0` unresolved，Golden 校验 `62/62 = 100%`）。

### 3.3 跨生态适配器、安全解包白名单与 `KernelStore` O(1) 索引

1. **多框架与多 GPU 适配器**（`tools/ingest_adapters.py`, `ADAPTERS_VERSION = "2.0.0"`）：
   - `FrameworkAdapter` 协议：`SGLangAdapter`（`L463`）与 `VllmAdapter`（`L560`，解析 `EngineArgs`、`CompilationConfig`、`cudagraph_capture_sizes`、Triton MoE `configs/E=*,N=*.json` 与 `deepep_low_latency`）。
   - `GpuBackendAdapter` 协议：`AmdgcnBackendAdapter`（`L1045`，`gfx942`/`gfx950`）与 `CudaBackendAdapter`（`L1139`，Hopper `sm_90` / Blackwell `sm_100`），内置 `SASS_TO_HTR_OP_MAP`（`L98-115`：`LDG→LD`、`STG→ST`、`ATOMG/REDG→ATOMIC`、`BAR.SYNC→BARRIER`、`WGMMA/HMMA/MMA→MFMA`、`CP.ASYNC→ASYNC`、`TMA/UTMA→SDMA`、`DEPBAR→WAITCNT`、`EXIT→EXIT`），统一输出 `hsim.image_catalog.v2` 与 `.htr`/`.htrb` 资产。

2. **安全解包与白名单网关**（`tools/safe_catalog_unpack.py`）：
   - 严防路径穿越与恶意包：拒绝绝对路径、NUL 字节、`..`、符号链接、硬链接、FIFO 与设备节点；每个文件经 `os.path.realpath(dest).startswith(os.path.realpath(dest_dir) + os.sep)` 强约束。
   - **扩展名白名单**（`safe_catalog_unpack.py:39-42`）：`ALLOWED_EXTS = {".json", ".co", ".hsaco", ".htr", ".htrb", ".txt", ".md"}`，并额外允许精确路径 `dryrun/sglang_srt_src.tar.gz`（`_ALLOWED_DRYRUN_ARCHIVES`）。
   - 资源上限：`MAX_FILES = 20000`、`MAX_SINGLE_FILE_BYTES = 1024 MB`、`MAX_TOTAL_UNCOMPRESSED_BYTES = 8192 MB`。
   - 完整保留所有 v2 字段（`_V2_CATALOG_SECTIONS`：`compat_schemas`、`gpu_backend`、`gpu_backend_spec`、6 大域、`extraction_disclosures`、`parallel_binding`、`model_spec`）。

3. **`KernelStore` O(1) 延迟索引与 v1 兼容升级**（`modules/kernel_isa/src/kernel_store.py`）：
   - `_ensure_v2_catalog_defaults()`（`kernel_store.py:308-375`）：加载 `hsim.image_catalog.v1` 或缺字段旧目录时，自动补齐空 v2 容器并向 `compat_disclosures` 写入 `CODE_CATALOG_V1_COMPAT_UPGRADE`（`info` 级）。
   - **四级 O(1) 延迟哈希索引**（`_index_section_entries()` / `_lookup_indexed_entry()`，`kernel_store.py:386-435`）：首次查询 `lookup_kernel_geometry(kernel_id)` 或 `lookup_kernel_memory_pattern(kernel_id)` 时按 `(id(entries), len(entries))` 惰性构建 `exact` → `lower` → `base_lower` → `stem_lower`（剥离 `.co`/`.hsaco`/`.htr`/`.htrb`/`.cubin`/`.ptx` 后缀）四级字典，实测 1,000 次查询仅 **`0.0052 s`**。
   - 配套查询接口：`lookup_memory_regions()`、`lookup_comm_micro_mechanisms()`、`lookup_stream_event_graph()`、`lookup_graph_capture_and_jit()`、`lookup_capture_buckets()`。

### 3.4 `_hydrate_bundle_from_catalog_v2()` 精确水合逻辑伪码

`orchestrator/pipeline.py::_hydrate_bundle_from_catalog_v2()`（`L267-436`）在 Stage 1 构建完 `FrameworkBundle` 后运行，遵循**“补空不覆写实时符号追踪值”**原则，并在 Round 13 修复了两项关键真实镜像精度 Bug（活跃 MoE 核精准匹配、披露字典结构化合并）：

```python
# orchestrator/pipeline.py::_hydrate_bundle_from_catalog_v2() & _resolve_active_persistent_moe_scheduling()
def _hydrate_bundle_from_catalog_v2(bundle, catalog_dir):
    ks = KernelStore.load(catalog_dir, include_builtin=False)   # 惰性索引加载，非 v2 自动补默认壳

    # 1. comm_micro_mechanisms: 递归补齐缺失/None/空容器键 (_fill_missing_dict)
    fill_missing(bundle.framework_profile["comm_micro_mechanisms"], ks.lookup_comm_micro_mechanisms())
    fill_missing(bundle.execution_graph["comm_micro_mechanisms"],   ks.lookup_comm_micro_mechanisms())

    # 2. graph_capture_and_jit: 保留实时 symbolic_tracer 优先权，仅补齐空字段与 67 capture_buckets
    gcj = ks.lookup_graph_capture_and_jit()
    if not gcj.get("capture_buckets") and (buckets := ks.lookup_capture_buckets()):
        gcj["capture_buckets"] = buckets
    fill_missing_both(bundle, "graph_capture_and_jit", gcj)

    # 3. kernel_geometry_summary & 活跃核精准匹配的 persistent_moe_scheduling（Round 13 修复）
    kg_summary = ks.catalog_meta["kernel_geometry_v2"]["summary"]
    fill_missing_both(bundle, "kernel_geometry_summary", kg_summary)
    pms = _resolve_active_persistent_moe_scheduling(bundle, ks, kg_summary)
    #   优先级 1: 遍历活跃 MoE op 的 bound_co/kernel_id 调用 ks.lookup_kernel_geometry(kid)
    #             若命中 persistent_tile/persistent_ticket -> enabled=True
    #             （防止镜像级 5,408 核里含 510 个无关 persistent GEMM 误让 0/23 AITER FMoE 启用 persistent_ticket!）
    #   优先级 2: 检查活跃 moe_a2a_backend/moe_backend 是否包含 megamoe/flydsl_megamoe/flydsl
    #   优先级 3: 若活跃 MoE 核已命中且均非 persistent -> 显式锁定 mode="wave_quantized", enabled=False
    #   优先级 4: 尊重 kg_summary 中显式声明的 persistent_moe_scheduling / moe_scheduling_mode
    #   优先级 5: 默认 wave_quantized, enabled=False（绝不凭全镜像计数打开 persistent 缓解）
    fill_missing_both(bundle, "persistent_moe_scheduling", pms)

    # 4. stream_event_graph: 仅在两侧皆无效时整体拷入；否则仅补充缺失 overlap_summary 且绝不覆写用户显式开关
    cat_seg = ks.lookup_stream_event_graph()
    if valid(cat_seg):
        if not valid(eg.get("stream_event_graph")) and not valid(prof.get("stream_event_graph")):
            eg["stream_event_graph"] = prof["stream_event_graph"] = deepcopy(cat_seg)
        elif len(live_seg["streams"]) < len(cat_seg["streams"]):
            fill_overlap_summary_except(live_seg, cat_seg["overlap_summary"], explicit_overlap_overrides)

    # 5. memory_topology.regions
    fill_regions_if_empty(bundle, ks.lookup_memory_regions())

    # 6. 结构化合并 hsim.execution_disclosure.v1（Round 13 修复：拒绝当 raw list 覆盖）
    #    _normalize_disclosure_group() 兼容 summary dict / 单条 entry dict / iterable
    merged_list = merge_disclosures(
        normalize(bundle.provenance.get("execution_disclosures")),
        normalize(bundle.execution_disclosures),
        normalize(ks.compat_disclosures),
        normalize(ks.catalog_meta.get("extraction_disclosures")),
    )
    merged_summary = summarize_disclosures(merged_list)   # 重算 count, by_stage, by_kind, by_severity, by_direction
    bundle.provenance["execution_disclosures"] = merged_summary
    bundle.execution_disclosures = merged_summary
```

### 3.5 本层当前不足与下一步改进

1. **无 `llvm-objdump` 时 `.co` 反汇编受限**：当前 `cmd_upgrade_catalog()` 可通过内置 ELF `.note`/msgpack 解析回填 `vgpr_count`/`sgpr_count`/`agpr_count`/`lds_bytes`/`private_bytes`，但在无 ROCm 工具链的离线宿主上无法对二进制指令流做完整反汇编，`memory_patterns` 中部分记录仍依赖文件名/符号启发式（`disasm_heuristic` 而非 `source_verified`）。**下一步**：引入轻量级纯 Python AMDGCN 解码器子集覆盖核心 `global_load`/`ds_read`/`s_barrier`/`mfma` 指令模式判定。
2. **静态源码扫描与动态 JIT 盲区**：Triton / FlyDSL / CuteDSL 在运行期按真实形状、环境变量与硬件型号触发 JIT 特化，容器镜像内可能不存在未预热的 `.co`/`.cubin`；同样，`graph_capture_and_jit` 的 `replay`/`eager` 周期若未从微基准回填，仍为空值（依赖 L4 默认）。**下一步**：将 Tier-2 `model-bind` 自动化与运行期 `rocprofv3` / `cuobjdump` 回流打通，逐步降低 `jit_specialization_runtime_determined` 未知占比。
3. **非 SGLang 框架与真实 CUDA 镜像验证覆盖**：目前 `symbolic_tracer.py` 仅深度支持 SGLang DeepSeek V2/V3 前向；`VllmAdapter` 与 `CudaBackendAdapter`（`sm_90`/`sm_100`）已通过离线契约测试（`5/5 OK`），但尚未在真实大型 vLLM 生产容器镜像与真机 Hopper/Blackwell 集群完成端到端精度对标。**下一步**：补齐 `VllmSymbolicTracer` 与至少 1 份真实 `sm_90` 镜像目录的回归对拍。
4. **静态提取边界的动态数据接入**：`extraction_disclosures` 中披露的 6 类静态不可见维度（MoE 动态路由偏斜、热降频、多租户拥塞、NIC/Switch 固件、JIT 特化、KV 碎片）需依托真机 [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md) §7 B1–B7 与真实 Trace 采集接口持续闭环收敛。

---


