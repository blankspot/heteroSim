# HeteroSim 推理镜像提取架构设计文档与跨框架/跨 GPU 适配指南

> **文档版本**：v1.3（对应 `tools/hsim_image_ingest.py` `v1.12.0`）  
> **适用对象**：后续适配新推理框架（vLLM / TensorRT-LLM / 新版 SGLang）、新 GPU 架构（AMD `gfx950` / NVIDIA Hopper & Blackwell / 自研 NPU）的工程师与 AI Coding Agent  
> **核心理念**：**契约稳定，提取器可替换（Contract-First, Extractor-Pluggable）** —— 下游仿真器只依赖标准目录契约（`image_catalog.json` + `kernel_store.json` + `co/*`），并不要求所有镜像都由当前 `hsim_image_ingest.py` 自动提取。

---

## 1. 背景、定位与现状边界

`tools/hsim_image_ingest.py`（当前约 4,773 行，零外部依赖单文件）用于在**无 GPU 的离线 CPU 环境**中，从推理 Docker 镜像（或本地 rootfs）提取算子二进制、通信内核、Host 侧 launch 参数与框架默认配置，打包为 `.tar.gz` 上传到 HeteroSim Web UI，供 L1–L4 仿真与 Scale-Up IO 协同仿真消费。

### 1.1 为什么现在变得复杂？
当前的自动化脚本实际是在单个目标栈上逐步打磨出来的：
- **推理框架**：`sglang` `0.5.19.dev20260915`（`/sgl-workspace/sglang`）
- **GPU 与工具链**：AMD Instinct MI300X（`gfx942`），ROCm 7.0.0（`hipcc` / `clang-offload-bundler` / `llvm-readelf` / `llvm-objdump`）
- **算子/通信栈**：AITER（`.co` + 调优 CSV + FlyDSL `0.3.2`）+ MORI（EPv1 `src/ops/kernels/ep_common.hip` 运行时 JIT + `tuning_configs/*.json` + EPv2）+ RCCL

由于现代推理镜像同时包含预编译 `.co`、嵌套在 `.so/.a` 里的 `.hip_fatbin` / CCOB(zstd)、**运行时才用 `hipcc` 编译的 HIP 源码（MORI EPv1）**、**运行时才用 MLIR 编译的 Python DSL（FlyDSL）**，以及分散在 `.py/.cpp/.cuh/.csv/.json` 里的 grid/block 调优参数，单一自动化脚本耦合了大量路径、宏和解析规则。

### 1.2 本文档解决什么问题？
1. 明确**下游仿真器真正消费的最小标准契约**（无论用自动脚本、AI Agent 还是人工写 50 行 Python 构造，只要符合契约即可直接驱动全部仿真链路）。
2. 完整拆解当前 `hsim_image_ingest.py` `v1.11.0` 的内部流水线与**强耦合点清单**。
3. 提供适配 **vLLM / TensorRT-LLM** 与 **AMD `gfx950` / NVIDIA CUDA / 自研 NPU** 的具体映射方案。
4. 提供可直接执行的 **AI / 人工手动提取 SOP、Docker 探测命令、Prompt 模板与真实踩坑矩阵**。

### 1.3 模型 Shape、全并行拓扑与单次提取机制（`v1.11.0`）
在跨模型与跨框架适配时，需明确区分“**模型结构维度**”与“**镜像提取资产**”两条输入：
- **模型 shape 来源（不需要权重文件，也不从 SGLang 源码提取）**：
  - `--model` 可以是内置预设（与 `modules/framework_graph/src/adapter.py` 的 `BUILTIN_MODELS` 对齐），也可以是任意模型的 HuggingFace `config.json`（仅约 2 KB 文本，**无需 `*.safetensors` 权重**）。
  - 镜像中的 SGLang/vLLM 源码只提供通用架构与执行策略（HIP Graph、融合开关、调优规则），不包含具体模型维度数字。
- **全并行拓扑与上游产物联动（不限于 EP）**：
  - **直接传参**：支持 `--parallel`（`tp8`、`ep8`、`tp8_ep8`、`dp2_tp4_ep8`、`tp8_pp2`、`auto`）、细分整型参数 `--tp-size`/`--dp-size`/`--ep-size`/`--pp-size`，以及直接粘贴 SGLang/vLLM 启动命令 `--launch-cmd "..."`。
  - **上游产物继承**：支持 `--from-bundle <path>`（读取 `01_framework_bundle.json`、标准 `profile.json` 或 `dryrun_pack` 目录），自动继承模型 shape、并行拓扑、`gfx_arch` 与 L3 DAG 所需的全部 `co_role`（覆盖优先级：`--from-bundle` < `--launch-cmd` < `--parallel` < 显式 `--tp/--dp/--ep/--pp`；无拓扑输入时 Dense 默认 `tp8`、MoE 默认 `ep8`）。
- **单次提取完成（Pass-1 自适应提取 + 自动补全）**：
  - `uses_ep = is_moe && ep_size > 1` 时，按目标 `(ep_size, experts_per_rank, hidden_dim, scale_dim)` 编译 MORI/FlyDSL 通信核并排序调优表；纯 TP / Dense 模式自动跳过 MORI/FlyDSL EP 编译。
  - `uses_tp_allreduce = tp_size > 1 || moe_tp_size > 1` 时，匹配 `N{hidden_dim}` 的 AllReduce 核（如 `allreduce_rmsnorm_N8192.co` / `N7168`）自动提权并保证 Pass-0 打包。
  - 对 `required_glue_roles`（含 `--from-bundle` 中的 `glue_*` 角色）中仍缺失的角色自动执行 CPU-only Triton AOT 编译；并在 `ingest_diagnostics.bundle_role_coverage` 输出覆盖核对结果。
  - `model-bind` 仅保留为可选的事后增量补全入口。
- **与 `dryrun_pack.py` / `modules.framework_graph.cli` 的职责分工（`v1.12.0` 一体化离线打包）**：
  - `hsim_image_ingest.py`（`v1.12.0`）已内置零依赖 `_DRYRUN_L3_HELPER_PY`，在单次 `image-ingest` 中同时输出 L1/L2/IO `.co` 资产与内嵌 `dryrun/{runtime_probe,framework_profile,deepseek_exec_info,dryrun_pack}.json`（含安全的白名单环境变量、`ServerArgs`、HIP Graph buckets 与 `sim_overrides`），适合镜像机与仿真机分离的跨主机单包离线搬运。
  - 上传网关已扩容至 **流式直传 2 GB**（`MAX_FILES=20000`、单文件 `<= 1 GB`、解压总计 `<= 8 GB`），且同时支持上传独立打包的 `dryrun_pack.tar.gz`（`tools/dryrun_pack.py --pack-tar ...`）。
  - L3 仿真器设置 `HSIM_IMAGE_CATALOG_DIR` 后会自动检测并消费 `<catalog_dir>/dryrun/`（前提：框架一致且未显式传 `--dryrun-pack-dir` / `--from-docker` / `--from-rootfs`；显式 `--launch-cmd` 始终优先级最高）。
  - 注意：`dryrun_tracer.py --enable-pytorch-dryrun` 只是 `torch.device("meta")` 下的手工合成 `mm`/`bmm`/`rms_norm` 探针（不执行框架真实 `forward()`，输出标为 `rule_spec_dag` + `trace_metadata_only=True`），并非真实执行轨迹捕获。

---

## 2. 整体架构与下游消费链路

```mermaid
flowchart TD
    subgraph Produce["资产生产层（任选其一，只要输出符合契约）"]
        T1["Tier-1 自动提取<br/>tools/hsim_image_ingest.py image-ingest"]
        T2["Tier-2 按需补全<br/>tools/hsim_image_ingest.py model-bind"]
        Manual["AI Agent / 人工手动构造<br/>按标准契约组装 .tar.gz"]
    end

    subgraph Gate["安全解包与落盘网关"]
        Unpack["tools/safe_catalog_unpack.py<br/>白名单/防越界/禁软链/大小限制"]
        StoreDir["runs/image_catalogs/&lt;catalog_id&gt;/<br/>image_catalog.json + kernel_store.json + co/*"]
        Server["server.ts<br/>/api/image-catalogs/* 上传与下载接口"]
    end

    subgraph Consumers["下游仿真消费层（只认契约，不关心来源）"]
        KS["modules/kernel_isa/src/kernel_store.py<br/>KernelStore + load_host_launch_specs + lookup_*"]
        L3["modules/framework_graph/src/dryrun_tracer.py<br/>L3 DAG 算子图 & Launch 几何"]
        L2["modules/kernel_isa/src/cfg_inspector.py + comm_ir.py<br/>L2 CFG / 循环封顶 / Comm-IR 标注"]
        L1["modules/kernel_isa/src/isa_extractor.py + heterosim_cpu<br/>L1 指令级微架构仿真"]
        IO["modules/kernel_isa/src/comm_htr_builder.py + io_modeling_studio.py<br/>S4-S7 Scale-Up IO 协同仿真"]
        Oracle["modules/kernel_isa/src/cycle_oracle.py<br/>算子周期预测缓存"]
    end

    T1 --> Server
    T2 --> Server
    Manual --> Server
    Server --> Unpack --> StoreDir
    StoreDir --> KS
    StoreDir --> Oracle
    KS --> L3
    KS --> L2
    KS --> IO
    L2 --> L1
```

### 2.1 安全解包网关约束（`tools/safe_catalog_unpack.py`）
所有上传到 `server.ts` 的 `.tar.gz` / `.tgz` / `.zip` / `.json` 均通过 [tools/safe_catalog_unpack.py](../tools/safe_catalog_unpack.py) 强制校验，手工打包时**必须遵守**：
- **允许的文件扩展名**：`.json`、`.co`、`.hsaco`、`.htr`、`.txt`、`.md`（**禁止**放入 `.py`、`.so`、`.bc` 等）。
- **路径安全**：禁止绝对路径、`..` 越界、软链接、硬链接、FIFO 与设备节点。
- **数量与体积上限**：最多 `20000` 个文件、单文件 `<= 1024 MB`、解压总计 `<= 8192 MB`（流式 HTTP 上传上限 `2 GB`）。
- **目录 ID 规范**：`^[a-zA-Z0-9._-]{1,96}$`。

### 2.2 全部下游消费者映射表

| 下游模块 | 调用入口 | 读取的契约字段 | 缺失时的行为 |
|---|---|---|---|
| [kernel_store.py](../modules/kernel_isa/src/kernel_store.py) | `KernelStore.load()` / `select_kernel()` | `kernel_store.json` + `co/*` + `image_catalog.json` | 退回内置 50 个 AITER `.co`，标记 `approx_tile_co` / `missing_co` |
| [kernel_store.py](../modules/kernel_isa/src/kernel_store.py) | `load_host_launch_specs()` / `lookup_*()` | `image_catalog.json["host_launch_specs"]` | 默认合并 `config/io_image_ground_truth.json` 兜底（可通过 `include_io_ground_truth=False` 关闭） |
| [dryrun_tracer.py](../modules/framework_graph/src/dryrun_tracer.py) | `compute_l3_launch_geometry()` | `lookup_aiter_gemm_rule` / `fmoe_rule` / `mla_launch_config` / `mori_launch_config` / `allreduce_launch_config` / `elementwise_threads` | 回落到启发式 CTA / warp 估算 |
| [cfg_inspector.py](../modules/kernel_isa/src/cfg_inspector.py) | `extract_kernel_cfg()` | 自动从 `co/` 父目录推断 `catalog_dir`，调用 `lookup_mori_launch_config` / `lookup_allreduce_launch_config`；读取 ELF 元数据与 DWARF | `rec_source` 回落到 `hsaco_elf_metadata` 或 `user_param` |
| [comm_ir.py](../modules/kernel_isa/src/comm_ir.py) | `annotate_cfg_with_comm_ir()` | `co/*` 解码后的 CFG + `hsaco_meta` + `has_dwarf` + `lds_bytes` | 按 `isa_pattern` 启发式标注，未归属全局访存进入 `unresolved_mem_ops` |
| [io_modeling_studio.py](../modules/kernel_isa/src/io_modeling_studio.py) & [comm_htr_builder.py](../modules/kernel_isa/src/comm_htr_builder.py) | `run_io_cosim_study()` / `build_comm_htr_bundle()` | `mori_ep_staged` 调 `lookup_mori_launch_config()`；`aiter_megamoe_fused` 调 `lookup_flydsl_megamoe_tuning()` | 回落默认 CTA/warp（如 80/128） |
| [cycle_oracle.py](../modules/kernel_isa/src/cycle_oracle.py) | 周期预测缓存键 | `image_catalog.json` 摘要元数据 | 退回无 catalog 默认键 |
| [server.ts](../server.ts) | `/api/image-catalogs/*` | 目录索引、上传、下载 `tools/hsim_image_ingest.py` | — |

---

## 3. 标准数据契约详解（下游真正消费什么）

一个标准 Image Catalog `.tar.gz` 包结构如下：

```text
<bundle>.tar.gz
├── image_catalog.json            # 必填：镜像元信息、S0 通信栈、host_launch_specs、诊断信息
├── kernel_store.json             # 必填：算子与通信核索引（指向 co/* 或 index-only）
├── sglang_kernels_registry.json  # 可选：框架算子注册表快照（UI 展示/追踪）
└── co/                           # 推荐：真实 ELF64 .co / .hsaco 或跨架构 .htr trace
    ├── mori_ep_intranode_dispatch_gfx942_jit.co
    ├── mori_ep_intranode_combine_gfx942_jit.co
    └── ...
```

### 3.1 最小可用包（MVP）
如果只是为了验证一个新框架/新 GPU 的 **IO + CTA 几何仿真**，**只需要以下最小内容**就能立刻跑通 `KernelStore` + `dryrun_tracer` + `io_modeling_studio`：

`image_catalog.json`（最小示例）：
```json
{
  "schema": "hsim.image_catalog.v1",
  "extractor_version": "manual-1.0",
  "pack_kind": "image_ingest",
  "catalog_id": "vllm_rocm70_gfx950_manual",
  "image_ref": "vllm/vllm-openai-rocm:v0.x.y",
  "image_digest": "sha256:...",
  "gfx_arch": "gfx950",
  "pack_mode": "curated",
  "framework": "vllm",
  "versions": { "vllm": "0.x.y", "torch": "2.9.0", "rocm": "7.0.0" },
  "server_args_defaults": {},
  "host_launch_specs": {
    "schema": "hsim.host_launch_specs.v1",
    "target_arch": "gfx950",
    "io": {
      "mori_ep": {
        "present": true,
        "block_num_default": 80,
        "warp_num_per_block": 16,
        "configs_by_mode": {
          "intranode": { "block_num": 80, "warp_num_per_block": 16, "rdma_block_num": 0 }
        },
        "tuning_tables": {
          "files": ["manual_dispatch.json"],
          "dispatch": [
            {
              "gpu_arch": "gfx950", "gpu_model": "mi355x", "kernel_type": "IntraNodeLL",
              "ep_size": 8, "dtype": "fp8", "hidden_dim": 7168, "num_tokens": 32,
              "block_num": 96, "warp_num_per_block": 8, "rdma_block_num": 0,
              "latency_us": 22.1, "bandwidth_gbps": 112.0
            }
          ],
          "combine": []
        }
      },
      "custom_all_reduce": {
        "present": true,
        "max_blocks": 36,
        "threads_per_block": 512,
        "two_stage_threshold_bytes": 16777216
      },
      "flydsl_megamoe": { "present": false, "dispatch": [], "combine": [], "stage_configs": {} }
    },
    "compute": {
      "aiter_gemm": { "present": false, "total_rows": 0, "files": [], "rules": [] },
      "aiter_fmoe": { "present": false, "total_rows": 0, "files": [], "default_2stage": true, "median_block_m": 64, "rules": [] },
      "mla_attention": { "present": false, "num_kv_splits_default": 1, "max_kv_splits": 32, "page_size": 1, "threads_per_block": 256 },
      "fused_moe_host": { "present": false, "default_block_m": 64, "block_m_candidates": [16, 32, 64, 128], "ksplit_default": 0 },
      "elementwise_host": { "rmsnorm_threads_per_block": 256, "rope_threads_per_block": 256, "topk_threads_per_block": 256, "quant_threads_per_block": 256 }
    }
  }
}
```

### 3.2 `host_launch_specs` 全量 Schema 约定（`hsim.host_launch_specs.v1`）

**IO 侧（`host_launch_specs.io`）**：
| 子对象 | 关键字段 | 说明 |
|---|---|---|
| `mori_ep` | `present`, `block_num_default`, `block_num_dispatch`, `block_num_combine`, `warp_num_per_block`, `rdma_block_num`, `num_qp_per_pe`, `max_num_inp_token_per_rank`, `max_token_type_size`, `use_external_inp_buf`, `quant_type`, `shmem_heap_gb`, `kernel_types[]`, `configs_by_mode{}`, `tuning_tables{files, dispatch, combine}`, `v2_schedules{schedules, defaults, source_files}`, `hip_launches[]`, `sources[]` | 通用 EP All-to-All（dispatch/combine）参数载体；**适配 DeepEP / NVSHMEM / NCCL EP 时同样可填入这里**（见 §6、§7） |
| `custom_all_reduce` | `present`, `max_blocks`, `threads_per_block`, `two_stage_threshold_bytes`, `quick_reduce_quant_modes[]`, `hip_launches[]`, `sources[]` | TP All-Reduce 1-stage/2-stage 与 block/thread 参数 |
| `flydsl_megamoe` | `present`, `gpu_arch`, `arch_matched`, `files[]`, `dispatch[]`, `combine[]`, `stage_configs{}` | 融合 persistent MoE 调优表与 `TOKEN_BUCKETS` `dispatch_cu` 表 |

> **关键约定**：`mori_ep.tuning_tables.{dispatch, combine}` 中每条记录的 warp 字段必须归一化为 **`warp_num_per_block`**（原始 MORI JSON 中叫 `warp_per_block`；下游兼容两者，但新适配器应直接写 `warp_num_per_block`）。

**`lookup_mori_launch_config()` 的 4 级查找优先级**（定义于 [kernel_store.py](../modules/kernel_isa/src/kernel_store.py#L767-L937)）：
1. **`image_mori_tuning_json`**：`mori_ep.tuning_tables.{dispatch,combine}` 按 `(arch_pen, ep_pen, kt_pen, h_pen, dt_pen, tok_under_pen, tok_dist)` 精确打分；
2. **`image_host_mori`**：`mori_ep.configs_by_mode`（按 `ngpu<=8` / `prefill` 选 `intranode` / `internode` / `low_latency` / `default`）；
3. **`image_mori_v2_schedule`**：`mori_ep.v2_schedules.schedules`（按 `arch` 匹配 `_MI355X_SCHEDULE` / `_MI325X_SCHEDULE` / `_MI308X_SCHEDULE` 与 `max_tokens`）；
4. **`image_flydsl_tuning`**：`flydsl_megamoe.{dispatch,combine}` 按 token bucket 兜底。

**Compute 侧（`host_launch_specs.compute`）**：
| 子对象 | 关键字段 | 消费逻辑 |
|---|---|---|
| `aiter_gemm` | `present`, `total_rows`, `files[]`, `rules[{m, n, k, splitk, block_m, kernel_name}]` | `lookup_aiter_gemm_rule(M, N, K)` 要求 `n==N && k==K`，按 `|m-M|` 选最近规则 |
| `aiter_fmoe` | `present`, `total_rows`, `files[]`, `default_2stage`, `median_block_m`, `rules[{token, model_dim, inter_dim, expert, topk, block_m, ksplit, run_1stage, kernel_name}]` | `lookup_aiter_fmoe_rule` 先按 `model_dim`/`inter_dim` 精确匹配，无命中回落 `median_block_m` |
| `mla_attention` | `present`, `num_kv_splits_default`, `max_kv_splits`, `page_size`, `threads_per_block`, `qo_tile`, `kv_tile`, `sources[]` | `lookup_mla_launch_config(M, seq_len)`（`M > 64` 强制 `splits=1`） |
| `fused_moe_host` | `present`, `default_block_m`, `block_m_candidates[]`, `doweight_stage1`, `use_nt`, `ksplit_default`, `sources[]` | `aiter_fmoe` 无 CSV 规则时的 fallback |
| `elementwise_host` | `rmsnorm_threads_per_block`, `rope_threads_per_block`, `topk_threads_per_block`, `quant_threads_per_block`, `sources[]` | 按 op 名/类型返回 `(threads_per_block, detail)` |

### 3.3 `kernel_store.json`（`hsim.kernel_store.v1`）与选核打分
每条 `KernelStoreEntry` 关键字段：
- **必填身份**：`id`, `filename`, `arch`（如 `gfx942`/`gfx950`/`sm_90`/`shared`）, `role`, `precision`, `source`
- **二进制定位**：`rel_path`（通常 `co/<filename>`）, `has_binary`, `size_bytes`, `sha256`, `symbol`
- **Tile / Attention 特征**：`tile_m`, `tile_n`, `tile_k`, `split_k`, `head_dim`, `q_seqlen`, `gqa_ratio`
- **ELF Launch 元数据**：`max_flat_workgroup_size`, `reqd_workgroup_size[]`, `kernarg_segment_size`, `waves_per_block`
- **扩展诊断**：`extra`（如 `has_dwarf`, `lds_bytes`, `vgpr_count`, `sgpr_count`, `kernels[]`, `source_kind`, `compile_elapsed_s`）

**标准 `role` 枚举**（来自 `infer_kernel_metadata()` 与 `_op_to_canonical_role()`）：
- **通信类**：`mori_comm`（所有 EP dispatch/combine/alltoall/megamoe/deepep 共用角色！）、`comm_allreduce`、`allreduce_rmsnorm`、`allreduce_rmsnorm_qnt`
- **计算主算子**：`gemm_{fp8,bf16,fp4,fp6,int8,int4}`, `gemm_fp8_skinny`, `fmoe_{fp8,bf16,int8,int4}` (及 `_s1` / `_s2`), `mla_decode`, `mla_decode_mtp`, `fmha_prefill`, `paged_attn`, `topk`
- **胶水算子**：`glue_rmsnorm`, `glue_rope_kv`, `glue_moe_align`, `glue_quant`, `glue_sampler`, `glue_other`, `other`

**`select_kernel()` 打分规则**（[kernel_store.py](../modules/kernel_isa/src/kernel_store.py#L463-L561)）：
1. 架构门控：`e.arch == target_arch` 或 `"shared"`；
2. 角色兼容分：`r_compat * 50.0`（精确匹配 `50`，近似兼容如 `fmoe_fp8`←`fmoe_fp8_s1` 得 `42.5`）；
3. 基础加分：精确架构 `+12`（`shared` `+4`）、有本地二进制 `+25`、非 builtin `+6`、精确精度 `+15`（glue/topk `+8`）；
4. 通信类 `mori_comm` 专属打分：
   - 含 `gatherfragments` / `umbp` 噪音核：`-35`；
   - 含 EP dispatch/combine 关键词：`+18`；匹配请求 phase（`dispatch`/`combine`）：`+30`（反向 `-20`）；
   - `op_name` 含 `flydsl`/`megamoe`：`flydsl_mlir_jit_co` `+28` / 非 FlyDSL `-10`；
   - `op_name` 含 `mori`（且非 FlyDSL）：`mori_hipcc_jit_co` `+20` / FlyDSL `-10`（确保多核 TU 即使被标记为 `fp8` 也不被 `bf16` 的 FlyDSL 抢走）；
   - 其它情况：`mori_hipcc_jit_co` `+12` / FlyDSL `+4`。

### 3.4 `co/*` 二进制与跨架构 `.htr` 要求
- **AMDGPU 路径**：必须是 **unbundled 原始 ELF64**（magic `\x7fELF`，不能是 `__CLANG_OFFLOAD_BUNDLE__` 或 `CCOB` 压缩包）。推荐含：
  - `NT_AMDGPU_METADATA`（提供 VGPR/SGPR/AGPR/LDS/kernarg/max_flat_workgroup_size）
  - `.debug_*` DWARF 段（使 `comm_ir.py` 走 `provenance="dwarf_inline"`, `confidence="high"`）
- **非 AMDGPU（CUDA / NPU）快速路径**：`safe_catalog_unpack.py` 允许 `.htr` 扩展名；新架构可先将反汇编/IR 翻译成 HeteroSim `.htr` 文本 trace 放进 `co/`，无需立刻重写 `isa_extractor.py` 的二进制解码器。

---

## 4. 当前 `tools/hsim_image_ingest.py` (`v1.11.0`) 内部流水线拆解

`hsim_image_ingest.py` 采用**“宿主机外壳 + 4 段嵌入式纯 Python 字符串注入容器执行”**设计（零第三方依赖，方便从 Web UI 一键下载单独运行）：

| 常量名 | 职责 |
|---|---|
| `resolve_ingest_target_spec()` / `load_upstream_bundle_context()` / `parse_launch_cmd_topology()` | 宿主机端统一解析 `--model`（预设或 HF `config.json`）、全并行拓扑（`--parallel` / `--tp-size` / `--dp-size` / `--ep-size` / `--pp-size` / `--launch-cmd`）以及 `--from-bundle` 上游产物中的 `gfx_arch` 与 `co_role` 清单（零宿主机路径泄露） |
| `_FATBIN_HELPER_PY` | 解析 AMDGPU MsgPack 元数据（`_mp_unpack`）、检测 `.hip_fatbin`/`.rocm_fatbin`/`.hip_fatbin_data`、解包非压缩 `__CLANG_OFFLOAD_BUNDLE__`、解压 `CCOB` (zstd) 块、调用 `roc-obj-extract` / `clang-offload-bundler` |
| `_HOST_SPEC_HELPER_PY` | 扫描源码树提取 `hsim.host_launch_specs.v1`：MORI `tuning_configs/*.json`（按目标 `ep_size` / `hidden_dim` 排序截断、realpath 去重、`warp_per_block` 归一化）、`moriep.py` `EpDispatchConfig`、MORI v2 Python schedules、`mega_moe_config.py` `stage_configs`、Custom AR `.cuh` `kMaxBlocks`、`launch.cpp` `reg.Launch`、AITER GEMM/FMoE CSV、MLA / Elementwise 线程数 |
| `_CONTAINER_INGEST_PY` | 在容器内运行 Pass-1 全量扫描 Step 1–5（版本探测、S0 通信栈盘点、ServerArgs AST、算子注册表、`.co`/`.so`/`.a` 扫描解包、MORI `hipcc` 离线编译、参数化 FlyDSL `COMPILE_ONLY=1` 离线编译、缺失 `glue_*` CPU-only Triton AOT 补全、3-Pass 精选打包） |
| `_CONTAINER_BIND_PY` | 可选 Tier-2 `model-bind`：针对 `missing_kernels.json` 按关键词定向回填 `.co` 与参数化 CPU Triton AOT 编译 |

### Pass-1 容器内执行流
1. **Step 1 / 1b**：探测框架与 ROCm 版本、S0 通信栈 8 项清单（`comm_inventory`）、按 `(target_ep_size, target_hidden_dim)` 执行 `extract_host_launch_specs()` 提取全部 Compute & IO 参数。
2. **Step 2**：纯 AST 解析 `ServerArgs` 默认值（兼容旧版 `server_args.py` 与新版 `srt/arg_groups/fields/*.py`）与算子注册表，**不 import GPU 模块**。
3. **Step 3 / 3b / 3c**：
   - 遍历 `.co`/`.hsaco` 与 `.so`/`.a`，按 `TARGET_ARCH` 过滤并解包 fatbin TU；
   - **MORI EPv1 / FlyDSL 离线编译（已按并行拓扑自适应）**：仅在 `uses_ep = is_moe && ep_size > 1` 时编译 MORI `hipcc --genco -g -O2` 双 TU 与 FlyDSL 4 个参数化 `.co`（彻底绕过 `rocminfo`）；纯 TP / Dense 模式自动跳过并在 `ingest_diagnostics` 记录跳过原因；
   - **Step 3c Pass-1 Triton AOT（可用 `--no-triton-aot` 关闭）**：扫描完候选 `.co` 后，对 `required_glue_roles`（含 `--from-bundle` 中的 `glue_*` 角色）中仍缺失的角色，直接按 `model_spec` shape 在 CPU 上编译出 Triton `.co` 并加入候选队列。
4. **Step 4**：3-Pass 打包（`role` → `shape` → `fill`）；Pass 0 强制优先打包所有 `mori_hipcc_jit_co`、`flydsl_mlir_jit_co`、`triton_aot`、`uses_tp_allreduce` 下匹配 `N{hidden_dim}` 的 AllReduce 核，以及每个 `(role, precision)` 至少 2 个真实 `.co`；若提供了 `--from-bundle`，同步计算并打印 `bundle_role_coverage`。
5. **Step 5**：输出 `image_catalog.json`（含 `model_spec` 与 `triton_aot_attempts`）、`kernel_store.json`、`sglang_kernels_registry.json` 与 `co/*` 到 `.tar.gz`，并 `chown` 回宿主机用户 UID/GID。

---

## 5. 当前强耦合点审计（Coupling & Technical Debt Audit）

在开始适配新框架或新 GPU 之前，应先了解目前哪些地方**写死**了 `SGLang + AITER + MORI + AMDGPU`：

| 耦合位置 | 写死的内容 | 影响新框架/新 GPU 的表现 | 建议解耦方案 |
|---|---|---|---|
| `tools/hsim_image_ingest.py` `_CONTAINER_INGEST_PY` | 搜索目录写死 `sglang` / `aiter` / `mori` / `deep_ep`；ServerArgs AST 只认 `srt/arg_groups/fields/*.py` 和 `server_args.py` | 遇到 `vllm` 时 `server_args_defaults` 为空，注册表少 | 抽离 `FrameworkAdapter` 接口（`detect()`, `extract_args()`, `extract_registry()`, `extra_search_roots()`） |
| `tools/hsim_image_ingest.py` `_HOST_SPEC_HELPER_PY` | 正则写死 `EpDispatchConfig`、`mega_moe_config.py`、AITER CSV 列名、Custom AR `kMaxBlocks` | 无法自动识别 vLLM `EngineArgs`、`DeepEP`、`NCCL`、`FlashInfer` 调优配置 | 保留通用 schema `hsim.host_launch_specs.v1`，各框架解析器输出同一套 JSON 字段 |
| `tools/hsim_image_ingest.py` `_FATBIN_HELPER_PY` & Step 3b | 只解析 AMDGPU `.hip_fatbin`/`CCOB`/`NT_AMDGPU_METADATA`；编译命令写死 `hipcc --genco` 与 FlyDSL MLIR | NVIDIA `.nv_fatbin`/`.cubin` 无法识别，NPU 工具链不适用 | 抽离 `GpuBackend` 接口（`unbundle_fatbin()`, `inspect_metadata()`, `offline_compile_comm()`） |
| `tools/hsim_image_ingest.py` Step 3b/3c (FlyDSL/MORI/Triton) | **已解耦（`v1.11.0`）**：模型 shape 与并行拓扑已改为由 `--model` / `--parallel` / `--tp-size` / `--dp-size` / `--ep-size` / `--pp-size` / `--launch-cmd` / `--from-bundle` 驱动；未传参时 MoE 默认 `ep8`、Dense 默认 `tp8` | 仅当需要不同于默认 `max_tok_per_rank=4096` 或 `block_num` 时需继续扩展 | 可按需追加 `--max-tok-per-rank` |
| `tools/hsim_image_ingest.py` 末尾 | `tools/hsim_image_ingest.py` 中 4 个子脚本内联为原始字符串，`def infer_meta` 与 `kernel_store.py` 存在两份实现 | 改规则容易漏改一处、单文件近 5000 行难维护 | 长远建议拆为 `tools/ingest_core/` 模块 + 构建脚本拼装单文件供 UI 下载 |
| `modules/kernel_isa/src/cfg_inspector.py` & `isa_extractor.py` | 仅解码 CDNA3/CDNA4 二进制指令与 `NT_AMDGPU_METADATA` | NVIDIA SASS / NPU 指令需先走 `.htr` 或新增解码器 | 双轨制：短期 `.htr` 直通；长期新增 `sass_extractor.py` |
| `modules/kernel_isa/src/io_image_extractor.py` | `config/io_image_ground_truth.json` 是特定镜像快照，被 `load_host_launch_specs` 默认作为 fallback 合并 | 调试新镜像时若不传 `include_io_ground_truth=False`，可能混入旧 MI300X/MI355X 数据 | **调试新镜像时务必用 `include_io_ground_truth=False` 做纯净验证** |
| `modules/microarch/heterosim_cpu` | `--arch mi300x` `fast` 模式单 CU 限制 `waves_per_cu=8`（`-hf` 支持 `32`） | 调优表中的 `wpb=10` / `wpb=16` 在裸 `fast` 模式会报 `workgroup waves > waves_per_cu (8)` | `cfg_inspector` 与 `microscope.py` 在 `cycle` 模式或 `waves_per_cta > 8` 时已自动映射至 `-hf`（32 waves/CU） |

### 推荐的未来插件化目录（演进参考）
```text
tools/ingest/
├── core/               # 契约校验、tar.gz 打包、3-Pass 选择、DWARF/ELF 通用工具
├── frameworks/
│   ├── sglang.py       # SGLang ServerArgs / moriep.py / registry
│   ├── vllm.py         # vLLM EngineArgs / all2all_utils / fused_moe / attention
│   └── trtllm.py       # TensorRT-LLM 配置与 plugin 元数据
└── backends/
    ├── amdgcn.py       # ROCm .hip_fatbin / CCOB / hipcc / FlyDSL
    ├── cuda.py         # .nv_fatbin / cuobjdump / nvcc / PTX->HTR
    └── htr_only.py     # 通用 NPU / 其他 GPU 的 .htr 占位与人工导入
```

---

## 6. 新推理框架适配指南（vLLM / TensorRT-LLM / 新版 SGLang）

适配一个新推理框架，**不需要重写仿真器**，只需回答 5 个问题并填入标准契约：

### 6.1 框架关键组件对照表

| 提取维度 | SGLang (当前已适配) | vLLM (ROCm / CUDA) | TensorRT-LLM | 目标契约字段 |
|---|---|---|---|---|
| **启动参数默认值** | `srt/arg_groups/fields/*.py` + `server_args.py` | `vllm/engine/arg_utils.py` (`EngineArgs` / `AsyncEngineArgs`) + `vllm/config/*.py` | `tensorrt_llm/llmapi/llm_args.py` / `build_config.py` | `image_catalog.json["server_args_defaults"]` |
| **EP All-to-All 通信** | `token_dispatcher/moriep.py` + MORI `tuning_configs/*.json` | `vllm/distributed/device_communicators/all2all.py` + `mori` / `deepep` / `pplx` / `flashinfer` 后端 | `cpp/tensorrt_llm/kernels/moeAllToAllKernels` / NCCL / NVSHMEM | `host_launch_specs.io.mori_ep` + `kernel_store.json` (`role="mori_comm"`) |
| **TP All-Reduce** | AITER `custom_all_reduce` / `quick_all_reduce` | `vllm/distributed/device_communicators/custom_all_reduce.py` + `csrc/custom_all_reduce.cuh` | `cpp/tensorrt_llm/kernels/customAllReduceKernels.h` | `host_launch_specs.io.custom_all_reduce` + `role="comm_allreduce"` |
| **融合 MoE / Persistent 核** | AITER FlyDSL `mega_moe` + `flydsl_gfx950_*.json` | `vllm/model_executor/layers/fused_moe/` (AITER / Triton / Cutlass / FlashInfer) | TRT-LLM Cutlass / FP8 / NVFP4 MoE plugins | `host_launch_specs.io.flydsl_megamoe` & `compute.aiter_fmoe` |
| **GEMM / Attention 调优表** | `aiter_meta` CSVs (`tuned_gemm`, `tuned_fmoe`) + MLA host | `vllm/model_executor/layers/fused_moe/configs/*.json` (Triton MoE) + `aiter_meta` (ROCm) + FlashAttn/MLA backend | TRT engine timing cache / plugin tactics | `host_launch_specs.compute.{aiter_gemm, aiter_fmoe, mla_attention}` |
| **预编译算子库位置** | `/sgl-workspace/aiter/hsa/<arch>/*.co`, `sgl_kernel/*.so` | `vllm/_C.abi3.so`, `vllm/_moe_C.abi3.so`, `vllm/_rocm_C.abi3.so`, `aiter`, `flash_attn` | `libnvinfer_plugin_tensorrt_llm.so`, `libth_common.so` | `kernel_store.json` + `co/*` |

### 6.2 适配 vLLM 的最短落地步骤
1. **先跑通探查**：确认镜像里装的是哪套 MoE 与通信后端（`rocm` 线通常复用 `aiter` + `mori`；`cuda` 线通常是 `deep_ep` + `flashinfer` + `nccl` + `vllm/_C*.so`）。
2. **提取 `EngineArgs`**：用 Python `ast` 解析 `vllm/engine/arg_utils.py` 和 `vllm/config/` 里的 dataclass 字段默认值，写入 `server_args_defaults`。
3. **复用/提取调优表**：
   - 若 vLLM-ROCm 镜像自带 `aiter` 和 `mori`：可直接复用现有 `_HOST_SPEC_HELPER_PY`（只需把 `vllm` 的安装路径加入 `search_roots`）！
   - 若是 vLLM Triton MoE：扫描 `vllm/model_executor/layers/fused_moe/configs/E=*,N=*,device_name=*.json`，把 `(BLOCK_SIZE_M, num_warps, num_stages)` 转换为 `compute.aiter_fmoe.rules[]`（`block_m = BLOCK_SIZE_M`）。
4. **登记通信与计算核**：
   - 将 EP All-to-All kernel 统一标记 `role="mori_comm"`（并在 `filename`/`symbol` 中保留 `dispatch` 或 `combine` 字样以触发正确的 phase 匹配）；
   - 将 Custom AR kernel 标记 `role="comm_allreduce"`（带 rmsnorm 标记 `allreduce_rmsnorm`）。

---

## 7. 新 GPU 架构适配指南（AMD `gfx950` / NVIDIA CUDA / 其他 GPU）

### 7.1 AMD Instinct MI355X (`gfx950`) — 增量适配清单
已有基础几乎可直接复用，仅需关注以下 4 处差异：
1. **编译参数**：`--offload-arch=gfx950` + `-DHIP_ENABLE_GFX950_OCP_BUILTINS=1`；FlyDSL 环境变量 `CU_NUM=256`，FP8 dtype 切换为 `torch.float8_e4m3fn`（CDNA3 `gfx942` 是 `fnuz`，CDNA4 `gfx950` 是 OCP `e4m3fn`）。
2. **调优表优势**：镜像中的 `flydsl_gfx950_mi355x_IntraNode_ep8.json` 与 `mega_moe_config.py` 正是为 `gfx950` 原生准备的，可直接命中 `arch_matched=True`。
3. **LDS / Occupancy 变化**：CDNA4 每 CU 为 `160 KiB` LDS（CDNA3 为 `64 KiB`），`comm_ir.py` 中 154 KiB 警告逻辑对融合 MegaMoE 准确，对 standalone FlyDSL intranode（0/64B LDS）已通过 `has_meta` 分支豁免。
4. **打包检查**：确认 `TARGET_ARCH="gfx950"` 下跳过 `gfx942` `.co`，并检查 `mori/python/mori/ops/tuning_configs/gfx950_*.json` 是否正确归一化。

### 7.2 NVIDIA Hopper (`sm_90`) / Blackwell (`sm_100`) — 双阶段路线
**阶段 A（快速跑通，不改 C++ 引擎）**：
1. **工具链提取**：在 CUDA 镜像（CPU-only 即可）用 `cuobjdump -lelf <lib>.so` 列出 `.nv_fatbin` 里的 `sm_90`/`sm_100` cubin，`cuobjdump -xelf <target>` 解出 `.cubin`，用 `nvdisasm -gi <cubin>` 或 `cuobjdump -res-usage` 提取真实寄存器数、shared memory、barrier 与指令序列。
2. **通信参数映射**：
   - **DeepEP / NVSHMEM / FlashInfer MegaMoE** 的 `num_sms` / `num_channels` / `warps_per_block` → 写入 `host_launch_specs.io.mori_ep`（`configs_by_mode` 与 `tuning_tables`）；
   - **NCCL / vLLM Custom All-Reduce** 的 `max_blocks` / `threads` / `two_stage_threshold_bytes` → 写入 `host_launch_specs.io.custom_all_reduce`。
3. **硬件拓扑**：在 [io_modeling_studio.py](../modules/kernel_isa/src/io_modeling_studio.py#L99-L130) 复用或新增 `HARDWARE_PROFILES["scaleup_nvlink_switch"]` 类配置（单跳 switch、NVLink5 带宽、SM 数、shared mem）。
4. **算子执行体**：将关键 kernel 的反汇编摘要转为 HeteroSim `.htr` 文本放入 `co/`，`kernel_store.json` 登记 `arch="sm_90"`、`rel_path="co/<name>.htr"`。

**阶段 B（长期原生支持）**：
- 在 `tools/ingest/backends/cuda.py` 封装 `.nv_fatbin` 解包与 `cuobjdump -res-usage` 解析；
- 在 `modules/kernel_isa/src/isa_extractor.py` 新增 `nvdisasm` → 统一 CFG IR 适配层（`LDG/STG/ATOMG/BAR.SYNC/MMA/WGMMA` → `LD/ST/ATOMIC/BARRIER/MFMA`）。

### 7.3 其他 GPU / 自研 NPU — 最小接入路径
1. 在 `HARDWARE_PROFILES` 中登记新硬件（CU/Core 数、Die/IOD 数、HBM 带宽、片上 SRAM、互联拓扑与每链路带宽、RTT）。
2. 从编译器或 profiling 导出：
   - 算子级 grid/block/CTA 参数 → 写入 `host_launch_specs`；
   - 通信与核心算子的抽象指令流 → 写为 `.htr` 放入 `co/`（扩展名已允许）。
3. 打包为 `hsim.image_catalog.v1` 上传，直接驱动 `KernelStore` + `io_modeling_studio.py` + `heterosim_cpu`。

---

## 8. AI Agent 与人工手动提取实操手册

### 8.1 6 步标准 SOP（任意新镜像通用）

#### Step 1：零 GPU 安全侦察（直接复制运行）
```bash
IMG="<your-docker-image>"
docker run --rm --entrypoint bash \
  -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES= -e CUDA_VISIBLE_DEVICES= \
  "$IMG" -lc '
echo "=== 1. Python pkgs ==="
python3 -c "
for p in [\"sglang\",\"vllm\",\"tensorrt_llm\",\"aiter\",\"mori\",\"deep_ep\",\"flashinfer\",\"triton\",\"torch\",\"flydsl\"]:
    try:
        m = __import__(p)
        print(p, getattr(m, \"__version__\", \"?\"), getattr(m, \"__file__\", \"\"))
    except Exception as e:
        print(p, \"MISSING\", type(e).__name__)
"
echo "=== 2. Compilers / Binary tools ==="
for t in hipcc clang-offload-bundler llvm-readelf llvm-objdump roc-obj-extract nvcc cuobjdump nvdisasm; do
    command -v $t || true
done
echo "=== 3. Precompiled kernels & tuning configs ==="
find /sgl-workspace /opt /usr/local -maxdepth 6 \( -name "*.co" -o -name "*.hsaco" -o -name "*.cubin" -o -name "*tuning*.json" -o -name "*mega_moe*" \) 2>/dev/null | head -n 80
'
```

#### Step 2：定位通信核源码与二进制形态
按以下顺序判断通信核位于何处（决定你用哪种提取方式）：
1. 独立 `.co` / `.hsaco` / `.cubin` → 直接拷贝并做 ELF/cubin 元数据解析；
2. 嵌入在 `.so` / `.a` 的 fatbin → 用 `clang-offload-bundler` / `roc-obj-extract`（AMD）或 `cuobjdump -xelf`（NVIDIA）解包；
3. **无预编译二进制，仅在 Python/C++ 源码中运行时 JIT 编译** →
   - C++/HIP（如 MORI EPv1）：找它的 `jit/core.py` 看实际编译 flags，在 CPU 容器直接调 `hipcc --genco -g`（或 `nvcc -cubin -lineinfo`）离线编译；
   - Python DSL（如 FlyDSL / Triton）：设置 `COMPILE_ONLY=1` 类环境变量或传虚拟 shape/arch stub，从编译产物/IR 缓存里抽取设备 ELF；
   - **重要**：检查 `.so` 是否只含噪音核（例如 `libmori_pybinds.so` 只有一个 6.8 KB 的 `GatherFragmentsKernel`，**不是** EP dispatch/combine！）。

#### Step 3：提取真实 Grid / Block / Warp / Tuning 表
重点搜索以下来源：
- `tuning_configs/*.json`、`*tuned*.csv`、`mega_moe_config.py`、`dispatch_combine_v2/*tuning*.py`
- Host 启动文件：`moriep.py`、`all2all.py`、`launch.cpp`、`custom_all_reduce.cuh`
- 统一按 `host_launch_specs.v1` 格式落盘，**记得把 `warp_per_block` 统一归一化为 `warp_num_per_block`**。

#### Step 4：用极简 Python 脚本组装 `.tar.gz`
```python
import io, json, os, tarfile, hashlib

def add_json(tar, name, obj):
    raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
    ti = tarfile.TarInfo(name=name); ti.size = len(raw); ti.mode = 0o644
    tar.addfile(ti, io.BytesIO(raw))

# 1. 准备 catalog_meta (schema="hsim.image_catalog.v1") 与 entries (schema="hsim.kernel_store.v1")
# 2. 对每个本地提取出的 .co/.htr 计算 sha256 与 size_bytes，填入 entry["rel_path"] = f"co/{fn}", entry["has_binary"] = True
with tarfile.open("custom_catalog.tar.gz", "w:gz") as tar:
    add_json(tar, "image_catalog.json", catalog_meta)
    add_json(tar, "kernel_store.json", {"schema": "hsim.kernel_store.v1", "catalog_id": catalog_meta["catalog_id"], "entries": entries})
    for abs_p, fn in co_files:  # 仅允许 .co / .hsaco / .htr
        tar.add(abs_p, arcname=f"co/{fn}", recursive=False)
```

#### Step 5：本地 4 条硬性验收命令（打包完必跑）
```bash
# 1. 安全解包验证（模拟 Web UI 上传网关；输出 JSON 含 catalog_id）
python3 tools/safe_catalog_unpack.py \
  --input custom_catalog.tar.gz \
  --orig-name custom_catalog.tar.gz \
  --catalogs-root /tmp/test_catalogs
CAT_DIR="/tmp/test_catalogs/<catalog_id>"

# 2. 纯净加载验证（关闭 ground-truth fallback，确认真实提取数据自洽）
python3 -c "
from modules.kernel_isa.src.kernel_store import KernelStore, load_host_launch_specs, lookup_mori_launch_config
st = KernelStore.load('$CAT_DIR', include_builtin=False)
specs = load_host_launch_specs('$CAT_DIR', include_io_ground_truth=False)
print('entries:', len(st.entries), 'binaries:', sum(e.has_binary for e in st.entries))
print('disp_sel:', st.select_kernel(arch='gfx942', role='mori_comm', op_name='mori_ep_dispatch_a2a').to_dict())
print('comb_sel:', st.select_kernel(arch='gfx942', role='mori_comm', op_name='mori_ep_combine_a2a').to_dict())
print('tok32_disp:', lookup_mori_launch_config(phase='dispatch', ngpu=8, batch_tokens=32, hidden_dim=7168, dtype='bf16', arch='gfx942', host_specs=specs))
"

# 3. CFG + Comm-IR + 防卡死 L1 仿真验证（检查 unresolved_count==0 与 host 耗时）
python3 -c "
import time
from modules.kernel_isa.src.cfg_inspector import extract_kernel_cfg
t0 = time.time()
r = extract_kernel_cfg('$CAT_DIR/co/<comm_kernel>.co', run_l1_sim=True, arch='mi300x', ctas=32, waves_per_cta=8)
print(f'elapsed={time.time()-t0:.2f}s', r['metadata']['loop_diagnostics']['nested_aux_capped_loops'], r['comm_ir']['validation'])
"

# 4. 清理临时目录
rm -rf /tmp/test_catalogs
```

---

### 8.2 可直接复制给 AI Agent 的适配任务 Prompt 模板

```text
请从 Docker 镜像 `<IMAGE_REF>`（目标架构 `<ARCH>`，目标推理框架 `<FRAMEWORK>`，目标模型配置 `<MODEL_CFG，如 DeepSeek-R1 EP8 H=7168 E=256 top_k=8>`）离线提取仿真资产，生成可上传 HeteroSim 的 `<OUT_TAR_GZ>`。

请严格遵守 docs/IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md 中的契约：
1. 在无 GPU 的 CPU 容器内运行（设置 HIP_VISIBLE_DEVICES= / ROCR_VISIBLE_DEVICES= / CUDA_VISIBLE_DEVICES=），禁止修改容器内源码。
2. 查明该镜像真实调用的 EP All-to-All、TP All-Reduce、FusedMoE/GEMM/MLA 算子实现位置（区分预编译 .co/.cubin、.so fatbin 与运行时 JIT 源码）。不要把无关噪音核（如 UMBP GatherFragmentsKernel）当成 EP kernel。
3. 对于运行时 JIT 的设备源码，参考其真实编译 flags 在 CPU 上离线编译并保留调试信息（-g / -lineinfo）与原始未打包 ELF64（或跨架构 .htr）。
4. 提取真实调优表与 host 启动参数，按 hsim.host_launch_specs.v1 输出（注意 warp 字段归一化为 warp_num_per_block）。
5. 使用 tools/safe_catalog_unpack.py 验收安全解包，再用 include_builtin=False 和 include_io_ground_truth=False 验证 KernelStore 选核、lookup_mori_launch_config、CFG + Comm-IR（unresolved_count == 0）以及 L1 仿真耗时。
6. 最后汇报：真实运行时调用路径、提取到了哪些二进制与参数、有哪些未能离线提取及原因（绝不猜测或捏造）。
```

---

### 8.3 真实踩坑与排障速查矩阵

| 现象 / 报错 | 根因 | 已验证解决方案 |
|---|---|---|
| `RuntimeError: Get GPU arch from rocminfo failed` | `import aiter.ops.flydsl...` 会先执行 `aiter/__init__.py` → `chip_info._detect_native()` 调 `rocminfo` | 子进程提前注册 `types.ModuleType` 命名空间 stub（仅设 `__path__`）跳过 `aiter/__init__.py` |
| `hipModuleLoadData failed with hipErrorNoDevice` | FlyDSL 默认在编译后立即尝试把 HSACO 加载到 GPU | 传官方环境变量 `COMPILE_ONLY=1` + `FLYDSL_GPU_ARCH=<arch>`，从 `jf._last_compiled[1]._ir_text` 解码 `\7FELF...` 字节流 |
| `libmori_shmem_device.bc not found (cov=6)` | FlyDSL 导入 `mori.ir.flydsl` 时触发 bitcode 自动查找/编译 | 设置 `MORI_GPU_ARCHS=<arch>` + `MORI_DEVICE_NIC=mlx5` + `MORI_DEBUG_INFO=1`，允许 CPU 自动编出 `.bc` |
| `hipcc --genco` 输出无法被 `llvm-readelf` 直接解析 | 新版 ROCm `--genco` 默认输出 `__CLANG_OFFLOAD_BUNDLE__` / `CCOB` 容器而非裸 ELF64 | 用 `clang-offload-bundler -unbundle` 或 `_unbundle_hipcc_genco_bytes` 解出裸 ELF64 `.co` |
| 全量编译 `ep_intranode.hip` 超时 (>150s) | 模板展开包含过多 dtype/量化组合 | 按实际模型需求拆成 `dispatch` 和 `combine` 两个精简 TU 并用 `ThreadPoolExecutor` 并行编译（~1.5s + ~52s） |
| `mori_ep_dispatch_a2a` 误选 `GatherFragmentsKernel` | `libmori_pybinds.so` 里唯一的 `.hip_fatbin` 是 UMBP 噪音核，不是 EP | `KernelStore.select_kernel` 已对 `gatherfragments`/`umbp` 扣 35 分，并按 `dispatch`/`combine` phase 加分 |
| `mori_ep_dispatch_a2a (bf16)` 误选 FlyDSL `.co` | 多核 MORI TU 元数据标记 `precision="fp8"`（虽然内部同时含 bf16 与 fp8 符号），导致精准度 `+15` 让 FlyDSL 胜出 | `select_kernel` 对显式 `mori` op 给 `mori_hipcc_jit_co` `+20` 并对 FlyDSL `-10` |
| `lookup_mori_launch_config` 读不到 MORI 调优表的 warp 数 | MORI `tuning_configs/*.json` 字段名为 `warp_per_block` 而非 `warp_num_per_block` | 提取时统一归一化为 `warp_num_per_block`，且用 realpath 去重避免重复计数（86 → 43） |
| FlyDSL standalone intranode `lds_kib` 显示为 `154.0` | `comm_ir.py` 原先对 `aiter_megamoe` 在 `lds_bytes==0` 时一律套用 fused MegaMoE 的 154 KiB fallback | 当 `has_meta=True` 且 `lds_bytes==0` 时保留真实值 `0.0` |
| `extract_kernel_cfg(..., run_l1_sim=True)` 在 579 BB 核上卡死 >60s | `_refine_loops_and_semantics()` 给多层嵌套 `aux_loop` 都设了 `trip=2`，触发 $8 \times 2^d$ 静态回边指数爆炸 | 按优先级处理回边，将所有与外层活跃循环重叠的 `aux_loop` 及未映射回边统一封顶 `trip=1`（`>60s` → `0.3s`） |
| `heterosim_cpu`: `workgroup waves (10) > waves_per_cu (8)` | `heterosim_cpu --arch mi300x` `fast` 模式单 CU 槽位上限为 8 waves | 使用 `--arch mi300x-hf` / `mi355x-hf`（32 waves/CU）；`cfg_inspector` 与 `microscope.py` 在 `cycle` 模式或 `waves_per_cta > 8` 时已自动切换 |
| 调试新镜像时出现旧 MI300X/MI355X 数据 | `load_host_launch_specs()` 默认 `include_io_ground_truth=True` 会合并仓库内静态 ground-truth JSON | 验收新镜像时**必须**传 `include_io_ground_truth=False` 与 `include_builtin=False` |
| 容器内 `shutil` / `subprocess` `NameError` | `_CONTAINER_INGEST_PY` 是独立注入容器执行的脚本，不会继承宿主机顶层 import | 在嵌入式脚本自身顶部或分支内显式 `import` 所需标准库 |

---

## 9. 相关文档索引
- [ARCHITECTURE.md](ARCHITECTURE.md) — 整体 L1–L4 分层架构
- [IO_NETWORK_DESIGN.md](IO_NETWORK_DESIGN.md) — Scale-Up IO 建模、Comm-IR 与 Shadow Sync 设计
- [IO_VALIDATION_AND_DSE.md](IO_VALIDATION_AND_DSE.md) — IO 验证与 DSE 方法论
- [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md) — 真实硬件校准手册
- [tools/hsim_image_ingest.py](../tools/hsim_image_ingest.py) — 当前自动提取器源码（`v1.11.0`）
- [tools/safe_catalog_unpack.py](../tools/safe_catalog_unpack.py) — 上传安全网关与增量 merge 实现
