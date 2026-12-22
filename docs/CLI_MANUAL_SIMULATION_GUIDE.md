# HeteroSim 全功能无 UI 手动 CLI 仿真操作手册

> **文档版本**：v1.0（对应仓库当前实现：`heterosim_cpu v2.9`、`hsim_image_ingest.py v1.9.0`）  
> **适用场景**：完全脱离 Web UI，在终端 / 脚本 / CI 中手动执行 HeteroSim 全部仿真功能——包括离线镜像提取、L3 框架计算图、L2 算子/CFG/Comm-IR、L2-IO/Scale-Up IO 深度建模、L1 C++ 微架构引擎、L4 服务级 DES 与 PD 分离、4 层端到端编排、标定与 8 轴对齐回归。  
> **配套文档**：镜像提取设计见 [IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md](IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md)；硬件标定见 [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md)；对齐方法论见 [SIMULATOR_ALIGNMENT_GUIDE.md](SIMULATOR_ALIGNMENT_GUIDE.md)。

---

## 1. 无 UI 全功能 CLI 架构总览

HeteroSim 采用 **4 层解耦架构 + `HSIM_IMAGE_CATALOG_DIR` 资产注入**。任何依赖镜像 `.co` 或 `host_launch_specs` 的 CLI，只要在当前 Shell `export HSIM_IMAGE_CATALOG_DIR=<catalog_dir>` 即可完全绕过 Web UI。

```mermaid
flowchart TD
    S0["Stage 0: 离线资产准备<br/>hsim_image_ingest.py / dryrun_pack.py / safe_catalog_unpack.py<br/>export HSIM_IMAGE_CATALOG_DIR=..."]
    L3["Layer 3: 框架配置与计算图<br/>python3 -m modules.framework_graph.cli"]
    L2A["Layer 2a: 算子套集 & ISA/CFG/Comm-IR<br/>modules.kernel_isa.cli / isa_extractor / cfg_inspector"]
    L2B["Layer 2b: 集合通信 & Scale-Up IO<br/>modules.kernel_isa.io_cli / io_modeling_studio / tools/io_suite.py"]
    L1["Layer 1: C++ 微架构引擎<br/>modules/microarch/heterosim_cpu & modules.microarch.python.cli"]
    L4["Layer 4: 推理服务级仿真<br/>modules.serving.cli / tools/serving_des.py / deepseek_r1_e2e_sim.py"]
    Orch["顶层 4 层编排器<br/>python3 -m orchestrator {run,compare,benchmark,inspect}"]
    Cal["标定与 8 轴对齐回归<br/>tools/calibrate_io.py / alignment_benchmark_suite.py / regress.sh"]

    S0 --> L3
    S0 --> L2A
    S0 --> L2B
    S0 --> Orch
    L3 --> L2A --> L1 --> L4
    L2B --> L1
    Orch --> L3
    Orch --> L2A
    Orch --> L4
    Orch --> Cal
```

### 按目的快速选命令

| 你想做什么 | 推荐 CLI 入口 | 耗时量级 | 主要实现文件 |
|---|---|---:|---|
| 一次跑完 L3→L2→L1→L4 端到端 | `python3 -m orchestrator run` | 1s–5min | `orchestrator/pipeline.py` |
| 对比两种模式（如 `fast` vs `cycle`） | `python3 -m orchestrator compare` | 5s–5min | `orchestrator/comparator.py` |
| 仅提取框架配置 / 显存预算 / 计算图 | `python3 -m modules.framework_graph.cli` | <2s | `modules/framework_graph/cli.py` |
| 跑算子套集成本表（7+9 算子 / 多后端） | `python3 -m modules.kernel_isa.cli` | 1s–60s | `modules/kernel_isa/cli.py` |
| 剖析单个 `.co` 的 CFG / Comm-IR / L1 | `python3 -m modules.kernel_isa.src.cfg_inspector` | 0.2s–3s | `modules/kernel_isa/src/cfg_inspector.py` |
| 将 `.co` / `.s` / `rocprofv3` 转为 `.htr` | `python3 -m modules.kernel_isa.src.isa_extractor` | <2s | `modules/kernel_isa/src/isa_extractor.py` |
| 集合通信算法选择与 flow/packet 仿真 | `python3 -m modules.kernel_isa.io_cli` | <5s | `modules/kernel_isa/io_cli.py` |
| Scale-Up IO（MegaMoE/MORI/NUNA/SDMA/Perfetto/ASTRA-sim） | `python3 -m modules.kernel_isa.src.io_modeling_studio` | <10s | `modules/kernel_isa/src/io_modeling_studio.py` |
| 直接跑 C++ 微架构 / xGMI / NUNA / 合成基准 | `modules/microarch/heterosim_cpu` | <5s | `modules/microarch/src/hsim_core.h` |
| 服务级 TTFT/TPOT/吞吐/抢占/MTP | `python3 -m modules.serving.cli` | 1s–30s | `modules/serving/cli.py` |
| 8 轴对齐回归 / B1–B7 标定导入 | `python3 -m orchestrator benchmark` / `tools/calibrate_io.py` | 20s–5min | `modules/serving/src/alignment_suite.py` |

---

## 2. 前置准备：环境、资产与无 UI 绑定（Stage 0）

### 2.1 检查本地依赖与二进制
```bash
cd /path/to/heteroSim  # 进入仓库根目录

# 1. 确认 C++ 微架构引擎可执行
./modules/microarch/heterosim_cpu --help | head -n 5

# 2. 查看内置资产：Profile、标定文件、kernel_manifest
ls modules/framework_graph/assets/profiles/
ls modules/microarch/config/calibration*.json
ls modules/kernel_isa/config/
```

### 2.2 无 UI 提取、解包并激活镜像 Catalog

> **模型 shape 从哪里来？（不需要权重文件）**
> - 模型维度（`hidden_size`、`num_hidden_layers`、`n_routed_experts`、`top_k`、`kv_lora_rank`、`moe_intermediate_size` 等）**不是**从 SGLang 源码里提取，也**不需要**下载几百 GB 的模型权重（`*.safetensors`）。
> - 它来自以下两种来源之一：① HeteroSim 内置规格表 `BUILTIN_MODELS`（`modules/framework_graph/src/adapter.py`），如 `deepseek-r1-671b`、`qwen3-235b-a22b`、`glm-5.3-fp8`、`kimi-k2.5`、`llama-3.3-70b`；② 用户传入的 HuggingFace `config.json`（仅约 2 KB 文本 JSON）。
> - 镜像提取负责提供**算子二进制 `.co`/`.so`、调优表与框架执行策略**；`v1.11.0` 起 `image-ingest` 同时支持**直接传参**（`--model`、`--parallel`、`--tp-size`/`--dp-size`/`--ep-size`/`--pp-size`、`--launch-cmd`）和**上游产物自动继承**（`--from-bundle`），在**第一次提取**时即按真实并行模式完成自适应提取与缺失 `glue_*` 的 CPU-only Triton AOT 补全：
>   - 启用 EP（`is_moe && ep_size > 1`）：按真实 `(ep_size, experts_per_rank, hidden_dim, scale_dim)` 编译 MORI/FlyDSL 通信核并排序调优表；
>   - 纯 TP / Dense（`ep_size == 1`）：自动跳过 MORI/FlyDSL EP 编译（大幅提速），并将匹配 `N{hidden_dim}` 的 AllReduce 核（如 `N8192`、`N7168`）提权到 Pass-0 必打包。

```bash
# 方式 A（直接传参）：支持 ep8 / tp8 / dp2_tp4_ep8 / tp8_pp2 或细分 --tp-size/--dp-size/--ep-size/--pp-size
python3 tools/hsim_image_ingest.py image-ingest \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --arch gfx942 \
  --model deepseek-r1-671b \
  --parallel ep8 \
  --pack-mode curated \
  --out runs/my_gfx942_catalog.tar.gz

# 纯 TP8（如 Llama-3.3-70B 或 DeepSeek-R1 TP8）：自动跳过 EP 编译，优先打包 N8192/N7168 AllReduce
# python3 tools/hsim_image_ingest.py image-ingest \
#   --image <YOUR_IMAGE> --arch gfx942 --model llama-3.3-70b --parallel tp8 \
#   --pack-mode curated --out runs/llama70b_tp8_catalog.tar.gz

# 直接粘贴 SGLang / vLLM 启动命令解析 TP/DP/EP/PP：
# python3 tools/hsim_image_ingest.py image-ingest \
#   --image <YOUR_IMAGE> --arch gfx942 \
#   --launch-cmd "python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention"

# 方式 B（推荐与 L3 联动）：直接读取上游产物，自动继承 model、并行拓扑、gfx_arch 及 L3 DAG 所需全部 co_role
# 支持 01_framework_bundle.json、standardized profile.json 或 dryrun_pack 目录（仍可用显式 --parallel/--tp-size 覆盖）
# python3 tools/hsim_image_ingest.py image-ingest \
#   --image <YOUR_IMAGE> --from-bundle runs/01_framework_bundle.json \
#   --pack-mode curated --out runs/bundle_matched_catalog.tar.gz

# Step B: 安全解包到本地目录（等价于 Web UI 上传动作；输出 JSON 含 catalog_id）
python3 tools/safe_catalog_unpack.py \
  --input runs/my_gfx942_catalog.tar.gz \
  --orig-name my_gfx942_catalog.tar.gz \
  --catalogs-root runs/image_catalogs

# Step C: 无 UI 注入当前 Shell 会话（所有下游 CLI 自动读取；替换 <catalog_id> 为 Step B 输出值）
export HSIM_IMAGE_CATALOG_DIR="$(pwd)/runs/image_catalogs/<catalog_id>"
```

> **可选增量补全（`model-bind`）**：通常传入 `--model` 完成一次 `image-ingest` 即可。仅当你最初未传 `--model`、或切换新模型后仍发现个别缺失角色时，可用 `KernelStore.audit_execution_graph()`（或 `layer_probe.py` 输出的 `kernel_store_audit`）导出 `missing_kernels.json`，再按需回填合并：
> ```bash
> python3 tools/hsim_image_ingest.py model-bind \
>   --image <YOUR_IMAGE> --arch gfx942 --model <preset_or_config.json> \
>   --missing-json runs/missing_kernels.json --out runs/backfill_pack.tar.gz
> python3 tools/safe_catalog_unpack.py \
>   --input runs/backfill_pack.tar.gz --orig-name backfill_pack.tar.gz \
>   --catalogs-root runs/image_catalogs --merge-catalog-id <catalog_id>
> ```

```bash
# 可选: 生成 dry-run 探测包（供 orchestrator --dryrun-pack-dir 和 hsim_image_ingest.py --from-bundle 使用）
python3 tools/dryrun_pack.py \
  --model deepseek-r1 --gpu mi300x --gpus 8 --parallel ep8 \
  --out-dir runs/dryrun_dsr1_mi300x
```

#### Dry-Run 产出说明（`dryrun_pack.py` vs `--enable-pytorch-dryrun`）与职责分工
- **`tools/dryrun_pack.py` 真正产出的 5 类无 GPU 信息**：
  1. `framework_profile.json` + `runtime_probe.json`：容器 CPU 侧提取的框架版本、`ServerArgs` 默认值、环境变量，与 `--launch-cmd` 合并后的调度策略（chunked prefill、overlap scheduler）、KV 块大小、显存占用比、`mori_quant`/QuickReduce 开关等。
  2. `deepseek_exec_info.json`（SGLang + DeepSeek 专属）：由 `modules/framework_graph/src/sglang_exec_probe.py` 静态 AST 剖析 `models/deepseek_v2.py`、`deepseek_nextn.py`、`compilation/*.py`，生成回写给 L4 的 **`sim_overrides`**——实际生效的 HIP Graph 模式与 decode capture buckets（含阶段冲突规则）、`torch.compile` 状态（`decode_full`/`tc_piecewise`）、MTP/NEXTN draft 配置、forward 真实引用的 `sgl_kernel`/`aiter`/`torch` 算子清单。
  3. `framework_bundle.json` + `execution_graph.json`：解析出的 4D 并行拓扑（TP/DP/EP/PP）、HBM/KV/HIP Graph workspace/MTP draft/EPLB 显存预算，以及每层算子 DAG 与 `co_role` 清单（可直接传给 `hsim_image_ingest.py --from-bundle`）。
  4. `isa_path/` + `traces/*.htr` + `sglang_kernels_registry.json`（可选）：提前对已绑定 `.co` 做主循环分析（`primary_loop`）、生成紧凑 `.htr` trace 及算子注册清单。
  5. `dryrun_pack.json` + `report.md`：总索引与 `gaps` 缺口清单（明确列出无 GPU 绝对拿不到的真实 kernel 耗时、ATT 分支命中率、真机地址轨迹及对应 `rocprofv3` 采集命令）。
- **关于 `--enable-pytorch-dryrun`（`dryrun_tracer.py`）的说明**：该开关**并未真正执行** SGLang/vLLM 自己的 `model.forward()`，只是在 `torch.device("meta")` 下跑一段手工合成的 `mm`/`bmm`/`rms_norm` 探针，计算图结构仍是规则合成的 `rule_spec_dag`（标记 `trace_metadata_only=True`），仅附加 `traced_mm_ops`/`traced_bmm_ops` 计数和 `raw_traced_aten_ops`。日常仿真**无需特意开启**。
- **与 `hsim_image_ingest.py` 的分工**：`dryrun_pack.py`（或更轻量的 `modules.framework_graph.cli`）负责 **L3/L4 框架策略、拓扑与显存预算**；`hsim_image_ingest.py` 负责 **L1/L2/IO 算子二进制、离线编译核与调优表**。两者通过 `--from-bundle` 串联互补。

### 2.3 如何校验 `HSIM_IMAGE_CATALOG_DIR` 已正确生效（防静默回落）
```bash
python3 - << 'PY'
import os
from modules.kernel_isa.src.kernel_store import KernelStore, load_host_launch_specs, lookup_mori_launch_config
cat = os.environ["HSIM_IMAGE_CATALOG_DIR"]
st = KernelStore.load(cat, include_builtin=False)
specs = load_host_launch_specs(cat, include_io_ground_truth=False)
print("catalog_id:", specs["catalog_id"], "| entries:", len(st.entries), "| binaries:", sum(e.has_binary for e in st.entries))
print("dispatch_sel:", st.select_kernel("gfx942", "mori_comm", "bf16", op_name="mori_ep_dispatch_a2a").to_dict())
print("combine_sel :", st.select_kernel("gfx942", "mori_comm", "bf16", op_name="mori_ep_combine_a2a").to_dict())
print("tok32_disp  :", lookup_mori_launch_config("dispatch", ngpu=8, batch_tokens=32, hidden_dim=7168, dtype="bf16", arch="gfx942", host_specs=specs))
PY
```
**检查判据**：
- `catalog_id` 非空，且 `binaries > 0`；
- `dispatch_sel` / `combine_sel` 的 `match_tier == "exact_co"`，`co_filename` **不是** `GatherFragmentsKernel`；
- `tok32_disp["source"] == "image_mori_tuning_json"`（而非空或旧 ground-truth fallback）。

---

## 3. 分功能手动 CLI 详解

### 3.1 全栈 4 层端到端编排器（`python3 -m orchestrator`）
- **主要实现文件**：`orchestrator/__main__.py`、`orchestrator/cli.py`、`orchestrator/pipeline.py`、`orchestrator/config.py`、`orchestrator/comparator.py`
- **内置 Preset**：
  - `full-fast`：4 层全分析/稳态（最快，1–2s，看趋势）
  - `fast-des`：L3/L2 `fast` + L4 `cycle`（DES 连续批处理，平衡速度与调度精度）
  - `hybrid-co`：L2 `cycle`（真实 `.co`）+ L1 `fast` + L4 `cycle`（推荐日常高精度评估）
  - `hybrid-co-fast-serving`：L2 `cycle` + L4 `fast`（稳态吞吐扫参）
  - `full-cycle`：L2/L1/L4 全 `cycle`（最慢、最细）

```bash
# 1. 运行标准端到端仿真（DeepSeek-R1, 8x MI300X, EP8）
python3 -m orchestrator run \
  --preset hybrid-co \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --gpu mi300x --parallel ep8 \
  --concurrencies 1 8 32 64 --isl 1024 --osl 512 --num-requests 64 \
  --io-mode packet --enable-cosim --fabric-topology \
  --out-dir runs/orch_dsr1_mi300x

# 2. PD 分离模式（Preill 池 + Decode 池）
python3 -m orchestrator run \
  --preset fast-des --model deepseek-r1 --gpu mi355x \
  --deployment-mode pd_disaggregated \
  --prefill-instances 4 --decode-instances 5 \
  --prefill-parallel ep8 --decode-parallel ep8 \
  --kv-transfer-mode layer_pipelined \
  --out-dir runs/orch_pd_mi355x

# 3. 对比两种模式组合（如 L2 fast vs cycle）
python3 -m orchestrator compare \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --modes-a kernel_isa=fast,serving=cycle --label-a analytic \
  --modes-b kernel_isa=cycle,serving=cycle --label-b real_co \
  --concurrencies 8 32 --isl 1024 --osl 256 --num-requests 32 \
  --out-dir runs/orch_cmp

# 4. 查看已有报告
python3 -m orchestrator inspect runs/orch_dsr1_mi300x/e2e_report.json
```

- **主要输出文件**（在 `--out-dir` 下）：
  - `01_framework_bundle.json`：L3 框架配置、HBM 预算、DAG 算子列表与 Launch 几何
  - `02_serving_report.json`：L4 每个并发点的 TTFT/TPOT/吞吐/抢占/KV 利用率明细
  - `e2e_report.json` & `e2e_report.md`：4 层汇总报告、分阶段耗时与瓶颈诊断
- **正确性检查**：
  - 检查 `e2e_report.json` 中各层实际执行的 `mode`（别误把 `full-fast` 当 `real_co` 精度）；
  - 若使用 `--dryrun-pack-dir`，确认 L3 bundle 中未报缺失文件；
  - 用 `--no-cal` 与 `--with-cal` 对比，观察校准修正幅度是否合理（通常 5%–30%）。

---

### 3.2 Layer 3 · 框架配置与计算图提取
- **主要实现文件**：`modules/framework_graph/cli.py`、`src/image_extractor.py`、`src/adapter.py`、`src/dryrun_tracer.py`、`src/kernel_registry_probe.py`、`src/sglang_exec_probe.py`

```bash
# 1. 从内置 Profile 或 HF config.json 生成 FrameworkBundle
python3 -m modules.framework_graph.cli \
  --mode fast \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --gpu mi300x --parallel ep8 \
  --out runs/l3_bundle.json --analyze --report-md runs/l3_report.md

# 2. 离线从 Docker 镜像解析启动命令（不要直接覆盖 assets/profiles/）
python3 -m modules.framework_graph.cli \
  --from-docker lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --launch-cmd "SGLANG_MORI_DISPATCH_DTYPE=fp8 python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --tp-size 8 --ep-size 8 --moe-a2a-backend mori" \
  --out runs/l3_from_docker.json --analyze

# 3. 审计全部内置 Profile 的 CLI/Env 往返解析闭环
python3 -m modules.framework_graph.cli --audit-profiles
```
- **正确性检查与重点指标**：
  - 打开 `runs/l3_bundle.json`，核对并行切分（`tp_size`/`dp_size`/`ep_size`）、每卡权重显存、剩余 KV Cache 槽位、`kv_block_size`、`hip_graph_mode`；
  - 若已设置 `HSIM_IMAGE_CATALOG_DIR`，检查算子 Launch 几何来源字段是否为 `image_mori_tuning_json` / `image_aiter_tuned_csv` / `image_host_allreduce`（而非 `heuristic`）。

---

### 3.3 Layer 2a · 算子套集评估与单核 ISA / CFG / Comm-IR 剖析
- **主要实现文件**：`modules/kernel_isa/cli.py`、`src/operator_engine.py`、`src/cycle_oracle.py`、`src/fast_oracle.py`、`src/isa_extractor.py`、`src/cfg_inspector.py`、`src/comm_ir.py`、`src/hsaco_meta.py`、`src/kernel_store.py`

```bash
# 1. 查询支持的算子与后端（atom/aiter/mori/rccl/hip/tilelang/hipblaslt/flash_attn_rocm/triton_amd/pytorch）
python3 -m modules.kernel_isa.cli --list-operators
python3 -m modules.kernel_isa.cli --list-backends

# 2. 跑全量算子套集并对比 fast (解析) vs cycle (真实 .co)
python3 -m modules.kernel_isa.cli \
  --gpu mi300x --suite full --operator-backend auto \
  --cache-json runs/kernel_cache_mi300x.json \
  --compare-modes --out runs/l2_ops.json --report-md runs/l2_ops.md

# 3. 单个 .co 深度剖析：提取 CFG + Comm-IR + 运行 L1 指令级仿真
python3 -m modules.kernel_isa.src.cfg_inspector \
  --co "$HSIM_IMAGE_CATALOG_DIR/co/mori_ep_intranode_combine_gfx942_jit.co" \
  --kernel-filter EpCombineIntraNodeKernel_bf16_p2p \
  --loop-iters 7 --ctas 32 --waves-per-cta 8 \
  --arch mi300x --fidelity fast --run-l1-sim \
  --out-dir runs/cfg_mori_comb_p2p --json > runs/cfg_mori_comb_p2p.json

# 4. 将 .co / .s / rocprofv3 ATT 转为独立 .htr trace（可交给 heterosim_cpu 直接运行）
python3 -m modules.kernel_isa.src.isa_extractor \
  --from-co "$HSIM_IMAGE_CATALOG_DIR/co/flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co" \
  --cfg --loop-iters 7 --ctas 96 --waves 8 --htr-peer-attr \
  --out runs/flydsl_disp.htr
```
- **正确性检查与重点指标**：
  - `metadata.has_dwarf` 与 `comm_ir.provenance`（`dwarf_inline` + `confidence="high"` 最可靠；`isa_pattern` 仅启发式）；
  - **`comm_ir.validation.unresolved_count` 应为 `0`**（非 0 说明存在无法归属 local/peer 的全局访存，会显式列出）；
  - `comm_ir.validation.lds_kib` 核对真实 ELF（如 FlyDSL standalone intranode 为 `0.0 / 0.06 KiB`，不要误成 `154.0`）；
  - `metadata.loop_diagnostics.nested_aux_capped_loops`：大核（如 579 BB 的 MORI Combine）确认嵌套回边已封顶为 `×1`（耗时应 <1s）；
  - **注意约束**：`heterosim_cpu --arch mi300x` `fast` 模式单 CU 槽位上限为 `8`，`--waves-per-cta` 传 `10` 或 `16` 会报错 `workgroup waves > waves_per_cu (8)`，需按 `<= 8` 传入。

---

### 3.4 Layer 2b · 集合通信与 Scale-Up IO 深度建模
- **主要实现文件**：`modules/kernel_isa/io_cli.py`、`src/io_modeling_studio.py`、`src/comm_htr_builder.py`、`src/io_oracle_mixin.py`、`src/io_calibration_interfaces.py`、`tools/io_suite.py`

```bash
# 1. 集合通信算法自动选型 + C++ packet 级评估（如 8x MI355X 16MB AllReduce）
python3 -m modules.kernel_isa.io_cli \
  --arch mi355x --gpus 8 --collective allreduce --bytes 16M \
  --algo autotune --objective latency --autotune-fidelity shortlist_packet \
  --fidelity packet --backend cpp --dcqcn --compute-us 120 --json

# 2. Scale-Up IO Modeling Studio（S4-S7：路由倾斜 / NUNA 多 IOD / SDMA 4 阶段 / Persistent Kernel）
cat > runs/io_study_cfg.json << 'EOF'
{
  "hardware_id": "cdna3_mi300x_xgmi",
  "kernel_path": "mori_ep_staged",
  "phase": "decode",
  "transport": "lsa",
  "num_ranks": 8,
  "num_experts": 256,
  "top_k": 8,
  "tokens_per_rank": 32,
  "hidden_dim": 7168,
  "dtype": "bf16",
  "routing_dist": "hot_experts",
  "eplb_enabled": false,
  "address_port_hash": "nuna_locality_aware",
  "cu_placement": "xcd_striped"
}
EOF

# 2a. 解析/协同仿真
python3 -m modules.kernel_isa.src.io_modeling_studio --action run --engine analytic --config-json runs/io_study_cfg.json > runs/io_analytic.json
# 2b. 真实 C++ heterosim_cpu 微架构级执行（sim_scale 默认 full，可设 fast）
python3 -m modules.kernel_isa.src.io_modeling_studio --action run --engine microarch --config-json runs/io_study_cfg.json > runs/io_microarch.json
# 2c. 必跑 4 项自检（零延迟极限 / peer->local 消融 / VA 敏感性 / Shadow Sync 死锁审计）
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine analytic --config-json runs/io_study_cfg.json
# 2d. 导出 Perfetto Chrome Trace 或 ASTRA-sim 3.0 workload
python3 -m modules.kernel_isa.src.io_modeling_studio --action perfetto --engine microarch --config-json runs/io_study_cfg.json > runs/io_perfetto.json
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine analytic --config-json runs/io_study_cfg.json > runs/io_astrasim3.json

# 3. 统一 M0 + M5/M6 10 项 C++ 验证 + DSE 矩阵套件
python3 tools/io_suite.py validate
python3 tools/io_suite.py dse
```
- **正确性检查与重点指标**：
  - `verify` 中必须关注 4 项自检全部 `pass`：
    1. `zero_lat_inf_bw`：`total_us` 严格收敛到 `compute_active_us`（`Δ < 0.05 µs`）；
    2. `ablation_peer_to_local`：peer 改为 local 后耗时必须下降（`Δ >= 0`）；
    3. `address_sensitivity`：结构化 vs 随机 VA 引起 MALL / IOD 哈希变化方向合理；
    4. `wait_sync_audit`：`wait_match_rate_pct == 100.0`、`deadlock_detected == false`、`livelock_detected == false`。
  - 重点看 6 路 stall 拆分：`compute_active`、`wait_vmcnt`、`wait_release_ack`、`wait_flag_spin`、`wait_credit`、`wait_hbm`、`wait_inter_iod`、`kernel_launch`，以及 `overlap_ratio_pct`、`exposed_comm_us`。

---

### 3.5 Layer 1 · C++ 微架构引擎直接运行
- **主要实现文件**：`modules/microarch/heterosim_cpu`（源码：`src/hsim_core.h`、`src/hsim_model.h`、`src/hsim_trace.h`、`src/hsim_main.cpp`）、`modules/microarch/python/cli.py`、`python/runner.py`、`python/fabric_topology.py`、`python/htr_memio_bridge.py`

```bash
# 1. 直接运行内置合成基准（stream / chase / tlb / lds / io / xgmi）
./modules/microarch/heterosim_cpu --backend cpu --arch mi300x --fidelity cycle --bench xgmi

# 2. 直接运行 .htr trace 并开启 NUNA 4-IOD + 远端延迟 P50/P99/Max 统计 + SDMA 4 阶段
./modules/microarch/heterosim_cpu \
  --backend cpu --arch mi300x --fidelity fast --threads 4 \
  --trace runs/flydsl_disp.htr \
  --nuna-iods 4 --nuna-port-hash 1 --nuna-nps 1 \
  --remote-lat-stats 1 \
  --sdma-engines 16 --sdma-ctrl-cyc 300 --sdma-doorbell 1800 --sdma-tlb-cyc 450 --sdma-signal-cyc 900

# 3. 极限自检与消融
./modules/microarch/heterosim_cpu --backend cpu --arch mi300x --trace runs/flydsl_disp.htr --zero-io-limit 1
./modules/microarch/heterosim_cpu --backend cpu --arch mi300x --trace runs/flydsl_disp.htr --force-peer-local 1

# 4. 通过 Python 封装一键生成多跳 fabric_routes.json、对比 fast/cycle 并做瓶颈诊断
python3 -m modules.microarch.python.cli \
  --arch mi355x --trace runs/flydsl_disp.htr \
  --fabric-topology-arch mi355x --fabric-topology-gpus 8 --fabric-gpus-per-node 8 \
  --htr-memio-out runs/htr_memio.json \
  --compare-modes --analyze --out runs/l1_metrics.json --report-md runs/l1_report.md
```
- **正确性检查与重点指标**：
  - 基础指标：`cycles`、`wall_us`、`insts`、`ctas`、`ipc`、`dvfs_freq_ghz`、`power_w`；
  - 缓存与访存：`l1_hit/miss`、`l2_hit/wb`、`hbm`、`remote`、`sqc_hit_pct`、`sl1_hit_pct`、`utcl1/utcl2_hit_pct`、`rf_rd/wb_bank_conflicts`；
  - 停顿分布（`stalls`）：`vmcnt`、`lgkm`、`barrier`、`mshr`、`vmemq`、`dep`、`pipe`；
  - IO 遥测：`remote_lat` P50/P99/Max 与 `dispersion`、fabric queue / ECN / PFC / QoS VC0/VC1 队列延迟。
  - **注意**：`--no-cal` 用于纯架构理论值对比；平时评估应保持默认加载 `modules/microarch/config/calibration.json`。

---

### 3.6 Layer 4 · 推理服务级仿真（TTFT / TPOT / 吞吐 / 抢占 / MTP）
- **主要实现文件**：`modules/serving/cli.py`、`src/des_engine.py`、`src/fast_engine.py`、`src/step_oracle.py`、`src/kv_cache.py`、`src/moe_routing.py`、`src/pd_disagg.py`、`src/legacy_des_cli.py`、`src/legacy_e2e_sim.py`

```bash
# 1. 基于 L3 bundle 对比 cycle (DES 离散事件) vs fast (稳态分析)
python3 -m modules.serving.cli \
  --bundle runs/l3_bundle.json \
  --oracle-mode fast \
  --concurrencies 1 8 32 64 128 --isl 1024 --osl 512 --num-requests 128 \
  --mtp-k 2 --mtp-alpha 0.72 --prefix-hit-rate 0.0 \
  --workload-mode closed-loop --seed 42 \
  --compare-modes --out runs/l4_serving.json --analyze --report-md runs/l4_report.md

# 2. Open-loop 到达率压测（Poisson QPS）
python3 -m modules.serving.cli \
  --bundle runs/l3_bundle.json --mode cycle --oracle-mode fast \
  --workload-mode open-loop --qps 4.5 --isl 4096 --osl 512 --num-requests 120 \
  --out runs/l4_openloop.json

# 3. 兼容独立 CLI：DeepSeek-R1 端到端 & serving_des
python3 tools/deepseek_r1_e2e_sim.py \
  --model deepseek-r1 --gpu mi300x --parallel ep8 --fidelity fast \
  --workload-dist inferencex --concurrencies 1 8 32 64 --isl 1024 --osl 1024 \
  --out-json runs/dsr1_e2e.json
```
- **核心指标与检查**：
  - 延迟指标：`TTFT` (mean / p50 / p99 ms)、`TPOT` / `ITL` (mean / p99 ms)、`Interactivity` (`1000 / TPOT` tok/s/user)；
  - 吞吐指标：`Output Throughput`、`Total Throughput` (tok/s & tok/s/GPU)；
  - 稳定性信号：KV Cache 峰值利用率（接近 95–100% 时关注是否触发 `preemptions` / `retract_batch` / `recompute_lifo` 导致 TPOT 尖峰）；
  - 并发单调性：闭环下随着并发上升，吞吐通常先升后平、TTFT/TPOT 单调上升；若出现反常骤降，优先检查 KV 显存是否溢出或触发了退避。

---

### 3.7 标定、8 轴对齐验证与回归测试
- **主要实现文件**：`tools/calibrate_io.py`、`modules/serving/src/alignment_suite.py`（兼容 `tools/alignment_benchmark_suite.py`）、`regress.sh`

```bash
# 1. 打印 B1-B7 Scale-Up IO 实测导入模板 / 校验并生成 calibration_io.json
python3 tools/calibrate_io.py --scaleup-template > runs/b1_b7_template.json
python3 tools/calibrate_io.py --validate-scaleup runs/b1_b7_template.json
python3 tools/calibrate_io.py --measurements runs/b1_b7_measured.json --arch mi300x --out runs/calibration_io_custom.json --dry-run

# 2. 从 rocprofv3 地址 trace 或 ATT code.json 拟合 VA 与 stall 标定参数
python3 tools/calibrate_io.py --fit-va path/to/addr_trace.csv
python3 tools/calibrate_io.py --parse-att path/to/code.json

# 3. 8 轴对齐回归套件（Axis 0-7）
# 3a. 快速回归（~22s，analytic）
python3 -m orchestrator benchmark --kernel-mode fast --serving-mode cycle --out-dir runs/align_analytic
# 3b. 真实 .co 指令级标定回归
python3 -m orchestrator benchmark --kernel-mode cycle --microarch-mode fast --serving-mode cycle --out-dir runs/align_real
# 3c. 只跑指定轴（未选中的轴输出 SKIPPED，不会误标 PASS）
python3 tools/alignment_benchmark_suite.py --axes 0,3,4 --out-dir runs/align_subset

# 4. 代码级单元测试与 C++ 回归
python3 -m unittest discover -s modules/kernel_isa/tests -p "test_*.py"
python3 -m unittest discover -s modules/framework_graph/tests -p "test_*.py"
python3 -m unittest discover -s modules/serving/tests -p "test_*.py"
python3 -m unittest discover -s orchestrator/tests -p "test_*.py"
bash regress.sh
```
- **8 轴门控含义**：`ALL PASS`（仅当 8 轴全选且全部 `accuracy_ok=True`）、`FAIL`（存在超阈值的轴，详见 [SIMULATOR_ALIGNMENT_GUIDE.md](SIMULATOR_ALIGNMENT_GUIDE.md#L95-L112)）、`SMOKE`（用了 `--fast-axis2` 截断）、`SKIPPED AXES`（未全选）。

---

## 4. 核心指标解读速查表（看什么、怎么判异常）

| 所属层 | 指标字段 | 物理意义 | 健康 / 合理信号 | 异常信号与常见根因 |
|---|---|---|---|---|
| **L3** | `kv_blocks` / `hbm_budget` | 可用 KV 块数与显存余量 | 符合 `TP/DP/EP` 切分与 `gpu_mem_utilization` | 异常偏小/为 0：误用了 TP1 或未开 EP 切分 |
| **L2** | `comm_ir.validation.unresolved_count` | 未归属 local/peer 的全局访存数 | **`0`** | `>0`：缺 DWARF（`-g`）或使用了未知 SRD 寻址模式 |
| **L2** | `loop_diagnostics.nested_aux_capped_loops` | 被封顶防止 `2^d` 爆炸的嵌套回边数 | 大核（>200 BB）>0 且耗时 <2s | 若为 0 且卡死 >30s：回边判定或前向环异常 |
| **L2** | `match_tier` (`KernelStore`) | `.co` 二进制匹配精度 | `exact_co`（至少关键算子） | `index_only` / `missing_co`：未设置 `HSIM_IMAGE_CATALOG_DIR`，或提取时未传 `--model` 触发缺失算子自动补全 |
| **L1** | `stalls.vmcnt` / `stalls.barrier` / `stalls.mshr` | 访存等待 / 同步等待 / MSHR 队列满 | 通信核以 `vmcnt` + `barrier` 为主；计算核以 `pipe`/`dep` 为主 | `barrier` 畸高：静态循环展开失衡或 `nop2p` 多阶段同步 |
| **L1** | `ipc` / `l2_hit` / `hbm` | 指令吞吐与片上缓存命中 | 符合算子特征（copy/comm IPC 低、GEMM 高） | `l1_hit==0` 且 `mshr` 极高：check trace 地址步长或 cache modifier (`nt`/`sc1`) |
| **IO** | `exposed_comm_us` / `overlap_ratio_pct` | 暴露在关键路径的通信与重叠率 | 大 batch prefill 重叠率 60%–85% | `overlap=0%`：检查是否误关 `--no-multi-stream-overlap` 或走了串行模式 |
| **IO** | `wait_flag_spin` / `wait_release_ack` | 自旋等待与写回释放栅栏开销 | 热点倾斜越高 `wait_flag_spin` 越大；write-through 显著降低 `wait_release_ack` | `deadlock_detected=true` 或 `wait_match_rate_pct < 100%` |
| **IO** | `remote_lat` P50/P99/Max & `dispersion` | 跨卡/跨 IOD 尾延迟离散度 | MI300X 4-IOD 离散度 > MI355X 2-IOD > Switch | 极端 P99 尖峰：hot_experts 未开 EPLB 或低位哈希撞同一 IOD |
| **L4** | `TTFT` / `TPOT` / `Interactivity` / `Tot tok/s` | 真实推理服务 SLA 与吞吐 | 随并发单调变大后吞吐饱和 | 与实测差 >25%：见 §5 偏差分析逐层排查 |

---

## 5. 与真实硬件运行的偏差来源与调参清单

**基本原则：在未导入目标集群真实 B1–B7 与 `calibration.json` 之前，所有仿真结果仅代表 `uncalibrated_estimate`（用于相对加速比、瓶颈排序与方案方向性验证），不能直接承诺真机绝对微秒精度。**

| 偏差来源 | 具体表现 | 影响层 | 排查 / 调整文件 |
|---|---|---|---|
| **1. `fast` (analytic) vs `cycle` (真实 `.co`)** | `fast` 模式用 roofline/解析公式估算，往往忽略指令发射、waitcnt 排水与 VGPR occupancy 限制，绝对延迟常偏乐观 | L2 / L4 | 精度对比务必改用 `--kernel-mode cycle`（或 `orchestrator run --preset hybrid-co`）；缓存检查 `runs/kernel_cache_*.json` |
| **2. 静态 CFG `loop_iters` 与分支概率** | 静态 `.co` 没有真实运行时的 `token_num` / `hidden_dim` 分支结果，默认 `loop_iters=8`、`branch_prob=0.25`，嵌套回边已封顶 `×1`；**不能把 L1 `wall_us` 直接等价为真机 kernel 耗时** | L1 / L2 | 依据真实模型 shape 计算 chunk 数传入 `--loop-iters`（如 DeepSeek-R1 BF16 `H=7168` → 7）；若要真动态分支需喂 `--rocprofv3` ATT `code.json` 或 `--addr-trace` |
| **3. 单卡 L1 vs 多卡真实 xGMI 互联** | `cfg_inspector --run-l1-sim` 默认 `gpus=1`，**不包含跨卡 xGMI RTT、链路争用与远程原子排队** | L1 | 评估多卡通信必须走 `io_modeling_studio --engine microarch` 或 `heterosim_cpu --fabric-topology` |
| **4. `heterosim_cpu` `waves_per_cu=8` 槽位限制** | MI300X `fast` 模式下调优表里的 `wpb=10`/`16` 会报 `workgroup waves > waves_per_cu (8)`，需封顶 8 waves 测试 | L1 | `modules/microarch/src/hsim_core.h` / `hsim_model.h`（或测试脚本封顶 `<=8`） |
| **5. 未校准的 IO / NUNA / SDMA 参数** | 默认 `hop_cyc=60`、`sdma_doorbell=1800`、`base_fabric_rtt_us` 为公开资料与文献初值，不同 BIOS/固件/驱动版本会有差异 | IO | 用 `tools/calibrate_io.py` 导入目标机 B1–B7 实测生成 `calibration_io.json`；配置位于 `modules/microarch/config/calibration_io.json` |
| **6. Host / HIP Graph / 调度开销** | `full_decode_only` / `piecewise` 分桶填充与 Python CPU 发射间隙在低 batch decode 时占比极高（20–40%） | L4 | 检查 `modules/framework_graph/src/adapter.py` 中 `FRAMEWORK_PROFILES` 的 `host_prep_base_us`、`host_prep_per_seq_us`、`host_hip_graph_us_per_kernel`、`host_eager_us_per_kernel`；可传 `--rocprofv3-cal` 校准 |
| **7. MoE 路由倾斜与 EPLB 假设** | 实测流量常有 4 个热点专家吃 60–80% token；误用 `uniform` 会大幅低估 incast 尾延迟和 MegaMoE 融合收益 | IO / L4 | 在 `IoStudyConfig` 显式设 `routing_dist="hot_experts"` 或 `"zipf"` 与 `eplb_enabled` |
| **8. 特定实现口径与跨代调优表混用** | 例：FlyDSL `combine_bf16_fp8bw` 强制 `skip_stage1=True`（Stage 1 融在 GEMM2 epilogue），不可与独立完整版 MORI combine 直接比指令数；FlyDSL 调优表目前仅含 `gfx950` 而无 `gfx942` 实测值 | L2 / IO | 做 A/B 对比前先确认两边阶段边界与调优表 `gpu_arch` 一致 |
| **9. 校准 JSON 静默偏置或 ground-truth 混入** | 调试新镜像时若不传 `include_io_ground_truth=False`，`load_host_launch_specs` 会合并仓内旧镜像快照 | 全层 | 验证新镜像先用 `include_io_ground_truth=False` 和 `--no-cal` 对照基线 |

**偏差排查固定顺序（切忌直接改端到端总系数）**：
1. 先跑 `io_modeling_studio --action verify` + `orchestrator benchmark --axes 0` 确认物理自检与配置解析零错误；
2. 确认用的是真实 `.co` (`kernel_mode=cycle`) 且 `match_tier=exact_co`、`unresolved_count=0`；
3. 核对 Launch 几何（`ctas`/`warps`/`split_k`/`block_m`）是否来自镜像真实调优表；
4. 用 L1 单核对标 `rocprofv3` kernel duration → 再对标通信 RTT/带宽（`calibration_io.json`）→ 最后调 L4 `host_prep_*` / Graph / 抢占策略。

---

## 6. 全仓主要实现文件总索引（便于检查与调整）

### 6.1 公共契约与拓扑（`contracts/`）
| 文件 | 职责与调整场景 |
|---|---|
| `contracts/schemas.py` | L1–L4 标准数据结构（`TraceJob`、`MicroarchMetrics`、`FrameworkBundle`、`ServingMetricsReport`） |
| `contracts/system.py` | 系统级配置与跨层公共类型 |
| `contracts/topology.py` | xGMI / NVLink / PCIe / RDMA 拓扑带宽与跳数模型 |
| `contracts/oracle.py` | 跨层 Oracle 抽象接口 |
| `contracts/serving_helpers.py` | 服务级公共辅助函数 |

### 6.2 Layer 1 微架构引擎（`modules/microarch/`）
| 文件 | 职责与调整场景 |
|---|---|
| `heterosim_cpu` | 编译好的 C++ 微架构仿真引擎（含 L1/L2/HBM/NUNA/SDMA/Fabric/Shadow Sync） |
| `src/hsim_core.h`, `src/hsim_model.h`, `src/hsim_trace.h` | 指令发射、Scoreboard、Cache/MALL、`BR_LOOP`、`OP_BARRIER`、NUNA/SDMA/Fabric 核心实现（改硬件行为改这里后重编译） |
| `config/calibration.json`, `config/calibration_io.json` | 经验校准系数与 IO B1–B7 标定参数 |
| `python/cli.py`, `python/runner.py` | Python CLI 入口与进程调度封装 |
| `python/fabric_topology.py` | 由 `SystemTopology` 生成 `--fabric-topology` 路由 JSON |
| `python/htr_memio_bridge.py` | `.htr` 到一致性/原子操作分析桥接 |

### 6.3 Layer 2 算子、CFG、Comm-IR 与 Scale-Up IO（`modules/kernel_isa/`）
| 文件 | 职责与调整场景 |
|---|---|
| `cli.py`, `src/operator_engine.py`, `src/cycle_oracle.py`, `src/fast_oracle.py` | 算子套集评估、`cycle` / `fast` 预测与缓存 |
| `src/kernel_store.py` | `KernelStore`、`infer_kernel_metadata`、`select_kernel`、`load_host_launch_specs`、`lookup_*`（改选核优先级或调优查找规则改这里） |
| `src/isa_extractor.py` | AMDGPU `.co` / `.s` / `rocprofv3` 解析并输出 `.htr` |
| `src/cfg_inspector.py` | 基本块 CFG 构建、`_refine_loops_and_semantics` 嵌套回边封顶、可选调用 L1 仿真 |
| `src/comm_ir.py`, `src/hsaco_meta.py` | Comm-IR 原语标注（`put`/`put_signal`/`get`/`wait_until`/`fence`/`quiet`）、`lds_kib` 与 `NT_AMDGPU_METADATA` 解析 |
| `io_cli.py`, `src/io_oracle_mixin.py` | 集合通信算法选型（autotune/ring/tree/oneshot/twoshot/sharp） |
| `src/io_modeling_studio.py`, `src/comm_htr_builder.py` | S4–S7 Scale-Up IO 协同仿真、4 项自检、Perfetto 导出、`HARDWARE_PROFILES`（新增 GPU 拓扑改这里） |
| `src/io_image_extractor.py`, `config/io_image_ground_truth.json`, `config/io_validation_and_dse.json` | 静态镜像 ground-truth 读取、FlyDSL 调优表查表与验证报告数据 |
| `src/io_calibration_interfaces.py` | ASTRA-sim 3.0 workload 导出与校准接口 |
| `src/gpu_registry.py`, `assets/kernel_manifest.json` | 内置 GPU 规格与 50 个基准 AITER `.co` 清单 |

### 6.4 Layer 3 框架提取与计算图（`modules/framework_graph/`）
| 文件 | 职责与调整场景 |
|---|---|
| `cli.py`, `src/pipeline.py` | L3 提取与分析 CLI 主流程 |
| `src/image_extractor.py` | CLI / 环境变量解析（QuickReduce、MLA fusion、HIP Graph 等） |
| `src/adapter.py` | `FRAMEWORK_PROFILES`（Host/Graph 开销常数）与 `compute_model_hbm_budget()`（权重/KV/DSA 显存切分） |
| `src/dryrun_tracer.py` | L3 DAG 计算图生成与 `compute_l3_launch_geometry()`（消费 `host_launch_specs`） |
| `src/kernel_registry_probe.py`, `src/sglang_exec_probe.py` | CPU-only 注册表与 SGLang 执行路径探针 |
| `assets/profiles/*.json` | 7 份标准化实测基准 Profile（Axis 0 审计对象，不要写入临时实验文件） |

### 6.5 Layer 4 服务级仿真与顶层编排（`modules/serving/`, `orchestrator/`）
| 文件 | 职责与调整场景 |
|---|---|
| `modules/serving/cli.py`, `src/engine.py` | L4 CLI 入口与模式分发 |
| `src/des_engine.py`, `src/fast_engine.py` | 离散事件调度（DES）与稳态分析模型 |
| `src/step_oracle.py` | 单步算子+通信+QuickReduce+MLA+HIP Graph 耗时聚合 |
| `src/kv_cache.py`, `src/moe_routing.py`, `src/pd_disagg.py` | KV Cache 池/抢占、MoE 路由分布与 PD 分离 KV 传输 |
| `src/alignment_suite.py` | Axis 0–7 八轴对齐回归实现 |
| `orchestrator/__main__.py`, `cli.py`, `pipeline.py`, `config.py`, `comparator.py` | 4 层编排、`run`/`compare`/`benchmark`/`inspect` 与报告汇总 |

### 6.6 独立工具（`tools/`）
| 文件 | 职责 |
|---|---|
| `tools/hsim_image_ingest.py` | 离线 Docker 镜像提取器（`v1.11.0` 支持 `--model`、全并行拓扑 `--parallel`/`--tp-size`/`--dp-size`/`--ep-size`/`--pp-size`、`--launch-cmd` 及 `--from-bundle` 上游继承；单次完成自适应提取与 Triton AOT 补全） |
| `tools/safe_catalog_unpack.py` | `.tar.gz`/`.zip`/`.json` 安全解包与增量 merge |
| `tools/dryrun_pack.py` | 离线生成 L1–L4 dry-run 探测包 |
| `tools/io_suite.py` | M0 + M5/M6 10 项 C++ 验证 + DSE 矩阵统一入口 |
| `tools/calibrate_io.py` | B1–B7 微基准导入、VA 拟合、ATT 解析与 `calibration_io.json` 生成 |
| `tools/alignment_benchmark_suite.py` | `alignment_suite.py` 兼容入口 |
| `tools/deepseek_r1_e2e_sim.py`, `tools/serving_des.py` | 独立 E2E / DES 兼容入口 |
