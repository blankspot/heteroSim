# HeteroSim 全功能无 UI 手动 CLI 仿真操作手册

> **文档版本**：v2.3（对应仓库当前实现：`heterosim_cpu v2.9+` 含 `FENCE`/`WAIT_SIGNAL` 零超时修复、`hsim_image_ingest.py v1.11.0`、严格闭环 `--preset full-cycle` 含 `io_mode="microarch"` 8 卡 `cycle` 全互连 mesh + `all_loops` + `enable_cosim` + `fabric_topology` + `strict_layer_trace` + Stage 3.5 Microscope）  
> **阅读主线**：本文档按 **`L4(负载与并发约束输入) → L3 → 镜像提取 → L2 → L1 → L4(DES 闭环输出验证)`** 的闭环顺序组织，以 **`full-cycle`** 作为主线（§2），每一步输入输出首尾相连；各层独立仿真、`fast`/混合预设、A/B 对比、离线 `--from-docker` 提取、PD 分离、硬件标定与 8 轴回归等**全部既有功能**完整保留在 §3。  
> **配套文档**：镜像提取设计见 [IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md](IMAGE_INGEST_DESIGN_AND_ADAPTATION_GUIDE.md)；硬件标定见 [IO_CALIBRATION_RUNBOOK.md](IO_CALIBRATION_RUNBOOK.md)；对齐方法论见 [SIMULATOR_ALIGNMENT_GUIDE.md](SIMULATOR_ALIGNMENT_GUIDE.md)。

---

## 1. 总览：闭环 `L4 → L3 → 镜像 → L2 → L1 → L4` Full-Cycle 主线

完全脱离 Web UI 的核心机制是：**统一负载/并发变量（Stage 0）+ 上游产物 JSON（`01_framework_bundle.json` / `dryrun_pack`）+ `export HSIM_IMAGE_CATALOG_DIR=<catalog_dir>` 逐层向下传递**，最后回到 L4 校验是否满足业务 SLA，不满足则回退调整并行模式或部署形态。

```mermaid
flowchart TD
    subgraph Main["主线流程 · Full-Cycle（§2，必走）"]
        direction TB
        S0["Stage 0 · L4 负载与并发输入<br/>export HSIM_MODEL / HSIM_PARALLEL / HSIM_CONCURRENCIES / HSIM_BATCH_TOKENS"]
        S1["Stage 1 · L3 框架配置与计算图 (cycle)<br/>modules.framework_graph.cli<br/>产出: runs/01_framework_bundle.json"]
        S2["Stage 2 · 镜像提取与激活<br/>hsim_image_ingest.py --from-bundle + safe_catalog_unpack.py<br/>产出: export HSIM_IMAGE_CATALOG_DIR"]
        S3["Stage 3 · 一键 Full-Cycle 端到端<br/>python3 -m orchestrator run --preset full-cycle<br/>产出: runs/e2e_full_cycle/e2e_report.json"]
        S4["闭环验收 · L4 SLA 检查<br/>不达标则回到 Stage 0 调整并行/并发/部署形态"]
        S0 ==>|"并行模式 / 模型 / ISL / OSL"| S1
        S1 ==>|"--from-bundle"| S2
        S2 ==>|"bundle + catalog"| S3
        S3 ==>|"TTFT / TPOT / 吞吐"| S4
    end

    subgraph Drill["单层显微镜与逐层手动拆解（§2 Stage 4，按需排查）"]
        direction TB
        D1["4a · L2 算子套集 (同源 CycleOracle)<br/>modules.kernel_isa.cli -> 02_l2_cycle.json"]
        D2["4b · L2 单核 CFG + Comm-IR (单核显微镜)<br/>cfg_inspector --from-bundle --batch-tokens -> cfg_trace.htr"]
        D3["4c · L1 C++ 微架构引擎 (单核显微镜)<br/>heterosim_cpu --trace cfg_trace.htr"]
        D4["4d · Scale-Up IO 协同 (多卡 IO 显微镜)<br/>io_modeling_studio --engine microarch --from-bundle --batch-tokens"]
        D5["4e · L4 服务级 DES (同源 DES，传相同 IO 开关)<br/>modules.serving.cli --bundle --io-mode microarch -> 03_serving_cycle.json"]
        D1 --> D2
        D2 -->|"cfg_trace.htr"| D3
        D3 --> D4
        D4 --> D5
    end

    subgraph Opt["可选额外功能（§3）"]
        direction TB
        O1["Dry-Run 探测包 (增强 Stage 1)<br/>tools/dryrun_pack.py -> deepseek_exec_info.json"]
        O2["Fast / 混合预设 & A/B 对比<br/>orchestrator {--preset hybrid-co, compare}"]
        O3["专项工具<br/>model-bind / --from-docker / isa_extractor / io_cli / PD 分离 / Open-loop"]
        O4["硬件标定与 8 轴回归<br/>calibrate_io.py / orchestrator benchmark / regress.sh"]
    end

    S2 -.->|"复用 bundle + catalog + HSIM_BATCH_TOKENS"| D1
    S1 -.-> O1
    S3 -.-> O2

    classDef mainNode fill:#1e3a5f,stroke:#58a6ff,stroke-width:2px,color:#f0f6fc;
    classDef drillNode fill:#1f2937,stroke:#8b949e,stroke-width:1px,color:#e6edf3;
    classDef optNode fill:#21262d,stroke:#6e7681,stroke-dasharray:4 3,stroke-width:1px,color:#c9d1d9;
    class S0,S1,S2,S3,S4 mainNode;
    class D1,D2,D3,D4,D5 drillNode;
    class O1,O2,O3,O4 optNode;
```

> **图例**：**粗实线（`==>`）+ 蓝框** = 必走 Full-Cycle 主线；**细实线（`-->`）+ 灰框** = 逐层手动拆解（替代 Stage 3 排查单层）；**虚线（`-.->`）+ 虚线框** = 可选额外功能（§3）。

### 命令速查（主线 Full-Cycle vs 额外功能）

| 分类 | 阶段 / 目的 | CLI 入口 | 上游输入 → 下游输出 | 主要实现文件 |
|---|---|---|---|---|
| **主线** | Stage 0 · L4 负载与并发定义 | Shell `export HSIM_*` | 业务 SLA → 决定并行模式与 `batch_tokens` | — |
| **主线** | Stage 1 · L3 计算图与显存预算 | `python3 -m modules.framework_graph.cli --mode cycle` | `profile`/`config.json` + 负载 → `runs/01_framework_bundle.json` | `modules/framework_graph/cli.py` |
| **主线** | Stage 2 · 镜像提取与激活 | `tools/hsim_image_ingest.py image-ingest --from-bundle` + `safe_catalog_unpack.py` | Docker 镜像 + bundle → `HSIM_IMAGE_CATALOG_DIR` | `tools/hsim_image_ingest.py` |
| **主线** | Stage 3 · 一键 Full-Cycle 端到端 | `python3 -m orchestrator run --preset full-cycle` | bundle + catalog + 负载 → `runs/e2e_full_cycle/` | `orchestrator/pipeline.py` |
| **主线** | 4a · L2 全套算子 `cycle` | `python3 -m modules.kernel_isa.cli --mode cycle --microarch-mode cycle` | catalog + bundle → `runs/02_l2_cycle.json` | `modules/kernel_isa/cli.py` |
| **主线** | 4b · 单核 CFG + Comm-IR + `.htr` | `python3 -m modules.kernel_isa.src.cfg_inspector --from-bundle --fidelity cycle` | `.co` + bundle + `batch_tokens` → `cfg_graph.json` + `cfg_trace.htr` | `modules/kernel_isa/src/cfg_inspector.py` |
| **主线** | 4c · L1 C++ 微架构引擎 | `./modules/microarch/heterosim_cpu --fidelity cycle --trace ...` | `cfg_trace.htr` → 周期/stall/缓存/IO 指标 | `modules/microarch/src/hsim_core.h` |
| **主线** | 4d · Scale-Up IO 微架构协同 | `python3 -m modules.kernel_isa.src.io_modeling_studio --engine microarch --from-bundle` | catalog + bundle + `batch_tokens` → `io_microarch.json` | `modules/kernel_isa/src/io_modeling_studio.py` |
| **主线** | 4e · L4 服务级 DES 闭环验证 | `python3 -m modules.serving.cli --bundle ... --mode cycle --oracle-mode cycle --microarch-mode cycle` | `01_framework_bundle.json` + 负载 → `03_serving_cycle.json` | `modules/serving/cli.py` |
| 额外 | Fast / 混合预设与 A/B 对比 | `orchestrator run --preset {full-fast,fast-des,hybrid-co}` / `compare` | 见 §3.1 | `orchestrator/comparator.py` |
| 额外 | 直接传参镜像提取 / `model-bind` / `--from-docker` / `isa_extractor` / `io_cli` / `io_suite.py` / PD 分离 / Open-loop | 见 §3.2 | 见 §3.2 | 见 §6 |
| 额外 | 硬件标定与 8 轴对齐回归 | `tools/calibrate_io.py` / `orchestrator benchmark` / `regress.sh` | 见 §3.3 | `modules/serving/src/alignment_suite.py` |

---

## 2. 主线实操：闭环 `L4 → L3 → 镜像 → L2 → L1 → L4` Full-Cycle 仿真

### 前置检查
```bash
cd /path/to/heteroSim  # 进入仓库根目录

# 确认 C++ 微架构引擎可执行 & 查看内置资产
./modules/microarch/heterosim_cpu --help | head -n 5
ls modules/framework_graph/assets/profiles/
ls modules/microarch/config/calibration*.json
ls modules/kernel_isa/config/
```

---

### Stage 0 · L4 业务负载与并发输入（决定并行模式与算子选择）

在动手生成计算图和提取镜像之前，**先定下目标业务场景与并发区间**——它直接影响后续三层的选择：
- **影响 L3 并行模式选型**：低并发追求最低 TPOT 通常选 `tp8`（减少 EP dispatch/combine 启动开销）；高并发/大 MoE 追求总吞吐与 KV 余量通常选 `ep8` / `dp+tp+ep` / PD 分离。
- **影响 L2 / IO 算子与调优表命中**：不同的活跃 `batch_tokens`（M）会命中不同的 AITER GEMM/FMoE tile（`block_m`/`split_k`）、不同的 MORI 调优表行（`block_num`/`warp_num_per_block`）以及低延迟核（`IntraNodeLL`）vs 高吞吐核（`IntraNode`）。

```bash
# 定义本次仿真的统一输入规格（后续 Stage 1~4 全部复用这组变量）
export HSIM_IMAGE="lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915"
export HSIM_PROFILE="modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json"
export HSIM_MODEL="deepseek-r1-671b"   # 或 ~2 KB 的 HuggingFace config.json 路径（无需权重）
export HSIM_GPU="mi300x"
export HSIM_PARALLEL="ep8"             # 低并发延迟优先可改 tp8；混合并行如 dp2_tp4_ep8
export HSIM_CONCURRENCIES="1 8 32"     # 目标并发扫描列表
export HSIM_BATCH_TOKENS=32            # 传给 L2/CFG/IO 的典型单步活跃 token 数
export HSIM_ISL=1024
export HSIM_OSL=512
export HSIM_NUM_REQS=32
export HSIM_MTP_K=1
export HSIM_MTP_ALPHA=0.80
```

> **模型 shape 从哪里来？（不需要权重文件）**
> - 模型维度（`hidden_size`、`num_hidden_layers`、`n_routed_experts`、`top_k`、`kv_lora_rank`、`moe_intermediate_size` 等）**不是**从 SGLang 源码提取，也**不需要**下载几百 GB 的模型权重（`*.safetensors`）。
> - 来源只有两种：① HeteroSim 内置规格表 `BUILTIN_MODELS`（`modules/framework_graph/src/adapter.py`），如 `deepseek-r1-671b`、`qwen3-235b-a22b`、`glm-5.3-fp8`、`kimi-k2.5`、`llama-3.3-70b`；② 用户传入的 HuggingFace `config.json`（仅约 2 KB 文本 JSON）。

---

### Stage 1 · L3 框架配置、拓扑、显存预算与计算图（`--mode cycle`）

```bash
# 生成主线共享的上游产物 runs/01_framework_bundle.json（--mode cycle）
python3 -m modules.framework_graph.cli \
  --mode cycle \
  --profile "$HSIM_PROFILE" \
  --model "$HSIM_MODEL" \
  --gpu "$HSIM_GPU" --parallel "$HSIM_PARALLEL" \
  --out runs/01_framework_bundle.json --analyze --report-md runs/01_framework_report.md
```
- **输出**：`runs/01_framework_bundle.json`（含 `model_spec`、`provenance.topology`、`hbm_budget`、`execution_graph` 与全部 `co_role`）与 `runs/01_framework_report.md`。
- **检查点**：打开 `runs/01_framework_bundle.json`，核对并行切分（`tp_size`/`dp_size`/`ep_size`）、每卡权重显存、剩余 KV Cache 块数、`kv_block_size`、`hip_graph_mode`；若已激活 `HSIM_IMAGE_CATALOG_DIR`，核对算子 Launch 几何来源是否为 `image_mori_tuning_json` / `image_aiter_tuned_csv` / `image_host_allreduce`（而非 `heuristic`）。

#### 可选增强：`tools/dryrun_pack.py`（离线深度探测包）
> **v1.12.0 一体化提取**：`tools/hsim_image_ingest.py image-ingest` 已内置零依赖 L3/L4 框架探针，会自动在同一个 `.tar.gz` 内打包 `dryrun/{runtime_probe,framework_profile,deepseek_exec_info,dryrun_pack}.json`。跨主机场景下只需在镜像主机执行一次 `hsim_image_ingest.py`，将 `.tar.gz` 通过 Web UI 流式上传（最大 **2 GB**）或 `tools/safe_catalog_unpack.py` 解包至仿真主机，设置 `export HSIM_IMAGE_CATALOG_DIR=<catalog_dir>` 后，L3 会自动消费内嵌的 `dryrun/` 配置与 `sim_overrides`（显式 `--launch-cmd` 与 `--dryrun-pack-dir` 始终优先级最高）。

如果需要额外抽取 SGLang `execution_graph.json`、`sglang_kernels_registry.json` 与 `isa_path/` 全路径采集包，仍可运行 `dryrun_pack.py`（支持 `--pack-tar` 直接打包用于离线跨机上传）：
```bash
python3 tools/dryrun_pack.py \
  --model deepseek-r1 --gpu "$HSIM_GPU" --gpus 8 --parallel "$HSIM_PARALLEL" \
  --out-dir runs/dryrun_dsr1_mi300x --pack-tar runs/dryrun_dsr1_mi300x.tar.gz
```
- **5 类实际产出**：① `framework_profile.json` + `runtime_probe.json`；② `deepseek_exec_info.json`（SGLang+DeepSeek AST 剖析回写 `sim_overrides`）；③ `framework_bundle.json` + `execution_graph.json`；④ `isa_path/` + `traces/*.htr` + `sglang_kernels_registry.json`（可选）；⑤ `dryrun_pack.json` + `report.md`（明确列出无 GPU 拿不到的 `gaps` 及真机 `rocprofv3` 命令）。
- **关于 `--enable-pytorch-dryrun` 的诚实说明**：`dryrun_tracer.py` 中的该开关**并未真正执行** SGLang/vLLM 自己的 `model.forward()`，只在 `torch.device("meta")` 下运行一段手工合成的 `mm`/`bmm`/`rms_norm` 探针，图结构仍是 `rule_spec_dag`（`trace_metadata_only=True`），仅附加 `traced_mm_ops`/`traced_bmm_ops` 计数和 `raw_traced_aten_ops`。日常仿真**无需特意开启**。
- **职责分工**：`hsim_image_ingest.py`（`v1.12.0+`）一次产出 L1/L2/IO `.co` 与内嵌 `dryrun/` 框架探针（适合镜像与仿真器分离的跨主机单包离线搬运）；`dryrun_pack.py` 在需要完整仓库侧 `execution_graph.json` / `isa_path/` 时作为增强包使用，通过 `--dryrun-pack-dir` 或 `--pack-tar` 离线上传串联。

---

### Stage 2 · 镜像算子资产提取与激活（消费 Stage 1 → 输出 `HSIM_IMAGE_CATALOG_DIR`）

`hsim_image_ingest.py v1.12.0` 在**一次提取**内完成按真实模型和并行拓扑的自适应提取（含内嵌 L3/L4 `dryrun/` 框架探针，默认 `--max-co-mb 512`）：
- **启用 EP（`is_moe && ep_size > 1`）**：按目标 `(ep_size, experts_per_rank, hidden_dim, scale_dim)` 编译 MORI/FlyDSL 通信核并排序调优表；
- **纯 TP / Dense（`ep_size == 1`）**：自动跳过 MORI/FlyDSL EP 编译（大幅提速），并将匹配 `N{hidden_dim}` 的 AllReduce 核（如 `N8192`、`N7168`）提权到 Pass-0 必打包；
- **自动补全缺失 `glue_*`**：扫描完 `.co`/`.so` 后，对仍缺失的必需 `glue_*` 角色自动执行 CPU-only Triton AOT 编译。

```bash
# Step A (推荐，衔接 Stage 1): --from-bundle 自动继承 model、并行拓扑、gfx_arch 及 L3 DAG 所需全部 co_role
#   也支持传入 runs/dryrun_dsr1_mi300x 目录或标准化 profile.json（仍可用显式 --parallel/--tp-size 覆盖）
python3 tools/hsim_image_ingest.py image-ingest \
  --image "$HSIM_IMAGE" \
  --from-bundle runs/01_framework_bundle.json \
  --pack-mode curated \
  --out runs/sglang_catalog.tar.gz

# Step B: 安全解包到本地目录（等价于 Web UI 上传动作；输出 JSON 含 catalog_id）
python3 tools/safe_catalog_unpack.py \
  --input runs/sglang_catalog.tar.gz \
  --orig-name sglang_catalog.tar.gz \
  --catalogs-root runs/image_catalogs

# Step C: 注入当前 Shell 会话（所有下游 CLI 自动读取；替换 <catalog_id> 为 Step B 输出值）
export HSIM_IMAGE_CATALOG_DIR="$(pwd)/runs/image_catalogs/<catalog_id>"
```

**校验 `HSIM_IMAGE_CATALOG_DIR` 已正确生效（防静默回落）**：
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
- `tok32_disp["source"] == "image_mori_tuning_json"`（而非空或旧 ground-truth fallback）；
- 若使用了 `--from-bundle`，核对 `image_catalog.json` 内 `ingest_diagnostics.bundle_role_coverage.missing` 为空。

---

### Stage 3 · 一键 Full-Cycle 端到端编排（统一最细粒度主线入口）

`--preset full-cycle` 自动开启仓库内**全部最细粒度引擎开关**（显式命令行参数仍可覆盖）：
- **4 层全 `cycle`**：`framework_graph=cycle` + `kernel_isa=cycle` + `microarch=cycle`（计算核严格 `heterosim_cpu --fidelity cycle`）+ `serving=cycle`（DES）；
- **`--all-loops`**：展开全部循环（不仅主循环）；
- **`--io-mode microarch --io-algo autotune`**：节点内集合通信联合调用 packet 级 `L2IoEngine` 与缓存化的 C++ `io_modeling_studio` 多卡微架构（NUNA 4-IOD/2-IOD、热点路由倾斜、EPLB、SDMA 4 阶段、Shadow Sync，扣除 `--zero-io-limit` 避免重复计费 GEMM）；
- **`--preset deep-cycle`（原 `full-cycle` 端到端预设）**：默认 `io_mode=microarch`, `all_loops`, `enable_cosim`, `fabric_topology`，支持可选 `--with-microscope` 启动 Stage 3.5 旁路观察窗（`feedback_mode=sidecar_observation_only`，4b/4c/4d **不**反写 L4 指标）；
- **`--preset full-cycle`（默认严格闭环 L4→L1 预设，与 `orchestrator/configs/full_cycle.json` 完全对齐）**：在 `deep-cycle` 基础上默认开启 `--with-microscope --strict-layer-trace --lockstep-layer --lockstep-scope both`（Stage 4e `4e_lockstep_layer` 已纳入默认配置；如需跳过可传 `--no-lockstep-layer` 或改用 `--preset deep-cycle`）：① 计算缓存键隔离（`_cal_sig` 附加 `strict_l1_v1_exact32_fd48`，绝不误命中 `deep-cycle` 缓存），L2→L1 打开 `--nuna-iods / --nuna-port-hash 1 / --nuna-nps 1 / --remote-lat-stats 1`，将精确循环上限放宽至 `32`（大网格 `>64 CTA` 为 `16` 以控峰值内存）并启用稳态 `(4, 8)` 有限差分与更细的 token/KV/skew 量化网格；② L4 通信路径内**闭环执行** 4b/4c（真实通信 `.co`、`mi300x-hf`/`mi355x-hf` cycle、NUNA+SDMA + `--zero-io-limit 1` 分离本卡执行底盘 `T_local_4b4c`）与 4d（8 卡 `sim_scale=full` + **`fidelity=cycle` 真全互连 all-to-all mesh**，`ev_timeouts=0`；EP8 走路由加权 `mori_ep_staged`，TP8 按 512 KB 阈值自动切换 `custom_allreduce_1stage`/`2stage`），按 `max(T_local_4b4c, T_fabric) + beta_serial * min(T_local_4b4c, T_fabric)` 直接驱动 L4 性能（`feedback_mode=closed_loop_l4_driven`）；③ Stage 4e 跨层连续真实 `.co` 锁步默认覆盖 `decode+prefill`（`lockstep_layers=representative`），并透传 `cal_file` / `no_cal`；Stage 3.5 Microscope 在单点 `run` 与批量 `run_matrix` 下均执行，且按 `dp_size` 推导每卡 token 数（TP8 `dp_size=1` 保留完整 batch），Perfetto 时间线直接复用 Stage 4d 的 `cycle` 仿真结果；④ 内置 single-flight 去重与信号量限流，避免高并发计算核与 8 卡 IO 核同时运行导致低内存宿主机 OOM；⑤ **默认校准与 dry-run 策略**：`no_cal=false`（开启 `calibration.json` 硬件机理级延迟与 SMU TDP DVFS 校准，不默认开启 `--no-cal`）；`enable_pytorch_dryrun=false`（仅合成 meta-tensor 探针、不提升精度；若已有离线镜像探测包请显式传 `--dryrun-pack-dir`）；
- **口径与防双计**：`deep-cycle --with-microscope` 下单卡 4b/4c 仅作旁路观察（不计入端到端通信总量）；`full-cycle` 闭环模式下仅取 4b/4c 的 `--zero-io-limit 1` 本卡执行时间 `T_local_4b4c`（不含远端线速），与 4d+packet 的 `T_fabric`（`alltoall` 固定同步开销按 `0.5/0.5` 对称分摊）经 `max + beta_serial * min` 组合，避免重复计费远端线速；消融实验仍隔离在 `ablations` 下；缺失 `.co` 算子记录至 `missing_operators.json` 并生成回退 `.htr` trace（同一 fatbin 内多 symbol 通信核按 `(co_path, symbol, op_tag)` 去重）；
- **`--enable-cosim` + `--fabric-topology`**：计算/通信重叠（`flow_launch="concurrent"`，按重叠比例作用到闭环通信耗时）与多跳拓扑路由；注意 `cosim` 仅在 MoE 层 TBO（two-batch overlap）激活时才被调用（`step_oracle._eval_tbo_overlap_us`），小并发下 `tbo_active_pct=0`、`cosim_calls=0` 属正常；
- **统计提示**：`--num-requests` 过小（如 16 请求/并发 8）时 TTFT P50 会落在"补位请求"上而与 C=1 相同，建议 `--num-requests ≥ 并发×4` 并同时查看 P90/P99；
- **`cfg_comm_audit`**：自动对镜像 Catalog 中的关键通信核（`mori_ep_dispatch`/`combine`/`allreduce_rmsnorm`）执行快速 CFG/Comm-IR/DWARF/launch 溯源审计并写入 `e2e_report.json`。

```bash
# 一键最细粒度 Full-Cycle（自动开启 io_mode=microarch, all_loops, enable_cosim, fabric_topology）
python3 -m orchestrator run \
  --preset full-cycle \
  --profile "$HSIM_PROFILE" \
  --model "$HSIM_MODEL" --gpu "$HSIM_GPU" --parallel "$HSIM_PARALLEL" \
  --concurrencies $HSIM_CONCURRENCIES --isl "$HSIM_ISL" --osl "$HSIM_OSL" --num-requests "$HSIM_NUM_REQS" \
  --mtp-k "$HSIM_MTP_K" --mtp-alpha "$HSIM_MTP_ALPHA" \
  --cache-json runs/kernel_cache_mi300x.json \
  --out-dir runs/e2e_full_cycle

# 若需指定多核并行加速（0=自动按宿主机 CPU 核数调优）：
#   --threads 6 --workers 2

# 若 Stage 1 使用了 tools/dryrun_pack.py，可追加：
#   --dryrun-pack-dir runs/dryrun_dsr1_mi300x

# 查看汇总报告
python3 -m orchestrator inspect runs/e2e_full_cycle/e2e_report.json
```
- **主要输出**（`runs/e2e_full_cycle/`）：
  - `01_framework_bundle.json`：L3 框架配置、HBM 预算、DAG 算子列表与 Launch 几何；
  - `02_serving_report.json`：L4 每个并发点的 TTFT/TPOT/吞吐/抢占/KV 利用率明细；
  - `e2e_report.json` & `e2e_report.md`：4 层汇总报告、分阶段耗时与瓶颈诊断。
- **正确性检查**：确认 `e2e_report.json` 中各层实际执行的 `mode` 均为 `cycle`；若使用 `--dryrun-pack-dir`，确认 L3 bundle 中未报缺失文件；用 `--no-cal` 与 `--with-cal` 对比，观察校准修正幅度是否合理（通常 5%–30%）。

---

### Stage 4 · 单层显微镜与逐层手动拆解（口径对照见下）

> **与 Stage 3（`--preset full-cycle`）的同源说明**：
> - **4a / 4e**：与 Stage 3 共享同一底层（`CycleOracle` / `run_serving_simulation`）；给 4e 传入与 Stage 3 相同的 `--io-mode microarch --io-algo autotune --enable-cosim --fabric-topology --all-loops` 后数值口径完全一致。
> - **4b / 4c / 4d**：是更聚焦的专项“显微镜”（4b/4c 看单个 `.co` 内部 CFG、Comm-IR 与单卡指令 stall 根因；4d 单独做 Scale-Up IO 架构对比与 Perfetto 时间线），不作为整模型服务吞吐的直接替代。

按 **4a → 4b → 4c → 4d → 4e** 顺序执行，每一步直接消费上游产物：

#### 4a · L2 算子套集评估（`--mode cycle --microarch-mode cycle`）
```bash
python3 -m modules.kernel_isa.cli \
  --mode cycle --microarch-mode cycle \
  --gpu "$HSIM_GPU" --suite full --operator-backend auto \
  --profile-json runs/01_framework_bundle.json \
  --cache-json runs/kernel_cache_mi300x.json \
  --out runs/02_l2_cycle.json --analyze --report-md runs/02_l2_cycle.md
```
- **检查点**：关键算子 `match_tier == "exact_co"`；核对 `cycles`、`wall_us`、`stalls` 与缓存命中状态。

#### 4b · L2 单核 CFG + Comm-IR + L1 仿真（上游自动推导 `loop_iters`/`ctas`/`waves_per_cta`）
`cfg_inspector` 自动从 **`--from-bundle`、`HSIM_IMAGE_CATALOG_DIR`（`image_catalog.json` / `tuning_configs`）与 AMDHSA ELF 元数据**获取 `loop_iters`、`ctas`、`waves_per_cta`；手动参数仍保留且优先级最高：
```bash
python3 -m modules.kernel_isa.src.cfg_inspector \
  --co "$HSIM_IMAGE_CATALOG_DIR/co/mori_ep_intranode_combine_gfx942_jit.co" \
  --kernel-filter EpCombineIntraNodeKernel_bf16_p2p \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --arch "$HSIM_GPU" --fidelity cycle --run-l1-sim \
  --out-dir runs/cfg_mori_comb_p2p --json > runs/cfg_mori_comb_p2p.json

# 手动覆盖示例（优先级最高，会覆盖上游自动推导值）：
#   --loop-iters 7 --ctas 32 --waves-per-cta 8
```
- **输出**：`runs/cfg_mori_comb_p2p/cfg_graph.json`、`runs/cfg_mori_comb_p2p/cfg_trace.htr`（**直接喂给 4c**）与 `runs/cfg_mori_comb_p2p.json`。
- **检查点**：
  - `metadata.launch_resolution`：核对 `loop_iters`、`ctas`、`waves_per_cta` 的取值及来源（`image_mori_tuning_json` / `l3_bundle_launch_geometry` / `upstream_mori_hidden_chunks` / `manual_cli`）；
  - `metadata.has_dwarf` 与 `comm_ir.provenance`（`dwarf_inline` + `confidence="high"` 最可靠；`isa_pattern` 仅启发式）；
  - **`comm_ir.validation.unresolved_count` 应为 `0`**（非 0 说明存在无法归属 local/peer 的全局访存）；
  - `comm_ir.validation.lds_kib` 核对真实 ELF（如 FlyDSL standalone intranode 为 `0.0 / 0.06 KiB`，不要误成 `154.0`）；
  - `metadata.loop_diagnostics.nested_aux_capped_loops`：大核（如 579 BB 的 MORI Combine）确认嵌套回边已封顶 `×1`（耗时应 <1s）。
- **约束提示**：`--fidelity cycle` 或 `waves_per_cta > 8` 时，`cfg_inspector` 会自动将 `mi300x`/`mi355x`/`mi350x` 映射为 `-hf`（`waves_per_cu=32`）并透传 `--nuna-iods / --nuna-port-hash 1 / --nuna-nps 1 / --remote-lat-stats 1`，可原样跑 `10`/`16` waves；若改用 `--fidelity fast`（`waves_per_cu=8`），自动解析出的 `waves_per_cta > 8` 会封顶到 `8`（标注 `waves_capped_for_fast_mode=true`）。

#### 4c · L1 C++ 微架构引擎直接运行（直接消费 4b 的 `cfg_trace.htr`）
```bash
# 1. cycle 模式 + NUNA 4-IOD + 远端延迟 P50/P99/Max + SDMA 4 阶段
./modules/microarch/heterosim_cpu \
  --backend cpu --arch "$HSIM_GPU" --fidelity cycle --threads 4 \
  --trace runs/cfg_mori_comb_p2p/cfg_trace.htr \
  --nuna-iods 4 --nuna-port-hash 1 --nuna-nps 1 \
  --remote-lat-stats 1 \
  --sdma-engines 16 --sdma-ctrl-cyc 300 --sdma-doorbell 1800 --sdma-tlb-cyc 450 --sdma-signal-cyc 900

# 2. 极限自检与消融
./modules/microarch/heterosim_cpu --backend cpu --arch "$HSIM_GPU" --fidelity cycle --trace runs/cfg_mori_comb_p2p/cfg_trace.htr --zero-io-limit 1
./modules/microarch/heterosim_cpu --backend cpu --arch "$HSIM_GPU" --fidelity cycle --trace runs/cfg_mori_comb_p2p/cfg_trace.htr --force-peer-local 1
```
- **检查点**：
  - 基础指标：`cycles`、`wall_us`、`insts`、`ctas`、`ipc`、`dvfs_freq_ghz`、`power_w`；
  - 缓存与访存：`l1_hit/miss`、`l2_hit/wb`、`hbm`、`remote`、`sqc_hit_pct`、`sl1_hit_pct`、`utcl1/utcl2_hit_pct`、`rf_rd/wb_bank_conflicts`；
  - 停顿分布（`stalls`）：`vmcnt`、`lgkm`、`barrier`、`mshr`、`vmemq`、`dep`、`pipe`；
  - IO 遥测：`remote_lat` P50/P99/Max 与 `dispersion`、fabric queue / ECN / PFC / QoS VC0/VC1 队列延迟。
  - **注意**：`--no-cal` 用于纯架构理论值对比；平时评估应保持默认加载 `modules/microarch/config/calibration.json`。

#### 4d · L2-IO / Scale-Up IO 协同仿真（消费 Stage 1 bundle + `HSIM_BATCH_TOKENS`）
`io_modeling_studio.py` 现在支持 `--from-bundle` 与 `--batch-tokens` 直接继承 `hardware_id`、`num_ranks`、`hidden_dim`、`num_experts`、`top_k`、`dtype` 和 `tokens_per_rank`（`--config-json` 中的字段优先级更高，用于覆盖研究参数如热点倾斜/哈希策略）：
```bash
# 仅放研究旋钮即可（模型/硬件/ranks/hidden_dim/tokens_per_rank 均从上游继承）
cat > runs/io_study_overrides.json << 'EOF'
{
  "kernel_path": "mori_ep_staged",
  "phase": "decode",
  "transport": "lsa",
  "routing_dist": "hot_experts",
  "eplb_enabled": false,
  "address_port_hash": "nuna_locality_aware",
  "cu_placement": "xcd_striped"
}
EOF

# 1. 真实 C++ heterosim_cpu 微架构级协同仿真（sim_scale 默认 full）
python3 -m modules.kernel_isa.src.io_modeling_studio \
  --action run --engine microarch \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --config-json runs/io_study_overrides.json > runs/io_microarch.json

# 2. 必跑 4 项自检（零延迟极限 / peer->local 消融 / VA 敏感性 / Shadow Sync 死锁审计）
python3 -m modules.kernel_isa.src.io_modeling_studio \
  --action verify --engine microarch \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --config-json runs/io_study_overrides.json

# 3. 导出 Perfetto Chrome Trace
python3 -m modules.kernel_isa.src.io_modeling_studio \
  --action perfetto --engine microarch \
  --from-bundle runs/01_framework_bundle.json \
  --batch-tokens "$HSIM_BATCH_TOKENS" \
  --config-json runs/io_study_overrides.json > runs/io_perfetto.json
```
- **检查点**：`verify` 4 项全部 `pass`：
  1. `zero_lat_inf_bw`：`total_us` 严格收敛到 `compute_active_us`（`Δ < 0.05 µs`）；
  2. `ablation_peer_to_local`：peer 改为 local 后耗时必须下降（`Δ >= 0`）；
  3. `address_sensitivity`：结构化 vs 随机 VA 引起 MALL / IOD 哈希变化方向合理；
  4. `wait_sync_audit`：`wait_match_rate_pct == 100.0`、`deadlock_detected == false`、`livelock_detected == false`。
- 重点看 6 路 stall 拆分：`compute_active`、`wait_vmcnt`、`wait_release_ack`、`wait_flag_spin`、`wait_credit`、`wait_hbm`、`wait_inter_iod`、`kernel_launch`，以及 `overlap_ratio_pct`、`exposed_comm_us`。

#### 4e · L4 服务级 DES 闭环验证（回到 L4 校验 Stage 0 的 SLA 目标）
```bash
python3 -m modules.serving.cli \
  --bundle runs/01_framework_bundle.json \
  --mode cycle --oracle-mode cycle --microarch-mode cycle \
  --io-mode microarch --io-algo autotune --enable-cosim --fabric-topology --all-loops \
  --concurrencies $HSIM_CONCURRENCIES --isl "$HSIM_ISL" --osl "$HSIM_OSL" --num-requests "$HSIM_NUM_REQS" \
  --mtp-k "$HSIM_MTP_K" --mtp-alpha "$HSIM_MTP_ALPHA" --prefix-hit-rate 0.0 \
  --workload-mode closed-loop --seed 42 \
  --out runs/03_serving_cycle.json --analyze --report-md runs/03_serving_report.md
```
- **核心指标与闭环判断**：
  - 延迟指标：`TTFT` (mean / p50 / p99 ms)、`TPOT` / `ITL` (mean / p99 ms)、`Interactivity` (`1000 / TPOT` tok/s/user)；
  - 吞吐指标：`Output Throughput`、`Total Throughput` (tok/s & tok/s/GPU)；
  - 稳定性信号：KV Cache 峰值利用率（接近 95–100% 时关注 `preemptions` / `retract_batch` / `recompute_lifo` 导致的 TPOT 尖峰）；
  - 并发单调性：闭环下随着并发上升，吞吐通常先升后平、TTFT/TPOT 单调上升；若不满足 Stage 0 的 SLA 目标，回到 Stage 0 调整 `HSIM_PARALLEL`（如 `tp8` ↔ `ep8` ↔ `dp2_tp4_ep8`）或 PD 分离后重跑。

---

## 3. 额外功能与专项模式（Fast 模式 / 单层独立仿真 / 对比 / 标定 / 回归）

### 3.1 Fast 模式、混合预设与 A/B 对比
- **内置 Preset**：
  - `full-fast`：4 层全分析/稳态（最快，1–2s，看趋势）
  - `fast-des`：L3/L2 `fast` + L4 `cycle`（DES 连续批处理，平衡速度与调度精度）
  - `hybrid-co`：L2 `cycle`（真实 `.co`）+ L1 `fast` + L4 `cycle`（推荐日常高精度折中）
  - `hybrid-co-fast-serving`：L2 `cycle` + L4 `fast`（稳态吞吐扫参）
  - `deep-cycle`：L3/L2/L1/L4 全 `cycle` + `io_mode=microarch`（8 卡 `fast`）+ `all_loops` + `enable_cosim` + `fabric_topology`（可选 `--with-microscope` 旁路观察）
  - `full-cycle`：最高机理精度主线，在 `deep-cycle` 基础上强制开启 `strict_layer_trace`（4b/4c/4d 闭环反写 L4、8 卡 `cycle` 真全互连 mesh、更细量化网格与精确循环上限）与 Stage 3.5 Microscope

```bash
# 1. 混合预设（hybrid-co，DeepSeek-R1, 8x MI300X, EP8）
python3 -m orchestrator run \
  --preset hybrid-co \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --gpu mi300x --parallel ep8 \
  --concurrencies 1 8 32 64 --isl 1024 --osl 512 --num-requests 64 \
  --io-mode packet --enable-cosim --fabric-topology \
  --out-dir runs/orch_dsr1_mi300x

# 2. 对比两种模式组合（如 L2 fast vs cycle）
python3 -m orchestrator compare \
  --profile modules/framework_graph/assets/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --modes-a kernel_isa=fast,serving=cycle --label-a analytic \
  --modes-b kernel_isa=cycle,serving=cycle --label-b real_co \
  --concurrencies 8 32 --isl 1024 --osl 256 --num-requests 32 \
  --out-dir runs/orch_cmp

# 3. 单层 L2 / L4 模式对比（fast vs cycle）
python3 -m modules.kernel_isa.cli \
  --gpu mi300x --suite full --operator-backend auto \
  --cache-json runs/kernel_cache_mi300x.json \
  --compare-modes --out runs/l2_ops.json --report-md runs/l2_ops.md

python3 -m modules.serving.cli \
  --bundle runs/01_framework_bundle.json \
  --oracle-mode fast \
  --concurrencies 1 8 32 64 128 --isl 1024 --osl 512 --num-requests 128 \
  --mtp-k 2 --mtp-alpha 0.72 --prefix-hit-rate 0.0 \
  --workload-mode closed-loop --seed 42 \
  --compare-modes --out runs/l4_serving.json --analyze --report-md runs/l4_report.md
```

### 3.2 独立镜像提取、单层工具与专项实验

#### 脱离 bundle 直接提取镜像 / 可选增量回填（`model-bind`）
```bash
# 直接传参（支持 ep8 / tp8 / dp2_tp4_ep8 / tp8_pp2 或细分 --tp-size/--dp-size/--ep-size/--pp-size）
python3 tools/hsim_image_ingest.py image-ingest \
  --image "$HSIM_IMAGE" --arch gfx942 --model llama-3.3-70b --parallel tp8 \
  --pack-mode curated --out runs/llama70b_tp8_catalog.tar.gz

# 直接粘贴 SGLang / vLLM 启动命令解析 TP/DP/EP/PP
python3 tools/hsim_image_ingest.py image-ingest \
  --image "$HSIM_IMAGE" --arch gfx942 \
  --launch-cmd "python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention"

# 可选增量补全（仅在最初未传 --model/--from-bundle 或切换新模型后仍发现个别缺失角色时使用）
python3 tools/hsim_image_ingest.py model-bind \
  --image "$HSIM_IMAGE" --arch gfx942 --model deepseek-r1-671b \
  --missing-json runs/missing_kernels.json --out runs/backfill_pack.tar.gz
python3 tools/safe_catalog_unpack.py \
  --input runs/backfill_pack.tar.gz --orig-name backfill_pack.tar.gz \
  --catalogs-root runs/image_catalogs --merge-catalog-id <catalog_id>
```

#### L3 / L2 / IO / L1 / L4 专项工具集
```bash
# L3: 离线从 Docker 镜像解析启动命令（不要直接覆盖 assets/profiles/）
python3 -m modules.framework_graph.cli \
  --from-docker "$HSIM_IMAGE" \
  --launch-cmd "SGLANG_MORI_DISPATCH_DTYPE=fp8 python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1 --tp-size 8 --ep-size 8 --moe-a2a-backend mori" \
  --out runs/l3_from_docker.json --analyze

# L3: 审计全部内置 Profile 的 CLI/Env 往返解析闭环
python3 -m modules.framework_graph.cli --audit-profiles

# L2: 查询支持的算子与后端（atom/aiter/mori/rccl/hip/tilelang/hipblaslt/flash_attn_rocm/triton_amd/pytorch）
python3 -m modules.kernel_isa.cli --list-operators
python3 -m modules.kernel_isa.cli --list-backends

# L2: 将 .co / .s / rocprofv3 ATT 转为独立 .htr trace（不跑 CFG 报告）
python3 -m modules.kernel_isa.src.isa_extractor \
  --from-co "$HSIM_IMAGE_CATALOG_DIR/co/flydsl_ep_intranode_dispatch_bf16_gfx942_jit.co" \
  --cfg --loop-iters 7 --ctas 96 --waves 8 --htr-peer-attr \
  --out runs/flydsl_disp.htr

# L2b: 集合通信算法自动选型 + C++ packet 级评估（如 8x MI355X 16MB AllReduce）
python3 -m modules.kernel_isa.io_cli \
  --arch mi355x --gpus 8 --collective allreduce --bytes 16M \
  --algo autotune --objective latency --autotune-fidelity shortlist_packet \
  --fidelity packet --backend cpp --dcqcn --compute-us 120 --json

# L2b: IO analytic 模式 / verify / ASTRA-sim 3.0 导出 / M0+M5+M6 验证与 DSE 矩阵
python3 -m modules.kernel_isa.src.io_modeling_studio --action run --engine analytic --from-bundle runs/01_framework_bundle.json --config-json runs/io_study_overrides.json > runs/io_analytic.json
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine analytic --from-bundle runs/01_framework_bundle.json --config-json runs/io_study_overrides.json
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine analytic --from-bundle runs/01_framework_bundle.json --config-json runs/io_study_overrides.json > runs/io_astrasim3.json
python3 tools/io_suite.py validate
python3 tools/io_suite.py dse

# L1: 内置合成基准（stream / chase / tlb / lds / io / xgmi）& Python fabric 封装
./modules/microarch/heterosim_cpu --backend cpu --arch mi300x --fidelity cycle --bench xgmi
python3 -m modules.microarch.python.cli \
  --arch mi355x --trace runs/flydsl_disp.htr \
  --fabric-topology-arch mi355x --fabric-topology-gpus 8 --fabric-gpus-per-node 8 \
  --htr-memio-out runs/htr_memio.json \
  --compare-modes --analyze --out runs/l1_metrics.json --report-md runs/l1_report.md

# L4: PD 分离模式（Prefill 池 + Decode 池）
python3 -m orchestrator run \
  --preset fast-des --model deepseek-r1 --gpu mi355x \
  --deployment-mode pd_disaggregated \
  --prefill-instances 4 --decode-instances 5 \
  --prefill-parallel ep8 --decode-parallel ep8 \
  --kv-transfer-mode layer_pipelined \
  --out-dir runs/orch_pd_mi355x

# L4: Open-loop 到达率压测（Poisson QPS）
python3 -m modules.serving.cli \
  --bundle runs/01_framework_bundle.json --mode cycle --oracle-mode fast \
  --workload-mode open-loop --qps 4.5 --isl 4096 --osl 512 --num-requests 120 \
  --out runs/l4_openloop.json

# L4: 兼容独立 CLI（DeepSeek-R1 端到端 & serving_des）
python3 tools/deepseek_r1_e2e_sim.py \
  --model deepseek-r1 --gpu mi300x --parallel ep8 --fidelity fast \
  --workload-dist inferencex --concurrencies 1 8 32 64 --isl 1024 --osl 1024 \
  --out-json runs/dsr1_e2e.json
```

### 3.3 硬件标定、8 轴对齐验证与回归测试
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
| **L2** | `launch_resolution` | `loop_iters`/`ctas`/`waves_per_cta` 实际来源 | 来自上游调优表 / L3 bundle / ELF | 全部是 `default`：检查是否漏传 `--from-bundle` 或未设 `HSIM_IMAGE_CATALOG_DIR` |
| **L2** | `comm_ir.validation.unresolved_count` | 未归属 local/peer 的全局访存数 | **`0`** | `>0`：缺 DWARF（`-g`）或使用了未知 SRD 寻址模式 |
| **L2** | `loop_diagnostics.nested_aux_capped_loops` | 被封顶防止 `2^d` 爆炸的嵌套回边数 | 大核（>200 BB）>0 且耗时 <2s | 若为 0 且卡死 >30s：回边判定或前向环异常 |
| **L2** | `match_tier` (`KernelStore`) | `.co` 二进制匹配精度 | `exact_co`（至少关键算子） | `index_only` / `missing_co`：未设置 `HSIM_IMAGE_CATALOG_DIR`，或提取时未传 `--from-bundle`/`--model` |
| **L1** | `stalls.vmcnt` / `stalls.barrier` / `stalls.mshr` | 访存等待 / 同步等待 / MSHR 队列满 | 通信核以 `vmcnt` + `barrier` 为主；计算核以 `pipe`/`dep` 为主 | `barrier` 畸高：静态循环展开失衡或 `nop2p` 多阶段同步 |
| **L1** | `ipc` / `l2_hit` / `hbm` | 指令吞吐与片上缓存命中 | 符合算子特征（copy/comm IPC 低、GEMM 高） | `l1_hit==0` 且 `mshr` 极高：检查 trace 地址步长或 cache modifier (`nt`/`sc1`) |
| **IO** | `exposed_comm_us` / `overlap_ratio_pct` | 暴露在关键路径的通信与重叠率 | 大 batch prefill 重叠率 60%–85% | `overlap=0%`：检查是否误关 `--no-multi-stream-overlap` 或走了串行模式 |
| **IO** | `wait_flag_spin` / `wait_release_ack` | 自旋等待与写回释放栅栏开销 | 热点倾斜越高 `wait_flag_spin` 越大；write-through 显著降低 `wait_release_ack` | `deadlock_detected=true` 或 `wait_match_rate_pct < 100%` |
| **IO** | `remote_lat` P50/P99/Max & `dispersion` | 跨卡/跨 IOD 尾延迟离散度 | MI300X 4-IOD 离散度 > MI355X 2-IOD > Switch | 极端 P99 尖峰：hot_experts 未开 EPLB 或低位哈希撞同一 IOD |
| **L4** | `TTFT` / `TPOT` / `Interactivity` / `Tot tok/s` | 真实推理服务 SLA 与吞吐 | 随并发单调变大后吞吐饱和 | 与实测差 >25%：见 §5 偏差分析逐层排查 |

---

## 5. 与真实硬件运行的偏差来源与调参清单

**基本原则：在未导入目标集群真实 B1–B7 与 `calibration.json` 之前，所有仿真结果仅代表 `uncalibrated_estimate`（用于相对加速比、瓶颈排序与方案方向性验证），不能直接承诺真机绝对微秒精度。**

| 偏差来源 | 具体表现 | 影响层 | 排查 / 调整文件 |
|---|---|---|---|
| **1. `fast` (analytic) vs `cycle` (真实 `.co`)** | `fast` 模式用 roofline/解析公式估算，往往忽略指令发射、waitcnt 排水与 VGPR occupancy 限制，绝对延迟常偏乐观 | L2 / L4 | 精度对比务必走主线 `--preset full-cycle` / `--kernel-mode cycle`；缓存检查 `runs/kernel_cache_*.json` |
| **2. 静态 CFG `loop_iters` 与分支概率** | 静态 `.co` 没有真实运行时的 `token_num` / `hidden_dim` 分支结果，默认 `branch_prob=0.25`，嵌套回边已封顶 `×1`；**不能把 L1 `wall_us` 直接等价为真机 kernel 耗时** | L1 / L2 | 依据 `launch_resolution` 核对或手动 `--loop-iters` 覆盖；动态分支需喂 `--rocprofv3` ATT `code.json` 或 `--addr-trace` |
| **3. 单卡 L1 vs 多卡真实 xGMI 互联** | `cfg_inspector --run-l1-sim` 默认 `gpus=1`，**不包含跨卡 xGMI RTT、链路争用与远程原子排队** | L1 | 评估多卡通信必须走 `io_modeling_studio --engine microarch` 或 `heterosim_cpu --fabric-topology` |
| **4. `fast` 模式 `waves_per_cu=8` vs `cycle`/`-hf` 模式 `32`** | `heterosim_cpu` 在 `-hf` / `cycle` 模式下单 CU 槽位为 `32`（`cfg_inspector` 与 `microscope.py` 在 `cycle` 模式或 `waves_per_cta > 8` 时会自动映射至 `-hf`）；仅 `fast` 模式限制为 `8` | L1 | 高 wave 通信核（`wpb=10/16`）请优先使用主线 `--fidelity cycle` |
| **5. 未校准的 IO / NUNA / SDMA 参数** | 默认 `hop_cyc=60`、`sdma_doorbell=1800`、`base_fabric_rtt_us` 为公开资料与文献初值，不同 BIOS/固件/驱动版本会有差异 | IO | 用 `tools/calibrate_io.py` 导入目标机 B1–B7 实测生成 `calibration_io.json`；配置位于 `modules/microarch/config/calibration_io.json` |
| **6. Host / HIP Graph / 调度开销** | `full_decode_only` / `piecewise` 分桶填充与 Python CPU 发射间隙在低 batch decode 时占比极高（20–40%） | L4 | 检查 `modules/framework_graph/src/adapter.py` 中 `FRAMEWORK_PROFILES` 的 `host_prep_base_us`、`host_prep_per_seq_us`、`host_hip_graph_us_per_kernel`、`host_eager_us_per_kernel`；可传 `--rocprofv3-cal` 校准 |
| **7. MoE 路由倾斜与 EPLB 假设** | 实测流量常有 4 个热点专家吃 60–80% token；误用 `uniform` 会大幅低估 incast 尾延迟和 MegaMoE 融合收益 | IO / L4 | 在 `IoStudyConfig` 显式设 `routing_dist="hot_experts"` 或 `"zipf"` 与 `eplb_enabled` |
| **8. 特定实现口径与跨代调优表混用** | 例：FlyDSL `combine_bf16_fp8bw` 强制 `skip_stage1=True`（Stage 1 融在 GEMM2 epilogue），不可与独立完整版 MORI combine 直接比指令数；FlyDSL 调优表目前仅含 `gfx950` 而无 `gfx942` 实测值 | L2 / IO | 做 A/B 对比前先确认两边阶段边界与调优表 `gpu_arch` 一致 |
| **9. 校准 JSON 静默偏置或 ground-truth 混入** | 调试新镜像时若不传 `include_io_ground_truth=False`，`load_host_launch_specs` 会合并仓内旧镜像快照 | 全层 | 验证新镜像先用 `include_io_ground_truth=False` 和 `--no-cal` 对照基线 |

**偏差排查固定顺序（切忌直接改端到端总系数）**：
1. 先跑 `io_modeling_studio --action verify` + `orchestrator benchmark --axes 0` 确认物理自检与配置解析零错误；
2. 确认用的是主线真实 `.co` (`kernel_mode=cycle`) 且 `match_tier=exact_co`、`unresolved_count=0`；
3. 核对 Launch 几何（`ctas`/`warps`/`loop_iters`/`split_k`/`block_m`）的 `source` 是否来自上游真实调优表 / bundle；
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
| `src/hsim_core.h`, `src/hsim_model.h`, `src/hsim_trace.h`, `src/hsim_arch.h` | 指令发射、Scoreboard、Cache/MALL、`BR_LOOP`、`OP_BARRIER`、NUNA/SDMA/Fabric 及 `waves_per_cu` 设定 |
| `config/calibration.json`, `config/calibration_io.json` | 经验校准系数与 IO B1–B7 标定参数 |
| `python/cli.py`, `python/runner.py` | Python CLI 入口与进程调度封装 |
| `python/fabric_topology.py`, `python/htr_memio_bridge.py` | 由 `SystemTopology` 生成 `--fabric-topology` 路由 JSON 与 `.htr` 一致性/原子操作分析桥接 |

### 6.3 Layer 2 算子、CFG、Comm-IR 与 Scale-Up IO（`modules/kernel_isa/`）
| 文件 | 职责与调整场景 |
|---|---|
| `cli.py`, `src/operator_engine.py`, `src/cycle_oracle.py`, `src/fast_oracle.py` | 算子套集评估、`cycle` / `fast` 预测与缓存 |
| `src/kernel_store.py` | `KernelStore`、`infer_kernel_metadata`、`select_kernel`、`load_host_launch_specs`、`lookup_*`（改选核优先级或调优查找规则改这里） |
| `src/isa_extractor.py` | AMDGPU `.co` / `.s` / `rocprofv3` 解析并输出 `.htr` |
| `src/cfg_inspector.py` | 基本块 CFG 构建、上游 `loop_iters`/`ctas`/`waves_per_cta` 自动解析（`_resolve_upstream_launch_params`）、嵌套回边封顶与 L1 仿真 |
| `src/comm_ir.py`, `src/hsaco_meta.py` | Comm-IR 原语标注（`put`/`put_signal`/`get`/`wait_until`/`fence`/`quiet`）、`lds_kib` 与 `NT_AMDGPU_METADATA` 解析 |
| `io_cli.py`, `src/io_oracle_mixin.py` | 集合通信算法选型（autotune/ring/tree/oneshot/twoshot/sharp） |
| `src/io_modeling_studio.py`, `src/comm_htr_builder.py` | S4–S7 Scale-Up IO 协同仿真、上游 `--from-bundle`/`--batch-tokens` 继承（`seed_io_config_from_bundle`）、4 项自检、Perfetto 导出、`HARDWARE_PROFILES` |
| `src/io_image_extractor.py`, `config/io_image_ground_truth.json`, `config/io_validation_and_dse.json` | 静态镜像 ground-truth 读取、FlyDSL 调优表查表与验证报告数据 |
| `src/io_calibration_interfaces.py`, `src/gpu_registry.py`, `assets/kernel_manifest.json` | ASTRA-sim 3.0 导出、内置 GPU 规格与 50 个基准 AITER `.co` 清单 |

### 6.4 Layer 3 框架提取与计算图（`modules/framework_graph/`）
| 文件 | 职责与调整场景 |
|---|---|
| `cli.py`, `src/pipeline.py` | L3 提取与分析 CLI 主流程 |
| `src/image_extractor.py` | CLI / 环境变量解析（QuickReduce、MLA fusion、HIP Graph 等） |
| `src/adapter.py` | `BUILTIN_MODELS`、`load_hf_config`、`FRAMEWORK_PROFILES` 与 `compute_model_hbm_budget()`（权重/KV/DSA 显存切分） |
| `src/dryrun_tracer.py` | L3 DAG 计算图生成与 `compute_l3_launch_geometry()` / `resolve_l3_launch_geometry_for_batch()` |
| `src/kernel_registry_probe.py`, `src/sglang_exec_probe.py` | CPU-only 注册表与 SGLang+DeepSeek AST 执行路径探针 |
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
| `tools/dryrun_pack.py` | 离线生成 L1–L4 dry-run 探测包（含 `deepseek_exec_info.json` 与 `gaps` 清单） |
| `tools/io_suite.py` | M0 + M5/M6 10 项 C++ 验证 + DSE 矩阵统一入口 |
| `tools/calibrate_io.py` | B1–B7 微基准导入、VA 拟合、ATT 解析与 `calibration_io.json` 生成 |
| `tools/alignment_benchmark_suite.py` | `alignment_suite.py` 兼容入口 |
| `tools/deepseek_r1_e2e_sim.py`, `tools/serving_des.py` | 独立 E2E / DES 兼容入口 |
