# 总体调度框架（`orchestrator`）使用文档

## 1. 核心能力

`orchestrator` 位于 4 个独立技术栈模块之上，负责：
1. 按契约依次调度 **Layer 3 (`framework_graph`) → Layer 2 (`kernel_isa`) + Layer 1 (`microarch`) → Layer 4 (`serving`)**，输出统一端到端报告（`e2e_report.json` + `e2e_report.md`）并持久化每层中间产物；
2. 支持**对单个模块独立设置 `cycle` 或 `fast` 运行模式**（CLI 参数、逗号字符串、`--preset` 预设或 JSON 配置文件）；
3. 支持任意两种模式组合的**自动跨模式对比（`compare`）**与 **8 轴全维度对齐回归（`benchmark`，含 Axis 0 启动解析审计 + Axis 1–5 物理对齐 + Axis 6–7 盲测验证）**。

---

## 2. 单模块运行模式组合矩阵

| 预设名 (`--preset`) | `framework_graph` | `kernel_isa` | `microarch` | `serving` | 典型耗时与适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `full-fast` | `fast` | `fast` | `fast` | `fast` | **< 10 ms**；大规模并发/模型/硬件超参扫描 |
| `fast-des` | `fast` | `fast` | `fast` | `cycle` | **~0.2–2 s**；验证调度策略、KV 抢占、P99 尾延迟与 8 轴趋势回归 |
| `hybrid-co-fast-serving` | `fast` | `cycle` | `fast` | `fast` | **数秒~十余秒**；用真实 `.co` 指令级仿真单步延迟 + 稳态快速外推 |
| `hybrid-co` | `fast` | `cycle` | `fast` | `cycle` | **分钟级**；真实 `.co` + 标定微架构 + 完整 DES，高精度对齐常用组合 |
| `deep-cycle` | `cycle` | `cycle` | `cycle` | `cycle` | 全栈 `cycle` + `io_mode=microarch`（8 卡 `fast`）+ `all_loops` + `enable_cosim` + `fabric_topology`；**不开启** Stage 3.5 Microscope 与 Stage 4e 跨层锁步（可按需加 `--with-microscope` 旁路观察） |
| `full-cycle` | `cycle` | `cycle` | `cycle` | `cycle` | **默认最高机理保真度主线**；在 `deep-cycle` 基础上默认开启 `strict_layer_trace`（4b/4c/4d 闭环、8 卡 `cycle` 全互连 mesh、NUNA/SDMA、精确循环与细网格）、Stage 3.5 Microscope 与 **Stage 4e 跨层连续真实 `.co` 锁步**（`lockstep_layer=true`, `lockstep_scope="both"`, `lockstep_layers="representative"`）；保持 `no_cal=false`（开启硬件机理级校准）与 `enable_pytorch_dryrun=false`（仅在提供真实镜像探测包 `--dryrun-pack-dir` 时生效）。如需关闭 Stage 4e 可传 `--no-lockstep-layer` 或改用 `--preset deep-cycle`（与 `orchestrator/configs/full_cycle.json` 对齐） |
| `lockstep-layer` | `cycle` | `cycle` | `cycle` | `cycle` | `full-cycle` 的向后兼容别名（同样开启 Stage 4e `decode+prefill` 跨层锁步） |

> 除预设外，可通过 `--framework-mode`、`--kernel-mode`、`--microarch-mode`、`--serving-mode` 或 `--modes k=v,...` 任意覆盖单个模块的模式。注意：当 `kernel_isa=fast` 时，Layer 1 (`microarch`) 会被自动旁路（`bypassed`）。在低内存宿主机（如 4 GB RAM）运行 `full-cycle` 时建议传 `--workers 1 --threads 2` 或设置 `HETEROSIM_MEM_BUDGET_GB=1.5` 以避免峰值内存溢出。

---

## 3. 常用命令示例

### 3.1 端到端运行（按单模块指定模式）

```bash
# 方式 A：单模块 CLI 参数精细控制
python3 -m orchestrator run \
  --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b \
  --gpu mi300x --parallel ep8 \
  --framework-mode cycle \
  --kernel-mode fast \
  --microarch-mode fast \
  --serving-mode cycle \
  --concurrencies 9 17 28 \
  --isl 8192 --osl 1024 \
  --mtp-k 1 --mtp-alpha 0.80 \
  --out-dir runs/mi300x_mixed

# 方式 B：逗号覆写字符串
python3 -m orchestrator run \
  --preset fast-des \
  --modes kernel_isa=cycle,microarch=fast,serving=fast \
  --concurrencies 9 \
  --out-dir runs/mi300x_co_fast_serving

# 方式 C：加载 JSON 配置文件并覆写单个模块模式（及标定开关）
python3 -m orchestrator run \
  --config orchestrator/configs/full_fast.json \
  --serving-mode cycle \
  --with-cal \
  --out-dir runs/from_json
```

> **默认值差异提示**：CLI 默认 `WorkloadSpec.mtp_k=0`（关闭投机解码），而 `orchestrator/configs/*.json` 为对齐 InferenceX DeepSeek-R1 实测默认配置了 `"mtp_k": 1`。使用 `--preset` 与 `--config` 对比时请显式对齐 `--mtp-k`、`--warmup-reqs` 与 `--workload-dist`。

每次带 `--out-dir` 运行会输出以下可独立审查与复用的产物：
- `01_framework_bundle.json`（Layer 3 标准输出契约）
- `02_serving_report.json`（Layer 4 标准输出契约）
- `e2e_report.json`（端到端汇总报告；其中 `stage_timings_s["serving"]` 包含 Stage 3 回调 Layer 2/1 Oracle 的耗时）
- `e2e_report.md`（含四层模式、阶段耗时、HBM 预算、L2-IO/Co-Sim 与 Microscope 指标的可读报告）
- `microscope/microscope_report.json`（当开启 `--preset full-cycle` 或 `--with-microscope` 时，在单点 `run` 与批量 `run_matrix` 下均输出 4b CFG、4c L1 消融、4d Scale-Up IO 与 Perfetto 时间线）

### 3.2 跨模式对比（`compare`）

```bash
python3 -m orchestrator compare \
  --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --concurrencies 9 17 28 \
  --modes-a framework_graph=fast,kernel_isa=fast,microarch=fast,serving=cycle \
  --modes-b framework_graph=fast,kernel_isa=fast,microarch=fast,serving=fast \
  --label-a DES-cycle --label-b SteadyState-fast \
  --out-dir runs/compare_serving
```

### 3.3 8 轴全维度对齐基准（`benchmark`，Axis 0–7）

```bash
# 快速对齐（kernel=fast + serving=cycle）
python3 -m orchestrator benchmark \
  --kernel-mode fast --serving-mode cycle \
  --out-dir runs/align_fast_des

# 极速对齐（kernel=fast + serving=fast）
python3 -m orchestrator benchmark \
  --kernel-mode fast --serving-mode fast \
  --out-dir runs/align_full_fast

# 真实 .co 高精度对齐（kernel=cycle + microarch=fast + serving=cycle）
python3 -m orchestrator benchmark \
  --kernel-mode cycle --microarch-mode fast --serving-mode cycle \
  --cache-json /tmp/hsim_align_cache.json \
  --out-dir runs/align_real_co
```

### 3.4 查看已保存的端到端报告（`inspect`）

```bash
python3 -m orchestrator inspect runs/mi300x_mixed/e2e_report.json
```

---

## 4. 一键全栈验收测试

```bash
# 运行微架构不变量 & Golden 回归 + 全部 4 个模块独立测试 + 总体调度框架测试 + 分层覆盖测试（test-layers）
# 提示：--threads/--workers 默认 0 表示由资源规划器按主机 CPU/RAM 自动选择；
# 对齐基准默认跑全部 8 轴（Axis 0–7），使用真实实测口径（Axis 2 为 C=128/96K-32K 与 8K-1K）；
# 若仅做快速烟雾检查可在 `orchestrator benchmark` 或 `alignment_suite.py` 加 --fast-axis2（结果标记 SMOKE，不参与精度 PASS）。
make test-all
```

---

## 5. 离线 Docker 镜像提取与 KernelStore 联调使用方法

为避免仿真启动时阻塞等待 Docker 或临时 JIT 编译，镜像资产提取与在线仿真采用 **三层解耦架构（Tier-1 离线入库 → 在线零阻塞仿真 → Tier-2 按需增量回填）**，并通过浏览器界面直接下载脚本、上传资产包完成交互。

### 5.1 核心原理：离线提取什么“Shape”？仿真时怎么用？

| 阶段 | 处理对象 | 确定的维度 / 规格 | 说明 |
| :--- | :--- | :--- | :--- |
| **Tier-1 离线提取** (`image-ingest`) | Docker 镜像本身（**与具体模型和 batch 无关**） | **Kernel 能力/Tile 规格**：`tile_m × tile_n × tile_k`、`splitK`、`head_dim`、`q_seqlen`（1 或 4）、`gqa_ratio`、精度（`fp8`/`bf16`/`fp4`/`int4`）、架构（`gfx942`/`gfx950`） | AITER / hipBLASLt 预编译 `.co` 是通用化模板内核，离线阶段只需建立“核能力目录 + 代表 `.co` 库”，不依赖运行时的 batch size。 |
| **仿真期 L3 + L4 推导** | 模型结构 + 并行切分 + 并发工作负载 | **静态维度**（L3）：`N`、`K`、`head_dim`、本地专家数（由 `model_spec` + TP/DP/EP 精确给出）<br>**动态维度**（L4）：`M`（如 Decode `B_rank × (1 + mtp_k)`、Prefill `chunk_size`）与 KV 长度 | 运行时真实的算子输入 Shape 由 L3/L4 按仿真配置直接算出。 |
| **在线选核与缩放** (`KernelStore`) | `select_kernel(arch, role, prec, M, N, K, q_seqlen, head_dim)` | 1. **Shape-Aware 选核**：小 `M ≤ 32` 优先 `splitK` / 小 `tile_m`，大 `M ≥ 128` 优先大 `tile_m`，MTP>0 优先 `qseqlen>1`。<br>2. **Grid/Loop 参数化缩放**：用真实 `(M, N, K)` 除以选中 `.co` 的 `(tile_m, tile_n, tile_k)` 算出实际 Grid/Block 与 K 维循环次数，驱动 L2/L1 仿真。 | 全程毫秒级本地查询，零阻塞，并自动产出 `exact_co` / `approx_tile_co` / `index_only` / `missing_co` 覆盖审计。 |
| **Tier-2 按需回填** (`model-bind`) | 仿真审计导出的 `missing_kernels.json`（含代表 `sample_shape`） | 针对强依赖具体 Shape 编译的 Triton 胶水算子（如 `rmsnorm`、`fp8_quant`、`rope`、`moe_align`）及未打包的 `.co` 进行定向提取 / CPU-only Triton AOT 编译 | 增量合并到已有 Image Catalog，逐步提升真实 `.co` 覆盖率。 |

### 5.2 标准操作步骤（直接下载 / 上传）

#### 第一步：下载零依赖本地提取脚本（仅需一次）
打开 Web 工作台左侧 **Profiles & Kernels**，点击右上角 **Download `hsim_image_ingest.py`**（标准库实现，本机无需安装任何 pip 包，也无需 GPU）。

#### 第二步：在有本地 Docker 镜像的机器上执行 Tier-1 提取（每个镜像跑一次）
以 `lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915`（`gfx942`）为例：

```bash
# 推荐：curated 模式（约 5–15 MB，包含全量核索引 + 按角色/精度/Tile 多样化精选的 .co 二进制）
python3 hsim_image_ingest.py image-ingest \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --arch gfx942 \
  --pack-mode curated \
  --out sglang_gfx942_catalog.tar.gz

# 可选：index 模式（约 200 KB 纯 JSON 索引，极速上传，用于先排查镜像里有哪些核）
python3 hsim_image_ingest.py image-ingest \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --arch gfx942 \
  --pack-mode index \
  --out sglang_gfx942_index.json
```

#### 第三步：浏览器上传并在仿真中启用
1. 在 **Profiles & Kernels → Offline Docker Image Catalog & KernelStore** 右侧上传区，选择 **New Catalog (Tier-1)** 并拖入 `sglang_gfx942_catalog.tar.gz`。
2. 上传完成后可在下方列表中点击 **Inspect** 检索核清单、查看本地 `.co` 及其 L2/L1 **CFG 控制流图**。
3. 点击该行 **Use in Simulator**（或在 Simulator 左侧 **L2 Kernel ISA → Active Image Catalog** 下拉框选择），随后点击 **Quick Run** 启动零阻塞仿真。

#### 第四步（可选）：Tier-2 缺失算子定向回填与合并
1. 仿真完成后，在结果页切到 **L2 Kernel & IO**，展开 **KernelStore Coverage & Tier-2 Backfill Audit** 卡片，查看 `Exact .co` / `Approx Tile` / `Index-Only` / `Missing .co` 分布。
2. 点击 **Download `missing_kernels.json`**，并复制卡片底部的 `model-bind` 命令在本地 Docker 宿主机运行：
   ```bash
   python3 hsim_image_ingest.py model-bind \
     --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
     --model deepseek-r1-671b \
     --arch gfx942 \
     --missing-json missing_kernels.json \
     --out model_bind_deepseek-r1-671b.tar.gz
   ```
3. 回到 **Profiles & Kernels**，将上传下拉框切换为 **Merge Tier-2 into: `<你的 Catalog ID>`**，上传 `model_bind_*.tar.gz` 即可完成增量合并；之后重跑仿真即可自动命中新补齐的 `.co`。

