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
| `full-cycle` | `cycle` | `cycle` | `cycle` | `cycle` | **最高机理保真度**；全栈严格工作机制仿真 |

> 除预设外，可通过 `--framework-mode`、`--kernel-mode`、`--microarch-mode`、`--serving-mode` 或 `--modes k=v,...` 任意覆盖单个模块的模式。注意：当 `kernel_isa=fast` 时，Layer 1 (`microarch`) 会被自动旁路（`bypassed`）。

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
- `e2e_report.md`（含四层模式、阶段耗时、HBM 预算与服务指标表的可读报告）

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
