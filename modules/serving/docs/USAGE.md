# Layer 4 (`serving`) 使用文档

## 1. 独立运行与分析（CLI）

Layer 4 可以直接消费 Layer 3 生成的 `FrameworkBundle` JSON，也可以通过 `--profile`/`--model` 快速独立运行：

```bash
# 1. 消费 Layer 3 产物，以 cycle (DES) 模式运行并输出分析报告
python3 -m modules.serving.cli \
  --mode cycle \
  --oracle-mode fast \
  --bundle runs/fg_bundle.json \
  --concurrencies 9 17 28 \
  --isl 8192 --osl 1024 \
  --out runs/sv_cycle.json \
  --analyze

# 2. 以 fast (稳态模型) 模式亚秒级扫参
python3 -m modules.serving.cli \
  --mode fast \
  --oracle-mode fast \
  --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --concurrencies 4 9 17 28 64 128 \
  --analyze

# 3. 同屏对比 cycle (DES) 与 fast (稳态) 两种服务模式的误差与加速比
python3 -m modules.serving.cli \
  --mode cycle \
  --oracle-mode fast \
  --concurrencies 9 17 28 \
  --compare-modes \
  --analyze \
  --report-md runs/sv_compare.md
```

### 主要 CLI 参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--mode` | `cycle` | Layer 4 模式：`cycle`（事件驱动 DES）或 `fast`（稳态平均场模型） |
| `--oracle-mode` | `fast` | 底层 Layer 2 算子 Oracle 模式（`fast` 剖析或 `cycle` 真实 `.co`） |
| `--microarch-mode` | `fast` | 当 `--oracle-mode cycle` 时透传给 Layer 1 的模式（`fast` / `cycle`） |
| `--bundle` | 空 | Layer 3 产出的 `FrameworkBundle` JSON 路径（优先于 `--profile`/`--model`） |
| `--profile` / `--model` | `inferencex_dsr1_mi300x_sglang_v0519` / `deepseek-r1-671b` | 未传 `--bundle` 时快速构建 FrameworkBundle 所用的 Profile 与模型 |
| `--gpu` / `--parallel` | `mi300x` / `ep8` | 目标 GPU 与并行拓扑 |
| `--concurrencies` | `9 17 28` | 闭环并发列表 |
| `--workload-mode` | `closed-loop` | `closed-loop`（固定并发）或 `open-loop`（Poisson `--qps`） |
| `--qps` | `2.0` | 开环模式下的到达率（req/s） |
| `--num-requests` | `0` | 总请求数（`0` = 自动估算） |
| `--isl` / `--osl` | `8192` / `1024` | 输入 / 输出序列长度 |
| `--prefix-hit-rate` | `0.0` | Radix/APC 前缀缓存命中率（0.0–0.95） |
| `--mtp-k` / `--mtp-alpha` | `0` / `0.80` | 投机解码步数与单步接受率 |
| `--seed` | `42` | 随机种子 |
| `--out` / `--report-md` | 空 | 输出 `ServingMetricsReport` JSON / Markdown 报告路径 |
| `--analyze` | `False` | 输出瓶颈告警与 InferenceX 实测对比分析 |
| `--compare-modes` | `False` | 同时运行 `cycle` 与 `fast` 模式并输出对比表 |

---

## 2. 8 轴全维度对齐回归套件（Axis 0–7）

```bash
# 快速回归（serving=cycle + kernel=fast，约 22 秒；默认运行全部 8 轴实测口径）
python3 modules/serving/src/alignment_suite.py --mode analytic --serving-mode cycle --out-dir runs/align_des

# 极速稳态回归（serving=fast + kernel=fast，约 1–2 秒）
python3 modules/serving/src/alignment_suite.py --mode analytic --serving-mode fast --out-dir runs/align_fast

# 仅做快速烟雾检查（Axis 2 截断为 C=64/OSL=4096，报告标记 SMOKE，不给出精度 PASS）
python3 modules/serving/src/alignment_suite.py --mode analytic --fast-axis2 --out-dir runs/align_smoke
```

> 门控说明：`--serving-mode cycle/fast` 作用于 Axis 1–5（Axis 6–7 使用稳态/PD/单步物理模型）。未选中的轴在 JSON/Markdown 中为 `SKIPPED`；`overall_accuracy_ok` 仅在 8 轴全选且全部通过时为 `true`（全选且仅含 `--fast-axis2` `SMOKE` 时报告 `INCOMPLETE`）。各轴具体门控（Axis 1–4 逐点误差与区间门控、Axis 5 C1/扩展比门控、Axis 6–7 盲测 MAPE/PD 门控）详见 `docs/SIMULATOR_ALIGNMENT_GUIDE.md`。

---

## 3. 独立测试与验证

```bash
python3 modules/serving/tests/test_serving.py
```
