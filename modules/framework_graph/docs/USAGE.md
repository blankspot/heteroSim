# Layer 3 (`framework_graph`) 使用文档

## 1. 独立运行与分析（CLI）

```bash
# 1. fast 模式：加载实测 Profile + 合成执行图 + 输出 HBM 与 DAG 分析
python3 -m modules.framework_graph.cli \
  --mode fast \
  --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b \
  --gpu mi300x --parallel ep8 \
  --out runs/fg_bundle.json \
  --analyze

# 2. cycle 模式：对本地 rootfs / Docker 镜像执行 AST 源码提取 + 严格解析启动命令
python3 -m modules.framework_graph.cli \
  --mode cycle \
  --from-docker vllm/vllm-openai-rocm:v0.28.0 \
  --launch-cmd "VLLM_ROCM_USE_AITER=1 vllm serve ... --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel" \
  --model glm-5.3-fp8 --gpu mi300x --parallel ep8 \
  --out runs/glm53_bundle.json \
  --analyze

# 3. 对比 cycle 与 fast 模式的 Profile 字段与 DAG 差异
python3 -m modules.framework_graph.cli \
  --mode cycle \
  --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --compare-modes --analyze

# 4. 一键审计 assets/profiles/ 下全部 7 份实测 Profile 的启动命令往返一致性
python3 -m modules.framework_graph.cli --audit-profiles
```

### 主要 CLI 参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--mode` | `fast` | `cycle`（AST/严格 CLI 解析 + 真实 dry-run/trace）或 `fast`（Profile + HF Config 合成） |
| `--profile` | `inferencex_dsr1_mi300x_sglang_v0519` | Profile 名称（自动在 `assets/profiles/` 查找）、内置名（`sglang`/`vllm`）或 JSON 路径 |
| `--model` | `deepseek-r1-671b` | 内置模型预设或 HuggingFace `config.json` 路径 |
| `--gpu` | `mi300x` | 目标 GPU（`mi300x` / `mi325x` / `mi350x` / `mi355x`） |
| `--parallel` | `ep8` | 并行拓扑（`ep8` / `tp8` / `tp4` / `tp2` / `tp1` / `dp8ep8` / `tp8_ep8` / `dp2_tp4_ep8` / `dp64_ep64` / `tp8_pp8` / `auto` 等） |
| `--precision` | `None` | 覆盖模型权重精度（如 `fp8` / `bf16` / `fp4`） |
| `--kv-dtype` | `None` | 覆盖 KV Cache 精度（如 `fp8` / `bf16`） |
| `--from-docker` / `--from-rootfs` | 空 | `cycle` 模式下用于零 GPU AST 提取的镜像 tag 或解压目录 |
| `--launch-cmd` | 空 | 框架启动命令（支持前置环境变量 + CLI flags） |
| `--enable-pytorch-dryrun` | `False` | `cycle` 模式下运行 PyTorch meta 算子探测元数据（不改变规则 DAG 拓扑） |
| `--manifest` | 自动定位 `kernel_manifest.json` | 用于算子 `.co` 绑定的 manifest JSON 路径 |
| `--rocprofv3-csv` | 空 | 可选 `rocprofv3` kernel trace CSV：为规则 DAG 标注 kernel 调用/耗时 summary，并标定 Host/Glue 间隔（结果写回 `framework_profile`，`provenance.rocprofv3_calibrated` 记录是否生效及跳过原因；不改变 DAG 拓扑） |
| `--out` | 空 | 落盘 `FrameworkBundle` JSON（可直接作为 Layer 4 `--bundle` 输入） |
| `--analyze` | `False` | 输出 HBM 预算分解、DAG `.co` 覆盖率与关键框架特性报告 |
| `--compare-modes` | `False` | 同时运行 `cycle` 与 `fast` 模式并对比 Profile 字段与 DAG 差异 |
| `--audit-profiles` | `False` | 一键审计 `assets/profiles/` 下全部标准化实测 Profile 的启动命令往返一致性 |
| `--report-md` | 空 | 保存 Markdown 分析/对比报告路径 |

### 算子供给链与自定义硬件环境变量

- **算子供给链提取**（`--launch-cmd` 前置环境变量或容器环境）：支持 `SGLANG_USE_ATOM`、`SGLANG_USE_TILELANG`、`SGLANG_TILELANG_KERNELS`、`PREFER_TILELANG_ROLES`、`DISABLED_BACKENDS`、`OPERATOR_BACKENDS`（以及 `USE_HIPBLASLT` / `USE_FLASH_ATTN_ROCM` / `USE_TRITON_AMD`），自动映射到 Profile 的 `use_atom` / `use_tilelang` / `tilelang_kernels` / `prefer_tilelang_roles` / `disabled_backends` / `operator_backends` 与 DAG 节点 `kernel_backend_hint`。
- **自定义硬件 HBM 覆写**：当设置 `HSIM_CUSTOM_HW_JSON`（含 `"gpu": {"hbm_gb": ...}`）时，`compute_model_hbm_budget()` 自动采用自定义 HBM 容量计算权重与 KV 池预算。

---

## 2. 独立测试与验证

```bash
# 1. Layer 3 独立测试（7 Profile 审计、EP8 vs TP8 HBM 容量墙、rootfs AST 提取）
python3 modules/framework_graph/tests/test_framework_graph.py

# 2. 完整 SGLang / vLLM Mock Rootfs + 融合 DAG 回归测试
python3 modules/framework_graph/tests/test_framework_image_extractor.py
```
