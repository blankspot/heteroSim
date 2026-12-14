# Layer 3 (`framework_graph`) 设计文档

## 1. 模块职责与技术栈边界

`modules/framework_graph` 负责**无 GPU 环境下的推理框架行为提取、模型显存/KV 预算建模与算子计算图 DAG 构建**，向 Layer 4 (`serving`) 输出标准化的 `FrameworkBundle` 契约。

- **负责**：
  - SGLang / vLLM / AITER / MoRI Docker 镜像或 rootfs 源码 AST 静态提取，及完整启动命令 CLI / 环境变量解析（`image_extractor.py`）；
  - HuggingFace `config.json` 与内置大模型规格解析（MLA / GQA / DSA / MoE / MTP）、物理 HBM 权重切分与 KV Cache 容量预算（TP2/TP4/TP8 vs DP8+EP8、EPLB 冗余专家显存、FP8 KV Scale 开销）、HIP Graph 分桶与 `rocprofv3` Host/Glue 开销拟合（`adapter.py`）；
  - 计算图 DAG 构建与 `.co` 算子角色绑定：支持 PyTorch `meta` tensor dry-run、`rocprofv3` kernel trace 解析以及 HF Config 规则合成（`dryrun_tracer.py`）；
  - 双模式统一入口（`pipeline.py`）与 7 份标准化实测 Profile 审计（`analyzer.py`）。
- **不负责**：
  - `.co` 指令级反汇编与算子耗时仿真（属于 Layer 2 `kernel_isa`）；
  - 请求队列、KV 块池动态分配与离散事件调度（属于 Layer 4 `serving`）。

---

## 2. 内部结构

```text
modules/framework_graph/
├── src/
│   ├── adapter.py           # BUILTIN_MODELS, FRAMEWORK_PROFILES, load_hf_config, compute_model_hbm_budget
│   ├── image_extractor.py   # Docker/rootfs AST 提取 + SGLang/vLLM/AITER CLI & Env 完整解析器
│   ├── dryrun_tracer.py     # PyTorch meta dry-run / rocprofv3 CSV / HF-config DAG 生成与 manifest 绑定
│   └── pipeline.py          # build_framework_bundle(mode="cycle"|"fast") -> FrameworkBundle
├── assets/
│   ├── profiles/            # 7 份标准化实测框架基准 Profile JSON
│   └── execution_graph.json # 预生成示例计算图
├── cli.py                   # 独立 CLI 入口（支持 --audit-profiles 与 --compare-modes）
├── analyzer.py              # HBM 预算分解、DAG .co 覆盖率、7 Profile 启动命令往返审计
└── tests/                   # test_framework_graph.py, test_framework_image_extractor.py
```

---

## 3. 双模式设计（`cycle` vs `fast`）

| 维度 | `cycle` 模式（严格基于框架工作机制） | `fast` 模式（标准化实测 Profile 快速合成） |
| :--- | :--- | :--- |
| **框架配置提取** | 直接对 Docker 镜像或 rootfs 执行 Python AST 源码抽取（`extract_framework_profile`）并严格解析 `launch_cmd`（或重解析 Profile 内 `provenance.launch_command`），按真实框架默认值与覆盖链构造特征 | 直接加载预提取并经实测对齐的标准化 Profile（`assets/profiles/*.json`）及显式覆写参数，可选叠加 `rocprofv3` 经验拟合 Host/Glue 开销 |
| **计算图 DAG 构建** | 优先通过真实 `rocprofv3` kernel trace CSV 或 PyTorch `TorchDispatchMode` meta-tensor dry-run 捕获真实算子序列与融合；无环境时记录明确 `provenance` 并回退严格规则 DAG | 按 HF 模型配置 + 框架融合开关毫秒级合成每层算子模板并绑定 `kernel_manifest.json` |
| **适用场景** | 接入新版本 SGLang/vLLM 镜像、验证 CLI/Env 开关语义、审计算子融合与 `.co` 绑定 | 快速批量扫描多模型/多并行拓扑/多 Profile 组合 |

---

## 4. 数据契约（`contracts.FrameworkBundle`）

输出 JSON 包含：
- `mode`, `framework`, `parallel`, `gpu`, `gfx_arch`, `elapsed_s`
- `model_spec`: 完整模型结构参数（`attn_type`, `num_layers`, `H`, `n_heads`, `kv_compressed`, `n_routed`, `topk`, `dsa_topk_tokens` 等）
- `framework_profile`: 完整框架运行特性（HIP Graph、KV block size、mixed chunk、QuickReduce、MoRI、EPLB、Speculative Decoding、Host 调度开销）
- `hbm_budget`: `hbm_usable_gb`, `weights_per_gpu_gb`, `kv_pool_per_gpu_gb`, `max_tokens_per_gpu`, `total_cluster_kv_tokens`, `dp_ranks`
- `execution_graph`: `dense_layer_ops[]`, `moe_layer_ops[]`, `tail_ops[]` 及每个算子的 `bound_co` / `tile` / `parallel_scope`
- `provenance`: 记录提取方式、解析覆写项与计算图构建来源

---

## 5. 独立 Code Review 检查清单

1. **多并行拓扑泛化**：TP2 / TP4 / TP8 与 DP8+EP8 必须在 HBM 预算与 DAG 生成（`is_tp` + `tp_size`）中保持一致，禁止硬编码 `parallel == "tp8"`。
2. **HBM OOM 保护**：权重 + 激活保留超出可用 HBM 时必须显式抛出 `ValueError`，禁止生成负 KV 容量。
3. **启动命令往返一致性**：新增 CLI 参数或环境变量映射后，必须运行 `--audit-profiles` 确保全部 7 份实测 Profile 100% 往返一致。
4. **零下游依赖**：`modules/framework_graph/` 禁止 import `microarch`、`serving` 或 `orchestrator`。
