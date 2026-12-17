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

---

## 3. 无 GPU dry-run 采集包（一次采集，喂给 L1~L4 仿真）

`tools/dryrun_pack.py` 把“镜像 + 启动命令 + 8 GPU 并行拓扑”一次性转换成供四层仿真直接使用的产物包：

```bash
# 8×MI300X, EP8, DeepSeek-R1 671B FP8, SGLang v0.5.19-rocm700-mi30x 镜像
python3 tools/dryrun_pack.py \
  --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  --model deepseek-r1-671b --gpu mi300x --gpus 8 --parallel ep8 \
  --launch-cmd "SGLANG_USE_AITER=1 python3 -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-R1-0528 --tp-size 8 --dp-size 8 --ep-size 8 \
    --enable-dp-attention --moe-a2a-backend mori --deepep-mode normal \
    --mem-fraction-static 0.85 --chunked-prefill-size 8192 --max-running-requests 1280 \
    --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 --trust-remote-code" \
  --out-dir runs/dryrun_pack_ep8_mi300x
```

产物（均在 `--out-dir` 下）：

| 文件 | 面向层级 | 内容 |
| :--- | :--- | :--- |
| `runtime_probe.json` | L3/L4 | 容器内纯 CPU 探测：sglang/vllm/aiter/mori/triton/tilelang/torch/sgl_kernel 版本，SGLang `ServerArgs`（msgspec Struct）全部标量默认值，容器环境变量与关键路径 |
| `framework_profile.json` | L3/L4 | 镜像 AST + 镜像 ENV + Python probe + 启动命令四源合并的框架画像（`feature_provenance` 标注来源） |
| `execution_graph.json` | L3/L4 | 每层算子 DAG；若容器可运行则附带 `sglang-dryrun`（PyTorch meta `TorchDispatchMode`）探测到的 ATen 算子统计，诚实标记 `graph_structure=rule_spec_dag`、`trace_metadata_only=true` |
| `framework_bundle.json` | L3/L4 | `FrameworkBundle` 契约：拓扑、HBM/KV 预算、`max_tokens_per_gpu`、DAG、provenance |
| `deepseek_exec_info.json` | L3/L4（DeepSeek 模型） | 从镜像内 `sglang/srt` 源码静态提取的 DeepSeek-R1 执行细节：模型类层级/子模块/forward 调用序（`deepseek_v2.py`、`deepseek_nextn.py`）、算子与内核清单（`sgl_kernel.*` / `aiter.*` / torch 算子按 gemm/moe/attention/norm/rope/quant/comm 分类）、`torch.compile` 机制与生效状态、HIP/CUDA Graph 分阶段后端与生效规则（SGLang 0.5.19 `CudaGraphConfig`：decode=full、prefill=tc_piecewise 默认并在 HIP/DP-attention/MoE-A2A 下自动禁用）、精确 decode 捕获桶列表、NEXTN/MTP 草稿模型与草稿图信息；其 `sim_overrides` 会回写 `framework_profile` 的 `hip_graph_mode` / `hip_graph_buckets` / `spec_draft_graph_enabled` |
| `traces/<role>.htr` | L1/L2 | 对每个已绑定的 `.co` 角色用 `isa_extractor`（`--cfg --primary-loop-only`，compact 模板）预生成的 `.htr` 轨迹；`l2.roles[role].primary_loop` 给出每迭代 MFMA 数 / FLOPs / K-per-dst |
| `isa_path/isa_path.json`、`isa_path/co/*`、`isa_path/htr/*.htr` | L1/L2/L3/L4 | **全执行路径 ISA 采集**（`modules/kernel_isa/src/isa_path_pack.py`，容器内零 GPU）：为 execution_graph 中每个唯一算子（框架 DAG 26 个 + ATen 9 个）和每个执行的模拟后端（AITER `.so` bundle、`sgl_kernel` 多 bundle、Triton AOT、MoRI hipcc `--genco`、libtorch CCOB/ATen、rocBLAS Tensile、既有 `.co`）生成设备 ELF 与单 wave `.htr`；记录逐算子 backend/provenance/kernel 符号/指令数/解码率/ISA Mix，`no_kernel` 标出纯分配/元数据算子 |
| `sglang_kernels_registry.json` | L2 | **sglang.kernels 统一注册表盘点**（`modules/framework_graph/src/kernel_registry_probe.py`，容器内纯 CPU、仅读元数据，不 import torch/triton/aiter）：枚举 245 个算子 / 287 条实现（179 个 HIP-eligible），记录每组/每后端计数、逐算子 backend/target/capabilities/dtypes；并给 DeepSeek 路径算子附候选注册表条目（`annotations`，仅名称提示，非绑定） |
| `dryrun_pack.json` | 全部 | 索引与 L1/L2/L3/L4 计划：`.co` 绑定覆盖率、各算子 shape 参数、gpu_config、serving 假设、`isa_path.summary`（各后端计数/解码率）、`gaps`（需真机才能补的项及对应 `rocprofv3` 采集命令） |
| `report.md` | — | 上述内容的人类可读汇总 |

说明：
- 容器内探测不依赖 GPU：`ServerArgs` 在 SGLang 0.5.19+ 是 `msgspec.Struct`，改为 `inspect.signature` 读取默认值；`aiter` 等包版本改用 `importlib.metadata` 读取（不 `import aiter`，避免无 GPU 时 `rocminfo` 失败）。
- `.co` 角色绑定优先用 `kernel_manifest.json` 的 `best_by_arch[gfx]`；未收录的角色回退到 `kernel_isa.gpu_registry.get_gpu_config()` 的 role→`.co` 文件名映射（例如 `fmoe_fp8_s2`）。
- **全执行路径 ISA 采集**默认开启（加 `--no-isa-path` 可跳过，`--isa-path-timeout` 调整超时）：`dryrun_pack.py` 会先写出 `dryrun_pack.json` 供 `isa_path_pack.py` 读取 L2 的 `bound_co`，再在镜像容器内跑完所有来源的离线编译/提取，并把每个算子绑定到 `isa_path/co/*` + `isa_path/htr/*.htr`。覆盖类别：
  - 既有资产 `.co`（GEMM/MLA/FMHA/FMoE/topK 等重计算角色，`asset_co`）；
  - AITER 预编译 HIP 模块（`aiter/jit/module_*.so` → `.hip_fatbin` → `.co`，如 RMSNorm quant opus）；
  - SGLang 定制算子（`sgl_kernel/common_ops*.so` 的 14 个 `.hip_fatbin` bundle → `rotary_embedding_kernel`、`moe_align_block_size_kernel`、`count_and_sort_expert_tokens_kernel`、`VerifyTreeGreedy` 等）；
  - Triton AOT（抽取 `@triton.jit` 源码写入临时模块，`ASTSource + GPUTarget("hip", gfx, 64)` 直接编出 `.hsaco`，如 `_per_token_group_quant_8bit`）；
  - hipcc 源码算子（MoRI `ep_intranode.hip` 用 `hipcc --genco --offload-arch=gfx942` 生成 `.hsaco`，dispatch/combine 各选一个 `Ep*IntraNodeKernel`）；
  - PyTorch ATen（`libtorch_hip.so` 的 `.hip_fatbin` 是 242 个 `CCOB` zstd 压缩块；解压→解 clang bundle→按符号表匹配 `copy/reduce/add/mul/rsqrt` 等真实 ATen kernel）；
  - rocBLAS（`TensileLibrary_Type_BB_HPA_*gfx942*.hsaco` 里的 `Cijk_Ailk_Bljk_BBS_BH_*` BF16 GEMM kernel，对应 eager `torch.mm/bmm`）；
  - 纯分配/元数据算子（`aten.empty`）标 `no_kernel`，不生成空 `.htr`。
  所有 `.htr` 默认按 `--ctas 1 --waves 1` 生成（一份完整单 wave ISA 流，明显减小体积），`isa_extractor` 输出可被 `heterosim_cpu --trace` 直接加载；`isa_path.json` 记录每项 `backend/source/kernel_symbol/decoded_pct/n_insts/isa_mix` 与 `gaps`。
- **按典配实例化**（`isa_path.json → context`）：脚本从 `launch_cmd` / `framework_profile` / `runtime_probe` / `raw_traced_aten_ops` 推导参数——DeepSeek-R1 FP8（权重 fp8_e4m3fn、激活 bf16、H=7168、topk=8）+ `moe-a2a-backend mori` 时，SGLang `set_quant_config` 取 dispatch=fp8、combine=bf16，因此 dispatch=`EpDispatchIntraNodeKernel_fp8_fnuz`、combine=`EpCombineIntraNodeKernel_bf16_nop2p`，并额外生成 `mori_dispatch_fp8_quant`（AITER `module_quant.so` 的 `dynamic_per_token_scaled_quant_kernel`，即 `get_hip_quant(per_1x128)`）；MoRI NIC 宏按 `MORI_DEVICE_NIC`（默认 mlx5 无 define；bnxt→`MORI_DEVICE_NIC_BNXT`）；ATen 按 dtype 特化（`_to_copy` bf16/fp32 两变体、`pow/mean/add_/rsqrt/mul` 为 float32 对应内核）；FP8 的 `aten.mm/bmm` 绑定 hipBLASLt FP8 kernel；Triton `_per_token_group_quant_8bit` 用 `group_size=128 → BLOCK=128, num_warps=1, num_stages=1`。SGLang 默认 `mori_quant` 已对齐官方 InferenceX MI300X profile 的 `bf16`（EP8 DAG 不再含 `mori_fp8_blockwise_quant` 建模算子，该量化改由上述 aux 内核体现）。
- **注册表盘点**（`dryrun_pack.py` 第 7 步，失败不影响主流程）：在容器内 `import sglang.kernels.ops` 只注册元数据（`KernelSpec` 仅字符串），可离线拿到官方算子 id、后端 provenance（torch/torch_compile/jit/aot/triton/aiter/...）、`module:attr` 目标与设备能力；主计算（AITER CK GEMM/MLA/FMoE）为直接调用，不在该注册表内。`sglang_kernels_registry.json → annotations` 给出框架算子到注册表 op 的名称提示（如 `input_rmsnorm_fp8_quant → layernorm.rmsnorm(aiter) + quantization.per_token_group_quant_8bit(triton)`）。
- 没有真实 GPU 时无法得到的量（kernel 耗时、ATT 每 PC 命中、真实动态地址、实测 TFLOPS/带宽）列在 `dryrun_pack.json` 的 `gaps` 中，并给出对应的 `rocprofv3` 采集命令；采集后分别用 `--rocprofv3` / `--rocprofv3-csv` 回灌。
