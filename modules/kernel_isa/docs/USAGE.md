# Layer 2 (`kernel_isa`) 使用文档

## 1. 独立运行与算子评测（CLI）

```bash
# 1. fast 模式：毫秒级评测默认 7 类典型 LLM 算子（GEMM / MLA / FusedMoE / Glue / xGMI）
python3 -m modules.kernel_isa.cli \
  --mode fast \
  --gpu mi300x \
  --out runs/ki_fast.json \
  --analyze

# 2. cycle 模式：使用真实 .co 反汇编 + 调用 Layer 1 (microarch) 仿真
python3 -m modules.kernel_isa.cli \
  --mode cycle \
  --microarch-mode fast \
  --gpu mi300x \
  --threads 4 \
  --out runs/ki_cycle.json \
  --analyze

# 3. 同屏对比 cycle 与 fast 模式的算子误差（MAPE）与宿主机加速比
python3 -m modules.kernel_isa.cli \
  --mode cycle \
  --microarch-mode fast \
  --gpu mi300x \
  --compare-modes \
  --analyze \
  --report-md runs/ki_compare.md
```

### 自定义算子列表 JSON（`--ops-json`）

```json
[
  {"name": "q_proj_bs32", "op_type": "gemm", "M": 32, "N": 1536, "K": 7168},
  {"name": "mla_kv8k", "op_type": "mla_decode", "seqs": 16, "kv_len": 8192, "n_heads": 128},
  {"name": "fmoe_s1", "op_type": "fmoe", "active_exp": 24, "m_tiles": 2, "n_local": 2048, "K": 7168},
  {"name": "rmsnorm", "op_type": "glue", "nbytes": 458752, "valu_per_line": 6},
  {"name": "tp_ar_2mb", "op_type": "allreduce", "nbytes": 2097152}
]
```

---

## 2. 离线 `.co` 收集与 ISA 反汇编工具

```bash
# 扫描本地 .co 目录并生成/审计 kernel_manifest.json
python3 modules/kernel_isa/src/co_collector.py \
  --scan-dir modules/kernel_isa/assets/real_aiter_co \
  --out modules/kernel_isa/assets/kernel_manifest.json

# 单独反汇编单个 .co 并生成 .htr 轨迹
python3 modules/kernel_isa/src/isa_extractor.py \
  --from-co modules/kernel_isa/assets/real_aiter_co/fp8gemm_bf16_blockscale_BpreShuffle_128x128.co \
  --cfg --primary-loop-only --ctas 16 --waves 4 --loop-iters 2 \
  --out /tmp/gemm_sample.htr
```

---

## 3. 独立测试与验证

```bash
# 1. Layer 2 独立单元测试（覆盖 fast 模式、cycle 真实 .co 模式及对比分析器）
python3 modules/kernel_isa/tests/test_kernel_isa.py

# 2. CFG 多分支与 rocprofv3 多格式轨迹验证（优先使用 heterosim_cpu_chk，未构建时自动回退 heterosim_cpu）
python3 modules/kernel_isa/tests/cfg_rocprofv3_eval.py

# 3. 真实外部 RCV ATT / Omniprobe / DeepSeek 2-Stage FMoE 物理验证
python3 modules/kernel_isa/tests/p2_profile_validation.py
```

---

## 4. L2-io 集合通信与网络评测（P2/P3）

```bash
# 8 卡单节点 AllReduce（twoshot）；输出 phase 耗时、链路利用率/排队/credit/ECN 与瓶颈
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8 --collective allreduce --bytes 16M --algo twoshot

# 64 卡 8 节点 AllToAll（hierarchical + RDMA leaf；可选 --fidelity packet 观察 ECN/PFC）
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --collective alltoall --bytes 16M --topk 8 --out-dir runs/io_out

# 与计算窗口重叠评估：compute_us=200 时 total=max(compute, io)，exposed=total-compute
python3 -m modules.kernel_isa.io_cli --arch mi300x --gpus 16 --nodes 2 --collective allreduce --bytes 4M --fidelity packet --compute-us 200
```

Python 接口：`from modules.kernel_isa import L2IoEngine` 或 `CalibratedAnalyticCache().run_system_comm("mi355x-8g", 16*1024*1024, mode="alltoall", num_gpus=64, gpus_per_node=8, topk=8)`。

## 5. 第二轮算法、C++ 引擎、DCQCN 与标定（2026-12-16）

```bash
# 逐步 ring / tree / RHD / 多节点 SHARP
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8  --collective allreduce --bytes 16M --algo ring
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8  --collective allreduce --bytes 16M --algo tree
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8  --collective allreduce --bytes 16M --algo rhd
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --collective allreduce --bytes 16M --algo hierarchical
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --collective allreduce --bytes 16M --algo sharp

# 4 rail 条带化 + C++ packet 引擎 + DCQCN
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --nics-per-gpu 4 \
  --collective alltoall --bytes 4M --topk 8 --fidelity packet --backend cpp --dcqcn --ecn-delay-us 0.05

# 指定/禁用 IO 标定文件
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8 --collective allreduce --io-cal-file my_cal_io.json
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8 --collective allreduce --no-io-cal
```

Python：

```python
from modules.kernel_isa import L2IoEngine
eng = L2IoEngine(arch="mi355x", gpus=64, nodes=8, gpus_per_node=8, nics_per_gpu=4, fidelity="packet")
r = eng.evaluate("allreduce", 16 * 1024 * 1024, algo="sharp", backend="cpp", dcqcn=True)
print(r["metadata"]["engine"], r["metadata"]["plan_metadata"], r["metadata"]["dcqcn"])
```

- 默认 `calibration_io.json` 位于 `modules/microarch/config/calibration_io.json`，可用环境变量 `HSIM_IO_CAL_FILE` 或 CLI 参数覆盖。
- C++ 引擎要求本地可执行的 `heterosim_cpu`（Linux/WSL 下 `make heterosim_cpu`；`HSIM_IO_BIN` 可指定路径）。`backend="auto"` 在 packet 档自动选择 C++，失败回退 Python 并在 `metadata.cpp_fallback_reason` 记录。
- 多 rail 条带条件：`protocol="rdma"`、拓扑 `rails>1`、消息 `>= max(4096, rails*1024)` 字节；其余消息按 `metadata.rail` 轮转。
- SHARP 通过 `FabricMessage.src_die/dst_die` 路由到 `leaf-r*/spine-r*` 交换机 Die；拓扑节点 >8 时自动经过 spine（`sharp_leaf_to_spine_reduce` / `sharp_spine_broadcast`）。

## 6. 第三、四轮深化用法（多目标 auto-tuning / 缓存 / co-sim / 标定）

```bash
# 运行时算法 auto-tuning（多节点会评估 hierarchical/sharp/rhd/ring）
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 \
  --collective allreduce --bytes 16M --algo autotune

# 多目标调优（latency | throughput | tail | energy | balanced）+ shortlist_packet 复算 + 持久化缓存
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 \
  --collective allreduce --bytes 16M --autotune \
  --objective energy --autotune-fidelity shortlist_packet --autotune-topk 3 \
  --autotune-cache runs/autotune_cache.json

# SHARP / 能耗标定导入（通用模板 --template，SHARP 专项 --sharp-template）
python3 tools/calibrate_io.py --sharp-template --template-arch mi355x > meas_sharp.json
python3 tools/calibrate_io.py --measurements meas_sharp.json --out measured_io.json
python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 \
  --collective allreduce --bytes 16M --algo sharp --io-cal-file measured_io.json

# Axis 2 / Axis 7 IO 回归代理（含 SHARP 16MB 与 provenance 状态）
python3 tools/calibrate_io.py --regress-axis2-axis7 --io-cal-file measured_io.json
```

- 自动调优支持 `--objective latency|throughput|tail|energy|balanced` 与 `--autotune-fidelity flow|packet|shortlist_packet`（默认 `latency` + `flow`）；同时输出三维 `pareto_frontier` 与候选指标（`total_us`/`latency_p99_us`/`throughput_gbps`/`energy_uj`），选定算法后仍按请求的 `--fidelity`/`--backend`/`--dcqcn` 复算并返回最终报告。可通过 `--no-autotune-cache` 禁用缓存。
- 链路故障降级：`set_link_failures(topology, ["rdma-nic-gpu0-r2-leaf0", ...])` 后重新创建 `L2IoEngine(topology=...)` 即可。
- 标定导入会把相关 provenance 的 `status` 改为 `microbenchmark`（支持 `sharp.*` 与 `energy.pj_per_byte.<kind>`）；默认文件仍为 `uncalibrated_estimate`，避免把估计值误当实测值。

## 7. 算子供给链：ATOM / TileLang / ROCm 底层库

```bash
# 查看可用算子目录与后端列表（aiter/mori/rccl/hip/tilelang/hipblaslt/flash_attn_rocm/triton_amd/pytorch）
python3 -m modules.kernel_isa.cli --list-operators
python3 -m modules.kernel_isa.cli --list-backends

# 评测扩展算子套件（activation / norm / rope / kv_cache / quant / dsa_indexer / sampling / moe_align / embedding）
python3 -m modules.kernel_isa.cli --mode fast --gpu mi355x --suite extended --out runs/ki_ext.json --analyze

# 指定算子后端或加载框架 profile（含 use_atom/use_tilelang/tilelang_kernels/prefer_tilelang_roles 等）
python3 -m modules.kernel_isa.cli --mode fast --gpu mi300x --suite extended --operator-backend tilelang
python3 -m modules.kernel_isa.cli --mode fast --gpu mi300x --suite extended --profile-json runs/extracted_framework_profile.json
```

```python
from modules.kernel_isa import (
    resolve_operator_backend, evaluate_extended_operator_suite,
    register_atom_plugin, list_available_operators, get_backend_traits,
)

# ATOM 插件分发 + 自动兜底（AITER -> ATOM HIP/Triton -> TileLang -> hipBLASLt/FlashAttention/Triton）
res = resolve_operator_backend(
    "fmha_prefill", arch="mi300x", precision="bf16",
    profile={"use_atom": True, "prefer_tilelang_roles": ["fmha_prefill"]},
)
print(res["backend"], res["provider"], res["kernel_name"], res["fallback_chain"])

# 注册自定义 ATOM 后端路径
register_atom_plugin("my_hip_gemm", "hip", roles=["gemm_fp8"], arches=["gfx942"],
                     precisions=["fp8"], kernel="my_hip_gemm_v2", priority=200)

# 扩展算子套件（双模式：fast 解析模型 / cycle 合成 L1 .htr 轨迹）
rep = evaluate_extended_operator_suite(gpu_key="mi300x", mode="fast", operator_backend="tilelang")
```

- profile/环境变量开关：`use_atom`、`atom_plugins`、`use_tilelang`、`tilelang_kernels`、`prefer_tilelang_roles`、`use_hipblaslt`、`use_flash_attn_rocm`、`use_triton_amd`、`disabled_backends`、`operator_backends`（也支持 `SGLANG_USE_ATOM` / `SGLANG_USE_TILELANG` / `SGLANG_TILELANG_KERNELS` / `DISABLED_BACKENDS` / `OPERATOR_BACKENDS` 环境变量提取）。
- 默认行为保持向后兼容：AITER/MORI/RCCL 为中性基线；仅在 profile 显式切换或 AITER 不覆盖某变体（如 gfx950 BF16 FMoE、自定义激活）时才启用 TileLang/底层库路径。

## 8. 全执行路径 ISA 采集（`isa_path_pack.py`，零 GPU 容器内，按典配实例化）

`modules/kernel_isa/src/isa_path_pack.py` 为执行路径上的**每个算子**（不只是核心 GEMM/MLA/FMoE）生成设备码对象与 `.htr`，供 L1/L2 逐算子消费，也由 `tools/dryrun_pack.py` 自动调用（产物在 `<pack>/isa_path/`，加 `--no-isa-path` 可跳过）。

```bash
# 在框架镜像容器内、仓库挂到 /work 运行（依赖镜像内的 hipcc / triton / libzstd / objcopy）
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v /home/work01/Antigravity/heteroSim:/work -w /work --entrypoint python3 \
  lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 \
  modules/kernel_isa/src/isa_path_pack.py \
  --pack-dir runs/dryrun_pack_ep8_mi300x --arch gfx942 \
  --cache-dir runs/_isa_cache
```

输入：`<pack>/execution_graph.json`（框架 DAG + `raw_traced_aten_ops` 的 shape/dtype）、`<pack>/dryrun_pack.json`（`target.launch_cmd` 与 L2 `bound_ops`）、`<pack>/framework_profile.json`（`moe_a2a_backend` / `mori_quant` / `mori_overlap_mode` 等）、`<pack>/runtime_probe.json`（镜像 env）。`load_isa_context()` 从这些输入推导实例化参数并写入 `isa_path.json → context`：

- 模型/并行：`H=7168, topk=8, n_routed=256, precision=fp8, weight_dtype=float8_e4m3fn, hidden_dtype=bf16, a2a=mori, tp/dp/ep=8/8/8, enable_dp_attention=true`（EP8）；TP8 无 mori；
- MoRI 配置（对齐 SGLang `MoriEPDispatcherNormal` 与官方 InferenceX MI300X profile）：
  - FP8 权重触发 `set_quant_config({"weight_dtype": fp8})` → `dispatch_dtype=fp8`、`combine_dtype=bf16`；
  - dispatch kernel = `EpDispatchIntraNodeKernel_fp8_fnuz`（bf16 权重则 `_bf16`）；combine kernel = `EpCombineIntraNodeKernel_bf16_nop2p`（`use_external_inp_buf=True` → `_nop2p`；若 `mori_quant=fp8-blockwise` 则为 `..._bf16_nop2p_fp8_blockwise[_noweight_block{128,256}_vec8[_top9]]`）；
  - 额外路径内核 `mori_dispatch_fp8_quant` = AITER `module_quant.so` 的 `dynamic_per_token_scaled_quant_kernelIDF16bDB8_Li32`（`get_hip_quant(QuantType.per_1x128)=per_group_quant_hip(group_size=128)`，`x.view(-1,128)` 做 1x128 blockwise fp8 量化）；
  - NIC 编译定义按 `mori/cmake/MoriDetectDevice.cmake`：`MORI_DEVICE_NIC=bnxt → -DMORI_DEVICE_NIC_BNXT`，`ionic → -DMORI_DEVICE_NIC_IONIC`，默认 `mlx5` 无 define；`MORI_DEVICE_NIC` 可来自启动命令 env 或 `runtime_probe` env；
- ATen 按 `raw_traced_aten_ops` 的真实 dtype 选择特化（模板/类型 token 匹配）：`_to_copy` bf16/fp32 两个变体、`pow.Tensor_Scalar` fp32 (`pow_tensor_scalar_kernel_implIffE`)、`mean.dim` fp32 (`reduce_kernel...MeanOpsIffffE`)、`add_.Scalar` fp32 (`CUDAFunctor_addIfE` 向量化)、`rsqrt` fp32 (`rsqrt_kernel_cuda...EUlfE`)、`mul.Tensor` fp32 (`BinaryFunctor...MulFunctorIfE`)；`mm/bmm` 输入 `float8_e4m3fn` 时走 hipBLASLt FP8（`TensileLibrary_F8N...gfx942.co` 的 CCOB 解压 → `Cijk_Ailk_Bjlk_F8B8NF8NS...`），bf16 时走 rocBLAS Tensile `Type_BB_HPA`；
- Triton（当 AITER 不可用 / vLLM fp8-blockwise 配置需要时）：`_per_token_group_quant_8bit` 由模型配置实例化 `group_size=128 → BLOCK=128, num_warps=1, num_stages=1`、`y_ptr=*bf16 / y_q_ptr=*fp8e4b8 / y_s_ptr=*fp32`。

| 来源类别 | 抽取 / 编译方式 | 典型算子（DeepSeek-R1 EP8） |
| :--- | :--- | :--- |
| `asset_co` | 复用 `kernel_manifest.json` / L2 `bound_co` 的既有 gfx942 `.co` | GEMM FP8、MLA decode、FMoE stage1/2、FMHA prefill、topK |
| `aiter_so` | `objcopy` 取 `.hip_fatbin` → 手工解析 `__CLANG_OFFLOAD_BUNDLE__` 多 bundle 流 → 取目标 `gfx942` 设备 ELF | `module_rmsnorm.so` 的 `rmsnorm_quant_opus`（RMSNorm + FP8 quant）、`module_quant.so` 的 `dynamic_per_token_scaled_quant_kernel` |
| `sgl_kernel_so` | 同上解析 `sgl_kernel/common_ops*.so` 的 14 个 bundle | `rotary_embedding_kernel`（RoPE）、`moe_align_block_size_kernel`、`count_and_sort_expert_tokens_kernel`、`VerifyTreeGreedy`（MTP verify） |
| `triton_aot` | AST 抽取 `@triton.jit` 函数源码写入临时模块 → `triton.compile(ASTSource(...), GPUTarget("hip", arch, 64), options={...})` 取 `asm["hsaco"]` | `_per_token_group_quant_8bit`（按 `group_size=128` 实例化） |
| `hipcc_mori` | `hipcc --genco --offload-arch=gfx942 -std=c++17 -O2` 编译 `mori/src/ops/kernels/ep_intranode.hip`（按源码 mtime + flags 含 NIC define 哈希缓存） | `EpDispatchIntraNodeKernel_fp8_fnuz`、`EpCombineIntraNodeKernel_bf16_nop2p` |
| `torch_aten` | `libtorch_hip.so` 的 `.hip_fatbin` 是 242 个 `CCOB` zstd 压缩块：libzstd 解压 → clang bundle → 设备 ELF；建立 2.3 万符号索引（带偏移的 `.bin` 缓存）后按 ATen 语义 + dtype token 匹配 | 见上：`_to_copy`、`pow`、`mean`、`add_`、`rsqrt`、`mul` 的真实 dtype 特化 |
| `hipblaslt` | `hipblaslt/library/*F8N*gfx942*.co` 为 CCOB 压缩流 → 解压 → gfx942 ELF → metadata 读取 `Cijk_*` kernel | `aten.mm` / `aten.bmm`（fp8_e4m3fn 输入） |
| `rocblas` | `rocblas/library/TensileLibrary_Type_BB_HPA_*gfx942*.hsaco`（BF16 GEMM 回退） | bf16 `aten.mm` / `bmm` |
| `no_kernel` | 纯主机侧分配 / 元数据算子（不生成空 `.htr`） | `aten.empty.memory_format` |

实现要点与限制：
- 符号枚举基于 `.symtab`；对无符号表的 hsaco（MoRI / hipBLASLt 压缩 CO）回退到 `isa_extractor._extract_all_co_metadata` 的 AMDHSA notes。
- `isa_extractor._select_target_kernel` 已改为：`--kernel` 与符号**完全相等**记 20000 分、子串只记 10000 分，避免 `EpCombineIntraNodeKernel_bf16_nop2p` 误选更长的 `_fp8_blockwise` 变体。
- `hipcc_mori` 的 NIC 宏来自 `MORI_DEVICE_NIC`（默认 mlx5 无宏）；典型 InferenceX MI300X 节点若为 bnxt/ionic，请在启动命令或 probe env 显式给出 `MORI_DEVICE_NIC` 后重跑。
- ATen 特化是“按 dtype/模板符号匹配到的真实实例”；同一 op 多个 dtype 时 `aten_ops[*].variants` 给出每个变体的 co/htr/指令数（如 `_to_copy` 的 bf16/fp32 两份）。ATen `add_.Scalar` 的 630 条指令中约 3 条为未识别编码（99.5%），其余均 100%。
- Triton 绑定按实际 `group_size=128`（DeepSeek-R1 FP8 blockwise 默认）实例化；不同 hidden/group_size 会改变 `BLOCK` 展开。
- 所有 `.htr` 可被 `heterosim_cpu --trace <htr>` 直接加载；`isa_path.json` 的 `context` 记录全部派生参数，`gaps` 列出未解析项及原因。

## 9. Scale-Up IO 增强（v0.2）Studio、提取与验证工具

```bash
# 1) S4-S7 IO Modeling Studio（--engine analytic|microarch；--action run|verify|perfetto|astrasim3|inventory）
python3 -m modules.kernel_isa.src.io_modeling_studio --action run --engine microarch --config-json '{"hardware_id":"cdna4_mi355x_xgmi","kernel_path":"aiter_megamoe_fused","num_ranks":4}'
python3 -m modules.kernel_isa.src.io_modeling_studio --action verify --engine microarch
python3 -m modules.kernel_isa.src.io_modeling_studio --action astrasim3 --engine microarch
python3 -m modules.kernel_isa.src.io_modeling_studio --action inventory

# 2) 从本地 ROCm 推理镜像刷新 M0 盘点、FlyDSL/MORI 调优缓存与 DWARF Comm-IR 缓存
python3 tools/io_m0_inventory.py
python3 modules/kernel_isa/src/mori_megamoe_extractor.py --extract-from-image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915
python3 modules/kernel_isa/src/dwarf_comm_extractor.py --extract-from-image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915

# 3) 生成 M5/M6 综合验证报告与 Scale-Up 架构 DSE 报告
python3 tools/io_m6_validation_report.py
python3 tools/io_dse_report.py

# 4) 真机标定接口 CLI（详见 docs/IO_REAL_HARDWARE_INTERFACES.md）
python3 tools/calibrate_io.py --scaleup-template --arch mi355x
python3 tools/calibrate_io.py --fit-va modules/kernel_isa/assets/sample_rocprofv3/omniprobe_addr_coalesced.csv
python3 tools/calibrate_io.py --parse-att modules/kernel_isa/assets/sample_rocprofv3/real_rcv_att/code.json
```
