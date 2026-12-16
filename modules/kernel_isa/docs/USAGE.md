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
