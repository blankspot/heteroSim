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

# 2. CFG 多分支与 rocprofv3 多格式轨迹验证
python3 modules/kernel_isa/tests/cfg_rocprofv3_eval.py
```
