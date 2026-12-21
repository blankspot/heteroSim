# M0 推理镜像通信栈与工具链盘点报告

- **生成时间**: `2026-12-21T05:39:07.906884+00:00`
- **镜像 Tag**: `lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915`
- **镜像 Digest**: `lmsysorg/sglang-rocm@sha256:567ced20e39ddb931d3d49a5a4fe9819e854ea6a7d1433b19d279d978be50121`
- **镜像创建时间**: `2026-09-15T14:08:16.728087513Z`

## 1. 核心组件盘点表（对应方案 §3.1 / §3.5）

| 组件 | 形态 | 涉及通信 | 提取方式 | 置信度 |
| --- | --- | :---: | --- | :---: |
| MORI-EP (EPv1 / EPv2) | source + .so (build/src/ops) | 是 | source API + hipcc -g offline / HSACO metadata | high |
| MORI-CCO | source + .so (with DWARF) | 是 | source API + DWARF/HSACO metadata | high |
| ROCm DeepEP | absent | 否 | N/A (not present in image) | high |
| AITER MegaMoE (FlyDSL) | Python/FlyDSL JIT source + tuning JSON | 是 | FlyDSL source + tuning config + persistent-kernel HTR primitives | medium |
| AITER Custom All-Reduce | source (.cu) + precompiled .co + JIT .so | 是 | HSACO NT_AMDGPU_METADATA + source + ISA CFG | high |

## 2. 源码仓库 Commit

- `sglang`: `832ec39cc0324cb0e7823dc8385e27a30c356bdd 2026-09-15 [Intra-node PD][DSV4] Pack all layers into one batch for INTRA_NODE_NVLINK path (#38984)`
- `aiter`: `4ad99832823dde2315b361cbd3b54b1c5c12acd5 2026-08-29 [Tune] Add GLM-5.3 BF16 GEMM configs for gfx950 (#5060)`
- `mori`: `879983bdbd8c65c52e9f79ad836a61cbffef98b6 2026-09-07 docs(known-issues): add the two ROCm 7.2.x clr bugs (hipMemSetAccess + uncached VMM) (#640)`

## 3. Python 包与离线编译工具链

- **Python 包**: `sglang`=✅ (0.5.19.dev20260915+g1895cabfa8), `aiter`=✅, `mori`=✅, `deep_ep`=❌, `triton`=✅ (3.4.0+git02502c86), `torch`=✅ (2.9.0a0+git7bcbafe)
- **ROCm 工具**: `hipcc`=✅, `llvm-objdump`=✅, `llvm-readobj`=✅, `llvm-dwarfdump`=✅, `clang-offload-bundler`=✅, `roc-obj-ls`=✅
- **MORI EP 特性发现**: `EPv1 (dispatch_combine)`, `EPv2 (dispatch_combine_v2)`, `MORI-CCO`, `MORI-SHMEM`, `SDMA`

## 4. 离线 `hipcc -g` 内联 DWARF 实测（对应方案 §5.7 / M0 验收）

- `compile_rc`: `0`
- `unbundled_elf` (`clang-offload-bundler --unbundle --type=o`): `True`
- `debug_section_count`: `10`
- `has_debug_sections` (`.debug_info` + `.debug_line`): `True`
- `DW_TAG_inlined_subroutine`: `True`
- 内联函数名保留 (`my_put_signal`): `True`
- `libmori_cco.so` 含 DWARF: `True`

## 5. 仓内 AITER 通信 `.co` HSACO 元数据审计（`NT_AMDGPU_METADATA`）

| `.co` 文件 | DWARF | 主 Kernel | VGPR | SGPR | LDS (B) | 推断指针形态 | Kernarg 角色 |
| --- | :---: | --- | ---: | ---: | ---: | --- | --- |
| `all_reduce.co` | ❌ | `allreduce_kernel_func` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, scalar:5, symmetric_heap:1 |
| `allreduce_rmsnorm_N8192.co` | ❌ | `allreduce_rmsnorm_N8192_kernel` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, local_buffer:4, scalar:6, symmetric_heap:1 |
| `allreduce_rmsnorm_qnt_N8192.co` | ❌ | `allreduce_rmsnorm_qnt_N8192_kernel` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, local_buffer:4, scalar:6, symmetric_heap:1 |
| `gfx942_allreduce_layernorm_N8192.co` | ❌ | `allreduce_layernorm_N8192_kernel` | 512 | 96 | 65536 | `pointer_table` | flag_region:8, local_buffer:4, scalar:6, symmetric_heap:1 |

## 6. SGLang MORI / HIP Graph 引用线索

- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/token_dispatcher/standard.py:115:        # - flashinfer_megamoe routes by global expert ID inside the mega kernel`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/token_dispatcher/standard.py:123:            or backend.is_flashinfer_megamoe()`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/mega_moe.py:49:    return "mxf4xmxf4" if get_exec().moe.enable_w4a4_mxfp4_megamoe else "fp8xfp4"`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/mega_moe.py:128:    if not get_moe_a2a_backend().is_megamoe():`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:129:            self.mega_forward = _select_megamoe_forward(self.mega)`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:132:def _forward_megamoe_with_workspace_view(mega: Any, tensors: Any) -> torch.Tensor:`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:136:def _forward_megamoe_legacy(mega: Any, tensors: Any) -> torch.Tensor:`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:140:def _select_megamoe_forward(mega: Any) -> Callable[[Any, Any], torch.Tensor]:`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:144:        return _forward_megamoe_with_workspace_view`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:145:    return _forward_megamoe_legacy`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:165:def resolve_flashinfer_megamoe_combine_dtype() -> str:`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:242:def _init_flashinfer_megamoe_layer_state(layer: FusedMoE) -> None:`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:243:    layer._flashinfer_megamoe_layer = None`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:244:    layer._flashinfer_megamoe_forward = None`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:245:    layer._flashinfer_megamoe_input_norm_const = None`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:248:def _get_or_init_flashinfer_megamoe_layer_state(layer: FusedMoE) -> Any:`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:249:    if not hasattr(layer, "_flashinfer_megamoe_layer"):`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:250:        _init_flashinfer_megamoe_layer_state(layer)`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:251:    return layer._flashinfer_megamoe_layer`
- `/sgl-workspace/sglang/python/sglang/srt/layers/moe/flashinfer_megamoe.py:254:def _ensure_flashinfer_megamoe_layer(`

## 7. M0 结论与边界说明

- 镜像中 EP 路径为 **MORI（EPv1/EPv2 + CCO + SHMEM + SDMA）** 与 **AITER FlyDSL MegaMoE / Custom All-Reduce**，不含 `deep_ep`。
- 预编译 `.co` 普遍无 DWARF，但完整保留 `NT_AMDGPU_METADATA`（kernarg 名称、偏移、VGPR/SGPR/LDS 用量），因此 S3 以 **HSACO kernarg 元数据** 作为主路径、**`hipcc -g` DWARF 内联溯源** 作为源码离线重编增强路径。
- 本报告不包含真机时序测量；后续仿真结论以相对比较与机制趋势为主。
