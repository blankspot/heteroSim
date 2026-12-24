# 混合时钟通信窗口锁步设计 v2（Hybrid Comm-Window Lockstep）

> 状态：设计提案（v2 修订稿，已按 `main@1dfbc6f` 实际代码校核）  
> 基线：`main@1dfbc6f`（含 lockstep 跨层锁步与 P0/P1 精度不变性能优化）  
> 关联：`docs/CLI_MANUAL_SIMULATION_GUIDE.md`、`docs/COMMUNICATION_SIMULATION_GUIDE.md`、`tools/execution_graph.json`  
> 相对 v1 的修订原因：v1 的若干前提与当前代码不符（见 §0），且缺少两个前置验证（per-rank 计算时钟数据源、偏移向量收敛性）

---

## 0. 相对 v1 的关键修正（Errata）

| #  | v1 表述                                                                      | v2 修订                                                                                                                                                                                                                                                     | 依据                                                                                                                    |
| -- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| 1  | §4.2 需要给每 GPU 增加 `time_base_[g]`，窗口内用 `t_local = t_global − time_base_[g]` | **不需要**。`run_lockstep` 全部状态已在全局 cycle 上：`ev_deadline/ev_wake_t` 为相对量（`hsim_core.h:2677-2678`），信号表 `signal_val_` 持久且早到可立即满足 wait（`:2669-2676`），wave 在 launch 前 `alive==0` 不消耗时间。只需 per-GPU 启动偏移                                                            | 见 §3.4                                                                                                                |
| 2  | §2 表格「所有层的通信算子」「allreduce / dispatch / combine」                            | 对 InferenceX ep8 + dp-attention 图：**dense 层无任何 comm**，MoE 层仅 `mori_ep_dispatch_a2a` + `mori_ep_combine_a2a`（alltoall）。61 层 = 3 dense + 58 MoE → **116 个窗口/step**。TP8 拓扑才有 allreduce                                                                       | `tools/execution_graph.json` 的 `dense_layer_ops`（11 个 op，全 `dp_rank`）/ `moe_layer_ops`（19 个 op，2 个 `ep_cluster` comm） |
| 3  | §3.2「复用 `lift_real_co_for_lockstep` 的通信分支……支持 alltoall」                    | 该函数**没有 alltoall 分支**：`comm_pattern` 只特判 `allreduce_2stage`，其余全部落到 1-stage allreduce 模板（`lockstep_layer.py:652`）。需新增 alltoall（dispatch/combine）模板                                                                                                         | 代码 + 现有 4e manifest 的 htr header（`pattern=allreduce_1stage` 用在 MORI combine 上）                                        |
| 4  | §3.1 伪代码 `for op in step_ops: L[g] += strict_op_duration(op, rank=g)`      | `strict_op_duration(op, rank)` **不存在**：`_sim_layer_mixed` 只返回聚合桶（`step_oracle.py:1344-1357`），`_resolve_moe_routing` / `compute_moe_routing_stats` 只给瓶颈 rank 标量（`step_oracle.py:463`，`moe_routing.py:175`）；真实图还是 DAG 不是线性 op 序列。需先补 per-rank 计算模型并暴露 op 序列 | 见 §3.1                                                                                                                |
| 5  | §4.1 只需在启动条件 `now >= st.launch_at + offset[g]` 加偏移                         | 需同时区分 `k_launch_ovh` 与到达偏移，并确保 `start_cycle` 记录实际启动时刻；`advance_streams` 有两处设置 `launch_at`（正常推进与 0-CTA kernel），都要覆盖                                                                                                                                        | `hsim_core.h:948-982, 1032-1082`                                                                                      |
| 6  | §3.3 「退出窗口 `L_g := C_g`」                                                   | 窗口输出相对窗口零点（`min(A)`），回填应为 `L_g = A_min + C_g_rel`；否则时间会逐窗口丢失基准                                                                                                                                                                                            | `main.cpp:860-863`                                                                                                    |
| 7  | §4.3 输出 `finish_tail = max(C_g) − median(C_g)`                             | 现有 `summarize_lockstep_engine_output` 只有 `finish_skew_us = max − min`（`lockstep_layer.py:1316-1318`），median 版要补                                                                                                                                           | `lockstep_layer.py:1300-1320`                                                                                         |
| 8  | §6 缓存键用 `arrival_skew_bucket`（标量）                                          | 窗口的 per-GPU 结果 `C_g` 依赖**完整偏移向量 A**，不能只按标量 skew 分桶；改为「每 GPU 偏移量化到 64 cycle 的向量哈希」。是否可按 max/标量归桶，由 Stage 0 敏感度实验决定                                                                                                                                         | 见 §6                                                                                                                  |
| 9  | §4.4 warm L2「可选但建议」                                                        | 实测冷 L2 对 comm 窗口时长影响很小（tok512 463.69 µs vs 热 L2 427–511 µs；HBM 行数 +19%）。warm L2 降级为可选；但**层级 L2 residency 反馈的数据来源**必须交代（见 §3.6）                                                                                                                            | 见 §3.6 实测数据                                                                                                           |
| 10 | §3.2/§5「launch_resolution 直接复用」                                            | 4b/4c 路径里 `cfg_inspector` 确实消费了它（`cfg_inspector.py:1404-1407, 1477-1484`）；**4e lockstep 从未使用**（`build_default_layer_kernels` 用启发式 CTA/waves，`lockstep_layer.py:1125-1145`）。窗口编排需要显式从 `launch_resolution[*]["value"]` 取值传入 lift；另需修 `dtype` 传递             | 见 §3.3                                                                                                                |
| 11 | §7 未提 TBO/overlap                                                          | 账本只对 serial 模式成立；TBO/DBA 下 comm 与 attention/shared-expert 并行，需要多流依赖或明确不支持                                                                                                                                                                                 | `step_oracle.py:628-638, 1037-1046`                                                                                   |
| 12 | §6 成本「中，按 regime 缓存」                                                       | 单 comm 窗口实测 decode tok32 **1.28 s**、prefill tok512 **33.5 s**（8 GPU cycle）。116 窗口/step 若偏移向量逐层不重复且不命中缓存：decode ≈ 2.5 min/step、prefill ≈ 65 min/step。成本可行性完全取决于 §6 的收敛/复用结论                                                                                | 见 §6                                                                                                                  |

---

## 1. 核心思想

**绝大多数算子继续走 strict per-op 的每 GPU 本地时钟；只有通信算子（allreduce / dispatch / combine）进入 N 卡全局时钟锁步窗口。**

```
时间轴（每 GPU g 的本地时钟 L_g，单位 µs）

├─ 计算阶段（绝大多数时间）: 每 GPU 独立本地时钟 L_g
│     对计算图的每个 op:  L_g += T_compute(op, rank=g)     # strict per-op 缓存；无跨卡同步
│
├─ 通信窗口（仅 allreduce / dispatch / combine）:
│     A_g = L_g                    # 进入窗口：本地时钟 = 全局到达时刻
│     A_min = min_g A_g
│     offset_cyc[g] = round((A_g − A_min) × f_win × 1000)   # 相对窗口零点
│     引擎以 offset_cyc[g] 启动 GPU g 的通信 kernel（cycle 0 = A_min）
│     窗口内所有 fabric / atomic / signal / wait / barrier 已在全局 cycle 上：
│        GPU g 在全局 T = A_g + c 执行本地周期 c（c 为 kernel 起点后的 cycle）
│        发送 T_send = A_g + c_send；到达 T_deliv = T_send + fabric_latency
│        接收 wait 在全局 T_deliv 唤醒（c_wake = T_deliv − A_g），早到信号不丢
│     退出：C_g_rel = 窗口内完成 cycle；finish_tail = max(C_g_rel) − median(C_g_rel)
│
└─ 对齐：L_g := A_min + C_g_rel / f_win ；然后进入下一个计算阶段
     下一窗口 A'_g = L_g + Σ T_compute(next, g)
```

关键点（v2 版）：

- **计算不进全局锁步**：按 rank 得到各自的 `T_compute`（MoE 专家倾斜、DP 不均衡自然体现；TP 对称层各 rank 相等）。
- **通信才进全局时钟**：窗口内只有通信 kernel，用该 op 的真实 `.co`、真实字节数、真实 launch 几何（镜像 MORI tuning 表）。
- **不需要 time_base**：引擎本身是全局时钟，晚启动 GPU 的本地状态在启动前不参与任何比较；所有 `reg_ready / mshr / ev_deadline / gseq` 天然是全局 cycle。
- **不需要事后 skew**：到达偏差来自 `offset_cyc[g]`，退出尾差来自窗口内真实完成时刻，直接回填 `L_g`；不再叠加 `apply_lockstep_closed_loop_to_step` 的 `0.5 × finish_tail` 与 `tbo_scale=0.5`。

---

## 2. 适用范围（先钉死边界）

### 2.1 支持范围（Stage 1–3）

| 项          | 取值                                                                 | 说明                                                                               |
| ---------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| 并行拓扑       | EP + DP-attention（`tools/execution_graph.json` 的 `ep8`）与 TP（`tp8`） | 逐 op 以图中 `op_type` 为准，不假设每层都有 comm                                               |
| 每层 comm 集合 | 由 `execution_graph.json` 决定                                        | ep8：MoE 层 = dispatch + combine（alltoall），dense 层 = 空；tp8：按图取 `comm_tp_allreduce` |
| overlap 模式 | **serial**（`mori_overlap_mode=serial`）                             | TBO/DBA 见 §7.4，不承诺                                                               |
| 架构         | `gfx942`（mi300x）主路径；`gfx950` 同管线，MORI tuning 表缺失时走 fallback        | —                                                                                |
| fidelity   | 窗口内 `cycle`；计算侧 strict per-op 的 4c 结果                              | —                                                                                |

### 2.2 一次 step 的窗口数（ep8, DeepSeek-R1 61L = 3 dense + 58 MoE）

- 3 个 dense 层：0 个窗口（dp_rank 计算，无通信）。
- 58 个 MoE 层 × 2（dispatch + combine）= **116 个窗口/step**。
- 注意：`moe_layer_ops` 中 `shared_expert_gate_up` 依赖 `post_attn_rmsnorm`（`moe_08`），`shared_expert_down` 依赖 `mori_ep_combine_a2a`（`moe_16`）；serial 模式按图顺序执行，账本按 `deps` 拓扑序推进，不假设朴素线性顺序。

---

## 3. 关键机制设计

### 3.1 计算阶段：per-GPU 本地时钟账本（新增前置工作）

在 `StepOracle` / L4 维护：

```python
L = [0.0] * R                      # 每 GPU 本地时钟 (µs)
for op in topo_order(layer_ops):   # 按 deps 拓扑序
    if op.op_type in ("comm_ep_dispatch", "comm_ep_combine", "comm_tp_allreduce"):
        A = list(L)
        A_min = min(A)
        offsets_cyc = [int(round((a - A_min) * f_win * 1e3)) for a in A]
        rep = run_comm_window_lockstep(op, offsets_cyc=offsets_cyc, ...)
        for g in range(R):
            L[g] = A_min + rep["end_rel_us_by_gpu"][g]
    else:
        for g in range(R):
            L[g] += strict_op_duration(op, rank=g)
```

**前置数据缺口（必须在 Stage 0/2 解决，否则 `L_g` 恒等 → 到达 skew 恒 0）**

1. **per-rank 计算时长不存在。**
   - 现状：`_sim_layer_mixed` 返回 `{proj, attn, ffn, fmoe_s1, fmoe_s2, glue, comm, ...}` 聚合桶；straggler 是把瓶颈 rank 的 `eff_tok` 放大后塞进标量（`_resolve_moe_routing`）。
   - 需改：  
     a. `moe_routing.compute_moe_routing_stats` 增加返回 per-rank 期望 routed-token 负载向量（内部已有 `gpu_loads` / `p_max` / order-statistics；EPLB 与非 EPLB 两条路径都要给）。  
     b. `_sim_layer_mixed` 暴露有序的 `layer_op_times: [{op, op_type, stage, us_by_rank: [R]}]`，至少把 **MoE FFN（`fmoe_s1+s2`）的 per-rank 差异**和 **DP attention 的 per-rank token 差异**带出来；TP 对称项给相同值即可。  
     c. DP 场景由调度器（DES engine）提供每 rank 的 `dec_seqs / pf_tokens`（当前只有 max/总和）。
   - 验收：对 tok32/128/512 三个桶，`sum_g spread(T_compute)` 为正且与 `straggler_skew` 量级一致；无 MoE 的 dense 层各 rank 差为 0。
2. **op 序列目前被折叠。** `eval_step` 只累加 `d_layer/m_layer` 标量；需要保留每层 op 顺序（可直接从 `execution_graph.json` 的 `dense_layer_ops / moe_layer_ops` 展开 3/58 次）与 comm 位置。
3. **口径一致性**：账本里计算阶段用「strict per-op 原始时长」，**不要**使用已叠加 `l2_warm_saved_us` / `ms_saved_us` / TBO 折扣的 `glue` / `ffn` 字段，否则与 comm 窗口重复扣减。统一规则见 §3.5。

### 3.2 通信窗口：manifest 与时钟语义

每个通信算子生成一个窗口 manifest（单 kernel；连续两个 comm 才放多 kernel，且每个 kernel 自带偏移向量）：

```json
{
  "gpus": 8,
  "mode": "comm_window",
  "kernels": [{
    "name": "mori_ep_dispatch_a2a",
    "role": "comm",
    "co_source": "co/mori_ep_intranode_dispatch_gfx942_jit.co",
    "binding_mode": "real_co_static_peer",
    "comm_pattern": "alltoall_dispatch",
    "trace": "comm_dispatch_tok32.htr",
    "payload_bytes_per_rank": 200704,
    "per_rank_ctas": 96,
    "waves_per_cta": 10,
    "loop_iters": 7,
    "arrival_offset_cyc_by_gpu": [0, 116, 402, 388, 610, 590, 377, 540],
    "start_delay_cyc": 0,
    "launch_cyc": 0,
    "flush_l1": true,
    "flush_l2": false
  }]
}
```

> 示例中 `arrival_offset_cyc_by_gpu` 为 8 个元素（与 `gpus` 等长）；`per_rank_ctas/waves/loop_iters` 取自镜像 MORI tuning（`launch_resolution`），不是启发式值。

**偏移语义**

- `arrival_offset_cyc_by_gpu[g] = round((A_g − A_min) × f_win × 1000)`；长度 0 或缺省 = 全 0。
- 引擎以 **cycle 0 = A_min** 为窗口零点；GPU g 的 kernel 在 `now_cycle >= start_delay_cyc + offset[g]` 启动。
- 早到 GPU 在全局时间上先发数据/先等信号；晚到 GPU 在其到达时刻才发信号；等待者 `CBR wait` 由全局信号到达时刻唤醒。**早到信号持久化**，晚到 GPU 开始 wait 时若条件已满足立即通过（`OP_CBRANCH BR_EVENT` 的 `sat` 分支），不会丢唤醒。
- 窗口输出（引擎 `records`）的 `start_cycle/end_cycle/start_us/end_us` 都是相对窗口零点；Python 侧必须 `L_g = A_min + end_us_g`。

### 3.3 窗口内 kernel 的 `.co` / 几何 / 字节（接线修正）

| 项                        | 来源                                                                                                                                                | 备注                                                                                                                                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `.co` 选择                 | `KernelStore.select_kernel(gfx_arch, "mori_comm", dtype, op_name="mori_ep_dispatch_a2a" / "mori_ep_combine_a2a")`；allreduce 用 `allreduce_rmsnorm` | 实测：gfx942 + 镜像 catalog → `mori_ep_intranode_dispatch_gfx942_jit.co` / `mori_ep_intranode_combine_gfx942_jit.co`。**不要**再用 `resolve_real_co_for_role` 的 `sorted(os.listdir)` 取首个（会选中字母序靠前的 flydsl combine）       |
| launch 几何                | `extract_kernel_cfg(... image_catalog_dir=cat_dir)` 得到的 `launch_resolution`：`ctas/waves_per_cta/loop_iters` 的 `["value"]`                         | 4b/4c 路径已消费；4e 模板从未使用。镜像解析值：dispatch tok32 = 96×10、tok128 = 48×16、tok512 = 192×8；combine tok32 = 32×8、tok128 = 32×8、tok512 = 64×4                                                                              |
| dtype 传递                 | 需显式传入 dispatch/combine 实际 dtype（dispatch = fp8，combine = `mori_quant`）                                                                            | 现有 4b4c 未传 dtype，`_resolve_upstream_launch_params` 从文件名猜 `dt_m`（mori `.co` 名无 fp8 → 按 bf16 匹配）；tok256 dispatch fp8 行 = 304×6 vs bf16 行 = 208×8                                                                 |
| `payload_bytes_per_rank` | 语义 = **每 rank 跨所有 peer 的总 egress 字节**；lift 按 `(R−1)` 个 peer 均分，再按 `avg_ctas` 均分                                                                   | dispatch：`M_a×topk×H×1.0×(EP−1)/EP`；combine：`M_a×topk×H×bpe×(EP−1)/EP`（`bpe`: bf16 2.0 / fp8-blockwise 1.008 / 其它 1.0）；allreduce：`M_a×bytes_per_tok` 是**消息大小**，需按 1stage/2stage 的 wire 口径换算后再传入（不要直接当总 egress） |
| 模式                       | `alltoall_dispatch` / `alltoall_combine` 新增；`allreduce_1stage` / `allreduce_2stage` 保留                                                            | `lift_real_co_for_lockstep` 目前仅特判 `allreduce_2stage`；alltoall 模板与 epilogue 需要新写（dispatch：发往各 peer + 收本 rank 份；combine：归约 epilogue）                                                                             |
| 真实 `.co` 的边界             | `.co` 只贡献非访存 prologue/epilogue 指令切片；peer 数据搬运是 lift 合成的 `ST/LD/ATOMIC` 循环                                                                         | 精度上限由 payload/CTAs/waves 决定；`peer_traffic_matrix` 当前只做 `[0.5, 2.0]` 缩放，对 MoE 热点偏粗                                                                                                                              |


### 3.4 引擎时钟语义（为什么不需要 `time_base_`）

核对 `hsim_core.h` 现状：

| 机制      | 实现                                                                                                                                                  | 结论                                                |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 主循环     | 单 `cycle` 变量、单 `end = cycle + step`、`#pragma omp parallel for x` 对 XCD 并行，`run_window(x, cycle, end)`（`:1110-1207`）                                 | 所有 GPU 同一时间轴；GPU g 在 `launch_at` 前 `ctx.alive==0` |
| 每 GPU 流 | `GpuStream {cur_k, waiting_launch, launch_at, ...}`，`advance_streams` 到 `launch_at` 才 `launch_gpu_k`（`:1032-1082, :948-982`）                        | 只需给 `launch_at` 加偏移                               |
| 事件/超时   | `ev_wake_t = t + wait_poll`，`ev_deadline = t + wait_timeout`（`:2677-2678`）                                                                          | 相对当前执行时刻，晚启动不错位                                   |
| 信号      | `signal_write` 写入持久 `signal_val_`（`:4076-4080`）；`OP_CBRANCH BR_EVENT` 先判 `sat`（`:2669-2676`）；`process_events` 按 `events_.t <= now` 触发（`:4127-4140`） | 早到信号不丢；晚到 GPU 立即通过                                |
| 死锁守卫    | `has_pending_lockstep_launches()` 期间 `force_wake_deadlock` 直接返回（`:4194-4196`）                                                                       | 等待启动的 GPU 不会被误判死锁                                 |
| 数据面     | `MemReq.gseq` 高 32 位为全局 `t`；`stage_horizon` 以全局窗口推进（`:1183-1207`）                                                                                   | 与全局 cycle 一致，不引入本地时间                              |

**结论**：v1 §4.2 的 `time_base_[g]` 不仅不必要，硬加还会破坏 `gseq`/fabric/signal 的全局时间不变量。窗口内「本地周期 c ↔ 全局 T = A_g + c」只是记账恒等式，不需要改流水线。

**必须处理的三个细节**

1. `k_launch_ovh`：首 kernel 现为 `streams[g].launch_at = kernels[0].start_delay_cyc; k_launch_ovh = kernels[0].start_delay_cyc`，`rec.start_cycle = k_start_t`（`:914-918, :984`）。加入偏移后：`launch_at = start_delay_cyc + offset[g]`，但 `k_launch_ovh` 保持 `start_delay_cyc`，让 `arrival_offset` 体现在 `start_cycle − min(start_cycle)` 上。
2. 两处设置 `launch_at`：`advance_streams` 的正常完成推进（`end_t + lcyc`）与 0-CTA kernel 分支（`lt + lcyc`）；多 kernel manifest 时下一 kernel 也要加它自己的 `offset[g]`。
3. 窗口原点：Python 只用相对量，回填 `A_min + C_g_rel`。

### 3.5 频率/时基与 launch overhead

|   |   |   |
| - | - | - |

- `write_lockstep_json`（`main.cpp:805-806`）用整窗单一 `f_eff = effective_freq_ghz(total)` 做 `cyc_to_us`；而 v1 用 `freq_ghz` 换算偏移。**统一规则**：Python 侧以 `effective_freq_ghz` 为准（comm-only 窗口无 MFMA，DVFS 不降频，实测 = 2.1 GHz；仍应在报告写回并断言 `|f_eff − freq_ghz| < 1e-4`，否则把偏移换算改为用读回的 `f_eff` 并标记）。
- **launch overhead**：窗口首 kernel 记一次 launch（`launch_cyc`，4e 现有 5250 cycle = 2.5 µs @2.1 GHz）；116 次 ≈ 0.29 ms/step，decode 不可忽略。计算侧 `strict_op_duration` 必须已含各自 kernel 的 launch（沿用 strict 4c 口径），**comm 的 strict 4c 替换为窗口后不再另计**，避免双计或漏计。
- 账本 `L_g` 以 µs 累加，各窗口用各自 `f_eff` 换算；在报告中记录每个窗口的 `f_eff` 便于审计。

### 3.6 L2/MALL 连续性与层级 residency 反馈

**实测（冷 L2 vs 热 L2，同一条 `L0_attn_allreduce_2stage` trace，tok512，8 GPU cycle）**

| 指标                      | comm-only（冷 L2，新引擎窗口）             | 4e 全层（热 L2，k2）                         |
| ----------------------- | --------------------------------- | -------------------------------------- |
| 时长                      | 463.69 µs（max），per-GPU 343–464 µs | `dur_med 427.12` / `dur_max 510.95` µs |
| L2 hit / IC hit / HBM 行 | 2,119,033 / 786,632 / 23,320      | 2,078,261 / 781,200 / 19,550（+19% HBM） |
| `l2_mall_hit_rate`      | —                                 | 99.32%                                 |

结论：**冷 L2 对 comm 窗口时长影响 <~5%**（prologue 激活读只占访问 ~0.2%，耗时由 peer 搬运主导）；decode tok32 同样同量级（comm-only 33.65 µs vs 4e k2 34.46/42.93 µs）。因此：

- `warm_l2_ranges` 不再作为 Stage 1–2 必需项（保留为可选优化：`{"warm_l2_ranges":[{gpu, addr, lines}]}`，需要定义 tag/dirty/last_use/sharers/fill 状态；注意 `ic_sharers_` 仅在 cycle 模式分配）。
- **但要注意 `apply_lockstep_closed_loop_to_step` 的 L2 反馈来源**：该函数用 4e 报告里的 `l2_mall_hit_rate_pct`（95.8–99.3%，来自全层连续 kernel）替换 `l2_warm_saved_us` 启发式折扣。comm-only 窗口给不出同口径的**层级** residency。二选一：
  - **选项 A（推荐，改动小）**：保留当前 4e 代表性层锁步运行，但**只取 L2/MALL residency 反馈**，不再取 skew（`apply_lockstep` 的 `lockstep_skew_added` 置 0）；这与新窗口共存，无重复计费。
  - **选项 B**：为窗口 manifest 增加 `warm_l2_ranges`，由 strict 4c 的 `output_va_base + lines` 预置；只得到 comm 窗口内的 hit rate，不能直接代表整层 residency，需另建层级模型。

### 3.7 退出对齐与尾差

- `C_g` = GPU g 窗口内完成 cycle（引擎 `records[g].end_cycle`）；`finish_tail = max(C_g) − median(C_g)`（注意现有 summarize 是 `max − min`，需补 median 版）。
- 报告字段：`start_rel_us/end_rel_us` per GPU、`arrival_skew_us = max(start_rel) − min(start_rel)`、`finish_tail_us`、`f_eff`、`launch_cyc_used`。
- `L_g(next) = A_min + end_rel_us[g] + Σ T_compute(next, g)`；step 总耗时 = `max_g L_g`（不是求和）。

---

## 4. C++ 引擎最小改动

> 目标：`--lockstep-manifest` 新增每 kernel 的 `arrival_offset_cyc_by_gpu` 字段；不改流水线/数据面时间语义。

1. **`KernelDispatch`（`hsim_core.h:180`）**
   ```cpp
   std::vector<uint32_t> arrival_offset_cyc_by_gpu; // 空 = 全 0；长度应为 gpus
   ```
2. **manifest 解析（`main.cpp:610-620`）**：读 `arrival_offset_cyc_by_gpu`（数组），长度校验；`main.cpp` 的 JSON 解析器已是自带的 `hsim_io::JVal`。
3. **`run_lockstep` 启动偏移（`hsim_core.h:914-918, 948-982, 1032-1082`）**
   ```cpp
   auto goff = [&](int k, int g) -> uint32_t {
     const auto& v = kernels[k].arrival_offset_cyc_by_gpu;
     return (g < (int)v.size()) ? v[g] : 0u;
   };
   // init / 正常推进 / 0-CTA 分支统一：
   streams[g].launch_at = <base> + goff(k, g);
   // 首 kernel: base = start_delay_cyc; k_launch_ovh 仍 = start_delay_cyc
   ```
   验收：`records[g].start_cycle == offset[g]`（`start_delay_cyc=0`）；`arrival_skew_us == max(offset)/f_eff`；早到 GPU 在 `CBR wait` 上等待、晚到 GPU 到达后立即放行，`ev_timeouts == 0`。
4. **输出（`main.cpp:860-863`）**：`records` 增 `arrival_offset_cycles`、`finish_tail_rel` 所需字段；`f_eff` 已输出。
5. **（可选，Stage 4）`warm_l2_ranges`**：在 `init_hw_state()` 之后、`dispatch` 之前预置 L2 行（tag/ready/last_use/dirty 语义需定义并加单测）。
6. **顺序断言**：`--lockstep-manifest` 仅放 comm kernel 时 `flush_l1` 对每 GPU 生效、L2 从空开始；与现有 `HSIM_CHECK_ORDER` 一致（若启用）。

**回归**：`make check check-order` 保持通过；新增单测覆盖 offset 数组长度不匹配、全零、全非零、单 GPU offset 极大（fast-forward 路径）。

---

## 5. Python 侧改动清单

| 模块/函数                                                                                  | v2 中的角色与改动                                                                                                                                        |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `step_oracle.py` `_sim_layer_mixed` / `eval_step`                                      | 保留 strict per-op 基线；**新增**：返回有序 `layer_op_times`（per-op、per-rank `us_by_rank`），供账本使用；comm 项不再取 `_sim_ep_alltoall` / `_sim_tp_allreduce` 的标量（窗口取代） |
| `step_oracle.py` `_resolve_moe_routing` + `moe_routing.py` `compute_moe_routing_stats` | 扩展返回 per-rank 期望 routed-token 负载向量；保留 `straggler_skew` 作为兼容字段                                                                                     |
| `io_oracle_mixin.py` `_eval_comm_co_4b4c`                                              | 复用其选核（`KernelStore.select_kernel`）、`launch_resolution` 解析、4b 几何；**新增** `comm_window` 路径：解析出 `ctas/waves/loop_iters` → 交给 lift；修正 dtype 传递         |
| `io_oracle_mixin.py` `run_collective_io`                                               | 新窗口中 comm 主值来自窗口结果；strict `max+β·min` 仅作为 fallback                                                                                                |
| `lockstep_layer.py` `lift_real_co_for_lockstep`                                        | 新增 `alltoall_dispatch` / `alltoall_combine` 模板；接收真实 `per_rank_ctas / waves_per_cta / loop_iters`；`payload_bytes_per_rank` 口径按 §3.3                |
| `lockstep_layer.py` `build_default_layer_kernels`                                      | 新窗口不用它；保留用于代表性层 L2 反馈（选项 A）或 fallback                                                                                                             |
| `lockstep_layer.py` `run_lockstep_layer_simulation`                                    | **新增** `run_comm_window_lockstep()`：单 comm kernel manifest + 偏移 + 缓存；输出 per-GPU 窗口报告                                                              |
| `lockstep_layer.py` `apply_lockstep_closed_loop_to_step`                               | 新路径不再叠加 skew；仅保留 L2 折扣替换（选项 A）或整体停用（选项 B）                                                                                                         |
| `lockstep_layer.py` `extract_lockstep_layer_feedback`                                  | 新报告结构：`comm_window_report`（per op/regime：arrival_skew、finish_tail、end_rel、f_eff、payload/几何 provenance、fallback 标记）                                |
| `serving_des.py` / `orchestrator`                                                      | 透传 per-rank token/seq 分布；报告字段与 UI 展示                                                                                                              |

---

## 6. 缓存、收敛性与成本预算

### 6.1 实测单窗口成本（8 GPU，`--fidelity cycle`，`--threads 8`，2026-12-24 实测）

| 场景                                                             | 单 kernel wall                                                 | 仿真时长                                                |
| -------------------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------- |
| decode tok32 allreduce_1stage（`allreduce_rmsnorm_qnt` trace）   | **1.28 s**                                                    | 33.6 µs（per-GPU 32.6–33.65）                         |
| prefill tok512 allreduce_2stage（`allreduce_rmsnorm_qnt` trace） | **33.5 s**                                                    | 463.69 µs（per-GPU 343–464；零到达偏移下 finish 尾差 ≈120 µs） |
| 对照：4e 全层 2 层 × 5 kernel（compute+comm 混合）                       | tok32 5.6 s / tok128 23.2 s / tok256 103.4 s / tok512 298.2 s | 293.8 / 508.0 / 1284.1 / 2034.5 µs                  |

**窗口自身就有不小的 per-GPU finish 尾差**（tok512 在 0 偏移下 G0 974k cycles vs G5 721k cycles），这也说明 `L_g := C_g` 的回填不是形式上的。

### 6.2 缓存键（v2）

```
key = (op_kind, comm_pattern, arch, R, phase, payload_bucket, dtype, topk, ep_n,
       launch_geom_hash,              # (per_rank_ctas, waves_per_cta, loop_iters) 元组
       offset_vec_key,                # 关键：每 GPU 偏移量的量化向量哈希
       fidelity, warm_l2_class)
```

- `offset_vec_key`：对 `arrival_offset_cyc_by_gpu` 做归一化（减去 min）后，每个元素量化到 `Q` cycle（建议 `Q = 64`，约 30 ns @2.1 GHz），取向量哈希。**不要**用标量 `arrival_skew_bucket`：`C_g` 依赖整个偏移向量形状。
- 若 Stage 0 敏感度实验证明 `C_g` 对形状不敏感（仅随 `max(A)` 平移），可退化为 `offset_vec_key = (max_offset_quantized)`，并在报告标注 `linearized_offsets=true`。
- 桶宽/量化误差直接进入 `L_g` 递推，需在报告中记录 `offset_quant_err_us` 与累计误差预算。

### 6.3 收敛性假设（必须先验证，决定成本是否可接受）

- **为什么要紧**：`A_g` 逐层演化（`L_g` 被 `C_g` 回填 + per-rank `T_compute` 叠加），若 116 个窗口的偏移向量互不重复且缓存不命中：
  - decode tok32：116 × 1.28 s ≈ **2.5 min/step**；
  - prefill tok512：116 × 33.5 s ≈ **65 min/step**。
- **假设**：对同一 token 桶、同一层的重复结构（58 个 MoE 层共享同一 op/几何），偏移向量在若干层后进入不动点或被量化到少数几个 key（因为窗口被 barrier 主导，`max(A)` 与 `T_compute` 差异决定形状，固定点由网络动力学收敛）。
- **Stage 0 必须实测**：用 3 dense + 4 MoE 的账本跑一遍，统计 4 个不同偏移向量 key 数量与是否收敛；据此决定：
  - 收敛 → 每 regime 只需少数几个窗口，成本接近 v1 预估；
  - 不收敛 → 改为「代表性层窗口 + 响应面（按偏移形状 × 幅度查表/线性化）」或只对关键层（如最后层）开窗，其它层用 strict/4d 混合。

### 6.4 成本估算（取决于 6.3）

| 情形                    | decode tok32 / step | prefill tok512 / step |
| --------------------- | ------------------- | --------------------- |
| 不缓存、116 个不同 key       | ~2.5 min            | ~65 min               |
| 收敛到 4 个 key（每 regime） | ~5 s                | ~2.2 min              |
| 收敛到 2 个 key           | ~2.6 s              | ~1.1 min              |

当前 4e 全层（2 层代表）单 regime 成本：tok32 5.6 s / tok512 298 s（见 6.1）。因此**只有当收敛到 ≤2–4 个 key 时，全层窗口方案才在成本上优于/接近现状**；否则应退回「代表性层 + 响应面」。这是本方案最大的可行性风险，先于一切编码工作验证。

---

## 7. 正确性与边界

1. **到达偏差**：由 `offset_cyc[g]` 直接体现在全局时间；晚到 GPU 的信号更晚到达，早到 GPU 的 `CBR wait` 被阻塞到最晚到达 + 延迟；无事后系数。
2. **完成尾差**：`C_g` 是各 GPU 真实完成时刻，`finish_tail = max − median`；直接回填到下一阶段到达。
3. **非对称通信**：dispatch/combine 的每 peer payload 可按 `peer_traffic_matrix` 加权，但当前 lift 仅做 `[0.5, 2.0]` 系数缩放；MoE 热点不均衡时误差需评估或改为按 peer 行权重直接分配行数（非 ratio 截断）。
4. **TBO / overlap（不支持，需明确）**：`mori_overlap_mode=serial` 下账本成立；若 `tbo_enabled` + `tbo-sdma` 或 DBA 打开，dispatch/combine 与 attention/shared-expert 并行，单线账本会重复计 comm。v2 范围只支持 serial；若需要，另立多流依赖模型（沿用 `execution_graph.json` 的 `deps`/`stream`）。
5. **连续通信算子**：可在同一 manifest 放多个 comm kernel，但每个 kernel 需独立 `arrival_offset_cyc_by_gpu`；共享全局时钟与 `launch_cyc`。
6. **无通信层**：dense 层（ep8）不进入窗口，`L_g` 仅本地累加，不虚构通信。
7. **fallback**：Catalog 缺 `.co`、几何解析失败、`alltoall` 模板缺失、窗口超时 → 退回现有 strict `4b/4c + 4d + max+β·min` 路径，并在报告标记 `comm_window_fallback=true` 与原因（复用 `missing_comm_ops` 机制），不静默改口径。
8. **已知近似（需在报告中声明）**：
   - per-rank `T_compute` 来自扩展后的解析/统计模型（非逐卡实测）；
   - lift 中 peer 数据搬运是合成 `ST/LD/ATOMIC` 循环（`.co` 仅 prologue/epilogue 指令切片）；
   - 未做 warm L2 时 comm 窗口 prologue 激活读从 L2 变 HBM（实测影响 <~5%）；
   - 偏移量化与缓存分桶误差。

---

## 8. 实施计划与验收


### Stage 0 — Spike（2 天，Go/No-Go 门）

| 步骤 | 内容 | Go 判据 |
|---|---|---|
| S0.1 | C++ 加 `arrival_offset_cyc_by_gpu`（per kernel）+ manifest 解析 + 输出；用 1 个 comm kernel 测 `offset=[0,3000,6000,…]` | `start_cycle==offset`、`arrival_skew` 匹配、`ev_timeouts==0`、晚到 GPU 立即通过已满足的 wait |
| S0.2 | 固定 `max(A)`、改变偏移形状（线性坡 / 单热点 / 两峰 / 零），测 per-GPU `C_g` 敏感度 | 形状引起的 `C_g` 变化 < 2% 窗口时长 → 可用 max 分桶；否则必须向量分桶 |
| S0.3 | 3 dense + 4 MoE 账本模拟（用扩展后的 per-rank 粗略估计或现有 `moe_ctas_by_rank` 分布驱动），统计 `offset_vec_key` 去重数与是否不动点 | 4 个 MoE 层内不同 key ≤ 4（Q=64 cycle）且序列稳定 → 全层窗口可行；否则退回代表性层 + 响应面 |
| S0.4 | 冷 L2 对照（已有：463.69 vs 427–511 µs）与 alltoall 模板 vs 现有 1stage 模板在 tok32 dispatch/combine 的差异 | 差异 < 5% 可先复用 1stage+traffic matrix；否则先写 alltoall 分支 |

> 任一 Go 判据失败：调整方案（响应面/代表性层）而不是硬推；S0 不通过不进入 Stage 1 以后。

### Stage 1 — 引擎（0.5–1 天）

- §4 的 1–4 项；单测 + 现有 `make check check-order` 回归；用 comm-only manifest 验证输出字段（`start_rel/end_rel/finish_tail/f_eff`）。

### Stage 2 — Python 窗口编排（3–5 天）

- `run_comm_window_lockstep()`：选核（KernelStore + 真实 op_name + dtype）→ `launch_resolution` 几何 → `lift_real_co_for_lockstep`（含 alltoall 新模板、`loop_iters`、`payload` 口径）→ manifest → 引擎 → 报告/缓存/fallback 标记。
- dispatch 与 combine 都生成（当前 4e 模板没有 dispatch）。
- 缓存实现：key 按 §6.2；量化误差与 `offset_quant_err_us` 写入报告。

### Stage 3 — L4 账本接入（2–3 天）

- 扩展 `moe_routing` + `_sim_layer_mixed` 暴露 per-rank `layer_op_times`；`StepOracle` 维护 `L_g`；comm 项替换为窗口结果；step 总时延 = `max_g L_g`。
- `apply_lockstep_closed_loop_to_step`：skew 叠加置 0；L2 反馈按 §3.6 选项 A/B。
- 报告：`comm_window_report`（per op/regime：`payload/ctas/waves/loop/f_eff/arrival_skew_us/finish_tail_us/end_rel_us_by_gpu/fallback`）。

### Stage 4 — L2 连续性与 A/B 验证（1–2 天）

- 若选 warm L2 或保留 4e L2 反馈；同语料 A/B 对比现有 `lockstep_layer_report`：per-layer comm 时长、`arrival_skew`、`finish_tail`、`cross_kernel_cache_hit_rate`、step 总耗时；差异需可归因（分解到 skew/纯 comm/L2/keep heuristic 各一项）。

### 总工作量

约 2 周 / 1 人（Stage 0 通过前提下）：引擎 0.5–1 天 + 窗口编排 3–5 天 + per-rank 模型/op 序列 2–4 天 + L4 账本 2–3 天 + 验证 1–2 天。风险主要在 per-rank 模型精度与 §6.3 收敛性，不在引擎。
