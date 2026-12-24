# 混合时钟通信窗口锁步设计（Hybrid Comm-Window Lockstep）

> 状态：设计提案（探索稿）  
> 基线：`main@1dfbc6f`（含 lockstep 跨层锁步与 P0/P1 精度不变性能优化）  
> 关联：`docs/CLI_MANUAL_SIMULATION_GUIDE.md`、`docs/COMMUNICATION_SIMULATION_GUIDE.md`

---

## 1. 核心思想：双层时钟 + 通信窗口锁步

**绝大多数算子继续走 strict per-op 的本地时钟；只有通信算子（all-reduce、dispatch/combine）进入 N 卡全局时钟锁步窗口。**

```
时间轴
├─ 计算阶段（绝大多数时间）: 每 GPU 独立本地时钟 L_g，strict per-op 4b/4c/4d 缓存结果
│     L_g += T_compute(op, rank=g)      # 无跨卡同步，可各自推进
│
├─ 通信窗口（仅 allreduce / dispatch / combine）:
│     进入窗口：A_g = L_g                # 本地时钟→全局到达时刻
│     全局时钟 T 推进：fabric / atomic / signal / wait / barrier 全部用 T
│       GPU g 在窗口内的本地周期 c ↔ 全局 T = A_g + c
│     发送: T_send = A_g + c_send
│     到达: T_deliv = T_send + fabric_latency(route)
│     接收: 等待者本地周期推进到 T_deliv - A_r（等价于在收发点对齐本地与全局）
│     退出窗口：C_g = 全局完成时刻; L_g := C_g   # 本地时钟重新对齐到全局
│
└─ 下一个计算阶段：L_g 从 C_g 继续累加，下一通信窗口 A'_g = L_g + T_compute
```

关键点：

- **计算不进入全局锁步**：计算 kernel 用 strict per-op（真实 `.co` + catalog 调优表 + 4b/4c/4d 缓存），按 rank 得到各自的 `T_compute`（MoE 倾斜、TP 对称都自然体现）。
- **通信才进全局时钟**：allreduce / dispatch / combine 以“通信窗口”形式在 N 卡上连续执行，fabric、IF 原子、信号、`CBR wait`、barrier 全部锚定在全局时间 `T`。
- **收发时刻对齐**：GPU g 进入通信窗口时 `A_g = L_g`；退出时 `L_g := C_g`。窗口内任何 send/recv 事件都通过 `T = A_g + c` 与 `c_recv = T_deliv - A_g` 在本地与全局之间换算。

---

## 2. 与当前机制对比

| | 当前 strict per-op | 当前 Stage 4e lockstep | 提议：计算本地 + 通信全局窗口 |
|---|---|---|---|
| 计算算子 | strict per-op（4b/4c/4d，缓存） | 也被放进连续 lockstep（通用模板） | **仍 strict per-op，本地时钟** |
| 通信算子 | 4b/4c + 4d/packet + `max+β·min` 估算 | 代表性层的 5-kernel 通用模板，仅提取 skew/L2 | **通信算子单独进全局时钟窗口，用该 op 的真实 `.co`/字节数/launch 几何** |
| 覆盖范围 | 所有层所有算子 | 默认 1 dense + 1 MoE 代表性层 | 所有层的通信算子（按 op/regime 缓存） |
| 跨卡 skew | 无（用 `phase_share` 等近似） | 有，但来自通用模板 | 有，来自**真实 per-op 通信核 + 上游各卡计算耗时偏移** |
| 重复计费 | `max+β·min` 防双计 | 先剥离启发式 L2 再叠 skew | 通信窗口直接产出通信耗时与到达偏差，**不需要再叠 `max+β·min` 与 `apply_lockstep` skew** |
| 成本 | 低（单卡缓存） | 高（8 卡连续多 kernel） | 中：只对通信 kernel 跑 8 卡，且按 regime 缓存 |

---

## 3. 关键机制设计

### 3.1 计算阶段：strict per-op + 每 GPU 本地时钟账本

在 `StepOracle` / L4 维护每 GPU 本地时钟：

```python
L = [0.0] * R                     # 每个 GPU 的本地时钟 (us)
for op in step_ops:
    if op.is_comm:
        # 进入通信窗口
        A = list(L)               # 每 GPU 到达全局时刻 = 本地时钟
        rep = run_comm_window_lockstep(op, arrival_offsets_us=A, ...)
        for g in range(R):
            L[g] = rep["end_us_by_gpu"][g]   # 退出窗口，对齐到全局
    else:
        # strict per-op：按 rank 取耗时
        for g in range(R):
            L[g] += strict_op_duration(op, rank=g)
```

- `strict_op_duration(op, rank=g)`：直接复用 strict per-op 缓存（`_eval_comm_co_4b4c` 的 4b/4c、4d 或计算核 4c）。计算核按 rank 的差异来自：
  - MoE：`moe_ctas_by_rank` / `moe_straggler_skew` / `routing_plan`（已有 `peer_traffic_matrix`、`moe_ctas_by_rank` 逻辑可复用）；
  - Dense/TP：各 rank 对称，`T_compute` 相同。
- 这一阶段**不需要任何跨卡同步**，也不需要把计算 HTR 提升成全载荷 lockstep 模板。

### 3.2 通信窗口：只跑通信 kernel 的 N 卡全局时钟锁步

每个通信算子（allreduce / dispatch / combine）生成一个**通信窗口 manifest**：

```json
{
  "gpus": 8,
  "kernels": [{
    "name": "mori_ep_dispatch_a2a",
    "role": "comm",
    "co_source": "...gfx942_jit.co",
    "binding_mode": "real_co_static_peer",
    "trace": "comm_dispatch_window.htr",
    "payload_bytes_per_rank": 1605632,
    "arrival_offset_cyc_by_gpu": [0, 120, 340],
    "start_delay_cyc": 0,
    "flush_l1": true,
    "flush_l2": false
  }]
}
```

关键点：

1. **复用 strict 路径的算子选择与几何**：
   - `.co` 选择：复用 `KernelStore.select_kernel(gfx_arch, "mori_comm", dtype, op_name=...)`（allreduce 选 `allreduce_rmsnorm` / `all_reduce.co`；dispatch 选 `mori_ep_dispatch_a2a`；combine 选 `mori_ep_combine_a2a`）；
   - 字节数：用 `step_oracle` 的 `comm_ep_dispatch/combine/tp_allreduce` 公式，不再用 `batch_tokens * hidden_dim * elem_b` 的统一近似；
   - launch 几何：用 4b 已解析的 `launch_resolution`（MORI tuning 的 `block_num/warps`、AITER 的 `block_m/split_k`），不再用 `base_comm_ctas = ceil(msg_bytes/32KB)` 通用公式；
   - HTR 提升：复用 `lift_real_co_for_lockstep()` 的通信分支（prologue/epilogue 真实 `.co` + peer `ST/LD/ATOMIC signal` + `CBR wait` + full payload 行数），但把 `payload_bytes_per_rank`、`per_rank_ctas`、`waves_per_cta`、`loop_iters` 换成该 op 的真实值，并支持 `alltoall`（dispatch/combine）与 `allreduce_1stage/2stage` 两种模式。

2. **每 GPU 到达偏移**：
   - `arrival_offset_cyc_by_gpu[g] = round((A_g - min(A)) * freq_ghz * 1000)`；
   - 全局窗口从 `min(A)` 对应的 cycle 开始，GPU g 在自己的 `arrival_offset` 时刻才启动通信 kernel；
   - 提前到达的 GPU 先发数据/先等信号；晚到的 GPU 在其到达时刻才发信号 → 自然产生 barrier 到达偏差，而不是事后加 `arrival_skew` 修正。

3. **全局时钟语义**：
   - 通信 kernel 内每条指令的本地周期 `c` 映射到全局 `T = A_g + c`；
   - 远端 `ST/ATOMIC` 在 `T_send = A_g + c` 发出，fabric 模型在 `T_deliv = T_send + fabric_latency` 完成；
   - 接收端 `CBR wait` 的唤醒条件用全局 `T_deliv` 判定，其本地周期推进到 `T_deliv - A_r`（等价于接收时刻本地时钟对齐全局）；
   - 信号写入仍保持“真实到达周期 `d.t` 才 `schedule_signal`”的因果语义（现有 `hsim_core.h` 已有）。

4. **退出对齐**：
   - GPU g 的通信 kernel 最后一条 `EXIT` 在全局 `C_g` 完成；
   - 更新 `L_g := C_g`，本地时钟与全局时钟在完成点重新对齐；
   - 下一计算阶段从 `C_g` 继续，下一通信窗口的 `A'_g = L_g + T_compute` 自动携带上一窗口的 finish tail 与计算倾斜。

### 3.3 时钟对齐公式汇总

| 时刻 | 全局时间 | GPU g 本地周期 |
|---|---|---|
| 进入窗口 | `A_g = L_g` | `c = 0`（通信 kernel 起点） |
| 窗口内执行 | `T = A_g + c` | `c` |
| 发送 | `T_send = A_g + c_send` | `c_send` |
| 到达 | `T_deliv = T_send + fabric_lat` | — |
| 接收/唤醒 | `T = T_deliv` | `c_wake = T_deliv - A_g`（本地时钟推进到该值） |
| 退出窗口 | `C_g` | `L_g := C_g` |

跨窗口累积：

```
L_g(next) = C_g + T_compute(next, g)
A_g(next comm) = L_g(next)
```

因此 `arrival_skew = max(A_g) - min(A_g)` 和 `finish_tail = max(C_g) - min(C_g)` 都是全局时钟上的物理量，不需要 `apply_lockstep_closed_loop_to_step` 再乘系数/加 heuristic。

---

## 4. C++ 引擎需要的最小改动

现有 `run_lockstep()` 已经具备“单进程多 GPU + 每 GPU kernel stream + 全局 `cycle` 窗口 + fabric + 事件等待”。需要补：

1. **`KernelDispatch` 增加每 GPU 起始偏移**：
   ```cpp
   std::vector<uint32_t> arrival_offset_cyc_by_gpu; // 空 = 全 0
   ```
   `launch_gpu_k(g, k, t)` 的启动条件从 `now >= st.launch_at` 改为 `now >= st.launch_at + offset[g]`；`start_cycle` 记录为实际启动时刻 `A_g`。

2. **每 GPU 时间基 `time_base_[g]`**：
   - 现有 `run_window(x, cycle, end)` 对所有 XCD 用同一个 `t`；
   - 改为：对 GPU g 的 XCD，内部流水线周期 `t_local = t_global - time_base_[g]`（`time_base_[g] = A_g`），而 `MemReq` 的 `gseq`/fabric 事件使用 `t_global`；
   - `CBR wait` 的 `ev_wake_t`/`ev_deadline` 存全局时刻，判断时用 `t_global`；`W.reg_ready`、`mshr` 等本地流水状态用 `t_local`；
   - 或更简洁：通信窗口内各 GPU 的 `Simulator` 共享 `SimContext` 的全局时钟，但 wave 状态用 `t_local`；事件/信号表全部用全局时刻。

3. **通信窗口模式**：
   - `--lockstep-manifest` 已可只放 comm kernel；增加可选 `"mode": "comm_window"` 或直接用 `arrival_offset_cyc_by_gpu` 字段识别；
   - 窗口结束输出每 GPU `start_us/end_us`（全局）、`arrival_skew_us`、`finish_tail_us`、`stall_event`、`remote_lat`、`wake_flows`（现有 `write_lockstep_json` 已有 records/wake_flows，补每 GPU start/end 即可）。

4. **L2/MALL 连续性（可选但建议）**：
   - 计算阶段不进全局窗口，因此 comm 窗口默认 L1 flush、L2 冷启动会丢跨 kernel 命中；
   - 方案：由 strict 计算核的 4c 结果给出输出 VA 区间与行数（`output_va_base + lines`），在 comm 窗口 manifest 里加 `"warm_l2_ranges": [{gpu, addr, lines}]`；引擎启动 comm kernel 前把这些行以“温热”状态预置进 L2/MALL（或按 strict 4c 的 L2 footprint 比例预置），使 comm 窗口内对激活的 `LD` 能真实命中；
   - 若不想改引擎，也可保留当前 `apply_lockstep_closed_loop_to_step` 的 L2 替换规则，但只用于 L2 命中率项，不再用于 skew。

---

## 5. 与现有代码的衔接点

| 现有模块/函数 | 新方案中的角色 |
|---|---|
| `step_oracle.py` `_sim_layer_mixed` / `_sim_tp_allreduce` / `_sim_ep_alltoall` | 计算阶段 strict per-op 基线；产出 `io_meta`、`b`、每 rank 计算耗时 |
| `io_oracle_mixin.py` `_eval_comm_co_4b4c` | 复用其 `.co` 选择、4b `launch_resolution`、4c `T_local`；新方案中可作为 comm 窗口的 HTR 来源与 fallback |
| `io_oracle_mixin.py` `_eval_microarch_io` | 4d 结果保留用于 packet/sync 对照或非 comm 场景；新方案中 comm 窗口取代 `T_fabric + max+β·min` 作为主值 |
| `lockstep_layer.py` `lift_real_co_for_lockstep` | 复用通信 `.co` 提升逻辑，但改为 per-op 真实 `payload_bytes_per_rank`、`per_rank_ctas`、`waves_per_cta`、`loop_iters` 和 `alltoall` 模式 |
| `lockstep_layer.py` `run_lockstep_layer_simulation` | 可新增 `run_comm_window_lockstep()`（只放 comm kernel + arrival offsets），取代 `build_default_layer_kernels` 的全层 5-kernel 模板 |
| `lockstep_layer.py` `apply_lockstep_closed_loop_to_step` | 新方案中 skew 不再由这里加；只保留 L2 折扣替换（或完全由 comm 窗口 warm L2 取代） |
| `hsim_core.h` `run_lockstep` / `launch_gpu_k` / `run_window` | 增加 `arrival_offset_cyc_by_gpu` 与每 GPU `time_base_`；其余全局时钟/事件/fabric 复用 |
| `comm_htr_builder.py` / `io_modeling_studio.py` | 可保留用于无 Catalog 时的 fallback / 4d 对照，不再是主路径 |

---

## 6. 缓存与性能预算

通信窗口的缓存键建议：

```
(op_kind, arch, R, phase, tok_bucket, b_bucket, dtype, topk, ep_n,
 launch_resolution_hash, arrival_skew_bucket, fidelity, warm_l2_class)
```

- `arrival_skew_bucket` 按 skew 量化（例如 0/0.25/0.5/1.0/2.0 µs 或相对计算耗时的 5%/10%/20%），避免每个 layer 重跑；
- 计算阶段全部走 strict per-op 缓存，不增加 8 卡成本；
- 每个通信窗口只跑**单个通信 kernel**（不是整层 5 个 kernel），且只在 cycle 精度验收时开 `fidelity=cycle`；扫参阶段可先用 `fast` 或查缓存；
- 相比当前 full-cycle：省掉了 4e 代表性层的全层模板运行与 `apply_lockstep` 事后修正，也省掉了 4b/4c + 4d + `max+β·min` 的重复组合；comm 窗口直接给最终 comm 延迟与 skew。

---

## 7. 正确性与边界

- **到达偏差**：`A_g = L_g` 由上游计算/上一通信窗口的完成时间决定，晚到的 GPU 在全局时间上更晚发信号，早到 GPU 的 `CBR wait` 被全局信号时间阻塞 → 物理正确，无需事后 `arrival_skew` 系数。
- **完成尾差**：`C_g` 是各 GPU 通信 kernel 的真实全局完成时刻，`finish_tail = max(C_g) - median(C_g)` 直接可用于下一阶段到达偏移。
- **非对称通信**：dispatch/combine 每个 peer 的 `payload` 可按 `peer_traffic_matrix` 加权（复用现有逻辑）；allreduce 对全部 peer 对称。
- **多通信算子连续**：dispatch 与 combine 之间有 compute，各自独立窗口；若两个通信算子之间没有计算（罕见），可在同一 manifest 里放两个 comm kernel，共享全局时钟，避免重复 launch gap。
- **无通信的层**（如 DP 复制 dense）：不进入 comm 窗口，仅本地时钟累加，不虚构通信。
- **fallback**：Catalog 缺 `.co` 或通信窗口超时，退回现有 strict per-op 的 `4b/4c + 4d + max+β·min`，并标记 `comm_window_fallback`，不静默改变口径。

---

## 8. 建议实施顺序

1. **阶段 1（引擎）**：`run_lockstep` 支持 `arrival_offset_cyc_by_gpu` 与每 GPU `time_base_`；验证单 comm kernel 在不同 arrival offset 下的 `start_us/end_us/arrival_skew` 与“本地时钟=全局时钟偏移”公式一致。
2. **阶段 2（Python 通信窗口）**：新增 `run_comm_window_lockstep()`，复用 `KernelStore` 选核 + 4b `launch_resolution` + `lift_real_co_for_lockstep` 通信提升，产出 per-GPU 窗口报告与缓存。
3. **阶段 3（L4 接入）**：`StepOracle` 维护 `L_g` 账本；通信算子改用通信窗口结果，计算算子保持 strict per-op；输出 `comm_window_report`（`arrival_skew/finish_tail/per_gpu_end`）替代 `apply_lockstep` 的 skew 叠加。
4. **阶段 4（L2 连续性）**：加入 `warm_l2_ranges` 或保留 L2 命中率替换；与现有 `lockstep_layer_report` 做 A/B 对比（同语料、逐字段验证）。
