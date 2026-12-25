# 当前项目设计与实现缺陷 Review（基线 `main@3aaab4e`）

> 范围：设计架构、数值口径、C++ 引擎、性能成本、兼容性与测试覆盖  
> 结论摘要：对外模式已收敛为 `full-cycle` / `full-fast`，但 `full-cycle` 内部实际叠加了三套模型——strict per-op（4b/4c/4d + `max+β·min`）、Hybrid Comm-Window v3 响应面账本、Stage 4e 跨层 lockstep。新 Comm-Window 并非“逐层逐通信算子全局时钟执行”，而是“代表性层 + 固定 3 锚点响应面 + Python 账本拟合”，存在多处会直接改变数值正确性的缺陷。

---

## 一、正确性与数值口径缺陷（高优先级）

### 1. `ledger_comm_us` 用“两个口径不同的总量相减”，通信时间会被吞掉

`modules/serving/src/step_oracle.py:1606-1612`：

```python
ledger_total_us = max(L)
compute_only_us = n_d * (proj+attn+ffn+glue) + n_m * (...)
ledger_comm_us = max(0.0, ledger_total_us - compute_only_us)
```

- `L[r]` 是按 rank 用 `attn_ratios`、`moe_ratios`（含 `max(0.15, ...)` 截断）累加后的关键路径；
- `compute_only_us` 是“每层标量计算时间”的简单求和；
- 当 DP attention 比例不均、或 MoE 热点 rank 按 `rot = lay_idx % R` 轮转（`step_oracle.py:1587-1598`）时，同一 rank 不会在每层都取到最大值，`ledger_total_us` 的纯计算部分会小于 `compute_only_us`，相减为负 → 被 `max(0, ...)` 截成 0，**整层通信时间被抹掉**；或者把计算口径差错误算进通信。
- 正确做法：按 rank 单独累计 `comm_accum[g]`，或直接从响应面 `window_span_us` / 每 rank 增量求通信，而不是拿两个不同定义的总量相减。

### 2. `comm_window_v3` 整体替换 `tot_comm`，丢失未建模的通信项

`modules/serving/src/step_oracle.py:1864-1869`：

```python
base_comm_us = tot_comm
if cw_res.get("applied"):
    tot_comm = float(cw_res["ledger_comm_us"])
```

账本只建了 `dispatch`、`combine`、`allreduce` 三类响应面，但 `d_layer["comm"]` / `m_layer["comm"]` 里可能还包含：

- QuickReduce 的 `eff_bytes` 压缩、`codec_us`、64 B barrier（`step_oracle.py:545-562`）；账本里 `ar_bytes = ls_tok * H * 2` 用的是未压缩 bf16，且没有 codec/barrier；
- 其他未覆盖的 TP/EP 变体、MoE TP allreduce 计数差异等。

结果是：**启用账本后，strict 路径算出的这些通信开销被整体替换掉，既可能低估压缩收益，也可能丢掉额外 codec/barrier 成本。**

### 3. `megamoe_fused_active` + `comm_window_v3` 会双计 MoE 通信

- `modules/kernel_isa/src/lockstep_layer.py:4286-4297`：MegaMoE fused 分支把 `tot_ffn` 直接替换成 `fused_tot`（FFN+Comm），然后 `continue` 跳过 `tot_comm` 累加；
- `modules/serving/src/step_oracle.py:1902-1903`：在 `comm_window_v3_applied=True` 时**保留账本算出的 `tot_comm`**（其中已含 MoE dispatch/combine）。

两者叠加时，MoE 通信同时进入 `tot_ffn` 和 `tot_comm`。当前测试只覆盖了单独 MegaMoE 替换，没有覆盖它与 `comm_window_v3` 同时生效的组合。

### 4. 响应面按“排序位置”映射 GPU，破坏 rank 身份与非对称性

`modules/kernel_isa/src/comm_window.py:1313-1351`：

```python
order = sorted(range(R), key=lambda g: (rel_a[g], g))
for pos, g in enumerate(order):
    c_rel = max(base_ends[pos], rel_a[g] + min_comm_floor,
                skew + min_barrier_after_max_arr * 0.85)
```

- 只按到达顺序排序，再映射锚点里排好序的完成时间，**假设“到达顺序相同则结果相同”**；但 MoE 的 `peer_traffic_matrix`、xGMI/NUNA port affinity（`_xgmi_port_iod` 依赖具体 src/dst GPU id）、拓扑都不满足 rank 置换不变性。热点 straggler 在 rank 0 与 rank 7 不会等价。
- 固定 3 个锚点：`zero`、`typical` 线性递增、`straggler` 仅最后一个 rank（`comm_window.py:1441-1450`）；不支持任意多热点/中间 rank 热点。
- 锚点之间按排序位置做逐元素线性插值，不同锚点的 skew 形状不同，插值结果不是物理时间；再用 `min_comm_floor = 0.5*min_end`、`0.85` 等魔法系数兜底，可能把真实差异压平或放大。

### 5. 缓存键与分桶存在明显数值误差

`modules/kernel_isa/src/io_oracle_mixin.py:1266-1284`：

- **payload 不是精确值，而是向上取 2 的幂**：`raw_pay` 在 `64KB..64MB` 间翻倍直到 `>= raw`；例如 dispatch `1,605,632 B`（1.53 MiB）→ 按 2 MiB 建面（+30.6%），combine 3.06 MiB → 4 MiB（+30.7%）；而**超过 64MB 时循环条件 `p2 < 64MB` 使 `p2` 停在 64MB**，实际被低估。
- **token 粗桶**：decode `≤64→32`、`>64→128`；prefill `≤512→256`、`>512→512`（`io_oracle_mixin.py:1027-1037`）。decode 小 batch（如 1 token）也按 32 token 建面，launch geometry 与 payload 都可能成倍偏离。
- **缓存键漏了 `typical_skew_us`**（也漏 `skew_factor`、`cal_file/no_cal` 等）：响应面锚点形状由首次调用决定，后续不同 skew 的 step 复用旧面；`fitted_layer_count` 还会在锁内被就地改写。
- 响应面缓存 `_comm_window_surface_cache` / `_comm_window_reports` 无容量上限，且保存完整 `wake_flows`/`counter_buckets`，扫参场景可能持续增长内存。

### 6. 多节点被静默截断为单节点

`modules/serving/src/step_oracle.py:1434` 与 `:1491`：

```python
R = min(max(2, active_gpus), max(2, gpus_per_node))
ep_n = max(2, min(ep_size, R))
```

- `active_gpus=16` 时账本只在 8 卡上建面、跑 `L[0..7]`；跨节点 EP/TP 的 PCIe/NIC/Leaf/Spine 延迟完全不进入通信账本。
- `resolve_comm_window_spec` 里 `kernel_type = "IntraNodeLL" if batch_tokens <= 128 else "IntraNode"`（`comm_window.py:228-231`）也只按 token 数判断，不看 `num_gpus > gpus_per_node`；多节点 launch 几何和传输模型仍按单节点估算。
- 另外 `if m_layer.get("tbo_active")` 直接返回 `applied=False`（`step_oracle.py:1426`），TBO 配置会静默退回 strict+4e，行为不一致。

### 7. `--lockstep-full-grid` 没有传到 Comm-Window v3

- `PipelineConfig.lockstep_full_grid` 只传给 `lockstep_layer`（`orchestrator/pipeline.py:353-359`）；`eval_comm_window_surface()` 虽支持 `rep_cta_per_xcd`，但 `_eval_hybrid_comm_window_ledger` 调用时**没有传该参数**，默认始终 `True`（`io_oracle_mixin.py:1244`）。
- 代表 CTA 缩放本身也有精度风险：`Workgroup.io_scale` 最终量化为 `uint16_t io_scale_x16 = round(io_scale*16)`（`hsim_core.h:1568`），每请求字节按 `io_scale_x16/16` 缩放，再拆成最多 8 个 2-cycle 微 burst（`hsim_backend.h:522-545`）。这不是等价的全网格：忽略了多 CTA 的 MSHR/scoreboard/L1/L2 争用、wave 调度与原子串行化，且 1/16 量化与 burst 拆分是启发式。`--lockstep-full-grid` 无法用于 Comm-Window 的精度对照。

### 8. `apply_lockstep_closed_loop_to_step` 的 L2 命中率 `0.0` 被当成缺省值

`modules/kernel_isa/src/lockstep_layer.py:4278-4280`：

```python
hit_pct = float(k_fb.get("mean_l2_mall_hit_rate_pct", global_ck_hit) or global_ck_hit)
real_l2_save_per_layer = glue_unwarmed * min(0.25, 0.18 * hit_frac)
```

- 若该层真实命中率是 `0.0`，`or global_ck_hit` 会错误回退到全局命中率；
- 即使命中率是 C++ 实测，折扣系数仍硬编码为 `0.18 * hit_frac`、封顶 `0.25`，并非物理推导；且该逻辑与 Comm-Window 账本的 `glue` 口径（`d_pre_max` 使用已扣减 heuristic L2 的 `glue`）存在交叉，容易出现“先扣再补”的误差。

---

## 二、C++ 引擎与内存模型实现缺陷

1. **多 grid 持久模式下 IOD 排队状态被重置**  
   `modules/microarch/src/hsim_backend.h:415-430` 的 `reset_clocks_preserve_tags()` 会 `fill(iod_egress_free_, 0)`、`fill(iod_ingress_free_, 0)` 并 `xcd_io_.clear()`；`main.cpp:1971` 在 `multi_grids` 每 kernel 前调用它，导致跨 kernel 的 IOD 端口占用历史丢失，后一个 kernel 不排队在前一个 kernel 的 IOD 服务之后。L2/MALL 保留但 IOD 排队连续性没有保留。

2. **`d.arrive_t` 的语义与 `fd` 不一致**  
   `modules/microarch/src/hsim_backend.h:633-641`：注释说 `d.arrive_t` 是 one-way fabric + IOD queueing，但赋值用的是 `fd`（topo `submit` 返回的完成时间 + `nuna_pen + iod_q`），且仅当原 `d.arrive_t > 0` 才更新。若 `fd` 是往返/完成时间，则信号到达被高估；若某些请求 `arrive_t` 初值为 0，则不会被拥塞修正。

3. **IOD 带宽按平均链路数，而不是端口物理亲和分布**  
   `links_per_iod = (sim_gpus - 1) / nuna_iods`（如 8 卡 4 IOD = 1.75），而端口映射按 `xgmi_port_iod_n` 的真实分布（MI300X 约 2/2/2/1）；单链路 IOD 会拿到 1.75 倍带宽，双链路 IOD 只有 0.875 倍，端口级带宽失真。且 `iod_q` 是在 `topo_->submit()` 之后直接加到 `fd`，不参与 fabric credit/ECN/PFC/乱序重排，容易与拓扑模型重复计费或顺序不一致。

4. **`run_lockstep` 的 per-kernel IO 时间统计使用累计计数器**  
   `modules/microarch/src/hsim_core.h:1021-1028` 用整个 lockstep 运行的 `gpu_fabric_counters` 的 `first_io_cycle/last_io_cycle`，再 clamp 到当前 kernel 区间；后续 kernel 会把前一个 kernel 的 IO 时间误当成本 kernel 的 first/last IO，影响 Perfetto/comm timeline 与 warp phases 统计。

5. **`arrival_offset` 的边界处理不严格**  
   `goff` 对向量长度不足 R 的 GPU 静默返回 0（`hsim_core.h:914-918`）；`k_launch_ovh = kernels[0].start_delay_cyc` 把 start_delay 记成 launch overhead（`hsim_core.h:925`）；多 kernel 时 `launch_at = end_t + lcyc + goff(k,g)` 将偏移叠加在上一 kernel 结束之后，语义上不是“绝对到达时刻”，与 comm_window 单 kernel 用法不一致且缺少文档/测试。`uint32_t` 周期与偏移在超长 prefill 下存在溢出风险。

6. **`FabricFeedbackBackend` 的 `scoreboard_stall_cycles_` 统计口径**  
   `scoreboard_stall_cycles_ += fd - d.t` 统计的是“fabric 完成时间与旧 d.t 的差值”，不是实际 scoreboard stall 周期，容易在报告中误读。

---

## 三、架构与性能缺陷

1. **三套机制冗余，full-cycle 付了三份成本**
   - strict per-op：`_sim_layer_mixed` 里每个 comm 算子仍会走 `_sim_ep_alltoall` / `_sim_tp_allreduce` → 4b/4c/4d + `max+β·min`；
   - Comm-Window v3：每个 op kind 建 2–3 个锚点，每个锚点是 8 卡 cycle 仿真；decode+prefill × dispatch/combine/allreduce 最多可到 ~18 次 8 卡 cycle；
   - Stage 4e lockstep：仍运行代表性层真实 `.co` 连续锁步，只用于 L2 命中率。
   
   然后账本把 `tot_comm` 整体替换掉，strict per-op 的通信结果只用于 `base_comm_us` 的 delta 展示，**实际物理计算被丢弃**。full-cycle 默认还开着 `with_microscope=True`、`all_loops=True`、`strict_layer_trace=True`、`lockstep_scope="both"`，启动成本很高；而 Comm-Window 响应面只在当前 oracle 进程内缓存，没有跨进程磁盘缓存，每次新 run 都会重建。

2. **single-flight 失败会串行重试**  
   `modules/kernel_isa/src/io_oracle_mixin.py:1286-1369`：owner 构建失败后 `finally` 里 pop inflight 并 `ev.set()`，所有等待线程被唤醒后循环重试，会**依次变成新的 owner 再跑一次失败构建**；如果每次 180s 超时，N 个并发线程就是 N 倍失败成本。没有负缓存/失败广播。

3. **`run_comm_window_lockstep` 的硬编码与错误度量**
   - `freq_ghz = 2.1 if gfx942 else 2.2` 用于把 `arrival_offsets_us` 转成 cycles（`comm_window.py:1098-1106`），但引擎实际使用校准后的 `effective_freq_ghz`，两者不一致时到达偏移本身就有误差。
   - `subprocess.run(..., timeout=180)` 硬编码（`comm_window.py:1188`），与之前 8 卡 cycle 超时放宽的背景冲突；大 payload/full-grid 容易超时，超时后外层 broad except 静默回退。
   - `sim_comm_us = max(ends_us) - max(starts_us) if arrival_skew_us > 1e-6 else max(ends_us)`（`comm_window.py:1218`）在有 skew 时减的是“最后一个到达时刻”，不是 `min(starts_us)` 或 `max(durs_us)`，`pure_comm_us` 与 `delta_vs_measured_pct` 会失真。
   - `routes_path` 若复用同一 `out_dir`，只要 `cw_fabric_routes.json` 已存在就不检查 R/拓扑/架构直接复用（`comm_window.py:1116-1124`）；同一目录并发调用还会互相覆盖 `cw_manifest.json` / `cw_engine_out.json`。

4. **启发式参数散落且绕过校准**  
   `skew` 下限 `max(2.0, min(60.0, max(..., 4.0)))`、`attn_ratios` 下限 0.15、`rot = lay_idx % R`、`min_comm_floor = 0.5*min_end`、`0.85` barrier 系数、`0.18/0.25` L2 折扣、`mid_skew*2.5` 高锚点、`loop_iters` 封顶 32、`ctas = ceil(payload/32KB)`、`kernel_type <=128`、`n_bursts` 最多 8、`kCuBurstStride=2`、`io_scale_x16` 1/16 量化……大部分没有物理推导或校准来源；`calibration.json` 只影响部分引擎延迟，Comm-Window 的很多系数完全绕过校准。

5. **MoE/DP 负载建模仍是启发式，且与实际路由/EPLB 脱节**
   - `_resolve_moe_rank_ratios` 基于 Zipf/order stats 或线性 taper，不是实际 routing plan / expert placement / EPLB 结果；
   - 热点 rank 每层按 `lay_idx % R` 轮转，真实系统里热点专家/热点 rank 往往跨层持续存在，轮转会**人为平均掉跨层尾延迟**；
   - DP attention 的 `attn_ratios` 被按 `i % len` 平铺到 R 个 rank，且同时乘到 `proj/attn/glue` 全部计算上，而真实 DP 倾斜主要影响 attention；
   - `sub_r` TP 子组按 `range(0, len, sub_r)` 连续切分，若 TP 组不是连续 rank 会错组，且余数 rank 会被静默跳过。

---

## 四、兼容性、工程与测试缺陷

1. **文档与 CLI 契约严重脱节**
   - `orchestrator/config.py` 现在只允许 `full-cycle` / `full-fast` 两个 preset，`contracts/schemas.py` 的 `VALID_IO_MODES = ("microarch", "scalar")`；
   - 但 `README.md:30`、`docs/CLI_MANUAL_SIMULATION_GUIDE.md`（208–210、374–383）、`docs/COMMUNICATION_SIMULATION_GUIDE.md`、`docs/ORCHESTRATOR_USAGE.md` 仍在推荐 `--preset fast-des / hybrid-co / deep-cycle / lockstep-layer` 等已删除 preset 和 flow/packet 顶层模式。用户按文档执行会直接报错。
   - 如果外部脚本/CI 依赖这些旧 preset、已删 `legacy_des_cli`/`legacy_e2e_sim`/`tools/*.py` shim 或旧配置 JSON，会全部失效；当前只保留 `full-cycle` / `full-fast`，中间档位缺失，默认 `full-cycle` 又很重，使用体验两极化。

2. **默认配置的成本/语义风险**  
   `PipelineConfig` 默认 `lockstep_layer=True`、`lockstep_scope="both"`、`io_mode="microarch"`、`strict_layer_trace=True`、`with_microscope=True`（`contracts/schemas.py:465-471`、`orchestrator/config.py:25-40`）。默认单点运行就可能触发 4b/4c/4d + 3 锚点 Comm-Window + 4e lockstep + microscope，耗时与内存门槛高；而 `lockstep_layers` 默认仍是 `"representative"`，与提交说明中“默认全层”的表述容易产生理解偏差（需明确文档口径）。

3. **异常吞没与可观测性不足**
   - 新代码中大量 `except Exception`（`comm_window.py`、`io_oracle_mixin.py`、`step_oracle.py`、`pipeline.py` 合计 20 处），`resolve_active_image_catalog_dir` 对损坏 catalog JSON 直接 `pass`，`resolve_comm_window_spec` 对 KernelStore 加载失败静默退回 builtin/synthetic；
   - Comm-Window 失败只记入 `_last_comm_window_error`，账本返回 `applied: False` 后静默退回 strict 路径，最终结果仍能产出，使用者不易发现“Comm-Window 实际未生效”；
   - 3 个锚点构建没有进度上报，`HETEROSIM_PROGRESS` 只覆盖外层 stage，超时/失败难以定位；
   - `CommWindowResponseSurface.evaluate` 的 `eval_count += 1` 在无锁状态下执行，L4 并行评估时存在数据竞争（计数本身影响小，但反映对象非线程安全）。

4. **测试覆盖偏向契约，缺少数值物理验证**  
   新增 `test_comm_window.py`、`test_lockstep_layer.py`、`test_execution_disclosures.py`，但未见针对以下关键路径的测试：
   - `StepOracle._eval_hybrid_comm_window_ledger` 的账本口径/负值/覆盖丢失；
   - `comm_window_v3` 与 `megamoe_fused`、`TBO`、QuickReduce 的组合；
   - 多节点（`active_gpus > gpus_per_node`）Comm-Window；
   - 缓存键 `typical_skew_us`、payload/token 分桶误差、`out_dir` 路由缓存复用；
   - rep CTA 与 `--lockstep-full-grid` 的数值对照；
   - 响应面在非对称 `peer_traffic_matrix` / 不同热点 rank 下的准确性。
   
   因此当前测试能证明“结构/契约可跑通”，但不足以证明数值口径正确。

---

## 五、建议修复顺序

1. **先修账本正确性**：`ledger_comm_us` 改为按 rank 累计通信增量，不再 `ledger_total - compute_only`；`tot_comm` 不要整体替换，按“已覆盖 comm 项替换 + 未覆盖项保留”做分项核算；处理 `megamoe_fused` 与 `comm_window` 双计。
2. **修缓存与分桶**：缓存键补 `typical_skew_us`/`skew_factor`/`cal_file`/`no_cal`/`rep_cta_per_xcd`；payload 改为线性插值或精确值（去掉向上取 2 的幂与 64MB 截断）；token 桶改为连续/插值或至少对齐实际 token；限制缓存容量。
3. **多节点与 full-grid 透传**：去掉 `R = min(active_gpus, gpus_per_node)` 和 `ep_n` 截断，支持跨节点拓扑；把 `lockstep_full_grid` 透传到 Comm-Window，并补 rep CTA vs full grid 校准。
4. **响应面物理化**：不再按排序位置做 rank 置换，保留 rank 身份/拓扑/peer matrix；增加更多锚点或改用“每 GPU 事件曲线”插值；去掉 `0.85`/`0.5` 等魔法系数，或至少标定为可配置校准项。
5. **C++ 后端与并发健壮性**：修 `reset_clocks_preserve_tags` 清 IOD 状态、`arrive_t`/`fd` 语义、per-kernel IO 时间统计、`arrival_offset` 长度/溢出校验；single-flight 失败广播负结果、避免重试风暴；超时改为可配置并与 runner 一致。
6. **清理文档与兼容性**：同步 README/docs 到 `full-cycle/full-fast` 两 preset，补回必要中间档位或迁移说明；明确默认 `representative` 与 full-cycle 成本；补 StepOracle 级交互测试与多节点/缓存回归。
