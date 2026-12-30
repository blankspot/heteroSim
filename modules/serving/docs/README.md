# Layer 4 (`serving`) 设计与使用指南

## 1. 模块职责与边界

`modules/serving` 负责**单节点及多节点多 GPU（含 EP/PP 与 PD 分离集群）服务级调度、KV Cache 块池管理、投机解码与端到端推理指标（TTFT / TPOT / ITL / Interactivity / Throughput）仿真**，并承载面向 SGLang / vLLM 实测数据的 8 轴对齐回归套件。

- **负责**：
  - 请求状态机与分 DP Rank KV 块池管理（`kv_cache.py`：`Request`, `KVCachePool`, `DPClusterKVCache`，支持 Radix/APC 前缀命中与 `retract_batch` / `recompute_lifo` 抢占）；
  - 单步前向时延评估（`step_oracle.py`：`HeteroSimStepOracle`，支持 `ExecutionGraph` 逐节点执行、只读消费 `OperatorOracle.kernel_lock` 锁定的 `.co` 与分阶段信息（保持 R-09 零跨层 import）、Stage 4e 锁步层反馈接入、QuickReduce 1 MB 阈值压缩、MoRI TBO 重叠、HIP Graph 分桶、Host Overlap Scheduler 与 ATOM/TileLang 后端透传）；
  - 可选 M3 分段代理加速（`step_surrogate.py`：`PiecewiseStepSurrogate`，默认关闭，启用时严格披露 `l4.accel.m3_piecewise_surrogate`）；
  - 双模式服务引擎：`cycle`（`des_engine.py`：`SingleNodeServingDES`）与 `fast`（`fast_engine.py`：`SteadyStateServingModel`）；
  - 多节点 PD 分离（`pd_disagg.py`：`DisaggregatedPDServingModel`，含经 `L2IoEngine` 评估的 `kv_network` 明细）；
  - 统一契约驱动（`engine.py`）、分析器（`analyzer.py`）与 8 轴对齐套件（`alignment_suite.py`）。
- **不负责**：底层 GPU 指令流水线、`.co` 反汇编与互联仿真（经 `contracts.OperatorOracle` 注入）；框架镜像与启动参数提取（由上游 `FrameworkBundle` 提供）。

---

## 2. 目录结构

```text
modules/serving/
├── src/
│   ├── kv_cache.py          # Request, KVCachePool, DPClusterKVCache
│   ├── moe_routing.py       # Zipf + EPLB + 多项顺序统计量 MoE 路由负载偏斜模型
│   ├── step_oracle.py       # HeteroSimStepOracle（混合 Prefill+Decode 单步评估与 Stage 4e 接入）
│   ├── step_surrogate.py    # 可选 M3 PiecewiseStepSurrogate（5% 随机精确审计 + 熔断）
│   ├── des_engine.py        # cycle 模式：SingleNodeServingDES（含节流 progress_cb 实时进度）
│   ├── fast_engine.py       # fast 模式：SteadyStateServingModel 稳态平均场模型
│   ├── pd_disagg.py         # DisaggregatedPDServingModel（多节点 PD 分离与 KV RDMA 传输）
│   ├── engine.py            # run_serving_simulation 统一契约驱动
│   └── alignment_suite.py   # 8 轴全维度对齐回归套件（Axis 0–7）
├── cli.py                   # 独立 CLI 入口（消费 FrameworkBundle JSON）
├── analyzer.py              # 独立结果分析与 cycle vs fast 对比
└── tests/                   # test_serving.py, test_l4_piecewise_surrogate.py,
                             # test_step_oracle_lockstep.py
```

---

## 3. 核心机制

### 3.1 双模式（`cycle` vs `fast`）

| 维度 | `cycle` 模式（`SingleNodeServingDES`） | `fast` 模式（`SteadyStateServingModel`） |
| :--- | :--- | :--- |
| **仿真机理** | 逐请求到达（闭环 / 开环 Poisson）、DP 路由（`round_robin`/`shortest_queue`/`minimum_tokens`/`cache_aware`）、块级 KV 分配与抢占、Chunked/Mixed Prefill、MoE 偏斜与 MTP 采样、EPLB 周期重平衡；内置节流 `progress_cb` 输出点内实时进度驱动 ETA | 平均场稳态模型：仅调用代表 Decode 步 + Prefill/Mixed 块步，结合物理 KV 容量墙、DP Straggler、期望 MTP 接受步数与 Little's Law 推导稳态指标 |
| **适用场景** | 精确评估排队尾延迟（P99 ITL/TTFT）、抢占行为与调度策略 | 大规模并发/配置扫参、实时 What-If 探索 |

### 3.2 `HeteroSimStepOracle`（全锁步单真源）与可选 M3 `PiecewiseStepSurrogate`

- `step_oracle.py`：
  - 当开启 `lockstep_layer=True`（`--preset full-cycle` 默认开启）时，`_eval_step_exact()` 直接通过 R-09 DI 接口 `oracle.eval_full_lockstep_step()` 以多流全锁步为**唯一真源**，彻底移除旧版“单卡孤立逐算子仿真 + 事后锁步修补”双轨缝合（零单卡算子调用，锁步失败立即 fast-fail 抛出 `RuntimeError`）；`des_engine.py::_prewarm_steady_state_caches()` 按 `(phase, tok_bucket, kv_bucket, use_mtp)` 组合键并行 LPT 预热稳态桶。
  - 当 `lockstep_layer=False`（`--preset full-fast` 解析探索模式）时，使用轻量解析算子路径以支持亚秒级扫参。
- `step_surrogate.py`（默认关闭）：按显式硬件/框架不连续节点（HIP Graph 分桶、`oneshot` 阈值）切分特征空间，仅在平滑单元内做插值（绝不跨结或外推），通过 5% 确定性随机精确审计与动态熔断保障 ≤1% 误差，记录披露项 `l4.accel.m3_piecewise_surrogate`。

### 3.3 PD 分离 `kv_network` 明细

`DisaggregatedPDServingModel.run()` 默认附带 `kv_network` 字段（经 `L2IoEngine` 的 `pd_kv_transfer` 按 1 MiB 分块在共享 `SystemTopology` 上评估 prefill GPU → decode GPU 传输，返回 `total_us`/`exposed_io_us`/`latency_p99_us`/`bottlenecks`/`top_links`/`topology_summary`）；`recommend_pd_split()` 批量搜索时自动关闭以控制开销。

---

## 4. CLI、8 轴对齐套件与验证

### 4.1 独立 CLI

```bash
# 1. 消费 Layer 3 产物，以 cycle (DES) 模式运行
python3 -m modules.serving.cli \
  --mode cycle --oracle-mode fast --bundle runs/fg_bundle.json \
  --concurrencies 9 17 28 --isl 8192 --osl 1024 \
  --out runs/sv_cycle.json --analyze

# 2. 以 fast (稳态) 模式亚秒级扫参
python3 -m modules.serving.cli \
  --mode fast --oracle-mode fast \
  --profile inferencex_dsr1_mi300x_sglang_v0519 \
  --model deepseek-r1-671b --gpu mi300x --parallel ep8 \
  --concurrencies 4 9 17 28 64 128 --analyze

# 3. 对比 cycle 与 fast 模式
python3 -m modules.serving.cli --mode cycle --oracle-mode fast --concurrencies 9 17 28 --compare-modes --report-md runs/sv_compare.md
```

主要参数：`--mode`（`cycle|fast`）、`--oracle-mode`（`fast|cycle`）、`--microarch-mode`（`fast|cycle`）、`--bundle`、`--profile`/`--model`/`--gpu`/`--parallel`、`--concurrencies`、`--workload-mode`（`closed-loop|open-loop`）、`--qps`、`--num-requests`、`--isl`/`--osl`、`--prefix-hit-rate`、`--mtp-k`/`--mtp-alpha`、`--seed`、`--out`/`--report-md`、`--analyze`、`--compare-modes`。

### 4.2 8 轴全维度对齐回归套件（Axis 0–7）

```bash
python3 modules/serving/src/alignment_suite.py --mode analytic --serving-mode cycle --out-dir runs/align_des
python3 modules/serving/src/alignment_suite.py --mode analytic --serving-mode fast --out-dir runs/align_fast
python3 modules/serving/src/alignment_suite.py --mode analytic --fast-axis2 --out-dir runs/align_smoke
```

> `--serving-mode cycle/fast` 作用于 Axis 1–5（Axis 6–7 使用稳态/PD/单步模型）。未选中轴报告为 `SKIPPED`；仅当 8 轴全选且全部通过时 `overall_accuracy_ok=true`（含 `--fast-axis2` 的 `SMOKE` 运行报告为 `INCOMPLETE`）。各轴详细门控与调参手册见 [docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md)。

### 4.3 单元测试

```bash
make test-serving
python3 -m unittest modules/serving/tests/test_step_oracle_lockstep.py modules/serving/tests/test_l4_piecewise_surrogate.py
```

---

## 5. Code Review 检查清单

1. **Oracle 抽象隔离**：`step_oracle.py` 仅调用 `OperatorOracle` 协议，不得直接调用 `subprocess` 或 `heterosim_cpu`。
2. **双模式 Schema 一致性**：`SingleNodeServingDES.run()` 与 `SteadyStateServingModel.run()` 必须返回一致字段集（由 `test_serving.py` 强校验）。
3. **关键物理单调性**：并发升高时 Interactivity 单调下降、总吞吐在 KV 墙前单调上升、MTP 带来正向加速、QuickReduce 满足 `INT3 > INT4 > NONE`（`ar_bytes >= 1 MB`）。

---

## 深度实现解析：L4 Serving 离散事件仿真（DES）与高并发批调度机制（整合自 Full-Cycle 深度文档）

L4（`modules/serving/src/`）负责在真实框架调度语义下模拟请求到达、准入控制、KV 分页与前缀复用、重计算抢占、批步推进与指标聚合。`cycle` 模式对应 `SingleNodeServingDES`（`des_engine.py`），多节点 PD 分离对应 `DisaggregatedPDServingModel`（`pd_disagg.py`）。

### 2.1 请求生命周期与稳态窗口聚合

```mermaid
stateDiagram-v2
    [*] --> Arrived: "未来到达堆 pop (closed-loop 并发补货 / open-loop 泊松到达)"
    Arrived --> Waiting: "dp_lb_policy 选定 dp_rank, 检查 prefix eviction miss"
    Waiting --> Prefill: "can_admit() 且 ensure_request_blocks() 通过"
    Prefill --> Prefill: "Chunked Prefill 推进 chunk_budget (剩余 > 0)"
    Prefill --> Decode: "prefilled_tokens >= isl (记录 TTFT 与首 token)"
    Decode --> Decode: "MTP/EAGLE 投机采样发射 emit tokens, 记录逐 token ITL"
    Prefill --> Preempted: "统一预算/KV 不足触发抢占"
    Decode --> Preempted: "KV high_watermark 溢出 (recompute_lifo / retract_batch)"
    Preempted --> Waiting: "释放私有 KV & 减共享 refcount, 保留 generated_tokens, 插回队首"
    Decode --> Completed: "generated_tokens >= osl, 释放 KV 并触发 closed-loop 新请求"
    Completed --> [*]
```

- **稳态窗口无偏统计**（`des_engine.py:303-305, 650-715`）：当 `completed` 达到 `warmup_reqs` 时开启 `[win_start_ms, win_end_ms]`，在进入 drain-tail 前关闭，避免排空尾部低并发拉低吞吐或扭曲并发度。
- **核心输出指标口径**（`des_engine.py:678-790`）：
  - `ttft_p50_ms / p90 / p99`：稳态窗内完成请求的 `first_token_ms - arrival_ms` 向上取整分位数。
  - `itl_mean_ms / p50 / p90 / p99`：每次 Decode 步按 `emit` 均分 `(t_now - last_token_ms) / emit`，写入 `array('f')` 紧凑缓冲（总样本超 `2,000,000` 时按均匀 `stride` 下采样以压制内存峰值，Round 12/13 实测 `C=4096` 稳态 `peak_rss` 仅 `36.4–72.5 MB`）。
  - `interactivity`：`1000.0 / mean_itl`（tok/s/user）。
  - `out_tok_s_gpu` / `tot_tok_s_gpu`：稳态窗产出 token /（输入+产出 token）除以 `(wall_s × world_size)`。
  - 附加诊断：`graph_hit_pct`、`piecewise_pct`、`graph_replay_steps`、`eager_fallback_steps`、`preemptions`、`recomputed_tokens`、`peak_kv_pct`、`dp_imbalance_ratio`、`moe_straggler_skew`、`avg_comm_share_pct`。

### 2.2 `des_engine.py` 迭代调度主循环与策略差异

- **输入**：`mode`（`closed-loop|open-loop`）、`concurrency` / `qps`、`num_requests`、`isl` / `osl`、`workload_dist`（`fixed|inferencex|gamma`）、`prefix_hit_rate`、`warmup_reqs`。
- **内部实现要点**：入口先做**最小请求 KV 可容纳性快速失败校验**（`des_engine.py:165-183`），防止死循环。支持两种真实框架调度语义：
  - `unified_chunked`（vLLM V1 风格）：**Decode-First** 保护 ITL，剩余 token 预算先给运行中 Chunked Prefill，再准入等待队列；默认关闭动态 `new_token_ratio`。
  - `prefill_prioritized_chunked`（SGLang 风格）：**Prefill-First** 保护 TTFT，配合 `dp_attn_sync_mode="mode_align"`（任一 rank 跑 prefill 且未开 mixed-chunk 时全体对齐，确保纯 Decode 步保持 100% Full HIP Graph）与动态 `new_token_ratio`（健康时每步 `-0.005` 衰减至 `min_new_tok_ratio`，发生抢占时 `+0.15` 抬升至上限 `1.0`）。

```python
# des_engine.py::SingleNodeServingDES.run() 主循环精简伪码
while len(completed) < num_requests:
    # 1. 推进到达堆：按 dp_lb_policy (round_robin|shortest_queue|minimum_tokens|cache_aware) 分派 dp_rank
    while future_arrivals and future_arrivals[0].arrival_ms <= t_now:
        req = heappop(future_arrivals)
        req.dp_rank = _select_dp_rank(req, dp_ranks, running_map, waiting, rr_counter)
        if prefix_cache_enabled and kv_cluster.pool(req.dp_rank).consume_eviction_miss(req.prefix_group):
            req.prefilled_tokens = 0   # 该前缀曾被 LRU 驱逐，退回完整 prefill
        waiting.append(req)

    if win_start_ms is None and len(completed) >= warmup_reqs:
        win_start_ms = t_now
    if queue_policy == "lpm" and waiting_dirty:
        waiting.sort(key=lambda r: (0 if r.preempt_count > 0 else 1, -r.prefix_hit_tokens, r.arrival_ms))

    # 2. 按独立 per-DP-rank 调度器分配本步 Decode / Prefill 批次
    if policy == "unified_chunked":
        # vLLM V1: Decode 优先 -> 运行中 Prefill -> 新准入 Waiting
        schedule_decode_first_per_rank(per_rank_budget, kv_cluster, running_map, waiting)
    else:
        # SGLang: 新准入 Waiting -> 运行中 Prefill -> (mode_align 门控下) Decode
        schedule_prefill_first_per_rank(per_rank_budget, kv_cluster, running_map, waiting)

    # 动态 new_token_ratio 负反馈控制（SGLang 默认开启）
    if dynamic_new_tok_ratio:
        cur_new_tok_ratio = min(1.0, max(init_r, cur_new_tok_ratio + 0.15)) if any_retract else max(min_r, cur_new_tok_ratio - 0.005)

    if pf_tokens_step == 0 and dec_seqs_step == 0:
        handle_deadlock_or_preempt_victim_or_jump_arrival()

    # 3. 经 StepOracle（或可选 M3 Surrogate）评估单步耗时
    step_info = oracle.eval_step(
        dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank,
        avg_dec_kv, avg_pf_kv, skew_factor=_sample_skew(...), rank_pf=rank_pf, rank_dec=rank_dec,
    )
    dt_ms = step_info["step_ms"] + (eplb_overhead_ms if eplb_due else 0.0)
    t_now += dt_ms

    # 4. 推进 Prefill（重计算不覆盖 first_token_ms 与 last_token_ms，以真实体现抢占 ITL 尖峰）
    advance_prefills(scheduled_prefills, t_now, in_steady_window)
    # 5. 推进 Decode（随机 MTP 接受步长: eff_alpha = min(0.97, 1 - (1 - alpha)^sqrt(topk))）
    finished = advance_decodes(active_decodes, step_info["use_mtp"], t_now, in_steady_window)
    # 6. 退休请求、释放 KV、closed-loop 补货新请求并检查稳态窗结束
    #    并按节流间隔回调 progress_cb() 上报点内实时进度，驱动 UI 单调 ETA（totalEtaS >= pointEtaS）
    retire_and_respawn(finished, kv_cluster, t_now, in_steady_window)
```

### 2.3 Paged KV Cache、MoE 路由倾斜与 PD 分离路径

1. **Paged KV Cache 与前缀复用**（`modules/serving/src/kv_cache.py`）：
   - `Request`（`kv_cache.py:13-53`）使用 `dataclass(eq=False)` 区分私有块 `kv_blocks_held` 与共享前缀引用 `shared_prefix_group`/`shared_prefix_blocks`；发生抢占时设 `recompute_target_tokens = isl + generated_tokens`，保留已流式输出的 `generated_tokens`。
   - `KVCachePool`（`kv_cache.py:55-225`）以 `total_blocks = max_tokens // block_size` 和 `high_watermark`（默认 `0.95`）管理单 DP Rank 物理显存：共享前缀采用 `refcount` 保护与 `last_touch` LRU 驱逐；被驱逐的 `prefix_group` 记录进 `_evicted_prefix_groups`，后续同组请求通过 `consume_eviction_miss()` 触发真实 Cache Miss。
   - `DPClusterKVCache`（`kv_cache.py:228-295`）为每个 DP Rank 维护独立 `KVCachePool`，真实刻画分片碎片、前缀亲和与跨卡不均衡；准入 `can_admit()` 预留 `rem_gen × new_token_ratio × 0.15 × conservativeness` 增长余量。

2. **8 卡 EP8 路由倾斜与 Persistent 缓解**（`modules/serving/src/moe_routing.py` + `step_oracle.py:904-1095`）：
   - 零经验拟合参数：专家热度服从 Zipf 幂律 $p_r \propto r^{-\alpha}$（默认 $\alpha=0.45$）。
   - **无 EPLB 静态放置**（`moe_routing.py:239-294`）：使用有限总体方差修正（FPC）与热点专家硬下界 $p_{\text{hot}}$ 计算最重 GPU 载荷份额 $p_{\max}$。
   - **EPLB 动态均衡**（`_eplb_pack_slots()`，`moe_routing.py:114-169`）：精确复现 DeepSeek-V3 贪心比例复制（选 $\arg\max_r p_r/m_r$ 放置 $R$ 个冗余槽位）+ 容量受限 LPT（Longest-Processing-Time-first）装箱。
   - **极值 Straggler 顺序统计**：采用 Acklam 有理逼近（误差 `< 1.15e-9`）与 Blom 正态次序统计量 $E[\max(Z_1,\dots,Z_{k_{\text{eff}}})]$ 给出瓶颈卡 `bottleneck_tokens`、`active_exp_local` 与连续 `straggler_skew`。
   - **Persistent MoE 有界缓解**（`step_oracle.py:904-964, 1069-1095`）：`wave_quantized` 因子为 `1.0`；仅当活跃 MoE 路径确认启用 `persistent_tile`（如 FlyDSL tile 流水线）或 `persistent_ticket` 时，对超出 `1.0` 的倾斜尾部分别乘以 `0.65` 与 `0.55`（下限钳位 `0.35`），即 $\text{skew}_{\text{mit}} = 1 + (\text{skew}_{\text{raw}} - 1) \times f$，并强制记录 `l4.moe_persistent_straggler_mitigation` 披露。

3. **PD 分离路径**（`modules/serving/src/pd_disagg.py`）：
   - 当 `--deployment-mode pd_disaggregated` 时启用 `DisaggregatedPDServingModel`，拆分为独立 Prefill Pool（`num_p_inst × prefill_parallel`，关闭 MTP）与 Decode Pool（`num_d_inst × decode_parallel`，纯 Full HIP Graph 零 Prefill 阻塞）。
   - `compute_kv_transfer_bytes()`（`pd_disagg.py:42-56`）精确计算 MLA（`L × ((kv_lora + qk_rope) × kv_bpe + dsa_idx)`）或 GQA KV 字节量，并委托给注入的 L2 `OperatorOracle.run_collective_io(..., mode="pd_kv_transfer", protocol="rdma")` 执行逐网卡导轨（1 NIC/GPU）流级/包级仿真，支持 `layer_pipelined`（仅暴露最后 1 层 RTT 尾延迟）与 `bulk` 两种模式。
   - 三级流水线流量守恒：$\lambda_{\text{cluster}} = \min(\lambda_P, \lambda_{\text{KV}}, \lambda_D)$，同步导出 `prefill_util`/`kv_rdma_util`/`decode_util` 与 `bottleneck_stage`，并提供 `recommend_pd_split()` 枚举最优 `(P, D)` 节点切分。

### 2.4 `HeteroSimStepOracle.eval_step()` 完整拆解与伪码

`HeteroSimStepOracle`（`modules/serving/src/step_oracle.py:212-2699`）是连接 L4 调度与 L2/L1 微架构的核心桥梁。其关键消费接口包括：

| 消费的 `image_catalog v2` 域 | 消费函数与行号 | 核心机制与回退保护 |
| :--- | :--- | :--- |
| **`graph_capture_and_jit`** | `_resolve_graph_capture_policy()` (`step_oracle.py:801-901`)、`eval_step()` (`2155-2182`)、`_eval_step_exact()` (`2482-2523`) | 读取 67 个 `capture_buckets`（`[1..512]`）及 `replay_launch_overhead_cyc` / `eager_fallback_launch_overhead_cyc`。`512→513` 触发 `graph_bucket_overflow=True` 切换 Eager（无显式 eager 周期时溢出默认 `6000` 周期），按 GPU `clock_ghz` 换算为 `launch_overhead_us` 叠加进 `dispatch_us`。缺失 spec 时记录 `l4.graph_capture_default_fallback`。 |
| **`comm_micro_mechanisms`** | `_resolve_custom_ar_thresholds()` (`step_oracle.py:966-987`) | 读取 `one_to_two_stage_threshold_bytes`（缺省 `524288` B）与 `quick_reduce_threshold_bytes`（缺省 `1048576` B），注入 AllReduce `io_meta` 驱动 1-stage/2-stage 与 QuickReduce 协议切换。 |
| **`stream_event_graph`** | `_compute_stream_graph_overlap_us()` (`step_oracle.py:84-210`)、`_apply_layer_micro_overlap()` (`989-1037`) | 存在合法 `hsim.stream_event_graph.v1` DAG 时，按同流 FIFO 序 + 跨流 `record_events → wait_events` 边执行 Kahn 拓扑排序与最长关键路径 Makespan，输出 `max(0, serial_sum - critical_path)`，**彻底替代硬编码 `0.65`**（`_used_tbo_065_fallback = False`）；仅当图缺失/为空/含环时回退 `min(shared, routed) * 0.65` 并记录 `l4.tbo_heuristic_overlap_065`。 |
| **`kernel_geometry_v2` / `persistent_moe_scheduling`** | `_resolve_moe_scheduling_mode()` (`step_oracle.py:904-964`) | 按 `persistent_moe_scheduling`（已由 `pipeline.py` 严格基于活跃 MoE 核匹配）解析 `wave_quantized` / `persistent_tile` / `persistent_ticket`。 |

```python
# step_oracle.py::HeteroSimStepOracle.eval_step() & _eval_step_exact() 关键主流程伪码
def eval_step(dec_seqs, dec_seqs_max_rank, pf_tokens, pf_tok_max_rank, avg_dec_kv, avg_pf_kv, skew_factor, rank_pf, rank_dec):
    # 1. 判定阶段、MTP 投机开关 (spec_disable_by_batch_size) 与每 rank raw_tokens_rank
    use_mtp = (self.mtp_k > 0) and (not spec_disabled_by_bs) and (is_pure_decode or (is_mixed and mtp_on_mixed))
    dec_q_len = (1 + self.mtp_k) if use_mtp else 1
    raw_tokens_rank = dec_bs_local * dec_q_len + pf_tok_max_rank

    # 2. 解析 graph_capture_and_jit 策略与 bucket pad（每 GPU / DP rank 独立 capture）
    gc_policy = self._resolve_graph_capture_policy()
    if cfg_gmode not in ("none", "eager", "") and is_pure_decode:
        pb_rank = pad_to_hip_graph_bucket(raw_tokens_rank, gc_policy["capture_buckets"])
        if pb_rank is not None:
            graph_mode = "full_graph" if cfg_gmode in ("full_decode_only", "full_and_piecewise") else "piecewise"
            padded_tokens_rank = pb_rank
        else:
            graph_mode = "eager"   # 例如 67 buckets 最大 512，513 触发 eager fallback!

    # 3. 若启用 --accel-tier near_lossless，经 M3 分段代理拦截（5% 审计回调用 exact_fn）
    if self.surrogate is not None:
        return self.surrogate.query(features, exact_fn=self._eval_step_exact, ...)
    return self._eval_step_exact(...)

def _eval_step_exact(...):
    # 4. 构造量化缓存键 memo_key（strict_trace 下用精细网格）+ singleflight 锁去重并发调用
    memo_key = (q_tot, q_tot_rank, q_dec, q_dec_max, dec_q_len, q_dkv, q_pf, q_pf_rank, q_pkv, q_skew, q_rank_spread, graph_mode, use_mtp)
    if memo_key in self.step_memo:
        return self.step_memo[memo_key]

    # 5. 判断 Stage 4e 闭环锁步是否覆盖当前 phase（覆盖时跳过冗余逐算子通信防双计费）
    lockstep_covers_phase = (cache.lockstep_layer and active_gpus >= 2 and scope_matches(ls_phase) and oracle_mode == "cycle")
    d_layer = _sim_layer_mixed("dense", ..., skip_strict_comm_for_lockstep=lockstep_covers_phase)
    m_layer = _sim_layer_mixed("moe",   ..., skip_strict_comm_for_lockstep=lockstep_covers_phase)
    # 内部 _eval_graph_layer() 调用 _apply_layer_micro_overlap() 执行 Kahn DAG 重叠计算
    lm_head_us = _sim_gemm(lm_tok_rank, vocab_local, H)
    sample_us  = _glue_stream(arch, lm_tok_rank * vocab_local * 2, tag="sample_verify")

    # 6. 统一 Stage 4e 跨层连续真实 .co 锁步闭环反馈（失败则按需回退逐算子通信）
    if cache.lockstep_layer:
        fb_4e = cache.eval_lockstep_layer_closed_loop(phase=ls_phase, batch_tokens=ls_tok, skew_factor=ls_skew, ...)
        if fb_4e["valid"]:
            tot_proj, tot_attn, tot_ffn, tot_glue, tot_comm, tot_l2_saved_us = apply_lockstep_closed_loop(d_layer, m_layer, n_d, n_m, fb_4e)
    if lockstep_covers_phase and not lockstep_applied:
        tot_comm = recompute_strict_per_op_comm()

    # 7. 计算派发开销：基础 per-kernel host 开销 + graph_capture_and_jit 周期级阶跃开销
    dispatch_us = kernels_target * per_k_us
    gc_bucket_overflow = bool(gc_buckets and raw_tokens_rank > max(gc_buckets))
    if apply_gc_launch:
        launch_cyc = gc_replay_cyc if graph_mode == "full_graph" else (gc_eager_cyc or (6000 if gc_bucket_overflow else 0))
        dispatch_us += launch_cyc / (gpu_clk_ghz * 1000.0)

    # 8. 叠加 MTP Draft、PP>1 P2P、DP-Attention 同步、Host Overlap Scheduler
    gpu_us = tot_proj + tot_attn + tot_ffn + tot_glue + tot_comm + dispatch_us + mtp_draft_us + dp_sync_us
    step_us = (max(gpu_us, host_prep_us) + host_sync_us) if overlap_scheduler else (gpu_us + host_prep_us + host_sync_us)
    return cache_and_return(memo_key, step_us, comps, graph_replay_flags)
```

### 2.5 可选 M3 `PiecewiseStepSurrogate`（`step_surrogate.py`）

> 说明：在项目分层加速设计中，M3 分段代理属于 **Layer 2 有损微损加速（`--accel-tier near_lossless`，默认关闭）**，运行于 L4 `step_oracle.py` 拦截层。

1. **7 类不连续拐点隔离元组**（`regime_key()`，`step_surrogate.py:500-611`）：
   `(mode, bucket_id, tbo_on, qr_on, spec_on, oneshot_bucket, wave_tier)`
   其中 `mode = (phase, graph_mode, skew_explicit, rank_spread)`，共隔离 7 类物理/框架拐点：
   - **① phase / graph_mode / skew / rank_spread**（纯 Decode / 混合 / 纯 Prefill、Full Graph / Piecewise / Eager、显式 skew 覆写隔离、DP 负载方差分桶）；
   - **② HIP Graph Capture Bucket**（`bucket_id`：命中桶 ID、`> max_bucket` 与未命中严格分离）；
   - **③ TBO / DBO 激活阈值**（`tbo_min_batch_size` / `dbo_decode_token_threshold`）；
   - **④ QuickReduce 与 1→2 stage 通信字节阈值**（`qr_on` 位掩码）；
   - **⑤ Speculative `disable_by_batch_size` 开关**（`spec_on` 位掩码）；
   - **⑥ OneShot P2P 字节阈值桶**（默认 `256 KiB / 512 KiB`，`bisect_left` 对齐 `cycle_oracle.py`）；
   - **⑦ CU Wave 量化阶梯**（`attn_wave * 1024 + gemm_wave`）。
   不同拐点两侧的查询**绝不共享锚点，绝不跨拐点插值**。

2. **有界插值与外推拒绝**（`_predict_from_cell()`，`step_surrogate.py:662-971`）：
   - 连续特征 5 维 `(dec_seqs_rank, pf_tok_rank, avg_dec_kv, avg_pf_kv, skew_num)`，输出 10 维组件元组（`proj_ms`..`step_ms`）。
   - **O(1) 精确命中**：`exact_map.get(coords)` 直接返回预计算 `exact_out.copy()`。
   - **单锚点保护**：仅在 $L_\infty \le \text{max\_single\_anchor\_radius}$（`0.01`）内复用。
   - **O(1) 外推拒绝**：任一轴超出 `[lo, hi]` 相对距离 `> max_extrap_radius`（`0.02`）立即返回 `None` 触发精确回退并注册新锚点。
   - **分层快速插值**：1 维变化走线性插值、2 维变化走专用 `rows_2d` IDW、多维走单遍 $L_\infty$ 剪枝 + 最多 `max_neighbors=8` 加权 IDW，且均受 `max_interp_radius=0.12` 约束。

3. **5% 随机精确审计与熔断器**（`query()`，`step_surrogate.py:996-1071`）：
   - 每次代理命中以确定性 `audit_rate=0.05`（独立 `random.Random(seed)`）在**锁外**并行触发 `exact_fn()`。
   - 相对误差 `rel_err > error_budget`（`1.0%`）或滑动窗口（`audit_window=20`）P95 误差超预算时，将该 `_SmoothCell.tripped = True` 熔断，此后该 Cell 永久直通精确 Oracle，并计入 `auto_fallback_count` 与 `hsim.execution_disclosure.v1`（`l4.accel.m3_piecewise_surrogate`）。

4. **Round 13 热路径优化与 `C=4096` 实测开销**：
   - 优化内容：预计算全部拐点标量常量与 `frozenset` 桶集合；将 `_Anchor` 改为 `@dataclass(slots=True)`（内联 `c0..c4` 浮点字段与扁平 10 元组件元组、`exact_out`/`present_keys` 预构建）；`rows_1d`/`rows_2d` 增量 O(1) 维护；移除热路径 dict/f-string/lambda 分配。
   - 实测对比（来源：Round 12/13 验证基准 `tools/benchmark_e2e_accuracy_speed.py` B4 与 `modules/serving/tests/test_l4_piecewise_surrogate.py`）：

| 场景 / 指标 | Round 13 优化前 | Round 13 优化后 | 说明 |
| :--- | :---: | :---: | :--- |
| 孤立 2D（20 锚点）`surrogate.query()` | `~50 us/q` | **`5.16–5.78 us/q`** | **~10×** 自身热路径提速 |
| 全量 DES `sur_overhead`（`C=1024`/`4096`） | `50.1–61.9 us/q` | **`12.2–14.1 us/q`** | **3.8×–5.0×** 提速 |
| B4 `C=1024` 端到端（exact vs M3） | `1.57×` | **`1.69×`**（`0.1011s → 0.0600s`） | `TTFT_P50_err=0.0000%`, `TPOT_err=0.0090%`, `hit=81.00%`, `peak_rss=72.4 MB` |
| B4 `C=4096` 端到端（exact vs M3） | `0.92×` | **`0.95×`**（`0.0964s → 0.1018s`） | `TTFT_P50_err=0.0000%`, `TPOT_err=0.0000%`, `hit=85.20%`, `peak_rss=72.4 MB` |
| 单元测试 `C=4096 strict=True` | — | `hit=96.65%`, 误差 `≤ 0.39%` | `base=0.2564s`, `sur=0.2861s`（`0.90×`） |

> **为什么热态 `C=4096` 下 M3 仍为 `0.90×–0.95×`？** 实测定位表明：`fast` + `step_memo` 热态下 `BASE eval_step` 总共仅 `20.33 ms`（`21.31 us/call`），而 M3 路径中 `exact_fn`（70 次未命中+审计）占 `10.81 ms`，**`step_oracle.py` 在调用 `surrogate.query()` 之前构建 15 键 `features` dict 和 2 个闭包的开销高达 `8.88 ms`（`9.29 us/call`）**，给 `surrogate.query()` 只留下 `0.64 ms`（`0.67 us/call`）预算。在真实 `cycle` 模式（单步 ms 级）下代理收益会呈数量级放大，但在热态微基准中该前置分配已构成瓶颈。

### 2.6 本层当前不足与下一步改进

1. **`step_oracle.py` 查询前字典与闭包分配开销**：`eval_step()` 每次命中 M3 代理前都重建 `features` 字典与 `_run_exact`/`components_fn` 两个闭包（实测 `~9.29 us/call`），导致热态 `C=4096` 下端到端墙钟未能反超 `step_memo`。**下一步**：将 `surrogate.query()` 签名扩展为定长位置参数 fast-path（零 dict、零闭包），使 `C=4096` 全面实现 `sur_s < base_s`。
2. **解析回退边界**：当缺失 `graph_capture_and_jit` 时不叠加周期级 launch overhead（仅记录 `info` 级披露）；当缺失 `stream_event_graph` 时 `_apply_layer_micro_overlap()` 仍回退硬编码 `0.65`（已披露为 `major`）；`_resolve_graph_capture_policy()` 在溢出 bucket 但缺显式 `eager_fallback_launch_overhead_cyc` 时使用经验 `6000` 周期。**下一步**：将默认经验开销迁移至架构校准文件 `calibration_io.json` 并按真机微基准标定。
3. **动态 KV 碎片、Prefix 分布与在线路由漂移**：当前 `kv_cache.py` 用 `rid % (dp_ranks * 2)` 合成共享前缀分组，未建模真实多轮对话树状 Radix 长度偏斜与显存外碎片；`moe_routing.py` 用静态 Zipf + i.i.d. Multinomial 极值分布近似，无法捕获连续 token 语义驱动的突发热点漂移与 EPLB 窗口滞后。**下一步**：支持导入真实请求到达/前缀哈希/router-logits trace 做回放校准。
4. **TPOT / ITL 聚合与尾延迟口径**：`des_engine.py` 在单步内将 `emit` 个投机 token 的耗时均分 `(t_now - last_token_ms) / emit` 记入 ITL 采样，并且超 `2M` 样本后做等距 `stride` 下采样；在 `MTP + 高并发抢占` 混合场景下，流式吐字突发与极长尾 P99.9 可能被轻微平滑。**下一步**：增加可选逐 token 真实间隔模式与 T-Digest 流式分位数统计以消除采样误差与内存上限权衡。

---


