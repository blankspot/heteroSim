import type {
  JobProgress,
  LayerMode,
  ModuleModes,
  SimulationRequest,
  SimulationRunPayload,
} from '../types';

export type PipelineStageId = 'l3' | 'l2' | 'l1_io' | 'l4' | 'microscope' | 'report';
export type PipelineStageStatus = 'done' | 'active' | 'pending' | 'skipped' | 'error';

export type ResultTabTarget = 'overall' | 'l3' | 'l2' | 'l1' | 'l4' | 'microscope' | 'files';

export interface PipelineStageItem {
  id: PipelineStageId;
  order: number;
  code: string;
  labelEn: string;
  labelZh: string;
  modeBadge: string;
  status: PipelineStageStatus;
  elapsedS: number | null;
  summaryEn: string;
  summaryZh: string;
  targetTab: ResultTabTarget;
}

export interface FidelityProfileInfo {
  id: string;
  labelEn: string;
  labelZh: string;
  isFullCycle: boolean;
  isCycleHeavy: boolean;
  stackSummary: string;
}

export const FULL_CYCLE_DEFAULTS: Partial<SimulationRequest> = {
  modes: {
    framework_graph: 'cycle',
    kernel_isa: 'cycle',
    microarch: 'cycle',
    serving: 'cycle',
  },
  io_mode: 'microarch',
  io_algo: 'autotune',
  enable_cosim: true,
  fabric_topology: true,
  all_loops: true,
  with_microscope: true,
  strict_layer_trace: true,
  lockstep_layer: true,
  lockstep_scope: 'both',
  lockstep_layers: 'representative',
};

export const PRESET_CONFIG_PATCHES: Record<
  string,
  {
    modes: ModuleModes;
    io_mode?: SimulationRequest['io_mode'];
    io_algo?: string;
    enable_cosim?: boolean;
    fabric_topology?: boolean;
    all_loops?: boolean;
    with_microscope?: boolean;
    strict_layer_trace?: boolean;
    lockstep_layer?: boolean;
    lockstep_scope?: SimulationRequest['lockstep_scope'];
  }
> = {
  'full-cycle': {
    modes: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
    io_mode: 'microarch',
    io_algo: 'autotune',
    enable_cosim: true,
    fabric_topology: true,
    all_loops: true,
    with_microscope: true,
    strict_layer_trace: true,
    lockstep_layer: true,
    lockstep_scope: 'both',
  },
  'deep-cycle': {
    modes: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
    io_mode: 'microarch',
    io_algo: 'autotune',
    enable_cosim: true,
    fabric_topology: true,
    all_loops: true,
    with_microscope: false,
    strict_layer_trace: false,
    lockstep_layer: false,
  },
  'lockstep-layer': {
    modes: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
    io_mode: 'microarch',
    io_algo: 'autotune',
    enable_cosim: true,
    fabric_topology: true,
    all_loops: true,
    with_microscope: true,
    strict_layer_trace: true,
    lockstep_layer: true,
    lockstep_scope: 'both',
  },
  'hybrid-co': {
    modes: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'cycle' },
    io_mode: 'packet',
    io_algo: 'auto',
    enable_cosim: true,
    fabric_topology: false,
    all_loops: false,
    with_microscope: false,
    strict_layer_trace: false,
    lockstep_layer: false,
  },
  'hybrid-co-fast-serving': {
    modes: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'fast' },
    io_mode: 'flow',
    io_algo: 'auto',
    enable_cosim: false,
    fabric_topology: false,
    all_loops: false,
    with_microscope: false,
    strict_layer_trace: false,
    lockstep_layer: false,
  },
  'fast-des': {
    modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'cycle' },
    io_mode: 'scalar',
    io_algo: 'auto',
    enable_cosim: false,
    fabric_topology: false,
    all_loops: false,
    with_microscope: false,
    strict_layer_trace: false,
    lockstep_layer: false,
  },
  'full-fast': {
    modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' },
    io_mode: 'scalar',
    io_algo: 'auto',
    enable_cosim: false,
    fabric_topology: false,
    all_loops: false,
    with_microscope: false,
    strict_layer_trace: false,
    lockstep_layer: false,
  },
};

/**
 * Build a complete SimulationRequest updated for a fidelity preset while preserving
 * the user's selected model, GPU, parallelism, and workload parameters.
 */
export function applyFidelityPresetToConfig(
  config: SimulationRequest,
  presetId: string,
  fallbackModes?: ModuleModes
): SimulationRequest {
  const patch = PRESET_CONFIG_PATCHES[presetId];
  if (!patch) {
    return fallbackModes ? { ...config, modes: { ...fallbackModes } } : config;
  }
  return {
    ...config,
    modes: { ...patch.modes },
    ...(patch.io_mode !== undefined ? { io_mode: patch.io_mode } : {}),
    ...(patch.io_algo !== undefined ? { io_algo: patch.io_algo } : {}),
    ...(patch.enable_cosim !== undefined ? { enable_cosim: patch.enable_cosim } : {}),
    ...(patch.fabric_topology !== undefined ? { fabric_topology: patch.fabric_topology } : {}),
    ...(patch.all_loops !== undefined ? { all_loops: patch.all_loops } : {}),
    ...(patch.with_microscope !== undefined ? { with_microscope: patch.with_microscope } : {}),
    ...(patch.strict_layer_trace !== undefined ? { strict_layer_trace: patch.strict_layer_trace } : {}),
    ...(patch.lockstep_layer !== undefined ? { lockstep_layer: patch.lockstep_layer } : {}),
    ...(patch.lockstep_scope !== undefined ? { lockstep_scope: patch.lockstep_scope } : {}),
  };
}

/**
 * Classify the active fidelity profile of a SimulationRequest.
 */
export function classifyFidelityProfile(config: SimulationRequest): FidelityProfileInfo {
  const m = config.modes;
  const isAllCycle =
    m.framework_graph === 'cycle' &&
    m.kernel_isa === 'cycle' &&
    m.microarch === 'cycle' &&
    m.serving === 'cycle';
  const ioLabel = config.io_mode ?? 'scalar';
  const l1Label = m.kernel_isa === 'fast' ? 'analytic' : m.microarch;
  const stackSummary = `L4=${m.serving} · L3=${m.framework_graph} · L2=${m.kernel_isa} · L1=${l1Label} · IO=${ioLabel}${
    config.lockstep_layer ? ' · 4e Lockstep' : ''
  }`;

  if (isAllCycle) {
    if (config.lockstep_layer && config.strict_layer_trace) {
      return {
        id: 'full-cycle',
        labelEn: 'Full Cycle (Strict L4→L1 + 4e Lockstep)',
        labelZh: '全周期精确 (Strict L4→L1 + 4e 锁步)',
        isFullCycle: true,
        isCycleHeavy: true,
        stackSummary,
      };
    }
    if (config.lockstep_layer) {
      return {
        id: 'lockstep-layer',
        labelEn: 'Lockstep Real .co',
        labelZh: '跨层锁步真实 .co',
        isFullCycle: true,
        isCycleHeavy: true,
        stackSummary,
      };
    }
    if (config.strict_layer_trace) {
      return {
        id: 'full-cycle',
        labelEn: 'Full Cycle (Strict L4→L1)',
        labelZh: '全周期精确 (Strict L4→L1)',
        isFullCycle: true,
        isCycleHeavy: true,
        stackSummary,
      };
    }
    return {
      id: 'deep-cycle',
      labelEn: 'Deep Cycle',
      labelZh: '深度周期 (Deep Cycle)',
      isFullCycle: true,
      isCycleHeavy: true,
      stackSummary,
    };
  }
  if (m.framework_graph === 'fast' && m.kernel_isa === 'cycle' && m.microarch === 'fast' && m.serving === 'cycle') {
    return {
      id: 'hybrid-co',
      labelEn: 'Hybrid .co + DES',
      labelZh: '混合 .co + DES',
      isFullCycle: false,
      isCycleHeavy: true,
      stackSummary,
    };
  }
  if (m.framework_graph === 'fast' && m.kernel_isa === 'cycle' && m.microarch === 'fast' && m.serving === 'fast') {
    return {
      id: 'hybrid-co-fast-serving',
      labelEn: 'Hybrid .co + Fast Serving',
      labelZh: '混合 .co + 快速服务',
      isFullCycle: false,
      isCycleHeavy: true,
      stackSummary,
    };
  }
  if (m.framework_graph === 'fast' && m.kernel_isa === 'fast' && m.microarch === 'fast' && m.serving === 'cycle') {
    return {
      id: 'fast-des',
      labelEn: 'Fast + DES',
      labelZh: '快速算子 + DES',
      isFullCycle: false,
      isCycleHeavy: false,
      stackSummary,
    };
  }
  if (m.framework_graph === 'fast' && m.kernel_isa === 'fast' && m.microarch === 'fast' && m.serving === 'fast') {
    return {
      id: 'full-fast',
      labelEn: 'Full Fast',
      labelZh: '全快速解析 (Full Fast)',
      isFullCycle: false,
      isCycleHeavy: false,
      stackSummary,
    };
  }
  return {
    id: 'custom',
    labelEn: 'Custom Mixed Fidelity',
    labelZh: '自定义混合保真度',
    isFullCycle: false,
    isCycleHeavy: m.kernel_isa === 'cycle' || m.microarch === 'cycle',
    stackSummary,
  };
}

/**
 * Map a backend progress stage text string to the active pipeline stage index (0..5).
 */
export function inferActiveStageIndex(stageText: string | undefined): number {
  const s = (stageText ?? '').toLowerCase();
  if (!s) return 0;
  if (s.includes('telemetry probe') || s.includes('io fabric collective probe') || s.includes('finaliz')) {
    return 5;
  }
  if (s.includes('l4 serving') || s.includes('matrix sweep') || s.includes('serving')) {
    return 3;
  }
  if (s.includes('microscope') || s.includes('3.5') || s.includes('4b/4c/4d') || s.includes('lockstep') || s.includes('4e')) {
    return 4;
  }
  if (s.includes('heterosim_cpu') || s.includes('l1') || s.includes('co-sim') || s.includes('microarch')) {
    return 2;
  }
  if (s.includes('l2 kernel') || s.includes('oracle') || s.includes('kernel_isa')) {
    return 1;
  }
  if (s.includes('l3') || s.includes('framework')) {
    return 0;
  }
  return 0;
}

function fmtSec(val: unknown): number | null {
  if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) return null;
  return Number(val.toFixed(2));
}

function modeText(mode: LayerMode | string | undefined): string {
  return mode === 'cycle' ? 'cycle' : 'fast';
}

/**
 * Derive the 6-stage pipeline state from config, live progress, and completed SimulationRunPayload.
 * Pure function so it can be unit-tested deterministically.
 */
export function derivePipelineStages(params: {
  config: SimulationRequest;
  loading: boolean;
  progress: JobProgress | null;
  runPayload: SimulationRunPayload | null;
  hasError?: boolean;
}): PipelineStageItem[] {
  const { config, loading, progress, runPayload, hasError = false } = params;
  const activeModes: ModuleModes = runPayload?.report?.modes ?? config.modes;
  const report = runPayload?.report ?? null;
  const timings = report?.stage_timings_s ?? {};
  const fw = report?.framework_summary;
  const ks = report?.kernel_summary;
  const sv = report?.serving_report;
  const msSummary = ks?.microscope ?? null;
  const msFull = runPayload?.microscope_report ?? null;

  const lsSummary = ks?.lockstep_layer ?? null;
  const lsFull = msFull?.lockstep_layer ?? null;

  const lockstepEnabled = runPayload
    ? Boolean(lsSummary || lsFull || (report?.config && report.config.lockstep_layer))
    : Boolean(config.lockstep_layer);

  const microscopeEnabled = runPayload
    ? Boolean(
        msSummary ||
          msFull ||
          lockstepEnabled ||
          (report?.config && (report.config.with_microscope || report.config.strict_layer_trace))
      )
    : Boolean(config.with_microscope || config.strict_layer_trace || config.lockstep_layer);

  const ioMode =
    (ks?.io_simulation?.io_mode as string | undefined) ??
    (report?.config?.io_mode as string | undefined) ??
    config.io_mode ??
    'scalar';
  const cosimOn =
    ks?.io_simulation?.enable_cosim ??
    Boolean(report?.config?.enable_cosim ?? config.enable_cosim);

  const activeIdx = loading ? inferActiveStageIndex(progress?.stage) : -1;

  const resolveStatus = (idx: number, skipped = false): PipelineStageStatus => {
    if (skipped) return 'skipped';
    if (loading) {
      if (idx < activeIdx) return 'done';
      if (idx === activeIdx) return 'active';
      return 'pending';
    }
    if (runPayload) {
      return 'done';
    }
    if (hasError && idx === 0) return 'error';
    return 'pending';
  };

  // Stage 1: L3 Framework Graph & DAG
  const l3Ops =
    (fw?.graph_summary?.dense_layer_op_count ?? 0) + (fw?.graph_summary?.moe_layer_op_count ?? 0);
  const l3Cov = fw?.graph_summary?.bound_co_coverage_pct;
  const l3KvGb = fw?.hbm_summary?.kv_pool_per_gpu_gb;
  const l3SummaryEn = fw
    ? `${l3Ops} layer ops · ${l3Cov != null ? `${l3Cov.toFixed(0)}% .co` : 'DAG'} · KV ${l3KvGb != null ? `${l3KvGb.toFixed(0)}GB` : '—'}`
    : activeModes.framework_graph === 'cycle'
      ? 'Strict AST/CLI parse, HBM & DAG'
      : 'Calibrated profile DAG & HBM budget';
  const l3SummaryZh = fw
    ? `${l3Ops} 层算子 · ${l3Cov != null ? `${l3Cov.toFixed(0)}% .co 绑定` : 'DAG'} · KV ${l3KvGb != null ? `${l3KvGb.toFixed(0)}GB` : '—'}`
    : activeModes.framework_graph === 'cycle'
      ? '严格 CLI/AST 解析、HBM 预算与 DAG'
      : '快速基准配置 DAG 与 HBM 预算';

  // Stage 2: L2 Kernel ISA & .co Oracle
  const simCalls = ks?.oracle_sim_calls ?? progress?.sim_calls ?? 0;
  const cacheHits = ks?.oracle_cache_hits ?? progress?.cache_hits ?? 0;
  const realCoPct = ks?.asset_coverage?.real_co_pct;
  const isL2Cycle = activeModes.kernel_isa === 'cycle';
  const l2SummaryEn = ks
    ? isL2Cycle
      ? `${simCalls} .co calls · ${cacheHits} hits${realCoPct != null ? ` · ${realCoPct.toFixed(0)}% real .co` : ''}`
      : `${simCalls} analytic ops · roofline model`
    : loading && (progress?.sim_calls || progress?.cache_hits)
      ? `${simCalls} .co calls · ${cacheHits} cache hits`
      : isL2Cycle
        ? `${config.all_loops ? 'All-loops ' : ''}real .co CFG → HTR oracle`
        : 'Calibrated roofline operator model';
  const l2SummaryZh = ks
    ? isL2Cycle
      ? `${simCalls} 次 .co 仿真 · ${cacheHits} 次命中${realCoPct != null ? ` · ${realCoPct.toFixed(0)}% 真实 .co` : ''}`
      : `${simCalls} 次解析算子估算 · Roofline 快速模型`
    : loading && (progress?.sim_calls || progress?.cache_hits)
      ? `${simCalls} 次 .co 仿真 · ${cacheHits} 次缓存命中`
      : isL2Cycle
        ? `${config.all_loops ? '全循环 ' : ''}真实 .co 反汇编 → HTR 预言机`
        : '校准 Roofline 解析算子代价模型';

  // Stage 3: L1 Microarch + Closed-Loop IO / Co-Sim
  const ioCommCalls = ks?.io_simulation?.io_comm_calls ?? 0;
  const cosimCalls = ks?.io_simulation?.cosim_calls ?? 0;
  const l1TelemetrySrc = runPayload?.layer_compute_probe?.l1_summary?.telemetry_source;
  const l1SummaryEn = ks
    ? `IO=${ioMode}${cosimOn ? ' + Co-Sim' : ''} · ${ioCommCalls} IO / ${cosimCalls} Co-Sim`
    : activeModes.kernel_isa === 'cycle'
      ? `heterosim_cpu (${activeModes.microarch}) · IO=${ioMode}${cosimOn ? ' + Co-Sim' : ''}`
      : `Analytic L1 · IO=${ioMode}${cosimOn ? ' + Co-Sim' : ''}`;
  const l1SummaryZh = ks
    ? `IO=${ioMode}${cosimOn ? ' + 协同仿真' : ''} · ${ioCommCalls} IO / ${cosimCalls} Co-Sim${l1TelemetrySrc === 'heterosim_cpu' ? ' · C++' : ''}`
    : activeModes.kernel_isa === 'cycle'
      ? `C++ 周期引擎 (${activeModes.microarch}) · IO=${ioMode}${cosimOn ? ' + Co-Sim' : ''}`
      : `解析 L1 屋顶线 · IO=${ioMode}${cosimOn ? ' + Co-Sim' : ''}`;

  // Stage 4: L4 Serving DES Sweep (+ Closed-Loop 4e Lockstep when enabled)
  const svPts = sv?.results?.length ?? 0;
  const peakTot = (sv?.results ?? []).reduce((acc, r) => Math.max(acc, r.tot_tok_s_gpu || 0), 0);
  const lsClosedLoop = Boolean(lsSummary?.closed_loop || lsFull?.closed_loop);
  const lsDeltaPct = lsSummary?.mean_step_delta_pct ?? lsFull?.closed_loop_l4?.mean_step_delta_pct;
  const l4SummaryEn = sv
    ? `${svPts} point(s) · Peak ${peakTot.toFixed(0)} tok/s/GPU${
        lsClosedLoop && lsDeltaPct != null ? ` · 4e ${lsDeltaPct >= 0 ? '+' : ''}${lsDeltaPct.toFixed(2)}%` : ''
      }`
    : activeModes.serving === 'cycle'
      ? `DES sweep (${config.workload_mode === 'open-loop' ? `${config.qps} QPS` : `C=${config.concurrencies.join(',')}`})${
          lockstepEnabled ? ' + 4e Lockstep Closed-Loop' : ''
        }`
      : `Steady-state sweep (${config.concurrencies.length} pts)${lockstepEnabled ? ' + 4e Closed-Loop' : ''}`;
  const l4SummaryZh = sv
    ? `${svPts} 个扫描点 · 峰值 ${peakTot.toFixed(0)} tok/s/GPU${
        lsClosedLoop && lsDeltaPct != null ? ` · 4e 闭环 ${lsDeltaPct >= 0 ? '+' : ''}${lsDeltaPct.toFixed(2)}%` : ''
      }`
    : activeModes.serving === 'cycle'
      ? `DES 离散事件调度 (${config.workload_mode === 'open-loop' ? `QPS=${config.qps}` : `C=${config.concurrencies.join(',')}`})${
          lockstepEnabled ? ' · 含 4e 闭环锁步' : ''
        }`
      : `稳态解析扫描 (${config.concurrencies.length} 个点)${lockstepEnabled ? ' · 含 4e 闭环' : ''}`;

  // Stage 5: Stage 3.5 Microscope (4b / 4c / 4d + optional 4e Lockstep)
  const bCnt = msFull?.stage_4b_count ?? msSummary?.stage_4b_count ?? 0;
  const cCnt = msFull?.stage_4c_count ?? msSummary?.stage_4c_count ?? 0;
  const dCnt = msFull?.stage_4d_count ?? msSummary?.stage_4d_count ?? 0;
  const lsGpus = lsFull?.num_gpus ?? lsSummary?.num_gpus ?? (config.lockstep_gpus || 0);
  const hasMsError = Boolean(ks?.microscope_error);
  const msSummaryEn = hasMsError
    ? `Error: ${ks?.microscope_error}`
    : msSummary || msFull || lsSummary
      ? `4b:${bCnt} CFG · 4c:${cCnt} L1 · 4d:${dCnt} 8-rank IO${
          lsFull || lsSummary ? ` · 4e:${lsGpus}G ${lsClosedLoop ? 'L4 Closed-Loop' : 'Lockstep'}` : ''
        }`
      : microscopeEnabled
        ? `4b/4c/4d${lockstepEnabled ? ` + 4e ${lsGpus > 0 ? `${lsGpus}G ` : ''}Closed-Loop Timeline` : ' + Perfetto'}`
        : 'Disabled in current mode (enable in Full Cycle)';
  const msSummaryZh = hasMsError
    ? `异常：${ks?.microscope_error}`
    : msSummary || msFull || lsSummary
      ? `4b:${bCnt} CFG · 4c:${cCnt} 消融 · 4d:${dCnt} IO${
          lsFull || lsSummary ? ` · 4e:${lsGpus}卡${lsClosedLoop ? '闭环' : '锁步'}` : ''
        }`
      : microscopeEnabled
        ? `4b/4c/4d${lockstepEnabled ? ` + 4e ${lsGpus > 0 ? `${lsGpus}卡` : '多卡'}闭环时间轴归档` : ' 与 Perfetto'}`
        : '当前模式未启用（Full Cycle 默认开启）';

  // Stage 6: Telemetry Probes & Artifacts
  const artCount = runPayload?.artifacts?.length ?? 0;
  const reportSummaryEn = runPayload
    ? `${artCount} artifacts · Total ${(report?.total_elapsed_s ?? 0).toFixed(2)}s`
    : 'L2/L1 telemetry probe, IO fabric probe & JSON/MD artifacts';
  const reportSummaryZh = runPayload
    ? `${artCount} 份中间产物 · 总耗时 ${(report?.total_elapsed_s ?? 0).toFixed(2)}s`
    : '算子/微架构/IO 探针与全链路 JSON/MD 产物归档';

  const tL3 = fmtSec(timings.framework_graph);
  const tL2 = fmtSec(timings.kernel_isa_setup);
  const tL4 = fmtSec(timings.serving);
  const tMs = fmtSec(timings.microscope);
  const tTotal = fmtSec(report?.total_elapsed_s);

  return [
    {
      id: 'l3',
      order: 1,
      code: 'Stage 1 · L3',
      labelEn: 'Framework Graph',
      labelZh: '框架计算图',
      modeBadge: modeText(activeModes.framework_graph),
      status: resolveStatus(0),
      elapsedS: tL3,
      summaryEn: l3SummaryEn,
      summaryZh: l3SummaryZh,
      targetTab: 'l3',
    },
    {
      id: 'l2',
      order: 2,
      code: 'Stage 2 · L2',
      labelEn: 'Kernel ISA & .co',
      labelZh: '算子 ISA / .co',
      modeBadge: modeText(activeModes.kernel_isa),
      status: resolveStatus(1),
      elapsedS: tL2,
      summaryEn: l2SummaryEn,
      summaryZh: l2SummaryZh,
      targetTab: 'l2',
    },
    {
      id: 'l1_io',
      order: 3,
      code: 'Stage 3 · L1/IO',
      labelEn: 'Microarch & IO',
      labelZh: '微架构与 IO',
      modeBadge: `${activeModes.kernel_isa === 'fast' ? 'analytic' : activeModes.microarch}/${ioMode}`,
      status: resolveStatus(2),
      elapsedS: fmtSec(runPayload?.layer_compute_probe?.elapsed_s),
      summaryEn: l1SummaryEn,
      summaryZh: l1SummaryZh,
      targetTab: 'l1',
    },
    {
      id: 'l4',
      order: 4,
      code: 'Stage 4 · L4',
      labelEn: 'Serving Sweep',
      labelZh: 'L4 推理调度',
      modeBadge: modeText(activeModes.serving),
      status: resolveStatus(3),
      elapsedS: tL4,
      summaryEn: l4SummaryEn,
      summaryZh: l4SummaryZh,
      targetTab: 'l4',
    },
    {
      id: 'microscope',
      order: 5,
      code: lockstepEnabled ? 'Stage 3.5 · 4b–4e' : 'Stage 3.5 · 4b–4d',
      labelEn: lockstepEnabled ? 'Microscope + Lockstep' : 'Microscope',
      labelZh: lockstepEnabled ? '显微镜 + 跨层锁步' : '微观显微镜',
      modeBadge: microscopeEnabled
        ? lockstepEnabled
          ? '4e lockstep'
          : (config.strict_layer_trace || msSummary?.strict_layer_trace ? 'strict' : 'sidecar')
        : 'off',
      status: hasMsError ? 'error' : resolveStatus(4, !microscopeEnabled),
      elapsedS: tMs,
      summaryEn: msSummaryEn,
      summaryZh: msSummaryZh,
      targetTab: 'microscope',
    },
    {
      id: 'report',
      order: 6,
      code: 'Stage 5 · Out',
      labelEn: 'Report & Files',
      labelZh: '总报告与产物',
      modeBadge: runPayload ? `${artCount} files` : 'bundle',
      status: resolveStatus(5),
      elapsedS: tTotal,
      summaryEn: reportSummaryEn,
      summaryZh: reportSummaryZh,
      targetTab: 'files',
    },
  ];
}
