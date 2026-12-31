import type {
  LockstepKernelGpuRecord,
  LockstepKernelSummary,
  LockstepLayerReport,
} from '../types';

export interface LockstepTopologySummary {
  gpus: number;
  gpusPerNode: number;
  nodes: number;
  multiNode: boolean;
  topologyLabelEn: string;
  topologyLabelZh: string;
}

export interface GanttBarSegment {
  key: string;
  kernelIdx: number;
  kernelName: string;
  role: 'compute' | 'comm' | string;
  coSource: string;
  bindingMode: string;
  gpuId: number;
  leftPct: number;
  widthPct: number;
  launchLeftPct: number;
  launchWidthPct: number;
  waitLeftPct: number;
  waitWidthPct: number;
  startUs: number;
  endUs: number;
  durUs: number;
  launchUs: number;
  waitUs: number;
  waitStartUs?: number;
  waitEndUs?: number;
  record: LockstepKernelGpuRecord;
  kernel: LockstepKernelSummary | null;
}

export interface GanttGpuRow {
  gpuId: number;
  nodeId: number;
  label: string;
  segments: GanttBarSegment[];
  totalWaitUs: number;
  totalActiveUs: number;
}

export interface GanttBarrierMarker {
  kernelIdx: number;
  kernelName: string;
  startPct: number;
  endPct: number;
  arrivalSkewUs: number;
  finishSkewUs: number;
}

export interface GanttLayout {
  totalUs: number;
  ticksUs: number[];
  nodes: number[];
  rows: GanttGpuRow[];
  totalGpuCount: number;
  visibleGpuCount: number;
  barriers: GanttBarrierMarker[];
}

export interface LockstepKpiMetrics {
  totalUs: number;
  totalCycles: number;
  maxArrivalSkewUs: number;
  maxFinishSkewUs: number;
  crossKernelCacheHitPct: number;
  realCoKernels: number;
  kernelCount: number;
  rocprofKernels: number;
  totalEventWaitUs: number;
  scaleLabelEn: string;
  scaleLabelZh: string;
}

/**
 * Parse GPU world size from a parallel strategy string (e.g. ep8, tp16, dp8ep8, tp4_pp4).
 */
export function parseParallelWorldSize(parallel: string | undefined): number {
  const p = String(parallel ?? '').trim().toLowerCase();
  if (!p) return 8;
  const matches = Array.from(p.matchAll(/(tp|dp|pp|ep)(\d+)/g));
  if (matches.length === 0) return 8;
  const dims: Record<string, number> = {};
  for (const m of matches) {
    dims[m[1]] = Math.max(1, Number.parseInt(m[2], 10) || 1);
  }
  const tp = dims.tp ?? 1;
  const dp = dims.dp ?? 1;
  const pp = dims.pp ?? 1;
  const ep = dims.ep ?? 1;
  if ('tp' in dims || 'dp' in dims || 'pp' in dims) {
    return Math.max(tp * dp * pp, ep);
  }
  return ep;
}

/**
 * Resolve effective arbitrary N-GPU topology metadata for Stage 4e lockstep mode.
 */
export function resolveEffectiveLockstepGpus(
  lockstepGpus: number | undefined,
  parallel: string | undefined,
  gpusPerNodeLimit = 8
): LockstepTopologySummary {
  const rawN =
    typeof lockstepGpus === 'number' && Number.isFinite(lockstepGpus) && lockstepGpus >= 2
      ? Math.round(lockstepGpus)
      : parseParallelWorldSize(parallel);
  const gpus = Math.max(2, Math.min(64, rawN));
  const gpn = Math.max(2, Math.min(gpusPerNodeLimit, gpus));
  const nodes = Math.max(1, Math.ceil(gpus / gpn));
  const multiNode = gpus > gpn;

  return {
    gpus,
    gpusPerNode: gpn,
    nodes,
    multiNode,
    topologyLabelEn: multiNode
      ? `${gpus} GPUs · ${nodes} Nodes (Scale-Out PCIe→NIC→Leaf→Spine · DCQCN/PFC)`
      : `${gpus} GPUs · 1 Node (Intra-Node xGMI Mesh)`,
    topologyLabelZh: multiNode
      ? `${gpus} 卡 · ${nodes} 节点（跨机 Scale-Out PCIe→NIC→Leaf→Spine · DCQCN/PFC）`
      : `${gpus} 卡 · 单机（机内 xGMI 全互联）`,
  };
}

/**
 * Compute clean KPI strip metrics from a LockstepLayerReport.
 */
export function summarizeLockstepMetrics(report: LockstepLayerReport): LockstepKpiMetrics {
  const freq = Math.max(0.1, Number(report.effective_freq_ghz || report.freq_ghz || 2.1));
  const cycToUs = 1e-3 / freq;
  const numGpus = Math.max(1, Number(report.num_gpus || 1));
  const numNodes = Math.max(1, Number(report.num_nodes || Math.ceil(numGpus / Math.max(1, report.gpus_per_node || 8))));
  const totalEventWaitUs = (Number(report.total_event_wait_cycles || 0) / numGpus) * cycToUs;

  return {
    totalUs: Number(report.total_us || 0),
    totalCycles: Number(report.total_cycles || 0),
    maxArrivalSkewUs: Number(report.max_arrival_skew_us || 0),
    maxFinishSkewUs: Number(report.max_finish_skew_us || 0),
    crossKernelCacheHitPct: Number(report.cross_kernel_cache_hit_rate_pct || 0),
    realCoKernels: Number(report.real_co_kernels || 0),
    kernelCount: Number(report.kernel_count || report.kernels?.length || 0),
    rocprofKernels: Number(report.rocprofv3_overridden_kernels || 0),
    totalEventWaitUs: Number(totalEventWaitUs.toFixed(3)),
    scaleLabelEn: report.multi_node
      ? `${numGpus} GPUs · ${numNodes} Nodes (Scale-Out)`
      : `${numGpus} GPUs · 1 Node (xGMI)`,
    scaleLabelZh: report.multi_node
      ? `${numGpus} 卡 · ${numNodes} 节点（跨机互联）`
      : `${numGpus} 卡 · 单机（xGMI）`,
  };
}

/**
 * Build normalized multi-GPU Gantt layout with node filtering, GPU search, and barrier markers.
 */
export function buildGanttLayout(
  report: LockstepLayerReport,
  options?: {
    nodeFilter?: number | 'all';
    gpuQuery?: string;
    tickCount?: number;
  }
): GanttLayout {
  const numGpus = Math.max(1, Number(report.num_gpus || 1));
  const gpusPerNode = Math.max(1, Number(report.gpus_per_node || Math.min(8, numGpus)));
  const numNodes = Math.max(1, Number(report.num_nodes || Math.ceil(numGpus / gpusPerNode)));
  const freq = Math.max(0.1, Number(report.effective_freq_ghz || report.freq_ghz || 2.1));
  const cycToUs = 1e-3 / freq;

  const kernelsByIdx = new Map<number, LockstepKernelSummary>();
  for (const k of report.kernels ?? []) {
    kernelsByIdx.set(k.index, k);
  }

  let maxEndUs = Number(report.total_us || 0);
  for (const rec of report.records ?? []) {
    if (rec.end_us > maxEndUs) maxEndUs = rec.end_us;
  }
  const totalUs = Math.max(0.1, maxEndUs);

  const byGpu = new Map<number, LockstepKernelGpuRecord[]>();
  for (const rec of report.records ?? []) {
    const list = byGpu.get(rec.gpu_id) ?? [];
    list.push(rec);
    byGpu.set(rec.gpu_id, list);
  }

  const nodeFilter = options?.nodeFilter ?? 'all';
  const query = (options?.gpuQuery ?? '').trim().toLowerCase();

  // Parse optional range like "0-7" or comma list like "0,1,15" or substring match
  const matchGpu = (gpuId: number, nodeId: number): boolean => {
    if (nodeFilter !== 'all' && nodeId !== nodeFilter) return false;
    if (!query) return true;
    const rangeMatch = query.match(/^(\d+)\s*-\s*(\d+)$/);
    if (rangeMatch) {
      const lo = Number.parseInt(rangeMatch[1], 10);
      const hi = Number.parseInt(rangeMatch[2], 10);
      return gpuId >= Math.min(lo, hi) && gpuId <= Math.max(lo, hi);
    }
    if (/^[\d,\s]+$/.test(query)) {
      const wanted = query
        .split(',')
        .map((s) => Number.parseInt(s.trim(), 10))
        .filter((n) => Number.isFinite(n));
      if (wanted.length > 0) return wanted.includes(gpuId);
    }
    const label = `gpu ${gpuId} gpu${gpuId} node ${nodeId} n${nodeId}`;
    return label.includes(query);
  };

  // Index optional hardware wake_flows by (dst_gpu, kernel_idx) so legacy reports without
  // explicit `ev_wait_start_us` still anchor the sync-wait hatch at its true temporal window.
  const wakeWindowByGpuKernel = new Map<string, { minStartUs: number; maxEndUs: number }>();
  for (const wf of report.wake_flows ?? []) {
    const ws = Number(wf.wait_start_us);
    const we = Number(wf.wake_us);
    if (!Number.isFinite(ws) || !Number.isFinite(we) || we <= ws) continue;
    const key = `${wf.dst_gpu}:${wf.kernel_idx}`;
    const prev = wakeWindowByGpuKernel.get(key);
    if (!prev) {
      wakeWindowByGpuKernel.set(key, { minStartUs: ws, maxEndUs: we });
    } else {
      if (ws < prev.minStartUs) prev.minStartUs = ws;
      if (we > prev.maxEndUs) prev.maxEndUs = we;
    }
  }

  const rows: GanttGpuRow[] = [];
  for (let g = 0; g < numGpus; g += 1) {
    const nodeId = Math.floor(g / gpusPerNode);
    if (!matchGpu(g, nodeId)) continue;
    const recs = [...(byGpu.get(g) ?? [])].sort((a, b) => a.kernel_idx - b.kernel_idx);
    let totalWaitUs = 0;
    let totalActiveUs = 0;

    const segments: GanttBarSegment[] = recs.map((rec) => {
      const k = kernelsByIdx.get(rec.kernel_idx) ?? null;
      const startUs = Math.max(0, Number(rec.start_us || 0));
      const endUs = Math.max(startUs, Number(rec.end_us || startUs));
      const durUs = Math.max(0, endUs - startUs);
      const launchUs = Math.max(0, Number(rec.launch_overhead_cycles || 0) * cycToUs);
      // Use exact C++ per-GPU wall-clock sync stall (`stall_event_wall`).
      // For legacy reports that only recorded summed wave-cycles (`stall_event`), normalize
      // by estimated concurrent wavefronts (~4 waves/CTA) so wave-cycles are never plotted as wall-clock.
      const rawWaitUs =
        typeof rec.stall_event_wall === 'number'
          ? Math.max(0, rec.stall_event_wall * cycToUs)
          : Math.max(
              0,
              (Number(rec.stall_event || 0) / Math.max(1, Number(rec.ctas_completed || 1) * 4)) * cycToUs
            );
      const waitUs = Math.min(durUs, rawWaitUs);

      totalWaitUs += waitUs;
      totalActiveUs += durUs;

      const leftPct = Math.min(100, (startUs / totalUs) * 100);
      const widthPct = Math.max(0.35, Math.min(100 - leftPct, (durUs / totalUs) * 100));
      const launchStartUs = Math.max(0, startUs - launchUs);
      const launchLeftPct = Math.min(100, (launchStartUs / totalUs) * 100);
      const launchWidthPct = Math.max(0, Math.min(leftPct - launchLeftPct, (launchUs / totalUs) * 100));
      const waitWidthPct = durUs > 0 ? Math.min(100, (waitUs / durUs) * 100) : 0;

      let waitLeftPct = 0;
      let waitStartUs: number | undefined;
      let waitEndUs: number | undefined;
      if (waitUs > 0 && durUs > 0) {
        const recWs = Number(rec.ev_wait_start_us);
        const recWe = Number(rec.ev_wait_end_us);
        const hasRecWin =
          Number.isFinite(recWs) &&
          Number.isFinite(recWe) &&
          recWe > recWs &&
          recWs >= startUs - 1e-3 &&
          recWs <= endUs + 1e-3;
        const wfWin = wakeWindowByGpuKernel.get(`${g}:${rec.kernel_idx}`);
        const hasWfWin =
          !hasRecWin &&
          wfWin !== undefined &&
          wfWin.minStartUs >= startUs - 1e-3 &&
          wfWin.minStartUs <= endUs + 1e-3;
        const rawAnchor = hasRecWin ? recWs : hasWfWin ? wfWin.minStartUs : startUs;
        const clampedStart = Math.max(startUs, Math.min(endUs - waitUs, rawAnchor));
        waitStartUs = clampedStart;
        waitEndUs = Math.min(endUs, clampedStart + waitUs);
        waitLeftPct = Math.max(0, Math.min(100 - waitWidthPct, ((clampedStart - startUs) / durUs) * 100));
      }

      return {
        key: `${g}-${rec.kernel_idx}`,
        kernelIdx: rec.kernel_idx,
        kernelName: k?.name ?? `kernel_${rec.kernel_idx}`,
        role: k?.role ?? 'compute',
        coSource: k?.co_source ?? '',
        bindingMode: k?.binding_mode ?? '',
        gpuId: g,
        leftPct,
        widthPct,
        launchLeftPct,
        launchWidthPct,
        waitLeftPct,
        waitWidthPct,
        startUs,
        endUs,
        durUs,
        launchUs,
        waitUs,
        waitStartUs,
        waitEndUs,
        record: rec,
        kernel: k,
      };
    });

    rows.push({
      gpuId: g,
      nodeId,
      label: numNodes > 1 ? `GPU ${String(g).padStart(2, '0')} · N${nodeId}` : `GPU ${String(g).padStart(2, '0')}`,
      segments,
      totalWaitUs: Number(totalWaitUs.toFixed(3)),
      totalActiveUs: Number(totalActiveUs.toFixed(3)),
    });
  }

  const barriers: GanttBarrierMarker[] = (report.kernels ?? [])
    .filter((k) => k.role === 'comm')
    .map((k) => ({
      kernelIdx: k.index,
      kernelName: k.name,
      startPct: Math.min(100, (Math.max(0, k.min_start_us) / totalUs) * 100),
      endPct: Math.min(100, (Math.max(0, k.max_end_us) / totalUs) * 100),
      arrivalSkewUs: Number(k.arrival_skew_us || 0),
      finishSkewUs: Number(k.finish_skew_us || 0),
    }));

  const nTicks = Math.max(2, options?.tickCount ?? 5);
  const ticksUs: number[] = [];
  for (let i = 0; i <= nTicks; i += 1) {
    ticksUs.push(Number(((totalUs * i) / nTicks).toFixed(2)));
  }

  return {
    totalUs,
    ticksUs,
    nodes: Array.from({ length: numNodes }, (_, i) => i),
    rows,
    totalGpuCount: numGpus,
    visibleGpuCount: rows.length,
    barriers,
  };
}
