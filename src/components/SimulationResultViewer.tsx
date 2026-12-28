import React, { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  FileSearch,
  FileText,
  Info,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import type {
  ArtifactEntry,
  CatalogResponse,
  ExecutionDisclosureEntry,
  ExecutionDisclosuresPayload,
  SimulationRunPayload,
} from '../types';
import {
  computeHbmBreakdown,
  formatCompactTokens,
  formatFixed,
  formatSignedPct,
  summarizeSweep,
} from '../utils/simFormat';
import { formatBucketShort } from '../utils/workloadBuckets';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { downloadArtifactViaFetch } from '../utils/download';
import { ArtifactInspectorModal } from './ArtifactInspectorModal';
import { CommBlockingSwimlane } from './CommBlockingSwimlane';
import { KernelStoreAuditCard } from './KernelStoreAuditCard';
import { LockstepTimelinePanel } from './LockstepTimelinePanel';
import { ModelOperatorGraphPanel } from './ModelOperatorGraphPanel';
import { SortableTh } from './SortableTh';

export type ResultSubmenuTab = 'overview' | 'analysis' | 'artifacts';

interface SimulationResultViewerProps {
  catalog: CatalogResponse;
  runPayload: SimulationRunPayload;
  headerAction?: React.ReactNode;
  initialTab?: ResultSubmenuTab;
  activeTab?: ResultSubmenuTab;
  onTabChange?: (tab: ResultSubmenuTab) => void;
  onSwitchToCycleMode?: () => void;
}

function formatBytes(bytes: number | undefined): string {
  if (!bytes || !Number.isFinite(bytes)) return '—';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function extractDisclosuresArray(raw: unknown): ExecutionDisclosureEntry[] {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.filter((item): item is ExecutionDisclosureEntry => Boolean(asRecord(item)));
  }
  const obj = asRecord(raw);
  if (!obj) return [];
  const entries = obj.entries;
  if (Array.isArray(entries)) {
    return entries.filter((item): item is ExecutionDisclosureEntry => Boolean(asRecord(item)));
  }
  return [];
}

function dedupeDisclosures(sources: unknown[]): ExecutionDisclosureEntry[] {
  const seen = new Set<string>();
  const out: ExecutionDisclosureEntry[] = [];
  for (const src of sources) {
    for (const raw of extractDisclosuresArray(src)) {
      const stage = String(raw.stage ?? 'L4');
      const code = String(raw.code ?? '');
      const severity = String(raw.severity ?? 'info').toLowerCase();
      const summary = String(raw.summary ?? '');
      const detail = String(raw.detail ?? '');
      const key = `${stage}|${code}|${severity}|${summary}|${detail}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({
        ...raw,
        stage,
        code,
        severity,
        summary: summary || undefined,
        detail,
      });
    }
  }
  const sevRank: Record<string, number> = { critical: 0, major: 1, info: 2 };
  const stageRank: Record<string, number> = { L4: 0, L3: 1, L2: 2, L1: 3 };
  out.sort((a, b) => {
    const sA = sevRank[String(a.severity).toLowerCase()] ?? 3;
    const sB = sevRank[String(b.severity).toLowerCase()] ?? 3;
    if (sA !== sB) return sA - sB;
    const tA = stageRank[String(a.stage).toUpperCase()] ?? 9;
    const tB = stageRank[String(b.stage).toUpperCase()] ?? 9;
    if (tA !== tB) return tA - tB;
    return String(a.code).localeCompare(String(b.code));
  });
  return out;
}

function formatQuantificationKv(key: string, value: unknown): string {
  if (value == null) return '—';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return '—';
    if (key === 'hit_rate' && value >= 0 && value <= 1) {
      return `${(value * 100).toFixed(1)}%`;
    }
    if (key.endsWith('_pct')) return `${value.toFixed(2)}%`;
    if (Number.isInteger(value)) return String(value);
    return value.toFixed(Math.abs(value) >= 10 ? 2 : 3);
  }
  if (typeof value === 'string') return value.length > 36 ? `${value.slice(0, 33)}...` : value;
  try {
    const serialized = JSON.stringify(value);
    return serialized.length > 36 ? `${serialized.slice(0, 33)}...` : serialized;
  } catch {
    return String(value);
  }
}

interface V2HydrationInfo {
  streamEventGraph: {
    present: boolean;
    streamsCount: number;
    nodesCount: number;
    dagAcyclic: boolean | null;
    sharedExpertAltStream: boolean | null;
    fallback065: boolean;
  } | null;
  graphCaptureAndJit: {
    present: boolean;
    captureMode: string | null;
    bucketsCount: number;
    bucketsMax: number | null;
    jitCount: number;
  } | null;
  persistentMoeScheduling: {
    present: boolean;
    mode: string;
    enabled: boolean;
    source: string | null;
  } | null;
}

function extractV2HydrationInfo(
  bundleRaw: unknown,
  disclosures: ExecutionDisclosureEntry[]
): V2HydrationInfo {
  const bundle = asRecord(bundleRaw);
  const execGraph = asRecord(bundle?.execution_graph);
  const fwProfile = asRecord(bundle?.framework_profile);
  const fwFeatures = asRecord(bundle?.framework_features);
  const has065Disclosure = disclosures.some((d) => {
    const code = String(d.code ?? '').toLowerCase();
    return code.includes('065') || code.includes('heuristic_overlap');
  });

  // 1. stream_event_graph
  const seg =
    asRecord(execGraph?.stream_event_graph) ??
    asRecord(fwProfile?.stream_event_graph) ??
    asRecord(fwFeatures?.stream_event_graph);
  let streamEventGraph: V2HydrationInfo['streamEventGraph'] = null;
  if (seg || has065Disclosure) {
    const streamsVal = seg?.streams;
    const streamsCount = Array.isArray(streamsVal)
      ? streamsVal.length
      : typeof streamsVal === 'number'
        ? streamsVal
        : 0;
    const nodesVal = seg?.nodes;
    const nodesCount = Array.isArray(nodesVal)
      ? nodesVal.length
      : typeof nodesVal === 'number'
        ? nodesVal
        : 0;
    const ov = asRecord(seg?.overlap_summary);
    const altStreamRaw = ov?.shared_expert_alt_stream ?? seg?.shared_expert_alt_stream;
    const sharedExpertAltStream = typeof altStreamRaw === 'boolean' ? altStreamRaw : null;
    const dagAcyclic = typeof seg?.dag_acyclic === 'boolean' ? seg.dag_acyclic : null;
    const validSeg = Boolean(seg && (streamsCount > 0 || nodesCount > 0));
    streamEventGraph = {
      present: validSeg,
      streamsCount,
      nodesCount,
      dagAcyclic,
      sharedExpertAltStream,
      fallback065: has065Disclosure || !validSeg,
    };
  }

  // 2. graph_capture_and_jit
  const gcj =
    asRecord(execGraph?.graph_capture_and_jit) ??
    asRecord(fwProfile?.graph_capture_and_jit) ??
    asRecord(fwFeatures?.graph_capture_and_jit);
  let graphCaptureAndJit: V2HydrationInfo['graphCaptureAndJit'] = null;
  if (gcj) {
    const rawBuckets = Array.isArray(gcj.capture_buckets) ? gcj.capture_buckets : [];
    const numBuckets = rawBuckets
      .map((b) => (typeof b === 'number' ? b : Number(b)))
      .filter((n) => Number.isFinite(n) && n > 0);
    const bucketsMax = numBuckets.length > 0 ? Math.max(...numBuckets) : null;
    const jitInv = Array.isArray(gcj.jit_inventory) ? gcj.jit_inventory : [];
    graphCaptureAndJit = {
      present: true,
      captureMode: typeof gcj.capture_mode === 'string' ? gcj.capture_mode : null,
      bucketsCount: rawBuckets.length,
      bucketsMax,
      jitCount: jitInv.length,
    };
  }

  // 3. persistent_moe_scheduling
  const pms =
    asRecord(execGraph?.persistent_moe_scheduling) ??
    asRecord(fwProfile?.persistent_moe_scheduling) ??
    asRecord(fwFeatures?.persistent_moe_scheduling);
  let persistentMoeScheduling: V2HydrationInfo['persistentMoeScheduling'] = null;
  if (pms) {
    const mode = String(pms.mode ?? pms.scheduling_mode ?? 'wave_quantized');
    const enabled =
      typeof pms.enabled === 'boolean'
        ? pms.enabled
        : mode === 'persistent_tile' || mode === 'persistent_ticket';
    persistentMoeScheduling = {
      present: true,
      mode,
      enabled,
      source: typeof pms.source === 'string' ? pms.source : null,
    };
  }

  return { streamEventGraph, graphCaptureAndJit, persistentMoeScheduling };
}

export const SimulationResultViewer: React.FC<SimulationResultViewerProps> = ({
  runPayload,
  headerAction,
  initialTab = 'overview',
  activeTab,
  onTabChange,
  onSwitchToCycleMode,
}) => {
  const [internalTab, setInternalTab] = useState<ResultSubmenuTab>(initialTab);
  const resultTab = activeTab ?? internalTab;
  const setResultTab = (next: ResultSubmenuTab) => {
    setInternalTab(next);
    onTabChange?.(next);
  };

  const [trendMode, setTrendMode] = useState<'perf' | 'latency'>('perf');
  const [selectedBucketFilter, setSelectedBucketFilter] = useState<string>('all');
  const [showSweepTable, setShowSweepTable] = useState(true);
  const [showDisclosuresCard, setShowDisclosuresCard] = useState(true);
  const [showRefTable, setShowRefTable] = useState(false);
  const [showServingDetails, setShowServingDetails] = useState(false);
  const [showMarkdownPreview, setShowMarkdownPreview] = useState(false);
  const [inspectArtifact, setInspectArtifact] = useState<ArtifactEntry | null>(null);

  const [sweepSort, setSweepSort] = useState<
    SortState<
      | 'bucket'
      | 'point'
      | 'ttft50'
      | 'ttft99'
      | 'itl'
      | 'inter'
      | 'tot'
      | 'comm'
      | 'maxSeq'
      | 'replay'
      | 'eagerFb'
      | 'slo'
    > | null
  >(null);
  const [refSort, setRefSort] = useState<
    SortState<'conc' | 'refInter' | 'simInter' | 'interErr' | 'refTot' | 'simTot' | 'totErr'> | null
  >(null);
  const [l4Sort, setL4Sort] = useState<
    SortState<'point' | 'graph' | 'mixed' | 'host' | 'kv' | 'preempt' | 'maxSeq' | 'replay' | 'eagerFb'> | null
  >(null);

  useEffect(() => {
    setSelectedBucketFilter('all');
  }, [runPayload.run_id]);

  const report = runPayload.report;
  const allResults = report.serving_report.results ?? [];
  const refComp = report.serving_report.reference_comparison ?? null;
  const hwSummary = runPayload.resolved_hw_summary;
  const isCustomResult = runPayload.input_source === 'custom' || hwSummary?.gpu_arch_mode === 'custom';
  const isCycleRun = report.modes?.kernel_isa === 'cycle';

  const uniqueBuckets = useMemo(() => {
    const map = new Map<string, string>();
    for (const r of allResults) {
      if (r.workload_bucket_id && r.workload_bucket) {
        map.set(r.workload_bucket_id, r.workload_bucket);
      }
    }
    return Array.from(map.entries()).map(([id, label]) => ({ id, label }));
  }, [allResults]);

  const filteredResults = useMemo(() => {
    if (selectedBucketFilter === 'all' || uniqueBuckets.length <= 1) {
      return allResults;
    }
    return allResults.filter((r) => r.workload_bucket_id === selectedBucketFilter);
  }, [allResults, selectedBucketFilter, uniqueBuckets.length]);

  const sortedSweepResults = useMemo(() => {
    return sortRows(filteredResults, sweepSort, {
      bucket: (r) => (r.isl ?? 0) * 100_000 + (r.osl ?? 0),
      point: (r) => r.concurrency ?? r.qps ?? 0,
      ttft50: (r) => r.ttft_p50_ms,
      ttft99: (r) => r.ttft_p99_ms,
      itl: (r) => r.itl_mean_ms,
      inter: (r) => r.interactivity,
      tot: (r) => r.tot_tok_s_gpu,
      comm: (r) => r.avg_comm_share_pct,
      maxSeq: (r) => r.max_active_seqs ?? -1,
      replay: (r) => r.graph_replay_steps ?? -1,
      eagerFb: (r) => r.eager_fallback_steps ?? -1,
      slo: (r) => (r.slo_pass ? 1 : 0),
    });
  }, [filteredResults, sweepSort]);

  const sortedRefPoints = useMemo(() => {
    const pts = refComp?.points ?? [];
    return sortRows(pts, refSort, {
      conc: (p) => p.concurrency,
      refInter: (p) => p.ref_interactivity,
      simInter: (p) => p.sim_interactivity,
      interErr: (p) => Math.abs(p.inter_err_pct),
      refTot: (p) => p.ref_tot_tok_s_gpu,
      simTot: (p) => p.sim_tot_tok_s_gpu,
      totErr: (p) => Math.abs(p.tot_err_pct),
    });
  }, [refComp?.points, refSort]);

  const sortedL4Results = useMemo(() => {
    return sortRows(allResults, l4Sort, {
      point: (r) => r.concurrency ?? r.qps ?? 0,
      graph: (r) => r.graph_hit_pct,
      mixed: (r) => r.mixed_step_pct,
      host: (r) => r.host_bound_pct,
      kv: (r) => r.peak_kv_pct,
      preempt: (r) => r.preemptions,
      maxSeq: (r) => r.max_active_seqs ?? -1,
      replay: (r) => r.graph_replay_steps ?? -1,
      eagerFb: (r) => r.eager_fallback_steps ?? -1,
    });
  }, [allResults, l4Sort]);

  const hasStepGraphStats = useMemo(
    () =>
      allResults.some(
        (r) =>
          r.max_active_seqs != null ||
          r.graph_replay_steps != null ||
          r.eager_fallback_steps != null
      ),
    [allResults]
  );

  const reportRecord = report as unknown as Record<string, unknown>;
  const effectiveBundle =
    asRecord(reportRecord.framework_bundle) ?? asRecord(runPayload.framework_bundle);

  const disclosures = useMemo(() => {
    const bundleProv = asRecord(effectiveBundle?.provenance);
    return dedupeDisclosures([
      report.execution_disclosures,
      bundleProv?.execution_disclosures,
      effectiveBundle?.execution_disclosures,
    ]);
  }, [report.execution_disclosures, effectiveBundle]);

  const disclosureCounts = useMemo(() => {
    let critical = 0;
    let major = 0;
    let info = 0;
    for (const d of disclosures) {
      const s = String(d.severity).toLowerCase();
      if (s === 'critical') critical += 1;
      else if (s === 'major') major += 1;
      else info += 1;
    }
    return { critical, major, info, total: disclosures.length };
  }, [disclosures]);

  const v2Hydration = useMemo(
    () => extractV2HydrationInfo(effectiveBundle, disclosures),
    [effectiveBundle, disclosures]
  );

  const maxCaptureBucket = v2Hydration.graphCaptureAndJit?.bucketsMax ?? 512;
  const hasExplicitDisclosuresField =
    report.execution_disclosures != null ||
    asRecord(effectiveBundle?.provenance)?.execution_disclosures != null;
  const hasAnyV2Hydration = Boolean(
    v2Hydration.streamEventGraph ||
      v2Hydration.graphCaptureAndJit ||
      v2Hydration.persistentMoeScheduling
  );
  const showAuditDisclosureSection =
    hasExplicitDisclosuresField || disclosures.length > 0 || hasAnyV2Hydration;
  const disclosureMetaObj = asRecord(report.execution_disclosures) as ExecutionDisclosuresPayload | null;

  const hasRefPoints = Boolean(
    !isCustomResult &&
      uniqueBuckets.length <= 1 &&
      refComp &&
      refComp.matched !== false &&
      Array.isArray(refComp.points) &&
      refComp.points.length > 0
  );

  const sloEnabled = Boolean(
    hwSummary?.slo_targets?.enabled || allResults.some((r) => typeof r.slo_pass === 'boolean')
  );
  const sloPassedRows = allResults.filter((r) => r.slo_pass === true);
  const sloPeakGoodputTot = sloPassedRows.reduce((acc, r) => Math.max(acc, r.tot_tok_s_gpu), 0);

  const sweepSummary = useMemo(() => summarizeSweep(filteredResults), [filteredResults]);
  const hbmSegments = useMemo(
    () => computeHbmBreakdown(report.serving_report.hbm_budget),
    [report]
  );

  const chartData = useMemo(() => {
    const refMap = new Map(
      (hasRefPoints ? refComp?.points ?? [] : []).map((p) => [p.concurrency, p])
    );
    const multiBucket = uniqueBuckets.length > 1 && selectedBucketFilter === 'all';
    return filteredResults.map((r) => {
      const refPt = r.concurrency != null ? refMap.get(r.concurrency) : undefined;
      const basePt =
        r.point_label ??
        (r.concurrency != null ? `C=${r.concurrency}` : `QPS=${formatFixed(r.qps, 1)}`);
      const label =
        multiBucket && r.isl && r.osl
          ? `${formatBucketShort(r.isl, r.osl)} ${basePt}`
          : basePt;
      return {
        pointLabel: label,
        simInteractivity: Number(r.interactivity.toFixed(2)),
        simTotPerGpu: Number(r.tot_tok_s_gpu.toFixed(1)),
        refInteractivity: refPt ? Number(refPt.ref_interactivity.toFixed(2)) : undefined,
        refTotPerGpu: refPt ? Number(refPt.ref_tot_tok_s_gpu.toFixed(1)) : undefined,
        ttftP50: Number(r.ttft_p50_ms.toFixed(1)),
        ttftP90: Number(r.ttft_p90_ms.toFixed(1)),
        ttftP99: Number(r.ttft_p99_ms.toFixed(1)),
        itlMean: Number(r.itl_mean_ms.toFixed(2)),
        commSharePct: Number(r.avg_comm_share_pct.toFixed(1)),
        peakKvPct: Number(r.peak_kv_pct.toFixed(1)),
      };
    });
  }, [filteredResults, refComp, hasRefPoints, uniqueBuckets.length, selectedBucketFilter]);

  const ks = report.kernel_summary;
  const kernelStoreAudit = runPayload.layer_compute_probe?.l2_summary?.kernel_store_audit ?? null;
  const assetCoverage = ks?.asset_coverage ?? null;
  const lockstepReport = runPayload.microscope_report?.lockstep_layer ?? null;
  const commWindowV3 =
    lockstepReport?.comm_window_v3 ?? ks?.lockstep_layer?.comm_window_v3 ?? null;
  const fallbackStage4d = runPayload.microscope_report?.points?.[0]?.stage_4d ?? null;
  const missingOps =
    runPayload.microscope_report?.missing_operators ?? ks?.missing_operators ?? [];

  const artifacts = runPayload.artifacts ?? [];
  const perfettoArtifact = useMemo(
    () =>
      artifacts.find(
        (a) =>
          a.name === 'perfetto_lockstep_timeline.json' ||
          a.rel_path.endsWith('perfetto_lockstep_timeline.json') ||
          a.name === 'perfetto_timeline.json' ||
          a.rel_path.endsWith('perfetto_timeline.json')
      ) ?? null,
    [artifacts]
  );
  const markdownArtifact = useMemo(
    () => artifacts.find((a) => a.name.endsWith('.md')) ?? null,
    [artifacts]
  );

  const resultTabs: Array<{ id: ResultSubmenuTab; label: string }> = [
    { id: 'overview', label: '性能总览' },
    { id: 'analysis', label: '算子调用图与通信锁步' },
    {
      id: 'artifacts',
      label: `产物导出 (${artifacts.length})`,
    },
  ];

  const handleDownloadMarkdown = () => {
    if (markdownArtifact) {
      downloadArtifactViaFetch(markdownArtifact.rel_path, markdownArtifact.name);
      return;
    }
    if (!runPayload.markdown) return;
    const blob = new Blob([runPayload.markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `heterosim_${runPayload.run_id}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4">
      {/* Run Context & 3-View Result Tab Bar */}
      <div className="bg-white border border-slate-200 rounded-lg p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="font-mono text-slate-700 truncate">
            <strong className="text-slate-900">{report.serving_report.model}</strong> ·{' '}
            {ks.effective_gpus ?? '—'}×{' '}
            {hwSummary?.gpu_spec.name ?? report.framework_summary.gpu.toUpperCase()} ·{' '}
            {report.framework_summary.parallel} ·{' '}
            <span className={isCycleRun ? 'text-rose-700 font-semibold' : 'text-slate-700 font-medium'}>
              {isCycleRun ? 'Cycle · .co' : 'Fast · Heuristic'}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 min-w-0 max-w-full">
            <span className="font-mono text-[11px] text-slate-500 tabular-nums truncate max-w-full">
              Run {runPayload.run_id} · {formatFixed(report.total_elapsed_s, 2)}s
            </span>
            {headerAction}
          </div>
        </div>

        <div
          role="tablist"
          aria-label={'仿真结果视图'}
          className="grid grid-cols-3 gap-1 bg-slate-100 p-1 rounded-md"
        >
          {resultTabs.map((tab) => {
            const active = resultTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setResultTab(tab.id)}
                className={`px-3 py-1.5 rounded text-xs font-medium transition-colors whitespace-nowrap truncate ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-white hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* ==================== VIEW 1: PERFORMANCE OVERVIEW ==================== */}
      {resultTab === 'overview' && (
        <div className="space-y-4">
          {/* 4-Metric KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500 truncate">{'峰值单卡吞吐'}</div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {formatFixed(sweepSummary.peakTotPerGpu, 1)}
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                tok/s ·{' '}
                {sweepSummary.peakTotConcurrency != null
                  ? `C=${sweepSummary.peakTotConcurrency}`
                  : '开环'}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">{'峰值单用户交互速率'}</div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {formatFixed(sweepSummary.peakInteractivity, 1)}
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                tok/s/user ·{' '}
                {sweepSummary.peakInteractivityConcurrency != null
                  ? `C=${sweepSummary.peakInteractivityConcurrency}`
                  : '开环'}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">
                {sloEnabled ? 'SLO 达标有效吞吐' : '最低首字延迟 TTFT (P50)'}
              </div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {sloEnabled
                  ? sloPassedRows.length > 0
                    ? formatFixed(sloPeakGoodputTot, 1)
                    : '0.0'
                  : formatFixed(sweepSummary.minTtftMs, 1)}
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                {sloEnabled
                  ? `${sloPassedRows.length}/${allResults.length} 个点达标`
                  : `ms · 抢占 ${sweepSummary.totalPreemptions}`}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">{'仿真耗时与模式'}</div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {formatFixed(report.total_elapsed_s, 2)}s
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono truncate">
                {isCycleRun
                  ? `${ks.oracle_sim_calls ?? 0} .co sims · ${ks.oracle_cache_hits ?? 0} hits`
                  : 'Fast 启发式估算'}
              </div>
            </div>
          </div>

          {/* Primary Scaling Curve */}
          <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {hasRefPoints
                    ? '并发扩展曲线：单用户交互速率 vs 单卡总吞吐'
                    : uniqueBuckets.length > 1
                      ? '多维负载桶性能扩展趋势'
                      : '并发扫描性能趋势'}
                </h3>
                <div className="text-xs text-slate-500 mt-0.5 font-mono">
                  {hasRefPoints && refComp
                    ? `基线 ${refComp.reference}（交互误差 ${refComp.inter_mape_pct}% · 吞吐误差 ${refComp.tot_mape_pct}%）`
                    : uniqueBuckets.length > 1
                      ? `${uniqueBuckets.length} 个 (ISL/OSL) 负载桶 × 当前展示 ${filteredResults.length} 个数据点`
                      : '端到端吞吐、交互速率与延迟扫描曲线'}
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {uniqueBuckets.length > 1 && (
                  <select
                    aria-label={'筛选负载桶'}
                    value={selectedBucketFilter}
                    onChange={(e) => setSelectedBucketFilter(e.target.value)}
                    className="h-8 px-2 text-xs bg-white border border-slate-300 rounded-md text-slate-800"
                  >
                    <option value="all">{`全部负载桶 (${uniqueBuckets.length})`}</option>
                    {uniqueBuckets.map((b) => (
                      <option key={b.id} value={b.id}>
                        {b.label}
                      </option>
                    ))}
                  </select>
                )}
                <div className="inline-flex p-0.5 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => setTrendMode('perf')}
                    className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap ${
                      trendMode === 'perf' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                    }`}
                  >
                    {'吞吐与交互速率'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setTrendMode('latency')}
                    className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap ${
                      trendMode === 'latency'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600'
                    }`}
                  >
                    {'延迟与 KV/通信占比'}
                  </button>
                </div>
              </div>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                {trendMode === 'perf' ? (
                  <LineChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="pointLabel" tick={{ fontSize: 11, fill: '#475569' }} />
                    <YAxis
                      yAxisId="left"
                      tick={{ fontSize: 11, fill: '#475569' }}
                      label={{
                        value: 'Tok/s/GPU',
                        angle: -90,
                        position: 'insideLeft',
                        style: { fontSize: 11, fill: '#64748b' },
                      }}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
                      tick={{ fontSize: 11, fill: '#475569' }}
                      label={{
                        value: 'Interactivity',
                        angle: 90,
                        position: 'insideRight',
                        style: { fontSize: 11, fill: '#64748b' },
                      }}
                    />
                    <Tooltip contentStyle={{ fontSize: 12, borderRadius: 6, borderColor: '#cbd5e1' }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line yAxisId="left" type="monotone" dataKey="simTotPerGpu" name="Sim Tot/GPU (tok/s)" stroke="#be123c" strokeWidth={2.2} dot={{ r: 4 }} />
                    {hasRefPoints && (
                      <Line yAxisId="left" type="monotone" dataKey="refTotPerGpu" name="Ref Tot/GPU (tok/s)" stroke="#be123c" strokeDasharray="5 5" strokeWidth={1.6} dot={{ r: 3 }} />
                    )}
                    <Line yAxisId="right" type="monotone" dataKey="simInteractivity" name="Sim Interactivity (tok/s/u)" stroke="#0f172a" strokeWidth={2.2} dot={{ r: 4 }} />
                    {hasRefPoints && (
                      <Line yAxisId="right" type="monotone" dataKey="refInteractivity" name="Ref Interactivity (tok/s/u)" stroke="#64748b" strokeDasharray="5 5" strokeWidth={1.6} dot={{ r: 3 }} />
                    )}
                  </LineChart>
                ) : (
                  <LineChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="pointLabel" tick={{ fontSize: 11, fill: '#475569' }} />
                    <YAxis
                      yAxisId="left"
                      tick={{ fontSize: 11, fill: '#475569' }}
                      label={{ value: 'Latency (ms)', angle: -90, position: 'insideLeft', style: { fontSize: 11, fill: '#64748b' } }}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
                      tick={{ fontSize: 11, fill: '#475569' }}
                      label={{ value: 'Utilization (%)', angle: 90, position: 'insideRight', style: { fontSize: 11, fill: '#64748b' } }}
                    />
                    <Tooltip contentStyle={{ fontSize: 12, borderRadius: 6, borderColor: '#cbd5e1' }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line yAxisId="left" type="monotone" dataKey="ttftP50" name="TTFT P50 (ms)" stroke="#0f172a" strokeWidth={2} />
                    <Line yAxisId="left" type="monotone" dataKey="ttftP99" name="TTFT P99 (ms)" stroke="#be123c" strokeWidth={1.8} strokeDasharray="4 4" />
                    <Line yAxisId="left" type="monotone" dataKey="itlMean" name="ITL Mean (ms)" stroke="#0284c7" strokeWidth={2} />
                    <Line yAxisId="right" type="monotone" dataKey="commSharePct" name="Comm Share (%)" stroke="#d97706" strokeWidth={1.8} />
                    <Line yAxisId="right" type="monotone" dataKey="peakKvPct" name="Peak KV (%)" stroke="#16a34a" strokeWidth={1.8} />
                  </LineChart>
                )}
              </ResponsiveContainer>
            </div>
          </section>

          {/* Sweep Metrics Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <button
              type="button"
              aria-expanded={showSweepTable}
              onClick={() => setShowSweepTable((v) => !v)}
              className="w-full px-5 py-3.5 flex items-center justify-between gap-3 text-left hover:bg-slate-50 transition-colors"
            >
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {'并发扫描详细指标表'}
                </h3>
                <div className="text-xs font-mono text-slate-500 tabular-nums mt-0.5">
                  {`${sortedSweepResults.length} 个扫描点 · TTFT / ITL / 交互速率 / 单卡吞吐 / 通信占比`}
                </div>
              </div>
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                <span>{showSweepTable ? '收起' : '展开'}</span>
                {showSweepTable ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
              </span>
            </button>
            {showSweepTable && (
              <div className="overflow-x-auto border-t border-slate-200">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      {uniqueBuckets.length > 1 && (
                        <SortableTh label="ISL/OSL" sortKey="bucket" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-2 whitespace-nowrap" />
                      )}
                      <SortableTh label="Point" sortKey="point" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-2 whitespace-nowrap" />
                      <SortableTh label="TTFT P50" sortKey="ttft50" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      <SortableTh label="TTFT P99" sortKey="ttft99" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      <SortableTh label="ITL Mean" sortKey="itl" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      <SortableTh label="Inter" sortKey="inter" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      <SortableTh label="Tot/GPU" sortKey="tot" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      <SortableTh label="Comm%" sortKey="comm" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      {hasStepGraphStats && (
                        <>
                          <SortableTh label="MaxSeq" sortKey="maxSeq" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                          <SortableTh label="Replay" sortKey="replay" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                          <SortableTh label="EagerFB" sortKey="eagerFb" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                        </>
                      )}
                      {sloEnabled && (
                        <SortableTh label="SLO" sortKey="slo" sort={sweepSort} onSort={(k, d) => setSweepSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                    {sortedSweepResults.map((r, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/70">
                        {uniqueBuckets.length > 1 && (
                          <td className="py-2 px-2 text-slate-600 whitespace-nowrap">
                            {r.isl ?? '—'}/{r.osl ?? '—'}
                          </td>
                        )}
                        <td className="py-2 px-2 font-semibold text-slate-900 whitespace-nowrap">
                          {r.point_label ??
                            (r.concurrency != null ? `C=${r.concurrency}` : `QPS=${formatFixed(r.qps, 1)}`)}
                        </td>
                        <td className="py-2 px-2 text-right whitespace-nowrap">{formatFixed(r.ttft_p50_ms, 0)} ms</td>
                        <td className="py-2 px-2 text-right whitespace-nowrap">{formatFixed(r.ttft_p99_ms, 0)} ms</td>
                        <td className="py-2 px-2 text-right whitespace-nowrap">{formatFixed(r.itl_mean_ms, 1)} ms</td>
                        <td className="py-2 px-2 text-right font-semibold text-slate-900 whitespace-nowrap">
                          {formatFixed(r.interactivity, 1)}
                        </td>
                        <td className="py-2 px-2 text-right font-semibold text-rose-700 whitespace-nowrap">
                          {formatFixed(r.tot_tok_s_gpu, 1)}
                        </td>
                        <td className="py-2 px-2 text-right whitespace-nowrap">{formatFixed(r.avg_comm_share_pct, 1)}%</td>
                        {hasStepGraphStats && (() => {
                          const eagerFb = r.eager_fallback_steps ?? 0;
                          const aboveBucket =
                            eagerFb > 0 &&
                            ((r.max_active_seqs ?? 0) > maxCaptureBucket ||
                              (r.concurrency ?? 0) >= 1024);
                          return (
                            <>
                              <td className="py-2 px-2 text-right text-slate-700 whitespace-nowrap">
                                {r.max_active_seqs != null ? r.max_active_seqs : '—'}
                              </td>
                              <td className="py-2 px-2 text-right text-slate-700 whitespace-nowrap">
                                {r.graph_replay_steps != null ? r.graph_replay_steps : '—'}
                              </td>
                              <td
                                className="py-2 px-2 text-right whitespace-nowrap"
                                title={
                                  aboveBucket
                                    ? `并发超过最大捕获桶 (${maxCaptureBucket})，已触发 ${eagerFb} 步 eager fallback`
                                    : eagerFb > 0
                                      ? `触发 ${eagerFb} 步 eager fallback`
                                      : undefined
                                }
                              >
                                {r.eager_fallback_steps != null ? (
                                  eagerFb > 0 ? (
                                    <span
                                      className={`inline-flex items-center px-1.5 py-0.5 rounded border text-[10px] font-semibold ${
                                        aboveBucket
                                          ? 'bg-rose-50 text-rose-800 border-rose-200'
                                          : 'bg-amber-50 text-amber-800 border-amber-200'
                                      }`}
                                    >
                                      {eagerFb}
                                    </span>
                                  ) : (
                                    <span className="text-slate-400">0</span>
                                  )
                                ) : (
                                  '—'
                                )}
                              </td>
                            </>
                          );
                        })()}
                        {sloEnabled && (
                          <td className="py-2 px-2 text-right whitespace-nowrap" title={(r.slo_violations ?? []).join('; ')}>
                            {r.slo_pass ? (
                              <span className="inline-flex items-center gap-0.5 text-emerald-700 font-semibold">
                                <CheckCircle2 className="w-3 h-3" />
                                PASS
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-0.5 text-rose-700 font-semibold">
                                <XCircle className="w-3 h-3" />
                                FAIL
                              </span>
                            )}
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Accuracy Audit & Transparent Disclosures (Disclosures & v2 Hydration) */}
          {showAuditDisclosureSection && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <button
                type="button"
                aria-expanded={showDisclosuresCard}
                onClick={() => setShowDisclosuresCard((v) => !v)}
                className="w-full px-5 py-3.5 flex flex-wrap items-center justify-between gap-2 text-left hover:bg-slate-50 transition-colors"
              >
                <div className="min-w-0">
                  <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                    <ShieldAlert className="w-4 h-4 text-slate-700 shrink-0" />
                    {'精度审计与透明披露（Disclosures & v2 水合状态）'}
                  </h3>
                  <div className="flex flex-wrap items-center gap-1.5 mt-1 text-[10px] font-mono tabular-nums">
                    {disclosureCounts.critical > 0 && (
                      <span className="px-1.5 py-0.5 rounded border bg-rose-50 text-rose-800 border-rose-200 font-semibold">
                        critical {disclosureCounts.critical}
                      </span>
                    )}
                    {disclosureCounts.major > 0 && (
                      <span className="px-1.5 py-0.5 rounded border bg-amber-50 text-amber-800 border-amber-200 font-semibold">
                        major {disclosureCounts.major}
                      </span>
                    )}
                    {disclosureCounts.info > 0 && (
                      <span className="px-1.5 py-0.5 rounded border bg-slate-100 text-slate-700 border-slate-200">
                        info {disclosureCounts.info}
                      </span>
                    )}
                    {disclosureCounts.total === 0 && (
                      <span className="px-1.5 py-0.5 rounded border bg-emerald-50 text-emerald-800 border-emerald-200 font-medium">
                        0 项披露 · 严格零损
                      </span>
                    )}
                    {disclosureMetaObj?.schema && (
                      <span className="text-slate-400">{disclosureMetaObj.schema}</span>
                    )}
                  </div>
                </div>
                <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                  <span>{showDisclosuresCard ? '收起' : '展开'}</span>
                  {showDisclosuresCard ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                </span>
              </button>

              {showDisclosuresCard && (
                <div className="px-5 py-4 border-t border-slate-200 space-y-3">
                  {/* Active image_catalog v2 hydration pills */}
                  {hasAnyV2Hydration && (
                    <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                      <span className="font-sans text-[11px] font-medium text-slate-500 mr-0.5">
                        v2 水合:
                      </span>
                      {v2Hydration.streamEventGraph && (
                        <span
                          className={`inline-flex items-center gap-1.5 px-2 py-1 rounded border ${
                            v2Hydration.streamEventGraph.fallback065
                              ? 'bg-amber-50 text-amber-900 border-amber-200'
                              : 'bg-emerald-50 text-emerald-900 border-emerald-200'
                          }`}
                        >
                          <span className="font-semibold">stream_event_graph</span>
                          <span>
                            {v2Hydration.streamEventGraph.present
                              ? `streams=${v2Hydration.streamEventGraph.streamsCount}`
                              : 'fallback 0.65'}
                          </span>
                          {v2Hydration.streamEventGraph.dagAcyclic != null && (
                            <span
                              className={
                                v2Hydration.streamEventGraph.dagAcyclic
                                  ? 'text-emerald-700'
                                  : 'text-rose-700 font-semibold'
                              }
                            >
                              {v2Hydration.streamEventGraph.dagAcyclic ? 'dag_acyclic=true' : 'dag_acyclic=false'}
                            </span>
                          )}
                          {v2Hydration.streamEventGraph.sharedExpertAltStream != null && (
                            <span>
                              alt_stream={String(v2Hydration.streamEventGraph.sharedExpertAltStream)}
                            </span>
                          )}
                          {v2Hydration.streamEventGraph.fallback065 && (
                            <span className="font-sans text-[10px] font-semibold text-amber-800">
                              (启发式 0.65 回退)
                            </span>
                          )}
                        </span>
                      )}

                      {v2Hydration.graphCaptureAndJit && (
                        <span className="inline-flex items-center gap-1.5 px-2 py-1 rounded border bg-slate-50 text-slate-800 border-slate-200">
                          <span className="font-semibold">graph_capture_and_jit</span>
                          <span>
                            mode={v2Hydration.graphCaptureAndJit.captureMode ?? '—'}
                          </span>
                          <span>
                            buckets={v2Hydration.graphCaptureAndJit.bucketsCount}
                            {v2Hydration.graphCaptureAndJit.bucketsMax != null
                              ? ` (max=${v2Hydration.graphCaptureAndJit.bucketsMax})`
                              : ''}
                          </span>
                        </span>
                      )}

                      {v2Hydration.persistentMoeScheduling && (
                        <span
                          className={`inline-flex items-center gap-1.5 px-2 py-1 rounded border ${
                            v2Hydration.persistentMoeScheduling.enabled
                              ? 'bg-emerald-50 text-emerald-900 border-emerald-200'
                              : 'bg-slate-50 text-slate-700 border-slate-200'
                          }`}
                        >
                          <span className="font-semibold">persistent_moe_scheduling</span>
                          <span>mode={v2Hydration.persistentMoeScheduling.mode}</span>
                          <span>
                            enabled={String(v2Hydration.persistentMoeScheduling.enabled)}
                          </span>
                        </span>
                      )}
                    </div>
                  )}

                  {/* Deduplicated execution_disclosures list */}
                  {disclosures.length > 0 ? (
                    <div className="divide-y divide-slate-100 border border-slate-200 rounded-md max-h-72 overflow-y-auto">
                      {disclosures.map((d, idx) => {
                        const sev = String(d.severity).toLowerCase();
                        const badgeClass =
                          sev === 'critical'
                            ? 'bg-rose-50 text-rose-800 border-rose-200'
                            : sev === 'major'
                              ? 'bg-amber-50 text-amber-800 border-amber-200'
                              : 'bg-slate-100 text-slate-700 border-slate-200';
                        const quantEntries = d.quantification
                          ? Object.entries(d.quantification).slice(0, 8)
                          : [];
                        const headingText = d.summary || d.detail;
                        const extraDetail = d.summary && d.detail && d.detail !== d.summary ? d.detail : null;
                        return (
                          <div
                            key={`${d.stage}-${d.code}-${idx}`}
                            className="p-3 hover:bg-slate-50/70 space-y-1.5"
                          >
                            <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                              <span
                                className={`inline-flex items-center gap-1 px-1.5 py-0.5 text-[10px] font-semibold rounded border uppercase ${badgeClass}`}
                              >
                                {sev === 'critical' ? (
                                  <XCircle className="w-3 h-3" />
                                ) : sev === 'major' ? (
                                  <AlertTriangle className="w-3 h-3" />
                                ) : (
                                  <Info className="w-3 h-3" />
                                )}
                                {sev}
                              </span>
                              <span className="px-1.5 py-0.5 text-[10px] rounded bg-slate-900 text-white font-semibold">
                                {d.stage}
                              </span>
                              <span className="font-semibold text-slate-900 break-all">
                                {d.code}
                              </span>
                              {d.direction && (
                                <span className="text-[10px] text-slate-500">
                                  ({d.direction})
                                </span>
                              )}
                            </div>
                            {headingText && (
                              <div className="text-xs text-slate-800 leading-relaxed">
                                {headingText}
                              </div>
                            )}
                            {extraDetail && (
                              <div className="text-[11px] text-slate-500 leading-relaxed">
                                {extraDetail}
                              </div>
                            )}
                            {quantEntries.length > 0 && (
                              <div className="flex flex-wrap gap-1.5 pt-0.5 font-mono text-[10px] tabular-nums">
                                {quantEntries.map(([k, v]) => (
                                  <span
                                    key={k}
                                    className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200"
                                  >
                                    <span className="text-slate-500">{k}=</span>
                                    <span className="font-semibold text-slate-900">
                                      {formatQuantificationKv(k, v)}
                                    </span>
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="text-xs text-emerald-700 bg-emerald-50/50 border border-emerald-200 rounded-md px-3 py-2 flex items-center gap-1.5">
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span>{'当前运行无近似回退或边界限制披露项。'}</span>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}

          {/* HBM & KV Cache Budget */}
          {hbmSegments.length > 0 && report.serving_report.hbm_budget && (
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <h3 className="text-sm font-semibold text-slate-900">
                  {'HBM 显存与 KV Cache 预算'}
                </h3>
                <span className="font-mono text-slate-600 tabular-nums">
                  {`单卡可用 ${formatFixed(report.serving_report.hbm_budget.hbm_usable_gb, 1)} GB · 集群 KV 容量 ${formatCompactTokens(report.serving_report.hbm_budget.total_cluster_kv_tokens)} tokens`}
                </span>
              </div>
              <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-slate-100">
                {hbmSegments.map((seg) => (
                  <div
                    key={seg.key}
                    style={{ width: `${seg.pct}%` }}
                    title={`${seg.label}: ${seg.gb} GB (${seg.pct}%)`}
                    className={
                      seg.key === 'weights'
                        ? 'bg-slate-900'
                        : seg.key === 'activation'
                          ? 'bg-amber-500'
                          : 'bg-rose-700'
                    }
                  />
                ))}
              </div>
              <div className="grid grid-cols-3 gap-3 text-xs font-mono tabular-nums">
                {hbmSegments.map((seg) => (
                  <div key={seg.key} className="flex items-center justify-between gap-2">
                    <span className="font-sans text-slate-600">{seg.label}</span>
                    <span className="text-slate-900">
                      {seg.gb.toFixed(1)} GB ({seg.pct}%)
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Collapsible Reference Alignment Table */}
          {hasRefPoints && refComp && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <button
                type="button"
                aria-expanded={showRefTable}
                onClick={() => setShowRefTable((v) => !v)}
                className="w-full px-5 py-3.5 flex flex-wrap items-center justify-between gap-2 text-left hover:bg-slate-50 transition-colors"
              >
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {`公开实测基线对齐 (${refComp.reference})`}
                  </h3>
                  <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                    {`交互速率 MAPE ${refComp.inter_mape_pct}% · 单卡吞吐 MAPE ${refComp.tot_mape_pct}% · ${sortedRefPoints.length} 个对比点`}
                  </div>
                </div>
                <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                  <span>{showRefTable ? '收起' : '展开'}</span>
                  {showRefTable ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                </span>
              </button>
              {showRefTable && (
                <div className="overflow-x-auto border-t border-slate-200">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <SortableTh label="Conc" sortKey="conc" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                        <SortableTh label="Ref Inter" sortKey="refInter" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                        <SortableTh label="Sim Inter" sortKey="simInter" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                        <SortableTh label="Inter Err" sortKey="interErr" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                        <SortableTh label="Ref Tot/GPU" sortKey="refTot" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                        <SortableTh label="Sim Tot/GPU" sortKey="simTot" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                        <SortableTh label="Tot Err" sortKey="totErr" sort={refSort} onSort={(k, d) => setRefSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                      {sortedRefPoints.map((pt) => (
                        <tr key={pt.concurrency} className="hover:bg-slate-50/70">
                          <td className="py-2 px-3 font-semibold text-slate-900">C={pt.concurrency}</td>
                          <td className="py-2 px-3 text-right">{formatFixed(pt.ref_interactivity, 1)}</td>
                          <td className="py-2 px-3 text-right">{formatFixed(pt.sim_interactivity, 2)}</td>
                          <td className="py-2 px-3 text-right">{formatSignedPct(pt.inter_err_pct, 1)}</td>
                          <td className="py-2 px-3 text-right">{formatFixed(pt.ref_tot_tok_s_gpu, 0)}</td>
                          <td className="py-2 px-3 text-right">{formatFixed(pt.sim_tot_tok_s_gpu, 1)}</td>
                          <td className="py-2 px-3 text-right">{formatSignedPct(pt.tot_err_pct, 1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {/* Collapsible L4 Serving Scheduler Details */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <button
              type="button"
              aria-expanded={showServingDetails}
              onClick={() => setShowServingDetails((v) => !v)}
              className="w-full px-5 py-3.5 flex items-center justify-between gap-2 text-left hover:bg-slate-50 transition-colors"
            >
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {'L4 调度器与尾延迟分位数'}
                </h3>
                <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                  {`TTFT P50/P90/P99 · HIP-Graph 命中率 · 混合步占比 · 峰值 KV 占用`}
                </div>
              </div>
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                <span>{showServingDetails ? '收起' : '展开'}</span>
                {showServingDetails ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
              </span>
            </button>
            {showServingDetails && (
              <div className="p-4 border-t border-slate-200 grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="border border-slate-200 rounded-md p-3.5">
                  <div className="text-xs font-medium text-slate-800 mb-2">
                    {'首字延迟 TTFT 分位数分布 (ms)'}
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                        <XAxis dataKey="pointLabel" tick={{ fontSize: 11, fill: '#475569' }} />
                        <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                        <Tooltip contentStyle={{ fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar dataKey="ttftP50" name="P50" fill="#0f172a" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="ttftP90" name="P90" fill="#64748b" radius={[2, 2, 0, 0]} />
                        <Bar dataKey="ttftP99" name="P99" fill="#be123c" radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="border border-slate-200 rounded-md p-3.5 overflow-x-auto">
                  <div className="text-xs font-medium text-slate-800 mb-2">
                    {'调度与算子图捕获统计'}
                  </div>
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="border-b border-slate-200 text-slate-500">
                      <tr>
                        <SortableTh label="Point" sortKey="point" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 pr-2" />
                        <SortableTh label="Graph%" sortKey="graph" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Mixed%" sortKey="mixed" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Host%" sortKey="host" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Peak KV%" sortKey="kv" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Preempt" sortKey="preempt" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        {hasStepGraphStats && (
                          <>
                            <SortableTh label="MaxSeq" sortKey="maxSeq" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                            <SortableTh label="Replay" sortKey="replay" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                            <SortableTh label="EagerFB" sortKey="eagerFb" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 pl-2" />
                          </>
                        )}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                      {sortedL4Results.map((r, i) => (
                        <tr key={i}>
                          <td className="py-1.5 pr-2 text-slate-900 whitespace-nowrap">
                            {r.point_label ?? (r.concurrency != null ? `C=${r.concurrency}` : `QPS=${r.qps}`)}
                          </td>
                          <td className="py-1.5 px-2 text-right">{formatFixed(r.graph_hit_pct, 1)}%</td>
                          <td className="py-1.5 px-2 text-right">{formatFixed(r.mixed_step_pct, 1)}%</td>
                          <td className="py-1.5 px-2 text-right">{formatFixed(r.host_bound_pct, 1)}%</td>
                          <td className="py-1.5 px-2 text-right">{formatFixed(r.peak_kv_pct, 1)}%</td>
                          <td className={`py-1.5 ${hasStepGraphStats ? 'px-2' : 'pl-2'} text-right`}>{r.preemptions}</td>
                          {hasStepGraphStats && (
                            <>
                              <td className="py-1.5 px-2 text-right">{r.max_active_seqs ?? '—'}</td>
                              <td className="py-1.5 px-2 text-right">{r.graph_replay_steps ?? '—'}</td>
                              <td
                                className={`py-1.5 pl-2 text-right ${
                                  (r.eager_fallback_steps ?? 0) > 0
                                    ? 'text-amber-700 font-semibold'
                                    : 'text-slate-500'
                                }`}
                              >
                                {r.eager_fallback_steps ?? '—'}
                              </td>
                            </>
                          )}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </div>
      )}

      {/* ==================== VIEW 2: KERNELS, COMM & XCD LOCKSTEP ==================== */}
      {resultTab === 'analysis' && (
        <div className="space-y-4">
          {/* Fast Mode Banner when run did not execute Cycle .co */}
          {!isCycleRun && !lockstepReport && (
            <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5 text-xs">
                <div className="font-semibold text-slate-900">
                  {'当前结果来自 Fast 启发式估算（未执行真实 .co 精仿）'}
                </div>
                <p className="text-slate-600">
                  {'切换到 Cycle 模式并导入离线 ROCm 镜像包后，即可获得真实 .co 算子覆盖、XCD→IOD 亲和排队、Warp 专业化与多卡跨层锁步时间轴。'}
                </p>
              </div>
              {onSwitchToCycleMode && (
                <button
                  type="button"
                  onClick={onSwitchToCycleMode}
                  className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 rounded-md whitespace-nowrap"
                >
                  <Cpu className="w-3.5 h-3.5" />
                  {'切换至 Cycle 模式'}
                </button>
              )}
            </div>
          )}

          {/* Model Operator Call Graph with Per-Operator L2 & L1 Execution Details */}
          <ModelOperatorGraphPanel
            frameworkBundle={runPayload.framework_bundle}
            layerComputeProbe={runPayload.layer_compute_probe}
            layerIoProbe={runPayload.layer_io_probe}
            microscopeReport={runPayload.microscope_report}
            lockstepReport={lockstepReport}
            perRoleSource={assetCoverage?.per_role_source}
            isCycleRun={isCycleRun}
          />

          {/* Real .co Coverage & Tier-2 Backfill Audit */}
          {kernelStoreAudit && (
            <KernelStoreAuditCard
              audit={kernelStoreAudit}
              modelName={report.serving_report.model}
            />
          )}

          {/* Compact L2 .co Asset Binding Summary */}
          {assetCoverage && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {'算子 .co 二进制绑定汇总'}
                  </h3>
                  <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                    {`真实 .co ${assetCoverage.real_co_ops}/${assetCoverage.total_ops} (${formatFixed(assetCoverage.real_co_pct, 1)}%) · Triton ${assetCoverage.triton_ops} · 回退 ${assetCoverage.synthetic_ops}`}
                  </div>
                </div>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  {ks.oracle_sim_calls ?? 0} {'次仿真'} · {ks.oracle_cache_hits ?? 0} {'命中'}
                </span>
              </div>

              {assetCoverage.per_role_source && Object.keys(assetCoverage.per_role_source).length > 0 && (
                <div className="overflow-x-auto max-h-60 overflow-y-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 px-3 font-medium">{'算子角色'}</th>
                        <th className="py-2 px-2 font-medium">{'来源'}</th>
                        <th className="py-2 px-3 font-medium">{'绑定的 .co 二进制'}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                      {Object.entries(assetCoverage.per_role_source).map(([role, info]) => (
                        <tr key={role} className="hover:bg-slate-50/70">
                          <td className="py-1.5 px-3 font-semibold text-slate-900 whitespace-nowrap">
                            {role}
                          </td>
                          <td
                            className={`py-1.5 px-2 whitespace-nowrap ${
                              info.exists ? 'text-emerald-700' : 'text-amber-700'
                            }`}
                          >
                            {info.source}
                          </td>
                          <td className="py-1.5 px-3 text-slate-600 truncate max-w-[360px]" title={info.file}>
                            {info.file || '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {/* Missing Operators Notice */}
          {missingOps.length > 0 && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-amber-600" />
                  <h4 className="text-sm font-semibold text-slate-900">
                    {'缺失 .co / 回退算子清单'}
                  </h4>
                </div>
                <span className="text-xs font-mono text-amber-700 font-semibold tabular-nums">
                  {missingOps.length} op(s)
                </span>
              </div>
              <div className="divide-y divide-slate-100 text-xs font-mono max-h-48 overflow-y-auto">
                {missingOps.slice(0, 20).map((rawOp, i) => {
                  const op = rawOp as Record<string, unknown>;
                  return (
                    <div key={i} className="px-4 py-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-slate-900">
                        {String(op.op ?? op.name ?? op.role ?? `op_${i}`)}
                      </span>
                      <span className="text-amber-800">
                        {String(op.reason ?? op.source ?? op.fallback ?? 'analytic_fallback')}
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* Multi-GPU Cross-Layer Lockstep Gantt, Comm Blocking Swimlane & Comm-Window v3 */}
          <LockstepTimelinePanel
            report={lockstepReport}
            commWindowReport={commWindowV3}
            defaultModelId={report.serving_report?.model || 'deepseek-r1-671b'}
            defaultGpuArch={report.framework_summary?.gpu ?? 'mi300x'}
            defaultNumGpus={ks.effective_gpus ?? 8}
            artifacts={artifacts}
            onInspectArtifact={setInspectArtifact}
          />

          {/* Stage 4d Comm Blocking Swimlane fallback when Lockstep was not populated */}
          {!lockstepReport && fallbackStage4d && (
            <CommBlockingSwimlane
              timeline={fallbackStage4d.comm_blocking_timeline}
              fallbackStage4d={fallbackStage4d}
            />
          )}
        </div>
      )}

      {/* ==================== VIEW 3: ARTIFACTS & EXPORT ==================== */}
      {resultTab === 'artifacts' && (
        <div className="space-y-4">
          {/* Quick Export Actions */}
          <section className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                {'仿真产物与时间轴导出'}
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 font-mono">
                {runPayload.artifact_dir || runPayload.run_id} · {artifacts.length}{' '}
                {'个文件'}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {perfettoArtifact && (
                <button
                  type="button"
                  onClick={() =>
                    downloadArtifactViaFetch(perfettoArtifact.rel_path, perfettoArtifact.name)
                  }
                  className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Perfetto JSON
                </button>
              )}
              {(markdownArtifact || runPayload.markdown) && (
                <button
                  type="button"
                  onClick={handleDownloadMarkdown}
                  className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap"
                >
                  <FileText className="w-3.5 h-3.5" />
                  {'下载 Markdown 报告'}
                </button>
              )}
            </div>
          </section>

          {/* Artifacts Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            {artifacts.length === 0 ? (
              <div className="p-8 text-center text-xs text-slate-500">
                {'本次仿真未生成可下载产物文件。'}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="py-2 px-4 font-medium">{'文件名'}</th>
                      <th className="py-2 px-3 font-medium">{'相对路径'}</th>
                      <th className="py-2 px-3 font-medium text-right">{'大小'}</th>
                      <th className="py-2 px-4 font-medium text-right">{'操作'}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                    {artifacts.map((art) => (
                      <tr key={art.rel_path} className="hover:bg-slate-50/70">
                        <td className="py-2 px-4 font-semibold text-slate-900 whitespace-nowrap">
                          {art.name}
                        </td>
                        <td className="py-2 px-3 text-slate-500 truncate max-w-[320px]" title={art.rel_path}>
                          {art.rel_path}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-600 whitespace-nowrap">
                          {formatBytes(art.size_bytes)}
                        </td>
                        <td className="py-2 px-4 text-right whitespace-nowrap">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => setInspectArtifact(art)}
                              className="h-7 px-2 inline-flex items-center gap-1 text-[11px] font-sans font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded"
                            >
                              <FileSearch className="w-3 h-3" />
                              {'预览'}
                            </button>
                            <button
                              type="button"
                              onClick={() => downloadArtifactViaFetch(art.rel_path, art.name)}
                              className="h-7 px-2 inline-flex items-center gap-1 text-[11px] font-sans font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded"
                            >
                              <Download className="w-3 h-3" />
                              {'下载'}
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Collapsible Markdown Report Preview */}
          {runPayload.markdown && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <button
                type="button"
                aria-expanded={showMarkdownPreview}
                onClick={() => setShowMarkdownPreview((v) => !v)}
                className="w-full px-4 py-3 flex items-center justify-between gap-2 text-left hover:bg-slate-50 transition-colors"
              >
                <span className="text-sm font-semibold text-slate-900">
                  {'Markdown 总结报告预览'}
                </span>
                <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600">
                  <span>{showMarkdownPreview ? '收起' : '展开'}</span>
                  {showMarkdownPreview ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                </span>
              </button>
              {showMarkdownPreview && (
                <pre className="p-4 border-t border-slate-200 bg-slate-50 text-[11px] font-mono text-slate-800 overflow-x-auto max-h-96 overflow-y-auto whitespace-pre-wrap">
                  {runPayload.markdown}
                </pre>
              )}
            </section>
          )}
        </div>
      )}

      <ArtifactInspectorModal artifact={inspectArtifact} onClose={() => setInspectArtifact(null)} />
    </div>
  );
};
