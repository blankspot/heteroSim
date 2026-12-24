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
  XCircle,
} from 'lucide-react';
import type { ArtifactEntry, CatalogResponse, SimulationRunPayload } from '../types';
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
import { SortableTh } from './SortableTh';
import { useI18n } from '../i18n/I18nContext';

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

export const SimulationResultViewer: React.FC<SimulationResultViewerProps> = ({
  runPayload,
  headerAction,
  initialTab = 'overview',
  activeTab,
  onTabChange,
  onSwitchToCycleMode,
}) => {
  const { t } = useI18n();
  const [internalTab, setInternalTab] = useState<ResultSubmenuTab>(initialTab);
  const resultTab = activeTab ?? internalTab;
  const setResultTab = (next: ResultSubmenuTab) => {
    setInternalTab(next);
    onTabChange?.(next);
  };

  const [trendMode, setTrendMode] = useState<'perf' | 'latency'>('perf');
  const [selectedBucketFilter, setSelectedBucketFilter] = useState<string>('all');
  const [showSweepTable, setShowSweepTable] = useState(true);
  const [showRefTable, setShowRefTable] = useState(false);
  const [showServingDetails, setShowServingDetails] = useState(false);
  const [showMarkdownPreview, setShowMarkdownPreview] = useState(false);
  const [inspectArtifact, setInspectArtifact] = useState<ArtifactEntry | null>(null);

  const [sweepSort, setSweepSort] = useState<
    SortState<'bucket' | 'point' | 'ttft50' | 'ttft99' | 'itl' | 'inter' | 'tot' | 'comm' | 'slo'> | null
  >(null);
  const [refSort, setRefSort] = useState<
    SortState<'conc' | 'refInter' | 'simInter' | 'interErr' | 'refTot' | 'simTot' | 'totErr'> | null
  >(null);
  const [l4Sort, setL4Sort] = useState<
    SortState<'point' | 'graph' | 'mixed' | 'host' | 'kv' | 'preempt'> | null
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
    });
  }, [allResults, l4Sort]);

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
    { id: 'overview', label: t('Performance Overview', '性能总览') },
    { id: 'analysis', label: t('Kernels, Comm & XCD Lockstep', '算子与通信泳道 / XCD 锁步') },
    {
      id: 'artifacts',
      label: t(`Artifacts & Export (${artifacts.length})`, `产物导出 (${artifacts.length})`),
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
          aria-label={t('Simulation result views', '仿真结果视图')}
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
              <div className="text-xs text-slate-500 truncate">{t('Peak Tot / GPU', '峰值单卡吞吐')}</div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {formatFixed(sweepSummary.peakTotPerGpu, 1)}
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                tok/s ·{' '}
                {sweepSummary.peakTotConcurrency != null
                  ? `C=${sweepSummary.peakTotConcurrency}`
                  : t('open-loop', '开环')}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">{t('Peak Interactivity', '峰值单用户交互速率')}</div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {formatFixed(sweepSummary.peakInteractivity, 1)}
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                tok/s/user ·{' '}
                {sweepSummary.peakInteractivityConcurrency != null
                  ? `C=${sweepSummary.peakInteractivityConcurrency}`
                  : t('open-loop', '开环')}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">
                {sloEnabled ? t('SLO-Compliant Goodput', 'SLO 达标有效吞吐') : t('Min TTFT (P50)', '最低首字延迟 TTFT (P50)')}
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
                  ? t(`${sloPassedRows.length}/${allResults.length} pts pass SLO`, `${sloPassedRows.length}/${allResults.length} 个点达标`)
                  : t(`ms · Preempts ${sweepSummary.totalPreemptions}`, `ms · 抢占 ${sweepSummary.totalPreemptions}`)}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">{t('Wall Time & Engine', '仿真耗时与模式')}</div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {formatFixed(report.total_elapsed_s, 2)}s
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono truncate">
                {isCycleRun
                  ? `${ks.oracle_sim_calls ?? 0} .co sims · ${ks.oracle_cache_hits ?? 0} hits`
                  : t('Fast heuristic estimation', 'Fast 启发式估算')}
              </div>
            </div>
          </div>

          {/* Primary Scaling Curve */}
          <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {hasRefPoints
                    ? t('Concurrency Scaling: Interactivity vs Throughput per GPU', '并发扩展曲线：单用户交互速率 vs 单卡总吞吐')
                    : uniqueBuckets.length > 1
                      ? t('Multi-Dimensional Workload Scaling Trend', '多维负载桶性能扩展趋势')
                      : t('Sweep Performance Trend', '并发扫描性能趋势')}
                </h3>
                <div className="text-xs text-slate-500 mt-0.5 font-mono">
                  {hasRefPoints && refComp
                    ? t(
                        `Ref ${refComp.reference} (Inter MAPE ${refComp.inter_mape_pct}% · Tot MAPE ${refComp.tot_mape_pct}%)`,
                        `基线 ${refComp.reference}（交互误差 ${refComp.inter_mape_pct}% · 吞吐误差 ${refComp.tot_mape_pct}%）`
                      )
                    : uniqueBuckets.length > 1
                      ? t(
                          `${uniqueBuckets.length} (ISL/OSL) buckets × ${filteredResults.length} displayed points`,
                          `${uniqueBuckets.length} 个 (ISL/OSL) 负载桶 × 当前展示 ${filteredResults.length} 个数据点`
                        )
                      : t('Simulated throughput, interactivity, and latency sweep', '端到端吞吐、交互速率与延迟扫描曲线')}
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {uniqueBuckets.length > 1 && (
                  <select
                    aria-label={t('Filter workload bucket', '筛选负载桶')}
                    value={selectedBucketFilter}
                    onChange={(e) => setSelectedBucketFilter(e.target.value)}
                    className="h-8 px-2 text-xs bg-white border border-slate-300 rounded-md text-slate-800"
                  >
                    <option value="all">{t(`All Buckets (${uniqueBuckets.length})`, `全部负载桶 (${uniqueBuckets.length})`)}</option>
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
                    {t('Throughput & Interactivity', '吞吐与交互速率')}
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
                    {t('Latency & KV/Comm', '延迟与 KV/通信占比')}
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
                  {t('Detailed Sweep Metrics Table', '并发扫描详细指标表')}
                </h3>
                <div className="text-xs font-mono text-slate-500 tabular-nums mt-0.5">
                  {t(
                    `${sortedSweepResults.length} point(s) · TTFT / ITL / Interactivity / Tot/GPU / Comm%`,
                    `${sortedSweepResults.length} 个扫描点 · TTFT / ITL / 交互速率 / 单卡吞吐 / 通信占比`
                  )}
                </div>
              </div>
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                <span>{showSweepTable ? t('Hide', '收起') : t('Show', '展开')}</span>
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

          {/* HBM & KV Cache Budget */}
          {hbmSegments.length > 0 && report.serving_report.hbm_budget && (
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <h3 className="text-sm font-semibold text-slate-900">
                  {t('HBM & KV Cache Budget', 'HBM 显存与 KV Cache 预算')}
                </h3>
                <span className="font-mono text-slate-600 tabular-nums">
                  {t(
                    `${formatFixed(report.serving_report.hbm_budget.hbm_usable_gb, 1)} GB usable / GPU · Cluster KV ${formatCompactTokens(report.serving_report.hbm_budget.total_cluster_kv_tokens)} tokens`,
                    `单卡可用 ${formatFixed(report.serving_report.hbm_budget.hbm_usable_gb, 1)} GB · 集群 KV 容量 ${formatCompactTokens(report.serving_report.hbm_budget.total_cluster_kv_tokens)} tokens`
                  )}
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
                    {t(`Measured Reference Alignment (${refComp.reference})`, `公开实测基线对齐 (${refComp.reference})`)}
                  </h3>
                  <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                    {t(
                      `Interactivity MAPE ${refComp.inter_mape_pct}% · Throughput MAPE ${refComp.tot_mape_pct}% · ${sortedRefPoints.length} point(s)`,
                      `交互速率 MAPE ${refComp.inter_mape_pct}% · 单卡吞吐 MAPE ${refComp.tot_mape_pct}% · ${sortedRefPoints.length} 个对比点`
                    )}
                  </div>
                </div>
                <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                  <span>{showRefTable ? t('Hide', '收起') : t('Show', '展开')}</span>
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
                  {t('L4 Serving Scheduler & Tail Latency', 'L4 调度器与尾延迟分位数')}
                </h3>
                <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                  {t(
                    `TTFT P50/P90/P99 · HIP-Graph hit % · Mixed steps · KV peak %`,
                    `TTFT P50/P90/P99 · HIP-Graph 命中率 · 混合步占比 · 峰值 KV 占用`
                  )}
                </div>
              </div>
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                <span>{showServingDetails ? t('Hide', '收起') : t('Show', '展开')}</span>
                {showServingDetails ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
              </span>
            </button>
            {showServingDetails && (
              <div className="p-4 border-t border-slate-200 grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="border border-slate-200 rounded-md p-3.5">
                  <div className="text-xs font-medium text-slate-800 mb-2">
                    {t('TTFT Percentile Distribution (ms)', '首字延迟 TTFT 分位数分布 (ms)')}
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
                    {t('Scheduler & Kernel Capture Telemetry', '调度与算子图捕获统计')}
                  </div>
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="border-b border-slate-200 text-slate-500">
                      <tr>
                        <SortableTh label="Point" sortKey="point" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 pr-2" />
                        <SortableTh label="Graph%" sortKey="graph" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Mixed%" sortKey="mixed" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Host%" sortKey="host" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Peak KV%" sortKey="kv" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                        <SortableTh label="Preempt" sortKey="preempt" sort={l4Sort} onSort={(k, d) => setL4Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 pl-2" />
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
                          <td className="py-1.5 pl-2 text-right">{r.preemptions}</td>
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
                  {t(
                    'This run used Fast heuristic estimation (no .co binary execution)',
                    '当前结果来自 Fast 启发式估算（未执行真实 .co 精仿）'
                  )}
                </div>
                <p className="text-slate-600">
                  {t(
                    'Switch to Cycle mode with an imported offline ROCm image to collect real .co binary coverage, XCD→IOD affinity queueing, Warp Specialization, and Multi-GPU Lockstep timelines.',
                    '切换到 Cycle 模式并导入离线 ROCm 镜像包后，即可获得真实 .co 算子覆盖、XCD→IOD 亲和排队、Warp 专业化与多卡跨层锁步时间轴。'
                  )}
                </p>
              </div>
              {onSwitchToCycleMode && (
                <button
                  type="button"
                  onClick={onSwitchToCycleMode}
                  className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 rounded-md whitespace-nowrap"
                >
                  <Cpu className="w-3.5 h-3.5" />
                  {t('Switch to Cycle Mode', '切换至 Cycle 模式')}
                </button>
              )}
            </div>
          )}

          {/* Real .co Coverage & Tier-2 Backfill Audit */}
          {kernelStoreAudit && (
            <KernelStoreAuditCard
              audit={kernelStoreAudit}
              modelName={report.serving_report.model}
            />
          )}

          {/* Compact L2 .co Asset Binding Summary (Zero HTR Graph / CFG Modal) */}
          {assetCoverage && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {t('Operator .co Binary Binding Summary', '算子 .co 二进制绑定汇总')}
                  </h3>
                  <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                    {t(
                      `Real .co ${assetCoverage.real_co_ops}/${assetCoverage.total_ops} (${formatFixed(assetCoverage.real_co_pct, 1)}%) · Triton ${assetCoverage.triton_ops} · Fallback ${assetCoverage.synthetic_ops}`,
                      `真实 .co ${assetCoverage.real_co_ops}/${assetCoverage.total_ops} (${formatFixed(assetCoverage.real_co_pct, 1)}%) · Triton ${assetCoverage.triton_ops} · 回退 ${assetCoverage.synthetic_ops}`
                    )}
                  </div>
                </div>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  {ks.oracle_sim_calls ?? 0} {t('sims', '次仿真')} · {ks.oracle_cache_hits ?? 0} {t('hits', '命中')}
                </span>
              </div>

              {assetCoverage.per_role_source && Object.keys(assetCoverage.per_role_source).length > 0 && (
                <div className="overflow-x-auto max-h-60 overflow-y-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 px-3 font-medium">{t('Operator Role', '算子角色')}</th>
                        <th className="py-2 px-2 font-medium">{t('Source', '来源')}</th>
                        <th className="py-2 px-3 font-medium">{t('Bound .co Binary', '绑定的 .co 二进制')}</th>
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
                    {t('Missing / Unbound Operators', '缺失 .co / 回退算子清单')}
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
                {t('Simulation Artifacts & Trace Export', '仿真产物与时间轴导出')}
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 font-mono">
                {runPayload.artifact_dir || runPayload.run_id} · {artifacts.length}{' '}
                {t('file(s)', '个文件')}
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
                  {t('Download Markdown Report', '下载 Markdown 报告')}
                </button>
              )}
            </div>
          </section>

          {/* Artifacts Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            {artifacts.length === 0 ? (
              <div className="p-8 text-center text-xs text-slate-500">
                {t('No artifacts were recorded for this simulation run.', '本次仿真未生成可下载产物文件。')}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="py-2 px-4 font-medium">{t('File Name', '文件名')}</th>
                      <th className="py-2 px-3 font-medium">{t('Path', '相对路径')}</th>
                      <th className="py-2 px-3 font-medium text-right">{t('Size', '大小')}</th>
                      <th className="py-2 px-4 font-medium text-right">{t('Actions', '操作')}</th>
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
                              {t('Inspect', '预览')}
                            </button>
                            <button
                              type="button"
                              onClick={() => downloadArtifactViaFetch(art.rel_path, art.name)}
                              className="h-7 px-2 inline-flex items-center gap-1 text-[11px] font-sans font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded"
                            >
                              <Download className="w-3 h-3" />
                              {t('Download', '下载')}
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
                  {t('Markdown Summary Report Preview', 'Markdown 总结报告预览')}
                </span>
                <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600">
                  <span>{showMarkdownPreview ? t('Hide', '收起') : t('Show', '展开')}</span>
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
