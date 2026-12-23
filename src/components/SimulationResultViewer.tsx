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
import { CheckCircle2, ChevronDown, ChevronRight, XCircle } from 'lucide-react';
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
import { LayerHandoffPanel } from './LayerHandoffPanel';
import { MicroscopeResultPanel } from './MicroscopeResultPanel';
import { ArtifactInspectorModal } from './ArtifactInspectorModal';
import { SortableTh } from './SortableTh';
import { useI18n } from '../i18n/I18nContext';

export type ResultSubmenuTab = 'overall' | 'l3' | 'l2' | 'l1' | 'l4' | 'microscope' | 'files';

interface SimulationResultViewerProps {
  catalog: CatalogResponse;
  runPayload: SimulationRunPayload;
  headerAction?: React.ReactNode;
  initialTab?: ResultSubmenuTab;
  activeTab?: ResultSubmenuTab;
  onTabChange?: (tab: ResultSubmenuTab) => void;
  onSwitchToFullCycle?: () => void;
  onEnableLockstepInConfig?: (numGpus?: number) => void;
  onOpenStandaloneLayer: (layer: 'l1' | 'l2' | 'l3' | 'l4', bundlePath?: string) => void;
}

export const SimulationResultViewer: React.FC<SimulationResultViewerProps> = ({
  catalog,
  runPayload,
  headerAction,
  initialTab = 'overall',
  activeTab,
  onTabChange,
  onSwitchToFullCycle,
  onEnableLockstepInConfig,
  onOpenStandaloneLayer,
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
  const [pdSort, setPdSort] = useState<
    SortState<'point' | 'pfUtil' | 'rdmaUtil' | 'decUtil' | 'kvExp' | 'kvBw' | 'bn'> | null
  >(null);

  useEffect(() => {
    setSelectedBucketFilter('all');
  }, [runPayload.run_id]);

  const report = runPayload.report;
  const allResults = report.serving_report.results ?? [];
  const refComp = report.serving_report.reference_comparison ?? null;
  const hwSummary = runPayload.resolved_hw_summary;
  const isCustomResult = runPayload.input_source === 'custom' || hwSummary?.gpu_arch_mode === 'custom';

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

  const sortedPdResults = useMemo(() => {
    return sortRows(allResults, pdSort, {
      point: (r) => r.concurrency ?? r.qps ?? 0,
      pfUtil: (r) => r.prefill_util ?? 0,
      rdmaUtil: (r) => r.kv_rdma_util ?? 0,
      decUtil: (r) => r.decode_util ?? 0,
      kvExp: (r) => r.kv_exposed_ms ?? r.kv_transfer_exposed_ms ?? 0,
      kvBw: (r) => r.cluster_kv_bw_gbs ?? 0,
      bn: (r) => r.bottleneck_stage ?? '',
    });
  }, [allResults, pdSort]);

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

  const hasMicroscope = Boolean(
    runPayload.microscope_report || report.kernel_summary?.microscope
  );

  const resultTabs: Array<{ id: ResultSubmenuTab; label: string; short: string }> = [
    { id: 'overall', label: t('E2E Overall', '端到端总览'), short: 'E2E' },
    { id: 'l3', label: t('L3 Graph', 'L3 框架图'), short: 'L3' },
    { id: 'l2', label: t('L2 Kernel/IO', 'L2 算子/IO'), short: 'L2' },
    { id: 'l1', label: t('L1 Microarch', 'L1 微架构'), short: 'L1' },
    { id: 'l4', label: t('L4 Serving', 'L4 调度'), short: 'L4' },
    {
      id: 'microscope',
      label: t('Microscope', '显微镜'),
      short: hasMicroscope || runPayload.microscope_report?.lockstep_layer ? '4b–4e' : '4b–4e',
    },
    {
      id: 'files',
      label: t(`Files (${runPayload.artifacts?.length ?? 0})`, `产物 (${runPayload.artifacts?.length ?? 0})`),
      short: t('Out', '文件'),
    },
  ];

  return (
    <div className="space-y-4">
      {/* 7-Tab Pipeline-Ordered Intermediate Result Bar */}
      <div className="bg-white border border-slate-200 rounded-lg p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="font-mono text-slate-700 truncate">
            <strong className="text-slate-900">{report.serving_report.model}</strong> ·{' '}
            {report.kernel_summary.effective_gpus ?? '—'}×{' '}
            {hwSummary?.gpu_spec.name ?? report.framework_summary.gpu.toUpperCase()} ·{' '}
            {report.framework_summary.parallel}
            {hwSummary?.io_fabric
              ? ` · ${hwSummary.io_fabric.scale_up_tech} / ${hwSummary.io_fabric.scale_out_tech}`
              : ''}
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
          aria-label={t('Simulation intermediate results by stage', '按仿真阶段查看中间过程与结果')}
          className="grid grid-cols-3 sm:grid-cols-7 gap-1 bg-slate-100 p-1 rounded-md"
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
                className={`px-1.5 py-1.5 rounded text-xs font-medium transition-colors flex flex-col items-center justify-center whitespace-nowrap ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-white hover:text-slate-900'
                }`}
              >
                <span className="font-mono text-[10px] opacity-80">{tab.short}</span>
                <span className="truncate max-w-full">{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* ==================== RESULT TAB 1: OVERALL / E2E ==================== */}
      {resultTab === 'overall' && (
        <div className="space-y-4">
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
              <div className="text-xs text-slate-500">
                {runPayload.layer_io_probe && !runPayload.layer_io_probe.error
                  ? `L2-IO ${runPayload.layer_io_probe.collective.toUpperCase()}`
                  : t('Wall Time & Fidelity', '仿真耗时与精度')}
              </div>
              <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                {runPayload.layer_io_probe && !runPayload.layer_io_probe.error
                  ? `${formatFixed(runPayload.layer_io_probe.makespan_us, 0)}us`
                  : `${formatFixed(report.total_elapsed_s, 3)}s`}
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono truncate">
                {runPayload.layer_io_probe && !runPayload.layer_io_probe.error
                  ? `${formatFixed(runPayload.layer_io_probe.eff_bw_gbs, 0)} GB/s · ${hwSummary?.io_fabric.scale_up_tech ?? ''}`
                  : `L2=${report.modes.kernel_isa} · L4=${report.modes.serving}`}
              </div>
            </div>
          </div>

          {/* Pipeline Fidelity Provenance & Intermediate Jump Strip */}
          <section className="bg-white border border-slate-200 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-slate-600 tabular-nums">
              <span>
                <span className="text-slate-400">L3:</span> {report.modes.framework_graph} (
                {formatFixed(report.stage_timings_s?.framework_graph ?? 0, 2)}s)
              </span>
              <span>
                <span className="text-slate-400">L2/L1:</span> {report.modes.kernel_isa}/
                {report.modes.kernel_isa === 'fast' ? 'analytic' : report.modes.microarch} ·{' '}
                {report.modes.kernel_isa === 'cycle'
                  ? `${report.kernel_summary.oracle_sim_calls ?? 0} .co / ${report.kernel_summary.oracle_cache_hits ?? 0} hits`
                  : `${report.kernel_summary.oracle_sim_calls ?? 0} analytic ops`}
              </span>
              <span>
                <span className="text-slate-400">IO:</span>{' '}
                {String(report.kernel_summary.io_simulation?.io_mode ?? report.config?.io_mode ?? 'scalar')}
                {report.kernel_summary.io_simulation?.enable_cosim ? ' + Co-Sim' : ''}
              </span>
              <span>
                <span className="text-slate-400">L4:</span> {report.modes.serving} (
                {formatFixed(report.stage_timings_s?.serving ?? report.serving_report.elapsed_s, 2)}s)
              </span>
              {hasMicroscope && (
                <span className="text-rose-700 font-semibold">
                  Microscope: 4b({report.kernel_summary.microscope?.stage_4b_count ?? 0}) · 4c(
                  {report.kernel_summary.microscope?.stage_4c_count ?? 0}) · 4d(
                  {report.kernel_summary.microscope?.stage_4d_count ?? 0})
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1.5 shrink-0">
              {(
                [
                  { id: 'l3', label: t('L3 DAG', 'L3 图') },
                  { id: 'l2', label: t('L2 .co/IO', 'L2 算子') },
                  { id: 'l1', label: t('L1 Stalls', 'L1 微架构') },
                  { id: 'microscope', label: t('4b–4d', '4b–4d 显微镜') },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setResultTab(item.id)}
                  className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded whitespace-nowrap transition-colors"
                >
                  {item.label} →
                </button>
              ))}
            </div>
          </section>

          <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {hasRefPoints
                    ? t('Concurrency Scaling: Interactivity vs Throughput per GPU', '并发扩展曲线：单用户交互速率 vs 单卡总吞吐')
                    : uniqueBuckets.length > 1
                      ? t('Multi-Dimensional Workload Scaling Trend', '多维负载桶性能扩展趋势')
                      : t('User Sweep Performance Trend', '自定义扫描性能趋势')}
                </h3>
                <div className="text-xs text-slate-500 mt-0.5 font-mono">
                  {hasRefPoints && refComp
                    ? t(
                        `Ref ${refComp.reference} (Inter MAPE ${refComp.inter_mape_pct}% · Tot MAPE ${refComp.tot_mape_pct}%)`,
                        `基线 ${refComp.reference}（交互误差 ${refComp.inter_mape_pct}% · 吞吐误差 ${refComp.tot_mape_pct}%）`
                      )
                    : refComp && refComp.matched === false && refComp.ref_mismatch_reason
                      ? `${t('No reference overlay', '无基线叠加')} · ${refComp.ref_mismatch_reason}`
                      : uniqueBuckets.length > 1
                        ? t(
                            `${uniqueBuckets.length} (ISL/OSL) buckets × ${filteredResults.length} displayed points`,
                            `${uniqueBuckets.length} 个 (ISL/OSL) 负载桶 × 当前展示 ${filteredResults.length} 个数据点`
                          )
                        : t('Custom / trend-only sweep (no public reference baseline)', '自定义趋势扫描（无公开实测基线）')}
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

          {/* Collapsible Multi-Dimensional Sweep Metrics Table (Collapsed by Default) */}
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
                    `${sortedSweepResults.length} point(s) · ${report.serving_report.mode} · TTFT / ITL / Interactivity / Tot/GPU / Comm%`,
                    `${sortedSweepResults.length} 个扫描点 · ${report.serving_report.mode} · TTFT / ITL / 交互速率 / 单卡吞吐 / 通信占比`
                  )}
                </div>
              </div>
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 shrink-0">
                <span>{showSweepTable ? t('Hide Details', '收起明细') : t('Show Details', '展开明细')}</span>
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

          {/* Collapsible Public Reference Alignment Table (Collapsed by Default) */}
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
                  <span>{showRefTable ? t('Hide Details', '收起明细') : t('Show Details', '展开明细')}</span>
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
        </div>
      )}

      {/* ==================== RESULT TAB 2/3/4/6: L3, L2, L1, ARTIFACTS ==================== */}
      {(resultTab === 'l3' || resultTab === 'l2' || resultTab === 'l1' || resultTab === 'files') && (
        <LayerHandoffPanel
          report={report}
          frameworkBundle={runPayload.framework_bundle}
          layerIoProbe={runPayload.layer_io_probe}
          layerComputeProbe={runPayload.layer_compute_probe}
          resolvedHwSummary={hwSummary}
          artifactDir={runPayload.artifact_dir}
          artifacts={runPayload.artifacts}
          markdown={runPayload.markdown}
          controlledTab={resultTab}
          hideHeaderAndTabs
          availableCoFiles={catalog.kernels.sample_files}
          onInspectArtifact={setInspectArtifact}
          onOpenStandaloneLayer={onOpenStandaloneLayer}
          onNavigateLayer={(layer) => setResultTab(layer)}
        />
      )}

      {/* ==================== RESULT TAB 5b: STAGE 3.5 MICROSCOPE (4b/4c/4d/4e) ==================== */}
      {resultTab === 'microscope' && (
        <MicroscopeResultPanel
          report={report}
          microscopeReport={runPayload.microscope_report}
          artifacts={runPayload.artifacts}
          defaultGpuArch={report.framework_summary?.gpu ?? 'mi300x'}
          defaultNumGpus={report.kernel_summary?.effective_gpus ?? 8}
          onInspectArtifact={setInspectArtifact}
          onSwitchToFullCycle={onSwitchToFullCycle}
          onEnableLockstepInConfig={onEnableLockstepInConfig}
        />
      )}

      {/* ==================== RESULT TAB 5: L4 SERVING DEEP DIAGNOSTICS ==================== */}
      {resultTab === 'l4' && (
        <div className="space-y-4">
          <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {t(`L4 Serving Engine Diagnostics (${report.serving_report.mode})`, `L4 推理服务调度诊断 (${report.serving_report.mode})`)}
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  {t(
                    'DES tail latency percentiles, HIP Graph capture hit rate, mixed steps, host-bound share, and DP imbalance.',
                    '离散事件尾延迟分位数、HIP-Graph 捕获命中率、混合步占比、CPU Host 开销及 DP 负载均衡诊断。'
                  )}
                </p>
              </div>
              <span className="text-xs font-mono text-rose-700 font-semibold">
                {t(`Elapsed ${formatFixed(report.serving_report.elapsed_s, 3)}s · ${allResults.length} pt(s)`, `耗时 ${formatFixed(report.serving_report.elapsed_s, 3)}s · ${allResults.length} 个点`)}
              </span>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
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
                  {t('DES Scheduler & Kernel Capture Telemetry', 'DES 调度器与算子图捕获统计')}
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
          </section>

          {allResults.some((r) => r.deployment_mode === 'pd_disaggregated' || r.prefill_util != null) && (
            <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Multi-Node PD Disaggregation Pipeline Utilization
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Prefill pool, RDMA KV transfer, and Decode pool balance across sweep points
                  </p>
                </div>
                <span className="text-xs font-mono text-slate-600 tabular-nums">
                  {allResults[0]?.prefill_instances ?? 1}P × {allResults[0]?.decode_instances ?? 1}D ·{' '}
                  {allResults[0]?.kv_transfer_mode ?? 'layer_pipelined'}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <SortableTh label="Point" sortKey="point" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                      <SortableTh label="Prefill Util" sortKey="pfUtil" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2" />
                      <SortableTh label="KV RDMA Util" sortKey="rdmaUtil" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2" />
                      <SortableTh label="Decode Util" sortKey="decUtil" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2" />
                      <SortableTh label="KV Exposed" sortKey="kvExp" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2" />
                      <SortableTh label="Cluster KV BW" sortKey="kvBw" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2" />
                      <SortableTh label="Bottleneck" sortKey="bn" sort={pdSort} onSort={(k, d) => setPdSort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-2 px-3" />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                    {sortedPdResults.map((r, i) => (
                      <tr key={i} className="hover:bg-slate-50/70">
                        <td className="py-2 px-3 font-semibold text-slate-900 whitespace-nowrap">
                          {r.point_label ??
                            (r.concurrency != null ? `C=${r.concurrency}` : `QPS=${formatFixed(r.qps, 1)}`)}
                        </td>
                        <td className="py-2 px-2 text-right">{formatFixed((r.prefill_util ?? 0) * 100, 1)}%</td>
                        <td className="py-2 px-2 text-right">{formatFixed((r.kv_rdma_util ?? 0) * 100, 1)}%</td>
                        <td className="py-2 px-2 text-right">{formatFixed((r.decode_util ?? 0) * 100, 1)}%</td>
                        <td className="py-2 px-2 text-right">{formatFixed(r.kv_exposed_ms ?? r.kv_transfer_exposed_ms ?? 0, 2)} ms</td>
                        <td className="py-2 px-2 text-right">{formatFixed(r.cluster_kv_bw_gbs ?? 0, 1)} GB/s</td>
                        <td className="py-2 px-3 text-right uppercase font-semibold text-rose-700">
                          {r.bottleneck_stage ?? '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {hbmSegments.length > 0 && report.serving_report.hbm_budget && (
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <div className="flex items-center justify-between text-xs">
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

          <LayerHandoffPanel
            report={report}
            frameworkBundle={runPayload.framework_bundle}
            layerIoProbe={runPayload.layer_io_probe}
            layerComputeProbe={runPayload.layer_compute_probe}
            resolvedHwSummary={hwSummary}
            artifactDir={runPayload.artifact_dir}
            artifacts={runPayload.artifacts}
            markdown={runPayload.markdown}
            controlledTab="l4"
            hideHeaderAndTabs
            availableCoFiles={catalog.kernels.sample_files}
            onInspectArtifact={setInspectArtifact}
            onOpenStandaloneLayer={onOpenStandaloneLayer}
            onNavigateLayer={(layer) => setResultTab(layer)}
          />
        </div>
      )}

      <ArtifactInspectorModal artifact={inspectArtifact} onClose={() => setInspectArtifact(null)} />
    </div>
  );
};
