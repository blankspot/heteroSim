import React, { useEffect, useMemo, useRef, useState } from 'react';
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
  AlertCircle,
  Check,
  CheckCircle2,
  Copy,
  Terminal,
  XCircle,
} from 'lucide-react';
import type {
  ApiErrorState,
  ArtifactEntry,
  CatalogResponse,
  JobProgress,
  SimulationRequest,
  SimulationRunPayload,
} from '../types';
import {
  computeHbmBreakdown,
  formatCompactTokens,
  formatFixed,
  formatSignedPct,
  summarizeSweep,
} from '../utils/simFormat';
import { validateSimulationConfig } from '../utils/simValidation';
import { formatOrchestratorCli, parseOrchestratorCli } from '../utils/cliCodec';
import { formatBucketShort } from '../utils/workloadBuckets';
import { SimulatorConfigPanel } from './SimulatorConfigPanel';
import { LayerHandoffPanel } from './LayerHandoffPanel';
import { ArtifactInspectorModal } from './ArtifactInspectorModal';

type ResultSubmenuTab = 'overall' | 'l3' | 'l2' | 'l1' | 'l4' | 'files';

interface SimulatorViewProps {
  catalog: CatalogResponse;
  runPayload: SimulationRunPayload | null;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  config: SimulationRequest;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  onConfigChange: (next: SimulationRequest) => void;
  onResetDefaults: () => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
  onOpenStandaloneLayer: (layer: 'l1' | 'l2' | 'l3' | 'l4', bundlePath?: string) => void;
}

export const SimulatorView: React.FC<SimulatorViewProps> = ({
  catalog,
  runPayload,
  loading,
  elapsedS,
  progress,
  error,
  config,
  profileDefaults,
  onConfigChange,
  onResetDefaults,
  onRun,
  onCancel,
  onOpenStandaloneLayer,
}) => {
  const [cliText, setCliText] = useState(() => formatOrchestratorCli(config));
  const [cliEditing, setCliEditing] = useState(false);
  const [cliFeedback, setCliFeedback] = useState<string | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);
  const [resultTab, setResultTab] = useState<ResultSubmenuTab>('overall');
  const [trendMode, setTrendMode] = useState<'perf' | 'latency'>('perf');
  const [selectedBucketFilter, setSelectedBucketFilter] = useState<string>('all');
  const [inspectArtifact, setInspectArtifact] = useState<ArtifactEntry | null>(null);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);

  const generatedCli = useMemo(() => formatOrchestratorCli(config), [config]);

  useEffect(() => {
    if (!cliEditing) {
      setCliText(generatedCli);
    }
  }, [generatedCli, cliEditing]);

  useEffect(() => {
    if (error && errorBannerRef.current) {
      errorBannerRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [error]);

  // Reset bucket filter when a new simulation run arrives
  useEffect(() => {
    setSelectedBucketFilter('all');
  }, [runPayload?.run_id]);

  const issues = useMemo(
    () => validateSimulationConfig(config, catalog),
    [config, catalog]
  );

  const report = runPayload?.report ?? null;
  const allResults = report?.serving_report.results ?? [];
  const refComp = report?.serving_report.reference_comparison ?? null;
  const hwSummary = runPayload?.resolved_hw_summary;
  const isCustomResult = runPayload?.input_source === 'custom' || hwSummary?.gpu_arch_mode === 'custom';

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
    () => computeHbmBreakdown(report?.serving_report.hbm_budget),
    [report]
  );

  const chartData = useMemo(() => {
    const refMap = new Map(
      (hasRefPoints ? refComp?.points ?? [] : []).map((p) => [p.concurrency, p])
    );
    const multiBucket = uniqueBuckets.length > 1 && selectedBucketFilter === 'all';
    return filteredResults.map((r) => {
      const ref = r.concurrency != null ? refMap.get(r.concurrency) : undefined;
      const basePt =
        r.point_label ??
        (r.concurrency != null ? `C=${r.concurrency}` : `QPS=${formatFixed(r.qps, 1)}`);
      const shortBucket = r.isl && r.osl ? formatBucketShort(r.isl, r.osl) : '';
      const pointLabel = multiBucket && shortBucket ? `${shortBucket} ${basePt}` : basePt;
      return {
        pointLabel,
        simInteractivity: Number(r.interactivity.toFixed(2)),
        refInteractivity: ref ? Number(ref.ref_interactivity.toFixed(2)) : undefined,
        simTotPerGpu: Number(r.tot_tok_s_gpu.toFixed(1)),
        refTotPerGpu: ref ? Number(ref.ref_tot_tok_s_gpu.toFixed(1)) : undefined,
        ttftP50: Number(r.ttft_p50_ms.toFixed(1)),
        ttftP90: Number(r.ttft_p90_ms.toFixed(1)),
        ttftP99: Number(r.ttft_p99_ms.toFixed(1)),
        itlMean: Number(r.itl_mean_ms.toFixed(2)),
        itlP50: Number(r.itl_p50_ms.toFixed(2)),
        itlP99: Number(r.itl_p99_ms.toFixed(2)),
        peakKvPct: Number(r.peak_kv_pct.toFixed(2)),
        commSharePct: Number(r.avg_comm_share_pct.toFixed(1)),
      };
    });
  }, [filteredResults, refComp, hasRefPoints, uniqueBuckets.length, selectedBucketFilter]);

  const activePresetId = useMemo(() => {
    const match = catalog.presets.find(
      (p) =>
        p.modes.framework_graph === config.modes.framework_graph &&
        p.modes.kernel_isa === config.modes.kernel_isa &&
        p.modes.microarch === config.modes.microarch &&
        p.modes.serving === config.modes.serving
    );
    return match?.id ?? 'custom';
  }, [catalog.presets, config.modes]);

  const applyPreset = (presetId: string) => {
    const found = catalog.presets.find((p) => p.id === presetId);
    if (!found) return;
    onConfigChange({ ...config, modes: { ...found.modes } });
  };

  const handleCopyCli = () => {
    navigator.clipboard?.writeText(cliText).catch(() => {});
    setCopiedCli(true);
    window.setTimeout(() => setCopiedCli(false), 1500);
  };

  const handleApplyCli = () => {
    const parsed = parseOrchestratorCli(
      cliText,
      config,
      catalog.profiles.map((p) => p.profile_id)
    );
    onConfigChange(parsed.config);
    setCliEditing(false);
    if (parsed.appliedFlags.length === 0) {
      setCliFeedback('No recognized orchestrator flags found in command.');
    } else if (parsed.unknownTokens.length > 0) {
      setCliFeedback(
        `Applied ${parsed.appliedFlags.length} flags (ignored: ${parsed.unknownTokens.slice(0, 3).join(', ')})`
      );
    } else {
      setCliFeedback(`Applied ${parsed.appliedFlags.length} CLI parameters to 5-layer form.`);
    }
    window.setTimeout(() => setCliFeedback(null), 4000);
  };

  const orderedPresets = useMemo(() => {
    const order = ['full-cycle', 'hybrid-co', 'hybrid-co-fast-serving', 'fast-des', 'full-fast'];
    return [...catalog.presets].sort((a, b) => {
      const ia = order.indexOf(a.id);
      const ib = order.indexOf(b.id);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [catalog.presets]);

  const resultTabs: Array<{ id: ResultSubmenuTab; short: string; label: string }> = report
    ? [
        { id: 'overall', short: 'E2E', label: 'Overall' },
        { id: 'l3', short: 'L3', label: 'Framework' },
        { id: 'l2', short: 'L2', label: 'Kernel & IO' },
        { id: 'l1', short: 'L1', label: 'Microarch' },
        { id: 'l4', short: 'L4', label: 'Serving' },
        { id: 'files', short: 'Disk', label: `Artifacts (${runPayload?.artifacts?.length ?? 0})` },
      ]
    : [];

  return (
    <div className="space-y-5">
      {/* Top Strip: Fidelity Presets + Bidirectional CLI Command Bar */}
      <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-semibold text-slate-700 mr-1">Fidelity Presets:</span>
            {orderedPresets.map((preset) => {
              const active = activePresetId === preset.id;
              const isCycleHeavy =
                preset.modes.kernel_isa === 'cycle' || preset.modes.serving === 'cycle';
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset.id)}
                  title={preset.description}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    active
                      ? isCycleHeavy
                        ? 'bg-rose-700 text-white'
                        : 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          <div className="text-xs font-mono text-slate-500">
            L3={config.modes.framework_graph} · L2={config.modes.kernel_isa} · L1=
            {config.modes.kernel_isa === 'fast' ? 'analytic' : config.modes.microarch} · L4=
            {config.modes.serving}
          </div>
        </div>

        {/* Bidirectional CLI Command Bar */}
        <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
          <div className="flex-1 flex items-center gap-2 bg-slate-50 border border-slate-300 rounded-md px-3 py-1.5 focus-within:ring-2 focus-within:ring-slate-900/15">
            <Terminal className="w-3.5 h-3.5 text-slate-500 shrink-0" />
            <input
              type="text"
              aria-label="Orchestrator CLI command input"
              value={cliText}
              onFocus={() => setCliEditing(true)}
              onChange={(e) => {
                setCliEditing(true);
                setCliText(e.target.value);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleApplyCli();
                }
              }}
              className="w-full bg-transparent text-xs font-mono text-slate-800 focus:outline-none"
              placeholder="Paste or edit: python3 -m orchestrator run --profile ... --serving-mode cycle ..."
            />
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={handleApplyCli}
              className="h-9 px-3 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
            >
              Apply CLI
            </button>
            <button
              type="button"
              onClick={handleCopyCli}
              className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap"
            >
              {copiedCli ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedCli ? 'Copied' : 'Copy CLI'}
            </button>
          </div>
        </div>
        {cliFeedback && (
          <div className="text-xs text-emerald-800 font-medium">{cliFeedback}</div>
        )}
      </section>

      {/* Main 2-Column Simulator Workbench */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: 5-Layer Hierarchical Parameter Console */}
        <div className="xl:col-span-5 xl:sticky xl:top-4">
          <SimulatorConfigPanel
            catalog={catalog}
            config={config}
            profileDefaults={profileDefaults}
            issues={issues}
            loading={loading}
            elapsedS={elapsedS}
            progress={progress}
            onConfigChange={onConfigChange}
            onResetDefaults={onResetDefaults}
            onRun={onRun}
            onCancel={onCancel}
          />
        </div>

        {/* Right: Per-Layer Results Canvas */}
        <div className="xl:col-span-7 space-y-4 min-w-0">
          {error && (
            <div
              ref={errorBannerRef}
              role="alert"
              className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900 space-y-2"
            >
              <div className="flex items-start gap-2 font-semibold">
                <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
                <span>Simulation execution failed: {error.message}</span>
              </div>
              {error.details && (
                <pre className="p-2.5 bg-white border border-rose-200 rounded text-[11px] font-mono text-rose-900 overflow-x-auto max-h-40 whitespace-pre-wrap">
                  {error.details}
                </pre>
              )}
            </div>
          )}

          {!report ? (
            <div className="bg-white border border-slate-200 rounded-lg py-16 px-6 text-center text-sm text-slate-500">
              {loading
                ? `Executing 4-layer simulation (${elapsedS}s)...`
                : 'Configure the 5 layers on the left (including Compute GPU, IO Fabric & Multi-Dim Sweep Matrix) and click Run 4-Layer Simulation.'}
            </div>
          ) : (
            <>
              {/* 6-Tab Per-Layer Result Submenu Bar */}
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
                  <div className="font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
                    Run {runPayload?.run_id ?? '—'} · {formatFixed(report.total_elapsed_s, 2)}s
                  </div>
                </div>
                <div
                  role="tablist"
                  aria-label="Simulation results by layer"
                  className="grid grid-cols-3 sm:grid-cols-6 gap-1 bg-slate-100 p-1 rounded-md"
                >
                  {resultTabs.map((t) => {
                    const active = resultTab === t.id;
                    return (
                      <button
                        key={t.id}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        onClick={() => setResultTab(t.id)}
                        className={`px-2 py-1.5 rounded text-xs font-medium transition-colors flex flex-col items-center justify-center whitespace-nowrap ${
                          active
                            ? 'bg-slate-900 text-white'
                            : 'text-slate-600 hover:bg-white hover:text-slate-900'
                        }`}
                      >
                        <span className="font-mono text-[10px] opacity-80">{t.short}</span>
                        <span className="truncate max-w-full">{t.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* ==================== RESULT TAB 1: OVERALL / E2E ==================== */}
              {resultTab === 'overall' && (
                <div className="space-y-4">
                  {/* 4-Column KPI Summary Strip */}
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500 truncate">Peak Tot / GPU</div>
                      <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                        {formatFixed(sweepSummary.peakTotPerGpu, 1)}
                      </div>
                      <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                        tok/s ·{' '}
                        {sweepSummary.peakTotConcurrency != null
                          ? `C=${sweepSummary.peakTotConcurrency}`
                          : 'open-loop'}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Peak Interactivity</div>
                      <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                        {formatFixed(sweepSummary.peakInteractivity, 1)}
                      </div>
                      <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                        tok/s/user ·{' '}
                        {sweepSummary.peakInteractivityConcurrency != null
                          ? `C=${sweepSummary.peakInteractivityConcurrency}`
                          : 'open-loop'}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">
                        {sloEnabled ? 'SLO-Compliant Goodput' : 'Min TTFT (P50)'}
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
                          ? `${sloPassedRows.length}/${allResults.length} pts pass SLO`
                          : `ms · Preempts ${sweepSummary.totalPreemptions}`}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">
                        {runPayload?.layer_io_probe && !runPayload.layer_io_probe.error
                          ? `L2-IO ${runPayload.layer_io_probe.collective.toUpperCase()}`
                          : 'Wall Time & Fidelity'}
                      </div>
                      <div className="text-2xl font-bold text-slate-900 font-mono tabular-nums mt-1">
                        {runPayload?.layer_io_probe && !runPayload.layer_io_probe.error
                          ? `${formatFixed(runPayload.layer_io_probe.makespan_us, 0)}us`
                          : `${formatFixed(report.total_elapsed_s, 3)}s`}
                      </div>
                      <div className="text-xs text-slate-500 mt-1 font-mono truncate">
                        {runPayload?.layer_io_probe && !runPayload.layer_io_probe.error
                          ? `${formatFixed(runPayload.layer_io_probe.eff_bw_gbs, 0)} GB/s · ${hwSummary?.io_fabric.scale_up_tech ?? ''}`
                          : `L2=${report.modes.kernel_isa} · L4=${report.modes.serving}`}
                      </div>
                    </div>
                  </div>

                  {/* Performance Trend Chart (with Multi-Dim Workload Bucket Filter) */}
                  <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          {hasRefPoints
                            ? 'Concurrency Scaling: Interactivity vs Throughput per GPU'
                            : uniqueBuckets.length > 1
                              ? 'Multi-Dimensional Workload Scaling Trend'
                              : 'User Sweep Performance Trend'}
                        </h3>
                        <div className="text-xs text-slate-500 mt-0.5 font-mono">
                          {hasRefPoints && refComp
                            ? `Ref ${refComp.reference} (Inter MAPE ${refComp.inter_mape_pct}% · Tot MAPE ${refComp.tot_mape_pct}%)`
                            : refComp && refComp.matched === false && refComp.ref_mismatch_reason
                              ? `No reference overlay · ${refComp.ref_mismatch_reason}`
                              : uniqueBuckets.length > 1
                                ? `${uniqueBuckets.length} (ISL/OSL) buckets × ${filteredResults.length} displayed points`
                                : 'Custom / trend-only sweep (no public reference baseline)'}
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 shrink-0">
                        {uniqueBuckets.length > 1 && (
                          <select
                            aria-label="Filter workload bucket"
                            value={selectedBucketFilter}
                            onChange={(e) => setSelectedBucketFilter(e.target.value)}
                            className="h-8 px-2 text-xs bg-white border border-slate-300 rounded-md text-slate-800"
                          >
                            <option value="all">All Buckets ({uniqueBuckets.length})</option>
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
                            Throughput &amp; Interactivity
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
                            Latency &amp; KV/Comm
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
                            <Tooltip
                              contentStyle={{
                                fontSize: 12,
                                borderRadius: 6,
                                borderColor: '#cbd5e1',
                              }}
                            />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Line
                              yAxisId="left"
                              type="monotone"
                              dataKey="simTotPerGpu"
                              name="Sim Tot/GPU (tok/s)"
                              stroke="#be123c"
                              strokeWidth={2.2}
                              dot={{ r: 4 }}
                            />
                            {hasRefPoints && (
                              <Line
                                yAxisId="left"
                                type="monotone"
                                dataKey="refTotPerGpu"
                                name="Ref Tot/GPU (tok/s)"
                                stroke="#be123c"
                                strokeDasharray="5 5"
                                strokeWidth={1.6}
                                dot={{ r: 3 }}
                              />
                            )}
                            <Line
                              yAxisId="right"
                              type="monotone"
                              dataKey="simInteractivity"
                              name="Sim Interactivity (tok/s/u)"
                              stroke="#0f172a"
                              strokeWidth={2.2}
                              dot={{ r: 4 }}
                            />
                            {hasRefPoints && (
                              <Line
                                yAxisId="right"
                                type="monotone"
                                dataKey="refInteractivity"
                                name="Ref Interactivity (tok/s/u)"
                                stroke="#64748b"
                                strokeDasharray="5 5"
                                strokeWidth={1.6}
                                dot={{ r: 3 }}
                              />
                            )}
                          </LineChart>
                        ) : (
                          <LineChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="pointLabel" tick={{ fontSize: 11, fill: '#475569' }} />
                            <YAxis
                              yAxisId="left"
                              tick={{ fontSize: 11, fill: '#475569' }}
                              label={{
                                value: 'Latency (ms)',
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
                                value: 'Utilization (%)',
                                angle: 90,
                                position: 'insideRight',
                                style: { fontSize: 11, fill: '#64748b' },
                              }}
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

                  {/* Multi-Dimensional Sweep Metrics Table */}
                  <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                    <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                      <h3 className="text-sm font-semibold text-slate-900">
                        Multi-Dimensional Sweep Metrics Table
                      </h3>
                      <span className="text-xs font-mono text-slate-500 tabular-nums">
                        {filteredResults.length} point(s) · {report.serving_report.mode}
                      </span>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left border-collapse text-xs">
                        <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                          <tr>
                            {uniqueBuckets.length > 1 && <th className="py-2 px-2 font-medium whitespace-nowrap">ISL/OSL</th>}
                            <th className="py-2 px-2 font-medium whitespace-nowrap">Point</th>
                            <th className="py-2 px-2 font-medium text-right whitespace-nowrap">TTFT P50</th>
                            <th className="py-2 px-2 font-medium text-right whitespace-nowrap">TTFT P99</th>
                            <th className="py-2 px-2 font-medium text-right whitespace-nowrap">ITL Mean</th>
                            <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Inter</th>
                            <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Tot/GPU</th>
                            <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Comm%</th>
                            {sloEnabled && <th className="py-2 px-2 font-medium text-right whitespace-nowrap">SLO</th>}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                          {filteredResults.map((r, idx) => (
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
                                <td
                                  className="py-2 px-2 text-right whitespace-nowrap"
                                  title={(r.slo_violations ?? []).join('; ')}
                                >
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
                  </section>

                  {/* Public Reference Alignment Table */}
                  {hasRefPoints && refComp && (
                    <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                      <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold text-slate-900">
                          Measured Reference Alignment ({refComp.reference})
                        </h3>
                        <span className="text-xs font-mono text-slate-600 tabular-nums">
                          Inter MAPE {refComp.inter_mape_pct}% · Tot MAPE {refComp.tot_mape_pct}%
                        </span>
                      </div>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left border-collapse text-xs">
                          <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                            <tr>
                              <th className="py-2 px-3 font-medium">Conc</th>
                              <th className="py-2 px-3 font-medium text-right">Ref Inter</th>
                              <th className="py-2 px-3 font-medium text-right">Sim Inter</th>
                              <th className="py-2 px-3 font-medium text-right">Inter Err</th>
                              <th className="py-2 px-3 font-medium text-right">Ref Tot/GPU</th>
                              <th className="py-2 px-3 font-medium text-right">Sim Tot/GPU</th>
                              <th className="py-2 px-3 font-medium text-right">Tot Err</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                            {refComp.points.map((pt) => (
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
                    </section>
                  )}
                </div>
              )}

              {/* ==================== RESULT TAB 2/3/4/6: L3, L2, L1, ARTIFACTS ==================== */}
              {(resultTab === 'l3' || resultTab === 'l2' || resultTab === 'l1' || resultTab === 'files') && (
                <LayerHandoffPanel
                  report={report}
                  frameworkBundle={runPayload?.framework_bundle}
                  layerIoProbe={runPayload?.layer_io_probe}
                  layerComputeProbe={runPayload?.layer_compute_probe}
                  resolvedHwSummary={hwSummary}
                  artifactDir={runPayload?.artifact_dir}
                  artifacts={runPayload?.artifacts}
                  markdown={runPayload?.markdown}
                  controlledTab={resultTab}
                  hideHeaderAndTabs
                  onInspectArtifact={setInspectArtifact}
                  onOpenStandaloneLayer={onOpenStandaloneLayer}
                />
              )}

              {/* ==================== RESULT TAB 5: L4 SERVING DEEP DIAGNOSTICS ==================== */}
              {resultTab === 'l4' && (
                <div className="space-y-4">
                  {/* Cycle-Mode Deep Diagnostics */}
                  <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          L4 Serving Engine Diagnostics ({report.serving_report.mode})
                        </h3>
                        <p className="text-xs text-slate-500 mt-0.5">
                          DES tail latency percentiles, HIP Graph capture hit rate, mixed steps, host-bound share, and DP imbalance.
                        </p>
                      </div>
                      <span className="text-xs font-mono text-rose-700 font-semibold">
                        Elapsed {formatFixed(report.serving_report.elapsed_s, 3)}s · {allResults.length} pt(s)
                      </span>
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                      <div className="border border-slate-200 rounded-md p-3.5">
                        <div className="text-xs font-medium text-slate-800 mb-2">
                          TTFT Percentile Distribution (ms)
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
                          DES Scheduler &amp; Kernel Capture Telemetry
                        </div>
                        <table className="w-full text-left border-collapse text-xs">
                          <thead className="border-b border-slate-200 text-slate-500">
                            <tr>
                              <th className="py-1.5 pr-2 font-medium">Point</th>
                              <th className="py-1.5 px-2 font-medium text-right">Graph%</th>
                              <th className="py-1.5 px-2 font-medium text-right">Mixed%</th>
                              <th className="py-1.5 px-2 font-medium text-right">Host%</th>
                              <th className="py-1.5 px-2 font-medium text-right">Peak KV%</th>
                              <th className="py-1.5 pl-2 font-medium text-right">Preempt</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                            {allResults.map((r, i) => (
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

                  {/* PD Disaggregation Pipeline Utilization (shown when deployment_mode === 'pd_disaggregated') */}
                  {allResults.some(
                    (r) => r.deployment_mode === 'pd_disaggregated' || r.prefill_util != null
                  ) && (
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
                              <th className="py-2 px-3 font-medium">Point</th>
                              <th className="py-2 px-2 font-medium text-right">Prefill Util</th>
                              <th className="py-2 px-2 font-medium text-right">KV RDMA Util</th>
                              <th className="py-2 px-2 font-medium text-right">Decode Util</th>
                              <th className="py-2 px-2 font-medium text-right">KV Exposed</th>
                              <th className="py-2 px-2 font-medium text-right">Cluster KV BW</th>
                              <th className="py-2 px-3 font-medium text-right">Bottleneck</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                            {allResults.map((r, i) => (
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

                  {/* HBM & KV Cache Budget Strip */}
                  {hbmSegments.length > 0 && report.serving_report.hbm_budget && (
                    <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                      <div className="flex items-center justify-between text-xs">
                        <h3 className="text-sm font-semibold text-slate-900">HBM &amp; KV Cache Budget</h3>
                        <span className="font-mono text-slate-600 tabular-nums">
                          {formatFixed(report.serving_report.hbm_budget.hbm_usable_gb, 1)} GB usable / GPU ·{' '}
                          Cluster KV {formatCompactTokens(report.serving_report.hbm_budget.total_cluster_kv_tokens)} tokens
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

                  {/* Full L4 / E2E Markdown Report */}
                  <LayerHandoffPanel
                    report={report}
                    frameworkBundle={runPayload?.framework_bundle}
                    layerIoProbe={runPayload?.layer_io_probe}
                    layerComputeProbe={runPayload?.layer_compute_probe}
                    resolvedHwSummary={hwSummary}
                    artifactDir={runPayload?.artifact_dir}
                    artifacts={runPayload?.artifacts}
                    markdown={runPayload?.markdown}
                    controlledTab="l4"
                    hideHeaderAndTabs
                    onInspectArtifact={setInspectArtifact}
                    onOpenStandaloneLayer={onOpenStandaloneLayer}
                  />
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* On-Disk Artifact Preview Modal */}
      <ArtifactInspectorModal
        artifact={inspectArtifact}
        onClose={() => setInspectArtifact(null)}
      />
    </div>
  );
};
