import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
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
  Play,
  AlertCircle,
  AlertTriangle,
  FileText,
  ChevronDown,
  ChevronUp,
  Square,
} from 'lucide-react';
import type {
  ApiErrorState,
  CatalogResponse,
  E2EPipelineReport,
  JobProgress,
  LayerMode,
  ModuleModes,
  SimulationRequest,
} from '../types';
import {
  computeHbmBreakdown,
  formatCompactTokens,
  formatFixed,
  formatSignedPct,
  parseConcurrencies,
  summarizeSweep,
} from '../utils/simFormat';

interface SimulatorViewProps {
  catalog: CatalogResponse;
  report: E2EPipelineReport | null;
  markdown: string;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  config: SimulationRequest;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  onConfigChange: (next: SimulationRequest) => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
}

const LAYER_META: Array<{ key: keyof ModuleModes; layer: string; name: string }> = [
  { key: 'framework_graph', layer: 'L3', name: 'Framework Graph' },
  { key: 'kernel_isa', layer: 'L2', name: 'Kernel ISA' },
  { key: 'microarch', layer: 'L1', name: 'Microarch' },
  { key: 'serving', layer: 'L4', name: 'Serving Engine' },
];

function safeParseInt(raw: string, fallback: number): number {
  const v = Number.parseInt(raw, 10);
  return Number.isFinite(v) ? v : fallback;
}

function safeParseFloat(raw: string, fallback: number): number {
  const v = Number.parseFloat(raw);
  return Number.isFinite(v) ? v : fallback;
}

function formatExtractionMethod(method?: string): string {
  if (!method) return 'standardized';
  if (method === 'profile_plus_strict_launch_parse') return 'strict launch parse';
  if (method === 'standardized_profile') return 'standardized';
  return method.replace(/_/g, ' ');
}

function formatMicroarchStatus(mode?: string): string {
  if (!mode) return '—';
  if (mode.startsWith('bypassed')) return 'bypassed (L2=fast)';
  if (mode === 'cycle') return 'cycle (strict)';
  if (mode === 'fast') return 'fast (calibrated)';
  return mode;
}

export const SimulatorView: React.FC<SimulatorViewProps> = ({
  catalog,
  report,
  markdown,
  loading,
  elapsedS,
  progress,
  error,
  config,
  profileDefaults,
  onConfigChange,
  onRun,
  onCancel,
}) => {
  const [concText, setConcText] = useState(config.concurrencies.join(', '));
  const [validationError, setValidationError] = useState<string | null>(null);
  const [showMarkdown, setShowMarkdown] = useState(false);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (error && errorBannerRef.current) {
      errorBannerRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [error]);

  const concKey = config.concurrencies.join(', ');
  useEffect(() => {
    setConcText((prev) => {
      const parsedPrev = parseConcurrencies(prev).join(', ');
      return parsedPrev === concKey ? prev : concKey;
    });
  }, [concKey]);

  const sweepSummary = useMemo(
    () => summarizeSweep(report?.serving_report.results ?? []),
    [report]
  );

  const hbmSegments = useMemo(
    () => computeHbmBreakdown(report?.serving_report.hbm_budget),
    [report]
  );

  const chartData = useMemo(() => {
    const results = report?.serving_report.results ?? [];
    const refMap = new Map(
      (report?.serving_report.reference_comparison?.points ?? []).map((p) => [p.concurrency, p])
    );
    return results.map((r) => {
      const ref = refMap.get(r.concurrency);
      return {
        concurrency: `C=${r.concurrency}`,
        concurrencyNum: r.concurrency,
        simInteractivity: Number(r.interactivity.toFixed(2)),
        refInteractivity: ref ? Number(ref.ref_interactivity.toFixed(2)) : undefined,
        simTotPerGpu: Number(r.tot_tok_s_gpu.toFixed(1)),
        refTotPerGpu: ref ? Number(ref.ref_tot_tok_s_gpu.toFixed(1)) : undefined,
        ttftP50: Number(r.ttft_p50_ms.toFixed(1)),
      };
    });
  }, [report]);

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

  const handleProfileChange = (profileId: string) => {
    const defaults = profileDefaults[profileId] ?? {};
    onConfigChange({
      ...config,
      ...defaults,
      profile: profileId,
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseConcurrencies(concText);
    if (parsed.length === 0) {
      setValidationError('Enter at least one valid concurrency integer between 1 and 2048.');
      return;
    }
    if (config.isl < 64 || config.osl < 16) {
      setValidationError('Input sequence length must be >= 64 and output length >= 16.');
      return;
    }
    setValidationError(null);
    const nextReq: SimulationRequest = { ...config, concurrencies: parsed };
    onConfigChange(nextReq);
    onRun(nextReq);
  };

  const setLayerMode = (key: keyof ModuleModes, mode: LayerMode) => {
    onConfigChange({
      ...config,
      modes: { ...config.modes, [key]: mode },
    });
  };

  const applyPreset = (presetId: string) => {
    const found = catalog.presets.find((p) => p.id === presetId);
    if (!found) return;
    onConfigChange({ ...config, modes: { ...found.modes } });
  };

  const results = report?.serving_report.results ?? [];
  const refComp = report?.serving_report.reference_comparison;
  const hasRefPoints = Boolean(refComp && Array.isArray(refComp.points) && refComp.points.length > 0);
  const hbm = report?.serving_report.hbm_budget;
  const graph = report?.framework_summary.graph_summary;
  const prov = report?.framework_summary.provenance;
  const effGpus = report?.kernel_summary.effective_gpus;
  const topoWarnings = prov?.topology_warnings ?? [];
  const manifestError = report?.kernel_summary.manifest_error;
  const isCycleKernel = config.modes.kernel_isa === 'cycle';
  const reportUsesCycleKernel = report?.modes.kernel_isa === 'cycle';

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
      {/* Configuration Sidebar Panel */}
      <form
        onSubmit={handleSubmit}
        className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5"
      >
        <div>
          <h2 className="text-base font-semibold text-slate-900">Pipeline Configuration</h2>
          <p className="text-xs text-slate-500 mt-1">
            Configure target hardware, framework profile, workload geometry, and per-layer fidelity.
          </p>
        </div>

        <div className="space-y-3.5">
          <div>
            <label htmlFor="sim-profile" className="block text-xs font-medium text-slate-700 mb-1">
              Framework Profile
            </label>
            <select
              id="sim-profile"
              value={config.profile}
              onChange={(e) => handleProfileChange(e.target.value)}
              className="w-full h-9 px-2.5 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
            >
              {catalog.profiles.map((p) => (
                <option key={p.profile_id} value={p.profile_id}>
                  {p.profile_id} ({p.framework})
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="sim-model" className="block text-xs font-medium text-slate-700 mb-1">
                Model
              </label>
              <select
                id="sim-model"
                value={config.model}
                onChange={(e) => onConfigChange({ ...config, model: e.target.value })}
                className="w-full h-9 px-2.5 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              >
                {catalog.models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="sim-gpu" className="block text-xs font-medium text-slate-700 mb-1">
                Target GPU
              </label>
              <select
                id="sim-gpu"
                value={config.gpu}
                onChange={(e) => onConfigChange({ ...config, gpu: e.target.value })}
                className="w-full h-9 px-2.5 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              >
                {catalog.gpus.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.id.toUpperCase()} ({g.gfx_arch}, {g.hbm_gb} GB)
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label htmlFor="sim-parallel" className="block text-xs font-medium text-slate-700 mb-1">
                Parallelism
              </label>
              <select
                id="sim-parallel"
                value={config.parallel}
                onChange={(e) => onConfigChange({ ...config, parallel: e.target.value })}
                className="w-full h-9 px-2 text-sm font-mono bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              >
                {catalog.parallels.map((par) => (
                  <option key={par} value={par}>
                    {par}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="sim-isl" className="block text-xs font-medium text-slate-700 mb-1">
                Input (ISL)
              </label>
              <input
                id="sim-isl"
                type="number"
                min={64}
                max={131072}
                value={config.isl}
                onChange={(e) =>
                  onConfigChange({ ...config, isl: safeParseInt(e.target.value, 0) })
                }
                className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              />
            </div>

            <div>
              <label htmlFor="sim-osl" className="block text-xs font-medium text-slate-700 mb-1">
                Output (OSL)
              </label>
              <input
                id="sim-osl"
                type="number"
                min={16}
                max={32768}
                value={config.osl}
                onChange={(e) =>
                  onConfigChange({ ...config, osl: safeParseInt(e.target.value, 0) })
                }
                className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              />
            </div>
          </div>

          <div>
            <label htmlFor="sim-concurrencies" className="block text-xs font-medium text-slate-700 mb-1">
              Concurrency Sweep (comma-separated)
            </label>
            <input
              id="sim-concurrencies"
              type="text"
              value={concText}
              onChange={(e) => {
                const raw = e.target.value;
                setConcText(raw);
                const parsed = parseConcurrencies(raw);
                if (parsed.length > 0) {
                  onConfigChange({ ...config, concurrencies: parsed });
                }
              }}
              placeholder="9, 17, 28"
              className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
            />
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label htmlFor="sim-mtp-k" className="block text-xs font-medium text-slate-700 mb-1">
                MTP Draft K
              </label>
              <input
                id="sim-mtp-k"
                type="number"
                min={0}
                max={8}
                value={config.mtp_k}
                onChange={(e) =>
                  onConfigChange({ ...config, mtp_k: safeParseInt(e.target.value, 0) })
                }
                className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              />
            </div>

            <div>
              <label htmlFor="sim-mtp-alpha" className="block text-xs font-medium text-slate-700 mb-1">
                MTP Alpha
              </label>
              <input
                id="sim-mtp-alpha"
                type="number"
                step="0.05"
                min={0}
                max={1}
                value={config.mtp_alpha}
                onChange={(e) =>
                  onConfigChange({ ...config, mtp_alpha: safeParseFloat(e.target.value, 0) })
                }
                className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              />
            </div>

            <div>
              <label htmlFor="sim-prefix" className="block text-xs font-medium text-slate-700 mb-1">
                Prefix Hit
              </label>
              <input
                id="sim-prefix"
                type="number"
                step="0.05"
                min={0}
                max={1}
                value={config.prefix_hit_rate}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    prefix_hit_rate: safeParseFloat(e.target.value, 0),
                  })
                }
                className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              />
            </div>
          </div>
        </div>

        {/* Mode Presets & Per-Layer Toggle Matrix */}
        <div className="pt-4 border-t border-slate-200 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-800">4-Layer Fidelity Modes</span>
            <span className="text-xs text-slate-500">
              Preset: <span className="font-mono text-slate-700">{activePresetId}</span>
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Fidelity presets">
            {catalog.presets.map((preset) => {
              const active = activePresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset.id)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          <div className="divide-y divide-slate-100 border border-slate-200 rounded-md">
            {LAYER_META.map((layer) => {
              const current = config.modes[layer.key];
              const l1Bypassed = layer.key === 'microarch' && !isCycleKernel;
              return (
                <div
                  key={layer.key}
                  className="flex items-center justify-between px-3 py-2 text-xs"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-mono text-slate-400 w-5">{layer.layer}</span>
                    <span className={`font-medium truncate ${l1Bypassed ? 'text-slate-400' : 'text-slate-800'}`}>
                      {layer.name}
                    </span>
                    {l1Bypassed && (
                      <span
                        className="font-mono text-[11px] text-slate-400"
                        title="Layer 1 Microarch is invoked only when Layer 2 Kernel ISA is set to cycle."
                      >
                        bypassed
                      </span>
                    )}
                  </div>
                  <div
                    className={`flex items-center bg-slate-100 p-0.5 rounded-md shrink-0 ${
                      l1Bypassed ? 'opacity-50' : ''
                    }`}
                  >
                    <button
                      type="button"
                      disabled={l1Bypassed}
                      onClick={() => setLayerMode(layer.key, 'fast')}
                      aria-label={`${layer.name} fast mode`}
                      className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap disabled:cursor-not-allowed ${
                        current === 'fast'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      fast
                    </button>
                    <button
                      type="button"
                      disabled={l1Bypassed}
                      onClick={() => setLayerMode(layer.key, 'cycle')}
                      aria-label={`${layer.name} cycle mode`}
                      className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap disabled:cursor-not-allowed ${
                        current === 'cycle'
                          ? 'bg-white text-rose-700 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      cycle
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {isCycleKernel && (
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Kernel ISA <span className="font-mono text-slate-700">cycle</span> executes real
              AMDGPU <span className="font-mono">.co</span> traces on{' '}
              <span className="font-mono text-slate-700">heterosim_cpu</span> (L1=
              <span className="font-mono text-slate-700">{config.modes.microarch}</span>). Results
              are cached progressively across runs; for first cold runs start with 1 concurrency
              point (e.g. <span className="font-mono">9</span>).
            </p>
          )}
        </div>

        {validationError && (
          <div className="flex items-start gap-2 p-3 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-md">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{validationError}</span>
          </div>
        )}

        <div className="flex gap-2">
          <button
            type="submit"
            disabled={loading}
            className="flex-1 h-10 px-4 inline-flex items-center justify-center gap-2 text-sm font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
          >
            <Play className="w-4 h-4" />
            {loading ? `Running (${elapsedS}s)...` : 'Run Simulation'}
          </button>
          {loading && (
            <button
              type="button"
              onClick={onCancel}
              className="h-10 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Square className="w-3.5 h-3.5" />
              Cancel
            </button>
          )}
        </div>

        {loading && progress && (
          <div className="text-[11px] font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded-md px-3 py-2 space-y-0.5">
            <div className="text-slate-800 truncate">{progress.stage}</div>
            {(progress.sim_calls > 0 || progress.cache_hits > 0 || progress.last_kernel) && (
              <div className="truncate text-slate-500">
                {progress.sim_calls} .co sims · {progress.cache_hits} hits
                {progress.last_kernel ? ` · ${progress.last_kernel}` : ''}
              </div>
            )}
          </div>
        )}
      </form>

      {/* Live Results Main Viewport */}
      <div className="xl:col-span-8 space-y-6">
        {loading && (
          <div
            role="status"
            className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-white border border-slate-200 rounded-lg text-xs"
          >
            <div className="flex items-start gap-2.5 min-w-0 flex-1">
              <span className="w-2 h-2 mt-1 rounded-full bg-rose-600 animate-pulse shrink-0" />
              <div className="min-w-0 space-y-0.5">
                <div className="font-medium text-slate-900 truncate">
                  {progress?.stage || 'Running simulation'}{' '}
                  <span className="font-mono font-normal text-slate-500">
                    (L3={config.modes.framework_graph} L2={config.modes.kernel_isa} L1=
                    {isCycleKernel ? config.modes.microarch : 'bypass'} L4={config.modes.serving})
                  </span>
                </div>
                {progress && (progress.sim_calls > 0 || progress.cache_hits > 0 || progress.last_kernel) && (
                  <div className="font-mono text-[11px] text-slate-600 truncate">
                    {progress.sim_calls} .co sims · {progress.cache_hits} cache hits
                    {progress.last_kernel ? ` · ${progress.last_kernel}` : ''}
                  </div>
                )}
              </div>
            </div>
            <div className="flex items-center gap-3 shrink-0">
              <span className="font-mono tabular-nums text-slate-600">Elapsed {elapsedS}s</span>
              <button
                type="button"
                onClick={onCancel}
                className="text-rose-700 hover:text-rose-800 font-medium"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {error && (
          <div
            ref={errorBannerRef}
            role="alert"
            className="flex items-start gap-2.5 p-4 text-sm text-rose-900 bg-rose-50 border border-rose-200 rounded-lg"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-700" />
            <div className="space-y-1.5 min-w-0 flex-1">
              <p className="font-medium">Simulation execution failed</p>
              <p className="font-mono text-xs text-rose-800 break-words">{error.message}</p>
              {error.details && (
                <details className="pt-1">
                  <summary className="text-xs text-rose-700 cursor-pointer select-none">
                    Show diagnostic traceback
                  </summary>
                  <pre className="mt-2 p-2.5 bg-white/80 border border-rose-200 rounded text-[11px] font-mono text-rose-900 overflow-x-auto whitespace-pre-wrap">
                    {error.details}
                  </pre>
                </details>
              )}
            </div>
          </div>
        )}

        {/* 4-Column KPI Summary Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <p className="text-xs text-slate-500">Peak Throughput / GPU</p>
            <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {loading && !report ? '...' : formatFixed(sweepSummary.peakTotPerGpu, 1)}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono">
              tok/s {sweepSummary.peakTotConcurrency ? `· C=${sweepSummary.peakTotConcurrency}` : ''}
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <p className="text-xs text-slate-500">Peak Interactivity</p>
            <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {loading && !report ? '...' : formatFixed(sweepSummary.peakInteractivity, 1)}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono">
              tok/s/user{' '}
              {sweepSummary.peakInteractivityConcurrency
                ? `· C=${sweepSummary.peakInteractivityConcurrency}`
                : ''}
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <p className="text-xs text-slate-500">Min TTFT (P50)</p>
            <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {loading && !report ? '...' : formatFixed(sweepSummary.minTtftMs, 1)}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono">
              ms · Preempts {sweepSummary.totalPreemptions}
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <p className="text-xs text-slate-500">Orchestrator Wall Time</p>
            <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {loading && !report ? '...' : `${formatFixed(report?.total_elapsed_s, 3)}s`}
            </p>
            <p className="mt-1 text-xs text-slate-500 font-mono truncate">
              {reportUsesCycleKernel
                ? `L2 sims ${report?.kernel_summary.oracle_sim_calls ?? 0} · hits ${report?.kernel_summary.oracle_cache_hits ?? 0}`
                : `Analytic L2 · ${report?.serving_report.oracle_hits ?? 0} hits`}
            </p>
          </div>
        </div>

        {/* Pareto & Scaling Chart */}
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Concurrency Scaling: Interactivity vs Throughput per GPU
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 font-mono">
                {report
                  ? `${report.framework_summary.model} · ${effGpus ?? '—'}× ${report.framework_summary.gpu.toUpperCase()} (${report.framework_summary.gfx_arch}) · ${report.framework_summary.parallel} · L3=${report.modes.framework_graph} L2=${report.modes.kernel_isa} L1=${reportUsesCycleKernel ? report.modes.microarch : 'bypass'} L4=${report.modes.serving}`
                  : 'Run a simulation to view scaling curves.'}
              </p>
            </div>
            {hasRefPoints && refComp && (
              <div className="text-xs font-mono text-slate-600 tabular-nums">
                Ref {refComp.reference} · Inter MAPE {formatFixed(refComp.inter_mape_pct, 1)}% ·
                Tot MAPE {formatFixed(refComp.tot_mape_pct, 1)}%
              </div>
            )}
          </div>

          {chartData.length > 0 ? (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 8, right: 20, left: 4, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="concurrency"
                    tick={{ fontSize: 12, fill: '#475569' }}
                    stroke="#cbd5e1"
                  />
                  <YAxis
                    yAxisId="left"
                    tick={{ fontSize: 12, fill: '#475569' }}
                    stroke="#cbd5e1"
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
                    tick={{ fontSize: 12, fill: '#475569' }}
                    stroke="#cbd5e1"
                    label={{
                      value: 'Interactivity',
                      angle: 90,
                      position: 'insideRight',
                      style: { fontSize: 11, fill: '#64748b' },
                    }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      borderColor: '#e2e8f0',
                      borderRadius: '6px',
                      fontSize: '12px',
                      fontFamily: 'IBM Plex Mono, monospace',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="simTotPerGpu"
                    name="Sim Tot/GPU (tok/s)"
                    stroke="#be123c"
                    strokeWidth={2.5}
                    dot={{ r: 5 }}
                    isAnimationActive={false}
                  />
                  {hasRefPoints && (
                    <Line
                      yAxisId="left"
                      type="monotone"
                      dataKey="refTotPerGpu"
                      name="Ref Tot/GPU (tok/s)"
                      stroke="#be123c"
                      strokeDasharray="5 4"
                      strokeWidth={1.75}
                      dot={{ r: 3.5 }}
                      isAnimationActive={false}
                    />
                  )}
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="simInteractivity"
                    name="Sim Interactivity (tok/s/u)"
                    stroke="#0f172a"
                    strokeWidth={2.25}
                    dot={{ r: 5 }}
                    isAnimationActive={false}
                  />
                  {hasRefPoints && (
                    <Line
                      yAxisId="right"
                      type="monotone"
                      dataKey="refInteractivity"
                      name="Ref Interactivity (tok/s/u)"
                      stroke="#64748b"
                      strokeDasharray="5 4"
                      strokeWidth={1.75}
                      dot={{ r: 3.5 }}
                      isAnimationActive={false}
                    />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-56 flex items-center justify-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-md">
              {loading ? `Executing 4-layer orchestrator pipeline (${elapsedS}s)...` : 'No simulation output yet.'}
            </div>
          )}
        </div>

        {/* HBM Budget + 4-Layer Timings Split */}
        {report && hbm && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex items-baseline justify-between">
                <h3 className="text-sm font-semibold text-slate-900">HBM3 & KV Cache Budget</h3>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  {formatFixed(hbm.hbm_usable_gb, 1)} GB usable / GPU
                </span>
              </div>

              <div className="h-3 w-full bg-slate-100 rounded-full overflow-hidden flex">
                {hbmSegments.map((seg) => {
                  const color =
                    seg.key === 'weights'
                      ? 'bg-slate-800'
                      : seg.key === 'activation'
                        ? 'bg-amber-500'
                        : 'bg-rose-600';
                  return (
                    <div
                      key={seg.key}
                      style={{ width: `${seg.pct}%` }}
                      className={`${color} h-full`}
                      title={`${seg.label}: ${seg.gb} GB (${seg.pct}%)`}
                    />
                  );
                })}
              </div>

              <div className="space-y-2 text-xs">
                {hbmSegments.map((seg) => {
                  const swatch =
                    seg.key === 'weights'
                      ? 'bg-slate-800'
                      : seg.key === 'activation'
                        ? 'bg-amber-500'
                        : 'bg-rose-600';
                  return (
                    <div key={seg.key} className="flex items-center justify-between">
                      <span className="flex items-center gap-2 text-slate-700">
                        <span className={`w-2.5 h-2.5 rounded-xs ${swatch}`} />
                        {seg.label}
                      </span>
                      <span className="font-mono tabular-nums text-slate-900">
                        {formatFixed(seg.gb, 2)} GB ({formatFixed(seg.pct, 1)}%)
                      </span>
                    </div>
                  );
                })}
                <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-slate-600">
                  <span>Cluster KV Capacity</span>
                  <span className="font-mono tabular-nums font-medium text-slate-900">
                    {formatCompactTokens(hbm.total_cluster_kv_tokens)} tokens
                  </span>
                </div>
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">4-Layer Execution Summary</h3>
                <span className="text-xs font-mono text-slate-500">
                  {effGpus ? `${effGpus} GPUs · ` : ''}DAG {graph?.dag_valid ? 'Valid' : 'Issues'}
                </span>
              </div>

              <div className="divide-y divide-slate-100 text-xs">
                <div className="py-2 flex items-center justify-between gap-2">
                  <span className="text-slate-600">
                    L3 Framework ({report.modes.framework_graph})
                  </span>
                  <span className="font-mono tabular-nums text-slate-900 text-right">
                    {formatExtractionMethod(prov?.extraction_method)} · {graph?.dense_layers ?? 0}D /{' '}
                    {graph?.moe_layers ?? 0}MoE
                  </span>
                </div>
                <div className="py-2 flex items-center justify-between gap-2">
                  <span className="text-slate-600">L2 Kernel ISA ({report.modes.kernel_isa})</span>
                  <span className="font-mono tabular-nums text-slate-900 text-right">
                    {reportUsesCycleKernel
                      ? `${report.kernel_summary.oracle_sim_calls} sims · ${report.kernel_summary.oracle_cache_hits} hits · `
                      : ''}
                    {formatFixed(graph?.bound_co_coverage_pct, 1)}% .co
                  </span>
                </div>
                <div className="py-2 flex items-center justify-between gap-2">
                  <span className="text-slate-600">L1 Microarch</span>
                  <span className="font-mono text-slate-900 text-right">
                    {formatMicroarchStatus(report.kernel_summary.microarch_mode)}
                  </span>
                </div>
                <div className="py-2 flex items-center justify-between gap-2">
                  <span className="text-slate-600">L4 Serving ({report.modes.serving})</span>
                  <span className="font-mono tabular-nums text-slate-900 text-right">
                    {formatFixed(report.stage_timings_s.serving, 3)}s ·{' '}
                    {report.serving_report.oracle_calls} evals / {report.serving_report.oracle_hits}{' '}
                    hits
                  </span>
                </div>
                {report.kernel_summary.resource_plan && (
                  <div className="py-2 flex items-center justify-between gap-2">
                    <span className="text-slate-600">Host Auto-Sizing</span>
                    <span className="font-mono tabular-nums text-slate-900 text-right">
                      {report.kernel_summary.resource_plan.worker_concurrency}w×
                      {report.kernel_summary.resource_plan.threads_per_sim}t ·{' '}
                      {report.kernel_summary.resource_plan.effective_cpus} CPUs /{' '}
                      {formatFixed(report.kernel_summary.resource_plan.mem_budget_gb, 1)} GB budget
                    </span>
                  </div>
                )}
              </div>

              {(topoWarnings.length > 0 || manifestError) && (
                <div className="pt-2 border-t border-slate-100 space-y-1">
                  {manifestError && (
                    <div className="flex items-start gap-1.5 text-[11px] text-amber-800">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span className="font-mono break-words">{manifestError}</span>
                    </div>
                  )}
                  {topoWarnings.map((w, idx) => (
                    <div key={idx} className="flex items-start gap-1.5 text-[11px] text-amber-800">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Concurrency Sweep Data Table */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Concurrency Sweep Metrics</h3>
            <span className="text-xs text-slate-500 font-mono">
              {results.length} sweep {results.length === 1 ? 'point' : 'points'}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <th className="py-2.5 px-4 font-medium">Conc</th>
                  <th className="py-2.5 px-3 font-medium text-right">TTFT P50 (ms)</th>
                  <th className="py-2.5 px-3 font-medium text-right">ITL Mean (ms)</th>
                  <th className="py-2.5 px-3 font-medium text-right">Interactivity</th>
                  <th className="py-2.5 px-3 font-medium text-right">Out/GPU</th>
                  <th className="py-2.5 px-3 font-medium text-right">Tot/GPU</th>
                  <th className="py-2.5 px-3 font-medium text-right">Peak KV%</th>
                  <th className="py-2.5 px-3 font-medium text-right">Comm%</th>
                  <th className="py-2.5 px-4 font-medium text-right">Preempt</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {results.map((r) => (
                  <tr key={r.concurrency} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-4 font-semibold text-slate-900">C={r.concurrency}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {formatFixed(r.ttft_p50_ms, 1)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {formatFixed(r.itl_mean_ms, 2)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-medium text-slate-900">
                      {formatFixed(r.interactivity, 2)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {formatFixed(r.out_tok_s_gpu, 1)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-semibold text-rose-700">
                      {formatFixed(r.tot_tok_s_gpu, 1)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {formatFixed(r.peak_kv_pct, 1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {formatFixed(r.avg_comm_share_pct, 1)}%
                    </td>
                    <td className="py-2.5 px-4 text-right text-slate-700">{r.preemptions}</td>
                  </tr>
                ))}
                {results.length === 0 && (
                  <tr>
                    <td colSpan={9} className="py-8 text-center font-sans text-slate-500">
                      No concurrency metrics loaded yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Measured Reference Alignment Table */}
        {hasRefPoints && refComp && (
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Measured Reference Alignment ({refComp.reference})
              </h3>
              <span className="text-xs font-mono text-slate-600 tabular-nums">
                Inter MAPE {formatFixed(refComp.inter_mape_pct, 1)}% · Tot MAPE{' '}
                {formatFixed(refComp.tot_mape_pct, 1)}%
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <th className="py-2.5 px-4 font-medium">Conc</th>
                    <th className="py-2.5 px-3 font-medium text-right">Ref Inter</th>
                    <th className="py-2.5 px-3 font-medium text-right">Sim Inter</th>
                    <th className="py-2.5 px-3 font-medium text-right">Inter Err%</th>
                    <th className="py-2.5 px-3 font-medium text-right">Ref Tot/GPU</th>
                    <th className="py-2.5 px-3 font-medium text-right">Sim Tot/GPU</th>
                    <th className="py-2.5 px-4 font-medium text-right">Tot Err%</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {refComp.points.map((pt) => (
                    <tr key={pt.concurrency} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-4 font-semibold text-slate-900">
                        C={pt.concurrency}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-600">
                        {formatFixed(pt.ref_interactivity, 1)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-900">
                        {formatFixed(pt.sim_interactivity, 2)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-amber-700">
                        {formatSignedPct(pt.inter_err_pct, 1)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-600">
                        {formatFixed(pt.ref_tot_tok_s_gpu, 0)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-900">
                        {formatFixed(pt.sim_tot_tok_s_gpu, 1)}
                      </td>
                      <td className="py-2.5 px-4 text-right text-amber-700">
                        {formatSignedPct(pt.tot_err_pct, 1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Collapsible Raw Markdown Report */}
        {markdown && (
          <div className="bg-white border border-slate-200 rounded-lg">
            <button
              type="button"
              onClick={() => setShowMarkdown((prev) => !prev)}
              aria-expanded={showMarkdown}
              className="w-full px-5 py-3 flex items-center justify-between text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors"
            >
              <span className="inline-flex items-center gap-2">
                <FileText className="w-4 h-4 text-slate-500" />
                Orchestrator Markdown Report (<code className="font-mono">e2e_report.md</code>)
              </span>
              {showMarkdown ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
            {showMarkdown && (
              <pre className="px-5 pb-4 pt-2 border-t border-slate-100 text-xs font-mono text-slate-700 overflow-x-auto whitespace-pre-wrap leading-relaxed">
                {markdown}
              </pre>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
