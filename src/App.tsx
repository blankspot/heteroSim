import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  GitCompare,
  Layers,
  Menu,
  Play,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import type {
  AlignmentReport,
  ApiErrorState,
  CatalogResponse,
  CompareRequest,
  ComparisonReport,
  E2EPipelineReport,
  LayerMode,
  SimulationRequest,
} from './types';
import { SimulatorView } from './components/SimulatorView';
import { CompareView } from './components/CompareView';
import { AlignmentView } from './components/AlignmentView';
import { CatalogView } from './components/CatalogView';

type TabId = 'simulator' | 'compare' | 'alignment' | 'catalog';

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: React.FC<{ className?: string }> }> = [
  { id: 'simulator', label: 'Simulator', icon: SlidersHorizontal },
  { id: 'compare', label: 'Mode Comparison', icon: GitCompare },
  { id: 'alignment', label: '8-Axis Alignment', icon: Activity },
  { id: 'catalog', label: 'Profiles & Kernels', icon: Layers },
];

export const PROFILE_DEFAULTS: Record<string, Partial<SimulationRequest>> = {
  inferencex_dsr1_mi300x_sglang_v0519: {
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    parallel: 'ep8',
    mtp_k: 0,
  },
  sglang_mi300x_dsv3_mtp_v050: {
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    parallel: 'ep8',
    mtp_k: 2,
  },
  sglang_mi350x_kimi_k25_v059: {
    model: 'kimi-k2.5',
    gpu: 'mi350x',
    parallel: 'tp4',
    mtp_k: 0,
  },
  vllm_mi300x_glm53_dp8ep8_v028: {
    model: 'glm-5.3-fp8',
    gpu: 'mi300x',
    parallel: 'dp8ep8',
    mtp_k: 0,
  },
  vllm_mi355x_dsr1_fp8_v0101: {
    model: 'deepseek-r1-671b',
    gpu: 'mi355x',
    parallel: 'tp8',
    mtp_k: 0,
  },
  vllm_mi355x_quickreduce_v0202: {
    model: 'qwen2.5-72b',
    gpu: 'mi355x',
    parallel: 'tp2',
    mtp_k: 0,
  },
  vllm_mi355x_qwen3_235b_v0101: {
    model: 'qwen3-235b-a22b',
    gpu: 'mi355x',
    parallel: 'tp8',
    mtp_k: 0,
  },
};

const DEFAULT_SIM_CONFIG: SimulationRequest = {
  profile: 'inferencex_dsr1_mi300x_sglang_v0519',
  model: 'deepseek-r1-671b',
  gpu: 'mi300x',
  parallel: 'ep8',
  modes: {
    framework_graph: 'fast',
    kernel_isa: 'fast',
    microarch: 'fast',
    serving: 'fast',
  },
  concurrencies: [9, 17, 28],
  isl: 8192,
  osl: 1024,
  mtp_k: 0,
  mtp_alpha: 0.8,
  prefix_hit_rate: 0.0,
};

function useElapsedSeconds(active: boolean): number {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!active) {
      setElapsed(0);
      return;
    }
    const start = Date.now();
    setElapsed(0);
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - start) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, [active]);
  return elapsed;
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('simulator');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [simConfig, setSimConfig] = useState<SimulationRequest>(DEFAULT_SIM_CONFIG);
  const [simReport, setSimReport] = useState<E2EPipelineReport | null>(null);
  const [simMarkdown, setSimMarkdown] = useState('');
  const [simLoading, setSimLoading] = useState(false);
  const [simError, setSimError] = useState<ApiErrorState | null>(null);
  const simAbortRef = useRef<AbortController | null>(null);
  const simSeqRef = useRef(0);

  const [compareResult, setCompareResult] = useState<ComparisonReport | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<ApiErrorState | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const compareSeqRef = useRef(0);

  const [alignmentReport, setAlignmentReport] = useState<AlignmentReport | null>(null);
  const [alignmentSource, setAlignmentSource] = useState('tools/alignment_out/alignment_report.json');
  const [alignmentLoading, setAlignmentLoading] = useState(false);
  const [alignmentError, setAlignmentError] = useState<ApiErrorState | null>(null);
  const alignmentAbortRef = useRef<AbortController | null>(null);
  const alignmentSeqRef = useRef(0);

  const simElapsedS = useElapsedSeconds(simLoading);
  const compareElapsedS = useElapsedSeconds(compareLoading);

  const cancelSimulation = useCallback(() => {
    simAbortRef.current?.abort();
    simAbortRef.current = null;
    simSeqRef.current += 1;
    setSimLoading(false);
  }, []);

  const cancelComparison = useCallback(() => {
    compareAbortRef.current?.abort();
    compareAbortRef.current = null;
    compareSeqRef.current += 1;
    setCompareLoading(false);
  }, []);

  const runSimulation = useCallback(async (req: SimulationRequest) => {
    simAbortRef.current?.abort();
    const ctrl = new AbortController();
    simAbortRef.current = ctrl;
    const seq = ++simSeqRef.current;

    setSimLoading(true);
    setSimError(null);
    try {
      const resp = await fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
        signal: ctrl.signal,
      });
      const data = await resp.json();
      if (seq !== simSeqRef.current) return;
      if (!resp.ok) {
        setSimError({
          message: data.error || `HTTP ${resp.status}`,
          details: typeof data.details === 'string' ? data.details : undefined,
        });
        return;
      }
      setSimReport(data.report);
      setSimMarkdown(data.markdown ?? '');
    } catch (err) {
      if (seq !== simSeqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setSimError({
        message: err instanceof Error ? err.message : 'Simulation failed',
      });
    } finally {
      if (seq === simSeqRef.current) {
        setSimLoading(false);
        simAbortRef.current = null;
      }
    }
  }, []);

  const runComparison = useCallback(async (req: CompareRequest) => {
    compareAbortRef.current?.abort();
    const ctrl = new AbortController();
    compareAbortRef.current = ctrl;
    const seq = ++compareSeqRef.current;

    setCompareLoading(true);
    setCompareError(null);
    try {
      const resp = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
        signal: ctrl.signal,
      });
      const data = await resp.json();
      if (seq !== compareSeqRef.current) return;
      if (!resp.ok) {
        setCompareError({
          message: data.error || `HTTP ${resp.status}`,
          details: typeof data.details === 'string' ? data.details : undefined,
        });
        return;
      }
      setCompareResult(data);
    } catch (err) {
      if (seq !== compareSeqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setCompareError({
        message: err instanceof Error ? err.message : 'Comparison failed',
      });
    } finally {
      if (seq === compareSeqRef.current) {
        setCompareLoading(false);
        compareAbortRef.current = null;
      }
    }
  }, []);

  const loadSavedAlignment = useCallback(async () => {
    alignmentAbortRef.current?.abort();
    const ctrl = new AbortController();
    alignmentAbortRef.current = ctrl;
    const seq = ++alignmentSeqRef.current;

    setAlignmentLoading(true);
    setAlignmentError(null);
    try {
      const resp = await fetch('/api/alignment', { signal: ctrl.signal });
      const data = await resp.json();
      if (seq !== alignmentSeqRef.current) return;
      if (!resp.ok) {
        setAlignmentError({
          message: data.error || `HTTP ${resp.status}`,
          details: typeof data.details === 'string' ? data.details : undefined,
        });
        return;
      }
      setAlignmentReport(data.report);
      setAlignmentSource(data.source ?? 'saved');
    } catch (err) {
      if (seq !== alignmentSeqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setAlignmentError({
        message: err instanceof Error ? err.message : 'Failed to load alignment report',
      });
    } finally {
      if (seq === alignmentSeqRef.current) {
        setAlignmentLoading(false);
        alignmentAbortRef.current = null;
      }
    }
  }, []);

  const runAlignmentBenchmark = useCallback(
    async (opts: {
      kernel_mode: LayerMode;
      microarch_mode: LayerMode;
      serving_mode: LayerMode;
    }) => {
      alignmentAbortRef.current?.abort();
      const ctrl = new AbortController();
      alignmentAbortRef.current = ctrl;
      const seq = ++alignmentSeqRef.current;

      setAlignmentLoading(true);
      setAlignmentError(null);
      try {
        const resp = await fetch('/api/alignment/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(opts),
          signal: ctrl.signal,
        });
        const data = await resp.json();
        if (seq !== alignmentSeqRef.current) return;
        if (!resp.ok) {
          setAlignmentError({
            message: data.error || `HTTP ${resp.status}`,
            details: typeof data.details === 'string' ? data.details : undefined,
          });
          return;
        }
        setAlignmentReport(data.report);
        setAlignmentSource(data.source ?? 'live');
      } catch (err) {
        if (seq !== alignmentSeqRef.current) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setAlignmentError({
          message: err instanceof Error ? err.message : 'Benchmark failed',
        });
      } finally {
        if (seq === alignmentSeqRef.current) {
          setAlignmentLoading(false);
          alignmentAbortRef.current = null;
        }
      }
    },
    []
  );

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const resp = await fetch('/api/catalog');
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || `HTTP ${resp.status}`);
        }
        if (active) {
          setCatalog(data);
        }
      } catch (err) {
        if (active) {
          setCatalogError(err instanceof Error ? err.message : 'Failed to initialize catalog');
        }
      }
    })();

    runSimulation(DEFAULT_SIM_CONFIG);
    loadSavedAlignment();

    return () => {
      active = false;
      simAbortRef.current?.abort();
      compareAbortRef.current?.abort();
      alignmentAbortRef.current?.abort();
    };
  }, [runSimulation, loadSavedAlignment]);

  const activeNavLabel = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Simulator';

  const handleSelectProfileFromCatalog = (profileId: string) => {
    const next: SimulationRequest = {
      ...simConfig,
      ...(PROFILE_DEFAULTS[profileId] ?? {}),
      profile: profileId,
    };
    setSimConfig(next);
    setActiveTab('simulator');
    runSimulation(next);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col w-64 bg-white border-r border-slate-200 shrink-0">
        <div className="h-14 px-5 border-b border-slate-200 flex items-center">
          <a
            href="#simulator"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('simulator');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap"
          >
            HeteroSim-GPU
          </a>
        </div>

        <nav className="flex-1 p-3 space-y-1" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm font-medium rounded-md transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1">
          <div className="font-mono text-slate-700">
            Version {catalog?.version ?? '—'} · 4-Layer Stack
          </div>
          <div>
            {catalog
              ? `${catalog.profiles.length} profiles · ${catalog.kernels.total_co_files} .co kernels`
              : 'Loading workspace...'}
          </div>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative z-50 w-64 bg-white h-full border-r border-slate-200 flex flex-col">
            <div className="h-14 px-4 border-b border-slate-200 flex items-center justify-between">
              <span className="text-base font-bold text-slate-900">HeteroSim-GPU</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileNavOpen(false)}
                className="p-1.5 rounded-md text-slate-600 hover:bg-slate-100"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <nav className="p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-md ${
                      active ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-14 bg-white border-b border-slate-200 px-4 lg:px-6 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 -ml-1 rounded-md text-slate-600 hover:bg-slate-100"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="text-slate-500 hidden sm:inline">Workbench</span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <h1 className="font-semibold text-slate-900 truncate">{activeNavLabel}</h1>
            </div>
          </div>

          <button
            type="button"
            disabled={simLoading}
            onClick={() => {
              setActiveTab('simulator');
              runSimulation(simConfig);
            }}
            className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <Play className="w-3.5 h-3.5" />
            {simLoading ? `Running (${simElapsedS}s)...` : 'Quick Run'}
          </button>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto">
          {catalogError ? (
            <div
              role="alert"
              className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900"
            >
              Failed to load HeteroSim-GPU catalog: {catalogError}
            </div>
          ) : !catalog ? (
            <div className="py-16 text-center text-sm text-slate-500">
              Loading HeteroSim-GPU catalog and profiles...
            </div>
          ) : (
            <>
              {activeTab === 'simulator' && (
                <SimulatorView
                  catalog={catalog}
                  report={simReport}
                  markdown={simMarkdown}
                  loading={simLoading}
                  elapsedS={simElapsedS}
                  error={simError}
                  config={simConfig}
                  profileDefaults={PROFILE_DEFAULTS}
                  onConfigChange={setSimConfig}
                  onRun={runSimulation}
                  onCancel={cancelSimulation}
                />
              )}

              {activeTab === 'compare' && (
                <CompareView
                  catalog={catalog}
                  result={compareResult}
                  loading={compareLoading}
                  elapsedS={compareElapsedS}
                  error={compareError}
                  profileDefaults={PROFILE_DEFAULTS}
                  onCompare={runComparison}
                  onCancel={cancelComparison}
                />
              )}

              {activeTab === 'alignment' && (
                <AlignmentView
                  report={alignmentReport}
                  source={alignmentSource}
                  loading={alignmentLoading}
                  error={alignmentError}
                  onRunBenchmark={runAlignmentBenchmark}
                />
              )}

              {activeTab === 'catalog' && (
                <CatalogView
                  catalog={catalog}
                  onSelectProfileForSim={handleSelectProfileFromCatalog}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
