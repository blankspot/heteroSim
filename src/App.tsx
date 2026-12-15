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
  AsyncJobState,
  CatalogResponse,
  CompareRequest,
  ComparisonReport,
  E2EPipelineReport,
  JobProgress,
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

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

function cancelBackendJob(jobId: string | null): void {
  if (!jobId) return;
  void fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
    keepalive: true,
  }).catch(() => {});
}

type AsyncJobOutcome<T> =
  | { ok: true; data: T }
  | { ok: false; cancelled: true }
  | { ok: false; cancelled?: false; error: ApiErrorState };

async function safeParseJson(resp: Response): Promise<Record<string, unknown> | null> {
  const text = await resp.text();
  if (!text) return null;
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function isRetryableStatus(status: number): boolean {
  return status === 502 || status === 503 || status === 504 || status === 429;
}

async function runAsyncJob<T>(opts: {
  endpoint: string;
  body: unknown;
  signal: AbortSignal;
  onJobStarted: (jobId: string) => void;
  onProgress: (progress: JobProgress) => void;
}): Promise<AsyncJobOutcome<T>> {
  let startData: Record<string, unknown> | null = null;
  let lastStartErr = 'Failed to start background job';

  for (let attempt = 0; attempt < 3; attempt += 1) {
    if (opts.signal.aborted) return { ok: false, cancelled: true };
    if (attempt > 0) {
      await sleepAbortable(400 * attempt, opts.signal);
    }
    let startResp: Response;
    try {
      startResp = await fetch(`${opts.endpoint}?async=1`, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(opts.body),
        signal: opts.signal,
      });
    } catch (err) {
      if (opts.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        return { ok: false, cancelled: true };
      }
      lastStartErr = err instanceof Error ? err.message : 'Network error';
      continue;
    }

    const parsed = await safeParseJson(startResp);
    if (startResp.ok && parsed && typeof parsed.job_id === 'string') {
      startData = parsed;
      break;
    }
    if (isRetryableStatus(startResp.status) || !parsed) {
      lastStartErr = `Server/proxy returned HTTP ${startResp.status}`;
      continue;
    }
    return {
      ok: false,
      error: {
        message: typeof parsed.error === 'string' ? parsed.error : `HTTP ${startResp.status}`,
        details: typeof parsed.details === 'string' ? parsed.details : undefined,
      },
    };
  }

  if (!startData || typeof startData.job_id !== 'string') {
    return {
      ok: false,
      error: {
        message: `Could not reach simulator backend (${lastStartErr}). Try refreshing the preview window and re-running.`,
      },
    };
  }

  const jobId = startData.job_id;
  opts.onJobStarted(jobId);
  if (startData.progress && typeof startData.progress === 'object') {
    opts.onProgress(startData.progress as JobProgress);
  }

  let pollIdx = 0;
  let consecutiveErrors = 0;

  while (!opts.signal.aborted) {
    const delayMs = pollIdx === 0 ? 200 : pollIdx === 1 ? 400 : 1000;
    pollIdx += 1;
    await sleepAbortable(delayMs, opts.signal);

    let pollResp: Response;
    try {
      pollResp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
        signal: opts.signal,
      });
    } catch (err) {
      if (opts.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        return { ok: false, cancelled: true };
      }
      consecutiveErrors += 1;
      if (consecutiveErrors >= 8) {
        return {
          ok: false,
          error: {
            message:
              'Lost connection to simulator backend while polling (preview session or container may have restarted). Refresh the page and re-run — completed .co kernels are cached.',
            details: err instanceof Error ? err.message : String(err),
          },
        };
      }
      continue;
    }

    const parsed = await safeParseJson(pollResp);
    if (!pollResp.ok || !parsed) {
      if (pollResp.status === 404) {
        return {
          ok: false,
          error: {
            message:
              'Background simulation job was lost (server restarted). Please click Run again — completed .co kernels are cached.',
          },
        };
      }
      consecutiveErrors += 1;
      if (consecutiveErrors >= 8) {
        return {
          ok: false,
          error: {
            message: `Polling failed (HTTP ${pollResp.status}). Refresh the preview window and try again.`,
          },
        };
      }
      continue;
    }

    consecutiveErrors = 0;
    const job = parsed as unknown as AsyncJobState<T>;
    if (job.progress) {
      opts.onProgress(job.progress);
    }
    if (job.status === 'completed') {
      return { ok: true, data: job.result as T };
    }
    if (job.status === 'cancelled') {
      return { ok: false, cancelled: true };
    }
    if (job.status === 'failed') {
      return {
        ok: false,
        error: {
          message: job.error?.error || 'Execution failed',
          details: job.error?.details,
        },
      };
    }
  }

  return { ok: false, cancelled: true };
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
  const [simProgress, setSimProgress] = useState<JobProgress | null>(null);
  const [simError, setSimError] = useState<ApiErrorState | null>(null);
  const simAbortRef = useRef<AbortController | null>(null);
  const simJobIdRef = useRef<string | null>(null);
  const simSeqRef = useRef(0);

  const [compareResult, setCompareResult] = useState<ComparisonReport | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareProgress, setCompareProgress] = useState<JobProgress | null>(null);
  const [compareError, setCompareError] = useState<ApiErrorState | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const compareJobIdRef = useRef<string | null>(null);
  const compareSeqRef = useRef(0);

  const [alignmentReport, setAlignmentReport] = useState<AlignmentReport | null>(null);
  const [alignmentSource, setAlignmentSource] = useState('tools/alignment_out/alignment_report.json');
  const [alignmentLoading, setAlignmentLoading] = useState(false);
  const [alignmentProgress, setAlignmentProgress] = useState<JobProgress | null>(null);
  const [alignmentError, setAlignmentError] = useState<ApiErrorState | null>(null);
  const alignmentAbortRef = useRef<AbortController | null>(null);
  const alignmentJobIdRef = useRef<string | null>(null);
  const alignmentSeqRef = useRef(0);

  const simElapsedS = useElapsedSeconds(simLoading);
  const compareElapsedS = useElapsedSeconds(compareLoading);
  const alignmentElapsedS = useElapsedSeconds(alignmentLoading);

  const cancelSimulation = useCallback(() => {
    cancelBackendJob(simJobIdRef.current);
    simJobIdRef.current = null;
    simAbortRef.current?.abort();
    simAbortRef.current = null;
    simSeqRef.current += 1;
    setSimLoading(false);
    setSimProgress(null);
  }, []);

  const cancelComparison = useCallback(() => {
    cancelBackendJob(compareJobIdRef.current);
    compareJobIdRef.current = null;
    compareAbortRef.current?.abort();
    compareAbortRef.current = null;
    compareSeqRef.current += 1;
    setCompareLoading(false);
    setCompareProgress(null);
  }, []);

  const cancelAlignment = useCallback(() => {
    cancelBackendJob(alignmentJobIdRef.current);
    alignmentJobIdRef.current = null;
    alignmentAbortRef.current?.abort();
    alignmentAbortRef.current = null;
    alignmentSeqRef.current += 1;
    setAlignmentLoading(false);
    setAlignmentProgress(null);
  }, []);

  const runSimulation = useCallback(async (req: SimulationRequest) => {
    cancelBackendJob(simJobIdRef.current);
    simJobIdRef.current = null;
    simAbortRef.current?.abort();
    const ctrl = new AbortController();
    simAbortRef.current = ctrl;
    const seq = ++simSeqRef.current;

    setSimLoading(true);
    setSimError(null);
    setSimProgress({ stage: 'Starting simulation', sim_calls: 0, cache_hits: 0 });
    try {
      const outcome = await runAsyncJob<{ report: E2EPipelineReport; markdown?: string }>({
        endpoint: '/api/simulate',
        body: req,
        signal: ctrl.signal,
        onJobStarted: (id) => {
          if (seq === simSeqRef.current) simJobIdRef.current = id;
        },
        onProgress: (p) => {
          if (seq === simSeqRef.current) setSimProgress(p);
        },
      });
      if (seq !== simSeqRef.current) return;
      if (!outcome.ok) {
        if (!outcome.cancelled) setSimError(outcome.error);
        return;
      }
      setSimReport(outcome.data.report);
      setSimMarkdown(outcome.data.markdown ?? '');
    } catch (err) {
      if (seq !== simSeqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setSimError({
        message: err instanceof Error ? err.message : 'Simulation failed',
      });
    } finally {
      if (seq === simSeqRef.current) {
        setSimLoading(false);
        setSimProgress(null);
        simAbortRef.current = null;
        simJobIdRef.current = null;
      }
    }
  }, []);

  const runComparison = useCallback(async (req: CompareRequest) => {
    cancelBackendJob(compareJobIdRef.current);
    compareJobIdRef.current = null;
    compareAbortRef.current?.abort();
    const ctrl = new AbortController();
    compareAbortRef.current = ctrl;
    const seq = ++compareSeqRef.current;

    setCompareLoading(true);
    setCompareError(null);
    setCompareProgress({ stage: 'Starting comparison', sim_calls: 0, cache_hits: 0 });
    try {
      const outcome = await runAsyncJob<ComparisonReport>({
        endpoint: '/api/compare',
        body: req,
        signal: ctrl.signal,
        onJobStarted: (id) => {
          if (seq === compareSeqRef.current) compareJobIdRef.current = id;
        },
        onProgress: (p) => {
          if (seq === compareSeqRef.current) setCompareProgress(p);
        },
      });
      if (seq !== compareSeqRef.current) return;
      if (!outcome.ok) {
        if (!outcome.cancelled) setCompareError(outcome.error);
        return;
      }
      setCompareResult(outcome.data);
    } catch (err) {
      if (seq !== compareSeqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setCompareError({
        message: err instanceof Error ? err.message : 'Comparison failed',
      });
    } finally {
      if (seq === compareSeqRef.current) {
        setCompareLoading(false);
        setCompareProgress(null);
        compareAbortRef.current = null;
        compareJobIdRef.current = null;
      }
    }
  }, []);

  const loadSavedAlignment = useCallback(async () => {
    cancelBackendJob(alignmentJobIdRef.current);
    alignmentJobIdRef.current = null;
    alignmentAbortRef.current?.abort();
    const ctrl = new AbortController();
    alignmentAbortRef.current = ctrl;
    const seq = ++alignmentSeqRef.current;

    setAlignmentLoading(true);
    setAlignmentError(null);
    setAlignmentProgress(null);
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
      cancelBackendJob(alignmentJobIdRef.current);
      alignmentJobIdRef.current = null;
      alignmentAbortRef.current?.abort();
      const ctrl = new AbortController();
      alignmentAbortRef.current = ctrl;
      const seq = ++alignmentSeqRef.current;

      setAlignmentLoading(true);
      setAlignmentError(null);
      setAlignmentProgress({ stage: 'Starting 8-Axis Alignment Suite', sim_calls: 0, cache_hits: 0 });
      try {
        const outcome = await runAsyncJob<{ report: AlignmentReport; source?: string }>({
          endpoint: '/api/alignment/run',
          body: opts,
          signal: ctrl.signal,
          onJobStarted: (id) => {
            if (seq === alignmentSeqRef.current) alignmentJobIdRef.current = id;
          },
          onProgress: (p) => {
            if (seq === alignmentSeqRef.current) setAlignmentProgress(p);
          },
        });
        if (seq !== alignmentSeqRef.current) return;
        if (!outcome.ok) {
          if (!outcome.cancelled) setAlignmentError(outcome.error);
          return;
        }
        setAlignmentReport(outcome.data.report);
        setAlignmentSource(outcome.data.source ?? 'live');
      } catch (err) {
        if (seq !== alignmentSeqRef.current) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setAlignmentError({
          message: err instanceof Error ? err.message : 'Benchmark failed',
        });
      } finally {
        if (seq === alignmentSeqRef.current) {
          setAlignmentLoading(false);
          setAlignmentProgress(null);
          alignmentAbortRef.current = null;
          alignmentJobIdRef.current = null;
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
      cancelBackendJob(simJobIdRef.current);
      cancelBackendJob(compareJobIdRef.current);
      cancelBackendJob(alignmentJobIdRef.current);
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
          {catalog?.host_resources && (
            <div className="font-mono text-[11px] text-slate-500 pt-0.5">
              {catalog.host_resources.effective_cpus} CPUs ·{' '}
              {catalog.host_resources.available_mem_gb.toFixed(1)} GB free ·{' '}
              {catalog.host_resources.worker_concurrency}w×{catalog.host_resources.threads_per_sim}t
            </div>
          )}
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
                  progress={simProgress}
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
                  progress={compareProgress}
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
                  elapsedS={alignmentElapsedS}
                  progress={alignmentProgress}
                  error={alignmentError}
                  onRunBenchmark={runAlignmentBenchmark}
                  onCancel={cancelAlignment}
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
