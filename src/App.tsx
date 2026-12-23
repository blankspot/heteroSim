import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Compass,
  Cpu,
  GitCompare,
  History,
  Layers,
  Menu,
  Network,
  Play,
  SlidersHorizontal,
  Square,
  X,
} from 'lucide-react';
import type {
  AlignmentReport,
  ApiErrorState,
  CatalogResponse,
  CompareRequest,
  ComparisonReport,
  JobProgress,
  LayerMode,
  SimulationRequest,
  SimulationRunPayload,
} from './types';
import { SimulatorView } from './components/SimulatorView';
import { ResultsHistoryView } from './components/ResultsHistoryView';
import {
  StandaloneLayersView,
  type StandaloneLayerId,
} from './components/StandaloneLayersView';
import { CompareView } from './components/CompareView';
import { AlignmentView } from './components/AlignmentView';
import { CatalogView } from './components/CatalogView';
import { IoModelingView } from './components/IoModelingView';
import { StackArchitectureView } from './components/StackArchitectureView';
import { DEFAULT_CUSTOM_PROFILE } from './components/SimulatorConfigPanel';
import { cancelBackendJob, runAsyncJob, useElapsedSeconds } from './utils/asyncJobs';
import {
  buildIoConfigForGpu,
  getGpuPresetSpec,
  INDUSTRY_WORKLOAD_BUCKETS,
} from './utils/hwPresets';
import { validateSimulationConfig } from './utils/simValidation';
import { classifyFidelityProfile, FULL_CYCLE_DEFAULTS } from './utils/pipelineStages';
import { LanguageToggle, useI18n } from './i18n/I18nContext';

type TabId =
  | 'overview'
  | 'simulator'
  | 'io_modeling'
  | 'layers'
  | 'results'
  | 'compare'
  | 'alignment'
  | 'catalog';

interface NavItemDef {
  id: TabId;
  label: string;
  labelZh: string;
  section: string;
  sectionZh: string;
  icon: React.FC<{ className?: string }>;
}

const NAV_SECTIONS: Array<{ title: string; titleZh: string; items: NavItemDef[] }> = [
  {
    title: 'Simulation',
    titleZh: '仿真工作台',
    items: [
      {
        id: 'simulator',
        label: 'Full-Cycle E2E',
        labelZh: '全周期端到端仿真',
        section: 'Simulation',
        sectionZh: '仿真工作台',
        icon: SlidersHorizontal,
      },
      {
        id: 'io_modeling',
        label: 'Scale-Up IO Co-Sim',
        labelZh: 'Scale-Up IO 协同仿真',
        section: 'Simulation',
        sectionZh: '仿真工作台',
        icon: Network,
      },
      {
        id: 'layers',
        label: 'Layer Sandbox (L4–L1)',
        labelZh: '分层沙箱 (L4–L1)',
        section: 'Simulation',
        sectionZh: '仿真工作台',
        icon: Cpu,
      },
    ],
  },
  {
    title: 'Guide',
    titleZh: '概览与引导',
    items: [
      {
        id: 'overview',
        label: 'Architecture & Guide',
        labelZh: '架构与使用指南',
        section: 'Guide',
        sectionZh: '概览与引导',
        icon: Compass,
      },
    ],
  },
  {
    title: 'Analysis & Assets',
    titleZh: '分析与资产',
    items: [
      {
        id: 'results',
        label: 'Results History',
        labelZh: '历史结果记录',
        section: 'Analysis & Assets',
        sectionZh: '分析与资产',
        icon: History,
      },
      {
        id: 'compare',
        label: 'Mode Comparison',
        labelZh: '模式对比分析',
        section: 'Analysis & Assets',
        sectionZh: '分析与资产',
        icon: GitCompare,
      },
      {
        id: 'alignment',
        label: '8-Axis Alignment',
        labelZh: '8 轴对齐基准',
        section: 'Analysis & Assets',
        sectionZh: '分析与资产',
        icon: Activity,
      },
      {
        id: 'catalog',
        label: 'Profiles & Kernels',
        labelZh: '配置与算子资产',
        section: 'Analysis & Assets',
        sectionZh: '分析与资产',
        icon: Layers,
      },
    ],
  },
];

const ALL_NAV_ITEMS: NavItemDef[] = NAV_SECTIONS.flatMap((s) => s.items);

export const PROFILE_DEFAULTS: Record<string, Partial<SimulationRequest>> = {
  inferencex_dsr1_mi300x_sglang_v0519: {
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    parallel: 'ep8',
    mtp_k: 1,
  },
  sglang_mi300x_dsv3_mtp_v050: {
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    parallel: 'tp8',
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
  input_source: 'public',
  profile: 'inferencex_dsr1_mi300x_sglang_v0519',
  model: 'deepseek-r1-671b',
  gpu: 'mi300x',
  gpu_arch_mode: 'preset',
  gpu_preset_id: 'mi300x',
  custom_gpu: { ...getGpuPresetSpec('mi300x').spec },
  io_fabric: buildIoConfigForGpu('mi300x'),
  parallel: 'ep8',
  precision: 'auto',
  kv_dtype: 'auto',
  modes: {
    framework_graph: 'cycle',
    kernel_isa: 'cycle',
    microarch: 'cycle',
    serving: 'cycle',
  },
  workload_buckets: [INDUSTRY_WORKLOAD_BUCKETS[1]], // InferenceX 8K / 1K
  slo_targets: {
    enabled: false,
    ttft_p99_ms: 2000,
    itl_mean_ms: 50,
    min_interactivity: 20,
  },
  custom_profile: { ...DEFAULT_CUSTOM_PROFILE },
  launch_cmd: '',
  from_docker: '',
  from_rootfs: '',
  rocprofv3_csv: '',
  dryrun_pack_dir: '',
  enable_pytorch_dryrun: false,
  image_catalog_id: '',
  manifest_path: '',
  cache_json: '',
  io_mode: FULL_CYCLE_DEFAULTS.io_mode ?? 'microarch',
  io_algo: FULL_CYCLE_DEFAULTS.io_algo ?? 'autotune',
  enable_cosim: true,
  fabric_topology: true,
  all_loops: true,
  with_microscope: true,
  strict_layer_trace: true,
  lockstep_layer: false,
  lockstep_gpus: 0,
  lockstep_scope: 'decode',
  lockstep_layers: 'representative',
  lockstep_addr_trace: '',
  l2_warm_residency: true,
  multi_stream_overlap: true,
  addrstream_path: '',
  backend: 'cpu',
  cal_file: '',
  no_cal: false,
  threads: 0,
  workers: 0,
  workload_mode: 'closed-loop',
  deployment_mode: 'colocated',
  prefill_instances: 1,
  decode_instances: 2,
  prefill_parallel: '',
  decode_parallel: '',
  kv_transfer_mode: 'layer_pipelined',
  concurrencies: [9, 17, 28],
  qps: 2.0,
  qps_points: [1.0, 2.0, 4.0],
  isl: 8192,
  osl: 1024,
  num_requests: 0,
  warmup_reqs: null,
  workload_dist: 'fixed',
  mtp_k: 1,
  mtp_alpha: 0.8,
  prefix_hit_rate: 0.0,
  seed: 42,
};

export function App() {
  const { isZh, t } = useI18n();
  const [activeTab, setActiveTab] = useState<TabId>('simulator');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [standaloneLayer, setStandaloneLayer] = useState<StandaloneLayerId>('l4');
  const [standaloneBundlePath, setStandaloneBundlePath] = useState<string>('');

  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [simConfig, setSimConfig] = useState<SimulationRequest>(DEFAULT_SIM_CONFIG);
  const [simRunPayload, setSimRunPayload] = useState<SimulationRunPayload | null>(null);
  const [runsRefreshSignal, setRunsRefreshSignal] = useState(0);
  const [focusResultRunId, setFocusResultRunId] = useState<string | null>(null);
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
      const outcome = await runAsyncJob<SimulationRunPayload>({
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
      setSimRunPayload(outcome.data);
      setFocusResultRunId(outcome.data.run_id);
      setRunsRefreshSignal((n) => n + 1);
      setActiveTab('results');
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

    // Auto-select the latest uploaded Image Catalog matching the default GPU arch (if any)
    (async () => {
      try {
        const resp = await fetch('/api/image-catalogs');
        if (!resp.ok || !active) return;
        const data = await resp.json();
        const list = Array.isArray(data?.catalogs) ? data.catalogs : [];
        const uploaded = list.filter(
          (c: { is_builtin?: boolean; stats?: { packed_co_binaries?: number } }) =>
            !c.is_builtin && (c.stats?.packed_co_binaries ?? 0) > 0
        );
        if (uploaded.length === 0 || !active) return;
        setSimConfig((prev) => {
          if (prev.image_catalog_id) return prev;
          const wantArch = String(prev.gpu || '').toLowerCase().includes('355') ? 'gfx950' : 'gfx942';
          const match = uploaded.find(
            (c: { gfx_arch?: string }) => String(c.gfx_arch || '').toLowerCase().includes(wantArch)
          );
          if (!match?.catalog_id) return prev;
          return { ...prev, image_catalog_id: String(match.catalog_id) };
        });
      } catch {
        // non-fatal
      }
    })();

    // Load the most recent saved run if available instead of auto-launching a heavy Full Cycle run
    (async () => {
      try {
        const listResp = await fetch('/api/runs');
        if (!listResp.ok) return;
        const listData = await listResp.json();
        const runs = Array.isArray(listData?.runs) ? listData.runs : [];
        if (runs.length === 0 || !active) return;
        const latestRunId = runs[0]?.run_id;
        if (!latestRunId) return;
        const runResp = await fetch(`/api/runs/${encodeURIComponent(latestRunId)}`);
        if (!runResp.ok) return;
        const payload = (await runResp.json()) as SimulationRunPayload;
        if (active && payload?.report) {
          setSimRunPayload((prev) => prev ?? payload);
        }
      } catch {
        // non-fatal: user starts cleanly with Full-Cycle blueprint
      }
    })();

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
  }, [loadSavedAlignment]);

  const activeNavItem = ALL_NAV_ITEMS.find((n) => n.id === activeTab) ?? ALL_NAV_ITEMS[0];
  const activeNavLabel = isZh ? activeNavItem.labelZh : activeNavItem.label;
  const activeNavSection = isZh ? activeNavItem.sectionZh : activeNavItem.section;

  const handleSelectProfileFromCatalog = (profileId: string) => {
    const defaults = PROFILE_DEFAULTS[profileId] ?? {};
    const targetGpu = defaults.gpu ?? simConfig.gpu;
    const preset = getGpuPresetSpec(targetGpu);
    const next: SimulationRequest = {
      ...simConfig,
      input_source: 'public',
      ...defaults,
      profile: profileId,
      gpu: targetGpu,
      gpu_preset_id: preset.id,
      gpu_arch_mode: 'preset',
      custom_gpu: { ...preset.spec },
      io_fabric: buildIoConfigForGpu(preset.id),
    };
    setSimConfig(next);
    setActiveTab('simulator');
    runSimulation(next);
  };

  const handleOpenStandaloneLayer = (layer: StandaloneLayerId, bundlePath?: string) => {
    setStandaloneLayer(layer);
    if (bundlePath) {
      setStandaloneBundlePath(bundlePath);
    }
    setActiveTab('layers');
  };

  const handleOpenResultsHistory = (runId?: string) => {
    setFocusResultRunId(runId ?? simRunPayload?.run_id ?? null);
    setRunsRefreshSignal((n) => n + 1);
    setActiveTab('results');
  };

  const handleLoadConfigIntoSimulator = (partial: Partial<SimulationRequest>) => {
    setSimConfig((prev) => ({
      ...prev,
      ...partial,
      modes: partial.modes ? { ...prev.modes, ...partial.modes } : prev.modes,
    }));
    setActiveTab('simulator');
  };

  const handleResetDefaults = () => {
    setSimConfig({
      ...DEFAULT_SIM_CONFIG,
      modes: { ...DEFAULT_SIM_CONFIG.modes },
      concurrencies: [...DEFAULT_SIM_CONFIG.concurrencies],
      qps_points: DEFAULT_SIM_CONFIG.qps_points ? [...DEFAULT_SIM_CONFIG.qps_points] : undefined,
      custom_profile: { ...DEFAULT_CUSTOM_PROFILE },
      custom_gpu: DEFAULT_SIM_CONFIG.custom_gpu ? { ...DEFAULT_SIM_CONFIG.custom_gpu } : undefined,
      io_fabric: DEFAULT_SIM_CONFIG.io_fabric ? { ...DEFAULT_SIM_CONFIG.io_fabric } : undefined,
      workload_buckets: DEFAULT_SIM_CONFIG.workload_buckets?.map((b) => ({ ...b })),
      slo_targets: DEFAULT_SIM_CONFIG.slo_targets ? { ...DEFAULT_SIM_CONFIG.slo_targets } : undefined,
    });
  };

  const simBlockingErrors = useMemo(
    () => validateSimulationConfig(simConfig, catalog).filter((i) => i.severity === 'error').length,
    [simConfig, catalog]
  );

  const activeFidelity = useMemo(() => classifyFidelityProfile(simConfig), [simConfig]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col w-64 bg-white border-r border-slate-200 shrink-0">
        <div className="h-14 px-5 border-b border-slate-200 flex items-center">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('overview');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap"
          >
            HeteroSim-GPU
          </a>
        </div>

        <nav className="flex-1 p-3 space-y-5 overflow-y-auto" aria-label={t('Primary navigation', '主导航')}>
          {NAV_SECTIONS.map((section) => (
            <div key={section.title} className="space-y-1">
              <div className="px-3 text-[11px] font-medium text-slate-400">
                {isZh ? section.titleZh : section.title}
              </div>
              {section.items.map((item) => {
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
                    <span className="truncate">{isZh ? item.labelZh : item.label}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1">
          <div className="font-mono text-slate-700">
            {t(`Version ${catalog?.version ?? '—'} · 4-Layer Stack`, `版本 ${catalog?.version ?? '—'} · 4 层仿真栈`)}
          </div>
          <div className="tabular-nums">
            {catalog
              ? t(
                  `${catalog.profiles.length} profiles · ${catalog.kernels.total_co_files} .co kernels`,
                  `${catalog.profiles.length} 份基准配置 · ${catalog.kernels.total_co_files} 个 .co 算子`
                )
              : t('Loading workspace...', '正在加载工作区...')}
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
                aria-label={t('Close navigation menu', '关闭导航菜单')}
                onClick={() => setMobileNavOpen(false)}
                className="p-1.5 rounded-md text-slate-600 hover:bg-slate-100"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <nav className="p-3 space-y-4 overflow-y-auto">
              {NAV_SECTIONS.map((section) => (
                <div key={section.title} className="space-y-1">
                  <div className="px-3 text-[11px] font-medium text-slate-400">
                    {isZh ? section.titleZh : section.title}
                  </div>
                  {section.items.map((item) => {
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
                        <span>{isZh ? item.labelZh : item.label}</span>
                      </button>
                    );
                  })}
                </div>
              ))}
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
              aria-label={t('Open navigation menu', '打开导航菜单')}
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 -ml-1 rounded-md text-slate-600 hover:bg-slate-100"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="text-slate-500 hidden sm:inline">{activeNavSection}</span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <h1 className="font-semibold text-slate-900 truncate">{activeNavLabel}</h1>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <LanguageToggle />
            <button
              type="button"
              data-testid="primary-launch-btn"
              disabled={simLoading || simBlockingErrors > 0}
              title={
                simBlockingErrors > 0
                  ? t(
                      `${simBlockingErrors} blocking feasibility or consistency error(s) must be resolved before running`,
                      `存在 ${simBlockingErrors} 项阻塞性可行性或一致性错误，请先修复再运行`
                    )
                  : t('Run simulation with current parameters', '按当前参数立即运行仿真')
              }
              onClick={() => {
                setActiveTab('simulator');
                runSimulation(simConfig);
              }}
              className={`h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-white disabled:opacity-50 disabled:cursor-not-allowed rounded-md transition-colors whitespace-nowrap shrink-0 ${
                activeFidelity.isFullCycle
                  ? 'bg-rose-700 hover:bg-rose-800'
                  : 'bg-slate-900 hover:bg-slate-800'
              }`}
            >
              <Play className="w-3.5 h-3.5" />
              {simLoading
                ? t(`Running (${simElapsedS}s)...`, `运行中 (${simElapsedS}s)...`)
                : simBlockingErrors > 0
                  ? t(`Config Blocked (${simBlockingErrors})`, `配置受阻 (${simBlockingErrors})`)
                  : activeFidelity.isFullCycle
                    ? t('Run Full Cycle', '运行全周期仿真')
                    : t('Run Simulation', '运行仿真')}
            </button>
            {simLoading && (
              <button
                type="button"
                onClick={cancelSimulation}
                className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-rose-800 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap shrink-0"
              >
                <Square className="w-3 h-3" />
                {t('Stop', '中止')}
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto overflow-x-hidden">
          {catalogError ? (
            <div
              role="alert"
              className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900"
            >
              {t('Failed to load HeteroSim-GPU catalog:', '加载 HeteroSim-GPU 目录失败：')} {catalogError}
            </div>
          ) : !catalog ? (
            <div className="py-16 text-center text-sm text-slate-500">
              {t('Loading HeteroSim-GPU catalog and profiles...', '正在加载 HeteroSim-GPU 配置目录与算子资产...')}
            </div>
          ) : (
            <>
              {activeTab === 'overview' && (
                <StackArchitectureView
                  catalog={catalog}
                  simConfig={simConfig}
                  latestRun={simRunPayload}
                  simLoading={simLoading}
                  onRunQuickSim={() => {
                    setActiveTab('simulator');
                    runSimulation(simConfig);
                  }}
                  onNavigateTab={(tab, opts) => {
                    if (opts?.standaloneLayer) {
                      setStandaloneLayer(opts.standaloneLayer);
                    }
                    setActiveTab(tab);
                  }}
                />
              )}

              {activeTab === 'simulator' && (
                <SimulatorView
                  catalog={catalog}
                  runPayload={simRunPayload}
                  loading={simLoading}
                  elapsedS={simElapsedS}
                  progress={simProgress}
                  error={simError}
                  config={simConfig}
                  profileDefaults={PROFILE_DEFAULTS}
                  onConfigChange={setSimConfig}
                  onResetDefaults={handleResetDefaults}
                  onRun={runSimulation}
                  onCancel={cancelSimulation}
                  onOpenStandaloneLayer={handleOpenStandaloneLayer}
                  onOpenResultsHistory={handleOpenResultsHistory}
                />
              )}

              {activeTab === 'results' && (
                <ResultsHistoryView
                  catalog={catalog}
                  latestRunPayload={simRunPayload}
                  initialRunId={focusResultRunId}
                  refreshSignal={runsRefreshSignal}
                  onLoadConfigIntoSimulator={handleLoadConfigIntoSimulator}
                  onSwitchToFullCycle={() => {
                    setSimConfig((prev) => ({
                      ...prev,
                      modes: {
                        framework_graph: 'cycle',
                        kernel_isa: 'cycle',
                        microarch: 'cycle',
                        serving: 'cycle',
                      },
                      io_mode: FULL_CYCLE_DEFAULTS.io_mode ?? 'microarch',
                      io_algo: FULL_CYCLE_DEFAULTS.io_algo ?? 'autotune',
                      enable_cosim: true,
                      fabric_topology: true,
                      all_loops: true,
                      with_microscope: true,
                      strict_layer_trace: true,
                      lockstep_layer: false,
                    }));
                    setActiveTab('simulator');
                  }}
                  onEnableLockstepInConfig={(numGpus?: number) => {
                    setSimConfig((prev) => ({
                      ...prev,
                      modes: {
                        framework_graph: 'cycle',
                        kernel_isa: 'cycle',
                        microarch: 'cycle',
                        serving: 'cycle',
                      },
                      io_mode: FULL_CYCLE_DEFAULTS.io_mode ?? 'microarch',
                      io_algo: FULL_CYCLE_DEFAULTS.io_algo ?? 'autotune',
                      enable_cosim: true,
                      fabric_topology: true,
                      all_loops: true,
                      with_microscope: true,
                      strict_layer_trace: true,
                      lockstep_layer: true,
                      ...(numGpus && numGpus >= 2 ? { lockstep_gpus: numGpus } : {}),
                    }));
                    setActiveTab('simulator');
                  }}
                  onOpenStandaloneLayer={handleOpenStandaloneLayer}
                  onOpenSimulator={() => setActiveTab('simulator')}
                />
              )}

              {activeTab === 'layers' && (
                <StandaloneLayersView
                  catalog={catalog}
                  activeLayer={standaloneLayer}
                  onActiveLayerChange={setStandaloneLayer}
                  initialBundlePath={standaloneBundlePath}
                  profileDefaults={PROFILE_DEFAULTS}
                />
              )}

              {activeTab === 'io_modeling' && <IoModelingView />}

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
                  activeImageCatalogId={simConfig.image_catalog_id}
                  onSelectProfileForSim={handleSelectProfileFromCatalog}
                  onSelectImageCatalogForSim={(catalogId) => {
                    setSimConfig((prev) => ({ ...prev, image_catalog_id: catalogId }));
                    setActiveTab('simulator');
                  }}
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
