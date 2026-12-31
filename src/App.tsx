import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  History,
  Lock,
  Play,
  SlidersHorizontal,
  Square,
  Upload,
  X,
  Zap,
} from 'lucide-react';
import type {
  ApiErrorState,
  CatalogResponse,
  ImagePreflightReport,
  JobProgress,
  SimulationRequest,
  SimulationRunPayload,
} from './types';
import { SimulatorView } from './components/SimulatorView';
import { ResultsHistoryView } from './components/ResultsHistoryView';
import { DEFAULT_CUSTOM_PROFILE } from './components/SimulatorConfigPanel';
import { cancelBackendJob, fetchActiveJobs, pollAsyncJob, runAsyncJob, useElapsedSeconds } from './utils/asyncJobs';
import {
  buildIoConfigForGpu,
  getGpuPresetSpec,
  INDUSTRY_WORKLOAD_BUCKETS,
} from './utils/hwPresets';
import { validateSimulationConfig } from './utils/simValidation';
import {
  applyFidelityPresetToConfig,
  FULL_CYCLE_DEFAULTS,
  normalizeSimulationRequestForRun,
} from './utils/pipelineStages';

type WorkspaceTab = 'simulator' | 'results';
export type BinarySimMode = 'cycle' | 'fast';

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
  lockstep_layer: FULL_CYCLE_DEFAULTS.lockstep_layer ?? true,
  lockstep_gpus: 0,
  lockstep_scope: FULL_CYCLE_DEFAULTS.lockstep_scope ?? 'both',
  lockstep_layers: 'representative',
  lockstep_precision: FULL_CYCLE_DEFAULTS.lockstep_precision ?? 'standard',
  lockstep_full_grid: FULL_CYCLE_DEFAULTS.lockstep_full_grid ?? false,
  lockstep_megamoe_fused: 'auto',
  allow_unlocked: false,
  lockstep_addr_trace: '',
  l2_warm_residency: true,
  multi_stream_overlap: true,
  addrstream_path: '',
  backend: 'cpu',
  cal_file: '',
  no_cal: false,
  threads: 0,
  workers: 0,
  persistent_cache_enabled: true,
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

export function resolveBinarySimMode(cfg: SimulationRequest): BinarySimMode {
  return cfg.modes.kernel_isa === 'cycle' || cfg.modes.microarch === 'cycle' ? 'cycle' : 'fast';
}

export function applyBinarySimMode(cfg: SimulationRequest, mode: BinarySimMode): SimulationRequest {
  return applyFidelityPresetToConfig(cfg, mode === 'cycle' ? 'full-cycle' : 'full-fast');
}

export function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('simulator');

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

  const [preflightReport, setPreflightReport] = useState<ImagePreflightReport | null>(null);
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [preflightNonce, setPreflightNonce] = useState(0);
  const [allowMissingOpsConfirmed, setAllowMissingOpsConfirmed] = useState(false);
  const [noImageGuardOpen, setNoImageGuardOpen] = useState(false);
  const [missingOpsGuardOpen, setMissingOpsGuardOpen] = useState(false);
  const [expandTier2Signal, setExpandTier2Signal] = useState(0);
  const [focusImageImportSignal, setFocusImageImportSignal] = useState(0);
  const [pendingRunReq, setPendingRunReq] = useState<SimulationRequest | null>(null);

  const simElapsedS = useElapsedSeconds(simLoading);

  const cancelSimulation = useCallback(() => {
    cancelBackendJob(simJobIdRef.current);
    simJobIdRef.current = null;
    simAbortRef.current?.abort();
    simAbortRef.current = null;
    simSeqRef.current += 1;
    setSimLoading(false);
    setSimProgress(null);
  }, []);

  const runSimulation = useCallback(async (req: SimulationRequest) => {
    cancelBackendJob(simJobIdRef.current);
    simJobIdRef.current = null;
    simAbortRef.current?.abort();
    const ctrl = new AbortController();
    simAbortRef.current = ctrl;
    const seq = ++simSeqRef.current;

    const canonicalMode = resolveBinarySimMode(req);
    const normalizedReq = normalizeSimulationRequestForRun(req, canonicalMode);

    setSimLoading(true);
    setSimError(null);
    setSimProgress({ stage: 'Starting simulation', sim_calls: 0, cache_hits: 0 });
    try {
      const outcome = await runAsyncJob<SimulationRunPayload>({
        endpoint: '/api/simulate',
        body: normalizedReq,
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
          const gpuLower = String(prev.gpu || '').toLowerCase();
          const wantArch = gpuLower.includes('350') || gpuLower.includes('355') ? 'gfx950' : 'gfx942';
          const match =
            uploaded.find((c: { gfx_arch?: string }) =>
              String(c.gfx_arch || '').toLowerCase().includes(wantArch)
            ) ?? uploaded[0];
          if (!match?.catalog_id) return prev;
          return { ...prev, image_catalog_id: String(match.catalog_id) };
        });
      } catch {
        // non-fatal
      }
    })();

    // Load the most recent saved run if available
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
        // non-fatal
      }
    })();

    // Reattach to any still-running background simulation (e.g. after git pull / server restart)
    (async () => {
      try {
        const activeJobs = await fetchActiveJobs<SimulationRunPayload>('simulate');
        if (!active || activeJobs.length === 0) return;
        const job = activeJobs[0];
        if (!job?.job_id) return;
        const ctrl = new AbortController();
        simAbortRef.current = ctrl;
        simJobIdRef.current = job.job_id;
        const seq = ++simSeqRef.current;
        setSimLoading(true);
        setSimError(null);
        setSimProgress(
          job.progress ?? { stage: '已重连后台仿真，正在获取进度...', sim_calls: 0, cache_hits: 0 }
        );
        const outcome = await pollAsyncJob<SimulationRunPayload>({
          jobId: job.job_id,
          kind: 'simulate',
          initialProgress: job.progress ?? null,
          signal: ctrl.signal,
          onJobReattached: (newId) => {
            if (seq === simSeqRef.current) simJobIdRef.current = newId;
          },
          onProgress: (p) => {
            if (seq === simSeqRef.current) setSimProgress(p);
          },
        });
        if (!active || seq !== simSeqRef.current) return;
        if (!outcome.ok) {
          if (!outcome.cancelled) setSimError(outcome.error);
          return;
        }
        setSimRunPayload(outcome.data);
        setFocusResultRunId(outcome.data.run_id);
        setRunsRefreshSignal((n) => n + 1);
        setActiveTab('results');
      } catch {
        // non-fatal
      } finally {
        if (active) {
          setSimLoading(false);
          setSimProgress(null);
          simAbortRef.current = null;
          simJobIdRef.current = null;
        }
      }
    })();

    return () => {
      active = false;
      simAbortRef.current?.abort();
    };
  }, []);

  // Run lightweight preflight operator coverage check whenever active image catalog / model / parallel / precision changes
  useEffect(() => {
    const cid = (simConfig.image_catalog_id || '').trim();
    setAllowMissingOpsConfirmed(false);
    setSimConfig((prev) => (prev.allow_unlocked ? { ...prev, allow_unlocked: false } : prev));
    if (!cid) {
      setPreflightReport(null);
      setPreflightLoading(false);
      return;
    }
    let alive = true;
    setPreflightLoading(true);
    const qs = new URLSearchParams({
      model: simConfig.model || 'deepseek-r1-671b',
      parallel: simConfig.parallel || 'ep8',
      precision: simConfig.precision || 'auto',
      framework: simConfig.custom_profile?.base_framework || 'sglang',
    });
    fetch(`/api/image-catalogs/${encodeURIComponent(cid)}/preflight?${qs.toString()}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: ImagePreflightReport | null) => {
        if (alive) {
          setPreflightReport(data);
        }
      })
      .catch(() => {
        if (alive) setPreflightReport(null);
      })
      .finally(() => {
        if (alive) setPreflightLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [
    simConfig.image_catalog_id,
    simConfig.model,
    simConfig.parallel,
    simConfig.precision,
    simConfig.custom_profile?.base_framework,
    preflightNonce,
  ]);

  // Auto-sync Public Benchmark Profile when an imported image catalog is first selected or auto-detected
  const lastSyncedCatalogRef = useRef<string>('');
  useEffect(() => {
    const cid = (simConfig.image_catalog_id || '').trim();
    if (!cid || !preflightReport || preflightReport.catalog_id !== cid) return;
    if (lastSyncedCatalogRef.current === cid) return;
    lastSyncedCatalogRef.current = cid;
    const matchedPid = preflightReport.matched_profile_id;
    if (matchedPid && simConfig.input_source === 'public' && matchedPid !== simConfig.profile) {
      const defaults = PROFILE_DEFAULTS[matchedPid] ?? {};
      const targetGpu = defaults.gpu ?? simConfig.gpu;
      const preset = getGpuPresetSpec(targetGpu);
      setSimConfig((prev) => ({
        ...prev,
        ...defaults,
        profile: matchedPid,
        gpu: preset.native_simulator_gpu,
        gpu_preset_id: preset.id,
        custom_gpu: { ...preset.spec },
        io_fabric: buildIoConfigForGpu(preset.id),
      }));
    }
  }, [preflightReport, simConfig.image_catalog_id, simConfig.input_source, simConfig.profile, simConfig.gpu]);

  const handleSafeConfigChange = useCallback(
    (next: SimulationRequest) => {
      if (simLoading) return;
      setSimConfig(next);
    },
    [simLoading]
  );

  const requestRunSimulation = useCallback(
    (req: SimulationRequest) => {
      if (simLoading) return;
      const mode = resolveBinarySimMode(req);
      const hasImage = Boolean((req.image_catalog_id || '').trim());
      if (mode === 'cycle' && !hasImage) {
        setPendingRunReq(req);
        setNoImageGuardOpen(true);
        return;
      }
      const hasMissingOps = Boolean(
        mode === 'cycle' &&
          hasImage &&
          preflightReport &&
          preflightReport.catalog_id === req.image_catalog_id &&
          preflightReport.missing_ops.length > 0
      );
      if (hasMissingOps && !allowMissingOpsConfirmed && !req.allow_unlocked) {
        setPendingRunReq(req);
        setMissingOpsGuardOpen(true);
        return;
      }
      const effectiveReq: SimulationRequest =
        hasMissingOps && (allowMissingOpsConfirmed || req.allow_unlocked)
          ? { ...req, allow_unlocked: true }
          : req;
      setActiveTab('simulator');
      runSimulation(effectiveReq);
    },
    [allowMissingOpsConfirmed, preflightReport, runSimulation, simLoading]
  );

  const handleOpenResultsHistory = (runId?: string) => {
    setFocusResultRunId(runId ?? simRunPayload?.run_id ?? null);
    setRunsRefreshSignal((n) => n + 1);
    setActiveTab('results');
  };

  const handleLoadConfigIntoSimulator = (partial: Partial<SimulationRequest>) => {
    if (simLoading) return;
    setSimConfig((prev) => {
      const merged: SimulationRequest = {
        ...prev,
        ...partial,
        modes: partial.modes ? { ...prev.modes, ...partial.modes } : prev.modes,
      };
      return normalizeSimulationRequestForRun(merged, resolveBinarySimMode(merged));
    });
    setActiveTab('simulator');
  };

  const handleResetDefaults = () => {
    if (simLoading) return;
    setSimConfig((prev) => ({
      ...DEFAULT_SIM_CONFIG,
      image_catalog_id: prev.image_catalog_id,
      modes: { ...DEFAULT_SIM_CONFIG.modes },
      concurrencies: [...DEFAULT_SIM_CONFIG.concurrencies],
      qps_points: DEFAULT_SIM_CONFIG.qps_points ? [...DEFAULT_SIM_CONFIG.qps_points] : undefined,
      custom_profile: { ...DEFAULT_CUSTOM_PROFILE },
      custom_gpu: DEFAULT_SIM_CONFIG.custom_gpu ? { ...DEFAULT_SIM_CONFIG.custom_gpu } : undefined,
      io_fabric: DEFAULT_SIM_CONFIG.io_fabric ? { ...DEFAULT_SIM_CONFIG.io_fabric } : undefined,
      workload_buckets: DEFAULT_SIM_CONFIG.workload_buckets?.map((b) => ({ ...b })),
      slo_targets: DEFAULT_SIM_CONFIG.slo_targets ? { ...DEFAULT_SIM_CONFIG.slo_targets } : undefined,
    }));
  };

  const simBlockingErrors = useMemo(
    () => validateSimulationConfig(simConfig, catalog).filter((i) => i.severity === 'error').length,
    [simConfig, catalog]
  );

  const binaryMode = useMemo(() => resolveBinarySimMode(simConfig), [simConfig]);
  const cycleNeedsImage = binaryMode === 'cycle' && !(simConfig.image_catalog_id || '').trim();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Clean 3-Zone Top Bar (No Sidebar) */}
      <header className="sticky top-0 z-30 h-14 bg-white border-b border-slate-200 px-4 lg:px-6 shrink-0">
        <div className="max-w-[1440px] h-full mx-auto flex items-center justify-between gap-6">
          {/* Zone 1: Brand Wordmark */}
          <a
            href="#simulator"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('simulator');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            HeteroSim
          </a>

          {/* Zone 2: Primary 2-Tab Navigation */}
          <nav
            aria-label={'主工作区导航'}
            className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
          >
            <button
              type="button"
              data-testid="nav-tab-simulator"
              onClick={() => setActiveTab('simulator')}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'simulator'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
              <span>{'仿真配置'}</span>
              {simLoading && <Lock className="w-3 h-3 text-amber-600 shrink-0" />}
            </button>
            <button
              type="button"
              data-testid="nav-tab-results"
              onClick={() => handleOpenResultsHistory(simRunPayload?.run_id)}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md inline-flex items-center gap-1.5 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'results'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <History className="w-3.5 h-3.5 shrink-0" />
              <span>{'仿真结果'}</span>
            </button>
          </nav>

          {/* Zone 3: Language Toggle + Primary Run / Stop Action */}
          <div className="flex items-center gap-2.5 shrink-0">
            {simLoading ? (
              <button
                type="button"
                data-testid="primary-stop-btn"
                onClick={cancelSimulation}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-rose-800 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap shrink-0 tabular-nums"
              >
                <Square className="w-3 h-3 fill-current" />
                {`中止 (${simElapsedS}s)`}
              </button>
            ) : (
              <button
                type="button"
                data-testid="primary-launch-btn"
                disabled={simBlockingErrors > 0}
                title={
                  simBlockingErrors > 0
                    ? `存在 ${simBlockingErrors} 项阻塞性错误，请先修复再运行`
                    : cycleNeedsImage
                      ? 'Cycle 模式需先导入离线镜像资产包，或切换至 Fast 模式'
                      : '按当前参数立即运行仿真'
                }
                onClick={() => requestRunSimulation(simConfig)}
                className={`h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium text-white disabled:opacity-50 disabled:cursor-not-allowed rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  binaryMode === 'cycle'
                    ? 'bg-rose-700 hover:bg-rose-800'
                    : 'bg-slate-900 hover:bg-slate-800'
                }`}
              >
                <Play className="w-3.5 h-3.5" />
                {simBlockingErrors > 0
                  ? `配置受阻 (${simBlockingErrors})`
                  : binaryMode === 'cycle'
                    ? '运行 Cycle 仿真'
                    : '运行 Fast 估算'}
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content Viewport */}
      <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto overflow-x-hidden">
        {catalogError ? (
          <div
            role="alert"
            className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900"
          >
            {'加载 HeteroSim 目录失败：'} {catalogError}
          </div>
        ) : !catalog ? (
          <div className="py-16 text-center text-sm text-slate-500">
            {'正在加载 HeteroSim 配置目录与算子资产...'}
          </div>
        ) : (
          <>
            {activeTab === 'simulator' && (
              <SimulatorView
                catalog={catalog}
                runPayload={simRunPayload}
                loading={simLoading}
                elapsedS={simElapsedS}
                progress={simProgress}
                error={simError}
                config={simConfig}
                binaryMode={binaryMode}
                profileDefaults={PROFILE_DEFAULTS}
                preflightReport={preflightReport}
                preflightLoading={preflightLoading}
                allowMissingOpsConfirmed={allowMissingOpsConfirmed}
                expandTier2Signal={expandTier2Signal}
                focusImageImportSignal={focusImageImportSignal}
                onToggleAllowMissingOps={(allowed) => {
                  if (simLoading) return;
                  setAllowMissingOpsConfirmed(allowed);
                  setSimConfig((prev) => ({ ...prev, allow_unlocked: allowed }));
                }}
                onRefreshPreflight={() => setPreflightNonce((n) => n + 1)}
                onSwitchBinaryMode={(mode) => {
                  if (simLoading) return;
                  setSimConfig((prev) => applyBinarySimMode(prev, mode));
                }}
                onConfigChange={handleSafeConfigChange}
                onResetDefaults={handleResetDefaults}
                onRun={requestRunSimulation}
                onCancel={cancelSimulation}
                onOpenResultsHistory={handleOpenResultsHistory}
              />
            )}

            {activeTab === 'results' && (
              <ResultsHistoryView
                catalog={catalog}
                latestRunPayload={simRunPayload}
                initialRunId={focusResultRunId}
                refreshSignal={runsRefreshSignal}
                simRunning={simLoading}
                onLoadConfigIntoSimulator={handleLoadConfigIntoSimulator}
                onSwitchToCycleMode={() => {
                  if (simLoading) return;
                  setSimConfig((prev) => applyBinarySimMode(prev, 'cycle'));
                  setActiveTab('simulator');
                }}
                onOpenSimulator={() => setActiveTab('simulator')}
              />
            )}
          </>
        )}
      </main>

      {/* Strict Cycle No-Image Gate Modal (No Built-in .co Fallback) */}
      {noImageGuardOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
          role="dialog"
          aria-modal="true"
          data-testid="no-image-guard-modal"
        >
          <div className="bg-white border border-slate-200 rounded-lg max-w-lg w-full p-5 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    {'Cycle 模式需先导入离线镜像资产包'}
                  </h2>
                  <p className="text-xs text-slate-600 mt-1 leading-relaxed">
                    {'Cycle 模式主线为基于镜像提取真实 .co 的高精度仿真，未导入镜像时禁止直接启动。请先前往 L4 导入离线镜像资产包，或切换至 Fast 启发式数值估算模式。'}
                  </p>
                </div>
              </div>
              <button
                type="button"
                aria-label={'关闭'}
                onClick={() => setNoImageGuardOpen(false)}
                className="p-1 text-slate-400 hover:text-slate-700 rounded"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2.5">
              <button
                type="button"
                data-testid="guard-import-image-btn"
                onClick={() => {
                  setNoImageGuardOpen(false);
                  setActiveTab('simulator');
                  setFocusImageImportSignal((n) => n + 1);
                }}
                className="text-left p-3.5 border border-rose-200 bg-rose-50/60 rounded-md hover:border-rose-400 hover:bg-rose-50 transition-colors flex items-start gap-3"
              >
                <Upload className="w-4 h-4 text-rose-700 shrink-0 mt-0.5" />
                <div>
                  <div className="text-xs font-semibold text-rose-950">
                    {'前往 L4 导入离线 ROCm 镜像包'}
                  </div>
                  <div className="text-[11px] text-rose-800/90 mt-0.5">
                    {'上传提取好的离线镜像资产包（.tar.gz / .zip），解锁高精度真实 .co Cycle 仿真。'}
                  </div>
                </div>
              </button>

              <button
                type="button"
                data-testid="guard-mode-fast-analytic"
                onClick={() => {
                  const base = pendingRunReq ?? simConfig;
                  const fastReq = applyBinarySimMode(base, 'fast');
                  setSimConfig(fastReq);
                  setNoImageGuardOpen(false);
                  setActiveTab('simulator');
                  runSimulation(fastReq);
                }}
                className="text-left p-3.5 border border-slate-200 rounded-md hover:border-slate-400 hover:bg-slate-50 transition-colors flex items-start gap-3"
              >
                <Zap className="w-4 h-4 text-slate-700 shrink-0 mt-0.5" />
                <div>
                  <div className="text-xs font-semibold text-slate-900">
                    {'切换至 Fast 启发式估算模式并运行'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    {'以秒级启发式/数值模型估算端到端吞吐与延迟趋势，不依赖任何镜像或 .co 文件。'}
                  </div>
                </div>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Missing Operators Guard Modal */}
      {missingOpsGuardOpen && preflightReport && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
          role="dialog"
          aria-modal="true"
          data-testid="missing-ops-guard-modal"
        >
          <div className="bg-white border border-slate-200 rounded-lg max-w-lg w-full p-5 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    {`当前镜像存在 ${preflightReport.missing_ops.length} 个缺失 .co 算子`}
                  </h2>
                  <p className="text-xs text-slate-600 mt-1">
                    {'请确认是否允许缺失算子使用回退估算继续仿真，或先在 L4 页内使用二次提取功能补齐缺失的 .co 二进制。'}
                  </p>
                </div>
              </div>
              <button
                type="button"
                aria-label={'关闭'}
                onClick={() => setMissingOpsGuardOpen(false)}
                className="p-1 text-slate-400 hover:text-slate-700 rounded"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="max-h-40 overflow-y-auto border border-slate-200 rounded-md divide-y divide-slate-100">
              {preflightReport.missing_ops.map((op) => (
                <div
                  key={`${op.op_name}-${op.role}`}
                  className="px-3 py-2 flex items-center justify-between gap-2 text-xs"
                >
                  <span className="font-mono font-medium text-slate-900">{op.op_name}</span>
                  <span className="text-[11px] text-slate-500 font-mono">
                    {op.role} · {op.dtype} ·{' '}
                    {op.reason === 'index_only_no_packed_co' ? '仅索引无 .co' : '缺失'}
                  </span>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2 pt-2 border-t border-slate-100">
              <button
                type="button"
                data-testid="guard-open-tier2-btn"
                onClick={() => {
                  setMissingOpsGuardOpen(false);
                  setActiveTab('simulator');
                  setExpandTier2Signal((n) => n + 1);
                }}
                className="px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
              >
                {'前往 L4 二次提取补齐'}
              </button>
              <button
                type="button"
                data-testid="guard-allow-missing-btn"
                onClick={() => {
                  const req = pendingRunReq ?? simConfig;
                  const unlockedReq: SimulationRequest = { ...req, allow_unlocked: true };
                  setAllowMissingOpsConfirmed(true);
                  setSimConfig((prev) => ({ ...prev, allow_unlocked: true }));
                  setMissingOpsGuardOpen(false);
                  setActiveTab('simulator');
                  runSimulation(unlockedReq);
                }}
                className="px-3.5 py-2 text-xs font-medium text-amber-900 bg-amber-50 hover:bg-amber-100 border border-amber-300 rounded-md whitespace-nowrap"
              >
                {'确认允许缺失并继续仿真'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
