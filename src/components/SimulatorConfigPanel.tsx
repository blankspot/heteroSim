import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  Info,
  Lock,
  Plus,
  RotateCcw,
  Wrench,
} from 'lucide-react';
import type {
  CatalogResponse,
  CustomProfileOverrides,
  ImageCatalogSummary,
  ImagePreflightReport,
  JobProgress,
  KvDtypeOption,
  LockstepScopeOption,
  PrecisionOption,
  ProfileEntry,
  SimulationRequest,
  SloTargets,
  WorkloadBucket,
  WorkloadDist,
  WorkloadMode,
} from '../types';
import type { BinarySimMode } from '../App';
import { ParamHelp } from './ParamHelp';
import { parseConcurrencies } from '../utils/simFormat';
import {
  hasBlockingErrors,
  type ConfigLayerTab,
  type ValidationIssue,
} from '../utils/simValidation';
import {
  buildIoConfigForGpu,
  getGpuPresetSpec,
  GPU_MICROARCH_PRESETS,
  INDUSTRY_WORKLOAD_BUCKETS,
} from '../utils/hwPresets';
import {
  isIndustryBucket,
  ISL_MAX,
  ISL_MIN,
  MAX_WORKLOAD_BUCKETS,
  OSL_MAX,
  OSL_MIN,
  parseCustomBucketInput,
  resolveWorkloadBucket,
  syncPrimaryIslOsl,
} from '../utils/workloadBuckets';
import { resolveEffectiveLockstepGpus } from '../utils/lockstepTimeline';
import {
  deriveModelLayerProfile,
  parseLockstepLayersSpec,
  resolveGlobalClusterGpus,
} from '../utils/lockstepLayers';
import { L1MicroarchConfigSection } from './L1MicroarchConfigSection';
import { L4ImageImportSection } from './L4ImageImportSection';

export const DEFAULT_CUSTOM_PROFILE: CustomProfileOverrides = {
  base_framework: 'sglang',
  display_name: 'Custom SGLang Environment',
  scheduler_policy: 'prefill_prioritized_chunked',
  chunked_prefill_size: 8192,
  max_running_requests: 1280,
  hip_graph_mode: 'full_decode_only',
  kv_block_size: 1,
  gpu_mem_utilization: 0.85,
  kv_high_watermark: 0.96,
  overlap_scheduler: true,
  activation_headroom_gb: 14.0,
  eplb_enabled: false,
  eplb_num_redundant_experts: 0,
  spec_algorithm: 'nextn',
  mori_overlap_mode: 'serial',
  host_prep_base_us: 320,
  host_hip_graph_us_per_kernel: 0.35,
};

export function profileEntryToCustomOverrides(entry?: ProfileEntry): CustomProfileOverrides {
  if (!entry) return { ...DEFAULT_CUSTOM_PROFILE };
  const r = entry.raw ?? {};
  const fw = entry.framework === 'vllm' ? 'vllm' : 'sglang';
  return {
    base_framework: fw,
    display_name: `Custom (from ${entry.profile_id})`,
    scheduler_policy: String(r.scheduler_policy ?? entry.scheduler_policy ?? DEFAULT_CUSTOM_PROFILE.scheduler_policy),
    chunked_prefill_size: Number(r.chunked_prefill_size ?? entry.chunked_prefill_size ?? 8192),
    max_running_requests: Number(r.max_running_requests ?? entry.max_running_requests ?? 1280),
    hip_graph_mode: String(r.hip_graph_mode ?? entry.hip_graph_mode ?? 'full_decode_only'),
    kv_block_size: Number(r.kv_block_size ?? entry.kv_block_size ?? (fw === 'vllm' ? 16 : 1)),
    gpu_mem_utilization: Number(r.gpu_mem_utilization ?? entry.gpu_mem_utilization ?? 0.85),
    kv_high_watermark: Number(r.kv_high_watermark ?? 0.96),
    overlap_scheduler: r.overlap_scheduler !== false,
    activation_headroom_gb: Number(r.activation_headroom_gb ?? 14.0),
    eplb_enabled: Boolean(r.eplb_enabled),
    eplb_num_redundant_experts: Number(r.eplb_num_redundant_experts ?? 0),
    spec_algorithm: String(r.spec_algorithm ?? entry.spec_algorithm ?? 'nextn'),
    mori_overlap_mode: String(r.mori_overlap_mode ?? 'serial'),
    host_prep_base_us: Number(r.host_prep_base_us ?? 320),
    host_hip_graph_us_per_kernel: Number(r.host_hip_graph_us_per_kernel ?? 0.35),
  };
}

const SUBMENU_TABS: Array<{ id: ConfigLayerTab; short: string; label: string; labelZh: string }> = [
  { id: 'l4', short: 'L4', label: 'Serving & Global', labelZh: '推理服务与全局' },
  { id: 'l3', short: 'L3', label: 'Framework', labelZh: '框架图' },
  { id: 'l2', short: 'L2', label: 'Kernel & Comm', labelZh: '算子与通信' },
  { id: 'l1', short: 'L1', label: 'Microarch', labelZh: '微架构' },
];

function safeParseInt(raw: string, fallback: number): number {
  const v = Number.parseInt(raw, 10);
  return Number.isFinite(v) ? v : fallback;
}

function safeParseFloat(raw: string, fallback: number): number {
  const v = Number.parseFloat(raw);
  return Number.isFinite(v) ? v : fallback;
}

function parseQpsList(raw: string): number[] {
  const nums = raw
    .split(/[,\s]+/)
    .map((s) => Number.parseFloat(s.trim()))
    .filter((n) => Number.isFinite(n) && n > 0 && n <= 1000);
  return Array.from(new Set(nums.map((n) => Math.round(n * 1000) / 1000))).sort((a, b) => a - b);
}

interface SimulatorConfigPanelProps {
  catalog: CatalogResponse;
  config: SimulationRequest;
  binaryMode: BinarySimMode;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  issues: ValidationIssue[];
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  preflightReport?: ImagePreflightReport | null;
  preflightLoading?: boolean;
  allowMissingOpsConfirmed?: boolean;
  expandTier2Signal?: number;
  focusImageImportSignal?: number;
  onToggleAllowMissingOps?: (allowed: boolean) => void;
  onRefreshPreflight?: () => void;
  onSwitchBinaryMode?: (mode: BinarySimMode) => void;
  onConfigChange: (next: SimulationRequest) => void;
  onResetDefaults: () => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
}

export const SimulatorConfigPanel: React.FC<SimulatorConfigPanelProps> = ({
  catalog,
  config,
  binaryMode,
  profileDefaults,
  issues,
  loading,
  preflightReport = null,
  preflightLoading = false,
  allowMissingOpsConfirmed = false,
  expandTier2Signal = 0,
  focusImageImportSignal = 0,
  onToggleAllowMissingOps,
  onRefreshPreflight,
  onSwitchBinaryMode,
  onConfigChange,
  onResetDefaults,
  onRun,
}) => {
  const [activeLayer, setActiveLayer] = useState<ConfigLayerTab>('l4');
  const [imageCatalogs, setImageCatalogs] = useState<ImageCatalogSummary[]>([]);
  const [imageCatalogNonce, setImageCatalogNonce] = useState(0);
  const [concText, setConcText] = useState(config.concurrencies.join(', '));
  const [qpsText, setQpsText] = useState(
    (config.qps_points && config.qps_points.length > 0 ? config.qps_points : [config.qps]).join(', ')
  );

  useEffect(() => {
    if (expandTier2Signal > 0 || focusImageImportSignal > 0) {
      setActiveLayer('l4');
    }
  }, [expandTier2Signal, focusImageImportSignal]);

  useEffect(() => {
    let active = true;
    fetch('/api/image-catalogs')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (active && d && Array.isArray(d.catalogs)) {
          setImageCatalogs(d.catalogs);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [activeLayer, config.image_catalog_id, imageCatalogNonce]);

  const concKey = config.concurrencies.join(', ');
  useEffect(() => {
    setConcText((prev) => {
      const parsedPrev = parseConcurrencies(prev).join(', ');
      return parsedPrev === concKey ? prev : concKey;
    });
  }, [concKey]);

  const qpsKey = (config.qps_points && config.qps_points.length > 0 ? config.qps_points : [config.qps]).join(', ');
  useEffect(() => {
    setQpsText((prev) => {
      const parsedPrev = parseQpsList(prev).join(', ');
      return parsedPrev === qpsKey ? prev : qpsKey;
    });
  }, [qpsKey]);

  const blocking = hasBlockingErrors(issues);
  const errorCount = issues.filter((i) => i.severity === 'error').length;
  const warnCount = issues.filter((i) => i.severity === 'warning').length;

  const customProfile = config.custom_profile ?? DEFAULT_CUSTOM_PROFILE;
  const simTuning = {
    moe_routing_model: config.sim_tuning?.moe_routing_model ?? 'zipf_eplb',
    moe_zipf_alpha: config.sim_tuning?.moe_zipf_alpha ?? 0.45,
    skew_prefill_mean: config.sim_tuning?.skew_prefill_mean ?? 1.15,
    skew_decode_mean: config.sim_tuning?.skew_decode_mean ?? 1.25,
    skew_decode_std: config.sim_tuning?.skew_decode_std ?? 0.15,
    eplb_skew_reduction_factor: config.sim_tuning?.eplb_skew_reduction_factor ?? 0.45,
    schedule_conservativeness: config.sim_tuning?.schedule_conservativeness ?? 1.0,
    init_new_token_ratio: config.sim_tuning?.init_new_token_ratio ?? 0.70,
    l2_warm_residency_bonus: config.sim_tuning?.l2_warm_residency_bonus ?? 0.10,
    multi_stream_overlap_factor: config.sim_tuning?.multi_stream_overlap_factor ?? 0.65,
    lockstep_skew_factor: config.sim_tuning?.lockstep_skew_factor ?? 0,
    isa_eta_scale: config.sim_tuning?.isa_eta_scale ?? 1.0,
  };
  const updateSimTuning = (patch: Partial<NonNullable<SimulationRequest['sim_tuning']>>) => {
    onConfigChange({
      ...config,
      sim_tuning: { ...(config.sim_tuning ?? {}), ...patch },
    });
  };

  const updateCustomProfile = (patch: Partial<CustomProfileOverrides>) => {
    onConfigChange({
      ...config,
      input_source: 'custom',
      custom_profile: { ...customProfile, ...patch },
    });
  };

  const switchInputSource = (source: 'public' | 'custom') => {
    if (source === 'custom') {
      const currentProf = catalog.profiles.find((p) => p.profile_id === config.profile);
      onConfigChange({
        ...config,
        input_source: 'custom',
        custom_profile: config.custom_profile ?? profileEntryToCustomOverrides(currentProf),
      });
    } else {
      onConfigChange({
        ...config,
        input_source: 'public',
      });
    }
  };

  const handleProfileChange = (profileId: string) => {
    const defaults = profileDefaults[profileId] ?? {};
    const targetGpu = defaults.gpu ?? config.gpu;
    const gpuPreset = getGpuPresetSpec(targetGpu);
    onConfigChange({
      ...config,
      ...defaults,
      input_source: 'public',
      profile: profileId,
      gpu: gpuPreset.native_simulator_gpu,
      gpu_arch_mode: 'preset',
      gpu_preset_id: gpuPreset.id,
      custom_gpu: { ...gpuPreset.spec },
      io_fabric: buildIoConfigForGpu(gpuPreset.id),
    });
  };

  const [showCustomBucketForm, setShowCustomBucketForm] = useState(false);
  const [customBucketIslText, setCustomBucketIslText] = useState('');
  const [customBucketOslText, setCustomBucketOslText] = useState('');
  const [customBucketError, setCustomBucketError] = useState<string | null>(null);

  const [l4IslText, setL4IslText] = useState(String(config.isl));
  const [l4OslText, setL4OslText] = useState(String(config.osl));
  useEffect(() => {
    setL4IslText((prev) => (Number.parseInt(prev, 10) === config.isl ? prev : String(config.isl)));
  }, [config.isl]);
  useEffect(() => {
    setL4OslText((prev) => (Number.parseInt(prev, 10) === config.osl ? prev : String(config.osl)));
  }, [config.osl]);

  const activeBuckets: WorkloadBucket[] =
    config.workload_buckets && config.workload_buckets.length > 0
      ? config.workload_buckets
      : [resolveWorkloadBucket(config.isl, config.osl)];

  const toggleIndustryBucket = (bucket: WorkloadBucket) => {
    const exists = activeBuckets.some(
      (b) => b.id === bucket.id && b.isl === bucket.isl && b.osl === bucket.osl
    );
    let next: WorkloadBucket[];
    if (exists) {
      if (activeBuckets.length <= 1) return; // keep at least 1 bucket
      next = activeBuckets.filter(
        (b) => !(b.id === bucket.id && b.isl === bucket.isl && b.osl === bucket.osl)
      );
    } else {
      next = [...activeBuckets, { ...bucket }].slice(0, MAX_WORKLOAD_BUCKETS);
    }
    onConfigChange({
      ...config,
      workload_buckets: next,
      isl: next[0].isl,
      osl: next[0].osl,
    });
  };

  const addCustomBucket = () => {
    const parsed = parseCustomBucketInput(customBucketIslText, customBucketOslText, activeBuckets);
    if (!parsed.ok || !parsed.bucket) {
      setCustomBucketError(parsed.error ?? 'Invalid ISL/OSL values.');
      return;
    }
    const next = [...activeBuckets, parsed.bucket];
    onConfigChange({
      ...config,
      workload_buckets: next,
      isl: next[0].isl,
      osl: next[0].osl,
    });
    setCustomBucketIslText('');
    setCustomBucketOslText('');
    setCustomBucketError(null);
    setShowCustomBucketForm(false);
  };

  const removeCustomBucket = (id: string) => {
    if (activeBuckets.length <= 1) return;
    const next = activeBuckets.filter((b) => b.id !== id);
    onConfigChange({
      ...config,
      workload_buckets: next,
      isl: next[0].isl,
      osl: next[0].osl,
    });
  };

  const slo: SloTargets = config.slo_targets ?? {
    enabled: false,
    ttft_p99_ms: 2000,
    itl_mean_ms: 50,
    min_interactivity: 20,
  };

  const updateSlo = (patch: Partial<SloTargets>) => {
    onConfigChange({
      ...config,
      slo_targets: { ...slo, ...patch },
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (blocking || loading) return;
    onRun({
      ...config,
      accel_tier: config.accel_tier ?? 'zero_loss',
      sglang_src: config.sglang_src ?? '',
      persistent_cache_enabled: config.persistent_cache_enabled !== false,
    });
  };

  const issueCountForTab = (tab: ConfigLayerTab) =>
    issues.filter(
      (i) =>
        (tab === 'l4' ? i.layer === 'l4' || i.layer === 'overall' : i.layer === tab) &&
        i.severity !== 'info'
    ).length;

  const selectedProfileObj = catalog.profiles.find((p) => p.profile_id === config.profile);

  return (
    <form
      onSubmit={handleSubmit}
      className="bg-white border border-slate-200 rounded-lg flex flex-col overflow-hidden"
    >
      {/* Panel Header */}
      <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2 flex-wrap">
            <span>{'4 层参数配置控制台 (L4–L1)'}</span>
            {loading && (
              <span className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-700">
                <Lock className="w-3 h-3" />
                {'已锁定'}
              </span>
            )}
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {binaryMode === 'cycle'
              ? 'Cycle 模式 · 基于镜像提取真实 .co 的高精度仿真参数'
              : 'Fast 模式 · 启发式与数值估算参数'}
          </p>
        </div>
        <button
          type="button"
          disabled={loading}
          onClick={onResetDefaults}
          title={'重置全部 4 层参数为默认值'}
          className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 disabled:opacity-40 disabled:cursor-not-allowed rounded-md whitespace-nowrap"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          {'重置'}
        </button>
      </div>

      {/* 4-Layer Submenu Navigation (L4 Merged with Global -> L3 -> L2 -> L1) */}
      <div
        role="tablist"
        aria-label={'仿真配置分层'}
        className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 grid grid-cols-4 gap-1"
      >
        {SUBMENU_TABS.map((tab) => {
          const active = activeLayer === tab.id;
          const tabAlerts = issueCountForTab(tab.id);
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveLayer(tab.id)}
              className={`px-2 py-2 rounded-md text-xs font-medium transition-colors flex flex-col items-center justify-center gap-0.5 whitespace-nowrap ${
                active
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:bg-white hover:text-slate-900'
              }`}
            >
              <span className="font-mono text-[10px] opacity-80">
                {tab.short}
                {tabAlerts > 0 ? ` (${tabAlerts})` : ''}
              </span>
              <span>{tab.labelZh}</span>
            </button>
          );
        })}
      </div>

      {/* Layer Form Body — Native Fieldset Lock During Simulation */}
      <fieldset
        disabled={loading}
        data-testid="config-form-fieldset"
        className={`p-5 space-y-4 min-w-0 border-0 ${loading ? 'opacity-65' : ''}`}
      >
        {/* ======================== TAB 1: L4 UNIFIED (IMAGE + GLOBAL + SERVING) ======================== */}
        {activeLayer === 'l4' && (
          <div className="space-y-5">
            {/* Offline Docker Image Import & Missing-Op Guard + Inline Tier-2 Extraction */}
            <L4ImageImportSection
              config={config}
              imageCatalogs={imageCatalogs}
              activeCatalogId={config.image_catalog_id ?? ''}
              targetArch={config.gpu}
              binaryMode={binaryMode}
              disabled={loading}
              preflightReport={preflightReport}
              preflightLoading={preflightLoading}
              allowMissingOpsConfirmed={allowMissingOpsConfirmed}
              expandTier2Signal={expandTier2Signal}
              focusSignal={focusImageImportSignal}
              onSelectCatalog={(catalogId) =>
                onConfigChange({ ...config, image_catalog_id: catalogId })
              }
              onRefreshCatalogs={() => setImageCatalogNonce((n) => n + 1)}
              onRefreshPreflight={() => onRefreshPreflight?.()}
              onToggleAllowMissingOps={(allowed) => onToggleAllowMissingOps?.(allowed)}
              onSwitchToFast={() => onSwitchBinaryMode?.('fast')}
            />

            {/* Global System, Benchmark Profile & Model */}
            <div className="space-y-4">
            {/* Input Source Switch: Public Profile vs Custom Environment */}
            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                {'仿真输入来源'}
              </span>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                <button
                  type="button"
                  onClick={() => switchInputSource('public')}
                  className={`py-1.5 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    config.input_source === 'public'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {'公开基准配置'}
                </button>
                <button
                  type="button"
                  onClick={() => switchInputSource('custom')}
                  className={`py-1.5 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    config.input_source === 'custom'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {'自定义环境'}
                </button>
              </div>
            </div>

            {config.input_source === 'public' ? (
              <div>
                <label
                  htmlFor="sim-profile"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  {'公开基准配置文件'}
                </label>
                <select
                  id="sim-profile"
                  value={config.profile}
                  onChange={(e) => handleProfileChange(e.target.value)}
                  className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
                >
                  {catalog.profiles.map((p) => (
                    <option key={p.profile_id} value={p.profile_id}>
                      {p.profile_id} ({p.framework})
                    </option>
                  ))}
                </select>
                {selectedProfileObj?.provenance?.hardware && (
                  <p className="text-[11px] text-slate-500 mt-1">
                    {'来源：'}
                    {selectedProfileObj.provenance.framework} ·{' '}
                    {selectedProfileObj.provenance.hardware}
                  </p>
                )}
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="sim-custom-fw"
                    className="block text-xs font-medium text-slate-700 mb-1"
                  >
                    {'基础推理框架'}
                  </label>
                  <select
                    id="sim-custom-fw"
                    value={customProfile.base_framework}
                    onChange={(e) =>
                      updateCustomProfile({
                        base_framework: e.target.value === 'vllm' ? 'vllm' : 'sglang',
                      })
                    }
                    className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                  >
                    <option value="sglang">SGLang</option>
                    <option value="vllm">vLLM</option>
                  </select>
                </div>
                <div>
                  <label
                    htmlFor="sim-custom-name"
                    className="block text-xs font-medium text-slate-700 mb-1"
                  >
                    {'自定义环境名称'}
                  </label>
                  <input
                    id="sim-custom-name"
                    type="text"
                    value={customProfile.display_name ?? ''}
                    onChange={(e) => updateCustomProfile({ display_name: e.target.value })}
                    placeholder="例如：8x MI355X 集群"
                    className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                  />
                </div>
              </div>
            )}

            {/* Model & GPU */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="sim-model" className="block text-xs font-medium text-slate-700 mb-1">
                  {'目标模型'}
                </label>
                <select
                  id="sim-model"
                  value={config.model}
                  onChange={(e) => onConfigChange({ ...config, model: e.target.value })}
                  className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  {catalog.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.total_params_b}B)
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <div className="flex items-center justify-between mb-1">
                  <label htmlFor="sim-gpu" className="block text-xs font-medium text-slate-700">
                    {'目标 GPU'}
                  </label>
                  <button
                    type="button"
                    onClick={() => setActiveLayer('l1')}
                    className="text-[11px] font-medium text-slate-600 hover:text-slate-900 underline"
                  >
                    {config.gpu_arch_mode === 'custom'
                      ? '编辑自定义 GPU →'
                      : '微架构与互联 →'}
                  </button>
                </div>
                <select
                  id="sim-gpu"
                  value={config.gpu_arch_mode === 'custom' ? '__custom__' : (config.gpu_preset_id || config.gpu)}
                  onChange={(e) => {
                    if (e.target.value === '__custom__') {
                      setActiveLayer('l1');
                      return;
                    }
                    const p = getGpuPresetSpec(e.target.value);
                    onConfigChange({
                      ...config,
                      gpu: p.native_simulator_gpu,
                      gpu_arch_mode: 'preset',
                      gpu_preset_id: p.id,
                      custom_gpu: { ...p.spec },
                      io_fabric: buildIoConfigForGpu(p.id),
                    });
                  }}
                  className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  {GPU_MICROARCH_PRESETS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.spec.name} ({p.spec.hbm_gb}GB)
                    </option>
                  ))}
                  {config.gpu_arch_mode === 'custom' && (
                    <option value="__custom__">
                      {'自定义：'} {config.custom_gpu?.name || 'Custom GPU'} ({config.custom_gpu?.hbm_gb ?? 192}GB)
                    </option>
                  )}
                </select>
              </div>
            </div>

            {/* Parallelism, Weight Precision, KV Cache Dtype */}
            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label htmlFor="sim-parallel" className="block text-xs font-medium text-slate-700 mb-1">
                  {'并行切分'}
                </label>
                <select
                  id="sim-parallel"
                  value={config.parallel}
                  onChange={(e) => onConfigChange({ ...config, parallel: e.target.value })}
                  className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  {catalog.parallels.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="sim-precision" className="block text-xs font-medium text-slate-700 mb-1">
                  {'权重精度'}
                </label>
                <select
                  id="sim-precision"
                  value={config.precision}
                  onChange={(e) =>
                    onConfigChange({ ...config, precision: e.target.value as PrecisionOption })
                  }
                  className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="auto">{'auto (随模型/配置)'}</option>
                  <option value="fp8">fp8</option>
                  <option value="fp4">fp4</option>
                  <option value="mxfp4">mxfp4</option>
                  <option value="int4">int4</option>
                  <option value="bf16">bf16</option>
                  <option value="fp16">fp16</option>
                </select>
              </div>
              <div>
                <label htmlFor="sim-kv-dtype" className="block text-xs font-medium text-slate-700 mb-1">
                  {'KV 缓存精度'}
                </label>
                <select
                  id="sim-kv-dtype"
                  value={config.kv_dtype}
                  onChange={(e) =>
                    onConfigChange({ ...config, kv_dtype: e.target.value as KvDtypeOption })
                  }
                  className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="auto">auto</option>
                  <option value="fp8">fp8</option>
                  <option value="bf16">bf16</option>
                  <option value="fp16">fp16</option>
                </select>
              </div>
            </div>

            {/* Industry Multi-Dimensional Sweep Matrix ((ISL, OSL) Buckets + SLO Goodput) */}
            <div className="pt-3 border-t border-slate-100 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-700">
                  {'多维业务负载桶（ISL / OSL 长度组合）'}
                </span>
                <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                  {activeBuckets.length} {'个桶'} ×{' '}
                  {config.workload_mode === 'closed-loop'
                    ? `${config.concurrencies.length} ${'并发点'}`
                    : `${(config.qps_points ?? [config.qps]).length} QPS`}
                </span>
              </div>
              <div className="grid grid-cols-1 gap-1.5">
                {INDUSTRY_WORKLOAD_BUCKETS.map((b) => {
                  const selected = activeBuckets.some(
                    (x) => x.id === b.id && x.isl === b.isl && x.osl === b.osl
                  );
                  return (
                    <label
                      key={b.id}
                      className={`px-2.5 py-1.5 border rounded-md flex items-center justify-between text-xs cursor-pointer transition-colors ${
                        selected
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <input
                          type="checkbox"
                          checked={selected}
                          onChange={() => toggleIndustryBucket(b)}
                          className="rounded border-slate-300"
                        />
                        <span className="truncate font-medium">{b.label}</span>
                      </span>
                      <span
                        className={`font-mono text-[11px] tabular-nums shrink-0 ${
                          selected ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        {b.isl}/{b.osl}
                      </span>
                    </label>
                  );
                })}
              </div>

              {/* Active Custom (ISL, OSL) Buckets */}
              {activeBuckets
                .filter((b) => !isIndustryBucket(b))
                .map((b) => (
                  <div
                    key={b.id}
                    className="px-2.5 py-1.5 bg-slate-900 text-white border border-slate-900 rounded-md flex items-center justify-between gap-2 text-xs"
                  >
                    <span className="truncate font-medium">{b.label}</span>
                    <div className="flex items-center gap-2 shrink-0">
                      <span className="font-mono text-[11px] text-slate-300 tabular-nums">
                        {b.isl}/{b.osl}
                      </span>
                      {activeBuckets.length > 1 && (
                        <button
                          type="button"
                          onClick={() => removeCustomBucket(b.id)}
                          className="text-[11px] text-rose-300 hover:text-white underline"
                        >
                          {'移除'}
                        </button>
                      )}
                    </div>
                  </div>
                ))}

              {/* Optional Custom (ISL, OSL) Bucket Adder (collapsed by default once presets are checked) */}
              {!showCustomBucketForm ? (
                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <span className="text-[11px] text-slate-500">
                    {'已勾选上方负载桶，可直接运行。'}
                  </span>
                  <button
                    type="button"
                    disabled={activeBuckets.length >= MAX_WORKLOAD_BUCKETS}
                    onClick={() => {
                      setCustomBucketError(null);
                      setShowCustomBucketForm(true);
                    }}
                    className="h-7 px-2 inline-flex items-center gap-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-40 border border-slate-300 rounded-md whitespace-nowrap"
                  >
                    <Plus className="w-3 h-3" />
                    {'添加自定义 ISL/OSL'}
                  </button>
                </div>
              ) : (
                <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md space-y-2">
                  <div className="flex items-end gap-1.5">
                    <div className="flex-1">
                      <label htmlFor="sys-add-isl" className="block text-[10px] text-slate-500 mb-0.5">
                        {`自定义输入长度 ISL (${ISL_MIN}–${ISL_MAX.toLocaleString()})`}
                      </label>
                      <input
                        id="sys-add-isl"
                        type="number"
                        min={ISL_MIN}
                        max={ISL_MAX}
                        step={1}
                        placeholder="e.g. 4096"
                        value={customBucketIslText}
                        onChange={(e) => {
                          setCustomBucketIslText(e.target.value);
                          if (customBucketError) setCustomBucketError(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            addCustomBucket();
                          }
                        }}
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                      />
                    </div>
                    <div className="flex-1">
                      <label htmlFor="sys-add-osl" className="block text-[10px] text-slate-500 mb-0.5">
                        {`自定义输出长度 OSL (${OSL_MIN}–${OSL_MAX.toLocaleString()})`}
                      </label>
                      <input
                        id="sys-add-osl"
                        type="number"
                        min={OSL_MIN}
                        max={OSL_MAX}
                        step={1}
                        placeholder="e.g. 1024"
                        value={customBucketOslText}
                        onChange={(e) => {
                          setCustomBucketOslText(e.target.value);
                          if (customBucketError) setCustomBucketError(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            addCustomBucket();
                          }
                        }}
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                      />
                    </div>
                    <button
                      type="button"
                      onClick={addCustomBucket}
                      disabled={activeBuckets.length >= MAX_WORKLOAD_BUCKETS}
                      className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-40 rounded-md whitespace-nowrap"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      {'添加'}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setShowCustomBucketForm(false);
                        setCustomBucketError(null);
                      }}
                      className="h-8 px-2 text-xs font-medium text-slate-600 hover:text-slate-900 bg-white border border-slate-300 rounded-md whitespace-nowrap"
                    >
                      {'取消'}
                    </button>
                  </div>
                  {customBucketError && (
                    <div className="text-[11px] text-rose-700">{customBucketError}</div>
                  )}
                </div>
              )}

              {/* Production SLO Targets */}
              <div className="pt-2 border-t border-slate-100 space-y-2">
                <label className="flex items-center justify-between text-xs font-medium text-slate-700 cursor-pointer">
                  <span>{'评估线上 SLO 达标边界 (Goodput)'}</span>
                  <input
                    type="checkbox"
                    checked={slo.enabled}
                    onChange={(e) => updateSlo({ enabled: e.target.checked })}
                    className="rounded border-slate-300"
                  />
                </label>
                {slo.enabled && (
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <label htmlFor="slo-ttft" className="block text-[10px] text-slate-500 mb-0.5">
                        TTFT P99 ≤ (ms)
                      </label>
                      <input
                        id="slo-ttft"
                        type="number"
                        step={100}
                        value={slo.ttft_p99_ms}
                        onChange={(e) => updateSlo({ ttft_p99_ms: safeParseFloat(e.target.value, 2000) })}
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor="slo-itl" className="block text-[10px] text-slate-500 mb-0.5">
                        ITL Mean ≤ (ms)
                      </label>
                      <input
                        id="slo-itl"
                        type="number"
                        step={5}
                        value={slo.itl_mean_ms}
                        onChange={(e) => updateSlo({ itl_mean_ms: safeParseFloat(e.target.value, 50) })}
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor="slo-inter" className="block text-[10px] text-slate-500 mb-0.5">
                        Inter ≥ (tok/s/u)
                      </label>
                      <input
                        id="slo-inter"
                        type="number"
                        step={5}
                        value={slo.min_interactivity}
                        onChange={(e) => updateSlo({ min_interactivity: safeParseFloat(e.target.value, 20) })}
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                      />
                    </div>
                  </div>
                )}
              </div>
            </div>
            </div>
          </div>
        )}

        {/* ======================== TAB 2: L3 FRAMEWORK GRAPH ======================== */}
        {activeLayer === 'l3' && (
          <div className="space-y-4">
            <div className="pb-2 border-b border-slate-100">
              <div className="text-xs font-semibold text-slate-900">
                {'L3 框架计算图参数'}
              </div>
              <div className="text-[11px] text-slate-500">
                {'调度策略、HBM 显存预留、HIP-Graph 捕获模式以及启动命令/AST 解析配置。'}
              </div>
            </div>

            {config.input_source === 'public' && (
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md flex items-center justify-between gap-3">
                <span className="text-xs text-slate-600">
                  {'当前锁定公开基准配置'}{' '}
                  <code className="font-mono text-slate-900">{config.profile}</code>
                  {'。修改下方任意运行时参数将自动派生为自定义环境模式。'}
                </span>
                <button
                  type="button"
                  onClick={() => switchInputSource('custom')}
                  className="px-2.5 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap shrink-0"
                >
                  {'解锁自定义编辑'}
                </button>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="l3-sched" className="block text-xs font-medium text-slate-700 mb-1">
                  {'调度策略 (Scheduler Policy)'}
                </label>
                <select
                  id="l3-sched"
                  value={customProfile.scheduler_policy}
                  onChange={(e) => updateCustomProfile({ scheduler_policy: e.target.value })}
                  className="w-full h-9 px-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="prefill_prioritized_chunked">prefill_prioritized_chunked</option>
                  <option value="unified_chunked">unified_chunked</option>
                  <option value="fcfs_chunked">fcfs_chunked</option>
                  <option value="decode_prioritized">decode_prioritized</option>
                  <option value="lpm">lpm (longest prefix match)</option>
                </select>
              </div>
              <div>
                <label htmlFor="l3-hipgraph" className="block text-xs font-medium text-slate-700 mb-1">
                  {'HIP Graph 捕获模式'}
                </label>
                <select
                  id="l3-hipgraph"
                  value={customProfile.hip_graph_mode}
                  onChange={(e) => updateCustomProfile({ hip_graph_mode: e.target.value })}
                  className="w-full h-9 px-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="full_decode_only">full_decode_only</option>
                  <option value="full_and_piecewise">full_and_piecewise</option>
                  <option value="piecewise">piecewise</option>
                  <option value="eager">eager (关闭 Graph)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label htmlFor="l3-chunk" className="block text-xs font-medium text-slate-700 mb-1">
                  {'分块 Prefill (tokens)'}
                </label>
                <input
                  id="l3-chunk"
                  type="number"
                  min={256}
                  max={131072}
                  step={256}
                  value={customProfile.chunked_prefill_size}
                  onChange={(e) =>
                    updateCustomProfile({
                      chunked_prefill_size: safeParseInt(e.target.value, 8192),
                    })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l3-maxreq" className="block text-xs font-medium text-slate-700 mb-1">
                  {'最大并发请求数'}
                </label>
                <input
                  id="l3-maxreq"
                  type="number"
                  min={1}
                  max={16384}
                  value={customProfile.max_running_requests}
                  onChange={(e) =>
                    updateCustomProfile({
                      max_running_requests: safeParseInt(e.target.value, 1280),
                    })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l3-kvblk" className="block text-xs font-medium text-slate-700 mb-1">
                  {'KV 块大小'}
                </label>
                <input
                  id="l3-kvblk"
                  type="number"
                  min={1}
                  max={256}
                  value={customProfile.kv_block_size}
                  onChange={(e) =>
                    updateCustomProfile({ kv_block_size: safeParseInt(e.target.value, 1) })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label htmlFor="l3-memutil" className="block text-xs font-medium text-slate-700 mb-1">
                  {'显存利用率上限'}
                </label>
                <input
                  id="l3-memutil"
                  type="number"
                  min={0.2}
                  max={0.98}
                  step={0.01}
                  value={customProfile.gpu_mem_utilization}
                  onChange={(e) =>
                    updateCustomProfile({
                      gpu_mem_utilization: safeParseFloat(e.target.value, 0.85),
                    })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l3-kvhwm" className="block text-xs font-medium text-slate-700 mb-1">
                  {'KV 高水位阈值'}
                </label>
                <input
                  id="l3-kvhwm"
                  type="number"
                  min={0.5}
                  max={0.995}
                  step={0.01}
                  value={customProfile.kv_high_watermark}
                  onChange={(e) =>
                    updateCustomProfile({
                      kv_high_watermark: safeParseFloat(e.target.value, 0.96),
                    })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l3-actgb" className="block text-xs font-medium text-slate-700 mb-1">
                  {'激活预留显存 (GB)'}
                </label>
                <input
                  id="l3-actgb"
                  type="number"
                  min={1}
                  max={64}
                  step={0.5}
                  value={customProfile.activation_headroom_gb}
                  onChange={(e) =>
                    updateCustomProfile({
                      activation_headroom_gb: safeParseFloat(e.target.value, 14),
                    })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={customProfile.overlap_scheduler}
                  onChange={(e) => updateCustomProfile({ overlap_scheduler: e.target.checked })}
                  className="rounded border-slate-300"
                />
                {'启用主机调度重叠 (Overlap Scheduler)'}
              </label>
              <div className="flex items-center gap-2.5 flex-wrap">
                <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={customProfile.eplb_enabled}
                    onChange={(e) =>
                      updateCustomProfile({
                        eplb_enabled: e.target.checked,
                        eplb_num_redundant_experts:
                          e.target.checked && customProfile.eplb_num_redundant_experts === 0
                            ? 32
                            : customProfile.eplb_num_redundant_experts,
                      })
                    }
                    className="rounded border-slate-300"
                  />
                  {'启用 EPLB 冗余专家'}
                </label>
                {customProfile.eplb_enabled && (
                  <div className="inline-flex items-center gap-1.5">
                    <label htmlFor="l3-eplb-redundant" className="text-[11px] text-slate-500">
                      {'冗余数'}
                    </label>
                    <input
                      id="l3-eplb-redundant"
                      type="number"
                      min={0}
                      max={128}
                      step={1}
                      value={customProfile.eplb_num_redundant_experts}
                      onChange={(e) =>
                        updateCustomProfile({
                          eplb_num_redundant_experts: Math.max(
                            0,
                            Math.min(128, safeParseInt(e.target.value, 32))
                          ),
                        })
                      }
                      className="w-16 h-7 px-2 text-xs font-mono bg-white border border-slate-300 rounded tabular-nums"
                    />
                  </div>
                )}
              </div>
            </div>

            {/* L3 Launch Command & Strict Cycle Extraction */}
            <div className="pt-3 border-t border-slate-100 space-y-3">
              <div>
                <label htmlFor="l3-launch" className="block text-xs font-medium text-slate-700 mb-1">
                  {'启动命令覆盖'} (<code className="font-mono text-[11px]">--launch-cmd</code>)
                </label>
                <textarea
                  id="l3-launch"
                  rows={2}
                  value={config.launch_cmd}
                  onChange={(e) => onConfigChange({ ...config, launch_cmd: e.target.value })}
                  placeholder="可选：SGLANG_USE_AITER=1 python3 -m sglang.launch_server --tp-size 8 --mem-fraction-static 0.85 ..."
                  className="w-full px-2.5 py-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                />
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                <div>
                  <label htmlFor="l3-docker" className="block text-xs font-medium text-slate-700 mb-1">
                    {'Docker 镜像 AST'} (<code className="font-mono text-[11px]">--from-docker</code>)
                  </label>
                  <input
                    id="l3-docker"
                    type="text"
                    value={config.from_docker}
                    onChange={(e) => onConfigChange({ ...config, from_docker: e.target.value })}
                    placeholder="可选 Docker 镜像标签"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
                <div>
                  <label htmlFor="l3-rootfs" className="block text-xs font-medium text-slate-700 mb-1">
                    {'离线 Rootfs 目录'} (<code className="font-mono text-[11px]">--from-rootfs</code>)
                  </label>
                  <input
                    id="l3-rootfs"
                    type="text"
                    value={config.from_rootfs}
                    onChange={(e) => onConfigChange({ ...config, from_rootfs: e.target.value })}
                    placeholder="可选工作区 rootfs 路径"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
                <div>
                  <label htmlFor="l3-rocprof" className="block text-xs font-medium text-slate-700 mb-1">
                    rocprofv3 CSV (<code className="font-mono text-[11px]">--rocprofv3-csv</code>)
                  </label>
                  <input
                    id="l3-rocprof"
                    type="text"
                    value={config.rocprofv3_csv}
                    onChange={(e) => onConfigChange({ ...config, rocprofv3_csv: e.target.value })}
                    placeholder="可选工作区 CSV 路径"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
              </div>
              <div className="grid grid-cols-1 gap-2.5 pt-2 border-t border-slate-100">
                <div>
                  <label htmlFor="l3-sglang-src" className="block text-xs font-medium text-slate-700 mb-1">
                    SGLang 源码路径 (<code className="font-mono text-[11px]">--sglang-src</code>)
                  </label>
                  <input
                    id="l3-sglang-src"
                    data-testid="l3-sglang-src-input"
                    type="text"
                    value={config.sglang_src ?? ''}
                    onChange={(e) => onConfigChange({ ...config, sglang_src: e.target.value })}
                    placeholder="可选：SGLang srt 源码包 (.tar.gz) 或目录，启用 L3 符号执行与多流追踪"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
                <div>
                  <label htmlFor="l3-dryrun-pack" className="block text-xs font-medium text-slate-700 mb-1">
                    {'离线 Dry-Run 资产包目录'} (<code className="font-mono text-[11px]">--dryrun-pack-dir</code>)
                  </label>
                  <input
                    id="l3-dryrun-pack"
                    type="text"
                    value={config.dryrun_pack_dir ?? ''}
                    onChange={(e) => onConfigChange({ ...config, dryrun_pack_dir: e.target.value })}
                    placeholder="可选：包含 sglang_exec_info.json 与 isa_path.json 的目录"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
                <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    id="l3-pytorch-dryrun"
                    type="checkbox"
                    checked={Boolean(config.enable_pytorch_dryrun)}
                    onChange={(e) =>
                      onConfigChange({ ...config, enable_pytorch_dryrun: e.target.checked })
                    }
                    className="rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                  />
                  <span>
                    {'启用 PyTorch FakeTensor 干跑提取'} (<code className="font-mono text-[11px]">--enable-pytorch-dryrun</code>)
                  </span>
                </label>
              </div>
            </div>

            {/* L3 Subjective Performance Coefficients: L2 Warm Residency & Multi-Stream Overlap */}
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800">
                  {'L3 跨算子缓存与多流重叠系数（默认值可调）'}
                </span>
                <span className="text-[10px] text-slate-500">
                  {'影响胶水算子与 MoE 共享/路由并行重叠收益'}
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div>
                  <label htmlFor="l3-l2-warm-bonus" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'L2 暖缓存延迟折扣系数'} <code className="font-mono text-[10px] text-slate-500">(0–0.35, 默认 0.10)</code>
                    <ParamHelp tip="胶水/归一化等连续算子命中前序激活 L2/MALL 暖缓存时的最大延迟折扣比例。" />
                  </label>
                  <input
                    id="l3-l2-warm-bonus"
                    type="number"
                    min={0}
                    max={0.35}
                    step={0.01}
                    value={simTuning.l2_warm_residency_bonus}
                    onChange={(e) =>
                      updateSimTuning({
                        l2_warm_residency_bonus: Math.max(0, Math.min(0.35, safeParseFloat(e.target.value, 0.10))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l3-ms-overlap-factor" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'多流并行重叠回退系数'} <code className="font-mono text-[10px] text-slate-500">(0–1.0, 默认 0.65)</code>
                    <ParamHelp tip="缺少显式多流事件图时，共享专家与路由专家并行重叠隐藏的延迟比例（0=完全串行，1=完全隐藏）。" />
                  </label>
                  <input
                    id="l3-ms-overlap-factor"
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={simTuning.multi_stream_overlap_factor}
                    onChange={(e) =>
                      updateSimTuning({
                        multi_stream_overlap_factor: Math.max(0, Math.min(1, safeParseFloat(e.target.value, 0.65))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ======================== TAB 3: L2 KERNEL ISA ======================== */}
        {activeLayer === 'l2' && (
          <div className="space-y-4">
            <div className="pb-2 border-b border-slate-100">
              <div className="text-xs font-semibold text-slate-900">
                {'L2 算子 .co 与通信仿真引擎'}
              </div>
              <div className="text-[11px] text-slate-500">
                {binaryMode === 'cycle'
                  ? 'Cycle 模式自动基于导入镜像的真实 .co 执行周期级算子与 XCD→IOD / Warp Specialization 跨层锁步通信仿真。'
                  : 'Fast 模式使用启发式 Roofline 与数值解析模型估算算子与通信耗时，不执行 .co 微架构仿真。'}
              </div>
            </div>

            {binaryMode === 'cycle' ? (
              <>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-md text-xs space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <label htmlFor="l2-image-catalog" className="font-medium text-slate-800">
                      {'当前生效镜像资产 (.co 来源)'}
                    </label>
                    <span className="font-mono text-[10px] text-slate-500">
                      {imageCatalogs.filter((c) => !c.is_builtin).length} {'已导入'}
                    </span>
                  </div>
                  <select
                    id="l2-image-catalog"
                    value={config.image_catalog_id ?? ''}
                    onChange={(e) => onConfigChange({ ...config, image_catalog_id: e.target.value })}
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                  >
                    <option value="">
                      {'-- 未导入离线镜像（Cycle 模式需先在 L4 导入）--'}
                    </option>
                    {imageCatalogs
                      .filter((c) => !c.is_builtin)
                      .map((c) => (
                        <option key={c.catalog_id} value={c.catalog_id}>
                          {c.catalog_id} ({c.gfx_arch} · {c.stats?.packed_co_binaries ?? 0} .co / {c.stats?.total_indexed_kernels ?? 0} ops)
                        </option>
                      ))}
                  </select>
                  {(() => {
                    const selCat = imageCatalogs.find((c) => !c.is_builtin && c.catalog_id === config.image_catalog_id);
                    const gpuLower = String(config.gpu || '').toLowerCase();
                    const targetGfx = gpuLower.includes('350') || gpuLower.includes('355') ? 'gfx950' : 'gfx942';
                    const catGfx = String(selCat?.gfx_arch || '').toLowerCase();
                    if (selCat && catGfx && !catGfx.includes(targetGfx)) {
                      return (
                        <div className="px-2.5 py-1.5 bg-amber-50 border border-amber-200 rounded text-[11px] text-amber-900 font-mono">
                          {`架构不匹配：当前镜像目录为 ${selCat.gfx_arch}，目标 GPU 需要 ${targetGfx}。`}
                        </div>
                      );
                    }
                    return null;
                  })()}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="l2-manifest" className="block text-xs font-medium text-slate-700 mb-1">
                      {'算子清单路径'} (<code className="font-mono text-[11px]">--manifest</code>)
                    </label>
                    <input
                      id="l2-manifest"
                      type="text"
                      value={config.manifest_path}
                      onChange={(e) => onConfigChange({ ...config, manifest_path: e.target.value })}
                      placeholder="默认：modules/kernel_isa/assets/kernel_manifest.json"
                      className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                    />
                  </div>
                  <div>
                    <label htmlFor="l2-cache" className="block text-xs font-medium text-slate-700 mb-1">
                      {'持久化 .co 缓存路径'} (<code className="font-mono text-[11px]">--cache-json</code>)
                    </label>
                    <input
                      id="l2-cache"
                      type="text"
                      value={config.cache_json}
                      onChange={(e) => onConfigChange({ ...config, cache_json: e.target.value })}
                      placeholder="默认：共享临时目录 heterosim_web_oracle_cache.json"
                      className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                    />
                  </div>
                </div>

                {/* Cross-Layer Lockstep & Comm-Window Scope (Always Enabled in Cycle Mode) */}
                <div className="pt-3 border-t border-slate-100 space-y-2.5">
                  <div>
                    <div className="text-xs font-semibold text-slate-800">
                      {'跨整层真实 .co 锁步与通信窗口范围'}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      {'Cycle 模式默认开启：自动在代表层构建到达偏斜响应面、XCD→IOD 亲和排队与 Warp 分工，并将实测跨层缓存与阻塞反馈至 L4。'}
                    </div>
                  </div>
              {config.lockstep_layer && (() => {
                const globalGpu = resolveGlobalClusterGpus(config);
                const configuredGpus = config.lockstep_gpus ?? 0;
                const isCustomGpuOverride = configuredGpus >= 2;
                const effectiveTopo = resolveEffectiveLockstepGpus(
                  isCustomGpuOverride ? configuredGpus : globalGpu.gpus,
                  config.parallel,
                  config.io_fabric?.gpus_per_node ?? 8
                );
                const activeModelSpec =
                  catalog.models.find((m) => m.id === config.model) ?? null;
                const layerProfile = deriveModelLayerProfile(activeModelSpec, config.model);
                const layerSpec = config.lockstep_layers ?? 'representative';
                const parsedLayers = parseLockstepLayersSpec(layerSpec, layerProfile);
                const isCustomLayerMode = parsedLayers.mode === 'custom';

                // Quick boundary layer chips for heterogeneous models (e.g. L0 Dense, L2 Dense, L3 MoE, L60 MoE)
                const quickLayerChips: Array<{ label: string; spec: string }> = layerProfile.isHeterogeneous
                  ? [
                      {
                        label: `L0 Dense + L${layerProfile.denseLayers} MoE`,
                        spec: `0,${layerProfile.denseLayers}`,
                      },
                      {
                        label: `L0–L${layerProfile.denseLayers - 1} + L${layerProfile.denseLayers}`,
                        spec: `0-${layerProfile.denseLayers - 1},${layerProfile.denseLayers}`,
                      },
                      {
                        label: `首/中/尾层 (L0, L${layerProfile.denseLayers}, L${layerProfile.totalLayers - 1})`,
                        spec: `0,${layerProfile.denseLayers},${layerProfile.totalLayers - 1}`,
                      },
                    ]
                  : [
                      {
                        label: `首尾层 (L0, L${layerProfile.totalLayers - 1})`,
                        spec: `0,${layerProfile.totalLayers - 1}`,
                      },
                      {
                        label: '前 4 层 (L0-L3)',
                        spec: `0-${Math.min(3, layerProfile.totalLayers - 1)}`,
                      },
                    ];

                return (
                  <div
                    data-testid="stage-4e-config-card"
                    className="p-3.5 bg-slate-50 border border-slate-200 rounded-md space-y-4"
                  >
                    {/* 1. Global GPU Sync (auto-extracted from global simulation config) */}
                    <div className="space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-slate-800">
                          {'1. 锁步 GPU 数量与互联拓扑'}{' '}
                          <code className="font-mono text-[10px] font-normal text-slate-500">
                            --lockstep-gpus
                          </code>
                        </div>
                        <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-600 cursor-pointer select-none">
                          <input
                            id="l2-lockstep-custom-gpu-toggle"
                            type="checkbox"
                            checked={isCustomGpuOverride}
                            onChange={(e) =>
                              onConfigChange({
                                ...config,
                                lockstep_gpus: e.target.checked ? globalGpu.gpus : 0,
                              })
                            }
                            className="rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                          />
                          <span>{'自定义覆盖卡数'}</span>
                        </label>
                      </div>

                      <div
                        data-testid="lockstep-global-gpu-readout"
                        className="px-3 py-2 bg-white border border-slate-200 rounded flex flex-wrap items-center justify-between gap-2 text-xs"
                      >
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold text-slate-900 tabular-nums">
                            {effectiveTopo.gpus} GPUs
                          </span>
                          <span className="text-slate-300">|</span>
                          <span className="text-slate-600">
                            {isCustomGpuOverride
                              ? '已启用自定义卡数覆盖'
                              : globalGpu.sourceLabelZh}
                          </span>
                        </div>
                        <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                          {effectiveTopo.topologyLabelZh}
                        </span>
                      </div>

                      {isCustomGpuOverride && (
                        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                          {[2, 4, 8, 16, 32].map((n) => {
                            const active = configuredGpus === n;
                            return (
                              <button
                                key={n}
                                type="button"
                                onClick={() => onConfigChange({ ...config, lockstep_gpus: n })}
                                className={`h-7 px-2.5 text-[11px] font-mono rounded border transition-colors ${
                                  active
                                    ? 'bg-slate-900 text-white border-slate-900'
                                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                                }`}
                              >
                                {n}G
                              </button>
                            );
                          })}
                          <input
                            id="l2-lockstep-gpus"
                            type="number"
                            min={2}
                            max={64}
                            step={1}
                            value={configuredGpus}
                            onChange={(e) => {
                              const raw = Number.parseInt(e.target.value, 10);
                              const next = Number.isFinite(raw) ? Math.max(2, Math.min(64, raw)) : globalGpu.gpus;
                              onConfigChange({ ...config, lockstep_gpus: next });
                            }}
                            aria-label={'自定义锁步卡数'}
                            className="w-20 h-7 px-2 text-xs font-mono bg-white border border-slate-300 rounded tabular-nums"
                          />
                        </div>
                      )}
                    </div>

                    {/* 2. Model-Aware Layer Selection (Dense vs MoE heterogeneity) */}
                    <div className="pt-3 border-t border-slate-200/80 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-slate-800">
                          {'2. 精仿目标层选择（支持异构层与全层）'}{' '}
                          <code className="font-mono text-[10px] font-normal text-slate-500">
                            --lockstep-layers
                          </code>
                        </div>
                        <span
                          data-testid="lockstep-model-layer-profile"
                          className="text-[11px] font-mono text-slate-600 tabular-nums"
                        >
                          {layerProfile.modelName} · {layerProfile.totalLayers}L (
                          {layerProfile.denseLayers > 0 ? `${layerProfile.denseLayers} Dense` : ''}
                          {layerProfile.denseLayers > 0 && layerProfile.moeLayers > 0 ? ' + ' : ''}
                          {layerProfile.moeLayers > 0 ? `${layerProfile.moeLayers} MoE` : ''})
                        </span>
                      </div>

                      {/* Segmented Model Layer Heterogeneity Bar */}
                      <div className="space-y-1">
                        <div className="h-5 w-full flex rounded overflow-hidden border border-slate-200 bg-white text-[10px] font-mono">
                          {layerProfile.segments.map((seg) => {
                            const widthPct = Math.max(
                              12,
                              Math.round((seg.count / Math.max(1, layerProfile.totalLayers)) * 100)
                            );
                            const isDense = seg.kind === 'dense';
                            return (
                              <div
                                key={`${seg.kind}-${seg.start}`}
                                style={{ flexGrow: widthPct }}
                                title={`L${seg.start}–L${seg.end}: ${seg.count} ${isDense ? 'Dense' : 'MoE'} layers`}
                                className={`px-2 flex items-center justify-between truncate ${
                                  isDense
                                    ? 'bg-slate-800 text-white'
                                    : 'bg-rose-700 text-white border-l border-white/40'
                                }`}
                              >
                                <span className="truncate">
                                  L{seg.start}
                                  {seg.end > seg.start ? `–L${seg.end}` : ''}{' '}
                                  {isDense ? 'Dense' : 'MoE'}
                                </span>
                                <span className="opacity-85 ml-1 shrink-0 tabular-nums">
                                  ({seg.count})
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      {/* Layer Selection Mode Buttons */}
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            onConfigChange({ ...config, lockstep_layers: 'representative' })
                          }
                          className={`h-7 px-2.5 text-[11px] font-medium rounded border transition-colors ${
                            parsedLayers.mode === 'representative'
                              ? 'bg-slate-900 text-white border-slate-900'
                              : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                          }`}
                        >
                          {layerProfile.isHeterogeneous
                            ? `代表性异构层 (${layerProfile.representativeLayers.map((l) => `L${l.index}`).join('+')})`
                            : '代表性单层 (L0)'}
                        </button>

                        <button
                          type="button"
                          onClick={() => onConfigChange({ ...config, lockstep_layers: 'all' })}
                          className={`h-7 px-2.5 text-[11px] font-medium rounded border transition-colors ${
                            parsedLayers.mode === 'all'
                              ? 'bg-rose-700 text-white border-rose-700'
                              : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                          }`}
                        >
                          {`全部 ${layerProfile.totalLayers} 层`}
                        </button>

                        {layerProfile.isHeterogeneous && (
                          <>
                            <button
                              type="button"
                              onClick={() => onConfigChange({ ...config, lockstep_layers: 'dense' })}
                              className={`h-7 px-2.5 text-[11px] font-medium rounded border transition-colors ${
                                parsedLayers.mode === 'dense'
                                  ? 'bg-slate-900 text-white border-slate-900'
                                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                              }`}
                            >
                              {`仅 Dense 层 (${layerProfile.denseLayers}层)`}
                            </button>
                            <button
                              type="button"
                              onClick={() => onConfigChange({ ...config, lockstep_layers: 'moe' })}
                              className={`h-7 px-2.5 text-[11px] font-medium rounded border transition-colors ${
                                parsedLayers.mode === 'moe'
                                  ? 'bg-slate-900 text-white border-slate-900'
                                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                              }`}
                            >
                              {`仅 MoE 层 (${layerProfile.moeLayers}层)`}
                            </button>
                          </>
                        )}

                        <button
                          type="button"
                          onClick={() => {
                            if (!isCustomLayerMode) {
                              const seedSpec = layerProfile.isHeterogeneous
                                ? `0,${layerProfile.denseLayers},${layerProfile.totalLayers - 1}`
                                : `0,${Math.min(1, layerProfile.totalLayers - 1)}`;
                              onConfigChange({ ...config, lockstep_layers: seedSpec });
                            }
                          }}
                          className={`h-7 px-2.5 text-[11px] font-medium rounded border transition-colors ${
                            isCustomLayerMode
                              ? 'bg-slate-900 text-white border-slate-900'
                              : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                          }`}
                        >
                          {'自定义层索引'}
                        </button>
                      </div>

                      {isCustomLayerMode && (
                        <div className="space-y-1.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <input
                              id="l2-lockstep-layers-input"
                              type="text"
                              value={layerSpec}
                              onChange={(e) =>
                                onConfigChange({ ...config, lockstep_layers: e.target.value })
                              }
                              placeholder={`e.g. 0-2, ${layerProfile.denseLayers}, ${layerProfile.totalLayers - 1}`}
                              className="flex-1 min-w-[200px] h-8 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                            />
                            <div className="flex flex-wrap items-center gap-1">
                              {quickLayerChips.map((chip) => (
                                <button
                                  key={chip.spec}
                                  type="button"
                                  onClick={() =>
                                    onConfigChange({ ...config, lockstep_layers: chip.spec })
                                  }
                                  className="h-7 px-2 text-[10px] font-mono text-slate-700 bg-white hover:bg-slate-100 border border-slate-200 rounded"
                                >
                                  {chip.label}
                                </button>
                              ))}
                            </div>
                          </div>
                          {parsedLayers.invalidTokens.length > 0 && (
                            <div className="text-[11px] text-amber-800">
                              {`已忽略越界或无效层号（有效范围 0–${layerProfile.totalLayers - 1}）：${parsedLayers.invalidTokens.join(', ')}`}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Live Selected Layers Summary */}
                      <div
                        data-testid="lockstep-layers-summary"
                        className="px-3 py-2 bg-white border border-slate-200 rounded text-[11px] font-mono text-slate-700 flex flex-wrap items-center justify-between gap-2"
                      >
                        <span>{parsedLayers.summaryZh}</span>
                        <span className="text-slate-500 tabular-nums">
                          {parsedLayers.selectedLayers.length * 5}{' '}
                          {'个连续 .co 算子'}
                        </span>
                      </div>
                    </div>

                    {/* 3. Phase Scope & Optional rocprofv3 VA Override */}
                    <div className="pt-3 border-t border-slate-200/80 grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                      <div>
                        <label htmlFor="l2-lockstep-scope" className="block text-xs font-medium text-slate-700 mb-1">
                          {'仿真阶段'}{' '}
                          <code className="font-mono text-[10px] text-slate-500">--lockstep-scope</code>
                          <ParamHelp tip="指定多卡跨层锁步覆盖的推理阶段：仅 Decode、仅 Prefill 或双阶段全覆盖。" />
                        </label>
                        <select
                          id="l2-lockstep-scope"
                          value={config.lockstep_scope ?? 'decode'}
                          onChange={(e) =>
                            onConfigChange({
                              ...config,
                              lockstep_scope: e.target.value as LockstepScopeOption,
                            })
                          }
                          className="w-full h-8 px-2 text-xs bg-white border border-slate-300 rounded-md"
                        >
                          <option value="decode">decode ({'Decode 阶段'})</option>
                          <option value="prefill">prefill ({'Prefill 阶段'})</option>
                          <option value="both">both ({'Decode + Prefill'})</option>
                        </select>
                      </div>
                      <div>
                        <label htmlFor="l2-lockstep-addr-trace" className="block text-xs font-medium text-slate-700 mb-1">
                          {'rocprofv3 地址覆盖'}{' '}
                          <code className="font-mono text-[10px] text-slate-500">--lockstep-addr-trace</code>
                        </label>
                        <input
                          id="l2-lockstep-addr-trace"
                          type="text"
                          value={config.lockstep_addr_trace ?? ''}
                          onChange={(e) =>
                            onConfigChange({ ...config, lockstep_addr_trace: e.target.value })
                          }
                          placeholder={'可选 rocprofv3 JSON/CSV 路径'}
                          className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                        />
                      </div>
                      <div className="sm:col-span-2 grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <div>
                          <label htmlFor="l2-lockstep-megamoe" className="block text-xs font-medium text-slate-700 mb-1">
                            {'MegaMoE 通信融合'}{' '}
                            <code className="font-mono text-[10px] text-slate-500">--megamoe-fused</code>
                            <ParamHelp tip="将 MoE Stage1+Dispatch 与 Stage2+Combine 融合以降低锁步通信同步开销；auto 模式在 MI355X 自动启用。" />
                          </label>
                          <select
                            id="l2-lockstep-megamoe"
                            value={config.lockstep_megamoe_fused ?? 'auto'}
                            onChange={(e) =>
                              onConfigChange({
                                ...config,
                                lockstep_megamoe_fused: e.target.value as 'auto' | 'on' | 'off',
                              })
                            }
                            className="w-full h-8 px-2 text-xs bg-white border border-slate-300 rounded-md"
                          >
                            <option value="auto">auto（默认按架构自动判定）</option>
                            <option value="on">on（强制开启融合）</option>
                            <option value="off">off（强制关闭融合）</option>
                          </select>
                        </div>
                        <div>
                          <label htmlFor="l2-lockstep-skew" className="block text-xs font-medium text-slate-700 mb-1">
                            {'多卡锁步偏斜系数'}{' '}
                            <code className="font-mono text-[10px] text-slate-500">0=跟随 L4 / 1.0–4.0</code>
                            <ParamHelp tip="多卡锁步中各卡 MoE 负载不均衡倍率；0 表示自动继承 L4 路由偏斜，>=1.0 则显式固定。" />
                          </label>
                          <input
                            id="l2-lockstep-skew"
                            type="number"
                            min={0}
                            max={4}
                            step={0.05}
                            value={simTuning.lockstep_skew_factor}
                            onChange={(e) => {
                              const raw = safeParseFloat(e.target.value, 0);
                              const v = raw >= 1.0 ? Math.min(4.0, raw) : 0;
                              updateSimTuning({ lockstep_skew_factor: v });
                            }}
                            className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                          />
                        </div>
                      </div>
                      <div className="sm:col-span-2 pt-2 border-t border-slate-200/70 space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium text-slate-700 inline-flex items-center gap-1">
                            {'全锁步精度档位'}
                            <code className="font-mono text-[10px] text-slate-500">--lockstep-precision</code>
                            <ParamHelp tip="标准全锁步（默认）：采用满波次 CTA 量化与 64 MiB 稳态通信采样，兼顾周期级物理精度与内存/耗时；全量精确锁步（按需）：实例化全部真实 CTA、完整 K 循环与 100% 通信流量，零缩放近似（Prefill 大块将自动串行以防内存溢出）。" />
                          </span>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {([
                            {
                              id: 'standard' as const,
                              title: '标准全锁步（默认）',
                              desc: '满波次 CTA 量化 · 64 MiB 稳态采样 · 推荐常规仿真与扫参',
                            },
                            {
                              id: 'exhaustive' as const,
                              title: '全量精确锁步（按需）',
                              desc: '全网格真实 CTA · 零通信采样 · 高内存（自动串行防 OOM）',
                            },
                          ]).map((opt) => {
                            const activePrec =
                              config.lockstep_precision ??
                              (config.lockstep_full_grid === true ? 'exhaustive' : 'standard');
                            const selected = activePrec === opt.id;
                            return (
                              <button
                                key={opt.id}
                                id={`l2-lockstep-precision-${opt.id}`}
                                type="button"
                                onClick={() =>
                                  onConfigChange({
                                    ...config,
                                    lockstep_precision: opt.id,
                                    lockstep_full_grid: opt.id === 'exhaustive',
                                  })
                                }
                                className={`text-left px-2.5 py-2 rounded-md border transition-colors ${
                                  selected
                                    ? 'bg-slate-900 text-white border-slate-900'
                                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                                }`}
                              >
                                <div className="text-xs font-semibold">{opt.title}</div>
                                <div
                                  className={`text-[10px] mt-0.5 ${
                                    selected ? 'text-slate-300' : 'text-slate-500'
                                  }`}
                                >
                                  {opt.desc}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })()}
                </div>

                {/* Cross-Operator Memory & Multi-Stream Physics */}
                <div className="pt-3 border-t border-slate-100 space-y-2.5">
                  <div className="text-xs font-semibold text-slate-800">
                    {'跨算子显存与多流重叠设置'}
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                      <input
                        id="l2-l2warm"
                        type="checkbox"
                        checked={config.l2_warm_residency !== false}
                        onChange={(e) =>
                          onConfigChange({ ...config, l2_warm_residency: e.target.checked })
                        }
                        className="rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                      />
                      <span>{'L2/MALL 暖缓存驻留'}</span>
                    </label>
                    <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                      <input
                        id="l2-multistream"
                        type="checkbox"
                        checked={config.multi_stream_overlap !== false}
                        onChange={(e) =>
                          onConfigChange({ ...config, multi_stream_overlap: e.target.checked })
                        }
                        className="rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                      />
                      <span>{'多流并行计算重叠'}</span>
                    </label>
                  </div>
                </div>
              </>
            ) : (
              <div className="p-4 bg-slate-50 border border-slate-200 rounded-md text-xs text-slate-600 space-y-1">
                <div className="font-semibold text-slate-800">
                  {'当前为 Fast 启发式数值估算模式'}
                </div>
                <p className="text-[11px] leading-relaxed">
                  {'当前所有计算算子与集合通信均由快速 Roofline 与解析公式估算；如需配置镜像 .co 与跨层锁步，请在顶部切换至 Cycle 模式。'}
                </p>
              </div>
            )}
          </div>
        )}

        {/* ======================== TAB 4: L1 MICROARCH (COMPUTE + IO + FLAGS) ======================== */}
        {activeLayer === 'l1' && (
          <L1MicroarchConfigSection
            catalog={catalog}
            config={config}
            onConfigChange={onConfigChange}
          />
        )}

        {/* ======================== L4 SERVING WORKLOAD SECTION (MERGED IN L4 TAB) ======================== */}
        {activeLayer === 'l4' && (
          <div className="pt-5 border-t border-slate-200 space-y-4">
            <div className="pb-2 border-b border-slate-100">
              <div className="text-xs font-semibold text-slate-900">
                {'L4 推理服务引擎与业务负载'}
              </div>
              <div className="text-[11px] text-slate-500">
                {binaryMode === 'cycle'
                  ? '离散事件调度器 (DES)，精确仿真请求排队、分块 Prefill、显存抢占与 HIP-Graph 开销。'
                  : '稳态数值解析服务引擎，用于秒级评估吞吐与延迟趋势。'}
              </div>
            </div>

            {/* Deployment Architecture (Colocated vs PD Disaggregated) */}
            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                {'推理部署架构'}
              </span>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                {(
                  [
                    { id: 'colocated', label: '同机混部 (Colocated)' },
                    { id: 'pd_disaggregated', label: 'PD 分离部署 (多机)' },
                  ] as const
                ).map((dm) => (
                  <button
                    key={dm.id}
                    type="button"
                    onClick={() => onConfigChange({ ...config, deployment_mode: dm.id })}
                    className={`py-1.5 px-2.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                      (config.deployment_mode ?? 'colocated') === dm.id
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {dm.label}
                  </button>
                ))}
              </div>
              {(config.deployment_mode ?? 'colocated') === 'pd_disaggregated' && (
                <div className="mt-2.5 p-3 bg-slate-50 border border-slate-200 rounded-md space-y-2.5">
                  <div className="grid grid-cols-[88px_88px_1fr] gap-2">
                    <div>
                      <label htmlFor="l4-p-inst" className="block text-[11px] font-medium text-slate-700 mb-1">
                        {'Prefill 实例数'}
                      </label>
                      <input
                        id="l4-p-inst"
                        type="number"
                        min={1}
                        max={64}
                        value={config.prefill_instances ?? 1}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            prefill_instances: Math.max(1, safeParseInt(e.target.value, 1)),
                          })
                        }
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded tabular-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor="l4-d-inst" className="block text-[11px] font-medium text-slate-700 mb-1">
                        {'Decode 实例数'}
                      </label>
                      <input
                        id="l4-d-inst"
                        type="number"
                        min={1}
                        max={64}
                        value={config.decode_instances ?? 1}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            decode_instances: Math.max(1, safeParseInt(e.target.value, 1)),
                          })
                        }
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded tabular-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor="l4-kv-xfer" className="block text-[11px] font-medium text-slate-700 mb-1">
                        {'KV 传输模式'}
                      </label>
                      <select
                        id="l4-kv-xfer"
                        value={config.kv_transfer_mode ?? 'layer_pipelined'}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            kv_transfer_mode: e.target.value as SimulationRequest['kv_transfer_mode'],
                          })
                        }
                        className="w-full h-8 px-1.5 text-xs font-mono bg-white border border-slate-300 rounded"
                      >
                        <option value="layer_pipelined">layer_pipelined（逐层流水）</option>
                        <option value="blocking">blocking（阻塞等待）</option>
                      </select>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label htmlFor="l4-p-par" className="block text-[11px] font-medium text-slate-700 mb-1">
                        {'Prefill 并行切分（可选）'}
                      </label>
                      <input
                        id="l4-p-par"
                        type="text"
                        value={config.prefill_parallel ?? ''}
                        onChange={(e) =>
                          onConfigChange({ ...config, prefill_parallel: e.target.value })
                        }
                        placeholder="默认沿用全局并行切分"
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded"
                      />
                    </div>
                    <div>
                      <label htmlFor="l4-d-par" className="block text-[11px] font-medium text-slate-700 mb-1">
                        {'Decode 并行切分（可选）'}
                      </label>
                      <input
                        id="l4-d-par"
                        type="text"
                        value={config.decode_parallel ?? ''}
                        onChange={(e) =>
                          onConfigChange({ ...config, decode_parallel: e.target.value })
                        }
                        placeholder="默认沿用全局并行切分"
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded"
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Workload Arrival Mode */}
            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                {'流量到达模式'}
              </span>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                {(['closed-loop', 'open-loop'] as WorkloadMode[]).map((wm) => (
                  <button
                    key={wm}
                    type="button"
                    onClick={() => onConfigChange({ ...config, workload_mode: wm })}
                    className={`py-1.5 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                      config.workload_mode === wm
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {wm === 'closed-loop'
                      ? '闭环并发 (Concurrency)'
                      : '开环到达 (Poisson QPS)'}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {config.workload_mode === 'closed-loop' ? (
                <div>
                  <label htmlFor="l4-conc" className="block text-xs font-medium text-slate-700 mb-1">
                    {'并发扫描点（逗号分隔）'}
                    <ParamHelp tip="闭环模式下维持的并发请求数，支持输入多个值（如 64, 256, 1024）依次扫描。" />
                  </label>
                  <input
                    id="l4-conc"
                    type="text"
                    value={concText}
                    onChange={(e) => {
                      const nextStr = e.target.value;
                      setConcText(nextStr);
                      onConfigChange({ ...config, concurrencies: parseConcurrencies(nextStr) });
                    }}
                    placeholder="9, 17, 28, 64"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
              ) : (
                <div>
                  <label htmlFor="l4-qps" className="block text-xs font-medium text-slate-700 mb-1">
                    {'到达速率 QPS 扫描点（req/s，逗号分隔）'}
                  </label>
                  <input
                    id="l4-qps"
                    type="text"
                    value={qpsText}
                    onChange={(e) => {
                      const nextStr = e.target.value;
                      setQpsText(nextStr);
                      const pts = parseQpsList(nextStr);
                      onConfigChange({
                        ...config,
                        qps: pts[0] ?? 0,
                        qps_points: pts,
                      });
                    }}
                    placeholder="1.0, 2.0, 4.0"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
              )}
              <div>
                <label htmlFor="l4-nreq" className="block text-xs font-medium text-slate-700 mb-1">
                  {'总请求数（0=自动）'}
                  <ParamHelp tip="单扫描点要完成的总请求数；填 0 时按并发数自动计算稳态采样量。" />
                </label>
                <input
                  id="l4-nreq"
                  type="number"
                  min={0}
                  max={100000}
                  step={1}
                  value={config.num_requests}
                  onChange={(e) =>
                    onConfigChange({ ...config, num_requests: Math.max(0, safeParseInt(e.target.value, 0)) })
                  }
                  placeholder="0 (按并发自动计算)"
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>

            {activeBuckets.length > 1 ? (
              <div className="grid grid-cols-3 gap-2.5 items-end">
                <div className="col-span-2 p-2.5 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-slate-700">
                      {`ISL / OSL 矩阵（${activeBuckets.length} 个桶）`}
                    </span>
                    <span className="text-[11px] font-mono text-slate-500 whitespace-nowrap">
                      {'已在上方负载桶配置'}
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] font-mono text-slate-600 tabular-nums truncate">
                    {activeBuckets.map((b) => `${b.isl}/${b.osl}`).join(' · ')}
                  </div>
                </div>
                <div>
                  <label htmlFor="l4-dist" className="block text-xs font-medium text-slate-700 mb-1">
                    {'长度分布'}
                  </label>
                  <select
                    id="l4-dist"
                    value={config.workload_dist}
                    onChange={(e) =>
                      onConfigChange({ ...config, workload_dist: e.target.value as WorkloadDist })
                    }
                    className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  >
                    <option value="fixed">fixed</option>
                    <option value="inferencex">inferencex</option>
                    <option value="gamma">gamma</option>
                  </select>
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-2.5">
                <div>
                  <label htmlFor="l4-isl" className="block text-xs font-medium text-slate-700 mb-1">
                    {'输入长度 (ISL)'}
                    <ParamHelp tip="每条请求的平均输入 Prompt 长度（token 数），决定 Prefill 计算量与初始 KV 占用。" />
                  </label>
                  <input
                    id="l4-isl"
                    type="number"
                    min={ISL_MIN}
                    max={ISL_MAX}
                    step={1}
                    value={l4IslText}
                    onChange={(e) => {
                      const raw = e.target.value;
                      setL4IslText(raw);
                      const parsed = Number.parseInt(raw, 10);
                      if (Number.isFinite(parsed) && parsed > 0) {
                        const nextBuckets = syncPrimaryIslOsl(
                          config.workload_buckets,
                          parsed,
                          config.osl
                        );
                        onConfigChange({ ...config, isl: parsed, workload_buckets: nextBuckets });
                      }
                    }}
                    onBlur={() => {
                      const parsed = Number.parseInt(l4IslText, 10);
                      if (!Number.isFinite(parsed) || parsed <= 0) {
                        setL4IslText(String(config.isl));
                      }
                    }}
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-osl" className="block text-xs font-medium text-slate-700 mb-1">
                    {'输出长度 (OSL)'}
                    <ParamHelp tip="每条请求的平均生成长度（token 数），决定 Decode 步数与稳态 KV 增长。" />
                  </label>
                  <input
                    id="l4-osl"
                    type="number"
                    min={OSL_MIN}
                    max={OSL_MAX}
                    step={1}
                    value={l4OslText}
                    onChange={(e) => {
                      const raw = e.target.value;
                      setL4OslText(raw);
                      const parsed = Number.parseInt(raw, 10);
                      if (Number.isFinite(parsed) && parsed > 0) {
                        const nextBuckets = syncPrimaryIslOsl(
                          config.workload_buckets,
                          config.isl,
                          parsed
                        );
                        onConfigChange({ ...config, osl: parsed, workload_buckets: nextBuckets });
                      }
                    }}
                    onBlur={() => {
                      const parsed = Number.parseInt(l4OslText, 10);
                      if (!Number.isFinite(parsed) || parsed <= 0) {
                        setL4OslText(String(config.osl));
                      }
                    }}
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-dist" className="block text-xs font-medium text-slate-700 mb-1">
                    {'长度分布'}
                  </label>
                  <select
                    id="l4-dist"
                    value={config.workload_dist}
                    onChange={(e) =>
                      onConfigChange({ ...config, workload_dist: e.target.value as WorkloadDist })
                    }
                    className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  >
                    <option value="fixed">fixed</option>
                    <option value="inferencex">inferencex</option>
                    <option value="gamma">gamma</option>
                  </select>
                </div>
              </div>
            )}

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label htmlFor="l4-mtpk" className="block text-xs font-medium text-slate-700 mb-1">
                  {'投机解码步数 (MTP K)'}
                  <ParamHelp tip="投机解码每步额外预测的草稿 token 数（0=关闭，1 表示每次 Decode 验证 2 个 token）。" />
                </label>
                <input
                  id="l4-mtpk"
                  type="number"
                  min={0}
                  max={8}
                  value={config.mtp_k}
                  onChange={(e) =>
                    onConfigChange({ ...config, mtp_k: safeParseInt(e.target.value, 0) })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l4-mtpa" className="block text-xs font-medium text-slate-700 mb-1">
                  {'草稿接受率 (MTP α)'}
                  <ParamHelp tip="投机解码草稿 token 的平均接受率（0~1），决定每步实际平均产出 token 数。" />
                </label>
                <input
                  id="l4-mtpa"
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={config.mtp_alpha}
                  onChange={(e) =>
                    onConfigChange({ ...config, mtp_alpha: safeParseFloat(e.target.value, 0.8) })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l4-prefix" className="block text-xs font-medium text-slate-700 mb-1">
                  {'前缀缓存命中率'}
                  <ParamHelp tip="输入 Prompt 命中前缀缓存（Radix/Prefix Cache）的比例，命中的 token 跳过 Prefill。" />
                </label>
                <input
                  id="l4-prefix"
                  type="number"
                  min={0}
                  max={0.95}
                  step={0.05}
                  value={config.prefix_hit_rate}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      prefix_hit_rate: safeParseFloat(e.target.value, 0),
                    })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5 pt-2 border-t border-slate-100">
              <div>
                <div className="flex items-center justify-between gap-1 mb-1">
                  <label htmlFor="l4-warmup" className="block text-xs font-medium text-slate-700">
                    {'预热请求数 (Warmup)'}
                    <ParamHelp tip="留空为 auto（由 DES 自动计算稳态预热请求数），填 0 表示关闭预热，正整数表示显式预热请求数。" />
                  </label>
                  {config.warmup_reqs !== null ? (
                    <button
                      type="button"
                      onClick={() => onConfigChange({ ...config, warmup_reqs: null })}
                      className="text-[10px] font-mono text-slate-500 hover:text-slate-900 underline"
                    >
                      {'恢复 auto'}
                    </button>
                  ) : (
                    <span className="text-[10px] font-mono text-slate-400">auto</span>
                  )}
                </div>
                <input
                  id="l4-warmup"
                  type="number"
                  min={0}
                  max={50000}
                  value={config.warmup_reqs === null ? '' : config.warmup_reqs}
                  placeholder="auto（留空自动）"
                  onChange={(e) => {
                    const raw = e.target.value.trim();
                    if (raw === '') {
                      onConfigChange({ ...config, warmup_reqs: null });
                    } else {
                      onConfigChange({
                        ...config,
                        warmup_reqs: Math.max(0, safeParseInt(raw, 0)),
                      });
                    }
                  }}
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l4-seed" className="block text-xs font-medium text-slate-700 mb-1">
                  {'随机种子 (Seed)'}
                </label>
                <input
                  id="l4-seed"
                  type="number"
                  min={0}
                  max={9999999}
                  value={config.seed}
                  onChange={(e) =>
                    onConfigChange({ ...config, seed: safeParseInt(e.target.value, 42) })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div className="flex flex-col justify-end">
                <label className="h-9 px-2.5 flex items-center justify-between gap-2 bg-slate-50 border border-slate-200 rounded-md cursor-pointer">
                  <span className="text-[11px] font-medium text-slate-700 truncate">
                    {'尾部排空'}
                    <ParamHelp tip="关闭（默认）时稳态窗口达标即结束；开启后会继续排空剩余在途请求（并发逐级跌落，耗时显著增加）。" />
                  </span>
                  <input
                    id="l4-drain-tail"
                    type="checkbox"
                    checked={Boolean(config.drain_tail)}
                    onChange={(e) =>
                      onConfigChange({ ...config, drain_tail: e.target.checked })
                    }
                    className="rounded border-slate-300"
                  />
                </label>
              </div>
            </div>

            {/* L4 Subjective Performance Coefficients: MoE Routing Skew & Scheduler Conservativeness */}
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800">
                  {'L4 路由偏斜与调度系数（默认值可调）'}
                </span>
                <span className="text-[10px] text-slate-500">
                  {'影响 MoE 慢卡偏斜度与 KV 准入激进程度'}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <div>
                  <label htmlFor="l4-routing-model" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'路由偏斜模型'}
                    <ParamHelp tip="Zipf+EPLB 自动按专家热度和负载均衡推导慢卡偏斜；手动固定模式直接使用右侧偏斜倍率。" />
                  </label>
                  <select
                    id="l4-routing-model"
                    value={simTuning.moe_routing_model}
                    onChange={(e) =>
                      updateSimTuning({
                        moe_routing_model: e.target.value === 'fixed_skew' ? 'fixed_skew' : 'zipf_eplb',
                      })
                    }
                    className="w-full h-8 px-1.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  >
                    <option value="zipf_eplb">Zipf + EPLB 自动</option>
                    <option value="fixed_skew">手动固定偏斜</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="l4-zipf-alpha" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'Zipf 指数 α (0.45)'}
                    <ParamHelp tip="MoE 专家路由长尾分布指数：0 表示各专家完全均匀，数值越大热点专家负载越集中。" />
                  </label>
                  <input
                    id="l4-zipf-alpha"
                    type="number"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={simTuning.moe_zipf_alpha}
                    onChange={(e) =>
                      updateSimTuning({
                        moe_zipf_alpha: Math.max(0, Math.min(1.5, safeParseFloat(e.target.value, 0.45))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-skew-pf" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'Prefill 偏斜 (1.15)'}
                    <ParamHelp tip="手动固定模式下，Prefill 阶段最慢卡相对平均卡的 MoE 负载倍率（>=1.0）。" />
                  </label>
                  <input
                    id="l4-skew-pf"
                    type="number"
                    min={1.0}
                    max={3.5}
                    step={0.05}
                    value={simTuning.skew_prefill_mean}
                    onChange={(e) =>
                      updateSimTuning({
                        skew_prefill_mean: Math.max(1.0, Math.min(3.5, safeParseFloat(e.target.value, 1.15))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-skew-dec" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'Decode 偏斜 (1.25)'}
                    <ParamHelp tip="手动固定模式下，Decode 阶段最慢卡相对平均卡的 MoE 负载倍率（>=1.0）。" />
                  </label>
                  <input
                    id="l4-skew-dec"
                    type="number"
                    min={1.0}
                    max={3.5}
                    step={0.05}
                    value={simTuning.skew_decode_mean}
                    onChange={(e) =>
                      updateSimTuning({
                        skew_decode_mean: Math.max(1.0, Math.min(3.5, safeParseFloat(e.target.value, 1.25))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-skew-std" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'Decode 抖动 (0.15)'}
                    <ParamHelp tip="手动固定模式下，每步 Decode 偏斜倍率的高斯随机标准差（0 表示无步间波动）。" />
                  </label>
                  <input
                    id="l4-skew-std"
                    type="number"
                    min={0}
                    max={1.0}
                    step={0.05}
                    value={simTuning.skew_decode_std}
                    onChange={(e) =>
                      updateSimTuning({
                        skew_decode_std: Math.max(0, Math.min(1.0, safeParseFloat(e.target.value, 0.15))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-eplb-red" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'EPLB 抑制 (0.45)'}
                    <ParamHelp tip="开启专家负载均衡（EPLB）后残留的偏斜比例，数值越小表示均衡效果越强。" />
                  </label>
                  <input
                    id="l4-eplb-red"
                    type="number"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={simTuning.eplb_skew_reduction_factor}
                    onChange={(e) =>
                      updateSimTuning({
                        eplb_skew_reduction_factor: Math.max(0.1, Math.min(1.0, safeParseFloat(e.target.value, 0.45))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-sched-cons" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'准入保守度 (1.0)'}
                    <ParamHelp tip="调度器准入新请求时的 KV 显存预留安全倍率，增大可减少抢占但降低并发利用率。" />
                  </label>
                  <input
                    id="l4-sched-cons"
                    type="number"
                    min={0.5}
                    max={2.0}
                    step={0.05}
                    value={simTuning.schedule_conservativeness}
                    onChange={(e) =>
                      updateSimTuning({
                        schedule_conservativeness: Math.max(0.5, Math.min(2.0, safeParseFloat(e.target.value, 1.0))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="l4-init-tok-ratio" className="block text-[11px] font-medium text-slate-700 mb-1">
                    {'新 Token 预留 (0.70)'}
                    <ParamHelp tip="SGLang 调度器在准入新请求时为其后续生成 token 预留的初始 KV 比例。" />
                  </label>
                  <input
                    id="l4-init-tok-ratio"
                    type="number"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={simTuning.init_new_token_ratio}
                    onChange={(e) =>
                      updateSimTuning({
                        init_new_token_ratio: Math.max(0.1, Math.min(1.0, safeParseFloat(e.target.value, 0.70))),
                      })
                    }
                    className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ======================== PRE-RUN CONSISTENCY & CONFLICT CHECKER ======================== */}
        <div className="pt-3 border-t border-slate-200 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-800">
              {'运行前一致性与物理可行性校验'}
            </span>
            <span className="font-mono text-[11px] text-slate-600 tabular-nums">
              {errorCount > 0
                ? `${errorCount} 项错误 · ${warnCount} 项警告`
                : warnCount > 0
                  ? `就绪 · ${warnCount} 项警告`
                  : '所有参数校验一致'}
            </span>
          </div>

          {issues.length > 0 && (
            <div className="space-y-2 max-h-48 overflow-y-auto pr-0.5">
              {issues.map((issue) => {
                const isErr = issue.severity === 'error';
                const isWarn = issue.severity === 'warning';
                const boxClass = isErr
                  ? 'bg-rose-50 border-rose-200 text-rose-900'
                  : isWarn
                    ? 'bg-amber-50 border-amber-200 text-amber-900'
                    : 'bg-slate-50 border-slate-200 text-slate-700';
                const Icon = isErr ? AlertCircle : isWarn ? AlertTriangle : Info;
                return (
                  <div
                    key={issue.id}
                    className={`p-2.5 border rounded-md text-xs flex items-start justify-between gap-2 ${boxClass}`}
                  >
                    <div className="flex items-start gap-2 min-w-0">
                      <Icon className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                      <div className="min-w-0">
                        <div className="font-medium">
                          [
                          {issue.category === 'physical'
                            ? '物理不可行'
                            : issue.category === 'simulator_limit'
                              ? '仿真器边界'
                              : issue.severity.toUpperCase()}{' '}
                          · {issue.layer.toUpperCase()}] {issue.title}
                        </div>
                        <div className="text-[11px] opacity-90 mt-0.5 leading-snug">
                          {issue.detail}
                        </div>
                      </div>
                    </div>
                    {issue.fixPatch && issue.fixLabel && (
                      <button
                        type="button"
                        onClick={() => onConfigChange({ ...config, ...issue.fixPatch })}
                        className="px-2 py-1 text-[11px] font-medium bg-white border border-slate-300 hover:bg-slate-100 text-slate-800 rounded inline-flex items-center gap-1 whitespace-nowrap shrink-0"
                      >
                        <Wrench className="w-3 h-3" />
                        {issue.fixLabel}
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </fieldset>
    </form>
  );
};
