import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  Info,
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
  LayerMode,
  LockstepScopeOption,
  ModuleModes,
  PrecisionOption,
  ProfileEntry,
  SimulationRequest,
  SloTargets,
  WorkloadBucket,
  WorkloadDist,
  WorkloadMode,
} from '../types';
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
import { useI18n } from '../i18n/I18nContext';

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
  { id: 'l2', short: 'L2', label: 'Kernel ISA', labelZh: '算子 ISA' },
  { id: 'l1', short: 'L1', label: 'Microarch', labelZh: '微架构' },
];

const LAYER_META: Array<{
  key: keyof ModuleModes;
  layer: string;
  name: string;
  nameZh: string;
  cycleHint: string;
  cycleHintZh: string;
}> = [
  {
    key: 'serving',
    layer: 'L4',
    name: 'Serving Engine',
    nameZh: '推理服务调度引擎',
    cycleHint: 'Discrete-event scheduler (DES)',
    cycleHintZh: '离散事件调度仿真 (DES)',
  },
  {
    key: 'framework_graph',
    layer: 'L3',
    name: 'Framework Graph',
    nameZh: '框架计算图',
    cycleHint: 'Strict launch/AST parse & DAG',
    cycleHintZh: '严格启动参数/AST 解析与 DAG',
  },
  {
    key: 'kernel_isa',
    layer: 'L2',
    name: 'Kernel ISA',
    nameZh: '算子 ISA 预言机',
    cycleHint: 'Real .co disassembly oracle',
    cycleHintZh: '真实 .co 二进制反汇编预言机',
  },
  {
    key: 'microarch',
    layer: 'L1',
    name: 'Microarch',
    nameZh: 'GPU 微架构引擎',
    cycleHint: 'Cycle VGPR/HBM/SIMT stalls',
    cycleHintZh: '周期级 VGPR/HBM/SIMT 停顿仿真',
  },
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
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  issues: ValidationIssue[];
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  preflightReport?: ImagePreflightReport | null;
  preflightLoading?: boolean;
  allowMissingOpsConfirmed?: boolean;
  expandTier2Signal?: number;
  onToggleAllowMissingOps?: (allowed: boolean) => void;
  onRefreshPreflight?: () => void;
  onConfigChange: (next: SimulationRequest) => void;
  onResetDefaults: () => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
}

export const SimulatorConfigPanel: React.FC<SimulatorConfigPanelProps> = ({
  catalog,
  config,
  profileDefaults,
  issues,
  loading,
  elapsedS,
  progress,
  preflightReport = null,
  preflightLoading = false,
  allowMissingOpsConfirmed = false,
  expandTier2Signal = 0,
  onToggleAllowMissingOps,
  onRefreshPreflight,
  onConfigChange,
  onResetDefaults,
  onRun,
  onCancel,
}) => {
  const { isZh, t } = useI18n();
  const [activeLayer, setActiveLayer] = useState<ConfigLayerTab>('l4');
  const [imageCatalogs, setImageCatalogs] = useState<ImageCatalogSummary[]>([]);
  const [imageCatalogNonce, setImageCatalogNonce] = useState(0);
  const [concText, setConcText] = useState(config.concurrencies.join(', '));
  const [qpsText, setQpsText] = useState(
    (config.qps_points && config.qps_points.length > 0 ? config.qps_points : [config.qps]).join(', ')
  );

  useEffect(() => {
    if (expandTier2Signal > 0) {
      setActiveLayer('l4');
    }
  }, [expandTier2Signal]);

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

  const setLayerMode = (key: keyof ModuleModes, mode: LayerMode) => {
    onConfigChange({
      ...config,
      modes: { ...config.modes, [key]: mode },
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (blocking) return;
    onRun(config);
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
          <h2 className="text-sm font-semibold text-slate-900">
            {t('4-Layer Parameter Console (L4–L1)', '4 层参数配置控制台 (L4–L1)')}
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {config.input_source === 'public'
              ? t('Public benchmark profile aligned with imported image catalog', '公开基准配置（默认与已导入镜像资产保持一致）')
              : t('Custom environment & workload sweep (trend-only, no public baseline)', '自定义环境与负载扫描（纯趋势仿真，无公开基线）')}
          </p>
        </div>
        <button
          type="button"
          onClick={onResetDefaults}
          title={t('Reset all 4 layers to defaults', '重置全部 4 层参数为默认值')}
          className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded-md whitespace-nowrap"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          {t('Reset', '重置')}
        </button>
      </div>

      {/* 4-Layer Submenu Navigation (L4 Merged with Global -> L3 -> L2 -> L1) */}
      <div
        role="tablist"
        aria-label={t('Simulation configuration layers', '仿真配置分层')}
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
              <span>{isZh ? tab.labelZh : tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* Layer Form Body */}
      <div className="p-5 space-y-4">
        {/* ======================== TAB 1: L4 UNIFIED (IMAGE + GLOBAL + SERVING) ======================== */}
        {activeLayer === 'l4' && (
          <div className="space-y-5">
            {/* Offline Docker Image Import & Missing-Op Guard + Inline Tier-2 Extraction */}
            <L4ImageImportSection
              imageCatalogs={imageCatalogs}
              activeCatalogId={config.image_catalog_id ?? ''}
              targetArch={config.gpu}
              preflightReport={preflightReport}
              preflightLoading={preflightLoading}
              allowMissingOpsConfirmed={allowMissingOpsConfirmed}
              expandTier2Signal={expandTier2Signal}
              onSelectCatalog={(catalogId) =>
                onConfigChange({ ...config, image_catalog_id: catalogId })
              }
              onRefreshCatalogs={() => setImageCatalogNonce((n) => n + 1)}
              onRefreshPreflight={() => onRefreshPreflight?.()}
              onToggleAllowMissingOps={(allowed) => onToggleAllowMissingOps?.(allowed)}
            />

            {/* Global System, Benchmark Profile, Model & Fidelity Matrix */}
            <div className="space-y-4">
            {/* Input Source Switch: Public Profile vs Custom Environment */}
            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                {t('Simulation Input Source', '仿真输入来源')}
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
                  {t('Public Profile', '公开基准配置')}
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
                  {t('Custom Environment', '自定义环境')}
                </button>
              </div>
            </div>

            {config.input_source === 'public' ? (
              <div>
                <label
                  htmlFor="sim-profile"
                  className="block text-xs font-medium text-slate-700 mb-1"
                >
                  {t('Public Benchmark Profile', '公开基准配置文件')}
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
                    Provenance: {selectedProfileObj.provenance.framework} ·{' '}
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
                    Base Serving Framework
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
                    Environment Label
                  </label>
                  <input
                    id="sim-custom-name"
                    type="text"
                    value={customProfile.display_name ?? ''}
                    onChange={(e) => updateCustomProfile({ display_name: e.target.value })}
                    placeholder="My 8x MI355X Cluster"
                    className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
                  />
                </div>
              </div>
            )}

            {/* Model & GPU */}
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="sim-model" className="block text-xs font-medium text-slate-700 mb-1">
                  {t('Target Model', '目标模型')}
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
                    {t('Target GPU', '目标 GPU')}
                  </label>
                  <button
                    type="button"
                    onClick={() => setActiveLayer('l1')}
                    className="text-[11px] font-medium text-slate-600 hover:text-slate-900 underline"
                  >
                    {config.gpu_arch_mode === 'custom'
                      ? t('Edit Custom GPU →', '编辑自定义 GPU →')
                      : t('Microarch & IO →', '微架构与互联 →')}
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
                      {t('Custom:', '自定义：')} {config.custom_gpu?.name || 'Custom GPU'} ({config.custom_gpu?.hbm_gb ?? 192}GB)
                    </option>
                  )}
                </select>
              </div>
            </div>

            {/* Parallelism, Weight Precision, KV Cache Dtype */}
            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label htmlFor="sim-parallel" className="block text-xs font-medium text-slate-700 mb-1">
                  {t('Parallelism', '并行切分')}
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
                  {t('Weight Precision', '权重精度')}
                </label>
                <select
                  id="sim-precision"
                  value={config.precision}
                  onChange={(e) =>
                    onConfigChange({ ...config, precision: e.target.value as PrecisionOption })
                  }
                  className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="auto">{t('auto (model/prof)', 'auto (随模型/配置)')}</option>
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
                  {t('KV Cache Dtype', 'KV 缓存精度')}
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

            {/* Per-Layer Fast vs Cycle Mode Matrix */}
            <div className="pt-3 border-t border-slate-100">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-medium text-slate-700">
                  {t('4-Layer Fidelity Matrix (Fast vs Cycle)', '4 层保真度矩阵（Fast 快速 vs Cycle 精确）')}
                </span>
                <span className="text-[11px] font-mono text-slate-500">
                  {Object.values(config.modes).filter((m) => m === 'cycle').length}/4 cycle
                </span>
              </div>
              <div className="divide-y divide-slate-100 border border-slate-200 rounded-md">
                {LAYER_META.map((item) => {
                  const val = config.modes[item.key];
                  const l1Bypassed =
                    item.key === 'microarch' && config.modes.kernel_isa === 'fast';
                  return (
                    <div
                      key={item.key}
                      className="px-3 py-2 flex items-center justify-between gap-2"
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-slate-900 flex items-center gap-1.5">
                          <span className="font-mono text-[11px] text-slate-500">{item.layer}</span>
                          <span>{isZh ? item.nameZh : item.name}</span>
                          {l1Bypassed && (
                            <span className="text-[10px] font-mono text-amber-700">
                              {t('· bypassed (L2=fast)', '· 旁路（L2=fast）')}
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-500 truncate">
                          {isZh ? item.cycleHintZh : item.cycleHint}
                        </div>
                      </div>
                      <div className="inline-flex rounded-md bg-slate-100 p-0.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => setLayerMode(item.key, 'fast')}
                          className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors ${
                            val === 'fast'
                              ? 'bg-white text-slate-900 shadow-xs'
                              : 'text-slate-500 hover:text-slate-900'
                          }`}
                        >
                          fast
                        </button>
                        <button
                          type="button"
                          onClick={() => setLayerMode(item.key, 'cycle')}
                          className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors ${
                            val === 'cycle'
                              ? 'bg-rose-700 text-white shadow-xs'
                              : 'text-slate-500 hover:text-slate-900'
                          }`}
                        >
                          cycle
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
            {/* Industry Multi-Dimensional Sweep Matrix ((ISL, OSL) Buckets + SLO Goodput) */}
            <div className="pt-3 border-t border-slate-100 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-700">
                  {t('Multi-Dimensional Workload Matrix (ISL / OSL Buckets)', '多维业务负载桶（ISL / OSL 长度组合）')}
                </span>
                <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                  {activeBuckets.length} {t(activeBuckets.length > 1 ? 'buckets' : 'bucket', '个桶')} ×{' '}
                  {config.workload_mode === 'closed-loop'
                    ? `${config.concurrencies.length} ${t('conc', '并发点')}`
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
                          Remove
                        </button>
                      )}
                    </div>
                  </div>
                ))}

              {/* Optional Custom (ISL, OSL) Bucket Adder (collapsed by default once presets are checked) */}
              {!showCustomBucketForm ? (
                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <span className="text-[11px] text-slate-500">
                    {t('Checked buckets above are ready to run.', '已勾选上方负载桶，可直接运行。')}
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
                    {t('Add Custom ISL/OSL', '添加自定义 ISL/OSL')}
                  </button>
                </div>
              ) : (
                <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md space-y-2">
                  <div className="flex items-end gap-1.5">
                    <div className="flex-1">
                      <label htmlFor="sys-add-isl" className="block text-[10px] text-slate-500 mb-0.5">
                        {t(`Custom ISL (${ISL_MIN}–${ISL_MAX.toLocaleString()})`, `自定义输入长度 ISL (${ISL_MIN}–${ISL_MAX.toLocaleString()})`)}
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
                        {t(`Custom OSL (${OSL_MIN}–${OSL_MAX.toLocaleString()})`, `自定义输出长度 OSL (${OSL_MIN}–${OSL_MAX.toLocaleString()})`)}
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
                      {t('Add', '添加')}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setShowCustomBucketForm(false);
                        setCustomBucketError(null);
                      }}
                      className="h-8 px-2 text-xs font-medium text-slate-600 hover:text-slate-900 bg-white border border-slate-300 rounded-md whitespace-nowrap"
                    >
                      {t('Cancel', '取消')}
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
                  <span>{t('Evaluate Production SLO Frontier (Goodput)', '评估线上 SLO 达标边界 (Goodput)')}</span>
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
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-100">
              <div>
                <div className="text-xs font-semibold text-slate-900">
                  {t('L3 Framework Graph Parameters', 'L3 框架计算图参数')}
                </div>
                <div className="text-[11px] text-slate-500">
                  {t(
                    'Scheduler policies, HBM headroom, HIP Graph capture, and launch/AST extraction.',
                    '调度策略、HBM 显存预留、HIP-Graph 捕获模式以及启动命令/AST 解析配置。'
                  )}
                </div>
              </div>
              <div className="inline-flex rounded-md bg-slate-100 p-0.5">
                {(['fast', 'cycle'] as LayerMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setLayerMode('framework_graph', m)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded ${
                      config.modes.framework_graph === m
                        ? m === 'cycle'
                          ? 'bg-rose-700 text-white'
                          : 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>

            {config.input_source === 'public' && (
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md flex items-center justify-between gap-3">
                <span className="text-xs text-slate-600">
                  {t('Using locked public profile', '当前锁定公开基准配置')}{' '}
                  <code className="font-mono text-slate-900">{config.profile}</code>
                  {t(
                    '. Edit any runtime field below to fork into Custom Environment mode.',
                    '。修改下方任意运行时参数将自动派生为自定义环境模式。'
                  )}
                </span>
                <button
                  type="button"
                  onClick={() => switchInputSource('custom')}
                  className="px-2.5 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap shrink-0"
                >
                  {t('Unlock Custom Edit', '解锁自定义编辑')}
                </button>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="l3-sched" className="block text-xs font-medium text-slate-700 mb-1">
                  Scheduler Policy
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
                  HIP Graph Mode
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
                  <option value="eager">eager (no graph)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label htmlFor="l3-chunk" className="block text-xs font-medium text-slate-700 mb-1">
                  Chunked Prefill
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
                  Max Running Req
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
                  KV Block Size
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
                  GPU Mem Util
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
                  KV Watermark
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
                  Act Headroom GB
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

            <div className="grid grid-cols-2 gap-3">
              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={customProfile.overlap_scheduler}
                  onChange={(e) => updateCustomProfile({ overlap_scheduler: e.target.checked })}
                  className="rounded border-slate-300"
                />
                Overlap Host Scheduler
              </label>
              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={customProfile.eplb_enabled}
                  onChange={(e) => updateCustomProfile({ eplb_enabled: e.target.checked })}
                  className="rounded border-slate-300"
                />
                EPLB Redundant Experts ({customProfile.eplb_num_redundant_experts})
              </label>
            </div>

            {/* L3 Launch Command & Strict Cycle Extraction */}
            <div className="pt-3 border-t border-slate-100 space-y-3">
              <div>
                <label htmlFor="l3-launch" className="block text-xs font-medium text-slate-700 mb-1">
                  Launch Command Override (<code className="font-mono text-[11px]">--launch-cmd</code>)
                </label>
                <textarea
                  id="l3-launch"
                  rows={2}
                  value={config.launch_cmd}
                  onChange={(e) => onConfigChange({ ...config, launch_cmd: e.target.value })}
                  placeholder="Optional: SGLANG_USE_AITER=1 python3 -m sglang.launch_server --tp-size 8 --mem-fraction-static 0.85 ..."
                  className="w-full px-2.5 py-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="l3-docker" className="block text-xs font-medium text-slate-700 mb-1">
                    Docker Image AST (<code className="font-mono text-[11px]">--from-docker</code>)
                  </label>
                  <input
                    id="l3-docker"
                    type="text"
                    value={config.from_docker}
                    onChange={(e) => onConfigChange({ ...config, from_docker: e.target.value })}
                    placeholder="Optional docker image tag"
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
                    placeholder="Optional workspace CSV path"
                    className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  />
                </div>
              </div>
              <div className="grid grid-cols-1 gap-2.5 pt-2 border-t border-slate-100">
                <div>
                  <label htmlFor="l3-dryrun-pack" className="block text-xs font-medium text-slate-700 mb-1">
                    Offline Dry-Run Pack Dir (<code className="font-mono text-[11px]">--dryrun-pack-dir</code>)
                  </label>
                  <input
                    id="l3-dryrun-pack"
                    type="text"
                    value={config.dryrun_pack_dir ?? ''}
                    onChange={(e) => onConfigChange({ ...config, dryrun_pack_dir: e.target.value })}
                    placeholder="Optional dir with sglang_exec_info.json + isa_path.json"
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
                    Enable PyTorch FakeTensor Dry-Run (<code className="font-mono text-[11px]">--enable-pytorch-dryrun</code>)
                  </span>
                </label>
              </div>
            </div>
          </div>
        )}

        {/* ======================== TAB 3: L2 KERNEL ISA ======================== */}
        {activeLayer === 'l2' && (
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-100">
              <div>
                <div className="text-xs font-semibold text-slate-900">
                  L2 Kernel ISA & Operator Oracle
                </div>
                <div className="text-[11px] text-slate-500">
                  Analytic rooflines (fast) vs real AMDGPU .co disassembly & cache (cycle).
                </div>
              </div>
              <div className="inline-flex rounded-md bg-slate-100 p-0.5">
                {(['fast', 'cycle'] as LayerMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setLayerMode('kernel_isa', m)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded ${
                      config.modes.kernel_isa === m
                        ? m === 'cycle'
                          ? 'bg-rose-700 text-white'
                          : 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>

            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md text-xs space-y-2">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="l2-image-catalog" className="font-medium text-slate-800">
                  Active Image Catalog / KernelStore (Non-Blocking)
                </label>
                <span className="font-mono text-[10px] text-slate-500">
                  {imageCatalogs.filter((c) => !c.is_builtin).length} uploaded
                </span>
              </div>
              <select
                id="l2-image-catalog"
                value={config.image_catalog_id ?? ''}
                onChange={(e) => onConfigChange({ ...config, image_catalog_id: e.target.value })}
                className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
              >
                <option value="">
                  Built-in 50 AITER .co Library ({catalog.kernels.gfx942_count} gfx942 · {catalog.kernels.gfx950_count} gfx950)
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
                const targetGfx = String(config.gpu || '').toLowerCase().includes('355') ? 'gfx950' : 'gfx942';
                const catGfx = String(selCat?.gfx_arch || '').toLowerCase();
                if (selCat && catGfx && !catGfx.includes(targetGfx)) {
                  return (
                    <div className="px-2.5 py-1.5 bg-amber-50 border border-amber-200 rounded text-[11px] text-amber-900 font-mono">
                      {t(
                        `Arch mismatch: active catalog is ${selCat.gfx_arch}, while target GPU expects ${targetGfx}. MORI/operator .co binaries will fall back.`,
                        `架构不匹配：当前镜像目录为 ${selCat.gfx_arch}，目标 GPU 需要 ${targetGfx}，MORI/算子 .co 将回退为合成轨迹。`
                      )}
                    </div>
                  );
                }
                return null;
              })()}
              <div className="font-mono text-[11px] text-slate-500 tabular-nums">
                Zero Docker blocking at simulation startup — resolves local .co binaries &amp; audits missing ops for Tier-2 backfill.
              </div>
            </div>

            <div>
              <label htmlFor="l2-manifest" className="block text-xs font-medium text-slate-700 mb-1">
                Kernel Manifest Path (<code className="font-mono text-[11px]">--manifest</code>)
              </label>
              <input
                id="l2-manifest"
                type="text"
                value={config.manifest_path}
                onChange={(e) => onConfigChange({ ...config, manifest_path: e.target.value })}
                placeholder="Default: modules/kernel_isa/assets/kernel_manifest.json"
                className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
              />
            </div>

            <div>
              <label htmlFor="l2-cache" className="block text-xs font-medium text-slate-700 mb-1">
                Persistent .co Oracle Cache JSON (<code className="font-mono text-[11px]">--cache-json</code>)
              </label>
              <input
                id="l2-cache"
                type="text"
                value={config.cache_json}
                onChange={(e) => onConfigChange({ ...config, cache_json: e.target.value })}
                placeholder="Default: shared tmp heterosim_web_oracle_cache.json"
                className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
              />
              <p className="text-[11px] text-slate-500 mt-1">
                Cache keys include fidelity, calibration signature, and kernel shape so Cycle runs accelerate dramatically on repeats.
              </p>
            </div>

            {/* Closed-Loop L2-IO & Co-Sim Engine */}
            <div className="pt-3 border-t border-slate-100 space-y-3">
              <div>
                <div className="text-xs font-semibold text-slate-800">
                  Closed-Loop L2-IO &amp; Compute/IO Co-Sim
                </div>
                <div className="text-[11px] text-slate-500">
                  Feeds L2-IO collective latency and optional compute/comm overlap directly into L4 serving step latency.
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label htmlFor="l2-io-mode" className="block text-xs font-medium text-slate-700 mb-1">
                    Collective IO Mode (<code className="font-mono text-[11px]">--io-mode</code>)
                  </label>
                  <select
                    id="l2-io-mode"
                    value={config.io_mode ?? 'scalar'}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        io_mode: e.target.value as SimulationRequest['io_mode'],
                      })
                    }
                    className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  >
                    <option value="scalar">scalar (fast α-β)</option>
                    <option value="flow">flow (L2-IO ring/tree)</option>
                    <option value="packet">packet (flit/credit DES)</option>
                    <option value="microarch">microarch (8-rank C++ full-mesh)</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="l2-io-algo" className="block text-xs font-medium text-slate-700 mb-1">
                    Collective Algo (<code className="font-mono text-[11px]">--io-algo</code>)
                  </label>
                  <select
                    id="l2-io-algo"
                    value={config.io_algo ?? 'auto'}
                    onChange={(e) => onConfigChange({ ...config, io_algo: e.target.value })}
                    className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                  >
                    <option value="auto">auto</option>
                    <option value="ring">ring</option>
                    <option value="tree">tree</option>
                    <option value="rhd">rhd</option>
                    <option value="oneshot">oneshot</option>
                    <option value="twoshot">twoshot</option>
                    <option value="hierarchical">hierarchical</option>
                    <option value="sharp">sharp</option>
                    <option value="autotune">autotune</option>
                  </select>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    id="l2-enable-cosim"
                    type="checkbox"
                    checked={Boolean(config.enable_cosim)}
                    onChange={(e) => onConfigChange({ ...config, enable_cosim: e.target.checked })}
                    className="rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                  />
                  <span>Enable Compute/IO Co-Sim</span>
                </label>
                <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    id="l2-fabric-topo"
                    type="checkbox"
                    checked={Boolean(config.fabric_topology)}
                    onChange={(e) =>
                      onConfigChange({ ...config, fabric_topology: e.target.checked })
                    }
                    className="rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                  />
                  <span>Switch-Aware Fabric Topology</span>
                </label>
              </div>
            </div>

            {/* Full Cycle Strict Trace & Stage 3.5 Microscope */}
            <div className="pt-3 border-t border-slate-100 space-y-2.5">
              <div>
                <div className="text-xs font-semibold text-slate-800">
                  {t('Full-Cycle Deep Trace & Microscope (Stage 3.5)', 'Full-Cycle 深度追溯与微观显微镜 (Stage 3.5)')}
                </div>
                <div className="text-[11px] text-slate-500">
                  {t(
                    'Controls all-loop .co HTR tracing, strict L4→L1 provenance, and 4b/4c/4d microarch + 8-rank IO studies.',
                    '控制 .co 全循环指令追踪、严格 L4→L1 闭环追溯以及 4b/4c/4d 微架构与 8 卡 IO 显微镜产物。'
                  )}
                </div>
              </div>
              <div className="space-y-2">
                <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    id="l2-strict-layer-trace"
                    type="checkbox"
                    checked={Boolean(config.strict_layer_trace)}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        strict_layer_trace: e.target.checked,
                        ...(e.target.checked ? { with_microscope: true } : {}),
                      })
                    }
                    className="mt-0.5 rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                  />
                  <span>
                    <strong className="font-medium text-slate-900">
                      {t('Strict Layer Trace', '严格逐层闭环追溯')}
                    </strong>{' '}
                    <code className="font-mono text-[10px] text-slate-500">--strict-layer-trace</code>
                  </span>
                </label>
                <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    id="l2-with-microscope"
                    type="checkbox"
                    checked={Boolean(config.with_microscope)}
                    onChange={(e) =>
                      onConfigChange({ ...config, with_microscope: e.target.checked })
                    }
                    className="mt-0.5 rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                  />
                  <span>
                    <strong className="font-medium text-slate-900">
                      {t('Stage 3.5 Microscope (4b/4c/4d + Perfetto)', '开启微观显微镜 (4b/4c/4d + Perfetto)')}
                    </strong>{' '}
                    <code className="font-mono text-[10px] text-slate-500">--with-microscope</code>
                  </span>
                </label>
                <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer select-none">
                  <input
                    id="l2-all-loops"
                    type="checkbox"
                    checked={Boolean(config.all_loops)}
                    onChange={(e) =>
                      onConfigChange({ ...config, all_loops: e.target.checked })
                    }
                    className="mt-0.5 rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                  />
                  <span>
                    <strong className="font-medium text-slate-900">
                      {t('All-Loops .co HTR Tracing', '全循环 .co HTR 精确追踪')}
                    </strong>{' '}
                    <code className="font-mono text-[10px] text-slate-500">--all-loops</code>
                  </span>
                </label>
              </div>
            </div>

            {/* Stage 4e: Arbitrary N-GPU Cross-Layer Continuous Real .co Lockstep */}
            <div className="pt-3 border-t border-slate-100 space-y-2.5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-xs font-semibold text-slate-800">
                    {t(
                      'Stage 4e · Closed-Loop Cross-Layer Real .co Lockstep (L4 → L1)',
                      'Stage 4e · 跨整层全载荷真实 .co 连续锁步（闭环接入 L4）'
                    )}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {t(
                      'Runs inside L4 Serving · L2/L1 .co microarch to feed real cross-layer L2/MALL cache residency and multi-GPU barrier arrival skew back into final TTFT / TPOT / Throughput (replaces heuristic L2 bonus with zero double-counting).',
                      '直接嵌入 L4 Serving · L2/L1 .co 微架构闭环执行，将实测跨层 L2/MALL 缓存驻留与多卡到达偏斜回灌至最终 TTFT / TPOT / 吞吐结果（自动剥离启发式 L2 折扣，杜绝重复计费）。'
                    )}
                  </div>
                </div>
              </div>

              <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer select-none">
                <input
                  id="l2-lockstep-layer"
                  type="checkbox"
                  checked={Boolean(config.lockstep_layer)}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      lockstep_layer: e.target.checked,
                    })
                  }
                  className="mt-0.5 rounded border-slate-300 text-rose-700 focus:ring-rose-500"
                />
                <span>
                  <strong className="font-medium text-slate-900">
                    {t('Enable Closed-Loop N-GPU Cross-Layer Real .co Lockstep', '启用任意 N 卡跨整层真实 .co 闭环锁步')}
                  </strong>{' '}
                  <code className="font-mono text-[10px] text-slate-500">--lockstep-layer</code>
                </span>
              </label>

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
                        label: t(
                          `L0 Dense + L${layerProfile.denseLayers} MoE`,
                          `L0 Dense + L${layerProfile.denseLayers} MoE`
                        ),
                        spec: `0,${layerProfile.denseLayers}`,
                      },
                      {
                        label: t(
                          `L0–L${layerProfile.denseLayers - 1} + L${layerProfile.denseLayers}`,
                          `L0–L${layerProfile.denseLayers - 1} + L${layerProfile.denseLayers}`
                        ),
                        spec: `0-${layerProfile.denseLayers - 1},${layerProfile.denseLayers}`,
                      },
                      {
                        label: t(
                          `First + Mid + Last (L0, L${layerProfile.denseLayers}, L${layerProfile.totalLayers - 1})`,
                          `首/中/尾层 (L0, L${layerProfile.denseLayers}, L${layerProfile.totalLayers - 1})`
                        ),
                        spec: `0,${layerProfile.denseLayers},${layerProfile.totalLayers - 1}`,
                      },
                    ]
                  : [
                      {
                        label: t('First + Last', `首尾层 (L0, L${layerProfile.totalLayers - 1})`),
                        spec: `0,${layerProfile.totalLayers - 1}`,
                      },
                      {
                        label: t('First 4 Layers (L0-L3)', '前 4 层 (L0-L3)'),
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
                          {t('1. GPU Scale & Topology', '1. 锁步 GPU 数量与互联拓扑')}{' '}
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
                          <span>{t('Override global GPU count', '自定义覆盖卡数')}</span>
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
                              ? t('Custom override active', '已启用自定义卡数覆盖')
                              : t(globalGpu.sourceLabelEn, globalGpu.sourceLabelZh)}
                          </span>
                        </div>
                        <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                          {t(effectiveTopo.topologyLabelEn, effectiveTopo.topologyLabelZh)}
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
                            aria-label={t('Custom lockstep GPU count', '自定义锁步卡数')}
                            className="w-20 h-7 px-2 text-xs font-mono bg-white border border-slate-300 rounded tabular-nums"
                          />
                        </div>
                      )}
                    </div>

                    {/* 2. Model-Aware Layer Selection (Dense vs MoE heterogeneity) */}
                    <div className="pt-3 border-t border-slate-200/80 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-slate-800">
                          {t('2. Target Model Layers to Simulate', '2. 精仿目标层选择（支持异构层与全层）')}{' '}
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
                            ? t(
                                `Representative (${layerProfile.representativeLayers.map((l) => `L${l.index}`).join('+')})`,
                                `代表性异构层 (${layerProfile.representativeLayers.map((l) => `L${l.index}`).join('+')})`
                              )
                            : t('Single Representative Layer (L0)', '代表性单层 (L0)')}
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
                          {t(`All ${layerProfile.totalLayers} Layers`, `全部 ${layerProfile.totalLayers} 层`)}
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
                              {t(`Dense Only (${layerProfile.denseLayers}L)`, `仅 Dense 层 (${layerProfile.denseLayers}层)`)}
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
                              {t(`MoE Only (${layerProfile.moeLayers}L)`, `仅 MoE 层 (${layerProfile.moeLayers}层)`)}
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
                          {t('Custom Indices', '自定义层索引')}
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
                              {t(
                                `Ignored out-of-range/invalid layer tokens (valid 0–${layerProfile.totalLayers - 1}): ${parsedLayers.invalidTokens.join(', ')}`,
                                `已忽略越界或无效层号（有效范围 0–${layerProfile.totalLayers - 1}）：${parsedLayers.invalidTokens.join(', ')}`
                              )}
                            </div>
                          )}
                        </div>
                      )}

                      {/* Live Selected Layers Summary */}
                      <div
                        data-testid="lockstep-layers-summary"
                        className="px-3 py-2 bg-white border border-slate-200 rounded text-[11px] font-mono text-slate-700 flex flex-wrap items-center justify-between gap-2"
                      >
                        <span>{t(parsedLayers.summaryEn, parsedLayers.summaryZh)}</span>
                        <span className="text-slate-500 tabular-nums">
                          {parsedLayers.selectedLayers.length * 5}{' '}
                          {t('continuous .co kernels', '个连续 .co 算子')}
                        </span>
                      </div>
                    </div>

                    {/* 3. Phase Scope & Optional rocprofv3 VA Override */}
                    <div className="pt-3 border-t border-slate-200/80 grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                      <div>
                        <label htmlFor="l2-lockstep-scope" className="block text-xs font-medium text-slate-700 mb-1">
                          {t('Phase Scope', '仿真阶段')}{' '}
                          <code className="font-mono text-[10px] text-slate-500">--lockstep-scope</code>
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
                          <option value="decode">decode ({t('Decode Phase', 'Decode 阶段')})</option>
                          <option value="prefill">prefill ({t('Prefill Phase', 'Prefill 阶段')})</option>
                          <option value="both">both ({t('Decode + Prefill', 'Decode + Prefill')})</option>
                        </select>
                      </div>
                      <div>
                        <label htmlFor="l2-lockstep-addr-trace" className="block text-xs font-medium text-slate-700 mb-1">
                          {t('rocprofv3 VA Override', 'rocprofv3 地址覆盖')}{' '}
                          <code className="font-mono text-[10px] text-slate-500">--lockstep-addr-trace</code>
                        </label>
                        <input
                          id="l2-lockstep-addr-trace"
                          type="text"
                          value={config.lockstep_addr_trace ?? ''}
                          onChange={(e) =>
                            onConfigChange({ ...config, lockstep_addr_trace: e.target.value })
                          }
                          placeholder={t('Optional rocprofv3 JSON/CSV path', '可选 rocprofv3 JSON/CSV 路径')}
                          className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                        />
                      </div>
                    </div>
                  </div>
                );
              })()}
            </div>

            {/* Cross-Operator Memory & Multi-Stream Physics */}
            <div className="pt-3 border-t border-slate-100 space-y-2.5">
              <div className="text-xs font-semibold text-slate-800">
                Cross-Operator Memory &amp; Stream Physics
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
                  <span>L2/MALL Warm Residency</span>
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
                  <span>Multi-Stream Overlap</span>
                </label>
              </div>
              <div>
                <label htmlFor="l2-addrstream" className="block text-xs font-medium text-slate-700 mb-1">
                  L1-MemIO Addrstream JSON (<code className="font-mono text-[11px]">--addrstream-path</code>)
                </label>
                <input
                  id="l2-addrstream"
                  type="text"
                  value={config.addrstream_path ?? ''}
                  onChange={(e) => onConfigChange({ ...config, addrstream_path: e.target.value })}
                  placeholder="Optional HTR / addrstream JSON trace path"
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
                />
              </div>
            </div>
          </div>
        )}

        {/* ======================== TAB 4: L1 MICROARCH (COMPUTE + IO + FLAGS) ======================== */}
        {activeLayer === 'l1' && (
          <L1MicroarchConfigSection
            catalog={catalog}
            config={config}
            onConfigChange={onConfigChange}
            onSetMicroarchMode={(m) => setLayerMode('microarch', m)}
          />
        )}

        {/* ======================== L4 SERVING WORKLOAD SECTION (MERGED IN L4 TAB) ======================== */}
        {activeLayer === 'l4' && (
          <div className="pt-5 border-t border-slate-200 space-y-4">
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-100">
              <div>
                <div className="text-xs font-semibold text-slate-900">
                  {t('L4 Serving Engine & Business Workload', 'L4 推理服务引擎与业务负载')}
                </div>
                <div className="text-[11px] text-slate-500">
                  {t(
                    'Cycle DES models queueing, chunked prefill, preemption, and HIP graph misses.',
                    'Cycle (DES) 模式精确仿真请求排队、分块 Prefill、显存抢占与 HIP-Graph 未命中开销。'
                  )}
                </div>
              </div>
              <div className="inline-flex rounded-md bg-slate-100 p-0.5">
                {(['fast', 'cycle'] as LayerMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setLayerMode('serving', m)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded ${
                      config.modes.serving === m
                        ? m === 'cycle'
                          ? 'bg-rose-700 text-white'
                          : 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500'
                    }`}
                  >
                    {m === 'cycle' ? 'cycle (DES)' : 'fast'}
                  </button>
                ))}
              </div>
            </div>

            {/* Deployment Architecture (Colocated vs PD Disaggregated) */}
            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                {t('Deployment Architecture', '推理部署架构')}
              </span>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                {(
                  [
                    { id: 'colocated', label: t('Colocated (Unified Pool)', '同机混部 (Colocated)') },
                    { id: 'pd_disaggregated', label: t('PD Disaggregated (Multi-Node)', 'PD 分离部署 (多机)') },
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
                  <div className="grid grid-cols-[78px_78px_1fr] gap-2">
                    <div>
                      <label htmlFor="l4-p-inst" className="block text-[11px] font-medium text-slate-700 mb-1">
                        Prefill Nodes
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
                        Decode Nodes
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
                        KV Transfer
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
                        <option value="layer_pipelined">layer_pipelined</option>
                        <option value="blocking">blocking</option>
                      </select>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label htmlFor="l4-p-par" className="block text-[11px] font-medium text-slate-700 mb-1">
                        Prefill Parallel (optional)
                      </label>
                      <input
                        id="l4-p-par"
                        type="text"
                        value={config.prefill_parallel ?? ''}
                        onChange={(e) =>
                          onConfigChange({ ...config, prefill_parallel: e.target.value })
                        }
                        placeholder="Default: active parallel"
                        className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded"
                      />
                    </div>
                    <div>
                      <label htmlFor="l4-d-par" className="block text-[11px] font-medium text-slate-700 mb-1">
                        Decode Parallel (optional)
                      </label>
                      <input
                        id="l4-d-par"
                        type="text"
                        value={config.decode_parallel ?? ''}
                        onChange={(e) =>
                          onConfigChange({ ...config, decode_parallel: e.target.value })
                        }
                        placeholder="Default: active parallel"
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
                {t('Workload Mode', '流量到达模式')}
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
                      ? t('Closed-Loop (Concurrency)', '闭环并发 (Concurrency)')
                      : t('Open-Loop (Poisson QPS)', '开环到达 (Poisson QPS)')}
                  </button>
                ))}
              </div>
            </div>

            {config.workload_mode === 'closed-loop' ? (
              <div>
                <label htmlFor="l4-conc" className="block text-xs font-medium text-slate-700 mb-1">
                  {t('Concurrency Sweep Points (comma-separated)', '并发扫描点（逗号分隔）')}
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
                  {t('Offered QPS Sweep Points (req/s, comma-separated for trend)', '到达速率 QPS 扫描点（req/s，逗号分隔）')}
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

            {activeBuckets.length > 1 ? (
              <div className="grid grid-cols-3 gap-2.5 items-end">
                <div className="col-span-2 p-2.5 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-slate-700">
                      ISL / OSL Matrix ({activeBuckets.length} buckets)
                    </span>
                    <span className="text-[11px] font-mono text-slate-500 whitespace-nowrap">
                      {t('Configured above in L4', '已在上方负载桶配置')}
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] font-mono text-slate-600 tabular-nums truncate">
                    {activeBuckets.map((b) => `${b.isl}/${b.osl}`).join(' · ')}
                  </div>
                </div>
                <div>
                  <label htmlFor="l4-dist" className="block text-xs font-medium text-slate-700 mb-1">
                    Length Dist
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
                    Input (ISL)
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
                    Output (OSL)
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
                    Length Dist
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
                  MTP Draft K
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
                  MTP Alpha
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
                  Prefix Hit Rate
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
                <label htmlFor="l4-nreq" className="block text-xs font-medium text-slate-700 mb-1">
                  Requests (0=auto)
                </label>
                <input
                  id="l4-nreq"
                  type="number"
                  min={0}
                  max={10000}
                  value={config.num_requests}
                  onChange={(e) =>
                    onConfigChange({ ...config, num_requests: safeParseInt(e.target.value, 0) })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l4-warmup" className="block text-xs font-medium text-slate-700 mb-1">
                  Warmup Reqs
                </label>
                <input
                  id="l4-warmup"
                  type="number"
                  min={0}
                  max={5000}
                  value={config.warmup_reqs ?? 0}
                  onChange={(e) =>
                    onConfigChange({ ...config, warmup_reqs: safeParseInt(e.target.value, 0) })
                  }
                  className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l4-seed" className="block text-xs font-medium text-slate-700 mb-1">
                  RNG Seed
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
            </div>
          </div>
        )}

        {/* ======================== PRE-RUN CONSISTENCY & CONFLICT CHECKER ======================== */}
        <div className="pt-3 border-t border-slate-200 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-800">
              {t('Pre-Run Consistency Check', '运行前一致性与物理可行性校验')}
            </span>
            <span className="font-mono text-[11px] text-slate-600 tabular-nums">
              {errorCount > 0
                ? t(`${errorCount} error(s) · ${warnCount} warning(s)`, `${errorCount} 项错误 · ${warnCount} 项警告`)
                : warnCount > 0
                  ? t(`Ready · ${warnCount} warning(s)`, `就绪 · ${warnCount} 项警告`)
                  : t('All parameters consistent', '所有参数校验一致')}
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
                            ? t('PHYSICAL INFEASIBLE', '物理不可行')
                            : issue.category === 'simulator_limit'
                              ? t('SIMULATOR LIMIT', '仿真器边界')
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
      </div>
    </form>
  );
};
