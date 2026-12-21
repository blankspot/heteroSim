import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Eye,
  FolderOpen,
  GitBranch,
  Play,
  Square,
  Terminal,
} from 'lucide-react';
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
import type {
  ApiErrorState,
  ArtifactEntry,
  CatalogResponse,
  JobProgress,
  KvDtypeOption,
  L1MicroarchRequest,
  L1StandaloneResponse,
  L1TracePreset,
  L2KernelRequest,
  L2StandaloneResponse,
  L3FrameworkRequest,
  L3StandaloneResponse,
  L4ServingRequest,
  L4StandaloneResponse,
  LayerMode,
  LaunchGeometry,
  PrecisionOption,
  SimulationRequest,
} from '../types';
import { cancelBackendJob, runAsyncJob, useElapsedSeconds } from '../utils/asyncJobs';
import { formatL1Cli, formatL2Cli, formatL3Cli, formatL4Cli } from '../utils/cliCodec';
import {
  computeHbmBreakdown,
  formatCompactTokens,
  formatFixed,
  parseConcurrencies,
  summarizeSweep,
} from '../utils/simFormat';
import {
  formatCompactCount,
  formatGridBlockSummary,
  sortRows,
  toggleSort,
  type SortState,
} from '../utils/tableSort';
import {
  DEFAULT_CUSTOM_PROFILE,
  profileEntryToCustomOverrides,
} from './SimulatorConfigPanel';
import { ArtifactInspectorModal } from './ArtifactInspectorModal';
import { DryRunPackPanel } from './DryRunPackPanel';
import { FrameworkGraphsPanel } from './FrameworkGraphsPanel';
import { KernelCfgModal, KernelCfgPanel } from './KernelCfgPanel';
import { L1FabricTelemetryPanel } from './L1FabricTelemetryPanel';
import { SortableTh } from './SortableTh';
import { useI18n } from '../i18n/I18nContext';

export type StandaloneLayerId = 'l1' | 'l2' | 'l3' | 'l4';

interface StandaloneLayersViewProps {
  catalog: CatalogResponse;
  activeLayer: StandaloneLayerId;
  onActiveLayerChange: (layer: StandaloneLayerId) => void;
  initialBundlePath?: string;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
}

const LAYER_TABS: Array<{
  id: StandaloneLayerId;
  short: string;
  label: string;
  labelZh: string;
  desc: string;
  descZh: string;
}> = [
  {
    id: 'l4',
    short: 'L4',
    label: 'Serving Engine',
    labelZh: '推理服务引擎',
    desc: 'Business traffic, DES/Steady-State batching & KV SLOs',
    descZh: '业务流量、DES/稳态批处理调度与 KV Cache SLO 仿真',
  },
  {
    id: 'l3',
    short: 'L3',
    label: 'Framework Graph',
    labelZh: '框架计算图',
    desc: 'SGLang/vLLM AST, HBM budget & execution DAG',
    descZh: 'SGLang/vLLM 启动参数解析、HBM 预算与执行 DAG 构建',
  },
  {
    id: 'l2',
    short: 'L2',
    label: 'Kernel ISA & I/O',
    labelZh: '算子 ISA 与 I/O',
    desc: 'Operator .co oracle, S3 Comm IR, L2-IO & CFG',
    descZh: '算子 .co 二进制选核、S3 通信 IR、L2-IO 集合通信与 CFG',
  },
  {
    id: 'l1',
    short: 'L1',
    label: 'Microarch',
    labelZh: 'GPU 微架构',
    desc: 'C++17 GPU CU pipeline, cache/HBM, SDMA & Fabric',
    descZh: 'C++17 CU 流水线、多级缓存/HBM、SDMA 与互联 Fabric',
  },
];

const L1_ARCHS = [
  'mi300x-hf',
  'mi300x-8g',
  'mi325x-hf',
  'mi325x-8g',
  'mi350x-hf',
  'mi350x-8g',
  'mi355x-hf',
  'mi355x-8g',
  'mi300x',
  'mi325x',
  'mi350x',
  'mi355x',
  'toy',
];

const L1_WORKLOADS = [
  { id: 'moe-decode', label: 'MoE Decode (Sparse Experts)' },
  { id: 'moe-prefill', label: 'MoE Prefill (Compute Dense)' },
  { id: 'mla', label: 'MLA Attention (DeepSeek)' },
  { id: 'fmha', label: 'FlashAttention / FMHA' },
  { id: 'attn', label: 'Standard Attention' },
  { id: 'gemm', label: 'FP8 / BF16 GEMM' },
  { id: 'moe', label: 'MoE Combined' },
];

const L1_TRACE_PRESET_OPTIONS: Array<{ id: L1TracePreset; label: string }> = [
  { id: 'none', label: 'None (Use Built-in Workload or Custom Path)' },
  { id: 'peer_remote', label: 'P0/P1 Demo: Peer Remote LD/ST + ADDRSTREAM' },
  { id: 'if_atomic', label: 'P2 Demo: IF System-Scope Atomic RMW & Capability' },
  { id: 'sdma_signal', label: 'P3-A Demo: Async SDMA Remote Put + Signal Wait' },
];

const L2_OPERATOR_BACKENDS = [
  'auto',
  'atom',
  'aiter',
  'mori',
  'rccl',
  'hip',
  'tilelang',
  'hipblaslt',
  'flash_attn_rocm',
  'triton_amd',
  'pytorch',
];

const IO_COLLECTIVES = [
  'allreduce',
  'alltoall',
  'allgather',
  'reducescatter',
  'sendrecv',
  'broadcast',
  'barrier',
  'pd_kv_transfer',
];

const IO_ALGOS = [
  'auto',
  'oneshot',
  'twoshot',
  'ring',
  'tree',
  'rhd',
  'hierarchical',
  'sharp',
  'direct',
  'pairwise',
  'flat',
];

function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '0 B';
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

function ModeToggle({
  value,
  onChange,
  cycleLabel = 'cycle',
  fastLabel = 'fast',
}: {
  value: LayerMode;
  onChange: (m: LayerMode) => void;
  cycleLabel?: string;
  fastLabel?: string;
}) {
  return (
    <div className="inline-flex rounded border border-slate-200 bg-slate-50 p-0.5 text-xs">
      <button
        type="button"
        onClick={() => onChange('fast')}
        className={`px-2.5 py-1 rounded font-mono transition-colors ${
          value === 'fast'
            ? 'bg-slate-900 text-white font-semibold'
            : 'text-slate-600 hover:text-slate-900'
        }`}
      >
        {fastLabel}
      </button>
      <button
        type="button"
        onClick={() => onChange('cycle')}
        className={`px-2.5 py-1 rounded font-mono transition-colors ${
          value === 'cycle'
            ? 'bg-rose-700 text-white font-semibold'
            : 'text-slate-600 hover:text-slate-900'
        }`}
      >
        {cycleLabel}
      </button>
    </div>
  );
}

function ArtifactsStrip({
  artifactDir,
  artifacts,
  onInspect,
}: {
  artifactDir: string;
  artifacts: ArtifactEntry[];
  onInspect: (art: ArtifactEntry) => void;
}) {
  const { t } = useI18n();
  const [copiedDir, setCopiedDir] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const handleCopyDir = () => {
    void navigator.clipboard?.writeText(artifactDir).then(() => {
      setCopiedDir(true);
      window.setTimeout(() => setCopiedDir(false), 1500);
    });
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-4 py-3 flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-2 min-w-0 text-left hover:text-slate-900"
        >
          {expanded ? (
            <ChevronDown className="w-4 h-4 text-slate-500 shrink-0" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-500 shrink-0" />
          )}
          <FolderOpen className="w-4 h-4 text-slate-500 shrink-0" />
          <span className="text-xs font-semibold text-slate-800 whitespace-nowrap">
            {t(`Saved Artifacts (${artifacts.length})`, `已保存产物 (${artifacts.length})`)}
          </span>
          <code className="text-xs font-mono text-slate-500 truncate">{artifactDir}</code>
        </button>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={handleCopyDir}
            className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors whitespace-nowrap"
          >
            {copiedDir ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
            {copiedDir ? t('Copied', '已复制') : t('Copy Dir', '复制目录')}
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="h-7 px-2.5 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded transition-colors whitespace-nowrap"
          >
            {expanded ? t('Hide Files', '收起文件') : t('Show Files', '展开文件')}
          </button>
        </div>
      </div>
      {expanded && (
        <div className="p-4 pt-3 border-t border-slate-100 grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2">
          {artifacts.map((art) => (
            <div
              key={art.rel_path}
              className="border border-slate-200 rounded-md p-2.5 flex items-center justify-between gap-2 hover:border-slate-300 transition-colors"
            >
              <div className="min-w-0">
                <div className="text-xs font-mono font-medium text-slate-900 truncate">
                  {art.name}
                </div>
                <div className="text-[11px] text-slate-500 truncate">{art.description}</div>
                <div className="text-[11px] font-mono text-slate-400 mt-0.5 tabular-nums">
                  {formatBytes(art.size_bytes)}
                </div>
              </div>
              <button
                type="button"
                onClick={() => onInspect(art)}
                className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded shrink-0 whitespace-nowrap"
              >
                <Eye className="w-3.5 h-3.5" />
                {t('Inspect', '查看')}
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function CliPreviewBar({ command }: { command: string }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const handleCopy = () => {
    void navigator.clipboard?.writeText(command).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
  };
  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-3.5 py-2 flex items-center justify-between gap-3">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-2 text-xs font-medium text-slate-700 hover:text-slate-900 min-w-0"
        >
          <Terminal className="w-3.5 h-3.5 text-slate-500 shrink-0" />
          <span className="whitespace-nowrap">{t('Power-User CLI', '高阶命令行 CLI')}</span>
          <span className="text-slate-400 hidden sm:inline truncate font-mono text-[11px]">
            {expanded
              ? t('Hide command', '收起命令')
              : t('Click to inspect exact module command', '点击展开当前模块完整 CLI 命令')}
          </span>
        </button>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={handleCopy}
            className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded transition-colors whitespace-nowrap"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? t('Copied', '已复制') : t('Copy CLI', '复制 CLI')}
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="h-7 px-2 inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded transition-colors whitespace-nowrap"
          >
            <span>{expanded ? t('Hide', '收起') : t('Show', '展开')}</span>
            {expanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>
      {expanded && (
        <div className="bg-slate-900 text-slate-100 px-3.5 py-2.5 border-t border-slate-800">
          <code className="text-xs font-mono text-slate-100 break-all select-all">{command}</code>
        </div>
      )}
    </div>
  );
}

function useStandaloneRunner<TRes>() {
  const [data, setData] = useState<TRes | null>(null);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<JobProgress | null>(null);
  const [error, setError] = useState<ApiErrorState | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const jobIdRef = useRef<string | null>(null);
  const seqRef = useRef(0);
  const elapsedS = useElapsedSeconds(loading);

  const cancel = useCallback(() => {
    cancelBackendJob(jobIdRef.current);
    jobIdRef.current = null;
    abortRef.current?.abort();
    abortRef.current = null;
    seqRef.current += 1;
    setLoading(false);
    setProgress(null);
  }, []);

  const run = useCallback(async (endpoint: string, body: unknown, initialStage: string) => {
    cancelBackendJob(jobIdRef.current);
    jobIdRef.current = null;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const seq = ++seqRef.current;

    setLoading(true);
    setError(null);
    setProgress({ stage: initialStage, sim_calls: 0, cache_hits: 0 });
    try {
      const outcome = await runAsyncJob<TRes>({
        endpoint,
        body,
        signal: ctrl.signal,
        onJobStarted: (id) => {
          if (seq === seqRef.current) jobIdRef.current = id;
        },
        onProgress: (p) => {
          if (seq === seqRef.current) setProgress(p);
        },
      });
      if (seq !== seqRef.current) return;
      if (!outcome.ok) {
        if (!outcome.cancelled) setError(outcome.error);
        return;
      }
      setData(outcome.data);
    } catch (err) {
      if (seq !== seqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setError({ message: err instanceof Error ? err.message : 'Layer execution failed' });
    } finally {
      if (seq === seqRef.current) {
        setLoading(false);
        setProgress(null);
        abortRef.current = null;
        jobIdRef.current = null;
      }
    }
  }, []);

  useEffect(() => {
    return () => {
      cancelBackendJob(jobIdRef.current);
      abortRef.current?.abort();
    };
  }, []);

  return { data, loading, elapsedS, progress, error, run, cancel };
}

export const StandaloneLayersView: React.FC<StandaloneLayersViewProps> = ({
  catalog,
  activeLayer,
  onActiveLayerChange,
  initialBundlePath,
  profileDefaults,
}) => {
  const { isZh, t } = useI18n();
  const [inspectArtifact, setInspectArtifact] = useState<ArtifactEntry | null>(null);

  // --- L1 State ---
  const [l1Req, setL1Req] = useState<L1MicroarchRequest>({
    mode: 'cycle',
    arch: 'mi300x-hf',
    workload: 'moe-decode',
    trace: '',
    trace_preset: 'none',
    backend: 'cpu',
    threads: Math.max(1, Math.min(8, catalog.host_resources?.threads_per_sim ?? 4)),
    cal_file: '',
    no_cal: false,
    compare_modes: false,
    fabric_topology_enabled: false,
    fabric_topology_arch: 'mi355x',
    fabric_topology_gpus: 8,
    fabric_dcqcn: false,
    fabric_pfc: false,
    atomic_if_exec: 24,
    coarse_granularity: false,
    sdma_doorbell: 200,
    run_htr_memio: false,
  });
  const l1Job = useStandaloneRunner<L1StandaloneResponse>();

  // --- L2 State ---
  const [l2Req, setL2Req] = useState<L2KernelRequest>({
    sub_engine: 'operators',
    mode: 'fast',
    microarch_mode: 'fast',
    gpu: 'mi300x',
    suite: 'default',
    operator_backend: 'auto',
    manifest_path: '',
    backend: 'cpu',
    threads: 0,
    workers: 0,
    cal_file: '',
    no_cal: false,
    cache_json: '',
    compare_modes: false,
    io_arch: 'mi355x',
    io_gpus: 8,
    io_nodes: 0,
    io_gpus_per_node: 8,
    io_collective: 'allreduce',
    io_bytes: '16M',
    io_algo: 'auto',
    io_protocol: 'auto',
    io_fidelity: 'flow',
    io_backend: 'python',
    io_compute_us: 0,
    io_autotune: false,
    io_objective: 'latency',
  });
  const l2Job = useStandaloneRunner<L2StandaloneResponse>();
  const [l2ShowCfg, setL2ShowCfg] = useState(false);

  // --- L3 State ---
  const [l3Req, setL3Req] = useState<L3FrameworkRequest>({
    input_source: 'public',
    mode: 'cycle',
    profile: 'inferencex_dsr1_mi300x_sglang_v0519',
    custom_profile: { ...DEFAULT_CUSTOM_PROFILE },
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    parallel: 'ep8',
    precision: 'auto',
    kv_dtype: 'auto',
    launch_cmd: '',
    from_docker: '',
    from_rootfs: '',
    rocprofv3_csv: '',
    enable_pytorch_dryrun: false,
    manifest_path: '',
    compare_modes: false,
  });
  const l3Job = useStandaloneRunner<L3StandaloneResponse>();
  const [l3SubMode, setL3SubMode] = useState<'bundle' | 'dryrun_pack'>('bundle');
  const [l3DagTab, setL3DagTab] = useState<'moe' | 'dense'>('moe');

  // --- L4 State ---
  const [l4InputMode, setL4InputMode] = useState<'bundle' | 'profile'>(
    initialBundlePath ? 'bundle' : 'profile'
  );
  const [l4ConcsText, setL4ConcsText] = useState('9, 17, 28');
  const [l4Req, setL4Req] = useState<L4ServingRequest>({
    input_source: 'public',
    mode: 'cycle',
    oracle_mode: 'fast',
    microarch_mode: 'fast',
    bundle_path: initialBundlePath ?? '',
    profile: 'inferencex_dsr1_mi300x_sglang_v0519',
    custom_profile: { ...DEFAULT_CUSTOM_PROFILE },
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    parallel: 'ep8',
    workload_mode: 'closed-loop',
    concurrencies: [9, 17, 28],
    qps: 2.0,
    isl: 8192,
    osl: 1024,
    num_requests: 0,
    mtp_k: 1,
    mtp_alpha: 0.8,
    prefix_hit_rate: 0.0,
    seed: 42,
    compare_modes: false,
  });
  const l4Job = useStandaloneRunner<L4StandaloneResponse>();
  const [l2Sort, setL2Sort] = useState<SortState | null>({ key: 'latency_us', dir: 'desc' });
  const [l3DagSort, setL3DagSort] = useState<SortState | null>(null);
  const [l4Sort, setL4Sort] = useState<SortState | null>(null);
  const [cfgModalTarget, setCfgModalTarget] = useState<{
    gpu: string;
    co_name: string;
    operator_name: string;
  } | null>(null);

  useEffect(() => {
    if (initialBundlePath) {
      setL4InputMode('bundle');
      setL4Req((prev) => ({ ...prev, bundle_path: initialBundlePath }));
    }
  }, [initialBundlePath]);

  const l1Cli = useMemo(() => formatL1Cli(l1Req), [l1Req]);
  const l2Cli = useMemo(() => formatL2Cli(l2Req), [l2Req]);
  const l3Cli = useMemo(() => formatL3Cli(l3Req), [l3Req]);
  const l4EffectiveReq = useMemo<L4ServingRequest>(
    () => ({
      ...l4Req,
      bundle_path: l4InputMode === 'bundle' ? l4Req.bundle_path : '',
    }),
    [l4Req, l4InputMode]
  );
  const l4Cli = useMemo(() => formatL4Cli(l4EffectiveReq), [l4EffectiveReq]);

  const handleSendL3BundleToL4 = (bundlePath: string) => {
    setL4InputMode('bundle');
    setL4Req((prev) => ({ ...prev, bundle_path: bundlePath }));
    onActiveLayerChange('l4');
  };

  const handleSendTraceToL1 = (traceRelPath: string, gpu: string) => {
    const normalizedArch = L1_ARCHS.includes(`${gpu}-8g`) ? `${gpu}-8g` : 'mi355x-8g';
    setL1Req((prev) => ({
      ...prev,
      arch: normalizedArch,
      trace: traceRelPath,
      trace_preset: 'none',
      fabric_topology_enabled: true,
      fabric_topology_arch: gpu || 'mi355x',
      run_htr_memio: true,
    }));
    onActiveLayerChange('l1');
  };

  // Derived visualizations
  const l1StallData = useMemo(() => {
    const stalls = l1Job.data?.metrics?.stalls ?? {};
    return Object.entries(stalls)
      .filter(([, v]) => Number(v) > 0)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 10)
      .map(([name, value]) => ({ name, value: Number(value) }));
  }, [l1Job.data]);

  const l1InstMixData = useMemo(() => {
    const mix = l1Job.data?.metrics?.inst_mix ?? {};
    return Object.entries(mix)
      .filter(([, v]) => Number(v) > 0)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 10)
      .map(([name, value]) => ({ name, value: Number(value) }));
  }, [l1Job.data]);

  const l2OpChartData = useMemo(() => {
    const recs = l2Job.data?.report?.records ?? [];
    return [...recs]
      .sort((a, b) => b.latency_us - a.latency_us)
      .slice(0, 12)
      .map((r) => ({
        name: r.name.length > 26 ? `${r.name.slice(0, 24)}…` : r.name,
        fullName: r.name,
        latency_us: Number(r.latency_us.toFixed(2)),
      }));
  }, [l2Job.data]);

  const l3HbmSegments = useMemo(
    () => computeHbmBreakdown(l3Job.data?.bundle?.hbm_budget),
    [l3Job.data]
  );

  const l4Results = l4Job.data?.report?.results ?? [];
  const l4Summary = useMemo(() => summarizeSweep(l4Results), [l4Results]);
  const l4ChartData = useMemo(
    () =>
      l4Results.map((r) => ({
        label:
          r.point_label ??
          (r.qps != null ? `QPS ${r.qps}` : `C${r.concurrency ?? r.requested_concurrency ?? 0}`),
        tot_tok_s_gpu: Number(r.tot_tok_s_gpu.toFixed(1)),
        interactivity: Number(r.interactivity.toFixed(2)),
        ttft_p50_ms: Number(r.ttft_p50_ms.toFixed(1)),
        ttft_p99_ms: Number(r.ttft_p99_ms.toFixed(1)),
      })),
    [l4Results]
  );

  return (
    <div className="space-y-4">
      {/* Top 4-Layer Navigation Bar */}
      <div className="bg-white border border-slate-200 rounded-lg p-1.5 grid grid-cols-2 lg:grid-cols-4 gap-1.5">
        {LAYER_TABS.map((tab) => {
          const active = activeLayer === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onActiveLayerChange(tab.id)}
              className={`text-left px-3 py-2.5 rounded-md transition-colors ${
                active
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-700 hover:bg-slate-100'
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={`font-mono text-xs font-semibold ${
                    active ? 'text-rose-300' : 'text-rose-700'
                  }`}
                >
                  {tab.short}
                </span>
                <span className="text-sm font-semibold truncate">
                  {isZh ? tab.labelZh : tab.label}
                </span>
              </div>
              <div
                className={`text-[11px] mt-0.5 truncate ${
                  active ? 'text-slate-300' : 'text-slate-500'
                }`}
              >
                {isZh ? tab.descZh : tab.desc}
              </div>
            </button>
          );
        })}
      </div>

      {/* ================================================================= */}
      {/* L1: MICROARCHITECTURE STANDALONE                                  */}
      {/* ================================================================= */}
      {activeLayer === 'l1' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 bg-white border border-slate-200 rounded-lg px-4 py-2.5">
            <div className="text-xs text-slate-600">
              {isZh ? (
                <>
                  需要查看真实 AMDGPU <code className="font-mono">.co</code> 控制流图 (CFG) 与 L1{' '}
                  <code className="font-mono">.htr</code> 周期叠加热图？
                </>
              ) : (
                <>
                  Need a real AMDGPU <code className="font-mono">.co</code> Control Flow Graph + L1{' '}
                  <code className="font-mono">.htr</code> cycle overlay?
                </>
              )}
            </div>
            <button
              type="button"
              onClick={() => {
                setL2ShowCfg(true);
                onActiveLayerChange('l2');
              }}
              className="h-7 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded transition-colors shrink-0 whitespace-nowrap"
            >
              <GitBranch className="w-3.5 h-3.5" />
              {t('Open L2/L1 CFG Inspector', '打开 L2/L1 CFG 控制流分析器')}
              <ArrowRight className="w-3 h-3" />
            </button>
          </div>
          <CliPreviewBar command={l1Cli} />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            {/* L1 Form */}
            <div className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    {t('L1 Microarch Simulator', 'L1 GPU 微架构仿真器')}
                  </h2>
                  <p className="text-xs text-slate-500">
                    {isZh ? (
                      <>
                        独立 C++ <code className="font-mono">heterosim_cpu</code> / GPU 核心周期模型
                      </>
                    ) : (
                      <>
                        Standalone C++ <code className="font-mono">heterosim_cpu</code> / GPU core model
                      </>
                    )}
                  </p>
                </div>
                <ModeToggle
                  value={l1Req.mode}
                  onChange={(m) => setL1Req((p) => ({ ...p, mode: m }))}
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Target Arch</span>
                  <select
                    value={l1Req.arch}
                    onChange={(e) => setL1Req((p) => ({ ...p, arch: e.target.value }))}
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    {L1_ARCHS.map((a) => (
                      <option key={a} value={a}>
                        {a}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Compute Backend</span>
                  <select
                    value={l1Req.backend}
                    onChange={(e) =>
                      setL1Req((p) => ({ ...p, backend: e.target.value as 'cpu' | 'gpu' }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    <option value="cpu">cpu (OpenMP)</option>
                    <option value="gpu">gpu (CUDA)</option>
                  </select>
                </label>
              </div>

              <label className="block">
                <span className="text-xs font-medium text-slate-700">Built-in Microbenchmark</span>
                <select
                  value={l1Req.workload}
                  disabled={Boolean(l1Req.trace.trim()) || (l1Req.trace_preset ?? 'none') !== 'none'}
                  onChange={(e) => setL1Req((p) => ({ ...p, workload: e.target.value }))}
                  className="mt-1 w-full h-9 px-2.5 text-xs border border-slate-300 rounded-md bg-white disabled:bg-slate-100"
                >
                  {L1_WORKLOADS.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700">
                  Built-in <code className="font-mono">.htr</code> Fabric / Atomic / SDMA Scenario
                </span>
                <select
                  value={l1Req.trace_preset ?? 'none'}
                  disabled={Boolean(l1Req.trace.trim())}
                  onChange={(e) => {
                    const preset = e.target.value as L1TracePreset;
                    setL1Req((p) => ({
                      ...p,
                      trace_preset: preset,
                      ...(preset !== 'none'
                        ? {
                            arch: p.arch.endsWith('-8g') ? p.arch : 'mi355x-8g',
                            fabric_topology_enabled: true,
                            run_htr_memio: true,
                          }
                        : {}),
                    }));
                  }}
                  className="mt-1 w-full h-9 px-2.5 text-xs border border-slate-300 rounded-md bg-white disabled:bg-slate-100"
                >
                  {L1_TRACE_PRESET_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-700">
                  Or Custom <code className="font-mono">.htr</code> Trace Path
                </span>
                <input
                  type="text"
                  value={l1Req.trace}
                  onChange={(e) =>
                    setL1Req((p) => ({
                      ...p,
                      trace: e.target.value,
                      trace_preset: e.target.value.trim() ? 'none' : p.trace_preset,
                    }))
                  }
                  placeholder="Optional workspace-relative .htr file"
                  className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md"
                />
              </label>

              <div className="grid grid-cols-2 gap-3">
                <label className="block">
                  <span className="text-xs font-medium text-slate-700">CPU Threads</span>
                  <input
                    type="number"
                    min={1}
                    max={128}
                    value={l1Req.threads}
                    onChange={(e) =>
                      setL1Req((p) => ({
                        ...p,
                        threads: Math.max(1, Number.parseInt(e.target.value, 10) || 1),
                      }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                  />
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Calibration JSON</span>
                  <input
                    type="text"
                    value={l1Req.cal_file}
                    onChange={(e) => setL1Req((p) => ({ ...p, cal_file: e.target.value }))}
                    placeholder="Default arch cal"
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md"
                  />
                </label>
              </div>

              {/* Topology Fabric, IF Atomic & SDMA Controls (P0~P3A) */}
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-2.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  Topology Fabric, IF Atomic &amp; SDMA (P0–P3A)
                </div>
                <label className="flex items-start gap-2 text-xs text-slate-800 font-medium cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(l1Req.fabric_topology_enabled)}
                    onChange={(e) =>
                      setL1Req((p) => ({ ...p, fabric_topology_enabled: e.target.checked }))
                    }
                    className="mt-0.5 rounded border-slate-300 shrink-0"
                  />
                  <span>
                    Enable Topology-Aware Fabric (<code className="font-mono">--fabric-topology</code>)
                  </span>
                </label>

                {l1Req.fabric_topology_enabled && (
                  <div className="space-y-2.5 pt-1">
                    <div className="grid grid-cols-2 gap-2">
                      <label className="block">
                        <span className="text-[11px] font-medium text-slate-600">Topo GPU</span>
                        <select
                          value={l1Req.fabric_topology_arch ?? 'mi355x'}
                          onChange={(e) =>
                            setL1Req((p) => ({ ...p, fabric_topology_arch: e.target.value }))
                          }
                          className="mt-0.5 w-full h-8 px-2 text-xs font-mono border border-slate-300 rounded bg-white"
                        >
                          {catalog.gpus.map((g) => (
                            <option key={g.id} value={g.id}>
                              {g.id}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="block">
                        <span className="text-[11px] font-medium text-slate-600">Cluster GPUs</span>
                        <select
                          value={l1Req.fabric_topology_gpus ?? 8}
                          onChange={(e) =>
                            setL1Req((p) => ({
                              ...p,
                              fabric_topology_gpus: Number.parseInt(e.target.value, 10) || 8,
                            }))
                          }
                          className="mt-0.5 w-full h-8 px-2 text-xs font-mono border border-slate-300 rounded bg-white"
                        >
                          <option value={4}>4 GPUs (intra-node)</option>
                          <option value={8}>8 GPUs (xGMI mesh)</option>
                          <option value={16}>16 GPUs (multi-node RDMA)</option>
                        </select>
                      </label>
                    </div>
                    <div className="flex flex-wrap gap-x-4 gap-y-1">
                      <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={Boolean(l1Req.fabric_dcqcn)}
                          onChange={(e) =>
                            setL1Req((p) => ({ ...p, fabric_dcqcn: e.target.checked }))
                          }
                        />
                        DCQCN (ECN/CNP)
                      </label>
                      <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={Boolean(l1Req.fabric_pfc)}
                          onChange={(e) =>
                            setL1Req((p) => ({ ...p, fabric_pfc: e.target.checked }))
                          }
                        />
                        PFC Pause
                      </label>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2">
                  <label className="block">
                    <span className="text-[11px] font-medium text-slate-600">IF Atomic Exec (cyc)</span>
                    <input
                      type="number"
                      min={0}
                      max={2000}
                      value={l1Req.atomic_if_exec ?? 24}
                      onChange={(e) =>
                        setL1Req((p) => ({
                          ...p,
                          atomic_if_exec: Math.max(0, Number.parseInt(e.target.value, 10) || 0),
                        }))
                      }
                      className="mt-0.5 w-full h-8 px-2 text-xs font-mono tabular-nums border border-slate-300 rounded bg-white"
                    />
                  </label>
                  <label className="block">
                    <span className="text-[11px] font-medium text-slate-600">SDMA Doorbell (cyc)</span>
                    <input
                      type="number"
                      min={0}
                      max={10000}
                      value={l1Req.sdma_doorbell ?? 200}
                      onChange={(e) =>
                        setL1Req((p) => ({
                          ...p,
                          sdma_doorbell: Math.max(0, Number.parseInt(e.target.value, 10) || 0),
                        }))
                      }
                      className="mt-0.5 w-full h-8 px-2 text-xs font-mono tabular-nums border border-slate-300 rounded bg-white"
                    />
                  </label>
                </div>

                <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(l1Req.coarse_granularity)}
                    onChange={(e) =>
                      setL1Req((p) => ({ ...p, coarse_granularity: e.target.checked }))
                    }
                  />
                  Force coarse granularity (downgrade system-scope atomics)
                </label>

                <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(l1Req.run_htr_memio)}
                    onChange={(e) =>
                      setL1Req((p) => ({ ...p, run_htr_memio: e.target.checked }))
                    }
                  />
                  Run HTR-to-MemIO coherence &amp; IF capability audit
                </label>
              </div>

              <div className="space-y-2 pt-1 border-t border-slate-100">
                <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={l1Req.no_cal}
                    onChange={(e) => setL1Req((p) => ({ ...p, no_cal: e.target.checked }))}
                    className="mt-0.5 rounded border-slate-300 shrink-0"
                  />
                  <span>
                    Disable hardware calibration (<code className="font-mono">--no-cal</code>)
                  </span>
                </label>
                <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={l1Req.compare_modes}
                    onChange={(e) => setL1Req((p) => ({ ...p, compare_modes: e.target.checked }))}
                    className="mt-0.5 rounded border-slate-300 shrink-0"
                  />
                  <span>
                    Run Cycle vs Fast comparison (<code className="font-mono">--compare-modes</code>)
                  </span>
                </label>
              </div>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  disabled={l1Job.loading}
                  onClick={() =>
                    l1Job.run('/api/layers/l1', l1Req, `Launching L1 (${l1Req.mode} · ${l1Req.arch})`)
                  }
                  className="flex-1 h-9 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors"
                >
                  <Play className="w-3.5 h-3.5" />
                  {l1Job.loading
                    ? t(`Running L1 (${l1Job.elapsedS}s)...`, `运行 L1 中 (${l1Job.elapsedS}s)...`)
                    : t('Run L1 Standalone', '运行 L1 微架构仿真')}
                </button>
                {l1Job.loading && (
                  <button
                    type="button"
                    onClick={l1Job.cancel}
                    className="h-9 px-3 inline-flex items-center gap-1 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap"
                  >
                    <Square className="w-3 h-3" />
                    {t('Stop', '停止')}
                  </button>
                )}
              </div>

              {l1Job.loading && l1Job.progress && (
                <div className="text-xs font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded p-2.5">
                  {l1Job.progress.stage} ({l1Job.elapsedS}s)
                </div>
              )}
            </div>

            {/* L1 Results */}
            <div className="xl:col-span-8 space-y-4">
              {l1Job.error && (
                <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 space-y-1">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    {l1Job.error.message}
                  </div>
                  {l1Job.error.details && (
                    <pre className="font-mono text-[11px] whitespace-pre-wrap text-rose-800 max-h-40 overflow-auto">
                      {l1Job.error.details}
                    </pre>
                  )}
                </div>
              )}

              {!l1Job.data ? (
                <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
                  <div className="text-sm font-semibold text-slate-900">
                    {t('L1 Microarchitecture Workspace Ready', 'L1 GPU 微架构工作台已就绪')}
                  </div>
                  <p className="text-xs text-slate-500 max-w-md mx-auto">
                    {t(
                      'Execute standalone cycle-level or fast GPU microarchitecture traces to inspect pipeline stalls, instruction mix, L1/L2/Infinity Cache hit rates, VGPR bank conflicts, and roofline classification.',
                      '独立执行周期级或快速 GPU 微架构轨迹仿真，查看 CU 流水线停顿、指令混合比、L1/L2/Infinity Cache 命中率、VGPR Bank 冲突及 Roofline 瓶颈归类。'
                    )}
                  </p>
                </div>
              ) : (
                <>
                  {/* L1 KPI Strip */}
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Total Cycles</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {l1Job.data.metrics.cycles.toLocaleString()}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        {l1Job.data.metrics.mode} · {l1Job.data.metrics.arch}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Kernel Wall Time</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l1Job.data.metrics.wall_us, 2)} us
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        {l1Job.data.metrics.insts.toLocaleString()} insts · {l1Job.data.metrics.ctas} CTAs
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Achieved IPC</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l1Job.data.metrics.ipc, 3)}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        SIMT div: {l1Job.data.metrics.simt_div.toLocaleString()}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Power &amp; Roofline</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l1Job.data.metrics.power_w, 1)} W
                      </div>
                      <div className="text-[11px] font-mono text-rose-700 font-medium mt-0.5 truncate">
                        {formatFixed(l1Job.data.metrics.dvfs_freq_ghz, 2)} GHz ·{' '}
                        {l1Job.data.metrics.roofline || 'balanced'}
                      </div>
                    </div>
                  </div>

                  {/* Topology Fabric, IF Atomic, SDMA & HTR-MemIO Telemetry */}
                  <L1FabricTelemetryPanel
                    telemetry={l1Job.data.metrics.fabric_telemetry}
                    htrMemio={l1Job.data.htr_memio}
                  />

                  {/* Stall Breakdown & Instruction Mix Charts */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                        Cycle Stall Breakdown
                      </h3>
                      {l1StallData.length === 0 ? (
                        <div className="h-56 flex items-center justify-center text-xs text-slate-500">
                          No detailed stall counters reported in fast mode. Switch to cycle mode.
                        </div>
                      ) : (
                        <div className="h-56">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={l1StallData} layout="vertical" margin={{ left: 10, right: 16 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                              <XAxis type="number" tick={{ fontSize: 11 }} />
                              <YAxis dataKey="name" type="category" width={100} tick={{ fontSize: 11 }} />
                              <Tooltip />
                              <Bar dataKey="value" name="Stall Cycles" fill="#be123c" radius={[0, 3, 3, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      )}
                    </div>

                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                        Instruction Mix
                      </h3>
                      {l1InstMixData.length === 0 ? (
                        <div className="h-56 flex items-center justify-center text-xs text-slate-500">
                          No instruction mix counters recorded.
                        </div>
                      ) : (
                        <div className="h-56">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={l1InstMixData} layout="vertical" margin={{ left: 10, right: 16 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                              <XAxis type="number" tick={{ fontSize: 11 }} />
                              <YAxis dataKey="name" type="category" width={100} tick={{ fontSize: 11 }} />
                              <Tooltip />
                              <Bar dataKey="value" name="Instructions" fill="#0f172a" radius={[0, 3, 3, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Cache Hierarchy & Register Telemetry */}
                  <div className="bg-white border border-slate-200 rounded-lg p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                      Cache Hierarchy, TLB &amp; VGPR Bank Telemetry
                    </h3>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">L1 Hit / Miss</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {l1Job.data.metrics.l1_hit.toLocaleString()} /{' '}
                          {l1Job.data.metrics.l1_miss.toLocaleString()}
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">L2 Hit / WB</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {l1Job.data.metrics.l2_hit.toLocaleString()} /{' '}
                          {l1Job.data.metrics.l2_wb.toLocaleString()}
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">IC Hit / HBM / Remote</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {l1Job.data.metrics.ic_hit.toLocaleString()} /{' '}
                          {l1Job.data.metrics.hbm.toLocaleString()} /{' '}
                          {l1Job.data.metrics.remote.toLocaleString()}
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">UTCL1 / UTCL2 / SQC</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {formatFixed(l1Job.data.metrics.utcl1_hit_pct, 1)}% /{' '}
                          {formatFixed(l1Job.data.metrics.utcl2_hit_pct, 1)}% /{' '}
                          {formatFixed(l1Job.data.metrics.sqc_hit_pct, 1)}%
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">VGPR Rd Bank Conflicts</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {l1Job.data.metrics.rf_rd_bank_conflicts.toLocaleString()}
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">VGPR WB Bank Conflicts</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {l1Job.data.metrics.rf_wb_bank_conflicts.toLocaleString()}
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">OC Dispatched</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {l1Job.data.metrics.oc_dispatched.toLocaleString()}
                        </div>
                      </div>
                      <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                        <div className="text-slate-500 font-sans">Host Engine Time</div>
                        <div className="text-slate-900 font-semibold mt-0.5">
                          {formatFixed(l1Job.data.metrics.host_engine_ms, 1)} ms
                        </div>
                      </div>
                    </div>
                  </div>

                  {l1Job.data.mode_comparison && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                        Cycle vs Fast Mode Comparison
                      </h3>
                      <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded p-3 overflow-auto max-h-56">
                        {JSON.stringify(l1Job.data.mode_comparison, null, 2)}
                      </pre>
                    </div>
                  )}

                  <ArtifactsStrip
                    artifactDir={l1Job.data.artifact_dir}
                    artifacts={l1Job.data.artifacts}
                    onInspect={setInspectArtifact}
                  />
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ================================================================= */}
      {/* L2: KERNEL ISA & L2-IO STANDALONE                                 */}
      {/* ================================================================= */}
      {activeLayer === 'l2' && (
        <div className="space-y-4">
          {/* L2 Top-level Sub-Mode Switcher */}
          <div className="inline-flex flex-wrap rounded-md border border-slate-200 bg-white p-1 text-xs gap-0.5">
            <button
              type="button"
              onClick={() => {
                setL2ShowCfg(false);
                setL2Req((p) => ({ ...p, sub_engine: 'operators' }));
              }}
              className={`px-3 py-1.5 rounded font-medium transition-colors whitespace-nowrap ${
                !l2ShowCfg && l2Req.sub_engine === 'operators'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t('Operator Suite (.co)', '算子测试集 (.co)')}
            </button>
            <button
              type="button"
              onClick={() => {
                setL2ShowCfg(false);
                setL2Req((p) => ({ ...p, sub_engine: 'io_collective' }));
              }}
              className={`px-3 py-1.5 rounded font-medium transition-colors whitespace-nowrap ${
                !l2ShowCfg && l2Req.sub_engine === 'io_collective'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t('L2-IO Collective', 'L2-IO 集合通信')}
            </button>
            <button
              type="button"
              onClick={() => setL2ShowCfg(true)}
              className={`px-3 py-1.5 rounded font-medium transition-colors inline-flex items-center gap-1.5 whitespace-nowrap ${
                l2ShowCfg
                  ? 'bg-rose-700 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <GitBranch className="w-3.5 h-3.5" />
              {t('L2/L1 CFG Inspector', 'L2/L1 CFG 控制流分析')}
            </button>
          </div>

          {l2ShowCfg ? (
            <KernelCfgPanel
              availableCoFiles={catalog.kernels.sample_files}
              initialArch={l2Req.gpu}
              onInspectArtifact={setInspectArtifact}
            />
          ) : (
            <>
          <CliPreviewBar command={l2Cli} />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            {/* L2 Form */}
            <div className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">L2 Kernel ISA &amp; I/O</h2>
                  <p className="text-xs text-slate-500">
                    Evaluate compute operator costs or multi-GPU collective fabrics
                  </p>
                </div>
              </div>

              {l2Req.sub_engine === 'operators' ? (
                <>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-700">L2 Oracle Mode</span>
                    <ModeToggle
                      value={l2Req.mode}
                      onChange={(m) => setL2Req((p) => ({ ...p, mode: m }))}
                    />
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-700">L1 Microarch Mode</span>
                    <ModeToggle
                      value={l2Req.microarch_mode}
                      onChange={(m) => setL2Req((p) => ({ ...p, microarch_mode: m }))}
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Target GPU</span>
                      <select
                        value={l2Req.gpu}
                        onChange={(e) => setL2Req((p) => ({ ...p, gpu: e.target.value }))}
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {catalog.gpus.map((g) => (
                          <option key={g.id} value={g.id}>
                            {g.id} ({g.gfx_arch})
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Operator Suite</span>
                      <select
                        value={l2Req.suite}
                        onChange={(e) =>
                          setL2Req((p) => ({ ...p, suite: e.target.value as 'default' | 'extended' }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        <option value="default">default</option>
                        <option value="extended">extended</option>
                      </select>
                    </label>
                  </div>

                  <label className="block">
                    <span className="text-xs font-medium text-slate-700">Operator Library Backend</span>
                    <select
                      value={l2Req.operator_backend}
                      onChange={(e) =>
                        setL2Req((p) => ({ ...p, operator_backend: e.target.value }))
                      }
                      className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                    >
                      {L2_OPERATOR_BACKENDS.map((b) => (
                        <option key={b} value={b}>
                          {b}
                        </option>
                      ))}
                    </select>
                  </label>

                  <div className="grid grid-cols-2 gap-3">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Threads (0=auto)</span>
                      <input
                        type="number"
                        min={0}
                        max={128}
                        value={l2Req.threads}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            threads: Math.max(0, Number.parseInt(e.target.value, 10) || 0),
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Workers (0=auto)</span>
                      <input
                        type="number"
                        min={0}
                        max={64}
                        value={l2Req.workers}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            workers: Math.max(0, Number.parseInt(e.target.value, 10) || 0),
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </label>
                  </div>

                  <div className="space-y-2 pt-1 border-t border-slate-100">
                    <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={l2Req.no_cal}
                        onChange={(e) => setL2Req((p) => ({ ...p, no_cal: e.target.checked }))}
                      />
                      Disable L1 calibration (<code className="font-mono">--no-cal</code>)
                    </label>
                    <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={l2Req.compare_modes}
                        onChange={(e) =>
                          setL2Req((p) => ({ ...p, compare_modes: e.target.checked }))
                        }
                      />
                      Compare Cycle vs Fast (<code className="font-mono">--compare-modes</code>)
                    </label>
                  </div>
                </>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-3">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">GPU Arch</span>
                      <select
                        value={l2Req.io_arch}
                        onChange={(e) => setL2Req((p) => ({ ...p, io_arch: e.target.value }))}
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {catalog.gpus.map((g) => (
                          <option key={g.id} value={g.id}>
                            {g.id}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Collective Op</span>
                      <select
                        value={l2Req.io_collective}
                        onChange={(e) => setL2Req((p) => ({ ...p, io_collective: e.target.value }))}
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {IO_COLLECTIVES.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <div className="grid grid-cols-3 gap-2">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">GPUs</span>
                      <input
                        type="number"
                        min={1}
                        max={256}
                        value={l2Req.io_gpus}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_gpus: Math.max(1, Number.parseInt(e.target.value, 10) || 1),
                          }))
                        }
                        className="mt-1 w-full h-9 px-2 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">GPUs/Node</span>
                      <input
                        type="number"
                        min={1}
                        max={8}
                        value={l2Req.io_gpus_per_node}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_gpus_per_node: Math.max(1, Number.parseInt(e.target.value, 10) || 8),
                          }))
                        }
                        className="mt-1 w-full h-9 px-2 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Message Size</span>
                      <input
                        type="text"
                        value={l2Req.io_bytes}
                        onChange={(e) => setL2Req((p) => ({ ...p, io_bytes: e.target.value }))}
                        placeholder="16M"
                        className="mt-1 w-full h-9 px-2 text-xs font-mono border border-slate-300 rounded-md"
                      />
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Algorithm</span>
                      <select
                        value={l2Req.io_algo}
                        onChange={(e) => setL2Req((p) => ({ ...p, io_algo: e.target.value }))}
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {IO_ALGOS.map((a) => (
                          <option key={a} value={a}>
                            {a}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Protocol</span>
                      <select
                        value={l2Req.io_protocol}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_protocol: e.target.value as L2KernelRequest['io_protocol'],
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        <option value="auto">auto</option>
                        <option value="xgmi">xgmi</option>
                        <option value="rdma">rdma</option>
                        <option value="hybrid">hybrid</option>
                      </select>
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Fidelity</span>
                      <select
                        value={l2Req.io_fidelity}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_fidelity: e.target.value as 'flow' | 'packet',
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        <option value="flow">flow (fast analytical)</option>
                        <option value="packet">packet (cycle-level DES)</option>
                      </select>
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Engine Backend</span>
                      <select
                        value={l2Req.io_backend}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_backend: e.target.value as 'python' | 'cpp' | 'auto',
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        <option value="python">python</option>
                        <option value="cpp">cpp (heterosim_cpu)</option>
                        <option value="auto">auto</option>
                      </select>
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Overlap Compute (us)</span>
                      <input
                        type="number"
                        min={0}
                        step={10}
                        value={l2Req.io_compute_us}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_compute_us: Math.max(0, Number.parseFloat(e.target.value) || 0),
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">Autotune Objective</span>
                      <select
                        value={l2Req.io_objective}
                        disabled={!l2Req.io_autotune}
                        onChange={(e) =>
                          setL2Req((p) => ({
                            ...p,
                            io_objective: e.target.value as L2KernelRequest['io_objective'],
                          }))
                        }
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white disabled:bg-slate-100"
                      >
                        <option value="latency">latency</option>
                        <option value="throughput">throughput</option>
                        <option value="tail">tail</option>
                        <option value="energy">energy</option>
                        <option value="balanced">balanced</option>
                      </select>
                    </label>
                  </div>

                  <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer pt-1 border-t border-slate-100">
                    <input
                      type="checkbox"
                      checked={l2Req.io_autotune}
                      onChange={(e) => setL2Req((p) => ({ ...p, io_autotune: e.target.checked }))}
                    />
                    Run collective algorithm autotuner (<code className="font-mono">--autotune</code>)
                  </label>
                </>
              )}

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  disabled={l2Job.loading}
                  onClick={() =>
                    l2Job.run(
                      '/api/layers/l2',
                      l2Req,
                      l2Req.sub_engine === 'io_collective'
                        ? `Evaluating L2-IO ${l2Req.io_collective}`
                        : `Evaluating L2 Operators (${l2Req.mode} · ${l2Req.gpu})`
                    )
                  }
                  className="flex-1 h-9 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors"
                >
                  <Play className="w-3.5 h-3.5" />
                  {l2Job.loading
                    ? t(`Running L2 (${l2Job.elapsedS}s)...`, `运行 L2 中 (${l2Job.elapsedS}s)...`)
                    : l2Req.sub_engine === 'io_collective'
                      ? t('Run L2-IO Collective', '运行 L2-IO 集合通信仿真')
                      : t('Run L2 Operator Suite', '运行 L2 算子套件仿真')}
                </button>
                {l2Job.loading && (
                  <button
                    type="button"
                    onClick={l2Job.cancel}
                    className="h-9 px-3 inline-flex items-center gap-1 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap"
                  >
                    <Square className="w-3 h-3" />
                    {t('Stop', '停止')}
                  </button>
                )}
              </div>

              {l2Job.loading && l2Job.progress && (
                <div className="text-xs font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded p-2.5">
                  {l2Job.progress.stage}
                  {l2Job.progress.sim_calls > 0 && ` · ${l2Job.progress.sim_calls} sims`}
                </div>
              )}
            </div>

            {/* L2 Results */}
            <div className="xl:col-span-8 space-y-4">
              {l2Job.error && (
                <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 space-y-1">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    {l2Job.error.message}
                  </div>
                  {l2Job.error.details && (
                    <pre className="font-mono text-[11px] whitespace-pre-wrap text-rose-800 max-h-40 overflow-auto">
                      {l2Job.error.details}
                    </pre>
                  )}
                </div>
              )}

              {!l2Job.data ? (
                <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
                  <div className="text-sm font-semibold text-slate-900">
                    {t('L2 Kernel ISA & L2-IO Workspace Ready', 'L2 算子 ISA 与 L2-IO 工作台已就绪')}
                  </div>
                  <p className="text-xs text-slate-500 max-w-md mx-auto">
                    {isZh ? (
                      <>
                        使用真实 <code className="font-mono">.co</code> 反汇编评估计算算子（GEMM、MLA、FMHA、MoE、Norm），或在流级/包级精度下评估多卡 xGMI/RDMA 集合通信。
                      </>
                    ) : (
                      <>
                        Benchmark compute operators (GEMM, MLA, FMHA, MoE, Norm) with real{' '}
                        <code className="font-mono">.co</code> disassembly or evaluate multi-GPU
                        xGMI/RDMA collectives at flow or packet fidelity.
                      </>
                    )}
                  </p>
                </div>
              ) : l2Job.data.sub_engine === 'operators' && l2Job.data.report ? (
                <>
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Operators Evaluated</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {l2Job.data.report.records.length}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        {l2Job.data.report.gpu} · {l2Job.data.report.gfx_arch}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Oracle / Microarch</div>
                      <div className="text-xl font-bold font-mono text-slate-900 mt-1">
                        {l2Job.data.report.mode} / {l2Job.data.report.microarch_mode}
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">L2 / L1 fidelity</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Oracle Calls / Hits</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {l2Job.data.report.sim_calls} / {l2Job.data.report.cache_hits}
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">.co cycle cache telemetry</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Elapsed Time</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l2Job.data.report.elapsed_s, 2)} s
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">Wall duration</div>
                    </div>
                  </div>

                  {l2OpChartData.length > 0 && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                        Top Operator Latencies (us)
                      </h3>
                      <div className="h-64">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={l2OpChartData} layout="vertical" margin={{ left: 10, right: 20 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis type="number" tick={{ fontSize: 11 }} />
                            <YAxis dataKey="name" type="category" width={160} tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Bar dataKey="latency_us" name="Latency (us)" fill="#0f172a" radius={[0, 3, 3, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}

                  <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                    <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        L2 Operator Cost Table (L2 Output → L4 Serving Input)
                      </h3>
                      <span className="text-xs font-mono text-slate-500">
                        {l2Job.data.report.records.length} records
                      </span>
                    </div>
                    <div className="overflow-x-auto max-h-96">
                      {(() => {
                        const sortedL2Records = sortRows(l2Job.data.report.records, l2Sort, {
                          name: (r) => r.name,
                          op_type: (r) => r.op_type,
                          threads: (r) => {
                            const g = (r.metadata?.launch_geometry ?? null) as LaunchGeometry | null;
                            return g?.total_threads ?? 0;
                          },
                          latency_us: (r) => r.latency_us,
                          microarch_cycles: (r) => r.microarch_cycles,
                          co_name: (r) => r.co_name || 'analytical',
                        });
                        return (
                          <table className="w-full text-xs text-left">
                            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                              <tr>
                                <SortableTh
                                  label="Operator"
                                  sortKey="name"
                                  sort={l2Sort}
                                  onSort={(k) => setL2Sort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Type"
                                  sortKey="op_type"
                                  sort={l2Sort}
                                  onSort={(k) => setL2Sort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Grid × Block / Threads"
                                  sortKey="threads"
                                  sort={l2Sort}
                                  onSort={(k) => setL2Sort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Latency (us)"
                                  sortKey="latency_us"
                                  sort={l2Sort}
                                  onSort={(k) => setL2Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="L1 Cycles"
                                  sortKey="microarch_cycles"
                                  sort={l2Sort}
                                  onSort={(k) => setL2Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Bound .co Kernel"
                                  sortKey="co_name"
                                  sort={l2Sort}
                                  onSort={(k) => setL2Sort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                              {sortedL2Records.map((rec, idx) => {
                                const lg = (rec.metadata?.launch_geometry ??
                                  null) as LaunchGeometry | null;
                                const isL3 = lg?.source === 'l3_framework_graph';
                                return (
                                  <tr key={`${rec.name}-${idx}`} className="hover:bg-slate-50">
                                    <td className="py-2 px-3 text-slate-900 font-medium">
                                      {rec.name}
                                    </td>
                                    <td className="py-2 px-3 text-slate-600">{rec.op_type}</td>
                                    <td className="py-2 px-3 text-slate-700 whitespace-nowrap">
                                      {lg ? (
                                        <div className="flex items-center gap-1.5">
                                          <span className="text-[11px]">
                                            {formatGridBlockSummary(lg)}
                                          </span>
                                          <span className="text-[10px] text-slate-500">
                                            ({formatCompactCount(lg.total_threads)}T)
                                          </span>
                                          <span
                                            title={
                                              isL3
                                                ? 'Exported from Layer 3 Framework Graph'
                                                : 'Standalone Layer 2 local fallback'
                                            }
                                            className={`text-[9px] px-1 py-0.5 rounded border ${
                                              isL3
                                                ? 'border-sky-200 bg-sky-50 text-sky-700'
                                                : 'border-amber-200 bg-amber-50 text-amber-700'
                                            }`}
                                          >
                                            {isL3 ? 'L3' : 'L2-standalone'}
                                          </span>
                                        </div>
                                      ) : (
                                        '—'
                                      )}
                                    </td>
                                    <td className="py-2 px-3 text-right text-slate-900">
                                      {formatFixed(rec.latency_us, 2)}
                                    </td>
                                    <td className="py-2 px-3 text-right text-slate-700">
                                      {rec.microarch_cycles > 0
                                        ? rec.microarch_cycles.toLocaleString()
                                        : '—'}
                                    </td>
                                    <td className="py-2 px-3 text-slate-600 max-w-xs">
                                      <div className="flex items-center gap-1.5">
                                        <span className="truncate">
                                          {rec.co_name || 'analytical'}
                                        </span>
                                        {rec.co_name && rec.co_name !== 'analytical' && (
                                          <button
                                            type="button"
                                            title="Inspect L2/L1 CFG"
                                            onClick={() =>
                                              setCfgModalTarget({
                                                gpu: l2Job.data?.report?.gpu ?? l2Req.gpu,
                                                co_name: rec.co_name,
                                                operator_name: rec.name,
                                              })
                                            }
                                            className="shrink-0 inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] rounded border border-indigo-200 bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
                                          >
                                            <GitBranch className="w-2.5 h-2.5" />
                                            CFG
                                          </button>
                                        )}
                                      </div>
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        );
                      })()}
                    </div>
                  </div>

                  {l2Job.data.mode_comparison && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                        Cycle vs Fast Mode Comparison
                      </h3>
                      <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded p-3 overflow-auto max-h-56">
                        {JSON.stringify(l2Job.data.mode_comparison, null, 2)}
                      </pre>
                    </div>
                  )}

                  <ArtifactsStrip
                    artifactDir={l2Job.data.artifact_dir}
                    artifacts={l2Job.data.artifacts}
                    onInspect={setInspectArtifact}
                  />
                </>
              ) : (
                <>
                  {/* L2-IO Collective Result */}
                  {(() => {
                    const io = (l2Job.data.io_report ?? {}) as Record<string, unknown>;
                    const primary = (io.result ?? io.evaluation ?? io) as Record<string, unknown>;
                    const meta = (
                      primary.metadata && typeof primary.metadata === 'object'
                        ? primary.metadata
                        : io.metadata && typeof io.metadata === 'object'
                          ? io.metadata
                          : {}
                    ) as Record<string, unknown>;
                    const latUs = Number(
                      primary.total_us ??
                        meta.io_makespan_us ??
                        primary.latency_us ??
                        primary.wall_us ??
                        io.total_us ??
                        0
                    );
                    let effBw = Number(
                      primary.effective_bw_gb_s ??
                        primary.busbw_gb_s ??
                        primary.algbw_gb_s ??
                        io.effective_bw_gb_s ??
                        0
                    );
                    if (!(effBw > 0)) {
                      const msgBytes = Number(meta.msg_bytes ?? 0);
                      const makespanUs = Number(meta.io_makespan_us ?? latUs);
                      const nGpus = Math.max(1, Number(meta.n_gpus ?? l2Req.io_gpus ?? 1));
                      const coll = String(meta.collective ?? l2Req.io_collective ?? '');
                      if (msgBytes > 0 && makespanUs > 0) {
                        const algBw = msgBytes / (makespanUs * 1e3);
                        if (coll === 'allreduce' && nGpus > 1) {
                          effBw = (algBw * (2 * (nGpus - 1))) / nGpus;
                        } else if (
                          (coll === 'alltoall' || coll === 'allgather' || coll === 'reducescatter') &&
                          nGpus > 1
                        ) {
                          effBw = (algBw * (nGpus - 1)) / nGpus;
                        } else {
                          effBw = algBw;
                        }
                      }
                    }
                    const exposedUs = Number(primary.exposed_io_us ?? io.exposed_io_us ?? 0);
                    const p99Us = Number(primary.latency_p99_us ?? io.latency_p99_us ?? 0);
                    const chosenAlgo = String(
                      meta.algo ?? primary.algo ?? primary.algorithm ?? io.algo ?? l2Req.io_algo
                    );
                    const chosenProto = String(
                      meta.protocol ?? primary.protocol ?? io.protocol ?? l2Req.io_protocol
                    );
                    return (
                      <>
                        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                          <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                            <div className="text-xs text-slate-500">Collective Latency</div>
                            <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                              {latUs > 0 ? `${formatFixed(latUs, 2)} us` : 'See JSON'}
                            </div>
                            <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                              {p99Us > 0
                                ? `P99: ${formatFixed(p99Us, 2)} us`
                                : `${l2Req.io_collective} · ${l2Req.io_bytes}`}
                            </div>
                          </div>
                          <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                            <div className="text-xs text-slate-500">
                              {effBw > 0 ? 'Effective Bandwidth' : 'Exposed I/O Time'}
                            </div>
                            <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                              {effBw > 0
                                ? `${formatFixed(effBw, 1)} GB/s`
                                : exposedUs > 0
                                  ? `${formatFixed(exposedUs, 2)} us`
                                  : '—'}
                            </div>
                            <div className="text-[11px] text-slate-500 mt-0.5">
                              {effBw > 0 ? 'Fabric throughput' : 'Non-overlapped comm'}
                            </div>
                          </div>
                          <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                            <div className="text-xs text-slate-500">Algorithm / Protocol</div>
                            <div className="text-base font-bold font-mono text-slate-900 mt-1.5 truncate">
                              {chosenAlgo} / {chosenProto}
                            </div>
                            <div className="text-[11px] text-slate-500 mt-0.5">
                              {l2Req.io_gpus}x {l2Req.io_arch}
                            </div>
                          </div>
                          <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                            <div className="text-xs text-slate-500">Fidelity / Backend</div>
                            <div className="text-base font-bold font-mono text-rose-700 mt-1.5">
                              {l2Req.io_fidelity} / {l2Req.io_backend}
                            </div>
                            <div className="text-[11px] text-slate-500 mt-0.5">L2-IO engine</div>
                          </div>
                        </div>

                        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2">
                          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                            L2-IO Fabric &amp; Collective Output Report
                          </h3>
                          <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded p-3 overflow-auto max-h-96">
                            {l2Job.data.markdown || JSON.stringify(l2Job.data.io_report, null, 2)}
                          </pre>
                        </div>

                        <ArtifactsStrip
                          artifactDir={l2Job.data.artifact_dir}
                          artifacts={l2Job.data.artifacts}
                          onInspect={setInspectArtifact}
                        />
                      </>
                    );
                  })()}
                </>
              )}
            </div>
          </div>
            </>
          )}
        </div>
      )}

      {/* ================================================================= */}
      {/* L3: FRAMEWORK GRAPH STANDALONE                                    */}
      {/* ================================================================= */}
      {activeLayer === 'l3' && (
        <div className="space-y-4">
          {/* L3 Sub-mode switcher: Framework Bundle vs Zero-GPU Dry-Run Capture Pack */}
          <div className="inline-flex rounded-md border border-slate-200 bg-white p-1 text-xs">
            <button
              type="button"
              onClick={() => setL3SubMode('bundle')}
              className={`px-3 py-1.5 rounded font-medium transition-colors whitespace-nowrap ${
                l3SubMode === 'bundle'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t('Framework Bundle Builder (L3)', 'L3 框架计算图构建器')}
            </button>
            <button
              type="button"
              onClick={() => setL3SubMode('dryrun_pack')}
              className={`px-3 py-1.5 rounded font-medium transition-colors whitespace-nowrap ${
                l3SubMode === 'dryrun_pack'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t('Zero-GPU Dry-Run Capture Pack & ISA Audit', '无卡 Dry-Run 抓取包与 ISA 审计')}
            </button>
          </div>

          {l3SubMode === 'dryrun_pack' ? (
            <DryRunPackPanel
              catalog={catalog}
              onInspectArtifact={setInspectArtifact}
              onSendTraceToL1={handleSendTraceToL1}
              onSendBundleToL4={handleSendL3BundleToL4}
            />
          ) : (
            <>
          <CliPreviewBar command={l3Cli} />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            {/* L3 Form */}
            <div className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    {t('L3 Framework Graph', 'L3 框架计算图')}
                  </h2>
                  <p className="text-xs text-slate-500">
                    {isZh ? (
                      <>
                        生成 <code className="font-mono">01_framework_bundle.json</code> 供 L2 与 L4 消费
                      </>
                    ) : (
                      <>
                        Produce <code className="font-mono">01_framework_bundle.json</code> for L2 &amp; L4
                      </>
                    )}
                  </p>
                </div>
                <ModeToggle
                  value={l3Req.mode}
                  onChange={(m) => setL3Req((p) => ({ ...p, mode: m }))}
                />
              </div>

              <div className="grid grid-cols-2 gap-1 bg-slate-100 p-1 rounded-md text-xs">
                <button
                  type="button"
                  onClick={() => setL3Req((p) => ({ ...p, input_source: 'public' }))}
                  className={`py-1.5 rounded font-medium ${
                    l3Req.input_source === 'public'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  {t('Public Profile', '公开基准配置')}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const baseEntry = catalog.profiles.find((pr) => pr.profile_id === l3Req.profile);
                    setL3Req((p) => ({
                      ...p,
                      input_source: 'custom',
                      custom_profile: p.custom_profile ?? profileEntryToCustomOverrides(baseEntry),
                    }));
                  }}
                  className={`py-1.5 rounded font-medium ${
                    l3Req.input_source === 'custom'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  Custom Env
                </button>
              </div>

              {l3Req.input_source === 'public' ? (
                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Public Profile</span>
                  <select
                    value={l3Req.profile}
                    onChange={(e) => {
                      const pid = e.target.value;
                      const def = profileDefaults[pid] ?? {};
                      setL3Req((p) => ({
                        ...p,
                        profile: pid,
                        model: def.model ?? p.model,
                        gpu: def.gpu ?? p.gpu,
                        parallel: def.parallel ?? p.parallel,
                      }));
                    }}
                    className="mt-1 w-full h-9 px-2.5 text-xs border border-slate-300 rounded-md bg-white"
                  >
                    {catalog.profiles.map((pr) => (
                      <option key={pr.profile_id} value={pr.profile_id}>
                        {pr.display_name} ({pr.framework})
                      </option>
                    ))}
                  </select>
                </label>
              ) : (
                <div className="grid grid-cols-2 gap-2.5 p-2.5 bg-slate-50 border border-slate-200 rounded-md">
                  <label className="block">
                    <span className="text-[11px] font-medium text-slate-700">Framework</span>
                    <select
                      value={l3Req.custom_profile?.base_framework ?? 'sglang'}
                      onChange={(e) =>
                        setL3Req((p) => ({
                          ...p,
                          custom_profile: {
                            ...(p.custom_profile ?? DEFAULT_CUSTOM_PROFILE),
                            base_framework: e.target.value as 'sglang' | 'vllm',
                          },
                        }))
                      }
                      className="mt-0.5 w-full h-8 px-2 text-xs font-mono border border-slate-300 rounded bg-white"
                    >
                      <option value="sglang">sglang</option>
                      <option value="vllm">vllm</option>
                    </select>
                  </label>
                  <label className="block">
                    <span className="text-[11px] font-medium text-slate-700">GPU Mem Util</span>
                    <input
                      type="number"
                      min={0.5}
                      max={0.98}
                      step={0.02}
                      value={l3Req.custom_profile?.gpu_mem_utilization ?? 0.85}
                      onChange={(e) =>
                        setL3Req((p) => ({
                          ...p,
                          custom_profile: {
                            ...(p.custom_profile ?? DEFAULT_CUSTOM_PROFILE),
                            gpu_mem_utilization: Number.parseFloat(e.target.value) || 0.85,
                          },
                        }))
                      }
                      className="mt-0.5 w-full h-8 px-2 text-xs font-mono tabular-nums border border-slate-300 rounded bg-white"
                    />
                  </label>
                  <label className="block col-span-2">
                    <span className="text-[11px] font-medium text-slate-700">Chunked Prefill Size</span>
                    <input
                      type="number"
                      min={256}
                      max={65536}
                      step={512}
                      value={l3Req.custom_profile?.chunked_prefill_size ?? 8192}
                      onChange={(e) =>
                        setL3Req((p) => ({
                          ...p,
                          custom_profile: {
                            ...(p.custom_profile ?? DEFAULT_CUSTOM_PROFILE),
                            chunked_prefill_size: Number.parseInt(e.target.value, 10) || 8192,
                          },
                        }))
                      }
                      className="mt-0.5 w-full h-8 px-2 text-xs font-mono tabular-nums border border-slate-300 rounded bg-white"
                    />
                  </label>
                </div>
              )}

              <div className="grid grid-cols-2 gap-3">
                <label className="block col-span-2">
                  <span className="text-xs font-medium text-slate-700">Model</span>
                  <select
                    value={l3Req.model}
                    onChange={(e) => setL3Req((p) => ({ ...p, model: e.target.value }))}
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    {catalog.models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} ({m.total_params_b}B)
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">GPU</span>
                  <select
                    value={l3Req.gpu}
                    onChange={(e) => setL3Req((p) => ({ ...p, gpu: e.target.value }))}
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    {catalog.gpus.map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.id} ({g.hbm_gb}GB)
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Parallelism</span>
                  <select
                    value={l3Req.parallel}
                    onChange={(e) => setL3Req((p) => ({ ...p, parallel: e.target.value }))}
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    {catalog.parallels.map((pa) => (
                      <option key={pa} value={pa}>
                        {pa}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Weight Precision</span>
                  <select
                    value={l3Req.precision}
                    onChange={(e) =>
                      setL3Req((p) => ({ ...p, precision: e.target.value as PrecisionOption }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    {(['auto', 'fp8', 'fp4', 'mxfp4', 'int4', 'bf16', 'fp16'] as PrecisionOption[]).map(
                      (pr) => (
                        <option key={pr} value={pr}>
                          {pr}
                        </option>
                      )
                    )}
                  </select>
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">KV Dtype</span>
                  <select
                    value={l3Req.kv_dtype}
                    onChange={(e) =>
                      setL3Req((p) => ({ ...p, kv_dtype: e.target.value as KvDtypeOption }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    {(['auto', 'fp8', 'bf16', 'fp16'] as KvDtypeOption[]).map((kv) => (
                      <option key={kv} value={kv}>
                        {kv}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <label className="block">
                <span className="text-xs font-medium text-slate-700">
                  Launch Command Override (<code className="font-mono">--launch-cmd</code>)
                </span>
                <textarea
                  rows={2}
                  value={l3Req.launch_cmd}
                  onChange={(e) => setL3Req((p) => ({ ...p, launch_cmd: e.target.value }))}
                  placeholder="Optional: python3 -m sglang.launch_server --tp-size 8 --ep-size 8 ..."
                  className="mt-1 w-full p-2 text-xs font-mono border border-slate-300 rounded-md"
                />
              </label>

              <div className="space-y-2 pt-1 border-t border-slate-100">
                <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={l3Req.compare_modes}
                    onChange={(e) => setL3Req((p) => ({ ...p, compare_modes: e.target.checked }))}
                  />
                  Compare Cycle vs Fast (<code className="font-mono">--compare-modes</code>)
                </label>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={l3Job.loading}
                  onClick={() =>
                    l3Job.run(
                      '/api/layers/l3',
                      l3Req,
                      `Building L3 FrameworkBundle (${l3Req.mode} · ${l3Req.model})`
                    )
                  }
                  className="flex-1 h-9 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors"
                >
                  <Play className="w-3.5 h-3.5" />
                  {l3Job.loading
                    ? t(`Building L3 (${l3Job.elapsedS}s)...`, `构建 L3 中 (${l3Job.elapsedS}s)...`)
                    : t('Run L3 Framework Graph', '运行 L3 框架图构建')}
                </button>
                {l3Job.loading && (
                  <button
                    type="button"
                    onClick={l3Job.cancel}
                    className="h-9 px-3 inline-flex items-center gap-1 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap"
                  >
                    <Square className="w-3 h-3" />
                    {t('Stop', '停止')}
                  </button>
                )}
              </div>
            </div>

            {/* L3 Results */}
            <div className="xl:col-span-8 space-y-4">
              {l3Job.error && (
                <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 space-y-1">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    {l3Job.error.message}
                  </div>
                  {l3Job.error.details && (
                    <pre className="font-mono text-[11px] whitespace-pre-wrap text-rose-800 max-h-40 overflow-auto">
                      {l3Job.error.details}
                    </pre>
                  )}
                </div>
              )}

              {!l3Job.data ? (
                <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
                  <div className="text-sm font-semibold text-slate-900">
                    {t('L3 Framework Graph Builder Ready', 'L3 框架计算图工作台已就绪')}
                  </div>
                  <p className="text-xs text-slate-500 max-w-md mx-auto">
                    {isZh ? (
                      <>
                        从公开配置、自定义环境或原始启动命令编译执行 DAG、HBM 显存预算与 3D 并行拓扑，并可直接将{' '}
                        <code className="font-mono">01_framework_bundle.json</code> 传递给 L4 推理服务沙箱。
                      </>
                    ) : (
                      <>
                        Compile an execution DAG, HBM memory budget, and 3D parallelism topology from a
                        public profile, custom environment, or raw launch command, then hand off{' '}
                        <code className="font-mono">01_framework_bundle.json</code> directly to L4
                        Standalone.
                      </>
                    )}
                  </p>
                </div>
              ) : (
                <>
                  {/* Handoff Banner to L4 */}
                  <div className="bg-slate-900 text-white rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="text-xs text-slate-300">
                        L3 Output Artifact Ready for Downstream L4 Serving Engine
                      </div>
                      <code className="text-xs font-mono text-white block truncate mt-0.5">
                        {l3Job.data.bundle_rel_path}
                      </code>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleSendL3BundleToL4(l3Job.data!.bundle_rel_path)}
                      className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-semibold bg-rose-700 hover:bg-rose-600 text-white rounded-md transition-colors shrink-0"
                    >
                      Use Bundle in L4 Standalone
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  {/* L3 KPIs */}
                  {l3Job.data.bundle ? (
                    <>
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Execution DAG Ops</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {l3Job.data.bundle.total_moe_ops} / {l3Job.data.bundle.total_dense_ops}
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">MoE / Dense layer ops</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Weights / GPU</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l3Job.data.bundle.hbm_budget.weights_per_gpu_gb, 1)} GB
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        of {formatFixed(l3Job.data.bundle.hbm_budget.hbm_usable_gb, 1)} GB usable
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">KV Pool / GPU</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l3Job.data.bundle.hbm_budget.kv_pool_per_gpu_gb, 1)} GB
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        {formatCompactTokens(l3Job.data.bundle.hbm_budget.max_tokens_per_gpu)} tok/GPU
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Cluster KV Capacity</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatCompactTokens(l3Job.data.bundle.hbm_budget.total_cluster_kv_tokens)}
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        {l3Job.data.bundle.parallel} · {l3Job.data.bundle.gfx_arch}
                      </div>
                    </div>
                  </div>

                  {/* HBM Bar */}
                  {l3HbmSegments.length > 0 && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        HBM Allocation Breakdown (Per GPU)
                      </h3>
                      <div className="h-3.5 w-full rounded overflow-hidden flex bg-slate-100">
                        {l3HbmSegments.map((seg) => {
                          const colorClass =
                            seg.key === 'weights'
                              ? 'bg-slate-900'
                              : seg.key === 'activation'
                                ? 'bg-amber-600'
                                : 'bg-emerald-600';
                          return (
                            <div
                              key={seg.label}
                              style={{ width: `${seg.pct}%` }}
                              className={colorClass}
                              title={`${seg.label}: ${seg.gb.toFixed(1)} GB (${seg.pct.toFixed(1)}%)`}
                            />
                          );
                        })}
                      </div>
                      <div className="flex flex-wrap gap-4 text-xs font-mono text-slate-600 tabular-nums">
                        {l3HbmSegments.map((seg) => {
                          const colorClass =
                            seg.key === 'weights'
                              ? 'bg-slate-900'
                              : seg.key === 'activation'
                                ? 'bg-amber-600'
                                : 'bg-emerald-600';
                          return (
                            <span key={seg.label} className="inline-flex items-center gap-1.5">
                              <span className={`w-2.5 h-2.5 rounded-xs ${colorClass}`} />
                              {seg.label}: {seg.gb.toFixed(1)} GB ({seg.pct.toFixed(1)}%)
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Interactive Model Architecture, PyTorch Compute DAG & CUDA/HIP Graph */}
                  <FrameworkGraphsPanel
                    bundle={l3Job.data.bundle}
                    onOpenCfg={(coFile, opLabel) =>
                      setCfgModalTarget({
                        gpu: l3Job.data?.bundle?.gpu || l3Req.gpu,
                        co_name: coFile,
                        operator_name: opLabel || coFile,
                      })
                    }
                  />

                  {/* DAG Operator Preview Table */}
                  <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                    <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-2">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Compiled Execution DAG Operators (L3 Output → L2/L4 Input)
                      </h3>
                      <div className="inline-flex rounded border border-slate-200 bg-slate-50 p-0.5 text-xs">
                        <button
                          type="button"
                          onClick={() => setL3DagTab('moe')}
                          className={`px-2 py-0.5 rounded font-mono ${
                            l3DagTab === 'moe' ? 'bg-slate-900 text-white' : 'text-slate-600'
                          }`}
                        >
                          MoE ({l3Job.data.bundle.total_moe_ops})
                        </button>
                        <button
                          type="button"
                          onClick={() => setL3DagTab('dense')}
                          className={`px-2 py-0.5 rounded font-mono ${
                            l3DagTab === 'dense' ? 'bg-slate-900 text-white' : 'text-slate-600'
                          }`}
                        >
                          Dense ({l3Job.data.bundle.total_dense_ops})
                        </button>
                      </div>
                    </div>
                    <div className="overflow-x-auto max-h-80">
                      {(() => {
                        const rawOps =
                          l3DagTab === 'moe'
                            ? l3Job.data.bundle.moe_layer_ops
                            : l3Job.data.bundle.dense_layer_ops;
                        const indexedOps = rawOps.map((op, i) => ({ op, idx: i + 1 }));
                        const sortedOps = sortRows(indexedOps, l3DagSort, {
                          idx: (r) => r.idx,
                          name: (r) => r.op.name,
                          op_type: (r) => r.op.op_type,
                          threads: (r) => r.op.launch_geometry?.total_threads ?? 0,
                          capture: (r) => r.op.graph_capture || '',
                          kernel: (r) => r.op.co_kernel || r.op.co_role || 'analytical',
                        });
                        return (
                          <table className="w-full text-xs text-left">
                            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                              <tr>
                                <SortableTh
                                  label="#"
                                  sortKey="idx"
                                  sort={l3DagSort}
                                  onSort={(k) => setL3DagSort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Op Name"
                                  sortKey="name"
                                  sort={l3DagSort}
                                  onSort={(k) => setL3DagSort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Op Type"
                                  sortKey="op_type"
                                  sort={l3DagSort}
                                  onSort={(k) => setL3DagSort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="L3 Grid × Block / Threads"
                                  sortKey="threads"
                                  sort={l3DagSort}
                                  onSort={(k) => setL3DagSort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Capture"
                                  sortKey="capture"
                                  sort={l3DagSort}
                                  onSort={(k) => setL3DagSort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Bound .co Kernel"
                                  sortKey="kernel"
                                  sort={l3DagSort}
                                  onSort={(k) => setL3DagSort((p) => toggleSort(p, k))}
                                  className="py-2 px-3"
                                />
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 font-mono">
                              {sortedOps.map(({ op, idx }) => (
                                <tr key={`${op.name}-${idx}`} className="hover:bg-slate-50">
                                  <td className="py-2 px-3 text-slate-400 tabular-nums">{idx}</td>
                                  <td className="py-2 px-3 text-slate-900 font-medium">
                                    {op.name}
                                  </td>
                                  <td className="py-2 px-3 text-slate-600">{op.op_type}</td>
                                  <td className="py-2 px-3 text-slate-700 whitespace-nowrap tabular-nums">
                                    {op.launch_geometry ? (
                                      <span>
                                        {formatGridBlockSummary(op.launch_geometry)}{' '}
                                        <span className="text-[10px] text-slate-500">
                                          ({formatCompactCount(op.launch_geometry.total_threads)}T)
                                        </span>
                                      </span>
                                    ) : (
                                      '—'
                                    )}
                                  </td>
                                  <td className="py-2 px-3 text-slate-600">
                                    {op.graph_capture || '—'}
                                  </td>
                                  <td className="py-2 px-3 text-slate-700 max-w-xs">
                                    <div className="flex items-center gap-1.5">
                                      <span className="truncate">
                                        {op.co_kernel || op.co_role || 'analytical'}
                                      </span>
                                      {op.co_kernel && (
                                        <button
                                          type="button"
                                          title="Inspect L2/L1 CFG"
                                          onClick={() =>
                                            setCfgModalTarget({
                                              gpu: l3Job.data?.bundle?.gpu || l3Req.gpu,
                                              co_name: op.co_kernel ?? '',
                                              operator_name: op.name,
                                            })
                                          }
                                          className="shrink-0 inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] rounded border border-indigo-200 bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
                                        >
                                          <GitBranch className="w-2.5 h-2.5" />
                                          CFG
                                        </button>
                                      )}
                                    </div>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        );
                      })()}
                    </div>
                  </div>
                    </>
                  ) : (
                    <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-xs text-amber-800">
                      Bundle preview unavailable; inspect the generated artifacts below.
                    </div>
                  )}

                  <ArtifactsStrip
                    artifactDir={l3Job.data.artifact_dir}
                    artifacts={l3Job.data.artifacts}
                    onInspect={setInspectArtifact}
                  />
                </>
              )}
            </div>
          </div>
            </>
          )}
        </div>
      )}

      {/* ================================================================= */}
      {/* L4: SERVING ENGINE STANDALONE                                     */}
      {/* ================================================================= */}
      {activeLayer === 'l4' && (
        <div className="space-y-4">
          <CliPreviewBar command={l4Cli} />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            {/* L4 Form */}
            <div className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    {t('L4 Serving Engine', 'L4 推理服务引擎')}
                  </h2>
                  <p className="text-xs text-slate-500">
                    {t(
                      'Discrete-event scheduler (DES) or analytical serving sweep',
                      '离散事件调度器 (DES) 或稳态解析吞吐扫描'
                    )}
                  </p>
                </div>
                <ModeToggle
                  value={l4Req.mode}
                  onChange={(m) => setL4Req((p) => ({ ...p, mode: m }))}
                  cycleLabel="cycle (DES)"
                  fastLabel="fast"
                />
              </div>

              <div className="grid grid-cols-2 gap-1 bg-slate-100 p-1 rounded-md text-xs">
                <button
                  type="button"
                  onClick={() => setL4InputMode('bundle')}
                  className={`py-1.5 rounded font-medium ${
                    l4InputMode === 'bundle' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {t('From L3 Bundle JSON', '从 L3 Bundle JSON 加载')}
                </button>
                <button
                  type="button"
                  onClick={() => setL4InputMode('profile')}
                  className={`py-1.5 rounded font-medium ${
                    l4InputMode === 'profile' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {t('Direct Profile', '直接选择配置')}
                </button>
              </div>

              {l4InputMode === 'bundle' ? (
                <label className="block">
                  <span className="text-xs font-medium text-slate-700">
                    L3 Bundle JSON Path (<code className="font-mono">--bundle</code>)
                  </span>
                  <input
                    type="text"
                    value={l4Req.bundle_path}
                    onChange={(e) => setL4Req((p) => ({ ...p, bundle_path: e.target.value }))}
                    placeholder="runs/ui/l3-.../01_framework_bundle.json"
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md"
                  />
                  {l3Job.data?.bundle_rel_path && l4Req.bundle_path !== l3Job.data.bundle_rel_path && (
                    <button
                      type="button"
                      onClick={() =>
                        setL4Req((p) => ({ ...p, bundle_path: l3Job.data!.bundle_rel_path }))
                      }
                      className="mt-1 text-[11px] text-rose-700 hover:underline font-mono"
                    >
                      Use latest L3 output: {l3Job.data.bundle_rel_path}
                    </button>
                  )}
                </label>
              ) : (
                <div className="space-y-2.5">
                  <label className="block">
                    <span className="text-xs font-medium text-slate-700">Profile</span>
                    <select
                      value={l4Req.profile}
                      onChange={(e) => {
                        const pid = e.target.value;
                        const def = profileDefaults[pid] ?? {};
                        setL4Req((p) => ({
                          ...p,
                          profile: pid,
                          model: def.model ?? p.model,
                          gpu: def.gpu ?? p.gpu,
                          parallel: def.parallel ?? p.parallel,
                          mtp_k: def.mtp_k ?? p.mtp_k,
                        }));
                      }}
                      className="mt-1 w-full h-9 px-2.5 text-xs border border-slate-300 rounded-md bg-white"
                    >
                      {catalog.profiles.map((pr) => (
                        <option key={pr.profile_id} value={pr.profile_id}>
                          {pr.display_name} ({pr.framework})
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="grid grid-cols-3 gap-2">
                    <label className="block col-span-3">
                      <span className="text-xs font-medium text-slate-700">Model</span>
                      <select
                        value={l4Req.model}
                        onChange={(e) => setL4Req((p) => ({ ...p, model: e.target.value }))}
                        className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {catalog.models.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block">
                      <span className="text-xs font-medium text-slate-700">GPU</span>
                      <select
                        value={l4Req.gpu}
                        onChange={(e) => setL4Req((p) => ({ ...p, gpu: e.target.value }))}
                        className="mt-1 w-full h-9 px-2 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {catalog.gpus.map((g) => (
                          <option key={g.id} value={g.id}>
                            {g.id}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block col-span-2">
                      <span className="text-xs font-medium text-slate-700">Parallel</span>
                      <select
                        value={l4Req.parallel}
                        onChange={(e) => setL4Req((p) => ({ ...p, parallel: e.target.value }))}
                        className="mt-1 w-full h-9 px-2 text-xs font-mono border border-slate-300 rounded-md bg-white"
                      >
                        {catalog.parallels.map((pa) => (
                          <option key={pa} value={pa}>
                            {pa}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>
              )}

              <div className="flex items-center justify-between pt-1 border-t border-slate-100">
                <span className="text-xs font-medium text-slate-700">L2 Oracle Mode</span>
                <ModeToggle
                  value={l4Req.oracle_mode}
                  onChange={(m) => setL4Req((p) => ({ ...p, oracle_mode: m }))}
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Workload Mode</span>
                  <select
                    value={l4Req.workload_mode}
                    onChange={(e) =>
                      setL4Req((p) => ({
                        ...p,
                        workload_mode: e.target.value as 'closed-loop' | 'open-loop',
                      }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
                  >
                    <option value="closed-loop">closed-loop</option>
                    <option value="open-loop">open-loop</option>
                  </select>
                </label>

                {l4Req.workload_mode === 'closed-loop' ? (
                  <label className="block">
                    <span className="text-xs font-medium text-slate-700">Concurrencies</span>
                    <input
                      type="text"
                      value={l4ConcsText}
                      onChange={(e) => {
                        setL4ConcsText(e.target.value);
                        const parsed = parseConcurrencies(e.target.value);
                        if (parsed.length > 0) {
                          setL4Req((p) => ({ ...p, concurrencies: parsed }));
                        }
                      }}
                      className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md"
                    />
                  </label>
                ) : (
                  <label className="block">
                    <span className="text-xs font-medium text-slate-700">QPS (req/s)</span>
                    <input
                      type="number"
                      min={0.1}
                      step={0.5}
                      value={l4Req.qps}
                      onChange={(e) =>
                        setL4Req((p) => ({
                          ...p,
                          qps: Math.max(0.1, Number.parseFloat(e.target.value) || 1),
                        }))
                      }
                      className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                    />
                  </label>
                )}

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">ISL</span>
                  <input
                    type="number"
                    min={64}
                    step={256}
                    value={l4Req.isl}
                    onChange={(e) =>
                      setL4Req((p) => ({
                        ...p,
                        isl: Math.max(64, Number.parseInt(e.target.value, 10) || 1024),
                      }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                  />
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">OSL</span>
                  <input
                    type="number"
                    min={16}
                    step={128}
                    value={l4Req.osl}
                    onChange={(e) =>
                      setL4Req((p) => ({
                        ...p,
                        osl: Math.max(16, Number.parseInt(e.target.value, 10) || 256),
                      }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                  />
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">MTP K</span>
                  <input
                    type="number"
                    min={0}
                    max={8}
                    value={l4Req.mtp_k}
                    onChange={(e) =>
                      setL4Req((p) => ({
                        ...p,
                        mtp_k: Math.max(0, Math.min(8, Number.parseInt(e.target.value, 10) || 0)),
                      }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                  />
                </label>

                <label className="block">
                  <span className="text-xs font-medium text-slate-700">Prefix Hit Rate</span>
                  <input
                    type="number"
                    min={0}
                    max={0.95}
                    step={0.05}
                    value={l4Req.prefix_hit_rate}
                    onChange={(e) =>
                      setL4Req((p) => ({
                        ...p,
                        prefix_hit_rate: Math.max(
                          0,
                          Math.min(0.95, Number.parseFloat(e.target.value) || 0)
                        ),
                      }))
                    }
                    className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
                  />
                </label>
              </div>

              <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer pt-1 border-t border-slate-100">
                <input
                  type="checkbox"
                  checked={l4Req.compare_modes}
                  onChange={(e) => setL4Req((p) => ({ ...p, compare_modes: e.target.checked }))}
                />
                Compare DES Cycle vs Fast (<code className="font-mono">--compare-modes</code>)
              </label>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={l4Job.loading || (l4InputMode === 'bundle' && !l4Req.bundle_path.trim())}
                  onClick={() =>
                    l4Job.run(
                      '/api/layers/l4',
                      l4EffectiveReq,
                      `Running L4 Serving (${l4EffectiveReq.mode})`
                    )
                  }
                  className="flex-1 h-9 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors"
                >
                  <Play className="w-3.5 h-3.5" />
                  {l4Job.loading
                    ? t(`Running L4 (${l4Job.elapsedS}s)...`, `运行 L4 中 (${l4Job.elapsedS}s)...`)
                    : t('Run L4 Serving Engine', '运行 L4 推理服务仿真')}
                </button>
                {l4Job.loading && (
                  <button
                    type="button"
                    onClick={l4Job.cancel}
                    className="h-9 px-3 inline-flex items-center gap-1 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap"
                  >
                    <Square className="w-3 h-3" />
                    {t('Stop', '停止')}
                  </button>
                )}
              </div>
            </div>

            {/* L4 Results */}
            <div className="xl:col-span-8 space-y-4">
              {l4Job.error && (
                <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 space-y-1">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    {l4Job.error.message}
                  </div>
                  {l4Job.error.details && (
                    <pre className="font-mono text-[11px] whitespace-pre-wrap text-rose-800 max-h-40 overflow-auto">
                      {l4Job.error.details}
                    </pre>
                  )}
                </div>
              )}

              {!l4Job.data ? (
                <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
                  <div className="text-sm font-semibold text-slate-900">
                    {t('L4 Serving Engine Ready', 'L4 推理服务引擎已就绪')}
                  </div>
                  <p className="text-xs text-slate-500 max-w-md mx-auto">
                    {isZh ? (
                      <>
                        直接基于已保存的 L3 产物 <code className="font-mono">01_framework_bundle.json</code> 或公开配置运行离散事件调度器 (DES)，查看 TTFT P50/P90/P99、HIP Graph 命中率、KV Cache 显存压力与并发吞吐曲线。
                      </>
                    ) : (
                      <>
                        Run the discrete-event scheduler (DES) directly from a saved L3{' '}
                        <code className="font-mono">01_framework_bundle.json</code> or profile to
                        inspect TTFT P50/P90/P99, HIP Graph capture hit rate, KV cache pressure, and
                        throughput sweeps.
                      </>
                    )}
                  </p>
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Peak Total Tok/s/GPU</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l4Summary.peakTotPerGpu, 1)}
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">
                        Mode: {l4Job.data.report.mode}
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Best Interactivity</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l4Summary.peakInteractivity, 1)} tok/s/u
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">Decode speed</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Lowest TTFT P50</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l4Summary.minTtftMs, 1)} ms
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">Time to first token</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                      <div className="text-xs text-slate-500">Oracle / Elapsed</div>
                      <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                        {formatFixed(l4Job.data.report.elapsed_s, 2)} s
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        {l4Job.data.report.oracle_calls} calls · {l4Job.data.report.oracle_hits} hits
                      </div>
                    </div>
                  </div>

                  {l4ChartData.length > 0 && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                        L4 Sweep Trend: Throughput &amp; Interactivity
                      </h3>
                      <div className="h-60">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={l4ChartData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                            <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                            <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Line
                              yAxisId="left"
                              type="monotone"
                              dataKey="tot_tok_s_gpu"
                              name="Tot tok/s/GPU"
                              stroke="#0f172a"
                              strokeWidth={2}
                            />
                            <Line
                              yAxisId="right"
                              type="monotone"
                              dataKey="interactivity"
                              name="Interactivity (tok/s/u)"
                              stroke="#be123c"
                              strokeWidth={2}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}

                  <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                    <div className="px-4 py-3 border-b border-slate-200">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        L4 Serving Sweep Metrics
                      </h3>
                    </div>
                    <div className="overflow-x-auto">
                      {(() => {
                        const sortedL4 = sortRows(l4Results, l4Sort, {
                          point: (r) => r.qps ?? r.concurrency ?? r.requested_concurrency ?? 0,
                          interactivity: (r) => r.interactivity ?? 0,
                          tot: (r) => r.tot_tok_s_gpu ?? 0,
                          ttft: (r) => r.ttft_p50_ms ?? 0,
                          itl: (r) => r.itl_p50_ms ?? 0,
                          graph: (r) => r.graph_hit_pct ?? 0,
                          kv: (r) => r.peak_kv_pct ?? 0,
                        });
                        return (
                          <table className="w-full text-xs text-right">
                            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                              <tr>
                                <SortableTh
                                  label="Point"
                                  sortKey="point"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="left"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Interactivity"
                                  sortKey="interactivity"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Tot tok/s/GPU"
                                  sortKey="tot"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="TTFT P50/P99"
                                  sortKey="ttft"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="ITL P50/P99"
                                  sortKey="itl"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="Graph%"
                                  sortKey="graph"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                                <SortableTh
                                  label="KV%"
                                  sortKey="kv"
                                  sort={l4Sort}
                                  onSort={(k) => setL4Sort((p) => toggleSort(p, k))}
                                  align="right"
                                  className="py-2 px-3"
                                />
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                              {sortedL4.map((r, i) => (
                                <tr key={i} className="hover:bg-slate-50">
                                  <td className="py-2 px-3 text-left font-medium text-slate-900">
                                    {r.point_label ??
                                      (r.qps != null
                                        ? `QPS ${r.qps}`
                                        : `C${r.concurrency ?? r.requested_concurrency ?? 0}`)}
                                  </td>
                                  <td className="py-2 px-3">{formatFixed(r.interactivity, 1)}</td>
                                  <td className="py-2 px-3 font-semibold text-slate-900">
                                    {formatFixed(r.tot_tok_s_gpu, 1)}
                                  </td>
                                  <td className="py-2 px-3">
                                    {formatFixed(r.ttft_p50_ms, 0)} /{' '}
                                    {formatFixed(r.ttft_p99_ms, 0)} ms
                                  </td>
                                  <td className="py-2 px-3">
                                    {formatFixed(r.itl_p50_ms, 1)} / {formatFixed(r.itl_p99_ms, 1)}{' '}
                                    ms
                                  </td>
                                  <td className="py-2 px-3">{formatFixed(r.graph_hit_pct, 1)}%</td>
                                  <td className="py-2 px-3">{formatFixed(r.peak_kv_pct, 1)}%</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        );
                      })()}
                    </div>
                  </div>

                  {l4Job.data.mode_comparison && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                        DES Cycle vs Fast Comparison
                      </h3>
                      <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded p-3 overflow-auto max-h-56">
                        {JSON.stringify(l4Job.data.mode_comparison, null, 2)}
                      </pre>
                    </div>
                  )}

                  <ArtifactsStrip
                    artifactDir={l4Job.data.artifact_dir}
                    artifacts={l4Job.data.artifacts}
                    onInspect={setInspectArtifact}
                  />
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {inspectArtifact && (
        <ArtifactInspectorModal
          artifact={inspectArtifact}
          onClose={() => setInspectArtifact(null)}
        />
      )}

      {cfgModalTarget && (
        <KernelCfgModal
          open
          arch={cfgModalTarget.gpu}
          coFile={cfgModalTarget.co_name}
          availableCoFiles={
            catalog.kernels.sample_files.length > 0
              ? Array.from(new Set([cfgModalTarget.co_name, ...catalog.kernels.sample_files]))
              : [cfgModalTarget.co_name]
          }
          operatorLabel={cfgModalTarget.operator_name}
          onInspectArtifact={setInspectArtifact}
          onClose={() => setCfgModalTarget(null)}
        />
      )}
    </div>
  );
};
