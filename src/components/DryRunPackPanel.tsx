import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Check,
  Copy,
  Eye,
  FolderOpen,
  Play,
  RefreshCw,
  Square,
  Terminal,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {
  ApiErrorState,
  ArtifactEntry,
  CatalogResponse,
  DryRunPackListItem,
  DryRunPackPayload,
  DryRunPackRequest,
  JobProgress,
  KvDtypeOption,
  PrecisionOption,
} from '../types';
import { cancelBackendJob, runAsyncJob, useElapsedSeconds } from '../utils/asyncJobs';
import { formatCompactTokens, formatFixed } from '../utils/simFormat';

interface DryRunPackPanelProps {
  catalog: CatalogResponse;
  onInspectArtifact: (art: ArtifactEntry) => void;
  onSendTraceToL1: (traceRelPath: string, gpu: string) => void;
  onSendBundleToL4: (bundleRelPath: string) => void;
}

type PackResultTab = 'overview' | 'isa_exec' | 'gaps' | 'artifacts';

function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '0 B';
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

export const DryRunPackPanel: React.FC<DryRunPackPanelProps> = ({
  catalog,
  onInspectArtifact,
  onSendTraceToL1,
  onSendBundleToL4,
}) => {
  const [req, setReq] = useState<DryRunPackRequest>({
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    gpus: 8,
    parallel: 'ep8',
    framework: 'sglang',
    precision: 'auto',
    kv_dtype: 'auto',
    launch_cmd: '',
    image: '',
    emit_htr: true,
    htr_ctas: 8,
    htr_waves: 4,
    htr_loop_iters: 2,
    isa_path: true,
  });

  const [dockerAvailable, setDockerAvailable] = useState<boolean>(false);
  const [savedPacks, setSavedPacks] = useState<DryRunPackListItem[]>([]);
  const [selectedPackDir, setSelectedPackDir] = useState<string>('');
  const [registryHintsFallback, setRegistryHintsFallback] = useState<Record<string, string[]>>({});
  const [payload, setPayload] = useState<DryRunPackPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [loadingList, setLoadingList] = useState<boolean>(false);
  const [progress, setProgress] = useState<JobProgress | null>(null);
  const [error, setError] = useState<ApiErrorState | null>(null);
  const [activeTab, setActiveTab] = useState<PackResultTab>('overview');
  const [copiedKey, setCopiedKey] = useState<string>('');

  const abortRef = useRef<AbortController | null>(null);
  const jobIdRef = useRef<string | null>(null);
  const seqRef = useRef(0);
  const elapsedS = useElapsedSeconds(loading);

  const refreshPackList = useCallback(async () => {
    setLoadingList(true);
    try {
      const resp = await fetch('/api/dryrun-packs');
      if (!resp.ok) return;
      const data = await resp.json();
      setDockerAvailable(Boolean(data.docker_available));
      setSavedPacks(Array.isArray(data.packs) ? data.packs : []);
      if (data.registry_hints && typeof data.registry_hints === 'object') {
        setRegistryHintsFallback(data.registry_hints);
      }
    } catch {
      // ignore transient network errors on initial list
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void refreshPackList();
    return () => {
      cancelBackendJob(jobIdRef.current);
      abortRef.current?.abort();
    };
  }, [refreshPackList]);

  const handleLoadPack = useCallback(async (relDir: string) => {
    if (!relDir) return;
    setSelectedPackDir(relDir);
    setError(null);
    setLoading(true);
    try {
      const resp = await fetch(`/api/dryrun-pack?dir=${encodeURIComponent(relDir)}`);
      const data = await resp.json();
      if (!resp.ok) {
        setError({ message: data.error || 'Failed to load dry-run pack', details: data.details });
        return;
      }
      setPayload(data as DryRunPackPayload);
    } catch (err) {
      setError({ message: err instanceof Error ? err.message : 'Failed to load dry-run pack' });
    } finally {
      setLoading(false);
    }
  }, []);

  const handleCancel = useCallback(() => {
    cancelBackendJob(jobIdRef.current);
    jobIdRef.current = null;
    abortRef.current?.abort();
    abortRef.current = null;
    seqRef.current += 1;
    setLoading(false);
    setProgress(null);
  }, []);

  const handleBuildPack = useCallback(async () => {
    cancelBackendJob(jobIdRef.current);
    jobIdRef.current = null;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const seq = ++seqRef.current;

    setLoading(true);
    setError(null);
    setProgress({
      stage: `Building Zero-GPU Dry-Run Pack (${req.framework} · ${req.model} · ${req.gpu}x${req.gpus})`,
      sim_calls: 0,
      cache_hits: 0,
    });
    try {
      const outcome = await runAsyncJob<DryRunPackPayload>({
        endpoint: '/api/dryrun-pack/build',
        body: req,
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
      setPayload(outcome.data);
      setSelectedPackDir(outcome.data.pack_dir);
      void refreshPackList();
    } catch (err) {
      if (seq !== seqRef.current) return;
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setError({ message: err instanceof Error ? err.message : 'Dry-run pack build failed' });
    } finally {
      if (seq === seqRef.current) {
        setLoading(false);
        setProgress(null);
        abortRef.current = null;
        jobIdRef.current = null;
      }
    }
  }, [req, refreshPackList]);

  const cliPreview = useMemo(() => {
    const parts = [
      'python3 tools/dryrun_pack.py',
      `--model ${req.model}`,
      `--gpu ${req.gpu}`,
      `--gpus ${req.gpus}`,
      `--parallel ${req.parallel}`,
      `--framework ${req.framework}`,
    ];
    if (req.image.trim() && dockerAvailable) {
      parts.push(`--image ${req.image.trim()}`);
      if (!req.isa_path) parts.push('--no-isa-path');
    } else {
      parts.push('--no-probe --no-container-dryrun --no-isa-path');
    }
    if (!req.emit_htr) parts.push('--no-emit-htr');
    if (req.precision !== 'auto') parts.push(`--precision ${req.precision}`);
    if (req.kv_dtype !== 'auto') parts.push(`--kv-dtype ${req.kv_dtype}`);
    return parts.join(' ');
  }, [req, dockerAvailable]);

  const copyText = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(''), 1500);
    });
  };

  const rolesList = useMemo(() => {
    const roles = payload?.pack?.l2?.roles ?? {};
    return Object.values(roles).sort((a, b) => a.role.localeCompare(b.role));
  }, [payload]);

  const isaBackendChartData = useMemo(() => {
    const byB = payload?.pack?.isa_path?.summary?.by_backend ?? {};
    return Object.entries(byB)
      .sort((a, b) => b[1] - a[1])
      .map(([backend, count]) => ({ backend, count }));
  }, [payload]);

  const registryHints = payload?.registry_hints ?? registryHintsFallback;

  const deepseekExec = (payload?.deepseek_exec_info ?? null) as Record<string, unknown> | null;
  const cudaGraphEff = (
    ((deepseekExec?.cuda_graph as Record<string, unknown> | undefined)?.effective ?? null) as
      | Record<string, Record<string, unknown>>
      | null
  );
  const simOverrides = (deepseekExec?.sim_overrides ?? null) as Record<string, unknown> | null;

  return (
    <div className="space-y-4">
      {/* CLI Preview Bar */}
      <div className="bg-slate-900 text-slate-100 rounded-lg px-3.5 py-2.5 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <Terminal className="w-3.5 h-3.5 text-slate-400 shrink-0" />
          <code className="text-xs font-mono text-slate-100 truncate select-all">
            {payload?.cli_command || cliPreview}
          </code>
        </div>
        <button
          type="button"
          onClick={() => copyText('cli', payload?.cli_command || cliPreview)}
          className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded transition-colors shrink-0"
        >
          {copiedKey === 'cli' ? (
            <Check className="w-3.5 h-3.5 text-emerald-400" />
          ) : (
            <Copy className="w-3.5 h-3.5" />
          )}
          {copiedKey === 'cli' ? 'Copied' : 'Copy CLI'}
        </button>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        {/* Left Config & Saved Pack Selector */}
        <div className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Zero-GPU Dry-Run Capture Pack</h2>
              <p className="text-xs text-slate-500">
                Build L1–L4 inputs, <code className="font-mono">.co</code> loop audits,{' '}
                <code className="font-mono">.htr</code> traces &amp; ISA/registry inspection
              </p>
            </div>
          </div>

          {/* Existing Pack Loader */}
          <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Saved Packs ({savedPacks.length})
              </span>
              <button
                type="button"
                onClick={() => void refreshPackList()}
                className="text-[11px] font-medium text-slate-600 hover:text-slate-900 inline-flex items-center gap-1"
              >
                <RefreshCw className={`w-3 h-3 ${loadingList ? 'animate-spin' : ''}`} />
                Refresh
              </button>
            </div>
            {savedPacks.length === 0 ? (
              <div className="text-[11px] text-slate-500">
                No packs under <code className="font-mono">runs/</code> yet. Build one below or
                place a container-captured pack in <code className="font-mono">runs/</code>.
              </div>
            ) : (
              <select
                value={selectedPackDir}
                onChange={(e) => void handleLoadPack(e.target.value)}
                className="w-full h-8 px-2 text-xs font-mono border border-slate-300 rounded bg-white"
              >
                <option value="">Select a saved pack to inspect...</option>
                {savedPacks.map((p) => (
                  <option key={p.rel_dir} value={p.rel_dir}>
                    {p.rel_dir} ({p.framework} · {p.gpu}x{p.gpus} · {p.parallel} · {p.htr_count}{' '}
                    htr)
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Target Parameters */}
          <div className="grid grid-cols-2 gap-3">
            <label className="block col-span-2">
              <span className="text-xs font-medium text-slate-700">Model</span>
              <select
                value={req.model}
                onChange={(e) => setReq((p) => ({ ...p, model: e.target.value }))}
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
              <span className="text-xs font-medium text-slate-700">Framework</span>
              <select
                value={req.framework}
                onChange={(e) =>
                  setReq((p) => ({ ...p, framework: e.target.value as 'sglang' | 'vllm' }))
                }
                className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md bg-white"
              >
                <option value="sglang">sglang</option>
                <option value="vllm">vllm</option>
              </select>
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-700">GPU</span>
              <select
                value={req.gpu}
                onChange={(e) => setReq((p) => ({ ...p, gpu: e.target.value }))}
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
              <span className="text-xs font-medium text-slate-700">GPUs</span>
              <input
                type="number"
                min={1}
                max={256}
                value={req.gpus}
                onChange={(e) =>
                  setReq((p) => ({
                    ...p,
                    gpus: Math.max(1, Number.parseInt(e.target.value, 10) || 8),
                  }))
                }
                className="mt-1 w-full h-9 px-2.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md"
              />
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-700">Parallelism</span>
              <select
                value={req.parallel}
                onChange={(e) => setReq((p) => ({ ...p, parallel: e.target.value }))}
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
                value={req.precision}
                onChange={(e) =>
                  setReq((p) => ({ ...p, precision: e.target.value as PrecisionOption }))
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
                value={req.kv_dtype}
                onChange={(e) =>
                  setReq((p) => ({ ...p, kv_dtype: e.target.value as KvDtypeOption }))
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
              Launch Command (<code className="font-mono">--launch-cmd</code>)
            </span>
            <textarea
              rows={2}
              value={req.launch_cmd}
              onChange={(e) => setReq((p) => ({ ...p, launch_cmd: e.target.value }))}
              placeholder="Optional: SGLANG_USE_AITER=1 python3 -m sglang.launch_server ..."
              className="mt-1 w-full p-2 text-xs font-mono border border-slate-300 rounded-md"
            />
          </label>

          <label className="block">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-700">
                Docker Image (Optional)
              </span>
              <span className="text-[11px] font-mono text-slate-500">
                {dockerAvailable ? 'Docker detected' : 'Host-local mode (no Docker)'}
              </span>
            </div>
            <input
              type="text"
              value={req.image}
              disabled={!dockerAvailable}
              onChange={(e) => setReq((p) => ({ ...p, image: e.target.value }))}
              placeholder={
                dockerAvailable
                  ? 'e.g. lmsysorg/sglang-rocm:v0.5.19-rocm700'
                  : 'Docker CLI unavailable on host; runs host-local L1~L4 pack'
              }
              className="mt-1 w-full h-9 px-2.5 text-xs font-mono border border-slate-300 rounded-md disabled:bg-slate-100 disabled:text-slate-500"
            />
          </label>

          <div className="space-y-2 pt-1 border-t border-slate-100">
            <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={req.emit_htr}
                onChange={(e) => setReq((p) => ({ ...p, emit_htr: e.target.checked }))}
                className="mt-0.5 rounded border-slate-300 shrink-0"
              />
              <span>
                Emit compact <code className="font-mono">.htr</code> traces from bound{' '}
                <code className="font-mono">.co</code> kernels
              </span>
            </label>
            {dockerAvailable && (
              <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={req.isa_path}
                  onChange={(e) => setReq((p) => ({ ...p, isa_path: e.target.checked }))}
                  className="mt-0.5 rounded border-slate-300 shrink-0"
                />
                <span>
                  Build full execution-path ISA pack (<code className="font-mono">isa_path.json</code>)
                </span>
              </label>
            )}
          </div>

          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              disabled={loading}
              onClick={() => void handleBuildPack()}
              className="flex-1 h-9 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-60 rounded-md transition-colors"
            >
              <Play className="w-3.5 h-3.5" />
              {loading ? `Building Pack (${elapsedS}s)...` : 'Build Zero-GPU Dry-Run Pack'}
            </button>
            {loading && (
              <button
                type="button"
                onClick={handleCancel}
                className="h-9 px-3 inline-flex items-center gap-1 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md"
              >
                <Square className="w-3 h-3" />
                Stop
              </button>
            )}
          </div>

          {loading && progress && (
            <div className="text-xs font-mono text-slate-600 bg-slate-50 border border-slate-200 rounded p-2.5">
              {progress.stage} ({elapsedS}s)
            </div>
          )}
        </div>

        {/* Right Pack Inspector */}
        <div className="xl:col-span-8 space-y-4">
          {error && (
            <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 space-y-1">
              <div className="font-semibold flex items-center gap-1.5">
                <AlertCircle className="w-4 h-4 shrink-0" />
                {error.message}
              </div>
              {error.details && (
                <pre className="font-mono text-[11px] whitespace-pre-wrap text-rose-800 max-h-40 overflow-auto">
                  {error.details}
                </pre>
              )}
            </div>
          )}

          {!payload ? (
            <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
              <div className="text-sm font-semibold text-slate-900">
                Zero-GPU Dry-Run Capture Pack &amp; ISA Inspector
              </div>
              <p className="text-xs text-slate-500 max-w-lg mx-auto">
                Build a self-contained L1–L4 dry-run pack (framework bundle, HBM budget,{' '}
                <code className="font-mono">.co</code> primary-loop audit, compact{' '}
                <code className="font-mono">.htr</code> traces, and GPU-gap checklist) or open any
                container-captured pack containing <code className="font-mono">isa_path.json</code>,{' '}
                <code className="font-mono">deepseek_exec_info.json</code>, and{' '}
                <code className="font-mono">sglang_kernels_registry.json</code>.
              </p>
            </div>
          ) : (
            <>
              {/* Handoff Header */}
              <div className="bg-slate-900 text-white rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs text-slate-300">
                    Dry-Run Pack · {String(payload.pack.target.framework ?? 'sglang')} ·{' '}
                    {String(payload.pack.target.model ?? '')} ·{' '}
                    {String(payload.pack.target.gpu ?? '')}×{String(payload.pack.target.gpus ?? 8)}{' '}
                    · {String(payload.pack.target.parallel ?? '')}
                  </div>
                  <code className="text-xs font-mono text-white block truncate mt-0.5">
                    {payload.pack_dir} ({formatFixed(payload.pack.elapsed_s, 2)}s)
                  </code>
                </div>
                <button
                  type="button"
                  onClick={() => onSendBundleToL4(`${payload.pack_dir}/framework_bundle.json`)}
                  className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-semibold bg-rose-700 hover:bg-rose-600 text-white rounded-md transition-colors shrink-0"
                >
                  Use Bundle in L4
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>

              {/* KPI Strip */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                  <div className="text-xs text-slate-500">Bound .co Ops</div>
                  <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                    {payload.pack.l2.coverage?.ops_with_bound_co ?? 0} /{' '}
                    {payload.pack.l2.coverage?.ops_total ?? 0}
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                    {payload.pack.l2.coverage?.roles_with_existing_co ?? 0}/
                    {payload.pack.l2.coverage?.roles_total ?? 0} roles present
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                  <div className="text-xs text-slate-500">Generated .htr Traces</div>
                  <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                    {Object.keys(payload.pack.l1?.inputs?.traces ?? {}).length}
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                    ready for L1 microarch
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                  <div className="text-xs text-slate-500">KV Pool / GPU</div>
                  <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                    {formatFixed(payload.pack.l3.hbm_budget?.kv_pool_per_gpu_gb ?? 0, 1)} GB
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                    {formatCompactTokens(payload.pack.l3.hbm_budget?.max_tokens_per_gpu ?? 0)}{' '}
                    tok/GPU
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                  <div className="text-xs text-slate-500">ISA Path / GPU Gaps</div>
                  <div className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                    {payload.pack.isa_path?.summary?.mean_decode_pct != null
                      ? `${formatFixed(payload.pack.isa_path.summary.mean_decode_pct, 1)}%`
                      : `${(payload.pack.gaps ?? []).length} gaps`}
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                    {payload.pack.isa_path?.summary
                      ? `${payload.pack.isa_path.summary.total_htr ?? 0} ISA .htr files`
                      : 'host-local pack'}
                  </div>
                </div>
              </div>

              {/* Sub-Navigation */}
              <div className="border-b border-slate-200 flex flex-wrap gap-1">
                {(
                  [
                    { id: 'overview', label: `L2/L1 .co & .htr Roles (${rolesList.length})` },
                    { id: 'isa_exec', label: 'ISA Path, Exec Probe & Registry' },
                    { id: 'gaps', label: `GPU Verification Gaps (${(payload.pack.gaps ?? []).length})` },
                    { id: 'artifacts', label: `Artifacts (${payload.artifacts.length})` },
                  ] as Array<{ id: PackResultTab; label: string }>
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                      activeTab === tab.id
                        ? 'border-rose-700 text-slate-900'
                        : 'border-transparent text-slate-500 hover:text-slate-800'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {/* TAB 1: L2/L1 .co & .htr Plan */}
              {activeTab === 'overview' && (
                <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                  <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Kernel Role Binding, Primary Loop Audit &amp; Compact .htr Traces
                    </h3>
                    <span className="text-[11px] font-mono text-slate-500">
                      {payload.pack.l3.graph_source}
                    </span>
                  </div>
                  <div className="overflow-x-auto max-h-96">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                        <tr>
                          <th className="py-2 px-3 font-medium">Role</th>
                          <th className="py-2 px-3 font-medium">Bound .co</th>
                          <th className="py-2 px-3 font-medium text-right">MFMA / iter</th>
                          <th className="py-2 px-3 font-medium text-right">FLOPs / iter / wave</th>
                          <th className="py-2 px-3 font-medium text-right">.htr Size</th>
                          <th className="py-2 px-3 font-medium text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {rolesList.map((r) => {
                          const htrRel = r.htr ? `${payload.pack_dir}/${r.htr}` : '';
                          return (
                            <tr key={r.role} className="hover:bg-slate-50">
                              <td className="py-2 px-3 text-slate-900 font-medium">
                                <div>{r.role}</div>
                                <div className="text-[11px] font-sans text-slate-500 truncate max-w-[180px]">
                                  {r.ops.join(', ')}
                                </div>
                              </td>
                              <td className="py-2 px-3 text-slate-700 max-w-[200px] truncate">
                                {r.bound_co ? r.bound_co.split('/').pop() : '—'}
                              </td>
                              <td className="py-2 px-3 text-right text-slate-700">
                                {r.primary_loop?.prim_mfma_count ??
                                  r.primary_loop?.mfma_per_iter ??
                                  r.audit?.mfma_static ??
                                  '—'}
                              </td>
                              <td className="py-2 px-3 text-right text-slate-700">
                                {(r.primary_loop?.prim_mfma_flops_per_wave ??
                                  r.primary_loop?.flops_per_iter_per_wave) != null
                                  ? Number(
                                      r.primary_loop?.prim_mfma_flops_per_wave ??
                                        r.primary_loop?.flops_per_iter_per_wave
                                    ).toLocaleString()
                                  : '—'}
                              </td>
                              <td className="py-2 px-3 text-right text-slate-600">
                                {r.htr_bytes != null ? formatBytes(r.htr_bytes) : '—'}
                              </td>
                              <td className="py-2 px-3 text-right">
                                {htrRel ? (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      onSendTraceToL1(
                                        htrRel,
                                        String(payload.pack.target.gpu ?? 'mi300x')
                                      )
                                    }
                                    className="h-7 px-2 inline-flex items-center gap-1 whitespace-nowrap text-[11px] font-sans font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded"
                                  >
                                    Run in L1
                                    <ArrowRight className="w-3 h-3 shrink-0" />
                                  </button>
                                ) : (
                                  <span className="text-[11px] font-sans text-slate-400 whitespace-nowrap">
                                    no .htr
                                  </span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* TAB 2: ISA Path, SGLang Exec Probe & Kernel Registry */}
              {activeTab === 'isa_exec' && (
                <div className="space-y-4">
                  {/* Full Execution-Path ISA Pack */}
                  {payload.pack.isa_path?.summary ? (
                    <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                          Full Execution-Path ISA Pack (isa_path.json)
                        </h3>
                        <span className="text-xs font-mono text-slate-600 tabular-nums">
                          Framework {payload.pack.isa_path.summary.framework_ops_with_htr}/
                          {payload.pack.isa_path.summary.framework_ops_unique} · ATen{' '}
                          {payload.pack.isa_path.summary.aten_ops_with_htr}/
                          {payload.pack.isa_path.summary.aten_ops_unique} · Mean Decode{' '}
                          {formatFixed(payload.pack.isa_path.summary.mean_decode_pct ?? 0, 1)}%
                        </span>
                      </div>
                      {isaBackendChartData.length > 0 && (
                        <div className="h-48">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart
                              data={isaBackendChartData}
                              layout="vertical"
                              margin={{ left: 16, right: 16 }}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                              <XAxis type="number" tick={{ fontSize: 11 }} />
                              <YAxis
                                dataKey="backend"
                                type="category"
                                width={110}
                                tick={{ fontSize: 11 }}
                              />
                              <Tooltip />
                              <Bar dataKey="count" name="Ops" fill="#0f172a" radius={[0, 3, 3, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="bg-white border border-slate-200 rounded-lg p-4 text-xs text-slate-600">
                      <div className="font-semibold text-slate-900">
                        Container ISA Path Pack (isa_path.json) not captured in this pack
                      </div>
                      <p className="mt-1">
                        Run <code className="font-mono">tools/dryrun_pack.py --image &lt;rocm-image&gt;</code>{' '}
                        on a Docker-enabled host to resolve <code className="font-mono">aiter_so</code>,{' '}
                        <code className="font-mono">sgl_kernel_so</code>,{' '}
                        <code className="font-mono">triton_aot</code>,{' '}
                        <code className="font-mono">hipcc_mori</code>,{' '}
                        <code className="font-mono">torch_aten</code>, and{' '}
                        <code className="font-mono">hipblaslt</code> binaries. Any pack placed under{' '}
                        <code className="font-mono">runs/</code> will automatically display full
                        backend charts here.
                      </p>
                    </div>
                  )}

                  {/* SGLang DeepSeek Execution Probe */}
                  {deepseekExec && (
                    <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        SGLang DeepSeek Execution &amp; HIP Graph Introspection
                      </h3>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
                        <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                          <div className="text-slate-500 font-sans">Decode HIP Graph</div>
                          <div className="text-slate-900 font-semibold mt-0.5">
                            {String(cudaGraphEff?.decode?.backend ?? '—')}
                          </div>
                        </div>
                        <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                          <div className="text-slate-500 font-sans">Prefill HIP Graph</div>
                          <div className="text-slate-900 font-semibold mt-0.5">
                            {String(cudaGraphEff?.prefill?.backend ?? '—')}
                          </div>
                        </div>
                        <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                          <div className="text-slate-500 font-sans">Sim Graph Mode</div>
                          <div className="text-slate-900 font-semibold mt-0.5">
                            {String(simOverrides?.hip_graph_mode ?? '—')}
                          </div>
                        </div>
                        <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
                          <div className="text-slate-500 font-sans">Captured Buckets</div>
                          <div className="text-slate-900 font-semibold mt-0.5">
                            {Array.isArray(simOverrides?.hip_graph_buckets)
                              ? simOverrides.hip_graph_buckets.length
                              : 0}
                          </div>
                        </div>
                      </div>
                      {Boolean(cudaGraphEff?.prefill?.first_matched_disable_rule) && (
                        <div className="text-xs font-mono text-amber-800 bg-amber-50 border border-amber-200 rounded px-3 py-2">
                          Prefill disable rule:{' '}
                          {String(cudaGraphEff?.prefill?.first_matched_disable_rule ?? '')}
                        </div>
                      )}
                    </div>
                  )}

                  {/* SGLang Kernel Registry / DeepSeek Op Hints */}
                  <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                    <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        SGLang Unified Kernel Registry Mapping (DeepSeek-R1 Ops)
                      </h3>
                      <span className="text-[11px] font-mono text-slate-500">
                        {payload.sglang_kernels_registry?.ok
                          ? `${Number(payload.sglang_kernels_registry.hip_n_ops ?? 0)} HIP ops probed`
                          : 'static DeepSeek op hints'}
                      </span>
                    </div>
                    <div className="overflow-x-auto max-h-72">
                      <table className="w-full text-xs text-left">
                        <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                          <tr>
                            <th className="py-2 px-3 font-medium">Execution Graph Op</th>
                            <th className="py-2 px-3 font-medium">sglang.kernels Registry IDs</th>
                            <th className="py-2 px-3 font-medium">Dispatch Path</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {Object.entries(registryHints).map(([opName, ids]) => (
                            <tr key={opName} className="hover:bg-slate-50">
                              <td className="py-2 px-3 text-slate-900 font-medium">{opName}</td>
                              <td className="py-2 px-3 text-slate-700">
                                {ids.length > 0 ? ids.join(', ') : '—'}
                              </td>
                              <td className="py-2 px-3 font-sans text-slate-500">
                                {ids.length > 0
                                  ? 'Unified sglang.kernels registry'
                                  : 'Direct AITER / sgl_kernel / MoRI call'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 3: Honesty Contract — GPU Verification Gaps */}
              {activeTab === 'gaps' && (
                <div className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-100">
                  {(payload.pack.gaps ?? []).map((gap, idx) => (
                    <div key={`${gap.item}-${idx}`} className="p-4 space-y-2">
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <div className="text-xs font-semibold text-slate-900">{gap.item}</div>
                          <div className="text-xs text-slate-600 mt-0.5">{gap.why}</div>
                        </div>
                        <button
                          type="button"
                          onClick={() => copyText(`gap-${idx}`, gap.how_to_fill)}
                          className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded shrink-0"
                        >
                          {copiedKey === `gap-${idx}` ? (
                            <Check className="w-3.5 h-3.5 text-emerald-700" />
                          ) : (
                            <Copy className="w-3.5 h-3.5" />
                          )}
                          {copiedKey === `gap-${idx}` ? 'Copied' : 'Copy Cmd'}
                        </button>
                      </div>
                      <code className="block text-[11px] font-mono text-slate-700 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5 break-all">
                        {gap.how_to_fill}
                      </code>
                    </div>
                  ))}
                </div>
              )}

              {/* TAB 4: Artifacts */}
              {activeTab === 'artifacts' && (
                <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <FolderOpen className="w-4 h-4 text-slate-500 shrink-0" />
                      <code className="text-xs font-mono text-slate-800 truncate">
                        {payload.pack_dir}
                      </code>
                    </div>
                    <button
                      type="button"
                      onClick={() => copyText('dir', payload.pack_dir)}
                      className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded"
                    >
                      {copiedKey === 'dir' ? (
                        <Check className="w-3.5 h-3.5 text-emerald-700" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" />
                      )}
                      {copiedKey === 'dir' ? 'Copied' : 'Copy Dir'}
                    </button>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {payload.artifacts.map((art) => (
                      <div
                        key={art.rel_path}
                        className="border border-slate-200 rounded-md p-2.5 flex items-center justify-between gap-2"
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-mono font-medium text-slate-900 truncate">
                            {art.name}
                          </div>
                          <div className="text-[11px] text-slate-500 truncate">
                            {art.description}
                          </div>
                          <div className="text-[11px] font-mono text-slate-400 tabular-nums mt-0.5">
                            {formatBytes(art.size_bytes)}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => onInspectArtifact(art)}
                          className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded shrink-0"
                        >
                          <Eye className="w-3.5 h-3.5" />
                          Inspect
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
