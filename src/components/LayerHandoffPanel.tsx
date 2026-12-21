import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  Check,
  Copy,
  Download,
  ExternalLink,
  FolderOpen,
  FileText,
  GitBranch,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {
  ArtifactEntry,
  E2EPipelineReport,
  FrameworkBundlePreview,
  LayerComputeProbeResult,
  LayerIoProbeResult,
  SimulationRunPayload,
} from '../types';
import { downloadArtifactViaFetch } from '../utils/download';
import { computeHbmBreakdown, formatCompactTokens, formatFixed } from '../utils/simFormat';
import {
  formatCompactCount,
  formatGridBlockSummary,
  sortRows,
  toggleSort,
  type SortState,
} from '../utils/tableSort';
import { FrameworkGraphsPanel } from './FrameworkGraphsPanel';
import { KernelCfgModal } from './KernelCfgPanel';
import { KernelStoreAuditCard } from './KernelStoreAuditCard';
import { SortableTh } from './SortableTh';

export type HandoffTab = 'l3' | 'l2' | 'l1' | 'l4' | 'files';

interface LayerHandoffPanelProps {
  report: E2EPipelineReport;
  frameworkBundle?: FrameworkBundlePreview | null;
  layerIoProbe?: LayerIoProbeResult | null;
  layerComputeProbe?: LayerComputeProbeResult | null;
  resolvedHwSummary?: SimulationRunPayload['resolved_hw_summary'];
  artifactDir?: string;
  artifacts?: ArtifactEntry[];
  markdown?: string;
  controlledTab?: HandoffTab;
  hideHeaderAndTabs?: boolean;
  availableCoFiles?: string[];
  onInspectArtifact: (artifact: ArtifactEntry) => void;
  onOpenStandaloneLayer?: (layer: 'l1' | 'l2' | 'l3' | 'l4', bundlePath?: string) => void;
  onNavigateLayer?: (layer: 'l2' | 'l1' | 'l4') => void;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${Math.round(bytes)} B`;
}

function formatShortCo(coPath: string): string {
  if (!coPath) return '—';
  const parts = coPath.split('/');
  const base = parts[parts.length - 1] || coPath;
  return base.length > 34 ? `${base.slice(0, 31)}...` : base;
}

function bottleneckColor(bn: string): string {
  if (bn === 'compute') return '#be123c';
  if (bn === 'comm') return '#d97706';
  if (bn === 'launch') return '#64748b';
  return '#0f172a';
}

function bottleneckBadgeClass(bn: string): string {
  if (bn === 'compute') return 'text-rose-700 font-semibold';
  if (bn === 'comm') return 'text-amber-700 font-semibold';
  if (bn === 'launch') return 'text-slate-600 font-medium';
  return 'text-slate-900 font-semibold';
}

export const LayerHandoffPanel: React.FC<LayerHandoffPanelProps> = ({
  report,
  frameworkBundle,
  layerIoProbe,
  layerComputeProbe,
  resolvedHwSummary,
  artifactDir,
  artifacts = [],
  markdown = '',
  controlledTab,
  hideHeaderAndTabs = false,
  availableCoFiles = [],
  onInspectArtifact,
  onOpenStandaloneLayer,
  onNavigateLayer,
}) => {
  const [internalTab, setInternalTab] = useState<HandoffTab>('l3');
  const [cfgModal, setCfgModal] = useState<{
    coFile: string;
    operatorLabel: string;
    catalogId?: string;
    kernelFilter?: string;
  } | null>(null);
  const activeTab = controlledTab ?? internalTab;
  const [opView, setOpView] = useState<'moe' | 'dense' | 'tail' | 'mtp'>('moe');
  const [l2PhaseFilter, setL2PhaseFilter] = useState<'all' | 'decode' | 'prefill'>('all');
  const [copiedDir, setCopiedDir] = useState(false);

  const [l3Sort, setL3Sort] = useState<SortState<'idx' | 'name' | 'op_type' | 'threads' | 'scope' | 'capture' | 'deps'> | null>(null);
  const [l2Sort, setL2Sort] = useState<SortState<'name' | 'phase' | 'threads' | 'latency' | 'flops' | 'hbm' | 'ai' | 'bottleneck'> | null>(null);
  const [ioLinkSort, setIoLinkSort] = useState<SortState<'link_id' | 'link_type' | 'util' | 'bytes'> | null>(null);
  const [artSort, setArtSort] = useState<SortState<'layer' | 'name' | 'size'> | null>(null);
  const [l1KernelSort, setL1KernelSort] = useState<
    SortState<'name' | 'cycles' | 'tflops' | 'hbm' | 'cache' | 'waves' | 'bottleneck'> | null
  >(null);
  const [l1DieSort, setL1DieSort] = useState<
    SortState<'die_id' | 'kind' | 'gpu' | 'tx' | 'rx' | 'hbm' | 'fabric'> | null
  >(null);

  const fw = report.framework_summary;
  const ks = report.kernel_summary;
  const sv = report.serving_report;
  const prov = fw.provenance;
  const bundleArtifact = artifacts.find((a) => a.name === '01_framework_bundle.json');
  const layerProbeArtifact = artifacts.find((a) => a.name === '02_layer_probe.json');
  const ioProbeArtifact = artifacts.find((a) => a.name === '02_io_probe.json');

  const handleCopyDir = () => {
    if (!artifactDir) return;
    navigator.clipboard?.writeText(artifactDir).catch(() => {});
    setCopiedDir(true);
    window.setTimeout(() => setCopiedDir(false), 1500);
  };

  // ==================== L3 Derived Data ====================
  const opsToDisplay = useMemo(() => {
    if (opView === 'moe') return frameworkBundle?.moe_layer_ops ?? [];
    if (opView === 'dense') return frameworkBundle?.dense_layer_ops ?? [];
    if (opView === 'tail') return frameworkBundle?.tail_ops ?? [];
    return frameworkBundle?.mtp_draft_ops ?? [];
  }, [opView, frameworkBundle]);

  const totalOpsCount = useMemo(() => {
    if (opView === 'moe') return frameworkBundle?.total_moe_ops ?? fw.graph_summary.moe_layer_op_count;
    if (opView === 'dense') return frameworkBundle?.total_dense_ops ?? fw.graph_summary.dense_layer_op_count;
    if (opView === 'tail') return frameworkBundle?.total_tail_ops ?? 0;
    return frameworkBundle?.total_mtp_ops ?? 0;
  }, [opView, frameworkBundle, fw]);

  const l3OpTypeChartData = useMemo(() => {
    const counts = fw.graph_summary.op_type_counts ?? {};
    const shortType = (t: string) =>
      t
        .replace('comm_ep_dispatch', 'ep_disp')
        .replace('comm_ep_combine', 'ep_comb')
        .replace('comm_allreduce', 'allred')
        .replace('mla_absorb', 'mla_abs')
        .replace('mla_attn', 'mla')
        .replace('moe_router', 'router')
        .replace('moe_ffn', 'moe');
    return Object.entries(counts)
      .map(([type, count]) => ({ type: shortType(type), fullType: type, count: Number(count) }))
      .sort((a, b) => b.count - a.count);
  }, [fw]);

  const l3HbmBudget = frameworkBundle?.hbm_budget ?? report.serving_report.hbm_budget ?? fw.hbm_summary;
  const l3HbmSegments = useMemo(() => computeHbmBreakdown(l3HbmBudget), [l3HbmBudget]);

  // ==================== L2 Derived Data ====================
  const l2 = layerComputeProbe?.l2_summary ?? null;
  const l1 = layerComputeProbe?.l1_summary ?? null;
  const wsSample = layerComputeProbe?.workload_sample ?? null;
  const activeCatalogId =
    l2?.kernel_store_audit?.catalog_id && l2.kernel_store_audit.catalog_id !== 'builtin'
      ? l2.kernel_store_audit.catalog_id
      : undefined;

  const l2PhaseChartData = useMemo(() => {
    if (!l2) return [];
    return [
      {
        phase: `Decode (C=${wsSample?.concurrency ?? '—'})`,
        Projections: l2.decode.per_layer_us.proj,
        Attention: l2.decode.per_layer_us.attn,
        'MoE / FFN': l2.decode.per_layer_us.ffn,
        'Glue / Norm': l2.decode.per_layer_us.glue,
        Comm: l2.decode.per_layer_us.comm,
      },
      {
        phase: `Prefill (${wsSample?.prefill_chunk_tokens ?? '—'}t)`,
        Projections: l2.prefill.per_layer_us.proj,
        Attention: l2.prefill.per_layer_us.attn,
        'MoE / FFN': l2.prefill.per_layer_us.ffn,
        'Glue / Norm': l2.prefill.per_layer_us.glue,
        Comm: l2.prefill.per_layer_us.comm,
      },
    ];
  }, [l2, wsSample]);

  const l2FilteredOps = useMemo(() => {
    if (!l2) return [];
    if (l2PhaseFilter === 'all') return l2.operators;
    return l2.operators.filter((op) => op.phase === l2PhaseFilter);
  }, [l2, l2PhaseFilter]);

  const l3SortedOps = useMemo(() => {
    const indexed = opsToDisplay.map((op, idx) => ({ op, idx }));
    return sortRows(indexed, l3Sort, {
      idx: (r) => r.idx,
      name: (r) => r.op.name,
      op_type: (r) => r.op.op_type,
      threads: (r) => r.op.launch_geometry?.total_threads ?? 0,
      scope: (r) => `${r.op.parallel_scope ?? ''}:${r.op.stream ?? ''}`,
      capture: (r) => r.op.graph_capture ?? '',
      deps: (r) => r.op.deps?.length ?? 0,
    });
  }, [opsToDisplay, l3Sort]);

  const l2SortedOps = useMemo(() => {
    return sortRows(l2FilteredOps, l2Sort, {
      name: (op) => op.name,
      phase: (op) => op.phase,
      threads: (op) => op.launch_geometry?.total_threads ?? 0,
      latency: (op) => op.latency_us,
      flops: (op) => op.flops_gflop,
      hbm: (op) => op.hbm_bytes_mb,
      ai: (op) => op.arithmetic_intensity,
      bottleneck: (op) => op.bottleneck,
    });
  }, [l2FilteredOps, l2Sort]);

  const sortedIoLinks = useMemo(() => {
    const links = layerIoProbe?.bottleneck_links ?? [];
    return sortRows(links, ioLinkSort, {
      link_id: (lk) => lk.link_id,
      link_type: (lk) => lk.link_type,
      util: (lk) => lk.utilization_pct,
      bytes: (lk) => lk.bytes_mb,
    });
  }, [layerIoProbe?.bottleneck_links, ioLinkSort]);

  const sortedArtifacts = useMemo(() => {
    return sortRows(artifacts, artSort, {
      layer: (a) => a.layer,
      name: (a) => a.name,
      size: (a) => a.size_bytes,
    });
  }, [artifacts, artSort]);

  const handleGraphNavigate = (layer: 'l2' | 'l1' | 'l4') => {
    if (onNavigateLayer) {
      onNavigateLayer(layer);
    } else {
      setInternalTab(layer);
    }
  };

  const l2TopOpsChart = useMemo(() => {
    return [...l2FilteredOps]
      .sort((a, b) => b.latency_us - a.latency_us)
      .slice(0, 7)
      .map((op) => ({
        name: op.name.replace('_dispatch_combine', '').replace('rmsnorm_rope_quant', 'norm_rope_qnt'),
        latency_us: op.latency_us,
        bottleneck: op.bottleneck,
      }));
  }, [l2FilteredOps]);

  // ==================== L1 Derived Data ====================
  const l1RooflineChartData = useMemo(() => {
    if (!l2) return [];
    const compactKernel = (name: string) =>
      name
        .replace('qkv_o_proj_decode', 'qkv(D)')
        .replace('qkv_o_proj_prefill', 'qkv(P)')
        .replace('mla_decode', 'mla(D)')
        .replace('mla_prefill', 'mla(P)')
        .replace('fmoe_stage1_decode', 'moe1(D)')
        .replace('fmoe_stage2_decode', 'moe2(D)')
        .replace('fmoe_fused_prefill', 'moe(P)')
        .replace('rmsnorm_rope_quant_decode', 'norm(D)')
        .replace('rmsnorm_rope_quant_prefill', 'norm(P)')
        .replace('_decode', '(D)')
        .replace('_prefill', '(P)');
    return l2.operators
      .filter((op) => op.op_type !== 'comm')
      .map((op) => ({
        name: compactKernel(op.name),
        fullName: op.name,
        computeUtil: op.compute_util_pct,
        hbmUtil: op.hbm_util_pct,
        phase: op.phase,
      }));
  }, [l2]);

  const l1StallChartData = useMemo(() => {
    if (!l1) return [];
    return [
      {
        phase: 'Decode Step',
        'Compute Pipe': l1.decode_stalls.compute_pipe_pct,
        'HBM Memory': l1.decode_stalls.hbm_memory_pct,
        'Fabric Comm': l1.decode_stalls.fabric_comm_pct,
        'Launch / Sync': l1.decode_stalls.launch_sync_pct,
      },
      {
        phase: 'Prefill Step',
        'Compute Pipe': l1.prefill_stalls.compute_pipe_pct,
        'HBM Memory': l1.prefill_stalls.hbm_memory_pct,
        'Fabric Comm': l1.prefill_stalls.fabric_comm_pct,
        'Launch / Sync': l1.prefill_stalls.launch_sync_pct,
      },
    ];
  }, [l1]);

  const l1CycleInstMixData = useMemo(() => {
    const mix = l1?.cycle_hw_counters?.inst_mix;
    if (!mix) return [];
    return Object.entries(mix)
      .map(([kind, count]) => ({ kind, count: Number(count) }))
      .filter((d) => d.count > 0)
      .sort((a, b) => b.count - a.count);
  }, [l1]);

  return (
    <div className="space-y-4">
      {!hideHeaderAndTabs && (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Layer-by-Layer Simulation Results &amp; Artifacts
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Inspect each layer&apos;s simulation output and handoff artifacts on disk.
              </p>
            </div>
            {artifactDir && (
              <div className="flex items-center gap-2 text-xs font-mono text-slate-600">
                <FolderOpen className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                <span className="truncate max-w-[260px]" title={artifactDir}>
                  {artifactDir}
                </span>
                <button
                  type="button"
                  onClick={handleCopyDir}
                  className="px-2 py-1 text-[11px] font-sans font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors inline-flex items-center gap-1 whitespace-nowrap"
                >
                  {copiedDir ? <Check className="w-3 h-3 text-emerald-700" /> : <Copy className="w-3 h-3" />}
                  {copiedDir ? 'Copied' : 'Copy Dir'}
                </button>
              </div>
            )}
          </div>
          <div className="px-5 pt-3 pb-2 flex flex-wrap items-center gap-1.5">
            {(
              [
                { id: 'l3', label: `L3 Framework (${report.modes.framework_graph})` },
                { id: 'l2', label: `L2 Kernel & IO (${report.modes.kernel_isa})` },
                { id: 'l1', label: `L1 Microarch (${ks.microarch_mode?.startsWith('bypass') ? 'analytic' : report.modes.microarch})` },
                { id: 'l4', label: `L4 Report (${report.modes.serving})` },
                { id: 'files', label: `Disk Artifacts (${artifacts.length})` },
              ] as Array<{ id: HandoffTab; label: string }>
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setInternalTab(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  activeTab === tab.id
                    ? 'bg-slate-900 text-white'
                    : 'bg-slate-100 text-slate-600 hover:text-slate-900 hover:bg-slate-200/70'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </section>
      )}

      {/* ==================================================================== */}
      {/* L3 FRAMEWORK GRAPH SIMULATION RESULTS                                */}
      {/* ==================================================================== */}
      {activeTab === 'l3' && (
        <div className="space-y-4">
          {/* L3 KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Compiled Execution Graph</div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {fw.graph_summary.dense_layers + fw.graph_summary.moe_layers}L
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {fw.graph_summary.dense_layers}D / {fw.graph_summary.moe_layers}MoE ·{' '}
                {(frameworkBundle?.total_dense_ops ?? fw.graph_summary.dense_layer_op_count) +
                  (frameworkBundle?.total_moe_ops ?? fw.graph_summary.moe_layer_op_count)}{' '}
                DAG ops
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">HBM KV Cache Pool / GPU</div>
              <div className="mt-1 text-xl font-bold font-mono text-rose-700 tabular-nums">
                {formatFixed(l3HbmBudget.kv_pool_per_gpu_gb, 1)} GB
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {formatCompactTokens(l3HbmBudget.max_tokens_per_gpu)}/GPU ·{' '}
                {formatCompactTokens(l3HbmBudget.total_cluster_kv_tokens)} cluster
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">DAG Validation &amp; Capture</div>
              <div className="mt-1 text-xl font-bold font-mono text-emerald-700 tabular-nums">
                {fw.graph_summary.dag_valid === false ? 'Issues' : 'Valid'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 truncate">
                {String(fw.key_framework_features?.hip_graph_mode ?? 'full_decode')} · {fw.framework}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">L3 Compilation Time</div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {formatFixed((report.stage_timings_s?.framework_graph ?? fw.elapsed_s ?? 0) * 1000, 1)} ms
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 truncate">
                mode {fw.mode} · {fw.graph_source ?? prov?.graph_method ?? 'rule_spec_dag'}
              </div>
            </div>
          </div>

          {/* R-02: Applied SGLang / Dry-Run Overrides & ISA Path Summary */}
          {((fw.sim_overrides && Object.keys(fw.sim_overrides).length > 0) || fw.isa_path_manifest) && (
            <section className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-900">
                  L3 Probe &amp; Dry-Run Graph Source: <code className="font-mono text-rose-700">{fw.graph_source ?? 'dryrun_pack'}</code>
                </span>
                {fw.isa_path_manifest && (
                  <span className="font-mono text-[11px] text-slate-500 truncate">
                    isa_path keys: {Object.keys(fw.isa_path_manifest).slice(0, 4).join(', ')}
                  </span>
                )}
              </div>
              {fw.sim_overrides && Object.keys(fw.sim_overrides).length > 0 && (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[11px] tabular-nums">
                  {Object.entries(fw.sim_overrides).map(([k, v]) => (
                    <div key={k} className="bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5 truncate" title={`${k}=${String(v)}`}>
                      <span className="text-slate-500">{k}: </span>
                      <span className="text-slate-900 font-semibold">{String(v)}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* Interactive Model Architecture, PyTorch Compute Graph & CUDA/HIP Graph Panel */}
          {frameworkBundle && (
            <FrameworkGraphsPanel
              bundle={frameworkBundle}
              computeProbe={layerComputeProbe}
              ioProbe={layerIoProbe}
              onOpenCfg={(coFile, opLabel) => setCfgModal({ coFile, operatorLabel: opLabel ?? coFile })}
              onNavigateLayer={handleGraphNavigate}
            />
          )}

          {/* L3 Visual Row: Op-Type Composition Chart + Per-GPU HBM Footprint */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    Compiled DAG Operator Breakdown (by Op Type)
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Unique operator nodes emitted per Dense + MoE template layer
                  </p>
                </div>
                <span className="text-[11px] font-mono text-slate-600">
                  {fw.parallel} · {ks.effective_gpus ?? '—'} GPUs
                </span>
              </div>
              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={l3OpTypeChartData} margin={{ top: 6, right: 8, left: -16, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis
                      dataKey="type"
                      interval={0}
                      angle={-22}
                      textAnchor="end"
                      height={36}
                      tick={{ fontSize: 10, fill: '#475569' }}
                    />
                    <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: '#475569' }} />
                    <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                    <Bar dataKey="count" name="Operators" fill="#0f172a" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    HBM Memory Footprint &amp; Parallel Sharding Plan
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Usable {formatFixed(l3HbmBudget.hbm_usable_gb, 1)} GB/GPU · KV{' '}
                    {l3HbmBudget.kv_bytes_per_tok_per_gpu
                      ? `${formatFixed(l3HbmBudget.kv_bytes_per_tok_per_gpu / 1024, 1)} KB/tok`
                      : '—'}
                  </p>
                </div>
                {bundleArtifact && (
                  <button
                    type="button"
                    onClick={() => onInspectArtifact(bundleArtifact)}
                    className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded inline-flex items-center gap-1 whitespace-nowrap"
                  >
                    <FileText className="w-3 h-3" />
                    Bundle JSON
                  </button>
                )}
              </div>

              {l3HbmSegments.length > 0 && (
                <div className="space-y-2">
                  <div className="h-3 w-full rounded-full overflow-hidden flex bg-slate-100">
                    {l3HbmSegments.map((seg) => (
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
                  <div className="grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums">
                    {l3HbmSegments.map((seg) => (
                      <div key={seg.key} className="bg-slate-50 border border-slate-200 rounded p-2">
                        <div className="font-sans text-[10px] text-slate-500">{seg.label}</div>
                        <div className="font-semibold text-slate-900 mt-0.5">
                          {seg.gb.toFixed(1)} GB ({seg.pct}%)
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Resolved Sharding & Runtime Features */}
              <div className="pt-2 border-t border-slate-100 grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums">
                <div>
                  <span className="font-sans text-[10px] text-slate-500 block">DP / Attn-TP</span>
                  <span className="text-slate-900">
                    DP{l3HbmBudget.dp_ranks ?? 1} / TP{l3HbmBudget.attn_tp_size ?? 1}
                  </span>
                </div>
                <div>
                  <span className="font-sans text-[10px] text-slate-500 block">EP / MoE-TP</span>
                  <span className="text-slate-900">
                    EP{l3HbmBudget.ep_size ?? 1} / TP{l3HbmBudget.moe_tp_size ?? 1}
                  </span>
                </div>
                <div>
                  <span className="font-sans text-[10px] text-slate-500 block">KV Block / Spec</span>
                  <span className="text-slate-900">
                    {String(fw.key_framework_features?.kv_block_size ?? 1)} /{' '}
                    {String(fw.key_framework_features?.spec_algorithm ?? 'none')}
                  </span>
                </div>
              </div>
            </section>
          </div>

          {/* Compiled Execution Graph Operator Sequence */}
          <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-900">
                  Compiled Execution Graph DAG (Handoff to L2 Oracle &amp; L4 Step Engine)
                </h3>
                <p className="text-[11px] text-slate-500">
                  Operator order, kernel role binding, parallel scope, stream assignment, HIP Graph capture &amp; dependencies
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1 p-0.5 bg-slate-100 rounded-md">
                {(
                  [
                    { id: 'moe', label: `MoE (${frameworkBundle?.total_moe_ops ?? fw.graph_summary.moe_layer_op_count})` },
                    { id: 'dense', label: `Dense (${frameworkBundle?.total_dense_ops ?? fw.graph_summary.dense_layer_op_count})` },
                    { id: 'tail', label: `Tail (${frameworkBundle?.total_tail_ops ?? 0})` },
                    { id: 'mtp', label: `MTP (${frameworkBundle?.total_mtp_ops ?? 0})` },
                  ] as const
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setOpView(t.id)}
                    className={`px-2 py-1 text-[11px] font-medium rounded whitespace-nowrap ${
                      opView === t.id ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>

            {l3SortedOps.length > 0 ? (
              <div className="overflow-x-auto border border-slate-200 rounded-md max-h-80 overflow-y-auto">
                <table className="w-full text-left border-collapse text-[11px]">
                  <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500 z-10">
                    <tr>
                      <SortableTh label="#" sortKey="idx" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2 w-9" />
                      <SortableTh label="Operator / Bound Role" sortKey="name" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                      <SortableTh label="Type" sortKey="op_type" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                      <SortableTh label="L3 Grid × Block / Threads" sortKey="threads" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="desc" className="py-1.5 px-2" />
                      <SortableTh label="Scope · Stream" sortKey="scope" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                      <SortableTh label="Capture" sortKey="capture" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                      <SortableTh label="Deps" sortKey="deps" sort={l3Sort} onSort={(k, d) => setL3Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-2" />
                      <th className="py-1.5 px-2 font-medium text-right">Refs</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[10.5px]">
                    {l3SortedOps.map(({ op, idx }) => {
                      const rawCo = op.co_kernel ? op.co_kernel.split('/').pop() ?? '' : '';
                      const hasRealCo = Boolean(rawCo && /\.(co|hsaco)$/i.test(rawCo));
                      return (
                        <tr key={`${op.op_id ?? op.name}-${idx}`} className="hover:bg-slate-50/70">
                          <td className="py-1.5 px-2 text-slate-400 tabular-nums align-top">{idx + 1}</td>
                          <td className="py-1.5 px-2 max-w-[180px]">
                            <div className="text-slate-900 font-medium truncate" title={op.name}>
                              {op.name}
                            </div>
                            <div
                              className="text-[10px] text-slate-500 truncate"
                              title={op.co_kernel || op.co_role || ''}
                            >
                              {op.co_kernel ? formatShortCo(op.co_kernel) : op.co_role ?? 'analytic'}
                            </div>
                          </td>
                          <td className="py-1.5 px-2 text-slate-600 whitespace-nowrap align-top">{op.op_type}</td>
                          <td className="py-1.5 px-2 text-slate-700 whitespace-nowrap align-top tabular-nums">
                            {op.launch_geometry ? (
                              <div>
                                <div>{formatGridBlockSummary(op.launch_geometry)}</div>
                                <div className="text-[10px] text-slate-500">
                                  {formatCompactCount(op.launch_geometry.total_threads)} thr · {op.launch_geometry.waves_per_block}w
                                </div>
                              </div>
                            ) : (
                              <span className="text-slate-400">—</span>
                            )}
                          </td>
                          <td className="py-1.5 px-2 text-slate-600 whitespace-nowrap align-top">
                            {(op.parallel_scope ?? 'local').replace('dp_rank_local', 'dp_local')}
                            {op.stream ? ` · ${op.stream.replace('compute_', '')}` : ''}
                          </td>
                          <td className="py-1.5 px-2 text-slate-600 whitespace-nowrap align-top">
                            {(op.graph_capture ?? '—').replace('hip_graph', 'graph')}
                            {op.overlap ? ' · ovl' : ''}
                          </td>
                          <td className="py-1.5 px-2 text-right text-slate-500 tabular-nums align-top">
                            {op.deps?.length ?? 0}
                          </td>
                          <td className="py-1.5 px-2 text-right whitespace-nowrap align-top">
                            {hasRealCo ? (
                              <button
                                type="button"
                                onClick={() =>
                                  setCfgModal({
                                    coFile: rawCo,
                                    operatorLabel: op.name,
                                    catalogId: activeCatalogId,
                                  })
                                }
                                title={`Inspect ISA CFG: ${rawCo}`}
                                className="px-1.5 py-0.5 text-[10px] font-sans font-medium text-indigo-700 bg-indigo-50 hover:bg-indigo-100 border border-indigo-200 rounded inline-flex items-center gap-0.5"
                              >
                                <GitBranch className="w-2.5 h-2.5" />
                                CFG
                              </button>
                            ) : (
                              <span className="text-slate-300">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="text-xs text-slate-500 py-5 text-center border border-dashed border-slate-200 rounded-md">
                No operators emitted for this layer template ({opView}).
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-500">
              <span>
                Showing {opsToDisplay.length} of {totalOpsCount} compiled operators · Extraction:{' '}
                <code className="font-mono">{prov?.extraction_method ?? 'standardized'}</code>
              </span>
              {onOpenStandaloneLayer && bundleArtifact && (
                <button
                  type="button"
                  onClick={() => onOpenStandaloneLayer('l4', bundleArtifact.rel_path)}
                  className="px-2.5 py-1 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
                >
                  Open Bundle in L4 Standalone
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </section>
        </div>
      )}

      {/* ==================================================================== */}
      {/* L2 KERNEL ISA & COLLECTIVE I/O SIMULATION RESULTS                    */}
      {/* ==================================================================== */}
      {activeTab === 'l2' && (
        <div className="space-y-4">
          {/* L2 KPI Strip */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Decode Step (L2 Oracle)</div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {l2 ? `${formatFixed(l2.decode.step_ms, 2)} ms` : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l2
                  ? `${formatFixed(l2.decode.per_layer_us.total, 0)} us/L · ${l2.decode.graph_mode}`
                  : `mode ${ks.mode}`}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Prefill Step (L2 Oracle)</div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {l2 ? `${formatFixed(l2.prefill.step_ms, 1)} ms` : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l2
                  ? `${formatFixed(l2.prefill.per_layer_us.total, 0)} us/L · ${wsSample?.prefill_chunk_tokens ?? '—'}t`
                  : '—'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Decode Bottleneck</div>
              <div className="mt-1 text-xl font-bold font-mono text-rose-700 uppercase tabular-nums">
                {l2 ? l2.dominant_decode_bottleneck : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l2
                  ? `${formatFixed(l2.dominant_decode_bottleneck_pct, 1)}% time · Comm ${l2.decode.share_pct.comm}%`
                  : `${ks.oracle_sim_calls} sim calls`}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">
                L2-IO {layerIoProbe?.collective?.toUpperCase() ?? 'Collective'}
              </div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {layerIoProbe && !layerIoProbe.error ? `${formatFixed(layerIoProbe.makespan_us, 1)} us` : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {layerIoProbe && !layerIoProbe.error
                  ? `${formatFixed(layerIoProbe.eff_bw_gbs, 0)} GB/s · ${layerIoProbe.algo}`
                  : 'probe unavailable'}
              </div>
            </div>
          </div>

          {/* L2 Visual Row: Per-Layer Latency Breakdown + Top Evaluated Kernels */}
          {l2 && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold text-slate-900">
                      Per-Layer Time Breakdown: Decode vs Prefill (us)
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      Simulated via L2 {ks.mode} oracle on {wsSample?.model} ({wsSample?.parallel})
                    </p>
                  </div>
                </div>
                <div className="h-48">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={l2PhaseChartData} margin={{ top: 6, right: 8, left: -6, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis dataKey="phase" tick={{ fontSize: 11, fill: '#475569' }} />
                      <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                      <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Projections" stackId="a" fill="#0f172a" />
                      <Bar dataKey="Attention" stackId="a" fill="#0284c7" />
                      <Bar dataKey="MoE / FFN" stackId="a" fill="#be123c" />
                      <Bar dataKey="Glue / Norm" stackId="a" fill="#94a3b8" />
                      <Bar dataKey="Comm" stackId="a" fill="#d97706" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="pt-2 border-t border-slate-100 grid grid-cols-5 gap-1.5 text-[11px] font-mono tabular-nums text-center">
                  <div className="bg-slate-50 rounded p-1.5">
                    <div className="font-sans text-[10px] text-slate-500">Proj</div>
                    <div className="text-slate-900 font-semibold">{l2.decode.share_pct.proj}%</div>
                  </div>
                  <div className="bg-slate-50 rounded p-1.5">
                    <div className="font-sans text-[10px] text-slate-500">Attn</div>
                    <div className="text-slate-900 font-semibold">{l2.decode.share_pct.attn}%</div>
                  </div>
                  <div className="bg-slate-50 rounded p-1.5">
                    <div className="font-sans text-[10px] text-slate-500">FFN/MoE</div>
                    <div className="text-rose-700 font-semibold">{l2.decode.share_pct.ffn}%</div>
                  </div>
                  <div className="bg-slate-50 rounded p-1.5">
                    <div className="font-sans text-[10px] text-slate-500">Glue</div>
                    <div className="text-slate-900 font-semibold">{l2.decode.share_pct.glue}%</div>
                  </div>
                  <div className="bg-slate-50 rounded p-1.5">
                    <div className="font-sans text-[10px] text-slate-500">Comm</div>
                    <div className="text-amber-700 font-semibold">{l2.decode.share_pct.comm}%</div>
                  </div>
                </div>
              </section>

              <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold text-slate-900">
                      Top Evaluated Kernel Latencies (us)
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      Colored by bottleneck: Rose = Compute · Slate = HBM · Amber = Comm
                    </p>
                  </div>
                  {layerProbeArtifact && (
                    <button
                      type="button"
                      onClick={() => onInspectArtifact(layerProbeArtifact)}
                      className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded inline-flex items-center gap-1 whitespace-nowrap"
                    >
                      <FileText className="w-3 h-3" />
                      Probe JSON
                    </button>
                  )}
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={l2TopOpsChart}
                      layout="vertical"
                      margin={{ top: 4, right: 16, left: 6, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis type="number" tick={{ fontSize: 10, fill: '#475569' }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={126}
                        tick={{ fontSize: 10, fill: '#334155' }}
                      />
                      <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                      <Bar dataKey="latency_us" name="Latency (us)" radius={[0, 3, 3, 0]}>
                        {l2TopOpsChart.map((entry, idx) => (
                          <Cell key={idx} fill={bottleneckColor(entry.bottleneck)} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>
          )}

          {/* L2 Evaluated Operator Cost Table */}
          {l2 && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    L2 Operator Kernel Simulation Table (Mode: {ks.mode} · {ks.oracle_sim_calls} calls / {sv.oracle_hits} step cache hits)
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Per-operator latency, L3-exported grid/block/threads geometry (source:{' '}
                    <code className="font-mono text-blue-700">{l2.launch_geometry_source ?? 'l3_framework_graph'}</code>), FLOPs, HBM traffic &amp; bottleneck
                  </p>
                </div>
                <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md">
                  {(['all', 'decode', 'prefill'] as const).map((ph) => (
                    <button
                      key={ph}
                      type="button"
                      onClick={() => setL2PhaseFilter(ph)}
                      className={`px-2.5 py-1 text-[11px] font-medium rounded capitalize ${
                        l2PhaseFilter === ph ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                      }`}
                    >
                      {ph}
                    </button>
                  ))}
                </div>
              </div>

              <div className="overflow-x-auto border border-slate-200 rounded-md">
                <table className="w-full text-left border-collapse text-[11px]">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <SortableTh label="Operator / Bound .co" sortKey="name" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                      <SortableTh label="Phase" sortKey="phase" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-1.5" />
                      <SortableTh label="Grid × Block / Threads" sortKey="threads" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="desc" className="py-1.5 px-1.5" />
                      <SortableTh label="Latency" sortKey="latency" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-1.5" />
                      <SortableTh label="FLOPs" sortKey="flops" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-1.5" />
                      <SortableTh label="HBM MB" sortKey="hbm" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-1.5" />
                      <SortableTh label="AI" sortKey="ai" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-1.5" />
                      <SortableTh label="Bound" sortKey="bottleneck" sort={l2Sort} onSort={(k, d) => setL2Sort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-1.5 px-2" />
                      <th className="py-1.5 px-2 font-medium text-right">CFG</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[10.5px] tabular-nums">
                    {l2SortedOps.map((op, idx) => {
                      const rawBase = op.co_kernel ? op.co_kernel.split('/').pop() ?? '' : '';
                      const opCatalogId =
                        op.co_catalog_id && op.co_catalog_id !== 'builtin'
                          ? op.co_catalog_id
                          : activeCatalogId;
                      const isCatalogCo =
                        Boolean(opCatalogId) ||
                        op.co_source === 'uploaded_catalog' ||
                        op.co_source === 'catalog_unbundled';
                      const hasRealCo =
                        Boolean(rawBase) &&
                        /\.(co|hsaco)$/i.test(rawBase) &&
                        (isCatalogCo || availableCoFiles.length === 0 || availableCoFiles.includes(rawBase));
                      return (
                        <tr key={`${op.name}-${idx}`} className="hover:bg-slate-50/70">
                          <td className="py-1.5 px-2 max-w-[190px]">
                            <div className="text-slate-900 font-medium truncate" title={op.name}>
                              {op.name}
                            </div>
                            <div
                              className="text-[10px] text-slate-500 truncate"
                              title={op.co_symbol ? `${op.co_kernel} :: ${op.co_symbol}` : op.co_kernel}
                            >
                              {formatShortCo(op.co_kernel)}
                            </div>
                          </td>
                          <td className="py-1.5 px-1.5 text-slate-600 capitalize align-top">{op.phase}</td>
                          <td className="py-1.5 px-1.5 text-slate-700 whitespace-nowrap align-top">
                            {op.launch_geometry ? (
                              <div>
                                <div>{formatGridBlockSummary(op.launch_geometry)}</div>
                                <div className="text-[10px] text-slate-500">
                                  {formatCompactCount(op.launch_geometry.total_threads)}T ·{' '}
                                  <span className="text-blue-700">
                                    {op.launch_geometry.source === 'l3_framework_graph' ? 'L3' : op.launch_geometry.source}
                                  </span>
                                </div>
                              </div>
                            ) : (
                              <span className="text-slate-400">—</span>
                            )}
                          </td>
                          <td className="py-1.5 px-1.5 text-right font-semibold text-slate-900 whitespace-nowrap align-top">
                            {formatFixed(op.latency_us, 1)} us
                          </td>
                          <td className="py-1.5 px-1.5 text-right text-slate-700 whitespace-nowrap align-top">
                            {op.flops_gflop > 0 ? `${formatFixed(op.flops_gflop, 0)} G` : '—'}
                          </td>
                          <td className="py-1.5 px-1.5 text-right text-slate-700 whitespace-nowrap align-top">
                            {formatFixed(op.hbm_bytes_mb, 0)}
                          </td>
                          <td className="py-1.5 px-1.5 text-right text-slate-600 whitespace-nowrap align-top">
                            {op.arithmetic_intensity > 0 ? formatFixed(op.arithmetic_intensity, 0) : '—'}
                          </td>
                          <td className={`py-1.5 px-2 text-right uppercase whitespace-nowrap align-top ${bottleneckBadgeClass(op.bottleneck)}`}>
                            {op.bottleneck}
                          </td>
                          <td className="py-1.5 px-2 text-right whitespace-nowrap align-top">
                            {hasRealCo ? (
                              <button
                                type="button"
                                aria-label={`Inspect CFG for ${op.name} (${rawBase})`}
                                onClick={() =>
                                  setCfgModal({
                                    coFile: rawBase,
                                    operatorLabel: op.name,
                                    catalogId: opCatalogId,
                                    kernelFilter: op.co_symbol || undefined,
                                  })
                                }
                                className="px-2 py-0.5 text-[10px] font-sans font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded inline-flex items-center gap-1 transition-colors"
                              >
                                <GitBranch className="w-2.5 h-2.5" />
                                CFG
                              </button>
                            ) : (
                              <span className="text-slate-300">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* R-06: Real .co vs Synthetic Kernel Asset Coverage */}
          {ks.asset_coverage && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    L2 Kernel Asset Coverage (Real AMDGPU .co vs Triton / Analytic)
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Share of model operator roles backed by real compiled .co binaries for {fw.gpu}
                  </p>
                </div>
                <span className="text-xs font-mono font-semibold text-slate-900 tabular-nums">
                  {formatFixed(ks.asset_coverage.real_co_pct, 1)}% real .co ({ks.asset_coverage.real_co_ops} .co · {ks.asset_coverage.triton_ops} Triton · {ks.asset_coverage.synthetic_ops} synthetic)
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <div className="font-medium text-slate-700 mb-1">
                    Bound Real .co Roles ({ks.asset_coverage.bound_real_roles.length})
                  </div>
                  <div className="font-mono text-slate-600 leading-relaxed break-words">
                    {ks.asset_coverage.bound_real_roles.length > 0
                      ? ks.asset_coverage.bound_real_roles.join(' · ')
                      : 'None'}
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <div className="font-medium text-slate-700 mb-1">
                    Analytic / Synthetic Fallback Roles ({ks.asset_coverage.synthetic_roles.length})
                  </div>
                  <div className="font-mono text-slate-600 leading-relaxed break-words">
                    {ks.asset_coverage.synthetic_roles.length > 0
                      ? ks.asset_coverage.synthetic_roles.join(' · ')
                      : 'None (100% real binaries)'}
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* R-01: Closed-Loop L2-IO & Co-Sim Runtime Telemetry */}
          {ks.io_simulation && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    Closed-Loop L2-IO &amp; Co-Sim Execution Telemetry
                  </h3>
                  <p className="text-[11px] font-mono text-slate-500 mt-0.5">
                    Mode: {ks.io_simulation.io_mode} · Algo: {ks.io_simulation.io_algo} · Co-Sim:{' '}
                    {ks.io_simulation.enable_cosim ? 'ON' : 'OFF'} · Fabric:{' '}
                    {ks.io_simulation.fabric_topology ? 'Switch-Aware' : 'Flat'}
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono tabular-nums">
                <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                  <div className="text-[10px] font-sans text-slate-500">IO Collective Calls</div>
                  <div className="text-sm font-bold text-slate-900 mt-0.5">
                    {ks.io_simulation.io_comm_calls} ({ks.io_simulation.io_comm_hits} hits)
                  </div>
                </div>
                <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                  <div className="text-[10px] font-sans text-slate-500">Co-Sim Evaluations</div>
                  <div className="text-sm font-bold text-slate-900 mt-0.5">
                    {ks.io_simulation.cosim_calls}
                  </div>
                </div>
                <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                  <div className="text-[10px] font-sans text-slate-500">Exposed IO Total</div>
                  <div className="text-sm font-bold text-rose-700 mt-0.5">
                    {formatFixed(ks.io_simulation.exposed_io_us_total, 1)} us
                  </div>
                </div>
                <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                  <div className="text-[10px] font-sans text-slate-500">Co-Sim Overlap Saved</div>
                  <div className="text-sm font-bold text-emerald-700 mt-0.5">
                    {formatFixed(ks.io_simulation.cosim_overlap_us_total, 1)} us
                  </div>
                </div>
              </div>
              {ks.io_simulation.top_bottlenecks && ks.io_simulation.top_bottlenecks.length > 0 && (
                <div className="text-[11px] font-mono text-slate-600 tabular-nums">
                  Top Fabric Bottlenecks:{' '}
                  {ks.io_simulation.top_bottlenecks
                    .slice(0, 4)
                    .map((b) =>
                      typeof b === 'string'
                        ? b
                        : `${(b as { link_id?: string }).link_id ?? 'link'} (${formatFixed((b as { utilization_pct?: number }).utilization_pct ?? 0, 1)}%)`
                    )
                    .join(' · ')}
                </div>
              )}
            </section>
          )}

          {/* Non-Blocking KernelStore Coverage & Tier-2 Backfill Audit */}
          {l2?.kernel_store_audit && (
            <KernelStoreAuditCard
              audit={l2.kernel_store_audit}
              modelName={report.framework_summary?.model}
            />
          )}

          {/* L2-IO Collective Fabric Simulation Results */}
          {layerIoProbe && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    L2-IO Collective Fabric Simulation ({layerIoProbe.collective.toUpperCase()} ·{' '}
                    {formatBytes(layerIoProbe.msg_bytes)} · {layerIoProbe.gpus} GPUs / {layerIoProbe.nodes} Node
                    {layerIoProbe.nodes > 1 ? 's' : ''})
                  </h3>
                  <p className="text-[11px] font-mono text-slate-500 mt-0.5">
                    Algo: {layerIoProbe.algo} · Fidelity: {layerIoProbe.fidelity} · P50/P99:{' '}
                    {formatFixed(layerIoProbe.p50_us, 1)} / {formatFixed(layerIoProbe.p99_us, 1)} us · Wire:{' '}
                    {formatBytes(layerIoProbe.total_bytes_moved ?? 0)}
                  </p>
                </div>
                {ioProbeArtifact && (
                  <button
                    type="button"
                    onClick={() => onInspectArtifact(ioProbeArtifact)}
                    className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded inline-flex items-center gap-1"
                  >
                    <FileText className="w-3.5 h-3.5" />
                    Inspect 02_io_probe.json
                  </button>
                )}
              </div>

              {layerIoProbe.error ? (
                <div className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded p-2.5">
                  L2-IO collective probe note: {layerIoProbe.error}
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono tabular-nums">
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] font-sans text-slate-500">Makespan</div>
                      <div className="text-sm font-bold text-slate-900 mt-0.5">
                        {formatFixed(layerIoProbe.makespan_us, 1)} us
                      </div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] font-sans text-slate-500">Exposed I/O</div>
                      <div className="text-sm font-bold text-rose-700 mt-0.5">
                        {formatFixed(layerIoProbe.exposed_io_us, 1)} us
                      </div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] font-sans text-slate-500">Effective Bus BW</div>
                      <div className="text-sm font-bold text-slate-900 mt-0.5">
                        {formatFixed(layerIoProbe.eff_bw_gbs, 1)} GB/s
                      </div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-[11px] font-sans text-slate-500">Compute Overlap</div>
                      <div className="text-sm font-bold text-emerald-700 mt-0.5">
                        {formatFixed(layerIoProbe.overlap_pct, 1)}%
                      </div>
                    </div>
                  </div>

                  {layerIoProbe.secondary_collective && (
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded text-[11px] font-mono tabular-nums flex flex-wrap items-center justify-between gap-2 text-slate-700">
                      <span>
                        Secondary Collective (
                        <strong className="text-slate-900">
                          {layerIoProbe.secondary_collective.collective.toUpperCase()}
                        </strong>{' '}
                        · algo {layerIoProbe.secondary_collective.algo}):
                      </span>
                      <span>
                        Makespan {formatFixed(layerIoProbe.secondary_collective.makespan_us, 1)} us · Exposed{' '}
                        {formatFixed(layerIoProbe.secondary_collective.exposed_io_us, 1)} us · Eff BW{' '}
                        {formatFixed(layerIoProbe.secondary_collective.eff_bw_gbs, 1)} GB/s
                      </span>
                    </div>
                  )}

                  {sortedIoLinks.length > 0 && (
                    <div className="overflow-x-auto border border-slate-200 rounded">
                      <table className="w-full text-left border-collapse text-xs">
                        <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                          <tr>
                            <SortableTh label="Bottleneck Link" sortKey="link_id" sort={ioLinkSort} onSort={(k, d) => setIoLinkSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-3" />
                            <SortableTh label="Link Type" sortKey="link_type" sort={ioLinkSort} onSort={(k, d) => setIoLinkSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-3" />
                            <SortableTh label="Utilization" sortKey="util" sort={ioLinkSort} onSort={(k, d) => setIoLinkSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-3" />
                            <SortableTh label="Traffic (MB)" sortKey="bytes" sort={ioLinkSort} onSort={(k, d) => setIoLinkSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-1.5 px-3" />
                            <th className="py-1.5 px-3 font-medium text-right">Credit Stalls / ECN</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                          {sortedIoLinks.map((lk, idx) => (
                            <tr key={`${lk.link_id}-${idx}`}>
                              <td className="py-1.5 px-3 text-slate-900">{lk.link_id}</td>
                              <td className="py-1.5 px-3 text-slate-600">{lk.link_type}</td>
                              <td className="py-1.5 px-3 text-right font-semibold text-slate-900">
                                {formatFixed(lk.utilization_pct, 1)}%
                              </td>
                              <td className="py-1.5 px-3 text-right">{formatFixed(lk.bytes_mb, 2)}</td>
                              <td className="py-1.5 px-3 text-right text-slate-600">
                                {lk.credit_stalls ?? 0} / {lk.ecn_marks ?? 0}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}

              {onOpenStandaloneLayer && (
                <div className="flex justify-end pt-1">
                  <button
                    type="button"
                    onClick={() => onOpenStandaloneLayer('l2')}
                    className="px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
                  >
                    Open L2 Standalone Operator &amp; I/O Runner
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* ==================================================================== */}
      {/* L1 MICROARCH SIMULATION TELEMETRY (COMPUTE + CACHE/HBM + L1-MEMIO)   */}
      {/* ==================================================================== */}
      {activeTab === 'l1' && (
        <div className="space-y-4">
          {/* L1 KPI Strip — 100% Simulation Outputs, ZERO config echo */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Peak Compute Utilization</div>
              <div className="mt-1 text-xl font-bold font-mono text-rose-700 tabular-nums">
                {l1 ? `${formatFixed(l1.peak_compute_util_pct, 1)}%` : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l1
                  ? `${formatFixed(l1.peak_achieved_tflops, 0)} / ${formatFixed(l1.peak_tflops, 0)} TF`
                  : '—'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Peak HBM BW Utilization</div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {l1 ? `${formatFixed(l1.peak_hbm_util_pct, 1)}%` : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l1
                  ? `${formatFixed(l1.peak_achieved_hbm_gbs / 1000, 2)} / ${formatFixed(l1.eff_hbm_gbs / 1000, 2)} TB/s`
                  : '—'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">Cache Hit &amp; Wave Occupancy</div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {l1 ? `${formatFixed(l1.avg_mall_hit_pct, 0)}%` : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l1
                  ? `MALL · L2 ${formatFixed(l1.avg_l2_hit_pct, 0)}% · ${formatFixed(l1.avg_active_waves_per_cu, 1)}/${l1.max_waves_per_cu} w/CU`
                  : '—'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-medium text-slate-500">
                {l1?.cycle_hw_counters ? 'heterosim_cpu IPC / Power' : 'Est. Active Power'}
              </div>
              <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
                {l1?.cycle_hw_counters
                  ? `${formatFixed(l1.cycle_hw_counters.ipc, 2)} IPC`
                  : l1
                    ? `${formatFixed(Math.max(l1.est_decode_power_w, l1.est_prefill_power_w), 0)} W`
                    : '—'}
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-500 tabular-nums">
                {l1?.cycle_hw_counters
                  ? `${formatFixed(l1.cycle_hw_counters.power_w, 0)}W · ${l1.cycle_hw_counters.cycles.toLocaleString()} cyc`
                  : l1
                    ? `Dec ${formatFixed(l1.est_decode_power_w, 0)}W · Pf ${formatFixed(l1.est_prefill_power_w, 0)}W (TDP ${l1.tdp_watts}W)`
                    : '—'}
              </div>
            </div>
          </div>

          {/* L1 Visual Row: Kernel Roofline Utilization + Execution Stall Decomposition */}
          {l1 && l2 && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    L1 Kernel Roofline Utilization: Compute vs HBM (%)
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Measured against active silicon ridge point ({formatFixed(l1.ridge_flop_per_byte, 0)} FLOP/B)
                  </p>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={l1RooflineChartData}
                      margin={{ top: 4, right: 6, left: -16, bottom: 16 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis
                        dataKey="name"
                        interval={0}
                        angle={-30}
                        textAnchor="end"
                        height={44}
                        tick={{ fontSize: 10, fill: '#475569' }}
                      />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: '#475569' }} />
                      <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                      <Legend verticalAlign="top" align="right" height={24} wrapperStyle={{ fontSize: 10 }} />
                      <Bar dataKey="computeUtil" name="Compute %" fill="#be123c" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="hbmUtil" name="HBM BW %" fill="#0f172a" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold text-slate-900">
                      L1 Execution &amp; Stall Decomposition (%)
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      Source:{' '}
                      <code className="font-mono">
                        {l1.telemetry_source === 'heterosim_cpu' ? 'heterosim_cpu cycle' : 'analytic roofline + L1-memio'}
                      </code>
                    </p>
                  </div>
                  {layerProbeArtifact && (
                    <button
                      type="button"
                      onClick={() => onInspectArtifact(layerProbeArtifact)}
                      className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded inline-flex items-center gap-1 whitespace-nowrap"
                    >
                      <FileText className="w-3 h-3" />
                      Telemetry JSON
                    </button>
                  )}
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={l1StallChartData} margin={{ top: 6, right: 8, left: -12, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis dataKey="phase" tick={{ fontSize: 11, fill: '#475569' }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#475569' }} />
                      <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Compute Pipe" stackId="s" fill="#be123c" />
                      <Bar dataKey="HBM Memory" stackId="s" fill="#0f172a" />
                      <Bar dataKey="Fabric Comm" stackId="s" fill="#d97706" />
                      <Bar dataKey="Launch / Sync" stackId="s" fill="#94a3b8" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>
          )}

          {/* Real heterosim_cpu Cycle Hardware Counters (shown when L2=cycle ran) */}
          {l1?.cycle_hw_counters && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    heterosim_cpu Instruction-Level Hardware Counters ({l1.cycle_hw_counters.arch} · {l1.cycle_hw_counters.mode})
                  </h3>
                  <p className="text-[11px] font-mono text-slate-500">
                    {l1.cycle_hw_counters.roofline || `Cycles ${l1.cycle_hw_counters.cycles.toLocaleString()} · Wall ${formatFixed(l1.cycle_hw_counters.wall_us, 1)} us`}
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500 uppercase">Cycles / Wall</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {l1.cycle_hw_counters.cycles.toLocaleString()} ({formatFixed(l1.cycle_hw_counters.wall_us, 1)} us)
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500 uppercase">L1 / L2 / HBM Reqs</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {l1.cycle_hw_counters.l1_hit} / {l1.cycle_hw_counters.l2_hit} / {l1.cycle_hw_counters.hbm}
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500 uppercase">RF Bank Conflicts (R/W)</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {l1.cycle_hw_counters.rf_rd_bank_conflicts} / {l1.cycle_hw_counters.rf_wb_bank_conflicts}
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500 uppercase">UTCL1 / SQC / SIMT Div</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {formatFixed(l1.cycle_hw_counters.utcl1_hit_pct, 1)}% / {formatFixed(l1.cycle_hw_counters.sqc_hit_pct, 1)}% / {l1.cycle_hw_counters.simt_div}
                  </div>
                </div>
              </div>
              {l1CycleInstMixData.length > 0 && (
                <div className="h-36 pt-1">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={l1CycleInstMixData} margin={{ top: 4, right: 8, left: -12, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis dataKey="kind" tick={{ fontSize: 10, fill: '#475569' }} />
                      <YAxis tick={{ fontSize: 10, fill: '#475569' }} />
                      <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                      <Bar dataKey="count" name="Instructions" fill="#0f172a" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </section>
          )}

          {/* L1 Per-Kernel Hardware Microarch Telemetry Table */}
          {l2 && l1 && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div>
                <h3 className="text-xs font-semibold text-slate-900">
                  L1 Compute, Cache &amp; Memory Subsystem Telemetry per Kernel
                </h3>
                <p className="text-[11px] text-slate-500">
                  Simulated cycles, achieved TFLOPS &amp; HBM GB/s, L2/MALL cache hit rates, active wave occupancy &amp; roofline bound
                </p>
              </div>
              <div className="overflow-x-auto border border-slate-200 rounded-md">
                {(() => {
                  const sortedL1Kernels = sortRows(l2.operators, l1KernelSort, {
                    name: (op) => op.name,
                    cycles: (op) => op.cycles,
                    tflops: (op) => op.achieved_tflops,
                    hbm: (op) => op.achieved_hbm_gbs,
                    cache: (op) => op.l2_hit_pct,
                    waves: (op) => op.active_waves_per_cu,
                    bottleneck: (op) => op.bottleneck,
                  });
                  return (
                    <table className="w-full text-left border-collapse text-[11px]">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                        <tr>
                          <SortableTh label="Kernel" sortKey="name" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} className="py-1.5 px-2" />
                          <SortableTh label="Cycles" sortKey="cycles" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-1.5" />
                          <SortableTh label="TFLOPS" sortKey="tflops" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-1.5" />
                          <SortableTh label="HBM GB/s" sortKey="hbm" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-1.5" />
                          <SortableTh label="L2/MALL" sortKey="cache" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-1.5" />
                          <SortableTh label="Waves" sortKey="waves" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-1.5" />
                          <SortableTh label="Bound" sortKey="bottleneck" sort={l1KernelSort} onSort={(k) => setL1KernelSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-2" />
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono text-[10.5px] tabular-nums">
                        {sortedL1Kernels.map((op, idx) => (
                          <tr key={`${op.name}-${idx}`} className="hover:bg-slate-50/70">
                            <td className="py-1.5 px-2 text-slate-900 font-medium truncate max-w-[155px]" title={op.name}>
                              {op.name.replace('_dispatch_combine', '')}
                            </td>
                            <td className="py-1.5 px-1.5 text-right text-slate-700 whitespace-nowrap">
                              {op.cycles >= 1_000_000
                                ? `${(op.cycles / 1_000_000).toFixed(2)}M`
                                : `${(op.cycles / 1_000).toFixed(0)}K`}
                            </td>
                            <td className="py-1.5 px-1.5 text-right whitespace-nowrap">
                              {op.achieved_tflops > 0 ? (
                                <span>
                                  <strong className="text-slate-900">{formatFixed(op.achieved_tflops, 0)}</strong>{' '}
                                  <span className="text-slate-500">({formatFixed(op.compute_util_pct, 0)}%)</span>
                                </span>
                              ) : (
                                '—'
                              )}
                            </td>
                            <td className="py-1.5 px-1.5 text-right whitespace-nowrap">
                              <strong className="text-slate-900">{formatFixed(op.achieved_hbm_gbs, 0)}</strong>{' '}
                              <span className="text-slate-500">({formatFixed(op.hbm_util_pct, 0)}%)</span>
                            </td>
                            <td className="py-1.5 px-1.5 text-right text-slate-700 whitespace-nowrap">
                              {op.op_type === 'comm'
                                ? '—'
                                : `${formatFixed(op.l2_hit_pct, 0)}/${formatFixed(op.mall_hit_pct, 0)}%`}
                            </td>
                            <td className="py-1.5 px-1.5 text-right text-slate-700 whitespace-nowrap">
                              {formatFixed(op.active_waves_per_cu, 1)}
                            </td>
                            <td className={`py-1.5 px-2 text-right uppercase whitespace-nowrap ${bottleneckBadgeClass(op.bottleneck)}`}>
                              {op.bottleneck}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  );
                })()}
              </div>
            </section>
          )}

          {/* L1-MemIO Die-Level Traffic & Collective Phase Telemetry (from real io_cli.py) */}
          {layerIoProbe && !layerIoProbe.error && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div>
                <h3 className="text-xs font-semibold text-slate-900">
                  L1-MemIO Die-Level Traffic &amp; Fabric Phase Telemetry
                </h3>
                <p className="text-[11px] font-mono text-slate-500 mt-0.5">
                  {layerIoProbe.collective.toUpperCase()} ({layerIoProbe.algo}) · Flows:{' '}
                  {layerIoProbe.num_flows ?? '—'} · P50/P99: {formatFixed(layerIoProbe.p50_us, 1)} /{' '}
                  {formatFixed(layerIoProbe.p99_us, 1)} us · Total Wire:{' '}
                  {formatBytes(layerIoProbe.total_bytes_moved ?? 0)}
                </p>
              </div>

              {layerIoProbe.phases_us && layerIoProbe.phases_us.length > 0 && (
                <div className="flex flex-wrap gap-2 text-[11px] font-mono tabular-nums">
                  {layerIoProbe.phases_us.map((us, i) => (
                    <div key={i} className="px-2.5 py-1.5 bg-slate-50 border border-slate-200 rounded">
                      <span className="text-slate-500">
                        {layerIoProbe.phase_names?.[i] ?? `Phase ${i + 1}`}:{' '}
                      </span>
                      <span className="font-semibold text-slate-900">{formatFixed(us, 2)} us</span>
                    </div>
                  ))}
                </div>
              )}

              {layerIoProbe.die_metrics && layerIoProbe.die_metrics.length > 0 && (
                <div className="overflow-x-auto border border-slate-200 rounded-md max-h-56 overflow-y-auto">
                  {(() => {
                    const sortedDies = sortRows(layerIoProbe.die_metrics.slice(0, 16), l1DieSort, {
                      die_id: (dm) => dm.die_id,
                      kind: (dm) => dm.kind,
                      gpu: (dm) => dm.gpu_index,
                      tx: (dm) => dm.tx_bytes,
                      rx: (dm) => dm.rx_bytes,
                      hbm: (dm) => dm.hbm_bytes,
                      fabric: (dm) => dm.fabric_bytes,
                    });
                    return (
                      <table className="w-full text-left border-collapse text-xs">
                        <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500">
                          <tr>
                            <SortableTh label="Die ID" sortKey="die_id" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} className="py-1.5 px-2.5" />
                            <SortableTh label="Kind" sortKey="kind" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} className="py-1.5 px-2" />
                            <SortableTh label="GPU" sortKey="gpu" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-2" />
                            <SortableTh label="TX" sortKey="tx" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-2" />
                            <SortableTh label="RX" sortKey="rx" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-2" />
                            <SortableTh label="HBM" sortKey="hbm" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-2" />
                            <SortableTh label="Fabric" sortKey="fabric" sort={l1DieSort} onSort={(k) => setL1DieSort((p) => toggleSort(p, k))} align="right" className="py-1.5 px-2.5" />
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                          {sortedDies.map((dm, idx) => (
                            <tr key={`${dm.die_id}-${idx}`} className="hover:bg-slate-50/70">
                              <td className="py-1.5 px-2.5 text-slate-900 font-medium">{dm.die_id}</td>
                              <td className="py-1.5 px-2 text-slate-600 uppercase">{dm.kind}</td>
                              <td className="py-1.5 px-2 text-right text-slate-600">{dm.gpu_index}</td>
                              <td className="py-1.5 px-2 text-right text-slate-900">{formatBytes(dm.tx_bytes)}</td>
                              <td className="py-1.5 px-2 text-right text-slate-900">{formatBytes(dm.rx_bytes)}</td>
                              <td className="py-1.5 px-2 text-right text-slate-700">{formatBytes(dm.hbm_bytes)}</td>
                              <td className="py-1.5 px-2.5 text-right font-semibold text-slate-900">
                                {formatBytes(dm.fabric_bytes)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    );
                  })()}
                </div>
              )}
              {onOpenStandaloneLayer && (
                <div className="flex justify-end pt-1">
                  <button
                    type="button"
                    onClick={() => onOpenStandaloneLayer('l1')}
                    className="px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
                  >
                    Run L1 Standalone Trace
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </section>
          )}

          {/* R-08: L1 Calibration Provenance Audit */}
          {ks.calibration_provenance && (
            <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    L1 Calibration Provenance Audit
                  </h3>
                  <p className="text-[11px] text-slate-500">
                    Ratio of silicon-measured calibration entries vs analytic / estimated parameters
                  </p>
                </div>
                <span className="text-xs font-mono font-semibold text-slate-900 tabular-nums">
                  {formatFixed(ks.calibration_provenance.measured_pct, 1)}% measured ({ks.calibration_provenance.measured_count} measured · {ks.calibration_provenance.estimated_count} estimated)
                </span>
              </div>
              {ks.calibration_provenance.confidence_warning && (
                <div className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-3 py-2">
                  {ks.calibration_provenance.confidence_warning}
                </div>
              )}
              {Object.keys(ks.calibration_provenance.sources ?? {}).length > 0 && (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono text-[10.5px] text-slate-600">
                  {Object.entries(ks.calibration_provenance.sources).map(([key, src]) => (
                    <div key={key} className="bg-slate-50 border border-slate-200 rounded px-2 py-1 truncate" title={`${key}: ${src}`}>
                      <span className="text-slate-900">{key}</span> · {src}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* ==================================================================== */}
      {/* L4 MARKDOWN REPORT                                                   */}
      {/* ==================================================================== */}
      {activeTab === 'l4' && (
        <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span>
              L4 Serving ({sv.mode}) · {sv.results.length} sweep point(s) ·{' '}
              {formatFixed(sv.elapsed_s, 3)}s wall time
            </span>
            {artifacts.find((a) => a.name === '02_serving_report.json') && (
              <button
                type="button"
                onClick={() => {
                  const art = artifacts.find((a) => a.name === '02_serving_report.json');
                  if (art) onInspectArtifact(art);
                }}
                className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
              >
                <FileText className="w-3.5 h-3.5" />
                Inspect 02_serving_report.json
              </button>
            )}
          </div>
          <pre className="bg-slate-50 border border-slate-200 rounded-md p-3.5 text-[11px] font-mono text-slate-800 whitespace-pre-wrap overflow-x-auto max-h-80 overflow-y-auto leading-relaxed">
            {markdown || 'No Markdown report available.'}
          </pre>
        </section>
      )}

      {/* ==================================================================== */}
      {/* DISK ARTIFACTS DIRECTORY                                             */}
      {/* ==================================================================== */}
      {activeTab === 'files' && (
        <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
          {artifactDir && (
            <div className="bg-slate-50 border border-slate-200 rounded-md p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="min-w-0">
                <div className="text-[11px] text-slate-500">Persisted Run Output Directory</div>
                <div className="font-mono text-slate-900 mt-0.5 break-all">{artifactDir}</div>
              </div>
              <button
                type="button"
                onClick={handleCopyDir}
                className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
              >
                {copiedDir ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedDir ? 'Copied Path' : 'Copy Path'}
              </button>
            </div>
          )}

          {sortedArtifacts.length > 0 ? (
            <div className="overflow-x-auto border border-slate-200 rounded-md">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                  <tr>
                    <SortableTh label="Layer" sortKey="layer" sort={artSort} onSort={(k, d) => setArtSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <SortableTh label="File" sortKey="name" sort={artSort} onSort={(k, d) => setArtSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <th className="py-2 px-3 font-medium">Contents</th>
                    <SortableTh label="Size" sortKey="size" sort={artSort} onSort={(k, d) => setArtSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                    <th className="py-2 px-3 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sortedArtifacts.map((art) => (
                    <tr key={art.rel_path} className="hover:bg-slate-50/70">
                      <td className="py-2 px-3 font-mono text-[11px] uppercase text-slate-600">{art.layer}</td>
                      <td className="py-2 px-3 font-mono text-[11px] text-slate-900 whitespace-nowrap">{art.name}</td>
                      <td className="py-2 px-3 text-slate-600">{art.description}</td>
                      <td className="py-2 px-3 font-mono text-[11px] text-slate-600 text-right tabular-nums whitespace-nowrap">
                        {formatBytes(art.size_bytes)}
                      </td>
                      <td className="py-2 px-3 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => onInspectArtifact(art)}
                            className="px-2 py-1 text-[11px] font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded inline-flex items-center gap-1"
                          >
                            <ExternalLink className="w-3 h-3" />
                            Inspect
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              downloadArtifactViaFetch(art.rel_path, art.name).catch(() => {});
                            }}
                            className="px-2 py-1 text-[11px] font-medium text-slate-700 border border-slate-200 hover:bg-slate-50 rounded inline-flex items-center gap-1"
                          >
                            <Download className="w-3 h-3" />
                            Save
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-xs text-slate-500 py-6 text-center">
              No persisted artifact files reported for this run.
            </div>
          )}
        </section>
      )}

      {cfgModal && (
        <KernelCfgModal
          open={Boolean(cfgModal)}
          onClose={() => setCfgModal(null)}
          coFile={cfgModal.coFile}
          catalogId={cfgModal.catalogId}
          kernelFilter={cfgModal.kernelFilter}
          operatorLabel={cfgModal.operatorLabel}
          availableCoFiles={availableCoFiles}
          arch={resolvedHwSummary?.native_simulator_gpu ?? fw.gpu ?? 'mi300x'}
          onInspectArtifact={onInspectArtifact}
        />
      )}
    </div>
  );
};
