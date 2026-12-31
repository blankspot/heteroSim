import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Cpu,
  Download,
  Layers,
  Loader2,
  Play,
  Search,
} from 'lucide-react';
import type { ArtifactEntry, CommWindowV3Report, LockstepLayerReport } from '../types';
import {
  buildGanttLayout,
  summarizeLockstepMetrics,
  type GanttBarSegment,
} from '../utils/lockstepTimeline';
import {
  collectLockstepOptions,
  type LockstepBucketOption,
} from '../utils/lockstepAlignment';
import { formatFixed } from '../utils/simFormat';
import { downloadArtifactViaFetch } from '../utils/download';
import { CommBlockingSwimlane } from './CommBlockingSwimlane';
import { CommWindowV3Panel } from './CommWindowV3Panel';

interface LockstepTimelinePanelProps {
  report: LockstepLayerReport | null;
  lockstepOptions?: LockstepBucketOption[];
  selectedLockstepKey?: string;
  onSelectLockstepKey?: (key: string) => void;
  commWindowReport?: CommWindowV3Report | null;
  defaultModelId?: string;
  defaultGpuArch?: string;
  defaultNumGpus?: number;
  artifacts?: ArtifactEntry[];
  onInspectArtifact?: (artifact: ArtifactEntry) => void;
}

const GPU_QUICK_COUNTS = [2, 4, 8, 16];

const MEM_CLASS_LABELS: Record<string, string> = {
  act: '激活 (ACT)',
  weight: '稠密权重',
  moe_weight: 'MoE 专家权重',
  kv_cache: 'KV Cache',
  meta_scale: 'Scale / 页表',
  symm_data: '通信数据',
  symm_flag: '同步标志',
  host_io: 'Host / PCIe',
};

function formatMemClassLabel(cls: string): string {
  return MEM_CLASS_LABELS[cls] ?? cls;
}

function findArtifact(
  artifacts: ArtifactEntry[] | undefined,
  suffix: string
): ArtifactEntry | undefined {
  if (!artifacts || !suffix) return undefined;
  return artifacts.find(
    (a) => a.rel_path.endsWith(suffix) || a.name === suffix || a.abs_path === suffix
  );
}

function findArtifactForPath(
  artifacts: ArtifactEntry[] | undefined,
  pathHint: string | undefined,
  fallbackSuffix: string
): ArtifactEntry | undefined {
  if (!artifacts || artifacts.length === 0) return undefined;
  if (pathHint) {
    const normHint = pathHint.replace(/\\/g, '/');
    const parts = normHint.split('/').filter(Boolean);
    const tailTwo = parts.length >= 2 ? parts.slice(-2).join('/') : normHint;
    const exact = artifacts.find(
      (a) =>
        a.abs_path === pathHint ||
        a.rel_path === pathHint ||
        a.rel_path.replace(/\\/g, '/').endsWith(tailTwo)
    );
    if (exact) return exact;
  }
  return findArtifact(artifacts, fallbackSuffix);
}

function formatLayerKindLabel(kind: string | undefined): string {
  const k = String(kind || '').toLowerCase().trim();
  if (k === 'dense') return 'Dense';
  if (k === 'tail') return 'Tail';
  if (k === 'mtp') return 'MTP';
  return 'MoE';
}

function formatBytesCompact(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '—';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export const LockstepTimelinePanel: React.FC<LockstepTimelinePanelProps> = ({
  report,
  lockstepOptions,
  selectedLockstepKey,
  onSelectLockstepKey,
  commWindowReport,
  defaultModelId = 'deepseek-r1-671b',
  defaultGpuArch = 'mi300x',
  defaultNumGpus = 8,
  artifacts,
  onInspectArtifact,
}) => {

  // Optional standalone run result when user launches a quick N-GPU lockstep run directly here
  const [standaloneReport, setStandaloneReport] = useState<LockstepLayerReport | null>(null);
  const [standaloneArtifacts, setStandaloneArtifacts] = useState<ArtifactEntry[]>([]);
  const [runningStandalone, setRunningStandalone] = useState(false);
  const [evictMatrixTab, setEvictMatrixTab] = useState<'l2' | 'ic'>('l2');
  const [standaloneError, setStandaloneError] = useState<string | null>(null);

  // Standalone launcher controls
  const [launchGpus, setLaunchGpus] = useState<number>(() =>
    Math.max(2, Math.min(64, defaultNumGpus || 8))
  );
  const [launchPhase, setLaunchPhase] = useState<'decode' | 'prefill'>('decode');
  const [launchLayersSpec, setLaunchLayersSpec] = useState<string>('representative');
  const [launchTokens, setLaunchTokens] = useState<number>(32);

  // Interactive Gantt controls
  const [localSelectedKey, setLocalSelectedKey] = useState<string>('');
  const [nodeFilter, setNodeFilter] = useState<number | 'all'>('all');
  const [gpuQuery, setGpuQuery] = useState<string>('');
  const [zoom, setZoom] = useState<number>(1);
  const [selectedSegKey, setSelectedSegKey] = useState<string | null>(null);

  const rootReport = standaloneReport ?? report;
  const mergedArtifacts = useMemo(() => {
    const all = [...standaloneArtifacts, ...(artifacts ?? [])];
    const seen = new Set<string>();
    return all.filter((a) => {
      if (seen.has(a.rel_path)) return false;
      seen.add(a.rel_path);
      return true;
    });
  }, [standaloneArtifacts, artifacts]);

  const useControlledSelection = Boolean(
    !standaloneReport && lockstepOptions && lockstepOptions.length > 0 && onSelectLockstepKey
  );
  const bucketOptions = useMemo(
    () => (useControlledSelection ? lockstepOptions! : collectLockstepOptions(rootReport)),
    [useControlledSelection, lockstepOptions, rootReport]
  );
  const activeKey = useControlledSelection ? (selectedLockstepKey ?? '') : localSelectedKey;

  useEffect(() => {
    setNodeFilter('all');
    setGpuQuery('');
    setSelectedSegKey(null);
    if (!useControlledSelection) {
      if (bucketOptions.length > 0 && !bucketOptions.some((o) => o.key === localSelectedKey)) {
        setLocalSelectedKey(bucketOptions[0].key);
      }
    }
  }, [rootReport, useControlledSelection, bucketOptions, localSelectedKey]);

  const handleSelectBucket = (key: string) => {
    setSelectedSegKey(null);
    if (useControlledSelection && onSelectLockstepKey) {
      onSelectLockstepKey(key);
    } else {
      setLocalSelectedKey(key);
    }
  };

  const activeReport: LockstepLayerReport | null = useMemo(() => {
    if (bucketOptions.length > 0) {
      const hit = bucketOptions.find((o) => o.key === activeKey);
      return (hit ?? bucketOptions[0]).report;
    }
    return rootReport;
  }, [bucketOptions, activeKey, rootReport]);

  const activeCommWindow: CommWindowV3Report | null = commWindowReport ?? null;

  const kpi = useMemo(
    () => (activeReport ? summarizeLockstepMetrics(activeReport) : null),
    [activeReport]
  );

  const layout = useMemo(
    () =>
      activeReport
        ? buildGanttLayout(activeReport, { nodeFilter, gpuQuery, tickCount: 5 })
        : null,
    [activeReport, nodeFilter, gpuQuery]
  );

  const selectedSegment: GanttBarSegment | null = useMemo(() => {
    if (!layout || !selectedSegKey) return null;
    for (const row of layout.rows) {
      const hit = row.segments.find((s) => s.key === selectedSegKey);
      if (hit) return hit;
    }
    return null;
  }, [layout, selectedSegKey]);

  const reportArtifact = useMemo(
    () => findArtifactForPath(mergedArtifacts, activeReport?.report_path, 'lockstep_layer_report.json'),
    [mergedArtifacts, activeReport?.report_path]
  );
  const perfettoArtifact = useMemo(
    () =>
      findArtifactForPath(mergedArtifacts, activeReport?.perfetto_path, 'perfetto_lockstep_timeline.json'),
    [mergedArtifacts, activeReport?.perfetto_path]
  );

  const handleRunStandalone = async () => {
    if (runningStandalone) return;
    setRunningStandalone(true);
    setStandaloneError(null);
    try {
      const resp = await fetch('/api/lockstep-layer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: defaultModelId,
          layers_spec: launchLayersSpec || 'representative',
          num_gpus: Math.max(2, Math.min(64, launchGpus)),
          gpu_arch: defaultGpuArch,
          batch_tokens: Math.max(1, launchTokens),
          phase: launchPhase,
          fidelity: 'cycle',
          max_ctas_per_rank: launchGpus >= 16 ? 4 : 8,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (data.lockstep_layer) {
        setStandaloneReport(data.lockstep_layer as LockstepLayerReport);
        setStandaloneArtifacts(Array.isArray(data.artifacts) ? data.artifacts : []);
      }
    } catch (err) {
      setStandaloneError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningStandalone(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Standalone / Re-run Error Banner */}
      {standaloneError && (
        <div
          role="alert"
          className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 flex items-start gap-2"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-700" />
          <div>
            <div className="font-semibold">
              {'跨层连续锁步仿真执行失败'}
            </div>
            <div className="font-mono mt-0.5">{standaloneError}</div>
          </div>
        </div>
      )}

      {/* Empty State when no lockstep report exists yet */}
      {!activeReport && (
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div className="flex items-start gap-3">
            <Layers className="w-5 h-5 text-rose-700 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h3 className="text-sm font-semibold text-slate-900">
                {'多卡跨层连续锁步仿真（真实 .co）'}
              </h3>
              <p className="text-xs text-slate-600 leading-relaxed max-w-2xl">
                {'在单个 C++ heterosim_cpu 进程内连续执行完整 Transformer/MoE 层（MLA QKV → MLA Attn → AllReduce → 偏斜 FMoE → EP Combine），支持任意 N 卡（2/4/8/16+ 卡）。跨 kernel 保留 L2/MALL 缓存驻留，并将真实的慢卡到达偏斜连续传播至通信核的硬件因果等待 (stall_event)。'}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 border-t border-slate-100 text-xs">
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <div className="font-mono text-[11px] font-semibold text-slate-900">
                {'任意 N 卡互联拓扑'}
              </div>
              <p className="text-slate-600">
                {'2–8 卡运行在机内 xGMI 全互联；16+ 卡自动构建跨机 PCIe → NIC → Leaf → Spine 路由与 DCQCN/PFC 流控。'}
              </p>
            </div>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <div className="font-mono text-[11px] font-semibold text-slate-900">
                {'真实 .co 静态语义绑定 + rocprofv3'}
              </div>
              <p className="text-slate-600">
                {'反汇编真实 HSACO .co 保留完整寄存器与控制流，并绑定跨卡对称堆访存、系统级原子信号与事件驱动等待。'}
              </p>
            </div>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <div className="font-mono text-[11px] font-semibold text-slate-900">
                {'跨算子热缓存与全局时钟连续'}
              </div>
              <p className="text-slate-600">
                {'每张 GPU 按独立的 CP/ACE 启动延迟异步推进到下一算子，仅失效 vL1，全程不重置时钟、不清空 L2/MALL。'}
              </p>
            </div>
          </div>

          {/* Direct Interactive Standalone Launcher */}
          <div className="pt-3 border-t border-slate-200 flex flex-wrap items-end gap-3">
            <div>
              <label
                htmlFor="lockstep-standalone-gpus"
                className="block text-[11px] font-medium text-slate-600 mb-1"
              >
                {'仿真卡数 (N)'}
              </label>
              <div className="flex items-center gap-1">
                {GPU_QUICK_COUNTS.map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => setLaunchGpus(n)}
                    className={`h-8 px-2.5 text-xs font-mono rounded-md transition-colors ${
                      launchGpus === n
                        ? 'bg-slate-900 text-white'
                        : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }`}
                  >
                    {n}G
                  </button>
                ))}
                <input
                  id="lockstep-standalone-gpus"
                  type="number"
                  min={2}
                  max={64}
                  value={launchGpus}
                  onChange={(e) =>
                    setLaunchGpus(Math.max(2, Math.min(64, Number.parseInt(e.target.value, 10) || 2)))
                  }
                  className="h-8 w-16 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="lockstep-standalone-layers"
                className="block text-[11px] font-medium text-slate-600 mb-1"
              >
                {'精仿层选择'}
              </label>
              <select
                id="lockstep-standalone-layers"
                value={launchLayersSpec}
                onChange={(e) => setLaunchLayersSpec(e.target.value)}
                className="h-8 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
              >
                <option value="representative">{'代表性异构层 (Dense+MoE)'}</option>
                <option value="0">{'仅第 0 层 (Dense)'}</option>
                <option value="3">{'仅第 3 层 (MoE)'}</option>
                <option value="dense">{'全部 Dense 层'}</option>
                <option value="all">{'模型全部层'}</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="lockstep-standalone-phase"
                className="block text-[11px] font-medium text-slate-600 mb-1"
              >
                {'执行阶段'}
              </label>
              <select
                id="lockstep-standalone-phase"
                value={launchPhase}
                onChange={(e) => setLaunchPhase(e.target.value === 'prefill' ? 'prefill' : 'decode')}
                className="h-8 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
              >
                <option value="decode">decode</option>
                <option value="prefill">prefill</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="lockstep-standalone-tokens"
                className="block text-[11px] font-medium text-slate-600 mb-1"
              >
                {'单卡 Tokens'}
              </label>
              <input
                id="lockstep-standalone-tokens"
                type="number"
                min={1}
                max={4096}
                value={launchTokens}
                onChange={(e) =>
                  setLaunchTokens(Math.max(1, Number.parseInt(e.target.value, 10) || 32))
                }
                className="h-8 w-20 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
              />
            </div>

            <div className="flex items-center gap-2 ml-auto">
              <button
                type="button"
                onClick={handleRunStandalone}
                disabled={runningStandalone}
                className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
              >
                {runningStandalone ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Play className="w-3.5 h-3.5" />
                )}
                {runningStandalone
                  ? `正在运行 ${launchGpus} 卡 C++ 锁步仿真...`
                  : `立即运行 ${launchGpus} 卡跨层锁步`}
              </button>
            </div>
          </div>
        </section>
      )}

      {!activeReport && activeCommWindow && (
        <CommWindowV3Panel report={activeCommWindow} />
      )}

      {/* Populated Multi-GPU Cross-Layer Lockstep View */}
      {activeReport && kpi && layout && (
        <>
          {/* Header + Export + Quick Re-Run Bar */}
          <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {'多卡跨层连续锁步时间轴（真实 .co）'}
                </h3>
                <div className="text-xs font-mono text-slate-500 mt-0.5 tabular-nums">
                  {activeReport.gpu_arch.toUpperCase()} · {kpi.scaleLabelZh} ·{' '}
                  {activeReport.phase}
                  {activeReport.selected_layers && activeReport.selected_layers.length > 0
                    ? ` · ${activeReport.selected_layers.length}L (${activeReport.selected_layers
                        .slice(0, 4)
                        .map((l) => `L${l.index}:${l.kind === 'dense' ? 'Dense' : 'MoE'}`)
                        .join('→')}${activeReport.selected_layers.length > 4 ? '…' : ''})`
                    : ''}{' '}
                  · {activeReport.batch_tokens} tok/rank · H={activeReport.hidden_dim} ·{' '}
                  {activeReport.kv_len ? `KV=${activeReport.kv_len} · ` : ''}
                  {activeReport.lockstep_precision === 'standard' ? '标准全锁步' : '全量精确锁步'} ·{' '}
                  {activeReport.fidelity} ({formatFixed(activeReport.effective_freq_ghz, 2)} GHz)
                  {(activeReport.concurrent_overlap_us ?? 0) > 0.01
                    ? ` · 多流并发重叠 ${formatFixed(activeReport.concurrent_overlap_us ?? 0, 2)} µs`
                    : ''}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {bucketOptions.length > 1 && (
                  <div
                    role="group"
                    aria-label="锁步阶段与负载桶切换"
                    className="inline-flex flex-wrap items-center p-0.5 bg-slate-100 border border-slate-200 rounded-md"
                  >
                    {bucketOptions.map((opt) => {
                      const isSelected =
                        opt.key === (activeKey || bucketOptions[0]?.key);
                      return (
                        <button
                          key={opt.key}
                          type="button"
                          onClick={() => handleSelectBucket(opt.key)}
                          className={`h-7 px-2.5 text-xs font-mono rounded whitespace-nowrap transition-colors ${
                            isSelected
                              ? 'bg-slate-900 text-white'
                              : 'text-slate-700 hover:text-slate-900'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                )}

                {reportArtifact && onInspectArtifact && (
                  <button
                    type="button"
                    onClick={() => onInspectArtifact(reportArtifact)}
                    className="h-8 px-2.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
                  >
                    <ArrowUpRight className="w-3.5 h-3.5" />
                    lockstep_layer_report.json
                  </button>
                )}

                {perfettoArtifact && (
                  <button
                    type="button"
                    onClick={() =>
                      downloadArtifactViaFetch(perfettoArtifact.rel_path, perfettoArtifact.name)
                    }
                    className="h-8 px-2.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Perfetto JSON
                  </button>
                )}
              </div>
            </div>

            {/* 5-Metric KPI Strip (flat hairline dividers, tabular-nums, zero pills) */}
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-2.5 pt-3 border-t border-slate-100">
              <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md min-w-0">
                <div className="text-[11px] text-slate-500 truncate">
                  {'整层连续耗时'}
                </div>
                <div className="text-base font-bold font-mono text-rose-700 tabular-nums whitespace-nowrap mt-0.5">
                  {formatFixed(kpi.totalUs, 2)} µs
                </div>
                <div className="text-[11px] font-mono text-slate-500 tabular-nums truncate">
                  {kpi.totalCycles.toLocaleString()} cyc
                </div>
              </div>

              <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md min-w-0">
                <div className="text-[11px] text-slate-500 truncate">
                  {'最大跨卡到达偏斜'}
                </div>
                <div className="text-base font-bold font-mono text-amber-700 tabular-nums whitespace-nowrap mt-0.5">
                  {formatFixed(kpi.maxArrivalSkewUs, 2)} µs
                </div>
                <div className="text-[11px] font-mono text-slate-500 tabular-nums truncate">
                  {'平均等待'} {formatFixed(kpi.totalEventWaitUs, 2)} µs
                </div>
              </div>

              <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md min-w-0">
                <div className="text-[11px] text-slate-500 truncate">
                  {'跨算子 L2/MALL 命中'}
                </div>
                <div className="text-base font-bold font-mono text-emerald-700 tabular-nums whitespace-nowrap mt-0.5">
                  {formatFixed(kpi.crossKernelCacheHitPct, 1)}%
                </div>
                <div className="text-[11px] font-mono text-slate-500 tabular-nums truncate">
                  L2 {activeReport.cross_kernel_l2_hits.toLocaleString()} · MALL{' '}
                  {activeReport.cross_kernel_ic_hits.toLocaleString()}
                </div>
              </div>

              <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md min-w-0">
                <div className="text-[11px] text-slate-500 truncate">
                  {'代表层真实 .co 发射'}
                </div>
                <div className="text-base font-bold font-mono text-slate-900 tabular-nums whitespace-nowrap mt-0.5">
                  {kpi.realCoKernels} / {kpi.kernelCount}
                </div>
                <div className="text-[11px] font-mono text-slate-500 tabular-nums truncate">
                  {`${activeReport.selected_layers?.length || 1} 代表层 (${(activeReport.selected_layers ?? []).map((l) => `L${l.index}`).join('+') || 'L0'}) · ${activeReport.phase}`}
                </div>
              </div>

              <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md min-w-0">
                <div className="text-[11px] text-slate-500 truncate">
                  {'仿真集群规模'}
                </div>
                <div className="text-base font-bold font-mono text-slate-900 tabular-nums whitespace-nowrap mt-0.5">
                  {activeReport.num_gpus}G · {activeReport.num_nodes}N
                </div>
                <div className="text-[11px] font-mono text-slate-500 tabular-nums truncate">
                  {activeReport.multi_node
                    ? '跨机 Scale-Out'
                    : '机内 xGMI'}{' '}
                  · 远程行 {activeReport.total_remote_lines.toLocaleString()}
                </div>
              </div>
            </div>
          </section>

          {/* Focal Anchor: Interactive Multi-GPU Cross-Layer Gantt Chart */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2.5">
              <div>
                <h4 className="text-sm font-semibold text-slate-900">
                  {'多卡连续执行甘特图'}
                </h4>
                <div className="text-[11px] text-slate-500">
                  {'点击任意算子执行条可查看精确周期、跨算子 L2/MALL 命中与硬件因果同步等待 (stall_event)。'}
                </div>
              </div>

              {/* Filter & Zoom Controls */}
              <div className="flex flex-wrap items-center gap-2">
                {layout.nodes.length > 1 && (
                  <select
                    aria-label={'按节点筛选'}
                    value={nodeFilter === 'all' ? 'all' : String(nodeFilter)}
                    onChange={(e) =>
                      setNodeFilter(e.target.value === 'all' ? 'all' : Number(e.target.value))
                    }
                    className="h-8 px-2 text-xs bg-white border border-slate-300 rounded-md text-slate-800"
                  >
                    <option value="all">
                      {`全部节点 (${layout.nodes.length})`}
                    </option>
                    {layout.nodes.map((n) => (
                      <option key={n} value={String(n)}>
                        {`节点 ${n}`}
                      </option>
                    ))}
                  </select>
                )}

                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    aria-label={'筛选 GPU 范围'}
                    value={gpuQuery}
                    onChange={(e) => setGpuQuery(e.target.value)}
                    placeholder={'筛选如 0-7, 15'}
                    className="h-8 w-36 pl-7 pr-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-800 placeholder:text-slate-400"
                  />
                </div>

                <select
                  aria-label={'时间轴缩放'}
                  value={String(zoom)}
                  onChange={(e) => setZoom(Number(e.target.value) || 1)}
                  className="h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-800"
                >
                  <option value="1">1.0x</option>
                  <option value="1.5">1.5x</option>
                  <option value="2">2.0x</option>
                  <option value="3">3.0x</option>
                </select>
              </div>
            </div>

            {/* Color Legend Strip */}
            <div className="px-4 py-2 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
              <div className="flex flex-wrap items-center gap-4">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-2.5 rounded-xs bg-slate-800 inline-block" />
                  {'计算算子 (.co)'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-2.5 rounded-xs bg-rose-700 inline-block" />
                  {'通信有效执行（传输/归约）'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="w-3 h-2.5 rounded-xs inline-block border border-amber-600"
                    style={{
                      backgroundImage:
                        'repeating-linear-gradient(135deg, #f59e0b 0, #f59e0b 3px, #fef3c7 3px, #fef3c7 6px)',
                    }}
                  />
                  {'其中：跨卡同步等待（墙钟子区间）'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-2.5 rounded-xs bg-slate-300 inline-block" />
                  {'CP/ACE 启动延迟'}
                </span>
              </div>
              <span className="font-mono text-slate-500 tabular-nums">
                {`显示 ${layout.visibleGpuCount} / ${layout.totalGpuCount} 卡`}
              </span>
            </div>

            {/* Scrollable Gantt Body */}
            <div className="overflow-x-auto">
              <div
                style={zoom > 1 ? { minWidth: `${Math.round(620 * zoom)}px` } : undefined}
                className="p-4 space-y-1.5 min-w-[540px]"
              >
                {/* Time Axis Ticks */}
                <div className="flex items-center text-[10px] font-mono text-slate-500 tabular-nums pb-1 border-b border-slate-200">
                  <div className="w-24 shrink-0 pr-2 text-slate-600 font-semibold">
                    {'GPU / 节点'}
                  </div>
                  <div className="flex-1 flex items-center justify-between">
                    {layout.ticksUs.map((tick, idx) => (
                      <span key={idx}>{tick.toFixed(1)} µs</span>
                    ))}
                  </div>
                  <div className="w-16 shrink-0 pl-2 text-right text-slate-500">
                    {'等待 µs'}
                  </div>
                </div>

                {/* GPU Rows */}
                {layout.rows.length === 0 ? (
                  <div className="py-8 text-center text-xs text-slate-500">
                    {'当前筛选条件未匹配到任何 GPU。'}
                  </div>
                ) : (
                  <div className="divide-y divide-slate-100 max-h-[420px] overflow-y-auto">
                    {layout.rows.map((row) => (
                      <div key={row.gpuId} className="flex items-center py-1.5 hover:bg-slate-50/70">
                        <div className="w-24 shrink-0 pr-2 font-mono text-[11px] font-medium text-slate-800 tabular-nums">
                          {row.label}
                        </div>

                        <div className="flex-1 relative h-7 bg-slate-50 border border-slate-200/80 rounded-xs overflow-hidden">
                          {/* Comm barrier alignment guide lines */}
                          {layout.barriers.map((b) => (
                            <div
                              key={`b-${b.kernelIdx}`}
                              style={{ left: `${b.endPct}%` }}
                              title={`${b.kernelName} sync complete (arrival skew ${b.arrivalSkewUs.toFixed(2)} µs)`}
                              className="absolute top-0 bottom-0 border-l border-dashed border-rose-300 pointer-events-none"
                            />
                          ))}

                          {row.segments.map((seg) => {
                            const isSelected = selectedSegKey === seg.key;
                            const isComm = seg.role === 'comm';
                            return (
                              <React.Fragment key={seg.key}>
                                {/* CP/ACE Launch Lead Segment */}
                                {seg.launchWidthPct > 0.15 && (
                                  <div
                                    style={{
                                      left: `${seg.launchLeftPct}%`,
                                      width: `${seg.launchWidthPct}%`,
                                    }}
                                    className="absolute top-1.5 bottom-1.5 bg-slate-300 pointer-events-none"
                                  />
                                )}
                                {/* Kernel Execution Bar */}
                                <button
                                  type="button"
                                  aria-label={`${seg.kernelName} on GPU ${seg.gpuId}`}
                                  onClick={() =>
                                    setSelectedSegKey(isSelected ? null : seg.key)
                                  }
                                  style={{
                                    left: `${seg.leftPct}%`,
                                    width: `${seg.widthPct}%`,
                                  }}
                                  title={`${seg.kernelName} (GPU ${seg.gpuId}) · ${seg.startUs.toFixed(2)}–${seg.endUs.toFixed(2)} µs (${seg.durUs.toFixed(2)} µs${seg.waitUs > 0 ? `, wait ${seg.waitUs.toFixed(2)} µs${seg.waitStartUs !== undefined && seg.waitEndUs !== undefined ? ` @ ${seg.waitStartUs.toFixed(2)}–${seg.waitEndUs.toFixed(2)} µs` : ''}` : ''})`}
                                  className={`absolute top-1 bottom-1 rounded-[2px] text-left overflow-hidden transition-opacity focus:outline-none focus:ring-2 focus:ring-slate-900 ${
                                    isComm
                                      ? 'bg-rose-700 hover:bg-rose-800 text-white'
                                      : 'bg-slate-800 hover:bg-slate-900 text-white'
                                  } ${isSelected ? 'ring-2 ring-amber-400 z-10' : ''}`}
                                >
                                  {/* Overlaid hardware sync spin-wait hatch positioned at true temporal wait window */}
                                  {seg.waitWidthPct > 0.5 && (
                                    <span
                                      style={{
                                        left: `${seg.waitLeftPct}%`,
                                        width: `${seg.waitWidthPct}%`,
                                        backgroundImage:
                                          'repeating-linear-gradient(135deg, rgba(245,158,11,0.92) 0, rgba(245,158,11,0.92) 3px, rgba(254,243,199,0.85) 3px, rgba(254,243,199,0.85) 6px)',
                                      }}
                                      className={`absolute top-0 bottom-0 pointer-events-none ${seg.waitLeftPct > 0.5 ? 'border-l border-amber-500/80' : ''} ${seg.waitLeftPct + seg.waitWidthPct < 99.5 ? 'border-r border-amber-500/80' : ''}`}
                                    />
                                  )}
                                  {seg.widthPct >= 7 && (
                                    <span className="relative z-[1] px-1 text-[10px] font-mono leading-5 truncate block">
                                      {seg.kernelName}
                                    </span>
                                  )}
                                </button>
                              </React.Fragment>
                            );
                          })}
                        </div>

                        <div
                          className={`w-16 shrink-0 pl-2 text-right font-mono text-[11px] tabular-nums ${
                            row.totalWaitUs > 0.05 ? 'text-amber-700 font-semibold' : 'text-slate-400'
                          }`}
                        >
                          {row.totalWaitUs.toFixed(2)}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Selected (GPU, Kernel) Microarch Drilldown Drawer */}
            {selectedSegment && (
              <div className="px-4 py-3.5 bg-slate-50 border-t border-slate-200 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs">
                    <Cpu className="w-4 h-4 text-rose-700" />
                    <span className="font-mono font-semibold text-slate-900">
                      GPU {selectedSegment.gpuId} · {selectedSegment.kernelName}
                    </span>
                    <span className="font-mono text-[11px] text-slate-500">
                      ({selectedSegment.role} · {selectedSegment.coSource || 'synthetic'} ·{' '}
                      {selectedSegment.bindingMode})
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedSegKey(null)}
                    className="text-xs text-slate-500 hover:text-slate-900"
                  >
                    {'关闭'}
                  </button>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5 text-xs font-mono tabular-nums">
                  <div className="p-2 bg-white border border-slate-200 rounded">
                    <div className="font-sans text-[10px] text-slate-500">
                      {'起止时间 (µs)'}
                    </div>
                    <div className="font-semibold text-slate-900 mt-0.5">
                      {selectedSegment.startUs.toFixed(2)} → {selectedSegment.endUs.toFixed(2)}
                    </div>
                  </div>
                  <div className="p-2 bg-white border border-slate-200 rounded">
                    <div className="font-sans text-[10px] text-slate-500">
                      {'耗时 / 启动'}
                    </div>
                    <div className="font-semibold text-slate-900 mt-0.5">
                      {selectedSegment.durUs.toFixed(2)} µs / {selectedSegment.record.launch_overhead_cycles} cyc
                    </div>
                  </div>
                  <div className="p-2 bg-white border border-slate-200 rounded">
                    <div className="font-sans text-[10px] text-slate-500">
                      {'墙钟同步等待 / 有效执行'}
                    </div>
                    <div className="font-semibold text-amber-700 mt-0.5">
                      {selectedSegment.waitUs.toFixed(2)} µs /{' '}
                      <span className="text-slate-800">
                        {Math.max(0, selectedSegment.durUs - selectedSegment.waitUs).toFixed(2)} µs
                      </span>
                    </div>
                    {selectedSegment.waitUs > 0.01 &&
                      selectedSegment.waitStartUs !== undefined &&
                      selectedSegment.waitEndUs !== undefined && (
                        <div className="text-[10px] text-amber-700/80 mt-0.5">
                          {selectedSegment.waitStartUs.toFixed(2)} → {selectedSegment.waitEndUs.toFixed(2)} µs
                        </div>
                      )}
                  </div>
                  <div className="p-2 bg-white border border-slate-200 rounded">
                    <div className="font-sans text-[10px] text-slate-500">
                      {'L2 / MALL / HBM'}
                    </div>
                    <div className="font-semibold text-emerald-700 mt-0.5">
                      {(selectedSegment.record.l2_hit ?? 0).toLocaleString()} / {(selectedSegment.record.ic_hit ?? 0).toLocaleString()} /{' '}
                      {(selectedSegment.record.hbm ?? 0).toLocaleString()}
                    </div>
                  </div>
                  <div className="p-2 bg-white border border-slate-200 rounded">
                    <div className="font-sans text-[10px] text-slate-500">
                      {'远程行 / 完成 WG'}
                    </div>
                    <div className="font-semibold text-slate-900 mt-0.5">
                      {(selectedSegment.record.remote ?? 0).toLocaleString()} / {selectedSegment.record.ctas_completed ?? 0}
                    </div>
                  </div>
                  <div className="p-2 bg-white border border-slate-200 rounded">
                    <div className="font-sans text-[10px] text-slate-500">
                      {'VMCNT / Fence / MFMA'}
                    </div>
                    <div className="font-semibold text-slate-900 mt-0.5">
                      {(selectedSegment.record.stall_vmcnt ?? selectedSegment.record.stall_vmem ?? 0).toLocaleString()} /{' '}
                      {(selectedSegment.record.stall_fence ?? 0).toLocaleString()} /{' '}
                      {(selectedSegment.record.mfma_busy_cycles ?? selectedSegment.record.stall_mfma ?? 0).toLocaleString()}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Communication IO / Compute Blocking & Queueing Swimlane for Stage 4e Collective Kernels */}
          <CommBlockingSwimlane
            timeline={activeReport.comm_blocking_timeline}
            fallbackLockstep={activeReport}
          />

          {/* Unified Stage 4e XCD-IOD Affinity & Warp Specialization (or Legacy Comm-Window v3) */}
          <CommWindowV3Panel report={activeCommWindow} lockstepReport={activeReport} />

          {/* 7-Class Memory & Communication Contention Breakdown */}
          {activeReport.mem_class_telemetry && (() => {
            const mc = activeReport.mem_class_telemetry;
            const freqGhz = Math.max(0.1, activeReport.effective_freq_ghz || activeReport.freq_ghz || 2.1);
            const cycToUs = 1e-3 / freqGhz;
            const activeIndices = mc.classes
              .map((cls, idx) => ({ cls, idx, st: mc.per_class[cls] }))
              .filter(({ st }) =>
                st &&
                (st.l2_hit + st.l2_miss + st.ic_hit + st.ic_miss + st.ic_bypass_uc +
                  st.hbm_rd_bytes + st.hbm_wr_bytes + st.xgmi_tx_bytes + st.noc_cross_iod_reqs) > 0
              );
            const mat = evictMatrixTab === 'l2' ? mc.l2_evict_matrix : mc.ic_evict_matrix;
            let maxOffDiag = 0;
            for (const r of activeIndices) {
              for (const c of activeIndices) {
                if (r.idx !== c.idx) {
                  const v = mat?.[r.idx]?.[c.idx] ?? 0;
                  if (v > maxOffDiag) maxOffDiag = v;
                }
              }
            }
            const totWrTurns = activeIndices.reduce((acc, x) => acc + (x.st?.hbm_wr_drain_turns ?? 0), 0);
            const totNocQUs = activeIndices.reduce((acc, x) => acc + (x.st?.noc_queue_cycles ?? 0) * cycToUs, 0);
            return (
              <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-semibold text-slate-900">
                      {'访存与通信耦合剖析'}
                    </h4>
                    <div className="text-[11px] text-slate-500">
                      {'按 7 类张量统计 L2 / MALL 命中率、HBM 读写带宽与行切换、跨 IOD SDF Ring 排队及跨类缓存驱逐。'}
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-600 tabular-nums">
                    <span>
                      {'HBM 读写转向'}:{' '}
                      <strong className="text-slate-900">{totWrTurns.toLocaleString()}</strong>
                    </span>
                    <span>
                      {'跨 IOD 排队'}:{' '}
                      <strong className="text-amber-700">{formatFixed(totNocQUs, 2)} µs</strong>
                    </span>
                    {(activeReport.concurrent_overlap_us ?? 0) > 0 && (
                      <span>
                        {'多流重叠'}:{' '}
                        <strong className="text-emerald-700">
                          {formatFixed(activeReport.concurrent_overlap_us ?? 0, 2)} µs
                        </strong>
                      </span>
                    )}
                  </div>
                </div>

                {/* Per-Class Memory & Fabric Table */}
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                      <tr>
                        <th className="py-2 px-3 font-medium">{'张量访存类别'}</th>
                        <th className="py-2 px-2 font-medium text-right">{'L2 命中率'}</th>
                        <th className="py-2 px-2 font-medium text-right">{'MALL 命中率'}</th>
                        <th className="py-2 px-2 font-medium text-right">{'HBM 读 / 写'}</th>
                        <th className="py-2 px-2 font-medium text-right">{'HBM 行命中'}</th>
                        <th className="py-2 px-2 font-medium text-right">{'读写转向'}</th>
                        <th className="py-2 px-2 font-medium text-right">{'跨 IOD 排队'}</th>
                        <th className="py-2 px-3 font-medium text-right">{'xGMI 发送'}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                      {activeIndices.map(({ cls, st }) => {
                        const l2Tot = st.l2_hit + st.l2_miss;
                        const icTot = st.ic_hit + st.ic_miss;
                        const rowTot = st.hbm_row_hit + st.hbm_row_miss;
                        return (
                          <tr key={cls} className="hover:bg-slate-50/70">
                            <td className="py-2 px-3 font-sans font-medium text-slate-900">
                              {formatMemClassLabel(cls)}
                            </td>
                            <td className="py-2 px-2 text-right text-emerald-700">
                              {l2Tot > 0 ? `${formatFixed(st.l2_hit_pct, 1)}%` : '—'}
                            </td>
                            <td className="py-2 px-2 text-right text-sky-700">
                              {icTot > 0
                                ? `${formatFixed(st.ic_hit_pct, 1)}%`
                                : st.ic_bypass_uc > 0
                                  ? `UC 旁路 (${st.ic_bypass_uc.toLocaleString()})`
                                  : '—'}
                            </td>
                            <td className="py-2 px-2 text-right text-slate-800">
                              {formatBytesCompact(st.hbm_rd_bytes)} / {formatBytesCompact(st.hbm_wr_bytes)}
                            </td>
                            <td className="py-2 px-2 text-right text-slate-700">
                              {rowTot > 0 ? `${formatFixed(st.hbm_row_hit_pct, 1)}%` : '—'}
                            </td>
                            <td className="py-2 px-2 text-right text-amber-700">
                              {st.hbm_wr_drain_turns > 0 ? st.hbm_wr_drain_turns.toLocaleString() : '—'}
                            </td>
                            <td className="py-2 px-2 text-right text-slate-700">
                              {(st.noc_queue_us ?? st.noc_queue_cycles * cycToUs) > 0
                                ? `${formatFixed(st.noc_queue_us ?? st.noc_queue_cycles * cycToUs, 2)} µs`
                                : '—'}
                            </td>
                            <td className="py-2 px-3 text-right text-rose-700">
                              {formatBytesCompact(st.xgmi_tx_bytes)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Cross-Class Cache Eviction Matrix (Evictor Row -> Victim Column) */}
                {activeIndices.length >= 2 && Array.isArray(mat) && (
                  <div className="p-4 border-t border-slate-200 bg-slate-50/40 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-xs font-semibold text-slate-800">
                        {'跨类缓存驱逐矩阵（行 = 驱逐发起方，列 = 被驱逐方，单位：缓存行）'}
                      </div>
                      <div className="inline-flex items-center p-0.5 bg-slate-100 border border-slate-200 rounded-md text-[11px]">
                        <button
                          type="button"
                          onClick={() => setEvictMatrixTab('l2')}
                          className={`px-2 py-0.5 rounded font-medium ${
                            evictMatrixTab === 'l2'
                              ? 'bg-slate-900 text-white'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {'L2 驱逐'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setEvictMatrixTab('ic')}
                          className={`px-2 py-0.5 rounded font-medium ${
                            evictMatrixTab === 'ic'
                              ? 'bg-slate-900 text-white'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          {'MALL (IC) 驱逐'}
                        </button>
                      </div>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left border-collapse text-[11px] font-mono tabular-nums">
                        <thead>
                          <tr className="text-slate-500 border-b border-slate-200">
                            <th className="py-1.5 px-2 font-sans font-medium">{'发起方 \\ 被驱逐方'}</th>
                            {activeIndices.map(({ cls }) => (
                              <th key={cls} className="py-1.5 px-2 text-right font-sans font-medium whitespace-nowrap">
                                {formatMemClassLabel(cls)}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {activeIndices.map(({ cls: rCls, idx: ri }) => (
                            <tr key={rCls}>
                              <td className="py-1.5 px-2 font-sans font-medium text-slate-800 whitespace-nowrap">
                                {formatMemClassLabel(rCls)}
                              </td>
                              {activeIndices.map(({ cls: cCls, idx: ci }) => {
                                const val = mat?.[ri]?.[ci] ?? 0;
                                const isOffDiag = ri !== ci;
                                const ratio = isOffDiag && maxOffDiag > 0 ? val / maxOffDiag : 0;
                                const bg =
                                  val === 0
                                    ? ''
                                    : !isOffDiag
                                      ? 'bg-slate-100 text-slate-600'
                                      : ratio > 0.5
                                        ? 'bg-rose-100 text-rose-900 font-semibold'
                                        : ratio > 0.15
                                          ? 'bg-amber-100 text-amber-900 font-medium'
                                          : 'bg-amber-50 text-amber-800';
                                return (
                                  <td
                                    key={cCls}
                                    title={`${formatMemClassLabel(rCls)} 驱逐 ${formatMemClassLabel(cCls)}: ${val.toLocaleString()} 行`}
                                    className={`py-1.5 px-2 text-right ${bg}`}
                                  >
                                    {val > 0 ? val.toLocaleString() : '—'}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </section>
            );
          })()}

          {/* Per-Kernel Cross-Layer Summary Table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
              <h4 className="text-sm font-semibold text-slate-900">
                {'跨层算子溯源、偏斜与缓存汇总表'}
              </h4>
              <span className="text-xs font-mono text-slate-500 tabular-nums">
                {activeReport.kernels.length} kernel(s)
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                  <tr>
                    <th className="py-2 px-3 font-medium">Kernel</th>
                    <th className="py-2 px-2 font-medium">.co Binary / Binding</th>
                    <th className="py-2 px-2 font-medium text-right">
                      {'到达偏斜 (µs)'}
                    </th>
                    <th className="py-2 px-2 font-medium text-right">
                      {'中位 / 最大 (µs)'}
                    </th>
                    <th className="py-2 px-2 font-medium text-right">
                      {'L2/MALL 命中'}
                    </th>
                    <th className="py-2 px-2 font-medium text-right">
                      {'平均同步等待'}
                    </th>
                    <th className="py-2 px-3 font-medium text-right">
                      {'单卡载荷'}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                  {activeReport.kernels.map((k) => (
                    <tr key={k.index} className="hover:bg-slate-50/70">
                      <td className="py-2 px-3">
                        <div className="font-semibold text-slate-900">{k.name}</div>
                        <div className="text-[10px] text-slate-500">
                          #{k.index}
                          {k.layer_idx !== undefined && k.layer_idx >= 0
                            ? ` · L${k.layer_idx} (${formatLayerKindLabel(k.layer_kind)})`
                            : k.layer_kind
                              ? ` · ${formatLayerKindLabel(k.layer_kind)}`
                              : ''}{' '}
                          · {k.role}
                        </div>
                      </td>
                      <td className="py-2 px-2 max-w-[220px]">
                        <div className="text-slate-800 truncate" title={k.co_source}>
                          {k.co_source || 'synthetic'}
                        </div>
                        <div className="text-[10px] text-slate-500">{k.binding_mode}</div>
                      </td>
                      <td
                        className={`py-2 px-2 text-right ${
                          k.arrival_skew_us > 0.1 ? 'text-amber-700 font-semibold' : 'text-slate-600'
                        }`}
                      >
                        {formatFixed(k.arrival_skew_us, 2)}
                      </td>
                      <td className="py-2 px-2 text-right text-slate-800">
                        {formatFixed(k.median_dur_us, 2)} / {formatFixed(k.max_dur_us, 2)}
                      </td>
                      <td className="py-2 px-2 text-right text-emerald-700 font-medium">
                        {formatFixed(k.l2_mall_hit_rate_pct, 1)}%
                      </td>
                      <td
                        className={`py-2 px-2 text-right ${
                          k.stall_event_us_avg > 0.05 ? 'text-rose-700 font-semibold' : 'text-slate-500'
                        }`}
                      >
                        {k.stall_event_us_avg > 0 ? `${formatFixed(k.stall_event_us_avg, 2)} µs` : '—'}
                      </td>
                      <td className="py-2 px-3 text-right text-slate-600">
                        {formatBytesCompact(k.payload_bytes_per_rank)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
