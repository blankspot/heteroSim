import React, { useEffect, useMemo, useState } from 'react';
import { Activity, Cpu, GitBranch, Layers, Network } from 'lucide-react';
import type {
  FrameworkBundleOpPreview,
  FrameworkBundlePreview,
  KernelLockTableDto,
  LayerComputeProbeResult,
  LayerIoProbeResult,
  LockstepLayerReport,
  MicroscopeReport,
  MicroscopeStage4bItem,
  MicroscopeStage4cItem,
} from '../types';
import {
  computePyTorchDagLayout,
  enrichOpsWithMultiStreamDag,
  type MultiStreamOpHint,
  type PyTorchDagNode,
} from '../utils/frameworkGraphLayout';
import {
  computeLockstepSectionSummary,
  matchLockstepForDagOps,
  type LockstepBucketOption,
  type LockstepDagNodeMatch,
  type LockstepLayerSectionKey,
} from '../utils/lockstepAlignment';

interface ModelOperatorGraphPanelProps {
  frameworkBundle: FrameworkBundlePreview | null | undefined;
  kernelLock?: KernelLockTableDto | null;
  layerComputeProbe: LayerComputeProbeResult | null | undefined;
  layerIoProbe: LayerIoProbeResult | null | undefined;
  microscopeReport: MicroscopeReport | null | undefined;
  lockstepReport: LockstepLayerReport | null | undefined;
  lockstepOptions?: LockstepBucketOption[];
  selectedLockstepKey?: string;
  onSelectLockstepKey?: (key: string) => void;
  perRoleSource?: Record<string, { source: string; file: string; exists: boolean }>;
  isCycleRun: boolean;
}

type LayerSectionKey = LockstepLayerSectionKey;

const CATEGORY_STYLE: Record<
  PyTorchDagNode['category'],
  { label: string; accent: string; badgeBg: string; badgeText: string }
> = {
  gemm: {
    label: 'GEMM',
    accent: '#334155',
    badgeBg: 'bg-slate-100',
    badgeText: 'text-slate-700',
  },
  attn: {
    label: 'Attention',
    accent: '#2563eb',
    badgeBg: 'bg-blue-50',
    badgeText: 'text-blue-700',
  },
  moe: {
    label: 'MoE',
    accent: '#7c3aed',
    badgeBg: 'bg-violet-50',
    badgeText: 'text-violet-700',
  },
  comm: {
    label: '集合通信',
    accent: '#d97706',
    badgeBg: 'bg-amber-50',
    badgeText: 'text-amber-800',
  },
  glue: {
    label: 'Norm/Glue',
    accent: '#0d9488',
    badgeBg: 'bg-teal-50',
    badgeText: 'text-teal-700',
  },
  other: {
    label: '其他',
    accent: '#64748b',
    badgeBg: 'bg-slate-100',
    badgeText: 'text-slate-600',
  },
};

const BOTTLENECK_META: Record<
  'compute' | 'hbm' | 'comm' | 'launch',
  { label: string; color: string; pill: string }
> = {
  compute: { label: '算力受限', color: '#be123c', pill: 'bg-rose-50 text-rose-800 border-rose-200' },
  hbm: { label: '显存带宽受限', color: '#0284c7', pill: 'bg-sky-50 text-sky-800 border-sky-200' },
  comm: { label: '通信受限', color: '#d97706', pill: 'bg-amber-50 text-amber-800 border-amber-200' },
  launch: { label: '启动/同步受限', color: '#475569', pill: 'bg-slate-100 text-slate-700 border-slate-200' },
};

function fmtNum(v: number | undefined | null, digits = 1): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

function fmtCycles(v: number | undefined | null): string {
  if (v == null || !Number.isFinite(v) || v <= 0) return '—';
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}

function shortCoName(pathOrName: string | undefined): string {
  if (!pathOrName) return '—';
  const parts = pathOrName.split('/');
  return parts[parts.length - 1] || pathOrName;
}

function hasDispatchCombineConflict(nodeName: string, candName: string): boolean {
  const n = nodeName.toLowerCase();
  const c = candName.toLowerCase();
  if (n.includes('dispatch') && c.includes('combine') && !c.includes('dispatch')) return true;
  if (n.includes('combine') && c.includes('dispatch') && !c.includes('combine')) return true;
  return false;
}

function matchStage4cForNode(
  node: PyTorchDagNode,
  rawOp: FrameworkBundleOpPreview | undefined,
  stage4c: MicroscopeStage4cItem[]
): MicroscopeStage4cItem | null {
  if (!stage4c.length) return null;
  const nLow = node.name.toLowerCase();
  const role = (rawOp?.co_role || node.refs.l2Role || '').toLowerCase();
  const co = shortCoName(node.refs.cfgCoFile).toLowerCase();
  return (
    stage4c.find((c) => (c.op || '').toLowerCase() === nLow) ??
    stage4c.find(
      (c) =>
        co !== '—' &&
        (c.htr_path || '').toLowerCase().includes(co.replace(/\.co$/, '')) &&
        !hasDispatchCombineConflict(nLow, `${c.op || ''} ${c.htr_path || ''}`)
    ) ??
    stage4c.find(
      (c) =>
        role &&
        (c.role || '').toLowerCase() === role &&
        !hasDispatchCombineConflict(nLow, `${c.op || ''} ${c.htr_path || ''}`)
    ) ??
    null
  );
}

function matchStage4bForNode(
  node: PyTorchDagNode,
  rawOp: FrameworkBundleOpPreview | undefined,
  stage4b: MicroscopeStage4bItem[]
): MicroscopeStage4bItem | null {
  if (!stage4b.length) return null;
  const nLow = node.name.toLowerCase();
  const role = (rawOp?.co_role || node.refs.l2Role || '').toLowerCase();
  const co = shortCoName(node.refs.cfgCoFile).toLowerCase();
  return (
    stage4b.find((b) => (b.op || '').toLowerCase() === nLow) ??
    stage4b.find(
      (b) =>
        co !== '—' &&
        shortCoName(b.co_file).toLowerCase() === co &&
        !hasDispatchCombineConflict(nLow, `${b.op || ''} ${b.co_file || ''}`)
    ) ??
    stage4b.find(
      (b) =>
        role &&
        (b.role || '').toLowerCase() === role &&
        !hasDispatchCombineConflict(nLow, `${b.op || ''} ${b.co_file || ''}`)
    ) ??
    null
  );
}

const SECTION_SHORT_LABEL: Record<LayerSectionKey, string> = {
  moe: 'MoE 层',
  dense: 'Dense 层',
  tail: '尾阶段',
  mtp: 'MTP 草稿层',
};

export const ModelOperatorGraphPanel: React.FC<ModelOperatorGraphPanelProps> = ({
  frameworkBundle,
  kernelLock,
  layerComputeProbe,
  layerIoProbe,
  microscopeReport,
  lockstepReport,
  lockstepOptions,
  selectedLockstepKey,
  onSelectLockstepKey,
  perRoleSource,
  isCycleRun,
}) => {
  const l2OpsAll = layerComputeProbe?.l2_summary?.operators ?? [];
  const activeLockstepOption = useMemo(() => {
    if (!lockstepOptions || lockstepOptions.length === 0) return null;
    return lockstepOptions.find((o) => o.key === selectedLockstepKey) ?? lockstepOptions[0];
  }, [lockstepOptions, selectedLockstepKey]);

  const activeLockstepReport = activeLockstepOption?.report ?? lockstepReport ?? null;
  const [internalPhase, setInternalPhase] = useState<'decode' | 'prefill'>('decode');
  const phase: 'decode' | 'prefill' = activeLockstepOption
    ? activeLockstepOption.phase
    : activeLockstepReport?.phase === 'prefill'
      ? 'prefill'
      : internalPhase;

  const hasPrefillOps = useMemo(
    () =>
      l2OpsAll.some((o) => o.phase === 'prefill') ||
      Boolean(frameworkBundle?.prefill_moe_layer_ops?.length || frameworkBundle?.prefill_dense_layer_ops?.length),
    [l2OpsAll, frameworkBundle]
  );

  const sections = useMemo(() => {
    const list: Array<{ key: LayerSectionKey; label: string; ops: FrameworkBundleOpPreview[] }> = [];
    const moeOps =
      phase === 'prefill' && frameworkBundle?.prefill_moe_layer_ops?.length
        ? frameworkBundle.prefill_moe_layer_ops
        : frameworkBundle?.moe_layer_ops;
    const denseOps =
      phase === 'prefill' && frameworkBundle?.prefill_dense_layer_ops?.length
        ? frameworkBundle.prefill_dense_layer_ops
        : frameworkBundle?.dense_layer_ops;

    if (moeOps?.length) {
      list.push({
        key: 'moe',
        label: `MoE 层 (${moeOps.length})`,
        ops: moeOps,
      });
    }
    if (denseOps?.length) {
      list.push({
        key: 'dense',
        label: `Dense 层 (${denseOps.length})`,
        ops: denseOps,
      });
    }
    if (frameworkBundle?.tail_ops?.length) {
      list.push({
        key: 'tail',
        label: `尾阶段 / LM Head (${frameworkBundle.tail_ops.length})`,
        ops: frameworkBundle.tail_ops,
      });
    }
    const lockstepHasMtp = Boolean(
      activeLockstepReport?.kernels?.some((k) => String(k.layer_kind || '').toLowerCase() === 'mtp')
    );
    const showMtpSection =
      Boolean(frameworkBundle?.mtp_draft_ops?.length) &&
      (phase !== 'prefill' || !activeLockstepReport || lockstepHasMtp);
    if (showMtpSection && frameworkBundle?.mtp_draft_ops?.length) {
      list.push({
        key: 'mtp',
        label: `MTP 草稿层 (${frameworkBundle.mtp_draft_ops.length})`,
        ops: frameworkBundle.mtp_draft_ops,
      });
    }
    // Fallback: synthesize sequential operator call chain from L2 probe operators if framework_bundle is unavailable
    if (list.length === 0 && l2OpsAll.length > 0) {
      const phaseOps = l2OpsAll.filter((o) => o.phase === phase);
      const src = phaseOps.length > 0 ? phaseOps : l2OpsAll;
      const synthOps: FrameworkBundleOpPreview[] = src.map((o, idx) => ({
        op_id: o.l3_op_id || `op_${idx}_${o.name}`,
        name: o.name,
        op_type: o.op_type,
        co_role: o.role,
        co_kernel: o.co_kernel,
        deps: idx > 0 ? [src[idx - 1].l3_op_id || `op_${idx - 1}_${src[idx - 1].name}`] : [],
        launch_geometry: o.launch_geometry,
      }));
      list.push({
        key: 'moe',
        label: `单层算子链 (${synthOps.length})`,
        ops: synthOps,
      });
    }
    return list;
  }, [frameworkBundle, l2OpsAll, phase, activeLockstepReport]);

  const [activeSection, setActiveSection] = useState<LayerSectionKey>('moe');
  useEffect(() => {
    if (sections.length > 0 && !sections.some((s) => s.key === activeSection)) {
      setActiveSection(sections[0].key);
    }
  }, [sections, activeSection]);

  const currentSection = sections.find((s) => s.key === activeSection) ?? sections[0] ?? null;
  const activeOps = currentSection?.ops ?? [];

  const hasL1 = Boolean(
    layerComputeProbe?.l1_summary ||
      microscopeReport?.points?.[0]?.stage_4c?.length ||
      activeLockstepReport?.kernels?.length
  );

  const kernelStoreMatches = layerComputeProbe?.l2_summary?.kernel_store_audit?.matches;
  const effectiveLockPhase: 'decode' | 'prefill' | 'tail' | 'mtp' =
    currentSection?.key === 'tail'
      ? 'tail'
      : currentSection?.key === 'mtp'
        ? 'mtp'
        : phase;
  const lockstepMatches = useMemo(() => {
    if (!currentSection) return new Map<number, LockstepDagNodeMatch>();
    return matchLockstepForDagOps(activeOps, activeLockstepReport, currentSection.key);
  }, [activeOps, activeLockstepReport, currentSection]);

  const streamEventGraph = useMemo(() => {
    const seg =
      frameworkBundle?.stream_event_graph ??
      (frameworkBundle?.framework_profile?.stream_event_graph as Record<string, unknown> | undefined) ??
      (frameworkBundle?.framework_features?.stream_event_graph as Record<string, unknown> | undefined) ??
      null;
    return seg && typeof seg === 'object' ? seg : null;
  }, [frameworkBundle]);

  const enrichedOps = useMemo(() => {
    const hints = new Map<number, MultiStreamOpHint>();
    lockstepMatches.forEach((m, idx) => {
      const pk = m.primaryKernel;
      if (pk) {
        hints.set(idx, {
          stream: pk.stream,
          waitEvents: pk.wait_events,
          recordEvents: pk.record_events,
          isFusedInto: m.isFusedInto,
        });
      }
    });
    return enrichOpsWithMultiStreamDag(activeOps, hints, streamEventGraph);
  }, [activeOps, lockstepMatches, streamEventGraph]);

  const dagLayout = useMemo(
    () =>
      computePyTorchDagLayout(
        enrichedOps,
        l2OpsAll,
        layerIoProbe,
        hasL1,
        effectiveLockPhase,
        kernelStoreMatches,
        kernelLock
      ),
    [enrichedOps, l2OpsAll, layerIoProbe, hasL1, effectiveLockPhase, kernelStoreMatches, kernelLock]
  );

  const hasAltStreamBranch = useMemo(
    () =>
      dagLayout.nodes.some((n) => {
        const s = (n.stream || '').toLowerCase();
        return Boolean(s) && s !== 'main' && s !== 'compute_main' && s !== 'default' && s !== 'comm';
      }),
    [dagLayout.nodes]
  );

  const lockstepSectionSummary = useMemo(() => {
    if (!currentSection) return null;
    return computeLockstepSectionSummary(activeLockstepReport, currentSection.key);
  }, [activeLockstepReport, currentSection]);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  useEffect(() => {
    if (!dagLayout.nodes.length) {
      setSelectedNodeId(null);
      return;
    }
    if (selectedNodeId && dagLayout.nodes.some((n) => n.id === selectedNodeId)) return;
    // Default select highest-latency operator (preferring lockstep-matched kernels as single source of truth)
    const hottest = [...dagLayout.nodes].sort((a, b) => {
      const aMatch = lockstepMatches.get(a.index);
      const bMatch = lockstepMatches.get(b.index);
      if (lockstepSectionSummary && Boolean(aMatch) !== Boolean(bMatch)) {
        return bMatch ? 1 : -1;
      }
      const aDur = aMatch ? aMatch.medianDurUs : lockstepSectionSummary ? -1 : a.refs.l2LatencyUs ?? 0;
      const bDur = bMatch ? bMatch.medianDurUs : lockstepSectionSummary ? -1 : b.refs.l2LatencyUs ?? 0;
      return bDur - aDur;
    })[0];
    setSelectedNodeId((hottest ?? dagLayout.nodes[0]).id);
  }, [dagLayout.nodes, selectedNodeId, lockstepMatches, lockstepSectionSummary]);

  if (!currentSection || dagLayout.nodes.length === 0) {
    return null;
  }

  const getNodeMetrics = (node: PyTorchDagNode) => {
    const lsMatch = lockstepMatches.get(node.index) ?? null;
    const isFused = Boolean(lsMatch?.isFusedInto);
    const isAbsorbedByCompactLockstep = Boolean(lockstepSectionSummary && !lsMatch);
    const durUs = lsMatch
      ? lsMatch.medianDurUs
      : isAbsorbedByCompactLockstep
        ? null
        : node.refs.l2LatencyUs ?? node.refs.ioMakespanUs ?? null;
    const maxDurUs = lsMatch ? lsMatch.maxDurUs : null;
    const cycles = lsMatch
      ? lsMatch.cycles
      : isAbsorbedByCompactLockstep
        ? null
        : node.refs.l1Cycles ?? null;
    const coFile =
      (lsMatch?.coSource && lsMatch.coSource !== 'synthetic' ? lsMatch.coSource : '') ||
      node.refs.cfgCoFile ||
      '';
    const cacheHitPct = lsMatch?.l2MallHitRatePct ?? null;
    return {
      lsMatch,
      isFused,
      isAbsorbedByCompactLockstep,
      durUs,
      maxDurUs,
      cycles,
      coFile,
      cacheHitPct,
    };
  };

  const effectiveBoundCoCount = dagLayout.nodes.reduce(
    (acc, n) => acc + (getNodeMetrics(n).coFile ? 1 : 0),
    0
  );

  const stage4bList = microscopeReport?.points?.[0]?.stage_4b ?? [];
  const stage4cList = microscopeReport?.points?.[0]?.stage_4c ?? [];
  const l1Summary = layerComputeProbe?.l1_summary ?? null;
  const phaseBreakdown =
    phase === 'prefill'
      ? layerComputeProbe?.l2_summary?.prefill
      : layerComputeProbe?.l2_summary?.decode;
  const phaseStalls = phase === 'prefill' ? l1Summary?.prefill_stalls : l1Summary?.decode_stalls;

  const selectedNode =
    dagLayout.nodes.find((n) => n.id === selectedNodeId) ?? dagLayout.nodes[0];
  const selectedRawOp = activeOps[selectedNode.index];
  const selectedMetrics = getNodeMetrics(selectedNode);
  const selectedLsMatch = selectedMetrics.lsMatch;
  const selectedLockstepKernel = selectedLsMatch?.primaryKernel ?? null;
  const selectedS4c = matchStage4cForNode(selectedNode, selectedRawOp, stage4cList);
  const selectedS4b = matchStage4bForNode(selectedNode, selectedRawOp, stage4bList);

  const roleKey = selectedRawOp?.co_role || selectedNode.refs.l2Role || '';
  const boundAssetInfo = roleKey && perRoleSource ? perRoleSource[roleKey] : undefined;
  const effectiveCoFile =
    selectedMetrics.coFile ||
    selectedS4b?.co_file ||
    boundAssetInfo?.file ||
    '';

  const effectiveCycles = selectedLsMatch
    ? selectedLsMatch.cycles
    : selectedMetrics.isAbsorbedByCompactLockstep
      ? null
      : selectedS4c?.baseline?.cycles ??
        selectedS4b?.l1_metrics?.cycles ??
        selectedNode.refs.l1Cycles;
  const effectiveIpc = selectedS4c?.baseline?.ipc ?? selectedS4b?.l1_metrics?.ipc;
  const effectiveStalls = selectedS4c?.baseline?.stalls ?? selectedS4b?.l1_metrics?.stalls ?? null;
  const effectiveBottleneck = selectedNode.refs.l2Bottleneck;

  const telemetrySourceLabel = lockstepSectionSummary
    ? `多卡跨层锁步 (${activeLockstepOption ? activeLockstepOption.label : `${phase} · ${activeLockstepReport?.batch_tokens ?? ''} tok`})`
    : l1Summary?.telemetry_source === 'heterosim_cpu' || isCycleRun
      ? 'heterosim_cpu 周期级精仿'
      : '解析 Roofline + MemIO';

  const maxLockstepSkewUs = activeLockstepReport?.kernels?.reduce(
    (mx, k) => Math.max(mx, Number(k.arrival_skew_us || 0)),
    0
  ) ?? 0;

  return (
    <section
      data-testid="model-operator-graph-panel"
      className="bg-white border border-slate-200 rounded-lg overflow-hidden"
    >
      {/* Header & Controls */}
      <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
            <GitBranch className="w-4 h-4 text-rose-700" />
            模型算子调用图与 L2 / L1 执行详情
          </h3>
          <p className="text-xs text-slate-500 mt-0.5 font-mono">
            {frameworkBundle?.framework?.toUpperCase() || 'LLM'} ·{' '}
            {frameworkBundle?.parallel || '—'} ·{' '}
            {dagLayout.totalOps} 个算子 · {effectiveBoundCoCount} 个锁定 .co ·{' '}
            {kernelLock?.golden_verification?.present
              ? `Golden ${kernelLock.golden_verification.passed}/${kernelLock.golden_verification.checked} · `
              : ''}
            {telemetrySourceLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Layer section tabs */}
          {sections.length > 1 && (
            <div className="inline-flex p-0.5 bg-slate-100 rounded-md">
              {sections.map((sec) => (
                <button
                  key={sec.key}
                  type="button"
                  onClick={() => setActiveSection(sec.key)}
                  className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap transition-colors ${
                    currentSection.key === sec.key
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {sec.label}
                </button>
              ))}
            </div>
          )}

          {/* Synchronized Lockstep Bucket Switcher (Decode + Prefill) or Fallback Phase Switch */}
          {lockstepOptions && lockstepOptions.length > 1 && onSelectLockstepKey ? (
            <div
              role="group"
              aria-label="锁步阶段与负载桶切换"
              className="inline-flex flex-wrap items-center p-0.5 bg-slate-100 border border-slate-200 rounded-md"
            >
              {lockstepOptions.map((opt) => {
                const active = opt.key === activeLockstepOption?.key;
                return (
                  <button
                    key={opt.key}
                    type="button"
                    onClick={() => onSelectLockstepKey(opt.key)}
                    className={`px-2.5 py-1 text-xs font-mono rounded whitespace-nowrap transition-colors ${
                      active
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          ) : (
            hasPrefillOps && (
              <div className="inline-flex p-0.5 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setInternalPhase('decode')}
                  className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap transition-colors ${
                    phase === 'decode'
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Decode 阶段
                </button>
                <button
                  type="button"
                  onClick={() => setInternalPhase('prefill')}
                  className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap transition-colors ${
                    phase === 'prefill'
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Prefill 阶段
                </button>
              </div>
            )
          )}
        </div>
      </div>

      {/* Critical warning when --allow-unlocked dev switch was used with unresolved ops */}
      {kernelLock?.allow_unlocked && (kernelLock.summary?.unresolved_ops?.length ?? 0) > 0 && (
        <div className="px-4 py-2 bg-rose-50 border-b border-rose-200 text-xs text-rose-800 flex items-center justify-between gap-2">
          <span className="font-medium">
            警告：当前运行开启了开发开关 --allow-unlocked，存在 {kernelLock.summary.unresolved_ops.length} 个未锁定真实 .co 算子（严禁用于正式评测）
          </span>
          <span className="font-mono text-[11px] truncate max-w-[320px]">
            {kernelLock.summary.unresolved_ops.slice(0, 4).join(', ')}
          </span>
        </div>
      )}

      {/* Compact L2 + L1 Layer Summary Strip (aligned to active Lockstep bucket when present) */}
      {(lockstepSectionSummary || phaseBreakdown || l1Summary) && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-slate-200 border-b border-slate-200 text-xs">
          <div className="bg-slate-50/70 px-4 py-2.5">
            <div className="text-[11px] text-slate-500">
              {SECTION_SHORT_LABEL[currentSection.key]}总耗时 (
              {activeLockstepOption ? activeLockstepOption.label : phase === 'decode' ? 'Decode' : 'Prefill'})
            </div>
            <div className="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
              {lockstepSectionSummary
                ? `${fmtNum(lockstepSectionSummary.sumMedianUs, 1)} μs`
                : phaseBreakdown
                  ? `${fmtNum(phaseBreakdown.per_layer_us.total, 1)} μs`
                  : '—'}
            </div>
            <div className="text-[10px] text-slate-500 font-mono mt-0.5">
              {lockstepSectionSummary
                ? `${lockstepSectionSummary.kernelCount} kernels · ${lockstepSectionSummary.dominantCategory === 'comm' ? '通信' : '计算'} ${fmtNum(lockstepSectionSummary.dominantCategoryPct, 1)}% · Max ${fmtNum(lockstepSectionSummary.sumMaxUs, 1)} μs`
                : layerComputeProbe?.l2_summary?.dominant_decode_bottleneck
                  ? `主瓶颈: ${layerComputeProbe.l2_summary.dominant_decode_bottleneck} (${fmtNum(layerComputeProbe.l2_summary.dominant_decode_bottleneck_pct, 1)}%)`
                  : `捕获 ${dagLayout.capturedCount} / 通信 ${dagLayout.commCount}`}
            </div>
          </div>
          <div className="bg-slate-50/70 px-4 py-2.5">
            <div className="text-[11px] text-slate-500">
              {l1Summary ? 'L1 算力 / HBM 均值利用率' : '单层计算 / 通信耗时拆分'}
            </div>
            <div className="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
              {l1Summary
                ? `${fmtNum(phase === 'decode' ? l1Summary.avg_decode_compute_util_pct : l1Summary.avg_prefill_compute_util_pct, 1)}% / ${fmtNum(phase === 'decode' ? l1Summary.avg_decode_hbm_util_pct : l1Summary.avg_prefill_hbm_util_pct, 1)}%`
                : lockstepSectionSummary
                  ? `${fmtNum(lockstepSectionSummary.computeMedianUs, 1)} μs / ${fmtNum(lockstepSectionSummary.commMedianUs, 1)} μs`
                  : '—'}
            </div>
            <div className="text-[10px] text-slate-500 font-mono mt-0.5">
              {l1Summary
                ? `峰值 ${fmtNum(l1Summary.peak_achieved_tflops, 0)} TFLOPS · ${fmtNum(l1Summary.peak_achieved_hbm_gbs, 0)} GB/s`
                : lockstepSectionSummary
                  ? `累计周期 ${fmtCycles(lockstepSectionSummary.totalCycles)} · 锁步单一真相源`
                  : '—'}
            </div>
          </div>
          <div className="bg-slate-50/70 px-4 py-2.5">
            <div className="text-[11px] text-slate-500">
              {lockstepSectionSummary?.weightedCacheHitPct != null
                ? '跨算子 L2/MALL 缓存命中'
                : 'L1 缓存命中 (L2 / MALL)'}
            </div>
            <div className="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
              {lockstepSectionSummary?.weightedCacheHitPct != null
                ? `${fmtNum(lockstepSectionSummary.weightedCacheHitPct, 1)}%`
                : l1Summary
                  ? `${fmtNum(l1Summary.avg_l2_hit_pct, 1)}% / ${fmtNum(l1Summary.avg_mall_hit_pct, 1)}%`
                  : '—'}
            </div>
            <div className="text-[10px] text-slate-500 font-mono mt-0.5">
              {lockstepSectionSummary
                ? `真实 .co 发射 ${lockstepSectionSummary.realCoCount} / ${lockstepSectionSummary.kernelCount}`
                : l1Summary
                  ? `活跃 Wave/CU: ${fmtNum(l1Summary.avg_active_waves_per_cu, 1)} / ${l1Summary.max_waves_per_cu}`
                  : '—'}
            </div>
          </div>
          <div className="bg-slate-50/70 px-4 py-2.5">
            <div className="text-[11px] text-slate-500">
              {phaseStalls ? '阶段 L1 停顿分布' : '多卡跨层锁步窗口'}
            </div>
            <div className="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
              {phaseStalls
                ? `算力 ${fmtNum(phaseStalls.compute_pipe_pct, 0)}% · 显存 ${fmtNum(phaseStalls.hbm_memory_pct, 0)}%`
                : activeLockstepReport
                  ? `${activeLockstepReport.num_gpus}G · 整窗口 ${fmtNum(activeLockstepReport.total_us, 1)} μs`
                  : '—'}
            </div>
            <div className="text-[10px] text-slate-500 font-mono mt-0.5">
              {phaseStalls
                ? `通信 ${fmtNum(phaseStalls.fabric_comm_pct, 0)}% · 启动 ${fmtNum(phaseStalls.launch_sync_pct, 0)}%`
                : activeLockstepReport
                  ? `最大到达偏斜 ${fmtNum(maxLockstepSkewUs, 2)} μs · 与下方甘特图同源`
                  : '点击下方算子查看 L2/L1 明细'}
            </div>
          </div>
        </div>
      )}

      {/* Interactive SVG Operator Call Graph */}
      <div className="p-4 bg-slate-50/60 border-b border-slate-200 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
          <div className="flex flex-wrap items-center gap-3">
            {(['gemm', 'attn', 'moe', 'comm', 'glue'] as const).map((cat) => (
              <span key={cat} className="inline-flex items-center gap-1.5">
                <span
                  className="w-2.5 h-2.5 rounded-xs shrink-0"
                  style={{ backgroundColor: CATEGORY_STYLE[cat].accent }}
                />
                <span>{CATEGORY_STYLE[cat].label}</span>
              </span>
            ))}
            {hasAltStreamBranch && (
              <span className="inline-flex items-center gap-1.5 text-indigo-700 font-mono">
                <span className="w-3 h-0.5 border-t-2 border-dashed border-indigo-500" />
                alt_shared 并行流
                {activeLockstepReport?.concurrent_overlap_us != null &&
                activeLockstepReport.concurrent_overlap_us > 0.1
                  ? ` (掩盖 ${fmtNum(activeLockstepReport.concurrent_overlap_us, 1)} μs)`
                  : ''}
              </span>
            )}
            <span className="inline-flex items-center gap-1 text-emerald-700 font-mono">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              已绑定 .co
            </span>
          </div>
          <span className="text-slate-500">点击任意算子节点查看 L2 算子层与 L1 微架构层执行情况</span>
        </div>

        <div className="overflow-x-auto bg-white border border-slate-200 rounded-md p-2">
          <svg
            viewBox={`0 0 ${dagLayout.width} ${dagLayout.height}`}
            width={dagLayout.width}
            height={dagLayout.height}
            className="block max-w-none"
            role="img"
            aria-label="模型算子调用有向无环图"
          >
            <defs>
              <marker
                id="op-dag-arrow"
                viewBox="0 0 10 10"
                refX="8.5"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94a3b8" />
              </marker>
              <marker
                id="op-dag-arrow-comm"
                viewBox="0 0 10 10"
                refX="8.5"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#d97706" />
              </marker>
              <marker
                id="op-dag-arrow-alt"
                viewBox="0 0 10 10"
                refX="8.5"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#6366f1" />
              </marker>
            </defs>

            {/* Edges */}
            {dagLayout.edges.map((edge, idx) => (
              <path
                key={`${edge.fromId}-${edge.toId}-${idx}`}
                d={edge.path}
                fill="none"
                stroke={
                  edge.isAltStreamEdge
                    ? '#6366f1'
                    : edge.isCommEdge
                      ? '#d97706'
                      : '#cbd5e1'
                }
                strokeWidth={edge.isCommEdge || edge.isAltStreamEdge ? 1.8 : 1.5}
                strokeDasharray={edge.isParallelFork ? '4 3' : undefined}
                markerEnd={
                  edge.isAltStreamEdge
                    ? 'url(#op-dag-arrow-alt)'
                    : edge.isCommEdge
                      ? 'url(#op-dag-arrow-comm)'
                      : 'url(#op-dag-arrow)'
                }
              />
            ))}

            {/* Nodes */}
            {dagLayout.nodes.map((node) => {
              const style = CATEGORY_STYLE[node.category];
              const isSelected = node.id === selectedNode.id;
              const m = getNodeMetrics(node);
              const latText = m.isFused
                ? '已融合'
                : m.isAbsorbedByCompactLockstep
                  ? '宏核合并'
                  : m.durUs != null
                    ? `${fmtNum(m.durUs, 1)} μs`
                    : '—';
              const cycText = m.isFused ? '0' : fmtCycles(m.cycles);
              const bn = node.refs.l2Bottleneck ? BOTTLENECK_META[node.refs.l2Bottleneck] : null;
              const hasCo = Boolean(m.coFile);
              const subLineText = m.isFused
                ? `融合于 ${m.lsMatch?.isFusedInto ?? 'stage1'}`
                : m.isAbsorbedByCompactLockstep
                  ? '由锁步代表核合并建模'
                  : m.lsMatch
                    ? node.category === 'comm'
                      ? `偏斜 ${fmtNum(m.lsMatch.arrivalSkewUs, 1)} μs · 等 ${fmtNum(m.lsMatch.stallEventUsAvg, 1)} μs`
                      : m.cacheHitPct != null
                        ? `缓存命中 ${fmtNum(m.cacheHitPct, 0)}%${m.lsMatch.kernels.length > 1 ? ` · ${m.lsMatch.kernels.length}核` : ''}`
                        : m.lsMatch.kernels.length > 1
                          ? `${m.lsMatch.kernels.length} 子核聚合`
                          : style.label
                    : bn
                      ? `${bn.label}${
                          node.refs.l2ComputeUtilPct != null
                            ? ` · 算力${Math.round(node.refs.l2ComputeUtilPct)}%`
                            : ''
                        }`
                      : node.category === 'comm' && node.refs.ioEffBwGbs
                        ? `带宽 ${fmtNum(node.refs.ioEffBwGbs, 0)} GB/s`
                        : node.shapeSummary.slice(0, 26) || style.label;

              return (
                <g
                  key={node.id}
                  transform={`translate(${node.x}, ${node.y})`}
                  onClick={() => setSelectedNodeId(node.id)}
                  className="cursor-pointer"
                  role="button"
                  tabIndex={0}
                  aria-label={`算子 ${node.name}`}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setSelectedNodeId(node.id);
                    }
                  }}
                >
                  <rect
                    width={node.width}
                    height={node.height}
                    rx={7}
                    fill={isSelected ? '#fff1f2' : '#ffffff'}
                    stroke={isSelected ? '#be123c' : '#cbd5e1'}
                    strokeWidth={isSelected ? 2 : 1.2}
                  />
                  {/* Left category accent stripe */}
                  <rect
                    x={0}
                    y={0}
                    width={4.5}
                    height={node.height}
                    rx={2}
                    fill={style.accent}
                  />
                  {/* Bound .co indicator dot */}
                  {hasCo && (
                    <circle
                      cx={node.width - 10}
                      cy={12}
                      r={3.5}
                      fill="#10b981"
                    />
                  )}
                  {/* Non-main stream badge (`alt_shared` / `comm`) */}
                  {node.stream &&
                    node.stream !== 'main' &&
                    node.stream !== 'compute_main' &&
                    node.stream !== 'default' && (
                      <g transform={`translate(${node.width - (hasCo ? 70 : 58)}, 4)`}>
                        <rect
                          width={52}
                          height={13}
                          rx={3}
                          fill={node.stream === 'comm' ? '#fef3c7' : '#e0e7ff'}
                          stroke={node.stream === 'comm' ? '#f59e0b' : '#6366f1'}
                          strokeWidth={0.7}
                        />
                        <text
                          x={26}
                          y={9.5}
                          textAnchor="middle"
                          fontSize={7.8}
                          fontWeight={600}
                          fill={node.stream === 'comm' ? '#92400e' : '#3730a3'}
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {node.stream.length > 10 ? `${node.stream.slice(0, 9)}…` : node.stream}
                        </text>
                      </g>
                    )}
                  {/* Operator name */}
                  <text
                    x={11}
                    y={17}
                    fontSize={11}
                    fontWeight={600}
                    fill="#0f172a"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {(() => {
                      const maxChars =
                        node.stream &&
                        node.stream !== 'main' &&
                        node.stream !== 'compute_main' &&
                        node.stream !== 'default'
                          ? 13
                          : 20;
                      return node.name.length > maxChars
                        ? `${node.name.slice(0, maxChars - 1)}…`
                        : node.name;
                    })()}
                  </text>
                  {/* Latency & cycles (single source of truth from active Lockstep report when matched) */}
                  <text
                    x={11}
                    y={33}
                    fontSize={10}
                    fill={m.isAbsorbedByCompactLockstep ? '#94a3b8' : '#334155'}
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {m.lsMatch
                      ? `${latText} · ${cycText} cyc`
                      : m.isAbsorbedByCompactLockstep
                        ? latText
                        : `L2 ${latText} · L1 ${cycText}`}
                  </text>
                  {/* Lockstep telemetry / Bottleneck summary */}
                  <text
                    x={11}
                    y={46}
                    fontSize={9.5}
                    fill={m.lsMatch ? (node.category === 'comm' ? '#d97706' : '#475569') : bn ? bn.color : '#64748b'}
                    fontFamily="Plus Jakarta Sans, sans-serif"
                  >
                    {subLineText}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Selected Operator L2 & L1 Execution Inspector */}
      <div className="p-4 border-b border-slate-200 bg-white space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`px-2 py-0.5 text-[11px] font-semibold rounded ${CATEGORY_STYLE[selectedNode.category].badgeBg} ${CATEGORY_STYLE[selectedNode.category].badgeText}`}
            >
              {CATEGORY_STYLE[selectedNode.category].label}
            </span>
            <h4 className="text-sm font-mono font-bold text-slate-900">{selectedNode.name}</h4>
            <span className="text-xs font-mono text-slate-500">
              ({selectedNode.opType} · {selectedNode.parallelScope} · {selectedNode.stream})
            </span>
          </div>
          {effectiveBottleneck && (
            <span
              className={`px-2 py-0.5 text-[11px] font-medium rounded border ${BOTTLENECK_META[effectiveBottleneck].pill}`}
            >
              {BOTTLENECK_META[effectiveBottleneck].label}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* L2 Operator Execution Card */}
          <div className="border border-slate-200 rounded-md p-3.5 bg-slate-50/40 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-slate-700" />
                L2 算子层执行情况
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                角色: {roleKey || '—'}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs font-mono tabular-nums">
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">
                  {selectedLsMatch ? '锁步执行耗时 (中位 / 最大)' : '单次执行耗时'}
                </div>
                <div className="text-sm font-bold text-slate-900 mt-0.5">
                  {selectedMetrics.isFused
                    ? `0.00 μs (已融合)`
                    : selectedLsMatch
                      ? `${fmtNum(selectedLsMatch.medianDurUs, 2)} / ${fmtNum(selectedLsMatch.maxDurUs, 2)} μs`
                      : selectedMetrics.durUs != null
                        ? `${fmtNum(selectedMetrics.durUs, 2)} μs`
                        : '—'}
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">实测算力 / HBM 带宽</div>
                <div className="text-sm font-bold text-slate-900 mt-0.5">
                  {selectedNode.refs.l2Tflops != null
                    ? `${fmtNum(selectedNode.refs.l2Tflops, 1)} TF`
                    : '—'}{' '}
                  /{' '}
                  {selectedNode.refs.l2HbmGbs != null
                    ? `${fmtNum(selectedNode.refs.l2HbmGbs, 0)} GB/s`
                    : '—'}
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">计算量 / 访存量</div>
                <div className="text-xs font-semibold text-slate-800 mt-0.5">
                  {fmtNum(selectedNode.refs.l2FlopsGflop, 2)} GFLOP ·{' '}
                  {fmtNum(selectedNode.refs.l2HbmBytesMb, 2)} MB
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">算术强度 (AI)</div>
                <div className="text-xs font-semibold text-slate-800 mt-0.5">
                  {selectedNode.refs.l2ArithmeticIntensity != null
                    ? `${fmtNum(selectedNode.refs.l2ArithmeticIntensity, 1)} FLOP/B`
                    : '—'}
                </div>
              </div>
            </div>

            <div className="space-y-1.5 text-[11px] text-slate-700">
              <div className="flex items-start justify-between gap-2">
                <span className="text-slate-500 shrink-0">锁定 .co 二进制</span>
                <span
                  className={`font-mono text-right truncate max-w-[300px] ${
                    effectiveCoFile ? 'text-emerald-800 font-medium' : 'text-amber-700'
                  }`}
                  title={effectiveCoFile || '未锁定 .co（使用解析/合成回退）'}
                >
                  {effectiveCoFile ? shortCoName(effectiveCoFile) : '未锁定 .co（回退模型）'}
                </span>
              </div>
              {selectedNode.refs.lockResolution && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">锁定状态 / 规则来源</span>
                  <span className="font-mono text-slate-800 truncate max-w-[300px]">
                    [{selectedNode.refs.lockResolution}] {selectedNode.refs.lockRuleSource || 'kernel_lock'}
                  </span>
                </div>
              )}
              {selectedNode.refs.l2CoSymbol && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">设备内核符号</span>
                  <span className="font-mono text-slate-700 truncate max-w-[300px]" title={selectedNode.refs.l2CoSymbol}>
                    {selectedNode.refs.l2CoSymbol}
                  </span>
                </div>
              )}
              {selectedNode.refs.lockedKernels && selectedNode.refs.lockedKernels.length > 1 && (
                <div className="pt-1 border-t border-slate-200/70 space-y-1">
                  <div className="text-[10px] text-slate-500">
                    有序内核序列 ({selectedNode.refs.lockedKernels.length} 步)
                  </div>
                  {selectedNode.refs.lockedKernels.map((step) => (
                    <div key={`${step.order}_${step.stage}`} className="flex items-center justify-between gap-2 font-mono text-[10px]">
                      <span className="text-slate-500">
                        {step.order + 1}. [{step.stage}]
                      </span>
                      <span className="text-emerald-800 truncate max-w-[260px]" title={step.co_file}>
                        {shortCoName(step.co_file)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
              {!selectedNode.refs.lockResolution && (selectedNode.refs.l2CoSource || boundAssetInfo?.source) && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">资产来源</span>
                  <span className="font-mono text-slate-800">
                    {selectedNode.refs.l2CoSource || boundAssetInfo?.source}
                  </span>
                </div>
              )}
              {selectedNode.launchGeometry && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Launch 几何</span>
                  <span className="font-mono text-slate-800">
                    Grid [{selectedNode.launchGeometry.grid.join('×')}] · Block [
                    {selectedNode.launchGeometry.block.join('×')}] ·{' '}
                    {selectedNode.launchGeometry.waves_per_block} waves/blk
                  </span>
                </div>
              )}
              {selectedNode.category === 'comm' && (
                <div className="flex items-center justify-between gap-2 pt-1 border-t border-slate-200/80">
                  <span className="text-amber-800 flex items-center gap-1">
                    <Network className="w-3 h-3" />
                    集合通信指标
                  </span>
                  <span className="font-mono text-amber-900">
                    {selectedNode.refs.ioCollective || selectedNode.opType} ·{' '}
                    {selectedLsMatch
                      ? `中位 ${fmtNum(selectedLsMatch.medianDurUs, 2)} μs · 最大 ${fmtNum(selectedLsMatch.maxDurUs, 2)} μs · 等待 ${fmtNum(selectedLsMatch.stallEventUsAvg, 2)} μs`
                      : `${fmtNum(selectedNode.refs.ioMakespanUs, 1)} μs · ${fmtNum(selectedNode.refs.ioEffBwGbs, 0)} GB/s`}
                  </span>
                </div>
              )}
            </div>
          </div>

          {/* L1 Microarch Execution Card */}
          <div className="border border-slate-200 rounded-md p-3.5 bg-slate-50/40 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-rose-700" />
                L1 微架构层执行情况
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                {selectedLsMatch
                  ? `多卡跨层锁步 (${activeLockstepOption?.shortLabel || phase})`
                  : selectedS4c
                    ? `微架构停顿剖析 (${selectedS4c.fidelity})`
                    : telemetrySourceLabel}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">执行周期</div>
                <div className="text-sm font-bold text-slate-900 mt-0.5">
                  {selectedMetrics.isFused ? '0' : fmtCycles(effectiveCycles)}
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">
                  {effectiveIpc != null ? 'L1 IPC' : '活跃 Wave/CU'}
                </div>
                <div className="text-sm font-bold text-slate-900 mt-0.5">
                  {effectiveIpc != null
                    ? fmtNum(effectiveIpc, 2)
                    : fmtNum(selectedNode.refs.l1WavesPerCu, 1)}
                </div>
              </div>
              <div className="bg-white border border-slate-200 rounded p-2">
                <div className="text-[10px] font-sans text-slate-500">L2 / MALL 命中</div>
                <div className="text-xs font-bold text-slate-900 mt-1">
                  {selectedLsMatch?.l2MallHitRatePct != null
                    ? `${fmtNum(selectedLsMatch.l2MallHitRatePct, 1)}%`
                    : selectedNode.refs.l1L2HitPct != null
                      ? `${fmtNum(selectedNode.refs.l1L2HitPct, 0)}% / ${fmtNum(selectedNode.refs.l1MallHitPct, 0)}%`
                      : selectedLockstepKernel?.l2_mall_hit_rate_pct != null
                        ? `${fmtNum(selectedLockstepKernel.l2_mall_hit_rate_pct, 1)}%`
                        : '—'}
                </div>
              </div>
            </div>

            {/* Compute / HBM Utilization Bars */}
            <div className="space-y-1.5 text-[11px]">
              <div className="space-y-0.5">
                <div className="flex justify-between font-mono text-slate-600">
                  <span className="font-sans">CU 算力利用率</span>
                  <span>{fmtNum(selectedNode.refs.l2ComputeUtilPct, 1)}%</span>
                </div>
                <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-rose-600 rounded-full"
                    style={{
                      width: `${Math.min(100, Math.max(0, selectedNode.refs.l2ComputeUtilPct ?? 0))}%`,
                    }}
                  />
                </div>
              </div>
              <div className="space-y-0.5">
                <div className="flex justify-between font-mono text-slate-600">
                  <span className="font-sans">HBM 带宽利用率</span>
                  <span>{fmtNum(selectedNode.refs.l2HbmUtilPct, 1)}%</span>
                </div>
                <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-sky-600 rounded-full"
                    style={{
                      width: `${Math.min(100, Math.max(0, selectedNode.refs.l2HbmUtilPct ?? 0))}%`,
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Per-operator Lockstep Cross-GPU Telemetry or L1 Stall Breakdown */}
            {selectedLsMatch && (
              <div className="pt-1 border-t border-slate-200/80 space-y-1 text-[11px] font-mono text-slate-600">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>
                    {selectedLsMatch.isFusedInto
                      ? `已融合至 ${selectedLsMatch.isFusedInto}`
                      : `对应锁步核: ${selectedLsMatch.kernels.map((k) => `#${k.index} ${k.name}`).slice(0, 3).join(' + ')}${selectedLsMatch.kernels.length > 3 ? ` 等 ${selectedLsMatch.kernels.length} 核` : ''}`}
                  </span>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>中位 / 最大: {fmtNum(selectedLsMatch.medianDurUs, 2)} / {fmtNum(selectedLsMatch.maxDurUs, 2)} μs</span>
                  <span>到达偏斜: {fmtNum(selectedLsMatch.arrivalSkewUs, 2)} μs</span>
                  <span>同步等待: {fmtNum(selectedLsMatch.stallEventUsAvg, 2)} μs</span>
                </div>
              </div>
            )}
            {effectiveStalls && Object.keys(effectiveStalls).length > 0 ? (
              <div className="pt-1 border-t border-slate-200/80 space-y-1">
                <div className="text-[11px] font-medium text-slate-600 flex items-center gap-1">
                  <Activity className="w-3 h-3" />
                  L1 流水线停顿占比
                </div>
                <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                  {Object.entries(effectiveStalls)
                    .filter(([, v]) => Number(v) > 0)
                    .sort((a, b) => Number(b[1]) - Number(a[1]))
                    .slice(0, 6)
                    .map(([k, v]) => (
                      <span
                        key={k}
                        className="px-1.5 py-0.5 bg-white border border-slate-200 rounded text-slate-700"
                      >
                        {k}: {fmtNum(Number(v), 1)}%
                      </span>
                    ))}
                </div>
              </div>
            ) : !selectedLsMatch ? (
              <div className="pt-1 border-t border-slate-200/80 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-500">
                <span>活跃 Wave/CU: {fmtNum(selectedNode.refs.l1WavesPerCu, 1)}</span>
                <span>捕获模式: {selectedNode.graphCapture}</span>
                {selectedNode.overlapGroup && <span>重叠组: {selectedNode.overlapGroup}</span>}
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {/* Compact Per-Operator L2/L1 Execution Table */}
      <div className="overflow-x-auto max-h-64 overflow-y-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500">
            <tr>
              <th className="py-2 px-3 font-medium">算子名称</th>
              <th className="py-2 px-2 font-medium">类别</th>
              <th className="py-2 px-2 font-medium">锁定 .co</th>
              <th className="py-2 px-2 font-medium text-right">
                {lockstepSectionSummary ? '锁步耗时 (μs)' : 'L2 耗时 (μs)'}
              </th>
              <th className="py-2 px-2 font-medium text-right">L1 周期</th>
              <th className="py-2 px-2 font-medium text-right">算力%</th>
              <th className="py-2 px-2 font-medium text-right">HBM%</th>
              <th className="py-2 px-2 font-medium text-right">L2/MALL 命中</th>
              <th className="py-2 px-2 font-medium text-right">Wave/CU</th>
              <th className="py-2 px-3 font-medium text-right">瓶颈</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
            {dagLayout.nodes.map((node) => {
              const isSelected = node.id === selectedNode.id;
              const style = CATEGORY_STYLE[node.category];
              const bn = node.refs.l2Bottleneck ? BOTTLENECK_META[node.refs.l2Bottleneck] : null;
              const m = getNodeMetrics(node);
              return (
                <tr
                  key={node.id}
                  onClick={() => setSelectedNodeId(node.id)}
                  className={`cursor-pointer transition-colors ${
                    isSelected ? 'bg-rose-50/70' : 'hover:bg-slate-50'
                  }`}
                >
                  <td className="py-1.5 px-3 font-semibold text-slate-900 whitespace-nowrap">
                    {node.name}
                  </td>
                  <td className="py-1.5 px-2 font-sans whitespace-nowrap">
                    <span className={`px-1.5 py-0.5 text-[10px] rounded ${style.badgeBg} ${style.badgeText}`}>
                      {style.label}
                    </span>
                  </td>
                  <td
                    className="py-1.5 px-2 text-slate-600 truncate max-w-[180px]"
                    title={m.coFile || '—'}
                  >
                    {m.coFile ? shortCoName(m.coFile) : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right text-slate-900 whitespace-nowrap">
                    {m.isFused
                      ? '已融合 (0.00)'
                      : m.isAbsorbedByCompactLockstep
                        ? '宏核合并'
                        : m.durUs != null
                          ? fmtNum(m.durUs, 2)
                          : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right text-slate-700 whitespace-nowrap">
                    {m.isFused ? '0' : m.isAbsorbedByCompactLockstep ? '—' : fmtCycles(m.cycles)}
                  </td>
                  <td className="py-1.5 px-2 text-right whitespace-nowrap">
                    {node.refs.l2ComputeUtilPct != null ? `${fmtNum(node.refs.l2ComputeUtilPct, 0)}%` : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right whitespace-nowrap">
                    {node.refs.l2HbmUtilPct != null ? `${fmtNum(node.refs.l2HbmUtilPct, 0)}%` : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right whitespace-nowrap">
                    {m.cacheHitPct != null
                      ? `${fmtNum(m.cacheHitPct, 1)}%`
                      : node.refs.l1L2HitPct != null
                        ? `${fmtNum(node.refs.l1L2HitPct, 0)}%/${fmtNum(node.refs.l1MallHitPct, 0)}%`
                        : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right whitespace-nowrap">
                    {fmtNum(node.refs.l1WavesPerCu, 1)}
                  </td>
                  <td className="py-1.5 px-3 text-right font-sans whitespace-nowrap">
                    {bn ? (
                      <span className={`px-1.5 py-0.5 text-[10px] rounded border ${bn.pill}`}>
                        {bn.label}
                      </span>
                    ) : (
                      '—'
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
};
