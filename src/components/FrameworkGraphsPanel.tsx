import React, { useMemo, useState } from 'react';
import {
  Activity,
  ArrowDown,
  Box,
  Cpu,
  GitBranch,
  Network,
  Workflow,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  FrameworkBundleOpPreview,
  FrameworkBundlePreview,
  LayerComputeProbeResult,
  LayerIoProbeResult,
} from '../types';
import {
  buildCudaHipGraphDiagram,
  buildModelArchitectureDiagram,
  computePyTorchDagLayout,
  type FineGrainedRef,
  type PyTorchDagNode,
} from '../utils/frameworkGraphLayout';
import { formatCompactCount, formatGridBlockSummary } from '../utils/tableSort';

export type FrameworkGraphTab = 'model' | 'pytorch' | 'cudagraph';

interface FrameworkGraphsPanelProps {
  bundle: FrameworkBundlePreview;
  computeProbe?: LayerComputeProbeResult | null;
  ioProbe?: LayerIoProbeResult | null;
  onOpenCfg?: (coFile: string, opLabel?: string) => void;
  onNavigateLayer?: (layer: 'l2' | 'l1' | 'l4', focusOp?: string) => void;
  defaultTab?: FrameworkGraphTab;
}

function FineGrainedRefIcons({
  refs,
  opLabel,
  onOpenCfg,
  onNavigateLayer,
  compact = false,
}: {
  refs: FineGrainedRef;
  opLabel: string;
  onOpenCfg?: (coFile: string, opLabel?: string) => void;
  onNavigateLayer?: (layer: 'l2' | 'l1' | 'l4', focusOp?: string) => void;
  compact?: boolean;
}) {
  const hasAny = Boolean(
    refs.l2LatencyUs !== undefined || refs.cfgCoFile || refs.ioMakespanUs !== undefined || refs.hasL1Telemetry
  );
  if (!hasAny) return null;

  const btnBase = compact
    ? 'inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] font-mono rounded border transition-colors'
    : 'inline-flex items-center gap-1 px-1.5 py-0.5 text-[11px] font-mono rounded border transition-colors';

  return (
    <div className="flex flex-wrap items-center gap-1" onClick={(e) => e.stopPropagation()}>
      {refs.l2LatencyUs !== undefined && (
        <button
          type="button"
          onClick={() => onNavigateLayer?.('l2', refs.l2OpName)}
          title={`L2 Operator: ${refs.l2OpName} (${refs.l2LatencyUs.toFixed(1)} µs, ${refs.l2Bottleneck ?? 'n/a'} bound) — click to view L2`}
          className={`${btnBase} bg-blue-50 border-blue-200 text-blue-700 hover:bg-blue-100`}
        >
          <Cpu className="w-2.5 h-2.5 shrink-0" />
          <span>L2 {refs.l2LatencyUs.toFixed(1)}µs</span>
        </button>
      )}
      {refs.cfgCoFile && onOpenCfg && (
        <button
          type="button"
          onClick={() => onOpenCfg(refs.cfgCoFile!, opLabel)}
          title={`Inspect L2/L1 ISA Control Flow Graph (.co): ${refs.cfgCoFile}`}
          className={`${btnBase} bg-indigo-50 border-indigo-200 text-indigo-700 hover:bg-indigo-100`}
        >
          <GitBranch className="w-2.5 h-2.5 shrink-0" />
          <span>CFG</span>
        </button>
      )}
      {refs.ioMakespanUs !== undefined && (
        <button
          type="button"
          onClick={() => onNavigateLayer?.('l2', refs.ioCollective)}
          title={`L2-IO Collective: ${refs.ioCollective} (${refs.ioMakespanUs.toFixed(1)} µs · ${refs.ioEffBwGbs?.toFixed(1) ?? '—'} GB/s) — click to view IO`}
          className={`${btnBase} bg-amber-50 border-amber-200 text-amber-800 hover:bg-amber-100`}
        >
          <Network className="w-2.5 h-2.5 shrink-0" />
          <span>IO {refs.ioMakespanUs.toFixed(0)}µs</span>
        </button>
      )}
      {refs.hasL1Telemetry && onNavigateLayer && (
        <button
          type="button"
          onClick={() => onNavigateLayer('l1', refs.l2OpName)}
          title={
            refs.l1Cycles
              ? `L1 Microarch: ${refs.l1Cycles.toLocaleString()} cycles, ${refs.l1WavesPerCu ?? '—'} waves/CU — click to view L1`
              : 'View L1 Microarch telemetry'
          }
          className={`${btnBase} bg-emerald-50 border-emerald-200 text-emerald-700 hover:bg-emerald-100`}
        >
          <Activity className="w-2.5 h-2.5 shrink-0" />
          <span>L1</span>
        </button>
      )}
    </div>
  );
}

const NODE_STYLE_MAP: Record<
  PyTorchDagNode['category'],
  { border: string; bg: string; tagBg: string; tagText: string; stroke: string }
> = {
  gemm: {
    border: 'border-blue-200',
    bg: 'bg-white',
    tagBg: 'bg-blue-50',
    tagText: 'text-blue-700',
    stroke: '#93c5fd',
  },
  attn: {
    border: 'border-indigo-300',
    bg: 'bg-indigo-50/30',
    tagBg: 'bg-indigo-100',
    tagText: 'text-indigo-800',
    stroke: '#818cf8',
  },
  moe: {
    border: 'border-violet-300',
    bg: 'bg-violet-50/30',
    tagBg: 'bg-violet-100',
    tagText: 'text-violet-800',
    stroke: '#a78bfa',
  },
  comm: {
    border: 'border-amber-300',
    bg: 'bg-amber-50/40',
    tagBg: 'bg-amber-100',
    tagText: 'text-amber-800',
    stroke: '#f59e0b',
  },
  glue: {
    border: 'border-slate-200',
    bg: 'bg-slate-50/70',
    tagBg: 'bg-slate-200/70',
    tagText: 'text-slate-700',
    stroke: '#cbd5e1',
  },
  other: {
    border: 'border-slate-200',
    bg: 'bg-white',
    tagBg: 'bg-slate-100',
    tagText: 'text-slate-700',
    stroke: '#cbd5e1',
  },
};

export const FrameworkGraphsPanel: React.FC<FrameworkGraphsPanelProps> = ({
  bundle,
  computeProbe,
  ioProbe,
  onOpenCfg,
  onNavigateLayer,
  defaultTab = 'model',
}) => {
  const [activeTab, setActiveTab] = useState<FrameworkGraphTab>(defaultTab);
  const hasMoe = (bundle.moe_layer_ops?.length ?? 0) > 0;
  const hasDense = (bundle.dense_layer_ops?.length ?? 0) > 0;
  const hasTail = (bundle.tail_ops?.length ?? 0) > 0;
  const hasMtp = (bundle.mtp_draft_ops?.length ?? 0) > 0;

  const [graphScope, setGraphScope] = useState<'moe' | 'dense' | 'tail' | 'mtp'>(
    hasMoe ? 'moe' : 'dense'
  );
  const [zoom, setZoom] = useState(1.0);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  const l2Ops = computeProbe?.l2_summary?.operators ?? [];
  const hasL1 = Boolean(computeProbe?.l1_summary);

  const activeOps: FrameworkBundleOpPreview[] = useMemo(() => {
    if (graphScope === 'moe' && hasMoe) return bundle.moe_layer_ops;
    if (graphScope === 'dense' && hasDense) return bundle.dense_layer_ops;
    if (graphScope === 'tail' && hasTail) return bundle.tail_ops ?? [];
    if (graphScope === 'mtp' && hasMtp) return bundle.mtp_draft_ops ?? [];
    return hasMoe ? bundle.moe_layer_ops : bundle.dense_layer_ops;
  }, [bundle, graphScope, hasMoe, hasDense, hasTail, hasMtp]);

  const primaryOps = useMemo(
    () => (hasMoe ? bundle.moe_layer_ops : bundle.dense_layer_ops),
    [bundle, hasMoe]
  );

  const modelDiagram = useMemo(
    () =>
      buildModelArchitectureDiagram(
        bundle.model_spec,
        bundle.hbm_budget,
        bundle.framework_features ?? bundle.framework_profile,
        bundle.parallel,
        primaryOps,
        l2Ops,
        ioProbe,
        hasL1
      ),
    [bundle, primaryOps, l2Ops, ioProbe, hasL1]
  );

  const dagLayout = useMemo(
    () => computePyTorchDagLayout(activeOps, l2Ops, ioProbe, hasL1),
    [activeOps, l2Ops, ioProbe, hasL1]
  );

  const cudaGraphDiagram = useMemo(
    () =>
      buildCudaHipGraphDiagram(
        activeOps,
        bundle.framework,
        bundle.framework_features ?? bundle.framework_profile,
        l2Ops,
        ioProbe,
        hasL1
      ),
    [activeOps, bundle.framework, bundle.framework_features, bundle.framework_profile, l2Ops, ioProbe, hasL1]
  );

  const selectedNode = useMemo(
    () => dagLayout.nodes.find((n) => n.id === selectedNodeId) ?? dagLayout.nodes[0] ?? null,
    [dagLayout.nodes, selectedNodeId]
  );

  return (
    <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
      {/* Top Bar: Graph Mode Switcher + Legend */}
      <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded border border-slate-200 bg-white p-0.5" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'model'}
              onClick={() => setActiveTab('model')}
              className={`px-2.5 py-1 text-xs font-medium rounded flex items-center gap-1.5 transition-colors ${
                activeTab === 'model'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
              }`}
            >
              <Box className="w-3.5 h-3.5" />
              Model Architecture
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'pytorch'}
              onClick={() => setActiveTab('pytorch')}
              className={`px-2.5 py-1 text-xs font-medium rounded flex items-center gap-1.5 transition-colors ${
                activeTab === 'pytorch'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
              }`}
            >
              <Workflow className="w-3.5 h-3.5" />
              PyTorch Compute Graph
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'cudagraph'}
              onClick={() => setActiveTab('cudagraph')}
              className={`px-2.5 py-1 text-xs font-medium rounded flex items-center gap-1.5 transition-colors ${
                activeTab === 'cudagraph'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
              }`}
            >
              <Zap className="w-3.5 h-3.5" />
              CUDA / HIP Graph
            </button>
          </div>
        </div>

        {/* Fine-Grained Cross-Link Legend */}
        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
          <span className="font-medium text-slate-600">Cross-Links:</span>
          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-blue-50 border border-blue-200 text-blue-700 font-mono text-[10px]">
            <Cpu className="w-2.5 h-2.5" /> L2 Op
          </span>
          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-indigo-50 border border-indigo-200 text-indigo-700 font-mono text-[10px]">
            <GitBranch className="w-2.5 h-2.5" /> ISA CFG
          </span>
          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-50 border border-amber-200 text-amber-800 font-mono text-[10px]">
            <Network className="w-2.5 h-2.5" /> L2-IO
          </span>
          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 font-mono text-[10px]">
            <Activity className="w-2.5 h-2.5" /> L1 Microarch
          </span>
        </div>
      </div>

      {/* ================================================================ */}
      {/* TAB 1: MODEL ARCHITECTURE DIAGRAM                                */}
      {/* ================================================================ */}
      {activeTab === 'model' && (
        <div className="p-4 space-y-4">
          {/* Model Spec Header Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Model</div>
              <div className="text-xs font-semibold text-slate-900 truncate mt-0.5" title={modelDiagram.modelName}>
                {modelDiagram.modelName}
              </div>
              <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                {modelDiagram.totalParamsB > 0 ? `${modelDiagram.totalParamsB}B params` : `${modelDiagram.totalLayers}L`}
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Layer Stack</div>
              <div className="text-xs font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
                {modelDiagram.totalLayers} Layers
              </div>
              <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                {modelDiagram.denseLayers} Dense + {modelDiagram.moeLayers} MoE
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Hidden / Vocab</div>
              <div className="text-xs font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
                H={modelDiagram.hiddenSize.toLocaleString()}
              </div>
              <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                V={modelDiagram.vocabSize.toLocaleString()}
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Attention</div>
              <div className="text-xs font-mono font-semibold text-indigo-700 mt-0.5">
                {modelDiagram.attnType}
              </div>
              <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                W:{modelDiagram.precision} · KV:{modelDiagram.kvDtype}
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Sharding</div>
              <div className="text-xs font-mono font-semibold text-slate-900 mt-0.5 uppercase">
                {modelDiagram.parallel}
              </div>
              <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                {bundle.framework} · {bundle.gfx_arch}
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Per-GPU HBM</div>
              <div className="text-xs font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
                {modelDiagram.weightsPerGpuGb.toFixed(1)} GB W
              </div>
              <div className="text-[10px] font-mono text-emerald-700 mt-0.5 tabular-nums">
                {modelDiagram.kvPoolPerGpuGb.toFixed(1)} GB KV Pool
              </div>
            </div>
          </div>

          {/* Architectural Pipeline Flow */}
          <div className="space-y-2">
            {modelDiagram.stages.map((stage, idx) => {
              const headerBorder =
                stage.accent === 'violet'
                  ? 'border-violet-200 bg-violet-50/50'
                  : stage.accent === 'blue'
                    ? 'border-blue-200 bg-blue-50/50'
                    : stage.accent === 'emerald'
                      ? 'border-emerald-200 bg-emerald-50/50'
                      : 'border-slate-200 bg-slate-50';
              const badgeCls =
                stage.accent === 'violet'
                  ? 'bg-violet-100 text-violet-800 border-violet-200'
                  : stage.accent === 'blue'
                    ? 'bg-blue-100 text-blue-800 border-blue-200'
                    : stage.accent === 'emerald'
                      ? 'bg-emerald-100 text-emerald-800 border-emerald-200'
                      : 'bg-slate-200/80 text-slate-700 border-slate-300';

              return (
                <React.Fragment key={stage.id}>
                  <div className="border border-slate-200 rounded-md overflow-hidden">
                    <div className={`px-3.5 py-2 border-b flex flex-wrap items-center justify-between gap-2 ${headerBorder}`}>
                      <div className="flex items-center gap-2">
                        <span className={`px-1.5 py-0.5 text-[10px] font-mono font-semibold rounded border ${badgeCls}`}>
                          {stage.badge}
                        </span>
                        <span className="text-xs font-semibold text-slate-900">{stage.title}</span>
                      </div>
                      <span className="text-[11px] font-mono text-slate-600">{stage.summary}</span>
                    </div>
                    <div
                      className={`p-3 grid gap-2.5 ${
                        stage.subBlocks.length >= 4
                          ? 'grid-cols-1 md:grid-cols-2 xl:grid-cols-4'
                          : stage.subBlocks.length === 3
                            ? 'grid-cols-1 md:grid-cols-3'
                            : stage.subBlocks.length === 2
                              ? 'grid-cols-1 md:grid-cols-2'
                              : 'grid-cols-1'
                      }`}
                    >
                      {stage.subBlocks.map((blk) => (
                        <div
                          key={blk.id}
                          className="p-2.5 rounded border border-slate-200 bg-white flex flex-col justify-between gap-2 hover:border-slate-300 transition-colors"
                        >
                          <div>
                            <div className="text-xs font-semibold text-slate-900">{blk.title}</div>
                            <div className="text-[11px] text-slate-600 mt-0.5">{blk.subtitle}</div>
                            <div className="text-[10px] font-mono text-slate-500 mt-1 bg-slate-50 px-1.5 py-0.5 rounded border border-slate-100 inline-block">
                              {blk.dims}
                            </div>
                          </div>
                          <FineGrainedRefIcons
                            refs={blk.refs}
                            opLabel={blk.title}
                            onOpenCfg={onOpenCfg}
                            onNavigateLayer={onNavigateLayer}
                            compact
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                  {idx < modelDiagram.stages.length - 1 && (
                    <div className="flex justify-center">
                      <div className="flex items-center gap-1 text-slate-400">
                        <ArrowDown className="w-4 h-4" />
                        <span className="text-[10px] font-mono">
                          residual stream [M, {modelDiagram.hiddenSize}]
                        </span>
                      </div>
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </div>
      )}

      {/* ================================================================ */}
      {/* TAB 2: PYTORCH COMPUTE GRAPH (INTERACTIVE SVG DAG)               */}
      {/* ================================================================ */}
      {activeTab === 'pytorch' && (
        <div className="p-4 space-y-3">
          {/* Controls Strip */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {hasMoe && (
                <button
                  type="button"
                  onClick={() => {
                    setGraphScope('moe');
                    setSelectedNodeId(null);
                  }}
                  className={`px-2.5 py-1 text-xs rounded border font-medium transition-colors ${
                    graphScope === 'moe'
                      ? 'bg-violet-50 border-violet-300 text-violet-900'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  MoE Layer ({bundle.moe_layer_ops.length} ops)
                </button>
              )}
              {hasDense && (
                <button
                  type="button"
                  onClick={() => {
                    setGraphScope('dense');
                    setSelectedNodeId(null);
                  }}
                  className={`px-2.5 py-1 text-xs rounded border font-medium transition-colors ${
                    graphScope === 'dense'
                      ? 'bg-blue-50 border-blue-300 text-blue-900'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Dense Layer ({bundle.dense_layer_ops.length} ops)
                </button>
              )}
              {hasTail && (
                <button
                  type="button"
                  onClick={() => {
                    setGraphScope('tail');
                    setSelectedNodeId(null);
                  }}
                  className={`px-2.5 py-1 text-xs rounded border font-medium transition-colors ${
                    graphScope === 'tail'
                      ? 'bg-emerald-50 border-emerald-300 text-emerald-900'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  LM Head / Tail ({bundle.tail_ops?.length ?? 0} ops)
                </button>
              )}
              {hasMtp && (
                <button
                  type="button"
                  onClick={() => {
                    setGraphScope('mtp');
                    setSelectedNodeId(null);
                  }}
                  className={`px-2.5 py-1 text-xs rounded border font-medium transition-colors ${
                    graphScope === 'mtp'
                      ? 'bg-amber-50 border-amber-300 text-amber-900'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  MTP Draft ({bundle.mtp_draft_ops?.length ?? 0} ops)
                </button>
              )}
            </div>

            <div className="flex items-center gap-2">
              <span className="text-[11px] font-mono text-slate-500">
                {dagLayout.totalOps} ops · {dagLayout.edges.length} edges · {dagLayout.cfgBoundCount} CFG-bound
              </span>
              <div className="inline-flex items-center border border-slate-200 rounded bg-white">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))}
                  className="p-1 text-slate-600 hover:text-slate-900 hover:bg-slate-50"
                  title="Zoom out"
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setZoom(1.0)}
                  className="px-1.5 py-0.5 text-[11px] font-mono text-slate-700 border-x border-slate-200 hover:bg-slate-50"
                >
                  {Math.round(zoom * 100)}%
                </button>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(1.4, Number((z + 0.15).toFixed(2))))}
                  className="p-1 text-slate-600 hover:text-slate-900 hover:bg-slate-50"
                  title="Zoom in"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Scrollable Interactive DAG Canvas */}
          <div className="border border-slate-200 rounded bg-slate-50/60 overflow-x-auto">
            <div
              style={{
                width: Math.round(dagLayout.width * zoom),
                height: Math.round(dagLayout.height * zoom),
              }}
              className="relative"
            >
              <svg
                width={dagLayout.width}
                height={dagLayout.height}
                viewBox={`0 0 ${dagLayout.width} ${dagLayout.height}`}
                style={{ transform: `scale(${zoom})`, transformOrigin: 'top left' }}
                className="block"
              >
                <defs>
                  <marker
                    id="dag-arrow"
                    viewBox="0 0 10 10"
                    refX="9"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8" />
                  </marker>
                  <marker
                    id="dag-arrow-amber"
                    viewBox="0 0 10 10"
                    refX="9"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706" />
                  </marker>
                </defs>

                {/* Edges */}
                {dagLayout.edges.map((e, i) => (
                  <path
                    key={`${e.fromId}-${e.toId}-${i}`}
                    d={e.path}
                    fill="none"
                    stroke={e.isCommEdge ? '#d97706' : e.isParallelFork ? '#6366f1' : '#94a3b8'}
                    strokeWidth={e.isParallelFork || e.isCommEdge ? 1.8 : 1.5}
                    strokeDasharray={e.isParallelFork ? '5 3' : undefined}
                    markerEnd={e.isCommEdge ? 'url(#dag-arrow-amber)' : 'url(#dag-arrow)'}
                  />
                ))}

                {/* Nodes rendered via foreignObject for crisp typography + interactive cross-ref buttons */}
                {dagLayout.nodes.map((node) => {
                  const st = NODE_STYLE_MAP[node.category];
                  const isSelected = selectedNode?.id === node.id;
                  return (
                    <foreignObject
                      key={node.id}
                      x={node.x}
                      y={node.y}
                      width={node.width}
                      height={node.height}
                    >
                      <div
                        role="button"
                        tabIndex={0}
                        onClick={() => setSelectedNodeId(node.id)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedNodeId(node.id);
                          }
                        }}
                        className={`w-full h-full rounded border px-2 py-1.5 flex flex-col justify-between cursor-pointer transition-all ${
                          st.bg
                        } ${
                          isSelected
                            ? 'border-blue-600 ring-2 ring-blue-200 shadow-sm'
                            : `${st.border} hover:border-slate-400`
                        }`}
                      >
                        {/* Row 1: Op Name & Type */}
                        <div className="flex items-center justify-between gap-1 min-w-0">
                          <span
                            className="text-[11px] font-semibold text-slate-900 truncate font-mono"
                            title={node.name}
                          >
                            {node.index + 1}. {node.name}
                          </span>
                          <span
                            className={`px-1 py-0.2 text-[9px] font-mono uppercase rounded shrink-0 ${st.tagBg} ${st.tagText}`}
                          >
                            {node.opType}
                          </span>
                        </div>

                        {/* Row 2: Launch Geometry (L3) & Shape */}
                        <div className="text-[10px] font-mono text-slate-600 truncate leading-tight">
                          {node.launchGeometry ? (
                            <span title={`L3 Launch Geometry (${node.launchGeometry.source})`}>
                              {formatGridBlockSummary(node.launchGeometry)} ·{' '}
                              {formatCompactCount(node.launchGeometry.total_threads)}T
                            </span>
                          ) : (
                            <span>{node.shapeSummary || node.parallelScope}</span>
                          )}
                        </div>

                        {/* Row 3: Fine-Grained Cross-Reference Icons */}
                        <div className="flex items-center justify-between gap-1 overflow-hidden">
                          <FineGrainedRefIcons
                            refs={node.refs}
                            opLabel={node.name}
                            onOpenCfg={onOpenCfg}
                            onNavigateLayer={onNavigateLayer}
                            compact
                          />
                        </div>
                      </div>
                    </foreignObject>
                  );
                })}
              </svg>
            </div>
          </div>

          {/* Selected Operator Detail Strip */}
          {selectedNode && (
            <div className="p-3 rounded border border-slate-200 bg-slate-50/70 flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1 min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-mono font-semibold text-slate-900">{selectedNode.name}</span>
                  <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-slate-200/80 text-slate-700">
                    {selectedNode.opType}
                  </span>
                  <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-white border border-slate-200 text-slate-600">
                    capture: {selectedNode.graphCapture}
                  </span>
                  <span className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-white border border-slate-200 text-slate-600">
                    stream: {selectedNode.stream}
                  </span>
                </div>
                {selectedNode.shapeSummary && (
                  <div className="text-[11px] font-mono text-slate-600">Params: {selectedNode.shapeSummary}</div>
                )}
                {selectedNode.launchGeometry && (
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-slate-700">
                    <span>
                      Grid: [{selectedNode.launchGeometry.grid.join(', ')}] ({selectedNode.launchGeometry.total_blocks}{' '}
                      blocks)
                    </span>
                    <span>
                      Block: [{selectedNode.launchGeometry.block.join(', ')}] (
                      {selectedNode.launchGeometry.threads_per_block} threads /{' '}
                      {selectedNode.launchGeometry.waves_per_block} waves)
                    </span>
                    <span>Total Threads: {selectedNode.launchGeometry.total_threads.toLocaleString()}</span>
                    <span className="text-blue-700 font-semibold">
                      Source: {selectedNode.launchGeometry.source}
                    </span>
                  </div>
                )}
              </div>
              <div className="shrink-0">
                <FineGrainedRefIcons
                  refs={selectedNode.refs}
                  opLabel={selectedNode.name}
                  onOpenCfg={onOpenCfg}
                  onNavigateLayer={onNavigateLayer}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {/* ================================================================ */}
      {/* TAB 3: CUDA / HIP GRAPH CAPTURE TOPOLOGY                         */}
      {/* ================================================================ */}
      {activeTab === 'cudagraph' && (
        <div className="p-4 space-y-4">
          {/* Capture Summary KPIs */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-2.5">
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Framework / Mode</div>
              <div className="text-xs font-mono font-semibold text-slate-900 mt-0.5">
                {cudaGraphDiagram.framework} · {cudaGraphDiagram.hipGraphMode}
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Captured vs Eager</div>
              <div className="text-xs font-mono font-semibold text-emerald-700 mt-0.5 tabular-nums">
                {cudaGraphDiagram.capturedOpCount} captured / {cudaGraphDiagram.eagerOpCount} eager
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Graph Pieces / Breaks</div>
              <div className="text-xs font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
                {cudaGraphDiagram.piecesPerLayer} pieces/L · {cudaGraphDiagram.graphBreakCount} splits
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Async Overlap</div>
              <div className="text-xs font-mono font-semibold text-violet-700 mt-0.5">
                {cudaGraphDiagram.tboEnabled
                  ? 'SGLang TBO (SDMA)'
                  : cudaGraphDiagram.dboEnabled
                    ? 'vLLM DBO Dual-Batch'
                    : 'Serial Stream'}
              </div>
            </div>
            <div className="p-2.5 rounded border border-slate-200 bg-slate-50/70">
              <div className="text-[10px] uppercase tracking-wider text-slate-500 font-semibold">Capture BS Buckets</div>
              <div className="text-[11px] font-mono text-slate-700 mt-0.5 truncate">
                [{cudaGraphDiagram.captureBuckets.join(', ')}]
              </div>
            </div>
          </div>

          {/* Scope selector */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              {hasMoe && (
                <button
                  type="button"
                  onClick={() => setGraphScope('moe')}
                  className={`px-2.5 py-1 text-xs rounded border font-medium ${
                    graphScope === 'moe'
                      ? 'bg-violet-50 border-violet-300 text-violet-900'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  MoE Layer Capture
                </button>
              )}
              {hasDense && (
                <button
                  type="button"
                  onClick={() => setGraphScope('dense')}
                  className={`px-2.5 py-1 text-xs rounded border font-medium ${
                    graphScope === 'dense'
                      ? 'bg-blue-50 border-blue-300 text-blue-900'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Dense Layer Capture
                </button>
              )}
            </div>
            <span className="text-[11px] text-slate-500">
              {cudaGraphDiagram.graphBreakCount > 0
                ? 'Piecewise capture splits at Attention ops for dynamic paged-KV dispatch.'
                : 'Full decode layer captured in a single CUDA/HIP Graph replay boundary.'}
            </span>
          </div>

          {/* Visual Capture Segments */}
          <div className="space-y-3">
            {cudaGraphDiagram.segments.map((seg) => {
              const isCaptured = seg.kind === 'captured';
              const isSplit = seg.kind === 'eager_split';
              const isSdma = seg.kind === 'sdma_overlap';
              const frameCls = isCaptured
                ? 'border-emerald-300 bg-emerald-50/20'
                : isSplit
                  ? 'border-amber-300 border-dashed bg-amber-50/30'
                  : isSdma
                    ? 'border-violet-300 bg-violet-50/25'
                    : 'border-slate-300 border-dashed bg-slate-50/50';
              const badgeCls = isCaptured
                ? 'bg-emerald-100 text-emerald-800 border-emerald-200'
                : isSplit
                  ? 'bg-amber-100 text-amber-800 border-amber-200'
                  : isSdma
                    ? 'bg-violet-100 text-violet-800 border-violet-200'
                    : 'bg-slate-200 text-slate-700 border-slate-300';

              return (
                <div key={seg.id} className={`rounded-md border p-3 ${frameCls}`}>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                    <div className="flex items-center gap-2">
                      <span className={`px-1.5 py-0.5 text-[10px] font-mono font-semibold rounded border ${badgeCls}`}>
                        {isCaptured
                          ? 'GRAPH REPLAY'
                          : isSplit
                            ? 'EAGER GRAPH BREAK'
                            : isSdma
                              ? 'ASYNC SDMA STREAM'
                              : 'EAGER HOST LAUNCH'}
                      </span>
                      <span className="text-xs font-semibold text-slate-900">{seg.title}</span>
                      <span className="text-[11px] font-mono text-slate-500">
                        stream: {seg.stream}
                      </span>
                    </div>
                    <div className="flex items-center gap-3 text-[11px] font-mono text-slate-600 tabular-nums">
                      <span>{seg.ops.length} kernels</span>
                      {seg.cfgBoundCount > 0 && (
                        <span className="text-indigo-700">{seg.cfgBoundCount} .co CFG</span>
                      )}
                      {seg.estLatencyUs > 0 && (
                        <span className="font-semibold text-slate-800">~{seg.estLatencyUs.toFixed(1)} µs</span>
                      )}
                    </div>
                  </div>

                  {/* Kernels inside this segment */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-2">
                    {seg.ops.map((op) => (
                      <div
                        key={op.id}
                        className="p-2 rounded border border-slate-200 bg-white flex flex-col justify-between gap-1.5"
                      >
                        <div>
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-[11px] font-mono font-semibold text-slate-900 truncate" title={op.name}>
                              {op.index + 1}. {op.name}
                            </span>
                            <span className="text-[9px] font-mono uppercase px-1 py-0.5 rounded bg-slate-100 text-slate-600 shrink-0">
                              {op.opType}
                            </span>
                          </div>
                          {op.launchGeometry && (
                            <div className="text-[10px] font-mono text-slate-500 mt-0.5 truncate">
                              {formatGridBlockSummary(op.launchGeometry)} ·{' '}
                              {formatCompactCount(op.launchGeometry.total_threads)}T
                            </div>
                          )}
                        </div>
                        <FineGrainedRefIcons
                          refs={op.refs}
                          opLabel={op.name}
                          onOpenCfg={onOpenCfg}
                          onNavigateLayer={onNavigateLayer}
                          compact
                        />
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
