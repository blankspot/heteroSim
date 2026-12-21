import React, { useMemo, useState } from 'react';
import {
  Activity,
  Box,
  Cpu,
  GitBranch,
  Network,
  Workflow,
  X,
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
  buildCudaHipSvgLayout,
  buildModelArchSvgGraph,
  buildModelArchitectureDiagram,
  computePyTorchDagLayout,
  type FineGrainedRef,
  type ModelArchSubBlock,
  type ModelArchSvgNode,
  type PyTorchDagNode,
} from '../utils/frameworkGraphLayout';
import { formatCompactCount, formatGridBlockSummary } from '../utils/tableSort';
import { useI18n } from '../i18n/I18nContext';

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
}: {
  refs: FineGrainedRef;
  opLabel: string;
  onOpenCfg?: (coFile: string, opLabel?: string) => void;
  onNavigateLayer?: (layer: 'l2' | 'l1' | 'l4', focusOp?: string) => void;
}) {
  const hasAny = Boolean(
    refs.l2LatencyUs !== undefined || refs.cfgCoFile || refs.ioMakespanUs !== undefined || refs.hasL1Telemetry
  );
  if (!hasAny) return null;

  const btnBase =
    'inline-flex items-center gap-1 px-2 py-1 text-[11px] font-mono rounded border transition-colors';

  return (
    <div className="flex flex-wrap items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
      {refs.l2LatencyUs !== undefined && (
        <button
          type="button"
          onClick={() => onNavigateLayer?.('l2', refs.l2OpName)}
          title={`L2 Operator: ${refs.l2OpName} (${refs.l2LatencyUs.toFixed(1)} µs, ${refs.l2Bottleneck ?? 'n/a'} bound)`}
          className={`${btnBase} bg-blue-50 border-blue-200 text-blue-700 hover:bg-blue-100`}
        >
          <Cpu className="w-3 h-3 shrink-0" />
          <span>L2 {refs.l2LatencyUs.toFixed(1)}µs</span>
        </button>
      )}
      {refs.cfgCoFile && onOpenCfg && (
        <button
          type="button"
          onClick={() => onOpenCfg(refs.cfgCoFile!, opLabel)}
          title={`Inspect ISA CFG (.co): ${refs.cfgCoFile}`}
          className={`${btnBase} bg-indigo-50 border-indigo-200 text-indigo-700 hover:bg-indigo-100`}
        >
          <GitBranch className="w-3 h-3 shrink-0" />
          <span>ISA CFG</span>
        </button>
      )}
      {refs.ioMakespanUs !== undefined && (
        <button
          type="button"
          onClick={() => onNavigateLayer?.('l2', refs.ioCollective)}
          title={`L2-IO Collective: ${refs.ioCollective} (${refs.ioMakespanUs.toFixed(1)} µs · ${refs.ioEffBwGbs?.toFixed(1) ?? '—'} GB/s)`}
          className={`${btnBase} bg-amber-50 border-amber-200 text-amber-800 hover:bg-amber-100`}
        >
          <Network className="w-3 h-3 shrink-0" />
          <span>IO {refs.ioMakespanUs.toFixed(0)}µs</span>
        </button>
      )}
      {refs.hasL1Telemetry && onNavigateLayer && (
        <button
          type="button"
          onClick={() => onNavigateLayer('l1', refs.l2OpName)}
          title={
            refs.l1Cycles
              ? `L1 Microarch: ${refs.l1Cycles.toLocaleString()} cycles, ${refs.l1WavesPerCu ?? '—'} waves/CU`
              : 'View L1 Microarch telemetry'
          }
          className={`${btnBase} bg-emerald-50 border-emerald-200 text-emerald-700 hover:bg-emerald-100`}
        >
          <Activity className="w-3 h-3 shrink-0" />
          <span>L1</span>
        </button>
      )}
    </div>
  );
}

const ARCH_CATEGORY_SVG: Record<
  ModelArchSubBlock['category'],
  { fill: string; stroke: string; text: string; sub: string }
> = {
  norm: { fill: '#f8fafc', stroke: '#94a3b8', text: '#0f172a', sub: '#64748b' },
  ffn: { fill: '#eff6ff', stroke: '#60a5fa', text: '#1e3a8a', sub: '#3b82f6' },
  attn: { fill: '#eef2ff', stroke: '#818cf8', text: '#312e81', sub: '#4f46e5' },
  comm: { fill: '#fffbeb', stroke: '#f59e0b', text: '#78350f', sub: '#b45309' },
  moe: { fill: '#f5f3ff', stroke: '#a78bfa', text: '#4c1d95', sub: '#6d28d9' },
  head: { fill: '#ecfdf5', stroke: '#34d399', text: '#064e3b', sub: '#047857' },
};

const DAG_CATEGORY_SVG: Record<
  PyTorchDagNode['category'],
  { fill: string; stroke: string; text: string; sub: string; tag: string }
> = {
  gemm: { fill: '#ffffff', stroke: '#93c5fd', text: '#0f172a', sub: '#3b82f6', tag: 'GEMM' },
  attn: { fill: '#eef2ff', stroke: '#818cf8', text: '#1e1b4b', sub: '#4f46e5', tag: 'ATTN' },
  moe: { fill: '#f5f3ff', stroke: '#a78bfa', text: '#2e1065', sub: '#6d28d9', tag: 'MoE' },
  comm: { fill: '#fffbeb', stroke: '#f59e0b', text: '#78350f', sub: '#b45309', tag: 'COMM' },
  glue: { fill: '#f8fafc', stroke: '#cbd5e1', text: '#334155', sub: '#64748b', tag: 'GLUE' },
  other: { fill: '#ffffff', stroke: '#cbd5e1', text: '#0f172a', sub: '#64748b', tag: 'OP' },
};

function truncateSvgText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars - 1)}…`;
}

function localizedArchLabel(node: ModelArchSvgNode, isZh: boolean): string {
  if (!isZh) return node.shortLabel;
  const id = node.block.id;
  if (id === 'embed_lookup') return '词嵌入 + RMSNorm';
  if (id === 'dense_proj' || id === 'moe_proj') return 'QKV / O 线性投影';
  if (id === 'arch_attn') return node.block.title.includes('MLA') ? 'MLA 潜变量注意力' : 'GQA 分组注意力';
  if (id === 'dense_ffn') return '稠密 SwiGLU MLP';
  if (id === 'moe_comm') return '路由 + EP 跨卡通信';
  if (id === 'moe_ffn') return '融合 MoE 专家计算';
  if (id === 'lm_head') return 'LM Head + 采样';
  if (id === 'mtp_head') return 'MTP 投机草稿验证';
  return node.shortLabel;
}

export const FrameworkGraphsPanel: React.FC<FrameworkGraphsPanelProps> = ({
  bundle,
  computeProbe,
  ioProbe,
  onOpenCfg,
  onNavigateLayer,
  defaultTab = 'model',
}) => {
  const { isZh } = useI18n();
  const [activeTab, setActiveTab] = useState<FrameworkGraphTab>(defaultTab);
  const hasMoe = (bundle.moe_layer_ops?.length ?? 0) > 0;
  const hasDense = (bundle.dense_layer_ops?.length ?? 0) > 0;
  const hasTail = (bundle.tail_ops?.length ?? 0) > 0;
  const hasMtp = (bundle.mtp_draft_ops?.length ?? 0) > 0;

  const [graphScope, setGraphScope] = useState<'moe' | 'dense' | 'tail' | 'mtp'>(
    hasMoe ? 'moe' : 'dense'
  );
  const [zoom, setZoom] = useState(1.0);
  // Click-to-inspect: nothing expanded by default so the canvas stays clean
  const [selectedArchNodeId, setSelectedArchNodeId] = useState<string | null>(null);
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

  const modelSvg = useMemo(() => buildModelArchSvgGraph(modelDiagram), [modelDiagram]);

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

  const cudaSvg = useMemo(() => buildCudaHipSvgLayout(cudaGraphDiagram), [cudaGraphDiagram]);

  const selectedArchNode = useMemo(
    () => (selectedArchNodeId ? modelSvg.nodes.find((n) => n.id === selectedArchNodeId) ?? null : null),
    [modelSvg.nodes, selectedArchNodeId]
  );

  const selectedNode = useMemo(
    () => (selectedNodeId ? dagLayout.nodes.find((n) => n.id === selectedNodeId) ?? null : null),
    [dagLayout.nodes, selectedNodeId]
  );

  const renderOpDetailPanel = (node: PyTorchDagNode) => (
    <div className="p-3.5 rounded-md border border-slate-200 bg-white flex flex-wrap items-start justify-between gap-4">
      <div className="space-y-1.5 min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
          <span className="text-xs font-mono font-semibold text-slate-900">
            #{node.index + 1} {node.name}
          </span>
          <span className="text-[11px] font-mono text-slate-500">
            {node.opType} · {node.stream} · {node.graphCapture}
            {node.overlapGroup ? ` · ${node.overlapGroup}` : ''}
          </span>
        </div>
        {node.shapeSummary && (
          <div className="text-[11px] font-mono text-slate-600">
            {isZh ? '张量 / 参数' : 'Shape / Params'}: {node.shapeSummary}
          </div>
        )}
        {node.launchGeometry && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-slate-700 tabular-nums">
            <span>
              Grid [{node.launchGeometry.grid.join(', ')}] ({node.launchGeometry.total_blocks} blocks)
            </span>
            <span>
              Block [{node.launchGeometry.block.join(', ')}] ({node.launchGeometry.threads_per_block}T /{' '}
              {node.launchGeometry.waves_per_block} waves)
            </span>
            <span>
              {isZh ? '总线程' : 'Threads'}: {node.launchGeometry.total_threads.toLocaleString()}
            </span>
            <span className="text-blue-700">{node.launchGeometry.source}</span>
          </div>
        )}
        {node.refs.cfgCoFile && (
          <div className="text-[11px] font-mono text-indigo-700 truncate">
            Kernel .co: {node.refs.cfgCoFile}
          </div>
        )}
      </div>
      <div className="flex items-start gap-2 shrink-0">
        <FineGrainedRefIcons
          refs={node.refs}
          opLabel={node.name}
          onOpenCfg={onOpenCfg}
          onNavigateLayer={onNavigateLayer}
        />
        <button
          type="button"
          onClick={() => setSelectedNodeId(null)}
          className="p-1 text-slate-400 hover:text-slate-700 rounded hover:bg-slate-100"
          title={isZh ? '收起详情' : 'Close details'}
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );

  return (
    <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
      {/* Top Bar: Graph Mode Switcher */}
      <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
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
            {isZh ? '模型架构图' : 'Model Architecture'}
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
            {isZh ? 'PyTorch 计算图' : 'PyTorch Compute Graph'}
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
            {isZh ? 'CUDA / HIP 图捕获' : 'CUDA / HIP Graph'}
          </button>
        </div>

        <span className="text-[11px] text-slate-500">
          {isZh ? '点击任意节点查看维度与 L2/CFG/IO 详情' : 'Click any node to inspect specs & L2/CFG/IO links'}
        </span>
      </div>

      {/* ================================================================ */}
      {/* TAB 1: MODEL ARCHITECTURE (PURE SVG NODE-AND-ARROW GRAPH)        */}
      {/* ================================================================ */}
      {activeTab === 'model' && (
        <div className="p-4 space-y-3">
          {/* Clean Unboxed Metadata Line (Zero-Pill) */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono tabular-nums">
              <span className="font-semibold text-slate-900 font-sans">{modelDiagram.modelName}</span>
              <span className="text-slate-300">·</span>
              <span>
                {modelDiagram.totalParamsB > 0 ? `${modelDiagram.totalParamsB}B` : `${modelDiagram.totalLayers}L`}
              </span>
              <span className="text-slate-300">·</span>
              <span>
                {modelDiagram.denseLayers} Dense + {modelDiagram.moeLayers} MoE
              </span>
              <span className="text-slate-300">·</span>
              <span>
                H={modelDiagram.hiddenSize.toLocaleString()} / V={modelDiagram.vocabSize.toLocaleString()}
              </span>
              <span className="text-slate-300">·</span>
              <span className="text-indigo-700 font-semibold">{modelDiagram.attnType}</span>
              <span className="text-slate-300">·</span>
              <span>
                W:{modelDiagram.precision} KV:{modelDiagram.kvDtype}
              </span>
              <span className="text-slate-300">·</span>
              <span className="uppercase">{modelDiagram.parallel}</span>
              <span className="text-slate-300">·</span>
              <span>
                {modelDiagram.weightsPerGpuGb.toFixed(1)}GB W / {modelDiagram.kvPoolPerGpuGb.toFixed(1)}GB KV
              </span>
            </div>
          </div>

          {/* Interactive SVG Node-and-Arrow Model Architecture Canvas */}
          <div className="border border-slate-200 rounded-md bg-slate-50/40 overflow-x-auto">
            <svg
              width={modelSvg.width}
              height={modelSvg.height}
              viewBox={`0 0 ${modelSvg.width} ${modelSvg.height}`}
              className="block mx-auto select-none"
            >
              <defs>
                <marker id="arch-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#64748b" />
                </marker>
                <marker id="arch-arrow-res" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                  <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#94a3b8" />
                </marker>
                <marker id="arch-arrow-active" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#2563eb" />
                </marker>
              </defs>

              {/* Dashed Repeat Stage Frames */}
              {modelSvg.groups.map((grp) => {
                const stroke =
                  grp.accent === 'violet'
                    ? '#c4b5fd'
                    : grp.accent === 'blue'
                      ? '#93c5fd'
                      : grp.accent === 'emerald'
                        ? '#6ee7b7'
                        : '#cbd5e1';
                const labelColor =
                  grp.accent === 'violet'
                    ? '#5b21b6'
                    : grp.accent === 'blue'
                      ? '#1d4ed8'
                      : grp.accent === 'emerald'
                        ? '#047857'
                        : '#475569';
                return (
                  <g key={grp.id}>
                    <rect
                      x={grp.x}
                      y={grp.y}
                      width={grp.width}
                      height={grp.height}
                      rx={8}
                      fill="#ffffff"
                      fillOpacity={0.55}
                      stroke={stroke}
                      strokeWidth={1.25}
                      strokeDasharray={grp.repeatCount > 1 ? '5 4' : undefined}
                    />
                    <text
                      x={grp.x + 12}
                      y={grp.y + 17}
                      fontSize={11}
                      fontWeight={600}
                      fill={labelColor}
                      fontFamily="ui-sans-serif, system-ui, sans-serif"
                    >
                      {grp.repeatCount > 1 ? `×${grp.repeatCount}  ` : ''}
                      {grp.title}
                    </text>
                  </g>
                );
              })}

              {/* Edges & Residual Skip-Connection Arrows */}
              {modelSvg.edges.map((edge) => {
                const isConnected =
                  selectedArchNodeId !== null &&
                  (edge.fromId === selectedArchNodeId || edge.toId === selectedArchNodeId);
                const isResidual = edge.kind === 'residual';
                const isBranch = edge.kind === 'branch';
                return (
                  <g key={edge.id}>
                    <path
                      d={edge.path}
                      fill="none"
                      stroke={
                        isConnected
                          ? '#2563eb'
                          : isResidual
                            ? '#94a3b8'
                            : isBranch
                              ? '#8b5cf6'
                              : '#64748b'
                      }
                      strokeWidth={isConnected ? 2 : isResidual ? 1.2 : 1.6}
                      strokeDasharray={isResidual ? '3 3' : isBranch ? '4 3' : undefined}
                      markerEnd={
                        isConnected
                          ? 'url(#arch-arrow-active)'
                          : isResidual
                            ? 'url(#arch-arrow-res)'
                            : 'url(#arch-arrow)'
                      }
                    />
                    {edge.label && edge.labelX !== undefined && edge.labelY !== undefined && (
                      <text
                        x={edge.labelX}
                        y={edge.labelY}
                        textAnchor="middle"
                        fontSize={9.5}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                        fill={isConnected ? '#2563eb' : '#64748b'}
                      >
                        {edge.label}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Minimal Clickable Nodes */}
              {modelSvg.nodes.map((node) => {
                const pal = ARCH_CATEGORY_SVG[node.category];
                const isSelected = selectedArchNodeId === node.id;
                const titleText = localizedArchLabel(node, isZh);
                const hasLinks = Boolean(
                  node.block.refs.l2LatencyUs !== undefined ||
                    node.block.refs.cfgCoFile ||
                    node.block.refs.ioMakespanUs !== undefined
                );
                return (
                  <g
                    key={node.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedArchNodeId((prev) => (prev === node.id ? null : node.id))}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedArchNodeId((prev) => (prev === node.id ? null : node.id));
                      }
                    }}
                    className="cursor-pointer"
                  >
                    <rect
                      x={node.x}
                      y={node.y}
                      width={node.width}
                      height={node.height}
                      rx={7}
                      fill={isSelected ? '#eff6ff' : pal.fill}
                      stroke={isSelected ? '#2563eb' : pal.stroke}
                      strokeWidth={isSelected ? 2 : 1.3}
                    />
                    <text
                      x={node.x + node.width / 2}
                      y={node.y + 22}
                      textAnchor="middle"
                      fontSize={11.5}
                      fontWeight={600}
                      fill={isSelected ? '#1d4ed8' : pal.text}
                      fontFamily="ui-sans-serif, system-ui, sans-serif"
                    >
                      {truncateSvgText(titleText, 20)}
                    </text>
                    <text
                      x={node.x + node.width / 2}
                      y={node.y + 39}
                      textAnchor="middle"
                      fontSize={9.5}
                      fill={pal.sub}
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                    >
                      {truncateSvgText(
                        node.block.refs.l2LatencyUs !== undefined
                          ? `${node.block.refs.l2LatencyUs.toFixed(1)} µs · ${node.subLabel}`
                          : node.subLabel,
                        24
                      )}
                    </text>
                    {hasLinks && (
                      <circle cx={node.x + node.width - 9} cy={node.y + 9} r={2.5} fill={pal.stroke} opacity={0.85} />
                    )}
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Click-to-Inspect Detail Panel (hidden until a node is clicked) */}
          {selectedArchNode ? (
            <div className="p-3.5 rounded-md border border-slate-200 bg-white flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1 min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-900">{selectedArchNode.title}</span>
                  <span className="text-[11px] font-mono text-slate-500">
                    {selectedArchNode.stageBadge} · {selectedArchNode.stageTitle}
                  </span>
                </div>
                <div className="text-xs text-slate-600">{selectedArchNode.block.subtitle}</div>
                <div className="text-[11px] font-mono text-slate-500">
                  {isZh ? '张量维度' : 'Tensor dims'}: {selectedArchNode.block.dims}
                </div>
                {selectedArchNode.block.refs.cfgCoFile && (
                  <div className="text-[11px] font-mono text-indigo-700 truncate">
                    Kernel .co: {selectedArchNode.block.refs.cfgCoFile}
                  </div>
                )}
              </div>
              <div className="flex items-start gap-2 shrink-0">
                <FineGrainedRefIcons
                  refs={selectedArchNode.block.refs}
                  opLabel={selectedArchNode.title}
                  onOpenCfg={onOpenCfg}
                  onNavigateLayer={onNavigateLayer}
                />
                <button
                  type="button"
                  onClick={() => setSelectedArchNodeId(null)}
                  className="p-1 text-slate-400 hover:text-slate-700 rounded hover:bg-slate-100"
                  title={isZh ? '收起详情' : 'Close details'}
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ) : (
            <div className="text-[11px] text-slate-500 px-1">
              {isZh
                ? '提示：点击上方架构图中的任意模块节点，即可展开维度、切分策略以及 L2 / ISA CFG / IO 跳转入口。'
                : 'Tip: Click any node in the architecture graph above to view tensor dimensions, sharding details, and L2 / ISA CFG / IO links.'}
            </div>
          )}
        </div>
      )}

      {/* ================================================================ */}
      {/* TAB 2: PYTORCH COMPUTE GRAPH (PURE SVG NODE-AND-ARROW DAG)       */}
      {/* ================================================================ */}
      {activeTab === 'pytorch' && (
        <div className="p-4 space-y-3">
          {/* Scope & Zoom Strip */}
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
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {isZh ? 'MoE 层' : 'MoE Layer'} ({bundle.moe_layer_ops.length})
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
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {isZh ? '稠密层' : 'Dense Layer'} ({bundle.dense_layer_ops.length})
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
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {isZh ? '输出头' : 'LM Head'} ({bundle.tail_ops?.length ?? 0})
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
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  MTP ({bundle.mtp_draft_ops?.length ?? 0})
                </button>
              )}
            </div>

            <div className="flex items-center gap-3">
              <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                {dagLayout.totalOps} ops · {dagLayout.edges.length} edges · {dagLayout.cfgBoundCount} .co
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

          {/* Pure SVG Node-and-Arrow DAG Canvas */}
          <div className="border border-slate-200 rounded-md bg-slate-50/40 overflow-x-auto">
            <div
              style={{
                width: Math.round(dagLayout.width * zoom),
                height: Math.round(dagLayout.height * zoom),
              }}
              className="relative mx-auto"
            >
              <svg
                width={dagLayout.width}
                height={dagLayout.height}
                viewBox={`0 0 ${dagLayout.width} ${dagLayout.height}`}
                style={{ transform: `scale(${zoom})`, transformOrigin: 'top left' }}
                className="block select-none"
              >
                <defs>
                  <marker id="dag-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#94a3b8" />
                  </marker>
                  <marker id="dag-arrow-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#d97706" />
                  </marker>
                  <marker id="dag-arrow-active" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                    <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#2563eb" />
                  </marker>
                </defs>

                {/* Directional Edges */}
                {dagLayout.edges.map((e, i) => {
                  const isConnected =
                    selectedNodeId !== null && (e.fromId === selectedNodeId || e.toId === selectedNodeId);
                  return (
                    <path
                      key={`${e.fromId}-${e.toId}-${i}`}
                      d={e.path}
                      fill="none"
                      stroke={
                        isConnected
                          ? '#2563eb'
                          : e.isCommEdge
                            ? '#d97706'
                            : e.isParallelFork
                              ? '#6366f1'
                              : '#94a3b8'
                      }
                      strokeWidth={isConnected ? 2.2 : e.isCommEdge || e.isParallelFork ? 1.6 : 1.4}
                      strokeDasharray={e.isParallelFork ? '4 3' : undefined}
                      opacity={selectedNodeId && !isConnected ? 0.35 : 1}
                      markerEnd={
                        isConnected
                          ? 'url(#dag-arrow-active)'
                          : e.isCommEdge
                            ? 'url(#dag-arrow-amber)'
                            : 'url(#dag-arrow)'
                      }
                    />
                  );
                })}

                {/* Clean Minimal SVG Nodes (no nested HTML card walls) */}
                {dagLayout.nodes.map((node) => {
                  const st = DAG_CATEGORY_SVG[node.category];
                  const isSelected = selectedNodeId === node.id;
                  const subText =
                    node.refs.l2LatencyUs !== undefined
                      ? `${st.tag} · ${node.refs.l2LatencyUs.toFixed(1)}µs${node.refs.cfgCoFile ? ' · .co' : ''}`
                      : node.refs.cfgCoFile
                        ? `${st.tag} · .co`
                        : `${st.tag} · ${node.stream === 'comm_sdma' ? 'SDMA' : node.opType}`;
                  return (
                    <g
                      key={node.id}
                      role="button"
                      tabIndex={0}
                      onClick={() => setSelectedNodeId((prev) => (prev === node.id ? null : node.id))}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          setSelectedNodeId((prev) => (prev === node.id ? null : node.id));
                        }
                      }}
                      className="cursor-pointer"
                    >
                      <rect
                        x={node.x}
                        y={node.y}
                        width={node.width}
                        height={node.height}
                        rx={7}
                        fill={isSelected ? '#eff6ff' : st.fill}
                        stroke={isSelected ? '#2563eb' : st.stroke}
                        strokeWidth={isSelected ? 2 : 1.3}
                      />
                      <text
                        x={node.x + 11}
                        y={node.y + 22}
                        fontSize={11}
                        fontWeight={600}
                        fill={isSelected ? '#1d4ed8' : st.text}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                      >
                        {truncateSvgText(`${node.index + 1}. ${node.name}`, 23)}
                      </text>
                      <text
                        x={node.x + 11}
                        y={node.y + 40}
                        fontSize={9.5}
                        fill={st.sub}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                      >
                        {truncateSvgText(subText, 26)}
                      </text>
                      {node.refs.cfgCoFile && (
                        <circle cx={node.x + node.width - 10} cy={node.y + 10} r={2.5} fill="#4f46e5" />
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          {/* Click-to-Inspect Operator Details */}
          {selectedNode ? (
            renderOpDetailPanel(selectedNode)
          ) : (
            <div className="text-[11px] text-slate-500 px-1">
              {isZh
                ? '提示：点击图中任意算子节点查看 Launch Geometry、参数形状与 L2 / ISA CFG / IO 链接（蓝色圆点表示已绑定真实 .co 内核）。'
                : 'Tip: Click any operator node to inspect launch geometry, shape params, and L2 / ISA CFG / IO links (indigo dot = bound .co kernel).'}
            </div>
          )}
        </div>
      )}

      {/* ================================================================ */}
      {/* TAB 3: CUDA / HIP GRAPH CAPTURE (PURE SVG NODE-AND-ARROW FLOW)   */}
      {/* ================================================================ */}
      {activeTab === 'cudagraph' && (
        <div className="p-4 space-y-3">
          {/* Unboxed Metadata + Scope Strip */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {hasMoe && (
                <button
                  type="button"
                  onClick={() => {
                    setGraphScope('moe');
                    setSelectedNodeId(null);
                  }}
                  className={`px-2.5 py-1 text-xs rounded border font-medium ${
                    graphScope === 'moe'
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {isZh ? 'MoE 层捕获' : 'MoE Capture'}
                </button>
              )}
              {hasDense && (
                <button
                  type="button"
                  onClick={() => {
                    setGraphScope('dense');
                    setSelectedNodeId(null);
                  }}
                  className={`px-2.5 py-1 text-xs rounded border font-medium ${
                    graphScope === 'dense'
                      ? 'bg-slate-900 border-slate-900 text-white'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {isZh ? '稠密层捕获' : 'Dense Capture'}
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-mono text-slate-600 tabular-nums">
              <span>
                {cudaGraphDiagram.framework} · {cudaGraphDiagram.hipGraphMode}
              </span>
              <span className="text-slate-300">·</span>
              <span className="text-emerald-700 font-semibold">
                {cudaGraphDiagram.capturedOpCount} {isZh ? '已捕获' : 'captured'}
              </span>
              <span>/</span>
              <span>
                {cudaGraphDiagram.eagerOpCount} {isZh ? 'Eager' : 'eager'}
              </span>
              <span className="text-slate-300">·</span>
              <span>
                {cudaGraphDiagram.piecesPerLayer} {isZh ? '分段/层' : 'pieces/L'} · {cudaGraphDiagram.graphBreakCount}{' '}
                {isZh ? '断点' : 'splits'}
              </span>
              <span className="text-slate-300">·</span>
              <span className="text-violet-700">
                {cudaGraphDiagram.tboEnabled
                  ? 'SGLang TBO (SDMA)'
                  : cudaGraphDiagram.dboEnabled
                    ? 'vLLM DBO'
                    : isZh
                      ? '单流串行'
                      : 'Serial Stream'}
              </span>
            </div>
          </div>

          {/* Pure SVG Node-and-Arrow Capture Flow */}
          <div className="border border-slate-200 rounded-md bg-slate-50/40 overflow-x-auto">
            <svg
              width={cudaSvg.width}
              height={cudaSvg.height}
              viewBox={`0 0 ${cudaSvg.width} ${cudaSvg.height}`}
              className="block mx-auto select-none"
            >
              <defs>
                <marker id="cg-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#64748b" />
                </marker>
                <marker id="cg-arrow-break" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#d97706" />
                </marker>
              </defs>

              {/* Capture Boundary Frames */}
              {cudaSvg.frames.map(({ segment: seg, x, y, width, height }) => {
                const isCaptured = seg.kind === 'captured';
                const isSplit = seg.kind === 'eager_split';
                const isSdma = seg.kind === 'sdma_overlap';
                const stroke = isCaptured
                  ? '#34d399'
                  : isSplit
                    ? '#f59e0b'
                    : isSdma
                      ? '#a78bfa'
                      : '#94a3b8';
                const titleColor = isCaptured
                  ? '#047857'
                  : isSplit
                    ? '#b45309'
                    : isSdma
                      ? '#6d28d9'
                      : '#475569';
                const tag = isCaptured
                  ? 'GRAPH REPLAY'
                  : isSplit
                    ? 'EAGER BREAK'
                    : isSdma
                      ? 'ASYNC SDMA'
                      : 'EAGER';
                return (
                  <g key={seg.id}>
                    <rect
                      x={x}
                      y={y}
                      width={width}
                      height={height}
                      rx={8}
                      fill="#ffffff"
                      fillOpacity={0.65}
                      stroke={stroke}
                      strokeWidth={1.3}
                      strokeDasharray={isCaptured ? undefined : '5 4'}
                    />
                    <text
                      x={x + 12}
                      y={y + 19}
                      fontSize={10.5}
                      fontWeight={600}
                      fill={titleColor}
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                    >
                      [{tag}] {seg.title}
                    </text>
                    <text
                      x={x + width - 12}
                      y={y + 19}
                      textAnchor="end"
                      fontSize={10}
                      fill="#64748b"
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                    >
                      {seg.stream} · {seg.ops.length} ops
                      {seg.estLatencyUs > 0 ? ` · ~${seg.estLatencyUs.toFixed(1)}µs` : ''}
                    </text>
                  </g>
                );
              })}

              {/* Edges */}
              {cudaSvg.edges.map((e) => (
                <path
                  key={e.id}
                  d={e.path}
                  fill="none"
                  stroke={e.isBreak ? '#d97706' : e.isSdma ? '#7c3aed' : '#94a3b8'}
                  strokeWidth={e.isBreak ? 1.8 : 1.4}
                  strokeDasharray={e.isBreak ? '4 3' : undefined}
                  markerEnd={e.isBreak ? 'url(#cg-arrow-break)' : 'url(#cg-arrow)'}
                />
              ))}

              {/* Minimal Clickable Kernel Nodes */}
              {cudaSvg.nodes.map((item) => {
                const op = item.op;
                const st = DAG_CATEGORY_SVG[op.category];
                const isSelected = selectedNodeId === op.id;
                return (
                  <g
                    key={op.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedNodeId((prev) => (prev === op.id ? null : op.id))}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedNodeId((prev) => (prev === op.id ? null : op.id));
                      }
                    }}
                    className="cursor-pointer"
                  >
                    <rect
                      x={item.x}
                      y={item.y}
                      width={item.width}
                      height={item.height}
                      rx={6}
                      fill={isSelected ? '#eff6ff' : st.fill}
                      stroke={isSelected ? '#2563eb' : st.stroke}
                      strokeWidth={isSelected ? 2 : 1.2}
                    />
                    <text
                      x={item.x + 10}
                      y={item.y + 20}
                      fontSize={10.5}
                      fontWeight={600}
                      fill={isSelected ? '#1d4ed8' : st.text}
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                    >
                      {truncateSvgText(`${op.index + 1}. ${op.name}`, 21)}
                    </text>
                    <text
                      x={item.x + 10}
                      y={item.y + 36}
                      fontSize={9}
                      fill={st.sub}
                      fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                    >
                      {op.launchGeometry
                        ? truncateSvgText(
                            `${formatGridBlockSummary(op.launchGeometry)} · ${formatCompactCount(op.launchGeometry.total_threads)}T`,
                            24
                          )
                        : `${st.tag}${op.refs.cfgCoFile ? ' · .co' : ''}`}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {selectedNode ? (
            renderOpDetailPanel(selectedNode)
          ) : (
            <div className="text-[11px] text-slate-500 px-1">
              {isZh
                ? '提示：点击捕获段内的任意核函数节点，展开 Launch Geometry 与 L2 / ISA CFG 详情。'
                : 'Tip: Click any kernel node inside a capture segment to inspect launch geometry and L2 / ISA CFG links.'}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
