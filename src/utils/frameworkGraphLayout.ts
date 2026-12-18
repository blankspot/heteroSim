import type {
  FrameworkBundleOpPreview,
  HbmBudget,
  LaunchGeometry,
  LayerIoProbeResult,
  LayerOperatorTelemetry,
} from '../types';

export interface FineGrainedRef {
  l2OpName?: string;
  l2LatencyUs?: number;
  l2Bottleneck?: 'compute' | 'hbm' | 'comm' | 'launch';
  l2ComputeUtilPct?: number;
  l2HbmUtilPct?: number;
  l2Tflops?: number;
  l2HbmGbs?: number;
  cfgCoFile?: string;
  ioCollective?: string;
  ioMakespanUs?: number;
  ioEffBwGbs?: number;
  hasL1Telemetry?: boolean;
  l1Cycles?: number;
  l1WavesPerCu?: number;
}

export interface ModelArchSubBlock {
  id: string;
  title: string;
  subtitle: string;
  dims: string;
  category: 'attn' | 'ffn' | 'moe' | 'comm' | 'norm' | 'head';
  refs: FineGrainedRef;
}

export interface ModelArchStage {
  id: string;
  title: string;
  repeatCount: number;
  badge: string;
  summary: string;
  accent: 'slate' | 'blue' | 'violet' | 'emerald' | 'amber';
  subBlocks: ModelArchSubBlock[];
}

export interface ModelArchitectureDiagram {
  modelName: string;
  totalParamsB: number;
  totalLayers: number;
  denseLayers: number;
  moeLayers: number;
  hiddenSize: number;
  vocabSize: number;
  attnType: string;
  precision: string;
  kvDtype: string;
  parallel: string;
  weightsPerGpuGb: number;
  kvPoolPerGpuGb: number;
  stages: ModelArchStage[];
}

export interface PyTorchDagNode {
  id: string;
  index: number;
  name: string;
  opType: string;
  category: 'gemm' | 'attn' | 'moe' | 'comm' | 'glue' | 'other';
  parallelScope: string;
  stream: string;
  graphCapture: string;
  overlapGroup: string;
  shapeSummary: string;
  launchGeometry?: LaunchGeometry;
  deps: string[];
  refs: FineGrainedRef;
  // Layout coordinates (pixels)
  layer: number;
  lane: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PyTorchDagEdge {
  fromId: string;
  toId: string;
  isParallelFork: boolean;
  isCommEdge: boolean;
  path: string;
}

export interface PyTorchDagLayout {
  nodes: PyTorchDagNode[];
  edges: PyTorchDagEdge[];
  width: number;
  height: number;
  totalOps: number;
  capturedCount: number;
  eagerSplitCount: number;
  commCount: number;
  cfgBoundCount: number;
}

export interface CudaHipGraphSegment {
  id: string;
  index: number;
  kind: 'captured' | 'eager_split' | 'eager' | 'sdma_overlap';
  title: string;
  capturePolicy: string;
  stream: string;
  overlapGroup: string;
  ops: PyTorchDagNode[];
  estLatencyUs: number;
  cfgBoundCount: number;
}

export interface CudaHipGraphDiagram {
  framework: string;
  hipGraphMode: string;
  piecesPerLayer: number;
  tboEnabled: boolean;
  dboEnabled: boolean;
  captureBuckets: number[];
  capturedOpCount: number;
  eagerOpCount: number;
  graphBreakCount: number;
  overlapOpCount: number;
  segments: CudaHipGraphSegment[];
}

export function classifyOpCategory(opType: string): PyTorchDagNode['category'] {
  const t = (opType || '').toLowerCase();
  if (t.startsWith('comm_') || t === 'comm' || t.includes('allreduce') || t.includes('alltoall')) return 'comm';
  if (t.includes('mla') || t.includes('attn') || t.includes('gqa') || t.includes('fmha')) return 'attn';
  if (t.includes('fmoe') || t === 'topk' || t.includes('moe')) return 'moe';
  if (t === 'gemm' || t === 'bmm') return 'gemm';
  if (t === 'glue' || t.includes('norm') || t.includes('rope') || t.includes('quant')) return 'glue';
  return 'other';
}

export function isRealCoFile(name?: string | null): boolean {
  if (!name) return false;
  return name.trim().toLowerCase().endsWith('.co');
}

export function matchFineGrainedRefs(
  op: FrameworkBundleOpPreview,
  l2Ops: readonly LayerOperatorTelemetry[],
  ioProbe?: LayerIoProbeResult | null,
  hasL1?: boolean
): FineGrainedRef {
  const decodeOps = l2Ops.filter((o) => o.phase === 'decode');
  const pool = decodeOps.length > 0 ? decodeOps : l2Ops;
  const otype = (op.op_type || '').toLowerCase();
  const oname = (op.name || '').toLowerCase();

  let matched: LayerOperatorTelemetry | undefined;

  // 1. Direct l3_op_id match
  if (op.op_id) {
    matched = pool.find((o) => o.l3_op_id && o.l3_op_id === op.op_id);
  }
  // 2. Semantic operator mapping
  if (!matched) {
    if (otype === 'mla_attn' || otype === 'gqa_attn') {
      matched = pool.find((o) => o.op_type === 'attn' || o.name.includes('mla') || o.name.includes('attn'));
    } else if (otype === 'fmoe_s2') {
      matched = pool.find((o) => o.name.includes('stage2') || o.role === 'fmoe_s2') ?? pool.find((o) => o.op_type === 'fmoe');
    } else if (otype === 'fmoe') {
      matched = pool.find((o) => o.name.includes('stage1') || o.role === 'fmoe_s1') ?? pool.find((o) => o.op_type === 'fmoe');
    } else if (otype.startsWith('comm_')) {
      matched = pool.find((o) => o.op_type === 'comm');
    } else if (otype === 'gemm' || otype === 'bmm' || otype === 'mla_absorb') {
      if (oname.includes('dense_') || oname.includes('shared_expert')) {
        matched = pool.find((o) => o.name.includes('dense_mlp')) ?? pool.find((o) => o.op_type === 'gemm');
      } else {
        matched = pool.find((o) => o.name.includes('qkv_o_proj')) ?? pool.find((o) => o.op_type === 'gemm');
      }
    } else if (otype === 'glue' || otype === 'topk') {
      matched = pool.find((o) => o.op_type === 'glue');
    }
  }

  const coCandidate = isRealCoFile(op.co_kernel)
    ? op.co_kernel
    : matched && isRealCoFile(matched.co_kernel)
      ? matched.co_kernel
      : undefined;

  const ref: FineGrainedRef = {
    cfgCoFile: coCandidate,
    hasL1Telemetry: Boolean(hasL1 || (matched && matched.cycles > 0)),
  };

  if (matched) {
    ref.l2OpName = matched.name;
    ref.l2LatencyUs = matched.latency_us;
    ref.l2Bottleneck = matched.bottleneck;
    ref.l2ComputeUtilPct = matched.compute_util_pct;
    ref.l2HbmUtilPct = matched.hbm_util_pct;
    ref.l2Tflops = matched.achieved_tflops;
    ref.l2HbmGbs = matched.achieved_hbm_gbs;
    ref.l1Cycles = matched.cycles;
    ref.l1WavesPerCu = matched.active_waves_per_cu;
  }

  if (otype.startsWith('comm_') && ioProbe && !ioProbe.error) {
    const isAr = otype.includes('allreduce');
    if (isAr && ioProbe.secondary_collective && ioProbe.secondary_collective.collective.includes('allreduce')) {
      ref.ioCollective = ioProbe.secondary_collective.collective;
      ref.ioMakespanUs = ioProbe.secondary_collective.makespan_us;
      ref.ioEffBwGbs = ioProbe.secondary_collective.eff_bw_gbs;
    } else {
      ref.ioCollective = ioProbe.collective;
      ref.ioMakespanUs = ioProbe.makespan_us;
      ref.ioEffBwGbs = ioProbe.eff_bw_gbs;
    }
  }

  return ref;
}

function summarizeParams(op: FrameworkBundleOpPreview): string {
  const p = op.params;
  if (!p) return op.shape_hint ? op.shape_hint.slice(0, 44) : '';
  const parts: string[] = [];
  if (p.N !== undefined && p.K !== undefined) parts.push(`N=${p.N}, K=${p.K}`);
  if (p.heads_local !== undefined) parts.push(`H_loc=${p.heads_local}`);
  if (p.kv_lora !== undefined) parts.push(`kv_lora=${p.kv_lora}`);
  if (p.experts_per_gpu !== undefined) parts.push(`E/gpu=${p.experts_per_gpu}`);
  if (p.moe_inter_local !== undefined) parts.push(`inter=${p.moe_inter_local}`);
  if (p.topk !== undefined) parts.push(`top-${p.topk}`);
  if (p.ngpu !== undefined) parts.push(`${p.ngpu} GPUs`);
  if (p.precision) parts.push(String(p.precision).toUpperCase());
  return parts.slice(0, 3).join(' · ');
}

export function computePyTorchDagLayout(
  ops: readonly FrameworkBundleOpPreview[],
  l2Ops: readonly LayerOperatorTelemetry[] = [],
  ioProbe?: LayerIoProbeResult | null,
  hasL1?: boolean
): PyTorchDagLayout {
  if (!ops.length) {
    return {
      nodes: [],
      edges: [],
      width: 640,
      height: 220,
      totalOps: 0,
      capturedCount: 0,
      eagerSplitCount: 0,
      commCount: 0,
      cfgBoundCount: 0,
    };
  }

  const NODE_W = 228;
  const NODE_H = 88;
  const COL_GAP = 42;
  const ROW_GAP = 32;
  const PAD_X = 24;
  const PAD_Y = 26;

  // Assign stable IDs
  const idList = ops.map((op, idx) => op.op_id || `op_${idx}_${op.name}`);
  const idToIdx = new Map<string, number>();
  idList.forEach((id, i) => idToIdx.set(id, i));

  // Compute topological depth (longest path from root)
  const depths: number[] = new Array(ops.length).fill(0);
  for (let i = 0; i < ops.length; i++) {
    const rawDeps = ops[i].deps ?? [];
    let d = 0;
    if (rawDeps.length > 0) {
      for (const depId of rawDeps) {
        const depIdx = idToIdx.get(depId);
        if (depIdx !== undefined && depIdx < i) {
          d = Math.max(d, depths[depIdx] + 1);
        }
      }
    } else if (i > 0) {
      // If no explicit deps provided, chain sequentially
      d = depths[i - 1] + 1;
    }
    depths[i] = d;
  }

  // Group into layers by depth, keeping parallel branches (e.g. shared_expert_gate_up) on separate rows
  const byLayer = new Map<number, number[]>();
  depths.forEach((d, i) => {
    const list = byLayer.get(d) ?? [];
    list.push(i);
    byLayer.set(d, list);
  });

  // Wrap long DAG chains cleanly into 4-column horizontal bands so all operators are visible
  // at 100% zoom on desktop without 5x horizontal scrolling, while parallel forks occupy distinct lanes within each band.
  const COLS_PER_BAND = 4;
  const BAND_GAP = 42;
  const maxLayer = Math.max(...depths, 0);
  const numBands = Math.floor(maxLayer / COLS_PER_BAND) + 1;

  const bandMaxLanes: number[] = new Array(numBands).fill(1);
  byLayer.forEach((indices, d) => {
    const b = Math.floor(d / COLS_PER_BAND);
    bandMaxLanes[b] = Math.max(bandMaxLanes[b], indices.length);
  });

  const bandTopY: number[] = [];
  const bandBottomY: number[] = [];
  let cursorY = PAD_Y;
  for (let b = 0; b < numBands; b++) {
    bandTopY.push(cursorY);
    const bandH = bandMaxLanes[b] * NODE_H + Math.max(0, bandMaxLanes[b] - 1) * ROW_GAP;
    bandBottomY.push(cursorY + bandH);
    cursorY += bandH + BAND_GAP;
  }

  const nodes: PyTorchDagNode[] = ops.map((op, i) => {
    const layer = depths[i];
    const siblings = byLayer.get(layer) ?? [i];
    const lane = siblings.indexOf(i);
    const band = Math.floor(layer / COLS_PER_BAND);
    const col = layer % COLS_PER_BAND;
    const x = PAD_X + col * (NODE_W + COL_GAP);
    const y = bandTopY[band] + lane * (NODE_H + ROW_GAP);
    const deps = (op.deps ?? []).filter((d) => idToIdx.has(d));
    const effDeps = deps.length > 0 ? deps : i > 0 ? [idList[i - 1]] : [];
    return {
      id: idList[i],
      index: i,
      name: op.name,
      opType: op.op_type,
      category: classifyOpCategory(op.op_type),
      parallelScope: op.parallel_scope || 'dp_rank',
      stream: op.stream || 'compute_main',
      graphCapture: op.graph_capture || 'full_decode',
      overlapGroup: op.overlap_group || '',
      shapeSummary: summarizeParams(op),
      launchGeometry: op.launch_geometry,
      deps: effDeps,
      refs: matchFineGrainedRefs(op, l2Ops, ioProbe, hasL1),
      layer,
      lane,
      x,
      y,
      width: NODE_W,
      height: NODE_H,
    };
  });

  const nodeById = new Map(nodes.map((n) => [n.id, n]));
  const edges: PyTorchDagEdge[] = [];
  for (const n of nodes) {
    const dstBand = Math.floor(n.layer / COLS_PER_BAND);
    for (const depId of n.deps) {
      const src = nodeById.get(depId);
      if (!src) continue;
      const srcBand = Math.floor(src.layer / COLS_PER_BAND);
      let path: string;
      if (srcBand === dstBand && n.x > src.x) {
        const sx = src.x + src.width;
        const sy = src.y + src.height / 2;
        const tx = n.x;
        const ty = n.y + n.height / 2;
        const dx = Math.max(18, (tx - sx) * 0.5);
        path = `M ${sx} ${sy} C ${sx + dx} ${sy}, ${tx - dx} ${ty}, ${tx} ${ty}`;
      } else {
        // Clean orthogonal wrap connector through the inter-band gutter
        const sx = src.x + src.width / 2;
        const sy = src.y + src.height;
        const tx = n.x + n.width / 2;
        const ty = n.y;
        const gutterY =
          dstBand > srcBand
            ? bandBottomY[srcBand] + BAND_GAP * 0.5
            : Math.max(sy, ty) + 18;
        path = `M ${sx} ${sy} L ${sx} ${gutterY} L ${tx} ${gutterY} L ${tx} ${ty}`;
      }
      edges.push({
        fromId: src.id,
        toId: n.id,
        isParallelFork: src.lane !== n.lane || Math.abs(n.layer - src.layer) > 1,
        isCommEdge: src.category === 'comm' || n.category === 'comm',
        path,
      });
    }
  }

  const usedCols = Math.min(maxLayer + 1, COLS_PER_BAND);
  const width = Math.max(640, PAD_X * 2 + usedCols * NODE_W + Math.max(0, usedCols - 1) * COL_GAP);
  const height = Math.max(180, (bandBottomY[numBands - 1] ?? PAD_Y + NODE_H) + PAD_Y);

  return {
    nodes,
    edges,
    width,
    height,
    totalOps: nodes.length,
    capturedCount: nodes.filter((n) => n.graphCapture === 'full_decode' || n.graphCapture === 'piecewise_graph').length,
    eagerSplitCount: nodes.filter((n) => n.graphCapture === 'eager_split' || n.graphCapture === 'eager').length,
    commCount: nodes.filter((n) => n.category === 'comm').length,
    cfgBoundCount: nodes.filter((n) => Boolean(n.refs.cfgCoFile)).length,
  };
}

export function buildCudaHipGraphDiagram(
  ops: readonly FrameworkBundleOpPreview[],
  framework: string,
  frameworkFeatures: Record<string, unknown> = {},
  l2Ops: readonly LayerOperatorTelemetry[] = [],
  ioProbe?: LayerIoProbeResult | null,
  hasL1?: boolean
): CudaHipGraphDiagram {
  const dag = computePyTorchDagLayout(ops, l2Ops, ioProbe, hasL1);
  const hipGraphMode = String(frameworkFeatures.hip_graph_mode ?? 'full_decode_only');
  const piecesPerLayer = Number(
    frameworkFeatures.graph_pieces_per_layer ?? (hipGraphMode.toLowerCase().includes('piecewise') ? 2 : 1)
  );
  const tboEnabled = Boolean(frameworkFeatures.tbo_enabled);
  const dboEnabled = Boolean(frameworkFeatures.dbo_enabled);

  const segments: CudaHipGraphSegment[] = [];
  let segIdx = 0;

  for (const node of dag.nodes) {
    const isSdmaOverlap = node.stream === 'comm_sdma' && Boolean(node.overlapGroup);
    const kind: CudaHipGraphSegment['kind'] = isSdmaOverlap
      ? 'sdma_overlap'
      : node.graphCapture === 'eager_split'
        ? 'eager_split'
        : node.graphCapture === 'eager'
          ? 'eager'
          : 'captured';

    const last = segments[segments.length - 1];
    if (last && last.kind === kind && last.stream === node.stream) {
      last.ops.push(node);
      last.estLatencyUs = Number((last.estLatencyUs + (node.refs.l2LatencyUs ?? 0)).toFixed(2));
      if (node.refs.cfgCoFile) last.cfgBoundCount += 1;
    } else {
      segIdx += 1;
      const title =
        kind === 'captured'
          ? `CUDA/HIP Graph Segment #${segIdx}`
          : kind === 'eager_split'
            ? `Graph Break — Eager Attention Split`
            : kind === 'sdma_overlap'
              ? `Async SDMA Overlap (${node.overlapGroup || 'TBO/DBO'})`
              : `Eager Host Dispatch`;
      segments.push({
        id: `seg_${segIdx}`,
        index: segIdx,
        kind,
        title,
        capturePolicy: node.graphCapture,
        stream: node.stream,
        overlapGroup: node.overlapGroup,
        ops: [node],
        estLatencyUs: Number((node.refs.l2LatencyUs ?? 0).toFixed(2)),
        cfgBoundCount: node.refs.cfgCoFile ? 1 : 0,
      });
    }
  }

  return {
    framework: framework || 'sglang',
    hipGraphMode,
    piecesPerLayer,
    tboEnabled,
    dboEnabled,
    captureBuckets: [1, 2, 4, 8, 16, 32, 64, 128],
    capturedOpCount: dag.capturedCount,
    eagerOpCount: dag.eagerSplitCount,
    graphBreakCount: segments.filter((s) => s.kind === 'eager_split').length,
    overlapOpCount: dag.nodes.filter((n) => Boolean(n.overlapGroup)).length,
    segments,
  };
}

export function buildModelArchitectureDiagram(
  modelSpec: Record<string, unknown> = {},
  hbmBudget: HbmBudget | undefined,
  frameworkFeatures: Record<string, unknown> = {},
  parallel: string = '',
  ops: readonly FrameworkBundleOpPreview[] = [],
  l2Ops: readonly LayerOperatorTelemetry[] = [],
  ioProbe?: LayerIoProbeResult | null,
  hasL1?: boolean
): ModelArchitectureDiagram {
  const name = String(modelSpec.name ?? 'LLM');
  const H = Number(modelSpec.H ?? 7168);
  const vocab = Number(modelSpec.vocab ?? 129280);
  const denseLayers = Number(modelSpec.dense_layers ?? 0);
  const moeLayers = Number(modelSpec.moe_layers ?? 0);
  const totalLayers = Number(modelSpec.num_layers ?? Math.max(1, denseLayers + moeLayers));
  const totalParamsB = Number(modelSpec.total_params_b ?? 0);
  const attnType = String(modelSpec.attn_type ?? 'gqa').toUpperCase();
  const nHeads = Number(modelSpec.n_heads ?? 64);
  const nKvHeads = Number(modelSpec.n_kv_heads ?? nHeads);
  const headDim = Number(modelSpec.head_dim ?? 128);
  const qLora = Number(modelSpec.q_lora ?? 0);
  const kvLora = Number(modelSpec.kv_lora ?? 512);
  const qkRope = Number(modelSpec.qk_rope ?? 64);
  const denseInter = Number(modelSpec.dense_inter ?? H * 4);
  const moeInter = Number(modelSpec.moe_inter ?? 2048);
  const nRouted = Number(modelSpec.n_routed ?? 0);
  const nShared = Number(modelSpec.n_shared ?? 0);
  const topk = Number(modelSpec.topk ?? 0);
  const precision = String(modelSpec.weight_precision ?? 'fp8').toUpperCase();
  const kvDtype = Number(modelSpec.kv_dtype_bytes ?? 1) <= 1 ? 'FP8' : 'BF16';
  const specAlgo = String(frameworkFeatures.spec_algorithm ?? 'none');

  const findOp = (pred: (o: FrameworkBundleOpPreview) => boolean) => ops.find(pred);
  const refFor = (op?: FrameworkBundleOpPreview): FineGrainedRef =>
    op ? matchFineGrainedRefs(op, l2Ops, ioProbe, hasL1) : { hasL1Telemetry: hasL1 };

  const attnRef = refFor(findOp((o) => o.op_type === 'mla_attn' || o.op_type === 'gqa_attn'));
  const projRef = refFor(findOp((o) => o.op_type === 'gemm' && (o.name.includes('q') || o.name.includes('o_proj'))));
  const fmoeRef = refFor(findOp((o) => o.op_type === 'fmoe'));
  const denseRef = refFor(findOp((o) => o.name.includes('dense_')));
  const commRef = refFor(findOp((o) => o.op_type.startsWith('comm_')));
  const glueRef = refFor(findOp((o) => o.op_type === 'glue'));

  const attnSubBlock: ModelArchSubBlock =
    attnType === 'MLA'
      ? {
          id: 'arch_attn',
          title: 'Multi-Head Latent Attention (MLA)',
          subtitle: `${nHeads} Q heads · Q-LoRA ${qLora} · KV-LoRA ${kvLora}+${qkRope} RoPE`,
          dims: `[M, ${H}] → KV latent [${kvLora + qkRope}] (${kvDtype})`,
          category: 'attn',
          refs: attnRef,
        }
      : {
          id: 'arch_attn',
          title: `Grouped-Query Attention (${attnType})`,
          subtitle: `${nHeads} Q heads / ${nKvHeads} KV heads · head_dim=${headDim}`,
          dims: `[M, ${H}] → KV [${nKvHeads}×${headDim}] (${kvDtype})`,
          category: 'attn',
          refs: attnRef,
        };

  const stages: ModelArchStage[] = [
    {
      id: 'stage_embed',
      title: 'Input Token Embedding',
      repeatCount: 1,
      badge: 'INPUT',
      summary: `Vocab ${vocab.toLocaleString()} × H=${H.toLocaleString()}`,
      accent: 'slate',
      subBlocks: [
        {
          id: 'embed_lookup',
          title: 'Token Embedding + Pre-Norm',
          subtitle: `RMSNorm + FP8/BF16 Activation Cast`,
          dims: `[B, T] → [M, ${H}]`,
          category: 'norm',
          refs: glueRef,
        },
      ],
    },
  ];

  if (denseLayers > 0) {
    stages.push({
      id: 'stage_dense',
      title: 'Dense Transformer Block',
      repeatCount: denseLayers,
      badge: `× ${denseLayers} LAYERS`,
      summary: `${attnType} + SwiGLU Dense FFN (inter=${denseInter.toLocaleString()})`,
      accent: 'blue',
      subBlocks: [
        {
          id: 'dense_proj',
          title: 'QKV & Output Projections',
          subtitle: `Weight ${precision} · Parallel ${parallel || 'TP/EP'}`,
          dims: `H=${H} → Heads=${nHeads}`,
          category: 'ffn',
          refs: projRef,
        },
        attnSubBlock,
        {
          id: 'dense_ffn',
          title: 'Dense SwiGLU MLP',
          subtitle: `Gate/Up + Down GEMM`,
          dims: `${H} → 2×${denseInter} → ${H}`,
          category: 'ffn',
          refs: denseRef,
        },
      ],
    });
  }

  if (moeLayers > 0 && nRouted > 0) {
    const moeBlocks: ModelArchSubBlock[] = [
      {
        id: 'moe_proj',
        title: 'Attention Projections (Q/KV/O)',
        subtitle: `${precision} GEMM · ${parallel || 'EP/TP'}`,
        dims: `H=${H} · ${nHeads} heads`,
        category: 'ffn',
        refs: projRef,
      },
      attnSubBlock,
      {
        id: 'moe_comm',
        title: 'Router + EP All-to-All Dispatch/Combine',
        subtitle: `Top-${topk} of ${nRouted} routed experts${nShared > 0 ? ` + ${nShared} shared` : ''}`,
        dims: `EP=${hbmBudget?.ep_size ?? 1} · TP=${hbmBudget?.attn_tp_size ?? 1} · DP=${hbmBudget?.dp_ranks ?? 1}`,
        category: 'comm',
        refs: commRef,
      },
      {
        id: 'moe_ffn',
        title: 'Fused MoE Experts (Stage1 + Stage2)',
        subtitle: `Routed inter=${moeInter}${nShared > 0 ? ` · Shared×${nShared}` : ''}`,
        dims: `[toks×${topk}, ${H}] → ${moeInter} → ${H}`,
        category: 'moe',
        refs: fmoeRef,
      },
    ];

    stages.push({
      id: 'stage_moe',
      title: 'MoE Transformer Block',
      repeatCount: moeLayers,
      badge: `× ${moeLayers} LAYERS`,
      summary: `${attnType} + Sparse MoE (${nRouted}E, Top-${topk}${nShared ? ` + ${nShared} Shared` : ''})`,
      accent: 'violet',
      subBlocks: moeBlocks,
    });
  }

  const tailBlocks: ModelArchSubBlock[] = [
    {
      id: 'lm_head',
      title: 'Final RMSNorm + LM Head + Sampler',
      subtitle: `Logits projection + Top-p/Greedy verify`,
      dims: `[B, ${H}] → [${vocab.toLocaleString()}]`,
      category: 'head',
      refs: projRef,
    },
  ];
  if (specAlgo && specAlgo !== 'none') {
    tailBlocks.push({
      id: 'mtp_head',
      title: `Speculative Draft Head (${specAlgo.toUpperCase()})`,
      subtitle: `Steps=${Number(frameworkFeatures.spec_num_steps ?? 1)} · Draft tokens=${Number(frameworkFeatures.spec_num_draft_tokens ?? 2)}`,
      dims: `E+H concat [2×${H}] → Draft Layer → Verify`,
      category: 'moe',
      refs: fmoeRef,
    });
  }

  stages.push({
    id: 'stage_head',
    title: 'Output Head & Speculative Verify',
    repeatCount: 1,
    badge: 'OUTPUT',
    summary: `Vocab ${vocab.toLocaleString()} logits${specAlgo !== 'none' ? ` + ${specAlgo}` : ''}`,
    accent: 'emerald',
    subBlocks: tailBlocks,
  });

  return {
    modelName: name,
    totalParamsB,
    totalLayers,
    denseLayers,
    moeLayers,
    hiddenSize: H,
    vocabSize: vocab,
    attnType,
    precision,
    kvDtype,
    parallel: parallel || '—',
    weightsPerGpuGb: Number(hbmBudget?.weights_per_gpu_gb ?? 0),
    kvPoolPerGpuGb: Number(hbmBudget?.kv_pool_per_gpu_gb ?? 0),
    stages,
  };
}
