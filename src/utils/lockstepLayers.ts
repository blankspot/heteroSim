import type { ModelSpec, SimulationRequest } from '../types';
import { parseParallelWorldSize } from './lockstepTimeline';

export type LayerKind = 'dense' | 'moe';
export type LockstepLayerSelectionMode = 'representative' | 'all' | 'dense' | 'moe' | 'custom';

export interface LayerSegment {
  kind: LayerKind;
  start: number;
  end: number; // inclusive
  count: number;
}

export interface SelectedLayerEntry {
  index: number;
  kind: LayerKind;
}

export interface ModelLayerProfile {
  modelId: string;
  modelName: string;
  totalLayers: number;
  denseLayers: number;
  moeLayers: number;
  isHeterogeneous: boolean;
  segments: LayerSegment[];
  representativeLayers: SelectedLayerEntry[];
}

export interface ParsedLockstepLayers {
  mode: LockstepLayerSelectionMode;
  normalizedSpec: string;
  selectedLayers: SelectedLayerEntry[];
  denseCount: number;
  moeCount: number;
  invalidTokens: string[];
  isFullModel: boolean;
  summaryEn: string;
  summaryZh: string;
}

export interface GlobalClusterGpuInfo {
  gpus: number;
  gpusPerNode: number;
  nodes: number;
  multiNode: boolean;
  totalClusterGpus: number;
  parallelLabel: string;
  sourceLabelEn: string;
  sourceLabelZh: string;
  topologyLabelEn: string;
  topologyLabelZh: string;
}

const FALLBACK_MODEL_LAYERS: Record<string, { total: number; dense: number; moe: number; name: string }> = {
  'deepseek-r1-671b': { total: 61, dense: 3, moe: 58, name: 'DeepSeek-R1 671B' },
  'kimi-k2.5': { total: 61, dense: 1, moe: 60, name: 'Kimi K2.5' },
  'qwen3-235b-a22b': { total: 94, dense: 0, moe: 94, name: 'Qwen3-235B-A22B' },
  'glm-5.3-fp8': { total: 78, dense: 0, moe: 78, name: 'GLM-5.3' },
  'llama-3.1-70b': { total: 80, dense: 80, moe: 0, name: 'Llama-3.1 70B' },
  'llama-3.3-70b': { total: 80, dense: 80, moe: 0, name: 'Llama-3.3 70B' },
  'qwen2.5-72b': { total: 80, dense: 80, moe: 0, name: 'Qwen2.5 72B' },
  'qwen3-32b': { total: 64, dense: 64, moe: 0, name: 'Qwen3 32B' },
};

/**
 * Derive heterogeneous Dense vs MoE layer structure for a selected model.
 */
export function deriveModelLayerProfile(
  modelSpec?: ModelSpec | null,
  fallbackModelId = 'deepseek-r1-671b'
): ModelLayerProfile {
  const id = (modelSpec?.id || fallbackModelId || 'deepseek-r1-671b').toLowerCase();
  const fb = FALLBACK_MODEL_LAYERS[id];

  const totalLayers = Math.max(
    1,
    Math.round(modelSpec?.num_layers || fb?.total || 61)
  );

  let denseLayers: number;
  let moeLayers: number;

  if (typeof modelSpec?.dense_layers === 'number' || typeof modelSpec?.moe_layers === 'number') {
    const rawDense = Math.max(0, Math.min(totalLayers, Math.round(modelSpec?.dense_layers ?? 0)));
    const rawMoe =
      typeof modelSpec?.moe_layers === 'number'
        ? Math.max(0, Math.min(totalLayers - rawDense, Math.round(modelSpec.moe_layers)))
        : Math.max(0, totalLayers - rawDense);
    denseLayers = rawDense + rawMoe < totalLayers ? totalLayers - rawMoe : rawDense;
    moeLayers = rawMoe;
  } else if (fb) {
    denseLayers = fb.dense;
    moeLayers = fb.moe;
  } else if (modelSpec && modelSpec.n_routed > 0) {
    denseLayers = 0;
    moeLayers = totalLayers;
  } else {
    denseLayers = totalLayers;
    moeLayers = 0;
  }

  const segments: LayerSegment[] = [];
  if (denseLayers > 0) {
    segments.push({ kind: 'dense', start: 0, end: denseLayers - 1, count: denseLayers });
  }
  if (moeLayers > 0) {
    segments.push({
      kind: 'moe',
      start: denseLayers,
      end: denseLayers + moeLayers - 1,
      count: moeLayers,
    });
  }

  const representativeLayers: SelectedLayerEntry[] = [];
  if (denseLayers > 0) {
    representativeLayers.push({ index: 0, kind: 'dense' });
  }
  if (moeLayers > 0) {
    representativeLayers.push({ index: denseLayers, kind: 'moe' });
  }
  if (representativeLayers.length === 0) {
    representativeLayers.push({ index: 0, kind: 'dense' });
  }

  return {
    modelId: id,
    modelName: modelSpec?.name || fb?.name || id,
    totalLayers,
    denseLayers,
    moeLayers,
    isHeterogeneous: denseLayers > 0 && moeLayers > 0,
    segments,
    representativeLayers,
  };
}

/**
 * Resolve a `--lockstep-layers` spec against a model's Dense/MoE layer layout.
 */
export function parseLockstepLayersSpec(
  spec: string | undefined,
  profile: ModelLayerProfile
): ParsedLockstepLayers {
  const raw = String(spec ?? 'representative').trim().toLowerCase();
  const kindFor = (idx: number): LayerKind => (idx < profile.denseLayers ? 'dense' : 'moe');

  let mode: LockstepLayerSelectionMode = 'representative';
  const indices: number[] = [];
  const invalidTokens: string[] = [];

  if (!raw || raw === 'representative' || raw === 'rep' || raw === 'auto') {
    mode = 'representative';
    for (const r of profile.representativeLayers) indices.push(r.index);
  } else if (raw === 'all') {
    mode = 'all';
    for (let i = 0; i < profile.totalLayers; i += 1) indices.push(i);
  } else if (raw === 'dense') {
    mode = 'dense';
    if (profile.denseLayers > 0) {
      for (let i = 0; i < profile.denseLayers; i += 1) indices.push(i);
    } else {
      indices.push(0);
    }
  } else if (raw === 'moe') {
    mode = 'moe';
    if (profile.moeLayers > 0) {
      for (let i = profile.denseLayers; i < profile.denseLayers + profile.moeLayers; i += 1) {
        indices.push(i);
      }
    } else {
      indices.push(0);
    }
  } else {
    mode = 'custom';
    const seen = new Set<number>();
    for (const rawTok of raw.replace(/;/g, ',').split(',')) {
      const part = rawTok.trim();
      if (!part) continue;
      const cleaned = part.startsWith('l') ? part.slice(1) : part;
      if (cleaned.includes('-')) {
        const [aStr, bStr] = cleaned.split('-', 2);
        const a = Number.parseInt(aStr.trim().replace(/^l/, ''), 10);
        const b = Number.parseInt(bStr.trim().replace(/^l/, ''), 10);
        if (!Number.isFinite(a) || !Number.isFinite(b)) {
          invalidTokens.push(part);
          continue;
        }
        const lo = Math.max(0, Math.min(a, b));
        const hi = Math.min(profile.totalLayers - 1, Math.max(a, b));
        if (lo > hi) {
          invalidTokens.push(part);
          continue;
        }
        for (let i = lo; i <= hi; i += 1) {
          if (!seen.has(i)) {
            seen.add(i);
            indices.push(i);
          }
        }
      } else {
        const idx = Number.parseInt(cleaned, 10);
        if (!Number.isFinite(idx) || idx < 0 || idx >= profile.totalLayers) {
          invalidTokens.push(part);
          continue;
        }
        if (!seen.has(idx)) {
          seen.add(idx);
          indices.push(idx);
        }
      }
    }
    if (indices.length === 0) {
      for (const r of profile.representativeLayers) indices.push(r.index);
    }
  }

  const selectedLayers: SelectedLayerEntry[] = indices.map((index) => ({
    index,
    kind: kindFor(index),
  }));
  const denseCount = selectedLayers.filter((l) => l.kind === 'dense').length;
  const moeCount = selectedLayers.filter((l) => l.kind === 'moe').length;
  const isFullModel = selectedLayers.length >= profile.totalLayers;

  const formatCompactList = (items: SelectedLayerEntry[]): string => {
    if (items.length <= 6) {
      return items.map((l) => `L${l.index}(${l.kind === 'dense' ? 'Dense' : 'MoE'})`).join(' → ');
    }
    const head = items.slice(0, 3).map((l) => `L${l.index}`).join(', ');
    const tail = items[items.length - 1];
    return `${head} … L${tail.index}`;
  };

  let summaryEn: string;
  let summaryZh: string;
  if (isFullModel) {
    summaryEn = `All ${profile.totalLayers} layers (${denseCount} Dense + ${moeCount} MoE) continuously in lockstep`;
    summaryZh = `全部 ${profile.totalLayers} 层（${denseCount} Dense + ${moeCount} MoE）连续锁步精仿`;
  } else {
    const compact = formatCompactList(selectedLayers);
    summaryEn = `${selectedLayers.length} / ${profile.totalLayers} layers: ${compact}`;
    summaryZh = `已选 ${selectedLayers.length} / ${profile.totalLayers} 层：${compact}`;
  }

  return {
    mode,
    normalizedSpec: mode === 'custom' ? raw : mode,
    selectedLayers,
    denseCount,
    moeCount,
    invalidTokens,
    isFullModel,
    summaryEn,
    summaryZh,
  };
}

/**
 * Derive authoritative GPU count & topology directly from the global simulation config
 * (parallel strategy, PD disaggregation pools, and IO fabric gpus_per_node).
 */
export function resolveGlobalClusterGpus(
  config: Pick<
    SimulationRequest,
    | 'parallel'
    | 'deployment_mode'
    | 'prefill_parallel'
    | 'decode_parallel'
    | 'prefill_instances'
    | 'decode_instances'
    | 'io_fabric'
  >
): GlobalClusterGpuInfo {
  const gpnLimit = Math.max(2, Math.min(16, Math.round(config.io_fabric?.gpus_per_node ?? 8)));
  const isPd = config.deployment_mode === 'pd_disaggregated';

  let worldGpus: number;
  let totalClusterGpus: number;
  let parallelLabel: string;

  if (isPd) {
    const pPar = (config.prefill_parallel || config.parallel || 'ep8').toLowerCase();
    const dPar = (config.decode_parallel || config.parallel || 'ep8').toLowerCase();
    const pGpus = Math.max(2, parseParallelWorldSize(pPar));
    const dGpus = Math.max(2, parseParallelWorldSize(dPar));
    const pInst = Math.max(1, config.prefill_instances ?? 1);
    const dInst = Math.max(1, config.decode_instances ?? 2);
    // Lockstep runs one synchronized collective group (decode pool by default, or max pool size)
    worldGpus = Math.max(2, Math.min(64, dGpus));
    totalClusterGpus = pGpus * pInst + dGpus * dInst;
    parallelLabel = `PD (${pInst}×${pPar.toUpperCase()} / ${dInst}×${dPar.toUpperCase()})`;
  } else {
    const par = (config.parallel || 'ep8').toLowerCase();
    worldGpus = Math.max(2, Math.min(64, parseParallelWorldSize(par)));
    totalClusterGpus = worldGpus;
    parallelLabel = par.toUpperCase();
  }

  const gpusPerNode = Math.max(2, Math.min(gpnLimit, worldGpus));
  const nodes = Math.max(1, Math.ceil(worldGpus / gpusPerNode));
  const multiNode = worldGpus > gpusPerNode;

  const topologyLabelEn = multiNode
    ? `${worldGpus} GPUs · ${nodes} Nodes × ${gpusPerNode} GPUs/Node (Scale-Out DCQCN/PFC)`
    : `${worldGpus} GPUs · 1 Node (Intra-Node xGMI Mesh)`;
  const topologyLabelZh = multiNode
    ? `${worldGpus} GPUs · ${nodes} 节点 × ${gpusPerNode} 卡/节点（跨机 Scale-Out DCQCN/PFC）`
    : `${worldGpus} GPUs · 单机（机内 xGMI 全互联）`;

  const sourceLabelEn = isPd
    ? `Synced from Global Config (${parallelLabel}, total ${totalClusterGpus} GPUs)`
    : `Synced from Global Config (${parallelLabel})`;
  const sourceLabelZh = isPd
    ? `已同步全局配置（${parallelLabel}，集群共 ${totalClusterGpus} 卡）`
    : `已同步全局配置（${parallelLabel}）`;

  return {
    gpus: worldGpus,
    gpusPerNode,
    nodes,
    multiNode,
    totalClusterGpus,
    parallelLabel,
    sourceLabelEn,
    sourceLabelZh,
    topologyLabelEn,
    topologyLabelZh,
  };
}
