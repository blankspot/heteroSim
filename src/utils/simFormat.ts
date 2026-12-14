import type { HbmBudget, ModuleModes, SweepPoint } from '../types';

/**
 * Parse a comma- or space-separated list of concurrency integers,
 * returning sorted unique positive values bounded to safe simulation limits.
 */
export function parseConcurrencies(input: string): number[] {
  const tokens = input
    .split(/[,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean);

  const unique = new Set<number>();
  for (const token of tokens) {
    if (!/^\d+$/.test(token)) continue;
    const num = Number.parseInt(token, 10);
    if (Number.isFinite(num) && num >= 1 && num <= 2048) {
      unique.add(num);
    }
  }

  return Array.from(unique).sort((a, b) => a - b);
}

/**
 * Format a numeric value with fixed precision, falling back cleanly for invalid values.
 */
export function formatFixed(value: number | null | undefined, digits = 1): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

/**
 * Format signed percentage deltas (e.g. "+12.4%", "-3.1%").
 */
export function formatSignedPct(value: number | null | undefined, digits = 1): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(digits)}%`;
}

/**
 * Format large integer token counts cleanly (e.g. 15,080,632 -> "15.08M").
 */
export function formatCompactTokens(tokens: number | null | undefined): string {
  if (typeof tokens !== 'number' || !Number.isFinite(tokens)) return '—';
  if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(2)}M`;
  if (tokens >= 1_000) return `${(tokens / 1_000).toFixed(1)}K`;
  return String(Math.round(tokens));
}

export interface HbmBreakdownSegment {
  key: 'weights' | 'activation' | 'kv_pool';
  label: string;
  gb: number;
  pct: number;
}

/**
 * Compute proportional HBM memory segments from a simulator HbmBudget.
 */
export function computeHbmBreakdown(hbm: HbmBudget | null | undefined): HbmBreakdownSegment[] {
  if (!hbm || !Number.isFinite(hbm.hbm_usable_gb) || hbm.hbm_usable_gb <= 0) {
    return [];
  }
  const total = hbm.hbm_usable_gb;
  const weights = Math.max(0, hbm.weights_per_gpu_gb + (hbm.draft_weights_per_gpu_gb ?? 0));
  const activation = Math.max(0, hbm.activation_and_graph_gb ?? Math.max(0, total - weights - hbm.kv_pool_per_gpu_gb));
  const kvPool = Math.max(0, hbm.kv_pool_per_gpu_gb);
  const sum = Math.max(total, weights + activation + kvPool);

  return [
    {
      key: 'weights',
      label: 'Model Weights',
      gb: Number(weights.toFixed(2)),
      pct: Number(((weights / sum) * 100).toFixed(1)),
    },
    {
      key: 'activation',
      label: 'Activation & Graphs',
      gb: Number(activation.toFixed(2)),
      pct: Number(((activation / sum) * 100).toFixed(1)),
    },
    {
      key: 'kv_pool',
      label: 'KV Cache Pool',
      gb: Number(kvPool.toFixed(2)),
      pct: Number(((kvPool / sum) * 100).toFixed(1)),
    },
  ];
}

/**
 * Summarize peak throughput and peak interactivity across a concurrency sweep.
 */
export function summarizeSweep(results: SweepPoint[]): {
  peakTotPerGpu: number;
  peakTotConcurrency: number | null;
  peakInteractivity: number;
  peakInteractivityConcurrency: number | null;
  minTtftMs: number;
  totalPreemptions: number;
} {
  if (!results.length) {
    return {
      peakTotPerGpu: 0,
      peakTotConcurrency: null,
      peakInteractivity: 0,
      peakInteractivityConcurrency: null,
      minTtftMs: 0,
      totalPreemptions: 0,
    };
  }

  let peakTot = results[0];
  let peakInter = results[0];
  let minTtft = results[0].ttft_p50_ms;
  let totalPreemptions = 0;

  for (const row of results) {
    if (row.tot_tok_s_gpu > peakTot.tot_tok_s_gpu) peakTot = row;
    if (row.interactivity > peakInter.interactivity) peakInter = row;
    if (row.ttft_p50_ms < minTtft) minTtft = row.ttft_p50_ms;
    totalPreemptions += row.preemptions;
  }

  return {
    peakTotPerGpu: peakTot.tot_tok_s_gpu,
    peakTotConcurrency: peakTot.concurrency,
    peakInteractivity: peakInter.interactivity,
    peakInteractivityConcurrency: peakInter.concurrency,
    minTtftMs: minTtft,
    totalPreemptions,
  };
}

/**
 * Serialize 4-layer modes into the exact CLI string expected by `orchestrator`.
 */
export function serializeModesString(modes: ModuleModes): string {
  return [
    `framework_graph=${modes.framework_graph}`,
    `kernel_isa=${modes.kernel_isa}`,
    `microarch=${modes.microarch}`,
    `serving=${modes.serving}`,
  ].join(',');
}
