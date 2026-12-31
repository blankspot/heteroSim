import type {
  FrameworkBundleOpPreview,
  LockstepKernelSummary,
  LockstepLayerReport,
} from '../types';

export type LockstepLayerSectionKey = 'moe' | 'dense' | 'tail' | 'mtp';

export interface LockstepBucketOption {
  key: string;
  phase: 'decode' | 'prefill';
  batchTokens: number;
  kvLen: number;
  label: string;
  shortLabel: string;
  report: LockstepLayerReport;
}

export interface LockstepDagNodeMatch {
  kernels: LockstepKernelSummary[];
  primaryKernel: LockstepKernelSummary | null;
  medianDurUs: number;
  maxDurUs: number;
  cycles: number;
  arrivalSkewUs: number;
  stallEventUsAvg: number;
  l2MallHitRatePct: number | null;
  coSource: string;
  isFusedInto?: string;
  isCompositeProxy?: boolean;
}

export interface LockstepSectionSummary {
  layerKind: LockstepLayerSectionKey;
  kernelCount: number;
  realCoCount: number;
  sumMedianUs: number;
  sumMaxUs: number;
  totalCycles: number;
  commMedianUs: number;
  computeMedianUs: number;
  weightedCacheHitPct: number | null;
  dominantCategory: 'comm' | 'compute';
  dominantCategoryPct: number;
}

function normalizePhase(raw: string | undefined): 'decode' | 'prefill' {
  return String(raw || '').toLowerCase().trim() === 'prefill' ? 'prefill' : 'decode';
}

export function buildLockstepBucketKey(report: Pick<LockstepLayerReport, 'phase' | 'batch_tokens' | 'kv_len'>): string {
  const ph = normalizePhase(report.phase);
  const bt = Math.max(0, Math.round(Number(report.batch_tokens || 0)));
  const kv = Math.max(0, Math.round(Number(report.kv_len || 0)));
  return `${ph}:${bt}:${kv}`;
}

/**
 * Collect all distinct (phase, batch_tokens, kv_len) lockstep reports from a root report
 * (supporting `buckets[]`, `phases{}`, and single-phase reports), ordered Decode (desc tokens)
 * followed by Prefill (desc tokens).
 */
export function collectLockstepOptions(
  rootReport: LockstepLayerReport | null | undefined
): LockstepBucketOption[] {
  if (!rootReport) return [];
  const byKey = new Map<string, LockstepLayerReport>();

  const register = (rep: LockstepLayerReport | null | undefined) => {
    if (!rep || !Array.isArray(rep.kernels) || rep.kernels.length === 0) return;
    const key = buildLockstepBucketKey(rep);
    if (!byKey.has(key)) {
      byKey.set(key, rep);
    }
  };

  if (Array.isArray(rootReport.buckets)) {
    for (const b of rootReport.buckets) register(b);
  }
  if (rootReport.phases && typeof rootReport.phases === 'object') {
    for (const phRep of Object.values(rootReport.phases)) register(phRep);
  }
  register(rootReport);

  const sorted = Array.from(byKey.entries()).sort(([, a], [, b]) => {
    const pa = normalizePhase(a.phase) === 'decode' ? 0 : 1;
    const pb = normalizePhase(b.phase) === 'decode' ? 0 : 1;
    if (pa !== pb) return pa - pb;
    const ta = Number(a.batch_tokens || 0);
    const tb = Number(b.batch_tokens || 0);
    if (tb !== ta) return tb - ta;
    return Number(b.kv_len || 0) - Number(a.kv_len || 0);
  });

  // Check if same (phase, batch_tokens) appears with different kv_len so we disambiguate labels only when needed
  const phaseTokCounts = new Map<string, number>();
  for (const [, rep] of sorted) {
    const ptKey = `${normalizePhase(rep.phase)}:${Math.round(Number(rep.batch_tokens || 0))}`;
    phaseTokCounts.set(ptKey, (phaseTokCounts.get(ptKey) ?? 0) + 1);
  }

  return sorted.map(([key, rep]) => {
    const ph = normalizePhase(rep.phase);
    const phLabel = ph === 'prefill' ? 'Prefill' : 'Decode';
    const bt = Math.max(0, Math.round(Number(rep.batch_tokens || 0)));
    const kv = Math.max(0, Math.round(Number(rep.kv_len || 0)));
    const ptKey = `${ph}:${bt}`;
    const needKv = (phaseTokCounts.get(ptKey) ?? 0) > 1 && kv > 0;
    const label =
      bt > 0
        ? needKv
          ? `${phLabel} · ${bt} tok (KV ${kv})`
          : `${phLabel} · ${bt} tok`
        : phLabel;
    const shortLabel = bt > 0 ? `${phLabel} ${bt}` : phLabel;
    return {
      key,
      phase: ph,
      batchTokens: bt,
      kvLen: kv,
      label,
      shortLabel,
      report: rep,
    };
  });
}

export function stripLockstepKernelPrefix(kernelName: string): string {
  const s = (kernelName || '').trim();
  if (/^L\d+_/i.test(s)) {
    return s.replace(/^L\d+_/i, '');
  }
  if (/^tail_/i.test(s)) {
    return s.replace(/^tail_/i, '');
  }
  if (/^mtp_mtp_/i.test(s)) {
    return s.replace(/^mtp_/i, '');
  }
  if (/^mtp_/i.test(s)) {
    return s.replace(/^mtp_/i, '');
  }
  return s;
}

export function computeLockstepKernelCycles(
  kernel: LockstepKernelSummary,
  report: LockstepLayerReport
): number {
  const recs = report.records;
  if (Array.isArray(recs) && recs.length > 0) {
    const cycs = recs
      .filter((r) => r.kernel_idx === kernel.index)
      .map((r) => {
        if (typeof r.dur_cycles === 'number' && r.dur_cycles > 0) return r.dur_cycles;
        if (typeof r.end_cycle === 'number' && typeof r.start_cycle === 'number') {
          return Math.max(0, r.end_cycle - r.start_cycle);
        }
        return 0;
      })
      .filter((c) => c > 0)
      .sort((a, b) => a - b);
    if (cycs.length > 0) {
      return Math.round(cycs[Math.floor(cycs.length / 2)]);
    }
  }
  const freqGhz = Math.max(0.1, Number(report.effective_freq_ghz || report.freq_ghz || 2.1));
  const durUs = Math.max(0, Number(kernel.median_dur_us || kernel.max_dur_us || 0));
  return Math.round(durUs * freqGhz * 1000);
}

function aggregateMatchedKernels(
  matched: LockstepKernelSummary[],
  report: LockstepLayerReport,
  extra?: Partial<LockstepDagNodeMatch>
): LockstepDagNodeMatch {
  if (matched.length === 0) {
    return {
      kernels: [],
      primaryKernel: null,
      medianDurUs: 0,
      maxDurUs: 0,
      cycles: 0,
      arrivalSkewUs: 0,
      stallEventUsAvg: 0,
      l2MallHitRatePct: null,
      coSource: '',
      ...extra,
    };
  }
  // Prefer the non-helper kernel (no `__metadata`/`__reduce`) or the longest kernel as primary
  const primary =
    matched.find((k) => !k.name.includes('__')) ??
    [...matched].sort((a, b) => (b.median_dur_us || 0) - (a.median_dur_us || 0))[0];
  const medianDurUs = matched.reduce((acc, k) => acc + Math.max(0, Number(k.median_dur_us || 0)), 0);
  const maxDurUs = matched.reduce((acc, k) => acc + Math.max(0, Number(k.max_dur_us || 0)), 0);
  const cycles = matched.reduce((acc, k) => acc + computeLockstepKernelCycles(k, report), 0);
  const arrivalSkewUs = matched.reduce((mx, k) => Math.max(mx, Number(k.arrival_skew_us || 0)), 0);
  const stallEventUsAvg = matched.reduce((acc, k) => acc + Math.max(0, Number(k.stall_event_us_avg || 0)), 0);

  let hitWeightedNum = 0;
  let hitWeightedDen = 0;
  for (const k of matched) {
    const h = k.l2_mall_hit_rate_pct;
    if (typeof h === 'number' && Number.isFinite(h)) {
      const w = Math.max(0.01, Number(k.median_dur_us || k.max_dur_us || 0));
      hitWeightedNum += h * w;
      hitWeightedDen += w;
    }
  }
  return {
    kernels: matched,
    primaryKernel: primary,
    medianDurUs,
    maxDurUs,
    cycles,
    arrivalSkewUs,
    stallEventUsAvg,
    l2MallHitRatePct: hitWeightedDen > 0 ? hitWeightedNum / hitWeightedDen : null,
    coSource: primary.co_source || '',
    ...extra,
  };
}

/**
 * Align L3 DAG operators in a given layer section (`moe` / `dense` / `tail` / `mtp`) 1-to-1
 * against the real executed kernels in the active multi-GPU `LockstepLayerReport`.
 */
export function matchLockstepForDagOps(
  ops: readonly FrameworkBundleOpPreview[],
  lockstepReport: LockstepLayerReport | null | undefined,
  layerKind: LockstepLayerSectionKey
): Map<number, LockstepDagNodeMatch> {
  const result = new Map<number, LockstepDagNodeMatch>();
  if (!lockstepReport || !Array.isArray(lockstepReport.kernels) || lockstepReport.kernels.length === 0) {
    return result;
  }

  const sectionKernels = lockstepReport.kernels.filter((k) => {
    const lk = String(k.layer_kind || '').toLowerCase().trim();
    return lk === layerKind;
  });
  if (sectionKernels.length === 0) {
    return result;
  }

  // Group kernels by stripped base name (splitting off `__substage` suffixes like `__metadata` / `__reduce`)
  interface KernelGroup {
    baseLow: string;
    kernels: LockstepKernelSummary[];
  }
  const groupsByBase = new Map<string, KernelGroup[]>();
  const usedKernelIndices = new Set<number>();

  // Build ordered occurrence groups so repeated ops (e.g. torch_cat x2, torch_slice_assign x3) stay distinct
  let i = 0;
  while (i < sectionKernels.length) {
    const k = sectionKernels[i];
    const stripped = stripLockstepKernelPrefix(k.name).toLowerCase();
    const baseLow = stripped.includes('__') ? stripped.split('__')[0] : stripped;
    // Collect contiguous sub-kernels sharing the same `__` family (e.g. mla_core_attention__metadata, mla_core_attention, mla_core_attention__reduce)
    const family: LockstepKernelSummary[] = [k];
    let j = i + 1;
    while (j < sectionKernels.length) {
      const nextK = sectionKernels[j];
      const nextStripped = stripLockstepKernelPrefix(nextK.name).toLowerCase();
      const nextBase = nextStripped.includes('__') ? nextStripped.split('__')[0] : nextStripped;
      const isFamilyExtension =
        nextBase === baseLow &&
        (stripped.includes('__') || nextStripped.includes('__'));
      if (!isFamilyExtension) break;
      family.push(nextK);
      j += 1;
    }
    const list = groupsByBase.get(baseLow) ?? [];
    list.push({ baseLow, kernels: family });
    groupsByBase.set(baseLow, list);
    i = j;
  }

  const consumedCounts = new Map<string, number>();
  const takeGroup = (baseLow: string): LockstepKernelSummary[] | null => {
    const list = groupsByBase.get(baseLow);
    if (!list || list.length === 0) return null;
    const idx = consumedCounts.get(baseLow) ?? 0;
    if (idx >= list.length) return null;
    consumedCounts.set(baseLow, idx + 1);
    const chosen = list[idx].kernels;
    for (const ck of chosen) usedKernelIndices.add(ck.index);
    return chosen;
  };

  // Pass 1: exact base-name match (respecting occurrence order)
  ops.forEach((op, opIdx) => {
    const nameLow = (op.name || '').trim().toLowerCase();
    if (!nameLow) return;
    if (nameLow === 'mtp_decoder_layer_proxy') return; // handled in Pass 2 as composite proxy

    const candidates = [nameLow];
    if (nameLow.startsWith('mtp_')) {
      candidates.push(nameLow.slice(4));
    }
    for (const cand of candidates) {
      const hit = takeGroup(cand);
      if (hit) {
        result.set(opIdx, aggregateMatchedKernels(hit, lockstepReport));
        return;
      }
    }
  });

  // Pass 2: composite proxies, compact template aliases (when non-image fallback template was used), & fused 1-stage MoE
  const takeUnusedByBase = (baseLow: string): LockstepKernelSummary[] | null => {
    const hit = takeGroup(baseLow);
    return hit;
  };

  ops.forEach((op, opIdx) => {
    if (result.has(opIdx)) return;
    const nameLow = (op.name || '').trim().toLowerCase();
    const opTypeLow = (op.op_type || '').trim().toLowerCase();

    if (layerKind === 'mtp' && nameLow === 'mtp_decoder_layer_proxy') {
      const remaining = sectionKernels.filter((k) => !usedKernelIndices.has(k.index));
      if (remaining.length > 0) {
        for (const rk of remaining) usedKernelIndices.add(rk.index);
        result.set(
          opIdx,
          aggregateMatchedKernels(remaining, lockstepReport, { isCompositeProxy: true })
        );
      }
      return;
    }

    // Compact template fallback: mla_core_attention -> mla_attention
    if (nameLow === 'mla_core_attention' || opTypeLow === 'mla_attn') {
      const hit = takeUnusedByBase('mla_attention');
      if (hit) {
        result.set(opIdx, aggregateMatchedKernels(hit, lockstepReport));
        return;
      }
    }

    // Compact template fallback: aiter_fmoe_fp8_stage1 / fmoe -> moe_grouped_gemm
    if (
      (nameLow.includes('fmoe') && !nameLow.includes('stage2')) ||
      opTypeLow === 'fmoe'
    ) {
      const hit = takeUnusedByBase('moe_grouped_gemm');
      if (hit) {
        result.set(opIdx, aggregateMatchedKernels(hit, lockstepReport));
        return;
      }
    }

    // Compact template fallback: q_a_proj / fused_qkv_a_proj_with_mqa -> mla_qkv_gemm
    if (nameLow === 'q_a_proj' || nameLow === 'fused_qkv_a_proj_with_mqa' || nameLow === 'qkv_proj') {
      const hit = takeUnusedByBase('mla_qkv_gemm');
      if (hit) {
        result.set(opIdx, aggregateMatchedKernels(hit, lockstepReport));
        return;
      }
    }

    // Compact template fallback: dense_gate_up_proj -> dense_ffn_gemm
    if (nameLow === 'dense_gate_up_proj' || nameLow === 'gate_up_proj') {
      const hit = takeUnusedByBase('dense_ffn_gemm');
      if (hit) {
        result.set(opIdx, aggregateMatchedKernels(hit, lockstepReport));
        return;
      }
    }

    // Fused 1-stage FMoE (`g1u1` executes stage1+stage2 in one fused kernel `aiter_fmoe_fp8_stage1` or `moe_grouped_gemm`)
    if (nameLow.includes('fmoe') && (nameLow.includes('stage2') || opTypeLow === 'fmoe_s2')) {
      const stage1Kernel = sectionKernels.find((k) => {
        const kl = k.name.toLowerCase();
        return (
          (kl.includes('fmoe') && !kl.includes('stage2')) ||
          kl.includes('moe_grouped_gemm')
        );
      });
      if (stage1Kernel) {
        result.set(opIdx, {
          kernels: [],
          primaryKernel: stage1Kernel,
          medianDurUs: 0,
          maxDurUs: 0,
          cycles: 0,
          arrivalSkewUs: 0,
          stallEventUsAvg: 0,
          l2MallHitRatePct: stage1Kernel.l2_mall_hit_rate_pct ?? null,
          coSource: stage1Kernel.co_source || '',
          isFusedInto: stripLockstepKernelPrefix(stage1Kernel.name),
        });
      }
    }
  });

  return result;
}

export function computeLockstepSectionSummary(
  report: LockstepLayerReport | null | undefined,
  layerKind: LockstepLayerSectionKey
): LockstepSectionSummary | null {
  if (!report || !Array.isArray(report.kernels) || report.kernels.length === 0) return null;
  const sectionKernels = report.kernels.filter(
    (k) => String(k.layer_kind || '').toLowerCase().trim() === layerKind
  );
  if (sectionKernels.length === 0) return null;

  let sumMedianUs = 0;
  let sumMaxUs = 0;
  let totalCycles = 0;
  let commMedianUs = 0;
  let computeMedianUs = 0;
  let realCoCount = 0;
  let hitNum = 0;
  let hitDen = 0;

  for (const k of sectionKernels) {
    const med = Math.max(0, Number(k.median_dur_us || 0));
    const mx = Math.max(0, Number(k.max_dur_us || 0));
    sumMedianUs += med;
    sumMaxUs += mx;
    totalCycles += computeLockstepKernelCycles(k, report);
    if (k.role === 'comm' || String(k.op_type || '').toLowerCase().startsWith('comm_')) {
      commMedianUs += med;
    } else {
      computeMedianUs += med;
    }
    if (k.co_source && k.co_source.toLowerCase().endsWith('.co')) {
      realCoCount += 1;
    }
    if (typeof k.l2_mall_hit_rate_pct === 'number' && Number.isFinite(k.l2_mall_hit_rate_pct)) {
      const w = Math.max(0.01, med || mx);
      hitNum += k.l2_mall_hit_rate_pct * w;
      hitDen += w;
    }
  }

  const denom = Math.max(0.001, sumMedianUs);
  const dominantCategory: 'comm' | 'compute' = commMedianUs >= computeMedianUs ? 'comm' : 'compute';
  const dominantCategoryPct = (Math.max(commMedianUs, computeMedianUs) / denom) * 100;

  return {
    layerKind,
    kernelCount: sectionKernels.length,
    realCoCount,
    sumMedianUs,
    sumMaxUs,
    totalCycles,
    commMedianUs,
    computeMedianUs,
    weightedCacheHitPct: hitDen > 0 ? hitNum / hitDen : null,
    dominantCategory,
    dominantCategoryPct,
  };
}
