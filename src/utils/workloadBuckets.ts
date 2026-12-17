import type { WorkloadBucket } from '../types';
import { INDUSTRY_WORKLOAD_BUCKETS } from './hwPresets';

export const ISL_MIN = 64;
export const ISL_MAX = 131072;
export const OSL_MIN = 16;
export const OSL_MAX = 32768;
export const MAX_WORKLOAD_BUCKETS = 6;

/**
 * Exact, non-rounding token-length formatter.
 * Only abbreviates exact multiples of 1024 (e.g. 1024 -> "1K", 8192 -> "8K");
 * all other values render verbatim (e.g. 512 -> "512", 1536 -> "1536") so values
 * like 512 or 256 are never misrounded into "1K" or "0K".
 */
export function formatSeqLen(tokens: number): string {
  if (!Number.isFinite(tokens) || tokens <= 0) return '—';
  const rounded = Math.round(tokens);
  if (rounded >= 1024 && rounded % 1024 === 0) {
    return `${rounded / 1024}K`;
  }
  return String(rounded);
}

export function formatBucketShort(isl: number, osl: number): string {
  return `${formatSeqLen(isl)}/${formatSeqLen(osl)}`;
}

export function findMatchingIndustryBucket(isl: number, osl: number): WorkloadBucket | undefined {
  return INDUSTRY_WORKLOAD_BUCKETS.find((b) => b.isl === isl && b.osl === osl);
}

export function isIndustryBucket(bucket: WorkloadBucket): boolean {
  return INDUSTRY_WORKLOAD_BUCKETS.some(
    (ib) => ib.id === bucket.id && ib.isl === bucket.isl && ib.osl === bucket.osl
  );
}

/**
 * Resolve an (isl, osl) pair to its canonical industry preset bucket if it matches
 * one exactly, or otherwise to a clean custom bucket with a distinct id and label.
 */
export function resolveWorkloadBucket(isl: number, osl: number): WorkloadBucket {
  const preset = findMatchingIndustryBucket(isl, osl);
  if (preset) {
    return { ...preset };
  }
  return {
    id: `custom_${isl}_${osl}`,
    label: `Custom (${formatSeqLen(isl)} / ${formatSeqLen(osl)})`,
    isl,
    osl,
  };
}

/**
 * Update the primary (index 0) workload bucket when ISL/OSL is changed directly
 * (via L4 inputs or CLI flags), ensuring industry preset IDs are never mutated
 * in place with mismatched values and duplicate (isl, osl) entries are collapsed.
 */
export function syncPrimaryIslOsl(
  prevBuckets: WorkloadBucket[] | undefined,
  nextIsl: number,
  nextOsl: number
): WorkloadBucket[] {
  const updatedPrimary = resolveWorkloadBucket(nextIsl, nextOsl);
  const rest = (prevBuckets ?? []).slice(1).filter(
    (b) => !(b.isl === updatedPrimary.isl && b.osl === updatedPrimary.osl)
  );
  return [updatedPrimary, ...rest];
}

export interface CustomBucketParseResult {
  ok: boolean;
  bucket?: WorkloadBucket;
  error?: string;
}

export function parseCustomBucketInput(
  islRaw: string,
  oslRaw: string,
  existingBuckets: WorkloadBucket[]
): CustomBucketParseResult {
  const islTrim = islRaw.trim();
  const oslTrim = oslRaw.trim();
  if (!islTrim || !oslTrim) {
    return { ok: false, error: 'Enter both Custom ISL and Custom OSL.' };
  }
  if (!/^\d+$/.test(islTrim) || !/^\d+$/.test(oslTrim)) {
    return { ok: false, error: 'ISL and OSL must be positive integers.' };
  }
  const isl = Number.parseInt(islTrim, 10);
  const osl = Number.parseInt(oslTrim, 10);
  if (isl < ISL_MIN || isl > ISL_MAX) {
    return { ok: false, error: `ISL must be between ${ISL_MIN} and ${ISL_MAX.toLocaleString()}.` };
  }
  if (osl < OSL_MIN || osl > OSL_MAX) {
    return { ok: false, error: `OSL must be between ${OSL_MIN} and ${OSL_MAX.toLocaleString()}.` };
  }
  if (existingBuckets.length >= MAX_WORKLOAD_BUCKETS) {
    return { ok: false, error: `Maximum ${MAX_WORKLOAD_BUCKETS} buckets per sweep.` };
  }
  if (existingBuckets.some((b) => b.isl === isl && b.osl === osl)) {
    return { ok: false, error: `${isl}/${osl} is already selected.` };
  }
  return { ok: true, bucket: resolveWorkloadBucket(isl, osl) };
}
