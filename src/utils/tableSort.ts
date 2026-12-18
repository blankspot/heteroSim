import type { LaunchGeometry } from '../types';

export type SortDirection = 'asc' | 'desc';

export interface SortState<K extends string = string> {
  key: K;
  dir: SortDirection;
}

export type SortValue = string | number | boolean | null | undefined;

export function toggleSort<K extends string>(
  current: SortState<K> | null,
  key: K,
  defaultDir: SortDirection = 'desc'
): SortState<K> | null {
  if (!current || current.key !== key) {
    return { key, dir: defaultDir };
  }
  if (current.dir === defaultDir) {
    return { key, dir: defaultDir === 'desc' ? 'asc' : 'desc' };
  }
  return null;
}

function compareSortValues(a: SortValue, b: SortValue): number {
  const aEmpty = a === null || a === undefined || (typeof a === 'number' && Number.isNaN(a));
  const bEmpty = b === null || b === undefined || (typeof b === 'number' && Number.isNaN(b));
  if (aEmpty && bEmpty) return 0;
  if (aEmpty) return 1; // Always push nulls/undefined to bottom
  if (bEmpty) return -1;

  if (typeof a === 'number' && typeof b === 'number') {
    return a - b;
  }
  if (typeof a === 'boolean' && typeof b === 'boolean') {
    return Number(a) - Number(b);
  }
  return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: 'base' });
}

export function sortRows<T, K extends string>(
  rows: readonly T[],
  sort: SortState<K> | null,
  accessors: Record<K, (row: T) => SortValue>
): T[] {
  if (!sort) return [...rows];
  const getter = accessors[sort.key];
  if (!getter) return [...rows];
  const dirSign = sort.dir === 'asc' ? 1 : -1;
  return rows
    .map((item, idx) => ({ item, idx, val: getter(item) }))
    .sort((a, b) => {
      const aEmpty =
        a.val === null || a.val === undefined || (typeof a.val === 'number' && Number.isNaN(a.val));
      const bEmpty =
        b.val === null || b.val === undefined || (typeof b.val === 'number' && Number.isNaN(b.val));
      if (aEmpty && bEmpty) return a.idx - b.idx;
      if (aEmpty) return 1;
      if (bEmpty) return -1;
      const cmp = compareSortValues(a.val, b.val);
      if (cmp !== 0) return cmp * dirSign;
      return a.idx - b.idx;
    })
    .map((x) => x.item);
}

export function formatGridBlockSummary(geom?: LaunchGeometry | null): string {
  if (!geom) return '—';
  const [gx, gy, gz] = geom.grid;
  const [bx, by, bz] = geom.block;
  const gridStr = gz > 1 ? `(${gx},${gy},${gz})` : gy > 1 ? `(${gx},${gy})` : `(${gx})`;
  const blkStr = bz > 1 ? `(${bx},${by},${bz})` : by > 1 ? `(${bx},${by})` : `(${bx})`;
  return `G${gridStr} × B${blkStr}`;
}

export function formatCompactCount(n: number | undefined | null): string {
  if (n === undefined || n === null || !Number.isFinite(n)) return '—';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}K`;
  return n.toLocaleString();
}
