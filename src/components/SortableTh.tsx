import React from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown } from 'lucide-react';
import type { SortDirection, SortState } from '../utils/tableSort';

interface SortableThProps<K extends string> {
  label: string;
  sortKey: K;
  sort: SortState<K> | null;
  onSort: (key: K, defaultDir?: SortDirection) => void;
  defaultDir?: SortDirection;
  align?: 'left' | 'right' | 'center';
  className?: string;
  title?: string;
}

export function SortableTh<K extends string>({
  label,
  sortKey,
  sort,
  onSort,
  defaultDir = 'desc',
  align = 'left',
  className = '',
  title,
}: SortableThProps<K>) {
  const active = sort?.key === sortKey;
  const ariaSort: 'ascending' | 'descending' | 'none' = active
    ? sort!.dir === 'asc'
      ? 'ascending'
      : 'descending'
    : 'none';
  const justify =
    align === 'right' ? 'justify-end' : align === 'center' ? 'justify-center' : 'justify-start';
  const textAlign =
    align === 'right' ? 'text-right' : align === 'center' ? 'text-center' : 'text-left';

  return (
    <th
      aria-sort={ariaSort}
      className={`select-none ${textAlign} ${className}`}
      title={title ?? `Sort by ${label}`}
    >
      <button
        type="button"
        onClick={() => onSort(sortKey, defaultDir)}
        className={`inline-flex items-center gap-1 ${justify} w-full font-semibold transition-colors hover:text-slate-900 focus:outline-none focus-visible:underline ${
          active ? 'text-slate-950' : 'text-inherit'
        }`}
      >
        <span>{label}</span>
        {active ? (
          sort!.dir === 'asc' ? (
            <ArrowUp className="w-3 h-3 text-blue-600 shrink-0" />
          ) : (
            <ArrowDown className="w-3 h-3 text-blue-600 shrink-0" />
          )
        ) : (
          <ArrowUpDown className="w-3 h-3 text-slate-300 shrink-0" />
        )}
      </button>
    </th>
  );
}
