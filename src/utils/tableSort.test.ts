import assert from 'node:assert/strict';
import test from 'node:test';
import { formatCompactCount, formatGridBlockSummary, sortRows, toggleSort } from './tableSort';

test('toggleSort cycles defaultDir -> opposite -> null', () => {
  const s1 = toggleSort(null, 'latency', 'desc');
  assert.deepEqual(s1, { key: 'latency', dir: 'desc' });
  const s2 = toggleSort(s1, 'latency', 'desc');
  assert.deepEqual(s2, { key: 'latency', dir: 'asc' });
  const s3 = toggleSort(s2, 'latency', 'desc');
  assert.equal(s3, null);

  // Switching columns resets to new column's default direction
  const s4 = toggleSort(s1, 'name', 'asc');
  assert.deepEqual(s4, { key: 'name', dir: 'asc' });
});

test('sortRows sorts numbers, strings, booleans, and keeps null/undefined at bottom', () => {
  const rows = [
    { name: 'op_10', latency: 42.5, flag: false },
    { name: 'op_2', latency: null as number | null, flag: true },
    { name: 'op_1', latency: 10.0, flag: true },
    { name: 'op_3', latency: 95.2, flag: false },
  ];
  const accessors = {
    name: (r: (typeof rows)[number]) => r.name,
    latency: (r: (typeof rows)[number]) => r.latency,
    flag: (r: (typeof rows)[number]) => r.flag,
  };

  const byLatDesc = sortRows(rows, { key: 'latency', dir: 'desc' }, accessors);
  assert.deepEqual(
    byLatDesc.map((r) => r.name),
    ['op_3', 'op_10', 'op_1', 'op_2']
  );

  const byLatAsc = sortRows(rows, { key: 'latency', dir: 'asc' }, accessors);
  assert.deepEqual(
    byLatAsc.map((r) => r.name),
    ['op_1', 'op_10', 'op_3', 'op_2']
  );

  const byNameAsc = sortRows(rows, { key: 'name', dir: 'asc' }, accessors);
  assert.deepEqual(
    byNameAsc.map((r) => r.name),
    ['op_1', 'op_2', 'op_3', 'op_10']
  );
});

test('formatGridBlockSummary and formatCompactCount format L3 launch geometry cleanly', () => {
  assert.equal(
    formatGridBlockSummary({
      grid: [1, 12, 8],
      block: [256, 1, 1],
      threads_per_block: 256,
      total_blocks: 96,
      total_threads: 24576,
      wavefront_size: 64,
      waves_per_block: 4,
      source: 'l3_framework_graph',
    }),
    'G(1,12,8) × B(256)'
  );
  assert.equal(formatCompactCount(24576), '24.6K');
  assert.equal(formatCompactCount(1_500_000), '1.50M');
});
