import test from 'node:test';
import assert from 'node:assert/strict';
import { computeCfgLayout, filterCfgGraph } from './cfgLayout';
import type { KernelCfgBlock, KernelCfgEdge } from '../types';

function makeBlock(
  idx: number,
  overrides: Partial<KernelCfgBlock> = {},
): KernelCfgBlock {
  return {
    id: `bb_${idx}`,
    idx,
    label: idx === 0 ? 'entry' : `bb_${idx * 16}`,
    aliases: [],
    start_pc: `0x${(idx * 16).toString(16).padStart(4, '0')}`,
    end_pc: `0x${(idx * 16 + 12).toString(16).padStart(4, '0')}`,
    start_pc_int: idx * 16,
    end_pc_int: idx * 16 + 12,
    inst_count: 10,
    inst_mix: { MFMA: 4, VMEM: 2, LDS: 1, ALU: 2, SALU: 0, SYNC: 1, CTRL: 0, OTHER: 0 },
    weighted_cost: 100,
    in_primary_loop: false,
    is_entry: idx === 0,
    is_exit: false,
    is_loop_header: false,
    is_loop_latch: false,
    terminator: {
      kind: 'fallthrough',
      target_label: '',
      target_block_id: '',
      trip: 0,
      prob: 1,
      is_exit_guard: false,
      div: false,
    },
    sample_ops: [],
    ops_truncated: false,
    est_exec_count: 1,
    est_cycle_share_pct: 10,
    est_cycles: 1000,
    ...overrides,
  };
}

function makeEdge(
  id: string,
  srcIdx: number,
  dstIdx: number,
  overrides: Partial<KernelCfgEdge> = {},
): KernelCfgEdge {
  return {
    id,
    src: `bb_${srcIdx}`,
    dst: `bb_${dstIdx}`,
    src_idx: srcIdx,
    dst_idx: dstIdx,
    kind: 'fallthrough',
    label: '',
    prob: 1,
    trip: 0,
    is_back_edge: false,
    est_traversals: 1,
    ...overrides,
  };
}

test('computeCfgLayout handles empty block array gracefully', () => {
  const layout = computeCfgLayout([], []);
  assert.equal(layout.nodes.length, 0);
  assert.equal(layout.edges.length, 0);
  assert.equal(layout.rankCount, 0);
});

test('computeCfgLayout ranks diamond + loop CFG acyclically without overlapping nodes', () => {
  const blocks: KernelCfgBlock[] = [
    makeBlock(0, { is_entry: true }),
    makeBlock(1, { is_loop_header: true, in_primary_loop: true, est_exec_count: 9 }),
    makeBlock(2, { in_primary_loop: true, est_exec_count: 4.5 }),
    makeBlock(3, { in_primary_loop: true, est_exec_count: 4.5 }),
    makeBlock(4, { is_loop_latch: true, in_primary_loop: true, est_exec_count: 9 }),
    makeBlock(5, { is_exit: true, est_exec_count: 1 }),
  ];

  const edges: KernelCfgEdge[] = [
    makeEdge('e0', 0, 1),
    makeEdge('e1', 1, 2, { kind: 'branch_taken', label: 'p=0.50', prob: 0.5 }),
    makeEdge('e2', 1, 3, { kind: 'fallthrough', label: 'p=0.50', prob: 0.5 }),
    makeEdge('e3', 2, 4),
    makeEdge('e4', 3, 4),
    makeEdge('e5', 4, 1, { kind: 'loop_back', label: 'loop ×8', trip: 8, is_back_edge: true }),
    makeEdge('e6', 4, 5, { kind: 'fallthrough', label: 'exit loop' }),
    makeEdge('e7', 0, 5, { kind: 'exit_guard', label: 'guard p=0', prob: 0 }),
  ];

  const layout = computeCfgLayout(blocks, edges);
  assert.equal(layout.nodes.length, 6);
  assert.equal(layout.edges.length, 8);
  assert.equal(layout.rankCount, 5);

  // bb_2 and bb_3 should share rank 2 and not overlap horizontally
  const n2 = layout.nodes.find((n) => n.block.id === 'bb_2')!;
  const n3 = layout.nodes.find((n) => n.block.id === 'bb_3')!;
  assert.equal(n2.rank, n3.rank);
  assert.ok(Math.abs(n2.x - n3.x) >= n2.width, 'Sibling blocks in same rank must not overlap');

  // Every pair of nodes must have non-overlapping bounding boxes
  for (let i = 0; i < layout.nodes.length; i++) {
    for (let j = i + 1; j < layout.nodes.length; j++) {
      const a = layout.nodes[i];
      const b = layout.nodes[j];
      const overlapX = a.x < b.x + b.width && a.x + a.width > b.x;
      const overlapY = a.y < b.y + b.height && a.y + a.height > b.y;
      assert.equal(overlapX && overlapY, false, `Nodes ${a.block.id} and ${b.block.id} overlapped`);
    }
  }

  // Back-edge should route through left gutter (labelX < min node x)
  const backEdgeLayout = layout.edges.find((le) => le.edge.id === 'e5')!;
  const minNodeX = Math.min(...layout.nodes.map((n) => n.x));
  assert.ok(backEdgeLayout.labelX < minNodeX, 'Loop back-edge should route in left gutter');

  // Long skip edge e7 (rank 0 -> rank 4) should be flagged as long skip in right gutter
  const skipEdgeLayout = layout.edges.find((le) => le.edge.id === 'e7')!;
  assert.equal(skipEdgeLayout.isLongSkip, true);
  const maxNodeRight = Math.max(...layout.nodes.map((n) => n.x + n.width));
  assert.ok(skipEdgeLayout.labelX >= maxNodeRight, 'Long skip edge should route in right gutter');
});

test('filterCfgGraph isolates primary loop with entry predecessor and exit successor', () => {
  const blocks: KernelCfgBlock[] = [
    makeBlock(0, { is_entry: true }),
    makeBlock(1, { in_primary_loop: false }),
    makeBlock(2, { in_primary_loop: true, is_loop_header: true }),
    makeBlock(3, { in_primary_loop: true, is_loop_latch: true }),
    makeBlock(4, { in_primary_loop: false }),
    makeBlock(5, { is_exit: true }),
  ];
  const edges: KernelCfgEdge[] = [
    makeEdge('e0', 0, 1),
    makeEdge('e1', 1, 2),
    makeEdge('e2', 2, 3),
    makeEdge('e3', 3, 2, { kind: 'loop_back', is_back_edge: true }),
    makeEdge('e4', 3, 4),
    makeEdge('e5', 4, 5),
  ];

  const filtered = filterCfgGraph(blocks, edges, 'primary_loop');
  const ids = filtered.blocks.map((b) => b.id);
  assert.deepEqual(ids, ['bb_1', 'bb_2', 'bb_3', 'bb_4']);
  assert.equal(filtered.edges.length, 4);
});
