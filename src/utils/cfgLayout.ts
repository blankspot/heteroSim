import type { CfgFilterMode, KernelCfgBlock, KernelCfgEdge } from '../types';

export interface CfgLayoutNode {
  block: KernelCfgBlock;
  rank: number;
  col: number;
  x: number;
  y: number;
  width: number;
  height: number;
  cx: number;
  cy: number;
}

export interface CfgLayoutEdge {
  edge: KernelCfgEdge;
  path: string;
  labelX: number;
  labelY: number;
  isLongSkip: boolean;
}

export interface CfgLayoutResult {
  nodes: CfgLayoutNode[];
  edges: CfgLayoutEdge[];
  width: number;
  height: number;
  rankCount: number;
}

export interface CfgLayoutOptions {
  nodeWidth?: number;
  nodeHeight?: number;
  colGap?: number;
  rowGap?: number;
  leftGutterBase?: number;
  rightGutterBase?: number;
  padY?: number;
}

export function filterCfgGraph(
  blocks: KernelCfgBlock[],
  edges: KernelCfgEdge[],
  filterMode: CfgFilterMode,
): { blocks: KernelCfgBlock[]; edges: KernelCfgEdge[] } {
  if (filterMode === 'all' || blocks.length === 0) {
    return { blocks, edges };
  }

  const keepIds = new Set<string>();
  if (filterMode === 'primary_loop') {
    const primaryIds = new Set(blocks.filter((b) => b.in_primary_loop).map((b) => b.id));
    if (primaryIds.size === 0) {
      return { blocks, edges };
    }
    for (const id of primaryIds) keepIds.add(id);
    // Include immediate predecessor(s) entering the loop and successor(s) exiting the loop
    for (const e of edges) {
      if (primaryIds.has(e.dst) && !primaryIds.has(e.src)) keepIds.add(e.src);
      if (primaryIds.has(e.src) && !primaryIds.has(e.dst)) keepIds.add(e.dst);
    }
  } else if (filterMode === 'hot_path') {
    for (const b of blocks) {
      if (b.is_entry || b.is_exit || b.in_primary_loop || b.est_exec_count >= 0.5 || b.est_cycle_share_pct >= 1.0) {
        keepIds.add(b.id);
      }
    }
    if (keepIds.size === 0) {
      return { blocks, edges };
    }
  }

  const filteredBlocks = blocks.filter((b) => keepIds.has(b.id));
  const filteredEdges = edges.filter((e) => keepIds.has(e.src) && keepIds.has(e.dst));
  return { blocks: filteredBlocks, edges: filteredEdges };
}

export function computeCfgLayout(
  blocks: KernelCfgBlock[],
  edges: KernelCfgEdge[],
  options: CfgLayoutOptions = {},
): CfgLayoutResult {
  if (blocks.length === 0) {
    return { nodes: [], edges: [], width: 400, height: 200, rankCount: 0 };
  }

  const nodeWidth = options.nodeWidth ?? 228;
  const nodeHeight = options.nodeHeight ?? 68;
  const colGap = options.colGap ?? 44;
  const rowGap = options.rowGap ?? 48;
  const padY = options.padY ?? 32;

  // Order blocks deterministically by original idx
  const ordered = [...blocks].sort((a, b) => a.idx - b.idx);
  const posById = new Map<string, number>();
  ordered.forEach((b, i) => posById.set(b.id, i));

  // Separate acyclic forward edges (strictly increasing order index) vs back-edges
  const forwardEdges: KernelCfgEdge[] = [];
  const backEdges: KernelCfgEdge[] = [];
  for (const e of edges) {
    const si = posById.get(e.src);
    const di = posById.get(e.dst);
    if (si === undefined || di === undefined) continue;
    if (e.is_back_edge || di <= si) {
      backEdges.push(e);
    } else {
      forwardEdges.push(e);
    }
  }

  // Compute longest-path rank for each node on the acyclic forward DAG
  const rankById = new Map<string, number>();
  for (const b of ordered) {
    rankById.set(b.id, 0);
  }
  const fwdOut = new Map<string, KernelCfgEdge[]>();
  const fwdIn = new Map<string, KernelCfgEdge[]>();
  for (const e of forwardEdges) {
    const outList = fwdOut.get(e.src) ?? [];
    outList.push(e);
    fwdOut.set(e.src, outList);
    const inList = fwdIn.get(e.dst) ?? [];
    inList.push(e);
    fwdIn.set(e.dst, inList);
  }

  for (const b of ordered) {
    const r = rankById.get(b.id) ?? 0;
    const outs = fwdOut.get(b.id) ?? [];
    for (const e of outs) {
      const prev = rankById.get(e.dst) ?? 0;
      if (r + 1 > prev) {
        rankById.set(e.dst, r + 1);
      }
    }
  }

  // Group blocks by rank
  const maxRank = Math.max(...Array.from(rankById.values()), 0);
  const ranks: KernelCfgBlock[][] = Array.from({ length: maxRank + 1 }, () => []);
  for (const b of ordered) {
    const r = rankById.get(b.id) ?? 0;
    ranks[r].push(b);
  }

  // Barycenter ordering sweep top-down to minimize edge crossings
  const colIndexById = new Map<string, number>();
  ranks[0]?.forEach((b, i) => colIndexById.set(b.id, i));
  for (let r = 1; r < ranks.length; r++) {
    const row = ranks[r];
    row.sort((a, b) => {
      const aIns = fwdIn.get(a.id) ?? [];
      const bIns = fwdIn.get(b.id) ?? [];
      const aAvg =
        aIns.length > 0
          ? aIns.reduce((acc, e) => acc + (colIndexById.get(e.src) ?? 0), 0) / aIns.length
          : a.idx;
      const bAvg =
        bIns.length > 0
          ? bIns.reduce((acc, e) => acc + (colIndexById.get(e.src) ?? 0), 0) / bIns.length
          : b.idx;
      if (Math.abs(aAvg - bAvg) > 1e-4) return aAvg - bAvg;
      return a.idx - b.idx;
    });
    row.forEach((b, i) => colIndexById.set(b.id, i));
  }

  // Compute gutter widths based on number of back-edges & long skip edges
  const longSkipEdges = forwardEdges.filter((e) => {
    const sr = rankById.get(e.src) ?? 0;
    const dr = rankById.get(e.dst) ?? 0;
    return dr - sr > 1;
  });

  const leftLaneStep = 34;
  const rightLaneStep = 24;
  const leftGutter = Math.max(options.leftGutterBase ?? 84, 56 + backEdges.length * leftLaneStep);
  const rightGutter = Math.max(options.rightGutterBase ?? 72, 48 + Math.min(longSkipEdges.length, 8) * rightLaneStep);

  const maxRowCount = Math.max(...ranks.map((r) => r.length), 1);
  const contentWidth = maxRowCount * nodeWidth + Math.max(0, maxRowCount - 1) * colGap;
  const totalWidth = Math.ceil(leftGutter + contentWidth + rightGutter);
  const totalHeight = Math.ceil(padY * 2 + ranks.length * nodeHeight + Math.max(0, ranks.length - 1) * rowGap);

  const nodes: CfgLayoutNode[] = [];
  const nodeById = new Map<string, CfgLayoutNode>();

  for (let r = 0; r < ranks.length; r++) {
    const row = ranks[r];
    const rowWidth = row.length * nodeWidth + Math.max(0, row.length - 1) * colGap;
    const startX = leftGutter + (contentWidth - rowWidth) / 2;
    const y = padY + r * (nodeHeight + rowGap);
    for (let c = 0; c < row.length; c++) {
      const block = row[c];
      const x = startX + c * (nodeWidth + colGap);
      const layoutNode: CfgLayoutNode = {
        block,
        rank: r,
        col: c,
        x,
        y,
        width: nodeWidth,
        height: nodeHeight,
        cx: x + nodeWidth / 2,
        cy: y + nodeHeight / 2,
      };
      nodes.push(layoutNode);
      nodeById.set(block.id, layoutNode);
    }
  }

  // Assign deterministic lane offsets for back-edges (innermost loops closest to nodes)
  const sortedBackEdges = [...backEdges].sort((a, b) => {
    const spanA = Math.abs(a.src_idx - a.dst_idx);
    const spanB = Math.abs(b.src_idx - b.dst_idx);
    if (spanA !== spanB) return spanA - spanB;
    return a.src_idx - b.src_idx;
  });
  const backLaneById = new Map<string, number>();
  sortedBackEdges.forEach((e, idx) => backLaneById.set(e.id, idx));

  const sortedSkipEdges = [...longSkipEdges].sort((a, b) => {
    const spanA = (rankById.get(a.dst) ?? 0) - (rankById.get(a.src) ?? 0);
    const spanB = (rankById.get(b.dst) ?? 0) - (rankById.get(b.src) ?? 0);
    if (spanA !== spanB) return spanA - spanB;
    return a.src_idx - b.src_idx;
  });
  const skipLaneById = new Map<string, number>();
  sortedSkipEdges.forEach((e, idx) => skipLaneById.set(e.id, idx % 8));

  // Build SVG path geometry for all edges
  const layoutEdges: CfgLayoutEdge[] = [];
  const rightContentEdge = leftGutter + contentWidth;

  for (const e of edges) {
    const src = nodeById.get(e.src);
    const dst = nodeById.get(e.dst);
    if (!src || !dst) continue;

    const isBack = backLaneById.has(e.id);
    if (isBack) {
      const lane = backLaneById.get(e.id) ?? 0;
      const gutterX = Math.max(18, leftGutter - 26 - lane * leftLaneStep);
      const sx = src.x;
      const sy = src.cy + 10;
      const dx = dst.x;
      const dy = dst.cy - 10;
      const path = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${gutterX.toFixed(1)} ${sy.toFixed(1)}, ${gutterX.toFixed(1)} ${dy.toFixed(1)}, ${dx.toFixed(1)} ${dy.toFixed(1)}`;
      layoutEdges.push({
        edge: e,
        path,
        labelX: Math.max(34, gutterX + 4),
        labelY: (sy + dy) / 2,
        isLongSkip: false,
      });
      continue;
    }

    const rankDiff = dst.rank - src.rank;
    const isLongSkip = rankDiff > 1;
    if (isLongSkip) {
      const lane = skipLaneById.get(e.id) ?? 0;
      const gutterX = rightContentEdge + 24 + lane * rightLaneStep;
      const sx = src.x + src.width;
      const sy = src.cy;
      const dx = dst.x + dst.width;
      const dy = dst.cy;
      const path = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${gutterX.toFixed(1)} ${sy.toFixed(1)}, ${gutterX.toFixed(1)} ${dy.toFixed(1)}, ${dx.toFixed(1)} ${dy.toFixed(1)}`;
      layoutEdges.push({
        edge: e,
        path,
        labelX: gutterX - 6,
        labelY: (sy + dy) / 2,
        isLongSkip: true,
      });
      continue;
    }

    // Standard single-rank forward edge
    const outs = fwdOut.get(e.src) ?? [];
    const outIdx = outs.findIndex((o) => o.id === e.id);
    const portOffset = outs.length > 1 ? (outIdx === 0 ? -24 : 24) : 0;
    const sx = src.cx + portOffset;
    const sy = src.y + src.height;
    const dx = dst.cx;
    const dy = dst.y;
    const midY = (sy + dy) / 2;
    const path = `M ${sx.toFixed(1)} ${sy.toFixed(1)} C ${sx.toFixed(1)} ${midY.toFixed(1)}, ${dx.toFixed(1)} ${midY.toFixed(1)}, ${dx.toFixed(1)} ${dy.toFixed(1)}`;
    layoutEdges.push({
      edge: e,
      path,
      labelX: (sx + dx) / 2 + (portOffset === 0 ? 8 : portOffset > 0 ? 12 : -12),
      labelY: midY - 4,
      isLongSkip: false,
    });
  }

  return {
    nodes,
    edges: layoutEdges,
    width: totalWidth,
    height: totalHeight,
    rankCount: ranks.length,
  };
}
