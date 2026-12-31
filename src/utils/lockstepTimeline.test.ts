import assert from 'node:assert/strict';
import test from 'node:test';
import type { LockstepLayerReport } from '../types';
import {
  buildGanttLayout,
  parseParallelWorldSize,
  resolveEffectiveLockstepGpus,
  summarizeLockstepMetrics,
} from './lockstepTimeline';

function makeSampleReport(numGpus: number, gpusPerNode = 8): LockstepLayerReport {
  const numNodes = Math.ceil(numGpus / gpusPerNode);
  const records = [];
  for (let g = 0; g < numGpus; g += 1) {
    const skewUs = g * 1.5;
    // Kernel 0: skewed MoE compute
    records.push({
      kernel_idx: 0,
      gpu_id: g,
      start_cycle: 0,
      end_cycle: Math.round((20 + skewUs) * 2100),
      start_us: 0,
      end_us: 20 + skewUs,
      launch_overhead_cycles: 420,
      insts: 12000,
      ctas_completed: 4 + g,
      l2_hit: 100,
      ic_hit: 20,
      hbm: 80,
      remote: 0,
      stall_event: 0,
      stall_vmem: 500,
      stall_barrier: 0,
      stall_dep: 200,
      stall_mfma: 300,
    });
    // Kernel 1: comm allreduce catching arrival skew
    const arStart = 20.5 + skewUs;
    const arEnd = 30 + (numGpus - 1) * 1.5;
    const waitCycles = Math.max(0, Math.round(((numGpus - 1 - g) * 1.5) * 2100));
    records.push({
      kernel_idx: 1,
      gpu_id: g,
      start_cycle: Math.round(arStart * 2100),
      end_cycle: Math.round(arEnd * 2100),
      start_us: arStart,
      end_us: arEnd,
      launch_overhead_cycles: 1050,
      insts: 6000,
      ctas_completed: 8,
      l2_hit: 220,
      ic_hit: 40,
      hbm: 30,
      remote: 64,
      stall_event: waitCycles,
      stall_vmem: 400,
      stall_barrier: 100,
      stall_dep: 120,
      stall_mfma: 0,
    });
  }
  const totalUs = 30 + (numGpus - 1) * 1.5;
  return {
    schema: 'hsim.lockstep_layer_report.v1',
    phase: 'decode',
    gpu_arch: 'mi300x',
    num_gpus: numGpus,
    gpus_per_node: Math.min(gpusPerNode, numGpus),
    num_nodes: numNodes,
    multi_node: numGpus > gpusPerNode,
    batch_tokens: 32,
    hidden_dim: 7168,
    fidelity: 'cycle',
    freq_ghz: 2.1,
    effective_freq_ghz: 2.1,
    total_cycles: Math.round(totalUs * 2100),
    total_us: totalUs,
    host_ms: 420.5,
    max_arrival_skew_us: (numGpus - 1) * 1.5,
    max_finish_skew_us: (numGpus - 1) * 1.5,
    cross_kernel_l2_hits: 220 * numGpus,
    cross_kernel_ic_hits: 40 * numGpus,
    cross_kernel_cache_hit_rate_pct: 89.66,
    total_l2_hit: 320 * numGpus,
    total_ic_hit: 60 * numGpus,
    total_hbm: 110 * numGpus,
    total_remote_lines: 64 * numGpus,
    total_event_wait_cycles: records.reduce((s, r) => s + r.stall_event, 0),
    real_co_kernels: 2,
    rocprofv3_overridden_kernels: 0,
    kernel_count: 2,
    kernels: [
      {
        index: 0,
        name: 'moe_grouped_gemm',
        role: 'compute',
        co_source: 'fmoe_fp8_blockscale_g1u1_subGU_256.co',
        binding_mode: 'real_co_compute',
        min_start_us: 0,
        max_start_us: 0,
        arrival_skew_us: 0,
        min_end_us: 20,
        max_end_us: 20 + (numGpus - 1) * 1.5,
        finish_skew_us: (numGpus - 1) * 1.5,
        min_dur_us: 20,
        median_dur_us: 20 + Math.floor(numGpus / 2) * 1.5,
        max_dur_us: 20 + (numGpus - 1) * 1.5,
        l2_hit: 100 * numGpus,
        ic_hit: 20 * numGpus,
        hbm: 80 * numGpus,
        l2_mall_hit_rate_pct: 60.0,
        remote_lines: 0,
        stall_event_cycles: 0,
        stall_event_us_avg: 0,
        lifted_peer_ops: 0,
        lifted_signal_ops: 0,
        lifted_spin_waits: 0,
        payload_bytes_per_rank: 229376,
      },
      {
        index: 1,
        name: 'moe_ep_combine_allreduce',
        role: 'comm',
        co_source: 'allreduce_rmsnorm_qnt_N8192.co',
        binding_mode: 'real_co_static_peer',
        min_start_us: 20.5,
        max_start_us: 20.5 + (numGpus - 1) * 1.5,
        arrival_skew_us: (numGpus - 1) * 1.5,
        min_end_us: totalUs,
        max_end_us: totalUs,
        finish_skew_us: 0,
        min_dur_us: 9.5,
        median_dur_us: 9.5 + Math.floor(numGpus / 2) * 1.5,
        max_dur_us: 9.5 + (numGpus - 1) * 1.5,
        l2_hit: 220 * numGpus,
        ic_hit: 40 * numGpus,
        hbm: 30 * numGpus,
        l2_mall_hit_rate_pct: 89.66,
        remote_lines: 64 * numGpus,
        stall_event_cycles: records.reduce((s, r) => s + r.stall_event, 0),
        stall_event_us_avg: ((numGpus - 1) * 1.5) / 2,
        lifted_peer_ops: 64,
        lifted_signal_ops: numGpus - 1,
        lifted_spin_waits: 1,
        payload_bytes_per_rank: 229376,
      },
    ],
    records,
  };
}

test('parseParallelWorldSize handles ep, tp, and composite strings', () => {
  assert.equal(parseParallelWorldSize('ep8'), 8);
  assert.equal(parseParallelWorldSize('tp4'), 4);
  assert.equal(parseParallelWorldSize('ep16'), 16);
  assert.equal(parseParallelWorldSize('tp8_pp2'), 16);
  assert.equal(parseParallelWorldSize('dp8ep8'), 8);
});

test('resolveEffectiveLockstepGpus distinguishes single-node xGMI vs multi-node Scale-Out', () => {
  const single = resolveEffectiveLockstepGpus(4, 'ep8');
  assert.equal(single.gpus, 4);
  assert.equal(single.nodes, 1);
  assert.equal(single.multiNode, false);
  assert.match(single.topologyLabelEn, /xGMI/);

  const multi = resolveEffectiveLockstepGpus(16, 'ep8');
  assert.equal(multi.gpus, 16);
  assert.equal(multi.nodes, 2);
  assert.equal(multi.multiNode, true);
  assert.match(multi.topologyLabelEn, /Scale-Out/);

  const inherited = resolveEffectiveLockstepGpus(0, 'ep32');
  assert.equal(inherited.gpus, 32);
  assert.equal(inherited.nodes, 4);
  assert.equal(inherited.multiNode, true);
});

test('buildGanttLayout builds 16-GPU multi-node rows, node filtering, range search, and barrier markers', () => {
  const rep = makeSampleReport(16, 8);
  const full = buildGanttLayout(rep);
  assert.equal(full.totalGpuCount, 16);
  assert.equal(full.visibleGpuCount, 16);
  assert.deepEqual(full.nodes, [0, 1]);
  assert.equal(full.barriers.length, 1);
  assert.equal(full.barriers[0].kernelName, 'moe_ep_combine_allreduce');

  // GPU 0 arrives earliest into comm kernel -> has non-zero waitWidthPct; GPU 15 arrives last -> 0 wait
  const gpu0Comm = full.rows[0].segments[1];
  const gpu15Comm = full.rows[15].segments[1];
  assert.ok(gpu0Comm.waitWidthPct > 0);
  assert.equal(gpu15Comm.waitWidthPct, 0);

  // Filter to Node 1 only (GPUs 8..15)
  const node1 = buildGanttLayout(rep, { nodeFilter: 1 });
  assert.equal(node1.visibleGpuCount, 8);
  assert.equal(node1.rows[0].gpuId, 8);
  assert.equal(node1.rows[7].gpuId, 15);

  // Range filter "12-15"
  const range = buildGanttLayout(rep, { gpuQuery: '12-15' });
  assert.deepEqual(
    range.rows.map((r) => r.gpuId),
    [12, 13, 14, 15]
  );
});

test('summarizeLockstepMetrics computes scale label and average sync wait', () => {
  const rep = makeSampleReport(16, 8);
  const kpi = summarizeLockstepMetrics(rep);
  assert.equal(kpi.realCoKernels, 2);
  assert.equal(kpi.kernelCount, 2);
  assert.equal(kpi.crossKernelCacheHitPct, 89.66);
  assert.ok(kpi.totalEventWaitUs > 0);
  assert.match(kpi.scaleLabelEn, /16 GPUs · 2 Nodes/);
});

test('buildGanttLayout positions waitLeftPct at ev_wait_start_us and falls back to wake_flows', () => {
  const rep = makeSampleReport(2, 8);
  // GPU 0 comm record: [20.5 .. 31.5] (dur 11us), wait = 2.2us occurring near the tail [28.5 .. 30.7]
  const g0CommRec = rep.records.find((r) => r.gpu_id === 0 && r.kernel_idx === 1)!;
  g0CommRec.stall_event_wall = Math.round(2.2 * 2100);
  g0CommRec.ev_wait_start_us = 28.5;
  g0CommRec.ev_wait_end_us = 30.7;

  // GPU 1 comm record: [22.0 .. 31.5] (dur 9.5us), no ev_wait_start_us, but wake_flows places wait at 26.75us
  const g1CommRec = rep.records.find((r) => r.gpu_id === 1 && r.kernel_idx === 1)!;
  g1CommRec.stall_event_wall = Math.round(1.9 * 2100);
  rep.wake_flows = [
    {
      src_gpu: 0,
      dst_gpu: 1,
      kernel_idx: 1,
      wait_start_us: 26.75,
      wake_us: 28.65,
    },
  ];

  const layout = buildGanttLayout(rep);
  const seg0 = layout.rows[0].segments[1];
  const seg1 = layout.rows[1].segments[1];

  // GPU 0: (28.5 - 20.5) / 11.0 * 100 = 72.73%
  assert.ok(Math.abs(seg0.waitLeftPct - ((28.5 - 20.5) / 11.0) * 100) < 0.2);
  assert.ok(Math.abs(seg0.waitWidthPct - (2.2 / 11.0) * 100) < 0.2);
  assert.equal(seg0.waitStartUs, 28.5);

  // GPU 1 fallback from wake_flows: (26.75 - 22.0) / 9.5 * 100 = 50%
  assert.ok(Math.abs(seg1.waitLeftPct - 50) < 0.2);
  assert.ok(Math.abs(seg1.waitWidthPct - 20) < 0.2);
  assert.equal(seg1.waitStartUs, 26.75);
});

