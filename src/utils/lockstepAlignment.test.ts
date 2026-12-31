import test from 'node:test';
import assert from 'node:assert/strict';
import type { FrameworkBundleOpPreview, LockstepKernelSummary, LockstepLayerReport } from '../types';
import {
  collectLockstepOptions,
  computeLockstepSectionSummary,
  matchLockstepForDagOps,
  stripLockstepKernelPrefix,
} from './lockstepAlignment';

function makeKernel(
  index: number,
  name: string,
  layerKind: 'dense' | 'moe' | 'tail' | 'mtp',
  medianUs: number,
  opts?: Partial<LockstepKernelSummary>
): LockstepKernelSummary {
  return {
    index,
    name,
    role: opts?.role ?? 'compute',
    layer_kind: layerKind,
    co_source: opts?.co_source ?? `${name}.co`,
    binding_mode: 'real_co',
    payload_bytes_per_rank: 0,
    min_start_us: 0,
    max_start_us: 0,
    arrival_skew_us: opts?.arrival_skew_us ?? 0.5,
    min_end_us: medianUs,
    max_end_us: medianUs + 1,
    finish_skew_us: 0.5,
    min_dur_us: medianUs,
    median_dur_us: medianUs,
    max_dur_us: opts?.max_dur_us ?? medianUs + 0.5,
    l2_hit: 100,
    ic_hit: 50,
    hbm: 200,
    remote_lines: 0,
    stall_event_cycles: 0,
    stall_event_us_avg: opts?.stall_event_us_avg ?? 0,
    lifted_peer_ops: 0,
    lifted_signal_ops: 0,
    lifted_spin_waits: 0,
    l2_mall_hit_rate_pct: opts?.l2_mall_hit_rate_pct ?? 42.5,
    ...opts,
  };
}

function makeReport(
  phase: 'decode' | 'prefill',
  batchTokens: number,
  kernels: LockstepKernelSummary[],
  kvLen = 16384
): LockstepLayerReport {
  return {
    phase,
    gpu_arch: 'mi300x',
    num_gpus: 8,
    gpus_per_node: 8,
    num_nodes: 1,
    multi_node: false,
    batch_tokens: batchTokens,
    kv_len: kvLen,
    hidden_dim: 7168,
    fidelity: 'cycle',
    freq_ghz: 2.1,
    effective_freq_ghz: 2.1,
    total_cycles: 100000,
    total_us: kernels.reduce((a, k) => a + k.median_dur_us, 0),
    host_ms: 10,
    max_arrival_skew_us: 5,
    max_finish_skew_us: 5,
    cross_kernel_l2_hits: 100,
    cross_kernel_ic_hits: 50,
    cross_kernel_cache_hit_rate_pct: 40,
    total_l2_hit: 100,
    total_ic_hit: 50,
    total_hbm: 200,
    total_remote_lines: 10,
    total_event_wait_cycles: 0,
    real_co_kernels: kernels.length,
    rocprofv3_overridden_kernels: 0,
    kernel_count: kernels.length,
    kernels,
    records: kernels.map((k) => ({
      gpu_id: 0,
      kernel_idx: k.index,
      start_cycle: 0,
      end_cycle: Math.round(k.median_dur_us * 2100),
      dur_cycles: Math.round(k.median_dur_us * 2100),
      start_us: 0,
      end_us: k.median_dur_us,
      launch_overhead_cycles: 0,
      insts: 1000,
      ctas_completed: 64,
      l2_hit: 10,
      ic_hit: 5,
      hbm: 20,
      remote: 0,
      stall_event: 0,
    })),
  };
}

test('stripLockstepKernelPrefix strips L0_/L3_/tail_/mtp_ prefixes cleanly', () => {
  assert.equal(stripLockstepKernelPrefix('L3_fused_qkv_a_proj_with_mqa'), 'fused_qkv_a_proj_with_mqa');
  assert.equal(stripLockstepKernelPrefix('L0_dense_dp_allgather'), 'dense_dp_allgather');
  assert.equal(stripLockstepKernelPrefix('tail_lm_head_proj'), 'lm_head_proj');
  assert.equal(stripLockstepKernelPrefix('mtp_mtp_eh_proj'), 'mtp_eh_proj');
  assert.equal(stripLockstepKernelPrefix('mtp_input_rmsnorm'), 'input_rmsnorm');
});

test('collectLockstepOptions deduplicates and orders Decode desc then Prefill desc', () => {
  const k = [makeKernel(0, 'L3_input_rmsnorm', 'moe', 2.5)];
  const dec256 = makeReport('decode', 256, k, 16384);
  const dec128 = makeReport('decode', 128, k, 16384);
  const pf512 = makeReport('prefill', 512, k, 16384);
  const pf8192 = makeReport('prefill', 8192, k, 8192);
  const root: LockstepLayerReport = {
    ...dec256,
    phases: { decode: dec256, prefill: pf8192 },
    buckets: [pf512, dec128, pf8192, dec256],
  };

  const opts = collectLockstepOptions(root);
  assert.equal(opts.length, 4);
  assert.deepEqual(
    opts.map((o) => `${o.phase}:${o.batchTokens}`),
    ['decode:256', 'decode:128', 'prefill:8192', 'prefill:512']
  );
  assert.equal(opts[0].label, 'Decode · 256 tok');
  assert.equal(opts[2].label, 'Prefill · 8192 tok');
});

test('matchLockstepForDagOps aligns repeated ops, mla sub-kernels, fused fmoe stage2, and mtp proxy', () => {
  const kernels = [
    makeKernel(0, 'L3_input_rmsnorm', 'moe', 2.3),
    makeKernel(1, 'L3_torch_cat', 'moe', 1.1),
    makeKernel(2, 'L3_torch_cat', 'moe', 1.9),
    makeKernel(3, 'L3_mla_core_attention__metadata', 'moe', 1.5),
    makeKernel(4, 'L3_mla_core_attention', 'moe', 80.0, { co_source: 'mla_a8w8.co' }),
    makeKernel(5, 'L3_mla_core_attention__reduce', 'moe', 4.5),
    makeKernel(6, 'L3_mori_ep_dispatch_a2a', 'moe', 90.0, { role: 'comm' }),
    makeKernel(7, 'L3_aiter_fmoe_fp8_stage1', 'moe', 120.0, { co_source: 'fmoe_g1u1.co' }),
    makeKernel(8, 'L3_mori_ep_combine_a2a', 'moe', 145.0, { role: 'comm' }),
    makeKernel(9, 'tail_lm_head_proj', 'tail', 6.7),
    makeKernel(10, 'mtp_mtp_eh_proj', 'mtp', 4.5),
    makeKernel(11, 'mtp_input_rmsnorm', 'mtp', 2.0),
    makeKernel(12, 'mtp_o_proj', 'mtp', 30.0),
  ];
  const rep = makeReport('decode', 256, kernels);

  const moeOps: FrameworkBundleOpPreview[] = [
    { op_id: '0', name: 'input_rmsnorm', op_type: 'glue' },
    { op_id: '1', name: 'torch_cat', op_type: 'glue' },
    { op_id: '2', name: 'torch_cat', op_type: 'glue' },
    { op_id: '3', name: 'mla_core_attention', op_type: 'mla_attn' },
    { op_id: '4', name: 'mori_ep_dispatch_a2a', op_type: 'comm_ep_dispatch' },
    { op_id: '5', name: 'aiter_fmoe_fp8_stage1', op_type: 'fmoe' },
    { op_id: '6', name: 'aiter_fmoe_fp8_stage2', op_type: 'fmoe_s2' },
    { op_id: '7', name: 'mori_ep_combine_a2a', op_type: 'comm_ep_combine' },
  ];
  const moeMap = matchLockstepForDagOps(moeOps, rep, 'moe');

  assert.equal(moeMap.get(0)?.medianDurUs, 2.3);
  assert.equal(moeMap.get(1)?.medianDurUs, 1.1);
  assert.equal(moeMap.get(2)?.medianDurUs, 1.9);
  // MLA aggregates all 3 sub-kernels: 1.5 + 80.0 + 4.5 = 86.0
  assert.equal(moeMap.get(3)?.medianDurUs, 86.0);
  assert.equal(moeMap.get(3)?.kernels.length, 3);
  assert.equal(moeMap.get(3)?.coSource, 'mla_a8w8.co');
  // Stage2 fused into Stage1 => 0 us with isFusedInto tag
  assert.equal(moeMap.get(6)?.medianDurUs, 0);
  assert.equal(moeMap.get(6)?.isFusedInto, 'aiter_fmoe_fp8_stage1');

  // Section summary sums match kernel list exactly
  const moeSummary = computeLockstepSectionSummary(rep, 'moe');
  assert.ok(moeSummary);
  assert.equal(moeSummary.kernelCount, 9);
  assert.ok(Math.abs(moeSummary.sumMedianUs - 446.3) < 0.01);
  assert.ok(Math.abs(moeSummary.commMedianUs - 235.0) < 0.01);

  // MTP proxy aggregates remaining mtp kernels
  const mtpOps: FrameworkBundleOpPreview[] = [
    { op_id: 'm0', name: 'mtp_eh_proj', op_type: 'gemm' },
    { op_id: 'm1', name: 'mtp_decoder_layer_proxy', op_type: 'moe' },
  ];
  const mtpMap = matchLockstepForDagOps(mtpOps, rep, 'mtp');
  assert.equal(mtpMap.get(0)?.medianDurUs, 4.5);
  assert.equal(mtpMap.get(1)?.medianDurUs, 32.0);
  assert.equal(mtpMap.get(1)?.isCompositeProxy, true);
});

test('matchLockstepForDagOps aligns compact non-image fallback template kernels cleanly', () => {
  const kernels = [
    makeKernel(0, 'L3_mla_qkv_gemm', 'moe', 35.12),
    makeKernel(1, 'L3_mla_attention', 'moe', 93.59),
    makeKernel(2, 'L3_mori_ep_dispatch_a2a', 'moe', 58.02, { role: 'comm' }),
    makeKernel(3, 'L3_moe_grouped_gemm', 'moe', 50.51),
    makeKernel(4, 'L3_mori_ep_combine_a2a', 'moe', 46.53, { role: 'comm' }),
  ];
  const rep = makeReport('decode', 1, kernels);
  const ops: FrameworkBundleOpPreview[] = [
    { op_id: '0', name: 'q_a_proj', op_type: 'gemm' },
    { op_id: '1', name: 'mla_core_attention', op_type: 'mla_attn' },
    { op_id: '2', name: 'mori_ep_dispatch_a2a', op_type: 'comm_ep_dispatch' },
    { op_id: '3', name: 'aiter_fmoe_fp8_stage1', op_type: 'fmoe' },
    { op_id: '4', name: 'aiter_fmoe_fp8_stage2', op_type: 'fmoe_s2' },
    { op_id: '5', name: 'mori_ep_combine_a2a', op_type: 'comm_ep_combine' },
  ];
  const m = matchLockstepForDagOps(ops, rep, 'moe');
  assert.equal(m.get(0)?.medianDurUs, 35.12);
  assert.equal(m.get(1)?.medianDurUs, 93.59);
  assert.equal(m.get(2)?.medianDurUs, 58.02);
  assert.equal(m.get(3)?.medianDurUs, 50.51);
  assert.equal(m.get(4)?.medianDurUs, 0);
  assert.equal(m.get(4)?.isFusedInto, 'moe_grouped_gemm');
  assert.equal(m.get(5)?.medianDurUs, 46.53);
});

