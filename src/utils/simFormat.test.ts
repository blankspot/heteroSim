import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeHbmBreakdown,
  formatCompactTokens,
  formatSignedPct,
  parseConcurrencies,
  serializeModesString,
  summarizeSweep,
} from './simFormat';

test('parseConcurrencies parses, deduplicates, sorts, and filters invalid tokens', () => {
  assert.deepEqual(parseConcurrencies('28, 9, 17, 9, abc, -4, 0, 4096'), [9, 17, 28]);
  assert.deepEqual(parseConcurrencies('1 8 32'), [1, 8, 32]);
  assert.deepEqual(parseConcurrencies(''), []);
});

test('formatSignedPct adds leading plus only for positive numbers', () => {
  assert.equal(formatSignedPct(12.34, 1), '+12.3%');
  assert.equal(formatSignedPct(-4.56, 1), '-4.6%');
  assert.equal(formatSignedPct(0, 1), '0.0%');
  assert.equal(formatSignedPct(null, 1), '—');
});

test('formatCompactTokens scales millions and thousands cleanly', () => {
  assert.equal(formatCompactTokens(15_080_632), '15.08M');
  assert.equal(formatCompactTokens(18_400), '18.4K');
  assert.equal(formatCompactTokens(512), '512');
});

test('computeHbmBreakdown computes normalized memory segments', () => {
  const segments = computeHbmBreakdown({
    hbm_usable_gb: 163.2,
    weights_per_gpu_gb: 93.59,
    draft_weights_per_gpu_gb: 1.62,
    activation_and_graph_gb: 6.0,
    kv_pool_per_gpu_gb: 63.61,
    max_tokens_per_gpu: 1_885_079,
    total_cluster_kv_tokens: 15_080_632,
  });
  assert.equal(segments.length, 3);
  assert.equal(segments[0].key, 'weights');
  assert.equal(segments[0].gb, 95.21);
  assert.equal(segments[2].key, 'kv_pool');
  assert.equal(segments[2].gb, 63.61);
  const pctSum = segments.reduce((acc, s) => acc + s.pct, 0);
  assert.ok(pctSum >= 99.5 && pctSum <= 100.5);
});

test('summarizeSweep identifies peaks and sums preemptions accurately', () => {
  const summary = summarizeSweep([
    {
      framework: 'sglang',
      concurrency: 9,
      eff_concurrency: 9,
      measured_reqs: 18,
      steps: 1033,
      ttft_p50_ms: 580.8,
      ttft_p90_ms: 668,
      ttft_p99_ms: 755,
      itl_mean_ms: 16.1,
      itl_p50_ms: 11.0,
      itl_p99_ms: 580.8,
      e2e_p50_s: 17.1,
      e2e_p99_s: 21.4,
      goodput_req_s: 0.54,
      interactivity: 62.0,
      out_tok_s_gpu: 69.7,
      tot_tok_s_gpu: 627.8,
      graph_hit_pct: 99.1,
      piecewise_pct: 0,
      mixed_step_pct: 0,
      host_bound_pct: 0,
      preemptions: 0,
      recomputed_tokens: 0,
      peak_kv_pct: 0.55,
      dp_imbalance_ratio: 1.78,
      avg_comm_share_pct: 22.0,
      serving_mode: 'fast',
    },
    {
      framework: 'sglang',
      concurrency: 28,
      eff_concurrency: 28,
      measured_reqs: 56,
      steps: 1049,
      ttft_p50_ms: 610.2,
      ttft_p90_ms: 700,
      ttft_p99_ms: 810,
      itl_mean_ms: 28.1,
      itl_p50_ms: 13.7,
      itl_p99_ms: 610.2,
      e2e_p50_s: 29.3,
      e2e_p99_s: 36.7,
      goodput_req_s: 0.97,
      interactivity: 35.6,
      out_tok_s_gpu: 124.6,
      tot_tok_s_gpu: 1121.8,
      graph_hit_pct: 97.6,
      piecewise_pct: 0,
      mixed_step_pct: 0,
      host_bound_pct: 0,
      preemptions: 4,
      recomputed_tokens: 4096,
      peak_kv_pct: 1.71,
      dp_imbalance_ratio: 1.14,
      avg_comm_share_pct: 27.8,
      serving_mode: 'fast',
    },
  ]);

  assert.equal(summary.peakTotPerGpu, 1121.8);
  assert.equal(summary.peakTotConcurrency, 28);
  assert.equal(summary.peakInteractivity, 62.0);
  assert.equal(summary.peakInteractivityConcurrency, 9);
  assert.equal(summary.minTtftMs, 580.8);
  assert.equal(summary.totalPreemptions, 4);
});

test('serializeModesString produces valid orchestrator CLI string', () => {
  assert.equal(
    serializeModesString({
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'cycle',
    }),
    'framework_graph=fast,kernel_isa=fast,microarch=fast,serving=cycle'
  );
});
