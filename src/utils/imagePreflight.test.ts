import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeProgressEta,
  evaluateImageCatalogCoverage,
  matchProfileForImageCatalog,
  type PreflightCatalogMeta,
  type PreflightKernelEntry,
  type PreflightProfileCandidate,
} from './imagePreflight';

const SAMPLE_PROFILES: PreflightProfileCandidate[] = [
  {
    profile_id: 'sglang_mi300x_ep8',
    framework: 'sglang',
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
  },
  {
    profile_id: 'sglang_mi355x_ep8',
    framework: 'sglang',
    model: 'deepseek-r1-671b',
    gpu: 'mi355x',
  },
  {
    profile_id: 'vllm_mi300x_tp8',
    framework: 'vllm',
    model: 'llama-3.1-405b',
    gpu: 'mi300x',
  },
];

function makeCatalog(overrides: Partial<PreflightCatalogMeta> = {}): PreflightCatalogMeta {
  return {
    catalog_id: 'sglang_gfx942_test',
    image_ref: 'lmsysorg/sglang:v0.5.19-rocm700-mi30x',
    framework: 'sglang',
    gfx_arch: 'gfx942',
    is_builtin: false,
    stats: {
      total_indexed_kernels: 6000,
      packed_co_binaries: 800,
      packed_role_counts: {
        gemm_fp8: 40,
        fmha_prefill: 20,
        mla_decode: 6,
        fmoe_fp8_s1: 12,
        fmoe_fp8_s2: 4,
        glue_rmsnorm: 10,
        topk: 6,
        comm_allreduce: 8,
        mori_comm: 2,
      },
    },
    ...overrides,
  };
}

const FULL_ENTRIES: PreflightKernelEntry[] = [
  { role: 'gemm_fp8', name: 'gemm_fp8_blockscale', co_path: 'gemm_fp8.co', has_local_co: true },
  { role: 'mla_decode', name: 'mla_decode_fp8', co_path: 'mla.co', has_local_co: true },
  { role: 'fmha_prefill', name: 'fmha_prefill_fp8', co_path: 'fmha.co', has_local_co: true },
  { role: 'glue_rmsnorm', name: 'rmsnorm', co_path: 'rmsnorm.co', has_local_co: true },
  { role: 'comm_allreduce', name: 'custom_allreduce', co_path: 'ar.co', has_local_co: true },
  { role: 'fmoe_fp8_s1', name: 'fmoe_fp8_stage1', co_path: 'fmoe.co', has_local_co: true },
  { role: 'topk', name: 'moe_topk', co_path: 'topk.co', has_local_co: true },
  { role: 'mori_comm', name: 'mori_ep_dispatch_gfx942_jit', co_path: 'dispatch.co', has_local_co: true },
  { role: 'mori_comm', name: 'mori_ep_combine_gfx942_jit', co_path: 'combine.co', has_local_co: true },
];

test('matchProfileForImageCatalog aligns gfx942 sglang image to sglang_mi300x_ep8', () => {
  const matched = matchProfileForImageCatalog(
    makeCatalog({ framework: 'sglang', gfx_arch: 'gfx942' }),
    SAMPLE_PROFILES
  );
  assert.equal(matched.profileId, 'sglang_mi300x_ep8');
});

test('matchProfileForImageCatalog aligns gfx950 sglang image to sglang_mi355x_ep8', () => {
  const matched = matchProfileForImageCatalog(
    makeCatalog({ framework: 'sglang', gfx_arch: 'gfx950', image_ref: 'lmsysorg/sglang:mi355x' }),
    SAMPLE_PROFILES
  );
  assert.equal(matched.profileId, 'sglang_mi355x_ep8');
});

test('evaluateImageCatalogCoverage reports 100% coverage when all required roles have packed .co', () => {
  const report = evaluateImageCatalogCoverage(
    makeCatalog(),
    FULL_ENTRIES,
    { model: 'deepseek-r1-671b', parallel: 'ep8', precision: 'fp8' },
    SAMPLE_PROFILES
  );
  assert.equal(report.missing_ops.length, 0);
  assert.equal(report.covered_count, report.required_count);
  assert.equal(report.matched_profile_id, 'sglang_mi300x_ep8');
});

test('evaluateImageCatalogCoverage flags missing mori_ep dispatch/combine when mori_comm is index-only', () => {
  const indexOnlyEntries: PreflightKernelEntry[] = FULL_ENTRIES.map((e) =>
    e.role === 'mori_comm'
      ? { role: 'mori_comm', name: e.name, index_only: true, has_local_co: false }
      : e
  );
  const report = evaluateImageCatalogCoverage(
    makeCatalog(),
    indexOnlyEntries,
    { model: 'deepseek-r1-671b', parallel: 'ep8', precision: 'fp8' },
    SAMPLE_PROFILES
  );
  assert.equal(report.missing_ops.length, 2);
  assert.ok(report.missing_ops.some((m) => m.op_name === 'mori_ep_dispatch_a2a'));
  assert.ok(report.missing_ops.some((m) => m.op_name === 'mori_ep_combine_a2a'));
  assert.equal(report.missing_ops[0].reason, 'index_only_no_packed_co');
  assert.ok((report.tier2_cmd || '').includes('model-bind'));
  assert.ok((report.tier2_cmd || '').includes('--missing-json missing_kernels.json'));
  assert.ok(!(report.tier2_cmd || '').includes('--missing-ops'));
  assert.ok((report.tier2_cmd || '').includes("--from-l4 'l4_workload.json'"));
  assert.ok(!(report.tier2_cmd || '').includes('--model deepseek-r1-671b'));
});

test('computeProgressEta computes positive point and total ETAs with strict totalEtaS >= pointEtaS invariant', () => {
  const eta = computeProgressEta({
    totalPoints: 4,
    completedPoints: 1,
    overallPct: 40,
    pointPct: 50,
    pointElapsedS: 10,
    totalElapsedS: 30,
    completedPointDurationsS: [20],
  });
  assert.ok(eta.pointEtaS !== null && eta.pointEtaS > 0);
  assert.ok(eta.totalEtaS !== null && eta.totalEtaS >= eta.pointEtaS);

  // Early Point 1 (<20%): must not hallucinate an extrapolated ETA from static start marker.
  const early = computeProgressEta({
    totalPoints: 3,
    completedPoints: 0,
    overallPct: 15,
    pointPct: 12,
    pointElapsedS: 40,
    totalElapsedS: 42,
    completedPointDurationsS: [],
  });
  assert.equal(early.pointEtaS, null);
  assert.equal(early.totalEtaS, null);

  // Mid Point 1 (>=20%): totalEtaS >= pointEtaS strictly holds.
  const midFirst = computeProgressEta({
    totalPoints: 1,
    completedPoints: 0,
    overallPct: 55,
    pointPct: 50,
    pointElapsedS: 20,
    totalElapsedS: 25,
    completedPointDurationsS: [],
  });
  assert.ok(midFirst.pointEtaS !== null && midFirst.totalEtaS !== null);
  assert.ok(midFirst.totalEtaS! >= midFirst.pointEtaS!);

  // Cold-cache outlier in Point 1 should be excluded when subsequent warm points are much faster.
  const warm = computeProgressEta({
    totalPoints: 5,
    completedPoints: 3,
    overallPct: 68,
    pointPct: 50,
    pointElapsedS: 5,
    totalElapsedS: 150,
    completedPointDurationsS: [120, 10, 10],
  });
  assert.ok(warm.pointEtaS !== null && warm.pointEtaS <= 10);
  assert.ok(warm.totalEtaS !== null && warm.totalEtaS >= warm.pointEtaS!);

  // Overrun point: elapsed > warm avg still maintains totalEtaS >= pointEtaS and clamps pointElapsedS <= totalElapsedS.
  const overrun = computeProgressEta({
    totalPoints: 2,
    completedPoints: 1,
    overallPct: 75,
    pointPct: 60,
    pointElapsedS: 99,
    totalElapsedS: 50,
    completedPointDurationsS: [10],
  });
  assert.equal(overrun.pointElapsedS, 50);
  assert.ok(overrun.pointEtaS !== null && overrun.totalEtaS !== null);
  assert.ok(overrun.totalEtaS! >= overrun.pointEtaS!);
});
