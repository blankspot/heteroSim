import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyFidelityPresetToConfig,
  classifyFidelityProfile,
  derivePipelineStages,
  inferActiveStageIndex,
  normalizeSimulationRequestForRun,
} from './pipelineStages.ts';
import type { SimulationRequest, SimulationRunPayload } from '../types.ts';

function makeBaseConfig(): SimulationRequest {
  return {
    input_source: 'public',
    profile: 'inferencex_dsr1_mi300x_sglang_v0519',
    model: 'deepseek-r1-671b',
    gpu: 'mi300x',
    gpu_arch_mode: 'preset',
    gpu_preset_id: 'mi300x',
    parallel: 'ep8',
    precision: 'auto',
    kv_dtype: 'auto',
    modes: {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'cycle',
    },
    launch_cmd: '',
    from_docker: '',
    from_rootfs: '',
    rocprofv3_csv: '',
    dryrun_pack_dir: '',
    enable_pytorch_dryrun: false,
    manifest_path: '',
    cache_json: '',
    io_mode: 'scalar',
    io_algo: 'auto',
    enable_cosim: false,
    fabric_topology: false,
    all_loops: false,
    with_microscope: false,
    strict_layer_trace: false,
    l2_warm_residency: true,
    multi_stream_overlap: true,
    addrstream_path: '',
    deployment_mode: 'colocated',
    prefill_instances: 1,
    decode_instances: 2,
    prefill_parallel: '',
    decode_parallel: '',
    kv_transfer_mode: 'layer_pipelined',
    backend: 'cpu',
    cal_file: '',
    no_cal: false,
    threads: 0,
    workers: 0,
    workload_mode: 'closed-loop',
    concurrencies: [9, 17, 28],
    qps: 2.0,
    qps_points: [1.0, 2.0, 4.0],
    isl: 8192,
    osl: 1024,
    num_requests: 0,
    warmup_reqs: null,
    workload_dist: 'fixed',
    mtp_k: 1,
    mtp_alpha: 0.8,
    prefix_hit_rate: 0.0,
    seed: 42,
  };
}

test('applyFidelityPresetToConfig switches cleanly between full-cycle and full-fast while preserving workload', () => {
  const base = makeBaseConfig();
  const fullCycle = applyFidelityPresetToConfig(base, 'full-cycle');
  assert.deepEqual(fullCycle.modes, {
    framework_graph: 'cycle',
    kernel_isa: 'cycle',
    microarch: 'cycle',
    serving: 'cycle',
  });
  assert.equal(fullCycle.io_mode, 'microarch');
  assert.equal(fullCycle.io_algo, 'autotune');
  assert.equal(fullCycle.enable_cosim, true);
  assert.equal(fullCycle.fabric_topology, true);
  assert.equal(fullCycle.all_loops, true);
  assert.equal(fullCycle.with_microscope, true);
  assert.equal(fullCycle.strict_layer_trace, true);
  assert.equal(fullCycle.lockstep_layer, true);
  assert.equal(fullCycle.lockstep_scope, 'both');
  assert.equal(fullCycle.lockstep_precision, 'standard');
  assert.equal(fullCycle.lockstep_full_grid, false);
  assert.equal(fullCycle.parallel, 'ep8');
  assert.equal(fullCycle.model, 'deepseek-r1-671b');

  const profile = classifyFidelityProfile(fullCycle);
  assert.equal(profile.id, 'full-cycle');
  assert.equal(profile.isFullCycle, true);
  assert.match(profile.stackSummary, /IO=microarch/);
  assert.match(profile.stackSummary, /多卡锁步/);

  const fullFast = applyFidelityPresetToConfig(fullCycle, 'full-fast');
  assert.equal(fullFast.modes.kernel_isa, 'fast');
  assert.equal(fullFast.modes.serving, 'fast');
  assert.equal(fullFast.io_mode, 'scalar');
  assert.equal(fullFast.with_microscope, false);
  assert.equal(fullFast.strict_layer_trace, false);
  assert.equal(fullFast.lockstep_layer, false);
  assert.equal(classifyFidelityProfile(fullFast).id, 'full-fast');
});

test('inferActiveStageIndex maps backend progress strings across all 6 stages', () => {
  assert.equal(inferActiveStageIndex('Stage 1/3: L3 Framework Graph'), 0);
  assert.equal(inferActiveStageIndex('Stage 2/3: L2 Kernel ISA Oracle'), 1);
  assert.equal(inferActiveStageIndex('Running L1 heterosim_cpu Co-Sim'), 2);
  assert.equal(inferActiveStageIndex('Stage 3/3: L4 Serving Engine Sweep'), 3);
  assert.equal(inferActiveStageIndex('Stage 3.5: Microscope (4b/4c/4d)'), 4);
  assert.equal(inferActiveStageIndex('Running L2/L1 Telemetry Probe'), 5);
});

test('derivePipelineStages tracks running progress and microscope skipped vs enabled states', () => {
  const fullCycle = applyFidelityPresetToConfig(makeBaseConfig(), 'full-cycle');

  // While running in Stage 3.5 Microscope: stages 0..3 done, 4 active, 5 pending
  const runningStages = derivePipelineStages({
    config: fullCycle,
    loading: true,
    progress: {
      stage: 'Stage 3.5: Microscope (4b/4c/4d)',
      sim_calls: 12,
      cache_hits: 4,
    },
    runPayload: null,
  });
  assert.equal(runningStages.length, 6);
  assert.equal(runningStages[0].status, 'done');
  assert.equal(runningStages[3].status, 'done');
  assert.equal(runningStages[4].status, 'active');
  assert.equal(runningStages[4].modeBadge, '多卡锁步');
  assert.equal(runningStages[5].status, 'pending');

  // In fast-des idle mode: microscope stage is marked skipped
  const fastStages = derivePipelineStages({
    config: makeBaseConfig(),
    loading: false,
    progress: null,
    runPayload: null,
  });
  assert.equal(fastStages[4].status, 'skipped');
  assert.equal(fastStages[4].modeBadge, 'off');

  // Completed payload with microscope populates timings & counts
  const mockPayload = {
    run_id: 'e2e-test-001',
    markdown: '',
    artifact_dir: 'tmp/runs/e2e-test-001',
    artifacts: [
      { name: 'e2e_report.json', rel_path: 'tmp/runs/e2e-test-001/e2e_report.json', size_bytes: 1024, layer: 'overall', description: 'Report' },
    ],
    report: {
      modes: fullCycle.modes,
      config: { io_mode: 'microarch', with_microscope: true, strict_layer_trace: true },
      stage_timings_s: { framework_graph: 1.2, kernel_isa_setup: 0.8, serving: 45.1, microscope: 12.4 },
      total_elapsed_s: 59.5,
      framework_summary: {
        mode: 'cycle',
        framework: 'sglang',
        model: 'deepseek-r1-671b',
        gpu: 'mi300x',
        parallel: 'ep8',
        graph_summary: { dense_layer_op_count: 14, moe_layer_op_count: 18, bound_co_coverage_pct: 94.0 },
        hbm_summary: { kv_pool_per_gpu_gb: 64.2 },
      },
      kernel_summary: {
        mode: 'cycle',
        oracle_sim_calls: 24,
        oracle_cache_hits: 9,
        io_simulation: { io_mode: 'microarch', enable_cosim: true, io_comm_calls: 8, cosim_calls: 6 },
        microscope: { strict_layer_trace: true, stage_4b_count: 4, stage_4c_count: 4, stage_4d_count: 1 },
      },
      serving_report: {
        mode: 'cycle',
        framework: 'sglang',
        model: 'deepseek-r1-671b',
        gpu: 'mi300x',
        parallel: 'ep8',
        oracle_mode: 'cycle',
        results: [{ tot_tok_s_gpu: 412.5 }],
        hbm_budget: {},
        oracle_calls: 33,
        oracle_hits: 9,
        elapsed_s: 45.1,
      },
    },
  } as unknown as SimulationRunPayload;

  const doneStages = derivePipelineStages({
    config: fullCycle,
    loading: false,
    progress: null,
    runPayload: mockPayload,
  });
  assert.equal(doneStages.every((s) => s.status === 'done'), true);
  assert.equal(doneStages[0].elapsedS, 1.2);
  assert.match(doneStages[1].summaryEn, /24 \.co calls · 9 hits/);
  assert.equal(doneStages[4].elapsedS, 12.4);
  assert.match(doneStages[4].summaryEn, /CFG:4 · Microarch:4 · IO:1/);
  assert.equal(doneStages[5].elapsedS, 59.5);

  const fastPayload = {
    ...mockPayload,
    report: {
      ...mockPayload.report,
      modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'cycle' },
    },
  } as unknown as SimulationRunPayload;
  const fastDoneStages = derivePipelineStages({
    config: makeBaseConfig(),
    loading: false,
    progress: null,
    runPayload: fastPayload,
  });
  assert.match(fastDoneStages[1].summaryEn, /24 analytic ops/);
  assert.doesNotMatch(fastDoneStages[1].summaryEn, /\.co calls/);
});

test('closed-loop Stage 4e progress maps to L4 Serving and displays step delta', () => {
  assert.equal(
    inferActiveStageIndex('L4 Serving · Stage 4e Lockstep Real .co (8 GPUs, decode, tok=32, layers=representative)'),
    3
  );
  assert.equal(
    inferActiveStageIndex('Stage 3.5 Consolidating 4e Closed-Loop Lockstep (8 GPUs, decode, layers=representative)'),
    4
  );

  const cfg = applyFidelityPresetToConfig(makeBaseConfig(), 'full-cycle');
  const closedLoopPayload = {
    run_id: 'e2e-cl4e-001',
    markdown: '',
    artifact_dir: 'tmp/runs/e2e-cl4e-001',
    artifacts: [],
    report: {
      modes: cfg.modes,
      config: { io_mode: 'microarch', lockstep_layer: true, with_microscope: true, strict_layer_trace: true },
      stage_timings_s: { framework_graph: 1.0, kernel_isa_setup: 0.5, serving: 42.0, microscope: 2.0 },
      total_elapsed_s: 45.5,
      framework_summary: { mode: 'cycle', framework: 'sglang', model: 'deepseek-r1-671b', gpu: 'mi300x', parallel: 'ep8' },
      kernel_summary: {
        mode: 'cycle',
        oracle_sim_calls: 10,
        oracle_cache_hits: 5,
        lockstep_layer: {
          closed_loop: true,
          feedback_mode: 'closed_loop_4b4c4d_plus_4e_lockstep',
          num_gpus: 8,
          num_nodes: 1,
          multi_node: false,
          phase: 'decode',
          scope: 'decode',
          total_cycles: 500000,
          total_us: 250.0,
          max_arrival_skew_us: 14.5,
          cross_kernel_cache_hit_rate_pct: 95.8,
          real_co_kernels: 10,
          kernel_count: 10,
          rocprofv3_overridden_kernels: 0,
          mean_step_delta_pct: 1.24,
        },
      },
      serving_report: {
        mode: 'cycle',
        framework: 'sglang',
        model: 'deepseek-r1-671b',
        gpu: 'mi300x',
        parallel: 'ep8',
        oracle_mode: 'cycle',
        results: [{ tot_tok_s_gpu: 398.2 }],
        hbm_budget: {},
        oracle_calls: 15,
        oracle_hits: 5,
        elapsed_s: 42.0,
      },
    },
  } as unknown as SimulationRunPayload;

  const stages = derivePipelineStages({
    config: cfg,
    loading: false,
    progress: null,
    runPayload: closedLoopPayload,
  });
  assert.match(stages[3].summaryEn, /Lockstep \+1\.24%/);
  assert.match(stages[4].summaryEn, /Lockstep:8G Closed-Loop/);
});

test('normalizeSimulationRequestForRun preserves user-edited L2 cycle settings and persistent_cache default', () => {
  const fullCycle = applyFidelityPresetToConfig(makeBaseConfig(), 'full-cycle');
  const customized: SimulationRequest = {
    ...fullCycle,
    lockstep_scope: 'decode',
    lockstep_precision: 'standard',
    lockstep_full_grid: false,
    lockstep_layers: '0,3,60',
    lockstep_gpus: 4,
    lockstep_megamoe_fused: 'on',
    l2_warm_residency: false,
    multi_stream_overlap: false,
    allow_unlocked: true,
    persistent_cache_enabled: undefined,
  };

  const normalizedCycle = normalizeSimulationRequestForRun(customized, 'cycle');
  assert.equal(normalizedCycle.lockstep_scope, 'decode');
  assert.equal(normalizedCycle.lockstep_precision, 'standard');
  assert.equal(normalizedCycle.lockstep_full_grid, false);
  assert.equal(normalizedCycle.lockstep_layers, '0,3,60');
  assert.equal(normalizedCycle.lockstep_gpus, 4);
  assert.equal(normalizedCycle.lockstep_megamoe_fused, 'on');
  assert.equal(normalizedCycle.l2_warm_residency, false);
  assert.equal(normalizedCycle.multi_stream_overlap, false);
  assert.equal(normalizedCycle.allow_unlocked, true);
  assert.equal(normalizedCycle.persistent_cache_enabled, true);

  const optedExhaustive = normalizeSimulationRequestForRun(
    { ...fullCycle, lockstep_precision: 'exhaustive', lockstep_full_grid: true },
    'cycle'
  );
  assert.equal(optedExhaustive.lockstep_precision, 'exhaustive');
  assert.equal(optedExhaustive.lockstep_full_grid, true);

  const defaultUnspecified = normalizeSimulationRequestForRun(
    { ...fullCycle, lockstep_precision: undefined, lockstep_full_grid: undefined },
    'cycle'
  );
  assert.equal(defaultUnspecified.lockstep_precision, 'standard');
  assert.equal(defaultUnspecified.lockstep_full_grid, false);

  const normalizedFast = normalizeSimulationRequestForRun(
    { ...customized, persistent_cache_enabled: false },
    'fast'
  );
  assert.equal(normalizedFast.modes.kernel_isa, 'fast');
  assert.equal(normalizedFast.lockstep_layer, false);
  assert.equal(normalizedFast.allow_unlocked, false);
  assert.equal(normalizedFast.persistent_cache_enabled, false);
});

test('derivePipelineStages reads backend kernel_isa_init timing key', () => {
  const cfg = applyFidelityPresetToConfig(makeBaseConfig(), 'full-cycle');
  const payload = {
    run_id: 'e2e-timing-001',
    markdown: '',
    artifact_dir: 'tmp/runs/e2e-timing-001',
    artifacts: [],
    report: {
      modes: cfg.modes,
      config: { io_mode: 'microarch', lockstep_layer: true, with_microscope: true },
      stage_timings_s: { framework_graph: 1.1, kernel_isa_init: 2.35, serving: 10.2, microscope: 3.4 },
      total_elapsed_s: 17.05,
      framework_summary: { mode: 'cycle', framework: 'sglang', model: 'deepseek-r1-671b', gpu: 'mi300x', parallel: 'ep8' },
      kernel_summary: { mode: 'cycle', oracle_sim_calls: 5, oracle_cache_hits: 2 },
      serving_report: {
        mode: 'cycle',
        framework: 'sglang',
        model: 'deepseek-r1-671b',
        gpu: 'mi300x',
        parallel: 'ep8',
        oracle_mode: 'cycle',
        results: [{ tot_tok_s_gpu: 350 }],
        hbm_budget: {},
        oracle_calls: 5,
        oracle_hits: 2,
        elapsed_s: 10.2,
      },
    },
  } as unknown as SimulationRunPayload;

  const stages = derivePipelineStages({
    config: cfg,
    loading: false,
    progress: null,
    runPayload: payload,
  });
  assert.equal(stages[1].elapsedS, 2.35);
});
