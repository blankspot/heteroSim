import test from 'node:test';
import assert from 'node:assert/strict';
import type { CatalogResponse, SimulationRequest } from '../types';
import {
  hasBlockingErrors,
  resolveParallelGpuCount,
  validateSimulationConfig,
} from './simValidation';
import {
  formatOrchestratorCli,
  parseOrchestratorCli,
  tokenizeCli,
} from './cliCodec';

const BASE_SIM: SimulationRequest = {
  input_source: 'public',
  profile: 'inferencex_dsr1_mi300x_sglang_v0519',
  model: 'deepseek-r1-671b',
  gpu: 'mi300x',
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
  enable_pytorch_dryrun: false,
  manifest_path: '',
  cache_json: '',
  backend: 'cpu',
  cal_file: '',
  no_cal: false,
  threads: 0,
  workers: 0,
  workload_mode: 'closed-loop',
  concurrencies: [9, 17, 28],
  qps: 2.0,
  isl: 8192,
  osl: 1024,
  num_requests: 0,
  warmup_reqs: 0,
  workload_dist: 'fixed',
  mtp_k: 1,
  mtp_alpha: 0.8,
  prefix_hit_rate: 0,
  seed: 42,
};

const MOCK_CATALOG = {
  version: '2.9',
  has_heterosim_cpu: true,
  profiles: [
    {
      profile_id: 'inferencex_dsr1_mi300x_sglang_v0519',
      framework: 'sglang',
      display_name: 'SGLang MI300X',
      provenance: { hardware: '8x AMD Instinct MI300X' },
      raw: {},
    },
  ],
  models: [
    {
      id: 'deepseek-r1-671b',
      name: 'DeepSeek-R1 671B',
      attn_type: 'mla',
      num_layers: 61,
      total_params_b: 671,
      n_routed: 256,
      topk: 8,
    },
    {
      id: 'llama-3.1-70b',
      name: 'Llama-3.1-70B',
      attn_type: 'gqa',
      num_layers: 80,
      total_params_b: 70.6,
      n_routed: 0,
      topk: 0,
    },
  ],
  gpus: [
    { id: 'mi300x', name: 'MI300X', gfx_arch: 'gfx942', hbm_gb: 192, cus: 304 },
    { id: 'mi355x', name: 'MI355X', gfx_arch: 'gfx950', hbm_gb: 288, cus: 256 },
  ],
  parallels: ['ep8', 'tp8', 'tp1', 'dp8ep8'],
  presets: [],
  kernels: {
    total_co_files: 10,
    gfx942_count: 5,
    gfx950_count: 5,
    other_count: 0,
    manifest_exists: true,
    sample_files: [],
  },
} as CatalogResponse;

test('resolveParallelGpuCount resolves standard and composite topologies', () => {
  assert.equal(resolveParallelGpuCount('ep8').gpus, 8);
  assert.equal(resolveParallelGpuCount('dp8ep8').gpus, 8);
  assert.equal(resolveParallelGpuCount('tp8_pp8').gpus, 64);
  assert.equal(resolveParallelGpuCount('tp1').gpus, 1);
  assert.equal(resolveParallelGpuCount('ep8').hasEp, true);
  assert.equal(resolveParallelGpuCount('tp8').hasEp, false);
});

test('validateSimulationConfig passes clean default config with zero errors', () => {
  const issues = validateSimulationConfig(BASE_SIM, MOCK_CATALOG);
  assert.equal(hasBlockingErrors(issues), false);
});

test('validateSimulationConfig catches EP on dense model and HBM OOM', () => {
  const denseEp = { ...BASE_SIM, model: 'llama-3.1-70b', parallel: 'ep8' };
  const denseIssues = validateSimulationConfig(denseEp, MOCK_CATALOG);
  assert.ok(denseIssues.some((i) => i.id === 'overall-ep-on-dense' && i.severity === 'error'));

  const oom = { ...BASE_SIM, model: 'deepseek-r1-671b', parallel: 'tp1', gpu: 'mi300x' };
  const oomIssues = validateSimulationConfig(oom, MOCK_CATALOG);
  assert.ok(oomIssues.some((i) => i.id === 'overall-hbm-oom' && i.severity === 'error'));
});

test('validateSimulationConfig warns when L1 cycle is bypassed by L2 fast or DES options set in L4 fast', () => {
  const cfg: SimulationRequest = {
    ...BASE_SIM,
    modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'cycle', serving: 'fast' },
    workload_dist: 'gamma',
  };
  const issues = validateSimulationConfig(cfg, MOCK_CATALOG);
  assert.ok(issues.some((i) => i.id === 'l1-bypassed-by-l2-fast' && i.severity === 'warning'));
  assert.ok(issues.some((i) => i.id === 'l4-des-params-in-fast' && i.severity === 'warning'));
});

test('tokenizeCli handles quoted arguments with spaces', () => {
  const toks = tokenizeCli('python3 -m orchestrator run --launch-cmd "python3 -m sglang --tp 8" --no-cal');
  assert.deepEqual(toks, [
    'python3',
    '-m',
    'orchestrator',
    'run',
    '--launch-cmd',
    'python3 -m sglang --tp 8',
    '--no-cal',
  ]);
});

test('CLI format and parse round-trip preserves 5-layer simulation parameters', () => {
  const modified: SimulationRequest = {
    ...BASE_SIM,
    gpu: 'mi355x',
    parallel: 'dp8ep8',
    precision: 'fp4',
    kv_dtype: 'fp8',
    modes: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
    concurrencies: [4, 16, 64],
    isl: 4096,
    osl: 512,
    workload_dist: 'inferencex',
    num_requests: 64,
    warmup_reqs: 8,
    mtp_k: 2,
    mtp_alpha: 0.75,
    prefix_hit_rate: 0.25,
    seed: 123,
    threads: 8,
    workers: 2,
    no_cal: true,
    launch_cmd: 'SGLANG_USE_AITER=1 --tp-size 8',
  };

  const cliStr = formatOrchestratorCli(modified);
  const parsed = parseOrchestratorCli(cliStr, BASE_SIM);
  assert.equal(parsed.unknownTokens.length, 0);
  assert.equal(parsed.config.gpu, 'mi355x');
  assert.equal(parsed.config.parallel, 'dp8ep8');
  assert.equal(parsed.config.precision, 'fp4');
  assert.equal(parsed.config.kv_dtype, 'fp8');
  assert.deepEqual(parsed.config.modes, modified.modes);
  assert.deepEqual(parsed.config.concurrencies, [4, 16, 64]);
  assert.equal(parsed.config.isl, 4096);
  assert.equal(parsed.config.osl, 512);
  assert.equal(parsed.config.workload_dist, 'inferencex');
  assert.equal(parsed.config.num_requests, 64);
  assert.equal(parsed.config.warmup_reqs, 8);
  assert.equal(parsed.config.mtp_k, 2);
  assert.equal(parsed.config.mtp_alpha, 0.75);
  assert.equal(parsed.config.prefix_hit_rate, 0.25);
  assert.equal(parsed.config.seed, 123);
  assert.equal(parsed.config.threads, 8);
  assert.equal(parsed.config.workers, 2);
  assert.equal(parsed.config.no_cal, true);
  assert.equal(parsed.config.launch_cmd, 'SGLANG_USE_AITER=1 --tp-size 8');
});

test('parseOrchestratorCli handles --preset and --modes shorthand', () => {
  const parsed = parseOrchestratorCli(
    'python3 -m orchestrator run --preset full-cycle --modes serving=fast --workload-mode open-loop --qps 4.5',
    BASE_SIM
  );
  assert.deepEqual(parsed.config.modes, {
    framework_graph: 'cycle',
    kernel_isa: 'cycle',
    microarch: 'cycle',
    serving: 'fast',
  });
  assert.equal(parsed.config.workload_mode, 'open-loop');
  assert.equal(parsed.config.qps, 4.5);
});

test('validateSimulationConfig blocks non-CDNA or custom GPU in cycle .co mode with one-click fix', async () => {
  const { getGpuPresetSpec } = await import('./hwPresets');
  const h100Cycle: SimulationRequest = {
    ...BASE_SIM,
    gpu_arch_mode: 'preset',
    gpu_preset_id: 'h100_sxm',
    gpu: 'mi300x',
    modes: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'cycle' },
  };
  const issues = validateSimulationConfig(h100Cycle, MOCK_CATALOG);
  const block = issues.find((i) => i.id === 'sim-limit-non-cdna-cycle');
  assert.ok(block && block.severity === 'error' && block.category === 'simulator_limit');
  assert.ok(block.fixPatch?.modes?.kernel_isa === 'fast');

  const customCycle: SimulationRequest = {
    ...BASE_SIM,
    gpu_arch_mode: 'custom',
    gpu_preset_id: 'mi300x',
    custom_gpu: { ...getGpuPresetSpec('mi300x').spec, name: 'My Custom Accelerator', cus: 320, xcds: 8 },
    modes: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
  };
  const customIssues = validateSimulationConfig(customCycle, MOCK_CATALOG);
  assert.ok(customIssues.some((i) => i.id === 'sim-limit-non-cdna-cycle' && i.severity === 'error'));
});

test('validateSimulationConfig detects physically impossible GPU microarch specs', async () => {
  const { getGpuPresetSpec } = await import('./hwPresets');
  const badGpu: SimulationRequest = {
    ...BASE_SIM,
    gpu_arch_mode: 'custom',
    gpu_preset_id: 'mi300x',
    custom_gpu: {
      ...getGpuPresetSpec('mi300x').spec,
      cus: 305, // indivisible by 8 XCDs
      xcds: 8,
      hbm_gen: 'HBM3',
      hbm_stacks: 8,
      hbm_peak_gbps: 25000, // impossible for 8x HBM3 stacks
      fp8_tflops: 90000, // impossible for 305 CUs @ 2.1GHz
      bf16_tflops: 95000, // BF16 > FP8
      l2_bw_gbps: 2000, // L2 < HBM
    },
  };
  const issues = validateSimulationConfig(badGpu, MOCK_CATALOG);
  assert.equal(hasBlockingErrors(issues), true);
  assert.ok(issues.some((i) => i.id === 'phys-gpu-cus-xcds-indivisible'));
  assert.ok(issues.some((i) => i.id === 'phys-hbm-bw-exceeds-stacks'));
  assert.ok(issues.some((i) => i.id === 'phys-fp8-tflops-impossible'));
  assert.ok(issues.some((i) => i.id === 'phys-bf16-gt-fp8'));
  assert.ok(issues.some((i) => i.id === 'phys-l2-slower-than-hbm'));
});

test('validateSimulationConfig detects impossible IO fabric parameters and protocol conflicts', async () => {
  const { DEFAULT_IO_FABRIC } = await import('./hwPresets');
  const badIo: SimulationRequest = {
    ...BASE_SIM,
    io_fabric: {
      ...DEFAULT_IO_FABRIC,
      scale_up_preset: 'pcie_gen5',
      scale_up_bw_per_link_gbs: 120, // exceeds PCIe Gen5 x16 64 GB/s
      scale_up_link_lat_ns: 10, // below SerDes floor
      scale_up_credit_kb: 0, // deadlock on credit-based flow control
      scale_up_packet_loss_rate: 0.12, // > 5% unstable
      collective_algo: 'nvls_sharp',
      in_network_reduction: false,
    },
  };
  const issues = validateSimulationConfig(badIo, MOCK_CATALOG);
  assert.equal(hasBlockingErrors(issues), true);
  assert.ok(issues.some((i) => i.id === 'phys-pcie5-bw-violation'));
  assert.ok(issues.some((i) => i.id === 'phys-io-su-lat'));
  assert.ok(issues.some((i) => i.id === 'phys-io-credit-zero'));
  assert.ok(issues.some((i) => i.id === 'sim-limit-su-loss-severe'));
  assert.ok(issues.some((i) => i.id === 'conflict-nvls-without-sharp'));
});

test('validateSimulationConfig respects model native weight_bytes_per_param (e.g. kimi-k2.5 INT4 on 4x MI350X)', () => {
  const kimiCatalog: CatalogResponse = {
    ...MOCK_CATALOG,
    models: [
      ...MOCK_CATALOG.models,
      {
        id: 'kimi-k2.5',
        name: 'Kimi-K2.5 (1T MoE INT4)',
        attn_type: 'mla',
        num_layers: 61,
        total_params_b: 1000,
        n_routed: 384,
        topk: 8,
        weight_bytes_per_param: 0.5625,
        weight_precision: 'int4',
      },
    ],
  };
  const kimiCfg: SimulationRequest = {
    ...BASE_SIM,
    model: 'kimi-k2.5',
    gpu: 'mi350x',
    gpu_preset_id: 'mi350x',
    parallel: 'tp4',
    precision: 'auto',
  };
  const issues = validateSimulationConfig(kimiCfg, kimiCatalog);
  assert.equal(issues.some((i) => i.id === 'overall-hbm-oom'), false);
});

test('parseOrchestratorCli syncs gpu_preset_id, workload_buckets, qps_points, and short --modes aliases', () => {
  const parsed = parseOrchestratorCli(
    'python3 -m orchestrator run --gpu mi355x --isl 4096 --osl 512 --qps 6.5 --modes fg=fast,ki=cycle,ma=fast,sv=cycle',
    BASE_SIM
  );
  assert.equal(parsed.config.gpu, 'mi355x');
  assert.equal(parsed.config.gpu_preset_id, 'mi355x');
  assert.equal(parsed.config.gpu_arch_mode, 'preset');
  assert.equal(parsed.config.workload_buckets?.[0]?.isl, 4096);
  assert.equal(parsed.config.workload_buckets?.[0]?.osl, 512);
  assert.deepEqual(parsed.config.qps_points, [6.5]);
  assert.deepEqual(parsed.config.modes, {
    framework_graph: 'fast',
    kernel_isa: 'cycle',
    microarch: 'fast',
    serving: 'cycle',
  });
});

test('buildIoConfigForGpu preserves NVLS SHARP bandwidth and validation catches cus < xcds & allows kv_high_watermark=0.5', async () => {
  const { buildIoConfigForGpu, getGpuPresetSpec } = await import('./hwPresets');
  assert.equal(buildIoConfigForGpu('h100_sxm').sharp_reduce_gbps, 450);
  assert.equal(buildIoConfigForGpu('b200_sxm').sharp_reduce_gbps, 900);
  assert.equal(buildIoConfigForGpu('mi300x').in_network_reduction, false);

  const badCusLtXcds: SimulationRequest = {
    ...BASE_SIM,
    gpu_arch_mode: 'custom',
    gpu_preset_id: 'mi300x',
    custom_gpu: { ...getGpuPresetSpec('mi300x').spec, cus: 4, xcds: 8 },
  };
  const cusIssues = validateSimulationConfig(badCusLtXcds, MOCK_CATALOG);
  assert.ok(cusIssues.some((i) => i.id === 'phys-gpu-cus-xcds-indivisible'));

  const boundaryWm: SimulationRequest = {
    ...BASE_SIM,
    input_source: 'custom',
    custom_profile: {
      base_framework: 'sglang',
      scheduler_policy: 'prefill_prioritized_chunked',
      chunked_prefill_size: 8192,
      max_running_requests: 1280,
      hip_graph_mode: 'full_decode_only',
      kv_block_size: 1,
      gpu_mem_utilization: 0.85,
      kv_high_watermark: 0.5,
      overlap_scheduler: true,
      activation_headroom_gb: 14,
      eplb_enabled: false,
      eplb_num_redundant_experts: 0,
      spec_algorithm: 'nextn',
      mori_overlap_mode: 'serial',
      host_prep_base_us: 320,
      host_hip_graph_us_per_kernel: 0.35,
    },
  };
  const wmIssues = validateSimulationConfig(boundaryWm, MOCK_CATALOG);
  assert.equal(wmIssues.some((i) => i.id === 'l3-kv-watermark'), false);
});

test('formatL1Cli emits P0-P3A topology fabric, DCQCN/PFC, IF atomic, SDMA & HTR-MemIO flags', async () => {
  const { formatL1Cli } = await import('./cliCodec');
  const cmd = formatL1Cli({
    mode: 'cycle',
    arch: 'mi355x-8g',
    workload: 'moe-decode',
    trace: '',
    trace_preset: 'if_atomic',
    backend: 'cpu',
    threads: 4,
    cal_file: '',
    no_cal: false,
    compare_modes: false,
    fabric_topology_enabled: true,
    fabric_topology_arch: 'mi355x',
    fabric_topology_gpus: 16,
    fabric_dcqcn: true,
    fabric_pfc: true,
    atomic_if_exec: 24,
    coarse_granularity: true,
    sdma_doorbell: 200,
    run_htr_memio: true,
  });
  assert.ok(cmd.includes('--trace <preset_if_atomic.htr>'));
  assert.ok(cmd.includes('--fabric-topology-arch mi355x'));
  assert.ok(cmd.includes('--fabric-topology-gpus 16'));
  assert.ok(cmd.includes('--htr-memio-out htr_memio.json'));
  assert.ok(cmd.includes('--fabric-dcqcn 1'));
  assert.ok(cmd.includes('--fabric-pfc 1'));
  assert.ok(cmd.includes('--atomic-if-exec 24'));
  assert.ok(cmd.includes('--coarse-granularity 1'));
  assert.ok(cmd.includes('--sdma-doorbell 200'));
});

test('workloadBuckets formats exact ISL/OSL lengths without misrounding and keeps preset IDs uncorrupted', async () => {
  const {
    formatSeqLen,
    formatBucketShort,
    syncPrimaryIslOsl,
    parseCustomBucketInput,
    isIndustryBucket,
  } = await import('./workloadBuckets');
  const { INDUSTRY_WORKLOAD_BUCKETS } = await import('./hwPresets');

  assert.equal(formatSeqLen(256), '256');
  assert.equal(formatSeqLen(512), '512');
  assert.equal(formatSeqLen(832), '832');
  assert.equal(formatSeqLen(1024), '1K');
  assert.equal(formatSeqLen(1536), '1536');
  assert.equal(formatSeqLen(8192), '8K');
  assert.equal(formatBucketShort(512, 256), '512/256');
  assert.equal(formatBucketShort(8192, 1024), '8K/1K');

  // Mutating an industry preset's ISL/OSL must NOT keep the industry preset ID
  const syncedCustom = syncPrimaryIslOsl([INDUSTRY_WORKLOAD_BUCKETS[1]], 4096, 512);
  assert.equal(syncedCustom.length, 1);
  assert.equal(syncedCustom[0].id, 'custom_4096_512');
  assert.equal(isIndustryBucket(syncedCustom[0]), false);

  // Changing back to 8192/1024 restores the canonical industry preset
  const syncedBack = syncPrimaryIslOsl(syncedCustom, 8192, 1024);
  assert.equal(syncedBack[0].id, 'inferencex_8k1k');
  assert.equal(isIndustryBucket(syncedBack[0]), true);

  // parseCustomBucketInput accepts arbitrary valid integers (e.g. 512, 832, 3000) and rejects duplicates/out-of-bounds
  const valid = parseCustomBucketInput('3000', '768', [INDUSTRY_WORKLOAD_BUCKETS[1]]);
  assert.equal(valid.ok, true);
  assert.equal(valid.bucket?.id, 'custom_3000_768');
  assert.equal(valid.bucket?.isl, 3000);
  assert.equal(valid.bucket?.osl, 768);

  const dup = parseCustomBucketInput('8192', '1024', [INDUSTRY_WORKLOAD_BUCKETS[1]]);
  assert.equal(dup.ok, false);

  const low = parseCustomBucketInput('32', '512', [INDUSTRY_WORKLOAD_BUCKETS[1]]);
  assert.equal(low.ok, false);
});



