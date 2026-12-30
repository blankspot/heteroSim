import test from 'node:test';
import assert from 'node:assert/strict';
import { formatOrchestratorCli, parseOrchestratorCli } from './cliCodec.ts';
import type { SimulationRequest } from '../types.ts';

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
      serving: 'fast',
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
    l2_warm_residency: true,
    multi_stream_overlap: true,
    addrstream_path: '',
    deployment_mode: 'colocated',
    prefill_instances: 1,
    decode_instances: 1,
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
    mtp_k: 0,
    mtp_alpha: 0.8,
    prefix_hit_rate: 0.0,
    seed: 42,
  };
}

test('cliCodec round-trips R-01..R-07 orchestrator flags', () => {
  const base = makeBaseConfig();
  const custom: SimulationRequest = {
    ...base,
    dryrun_pack_dir: 'artifacts/dryrun_dsr1',
    enable_pytorch_dryrun: true,
    io_mode: 'microarch',
    io_algo: 'ring',
    enable_cosim: true,
    fabric_topology: true,
    l2_warm_residency: false,
    multi_stream_overlap: false,
    addrstream_path: 'artifacts/addrstream.json',
    deployment_mode: 'pd_disaggregated',
    prefill_instances: 2,
    decode_instances: 4,
    prefill_parallel: 'tp8',
    decode_parallel: 'ep8',
    kv_transfer_mode: 'blocking',
  };

  const cli = formatOrchestratorCli(custom);
  assert.match(cli, /--dryrun-pack-dir/);
  assert.match(cli, /--enable-pytorch-dryrun/);
  assert.match(cli, /--io-mode microarch/);
  assert.match(cli, /--io-algo ring/);
  assert.match(cli, /--enable-cosim/);
  assert.match(cli, /--fabric-topology/);
  assert.match(cli, /--no-l2-warm-residency/);
  assert.match(cli, /--no-multi-stream-overlap/);
  assert.match(cli, /--addrstream-path/);
  assert.match(cli, /--deployment-mode pd_disaggregated/);
  assert.match(cli, /--prefill-instances 2/);
  assert.match(cli, /--decode-instances 4/);
  assert.match(cli, /--prefill-parallel tp8/);
  assert.match(cli, /--decode-parallel ep8/);
  assert.match(cli, /--kv-transfer-mode blocking/);

  const parsed = parseOrchestratorCli(cli, base, [base.profile]);
  assert.equal(parsed.config.dryrun_pack_dir, 'artifacts/dryrun_dsr1');
  assert.equal(parsed.config.enable_pytorch_dryrun, true);
  assert.equal(parsed.config.io_mode, 'microarch');
  assert.equal(parsed.config.io_algo, 'ring');
  assert.equal(parsed.config.enable_cosim, true);
  assert.equal(parsed.config.fabric_topology, true);
  assert.equal(parsed.config.l2_warm_residency, false);
  assert.equal(parsed.config.multi_stream_overlap, false);
  assert.equal(parsed.config.addrstream_path, 'artifacts/addrstream.json');
  assert.equal(parsed.config.deployment_mode, 'pd_disaggregated');
  assert.equal(parsed.config.prefill_instances, 2);
  assert.equal(parsed.config.decode_instances, 4);
  assert.equal(parsed.config.prefill_parallel, 'tp8');
  assert.equal(parsed.config.decode_parallel, 'ep8');
  assert.equal(parsed.config.kv_transfer_mode, 'blocking');
  assert.equal(parsed.unknownTokens.length, 0);
});

test('cliCodec round-trips full-cycle mainline flags and --preset full-cycle', () => {
  const base = makeBaseConfig();
  const fullCycle: SimulationRequest = {
    ...base,
    modes: {
      framework_graph: 'cycle',
      kernel_isa: 'cycle',
      microarch: 'cycle',
      serving: 'cycle',
    },
    io_mode: 'microarch',
    io_algo: 'autotune',
    enable_cosim: true,
    fabric_topology: true,
    all_loops: true,
    with_microscope: true,
    strict_layer_trace: true,
  };

  const cli = formatOrchestratorCli(fullCycle);
  assert.match(cli, /--io-mode microarch/);
  assert.match(cli, /--io-algo autotune/);
  assert.match(cli, /--all-loops/);
  assert.match(cli, /--with-microscope/);
  assert.match(cli, /--strict-layer-trace/);

  const parsed = parseOrchestratorCli(cli, base, [base.profile]);
  assert.equal(parsed.config.io_mode, 'microarch');
  assert.equal(parsed.config.io_algo, 'autotune');
  assert.equal(parsed.config.all_loops, true);
  assert.equal(parsed.config.with_microscope, true);
  assert.equal(parsed.config.strict_layer_trace, true);
  assert.equal(parsed.unknownTokens.length, 0);

  const presetParsed = parseOrchestratorCli(
    'python3 -m orchestrator run --preset full-cycle --parallel tp8',
    base,
    [base.profile]
  );
  assert.equal(presetParsed.config.modes.framework_graph, 'cycle');
  assert.equal(presetParsed.config.modes.kernel_isa, 'cycle');
  assert.equal(presetParsed.config.modes.microarch, 'cycle');
  assert.equal(presetParsed.config.modes.serving, 'cycle');
  assert.equal(presetParsed.config.io_mode, 'microarch');
  assert.equal(presetParsed.config.all_loops, true);
  assert.equal(presetParsed.config.with_microscope, true);
  assert.equal(presetParsed.config.strict_layer_trace, true);
  assert.equal(presetParsed.config.lockstep_layer, true);
  assert.equal(presetParsed.config.lockstep_scope, 'both');
  assert.equal(presetParsed.config.parallel, 'tp8');

  const noLsParsed = parseOrchestratorCli(
    'python3 -m orchestrator run --preset full-cycle --no-lockstep-layer',
    base,
    [base.profile]
  );
  assert.equal(noLsParsed.config.lockstep_layer, false);

  const fastParsed = parseOrchestratorCli(
    'python3 -m orchestrator run --preset full-fast',
    presetParsed.config,
    [base.profile]
  );
  assert.equal(fastParsed.config.modes.framework_graph, 'fast');
  assert.equal(fastParsed.config.modes.kernel_isa, 'fast');
  assert.equal(fastParsed.config.modes.microarch, 'fast');
  assert.equal(fastParsed.config.modes.serving, 'fast');
  assert.equal(fastParsed.config.io_mode, 'scalar');
  assert.equal(fastParsed.config.lockstep_layer, false);
  assert.equal(fastParsed.config.with_microscope, false);
});

test('cliCodec round-trips negative toggles, auto warmup, full-grid, gpus-per-node, and megamoe-fused', () => {
  const base = makeBaseConfig();
  const cfg: SimulationRequest = {
    ...base,
    modes: {
      framework_graph: 'cycle',
      kernel_isa: 'cycle',
      microarch: 'cycle',
      serving: 'cycle',
    },
    enable_cosim: false,
    fabric_topology: false,
    all_loops: false,
    with_microscope: false,
    strict_layer_trace: false,
    lockstep_layer: true,
    lockstep_full_grid: true,
    lockstep_megamoe_fused: 'on',
    batch_tokens: 128,
    warmup_reqs: null,
    io_fabric: {
      gpus_per_node: 16,
      scale_up_preset: 'nvlink5_nvswitch',
      scale_up_tech: 'NVLink-5',
      scale_up_topology: 'nvswitch_full_bisection',
      scale_up_links_per_gpu: 18,
      scale_up_bw_per_link_gbs: 50,
      scale_up_transport_format: '256B Flit',
      scale_up_flit_bytes: 256,
      scale_up_wire_eff: 0.94,
      scale_up_link_lat_ns: 200,
      scale_up_switch_lat_ns: 150,
      scale_up_credit_kb: 512,
      scale_up_flow_control: 'cbfc_llr',
      scale_up_packet_loss_rate: 0,
      scale_up_retry_lat_us: 1.0,
      scale_out_preset: 'rocev2_400g',
      scale_out_tech: 'RoCEv2-400G',
      scale_out_nics_per_gpu: 1,
      scale_out_bw_per_nic_gbs: 50,
      scale_out_mtu_bytes: 4096,
      scale_out_wire_eff: 0.92,
      scale_out_hop_lat_us: 1.2,
      scale_out_switch_lat_us: 0.8,
      scale_out_buffer_mb: 64,
      scale_out_credit_kb: 1024,
      scale_out_packet_loss_rate: 0,
      dcqcn_enabled: true,
      pfc_enabled: true,
      ecn_max_prob: 0.5,
      collective_algo: 'auto',
      io_fidelity: 'flow',
      comm_compute_overlap: true,
    },
  };

  const cli = formatOrchestratorCli(cfg);
  assert.match(cli, /--no-enable-cosim/);
  assert.match(cli, /--no-fabric-topology/);
  assert.match(cli, /--no-all-loops/);
  assert.match(cli, /--no-with-microscope/);
  assert.match(cli, /--no-strict-layer-trace/);
  assert.match(cli, /--full-grid/);
  assert.match(cli, /--megamoe-fused on/);
  assert.match(cli, /--batch-tokens 128/);
  assert.match(cli, /--warmup-reqs auto/);
  assert.match(cli, /--gpus-per-node 16/);

  const parsed = parseOrchestratorCli(cli, base, [base.profile]);
  assert.equal(parsed.config.enable_cosim, false);
  assert.equal(parsed.config.fabric_topology, false);
  assert.equal(parsed.config.all_loops, false);
  assert.equal(parsed.config.with_microscope, false);
  assert.equal(parsed.config.strict_layer_trace, false);
  assert.equal(parsed.config.lockstep_full_grid, true);
  assert.equal(parsed.config.lockstep_megamoe_fused, 'on');
  assert.equal(parsed.config.batch_tokens, 128);
  assert.equal(parsed.config.warmup_reqs, null);
  assert.equal(parsed.config.io_fabric?.gpus_per_node, 16);
  assert.equal(parsed.unknownTokens.length, 0);
});

test('cliCodec round-trips accel-tier, sglang-src, allow-unlocked, and keeps standalone L1 flags in formatL1Cli only', async () => {
  const { formatL1Cli, parseL1Cli, formatL3Cli } = await import('./cliCodec.ts');
  const base = makeBaseConfig();
  const cfg: SimulationRequest = {
    ...base,
    accel_tier: 'near_lossless',
    sglang_src: 'runs/dryrun/sglang_srt_src.tar.gz',
    allow_unlocked: true,
    // Even if set on SimulationRequest, standalone C++ L1 flags must NOT be emitted to orchestrator CLI
    backend_serial: true,
    steady_early_stop: true,
    adaptive_xcd_scale: 4,
    fast_window_mult: 1.5,
  };

  const cli = formatOrchestratorCli(cfg);
  assert.match(cli, /--accel-tier near_lossless/);
  assert.match(cli, /--sglang-src runs\/dryrun\/sglang_srt_src\.tar\.gz/);
  assert.match(cli, /--allow-unlocked/);
  assert.doesNotMatch(cli, /--backend-serial/);
  assert.doesNotMatch(cli, /--steady-early-stop/);
  assert.doesNotMatch(cli, /--adaptive-xcd-scale/);
  assert.doesNotMatch(cli, /--fast-window/);

  const parsed = parseOrchestratorCli(cli, base, [base.profile]);
  assert.equal(parsed.config.accel_tier, 'near_lossless');
  assert.equal(parsed.config.sglang_src, 'runs/dryrun/sglang_srt_src.tar.gz');
  assert.equal(parsed.config.allow_unlocked, true);
  assert.equal(parsed.unknownTokens.length, 0);

  const parsedLocked = parseOrchestratorCli(`${cli} --no-allow-unlocked`, cfg, [base.profile]);
  assert.equal(parsedLocked.config.allow_unlocked, false);

  // Default zero_loss omits --accel-tier from serialized CLI
  const defaultCli = formatOrchestratorCli({ ...base, accel_tier: 'zero_loss' });
  assert.doesNotMatch(defaultCli, /--accel-tier/);
  assert.doesNotMatch(defaultCli, /--allow-unlocked/);
  const parsedZero = parseOrchestratorCli(`${defaultCli} --accel-tier zero_loss`, cfg, [base.profile]);
  assert.equal(parsedZero.config.accel_tier, 'zero_loss');

  // L1 CLI round-trip still supports standalone heterosim_cpu diagnostic flags via --extra
  const l1Base = {
    mode: 'cycle' as const,
    arch: 'mi300x-8g',
    workload: 'moe-decode',
    trace: '',
    backend: 'cpu' as const,
    threads: 0,
    cal_file: '',
    no_cal: false,
    compare_modes: false,
  };
  const l1Cfg = {
    ...l1Base,
    backend_serial: true,
    steady_early_stop: true,
    adaptive_xcd_scale: 2 as const,
    fast_window_mult: 1.25,
  };
  const l1Cli = formatL1Cli(l1Cfg);
  assert.match(l1Cli, /--extra/);
  assert.match(l1Cli, /--backend-serial/);
  assert.match(l1Cli, /--steady-early-stop/);
  assert.match(l1Cli, /--adaptive-xcd-scale 2/);
  assert.match(l1Cli, /--fast-window 1\.25/);

  const l1Parsed = parseL1Cli(l1Cli, l1Base);
  assert.equal(l1Parsed.config.backend_serial, true);
  assert.equal(l1Parsed.config.steady_early_stop, true);
  assert.equal(l1Parsed.config.adaptive_xcd_scale, 2);
  assert.equal(l1Parsed.config.fast_window_mult, 1.25);
  assert.equal(l1Parsed.unknownTokens.length, 0);

  // L3 CLI emits --sglang-src when provided
  const l3Cli = formatL3Cli({
    input_source: 'public',
    mode: 'cycle',
    profile: base.profile,
    model: base.model,
    gpu: base.gpu,
    parallel: base.parallel,
    precision: 'auto',
    kv_dtype: 'auto',
    launch_cmd: '',
    from_docker: '',
    from_rootfs: '',
    rocprofv3_csv: '',
    sglang_src: 'runs/sglang_srt_src.tar.gz',
    enable_pytorch_dryrun: false,
    manifest_path: '',
    compare_modes: false,
  });
  assert.match(l3Cli, /--sglang-src runs\/sglang_srt_src\.tar\.gz/);
});



