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

