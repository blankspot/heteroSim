import type {
  AccelTier,
  L1MicroarchRequest,
  L2KernelRequest,
  L3FrameworkRequest,
  L4ServingRequest,
  LayerMode,
  PrecisionOption,
  KvDtypeOption,
  SimulationRequest,
  WorkloadDist,
  WorkloadMode,
} from '../types';
import { buildIoConfigForGpu, getGpuPresetSpec } from './hwPresets';
import { syncPrimaryIslOsl } from './workloadBuckets';

function shellQuote(val: string): string {
  if (!val) return '""';
  if (/^[a-zA-Z0-9._/:=,+-]+$/.test(val)) return val;
  return `"${val.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

/**
 * Tokenize a CLI command line respecting single and double quotes.
 */
export function tokenizeCli(cmd: string): string[] {
  const tokens: string[] = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  let escape = false;

  for (let i = 0; i < cmd.length; i += 1) {
    const ch = cmd[i];
    if (escape) {
      cur += ch;
      escape = false;
      continue;
    }
    if (ch === '\\' && quote !== "'") {
      escape = true;
      continue;
    }
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (/\s/.test(ch)) {
      if (cur.length > 0) {
        tokens.push(cur);
        cur = '';
      }
      continue;
    }
    cur += ch;
  }
  if (cur.length > 0) tokens.push(cur);
  return tokens;
}

/**
 * Serialize a SimulationRequest into an exact, copy-pasteable `python3 -m orchestrator run` CLI string.
 */
export function formatOrchestratorCli(cfg: SimulationRequest): string {
  const parts: string[] = ['python3 -m orchestrator run'];

  const profileArg =
    cfg.input_source === 'custom'
      ? cfg.custom_profile?.base_framework ?? 'sglang'
      : cfg.profile;

  parts.push(`--profile ${shellQuote(profileArg)}`);
  parts.push(`--model ${shellQuote(cfg.model)}`);
  parts.push(`--gpu ${shellQuote(cfg.gpu)}`);
  parts.push(`--parallel ${shellQuote(cfg.parallel)}`);

  if (cfg.precision && cfg.precision !== 'auto') {
    parts.push(`--precision ${shellQuote(cfg.precision)}`);
  }
  if (cfg.kv_dtype && cfg.kv_dtype !== 'auto') {
    parts.push(`--kv-dtype ${shellQuote(cfg.kv_dtype)}`);
  }

  parts.push(`--framework-mode ${cfg.modes.framework_graph}`);
  parts.push(`--kernel-mode ${cfg.modes.kernel_isa}`);
  parts.push(`--microarch-mode ${cfg.modes.microarch}`);
  parts.push(`--serving-mode ${cfg.modes.serving}`);

  if (cfg.workload_mode === 'open-loop') {
    parts.push('--workload-mode open-loop');
    parts.push(`--qps ${cfg.qps}`);
  } else {
    parts.push('--workload-mode closed-loop');
    if (cfg.concurrencies.length > 0) {
      parts.push(`--concurrencies ${cfg.concurrencies.join(' ')}`);
    }
  }

  parts.push(`--isl ${cfg.isl}`);
  parts.push(`--osl ${cfg.osl}`);

  if (cfg.workload_dist && cfg.workload_dist !== 'fixed') {
    parts.push(`--workload-dist ${cfg.workload_dist}`);
  }
  if (cfg.num_requests > 0) {
    parts.push(`--num-requests ${cfg.num_requests}`);
  }
  if (cfg.drain_tail) {
    parts.push('--drain-tail');
  }
  if (cfg.sim_tuning && Object.keys(cfg.sim_tuning).length > 0) {
    parts.push(`--sim-tuning-json ${shellQuote(JSON.stringify(cfg.sim_tuning))}`);
  }
  if (cfg.warmup_reqs === null) {
    parts.push('--warmup-reqs auto');
  } else if (cfg.warmup_reqs >= 0) {
    parts.push(`--warmup-reqs ${cfg.warmup_reqs}`);
  }
  if (cfg.mtp_k > 0) {
    parts.push(`--mtp-k ${cfg.mtp_k}`);
    parts.push(`--mtp-alpha ${cfg.mtp_alpha}`);
  }
  if (cfg.prefix_hit_rate > 0) {
    parts.push(`--prefix-hit-rate ${cfg.prefix_hit_rate}`);
  }
  if (cfg.seed !== 42) {
    parts.push(`--seed ${cfg.seed}`);
  }

  // L3 advanced
  if (cfg.launch_cmd.trim()) {
    parts.push(`--launch-cmd ${shellQuote(cfg.launch_cmd.trim())}`);
  }
  if (cfg.from_docker.trim()) {
    parts.push(`--from-docker ${shellQuote(cfg.from_docker.trim())}`);
  }
  if (cfg.from_rootfs.trim()) {
    parts.push(`--from-rootfs ${shellQuote(cfg.from_rootfs.trim())}`);
  }
  if (cfg.rocprofv3_csv.trim()) {
    parts.push(`--rocprofv3-csv ${shellQuote(cfg.rocprofv3_csv.trim())}`);
  }
  if (cfg.sglang_src?.trim()) {
    parts.push(`--sglang-src ${shellQuote(cfg.sglang_src.trim())}`);
  }
  if (cfg.dryrun_pack_dir?.trim()) {
    parts.push(`--dryrun-pack-dir ${shellQuote(cfg.dryrun_pack_dir.trim())}`);
  }
  if (cfg.accel_tier === 'near_lossless') {
    parts.push('--accel-tier near_lossless');
  }
  if (cfg.enable_pytorch_dryrun) {
    parts.push('--enable-pytorch-dryrun');
  }

  // L2 advanced & closed-loop IO / Co-Sim (R-01, R-05)
  if (cfg.manifest_path.trim()) {
    parts.push(`--manifest ${shellQuote(cfg.manifest_path.trim())}`);
  }
  if (cfg.cache_json.trim()) {
    parts.push(`--cache-json ${shellQuote(cfg.cache_json.trim())}`);
  }
  if (cfg.io_fabric?.gpus_per_node && cfg.io_fabric.gpus_per_node >= 1) {
    parts.push(`--gpus-per-node ${cfg.io_fabric.gpus_per_node}`);
  }
  if (cfg.io_mode) {
    parts.push(`--io-mode ${cfg.io_mode}`);
  }
  if (cfg.io_algo) {
    parts.push(`--io-algo ${shellQuote(cfg.io_algo)}`);
  }
  if (cfg.enable_cosim === false) {
    parts.push('--no-enable-cosim');
  } else if (cfg.enable_cosim) {
    parts.push('--enable-cosim');
  }
  if (cfg.fabric_topology === false) {
    parts.push('--no-fabric-topology');
  } else if (cfg.fabric_topology) {
    parts.push('--fabric-topology');
  }
  if (cfg.l2_warm_residency === false) {
    parts.push('--no-l2-warm-residency');
  }
  if (cfg.multi_stream_overlap === false) {
    parts.push('--no-multi-stream-overlap');
  }
  if (cfg.addrstream_path?.trim()) {
    parts.push(`--addrstream-path ${shellQuote(cfg.addrstream_path.trim())}`);
  }
  if (cfg.all_loops === false) {
    parts.push('--no-all-loops');
  } else if (cfg.all_loops) {
    parts.push('--all-loops');
  }
  if (cfg.with_microscope === false) {
    parts.push('--no-with-microscope');
  } else if (cfg.with_microscope) {
    parts.push('--with-microscope');
  }
  if (cfg.strict_layer_trace === false) {
    parts.push('--no-strict-layer-trace');
  } else if (cfg.strict_layer_trace) {
    parts.push('--strict-layer-trace');
  }
  if (cfg.lockstep_layer === false) {
    parts.push('--no-lockstep-layer');
  } else if (cfg.lockstep_layer) {
    parts.push('--lockstep-layer');
    if (cfg.lockstep_gpus && cfg.lockstep_gpus >= 2) {
      parts.push(`--lockstep-gpus ${cfg.lockstep_gpus}`);
    }
    if (cfg.lockstep_scope) {
      parts.push(`--lockstep-scope ${cfg.lockstep_scope}`);
    }
    if (cfg.lockstep_layers && cfg.lockstep_layers.trim() && cfg.lockstep_layers.trim() !== 'representative') {
      parts.push(`--lockstep-layers ${shellQuote(cfg.lockstep_layers.trim())}`);
    }
    if (cfg.lockstep_addr_trace?.trim()) {
      parts.push(`--lockstep-addr-trace ${shellQuote(cfg.lockstep_addr_trace.trim())}`);
    }
    if (cfg.lockstep_precision === 'standard' || cfg.lockstep_full_grid === false) {
      parts.push('--lockstep-precision standard');
    } else if (cfg.lockstep_precision === 'exhaustive' || cfg.lockstep_full_grid) {
      parts.push('--full-grid');
    }
    if (cfg.lockstep_megamoe_fused && cfg.lockstep_megamoe_fused !== 'auto') {
      parts.push(`--megamoe-fused ${cfg.lockstep_megamoe_fused}`);
    }
  }
  if (cfg.batch_tokens && cfg.batch_tokens > 0) {
    parts.push(`--batch-tokens ${cfg.batch_tokens}`);
  }

  // L4 PD Disaggregation (R-07)
  if (cfg.deployment_mode === 'pd_disaggregated') {
    parts.push('--deployment-mode pd_disaggregated');
    if (cfg.prefill_instances && cfg.prefill_instances !== 1) {
      parts.push(`--prefill-instances ${cfg.prefill_instances}`);
    }
    if (cfg.decode_instances && cfg.decode_instances !== 2) {
      parts.push(`--decode-instances ${cfg.decode_instances}`);
    }
    if (cfg.prefill_parallel?.trim()) {
      parts.push(`--prefill-parallel ${shellQuote(cfg.prefill_parallel.trim())}`);
    }
    if (cfg.decode_parallel?.trim()) {
      parts.push(`--decode-parallel ${shellQuote(cfg.decode_parallel.trim())}`);
    }
    if (cfg.kv_transfer_mode && cfg.kv_transfer_mode !== 'layer_pipelined') {
      parts.push(`--kv-transfer-mode ${cfg.kv_transfer_mode}`);
    }
  }

  // L1 advanced
  if (cfg.backend !== 'cpu') {
    parts.push(`--backend ${cfg.backend}`);
  }
  if (cfg.cal_file.trim()) {
    parts.push(`--cal-file ${shellQuote(cfg.cal_file.trim())}`);
  }
  if (cfg.no_cal) {
    parts.push('--no-cal');
  }
  if (cfg.threads > 0) {
    parts.push(`--threads ${cfg.threads}`);
  }
  if (cfg.workers > 0) {
    parts.push(`--workers ${cfg.workers}`);
  }
  if (cfg.backend_serial) {
    parts.push('--backend-serial');
  }
  if (cfg.steady_early_stop) {
    parts.push('--steady-early-stop');
  }
  if (cfg.adaptive_xcd_scale && cfg.adaptive_xcd_scale !== 1) {
    parts.push(`--adaptive-xcd-scale ${cfg.adaptive_xcd_scale}`);
  }
  if (cfg.fast_window_mult !== undefined && cfg.fast_window_mult > 1.0) {
    parts.push(`--fast-window ${Number(cfg.fast_window_mult.toFixed(3))}`);
  }

  return parts.join(' ');
}

const PRESET_MODES: Record<
  string,
  { framework_graph: LayerMode; kernel_isa: LayerMode; microarch: LayerMode; serving: LayerMode }
> = {
  'full-cycle': { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
  'full-fast': { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' },
};

const VALID_PRECISIONS = new Set<PrecisionOption>(['auto', 'fp8', 'fp4', 'mxfp4', 'int4', 'bf16', 'fp16']);
const VALID_KV_DTYPES = new Set<KvDtypeOption>(['auto', 'fp8', 'bf16', 'fp16']);
const VALID_DISTS = new Set<WorkloadDist>(['fixed', 'inferencex', 'gamma']);
const VALID_WM = new Set<WorkloadMode>(['closed-loop', 'open-loop']);

export interface ParsedCliResult {
  config: SimulationRequest;
  appliedFlags: string[];
  unknownTokens: string[];
}

/**
 * Parse a pasted `python3 -m orchestrator run ...` (or bare flag string) onto a base SimulationRequest.
 */
export function parseOrchestratorCli(
  rawCli: string,
  base: SimulationRequest,
  knownProfileIds?: string[]
): ParsedCliResult {
  const tokens = tokenizeCli(rawCli.trim());
  const next: SimulationRequest = {
    ...base,
    modes: { ...base.modes },
    concurrencies: [...base.concurrencies],
    custom_profile: base.custom_profile ? { ...base.custom_profile } : undefined,
  };
  const appliedFlags: string[] = [];
  const unknownTokens: string[] = [];

  // Skip leading launcher tokens: python / python3 / -m / orchestrator / run
  let i = 0;
  while (i < tokens.length && !tokens[i].startsWith('--')) {
    if (tokens[i] === '-m') {
      i += 2;
      continue;
    }
    i += 1;
  }

  const readVal = (idx: number): [string | null, number] => {
    const tok = tokens[idx];
    const eq = tok.indexOf('=');
    if (eq > 0) {
      return [tok.slice(eq + 1), idx + 1];
    }
    if (idx + 1 < tokens.length && !tokens[idx + 1].startsWith('--')) {
      return [tokens[idx + 1], idx + 2];
    }
    return [null, idx + 1];
  };

  const toMode = (v: string | null): LayerMode | null =>
    v === 'cycle' || v === 'fast' ? v : null;

  while (i < tokens.length) {
    const tok = tokens[i];
    const flag = tok.includes('=') ? tok.slice(0, tok.indexOf('=')) : tok;

    if (flag === '--no-cal') {
      next.no_cal = true;
      appliedFlags.push('--no-cal');
      i += 1;
      continue;
    }
    if (flag === '--with-cal') {
      next.no_cal = false;
      appliedFlags.push('--with-cal');
      i += 1;
      continue;
    }
    if (flag === '--enable-pytorch-dryrun') {
      next.enable_pytorch_dryrun = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-pytorch-dryrun') {
      next.enable_pytorch_dryrun = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--enable-cosim') {
      next.enable_cosim = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-enable-cosim') {
      next.enable_cosim = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--fabric-topology') {
      next.fabric_topology = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-fabric-topology') {
      next.fabric_topology = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--l2-warm-residency') {
      next.l2_warm_residency = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-l2-warm-residency') {
      next.l2_warm_residency = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--multi-stream-overlap') {
      next.multi_stream_overlap = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-multi-stream-overlap') {
      next.multi_stream_overlap = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--all-loops') {
      next.all_loops = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-all-loops') {
      next.all_loops = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--with-microscope') {
      next.with_microscope = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-with-microscope') {
      next.with_microscope = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--strict-layer-trace') {
      next.strict_layer_trace = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-strict-layer-trace') {
      next.strict_layer_trace = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--lockstep-layer') {
      next.lockstep_layer = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-lockstep-layer') {
      next.lockstep_layer = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--full-grid') {
      next.lockstep_full_grid = true;
      next.lockstep_precision = 'exhaustive';
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-full-grid') {
      next.lockstep_full_grid = false;
      next.lockstep_precision = 'standard';
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--backend-serial') {
      next.backend_serial = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--steady-early-stop') {
      next.steady_early_stop = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--drain-tail') {
      next.drain_tail = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-drain-tail') {
      next.drain_tail = false;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--concurrencies') {
      const nums: number[] = [];
      let j = i + 1;
      if (tok.includes('=')) {
        const raw = tok.slice(tok.indexOf('=') + 1);
        for (const piece of raw.split(/[,\s]+/)) {
          const n = Number.parseInt(piece, 10);
          if (Number.isInteger(n) && n >= 1 && n <= 2048) nums.push(n);
        }
        i += 1;
      } else {
        while (j < tokens.length && !tokens[j].startsWith('--')) {
          for (const piece of tokens[j].split(',')) {
            const n = Number.parseInt(piece, 10);
            if (Number.isInteger(n) && n >= 1 && n <= 2048) nums.push(n);
          }
          j += 1;
        }
        i = j;
      }
      if (nums.length > 0) {
        next.concurrencies = Array.from(new Set(nums)).sort((a, b) => a - b);
        appliedFlags.push('--concurrencies');
      }
      continue;
    }

    const [val, nextIdx] = readVal(i);
    i = nextIdx;
    if (val === null) {
      unknownTokens.push(tok);
      continue;
    }

    switch (flag) {
      case '--profile': {
        next.profile = val;
        if (val === 'sglang' || val === 'vllm') {
          next.input_source = 'custom';
          if (next.custom_profile) {
            next.custom_profile.base_framework = val;
          }
        } else if (!knownProfileIds || knownProfileIds.includes(val)) {
          next.input_source = 'public';
        }
        appliedFlags.push(flag);
        break;
      }
      case '--model':
        next.model = val;
        appliedFlags.push(flag);
        break;
      case '--gpu': {
        const g = val.toLowerCase();
        next.gpu = g;
        const preset = getGpuPresetSpec(g);
        next.gpu_preset_id = preset.id;
        next.gpu_arch_mode = 'preset';
        next.custom_gpu = { ...preset.spec };
        next.io_fabric = buildIoConfigForGpu(preset.id);
        appliedFlags.push(flag);
        break;
      }
      case '--parallel':
        next.parallel = val.toLowerCase();
        appliedFlags.push(flag);
        break;
      case '--precision': {
        const p = val.toLowerCase() as PrecisionOption;
        if (VALID_PRECISIONS.has(p)) {
          next.precision = p;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--kv-dtype': {
        const kv = val.toLowerCase() as KvDtypeOption;
        if (VALID_KV_DTYPES.has(kv)) {
          next.kv_dtype = kv;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--preset': {
        const key = val.toLowerCase();
        const presetModes = PRESET_MODES[key];
        if (presetModes) {
          next.modes = { ...presetModes };
          if (key === 'full-cycle') {
            next.io_mode = 'microarch';
            next.io_algo = 'autotune';
            next.enable_cosim = true;
            next.fabric_topology = true;
            next.all_loops = true;
            next.with_microscope = true;
            next.strict_layer_trace = true;
            next.lockstep_layer = true;
            next.lockstep_scope = 'both';
            next.lockstep_precision = 'exhaustive';
            next.lockstep_full_grid = true;
          } else if (key === 'full-fast') {
            next.io_mode = 'scalar';
            next.io_algo = 'auto';
            next.enable_cosim = false;
            next.fabric_topology = false;
            next.all_loops = false;
            next.with_microscope = false;
            next.strict_layer_trace = false;
            next.lockstep_layer = false;
            next.lockstep_scope = 'decode';
            next.lockstep_precision = 'standard';
            next.lockstep_full_grid = false;
          }
          appliedFlags.push(flag);
        }
        break;
      }
      case '--modes': {
        for (const pair of val.split(',')) {
          const [k, mVal] = pair.split('=').map((s) => s.trim());
          const m = toMode(mVal ?? null);
          if (!m) continue;
          if (k === 'framework_graph' || k === 'framework' || k === 'fg') next.modes.framework_graph = m;
          if (k === 'kernel_isa' || k === 'kernel' || k === 'ki') next.modes.kernel_isa = m;
          if (k === 'microarch' || k === 'ma') next.modes.microarch = m;
          if (k === 'serving' || k === 'sv') next.modes.serving = m;
        }
        appliedFlags.push(flag);
        break;
      }
      case '--framework-mode': {
        const m = toMode(val);
        if (m) {
          next.modes.framework_graph = m;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--kernel-mode': {
        const m = toMode(val);
        if (m) {
          next.modes.kernel_isa = m;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--microarch-mode': {
        const m = toMode(val);
        if (m) {
          next.modes.microarch = m;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--serving-mode': {
        const m = toMode(val);
        if (m) {
          next.modes.serving = m;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--isl': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n)) {
          next.isl = n;
          const targetOsl = next.workload_buckets?.[0]?.osl ?? next.osl;
          next.workload_buckets = syncPrimaryIslOsl(next.workload_buckets, n, targetOsl);
          appliedFlags.push(flag);
        }
        break;
      }
      case '--osl': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n)) {
          next.osl = n;
          const targetIsl = next.workload_buckets?.[0]?.isl ?? next.isl;
          next.workload_buckets = syncPrimaryIslOsl(next.workload_buckets, targetIsl, n);
          appliedFlags.push(flag);
        }
        break;
      }
      case '--num-requests': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.num_requests = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--sim-tuning-json': {
        try {
          const parsed = JSON.parse(val);
          if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
            next.sim_tuning = { ...(next.sim_tuning ?? {}), ...parsed };
            appliedFlags.push(flag);
          }
        } catch {
          // Ignore file path or invalid JSON in client-side CLI preview parser
        }
        break;
      }
      case '--warmup-reqs': {
        const rawW = val.trim().toLowerCase();
        if (rawW === 'auto' || rawW === 'none' || rawW === '-1') {
          next.warmup_reqs = null;
          appliedFlags.push(flag);
        } else {
          const n = Number.parseInt(val, 10);
          if (Number.isFinite(n) && n >= 0) {
            next.warmup_reqs = n;
            appliedFlags.push(flag);
          }
        }
        break;
      }
      case '--workload-dist': {
        const d = val.toLowerCase() as WorkloadDist;
        if (VALID_DISTS.has(d)) {
          next.workload_dist = d;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--workload-mode': {
        const wm = val.toLowerCase() as WorkloadMode;
        if (VALID_WM.has(wm)) {
          next.workload_mode = wm;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--qps': {
        const n = Number.parseFloat(val);
        if (Number.isFinite(n) && n > 0) {
          next.qps = n;
          next.qps_points = [n];
          appliedFlags.push(flag);
        }
        break;
      }
      case '--mtp-k': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.mtp_k = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--mtp-alpha': {
        const n = Number.parseFloat(val);
        if (Number.isFinite(n)) {
          next.mtp_alpha = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--prefix-hit-rate': {
        const n = Number.parseFloat(val);
        if (Number.isFinite(n)) {
          next.prefix_hit_rate = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--seed': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n)) {
          next.seed = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--threads': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.threads = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--workers': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.workers = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--backend': {
        if (val === 'cpu') {
          next.backend = val;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--cal-file':
        next.cal_file = val;
        appliedFlags.push(flag);
        break;
      case '--manifest':
        next.manifest_path = val;
        appliedFlags.push(flag);
        break;
      case '--cache-json':
        next.cache_json = val;
        appliedFlags.push(flag);
        break;
      case '--launch-cmd':
        next.launch_cmd = val;
        appliedFlags.push(flag);
        break;
      case '--from-docker':
        next.from_docker = val;
        appliedFlags.push(flag);
        break;
      case '--from-rootfs':
        next.from_rootfs = val;
        appliedFlags.push(flag);
        break;
      case '--rocprofv3-csv':
        next.rocprofv3_csv = val;
        appliedFlags.push(flag);
        break;
      case '--sglang-src':
        next.sglang_src = val;
        appliedFlags.push(flag);
        break;
      case '--accel-tier': {
        const t = val.toLowerCase() as AccelTier;
        if (t === 'zero_loss' || t === 'near_lossless') {
          next.accel_tier = t;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--adaptive-xcd-scale': {
        const n = Number.parseInt(val, 10);
        if (n === 1 || n === 2 || n === 4 || n === 8) {
          next.adaptive_xcd_scale = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--fast-window': {
        const n = Number.parseFloat(val);
        if (Number.isFinite(n) && n >= 1.0 && n <= 2.0) {
          next.fast_window_mult = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--dryrun-pack-dir':
        next.dryrun_pack_dir = val;
        appliedFlags.push(flag);
        break;
      case '--io-mode':
        if (val === 'microarch' || val === 'scalar') {
          next.io_mode = val;
          appliedFlags.push(flag);
        }
        break;
      case '--io-algo':
        next.io_algo = val.toLowerCase();
        appliedFlags.push(flag);
        break;
      case '--addrstream-path':
        next.addrstream_path = val;
        appliedFlags.push(flag);
        break;
      case '--lockstep-gpus': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && (n === 0 || n >= 2)) {
          next.lockstep_gpus = Math.min(64, n);
          appliedFlags.push(flag);
        }
        break;
      }
      case '--lockstep-scope':
        if (val === 'decode' || val === 'prefill' || val === 'both') {
          next.lockstep_scope = val;
          appliedFlags.push(flag);
        }
        break;
      case '--lockstep-layers':
        if (val.trim()) {
          next.lockstep_layers = val.trim();
          appliedFlags.push(flag);
        }
        break;
      case '--lockstep-precision':
        if (val === 'exhaustive' || val === 'standard') {
          next.lockstep_precision = val;
          next.lockstep_full_grid = val === 'exhaustive';
          appliedFlags.push(flag);
        }
        break;
      case '--gpus-per-node': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 1) {
          next.io_fabric = {
            ...(next.io_fabric ?? buildIoConfigForGpu(next.gpu_preset_id || next.gpu || 'mi300x')),
            gpus_per_node: n,
          };
          appliedFlags.push(flag);
        }
        break;
      }
      case '--megamoe-fused':
        if (val === 'auto' || val === 'on' || val === 'off') {
          next.lockstep_megamoe_fused = val;
          appliedFlags.push(flag);
        }
        break;
      case '--batch-tokens': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.batch_tokens = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--lockstep-addr-trace':
        next.lockstep_addr_trace = val;
        appliedFlags.push(flag);
        break;
      case '--deployment-mode':
        if (val === 'colocated' || val === 'pd_disaggregated') {
          next.deployment_mode = val;
          appliedFlags.push(flag);
        }
        break;
      case '--prefill-instances': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 1) {
          next.prefill_instances = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--decode-instances': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 1) {
          next.decode_instances = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--prefill-parallel':
        next.prefill_parallel = val.toLowerCase();
        appliedFlags.push(flag);
        break;
      case '--decode-parallel':
        next.decode_parallel = val.toLowerCase();
        appliedFlags.push(flag);
        break;
      case '--kv-transfer-mode':
        if (val === 'layer_pipelined' || val === 'blocking') {
          next.kv_transfer_mode = val;
          appliedFlags.push(flag);
        }
        break;
      case '--out-dir':
        next.out_dir_label = val;
        appliedFlags.push(flag);
        break;
      default:
        unknownTokens.push(`${flag} ${val}`);
        break;
    }
  }

  return { config: next, appliedFlags, unknownTokens };
}

export function formatL1Cli(req: L1MicroarchRequest): string {
  const traceArg = req.trace.trim()
    ? `--trace ${shellQuote(req.trace.trim())}`
    : req.trace_preset && req.trace_preset !== 'none'
      ? `--trace <preset_${req.trace_preset}.htr>`
      : `--workload ${shellQuote(req.workload)}`;
  const parts = [
    'python3 -m modules.microarch.python.cli',
    `--mode ${req.mode}`,
    `--arch ${shellQuote(req.arch)}`,
    traceArg,
    `--backend ${req.backend}`,
    `--threads ${req.threads}`,
  ];
  if (req.cal_file.trim()) parts.push(`--cal-file ${shellQuote(req.cal_file.trim())}`);
  if (req.no_cal) parts.push('--no-cal');
  if (req.compare_modes) parts.push('--compare-modes');
  if (req.fabric_topology_enabled) {
    parts.push(
      `--fabric-topology-arch ${req.fabric_topology_arch || 'mi355x'}`,
      `--fabric-topology-gpus ${req.fabric_topology_gpus || 8}`
    );
  }
  if (req.run_htr_memio && (req.trace.trim() || (req.trace_preset && req.trace_preset !== 'none'))) {
    parts.push('--htr-memio-out htr_memio.json');
  }
  parts.push('--analyze');
  const extras: string[] = [];
  if (req.fabric_topology_enabled && req.fabric_dcqcn) extras.push('--fabric-dcqcn 1');
  if (req.fabric_topology_enabled && req.fabric_pfc) extras.push('--fabric-pfc 1');
  if (req.atomic_if_exec && req.atomic_if_exec > 0) extras.push(`--atomic-if-exec ${req.atomic_if_exec}`);
  if (req.coarse_granularity) extras.push('--coarse-granularity 1');
  if (req.sdma_doorbell && req.sdma_doorbell > 0) extras.push(`--sdma-doorbell ${req.sdma_doorbell}`);
  if (req.backend_serial) extras.push('--backend-serial');
  if (req.steady_early_stop) extras.push('--steady-early-stop');
  if (req.adaptive_xcd_scale && req.adaptive_xcd_scale !== 1) {
    extras.push(`--adaptive-xcd-scale ${req.adaptive_xcd_scale}`);
  }
  if (req.fast_window_mult !== undefined && req.fast_window_mult > 1.0) {
    extras.push(`--fast-window ${Number(req.fast_window_mult.toFixed(3))}`);
  }
  if (extras.length > 0) parts.push('--extra', ...extras);
  return parts.join(' ');
}

export interface ParsedL1CliResult {
  config: L1MicroarchRequest;
  appliedFlags: string[];
  unknownTokens: string[];
}

/**
 * Parse a `python3 -m modules.microarch.python.cli ...` string onto a base L1MicroarchRequest.
 */
export function parseL1Cli(rawCli: string, base: L1MicroarchRequest): ParsedL1CliResult {
  const tokens = tokenizeCli(rawCli.trim());
  const next: L1MicroarchRequest = { ...base };
  const appliedFlags: string[] = [];
  const unknownTokens: string[] = [];

  let i = 0;
  while (i < tokens.length && !tokens[i].startsWith('--')) {
    if (tokens[i] === '-m') {
      i += 2;
      continue;
    }
    i += 1;
  }

  const readVal = (idx: number): [string | null, number] => {
    const tok = tokens[idx];
    const eq = tok.indexOf('=');
    if (eq > 0) return [tok.slice(eq + 1), idx + 1];
    if (idx + 1 < tokens.length && !tokens[idx + 1].startsWith('--')) {
      return [tokens[idx + 1], idx + 2];
    }
    return [null, idx + 1];
  };

  while (i < tokens.length) {
    const tok = tokens[i];
    const flag = tok.includes('=') ? tok.slice(0, tok.indexOf('=')) : tok;

    if (flag === '--extra' || flag === '--analyze') {
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--no-cal') {
      next.no_cal = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--compare-modes') {
      next.compare_modes = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--backend-serial') {
      next.backend_serial = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }
    if (flag === '--steady-early-stop') {
      next.steady_early_stop = true;
      appliedFlags.push(flag);
      i += 1;
      continue;
    }

    const [val, nextIdx] = readVal(i);
    i = nextIdx;
    if (val === null) {
      unknownTokens.push(tok);
      continue;
    }

    switch (flag) {
      case '--mode':
        if (val === 'fast' || val === 'cycle') {
          next.mode = val;
          appliedFlags.push(flag);
        }
        break;
      case '--arch':
        next.arch = val;
        appliedFlags.push(flag);
        break;
      case '--workload':
        next.workload = val;
        appliedFlags.push(flag);
        break;
      case '--trace':
        next.trace = val;
        appliedFlags.push(flag);
        break;
      case '--threads': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.threads = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--cal-file':
        next.cal_file = val;
        appliedFlags.push(flag);
        break;
      case '--fabric-topology-arch':
        next.fabric_topology_enabled = true;
        next.fabric_topology_arch = val;
        appliedFlags.push(flag);
        break;
      case '--fabric-topology-gpus': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 2) {
          next.fabric_topology_enabled = true;
          next.fabric_topology_gpus = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--fabric-dcqcn':
        next.fabric_dcqcn = val === '1' || val.toLowerCase() === 'true';
        appliedFlags.push(flag);
        break;
      case '--fabric-pfc':
        next.fabric_pfc = val === '1' || val.toLowerCase() === 'true';
        appliedFlags.push(flag);
        break;
      case '--atomic-if-exec': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.atomic_if_exec = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--coarse-granularity':
        next.coarse_granularity = val === '1' || val.toLowerCase() === 'true';
        appliedFlags.push(flag);
        break;
      case '--sdma-doorbell': {
        const n = Number.parseInt(val, 10);
        if (Number.isFinite(n) && n >= 0) {
          next.sdma_doorbell = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--htr-memio-out':
        next.run_htr_memio = true;
        appliedFlags.push(flag);
        break;
      case '--adaptive-xcd-scale': {
        const n = Number.parseInt(val, 10);
        if (n === 1 || n === 2 || n === 4 || n === 8) {
          next.adaptive_xcd_scale = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--fast-window': {
        const n = Number.parseFloat(val);
        if (Number.isFinite(n) && n >= 1.0 && n <= 2.0) {
          next.fast_window_mult = n;
          appliedFlags.push(flag);
        }
        break;
      }
      case '--backend':
        if (val === 'cpu') {
          next.backend = 'cpu';
          appliedFlags.push(flag);
        }
        break;
      default:
        unknownTokens.push(`${flag} ${val}`);
        break;
    }
  }

  return { config: next, appliedFlags, unknownTokens };
}

export function formatL2Cli(req: L2KernelRequest): string {
  if (req.sub_engine === 'io_collective') {
    const parts = [
      'python3 -m modules.kernel_isa.io_cli',
      `--arch ${req.io_arch}`,
      `--gpus ${req.io_gpus}`,
      `--gpus-per-node ${req.io_gpus_per_node}`,
      `--collective ${req.io_collective}`,
      `--bytes ${shellQuote(req.io_bytes)}`,
      `--algo ${req.io_algo}`,
      `--protocol ${req.io_protocol}`,
      `--fidelity ${req.io_fidelity}`,
      `--backend ${req.io_backend}`,
    ];
    if (req.io_nodes > 0) parts.push(`--nodes ${req.io_nodes}`);
    if (req.io_compute_us > 0) parts.push(`--compute-us ${req.io_compute_us}`);
    if (req.io_autotune) parts.push(`--autotune --objective ${req.io_objective}`);
    return parts.join(' ');
  }
  const parts = [
    'python3 -m modules.kernel_isa.cli',
    `--mode ${req.mode}`,
    `--microarch-mode ${req.microarch_mode}`,
    `--gpu ${req.gpu}`,
    `--suite ${req.suite}`,
  ];
  if (req.operator_backend && req.operator_backend !== 'auto') {
    parts.push(`--operator-backend ${req.operator_backend}`);
  }
  if (req.manifest_path.trim()) parts.push(`--manifest ${shellQuote(req.manifest_path.trim())}`);
  if (req.backend !== 'cpu') parts.push(`--backend ${req.backend}`);
  if (req.threads > 0) parts.push(`--threads ${req.threads}`);
  if (req.workers > 0) parts.push(`--workers ${req.workers}`);
  if (req.cal_file.trim()) parts.push(`--cal-file ${shellQuote(req.cal_file.trim())}`);
  if (req.no_cal) parts.push('--no-cal');
  if (req.cache_json.trim()) parts.push(`--cache-json ${shellQuote(req.cache_json.trim())}`);
  if (req.compare_modes) parts.push('--compare-modes');
  parts.push('--analyze');
  return parts.join(' ');
}

export function formatL3Cli(req: L3FrameworkRequest): string {
  const parts = [
    'python3 -m modules.framework_graph.cli',
    `--mode ${req.mode}`,
    `--profile ${shellQuote(req.input_source === 'custom' ? (req.custom_profile?.base_framework ?? 'sglang') : req.profile)}`,
    `--model ${shellQuote(req.model)}`,
    `--gpu ${req.gpu}`,
    `--parallel ${req.parallel}`,
  ];
  if (req.precision !== 'auto') parts.push(`--precision ${req.precision}`);
  if (req.kv_dtype !== 'auto') parts.push(`--kv-dtype ${req.kv_dtype}`);
  if (req.launch_cmd.trim()) parts.push(`--launch-cmd ${shellQuote(req.launch_cmd.trim())}`);
  if (req.from_docker.trim()) parts.push(`--from-docker ${shellQuote(req.from_docker.trim())}`);
  if (req.from_rootfs.trim()) parts.push(`--from-rootfs ${shellQuote(req.from_rootfs.trim())}`);
  if (req.rocprofv3_csv.trim()) parts.push(`--rocprofv3-csv ${shellQuote(req.rocprofv3_csv.trim())}`);
  if (req.sglang_src?.trim()) parts.push(`--sglang-src ${shellQuote(req.sglang_src.trim())}`);
  if (req.enable_pytorch_dryrun) parts.push('--enable-pytorch-dryrun');
  if (req.manifest_path.trim()) parts.push(`--manifest ${shellQuote(req.manifest_path.trim())}`);
  if (req.compare_modes) parts.push('--compare-modes');
  parts.push('--analyze');
  return parts.join(' ');
}

export function formatL4Cli(req: L4ServingRequest): string {
  const parts = [
    'python3 -m modules.serving.cli',
    `--mode ${req.mode}`,
    `--oracle-mode ${req.oracle_mode}`,
    `--microarch-mode ${req.microarch_mode}`,
  ];
  if (req.bundle_path.trim()) {
    parts.push(`--bundle ${shellQuote(req.bundle_path.trim())}`);
  } else {
    parts.push(`--profile ${shellQuote(req.input_source === 'custom' ? (req.custom_profile?.base_framework ?? 'sglang') : req.profile)}`);
    parts.push(`--model ${shellQuote(req.model)}`);
    parts.push(`--gpu ${req.gpu}`);
    parts.push(`--parallel ${req.parallel}`);
  }
  parts.push(`--workload-mode ${req.workload_mode}`);
  if (req.workload_mode === 'open-loop') {
    parts.push(`--qps ${req.qps}`);
  } else if (req.concurrencies.length > 0) {
    parts.push(`--concurrencies ${req.concurrencies.join(' ')}`);
  }
  parts.push(`--isl ${req.isl}`, `--osl ${req.osl}`);
  if (req.num_requests > 0) parts.push(`--num-requests ${req.num_requests}`);
  if (req.mtp_k > 0) parts.push(`--mtp-k ${req.mtp_k}`, `--mtp-alpha ${req.mtp_alpha}`);
  if (req.prefix_hit_rate > 0) parts.push(`--prefix-hit-rate ${req.prefix_hit_rate}`);
  if (req.seed !== 42) parts.push(`--seed ${req.seed}`);
  if (req.compare_modes) parts.push('--compare-modes');
  parts.push('--analyze');
  return parts.join(' ');
}
