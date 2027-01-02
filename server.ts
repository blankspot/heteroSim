import express from 'express';
import { execFile, spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomBytes, randomUUID } from 'node:crypto';
import { constants as fsConstants, createReadStream, createWriteStream, promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pipeline } from 'node:stream/promises';
import { promisify } from 'node:util';
import type {
  ArtifactEntry,
  AsyncJobStatus,
  CatalogResponse,
  CustomGpuMicroarch,
  CustomProfileOverrides,
  FrameworkBundleOpPreview,
  FrameworkBundlePreview,
  ImageCatalogV2Summary,
  IoFabricConfig,
  JobProgress,
  LaunchGeometry,
  LayerComputeProbeResult,
  LayerIoDieMetric,
  LayerIoProbeResult,
  LayerMode,
  LockstepLayerReport,
  ModuleModes,
  ProfileEntry,
  SavedRunSummary,
  SimulationRequest,
  SimulationRunPayload,
  SloTargets,
  WorkloadBucket,
} from './src/types';
import { buildIoConfigForGpu, getGpuPresetSpec } from './src/utils/hwPresets';
import { resolveParallelGpuCount, validateHardwareAndIoFeasibility } from './src/utils/simValidation';
import {
  computeProgressEta,
  evaluateImageCatalogCoverage,
  type PreflightCatalogMeta,
  type PreflightKernelEntry,
} from './src/utils/imagePreflight';

const execFileAsync = promisify(execFile);
const REPO_ROOT = process.env.HETEROSIM_REPO_ROOT
  ? path.resolve(process.env.HETEROSIM_REPO_ROOT)
  : process.cwd();
const RUNS_UI_ROOT = path.join(REPO_ROOT, 'runs', 'ui');
const IMAGE_CATALOGS_ROOT = path.join(REPO_ROOT, 'runs', 'image_catalogs');
const SAFE_CATALOG_ID_RE = /^[a-zA-Z0-9._-]{1,96}$/;
const PORT = Number.parseInt(process.env.PORT ?? process.env.HETEROSIM_PORT ?? '3000', 10) || 3000;
const HOST = process.env.HETEROSIM_HOST ?? '0.0.0.0';
const WEB_ORACLE_CACHE_JSON = path.join(os.tmpdir(), 'heterosim_web_oracle_cache.json');

const ALLOWED_GPUS = new Set(['mi300x', 'mi325x', 'mi350x', 'mi355x']);
const ALLOWED_PRECISIONS = new Set(['fp8', 'fp4', 'mxfp4', 'int4', 'bf16', 'fp16']);
const ALLOWED_KV_DTYPES = new Set(['fp8', 'bf16', 'fp16']);
const ALLOWED_WORKLOAD_DISTS = new Set(['fixed', 'inferencex', 'gamma']);
const ALLOWED_L1_ARCHS = new Set([
  'toy',
  'mi300x',
  'mi300x-hf',
  'mi300x-8g',
  'mi325x',
  'mi325x-hf',
  'mi325x-8g',
  'mi350x',
  'mi350x-hf',
  'mi350x-8g',
  'mi355x',
  'mi355x-hf',
  'mi355x-8g',
]);
const ALLOWED_L1_WORKLOADS = new Set(['attn', 'fmha', 'mla', 'gemm', 'moe', 'moe-decode', 'moe-prefill']);
const ALLOWED_L2_BACKENDS = new Set([
  'auto',
  'atom',
  'aiter',
  'mori',
  'rccl',
  'hip',
  'tilelang',
  'hipblaslt',
  'flash_attn_rocm',
  'triton_amd',
  'pytorch',
]);
const ALLOWED_COLLECTIVES = new Set([
  'allreduce',
  'alltoall',
  'allgather',
  'reducescatter',
  'sendrecv',
  'broadcast',
  'barrier',
  'pd_kv_transfer',
]);
const ALLOWED_PARALLELS = [
  'ep8',
  'tp8',
  'tp4',
  'tp2',
  'tp1',
  'dp8ep8',
  'ep16',
  'ep32',
  'ep64',
  'ep128',
  'tp8_pp8',
];
const COMPOSITE_PARALLEL_RE = /^(?:dp\d+|tp\d+|ep\d+|pp\d+)(?:_?(?:dp\d+|tp\d+|ep\d+|pp\d+))*$/i;
const SAFE_ID_RE = /^[a-zA-Z0-9._-]+$/;

function sanitizeParallel(value: unknown, fallback = 'ep8'): string {
  const s = String(value ?? '').trim().toLowerCase();
  if (!s) return fallback;
  if (ALLOWED_PARALLELS.includes(s) || (s.length <= 32 && COMPOSITE_PARALLEL_RE.test(s))) {
    return s;
  }
  return fallback;
}

function sanitizeMode(value: unknown, fallback: LayerMode = 'fast'): LayerMode {
  return value === 'cycle' || value === 'fast' ? value : fallback;
}

function sanitizeModes(input: Partial<ModuleModes> | undefined, fallback: ModuleModes): ModuleModes {
  return {
    framework_graph: sanitizeMode(input?.framework_graph, fallback.framework_graph),
    kernel_isa: sanitizeMode(input?.kernel_isa, fallback.kernel_isa),
    microarch: sanitizeMode(input?.microarch, fallback.microarch),
    serving: sanitizeMode(input?.serving, fallback.serving),
  };
}

function sanitizeInt(value: unknown, min: number, max: number, fallback: number): number {
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, Math.round(num)));
}

function sanitizeFloat(value: unknown, min: number, max: number, fallback: number): number {
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, num));
}

function sanitizeConcurrencies(input: unknown): number[] {
  if (!Array.isArray(input)) return [9, 17, 28];
  const set = new Set<number>();
  for (const item of input) {
    const n = Number(item);
    if (Number.isInteger(n) && n >= 1 && n <= 2048) {
      set.add(n);
    }
  }
  const arr = Array.from(set).sort((a, b) => a - b).slice(0, 12);
  return arr.length > 0 ? arr : [9, 17, 28];
}

function sanitizeId(value: unknown, fallback: string): string {
  if (typeof value === 'string' && SAFE_ID_RE.test(value.trim())) {
    return value.trim();
  }
  return fallback;
}

function sanitizeSafeText(value: unknown, maxLen = 1024): string {
  if (typeof value !== 'string') return '';
  return value.replace(/\0/g, '').trim().slice(0, maxLen);
}

function sanitizeQpsPoints(input: unknown, fallbackQps: number): number[] {
  if (!Array.isArray(input)) return [fallbackQps];
  const uniq = new Set<number>();
  for (const v of input) {
    const num = Number(v);
    if (Number.isFinite(num) && num > 0 && num <= 1000) {
      uniq.add(Math.round(num * 1000) / 1000);
    }
  }
  const arr = Array.from(uniq).sort((a, b) => a - b).slice(0, 8);
  return arr.length > 0 ? arr : [fallbackQps];
}

function resolveSafeArtifactPath(rawPath: string): string | null {
  const cleaned = sanitizeSafeText(rawPath, 512);
  if (!cleaned) return null;
  if (cleaned === WEB_ORACLE_CACHE_JSON || path.resolve(cleaned) === path.resolve(WEB_ORACLE_CACHE_JSON)) {
    return path.resolve(WEB_ORACLE_CACHE_JSON);
  }
  const resolved = path.isAbsolute(cleaned) ? path.resolve(cleaned) : path.resolve(REPO_ROOT, cleaned);
  const rel = path.relative(REPO_ROOT, resolved);
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
    return null;
  }
  const topSegment = rel.split(path.sep)[0];
  if (!['runs', 'tools', 'modules', 'orchestrator'].includes(topSegment)) {
    return null;
  }
  return resolved;
}

function resolveSafeImageCatalogDir(rawId: unknown): { catalogId: string; absDir: string } | null {
  const cid = typeof rawId === 'string' ? rawId.trim() : '';
  if (!cid || cid === 'builtin' || !SAFE_CATALOG_ID_RE.test(cid)) {
    return null;
  }
  const rootAbs = path.resolve(IMAGE_CATALOGS_ROOT);
  const resolved = path.resolve(rootAbs, cid);
  if (!resolved.startsWith(rootAbs + path.sep)) {
    return null;
  }
  return { catalogId: cid, absDir: resolved };
}

async function createRunArtifactDir(prefix: string): Promise<{
  runId: string;
  absDir: string;
  relDir: string;
}> {
  await fs.mkdir(RUNS_UI_ROOT, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const shortId = randomUUID().slice(0, 6);
  const runId = `${prefix}-${stamp}-${shortId}`;
  const absDir = path.join(RUNS_UI_ROOT, runId);
  await fs.mkdir(absDir, { recursive: true });

  // Prune old UI run directories beyond 80 most recent
  try {
    const entries = await fs.readdir(RUNS_UI_ROOT, { withFileTypes: true });
    const dirs = entries.filter((e) => e.isDirectory()).map((e) => e.name);
    if (dirs.length > 80) {
      const stats = await Promise.all(
        dirs.map(async (name) => {
          const full = path.join(RUNS_UI_ROOT, name);
          const st = await fs.stat(full).catch(() => null);
          return { full, mtime: st?.mtimeMs ?? 0 };
        })
      );
      stats.sort((a, b) => b.mtime - a.mtime);
      for (const old of stats.slice(80)) {
        await fs.rm(old.full, { recursive: true, force: true }).catch(() => {});
      }
    }
  } catch {
    // ignore cleanup failures
  }

  return {
    runId,
    absDir,
    relDir: path.relative(REPO_ROOT, absDir).split(path.sep).join('/'),
  };
}

async function collectArtifacts(
  specs: Array<{
    absPath: string;
    layer: ArtifactEntry['layer'];
    description: string;
    displayName?: string;
  }>
): Promise<ArtifactEntry[]> {
  const out: ArtifactEntry[] = [];
  for (const spec of specs) {
    try {
      const st = await fs.stat(spec.absPath);
      if (!st.isFile()) continue;
      const isInsideRepo = !path.relative(REPO_ROOT, spec.absPath).startsWith('..');
      const relPath = isInsideRepo
        ? path.relative(REPO_ROOT, spec.absPath).split(path.sep).join('/')
        : spec.absPath;
      out.push({
        name: spec.displayName ?? path.basename(spec.absPath),
        rel_path: relPath,
        abs_path: spec.absPath,
        size_bytes: st.size,
        layer: spec.layer,
        description: spec.description,
      });
    } catch {
      // skip missing optional artifacts
    }
  }
  return out;
}

async function writeCustomProfileJson(
  runDir: string,
  overrides: Partial<CustomProfileOverrides> | undefined
): Promise<string> {
  const baseFw = overrides?.base_framework === 'vllm' ? 'vllm' : 'sglang';
  const payload: Record<string, unknown> = {
    profile_id: 'custom_user_environment',
    framework: baseFw,
    display_name: sanitizeSafeText(overrides?.display_name, 120) || `Custom ${baseFw.toUpperCase()} Environment`,
    scheduler_policy: sanitizeSafeText(overrides?.scheduler_policy, 64) || 'prefill_prioritized_chunked',
    chunked_prefill_size: sanitizeInt(overrides?.chunked_prefill_size, 256, 131072, 8192),
    max_running_requests: sanitizeInt(overrides?.max_running_requests, 1, 16384, 1280),
    hip_graph_mode: sanitizeSafeText(overrides?.hip_graph_mode, 64) || 'full_decode_only',
    kv_block_size: sanitizeInt(overrides?.kv_block_size, 1, 256, baseFw === 'vllm' ? 16 : 1),
    gpu_mem_utilization: sanitizeFloat(overrides?.gpu_mem_utilization, 0.2, 0.98, 0.85),
    kv_high_watermark: sanitizeFloat(overrides?.kv_high_watermark, 0.5, 0.995, 0.96),
    overlap_scheduler: overrides?.overlap_scheduler !== false,
    activation_headroom_gb: sanitizeFloat(overrides?.activation_headroom_gb, 1.0, 64.0, 14.0),
    eplb_enabled: Boolean(overrides?.eplb_enabled),
    eplb_num_redundant_experts: sanitizeInt(overrides?.eplb_num_redundant_experts, 0, 64, 0),
    spec_algorithm: sanitizeSafeText(overrides?.spec_algorithm, 32) || 'nextn',
    mori_overlap_mode: sanitizeSafeText(overrides?.mori_overlap_mode, 32) || 'serial',
    host_prep_base_us: sanitizeFloat(overrides?.host_prep_base_us, 0, 5000, 320),
    host_hip_graph_us_per_kernel: sanitizeFloat(overrides?.host_hip_graph_us_per_kernel, 0, 50, 0.35),
  };
  const outPath = path.join(runDir, '00_custom_profile.json');
  await fs.writeFile(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf-8');
  return outPath;
}

async function writeCustomHwSpecJson(
  runDir: string,
  gpuSpec: CustomGpuMicroarch,
  ioFabric: IoFabricConfig
): Promise<string> {
  const payload = {
    schema: 'heterosim_custom_hw_v1',
    gpu: gpuSpec,
    io: ioFabric,
  };
  const outPath = path.join(runDir, '00_custom_hw_spec.json');
  await fs.writeFile(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf-8');
  return outPath;
}

async function writeCustomIoCalJson(
  runDir: string,
  nativeGpu: string,
  gpuSpec: CustomGpuMicroarch,
  ioFabric: IoFabricConfig
): Promise<string> {
  // Load base calibration_io.json so defaults.coherence, defaults.energy, full DCQCN parameters,
  // and per-architecture iod_hop_lat_us are preserved instead of wiped out.
  let baseCal: Record<string, unknown> = {};
  try {
    const basePath = path.join(REPO_ROOT, 'modules', 'microarch', 'config', 'calibration_io.json');
    const raw = await fs.readFile(basePath, 'utf-8');
    baseCal = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    baseCal = {};
  }
  const baseDefaults = (baseCal.defaults && typeof baseCal.defaults === 'object'
    ? baseCal.defaults
    : {}) as Record<string, Record<string, unknown>>;
  const baseArchMap = (baseCal.arch && typeof baseCal.arch === 'object'
    ? baseCal.arch
    : {}) as Record<string, Record<string, unknown>>;

  const suLoss = Math.max(0, Math.min(0.25, Number(ioFabric.scale_up_packet_loss_rate) || 0));
  const soLoss = Math.max(0, Math.min(0.25, Number(ioFabric.scale_out_packet_loss_rate) || 0));
  const suRetry = Math.max(0, Number(ioFabric.scale_up_retry_lat_us) || 1.2);
  const suLinks = Math.max(1, Math.round(Number(ioFabric.scale_up_links_per_gpu) || 7));
  const suBwLink = Math.max(1, Number(ioFabric.scale_up_bw_per_link_gbs) || 64);
  const suLinkLatUs = Math.max(0.04, (Number(ioFabric.scale_up_link_lat_ns) || 450) / 1000.0);
  const suSwitchLatUs = Math.max(0, (Number(ioFabric.scale_up_switch_lat_ns) || 0) / 1000.0);
  const suTopoRaw = String(ioFabric.scale_up_topology || 'full_mesh').trim().toLowerCase();
  const suTopoAlias: Record<string, string> = {
    nvswitch_full_bisection: 'nvswitch',
    pod_switch_single_hop: 'ualink_switch',
    pcie_switch_tree: 'pcie_tree',
    ring_2d: 'torus_2d',
  };
  const suTopoMapped = suTopoAlias[suTopoRaw] ?? suTopoRaw;
  const validSuTopos = new Set([
    'full_mesh', 'nvswitch', 'switch', 'ualink_switch', 'switched', 'pcie_tree',
    'ring', 'torus', 'torus_2d', '2d_torus',
  ]);
  const suTopo = validSuTopos.has(suTopoMapped) ? suTopoMapped : 'full_mesh';
  const nicBw = Math.max(1, Number(ioFabric.scale_out_bw_per_nic_gbs) || 50);
  const nicLatUs = Math.max(0.1, Number(ioFabric.scale_out_hop_lat_us) || 1.4);
  const switchLatUs = Math.max(0.05, Number(ioFabric.scale_out_switch_lat_us) || 0.8);
  const nicsPerGpu = Math.max(1, Math.min(8, Math.round(Number(ioFabric.scale_out_nics_per_gpu) || 1)));
  const gpusPerNode = Math.max(1, Math.min(128, Math.round(Number(ioFabric.gpus_per_node) || 8)));
  const isPcieGen6 =
    ioFabric.scale_up_preset === 'pcie_gen6' ||
    String(ioFabric.scale_up_tech || '').toLowerCase().includes('pcie-gen6') ||
    String(ioFabric.scale_up_tech || '').toLowerCase() === 'pcie_gen6';

  const makeArchEntry = (archKey: string) => {
    const baseEntry = baseArchMap[archKey] ?? {};
    return {
      ...baseEntry,
      sdf_lanes: Math.max(1, Math.round(gpuSpec.sdf_lanes || 4)),
      sdf_wire_eff: typeof baseEntry.sdf_wire_eff === 'number' ? baseEntry.sdf_wire_eff : 1.0,
      iod_hop_lat_us: typeof baseEntry.iod_hop_lat_us === 'number' ? baseEntry.iod_hop_lat_us : 0.022,
      scale_up_topology: suTopo,
      xgmi_links_per_gpu: suLinks,
      xgmi_raw_gbs: Number(suBwLink.toFixed(3)),
      xgmi_wire_eff: Number(Math.max(0.1, Math.min(0.995, ioFabric.scale_up_wire_eff)).toFixed(4)),
      xgmi_prop_us: Number(suLinkLatUs.toFixed(4)),
      scale_up_switch_lat_us: Number(suSwitchLatUs.toFixed(4)),
      scale_up_packet_loss_rate: Number(suLoss.toFixed(6)),
      scale_up_retry_lat_us: Number(suRetry.toFixed(4)),
      xgmi_credit_bytes: Math.max(1024, Math.round((ioFabric.scale_up_credit_kb || 64) * 1024)),
      gpus_per_node: gpusPerNode,
      nics_per_gpu: nicsPerGpu,
      nic_raw_gbs: Number(nicBw.toFixed(3)),
      nic_wire_eff: Number(Math.max(0.1, Math.min(0.995, ioFabric.scale_out_wire_eff)).toFixed(4)),
      nic_hop_lat_us: Number(nicLatUs.toFixed(4)),
      scale_out_packet_loss_rate: Number(soLoss.toFixed(6)),
      switch_lat_us: Number(switchLatUs.toFixed(4)),
      nic_mtu_bytes: Math.max(256, Math.round(ioFabric.scale_out_mtu_bytes || 4096)),
      nic_credit_bytes: Math.max(4096, Math.round((ioFabric.scale_out_credit_kb || 1024) * 1024)),
      pcie_gbps: isPcieGen6 ? 128.0 : 64.0,
      pcie_wire_eff: typeof baseEntry.pcie_wire_eff === 'number' ? baseEntry.pcie_wire_eff : 0.92,
      hbm_stream_eff: Number(Math.max(0.1, Math.min(0.99, gpuSpec.hbm_stream_eff)).toFixed(4)),
      hbm_lat_ns: Number(Math.max(50, gpuSpec.hbm_lat_ns || 350).toFixed(1)),
      l2_bw_gbps: Number(Math.max(1000, gpuSpec.l2_bw_gbps || 34406).toFixed(1)),
    };
  };

  const payload: Record<string, unknown> = {
    ...baseCal,
    schema_version: '1.0',
    enabled: 1,
    provenance: {
      ...(baseCal.provenance && typeof baseCal.provenance === 'object' ? baseCal.provenance : {}),
      source: 'HeteroSim UI Custom IO Fabric',
      scale_up_tech: ioFabric.scale_up_tech,
      scale_up_transport: ioFabric.scale_up_transport_format,
      scale_out_tech: ioFabric.scale_out_tech,
    },
    defaults: {
      ...baseDefaults,
      dcqcn: {
        ...(baseDefaults.dcqcn ?? {}),
        enabled: ioFabric.dcqcn_enabled ? 1 : 0,
        ecn_max_prob: Number(Math.max(0, Math.min(1, ioFabric.ecn_max_prob ?? 0.5)).toFixed(3)),
        pfc_enable: ioFabric.pfc_enabled ? 1 : 0,
        shared_buffer_pool_bytes: Math.max(1024 * 1024, Math.round((ioFabric.scale_out_buffer_mb || 64) * 1024 * 1024)),
      },
    },
    arch: {
      ...baseArchMap,
      mi300x: makeArchEntry('mi300x'),
      mi325x: makeArchEntry('mi325x'),
      mi350x: makeArchEntry('mi350x'),
      mi355x: makeArchEntry('mi355x'),
      [nativeGpu]: makeArchEntry(nativeGpu),
    },
  };
  const outPath = path.join(runDir, '00_custom_io_cal.json');
  await fs.writeFile(outPath, JSON.stringify(payload, null, 2) + '\n', 'utf-8');
  return outPath;
}

function mapCollectiveAlgoForIoCli(algo: string | undefined): string {
  switch (algo) {
    case 'ring':
      return 'ring';
    case 'tree':
      return 'tree';
    case 'halving_doubling':
      return 'rhd';
    case 'alltoall_direct':
      return 'direct';
    case 'hierarchical':
      return 'hierarchical';
    default:
      return 'auto';
  }
}

function parseIoProbeResult(
  raw: Record<string, unknown>,
  fallback: { collective: string; msg_bytes: number; gpus: number; nodes: number; gpus_per_node: number; fidelity: string }
): LayerIoProbeResult {
  const meta = (raw.metadata && typeof raw.metadata === 'object' ? raw.metadata : {}) as Record<string, unknown>;
  const linksRaw = Array.isArray(raw.link_metrics)
    ? raw.link_metrics
    : Array.isArray(raw.bottleneck_links) && typeof raw.bottleneck_links[0] === 'object'
      ? raw.bottleneck_links
      : Array.isArray(raw.top_links)
        ? raw.top_links
        : [];
  const bottleneck_links = linksRaw
    .filter((item) => {
      const rec = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      return Number(rec.busy_us ?? rec.tx_bytes ?? rec.utilization_pct ?? 0) > 0;
    })
    .slice(0, 6)
    .map((item) => {
      const rec = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      const utilRaw = Number(rec.utilization_pct ?? rec.util_pct ?? Number(rec.utilization ?? 0) * 100);
      const bytesRaw = Number(rec.tx_bytes ?? rec.bytes ?? rec.total_bytes ?? 0);
      return {
        link_id: String(rec.link_id ?? rec.id ?? rec.name ?? 'link'),
        link_type: String(rec.kind ?? rec.link_type ?? rec.type ?? 'fabric'),
        utilization_pct: Number.isFinite(utilRaw) ? Number(utilRaw.toFixed(1)) : 0,
        bytes_mb: Number.isFinite(bytesRaw) ? Number((bytesRaw / (1024 * 1024)).toFixed(2)) : Number(rec.bytes_mb ?? 0),
        ecn_marks: typeof rec.ecn_marks === 'number' ? rec.ecn_marks : undefined,
        credit_stalls: typeof rec.credit_stalls === 'number' ? rec.credit_stalls : undefined,
      };
    });

  const makespan = Number(meta.io_makespan_us ?? raw.makespan_us ?? raw.total_us ?? raw.latency_us ?? 0);
  const exposed = Number(raw.exposed_io_us ?? raw.exposed_us ?? makespan);
  const overlapPct =
    typeof raw.overlap_pct === 'number'
      ? raw.overlap_pct
      : makespan > 0
        ? Math.max(0, Math.min(100, ((makespan - exposed) / makespan) * 100))
        : 0;

  const collective = String(meta.collective ?? raw.collective ?? fallback.collective);
  const msgBytes = Number(raw.msg_bytes ?? fallback.msg_bytes);
  const gpus = Number(raw.gpus ?? fallback.gpus);
  let effBw = Number(raw.eff_bw_gbs ?? raw.algbw_gbps ?? raw.busbw_gbps ?? raw.effective_bw_gbps ?? 0);
  if ((!Number.isFinite(effBw) || effBw <= 0) && makespan > 0 && msgBytes > 0) {
    const algBwGbs = msgBytes / (makespan * 1000.0); // bytes / (us * 1e-6) / 1e9 = bytes / (us * 1000)
    const busFactor =
      collective === 'allreduce' && gpus > 1
        ? (2 * (gpus - 1)) / gpus
        : (collective === 'alltoall' || collective === 'allgather' || collective === 'reducescatter') && gpus > 1
          ? (gpus - 1) / gpus
          : 1.0;
    effBw = algBwGbs * busFactor;
  }

  const p50Val = Number(raw.latency_p50_us ?? raw.p50_us);
  const p99Val = Number(raw.latency_p99_us ?? raw.p99_us);
  const totalWireBytes = Number(meta.total_wire_bytes ?? raw.total_bytes_moved);
  const numFlows = Number(meta.num_flows ?? raw.num_flows);
  const numPackets = Number(meta.num_packets ?? raw.num_packets);
  const phasesUs = Array.isArray(raw.phases_us)
    ? (raw.phases_us as unknown[]).map((v) => Number(Number(v ?? 0).toFixed(2)))
    : undefined;
  const phaseNames = Array.isArray(meta.phase_names)
    ? (meta.phase_names as unknown[]).map(String)
    : undefined;
  const dieMetricsRaw = Array.isArray(raw.die_metrics) ? raw.die_metrics : [];
  const die_metrics: LayerIoDieMetric[] = dieMetricsRaw.slice(0, 12).map((item) => {
    const rec = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
    return {
      die_id: String(rec.die_id ?? 'die'),
      kind: String(rec.kind ?? 'xcd'),
      gpu_index: Number(rec.gpu_index ?? 0),
      tx_bytes: Number(rec.tx_bytes ?? 0),
      rx_bytes: Number(rec.rx_bytes ?? 0),
      hbm_bytes: Number(rec.hbm_bytes ?? 0),
      l2_bytes: Number(rec.l2_bytes ?? 0),
      fabric_bytes: Number(rec.fabric_bytes ?? 0),
    };
  });

  return {
    collective,
    msg_bytes: msgBytes,
    gpus,
    nodes: Number(raw.nodes ?? fallback.nodes),
    gpus_per_node: Number(raw.gpus_per_node ?? fallback.gpus_per_node),
    algo: String(meta.algo ?? raw.algo ?? raw.selected_algo ?? 'auto'),
    fidelity: String(raw.fidelity ?? fallback.fidelity),
    makespan_us: Number.isFinite(makespan) ? Number(makespan.toFixed(2)) : 0,
    exposed_io_us: Number.isFinite(exposed) ? Number(exposed.toFixed(2)) : 0,
    overlap_pct: Number.isFinite(overlapPct) ? Number(overlapPct.toFixed(1)) : 0,
    eff_bw_gbs: Number.isFinite(effBw) ? Number(effBw.toFixed(2)) : 0,
    p50_us: Number.isFinite(p50Val) ? Number(p50Val.toFixed(2)) : undefined,
    p99_us: Number.isFinite(p99Val) ? Number(p99Val.toFixed(2)) : undefined,
    total_bytes_moved: Number.isFinite(totalWireBytes) ? totalWireBytes : undefined,
    num_flows: Number.isFinite(numFlows) ? numFlows : undefined,
    num_packets: Number.isFinite(numPackets) ? numPackets : undefined,
    phases_us: phasesUs,
    phase_names: phaseNames,
    die_metrics,
    bottleneck_links,
  };
}

function summarizeOpRecord(raw: unknown): FrameworkBundleOpPreview {
  const rec = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const coRole = typeof rec.co_role === 'string' ? rec.co_role : '';
  const coKernel =
    typeof rec.co_kernel === 'string'
      ? rec.co_kernel
      : typeof rec.co_name === 'string'
        ? rec.co_name
        : typeof rec.bound_co === 'string'
          ? rec.bound_co
          : typeof rec.kernel === 'string'
            ? rec.kernel
            : '';
  const boundCo = Boolean(rec.bound_co || coKernel || coRole);
  const paramsObj = rec.params && typeof rec.params === 'object' ? (rec.params as Record<string, unknown>) : (rec.dims && typeof rec.dims === 'object' ? (rec.dims as Record<string, unknown>) : undefined);
  const dims = paramsObj ? JSON.stringify(paramsObj) : undefined;
  const deps = Array.isArray(rec.deps) ? (rec.deps as unknown[]).map(String) : undefined;
  const parseLaunchGeom = (val: unknown): LaunchGeometry | undefined => {
    if (!val || typeof val !== 'object') return undefined;
    const g = val as Record<string, unknown>;
    if (!Array.isArray(g.grid) || !Array.isArray(g.block)) return undefined;
    return {
      grid: [Number(g.grid[0] ?? 1), Number(g.grid[1] ?? 1), Number(g.grid[2] ?? 1)],
      block: [Number(g.block[0] ?? 1), Number(g.block[1] ?? 1), Number(g.block[2] ?? 1)],
      threads_per_block: Number(g.threads_per_block ?? 256),
      total_blocks: Number(g.total_blocks ?? 1),
      total_threads: Number(g.total_threads ?? 256),
      wavefront_size: Number(g.wavefront_size ?? 64),
      waves_per_block: Number(g.waves_per_block ?? 4),
      tile: Array.isArray(g.tile) ? g.tile.map(Number) : undefined,
      shared_mem_bytes: g.shared_mem_bytes !== undefined ? Number(g.shared_mem_bytes) : undefined,
      ref_batch_tokens: g.ref_batch_tokens !== undefined ? Number(g.ref_batch_tokens) : undefined,
      source: String(g.source ?? 'l3_framework_graph'),
    };
  };
  return {
    op_id: typeof rec.op_id === 'string' ? rec.op_id : undefined,
    name: String(rec.name ?? rec.op_name ?? 'op'),
    op_type: String(rec.op_type ?? rec.type ?? 'unknown'),
    co_role: coRole || undefined,
    co_kernel: coKernel || undefined,
    bound_co: boundCo,
    bound_prefill_co: typeof rec.bound_prefill_co === 'string' ? rec.bound_prefill_co : undefined,
    parallel_scope: typeof rec.parallel_scope === 'string' ? rec.parallel_scope : undefined,
    stream: typeof rec.stream === 'string' ? rec.stream : undefined,
    graph_capture: typeof rec.graph_capture === 'string' ? rec.graph_capture : undefined,
    overlap_group: typeof rec.overlap_group === 'string' ? rec.overlap_group : undefined,
    deps,
    overlap: Boolean(rec.overlap || rec.can_overlap || rec.overlap_group),
    shape_hint: dims,
    params: paramsObj,
    launch_geometry: parseLaunchGeom(rec.launch_geometry),
    prefill_launch_geometry: parseLaunchGeom(rec.prefill_launch_geometry),
  };
}

async function extractFrameworkBundlePreview(bundlePath: string): Promise<FrameworkBundlePreview | null> {
  try {
    const raw = JSON.parse(await fs.readFile(bundlePath, 'utf-8')) as Record<string, unknown>;
    const execGraph = (raw.execution_graph && typeof raw.execution_graph === 'object'
      ? raw.execution_graph
      : {}) as Record<string, unknown>;
    const denseAll = Array.isArray(execGraph.dense_layer_ops) ? execGraph.dense_layer_ops : [];
    const moeAll = Array.isArray(execGraph.moe_layer_ops) ? execGraph.moe_layer_ops : [];
    const prefillDenseAll = Array.isArray(execGraph.prefill_dense_layer_ops)
      ? execGraph.prefill_dense_layer_ops
      : [];
    const prefillMoeAll = Array.isArray(execGraph.prefill_moe_layer_ops)
      ? execGraph.prefill_moe_layer_ops
      : [];
    const tailAll = Array.isArray(execGraph.tail_ops) ? execGraph.tail_ops : [];
    const mtpAll = Array.isArray(execGraph.mtp_draft_ops) ? execGraph.mtp_draft_ops : [];
    return {
      mode: String(raw.mode ?? 'fast'),
      framework: String(raw.framework ?? 'unknown'),
      parallel: String(raw.parallel ?? ''),
      gpu: String(raw.gpu ?? ''),
      gfx_arch: String(raw.gfx_arch ?? ''),
      model_spec: (raw.model_spec as Record<string, unknown>) ?? {},
      framework_profile: (raw.framework_profile as Record<string, unknown>) ?? {},
      framework_features: (execGraph.framework_features as Record<string, unknown>) ?? {},
      ...(execGraph.stream_event_graph && typeof execGraph.stream_event_graph === 'object'
        ? { stream_event_graph: execGraph.stream_event_graph as Record<string, unknown> }
        : {}),
      hbm_budget: (raw.hbm_budget as FrameworkBundlePreview['hbm_budget']) ?? {
        hbm_usable_gb: 0,
        weights_per_gpu_gb: 0,
        kv_pool_per_gpu_gb: 0,
        max_tokens_per_gpu: 0,
        total_cluster_kv_tokens: 0,
      },
      topology:
        ((execGraph.topology as Record<string, unknown>) ??
          ((raw.provenance as Record<string, unknown>)?.topology as Record<string, unknown>) ??
          {}),
      provenance: (raw.provenance as Record<string, unknown>) ?? {},
      dense_layer_ops: denseAll.slice(0, 60).map(summarizeOpRecord),
      moe_layer_ops: moeAll.slice(0, 60).map(summarizeOpRecord),
      ...(prefillDenseAll.length > 0
        ? { prefill_dense_layer_ops: prefillDenseAll.slice(0, 60).map(summarizeOpRecord) }
        : {}),
      ...(prefillMoeAll.length > 0
        ? { prefill_moe_layer_ops: prefillMoeAll.slice(0, 60).map(summarizeOpRecord) }
        : {}),
      tail_ops: tailAll.slice(0, 30).map(summarizeOpRecord),
      mtp_draft_ops: mtpAll.slice(0, 30).map(summarizeOpRecord),
      total_dense_ops: denseAll.length,
      total_moe_ops: moeAll.length,
      total_tail_ops: tailAll.length,
      total_mtp_ops: mtpAll.length,
    };
  } catch {
    return null;
  }
}

async function hydrateLockstepBucketsFromDisk(
  absDir: string,
  microscopeReport: SimulationRunPayload['microscope_report'] | null,
  artifactSpecs?: Array<{ absPath: string; layer: ArtifactEntry['layer']; description: string }>
): Promise<SimulationRunPayload['microscope_report'] | null> {
  if (!microscopeReport || typeof microscopeReport !== 'object') return microscopeReport;
  const lsDir = path.join(absDir, 'microscope', '4e_lockstep_layer');
  const existingLs = microscopeReport.lockstep_layer;
  let subEntries: string[] = [];
  try {
    subEntries = await fs.readdir(lsDir);
  } catch {
    return microscopeReport;
  }

  const stripNested = (rep: LockstepLayerReport): LockstepLayerReport => {
    const copy: LockstepLayerReport = { ...rep };
    delete copy.phases;
    delete copy.buckets;
    return copy;
  };

  const bucketMap = new Map<string, LockstepLayerReport>();
  const addBucket = (rep: LockstepLayerReport | null | undefined) => {
    if (!rep || !Array.isArray(rep.kernels) || rep.kernels.length === 0) return;
    const ph = String(rep.phase || 'decode').toLowerCase().trim();
    const bt = Number(rep.batch_tokens || 0);
    const kv = Number(rep.kv_len || 0);
    const key = `${ph}:${bt}:${kv}`;
    if (!bucketMap.has(key)) {
      bucketMap.set(key, stripNested(rep));
    }
  };

  for (const entry of [...subEntries].sort()) {
    const rpPath = path.join(lsDir, entry, 'lockstep_layer_report.json');
    try {
      const raw = await fs.readFile(rpPath, 'utf-8');
      const parsed = JSON.parse(raw) as LockstepLayerReport;
      if (parsed && Array.isArray(parsed.kernels) && parsed.kernels.length > 0) {
        const clean = stripNested(parsed);
        clean.report_path = rpPath;
        const localPerf = path.join(lsDir, entry, 'perfetto_lockstep_timeline.json');
        const hasLocalPerf = await fs
          .stat(localPerf)
          .then((s) => s.isFile())
          .catch(() => false);
        if (hasLocalPerf) {
          clean.perfetto_path = localPerf;
        }
        addBucket(clean);
        if (artifactSpecs) {
          artifactSpecs.push({
            absPath: rpPath,
            layer: 'l1',
            description: `Stage 4e Lockstep Bucket Report (${clean.phase}, ${clean.batch_tokens} tok/rank)`,
          });
          if (hasLocalPerf) {
            artifactSpecs.push({
              absPath: localPerf,
              layer: 'l1',
              description: `Stage 4e Lockstep Perfetto Timeline (${clean.phase}, ${clean.batch_tokens} tok/rank)`,
            });
          }
        }
      }
    } catch {
      // ignore non-directory or unreadable entries
    }
  }

  if (existingLs) {
    addBucket(existingLs);
    if (existingLs.phases) {
      for (const phRep of Object.values(existingLs.phases)) addBucket(phRep);
    }
    if (Array.isArray(existingLs.buckets)) {
      for (const bRep of existingLs.buckets) addBucket(bRep);
    }
  }

  if (bucketMap.size === 0) return microscopeReport;

  const sortedBuckets = Array.from(bucketMap.values())
    .sort((a, b) => {
      const pa = String(a.phase || '').toLowerCase() === 'decode' ? 0 : 1;
      const pb = String(b.phase || '').toLowerCase() === 'decode' ? 0 : 1;
      if (pa !== pb) return pa - pb;
      if ((b.batch_tokens || 0) !== (a.batch_tokens || 0)) {
        return (b.batch_tokens || 0) - (a.batch_tokens || 0);
      }
      return (b.kv_len || 0) - (a.kv_len || 0);
    })
    .slice(0, 12);

  const primaryBase = existingLs ? stripNested(existingLs) : sortedBuckets[0];
  const byPhase: Record<string, LockstepLayerReport> = {};
  for (const b of sortedBuckets) {
    const ph = String(b.phase || 'decode').toLowerCase().trim();
    if (!byPhase[ph]) byPhase[ph] = b;
  }

  const hydratedPrimary: LockstepLayerReport = {
    ...primaryBase,
    ...(Object.keys(byPhase).length > 1 ? { phases: byPhase } : {}),
    ...(sortedBuckets.length > 1 ? { buckets: sortedBuckets } : {}),
  };

  return {
    ...microscopeReport,
    lockstep_layer: hydratedPrimary,
  };
}

async function runPython(
  args: string[],
  timeoutMs = 120_000,
  signal?: AbortSignal
): Promise<{ stdout: string; stderr: string }> {
  return execFileAsync('python3', args, {
    cwd: REPO_ROOT,
    timeout: timeoutMs,
    maxBuffer: 16 * 1024 * 1024,
    signal,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
  });
}

let cachedCatalog: CatalogResponse | null = null;
let buildingHeterosimCpu: Promise<void> | null = null;

async function ensureExecutable(binPath: string): Promise<boolean> {
  try {
    await fs.access(binPath, fsConstants.X_OK);
    return true;
  } catch {
    try {
      const st = await fs.stat(binPath);
      if (st.isFile()) {
        await fs.chmod(binPath, 0o755);
        await fs.access(binPath, fsConstants.X_OK);
        return true;
      }
    } catch {
      return false;
    }
    return false;
  }
}

async function checkHasHeterosimCpu(): Promise<boolean> {
  const candidates = [
    path.join(REPO_ROOT, 'modules', 'microarch', 'heterosim_cpu'),
    path.join(REPO_ROOT, 'heterosim_cpu'),
  ];
  for (const binPath of candidates) {
    if (await ensureExecutable(binPath)) {
      return true;
    }
  }
  return false;
}

async function ensureHeterosimCpu(): Promise<void> {
  if (await checkHasHeterosimCpu()) return;
  if (!buildingHeterosimCpu) {
    const jobs = Math.max(1, Math.min(32, os.cpus().length || 2));
    buildingHeterosimCpu = execFileAsync('make', [`-j${jobs}`, 'heterosim_cpu'], {
      cwd: REPO_ROOT,
      timeout: 180_000,
      maxBuffer: 8 * 1024 * 1024,
    })
      .then(() => {
        if (cachedCatalog) cachedCatalog.has_heterosim_cpu = true;
      })
      .finally(() => {
        buildingHeterosimCpu = null;
      });
  }
  await buildingHeterosimCpu;
  if (!(await checkHasHeterosimCpu())) {
    throw new Error('Failed to build heterosim_cpu binary. Run `make heterosim_cpu` in the repository root.');
  }
}

function formatPythonError(
  err: unknown,
  fallback: string
): { status: number; error: string; details?: string } {
  const rec = err as {
    stderr?: string;
    killed?: boolean;
    signal?: string;
    code?: string;
    name?: string;
    message?: string;
  };
  if (rec?.name === 'AbortError' || rec?.code === 'ABORT_ERR') {
    return { status: 499, error: 'Simulation cancelled by user.' };
  }
  if (rec?.killed && (rec?.signal === 'SIGTERM' || rec?.signal === 'SIGKILL')) {
    return {
      status: 504,
      error:
        'Simulation timed out before completing. Try fewer concurrency points (e.g. C=9) or run Hybrid .co + Fast Serving first to warm the .co oracle cache.',
      details: rec.stderr?.trim() || rec.message,
    };
  }
  const raw = (rec?.stderr?.trim() || (err instanceof Error ? err.message : fallback)).trim();
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const lastLine = lines.length > 0 ? lines[lines.length - 1] : fallback;
  if (/SimulationTimeoutError|TimeoutExpired|timed out after \d+s/i.test(lastLine)) {
    return {
      status: 504,
      error: lastLine.replace(/^(SimulationTimeoutError|RuntimeError):\s*/i, ''),
      details: lines.length > 1 ? raw : undefined,
    };
  }
  const isUserConfigError =
    /^(ValueError|KeyError):/i.test(lastLine) ||
    /HBM OOM/i.test(lastLine) ||
    /exceeds usable HBM/i.test(lastLine);
  const cleanMsg = lastLine.replace(/^(ValueError|RuntimeError|FileNotFoundError|KeyError):\s*/i, '');
  return {
    status: isUserConfigError ? 400 : 500,
    error: cleanMsg || fallback,
    details: lines.length > 1 ? raw : undefined,
  };
}

const PROGRESS_PREFIX = '__HSIM_PROGRESS__ ';

function killProcessTree(child: ChildProcess | undefined): void {
  if (!child || child.exitCode !== null || child.killed) return;
  const pid = child.pid;
  const send = (sig: NodeJS.Signals) => {
    if (pid && process.platform !== 'win32') {
      try {
        process.kill(-pid, sig);
        return;
      } catch {
        // Fallback to direct child signal if process group already gone
      }
    }
    try {
      child.kill(sig);
    } catch {
      // ignore
    }
  };
  send('SIGTERM');
  const timer = setTimeout(() => {
    if (child.exitCode === null) send('SIGKILL');
  }, 2000);
  timer.unref();
}

function runPythonStreamed(
  args: string[],
  opts: {
    timeoutMs: number;
    signal?: AbortSignal;
    onProgress?: (patch: Partial<JobProgress>) => void;
    extraEnv?: Record<string, string>;
  }
): Promise<{ stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      const abortErr = new Error('Aborted');
      abortErr.name = 'AbortError';
      reject(abortErr);
      return;
    }

    const child = spawn('python3', args, {
      cwd: REPO_ROOT,
      detached: process.platform !== 'win32',
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        HETEROSIM_PROGRESS: '1',
        ...(opts.extraEnv ?? {}),
      },
    });

    let stdout = '';
    let stderr = '';
    let stderrLineBuf = '';
    let timedOut = false;
    let aborted = false;
    let settled = false;

    const handleStderrLine = (line: string) => {
      if (line.startsWith(PROGRESS_PREFIX)) {
        const jsonPart = line.slice(PROGRESS_PREFIX.length).trim();
        try {
          const parsed = JSON.parse(jsonPart) as Record<string, unknown>;
          const patch: Partial<JobProgress> = {};
          if (typeof parsed.stage === 'string') patch.stage = parsed.stage;
          if (typeof parsed.sim_calls === 'number') patch.sim_calls = parsed.sim_calls;
          if (typeof parsed.cache_hits === 'number') patch.cache_hits = parsed.cache_hits;
          if (typeof parsed.kernel === 'string') patch.last_kernel = parsed.kernel;
          if (typeof parsed.overall_pct === 'number') patch.overall_pct = parsed.overall_pct;
          if (typeof parsed.point_index === 'number') patch.point_index = parsed.point_index;
          if (typeof parsed.total_points === 'number') patch.total_points = parsed.total_points;
          if (typeof parsed.completed_points === 'number') patch.completed_points = parsed.completed_points;
          if (typeof parsed.point_config === 'string') patch.point_config = parsed.point_config;
          if (typeof parsed.point_pct === 'number') patch.point_pct = parsed.point_pct;
          if (typeof parsed.graph_region === 'string') patch.graph_region = parsed.graph_region;
          if (typeof parsed.point_elapsed_s === 'number') patch.point_elapsed_s = parsed.point_elapsed_s;
          opts.onProgress?.(patch);
        } catch {
          // Ignore malformed progress marker
        }
      } else if (stderr.length < 128 * 1024) {
        stderr += (stderr ? '\n' : '') + line;
      }
    };

    child.stdout?.on('data', (chunk: Buffer) => {
      if (stdout.length < 4 * 1024 * 1024) {
        stdout += chunk.toString('utf-8');
      }
    });

    child.stderr?.on('data', (chunk: Buffer) => {
      stderrLineBuf += chunk.toString('utf-8');
      const lines = stderrLineBuf.split(/\r?\n/);
      stderrLineBuf = lines.pop() ?? '';
      for (const line of lines) {
        handleStderrLine(line);
      }
    });

    const onAbort = () => {
      aborted = true;
      killProcessTree(child);
    };
    opts.signal?.addEventListener('abort', onAbort, { once: true });

    const timer = setTimeout(() => {
      timedOut = true;
      killProcessTree(child);
    }, opts.timeoutMs);

    const cleanup = () => {
      clearTimeout(timer);
      opts.signal?.removeEventListener('abort', onAbort);
    };

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });

    child.on('close', (code, signal) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (stderrLineBuf) {
        handleStderrLine(stderrLineBuf);
        stderrLineBuf = '';
      }
      if (aborted) {
        const abortErr = new Error('Aborted');
        abortErr.name = 'AbortError';
        reject(abortErr);
        return;
      }
      if (timedOut) {
        const err = new Error('Process timed out') as Error & {
          killed?: boolean;
          signal?: string;
          stderr?: string;
        };
        err.killed = true;
        err.signal = 'SIGTERM';
        err.stderr = stderr;
        reject(err);
        return;
      }
      if (code !== 0) {
        const err = new Error(stderr.trim() || `Python exited with code ${code ?? signal}`) as Error & {
          stderr?: string;
          code?: string;
        };
        err.stderr = stderr;
        reject(err);
        return;
      }
      resolve({ stdout, stderr });
    });
  });
}

type JobKind = 'simulate' | 'compare' | 'alignment' | 'l1' | 'l2' | 'l3' | 'l4' | 'dryrun_pack';

interface InternalJob {
  id: string;
  kind: JobKind;
  status: AsyncJobStatus;
  startedAt: number;
  finishedAt?: number;
  pointStartedAt: number;
  completedPointDurationsS: number[];
  progress: JobProgress;
  result?: unknown;
  error?: { status: number; error: string; details?: string };
  abortCtrl: AbortController;
  adoptedRunId?: string;
  adoptedPid?: number;
}

const jobStore = new Map<string, InternalJob>();

function isPidAlive(pid: number): boolean {
  if (!Number.isFinite(pid) || pid <= 1) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err: any) {
    return err?.code === 'EPERM';
  }
}

async function discoverRunningOrchestratorProcesses(): Promise<
  Array<{ pid: number; elapsedS: number; runId: string; outDir: string; args: string }>
> {
  try {
    const { stdout } = await execFileAsync('ps', ['-eo', 'pid=,etimes=,args='], {
      maxBuffer: 4 * 1024 * 1024,
      timeout: 3000,
    });
    const out: Array<{ pid: number; elapsedS: number; runId: string; outDir: string; args: string }> = [];
    for (const rawLine of stdout.split('\n')) {
      const line = rawLine.trim();
      if (!line || !line.includes('orchestrator') || !line.includes('--out-dir')) continue;
      const m = line.match(/^(\d+)\s+(\d+)\s+(.+)$/);
      if (!m) continue;
      const pid = Number(m[1]);
      const elapsedS = Number(m[2]);
      const args = m[3];
      if (!/python3?\s+-m\s+orchestrator\s+run\b/.test(args)) continue;
      const outMatch = args.match(/--out-dir\s+(\S+)/);
      if (!outMatch) continue;
      const outDir = outMatch[1];
      const runId = path.basename(outDir);
      if (!/^e2e-[a-zA-Z0-9._-]{4,80}$/.test(runId)) continue;
      out.push({ pid, elapsedS, runId, outDir, args });
    }
    return out;
  } catch {
    return [];
  }
}

async function inspectAdoptedRunProgress(
  orchestratorPid: number,
  runId: string,
  absDir: string
): Promise<Partial<JobProgress>> {
  const lsRoot = path.join(absDir, 'microscope', '4e_lockstep_layer');
  let completedBuckets = 0;
  let totalBucketsSeen = 0;
  let activeBucket = '';
  let activeKernelEst = 0;
  let activeKernelTotal = 60;
  const recentKernels: string[] = [];

  try {
    const dirs = await fs.readdir(lsRoot, { withFileTypes: true });
    const bucketDirs = dirs.filter((d) => d.isDirectory()).map((d) => d.name).sort();
    totalBucketsSeen = bucketDirs.length;
    for (const b of bucketDirs) {
      const bPath = path.join(lsRoot, b);
      const hasRep = await fs.access(path.join(bPath, 'lockstep_layer_report.json')).then(() => true).catch(() => false);
      if (hasRep) {
        completedBuckets += 1;
        recentKernels.push(`✓ ${b}`);
      } else {
        activeBucket = b;
        try {
          const mfRaw = await fs.readFile(path.join(bPath, 'lockstep_manifest.json'), 'utf-8');
          const mf = JSON.parse(mfRaw);
          if (Array.isArray(mf?.kernels) && mf.kernels.length > 0) {
            activeKernelTotal = mf.kernels.length;
          }
        } catch {
          // ignore
        }
      }
    }
  } catch {
    // lockstep dir not created yet
  }

  // Check child heterosim_cpu process progress via /proc/<pid>/io syscw (~1 line per completed kernel)
  try {
    const { stdout } = await execFileAsync('ps', ['-eo', 'pid=,ppid=,args='], {
      maxBuffer: 2 * 1024 * 1024,
      timeout: 2000,
    });
    for (const rawLine of stdout.split('\n')) {
      const m = rawLine.trim().match(/^(\d+)\s+(\d+)\s+(.+)$/);
      if (!m) continue;
      const childPid = Number(m[1]);
      const ppid = Number(m[2]);
      const cmd = m[3];
      if (ppid !== orchestratorPid || !cmd.includes('heterosim_cpu')) continue;
      const mBucket = cmd.match(/4e_lockstep_layer\/([^/\s]+)\/lockstep_manifest\.json/);
      if (mBucket) activeBucket = mBucket[1];
      const ioRaw = await fs.readFile(`/proc/${childPid}/io`, 'utf-8').catch(() => '');
      const syscwM = ioRaw.match(/syscw:\s*(\d+)/);
      if (syscwM) {
        activeKernelEst = Math.min(activeKernelTotal, Math.max(0, Number(syscwM[1])));
      }
      break;
    }
  } catch {
    // non-fatal
  }

  const hasServing = await fs.access(path.join(absDir, '02_serving_report.json')).then(() => true).catch(() => false);
  const hasLayerProbe = await fs.access(path.join(absDir, '02_layer_probe.json')).then(() => true).catch(() => false);
  const hasE2e = await fs.access(path.join(absDir, 'e2e_report.json')).then(() => true).catch(() => false);

  const estTotalBuckets = Math.max(6, totalBucketsSeen + (activeBucket ? 0 : 1));
  let stage = `后台仿真重连中 (${runId})`;
  let overallPct = 10;
  let lastKernel = activeBucket || undefined;
  let graphRegion = '后台仿真已重连 · 实时追踪中';

  if (hasE2e) {
    stage = '正在汇总最终仿真报告与产物';
    overallPct = 98;
    graphRegion = '仿真完成 · 正在装载结果';
  } else if (hasServing) {
    stage = 'Stage 3/4: 服务闭环仿真收尾中';
    overallPct = 92;
    graphRegion = 'L4 服务闭环仿真收尾';
  } else if (hasLayerProbe) {
    stage = 'Stage 2/3: 算子核对与 L4 服务闭环仿真';
    overallPct = 86;
    graphRegion = 'L4 服务闭环与指标聚合';
  } else if (activeBucket) {
    const kFrac = activeKernelTotal > 0 ? activeKernelEst / activeKernelTotal : 0;
    overallPct = Math.min(82, Math.round(12 + ((completedBuckets + kFrac) / estTotalBuckets) * 70));
    stage = `Stage 4e 锁步仿真 · ${activeBucket} (${activeKernelEst}/${activeKernelTotal} kernels, 已完成 ${completedBuckets} 桶)`;
    lastKernel = `${activeBucket} [${activeKernelEst}/${activeKernelTotal}]`;
    graphRegion = `多卡锁步执行中（已完成 ${completedBuckets} 桶）`;
  } else if (completedBuckets > 0) {
    overallPct = Math.min(84, Math.round(14 + (completedBuckets / estTotalBuckets) * 70));
    stage = `Stage 4e 锁步仿真已完成 ${completedBuckets} 桶，准备下一阶段`;
    graphRegion = `已完成 ${completedBuckets} 桶，进入下一阶段`;
  } else {
    stage = `后台仿真运行中 (${runId})`;
    overallPct = 12;
  }

  return {
    stage,
    overall_pct: overallPct,
    sim_calls: completedBuckets * 60 + activeKernelEst,
    last_kernel: lastKernel,
    graph_region: graphRegion,
    recent_kernels: recentKernels.slice(-8),
  };
}

function pruneJobs(): void {
  const now = Date.now();
  for (const [id, job] of jobStore.entries()) {
    if (job.finishedAt && now - job.finishedAt > 30 * 60_000) {
      jobStore.delete(id);
    }
  }
  while (jobStore.size > 50) {
    const oldest = jobStore.keys().next().value;
    if (!oldest) break;
    const item = jobStore.get(oldest);
    if (item && item.status === 'running') break;
    jobStore.delete(oldest);
  }
}

function serializeJob(job: InternalJob) {
  const endTs = job.finishedAt ?? Date.now();
  const totalElapsedS = Math.max(0, (endTs - job.startedAt) / 1000);
  const pointElapsedS =
    job.status === 'completed'
      ? (job.progress.point_elapsed_s ?? totalElapsedS)
      : Math.min(totalElapsedS, Math.max(0, (endTs - job.pointStartedAt) / 1000));
  const eta = computeProgressEta({
    totalElapsedS,
    pointElapsedS,
    overallPct: job.status === 'completed' ? 100 : (job.progress.overall_pct ?? 2),
    pointPct: job.status === 'completed' ? 100 : (job.progress.point_pct ?? 0),
    completedPoints: job.progress.completed_points ?? 0,
    totalPoints: job.progress.total_points ?? 1,
    completedPointDurationsS: job.completedPointDurationsS,
  });
  return {
    job_id: job.id,
    kind: job.kind,
    status: job.status,
    elapsed_s: Math.round(totalElapsedS * 10) / 10,
    progress: {
      ...job.progress,
      overall_pct: eta.overallPct,
      point_elapsed_s: eta.pointElapsedS,
      total_elapsed_s: eta.totalElapsedS,
      total_eta_s: job.status === 'running' ? eta.totalEtaS : 0,
    },
    ...(job.status === 'completed' ? { result: job.result } : {}),
    ...(job.status === 'failed' && job.error ? { error: job.error } : {}),
  };
}

function startBackgroundJob<T>(
  kind: JobKind,
  fallbackError: string,
  runner: (ctx: {
    signal: AbortSignal;
    onProgress: (patch: Partial<JobProgress>) => void;
  }) => Promise<T>
): InternalJob {
  pruneJobs();
  // Prevent overlapping heavy jobs of the same kind from competing for CPU/RAM
  for (const existing of jobStore.values()) {
    if (existing.kind === kind && (existing.status === 'running' || existing.status === 'queued')) {
      existing.status = 'cancelled';
      existing.finishedAt = Date.now();
      existing.abortCtrl.abort();
    }
  }
  const nowInit = Date.now();
  const job: InternalJob = {
    id: randomUUID(),
    kind,
    status: 'running',
    startedAt: nowInit,
    pointStartedAt: nowInit,
    completedPointDurationsS: [],
    progress: {
      stage: 'Initializing pipeline',
      sim_calls: 0,
      cache_hits: 0,
      overall_pct: 2,
      point_index: 1,
      total_points: 1,
      completed_points: 0,
      point_pct: 0,
      graph_region: '初始化仿真环境与编排器',
      stage_history: [{ stage: 'Initializing pipeline', at_s: 0, sim_calls: 0, cache_hits: 0 }],
      recent_kernels: [],
    },
    abortCtrl: new AbortController(),
  };
  jobStore.set(job.id, job);

  const onProgress = (patch: Partial<JobProgress>) => {
    if (job.status !== 'running') return;
    const nowTs = Date.now();
    const elapsedS = Math.round(((nowTs - job.startedAt) / 1000) * 10) / 10;
    const prevStage = job.progress.stage;
    const nextStage = patch.stage ?? prevStage;
    const nextSimCalls = patch.sim_calls ?? job.progress.sim_calls;
    const nextCacheHits = patch.cache_hits ?? job.progress.cache_hits;
    const nextKernel = patch.last_kernel ?? job.progress.last_kernel;

    if (
      typeof patch.point_index === 'number' &&
      patch.point_index > (job.progress.point_index ?? 0) &&
      (patch.point_pct ?? 0) < 100
    ) {
      job.pointStartedAt = nowTs;
    }
    if (
      typeof patch.point_elapsed_s === 'number' &&
      patch.point_elapsed_s > 0.05 &&
      (patch.point_pct ?? 0) >= 99.5
    ) {
      job.completedPointDurationsS.push(patch.point_elapsed_s);
      if (job.completedPointDurationsS.length > 24) {
        job.completedPointDurationsS.shift();
      }
      job.pointStartedAt = nowTs;
    }

    const history = [...(job.progress.stage_history ?? [])];
    if (patch.stage && patch.stage !== prevStage) {
      history.push({
        stage: patch.stage,
        at_s: elapsedS,
        sim_calls: nextSimCalls,
        cache_hits: nextCacheHits,
        ...(nextKernel ? { last_kernel: nextKernel } : {}),
      });
    } else if (history.length > 0) {
      const tail = history[history.length - 1];
      history[history.length - 1] = {
        ...tail,
        sim_calls: nextSimCalls,
        cache_hits: nextCacheHits,
        ...(nextKernel ? { last_kernel: nextKernel } : {}),
      };
    }

    const recentKernels = [...(job.progress.recent_kernels ?? [])];
    if (patch.last_kernel && recentKernels[recentKernels.length - 1] !== patch.last_kernel) {
      recentKernels.push(patch.last_kernel);
      if (recentKernels.length > 12) recentKernels.shift();
    }

    // Keep overall_pct monotonically non-decreasing during normal progression
    const mergedPct =
      typeof patch.overall_pct === 'number'
        ? Math.max(job.progress.overall_pct ?? 0, patch.overall_pct)
        : (job.progress.overall_pct ?? 2);

    job.progress = {
      ...job.progress,
      ...patch,
      overall_pct: mergedPct,
      stage: nextStage,
      sim_calls: nextSimCalls,
      cache_hits: nextCacheHits,
      stage_history: history.slice(-24),
      recent_kernels: recentKernels,
    };
  };

  void runner({ signal: job.abortCtrl.signal, onProgress })
    .then((result) => {
      if (job.status === 'cancelled' || job.abortCtrl.signal.aborted) {
        job.status = 'cancelled';
        job.finishedAt = Date.now();
        return;
      }
      job.result = result;
      job.status = 'completed';
      job.finishedAt = Date.now();
    })
    .catch((err) => {
      if (job.status === 'cancelled' || job.abortCtrl.signal.aborted) {
        job.status = 'cancelled';
        job.finishedAt = Date.now();
        return;
      }
      job.error = formatPythonError(err, fallbackError);
      job.status = 'failed';
      job.finishedAt = Date.now();
    });

  return job;
}

async function buildCatalog(): Promise<CatalogResponse> {
  const hasHeterosimCpu = await checkHasHeterosimCpu();
  if (cachedCatalog) {
    cachedCatalog.has_heterosim_cpu = hasHeterosimCpu;
    return cachedCatalog;
  }

  let version = '0.0.0';
  try {
    version = (await fs.readFile(path.join(REPO_ROOT, 'VERSION'), 'utf-8')).trim();
  } catch {
    // ignore missing VERSION
  }

  const profilesDir = path.join(REPO_ROOT, 'modules', 'framework_graph', 'assets', 'profiles');
  const profiles: ProfileEntry[] = [];
  try {
    const files = (await fs.readdir(profilesDir)).filter((f) => f.endsWith('.json')).sort();
    for (const file of files) {
      const content = await fs.readFile(path.join(profilesDir, file), 'utf-8');
      const parsed = JSON.parse(content) as Record<string, unknown>;
      profiles.push({
        profile_id: String(parsed.profile_id ?? file.replace(/\.json$/, '')),
        framework: String(parsed.framework ?? 'unknown'),
        display_name: String(parsed.display_name ?? parsed.profile_id ?? file),
        scheduler_policy: typeof parsed.scheduler_policy === 'string' ? parsed.scheduler_policy : undefined,
        chunked_prefill_size: typeof parsed.chunked_prefill_size === 'number' ? parsed.chunked_prefill_size : undefined,
        max_running_requests: typeof parsed.max_running_requests === 'number' ? parsed.max_running_requests : undefined,
        hip_graph_mode: typeof parsed.hip_graph_mode === 'string' ? parsed.hip_graph_mode : undefined,
        kv_block_size: typeof parsed.kv_block_size === 'number' ? parsed.kv_block_size : undefined,
        gpu_mem_utilization: typeof parsed.gpu_mem_utilization === 'number' ? parsed.gpu_mem_utilization : undefined,
        spec_algorithm: typeof parsed.spec_algorithm === 'string' ? parsed.spec_algorithm : undefined,
        provenance:
          parsed.provenance && typeof parsed.provenance === 'object'
            ? (parsed.provenance as ProfileEntry['provenance'])
            : undefined,
        raw: parsed,
      });
    }
  } catch (err) {
    console.warn('Failed reading profiles directory:', err);
  }

  const coDir = path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'real_aiter_co');
  let coFiles: string[] = [];
  try {
    coFiles = (await fs.readdir(coDir)).filter((f) => f.endsWith('.co')).sort();
  } catch {
    coFiles = [];
  }

  let manifestExists = false;
  try {
    await fs.access(path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'kernel_manifest.json'));
    manifestExists = true;
  } catch {
    manifestExists = false;
  }

  // Introspect BUILTIN_MODELS, GPU_REGISTRY, and dynamic host resource plan directly from Python
  const introspectCode = `
import json
from modules.framework_graph.src.adapter import BUILTIN_MODELS, GPU_HBM_GB
from modules.kernel_isa.src.gpu_registry import GPU_REGISTRY
from modules.kernel_isa.src.resource_planner import plan_simulation_resources
models = []
for k, v in BUILTIN_MODELS.items():
    num_layers = int(v.get("num_layers", 0))
    n_routed = int(v.get("n_routed", 0))
    dense_layers = int(v.get("dense_layers", num_layers if n_routed <= 0 else 0))
    moe_layers = int(v.get("moe_layers", max(0, num_layers - dense_layers) if n_routed > 0 else 0))
    models.append({
        "id": k,
        "name": v.get("name", k),
        "attn_type": v.get("attn_type", "gqa"),
        "num_layers": num_layers,
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
        "mtp_layer_type": str(v.get("mtp_layer_type", "dense")),
        "total_params_b": float(v.get("total_params_b", 0.0)),
        "n_routed": n_routed,
        "topk": int(v.get("topk", 0)),
        "weight_bytes_per_param": float(v.get("weight_bytes_per_param", 1.0)),
        "weight_precision": str(v.get("weight_precision", "fp8")),
    })
gpus = []
for k, v in GPU_REGISTRY.items():
    gpus.append({
        "id": k,
        "name": v.get("name", f"AMD Instinct {k.upper()}"),
        "gfx_arch": v.get("gfx_arch", ""),
        "hbm_gb": float(GPU_HBM_GB.get(k, 192.0)),
        "cus": int(v.get("cus", 0)),
    })
host_resources = plan_simulation_resources().to_dict()
print(json.dumps({"models": models, "gpus": gpus, "host_resources": host_resources}))
`;

  let models: CatalogResponse['models'] = [];
  let gpus: CatalogResponse['gpus'] = [];
  let hostResources: CatalogResponse['host_resources'];
  try {
    const { stdout } = await runPython(['-c', introspectCode], 15_000);
    const data = JSON.parse(stdout) as {
      models: CatalogResponse['models'];
      gpus: CatalogResponse['gpus'];
      host_resources?: CatalogResponse['host_resources'];
    };
    models = data.models;
    gpus = data.gpus;
    hostResources = data.host_resources;
  } catch (err) {
    console.warn('Python catalog introspection failed:', err);
  }

  const gfx942Count = coFiles.filter((f) => f.toLowerCase().includes('gfx942')).length;
  const gfx950Count = coFiles.filter((f) => f.toLowerCase().includes('gfx950')).length;

  cachedCatalog = {
    version,
    has_heterosim_cpu: hasHeterosimCpu,
    host_resources: hostResources,
    profiles,
    models,
    gpus,
    parallels: ALLOWED_PARALLELS,
    presets: [
      {
        id: 'full-cycle',
        label: 'Full Cycle',
        modes: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
        description:
          'Default maximum-fidelity pipeline: L4 DES + L3 strict DAG + L2 real .co (all loops) + L1 C++ cycle engine + 8-rank microarch IO & Co-Sim + Stage 3.5 Microscope (4b/4c/4d) + Stage 4e Lockstep (decode+prefill).',
      },
      {
        id: 'full-fast',
        label: 'Full Fast',
        modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' },
        description: 'Fastest end-to-end steady-state mean-field sweep (scalar IO, no lockstep/microscope).',
      },
    ],
    kernels: {
      total_co_files: coFiles.length,
      gfx942_count: gfx942Count,
      gfx950_count: gfx950Count,
      other_count: Math.max(0, coFiles.length - gfx942Count - gfx950Count),
      manifest_exists: manifestExists,
      sample_files: coFiles,
    },
  };

  return cachedCatalog;
}

async function createServer() {
  const app = express();
  const defaultJsonParser = express.json({ limit: '2mb' });
  app.use((req, res, next) => {
    if (
      req.path === '/api/image-catalogs/upload' ||
      req.path === '/api/image-catalogs/upload-raw' ||
      /^\/api\/image-catalogs\/upload-chunked\/[a-f0-9]{32}\/chunk$/.test(req.path)
    ) {
      next();
      return;
    }
    defaultJsonParser(req, res, next);
  });

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', service: 'heterosim-workbench' });
  });

  app.get('/api/catalog', async (_req, res) => {
    try {
      const catalog = await buildCatalog();
      res.json(catalog);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load catalog' });
    }
  });

  app.get('/api/alignment', async (_req, res) => {
    const jsonPath = path.join(REPO_ROOT, 'tools', 'alignment_out', 'alignment_report.json');
    const mdPath = path.join(REPO_ROOT, 'tools', 'alignment_out', 'alignment_report.md');
    try {
      const rawJson = await fs.readFile(jsonPath, 'utf-8');
      let markdown = '';
      try {
        markdown = await fs.readFile(mdPath, 'utf-8');
      } catch {
        markdown = '';
      }
      res.json({
        report: JSON.parse(rawJson),
        markdown,
        source: 'tools/alignment_out/alignment_report.json',
      });
    } catch (err) {
      res.status(404).json({
        error: 'No saved alignment report found.',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  app.get('/api/jobs/active', async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    await adoptOrphanOrchestratorJobs();
    const kindFilter = typeof req.query.kind === 'string' ? req.query.kind.trim() : '';
    const activeJobs = Array.from(jobStore.values())
      .filter((j) => (j.status === 'running' || j.status === 'queued') && (!kindFilter || j.kind === kindFilter))
      .sort((a, b) => b.startedAt - a.startedAt)
      .map(serializeJob);
    res.json({ jobs: activeJobs });
  });

  app.get('/api/jobs/:id', (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    const job = jobStore.get(String(req.params.id));
    if (!job) {
      res.status(404).json({ error: 'Job not found or expired.' });
      return;
    }
    res.json(serializeJob(job));
  });

  const handleCancelJob = (req: express.Request, res: express.Response) => {
    const job = jobStore.get(String(req.params.id));
    if (!job) {
      res.status(404).json({ error: 'Job not found or expired.' });
      return;
    }
    if (job.status === 'running' || job.status === 'queued') {
      job.status = 'cancelled';
      job.finishedAt = Date.now();
      job.abortCtrl.abort();
      if (job.adoptedPid && isPidAlive(job.adoptedPid)) {
        try {
          process.kill(job.adoptedPid, 'SIGTERM');
        } catch {
          // ignore
        }
      }
    }
    res.json(serializeJob(job));
  };
  app.post('/api/jobs/:id/cancel', handleCancelJob);
  app.delete('/api/jobs/:id', handleCancelJob);

  app.post('/api/alignment/run', async (req, res) => {
    const kernelMode = sanitizeMode(req.body?.kernel_mode, 'fast');
    const microarchMode = sanitizeMode(req.body?.microarch_mode, 'fast');
    const servingMode = sanitizeMode(req.body?.serving_mode, 'cycle');
    const isAsync = req.query.async === '1' || req.body?.async === true;

    const executeAlignment = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-align-'));
      try {
        if (kernelMode === 'cycle') {
          ctx.onProgress?.({ stage: 'Preparing heterosim_cpu' });
          await ensureHeterosimCpu();
        }
        ctx.onProgress?.({ stage: 'Running 8-Axis Alignment Suite' });
        const args = [
          '-m',
          'orchestrator',
          'benchmark',
          '--kernel-mode',
          kernelMode,
          '--microarch-mode',
          microarchMode,
          '--serving-mode',
          servingMode,
          '--axes',
          '0,1,2,3,4,5,6,7',
          '--out-dir',
          tmpDir,
        ];
        if (kernelMode === 'cycle') {
          args.push('--cache-json', WEB_ORACLE_CACHE_JSON);
        }
        await runPythonStreamed(args, {
          timeoutMs: kernelMode === 'cycle' ? 1_200_000 : 300_000,
          signal: ctx.signal,
          onProgress: ctx.onProgress,
        });
        const rawJson = await fs.readFile(path.join(tmpDir, 'alignment_report.json'), 'utf-8');
        let markdown = '';
        try {
          markdown = await fs.readFile(path.join(tmpDir, 'alignment_report.md'), 'utf-8');
        } catch {
          markdown = '';
        }
        return {
          report: JSON.parse(rawJson),
          markdown,
          source: `live(${kernelMode}/${microarchMode}/${servingMode})`,
        };
      } finally {
        await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
      }
    };

    if (isAsync) {
      const job = startBackgroundJob('alignment', 'Alignment benchmark failed', executeAlignment);
      res.status(202).json(serializeJob(job));
      return;
    }

    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeAlignment({ signal: abortCtrl.signal });
      res.json(result);
    } catch (err) {
      if (res.writableEnded || abortCtrl.signal.aborted) return;
      const formatted = formatPythonError(err, 'Alignment benchmark failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  // Safe read-only artifact inspection endpoints (strictly jailed inside REPO_ROOT)
  app.get('/api/artifacts/read', async (req, res) => {
    const rawPath = String(req.query.path ?? '');
    const resolved = resolveSafeArtifactPath(rawPath);
    if (!resolved) {
      res.status(403).json({ error: 'Artifact path is outside allowed workspace directories.' });
      return;
    }
    try {
      const st = await fs.stat(resolved);
      if (!st.isFile()) {
        res.status(404).json({ error: 'Artifact file not found.' });
        return;
      }
      if (req.query.download === '1') {
        res.download(resolved, path.basename(resolved));
        return;
      }
      const offset = sanitizeInt(req.query.offset, 0, Math.max(0, st.size), 0);
      const limit = sanitizeInt(req.query.limit, 1024, 512 * 1024, 96 * 1024);
      const fh = await fs.open(resolved, 'r');
      try {
        const readLen = Math.min(limit, Math.max(0, st.size - offset));
        const buf = Buffer.alloc(readLen);
        await fh.read(buf, 0, readLen, offset);
        res.json({
          path: rawPath,
          size_bytes: st.size,
          offset,
          truncated: offset + readLen < st.size,
          content: buf.toString('utf-8'),
        });
      } finally {
        await fh.close();
      }
    } catch (err) {
      res.status(404).json({
        error: 'Unable to read artifact file.',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  app.get('/api/artifacts/list', async (req, res) => {
    const rawDir = String(req.query.dir ?? 'runs/ui');
    const resolved = resolveSafeArtifactPath(rawDir);
    if (!resolved) {
      res.status(403).json({ error: 'Directory is outside allowed workspace directories.' });
      return;
    }
    try {
      const entries = await fs.readdir(resolved, { withFileTypes: true });
      const items = await Promise.all(
        entries.slice(0, 100).map(async (ent) => {
          const full = path.join(resolved, ent.name);
          const st = await fs.stat(full).catch(() => null);
          return {
            name: ent.name,
            rel_path: path.relative(REPO_ROOT, full).split(path.sep).join('/'),
            is_dir: ent.isDirectory(),
            size_bytes: st?.size ?? 0,
            mtime: st?.mtime.toISOString() ?? '',
          };
        })
      );
      items.sort((a, b) => (a.is_dir === b.is_dir ? b.mtime.localeCompare(a.mtime) : a.is_dir ? -1 : 1));
      res.json({ dir: rawDir, items });
    } catch (err) {
      res.status(404).json({
        error: 'Directory not found.',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  app.post('/api/simulate', async (req, res) => {
    const body = req.body ?? {};
    const inputSource = body.input_source === 'custom' ? 'custom' : 'public';
    const profile = sanitizeId(body.profile, 'inferencex_dsr1_mi300x_sglang_v0519');
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpuArchMode: 'preset' | 'custom' = body.gpu_arch_mode === 'custom' ? 'custom' : 'preset';
    const gpuPresetId = sanitizeId(body.gpu_preset_id || body.gpu, 'mi300x');
    const gpuPreset = getGpuPresetSpec(gpuPresetId);
    const nativeGpu = ALLOWED_GPUS.has(String(gpuPreset.native_simulator_gpu))
      ? gpuPreset.native_simulator_gpu
      : ALLOWED_GPUS.has(String(body.gpu))
        ? String(body.gpu)
        : 'mi300x';
    const activeGpuSpec: CustomGpuMicroarch =
      gpuArchMode === 'custom' && body.custom_gpu && typeof body.custom_gpu === 'object'
        ? { ...gpuPreset.spec, ...(body.custom_gpu as Partial<CustomGpuMicroarch>) }
        : gpuPreset.spec;
    const defaultIoForPreset = buildIoConfigForGpu(gpuPresetId);
    const activeIoFabric: IoFabricConfig =
      body.io_fabric && typeof body.io_fabric === 'object'
        ? { ...defaultIoForPreset, ...(body.io_fabric as Partial<IoFabricConfig>) }
        : defaultIoForPreset;

    const parallel = sanitizeParallel(body.parallel, 'ep8');
    const precision = ALLOWED_PRECISIONS.has(String(body.precision)) ? String(body.precision) : '';
    const kvDtype = ALLOWED_KV_DTYPES.has(String(body.kv_dtype)) ? String(body.kv_dtype) : '';
    const modes = sanitizeModes(body.modes, {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'fast',
    });
    const workloadMode = body.workload_mode === 'open-loop' ? 'open-loop' : 'closed-loop';
    const concurrencies = sanitizeConcurrencies(body.concurrencies);
    const qps = sanitizeFloat(body.qps, 0.05, 1000, 2.0);
    const qpsPoints = sanitizeQpsPoints(body.qps_points, qps);
    const isl = sanitizeInt(body.isl, 64, 131072, 8192);
    const osl = sanitizeInt(body.osl, 16, 32768, 1024);

    // Multi-dimensional (ISL, OSL) workload buckets
    const rawBuckets = Array.isArray(body.workload_buckets) ? body.workload_buckets : [];
    const workloadBuckets: WorkloadBucket[] =
      rawBuckets.length > 0
        ? rawBuckets.slice(0, 6).map((b: unknown, i: number) => {
            const rec = (b && typeof b === 'object' ? b : {}) as Record<string, unknown>;
            const bIsl = sanitizeInt(rec.isl, 64, 131072, isl);
            const bOsl = sanitizeInt(rec.osl, 16, 32768, osl);
            return {
              id: sanitizeId(rec.id, `bucket_${i + 1}`),
              label: sanitizeSafeText(rec.label, 64) || `${bIsl} / ${bOsl}`,
              isl: bIsl,
              osl: bOsl,
            };
          })
        : [{ id: 'primary', label: `${isl} / ${osl}`, isl, osl }];

    const sloTargets: SloTargets | undefined =
      body.slo_targets && typeof body.slo_targets === 'object'
        ? {
            enabled: Boolean(body.slo_targets.enabled),
            ttft_p99_ms: sanitizeFloat(body.slo_targets.ttft_p99_ms, 10, 600000, 2000),
            itl_mean_ms: sanitizeFloat(body.slo_targets.itl_mean_ms, 1, 10000, 50),
            min_interactivity: sanitizeFloat(body.slo_targets.min_interactivity, 0, 5000, 20),
          }
        : undefined;

    const numRequests = sanitizeInt(body.num_requests, 0, 100000, 0);
    const warmupReqs =
      body.warmup_reqs === null || body.warmup_reqs === undefined
        ? null
        : sanitizeInt(body.warmup_reqs, 0, 50000, 0);
    const workloadDist = ALLOWED_WORKLOAD_DISTS.has(String(body.workload_dist))
      ? String(body.workload_dist)
      : 'fixed';
    const mtpK = sanitizeInt(body.mtp_k, 0, 8, 0);
    const mtpAlpha = sanitizeFloat(body.mtp_alpha, 0.0, 1.0, 0.8);
    const prefixHitRate = sanitizeFloat(body.prefix_hit_rate, 0.0, 0.95, 0.0);
    const seed = sanitizeInt(body.seed, 0, 2147483647, 42);
    const launchCmd = sanitizeSafeText(body.launch_cmd, 1500);
    const fromDocker = sanitizeSafeText(body.from_docker, 256);
    const fromRootfs = sanitizeSafeText(body.from_rootfs, 256);
    const rocprofv3Csv = sanitizeSafeText(body.rocprofv3_csv, 256);
    const dryrunPackDir = sanitizeSafeText(body.dryrun_pack_dir, 256);
    const sglangSrc = sanitizeSafeText(body.sglang_src, 512);
    const enablePytorchDryrun = Boolean(body.enable_pytorch_dryrun);
    const accelTier: SimulationRequest['accel_tier'] =
      body.accel_tier === 'near_lossless' ? 'near_lossless' : 'zero_loss';
    const persistentCacheEnabled = body.persistent_cache_enabled !== false;
    const imageCatalogResolved = resolveSafeImageCatalogDir(body.image_catalog_id);
    const manifestPath = sanitizeSafeText(body.manifest_path, 256);
    const cacheJsonOverride = sanitizeSafeText(body.cache_json, 256);
    const ioMode: SimulationRequest['io_mode'] =
      body.io_mode === 'scalar' ? 'scalar' : 'microarch';
    const ALLOWED_IO_ALGOS = new Set([
      'auto',
      'ring',
      'tree',
      'rhd',
      'oneshot',
      'twoshot',
      'hierarchical',
      'autotune',
    ]);
    const ioAlgo = ALLOWED_IO_ALGOS.has(String(body.io_algo)) ? String(body.io_algo) : 'auto';
    const enableCosim = Boolean(body.enable_cosim);
    const fabricTopology = body.fabric_topology !== false;
    const l2WarmResidency = body.l2_warm_residency !== false;
    const multiStreamOverlap = body.multi_stream_overlap !== false;
    const addrstreamPath = sanitizeSafeText(body.addrstream_path, 256);
    const allLoops = Boolean(body.all_loops);
    const withMicroscope = Boolean(body.with_microscope);
    const strictLayerTrace = Boolean(body.strict_layer_trace);
    const lockstepLayer = Boolean(body.lockstep_layer);
    const rawLockstepGpus = sanitizeInt(body.lockstep_gpus, 0, 64, 0);
    const lockstepGpus = rawLockstepGpus === 1 ? 2 : rawLockstepGpus;
    const lockstepScope: SimulationRequest['lockstep_scope'] =
      body.lockstep_scope === 'prefill' || body.lockstep_scope === 'both'
        ? body.lockstep_scope
        : 'decode';
    const lockstepLayersRaw = sanitizeSafeText(body.lockstep_layers, 128).replace(/[^a-zA-Z0-9,\-\s]/g, '').trim();
    const lockstepLayers = lockstepLayersRaw || 'representative';
    const lockstepAddrTrace = sanitizeSafeText(body.lockstep_addr_trace, 256);
    const lockstepPrecision: 'exhaustive' | 'standard' =
      body.lockstep_precision === 'exhaustive'
        ? 'exhaustive'
        : body.lockstep_precision === 'standard'
          ? 'standard'
          : body.lockstep_full_grid === true
            ? 'exhaustive'
            : 'standard';
    const lockstepFullGrid = lockstepPrecision === 'exhaustive';
    const lockstepMegamoeFused: 'auto' | 'on' | 'off' =
      body.lockstep_megamoe_fused === 'on' || body.lockstep_megamoe_fused === 'off'
        ? body.lockstep_megamoe_fused
        : 'auto';
    const allowUnlocked = Boolean(body.allow_unlocked);
    const drainTail = Boolean(body.drain_tail);
    const batchTokens = sanitizeInt(body.batch_tokens, 0, 131072, 0);
    const gpusPerNode = sanitizeInt(activeIoFabric.gpus_per_node, 1, 72, 8);
    const deploymentMode: SimulationRequest['deployment_mode'] =
      body.deployment_mode === 'pd_disaggregated' ? 'pd_disaggregated' : 'colocated';
    const prefillInstances = sanitizeInt(body.prefill_instances, 1, 64, 1);
    const decodeInstances = sanitizeInt(body.decode_instances, 1, 64, 1);
    const prefillParallel = sanitizeSafeText(body.prefill_parallel, 64);
    const decodeParallel = sanitizeSafeText(body.decode_parallel, 64);
    const kvTransferMode: SimulationRequest['kv_transfer_mode'] =
      body.kv_transfer_mode === 'blocking' ? 'blocking' : 'layer_pipelined';
    const backend = 'cpu';
    const calFile = sanitizeSafeText(body.cal_file, 256);
    const noCal = Boolean(body.no_cal);
    const threads = sanitizeInt(body.threads, 0, 128, 0);
    const workers = sanitizeInt(body.workers, 0, 64, 0);
    const customProfileOverrides =
      body.custom_profile && typeof body.custom_profile === 'object'
        ? (body.custom_profile as Partial<CustomProfileOverrides>)
        : undefined;
    const rawSimTuning =
      body.sim_tuning && typeof body.sim_tuning === 'object'
        ? (body.sim_tuning as Record<string, unknown>)
        : null;
    const sanitizedSimTuning: Record<string, unknown> = {};
    if (rawSimTuning) {
      if (rawSimTuning.moe_routing_model === 'fixed_skew' || rawSimTuning.moe_routing_model === 'zipf_eplb') {
        sanitizedSimTuning.moe_routing_model = rawSimTuning.moe_routing_model;
      }
      if (rawSimTuning.moe_zipf_alpha !== undefined) {
        sanitizedSimTuning.moe_zipf_alpha = sanitizeFloat(rawSimTuning.moe_zipf_alpha, 0.0, 1.5, 0.45);
      }
      if (rawSimTuning.skew_prefill_mean !== undefined) {
        sanitizedSimTuning.skew_prefill_mean = sanitizeFloat(rawSimTuning.skew_prefill_mean, 1.0, 3.5, 1.15);
      }
      if (rawSimTuning.skew_decode_mean !== undefined) {
        sanitizedSimTuning.skew_decode_mean = sanitizeFloat(rawSimTuning.skew_decode_mean, 1.0, 3.5, 1.25);
      }
      if (rawSimTuning.skew_decode_std !== undefined) {
        sanitizedSimTuning.skew_decode_std = sanitizeFloat(rawSimTuning.skew_decode_std, 0.0, 1.0, 0.15);
      }
      if (rawSimTuning.eplb_skew_reduction_factor !== undefined) {
        sanitizedSimTuning.eplb_skew_reduction_factor = sanitizeFloat(rawSimTuning.eplb_skew_reduction_factor, 0.1, 1.0, 0.45);
      }
      if (rawSimTuning.schedule_conservativeness !== undefined) {
        sanitizedSimTuning.schedule_conservativeness = sanitizeFloat(rawSimTuning.schedule_conservativeness, 0.5, 2.0, 1.0);
      }
      if (rawSimTuning.init_new_token_ratio !== undefined) {
        sanitizedSimTuning.init_new_token_ratio = sanitizeFloat(rawSimTuning.init_new_token_ratio, 0.1, 1.0, 0.70);
      }
      if (rawSimTuning.l2_warm_residency_bonus !== undefined) {
        sanitizedSimTuning.l2_warm_residency_bonus = sanitizeFloat(rawSimTuning.l2_warm_residency_bonus, 0.0, 0.35, 0.10);
      }
      if (rawSimTuning.multi_stream_overlap_factor !== undefined) {
        sanitizedSimTuning.multi_stream_overlap_factor = sanitizeFloat(rawSimTuning.multi_stream_overlap_factor, 0.0, 1.0, 0.65);
      }
      if (rawSimTuning.lockstep_skew_factor !== undefined) {
        const rawLs = Number(rawSimTuning.lockstep_skew_factor);
        sanitizedSimTuning.lockstep_skew_factor =
          Number.isFinite(rawLs) && rawLs >= 1.0 ? Math.min(4.0, rawLs) : 0;
      }
      if (rawSimTuning.isa_eta_scale !== undefined) {
        sanitizedSimTuning.isa_eta_scale = sanitizeFloat(rawSimTuning.isa_eta_scale, 0.5, 1.5, 1.0);
      }
    }
    const isAsync = req.query.async === '1' || body.async === true;

    // Server-side physical realizability & simulator capability guard (never force-run impossible configs)
    const feasibilityIssues = validateHardwareAndIoFeasibility({
      input_source: inputSource,
      profile,
      model,
      gpu: nativeGpu,
      gpu_arch_mode: gpuArchMode,
      gpu_preset_id: gpuPresetId,
      custom_gpu: activeGpuSpec,
      io_fabric: activeIoFabric,
      parallel,
      precision: (precision || 'auto') as SimulationRequest['precision'],
      kv_dtype: (kvDtype || 'auto') as SimulationRequest['kv_dtype'],
      modes,
      launch_cmd: launchCmd,
      from_docker: fromDocker,
      from_rootfs: fromRootfs,
      rocprofv3_csv: rocprofv3Csv,
      dryrun_pack_dir: dryrunPackDir,
      enable_pytorch_dryrun: enablePytorchDryrun,
      manifest_path: manifestPath,
      cache_json: cacheJsonOverride,
      io_mode: ioMode,
      io_algo: ioAlgo,
      enable_cosim: enableCosim,
      fabric_topology: fabricTopology,
      l2_warm_residency: l2WarmResidency,
      multi_stream_overlap: multiStreamOverlap,
      addrstream_path: addrstreamPath,
      deployment_mode: deploymentMode,
      prefill_instances: prefillInstances,
      decode_instances: decodeInstances,
      prefill_parallel: prefillParallel,
      decode_parallel: decodeParallel,
      kv_transfer_mode: kvTransferMode,
      backend,
      cal_file: calFile,
      no_cal: noCal,
      threads,
      workers,
      workload_mode: workloadMode,
      concurrencies,
      qps,
      qps_points: qpsPoints,
      isl,
      osl,
      num_requests: numRequests,
      warmup_reqs: warmupReqs,
      workload_dist: workloadDist as SimulationRequest['workload_dist'],
      mtp_k: mtpK,
      mtp_alpha: mtpAlpha,
      prefix_hit_rate: prefixHitRate,
      seed,
    });
    const blockingFeasibility = feasibilityIssues.filter((i) => i.severity === 'error');
    if (blockingFeasibility.length > 0) {
      res.status(400).json({
        error: `Configuration cannot be simulated (${blockingFeasibility.length} blocking issue${blockingFeasibility.length > 1 ? 's' : ''}): ${blockingFeasibility[0].title}`,
        details: blockingFeasibility.map((i) => `[${i.category ?? 'error'}] ${i.title}: ${i.detail}`).join('\n'),
      });
      return;
    }

    const executeSimulate = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const { runId, absDir, relDir } = await createRunArtifactDir('e2e');
      const usesCycleKernel = modes.kernel_isa === 'cycle' || lockstepLayer;
      if (usesCycleKernel) {
        ctx.onProgress?.({ stage: 'Preparing heterosim_cpu' });
        await ensureHeterosimCpu();
      }

      let effectiveProfileArg = profile;
      let customProfilePath = '';
      if (inputSource === 'custom') {
        customProfilePath = await writeCustomProfileJson(absDir, customProfileOverrides);
        effectiveProfileArg = customProfilePath;
      }
      let simTuningPath = '';
      if (Object.keys(sanitizedSimTuning).length > 0) {
        simTuningPath = path.join(absDir, '00_sim_tuning.json');
        await fs.writeFile(simTuningPath, JSON.stringify(sanitizedSimTuning, null, 2) + '\n', 'utf-8');
      }

      // Always write resolved microarch & IO fabric specs for full transparency; only inject
      // env overrides when the user actually customized GPU/IO or selected a non-native preset.
      const customHwPath = await writeCustomHwSpecJson(absDir, activeGpuSpec, activeIoFabric);
      const customIoCalPath = await writeCustomIoCalJson(absDir, nativeGpu, activeGpuSpec, activeIoFabric);
      const hasIoOverride =
        Boolean(body.io_fabric) &&
        JSON.stringify(activeIoFabric) !== JSON.stringify(defaultIoForPreset);
      const isCustomHwOrIo =
        gpuArchMode === 'custom' ||
        !gpuPreset.supports_cycle_co ||
        hasIoOverride;
      const childEnv: Record<string, string> = {};
      if (isCustomHwOrIo) {
        childEnv.HSIM_CUSTOM_HW_JSON = customHwPath;
        childEnv.HSIM_IO_CAL_FILE = customIoCalPath;
      }
      if (imageCatalogResolved) {
        const catExists = await fs
          .stat(imageCatalogResolved.absDir)
          .then((s) => s.isDirectory())
          .catch(() => false);
        if (catExists) {
          childEnv.HSIM_IMAGE_CATALOG_DIR = imageCatalogResolved.absDir;
        }
      }
      if (persistentCacheEnabled) {
        const persistCacheDir = path.join(REPO_ROOT, 'runs', '.hsim_persistent_cache');
        await fs.mkdir(persistCacheDir, { recursive: true });
        childEnv.HSIM_PERSISTENT_CACHE_DIR = persistCacheDir;
      } else {
        childEnv.HSIM_PERSISTENT_CACHE = '0';
      }

      const effectiveCacheJson = cacheJsonOverride
        ? resolveSafeArtifactPath(cacheJsonOverride) ?? WEB_ORACLE_CACHE_JSON
        : WEB_ORACLE_CACHE_JSON;

      const buildArgs = (
        pointQps: number,
        bIsl: number,
        bOsl: number,
        outDir: string,
        matrixJsonPath?: string
      ) => {
        const args = [
          '-m',
          'orchestrator',
          'run',
          '--profile',
          effectiveProfileArg,
          '--model',
          model,
          '--gpu',
          nativeGpu,
          '--parallel',
          parallel,
          '--framework-mode',
          modes.framework_graph,
          '--kernel-mode',
          modes.kernel_isa,
          '--microarch-mode',
          modes.microarch,
          '--serving-mode',
          modes.serving,
          '--workload-mode',
          workloadMode,
          '--isl',
          String(bIsl),
          '--osl',
          String(bOsl),
          '--workload-dist',
          workloadDist,
          '--mtp-k',
          String(mtpK),
          '--mtp-alpha',
          String(mtpAlpha),
          '--prefix-hit-rate',
          String(prefixHitRate),
          '--seed',
          String(seed),
          '--backend',
          backend,
          '--out-dir',
          outDir,
        ];
        if (workloadMode === 'open-loop') {
          args.push('--qps', String(pointQps));
        } else {
          args.push('--concurrencies', ...concurrencies.map(String));
        }
        if (precision) args.push('--precision', precision);
        if (kvDtype) args.push('--kv-dtype', kvDtype);
        if (numRequests > 0) args.push('--num-requests', String(numRequests));
        if (warmupReqs === null) {
          args.push('--warmup-reqs', 'auto');
        } else if (warmupReqs >= 0) {
          args.push('--warmup-reqs', String(warmupReqs));
        }
        if (launchCmd) args.push('--launch-cmd', launchCmd);
        if (fromDocker) args.push('--from-docker', fromDocker);
        if (fromRootfs) args.push('--from-rootfs', fromRootfs);
        if (rocprofv3Csv) {
          const safeCsv = resolveSafeArtifactPath(rocprofv3Csv);
          if (safeCsv) args.push('--rocprofv3-csv', safeCsv);
        }
        if (dryrunPackDir) {
          const safePack = resolveSafeArtifactPath(dryrunPackDir);
          if (safePack) args.push('--dryrun-pack-dir', safePack);
        }
        if (sglangSrc) {
          const safeSglang = resolveSafeArtifactPath(sglangSrc);
          if (safeSglang) args.push('--sglang-src', safeSglang);
        }
        args.push('--accel-tier', accelTier);
        args.push(enablePytorchDryrun ? '--enable-pytorch-dryrun' : '--no-pytorch-dryrun');
        if (manifestPath) {
          const safeMan = resolveSafeArtifactPath(manifestPath);
          if (safeMan) args.push('--manifest', safeMan);
        }
        if (simTuningPath) {
          args.push('--sim-tuning-json', simTuningPath);
        }
        args.push('--gpus-per-node', String(gpusPerNode));
        args.push('--io-mode', ioMode);
        args.push('--io-algo', ioAlgo);
        args.push(enableCosim ? '--enable-cosim' : '--no-enable-cosim');
        args.push(fabricTopology ? '--fabric-topology' : '--no-fabric-topology');
        args.push(l2WarmResidency ? '--l2-warm-residency' : '--no-l2-warm-residency');
        args.push(multiStreamOverlap ? '--multi-stream-overlap' : '--no-multi-stream-overlap');
        if (allowUnlocked) {
          args.push('--allow-unlocked');
        }
        args.push(drainTail ? '--drain-tail' : '--no-drain-tail');
        if (isCustomHwOrIo) {
          args.push('--arch-override-json', customHwPath);
        }
        if (addrstreamPath) {
          const safeAddr = resolveSafeArtifactPath(addrstreamPath);
          if (safeAddr) args.push('--addrstream-path', safeAddr);
        }
        args.push(allLoops ? '--all-loops' : '--no-all-loops');
        args.push(withMicroscope ? '--with-microscope' : '--no-with-microscope');
        args.push(strictLayerTrace ? '--strict-layer-trace' : '--no-strict-layer-trace');
        if (lockstepLayer) {
          args.push('--lockstep-layer');
          if (lockstepGpus >= 2) {
            args.push('--lockstep-gpus', String(lockstepGpus));
          }
          if (lockstepScope) {
            args.push('--lockstep-scope', lockstepScope);
          }
          if (lockstepLayers) {
            args.push('--lockstep-layers', lockstepLayers);
          }
          if (lockstepAddrTrace) {
            const safeLsAddr = resolveSafeArtifactPath(lockstepAddrTrace);
            if (safeLsAddr) args.push('--lockstep-addr-trace', safeLsAddr);
          }
          args.push('--lockstep-precision', lockstepPrecision);
          args.push(lockstepFullGrid ? '--full-grid' : '--no-full-grid');
          args.push('--megamoe-fused', lockstepMegamoeFused);
        } else {
          args.push('--no-lockstep-layer');
        }
        if (batchTokens > 0) {
          args.push('--batch-tokens', String(batchTokens));
        }
        if (deploymentMode === 'pd_disaggregated') {
          args.push(
            '--deployment-mode',
            'pd_disaggregated',
            '--prefill-instances',
            String(prefillInstances),
            '--decode-instances',
            String(decodeInstances),
            '--kv-transfer-mode',
            kvTransferMode
          );
          if (prefillParallel) args.push('--prefill-parallel', prefillParallel);
          if (decodeParallel) args.push('--decode-parallel', decodeParallel);
        }
        if (calFile) {
          const safeCal = resolveSafeArtifactPath(calFile);
          if (safeCal) args.push('--cal-file', safeCal);
        }
        args.push(noCal ? '--no-cal' : '--with-cal');
        if (threads > 0) args.push('--threads', String(threads));
        if (workers > 0) args.push('--workers', String(workers));
        if (usesCycleKernel || cacheJsonOverride) {
          args.push('--cache-json', effectiveCacheJson);
        }
        if (matrixJsonPath) {
          args.push('--workload-matrix-json', matrixJsonPath);
        }
        return args;
      };

      const decoratePoint = (row: Record<string, unknown>, bucket: WorkloadBucket) => {
        const enriched: Record<string, unknown> = {
          ...row,
          workload_bucket: bucket.label,
          workload_bucket_id: bucket.id,
          isl: Number(row.isl ?? bucket.isl),
          osl: Number(row.osl ?? bucket.osl),
        };
        if (sloTargets?.enabled) {
          const violations: string[] = [];
          const ttft99 = Number(row.ttft_p99_ms ?? 0);
          const itlMean = Number(row.itl_mean_ms ?? 0);
          const inter = Number(row.interactivity ?? 0);
          if (ttft99 > sloTargets.ttft_p99_ms) {
            violations.push(`TTFT P99 ${ttft99.toFixed(0)}ms > ${sloTargets.ttft_p99_ms}ms`);
          }
          if (itlMean > sloTargets.itl_mean_ms) {
            violations.push(`ITL ${itlMean.toFixed(1)}ms > ${sloTargets.itl_mean_ms}ms`);
          }
          if (sloTargets.min_interactivity > 0 && inter < sloTargets.min_interactivity) {
            violations.push(`Interactivity ${inter.toFixed(1)} < ${sloTargets.min_interactivity} tok/s/u`);
          }
          enriched.slo_pass = violations.length === 0;
          enriched.slo_violations = violations;
        }
        return enriched;
      };

      const primaryBucket = workloadBuckets[0];
      const useBatchMatrix =
        workloadBuckets.length > 1 || (workloadMode === 'open-loop' && qpsPoints.length > 1);

      let matrixJsonPath: string | undefined;
      const bucketByMatrixId = new Map<string, WorkloadBucket>();
      if (useBatchMatrix) {
        const matrixEntries: Array<Record<string, unknown>> = [];
        for (let bIdx = 0; bIdx < workloadBuckets.length; bIdx += 1) {
          const bucket = workloadBuckets[bIdx];
          if (workloadMode === 'open-loop') {
            for (let qIdx = 0; qIdx < qpsPoints.length; qIdx += 1) {
              const entryId = `${bucket.id}_q${qIdx}`;
              bucketByMatrixId.set(entryId, bucket);
              matrixEntries.push({
                id: entryId,
                label: bucket.label,
                isl: bucket.isl,
                osl: bucket.osl,
                qps: qpsPoints[qIdx],
                workload_mode: 'open-loop',
              });
            }
          } else {
            bucketByMatrixId.set(bucket.id, bucket);
            matrixEntries.push({
              id: bucket.id,
              label: bucket.label,
              isl: bucket.isl,
              osl: bucket.osl,
              concurrencies,
              workload_mode: 'closed-loop',
            });
          }
        }
        matrixJsonPath = path.join(absDir, 'workload_matrix.json');
        await fs.writeFile(matrixJsonPath, JSON.stringify(matrixEntries, null, 2) + '\n', 'utf-8');
        ctx.onProgress?.({
          stage: `Running single-process matrix sweep (${matrixEntries.length} workload buckets)`,
        });
      } else {
        ctx.onProgress?.({ stage: 'Starting 4-layer orchestrator' });
      }

      const runArgs = buildArgs(
        workloadMode === 'open-loop' ? qpsPoints[0] : qps,
        primaryBucket.isl,
        primaryBucket.osl,
        absDir,
        matrixJsonPath
      );
      await runPythonStreamed(runArgs, {
        timeoutMs: usesCycleKernel ? 36_000_000 : 300_000,
        signal: ctx.signal,
        onProgress: ctx.onProgress,
        extraEnv: childEnv,
      });

      const report = JSON.parse(
        await fs.readFile(path.join(absDir, 'e2e_report.json'), 'utf-8')
      ) as Record<string, unknown>;
      const mdRaw = await fs.readFile(path.join(absDir, 'e2e_report.md'), 'utf-8').catch(() => '');

      const sv = report.serving_report as Record<string, unknown> | undefined;
      const mergedResults: Record<string, unknown>[] = Array.isArray(sv?.results)
        ? (sv!.results as Record<string, unknown>[]).map((r) => {
            const bid = typeof r.bucket_id === 'string' ? r.bucket_id : '';
            const matchedBucket = bucketByMatrixId.get(bid) ?? primaryBucket;
            return decoratePoint(r, matchedBucket);
          })
        : [];

      if (sv) {
        sv.results = mergedResults;
        // Preserve structured mismatch explanation (R-04) when Custom Env, Custom GPU, non-CDNA preset, or multi-bucket suppresses reference overlay
        const suppressReasons: string[] = [];
        if (inputSource === 'custom') suppressReasons.push('custom environment profile');
        if (gpuArchMode === 'custom') suppressReasons.push('custom GPU microarchitecture');
        if (!gpuPreset.supports_cycle_co) suppressReasons.push(`non-CDNA GPU preset (${gpuPreset.label})`);
        if (workloadBuckets.length > 1) suppressReasons.push(`multi-bucket sweep (${workloadBuckets.length} ISL/OSL buckets)`);
        if (suppressReasons.length > 0) {
          sv.reference_comparison = {
            matched: false,
            reference: null,
            points: [],
            inter_mape_pct: null,
            tot_mape_pct: null,
            ref_mismatch_reason: `Reference overlay disabled for ${suppressReasons.join(', ')}`,
          };
        }
        await fs.writeFile(
          path.join(absDir, 'e2e_report.json'),
          JSON.stringify(report, null, 2) + '\n',
          'utf-8'
        );
      }

      const bundlePath = path.join(absDir, '01_framework_bundle.json');
      const frameworkBundle = await extractFrameworkBundlePreview(bundlePath);

      // Derive workload-aligned IO probe parameters from actual FrameworkBundle + simulated step telemetry
      const repConc =
        concurrencies.length > 0
          ? concurrencies[Math.floor(concurrencies.length / 2)]
          : 16;
      let bundleModelSpec: Record<string, unknown> = {};
      let bundleTopo: Record<string, unknown> = {};
      try {
        const rawBundle = JSON.parse(await fs.readFile(bundlePath, 'utf-8')) as Record<string, unknown>;
        if (rawBundle.model_spec && typeof rawBundle.model_spec === 'object') {
          bundleModelSpec = rawBundle.model_spec as Record<string, unknown>;
        }
        const prov = rawBundle.provenance as Record<string, unknown> | undefined;
        if (prov?.topology && typeof prov.topology === 'object') {
          bundleTopo = prov.topology as Record<string, unknown>;
        }
      } catch {
        // Best-effort bundle read; fallback defaults below remain safe
      }

      const topoInfo = resolveParallelGpuCount(parallel);
      const probeGpus = Math.max(2, Number(bundleTopo.world_size ?? topoInfo.gpus) || topoInfo.gpus);
      const configuredGpn = Math.max(1, Math.round(activeIoFabric.gpus_per_node || Number(bundleTopo.gpus_per_node) || 8));
      const probeGpn = Math.max(1, Math.min(probeGpus, configuredGpn));
      const probeNodes = Math.max(1, Math.ceil(probeGpus / probeGpn));
      const dpSize = Math.max(1, Number(bundleTopo.dp_size ?? (topoInfo.hasEp ? probeGpus : 1)) || 1);
      const modelH = Math.max(128, Number(bundleModelSpec.H ?? bundleModelSpec.hidden_size ?? 7168) || 7168);
      const modelTopk = Math.max(1, Number(bundleModelSpec.topk ?? bundleModelSpec.experts_per_token ?? 8) || 8);
      const modelLayers = Math.max(1, Number(bundleModelSpec.n_layers ?? bundleModelSpec.num_hidden_layers ?? 61) || 61);
      const rawPrec = String(bundleModelSpec.moe_prec ?? bundleModelSpec.precision ?? 'fp8').toLowerCase();
      const dispatchBpe =
        rawPrec.includes('bf16') || rawPrec.includes('fp16')
          ? 2.0
          : rawPrec.includes('fp4') || rawPrec.includes('mxfp4')
            ? 0.53125
            : rawPrec.includes('fp32')
              ? 4.0
              : 1.03125;
      const tokensPerRank = Math.max(1, Math.round((repConc / dpSize) * (1 + Math.max(0, mtpK || 0))));
      const epDispatchMsgBytes = Math.max(4096, Math.round(tokensPerRank * modelTopk * modelH * dispatchBpe));
      const tpAllreduceMsgBytes = Math.max(4096, Math.round(tokensPerRank * modelH * 2.0));
      const primaryColl = topoInfo.hasEp ? 'alltoall' : 'allreduce';
      const primaryMsgBytes = primaryColl === 'alltoall' ? epDispatchMsgBytes : tpAllreduceMsgBytes;

      // Derive representative per-layer compute overlap window (us) from simulated decode step latency
      const repPoint =
        mergedResults.find((r) => Number(r.concurrency) === repConc) ??
        mergedResults[Math.floor(mergedResults.length / 2)];
      const repStepMs = Number(
        repPoint?.avg_decode_step_ms ??
        repPoint?.decode_step_ms ??
        repPoint?.tpot_ms ??
        0
      );
      const probeComputeUs =
        Number.isFinite(repStepMs) && repStepMs > 0
          ? Math.max(5, Math.min(5000, Math.round(((repStepMs * 1000) / modelLayers) * 0.7 * 10) / 10))
          : 120;

      // Run L2-IO Collective Fabric Probe with the active custom IO calibration
      let layerIoProbe: LayerIoProbeResult | null = null;
      let ioProbePath = '';
      try {
        ctx.onProgress?.({ stage: 'Running L2-IO Fabric Collective Probe' });
        const ioAlgo = mapCollectiveAlgoForIoCli(activeIoFabric.collective_algo);
        const ioProbeArgs = [
          '-m',
          'modules.kernel_isa.io_cli',
          '--arch',
          nativeGpu,
          '--gpus',
          String(probeGpus),
          '--nodes',
          String(probeNodes),
          '--gpus-per-node',
          String(probeGpn),
          '--nics-per-gpu',
          String(Math.max(1, Math.round(activeIoFabric.scale_out_nics_per_gpu || 1))),
          '--collective',
          primaryColl,
          '--bytes',
          String(primaryMsgBytes),
          '--topk',
          String(modelTopk),
          '--algo',
          ioAlgo,
          '--fidelity',
          activeIoFabric.io_fidelity === 'packet' ? 'packet' : 'flow',
          '--compute-us',
          String(probeComputeUs),
          '--io-cal-file',
          customIoCalPath,
          '--json',
        ];
        if (!activeIoFabric.comm_compute_overlap) ioProbeArgs.push('--no-overlap');
        if (activeIoFabric.dcqcn_enabled) ioProbeArgs.push('--dcqcn');
        else ioProbeArgs.push('--no-dcqcn');

        const { stdout: ioOut } = await runPythonStreamed(ioProbeArgs, {
          timeoutMs: 30_000,
          signal: ctx.signal,
          extraEnv: childEnv,
        });
        const ioParsed = JSON.parse(ioOut.trim()) as Record<string, unknown>;
        layerIoProbe = parseIoProbeResult(ioParsed, {
          collective: primaryColl,
          msg_bytes: primaryMsgBytes,
          gpus: probeGpus,
          nodes: probeNodes,
          gpus_per_node: probeGpn,
          fidelity: activeIoFabric.io_fidelity,
        });

        // Also probe AllReduce when primary was AllToAll (MoE EP) for complete collective visibility
        if (primaryColl === 'alltoall') {
          const arArgs = ioProbeArgs.map((tok, i) => {
            if (i > 0 && ioProbeArgs[i - 1] === '--collective') return 'allreduce';
            if (i > 0 && ioProbeArgs[i - 1] === '--bytes') return String(tpAllreduceMsgBytes);
            return tok;
          });
          const { stdout: arOut } = await runPythonStreamed(arArgs, {
            timeoutMs: 20_000,
            signal: ctx.signal,
            extraEnv: childEnv,
          }).catch(() => ({ stdout: '' }));
          if (arOut.trim()) {
            const arParsed = JSON.parse(arOut.trim()) as Record<string, unknown>;
            const arRes = parseIoProbeResult(arParsed, {
              collective: 'allreduce',
              msg_bytes: tpAllreduceMsgBytes,
              gpus: probeGpus,
              nodes: probeNodes,
              gpus_per_node: probeGpn,
              fidelity: activeIoFabric.io_fidelity,
            });
            layerIoProbe.secondary_collective = {
              collective: 'allreduce',
              msg_bytes: arRes.msg_bytes,
              algo: arRes.algo,
              makespan_us: arRes.makespan_us,
              eff_bw_gbs: arRes.eff_bw_gbs,
              exposed_io_us: arRes.exposed_io_us,
            };
          }
        }

        ioProbePath = path.join(absDir, '02_io_probe.json');
        await fs.writeFile(ioProbePath, JSON.stringify(layerIoProbe, null, 2) + '\n', 'utf-8');
      } catch (probeErr) {
        layerIoProbe = {
          collective: primaryColl,
          msg_bytes: primaryMsgBytes,
          gpus: probeGpus,
          nodes: probeNodes,
          gpus_per_node: probeGpn,
          algo: activeIoFabric.collective_algo,
          fidelity: activeIoFabric.io_fidelity,
          makespan_us: 0,
          exposed_io_us: 0,
          overlap_pct: 0,
          eff_bw_gbs: 0,
          error: probeErr instanceof Error ? probeErr.message : 'L2-IO probe unavailable',
        };
      }

      // Run L2 Operator & L1 Microarch Telemetry Probe against the exact FrameworkBundle
      let layerComputeProbe: LayerComputeProbeResult | null = null;
      let layerProbePath = '';
      try {
        ctx.onProgress?.({ stage: 'Running L2 Operator & L1 Microarch Telemetry Probe' });
        layerProbePath = path.join(absDir, '02_layer_probe.json');
        const layerProbeArgs = [
          '-m',
          'modules.kernel_isa.src.layer_probe',
          '--bundle',
          bundlePath,
          '--l2-mode',
          modes.kernel_isa,
          '--l1-mode',
          modes.microarch,
          '--isl',
          String(primaryBucket.isl),
          '--osl',
          String(primaryBucket.osl),
          '--concurrency',
          String(repConc),
          '--mtp-k',
          String(mtpK),
          '--backend',
          backend,
          '--threads',
          String(threads > 0 ? threads : 4),
          '--out',
          layerProbePath,
        ];
        if (calFile) {
          const safeCal = resolveSafeArtifactPath(calFile);
          if (safeCal) layerProbeArgs.push('--cal-file', safeCal);
        }
        if (noCal) layerProbeArgs.push('--no-cal');
        if (imageCatalogResolved) {
          const catExists = await fs
            .stat(imageCatalogResolved.absDir)
            .then((st) => st.isDirectory())
            .catch(() => false);
          if (catExists) {
            layerProbeArgs.push('--image-catalog-dir', imageCatalogResolved.absDir);
          }
        }
        if (lockstepLayer && usesCycleKernel) {
          layerProbeArgs.push(
            '--lockstep-dir',
            path.join(absDir, 'microscope', '4e_lockstep_layer'),
            '--lockstep-scope',
            lockstepScope ?? 'both',
            '--require-lockstep'
          );
        }

        const { stdout: probeOut } = await runPythonStreamed(layerProbeArgs, {
          timeoutMs: usesCycleKernel ? 90_000 : 25_000,
          signal: ctx.signal,
          extraEnv: childEnv,
        });
        if (probeOut.trim()) {
          layerComputeProbe = JSON.parse(probeOut.trim()) as LayerComputeProbeResult;
        }
      } catch (probeErr) {
        if (lockstepLayer && usesCycleKernel) {
          const msg = probeErr instanceof Error ? probeErr.message : String(probeErr);
          throw new Error(`多卡锁步算子详情校验失败（拒绝静默回退）：${msg}`);
        }
        layerProbePath = '';
        layerComputeProbe = null;
      }

      const artifactSpecs: Array<{
        absPath: string;
        layer: ArtifactEntry['layer'];
        description: string;
        displayName?: string;
      }> = [
        {
          absPath: customHwPath,
          layer: 'l1',
          description: 'L1 GPU Compute Microarchitecture & IO Fabric specification JSON',
        },
        {
          absPath: customIoCalPath,
          layer: 'l1',
          description: 'L1/L2-IO Network & Link Calibration JSON (xGMI/NVLink/UALink/SUE/RoCE/IB)',
        },
        {
          absPath: path.join(absDir, '01_framework_bundle.json'),
          layer: 'l3',
          description: 'L3 Framework Graph output -> L2/L4 input (model_spec, profile, HBM, execution DAG)',
        },
        {
          absPath: path.join(absDir, '01b_kernel_lock.json'),
          layer: 'l2',
          description: 'Stage 1b Extraction-Time Kernel Lock Table JSON (op -> ordered .co + symbol)',
        },
        {
          absPath: path.join(absDir, '02_serving_report.json'),
          layer: 'l4',
          description: 'L4 Serving Engine output (per-point latency, throughput, scheduler telemetry)',
        },
        {
          absPath: path.join(absDir, 'e2e_report.json'),
          layer: 'overall',
          description: 'Unified 4-layer E2E orchestrator report JSON',
        },
        {
          absPath: path.join(absDir, 'e2e_report.md'),
          layer: 'overall',
          description: 'Rendered Markdown E2E analysis report',
        },
      ];
      if (layerProbePath) {
        artifactSpecs.splice(3, 0, {
          absPath: layerProbePath,
          layer: 'l2',
          description: 'L2 Operator Latency Breakdown & L1 Microarch Roofline/Stall Telemetry JSON',
        });
      }
      if (ioProbePath) {
        artifactSpecs.splice(3, 0, {
          absPath: ioProbePath,
          layer: 'l2',
          description: 'L2-IO Collective Fabric Probe JSON (AllToAll/AllReduce latency, BW & bottlenecks)',
        });
      }
      if (customProfilePath) {
        artifactSpecs.unshift({
          absPath: customProfilePath,
          layer: 'l3',
          description: 'Custom environment framework profile JSON synthesized from user inputs',
        });
      }
      if (usesCycleKernel || cacheJsonOverride) {
        artifactSpecs.push({
          absPath: effectiveCacheJson,
          layer: 'l2',
          description: 'Persistent L2/L1 .co microarch oracle cache JSON',
        });
      }

      // Load Stage 3.5 Microscope report & artifacts if generated
      const microscopeReportPath = path.join(absDir, 'microscope', 'microscope_report.json');
      let microscopeReport: SimulationRunPayload['microscope_report'] = null;
      try {
        const msRaw = await fs.readFile(microscopeReportPath, 'utf-8');
        microscopeReport = JSON.parse(msRaw) as SimulationRunPayload['microscope_report'];
        artifactSpecs.push({
          absPath: microscopeReportPath,
          layer: 'l1',
          description: 'Stage 3.5 Microscope Report JSON (4b CFG/Comm-IR, 4c L1 Ablations, 4d 8-rank Scale-Up IO)',
        });
        for (const pt of microscopeReport?.points ?? []) {
          const s4d = pt?.stage_4d;
          if (s4d?.io_study_path && !String(s4d.io_study_path).startsWith('error:')) {
            artifactSpecs.push({
              absPath: s4d.io_study_path,
              layer: 'l1',
              description: `Stage 4d Scale-Up IO Study JSON (${pt.point_context?.label ?? 'point'})`,
            });
          }
          if (s4d?.perfetto_path && !String(s4d.perfetto_path).startsWith('error:')) {
            artifactSpecs.push({
              absPath: s4d.perfetto_path,
              layer: 'l1',
              description: `Stage 4d Perfetto Timeline JSON (${pt.point_context?.label ?? 'point'})`,
            });
          }
        }
        microscopeReport = await hydrateLockstepBucketsFromDisk(absDir, microscopeReport, artifactSpecs);
        const lsRep = microscopeReport?.lockstep_layer;
        if (lsRep?.report_path) {
          artifactSpecs.push({
            absPath: lsRep.report_path,
            layer: 'l1',
            description: `Stage 4e Cross-Layer Lockstep Real .co Report JSON (${lsRep.num_gpus} GPUs, ${lsRep.phase})`,
          });
        }
        if (lsRep?.perfetto_path) {
          artifactSpecs.push({
            absPath: lsRep.perfetto_path,
            layer: 'l1',
            description: `Stage 4e Cross-Layer Lockstep Perfetto Timeline JSON (${lsRep.num_gpus} GPUs)`,
          });
        }
      } catch {
        microscopeReport = null;
      }

      const kernelLockTable = await fs
        .readFile(path.join(absDir, '01b_kernel_lock.json'), 'utf-8')
        .then((t) => JSON.parse(t) as SimulationRunPayload['kernel_lock'])
        .catch(() => null);
      const artifacts = await collectArtifacts(artifactSpecs);

      const typedReport = report as unknown as SimulationRunPayload['report'];
      const createdAt = new Date().toISOString();
      const payload: SimulationRunPayload = {
        report: typedReport,
        markdown: mdRaw,
        run_id: runId,
        created_at: createdAt,
        artifact_dir: relDir,
        artifacts,
        framework_bundle: frameworkBundle,
        kernel_lock: kernelLockTable,
        layer_io_probe: layerIoProbe,
        layer_compute_probe: layerComputeProbe,
        microscope_report: microscopeReport,
        resolved_hw_summary: {
          gpu_arch_mode: gpuArchMode,
          gpu_preset_id: gpuPresetId,
          native_simulator_gpu: nativeGpu,
          gpu_spec: activeGpuSpec,
          io_fabric: activeIoFabric,
          slo_targets: sloTargets,
          workload_buckets: workloadBuckets,
        },
        cli_command: ['python3', ...runArgs].join(' '),
        input_source: inputSource,
        request_snapshot: body,
      };

      try {
        const pts = Array.isArray(typedReport?.serving_report?.results)
          ? typedReport.serving_report.results
          : [];
        const peakTot = pts.reduce((acc: number, p) => Math.max(acc, Number(p?.tot_tok_s_gpu ?? 0)), 0);
        const peakInter = pts.reduce((acc: number, p) => Math.max(acc, Number(p?.interactivity ?? 0)), 0);
        const ttfts = pts
          .map((p) => Number(p?.ttft_p50_ms ?? 0))
          .filter((v: number) => Number.isFinite(v) && v > 0);
        const minTtft = ttfts.length > 0 ? Math.min(...ttfts) : 0;
        const summary: SavedRunSummary = {
          run_id: runId,
          created_at: createdAt,
          profile: String(body.profile || typedReport?.framework_summary?.framework || 'custom'),
          framework: String(typedReport?.framework_summary?.framework || 'unknown'),
          model: String(typedReport?.framework_summary?.model || body.model || 'unknown'),
          gpu: String(activeGpuSpec?.name || typedReport?.framework_summary?.gpu || body.gpu || 'unknown'),
          parallel: String(typedReport?.framework_summary?.parallel || body.parallel || ''),
          input_source: inputSource,
          modes,
          peak_tot_per_gpu: Number(peakTot.toFixed(1)),
          peak_interactivity: Number(peakInter.toFixed(1)),
          min_ttft_p50_ms: Number(minTtft.toFixed(1)),
          elapsed_s: Number(Number(typedReport?.total_elapsed_s ?? 0).toFixed(2)),
          num_points: pts.length,
          artifact_dir: relDir,
          has_payload: true,
        };
        await fs.writeFile(path.join(absDir, 'run_summary.json'), JSON.stringify(summary, null, 2), 'utf-8');
        await fs.writeFile(path.join(absDir, 'run_payload.json'), JSON.stringify(payload), 'utf-8');
      } catch {
        // non-fatal persistence failure
      }

      return payload;
    };

    if (isAsync) {
      const job = startBackgroundJob('simulate', 'Simulation failed', executeSimulate);
      res.status(202).json(serializeJob(job));
      return;
    }

    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeSimulate({ signal: abortCtrl.signal });
      res.json(result);
    } catch (err) {
      if (res.writableEnded || abortCtrl.signal.aborted) return;
      const formatted = formatPythonError(err, 'Simulation failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  // -------------------------------------------------------------------------
  // Saved Simulation Run History Endpoints (GET/DELETE /api/runs)
  // -------------------------------------------------------------------------

  const SAFE_RUN_ID_RE = /^e2e-[a-zA-Z0-9._-]{4,80}$/;

  async function buildSummaryFromLegacyRunDir(runId: string, absDir: string): Promise<SavedRunSummary | null> {
    try {
      const reportRaw = await fs.readFile(path.join(absDir, 'e2e_report.json'), 'utf-8');
      const report = JSON.parse(reportRaw) as Record<string, any>;
      const st = await fs.stat(path.join(absDir, 'e2e_report.json')).catch(() => null);
      const pts = Array.isArray(report?.serving_report?.results) ? report.serving_report.results : [];
      const peakTot = pts.reduce((acc: number, p: any) => Math.max(acc, Number(p?.tot_tok_s_gpu ?? 0)), 0);
      const peakInter = pts.reduce((acc: number, p: any) => Math.max(acc, Number(p?.interactivity ?? 0)), 0);
      const ttfts = pts.map((p: any) => Number(p?.ttft_p50_ms ?? 0)).filter((v: number) => Number.isFinite(v) && v > 0);
      const minTtft = ttfts.length > 0 ? Math.min(...ttfts) : 0;
      const fw = report?.framework_summary ?? {};
      const modes = report?.modes ?? { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' };
      return {
        run_id: runId,
        created_at: st ? new Date(st.mtimeMs).toISOString() : new Date().toISOString(),
        profile: String(report?.config?.profile ?? fw.framework ?? 'legacy'),
        framework: String(fw.framework ?? 'unknown'),
        model: String(fw.model ?? report?.config?.model ?? 'unknown'),
        gpu: String(fw.gpu ?? report?.config?.gpu ?? 'unknown'),
        parallel: String(fw.parallel ?? report?.config?.parallel ?? ''),
        input_source: 'public',
        modes,
        peak_tot_per_gpu: Number(peakTot.toFixed(1)),
        peak_interactivity: Number(peakInter.toFixed(1)),
        min_ttft_p50_ms: Number(minTtft.toFixed(1)),
        elapsed_s: Number(Number(report?.total_elapsed_s ?? 0).toFixed(2)),
        num_points: pts.length,
        artifact_dir: path.relative(REPO_ROOT, absDir).split(path.sep).join('/'),
        has_payload: false,
      };
    } catch {
      return null;
    }
  }

  app.get('/api/runs', async (_req, res) => {
    try {
      await fs.mkdir(RUNS_UI_ROOT, { recursive: true });
      const entries = await fs.readdir(RUNS_UI_ROOT, { withFileTypes: true });
      const e2eDirs = entries.filter((e) => e.isDirectory() && SAFE_RUN_ID_RE.test(e.name));
      const summaries: SavedRunSummary[] = [];
      for (const dir of e2eDirs) {
        const absDir = path.join(RUNS_UI_ROOT, dir.name);
        try {
          const sumRaw = await fs.readFile(path.join(absDir, 'run_summary.json'), 'utf-8');
          const parsed = JSON.parse(sumRaw) as SavedRunSummary;
          if (parsed && parsed.run_id) {
            summaries.push(parsed);
            continue;
          }
        } catch {
          // fall back to legacy e2e_report.json indexing
        }
        const legacy = await buildSummaryFromLegacyRunDir(dir.name, absDir);
        if (legacy) summaries.push(legacy);
      }
      summaries.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
      res.json({ runs: summaries.slice(0, 80) });
    } catch (err) {
      res.status(500).json({ error: 'Failed to list saved simulation runs', details: String(err) });
    }
  });

  app.get('/api/runs/:runId', async (req, res) => {
    const runId = String(req.params.runId || '');
    if (!SAFE_RUN_ID_RE.test(runId)) {
      res.status(400).json({ error: 'Invalid runId' });
      return;
    }
    const absDir = path.join(RUNS_UI_ROOT, runId);
    try {
      const payloadRaw = await fs.readFile(path.join(absDir, 'run_payload.json'), 'utf-8');
      const savedPayload = JSON.parse(payloadRaw) as SimulationRunPayload;
      if (savedPayload.microscope_report) {
        const extraSpecs: Array<{ absPath: string; layer: ArtifactEntry['layer']; description: string }> = [];
        savedPayload.microscope_report = await hydrateLockstepBucketsFromDisk(
          absDir,
          savedPayload.microscope_report,
          extraSpecs
        );
        if (extraSpecs.length > 0) {
          const extraArts = await collectArtifacts(extraSpecs);
          const existingPaths = new Set((savedPayload.artifacts ?? []).map((a) => a.rel_path));
          savedPayload.artifacts = [
            ...(savedPayload.artifacts ?? []),
            ...extraArts.filter((a) => !existingPaths.has(a.rel_path)),
          ];
        }
      }
      if (
        savedPayload.framework_bundle &&
        (!savedPayload.framework_bundle.prefill_moe_layer_ops ||
          !savedPayload.framework_bundle.prefill_dense_layer_ops)
      ) {
        const refreshedBundle = await extractFrameworkBundlePreview(
          path.join(absDir, '01_framework_bundle.json')
        );
        if (refreshedBundle) {
          savedPayload.framework_bundle = refreshedBundle;
        }
      }
      res.json(savedPayload);
      return;
    } catch {
      // Fallback: reconstruct payload for legacy run directories
    }
    try {
      const reconstructed = await reconstructRunPayloadFromDisk(runId, absDir);
      void (async () => {
        try {
          await fs.writeFile(path.join(absDir, 'run_payload.json'), JSON.stringify(reconstructed, null, 2), 'utf-8');
          const summary = await buildSummaryFromLegacyRunDir(runId, absDir);
          if (summary) {
            summary.has_payload = true;
            await fs.writeFile(path.join(absDir, 'run_summary.json'), JSON.stringify(summary, null, 2), 'utf-8');
          }
        } catch {
          // non-fatal cache backfill
        }
      })();
      res.json(reconstructed);
    } catch {
      res.status(404).json({ error: `Saved simulation run '${runId}' not found` });
    }
  });

  async function reconstructRunPayloadFromDisk(runId: string, absDir: string): Promise<SimulationRunPayload> {
    const report = JSON.parse(await fs.readFile(path.join(absDir, 'e2e_report.json'), 'utf-8'));
    const markdown = await fs.readFile(path.join(absDir, 'e2e_report.md'), 'utf-8').catch(() => '');
    const frameworkBundle = await extractFrameworkBundlePreview(path.join(absDir, '01_framework_bundle.json'));
    const kernelLockTable = await fs
      .readFile(path.join(absDir, '01b_kernel_lock.json'), 'utf-8')
      .then((t) => JSON.parse(t) as SimulationRunPayload['kernel_lock'])
      .catch(() => null);
    const layerComputeProbe = await fs
      .readFile(path.join(absDir, '02_layer_probe.json'), 'utf-8')
      .then((t) => JSON.parse(t) as LayerComputeProbeResult)
      .catch(() => null);
    const layerIoProbe = await fs
      .readFile(path.join(absDir, '02_io_probe.json'), 'utf-8')
      .then((t) => JSON.parse(t) as LayerIoProbeResult)
      .catch(() => null);
    const relDir = path.relative(REPO_ROOT, absDir).split(path.sep).join('/');
    const legacyArtifactSpecs: Array<{ absPath: string; layer: ArtifactEntry['layer']; description: string }> = [
      { absPath: path.join(absDir, '01_framework_bundle.json'), layer: 'l3', description: 'L3 Framework Bundle JSON' },
      { absPath: path.join(absDir, '01b_kernel_lock.json'), layer: 'l2', description: 'Stage 1b Kernel Lock Table JSON' },
      { absPath: path.join(absDir, '02_layer_probe.json'), layer: 'l2', description: 'L2/L1 Layer Probe JSON' },
      { absPath: path.join(absDir, '02_io_probe.json'), layer: 'l2', description: 'L2-IO Collective Fabric Probe JSON' },
      { absPath: path.join(absDir, '02_serving_report.json'), layer: 'l4', description: 'L4 Serving Report JSON' },
      { absPath: path.join(absDir, 'e2e_report.json'), layer: 'overall', description: 'Unified E2E Report JSON' },
      { absPath: path.join(absDir, 'e2e_report.md'), layer: 'overall', description: 'Rendered Markdown Report' },
    ];
    let microscopeReport = await fs
      .readFile(path.join(absDir, 'microscope', 'microscope_report.json'), 'utf-8')
      .then((t) => JSON.parse(t) as SimulationRunPayload['microscope_report'])
      .catch(() => null);
    microscopeReport = await hydrateLockstepBucketsFromDisk(absDir, microscopeReport, legacyArtifactSpecs);
    if (microscopeReport?.lockstep_layer?.report_path) {
      legacyArtifactSpecs.push({
        absPath: microscopeReport.lockstep_layer.report_path,
        layer: 'l1',
        description: `Stage 4e Lockstep Report (${microscopeReport.lockstep_layer.phase})`,
      });
    }
    if (microscopeReport?.lockstep_layer?.perfetto_path) {
      legacyArtifactSpecs.push({
        absPath: microscopeReport.lockstep_layer.perfetto_path,
        layer: 'l1',
        description: `Stage 4e Lockstep Perfetto Timeline (${microscopeReport.lockstep_layer.phase})`,
      });
    }
    const artifacts = await collectArtifacts(legacyArtifactSpecs);
    const st = await fs.stat(path.join(absDir, 'e2e_report.json')).catch(() => null);
    return {
      report,
      markdown,
      run_id: runId,
      created_at: st ? new Date(st.mtimeMs).toISOString() : new Date().toISOString(),
      artifact_dir: relDir,
      artifacts,
      framework_bundle: frameworkBundle,
      kernel_lock: kernelLockTable,
      layer_io_probe: layerIoProbe,
      layer_compute_probe: layerComputeProbe,
      microscope_report: microscopeReport,
      input_source: 'public',
    };
  }

  async function adoptOrphanOrchestratorJobs(): Promise<void> {
    const procs = await discoverRunningOrchestratorProcesses();
    for (const proc of procs) {
      const existing = Array.from(jobStore.values()).find(
        (j) =>
          (j.adoptedPid === proc.pid || j.adoptedRunId === proc.runId) &&
          (j.status === 'running' || j.status === 'queued')
      );
      if (existing) continue;
      // Skip if this server itself already has a non-adopted running simulate job
      const hasManagedSim = Array.from(jobStore.values()).some(
        (j) => j.kind === 'simulate' && j.status === 'running' && !j.adoptedPid
      );
      if (hasManagedSim) continue;

      const jobId = `adopted-${proc.runId}`;
      const startedAt = Date.now() - Math.max(0, proc.elapsedS) * 1000;
      const initialPatch = await inspectAdoptedRunProgress(proc.pid, proc.runId, proc.outDir);
      const job: InternalJob = {
        id: jobId,
        kind: 'simulate',
        status: 'running',
        startedAt,
        pointStartedAt: startedAt,
        completedPointDurationsS: [],
        adoptedRunId: proc.runId,
        adoptedPid: proc.pid,
        progress: {
          stage: initialPatch.stage ?? `后台仿真运行中 (${proc.runId})`,
          sim_calls: initialPatch.sim_calls ?? 0,
          cache_hits: 0,
          overall_pct: initialPatch.overall_pct ?? 15,
          point_index: 1,
          total_points: 1,
          completed_points: 0,
          point_pct: initialPatch.overall_pct ?? 15,
          graph_region: initialPatch.graph_region ?? '后台仿真已重连',
          last_kernel: initialPatch.last_kernel,
          stage_history: [{ stage: initialPatch.stage ?? '后台仿真已重连', at_s: proc.elapsedS, sim_calls: 0, cache_hits: 0 }],
          recent_kernels: initialPatch.recent_kernels ?? [],
        },
        abortCtrl: new AbortController(),
      };
      jobStore.set(jobId, job);

      const monitor = async () => {
        while (job.status === 'running' && !job.abortCtrl.signal.aborted) {
          await new Promise((r) => setTimeout(r, 2000));
          if (job.status !== 'running' || job.abortCtrl.signal.aborted) break;
          const alive = isPidAlive(proc.pid);
          const patch = await inspectAdoptedRunProgress(proc.pid, proc.runId, proc.outDir);
          job.progress = {
            ...job.progress,
            ...patch,
            overall_pct: Math.max(job.progress.overall_pct ?? 0, patch.overall_pct ?? 0),
            point_pct: Math.max(job.progress.point_pct ?? 0, patch.overall_pct ?? 0),
          };
          if (!alive) {
            try {
              const payload = await reconstructRunPayloadFromDisk(proc.runId, proc.outDir);
              await fs.writeFile(path.join(proc.outDir, 'run_payload.json'), JSON.stringify(payload, null, 2), 'utf-8').catch(() => {});
              const summary = await buildSummaryFromLegacyRunDir(proc.runId, proc.outDir);
              if (summary) {
                summary.has_payload = true;
                await fs.writeFile(path.join(proc.outDir, 'run_summary.json'), JSON.stringify(summary, null, 2), 'utf-8').catch(() => {});
              }
              job.result = payload;
              job.progress = { ...job.progress, stage: '仿真已完成', overall_pct: 100, point_pct: 100, completed_points: 1 };
              job.status = 'completed';
              job.finishedAt = Date.now();
            } catch (err) {
              job.error = {
                status: 500,
                error: `后台仿真进程 (${proc.runId}) 已退出，未生成最终报告 e2e_report.json。`,
                details: err instanceof Error ? err.message : String(err),
              };
              job.status = 'failed';
              job.finishedAt = Date.now();
            }
            break;
          }
        }
      };
      void monitor();
    }
  }

  void adoptOrphanOrchestratorJobs();

  // Standalone Stage 4e Cross-Layer Real .co Lockstep Runner (POST /api/lockstep-layer)
  app.post('/api/lockstep-layer', async (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const numGpus = sanitizeInt(body.num_gpus, 2, 64, 8);
    const gpuArch = ALLOWED_GPUS.has(String(body.gpu_arch ?? 'mi300x')) ? String(body.gpu_arch) : 'mi300x';
    const batchTokens = sanitizeInt(body.batch_tokens, 1, 8192, 32);
    const hiddenDim = sanitizeInt(body.hidden_dim, 1024, 16384, 7168);
    const phase = body.phase === 'prefill' ? 'prefill' : 'decode';
    const fidelity = body.fidelity === 'fast' ? 'fast' : 'cycle';
    const modelId = sanitizeSafeText(body.model, 80);
    const layersSpecRaw = sanitizeSafeText(body.layers_spec, 128).replace(/[^a-zA-Z0-9,\-\s]/g, '').trim();
    const layersSpec = layersSpecRaw || 'representative';
    const addrTraceRaw = sanitizeSafeText(body.addr_trace_path, 256);
    const safeAddrTrace = addrTraceRaw ? (resolveSafeArtifactPath(addrTraceRaw) ?? '') : '';
    const maxCtasPerRank = sanitizeInt(body.max_ctas_per_rank, 0, 256, 0);
    const reqXcds = sanitizeInt(body.xcds_override, 0, 16, 0);
    const reqCus = sanitizeInt(body.cus_override, 0, 64, 0);
    const autoXcds =
      reqXcds > 0
        ? reqXcds
        : maxCtasPerRank > 0 && maxCtasPerRank <= 8
          ? Math.min(numGpus > 8 ? 1 : 2, maxCtasPerRank)
          : 0;
    const autoCus =
      reqCus > 0
        ? reqCus
        : maxCtasPerRank > 0 && maxCtasPerRank <= 8
          ? Math.max(2, Math.min(4, Math.ceil(maxCtasPerRank / Math.max(1, autoXcds))))
          : 0;

    try {
      await ensureHeterosimCpu();
      const { runId, absDir, relDir } = await createRunArtifactDir('lockstep');
      const pyScript = [
        'import json, sys',
        'from modules.framework_graph.src.adapter import BUILTIN_MODELS',
        'from modules.kernel_isa.src.lockstep_layer import run_lockstep_layer_simulation',
        'cfg = json.loads(sys.argv[1])',
        'mid = cfg.pop("model_id", "")',
        'ms = BUILTIN_MODELS.get(mid) or {}',
        'if ms:',
        '    cfg.setdefault("num_layers", int(ms.get("num_layers", 61)))',
        '    cfg.setdefault("dense_layers", int(ms.get("dense_layers", 0)))',
        '    cfg.setdefault("moe_layers", int(ms.get("moe_layers", cfg["num_layers"] - cfg["dense_layers"])))',
        'rep = run_lockstep_layer_simulation(**cfg)',
        'print(json.dumps(rep))',
      ].join('\n');
      const payload = {
        out_dir: absDir,
        model_id: modelId,
        layers_spec: layersSpec,
        num_gpus: numGpus,
        gpus_per_node: Math.min(8, numGpus),
        gpu_arch: gpuArch,
        batch_tokens: batchTokens,
        hidden_dim: hiddenDim,
        phase,
        fidelity,
        addr_trace_path: safeAddrTrace,
        max_ctas_per_rank: maxCtasPerRank,
        ...(autoXcds > 0 ? { xcds_override: autoXcds } : {}),
        ...(autoCus > 0 ? { cus_override: autoCus } : {}),
      };
      const { stdout } = await runPython(['-c', pyScript, JSON.stringify(payload)], 300_000);
      const report = JSON.parse(stdout.trim());
      const artifacts = await collectArtifacts([
        {
          absPath: path.join(absDir, 'lockstep_layer_report.json'),
          layer: 'l1',
          description: `Cross-Layer Lockstep Real .co Report JSON (${numGpus} GPUs, ${phase})`,
        },
        {
          absPath: path.join(absDir, 'perfetto_lockstep_timeline.json'),
          layer: 'l1',
          description: `Cross-Layer Lockstep Perfetto Timeline JSON (${numGpus} GPUs)`,
        },
      ]);
      res.json({
        run_id: runId,
        artifact_dir: relDir,
        artifacts,
        lockstep_layer: report,
      });
    } catch (err) {
      const formatted = formatPythonError(err, 'Cross-layer lockstep simulation failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.delete('/api/runs/:runId', async (req, res) => {
    const runId = String(req.params.runId || '');
    if (!SAFE_RUN_ID_RE.test(runId)) {
      res.status(400).json({ error: 'Invalid runId' });
      return;
    }
    const absDir = path.join(RUNS_UI_ROOT, runId);
    try {
      await fs.rm(absDir, { recursive: true, force: true });
      res.json({ ok: true, run_id: runId });
    } catch (err) {
      res.status(500).json({ error: 'Failed to delete saved run', details: String(err) });
    }
  });

  // -------------------------------------------------------------------------
  // Standalone Layer Execution Endpoints (L1 ~ L4)
  // -------------------------------------------------------------------------

  const L1_TRACE_PRESETS: Record<string, string> = {
    peer_remote: [
      '# P0/P1 Peer Remote LD/ST + ADDRSTREAM Demo Trace (GPU0 -> GPU1 & GPU2)',
      'WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine',
      'WAVE',
      'LOOP 8 256',
      'LD 0x10000000 4 sc0 peer=1',
      'ST 0x10000400 2 sc1 peer=1',
      'ENDLOOP',
      'WAITCNT 0 -1',
      'EXIT',
      'ENDWAVE',
      'WAVE',
      'ADDRSTREAM peer=2 0x20000000 0x20000080 0x20000100 0x20000180',
      'LOOP 4 128',
      'LD 0x30000000 4 sc0',
      'ENDLOOP',
      'WAITCNT 0 -1',
      'EXIT',
      'ENDWAVE',
      'ENDWG',
      '',
    ].join('\n'),
    if_atomic: [
      '# P2 Infinity-Fabric System-Scope Atomic Contention & Capability Demo Trace',
      'WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine',
      'WAVE',
      'ATOMIC 0x10000000 1 sc1 op=add dtype=i32 scope=system peer=1',
      'ATOMIC 0x10000000 1 sc1 op=add dtype=f32 scope=system peer=1',
      'ATOMIC 0x10000080 1 sc1 op=min dtype=f32 scope=system peer=2',
      'WAITCNT 0 -1',
      'EXIT',
      'ENDWAVE',
      'WAVE',
      'ATOMIC 0x10000000 1 sc1 op=add dtype=i32 scope=system peer=1',
      'ATOMIC 0x10000000 1 sc1 op=cas dtype=i64 scope=system peer=1',
      'WAITCNT 0 -1',
      'EXIT',
      'ENDWAVE',
      'ENDWG',
      '',
    ].join('\n'),
    sdma_signal: [
      '# P3-A Async SDMA Remote Put + Signal Wait/Wake Synchronization Demo Trace',
      'WG gpu=0 xcd=0 vgprs=48 lds=0 granularity=fine',
      'WAVE',
      'SDMA 0x10000000 0x30000000 65536 peer=1 signal=0x20000000:1',
      'ALU',
      'ALU',
      'LABEL spin',
      'CBR spin wait=0x20000000 until=1 op=ge',
      'ALU',
      'SDMA_QUIET',
      'EXIT',
      'ENDWAVE',
      'ENDWG',
      '',
    ].join('\n'),
  };

  app.post('/api/layers/l1', async (req, res) => {
    const body = req.body ?? {};
    const mode = sanitizeMode(body.mode, 'cycle');
    const arch = ALLOWED_L1_ARCHS.has(String(body.arch)) ? String(body.arch) : 'mi300x-hf';
    const workload = ALLOWED_L1_WORKLOADS.has(String(body.workload)) ? String(body.workload) : 'moe-decode';
    const trace = sanitizeSafeText(body.trace, 256);
    const tracePreset = ['peer_remote', 'if_atomic', 'sdma_signal'].includes(String(body.trace_preset))
      ? String(body.trace_preset)
      : 'none';
    const backend = 'cpu';
    const threads = sanitizeInt(body.threads, 1, 128, Math.max(1, Math.min(8, os.cpus().length || 4)));
    const calFile = sanitizeSafeText(body.cal_file, 256);
    const noCal = Boolean(body.no_cal);
    const compareModes = Boolean(body.compare_modes);
    const fabricTopoEnabled =
      body.fabric_topology_enabled !== undefined
        ? Boolean(body.fabric_topology_enabled)
        : arch.endsWith('-8g') || tracePreset !== 'none';
    const fabricTopoArch = ALLOWED_GPUS.has(String(body.fabric_topology_arch))
      ? String(body.fabric_topology_arch)
      : 'mi355x';
    const fabricTopoGpus = sanitizeInt(body.fabric_topology_gpus, 2, 64, 8);
    const fabricDcqcn = Boolean(body.fabric_dcqcn);
    const fabricPfc = Boolean(body.fabric_pfc);
    const atomicIfExec = sanitizeInt(body.atomic_if_exec, 0, 2000, 0);
    const coarseGranularity = Boolean(body.coarse_granularity);
    const sdmaDoorbell = sanitizeInt(body.sdma_doorbell, 0, 10000, 0);
    const runHtrMemio = Boolean(body.run_htr_memio);
    const backendSerial = Boolean(body.backend_serial);
    const steadyEarlyStop = Boolean(body.steady_early_stop);
    const rawXcdScale = Number(body.adaptive_xcd_scale);
    const adaptiveXcdScale: 1 | 2 | 4 | 8 =
      rawXcdScale === 2 || rawXcdScale === 4 || rawXcdScale === 8 ? rawXcdScale : 1;
    const fastWindowMult = sanitizeFloat(body.fast_window_mult, 1.0, 2.0, 1.0);
    const isAsync = req.query.async === '1' || body.async === true;

    const executeL1 = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const { runId, absDir, relDir } = await createRunArtifactDir('l1');
      if (backend === 'cpu') {
        ctx.onProgress?.({ stage: 'Preparing heterosim_cpu binary' });
        await ensureHeterosimCpu();
      }

      let effectiveTraceAbs = '';
      let generatedTraceRelPath = '';
      if (trace) {
        const safeTrace = resolveSafeArtifactPath(trace);
        if (!safeTrace) throw new Error('Invalid trace path outside workspace.');
        effectiveTraceAbs = safeTrace;
      } else if (tracePreset !== 'none' && L1_TRACE_PRESETS[tracePreset]) {
        effectiveTraceAbs = path.join(absDir, `preset_${tracePreset}.htr`);
        await fs.writeFile(effectiveTraceAbs, L1_TRACE_PRESETS[tracePreset], 'utf-8');
        generatedTraceRelPath = path.relative(REPO_ROOT, effectiveTraceAbs).split(path.sep).join('/');
      }

      const outJson = path.join(absDir, 'l1_metrics.json');
      const outMd = path.join(absDir, 'l1_report.md');
      const memioJson = path.join(absDir, 'htr_memio.json');
      const routesJson = path.join(absDir, 'fabric_routes.json');
      const args = [
        '-m',
        'modules.microarch.python.cli',
        '--mode',
        mode,
        '--arch',
        arch,
        '--backend',
        backend,
        '--threads',
        String(threads),
        '--out',
        outJson,
        '--report-md',
        outMd,
        '--analyze',
      ];
      if (effectiveTraceAbs) {
        args.push('--trace', effectiveTraceAbs);
      } else {
        args.push('--workload', workload);
      }
      if (calFile) {
        const safeCal = resolveSafeArtifactPath(calFile);
        if (safeCal) args.push('--cal-file', safeCal);
      }
      if (noCal) args.push('--no-cal');
      if (compareModes) args.push('--compare-modes');
      if (fabricTopoEnabled) {
        args.push(
          '--fabric-topology-arch',
          fabricTopoArch,
          '--fabric-topology-gpus',
          String(fabricTopoGpus),
          '--fabric-gpus-per-node',
          String(Math.min(8, fabricTopoGpus))
        );
      }
      if (runHtrMemio && effectiveTraceAbs) {
        args.push('--htr-memio-out', memioJson);
      }

      const extraFlags: string[] = [];
      if (fabricTopoEnabled) {
        if (fabricDcqcn) extraFlags.push('--fabric-dcqcn', '1');
        if (fabricPfc) extraFlags.push('--fabric-pfc', '1');
      }
      if (atomicIfExec > 0) extraFlags.push('--atomic-if-exec', String(atomicIfExec));
      if (coarseGranularity) extraFlags.push('--coarse-granularity', '1');
      if (sdmaDoorbell > 0) extraFlags.push('--sdma-doorbell', String(sdmaDoorbell));
      if (backendSerial) extraFlags.push('--backend-serial');
      if (steadyEarlyStop) extraFlags.push('--steady-early-stop');
      if (adaptiveXcdScale !== 1) extraFlags.push('--adaptive-xcd-scale', String(adaptiveXcdScale));
      if (fastWindowMult > 1.0) extraFlags.push('--fast-window', String(Number(fastWindowMult.toFixed(3))));
      if (extraFlags.length > 0) {
        args.push('--extra', ...extraFlags);
      }

      ctx.onProgress?.({
        stage: `Running L1 Microarch (${mode} · ${arch} · ${effectiveTraceAbs ? path.basename(effectiveTraceAbs) : workload})`,
      });
      await runPythonStreamed(args, {
        timeoutMs: 300_000,
        signal: ctx.signal,
        onProgress: ctx.onProgress,
      });

      const metrics = JSON.parse(await fs.readFile(outJson, 'utf-8'));
      const analysisPath = path.join(absDir, 'l1_metrics_analysis.json');
      const analysisPayload = await fs
        .readFile(analysisPath, 'utf-8')
        .then((s) => JSON.parse(s))
        .catch(() => ({}));
      const htrMemio =
        runHtrMemio && effectiveTraceAbs
          ? await fs
              .readFile(memioJson, 'utf-8')
              .then((s) => JSON.parse(s))
              .catch(() => null)
          : null;
      const md = await fs.readFile(outMd, 'utf-8').catch(() => '');
      const artifacts = await collectArtifacts([
        { absPath: outJson, layer: 'l1', description: 'L1 MicroarchMetrics JSON (cycles, stalls, caches, fabric telemetry)' },
        { absPath: analysisPath, layer: 'l1', description: 'L1 bottleneck analysis & optional cycle-vs-fast comparison JSON' },
        ...(generatedTraceRelPath
          ? [{ absPath: effectiveTraceAbs, layer: 'l1' as const, description: `Generated .htr demo trace (${tracePreset})` }]
          : []),
        ...(fabricTopoEnabled
          ? [{ absPath: routesJson, layer: 'l1' as const, description: 'SystemTopology fabric_routes.json consumed by heterosim_cpu' }]
          : []),
        ...(htrMemio
          ? [{ absPath: memioJson, layer: 'l1' as const, description: 'HTR-to-MemIO coherence, IF atomic capability & fabric bridge JSON' }]
          : []),
        { absPath: outMd, layer: 'l1', description: 'L1 Markdown report' },
      ]);

      return {
        run_id: runId,
        artifact_dir: relDir,
        artifacts,
        cli_command: ['python3', ...args].join(' '),
        metrics,
        analysis: analysisPayload.analysis ?? null,
        mode_comparison: analysisPayload.mode_comparison ?? null,
        htr_memio: htrMemio,
        generated_trace_rel_path: generatedTraceRelPath || undefined,
        markdown: md,
      };
    };

    if (isAsync) {
      const job = startBackgroundJob('l1', 'L1 Microarch run failed', executeL1);
      res.status(202).json(serializeJob(job));
      return;
    }
    try {
      const result = await executeL1({ signal: new AbortController().signal });
      res.json(result);
    } catch (err) {
      const formatted = formatPythonError(err, 'L1 Microarch run failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/layers/l2', async (req, res) => {
    const body = req.body ?? {};
    const subEngine = body.sub_engine === 'io_collective' ? 'io_collective' : 'operators';
    const isAsync = req.query.async === '1' || body.async === true;

    const executeL2 = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      if (subEngine === 'io_collective') {
        const { runId, absDir, relDir } = await createRunArtifactDir('l2io');
        const ioArch = ALLOWED_GPUS.has(String(body.io_arch)) ? String(body.io_arch) : 'mi355x';
        const ioGpus = sanitizeInt(body.io_gpus, 1, 256, 8);
        const ioNodes = sanitizeInt(body.io_nodes, 0, 64, 0);
        const ioGpn = sanitizeInt(body.io_gpus_per_node, 1, 8, 8);
        const ioCollective = ALLOWED_COLLECTIVES.has(String(body.io_collective))
          ? String(body.io_collective)
          : 'allreduce';
        const ioBytes = sanitizeSafeText(body.io_bytes, 32) || '16M';
        const ioAlgo = sanitizeId(body.io_algo, 'auto');
        const ioProtocol = ['auto', 'xgmi', 'rdma', 'hybrid'].includes(String(body.io_protocol))
          ? String(body.io_protocol)
          : 'auto';
        const ioFidelity = body.io_fidelity === 'packet' ? 'packet' : 'flow';
        const ioBackend = ['python', 'cpp', 'auto'].includes(String(body.io_backend))
          ? String(body.io_backend)
          : 'python';
        const ioComputeUs = sanitizeFloat(body.io_compute_us, 0, 1_000_000, 0);
        const ioAutotune = Boolean(body.io_autotune);
        const ioObjective = ['latency', 'throughput', 'tail', 'energy', 'balanced'].includes(String(body.io_objective))
          ? String(body.io_objective)
          : 'latency';

        if (ioBackend === 'cpp') {
          ctx.onProgress?.({ stage: 'Preparing heterosim_cpu for L2-IO C++ packet engine' });
          await ensureHeterosimCpu();
        }
        const args = [
          '-m',
          'modules.kernel_isa.io_cli',
          '--arch',
          ioArch,
          '--gpus',
          String(ioGpus),
          '--gpus-per-node',
          String(ioGpn),
          '--collective',
          ioCollective,
          '--bytes',
          ioBytes,
          '--algo',
          ioAlgo,
          '--protocol',
          ioProtocol,
          '--fidelity',
          ioFidelity,
          '--backend',
          ioBackend,
          '--compute-us',
          String(ioComputeUs),
          '--out-dir',
          absDir,
        ];
        if (ioNodes > 0) args.push('--nodes', String(ioNodes));
        if (ioAutotune) args.push('--autotune', '--objective', ioObjective);

        ctx.onProgress?.({ stage: `Evaluating L2-IO ${ioCollective} (${ioFidelity} · ${ioGpus}x ${ioArch})` });
        await runPythonStreamed(args, {
          timeoutMs: 180_000,
          signal: ctx.signal,
          onProgress: ctx.onProgress,
        });
        const ioJsonPath = path.join(absDir, 'io_report.json');
        const ioMdPath = path.join(absDir, 'io_report.md');
        const ioReport = JSON.parse(await fs.readFile(ioJsonPath, 'utf-8'));
        const md = await fs.readFile(ioMdPath, 'utf-8').catch(() => '');
        const artifacts = await collectArtifacts([
          { absPath: ioJsonPath, layer: 'l2', description: 'L2-IO / L1-MemIO collective & fabric evaluation JSON' },
          { absPath: ioMdPath, layer: 'l2', description: 'L2-IO Markdown analysis report' },
        ]);
        return {
          sub_engine: 'io_collective',
          run_id: runId,
          artifact_dir: relDir,
          artifacts,
          cli_command: ['python3', ...args].join(' '),
          io_report: ioReport,
          markdown: md,
        };
      }

      // Operator suite
      const { runId, absDir, relDir } = await createRunArtifactDir('l2');
      const mode = sanitizeMode(body.mode, 'fast');
      const microarchMode = sanitizeMode(body.microarch_mode, 'fast');
      const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
      const suite = body.suite === 'extended' ? 'extended' : 'default';
      const operatorBackend = ALLOWED_L2_BACKENDS.has(String(body.operator_backend))
        ? String(body.operator_backend)
        : 'auto';
      const manifestPath = sanitizeSafeText(body.manifest_path, 256);
      const backend = 'cpu';
      const threads = sanitizeInt(body.threads, 0, 128, 0);
      const workers = sanitizeInt(body.workers, 0, 64, 0);
      const calFile = sanitizeSafeText(body.cal_file, 256);
      const noCal = Boolean(body.no_cal);
      const cacheJsonOverride = sanitizeSafeText(body.cache_json, 256);
      const compareModes = Boolean(body.compare_modes);

      const needsCpuBin = mode === 'cycle' || compareModes;
      if (needsCpuBin) {
        ctx.onProgress?.({ stage: 'Preparing heterosim_cpu binary' });
        await ensureHeterosimCpu();
      }
      const effectiveCacheJson = cacheJsonOverride
        ? resolveSafeArtifactPath(cacheJsonOverride) ?? WEB_ORACLE_CACHE_JSON
        : WEB_ORACLE_CACHE_JSON;

      const outJson = path.join(absDir, 'l2_kernel_report.json');
      const outMd = path.join(absDir, 'l2_report.md');
      const args = [
        '-m',
        'modules.kernel_isa.cli',
        '--mode',
        mode,
        '--microarch-mode',
        microarchMode,
        '--gpu',
        gpu,
        '--suite',
        suite,
        '--backend',
        backend,
        '--out',
        outJson,
        '--report-md',
        outMd,
        '--analyze',
      ];
      if (operatorBackend && operatorBackend !== 'auto') {
        args.push('--operator-backend', operatorBackend);
      }
      if (manifestPath) {
        const safeMan = resolveSafeArtifactPath(manifestPath);
        if (safeMan) args.push('--manifest', safeMan);
      }
      if (threads > 0) args.push('--threads', String(threads));
      if (workers > 0) args.push('--workers', String(workers));
      if (calFile) {
        const safeCal = resolveSafeArtifactPath(calFile);
        if (safeCal) args.push('--cal-file', safeCal);
      }
      if (noCal) args.push('--no-cal');
      if (needsCpuBin || cacheJsonOverride) args.push('--cache-json', effectiveCacheJson);
      if (compareModes) args.push('--compare-modes');

      ctx.onProgress?.({ stage: `Evaluating L2 Kernel ISA (${mode} · ${gpu} · ${suite} suite)` });
      await runPythonStreamed(args, {
        timeoutMs: needsCpuBin ? 900_000 : 180_000,
        signal: ctx.signal,
        onProgress: ctx.onProgress,
      });

      const report = JSON.parse(await fs.readFile(outJson, 'utf-8'));
      const analysisPath = path.join(absDir, 'l2_kernel_report_analysis.json');
      const analysisPayload = await fs
        .readFile(analysisPath, 'utf-8')
        .then((s) => JSON.parse(s))
        .catch(() => ({}));
      const md = await fs.readFile(outMd, 'utf-8').catch(() => '');
      const artifacts = await collectArtifacts([
        { absPath: outJson, layer: 'l2', description: 'L2 KernelCostReport JSON (per-operator latency, .co mapping, cycles)' },
        { absPath: analysisPath, layer: 'l2', description: 'L2 operator breakdown & mode comparison JSON' },
        { absPath: outMd, layer: 'l2', description: 'L2 Markdown analysis report' },
        ...(needsCpuBin
          ? [{ absPath: effectiveCacheJson, layer: 'l2' as const, description: 'Persistent .co oracle cache JSON' }]
          : []),
      ]);

      return {
        sub_engine: 'operators',
        run_id: runId,
        artifact_dir: relDir,
        artifacts,
        cli_command: ['python3', ...args].join(' '),
        report,
        analysis: analysisPayload.analysis ?? null,
        mode_comparison: analysisPayload.mode_comparison ?? null,
        markdown: md,
      };
    };

    if (isAsync) {
      const job = startBackgroundJob('l2', 'L2 Kernel ISA run failed', executeL2);
      res.status(202).json(serializeJob(job));
      return;
    }
    try {
      const result = await executeL2({ signal: new AbortController().signal });
      res.json(result);
    } catch (err) {
      const formatted = formatPythonError(err, 'L2 Kernel ISA run failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.get('/api/cfg/kernels', async (_req, res) => {
    try {
      const builtinCoDir = path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'real_aiter_co');
      type CfgKernelRow = {
        filename: string;
        catalog_id: string;
        catalog_label: string;
        is_builtin: boolean;
        arch: string;
        role: string;
        source: string;
        symbol: string;
        kernels: string[];
        size_bytes: number;
        is_comm: boolean;
        has_mori_dispatch: boolean;
        has_mori_combine: boolean;
      };
      const items: CfgKernelRow[] = [];
      const catalogsMeta: Array<{
        catalog_id: string;
        image_ref: string;
        gfx_arch: string;
        co_count: number;
        has_mori_dispatch: boolean;
        has_mori_combine: boolean;
        mori_co_files: string[];
        mori_ep_variant: string;
      }> = [];

      const commRoleSet = new Set([
        'mori_comm',
        'comm_allreduce',
        'allreduce_rmsnorm',
        'allreduce_rmsnorm_qnt',
        'rccl_comm',
        'rocshmem_comm',
      ]);

      await fs.mkdir(IMAGE_CATALOGS_ROOT, { recursive: true });
      const dirEntries = await fs.readdir(IMAGE_CATALOGS_ROOT, { withFileTypes: true }).catch(() => []);
      for (const ent of dirEntries) {
        if (!ent.isDirectory() || !SAFE_CATALOG_ID_RE.test(ent.name)) continue;
        const catDir = path.join(IMAGE_CATALOGS_ROOT, ent.name);
        const coDir = path.join(catDir, 'co');
        const coDiskFiles = (await fs.readdir(coDir).catch(() => [] as string[]))
          .filter((f) => /\.(co|hsaco)$/i.test(f))
          .sort();
        if (coDiskFiles.length === 0) continue;

        let imageRef = ent.name;
        let gfxArch = '';
        let moriEpVariant = '';
        try {
          const ic = JSON.parse(await fs.readFile(path.join(catDir, 'image_catalog.json'), 'utf-8')) as Record<string, unknown>;
          if (typeof ic.image_ref === 'string' && ic.image_ref) imageRef = ic.image_ref;
          if (typeof ic.gfx_arch === 'string') gfxArch = ic.gfx_arch;
          const ci = ic.comm_inventory as { components?: Array<Record<string, unknown>> } | undefined;
          const moriComp = ci?.components?.find((c) => String(c.component || '').toLowerCase().includes('mori-ep'));
          if (moriComp && typeof moriComp.ep_variant === 'string') {
            moriEpVariant = moriComp.ep_variant;
          }
        } catch {
          // ignore
        }

        // Index kernel_store.json entries by rel_path / filename so we get role, symbols & inner kernels
        const metaByFile = new Map<
          string,
          {
            role: string;
            arch: string;
            source: string;
            symbol: string;
            kernels: string[];
            size_bytes: number;
          }
        >();
        try {
          const ks = JSON.parse(await fs.readFile(path.join(catDir, 'kernel_store.json'), 'utf-8')) as {
            entries?: Array<Record<string, unknown>>;
          };
          for (const e of Array.isArray(ks.entries) ? ks.entries : []) {
            if (!e.has_binary) continue;
            const rel = typeof e.rel_path === 'string' ? path.basename(e.rel_path) : '';
            const fn = rel || (typeof e.filename === 'string' ? path.basename(e.filename) : '');
            if (!fn) continue;
            const extra = (e.extra && typeof e.extra === 'object' ? e.extra : {}) as Record<string, unknown>;
            const innerKernels = Array.isArray(extra.kernels)
              ? extra.kernels.map(String).filter(Boolean)
              : [];
            const sym = typeof e.symbol === 'string' ? e.symbol : '';
            const prev = metaByFile.get(fn);
            const role = typeof e.role === 'string' ? e.role : 'other';
            const mergedKernels = Array.from(
              new Set([...(prev?.kernels ?? []), ...(sym ? [sym] : []), ...innerKernels])
            ).slice(0, 48);
            const preferNewRole = !prev || (prev.role === 'other' && role !== 'other') || commRoleSet.has(role);
            metaByFile.set(fn, {
              role: preferNewRole ? role : prev.role,
              arch: (typeof e.arch === 'string' && e.arch) || prev?.arch || gfxArch || 'shared',
              source: (typeof e.source === 'string' && e.source) || prev?.source || 'image_catalog',
              symbol: (preferNewRole && sym) || prev?.symbol || sym,
              kernels: mergedKernels,
              size_bytes: Number(e.size_bytes || prev?.size_bytes || 0),
            });
          }
        } catch {
          // ignore missing/corrupt kernel_store.json; disk scan still works
        }

        let catHasMoriDispatch = false;
        let catHasMoriCombine = false;
        const catMoriCos: string[] = [];

        for (const fn of coDiskFiles) {
          const m = metaByFile.get(fn);
          let sz = m?.size_bytes || 0;
          if (!sz) {
            const st = await fs.stat(path.join(coDir, fn)).catch(() => null);
            sz = st?.size ?? 0;
          }
          const role = m?.role || 'other';
          const kernels = m?.kernels || [];
          const sym = m?.symbol || kernels[0] || '';
          const haystack = `${fn} ${role} ${sym} ${kernels.join(' ')}`.toLowerCase();
          const isMori = role === 'mori_comm' || haystack.includes('mori');
          const hasMoriDisp = isMori && haystack.includes('dispatch');
          const hasMoriComb = isMori && haystack.includes('combine');
          const isComm =
            commRoleSet.has(role) ||
            isMori ||
            haystack.includes('allreduce') ||
            haystack.includes('all_reduce') ||
            haystack.includes('cross_device') ||
            haystack.includes('shmem') ||
            haystack.includes('rccl');
          if (isMori) catMoriCos.push(fn);
          if (hasMoriDisp) catHasMoriDispatch = true;
          if (hasMoriComb) catHasMoriCombine = true;

          items.push({
            filename: fn,
            catalog_id: ent.name,
            catalog_label: imageRef,
            is_builtin: false,
            arch: m?.arch || (fn.includes('gfx950') ? 'gfx950' : fn.includes('gfx942') ? 'gfx942' : gfxArch || 'shared'),
            role,
            source: m?.source || 'image_catalog',
            symbol: sym,
            kernels,
            size_bytes: sz,
            is_comm: isComm,
            has_mori_dispatch: hasMoriDisp,
            has_mori_combine: hasMoriComb,
          });
        }

        catalogsMeta.push({
          catalog_id: ent.name,
          image_ref: imageRef,
          gfx_arch: gfxArch,
          co_count: coDiskFiles.length,
          has_mori_dispatch: catHasMoriDispatch,
          has_mori_combine: catHasMoriCombine,
          mori_co_files: catMoriCos,
          mori_ep_variant: moriEpVariant,
        });
      }

      const builtinFiles = (await fs.readdir(builtinCoDir).catch(() => [] as string[]))
        .filter((f) => /\.(co|hsaco)$/i.test(f))
        .sort();
      for (const fn of builtinFiles) {
        const low = fn.toLowerCase();
        const st = await fs.stat(path.join(builtinCoDir, fn)).catch(() => null);
        items.push({
          filename: fn,
          catalog_id: 'builtin',
          catalog_label: 'Built-in AITER .co Library',
          is_builtin: true,
          arch: low.includes('gfx950') ? 'gfx950' : low.includes('gfx942') ? 'gfx942' : 'shared',
          role: low.includes('allreduce') ? 'comm_allreduce' : low.includes('mla') ? 'mla_decode' : low.includes('fmoe') ? 'fmoe_fp8' : low.includes('fmha') ? 'fmha_prefill' : 'compute',
          source: 'builtin_aiter_co',
          symbol: '',
          kernels: [],
          size_bytes: st?.size ?? 0,
          is_comm: low.includes('allreduce') || low.includes('mori'),
          has_mori_dispatch: false,
          has_mori_combine: false,
        });
      }

      res.setHeader('Cache-Control', 'no-store');
      res.json({
        items,
        catalogs: catalogsMeta,
        uploaded_co_count: items.filter((i) => !i.is_builtin).length,
        builtin_co_count: builtinFiles.length,
      });
    } catch (err) {
      res.status(500).json({
        error: 'Failed to list CFG .co kernels',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  app.post('/api/layers/cfg', async (req, res) => {
    const body = req.body ?? {};
    const rawCoFile = String(body.co_file ?? '').trim();
    const coBase = path.basename(rawCoFile);
    if (!coBase || !/\.(co|hsaco)$/i.test(coBase) || !/^[a-zA-Z0-9._-]+$/.test(coBase)) {
      res.status(400).json({ error: 'Invalid or missing .co kernel filename.' });
      return;
    }
    const builtinCoDir = path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'real_aiter_co');
    let coArgForCli = coBase;
    let coAbsPath = path.join(builtinCoDir, coBase);
    let resolvedCatalogDir = '';
    const rawCatalogId = typeof body.catalog_id === 'string' ? body.catalog_id.trim() : '';
    const catRef = rawCatalogId && rawCatalogId !== 'builtin' ? resolveSafeImageCatalogDir(rawCatalogId) : null;
    if (catRef) {
      const catCoDir = path.resolve(catRef.absDir, 'co');
      const cand = path.resolve(catCoDir, coBase);
      if (cand.startsWith(catCoDir + path.sep)) {
        const existsInCat = await fs
          .access(cand)
          .then(() => true)
          .catch(() => false);
        if (existsInCat) {
          coAbsPath = cand;
          coArgForCli = cand;
          resolvedCatalogDir = catRef.absDir;
        }
      }
    }
    // Fallback: if not found in built-in dir (and no catalog_id matched), search uploaded Image Catalogs
    const existsCurrently = await fs
      .access(coAbsPath)
      .then(() => true)
      .catch(() => false);
    if (!existsCurrently) {
      const catEntries = await fs.readdir(IMAGE_CATALOGS_ROOT, { withFileTypes: true }).catch(() => []);
      for (const ent of catEntries) {
        if (!ent.isDirectory() || !SAFE_CATALOG_ID_RE.test(ent.name)) continue;
        const catDir = path.resolve(IMAGE_CATALOGS_ROOT, ent.name);
        const catCoDir = path.resolve(catDir, 'co');
        const cand = path.resolve(catCoDir, coBase);
        if (cand.startsWith(catCoDir + path.sep)) {
          const hit = await fs
            .access(cand)
            .then(() => true)
            .catch(() => false);
          if (hit) {
            coAbsPath = cand;
            coArgForCli = cand;
            resolvedCatalogDir = catDir;
            break;
          }
        }
      }
    }
    try {
      await fs.access(coAbsPath);
    } catch {
      res.status(404).json({ error: `AMDGPU code object not found: ${coBase}` });
      return;
    }

    const loopIters = sanitizeInt(body.loop_iters, 1, 64, 8);
    const branchProb = sanitizeFloat(body.branch_prob, 0, 1, 0.25);
    const primaryLoopOnly = Boolean(body.primary_loop_only);
    const runL1Sim = Boolean(body.run_l1_sim);
    const allowedCfgArchs = new Set(['mi300x', 'mi325x', 'mi350x', 'mi355x', 'mi300x-hf', 'mi355x-hf']);
    const arch = allowedCfgArchs.has(String(body.arch)) ? String(body.arch) : 'mi300x';
    const fidelity: LayerMode = body.fidelity === 'fast' ? 'fast' : 'cycle';
    const defaultCtas = fidelity === 'cycle' ? 4 : 16;
    const ctas = sanitizeInt(body.ctas, 1, 64, defaultCtas);
    const wavesPerCta = sanitizeInt(body.waves_per_cta, 1, 16, 4);
    const threads = sanitizeInt(body.threads, 1, 8, 2);
    const rawKernelFilter = typeof body.kernel_filter === 'string' ? body.kernel_filter.trim() : '';
    const kernelFilter =
      rawKernelFilter &&
      rawKernelFilter.length <= 240 &&
      /^[a-zA-Z0-9_.:<>()\[\] ,*&~$/+@?-]+$/.test(rawKernelFilter)
        ? rawKernelFilter
        : '';

    try {
      if (runL1Sim) {
        await ensureHeterosimCpu();
      }
      const { runId, absDir, relDir } = await createRunArtifactDir('l2_cfg');
      const args = [
        '-W',
        'ignore::RuntimeWarning',
        '-m',
        'modules.kernel_isa.src.cfg_inspector',
        '--co',
        coArgForCli,
        '--loop-iters',
        String(loopIters),
        '--branch-prob',
        String(branchProb),
        '--arch',
        arch,
        '--fidelity',
        fidelity,
        '--ctas',
        String(ctas),
        '--waves-per-cta',
        String(wavesPerCta),
        '--threads',
        String(threads),
        '--out-dir',
        absDir,
        '--json',
      ];
      if (primaryLoopOnly) args.push('--primary-loop-only');
      if (runL1Sim) args.push('--run-l1-sim');
      if (kernelFilter) args.push('--kernel-filter', kernelFilter);

      await runPythonStreamed(args, {
        timeoutMs: runL1Sim ? 180_000 : 45_000,
        extraEnv: resolvedCatalogDir ? { HSIM_IMAGE_CATALOG_DIR: resolvedCatalogDir } : undefined,
      });

      const cfgJsonPath = path.join(absDir, 'cfg_graph.json');
      const htrPath = path.join(absDir, 'cfg_trace.htr');
      const cfg = JSON.parse(await fs.readFile(cfgJsonPath, 'utf-8'));
      const artifacts = await collectArtifacts([
        { absPath: cfgJsonPath, layer: 'l2', description: 'L2 Basic-Block CFG graph & L1 overlay JSON' },
        { absPath: htrPath, layer: 'l2', description: 'Emitted compact CFG .htr trace for L1 heterosim_cpu' },
      ]);

      res.json({
        run_id: runId,
        artifact_dir: relDir,
        artifacts,
        cli_command: ['python3', ...args.filter((a) => a !== '-W' && a !== 'ignore::RuntimeWarning')].join(' '),
        cfg,
      });
    } catch (err) {
      const formatted = formatPythonError(err, 'L2/L1 CFG extraction failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/layers/l3', async (req, res) => {
    const body = req.body ?? {};
    const inputSource = body.input_source === 'custom' ? 'custom' : 'public';
    const mode = sanitizeMode(body.mode, 'cycle');
    const profile = sanitizeId(body.profile, 'inferencex_dsr1_mi300x_sglang_v0519');
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
    const parallel = sanitizeParallel(body.parallel, 'ep8');
    const precision = ALLOWED_PRECISIONS.has(String(body.precision)) ? String(body.precision) : '';
    const kvDtype = ALLOWED_KV_DTYPES.has(String(body.kv_dtype)) ? String(body.kv_dtype) : '';
    const launchCmd = sanitizeSafeText(body.launch_cmd, 1500);
    const fromDocker = sanitizeSafeText(body.from_docker, 256);
    const fromRootfs = sanitizeSafeText(body.from_rootfs, 256);
    const rocprofv3Csv = sanitizeSafeText(body.rocprofv3_csv, 256);
    const sglangSrc = sanitizeSafeText(body.sglang_src, 512);
    const enablePytorchDryrun = Boolean(body.enable_pytorch_dryrun);
    const manifestPath = sanitizeSafeText(body.manifest_path, 256);
    const compareModes = Boolean(body.compare_modes);
    const customProfileOverrides =
      body.custom_profile && typeof body.custom_profile === 'object'
        ? (body.custom_profile as Partial<CustomProfileOverrides>)
        : undefined;
    const isAsync = req.query.async === '1' || body.async === true;

    const executeL3 = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const { runId, absDir, relDir } = await createRunArtifactDir('l3');
      let effectiveProfile = profile;
      let customProfilePath = '';
      if (inputSource === 'custom') {
        customProfilePath = await writeCustomProfileJson(absDir, customProfileOverrides);
        effectiveProfile = customProfilePath;
      }

      const outJson = path.join(absDir, '01_framework_bundle.json');
      const outMd = path.join(absDir, 'l3_report.md');
      const args = [
        '-m',
        'modules.framework_graph.cli',
        '--mode',
        mode,
        '--profile',
        effectiveProfile,
        '--model',
        model,
        '--gpu',
        gpu,
        '--parallel',
        parallel,
        '--out',
        outJson,
        '--report-md',
        outMd,
        '--analyze',
      ];
      if (precision) args.push('--precision', precision);
      if (kvDtype) args.push('--kv-dtype', kvDtype);
      if (launchCmd) args.push('--launch-cmd', launchCmd);
      if (fromDocker) args.push('--from-docker', fromDocker);
      if (fromRootfs) args.push('--from-rootfs', fromRootfs);
      if (rocprofv3Csv) {
        const safeCsv = resolveSafeArtifactPath(rocprofv3Csv);
        if (safeCsv) args.push('--rocprofv3-csv', safeCsv);
      }
      if (sglangSrc) {
        const safeSglang = resolveSafeArtifactPath(sglangSrc);
        if (safeSglang) args.push('--sglang-src', safeSglang);
      }
      if (enablePytorchDryrun) args.push('--enable-pytorch-dryrun');
      if (manifestPath) {
        const safeMan = resolveSafeArtifactPath(manifestPath);
        if (safeMan) args.push('--manifest', safeMan);
      }
      if (compareModes) args.push('--compare-modes');

      ctx.onProgress?.({ stage: `Building L3 FrameworkBundle (${mode} · ${model} · ${parallel})` });
      await runPythonStreamed(args, {
        timeoutMs: 120_000,
        signal: ctx.signal,
        onProgress: ctx.onProgress,
      });

      const bundle = await extractFrameworkBundlePreview(outJson);
      const analysisPath = path.join(absDir, '01_framework_bundle_analysis.json');
      const analysisPayload = await fs
        .readFile(analysisPath, 'utf-8')
        .then((s) => JSON.parse(s))
        .catch(() => ({}));
      const md = await fs.readFile(outMd, 'utf-8').catch(() => '');
      const bundleRelPath = path.relative(REPO_ROOT, outJson).split(path.sep).join('/');
      const artifacts = await collectArtifacts([
        ...(customProfilePath
          ? [{ absPath: customProfilePath, layer: 'l3' as const, description: 'Custom profile overrides JSON' }]
          : []),
        { absPath: outJson, layer: 'l3', description: 'L3 FrameworkBundle JSON (can be passed directly into L4 Standalone)' },
        { absPath: analysisPath, layer: 'l3', description: 'L3 DAG & HBM analysis JSON' },
        { absPath: outMd, layer: 'l3', description: 'L3 Markdown report' },
      ]);

      return {
        run_id: runId,
        artifact_dir: relDir,
        bundle_rel_path: bundleRelPath,
        artifacts,
        cli_command: ['python3', ...args].join(' '),
        bundle,
        analysis: analysisPayload.analysis ?? null,
        mode_comparison: analysisPayload.mode_comparison ?? null,
        markdown: md,
      };
    };

    if (isAsync) {
      const job = startBackgroundJob('l3', 'L3 Framework Graph run failed', executeL3);
      res.status(202).json(serializeJob(job));
      return;
    }
    try {
      const result = await executeL3({ signal: new AbortController().signal });
      res.json(result);
    } catch (err) {
      const formatted = formatPythonError(err, 'L3 Framework Graph run failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/layers/l4', async (req, res) => {
    const body = req.body ?? {};
    const inputSource = body.input_source === 'custom' ? 'custom' : 'public';
    const mode = sanitizeMode(body.mode, 'cycle');
    const oracleMode = sanitizeMode(body.oracle_mode, 'fast');
    const microarchMode = sanitizeMode(body.microarch_mode, 'fast');
    const bundlePathRaw = sanitizeSafeText(body.bundle_path, 256);
    const profile = sanitizeId(body.profile, 'inferencex_dsr1_mi300x_sglang_v0519');
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
    const parallel = sanitizeParallel(body.parallel, 'ep8');
    const workloadMode = body.workload_mode === 'open-loop' ? 'open-loop' : 'closed-loop';
    const concurrencies = sanitizeConcurrencies(body.concurrencies);
    const qps = sanitizeFloat(body.qps, 0.05, 1000, 2.0);
    const isl = sanitizeInt(body.isl, 64, 131072, 8192);
    const osl = sanitizeInt(body.osl, 16, 32768, 1024);
    const numRequests = sanitizeInt(body.num_requests, 0, 100000, 0);
    const mtpK = sanitizeInt(body.mtp_k, 0, 8, 0);
    const mtpAlpha = sanitizeFloat(body.mtp_alpha, 0.0, 1.0, 0.8);
    const prefixHitRate = sanitizeFloat(body.prefix_hit_rate, 0.0, 0.95, 0.0);
    const seed = sanitizeInt(body.seed, 0, 2147483647, 42);
    const compareModes = Boolean(body.compare_modes);
    const customProfileOverrides =
      body.custom_profile && typeof body.custom_profile === 'object'
        ? (body.custom_profile as Partial<CustomProfileOverrides>)
        : undefined;
    const isAsync = req.query.async === '1' || body.async === true;

    const executeL4 = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const { runId, absDir, relDir } = await createRunArtifactDir('l4');
      if (oracleMode === 'cycle') {
        ctx.onProgress?.({ stage: 'Preparing heterosim_cpu for L2 cycle oracle' });
        await ensureHeterosimCpu();
      }

      const outJson = path.join(absDir, '02_serving_report.json');
      const outMd = path.join(absDir, 'l4_report.md');
      const args = [
        '-m',
        'modules.serving.cli',
        '--mode',
        mode,
        '--oracle-mode',
        oracleMode,
        '--microarch-mode',
        microarchMode,
        '--workload-mode',
        workloadMode,
        '--isl',
        String(isl),
        '--osl',
        String(osl),
        '--mtp-k',
        String(mtpK),
        '--mtp-alpha',
        String(mtpAlpha),
        '--prefix-hit-rate',
        String(prefixHitRate),
        '--seed',
        String(seed),
        '--out',
        outJson,
        '--report-md',
        outMd,
        '--analyze',
      ];
      if (workloadMode === 'open-loop') {
        args.push('--qps', String(qps));
      } else {
        args.push('--concurrencies', ...concurrencies.map(String));
      }
      if (numRequests > 0) args.push('--num-requests', String(numRequests));

      let customProfilePath = '';
      if (bundlePathRaw) {
        const safeBundle = resolveSafeArtifactPath(bundlePathRaw);
        if (!safeBundle) throw new Error('Invalid L3 bundle path outside workspace.');
        args.push('--bundle', safeBundle);
      } else {
        let effectiveProfile = profile;
        if (inputSource === 'custom') {
          customProfilePath = await writeCustomProfileJson(absDir, customProfileOverrides);
          effectiveProfile = customProfilePath;
        }
        args.push('--profile', effectiveProfile, '--model', model, '--gpu', gpu, '--parallel', parallel);
      }
      if (compareModes) args.push('--compare-modes');

      ctx.onProgress?.({ stage: `Running L4 Serving (${mode} · oracle=${oracleMode})` });
      await runPythonStreamed(args, {
        timeoutMs: oracleMode === 'cycle' ? 900_000 : 300_000,
        signal: ctx.signal,
        onProgress: ctx.onProgress,
      });

      const report = JSON.parse(await fs.readFile(outJson, 'utf-8'));
      if (inputSource === 'custom') {
        report.reference_comparison = null;
      }
      const analysisPath = path.join(absDir, '02_serving_report_analysis.json');
      const analysisPayload = await fs
        .readFile(analysisPath, 'utf-8')
        .then((s) => JSON.parse(s))
        .catch(() => ({}));
      const md = await fs.readFile(outMd, 'utf-8').catch(() => '');
      const artifacts = await collectArtifacts([
        ...(customProfilePath
          ? [{ absPath: customProfilePath, layer: 'l3' as const, description: 'Custom profile overrides JSON' }]
          : []),
        { absPath: outJson, layer: 'l4', description: 'L4 ServingMetricsReport JSON' },
        { absPath: analysisPath, layer: 'l4', description: 'L4 Serving analysis & optional DES vs Steady-State diff JSON' },
        { absPath: outMd, layer: 'l4', description: 'L4 Markdown report' },
      ]);

      return {
        run_id: runId,
        artifact_dir: relDir,
        artifacts,
        cli_command: ['python3', ...args].join(' '),
        report,
        analysis: analysisPayload.analysis ?? null,
        mode_comparison: analysisPayload.mode_comparison ?? null,
        markdown: md,
      };
    };

    if (isAsync) {
      const job = startBackgroundJob('l4', 'L4 Serving run failed', executeL4);
      res.status(202).json(serializeJob(job));
      return;
    }
    try {
      const result = await executeL4({ signal: new AbortController().signal });
      res.json(result);
    } catch (err) {
      const formatted = formatPythonError(err, 'L4 Serving run failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/compare', async (req, res) => {
    const body = req.body ?? {};
    const profile = sanitizeId(body.profile, 'inferencex_dsr1_mi300x_sglang_v0519');
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
    const parallel = sanitizeParallel(body.parallel, 'ep8');
    const concurrencies = sanitizeConcurrencies(body.concurrencies);
    const isl = sanitizeInt(body.isl, 64, 131072, 8192);
    const osl = sanitizeInt(body.osl, 16, 32768, 1024);
    const mtpK = sanitizeInt(body.mtp_k, 0, 8, 0);
    const mtpAlpha = sanitizeFloat(body.mtp_alpha, 0.0, 1.0, 0.8);
    const prefixHitRate = sanitizeFloat(body.prefix_hit_rate, 0.0, 0.95, 0.0);
    const threads = sanitizeInt(body.threads, 0, 128, 0);
    const workers = sanitizeInt(body.workers, 0, 64, 0);
    const accelTier: SimulationRequest['accel_tier'] =
      body.accel_tier === 'near_lossless' ? 'near_lossless' : 'zero_loss';
    const sglangSrc = sanitizeSafeText(body.sglang_src, 512);
    const persistentCacheEnabled = body.persistent_cache_enabled !== false;
    const modesA = sanitizeModes(body.modes_a, {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'cycle',
    });
    const modesB = sanitizeModes(body.modes_b, {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'fast',
    });
    const labelA =
      typeof body.label_a === 'string' && body.label_a.trim().length > 0
        ? body.label_a.trim().slice(0, 48)
        : 'DES-cycle';
    const labelB =
      typeof body.label_b === 'string' && body.label_b.trim().length > 0
        ? body.label_b.trim().slice(0, 48)
        : 'SteadyState-fast';
    const isAsync = req.query.async === '1' || body.async === true;

    const toModeStr = (m: ModuleModes) =>
      `framework_graph=${m.framework_graph},kernel_isa=${m.kernel_isa},microarch=${m.microarch},serving=${m.serving}`;

    const executeCompare = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-cmp-'));
      try {
        const usesCycleKernel = modesA.kernel_isa === 'cycle' || modesB.kernel_isa === 'cycle';
        if (usesCycleKernel) {
          ctx.onProgress?.({ stage: 'Preparing heterosim_cpu' });
          await ensureHeterosimCpu();
        }
        ctx.onProgress?.({ stage: `Comparing ${labelA} vs ${labelB}` });
        const args = [
          '-m',
          'orchestrator',
          'compare',
          '--profile',
          profile,
          '--model',
          model,
          '--gpu',
          gpu,
          '--parallel',
          parallel,
          '--isl',
          String(isl),
          '--osl',
          String(osl),
          '--mtp-k',
          String(mtpK),
          '--mtp-alpha',
          String(mtpAlpha),
          '--prefix-hit-rate',
          String(prefixHitRate),
          '--threads',
          String(threads),
          '--workers',
          String(workers),
          '--accel-tier',
          accelTier,
          '--concurrencies',
          ...concurrencies.map(String),
          '--modes-a',
          toModeStr(modesA),
          '--modes-b',
          toModeStr(modesB),
          '--label-a',
          labelA,
          '--label-b',
          labelB,
          '--out-dir',
          tmpDir,
        ];
        if (sglangSrc) {
          const safeSglang = resolveSafeArtifactPath(sglangSrc);
          if (safeSglang) args.push('--sglang-src', safeSglang);
        }
        if (usesCycleKernel) {
          args.push('--cache-json', WEB_ORACLE_CACHE_JSON);
        }

        const compareEnv: Record<string, string> = {};
        if (persistentCacheEnabled) {
          const persistCacheDir = path.join(REPO_ROOT, 'runs', '.hsim_persistent_cache');
          await fs.mkdir(persistCacheDir, { recursive: true });
          compareEnv.HSIM_PERSISTENT_CACHE_DIR = persistCacheDir;
        } else {
          compareEnv.HSIM_PERSISTENT_CACHE = '0';
        }

        await runPythonStreamed(args, {
          timeoutMs: usesCycleKernel ? 1_200_000 : 300_000,
          signal: ctx.signal,
          onProgress: ctx.onProgress,
          extraEnv: Object.keys(compareEnv).length > 0 ? compareEnv : undefined,
        });
        const compRaw = await fs.readFile(path.join(tmpDir, 'comparison.json'), 'utf-8');
        const mdRaw = await fs.readFile(path.join(tmpDir, 'comparison.md'), 'utf-8').catch(() => '');
        return {
          ...JSON.parse(compRaw),
          markdown: mdRaw,
        };
      } finally {
        await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
      }
    };

    if (isAsync) {
      const job = startBackgroundJob('compare', 'Comparison failed', executeCompare);
      res.status(202).json(serializeJob(job));
      return;
    }

    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeCompare({ signal: abortCtrl.signal });
      res.json(result);
    } catch (err) {
      if (res.writableEnded || abortCtrl.signal.aborted) return;
      const formatted = formatPythonError(err, 'Comparison failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  // -------------------------------------------------------------------------
  // Zero-GPU Dry-Run Capture Pack & Execution / ISA Pack Endpoints
  // -------------------------------------------------------------------------
  let cachedDockerAvailable: boolean | null = null;
  async function checkDockerAvailable(): Promise<boolean> {
    if (cachedDockerAvailable !== null) return cachedDockerAvailable;
    try {
      await new Promise<void>((resolve, reject) => {
        const proc = spawn('docker', ['--version'], { stdio: 'ignore' });
        proc.on('error', reject);
        proc.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`exit ${code}`))));
      });
      cachedDockerAvailable = true;
    } catch {
      cachedDockerAvailable = false;
    }
    return cachedDockerAvailable;
  }

  let cachedRegistryHints: Record<string, string[]> | null = null;
  async function loadDeepSeekRegistryHints(): Promise<Record<string, string[]>> {
    if (cachedRegistryHints) return cachedRegistryHints;
    try {
      const py = `import json; from modules.framework_graph.src.kernel_registry_probe import DEEPSEEK_REGISTRY_HINTS; print(json.dumps(DEEPSEEK_REGISTRY_HINTS))`;
      const { stdout } = await runPythonStreamed(['-c', py], { timeoutMs: 15_000 });
      cachedRegistryHints = JSON.parse(stdout.trim());
      return cachedRegistryHints ?? {};
    } catch {
      return {};
    }
  }

  async function loadDryRunPackPayload(absPackDir: string, cliCommand?: string) {
    const packPath = path.join(absPackDir, 'dryrun_pack.json');
    const packRaw = await fs.readFile(packPath, 'utf-8');
    const pack = JSON.parse(packRaw);
    const relDir = path.relative(REPO_ROOT, absPackDir).split(path.sep).join('/');
    const readOptJson = async (rel: string) => {
      try {
        return JSON.parse(await fs.readFile(path.join(absPackDir, rel), 'utf-8'));
      } catch {
        return null;
      }
    };
    const deepseekExec = await readOptJson('deepseek_exec_info.json');
    const kernelReg = await readOptJson('sglang_kernels_registry.json');
    const isaPathFull = await readOptJson(path.join('isa_path', 'isa_path.json'));
    if (isaPathFull && !pack.isa_path) {
      pack.isa_path = isaPathFull;
    }
    const md = await fs.readFile(path.join(absPackDir, 'report.md'), 'utf-8').catch(() => '');
    const artifactCandidates: Array<{
      absPath: string;
      layer: 'overall' | 'l3' | 'l2' | 'l1' | 'l4';
      description: string;
    }> = [
      { absPath: packPath, layer: 'overall', description: 'Unified L1~L4 Zero-GPU Dry-Run Pack manifest JSON' },
      { absPath: path.join(absPackDir, 'report.md'), layer: 'overall', description: 'Dry-run pack Markdown report' },
      { absPath: path.join(absPackDir, 'framework_profile.json'), layer: 'l3', description: 'Extracted framework profile JSON' },
      { absPath: path.join(absPackDir, 'execution_graph.json'), layer: 'l3', description: 'L3 execution DAG JSON' },
      { absPath: path.join(absPackDir, 'framework_bundle.json'), layer: 'l3', description: 'L3 FrameworkBundle contract JSON' },
      { absPath: path.join(absPackDir, 'deepseek_exec_info.json'), layer: 'l3', description: 'DeepSeek-R1 SGLang execution & HIP graph probe JSON' },
      { absPath: path.join(absPackDir, 'sglang_kernels_registry.json'), layer: 'l2', description: 'sglang.kernels HIP backend inventory JSON' },
      { absPath: path.join(absPackDir, 'isa_path', 'isa_path.json'), layer: 'l2', description: 'Full execution-path ISA pack JSON' },
    ];
    const artifacts = await collectArtifacts(artifactCandidates);
    const [dockerAvailable, registryHints] = await Promise.all([
      checkDockerAvailable(),
      loadDeepSeekRegistryHints(),
    ]);
    return {
      pack_dir: relDir,
      cli_command: cliCommand,
      docker_available: dockerAvailable,
      pack,
      deepseek_exec_info: deepseekExec,
      sglang_kernels_registry: kernelReg,
      registry_hints: registryHints,
      artifacts,
      markdown: md,
    };
  }

  async function scanDryRunPacks(): Promise<Array<Record<string, unknown>>> {
    const found: Array<Record<string, unknown>> = [];
    const runsRoot = path.join(REPO_ROOT, 'runs');
    async function walk(dir: string, depth: number) {
      if (depth > 3) return;
      let entries: import('fs').Dirent[];
      try {
        entries = await fs.readdir(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        if (!ent.isDirectory()) continue;
        const sub = path.join(dir, ent.name);
        const manifest = path.join(sub, 'dryrun_pack.json');
        try {
          const raw = await fs.readFile(manifest, 'utf-8');
          const p = JSON.parse(raw);
          const t = p.target ?? {};
          const traces = p.l1?.inputs?.traces ?? {};
          found.push({
            rel_dir: path.relative(REPO_ROOT, sub).split(path.sep).join('/'),
            generated_at: String(p.generated_at ?? ''),
            framework: String(t.framework ?? 'sglang'),
            model: String(t.model ?? ''),
            gpu: String(t.gpu ?? ''),
            gpus: Number(t.gpus ?? 8),
            parallel: String(t.parallel ?? ''),
            image: String(t.image ?? ''),
            has_isa_path: Boolean(p.isa_path && !p.isa_path.error),
            has_deepseek_exec: Boolean(p.l3?.deepseek_exec && !p.l3.deepseek_exec.error),
            has_kernel_registry: Boolean(p.l3?.sglang_kernels_registry && !p.l3.sglang_kernels_registry.error),
            htr_count: Object.keys(traces).length,
            elapsed_s: Number(p.elapsed_s ?? 0),
          });
        } catch {
          await walk(sub, depth + 1);
        }
      }
    }
    await walk(runsRoot, 0);
    found.sort((a, b) => String(b.generated_at).localeCompare(String(a.generated_at)));
    return found;
  }

  app.get('/api/dryrun-packs', async (_req, res) => {
    try {
      const [dockerAvailable, packs, registryHints] = await Promise.all([
        checkDockerAvailable(),
        scanDryRunPacks(),
        loadDeepSeekRegistryHints(),
      ]);
      res.json({ docker_available: dockerAvailable, packs, registry_hints: registryHints });
    } catch (err) {
      const formatted = formatPythonError(err, 'Failed to list dry-run packs');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.get('/api/dryrun-pack', async (req, res) => {
    const relDir = sanitizeSafeText(req.query.dir, 256);
    if (!relDir) {
      res.status(400).json({ error: 'Missing dir query parameter.' });
      return;
    }
    const safeDir = resolveSafeArtifactPath(relDir);
    if (!safeDir) {
      res.status(400).json({ error: 'Invalid pack directory outside workspace.' });
      return;
    }
    try {
      const payload = await loadDryRunPackPayload(safeDir);
      res.json(payload);
    } catch (err) {
      const formatted = formatPythonError(err, 'Failed to inspect dry-run pack');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/dryrun-pack/build', async (req, res) => {
    const body = req.body ?? {};
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
    const gpus = sanitizeInt(body.gpus, 1, 256, 8);
    const parallel = sanitizeParallel(body.parallel, 'ep8');
    const framework = body.framework === 'vllm' ? 'vllm' : 'sglang';
    const precision = ALLOWED_PRECISIONS.has(String(body.precision)) ? String(body.precision) : '';
    const kvDtype = ALLOWED_KV_DTYPES.has(String(body.kv_dtype)) ? String(body.kv_dtype) : '';
    const launchCmd = sanitizeSafeText(body.launch_cmd, 1500);
    const image = sanitizeSafeText(body.image, 256);
    const emitHtr = body.emit_htr !== false;
    const htrCtas = sanitizeInt(body.htr_ctas, 1, 256, 8);
    const htrWaves = sanitizeInt(body.htr_waves, 1, 32, 4);
    const htrLoopIters = sanitizeInt(body.htr_loop_iters, 1, 32, 2);
    const isaPath = Boolean(body.isa_path);
    const isAsync = req.query.async === '1' || body.async === true;

    const executeDryRunPack = async (ctx: {
      signal: AbortSignal;
      onProgress?: (patch: Partial<JobProgress>) => void;
    }) => {
      const dockerAvailable = await checkDockerAvailable();
      const useContainer = Boolean(image && dockerAvailable);
      const { absDir } = await createRunArtifactDir('dryrun_pack');
      const args = [
        'tools/dryrun_pack.py',
        '--model',
        model,
        '--gpu',
        gpu,
        '--gpus',
        String(gpus),
        '--parallel',
        parallel,
        '--framework',
        framework,
        '--out-dir',
        absDir,
        '--htr-ctas',
        String(htrCtas),
        '--htr-waves',
        String(htrWaves),
        '--htr-loop-iters',
        String(htrLoopIters),
      ];
      if (useContainer) {
        args.push('--image', image);
      } else {
        args.push('--no-probe', '--no-container-dryrun', '--no-isa-path');
      }
      if (!emitHtr) args.push('--no-emit-htr');
      if (useContainer && !isaPath) args.push('--no-isa-path');
      if (precision && precision !== 'auto') args.push('--precision', precision);
      if (kvDtype && kvDtype !== 'auto') args.push('--kv-dtype', kvDtype);
      if (launchCmd) args.push('--launch-cmd', launchCmd);

      ctx.onProgress?.({
        stage: `Building Zero-GPU Dry-Run Pack (${framework} · ${model} · ${gpu}x${gpus} · ${parallel})`,
      });
      await runPythonStreamed(args, {
        timeoutMs: useContainer ? 900_000 : 120_000,
        signal: ctx.signal,
        onProgress: ctx.onProgress,
      });

      return loadDryRunPackPayload(absDir, ['python3', ...args].join(' '));
    };

    if (isAsync) {
      const job = startBackgroundJob('dryrun_pack', 'Dry-run pack build failed', executeDryRunPack);
      res.status(202).json(serializeJob(job));
      return;
    }
    try {
      const result = await executeDryRunPack({ signal: new AbortController().signal });
      res.json(result);
    } catch (err) {
      const formatted = formatPythonError(err, 'Dry-run pack build failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  // -------------------------------------------------------------------------
  // L2/L1 Operator Cycle Cache Status & Clear Endpoints
  // -------------------------------------------------------------------------

  app.get('/api/cache/oracle', async (_req, res) => {
    const persistCacheDb = path.join(REPO_ROOT, 'runs', '.hsim_persistent_cache', 'hsim_l2_cache.sqlite3');
    let jsonExists = false;
    let entries = 0;
    let sizeBytes = 0;
    let updatedAtMs = 0;
    try {
      const st = await fs.stat(WEB_ORACLE_CACHE_JSON);
      jsonExists = true;
      sizeBytes += st.size;
      updatedAtMs = Math.max(updatedAtMs, st.mtimeMs);
      try {
        const raw = await fs.readFile(WEB_ORACLE_CACHE_JSON, 'utf-8');
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') {
          entries += Object.keys(parsed).length;
        }
      } catch {
        // ignore corrupt json count
      }
    } catch {
      // json cache not present
    }
    let sqliteExists = false;
    try {
      const stDb = await fs.stat(persistCacheDb);
      sqliteExists = true;
      sizeBytes += stDb.size;
      updatedAtMs = Math.max(updatedAtMs, stDb.mtimeMs);
    } catch {
      // sqlite cache not present
    }
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      exists: jsonExists || sqliteExists,
      path: WEB_ORACLE_CACHE_JSON,
      persistent_cache_path: persistCacheDb,
      entries,
      size_bytes: sizeBytes,
      updated_at: updatedAtMs > 0 ? new Date(updatedAtMs).toISOString() : null,
    });
  });

  app.post('/api/cache/oracle/clear', async (_req, res) => {
    let removedEntries = 0;
    try {
      const raw = await fs.readFile(WEB_ORACLE_CACHE_JSON, 'utf-8');
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object') {
        removedEntries = Object.keys(parsed).length;
      }
    } catch {
      removedEntries = 0;
    }
    try {
      await fs.rm(WEB_ORACLE_CACHE_JSON, { force: true });
      // Also clean any orphaned temp cache files written by interrupted runs
      const tmpDir = path.dirname(WEB_ORACLE_CACHE_JSON);
      const baseName = path.basename(WEB_ORACLE_CACHE_JSON);
      const names = await fs.readdir(tmpDir).catch(() => [] as string[]);
      for (const nm of names) {
        if (nm.startsWith(`${baseName}.tmp.`)) {
          await fs.rm(path.join(tmpDir, nm), { force: true }).catch(() => {});
        }
      }
      // Also clear persistent SQLite WAL cache (single-op L1 + 8-GPU lockstep cache)
      const persistCacheDir = path.join(REPO_ROOT, 'runs', '.hsim_persistent_cache');
      await fs.rm(persistCacheDir, { recursive: true, force: true }).catch(() => {});
      res.json({
        cleared: true,
        removed_entries: removedEntries,
        path: WEB_ORACLE_CACHE_JSON,
      });
    } catch (err) {
      res.status(500).json({
        error: 'Failed to clear operator cycle cache',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // -------------------------------------------------------------------------
  // Offline Image Catalog & Decoupled KernelStore Endpoints (Direct Upload/Download)
  // -------------------------------------------------------------------------

  app.get('/api/image-catalogs/download-extractor', async (req, res) => {
    const scriptPath = path.join(REPO_ROOT, 'tools', 'hsim_image_ingest.py');
    try {
      const content = await fs.readFile(scriptPath, 'utf-8');
      res.setHeader('Cache-Control', 'no-store');
      if (String(req.query.format ?? '').toLowerCase() === 'json') {
        const sha256 = createHash('sha256').update(content, 'utf-8').digest('hex');
        res.json({
          filename: 'hsim_image_ingest.py',
          content,
          size_bytes: Buffer.byteLength(content, 'utf-8'),
          lines: content.split(/\r?\n/).length,
          sha256,
        });
        return;
      }
      res.setHeader('Content-Type', 'text/plain; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="hsim_image_ingest.py"');
      res.send(content);
    } catch (err) {
      res.status(404).json({
        error: 'Extractor script hsim_image_ingest.py not found.',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  function summarizeCatalogV2(parsed: Record<string, unknown>): ImageCatalogV2Summary {
    const asObj = (v: unknown): Record<string, unknown> =>
      v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
    const asArr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
    const asNum = (v: unknown): number => {
      const n = Number(v);
      return Number.isFinite(n) ? n : 0;
    };

    const memTopo = asObj(parsed.memory_topology);
    const regions = asArr(memTopo.regions);
    const domainSet = new Set<string>();
    for (const r of regions) {
      const dom = asObj(r).domain;
      if (typeof dom === 'string' && dom.trim()) domainSet.add(dom.trim());
    }
    const hasMemTopo = regions.length > 0 || Object.keys(memTopo).length > 0;

    const comm = asObj(parsed.comm_micro_mechanisms);
    const sdma = asObj(comm.sdma);
    const customAr = asObj(comm.custom_all_reduce);
    const collectives = asObj(comm.collectives);
    const protoThresh = asObj(collectives.protocol_thresholds);
    const hasComm = Object.keys(comm).length > 0;

    const seg = asObj(parsed.stream_event_graph);
    const segStreams = asArr(seg.streams);
    const segNodes = asArr(seg.nodes);
    const segPairs = asArr(seg.concurrent_pairs);
    const segOverlap = asObj(seg.overlap_summary);
    const hasSeg = Object.keys(seg).length > 0;

    const geom = asObj(parsed.kernel_geometry_v2);
    const geomSummary = asObj(geom.summary);
    const geomEntries = asArr(geom.entries);
    const geomCount = asNum(geom.count || geomSummary.total_entries || geomEntries.length);
    const schedModes: Record<string, number> = {};
    const limFactors: Record<string, number> = {};
    let wavesNonzero = 0;
    let agprNonzero = asNum(geomSummary.agpr_nonzero_entries);
    let privNonzero = asNum(geomSummary.private_bytes_nonzero_entries);
    let swizzleCount = asNum(geomSummary.xcd_swizzle_entries);
    if (geomSummary.scheduling_modes && typeof geomSummary.scheduling_modes === 'object') {
      for (const [k, v] of Object.entries(asObj(geomSummary.scheduling_modes))) {
        schedModes[k] = asNum(v);
      }
    }
    if (geomSummary.limiting_factors && typeof geomSummary.limiting_factors === 'object') {
      for (const [k, v] of Object.entries(asObj(geomSummary.limiting_factors))) {
        limFactors[k] = asNum(v);
      }
    }
    if (geomEntries.length > 0) {
      let computedAgpr = 0;
      let computedPriv = 0;
      let computedSwizzle = 0;
      const computeSched = Object.keys(schedModes).length === 0;
      const computeLim = Object.keys(limFactors).length === 0;
      for (const rawEntry of geomEntries) {
        const e = asObj(rawEntry);
        if (asNum(e.theoretical_waves_per_cu ?? e.waves_per_cu ?? e.waves_per_block) > 0) wavesNonzero += 1;
        if (asNum(e.agpr_count) > 0) computedAgpr += 1;
        if (asNum(e.private_bytes) > 0) computedPriv += 1;
        if (e.xcd_swizzle !== undefined && e.xcd_swizzle !== null) computedSwizzle += 1;
        if (computeSched && typeof e.scheduling_mode === 'string' && e.scheduling_mode) {
          schedModes[e.scheduling_mode] = (schedModes[e.scheduling_mode] ?? 0) + 1;
        }
        if (computeLim && typeof e.limiting_factor === 'string' && e.limiting_factor) {
          limFactors[e.limiting_factor] = (limFactors[e.limiting_factor] ?? 0) + 1;
        }
      }
      if (!geomSummary.agpr_nonzero_entries) agprNonzero = computedAgpr;
      if (!geomSummary.private_bytes_nonzero_entries) privNonzero = computedPriv;
      if (!geomSummary.xcd_swizzle_entries) swizzleCount = computedSwizzle;
    }
    const hasGeom = geomCount > 0 || Object.keys(geom).length > 0;

    const mp = asObj(parsed.memory_patterns);
    const mpSummary = asObj(mp.summary);
    const mpEntries = asArr(mp.entries);
    const mpCount = asNum(mp.count || mpSummary.emitted_entries || mpEntries.length);
    let preshuffleCount = asNum(mpSummary.weight_preshuffle_count);
    let xorSwizzleCount = asNum(mpSummary.lds_xor_swizzle_count);
    let gatherOrMoeCount = 0;
    let kvOrMlaCount = 0;
    const byRole = asObj(mpSummary.by_role);
    for (const [role, cnt] of Object.entries(byRole)) {
      const rl = role.toLowerCase();
      if (rl.includes('moe') || rl.includes('fmoe') || rl.includes('gather') || rl.includes('router')) {
        gatherOrMoeCount += asNum(cnt);
      }
      if (rl.includes('kv') || rl.includes('mla') || rl.includes('attn') || rl.includes('attention')) {
        kvOrMlaCount += asNum(cnt);
      }
    }
    if (mpEntries.length > 0) {
      let computedPreshuffle = 0;
      let computedXor = 0;
      let computedGather = 0;
      let computedKv = 0;
      for (const rawEntry of mpEntries) {
        const e = asObj(rawEntry);
        if (e.weight_preshuffle) computedPreshuffle += 1;
        if (e.lds_xor_swizzle) computedXor += 1;
        const rl = String(e.role ?? '').toLowerCase();
        const lp = String(e.global_load_pattern ?? '').toLowerCase();
        if (lp.includes('gather') || rl.includes('moe') || rl.includes('fmoe') || rl.includes('gather')) {
          computedGather += 1;
        }
        if (e.kv_layout != null || rl.includes('kv') || rl.includes('mla') || rl.includes('attn')) {
          computedKv += 1;
        }
      }
      if (!mpSummary.weight_preshuffle_count) preshuffleCount = computedPreshuffle;
      if (!mpSummary.lds_xor_swizzle_count) xorSwizzleCount = computedXor;
      if (Object.keys(byRole).length === 0) {
        gatherOrMoeCount = computedGather;
        kvOrMlaCount = computedKv;
      }
    }
    const hasMp = mpCount > 0 || Object.keys(mp).length > 0;

    const gcj = asObj(parsed.graph_capture_and_jit);
    const buckets = asArr(gcj.capture_buckets);
    const bucketNums = buckets.map((b) => asNum(b)).filter((n) => n > 0);
    const jitInv = asArr(gcj.jit_inventory);
    const hasGcj = Object.keys(gcj).length > 0;

    const extDisc = asObj(parsed.extraction_disclosures);
    const extEntries = asArr(extDisc.entries);
    const extCount = asNum(extDisc.count || extEntries.length);

    const domainsPopulated = [hasMemTopo, hasComm, hasSeg, hasGeom, hasMp, hasGcj].filter(Boolean).length;

    return {
      schema: typeof parsed.schema === 'string' ? parsed.schema : undefined,
      gpu_backend: typeof parsed.gpu_backend === 'string' ? parsed.gpu_backend : undefined,
      memory_topology: {
        present: hasMemTopo,
        regions_count: regions.length,
        domains: Array.from(domainSet).sort(),
      },
      comm_micro_mechanisms: {
        present: hasComm,
        sdma_enabled_default: typeof sdma.enabled_default === 'boolean' ? sdma.enabled_default : undefined,
        sdma_engines_per_gpu: sdma.engines_per_gpu !== undefined ? asNum(sdma.engines_per_gpu) : undefined,
        sdma_min_bytes_threshold: sdma.min_bytes_threshold !== undefined ? asNum(sdma.min_bytes_threshold) : undefined,
        ar_one_to_two_stage_threshold_bytes:
          customAr.one_to_two_stage_threshold_bytes !== undefined
            ? asNum(customAr.one_to_two_stage_threshold_bytes)
            : undefined,
        ar_quick_reduce_threshold_bytes:
          customAr.quick_reduce_threshold_bytes !== undefined
            ? asNum(customAr.quick_reduce_threshold_bytes)
            : undefined,
        ar_quick_reduce_modes: Array.isArray(customAr.quick_reduce_modes)
          ? customAr.quick_reduce_modes.map(String)
          : undefined,
        ll_max_bytes: protoThresh.ll_max_bytes !== undefined ? asNum(protoThresh.ll_max_bytes) : undefined,
        ll128_max_bytes: protoThresh.ll128_max_bytes !== undefined ? asNum(protoThresh.ll128_max_bytes) : undefined,
      },
      stream_event_graph: {
        present: hasSeg,
        streams_count: segStreams.length,
        stream_names: segStreams
          .map((s) => (typeof s === 'string' ? s : String(asObj(s).name ?? '')))
          .filter(Boolean),
        nodes_count: segNodes.length,
        concurrent_pairs_count: segPairs.length,
        dag_acyclic: Boolean(seg.dag_acyclic),
        overlap_summary: {
          shared_expert_alt_stream:
            typeof segOverlap.shared_expert_alt_stream === 'boolean'
              ? segOverlap.shared_expert_alt_stream
              : undefined,
          tbo_enabled: typeof segOverlap.tbo_enabled === 'boolean' ? segOverlap.tbo_enabled : undefined,
          sbo_enabled: typeof segOverlap.sbo_enabled === 'boolean' ? segOverlap.sbo_enabled : undefined,
          pd_kv_layer_push:
            typeof segOverlap.pd_kv_layer_push === 'boolean' ? segOverlap.pd_kv_layer_push : undefined,
        },
      },
      kernel_geometry_v2: {
        present: hasGeom,
        count: geomCount,
        waves_nonzero_entries: wavesNonzero,
        agpr_nonzero_entries: agprNonzero,
        private_bytes_nonzero_entries: privNonzero,
        xcd_swizzle_entries: swizzleCount,
        scheduling_modes: schedModes,
        limiting_factors: limFactors,
      },
      memory_patterns: {
        present: hasMp,
        count: mpCount,
        weight_preshuffle_count: preshuffleCount,
        gather_or_moe_count: gatherOrMoeCount,
        kv_or_mla_count: kvOrMlaCount,
        lds_xor_swizzle_count: xorSwizzleCount,
        roles_covered: asNum(mpSummary.roles_covered || Object.keys(byRole).length),
      },
      graph_capture_and_jit: {
        present: hasGcj,
        capture_mode: typeof gcj.capture_mode === 'string' ? gcj.capture_mode : null,
        capture_buckets_count: buckets.length,
        capture_buckets_max: bucketNums.length > 0 ? Math.max(...bucketNums) : null,
        jit_inventory_count: jitInv.length,
        pad_strategy: typeof gcj.pad_strategy === 'string' ? gcj.pad_strategy : null,
        fusion_passes:
          gcj.fusion_passes && typeof gcj.fusion_passes === 'object' ? asObj(gcj.fusion_passes) : undefined,
      },
      extraction_disclosures: {
        present: extCount > 0 || Object.keys(extDisc).length > 0,
        count: extCount,
      },
      domains_populated: domainsPopulated,
    };
  }

  function compactCatalogPayload(
    parsed: Record<string, unknown>,
    catalogId: string,
    isBuiltin: boolean
  ): Record<string, unknown> {
    const v2Summary = summarizeCatalogV2(parsed);
    const out: Record<string, unknown> = {
      ...parsed,
      catalog_id: catalogId,
      is_builtin: isBuiltin,
      v2_summary: v2Summary,
    };
    if (parsed.kernel_geometry_v2 && typeof parsed.kernel_geometry_v2 === 'object' && !Array.isArray(parsed.kernel_geometry_v2)) {
      const geomCopy = { ...(parsed.kernel_geometry_v2 as Record<string, unknown>) };
      delete geomCopy.entries;
      out.kernel_geometry_v2 = geomCopy;
    }
    if (parsed.memory_patterns && typeof parsed.memory_patterns === 'object' && !Array.isArray(parsed.memory_patterns)) {
      const mpCopy = { ...(parsed.memory_patterns as Record<string, unknown>) };
      delete mpCopy.entries;
      out.memory_patterns = mpCopy;
    }
    return out;
  }

  app.get('/api/image-catalogs', async (_req, res) => {
    try {
      await fs.mkdir(IMAGE_CATALOGS_ROOT, { recursive: true });
      const entries = await fs.readdir(IMAGE_CATALOGS_ROOT, { withFileTypes: true });
      const uploaded: Array<Record<string, unknown>> = [];
      for (const ent of entries) {
        if (!ent.isDirectory() || !SAFE_CATALOG_ID_RE.test(ent.name)) continue;
        const catPath = path.join(IMAGE_CATALOGS_ROOT, ent.name, 'image_catalog.json');
        try {
          const parsed = JSON.parse(await fs.readFile(catPath, 'utf-8')) as Record<string, unknown>;
          uploaded.push(compactCatalogPayload(parsed, ent.name, false));
        } catch {
          // ignore incomplete catalog dirs
        }
      }
      uploaded.sort((a, b) =>
        String(b.updated_at || b.uploaded_at || b.created_at || '').localeCompare(
          String(a.updated_at || a.uploaded_at || a.created_at || '')
        )
      );

      // Include built-in 50 AITER .co summary as baseline catalog
      const builtinCoDir = path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'real_aiter_co');
      let builtinCount = 0;
      let builtinBytes = 0;
      try {
        const files = (await fs.readdir(builtinCoDir)).filter((f) => /\.(co|hsaco)$/i.test(f));
        builtinCount = files.length;
        for (const fn of files) {
          const st = await fs.stat(path.join(builtinCoDir, fn)).catch(() => null);
          if (st) builtinBytes += st.size;
        }
      } catch {
        // ignore
      }

      const builtinSummary = {
        schema: 'hsim.image_catalog.v1',
        pack_kind: 'builtin',
        catalog_id: 'builtin',
        image_ref: 'HeteroSim Built-in AITER .co Library (gfx942 + gfx950)',
        gfx_arch: 'gfx942 / gfx950',
        pack_mode: 'builtin',
        framework: 'sglang / aiter',
        versions: { aiter: 'bundled-50-co' },
        is_builtin: true,
        stats: {
          total_indexed_kernels: builtinCount,
          packed_co_binaries: builtinCount,
          packed_co_mb: Number((builtinBytes / (1024 * 1024)).toFixed(2)),
          registry_ops_count: 0,
        },
      };

      res.json({
        catalogs: [...uploaded, builtinSummary],
        uploaded_count: uploaded.length,
      });
    } catch (err) {
      res.status(500).json({
        error: 'Failed to list image catalogs',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  const runSafeCatalogUnpack = async (
    tmpInput: string,
    origFilename: string,
    mergeIntoRaw: string
  ) => {
    const args = [
      'tools/safe_catalog_unpack.py',
      '--input',
      tmpInput,
      '--orig-name',
      origFilename,
      '--catalogs-root',
      IMAGE_CATALOGS_ROOT,
    ];
    if (mergeIntoRaw) {
      args.push('--merge-catalog-id', mergeIntoRaw);
    }
    const { stdout } = await execFileAsync('python3', args, {
      cwd: REPO_ROOT,
      timeout: 600_000,
      maxBuffer: 16 * 1024 * 1024,
    });
    const installed = JSON.parse(stdout.trim());
    cachedCatalog = null;
    return installed;
  };

  const formatUnpackError = (err: unknown): { status: number; error: string } => {
    const rec = err as { code?: number; stderr?: string; message?: string };
    let errMsg = 'Failed to unpack uploaded image catalog.';
    if (rec?.stderr) {
      try {
        const parsed = JSON.parse(rec.stderr.trim()) as { error?: string };
        if (parsed.error) errMsg = parsed.error;
      } catch {
        errMsg = rec.stderr.trim().split('\n').pop() || errMsg;
      }
    } else if (rec?.message) {
      errMsg = rec.message;
    }
    return { status: rec?.code === 2 ? 400 : 500, error: errMsg };
  };

  // Streaming raw binary upload (supports large archives up to 2 GB with zero base64 inflation)
  app.post('/api/image-catalogs/upload-raw', async (req, res) => {
    req.setTimeout(0);
    res.setTimeout(0);
    const rawName = String(req.query.filename ?? req.headers['x-catalog-filename'] ?? '');
    const origFilename = path.basename(sanitizeSafeText(rawName, 180));
    const mergeIntoRaw = String(req.query.merge_into_catalog_id ?? req.headers['x-merge-catalog-id'] ?? '').trim();

    if (!origFilename || !/\.(tar\.gz|tgz|tar|zip|json)$/i.test(origFilename)) {
      res.status(400).json({
        error: 'Unsupported top-level file type. Upload .tar.gz, .tgz, .tar, .zip, or .json (place .htr/.htrb inside an archive).',
      });
      return;
    }
    if (mergeIntoRaw && !SAFE_CATALOG_ID_RE.test(mergeIntoRaw)) {
      res.status(400).json({ error: 'Invalid target merge_into_catalog_id.' });
      return;
    }

    const MAX_RAW_BYTES = 2 * 1024 * 1024 * 1024;
    await fs.mkdir(IMAGE_CATALOGS_ROOT, { recursive: true });
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-cat-raw-'));
    const tmpInput = path.join(tmpDir, 'upload_blob');
    try {
      const totalBytes = await new Promise<number>((resolve, reject) => {
        const ws = createWriteStream(tmpInput);
        let received = 0;
        let failed = false;
        const fail = (e: Error) => {
          if (failed) return;
          failed = true;
          ws.destroy();
          reject(e);
        };
        req.on('data', (chunk: Buffer) => {
          received += chunk.length;
          if (received > MAX_RAW_BYTES) {
            fail(new Error('Upload payload exceeds 2 GB limit.'));
            req.resume();
            return;
          }
          if (!ws.write(chunk)) {
            req.pause();
            ws.once('drain', () => req.resume());
          }
        });
        req.on('error', (e) => fail(e));
        ws.on('error', (e) => fail(e));
        req.on('end', () => {
          if (!failed) ws.end();
        });
        ws.on('finish', () => {
          if (!failed) resolve(received);
        });
      });

      if (totalBytes <= 0) {
        res.status(400).json({ error: 'Upload payload is empty.' });
        return;
      }
      const installed = await runSafeCatalogUnpack(tmpInput, origFilename, mergeIntoRaw);
      res.status(201).json({ catalog: installed });
    } catch (err) {
      const formatted = formatUnpackError(err);
      res.status(formatted.status).json({ error: formatted.error });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
  });

  // Chunked binary upload (splits >30 MB archives into <=30 MB chunks to stay under Cloud Run 32 MiB request limit)
  const SAFE_CHUNK_UPLOAD_ID_RE = /^[a-f0-9]{32}$/;
  const CHUNK_UPLOAD_TMP_ROOT = path.resolve(os.tmpdir(), 'hsim-cat-chunks');
  const MAX_CHUNKED_TOTAL_BYTES = 2 * 1024 * 1024 * 1024; // 2 GiB
  const MAX_SINGLE_CHUNK_BYTES = 31 * 1024 * 1024; // 31 MiB ceiling per chunk (30 MiB default)
  const MAX_CHUNK_COUNT = 2048;
  const MAX_ACTIVE_CHUNK_SESSIONS = 8;
  const CHUNK_SESSION_TTL_MS = 30 * 60 * 1000;

  interface ChunkUploadSession {
    uploadId: string;
    origFilename: string;
    mergeIntoCatalogId: string;
    totalSize: number;
    chunkSize: number;
    totalChunks: number;
    tmpDir: string;
    createdAt: number;
    lastActivityAt: number;
    receivedChunks: Map<number, number>;
    inFlightChunks: Set<number>;
    finalizing: boolean;
  }

  const chunkUploadSessions = new Map<string, ChunkUploadSession>();

  const cleanupChunkSession = async (uploadId: string) => {
    const sess = chunkUploadSessions.get(uploadId);
    if (!sess) return;
    chunkUploadSessions.delete(uploadId);
    await fs.rm(sess.tmpDir, { recursive: true, force: true }).catch(() => {});
  };

  const sweepExpiredChunkSessions = async () => {
    const now = Date.now();
    const expired: string[] = [];
    for (const [id, sess] of chunkUploadSessions.entries()) {
      if (!sess.finalizing && now - sess.lastActivityAt > CHUNK_SESSION_TTL_MS) {
        expired.push(id);
      }
    }
    for (const id of expired) {
      await cleanupChunkSession(id);
    }
  };

  const resolveConfinedChunkPath = (session: ChunkUploadSession, relName: string): string => {
    const resolved = path.resolve(session.tmpDir, relName);
    if (!resolved.startsWith(session.tmpDir + path.sep)) {
      throw new Error('Invalid chunk path.');
    }
    return resolved;
  };

  app.post('/api/image-catalogs/upload-chunked/init', async (req, res) => {
    try {
      await sweepExpiredChunkSessions();
      if (chunkUploadSessions.size >= MAX_ACTIVE_CHUNK_SESSIONS) {
        res.status(429).json({
          error: 'Too many concurrent chunked uploads in progress. Please wait and retry.',
        });
        return;
      }

      const body = req.body ?? {};
      const origFilename = path.basename(sanitizeSafeText(body.filename, 180));
      const mergeIntoRaw =
        typeof body.merge_into_catalog_id === 'string' ? body.merge_into_catalog_id.trim() : '';
      const totalSize = Number(body.total_size);
      const chunkSize = Number(body.chunk_size);
      const totalChunks = Number(body.total_chunks);

      if (!origFilename || !/\.(tar\.gz|tgz|tar|zip|json)$/i.test(origFilename)) {
        res.status(400).json({
          error:
            'Unsupported top-level file type. Upload .tar.gz, .tgz, .tar, .zip, or .json (place .htr/.htrb inside an archive).',
        });
        return;
      }
      if (mergeIntoRaw && !SAFE_CATALOG_ID_RE.test(mergeIntoRaw)) {
        res.status(400).json({ error: 'Invalid target merge_into_catalog_id.' });
        return;
      }
      if (!Number.isInteger(totalSize) || totalSize <= 0 || totalSize > MAX_CHUNKED_TOTAL_BYTES) {
        res.status(400).json({ error: 'total_size must be between 1 byte and 2 GB.' });
        return;
      }
      if (!Number.isInteger(chunkSize) || chunkSize <= 0 || chunkSize > MAX_SINGLE_CHUNK_BYTES) {
        res.status(400).json({ error: 'chunk_size must be between 1 byte and 31 MB.' });
        return;
      }
      const expectedChunks = Math.ceil(totalSize / chunkSize);
      if (
        !Number.isInteger(totalChunks) ||
        totalChunks <= 0 ||
        totalChunks > MAX_CHUNK_COUNT ||
        totalChunks !== expectedChunks
      ) {
        res.status(400).json({
          error: `Invalid total_chunks (${totalChunks}); expected ${expectedChunks}.`,
        });
        return;
      }

      const uploadId = randomBytes(16).toString('hex');
      await fs.mkdir(CHUNK_UPLOAD_TMP_ROOT, { recursive: true });
      const tmpDir = path.resolve(CHUNK_UPLOAD_TMP_ROOT, uploadId);
      if (!tmpDir.startsWith(CHUNK_UPLOAD_TMP_ROOT + path.sep)) {
        res.status(500).json({ error: 'Failed to allocate upload session directory.' });
        return;
      }
      await fs.mkdir(tmpDir, { recursive: true });

      const now = Date.now();
      chunkUploadSessions.set(uploadId, {
        uploadId,
        origFilename,
        mergeIntoCatalogId: mergeIntoRaw,
        totalSize,
        chunkSize,
        totalChunks,
        tmpDir,
        createdAt: now,
        lastActivityAt: now,
        receivedChunks: new Map(),
        inFlightChunks: new Set(),
        finalizing: false,
      });

      res.status(201).json({
        upload_id: uploadId,
        chunk_size: chunkSize,
        total_chunks: totalChunks,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to initialize chunked upload.',
      });
    }
  });

  app.post('/api/image-catalogs/upload-chunked/:uploadId/chunk', async (req, res) => {
    req.setTimeout(0);
    res.setTimeout(0);
    const uploadId = String(req.params.uploadId || '').trim();
    if (!SAFE_CHUNK_UPLOAD_ID_RE.test(uploadId)) {
      res.status(400).json({ error: 'Invalid upload_id.' });
      return;
    }
    const session = chunkUploadSessions.get(uploadId);
    if (!session) {
      res.status(404).json({ error: 'Upload session not found or expired.' });
      return;
    }
    if (session.finalizing) {
      res.status(409).json({ error: 'Upload session is already finalizing.' });
      return;
    }

    const indexRaw = String(req.query.index ?? req.headers['x-chunk-index'] ?? '').trim();
    if (!/^\d+$/.test(indexRaw)) {
      res.status(400).json({ error: 'Missing or invalid chunk index.' });
      return;
    }
    const chunkIndex = Number.parseInt(indexRaw, 10);
    if (!Number.isInteger(chunkIndex) || chunkIndex < 0 || chunkIndex >= session.totalChunks) {
      res.status(400).json({
        error: `Chunk index ${chunkIndex} out of range [0, ${session.totalChunks - 1}].`,
      });
      return;
    }
    if (session.inFlightChunks.has(chunkIndex)) {
      res.status(409).json({ error: `Chunk ${chunkIndex} is already uploading.` });
      return;
    }

    const expectedBytes =
      chunkIndex < session.totalChunks - 1
        ? session.chunkSize
        : session.totalSize - chunkIndex * session.chunkSize;
    const chunkFilePath = resolveConfinedChunkPath(
      session,
      `chunk_${String(chunkIndex).padStart(6, '0')}.part`
    );

    session.inFlightChunks.add(chunkIndex);
    session.lastActivityAt = Date.now();
    try {
      const receivedBytes = await new Promise<number>((resolve, reject) => {
        const ws = createWriteStream(chunkFilePath);
        let received = 0;
        let failed = false;
        const fail = (e: Error) => {
          if (failed) return;
          failed = true;
          ws.destroy();
          reject(e);
        };
        req.on('data', (chunk: Buffer) => {
          received += chunk.length;
          if (received > MAX_SINGLE_CHUNK_BYTES || received > expectedBytes) {
            fail(new Error(`Chunk ${chunkIndex} exceeds expected size (${expectedBytes} bytes).`));
            req.resume();
            return;
          }
          if (!ws.write(chunk)) {
            req.pause();
            ws.once('drain', () => req.resume());
          }
        });
        req.on('error', (e) => fail(e));
        ws.on('error', (e) => fail(e));
        req.on('end', () => {
          if (!failed) ws.end();
        });
        ws.on('finish', () => {
          if (!failed) resolve(received);
        });
      });

      if (receivedBytes !== expectedBytes) {
        await fs.rm(chunkFilePath, { force: true }).catch(() => {});
        res.status(400).json({
          error: `Chunk ${chunkIndex} size mismatch: received ${receivedBytes} bytes, expected ${expectedBytes} bytes.`,
        });
        return;
      }

      session.receivedChunks.set(chunkIndex, receivedBytes);
      session.lastActivityAt = Date.now();
      res.status(200).json({
        ok: true,
        chunk_index: chunkIndex,
        bytes: receivedBytes,
        received_chunks: session.receivedChunks.size,
        total_chunks: session.totalChunks,
      });
    } catch (err) {
      await fs.rm(chunkFilePath, { force: true }).catch(() => {});
      const msg = err instanceof Error ? err.message : 'Failed to store upload chunk.';
      const status = msg.includes('exceeds expected size') ? 413 : 500;
      res.status(status).json({ error: msg });
    } finally {
      session.inFlightChunks.delete(chunkIndex);
    }
  });

  app.post('/api/image-catalogs/upload-chunked/:uploadId/complete', async (req, res) => {
    req.setTimeout(0);
    res.setTimeout(0);
    const uploadId = String(req.params.uploadId || '').trim();
    if (!SAFE_CHUNK_UPLOAD_ID_RE.test(uploadId)) {
      res.status(400).json({ error: 'Invalid upload_id.' });
      return;
    }
    const session = chunkUploadSessions.get(uploadId);
    if (!session) {
      res.status(404).json({ error: 'Upload session not found or expired.' });
      return;
    }
    if (session.finalizing || session.inFlightChunks.size > 0) {
      res.status(409).json({ error: 'Upload session still has chunks in flight or is finalizing.' });
      return;
    }

    const missingIndices: number[] = [];
    let summedBytes = 0;
    for (let i = 0; i < session.totalChunks; i += 1) {
      const sz = session.receivedChunks.get(i);
      if (sz === undefined) {
        missingIndices.push(i);
      } else {
        summedBytes += sz;
      }
    }
    if (missingIndices.length > 0) {
      res.status(400).json({
        error: `Missing ${missingIndices.length} chunk(s): ${missingIndices.slice(0, 8).join(', ')}`,
      });
      return;
    }
    if (summedBytes !== session.totalSize) {
      res.status(400).json({
        error: `Assembled size mismatch (${summedBytes} vs expected ${session.totalSize}).`,
      });
      return;
    }

    session.finalizing = true;
    try {
      await fs.mkdir(IMAGE_CATALOGS_ROOT, { recursive: true });
      const assembledPath = resolveConfinedChunkPath(session, 'upload_blob');
      const outStream = createWriteStream(assembledPath);
      try {
        for (let i = 0; i < session.totalChunks; i += 1) {
          const partPath = resolveConfinedChunkPath(
            session,
            `chunk_${String(i).padStart(6, '0')}.part`
          );
          await pipeline(createReadStream(partPath), outStream, { end: false });
          await fs.rm(partPath, { force: true }).catch(() => {});
        }
        await new Promise<void>((resolve, reject) => {
          outStream.once('error', reject);
          outStream.once('finish', () => resolve());
          outStream.end();
        });
      } catch (err) {
        outStream.destroy();
        throw err;
      }

      const st = await fs.stat(assembledPath);
      if (st.size !== session.totalSize) {
        res.status(500).json({
          error: `Assembled archive size mismatch (${st.size} vs expected ${session.totalSize}).`,
        });
        return;
      }

      const installed = await runSafeCatalogUnpack(
        assembledPath,
        session.origFilename,
        session.mergeIntoCatalogId
      );
      res.status(201).json({ catalog: installed });
    } catch (err) {
      const formatted = formatUnpackError(err);
      res.status(formatted.status).json({ error: formatted.error });
    } finally {
      await cleanupChunkSession(uploadId);
    }
  });

  app.delete('/api/image-catalogs/upload-chunked/:uploadId', async (req, res) => {
    const uploadId = String(req.params.uploadId || '').trim();
    if (!SAFE_CHUNK_UPLOAD_ID_RE.test(uploadId)) {
      res.status(400).json({ error: 'Invalid upload_id.' });
      return;
    }
    const existed = chunkUploadSessions.has(uploadId);
    await cleanupChunkSession(uploadId);
    res.status(200).json({ ok: true, removed: existed });
  });

  app.post(
    '/api/image-catalogs/upload',
    express.json({ limit: '300mb' }),
    async (req, res) => {
      const body = req.body ?? {};
      const origFilename = path.basename(sanitizeSafeText(body.filename, 180));
      const base64Raw = typeof body.content_base64 === 'string' ? body.content_base64.trim() : '';
      const mergeIntoRaw = typeof body.merge_into_catalog_id === 'string' ? body.merge_into_catalog_id.trim() : '';

      if (!origFilename || !/\.(tar\.gz|tgz|tar|zip|json)$/i.test(origFilename)) {
        res.status(400).json({
          error: 'Unsupported top-level file type. Upload .tar.gz, .tgz, .tar, .zip, or .json (place .htr/.htrb inside an archive).',
        });
        return;
      }
      if (!base64Raw) {
        res.status(400).json({ error: 'Missing content_base64 payload.' });
        return;
      }
      if (mergeIntoRaw && !SAFE_CATALOG_ID_RE.test(mergeIntoRaw)) {
        res.status(400).json({ error: 'Invalid target merge_into_catalog_id.' });
        return;
      }

      const buf = Buffer.from(base64Raw, 'base64');
      if (buf.length === 0 || buf.length > 220 * 1024 * 1024) {
        res.status(400).json({ error: 'Upload payload must be between 1 byte and 220 MB (use /upload-raw for up to 2 GB).' });
        return;
      }

      await fs.mkdir(IMAGE_CATALOGS_ROOT, { recursive: true });
      const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-cat-up-'));
      const tmpInput = path.join(tmpDir, 'upload_blob');
      try {
        await fs.writeFile(tmpInput, buf);
        const installed = await runSafeCatalogUnpack(tmpInput, origFilename, mergeIntoRaw);
        res.status(201).json({ catalog: installed });
      } catch (err) {
        const formatted = formatUnpackError(err);
        res.status(formatted.status).json({ error: formatted.error });
      } finally {
        await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
      }
    }
  );

  app.get('/api/image-catalogs/:id', async (req, res) => {
    const rawId = String(req.params.id || '').trim();
    if (rawId === 'builtin') {
      try {
        const py = `
import json
from modules.kernel_isa.src.kernel_store import KernelStore
store = KernelStore.load(include_builtin=True)
entries = []
for e in store.entries:
    d = e.to_dict()
    d.pop("abs_path", None)
    entries.append(d)
print(json.dumps({"entries": entries}))
`;
        const { stdout } = await runPython(['-c', py], 15_000);
        const parsed = JSON.parse(stdout.trim()) as { entries: unknown[] };
        res.json({
          catalog: {
            catalog_id: 'builtin',
            image_ref: 'HeteroSim Built-in AITER .co Library (gfx942 + gfx950)',
            gfx_arch: 'gfx942 / gfx950',
            framework: 'sglang / aiter',
            is_builtin: true,
            stats: {
              total_indexed_kernels: parsed.entries.length,
              packed_co_binaries: parsed.entries.length,
              packed_co_mb: 0,
              registry_ops_count: 0,
            },
          },
          entries: parsed.entries,
        });
        return;
      } catch (err) {
        res.status(500).json({ error: 'Failed to inspect built-in KernelStore', details: String(err) });
        return;
      }
    }

    const resolved = resolveSafeImageCatalogDir(rawId);
    if (!resolved) {
      res.status(400).json({ error: 'Invalid catalog id' });
      return;
    }
    try {
      const cat = JSON.parse(
        await fs.readFile(path.join(resolved.absDir, 'image_catalog.json'), 'utf-8')
      ) as Record<string, unknown>;
      const ks = JSON.parse(await fs.readFile(path.join(resolved.absDir, 'kernel_store.json'), 'utf-8')) as {
        entries?: Array<Record<string, unknown>>;
      };
      const safeEntries = (Array.isArray(ks.entries) ? ks.entries : []).map((e) => {
        const copy = { ...e };
        delete copy.abs_path;
        return copy;
      });
      res.json({ catalog: compactCatalogPayload(cat, resolved.catalogId, false), entries: safeEntries });
    } catch {
      res.status(404).json({ error: `Image catalog '${resolved.catalogId}' not found.` });
    }
  });

  app.post('/api/image-catalogs/:id/upgrade-v2', async (req, res) => {
    const resolved = resolveSafeImageCatalogDir(req.params.id);
    if (!resolved) {
      res.status(400).json({ error: 'Invalid or non-upgradeable catalog id.' });
      return;
    }
    const catPath = path.join(resolved.absDir, 'image_catalog.json');
    const exists = await fs
      .stat(catPath)
      .then((s) => s.isFile())
      .catch(() => false);
    if (!exists) {
      res.status(404).json({ error: `Image catalog '${resolved.catalogId}' not found.` });
      return;
    }

    const rawSrc = typeof req.body?.sglang_src === 'string' ? req.body.sglang_src.trim() : '';
    let safeSrc = '';
    if (rawSrc) {
      const resolvedSrc = resolveSafeArtifactPath(rawSrc);
      if (!resolvedSrc) {
        res.status(400).json({ error: 'Invalid sglang_src path outside allowed workspace directories.' });
        return;
      }
      safeSrc = resolvedSrc;
    }

    try {
      const args = [
        'tools/hsim_image_ingest.py',
        '--upgrade-catalog',
        resolved.absDir,
        '--in-place',
      ];
      if (safeSrc) {
        args.push('--sglang-src', safeSrc);
      }
      const { stdout } = await runPython(args, 300_000);
      cachedCatalog = null;
      let upgradeSummary: Record<string, unknown> | null = null;
      try {
        upgradeSummary = JSON.parse(stdout.trim()) as Record<string, unknown>;
      } catch {
        upgradeSummary = null;
      }
      const upgraded = JSON.parse(await fs.readFile(catPath, 'utf-8')) as Record<string, unknown>;
      res.json({
        ok: true,
        catalog: compactCatalogPayload(upgraded, resolved.catalogId, false),
        upgrade_summary: upgradeSummary,
      });
    } catch (err) {
      const formatted = formatPythonError(err, 'Failed to upgrade image catalog to v2');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.get('/api/image-catalogs/:id/preflight', async (req, res) => {
    const rawId = String(req.params.id || '').trim();
    const model = sanitizeSafeText(req.query.model, 128) || 'deepseek-r1-671b';
    const parallel = sanitizeSafeText(req.query.parallel, 64) || 'ep8';
    const precision = sanitizeSafeText(req.query.precision, 32) || 'auto';
    const framework = sanitizeSafeText(req.query.framework, 32) || 'sglang';

    let profiles: Array<{ profile_id: string; framework?: string; gpu?: string; model?: string; provenance?: { framework?: string; hardware?: string; docker_image?: string } }> = [];
    try {
      const catResp = await buildCatalog();
      profiles = (catResp.profiles ?? []).map((p) => ({
        profile_id: p.profile_id,
        framework: p.framework,
        gpu: typeof p.raw?.gpu === 'string' ? p.raw.gpu : undefined,
        model: typeof p.raw?.model === 'string' ? p.raw.model : undefined,
        provenance: p.provenance as { framework?: string; hardware?: string; docker_image?: string } | undefined,
      }));
    } catch {
      // keep empty fallback
    }

    if (rawId === 'builtin') {
      try {
        const py = `
import json
from modules.kernel_isa.src.kernel_store import KernelStore
store = KernelStore.load(include_builtin=True)
entries = [e.to_dict() for e in store.entries]
print(json.dumps({"entries": entries}))
`;
        const { stdout } = await runPython(['-c', py], 15_000);
        const parsed = JSON.parse(stdout.trim()) as { entries: PreflightKernelEntry[] };
        const meta: PreflightCatalogMeta = {
          catalog_id: 'builtin',
          is_builtin: true,
          image_ref: 'HeteroSim Built-in AITER .co Library (gfx942 + gfx950)',
          framework: 'sglang',
          gfx_arch: 'gfx942',
        };
        res.json(evaluateImageCatalogCoverage(meta, parsed.entries ?? [], { model, parallel, precision, framework }, profiles));
        return;
      } catch (err) {
        res.status(500).json({ error: 'Failed to preflight built-in KernelStore', details: String(err) });
        return;
      }
    }

    const resolved = resolveSafeImageCatalogDir(rawId);
    if (!resolved) {
      res.status(400).json({ error: 'Invalid catalog id' });
      return;
    }
    try {
      const cat = JSON.parse(await fs.readFile(path.join(resolved.absDir, 'image_catalog.json'), 'utf-8')) as PreflightCatalogMeta;
      const ks = JSON.parse(await fs.readFile(path.join(resolved.absDir, 'kernel_store.json'), 'utf-8')) as {
        entries?: PreflightKernelEntry[];
      };
      const meta: PreflightCatalogMeta = { ...cat, catalog_id: resolved.catalogId, is_builtin: false };
      res.json(evaluateImageCatalogCoverage(meta, Array.isArray(ks.entries) ? ks.entries : [], { model, parallel, precision, framework }, profiles));
    } catch {
      res.status(404).json({ error: `Image catalog '${resolved.catalogId}' not found.` });
    }
  });

  app.delete('/api/image-catalogs/:id', async (req, res) => {
    const resolved = resolveSafeImageCatalogDir(req.params.id);
    if (!resolved) {
      res.status(400).json({ error: 'Invalid or non-deletable catalog id.' });
      return;
    }
    try {
      await fs.rm(resolved.absDir, { recursive: true, force: true });
      cachedCatalog = null;
      res.json({ ok: true, catalog_id: resolved.catalogId });
    } catch (err) {
      res.status(500).json({ error: 'Failed to delete image catalog', details: String(err) });
    }
  });

  // -------------------------------------------------------------------------
  // S4-S7 Unified Scale-Up IO Modeling Studio Endpoints (Design v0.2)
  // -------------------------------------------------------------------------
  const runIoModelingAction = async (
    action: 'run' | 'verify' | 'perfetto' | 'astrasim3' | 'inventory',
    configPayload: unknown
  ) => {
    const safeCfg = configPayload && typeof configPayload === 'object' ? (configPayload as Record<string, unknown>) : {};
    const engine = safeCfg.engine === 'microarch' ? 'microarch' : 'analytic';
    const { stdout } = await execFileAsync(
      'python3',
      [
        '-m',
        'modules.kernel_isa.src.io_modeling_studio',
        '--action',
        action,
        '--engine',
        engine,
        '--config-json',
        JSON.stringify(safeCfg),
      ],
      {
        cwd: REPO_ROOT,
        maxBuffer: 24 * 1024 * 1024,
        timeout: engine === 'microarch' ? 90_000 : 30_000,
      }
    );
    return JSON.parse(stdout);
  };

  app.post('/api/io-modeling/run', async (req, res) => {
    try {
      const data = await runIoModelingAction('run', req.body);
      res.json(data);
    } catch (err) {
      const formatted = formatPythonError(err, 'Unified IO co-simulation failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/io-modeling/verify', async (req, res) => {
    try {
      const data = await runIoModelingAction('verify', req.body);
      res.json(data);
    } catch (err) {
      const formatted = formatPythonError(err, 'IO verification suite failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/io-modeling/perfetto', async (req, res) => {
    try {
      const data = await runIoModelingAction('perfetto', req.body);
      res.json(data);
    } catch (err) {
      const formatted = formatPythonError(err, 'Perfetto trace generation failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.post('/api/io-modeling/astrasim3', async (req, res) => {
    try {
      const data = await runIoModelingAction('astrasim3', req.body);
      res.json(data);
    } catch (err) {
      const formatted = formatPythonError(err, 'ASTRA-sim 3.0 export failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    }
  });

  app.get('/api/io-modeling/m0-inventory', async (_req, res) => {
    try {
      const gtPath = path.join(REPO_ROOT, 'modules', 'kernel_isa', 'config', 'io_image_ground_truth.json');
      let gt: Record<string, any> | null = null;
      try {
        gt = JSON.parse(await fs.readFile(gtPath, 'utf-8'));
      } catch (readErr: any) {
        if (readErr?.code !== 'ENOENT') throw readErr;
      }
      const inv = gt?.m0_inventory ?? null;
      res.json({
        schema: 'hsim.m0_inventory_summary.v1',
        inventory: inv,
        extracted_profiles_summary: gt
          ? {
              present: true,
              source_image: gt.source_image ?? '',
              source_commits: gt.source_commits ?? {},
              flydsl_dispatch_rules: Array.isArray(gt.flydsl_megamoe_tuning?.dispatch)
                ? gt.flydsl_megamoe_tuning.dispatch.length
                : 0,
              flydsl_combine_rules: Array.isArray(gt.flydsl_megamoe_tuning?.combine)
                ? gt.flydsl_megamoe_tuning.combine.length
                : 0,
              flydsl_kernel_signatures: gt.flydsl_kernel_signatures
                ? {
                    uses_atomic_add_grid_barrier: Boolean(gt.flydsl_kernel_signatures.uses_atomic_add_grid_barrier),
                    uses_epoch_formula: Boolean(gt.flydsl_kernel_signatures.uses_epoch_formula),
                    has_release_fence: Boolean(gt.flydsl_kernel_signatures.has_release_fence),
                    has_acquire_fence: Boolean(gt.flydsl_kernel_signatures.has_acquire_fence),
                  }
                : null,
              mori_epv2_signatures: gt.mori_epv2_signatures ?? null,
              dwarf_probe: gt.dwarf_probe ?? null,
            }
          : { present: false },
      });
    } catch (err) {
      res.status(500).json({ error: 'Failed to load M0 inventory', details: String(err) });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(REPO_ROOT, 'dist');
    app.use(express.static(distDir));
    // Express 5 (path-to-regexp v8) rejects the bare `'*'` wildcard; use a terminal
    // middleware so every non-API GET falls back to the SPA entry point.
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const httpServer = app.listen(PORT, HOST, () => {
    console.log(`HeteroSim Workbench listening on http://${HOST}:${PORT}`);
  });
  // Align keep-alive timeout above Cloud Run / nginx upstream defaults to prevent
  // mid-request socket resets (502 / "Failed to fetch") on reused connections.
  httpServer.keepAliveTimeout = 65_000;
  httpServer.headersTimeout = 66_000;
  httpServer.requestTimeout = 0;
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
