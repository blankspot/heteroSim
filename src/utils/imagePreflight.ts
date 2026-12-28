import type { ImagePreflightMissingOp, ImagePreflightReport } from '../types';

export interface PreflightCatalogMeta {
  catalog_id: string;
  is_builtin?: boolean;
  image_ref?: string;
  framework?: string;
  gfx_arch?: string;
  versions?: Record<string, string>;
  stats?: {
    total_indexed_kernels?: number;
    packed_co_binaries?: number;
    packed_role_counts?: Record<string, number>;
    role_counts?: Record<string, number>;
  };
}

export interface PreflightKernelEntry {
  role?: string;
  dtype?: string;
  name?: string;
  kernel_name?: string;
  filename?: string;
  co_path?: string;
  has_local_co?: boolean;
  index_only?: boolean;
}

export interface PreflightProfileCandidate {
  profile_id: string;
  framework?: string;
  gpu?: string;
  model?: string;
  provenance?: {
    framework?: string;
    hardware?: string;
    docker_image?: string;
  };
}

export const DEFAULT_ROCM_IMAGE_REF = 'lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915';

export interface PreflightQuery {
  model: string;
  parallel: string;
  precision?: string;
  framework?: string;
  arch?: string;
  l4_workload_file?: string;
}

function quoteShellArg(value: string): string {
  return "'" + value.replace(/'/g, "'\\''") + "'";
}

interface RequiredOpRule {
  op_name: string;
  role: string;
  acceptRoles: string[];
  nameHints?: string[];
  dtype: string;
  priority: 'critical' | 'recommended';
}

export function matchProfileForImageCatalog(
  catalog: PreflightCatalogMeta,
  profiles: PreflightProfileCandidate[]
): { profileId: string | null; reason: string } {
  if (!profiles.length) return { profileId: null, reason: '' };
  const refLower = String(catalog.image_ref || catalog.catalog_id || '').toLowerCase();
  const fwLower = String(catalog.framework || '').toLowerCase();
  const archLower = String(catalog.gfx_arch || '').toLowerCase();
  const isVllm = fwLower.includes('vllm') || refLower.includes('vllm');
  const isSglang = fwLower.includes('sglang') || refLower.includes('sglang');
  const isGfx950 = archLower.includes('gfx950') || refLower.includes('mi350') || refLower.includes('mi355');
  const isGfx942 = archLower.includes('gfx942') || refLower.includes('mi300');

  let best: { id: string; score: number; reason: string } | null = null;
  for (const p of profiles) {
    let score = 0;
    const reasons: string[] = [];
    const pFw = String(p.framework || p.provenance?.framework || '').toLowerCase();
    const pId = p.profile_id.toLowerCase();
    const pHw = String(p.gpu || p.provenance?.hardware || '').toLowerCase();
    const pImg = String(p.provenance?.docker_image || '').toLowerCase();

    if (pImg && refLower && (refLower.includes(pImg) || pImg.includes(refLower))) {
      score += 50;
      reasons.push('Docker 镜像名精确匹配');
    }
    if ((isVllm && pFw.includes('vllm')) || (isSglang && pFw.includes('sglang'))) {
      score += 20;
      reasons.push(`框架一致 (${pFw})`);
    }
    if (isGfx950 && (pId.includes('mi350') || pId.includes('mi355') || pHw.includes('mi350') || pHw.includes('mi355'))) {
      score += 18;
      reasons.push('架构匹配 gfx950 (MI350X/MI355X)');
    } else if (isGfx942 && (pId.includes('mi300') || pHw.includes('mi300'))) {
      score += 18;
      reasons.push('架构匹配 gfx942 (MI300X)');
    }
    if (refLower.includes('0.5.19') && pId.includes('0519')) {
      score += 15;
      reasons.push('SGLang v0.5.19 版本匹配');
    } else if (refLower.includes('0.5.9') && pId.includes('059')) {
      score += 15;
      reasons.push('SGLang v0.5.9 版本匹配');
    } else if (refLower.includes('0.5.0') && pId.includes('050')) {
      score += 15;
      reasons.push('SGLang v0.5.0 版本匹配');
    } else if (refLower.includes('0.28') && pId.includes('028')) {
      score += 15;
      reasons.push('vLLM v0.28 版本匹配');
    }
    if (pId === 'inferencex_dsr1_mi300x_sglang_v0519') {
      score += 2; // stable tie-breaker for canonical MI300X SGLang profile
    }

    if (!best || score > best.score) {
      best = {
        id: p.profile_id,
        score,
        reason: reasons.length > 0 ? reasons.join(' · ') : '默认基准配置匹配',
      };
    }
  }
  return best && best.score > 0
    ? { profileId: best.id, reason: best.reason }
    : { profileId: profiles[0].profile_id, reason: '默认基准配置' };
}

function isLocalPackedEntry(e: PreflightKernelEntry): boolean {
  if (e.index_only === true) return false;
  if (e.has_local_co === false) return false;
  if (typeof e.co_path === 'string' && e.co_path.trim().length > 0) return true;
  if (typeof e.filename === 'string' && /\.(co|hsaco)$/i.test(e.filename.trim())) return true;
  return e.has_local_co === true;
}

export function buildRequiredOpRules(query: PreflightQuery): RequiredOpRule[] {
  const modelL = String(query.model || '').toLowerCase();
  const parL = String(query.parallel || '').toLowerCase();
  const precL = String(query.precision || 'auto').toLowerCase();
  const isMoE =
    modelL.includes('deepseek') ||
    modelL.includes('moe') ||
    modelL.includes('qwen3-235b') ||
    modelL.includes('kimi') ||
    modelL.includes('glm-5') ||
    modelL.includes('mixtral');
  const isMla = modelL.includes('deepseek') || modelL.includes('kimi') || modelL.includes('glm-5');
  const usesEp = parL.includes('ep');
  const isBf16 = precL === 'bf16' || precL === 'fp16';
  const dtypeTag = isBf16 ? 'bf16' : 'fp8';

  const rules: RequiredOpRule[] = [
    {
      op_name: isBf16 ? 'gemm_bf16_proj' : 'gemm_fp8_blockscale',
      role: isBf16 ? 'gemm_bf16' : 'gemm_fp8',
      acceptRoles: isBf16 ? ['gemm_bf16'] : ['gemm_fp8', 'gemm_fp8_skinny'],
      dtype: dtypeTag,
      priority: 'critical',
    },
    {
      op_name: isMla ? 'mla_decode_attention' : 'paged_decode_attention',
      role: isMla ? 'mla_decode' : 'paged_attn',
      acceptRoles: isMla ? ['mla_decode', 'mla_decode_mtp'] : ['paged_attn', 'mla_decode'],
      dtype: dtypeTag,
      priority: 'critical',
    },
    {
      op_name: 'fmha_prefill_attention',
      role: 'fmha_prefill',
      acceptRoles: ['fmha_prefill', 'paged_attn'],
      dtype: dtypeTag,
      priority: 'critical',
    },
    {
      op_name: 'rmsnorm_activation_glue',
      role: 'glue_rmsnorm',
      acceptRoles: ['glue_rmsnorm', 'allreduce_rmsnorm', 'allreduce_rmsnorm_qnt'],
      dtype: 'bf16',
      priority: 'recommended',
    },
    {
      op_name: 'custom_allreduce_comm',
      role: 'comm_allreduce',
      acceptRoles: ['comm_allreduce', 'allreduce_rmsnorm', 'allreduce_rmsnorm_qnt'],
      dtype: 'bf16',
      priority: 'critical',
    },
  ];

  if (isMoE) {
    rules.push({
      op_name: isBf16 ? 'fused_moe_bf16' : 'fused_moe_fp8_stage1_stage2',
      role: isBf16 ? 'fmoe_bf16' : 'fmoe_fp8',
      acceptRoles: isBf16
        ? ['fmoe_bf16', 'fmoe_bf16_s2']
        : ['fmoe_fp8', 'fmoe_fp8_s1', 'fmoe_fp8_s2'],
      dtype: dtypeTag,
      priority: 'critical',
    });
    rules.push({
      op_name: 'moe_topk_router',
      role: 'topk',
      acceptRoles: ['topk', 'glue_moe_align'],
      dtype: 'bf16',
      priority: 'recommended',
    });
    if (usesEp) {
      rules.push({
        op_name: 'mori_ep_dispatch_a2a',
        role: 'mori_comm',
        acceptRoles: ['mori_comm'],
        nameHints: ['dispatch'],
        dtype: dtypeTag,
        priority: 'critical',
      });
      rules.push({
        op_name: 'mori_ep_combine_a2a',
        role: 'mori_comm',
        acceptRoles: ['mori_comm'],
        nameHints: ['combine'],
        dtype: dtypeTag,
        priority: 'critical',
      });
    }
  }

  return rules;
}

export function evaluateImageCatalogCoverage(
  catalog: PreflightCatalogMeta,
  entries: PreflightKernelEntry[],
  query: PreflightQuery,
  profiles: PreflightProfileCandidate[] = []
): ImagePreflightReport {
  const rules = buildRequiredOpRules(query);
  const localEntries = entries.filter(isLocalPackedEntry);
  const packedCounts = catalog.stats?.packed_role_counts || {};
  const missingOps: ImagePreflightMissingOp[] = [];

  for (const rule of rules) {
    let covered = false;
    for (const e of localEntries) {
      const role = String(e.role || '').toLowerCase();
      if (!rule.acceptRoles.includes(role)) continue;
      if (rule.nameHints && rule.nameHints.length > 0) {
        const hay = `${e.name || ''} ${e.kernel_name || ''} ${e.filename || ''} ${e.co_path || ''}`.toLowerCase();
        if (!rule.nameHints.some((h) => hay.includes(h))) continue;
      }
      covered = true;
      break;
    }
    // Fallback to catalog summary packed_role_counts when entries list is empty (e.g. lightweight summary)
    if (!covered && localEntries.length === 0 && !rule.nameHints?.length) {
      covered = rule.acceptRoles.some((r) => Number(packedCounts[r] || 0) > 0);
    }

    if (!covered) {
      const hasIndexOnly = entries.some((e) => {
        const role = String(e.role || '').toLowerCase();
        if (!rule.acceptRoles.includes(role)) return false;
        if (rule.nameHints && rule.nameHints.length > 0) {
          const hay = `${e.name || ''} ${e.kernel_name || ''} ${e.filename || ''}`.toLowerCase();
          return rule.nameHints.some((h) => hay.includes(h));
        }
        return true;
      });
      missingOps.push({
        op_name: rule.op_name,
        role: rule.role,
        dtype: rule.dtype,
        priority: rule.priority,
        reason: hasIndexOnly
          ? 'index_only_no_packed_co'
          : 'missing_co_in_image_catalog',
      });
    }
  }

  const matched = matchProfileForImageCatalog(catalog, profiles);
  const arch = String(query.arch || catalog.gfx_arch || 'gfx942').split('/')[0].trim() || 'gfx942';
  const imgRef = String(catalog.image_ref || DEFAULT_ROCM_IMAGE_REF);
  // Align with Tier-1: L4 workload (l4_workload.json) is the default parameter source;
  // pass l4_workload_file='' to opt out and use --model <query.model> instead.
  const useL4File = query.l4_workload_file !== '';
  const l4Arg = useL4File
    ? ` --from-l4 ${quoteShellArg(query.l4_workload_file || 'l4_workload.json')}` : '';
  const modelArg = !useL4File && query.model
    ? ` --model ${quoteShellArg(query.model)}` : '';
  const tier2Cmd =
    missingOps.length > 0
      ? `python3 hsim_image_ingest.py model-bind --image ${quoteShellArg(imgRef)} --arch ${arch}${modelArg}${l4Arg} --missing-json missing_kernels.json --out tier2_patch_${arch}.tar.gz`
      : '';

  return {
    catalog_id: catalog.catalog_id,
    is_builtin: Boolean(catalog.is_builtin),
    image_ref: imgRef,
    framework: String(catalog.framework || 'sglang'),
    gfx_arch: String(catalog.gfx_arch || 'gfx942'),
    matched_profile_id: matched.profileId,
    matched_profile_reason: matched.reason,
    required_count: rules.length,
    covered_count: rules.length - missingOps.length,
    missing_ops: missingOps,
    tier2_cmd: tier2Cmd,
  };
}

export interface EtaEstimationInput {
  totalElapsedS: number;
  pointElapsedS: number;
  overallPct: number;
  pointPct: number;
  completedPoints: number;
  totalPoints: number;
  completedPointDurationsS: number[];
}

export interface EtaEstimationResult {
  overallPct: number;
  pointElapsedS: number;
  pointEtaS: number | null;
  totalElapsedS: number;
  totalEtaS: number | null;
}

function round1(val: number): number {
  return Math.round(val * 10) / 10;
}

function estimateWarmAvgPointDurationS(validDurs: number[]): number | null {
  if (validDurs.length === 0) return null;
  if (validDurs.length === 1) return validDurs[0];
  // When Point 1 paid cold-start .co/lockstep cache compilation, exclude it if it is
  // dramatically slower than the median of subsequent warm points.
  const tail = validDurs.slice(1).sort((a, b) => a - b);
  const tailMed = tail[Math.floor(tail.length / 2)];
  const sample = validDurs[0] > tailMed * 2.0 ? validDurs.slice(1) : validDurs;
  // Mild recency weighting so later points track current sweep cost closely.
  let wSum = 0;
  let vSum = 0;
  for (let i = 0; i < sample.length; i += 1) {
    const w = 1 + i * 0.25;
    wSum += w;
    vSum += sample[i] * w;
  }
  return wSum > 0 ? vSum / wSum : null;
}

export function computeProgressEta(input: EtaEstimationInput): EtaEstimationResult {
  const totalElapsedS = Math.max(0, round1(input.totalElapsedS));
  const pointElapsedS = Math.max(0, Math.min(totalElapsedS, round1(input.pointElapsedS)));
  const totalPoints = Math.max(1, Math.round(input.totalPoints || 1));
  const completedPoints = Math.max(0, Math.min(totalPoints, Math.round(input.completedPoints || 0)));
  const pointPct = Math.max(0, Math.min(100, input.pointPct || 0));
  const overallPct = Math.max(0, Math.min(100, round1(input.overallPct || 0)));

  const validDurs = input.completedPointDurationsS.filter((d) => Number.isFinite(d) && d > 0.05);
  const warmAvgPointDurS = estimateWarmAvgPointDurationS(validDurs);

  let pointEtaS: number | null = null;
  if (pointPct >= 99.5 || completedPoints >= totalPoints) {
    pointEtaS = 0;
  } else if (warmAvgPointDurS !== null) {
    let estRem: number;
    if (pointElapsedS < warmAvgPointDurS) {
      estRem = warmAvgPointDurS - pointElapsedS;
    } else if (pointPct >= 25) {
      estRem = pointElapsedS * ((100 - pointPct) / pointPct);
    } else {
      estRem = Math.max(1.0, warmAvgPointDurS * Math.max(0.15, (100 - pointPct) / 100));
    }
    pointEtaS = Math.max(0.5, round1(estRem));
  } else if (pointPct >= 20 && pointElapsedS >= 1.0) {
    // Only extrapolate before any completed point once real intra-point progress has passed start.
    const estPointTotal = pointElapsedS / (pointPct / 100);
    pointEtaS = Math.max(0.5, round1(estPointTotal - pointElapsedS));
  }

  let totalEtaS: number | null = null;
  if (overallPct >= 99.5) {
    totalEtaS = 0;
  } else if (pointEtaS !== null) {
    const inProgressSlot = pointPct < 99.5 && completedPoints < totalPoints ? 1 : 0;
    const remainingOtherPoints = Math.max(0, totalPoints - completedPoints - inProgressSlot);
    const perFuturePointS = warmAvgPointDurS ?? Math.max(1.0, (pointElapsedS + pointEtaS) * 0.5);
    const tailS =
      overallPct < 88
        ? Math.max(1.0, Math.min(30, perFuturePointS * 0.15))
        : Math.max(0, (100 - overallPct) * 0.15);
    const rawTotal = pointEtaS + remainingOtherPoints * perFuturePointS + tailS;
    // Hard invariant: total remaining ETA can never be less than current point remaining ETA.
    totalEtaS = Math.max(pointEtaS, round1(rawTotal));
  }

  return {
    overallPct,
    pointElapsedS,
    pointEtaS,
    totalElapsedS,
    totalEtaS,
  };
}
