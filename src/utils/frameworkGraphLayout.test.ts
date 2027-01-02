import assert from 'node:assert/strict';
import test from 'node:test';
import type { FrameworkBundleOpPreview, LayerOperatorTelemetry } from '../types';
import {
  buildCudaHipGraphDiagram,
  buildModelArchitectureDiagram,
  computePyTorchDagLayout,
  enrichOpsWithMultiStreamDag,
  type MultiStreamOpHint,
} from './frameworkGraphLayout';

const SAMPLE_OPS: FrameworkBundleOpPreview[] = [
  {
    op_id: 'moe_00_rmsnorm',
    name: 'pre_attn_rmsnorm',
    op_type: 'glue',
    graph_capture: 'piecewise_graph',
    stream: 'compute_main',
    deps: [],
  },
  {
    op_id: 'moe_01_q_a',
    name: 'q_a_proj',
    op_type: 'gemm',
    co_kernel: 'gemm_fp8_128x128.co',
    graph_capture: 'piecewise_graph',
    stream: 'compute_main',
    deps: ['moe_00_rmsnorm'],
    params: { N: 1536, K: 7168, precision: 'fp8' },
    launch_geometry: {
      grid: [1, 12, 8],
      block: [256, 1, 1],
      threads_per_block: 256,
      total_blocks: 96,
      total_threads: 24576,
      wavefront_size: 64,
      waves_per_block: 4,
      source: 'l3_framework_graph',
    },
  },
  {
    op_id: 'moe_02_mla',
    name: 'mla_attn',
    op_type: 'mla_attn',
    co_kernel: 'mla_a8w8_qh16.co',
    graph_capture: 'eager_split',
    stream: 'compute_main',
    deps: ['moe_01_q_a'],
    params: { heads_local: 128, kv_lora: 512 },
  },
  {
    op_id: 'moe_03_dispatch',
    name: 'mori_ep_dispatch_a2a',
    op_type: 'comm_ep_dispatch',
    graph_capture: 'piecewise_graph',
    stream: 'comm_sdma',
    overlap_group: 'tbo_mb',
    deps: ['moe_02_mla'],
    params: { topk: 8, ngpu: 8 },
  },
  {
    op_id: 'moe_04_shared',
    name: 'shared_expert_gate_up',
    op_type: 'gemm',
    co_kernel: 'gemm_fp8_128x128.co',
    graph_capture: 'piecewise_graph',
    stream: 'compute_main',
    deps: ['moe_02_mla'],
    params: { N: 4096, K: 7168 },
  },
  {
    op_id: 'moe_05_fmoe',
    name: 'aiter_fmoe_stage1',
    op_type: 'fmoe',
    co_kernel: 'fmoe_bf16_pertokenFp8_g1u1.co',
    graph_capture: 'piecewise_graph',
    stream: 'compute_main',
    deps: ['moe_03_dispatch'],
    params: { experts_per_gpu: 32, topk: 8, moe_inter_local: 2048 },
  },
];

const SAMPLE_L2: LayerOperatorTelemetry[] = [
  {
    name: 'qkv_o_proj_decode',
    phase: 'decode',
    op_type: 'gemm',
    role: 'gemm_fp8',
    co_kernel: 'gemm_fp8_128x128.co',
    latency_us: 64.2,
    cycles: 134820,
    flops_gflop: 120,
    hbm_bytes_mb: 85,
    arithmetic_intensity: 1411,
    achieved_tflops: 320,
    achieved_hbm_gbs: 2100,
    compute_util_pct: 42,
    hbm_util_pct: 48,
    l2_hit_pct: 61,
    mall_hit_pct: 74,
    active_waves_per_cu: 12,
    bottleneck: 'hbm',
    l3_op_id: 'moe_01_q_a',
  },
  {
    name: 'mla_decode',
    phase: 'decode',
    op_type: 'attn',
    role: 'mla_decode',
    co_kernel: 'mla_a8w8_qh16.co',
    latency_us: 91.5,
    cycles: 192150,
    flops_gflop: 90,
    hbm_bytes_mb: 160,
    arithmetic_intensity: 562,
    achieved_tflops: 180,
    achieved_hbm_gbs: 3600,
    compute_util_pct: 25,
    hbm_util_pct: 80,
    l2_hit_pct: 40,
    mall_hit_pct: 55,
    active_waves_per_cu: 14,
    bottleneck: 'hbm',
  },
];

test('computePyTorchDagLayout positions parallel branches without overlapping boxes and attaches L2/CFG refs', () => {
  const layout = computePyTorchDagLayout(SAMPLE_OPS, SAMPLE_L2, null, true);
  assert.equal(layout.nodes.length, SAMPLE_OPS.length);
  assert.ok(layout.edges.length >= 5);
  assert.equal(layout.cfgBoundCount, 4);

  // Verify no two nodes overlap
  for (let i = 0; i < layout.nodes.length; i++) {
    for (let j = i + 1; j < layout.nodes.length; j++) {
      const a = layout.nodes[i];
      const b = layout.nodes[j];
      const overlapX = a.x < b.x + b.width && a.x + a.width > b.x;
      const overlapY = a.y < b.y + b.height && a.y + a.height > b.y;
      assert.equal(overlapX && overlapY, false, `Overlap between ${a.name} and ${b.name}`);
    }
  }

  // Parallel fork: dispatch and shared_expert share depth=3 but occupy distinct vertical lanes
  const disp = layout.nodes.find((n) => n.id === 'moe_03_dispatch')!;
  const shared = layout.nodes.find((n) => n.id === 'moe_04_shared')!;
  assert.equal(disp.layer, shared.layer);
  assert.notEqual(disp.lane, shared.lane);

  // Fine-grained cross-reference on q_a_proj
  const qa = layout.nodes.find((n) => n.id === 'moe_01_q_a')!;
  assert.equal(qa.refs.l2LatencyUs, 64.2);
  assert.equal(qa.refs.cfgCoFile, 'gemm_fp8_128x128.co');
  assert.equal(qa.launchGeometry?.source, 'l3_framework_graph');
});

test('buildCudaHipGraphDiagram separates piecewise captured segments, eager attention break, and SDMA overlap', () => {
  const diag = buildCudaHipGraphDiagram(
    SAMPLE_OPS,
    'vllm',
    { hip_graph_mode: 'piecewise', graph_pieces_per_layer: 2, tbo_enabled: true },
    SAMPLE_L2,
    null,
    true
  );
  assert.equal(diag.graphBreakCount, 1);
  assert.equal(diag.overlapOpCount, 1);
  assert.ok(diag.segments.some((s) => s.kind === 'captured'));
  assert.ok(diag.segments.some((s) => s.kind === 'eager_split'));
  assert.ok(diag.segments.some((s) => s.kind === 'sdma_overlap'));
});

test('buildModelArchitectureDiagram constructs Dense + MoE + MTP stages with accurate layer counts', () => {
  const arch = buildModelArchitectureDiagram(
    {
      name: 'DeepSeek-R1-671B',
      H: 7168,
      vocab: 129280,
      dense_layers: 3,
      moe_layers: 58,
      num_layers: 61,
      total_params_b: 671,
      attn_type: 'mla',
      n_heads: 128,
      q_lora: 1536,
      kv_lora: 512,
      qk_rope: 64,
      n_routed: 256,
      n_shared: 1,
      topk: 8,
    },
    {
      hbm_usable_gb: 172,
      weights_per_gpu_gb: 84,
      kv_pool_per_gpu_gb: 76,
      max_tokens_per_gpu: 90000,
      total_cluster_kv_tokens: 720000,
      ep_size: 8,
    },
    { spec_algorithm: 'mtp', spec_num_steps: 2, spec_num_draft_tokens: 3 },
    'ep8',
    SAMPLE_OPS,
    SAMPLE_L2,
    null,
    true
  );
  assert.equal(arch.stages.length, 4); // Embed + Dense(3) + MoE(58) + Output/MTP
  assert.equal(arch.stages[1].repeatCount, 3);
  assert.equal(arch.stages[2].repeatCount, 58);
  assert.ok(arch.stages[3].subBlocks.some((b) => b.id === 'mtp_head'));
});

test('computePyTorchDagLayout separates dispatch vs combine and refuses borrowing mismatched .co onto missing_co ops', () => {
  const ops: FrameworkBundleOpPreview[] = [
    {
      op_id: 'moe_d',
      name: 'mori_ep_dispatch_a2a',
      op_type: 'comm_ep_dispatch',
      co_role: 'mori_comm',
      graph_capture: 'piecewise_graph',
      stream: 'comm_sdma',
      deps: [],
    },
    {
      op_id: 'moe_c',
      name: 'mori_ep_combine_a2a',
      op_type: 'comm_ep_combine',
      co_role: 'mori_comm',
      graph_capture: 'piecewise_graph',
      stream: 'comm_sdma',
      deps: ['moe_d'],
    },
    {
      op_id: 'moe_glue_miss',
      name: 'torch_cat',
      op_type: 'glue',
      co_role: 'glue_stream',
      graph_capture: 'piecewise_graph',
      stream: 'compute_main',
      deps: ['moe_c'],
    },
  ];
  const l2: LayerOperatorTelemetry[] = [
    {
      name: 'mori_ep_dispatch_a2a_decode',
      phase: 'decode',
      op_type: 'comm',
      role: 'mori_ep_dispatch_a2a',
      co_kernel: 'mori_ep_intranode_dispatch_gfx942_jit.co',
      co_symbol: 'EpDispatchIntraNodeKernel_bf16',
      latency_us: 28.4,
      cycles: 59640,
      flops_gflop: 0,
      hbm_bytes_mb: 16,
      arithmetic_intensity: 0,
      achieved_tflops: 0,
      achieved_hbm_gbs: 560,
      compute_util_pct: 0,
      hbm_util_pct: 12,
      l2_hit_pct: 0,
      mall_hit_pct: 0,
      active_waves_per_cu: 4,
      bottleneck: 'comm',
    },
    {
      name: 'mori_ep_combine_a2a_decode',
      phase: 'decode',
      op_type: 'comm',
      role: 'mori_ep_combine_a2a',
      co_kernel: 'mori_ep_intranode_combine_gfx942_jit.co',
      co_symbol: 'EpCombineIntraNodeKernel_bf16_p2p',
      latency_us: 31.9,
      cycles: 66990,
      flops_gflop: 0,
      hbm_bytes_mb: 16,
      arithmetic_intensity: 0,
      achieved_tflops: 0,
      achieved_hbm_gbs: 500,
      compute_util_pct: 0,
      hbm_util_pct: 10,
      l2_hit_pct: 0,
      mall_hit_pct: 0,
      active_waves_per_cu: 4,
      bottleneck: 'comm',
    },
    {
      name: 'glue_rmsnorm_decode',
      phase: 'decode',
      op_type: 'glue',
      role: 'glue_rmsnorm',
      co_kernel: 'rmsnorm_bf16.co',
      latency_us: 4.1,
      cycles: 8610,
      flops_gflop: 0.1,
      hbm_bytes_mb: 2,
      arithmetic_intensity: 50,
      achieved_tflops: 20,
      achieved_hbm_gbs: 480,
      compute_util_pct: 5,
      hbm_util_pct: 9,
      l2_hit_pct: 30,
      mall_hit_pct: 40,
      active_waves_per_cu: 2,
      bottleneck: 'hbm',
    },
  ];
  const ksMatches = [
    {
      op_name: 'torch_cat',
      role: 'glue_stream',
      arch: 'gfx942',
      precision: 'fp8',
      match_tier: 'missing_co' as const,
      score: 0,
      co_filename: '',
      co_path: '',
      co_symbol: '',
      source: '',
      catalog_id: '',
      has_binary: false,
      tile: [0, 0, 0] as [number, number, number],
      reason: 'not found',
    },
  ];
  const layout = computePyTorchDagLayout(ops, l2, null, true, 'decode', ksMatches);
  const disp = layout.nodes.find((n) => n.id === 'moe_d')!;
  const comb = layout.nodes.find((n) => n.id === 'moe_c')!;
  const miss = layout.nodes.find((n) => n.id === 'moe_glue_miss')!;
  assert.equal(disp.refs.cfgCoFile, 'mori_ep_intranode_dispatch_gfx942_jit.co');
  assert.equal(disp.refs.l2LatencyUs, 28.4);
  assert.equal(comb.refs.cfgCoFile, 'mori_ep_intranode_combine_gfx942_jit.co');
  assert.equal(comb.refs.l2LatencyUs, 31.9);
  assert.equal(miss.refs.cfgCoFile, undefined);
});

test('computePyTorchDagLayout reads KernelLockTable directly including ordered multi-kernel MLA', () => {
  const ops: FrameworkBundleOpPreview[] = [
    { op_id: 'op_mla', name: 'mla_core_attention', op_type: 'mla_attn', deps: [] },
    { op_id: 'op_unres', name: 'unmatched_op', op_type: 'glue', deps: ['op_mla'] },
  ];
  const lockTable = {
    schema: 'hsim.kernel_lock.v1',
    catalog_id: 'test_cat',
    gfx_arch: 'gfx942',
    model: 'deepseek-r1-671b',
    parallel: 'ep8',
    allow_unlocked: true,
    m_buckets: [16, 256],
    summary: {
      total_entries: 3,
      unique_phase_ops: 3,
      entry_counts: { exact: 2, unresolved: 1 },
      op_counts: { exact: 2, unresolved: 1 },
      unresolved_ops: ['decode:unmatched_op'],
      policy_ops: [],
      coverage_pct: 66.7,
      locked_ok: false,
      allow_unlocked: true,
    },
    entries: [
      {
        op_name: 'mla_core_attention',
        phase: 'decode',
        m_bucket: 0,
        op_type: 'mla_attn',
        dispatch: { family: 'mla_decode', rule_source: 'dispatch_tables.mla_decode[fp8:qsl1]' },
        kernels: [
          { order: 0, stage: 'metadata', co_file: 'module_mla_metadata_gfx942_fb.co', symbol: 'kn_get_mla_metadata' },
          { order: 1, stage: 'main', co_file: 'mla_a8w8_qh8_qseqlen1_gqaratio8_v1.co', symbol: 'mla_a8w8' },
          { order: 2, stage: 'reduce', co_file: 'module_mla_reduce_gfx942_fb.co', symbol: 'kn_mla_reduce' },
        ],
        resolution: 'exact',
      },
      {
        op_name: 'mla_core_attention',
        phase: 'prefill',
        m_bucket: 0,
        op_type: 'mla_attn',
        dispatch: { family: 'fmha_prefill', rule_source: 'dispatch_tables.fmha_prefill[192:128:bf16]' },
        kernels: [
          { order: 0, stage: 'main', co_file: 'fwd_hd192x128_bf16_rtz.co', symbol: 'fmha_fwd_hd192x128' },
        ],
        resolution: 'exact',
      },
      {
        op_name: 'unmatched_op',
        phase: 'decode',
        m_bucket: 0,
        op_type: 'glue',
        dispatch: { family: 'glue_other' },
        kernels: [],
        resolution: 'unresolved',
      },
    ],
  };

  const decLayout = computePyTorchDagLayout(ops, [], null, true, 'decode', undefined, lockTable);
  const decMla = decLayout.nodes.find((n) => n.id === 'op_mla')!;
  const decUnres = decLayout.nodes.find((n) => n.id === 'op_unres')!;
  assert.equal(decMla.refs.cfgCoFile, 'mla_a8w8_qh8_qseqlen1_gqaratio8_v1.co');
  assert.equal(decMla.refs.lockedKernels?.length, 3);
  assert.equal(decMla.refs.lockResolution, 'exact');
  assert.equal(decUnres.refs.cfgCoFile, undefined);
  assert.equal(decUnres.refs.lockResolution, 'unresolved');

  const pfLayout = computePyTorchDagLayout(ops, [], null, true, 'prefill', undefined, lockTable);
  const pfMla = pfLayout.nodes.find((n) => n.id === 'op_mla')!;
  assert.equal(pfMla.refs.cfgCoFile, 'fwd_hd192x128_bf16_rtz.co');
  assert.equal(pfMla.refs.lockedKernels?.length, 1);
});

test('enrichOpsWithMultiStreamDag forks shared_expert onto alt_shared lane in parallel with routed MoE and joins at torch_add_', () => {
  // Exact symbolic-trace flat order from SGLang DeepSeek-R1 moe_layer_ops (no deps, no stream)
  const flatOps: FrameworkBundleOpPreview[] = [
    { name: 'post_attn_rmsnorm', op_type: 'rmsnorm' },
    { name: 'moe_router_gemm', op_type: 'gemm' },
    { name: 'gate_up_proj_fp8_quant', op_type: 'fp8_quant' },
    { name: 'shared_expert_gate_up_proj', op_type: 'gemm' },
    { name: 'shared_expert_act_swiglu', op_type: 'swiglu' },
    { name: 'down_proj_fp8_quant', op_type: 'fp8_quant' },
    { name: 'shared_expert_down_proj', op_type: 'gemm' },
    { name: 'aiter_biased_grouped_topk', op_type: 'topk' },
    { name: 'experts_fp8_quant', op_type: 'fp8_quant' },
    { name: 'mori_ep_dispatch_a2a', op_type: 'comm_ep_dispatch' },
    { name: 'aiter_fmoe_fp8_stage1', op_type: 'fmoe' },
    { name: 'aiter_fmoe_fp8_stage2', op_type: 'fmoe_s2' },
    { name: 'mori_ep_combine_a2a', op_type: 'comm_ep_combine' },
    { name: 'torch_add_', op_type: 'elemwise_add' },
  ];

  // Case 1: Enrichment via stream_event_graph alone (no lockstep report yet)
  const seg = {
    streams: [{ name: 'main' }, { name: 'comm' }, { name: 'alt_shared' }],
    overlap_summary: { shared_expert_alt_stream: true },
  };
  const enriched = enrichOpsWithMultiStreamDag(flatOps, null, seg);
  const layout = computePyTorchDagLayout(enriched, [], null, true);

  const byName = new Map(layout.nodes.map((n) => [n.name, n]));
  const fork = byName.get('post_attn_rmsnorm')!;
  const router = byName.get('moe_router_gemm')!;
  const shQuant = byName.get('gate_up_proj_fp8_quant')!;
  const shGu = byName.get('shared_expert_gate_up_proj')!;
  const topk = byName.get('aiter_biased_grouped_topk')!;
  const shDown = byName.get('shared_expert_down_proj')!;
  const combine = byName.get('mori_ep_combine_a2a')!;
  const join = byName.get('torch_add_')!;

  // Both branches start at depth = fork.layer + 1 on distinct, non-crossing lanes
  assert.equal(router.layer, fork.layer + 1);
  assert.equal(shQuant.layer, fork.layer + 1);
  assert.equal(router.lane, 0);
  assert.equal(shQuant.lane, 1);
  assert.equal(topk.layer, router.layer + 1);
  assert.equal(shGu.layer, shQuant.layer + 1);
  // Lane stability: routed branch stays on lane 0, alt_shared stays on lane 1 (no wire crossings!)
  assert.equal(topk.lane, 0);
  assert.equal(shGu.lane, 1);
  assert.equal(shDown.stream, 'alt_shared');
  assert.equal(combine.stream, 'comm');
  // Join node waits on BOTH combine and shared_expert_down_proj
  assert.deepEqual(join.deps, [combine.id, shDown.id]);
  assert.equal(join.layer, combine.layer + 1);

  // Case 2: Enrichment via lockstep stream hints (matches completed runs on disk)
  const hints = new Map<number, MultiStreamOpHint>([
    [0, { stream: 'main' }],
    [1, { stream: 'main' }],
    [2, { stream: 'alt_shared' }],
    [3, { stream: 'alt_shared' }],
    [4, { stream: 'alt_shared' }],
    [5, { stream: 'alt_shared' }],
    [6, { stream: 'alt_shared' }],
    [7, { stream: 'main' }],
    [8, { stream: 'main' }],
    [9, { stream: 'comm' }],
    [10, { stream: 'main' }],
    [11, { stream: 'main', isFusedInto: 'aiter_fmoe_fp8_stage1' }],
    [12, { stream: 'comm' }],
    [13, { stream: 'main' }],
  ]);
  const enrichedFromLs = enrichOpsWithMultiStreamDag(flatOps, hints, null);
  const layoutLs = computePyTorchDagLayout(enrichedFromLs, [], null, true);
  const shGuLs = layoutLs.nodes.find((n) => n.name === 'shared_expert_gate_up_proj')!;
  const topkLs = layoutLs.nodes.find((n) => n.name === 'aiter_biased_grouped_topk')!;
  assert.equal(shGuLs.stream, 'alt_shared');
  assert.equal(shGuLs.layer, topkLs.layer);
  assert.equal(shGuLs.lane, 1);
  assert.equal(topkLs.lane, 0);
});

