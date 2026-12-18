import assert from 'node:assert/strict';
import test from 'node:test';
import type { FrameworkBundleOpPreview, LayerOperatorTelemetry } from '../types';
import {
  buildCudaHipGraphDiagram,
  buildModelArchitectureDiagram,
  computePyTorchDagLayout,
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
