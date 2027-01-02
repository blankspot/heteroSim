export type LayerMode = 'fast' | 'cycle';
export type AccelTier = 'zero_loss' | 'near_lossless';

export interface ExecutionDisclosureEntry {
  schema?: string;
  stage: 'L4' | 'L3' | 'L2' | 'L1' | string;
  code: string;
  kind?: string;
  severity: 'critical' | 'major' | 'info' | string;
  direction?: 'optimistic' | 'pessimistic' | 'uncertain' | string;
  detail: string;
  summary?: string;
  affects?: string[];
  quantification?: Record<string, unknown>;
  source?: string;
}

export interface ExecutionDisclosuresPayload {
  schema?: string;
  count: number;
  stages_disclosed?: string[];
  by_stage?: Record<string, number>;
  by_kind?: Record<string, number>;
  by_severity?: Record<string, number>;
  by_direction?: Record<string, number>;
  g3_sensitivity_envelope?: Record<string, unknown>;
  entries: ExecutionDisclosureEntry[];
}

export interface ImageCatalogV2Summary {
  schema?: string;
  gpu_backend?: string;
  memory_topology: {
    present: boolean;
    regions_count: number;
    domains: string[];
  };
  comm_micro_mechanisms: {
    present: boolean;
    sdma_enabled_default?: boolean;
    sdma_engines_per_gpu?: number;
    sdma_min_bytes_threshold?: number;
    ar_one_to_two_stage_threshold_bytes?: number;
    ar_quick_reduce_threshold_bytes?: number;
    ar_quick_reduce_modes?: string[];
    ll_max_bytes?: number;
    ll128_max_bytes?: number;
  };
  stream_event_graph: {
    present: boolean;
    streams_count: number;
    stream_names: string[];
    nodes_count: number;
    concurrent_pairs_count: number;
    dag_acyclic: boolean;
    overlap_summary: {
      shared_expert_alt_stream?: boolean;
      tbo_enabled?: boolean;
      sbo_enabled?: boolean;
      pd_kv_layer_push?: boolean;
    };
  };
  kernel_geometry_v2: {
    present: boolean;
    count: number;
    waves_nonzero_entries: number;
    agpr_nonzero_entries: number;
    private_bytes_nonzero_entries: number;
    xcd_swizzle_entries: number;
    scheduling_modes: Record<string, number>;
    limiting_factors: Record<string, number>;
  };
  memory_patterns: {
    present: boolean;
    count: number;
    weight_preshuffle_count: number;
    gather_or_moe_count: number;
    kv_or_mla_count: number;
    lds_xor_swizzle_count: number;
    roles_covered: number;
  };
  graph_capture_and_jit: {
    present: boolean;
    capture_mode: string | null;
    capture_buckets_count: number;
    capture_buckets_max: number | null;
    jit_inventory_count: number;
    pad_strategy: string | null;
    fusion_passes?: Record<string, unknown>;
  };
  extraction_disclosures: {
    present: boolean;
    count: number;
  };
  domains_populated: number;
}

export interface ModuleModes {
  framework_graph: LayerMode;
  kernel_isa: LayerMode;
  microarch: LayerMode;
  serving: LayerMode;
}

export interface ProfileEntry {
  profile_id: string;
  framework: string;
  display_name: string;
  scheduler_policy?: string;
  chunked_prefill_size?: number;
  max_running_requests?: number;
  hip_graph_mode?: string;
  kv_block_size?: number;
  gpu_mem_utilization?: number;
  spec_algorithm?: string;
  provenance?: {
    benchmark_suite?: string;
    docker_image?: string;
    framework?: string;
    rocm_version?: string;
    hardware?: string;
    model?: string;
    workload?: string;
    launch_command?: string;
  };
  raw: Record<string, unknown>;
}

export interface ModelSpec {
  id: string;
  name: string;
  attn_type: string;
  num_layers: number;
  dense_layers?: number;
  moe_layers?: number;
  mtp_layer_type?: string;
  total_params_b: number;
  n_routed: number;
  topk: number;
  weight_bytes_per_param?: number;
  weight_precision?: string;
}

export interface GpuSpec {
  id: string;
  name: string;
  gfx_arch: string;
  hbm_gb: number;
  cus: number;
}

export interface PresetConfig {
  id: string;
  label: string;
  modes: ModuleModes;
  description: string;
}

export interface KernelAssetSummary {
  total_co_files: number;
  gfx942_count: number;
  gfx950_count: number;
  other_count: number;
  manifest_exists: boolean;
  sample_files: string[];
}

export interface ResourcePlanInfo {
  detected_cpus: number;
  effective_cpus: number;
  total_mem_gb: number;
  available_mem_gb: number;
  mem_budget_gb: number;
  worker_concurrency: number;
  threads_per_sim: number;
  comm_threads_per_sim: number;
  op_workers: number;
  sweep_workers: number;
  parallel_small_l1_l2?: number;
  parallel_large_l1_l2?: number;
  target_total_threads?: number;
  fidelity?: string;
  mem_known?: boolean;
  mode?: string;
  summary: string;
}

export interface CatalogResponse {
  version: string;
  has_heterosim_cpu: boolean;
  host_resources?: ResourcePlanInfo;
  profiles: ProfileEntry[];
  models: ModelSpec[];
  gpus: GpuSpec[];
  parallels: string[];
  presets: PresetConfig[];
  kernels: KernelAssetSummary;
}

export interface HbmBudget {
  hbm_usable_gb: number;
  weights_per_gpu_gb: number;
  draft_weights_per_gpu_gb?: number;
  activation_and_graph_gb?: number;
  kv_pool_per_gpu_gb: number;
  kv_bytes_per_tok_per_gpu?: number;
  max_tokens_per_gpu: number;
  total_cluster_kv_tokens: number;
  dp_ranks?: number;
  attn_tp_size?: number;
  ep_size?: number;
  moe_tp_size?: number;
}

export interface SweepPoint {
  framework: string;
  workload_mode?: 'closed-loop' | 'open-loop';
  point_label?: string;
  concurrency: number | null;
  qps?: number | null;
  requested_concurrency?: number;
  eff_concurrency: number;
  measured_reqs: number;
  steps: number;
  ttft_p50_ms: number;
  ttft_p90_ms: number;
  ttft_p99_ms: number;
  itl_mean_ms: number;
  itl_p50_ms: number;
  itl_p90_ms?: number;
  itl_p99_ms: number;
  e2e_p50_s: number;
  e2e_p99_s: number;
  goodput_req_s: number;
  interactivity: number;
  out_tok_s_gpu: number;
  tot_tok_s_gpu: number;
  output_tok_s?: number;
  graph_hit_pct: number;
  piecewise_pct: number;
  mixed_step_pct: number;
  host_bound_pct: number;
  preemptions: number;
  recomputed_tokens: number;
  prefix_eviction_misses?: number;
  peak_kv_pct: number;
  max_active_seqs?: number;
  graph_replay_steps?: number;
  eager_fallback_steps?: number;
  dp_imbalance_ratio: number;
  avg_comm_share_pct: number;
  serving_mode: string;
  exp_mtp_accepted?: number;
  workload_bucket?: string;
  workload_bucket_id?: string;
  isl?: number;
  osl?: number;
  slo_pass?: boolean;
  slo_violations?: string[];
  // R-07 PD Disaggregation metrics
  deployment_mode?: 'colocated' | 'pd_disaggregated';
  prefill_instances?: number;
  decode_instances?: number;
  prefill_util?: number;
  kv_rdma_util?: number;
  decode_util?: number;
  bottleneck_stage?: string;
  kv_transfer_mode?: string;
  kv_exposed_ms?: number;
  kv_transfer_exposed_ms?: number;
  cluster_kv_bw_gbs?: number;
}

export interface ReferencePoint {
  concurrency: number;
  ref_interactivity: number;
  sim_interactivity: number;
  inter_err_pct: number;
  ref_tot_tok_s_gpu: number;
  sim_tot_tok_s_gpu: number;
  tot_err_pct: number;
}

export interface ReferenceComparison {
  matched?: boolean;
  reference: string | null;
  points: ReferencePoint[];
  inter_mape_pct: number | null;
  tot_mape_pct: number | null;
  ref_mismatch_reason?: string | null;
}

export interface ApiErrorState {
  message: string;
  details?: string;
}

export interface JobStageLogEntry {
  stage: string;
  at_s: number;
  sim_calls: number;
  cache_hits: number;
  last_kernel?: string;
}

export interface JobProgress {
  stage: string;
  sim_calls: number;
  cache_hits: number;
  last_kernel?: string;
  stage_history?: JobStageLogEntry[];
  recent_kernels?: string[];
  overall_pct?: number;
  point_index?: number;
  total_points?: number;
  completed_points?: number;
  point_config?: string;
  point_pct?: number;
  graph_region?: string;
  point_elapsed_s?: number;
  total_elapsed_s?: number;
  total_eta_s?: number | null;
}

export interface ImagePreflightMissingOp {
  op_name: string;
  role: string;
  dtype: string;
  reason: string;
  priority: 'critical' | 'recommended';
}

export interface ImagePreflightReport {
  catalog_id: string;
  is_builtin: boolean;
  image_ref: string;
  framework: string;
  gfx_arch: string;
  matched_profile_id: string | null;
  matched_profile_reason?: string;
  required_count: number;
  covered_count: number;
  missing_ops: ImagePreflightMissingOp[];
  tier2_cmd?: string;
}

export type CommPhaseCategory =
  | 'compute_pack'
  | 'queue_wait'
  | 'io_flight'
  | 'sync_block'
  | 'overlap_hidden';

export interface CommTimelineSegment {
  id: string;
  label: string;
  category: CommPhaseCategory;
  lane: 'compute' | 'io_queue' | 'sync_block';
  start_us: number;
  end_us: number;
  dur_us: number;
  cycles?: number;
  queue_cycles?: number;
  stall_event_cycles?: number;
  fence_wb_lines?: number;
  remote_bytes?: number;
  detail?: string;
}

export interface CommTimelineRankTrack {
  rank: number;
  node_id: number;
  total_us: number;
  compute_pack_us: number;
  queue_wait_us: number;
  io_flight_us: number;
  sync_block_us: number;
  overlap_hidden_us: number;
  arrival_skew_us: number;
  vc0_queue_cycles?: number;
  vc1_queue_cycles?: number;
  segments: CommTimelineSegment[];
}

export interface CommTimelineFlowEdge {
  id: string;
  from_rank: number;
  to_rank: number;
  start_us: number;
  end_us: number;
  kind: 'collective_send' | 'straggler_wake' | 'rdma_transfer';
  label: string;
}

export interface CommBlockingOpTimeline {
  op_id: string;
  op_name: string;
  protocol: string;
  layer_label?: string;
  total_us: number;
  compute_pack_us: number;
  queue_wait_us: number;
  io_flight_us: number;
  sync_block_us: number;
  overlap_hidden_us: number;
  max_arrival_skew_us: number;
  bottleneck_class: 'link_queue' | 'barrier_skew' | 'fabric_flight' | 'compute_bound';
  bottleneck_summary: string;
  remote_bytes_per_rank: number;
  ranks: CommTimelineRankTrack[];
  flows: CommTimelineFlowEdge[];
  counters?: {
    timestamps_us: number[];
    fabric_bw_gbps: number[];
    queue_depth: number[];
    l2_mall_hit_pct: number[];
  };
}

export interface CommBlockingTimelinePayload {
  schema?: string;
  source: 'stage_4d_io' | 'stage_4e_lockstep';
  hardware_id?: string;
  num_ranks: number;
  operators: CommBlockingOpTimeline[];
}

export type AsyncJobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface AsyncJobState<T = unknown> {
  job_id: string;
  kind: 'simulate' | 'compare' | 'alignment' | 'l1' | 'l2' | 'l3' | 'l4' | 'dryrun_pack';
  status: AsyncJobStatus;
  elapsed_s: number;
  progress: JobProgress;
  result?: T;
  error?: {
    status: number;
    error: string;
    details?: string;
  };
}

export interface E2EPipelineReport {
  modes: ModuleModes;
  config: Record<string, unknown>;
  artifacts?: Record<string, string>;
  stage_timings_s: Record<string, number>;
  framework_summary: {
    mode: string;
    framework: string;
    model: string;
    gpu: string;
    gfx_arch: string;
    parallel: string;
    elapsed_s?: number;
    provenance?: {
      layer_mode?: string;
      profile_source?: string;
      extraction_method?: string;
      graph_method?: string;
      parsed_env_count?: number;
      parsed_launch_overrides?: Record<string, unknown>;
      topology_warnings?: string[];
    };
    hbm_summary: HbmBudget;
    graph_summary: {
      dense_layers: number;
      moe_layers: number;
      dense_layer_op_count: number;
      moe_layer_op_count: number;
      bound_co_ops: number;
      bound_co_coverage_pct: number;
      op_type_counts: Record<string, number>;
      graph_capture_counts?: Record<string, number>;
      overlap_ops?: number;
      topology?: Record<string, unknown>;
      topology_warnings?: string[];
      dag_valid: boolean;
      dag_issues: string[];
    };
    graph_source?: string;
    sim_overrides?: Record<string, unknown>;
    isa_path_manifest?: Record<string, unknown>;
    key_framework_features: Record<string, unknown>;
  };
  kernel_summary: {
    mode: string;
    microarch_mode: string;
    effective_gpu?: string;
    effective_gpus?: number;
    oracle_sim_calls: number;
    oracle_cache_hits: number;
    manifest_path: string;
    manifest_error?: string;
    arch_override_json?: string;
    addrstream_path?: string;
    matrix_buckets_executed?: number;
    resource_plan?: ResourcePlanInfo;
    io_topology?: {
      name: string;
      summary: string;
      dies: Record<string, number>;
      links: Record<string, number>;
      source?: string;
    };
    io_topology_error?: string;
    io_simulation?: {
      io_mode: string;
      io_algo: string;
      enable_cosim: boolean;
      fabric_topology: boolean;
      io_comm_calls: number;
      io_comm_hits: number;
      cosim_calls: number;
      cosim_hits: number;
      exposed_io_us_total: number;
      cosim_overlap_us_total: number;
      top_bottlenecks?: string[];
      last_topology?: string;
    };
    asset_coverage?: {
      real_co_ops: number;
      triton_ops: number;
      synthetic_ops: number;
      total_ops: number;
      real_co_pct: number;
      bound_real_roles: string[];
      missing_roles?: string[];
      synthetic_roles: string[];
      per_role_source?: Record<string, { source: string; file: string; exists: boolean }>;
    };
    calibration_provenance?: {
      measured_count: number;
      estimated_count: number;
      total_fields: number;
      measured_pct: number;
      measured_fields: string[];
      estimated_fields: string[];
      confidence_warning?: string | null;
      sources: Record<string, string>;
    };
    missing_operator_count?: number;
    missing_operators?: Array<{ role: string; op: string; reason?: string; fallback_htr?: string }>;
    cfg_comm_audit?: Array<{
      role: string;
      op: string;
      co_file?: string;
      has_dwarf?: boolean;
      cfg_blocks?: number;
      unresolved_count?: number;
      lds_kib?: number | null;
      launch_resolution?: Record<string, unknown> | null;
    }>;
    microscope?: {
      strict_layer_trace: boolean;
      lockstep_layer_enabled?: boolean;
      point_count: number;
      stage_4b_count: number;
      stage_4c_count: number;
      stage_4d_count: number;
      missing_operator_count: number;
      accounting?: Record<string, unknown>;
      point_labels?: string[];
      errors?: string[];
    };
    microscope_error?: string;
    lockstep_layer?: LockstepLayerSummary;
  };
  serving_report: {
    mode: string;
    framework: string;
    model: string;
    gpu: string;
    parallel: string;
    oracle_mode: string;
    results: SweepPoint[];
    hbm_budget: HbmBudget;
    oracle_calls: number;
    oracle_hits: number;
    elapsed_s: number;
    reference_comparison?: ReferenceComparison | null;
    schema_version?: string;
  };
  total_elapsed_s: number;
  schema_version?: string;
  execution_disclosures?: ExecutionDisclosuresPayload | ExecutionDisclosureEntry[];
}

export type InputSourceMode = 'public' | 'custom';
export type WorkloadMode = 'closed-loop' | 'open-loop';
export type WorkloadDist = 'fixed' | 'inferencex' | 'gamma';
export type PrecisionOption = 'auto' | 'fp8' | 'fp4' | 'mxfp4' | 'int4' | 'bf16' | 'fp16';
export type KvDtypeOption = 'auto' | 'fp8' | 'bf16' | 'fp16';
export type MicroarchBackend = 'cpu';
export type IoModeOption = 'microarch' | 'scalar';
export type DeploymentModeOption = 'colocated' | 'pd_disaggregated';
export type LockstepScopeOption = 'decode' | 'prefill' | 'both';

export interface CustomProfileOverrides {
  base_framework: 'sglang' | 'vllm';
  display_name?: string;
  scheduler_policy: string;
  chunked_prefill_size: number;
  max_running_requests: number;
  hip_graph_mode: string;
  kv_block_size: number;
  gpu_mem_utilization: number;
  kv_high_watermark: number;
  overlap_scheduler: boolean;
  activation_headroom_gb: number;
  eplb_enabled: boolean;
  eplb_num_redundant_experts: number;
  spec_algorithm: string;
  mori_overlap_mode: string;
  host_prep_base_us: number;
  host_hip_graph_us_per_kernel: number;
}

export type GpuIsaFamily = 'cdna3' | 'cdna4' | 'hopper' | 'blackwell' | 'custom';
export type HbmGenOption = 'HBM3' | 'HBM3E' | 'HBM4' | 'GDDR7' | 'Custom';
export type ScaleUpTopology =
  | 'full_mesh'
  | 'nvswitch_full_bisection'
  | 'pod_switch_single_hop'
  | 'pcie_switch_tree'
  | 'ring_2d'
  | 'custom';
export type ScaleUpFlowControl =
  | 'cbfc_llr'
  | 'cbfc_pfc_ecn'
  | 'credit_based'
  | 'best_effort';
export type CollectiveAlgoOption =
  | 'auto'
  | 'ring'
  | 'tree'
  | 'halving_doubling'
  | 'alltoall_direct'
  | 'hierarchical';

export interface CustomGpuMicroarch {
  name: string;
  base_preset: string;
  isa_family: GpuIsaFamily;
  cus: number;
  xcds: number;
  iods: number;
  simds_per_cu: number;
  wave_size: number;
  waves_per_cu: number;
  clock_ghz: number;
  tdp_watts: number;
  vgprs_per_simd: number;
  lds_kb_per_cu: number;
  lds_banks: number;
  l1_kb_per_cu: number;
  l1_lat_cyc: number;
  l1_mshr: number;
  l2_mb_total: number;
  l2_bw_gbps: number;
  l2_lat_cyc: number;
  mall_mb: number;
  mall_bw_gbps: number;
  hbm_gen: HbmGenOption;
  hbm_gb: number;
  hbm_stacks: number;
  hbm_channels: number;
  hbm_peak_gbps: number;
  hbm_stream_eff: number;
  hbm_lat_ns: number;
  bf16_tflops: number;
  fp8_tflops: number;
  fp4_tflops: number;
  native_fp4: boolean;
  sfu_ops_clk_cu: number;
  launch_lat_us: number;
  sdf_lanes: number;
}

export interface IoFabricConfig {
  gpus_per_node: number;
  scale_up_preset: string;
  scale_up_tech: string;
  scale_up_topology: ScaleUpTopology;
  scale_up_links_per_gpu: number;
  scale_up_bw_per_link_gbs: number;
  scale_up_transport_format: string;
  scale_up_flit_bytes: number;
  scale_up_wire_eff: number;
  scale_up_link_lat_ns: number;
  scale_up_switch_lat_ns: number;
  scale_up_credit_kb: number;
  scale_up_flow_control: ScaleUpFlowControl;
  scale_up_packet_loss_rate: number;
  scale_up_retry_lat_us: number;
  scale_out_preset: string;
  scale_out_tech: string;
  scale_out_nics_per_gpu: number;
  scale_out_bw_per_nic_gbs: number;
  scale_out_mtu_bytes: number;
  scale_out_wire_eff: number;
  scale_out_hop_lat_us: number;
  scale_out_switch_lat_us: number;
  scale_out_buffer_mb: number;
  scale_out_credit_kb: number;
  scale_out_packet_loss_rate: number;
  dcqcn_enabled: boolean;
  pfc_enabled: boolean;
  ecn_max_prob: number;
  collective_algo: CollectiveAlgoOption;
  io_fidelity: 'flow' | 'packet';
  comm_compute_overlap: boolean;
}

export interface WorkloadBucket {
  id: string;
  label: string;
  isl: number;
  osl: number;
}

export interface SloTargets {
  enabled: boolean;
  ttft_p99_ms: number;
  itl_mean_ms: number;
  min_interactivity: number;
}

export interface LayerIoProbeBottleneck {
  link_id: string;
  link_type: string;
  utilization_pct: number;
  bytes_mb: number;
  ecn_marks?: number;
  credit_stalls?: number;
}

export interface LayerIoDieMetric {
  die_id: string;
  kind: string;
  gpu_index: number;
  tx_bytes: number;
  rx_bytes: number;
  hbm_bytes: number;
  l2_bytes: number;
  fabric_bytes: number;
}

export interface LayerIoProbeResult {
  collective: string;
  msg_bytes: number;
  gpus: number;
  nodes: number;
  gpus_per_node: number;
  algo: string;
  fidelity: string;
  makespan_us: number;
  exposed_io_us: number;
  overlap_pct: number;
  eff_bw_gbs: number;
  p50_us?: number;
  p99_us?: number;
  total_bytes_moved?: number;
  num_flows?: number;
  num_packets?: number;
  phases_us?: number[];
  phase_names?: string[];
  die_metrics?: LayerIoDieMetric[];
  bottleneck_links?: LayerIoProbeBottleneck[];
  secondary_collective?: {
    collective: string;
    msg_bytes: number;
    algo: string;
    makespan_us: number;
    eff_bw_gbs: number;
    exposed_io_us: number;
  } | null;
  error?: string;
}

export interface LaunchGeometry {
  grid: [number, number, number];
  block: [number, number, number];
  threads_per_block: number;
  total_blocks: number;
  total_threads: number;
  wavefront_size: number;
  waves_per_block: number;
  tile?: number[];
  shared_mem_bytes?: number;
  ref_batch_tokens?: number;
  source: string;
}

export interface LayerOperatorTelemetry {
  name: string;
  phase: 'decode' | 'prefill';
  op_type: string;
  role: string;
  co_kernel: string;
  co_symbol?: string;
  co_catalog_id?: string;
  co_source?: string;
  latency_us: number;
  cycles: number;
  flops_gflop: number;
  hbm_bytes_mb: number;
  arithmetic_intensity: number;
  achieved_tflops: number;
  achieved_hbm_gbs: number;
  compute_util_pct: number;
  hbm_util_pct: number;
  l2_hit_pct: number;
  mall_hit_pct: number;
  active_waves_per_cu: number;
  bottleneck: 'compute' | 'hbm' | 'comm' | 'launch';
  l3_op_id?: string;
  launch_geometry?: LaunchGeometry;
}

export interface LayerPhaseBreakdown {
  step_ms: number;
  gpu_ms: number;
  host_prep_ms: number;
  dispatch_ms: number;
  comm_ms: number;
  dp_sync_ms: number;
  graph_mode: string;
  host_bound: boolean;
  tbo_active: boolean;
  active_exp_local: number;
  per_layer_us: {
    proj: number;
    attn: number;
    ffn: number;
    fmoe_s1: number;
    fmoe_s2: number;
    glue: number;
    comm: number;
    total: number;
  };
  share_pct: {
    proj: number;
    attn: number;
    ffn: number;
    glue: number;
    comm: number;
  };
}

export interface LayerComputeProbeResult {
  schema_version: string;
  elapsed_s: number;
  workload_sample: {
    model: string;
    parallel: string;
    precision: string;
    isl: number;
    osl: number;
    concurrency: number;
    prefill_chunk_tokens: number;
    total_layers: number;
    dense_layers: number;
    moe_layers: number;
  };
  l2_summary: {
    decode: LayerPhaseBreakdown;
    prefill: LayerPhaseBreakdown;
    dominant_decode_bottleneck: string;
    dominant_decode_bottleneck_pct: number;
    launch_geometry_source?: string;
    kernel_store_audit?: KernelStoreAudit;
    operators: LayerOperatorTelemetry[];
  };
  l1_summary: {
    telemetry_source: 'heterosim_cpu' | 'analytic_roofline_memio';
    ridge_flop_per_byte: number;
    peak_tflops: number;
    eff_hbm_gbs: number;
    tdp_watts: number;
    peak_achieved_tflops: number;
    peak_compute_util_pct: number;
    avg_decode_compute_util_pct: number;
    avg_prefill_compute_util_pct: number;
    peak_achieved_hbm_gbs: number;
    peak_hbm_util_pct: number;
    avg_decode_hbm_util_pct: number;
    avg_prefill_hbm_util_pct: number;
    avg_l2_hit_pct: number;
    avg_mall_hit_pct: number;
    avg_active_waves_per_cu: number;
    max_waves_per_cu: number;
    est_decode_power_w: number;
    est_prefill_power_w: number;
    decode_stalls: {
      compute_pipe_pct: number;
      hbm_memory_pct: number;
      fabric_comm_pct: number;
      launch_sync_pct: number;
    };
    prefill_stalls: {
      compute_pipe_pct: number;
      hbm_memory_pct: number;
      fabric_comm_pct: number;
      launch_sync_pct: number;
    };
    cycle_hw_counters?: MicroarchMetricsResult | null;
  };
}

export interface SimTuningParams {
  // L4: MoE routing skew & scheduler control coefficients
  moe_routing_model: 'zipf_eplb' | 'fixed_skew';
  moe_zipf_alpha: number;
  skew_prefill_mean: number;
  skew_decode_mean: number;
  skew_decode_std: number;
  eplb_skew_reduction_factor: number;
  schedule_conservativeness: number;
  init_new_token_ratio: number;
  // L3: Cross-op L2 residency & multi-stream overlap heuristics
  l2_warm_residency_bonus: number;
  multi_stream_overlap_factor: number;
  // L2: Multi-GPU lockstep skew override (0 => inherit L4 routing skew)
  lockstep_skew_factor: number;
  // L1: Single-GPU ISA efficiency calibration multiplier (1.0 => nominal)
  isa_eta_scale: number;
}

export interface SimulationRequest {
  // Overall / System
  input_source: InputSourceMode;
  profile: string;
  model: string;
  gpu: string;
  gpu_arch_mode?: 'preset' | 'custom';
  gpu_preset_id?: string;
  custom_gpu?: CustomGpuMicroarch;
  io_fabric?: IoFabricConfig;
  parallel: string;
  precision: PrecisionOption;
  kv_dtype: KvDtypeOption;
  modes: ModuleModes;
  out_dir_label?: string;
  workload_buckets?: WorkloadBucket[];
  slo_targets?: SloTargets;

  // L3 Framework Graph
  custom_profile?: CustomProfileOverrides;
  launch_cmd: string;
  from_docker: string;
  from_rootfs: string;
  rocprofv3_csv: string;
  sglang_src?: string;
  dryrun_pack_dir?: string;
  enable_pytorch_dryrun: boolean;

  // L2 Kernel ISA & Closed-Loop IO / Co-Sim (R-01, R-05)
  image_catalog_id?: string;
  manifest_path: string;
  cache_json: string;
  io_mode?: IoModeOption;
  io_algo?: string;
  enable_cosim?: boolean;
  fabric_topology?: boolean;
  l2_warm_residency?: boolean;
  multi_stream_overlap?: boolean;
  addrstream_path?: string;
  all_loops?: boolean;
  with_microscope?: boolean;
  strict_layer_trace?: boolean;
  lockstep_layer?: boolean;
  lockstep_gpus?: number;
  lockstep_scope?: LockstepScopeOption;
  lockstep_layers?: string;
  lockstep_addr_trace?: string;
  lockstep_precision?: 'exhaustive' | 'standard';
  lockstep_full_grid?: boolean;
  lockstep_megamoe_fused?: 'auto' | 'on' | 'off';
  allow_unlocked?: boolean;
  drain_tail?: boolean;
  sim_tuning?: Partial<SimTuningParams>;
  batch_tokens?: number;

  // L1 Microarch
  backend: MicroarchBackend;
  cal_file: string;
  no_cal: boolean;
  threads: number;
  workers: number;
  accel_tier?: AccelTier;
  persistent_cache_enabled?: boolean;
  backend_serial?: boolean;
  steady_early_stop?: boolean;
  adaptive_xcd_scale?: 1 | 2 | 4 | 8;
  fast_window_mult?: number;

  // L4 Serving Workload & PD Disaggregation (R-07)
  workload_mode: WorkloadMode;
  deployment_mode?: DeploymentModeOption;
  prefill_instances?: number;
  decode_instances?: number;
  prefill_parallel?: string;
  decode_parallel?: string;
  kv_transfer_mode?: 'layer_pipelined' | 'blocking';
  concurrencies: number[];
  qps: number;
  qps_points?: number[];
  isl: number;
  osl: number;
  num_requests: number;
  warmup_reqs: number | null; // null => auto
  workload_dist: WorkloadDist;
  mtp_k: number;
  mtp_alpha: number;
  prefix_hit_rate: number;
  seed: number;
}

export interface ArtifactEntry {
  name: string;
  rel_path: string;
  abs_path?: string;
  size_bytes: number;
  layer: 'overall' | 'l3' | 'l2' | 'l1' | 'l4';
  description: string;
}

export interface FrameworkBundleOpPreview {
  op_id?: string;
  name: string;
  op_type: string;
  co_role?: string;
  co_kernel?: string;
  bound_co?: boolean;
  bound_prefill_co?: string;
  parallel_scope?: string;
  stream?: string;
  graph_capture?: string;
  overlap_group?: string;
  deps?: string[];
  overlap?: boolean;
  shape_hint?: string;
  params?: Record<string, unknown>;
  launch_geometry?: LaunchGeometry;
  prefill_launch_geometry?: LaunchGeometry;
}

export interface FrameworkBundlePreview {
  mode: string;
  framework: string;
  parallel: string;
  gpu: string;
  gfx_arch: string;
  model_spec: Record<string, unknown>;
  framework_profile: Record<string, unknown>;
  framework_features?: Record<string, unknown>;
  stream_event_graph?: Record<string, unknown>;
  hbm_budget: HbmBudget;
  topology: Record<string, unknown>;
  provenance: Record<string, unknown>;
  dense_layer_ops: FrameworkBundleOpPreview[];
  moe_layer_ops: FrameworkBundleOpPreview[];
  prefill_dense_layer_ops?: FrameworkBundleOpPreview[];
  prefill_moe_layer_ops?: FrameworkBundleOpPreview[];
  tail_ops?: FrameworkBundleOpPreview[];
  mtp_draft_ops?: FrameworkBundleOpPreview[];
  total_dense_ops: number;
  total_moe_ops: number;
  total_tail_ops?: number;
  total_mtp_ops?: number;
}

export interface MicroscopeStage4bItem {
  role: string;
  op: string;
  co_file: string;
  has_dwarf: boolean;
  cfg_blocks: number;
  unresolved_count: number;
  lds_kib?: number | null;
  launch_resolution?: Record<string, unknown> | null;
  cfg_graph_path?: string;
  cfg_trace_path?: string;
  run_l1_sim?: boolean;
  l1_metrics?: {
    cycles: number;
    wall_us: number;
    ipc: number;
    stalls?: Record<string, number>;
  } | null;
  accounting_role?: string;
}

export interface MicroscopeStage4cItem {
  htr_path: string;
  arch: string;
  fidelity: string;
  op?: string;
  role?: string;
  accounting_role?: string;
  baseline?: {
    cycles: number;
    wall_us: number;
    insts: number;
    ctas: number;
    ipc: number;
    stalls?: Record<string, number>;
    fabric_telemetry?: Record<string, unknown>;
  };
  ablations?: Record<
    string,
    { cycles?: number; wall_us?: number; delta_wall_us?: number; error?: string }
  >;
  ablations_excluded_from_baseline?: boolean;
}

export interface MicroscopeStage4dItem {
  hardware_id: string;
  kernel_path: string;
  sim_scale: string;
  fidelity: string;
  simulated_ranks?: number;
  cycles: number;
  wall_us: number;
  stalls?: Record<string, number>;
  bundle_meta?: Record<string, unknown>;
  io_study_path?: string;
  perfetto_path?: string;
  accounting_role?: string;
  comm_blocking_timeline?: CommBlockingTimelinePayload | null;
}

export interface MicroscopePointReport {
  point_context: {
    label: string;
    phase?: string;
    batch_tokens?: number;
    concurrency?: number;
    hidden_dim?: number;
    num_ranks?: number;
    num_experts?: number;
    top_k?: number;
    hardware_id?: string;
    kernel_path?: string;
    transport?: string;
    routing_dist?: string;
    eplb_enabled?: boolean;
    combine_dtype?: string;
    [key: string]: unknown;
  };
  stage_4b: MicroscopeStage4bItem[];
  stage_4c: MicroscopeStage4cItem[];
  stage_4d: MicroscopeStage4dItem | null;
}

export interface LockstepLayerSummary {
  closed_loop?: boolean;
  feedback_mode?: string;
  num_gpus: number;
  num_nodes: number;
  multi_node: boolean;
  phase: string;
  scope: string;
  layers_spec?: string;
  selected_layers_count?: number;
  total_cycles: number;
  total_us: number;
  max_arrival_skew_us: number;
  cross_kernel_cache_hit_rate_pct: number;
  real_co_kernels: number;
  kernel_count: number;
  rocprofv3_overridden_kernels: number;
  l4_lockstep_calls?: number;
  l4_lockstep_hits?: number;
  l4_applied_steps?: number;
  mean_step_delta_pct?: number;
  mean_step_delta_us?: number;
  mean_skew_overhead_us?: number;
  mean_l2_saved_us?: number;
  unified_stage4e_comm?: boolean;
  xcd_io?: CommWindowV3XcdIo | null;
  warp_phases?: CommWindowV3WarpPhase[];
}

export interface CommWindowV3Anchor {
  label: string;
  skew_us: number;
  max_end_rel_us: number;
  finish_tail_us: number;
  host_ms: number;
}

export interface CommWindowV3XcdBucket {
  iod?: number;
  xcd?: number;
  src_iod: number;
  total_reqs: number;
  local_iod_reqs: number;
  cross_iod_reqs: number;
  local_iod_pct: number;
  tx_mb: number;
  avg_hop_us: number;
  avg_iod_queue_us: number;
  total_iod_queue_us: number;
}

export interface CommWindowV3XcdIo {
  enabled: boolean;
  n_iods: number;
  total_reqs: number;
  local_iod_reqs: number;
  cross_iod_reqs: number;
  local_iod_pct: number;
  total_tx_bytes: number;
  avg_hop_us_per_req: number;
  avg_iod_queue_us_per_req: number;
  avg_hop_us_per_gpu?: number;
  avg_iod_queue_us_per_gpu?: number;
  by_iod: CommWindowV3XcdBucket[];
  by_xcd: CommWindowV3XcdBucket[];
}

export interface CommWindowV3WarpPhase {
  role: string;
  avg_dur_us: number;
  max_dur_us: number;
  avg_ev_wait_us: number;
  active_exec_us: number;
  start_us: number;
  end_us: number;
  insts: number;
}

export interface CommWindowV3CatalogProvenance {
  catalog_id?: string | null;
  co_source?: string | null;
  co_source_kind?: string | null;
  launch_source?: string | null;
  launch_detail?: string | null;
  measured_latency_us?: number;
  measured_bandwidth_gbps?: number;
  delta_vs_measured_pct?: number | null;
  ep_variant?: string | null;
  recommended_transport?: string | null;
}

export interface CommWindowV3Surface {
  op_kind: string;
  op_q: string;
  comm_pattern: string;
  num_gpus: number;
  payload_bytes_per_rank: number;
  anchor_count: number;
  fitted_layer_count: number;
  eval_count: number;
  anchors: CommWindowV3Anchor[];
  xcd_io?: CommWindowV3XcdIo | null;
  warp_phases?: CommWindowV3WarpPhase[];
  warp_specialization?: {
    mode?: string;
    raw_waves_per_cta?: number;
    sim_waves_per_cta?: number;
    role_counts?: Record<string, number>;
  };
  cta_reduction?: {
    active?: boolean;
    total_ctas_per_rank?: number;
    sim_ctas_per_rank?: number;
    factor?: number;
  };
  catalog_provenance?: CommWindowV3CatalogProvenance | null;
}

export interface CommWindowV3Report {
  schema?: string;
  enabled: boolean;
  surface_count: number;
  surface_builds: number;
  surface_hits: number;
  total_anchor_runs: number;
  total_fitted_layers: number;
  total_ledger_evals: number;
  last_error?: string;
  surfaces: CommWindowV3Surface[];
}

export interface LockstepKernelSummary {
  index: number;
  name: string;
  role: 'compute' | 'comm' | string;
  stream?: string;
  wait_events?: string[];
  record_events?: string[];
  op_type?: string;
  layer_idx?: number;
  layer_kind?: 'dense' | 'moe' | 'tail' | 'mtp' | string;
  co_source: string;
  binding_mode: string;
  min_start_us: number;
  max_start_us: number;
  arrival_skew_us: number;
  min_end_us: number;
  max_end_us: number;
  finish_skew_us: number;
  min_dur_us: number;
  median_dur_us: number;
  max_dur_us: number;
  l2_hit: number;
  ic_hit: number;
  hbm: number;
  l2_mall_hit_rate_pct: number;
  remote_lines: number;
  stall_event_cycles: number;
  stall_event_us_avg: number;
  lifted_peer_ops: number;
  lifted_signal_ops: number;
  lifted_spin_waits: number;
  payload_bytes_per_rank: number;
}

export interface LockstepKernelGpuRecord {
  kernel_idx: number;
  gpu_id: number;
  start_cycle: number;
  end_cycle: number;
  dur_cycles?: number;
  start_us: number;
  end_us: number;
  launch_overhead_cycles: number;
  insts: number;
  ctas_completed: number;
  l2_hit: number;
  ic_hit: number;
  hbm: number;
  remote: number;
  stall_event: number;
  stall_event_wall?: number;
  ev_wait_start_cycle?: number;
  ev_wait_end_cycle?: number;
  ev_wait_start_us?: number;
  ev_wait_end_us?: number;
  stall_fence?: number;
  stall_vmcnt?: number;
  mfma_busy_cycles?: number;
  l1_hit?: number;
  l1_miss?: number;
  stall_vmem?: number;
  stall_barrier?: number;
  stall_dep?: number;
  stall_mfma?: number;
}

export interface MemClassPerClassStats {
  l2_hit: number;
  l2_miss: number;
  l2_hit_pct: number;
  ic_hit: number;
  ic_miss: number;
  ic_bypass_uc: number;
  ic_hit_pct: number;
  hbm_rd_bytes: number;
  hbm_wr_bytes: number;
  hbm_row_hit: number;
  hbm_row_miss: number;
  hbm_row_hit_pct: number;
  hbm_wr_drain_turns: number;
  hbm_avg_lat_cyc?: number;
  noc_cross_iod_reqs: number;
  noc_queue_cycles: number;
  noc_queue_us?: number;
  xgmi_tx_bytes: number;
}

export interface MemClassTelemetry {
  classes: string[];
  per_class: Record<string, MemClassPerClassStats>;
  l2_evict_matrix: number[][];
  ic_evict_matrix: number[][];
}

export interface LockstepLayerReport {
  schema?: string;
  phase: string;
  scope?: string;
  layers_spec?: string;
  lockstep_precision?: 'exhaustive' | 'standard' | string;
  kv_len?: number;
  selected_layers?: Array<{ index: number; kind: 'dense' | 'moe' | 'tail' | 'mtp' | string }>;
  gpu_arch: string;
  num_gpus: number;
  gpus_per_node: number;
  num_nodes: number;
  multi_node: boolean;
  batch_tokens: number;
  hidden_dim: number;
  fidelity: string;
  freq_ghz: number;
  effective_freq_ghz: number;
  total_cycles: number;
  concurrent_overlap_cycles?: number;
  concurrent_overlap_us?: number;
  total_us: number;
  host_ms: number;
  max_arrival_skew_us: number;
  max_finish_skew_us: number;
  cross_kernel_l2_hits: number;
  cross_kernel_ic_hits: number;
  cross_kernel_cache_hit_rate_pct: number;
  total_l2_hit: number;
  total_ic_hit: number;
  total_hbm: number;
  total_remote_lines: number;
  total_event_wait_cycles: number;
  real_co_kernels: number;
  rocprofv3_overridden_kernels: number;
  kernel_count: number;
  mem_class_telemetry?: MemClassTelemetry | null;
  fabric?: Record<string, unknown> | null;
  topology?: {
    path?: string;
    num_gpus?: number;
    gpus_per_node?: number;
    num_nodes?: number;
    multi_node?: boolean;
    route_count?: number;
  };
  manifest_path?: string;
  report_path?: string;
  perfetto_path?: string;
  kernels: LockstepKernelSummary[];
  records: LockstepKernelGpuRecord[];
  wake_flows?: Array<{
    src_gpu: number;
    dst_gpu: number;
    kernel_idx: number;
    phase?: string;
    wait_start_cycle?: number;
    signal_cycle?: number;
    wake_cycle?: number;
    wait_start_us?: number;
    signal_us?: number;
    wake_us?: number;
  }>;
  phases?: Record<string, LockstepLayerReport>;
  buckets?: LockstepLayerReport[];
  comm_blocking_timeline?: CommBlockingTimelinePayload | null;
  closed_loop?: boolean;
  closed_loop_l4?: {
    enabled?: boolean;
    closed_loop?: boolean;
    scope?: string;
    layers_spec?: string;
    l4_lockstep_calls?: number;
    l4_lockstep_hits?: number;
    l4_applied_steps?: number;
    mean_step_delta_pct?: number;
    mean_step_delta_us?: number;
    mean_skew_overhead_us?: number;
    mean_l2_saved_us?: number;
    mean_heuristic_l2_stripped_us?: number;
    mean_cross_kernel_hit_pct?: number;
    unified_stage4e_comm?: boolean;
  };
  xcd_io?: CommWindowV3XcdIo | null;
  warp_phases?: CommWindowV3WarpPhase[];
}

export interface MicroscopeReport {
  schema?: string;
  strict_layer_trace: boolean;
  lockstep_layer_enabled?: boolean;
  accounting?: Record<string, unknown>;
  missing_operator_count: number;
  missing_operators?: Array<Record<string, unknown>>;
  stage_4b_count: number;
  stage_4c_count: number;
  stage_4d_count: number;
  point_count: number;
  points: MicroscopePointReport[];
  lockstep_layer?: LockstepLayerReport | null;
  errors?: string[];
  report_path?: string;
}

export interface SimulationRunPayload {
  report: E2EPipelineReport;
  markdown: string;
  run_id: string;
  created_at?: string;
  artifact_dir: string;
  artifacts: ArtifactEntry[];
  framework_bundle?: FrameworkBundlePreview | null;
  kernel_lock?: KernelLockTableDto | null;
  layer_io_probe?: LayerIoProbeResult | null;
  layer_compute_probe?: LayerComputeProbeResult | null;
  microscope_report?: MicroscopeReport | null;
  resolved_hw_summary?: {
    gpu_arch_mode: 'preset' | 'custom';
    gpu_preset_id: string;
    native_simulator_gpu: string;
    gpu_spec: CustomGpuMicroarch;
    io_fabric: IoFabricConfig;
    slo_targets?: SloTargets;
    workload_buckets?: WorkloadBucket[];
  };
  cli_command?: string;
  input_source?: InputSourceMode;
  request_snapshot?: Partial<SimulationRequest>;
}

export interface SavedRunSummary {
  run_id: string;
  created_at: string;
  profile: string;
  framework: string;
  model: string;
  gpu: string;
  parallel: string;
  input_source: InputSourceMode | string;
  modes: ModuleModes;
  peak_tot_per_gpu: number;
  peak_interactivity: number;
  min_ttft_p50_ms: number;
  elapsed_s: number;
  num_points: number;
  artifact_dir: string;
  has_payload: boolean;
}

// Standalone Layer Request & Response Contracts (L1 ~ L4)

export type L1TracePreset = 'none' | 'peer_remote' | 'if_atomic' | 'sdma_signal';

export interface L1MicroarchRequest {
  mode: LayerMode;
  arch: string;
  workload: string;
  trace: string;
  trace_preset?: L1TracePreset;
  backend: MicroarchBackend;
  threads: number;
  cal_file: string;
  no_cal: boolean;
  compare_modes: boolean;
  // P0~P3A Topology Fabric, IF Atomic & SDMA options
  fabric_topology_enabled?: boolean;
  fabric_topology_arch?: string;
  fabric_topology_gpus?: number;
  fabric_dcqcn?: boolean;
  fabric_pfc?: boolean;
  atomic_if_exec?: number;
  coarse_granularity?: boolean;
  sdma_doorbell?: number;
  run_htr_memio?: boolean;
  // Z2/Z3 reference & Layer 2 opt-in controllers (default OFF)
  backend_serial?: boolean;
  steady_early_stop?: boolean;
  adaptive_xcd_scale?: 1 | 2 | 4 | 8;
  fast_window_mult?: number;
}

export interface L1FabricLinkTelemetry {
  id: string;
  kind: string;
  bw_gbps: number;
  latency_us: number;
  credit_bytes: number;
  mtu_bytes: number;
  tx_bytes: number;
  packets: number;
  queue_cycles: number;
  max_queue_cycles: number;
  credit_stall_cycles: number;
  ecn_marks: number;
  pfc_frames: number;
  pfc_pause_cycles: number;
}

export interface L1FabricTelemetry {
  topology?: {
    routes: number;
    remote_reqs: number;
    stalled_reqs: number;
    packets: number;
    tx_bytes: number;
    credit_stall_cycles: number;
    queue_cycles: number;
    ecn_marks: number;
    cnp_sent: number;
    pfc_frames: number;
    pfc_pause_cycles: number;
    unrouted: number;
    scoreboard_stall_cycles: number;
    fabric_makespan_cycle: number;
    shared_clock_cycle: number;
  };
  feedback?: {
    remote_reqs: number;
    stalled_reqs: number;
    packets: number;
    tx_bytes: number;
    credit_stall_cycles: number;
    queue_cycles: number;
    scoreboard_stall_cycles: number;
    fabric_makespan_cycle: number;
    shared_clock_cycle: number;
  };
  fabric_atomic?: {
    if_atomic_reqs: number;
    serialize_cycles: number;
    exec_cycles: number;
  };
  atomic?: Record<string, number>;
  events?: Record<string, number>;
  sdma?: Record<string, number>;
  links?: L1FabricLinkTelemetry[];
}

export interface L1HtrMemioResult {
  htr_summary: {
    workgroups: number;
    vmem_ops: number;
    remote_ops: number;
    local_ops: number;
    sdma_ops: number;
    atomics: number;
    system_scope_atomics: number;
    downgraded_atomics: number;
    unsupported_if_atomics: number;
    signal_writes: number;
    truncated: boolean;
  };
  total_us?: number;
  makespan_us?: number;
  eff_bw_gbs?: number;
  total_bytes?: number;
  metadata?: Record<string, unknown>;
}

export interface MicroarchMetricsResult {
  arch: string;
  mode: string;
  cycles: number;
  wall_us: number;
  insts: number;
  ctas: number;
  reqs: number;
  ipc: number;
  l1_hit: number;
  l1_merge: number;
  l1_miss: number;
  l1_bypass: number;
  l2_hit: number;
  l2_merge: number;
  l2_wb: number;
  ic_hit: number;
  hbm: number;
  remote: number;
  utcl1_hit_pct: number;
  utcl2_hit_pct: number;
  sqc_hit_pct: number;
  sl1_hit_pct: number;
  simt_div: number;
  oc_dispatched: number;
  rf_rd_bank_conflicts: number;
  rf_wb_bank_conflicts: number;
  dvfs_freq_ghz: number;
  power_w: number;
  roofline: string;
  stalls: Record<string, number>;
  inst_mix: Record<string, number>;
  host_engine_ms: number;
  elapsed_host_s: number;
  fabric_telemetry?: L1FabricTelemetry;
}

export interface L1StandaloneResponse {
  run_id: string;
  artifact_dir: string;
  artifacts: ArtifactEntry[];
  cli_command: string;
  metrics: MicroarchMetricsResult;
  analysis?: Record<string, unknown>;
  mode_comparison?: Record<string, unknown> | null;
  htr_memio?: L1HtrMemioResult | null;
  generated_trace_rel_path?: string;
  markdown: string;
}

export interface DryRunPackRequest {
  model: string;
  gpu: string;
  gpus: number;
  parallel: string;
  framework: 'sglang' | 'vllm';
  precision: PrecisionOption;
  kv_dtype: KvDtypeOption;
  launch_cmd: string;
  image: string;
  emit_htr: boolean;
  htr_ctas: number;
  htr_waves: number;
  htr_loop_iters: number;
  isa_path: boolean;
}

export interface DryRunPackListItem {
  rel_dir: string;
  generated_at: string;
  framework: string;
  model: string;
  gpu: string;
  gpus: number;
  parallel: string;
  image: string;
  has_isa_path: boolean;
  has_deepseek_exec: boolean;
  has_kernel_registry: boolean;
  htr_count: number;
  elapsed_s: number;
}

export interface DryRunPackRoleEntry {
  role: string;
  bound_co: string;
  exists: boolean;
  ops: string[];
  resolved_path?: string;
  size_bytes?: number;
  precision?: string;
  tile_bm?: number;
  tile_bn?: number;
  tile_bk?: number;
  htr?: string;
  htr_bytes?: number;
  htr_kernel?: string;
  audit?: {
    ok?: boolean;
    vgprs?: number;
    lds_bytes?: number;
    cfg_blocks?: number;
    cfg_loops?: number;
    decoded_pct?: number;
    unk_opcodes?: number;
    mfma_static?: number;
    vmem_static?: number;
  };
  primary_loop?: {
    cfg_loops?: number;
    prim_mfma_count?: number;
    prim_mfma_flops_per_wave?: number;
    prim_k_per_dst?: number;
    prim_unique_dsts?: number;
    prim_exit_guards?: number;
    vgprs?: number;
    agprs?: number;
    lds_bytes?: number;
    mfma_per_iter?: number;
    flops_per_iter_per_wave?: number;
    [key: string]: unknown;
  };
  primary_loop_error?: string;
}

export interface DryRunPackPayload {
  pack_dir: string;
  cli_command?: string;
  docker_available: boolean;
  pack: {
    schema: string;
    generated_at: string;
    elapsed_s: number;
    target: Record<string, unknown>;
    artifacts: Record<string, string>;
    l3: {
      graph_source?: string;
      graph_method?: string;
      graph_structure?: string;
      trace_metadata_only?: boolean;
      aten_probe_ops?: number;
      framework_versions?: Record<string, string>;
      profile_coverage?: {
        extracted_fields?: number;
        total_tracked_fields?: number;
        coverage_pct?: number;
      };
      topology?: Record<string, unknown>;
      hbm_budget?: HbmBudget;
      layer_counts?: Record<string, number>;
      deepseek_exec?: Record<string, unknown> | null;
      sglang_kernels_registry?: Record<string, unknown> | null;
    };
    l2: {
      coverage?: {
        ops_total?: number;
        ops_with_bound_co?: number;
        roles_total?: number;
        roles_with_existing_co?: number;
        roles_with_htr?: number;
      };
      roles?: Record<string, DryRunPackRoleEntry>;
      ops?: Array<Record<string, unknown>>;
    };
    l1?: {
      inputs?: {
        traces?: Record<string, string>;
        [key: string]: unknown;
      };
    };
    isa_path?: {
      error?: string;
      summary?: {
        framework_ops_unique?: number;
        framework_ops_with_htr?: number;
        aten_ops_unique?: number;
        aten_ops_with_htr?: number;
        aux_kernels?: number;
        total_htr?: number;
        mean_decode_pct?: number | null;
        decode_100pct_htr?: number;
        by_backend?: Record<string, number>;
      };
      framework_ops?: Array<Record<string, unknown>>;
      aux_kernels?: Array<Record<string, unknown>>;
      aten_ops?: Array<Record<string, unknown>>;
      gaps?: Array<Record<string, unknown>>;
    } | null;
    gaps?: Array<{ item: string; why: string; how_to_fill: string }>;
  };
  deepseek_exec_info?: Record<string, unknown> | null;
  sglang_kernels_registry?: Record<string, unknown> | null;
  registry_hints?: Record<string, string[]>;
  artifacts: ArtifactEntry[];
  markdown: string;
}

export interface L2KernelRequest {
  sub_engine: 'operators' | 'io_collective';
  // Operator suite fields
  mode: LayerMode;
  microarch_mode: LayerMode;
  gpu: string;
  suite: 'default' | 'extended';
  operator_backend: string;
  manifest_path: string;
  backend: MicroarchBackend;
  threads: number;
  workers: number;
  cal_file: string;
  no_cal: boolean;
  cache_json: string;
  compare_modes: boolean;
  // L2-IO fields
  io_arch: string;
  io_gpus: number;
  io_nodes: number;
  io_gpus_per_node: number;
  io_collective: string;
  io_bytes: string;
  io_algo: string;
  io_protocol: 'auto' | 'xgmi' | 'rdma' | 'hybrid';
  io_fidelity: 'flow' | 'packet';
  io_backend: 'python' | 'cpp' | 'auto';
  io_compute_us: number;
  io_autotune: boolean;
  io_objective: 'latency' | 'throughput' | 'tail' | 'energy' | 'balanced';
}

export interface OperatorCostRecordItem {
  name: string;
  op_type: string;
  arch: string;
  mode: string;
  latency_us: number;
  co_name: string;
  microarch_cycles: number;
  microarch_mode: string;
  params: Record<string, unknown>;
  metadata?: Record<string, unknown>;
}

export interface L2StandaloneResponse {
  sub_engine: 'operators' | 'io_collective';
  run_id: string;
  artifact_dir: string;
  artifacts: ArtifactEntry[];
  cli_command: string;
  report?: {
    gpu: string;
    gfx_arch: string;
    mode: string;
    microarch_mode: string;
    records: OperatorCostRecordItem[];
    sim_calls: number;
    cache_hits: number;
    elapsed_s: number;
    manifest_path: string;
  };
  analysis?: Record<string, unknown>;
  mode_comparison?: Record<string, unknown> | null;
  io_report?: Record<string, unknown>;
  markdown: string;
}

export interface L3FrameworkRequest {
  input_source: InputSourceMode;
  mode: LayerMode;
  profile: string;
  custom_profile?: CustomProfileOverrides;
  model: string;
  gpu: string;
  parallel: string;
  precision: PrecisionOption;
  kv_dtype: KvDtypeOption;
  launch_cmd: string;
  from_docker: string;
  from_rootfs: string;
  rocprofv3_csv: string;
  sglang_src?: string;
  enable_pytorch_dryrun: boolean;
  manifest_path: string;
  compare_modes: boolean;
}

export interface L3StandaloneResponse {
  run_id: string;
  artifact_dir: string;
  bundle_rel_path: string;
  artifacts: ArtifactEntry[];
  cli_command: string;
  bundle: FrameworkBundlePreview | null;
  analysis?: Record<string, unknown>;
  mode_comparison?: Record<string, unknown> | null;
  markdown: string;
}

export interface L4ServingRequest {
  input_source: InputSourceMode;
  mode: LayerMode;
  oracle_mode: LayerMode;
  microarch_mode: LayerMode;
  bundle_path: string; // optional path to L3 FrameworkBundle JSON
  profile: string;
  custom_profile?: CustomProfileOverrides;
  model: string;
  gpu: string;
  parallel: string;
  workload_mode: WorkloadMode;
  concurrencies: number[];
  qps: number;
  isl: number;
  osl: number;
  num_requests: number;
  mtp_k: number;
  mtp_alpha: number;
  prefix_hit_rate: number;
  seed: number;
  compare_modes: boolean;
}

export interface L4StandaloneResponse {
  run_id: string;
  artifact_dir: string;
  artifacts: ArtifactEntry[];
  cli_command: string;
  report: E2EPipelineReport['serving_report'];
  analysis?: Record<string, unknown>;
  mode_comparison?: Record<string, unknown> | null;
  markdown: string;
}

export interface CompareRequest {
  profile: string;
  model: string;
  gpu: string;
  parallel: string;
  concurrencies: number[];
  isl: number;
  osl: number;
  mtp_k?: number;
  mtp_alpha?: number;
  prefix_hit_rate?: number;
  threads?: number;
  workers?: number;
  accel_tier?: AccelTier;
  sglang_src?: string;
  persistent_cache_enabled?: boolean;
  modes_a: ModuleModes;
  modes_b: ModuleModes;
  label_a: string;
  label_b: string;
}

export interface ComparisonRow {
  point_label?: string;
  concurrency?: number | null;
  qps?: number | null;
  a_interactivity: number;
  b_interactivity: number;
  inter_diff_pct: number | null;
  a_tot_tok_s_gpu: number;
  b_tot_tok_s_gpu: number;
  tot_diff_pct: number | null;
  a_ttft_p50_ms: number | null;
  b_ttft_p50_ms: number | null;
}

export interface ComparisonReport {
  label_a: string;
  label_b: string;
  modes_a: ModuleModes;
  modes_b: ModuleModes;
  elapsed_a_s: number;
  elapsed_b_s: number;
  speedup_b_over_a_x: number | null;
  matched_points?: number;
  unmatched_a?: string[];
  unmatched_b?: string[];
  inter_mape_pct: number | null;
  tot_mape_pct: number | null;
  rows: ComparisonRow[];
  markdown?: string;
}

export interface AlignmentReport {
  mode: string;
  elapsed_s: number;
  oracle_sim_calls: number;
  selected_axes?: number[];
  all_axes_selected?: boolean;
  fast_axis2_smoke?: boolean;
  overall_accuracy_ok?: boolean;
  axis0?: {
    axis: string;
    all_passed: boolean;
    accuracy_ok: boolean;
    cases: Array<{
      profile_id: string;
      framework: string;
      parsed_env_count: number;
      parsed_override_count: number;
      matched_profile_fields: number;
      mismatches: Array<{ field: string; extracted: unknown; profile: unknown }>;
      passed: boolean;
    }>;
  };
  axis1?: {
    axis: string;
    monotonic_scaling_ok: boolean;
    interactivity_mape_pct: number;
    tot_per_chip_mape_pct: number;
    worst_point_err_pct?: number;
    point_error_limit_pct?: number;
    point_errors_ok?: boolean;
    accuracy_ok: boolean;
    cases: Array<{
      gpu: string;
      concurrency: number;
      ref_interactivity: number;
      sim_interactivity: number;
      interactivity_err_pct: number;
      ref_tot_per_chip: number;
      sim_tot_per_chip: number;
      tot_per_chip_err_pct: number;
      worst_point_err_pct?: number;
    }>;
  };
  axis2?: {
    axis: string;
    status?: string;
    smoke_only?: boolean;
    crossover_trend_ok: boolean;
    sign_match_ok: boolean;
    worst_abs_err_pp?: number | null;
    abs_err_limit_pp?: number;
    point_errors_ok?: boolean;
    accuracy_note?: string;
    accuracy_ok: boolean;
    cases: Array<{
      workload: string;
      ref_dp8ep8_vs_tp8_pct: number;
      sim_dp8ep8_vs_tp8_pct: number;
      abs_err_pp?: number | null;
      run_concurrency?: number;
      run_isl?: number;
      run_osl?: number;
      ref_concurrency?: number;
      ref_isl?: number;
      ref_osl?: number;
      sign_match: boolean;
      sim_tp8_output_tok_s: number;
      sim_dp8ep8_output_tok_s: number;
      tp8_preemptions: number;
      dep_preemptions: number;
    }>;
  };
  axis3?: {
    axis: string;
    all_monotonic_ok: boolean;
    int4_mape_pct: number;
    int3_mape_pct: number;
    worst_point_err_pct?: number;
    tested_models?: string[];
    skipped_models?: string[];
    total_reference_models?: number;
    coverage_pct?: number;
    full_coverage?: boolean;
    accuracy_ok: boolean;
    cases: Array<{
      model: string;
      ref_int4_speedup: number;
      sim_int4_speedup: number;
      int4_err_pct: number;
      ref_int3_speedup: number;
      sim_int3_speedup: number;
      int3_err_pct: number;
      monotonic_ok: boolean;
    }>;
  };
  axis4?: {
    axis: string;
    all_in_band: boolean;
    ref_speedup_band?: [number, number];
    workload?: { isl: number; osl: number; ref_isl: number; ref_osl: number; concurrencies: number[] };
    accuracy_ok: boolean;
    cases: Array<{
      concurrency: number;
      base_output_tok_s: number;
      mtp_output_tok_s: number;
      sim_speedup: number;
      ref_speedup_band: [number, number];
      in_band: boolean;
    }>;
  };
  axis5?: {
    axis: string;
    scaling_ok: boolean;
    c1_err_pct: number;
    c16_err_pct: number;
    scale_err_pct: number;
    accuracy_ok: boolean;
    cases: Array<{
      ref_ratio?: number;
      sim_ratio?: number;
      scale_err_pct?: number;
      sim_c1_out?: number;
      sim_c16_out?: number;
      ref_c1_out?: number;
      ref_c16_out?: number;
      c1_err_pct?: number;
      c16_err_pct?: number;
      sim_unfused_out?: number;
      sim_fused_out?: number;
      fused_gain_pct?: number;
      [key: string]: unknown;
    }>;
  };
  axis6?: {
    axis: string;
    trend_ok: boolean;
    mape_pct: number;
    accuracy_ok: boolean;
    cases: Array<{
      case: string;
      target_interactivity: number;
      ref_tot_per_chip: number;
      sim_tot_per_chip: number;
      err_pct: number;
    }>;
  };
  axis7?: {
    axis: string;
    trend_ok: boolean;
    fp4_fp8_mape_pct: number;
    accuracy_ok: boolean;
    cases: Array<{
      metric: string;
      ref?: number;
      sim?: number;
      err_pct?: number;
      fp4_vs_fp8_gain_pct?: number;
      ref_gain_pct?: number;
      pd_interactivity?: number;
      coloc_at_50u?: number;
      sim_tpot_reduction_pct?: number;
      ref_tpot_reduction_pct?: number;
      sim_ttft_reduction_pct?: number;
      ref_ttft_reduction_pct?: number;
    }>;
  };
}

// L2/L1 Control Flow Graph (CFG) Inspector Types

export type CfgEdgeKind = 'fallthrough' | 'uncond' | 'loop_back' | 'branch_taken' | 'exit_guard';

export type CfgFilterMode = 'all' | 'primary_loop' | 'hot_path';

export interface KernelCfgOpItem {
  pc: string;
  op: string;
  group: 'MFMA' | 'VMEM' | 'LDS' | 'ALU' | 'SALU' | 'SYNC' | 'CTRL' | 'OTHER';
  detail: string;
  bytes: number;
}

export interface KernelCfgTerminator {
  kind: 'fallthrough' | 'br' | 'cbr_loop' | 'cbr_prob' | 'exit';
  target_label: string;
  target_block_id: string;
  trip: number;
  prob: number;
  is_exit_guard: boolean;
  div: boolean;
  loop_kind?: 'primary_compute' | 'comm_payload' | 'spin_wait' | 'aux_loop' | string;
  trip_source?: string;
}

export interface KernelCfgBlock {
  id: string;
  idx: number;
  label: string;
  aliases: string[];
  start_pc: string;
  end_pc: string;
  start_pc_int: number;
  end_pc_int: number;
  inst_count: number;
  inst_mix: Record<'MFMA' | 'VMEM' | 'LDS' | 'ALU' | 'SALU' | 'SYNC' | 'CTRL' | 'OTHER', number>;
  weighted_cost: number;
  in_primary_loop: boolean;
  is_entry: boolean;
  is_exit: boolean;
  is_loop_header: boolean;
  is_loop_latch: boolean;
  terminator: KernelCfgTerminator;
  sample_ops: KernelCfgOpItem[];
  ops_truncated: boolean;
  est_exec_count: number;
  est_cycle_share_pct: number;
  est_cycles: number;
  semantic_role?: string;
  semantic_title?: string;
  semantic_title_zh?: string;
  semantic_summary?: string;
  semantic_summary_zh?: string;
}

export interface KernelCfgEdge {
  id: string;
  src: string;
  dst: string;
  src_idx: number;
  dst_idx: number;
  kind: CfgEdgeKind;
  label: string;
  prob: number;
  trip: number;
  is_back_edge: boolean;
  est_traversals: number;
  loop_kind?: 'primary_compute' | 'comm_payload' | 'spin_wait' | 'aux_loop' | string;
  trip_source?: string;
}

export interface KernelCfgLoopDiagItem {
  edge_id: string;
  header_id: string;
  header_label: string;
  latch_id: string;
  latch_label: string;
  loop_kind: 'primary_compute' | 'comm_payload' | 'spin_wait' | 'aux_loop' | string;
  trip: number;
  trip_source: string;
  explanation_en: string;
  explanation_zh: string;
}

export interface KernelCfgLoopDiagnostics {
  total_loops: number;
  primary_loops: number;
  spin_wait_loops: number;
  aux_loops: number;
  why_runtime_param_en: string;
  why_runtime_param_zh: string;
  loops: KernelCfgLoopDiagItem[];
}

export interface KernelCfgL1Overlay {
  arch: string;
  fidelity: LayerMode;
  ctas: number;
  waves_per_cta: number;
  cycles: number;
  wall_us: number;
  insts: number;
  reqs: number;
  ipc: number;
  dvfs_freq_ghz: number;
  power_w: number;
  sqc_hit: number;
  sqc_miss: number;
  sqc_pf: number;
  sqc_hit_pct: number;
  sl1_hit: number;
  sl1_miss: number;
  sl1_hit_pct: number;
  simt_div_branches: number;
  l1_hit: number;
  l1_miss: number;
  l2_hit: number;
  hbm: number;
  utcl1_hit_pct: number;
  utcl2_hit_pct: number;
  rf_rd_bank_conflicts: number;
  rf_wb_bank_conflicts: number;
  roofline: string;
  stalls: Record<string, number>;
  inst_mix: Record<string, number>;
  host_engine_ms: number;
  elapsed_host_s: number;
}

export interface CfgKernelListItem {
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
}

export interface CfgKernelCatalogSummary {
  catalog_id: string;
  image_ref: string;
  gfx_arch: string;
  co_count: number;
  has_mori_dispatch: boolean;
  has_mori_combine: boolean;
  mori_co_files: string[];
  mori_ep_variant: string;
}

export interface CfgKernelListResponse {
  items: CfgKernelListItem[];
  catalogs: CfgKernelCatalogSummary[];
  uploaded_co_count: number;
  builtin_co_count: number;
}

export interface KernelCfgData {
  metadata: {
    co_file: string;
    co_path: string;
    kernel_name: string;
    available_kernels?: string[];
    total_available_kernels?: number;
    arch_hint: 'gfx942' | 'gfx950' | 'shared';
    vgprs: number;
    agprs: number;
    sgprs: number;
    lds_bytes: number;
    total_insts: number;
    cfg_blocks: number;
    cfg_edges: number;
    cfg_loops: number;
    cond_branches: number;
    primary_loop_blocks: number;
    primary_loop_insts: number;
    primary_loop_pc: string;
    prim_mfma_count: number;
    prim_exit_guards: number;
    raw_edges: number;
    summary: Record<string, number>;
    loop_diagnostics?: KernelCfgLoopDiagnostics;
    params: {
      loop_iters: number;
      branch_prob: number;
      primary_loop_only: boolean;
      ctas: number;
      waves_per_cta: number;
      arch: string;
      fidelity: LayerMode;
      kernel_filter?: string;
    };
  };
  blocks: KernelCfgBlock[];
  edges: KernelCfgEdge[];
  comm_ir?: CommIrPayload | null;
  l1_overlay: KernelCfgL1Overlay | null;
  l1_error: string | null;
  htr_preview: {
    lines: string[];
    total_lines: number;
    truncated: boolean;
  };
}

export interface KernelCfgRequest {
  co_file: string;
  catalog_id?: string;
  kernel_filter?: string;
  loop_iters: number;
  branch_prob: number;
  primary_loop_only: boolean;
  run_l1_sim: boolean;
  arch: string;
  fidelity: LayerMode;
  ctas: number;
  waves_per_cta: number;
}

export interface KernelCfgResponse {
  run_id: string;
  artifact_dir: string;
  artifacts: ArtifactEntry[];
  cli_command: string;
  cfg: KernelCfgData;
}

// Offline Image Catalog & Decoupled KernelStore Types

export interface KernelStoreEntryDto {
  id: string;
  filename: string;
  arch: string;
  role: string;
  precision: string;
  source: string;
  rel_path?: string;
  has_binary: boolean;
  tile_m: number;
  tile_n: number;
  tile_k: number;
  split_k: boolean;
  head_dim: number;
  q_seqlen: number;
  gqa_ratio: number;
  size_bytes: number;
  sha256?: string;
  symbol?: string;
  catalog_id: string;
}

export interface ImageCatalogSummary {
  schema?: string;
  compat_schemas?: string[];
  gpu_backend?: string;
  pack_kind?: string;
  catalog_id: string;
  image_ref: string;
  image_digest?: string;
  gfx_arch: string;
  pack_mode?: string;
  framework: string;
  versions?: Record<string, string>;
  created_at?: string;
  uploaded_at?: string;
  updated_at?: string;
  server_args_count?: number;
  is_builtin?: boolean;
  extractor_version?: string;
  v2_summary?: ImageCatalogV2Summary;
  model_spec?: Record<string, unknown> | null;
  l4_workload?: Record<string, unknown> | null;
  parallel_binding?: {
    schema?: string;
    gfx_arch?: string;
    requested?: {
      source_precedence?: string[];
      field_sources?: Record<string, string>;
      manual_overrides?: string[];
      topology?: Record<string, unknown>;
      active_parallel_dims?: string[];
      l4_workload?: Record<string, unknown>;
      l4_workload_field_sources?: Record<string, string>;
      l4_workload_source?: string;
      required_co_roles?: string[];
    } | null;
    activated?: {
      gfx_arch?: string;
      packed_co_variant_count?: number;
      activated_by_dim?: Record<string, {
        co_count?: number;
        co_filenames?: string[];
        backends?: string[];
        arch_matched_count?: number;
      }>;
      tuning_rows?: Record<string, number>;
      jit_compiled_co?: Array<Record<string, unknown>>;
      bundle_role_coverage?: Record<string, unknown> | null;
    } | null;
    image_supported?: {
      parallel_dimensions_supported?: Record<string, {
        supported_in_image?: boolean;
        co_variants?: string[];
        server_args_key_count?: number;
      }>;
      collective_primitives?: Record<string, unknown>;
      alltoall_primitive_present?: boolean;
    } | null;
  } | null;
  comm_inventory?: CommInventory | null;
  host_launch_specs?: Record<string, unknown> | null;
  ingest_diagnostics?: {
    rocm_tools?: Record<string, string>;
    mori_so_probes?: Array<Record<string, unknown>>;
    mori_audit?: Record<string, unknown>;
    megamoe_audit?: Record<string, unknown>;
    hipcc_attempts?: Array<Record<string, unknown>>;
    packing_skips?: Record<string, number>;
    skipped_comm_candidates?: Array<Record<string, unknown>>;
    verdict?: string[];
  } | null;
  dryrun_pack?: {
    embedded?: boolean;
    rel_dir?: string;
    files?: string[];
    sim_overrides_keys?: string[];
    has_framework_profile?: boolean;
    has_exec_probe?: boolean;
    has_execution_graph?: boolean;
    has_isa_path?: boolean;
    has_runtime_probe?: boolean;
  } | null;
  last_merge?: {
    merged_at?: string;
    pack_kind?: string;
    added_entries?: number;
    upgraded_binaries?: number;
  };
  stats: {
    total_indexed_kernels: number;
    packed_co_binaries: number;
    packed_co_mb: number;
    registry_ops_count: number;
    role_counts?: Record<string, number>;
    packed_role_counts?: Record<string, number>;
    dwarf_enabled_co?: number;
  };
}

export interface LockedKernelStepDto {
  order: number;
  stage: string;
  co_file: string;
  co_path?: string;
  symbol?: string;
  sha256?: string;
  catalog_id?: string;
  tile?: [number, number, number];
  num_warps?: number;
  num_stages?: number;
}

export interface KernelLockEntryDto {
  op_name: string;
  phase: 'decode' | 'prefill' | 'tail' | 'mtp' | string;
  m_bucket: number;
  op_type: string;
  shape_sig?: string;
  call_site?: Record<string, unknown>;
  dispatch?: Record<string, unknown>;
  kernels: LockedKernelStepDto[];
  resolution: 'exact' | 'nearest_bucket' | 'policy' | 'composite' | 'unresolved' | string;
  disclosure?: string;
  is_composite_layer?: boolean;
  reuses_layer_kind?: string;
}

export interface KernelLockTableDto {
  schema: string;
  catalog_id: string;
  image_ref?: string;
  image_digest?: string;
  gfx_arch: string;
  model: string;
  parallel: string;
  allow_unlocked: boolean;
  m_buckets: number[];
  summary: {
    total_entries: number;
    unique_phase_ops: number;
    entry_counts: Record<string, number>;
    op_counts: Record<string, number>;
    unresolved_ops: string[];
    policy_ops: string[];
    coverage_pct: number;
    locked_ok: boolean;
    allow_unlocked: boolean;
  };
  golden_verification?: {
    present?: boolean;
    checked?: number;
    passed?: number;
    failed?: number;
    pass_rate_pct?: number;
  };
  entries: KernelLockEntryDto[];
}

export interface KernelLookupResultDto {
  op_name: string;
  phase?: string;
  role: string;
  arch: string;
  precision: string;
  match_tier: 'exact_co' | 'policy_co' | 'approx_tile_co' | 'index_only' | 'missing_co';
  resolution?: string;
  score: number;
  co_filename: string;
  co_path?: string;
  co_symbol?: string;
  kernels?: LockedKernelStepDto[];
  source: string;
  catalog_id: string;
  has_binary: boolean;
  tile: [number, number, number];
  reason: string;
}

export interface MissingKernelRequest {
  op_name: string;
  op_type: string;
  role: string;
  precision: string;
  arch: string;
  match_tier: 'approx_tile_co' | 'index_only' | 'missing_co';
  sample_shape: {
    M: number;
    N: number;
    K: number;
    head_dim: number;
  };
  current_fallback: string;
  suggested_source: string;
}

export interface KernelStoreAudit {
  arch: string;
  catalog_id: string;
  image_ref: string;
  store_total_entries: number;
  store_binary_entries: number;
  unique_dag_ops: number;
  counts: {
    exact_co: number;
    policy_co?: number;
    approx_tile_co: number;
    index_only: number;
    missing_co: number;
  };
  real_binary_coverage_pct: number;
  exact_coverage_pct: number;
  matches: KernelLookupResultDto[];
  missing_requests: MissingKernelRequest[];
}

// S0 Comm Stack Inventory, S3 Comm IR Annotations, and S4-S7 Unified IO Modeling Types

export interface CommInventoryComponent {
  component: string;
  role: string;
  form: string;
  version_or_commit: string;
  involves_comm: boolean;
  transports: string[];
  extract_method: string;
  confidence: string;
  ep_variant?: string;
  api_hits: string[];
}

export interface CommInventory {
  schema: string;
  components: CommInventoryComponent[];
  init_params?: {
    mori_shmem_static_heap_gb?: number;
    recommended_transport?: string;
    megamoe_detected?: boolean;
    sglang_distributed_api_hits?: string[];
  };
}

export interface CommIrAnnotationDto {
  block_id: string;
  op_index: number;
  opcode: string;
  primitive: string;
  buffer_id: string;
  addr_class: string;
  access_pattern: Record<string, unknown>;
  peer_rank: string;
  sync_id: string;
  req_kind: string;
  scope: string;
  mem_type: string;
  cache_policy: string;
  transport: string;
  coop_scope: string;
  sig_op: string;
  cmp: string;
  epoch_enabled: boolean;
  xcc_id_read: boolean;
  tag: string;
  provenance: string;
  confidence: string;
  bytes_per_wave: number;
}

export interface CommIrPayload {
  schema: string;
  kernel_family: string;
  is_comm_kernel: boolean;
  transport_config: string;
  provenance: string;
  confidence: string;
  has_dwarf: boolean;
  primitive_counts: Record<string, number>;
  wave_role_table: Array<{
    role: string;
    assignment: string;
    waves: string;
    primitives: string[];
    notes: string;
  }>;
  folded_waits: Array<{
    block_id: string;
    sync_id: string;
    cmp: string;
    epoch_enabled: boolean;
    coop_scope: string;
    folded_inst_count: number;
    semantics: string;
  }>;
  annotations: CommIrAnnotationDto[];
  unresolved_mem_ops: Array<{
    block_id: string;
    op_index: number;
    opcode: string;
    detail: string;
    reason: string;
  }>;
  validation: {
    peer_mem_ops_per_wave: number;
    peer_bytes_per_wave: number;
    local_mem_ops_per_wave: number;
    local_bytes_per_wave: number;
    write_through_stores: number;
    wg_fences_barriers: number;
    folded_spin_waits: number;
    unresolved_count: number;
    lds_kib: number;
    co_residency_warning: string;
    write_through_saves_device_release: boolean;
  };
}

export interface IoStudyConfigDto {
  hardware_id: string;
  kernel_path: string;
  phase: 'decode' | 'prefill';
  transport: 'lsa' | 'sdma' | 'gda';
  num_ranks: number;
  num_experts: number;
  top_k: number;
  tokens_per_rank: number;
  hidden_dim: number;
  moe_inter_dim: number;
  dtype: 'fp8' | 'bf16';
  routing_dist: 'uniform' | 'hot_experts' | 'zipf';
  hot_experts_count: number;
  hot_experts_share: number;
  zipf_alpha: number;
  eplb_enabled: boolean;
  redundant_experts: number;
  seed: number;
  va_mode: 'structured' | 'random_offset';
  page_size_kb: number;
  compute_partition: 'SPX' | 'DPX' | 'QPX' | 'CPX';
  memory_partition: 'NPS1' | 'NPS2' | 'NPS4';
  address_port_hash: 'low_bits_baseline' | 'nuna_locality_aware';
  cu_placement: 'round_robin' | 'xcd_striped';
  use_write_through_sync: boolean;
  fuse_shared_expert: boolean;
  bg_kv_gbps: number;
  qos_vc_isolation: boolean;
  engine?: 'analytic' | 'microarch';
  sim_scale?: 'full' | 'hybrid_2rep';
}

export interface IoStudyPayload {
  schema: string;
  config: IoStudyConfigDto;
  hardware: Record<string, unknown> & {
    id: string;
    label: string;
    arch: string;
    iods_per_gpu: number;
    xcds_per_gpu: number;
    lds_kib_per_cu: number;
    inter_gpu_topo: string;
  };
  kernel_meta: {
    label: string;
    milestone: string;
    default_transport: string;
    uses_persistent_wg: boolean;
    description: string;
  };
  routing: {
    distribution: string;
    eplb_enabled: boolean;
    redundant_experts: number;
    logical_experts: number;
    physical_expert_slots: number;
    tokens_per_rank: number;
    top_k: number;
    total_routed_assignments: number;
    remote_assignments: number;
    remote_fraction_pct: number;
    rank_recv_tokens: number[];
    rank_incast_max_mean: number;
    physical_expert_max_mean: number;
    top_hot_experts: Array<{ expert_id: number; tokens: number; replicas: number }>;
    temporal_drift: {
      lag_1_overlap_pct: number;
      lag_100_overlap_pct: number;
      lag_500_overlap_pct: number;
    };
  };
  va_layout: {
    va_mode: string;
    page_size_kb: number;
    compute_partition: string;
    memory_partition: string;
    address_port_hash: string;
    symm_heap_total_gb: number;
    mori_static_heap_gb: number;
    heap_warning: string;
    regions: Array<{
      buffer_id: string;
      base_va: string;
      size_mb: number;
      aligned_across_ranks: boolean;
      cache_policy: string;
    }>;
    hbm_stack_imbalance_max_mean: number;
    cross_iod_traffic_pct: number;
    mall_hit_rate_pct: number;
    unbound_symbols: string[];
  };
  result: {
    total_us: number;
    compute_active_us: number;
    exposed_comm_us: number;
    overlap_ratio_pct: number;
    wire_bytes_per_rank_kb: number;
    eff_fabric_gbps: number;
    fabric_port_util_pct: number;
    sdma_util_pct: number;
    nuna_lat_mult: number;
    nuna_dispersion: number;
    kv_degradation_pct: number;
    stall_breakdown_us: {
      compute_active: number;
      wait_vmcnt: number;
      wait_release_ack: number;
      wait_flag_spin: number;
      wait_credit: number;
      wait_hbm: number;
      wait_inter_iod: number;
      kernel_launch: number;
    };
    latency_summary_us: {
      p50: number;
      p99: number;
      max: number;
    };
    per_tag_latencies: Array<{
      tag: string;
      p50_us: number;
      p99_us: number;
      max_us: number;
      bytes_kb: number;
    }>;
    per_iod_metrics: Array<{
      iod_id: string;
      xcds_attached: number;
      traffic_share_pct: number;
      cross_iod_pct: number;
      mall_hit_pct: number;
      hbm_util_pct: number;
    }>;
    shadow_sync_audit: {
      sync_signals_issued: number;
      sync_waits_resolved: number;
      wait_match_rate_pct: number;
      epoch_transitions: number;
      external_event_ratio_pct: number;
      deadlock_detected: boolean;
      livelock_detected: boolean;
      persistent_wg_count: number;
      waves_per_wg: number;
      lds_kib_used: number;
      lds_kib_limit: number;
      co_residency_blocked: boolean;
    };
  };
  comparisons: Array<{
    label: string;
    kernel_path: string;
    total_us: number;
    exposed_comm_us: number;
    overlap_ratio_pct: number;
    speedup_vs_primary: number;
  }>;
  available_hardware: Array<{ id: string; label: string; arch: string }>;
  available_kernel_paths: Array<{ id: string; label: string; milestone: string }>;
}

export interface IoVerificationPayload {
  schema: string;
  disclaimer: string;
  self_checks: Array<{
    id: string;
    title: string;
    status: 'pass' | 'warn' | 'fail';
    measured: string;
    expectation: string;
  }>;
  public_anchors: Array<{
    id: string;
    reference: string;
    published_trend: string;
    sim_result: string;
    aligned: boolean;
  }>;
  summary: {
    self_checks_passed: number;
    self_checks_total: number;
    anchors_aligned: number;
    anchors_total: number;
  };
}

export interface IoMicroarchResultDto {
  cycles: number;
  wall_us: number;
  insts: number;
  ctas: number;
  reqs: number;
  remote: number;
  l1_hit: number;
  l1_miss: number;
  l2_hit: number;
  l2_wb: number;
  ic_hit: number;
  hbm: number;
  stalls: Record<string, number>;
  fabric_telemetry: {
    fence?: { insts?: number; wb_lines?: number; stall_cycles?: number };
    events?: { waits?: number; wakes?: number; timeouts?: number };
    persistent?: { tickets?: number; tiles?: number };
    qos?: { vc0_queue_cycles?: number; vc1_queue_cycles?: number };
    topology?: { scoreboard_stall_cycles?: number; queue_cycles?: number; credit_stall_cycles?: number };
    [k: string]: unknown;
  };
  bundle_meta: {
    cpu_arch: string;
    num_ranks_simulated: number;
    active_ranks: number[];
    sim_scale: string;
  };
}

export interface IoMicroarchStudyPayload {
  schema: string;
  engine: 'microarch';
  config: IoStudyConfigDto;
  hardware: IoStudyPayload['hardware'];
  kernel_meta: IoStudyPayload['kernel_meta'];
  routing: IoStudyPayload['routing'];
  va_layout: IoStudyPayload['va_layout'];
  result: IoMicroarchResultDto;
}

export interface IoMicroarchVerificationPayload {
  schema: string;
  engine: 'microarch';
  checks: Array<{
    id: string;
    title: string;
    status: 'pass' | 'fail';
    measured: string;
  }>;
  summary: {
    passed: number;
    total: number;
  };
}

export interface IoM0InventoryDto {
  schema: string;
  inventory: Record<string, unknown> | null;
  extracted_profiles_summary: {
    present: boolean;
    source_image?: string;
    source_commits?: Record<string, string>;
    flydsl_dispatch_rules?: number;
    flydsl_combine_rules?: number;
    flydsl_kernel_signatures?: {
      uses_atomic_add_grid_barrier: boolean;
      uses_epoch_formula: boolean;
      has_release_fence: boolean;
      has_acquire_fence: boolean;
    } | null;
    mori_epv2_signatures?: Record<string, unknown> | null;
    dwarf_probe?: Record<string, unknown> | null;
  };
}



