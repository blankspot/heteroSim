export type LayerMode = 'fast' | 'cycle';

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
  total_params_b: number;
  n_routed: number;
  topk: number;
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
  dp_imbalance_ratio: number;
  avg_comm_share_pct: number;
  serving_mode: string;
  exp_mtp_accepted?: number;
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
  reference: string;
  points: ReferencePoint[];
  inter_mape_pct: number;
  tot_mape_pct: number;
}

export interface ApiErrorState {
  message: string;
  details?: string;
}

export interface JobProgress {
  stage: string;
  sim_calls: number;
  cache_hits: number;
  last_kernel?: string;
}

export type AsyncJobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface AsyncJobState<T = unknown> {
  job_id: string;
  kind: 'simulate' | 'compare' | 'alignment';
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
    resource_plan?: ResourcePlanInfo;
    io_topology?: {
      name: string;
      summary: string;
      dies: Record<string, number>;
      links: Record<string, number>;
      source?: string;
    };
    io_topology_error?: string;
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
}

export interface SimulationRequest {
  profile: string;
  model: string;
  gpu: string;
  parallel: string;
  modes: ModuleModes;
  concurrencies: number[];
  isl: number;
  osl: number;
  mtp_k: number;
  mtp_alpha: number;
  prefix_hit_rate: number;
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
