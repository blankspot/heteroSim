"""Layer 2: AMDGPU .co / ISA extraction, operator cost modeling, and xGMI3 collective simulation."""
from .src.gpu_registry import (
    ARCH_E2E_KERNEL_COUNTS,
    DEFAULT_E2E_CAL,
    GPU_REGISTRY,
    INFERENCEX_REF,
    apply_manifest_to_gpu,
    compute_asset_coverage,
    compute_moe_stage1_ctas,
    default_co_dir,
    default_manifest_path,
    get_gpu_config,
    load_e2e_cal,
    resolve_co_path,
)
from .src.cycle_oracle import KernelSimCache
from .src.fast_oracle import CalibratedAnalyticCache
from .src.operator_engine import (
    create_operator_oracle,
    default_operator_benchmark_spec,
    evaluate_extended_operator_suite,
    evaluate_operator_suite,
    extended_operator_benchmark_spec,
)
from .src.op_catalog import (
    ATOMPluginRegistry,
    OperatorBackendCatalog,
    clear_custom_atom_plugins,
    estimate_operator_work,
    get_backend_traits,
    get_operator_catalog,
    list_atom_plugins,
    list_available_operators,
    list_backends,
    load_operator_catalog,
    register_atom_plugin,
    resolve_operator_backend,
)
from .src.resource_planner import ResourcePlan, detect_host_resources, plan_simulation_resources
from .analyzer import analyze_kernel_cost_report, compare_kernel_modes, format_markdown_report
from .src.l2_io import L2IoEngine, format_io_report_markdown, plan_collective
from .src.cfg_inspector import extract_kernel_cfg
from .src.hsaco_meta import parse_hsaco_metadata
from .src.io_modeling_studio import (
    build_perfetto_trace,
    run_io_cosim_study,
    run_microarch_io_study,
    run_microarch_verification_suite,
)
from .src.mori_megamoe_extractor import (
    build_model_layer_graph,
    load_extracted_image_profiles,
    lookup_flydsl_megamoe_tuning,
)
from .src.dwarf_comm_extractor import load_extracted_real_comm_ir, lower_comm_ir_to_htr
from .src.io_calibration_interfaces import (
    export_astrasim3_workload,
    fit_va_trace_csv,
    parse_rocprof_att_code_json,
    scaleup_b1_b7_template,
    validate_b1_b7_measurements,
)

__all__ = [
    "ARCH_E2E_KERNEL_COUNTS",
    "DEFAULT_E2E_CAL",
    "GPU_REGISTRY",
    "INFERENCEX_REF",
    "apply_manifest_to_gpu",
    "compute_asset_coverage",
    "compute_moe_stage1_ctas",
    "default_co_dir",
    "default_manifest_path",
    "get_gpu_config",
    "load_e2e_cal",
    "resolve_co_path",
    "KernelSimCache",
    "CalibratedAnalyticCache",
    "ResourcePlan",
    "detect_host_resources",
    "plan_simulation_resources",
    "create_operator_oracle",
    "default_operator_benchmark_spec",
    "extended_operator_benchmark_spec",
    "evaluate_operator_suite",
    "evaluate_extended_operator_suite",
    "ATOMPluginRegistry",
    "OperatorBackendCatalog",
    "clear_custom_atom_plugins",
    "estimate_operator_work",
    "get_backend_traits",
    "get_operator_catalog",
    "list_atom_plugins",
    "list_available_operators",
    "list_backends",
    "load_operator_catalog",
    "register_atom_plugin",
    "resolve_operator_backend",
    "analyze_kernel_cost_report",
    "compare_kernel_modes",
    "format_markdown_report",
    "L2IoEngine",
    "format_io_report_markdown",
    "plan_collective",
    "extract_kernel_cfg",
    "parse_hsaco_metadata",
    "run_io_cosim_study",
    "run_microarch_io_study",
    "run_microarch_verification_suite",
    "build_perfetto_trace",
    "load_extracted_image_profiles",
    "lookup_flydsl_megamoe_tuning",
    "build_model_layer_graph",
    "load_extracted_real_comm_ir",
    "lower_comm_ir_to_htr",
    "fit_va_trace_csv",
    "parse_rocprof_att_code_json",
    "scaleup_b1_b7_template",
    "validate_b1_b7_measurements",
    "export_astrasim3_workload",
]
