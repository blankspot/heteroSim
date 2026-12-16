"""Layer 2: AMDGPU .co / ISA extraction, operator cost modeling, and xGMI3 collective simulation."""
from .src.gpu_registry import (
    ARCH_E2E_KERNEL_COUNTS,
    DEFAULT_E2E_CAL,
    GPU_REGISTRY,
    INFERENCEX_REF,
    apply_manifest_to_gpu,
    compute_moe_stage1_ctas,
    default_co_dir,
    default_manifest_path,
    get_gpu_config,
    load_e2e_cal,
    resolve_co_path,
)
from .src.cycle_oracle import KernelSimCache
from .src.fast_oracle import CalibratedAnalyticCache
from .src.operator_engine import create_operator_oracle, default_operator_benchmark_spec, evaluate_operator_suite
from .src.resource_planner import ResourcePlan, detect_host_resources, plan_simulation_resources
from .analyzer import analyze_kernel_cost_report, compare_kernel_modes, format_markdown_report
from .src.l2_io import L2IoEngine, format_io_report_markdown, plan_collective

__all__ = [
    "ARCH_E2E_KERNEL_COUNTS",
    "DEFAULT_E2E_CAL",
    "GPU_REGISTRY",
    "INFERENCEX_REF",
    "apply_manifest_to_gpu",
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
    "evaluate_operator_suite",
    "analyze_kernel_cost_report",
    "compare_kernel_modes",
    "format_markdown_report",
    "L2IoEngine",
    "format_io_report_markdown",
    "plan_collective",
]
