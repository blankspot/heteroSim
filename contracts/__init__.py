"""
contracts — Shared, versioned data contracts and interfaces between HeteroSim-GPU's
4 architectural stack modules (microarch, kernel_isa, framework_graph, serving)
and the top-level orchestrator.

Zero dependencies on any module implementation.
"""
from .schemas import (
    SCHEMA_VERSION,
    VALID_MODES,
    validate_mode,
    TraceJob,
    MicroarchMetrics,
    OperatorCostRecord,
    KernelCostReport,
    FrameworkBundle,
    WorkloadSpec,
    ServingMetricsReport,
    ModuleModes,
    PipelineConfig,
    E2EPipelineReport,
)
from .oracle import OperatorOracle

__all__ = [
    "SCHEMA_VERSION",
    "VALID_MODES",
    "validate_mode",
    "TraceJob",
    "MicroarchMetrics",
    "OperatorCostRecord",
    "KernelCostReport",
    "FrameworkBundle",
    "WorkloadSpec",
    "ServingMetricsReport",
    "ModuleModes",
    "PipelineConfig",
    "E2EPipelineReport",
    "OperatorOracle",
]
