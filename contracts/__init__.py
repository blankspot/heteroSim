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
from .system import (
    VALID_DIE_KINDS,
    VALID_LINK_KINDS,
    VALID_MEM_TARGETS,
    VALID_MEM_KINDS,
    VALID_COLLECTIVES,
    VALID_PROTOCOLS,
    DieSpec,
    LinkSpec,
    SystemTopology,
    ComputeOp,
    ComputeTrace,
    MemRequest,
    MemRequestStream,
    CommOp,
    FabricMessage,
    FabricMessageStream,
    IoPerfReport,
)
from .topology import (
    GPU_ARCH_SPECS, get_arch_spec, build_system_topology,
    load_io_calibration, default_io_cal_path, set_link_failures,
)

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
    "VALID_DIE_KINDS",
    "VALID_LINK_KINDS",
    "VALID_MEM_TARGETS",
    "VALID_MEM_KINDS",
    "VALID_COLLECTIVES",
    "VALID_PROTOCOLS",
    "DieSpec",
    "LinkSpec",
    "SystemTopology",
    "ComputeOp",
    "ComputeTrace",
    "MemRequest",
    "MemRequestStream",
    "CommOp",
    "FabricMessage",
    "FabricMessageStream",
    "IoPerfReport",
    "GPU_ARCH_SPECS",
    "get_arch_spec",
    "build_system_topology",
    "load_io_calibration",
    "default_io_cal_path",
    "set_link_failures",
]
