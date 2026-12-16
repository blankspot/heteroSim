"""Layer 1: Hardware microarchitecture simulator (CDNA3/CDNA4 C++/CUDA engine + Python runner/analyzer/compute/memio/cosim)."""
from .python.runner import MicroarchRunner, find_binary, find_default_cal_file
from .python.analyzer import analyze_microarch_metrics, compare_microarch_modes
from .python.compute import ComputeEngine, run_compute_trace
from .python.memio import simulate_memio
from .python.cosim import (
    simulate_cosim,
    build_cosim_trace,
    tasks_from_compute_trace,
    format_cosim_markdown,
)

__all__ = [
    "MicroarchRunner",
    "find_binary",
    "find_default_cal_file",
    "analyze_microarch_metrics",
    "compare_microarch_modes",
    "ComputeEngine",
    "run_compute_trace",
    "simulate_memio",
    "simulate_cosim",
    "build_cosim_trace",
    "tasks_from_compute_trace",
    "format_cosim_markdown",
]
