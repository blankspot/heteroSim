"""Python interface, CLI, and result analyzer for Layer 1 (microarch)."""
from .runner import MicroarchRunner, find_binary, find_default_cal_file
from .analyzer import analyze_microarch_metrics, compare_microarch_modes
from .compute import ComputeEngine, run_compute_trace
from .memio import simulate_memio
from .cosim import simulate_cosim, build_cosim_trace, tasks_from_compute_trace, format_cosim_markdown
from .fabric_topology import build_route_table, write_fabric_topology
from .htr_memio_bridge import evaluate_htr_memio, htr_to_streams, parse_htr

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
    "build_route_table",
    "write_fabric_topology",
    "parse_htr",
    "htr_to_streams",
    "evaluate_htr_memio",
]
