"""Layer 2 IO submodule: collective algorithms, protocol planning and network evaluation."""
from .collectives import plan_collective
from .engine import L2IoEngine, format_io_report_markdown

__all__ = ["plan_collective", "L2IoEngine", "format_io_report_markdown"]
