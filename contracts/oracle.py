"""
contracts/oracle.py — Abstract OperatorOracle protocol shared between Layer 2 (kernel_isa)
and Layer 4 (serving).

Any Layer 2 oracle (cycle-mode KernelSimCache, fast-mode CalibratedAnalyticCache,
or an offline replay table) implements this minimal surface so Layer 4 can run
completely decoupled from C++/ISA internals.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class OperatorOracle(Protocol):
    oracle_mode: str
    sim_calls: int
    cache_hits: int

    def run_real_co(
        self,
        arch: str,
        co_name: str,
        ctas: int,
        waves: int,
        loop_iters: int,
        scale_ctas_cap: int = 304,
        sharing_mode: str = "private",
        grid_dim: Optional[Tuple[int, int, int]] = None,
        op_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return dict containing at least {'us': float} for executing an AMDGPU .co operator."""
        ...

    def run_mla_stage1_stage2_persistent(
        self,
        arch: str,
        co_name: str,
        mla_ctas: int,
        waves: int,
        kv_iters: int,
        reduce_bytes: int,
        cus: int = 304,
        grid_dim: Optional[Tuple[int, int, int]] = None,
        op_meta: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Return latency in microseconds for persistent 2-stage MLA decode."""
        ...

    def run_glue_stream(
        self,
        arch: str,
        total_bytes: int,
        valu_per_line: int = 4,
        cus: int = 304,
        tag: str = "glue",
        backend: str = "",
        op_meta: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Return latency in microseconds for a memory-bound glue kernel (RMSNorm/RoPE/Quant)."""
        ...

    def run_operator(
        self,
        arch: str,
        op_type: str,
        params: Optional[Dict[str, Any]] = None,
        backend: str = "",
        cus: int = 304,
    ) -> Dict[str, Any]:
        """Evaluate a catalog operator (activation/norm/rope/kv_cache/quant/indexer/sampling/...).

        Returns dict containing at least {'us': float}; implementations may include 'cycles'.
        """
        ...

    def run_xgmi_comm(
        self,
        multi_arch: str,
        msg_bytes: int,
        mode: str = "allreduce",
        num_gpus: int = 8,
        gpus_per_node: int = 8,
        rdma_bw_gbps: Optional[float] = None,
        rdma_lat_us: Optional[float] = None,
        topk: int = 8,
    ) -> float:
        """Return latency in microseconds for single-node xGMI3 or multi-node xGMI3+RDMA collectives."""
        ...

    def run_collective_io(
        self,
        arch: str,
        msg_bytes: int,
        mode: str = "allreduce",
        num_gpus: int = 8,
        gpus_per_node: int = 8,
        algo: str = "auto",
        compute_us: float = 0.0,
        overlap: bool = False,
        topk: int = 8,
        protocol: str = "auto",
        participants: Optional[list] = None,
        metadata: Optional[Dict[str, Any]] = None,
        fidelity_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate a collective communication op via L2-IO / L1-memio (flow or packet fidelity)."""
        ...

    def run_step_cosim(
        self,
        arch: str,
        compute_tasks: list,
        comm_ops: list,
        num_gpus: int = 8,
        gpus_per_node: int = 8,
    ) -> Dict[str, Any]:
        """Run joint compute + fabric co-simulation for a serving step or TBO overlapped stage."""
        ...
