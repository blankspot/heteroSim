"""
modules/microarch/python/compute.py — L1-compute submodule (per-die compute pipeline).

Consumes the semantic `ComputeTrace` contract and produces per-die compute timing and
utilization from the physical die topology (`SystemTopology`).  It is deliberately
independent from memory/IO/fabric physics: all data movement is delegated to
`memio.py`, and compute + fabric timelines can be composed via `cosim.py`.

Semantics
---------
- `ComputeOp.flops` is the total FLOPs of the op across all target XCD dies.
  When `die_ids` is empty, the op runs across all XCDs of `op.gpu_index` (full-GPU
  data-parallel shape); when a subset is given, only that subset's aggregate peak
  contributes to the wall duration.
- Ops with a non-empty `group_id` execute concurrently within their group (the group's
  wall duration is the max of its ops); groups/ops without a group execute sequentially
  in trace order.
- `peak_tflops` comes from the architecture preset in `contracts/topology.py`
  (MFMA dense tensor peak per precision) and is derated by `efficiency` (default 0.85)
  to account for wave quantization / issue overheads, matching `fast_oracle.py` usage.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from contracts import ComputeOp, ComputeTrace, SystemTopology


_PREC_ALIASES = {
    "mxfp4": "fp4", "int4": "fp4", "fp16": "fp16", "bf16": "bf16",
    "fp8": "fp8", "int8": "fp8", "fp6": "fp6", "tf32": "tf32",
    "fp32": "fp32", "fp64": "fp64",
}


class ComputeEngine:
    """Per-die compute pipeline model for a `SystemTopology`."""

    def __init__(
        self,
        topology: SystemTopology,
        efficiency: float = 0.85,
        peak_tflops: Optional[Dict[str, float]] = None,
    ):
        self.topology = topology
        self.efficiency = max(1e-6, min(1.0, float(efficiency)))
        arch = (topology.metadata or {}).get("arch_spec", {}) or {}
        self.arch_spec = arch
        self.peak_tflops = dict(peak_tflops or arch.get("compute_peak_tflops", {}) or {})
        self.xcds_by_gpu: Dict[int, List[str]] = {}
        self.die_by_id = {}
        for d in topology.dies_by_kind("xcd"):
            self.xcds_by_gpu.setdefault(int(d.gpu_index), []).append(d.id)
            self.die_by_id[d.id] = d
        for g in self.xcds_by_gpu:
            self.xcds_by_gpu[g].sort()

    def _op_peak_tflops(self, precision: str) -> float:
        p = _PREC_ALIASES.get(str(precision).strip().lower(), str(precision).strip().lower())
        peak = self.peak_tflops.get(p)
        if peak is None:
            # Fallback: treat unknown precision as bf16-equivalent dense peak.
            peak = self.peak_tflops.get("bf16", 0.0)
        return float(peak or 0.0)

    def _eval_op(self, op: ComputeOp) -> Dict[str, Any]:
        target_dies = list(op.die_ids) if op.die_ids else list(self.xcds_by_gpu.get(int(op.gpu_index), []))
        if not target_dies:
            # If topology has no XCD for this GPU, fall back to all XCDs in the system.
            target_dies = sorted(d.id for d in self.topology.dies_by_kind("xcd"))
        flops = op.effective_flops() * int(op.layers) * int(op.repeats)
        if op.duration_us > 0:
            duration_us = float(op.duration_us)
            peak_used = 0.0
        else:
            peak_gpu = self._op_peak_tflops(op.precision)
            n_xcd_gpu = max(1, len(self.xcds_by_gpu.get(int(op.gpu_index), [])))
            # Total FLOPs of op is spread evenly across the selected target dies.
            share = float(len(target_dies)) / float(max(1, n_xcd_gpu))
            peak_effective = peak_gpu * self.efficiency * min(1.0, share) * 1e12
            duration_us = (float(flops) / peak_effective * 1e6) if (peak_effective > 0 and flops > 0) else 0.0
            peak_used = peak_effective / 1e12
        return {
            "op_id": op.op_id,
            "op_type": op.op_type,
            "precision": op.precision,
            "flops": int(flops),
            "duration_us": round(duration_us, 6),
            "peak_tflops_used": round(peak_used, 4),
            "target_dies": target_dies,
            "group_id": op.group_id,
            "gpu_index": int(op.gpu_index),
        }

    def evaluate(self, trace: ComputeTrace) -> Dict[str, Any]:
        """Evaluate compute timeline and per-die busy times for `trace`."""
        per_die_busy = {d.id: 0.0 for d in self.topology.dies_by_kind("xcd")}
        ops_out: List[Dict[str, Any]] = []
        cursor_us = 0.0
        group_buffers: Dict[str, List[Dict[str, Any]]] = {}
        group_order: List[str] = []

        def _flush_group(gid: str):
            nonlocal cursor_us
            items = group_buffers.pop(gid, [])
            if not items:
                return
            g_start = cursor_us
            g_dur = max(x["duration_us"] for x in items)
            for x in items:
                x["start_us"] = round(g_start, 6)
                x["end_us"] = round(g_start + x["duration_us"], 6)
                for d in x["target_dies"]:
                    if d in per_die_busy:
                        per_die_busy[d] += x["duration_us"]
                ops_out.append(x)
            cursor_us += g_dur

        for op in trace.ops:
            ev = self._eval_op(op)
            if op.group_id:
                if op.group_id not in group_buffers:
                    group_buffers[op.group_id] = []
                    group_order.append(op.group_id)
                group_buffers[op.group_id].append(ev)
            else:
                # Flush prior groups before a standalone sequential op.
                while group_order:
                    _flush_group(group_order.pop(0))
                ev["start_us"] = round(cursor_us, 6)
                ev["end_us"] = round(cursor_us + ev["duration_us"], 6)
                for d in ev["target_dies"]:
                    if d in per_die_busy:
                        per_die_busy[d] += ev["duration_us"]
                ops_out.append(ev)
                cursor_us += ev["duration_us"]
        while group_order:
            _flush_group(group_order.pop(0))

        wall_us = cursor_us
        xcd_dies = self.topology.dies_by_kind("xcd")
        xcd_per_gpu: Dict[int, int] = {}
        for d in xcd_dies:
            xcd_per_gpu[int(d.gpu_index)] = xcd_per_gpu.get(int(d.gpu_index), 0) + 1
        die_metrics = []
        for d in xcd_dies:
            busy = per_die_busy.get(d.id, 0.0)
            # Per-GPU wall is total wall (all dies run the same trace in parallel per GPU).
            util = (busy / wall_us * 100.0) if wall_us > 0 else 0.0
            die_metrics.append({
                "die_id": d.id,
                "kind": "xcd",
                "gpu_index": int(d.gpu_index),
                "busy_us": round(busy, 6),
                "compute_util_pct": round(min(100.0, util), 2),
            })
        die_metrics.sort(key=lambda x: (-x["busy_us"], x["die_id"]))
        total_flops = sum(x["flops"] for x in ops_out)
        return {
            "engine": "l1-compute",
            "total_us": round(wall_us, 6),
            "compute_us": round(wall_us, 6),
            "efficiency": self.efficiency,
            "total_flops": int(total_flops),
            "achieved_tflops": round((total_flops / (wall_us * 1e6)) if wall_us > 0 else 0.0, 3),
            "ops": ops_out,
            "die_metrics": die_metrics,
            "metadata": {
                "gpu_arch": self.topology.gpu_arch,
                "gpus": self.topology.gpus,
                "peak_tflops": self.peak_tflops,
            },
        }


def run_compute_trace(trace: ComputeTrace, topology: SystemTopology, **kwargs) -> Dict[str, Any]:
    """Convenience entrypoint: evaluate a `ComputeTrace` on `topology`."""
    return ComputeEngine(topology, **kwargs).evaluate(trace)


__all__ = ["ComputeEngine", "run_compute_trace"]
