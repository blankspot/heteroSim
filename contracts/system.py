"""
contracts/system.py — Die-aware system topology & L1/L2 compute/IO workload contracts.

These contracts formalize the review-driven split between:
  - L1-compute (per-die compute pipeline)          <- ComputeTrace
  - L1-memio   (per-XCD/IOD memory + fabric + net) <- MemRequestStream / FabricMessageStream
  - L2-compute (operator/kernel semantics)         -> ComputeTrace + MemRequestStream
  - L2-io      (collective / protocol / network)   -> CommOp + FabricMessageStream

Topology boundary is the Die: every component (xcd/iod/nic/switch) is a `DieSpec`
and every physical/logical connection is a `LinkSpec`.  Both L1 and L2 consume the
same versioned `SystemTopology`; L1 never understands operator semantics and L2
never hardcodes GPU/package/scale-out physical parameters.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .schemas import SCHEMA_VERSION, _check_schema_version

VALID_DIE_KINDS = ("xcd", "iod", "nic", "switch")
VALID_LINK_KINDS = ("noc", "die", "xgmi", "pcie", "rdma")
VALID_MEM_TARGETS = ("l2", "hbm", "remote_gpu", "remote_node")
VALID_MEM_KINDS = ("read", "write", "atomic")
VALID_COLLECTIVES = (
    "allreduce", "alltoall", "allgather", "reducescatter", "sendrecv",
    "broadcast", "barrier", "pd_kv_transfer",
)
VALID_PROTOCOLS = ("auto", "xgmi", "rdma", "hybrid", "sdf", "pcie")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class _Item:
    """Base for nested topology / trace items (no per-item schema_version noise)."""

    _NESTED_LIST_FIELDS: Dict[str, Any] = {}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, strict: bool = False):
        if not isinstance(data, dict):
            raise TypeError(f"{cls.__name__}.from_dict expected a dict, got {type(data).__name__}")
        fields = cls.__dataclass_fields__.keys()
        unknown = sorted(k for k in data if k not in fields)
        if unknown and strict:
            raise ValueError(f"{cls.__name__}.from_dict: unknown field(s) {unknown}")
        d = {k: v for k, v in data.items() if k in fields}
        for fname, subcls in cls._NESTED_LIST_FIELDS.items():
            if fname in d and isinstance(d[fname], list):
                d[fname] = [subcls.from_dict(x, strict=strict) if isinstance(x, dict) else x for x in d[fname]]
        obj = cls(**d)
        if strict:
            obj.validate()
        return obj

    def validate(self):
        return self


class _Contract(_Item):
    """Top-level versioned system contract."""

    def to_json(self, path: str) -> str:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")
        return path

    @classmethod
    def from_json(cls, path: str, *, strict: bool = False):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, strict=strict)

    def strict_validate(self):
        self.validate()
        return self

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, strict: bool = False):
        if not isinstance(data, dict):
            raise TypeError(f"{cls.__name__}.from_dict expected a JSON object, got {type(data).__name__}")
        _check_schema_version(cls.__name__, data)
        fields = cls.__dataclass_fields__.keys()
        unknown = sorted(k for k in data if k not in fields)
        if unknown:
            if strict:
                raise ValueError(f"{cls.__name__}.from_dict: unknown field(s) {unknown}")
            warnings.warn(
                f"{cls.__name__}.from_dict: ignoring unknown field(s) {unknown}",
                UserWarning,
                stacklevel=3,
            )
        d = {k: v for k, v in data.items() if k in fields}
        for fname, subcls in cls._NESTED_LIST_FIELDS.items():
            if fname in d and isinstance(d[fname], list):
                d[fname] = [subcls.from_dict(x, strict=strict) if isinstance(x, dict) else x for x in d[fname]]
        obj = cls(**d)
        if strict:
            obj.validate()
        return obj


# ---------------------------------------------------------------------------
# Topology contracts (Die / Link / SystemTopology)
# ---------------------------------------------------------------------------
@dataclass
class DieSpec(_Item):
    """One physical/logical die inside a package or network."""
    id: str
    kind: str                     # xcd | iod | nic | switch
    gpu_index: int = 0            # global GPU index (-1 for shared switches)
    node_id: int = 0
    package_id: str = ""
    cus: int = 0
    l2_slices: int = 0
    hbm_stacks: int = 0
    hbm_channels: int = 0
    memory_gb: float = 0.0
    clock_ghz: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if not str(self.id).strip():
            raise ValueError("DieSpec.id must be non-empty")
        if self.kind not in VALID_DIE_KINDS:
            raise ValueError(f"DieSpec.kind invalid: {self.kind!r}; expected one of {VALID_DIE_KINDS}")
        for name in ("cus", "l2_slices", "hbm_stacks", "hbm_channels"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"DieSpec.{name} must be an int >= 0, got {v!r}")
        if not _is_num(self.memory_gb) or self.memory_gb < 0:
            raise ValueError(f"DieSpec.memory_gb must be >= 0, got {self.memory_gb!r}")
        if not _is_num(self.clock_ghz) or self.clock_ghz < 0:
            raise ValueError(f"DieSpec.clock_ghz must be >= 0, got {self.clock_ghz!r}")
        return self


@dataclass
class LinkSpec(_Item):
    """Directed (or bidirectional) link between two dies.

    `bandwidth_gbps` is raw payload GB/s (10^9 B/s) per direction per lane;
    effective payload bandwidth = bandwidth_gbps * wire_efficiency * count.
    `credit_bytes`: link-layer credit/replay window in bytes (0 = unbounded).
    """
    id: str
    src: str
    dst: str
    kind: str                     # noc | die | xgmi | pcie | rdma
    bandwidth_gbps: float
    latency_us: float
    wire_efficiency: float = 1.0
    mtu_bytes: int = 4096
    credit_bytes: int = 0
    count: int = 1
    bidirectional: bool = True
    protocol: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def effective_bandwidth_gbps(self) -> float:
        return float(self.bandwidth_gbps) * float(self.wire_efficiency) * max(1, int(self.count))

    def validate(self):
        if not str(self.id).strip():
            raise ValueError("LinkSpec.id must be non-empty")
        if not self.src or not self.dst:
            raise ValueError(f"LinkSpec {self.id}: src/dst must be non-empty")
        if self.src == self.dst:
            raise ValueError(f"LinkSpec {self.id}: src and dst must differ")
        if self.kind not in VALID_LINK_KINDS:
            raise ValueError(f"LinkSpec {self.id}: kind invalid {self.kind!r}")
        if not _is_num(self.bandwidth_gbps) or self.bandwidth_gbps <= 0:
            raise ValueError(f"LinkSpec {self.id}: bandwidth_gbps must be > 0")
        if not _is_num(self.latency_us) or self.latency_us < 0:
            raise ValueError(f"LinkSpec {self.id}: latency_us must be >= 0")
        if not _is_num(self.wire_efficiency) or not (0.0 < self.wire_efficiency <= 1.0):
            raise ValueError(f"LinkSpec {self.id}: wire_efficiency must be in (0, 1]")
        if isinstance(self.mtu_bytes, bool) or not isinstance(self.mtu_bytes, int) or self.mtu_bytes <= 0:
            raise ValueError(f"LinkSpec {self.id}: mtu_bytes must be > 0")
        if isinstance(self.credit_bytes, bool) or not isinstance(self.credit_bytes, int) or self.credit_bytes < 0:
            raise ValueError(f"LinkSpec {self.id}: credit_bytes must be >= 0")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            raise ValueError(f"LinkSpec {self.id}: count must be >= 1")
        return self


@dataclass
class SystemTopology(_Contract):
    """Versioned die-aware topology shared by L1-memio and L2-io."""
    name: str
    gpu_arch: str = "mi300x"
    gpus: int = 8
    nodes: int = 1
    gpus_per_node: int = 8
    dies: List[DieSpec] = field(default_factory=list)
    links: List[LinkSpec] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    _NESTED_LIST_FIELDS = {"dies": DieSpec, "links": LinkSpec}

    def validate(self):
        if not str(self.name).strip():
            raise ValueError("SystemTopology.name must be non-empty")
        if isinstance(self.gpus, bool) or not isinstance(self.gpus, int) or self.gpus < 1:
            raise ValueError(f"SystemTopology.gpus must be >= 1, got {self.gpus!r}")
        if isinstance(self.nodes, bool) or not isinstance(self.nodes, int) or self.nodes < 1:
            raise ValueError(f"SystemTopology.nodes must be >= 1, got {self.nodes!r}")
        if isinstance(self.gpus_per_node, bool) or not isinstance(self.gpus_per_node, int) or self.gpus_per_node < 1:
            raise ValueError(f"SystemTopology.gpus_per_node must be >= 1, got {self.gpus_per_node!r}")
        if not self.dies:
            raise ValueError("SystemTopology.dies must be non-empty")
        ids = set()
        for d in self.dies:
            if not isinstance(d, DieSpec):
                raise ValueError(f"SystemTopology.dies contains non-DieSpec: {type(d).__name__}")
            d.validate()
            if d.id in ids:
                raise ValueError(f"Duplicate die id: {d.id}")
            ids.add(d.id)
        if not self.links:
            raise ValueError("SystemTopology.links must be non-empty")
        link_ids = set()
        for ln in self.links:
            if not isinstance(ln, LinkSpec):
                raise ValueError(f"SystemTopology.links contains non-LinkSpec: {type(ln).__name__}")
            ln.validate()
            if ln.id in link_ids:
                raise ValueError(f"Duplicate link id: {ln.id}")
            link_ids.add(ln.id)
            if ln.src not in ids:
                raise ValueError(f"Link {ln.id} references unknown src die {ln.src!r}")
            if ln.dst not in ids:
                raise ValueError(f"Link {ln.id} references unknown dst die {ln.dst!r}")
        return self

    # -- ergonomic helpers --------------------------------------------------
    def die(self, die_id: str) -> DieSpec:
        for d in self.dies:
            if d.id == die_id:
                return d
        raise KeyError(f"Unknown die id {die_id!r}")

    def dies_by_kind(self, kind: str) -> List[DieSpec]:
        return [d for d in self.dies if d.kind == kind]

    def gpu_iod_die(self, gpu_index: int) -> str:
        """Canonical package-level IO die for a GPU (used as GPU fabric endpoint)."""
        cand = [d for d in self.dies if d.kind == "iod" and d.gpu_index == int(gpu_index)]
        if not cand:
            raise KeyError(f"No IOD die for gpu {gpu_index}")
        return cand[0].id

    def gpu_nic_die(self, gpu_index: int, rail: int = 0) -> str:
        cand = [
            d for d in self.dies
            if d.kind == "nic" and d.gpu_index == int(gpu_index) and int(d.metadata.get("rail", 0)) == int(rail)
        ]
        if not cand:
            cand = [d for d in self.dies if d.kind == "nic" and d.gpu_index == int(gpu_index)]
        if not cand:
            raise KeyError(f"No NIC die for gpu {gpu_index} rail {rail}")
        return cand[0].id

    def directed_edges(self) -> List[Dict[str, Any]]:
        """Expand links into directed edges with effective bandwidth/latency for planners."""
        edges: List[Dict[str, Any]] = []
        for ln in self.links:
            base = {
                "link_id": ln.id,
                "kind": ln.kind,
                "bandwidth_gbps": ln.effective_bandwidth_gbps,
                "raw_bandwidth_gbps": float(ln.bandwidth_gbps),
                "latency_us": float(ln.latency_us),
                "wire_efficiency": float(ln.wire_efficiency),
                "mtu_bytes": int(ln.mtu_bytes),
                "credit_bytes": int(ln.credit_bytes),
                "count": int(ln.count),
                "protocol": ln.protocol,
            }
            edges.append({**base, "src": ln.src, "dst": ln.dst})
            if ln.bidirectional:
                edges.append({**base, "src": ln.dst, "dst": ln.src, "link_id": ln.id + "#rev"})
        return edges

    def summary(self) -> str:
        counts: Dict[str, int] = {}
        for d in self.dies:
            counts[d.kind] = counts.get(d.kind, 0) + 1
        lcounts: Dict[str, int] = {}
        for ln in self.links:
            lcounts[ln.kind] = lcounts.get(ln.kind, 0) + 1
        return (
            f"{self.name}: {self.gpus} GPU(s) / {self.nodes} node(s) | dies={counts} | links={lcounts}"
        )


# ---------------------------------------------------------------------------
# L1/L2 compute & IO workload IR
# ---------------------------------------------------------------------------
@dataclass
class ComputeOp(_Item):
    """One compute operation in a per-die compute workload."""
    op_id: str
    op_type: str = "gemm"                # gemm | bmm | mla_decode | fmha_prefill | fmoe | glue | custom
    m: int = 0
    n: int = 0
    k: int = 0
    flops: int = 0                       # explicit FLOPs; 0 => derive from m*n*k*2 for gemm/bmm
    precision: str = "fp8"
    layers: int = 1
    repeats: int = 1
    group_id: str = ""                   # ops in the same group may execute concurrently
    duration_us: float = 0.0             # explicit known duration (bypasses FLOPs/peak); 0 => compute
    die_ids: List[str] = field(default_factory=list)  # target XCD dies; empty => all XCDs of gpu_index
    gpu_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def effective_flops(self) -> int:
        if self.flops > 0:
            return int(self.flops)
        if self.op_type in ("gemm", "bmm", "custom", "fmoe") and self.m > 0 and self.n > 0 and self.k > 0:
            return int(2 * self.m * self.n * self.k)
        return 0

    def validate(self):
        if not str(self.op_id).strip():
            raise ValueError("ComputeOp.op_id must be non-empty")
        if self.flops < 0:
            raise ValueError(f"ComputeOp {self.op_id}: flops must be >= 0")
        if self.layers < 1 or self.repeats < 1:
            raise ValueError(f"ComputeOp {self.op_id}: layers/repeats must be >= 1")
        if not str(self.precision).strip():
            raise ValueError(f"ComputeOp {self.op_id}: precision must be non-empty")
        if self.duration_us < 0:
            raise ValueError(f"ComputeOp {self.op_id}: duration_us must be >= 0")
        return self


@dataclass
class ComputeTrace(_Contract):
    """L2-compute -> L1-compute workload IR (semantics only, no timing physics)."""
    ops: List[ComputeOp] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    _NESTED_LIST_FIELDS = {"ops": ComputeOp}

    @property
    def total_flops(self) -> int:
        return sum(op.effective_flops() * op.layers * op.repeats for op in self.ops)

    def validate(self):
        if not isinstance(self.ops, list):
            raise ValueError("ComputeTrace.ops must be a list")
        seen = set()
        for op in self.ops:
            if not isinstance(op, ComputeOp):
                raise ValueError(f"ComputeTrace.ops contains non-ComputeOp: {type(op).__name__}")
            op.validate()
            if op.op_id in seen:
                raise ValueError(f"Duplicate ComputeOp.op_id: {op.op_id}")
            seen.add(op.op_id)
        return self


@dataclass
class MemRequest(_Item):
    """One memory-side access group consumed by L1-memio."""
    req_id: str
    bytes: int
    target: str = "hbm"                  # l2 | hbm | remote_gpu | remote_node
    kind: str = "read"                   # read | write | atomic
    source_die: str = ""
    source_gpu: int = 0
    target_gpu: int = -1
    op_id: str = ""
    count: int = 1
    ready_us: float = 0.0
    # Coherence / atomic semantics (review follow-up #2).  "auto" resolves to the
    # stream/topology protocol and defaults to "none" for backward compatibility.
    coherence: str = "auto"              # auto | none | directory | snoop | mesi | moesi
    line_bytes: int = 0                  # 0 => coherence calibration default (128 B)
    atomic_op: str = "add"               # add | cas | exch | min | max | fadd
    memory_order: str = "relaxed"        # relaxed | acquire | release | acq_rel | seq_cst
    fence: bool = False                  # explicit order/fence after the access
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if not str(self.req_id).strip():
            raise ValueError("MemRequest.req_id must be non-empty")
        if self.target not in VALID_MEM_TARGETS:
            raise ValueError(f"MemRequest {self.req_id}: target invalid {self.target!r}")
        if self.kind not in VALID_MEM_KINDS:
            raise ValueError(f"MemRequest {self.req_id}: kind invalid {self.kind!r}")
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int) or self.bytes <= 0:
            raise ValueError(f"MemRequest {self.req_id}: bytes must be > 0")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            raise ValueError(f"MemRequest {self.req_id}: count must be >= 1")
        if not _is_num(self.ready_us) or self.ready_us < 0:
            raise ValueError(f"MemRequest {self.req_id}: ready_us must be >= 0")
        if self.coherence not in ("auto", "none", "directory", "snoop", "mesi", "moesi"):
            raise ValueError(f"MemRequest {self.req_id}: coherence invalid {self.coherence!r}")
        if isinstance(self.line_bytes, bool) or not isinstance(self.line_bytes, int) or self.line_bytes < 0:
            raise ValueError(f"MemRequest {self.req_id}: line_bytes must be >= 0")
        if self.kind == "atomic" and self.atomic_op not in ("add", "fadd", "cas", "exch", "min", "max"):
            raise ValueError(f"MemRequest {self.req_id}: atomic_op invalid {self.atomic_op!r}")
        if self.memory_order not in ("relaxed", "acquire", "release", "acq_rel", "seq_cst"):
            raise ValueError(f"MemRequest {self.req_id}: memory_order invalid {self.memory_order!r}")
        if not isinstance(self.fence, bool):
            raise ValueError(f"MemRequest {self.req_id}: fence must be bool")
        return self


@dataclass
class MemRequestStream(_Contract):
    """L2 -> L1-memio memory workload stream."""
    requests: List[MemRequest] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    _NESTED_LIST_FIELDS = {"requests": MemRequest}

    def validate(self):
        if not isinstance(self.requests, list):
            raise ValueError("MemRequestStream.requests must be a list")
        for r in self.requests:
            if not isinstance(r, MemRequest):
                raise ValueError(f"MemRequestStream.requests contains non-MemRequest: {type(r).__name__}")
            r.validate()
        return self


@dataclass
class CommOp(_Item):
    """One collective / point-to-point communication operation (semantic description)."""
    comm_id: str
    collective: str = "allreduce"
    participants: List[int] = field(default_factory=list)
    msg_bytes: int = 0                   # per-GPU payload bytes
    algo: str = "auto"
    protocol: str = "auto"               # auto | xgmi | rdma | hybrid
    gpus_per_node: int = 8
    topk: int = 8
    chunk_bytes: int = 0                 # optional explicit chunking
    overlap: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if not str(self.comm_id).strip():
            raise ValueError("CommOp.comm_id must be non-empty")
        if self.collective not in VALID_COLLECTIVES:
            raise ValueError(f"CommOp {self.comm_id}: collective invalid {self.collective!r}")
        if self.protocol not in VALID_PROTOCOLS:
            raise ValueError(f"CommOp {self.comm_id}: protocol invalid {self.protocol!r}")
        if isinstance(self.msg_bytes, bool) or not isinstance(self.msg_bytes, int) or self.msg_bytes < 0:
            raise ValueError(f"CommOp {self.comm_id}: msg_bytes must be >= 0")
        for p in self.participants:
            if isinstance(p, bool) or not isinstance(p, int) or p < 0:
                raise ValueError(f"CommOp {self.comm_id}: participants must be non-negative GPU indices")
        return self


@dataclass
class FabricMessage(_Item):
    """One unidirectional data/control message on the fabric between two GPUs."""
    msg_id: str
    comm_id: str = ""
    src_gpu: int = 0
    dst_gpu: int = 0
    size_bytes: int = 0
    protocol: str = "auto"               # auto | xgmi | rdma | hybrid
    phase: int = 0
    kind: str = "data"                   # data | control | kv | memory
    src_die: str = ""
    dst_die: str = ""
    ready_us: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if not str(self.msg_id).strip():
            raise ValueError("FabricMessage.msg_id must be non-empty")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ValueError(f"FabricMessage {self.msg_id}: size_bytes must be >= 0")
        if self.protocol not in VALID_PROTOCOLS:
            raise ValueError(f"FabricMessage {self.msg_id}: protocol invalid {self.protocol!r}")
        if not _is_num(self.ready_us) or self.ready_us < 0:
            raise ValueError(f"FabricMessage {self.msg_id}: ready_us must be >= 0")
        return self


@dataclass
class FabricMessageStream(_Contract):
    """L2-io -> L1-memio fabric workload stream (collectives + messages)."""
    comm_ops: List[CommOp] = field(default_factory=list)
    messages: List[FabricMessage] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    _NESTED_LIST_FIELDS = {"comm_ops": CommOp, "messages": FabricMessage}

    def validate(self):
        if not isinstance(self.comm_ops, list) or not isinstance(self.messages, list):
            raise ValueError("FabricMessageStream.comm_ops/messages must be lists")
        for c in self.comm_ops:
            if not isinstance(c, CommOp):
                raise ValueError(f"FabricMessageStream.comm_ops contains non-CommOp: {type(c).__name__}")
            c.validate()
        for m in self.messages:
            if not isinstance(m, FabricMessage):
                raise ValueError(f"FabricMessageStream.messages contains non-FabricMessage: {type(m).__name__}")
            m.validate()
        return self


@dataclass
class IoPerfReport(_Contract):
    """Structured L1-memio / L2-io performance report (link & die breakdown)."""
    fidelity: str = "flow"
    total_us: float = 0.0
    compute_us: float = 0.0
    exposed_io_us: float = 0.0
    phases_us: List[float] = field(default_factory=list)
    latency_p50_us: float = 0.0
    latency_p99_us: float = 0.0
    link_metrics: List[Dict[str, Any]] = field(default_factory=list)
    die_metrics: List[Dict[str, Any]] = field(default_factory=list)
    bottlenecks: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def validate(self):
        for name in ("total_us", "compute_us", "exposed_io_us", "latency_p50_us", "latency_p99_us"):
            v = getattr(self, name)
            if not _is_num(v) or v < 0:
                raise ValueError(f"IoPerfReport.{name} must be >= 0, got {v!r}")
        return self


__all__ = [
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
]
