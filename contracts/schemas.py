"""
contracts/schemas.py — Versioned JSON-serializable data contracts across all 4 modules.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "3.0"
VALID_MODES = ("cycle", "fast")
VALID_BACKENDS = ("cpu",)
VALID_WORKLOAD_MODES = ("closed-loop", "open-loop")
VALID_WORKLOAD_DISTS = ("fixed", "inferencex", "gamma")
VALID_IO_MODES = ("microarch", "scalar")
VALID_DEPLOYMENT_MODES = ("colocated", "pd_disaggregated")
VALID_GRAPH_SOURCES = ("rule_spec_dag", "dryrun_pack", "pytorch_dryrun", "docker_ast")
VALID_LOCKSTEP_SCOPES = ("decode", "prefill", "both")


def validate_mode(mode: str, module_name: str = "") -> str:
    m = str(mode).strip().lower()
    if m not in VALID_MODES:
        prefix = f"[{module_name}] " if module_name else ""
        raise ValueError(f"{prefix}Invalid mode {mode!r}; expected one of {VALID_MODES}")
    return m


def _validate_optional_microarch_mode(mode: Optional[str]) -> str:
    """Validate optional Layer 1 microarch mode; allows bypass sentinels when L2 runs in fast mode."""
    if mode is None:
        return ""
    m = str(mode).strip().lower()
    if m in ("", "none", "n/a", "bypassed") or m.startswith("bypassed("):
        return m
    return validate_mode(m, "microarch")


def _validate_choice(value: str, valid: tuple, field_name: str) -> str:
    v = str(value).strip().lower()
    if v not in valid:
        raise ValueError(f"Invalid {field_name} {value!r}; expected one of {valid}")
    return v


def _parse_schema_version(raw: Any) -> tuple:
    sv = str(raw).strip()
    parts = sv.split(".")
    if len(parts) < 2 or not all(p.isdigit() for p in parts[:2]):
        raise ValueError(f"Malformed schema_version {raw!r}; expected '<major>.<minor>'")
    return int(parts[0]), int(parts[1])


def _check_schema_version(cls_name: str, data: Dict[str, Any]) -> None:
    """Enforce schema version policy (Review M-04).

    - missing schema_version: compatible, but emit a warning;
    - different major: hard failure (ValueError);
    - same major / different minor: DeprecationWarning;
    - malformed version string: hard failure (ValueError).
    """
    if "schema_version" not in data or data.get("schema_version") in (None, ""):
        warnings.warn(
            f"{cls_name}: missing schema_version; assuming current {SCHEMA_VERSION}",
            UserWarning,
            stacklevel=3,
        )
        return
    in_major, in_minor = _parse_schema_version(data.get("schema_version"))
    cur_major, cur_minor = _parse_schema_version(SCHEMA_VERSION)
    if in_major != cur_major:
        raise ValueError(
            f"{cls_name}: incompatible major schema_version={data.get('schema_version')!r} "
            f"(current SCHEMA_VERSION={SCHEMA_VERSION!r})"
        )
    if in_minor != cur_minor:
        warnings.warn(
            f"{cls_name}: schema_version={data.get('schema_version')!r} differs in minor version "
            f"from current {SCHEMA_VERSION!r}",
            DeprecationWarning,
            stacklevel=3,
        )


class _JsonMixin:
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str) -> str:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")
        return path

    def validate(self):
        """Optional semantic validation hook; overridden by contracts with invariants."""
        return self

    def strict_validate(self):
        """Validate semantic invariants and return self (for boundary entrypoints / tests)."""
        self.validate()
        return self

    @classmethod
    def from_json(cls, path: str, *, strict: bool = False):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, strict=strict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, strict: bool = False):
        if not isinstance(data, dict):
            raise TypeError(f"{cls.__name__}.from_dict expected a JSON object, got {type(data).__name__}")
        fields = cls.__dataclass_fields__.keys()
        if "schema_version" in fields:
            _check_schema_version(cls.__name__, data)
        unknown = sorted(k for k in data.keys() if k not in fields)
        if unknown:
            if strict:
                raise ValueError(f"{cls.__name__}.from_dict: unknown field(s) {unknown}")
            warnings.warn(
                f"{cls.__name__}.from_dict: ignoring unknown field(s) {unknown}",
                UserWarning,
                stacklevel=3,
            )
        filtered = {k: v for k, v in data.items() if k in fields}
        obj = cls(**filtered)
        if strict:
            obj.validate()
        return obj


# ---------------------------------------------------------------------------
# Contract 1 (L2 <-> L1): TraceJob & MicroarchMetrics
# ---------------------------------------------------------------------------
@dataclass
class TraceJob(_JsonMixin):
    """Input job specification for Layer 1 (microarch)."""
    arch: str = "mi300x-hf"
    mode: str = "fast"  # "cycle" | "fast"
    htr_path: str = ""
    workload: str = ""  # built-in synthetic workload when htr_path is empty
    backend: str = "cpu"  # "cpu" | "gpu"
    threads: int = 4
    cal_file: str = ""
    no_cal: Optional[bool] = None
    extra_args: List[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        self.mode = validate_mode(self.mode, "microarch")
        self.backend = _validate_choice(self.backend, VALID_BACKENDS, "TraceJob.backend")
        if int(self.threads) < 1:
            raise ValueError(f"TraceJob.threads must be >= 1, got {self.threads!r}")
        self.threads = int(self.threads)


@dataclass
class MicroarchMetrics(_JsonMixin):
    """Output metrics produced by Layer 1 (microarch)."""
    arch: str
    mode: str
    cycles: int = 0
    wall_us: float = 0.0
    insts: int = 0
    ctas: int = 0
    reqs: int = 0
    ipc: float = 0.0
    l1_hit: int = 0
    l1_merge: int = 0
    l1_miss: int = 0
    l1_bypass: int = 0
    l2_hit: int = 0
    l2_merge: int = 0
    l2_wb: int = 0
    ic_hit: int = 0
    hbm: int = 0
    remote: int = 0
    utcl1_hit_pct: float = 0.0
    utcl2_hit_pct: float = 0.0
    sqc_hit_pct: float = 0.0
    sl1_hit_pct: float = 0.0
    simt_div: int = 0
    oc_dispatched: int = 0
    rf_rd_bank_conflicts: int = 0
    rf_wb_bank_conflicts: int = 0
    dvfs_freq_ghz: float = 0.0
    power_w: float = 0.0
    roofline: str = ""
    stalls: Dict[str, float] = field(default_factory=dict)
    inst_mix: Dict[str, float] = field(default_factory=dict)
    raw_stdout: str = ""
    host_engine_ms: float = 0.0
    elapsed_host_s: float = 0.0
    fabric_telemetry: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        self.mode = validate_mode(self.mode, "microarch")


# ---------------------------------------------------------------------------
# Contract 2 (L2 -> L4 / Orchestrator): KernelCostReport
# ---------------------------------------------------------------------------
@dataclass
class OperatorCostRecord(_JsonMixin):
    """Single operator or collective communication timing record."""
    name: str
    op_type: str  # gemm | bmm | mla_decode | fmha_prefill | paged_attn | fmoe | glue | activation | norm | rope | kv_cache | quant | dequant | dsa_indexer | sampling | moe_align | embedding | allreduce | alltoall
    arch: str
    mode: str  # "cycle" | "fast"
    latency_us: float
    co_name: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    microarch_cycles: int = 0
    microarch_mode: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.mode = validate_mode(self.mode, "kernel_isa")
        self.microarch_mode = _validate_optional_microarch_mode(self.microarch_mode)


@dataclass
class KernelCostReport(_JsonMixin):
    """Serializable operator cost table produced by Layer 2 (kernel_isa)."""
    gpu: str
    gfx_arch: str
    mode: str  # "cycle" | "fast"
    microarch_mode: str = "fast"
    records: List[Dict[str, Any]] = field(default_factory=list)
    sim_calls: int = 0
    cache_hits: int = 0
    elapsed_s: float = 0.0
    manifest_path: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        self.mode = validate_mode(self.mode, "kernel_isa")
        self.microarch_mode = _validate_optional_microarch_mode(self.microarch_mode)


# ---------------------------------------------------------------------------
# Contract 3 (L3 -> L4 & L2): FrameworkBundle
# ---------------------------------------------------------------------------
@dataclass
class FrameworkBundle(_JsonMixin):
    """Canonical output of Layer 3 (framework_graph)."""
    mode: str  # "cycle" | "fast"
    framework: str
    parallel: str
    gpu: str
    gfx_arch: str
    model_spec: Dict[str, Any] = field(default_factory=dict)
    framework_profile: Dict[str, Any] = field(default_factory=dict)
    hbm_budget: Dict[str, Any] = field(default_factory=dict)
    execution_graph: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)
    graph_source: str = "rule_spec_dag"
    sim_overrides: Dict[str, Any] = field(default_factory=dict)
    isa_path_manifest: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        self.mode = validate_mode(self.mode, "framework_graph")

    def validate(self):
        if not isinstance(self.model_spec, dict) or not self.model_spec:
            raise ValueError("FrameworkBundle.model_spec must be a non-empty dict")
        if not isinstance(self.framework_profile, dict):
            raise ValueError("FrameworkBundle.framework_profile must be a dict")
        if not isinstance(self.hbm_budget, dict) or not self.hbm_budget:
            raise ValueError("FrameworkBundle.hbm_budget must be a non-empty dict")
        mt = self.hbm_budget.get("max_tokens_per_gpu")
        if isinstance(mt, bool) or not isinstance(mt, (int, float)) or float(mt) <= 0.0:
            raise ValueError(f"FrameworkBundle.hbm_budget.max_tokens_per_gpu must be > 0, got {mt!r}")
        if not isinstance(self.execution_graph, dict) or not self.execution_graph:
            raise ValueError("FrameworkBundle.execution_graph must be a non-empty dict")
        topo = self.execution_graph.get("topology")
        if not isinstance(topo, dict):
            raise ValueError("FrameworkBundle.execution_graph.topology must be a dict")
        ws = topo.get("world_size")
        if isinstance(ws, bool) or not isinstance(ws, (int, float)) or int(ws) < 1:
            raise ValueError(f"FrameworkBundle.execution_graph.topology.world_size must be >= 1, got {ws!r}")
        if not topo.get("parallel"):
            raise ValueError("FrameworkBundle.execution_graph.topology.parallel must be non-empty")
        for key in ("dense_layer_ops", "moe_layer_ops"):
            if key in self.execution_graph and not isinstance(self.execution_graph[key], list):
                raise ValueError(f"FrameworkBundle.execution_graph.{key} must be a list")
        if not isinstance(self.provenance, dict):
            raise ValueError("FrameworkBundle.provenance must be a dict")
        return self


# ---------------------------------------------------------------------------
# Contract 4 (Orchestrator -> L4 -> Orchestrator): WorkloadSpec & ServingMetricsReport
# ---------------------------------------------------------------------------
@dataclass
class WorkloadSpec(_JsonMixin):
    """Serving workload specification consumed by Layer 4 (serving)."""
    workload_mode: str = "closed-loop"  # "closed-loop" | "open-loop"
    concurrencies: List[int] = field(default_factory=lambda: [16])
    qps: float = 2.0
    isl: int = 8192
    osl: int = 1024
    num_requests: int = 0  # 0 => auto (e.g. 2*C or inferencex rule)
    warmup_reqs: Optional[int] = 0  # None => DES auto warmup; 0 => disabled; >0 => explicit count
    drain_tail: bool = False  # False => stop immediately when steady-state window completes (no concurrency-drop tail drain)
    workload_dist: str = "fixed"  # "fixed" (mean 1.0 w/ anti-convoy jitter) | "inferencex" (U[0.8,1.0]) | "gamma"
    prefix_hit_rate: float = 0.0
    mtp_k: int = 0
    mtp_alpha: float = 0.80
    seed: int = 42
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        self.workload_mode = _validate_choice(
            self.workload_mode, VALID_WORKLOAD_MODES, "WorkloadSpec.workload_mode"
        )
        self.workload_dist = _validate_choice(
            self.workload_dist, VALID_WORKLOAD_DISTS, "WorkloadSpec.workload_dist"
        )
        if self.workload_mode == "closed-loop":
            if not self.concurrencies or any(int(c) <= 0 for c in self.concurrencies):
                raise ValueError(
                    f"WorkloadSpec.concurrencies must contain positive ints in closed-loop mode, got {self.concurrencies!r}"
                )
            self.concurrencies = [int(c) for c in self.concurrencies]
        if self.workload_mode == "open-loop" and float(self.qps) <= 0.0:
            raise ValueError(f"WorkloadSpec.qps must be > 0 in open-loop mode, got {self.qps!r}")
        if int(self.isl) <= 0 or int(self.osl) <= 0:
            raise ValueError(f"WorkloadSpec.isl and osl must be > 0, got isl={self.isl!r}, osl={self.osl!r}")
        if int(self.num_requests) < 0 or (self.warmup_reqs is not None and int(self.warmup_reqs) < 0):
            raise ValueError(
                f"WorkloadSpec.num_requests must be >= 0 and warmup_reqs must be None or >= 0, "
                f"got num_requests={self.num_requests!r}, warmup_reqs={self.warmup_reqs!r}"
            )
        if not (0.0 <= float(self.prefix_hit_rate) <= 1.0):
            raise ValueError(f"WorkloadSpec.prefix_hit_rate must be in [0, 1], got {self.prefix_hit_rate!r}")
        if int(self.mtp_k) < 0:
            raise ValueError(f"WorkloadSpec.mtp_k must be >= 0, got {self.mtp_k!r}")
        if not (0.0 <= float(self.mtp_alpha) <= 1.0):
            raise ValueError(f"WorkloadSpec.mtp_alpha must be in [0, 1], got {self.mtp_alpha!r}")
        self.drain_tail = bool(self.drain_tail)


@dataclass
class ServingMetricsReport(_JsonMixin):
    """End-to-end serving metrics produced by Layer 4 (serving)."""
    mode: str  # "cycle" | "fast"
    framework: str
    model: str
    gpu: str
    parallel: str
    oracle_mode: str = "cycle"
    results: List[Dict[str, Any]] = field(default_factory=list)
    hbm_budget: Dict[str, Any] = field(default_factory=dict)
    oracle_calls: int = 0
    oracle_hits: int = 0
    elapsed_s: float = 0.0
    reference_comparison: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        self.mode = validate_mode(self.mode, "serving")
        self.oracle_mode = validate_mode(self.oracle_mode, "kernel_isa")

    def validate(self):
        if not isinstance(self.results, list):
            raise ValueError("ServingMetricsReport.results must be a list")
        for i, row in enumerate(self.results):
            if not isinstance(row, dict):
                raise ValueError(f"ServingMetricsReport.results[{i}] must be a dict")
            wm = row.get("workload_mode")
            if wm is not None and wm not in VALID_WORKLOAD_MODES:
                raise ValueError(f"ServingMetricsReport.results[{i}].workload_mode invalid: {wm!r}")
            if wm == "open-loop":
                if row.get("qps") is None or isinstance(row.get("qps"), bool) or not isinstance(row.get("qps"), (int, float)) or float(row["qps"]) <= 0.0:
                    raise ValueError(f"ServingMetricsReport.results[{i}].qps must be > 0 in open-loop mode")
            elif wm == "closed-loop":
                if row.get("concurrency") is None or isinstance(row.get("concurrency"), bool) or int(row.get("concurrency", 0)) < 1:
                    raise ValueError(f"ServingMetricsReport.results[{i}].concurrency must be >= 1 in closed-loop mode")
            for key in (
                "interactivity", "tot_tok_s_gpu", "out_tok_s_gpu", "ttft_p50_ms",
                "itl_mean_ms", "eff_concurrency", "preemptions", "peak_kv_pct",
            ):
                if key in row and row[key] is not None:
                    v = row[key]
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise ValueError(f"ServingMetricsReport.results[{i}].{key} must be numeric, got {v!r}")
        if self.hbm_budget:
            if not isinstance(self.hbm_budget, dict):
                raise ValueError("ServingMetricsReport.hbm_budget must be a dict")
            mt = self.hbm_budget.get("max_tokens_per_gpu")
            if mt is not None and (isinstance(mt, bool) or not isinstance(mt, (int, float)) or float(mt) <= 0.0):
                raise ValueError(f"ServingMetricsReport.hbm_budget.max_tokens_per_gpu must be > 0, got {mt!r}")
        return self


# ---------------------------------------------------------------------------
# Contract 5 (Top-Level Orchestrator): ModuleModes, PipelineConfig, E2EPipelineReport
# ---------------------------------------------------------------------------
@dataclass
class ModuleModes(_JsonMixin):
    """Per-module simulation mode configuration."""
    microarch: str = "cycle"
    kernel_isa: str = "cycle"
    framework_graph: str = "cycle"
    serving: str = "cycle"

    def __post_init__(self):
        self.microarch = validate_mode(self.microarch, "microarch")
        self.kernel_isa = validate_mode(self.kernel_isa, "kernel_isa")
        self.framework_graph = validate_mode(self.framework_graph, "framework_graph")
        self.serving = validate_mode(self.serving, "serving")

    def summary_str(self) -> str:
        return (
            f"framework_graph={self.framework_graph},"
            f"kernel_isa={self.kernel_isa},"
            f"microarch={self.microarch},"
            f"serving={self.serving}"
        )


@dataclass
class PipelineConfig(_JsonMixin):
    """Top-level orchestrator configuration connecting all 4 modules."""
    modes: ModuleModes = field(default_factory=ModuleModes)
    profile: str = "inferencex_dsr1_mi300x_sglang_v0519"
    model: str = "deepseek-r1-671b"
    gpu: str = "mi300x"
    parallel: str = "ep8"
    precision: Optional[str] = None
    kv_dtype: Optional[str] = None
    launch_cmd: str = ""
    from_docker: str = ""
    from_rootfs: str = ""
    rocprofv3_csv: str = ""
    dryrun_pack_dir: str = ""
    sglang_src: str = ""
    enable_pytorch_dryrun: bool = False
    manifest_path: str = ""
    cal_file: str = ""
    no_cal: bool = False  # False => follow microarch mode default; True => force disable calibration
    backend: str = "cpu"
    threads: int = 0  # 0 => auto-tune OpenMP threads per microarch worker from host CPU/RAM
    workers: int = 0  # 0 => auto-tune concurrent microarch workers from host CPU/RAM
    cache_json: str = ""
    arch_override_json: str = ""
    addrstream_path: str = ""
    # L4-L1 subjective/heuristic performance tuning coefficients (empty => use layer defaults)
    sim_tuning: Dict[str, Any] = field(default_factory=dict)
    # R-01: Closed-loop L2-IO / L1-memio / Co-Sim / TopologyFabric / Scale-Up IO Microarch
    gpus_per_node: int = 0  # 0 => derive from custom IO/HW spec or default 8
    io_mode: str = "microarch"  # "microarch" | "scalar"
    io_algo: str = "autotune"
    enable_cosim: bool = True
    fabric_topology: bool = True
    all_loops: bool = True
    # Extracted 4b/4c/4d microscope suite & strict L4->L1 full-cycle mode (enabled by default)
    with_microscope: bool = True
    strict_layer_trace: bool = True
    # Arbitrary N-GPU, full-payload, cross-layer continuous real .co lockstep mode (enabled by default)
    lockstep_layer: bool = True
    lockstep_gpus: int = 0  # 0 => inherit effective world_size (min 2), or explicit arbitrary N >= 2
    lockstep_scope: str = "both"  # "decode" | "prefill" | "both"
    lockstep_layers: str = "representative"  # "representative" | "all" | "dense" | "moe" | "0,3,60" | "0-2,3"
    lockstep_addr_trace: str = ""  # optional rocprofv3 dynamic VA trace override
    lockstep_precision: str = "exhaustive"  # "exhaustive" (全量精确锁步, 默认) | "standard" (标准全锁步)
    lockstep_full_grid: Optional[bool] = None  # None => follow lockstep_precision; True => exhaustive; False => standard
    lockstep_megamoe_fused: str = "auto"  # "auto" | "on" | "off"
    batch_tokens: int = 0
    workload_points_json: str = ""
    # Extraction-time Kernel Lock policy (strict fail-fast by default; dev-only escape hatch)
    allow_unlocked: bool = False
    # R-05: Cross-operator L2/MALL activation residency & multi-stream overlap
    l2_warm_residency: bool = True
    multi_stream_overlap: bool = True
    # R-07: Multi-node PD disaggregation
    deployment_mode: str = "colocated"  # "colocated" | "pd_disaggregated"
    prefill_instances: int = 1
    decode_instances: int = 1
    prefill_parallel: str = ""
    decode_parallel: str = ""
    kv_transfer_mode: str = "layer_pipelined"
    workload: WorkloadSpec = field(default_factory=WorkloadSpec)
    out_dir: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if isinstance(self.modes, dict):
            self.modes = ModuleModes.from_dict(self.modes)
        if isinstance(self.workload, dict):
            self.workload = WorkloadSpec.from_dict(self.workload)
        self.backend = _validate_choice(self.backend, VALID_BACKENDS, "PipelineConfig.backend")
        self.io_mode = _validate_choice(self.io_mode, VALID_IO_MODES, "PipelineConfig.io_mode")
        self.deployment_mode = _validate_choice(
            self.deployment_mode, VALID_DEPLOYMENT_MODES, "PipelineConfig.deployment_mode"
        )
        if int(self.gpus_per_node or 0) < 0:
            raise ValueError(f"PipelineConfig.gpus_per_node must be >= 0 (0=auto), got {self.gpus_per_node!r}")
        self.gpus_per_node = int(self.gpus_per_node or 0)
        if int(self.threads) < 0:
            raise ValueError(f"PipelineConfig.threads must be >= 0 (0=auto), got {self.threads!r}")
        if int(self.workers) < 0:
            raise ValueError(f"PipelineConfig.workers must be >= 0 (0=auto), got {self.workers!r}")
        self.threads = int(self.threads)
        self.workers = int(self.workers)
        if int(self.batch_tokens or 0) < 0:
            raise ValueError(f"PipelineConfig.batch_tokens must be >= 0 (0=auto), got {self.batch_tokens!r}")
        self.batch_tokens = int(self.batch_tokens or 0)
        self.with_microscope = bool(self.with_microscope)
        self.strict_layer_trace = bool(self.strict_layer_trace)
        self.lockstep_layer = bool(self.lockstep_layer)
        ls_g = int(self.lockstep_gpus or 0)
        if ls_g < 0 or ls_g == 1:
            raise ValueError(f"PipelineConfig.lockstep_gpus must be 0 (auto) or >= 2, got {self.lockstep_gpus!r}")
        self.lockstep_gpus = ls_g
        self.lockstep_scope = _validate_choice(
            self.lockstep_scope, VALID_LOCKSTEP_SCOPES, "PipelineConfig.lockstep_scope"
        )
        self.lockstep_layers = str(self.lockstep_layers or "representative").strip() or "representative"
        self.lockstep_addr_trace = str(self.lockstep_addr_trace or "")
        _lp = str(self.lockstep_precision or "exhaustive").strip().lower()
        if _lp not in ("exhaustive", "standard"):
            _lp = "exhaustive"
        if self.lockstep_full_grid is None:
            self.lockstep_precision = _lp
            self.lockstep_full_grid = (_lp == "exhaustive")
        else:
            self.lockstep_full_grid = bool(self.lockstep_full_grid)
            if not self.lockstep_full_grid and _lp == "exhaustive":
                self.lockstep_precision = "standard"
            elif self.lockstep_full_grid and _lp == "standard":
                self.lockstep_precision = "exhaustive"
            else:
                self.lockstep_precision = _lp
        _mmf = str(self.lockstep_megamoe_fused or "auto").strip().lower()
        self.lockstep_megamoe_fused = _mmf if _mmf in ("auto", "on", "off") else "auto"
        self.allow_unlocked = bool(self.allow_unlocked)
        self.prefill_instances = max(1, int(self.prefill_instances or 1))
        self.decode_instances = max(1, int(self.decode_instances or 1))

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, strict: bool = False):
        if not isinstance(data, dict):
            raise TypeError(f"PipelineConfig.from_dict expected a JSON object, got {type(data).__name__}")
        _check_schema_version(cls.__name__, data)
        d = dict(data)
        fields = cls.__dataclass_fields__.keys()
        unknown = sorted(k for k in d.keys() if k not in fields)
        if unknown:
            if strict:
                raise ValueError(f"PipelineConfig.from_dict: unknown field(s) {unknown}")
            warnings.warn(
                f"PipelineConfig.from_dict: ignoring unknown field(s) {unknown}",
                UserWarning,
                stacklevel=3,
            )
        if isinstance(d.get("modes"), dict):
            d["modes"] = ModuleModes.from_dict(d["modes"], strict=strict)
        if isinstance(d.get("workload"), dict):
            d["workload"] = WorkloadSpec.from_dict(d["workload"], strict=strict)
        obj = cls(**{k: v for k, v in d.items() if k in fields})
        if strict:
            obj.validate()
        return obj


@dataclass
class E2EPipelineReport(_JsonMixin):
    """Unified output report from the top-level orchestrator."""
    modes: Dict[str, str]
    config: Dict[str, Any]
    artifacts: Dict[str, str] = field(default_factory=dict)
    stage_timings_s: Dict[str, float] = field(default_factory=dict)
    framework_summary: Dict[str, Any] = field(default_factory=dict)
    kernel_summary: Dict[str, Any] = field(default_factory=dict)
    serving_report: Dict[str, Any] = field(default_factory=dict)
    total_elapsed_s: float = 0.0
    # Unified L4->L3->L2->L1 bias / heuristic / fallback / gap_compensation disclosures
    # (schema hsim.execution_disclosure.v1, produced by contracts.execution_disclosure).
    execution_disclosures: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
