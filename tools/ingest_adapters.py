"""
tools/ingest_adapters.py — Modular Framework & GPU Backend Adapters for Image Catalog v2.

Stdlib-only, zero GPU required, zero eval(), zero absolute host paths.
Supports:
  - FrameworkAdapter: SGLangAdapter, VllmAdapter
  - GpuBackendAdapter: AmdgcnBackendAdapter (gfx942/gfx950), CudaBackendAdapter (sm_90/sm_100)
  - build_catalog_v2_from_rootfs(...) -> (image_catalog_v2, kernel_store_v2)
"""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

ADAPTERS_VERSION = "2.0.0"
CATALOG_SCHEMA_V2 = "hsim.image_catalog.v2"
CATALOG_SCHEMA_V1 = "hsim.image_catalog.v1"
STORE_SCHEMA_V1 = "hsim.kernel_store.v1"
HOST_SPECS_SCHEMA_V1 = "hsim.host_launch_specs.v1"
DISCLOSURE_SCHEMA_V1 = "hsim.execution_disclosure.v1"

RootfsOrFiles = Union[str, os.PathLike[str], Mapping[str, str]]

_DEFAULT_SOURCE_PRECEDENCE = [
    "exact_arch_co",
    "cuobjdump_res_usage",
    "exact_arch_tuning",
    "vllm_triton_moe_json",
    "grid_lambda_ast",
    "extrapolated_arch_tuning",
    "model_default",
]

# Standard P0/P2 static offline image-extraction disclosure entries (design §2.7).
_STATIC_BOUNDARY_SPECS: Tuple[Tuple[str, str, str, str, str, str, List[str]], ...] = (
    (
        "L4",
        "l4.static_routing_distribution",
        "approximation",
        "major",
        "uncertain",
        "Dynamic MoE token routing skew and EPLB rebalancing depend on live traffic; static image extraction cannot capture runtime routing.",
        ["moe_dispatch", "moe_combine", "moe_fmoe"],
    ),
    (
        "L1",
        "l1.steady_clock_no_thermal_throttle",
        "scope_limit",
        "info",
        "optimistic",
        "Simulation assumes steady nominal clock without transient DVFS/TDP thermal throttling or power noise.",
        ["all_kernels", "latency", "throughput"],
    ),
    (
        "L1",
        "l1.isolated_fabric_no_bg_traffic",
        "scope_limit",
        "info",
        "optimistic",
        "Simulation models an isolated interconnect fabric without multi-tenant background congestion, ECMP hash collisions, or transient PFC/ECN.",
        ["xgmi", "rdma", "p99_latency"],
    ),
    (
        "L1",
        "l1.nic_switch_firmware_opaque",
        "approximation",
        "major",
        "uncertain",
        "Closed NIC/switch firmware behaviors (ACK coalescing, adaptive routing, buffer thresholds) are not recoverable from container images.",
        ["rdma", "sharp", "collective_tail_latency"],
    ),
    (
        "L2",
        "l2.jit_specialization_runtime_determined",
        "fallback",
        "critical",
        "uncertain",
        "Runtime-triggered JIT kernel specializations depend on live input shapes and driver state; untriggered kernels require Tier-2 backfill.",
        ["jit_kernels", "kernel_binding"],
    ),
    (
        "L4",
        "l4.kv_block_fragmentation_sampled",
        "sampling",
        "major",
        "uncertain",
        "Dynamic KV cache block fragmentation and prefix-cache hit rates depend on live request lifetimes and eviction order.",
        ["paged_attention", "mla_decode", "kv_xfer"],
    ),
)

_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})
_TEXT_EXTS = (".py", ".json", ".txt", ".sass", ".nvdisasm", ".ptx", ".htr", ".cuh", ".cu", ".hip", ".h", ".cfg", ".ini")

# SASS mnemonic -> unified HTR IR opcode map (valid for modules/microarch/src/hsim_trace.h).
# Note: HTR wave termination token inside `WAVE ... ENDWAVE` is `EXIT` (not `END`).
SASS_TO_HTR_OP_MAP: Dict[str, str] = {
    "LDG": "LD",
    "STG": "ST",
    "ATOMG": "ATOMIC",
    "REDG": "ATOMIC",
    "BAR.SYNC": "BARRIER",
    "WGMMA": "MFMA",
    "HMMA": "MFMA",
    "MMA": "MFMA",
    "LDS": "LDS",
    "STS": "LDS",
    "CP.ASYNC": "ASYNC",
    "TMA": "SDMA",
    "UTMA": "SDMA",
    "LDGDEPBAR": "WAITCNT",
    "DEPBAR": "WAITCNT",
    "EXIT": "EXIT",
}


def _make_disclosure(
    stage: str,
    code: str,
    kind: str,
    severity: str,
    direction: str,
    detail: str,
    affects: Sequence[str],
    source: str,
    quantification: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema": DISCLOSURE_SCHEMA_V1,
        "stage": stage,
        "code": code,
        "kind": kind,
        "severity": severity,
        "direction": direction,
        "detail": detail,
        "affects": list(affects),
        "quantification": dict(quantification or {}),
        "source": source,
    }


def _build_disclosures(
    source: str,
    extra_entries: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    seen = set()
    for stage, code, kind, severity, direction, detail, affects in _STATIC_BOUNDARY_SPECS:
        seen.add((stage, code))
        entries.append(_make_disclosure(stage, code, kind, severity, direction, detail, affects, source))
    for item in extra_entries or ():
        if not isinstance(item, dict):
            continue
        key = (str(item.get("stage") or ""), str(item.get("code") or ""))
        if key in seen:
            continue
        seen.add(key)
        entries.append(dict(item))
    return {
        "schema": DISCLOSURE_SCHEMA_V1,
        "count": len(entries),
        "entries": entries,
    }


def _merge_disclosure_lists(*groups: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    seen = set()
    for grp in groups:
        if not grp:
            continue
        if isinstance(grp, dict) and isinstance(grp.get("entries"), list):
            items = grp["entries"]
        else:
            items = grp
        for item in items:
            if not isinstance(item, dict):
                continue
            key = (str(item.get("stage") or ""), str(item.get("code") or ""))
            if key in seen:
                continue
            seen.add(key)
            entries.append(dict(item))
    return {
        "schema": DISCLOSURE_SCHEMA_V1,
        "count": len(entries),
        "entries": entries,
    }


def _default_memory_topology(source: str = "canonical_layout", page_size_tokens: int = 64) -> Dict[str, Any]:
    return {
        "gpu_shift": 40,
        "page_shift_default": 12,
        "channel_interleave_bytes": 256,
        "regions": [
            {
                "region_id": "weights_local",
                "base": "0x0100000000",
                "size": "0x0100000000",
                "domain": "local",
                "gpu": -1,
                "align_bytes": 2097152,
                "aligned_across_ranks": False,
                "grp_slot": 0,
                "vc_default": "lat",
                "source": source,
            },
            {
                "region_id": "activations_local",
                "base": "0x0200000000",
                "size": "0x0200000000",
                "domain": "local",
                "gpu": -1,
                "align_bytes": 2097152,
                "aligned_across_ranks": False,
                "grp_slot": 1,
                "vc_default": "lat",
                "source": source,
            },
            {
                "region_id": "kv_pool_paged",
                "base": "0x0400000000",
                "size": "0x0200000000",
                "domain": "local",
                "gpu": -1,
                "align_bytes": 2097152,
                "aligned_across_ranks": False,
                "page_size_tokens": int(page_size_tokens),
                "layout": "paged_5d_or_mla",
                "grp_slot": 3,
                "vc_default": "lat",
                "source": source,
            },
            {
                "region_id": "symm_heap_xgmi",
                "base": "0x0800000000",
                "size": "0x0400000000",
                "domain": "xgmi",
                "gpu": -1,
                "align_bytes": 2097152,
                "aligned_across_ranks": True,
                "grp_slot": 2,
                "vc_default": "lat",
                "source": source,
            },
            {
                "region_id": "rdma_mr_pool",
                "base": "0x0C00000000",
                "size": "0x0200000000",
                "domain": "rdma",
                "gpu": -1,
                "align_bytes": 4096,
                "aligned_across_ranks": False,
                "grp_slot": 6,
                "vc_default": "bulk",
                "source": source,
            },
            {
                "region_id": "host_pinned_pool",
                "base": "0x0E00000000",
                "size": "0x0100000000",
                "domain": "host",
                "gpu": -1,
                "align_bytes": 4096,
                "aligned_across_ranks": False,
                "grp_slot": 4,
                "vc_default": "bulk",
                "source": source,
            },
            {
                "region_id": "sync_flags",
                "base": "0x0FC0000000",
                "size": "0x0010000000",
                "domain": "xgmi",
                "gpu": -1,
                "align_bytes": 4096,
                "aligned_across_ranks": True,
                "grp_slot": 7,
                "vc_default": "lat",
                "source": source,
            },
        ],
    }


def _collect_text_files(
    rootfs_or_files: RootfsOrFiles,
    *,
    max_file_bytes: int = 2 * 1024 * 1024,
) -> Dict[str, str]:
    """Load relative-path -> text content from either a directory tree or an in-memory dict."""
    if isinstance(rootfs_or_files, Mapping):
        out: Dict[str, str] = {}
        for k, v in rootfs_or_files.items():
            norm = str(k).replace("\\", "/").lstrip("/")
            if isinstance(v, bytes):
                out[norm] = v.decode("utf-8", errors="ignore")
            else:
                out[norm] = str(v)
        return out

    root = os.fspath(rootfs_or_files)
    out = {}
    if not os.path.isdir(root):
        return out
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in sorted(dns) if d not in _SKIP_DIRS]
        for fn in sorted(fns):
            low = fn.lower()
            if not low.endswith(_TEXT_EXTS):
                continue
            fp = os.path.join(dp, fn)
            if os.path.islink(fp):
                continue
            try:
                if os.path.getsize(fp) > max_file_bytes:
                    continue
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    rel = os.path.relpath(fp, root).replace(os.sep, "/")
                    out[rel] = f.read()
            except OSError:
                continue
    return out


def _ast_extract_int_list(node: ast.AST) -> Optional[List[int]]:
    """Safely extract a list/tuple of positive ints from an AST node without eval()."""
    if isinstance(node, (ast.List, ast.Tuple)):
        vals: List[int] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int) and not isinstance(elt.value, bool):
                if elt.value > 0:
                    vals.append(int(elt.value))
            elif (
                isinstance(elt, ast.UnaryOp)
                and isinstance(elt.op, ast.UAdd)
                and isinstance(elt.operand, ast.Constant)
                and isinstance(elt.operand.value, int)
            ):
                if elt.operand.value > 0:
                    vals.append(int(elt.operand.value))
            else:
                return None
        return vals or None
    if isinstance(node, ast.Lambda):
        return _ast_extract_int_list(node.body)
    if isinstance(node, ast.Call):
        # Handle dataclasses.field(default_factory=lambda: [...])
        for kw in node.keywords:
            if kw.arg == "default_factory":
                return _ast_extract_int_list(kw.value)
            if kw.arg == "default":
                return _ast_extract_int_list(kw.value)
        # Handle list(range(...)) or sorted([...])
        func_name = node.func.id if isinstance(node.func, ast.Name) else ""
        if func_name in ("list", "tuple", "sorted") and len(node.args) == 1:
            return _ast_extract_int_list(node.args[0])
        if func_name == "range" and 1 <= len(node.args) <= 3:
            r_args: List[int] = []
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, int) and not isinstance(a.value, bool):
                    r_args.append(int(a.value))
                else:
                    return None
            rng = range(*r_args)
            if len(rng) <= 256:
                vals = [int(x) for x in rng if x > 0]
                return vals or None
    return None


def _parse_int_list_regex(raw: str) -> Optional[List[int]]:
    nums = [int(m.group(0)) for m in re.finditer(r"\b\d+\b", raw)]
    vals = [n for n in nums if n > 0]
    return vals or None


def _dedup_sorted_positive_ints(vals: Sequence[int]) -> List[int]:
    return sorted({int(v) for v in vals if int(v) > 0})


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _normalize_cuda_arch(arch: str) -> str:
    low = str(arch or "").lower().strip()
    if "sm_100" in low or "sm100" in low or "blackwell" in low or "b200" in low or "b100" in low:
        return "sm_100"
    if "sm_90" in low or "sm90" in low or "hopper" in low or "h100" in low or "h200" in low:
        return "sm_90"
    m = re.search(r"sm_(\d+)", low)
    if m:
        return f"sm_{m.group(1)}"
    return "sm_90"


def _normalize_amd_arch(arch: str) -> str:
    low = str(arch or "").lower().strip()
    if "gfx950" in low or "mi355" in low or "mi350" in low:
        return "gfx950"
    if "gfx942" in low or "mi300" in low or "mi325" in low:
        return "gfx942"
    m = re.search(r"gfx[0-9][0-9a-f]{2,3}", low)
    if m:
        return m.group(0)
    return "gfx942"


# ---------------------------------------------------------------------------
# Framework Adapters
# ---------------------------------------------------------------------------
@runtime_checkable
class FrameworkAdapter(Protocol):
    name: str

    def detect(self, rootfs_or_files: RootfsOrFiles) -> bool:
        ...

    def extra_search_roots(self) -> List[str]:
        ...

    def extract(
        self,
        rootfs_or_files: RootfsOrFiles,
        *,
        arch: str = "gfx942",
        model_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ...


class BaseFrameworkAdapter:
    name: str = "generic"

    def detect(self, rootfs_or_files: RootfsOrFiles) -> bool:
        return False

    def extra_search_roots(self) -> List[str]:
        return []

    def extract(
        self,
        rootfs_or_files: RootfsOrFiles,
        *,
        arch: str = "gfx942",
        model_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class SGLangAdapter(BaseFrameworkAdapter):
    """Describes and delegates to the existing SGLang extraction hooks in hsim_image_ingest.py."""

    name = "sglang"

    def detect(self, rootfs_or_files: RootfsOrFiles) -> bool:
        if isinstance(rootfs_or_files, Mapping):
            return any(
                ("sglang/srt/" in k.replace("\\", "/") or k.replace("\\", "/").endswith("sglang/srt/server_args.py"))
                for k in rootfs_or_files
            )
        root = os.fspath(rootfs_or_files)
        if not os.path.isdir(root):
            return False
        for dp, dns, _fns in os.walk(root):
            dns[:] = [d for d in dns if d not in _SKIP_DIRS]
            base = os.path.basename(dp)
            if base == "sglang" and os.path.isdir(os.path.join(dp, "srt")):
                return True
            if base == "srt" and os.path.isdir(os.path.join(dp, "models")):
                return True
        return False

    def extra_search_roots(self) -> List[str]:
        return ["/sgl-workspace/sglang", "/sgl-workspace/aiter", "/sgl-workspace/mori"]

    def extract(
        self,
        rootfs_or_files: RootfsOrFiles,
        *,
        arch: str = "gfx942",
        model_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hooks = {
            "server_args": ["sglang/srt/arg_groups/fields/*.py", "sglang/srt/server_args.py"],
            "all2all_ep": ["sglang/srt/layers/moe/token_dispatcher/moriep.py", "mori/ops/tuning_configs/*.json"],
            "custom_all_reduce": ["aiter/csrc/custom_all_reduce.cuh", "sglang/srt/distributed/device_communicators/"],
            "graph_capture": ["sglang/srt/model_executor/cuda_graph_runner.py"],
            "tuning_tables": ["aiter_meta/tuned_gemm*.csv", "aiter_meta/tuned_fmoe*.csv", "flydsl/mega_moe_config.py"],
        }
        return {
            "framework": self.name,
            "delegated": True,
            "delegated_hooks": hooks,
            "graph_capture_and_jit": {
                "capture_mode": "full_decode_only",
                "capture_buckets": [],
                "pad_strategy": "pad_to_next_bucket",
                "replay_launch_overhead_cyc": 800,
                "eager_fallback_launch_overhead_cyc": 6000,
                "fusion_passes": {},
                "jit_inventory": [],
                "source": "sglang_adapter_delegated",
            },
            "comm_micro_mechanisms": {
                "sdma": {
                    "enabled_default": False,
                    "env_gate": "HSA_ENABLE_SDMA",
                    "min_bytes_threshold": 16384,
                    "engines_per_gpu": 16,
                    "queue_depth": 64,
                    "uses_bcst": False,
                    "uses_atomic_signal": True,
                    "signal_vc": "lat",
                    "data_vc": "bulk",
                },
                "custom_all_reduce": {
                    "one_to_two_stage_threshold_bytes": 524288,
                    "quick_reduce_threshold_bytes": 1048576,
                    "quick_reduce_modes": ["int4", "fp4", "int3"],
                    "fused_rmsnorm": True,
                    "max_blocks": 36,
                    "threads_per_block": 512,
                },
                "collectives": {
                    "rccl_mscclpp_present": False,
                    "sharp_supported": False,
                    "protocol_thresholds": {"ll_max_bytes": 65536, "ll128_max_bytes": 524288},
                    "env_snapshot": {},
                },
            },
            "kernel_geometry_v2": {
                "source_precedence": list(_DEFAULT_SOURCE_PRECEDENCE),
                "entries": [],
            },
            "memory_patterns": {"entries": []},
            "host_launch_specs_patch": {"io": {}, "compute": {}},
            "extraction_disclosures": _build_disclosures(source="sglang_adapter"),
        }


_VLLM_MOE_CFG_RE = re.compile(
    r"E=(?P<E>\d+)\s*,\s*N=(?P<N>\d+)\s*,\s*device_name=(?P<dev>[^/,\\]+?)(?:\s*,\s*dtype=(?P<dtype>[^/,\\]+?))?\.json$",
    re.IGNORECASE,
)


class VllmAdapter(BaseFrameworkAdapter):
    """Static offline extractor for vLLM images/source trees (no GPU, no eval())."""

    name = "vllm"

    def detect(self, rootfs_or_files: RootfsOrFiles) -> bool:
        if isinstance(rootfs_or_files, Mapping):
            paths = [k.replace("\\", "/").lower() for k in rootfs_or_files]
            return any(
                "vllm/config.py" in p
                or "vllm/vllm_config.py" in p
                or "vllm/engine/arg_utils.py" in p
                or "vllm/distributed/device_communicators/all2all.py" in p
                or bool(_VLLM_MOE_CFG_RE.search(p))
                for p in paths
            )
        root = os.fspath(rootfs_or_files)
        if not os.path.isdir(root):
            return False
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in _SKIP_DIRS]
            base = os.path.basename(dp)
            if base == "vllm" and (
                "config.py" in fns
                or "vllm_config.py" in fns
                or "engine" in dns
                or "distributed" in dns
                or "model_executor" in dns
            ):
                return True
            if any(_VLLM_MOE_CFG_RE.search(fn) for fn in fns):
                return True
        return False

    def extra_search_roots(self) -> List[str]:
        return ["/vllm-workspace", "/opt/vllm", "/usr/local/lib"]

    def _extract_cudagraph_config(self, files: Mapping[str, str]) -> Dict[str, Any]:
        capture_sizes: List[int] = []
        capture_mode = "piecewise"
        sources: List[str] = []
        fusion_passes: Dict[str, bool] = {}

        cand_paths = [
            p for p in sorted(files)
            if p.endswith(".py") and any(
                tok in p.lower()
                for tok in ("config.py", "vllm_config.py", "compilation.py", "arg_utils.py", "vllm/config/")
            )
        ]
        for rel in cand_paths:
            src = files[rel]
            if "cudagraph" not in src.lower() and "compilationconfig" not in src.lower() and "fusion" not in src.lower():
                continue
            found_here = False
            try:
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    target_name = ""
                    val_node: Optional[ast.AST] = None
                    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        target_name = node.target.id
                        val_node = node.value
                    elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        target_name = node.targets[0].id
                        val_node = node.value
                    if target_name == "cudagraph_capture_sizes" and val_node is not None:
                        vals = _ast_extract_int_list(val_node)
                        if vals:
                            capture_sizes = _dedup_sorted_positive_ints(vals)
                            found_here = True
                    elif target_name in ("cudagraph_mode", "mode") and isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                        mode_s = val_node.value.lower().strip()
                        if mode_s in ("full", "full_decode_only", "piecewise", "full_and_piecewise", "none"):
                            capture_mode = mode_s
                            found_here = True
                    elif target_name in ("cudagraph_mode", "mode") and isinstance(val_node, ast.Attribute):
                        attr_s = val_node.attr.lower().strip()
                        if attr_s in ("full", "full_decode_only", "piecewise", "full_and_piecewise", "none"):
                            capture_mode = attr_s
                            found_here = True
                    elif target_name in ("enable_fusion", "enable_rmsnorm_quant_fusion", "enable_fp8_fusion") and isinstance(val_node, ast.Constant) and isinstance(val_node.value, bool):
                        fusion_passes[target_name] = bool(val_node.value)
            except SyntaxError:
                pass

            if not capture_sizes:
                m_list = re.search(
                    r"cudagraph_capture_sizes[^=\n]{0,80}=\s*(?:field\s*\([^)]*default_factory\s*=\s*lambda\s*:\s*)?[\[\(]([\d\s,]+)[\]\)]",
                    src,
                )
                if m_list:
                    vals = _parse_int_list_regex(m_list.group(1))
                    if vals:
                        capture_sizes = _dedup_sorted_positive_ints(vals)
                        found_here = True
            if capture_mode == "piecewise":
                m_mode = re.search(
                    r"cudagraph_mode\s*[:=][^\n]{0,60}?(FULL_AND_PIECEWISE|FULL_DECODE_ONLY|PIECEWISE|FULL)\b",
                    src,
                    re.IGNORECASE,
                )
                if m_mode:
                    capture_mode = m_mode.group(1).lower()
                    found_here = True
            if found_here:
                sources.append(rel)

        return {
            "capture_mode": capture_mode,
            "capture_buckets": capture_sizes,
            "pad_strategy": "pad_to_next_bucket",
            "replay_launch_overhead_cyc": 800,
            "eager_fallback_launch_overhead_cyc": 6000,
            "fusion_passes": fusion_passes,
            "jit_inventory": [],
            "sources": sources,
        }

    def _extract_all2all_config(self, files: Mapping[str, str]) -> Dict[str, Any]:
        backends: List[str] = []
        default_backend = ""
        sources: List[str] = []
        block_num = 0
        warp_num = 0
        rdma_block_num = 0
        max_tokens = 0
        enable_sdma = False
        two_stage_thresh = 0

        backend_tokens = (
            "deepep_high_throughput",
            "deepep_low_latency",
            "flashinfer_all2allv",
            "allgather_reducescatter",
            "mori",
            "deepep",
            "pplx",
            "naive",
        )

        cand_paths = [
            p for p in sorted(files)
            if p.endswith((".py", ".cuh", ".h")) and any(
                tok in p.lower()
                for tok in ("all2all", "ep_comm", "device_communicators", "custom_all_reduce", "arg_utils.py", "config.py")
            )
        ]
        for rel in cand_paths:
            src = files[rel]
            low = src.lower()
            hit = False
            for bt in backend_tokens:
                if bt in low and bt not in backends:
                    backends.append(bt)
                    hit = True
            if not default_backend:
                m_def = re.search(
                    r"(?:all2all_backend|ep_comm(?:_backend)?|VLLM_ALL2ALL_BACKEND)\s*(?::[^=]+)?=\s*['\"]([a-zA-Z0-9_-]+)['\"]",
                    src,
                )
                if m_def:
                    default_backend = m_def.group(1).lower()
                    hit = True
            if not block_num:
                m_bn = re.search(r"\b(?:num_sms|num_channels|block_num|kMaxBlocks|max_blocks)\s*(?::[^=]+)?=\s*(\d+)", src)
                if m_bn:
                    block_num = _safe_int(m_bn.group(1))
                    hit = True
            if not warp_num:
                m_wn = re.search(r"\b(?:warp_num_per_block|warps_per_block|num_warps)\s*(?::[^=]+)?=\s*(\d+)", src)
                if m_wn:
                    warp_num = _safe_int(m_wn.group(1))
                    hit = True
            if not rdma_block_num:
                m_rb = re.search(r"\brdma_block_num\s*(?::[^=]+)?=\s*(\d+)", src)
                if m_rb:
                    rdma_block_num = _safe_int(m_rb.group(1))
                    hit = True
            if not max_tokens:
                m_mt = re.search(r"\b(?:max_num_tokens_per_rank|max_num_inp_token_per_rank)\s*(?::[^=]+)?=\s*(\d+)", src)
                if m_mt:
                    max_tokens = _safe_int(m_mt.group(1))
                    hit = True
            if re.search(r"\benable_sdma\s*=\s*True\b", src) or re.search(r"\bHSA_ENABLE_SDMA\s*=\s*['\"]?1", src):
                enable_sdma = True
                hit = True
            if not two_stage_thresh:
                m_ts = re.search(r"\b(?:two_stage_threshold_bytes|kTwoStageThreshold)\s*(?::[^=]+)?=\s*(\d+)", src)
                if m_ts:
                    two_stage_thresh = _safe_int(m_ts.group(1))
                    hit = True
            if hit:
                sources.append(rel)

        if not default_backend and backends:
            default_backend = backends[0]

        return {
            "present": bool(sources),
            "default_backend": default_backend,
            "supported_backends": backends,
            "block_num": block_num,
            "warp_num_per_block": warp_num,
            "rdma_block_num": rdma_block_num,
            "max_num_tokens_per_rank": max_tokens,
            "enable_sdma": enable_sdma,
            "two_stage_threshold_bytes": two_stage_thresh,
            "sources": sources,
        }

    def _extract_triton_moe_configs(
        self,
        files: Mapping[str, str],
        *,
        arch: str = "gfx942",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        geom_entries: List[Dict[str, Any]] = []
        fmoe_rules: List[Dict[str, Any]] = []
        cfg_files: List[str] = []

        wf_size = 32 if arch.startswith("sm_") else 64
        for rel in sorted(files):
            m = _VLLM_MOE_CFG_RE.search(os.path.basename(rel))
            if not m:
                continue
            try:
                raw = json.loads(files[rel])
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(raw, (dict, list)):
                continue
            cfg_files.append(rel)
            experts = _safe_int(m.group("E"))
            inter_dim = _safe_int(m.group("N"))
            dev_name = str(m.group("dev") or "").strip()
            dtype = str(m.group("dtype") or "fp8").strip().lower()

            bucket_rows: List[Tuple[int, Dict[str, Any]]] = []
            if isinstance(raw, dict):
                # Check flat dict vs token-bucketed dict {"1": {...}, "16": {...}}
                if any(k in raw for k in ("BLOCK_SIZE_M", "block_size_m", "num_warps")):
                    bucket_rows.append((0, raw))
                else:
                    for bk, bv in raw.items():
                        if isinstance(bv, dict):
                            bucket_rows.append((_safe_int(bk), bv))
            else:
                for row in raw:
                    if isinstance(row, dict):
                        bucket_rows.append((_safe_int(row.get("M") or row.get("token") or 0), row))

            for tok_bucket, cfg in sorted(bucket_rows, key=lambda pair: pair[0]):
                bm = _safe_int(cfg.get("BLOCK_SIZE_M") if "BLOCK_SIZE_M" in cfg else cfg.get("block_size_m"))
                bn = _safe_int(cfg.get("BLOCK_SIZE_N") if "BLOCK_SIZE_N" in cfg else cfg.get("block_size_n"))
                bk = _safe_int(cfg.get("BLOCK_SIZE_K") if "BLOCK_SIZE_K" in cfg else cfg.get("block_size_k"))
                nw = _safe_int(cfg.get("num_warps") if "num_warps" in cfg else cfg.get("NUM_WARPS"), default=4)
                ns = _safe_int(cfg.get("num_stages") if "num_stages" in cfg else cfg.get("NUM_STAGES"), default=2)
                gm = _safe_int(cfg.get("GROUP_SIZE_M") if "GROUP_SIZE_M" in cfg else cfg.get("group_size_m"), default=8)
                kid = f"vllm_triton_moe_E{experts}_N{inter_dim}_M{tok_bucket}"
                geom_entries.append({
                    "kernel_id": kid,
                    "arch": arch,
                    "device_name": dev_name,
                    "dtype": dtype,
                    "experts": experts,
                    "inter_dim": inter_dim,
                    "token_bucket": tok_bucket,
                    "BLOCK_SIZE_M": bm,
                    "BLOCK_SIZE_N": bn,
                    "BLOCK_SIZE_K": bk,
                    "num_warps": nw,
                    "num_stages": ns,
                    "group_size_m": gm,
                    "wavefront_size": wf_size,
                    "max_flat_workgroup_size": nw * wf_size,
                    "xcd_swizzle": {
                        "kind": "group_m",
                        "group_size_m": gm,
                        "xcd_stripe": bool(arch.startswith("gfx9")),
                    },
                    "scheduling_mode": "wave_quantized",
                    "grid_expr_ast": {
                        "kind": "cdiv_2d",
                        "tile_m": bm or 64,
                        "tile_n": bn or 128,
                        "split_k": 1,
                    },
                    "source": "vllm_triton_moe_json",
                    "config_file": rel,
                })
                fmoe_rules.append({
                    "token": tok_bucket,
                    "model_dim": 0,
                    "inter_dim": inter_dim,
                    "expert": experts,
                    "topk": 0,
                    "block_m": bm,
                    "block_n": bn,
                    "block_k": bk,
                    "num_warps": nw,
                    "num_stages": ns,
                    "group_size_m": gm,
                    "ksplit": 0,
                    "run_1stage": False,
                    "kernel_name": kid,
                })

        return geom_entries, fmoe_rules, cfg_files

    def extract(
        self,
        rootfs_or_files: RootfsOrFiles,
        *,
        arch: str = "gfx942",
        model_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        files = _collect_text_files(rootfs_or_files)
        gcj = self._extract_cudagraph_config(files)
        a2a = self._extract_all2all_config(files)
        geom_entries, fmoe_rules, moe_cfg_files = self._extract_triton_moe_configs(files, arch=arch)

        all_bm = sorted({int(r["block_m"]) for r in fmoe_rules if int(r.get("block_m") or 0) > 0})
        median_bm = all_bm[len(all_bm) // 2] if all_bm else 64

        extra_disc: List[Dict[str, Any]] = []
        if not gcj["capture_buckets"]:
            extra_disc.append(_make_disclosure(
                "L3",
                "l3.vllm_cudagraph_buckets_missing",
                "fallback",
                "No cudagraph_capture_sizes list was found in vLLM config files; capture bucket padding falls back to defaults.",
                affects=["graph_capture_and_jit", "small_batch_latency"],
                source="vllm_adapter",
                severity="major",
                direction="uncertain",
            ))
        if not moe_cfg_files:
            extra_disc.append(_make_disclosure(
                "L2",
                "l2.vllm_triton_moe_configs_missing",
                "fallback",
                "No vLLM Triton MoE E=*,N=*,device_name=*.json tuning configs were found.",
                affects=["kernel_geometry_v2", "fmoe"],
                source="vllm_adapter",
                severity="info",
                direction="uncertain",
            ))

        comm_micro = {
            "sdma": {
                "enabled_default": bool(a2a["enable_sdma"]),
                "env_gate": "HSA_ENABLE_SDMA" if arch.startswith("gfx") else "CUDA_ENABLE_TMA",
                "min_bytes_threshold": 16384,
                "engines_per_gpu": 16,
                "queue_depth": 64,
                "uses_bcst": False,
                "uses_atomic_signal": True,
                "signal_vc": "lat",
                "data_vc": "bulk",
            },
            "custom_all_reduce": {
                "one_to_two_stage_threshold_bytes": int(a2a["two_stage_threshold_bytes"] or 524288),
                "quick_reduce_threshold_bytes": 1048576,
                "quick_reduce_modes": [],
                "fused_rmsnorm": False,
                "max_blocks": int(a2a["block_num"] or 36),
                "threads_per_block": int((a2a["warp_num_per_block"] or 8) * (32 if arch.startswith("sm_") else 64)),
            },
            "collectives": {
                "rccl_mscclpp_present": False,
                "sharp_supported": False,
                "protocol_thresholds": {"ll_max_bytes": 65536, "ll128_max_bytes": 524288},
                "env_snapshot": {},
            },
            "all2all": a2a,
        }

        mori_ep_patch: Dict[str, Any] = {}
        if a2a["present"]:
            mori_ep_patch = {
                "present": True,
                "block_num_default": int(a2a["block_num"] or 0),
                "warp_num_per_block": int(a2a["warp_num_per_block"] or 0),
                "rdma_block_num": int(a2a["rdma_block_num"] or 0),
                "max_num_inp_token_per_rank": int(a2a["max_num_tokens_per_rank"] or 0),
                "configs_by_mode": {
                    "intranode": {
                        "block_num": int(a2a["block_num"] or 0),
                        "warp_num_per_block": int(a2a["warp_num_per_block"] or 0),
                        "rdma_block_num": int(a2a["rdma_block_num"] or 0),
                    }
                } if a2a["block_num"] else {},
                "tuning_tables": {"files": [], "dispatch": [], "combine": []},
                "sources": list(a2a["sources"]),
            }

        host_patch: Dict[str, Any] = {
            "io": {
                **({"mori_ep": mori_ep_patch} if mori_ep_patch else {}),
                "custom_all_reduce": {
                    "present": bool(a2a["block_num"] or a2a["two_stage_threshold_bytes"]),
                    "max_blocks": int(a2a["block_num"] or 0),
                    "threads_per_block": int((a2a["warp_num_per_block"] or 8) * (32 if arch.startswith("sm_") else 64)),
                    "two_stage_threshold_bytes": int(a2a["two_stage_threshold_bytes"] or 0),
                    "sources": list(a2a["sources"]),
                },
            },
            "compute": {
                "aiter_gemm": {"present": False, "total_rows": 0, "files": [], "rules": []},
                "aiter_fmoe": {
                    "present": bool(fmoe_rules),
                    "total_rows": len(fmoe_rules),
                    "files": moe_cfg_files,
                    "default_2stage": True,
                    "median_block_m": median_bm,
                    "rules": fmoe_rules,
                },
            },
        }

        mem_patterns: List[Dict[str, Any]] = []
        if geom_entries:
            mem_patterns.append({
                "kernel_id": geom_entries[0]["kernel_id"],
                "global_load_pattern": "gather(16)",
                "global_store_pattern": "coalesced",
                "lds_width": "r128",
                "lds_pattern": "coalesced",
                "lds_xor_swizzle": True,
                "weight_preshuffle": False,
                "kv_layout": None,
                "addr_table_ref": "",
                "confidence": "source_verified",
            })

        return {
            "framework": self.name,
            "delegated": False,
            "graph_capture_and_jit": gcj,
            "comm_micro_mechanisms": comm_micro,
            "kernel_geometry_v2": {
                "source_precedence": list(_DEFAULT_SOURCE_PRECEDENCE),
                "entries": geom_entries,
            },
            "memory_patterns": {"entries": mem_patterns},
            "host_launch_specs_patch": host_patch,
            "extraction_disclosures": _build_disclosures(source="vllm_adapter", extra_entries=extra_disc),
        }


# ---------------------------------------------------------------------------
# GPU Backend Adapters
# ---------------------------------------------------------------------------
@runtime_checkable
class GpuBackendAdapter(Protocol):
    name: str
    binary_exts: Tuple[str, ...]
    wavefront_size: int

    def detect(self, rootfs_or_files: RootfsOrFiles, arch: str = "auto") -> bool:
        ...

    def arch_spec(self, arch: str) -> Dict[str, Any]:
        ...

    def extract(self, rootfs_or_files: RootfsOrFiles, *, arch: str = "auto") -> Dict[str, Any]:
        ...


class BaseGpuBackendAdapter:
    name: str = "generic"
    binary_exts: Tuple[str, ...] = (".htr",)
    wavefront_size: int = 64

    def detect(self, rootfs_or_files: RootfsOrFiles, arch: str = "auto") -> bool:
        return False

    def arch_spec(self, arch: str) -> Dict[str, Any]:
        raise NotImplementedError

    def extract(self, rootfs_or_files: RootfsOrFiles, *, arch: str = "auto") -> Dict[str, Any]:
        raise NotImplementedError


class AmdgcnBackendAdapter(BaseGpuBackendAdapter):
    """AMD CDNA3/CDNA4 (gfx942/gfx950) conventions wrapper."""

    name = "amdgcn"
    binary_exts = (".co", ".hsaco")
    wavefront_size = 64

    _ARCH_SPECS: Dict[str, Dict[str, Any]] = {
        "gfx942": {
            "arch": "gfx942",
            "family": "CDNA3",
            "wavefront_size": 64,
            "lds_bytes_per_cu": 65536,  # 64 KiB
            "vgprs_per_simd": 512,
            "sgprs_per_simd": 800,
            "simds_per_cu": 4,
            "max_waves_per_cu": 32,
            "binary_exts": [".co", ".hsaco"],
        },
        "gfx950": {
            "arch": "gfx950",
            "family": "CDNA4",
            "wavefront_size": 64,
            "lds_bytes_per_cu": 163840,  # 160 KiB
            "vgprs_per_simd": 512,
            "sgprs_per_simd": 800,
            "simds_per_cu": 4,
            "max_waves_per_cu": 32,
            "binary_exts": [".co", ".hsaco"],
        },
    }

    def detect(self, rootfs_or_files: RootfsOrFiles, arch: str = "auto") -> bool:
        low_arch = str(arch or "").lower()
        if low_arch.startswith("gfx"):
            return True
        if isinstance(rootfs_or_files, Mapping):
            return any(k.lower().endswith((".co", ".hsaco")) or "gfx942" in k.lower() or "gfx950" in k.lower() for k in rootfs_or_files)
        root = os.fspath(rootfs_or_files)
        if not os.path.isdir(root):
            return False
        for _dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in _SKIP_DIRS]
            if any(fn.lower().endswith((".co", ".hsaco")) for fn in fns):
                return True
        return False

    def arch_spec(self, arch: str = "gfx942") -> Dict[str, Any]:
        norm = _normalize_amd_arch(arch)
        return dict(self._ARCH_SPECS.get(norm, self._ARCH_SPECS["gfx942"]))

    def theoretical_waves_per_cu(
        self,
        *,
        vgpr_count: int = 0,
        sgpr_count: int = 0,
        lds_bytes: int = 0,
        max_flat_workgroup_size: int = 256,
        arch: str = "gfx942",
    ) -> int:
        spec = self.arch_spec(arch)
        limits = [int(spec["max_waves_per_cu"])]
        if vgpr_count > 0:
            vgpr_gran = ((vgpr_count + 3) // 4) * 4
            limits.append((spec["vgprs_per_simd"] // max(1, vgpr_gran)) * spec["simds_per_cu"])
        if sgpr_count > 0:
            sgpr_gran = ((sgpr_count + 7) // 8) * 8
            limits.append((spec["sgprs_per_simd"] // max(1, sgpr_gran)) * spec["simds_per_cu"])
        if lds_bytes > 0:
            waves_per_wg = max(1, (max(1, max_flat_workgroup_size) + 63) // 64)
            wgs_per_cu = spec["lds_bytes_per_cu"] // lds_bytes
            limits.append(wgs_per_cu * waves_per_wg)
        return max(1, min(int(spec["max_waves_per_cu"]), min(limits)))

    def extract(self, rootfs_or_files: RootfsOrFiles, *, arch: str = "auto") -> Dict[str, Any]:
        norm = _normalize_amd_arch(arch if arch and arch != "auto" else "gfx942")
        return {
            "backend": self.name,
            "arch": norm,
            "arch_spec": self.arch_spec(norm),
            "kernel_geometry_v2": {"source_precedence": list(_DEFAULT_SOURCE_PRECEDENCE), "entries": []},
            "htr_traces": {},
            "kernel_entries": [],
            "extraction_disclosures": [],
        }


_CUOBJDUMP_FUNC_RE = re.compile(r"^\s*(?:Function|Kernel)\s+([^\s:]+)\s*:", re.IGNORECASE)
_CUOBJDUMP_ARCH_RE = re.compile(r"\b(sm_\d+[a-z]?)\b", re.IGNORECASE)
_CUOBJDUMP_KV_RE = re.compile(r"\b(REG|STACK|SHARED|LOCAL|SURFACE|TEXTURE|USED)\s*:\s*(\d+)", re.IGNORECASE)
_CUOBJDUMP_CONST_RE = re.compile(r"\bCONSTANT\[(\d+)\]\s*:\s*(\d+)", re.IGNORECASE)
_SASS_PREFIX_RE = re.compile(r"^\s*(?:/\*[0-9a-fA-FxX]+\*/\s*)?(?:@!?[A-Za-z0-9_]+\s+)?")


class CudaBackendAdapter(BaseGpuBackendAdapter):
    """NVIDIA Hopper (sm_90) / Blackwell (sm_100) adapter: cuobjdump -res-usage + nvdisasm SASS -> HTR."""

    name = "cuda"
    binary_exts = (".cubin", ".htr")
    wavefront_size = 32

    _ARCH_SPECS: Dict[str, Dict[str, Any]] = {
        "sm_90": {
            "arch": "sm_90",
            "family": "Hopper",
            "wavefront_size": 32,
            "max_warps_per_sm": 64,
            "max_threads_per_sm": 2048,
            "max_blocks_per_sm": 32,
            "regs_per_sm": 65536,
            "regs_per_multiprocessor_alloc_unit": 256,
            "max_shared_per_sm": 233472,  # 228 KiB
            "shared_alloc_unit": 128,
            "default_block_threads": 128,
            "binary_exts": [".cubin", ".htr"],
        },
        "sm_100": {
            "arch": "sm_100",
            "family": "Blackwell",
            "wavefront_size": 32,
            "max_warps_per_sm": 64,
            "max_threads_per_sm": 2048,
            "max_blocks_per_sm": 32,
            "regs_per_sm": 65536,
            "regs_per_multiprocessor_alloc_unit": 256,
            "max_shared_per_sm": 233472,  # 228 KiB
            "shared_alloc_unit": 128,
            "default_block_threads": 128,
            "binary_exts": [".cubin", ".htr"],
        },
    }

    def detect(self, rootfs_or_files: RootfsOrFiles, arch: str = "auto") -> bool:
        low_arch = str(arch or "").lower()
        if low_arch.startswith("sm_"):
            return True
        if isinstance(rootfs_or_files, Mapping):
            return any(
                any(tok in k.lower() for tok in (".cubin", ".sass", ".nvdisasm", "cuobjdump", "res_usage", "res-usage", "sm_90", "sm_100"))
                for k in rootfs_or_files
            )
        root = os.fspath(rootfs_or_files)
        if not os.path.isdir(root):
            return False
        for _dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in _SKIP_DIRS]
            if any(
                any(tok in fn.lower() for tok in (".cubin", ".sass", ".nvdisasm", "cuobjdump", "res_usage", "res-usage", "sm_90", "sm_100"))
                for fn in fns
            ):
                return True
        return False

    def arch_spec(self, arch: str = "sm_90") -> Dict[str, Any]:
        norm = _normalize_cuda_arch(arch)
        return dict(self._ARCH_SPECS.get(norm, self._ARCH_SPECS["sm_90"]))

    def compute_theoretical_warps_per_sm(
        self,
        *,
        regs_per_thread: int = 0,
        shared_bytes: int = 0,
        threads_per_block: int = 128,
        arch: str = "sm_90",
    ) -> int:
        spec = self.arch_spec(arch)
        max_warps = int(spec["max_warps_per_sm"])
        block_threads = max(32, int(threads_per_block or spec["default_block_threads"]))
        warps_per_block = max(1, (block_threads + 31) // 32)
        limits = [max_warps, int(spec["max_blocks_per_sm"]) * warps_per_block]

        if regs_per_thread > 0:
            # Per-warp register allocation rounded to allocation unit (256 regs on sm_90/sm_100).
            unit = int(spec["regs_per_multiprocessor_alloc_unit"])
            regs_per_warp = ((regs_per_thread * 32 + unit - 1) // unit) * unit
            max_warps_by_reg = int(spec["regs_per_sm"]) // max(1, regs_per_warp)
            blocks_by_reg = max_warps_by_reg // warps_per_block
            limits.append(blocks_by_reg * warps_per_block if blocks_by_reg > 0 else max_warps_by_reg)

        if shared_bytes > 0:
            s_unit = int(spec["shared_alloc_unit"])
            aligned_smem = ((shared_bytes + s_unit - 1) // s_unit) * s_unit
            blocks_by_smem = int(spec["max_shared_per_sm"]) // max(1, aligned_smem)
            limits.append(blocks_by_smem * warps_per_block)

        return max(1, min(max_warps, min(limits)))

    def parse_cuobjdump_res_usage(
        self,
        text: str,
        *,
        arch: str = "sm_90",
        default_block_threads: int = 128,
    ) -> List[Dict[str, Any]]:
        """Parse `cuobjdump -res-usage` output into normalized `kernel_geometry_v2` entries."""
        norm_arch = _normalize_cuda_arch(arch)
        entries: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None
        seen_arch = norm_arch

        def _flush() -> None:
            nonlocal current
            if current is None:
                return
            reg = int(current["reg_count"])
            smem = int(current["shared_bytes"])
            cur_arch = str(current["arch"])
            warps_per_sm = self.compute_theoretical_warps_per_sm(
                regs_per_thread=reg,
                shared_bytes=smem,
                threads_per_block=default_block_threads,
                arch=cur_arch,
            )
            current["theoretical_warps_per_sm"] = warps_per_sm
            current["max_flat_workgroup_size"] = int(default_block_threads)
            current["wavefront_size"] = 32
            current["lds_bytes"] = smem
            current["private_bytes"] = int(current["stack_bytes"]) + int(current["local_bytes"])
            current["scheduling_mode"] = "wave_quantized"
            current["source"] = "cuobjdump_res_usage"
            entries.append(current)
            current = None

        for raw_line in str(text or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m_arch = _CUOBJDUMP_ARCH_RE.search(line)
            if m_arch and ("arch" in line.lower() or "code for" in line.lower() or line.lower().startswith("sm_")):
                seen_arch = _normalize_cuda_arch(m_arch.group(1))
                continue
            m_fn = _CUOBJDUMP_FUNC_RE.match(line)
            if m_fn:
                _flush()
                sym = m_fn.group(1).strip()
                current = {
                    "kernel_id": sym,
                    "symbol": sym,
                    "arch": seen_arch,
                    "reg_count": 0,
                    "regs_per_thread": 0,
                    "stack_bytes": 0,
                    "shared_bytes": 0,
                    "local_bytes": 0,
                    "constant_bytes": 0,
                    "constant_banks": {},
                    "surface_count": 0,
                    "texture_count": 0,
                }
                continue
            if current is None:
                continue
            for m_kv in _CUOBJDUMP_KV_RE.finditer(line):
                key = m_kv.group(1).upper()
                val = int(m_kv.group(2))
                if key in ("REG", "USED"):
                    current["reg_count"] = max(int(current["reg_count"]), val)
                    current["regs_per_thread"] = current["reg_count"]
                elif key == "STACK":
                    current["stack_bytes"] = val
                elif key == "SHARED":
                    current["shared_bytes"] = val
                elif key == "LOCAL":
                    current["local_bytes"] = val
                elif key == "SURFACE":
                    current["surface_count"] = val
                elif key == "TEXTURE":
                    current["texture_count"] = val
            for m_c in _CUOBJDUMP_CONST_RE.finditer(line):
                bank = int(m_c.group(1))
                cbytes = int(m_c.group(2))
                current["constant_banks"][str(bank)] = cbytes
                current["constant_bytes"] = sum(int(v) for v in current["constant_banks"].values())

        _flush()
        return entries

    def translate_sass_line(
        self,
        line: str,
        *,
        offset_cursor: int = 0,
    ) -> Tuple[Optional[str], int]:
        """Translate one `nvdisasm -gi` style SASS instruction line into HTR IR text.

        Returns `(htr_line_or_None, next_offset_cursor)`.
        """
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "#", ";", ".", "Function ", "/*end")):
            return None, offset_cursor
        # Remove inline trailing comments and semicolons.
        body = re.sub(r"//.*$", "", stripped)
        body = _SASS_PREFIX_RE.sub("", body).rstrip(";").strip()
        if not body:
            return None, offset_cursor

        mnemonic_tok = body.split()[0].upper()
        parts = mnemonic_tok.split(".")
        base = parts[0]

        def _next_addr(base_va: int = 0x0100000000, step: int = 256) -> Tuple[str, int]:
            addr = base_va + offset_cursor
            return f"0x{addr:010x}", offset_cursor + step

        if base == "BAR" and len(parts) >= 2 and parts[1] == "SYNC":
            return "BARRIER", offset_cursor
        if base == "CP" and len(parts) >= 2 and parts[1] == "ASYNC":
            addr, nxt = _next_addr(0x0100000000, 256)
            return f"ASYNC {addr} 4 domain=local", nxt
        if base == "LDG":
            addr, nxt = _next_addr(0x0100000000, 256)
            nlines = 4 if "128" in parts else (2 if "64" in parts else 1)
            return f"LD {addr} {nlines} domain=local", nxt
        if base == "STG":
            addr, nxt = _next_addr(0x0200000000, 256)
            nlines = 4 if "128" in parts else (2 if "64" in parts else 1)
            return f"ST {addr} {nlines} domain=local", nxt
        if base in ("ATOMG", "REDG"):
            addr, nxt = _next_addr(0x0200000000, 64)
            op_name = "add"
            for candidate in ("MIN", "MAX", "CAS", "SWAP", "INC", "DEC", "AND", "OR", "XOR", "ADD"):
                if candidate in parts:
                    op_name = candidate.lower()
                    break
            dtype = "f32" if "F32" in parts else ("i64" if ("64" in parts or "S64" in parts or "U64" in parts) else "i32")
            scope = "system" if "SYS" in parts else "device"
            return f"ATOMIC {addr} 1 op={op_name} dtype={dtype} scope={scope} domain=local", nxt
        if base in ("WGMMA", "HMMA", "MMA"):
            return "MFMA 16", offset_cursor
        if base in ("LDS", "STS"):
            width = "r128" if ("128" in parts and base == "LDS") else (
                "w128" if ("128" in parts and base == "STS") else ("b64" if "64" in parts else "b32")
            )
            return f"LDS 1 {width} pattern=coalesced", offset_cursor
        if base in ("TMA", "UTMA"):
            src_addr, _ = _next_addr(0x0100000000, 0)
            dst_addr, nxt = _next_addr(0x0200000000, 1024)
            return f"SDMA {src_addr} {dst_addr} 4096 domain=local vc=bulk", nxt
        if base in ("LDGDEPBAR", "DEPBAR"):
            return "WAITCNT 0 0 -1", offset_cursor
        if base == "EXIT":
            return "EXIT", offset_cursor
        return None, offset_cursor

    def translate_sass_to_htr(
        self,
        sass_text: str,
        *,
        kernel_name: str = "cuda_kernel",
        arch: str = "sm_90",
        gpus: int = 1,
        grid: int = 1,
        block: int = 128,
        include_wrapper: bool = True,
        res_usage: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Translate a SASS snippet (`nvdisasm -gi` style) into valid HTR IR accepted by heterosim_cpu."""
        norm_arch = _normalize_cuda_arch(arch)
        cursor = 0
        body_lines: List[str] = []
        for raw in str(sass_text or "").splitlines():
            htr_line, cursor = self.translate_sass_line(raw, offset_cursor=cursor)
            if htr_line:
                body_lines.append(htr_line)
        if not body_lines or body_lines[-1] != "EXIT":
            body_lines.append("EXIT")

        if not include_wrapper:
            return "\n".join(body_lines) + "\n"

        vgprs = int((res_usage or {}).get("reg_count") or 32)
        lds = int((res_usage or {}).get("shared_bytes") or 0)
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", str(kernel_name or "cuda_kernel"))
        lines = [
            f"HEADER schema_ver=2 arch={norm_arch} name={safe_name} grid={max(1, int(grid))} block={max(32, int(block))} gpus={max(1, int(gpus))}",
            "REGION 0x0100000000 0x0100000000 domain=local",
            "REGION 0x0200000000 0x0200000000 domain=local",
            f"WG gpu=0 xcd=0 vgprs={max(1, vgprs)} lds={max(0, lds)}",
            "WAVE",
        ]
        for bl in body_lines:
            lines.append(f"  {bl}")
        lines.extend(["ENDWAVE", "ENDWG"])
        return "\n".join(lines) + "\n"

    def extract(self, rootfs_or_files: RootfsOrFiles, *, arch: str = "auto") -> Dict[str, Any]:
        files = _collect_text_files(rootfs_or_files)
        norm_arch = _normalize_cuda_arch(arch if arch and arch != "auto" else "sm_90")
        geom_entries: List[Dict[str, Any]] = []
        res_by_name: Dict[str, Dict[str, Any]] = {}
        htr_traces: Dict[str, str] = {}
        kernel_entries: List[Dict[str, Any]] = []
        extra_disc: List[Dict[str, Any]] = []

        # 1. Parse cuobjdump -res-usage files
        for rel in sorted(files):
            low = rel.lower()
            if any(tok in low for tok in ("res_usage", "res-usage", "cuobjdump")) and low.endswith(".txt"):
                parsed = self.parse_cuobjdump_res_usage(files[rel], arch=norm_arch)
                for entry in parsed:
                    geom_entries.append(entry)
                    res_by_name[entry["kernel_id"]] = entry

        # 2. Translate SASS / nvdisasm snippets into unified HTR IR traces
        for rel in sorted(files):
            low = rel.lower()
            if low.endswith((".sass", ".nvdisasm")) or ("nvdisasm" in low and low.endswith(".txt")):
                sass_src = files[rel]
                stem = os.path.splitext(os.path.basename(rel))[0]
                safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", stem)
                matched_res = res_by_name.get(stem)
                if matched_res is None:
                    # Match explicit `Function <sym>` header inside the SASS snippet.
                    for s_line in sass_src.splitlines():
                        m_fn = re.match(r"^\s*(?:Function|Kernel)\s+([^\s:]+)", s_line, re.IGNORECASE)
                        if m_fn and m_fn.group(1) in res_by_name:
                            matched_res = res_by_name[m_fn.group(1)]
                            break
                if matched_res is None:
                    # Match by substring against cuobjdump symbol names.
                    for g in geom_entries:
                        if stem.lower() in str(g.get("symbol") or "").lower():
                            matched_res = g
                            break
                if matched_res is None and len(geom_entries) == 1:
                    matched_res = geom_entries[0]
                htr_text = self.translate_sass_to_htr(
                    sass_src,
                    kernel_name=safe_stem,
                    arch=norm_arch,
                    res_usage=matched_res,
                )
                htr_fn = f"{safe_stem}_{norm_arch}.htr"
                htr_traces[htr_fn] = htr_text
                raw_b = htr_text.encode("utf-8")
                role = _infer_cuda_role(safe_stem)
                kernel_entries.append({
                    "id": f"cuda:{safe_stem}:{norm_arch}",
                    "filename": htr_fn,
                    "arch": norm_arch,
                    "role": role,
                    "precision": "bf16" if "bf16" in low else ("fp16" if "fp16" in low else "fp8"),
                    "source": "cuda_sass_htr",
                    "rel_path": f"co/{htr_fn}",
                    "has_binary": True,
                    "size_bytes": len(raw_b),
                    "sha256": hashlib.sha256(raw_b).hexdigest(),
                    "symbol": str((matched_res or {}).get("symbol") or safe_stem),
                    "max_flat_workgroup_size": int((matched_res or {}).get("max_flat_workgroup_size") or 128),
                    "extra": {
                        "backend": "cuda",
                        "origin_sass": rel,
                        "reg_count": int((matched_res or {}).get("reg_count") or 0),
                        "shared_bytes": int((matched_res or {}).get("shared_bytes") or 0),
                        "theoretical_warps_per_sm": int((matched_res or {}).get("theoretical_warps_per_sm") or 0),
                    },
                })

        # Ensure cuobjdump-only kernels without SASS snippets are still indexed
        indexed_syms = {ke["symbol"] for ke in kernel_entries}
        for g in geom_entries:
            if g["symbol"] in indexed_syms:
                continue
            kernel_entries.append({
                "id": f"cuda:{g['kernel_id']}:{g['arch']}",
                "filename": f"{re.sub(r'[^a-zA-Z0-9._-]', '_', g['kernel_id'])}.cubin",
                "arch": g["arch"],
                "role": _infer_cuda_role(g["kernel_id"]),
                "precision": "fp8",
                "source": "cuobjdump_res_usage",
                "rel_path": "",
                "has_binary": False,
                "size_bytes": 0,
                "sha256": "",
                "symbol": g["symbol"],
                "max_flat_workgroup_size": int(g.get("max_flat_workgroup_size") or 128),
                "extra": {
                    "backend": "cuda",
                    "reg_count": int(g.get("reg_count") or 0),
                    "shared_bytes": int(g.get("shared_bytes") or 0),
                    "theoretical_warps_per_sm": int(g.get("theoretical_warps_per_sm") or 0),
                },
            })

        extra_disc.append(_make_disclosure(
            "L2",
            "l2.cuda_sass_htr_translation",
            "approximation",
            "major",
            "uncertain",
            "CUDA SASS snippets are lowered to unified HTR IR executed on the CDNA-derived microarchitectural timing model.",
            ["kernel_cycles", "lds_timing", "mma_throughput"],
            "cuda_backend_adapter",
        ))
        return {
            "backend": self.name,
            "arch": norm_arch,
            "arch_spec": self.arch_spec(norm_arch),
            "kernel_geometry_v2": {
                "source_precedence": list(_DEFAULT_SOURCE_PRECEDENCE),
                "entries": geom_entries,
            },
            "htr_traces": htr_traces,
            "kernel_entries": kernel_entries,
            "extraction_disclosures": extra_disc,
        }


def _infer_cuda_role(name: str) -> str:
    low = str(name or "").lower()
    if any(k in low for k in ("allreduce", "all_reduce", "nccl")):
        return "comm_allreduce"
    if any(k in low for k in ("deepep", "nvshmem", "alltoall", "dispatch", "combine")):
        return "mori_comm"
    if "mla" in low:
        return "mla_decode"
    if "moe" in low or "fmoe" in low:
        return "fmoe_fp8"
    if "gemm" in low or "wgmma" in low or "mma" in low:
        return "gemm_fp8"
    if "norm" in low:
        return "glue_rmsnorm"
    if "rope" in low or "kv" in low:
        return "glue_rope_kv"
    return "other"


# ---------------------------------------------------------------------------
# Factory & Rootfs Catalog v2 Builder
# ---------------------------------------------------------------------------
def get_framework_adapter(name: str) -> BaseFrameworkAdapter:
    low = str(name or "sglang").lower().strip()
    if low == "vllm":
        return VllmAdapter()
    if low == "sglang":
        return SGLangAdapter()
    raise ValueError(f"Unsupported framework adapter: {name!r} (expected auto|sglang|vllm)")


def get_gpu_backend_adapter(name: str) -> BaseGpuBackendAdapter:
    low = str(name or "amdgcn").lower().strip()
    if low == "cuda":
        return CudaBackendAdapter()
    if low == "amdgcn":
        return AmdgcnBackendAdapter()
    raise ValueError(f"Unsupported GPU backend adapter: {name!r} (expected auto|amdgcn|cuda)")


def detect_framework_and_backend(
    rootfs_or_files: RootfsOrFiles,
    *,
    framework: str = "auto",
    backend: str = "auto",
    arch: str = "auto",
) -> Tuple[str, str, str]:
    """Auto-detect `(framework, backend, arch)` without importing GPU packages."""
    fw_req = str(framework or "auto").lower().strip()
    be_req = str(backend or "auto").lower().strip()
    ar_req = str(arch or "auto").lower().strip()

    if fw_req == "auto":
        if VllmAdapter().detect(rootfs_or_files):
            fw_res = "vllm"
        else:
            fw_res = "sglang"
    else:
        fw_res = fw_req

    if be_req == "auto":
        if ar_req.startswith("sm_") or CudaBackendAdapter().detect(rootfs_or_files, arch=ar_req):
            be_res = "cuda"
        else:
            be_res = "amdgcn"
    else:
        be_res = be_req

    if ar_req == "auto" or not ar_req:
        ar_res = "sm_90" if be_res == "cuda" else "gfx942"
    else:
        ar_res = _normalize_cuda_arch(ar_req) if be_res == "cuda" else _normalize_amd_arch(ar_req)

    return fw_res, be_res, ar_res


def _extract_cuda_htr_traces_impl(
    rootfs_dir: RootfsOrFiles,
    *,
    arch: str = "sm_90",
) -> Dict[str, str]:
    adapter = CudaBackendAdapter()
    res = adapter.extract(rootfs_dir, arch=arch)
    return dict(res.get("htr_traces") or {})


def extract_cuda_htr_traces(rootfs_dir: RootfsOrFiles, *, arch: str = "sm_90") -> Dict[str, str]:
    """Return `{htr_filename: htr_text}` translated from CUDA SASS snippets in `rootfs_dir`."""
    return _extract_cuda_htr_traces_impl(rootfs_dir, arch=arch)


def write_catalog_v2_bundle(
    dest_dir: str,
    catalog: Dict[str, Any],
    store: Dict[str, Any],
    *,
    htr_traces: Optional[Mapping[str, str]] = None,
) -> str:
    """Write `image_catalog.json`, `kernel_store.json`, and optional `co/*.htr` to `dest_dir`."""
    os.makedirs(dest_dir, exist_ok=True)
    if htr_traces:
        co_dir = os.path.join(dest_dir, "co")
        os.makedirs(co_dir, exist_ok=True)
        for fn, text in htr_traces.items():
            safe_fn = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(fn))
            if not safe_fn.endswith((".htr", ".htrb")):
                safe_fn += ".htr"
            with open(os.path.join(co_dir, safe_fn), "w", encoding="utf-8") as wf:
                wf.write(text)
    with open(os.path.join(dest_dir, "image_catalog.json"), "w", encoding="utf-8") as cf:
        json.dump(catalog, cf, indent=2, ensure_ascii=False)
    with open(os.path.join(dest_dir, "kernel_store.json"), "w", encoding="utf-8") as kf:
        json.dump(store, kf, indent=2, ensure_ascii=False)
    return dest_dir


def build_catalog_v2_from_rootfs(
    rootfs_dir: RootfsOrFiles,
    *,
    framework: str = "auto",
    backend: str = "auto",
    arch: str = "auto",
    catalog_id: str = "offline_v2",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build `(image_catalog_v2, kernel_store_v2)` from a rootfs directory or file dict.

    The returned pair matches the offline `KernelStore.load(..., include_builtin=False)` contract.
    """
    fw_name, be_name, eff_arch = detect_framework_and_backend(
        rootfs_dir,
        framework=framework,
        backend=backend,
        arch=arch,
    )
    fw_adapter = get_framework_adapter(fw_name)
    be_adapter = get_gpu_backend_adapter(be_name)

    fw_res = fw_adapter.extract(rootfs_dir, arch=eff_arch)
    be_res = be_adapter.extract(rootfs_dir, arch=eff_arch)

    geom_entries: List[Dict[str, Any]] = []
    geom_entries.extend(be_res.get("kernel_geometry_v2", {}).get("entries") or [])
    geom_entries.extend(fw_res.get("kernel_geometry_v2", {}).get("entries") or [])

    host_patch = fw_res.get("host_launch_specs_patch") or {}
    host_launch_specs: Dict[str, Any] = {
        "schema": HOST_SPECS_SCHEMA_V1,
        "target_arch": eff_arch,
        "io": dict(host_patch.get("io") or {}),
        "compute": dict(host_patch.get("compute") or {}),
    }

    disclosures = _merge_disclosure_lists(
        fw_res.get("extraction_disclosures"),
        be_res.get("extraction_disclosures"),
    )

    kernel_entries: List[Dict[str, Any]] = list(be_res.get("kernel_entries") or [])
    # Keep kernel_store entries cleanly tagged with catalog_id
    normalized_entries: List[Dict[str, Any]] = []
    for idx, entry in enumerate(kernel_entries):
        e_copy = dict(entry)
        e_copy.setdefault("id", f"{catalog_id}:{idx}")
        e_copy["catalog_id"] = catalog_id
        normalized_entries.append(e_copy)

    if isinstance(rootfs_dir, Mapping):
        image_ref = f"memory://{catalog_id}"
    else:
        image_ref = f"rootfs://{os.path.basename(os.path.abspath(os.fspath(rootfs_dir)))}"

    image_catalog_v2: Dict[str, Any] = {
        "schema": CATALOG_SCHEMA_V2,
        "compat_schemas": [CATALOG_SCHEMA_V1],
        "extractor_version": ADAPTERS_VERSION,
        "pack_kind": "image_ingest",
        "catalog_id": catalog_id,
        "image_ref": image_ref,
        "image_digest": "",
        "gfx_arch": eff_arch,
        "pack_mode": "curated",
        "framework": fw_name,
        "gpu_backend": be_name,
        "gpu_backend_spec": be_res.get("arch_spec") or {},
        "versions": {},
        "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "memory_topology": _default_memory_topology(source=f"{fw_name}_adapter"),
        "comm_micro_mechanisms": fw_res.get("comm_micro_mechanisms") or {},
        "stream_event_graph": {},
        "kernel_geometry_v2": {
            "source_precedence": list(_DEFAULT_SOURCE_PRECEDENCE),
            "entries": geom_entries,
        },
        "memory_patterns": fw_res.get("memory_patterns") or {"entries": []},
        "graph_capture_and_jit": fw_res.get("graph_capture_and_jit") or {"capture_buckets": []},
        "host_launch_specs": host_launch_specs,
        "extraction_disclosures": disclosures,
        "stats": {
            "total_indexed_kernels": len(normalized_entries),
            "packed_co_binaries": sum(1 for e in normalized_entries if e.get("has_binary")),
            "geometry_v2_entries": len(geom_entries),
            "htr_traces_generated": len(be_res.get("htr_traces") or {}),
        },
    }

    kernel_store_v2: Dict[str, Any] = {
        "schema": STORE_SCHEMA_V1,
        "catalog_id": catalog_id,
        "entries": normalized_entries,
    }
    return image_catalog_v2, kernel_store_v2
