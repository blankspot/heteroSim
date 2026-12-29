"""
contracts/kernel_lock.py — Zero-dependency Kernel Lock contract (`hsim.kernel_lock.v1`).

Single source of truth shared between:
  - L2 (`modules/kernel_isa/src/kernel_lock.py`, `lockstep_layer.py`, `cycle_oracle.py`, `layer_probe.py`)
  - L4 (`modules/serving/src/step_oracle.py`)
  - Orchestrator (`orchestrator/pipeline.py`, `orchestrator/microscope.py`)
  - Frontend (`01b_kernel_lock.json`)

Locks every `(op_name, phase, m_bucket)` to an ordered sequence of concrete `.co`
binaries and device kernel symbols resolved from the Docker image's own dispatch tables
and symbolic call-sites. Simulation stages only look up from this table — never guess.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

KERNEL_LOCK_SCHEMA = "hsim.kernel_lock.v1"
VALID_LOCK_RESOLUTIONS = ("exact", "nearest_bucket", "policy", "composite", "unresolved")
CANONICAL_M_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


class KernelLockError(RuntimeError):
    """Raised when kernel locking fails or an unlocked operator is queried in strict mode."""

    def __init__(self, message: str, *, unresolved_ops: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.unresolved_ops: List[str] = list(unresolved_ops or [])


def bucket_m_for_lock(
    m_tokens: int,
    phase: str = "decode",
    buckets: Sequence[int] = CANONICAL_M_BUCKETS,
) -> int:
    """Map an arbitrary token count M to the canonical Kernel Lock bucket (power-of-2 ceiling)."""
    m = max(1, int(m_tokens or 1))
    ordered = sorted({max(1, int(b)) for b in (buckets or CANONICAL_M_BUCKETS)})
    if not ordered:
        ordered = list(CANONICAL_M_BUCKETS)
    for b in ordered:
        if m <= b:
            return b
    return ordered[-1]


@dataclass
class LockedKernelStep:
    """One concrete AMDGPU `.co` binary + symbol in an operator's ordered kernel sequence."""

    order: int
    stage: str
    co_file: str
    co_path: str = ""
    symbol: str = ""
    sha256: str = ""
    catalog_id: str = ""
    tile: List[int] = field(default_factory=lambda: [0, 0, 0])
    num_warps: int = 0
    num_stages: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LockedKernelStep":
        tile_raw = d.get("tile") or [0, 0, 0]
        tile = [int(tile_raw[i]) if i < len(tile_raw) else 0 for i in range(3)]
        return cls(
            order=int(d.get("order", 0)),
            stage=str(d.get("stage") or "main"),
            co_file=str(d.get("co_file") or ""),
            co_path=str(d.get("co_path") or ""),
            symbol=str(d.get("symbol") or ""),
            sha256=str(d.get("sha256") or ""),
            catalog_id=str(d.get("catalog_id") or ""),
            tile=tile,
            num_warps=int(d.get("num_warps", 0) or 0),
            num_stages=int(d.get("num_stages", 0) or 0),
        )


@dataclass
class KernelLockEntry:
    """Locked kernel resolution for one `(op_name, phase, m_bucket)` triple."""

    op_name: str
    phase: str
    m_bucket: int
    op_type: str
    shape_sig: str = ""
    call_site: Dict[str, Any] = field(default_factory=dict)
    dispatch: Dict[str, Any] = field(default_factory=dict)
    kernels: List[LockedKernelStep] = field(default_factory=list)
    resolution: str = "unresolved"
    disclosure: str = ""
    is_composite_layer: bool = False
    reuses_layer_kind: str = ""

    @property
    def primary_kernel(self) -> Optional[LockedKernelStep]:
        if not self.kernels:
            return None
        for k in self.kernels:
            if k.stage in ("main", "stage1", "1stage"):
                return k
        return self.kernels[0]

    def kernel_for_stage(self, stage: str) -> Optional[LockedKernelStep]:
        st = str(stage or "").lower().strip()
        for k in self.kernels:
            if k.stage.lower() == st:
                return k
        return self.primary_kernel

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": self.op_name,
            "phase": self.phase,
            "m_bucket": int(self.m_bucket),
            "op_type": self.op_type,
            "shape_sig": self.shape_sig,
            "call_site": dict(self.call_site or {}),
            "dispatch": dict(self.dispatch or {}),
            "kernels": [k.to_dict() for k in self.kernels],
            "resolution": self.resolution,
            "disclosure": self.disclosure,
            "is_composite_layer": bool(self.is_composite_layer),
            "reuses_layer_kind": self.reuses_layer_kind,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KernelLockEntry":
        return cls(
            op_name=str(d.get("op_name") or ""),
            phase=str(d.get("phase") or "decode"),
            m_bucket=int(d.get("m_bucket", 0) or 0),
            op_type=str(d.get("op_type") or ""),
            shape_sig=str(d.get("shape_sig") or ""),
            call_site=dict(d.get("call_site") or {}),
            dispatch=dict(d.get("dispatch") or {}),
            kernels=[LockedKernelStep.from_dict(k) for k in (d.get("kernels") or []) if isinstance(k, dict)],
            resolution=str(d.get("resolution") or "unresolved"),
            disclosure=str(d.get("disclosure") or ""),
            is_composite_layer=bool(d.get("is_composite_layer", False)),
            reuses_layer_kind=str(d.get("reuses_layer_kind") or ""),
        )


@dataclass
class KernelLockTable:
    """Immutable, versioned extraction-time Kernel Lock table (`01b_kernel_lock.json`)."""

    schema: str = KERNEL_LOCK_SCHEMA
    catalog_id: str = ""
    image_ref: str = ""
    image_digest: str = ""
    gfx_arch: str = ""
    model: str = ""
    parallel: str = ""
    allow_unlocked: bool = False
    m_buckets: List[int] = field(default_factory=lambda: list(CANONICAL_M_BUCKETS))
    entries: List[KernelLockEntry] = field(default_factory=list)
    golden_verification: Dict[str, Any] = field(default_factory=dict)
    disclosures: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._index: Dict[Tuple[str, str, int], KernelLockEntry] = {}
        self._by_op_phase: Dict[Tuple[str, str], List[KernelLockEntry]] = {}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._index.clear()
        self._by_op_phase.clear()
        for e in self.entries:
            key = (e.op_name, e.phase, int(e.m_bucket))
            self._index[key] = e
            self._by_op_phase.setdefault((e.op_name, e.phase), []).append(e)
        for lst in self._by_op_phase.values():
            lst.sort(key=lambda x: int(x.m_bucket))

    def lookup(
        self,
        op_name: str,
        phase: str = "decode",
        m_tokens: int = 0,
    ) -> Optional[KernelLockEntry]:
        """Deterministic read-only lookup for `(op_name, phase, m_tokens)`. Never guesses a `.co`."""
        nm = str(op_name or "").strip()
        ph = str(phase or "decode").lower().strip()
        if not nm:
            return None
        if m_tokens > 0:
            mb = bucket_m_for_lock(m_tokens, ph, self.m_buckets)
            hit = self._index.get((nm, ph, mb))
            if hit is not None:
                return hit
        # M-independent entry (m_bucket == 0)
        hit0 = self._index.get((nm, ph, 0))
        if hit0 is not None:
            return hit0
        # Nearest bucket within exact (op_name, phase)
        cands = self._by_op_phase.get((nm, ph))
        if cands:
            if m_tokens <= 0:
                return cands[0]
            return min(cands, key=lambda x: abs(int(x.m_bucket) - int(m_tokens)))
        # Cross-phase lookup ONLY when op is phase-invariant (never cross decode<->prefill attention)
        if nm != "mla_core_attention":
            for alt_ph in ("decode", "prefill", "tail", "mtp"):
                if alt_ph == ph:
                    continue
                if m_tokens > 0:
                    mb = bucket_m_for_lock(m_tokens, alt_ph, self.m_buckets)
                    alt_hit = self._index.get((nm, alt_ph, mb))
                    if alt_hit is not None:
                        return alt_hit
                alt0 = self._index.get((nm, alt_ph, 0))
                if alt0 is not None:
                    return alt0
                alt_cands = self._by_op_phase.get((nm, alt_ph))
                if alt_cands:
                    return alt_cands[0]
        return None

    def require(
        self,
        op_name: str,
        phase: str = "decode",
        m_tokens: int = 0,
    ) -> KernelLockEntry:
        """Fetch locked entry or raise `KernelLockError` if missing/unresolved in strict mode."""
        ent = self.lookup(op_name, phase=phase, m_tokens=m_tokens)
        if ent is None:
            raise KernelLockError(
                f"Operator '{op_name}' (phase={phase}, M={m_tokens}) is missing from Kernel Lock table.",
                unresolved_ops=[f"{phase}:{op_name}"],
            )
        if ent.resolution == "unresolved" and not self.allow_unlocked:
            raise KernelLockError(
                f"Operator '{op_name}' (phase={phase}, M={m_tokens}) is unresolved in Kernel Lock table: "
                f"{ent.disclosure or 'no matching image binary'}",
                unresolved_ops=[f"{phase}:{op_name}"],
            )
        return ent

    def summary(self) -> Dict[str, Any]:
        counts = {r: 0 for r in VALID_LOCK_RESOLUTIONS}
        by_op: Dict[Tuple[str, str], str] = {}
        rank = {"unresolved": 0, "policy": 1, "nearest_bucket": 2, "composite": 3, "exact": 4}
        for e in self.entries:
            res = e.resolution if e.resolution in counts else "unresolved"
            counts[res] += 1
            k = (e.phase, e.op_name)
            if k not in by_op or rank.get(res, 0) < rank.get(by_op[k], 99):
                by_op[k] = res
        op_counts = {r: 0 for r in VALID_LOCK_RESOLUTIONS}
        unresolved_ops: List[str] = []
        policy_ops: List[str] = []
        for (ph, nm), res in sorted(by_op.items()):
            op_counts[res] += 1
            if res == "unresolved":
                unresolved_ops.append(f"{ph}:{nm}")
            elif res == "policy":
                policy_ops.append(f"{ph}:{nm}")
        tot_ops = len(by_op)
        resolved_ops = tot_ops - len(unresolved_ops)
        return {
            "total_entries": len(self.entries),
            "unique_phase_ops": tot_ops,
            "entry_counts": counts,
            "op_counts": op_counts,
            "unresolved_ops": unresolved_ops,
            "policy_ops": policy_ops,
            "coverage_pct": round(100.0 * resolved_ops / float(tot_ops), 2) if tot_ops else 100.0,
            "locked_ok": len(unresolved_ops) == 0,
            "allow_unlocked": bool(self.allow_unlocked),
        }

    def validate(self, allow_unlocked: Optional[bool] = None) -> None:
        allow = self.allow_unlocked if allow_unlocked is None else bool(allow_unlocked)
        summ = self.summary()
        unres = summ["unresolved_ops"]
        if unres and not allow:
            raise KernelLockError(
                f"Kernel Lock failed: {len(unres)} unresolved operator(s): {', '.join(unres[:12])}"
                + (f" (+{len(unres) - 12} more)" if len(unres) > 12 else "")
                + ". Re-ingest from Docker image or pass --allow-unlocked for development only.",
                unresolved_ops=unres,
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "catalog_id": self.catalog_id,
            "image_ref": self.image_ref,
            "image_digest": self.image_digest,
            "gfx_arch": self.gfx_arch,
            "model": self.model,
            "parallel": self.parallel,
            "allow_unlocked": bool(self.allow_unlocked),
            "m_buckets": list(self.m_buckets),
            "summary": self.summary(),
            "golden_verification": dict(self.golden_verification or {}),
            "disclosures": dict(self.disclosures or {}),
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KernelLockTable":
        return cls(
            schema=str(d.get("schema") or KERNEL_LOCK_SCHEMA),
            catalog_id=str(d.get("catalog_id") or ""),
            image_ref=str(d.get("image_ref") or ""),
            image_digest=str(d.get("image_digest") or ""),
            gfx_arch=str(d.get("gfx_arch") or ""),
            model=str(d.get("model") or ""),
            parallel=str(d.get("parallel") or ""),
            allow_unlocked=bool(d.get("allow_unlocked", False)),
            m_buckets=[int(x) for x in (d.get("m_buckets") or CANONICAL_M_BUCKETS)],
            entries=[KernelLockEntry.from_dict(x) for x in (d.get("entries") or []) if isinstance(x, dict)],
            golden_verification=dict(d.get("golden_verification") or {}),
            disclosures=dict(d.get("disclosures") or {}),
        )

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: str) -> "KernelLockTable":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
