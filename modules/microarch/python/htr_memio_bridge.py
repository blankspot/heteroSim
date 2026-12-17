"""
modules/microarch/python/htr_memio_bridge.py — `.htr` remote / atomic access stream -> L1-memio contracts (P2).

Bridges the instruction-level `.htr` trace into the die-aware L1-memio model so that fused
compute-communication kernels can be analysed with the full coherence machinery
(`memio.py`: MESI/MOESI, directory, Probe Filter, atomic contention / CAS rollback, memory-order
penalties) instead of only the kernel-side xGMI approximation:

  * every `LD / ST / ASYNC / ATOMIC` becomes a `MemRequest` (local -> `l2`/`hbm`, peer -> `remote_gpu`)
  * every remote access / `SDMA` put additionally becomes a `FabricMessage`
  * atomic scope / granularity map onto `memory_order` + `fence` + `coherence`
    (coarse-grained memory downgrades system scope to device scope, matching ROCm semantics)
  * atomic op/dtype are checked against the MI300/MI350 Infinity-Fabric capability table

The C++ kernel path (`hsim_fabric.h`) models the same semantics at cycle level; this module is the
contract-level counterpart used for coherence / atomic-contention studies and cross-checks.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from contracts import FabricMessage, FabricMessageStream, MemRequest, MemRequestStream

GPU_SHIFT = 40
LINE_BYTES = 128
VMEM_OPS = ("LD", "ST", "ASYNC", "ATOMIC")

_ATOMIC_OP_MAP = {
    "add": "add", "inc": "add", "dec": "add", "and": "add", "or": "add", "xor": "add",
    "min": "min", "max": "max", "cas": "cas", "swap": "exch",
}
_FLOAT_DTYPES = ("f32", "f64", "f16x2", "bf16x2")


def _u64(tok: str) -> int:
    return int(str(tok), 0)


def _attrs(tokens: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out[t.strip()] = "1"
    return out


def atomic_if_supported(op: str, dtype: str) -> bool:
    """MI300/MI350 Infinity Fabric atomic capability (ROCm hardware-atomics table)."""
    if dtype in ("i32", "i64"):
        return op in _ATOMIC_OP_MAP
    if dtype == "f32":
        return op == "add"
    if dtype in ("f16x2", "bf16x2"):
        return op == "add"
    if dtype == "f64":
        return op in ("add", "min", "max")
    return False


def parse_htr(path: str) -> List[Dict[str, Any]]:
    """Parse the subset of `.htr` needed for memory / fabric analysis."""
    workgroups: List[Dict[str, Any]] = []
    cur_wg: Optional[Dict[str, Any]] = None
    cur_wave: Optional[List[Dict[str, Any]]] = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tok = line.split()
            head = tok[0]
            if head == "WG":
                a = _attrs(tok[1:])
                cur_wg = {
                    "gpu": int(a.get("gpu", 0)),
                    "xcd": int(a.get("xcd", 0)),
                    "granularity": a.get("granularity", "fine"),
                    "waves": [],
                }
                workgroups.append(cur_wg)
            elif head == "ENDWG":
                cur_wg = None
            elif head == "WAVE":
                cur_wave = []
                if cur_wg is not None:
                    cur_wg["waves"].append(cur_wave)
            elif head == "ENDWAVE":
                cur_wave = None
            elif head in VMEM_OPS or head == "SDMA":
                if cur_wave is None:
                    continue
                if head == "SDMA":
                    cur_wave.append({
                        "op": "SDMA",
                        "src": _u64(tok[1]) if len(tok) > 1 else 0,
                        "addr": _u64(tok[2]) if len(tok) > 2 else 0,
                        "bytes": _u64(tok[3]) if len(tok) > 3 else 0,
                        "attrs": _attrs(tok[4:]),
                    })
                else:
                    cur_wave.append({
                        "op": head,
                        "addr": _u64(tok[1]) if len(tok) > 1 else 0,
                        "nlines": int(tok[2], 0) if len(tok) > 2 and "=" not in tok[2] else 1,
                        "attrs": _attrs(tok[3:]),
                    })
    return workgroups


def htr_to_streams(path: str,
                   *,
                   num_gpus: int = 8,
                   coherence: str = "moesi",
                   protocol: str = "auto",
                   include_local: bool = True,
                   max_requests: int = 200000) -> Tuple[MemRequestStream, FabricMessageStream, Dict[str, Any]]:
    """Translate a `.htr` trace into `(MemRequestStream, FabricMessageStream, summary)`."""
    wgs = parse_htr(path)
    requests: List[MemRequest] = []
    messages: List[FabricMessage] = []
    summary: Dict[str, Any] = {
        "workgroups": len(wgs),
        "vmem_ops": 0, "remote_ops": 0, "local_ops": 0, "sdma_ops": 0,
        "atomics": 0, "system_scope_atomics": 0, "downgraded_atomics": 0,
        "unsupported_if_atomics": 0, "signal_writes": 0, "truncated": False,
    }
    rid = 0
    mid = 0
    for wi, wg in enumerate(wgs):
        gpu = int(wg["gpu"])
        xcd = int(wg["xcd"])
        die = f"gpu{gpu}-xcd{xcd}"
        coarse = str(wg.get("granularity", "fine")) == "coarse"
        for wv, wave in enumerate(wg["waves"]):
            for ins in wave:
                op = ins["op"]
                a = ins["attrs"]
                if op == "SDMA":
                    dst = _u64(a["peer"]) if "peer" in a else ((ins["addr"] >> GPU_SHIFT) % max(1, num_gpus))
                    summary["sdma_ops"] += 1
                    if dst != gpu:
                        messages.append(FabricMessage(
                            msg_id=f"sdma{wi}_{wv}_{mid}", comm_id="htr", src_gpu=gpu, dst_gpu=dst,
                            size_bytes=int(ins["bytes"]), protocol=protocol, kind="data",
                            metadata={"transport": "sdma", "htr_op": "SDMA"},
                        ))
                        mid += 1
                    if "signal" in a:
                        summary["signal_writes"] += 1
                    continue
                if op not in VMEM_OPS:
                    continue
                summary["vmem_ops"] += 1
                addr = int(ins["addr"])
                if "peer" in a:
                    dst = int(a["peer"], 0)
                    local_va = addr & ((1 << GPU_SHIFT) - 1)
                else:
                    dst = (addr >> GPU_SHIFT) % max(1, num_gpus)
                    local_va = addr & ((1 << GPU_SHIFT) - 1)
                nlines = max(1, int(ins["nlines"]))
                stride = int(str(a.get("stride", 1)), 0)
                nbytes = nlines * LINE_BYTES
                remote = dst != gpu
                if remote:
                    summary["remote_ops"] += 1
                else:
                    summary["local_ops"] += 1
                    if not include_local:
                        continue
                kind = "read" if op in ("LD", "ASYNC") else ("write" if op == "ST" else "atomic")
                target = "remote_gpu" if remote else ("hbm" if "nt" in a else "l2")
                coh = coherence
                order = "relaxed"
                fence = False
                atomic_op = "add"
                meta: Dict[str, Any] = {
                    "address": local_va, "htr_op": op, "wg": wi, "wave": wv, "stride_lines": stride,
                }
                if op == "ATOMIC":
                    summary["atomics"] += 1
                    hop = a.get("op", "add")
                    dtype = a.get("dtype", "i32")
                    scope = a.get("scope", "device")
                    atomic_op = _ATOMIC_OP_MAP.get(hop, "add")
                    if dtype in _FLOAT_DTYPES and atomic_op == "add":
                        atomic_op = "fadd"
                    meta.update({"atomic_htr_op": hop, "dtype": dtype, "scope": scope})
                    if scope == "system":
                        summary["system_scope_atomics"] += 1
                        if coarse:
                            # coarse-grained memory: system-scope atomics downgrade to device scope
                            summary["downgraded_atomics"] += 1
                            coh = "none"
                            order = "acq_rel"
                        else:
                            order = "seq_cst"
                            fence = True
                            if not atomic_if_supported(hop, dtype):
                                summary["unsupported_if_atomics"] += 1
                                meta["if_unsupported"] = True
                    else:
                        order = "acq_rel"
                    if "signal" in a:
                        summary["signal_writes"] += 1
                        meta["signal_delta"] = int(a["signal"], 0)
                if len(requests) >= max_requests:
                    summary["truncated"] = True
                    break
                requests.append(MemRequest(
                    req_id=f"r{wi}_{wv}_{rid}", bytes=nbytes, target=target, kind=kind,
                    source_die=die, source_gpu=gpu, target_gpu=dst if remote else -1,
                    op_id=f"wg{wi}", count=1, coherence=coh, atomic_op=atomic_op,
                    memory_order=order, fence=fence, metadata=meta,
                ))
                rid += 1
                if remote:
                    messages.append(FabricMessage(
                        msg_id=f"m{wi}_{wv}_{mid}", comm_id="htr", src_gpu=gpu, dst_gpu=dst,
                        size_bytes=nbytes, protocol=protocol, kind="memory",
                        metadata={"htr_op": op, "addr": local_va, "scope": a.get("scope", "device")},
                    ))
                    mid += 1
            if summary["truncated"]:
                break
        if summary["truncated"]:
            break
    mem_stream = MemRequestStream(requests=requests, metadata={"source": path, "num_gpus": num_gpus})
    fab_stream = FabricMessageStream(messages=messages, metadata={"source": path})
    return mem_stream, fab_stream, summary


def evaluate_htr_memio(path: str, topology, *, fidelity: str = "flow", **kwargs: Any) -> Dict[str, Any]:
    """Run the `.htr`-derived streams through `simulate_memio` (coherence / atomic / fabric)."""
    from .memio import simulate_memio
    mem_stream, fab_stream, summary = htr_to_streams(path, **kwargs)
    rep = simulate_memio(topology, mem_stream=mem_stream, fabric_stream=fab_stream, fidelity=fidelity)
    rep["htr_summary"] = summary
    return rep
