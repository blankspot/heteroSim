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


def _parse_inst_line(tok: List[str]) -> Optional[Dict[str, Any]]:
    head = tok[0]
    if head == "SDMA":
        return {
            "op": "SDMA",
            "src": _u64(tok[1]) if len(tok) > 1 else 0,
            "addr": _u64(tok[2]) if len(tok) > 2 else 0,
            "bytes": _u64(tok[3]) if len(tok) > 3 else 0,
            "attrs": _attrs(tok[4:]),
        }
    if head in VMEM_OPS:
        return {
            "op": head,
            "addr": _u64(tok[1]) if len(tok) > 1 else 0,
            "nlines": int(tok[2], 0) if len(tok) > 2 and "=" not in tok[2] else 1,
            "attrs": _attrs(tok[3:]),
        }
    if head == "FENCE":
        return {"op": "FENCE", "addr": 0, "nlines": 0, "attrs": _attrs(tok[1:])}
    if head == "ADDRSTREAM":
        # ADDRSTREAM [peer=P] addr0 addr1 ...
        attrs: Dict[str, str] = {}
        addrs: List[int] = []
        for t in tok[1:]:
            if "=" in t:
                k, v = t.split("=", 1)
                attrs[k.strip()] = v.strip()
            else:
                addrs.append(_u64(t))
        return {"op": "ADDRSTREAM", "addrs": addrs, "attrs": attrs}
    if head == "ADDRTABLE":
        # ADDRTABLE pc=<hex> [peer=P] addr0 addr1 ...
        attrs = {}
        addrs = []
        for t in tok[1:]:
            if "=" in t:
                k, v = t.split("=", 1)
                attrs[k.strip()] = v.strip()
            else:
                addrs.append(_u64(t))
        return {"op": "ADDRTABLE", "addrs": addrs, "attrs": attrs}
    return None


def _expand_wave_ops(
    raw_ops: List[Dict[str, Any]],
    *,
    wave_peer: Optional[str] = None,
    offs: Optional[Dict[int, int]] = None,
    grp_peers: Optional[Dict[int, str]] = None,
    grp_scales: Optional[Dict[int, float]] = None,
    regions: Optional[List[Dict[str, Any]]] = None,
    max_expand_iters: int = 64,
) -> List[Dict[str, Any]]:
    """Expand LOOP/ENDLOOP, ADDRSTREAM, REGION, and 8-group WAVE_FROM bindings into flat ops."""
    expanded: List[Dict[str, Any]] = []
    addr_stream: List[int] = []
    addr_stream_peer: Optional[str] = None
    addr_idx = 0
    addr_tables: Dict[int, List[int]] = {}
    addr_table_peers: Dict[int, Optional[str]] = {}
    addr_table_idx: Dict[int, int] = {}
    off_map = offs or {}
    gpeer_map = grp_peers or {}
    gscale_map = grp_scales or {}
    reg_list = regions or []
    va_mask = (1 << GPU_SHIFT) - 1

    def _emit_one(ins: Dict[str, Any], loop_off: int) -> None:
        nonlocal addr_stream, addr_stream_peer, addr_idx
        op = ins["op"]
        if op == "ADDRSTREAM":
            addr_stream = list(ins.get("addrs") or [])
            addr_stream_peer = (ins.get("attrs") or {}).get("peer")
            addr_idx = 0
            return
        if op == "ADDRTABLE":
            ta = ins.get("attrs") or {}
            pc_key = _u64(ta.get("pc", "0"))
            addr_tables[pc_key] = list(ins.get("addrs") or [])
            addr_table_peers[pc_key] = ta.get("peer")
            addr_table_idx[pc_key] = 0
            return
        if op == "FENCE":
            expanded.append(dict(ins))
            return
        attrs = dict(ins.get("attrs") or {})
        base_addr = int(ins.get("addr", 0))
        grp_val: Optional[int] = None
        if "grp" in attrs:
            try:
                grp_val = max(0, min(7, int(attrs["grp"], 0)))
            except ValueError:
                grp_val = None
        region_idx = grp_val if grp_val is not None else ((base_addr >> 32) & 0x7)
        t_off = off_map.get(region_idx, 0)
        eff_nlines = max(1, int(ins.get("nlines", 1)))
        pat_raw = str(attrs.get("pattern") or "").strip().lower()
        if pat_raw == "broadcast":
            eff_nlines = 1
        elif pat_raw.startswith("gather(") and pat_raw.endswith(")"):
            try:
                eff_nlines = max(1, min(63, int(pat_raw[7:-1], 0)))
            except ValueError:
                pass
        elif pat_raw.startswith("gather:"):
            try:
                eff_nlines = max(1, min(63, int(pat_raw[7:], 0)))
            except ValueError:
                pass
        pc_key = _u64(attrs["pc"]) if "pc" in attrs else -1
        if op in VMEM_OPS and pc_key in addr_tables and addr_tables[pc_key]:
            t_vec = addr_tables[pc_key]
            t_pos = addr_table_idx.get(pc_key, 0)
            uniq_lines = set()
            first_addr = None
            for _ in range(eff_nlines):
                cand = t_vec[t_pos % len(t_vec)]
                t_pos += 1
                if first_addr is None:
                    first_addr = cand
                uniq_lines.add(cand & ~(LINE_BYTES - 1))
            addr_table_idx[pc_key] = t_pos
            eff_addr = int(first_addr or base_addr)
            eff_nlines = max(1, len(uniq_lines))
            attrs["addrtable_hit"] = "1"
            if "peer" not in attrs and addr_table_peers.get(pc_key) is not None:
                attrs["peer"] = str(addr_table_peers[pc_key])
        elif op in VMEM_OPS and addr_stream and addr_idx < len(addr_stream):
            eff_addr = addr_stream[addr_idx]
            addr_idx += 1
            if "peer" not in attrs and addr_stream_peer is not None:
                attrs["peer"] = addr_stream_peer
        else:
            hi = base_addr & ~va_mask
            lo = (base_addr + t_off + loop_off) & va_mask
            eff_addr = hi | lo
        if grp_val is not None and grp_val in gpeer_map:
            attrs["peer"] = gpeer_map[grp_val]
        elif "peer" not in attrs and wave_peer is not None:
            attrs["peer"] = wave_peer
        local_va = eff_addr & va_mask
        if "domain" not in attrs and reg_list:
            for reg in reg_list:
                if reg["base"] <= local_va < reg["base"] + reg["size"]:
                    if reg.get("domain"):
                        attrs["domain"] = reg["domain"]
                    if "peer" not in attrs and reg.get("gpu") is not None:
                        attrs["peer"] = str(reg["gpu"])
                    break
        rec = dict(ins)
        if op in ("LD", "ST", "ASYNC", "ATOMIC"):
            rec["nlines"] = eff_nlines
        if grp_val is not None and grp_val in gscale_map and op in ("LD", "ST", "ASYNC"):
            rec["nlines"] = max(1, int(round(max(1, int(rec.get("nlines", 1))) * gscale_map[grp_val])))
        rec["addr"] = eff_addr
        rec["attrs"] = attrs
        expanded.append(rec)

    i = 0
    n = len(raw_ops)
    while i < n:
        ins = raw_ops[i]
        if ins["op"] == "LOOP":
            iters = min(max(1, int(ins.get("iters", 1))), max_expand_iters)
            stride = int(ins.get("stride", 0))
            body: List[Dict[str, Any]] = []
            depth = 1
            i += 1
            while i < n and depth > 0:
                if raw_ops[i]["op"] == "LOOP":
                    depth += 1
                elif raw_ops[i]["op"] == "ENDLOOP":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                body.append(raw_ops[i])
                i += 1
            for it in range(iters):
                for b in body:
                    if b["op"] not in ("LOOP", "ENDLOOP"):
                        _emit_one(b, it * stride)
            continue
        if ins["op"] != "ENDLOOP":
            _emit_one(ins, 0)
        i += 1
    return expanded


def parse_htr(path: str, meta_out: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Parse `.htr` traces (including compact `TEMPLATE`/`WAVE_FROM`, `LOOP`, `ADDRSTREAM`, `ADDRTABLE`, `HEADER`)."""
    workgroups: List[Dict[str, Any]] = []
    templates: Dict[str, List[Dict[str, Any]]] = {}
    cur_template: Optional[List[Dict[str, Any]]] = None
    cur_wg: Optional[Dict[str, Any]] = None
    cur_wave: Optional[List[Dict[str, Any]]] = None
    regions: List[Dict[str, Any]] = []
    header: Dict[str, Any] = {}
    streams: List[str] = []
    kernels: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tok = line.split()
            head = tok[0]
            if head == "HEADER":
                header.update(_attrs(tok[1:]))
            elif head == "STREAM" and len(tok) > 1:
                if tok[1] not in streams:
                    streams.append(tok[1])
            elif head == "KERNEL" and len(tok) > 1:
                ka = _attrs(tok[2:])
                kernels.append({"name": tok[1], "attrs": ka})
                if "stream" in ka and ka["stream"] not in streams:
                    streams.append(ka["stream"])
            elif head in ("ENDKERNEL", "EVENT_RECORD", "EVENT_WAIT"):
                continue
            elif head == "REGION" and len(tok) >= 3:
                ra = _attrs(tok[3:])
                regions.append({
                    "base": _u64(tok[1]),
                    "size": _u64(tok[2]),
                    "domain": ra.get("domain", ""),
                    "gpu": int(ra["gpu"], 0) if "gpu" in ra else None,
                })
            elif head == "TEMPLATE" and len(tok) > 1:
                cur_template = []
                templates[tok[1]] = cur_template
            elif head == "ENDTEMPLATE":
                cur_template = None
            elif head == "WG":
                a = _attrs(tok[1:])
                cur_wg = {
                    "gpu": int(a.get("gpu", 0)),
                    "xcd": int(a.get("xcd", 0)),
                    "granularity": a.get("granularity", "fine"),
                    "io_scale": float(a.get("io_scale", 1.0)),
                    "waves": [],
                }
                workgroups.append(cur_wg)
            elif head == "ENDWG":
                cur_wg = None
            elif head == "WAVE":
                cur_wave = []
            elif head == "ENDWAVE":
                if cur_wg is not None and cur_wave is not None:
                    cur_wg["waves"].append(_expand_wave_ops(cur_wave, regions=regions))
                cur_wave = None
            elif head == "WAVE_FROM" and len(tok) > 1:
                if cur_wg is not None:
                    tname = tok[1]
                    a = _attrs(tok[2:])
                    offs: Dict[int, int] = {}
                    grp_peers: Dict[int, str] = {}
                    grp_scales: Dict[int, float] = {}
                    if "offs" in a:
                        for j, item in enumerate(x.strip() for x in a["offs"].split(",") if x.strip()):
                            if j < 8:
                                offs[j] = _u64(item)
                    if "peers" in a:
                        for j, item in enumerate(x.strip() for x in a["peers"].split(",") if x.strip()):
                            if j < 8:
                                grp_peers[j] = item
                    if "scales" in a:
                        for j, item in enumerate(x.strip() for x in a["scales"].split(",") if x.strip()):
                            if j < 8:
                                grp_scales[j] = max(0.0625, float(item))
                    for k, v in a.items():
                        if k.startswith("off") and k[3:].isdigit():
                            offs[int(k[3:])] = _u64(v)
                        elif k.startswith("peer") and k[4:].isdigit():
                            grp_peers[int(k[4:])] = v
                        elif k.startswith("scale") and k[5:].isdigit():
                            grp_scales[int(k[5:])] = max(0.0625, float(v))
                    tpl_ops = templates.get(tname, [])
                    cur_wg["waves"].append(
                        _expand_wave_ops(
                            tpl_ops,
                            wave_peer=a.get("peer"),
                            offs=offs,
                            grp_peers=grp_peers,
                            grp_scales=grp_scales,
                            regions=regions,
                        )
                    )
            elif head == "LOOP":
                target = cur_template if cur_template is not None else cur_wave
                if target is not None:
                    iters = int(tok[1], 0) if len(tok) > 1 else 1
                    stride = int(tok[2], 0) if len(tok) > 2 else 0
                    target.append({"op": "LOOP", "iters": iters, "stride": stride})
            elif head == "ENDLOOP":
                target = cur_template if cur_template is not None else cur_wave
                if target is not None:
                    target.append({"op": "ENDLOOP"})
            else:
                target = cur_template if cur_template is not None else cur_wave
                if target is None:
                    continue
                parsed = _parse_inst_line(tok)
                if parsed is not None:
                    target.append(parsed)
    if meta_out is not None:
        if header:
            meta_out["header"] = header
        if streams:
            meta_out["streams"] = streams
        if kernels:
            meta_out["kernels"] = kernels
    return workgroups


def htr_to_streams(path: str,
                   *,
                   num_gpus: int = 8,
                   coherence: str = "moesi",
                   protocol: str = "auto",
                   include_local: bool = True,
                   max_requests: int = 200000) -> Tuple[MemRequestStream, FabricMessageStream, Dict[str, Any]]:
    """Translate a `.htr` trace into `(MemRequestStream, FabricMessageStream, summary)`."""
    meta_out: Dict[str, Any] = {}
    wgs = parse_htr(path, meta_out=meta_out)
    requests: List[MemRequest] = []
    messages: List[FabricMessage] = []
    summary: Dict[str, Any] = {
        "workgroups": len(wgs),
        "vmem_ops": 0, "remote_ops": 0, "local_ops": 0, "sdma_ops": 0, "fences": 0,
        "atomics": 0, "system_scope_atomics": 0, "downgraded_atomics": 0,
        "unsupported_if_atomics": 0, "signal_writes": 0, "truncated": False,
        "domains": {},
        "addrtable_hits": 0,
    }
    if meta_out.get("header"):
        summary["header"] = meta_out["header"]
    if meta_out.get("streams"):
        summary["streams"] = meta_out["streams"]
    if meta_out.get("kernels"):
        summary["kernels"] = meta_out["kernels"]
    _dom_proto = {"rdma": "rdma", "host": "pcie", "sharp": "sharp", "xgmi": "xgmi"}
    rid = 0
    mid = 0
    for wi, wg in enumerate(wgs):
        gpu = int(wg["gpu"])
        xcd = int(wg["xcd"])
        die = f"gpu{gpu}-xcd{xcd}"
        coarse = str(wg.get("granularity", "fine")) == "coarse"
        io_scale = max(1.0, float(wg.get("io_scale", 1.0)))
        for wv, wave in enumerate(wg["waves"]):
            for ins in wave:
                op = ins["op"]
                a = ins["attrs"]
                dom = str(a.get("domain") or "").lower().strip()
                eff_proto = _dom_proto.get(dom, protocol)
                if op == "FENCE":
                    summary["fences"] += 1
                    continue
                if op == "SDMA":
                    dst = _u64(a["peer"]) if "peer" in a else ((ins["addr"] >> GPU_SHIFT) % max(1, num_gpus))
                    summary["sdma_ops"] += 1
                    if dom:
                        summary["domains"][dom] = summary["domains"].get(dom, 0) + 1
                    if dst != gpu or dom in ("rdma", "host", "sharp"):
                        messages.append(FabricMessage(
                            msg_id=f"sdma{wi}_{wv}_{mid}", comm_id="htr", src_gpu=gpu, dst_gpu=dst,
                            size_bytes=int(round(int(ins["bytes"]) * io_scale)), protocol=eff_proto, kind="data",
                            metadata={"transport": "sdma", "htr_op": "SDMA", "domain": dom or "auto", "vc": a.get("vc", "bulk"), "io_scale": io_scale},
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
                nbytes = int(round(nlines * LINE_BYTES * io_scale))
                remote = (dom in ("rdma", "host", "sharp")) or (dom != "local" and dst != gpu)
                if dom:
                    summary["domains"][dom] = summary["domains"].get(dom, 0) + 1
                if a.get("addrtable_hit"):
                    summary["addrtable_hits"] += 1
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
                    "domain": dom or "auto", "vc": a.get("vc", "lat"), "io_scale": io_scale,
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
                        size_bytes=nbytes, protocol=eff_proto, kind="memory",
                        metadata={"htr_op": op, "addr": local_va, "scope": a.get("scope", "device"), "domain": dom or "auto", "vc": a.get("vc", "lat")},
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
    if "num_gpus" not in kwargs or kwargs["num_gpus"] is None:
        kwargs["num_gpus"] = int(getattr(topology, "gpus", 8) or 8)
    mem_stream, fab_stream, summary = htr_to_streams(path, **kwargs)
    rep = simulate_memio(topology, mem_stream=mem_stream, fabric_stream=fab_stream, fidelity=fidelity)
    rep["htr_summary"] = summary
    return rep
