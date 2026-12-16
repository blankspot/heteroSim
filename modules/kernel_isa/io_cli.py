#!/usr/bin/env python3
"""
modules/kernel_isa/io_cli.py — Standalone CLI for L2-io collective / L1-memio fabric evaluation.

Examples:
  python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 8 --collective allreduce --bytes 16M --algo twoshot
  python3 -m modules.kernel_isa.io_cli --arch mi355x --gpus 64 --nodes 8 --collective alltoall --bytes 16M --topk 8
  python3 -m modules.kernel_isa.io_cli --arch mi300x --gpus 16 --nodes 2 --collective allreduce --bytes 1M --fidelity packet --compute-us 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import build_system_topology
from modules.kernel_isa.src.l2_io import L2IoEngine, format_io_report_markdown


def _parse_bytes(text: str) -> int:
    s = str(text).strip().lower()
    mult = 1
    if s.endswith("kb") or s.endswith("k"):
        mult, s = 1024, s.rstrip("b").rstrip("k")
    elif s.endswith("mb") or s.endswith("m"):
        mult, s = 1024 ** 2, s.rstrip("b").rstrip("m")
    elif s.endswith("gb") or s.endswith("g"):
        mult, s = 1024 ** 3, s.rstrip("b").rstrip("g")
    return int(float(s) * mult)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="L2-io / L1-memio die-aware collective & network evaluator")
    ap.add_argument("--arch", default="mi355x", choices=["mi300x", "mi325x", "mi350x", "mi355x"])
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--nodes", type=int, default=0, help="0 = auto from gpus / gpus-per-node")
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--nics-per-gpu", type=int, default=0, help="0 = arch default (1 rail)")
    ap.add_argument("--collective", default="allreduce",
                    choices=["allreduce", "alltoall", "allgather", "reducescatter", "sendrecv", "broadcast", "barrier", "pd_kv_transfer"])
    ap.add_argument("--bytes", dest="msg_bytes", default="16M", help="Per-GPU payload size (K/M/G suffix supported)")
    ap.add_argument("--algo", default="auto",
                    help="auto|autotune|oneshot|twoshot|ring|tree|rhd|hierarchical|sharp|direct|pairwise|flat")
    ap.add_argument("--autotune", action="store_true",
                    help="Runtime topology-aware algorithm selection (evaluates candidate algorithms for --objective)")
    ap.add_argument("--protocol", default="auto", choices=["auto", "xgmi", "rdma", "hybrid"])
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--chunk-bytes", type=int, default=0)
    ap.add_argument("--objective", default="latency",
                    choices=["latency", "throughput", "tail", "energy", "balanced"],
                    help="Autotune objective (latency|throughput|tail|energy|balanced)")
    ap.add_argument("--autotune-fidelity", default="flow", choices=["flow", "packet", "shortlist_packet"],
                    help="Candidate scoring fidelity (flow|packet|shortlist_packet)")
    ap.add_argument("--autotune-topk", type=int, default=3,
                    help="Top-k flow candidates re-evaluated as packet for shortlist_packet")
    ap.add_argument("--autotune-cache", default="", help="Persistent autotune cache JSON path")
    ap.add_argument("--no-autotune-cache", action="store_true", help="Disable autotune result cache")
    ap.add_argument("--fidelity", default="flow", choices=["flow", "packet"])
    ap.add_argument("--backend", default="python", choices=["python", "cpp", "auto"],
                    help="IO timing engine: python, C++ trace engine, or auto (cpp for packet when built)")
    ap.add_argument("--cpp-bin", default="", help="Path to heterosim_cpu for --backend cpp/auto")
    ap.add_argument("--dcqcn", dest="dcqcn", action="store_true", default=None, help="Force DCQCN on (packet)")
    ap.add_argument("--no-dcqcn", dest="dcqcn", action="store_false", help="Force DCQCN off (packet)")
    ap.add_argument("--io-cal-file", default="", help="Override calibration_io.json path")
    ap.add_argument("--no-io-cal", action="store_true", help="Disable calibration_io.json overrides")
    ap.add_argument("--compute-us", type=float, default=0.0, help="Overlap window compute time in us")
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--ecn-delay-us", type=float, default=5.0)
    ap.add_argument("--pfc-delay-us", type=float, default=50.0)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    args = ap.parse_args(argv)

    msg_bytes = _parse_bytes(args.msg_bytes) if not str(args.msg_bytes).lstrip("-").isdigit() else int(args.msg_bytes)
    gpn = max(1, min(8, args.gpus_per_node))
    nodes = args.nodes or max(1, (args.gpus + gpn - 1) // gpn)
    topo = build_system_topology(
        arch=args.arch, gpus=args.gpus, nodes=nodes, gpus_per_node=gpn,
        nics_per_gpu=(args.nics_per_gpu or None),
        io_cal_path=(args.io_cal_file or None), no_io_cal=bool(args.no_io_cal),
    )
    eng = L2IoEngine(topology=topo, fidelity=args.fidelity)
    res = eng.evaluate(
        args.collective, msg_bytes,
        compute_us=args.compute_us, overlap=not args.no_overlap,
        algo=args.algo, protocol=args.protocol, topk=args.topk,
        chunk_bytes=args.chunk_bytes, ecn_delay_us=args.ecn_delay_us, pfc_delay_us=args.pfc_delay_us,
        dcqcn=args.dcqcn, backend=args.backend, cpp_bin=(args.cpp_bin or None),
        autotune=(True if args.autotune else None),
        objective=args.objective, autotune_fidelity=args.autotune_fidelity,
        autotune_topk=args.autotune_topk,
        use_autotune_cache=(not args.no_autotune_cache),
        autotune_cache_path=(args.autotune_cache or None),
    )
    md = format_io_report_markdown(res, title=f"L2-io / L1-memio — {args.collective} on {topo.name}")
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        p_json = os.path.join(args.out_dir, "io_report.json")
        p_md = os.path.join(args.out_dir, "io_report.md")
        with open(p_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        with open(p_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Saved: {p_json} and {p_md}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
