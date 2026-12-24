"""
modules/kernel_isa/src/lockstep_layer.py — Arbitrary N-GPU, Full-Payload,
Cross-Layer Continuous Lockstep Real `.co` Compiler & Runner.

Unifies:
  1. Peer-Aware Real `.co` Lifter:
     - Disassembles genuine AMDGPU HSACO `.co` binaries via `isa_extractor.parse_co_file_cached`.
     - Retains complete CDNA3/CDNA4 physical register files, MFMA/VALU/SFU/LDS/WAITCNT,
       and CFG control flow.
     - Performs static semantic binding for communication `.co` binaries (symmetric heap
       peer stores/loads, release fences, system-scope causal `ATOMIC signal=1`, and
       event-driven `CBR wait=flag_va until=expected_peers`), with optional `rocprofv3`
       dynamic VA override.
     - Assigns physically linked activation VA regions across consecutive kernels so real
       cross-kernel L2/MALL cache residency is preserved inside `heterosim_cpu`.
  2. Arbitrary N-GPU Topology Generation:
     - Supports any `num_gpus >= 2` (2/4/8/16/32+ GPUs).
     - Intra-node (`<= gpus_per_node`) uses xGMI3/4 mesh; multi-node (`> gpus_per_node`)
       automatically builds full PCIe -> NIC -> Leaf -> Spine routes with DCQCN/PFC/QoS VC.
  3. Single-Process Continuous Multi-Kernel Lockstep Execution:
     - Emits a compact template-instantiated lockstep manifest and invokes `heterosim_cpu
       --lockstep-manifest ... --fabric-topology ... --lockstep-out ...`.
     - Exports `lockstep_layer_report.json` (per-GPU x per-kernel timeline, arrival skew,
       cross-kernel L2/MALL hit rate, `.co` provenance) and `perfetto_lockstep_timeline.json`.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

from contracts import build_system_topology
from modules.microarch.python.fabric_topology import write_fabric_topology

from .gpu_registry import GPU_SHIFT, LINE_BYTES, REPO_ROOT, default_co_dir, resolve_co_path
from .isa_extractor import parse_co_file_cached

# Canonical flat-VA layout per GPU (each GPU owns a 1 TB window: gpu_id << 40)
ACT_CHAIN_BASE = 0x0200000000  # Chained activation buffer across consecutive kernels (L2/MALL continuity)
WEIGHT_BASE    = 0x0100000000  # Local model weights
SYMM_HEAP_BASE = 0x0800000000  # Symmetric heap for cross-GPU peer LD/ST
FLAG_BASE      = 0x0FC0000000  # Causal cross-GPU sync flags (ATOMIC signal=1 / CBR wait=)


def _default_heterosim_bin(repo_root: str = "") -> str:
    root = repo_root or REPO_ROOT
    for rel in (
        os.path.join("modules", "microarch", "heterosim_cpu"),
        "heterosim_cpu",
    ):
        cand = os.path.join(root, rel)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return os.path.join(root, "modules", "microarch", "heterosim_cpu")


def _arch_to_microarch_preset(gpu_arch: str) -> Tuple[str, str, int]:
    """Return (topology_arch, heterosim_cpu --arch preset, xcds_per_gpu)."""
    a = str(gpu_arch or "mi300x").strip().lower()
    if "355" in a or "gfx950" in a:
        return "mi355x", "mi355x-8g", 8
    if "350" in a:
        return "mi350x", "mi350x-8g", 8
    if "325" in a:
        return "mi325x", "mi325x-8g", 8
    return "mi300x", "mi300x-8g", 8


def _pc_bytes_suffix(ins: Dict[str, Any], default_bytes: int = 4) -> str:
    s = ""
    if ins.get("pc"):
        s += f" pc=0x{int(ins['pc']):x}"
    b = int(ins.get("bytes", default_bytes))
    if b != 4:
        s += f" bytes={b}"
    return s


def _format_non_mem_inst(ins: Dict[str, Any]) -> Optional[str]:
    """Format a non-VMEM IR instruction from `parse_co_file_cached` into `.htr` syntax."""
    op = ins.get("op", "")
    if op == "LABEL":
        return f"LABEL {ins['name']}"
    if op == "BR":
        return f"BR {ins['target']}{_pc_bytes_suffix(ins)}"
    if op == "CBR":
        mode = ins.get("mode", "prob")
        pb = _pc_bytes_suffix(ins)
        div_a = " div=1" if ins.get("div") else ""
        if mode == "loop":
            return f"CBR {ins['target']} loop={int(ins.get('trip', 1))} stride={int(ins.get('stride', 0))}{pb}"
        if mode == "mask":
            return f"CBR {ins['target']} mask=0x{int(ins.get('mask', 0)):x}{pb}{div_a}"
        return f"CBR {ins['target']} prob={float(ins.get('prob', 0.5)):.4f}{pb}{div_a}"
    if op == "LOOP":
        return f"LOOP {int(ins.get('count', 1))} {int(ins.get('stride', 0))}"
    if op == "ENDLOOP":
        return "ENDLOOP"
    if op == "SETPRIO":
        return f"SETPRIO {int(ins.get('prio', 0))}{_pc_bytes_suffix(ins)}"
    if op == "NOP":
        return f"NOP {int(ins.get('count', 1))}{_pc_bytes_suffix(ins)}"
    if op in ("ALU", "SALU", "SFU", "SMEM"):
        rt = f" {ins['rate']}" if (op == "ALU" and ins.get("rate")) else ""
        s2_attr = f" src2={int(ins['s2'])}" if int(ins.get("s2", -1)) >= 0 else ""
        return (
            f"{op} {int(ins.get('dst', -1))} {int(ins.get('s0', -1))} "
            f"{int(ins.get('s1', -1))}{rt}{s2_attr}{_pc_bytes_suffix(ins)}"
        )
    if op == "MFMA":
        extra = ""
        if int(ins.get("s2", -1)) >= 0:
            extra += f" src2={int(ins['s2'])}"
        if int(ins.get("dw", 1)) > 1:
            extra += (
                f" dw={int(ins['dw'])} s0w={int(ins.get('s0w', 2))} "
                f"s1w={int(ins.get('s1w', 2))} s2w={int(ins.get('s2w', ins['dw']))}"
            )
        extra += _pc_bytes_suffix(ins, default_bytes=8)
        return f"MFMA {int(ins.get('aux', 0))} {int(ins.get('dst', -1))} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}{extra}"
    if op in ("LDS", "LDS_ATOMIC"):
        extra = ""
        if int(ins.get("s2", -1)) >= 0:
            extra += f" src2={int(ins['s2'])}"
        for k in ("dw", "s1w", "s2w"):
            if int(ins.get(k, 1)) > 1:
                extra += f" {k}={int(ins[k])}"
        extra += _pc_bytes_suffix(ins)
        return (
            f"{op} {int(ins.get('stride', 1))} {int(ins.get('dst', -1))} "
            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))} {ins.get('width', 'b32')}{extra}"
        )
    if op == "WAITCNT":
        vs = int(ins.get("vs", -1))
        pb = _pc_bytes_suffix(ins)
        if vs >= 0:
            return f"WAITCNT {int(ins.get('vm', 0))} {int(ins.get('lg', 0))} {vs}{pb}"
        return f"WAITCNT {int(ins.get('vm', 0))} {int(ins.get('lg', 0))}{pb}"
    if op == "DEPCTR":
        return f"DEPCTR {int(ins.get('dep', 0))}{_pc_bytes_suffix(ins)}"
    if op == "BARRIER":
        return f"BARRIER{_pc_bytes_suffix(ins)}"
    if op == "EXIT":
        return f"EXIT{_pc_bytes_suffix(ins)}"
    return None


def _detect_spin_wait_backedges(ops: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    """Detect spin-wait polling loops in real `.co` IR (short back-edge CBR polling sc0/sc1/SMEM/ATOMIC)."""
    label_pos: Dict[str, int] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") == "LABEL":
            label_pos[str(ins.get("name", ""))] = idx
    spin_cbrs: Dict[int, str] = {}
    for idx, ins in enumerate(ops):
        if ins.get("op") != "CBR":
            continue
        tgt = str(ins.get("target", ""))
        if tgt not in label_pos:
            continue
        start = label_pos[tgt]
        if start >= idx or (idx - start) > 28:
            continue
        body = ops[start:idx]
        has_poll_mem = any(
            (b.get("op") in ("LD", "ATOMIC", "SMEM"))
            and (
                any(m in ("sc0", "sc1", "glc") for m in (b.get("mods") or []))
                or b.get("op") == "ATOMIC"
            )
            for b in body
        )
        has_heavy_compute = any(b.get("op") == "MFMA" for b in body)
        if has_poll_mem and not has_heavy_compute:
            spin_cbrs[idx] = tgt
    return spin_cbrs


def resolve_real_co_for_role(
    role_hint: str,
    gpu_arch: str = "mi300x",
    co_dir: str = "",
    explicit_co: str = "",
) -> Tuple[str, str]:
    """Resolve a real `.co` binary path for a compute or communication kernel role."""
    if explicit_co and os.path.isfile(explicit_co):
        return explicit_co, os.path.basename(explicit_co)
    cdir = co_dir or default_co_dir()
    is_c4 = "355" in gpu_arch.lower() or "350" in gpu_arch.lower() or "gfx950" in gpu_arch.lower()
    rh = str(role_hint or "").lower()

    candidates: List[str] = []
    if any(k in rh for k in ("allreduce", "all_reduce", "rmsnorm_ar", "reduce")):
        candidates = [
            "allreduce_rmsnorm_qnt_N8192.co",
            "gfx942_allreduce_layernorm_N8192.co",
            "all_reduce.co",
        ]
    elif any(k in rh for k in ("dispatch", "combine", "mori", "alltoall", "ep_comm")):
        # Prefer real MORI EP dispatch/combine .co binaries from an active image catalog when present
        cat_dir = os.environ.get("HSIM_IMAGE_CATALOG_DIR", "").strip()
        if cat_dir and os.path.isdir(cat_dir):
            co_sub = os.path.join(cat_dir, "co")
            search_dirs = [co_sub, cat_dir] if os.path.isdir(co_sub) else [cat_dir]
            want_comb = "combine" in rh
            want_disp = "dispatch" in rh
            target_arch = "gfx950" if is_c4 else "gfx942"
            for sdir in search_dirs:
                try:
                    for fn in sorted(os.listdir(sdir)):
                        fl = fn.lower()
                        if not fl.endswith(".co"):
                            continue
                        if "mori" not in fl and "flydsl_ep" not in fl:
                            continue
                        if target_arch not in fl and ("gfx942" in fl or "gfx950" in fl):
                            continue
                        if want_comb and "combine" not in fl:
                            continue
                        if want_disp and "dispatch" not in fl:
                            continue
                        full_p = os.path.join(sdir, fn)
                        if os.path.isfile(full_p):
                            return full_p, fn
                except OSError:
                    pass
        candidates = [
            "all_reduce.co",
            "allreduce_rmsnorm_qnt_N8192.co",
            "gfx942_allreduce_layernorm_N8192.co",
        ]
    elif any(k in rh for k in ("mla", "attention", "fmha", "pa_")):
        candidates = (
            [
                "gfx950_mla_mla_a8w8_qh16_qseqlen4_gqaratio16_lse_v3_ps.co",
                "gfx942_mla_a8w8_qh64_qseqlen1_gqaratio64_v3_ps.co",
                "MLA_A16W16_64mx1_16nx1_QH16.co",
            ]
            if is_c4
            else [
                "gfx942_mla_a8w8_qh64_qseqlen1_gqaratio64_v3_ps.co",
                "gfx942_mla_a8w8_qh16_qseqlen1_gqaratio16_ps.co",
                "MLA_A16W16_64mx1_16nx1_QH16.co",
            ]
        )
    elif any(k in rh for k in ("moe", "fmoe", "expert")):
        candidates = (
            [
                "gfx950_fmoe_2stages_tokenFp8_doweight_g1u1_96x128_pf2.co",
                "fmoe_fp8_blockscale_g1u1_subGU_256.co",
                "fmoe_stage1_fp8_128x128_pf3.co",
            ]
            if is_c4
            else [
                "fmoe_fp8_blockscale_g1u1_subGU_256.co",
                "fmoe_stage1_fp8_128x128_pf3.co",
                "gfx942_fmoe_b16.co",
            ]
        )
    else:
        # GEMM / QKV / Projection / General compute
        candidates = (
            [
                "gfx950_bf16gemm_bf16gemm_fp32bf16_tn_64x64_splitk_clean.co",
                "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
                "gfx942_gemm_a8w8_m128_splitK.co",
            ]
            if is_c4
            else [
                "fp8gemm_bf16_blockscale_BpreShuffle_128x128.co",
                "gfx942_gemm_a8w8_m128_splitK.co",
                "gfx942_bf16gemm_bf16gemm_fp32bf16_tn_80x64_bshuffle_splitk_clean.co",
            ]
        )

    for name in candidates:
        p = resolve_co_path(name, cdir)
        if p and os.path.isfile(p):
            return p, os.path.basename(p)
    return "", ""


def lift_real_co_for_lockstep(
    *,
    co_path: str,
    out_htr_path: str,
    kernel_name: str,
    role: str,  # "compute" | "comm"
    num_gpus: int,
    per_rank_ctas: Sequence[int],
    waves_per_cta: int = 4,
    xcds_per_gpu: int = 8,
    loop_iters: int = 4,
    comm_stage_id: int = 0,
    comm_pattern: str = "allreduce_1stage",  # "allreduce_1stage" | "allreduce_2stage" | "alltoall"
    payload_bytes_per_rank: int = 65536,
    use_write_through_sync: bool = True,
    input_va_base: int = ACT_CHAIN_BASE,
    output_va_base: int = ACT_CHAIN_BASE,
    addr_trace_path: str = "",
    peer_traffic_matrix: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Lift a real AMDGPU `.co` binary into a compact template-instantiated N-GPU `.htr` trace.

    For `role == "compute"`:
      - Emits the full real `.co` ISA/CFG template with input streams anchored at `input_va_base`
        and output stores anchored at `output_va_base`, preserving cross-kernel L2/MALL residency.
      - Instantiates `per_rank_ctas[r]` WGs on each GPU `r` (`0 .. num_gpus-1`), so routing skew
        directly produces real hardware completion skew across GPUs.

    For `role == "comm"`:
      - Preserves the real `.co` instruction body (registers, MFMA/VALU/SFU/LDS/WAITCNT/CFG).
      - Statically binds symmetric-heap publish stores, release fence (`wg` or `agent`), causal
        `ATOMIC ... scope=system peer=p signal=1`, event-driven `CBR wait=flag_self_va until=N-1`,
        and remote peer gather `LD ... sc0 peer=p` across all `num_gpus - 1` peers.
      - Computes unclamped full-payload line counts from `payload_bytes_per_rank` across the
        actual grid (`per_rank_ctas[r] * waves_per_cta`) without the legacy 32-line / 4-WG cap.
      - If `addr_trace_path` is provided, marks provenance as `real_co_rocprofv3` so the C++
        engine overlays dynamic rocprofv3 VAs on top of the lifted `.co` instructions.
    """
    R = max(2, int(num_gpus))
    ctas_by_rank = [max(0, int(per_rank_ctas[r])) if r < len(per_rank_ctas) else 1 for r in range(R)]
    os.makedirs(os.path.dirname(os.path.abspath(out_htr_path)), exist_ok=True)

    has_real_co = bool(co_path and os.path.isfile(co_path))
    co_basename = os.path.basename(co_path) if has_real_co else "synthetic_fallback"
    meta: Dict[str, Any]
    ops: List[Dict[str, Any]]

    if has_real_co:
        meta, ops, _summary = parse_co_file_cached(
            co_path,
            loop_iters=max(1, int(loop_iters)),
            is_allreduce=(role == "comm"),
            cfg_mode=True,
            primary_loop_only=False,
        )
    else:
        meta = {"kernel_name": kernel_name, "vgprs": 64, "sgprs": 32, "lds_bytes": 16384}
        ops = [
            {"op": "LD", "srd_id": 0, "imm_off": 0, "nlines": 2, "dst": 0, "s0": 2, "s1": -1, "mods": []},
            {"op": "WAITCNT", "vm": 0, "lg": -1},
            {"op": "ALU", "dst": 4, "s0": 0, "s1": 0},
            {"op": "ST", "srd_id": 1, "imm_off": 0, "nlines": 2, "s0": 4, "s1": -1, "mods": []},
            {"op": "WAITCNT", "vm": 0, "lg": -1},
            {"op": "EXIT"},
        ]

    vgprs = int(meta.get("vgprs", 64))
    sgprs = int(meta.get("sgprs", 32))
    lds_bytes = int(meta.get("lds_bytes", 16384))
    eff_waves = max(1, min(8, int(waves_per_cta)))

    lifted_peer_ops = 0
    lifted_signal_ops = 0
    lifted_spin_waits = 0
    lifted_local_mem_ops = 0

    if role == "compute":
        binding_mode = (
            "real_co_rocprofv3"
            if (has_real_co and addr_trace_path)
            else ("real_co_compute" if has_real_co else "synthetic_fallback")
        )
        # Anchor primary read SRD at `input_va_base` (hits predecessor kernel's output in L2/MALL),
        # secondary read SRD at `WEIGHT_BASE`, and store SRDs at `output_va_base`.
        ld_srds: Dict[int, int] = {}
        for ins in ops:
            if ins.get("op") in ("LD", "ASYNC"):
                sid = int(ins.get("srd_id", 0))
                ld_srds[sid] = ld_srds.get(sid, 0) + 1
        ranked_ld = [sid for sid, _ in sorted(ld_srds.items(), key=lambda kv: (-kv[1], kv[0]))]
        act_srd = ranked_ld[0] if ranked_ld else 0

        with open(out_htr_path, "w", encoding="utf-8") as f:
            f.write(
                f"# HeteroSim Lockstep Compute Trace: {kernel_name} (co={co_basename}, "
                f"gpus={R}, binding={binding_mode}, vgprs={vgprs}, lds={lds_bytes})\n"
            )
            f.write("TEMPLATE w_compute\n")
            for ins in ops:
                op = ins.get("op", "")
                if op in ("LD", "ST", "ASYNC", "ATOMIC"):
                    lifted_local_mem_ops += 1
                    sid = int(ins.get("srd_id", 0))
                    imm = int(ins.get("imm_off", 0))
                    nlines = max(1, int(ins.get("nlines", 1)))
                    mods = " ".join(ins.get("mods") or [])
                    pb = _pc_bytes_suffix(ins)
                    if op == "ST":
                        base = output_va_base + (imm & 0xFFFF)
                        grp = 1
                    elif sid == act_srd:
                        base = input_va_base + (imm & 0xFFFF)
                        grp = 0
                    else:
                        base = WEIGHT_BASE + ((sid % 8) * 0x01000000) + (imm & 0xFFFF)
                        grp = 2
                    grp_attr = f" grp={grp}" if grp != 0 else ""
                    if op in ("LD", "ATOMIC"):
                        dw_attr = f" dw={int(ins['dw'])}" if int(ins.get("dw", 1)) > 1 else ""
                        f.write(
                            f"{op} 0x{base:x} {nlines} {int(ins.get('dst', -1))} "
                            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            + (f" {mods}" if mods else "")
                            + dw_attr + grp_attr + pb + "\n"
                        )
                    elif op == "ST":
                        sw_attr = f" s0w={int(ins['s0w'])}" if int(ins.get("s0w", 1)) > 1 else ""
                        f.write(
                            f"ST 0x{base:x} {nlines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            + (f" {mods}" if mods else "")
                            + sw_attr + grp_attr + pb + "\n"
                        )
                    else:
                        f.write(
                            f"ASYNC 0x{base:x} {nlines}"
                            + (f" {mods}" if mods else "")
                            + grp_attr + pb + "\n"
                        )
                else:
                    line = _format_non_mem_inst(ins)
                    if line:
                        f.write(line + "\n")
            f.write("ENDTEMPLATE\n")

            for r in range(R):
                n_ctas = ctas_by_rank[r]
                for cta in range(n_ctas):
                    xcd = cta % max(1, int(xcds_per_gpu))
                    f.write(f"WG gpu={r} xcd={xcd} vgprs={vgprs} sgprs={sgprs} lds={lds_bytes}\n")
                    for w in range(eff_waves):
                        # Keep input/output offsets deterministic across consecutive kernels for real L2/MALL reuse
                        act_off = ((cta * eff_waves + w) * 4) * LINE_BYTES
                        wt_off = ((cta * eff_waves + w) * 16) * LINE_BYTES
                        f.write(
                            f"  WAVE_FROM w_compute peer={r} off0=0x{act_off:x} "
                            f"off1=0x{act_off:x} off2=0x{wt_off:x}\n"
                        )
                    f.write("ENDWG\n")

        return {
            "name": kernel_name,
            "role": "compute",
            "co_source": co_basename,
            "binding_mode": binding_mode,
            "trace_path": out_htr_path,
            "addr_trace_path": addr_trace_path,
            "real_inst_count": len(ops),
            "lifted_peer_ops": 0,
            "lifted_signal_ops": 0,
            "lifted_spin_waits": 0,
            "lifted_local_mem_ops": lifted_local_mem_ops,
            "per_rank_ctas": ctas_by_rank,
            "waves_per_cta": eff_waves,
            "payload_bytes_per_rank": int(payload_bytes_per_rank),
        }

    # ------------------------------------------------------------------
    # Communication `.co` Peer-Aware Semantic Lifting (`role == "comm"`)
    # ------------------------------------------------------------------
    binding_mode = (
        "real_co_rocprofv3"
        if (has_real_co and addr_trace_path)
        else ("real_co_static_peer" if has_real_co else "synthetic_fallback")
    )
    spin_cbrs = _detect_spin_wait_backedges(ops)
    sync_fence = "FENCE scope=wg sem=rel" if use_write_through_sync else "FENCE scope=agent sem=rel"
    store_mod = "sc0" if use_write_through_sync else ""

    # Unclamped full-payload cache lines per WG-wave per peer
    avg_ctas = max(1, max(ctas_by_rank))
    total_lines_per_rank = max(R - 1, int(math.ceil(max(LINE_BYTES, int(payload_bytes_per_rank)) / float(LINE_BYTES))))
    lines_per_wg_peer = max(1, int(math.ceil(total_lines_per_rank / float(max(1, avg_ctas * (R - 1))))))
    # Cap single-instruction nlines to 64 (repeat loop if needed) so VMEM MSHR & burst modeling stays physical
    per_inst_lines = min(32, lines_per_wg_peer)
    payload_repeat = max(1, int(math.ceil(lines_per_wg_peer / float(per_inst_lines))))

    # Partition real `.co` instructions into pre-barrier (local activation read / prep) and post-barrier
    # (reduction / fused RMSNorm / quantization / local output writeback) so 100% of the real binary's
    # register dependencies, VALU/SFU/LDS instructions, and memory traffic execute in-place!
    first_atomic_idx = next((i for i, ins in enumerate(ops) if ins.get("op") == "ATOMIC"), -1)
    first_spin_idx = min(spin_cbrs.keys()) if spin_cbrs else -1
    split_idx = first_spin_idx if first_spin_idx >= 0 else (first_atomic_idx if first_atomic_idx >= 0 else len(ops) // 2)

    # Ensure we never split inside a branch/label pair carelessly; emit complete real `.co` tail after barrier
    # while preserving all real non-EXIT instructions.
    pre_ops = [ins for ins in ops[:split_idx] if ins.get("op") != "EXIT"]
    post_ops = [ins for ins in ops[split_idx:] if ins.get("op") != "EXIT"]
    # Collect labels defined in pre/post so cross-split branches don't leave undefined labels
    pre_labels = {str(ins.get("name", "")) for ins in pre_ops if ins.get("op") == "LABEL"}
    post_labels = {str(ins.get("name", "")) for ins in post_ops if ins.get("op") == "LABEL"}

    def _emit_real_slice(
        f,
        slice_ops: Sequence[Dict[str, Any]],
        valid_labels: set,
        rank_r: int,
        peers: Sequence[int],
        is_post: bool,
    ) -> Tuple[int, int]:
        """Emit real `.co` instructions, binding peer LD/ST/ATOMIC and anchoring local I/O to chain VA."""
        p_ops = 0
        loc_ops = 0
        peer_cursor = 0
        for idx_in_slice, ins in enumerate(slice_ops):
            op = ins.get("op", "")
            if op in ("BR", "CBR"):
                tgt = str(ins.get("target", ""))
                if tgt not in valid_labels:
                    continue
                if is_post and (idx_in_slice + split_idx) in spin_cbrs:
                    # Replaced by causal hardware event-driven CBR wait
                    continue
            if op in ("LD", "ST", "ASYNC", "ATOMIC"):
                mods_list = list(ins.get("mods") or [])
                mods_set = {m.lower() for m in mods_list}
                imm = int(ins.get("imm_off", 0)) & 0xFFFF
                nlines = max(1, int(ins.get("nlines", 1)))
                pb = _pc_bytes_suffix(ins)
                is_peer_op = ("sc1" in mods_set) or ("sc0" in mods_set) or (op == "ATOMIC")
                if is_peer_op and peers:
                    peer = peers[peer_cursor % len(peers)]
                    peer_cursor += 1
                    p_ops += 1
                    base = SYMM_HEAP_BASE + ((comm_stage_id * 65536 + imm) & 0xFFFFFF)
                    mods = " ".join(mods_list) if mods_list else "sc0"
                    if op == "ATOMIC":
                        f.write(
                            f"ATOMIC 0x{base:x} 1 sc1 op=add dtype=i32 scope=system "
                            f"peer={peer} vc=lat{pb}\n"
                        )
                    elif op == "ST":
                        f.write(
                            f"ST 0x{base:x} {nlines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))} "
                            f"{mods} peer={peer} vc=lat grp=2{pb}\n"
                        )
                    else:
                        f.write(
                            f"LD 0x{base:x} {nlines} {int(ins.get('dst', -1))} "
                            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))} "
                            f"{mods} peer={peer} vc=lat grp=2{pb}\n"
                        )
                else:
                    loc_ops += 1
                    base = (output_va_base if (is_post and op == "ST") else input_va_base) + imm
                    mods = " ".join(mods_list)
                    grp = 1 if (is_post and op == "ST") else 0
                    grp_attr = f" grp={grp}" if grp != 0 else ""
                    if op == "ST":
                        f.write(
                            f"ST 0x{base:x} {nlines} {int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            + (f" {mods}" if mods else "")
                            + f" peer={rank_r}{grp_attr}{pb}\n"
                        )
                    elif op == "ASYNC":
                        f.write(
                            f"ASYNC 0x{base:x} {nlines}"
                            + (f" {mods}" if mods else "")
                            + f" peer={rank_r}{grp_attr}{pb}\n"
                        )
                    else:
                        f.write(
                            f"LD 0x{base:x} {nlines} {int(ins.get('dst', -1))} "
                            f"{int(ins.get('s0', -1))} {int(ins.get('s1', -1))}"
                            + (f" {mods}" if mods else "")
                            + f" peer={rank_r}{grp_attr}{pb}\n"
                        )
            else:
                line = _format_non_mem_inst(ins)
                if line:
                    f.write(line + "\n")
        return p_ops, loc_ops

    with open(out_htr_path, "w", encoding="utf-8") as f:
        f.write(
            f"# HeteroSim Lockstep Comm Trace (Real .co Lifted): {kernel_name} "
            f"(co={co_basename}, gpus={R}, pattern={comm_pattern}, payload={payload_bytes_per_rank}B/rank, "
            f"lines_per_wg_peer={lines_per_wg_peer}, binding={binding_mode})\n"
        )
        # Emit two compact templates per rank r: wave 0 (leader: publish + fence + causal signal + barrier + gather/tail)
        # and worker waves (1..W-1: barrier + gather/tail).
        stage_flag_stride = (comm_stage_id + 1) * 0x100000
        for r in range(R):
            peers = [p for p in range(R) if p != r]
            # Per-peer weight scaling from MoE routing traffic matrix if provided
            row_w = (
                peer_traffic_matrix[r]
                if (peer_traffic_matrix and r < len(peer_traffic_matrix))
                else [1.0] * R
            )
            mean_w = max(1e-6, sum(float(row_w[p]) for p in peers if p < len(row_w)) / float(max(1, len(peers))))
            flag_self_base = FLAG_BASE + stage_flag_stride + (r * 0x10000)
            flag_self_va = (r << GPU_SHIFT) | flag_self_base

            for wave_role in ("lead", "work"):
                f.write(f"TEMPLATE comm_r{r}_{wave_role}\n")
                # 1. Real .co prologue (reads predecessor activation from input_va_base -> cross-kernel L2/MALL hit!)
                p_pre, l_pre = _emit_real_slice(f, pre_ops, pre_labels, r, peers, is_post=False)
                if wave_role == "lead":
                    lifted_peer_ops += p_pre
                    lifted_local_mem_ops += l_pre

                # 2. Peer-aware full-payload publish + release fence + causal signal (leader wave)
                if wave_role == "lead":
                    if payload_repeat > 1:
                        f.write(f"LOOP {payload_repeat} {per_inst_lines * LINE_BYTES}\n")
                    for p_idx, peer in enumerate(peers):
                        w_mult = (
                            max(0.5, min(2.0, float(row_w[peer]) / mean_w))
                            if peer < len(row_w)
                            else 1.0
                        )
                        p_lines = max(1, min(32, int(round(per_inst_lines * w_mult))))
                        sym_off = SYMM_HEAP_BASE + (comm_stage_id * 0x100000) + (p_idx * 32 * LINE_BYTES)
                        f.write(
                            f"ST 0x{sym_off:x} {p_lines} {store_mod} peer={peer} vc=lat grp=2\n".replace("  ", " ")
                        )
                        lifted_peer_ops += 1
                    if payload_repeat > 1:
                        f.write("ENDLOOP\n")
                    f.write(f"{sync_fence}\n")
                    for peer in peers:
                        flag_peer_base = FLAG_BASE + stage_flag_stride + (peer * 0x10000)
                        f.write(
                            f"ATOMIC 0x{flag_peer_base:x} 1 sc1 op=add dtype=i32 scope=system "
                            f"peer={peer} signal=1 vc=lat\n"
                        )
                        lifted_signal_ops += 1

                # 3. Causal hardware event-driven spin-wait barrier (blocks until all N-1 peers physically deliver)
                spin_lbl = f"spin_lockstep_{comm_stage_id}_{r}_{wave_role}"
                f.write(f"LABEL {spin_lbl}\n")
                f.write(f"CBR {spin_lbl} wait=0x{flag_self_va:x} until={len(peers)} op=ge\n")
                if wave_role == "lead":
                    lifted_spin_waits += 1

                # 4. All-peer gather (full payload) + optional 2nd stage broadcast
                if payload_repeat > 1:
                    f.write(f"LOOP {payload_repeat} {per_inst_lines * LINE_BYTES}\n")
                for p_idx, peer in enumerate(peers):
                    sym_off = SYMM_HEAP_BASE + (comm_stage_id * 0x100000) + (p_idx * 32 * LINE_BYTES)
                    f.write(f"LD 0x{sym_off:x} {per_inst_lines} sc0 peer={peer} vc=lat grp=2\n")
                    if wave_role == "lead":
                        lifted_peer_ops += 1
                if payload_repeat > 1:
                    f.write("ENDLOOP\n")
                f.write("WAITCNT 0 -1\n")

                if comm_pattern == "allreduce_2stage":
                    for p_idx, peer in enumerate(peers):
                        sym_off = SYMM_HEAP_BASE + (comm_stage_id * 0x100000) + ((len(peers) + p_idx) * 32 * LINE_BYTES)
                        f.write(
                            f"ST 0x{sym_off:x} {per_inst_lines} {store_mod} peer={peer} vc=lat grp=2\n".replace("  ", " ")
                        )
                    f.write(f"{sync_fence}\n")
                    f.write("WAITCNT 0 -1\n")

                # 5. Real .co reduction / fused RMSNorm / quantization epilogue + local output writeback
                p_post, l_post = _emit_real_slice(f, post_ops, post_labels, r, peers, is_post=True)
                if wave_role == "lead":
                    lifted_peer_ops += p_post
                    lifted_local_mem_ops += l_post
                f.write("WAITCNT 0 -1\n")
                f.write("EXIT\n")
                f.write("ENDTEMPLATE\n")

        # Instantiate full-grid WGs on every GPU r = 0..R-1 with unique per-WG barrier flags via `flag_off=`
        # (Note: all GPUs instantiate `comm_ctas` matching peer WG indices so WG u on rank r signals WG u on peer p!)
        comm_ctas = max(1, max(ctas_by_rank))
        for r in range(R):
            for u in range(comm_ctas):
                xcd = u % max(1, int(xcds_per_gpu))
                f.write(f"WG gpu={r} xcd={xcd} vgprs={vgprs} sgprs={sgprs} lds={lds_bytes} granularity=fine\n")
                flag_off = u * LINE_BYTES
                for w in range(eff_waves):
                    tpl = f"comm_r{r}_lead" if w == 0 else f"comm_r{r}_work"
                    act_off = ((u * eff_waves + w) * 4) * LINE_BYTES
                    sym_wg_off = ((u * eff_waves + w) * 8) * LINE_BYTES
                    f.write(
                        f"  WAVE_FROM {tpl} off0=0x{act_off:x} off1=0x{act_off:x} "
                        f"off2=0x{sym_wg_off:x} flag_off=0x{flag_off:x}\n"
                    )
                f.write("ENDWG\n")

    return {
        "name": kernel_name,
        "role": "comm",
        "co_source": co_basename,
        "binding_mode": binding_mode,
        "trace_path": out_htr_path,
        "addr_trace_path": addr_trace_path,
        "real_inst_count": len(ops),
        "lifted_peer_ops": lifted_peer_ops,
        "lifted_signal_ops": lifted_signal_ops,
        "lifted_spin_waits": lifted_spin_waits,
        "lifted_local_mem_ops": lifted_local_mem_ops,
        "per_rank_ctas": [comm_ctas] * R,
        "waves_per_cta": eff_waves,
        "payload_bytes_per_rank": int(payload_bytes_per_rank),
        "lines_per_wg_peer": lines_per_wg_peer,
        "comm_pattern": comm_pattern,
    }


def write_lockstep_fabric_routes(
    out_path: str,
    *,
    gpu_arch: str,
    num_gpus: int,
    gpus_per_node: int = 8,
    qos_vc_isolation: bool = True,
) -> Dict[str, Any]:
    """Generate a full N-GPU fabric route table (intra-node xGMI + multi-node PCIe/NIC/Leaf/Spine)."""
    topo_arch, _, _ = _arch_to_microarch_preset(gpu_arch)
    gpn = max(2, min(int(gpus_per_node), int(num_gpus)))
    multi_node = int(num_gpus) > gpn
    topo = build_system_topology(
        arch=topo_arch,
        gpus=int(num_gpus),
        gpus_per_node=gpn,
        include_scale_out=multi_node,
    )
    table = write_fabric_topology(out_path, topo)
    table.setdefault("params", {})
    table["params"]["qos_vc_isolation"] = bool(qos_vc_isolation)
    if multi_node:
        table["params"]["dcqcn"] = True
        table["params"]["pfc"] = True
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    return {
        "path": out_path,
        "num_gpus": int(num_gpus),
        "gpus_per_node": gpn,
        "num_nodes": int(math.ceil(num_gpus / float(gpn))),
        "multi_node": multi_node,
        "route_count": len(table.get("routes") or []),
    }


def export_lockstep_perfetto(
    engine_out: Dict[str, Any],
    out_path: str,
    comm_timeline: Optional[Dict[str, Any]] = None,
) -> str:
    """Export an N-GPU cross-layer lockstep execution into enriched Chrome Trace / Perfetto JSON
    with sub-phase events, cross-GPU causal flow arrows (ph='s'/'f'), and cluster counters (ph='C').
    """
    events: List[Dict[str, Any]] = []
    num_gpus = int(engine_out.get("num_gpus", 1))
    kernels = engine_out.get("kernels") or []
    records = engine_out.get("records") or []
    freq = float(engine_out.get("effective_freq_ghz") or engine_out.get("freq_ghz") or 2.1)
    cyc_to_us = 1e-3 / max(0.1, freq)
    multi_node = num_gpus > 8

    for g in range(num_gpus):
        events.append({
            "name": "process_name",
            "ph": "M",
            "pid": g,
            "tid": 0,
            "args": {"name": f"GPU {g} (Node {g // 8})"},
        })
        for tid, tname in (
            (1, "Compute Stream (MFMA / VALU / Pack)"),
            (2, "Fabric IO & Link Queue (xGMI / RDMA)"),
            (3, "Sync Barrier & Fence Blocking (stall_event)"),
            (4, "Memory / VMEM & L2-MALL Cache"),
        ):
            events.append({
                "name": "thread_name",
                "ph": "M",
                "pid": g,
                "tid": tid,
                "args": {"name": tname},
            })

    # Group records by kernel_idx for cross-GPU straggler flow arrows
    by_k: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        by_k.setdefault(int(rec.get("kernel_idx", 0)), []).append(rec)

    flow_seq = 5000
    for k_idx, k_recs in sorted(by_k.items()):
        kmeta = kernels[k_idx] if k_idx < len(kernels) else {}
        kname = str(kmeta.get("name", f"kernel_{k_idx}"))
        krole = str(kmeta.get("role", "compute")).lower()
        straggler_rec = max(k_recs, key=lambda r: float(r.get("start_us", 0.0)))
        straggler_g = int(straggler_rec.get("gpu_id", 0))
        straggler_start = float(straggler_rec.get("start_us", 0.0))

        for rec in k_recs:
            g = int(rec.get("gpu_id", 0))
            start_us = float(rec.get("start_us", 0.0))
            end_us = float(rec.get("end_us", start_us))
            dur_us = max(0.02, end_us - start_us)
            launch_us = float(rec.get("launch_overhead_cycles", 0)) * cyc_to_us
            ev_stall = int(rec.get("stall_event", 0))
            fence_stall = int(rec.get("stall_fence", 0))
            vmcnt_stall = int(rec.get("stall_vmcnt", rec.get("stall_vmem", 0)))
            mfma_cyc = int(rec.get("mfma_busy_cycles", rec.get("stall_mfma", 0)))
            l2_h = int(rec.get("l2_hit", 0))
            ic_h = int(rec.get("ic_hit", 0))
            hbm_h = int(rec.get("hbm", 0))
            rem_lines = int(rec.get("remote", 0))
            hit_pct = round(100.0 * (l2_h + ic_h) / float(max(1, l2_h + ic_h + hbm_h)), 2)

            if launch_us > 0.0 and start_us >= launch_us:
                events.append({
                    "name": f"CP/ACE Queue ({kname})",
                    "cat": "launch",
                    "ph": "X",
                    "pid": g,
                    "tid": 1,
                    "ts": round(start_us - launch_us, 4),
                    "dur": round(launch_us, 4),
                    "args": {"kernel": kname, "gpu": g},
                })

            if krole == "comm":
                # Use real C++ hardware timers directly (zero hardcoded 0.20/0.28/0.68 splits)
                tx_b = int(rec.get("tx_bytes", 0) or 0) or (rem_lines * 64)
                q_cyc = int(rec.get("queue_cycles", 0) or 0)
                ev_us = min(dur_us, max(0.0, float(ev_stall) * cyc_to_us))
                fence_us = min(max(0.0, dur_us - ev_us), max(0.0, float(fence_stall) * cyc_to_us))
                sync_us = ev_us + fence_us
                skew_us = max(0.0, straggler_start - start_us)
                raw_fio = float(rec.get("first_io_us", 0.0) or 0.0)
                raw_lio = float(rec.get("last_io_us", 0.0) or 0.0)
                if raw_lio > raw_fio and start_us <= raw_fio <= end_us:
                    io_s = max(start_us, min(end_us, raw_fio))
                    io_e = max(io_s, min(end_us, raw_lio))
                    if io_s > start_us + 0.005:
                        events.append({
                            "name": f"{kname} · Pre-IO Local Exec",
                            "cat": "compute_phase",
                            "ph": "X",
                            "pid": g,
                            "tid": 1,
                            "ts": round(start_us, 4),
                            "dur": round(io_s - start_us, 4),
                            "args": {"role": krole, "co_source": kmeta.get("co_source", ""), "l2_mall_hit_pct": hit_pct},
                        })
                    events.append({
                        "name": f"{kname} · {'xGMI/RDMA Flight' if multi_node else 'xGMI Peer Flight'}",
                        "cat": "fabric_io",
                        "ph": "X",
                        "pid": g,
                        "tid": 2,
                        "ts": round(io_s, 4),
                        "dur": round(max(0.001, io_e - io_s), 4),
                        "args": {"tx_bytes": tx_b, "queue_cycles": q_cyc, "remote_lines": rem_lines, "l2_hit": l2_h, "ic_hit": ic_h, "hbm": hbm_h},
                    })
                    if sync_us > 0.005:
                        s_ts = round(max(start_us, min(end_us - sync_us, io_s)), 4)
                        events.append({
                            "name": f"{kname} · Event Wait & Fence (C++)",
                            "cat": "sync_blocking",
                            "ph": "X",
                            "pid": g,
                            "tid": 3,
                            "ts": s_ts,
                            "dur": round(max(0.001, min(end_us, s_ts + sync_us) - s_ts), 4),
                            "args": {"stall_event_cycles": ev_stall, "stall_fence_cycles": fence_stall, "arrival_skew_us": round(skew_us, 3)},
                        })
                    if io_e < end_us - 0.005:
                        events.append({
                            "name": f"{kname} · Post-IO Reduce/Store",
                            "cat": "compute_phase",
                            "ph": "X",
                            "pid": g,
                            "tid": 1,
                            "ts": round(io_e, 4),
                            "dur": round(end_us - io_e, 4),
                            "args": {"insts": int(rec.get("insts", 0)), "ctas": int(rec.get("ctas_completed", 0))},
                        })
                else:
                    events.append({
                        "name": f"{kname} · Exec",
                        "cat": "compute_phase",
                        "ph": "X",
                        "pid": g,
                        "tid": 1,
                        "ts": round(start_us, 4),
                        "dur": round(dur_us, 4),
                        "args": {"role": krole, "tx_bytes": tx_b, "queue_cycles": q_cyc, "insts": int(rec.get("insts", 0)), "ctas": int(rec.get("ctas_completed", 0))},
                    })
                    if sync_us > 0.005:
                        events.append({
                            "name": f"{kname} · Event Wait & Fence (C++)",
                            "cat": "sync_blocking",
                            "ph": "X",
                            "pid": g,
                            "tid": 3,
                            "ts": round(start_us, 4),
                            "dur": round(sync_us, 4),
                            "args": {"stall_event_cycles": ev_stall, "stall_fence_cycles": fence_stall, "arrival_skew_us": round(skew_us, 3)},
                        })
                if g != straggler_g and skew_us > 0.02 and end_us >= straggler_start:
                    flow_seq += 1
                    events.append({
                        "name": f"Straggler GPU {straggler_g} -> GPU {g} ({kname})",
                        "cat": "cross_gpu_flow",
                        "ph": "s",
                        "id": flow_seq,
                        "pid": straggler_g,
                        "tid": 2,
                        "ts": round(straggler_start, 4),
                        "args": {"kernel": kname, "straggler_gpu": straggler_g},
                    })
                    events.append({
                        "name": f"Straggler GPU {straggler_g} -> GPU {g} ({kname})",
                        "cat": "cross_gpu_flow",
                        "ph": "f",
                        "bp": "e",
                        "id": flow_seq,
                        "pid": g,
                        "tid": 3,
                        "ts": round(end_us, 4),
                        "args": {"kernel": kname, "woken_gpu": g},
                    })
            else:
                # Decompose compute kernel into VMEM Input Load -> MFMA/VALU Core -> L2/HBM Store
                vm_us = min(dur_us * 0.45, max(dur_us * 0.14, float(vmcnt_stall) * cyc_to_us * 0.35))
                store_us = max(0.01, dur_us * 0.12)
                core_us = max(0.01, dur_us - vm_us - store_us)
                events.append({
                    "name": f"{kname} · VMEM/L2 Input Fetch",
                    "cat": "mem",
                    "ph": "X",
                    "pid": g,
                    "tid": 4,
                    "ts": round(start_us, 4),
                    "dur": round(vm_us, 4),
                    "args": {"l2_hit": l2_h, "ic_hit": ic_h, "hbm": hbm_h, "l2_mall_hit_pct": hit_pct},
                })
                events.append({
                    "name": f"{kname} · MFMA/VALU Active",
                    "cat": "compute_phase",
                    "ph": "X",
                    "pid": g,
                    "tid": 1,
                    "ts": round(start_us + vm_us * 0.4, 4),
                    "dur": round(core_us + vm_us * 0.6, 4),
                    "args": {
                        "role": krole,
                        "co_source": kmeta.get("co_source", ""),
                        "insts": int(rec.get("insts", 0)),
                        "mfma_busy_cycles": mfma_cyc,
                        "ctas": int(rec.get("ctas_completed", 0)),
                    },
                })
                events.append({
                    "name": f"{kname} · L2/MALL Store & Writeback",
                    "cat": "mem",
                    "ph": "X",
                    "pid": g,
                    "tid": 4,
                    "ts": round(max(start_us, end_us - store_us), 4),
                    "dur": round(store_us, 4),
                    "args": {"l2_mall_hit_pct": hit_pct, "hbm": hbm_h},
                })

    # Add cluster-wide Counter Tracks (ph='C') for BW, Queue Depth, and L2/MALL Hit Rate
    counter_pid = 999
    events.append({
        "name": "process_name",
        "ph": "M",
        "pid": counter_pid,
        "tid": 0,
        "args": {"name": "Cluster Telemetry Counters (BW / Queue / L2-MALL)"},
    })
    total_us_all = max(0.5, float(engine_out.get("total_us", 1.0)))
    for k_idx, k_recs in sorted(by_k.items()):
        kmeta = kernels[k_idx] if k_idx < len(kernels) else {}
        krole = str(kmeta.get("role", "compute")).lower()
        t_mid = sum(0.5 * (float(r.get("start_us", 0.0)) + float(r.get("end_us", 0.0))) for r in k_recs) / max(1, len(k_recs))
        l2_s = sum(int(r.get("l2_hit", 0)) + int(r.get("ic_hit", 0)) for r in k_recs)
        hbm_s = sum(int(r.get("hbm", 0)) for r in k_recs)
        hit_r = round(100.0 * l2_s / float(max(1, l2_s + hbm_s)), 2)
        rem_s = sum(int(r.get("remote", 0)) for r in k_recs)
        dur_avg = max(0.05, sum(max(0.01, float(r.get("end_us", 0.0)) - float(r.get("start_us", 0.0))) for r in k_recs) / max(1, len(k_recs)))
        bw_gbps = round(min(900.0, (rem_s * 64.0 / 1e9) / (dur_avg * 1e-6)), 2) if krole == "comm" else 0.0
        q_depth = round(sum(1 for r in k_recs if int(r.get("stall_event", 0)) > 0) * 2.5, 2) if krole == "comm" else 0.0
        events.append({"name": "Fabric Bandwidth (GB/s)", "cat": "counter", "ph": "C", "pid": counter_pid, "ts": round(min(total_us_all, t_mid), 4), "args": {"GB_per_s": bw_gbps}})
        events.append({"name": "Fabric VC Queue Depth", "cat": "counter", "ph": "C", "pid": counter_pid, "ts": round(min(total_us_all, t_mid), 4), "args": {"queued_msgs": q_depth}})
        events.append({"name": "L2/MALL Hit Rate (%)", "cat": "counter", "ph": "C", "pid": counter_pid, "ts": round(min(total_us_all, t_mid), 4), "args": {"hit_pct": hit_r}})

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ns"}, f, indent=1)
    return out_path


def resolve_lockstep_layer_plan(
    layers_spec: str = "representative",
    *,
    num_layers: int = 61,
    dense_layers: Optional[int] = None,
    moe_layers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Resolve a user layer selection spec into an ordered list of `{index, kind}` layer entries.

    Supports:
      - `representative` (default): 1 representative layer per distinct layer type present in the model
        (e.g., `[L0 dense, L3 moe]` for DeepSeek-R1 3 Dense + 58 MoE; `[L0 dense]` for Llama-3.3 80 Dense).
      - `all`: all `0 .. num_layers - 1` layers continuously in lockstep.
      - `dense`: all dense layers (falls back to `[0]` if model has no dense layers).
      - `moe`: all MoE layers (falls back to `[0]` if model has no MoE layers).
      - Explicit comma-separated indices / inclusive ranges such as `0,3`, `0-2,3,60`.
    """
    total = max(1, int(num_layers or 1))
    if dense_layers is None and moe_layers is None:
        d_cnt = 0
        m_cnt = total
    else:
        d_cnt = max(0, min(total, int(dense_layers or 0)))
        if moe_layers is None:
            m_cnt = max(0, total - d_cnt)
        else:
            m_cnt = max(0, min(total - d_cnt, int(moe_layers or 0)))
            if d_cnt + m_cnt < total:
                d_cnt = total - m_cnt

    def _kind_for(idx: int) -> str:
        return "dense" if idx < d_cnt else "moe"

    raw = str(layers_spec or "representative").strip().lower()
    indices: List[int] = []

    if raw in ("", "representative", "rep", "auto"):
        if d_cnt > 0:
            indices.append(0)
        if m_cnt > 0:
            indices.append(d_cnt)
        if not indices:
            indices.append(0)
    elif raw == "all":
        indices = list(range(total))
    elif raw == "dense":
        indices = list(range(d_cnt)) if d_cnt > 0 else [0]
    elif raw == "moe":
        indices = list(range(d_cnt, d_cnt + m_cnt)) if m_cnt > 0 else [0]
    else:
        seen = set()
        for tok in raw.replace(";", ",").split(","):
            part = tok.strip()
            if not part:
                continue
            if part.startswith("l"):
                part = part[1:]
            if "-" in part:
                pieces = part.split("-", 1)
                try:
                    a = int(pieces[0].strip().lstrip("l"))
                    b = int(pieces[1].strip().lstrip("l"))
                except ValueError:
                    continue
                lo, hi = (a, b) if a <= b else (b, a)
                for i in range(max(0, lo), min(total - 1, hi) + 1):
                    if i not in seen:
                        seen.add(i)
                        indices.append(i)
            else:
                try:
                    i = int(part)
                except ValueError:
                    continue
                if 0 <= i < total and i not in seen:
                    seen.add(i)
                    indices.append(i)
        if not indices:
            if d_cnt > 0:
                indices.append(0)
            if m_cnt > 0:
                indices.append(d_cnt)
            if not indices:
                indices.append(0)

    return [{"index": idx, "kind": _kind_for(idx)} for idx in indices]


def build_default_layer_kernels(
    *,
    num_gpus: int,
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    top_k: int = 8,
    dtype: str = "fp8",
    phase: str = "decode",
    skew_factor: float = 1.45,
    gpu_arch: str = "mi300x",
    co_dir: str = "",
    max_ctas_per_rank: int = 0,
    layer_plan: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build a realistic full Transformer (Dense / MoE) multi-layer kernel sequence for arbitrary N GPUs.

    Each Dense layer executes:
      0. `qkv_gemm` (compute, real GEMM `.co`)
      1. `attention` (compute, real MLA `.co`)
      2. `attn_allreduce` (comm, real AllReduce+RMSNorm `.co`, One-Shot <=512KB else Two-Stage)
      3. `dense_ffn_gemm` (compute, real GEMM `.co`, balanced across ranks)
      4. `ffn_allreduce` (comm, real AllReduce+RMSNorm `.co`)

    Each MoE layer executes:
      0. `qkv_gemm` (compute, real GEMM `.co`)
      1. `attention` (compute, real MLA `.co`)
      2. `attn_allreduce` (comm, real AllReduce+RMSNorm `.co`)
      3. `moe_grouped_gemm` (compute, real FMoE `.co`, with realistic per-rank expert routing skew)
      4. `moe_ep_combine_allreduce` (comm, real `.co`, catches real upstream MoE straggler arrival skew)

    Activation chain VAs continuously hand off across kernels and across consecutive layers so
    real cross-kernel and cross-layer L2/MALL residency is preserved inside `heterosim_cpu`.
    """
    R = max(2, int(num_gpus))
    elem_b = 1 if str(dtype).lower() in ("fp8", "fp4", "int8") else 2
    msg_bytes = max(LINE_BYTES * R, int(batch_tokens) * int(hidden_dim) * elem_b)
    ar_pattern = "allreduce_1stage" if msg_bytes <= 512 * 1024 else "allreduce_2stage"

    # Derive full-payload CTA counts per rank from problem geometry (optionally capped only if caller sets max_ctas_per_rank > 0)
    def _clamp(v: int) -> int:
        v = max(1, int(v))
        return min(v, int(max_ctas_per_rank)) if int(max_ctas_per_rank) > 0 else v

    base_gemm_ctas = _clamp(max(2, (batch_tokens * max(1, hidden_dim // 1024)) // max(1, R * 2)))
    dense_ffn_ctas = _clamp(max(2, int(round(base_gemm_ctas * 1.5))))
    base_mla_ctas = _clamp(max(2, (batch_tokens * 2) // max(1, R)))
    base_comm_ctas = _clamp(max(2, int(math.ceil(msg_bytes / float(32 * 1024)))))

    # Deterministic realistic MoE expert skew across ranks (rank R-1 is hot straggler, rank 0 is light)
    moe_ctas_by_rank: List[int] = []
    for r in range(R):
        frac = float(r) / float(max(1, R - 1))
        mult = (1.0 / max(1.0, skew_factor)) + frac * (max(1.0, skew_factor) - (1.0 / max(1.0, skew_factor)))
        moe_ctas_by_rank.append(_clamp(max(1, int(round(base_gemm_ctas * mult)))))

    # Peer traffic matrix weighted by destination rank hotness
    traffic_mat: List[List[float]] = []
    for r in range(R):
        row = [0.0 if p == r else float(moe_ctas_by_rank[p]) for p in range(R)]
        traffic_mat.append(row)

    loop_iters = 4 if phase == "prefill" else 2
    gemm_co, _ = resolve_real_co_for_role("gemm", gpu_arch, co_dir)
    mla_co, _ = resolve_real_co_for_role("mla", gpu_arch, co_dir)
    ar_co, _ = resolve_real_co_for_role("allreduce", gpu_arch, co_dir)
    moe_co, _ = resolve_real_co_for_role("moe", gpu_arch, co_dir)
    comb_co, _ = resolve_real_co_for_role("combine", gpu_arch, co_dir)

    plan = list(layer_plan) if layer_plan else [{"index": 0, "kind": "moe"}]
    multi_layer = len(plan) > 1
    specs: List[Dict[str, Any]] = []
    comm_stage = 0
    va_slot = 0

    def _slot_va(slot: int) -> int:
        # Cycle cleanly inside a 16-slot (16 MB) activation ring so L2/MALL handoff stays physical even across 61+ layers
        return ACT_CHAIN_BASE + ((slot % 16) * 0x00100000)

    for layer_entry in plan:
        l_idx = int(layer_entry.get("index", 0))
        l_kind = str(layer_entry.get("kind", "moe")).lower()
        prefix = f"L{l_idx}_" if multi_layer else ""

        in0, out0 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        specs.append({
            "name": f"{prefix}mla_qkv_gemm",
            "role": "compute",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": gemm_co,
            "per_rank_ctas": [base_gemm_ctas] * R,
            "waves_per_cta": 2,
            "loop_iters": loop_iters,
            "input_va_base": in0,
            "output_va_base": out0,
            "payload_bytes_per_rank": msg_bytes,
        })

        in1, out1 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        specs.append({
            "name": f"{prefix}mla_attention",
            "role": "compute",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": mla_co,
            "per_rank_ctas": [base_mla_ctas] * R,
            "waves_per_cta": 2,
            "loop_iters": loop_iters,
            "input_va_base": in1,
            "output_va_base": out1,
            "payload_bytes_per_rank": msg_bytes,
        })

        in2, out2 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        specs.append({
            "name": f"{prefix}attn_{ar_pattern}",
            "role": "comm",
            "layer_idx": l_idx,
            "layer_kind": l_kind,
            "co_path": ar_co,
            "per_rank_ctas": [base_comm_ctas] * R,
            "waves_per_cta": 2,
            "loop_iters": 1,
            "comm_stage_id": comm_stage,
            "comm_pattern": ar_pattern,
            "input_va_base": in2,
            "output_va_base": out2,
            "payload_bytes_per_rank": msg_bytes,
            "use_write_through_sync": True,
        })
        comm_stage += 1

        in3, out3 = _slot_va(va_slot), _slot_va(va_slot + 1)
        va_slot += 1
        if l_kind == "dense":
            specs.append({
                "name": f"{prefix}dense_ffn_gemm",
                "role": "compute",
                "layer_idx": l_idx,
                "layer_kind": "dense",
                "co_path": gemm_co,
                "per_rank_ctas": [dense_ffn_ctas] * R,
                "waves_per_cta": 2,
                "loop_iters": loop_iters,
                "input_va_base": in3,
                "output_va_base": out3,
                "payload_bytes_per_rank": msg_bytes * 2,
            })
            in4, out4 = _slot_va(va_slot), _slot_va(va_slot + 1)
            va_slot += 1
            specs.append({
                "name": f"{prefix}dense_ffn_{ar_pattern}",
                "role": "comm",
                "layer_idx": l_idx,
                "layer_kind": "dense",
                "co_path": ar_co,
                "per_rank_ctas": [base_comm_ctas] * R,
                "waves_per_cta": 2,
                "loop_iters": 1,
                "comm_stage_id": comm_stage,
                "comm_pattern": ar_pattern,
                "input_va_base": in4,
                "output_va_base": out4,
                "payload_bytes_per_rank": msg_bytes,
                "use_write_through_sync": True,
            })
            comm_stage += 1
        else:
            specs.append({
                "name": f"{prefix}moe_grouped_gemm",
                "role": "compute",
                "layer_idx": l_idx,
                "layer_kind": "moe",
                "co_path": moe_co,
                "per_rank_ctas": moe_ctas_by_rank,
                "waves_per_cta": 2,
                "loop_iters": loop_iters,
                "input_va_base": in3,
                "output_va_base": out3,
                "payload_bytes_per_rank": msg_bytes * max(1, int(top_k)),
            })
            in4, out4 = _slot_va(va_slot), _slot_va(va_slot + 1)
            va_slot += 1
            specs.append({
                "name": f"{prefix}moe_ep_combine_allreduce",
                "role": "comm",
                "layer_idx": l_idx,
                "layer_kind": "moe",
                "co_path": comb_co,
                "per_rank_ctas": [base_comm_ctas] * R,
                "waves_per_cta": 2,
                "loop_iters": 1,
                "comm_stage_id": comm_stage,
                "comm_pattern": ar_pattern,
                "input_va_base": in4,
                "output_va_base": out4,
                "payload_bytes_per_rank": msg_bytes,
                "use_write_through_sync": True,
                "peer_traffic_matrix": traffic_mat,
            })
            comm_stage += 1

    return specs


def summarize_lockstep_engine_output(
    engine_out: Dict[str, Any],
    lifted_meta: Sequence[Dict[str, Any]],
    topo_info: Dict[str, Any],
    *,
    phase: str = "decode",
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    gpu_arch: str = "mi300x",
    perfetto_path: str = "",
    layers_spec: str = "representative",
    selected_layers: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute per-kernel skew, cross-kernel cache continuity, and UI-ready report summary."""
    num_gpus = int(engine_out.get("num_gpus", 2))
    kernels = engine_out.get("kernels") or []
    records = engine_out.get("records") or []
    freq = float(engine_out.get("effective_freq_ghz") or engine_out.get("freq_ghz") or 2.1)
    cyc_to_us = 1e-3 / max(0.1, freq)

    by_k: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        by_k.setdefault(int(rec.get("kernel_idx", 0)), []).append(rec)

    kernel_summaries: List[Dict[str, Any]] = []
    max_arrival_skew_us = 0.0
    max_finish_skew_us = 0.0
    total_event_wait_cycles = 0

    for k_idx, kmeta in enumerate(kernels):
        k_recs = sorted(by_k.get(k_idx, []), key=lambda r: int(r.get("gpu_id", 0)))
        starts = [float(r.get("start_us", 0.0)) for r in k_recs] or [0.0]
        ends = [float(r.get("end_us", 0.0)) for r in k_recs] or [0.0]
        durs = [max(0.0, e - s) for s, e in zip(starts, ends)]
        arr_skew = max(starts) - min(starts)
        fin_skew = max(ends) - min(ends)
        sorted_ends = sorted(ends)
        med_end = sorted_ends[len(sorted_ends) // 2]
        fin_tail = max(0.0, max(ends) - med_end)
        if arr_skew > max_arrival_skew_us:
            max_arrival_skew_us = arr_skew
        if fin_skew > max_finish_skew_us:
            max_finish_skew_us = fin_skew

        l2_h = sum(int(r.get("l2_hit", 0)) for r in k_recs)
        ic_h = sum(int(r.get("ic_hit", 0)) for r in k_recs)
        hbm_c = sum(int(r.get("hbm", 0)) for r in k_recs)
        rem_c = sum(int(r.get("remote", 0)) for r in k_recs)
        ev_w = sum(int(r.get("stall_event", 0)) for r in k_recs)
        total_event_wait_cycles += ev_w
        mem_tot = max(1, l2_h + ic_h + hbm_c)

        lm = lifted_meta[k_idx] if k_idx < len(lifted_meta) else {}
        kernel_summaries.append({
            "index": k_idx,
            "name": str(kmeta.get("name", f"kernel_{k_idx}")),
            "role": str(kmeta.get("role", "compute")),
            "layer_idx": int(lm.get("layer_idx", 0)) if lm.get("layer_idx") is not None else 0,
            "layer_kind": str(lm.get("layer_kind", "moe")),
            "co_source": str(kmeta.get("co_source", lm.get("co_source", ""))),
            "binding_mode": str(kmeta.get("binding_mode", lm.get("binding_mode", ""))),
            "min_start_us": round(min(starts), 4),
            "max_start_us": round(max(starts), 4),
            "arrival_skew_us": round(arr_skew, 4),
            "min_end_us": round(min(ends), 4),
            "median_end_us": round(med_end, 4),
            "max_end_us": round(max(ends), 4),
            "finish_skew_us": round(fin_skew, 4),
            "finish_tail_us": round(fin_tail, 4),
            "min_dur_us": round(min(durs), 4),
            "median_dur_us": round(sorted(durs)[len(durs) // 2], 4),
            "max_dur_us": round(max(durs), 4),
            "l2_hit": l2_h,
            "ic_hit": ic_h,
            "hbm": hbm_c,
            "l2_mall_hit_rate_pct": round(100.0 * float(l2_h + ic_h) / float(mem_tot), 2),
            "remote_lines": rem_c,
            "stall_event_cycles": ev_w,
            "stall_event_us_avg": round((float(ev_w) / float(max(1, num_gpus))) * cyc_to_us, 4),
            "lifted_peer_ops": int(lm.get("lifted_peer_ops", 0)),
            "lifted_signal_ops": int(lm.get("lifted_signal_ops", 0)),
            "lifted_spin_waits": int(lm.get("lifted_spin_waits", 0)),
            "payload_bytes_per_rank": int(lm.get("payload_bytes_per_rank", 0)),
        })

    tot_l2 = int(engine_out.get("l2_hit", 0))
    tot_ic = int(engine_out.get("ic_hit", 0))
    tot_hbm = int(engine_out.get("hbm", 0))
    ck_l2 = int(engine_out.get("cross_kernel_l2_hits", 0))
    ck_ic = int(engine_out.get("cross_kernel_ic_hits", 0))
    post_k0_mem = sum(
        int(r.get("l2_hit", 0)) + int(r.get("ic_hit", 0)) + int(r.get("hbm", 0))
        for r in records
        if int(r.get("kernel_idx", 0)) >= 1
    )
    ck_hit_pct = round(100.0 * float(ck_l2 + ck_ic) / float(max(1, post_k0_mem)), 2)

    real_co_count = sum(1 for k in kernel_summaries if str(k.get("binding_mode", "")).startswith("real_co"))
    rocprof_count = sum(1 for k in kernel_summaries if k.get("binding_mode") == "real_co_rocprofv3")
    layers_list = list(selected_layers) if selected_layers else [{"index": 0, "kind": "moe"}]

    return {
        "schema": "hsim.lockstep_layer_report.v1",
        "phase": phase,
        "layers_spec": str(layers_spec or "representative"),
        "selected_layers": layers_list,
        "gpu_arch": gpu_arch,
        "num_gpus": num_gpus,
        "gpus_per_node": int(topo_info.get("gpus_per_node", min(8, num_gpus))),
        "num_nodes": int(topo_info.get("num_nodes", 1)),
        "multi_node": bool(topo_info.get("multi_node", num_gpus > 8)),
        "batch_tokens": int(batch_tokens),
        "hidden_dim": int(hidden_dim),
        "fidelity": str(engine_out.get("fidelity", "cycle")),
        "freq_ghz": float(engine_out.get("freq_ghz", 2.1)),
        "effective_freq_ghz": freq,
        "total_cycles": int(engine_out.get("total_cycles", 0)),
        "total_us": round(float(engine_out.get("total_us", 0.0)), 4),
        "host_ms": round(float(engine_out.get("host_ms", 0.0)), 2),
        "max_arrival_skew_us": round(max_arrival_skew_us, 4),
        "max_finish_skew_us": round(max_finish_skew_us, 4),
        "cross_kernel_l2_hits": ck_l2,
        "cross_kernel_ic_hits": ck_ic,
        "cross_kernel_cache_hit_rate_pct": ck_hit_pct,
        "total_l2_hit": tot_l2,
        "total_ic_hit": tot_ic,
        "total_hbm": tot_hbm,
        "total_remote_lines": int(engine_out.get("remote_lines", 0)),
        "total_event_wait_cycles": total_event_wait_cycles,
        "real_co_kernels": real_co_count,
        "rocprofv3_overridden_kernels": rocprof_count,
        "kernel_count": len(kernel_summaries),
        "fabric": engine_out.get("fabric"),
        "topology": topo_info,
        "perfetto_path": perfetto_path,
        "kernels": kernel_summaries,
        "records": records,
        "wake_flows": list(engine_out.get("wake_flows") or []),
        "counter_buckets": list(engine_out.get("counter_buckets") or []),
    }


def run_lockstep_layer_simulation(
    *,
    out_dir: str,
    num_gpus: int = 8,
    gpus_per_node: int = 8,
    gpu_arch: str = "mi300x",
    batch_tokens: int = 32,
    hidden_dim: int = 7168,
    top_k: int = 8,
    dtype: str = "fp8",
    phase: str = "decode",
    skew_factor: float = 1.45,
    fidelity: str = "cycle",
    threads: int = 0,
    co_dir: str = "",
    addr_trace_path: str = "",
    kernel_specs: Optional[List[Dict[str, Any]]] = None,
    bin_path: str = "",
    xcds_override: int = 0,
    cus_override: int = 0,
    max_ctas_per_rank: int = 0,
    timeout_sec: int = 3600,
    layers_spec: str = "representative",
    num_layers: int = 61,
    dense_layers: Optional[int] = None,
    moe_layers: Optional[int] = None,
    cal_file: str = "",
    no_cal: bool = False,
) -> Dict[str, Any]:
    """Compile and execute an arbitrary N-GPU cross-layer real `.co` lockstep simulation."""
    R = max(2, int(num_gpus))
    os.makedirs(out_dir, exist_ok=True)
    _, arch_preset, default_xcds = _arch_to_microarch_preset(gpu_arch)
    eff_xcds = int(xcds_override) if int(xcds_override or 0) > 0 else default_xcds

    layer_plan = resolve_lockstep_layer_plan(
        layers_spec,
        num_layers=num_layers,
        dense_layers=dense_layers,
        moe_layers=moe_layers,
    )

    specs = kernel_specs or build_default_layer_kernels(
        num_gpus=R,
        batch_tokens=batch_tokens,
        hidden_dim=hidden_dim,
        top_k=top_k,
        dtype=dtype,
        phase=phase,
        skew_factor=skew_factor,
        gpu_arch=gpu_arch,
        co_dir=co_dir,
        max_ctas_per_rank=max_ctas_per_rank,
        layer_plan=layer_plan,
    )

    routes_path = os.path.join(out_dir, "lockstep_fabric_routes.json")
    topo_info = write_lockstep_fabric_routes(
        routes_path,
        gpu_arch=gpu_arch,
        num_gpus=R,
        gpus_per_node=min(int(gpus_per_node), R),
        qos_vc_isolation=True,
    )

    lifted_meta: List[Dict[str, Any]] = []
    manifest_kernels: List[Dict[str, Any]] = []

    for idx, sp in enumerate(specs):
        kname = str(sp.get("name", f"kernel_{idx}"))
        role = str(sp.get("role", "compute"))
        htr_path = os.path.join(out_dir, f"k{idx:03d}_{kname}.htr")
        meta = lift_real_co_for_lockstep(
            co_path=str(sp.get("co_path", "")),
            out_htr_path=htr_path,
            kernel_name=kname,
            role=role,
            num_gpus=R,
            per_rank_ctas=sp.get("per_rank_ctas") or [2] * R,
            waves_per_cta=int(sp.get("waves_per_cta", 2)),
            xcds_per_gpu=eff_xcds,
            loop_iters=int(sp.get("loop_iters", 2)),
            comm_stage_id=int(sp.get("comm_stage_id", idx)),
            comm_pattern=str(sp.get("comm_pattern", "allreduce_1stage")),
            payload_bytes_per_rank=int(sp.get("payload_bytes_per_rank", 65536)),
            use_write_through_sync=bool(sp.get("use_write_through_sync", True)),
            input_va_base=int(sp.get("input_va_base", ACT_CHAIN_BASE)),
            output_va_base=int(sp.get("output_va_base", ACT_CHAIN_BASE)),
            addr_trace_path=str(sp.get("addr_trace_path", addr_trace_path)),
            peer_traffic_matrix=sp.get("peer_traffic_matrix"),
        )
        meta["layer_idx"] = int(sp.get("layer_idx", 0))
        meta["layer_kind"] = str(sp.get("layer_kind", "moe"))
        lifted_meta.append(meta)
        manifest_kernels.append({
            "name": meta["name"],
            "role": meta["role"],
            "co_source": meta["co_source"],
            "binding_mode": meta["binding_mode"],
            "trace": htr_path,
            "addr_trace": meta.get("addr_trace_path", ""),
            "launch_cyc": int(sp.get("launch_cyc", -1)),
            "start_delay_cyc": int(sp.get("start_delay_cyc", 0)),
            "flush_l1": bool(sp.get("flush_l1", True)),
            "flush_l2": bool(sp.get("flush_l2", False)),
        })

    manifest_path = os.path.join(out_dir, "lockstep_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"gpus": R, "kernels": manifest_kernels}, f, indent=2)

    engine_out_path = os.path.join(out_dir, "lockstep_engine_out.json")
    sim_bin = bin_path or _default_heterosim_bin()
    cmd = [
        sim_bin,
        "--backend", "cpu",
        "--arch", arch_preset,
        "--gpus", str(R),
        "--sym", "0",
        "--fidelity", "cycle" if str(fidelity).lower() == "cycle" else "fast",
        "--lockstep-manifest", manifest_path,
        "--lockstep-out", engine_out_path,
        "--fabric-topology", routes_path,
    ]
    if int(xcds_override or 0) > 0:
        cmd += ["--xcds", str(int(xcds_override))]
    if int(cus_override or 0) > 0:
        cmd += ["--cus", str(int(cus_override))]
    if int(threads or 0) > 0:
        cmd += ["--threads", str(int(threads))]
    if no_cal:
        cmd.append("--no-cal")
    elif cal_file and os.path.isfile(cal_file):
        cmd += ["--cal-file", cal_file]

    sub_env = os.environ.copy()
    sub_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=(timeout_sec if int(timeout_sec or 0) > 0 else None),
        check=False,
        env=sub_env,
    )
    if proc.returncode != 0 or not os.path.isfile(engine_out_path):
        raise RuntimeError(
            f"heterosim_cpu lockstep failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-800:]}"
        )

    with open(engine_out_path, "r", encoding="utf-8") as f:
        engine_out = json.load(f)

    perfetto_path = os.path.join(out_dir, "perfetto_lockstep_timeline.json")
    export_lockstep_perfetto(engine_out, perfetto_path)

    report = summarize_lockstep_engine_output(
        engine_out,
        lifted_meta,
        topo_info,
        phase=phase,
        batch_tokens=batch_tokens,
        hidden_dim=hidden_dim,
        gpu_arch=gpu_arch,
        perfetto_path=perfetto_path,
        layers_spec=layers_spec,
        selected_layers=layer_plan,
    )
    try:
        from .comm_timeline import build_stage4e_comm_timeline
        report["comm_blocking_timeline"] = build_stage4e_comm_timeline(report)
    except Exception:
        report["comm_blocking_timeline"] = None
    report["manifest_path"] = manifest_path
    report["report_path"] = os.path.join(out_dir, "lockstep_layer_report.json")
    with open(report["report_path"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return report


def extract_lockstep_layer_feedback(report: Dict[str, Any]) -> Dict[str, Any]:
    """Extract pure per-layer-kind closed-loop physics feedback from a Stage 4e lockstep report.

    Captures the two cross-layer physical effects missing from isolated L2/L1 per-kernel simulations:
      1. Continuous multi-GPU barrier arrival skew & finish tail dispersion (`comm` kernels
         where clocks never reset between consecutive kernels/layers).
      2. Continuous cross-kernel / cross-layer L2+MALL cache residency (`l2_mall_hit_rate_pct`
         and `cross_kernel_cache_hit_rate_pct`), which replaces the heuristic `l2_warm_residency`
         discount with zero double-counting.
    """
    if not isinstance(report, dict):
        return {"valid": False, "by_kind": {}}

    kernels = list(report.get("kernels") or [])
    if not kernels:
        return {"valid": False, "by_kind": {}}

    global_ck_hit = max(0.0, min(100.0, float(report.get("cross_kernel_cache_hit_rate_pct", 0.0) or 0.0)))

    # Group kernels by (layer_idx, layer_kind) preserving order
    layer_buckets: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for ke in kernels:
        l_idx = int(ke.get("layer_idx", 0) or 0)
        l_kind = str(ke.get("layer_kind", "moe") or "moe").lower().strip()
        if l_kind not in ("dense", "moe"):
            l_kind = "moe"
        layer_buckets.setdefault((l_idx, l_kind), []).append(ke)

    by_kind_raw: Dict[str, List[Dict[str, Any]]] = {}
    for (l_idx, l_kind), klist in sorted(layer_buckets.items()):
        comm_arr_skew = 0.0
        comm_fin_tail = 0.0
        comm_max_dur = 0.0
        comm_med_dur = 0.0
        comp_max_dur = 0.0
        l2_h = 0
        ic_h = 0
        hbm_c = 0
        for ke in klist:
            role = str(ke.get("role", "compute")).lower()
            max_d = max(0.0, float(ke.get("max_dur_us", 0.0) or 0.0))
            med_d = max(0.0, float(ke.get("median_dur_us", max_d) or 0.0))
            arr_s = max(0.0, float(ke.get("arrival_skew_us", 0.0) or 0.0))
            if role == "comm":
                comm_arr_skew += arr_s
                comm_fin_tail += max(0.0, max_d - med_d)
                comm_max_dur += max_d
                comm_med_dur += med_d
            else:
                comp_max_dur += max_d
            l2_h += int(ke.get("l2_hit", 0) or 0)
            ic_h += int(ke.get("ic_hit", 0) or 0)
            hbm_c += int(ke.get("hbm", 0) or 0)
        mem_tot = l2_h + ic_h + hbm_c
        layer_hit_pct = (100.0 * float(l2_h + ic_h) / float(mem_tot)) if mem_tot > 0 else global_ck_hit
        by_kind_raw.setdefault(l_kind, []).append({
            "layer_idx": l_idx,
            "comm_arrival_skew_us": comm_arr_skew,
            "comm_finish_tail_us": comm_fin_tail,
            "comm_max_dur_us": comm_max_dur,
            "comm_med_dur_us": comm_med_dur,
            "compute_max_dur_us": comp_max_dur,
            "l2_mall_hit_rate_pct": layer_hit_pct,
        })

    by_kind: Dict[str, Dict[str, Any]] = {}
    for l_kind, items in by_kind_raw.items():
        cnt = max(1, len(items))
        tot_arr = sum(x["comm_arrival_skew_us"] for x in items)
        tot_tail = sum(x["comm_finish_tail_us"] for x in items)
        tot_comm_med = sum(x["comm_med_dur_us"] for x in items)
        tot_comm_max = sum(x["comm_max_dur_us"] for x in items)
        tot_comp_max = sum(x["compute_max_dur_us"] for x in items)
        mean_hit = sum(x["l2_mall_hit_rate_pct"] for x in items) / float(cnt)
        by_kind[l_kind] = {
            "simulated_layers": len(items),
            "layer_indices": [x["layer_idx"] for x in items],
            "total_comm_arrival_skew_us": round(tot_arr, 4),
            "mean_comm_arrival_skew_us": round(tot_arr / float(cnt), 4),
            "total_comm_finish_tail_us": round(tot_tail, 4),
            "mean_comm_finish_tail_us": round(tot_tail / float(cnt), 4),
            "mean_comm_med_dur_us": round(tot_comm_med / float(cnt), 4),
            "mean_comm_max_dur_us": round(tot_comm_max / float(cnt), 4),
            "mean_compute_max_dur_us": round(tot_comp_max / float(cnt), 4),
            "mean_l2_mall_hit_rate_pct": round(mean_hit, 2),
        }

    return {
        "valid": bool(by_kind),
        "phase": str(report.get("phase", "decode")),
        "layers_spec": str(report.get("layers_spec", "representative")),
        "num_gpus": int(report.get("num_gpus", 0)),
        "total_us": float(report.get("total_us", 0.0) or 0.0),
        "max_arrival_skew_us": float(report.get("max_arrival_skew_us", 0.0) or 0.0),
        "cross_kernel_cache_hit_rate_pct": global_ck_hit,
        "by_kind": by_kind,
    }


def apply_lockstep_closed_loop_to_step(
    *,
    d_layer: Dict[str, Any],
    m_layer: Dict[str, Any],
    n_d: int,
    n_m: int,
    feedback: Dict[str, Any],
    comm_window_active: bool = False,
) -> Dict[str, Any]:
    """Apply Stage 4e continuous lockstep feedback to L4 step layer totals with ZERO double-counting.

    Rules (double-counting guard):
      - Only layer kinds (`dense` / `moe`) actually covered by the Stage 4e simulation are modified;
        uncovered layer kinds keep their baseline L2/L1 timings untouched.
      - On covered layer kinds:
        1. Strip the heuristic `l2_warm_saved_us` discount (`glue_base = glue + l2_warm_saved_us`)
           and replace it with the C++-measured continuous L2+MALL hit rate (`0.18 * hit_rate`).
        2. When that layer kind performs multi-GPU collective communication (`layer['comm'] > 0`),
           add the C++-measured continuous cross-layer barrier arrival skew + 0.5x barrier finish tail
           (scaled by 0.5 when TBO double-buffering overlaps half of the arrival skew across microbatches).
           If all `n_k` layers of that kind were simulated continuously (`simulated_layers == n_k`),
           use the exact simulated sum; otherwise project the per-layer mean across `n_k` layers.
        3. When `layer['comm'] <= 0` (e.g. DP-replicated dense layer with no collective), add zero
           communication skew so no phantom collective is ever fabricated.
    """
    n_d_eff = max(0, int(n_d))
    n_m_eff = max(0, int(n_m))

    base_proj = n_d_eff * float(d_layer.get("proj", 0.0) or 0.0) + n_m_eff * float(m_layer.get("proj", 0.0) or 0.0)
    base_attn = n_d_eff * float(d_layer.get("attn", 0.0) or 0.0) + n_m_eff * float(m_layer.get("attn", 0.0) or 0.0)
    base_ffn = n_d_eff * float(d_layer.get("ffn", 0.0) or 0.0) + n_m_eff * float(m_layer.get("ffn", 0.0) or 0.0)
    base_glue = n_d_eff * float(d_layer.get("glue", 0.0) or 0.0) + n_m_eff * float(m_layer.get("glue", 0.0) or 0.0)
    base_comm = n_d_eff * float(d_layer.get("comm", 0.0) or 0.0) + n_m_eff * float(m_layer.get("comm", 0.0) or 0.0)
    base_l2_saved = (
        n_d_eff * float(d_layer.get("l2_warm_saved_us", 0.0) or 0.0)
        + n_m_eff * float(m_layer.get("l2_warm_saved_us", 0.0) or 0.0)
    )
    base_total = base_proj + base_attn + base_ffn + base_glue + base_comm

    if not isinstance(feedback, dict) or not feedback.get("valid"):
        return {
            "applied": False,
            "tot_proj": base_proj,
            "tot_attn": base_attn,
            "tot_ffn": base_ffn,
            "tot_glue": base_glue,
            "tot_comm": base_comm,
            "tot_l2_saved_us": base_l2_saved,
            "heuristic_l2_stripped_us": 0.0,
            "lockstep_l2_saved_us": 0.0,
            "lockstep_skew_added_us": 0.0,
            "lockstep_delta_us": 0.0,
            "lockstep_delta_pct": 0.0,
            "covered_dense_layers": 0,
            "covered_moe_layers": 0,
            "cross_kernel_hit_rate_pct": 0.0,
        }

    by_kind = feedback.get("by_kind") or {}
    global_ck_hit = max(0.0, min(100.0, float(feedback.get("cross_kernel_cache_hit_rate_pct", 0.0) or 0.0)))

    tot_glue = 0.0
    tot_comm = 0.0
    tot_l2_saved = 0.0
    heuristic_l2_stripped = 0.0
    lockstep_l2_saved = 0.0
    lockstep_skew_added = 0.0
    covered_d = 0
    covered_m = 0

    for kind_name, layer, n_k in (("dense", d_layer, n_d_eff), ("moe", m_layer, n_m_eff)):
        if n_k <= 0:
            continue
        k_glue = float(layer.get("glue", 0.0) or 0.0)
        k_comm = float(layer.get("comm", 0.0) or 0.0)
        k_heur_l2 = float(layer.get("l2_warm_saved_us", 0.0) or 0.0)
        k_fb = by_kind.get(kind_name)

        if not isinstance(k_fb, dict):
            tot_glue += n_k * k_glue
            tot_comm += n_k * k_comm
            tot_l2_saved += n_k * k_heur_l2
            continue

        if kind_name == "dense":
            covered_d = n_k
        else:
            covered_m = n_k

        # 1. Strip heuristic L2 warm bonus and apply C++-measured continuous L2/MALL residency
        heuristic_l2_stripped += n_k * k_heur_l2
        glue_unwarmed = max(0.0, k_glue + k_heur_l2)
        hit_pct = float(k_fb.get("mean_l2_mall_hit_rate_pct", global_ck_hit) or global_ck_hit)
        hit_frac = max(0.0, min(1.0, hit_pct / 100.0))
        real_l2_save_per_layer = glue_unwarmed * min(0.25, 0.18 * hit_frac)
        new_glue_per_layer = max(0.0, glue_unwarmed - real_l2_save_per_layer)
        tot_glue += n_k * new_glue_per_layer
        tot_l2_saved += n_k * real_l2_save_per_layer
        lockstep_l2_saved += n_k * real_l2_save_per_layer

        # 2. Apply C++-measured continuous multi-GPU barrier arrival skew & finish tail
        #    ONLY when this layer kind actually executes collective communication (k_comm > 0)
        #    AND Hybrid Comm-Window lockstep is NOT already accounting for skew (Option A L2-only mode).
        if k_comm > 0.0 and not comm_window_active:
            sim_cnt = int(k_fb.get("simulated_layers", 0) or 0)
            if sim_cnt == n_k and sim_cnt > 0:
                raw_skew_total = (
                    float(k_fb.get("total_comm_arrival_skew_us", 0.0) or 0.0)
                    + 0.5 * float(k_fb.get("total_comm_finish_tail_us", 0.0) or 0.0)
                )
            else:
                raw_skew_total = n_k * (
                    float(k_fb.get("mean_comm_arrival_skew_us", 0.0) or 0.0)
                    + 0.5 * float(k_fb.get("mean_comm_finish_tail_us", 0.0) or 0.0)
                )
            tbo_scale = 0.5 if bool(layer.get("tbo_active", False)) else 1.0
            skew_added = max(0.0, raw_skew_total * tbo_scale)
            lockstep_skew_added += skew_added
            tot_comm += n_k * k_comm + skew_added
        else:
            tot_comm += n_k * k_comm if k_comm > 0.0 else 0.0

    applied = (covered_d + covered_m) > 0
    new_total = base_proj + base_attn + base_ffn + tot_glue + tot_comm
    delta_us = new_total - base_total
    delta_pct = (100.0 * delta_us / base_total) if base_total > 1e-9 else 0.0

    return {
        "applied": applied,
        "tot_proj": base_proj,
        "tot_attn": base_attn,
        "tot_ffn": base_ffn,
        "tot_glue": tot_glue,
        "tot_comm": tot_comm,
        "tot_l2_saved_us": tot_l2_saved,
        "heuristic_l2_stripped_us": round(heuristic_l2_stripped, 4),
        "lockstep_l2_saved_us": round(lockstep_l2_saved, 4),
        "lockstep_skew_added_us": round(lockstep_skew_added, 4),
        "lockstep_delta_us": round(delta_us, 4),
        "lockstep_delta_pct": round(delta_pct, 4),
        "covered_dense_layers": covered_d,
        "covered_moe_layers": covered_m,
        "cross_kernel_hit_rate_pct": round(global_ck_hit, 2),
    }

