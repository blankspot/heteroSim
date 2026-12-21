#!/usr/bin/env python3
"""
tools/io_m6_validation_report.py — M5/M6 Real C++ Microarch Validation, Sensitivity Sweep
& ASTRA-sim 3.0 Qualitative Cross-Check Report Generator.

Executes real `heterosim_cpu` simulations (never analytic placeholders) and emits:
  - docs/IO_M6_VALIDATION_REPORT.json
  - docs/IO_M6_VALIDATION_REPORT.md
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.kernel_isa.src.dwarf_comm_extractor import load_extracted_real_comm_ir
from modules.kernel_isa.src.io_calibration_interfaces import export_astrasim3_workload
from modules.kernel_isa.src.io_modeling_studio import (
    HARDWARE_PROFILES,
    IoStudyConfig,
    _run_one_microarch_case,
    run_io_cosim_study,
    run_microarch_verification_suite,
)
from modules.kernel_isa.src.mori_megamoe_extractor import load_extracted_image_profiles

OUT_JSON = os.path.join(REPO_ROOT, "docs", "IO_M6_VALIDATION_REPORT.json")
OUT_MD = os.path.join(REPO_ROOT, "docs", "IO_M6_VALIDATION_REPORT.md")


def _spearman_rank_agreement(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0
    def _ranks(vals: List[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for pos, idx in enumerate(order):
            r[idx] = float(pos + 1)
        return r
    rx = _ranks(xs)
    ry = _ranks(ys)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return round(1.0 - (6.0 * d2) / (n * (n * n - 1)), 4)


def run_sdma_4stage_sweep() -> List[Dict[str, Any]]:
    sizes = [4096, 16384, 65536, 262144, 1048576, 2097152]
    rows: List[Dict[str, Any]] = []
    for sz in sizes:
        cfg_sdma = IoStudyConfig(hardware_id="cdna4_mi355x_xgmi", kernel_path="sdma_4stage_bench", transport="sdma", num_ranks=4)
        cfg_lsa = IoStudyConfig(hardware_id="cdna4_mi355x_xgmi", kernel_path="sdma_4stage_bench", transport="lsa", num_ranks=4)
        m_sdma = _run_one_microarch_case(cfg_sdma, sdma_msg_bytes=sz)
        m_lsa = _run_one_microarch_case(cfg_lsa, sdma_msg_bytes=sz)
        ss = (m_sdma["fabric_telemetry"].get("sdma_stages") or {})
        ctrl = int(ss.get("ctrl", 0))
        sched = int(ss.get("sched", 0))
        copy_c = int(ss.get("copy", 0))
        sync_c = int(ss.get("sync", 0))
        tot_s = max(1, ctrl + sched + copy_c + sync_c)
        rows.append({
            "msg_bytes": sz,
            "sdma_cycles": m_sdma["cycles"],
            "lsa_cycles": m_lsa["cycles"],
            "winner": "SDMA" if m_sdma["cycles"] < m_lsa["cycles"] else "LSA",
            "sdma_speedup_vs_lsa": round(m_lsa["cycles"] / max(1, m_sdma["cycles"]), 3),
            "ctrl_cycles": ctrl,
            "sched_cycles": sched,
            "copy_cycles": copy_c,
            "sync_cycles": sync_c,
            "non_copy_pct": round(100.0 * (ctrl + sched + sync_c) / tot_s, 1),
        })
    return rows


def run_nuna_matrix() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for hw_id in ("cdna3_mi300x_xgmi", "cdna4_mi355x_xgmi"):
        for port_hash in ("low_bits_baseline", "nuna_locality_aware"):
            for nps in ("NPS1", "NPS2"):
                cfg = IoStudyConfig(
                    hardware_id=hw_id,
                    kernel_path="nuna_b1_bench",
                    num_ranks=4,
                    address_port_hash=port_hash,
                    memory_partition=nps,
                )
                m = _run_one_microarch_case(cfg)
                nu = (m["fabric_telemetry"].get("nuna") or {})
                rl = (m["fabric_telemetry"].get("remote_latency") or {})
                rows.append({
                    "hardware_id": hw_id,
                    "iods": int(HARDWARE_PROFILES[hw_id]["iods_per_gpu"]),
                    "port_hash": port_hash,
                    "nps": nps,
                    "cycles": m["cycles"],
                    "wall_us": m["wall_us"],
                    "local_iod_reqs": int(nu.get("local", 0)),
                    "cross_iod_reqs": int(nu.get("cross", 0)),
                    "hop_cycles": int(nu.get("hop_cycles", 0)),
                    "lat_p50": int(rl.get("p50", 0)),
                    "lat_p99": int(rl.get("p99", 0)),
                    "lat_max": int(rl.get("max", 0)),
                    "dispersion": float(rl.get("dispersion", 0.0)),
                })
    return rows


def run_dual_batch_comparison() -> Dict[str, Any]:
    cfg = IoStudyConfig(
        hardware_id="cdna4_mi355x_xgmi",
        kernel_path="dual_batch_overlap",
        transport="sdma",
        num_ranks=4,
        tokens_per_rank=64,
    )
    m_ov = _run_one_microarch_case(cfg, dual_batch_sequential=False)
    m_seq = _run_one_microarch_case(cfg, dual_batch_sequential=True)
    return {
        "overlap_cycles": m_ov["cycles"],
        "overlap_us": m_ov["wall_us"],
        "sequential_cycles": m_seq["cycles"],
        "sequential_us": m_seq["wall_us"],
        "speedup": round(m_seq["cycles"] / max(1, m_ov["cycles"]), 3),
    }


def run_sensitivity_sweep() -> Dict[str, Any]:
    # Sweep uncertain parameters (§9): verify qualitative conclusion (fused < staged, loc_hash <= base_hash)
    nuna_hop_results = []
    for hop in (30, 60, 120):
        c_base = IoStudyConfig(hardware_id="cdna3_mi300x_xgmi", kernel_path="nuna_b1_bench", num_ranks=4, address_port_hash="low_bits_baseline")
        c_loc = IoStudyConfig(hardware_id="cdna3_mi300x_xgmi", kernel_path="nuna_b1_bench", num_ranks=4, address_port_hash="nuna_locality_aware")
        mb = _run_one_microarch_case(c_base, extra_cli_args=["--nuna-hop-cyc", str(hop)])
        ml = _run_one_microarch_case(c_loc, extra_cli_args=["--nuna-hop-cyc", str(hop)])
        nuna_hop_results.append({
            "nuna_hop_cyc": hop,
            "low_bits_cycles": mb["cycles"],
            "locality_aware_cycles": ml["cycles"],
            "locality_wins": ml["cycles"] < mb["cycles"],
        })

    sdma_db_results = []
    for db in (900, 1800, 3600):
        cfg_s = IoStudyConfig(hardware_id="cdna4_mi355x_xgmi", kernel_path="sdma_4stage_bench", transport="sdma", num_ranks=4)
        m4k = _run_one_microarch_case(cfg_s, sdma_msg_bytes=4096, enable_sdma_4stage=False, extra_cli_args=[
            "--sdma-ctrl-cyc", "300", "--sdma-doorbell", str(db), "--sdma-tlb-cyc", "450", "--sdma-signal-cyc", "900"
        ])
        m2m = _run_one_microarch_case(cfg_s, sdma_msg_bytes=2097152, enable_sdma_4stage=False, extra_cli_args=[
            "--sdma-ctrl-cyc", "300", "--sdma-doorbell", str(db), "--sdma-tlb-cyc", "450", "--sdma-signal-cyc", "900"
        ])
        def _nc(m: Dict[str, Any]) -> float:
            ss = (m["fabric_telemetry"].get("sdma_stages") or {})
            tot = max(1, sum(int(ss.get(k, 0)) for k in ("ctrl", "sched", "copy", "sync")))
            return round(100.0 * (int(ss.get("ctrl", 0)) + int(ss.get("sched", 0)) + int(ss.get("sync", 0))) / tot, 1)
        sdma_db_results.append({
            "sdma_doorbell_cyc": db,
            "non_copy_4kb_pct": _nc(m4k),
            "non_copy_2mb_pct": _nc(m2m),
            "trend_holds": _nc(m4k) > _nc(m2m),
        })

    fusion_results = []
    for label, use_wt in (("write_through", True), ("agent_release", False)):
        mf = _run_one_microarch_case(IoStudyConfig(
            hardware_id="cdna4_mi355x_xgmi", kernel_path="aiter_megamoe_fused", num_ranks=4, use_write_through_sync=use_wt
        ))
        ms = _run_one_microarch_case(IoStudyConfig(
            hardware_id="cdna4_mi355x_xgmi", kernel_path="mori_ep_staged", num_ranks=4, use_write_through_sync=False
        ))
        fusion_results.append({
            "sync_mode": label,
            "fused_cycles": mf["cycles"],
            "staged_cycles": ms["cycles"],
            "speedup": round(ms["cycles"] / max(1, mf["cycles"]), 2),
            "fused_wins": mf["cycles"] < ms["cycles"],
        })

    return {
        "nuna_hop_sweep": nuna_hop_results,
        "sdma_doorbell_sweep": sdma_db_results,
        "megamoe_fusion_sweep": fusion_results,
        "all_invariants_hold": (
            all(r["locality_wins"] for r in nuna_hop_results)
            and all(r["trend_holds"] for r in sdma_db_results)
            and all(r["fused_wins"] for r in fusion_results)
        ),
    }


def run_astrasim3_crosscheck() -> Dict[str, Any]:
    workloads = [
        ("custom_allreduce_1stage", "lsa"),
        ("custom_allreduce_2stage", "lsa"),
        ("aiter_megamoe_fused", "lsa"),
        ("mori_ep_staged", "lsa"),
        ("mori_ep_staged", "sdma"),
    ]
    rows: List[Dict[str, Any]] = []
    cpp_us: List[float] = []
    an_us: List[float] = []
    for kpath, transport in workloads:
        cfg = IoStudyConfig(hardware_id="cdna4_mi355x_xgmi", kernel_path=kpath, transport=transport, num_ranks=4)
        m = _run_one_microarch_case(cfg)
        study = run_io_cosim_study(cfg.to_dict())
        astra = export_astrasim3_workload(study)
        an_val = float(study["result"]["total_us"])
        rows.append({
            "kernel_path": kpath,
            "transport": transport,
            "heterosim_cpu_cycles": m["cycles"],
            "heterosim_cpu_us": m["wall_us"],
            "analytic_us": an_val,
            "astrasim3_primitives_per_rank": len(astra["rank_tracks"][0]["primitives"]),
            "astrasim3_bytes_per_rank": astra["total_bytes_per_rank"],
        })
        cpp_us.append(float(m["wall_us"]))
        an_us.append(an_val)
    return {
        "rows": rows,
        "spearman_cpp_vs_analytic_rank": _spearman_rank_agreement(cpp_us, an_us),
    }


def render_markdown(report: Dict[str, Any]) -> str:
    v = report["verification_10"]
    ir = report["real_container_ir"]
    ext = report["extracted_profiles"]
    db = report["dual_batch_overlap"]
    sens = report["sensitivity_sweep"]
    astra = report["astrasim3_crosscheck"]

    lines: List[str] = [
        "# HeteroSim-GPU IO 增强方案（v0.2）M5/M6 综合验证报告",
        "",
        f"> 生成时间：{report['generated_at']}  ",
        f"> 数据状态：`status = uncalibrated_estimate`（全部由真实 C++ `heterosim_cpu` 与本地推理镜像静态提取生成）  ",
        "> **边界声明**：在未导入目标平台真实 B1–B7 微基准前，本报告仅验证**相对加速比、瓶颈排序与方向性趋势**，不承诺真机绝对微秒精度。",
        "",
        f"## 1. C++ 微架构 10 项机制验证（{v['summary']['passed']}/{v['summary']['total']} PASS）",
        "",
        "| ID | 验证项 | 状态 | 实测输出 |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for c in v["checks"]:
        lines.append(f"| `{c['id']}` | {c['title']} | **{c['status'].upper()}** | `{c['measured']}` |")

    ar = ir.get("all_reduce_co") or {}
    m2 = ir.get("mori_epv2_dwarf") or {}
    sa = ir.get("sglang_mori_audit") or {}
    lines.extend([
        "",
        "## 2. 真实推理镜像 S1→S3 提取与 §3.5 核对结果",
        "",
        f"- **镜像**：`{ir.get('source_image', '')}`",
        f"- **源码提交**：`sglang={ext.get('source_commits', {}).get('sglang')}` / `aiter={ext.get('source_commits', {}).get('aiter')}` / `mori={ext.get('source_commits', {}).get('mori')}`",
        f"- **AITER `all_reduce.co`**：共 `{ar.get('counts', {}).get('total_insts')}` 条 ISA，`s_load_dwordx2={ar.get('counts', {}).get('s_load_dwordx2')}`，`buffer/global_load={ar.get('counts', {}).get('buffer_or_global_load')}`，`store={ar.get('counts', {}).get('buffer_or_global_store')}`，`atomic={ar.get('counts', {}).get('atomic')}`，`valu_add_reduce={ar.get('counts', {}).get('valu_add_reduce')}`；指针形态 `{ar.get('pointer_forms_detected')}`。",
        f"- **MORI EPv2 `-g` DWARF 内联锚点**：提取 `{m2.get('dwarf_anchor_count')}` 个锚点，与纯 ISA 交叉校验一致率 **`{m2.get('cross_check_agreement_pct')}%`**，未归类访存 `{len(m2.get('unresolved_mem_ops') or [])}`。",
        f"- **SGLang `moriep.py` 审计**：激活代际 `{sa.get('active_mori_generation')}`，内核类型 `{sa.get('kernel_types_referenced')}`，MORI EPv2 Combine 模式 **`{sa.get('mori_epv2_combine_mode')}`**（`{sa.get('mori_epv2_combine_evidence')}`）。",
        "",
        "## 3. M5 SDMA 4 阶段延迟拆分与真实 LSA→SDMA 交叉曲线（4 KB – 2 MB）",
        "",
        f"- 实测交叉点：**`{report.get('sdma_crossover_bytes_measured', 'N/A')} B`**",
        "",
        "| 消息大小 | SDMA cyc | LSA cyc | 胜出 | SDMA vs LSA | ctrl | sched | copy | sync | 非拷贝占比 |",
        "| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["sdma_4stage_sweep"]:
        lines.append(
            f"| {r['msg_bytes']//1024} KB | {r['sdma_cycles']} | {r['lsa_cycles']} | **{r['winner']}** | "
            f"{r['sdma_speedup_vs_lsa']:.2f}× | {r['ctrl_cycles']} | {r['sched_cycles']} | {r['copy_cycles']} | {r['sync_cycles']} | {r['non_copy_pct']}% |"
        )

    lines.extend([
        "",
        "## 4. M5 NUNA 多 IOD × 端口哈希 × NPS 矩阵",
        "",
        "| 硬件 | IOD | 端口哈希 | NPS | Cycles | Local IOD | Cross IOD | Hop cyc | P50 | P99 | Max | Dispersion |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["nuna_matrix"]:
        lines.append(
            f"| `{r['hardware_id']}` | {r['iods']} | `{r['port_hash']}` | {r['nps']} | "
            f"{r['cycles']} | {r['local_iod_reqs']} | {r['cross_iod_reqs']} | {r['hop_cycles']} | "
            f"{r['lat_p50']} | {r['lat_p99']} | {r['lat_max']} | {r['dispersion']:.3f}× |"
        )

    lines.extend([
        "",
        "## 5. M5 双 Batch 重叠（GEMM A + SDMA EP B）",
        "",
        f"- 顺序执行：`{db['sequential_cycles']} cyc`（`{db['sequential_us']} µs`）",
        f"- 双 Batch 重叠：`{db['overlap_cycles']} cyc`（`{db['overlap_us']} µs`）",
        f"- 实测加速比：**`{db['speedup']}×`**",
        "",
        f"## 6. M6 不确定参数敏感性扫描（全范围不变量通过：`{sens['all_invariants_hold']}`）",
        "",
        "### 6.1 `nuna_hop_cyc` ∈ {30, 60, 120}",
        "",
        "| hop_cyc | low_bits cyc | locality_aware cyc | locality 不差于基线 |",
        "| ---: | ---: | ---: | :---: |",
    ])
    for r in sens["nuna_hop_sweep"]:
        lines.append(f"| {r['nuna_hop_cyc']} | {r['low_bits_cycles']} | {r['locality_aware_cycles']} | {'PASS' if r['locality_wins'] else 'FAIL'} |")

    lines.extend([
        "",
        "### 6.2 `sdma_doorbell_cyc` ∈ {900, 1800, 3600}",
        "",
        "| doorbell_cyc | 4KB 非拷贝占比 | 2MB 非拷贝占比 | 趋势成立 |",
        "| ---: | ---: | ---: | :---: |",
    ])
    for r in sens["sdma_doorbell_sweep"]:
        lines.append(f"| {r['sdma_doorbell_cyc']} | {r['non_copy_4kb_pct']}% | {r['non_copy_2mb_pct']}% | {'PASS' if r['trend_holds'] else 'FAIL'} |")

    lines.extend([
        "",
        "### 6.3 MegaMoE 融合 vs 分阶段（Write-Through / Agent Release）",
        "",
        "| 同步模式 | Fused cyc | Staged cyc | 加速比 | Fused 更优 |",
        "| :--- | ---: | ---: | ---: | :---: |",
    ])
    for r in sens["megamoe_fusion_sweep"]:
        lines.append(f"| `{r['sync_mode']}` | {r['fused_cycles']} | {r['staged_cycles']} | {r['speedup']}× | {'PASS' if r['fused_wins'] else 'FAIL'} |")

    lines.extend([
        "",
        f"## 7. M6 ASTRA-sim 3.0 原语对齐与定性交叉校验（Spearman ρ = `{astra['spearman_cpp_vs_analytic_rank']}`）",
        "",
        "| Kernel 路径 | 传输 | `heterosim_cpu` µs | 解析模型 µs | ASTRA-sim 原语数/rank | 字节/rank |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for r in astra["rows"]:
        lines.append(
            f"| `{r['kernel_path']}` | `{r['transport']}` | {r['heterosim_cpu_us']} | "
            f"{r['analytic_us']} | {r['astrasim3_primitives_per_rank']} | {r['astrasim3_bytes_per_rank']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ver = run_microarch_verification_suite({"hardware_id": "cdna4_mi355x_xgmi"})
    ir = load_extracted_real_comm_ir()
    ext = load_extracted_image_profiles()
    report = {
        "schema": "hsim.io_m6_validation_report.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "uncalibrated_estimate",
        "verification_10": ver,
        "real_container_ir": ir,
        "extracted_profiles": {
            "source_image": ext.get("source_image"),
            "source_commits": ext.get("source_commits"),
            "dispatch_rules": len((ext.get("flydsl_megamoe_tuning") or {}).get("dispatch") or []),
            "combine_rules": len((ext.get("flydsl_megamoe_tuning") or {}).get("combine") or []),
        },
        "sdma_4stage_sweep": (sdma_sweep := run_sdma_4stage_sweep()),
        "sdma_crossover_bytes_measured": next((r["msg_bytes"] for r in sdma_sweep if r["winner"] == "SDMA"), None),
        "nuna_matrix": run_nuna_matrix(),
        "dual_batch_overlap": run_dual_batch_comparison(),
        "sensitivity_sweep": run_sensitivity_sweep(),
        "astrasim3_crosscheck": run_astrasim3_crosscheck(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(render_markdown(report))
    print(json.dumps({
        "ok": True,
        "out_json": OUT_JSON,
        "out_md": OUT_MD,
        "verification": ver["summary"],
        "sensitivity_all_invariants_hold": report["sensitivity_sweep"]["all_invariants_hold"],
        "spearman_cpp_vs_analytic": report["astrasim3_crosscheck"]["spearman_cpp_vs_analytic_rank"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
