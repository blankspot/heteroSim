// hsim_core.h — Host CPU control plane: SPI dispatcher, wave scheduler, L1/LDS/SQC/sL1/OC pipelines, and lookahead driver.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>
#include "hsim_backend.h"
#include "hsim_model.h"

namespace hsim {

inline std::atomic<bool>& br_overflow_warned_flag() {
  static std::atomic<bool> f{false};
  return f;
}
inline std::atomic<bool>& atomic_if_warned_flag() {
  static std::atomic<bool> f{false};
  return f;
}
inline void reset_sim_warning_flags() {
  br_overflow_warned_flag().store(false, std::memory_order_relaxed);
  atomic_if_warned_flag().store(false, std::memory_order_relaxed);
}

enum class SchedPolicy { LRR, GTO };

struct WaveTemplate {
  std::vector<Inst> insts;
  std::vector<InstExt> exts;       // cold metadata indexed by Inst::ext_idx
  std::vector<uint8_t> addr_grps;  // 0..7 for VMEM ops, 255 otherwise
  std::unordered_map<uint32_t, std::vector<uint64_t>> addr_tables;  // PC -> dynamic VA list
};

struct WaveBinding {
  static constexpr int kMaxGrps = 8;
  uint64_t offs[kMaxGrps] = {0, 0, 0, 0, 0, 0, 0, 0};
  int16_t grp_peers[kMaxGrps] = {-1, -1, -1, -1, -1, -1, -1, -1};
  uint16_t grp_scale_x16[kMaxGrps] = {16, 16, 16, 16, 16, 16, 16, 16};
  uint64_t flag_off = 0;
  int16_t peer = -1;
  bool active = false;
};

struct Workgroup {
  std::vector<std::vector<Inst>> waves;
  std::vector<std::vector<InstExt>> wave_exts;                  // cold metadata per wave
  std::vector<std::shared_ptr<const WaveTemplate>> wave_tmpls;  // zero-copy shared WAVE_FROM templates
  std::vector<WaveBinding> wave_bindings;                       // per-wave offsets/peer for wave_tmpls
  std::vector<std::vector<uint64_t>> wave_addrs;  // Optional per-wave dynamic VA trace (rocprofv3)
  std::vector<std::unordered_map<uint32_t, std::vector<uint64_t>>> wave_addr_tables;  // PC -> dynamic VA list per wave
  int target_gpu = -1;
  int target_xcd = -1;
  int vgprs_per_wave = 0;
  int sgprs_per_wave = 0;
  int lds_bytes = 0;
  int granularity_coarse = 0;  // 1 = coarse-grained memory (system-scope atomics downgrade to device scope)
  double io_scale = 1.0;       // >=1.0: per-XCD representative CTA full-CTA IO scaling factor

  size_t num_waves() const { return !wave_tmpls.empty() ? wave_tmpls.size() : waves.size(); }
  bool empty_waves() const { return num_waves() == 0; }
  const std::vector<Inst>& wave_insts(size_t k) const {
    return (k < wave_tmpls.size() && wave_tmpls[k]) ? wave_tmpls[k]->insts : waves[k];
  }
  const std::vector<InstExt>* wave_ext(size_t k) const {
    if (k < wave_tmpls.size() && wave_tmpls[k]) return &wave_tmpls[k]->exts;
    return (k < wave_exts.size()) ? &wave_exts[k] : nullptr;
  }
  const std::vector<uint8_t>* wave_grps(size_t k) const {
    return (k < wave_tmpls.size() && wave_tmpls[k]) ? &wave_tmpls[k]->addr_grps : nullptr;
  }
  const std::unordered_map<uint32_t, std::vector<uint64_t>>* wave_addr_table(size_t k) const {
    if (k < wave_tmpls.size() && wave_tmpls[k] && !wave_tmpls[k]->addr_tables.empty())
      return &wave_tmpls[k]->addr_tables;
    return (k < wave_addr_tables.size() && !wave_addr_tables[k].empty()) ? &wave_addr_tables[k] : nullptr;
  }
  WaveBinding wave_binding(size_t k) const {
    return (k < wave_bindings.size()) ? wave_bindings[k] : WaveBinding{};
  }
};

struct Stats {
  uint64_t cycles = 0, windows = 0, batches = 0, reqs = 0, insts = 0;
  uint64_t l1_hit = 0, l1_merge = 0, l1_miss = 0, l1_bypass = 0;
  uint64_t l2_hit = 0, ic_hit = 0, hbm = 0, remote = 0;
  uint64_t l2_merge = 0, l2_wb = 0;
  uint64_t tlb_hit = 0, tlb_miss = 0;
  uint64_t utcl1_hit = 0, utcl1_miss = 0;
  uint64_t nt_reqs = 0, iod_local = 0, iod_remote = 0;
  uint64_t smem_conflict_cycles = 0;
  uint64_t valu_insts = 0, sfu_insts = 0, mfma_insts = 0;
  uint64_t salu_insts = 0, smem_insts = 0, lds_insts = 0, lds_atomic_insts = 0, vmem_insts = 0, atomic_insts = 0, barrier_insts = 0;
  uint64_t total_flops = 0;
  uint64_t mfma_busy_cycles = 0;
  uint64_t mfma_fp16_cyc = 0, mfma_bf16_cyc = 0, mfma_fp8_cyc = 0, mfma_fp4_cyc = 0;
  uint64_t stall_vmcnt = 0, stall_vscnt = 0, stall_lgkm = 0, stall_barrier = 0;
  uint64_t stall_dep = 0, stall_waw = 0, stall_pipe = 0, stall_mshr = 0, stall_vmemq = 0;
  uint64_t stall_rf_bank = 0, stall_oc_full = 0, stall_ifetch = 0;
  uint64_t stall_event = 0;      // waves blocked on an event-driven spin wait (signal / flag)
  uint64_t ev_waits = 0, ev_wakes = 0, ev_timeouts = 0, ev_polls = 0, signal_writes = 0;
  uint64_t deadlock_guard_wakes = 0;
  uint64_t sdma_ops = 0, sdma_bytes = 0, sdma_stall_cycles = 0;
  uint64_t sdma_src_read_lines = 0, sdma_src_read_reqs = 0;
  uint64_t dom_xgmi_reqs = 0, dom_rdma_reqs = 0, dom_host_reqs = 0;
  uint64_t dom_rdma_bytes = 0, dom_host_bytes = 0;
  uint64_t sdma_ctrl_cycles = 0, sdma_sched_cycles = 0, sdma_copy_cycles = 0, sdma_sync_cycles = 0;
  uint64_t sdma_bcst_ops = 0, sdma_atomic_ops = 0;
  uint64_t atomic_if_reqs = 0, atomic_downgraded = 0, atomic_unsupported = 0;
  uint64_t fence_insts = 0, fence_wb_lines = 0, stall_fence = 0;
  uint64_t tickets_claimed = 0, tiles_claimed = 0;
  uint64_t rf_bank_conflicts = 0, wb_bank_conflicts = 0, oc_dispatched = 0;
  uint64_t sqc_hit = 0, sqc_miss = 0, sqc_pf = 0, sl1_hit = 0, sl1_miss = 0, simt_div_branches = 0;
  uint64_t branches_taken = 0, branches_not_taken = 0, dyn_addr_replayed = 0;
  uint64_t dyn_addr_wraps = 0, dyn_addr_unique = 0;
  uint64_t gather_vmem_insts = 0, addrtable_hits = 0;
  uint64_t ctas_completed = 0;
  double dyn_time_ns = 0.0;
  std::vector<uint32_t> wave_finish;
  std::vector<uint32_t> gpu_finish;
  std::vector<Layer2Disclosure> layer2_disclosures;

  std::vector<std::string> diff(const Stats& o) const {
    std::vector<std::string> m;
    auto chk_u = [&](const char* name, uint64_t a, uint64_t b) {
      if (a != b) m.push_back(std::string(name) + ": " + std::to_string(a) + " != " + std::to_string(b));
    };
    chk_u("cycles", cycles, o.cycles);
    chk_u("windows", windows, o.windows);
    chk_u("batches", batches, o.batches);
    chk_u("reqs", reqs, o.reqs);
    chk_u("insts", insts, o.insts);
    chk_u("l1_hit", l1_hit, o.l1_hit);
    chk_u("l1_merge", l1_merge, o.l1_merge);
    chk_u("l1_miss", l1_miss, o.l1_miss);
    chk_u("l1_bypass", l1_bypass, o.l1_bypass);
    chk_u("l2_hit", l2_hit, o.l2_hit);
    chk_u("ic_hit", ic_hit, o.ic_hit);
    chk_u("hbm", hbm, o.hbm);
    chk_u("remote", remote, o.remote);
    chk_u("l2_merge", l2_merge, o.l2_merge);
    chk_u("l2_wb", l2_wb, o.l2_wb);
    chk_u("tlb_hit", tlb_hit, o.tlb_hit);
    chk_u("tlb_miss", tlb_miss, o.tlb_miss);
    chk_u("utcl1_hit", utcl1_hit, o.utcl1_hit);
    chk_u("utcl1_miss", utcl1_miss, o.utcl1_miss);
    chk_u("nt_reqs", nt_reqs, o.nt_reqs);
    chk_u("iod_local", iod_local, o.iod_local);
    chk_u("iod_remote", iod_remote, o.iod_remote);
    chk_u("smem_conflict_cycles", smem_conflict_cycles, o.smem_conflict_cycles);
    chk_u("valu_insts", valu_insts, o.valu_insts);
    chk_u("sfu_insts", sfu_insts, o.sfu_insts);
    chk_u("mfma_insts", mfma_insts, o.mfma_insts);
    chk_u("salu_insts", salu_insts, o.salu_insts);
    chk_u("smem_insts", smem_insts, o.smem_insts);
    chk_u("lds_insts", lds_insts, o.lds_insts);
    chk_u("lds_atomic_insts", lds_atomic_insts, o.lds_atomic_insts);
    chk_u("vmem_insts", vmem_insts, o.vmem_insts);
    chk_u("atomic_insts", atomic_insts, o.atomic_insts);
    chk_u("barrier_insts", barrier_insts, o.barrier_insts);
    chk_u("total_flops", total_flops, o.total_flops);
    chk_u("mfma_busy_cycles", mfma_busy_cycles, o.mfma_busy_cycles);
    chk_u("mfma_fp16_cyc", mfma_fp16_cyc, o.mfma_fp16_cyc);
    chk_u("mfma_bf16_cyc", mfma_bf16_cyc, o.mfma_bf16_cyc);
    chk_u("mfma_fp8_cyc", mfma_fp8_cyc, o.mfma_fp8_cyc);
    chk_u("mfma_fp4_cyc", mfma_fp4_cyc, o.mfma_fp4_cyc);
    chk_u("stall_vmcnt", stall_vmcnt, o.stall_vmcnt);
    chk_u("stall_vscnt", stall_vscnt, o.stall_vscnt);
    chk_u("stall_lgkm", stall_lgkm, o.stall_lgkm);
    chk_u("stall_barrier", stall_barrier, o.stall_barrier);
    chk_u("stall_dep", stall_dep, o.stall_dep);
    chk_u("stall_waw", stall_waw, o.stall_waw);
    chk_u("stall_pipe", stall_pipe, o.stall_pipe);
    chk_u("stall_mshr", stall_mshr, o.stall_mshr);
    chk_u("stall_vmemq", stall_vmemq, o.stall_vmemq);
    chk_u("stall_rf_bank", stall_rf_bank, o.stall_rf_bank);
    chk_u("stall_oc_full", stall_oc_full, o.stall_oc_full);
    chk_u("stall_ifetch", stall_ifetch, o.stall_ifetch);
    chk_u("rf_bank_conflicts", rf_bank_conflicts, o.rf_bank_conflicts);
    chk_u("wb_bank_conflicts", wb_bank_conflicts, o.wb_bank_conflicts);
    chk_u("oc_dispatched", oc_dispatched, o.oc_dispatched);
    chk_u("sqc_hit", sqc_hit, o.sqc_hit);
    chk_u("sqc_miss", sqc_miss, o.sqc_miss);
    chk_u("sqc_pf", sqc_pf, o.sqc_pf);
    chk_u("sl1_hit", sl1_hit, o.sl1_hit);
    chk_u("sl1_miss", sl1_miss, o.sl1_miss);
    chk_u("simt_div_branches", simt_div_branches, o.simt_div_branches);
    chk_u("branches_taken", branches_taken, o.branches_taken);
    chk_u("branches_not_taken", branches_not_taken, o.branches_not_taken);
    chk_u("dyn_addr_replayed", dyn_addr_replayed, o.dyn_addr_replayed);
    chk_u("dyn_addr_wraps", dyn_addr_wraps, o.dyn_addr_wraps);
    chk_u("dyn_addr_unique", dyn_addr_unique, o.dyn_addr_unique);
    chk_u("gather_vmem_insts", gather_vmem_insts, o.gather_vmem_insts);
    chk_u("addrtable_hits", addrtable_hits, o.addrtable_hits);
    chk_u("ctas_completed", ctas_completed, o.ctas_completed);
    chk_u("fence_insts", fence_insts, o.fence_insts);
    chk_u("fence_wb_lines", fence_wb_lines, o.fence_wb_lines);
    chk_u("sdma_src_read_lines", sdma_src_read_lines, o.sdma_src_read_lines);
    chk_u("dom_xgmi_reqs", dom_xgmi_reqs, o.dom_xgmi_reqs);
    chk_u("dom_rdma_reqs", dom_rdma_reqs, o.dom_rdma_reqs);
    chk_u("dom_host_reqs", dom_host_reqs, o.dom_host_reqs);
    chk_u("stall_fence", stall_fence, o.stall_fence);
    chk_u("tickets_claimed", tickets_claimed, o.tickets_claimed);
    chk_u("tiles_claimed", tiles_claimed, o.tiles_claimed);
    const double dtol = 1e-6 * std::max(1.0, std::max(std::fabs(dyn_time_ns), std::fabs(o.dyn_time_ns)));
    if (std::fabs(dyn_time_ns - o.dyn_time_ns) > dtol)
      m.push_back("dyn_time_ns: " + std::to_string(dyn_time_ns) + " != " + std::to_string(o.dyn_time_ns));
    if (wave_finish != o.wave_finish)
      m.push_back("wave_finish mismatch (size " + std::to_string(wave_finish.size()) + " vs " + std::to_string(o.wave_finish.size()) + ")");
    if (gpu_finish != o.gpu_finish)
      m.push_back("gpu_finish mismatch (size " + std::to_string(gpu_finish.size()) + " vs " + std::to_string(o.gpu_finish.size()) + ")");
    return m;
  }

  bool same(const Stats& o) const { return diff(o).empty(); }
};

struct KernelDispatch {
  std::string name;
  std::string role = "compute";          // "compute" | "comm"
  std::string co_source;                 // real .co basename or "fallback"
  std::string binding_mode = "real_co";  // "real_co_compute" | "real_co_static_peer" | "real_co_rocprofv3" | "synthetic_fallback"
  int launch_cyc = -1;                   // <0 => inherit Config::launch_cyc
  uint32_t start_delay_cyc = 0;          // optional initial launch offset (kernel 0)
  std::vector<uint32_t> arrival_offset_cyc_by_gpu;  // optional per-GPU arrival offset (cycles)
  bool flush_l1 = true;                  // real ROCm CP/ACE invalidates per-CU vL1 on kernel switch
  bool flush_l2 = false;                 // preserve L2/MALL/TLB/HBM across kernels by default
  std::string stream = "default";        // logical stream name for multi-stream concurrency
  std::vector<std::string> wait_events;  // events that must be recorded before this kernel launches
  std::vector<std::string> record_events;// events recorded when this kernel completes
  std::vector<Workgroup> grid;
};

struct KernelGpuRecord {
  int kernel_idx = 0;
  int gpu_id = 0;
  std::string stream = "default";
  uint32_t start_cycle = 0;
  uint32_t end_cycle = 0;
  uint32_t launch_overhead_cycles = 0;
  uint32_t arrival_offset_cycles = 0;
  uint64_t insts = 0;
  uint64_t mfma_busy_cycles = 0;
  uint64_t stall_event = 0;
  uint64_t stall_event_wall = 0;
  uint32_t ev_wait_start_cycle = 0, ev_wait_end_cycle = 0;
  uint64_t stall_fence = 0;
  uint64_t stall_vmcnt = 0;
  uint64_t l1_hit = 0, l1_miss = 0;
  uint64_t l2_hit = 0, ic_hit = 0, hbm = 0, remote = 0;
  uint64_t ctas_completed = 0;
  uint64_t tx_bytes = 0, queue_cycles = 0;
  uint32_t first_io_cycle = 0, last_io_cycle = 0;
};

struct LockstepResult {
  Stats total;
  std::vector<KernelGpuRecord> records;
  std::vector<std::string> kernel_names;
  std::vector<std::string> kernel_roles;
  std::vector<std::string> kernel_co_sources;
  std::vector<std::string> kernel_binding_modes;
  std::vector<std::string> kernel_streams;
  uint64_t concurrent_overlap_cycles = 0;
  uint64_t cross_kernel_l2_hits = 0;
  uint64_t cross_kernel_ic_hits = 0;
  std::vector<WakeFlow> wake_flows;
  std::vector<PhaseSpan> phases;
};

struct GpuStatsSummary {
  int gpu_id = 0;
  uint32_t finish_cycle = 0;
  uint64_t insts = 0;
  uint64_t mfma_busy_cycles = 0;
  uint64_t stall_vmcnt = 0;
  uint64_t stall_vscnt = 0;
  uint64_t stall_lgkm = 0;
  uint64_t stall_barrier = 0;
  uint64_t stall_pipe = 0;
  uint64_t stall_event = 0;
  uint64_t stall_fence = 0;
  uint64_t ev_waits = 0;
  uint64_t l1_hit = 0, l1_miss = 0;
  uint64_t l2_hit = 0, ic_hit = 0, hbm = 0, remote = 0;
  uint64_t ctas_completed = 0;
};

struct TimelineSnapshot {
  std::vector<GpuStatsSummary> per_gpu;
  std::vector<PhaseSpan> phases;
  std::vector<WakeFlow> wake_flows;
};


// First-principles precision-aware CMOS TDP power-envelope DVFS clock model (no per-kernel fitting).
// Mantissa multiplier switching power scales physically with bit-width:
//   FP16 (11x11 array: 1.18x) > BF16 (8x8 array: 1.00x) > FP8 (4x4 array: 0.88x) > FP4 (2x2 array: 0.80x).
inline double dvfs_window_freq_ghz(const Config& c, uint64_t d_cyc,
                                     uint64_t d_fp16, uint64_t d_bf16, uint64_t d_fp8, uint64_t d_fp4,
                                     uint64_t d_mfma_busy, uint64_t d_valu, uint64_t d_hbm, uint64_t d_insts) {
  const PowerCal& p = c.cal.pwr;
  if (!p.enabled || c.tdp_watts <= 0.0 || d_cyc == 0) return c.freq_ghz;
  const double simds = (double)c.n_cu() * (double)(c.isa ? c.simd_per_cu : 1);
  const double denom = (double)d_cyc * simds;
  const double u_fp16 = std::min(1.0, (double)d_fp16 / denom);
  const double u_bf16 = std::min(1.0, (double)d_bf16 / denom);
  const double u_fp8  = std::min(1.0, (double)d_fp8  / denom);
  const double u_fp4  = std::min(1.0, (double)d_fp4  / denom);
  const uint64_t known_mfma = d_fp16 + d_bf16 + d_fp8 + d_fp4;
  const double u_other = (d_mfma_busy > known_mfma)
                         ? std::min(1.0, (double)(d_mfma_busy - known_mfma) / denom) : 0.0;
  const double u_mfma_w = p.w_fp16 * u_fp16 + p.w_bf16 * u_bf16 + p.w_fp8 * u_fp8 + p.w_fp4 * u_fp4 + 1.00 * u_other;
  const double u_valu = std::min(1.0, (double)(d_valu * 4ull) / denom);
  const double t_boost_s = (double)d_cyc / (c.freq_ghz * 1e9);
  const double hbm_gbs_boost = ((double)d_hbm * c.line_bytes / 1e9) / (t_boost_s > 0.0 ? t_boost_s : 1e-12);
  const double eff_burst = (c.hbm_burst_exact > 0.0) ? c.hbm_burst_exact : (double)std::max(1, c.hbm_burst);
  const double peak_hbm = ((double)c.hbm_channels * (double)c.line_bytes * c.freq_ghz) / eff_burst;
  const double u_hbm = std::min(1.0, hbm_gbs_boost / (peak_hbm * (double)c.sim_gpus()));
  const double u_cu = std::max(p.u_cu_floor, std::min(1.0, (double)d_insts / ((double)d_cyc * (double)c.n_cu() * p.u_cu_ipc_ref)));
  const double cu_scale = (double)c.cus_per_gpu() / p.ref_cus;
  const double f_scale = (c.freq_ghz / p.ref_freq_ghz) * (c.freq_ghz / p.ref_freq_ghz);
  const double p_static = (c.cdna_gen >= 4) ? p.p_static_c4 : p.p_static_c3;
  const double p_dyn_boost = (p.p_cu * u_cu + p.p_mfma * u_mfma_w + p.p_valu * u_valu) * cu_scale * f_scale
                           + p.p_hbm * u_hbm;
  const double avail = std::max(50.0, c.tdp_watts - p_static);
  if (p_dyn_boost <= avail) return c.freq_ghz;
  return c.freq_ghz * std::pow(avail / p_dyn_boost, p.dvfs_exp);
}

inline double effective_freq_ghz(const Config& c, const Stats& s) {
  if (!c.cal.pwr.enabled || c.tdp_watts <= 0.0 || s.cycles == 0) return c.freq_ghz;
  if (s.dyn_time_ns > 0.0) return (double)s.cycles / s.dyn_time_ns;
  return dvfs_window_freq_ghz(c, s.cycles, s.mfma_fp16_cyc, s.mfma_bf16_cyc, s.mfma_fp8_cyc,
                              s.mfma_fp4_cyc, s.mfma_busy_cycles, s.valu_insts, s.hbm, s.insts);
}

inline double estimated_power_watts(const Config& c, const Stats& s) {
  const PowerCal& p = c.cal.pwr;
  if (!p.enabled || c.tdp_watts <= 0.0 || s.cycles == 0) return 0.0;
  const uint64_t launch_add = (c.launch_cyc > 0 && s.ctas_completed > 0) ? (uint64_t)c.launch_cyc : 0ull;
  const uint64_t d_cyc = (s.cycles > launch_add) ? (s.cycles - launch_add) : s.cycles;
  if (d_cyc == 0) return 0.0;
  const double simds = (double)c.n_cu() * (double)(c.isa ? c.simd_per_cu : 1);
  const double denom = (double)d_cyc * simds;
  const double u_fp16 = std::min(1.0, (double)s.mfma_fp16_cyc / denom);
  const double u_bf16 = std::min(1.0, (double)s.mfma_bf16_cyc / denom);
  const double u_fp8  = std::min(1.0, (double)s.mfma_fp8_cyc  / denom);
  const double u_fp4  = std::min(1.0, (double)s.mfma_fp4_cyc  / denom);
  const uint64_t known_mfma = s.mfma_fp16_cyc + s.mfma_bf16_cyc + s.mfma_fp8_cyc + s.mfma_fp4_cyc;
  const double u_other = (s.mfma_busy_cycles > known_mfma)
                           ? std::min(1.0, (double)(s.mfma_busy_cycles - known_mfma) / denom)
                           : 0.0;
  const double u_mfma_w = p.w_fp16 * u_fp16 + p.w_bf16 * u_bf16 + p.w_fp8 * u_fp8 + p.w_fp4 * u_fp4 + 1.00 * u_other;
  const double u_valu = std::min(1.0, (double)(s.valu_insts * 4ull) / denom);
  const double t_boost_s = (double)d_cyc / (c.freq_ghz * 1e9);
  const double hbm_gbs_boost = ((double)s.hbm * c.line_bytes / 1e9) / (t_boost_s > 0.0 ? t_boost_s : 1e-12);
  const double eff_burst = (c.hbm_burst_exact > 0.0) ? c.hbm_burst_exact : (double)std::max(1, c.hbm_burst);
  const double peak_hbm = ((double)c.hbm_channels * (double)c.line_bytes * c.freq_ghz) / eff_burst;
  const double u_hbm = std::min(1.0, hbm_gbs_boost / (peak_hbm * (double)c.sim_gpus()));
  const double u_cu = std::max(p.u_cu_floor, std::min(1.0, (double)s.insts / ((double)d_cyc * (double)c.n_cu() * p.u_cu_ipc_ref)));
  const double cu_scale = (double)c.cus_per_gpu() / p.ref_cus;
  const double f_scale = (c.freq_ghz / p.ref_freq_ghz) * (c.freq_ghz / p.ref_freq_ghz);
  const double p_static = (c.cdna_gen >= 4) ? p.p_static_c4 : p.p_static_c3;
  const double p_dyn_boost = (p.p_cu * u_cu + p.p_mfma * u_mfma_w + p.p_valu * u_valu) * cu_scale * f_scale + p.p_hbm * u_hbm;
  return std::min(c.tdp_watts, p_static + p_dyn_boost);
}


class Sim {
 public:
  Sim(const Config& c, IMemBackend* mem, SchedPolicy pol = SchedPolicy::GTO)
      : c_(c), mem_(mem), pol_(pol) {}
  // Share the kernel cycle clock with the memory/fabric data-plane backend.
  void set_shared_clock(SharedCycleClock* clk) { clock_ = clk; }
  // P3-A: external (cross-GPU / cross-kernel) signal injection (`--signal-events <json>`).
  void add_external_signal(uint32_t t, uint64_t addr, uint8_t mode, uint64_t val) {
    schedule_signal(t, addr, mode, val);
  }
  struct TilePlan { uint32_t expected_sends = 0; uint32_t dst_gpu = 0; uint64_t weight_off = 0; };
  void set_routing_plan(const std::vector<TilePlan>& plan) { routing_plan_ = plan; }
  const TimelineSnapshot& timeline_snapshot() const { return timeline_snap_; }

  // Layer 2 safety predicate (single source of truth for M1 and M2 hard-disable).
  static std::string detect_inst_comm_sync(const Inst& in, const Config& c, bool check_remote_addr) {
    switch (in.op) {
      case OP_ATOMIC:       return "op_atomic";
      case OP_SDMA:         return "op_sdma";
      case OP_SDMA_BCST:    return "op_sdma_bcst";
      case OP_SDMA_ATOMIC:  return "op_sdma_atomic";
      case OP_SDMA_QUIET:   return "op_sdma_quiet";
      case OP_CLAIM_TICKET: return "op_claim_ticket";
      case OP_CLAIM_TILE:   return "op_claim_tile";
      case OP_CBRANCH:
        if (branch_mode(in.aux) == BR_EVENT) return "cbr_event";
        break;
      default:
        break;
    }
    const MemDomain dom = in.domain();
    if (dom == DOM_XGMI)  return "dom_xgmi";
    if (dom == DOM_RDMA)  return "dom_rdma";
    if (check_remote_addr && c.num_gpu > 1 && dom != DOM_LOCAL &&
        (in.op == OP_LD || in.op == OP_ST || in.op == OP_CP_ASYNC)) {
      if (home_gpu(c, in.addr) != 0) return "remote_peer_addr";
    }
    return {};
  }

  static std::string detect_comm_sync_reason(const std::vector<std::vector<Inst>>* flat,
                                             const std::vector<Workgroup>* grid,
                                             const Config& c,
                                             bool is_multi_stream = false) {
    if (c.sim_gpus() > 1) return "multi_gpu";
    if (is_multi_stream) return "multi_stream";
    if (flat) {
      for (const auto& tr : *flat) {
        for (const auto& in : tr) {
          std::string r = detect_inst_comm_sync(in, c, true);
          if (!r.empty()) return r;
        }
      }
    }
    if (grid) {
      for (const auto& wg : *grid) {
        if (wg.target_gpu > 0) return "multi_gpu_target";
        const size_t nw_g = wg.num_waves();
        for (size_t wi = 0; wi < nw_g; ++wi) {
          const WaveBinding wb = wg.wave_binding(wi);
          if (c.num_gpu > 1) {
            if (wb.peer > 0) return "remote_peer_binding";
            for (int g = 0; g < WaveBinding::kMaxGrps; ++g) {
              if (wb.grp_peers[g] > 0) return "remote_peer_binding";
            }
          }
          const auto& tr = wg.wave_insts(wi);
          for (const auto& in : tr) {
            std::string r = detect_inst_comm_sync(in, c, true);
            if (!r.empty()) return r;
          }
        }
      }
    }
    return {};
  }

  static bool detect_static_atomic_or_event_insts(const std::vector<Inst>& tr) {
    for (const auto& in : tr) {
      if (in.op == OP_ATOMIC || in.op == OP_SDMA_ATOMIC ||
          in.op == OP_CLAIM_TICKET || in.op == OP_CLAIM_TILE) return true;
      if (in.op == OP_CBRANCH && branch_mode(in.aux) == BR_EVENT) return true;
    }
    return false;
  }

  void load(const std::vector<std::vector<Inst>>& traces, int wg_size = 0) {
    grid_mode_ = false;
    nw_ = c_.n_waves();
    if ((int)traces.size() < nw_) { std::fprintf(stderr, "need %d traces\n", nw_); std::exit(1); }
    for (int i = 0; i < nw_; ++i) {
      if (traces[i].empty() || traces[i].back().op != OP_EXIT) {
        std::fprintf(stderr, "ERROR: trace[%d] does not end with OP_EXIT (would deadlock)\n", i);
        std::exit(1);
      }
    }
    init_hw_state();
    wg_size_ = (wg_size > 0 && wg_size <= c_.waves_per_cu) ? wg_size : c_.waves_per_cu;
    const int wgs_per_cu = (c_.waves_per_cu + wg_size_ - 1) / wg_size_;
    wgs_.assign((size_t)c_.n_cu() * wgs_per_cu, WgState{});
    for (int cu = 0; cu < c_.n_cu(); ++cu) {
      cu_alive_[cu] = c_.waves_per_cu;
      for (int g = 0; g < wgs_per_cu; ++g) {
        int b = g * wg_size_;
        int e = std::min(b + wg_size_, c_.waves_per_cu);
        WgState& wg = wgs_[(size_t)cu * wgs_per_cu + g];
        wg.size = e - b; wg.alive = e - b; wg.arrived = 0;
        wg.base_w = cu * c_.waves_per_cu + b;
      }
    }
    for (int i = 0; i < nw_; ++i) {
      int cu = i / c_.waves_per_cu;
      int lw = i % c_.waves_per_cu;
      const int wg_id = cu * wgs_per_cu + (lw / wg_size_);
      waves_[i].reset(&traces[i], wg_id, (uint32_t)i, nullptr, nullptr, WaveBinding{}, nullptr, nullptr,
                      (uint32_t)wg_id, 16u);
    }
  }

  void load_grid(const std::vector<Workgroup>& grid) {
    grid_mode_ = true;
    nw_ = c_.n_waves();
    for (size_t gi = 0; gi < grid.size(); ++gi) {
      const size_t nw_g = grid[gi].num_waves();
      for (size_t wi = 0; wi < nw_g; ++wi) {
        const auto& tr = grid[gi].wave_insts(wi);
        if (tr.empty() || tr.back().op != OP_EXIT) {
          std::fprintf(stderr, "ERROR: grid[%zu].wave[%zu] does not end with OP_EXIT (would deadlock)\n", gi, wi);
          std::exit(1);
        }
      }
    }
    init_hw_state();
    for (const auto& wg : grid) {
      if (wg.granularity_coarse) { coarse_granularity_ = true; break; }
    }
    int max_wg_waves = 0;
    for (size_t gi = 0; gi < grid.size(); ++gi) {
      if (grid[gi].empty_waves()) {
        std::fprintf(stderr, "ERROR: grid[%zu] has 0 waves\n", gi);
        std::exit(1);
      }
      if ((int)grid[gi].num_waves() > max_wg_waves) max_wg_waves = (int)grid[gi].num_waves();
    }
    wg_size_ = (max_wg_waves > 0) ? max_wg_waves : c_.waves_per_cu;
    if (wg_size_ > c_.waves_per_cu) {
      std::fprintf(stderr, "workgroup waves (%d) > waves_per_cu (%d)\n", wg_size_, c_.waves_per_cu);
      std::exit(1);
    }
    int wgs_per_cu = c_.waves_per_cu / wg_size_;
    if (c_.occ_en && !grid.empty()) {
      // CDNA3/4 hardware occupancy limits:
      //   - CDNA3 (gfx942): 4-VGPR alloc granule; CDNA4 (gfx950, ISA §3.6.4): 8-VGPR alloc granule
      //   - SGPR: 16-SGPR alloc granule, ~800 SGPRs/SIMD (MI355X occupancy math)
      //   - LDS: 256B alloc granule, max 16 WGs/CU
      int max_vgpr = 0, max_sgpr = 0, max_lds = 0;
      for (const auto& wg : grid) {
        if (wg.vgprs_per_wave > max_vgpr) max_vgpr = wg.vgprs_per_wave;
        if (wg.sgprs_per_wave > max_sgpr) max_sgpr = wg.sgprs_per_wave;
        if (wg.lds_bytes > max_lds) max_lds = wg.lds_bytes;
      }
      if (max_vgpr > c_.vgprs_per_simd) {
        std::fprintf(stderr, "WARN: workgroup vgprs_per_wave (%d) exceeds hardware vgprs_per_simd (%d); clamping occupancy to 1\n",
                     max_vgpr, c_.vgprs_per_simd);
      }
      if (max_lds > c_.lds_size_bytes) {
        std::fprintf(stderr, "WARN: workgroup lds_bytes (%d) exceeds hardware lds_size_bytes (%d); clamping occupancy to 1 WG/CU\n",
                     max_lds, c_.lds_size_bytes);
      }
      int max_w_simd = c_.waves_per_cu / std::max(1, c_.simd_per_cu);
      if (max_vgpr > 0) {
        const int v_gran = (c_.cdna_gen >= 4) ? 8 : 4;
        const int v_alloc = ((max_vgpr + v_gran - 1) / v_gran) * v_gran;
        max_w_simd = std::min(max_w_simd, c_.vgprs_per_simd / v_alloc);
      }
      if (max_sgpr > 0 && c_.sgprs_per_simd > 0) {
        const int s_alloc = ((max_sgpr + 15) / 16) * 16;
        max_w_simd = std::min(max_w_simd, c_.sgprs_per_simd / s_alloc);
      }
      if (max_vgpr > 0 || max_sgpr > 0) {
        const int max_w = c_.simd_per_cu * std::max(1, max_w_simd);
        wgs_per_cu = std::min(wgs_per_cu, std::max(1, max_w / wg_size_));
      }
      if (max_lds > 0) {
        const int lds_alloc = ((max_lds + 255) / 256) * 256;
        const int max_wg = c_.lds_size_bytes / lds_alloc;
        wgs_per_cu = std::min(wgs_per_cu, std::max(1, max_wg));
      }
      bool uses_barrier = false;
      for (const auto& wg : grid) {
        for (size_t wi = 0; wi < wg.num_waves(); ++wi) {
          for (const auto& ins : wg.wave_insts(wi)) {
            if (ins.op == OP_BARRIER) { uses_barrier = true; break; }
          }
          if (uses_barrier) break;
        }
        if (uses_barrier) break;
      }
      int wg_cap = 16;
      if (uses_barrier && c_.barrier_slots_per_cu > 0)
        wg_cap = std::min(wg_cap, c_.barrier_slots_per_cu);
      wgs_per_cu = std::max(1, std::min(wgs_per_cu, wg_cap));
    }
    wgs_per_cu_ = wgs_per_cu;
    wgs_.assign((size_t)c_.n_cu() * wgs_per_cu_, WgState{});
    grid_storage_ = grid;

    const int nx = c_.n_xcd();
    xcd_queues_.assign(nx, std::vector<int>());
    grid_local_cta_ids_.assign(grid_storage_.size(), 0u);
    int rr = 0;
    std::vector<int> gpu_rr(c_.sim_gpus(), 0);
    std::vector<uint32_t> gpu_local_cta(c_.sim_gpus(), 0u);
    for (int i = 0; i < (int)grid_storage_.size(); ++i) {
      const Workgroup& wg = grid_storage_[i];
      int x = 0;
      if (wg.target_gpu >= 0) {
        int g = wg.target_gpu % c_.sim_gpus();
        grid_local_cta_ids_[(size_t)i] = gpu_local_cta[(size_t)g]++;
        int lx = (wg.target_xcd >= 0) ? (wg.target_xcd % c_.xcd_per_gpu)
                                      : (gpu_rr[g]++ % c_.xcd_per_gpu);
        x = g * c_.xcd_per_gpu + lx;
      } else {
        grid_local_cta_ids_[(size_t)i] = (uint32_t)i;
        x = rr++ % nx;
      }
      xcd_queues_[x].push_back(i);
    }

    for (int i = 0; i < nw_; ++i) waves_[i].done = true;
    for (int cu = 0; cu < c_.n_cu(); ++cu) {
      cu_alive_[cu] = 0;
      for (int g = 0; g < wgs_per_cu; ++g) {
        WgState& wg = wgs_[(size_t)cu * wgs_per_cu + g];
        wg.size = 0; wg.alive = 0; wg.arrived = 0;
        wg.base_w = cu * c_.waves_per_cu + g * wg_size_;
      }
    }
  }

  Stats run() {
    const uint32_t W = (uint32_t)c_.eff_window();
    const int nx = c_.n_xcd();
    ctx_.assign(nx, XCtx());
    for (int x = 0; x < nx; ++x) {
      if (c_.tlb_en)
        ctx_[x].tlb.assign((size_t)c_.tlb_sets * c_.tlb_ways, CacheLine{NO_TAG, 0, 0});
    }
    if (grid_mode_) {
      for (int x = 0; x < nx; ++x) {
        ctx_[x].cta_queue = xcd_queues_[x];
        ctx_[x].cta_next = 0;
        ctx_[x].alive = 0;
        dispatch_xcd_ctas(x, 0);
      }
    } else {
      for (auto& x : ctx_) x.alive = c_.cu_per_xcd * c_.waves_per_cu;
    }

    Stats tot;
    std::vector<MemReq> nr;
    std::vector<Done> done;
    uint32_t cycle = 0;
    if (clock_) clock_->cycle = 0;
    inflight_cnt_ = 0;
    // Window-invariant DVFS evaluation computed after all windows & drain complete

    auto count_alive = [&]() {
      int a = 0;
      for (int x = 0; x < nx; ++x) {
        a += ctx_[x].alive;
        if (grid_mode_ && ctx_[x].cta_next < ctx_[x].cta_queue.size()) a += 1;
      }
      return a;
    };

    int alive = count_alive();
    const bool prof_en = (std::getenv("HSIM_PROFILE") != nullptr && std::getenv("HSIM_PROFILE")[0] == '1');
    double t_ctrl_ms = 0.0, t_sort_ms = 0.0, t_adv_ms = 0.0, t_done_ms = 0.0;
    size_t peak_pool = 0;
    using ProfClk = std::chrono::steady_clock;
    auto ms_since = [](ProfClk::time_point a) {
      return std::chrono::duration<double, std::milli>(ProfClk::now() - a).count();
    };

    // ---- Layer 2 opt-in controllers (M1: steady-state early stop, M4: fast-window)
    std::string m1_skip_reason;
    bool m1_active = false;
    bool m1_cta_mode = false;
    bool m1_early_stopped = false;
    uint32_t m1_warmup = 0, m1_win_units = 0;
    uint64_t m1_total_units = 0, m1_sampled_units = 0, m1_extrap_cyc = 0, m1_saved_cyc = 0;
    uint32_t m1_stop_base_t = 0;
    double m1_best_cv = 1.0, m1_stop_cv = 0.0;
    double m1_steady_scale = 0.0;
    m1_dom_loop_pc_ = INF32;
    m1_dom_loop_trip_ = 0;
    m4_atomic_seen_ = false;

    if (c_.steady_early_stop) {
      m1_skip_reason = detect_comm_sync_reason_internal(false);
      if (m1_skip_reason.empty()) {
        if (!events_.empty()) {
          m1_skip_reason = "external_events";
        }
      }
      if (m1_skip_reason.empty()) {
        bool all_ctas_resident = true;
        uint64_t total_ctas = 0, resident_ctas = 0;
        if (grid_mode_) {
          for (int x = 0; x < nx; ++x) {
            total_ctas += ctx_[x].cta_queue.size();
            resident_ctas += ctx_[x].cta_next;
            if (ctx_[x].cta_next < ctx_[x].cta_queue.size()) all_ctas_resident = false;
          }
        }
        if (all_ctas_resident) {
          uint32_t dpc = INF32, dtrip = 0;
          if (detect_dominant_loop(dpc, dtrip) && dtrip >= 32u) {
            m1_dom_loop_pc_ = dpc;
            m1_dom_loop_trip_ = dtrip;
            m1_active = true;
            m1_cta_mode = false;
            m1_total_units = dtrip;
            m1_warmup = std::max<uint32_t>(8u, std::min<uint32_t>(32u, dtrip / 16u));
            m1_win_units = std::max<uint32_t>(4u, std::min<uint32_t>(32u, dtrip / 20u));
          } else if (dtrip > 0u) {
            m1_skip_reason = "short_loop";
          } else {
            m1_skip_reason = "no_dominant_loop";
          }
        } else if (total_ctas >= std::max<uint64_t>(12ull, resident_ctas * 4ull)) {
          m1_active = true;
          m1_cta_mode = true;
          m1_total_units = total_ctas;
          const uint32_t res_u = (uint32_t)std::max<uint64_t>(1ull, resident_ctas);
          m1_warmup = res_u * 2u;
          m1_win_units = res_u;
        } else {
          m1_skip_reason = "insufficient_ctas";
        }
      }
    }

    struct M1Snap {
      uint64_t units = 0;
      uint32_t t = 0;      // exact progress timestamp (BR_LOOP completion cycle)
      uint32_t win_t = 0;  // actual simulation clock matching insts/stalls/mem counters
      uint64_t insts = 0, stalls = 0, mem = 0;
      uint64_t l1_hit = 0, l1_merge = 0, l1_miss = 0, l1_bypass = 0;
      uint64_t l2_hit = 0, l2_merge = 0, l2_wb = 0, ic_hit = 0, hbm = 0;
      uint64_t valu = 0, sfu = 0, mfma = 0, salu = 0, smem = 0, lds = 0, vmem = 0, bar = 0;
      uint64_t flops = 0, mfma_busy = 0, br_taken = 0, reqs = 0, batches = 0, windows = 0;
    };
    struct M1WinSample {
      double ipc = 0.0, stall_frac = 0.0, mem_rate = 0.0, cyc_per_unit = 0.0;
      uint64_t d_units = 0, d_cyc = 0;
    };
    auto m1_take_snap = [&](uint64_t units, uint32_t ut, uint32_t wt) -> M1Snap {
      M1Snap sn;
      sn.units = units;
      sn.t = ut;
      sn.win_t = wt;
      for (int x = 0; x < nx; ++x) {
        const Stats& xs = ctx_[x].S;
        sn.insts += xs.insts;
        sn.stalls += xs.stall_vmcnt + xs.stall_vscnt + xs.stall_lgkm + xs.stall_barrier +
                     xs.stall_dep + xs.stall_waw + xs.stall_pipe + xs.stall_mshr +
                     xs.stall_vmemq + xs.stall_rf_bank + xs.stall_oc_full + xs.stall_ifetch;
        sn.l1_hit += xs.l1_hit; sn.l1_merge += xs.l1_merge;
        sn.l1_miss += xs.l1_miss; sn.l1_bypass += xs.l1_bypass;
        sn.valu += xs.valu_insts; sn.sfu += xs.sfu_insts; sn.mfma += xs.mfma_insts;
        sn.salu += xs.salu_insts; sn.smem += xs.smem_insts; sn.lds += xs.lds_insts;
        sn.vmem += xs.vmem_insts; sn.bar += xs.barrier_insts;
        sn.flops += xs.total_flops; sn.mfma_busy += xs.mfma_busy_cycles;
        sn.br_taken += xs.branches_taken;
      }
      sn.mem = tot.reqs;
      sn.l2_hit = tot.l2_hit; sn.l2_merge = tot.l2_merge; sn.l2_wb = tot.l2_wb;
      sn.ic_hit = tot.ic_hit; sn.hbm = tot.hbm;
      sn.reqs = tot.reqs; sn.batches = tot.batches; sn.windows = tot.windows;
      return sn;
    };
    auto m1_cv = [](const std::vector<double>& v) -> double {
      if (v.size() < 2) return 1.0;
      double sum = 0.0;
      for (double x : v) sum += x;
      const double mean = sum / (double)v.size();
      if (std::fabs(mean) <= 1e-12) return 0.0;
      double var = 0.0;
      for (double x : v) { const double d = x - mean; var += d * d; }
      return std::sqrt(var / (double)v.size()) / std::fabs(mean);
    };
    bool m1_have_anchor = false;
    M1Snap m1_anchor{};
    std::vector<M1WinSample> m1_wins;
    M1Snap m1_steady_start{};
    bool m1_have_steady_start = false;
    constexpr size_t kM1ReqWins = 3;

    const bool m4_requested = (c_.fast_window_mult > 1.0);
    const double m4_mult = std::min(2.0, std::max(1.0, c_.fast_window_mult));
    const bool m4_static_block = m4_requested && (!events_.empty() || detect_static_atomic_or_event_internal());
    uint64_t m4_fast_windows = 0, m4_exact_windows = 0, m4_fallback_1x_events = 0;

    while (alive > 0) {
      // P2/P3-A: apply signal writes and explicit agent/system fences deferred from the previous
      // parallel window, then fire due signal events and resume blocked waves.
      drain_sig_writes();
      drain_fence_reqs(tot);
      refresh_waiters();
      process_events(cycle);
      if (force_wake_deadlock(cycle)) {
        std::fprintf(stderr, "WARN: all alive waves blocked on event waits with no pending signal; forced wake\n");
      }
      // Idle-spin fast-forward: if every alive wave is parked in an event wait (blocking, polled,
      // or timed) and no memory requests are in flight, jump straight to the exact next event/poll/deadline.
      if (inflight_cnt_ == 0 && has_pending_events()) {
        const int ev_w = count_event_waiters();
        if (ev_w > 0 && ev_w == alive) {
          const uint32_t nh = next_event_horizon(cycle);
          if (nh != INF32 && nh > cycle) {
            cycle = nh;
            if (clock_) clock_->advance_to(cycle);
            process_events(cycle);
          }
        }
      }
      uint32_t step = W;
      if (m4_requested) {
        const bool m4_dyn_block = has_pending_events() || !waiters_.empty() || m4_has_atomics();
        if (!m4_static_block && !m4_dyn_block) {
          step = (uint32_t)std::max(1.0, std::round((double)W * m4_mult));
          ++m4_fast_windows;
        } else {
          step = W;
          ++m4_exact_windows;
          ++m4_fallback_1x_events;
        }
      }
      if (has_pending_events()) {
        step = exact_event_step(cycle, step);
      }
      const uint32_t end = cycle + step;
      ProfClk::time_point tp0;
      if (prof_en) tp0 = ProfClk::now();

#ifdef _OPENMP
#pragma omp parallel for schedule(guided)
#endif
      for (int x = 0; x < nx; ++x) run_window(x, cycle, end);
      drain_sdma_evs();
      if (prof_en) { t_ctrl_ms += ms_since(tp0); tp0 = ProfClk::now(); }

      nr.clear();
      for (int x = 0; x < nx; ++x) {
        XCtx& X = ctx_[x];
        for (size_t i = 0; i < X.out.size(); ++i) {
          if (X.out[i].ctx_id != NO_CTX) ++inflight_cnt_;
          nr.push_back(X.out[i]);
        }
        X.out.clear();
      }
      sort_reqs_by_gseq(nr);
      if (prof_en) { t_sort_ms += ms_since(tp0); tp0 = ProfClk::now(); }
#ifdef HSIM_CHECK_ORDER
      for (size_t i = 1; i < nr.size(); ++i) {
        if (nr[i].gseq == nr[i - 1].gseq) {
          std::fprintf(stderr, "GSEQ COLLISION: gseq=0x%llx cu=%u t=%u\n",
                       (unsigned long long)nr[i].gseq, nr[i].cu, nr[i].t);
          std::exit(5);
        }
      }
#endif

      if (clock_) clock_->advance_to(end);
      if (!nr.empty() || inflight_cnt_ > 0) {
        mem_->advance(nr, end, done);
        if (prof_en) {
          t_adv_ms += ms_since(tp0);
          if (mem_->pending() + done.size() > peak_pool) peak_pool = mem_->pending() + done.size();
          tp0 = ProfClk::now();
        }
        ++tot.batches; tot.reqs += nr.size();
        for (const Done& d : done) apply_done(d, tot);
        if (prof_en) t_done_ms += ms_since(tp0);
        if (inflight_cnt_ == 0) {
          for (int x = 0; x < nx; ++x) {
            XCtx& X = ctx_[x];
            if (X.pends.size() > 4096 && X.freelist.size() == X.pends.size()) {
              X.pends.clear(); X.pends.shrink_to_fit();
              X.freelist.clear(); X.freelist.shrink_to_fit();
            }
          }
        }
      }
      ++tot.windows;
      cycle = end;
      alive = count_alive();
      if (m1_active && alive > 0) {
        uint64_t cur_units = 0;
        uint32_t cur_ut = cycle;
        bool valid_progress = false;
        if (!m1_cta_mode) {
          uint64_t min_it = UINT64_MAX;
          uint32_t slow_t = 0;
          int active_w = 0;
          for (int wi = 0; wi < nw_; ++wi) {
            if (waves_[wi].done) continue;
            ++active_w;
            const uint64_t it = waves_[wi].m1_loop_iters;
            const uint32_t lt = waves_[wi].m1_last_iter_t;
            if (it < min_it || (it == min_it && lt > slow_t)) {
              min_it = it;
              slow_t = lt;
            }
          }
          if (active_w > 0 && min_it != UINT64_MAX && slow_t > 0u) {
            cur_units = min_it;
            cur_ut = slow_t;
            valid_progress = true;
          }
        } else {
          uint64_t done_ctas = 0;
          for (int x = 0; x < nx; ++x) done_ctas += ctx_[x].S.ctas_completed;
          if (done_ctas > 0) {
            cur_units = done_ctas;
            cur_ut = cycle;
            valid_progress = true;
          }
        }
        if (valid_progress && cur_units >= m1_warmup) {
          if (!m1_have_anchor) {
            m1_anchor = m1_take_snap(cur_units, cur_ut, cycle);
            m1_steady_start = m1_anchor;
            m1_have_anchor = true;
            m1_have_steady_start = true;
          } else if (cur_units >= m1_anchor.units + m1_win_units && cur_ut > m1_anchor.t && cycle > m1_anchor.win_t) {
            const M1Snap now_sn = m1_take_snap(cur_units, cur_ut, cycle);
            const uint64_t du = now_sn.units - m1_anchor.units;
            const uint64_t dt = (uint64_t)(now_sn.t - m1_anchor.t);
            const double win_dt = (double)(now_sn.win_t - m1_anchor.win_t);
            const double d_insts = (double)(now_sn.insts - m1_anchor.insts);
            const double d_stalls = (double)(now_sn.stalls - m1_anchor.stalls);
            const double d_mem = (double)(now_sn.mem - m1_anchor.mem);
            const double denom = win_dt * (double)std::max(1, alive);
            M1WinSample ws;
            ws.ipc = d_insts / win_dt;
            ws.stall_frac = (denom > 0.0) ? (d_stalls / denom) : 0.0;
            ws.mem_rate = d_mem / win_dt;
            ws.cyc_per_unit = (double)dt / (double)du;
            ws.d_units = du;
            ws.d_cyc = dt;
            m1_wins.push_back(ws);
            if (m1_wins.size() > kM1ReqWins) m1_wins.erase(m1_wins.begin());
            m1_anchor = now_sn;
            if (m1_wins.size() == kM1ReqWins && m1_have_steady_start) {
              std::vector<double> ipcs, stalls, mems, cpus;
              ipcs.reserve(kM1ReqWins); stalls.reserve(kM1ReqWins);
              mems.reserve(kM1ReqWins); cpus.reserve(kM1ReqWins);
              uint64_t sum_du = 0, sum_dt = 0;
              for (const auto& s_w : m1_wins) {
                ipcs.push_back(s_w.ipc);
                stalls.push_back(s_w.stall_frac);
                mems.push_back(s_w.mem_rate);
                cpus.push_back(s_w.cyc_per_unit);
                sum_du += s_w.d_units;
                sum_dt += s_w.d_cyc;
              }
              double cv_max = std::max(std::max(m1_cv(ipcs), m1_cv(stalls)),
                                       std::max(m1_cv(mems), m1_cv(cpus)));
              if (cv_max < m1_best_cv) m1_best_cv = cv_max;
              const uint64_t rem_units = (m1_total_units > cur_units) ? (m1_total_units - cur_units) : 0ull;
              const uint64_t min_rem = std::max<uint64_t>(8ull, m1_total_units / 4ull);
              if (cv_max < 0.005 && rem_units >= min_rem && rem_units > m1_win_units && sum_du > 0) {
                const double avg_cpi = (double)sum_dt / (double)sum_du;
                m1_sampled_units = cur_units;
                m1_stop_base_t = cur_ut;
                m1_stop_cv = cv_max;
                m1_extrap_cyc = (uint64_t)std::llround(avg_cpi * (double)rem_units);
                m1_saved_cyc = m1_extrap_cyc;
                const uint64_t steady_u = (cur_units > m1_steady_start.units) ? (cur_units - m1_steady_start.units) : sum_du;
                m1_steady_scale = (steady_u > 0) ? ((double)rem_units / (double)steady_u) : 0.0;
                m1_early_stopped = true;
                break;
              }
            }
          }
        }
      }
      if (cycle > 2000000000u) { std::fprintf(stderr, "deadlock?\n"); std::exit(2); }
    }
    double t_drain_ms = 0.0;
    {
      ProfClk::time_point td0;
      if (prof_en) td0 = ProfClk::now();
      for (int drain_it = 0; drain_it < 8; ++drain_it) {
        mem_->advance(std::vector<MemReq>(), INF32, done);
        for (const Done& d : done) count_done(d, tot);
        if (mem_->pending() == 0) break;
      }
      if (prof_en) t_drain_ms = ms_since(td0);
    }
    if (prof_en) {
      std::fprintf(stderr, "[HSIM_PROFILE %s] ctrl=%.1fms | collect+sort=%.1fms | data_plane_adv=%.1fms | apply_done=%.1fms | drain=%.1fms | peak_pool=%zu\n",
                   mem_->name(), t_ctrl_ms, t_sort_ms, t_adv_ms, t_done_ms, t_drain_ms, peak_pool);
    }
    if (mem_->pending() != 0) { std::fprintf(stderr, "data plane not drained (%zu left)\n", mem_->pending()); std::exit(3); }

    for (auto& x : ctx_) {
      tot.insts += x.S.insts; tot.l1_hit += x.S.l1_hit; tot.l1_merge += x.S.l1_merge;
      tot.l1_miss += x.S.l1_miss; tot.l1_bypass += x.S.l1_bypass;
      tot.nt_reqs += x.S.nt_reqs; tot.smem_conflict_cycles += x.S.smem_conflict_cycles;
      tot.tlb_hit += x.S.tlb_hit; tot.tlb_miss += x.S.tlb_miss;
      tot.utcl1_hit += x.S.utcl1_hit; tot.utcl1_miss += x.S.utcl1_miss;
      tot.valu_insts += x.S.valu_insts; tot.sfu_insts += x.S.sfu_insts;
      tot.mfma_insts += x.S.mfma_insts; tot.salu_insts += x.S.salu_insts;
      tot.smem_insts += x.S.smem_insts; tot.lds_insts += x.S.lds_insts;
      tot.lds_atomic_insts += x.S.lds_atomic_insts;
      tot.vmem_insts += x.S.vmem_insts; tot.atomic_insts += x.S.atomic_insts;
      tot.barrier_insts += x.S.barrier_insts;
      tot.total_flops += x.S.total_flops; tot.mfma_busy_cycles += x.S.mfma_busy_cycles;
      tot.mfma_fp16_cyc += x.S.mfma_fp16_cyc; tot.mfma_bf16_cyc += x.S.mfma_bf16_cyc;
      tot.mfma_fp8_cyc += x.S.mfma_fp8_cyc; tot.mfma_fp4_cyc += x.S.mfma_fp4_cyc;
      tot.stall_vmcnt += x.S.stall_vmcnt; tot.stall_vscnt += x.S.stall_vscnt;
      tot.stall_lgkm += x.S.stall_lgkm; tot.stall_barrier += x.S.stall_barrier;
      tot.stall_dep += x.S.stall_dep; tot.stall_waw += x.S.stall_waw;
      tot.stall_pipe += x.S.stall_pipe; tot.stall_mshr += x.S.stall_mshr;
      tot.stall_vmemq += x.S.stall_vmemq; tot.stall_rf_bank += x.S.stall_rf_bank;
      tot.stall_oc_full += x.S.stall_oc_full; tot.stall_ifetch += x.S.stall_ifetch;
      tot.rf_bank_conflicts += x.S.rf_bank_conflicts;
      tot.wb_bank_conflicts += x.S.wb_bank_conflicts;
      tot.oc_dispatched += x.S.oc_dispatched;
      tot.sqc_hit += x.S.sqc_hit; tot.sqc_miss += x.S.sqc_miss; tot.sqc_pf += x.S.sqc_pf;
      tot.sl1_hit += x.S.sl1_hit; tot.sl1_miss += x.S.sl1_miss;
      tot.simt_div_branches += x.S.simt_div_branches;
      tot.branches_taken += x.S.branches_taken; tot.branches_not_taken += x.S.branches_not_taken;
      tot.dyn_addr_replayed += x.S.dyn_addr_replayed;
      tot.dyn_addr_wraps += x.S.dyn_addr_wraps;
      tot.dyn_addr_unique += x.S.dyn_addr_unique;
      tot.ctas_completed += x.S.ctas_completed;
    }
    tot.wave_finish = finish_;
    tot.gpu_finish.assign((size_t)c_.sim_gpus(), 0u);
    uint32_t mx = 0;
    for (int i = 0; i < (int)finish_.size(); ++i) {
      uint32_t f = finish_[i];
      if (f > mx) mx = f;
      int g = (i / c_.waves_per_cu) / c_.cus_per_gpu();
      if (g < (int)tot.gpu_finish.size() && f > tot.gpu_finish[g]) tot.gpu_finish[g] = f;
    }
    for (const auto& x : ctx_) {
      tot.stall_event += x.S.stall_event;
      tot.ev_waits += x.S.ev_waits;
      tot.sdma_ops += x.S.sdma_ops;
      tot.sdma_bytes += x.S.sdma_bytes;
      tot.sdma_src_read_lines += x.S.sdma_src_read_lines;
      tot.sdma_src_read_reqs += x.S.sdma_src_read_reqs;
      tot.dom_xgmi_reqs += x.S.dom_xgmi_reqs;
      tot.dom_rdma_reqs += x.S.dom_rdma_reqs;
      tot.dom_host_reqs += x.S.dom_host_reqs;
      tot.dom_rdma_bytes += x.S.dom_rdma_bytes;
      tot.dom_host_bytes += x.S.dom_host_bytes;
      tot.sdma_stall_cycles += x.S.sdma_stall_cycles;
      tot.sdma_ctrl_cycles += x.S.sdma_ctrl_cycles;
      tot.sdma_sched_cycles += x.S.sdma_sched_cycles;
      tot.sdma_copy_cycles += x.S.sdma_copy_cycles;
      tot.sdma_sync_cycles += x.S.sdma_sync_cycles;
      tot.sdma_bcst_ops += x.S.sdma_bcst_ops;
      tot.sdma_atomic_ops += x.S.sdma_atomic_ops;
      tot.signal_writes += x.S.signal_writes;
      tot.atomic_if_reqs += x.S.atomic_if_reqs;
      tot.atomic_downgraded += x.S.atomic_downgraded;
      tot.atomic_unsupported += x.S.atomic_unsupported;
      tot.fence_insts += x.S.fence_insts;
      tot.stall_fence += x.S.stall_fence;
      tot.gather_vmem_insts += x.S.gather_vmem_insts;
      tot.addrtable_hits += x.S.addrtable_hits;
    }
    tot.ev_wakes += ev_stats_.ev_wakes;
    tot.ev_timeouts += ev_stats_.ev_timeouts;
    tot.ev_polls += ev_stats_.ev_polls;
    tot.signal_writes += ev_stats_.signal_writes;
    tot.tickets_claimed += ev_stats_.tickets_claimed;
    tot.tiles_claimed += ev_stats_.tiles_claimed;
    tot.deadlock_guard_wakes += ev_stats_.deadlock_guard_wakes;
    // Populate single-run per-GPU hardware-timer timeline snapshot
    {
      const int ng = std::max(1, c_.sim_gpus());
      timeline_snap_ = TimelineSnapshot{};
      timeline_snap_.per_gpu.resize((size_t)ng);
      for (int g = 0; g < ng; ++g) {
        GpuStatsSummary gs;
        gs.gpu_id = g;
        gs.finish_cycle = (g < (int)tot.gpu_finish.size()) ? tot.gpu_finish[g] : 0u;
        const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
        for (int x = x0; x < x1 && x < (int)ctx_.size(); ++x) {
          const Stats& xs = ctx_[x].S;
          gs.insts += xs.insts;
          gs.mfma_busy_cycles += xs.mfma_busy_cycles;
          gs.stall_vmcnt += xs.stall_vmcnt;
          gs.stall_vscnt += xs.stall_vscnt;
          gs.stall_lgkm += xs.stall_lgkm;
          gs.stall_barrier += xs.stall_barrier;
          gs.stall_pipe += xs.stall_pipe;
          gs.stall_event += xs.stall_event;
          gs.stall_fence += xs.stall_fence;
          gs.ev_waits += xs.ev_waits;
          gs.l1_hit += xs.l1_hit;
          gs.l1_miss += xs.l1_miss;
          gs.ctas_completed += xs.ctas_completed;
        }
        if (g < (int)gpu_l2_hit_.size()) gs.l2_hit = gpu_l2_hit_[g];
        if (g < (int)gpu_ic_hit_.size()) gs.ic_hit = gpu_ic_hit_[g];
        if (g < (int)gpu_hbm_.size()) gs.hbm = gpu_hbm_[g];
        if (g < (int)gpu_remote_.size()) gs.remote = gpu_remote_[g];
        timeline_snap_.per_gpu[(size_t)g] = gs;
      }
      timeline_snap_.phases = merge_phases();
      timeline_snap_.wake_flows = wake_flows_;
    }
    const uint64_t launch_add = (c_.launch_cyc > 0 && tot.ctas_completed > 0) ? (uint64_t)c_.launch_cyc : 0ull;
    if (m1_early_stopped) {
      const uint64_t rem_units = (m1_total_units > m1_sampled_units) ? (m1_total_units - m1_sampled_units) : 0ull;
      mx = (uint32_t)std::min<uint64_t>((uint64_t)m1_stop_base_t + m1_extrap_cyc, (uint64_t)INF32 - 1u);
      auto scale_delta = [&](uint64_t& dst, uint64_t base_val) {
        if (dst > base_val && m1_steady_scale > 0.0) {
          dst += (uint64_t)std::llround((double)(dst - base_val) * m1_steady_scale);
        }
      };
      scale_delta(tot.insts, m1_steady_start.insts);
      scale_delta(tot.l1_hit, m1_steady_start.l1_hit);
      scale_delta(tot.l1_merge, m1_steady_start.l1_merge);
      scale_delta(tot.l1_miss, m1_steady_start.l1_miss);
      scale_delta(tot.l1_bypass, m1_steady_start.l1_bypass);
      scale_delta(tot.l2_hit, m1_steady_start.l2_hit);
      scale_delta(tot.l2_merge, m1_steady_start.l2_merge);
      scale_delta(tot.l2_wb, m1_steady_start.l2_wb);
      scale_delta(tot.ic_hit, m1_steady_start.ic_hit);
      scale_delta(tot.hbm, m1_steady_start.hbm);
      scale_delta(tot.valu_insts, m1_steady_start.valu);
      scale_delta(tot.sfu_insts, m1_steady_start.sfu);
      scale_delta(tot.mfma_insts, m1_steady_start.mfma);
      scale_delta(tot.salu_insts, m1_steady_start.salu);
      scale_delta(tot.smem_insts, m1_steady_start.smem);
      scale_delta(tot.lds_insts, m1_steady_start.lds);
      scale_delta(tot.vmem_insts, m1_steady_start.vmem);
      scale_delta(tot.barrier_insts, m1_steady_start.bar);
      scale_delta(tot.total_flops, m1_steady_start.flops);
      scale_delta(tot.mfma_busy_cycles, m1_steady_start.mfma_busy);
      scale_delta(tot.branches_taken, m1_steady_start.br_taken);
      scale_delta(tot.reqs, m1_steady_start.reqs);
      if (m1_cta_mode) tot.ctas_completed = m1_total_units;
      (void)rem_units;
    }
    m1_dom_loop_pc_ = INF32;
    m1_dom_loop_trip_ = 0;

    if (c_.steady_early_stop) {
      Layer2Disclosure d;
      d.policy = "M1";
      d.source = "hsim_core.steady_state_controller";
      d.has_m1_metrics = true;
      if (!m1_skip_reason.empty()) {
        const bool is_comm = (m1_skip_reason != "short_loop" &&
                              m1_skip_reason != "no_dominant_loop" &&
                              m1_skip_reason != "insufficient_ctas");
        d.code = is_comm ? "l1.accel.m1_skipped_comm_sync" : ("l1.accel.m1_skipped_" + m1_skip_reason);
        d.kind = "fallback";
        d.fallback_triggered = true;
        d.skip_reason = m1_skip_reason;
        d.summary = "M1 steady-state early stop disabled (" + m1_skip_reason + "); ran full exact";
      } else if (m1_early_stopped) {
        d.code = "l1.accel.m1_steady_state_early_stop";
        d.kind = "approximation";
        d.sampled_iters = m1_sampled_units;
        d.total_iters = m1_total_units;
        d.cv_max = m1_stop_cv;
        d.extrapolated_cycles = m1_extrap_cyc;
        d.saved_cycles = m1_saved_cyc;
        d.summary = "M1 steady-state early stop active: sampled " + std::to_string(m1_sampled_units) +
                    "/" + std::to_string(m1_total_units) + (m1_cta_mode ? " CTAs" : " iters") +
                    ", cv_max=" + std::to_string(m1_stop_cv) +
                    ", extrapolated_cycles=" + std::to_string(m1_extrap_cyc);
      } else {
        d.code = "l1.accel.m1_fallback_high_variance";
        d.kind = "fallback";
        d.fallback_triggered = true;
        d.skip_reason = "cv_above_threshold";
        d.sampled_iters = m1_total_units;
        d.total_iters = m1_total_units;
        d.cv_max = m1_best_cv;
        d.summary = "M1 steady-state CV did not converge below 0.5%; fell back to full exact";
      }
      tot.layer2_disclosures.push_back(std::move(d));
    }
    if (m4_requested) {
      Layer2Disclosure d;
      d.policy = "M4";
      d.source = "hsim_core.fast_window_controller";
      d.has_m4_metrics = true;
      d.fast_window_mult = m4_mult;
      d.fast_windows = m4_fast_windows;
      d.exact_windows = m4_exact_windows;
      d.fallback_to_1x_events = m4_fallback_1x_events;
      d.fallback_triggered = (m4_fallback_1x_events > 0 || m4_static_block);
      d.code = d.fallback_triggered ? "l1.accel.m4_fast_window_fallback_1x" : "l1.accel.m4_fast_window";
      d.kind = (m4_fast_windows > 0) ? "approximation" : "fallback";
      d.summary = "M4 fast-window mult=" + std::to_string(m4_mult) +
                  " fast_windows=" + std::to_string(m4_fast_windows) +
                  " exact_windows=" + std::to_string(m4_exact_windows) +
                  " fallback_to_1x_events=" + std::to_string(m4_fallback_1x_events);
      tot.layer2_disclosures.push_back(std::move(d));
    }

    tot.cycles = (uint64_t)mx + launch_add;
    if (c_.cal.pwr.enabled && c_.tdp_watts > 0.0 && tot.cycles > 0) {
      // Evaluate DVFS over active kernel execution cycles (mx) so idle launch_cyc does not dilute MFMA utilization
      const double f_ghz = (mx > 0)
          ? dvfs_window_freq_ghz(
                c_, (uint64_t)mx,
                tot.mfma_fp16_cyc, tot.mfma_bf16_cyc, tot.mfma_fp8_cyc, tot.mfma_fp4_cyc,
                tot.mfma_busy_cycles, tot.valu_insts, tot.hbm, tot.insts)
          : c_.freq_ghz;
      tot.dyn_time_ns = ((double)mx / f_ghz) + ((double)launch_add / c_.freq_ghz);
    }
    return tot;
  }

  // Compute CDNA3/CDNA4 hardware occupancy (wg_size, wgs_per_cu) for a kernel workgroup grid.
  void compute_grid_occupancy(const std::vector<Workgroup>& grid, int& out_wg_size, int& out_wgs_per_cu) const {
    int max_wg_waves = 0;
    for (size_t gi = 0; gi < grid.size(); ++gi) {
      if ((int)grid[gi].num_waves() > max_wg_waves) max_wg_waves = (int)grid[gi].num_waves();
    }
    int wg_sz = (max_wg_waves > 0) ? max_wg_waves : c_.waves_per_cu;
    if (wg_sz > c_.waves_per_cu) {
      std::fprintf(stderr, "workgroup waves (%d) > waves_per_cu (%d)\n", wg_sz, c_.waves_per_cu);
      std::exit(1);
    }
    int wgs_cu = std::max(1, c_.waves_per_cu / wg_sz);
    if (c_.occ_en && !grid.empty()) {
      int max_vgpr = 0, max_sgpr = 0, max_lds = 0;
      for (const auto& wg : grid) {
        if (wg.vgprs_per_wave > max_vgpr) max_vgpr = wg.vgprs_per_wave;
        if (wg.sgprs_per_wave > max_sgpr) max_sgpr = wg.sgprs_per_wave;
        if (wg.lds_bytes > max_lds) max_lds = wg.lds_bytes;
      }
      int max_w_simd = c_.waves_per_cu / std::max(1, c_.simd_per_cu);
      if (max_vgpr > 0) {
        const int v_gran = (c_.cdna_gen >= 4) ? 8 : 4;
        const int v_alloc = ((max_vgpr + v_gran - 1) / v_gran) * v_gran;
        max_w_simd = std::min(max_w_simd, c_.vgprs_per_simd / v_alloc);
      }
      if (max_sgpr > 0 && c_.sgprs_per_simd > 0) {
        const int s_alloc = ((max_sgpr + 15) / 16) * 16;
        max_w_simd = std::min(max_w_simd, c_.sgprs_per_simd / s_alloc);
      }
      if (max_vgpr > 0 || max_sgpr > 0) {
        const int max_w = c_.simd_per_cu * std::max(1, max_w_simd);
        wgs_cu = std::min(wgs_cu, std::max(1, max_w / wg_sz));
      }
      if (max_lds > 0) {
        const int lds_alloc = ((max_lds + 255) / 256) * 256;
        const int max_wg = c_.lds_size_bytes / lds_alloc;
        wgs_cu = std::min(wgs_cu, std::max(1, max_wg));
      }
      bool uses_barrier = false;
      for (const auto& wg : grid) {
        for (size_t wi = 0; wi < wg.num_waves(); ++wi) {
          for (const auto& ins : wg.wave_insts(wi)) {
            if (ins.op == OP_BARRIER) { uses_barrier = true; break; }
          }
          if (uses_barrier) break;
        }
        if (uses_barrier) break;
      }
      int wg_cap = 16;
      if (uses_barrier && c_.barrier_slots_per_cu > 0)
        wg_cap = std::min(wg_cap, c_.barrier_slots_per_cu);
      wgs_cu = std::max(1, std::min(wgs_cu, wg_cap));
    }
    out_wg_size = wg_sz;
    out_wgs_per_cu = std::max(1, std::min(wgs_cu, 16));
  }

  // Continuous multi-kernel, arbitrary N-GPU lockstep execution on a single shared global clock.
  // Each GPU advances through `kernels[]` asynchronously via its own CP/ACE stream queue:
  //   - L1/TCP is invalidated per GPU at kernel switch (matching ROCm hardware semantics)
  //   - L2 / MALL (IC) / TLB / HBM row-buffers & TopologyFabric stay warm and continuous
  //   - Per-GPU arrival skew from upstream compute flows naturally into downstream collectives.
  LockstepResult run_lockstep(const std::vector<KernelDispatch>& kernels) {
    LockstepResult res;
    const int K = (int)kernels.size();
    const int ng = c_.sim_gpus();
    const int nx = c_.n_xcd();
    res.kernel_names.reserve(K);
    res.kernel_roles.reserve(K);
    res.kernel_co_sources.reserve(K);
    res.kernel_binding_modes.reserve(K);
    res.kernel_streams.reserve(K);
    bool is_multi_stream = false;
    std::string first_stream = K > 0 ? kernels[0].stream : std::string("default");
    for (const auto& kd : kernels) {
      res.kernel_names.push_back(kd.name);
      res.kernel_roles.push_back(kd.role);
      res.kernel_co_sources.push_back(kd.co_source);
      res.kernel_binding_modes.push_back(kd.binding_mode);
      res.kernel_streams.push_back(kd.stream);
      if (kd.stream != first_stream || !kd.wait_events.empty() || !kd.record_events.empty())
        is_multi_stream = true;
    }
    if (K == 0) return res;
    if (is_multi_stream) return run_lockstep_multistream(kernels, std::move(res));

    // Validate all workgroups end with OP_EXIT and compute per-kernel occupancy + XCD queues.
    std::vector<int> k_wg_size(K, 1), k_wgs_per_cu(K, 1);
    std::vector<std::vector<std::vector<int>>> k_xcd_queues(K, std::vector<std::vector<int>>(nx));
    lockstep_grids_.assign(K, nullptr);
    bool any_coarse = false;
    for (int k = 0; k < K; ++k) {
      const auto& grid = kernels[k].grid;
      lockstep_grids_[k] = &grid;
      for (size_t gi = 0; gi < grid.size(); ++gi) {
        if (grid[gi].granularity_coarse) any_coarse = true;
        if (grid[gi].empty_waves()) {
          std::fprintf(stderr, "ERROR: lockstep kernel[%d].grid[%zu] has 0 waves\n", k, gi);
          std::exit(1);
        }
        for (size_t wi = 0; wi < grid[gi].num_waves(); ++wi) {
          const auto& tr = grid[gi].wave_insts(wi);
          if (tr.empty() || tr.back().op != OP_EXIT) {
            std::fprintf(stderr, "ERROR: lockstep kernel[%d].grid[%zu].wave[%zu] missing OP_EXIT\n", k, gi, wi);
            std::exit(1);
          }
        }
      }
      compute_grid_occupancy(grid, k_wg_size[k], k_wgs_per_cu[k]);
      if ((int)lockstep_local_cta_ids_.size() < K) lockstep_local_cta_ids_.resize(K);
      lockstep_local_cta_ids_[k].assign(grid.size(), 0u);
      int rr = 0;
      std::vector<int> gpu_rr(ng, 0);
      std::vector<uint32_t> gpu_local_cta(ng, 0u);
      for (int i = 0; i < (int)grid.size(); ++i) {
        const Workgroup& wg = grid[i];
        int x = 0;
        if (wg.target_gpu >= 0) {
          int g = wg.target_gpu % ng;
          lockstep_local_cta_ids_[k][(size_t)i] = gpu_local_cta[(size_t)g]++;
          int lx = (wg.target_xcd >= 0) ? (wg.target_xcd % c_.xcd_per_gpu) : (gpu_rr[g]++ % c_.xcd_per_gpu);
          x = g * c_.xcd_per_gpu + lx;
        } else {
          lockstep_local_cta_ids_[k][(size_t)i] = (uint32_t)i;
          x = rr++ % nx;
        }
        k_xcd_queues[k][x].push_back(i);
      }
    }

    lockstep_mode_ = true;
    grid_mode_ = true;
    nw_ = c_.n_waves();
    init_hw_state();
    coarse_granularity_ = any_coarse;
    wgs_stride_ = std::max(1, std::min(16, c_.waves_per_cu));
    wgs_.assign((size_t)c_.n_cu() * wgs_stride_, WgState{});
    for (int i = 0; i < nw_; ++i) waves_[i].done = true;
    for (int cu = 0; cu < c_.n_cu(); ++cu) cu_alive_[cu] = 0;

    ctx_.assign(nx, XCtx());
    for (int x = 0; x < nx; ++x) {
      if (c_.tlb_en)
        ctx_[x].tlb.assign((size_t)c_.tlb_sets * c_.tlb_ways, CacheLine{NO_TAG, 0, 0});
    }

    gpu_cur_k_.assign(ng, 0);
    gpu_ev_wait_spans_.assign(ng, {});
    gpu_wg_size_.assign(ng, k_wg_size[0]);
    gpu_wgs_per_cu_.assign(ng, k_wgs_per_cu[0]);
    gpu_inflight_.assign(ng, 0ull);
    gpu_l2_hit_.assign(ng, 0ull);
    gpu_ic_hit_.assign(ng, 0ull);
    gpu_hbm_.assign(ng, 0ull);
    gpu_remote_.assign(ng, 0ull);

    struct GpuStreamSnap {
      uint64_t insts = 0, mfma = 0, ev = 0, fence = 0, vmcnt = 0;
      uint64_t l1_hit = 0, l1_miss = 0, l2_hit = 0, ic_hit = 0, hbm = 0, remote = 0, ctas = 0;
      uint64_t tx_bytes = 0, queue_cycles = 0;
    };
    struct GpuStream {
      int cur_k = 0;
      bool waiting_launch = true;
      uint32_t launch_at = 0;
      uint32_t k_start_t = 0;
      uint32_t k_launch_ovh = 0;
      uint32_t last_end_t = 0;
      GpuStreamSnap snap;
    };
    for (int k = 0; k < K; ++k) {
      const auto& v = kernels[k].arrival_offset_cyc_by_gpu;
      if (!v.empty() && (int)v.size() < ng) {
        std::fprintf(stderr, "WARN: lockstep kernel[%d] arrival_offset_cyc_by_gpu len=%zu < gpus=%d; missing ranks default to 0\n",
                     k, v.size(), ng);
      }
    }
    auto goff = [&](int k, int g) -> uint32_t {
      if (k < 0 || k >= K) return 0u;
      const auto& v = kernels[k].arrival_offset_cyc_by_gpu;
      return (g >= 0 && (size_t)g < v.size()) ? v[(size_t)g] : 0u;
    };
    auto add_cyc_sat = [](uint64_t a, uint64_t b, uint64_t c = 0ull) -> uint32_t {
      const uint64_t s = a + b + c;
      return (uint32_t)std::min<uint64_t>(s, (uint64_t)INF32 - 1u);
    };
    std::vector<GpuStream> streams(ng);
    lockstep_pending_launches_.assign(ng, 0u);
    const uint32_t k0_lcyc = (kernels[0].launch_cyc > 0) ? (uint32_t)kernels[0].launch_cyc : 0u;
    for (int g = 0; g < ng; ++g) {
      streams[g].cur_k = 0;
      streams[g].waiting_launch = true;
      streams[g].launch_at = add_cyc_sat(kernels[0].start_delay_cyc, k0_lcyc, goff(0, g));
      streams[g].k_launch_ovh = k0_lcyc;
      lockstep_pending_launches_[g] = 1u;
    }

    auto take_snap = [&](int g) -> GpuStreamSnap {
      GpuStreamSnap s;
      const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
      for (int x = x0; x < x1; ++x) {
        const Stats& xs = ctx_[x].S;
        s.insts += xs.insts;
        s.mfma += xs.mfma_busy_cycles;
        s.ev += xs.stall_event;
        s.fence += xs.stall_fence;
        s.vmcnt += xs.stall_vmcnt;
        s.l1_hit += xs.l1_hit;
        s.l1_miss += xs.l1_miss;
        s.ctas += xs.ctas_completed;
      }
      s.l2_hit = gpu_l2_hit_[g];
      s.ic_hit = gpu_ic_hit_[g];
      s.hbm = gpu_hbm_[g];
      s.remote = gpu_remote_[g];
      if (mem_) {
        if (const auto* gfc = mem_->gpu_fabric_counters(); gfc && (size_t)g < gfc->size()) {
          s.tx_bytes = (*gfc)[(size_t)g].tx_bytes;
          s.queue_cycles = (*gfc)[(size_t)g].queue_cycles;
        }
      }
      return s;
    };

    auto launch_gpu_k = [&](int g, int k, uint32_t t) -> size_t {
      gpu_cur_k_[g] = k;
      gpu_ev_wait_spans_[g].clear();
      gpu_wg_size_[g] = k_wg_size[k];
      gpu_wgs_per_cu_[g] = k_wgs_per_cu[k];
      const int cu0 = g * c_.cus_per_gpu(), cu1 = cu0 + c_.cus_per_gpu();
      for (int cu = cu0; cu < cu1; ++cu) {
        if (kernels[k].flush_l1) l1_invalidate_cu(cu);
        cu_alive_[cu] = 0;
        mshr_busy_[cu] = 0;
        mshr_rel_[cu].clear();
        vmem_q_rel_[cu].clear();
        if (c_.cycle_mode) {
          for (auto& oc : cu_pipe_[cu].oc) oc = CollectorUnit{};
          cu_pipe_[cu].oc_active = 0;
          cu_pipe_[cu].wb_q.clear();
        }
        for (int s = 0; s < wgs_stride_; ++s) {
          WgState& wg = wgs_[(size_t)cu * wgs_stride_ + s];
          wg.size = 0; wg.alive = 0; wg.arrived = 0;
          wg.base_w = cu * c_.waves_per_cu + s * gpu_wg_size_[g];
        }
        const int w0 = cu * c_.waves_per_cu, w1 = w0 + c_.waves_per_cu;
        for (int w = w0; w < w1; ++w) waves_[w].done = true;
      }
      if (mem_) mem_->reset_gpu_io_window(g);
      streams[g].snap = take_snap(g);
      streams[g].k_start_t = t;
      streams[g].waiting_launch = false;
      lockstep_pending_launches_[g] = 0u;
      size_t total_ctas = 0;
      const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
      for (int x = x0; x < x1; ++x) {
        ctx_[x].cta_queue = k_xcd_queues[k][x];
        ctx_[x].cta_next = 0;
        ctx_[x].alive = 0;
        ctx_[x].cur_k_max_finish = t;
        total_ctas += ctx_[x].cta_queue.size();
        dispatch_xcd_ctas(x, t);
      }
      return total_ctas;
    };

    res.records.resize((size_t)K * (size_t)ng);
    std::vector<int> k_done_gpus((size_t)K, 0);
    std::vector<uint32_t> k_max_end((size_t)K, 0u);
    int k_completed_count = 0;
    auto record_gpu_k = [&](int g, int k, uint32_t end_t) {
      const GpuStreamSnap now_s = take_snap(g);
      const GpuStreamSnap& s0 = streams[g].snap;
      KernelGpuRecord rec;
      rec.kernel_idx = k;
      rec.gpu_id = g;
      rec.stream = kernels[k].stream;
      rec.start_cycle = streams[g].k_start_t;
      rec.end_cycle = end_t;
      rec.launch_overhead_cycles = streams[g].k_launch_ovh;
      rec.arrival_offset_cycles = goff(k, g);
      rec.insts = now_s.insts - s0.insts;
      rec.mfma_busy_cycles = now_s.mfma - s0.mfma;
      rec.stall_event = now_s.ev - s0.ev;
      rec.stall_event_wall = sum_gpu_ev_wait_wall(
          g, k, rec.start_cycle, rec.end_cycle, &rec.ev_wait_start_cycle, &rec.ev_wait_end_cycle);
      rec.stall_fence = now_s.fence - s0.fence;
      rec.stall_vmcnt = now_s.vmcnt - s0.vmcnt;
      rec.l1_hit = now_s.l1_hit - s0.l1_hit;
      rec.l1_miss = now_s.l1_miss - s0.l1_miss;
      rec.l2_hit = now_s.l2_hit - s0.l2_hit;
      rec.ic_hit = now_s.ic_hit - s0.ic_hit;
      rec.hbm = now_s.hbm - s0.hbm;
      rec.remote = now_s.remote - s0.remote;
      rec.ctas_completed = now_s.ctas - s0.ctas;
      rec.tx_bytes = now_s.tx_bytes - s0.tx_bytes;
      rec.queue_cycles = now_s.queue_cycles - s0.queue_cycles;
      if (mem_) {
        if (const auto* gfc = mem_->gpu_fabric_counters(); gfc && (size_t)g < gfc->size()) {
          const auto& gf = (*gfc)[(size_t)g];
          const uint32_t w_first = gf.win_first_io_cycle;
          const uint32_t w_last = gf.win_last_io_cycle;
          if (rec.tx_bytes > 0 && w_first != INF32) {
            rec.first_io_cycle = std::max(rec.start_cycle, w_first);
            rec.last_io_cycle = std::min(rec.end_cycle, std::max(rec.first_io_cycle, w_last));
          }
        }
      }
      res.records[(size_t)k * (size_t)ng + (size_t)g] = rec;
      if (k >= 1) {
        res.cross_kernel_l2_hits += rec.l2_hit;
        res.cross_kernel_ic_hits += rec.ic_hit;
      }
      streams[g].last_end_t = end_t;
      if (k >= 0 && k < K) {
        if (end_t > k_max_end[(size_t)k]) k_max_end[(size_t)k] = end_t;
        if (++k_done_gpus[(size_t)k] == ng) {
          ++k_completed_count;
          std::fprintf(stderr, "[lockstep] %d/%d %s cycle=%u\n",
                       k_completed_count, K, kernels[(size_t)k].name.c_str(), k_max_end[(size_t)k]);
          std::fflush(stderr);
        }
      }
    };

    auto advance_streams = [&](uint32_t now_cyc) {
      for (int g = 0; g < ng; ++g) {
        GpuStream& st = streams[g];
        if (st.cur_k >= K) continue;
        // Check completion of currently active kernel on GPU g.
        if (!st.waiting_launch) {
          bool gpu_done = (gpu_inflight_[g] == 0) && (sdma_free_at(g) <= now_cyc);
          uint32_t max_fin = st.k_start_t;
          if (gpu_done) {
            const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
            for (int x = x0; x < x1; ++x) {
              if (ctx_[x].alive > 0 || ctx_[x].cta_next < ctx_[x].cta_queue.size()) {
                gpu_done = false;
                break;
              }
              if (ctx_[x].cur_k_max_finish > max_fin) max_fin = ctx_[x].cur_k_max_finish;
            }
          }
          if (gpu_done) {
            const uint32_t end_t = std::max(st.k_start_t, max_fin);
            record_gpu_k(g, st.cur_k, end_t);
            ++st.cur_k;
            if (st.cur_k < K) {
              const uint32_t lcyc = (uint32_t)((kernels[st.cur_k].launch_cyc >= 0)
                                                   ? kernels[st.cur_k].launch_cyc
                                                   : c_.launch_cyc);
              st.waiting_launch = true;
              st.launch_at = add_cyc_sat(end_t, lcyc, goff(st.cur_k, g));
              st.k_launch_ovh = lcyc;
              lockstep_pending_launches_[g] = 1u;
            }
          }
        }
        // Launch due kernel(s) on GPU g (handling 0-CTA kernels transparently).
        while (st.cur_k < K && st.waiting_launch && now_cyc >= st.launch_at) {
          const uint32_t lt = st.launch_at;
          const size_t nctas = launch_gpu_k(g, st.cur_k, lt);
          if (nctas == 0) {
            record_gpu_k(g, st.cur_k, lt);
            ++st.cur_k;
            if (st.cur_k < K) {
              const uint32_t lcyc = (uint32_t)((kernels[st.cur_k].launch_cyc >= 0)
                                                   ? kernels[st.cur_k].launch_cyc
                                                   : c_.launch_cyc);
              st.waiting_launch = true;
              st.launch_at = add_cyc_sat(lt, lcyc, goff(st.cur_k, g));
              st.k_launch_ovh = lcyc;
              lockstep_pending_launches_[g] = 1u;
            }
          }
        }
      }
    };

    auto next_launch_horizon = [&](uint32_t now_cyc) -> uint32_t {
      uint32_t h = INF32;
      for (int g = 0; g < ng; ++g) {
        if (streams[g].cur_k < K && streams[g].waiting_launch && streams[g].launch_at > now_cyc &&
            streams[g].launch_at < h)
          h = streams[g].launch_at;
      }
      return h;
    };

    auto any_stream_active = [&]() -> bool {
      for (int g = 0; g < ng; ++g)
        if (streams[g].cur_k < K) return true;
      return false;
    };

    auto count_alive_waves = [&]() -> int {
      int a = 0;
      for (int x = 0; x < nx; ++x) {
        a += ctx_[x].alive;
        if (ctx_[x].cta_next < ctx_[x].cta_queue.size()) a += 1;
      }
      return a;
    };

    const uint32_t W = (uint32_t)c_.eff_window();
    const bool m4_requested = (c_.fast_window_mult > 1.0);
    const double m4_mult = std::min(2.0, std::max(1.0, c_.fast_window_mult));
    bool m4_static_block = m4_requested && !events_.empty();
    if (m4_requested && !m4_static_block) {
      for (const auto& kd : kernels) {
        for (const auto& wg : kd.grid) {
          for (size_t wi = 0; wi < wg.num_waves(); ++wi) {
            if (detect_static_atomic_or_event_insts(wg.wave_insts(wi))) {
              m4_static_block = true;
              break;
            }
          }
          if (m4_static_block) break;
        }
        if (m4_static_block) break;
      }
    }
    uint64_t m4_fast_windows = 0, m4_exact_windows = 0, m4_fallback_1x_events = 0;
    Stats tot;
    std::vector<MemReq> nr;
    std::vector<Done> done;
    uint32_t cycle = 0;
    if (clock_) clock_->cycle = 0;
    inflight_cnt_ = 0;

    while (any_stream_active()) {
      drain_sig_writes();
      drain_fence_reqs(tot);
      refresh_waiters();
      process_events(cycle);
      advance_streams(cycle);
      if (!any_stream_active()) break;

      if (force_wake_deadlock(cycle)) {
        std::fprintf(stderr, "WARN: lockstep deadlock guard woke blocked waves\n");
      }

      const int alive_w = count_alive_waves();
      const uint32_t nl = next_launch_horizon(cycle);
      if (inflight_cnt_ == 0) {
        // Fast-forward idle gaps when all GPUs are waiting for launch_at or pure blocking signals.
        if (alive_w == 0 && nl != INF32 && nl > cycle) {
          cycle = nl;
          if (clock_) clock_->advance_to(cycle);
          continue;
        }
        if (alive_w > 0 && (!events_.empty() || nl != INF32)) {
          const int ev_w = count_event_waiters();
          if (ev_w == alive_w) {
            bool all_pure_block = true;
            for (int w : waiters_) {
              const Wave& Ww = waves_[w];
              if (!Ww.done && Ww.ev_wait && Ww.ev_wake_t != INF32) { all_pure_block = false; break; }
            }
            if (all_pure_block) {
              const uint32_t nh = std::min(next_event_horizon(cycle), nl);
              if (nh != INF32 && nh > cycle) {
                cycle = nh;
                if (clock_) clock_->advance_to(cycle);
                continue;
              }
            }
          }
        }
      }

      uint32_t step = W;
      if (m4_requested) {
        const bool m4_dyn_block = has_pending_events() || !waiters_.empty() || m4_has_atomics();
        if (!m4_static_block && !m4_dyn_block) {
          step = (uint32_t)std::max(1.0, std::round((double)W * m4_mult));
          ++m4_fast_windows;
        } else {
          step = W;
          ++m4_exact_windows;
          ++m4_fallback_1x_events;
        }
      }
      if (nl != INF32 && nl > cycle && (nl - cycle) < step) step = std::max<uint32_t>(1u, nl - cycle);
      if (has_pending_events()) {
        step = exact_event_step(cycle, step, nl);
      }
      const uint32_t end = cycle + step;

#ifdef _OPENMP
#pragma omp parallel for schedule(guided)
#endif
      for (int x = 0; x < nx; ++x) run_window(x, cycle, end);
      drain_sdma_evs();

      nr.clear();
      for (int x = 0; x < nx; ++x) {
        XCtx& X = ctx_[x];
        const int g_id = x / c_.xcd_per_gpu;
        for (size_t i = 0; i < X.out.size(); ++i) {
          if (X.out[i].ctx_id != NO_CTX) {
            ++inflight_cnt_;
            ++gpu_inflight_[g_id];
          }
          nr.push_back(X.out[i]);
        }
        X.out.clear();
      }
      sort_reqs_by_gseq(nr);

      if (clock_) clock_->advance_to(end);
      if (!nr.empty() || inflight_cnt_ > 0) {
        mem_->advance(nr, end, done);
        ++tot.batches; tot.reqs += nr.size();
        for (const Done& d : done) apply_done(d, tot);
      }
      ++tot.windows;
      cycle = end;
      if (cycle > 2000000000u) { std::fprintf(stderr, "lockstep deadlock?\n"); std::exit(2); }
    }

    for (int drain_it = 0; drain_it < 8; ++drain_it) {
      mem_->advance(std::vector<MemReq>(), INF32, done);
      for (const Done& d : done) count_done(d, tot);
      if (mem_->pending() == 0) break;
    }

    for (auto& x : ctx_) {
      tot.insts += x.S.insts; tot.l1_hit += x.S.l1_hit; tot.l1_merge += x.S.l1_merge;
      tot.l1_miss += x.S.l1_miss; tot.l1_bypass += x.S.l1_bypass;
      tot.nt_reqs += x.S.nt_reqs; tot.smem_conflict_cycles += x.S.smem_conflict_cycles;
      tot.tlb_hit += x.S.tlb_hit; tot.tlb_miss += x.S.tlb_miss;
      tot.utcl1_hit += x.S.utcl1_hit; tot.utcl1_miss += x.S.utcl1_miss;
      tot.valu_insts += x.S.valu_insts; tot.sfu_insts += x.S.sfu_insts;
      tot.mfma_insts += x.S.mfma_insts; tot.salu_insts += x.S.salu_insts;
      tot.smem_insts += x.S.smem_insts; tot.lds_insts += x.S.lds_insts;
      tot.lds_atomic_insts += x.S.lds_atomic_insts;
      tot.vmem_insts += x.S.vmem_insts; tot.atomic_insts += x.S.atomic_insts;
      tot.barrier_insts += x.S.barrier_insts;
      tot.total_flops += x.S.total_flops; tot.mfma_busy_cycles += x.S.mfma_busy_cycles;
      tot.mfma_fp16_cyc += x.S.mfma_fp16_cyc; tot.mfma_bf16_cyc += x.S.mfma_bf16_cyc;
      tot.mfma_fp8_cyc += x.S.mfma_fp8_cyc; tot.mfma_fp4_cyc += x.S.mfma_fp4_cyc;
      tot.stall_vmcnt += x.S.stall_vmcnt; tot.stall_vscnt += x.S.stall_vscnt;
      tot.stall_lgkm += x.S.stall_lgkm; tot.stall_barrier += x.S.stall_barrier;
      tot.stall_dep += x.S.stall_dep; tot.stall_waw += x.S.stall_waw;
      tot.stall_pipe += x.S.stall_pipe; tot.stall_mshr += x.S.stall_mshr;
      tot.stall_vmemq += x.S.stall_vmemq; tot.stall_rf_bank += x.S.stall_rf_bank;
      tot.stall_oc_full += x.S.stall_oc_full; tot.stall_ifetch += x.S.stall_ifetch;
      tot.stall_event += x.S.stall_event; tot.ev_waits += x.S.ev_waits;
      tot.sdma_ops += x.S.sdma_ops; tot.sdma_bytes += x.S.sdma_bytes;
      tot.sdma_src_read_lines += x.S.sdma_src_read_lines;
      tot.sdma_src_read_reqs += x.S.sdma_src_read_reqs;
      tot.dom_xgmi_reqs += x.S.dom_xgmi_reqs; tot.dom_rdma_reqs += x.S.dom_rdma_reqs;
      tot.dom_host_reqs += x.S.dom_host_reqs;
      tot.dom_rdma_bytes += x.S.dom_rdma_bytes; tot.dom_host_bytes += x.S.dom_host_bytes;
      tot.sdma_stall_cycles += x.S.sdma_stall_cycles;
      tot.sdma_ctrl_cycles += x.S.sdma_ctrl_cycles; tot.sdma_sched_cycles += x.S.sdma_sched_cycles;
      tot.sdma_copy_cycles += x.S.sdma_copy_cycles; tot.sdma_sync_cycles += x.S.sdma_sync_cycles;
      tot.sdma_bcst_ops += x.S.sdma_bcst_ops; tot.sdma_atomic_ops += x.S.sdma_atomic_ops;
      tot.signal_writes += x.S.signal_writes; tot.atomic_if_reqs += x.S.atomic_if_reqs;
      tot.atomic_downgraded += x.S.atomic_downgraded; tot.atomic_unsupported += x.S.atomic_unsupported;
      tot.fence_insts += x.S.fence_insts;
      tot.stall_fence += x.S.stall_fence;
      tot.rf_bank_conflicts += x.S.rf_bank_conflicts; tot.wb_bank_conflicts += x.S.wb_bank_conflicts;
      tot.oc_dispatched += x.S.oc_dispatched;
      tot.sqc_hit += x.S.sqc_hit; tot.sqc_miss += x.S.sqc_miss; tot.sqc_pf += x.S.sqc_pf;
      tot.sl1_hit += x.S.sl1_hit; tot.sl1_miss += x.S.sl1_miss;
      tot.simt_div_branches += x.S.simt_div_branches;
      tot.branches_taken += x.S.branches_taken; tot.branches_not_taken += x.S.branches_not_taken;
      tot.dyn_addr_replayed += x.S.dyn_addr_replayed; tot.dyn_addr_wraps += x.S.dyn_addr_wraps;
      tot.dyn_addr_unique += x.S.dyn_addr_unique; tot.ctas_completed += x.S.ctas_completed;
      tot.gather_vmem_insts += x.S.gather_vmem_insts; tot.addrtable_hits += x.S.addrtable_hits;
    }
    tot.ev_wakes += ev_stats_.ev_wakes;
    tot.ev_timeouts += ev_stats_.ev_timeouts;
    tot.ev_polls += ev_stats_.ev_polls;
    tot.signal_writes += ev_stats_.signal_writes;
    tot.tickets_claimed += ev_stats_.tickets_claimed;
    tot.tiles_claimed += ev_stats_.tiles_claimed;
    tot.deadlock_guard_wakes += ev_stats_.deadlock_guard_wakes;
    tot.wave_finish = finish_;
    tot.gpu_finish.assign((size_t)ng, 0u);
    uint32_t mx = 0;
    for (int g = 0; g < ng; ++g) {
      tot.gpu_finish[g] = streams[g].last_end_t;
      if (streams[g].last_end_t > mx) mx = streams[g].last_end_t;
    }
    tot.cycles = (uint64_t)mx;
    if (c_.cal.pwr.enabled && c_.tdp_watts > 0.0 && mx > 0) {
      const double f_ghz = dvfs_window_freq_ghz(
          c_, (uint64_t)mx,
          tot.mfma_fp16_cyc, tot.mfma_bf16_cyc, tot.mfma_fp8_cyc, tot.mfma_fp4_cyc,
          tot.mfma_busy_cycles, tot.valu_insts, tot.hbm, tot.insts);
      tot.dyn_time_ns = (double)mx / f_ghz;
    }
    lockstep_mode_ = false;
    if (c_.steady_early_stop) {
      Layer2Disclosure d;
      d.policy = "M1";
      d.code = "l1.accel.m1_skipped_comm_sync";
      d.kind = "fallback";
      d.fallback_triggered = true;
      d.skip_reason = (ng > 1) ? "multi_gpu_lockstep" : "lockstep_program";
      d.source = "hsim_core.steady_state_controller";
      d.summary = "M1 steady-state early stop disabled in lockstep mode (" + d.skip_reason + ")";
      tot.layer2_disclosures.push_back(std::move(d));
    }
    if (m4_requested) {
      Layer2Disclosure d;
      d.policy = "M4";
      d.source = "hsim_core.fast_window_controller";
      d.has_m4_metrics = true;
      d.fast_window_mult = m4_mult;
      d.fast_windows = m4_fast_windows;
      d.exact_windows = m4_exact_windows;
      d.fallback_to_1x_events = m4_fallback_1x_events;
      d.fallback_triggered = (m4_fallback_1x_events > 0 || m4_static_block);
      d.code = d.fallback_triggered ? "l1.accel.m4_fast_window_fallback_1x" : "l1.accel.m4_fast_window";
      d.kind = (m4_fast_windows > 0) ? "approximation" : "fallback";
      d.summary = "M4 fast-window mult=" + std::to_string(m4_mult) +
                  " fast_windows=" + std::to_string(m4_fast_windows) +
                  " exact_windows=" + std::to_string(m4_exact_windows) +
                  " fallback_to_1x_events=" + std::to_string(m4_fallback_1x_events);
      tot.layer2_disclosures.push_back(std::move(d));
    }
    res.wake_flows = wake_flows_;
    res.phases = merge_phases();
    res.total = std::move(tot);
    return res;
  }

  // Multi-stream concurrent lockstep scheduler (P1: STREAM / KERNEL / EVENT_RECORD / EVENT_WAIT).
  // Distinct streams on the same GPU share CUs/L1/L2/HBM/fabric simultaneously on one global clock;
  // cross-stream dependencies are enforced causally via recorded/waited event completion cycles.
  LockstepResult run_lockstep_multistream(const std::vector<KernelDispatch>& kernels, LockstepResult res) {
    const int K = (int)kernels.size();
    const int ng = c_.sim_gpus();
    const int nx = c_.n_xcd();

    std::vector<int> k_wg_size(K, 1), k_wgs_per_cu(K, 1);
    std::vector<std::vector<std::vector<int>>> k_xcd_queues(K, std::vector<std::vector<int>>(nx));
    lockstep_grids_.assign(K, nullptr);
    bool any_coarse = false;
    int max_wg_size = 1;
    for (int k = 0; k < K; ++k) {
      const auto& grid = kernels[k].grid;
      lockstep_grids_[k] = &grid;
      for (size_t gi = 0; gi < grid.size(); ++gi) {
        if (grid[gi].granularity_coarse) any_coarse = true;
        if (grid[gi].empty_waves()) {
          std::fprintf(stderr, "ERROR: lockstep kernel[%d].grid[%zu] has 0 waves\n", k, gi);
          std::exit(1);
        }
        for (size_t wi = 0; wi < grid[gi].num_waves(); ++wi) {
          const auto& tr = grid[gi].wave_insts(wi);
          if (tr.empty() || tr.back().op != OP_EXIT) {
            std::fprintf(stderr, "ERROR: lockstep kernel[%d].grid[%zu].wave[%zu] missing OP_EXIT\n", k, gi, wi);
            std::exit(1);
          }
        }
      }
      compute_grid_occupancy(grid, k_wg_size[k], k_wgs_per_cu[k]);
      if (k_wg_size[k] > max_wg_size) max_wg_size = k_wg_size[k];
      if ((int)lockstep_local_cta_ids_.size() < K) lockstep_local_cta_ids_.resize(K);
      lockstep_local_cta_ids_[k].assign(grid.size(), 0u);
      int rr = 0;
      std::vector<int> gpu_rr(ng, 0);
      std::vector<uint32_t> gpu_local_cta(ng, 0u);
      for (int i = 0; i < (int)grid.size(); ++i) {
        const Workgroup& wg = grid[i];
        int x = 0;
        if (wg.target_gpu >= 0) {
          int g = wg.target_gpu % ng;
          lockstep_local_cta_ids_[k][(size_t)i] = gpu_local_cta[(size_t)g]++;
          int lx = (wg.target_xcd >= 0) ? (wg.target_xcd % c_.xcd_per_gpu) : (gpu_rr[g]++ % c_.xcd_per_gpu);
          x = g * c_.xcd_per_gpu + lx;
        } else {
          lockstep_local_cta_ids_[k][(size_t)i] = (uint32_t)i;
          x = rr++ % nx;
        }
        k_xcd_queues[k][x].push_back(i);
      }
    }
    max_wg_size = std::max(1, std::min(max_wg_size, c_.waves_per_cu));
    const int uni_wgs_per_cu = std::max(1, std::min(16, c_.waves_per_cu / max_wg_size));

    // Build ordered stream lists preserving kernel appearance order.
    std::vector<std::string> stream_names;
    std::unordered_map<std::string, int> stream_to_idx;
    std::vector<std::vector<int>> stream_kernels;
    for (int k = 0; k < K; ++k) {
      const std::string& sn = kernels[k].stream.empty() ? std::string("default") : kernels[k].stream;
      auto it = stream_to_idx.find(sn);
      int si = 0;
      if (it == stream_to_idx.end()) {
        si = (int)stream_names.size();
        stream_to_idx[sn] = si;
        stream_names.push_back(sn);
        stream_kernels.emplace_back();
      } else {
        si = it->second;
      }
      stream_kernels[(size_t)si].push_back(k);
    }
    const int S = (int)stream_names.size();

    // Upfront static liveness proof for the stream + event dependency graph:
    // simulate exact per-stream cursor advancement under record_events/wait_events
    // so cycles or unrecorded wait_events fail immediately with exact diagnostics.
    {
      std::vector<size_t> sim_pos((size_t)S, 0);
      std::unordered_set<std::string> sim_rec;
      bool prog = true;
      while (prog) {
        prog = false;
        for (int s = 0; s < S; ++s) {
          if (sim_pos[(size_t)s] >= stream_kernels[(size_t)s].size()) continue;
          const int k = stream_kernels[(size_t)s][sim_pos[(size_t)s]];
          bool ready = true;
          for (const auto& ev : kernels[k].wait_events) {
            if (sim_rec.find(ev) == sim_rec.end()) { ready = false; break; }
          }
          if (ready) {
            for (const auto& ev : kernels[k].record_events) sim_rec.insert(ev);
            ++sim_pos[(size_t)s];
            prog = true;
          }
        }
      }
      bool stuck = false;
      for (int s = 0; s < S; ++s) {
        if (sim_pos[(size_t)s] < stream_kernels[(size_t)s].size()) {
          if (!stuck) {
            std::fprintf(stderr, "ERROR: multi-stream lockstep event DAG deadlock (cycle or unrecorded wait_event):\n");
            stuck = true;
          }
          const int k = stream_kernels[(size_t)s][sim_pos[(size_t)s]];
          std::fprintf(stderr, "  stream='%s' stuck at pos=%zu kernel[%d]='%s' waiting for:",
                       stream_names[(size_t)s].c_str(), sim_pos[(size_t)s], k, kernels[k].name.c_str());
          for (const auto& ev : kernels[k].wait_events) {
            if (sim_rec.find(ev) == sim_rec.end()) std::fprintf(stderr, " '%s'", ev.c_str());
          }
          std::fprintf(stderr, "\n");
        }
      }
      if (stuck) std::exit(2);
    }

    lockstep_mode_ = true;
    multi_stream_mode_ = true;
    grid_mode_ = true;
    nw_ = c_.n_waves();
    init_hw_state();
    k_wgs_per_cu_ms_ = k_wgs_per_cu;
    coarse_granularity_ = any_coarse;
    wgs_stride_ = uni_wgs_per_cu;
    wgs_.assign((size_t)c_.n_cu() * (size_t)wgs_stride_, WgState{});
    for (int cu = 0; cu < c_.n_cu(); ++cu) {
      cu_alive_[cu] = 0;
      cu_occ_used_[cu] = 0u;
      for (int slot = 0; slot < wgs_stride_; ++slot) {
        WgState& wg = wgs_[(size_t)cu * (size_t)wgs_stride_ + (size_t)slot];
        wg.size = 0; wg.alive = 0; wg.arrived = 0; wg.kernel_idx = -1; wg.occ_cost = 0u;
        wg.base_w = cu * c_.waves_per_cu + slot * max_wg_size;
      }
    }
    for (int i = 0; i < nw_; ++i) waves_[i].done = true;

    ctx_.assign(nx, XCtx());
    for (int x = 0; x < nx; ++x) {
      if (c_.tlb_en)
        ctx_[x].tlb.assign((size_t)c_.tlb_sets * c_.tlb_ways, CacheLine{NO_TAG, 0, 0});
      ctx_[x].k_alive_ctas.assign(K, 0);
      ctx_[x].k_max_finish.assign(K, 0u);
      ctx_[x].ms_stream_queues.assign((size_t)S, {});
      ctx_[x].ms_rr_cursor = 0;
      ctx_[x].ms_queued_total = 0;
    }

    gpu_cur_k_.assign(ng, 0);
    gpu_ev_wait_spans_.assign(ng, {});
    gpu_wg_size_.assign(ng, max_wg_size);
    gpu_wgs_per_cu_.assign(ng, uni_wgs_per_cu);
    gpu_inflight_.assign(ng, 0ull);
    gpu_l2_hit_.assign(ng, 0ull);
    gpu_ic_hit_.assign(ng, 0ull);
    gpu_hbm_.assign(ng, 0ull);
    gpu_remote_.assign(ng, 0ull);

    struct GpuStreamSnap {
      uint64_t insts = 0, mfma = 0, ev = 0, fence = 0, vmcnt = 0;
      uint64_t l1_hit = 0, l1_miss = 0, l2_hit = 0, ic_hit = 0, hbm = 0, remote = 0, ctas = 0;
      uint64_t tx_bytes = 0, queue_cycles = 0;
    };
    struct StreamState {
      size_t pos = 0;
      int active_k = -1;
      bool waiting_launch = false;
      bool waiting_event = false;
      uint32_t launch_at = 0;
      uint32_t k_start_t = 0;
      uint32_t k_launch_ovh = 0;
      uint32_t last_end_t = 0;
      GpuStreamSnap snap;
    };
    for (int k = 0; k < K; ++k) {
      const auto& v = kernels[k].arrival_offset_cyc_by_gpu;
      if (!v.empty() && (int)v.size() < ng) {
        std::fprintf(stderr, "WARN: lockstep dual-stream kernel[%d] arrival_offset_cyc_by_gpu len=%zu < gpus=%d; missing ranks default to 0\n",
                     k, v.size(), ng);
      }
    }
    auto goff = [&](int k, int g) -> uint32_t {
      if (k < 0 || k >= K) return 0u;
      const auto& v = kernels[k].arrival_offset_cyc_by_gpu;
      return (g >= 0 && (size_t)g < v.size()) ? v[(size_t)g] : 0u;
    };
    auto add_cyc_sat = [](uint64_t a, uint64_t b, uint64_t c = 0ull) -> uint32_t {
      const uint64_t s = a + b + c;
      return (uint32_t)std::min<uint64_t>(s, (uint64_t)INF32 - 1u);
    };

    std::vector<std::vector<StreamState>> gs((size_t)ng, std::vector<StreamState>((size_t)S));
    std::vector<std::unordered_map<std::string, uint32_t>> ev_done_t((size_t)ng);
    std::vector<uint32_t> gpu_last_end((size_t)ng, 0u);
    lockstep_pending_launches_.assign((size_t)ng, 0u);

    auto take_snap = [&](int g) -> GpuStreamSnap {
      GpuStreamSnap s;
      const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
      for (int x = x0; x < x1; ++x) {
        const Stats& xs = ctx_[x].S;
        s.insts += xs.insts;
        s.mfma += xs.mfma_busy_cycles;
        s.ev += xs.stall_event;
        s.fence += xs.stall_fence;
        s.vmcnt += xs.stall_vmcnt;
        s.l1_hit += xs.l1_hit;
        s.l1_miss += xs.l1_miss;
        s.ctas += xs.ctas_completed;
      }
      s.l2_hit = gpu_l2_hit_[g];
      s.ic_hit = gpu_ic_hit_[g];
      s.hbm = gpu_hbm_[g];
      s.remote = gpu_remote_[g];
      if (mem_) {
        if (const auto* gfc = mem_->gpu_fabric_counters(); gfc && (size_t)g < gfc->size()) {
          s.tx_bytes = (*gfc)[(size_t)g].tx_bytes;
          s.queue_cycles = (*gfc)[(size_t)g].queue_cycles;
        }
      }
      return s;
    };

    auto active_streams_on_gpu = [&](int g) -> int {
      int cnt = 0;
      for (int s = 0; s < S; ++s)
        if (gs[(size_t)g][(size_t)s].active_k >= 0) ++cnt;
      return cnt;
    };

    auto schedule_next_on_stream = [&](int g, int s, uint32_t prev_end_t) {
      StreamState& st = gs[(size_t)g][(size_t)s];
      if (st.pos >= stream_kernels[(size_t)s].size()) {
        st.waiting_launch = false;
        st.waiting_event = false;
        return;
      }
      const int k = stream_kernels[(size_t)s][st.pos];
      uint32_t dep_t = prev_end_t;
      bool all_ready = true;
      for (const auto& ev : kernels[k].wait_events) {
        auto it = ev_done_t[(size_t)g].find(ev);
        if (it == ev_done_t[(size_t)g].end()) {
          all_ready = false;
          break;
        }
        if (it->second > dep_t) dep_t = it->second;
      }
      if (!all_ready) {
        st.waiting_launch = false;
        st.waiting_event = true;
        return;
      }
      const bool is_first_unblocked = (st.pos == 0 && kernels[k].wait_events.empty());
      const uint32_t sdelay = is_first_unblocked ? kernels[k].start_delay_cyc : 0u;
      const uint32_t lcyc = is_first_unblocked
                                ? ((kernels[k].launch_cyc > 0) ? (uint32_t)kernels[k].launch_cyc : 0u)
                                : (uint32_t)((kernels[k].launch_cyc >= 0) ? kernels[k].launch_cyc : c_.launch_cyc);
      st.waiting_event = false;
      st.waiting_launch = true;
      st.k_launch_ovh = lcyc;
      st.launch_at = add_cyc_sat(dep_t, (uint64_t)sdelay + (uint64_t)lcyc, goff(k, g));
    };

    for (int g = 0; g < ng; ++g) {
      for (int s = 0; s < S; ++s) {
        schedule_next_on_stream(g, s, 0u);
      }
    }

    res.records.resize((size_t)K * (size_t)ng);
    std::vector<int> k_done_gpus((size_t)K, 0);
    std::vector<uint32_t> k_max_end((size_t)K, 0u);
    int k_completed_count = 0;
    auto record_gpu_k = [&](int g, int s, int k, uint32_t end_t) {
      const StreamState& st = gs[(size_t)g][(size_t)s];
      const GpuStreamSnap now_s = take_snap(g);
      const GpuStreamSnap& s0 = st.snap;
      KernelGpuRecord rec;
      rec.kernel_idx = k;
      rec.gpu_id = g;
      rec.stream = kernels[k].stream;
      rec.start_cycle = st.k_start_t;
      rec.end_cycle = end_t;
      rec.launch_overhead_cycles = st.k_launch_ovh;
      rec.arrival_offset_cycles = goff(k, g);
      rec.insts = now_s.insts - s0.insts;
      rec.mfma_busy_cycles = now_s.mfma - s0.mfma;
      rec.stall_event = now_s.ev - s0.ev;
      rec.stall_event_wall = sum_gpu_ev_wait_wall(
          g, k, rec.start_cycle, rec.end_cycle, &rec.ev_wait_start_cycle, &rec.ev_wait_end_cycle);
      rec.stall_fence = now_s.fence - s0.fence;
      rec.stall_vmcnt = now_s.vmcnt - s0.vmcnt;
      rec.l1_hit = now_s.l1_hit - s0.l1_hit;
      rec.l1_miss = now_s.l1_miss - s0.l1_miss;
      rec.l2_hit = now_s.l2_hit - s0.l2_hit;
      rec.ic_hit = now_s.ic_hit - s0.ic_hit;
      rec.hbm = now_s.hbm - s0.hbm;
      rec.remote = now_s.remote - s0.remote;
      rec.ctas_completed = now_s.ctas - s0.ctas;
      rec.tx_bytes = now_s.tx_bytes - s0.tx_bytes;
      rec.queue_cycles = now_s.queue_cycles - s0.queue_cycles;
      if (mem_) {
        if (const auto* gfc = mem_->gpu_fabric_counters(); gfc && (size_t)g < gfc->size()) {
          const auto& gf = (*gfc)[(size_t)g];
          const uint32_t w_first = gf.win_first_io_cycle;
          const uint32_t w_last = gf.win_last_io_cycle;
          if (rec.tx_bytes > 0 && w_first != INF32) {
            rec.first_io_cycle = std::max(rec.start_cycle, w_first);
            rec.last_io_cycle = std::min(rec.end_cycle, std::max(rec.first_io_cycle, w_last));
          }
        }
      }
      res.records[(size_t)k * (size_t)ng + (size_t)g] = rec;
      if (k >= 1) {
        res.cross_kernel_l2_hits += rec.l2_hit;
        res.cross_kernel_ic_hits += rec.ic_hit;
      }
      if (end_t > gpu_last_end[(size_t)g]) gpu_last_end[(size_t)g] = end_t;
      if (k >= 0 && k < K) {
        if (end_t > k_max_end[(size_t)k]) k_max_end[(size_t)k] = end_t;
        if (++k_done_gpus[(size_t)k] == ng) {
          ++k_completed_count;
          std::fprintf(stderr, "[lockstep] %d/%d %s cycle=%u\n",
                       k_completed_count, K, kernels[(size_t)k].name.c_str(), k_max_end[(size_t)k]);
          std::fflush(stderr);
        }
      }
    };

    auto launch_gpu_stream_k = [&](int g, int s, int k, uint32_t t) -> size_t {
      StreamState& st = gs[(size_t)g][(size_t)s];
      // Only invalidate L1 / reset GPU IO window when no other stream currently holds live waves on this GPU.
      if (active_streams_on_gpu(g) == 0) {
        if (kernels[k].flush_l1) {
          const int cu0 = g * c_.cus_per_gpu(), cu1 = cu0 + c_.cus_per_gpu();
          for (int cu = cu0; cu < cu1; ++cu) l1_invalidate_cu(cu);
        }
        if (mem_) mem_->reset_gpu_io_window(g);
      }
      gpu_cur_k_[g] = k;
      st.snap = take_snap(g);
      st.active_k = k;
      st.k_start_t = t;
      st.waiting_launch = false;
      st.waiting_event = false;
      size_t total_ctas = 0;
      const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
      for (int x = x0; x < x1; ++x) {
        const auto& q = k_xcd_queues[k][x];
        ctx_[x].k_alive_ctas[(size_t)k] += (int)q.size();
        ctx_[x].k_max_finish[(size_t)k] = t;
        auto& sq = ctx_[x].ms_stream_queues[(size_t)s];
        for (int cta_id : q) sq.push_back(XCtx::MsCta{k, cta_id});
        ctx_[x].ms_queued_total += q.size();
        total_ctas += q.size();
        dispatch_xcd_ctas(x, t);
      }
      return total_ctas;
    };

    auto update_pending_flags = [&]() {
      for (int g = 0; g < ng; ++g) {
        uint8_t pend = 0u;
        for (int s = 0; s < S; ++s) {
          const StreamState& st = gs[(size_t)g][(size_t)s];
          // Only streams actively scheduled to launch (not blocked on waiting_event) count as pending launches.
          if (st.active_k < 0 && st.waiting_launch) { pend = 1u; break; }
        }
        lockstep_pending_launches_[(size_t)g] = pend;
      }
    };

    auto advance_streams = [&](uint32_t now_cyc) {
      bool progress = true;
      while (progress) {
        progress = false;
        for (int g = 0; g < ng; ++g) {
          const int x0 = g * c_.xcd_per_gpu, x1 = x0 + c_.xcd_per_gpu;
          // 1. Check completion of active kernels across streams.
          for (int s = 0; s < S; ++s) {
            StreamState& st = gs[(size_t)g][(size_t)s];
            if (st.active_k < 0) continue;
            const int k = st.active_k;
            int rem_ctas = 0;
            uint32_t max_fin = st.k_start_t;
            for (int x = x0; x < x1; ++x) {
              rem_ctas += ctx_[x].k_alive_ctas[(size_t)k];
              if (ctx_[x].k_max_finish[(size_t)k] > max_fin) max_fin = ctx_[x].k_max_finish[(size_t)k];
            }
            const bool is_last_active = (active_streams_on_gpu(g) == 1);
            bool k_done = (rem_ctas == 0) && (sdma_free_at(g) <= now_cyc) &&
                          (!is_last_active || gpu_inflight_[g] == 0);
            if (k_done) {
              const uint32_t end_t = std::max(st.k_start_t, max_fin);
              record_gpu_k(g, s, k, end_t);
              for (const auto& ev : kernels[k].record_events) {
                auto& slot = ev_done_t[(size_t)g][ev];
                if (end_t > slot) slot = end_t;
              }
              st.active_k = -1;
              st.last_end_t = end_t;
              ++st.pos;
              schedule_next_on_stream(g, s, end_t);
              // Wake any sibling stream on GPU g blocked on newly recorded events.
              for (int s2 = 0; s2 < S; ++s2) {
                if (s2 != s && gs[(size_t)g][(size_t)s2].waiting_event) {
                  schedule_next_on_stream(g, s2, gs[(size_t)g][(size_t)s2].last_end_t);
                }
              }
              progress = true;
            }
          }
          // 2. Launch due ready kernels across streams.
          for (int s = 0; s < S; ++s) {
            StreamState& st = gs[(size_t)g][(size_t)s];
            if (st.active_k < 0 && st.waiting_launch && now_cyc >= st.launch_at) {
              const int k = stream_kernels[(size_t)s][st.pos];
              const uint32_t lt = st.launch_at;
              const size_t nctas = launch_gpu_stream_k(g, s, k, lt);
              progress = true;
              if (nctas == 0) {
                record_gpu_k(g, s, k, lt);
                for (const auto& ev : kernels[k].record_events) {
                  auto& slot = ev_done_t[(size_t)g][ev];
                  if (lt > slot) slot = lt;
                }
                st.active_k = -1;
                st.last_end_t = lt;
                ++st.pos;
                schedule_next_on_stream(g, s, lt);
                for (int s2 = 0; s2 < S; ++s2) {
                  if (s2 != s && gs[(size_t)g][(size_t)s2].waiting_event) {
                    schedule_next_on_stream(g, s2, gs[(size_t)g][(size_t)s2].last_end_t);
                  }
                }
              }
            }
          }
        }
      }
      update_pending_flags();
    };

    auto next_launch_horizon = [&](uint32_t now_cyc) -> uint32_t {
      uint32_t h = INF32;
      for (int g = 0; g < ng; ++g) {
        for (int s = 0; s < S; ++s) {
          const StreamState& st = gs[(size_t)g][(size_t)s];
          if (st.active_k < 0 && st.waiting_launch && st.launch_at > now_cyc && st.launch_at < h)
            h = st.launch_at;
        }
      }
      return h;
    };

    auto any_stream_active = [&]() -> bool {
      for (int g = 0; g < ng; ++g)
        for (int s = 0; s < S; ++s)
          if (gs[(size_t)g][(size_t)s].pos < stream_kernels[(size_t)s].size()) return true;
      return false;
    };

    auto count_alive_waves = [&]() -> int {
      int a = 0;
      for (int x = 0; x < nx; ++x) {
        a += ctx_[x].alive;
        if (ctx_[x].ms_queued_total > 0) a += 1;
      }
      return a;
    };

    const uint32_t W = (uint32_t)c_.eff_window();
    Stats tot;
    std::vector<MemReq> nr;
    std::vector<Done> done;
    uint32_t cycle = 0;
    if (clock_) clock_->cycle = 0;
    inflight_cnt_ = 0;

    while (any_stream_active()) {
      drain_sig_writes();
      drain_fence_reqs(tot);
      refresh_waiters();
      process_events(cycle);
      advance_streams(cycle);
      if (!any_stream_active()) break;

      if (force_wake_deadlock(cycle)) {
        std::fprintf(stderr, "WARN: multi-stream lockstep deadlock guard woke blocked waves\n");
      }

      const int alive_w = count_alive_waves();
      const uint32_t nl = next_launch_horizon(cycle);
      if (inflight_cnt_ == 0 && alive_w == 0) {
        uint32_t wake_h = nl;
        for (int g = 0; g < ng; ++g) {
          if (active_streams_on_gpu(g) > 0) {
            const uint32_t sf = sdma_free_at(g);
            if (sf > cycle && sf < wake_h) wake_h = sf;
          }
        }
        if (!events_.empty()) {
          const uint32_t eh = next_event_horizon(cycle);
          if (eh > cycle && eh < wake_h) wake_h = eh;
        }
        if (wake_h != INF32 && wake_h > cycle) {
          cycle = wake_h;
          if (clock_) clock_->advance_to(cycle);
          continue;
        }
        if (events_.empty()) {
          std::fprintf(stderr, "ERROR: multi-stream lockstep runtime deadlock (no alive waves/inflight/launches/events) at cycle=%u:\n", cycle);
          for (int g = 0; g < ng; ++g) {
            for (int s = 0; s < S; ++s) {
              const StreamState& st = gs[(size_t)g][(size_t)s];
              if (st.pos < stream_kernels[(size_t)s].size()) {
                const int k = stream_kernels[(size_t)s][st.pos];
                std::fprintf(stderr, "  gpu=%d stream='%s' pos=%zu/%zu kernel[%d]='%s' active_k=%d wait_ev=%d wait_launch=%d\n",
                             g, stream_names[(size_t)s].c_str(), st.pos, stream_kernels[(size_t)s].size(),
                             k, kernels[k].name.c_str(), st.active_k, (int)st.waiting_event, (int)st.waiting_launch);
              }
            }
          }
          std::exit(2);
        }
      }

      uint32_t step = W;
      if (nl != INF32 && nl > cycle && (nl - cycle) < step) step = std::max<uint32_t>(1u, nl - cycle);
      if (has_pending_events()) {
        step = exact_event_step(cycle, step, nl);
      }
      const uint32_t end = cycle + step;

#ifdef _OPENMP
#pragma omp parallel for schedule(guided)
#endif
      for (int x = 0; x < nx; ++x) run_window(x, cycle, end);
      drain_sdma_evs();

      nr.clear();
      for (int x = 0; x < nx; ++x) {
        XCtx& X = ctx_[x];
        const int g_id = x / c_.xcd_per_gpu;
        for (size_t i = 0; i < X.out.size(); ++i) {
          if (X.out[i].ctx_id != NO_CTX) {
            ++inflight_cnt_;
            ++gpu_inflight_[g_id];
          }
          nr.push_back(X.out[i]);
        }
        X.out.clear();
      }
      sort_reqs_by_gseq(nr);

      if (clock_) clock_->advance_to(end);
      if (!nr.empty() || inflight_cnt_ > 0) {
        mem_->advance(nr, end, done);
        ++tot.batches; tot.reqs += nr.size();
        for (const Done& d : done) apply_done(d, tot);
      }
      ++tot.windows;
      cycle = end;
      if (cycle > 2000000000u) { std::fprintf(stderr, "multi-stream lockstep deadlock?\n"); std::exit(2); }
    }

    for (int drain_it = 0; drain_it < 8; ++drain_it) {
      mem_->advance(std::vector<MemReq>(), INF32, done);
      for (const Done& d : done) count_done(d, tot);
      if (mem_->pending() == 0) break;
    }

    for (auto& x : ctx_) {
      tot.insts += x.S.insts; tot.l1_hit += x.S.l1_hit; tot.l1_merge += x.S.l1_merge;
      tot.l1_miss += x.S.l1_miss; tot.l1_bypass += x.S.l1_bypass;
      tot.nt_reqs += x.S.nt_reqs; tot.smem_conflict_cycles += x.S.smem_conflict_cycles;
      tot.tlb_hit += x.S.tlb_hit; tot.tlb_miss += x.S.tlb_miss;
      tot.utcl1_hit += x.S.utcl1_hit; tot.utcl1_miss += x.S.utcl1_miss;
      tot.valu_insts += x.S.valu_insts; tot.sfu_insts += x.S.sfu_insts;
      tot.mfma_insts += x.S.mfma_insts; tot.salu_insts += x.S.salu_insts;
      tot.smem_insts += x.S.smem_insts; tot.lds_insts += x.S.lds_insts;
      tot.lds_atomic_insts += x.S.lds_atomic_insts;
      tot.vmem_insts += x.S.vmem_insts; tot.atomic_insts += x.S.atomic_insts;
      tot.barrier_insts += x.S.barrier_insts;
      tot.total_flops += x.S.total_flops; tot.mfma_busy_cycles += x.S.mfma_busy_cycles;
      tot.mfma_fp16_cyc += x.S.mfma_fp16_cyc; tot.mfma_bf16_cyc += x.S.mfma_bf16_cyc;
      tot.mfma_fp8_cyc += x.S.mfma_fp8_cyc; tot.mfma_fp4_cyc += x.S.mfma_fp4_cyc;
      tot.stall_vmcnt += x.S.stall_vmcnt; tot.stall_vscnt += x.S.stall_vscnt;
      tot.stall_lgkm += x.S.stall_lgkm; tot.stall_barrier += x.S.stall_barrier;
      tot.stall_dep += x.S.stall_dep; tot.stall_waw += x.S.stall_waw;
      tot.stall_pipe += x.S.stall_pipe; tot.stall_mshr += x.S.stall_mshr;
      tot.stall_vmemq += x.S.stall_vmemq; tot.stall_rf_bank += x.S.stall_rf_bank;
      tot.stall_oc_full += x.S.stall_oc_full; tot.stall_ifetch += x.S.stall_ifetch;
      tot.stall_event += x.S.stall_event; tot.ev_waits += x.S.ev_waits;
      tot.sdma_ops += x.S.sdma_ops; tot.sdma_bytes += x.S.sdma_bytes;
      tot.sdma_src_read_lines += x.S.sdma_src_read_lines;
      tot.sdma_src_read_reqs += x.S.sdma_src_read_reqs;
      tot.dom_xgmi_reqs += x.S.dom_xgmi_reqs; tot.dom_rdma_reqs += x.S.dom_rdma_reqs;
      tot.dom_host_reqs += x.S.dom_host_reqs;
      tot.dom_rdma_bytes += x.S.dom_rdma_bytes; tot.dom_host_bytes += x.S.dom_host_bytes;
      tot.sdma_stall_cycles += x.S.sdma_stall_cycles;
      tot.sdma_ctrl_cycles += x.S.sdma_ctrl_cycles; tot.sdma_sched_cycles += x.S.sdma_sched_cycles;
      tot.sdma_copy_cycles += x.S.sdma_copy_cycles; tot.sdma_sync_cycles += x.S.sdma_sync_cycles;
      tot.sdma_bcst_ops += x.S.sdma_bcst_ops; tot.sdma_atomic_ops += x.S.sdma_atomic_ops;
      tot.signal_writes += x.S.signal_writes; tot.atomic_if_reqs += x.S.atomic_if_reqs;
      tot.atomic_downgraded += x.S.atomic_downgraded; tot.atomic_unsupported += x.S.atomic_unsupported;
      tot.fence_insts += x.S.fence_insts; tot.stall_fence += x.S.stall_fence;
      tot.rf_bank_conflicts += x.S.rf_bank_conflicts; tot.wb_bank_conflicts += x.S.wb_bank_conflicts;
      tot.oc_dispatched += x.S.oc_dispatched;
      tot.sqc_hit += x.S.sqc_hit; tot.sqc_miss += x.S.sqc_miss; tot.sqc_pf += x.S.sqc_pf;
      tot.sl1_hit += x.S.sl1_hit; tot.sl1_miss += x.S.sl1_miss;
      tot.simt_div_branches += x.S.simt_div_branches;
      tot.branches_taken += x.S.branches_taken; tot.branches_not_taken += x.S.branches_not_taken;
      tot.dyn_addr_replayed += x.S.dyn_addr_replayed; tot.dyn_addr_wraps += x.S.dyn_addr_wraps;
      tot.dyn_addr_unique += x.S.dyn_addr_unique; tot.ctas_completed += x.S.ctas_completed;
      tot.gather_vmem_insts += x.S.gather_vmem_insts; tot.addrtable_hits += x.S.addrtable_hits;
    }
    tot.ev_wakes += ev_stats_.ev_wakes;
    tot.ev_timeouts += ev_stats_.ev_timeouts;
    tot.ev_polls += ev_stats_.ev_polls;
    tot.signal_writes += ev_stats_.signal_writes;
    tot.tickets_claimed += ev_stats_.tickets_claimed;
    tot.tiles_claimed += ev_stats_.tiles_claimed;
    tot.deadlock_guard_wakes += ev_stats_.deadlock_guard_wakes;
    tot.wave_finish = finish_;
    tot.gpu_finish.assign((size_t)ng, 0u);
    uint32_t mx = 0;
    for (int g = 0; g < ng; ++g) {
      tot.gpu_finish[g] = gpu_last_end[(size_t)g];
      if (gpu_last_end[(size_t)g] > mx) mx = gpu_last_end[(size_t)g];
    }
    // Exact per-GPU overlap sweep: max across GPUs of cycles where >=2 kernels overlap.
    uint64_t max_overlap = 0;
    for (int g = 0; g < ng; ++g) {
      std::vector<std::pair<uint32_t, int>> evs;
      for (int k = 0; k < K; ++k) {
        const auto& r = res.records[(size_t)k * (size_t)ng + (size_t)g];
        if (r.end_cycle > r.start_cycle) {
          evs.emplace_back(r.start_cycle, +1);
          evs.emplace_back(r.end_cycle, -1);
        }
      }
      std::sort(evs.begin(), evs.end());
      int depth = 0;
      uint32_t prev_t = 0;
      uint64_t ov = 0;
      for (const auto& e : evs) {
        if (depth >= 2 && e.first > prev_t) ov += (uint64_t)(e.first - prev_t);
        depth += e.second;
        prev_t = e.first;
      }
      if (ov > max_overlap) max_overlap = ov;
    }
    res.concurrent_overlap_cycles = max_overlap;
    tot.cycles = (uint64_t)mx;
    if (c_.cal.pwr.enabled && c_.tdp_watts > 0.0 && mx > 0) {
      const double f_ghz = dvfs_window_freq_ghz(
          c_, (uint64_t)mx,
          tot.mfma_fp16_cyc, tot.mfma_bf16_cyc, tot.mfma_fp8_cyc, tot.mfma_fp4_cyc,
          tot.mfma_busy_cycles, tot.valu_insts, tot.hbm, tot.insts);
      tot.dyn_time_ns = (double)mx / f_ghz;
    }
    multi_stream_mode_ = false;
    lockstep_mode_ = false;
    if (c_.steady_early_stop) {
      Layer2Disclosure d;
      d.policy = "M1";
      d.code = "l1.accel.m1_skipped_comm_sync";
      d.kind = "fallback";
      d.fallback_triggered = true;
      d.skip_reason = "multi_stream";
      d.source = "hsim_core.steady_state_controller";
      d.summary = "M1 steady-state early stop disabled in multi-stream program mode";
      tot.layer2_disclosures.push_back(std::move(d));
    }
    if (c_.fast_window_mult > 1.0) {
      Layer2Disclosure d;
      d.policy = "M4";
      d.code = "l1.accel.m4_fast_window_fallback_1x";
      d.kind = "fallback";
      d.fallback_triggered = true;
      d.has_m4_metrics = true;
      d.fast_window_mult = std::min(2.0, std::max(1.0, c_.fast_window_mult));
      d.exact_windows = tot.windows;
      d.fallback_to_1x_events = tot.windows;
      d.skip_reason = "multi_stream";
      d.source = "hsim_core.fast_window_controller";
      d.summary = "M4 fast-window disabled in multi-stream mode (1.0x exact)";
      tot.layer2_disclosures.push_back(std::move(d));
    }
    res.wake_flows = wake_flows_;
    res.phases = merge_phases();
    res.total = std::move(tot);
    return res;
  }

 private:
  static constexpr int kRegs = 640;  // Native CDNA3/CDNA4: 256 VGPR (0..255) + 256 AGPR (256..511) + 128 SGPR (512..639)
  static constexpr int kRegWords = (kRegs + 63) / 64;
  static constexpr int kMaxCfgBranches = 256;
  static constexpr uint32_t kMaxDynBranches = 1000000u;
  struct CfgBranchState {
    uint32_t pc = 0xFFFFFFFFu;
    uint32_t execs = 0;
    uint32_t iters = 0;
    uint32_t loop_tgt = 0;
    uint64_t loop_stride = 0;
  };
  struct Group { int remaining = 0; uint32_t done = 0; int vmemq_cu = -1; bool is_store = false; };
  static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }
  struct Wave {
    const std::vector<Inst>* tr = nullptr;
    const std::vector<InstExt>* tr_exts = nullptr;
    const std::vector<uint8_t>* tr_grps = nullptr;
    WaveBinding binding;
    const std::vector<uint64_t>* dyn_addrs = nullptr;
    size_t dyn_addr_idx = 0;
    const std::unordered_map<uint32_t, std::vector<uint64_t>>* dyn_addr_tables = nullptr;
    std::unordered_map<uint32_t, size_t> dyn_addr_table_idx;
    uint32_t wave_seed = 0;
    uint32_t wg_seed = 0;
    uint16_t io_scale_x16 = 16;
    size_t pc = 0;
    bool done = false;
    bool at_barrier = false;
    uint8_t prio = 0;
    uint32_t barrier_ready = 0;
    uint32_t nop_until = 0;
    // Event-driven spin wait (BR_EVENT): wave blocks until the watched signal satisfies the condition
    bool ev_wait = false;
    bool ev_queued = false;  // P0-1: already present in `waiters_` (or XCD-local pending queue)
    bool at_fence = false;
    bool claim_wait = false;
    uint32_t ev_wait_start_t = 0;  // cycle when wave blocked on BR_EVENT
    uint32_t bar_wait_start_t = 0; // cycle when wave blocked on OP_BARRIER
    uint32_t launch_t = 0;         // cycle when wave was launched into a WG slot
    int16_t cur_phase = -1;        // active OP_PHASE id for hardware-timer attribution
    int16_t pending_phase = -1;    // pending OP_PHASE id seen by fast-mode loop ctrl
    int16_t pending_fetch_phase = -1;  // pending OP_PHASE id seen by cycle-mode fetch
    uint32_t ev_wake_t = 0;    // earliest re-check cycle (poll interval; INF32 = pure block)
    uint32_t ev_deadline = 0;  // timeout cycle (INF32 = none)
    uint32_t ev_pc = 0;        // pc of the blocking CBR
    uint32_t ev_tgt = 0;       // branch target (loop back-edge while unsatisfied)
    uint64_t ev_addr = 0;      // watched signal address
    uint64_t ev_val = 0;
    uint8_t ev_op = WAIT_GE;
    uint16_t ev_poll = 0;
    uint32_t finish = 0;
    int wg_idx = 0;
    static constexpr int kMaxIBuf = 16;
    struct IBufSlot { uint32_t pc = 0; uint64_t loop_addr_off = 0; int16_t enter_phase = -1; bool valid = false; };
    IBufSlot ibuf[kMaxIBuf];
    int ibuf_head = 0, ibuf_cnt = 0;
    size_t fetch_pc = 0;
    uint32_t fetch_ready_t = 0;
    bool fetch_done = false;
    uint64_t last_sqc_line = NO_TAG;
    int oc_inflight = 0;
    int pending_wb = 0;
    int pending_vec_wb = 0;  // VGPR/AGPR (0..511) pending writes for CDNA va_vdst DEPCTR
    uint64_t exec_mask = ~0ull;
    struct SimtFrame { uint32_t next_pc = 0; uint32_t reconv_pc = 0; uint64_t next_mask = 0; uint64_t saved_mask = 0; bool second_path = false; };
    SimtFrame simt_stk[8];
    int simt_sp = 0;
    uint32_t reg_ready[kRegs];
    uint8_t reg_pending_wr[kRegs];
    uint8_t reg_wr_op[kRegs];
    uint64_t reg_mfma_mask[kRegWords];
    uint64_t loop_addr_off = 0;
    uint64_t m1_loop_iters = 0;
    uint32_t m1_last_iter_t = 0;
    std::vector<CfgBranchState> br_state;
    uint32_t total_branches = 0;
    std::vector<Group> groups;
    size_t grp_head = 0;
    std::vector<uint32_t> lgkm;
    size_t lgkm_head = 0;

    CfgBranchState* get_br_state(uint32_t br_pc) {
      for (auto& s : br_state)
        if (s.pc == br_pc) return &s;
      if ((int)br_state.size() < kMaxCfgBranches) {
        br_state.push_back(CfgBranchState{br_pc, 0u, 0u, 0u, 0ull});
        return &br_state.back();
      }
      if (!br_overflow_warned_flag().exchange(true)) {
        std::fprintf(stderr, "WARN: Wave exceeded kMaxCfgBranches (%d); branch state aliasing may occur\n",
                     kMaxCfgBranches);
      }
      return &br_state[br_pc % kMaxCfgBranches];
    }
    void unwind_exited_loops(uint32_t next_pc) {
      for (auto& bs : br_state) {
        if (bs.iters > 0u && (next_pc < bs.loop_tgt || next_pc > bs.pc)) {
          loop_addr_off -= (uint64_t)bs.iters * bs.loop_stride;
          bs.iters = 0u;
        }
      }
    }
    bool is_mfma_reg(int16_t r) const {
      if (r < 0 || r >= kRegs) return false;
      return (reg_mfma_mask[r >> 6] & (1ull << (uint32_t)(r & 63))) != 0;
    }
    void set_mfma_reg(int16_t r) {
      if (r >= 0 && r < kRegs) reg_mfma_mask[r >> 6] |= (1ull << (uint32_t)(r & 63));
    }
    void clear_mfma_reg(int16_t r) {
      if (r >= 0 && r < kRegs) reg_mfma_mask[r >> 6] &= ~(1ull << (uint32_t)(r & 63));
    }
    void reset(const std::vector<Inst>* trace, int wg, uint32_t seed = 0,
               const std::vector<uint64_t>* addrs = nullptr,
               const std::vector<uint8_t>* grps = nullptr,
               WaveBinding wb = WaveBinding{},
               const std::vector<InstExt>* exts = nullptr,
               const std::unordered_map<uint32_t, std::vector<uint64_t>>* addr_tables = nullptr,
               uint32_t wg_s = 0, uint16_t io_s_x16 = 16) {
      tr = trace; tr_exts = exts; tr_grps = grps; binding = wb;
      dyn_addrs = addrs; dyn_addr_idx = 0;
      dyn_addr_tables = addr_tables; dyn_addr_table_idx.clear();
      wave_seed = seed;
      wg_seed = wg_s;
      io_scale_x16 = (io_s_x16 >= 16u) ? io_s_x16 : 16u;
      pc = 0; done = false; at_barrier = false; prio = 0; barrier_ready = 0; nop_until = 0;
      ev_wait = false; ev_queued = false; at_fence = false; claim_wait = false; ev_wait_start_t = 0;
      bar_wait_start_t = 0; launch_t = 0;
      cur_phase = -1; pending_phase = -1; pending_fetch_phase = -1;
      ev_wake_t = 0; ev_deadline = 0; ev_pc = 0; ev_tgt = 0;
      ev_addr = 0; ev_val = 0; ev_op = WAIT_GE; ev_poll = 0;
      finish = 0; wg_idx = wg; loop_addr_off = 0;
      m1_loop_iters = 0; m1_last_iter_t = 0;
      br_state.clear(); total_branches = 0;
      ibuf_head = 0; ibuf_cnt = 0;
      for (int i = 0; i < kMaxIBuf; ++i) ibuf[i] = IBufSlot{};
      fetch_pc = 0; fetch_ready_t = 0; fetch_done = (trace == nullptr || trace->empty());
      last_sqc_line = NO_TAG;
      oc_inflight = 0; pending_wb = 0; pending_vec_wb = 0; exec_mask = ~0ull; simt_sp = 0;
      for (int i = 0; i < kRegWords; ++i) reg_mfma_mask[i] = 0;
      for (int r = 0; r < kRegs; ++r) { reg_ready[r] = 0; reg_pending_wr[r] = 0; reg_wr_op[r] = 0xFFu; }
      groups.clear(); grp_head = 0;
      lgkm.clear(); lgkm_head = 0;
    }
  };
  struct WgState { int size = 0, alive = 0, arrived = 0, base_w = 0, kernel_idx = -1; uint32_t occ_cost = 0u; };
  struct Waiter { int wave; int16_t dst; int grp; uint8_t dst_w = 1; bool is_store = false; bool is_lgkm = false; uint32_t req_t = 0; bool is_l1_sec = false; };
  struct CollectorUnit {
    bool active = false;
    int wave = -1;
    int simd = 0;
    uint32_t pc = 0;
    uint32_t issue_t = 0;
    uint32_t issue_seq = 0;
    uint8_t min_lead = 1;
    int16_t phase_id = -1;
    uint64_t loop_addr_off = 0;
    Inst inst;
    int16_t regs[4] = {-1, -1, -1, -1};
    uint8_t rem_words[4] = {0, 0, 0, 0};
    uint8_t cur_off[4] = {0, 0, 0, 0};
    bool all_ready() const {
      return rem_words[0] == 0 && rem_words[1] == 0 && rem_words[2] == 0 && rem_words[3] == 0;
    }
  };
  struct InflightWb {
    uint32_t ready_t = 0;
    uint32_t seq = 0;
    int wave = -1;
    int simd = 0;
    int16_t dst = -1;
    uint8_t dst_w = 1;
    uint8_t written = 0;
    bool is_mfma = false;
  };
  struct CuPipeState {
    std::vector<CollectorUnit> oc;
    std::vector<InflightWb> wb_q;
    uint32_t wb_seq = 0;
    uint32_t oc_seq = 0;
    int oc_active = 0;
    uint32_t salu_free = 0;
    uint32_t smem_pipe_free = 0;
    uint32_t simd_issue_free[4] = {0, 0, 0, 0};
    int fetch_rr = 0;
  };
  struct Pend {
    std::vector<Waiter> w;
    int l1_idx = -1;
    uint64_t tag = 0;
    int mshr_cu = -1;
    uint8_t cache_kind = 0;
    // Causal signal delivery (applied inside apply_done at real arrival cycle d.t)
    uint8_t sig_mode = 0;  // 0 = none, 1 = SET (ST), 2 = ADD (ATOMIC)
    int16_t sig_src_gpu = -1;
    uint64_t sig_addr = 0;
    uint64_t sig_val = 0;
    // Persistent kernel dynamic claiming callback (OP_CLAIM_TICKET / OP_CLAIM_TILE)
    uint8_t claim_kind = 0;  // 0 = none, 1 = ticket, 2 = tile
    int claim_wave = -1;
    int claim_xcd = 0;
    uint32_t claim_pc = 0;
    uint32_t claim_lbl0 = 0, claim_lbl1 = 0, claim_lbl2 = 0;
    uint32_t claim_limit = 0;
    uint32_t claim_stride = 0;
    uint8_t claim_xcd_stripe = 0;
    uint64_t claim_key = 0;
  };
  struct FenceReq {
    int wave = -1;
    int xcd = 0;
    int cu = 0;
    uint8_t scope = FENCE_AGENT;
    uint32_t t = 0;
  };
  // Deferred signal write (P2/P3-A): collected inside parallel per-XCD windows and applied
  // single-threaded in `run()` so the shared signal table / event queue stay race-free.
  struct SigWrite {
    uint64_t addr = 0;
    uint64_t val = 0;
    uint32_t t = 0;
    uint8_t mode = 0;  // 0 = SET (store / completion flag), 1 = ADD (atomic counter delta)
    uint8_t unknown = 0;  // 1 = store payload unknown in a trace-driven model
    int16_t src_gpu = -1;
  };
  // Deferred SDMA submission/quiet event: buffered per-XCD inside parallel windows and committed
  // in deterministic ascending (t, xcd, cu, wave, seq) order after the window barrier.
  enum SdmaEvKind : uint8_t { SDMA_EV_PUT = 0, SDMA_EV_BCST = 1, SDMA_EV_ATOMIC = 2, SDMA_EV_QUIET = 3 };
  struct SdmaEvent {
    uint32_t t = 0;
    uint32_t xcd = 0;
    uint32_t cu = 0;
    uint32_t wave = 0;
    uint32_t seq = 0;
    uint8_t kind = SDMA_EV_PUT;
    uint8_t vc_class = 1;
    uint8_t has_sig = 0;
    int16_t gpu = 0;
    int16_t dst1 = 0;
    int16_t dst2 = 0;
    uint64_t nbytes = 0;
    uint64_t addr = 0;
    uint64_t sig_addr = 0;
    uint64_t sig_val = 0;
  };
  struct EvWaitSpan { int k = -1; uint32_t s = 0, e = 0; };
  // P0-2: one cache line per XCD context. Each context is advanced by exactly one OpenMP thread
  // at a time and updates its own Stats counters every cycle; padding removes cross-XCD false sharing.
  struct alignas(64) XCtx {
    std::vector<Pend> pends;
    std::vector<int> freelist;
    std::vector<MemReq> out;
    std::vector<CacheLine> tlb;
    std::vector<int> cta_queue;
    struct MsCta { int k_idx = 0; int cta_id = 0; };
    std::vector<std::deque<MsCta>> ms_stream_queues;
    size_t ms_rr_cursor = 0;
    size_t ms_queued_total = 0;
    std::vector<int> k_alive_ctas;
    std::vector<uint32_t> k_max_finish;
    std::vector<SigWrite> sig;
    std::vector<FenceReq> fences;
    std::vector<SdmaEvent> sdma_evs;
    std::unordered_map<int, PhaseSpan> phases;
    // P0-1: waves that entered an event wait inside this XCD's parallel window. Drained into the
    // shared `waiters_` list from the single-threaded section, so no cross-thread vector mutation.
    std::vector<int> new_waiters;
    // Per-XCD wave lifetime & barrier wait spans (lock-free; drained serially per kernel at completion).
    std::vector<EvWaitSpan> wave_life_spans;
    std::vector<EvWaitSpan> bar_wait_spans;
    size_t cta_next = 0;
    uint32_t cur_k_max_finish = 0;
    uint16_t cur_io_scale_x16 = 16;
    Stats S;
    int alive = 0;
  };

  int sqc_per_xcd() const { return std::max(1, (c_.cu_per_xcd + 1) / 2); }
  int sqc_of_cu(int cu) const {
    return (cu / c_.cu_per_xcd) * sqc_per_xcd() + ((cu % c_.cu_per_xcd) / 2);
  }
  // Place synthetic SQC (region=0) and sL1 (region=1) virtual addresses in the top reserved
  // 1/16th of each GPU's VA window so they never collide with normal HBM tensor data ranges.
  uint64_t synthetic_va(int cu, uint32_t region, uint64_t off) const {
    const uint64_t gpu_hi = (uint64_t)gpu_of_cu(c_, (uint32_t)cu) << c_.gpu_shift;
    const uint64_t va_mask = (1ull << c_.gpu_shift) - 1ull;
    const uint64_t slice = (c_.gpu_shift >= 8) ? (1ull << (c_.gpu_shift - 5)) : 64ull;
    const uint64_t base = (va_mask + 1ull) - (uint64_t)(region + 1u) * slice;
    return gpu_hi | ((base + (off & (slice - 1ull))) & va_mask);
  }

  void init_hw_state() {
    waves_.assign(nw_, Wave());
    const int ncu = c_.n_cu();
    l1_.assign((size_t)ncu * c_.l1_sets * c_.l1_ways, L1Line{NO_TAG, 0, 0, -1});
    if (c_.tlb_en && c_.utcl1_entries > 0)
      utcl1_.assign((size_t)ncu * c_.utcl1_entries, CacheLine{NO_TAG, 0, 0});
    vgpr_wb_free_.assign(ncu, 0);
    const int S = c_.isa ? c_.simd_per_cu : 1;
    mma_free_.assign((size_t)ncu * S, 0);
    sfu_free_.assign((size_t)ncu * S, 0);
    valu_port_free_.assign((size_t)ncu * S, 0);
    smem_free_.assign(ncu, 0);
    vmem_free_.assign(ncu, 0);
    mshr_busy_.assign(ncu, 0);
    mshr_rel_.assign(ncu, std::vector<uint32_t>());
    vmem_q_rel_.assign(ncu, std::vector<uint32_t>());
    last_.assign((size_t)ncu * S, 0);
    cu_alive_.assign(ncu, 0);
    cu_occ_used_.assign(ncu, 0u);
    finish_.assign(nw_, 0);
    cu_pipe_.assign(ncu, CuPipeState{});
    const int n_sqc = std::max(1, c_.n_xcd() * sqc_per_xcd());
    if (c_.sqc_en) sqc_.assign((size_t)n_sqc * (size_t)c_.sqc_sets * (size_t)c_.sqc_ways, L1Line{NO_TAG, 0, 0, -1});
    if (c_.sl1_en) sl1_.assign((size_t)n_sqc * 64 * 4, L1Line{NO_TAG, 0, 0, -1});
    if (c_.cycle_mode) {
      const int ocu = std::max(4, c_.oc_units);
      for (int cu = 0; cu < ncu; ++cu) {
        cu_pipe_[cu].oc.assign((size_t)ocu, CollectorUnit{});
        cu_pipe_[cu].wb_q.reserve(64);
      }
    }
    reset_event_state();
  }

  static constexpr uint32_t kCuOccCap = 720720u;  // LCM(1..16) for exact integer per-CU VGPR/LDS occupancy shares

  uint32_t ms_kernel_occ_cost(int k_idx) const {
    if (!c_.occ_en) return 0u;
    int wpc = (k_idx >= 0 && (size_t)k_idx < k_wgs_per_cu_ms_.size())
                  ? k_wgs_per_cu_ms_[(size_t)k_idx]
                  : 1;
    wpc = std::max(1, std::min(16, wpc));
    return kCuOccCap / (uint32_t)wpc;
  }

  bool pop_next_ms_cta(XCtx& X, int cu, XCtx::MsCta& out) {
    if (X.ms_queued_total == 0 || X.ms_stream_queues.empty()) return false;
    const size_t ns = X.ms_stream_queues.size();
    for (size_t i = 0; i < ns; ++i) {
      const size_t s = (X.ms_rr_cursor + i) % ns;
      auto& q = X.ms_stream_queues[s];
      if (!q.empty()) {
        const XCtx::MsCta& cand = q.front();
        const uint32_t cost = ms_kernel_occ_cost(cand.k_idx);
        if (c_.occ_en && (cu_occ_used_[cu] + cost > kCuOccCap)) continue;
        out = cand;
        q.pop_front();
        --X.ms_queued_total;
        X.ms_rr_cursor = (s + 1) % ns;
        return true;
      }
    }
    return false;
  }

  void dispatch_xcd_ctas(int x, uint32_t t) {
    XCtx& X = ctx_[x];
    if (multi_stream_mode_) {
      if (X.ms_queued_total == 0) return;
      const int g_id = x / c_.xcd_per_gpu;
      const int wgs_per_cu = gpu_wgs_per_cu_[g_id];
      const int stride = wgs_stride_;
      const int cu0 = x * c_.cu_per_xcd, cu1 = cu0 + c_.cu_per_xcd;
      auto try_ms_slot = [&](int cu, int g) {
        int wg_idx = cu * stride + g;
        WgState& wg = wgs_[wg_idx];
        XCtx::MsCta mc;
        if (wg.alive == 0 && pop_next_ms_cta(X, cu, mc)) {
          const Workgroup& src = (*lockstep_grids_[mc.k_idx])[mc.cta_id];
          const uint16_t io_s = (uint16_t)std::max(16, std::min(65535, (int)std::llround(src.io_scale * 16.0)));
          const uint32_t cost = ms_kernel_occ_cost(mc.k_idx);
          const int n = (int)src.num_waves();
          wg.size = n; wg.alive = n; wg.arrived = 0; wg.kernel_idx = mc.k_idx; wg.occ_cost = cost;
          cu_occ_used_[cu] += cost;
          const uint32_t spmd_cta = spmd_cta_seed(mc.k_idx, mc.cta_id);
          for (int k = 0; k < n; ++k) {
            Wave& W = waves_[wg.base_w + k];
            const std::vector<uint64_t>* addrs =
                (k < (int)src.wave_addrs.size() && !src.wave_addrs[k].empty()) ? &src.wave_addrs[k] : nullptr;
            W.reset(&src.wave_insts((size_t)k), wg_idx, (uint32_t)(spmd_cta * 64u + (uint32_t)k), addrs,
                    src.wave_grps((size_t)k), src.wave_binding((size_t)k), src.wave_ext((size_t)k),
                    src.wave_addr_table((size_t)k), spmd_cta, io_s);
            W.launch_t = t;
            W.barrier_ready = t;
          }
          cu_alive_[cu] += n;
          X.alive += n;
        }
      };
      if (c_.occ_en) {
        for (int g = 0; g < wgs_per_cu && X.ms_queued_total > 0; ++g)
          for (int cu = cu0; cu < cu1 && X.ms_queued_total > 0; ++cu)
            try_ms_slot(cu, g);
      } else {
        for (int cu = cu0; cu < cu1 && X.ms_queued_total > 0; ++cu)
          for (int g = 0; g < wgs_per_cu && X.ms_queued_total > 0; ++g)
            try_ms_slot(cu, g);
      }
      return;
    }
    if (X.cta_next >= X.cta_queue.size()) return;
    const int g_id = x / c_.xcd_per_gpu;
    const int wgs_per_cu = lockstep_mode_ ? gpu_wgs_per_cu_[g_id] : wgs_per_cu_;
    const int stride = lockstep_mode_ ? wgs_stride_ : wgs_per_cu_;
    const int cur_k = lockstep_mode_ ? gpu_cur_k_[g_id] : -1;
    const std::vector<Workgroup>& gvec = lockstep_mode_ ? (*lockstep_grids_[cur_k]) : grid_storage_;
    const int cu0 = x * c_.cu_per_xcd, cu1 = cu0 + c_.cu_per_xcd;
    auto try_slot = [&](int cu, int g) {
      int wg_idx = cu * stride + g;
      WgState& wg = wgs_[wg_idx];
      if (wg.alive == 0) {
        const int cta_id = X.cta_queue[X.cta_next++];
        const Workgroup& src = gvec[cta_id];
        const uint16_t io_s = (uint16_t)std::max(16, std::min(65535, (int)std::llround(src.io_scale * 16.0)));
        X.cur_io_scale_x16 = io_s;
        const int n = (int)src.num_waves();
        wg.size = n; wg.alive = n; wg.arrived = 0; wg.kernel_idx = cur_k;
        const uint32_t spmd_cta = spmd_cta_seed(cur_k, cta_id);
        for (int k = 0; k < n; ++k) {
          Wave& W = waves_[wg.base_w + k];
          const std::vector<uint64_t>* addrs =
              (k < (int)src.wave_addrs.size() && !src.wave_addrs[k].empty()) ? &src.wave_addrs[k] : nullptr;
          W.reset(&src.wave_insts((size_t)k), wg_idx, (uint32_t)(spmd_cta * 64u + (uint32_t)k), addrs,
                  src.wave_grps((size_t)k), src.wave_binding((size_t)k), src.wave_ext((size_t)k),
                  src.wave_addr_table((size_t)k), spmd_cta, io_s);
          W.launch_t = t;
          W.barrier_ready = t;
        }
        cu_alive_[cu] += n;
        X.alive += n;
      }
    };
    if (c_.occ_en) {
      for (int g = 0; g < wgs_per_cu && X.cta_next < X.cta_queue.size(); ++g)
        for (int cu = cu0; cu < cu1 && X.cta_next < X.cta_queue.size(); ++cu)
          try_slot(cu, g);
    } else {
      for (int cu = cu0; cu < cu1 && X.cta_next < X.cta_queue.size(); ++cu)
        for (int g = 0; g < wgs_per_cu && X.cta_next < X.cta_queue.size(); ++g)
          try_slot(cu, g);
    }
  }

  uint32_t tlb_lookup(XCtx& X, uint64_t addr, uint32_t t) {
    if (!c_.tlb_en) return 0u;
    const uint64_t vpn = addr >> c_.page_shift;
    const size_t set_idx = (size_t)(vpn % (uint64_t)c_.tlb_sets);
    CacheLine* set = X.tlb.data() + set_idx * c_.tlb_ways;
    CacheLine* vic = nullptr;
    CacheLine* h = cache_lookup(set, c_.tlb_ways, vpn, &vic);
    if (h) {
      h->last_use = t & USE_MASK;
      ++X.S.tlb_hit;
      return 0u;
    }
    vic->tag = vpn;
    vic->last_use = t & USE_MASK;
    ++X.S.tlb_miss;
    return (uint32_t)c_.tlb_miss_lat;
  }

  // Per-CU TCP UTCL1 (fully-associative L1 TLB) cascading to XCD-shared UTCL2 on miss
  uint32_t utcl1_lookup(XCtx& X, int cu, uint64_t addr, uint32_t t) {
    if (!c_.tlb_en || c_.utcl1_entries <= 0) return 0u;
    const uint64_t vpn = addr >> c_.page_shift;
    CacheLine* ways = utcl1_.data() + (size_t)cu * c_.utcl1_entries;
    CacheLine* vic = nullptr;
    CacheLine* h = cache_lookup(ways, c_.utcl1_entries, vpn, &vic);
    if (h) {
      h->last_use = t & USE_MASK;
      ++X.S.utcl1_hit;
      return 0u;
    }
    vic->tag = vpn;
    vic->last_use = t & USE_MASK;
    ++X.S.utcl1_miss;
    return (uint32_t)c_.utcl1_miss_lat + tlb_lookup(X, addr, t);
  }

  void l1_invalidate(int cu, uint64_t addr) {
    if (!c_.l1_wt_inval) return;
    const uint64_t line = line_of(c_, addr);
    const size_t set = (size_t)cu * c_.l1_sets + swizzle_set(line, c_.l1_sets, 8);
    L1Line* ways = &l1_[set * c_.l1_ways];
    for (int w = 0; w < c_.l1_ways; ++w) {
      if (ways[w].tag == line) {
        if (ways[w].pend < 0) ways[w].tag = NO_TAG;
        break;
      }
    }
  }
  void l1_invalidate_cu(int cu) {
    const size_t base = (size_t)cu * c_.l1_sets * c_.l1_ways;
    const size_t end = base + (size_t)c_.l1_sets * c_.l1_ways;
    for (size_t i = base; i < end; ++i) {
      if (l1_[i].pend < 0) l1_[i].tag = NO_TAG;
    }
  }

  // ---------------------------------------------------------- scheduler
  enum StallReason : uint8_t {
    STALL_NONE = 0, STALL_DONE, STALL_BARRIER, STALL_DEP, STALL_WAW,
    STALL_PIPE, STALL_MSHR, STALL_VMEMQ, STALL_VMCNT, STALL_VSCNT, STALL_LGKM,
    STALL_RF_BANK, STALL_OC_FULL, STALL_IFETCH, STALL_EVENT
  };

  static const InstExt& inst_ext(const Wave& W, const Inst& in) {
    static const InstExt kDefaultExt{};
    if (in.ext_idx >= 0 && W.tr_exts && (size_t)in.ext_idx < W.tr_exts->size())
      return (*W.tr_exts)[(size_t)in.ext_idx];
    return kDefaultExt;
  }

  uint64_t resolved_sig_addr(const Wave& W, uint64_t addr) const {
    if (!addr || !W.binding.active || !W.binding.flag_off) return addr;
    const uint64_t va_mask = (1ull << c_.gpu_shift) - 1ull;
    return (addr & ~va_mask) | ((addr + W.binding.flag_off) & va_mask);
  }

  static void advance_loop_ctrl(Wave& W) {
    while (!W.done && W.pc < W.tr->size()) {
      const Inst& in = (*W.tr)[W.pc];
      if (in.op == OP_PHASE) {
        W.pending_phase = (int16_t)in.aux;
        ++W.pc;
      } else {
        break;
      }
    }
  }

  bool reg_blocked(const Wave& W, int16_t r, uint8_t consumer_op, uint32_t t) const {
    if (r < 0 || r >= kRegs) return false;
    uint32_t req_t = W.reg_ready[r];
    if (req_t == INF32) return true;
    if (c_.mfma_coexec && consumer_op != OP_MMA && W.is_mfma_reg(r)) {
      int extra = c_.mfma_valu_extra - c_.mfma_fwd_extra;
      if (extra > 0) req_t += (uint32_t)extra;
    }
    return req_t > t;
  }

  StallReason check_ready(int cu, int w, uint32_t t) const {
    const Wave& W = waves_[w];
    if (W.done || W.pc >= W.tr->size()) return STALL_DONE;
    if (W.at_barrier || t < W.barrier_ready) return STALL_BARRIER;
    if (W.at_fence || W.claim_wait || t < W.nop_until) return STALL_PIPE;
    if (W.ev_wait && t < W.ev_wake_t) return STALL_EVENT;
    const Inst& in = (*W.tr)[W.pc];
    if (reg_blocked(W, in.src0, in.op, t) || reg_blocked(W, in.src1, in.op, t) ||
        reg_blocked(W, in.src2, in.op, t) || reg_blocked(W, in.src3, in.op, t)) return STALL_DEP;
    switch (in.op) {
      case OP_FENCE:
      case OP_CLAIM_TICKET:
      case OP_CLAIM_TILE:
        return vm_ok(W, 0, t) ? STALL_NONE : STALL_VMCNT;
      case OP_LD: case OP_ST: case OP_CP_ASYNC: case OP_ATOMIC: {
        if (t < vmem_free_[cu]) return STALL_PIPE;
        if (in.op == OP_LD && c_.l1_vgpr_cpl > 0 && in.dst >= 0 && t < vgpr_wb_free_[cu]) return STALL_PIPE;
        if (c_.vmem_q_cap > 0 && vmem_q_free(cu, t) < 1) return STALL_VMEMQ;
        if (c_.l1_mshr > 0 && in.op != OP_ST) {
          int need = (int)in.nlines;
          if (need < 1) need = 1;
          if (need > c_.l1_mshr) need = c_.l1_mshr;
          if (mshr_free(cu, t) < need) return STALL_MSHR;
        }
        return STALL_NONE;
      }
      case OP_ALU:
        if (c_.mfma_coexec && t < valu_port_free_[mma_slot(cu, w)]) return STALL_PIPE;
        return STALL_NONE;
      case OP_MMA:
        if (t < mma_free_[mma_slot(cu, w)]) return STALL_PIPE;
        if (c_.mfma_coexec && t < valu_port_free_[mma_slot(cu, w)]) return STALL_PIPE;
        return STALL_NONE;
      case OP_SFU:
        if (t < sfu_free_[mma_slot(cu, w)]) return STALL_PIPE;
        if (c_.mfma_coexec && t < valu_port_free_[mma_slot(cu, w)]) return STALL_PIPE;
        return STALL_NONE;
      case OP_LDS: case OP_LDS_ATOMIC: return t >= smem_free_[cu] ? STALL_NONE : STALL_PIPE;
      case OP_WAITCNT: {
        const uint32_t vm = in.aux & 0xFFu, lg = (in.aux >> 8) & 0xFFu,
                       vs = (in.aux >> 16) & 0xFFu, dep = (in.aux >> 24) & 0xFFu;
        if (vm != WAIT_NONE && !vm_ok(W, vm, t)) return STALL_VMCNT;
        if (vs != WAIT_NONE && !vscnt_ok(W, vs, t)) return STALL_VSCNT;
        if (dep != WAIT_NONE) {
          uint32_t inflight_v = 0;
          for (int r = 0; r < 512; ++r)
            if (W.reg_ready[r] > t && W.reg_ready[r] != INF32) ++inflight_v;
          if (inflight_v > dep) return STALL_DEP;
        }
        if (lg != WAIT_NONE) {
          long need = (long)W.lgkm.size() - (long)lg;
          for (long i = (long)W.lgkm_head; i < need; ++i)
            if (W.lgkm[i] > t) return STALL_LGKM;
        }
        return STALL_NONE;
      }
      case OP_EXIT:
  if (grid_mode_) {
    if (!vm_ok(W, 0, t)) return STALL_VMCNT;
    for (size_t i = W.lgkm_head; i < W.lgkm.size(); ++i)
      if (W.lgkm[i] > t) return STALL_LGKM;
    if (!c_.isa) {
      for (int r = 0; r < kRegs; ++r)
        if (W.reg_ready[r] == INF32) return STALL_VMCNT;
    }
  }
  return STALL_NONE;
default: return STALL_NONE;
    }
  }

  bool ready(int cu, int w, uint32_t t) const { return check_ready(cu, w, t) == STALL_NONE; }

  int mshr_free(int cu, uint32_t t) const {
    int used = mshr_busy_[cu];
    for (uint32_t r : mshr_rel_[cu]) used += r > t;
    return c_.l1_mshr - used;
  }
  void mshr_alloc(XCtx& X, int cu, int pid, uint32_t t) {
    if (c_.l1_mshr <= 0) return;
    auto& rel = mshr_rel_[cu];
    size_t k = 0;
    for (uint32_t r : rel) if (r > t) rel[k++] = r;
    rel.resize(k);
    ++mshr_busy_[cu];
    X.pends[pid].mshr_cu = cu;
  }

  // Per-CU TCP 12-entry VMEM instruction queue (window-invariant deferred release)
  int vmem_q_free(int cu, uint32_t t) const {
    int used = 0;
    for (uint32_t r : vmem_q_rel_[cu]) used += r > t;
    return c_.vmem_q_cap - used;
  }
  void vmem_q_attach(int cu, Group& g, uint32_t t) {
    (void)g;
    if (c_.vmem_q_cap <= 0) return;
    auto& rel = vmem_q_rel_[cu];
    size_t k = 0;
    for (uint32_t r : rel) if (r > t) rel[k++] = r;
    rel.resize(k);
    // TCP 12-entry VMEM queue holds an instruction through the L1/TA frontend pipeline (l1_lat);
    // once forwarded to L2/IC/HBM, l1_mshr & VMCNT track the long-latency off-CU miss.
    rel.push_back(t + (uint32_t)c_.l1_lat);
  }

  static bool vm_ok(const Wave& W, uint32_t n, uint32_t t) {
    long need = (long)W.groups.size() - (long)n;
    for (long i = (long)W.grp_head; i < need; ++i)
      if (W.groups[i].remaining > 0 || W.groups[i].done > t) return false;
    return true;
  }
  static bool vscnt_ok(const Wave& W, uint32_t n, uint32_t t) {
    uint32_t pending_st = 0;
    for (size_t i = W.grp_head; i < W.groups.size(); ++i) {
      if (W.groups[i].is_store && (W.groups[i].remaining > 0 || W.groups[i].done > t))
        ++pending_st;
    }
    return pending_st <= n;
  }
  int simd_of(int cu, int w) const { return c_.isa ? (w - cu * c_.waves_per_cu) % c_.simd_per_cu : 0; }
  size_t mma_slot(int cu, int w) const {
    return c_.isa ? (size_t)cu * c_.simd_per_cu + simd_of(cu, w) : (size_t)cu;
  }
  static int category(uint8_t op) {
    switch (op) {
      case OP_ALU: case OP_SFU: return 0;
      case OP_MMA: return 1;
      case OP_LD: case OP_ST: case OP_CP_ASYNC: case OP_ATOMIC: return 2;
      case OP_LDS: case OP_LDS_ATOMIC: case OP_SMEM: return 3;
      case OP_SALU: case OP_BRANCH: case OP_CBRANCH: return 5;
      default: return 4;
    }
  }

  void record_stall(XCtx& X, StallReason sr, uint64_t cnt = 1) {
    switch (sr) {
      case STALL_VMCNT:   X.S.stall_vmcnt += cnt; break;
      case STALL_LGKM:    X.S.stall_lgkm += cnt; break;
      case STALL_BARRIER: X.S.stall_barrier += cnt; break;
      case STALL_DEP:     X.S.stall_dep += cnt; break;
      case STALL_PIPE:    X.S.stall_pipe += cnt; break;
      case STALL_MSHR:    X.S.stall_mshr += cnt; break;
      case STALL_VMEMQ:   X.S.stall_vmemq += cnt; break;
      case STALL_WAW:     X.S.stall_waw += cnt; break;
      case STALL_VSCNT:   X.S.stall_vscnt += cnt; break;
      case STALL_RF_BANK: X.S.stall_rf_bank += cnt; break;
      case STALL_OC_FULL: X.S.stall_oc_full += cnt; break;
      case STALL_IFETCH:  X.S.stall_ifetch += cnt; break;
      case STALL_EVENT:   X.S.stall_event += cnt; break;
      default: break;
    }
  }

  int pick(int cu, uint32_t t) {
    const int n = c_.waves_per_cu, base = cu * n;
    int& last = last_[cu];
    if (pol_ == SchedPolicy::GTO) {
      if (ready(cu, base + last, t)) return base + last;
      for (int k = 0; k < n; ++k)
        if (k != last && ready(cu, base + k, t)) { last = k; return base + k; }
    } else {
      for (int k = 1; k <= n; ++k) {
        int w = (last + k) % n;
        if (ready(cu, base + w, t)) { last = w; return base + w; }
      }
    }
    return -1;
  }

  void on_wave_done(XCtx& X, int cu, int w, uint32_t t) {
    --X.alive;
    --cu_alive_[cu];
    if (waves_[w].finish > finish_[w]) finish_[w] = waves_[w].finish;
    if (waves_[w].finish > X.cur_k_max_finish) X.cur_k_max_finish = waves_[w].finish;
    WgState& wg = wgs_[waves_[w].wg_idx];
    if (lockstep_mode_ && t > waves_[w].launch_t) {
      X.wave_life_spans.push_back(EvWaitSpan{wg.kernel_idx, waves_[w].launch_t, t});
    }
    if (multi_stream_mode_ && wg.kernel_idx >= 0 && (size_t)wg.kernel_idx < X.k_max_finish.size()) {
      if (waves_[w].finish > X.k_max_finish[wg.kernel_idx]) X.k_max_finish[wg.kernel_idx] = waves_[w].finish;
    }
    if (--wg.alive == 0) {
      ++X.S.ctas_completed;
      if (multi_stream_mode_) {
        if (wg.kernel_idx >= 0 && (size_t)wg.kernel_idx < X.k_alive_ctas.size() && X.k_alive_ctas[wg.kernel_idx] > 0)
          --X.k_alive_ctas[wg.kernel_idx];
        if (cu_occ_used_[cu] >= wg.occ_cost) cu_occ_used_[cu] -= wg.occ_cost;
        else cu_occ_used_[cu] = 0u;
        wg.occ_cost = 0u;
        wg.kernel_idx = -1;
        // Refill all eligible free WG slots on this CU (e.g. a freed 1-WG/CU compute slot unlocks
        // multiple concurrent comm/lightweight WG slots on the same CU without stranding capacity).
        const int stride = wgs_stride_;
        for (int slot = 0; slot < stride && X.ms_queued_total > 0; ++slot) {
          const int s_idx = cu * stride + slot;
          WgState& swg = wgs_[s_idx];
          if (swg.alive != 0) continue;
          XCtx::MsCta mc;
          if (!pop_next_ms_cta(X, cu, mc)) break;
          const Workgroup& src = (*lockstep_grids_[mc.k_idx])[mc.cta_id];
          const uint16_t io_s = (uint16_t)std::max(16, std::min(65535, (int)std::llround(src.io_scale * 16.0)));
          const uint32_t cost = ms_kernel_occ_cost(mc.k_idx);
          const int n = (int)src.num_waves();
          swg.size = n; swg.alive = n; swg.arrived = 0; swg.kernel_idx = mc.k_idx; swg.occ_cost = cost;
          cu_occ_used_[cu] += cost;
          const uint32_t spmd_cta = spmd_cta_seed(mc.k_idx, mc.cta_id);
          for (int k = 0; k < n; ++k) {
            Wave& W = waves_[swg.base_w + k];
            const std::vector<uint64_t>* addrs =
                (k < (int)src.wave_addrs.size() && !src.wave_addrs[k].empty()) ? &src.wave_addrs[k] : nullptr;
            W.reset(&src.wave_insts((size_t)k), s_idx, (uint32_t)(spmd_cta * 64u + (uint32_t)k), addrs,
                    src.wave_grps((size_t)k), src.wave_binding((size_t)k), src.wave_ext((size_t)k),
                    src.wave_addr_table((size_t)k), spmd_cta, io_s);
            W.launch_t = t;
            W.barrier_ready = t + 1;
          }
          cu_alive_[cu] += n;
          X.alive += n;
        }
      } else if (grid_mode_ && X.cta_next < X.cta_queue.size()) {
        const int cta_id = X.cta_queue[X.cta_next++];
        const int g_id = cu / c_.cus_per_gpu();
        const int cur_k = lockstep_mode_ ? gpu_cur_k_[g_id] : -1;
        const Workgroup& src = lockstep_mode_ ? (*lockstep_grids_[cur_k])[cta_id] : grid_storage_[cta_id];
        const uint16_t io_s = (uint16_t)std::max(16, std::min(65535, (int)std::llround(src.io_scale * 16.0)));
        const int n = (int)src.num_waves();
        wg.size = n; wg.alive = n; wg.arrived = 0; wg.kernel_idx = cur_k;
        const uint32_t spmd_cta = spmd_cta_seed(cur_k, cta_id);
        for (int k = 0; k < n; ++k) {
          Wave& W = waves_[wg.base_w + k];
          const std::vector<uint64_t>* addrs =
              (k < (int)src.wave_addrs.size() && !src.wave_addrs[k].empty()) ? &src.wave_addrs[k] : nullptr;
          W.reset(&src.wave_insts((size_t)k), waves_[w].wg_idx, (uint32_t)(spmd_cta * 64u + (uint32_t)k), addrs,
                  src.wave_grps((size_t)k), src.wave_binding((size_t)k), src.wave_ext((size_t)k),
                  src.wave_addr_table((size_t)k), spmd_cta, io_s);
          W.launch_t = t;
          W.barrier_ready = t + 1;
        }
        cu_alive_[cu] += n;
        X.alive += n;
      }
    } else if (wg.arrived >= wg.alive) {
      // Release peer waves waiting at s_barrier if a divergent wave took an early OP_EXIT
      for (int k = 0; k < wg.size; ++k) {
        Wave& peer = waves_[wg.base_w + k];
        if (!peer.done) {
          if (lockstep_mode_ && peer.at_barrier && t > peer.bar_wait_start_t) {
            X.bar_wait_spans.push_back(EvWaitSpan{wg.kernel_idx, peer.bar_wait_start_t, t});
          }
          peer.at_barrier = false;
          peer.barrier_ready = t + 1;
        }
      }
      wg.arrived = 0;
    }
  }

  void run_window(int x, uint32_t s0, uint32_t s1) {
    if (c_.cycle_mode) { run_window_cycle(x, s0, s1); return; }
    if (c_.isa) { run_window_cdna(x, s0, s1); return; }
    XCtx& X = ctx_[x];
    const int cu0 = x * c_.cu_per_xcd, cu1 = cu0 + c_.cu_per_xcd;
    for (uint32_t t = s0; t < s1; ++t) {
      if (X.alive == 0) break;
      for (int cu = cu0; cu < cu1; ++cu) {
        if (cu_alive_[cu] == 0) continue;
        int w = pick(cu, t);
        if (w < 0) continue;
        issue(X, x, cu, w, t);
        if (waves_[w].done) on_wave_done(X, cu, w, t);
      }
    }
  }

  // =========================================================================
  // HeteroSim-Cycle: 6-Stage Cycle-Accurate CU Pipeline
  //   Stage 6: Writeback Crossbar + 4-Bank VGPR/AGPR Write Arbiter
  //   Stage 5: Execute Dispatch (II vs Latency Shift-Register separation)
  //   Stage 4: Full Operand Collector (GPGPU-Sim opndcoll_rfu_t Bank Arbiter)
  //   Stage 3: Scoreboard (4-src + Reg-Range RAW & WAW + Wait-State Matrix) + Issue
  //   Stage 1-2: Fetch & Decode into per-Wave IBuffer (with branch redirect flush)
  // =========================================================================
  static uint8_t eff_dst_width(const Inst& in) {
    if (in.dst < 0 || in.op == OP_ST || in.op == OP_CP_ASYNC) return 0;
    uint8_t w = in.dst_w > 0 ? in.dst_w : 1;
    if (in.op == OP_ALU && in.aux == ALU_PK_F32 && w < 2) w = 2;
    return w;
  }

  static bool supports_dst1(uint8_t op) {
    return op == OP_ALU || op == OP_SALU || op == OP_SFU;
  }

  static bool is_vmem_op(uint8_t op) {
    return op == OP_LD || op == OP_ST || op == OP_CP_ASYNC || op == OP_ATOMIC;
  }

  static bool is_lgkm_op(uint8_t op) {
    return op == OP_LDS || op == OP_LDS_ATOMIC || op == OP_SMEM;
  }

  static uint8_t eff_src_width(const Inst& in, int idx) {
    int16_t r = (idx == 0) ? in.src0 : (idx == 1) ? in.src1 : (idx == 2) ? in.src2 : in.src3;
    if (r < 0) return 0;
    uint8_t w = (idx == 0) ? in.src0_w : (idx == 1) ? in.src1_w : (idx == 2) ? in.src2_w : in.src3_w;
    return w > 0 ? w : 1;
  }

  static uint8_t oc_src_words(const Wave& W, const Inst& in, int k) {
    const int16_t r = (k == 0) ? in.src0 : (k == 1) ? in.src1 : (k == 2) ? in.src2 : in.src3;
    if (r < 0 || r >= 512) return 0;
    // CDNA3/4 XDL internal MFMA accumulator forwarding bypasses RF read banks
    if (in.op == OP_MMA && k == 2 && (W.is_mfma_reg(r) || r == in.dst)) return 0;
    return std::min<uint8_t>(eff_src_width(in, k), 16);
  }

  static uint8_t oc_min_lead(const Wave& W, const Inst& in) {
    uint8_t mx = 0;
    for (int k = 0; k < 4; ++k) {
      const uint8_t w = oc_src_words(W, in, k);
      if (w > mx) mx = w;
    }
    return (uint8_t)(1u + mx);
  }

  int rf_bank_of(int cu, int w, int reg, int rfb) const {
    const int S = c_.isa ? c_.simd_per_cu : 1;
    const int w_slot = (w - cu * c_.waves_per_cu) / std::max(1, S);
    return ((reg & 255) + w_slot) % rfb;
  }

  static int popcnt64(uint64_t m) {
    int c = 0;
    while (m) { m &= (m - 1); ++c; }
    return c;
  }

  // Exact CDNA3/CDNA4 Producer -> Consumer extra wait-state cycles
  int wait_state_extra(const Wave& W, int16_t r, uint8_t consumer_op, int src_idx) const {
    if (r < 0 || r >= kRegs || !c_.mfma_coexec) return 0;
    if (W.is_mfma_reg(r)) {
      if (consumer_op == OP_MMA)
        return (src_idx == 2) ? c_.mfma_fwd_extra : (c_.cal.enabled ? c_.cal.mfma_nonacc_extra : 0);
      if (consumer_op == OP_LD || consumer_op == OP_ST || consumer_op == OP_LDS)
        return c_.cal.enabled ? c_.cal.mfma_mem_extra : 0;
      return c_.mfma_valu_extra;
    }
    return 0;
  }

  bool range_raw_blocked(const Wave& W, int16_t base, uint8_t width,
                         uint8_t consumer_op, int src_idx, uint32_t t) const {
    if (base < 0 || width == 0) return false;
    const int end = std::min((int)kRegs, (int)base + (int)width);
    for (int r = base; r < end; ++r) {
      if (W.reg_pending_wr[r] > 0) return true;
      uint32_t req_t = W.reg_ready[r];
      if (req_t == INF32) return true;
      int extra = wait_state_extra(W, (int16_t)r, consumer_op, src_idx);
      if (extra > 0) req_t += (uint32_t)extra;
      if (req_t > t) return true;
    }
    return false;
  }

  // Strict in-order scoreboard WAW protection: serialize whenever any prior write to r is pending
  // (variable-rate ALU/MFMA/LDS latencies and OC bank stalls prevent safe OOO WAW overlap).
  bool range_waw_blocked(const Wave& W, int16_t base, uint8_t width, uint8_t /*new_op*/) const {
    if (base < 0 || width == 0) return false;
    const int end = std::min((int)kRegs, (int)base + (int)width);
    for (int r = base; r < end; ++r) {
      if (W.reg_pending_wr[r] > 0) return true;
    }
    return false;
  }

  static void advance_loop_ctrl_fetch(Wave& W) {
    while (!W.fetch_done && W.fetch_pc < W.tr->size()) {
      const Inst& in = (*W.tr)[W.fetch_pc];
      if (in.op == OP_PHASE) {
        W.pending_fetch_phase = (int16_t)in.aux;
        ++W.fetch_pc;
      } else {
        break;
      }
    }
    if (W.fetch_pc >= W.tr->size()) W.fetch_done = true;
  }

  static bool is_ctrl_or_sync_op(uint8_t op) {
    return op == OP_WAITCNT || op == OP_BARRIER ||
           op == OP_SETPRIO || op == OP_NOP || op == OP_BRANCH || op == OP_CBRANCH || op == OP_EXIT ||
           op == OP_SDMA || op == OP_SDMA_QUIET ||
           op == OP_SDMA_BCST || op == OP_SDMA_ATOMIC ||
           op == OP_FENCE || op == OP_CLAIM_TICKET || op == OP_CLAIM_TILE;
  }

  static bool is_vector_issue_op(uint8_t op) {
    return op == OP_ALU || op == OP_MMA || op == OP_SFU;
  }

  StallReason check_ready_cycle(int cu, int w, const Inst& in, uint32_t t) const {
    const Wave& W = waves_[w];
    if (W.done) return STALL_DONE;
    if (W.at_barrier || t < W.barrier_ready) return STALL_BARRIER;
    if (W.at_fence || W.claim_wait || t < W.nop_until) return STALL_PIPE;
    if (W.ev_wait && t < W.ev_wake_t) return STALL_EVENT;
    if (is_ctrl_or_sync_op(in.op)) {
      if (W.oc_inflight > 0) return STALL_PIPE;
      if (in.op == OP_FENCE || in.op == OP_CLAIM_TICKET || in.op == OP_CLAIM_TILE) {
        if (!vm_ok(W, 0, t)) return STALL_VMCNT;
      }
      if (in.op == OP_EXIT) {
        if (W.pending_wb > 0) return STALL_PIPE;
        if (W.fetch_ready_t == INF32) return STALL_IFETCH;
        // Drain all in-flight VMEM (including ST/CP_ASYNC/dst<0) and LGKM (SMEM/LDS) ops
        // before retiring the wave & allowing CTA slot reuse
        if (!vm_ok(W, 0, t)) return STALL_VMCNT;
        for (size_t i = W.lgkm_head; i < W.lgkm.size(); ++i)
          if (W.lgkm[i] > t) return STALL_LGKM;
      }
    }
    // Full 4-source register-range RAW check
    if (range_raw_blocked(W, in.src0, eff_src_width(in, 0), in.op, 0, t) ||
        range_raw_blocked(W, in.src1, eff_src_width(in, 1), in.op, 1, t) ||
        range_raw_blocked(W, in.src2, eff_src_width(in, 2), in.op, 2, t) ||
        range_raw_blocked(W, in.src3, eff_src_width(in, 3), in.op, 3, t)) {
      return STALL_DEP;
    }
    // Full destination register-range WAW check (OOO / cross-pipeline hazards only)
    const uint8_t dw = eff_dst_width(in);
    const bool has_d1 = supports_dst1(in.op) && in.dst1 >= 0 && in.dst1 < kRegs;
    if (range_waw_blocked(W, in.dst, dw, in.op) ||
        (has_d1 && range_waw_blocked(W, in.dst1, 1, in.op))) {
      return STALL_WAW;
    }
    // Per-wave WAR hazard check against unread source operands still in Operand Collector
    if (((in.dst >= 0 && dw > 0) || has_d1) && W.oc_inflight > 0) {
      const int d0 = (int)in.dst, d1 = d0 + (int)dw;
      const auto& ocv = cu_pipe_[cu].oc;
      for (size_t i = 0; i < ocv.size(); ++i) {
        const CollectorUnit& u = ocv[i];
        if (!u.active || u.wave != w) continue;
        for (int k = 0; k < 4; ++k) {
          if (u.rem_words[k] == 0 || u.regs[k] < 0) continue;
          const int s0 = (int)u.regs[k] + (int)u.cur_off[k];
          const int s1 = s0 + (int)u.rem_words[k];
          if (in.dst >= 0 && dw > 0 && d0 < s1 && s0 < d1) return STALL_DEP;
          if (has_d1 && (int)in.dst1 >= s0 && (int)in.dst1 < s1) return STALL_DEP;
        }
      }
    }
    // Waitcnt & sync checks (CDNA3/4 unified vmcnt covers loads + stores)
    if (in.op == OP_WAITCNT) {
      const uint32_t vm = in.aux & 0xFFu, lg = (in.aux >> 8) & 0xFFu,
                     vs = (in.aux >> 16) & 0xFFu, dep = (in.aux >> 24) & 0xFFu;
      if (vm != WAIT_NONE) {
        long need = (long)W.groups.size() - (long)vm;
        for (long i = (long)W.grp_head; i < need; ++i) {
          if (W.groups[i].remaining > 0 || W.groups[i].done > t)
            return W.groups[i].is_store ? STALL_VSCNT : STALL_VMCNT;
        }
      }
      if (vs != WAIT_NONE && !vscnt_ok(W, vs, t)) return STALL_VSCNT;
      if (dep != WAIT_NONE && W.pending_vec_wb > (int)dep) return STALL_DEP;
      if (lg != WAIT_NONE) {
        long need = (long)W.lgkm.size() - (long)lg;
        for (long i = (long)W.lgkm_head; i < need; ++i)
          if (W.lgkm[i] > t) return STALL_LGKM;
      }
      return STALL_NONE;
    }
    // Per-SIMD 4-cycle vector issue port & EU readiness lookahead matched to actual OC read lead
    const uint32_t lead = (uint32_t)oc_min_lead(W, in);
    const int simd = simd_of(cu, w);
    const size_t sl = (size_t)cu * (size_t)(c_.isa ? c_.simd_per_cu : 1) + (size_t)simd;
    if (is_vector_issue_op(in.op)) {
      if (t < cu_pipe_[cu].simd_issue_free[simd]) return STALL_PIPE;
      if (in.op == OP_MMA && t + lead < mma_free_[sl]) return STALL_PIPE;
      if (in.op == OP_SFU && t + lead < sfu_free_[sl]) return STALL_PIPE;
      if (c_.mfma_coexec && t + lead < valu_port_free_[sl]) return STALL_PIPE;
    } else if (in.op == OP_LDS || in.op == OP_LDS_ATOMIC) {
      if (t + lead < smem_free_[cu]) return STALL_PIPE;
    } else if (is_vmem_op(in.op)) {
      if (t + lead < vmem_free_[cu]) return STALL_PIPE;
    }
    // VMEM queue & MSHR backpressure checked before allocating OC slot
    if (is_vmem_op(in.op)) {
      if (c_.vmem_q_cap > 0 && vmem_q_free(cu, t) < 1) return STALL_VMEMQ;
      if (c_.l1_mshr > 0 && in.op != OP_ST) {
        int need = std::max(1, std::min(c_.l1_mshr, (int)in.nlines));
        if (mshr_free(cu, t) < need) return STALL_MSHR;
      }
    }
    return STALL_NONE;
  }

  bool exec_unit_ready_cycle(int cu, const CollectorUnit& u, uint32_t t) const {
    const size_t sl = (size_t)cu * (size_t)(c_.isa ? c_.simd_per_cu : 1) + (size_t)u.simd;
    switch (u.inst.op) {
      case OP_ALU:
        return !(c_.mfma_coexec && t < valu_port_free_[sl]);
      case OP_MMA:
        if (t < mma_free_[sl]) return false;
        if (c_.mfma_coexec && t < valu_port_free_[sl]) return false;
        return true;
      case OP_SFU:
        if (t < sfu_free_[sl]) return false;
        if (c_.mfma_coexec && t < valu_port_free_[sl]) return false;
        return true;
      case OP_SALU:
        return t >= cu_pipe_[cu].salu_free;
      case OP_SMEM:
        return t >= cu_pipe_[cu].smem_pipe_free;
      case OP_LDS:
      case OP_LDS_ATOMIC:
        return t >= smem_free_[cu];
      case OP_LD:
        if (t < vmem_free_[cu]) return false;
        if (c_.l1_vgpr_cpl > 0 && u.inst.dst >= 0 && t < vgpr_wb_free_[cu]) return false;
        if (c_.vmem_q_cap > 0 && vmem_q_free(cu, t) < 1) return false;
        if (c_.l1_mshr > 0 && mshr_free(cu, t) < std::max(1, std::min(c_.l1_mshr, (int)u.inst.nlines))) return false;
        return true;
      case OP_ST:
        if (t < vmem_free_[cu]) return false;
        if (c_.vmem_q_cap > 0 && vmem_q_free(cu, t) < 1) return false;
        return true;
      case OP_CP_ASYNC:
      case OP_ATOMIC:
        if (t < vmem_free_[cu]) return false;
        if (c_.vmem_q_cap > 0 && vmem_q_free(cu, t) < 1) return false;
        if (c_.l1_mshr > 0 && mshr_free(cu, t) < std::max(1, std::min(c_.l1_mshr, (int)u.inst.nlines))) return false;
        return true;
      default:
        return true;
    }
  }

  void queue_wb(int cu, int w, int simd, int16_t dst, uint8_t dst_w, uint32_t ready_t, bool is_mfma) {
    if (dst < 0 || dst >= kRegs || dst_w == 0) return;
    CuPipeState& cp = cu_pipe_[cu];
    cp.wb_q.push_back(InflightWb{ready_t, cp.wb_seq++, w, simd, dst, dst_w, 0, is_mfma});
  }

  // Compute per-lane LDS byte addresses for coalesced/strided/gather/broadcast patterns (P1).
  void compute_lds_lane_addrs(const Inst& in, uint32_t* a, int lanes) const {
    const MemPattern pat = lds_pattern(in.aux);
    if (pat == PAT_BROADCAST) {
      for (int l = 0; l < lanes; ++l) a[l] = 0u;
      return;
    }
    if (pat == PAT_GATHER) {
      int k = (int)lds_gather_k(in.aux);
      if (k <= 0) k = 4;
      k = std::max(1, std::min(c_.lds_banks, k));
      for (int l = 0; l < lanes; ++l) {
        const uint32_t bank = (uint32_t)(l % k);
        const uint32_t row = (uint32_t)(l / k);
        a[l] = (row * (uint32_t)c_.lds_banks + bank) * 4u;
      }
      return;
    }
    const uint32_t stride = in.aux & 0xFFFFu;
    for (int l = 0; l < lanes; ++l) a[l] = (uint32_t)l * stride * 4u;
  }

  // Resolve VMEM cache lines:
  //   1) PC-bound ADDRTABLE (coalesced to line_bytes)
  //   2) Wave-level dynamic VA stream (ADDRSTREAM / --addr-trace)
  //   3) Compressed MemPattern (broadcast / gather(K) / coalesced / strided)
  int resolve_vmem_lines(Wave& W, XCtx& X, const Inst& in, uint32_t inst_idx,
                         uint64_t static_eff_addr, int static_nl,
                         uint32_t lstep, uint64_t* out_addrs, int max_out) const {
    const int req_n = std::max(1, std::min(static_nl, max_out));
    const MemPattern pat = mem_pattern(in.aux);
    const uint8_t gk = mem_gather_k(in.aux);
    const uint64_t line_mask = ~((uint64_t)c_.line_bytes - 1ull);

    if (W.dyn_addr_tables && !W.dyn_addr_tables->empty()) {
      uint32_t key = (in.byte_pc != 0) ? in.byte_pc : inst_idx;
      auto it = W.dyn_addr_tables->find(key);
      if (it == W.dyn_addr_tables->end() && in.byte_pc != 0) {
        key = inst_idx;
        it = W.dyn_addr_tables->find(key);
      }
      if (it != W.dyn_addr_tables->end() && !it->second.empty()) {
        const auto& vec = it->second;
        const size_t sz = vec.size();
        const int take_n = std::max(1, std::min(max_out, (pat == PAT_GATHER && gk > 0) ? (int)gk : req_n));
        size_t& idx = W.dyn_addr_table_idx[key];
        int uniq = 0;
        ++X.S.addrtable_hits;
        for (int i = 0; i < take_n; ++i) {
          if (idx >= sz) ++X.S.dyn_addr_wraps;
          else ++X.S.dyn_addr_unique;
          const uint64_t a = vec[idx % sz];
          ++idx;
          ++X.S.dyn_addr_replayed;
          const uint64_t aligned = a & line_mask;
          bool dup = false;
          for (int j = 0; j < uniq; ++j) {
            if (out_addrs[j] == aligned) { dup = true; break; }
          }
          if (!dup && uniq < max_out) out_addrs[uniq++] = aligned;
        }
        return std::max(1, uniq);
      }
    }

    if (W.dyn_addrs && !W.dyn_addrs->empty()) {
      const size_t sz = W.dyn_addrs->size();
      int uniq = 0;
      for (int i = 0; i < req_n; ++i) {
        if (W.dyn_addr_idx >= sz) ++X.S.dyn_addr_wraps;
        else ++X.S.dyn_addr_unique;
        uint64_t a = (*W.dyn_addrs)[W.dyn_addr_idx % sz];
        ++W.dyn_addr_idx;
        ++X.S.dyn_addr_replayed;
        uint64_t aligned = a & line_mask;
        bool dup = false;
        for (int j = 0; j < uniq; ++j) {
          if (out_addrs[j] == aligned) { dup = true; break; }
        }
        if (!dup && uniq < max_out) out_addrs[uniq++] = aligned;
      }
      return std::max(1, uniq);
    }

    if (pat == PAT_BROADCAST) {
      out_addrs[0] = static_eff_addr;
      return 1;
    }
    if (pat == PAT_GATHER) {
      ++X.S.gather_vmem_insts;
      const int k = (gk > 0) ? std::min(max_out, (int)gk) : req_n;
      const uint64_t step_lines = (lstep > 1u) ? (uint64_t)lstep : 37ull;
      for (int i = 0; i < k; ++i) {
        out_addrs[i] = va_fold_off(c_, static_eff_addr, (uint64_t)i * step_lines * (uint64_t)c_.line_bytes);
      }
      return k;
    }
    for (int i = 0; i < req_n; ++i) {
      out_addrs[i] = va_fold_off(c_, static_eff_addr, (uint64_t)i * lstep * c_.line_bytes);
    }
    return req_n;
  }

  void exec_from_oc(XCtx& X, int x, int cu, const CollectorUnit& u, uint32_t t) {
    Wave& W = waves_[u.wave];
    X.cur_io_scale_x16 = W.io_scale_x16;
    const Inst& in = u.inst;
    const size_t sl = (size_t)cu * (size_t)(c_.isa ? c_.simd_per_cu : 1) + (size_t)u.simd;
    const uint8_t dw = eff_dst_width(in);
    const uint32_t lead = (uint32_t)u.min_lead;
    ++X.S.insts;
    ++X.S.oc_dispatched;
    if (u.phase_id >= 0) {
      PhaseSpan& ps = touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), u.phase_id, t);
      ++ps.insts;
    }

    uint64_t eff_addr = va_fold_off(c_, in.addr, u.loop_addr_off);

    switch (in.op) {
      case OP_ALU: {
        ++X.S.valu_insts;
        const bool is_pk_f32 = (in.aux == ALU_PK_F32);
        const uint32_t rate_mult = (in.aux == ALU_QUARTER) ? 4u : ((in.aux == ALU_HALF) ? 2u : 1u);
        if (c_.mfma_coexec)
          valu_port_free_[sl] = umax(valu_port_free_[sl], t + (uint32_t)c_.mfma_port_cyc * (is_pk_f32 ? 2u : rate_mult));
        const uint32_t full_lat = is_pk_f32 ? (uint32_t)(c_.alu_lat * 2) : ((uint32_t)c_.alu_lat * rate_mult);
        const uint32_t exec_lat = (full_lat > lead) ? (full_lat - lead) : 1u;
        queue_wb(cu, u.wave, u.simd, in.dst, dw, t + exec_lat, false);
        if (in.dst1 >= 0 && in.dst1 < kRegs) queue_wb(cu, u.wave, u.simd, in.dst1, 1, t + exec_lat, false);
        break;
      }
      case OP_SALU: {
        ++X.S.salu_insts;
        cu_pipe_[cu].salu_free = t + 1u;
        const uint32_t exec_lat = ((uint32_t)c_.salu_lat > lead) ? ((uint32_t)c_.salu_lat - lead) : 0u;
        queue_wb(cu, u.wave, u.simd, in.dst, dw, t + exec_lat, false);
        if (in.dst1 >= 0 && in.dst1 < kRegs) queue_wb(cu, u.wave, u.simd, in.dst1, 1, t + exec_lat, false);
        break;
      }
      case OP_SFU: {
        ++X.S.sfu_insts;
        sfu_free_[sl] = t + (uint32_t)c_.sfu_interval;
        if (c_.mfma_coexec) valu_port_free_[sl] = umax(valu_port_free_[sl], t + (uint32_t)c_.sfu_interval);
        const uint32_t exec_lat = ((uint32_t)c_.sfu_lat > lead) ? ((uint32_t)c_.sfu_lat - lead) : 1u;
        queue_wb(cu, u.wave, u.simd, in.dst, dw, t + exec_lat, false);
        if (in.dst1 >= 0 && in.dst1 < kRegs) queue_wb(cu, u.wave, u.simd, in.dst1, 1, t + exec_lat, false);
        break;
      }
      case OP_SMEM: {
        ++X.S.smem_insts;
        cu_pipe_[cu].smem_pipe_free = t + 1u;
        const uint32_t sl1_eff = ((uint32_t)c_.sl1_lat > lead) ? ((uint32_t)c_.sl1_lat - lead) : 1u;
        if (c_.sl1_en && !sl1_.empty()) {
          const uint64_t saddr = (eff_addr != 0) ? eff_addr
              : synthetic_va(cu, 1u, (uint64_t)u.pc * 64ull);
          const uint64_t sline = saddr >> 6;  // 64B sL1 line
          const int sqc_id = sqc_of_cu(cu);
          const size_t set = (size_t)sqc_id * 64 + (size_t)(sline % 64ull);
          L1Line* ways = &sl1_[set * 4];
          L1Line* vic = nullptr;
          L1Line* h = cache_lookup_l1(ways, 4, sline, &vic);
          if (h) {
            h->last_use = t;
            ++X.S.sl1_hit;
            if (h->pend >= 0) {
              int lidx = -1;
              if (c_.isa) { lidx = (int)W.lgkm.size(); W.lgkm.push_back(INF32); }
              X.pends[h->pend].w.push_back(Waiter{u.wave, in.dst, lidx, dw, false, true});
            } else {
              uint32_t r = umax(t + sl1_eff, h->ready);
              queue_wb(cu, u.wave, u.simd, in.dst, dw, r, false);
              if (c_.isa) W.lgkm.push_back(r);
            }
          } else {
            ++X.S.sl1_miss;
            int lidx = -1;
            if (c_.isa) { lidx = (int)W.lgkm.size(); W.lgkm.push_back(INF32); }
            int pid = new_pend(X, (int)(vic - sl1_.data()), sline);
            X.pends[pid].cache_kind = 2;  // sL1
            X.pends[pid].w.push_back(Waiter{u.wave, in.dst, lidx, dw, false, true});
            vic->tag = sline; vic->last_use = t; vic->ready = INF32; vic->pend = pid;
            push(X, x, cu, saddr, t, REQ_LD, pid, 0u, t, MEM_NONE, 0u, false, true, 1u,
                 0xFF, 0, 0, false, 0u, false, DOM_LOCAL,
                 in.has_explicit_mclass() ? in.mclass() : (uint8_t)MC_META_SCALE);
          }
        } else {
          const uint32_t r = t + sl1_eff;
          queue_wb(cu, u.wave, u.simd, in.dst, dw, r, false);
          if (c_.isa) W.lgkm.push_back(r);
        }
        break;
      }
      case OP_MMA: {
        ++X.S.mfma_insts;
        const int occ = c_.isa ? mfma_cycles((int)in.aux, c_.cdna_gen) : c_.mma_interval;
        mma_free_[sl] = t + (uint32_t)occ;
        if (c_.mfma_coexec) valu_port_free_[sl] = umax(valu_port_free_[sl], t + (uint32_t)c_.mfma_port_cyc);
        X.S.mfma_busy_cycles += (uint64_t)occ;
        if (u.phase_id >= 0) {
          PhaseSpan& ps = touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), u.phase_id, t + (uint32_t)occ);
          ps.mfma_cyc += (uint64_t)occ;
        }
        const int mk = mfma_norm_idx((int)in.aux);
        if (mk == 0 || mk == 1) X.S.mfma_fp16_cyc += (uint64_t)occ;
        else if (mk == 2 || mk == 3 || mk == 13 || mk == 14) X.S.mfma_bf16_cyc += (uint64_t)occ;
        else if (mk == 4 || mk == 5 || mk == 11 || mk == 12) X.S.mfma_fp8_cyc += (uint64_t)occ;
        else if (mk == 9 || mk == 10) X.S.mfma_fp4_cyc += (uint64_t)occ;
        X.S.total_flops += mfma_flops((int)in.aux);
        const uint32_t lat = c_.isa ? (uint32_t)(occ + (c_.mfma_coexec ? c_.mfma_fwd_extra : c_.mfma_dep_extra))
                                    : (uint32_t)c_.mma_lat;
        // Account for Stage 3->4->5 OC lead and multi-beat streaming WB of wide MFMA accumulators
        const int rfb = std::max(1, std::min(16, c_.rf_banks));
        const uint32_t wb_extra = (in.dst >= 0 && in.dst < 512 && (int)dw > rfb)
                                      ? ((uint32_t)((dw + rfb - 1) / rfb) - 1u) : 0u;
        const uint32_t sub_lat = lead + wb_extra;
        const uint32_t exec_lat = (lat > sub_lat) ? (lat - sub_lat) : 1u;
        queue_wb(cu, u.wave, u.simd, in.dst, dw, t + exec_lat, true);
        break;
      }
      case OP_LDS: {
        ++X.S.lds_insts;
        const LdsWidth lw = (LdsWidth)((in.aux >> 16) & 3u);
        uint32_t a[256];
        const int lanes = c_.wave_size < 256 ? c_.wave_size : 256;
        compute_lds_lane_addrs(in, a, lanes);
        int ideal = 2;
        const int cyc = c_.isa ? lds_cycles_cdna3(a, lanes, c_.lds_banks, lw, &ideal, W.exec_mask)
                               : smem_conflict_degree(a);
        smem_free_[cu] = t + (uint32_t)cyc;
        const int base_c = c_.isa ? ideal : 1;
        if (cyc > base_c) X.S.smem_conflict_cycles += (uint64_t)(cyc - base_c);
        const uint32_t smem_eff = ((uint32_t)c_.smem_lat > lead) ? ((uint32_t)c_.smem_lat - lead) : 1u;
        const uint32_t r = t + smem_eff + (uint32_t)cyc - 1u;
        queue_wb(cu, u.wave, u.simd, in.dst, dw, r, false);
        if (c_.isa) W.lgkm.push_back(r);
        break;
      }
      case OP_LDS_ATOMIC: {
        ++X.S.lds_insts;
        ++X.S.lds_atomic_insts;
        const LdsWidth lw = (LdsWidth)((in.aux >> 16) & 3u);
        uint32_t a[256];
        const int lanes = c_.wave_size < 256 ? c_.wave_size : 256;
        compute_lds_lane_addrs(in, a, lanes);
        int ideal = 2;
        const int cyc = lds_cycles_cdna3(a, lanes, c_.lds_banks, lw, &ideal, W.exec_mask);
        const int occ = cyc * 2;
        smem_free_[cu] = t + (uint32_t)occ;
        if (cyc > ideal) X.S.smem_conflict_cycles += (uint64_t)(cyc - ideal);
        const uint32_t smem_eff = ((uint32_t)c_.smem_lat > lead) ? ((uint32_t)c_.smem_lat - lead) : 1u;
        const uint32_t r = t + smem_eff + (uint32_t)c_.smem_atomic_extra + (uint32_t)occ - 1u;
        queue_wb(cu, u.wave, u.simd, in.dst, dw, r, false);
        if (c_.isa) W.lgkm.push_back(r);
        break;
      }
      case OP_LD: {
        ++X.S.vmem_insts;
        int nl = in.nlines > 0 ? (int)in.nlines : 1;
        if (W.exec_mask != ~0ull) {
          int act = popcnt64(W.exec_mask);
          nl = std::max(1, (nl * act + 63) / 64);
        }
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        nl = resolve_vmem_lines(W, X, in, u.pc, eff_addr, nl, lstep, line_addrs, 64);
        const uint8_t flags = mem_flags(in.aux);
        const MemDomain dom = in.domain();
        const MemMtype mt = mem_mtype(flags);
        const bool bypass_l1 = (flags & (MEM_SC0 | MEM_SC1 | MEM_NT)) != 0 ||
                               mt == MTYPE_UC || mt == MTYPE_CC ||
                               dom == DOM_RDMA || dom == DOM_HOST;
        const int ta_cpl = (c_.l1_cpl > 0) ? c_.l1_cpl : 1;
        const int rcpl = (c_.l1_vgpr_cpl > 0 && in.dst >= 0) ? c_.l1_vgpr_cpl : ta_cpl;
        vmem_free_[cu] = t + (uint32_t)(nl * ta_cpl);
        if (c_.l1_vgpr_cpl > 0 && in.dst >= 0)
          vgpr_wb_free_[cu] = umax(vgpr_wb_free_[cu], t) + (uint32_t)(nl * c_.l1_vgpr_cpl);
        int g = (int)W.groups.size();
        W.groups.push_back(Group{nl, 0, -1});
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          const uint32_t tl1 = t + (uint32_t)(i * rcpl);
          if (bypass_l1) {
            ++X.S.l1_bypass;
            int pid = new_pend(X, -1, 0);
            X.pends[pid].w.push_back(Waiter{u.wave, in.dst, g, dw, false});
            mshr_alloc(X, cu, pid, t);
            push(X, x, cu, a_i, t, REQ_LD, pid, (uint32_t)i, tl1, flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), false, (uint8_t)dom, in.mclass());
          } else {
            load_line_cycle(X, x, cu, u.wave, u.simd, a_i, in.dst, dw, g, t, (uint32_t)i, tl1, flags,
                            in.vc_class(), (uint8_t)dom, in.mclass());
          }
        }
        vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      case OP_ST: {
        ++X.S.vmem_insts;
        int nl = in.nlines > 0 ? (int)in.nlines : 1;
        if (W.exec_mask != ~0ull) {
          int act = popcnt64(W.exec_mask);
          nl = std::max(1, (nl * act + 63) / 64);
        }
        const InstExt& ex = inst_ext(W, in);
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        nl = resolve_vmem_lines(W, X, in, u.pc, ex.has_explicit_signal ? in.addr : eff_addr, nl, lstep, line_addrs, 64);
        uint8_t flags = mem_flags(in.aux);
        if (lstep > 1u || W.exec_mask != ~0ull || mem_pattern(in.aux) == PAT_GATHER) flags |= MEM_PARTIAL;
        const int wcpl = c_.l1_wr_cpl > 0 ? c_.l1_wr_cpl : std::max(1, c_.l1_cpl);
        vmem_free_[cu] = t + (uint32_t)(nl * wcpl);
        int g = (int)W.groups.size();
        W.groups.push_back(Group{nl, 0, -1, true});
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          l1_invalidate(cu, a_i);
          int pid = new_pend(X, -1, 0);
          X.pends[pid].w.push_back(Waiter{u.wave, -1, g, 0, false});
          if (ex.has_explicit_signal) {
            X.pends[pid].sig_mode = 1;
            X.pends[pid].sig_src_gpu = (int16_t)gpu_of_cu(c_, (uint32_t)cu);
            X.pends[pid].sig_addr = a_i;
            X.pends[pid].sig_val = ex.sdma_signal_val;
          }
          push(X, x, cu, a_i, t, REQ_ST, pid, (uint32_t)i, t + (uint32_t)(i * wcpl), flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), ex.has_explicit_signal != 0, (uint8_t)in.domain(), in.mclass());
        }
        vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      case OP_ATOMIC: {
        ++X.S.vmem_insts;
        ++X.S.atomic_insts;
        int nl = in.nlines > 0 ? (int)in.nlines : 1;
        if (W.exec_mask != ~0ull) {
          int act = popcnt64(W.exec_mask);
          nl = std::max(1, (nl * act + 63) / 64);
        }
        const InstExt& ex = inst_ext(W, in);
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        nl = resolve_vmem_lines(W, X, in, u.pc, ex.has_explicit_signal ? in.addr : eff_addr, nl, lstep, line_addrs, 64);
        const uint8_t flags = mem_flags(in.aux);
        const int wcpl = c_.l1_wr_cpl > 0 ? c_.l1_wr_cpl : std::max(1, c_.l1_cpl);
        vmem_free_[cu] = t + (uint32_t)(nl * wcpl);
        int g = (int)W.groups.size();
        W.groups.push_back(Group{nl, 0, -1});
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          l1_invalidate(cu, a_i);
          ++X.S.l1_bypass;
          int pid = new_pend(X, -1, 0);
          X.pends[pid].w.push_back(Waiter{u.wave, in.dst, g, dw, false});
          if (ex.has_explicit_signal) {
            X.pends[pid].sig_mode = 2;
            X.pends[pid].sig_src_gpu = (int16_t)gpu_of_cu(c_, (uint32_t)cu);
            X.pends[pid].sig_addr = a_i;
            X.pends[pid].sig_val = ex.sdma_signal_val ? ex.sdma_signal_val : 1ull;
          }
          mshr_alloc(X, cu, pid, t);
          push_atomic(X, x, cu, a_i, t, pid, (uint32_t)i, t + (uint32_t)(i * wcpl), flags, W, in);
        }
        vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      case OP_CP_ASYNC: {
        ++X.S.vmem_insts;
        int nl = in.nlines > 0 ? (int)in.nlines : 1;
        if (W.exec_mask != ~0ull) {
          int act = popcnt64(W.exec_mask);
          nl = std::max(1, (nl * act + 63) / 64);
        }
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        nl = resolve_vmem_lines(W, X, in, u.pc, eff_addr, nl, lstep, line_addrs, 64);
        const uint8_t flags = mem_flags(in.aux);
        const MemMtype mt = mem_mtype(flags);
        const bool bypass_l1 = !c_.cp_async_l1 || ((flags & (MEM_SC0 | MEM_SC1 | MEM_NT)) != 0) ||
                               mt == MTYPE_UC || mt == MTYPE_CC;
        const int rcpl = (c_.l1_cpl > 0) ? c_.l1_cpl : 1;
        int g = (int)W.groups.size();
        W.groups.push_back(Group{nl, 0, -1});
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          const uint32_t tl1 = t + (uint32_t)(i * rcpl);
          if (!bypass_l1) {
            load_line_cycle(X, x, cu, u.wave, u.simd, a_i, -1, 0, g, t, (uint32_t)i, tl1, flags,
                            in.vc_class(), (uint8_t)in.domain(), in.mclass());
          } else {
            if (c_.cp_async_l1) ++X.S.l1_bypass;
            int pid = new_pend(X, -1, 0);
            X.pends[pid].w.push_back(Waiter{u.wave, -1, g, 0, false});
            mshr_alloc(X, cu, pid, t);
            push(X, x, cu, a_i, t, REQ_ASYNC, pid, (uint32_t)i, tl1, flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), false, (uint8_t)in.domain(), in.mclass());
          }
        }
        vmem_free_[cu] = t + (uint32_t)(nl * rcpl);
        vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      default: break;
    }
  }

  void load_line_cycle(XCtx& X, int x, int cu, int w, int simd, uint64_t addr, int16_t dst,
                       uint8_t dst_w, int g, uint32_t t, uint32_t sub, uint32_t tl1, uint8_t flags,
                       uint8_t vc_class = 0u, uint8_t domain = DOM_LOCAL, uint8_t mem_class = MC_ACT) {
    Wave& W = waves_[w];
    const uint32_t t_eff = tl1 > t ? tl1 : t;
    const uint32_t u1_pen = (c_.utcl1_entries > 0) ? utcl1_lookup(X, cu, addr, t_eff) : 0u;
    uint64_t line = line_of(c_, addr);
    size_t set = (size_t)cu * c_.l1_sets + swizzle_set(line, c_.l1_sets, 8);
    L1Line* ways = &l1_[set * c_.l1_ways];
    L1Line* vic = nullptr;
    L1Line* h = cache_lookup_l1(ways, c_.l1_ways, line, &vic);
    if (h) {
      h->last_use = t;
      if (h->pend >= 0) {
        X.pends[h->pend].w.push_back(Waiter{w, dst, g, dst_w, false, false, t, true});
      } else {
        uint32_t r = t_eff + u1_pen + (uint32_t)c_.l1_lat;
        if (h->ready > r) r = h->ready;
        --W.groups[g].remaining;
        if (r > W.groups[g].done) W.groups[g].done = r;
        if (dst >= 0 && W.groups[g].remaining == 0)
          queue_wb(cu, w, simd, dst, dst_w, W.groups[g].done, false);
        if (h->ready > t) ++X.S.l1_merge;
        else ++X.S.l1_hit;
      }
      return;
    }
    ++X.S.l1_miss;
    int pid = new_pend(X, (int)(vic - l1_.data()), line);
    X.pends[pid].w.push_back(Waiter{w, dst, g, dst_w, false});
    mshr_alloc(X, cu, pid, t);
    vic->tag = line; vic->last_use = t; vic->ready = INF32; vic->pend = pid;
    push(X, x, cu, addr, t, REQ_LD, pid, sub, tl1, flags, u1_pen, c_.utcl1_entries > 0,
         false, 0u, 0xFF, 0, 0, false, vc_class, false, domain, mem_class);
  }

  void exec_ctrl_or_sync(XCtx& X, int cu, int w, uint32_t cur_pc, const Inst& in, uint32_t t) {
    Wave& W = waves_[w];
    ++X.S.insts;
    if (W.cur_phase >= 0) {
      PhaseSpan& ps = touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t);
      ++ps.insts;
    }
    switch (in.op) {
      case OP_WAITCNT: {
        const uint32_t vm = in.aux & 0xFFu, lg = (in.aux >> 8) & 0xFFu, vs = (in.aux >> 16) & 0xFFu;
        if (vm != WAIT_NONE) {
          long need = (long)W.groups.size() - (long)vm;
          if (need > (long)W.grp_head) W.grp_head = (size_t)need;
        }
        if (vs != WAIT_NONE) {
        }
        if (lg != WAIT_NONE) {
          long need = (long)W.lgkm.size() - (long)lg;
          if (need > (long)W.lgkm_head) W.lgkm_head = (size_t)need;
        }
        break;
      }
      case OP_BARRIER: {
        ++X.S.barrier_insts;
        WgState& wg = wgs_[W.wg_idx];
        W.at_barrier = true;
        W.bar_wait_start_t = t;
        if (++wg.arrived >= wg.alive) {
          for (int k = 0; k < wg.size; ++k) {
            Wave& peer = waves_[wg.base_w + k];
            if (!peer.done) {
              if (lockstep_mode_ && peer.at_barrier && t > peer.bar_wait_start_t) {
                X.bar_wait_spans.push_back(EvWaitSpan{wg.kernel_idx, peer.bar_wait_start_t, t});
              }
              peer.at_barrier = false;
              peer.barrier_ready = t + 1;
            }
          }
          wg.arrived = 0;
        }
        break;
      }
      case OP_SETPRIO:
        W.prio = (uint8_t)(in.aux & 3u);
        break;
      case OP_NOP: {
        const uint32_t cyc = in.aux > 0 ? in.aux : 1u;
        W.nop_until = umax(W.nop_until, t + cyc);
        if (W.cur_phase >= 0) touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t + cyc);
        break;
      }
      case OP_BRANCH: {
        ++X.S.salu_insts;
        const uint32_t tgt = branch_target(in.aux);
        // Detect structured if-else pivot: unconditional jump from end of 'then' to 'endif' (> else_lbl)
        if (W.simt_sp > 0 && !W.simt_stk[W.simt_sp - 1].second_path &&
            tgt > W.simt_stk[W.simt_sp - 1].reconv_pc && tgt < W.tr->size()) {
          auto& fr = W.simt_stk[W.simt_sp - 1];
          const uint32_t else_pc = fr.next_pc;
          fr.reconv_pc = tgt;
          fr.second_path = true;
          W.exec_mask = fr.next_mask;
          W.unwind_exited_loops(else_pc);
          W.ibuf_cnt = 0; W.ibuf_head = 0;
          W.fetch_pc = else_pc; W.fetch_done = false;
          W.fetch_ready_t = t + (uint32_t)std::max(1, c_.branch_flush_lat);
          ++W.total_branches;
          ++X.S.branches_taken;
          break;
        }
        if (W.total_branches < kMaxDynBranches && tgt < W.tr->size()) {
          // Unwind any SIMT reconvergence frames bypassed by an unstructured jump
          while (W.simt_sp > 0 && (tgt >= W.simt_stk[W.simt_sp - 1].reconv_pc || tgt <= cur_pc)) {
            W.exec_mask = W.simt_stk[--W.simt_sp].saved_mask;
          }
          W.unwind_exited_loops(tgt);
          W.ibuf_cnt = 0; W.ibuf_head = 0;
          W.fetch_pc = tgt; W.fetch_done = false;
          W.fetch_ready_t = t + (uint32_t)std::max(1, c_.branch_flush_lat);
          ++W.total_branches;
          ++X.S.branches_taken;
        } else {
          ++X.S.branches_not_taken;
        }
        break;
      }
      case OP_CBRANCH: {
        ++X.S.salu_insts;
        const uint32_t tgt = branch_target(in.aux);
        const BranchMode mode = branch_mode(in.aux);
        if (mode == BR_EVENT) {
          // Event-driven spin wait: block until the watched signal satisfies the condition.
          const InstExt& ex = inst_ext(W, in);
          const bool unknown = signal_unknown_.count(in.addr) > 0;
          const bool sat = unknown || signal_cond(signal_peek(in.addr), ex.wait_val, ex.wait_op);
          if (sat) {
            ++X.S.branches_not_taken;
            break;
          }
          W.ev_wait = true;
          W.ev_wait_start_t = t;
          W.ev_pc = cur_pc;
          W.ev_tgt = tgt;
          W.ev_addr = in.addr;
          W.ev_val = ex.wait_val;
          W.ev_op = ex.wait_op;
          W.ev_poll = ex.wait_poll;
          W.ev_wake_t = (ex.wait_poll > 0) ? (t + (uint32_t)ex.wait_poll) : INF32;
          W.ev_deadline = (ex.wait_timeout > 0) ? (t + ex.wait_timeout) : INF32;
          ++X.S.ev_waits;
          if (!W.ev_queued) { W.ev_queued = true; X.new_waiters.push_back(w); }  // P0-1: dedup + deferred drain
          W.ibuf_cnt = 0;
          W.ibuf_head = 0;
          W.fetch_done = true;  // no speculative fetch past a blocking branch
          break;
        }
        // Check SIMT divergent forward branch BEFORE mutating loop/branch predictor state
        if ((in.exec_flags & 1u) && popcnt64(W.exec_mask) > 1 && W.simt_sp < 8 &&
            tgt > cur_pc && tgt < W.tr->size()) {
          // SIMT divergent forward branch:
          //   m_first falls through [cur_pc+1, tgt); m_second takes branch to tgt.
          //   Flush speculative ibuf so Stage 1-2 fetch cannot skip reconv_pc = tgt.
          //   If an if-else OP_BRANCH is encountered before tgt, OP_BRANCH switches to m_second at tgt;
          //   otherwise (plain if), reaching reconv_pc = tgt reconverges m_first and m_second to m_orig.
          const uint64_t m_orig = W.exec_mask;
          const int half_n = popcnt64(m_orig) / 2;
          uint64_t m_first = 0ull;
          int taken_bits = 0;
          for (uint64_t tmp = m_orig; tmp && taken_bits < half_n; tmp &= (tmp - 1ull), ++taken_bits) {
            m_first |= (tmp & (~tmp + 1ull));
          }
          const uint64_t m_second = m_orig & ~m_first;
          if (m_first && m_second) {
            W.simt_stk[W.simt_sp++] = Wave::SimtFrame{tgt, tgt, m_second, m_orig, false};
            W.exec_mask = m_first;
            W.ibuf_cnt = 0; W.ibuf_head = 0;
            W.fetch_pc = cur_pc + 1u; W.fetch_done = (W.fetch_pc >= W.tr->size());
            W.fetch_ready_t = t + 1u;
            ++X.S.simt_div_branches;
            ++X.S.branches_not_taken;
            break;
          }
        }
        CfgBranchState* st = W.get_br_state(cur_pc);
        bool taken = false;
        if (W.total_branches < kMaxDynBranches && tgt < W.tr->size()) {
          if (mode == BR_LOOP) {
            const uint32_t trip = (uint32_t)in.nlines;
            if (trip > 1u && (st->iters + 1u) < trip) {
              taken = true; ++st->iters; st->loop_tgt = tgt; st->loop_stride = in.addr; W.loop_addr_off += in.addr;
              if (m1_dom_loop_pc_ != INF32 && cur_pc == m1_dom_loop_pc_) {
                ++W.m1_loop_iters;
                W.m1_last_iter_t = t;
              }
            } else {
              W.loop_addr_off -= (uint64_t)st->iters * in.addr;
              st->iters = 0;
            }
          } else if (mode == BR_MASK) {
            taken = ((in.addr >> (st->execs & 63u)) & 1ull) != 0;
            ++st->execs;
          } else {
            const bool wg_uni = (in.exec_flags & EXEC_WG_UNIFORM) != 0;
            const uint64_t seed_hi = wg_uni ? (uint64_t)W.wg_seed : (uint64_t)W.wave_seed;
            const uint64_t pc_key = (wg_uni && in.byte_pc != 0u) ? (uint64_t)in.byte_pc : (uint64_t)cur_pc;
            const uint64_t h = splitmix64((seed_hi << 32) ^ (pc_key << 16) ^ (uint64_t)st->execs);
            ++st->execs;
            taken = (h % 10000ull) < (uint64_t)in.nlines;
          }
        }
        if (taken) {
          while (W.simt_sp > 0 && tgt >= W.simt_stk[W.simt_sp - 1].reconv_pc) {
            W.exec_mask = W.simt_stk[--W.simt_sp].saved_mask;
          }
          if (mode != BR_LOOP) W.unwind_exited_loops(tgt);
          W.ibuf_cnt = 0; W.ibuf_head = 0;
          W.fetch_pc = tgt; W.fetch_done = false;
          W.fetch_ready_t = t + (uint32_t)std::max(1, c_.branch_flush_lat);
          ++W.total_branches;
          ++X.S.branches_taken;
        } else {
          ++X.S.branches_not_taken;
        }
        break;
      }
      case OP_SDMA: {
        // Offload copy engine put: models local HBM/L2 reads from sdma_src + deferred deterministic commit.
        const InstExt& ex = inst_ext(W, in);
        const uint64_t sig_addr = resolved_sig_addr(W, ex.sdma_signal_addr);
        const uint64_t nbytes = (uint64_t)in.aux;
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const int raw_dst = (int)home_gpu(c_, in.addr);
        const int dst_gpu = c_.force_peer_local ? gpu : raw_dst;
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        emit_sdma_src_reads(X, (int)sx, cu, t, ex.sdma_src, nbytes, in.vc_class(), in.mclass());
        note_domain_stat(X, (uint8_t)in.domain(), nbytes);
        const bool has_sig = (sig_addr != 0) || (ex.has_explicit_signal != 0);
        ++X.S.sdma_ops;
        X.S.sdma_bytes += nbytes;
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_PUT, in.vc_class(), (uint8_t)(has_sig ? 1u : 0u),
                                       (int16_t)gpu, (int16_t)dst_gpu, -1, nbytes, in.addr,
                                       sig_addr, ex.sdma_signal_val});
        break;
      }
      case OP_SDMA_BCST: {
        const InstExt& ex = inst_ext(W, in);
        const uint64_t sig_addr = resolved_sig_addr(W, ex.sdma_signal_addr);
        const uint64_t nbytes = (uint64_t)in.aux;
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const int raw_d1 = (int)home_gpu(c_, in.addr);
        const int raw_d2 = (ex.peer_gpu2 >= 0) ? (int)ex.peer_gpu2 : (int)home_gpu(c_, ex.dst_addr2);
        const int d1 = c_.force_peer_local ? gpu : raw_d1;
        const int d2 = c_.force_peer_local ? gpu : raw_d2;
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        emit_sdma_src_reads(X, (int)sx, cu, t, ex.sdma_src, nbytes, in.vc_class(), in.mclass());
        note_domain_stat(X, (uint8_t)in.domain(), nbytes * 2ull);
        const bool has_sig = (sig_addr != 0) || (ex.has_explicit_signal != 0);
        ++X.S.sdma_ops;
        ++X.S.sdma_bcst_ops;
        X.S.sdma_bytes += nbytes * 2ull;
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_BCST, in.vc_class(), (uint8_t)(has_sig ? 1u : 0u),
                                       (int16_t)gpu, (int16_t)d1, (int16_t)d2, nbytes, in.addr,
                                       sig_addr, ex.sdma_signal_val});
        break;
      }
      case OP_SDMA_ATOMIC: {
        const InstExt& ex = inst_ext(W, in);
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const int raw_dst = (int)home_gpu(c_, in.addr);
        const int dst_gpu = c_.force_peer_local ? gpu : raw_dst;
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        ++X.S.sdma_ops;
        ++X.S.sdma_atomic_ops;
        X.S.sdma_bytes += 64ull;
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_ATOMIC, in.vc_class(), 1u,
                                       (int16_t)gpu, (int16_t)dst_gpu, -1, 64ull, in.addr,
                                       0ull, ex.sdma_signal_val});
        break;
      }
      case OP_SDMA_QUIET: {
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_QUIET, 0u, 0u, (int16_t)gpu, -1, -1, 0ull, 0ull, 0ull, 0ull});
        W.at_fence = true;  // hold wave until drain_sdma_evs() commits cross-XCD SDMA ops
        break;
      }
      case OP_FENCE: {
        const int fx = cu / c_.cu_per_xcd;
        exec_fence(X, fx, cu, w, W, in, t, true);
        break;
      }
      case OP_CLAIM_TICKET:
      case OP_CLAIM_TILE: {
        const int cx = cu / c_.cu_per_xcd;
        exec_claim(X, cx, cu, w, W, cur_pc, in, t, true);
        break;
      }
      case OP_EXIT:
        if (W.cur_phase >= 0) touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t);
        W.done = true; W.finish = t;
        on_wave_done(X, cu, w, t);
        break;
      default: break;
    }
  }

  void run_window_cycle(int x, uint32_t s0, uint32_t s1) {
    XCtx& X = ctx_[x];
    const int S = c_.isa ? c_.simd_per_cu : 1;
    const int n = c_.waves_per_cu;
    const int rfb = std::max(1, std::min(16, c_.rf_banks));
    const int ibuf_cap = std::max(1, std::min((int)Wave::kMaxIBuf, c_.ibuf_entries));
    const int cu0 = x * c_.cu_per_xcd, cu1 = cu0 + c_.cu_per_xcd;
    int cand[256];
    int oc_ord[256];

    for (uint32_t t = s0; t < s1; ++t) {
      if (X.alive == 0) break;
      const int active_simd = (int)(t % (uint32_t)S);
      bool xcd_all_idle = true;

      for (int cu = cu0; cu < cu1; ++cu) {
        if (cu_alive_[cu] == 0) continue;
        CuPipeState& cp = cu_pipe_[cu];
        bool cu_did_wb = false;
        // CDNA3/4 1R1W RF banks with independent VGPR (0..255) & AGPR (256..511) bank arrays
        bool vgpr_wr_used[4][16] = {{false}};
        bool agpr_wr_used[4][16] = {{false}};
        bool vgpr_rd_used[4][16] = {{false}};
        bool agpr_rd_used[4][16] = {{false}};
        bool any_rf_conflict = false;

        // ---------------- Stage 6: Writeback Crossbar + 1R1W Separate VGPR/AGPR Write Arbiter
        if (!cp.wb_q.empty()) {
          size_t keep = 0;
          for (size_t i = 0; i < cp.wb_q.size(); ++i) {
            InflightWb& wb = cp.wb_q[i];
            if (wb.ready_t > t) {
              cp.wb_q[keep++] = wb;
              continue;
            }
            cu_did_wb = true;
            bool retired = true;
            if (wb.dst >= 0 && wb.dst < 512) {
              // Track banks claimed by THIS instruction in the current cycle so multi-beat
              // wide writebacks (dst_w > rf_banks, e.g. 32x32 MFMA) are not miscounted as bank conflicts
              bool self_vgpr[16] = {false};
              bool self_agpr[16] = {false};
              while (wb.written < wb.dst_w) {
                const int reg = (int)wb.dst + (int)wb.written;
                if (reg >= 512) { ++wb.written; continue; }
                const bool is_v = (reg < 256);
                bool* b_arr = is_v ? vgpr_wr_used[wb.simd] : agpr_wr_used[wb.simd];
                bool* s_arr = is_v ? self_vgpr : self_agpr;
                const int b = rf_bank_of(cu, wb.wave, reg, rfb);
                if (!b_arr[b]) {
                  b_arr[b] = true;
                  s_arr[b] = true;
                  ++wb.written;
                } else {
                  if (!s_arr[b]) {
                    ++X.S.wb_bank_conflicts;
                    any_rf_conflict = true;
                  }
                  retired = false;
                  break;
                }
              }
            }
            if (!retired) {
              cp.wb_q[keep++] = wb;
              continue;
            }
            Wave& W = waves_[wb.wave];
            if (W.pending_wb > 0) --W.pending_wb;
            if (wb.dst >= 0 && wb.dst < 512 && W.pending_vec_wb > 0) --W.pending_vec_wb;
            const int end = std::min((int)kRegs, (int)wb.dst + (int)wb.dst_w);
            for (int r = wb.dst; r < end; ++r) {
              if (W.reg_pending_wr[r] > 0) --W.reg_pending_wr[r];
              if (W.reg_pending_wr[r] == 0) W.reg_ready[r] = t;
              if (wb.is_mfma) W.set_mfma_reg((int16_t)r);
              else W.clear_mfma_reg((int16_t)r);
            }
          }
          cp.wb_q.resize(keep);
        }

        // Build oldest-first (ascending issue_seq) order over active Operand Collector entries
        int oc_n = 0;
        if (cp.oc_active > 0) {
          const int oc_lim = std::min<int>((int)cp.oc.size(), 256);
          for (int i = 0; i < oc_lim; ++i) {
            if (cp.oc[i].active) oc_ord[oc_n++] = i;
          }
          for (int i = 1; i < oc_n; ++i) {
            const int key = oc_ord[i];
            const uint32_t ks = cp.oc[key].issue_seq;
            int j = i - 1;
            while (j >= 0 && cp.oc[oc_ord[j]].issue_seq > ks) {
              oc_ord[j + 1] = oc_ord[j];
              --j;
            }
            oc_ord[j + 1] = key;
          }
        }

        // ---------------- Stage 5: Execute Dispatch (Oldest-First + Per-Wave In-Order VMEM/LGKM)
        if (oc_n > 0) {
          bool simd_alu_disp[4] = {false, false, false, false};
          for (int oi = 0; oi < oc_n; ++oi) {
            CollectorUnit& u = cp.oc[oc_ord[oi]];
            if (!u.active || !u.all_ready()) continue;
            if (u.inst.op == OP_ALU && simd_alu_disp[u.simd]) continue;
            if (!exec_unit_ready_cycle(cu, u, t)) continue;
            // Preserve per-wave program order for VMEM (vmcnt) and LGKM (lgkmcnt) operations
            if (is_vmem_op(u.inst.op) || is_lgkm_op(u.inst.op)) {
              const bool vmem_dom = is_vmem_op(u.inst.op);
              bool blocked_by_older = false;
              for (int oj = 0; oj < oi; ++oj) {
                const CollectorUnit& v = cp.oc[oc_ord[oj]];
                if (!v.active || v.wave != u.wave) continue;
                if (vmem_dom ? is_vmem_op(v.inst.op) : is_lgkm_op(v.inst.op)) {
                  blocked_by_older = true;
                  break;
                }
              }
              if (blocked_by_older) continue;
            }
            if (u.inst.op == OP_ALU) simd_alu_disp[u.simd] = true;
            CollectorUnit copy = u;
            u.active = false;
            --cp.oc_active;
            if (waves_[copy.wave].oc_inflight > 0) --waves_[copy.wave].oc_inflight;
            exec_from_oc(X, x, cu, copy, t);
          }
        }

        // ---------------- Stage 4: Operand Collector 1R1W 4-Bank Read Arbiter (Oldest-First, 1 word/operand/clk)
        if (oc_n > 0)
        for (int oi = 0; oi < oc_n; ++oi) {
          CollectorUnit& u = cp.oc[oc_ord[oi]];
          if (!u.active || u.all_ready()) continue;
          for (int k = 0; k < 4; ++k) {
            if (u.rem_words[k] == 0) continue;
            const int16_t reg = (int16_t)(u.regs[k] + u.cur_off[k]);
            if (reg < 0 || reg >= 512) {
              // SGPR dedicated read port
              u.rem_words[k] = 0;
              continue;
            }
            bool* b_arr = (reg < 256) ? vgpr_rd_used[u.simd] : agpr_rd_used[u.simd];
            const int b = rf_bank_of(cu, u.wave, (int)reg, rfb);
            if (!b_arr[b]) {
              b_arr[b] = true;
              --u.rem_words[k];
              ++u.cur_off[k];
            } else {
              ++X.S.rf_bank_conflicts;
              any_rf_conflict = true;
            }
          }
        }
        if (any_rf_conflict) ++X.S.stall_rf_bank;

        // ---------------- Stage 3: Scoreboard + CU-Level Issue (1 vector/SIMD/4clk + 1 co-issue)
        auto try_issue_wave = [&](int w, bool allow_vec, bool allow_nonvec, StallReason& best_stall) -> int {
          Wave& W = waves_[w];
          if (W.done) return 0;
          if (W.ibuf_cnt == 0) {
            if (!W.fetch_done && best_stall == STALL_DONE) best_stall = STALL_IFETCH;
            return 0;
          }
          const Wave::IBufSlot& slot = W.ibuf[W.ibuf_head];
          const Inst in_resolved = W.binding.active ? resolved_inst(W, slot.pc) : (*W.tr)[slot.pc];
          const Inst& in = in_resolved;
          const bool is_vec = is_vector_issue_op(in.op);
          if (is_vec && !allow_vec) return 0;
          if (!is_vec && !allow_nonvec) return 0;

          const StallReason sr = check_ready_cycle(cu, w, in, t);
          if (sr != STALL_NONE) {
            if (best_stall == STALL_DONE && sr != STALL_DONE) best_stall = sr;
            return 0;
          }
          if (is_ctrl_or_sync_op(in.op)) {
            uint32_t pc = slot.pc;
            if (slot.enter_phase >= 0) switch_wave_phase(X, cu, W, slot.enter_phase, t);
            W.ibuf_head = (W.ibuf_head + 1) % Wave::kMaxIBuf;
            --W.ibuf_cnt;
            exec_ctrl_or_sync(X, cu, w, pc, in, t);
            return is_vec ? 1 : 2;
          }
          // Allocate Operand Collector unit
          int oc_idx = -1;
          for (int i = 0; i < (int)cp.oc.size(); ++i) {
            if (!cp.oc[i].active) { oc_idx = i; break; }
          }
          if (oc_idx < 0) {
            if (best_stall == STALL_DONE) best_stall = STALL_OC_FULL;
            return 0;
          }
          if (slot.enter_phase >= 0) switch_wave_phase(X, cu, W, slot.enter_phase, t);
          // Pop IBuffer & populate Collector Unit
          CollectorUnit& u = cp.oc[oc_idx];
          u = CollectorUnit{};
          u.active = true;
          ++cp.oc_active;
          u.wave = w;
          u.simd = simd_of(cu, w);
          u.pc = slot.pc;
          u.issue_t = t;
          u.issue_seq = cp.oc_seq++;
          u.min_lead = oc_min_lead(W, in);
          u.phase_id = W.cur_phase;
          u.loop_addr_off = slot.loop_addr_off;
          u.inst = in;
          const int16_t sregs[4] = {in.src0, in.src1, in.src2, in.src3};
          for (int k = 0; k < 4; ++k) {
            u.regs[k] = sregs[k];
            u.rem_words[k] = oc_src_words(W, in, k);
            u.cur_off[k] = 0;
          }
          W.ibuf_head = (W.ibuf_head + 1) % Wave::kMaxIBuf;
          --W.ibuf_cnt;
          ++W.oc_inflight;
          if (is_vec) cp.simd_issue_free[u.simd] = t + (uint32_t)S;

          // Reserve destination register range in Scoreboard (RAW + WAW protection; symmetric with WB)
          const uint8_t dw = eff_dst_width(in);
          if (in.dst >= 0 && in.dst < kRegs && dw > 0) {
            ++W.pending_wb;
            if (in.dst < 512) ++W.pending_vec_wb;
            const int end = std::min((int)kRegs, (int)in.dst + (int)dw);
            for (int r = in.dst; r < end; ++r) {
              ++W.reg_pending_wr[r];
              W.reg_wr_op[r] = in.op;
              W.reg_ready[r] = INF32;
            }
          }
          if (supports_dst1(in.op) && in.dst1 >= 0 && in.dst1 < kRegs) {
            ++W.pending_wb;
            if (in.dst1 < 512) ++W.pending_vec_wb;
            ++W.reg_pending_wr[in.dst1];
            W.reg_wr_op[in.dst1] = in.op;
            W.reg_ready[in.dst1] = INF32;
          }
          return is_vec ? 1 : 2;
        };

        int& last = last_[(size_t)cu * S + active_simd];
        int nc = 0;
        if (pol_ == SchedPolicy::GTO) {
          if (last % S == active_simd) cand[nc++] = last;
          for (int k = active_simd; k < n; k += S) if (k != last) cand[nc++] = k;
        } else {
          int m = 0; for (int k = active_simd; k < n; k += S) ++m;
          int start = (last % S == active_simd) ? (last - active_simd) / S + 1 : 0;
          for (int i = 0; i < m; ++i) cand[nc++] = active_simd + ((start + i) % m) * S;
        }
        bool any_prio = false;
        for (int i = 0; i < nc; ++i) if (waves_[cu * n + cand[i]].prio > 0) any_prio = true;
        if (any_prio && nc > 1) {
          for (int i = 1; i < nc; ++i) {
            int key = cand[i]; uint8_t kp = waves_[cu * n + key].prio; int j = i - 1;
            while (j >= 0 && waves_[cu * n + cand[j]].prio < kp) { cand[j + 1] = cand[j]; --j; }
            cand[j + 1] = key;
          }
        }
        bool issued_vec = false, issued_nonvec = false;
        StallReason first_stall = STALL_DONE;
        for (int i = 0; i < nc; ++i) {
          int res = try_issue_wave(cu * n + cand[i], !issued_vec, !issued_nonvec, first_stall);
          if (res == 1) { issued_vec = true; last = cand[i]; }
          else if (res == 2) { issued_nonvec = true; if (!issued_vec) last = cand[i]; }
          if (issued_vec && issued_nonvec) break;
        }
        // Co-issue 1 non-vector (SALU/SMEM/VMEM/LDS/CTRL) from another SIMD if unused this cycle
        if (!issued_nonvec && S > 1) {
          StallReason dummy = STALL_DONE;
          for (int k = 0; k < n; ++k) {
            if (k % S == active_simd) continue;
            if (try_issue_wave(cu * n + k, false, true, dummy) == 2) { issued_nonvec = true; break; }
          }
        }
        if (!issued_vec && !issued_nonvec && first_stall != STALL_DONE) record_stall(X, first_stall);
        bool cu_did_fetch = false;

        // ---------------- Stage 1-2: Fetch & Decode into per-Wave IBuffer (1 wave/clk/CU + SQC I-Cache)
        // Unique per-(cu, t) sub-sequence for SQC demand + prefetch requests prevents gseq collisions
        X.cur_io_scale_x16 = 16u;
        uint32_t sqc_sub_seq = 0u;
        for (int k = 0; k < n; ++k) {
          const int lw = (cp.fetch_rr + k) % n;
          const int fw = cu * n + lw;
          Wave& W = waves_[fw];
          if (W.done || W.at_fence || W.fetch_done || W.fetch_ready_t == INF32 || t < W.fetch_ready_t || W.ibuf_cnt >= ibuf_cap) continue;
          // Stall speculative fetch while an unresolved branch sits in ibuf (preserves loop_stk & loop_addr_off)
          bool has_pending_br = false;
          for (int bi = 0; bi < W.ibuf_cnt; ++bi) {
            const uint8_t bop = (*W.tr)[W.ibuf[(W.ibuf_head + bi) % Wave::kMaxIBuf].pc].op;
            if (bop == OP_BRANCH || bop == OP_CBRANCH) { has_pending_br = true; break; }
          }
          if (has_pending_br) continue;
          advance_loop_ctrl_fetch(W);
          if (W.fetch_done) continue;
          // SIMT reconvergence check (drain older ibuf/OC instructions before restoring exec_mask)
          if (W.simt_sp > 0 && W.fetch_pc >= W.simt_stk[W.simt_sp - 1].reconv_pc) {
            if (W.ibuf_cnt > 0 || W.oc_inflight > 0) continue;
            while (W.simt_sp > 0 && W.fetch_pc >= W.simt_stk[W.simt_sp - 1].reconv_pc) {
              W.exec_mask = W.simt_stk[--W.simt_sp].saved_mask;
            }
          }
          // Shared 64 KB 8-way (configurable) SQC I-Cache lookup (64B line, XCD-local pair)
          if (c_.sqc_en && !sqc_.empty()) {
            const Inst& fin = (*W.tr)[W.fetch_pc];
            const uint64_t code_off = (fin.byte_pc != 0) ? (uint64_t)fin.byte_pc : ((uint64_t)W.fetch_pc * (uint64_t)fin.inst_bytes);
            const uint64_t code_va = synthetic_va(cu, 0u, code_off);
            const uint64_t iline = code_va >> 6;
            const int sqc_id = sqc_of_cu(cu);
            const size_t set = (size_t)sqc_id * (size_t)c_.sqc_sets + (size_t)(iline % (uint64_t)c_.sqc_sets);
            L1Line* ways = &sqc_[set * (size_t)c_.sqc_ways];
            L1Line* vic = nullptr;
            L1Line* h = cache_lookup_l1(ways, c_.sqc_ways, iline, &vic);
            if (h) {
              h->last_use = t;
              ++X.S.sqc_hit;
              if (c_.sqc_prefetch > 0 && iline != W.last_sqc_line) {
                const uint64_t pf_va = synthetic_va(cu, 0u, code_off + (uint64_t)c_.sqc_prefetch * 64ull);
                const uint64_t pf_line = pf_va >> 6;
                const size_t pf_set = (size_t)sqc_id * (size_t)c_.sqc_sets + (size_t)(pf_line % (uint64_t)c_.sqc_sets);
                L1Line* pf_ways = &sqc_[pf_set * (size_t)c_.sqc_ways];
                L1Line* pf_vic = nullptr;
                L1Line* pf_h = cache_lookup_l1(pf_ways, c_.sqc_ways, pf_line, &pf_vic);
                if (!pf_h && pf_vic && pf_vic->pend < 0) {
                  int ppid = new_pend(X, (int)(pf_vic - sqc_.data()), pf_line);
                  X.pends[ppid].cache_kind = 1;
                  pf_vic->tag = pf_line; pf_vic->last_use = t; pf_vic->ready = INF32; pf_vic->pend = ppid;
                  push(X, x, cu, pf_va, t, REQ_LD, ppid, sqc_sub_seq++, t, MEM_NONE, 0u, false, true, 2u);
                  ++X.S.sqc_pf;
                }
              }
              W.last_sqc_line = iline;
              if (h->pend >= 0) {
                W.fetch_ready_t = INF32;
                X.pends[h->pend].w.push_back(Waiter{fw, -2, -1, 0, false, false});
                continue;
              } else if (h->ready > t) {
                W.fetch_ready_t = h->ready;
                continue;
              }
            } else {
              ++X.S.sqc_miss;
              W.last_sqc_line = iline;
              W.fetch_ready_t = INF32;
              int pid = new_pend(X, (int)(vic - sqc_.data()), iline);
              X.pends[pid].cache_kind = 1;  // SQC
              X.pends[pid].w.push_back(Waiter{fw, -2, -1, 0, false, false});
              vic->tag = iline; vic->last_use = t; vic->ready = INF32; vic->pend = pid;
              push(X, x, cu, code_va, t, REQ_LD, pid, sqc_sub_seq++, t, MEM_NONE, 0u, false, true, 2u);
              // Hardware SQC next-line stream prefetcher (non-blocking)
              for (int pf = 1; pf <= c_.sqc_prefetch; ++pf) {
                const uint64_t pf_va = synthetic_va(cu, 0u, code_off + (uint64_t)pf * 64ull);
                const uint64_t pf_line = pf_va >> 6;
                const size_t pf_set = (size_t)sqc_id * (size_t)c_.sqc_sets + (size_t)(pf_line % (uint64_t)c_.sqc_sets);
                L1Line* pf_ways = &sqc_[pf_set * (size_t)c_.sqc_ways];
                L1Line* pf_vic = nullptr;
                L1Line* pf_h = cache_lookup_l1(pf_ways, c_.sqc_ways, pf_line, &pf_vic);
                if (!pf_h && pf_vic && pf_vic->pend < 0) {
                  int ppid = new_pend(X, (int)(pf_vic - sqc_.data()), pf_line);
                  X.pends[ppid].cache_kind = 1;
                  pf_vic->tag = pf_line; pf_vic->last_use = t; pf_vic->ready = INF32; pf_vic->pend = ppid;
                  push(X, x, cu, pf_va, t, REQ_LD, ppid, sqc_sub_seq++, t, MEM_NONE, 0u, false, true, 2u);
                  ++X.S.sqc_pf;
                }
              }
              cp.fetch_rr = (lw + 1) % n;
              break;
            }
          }
          // Real CDNA3/4 SQC fetches a 32-byte fetch packet (up to 4 instructions on the same 64B line) per cycle
          int fetched_bytes = 0;
          const uint64_t pkt_line = (c_.sqc_en && !sqc_.empty())
              ? (synthetic_va(cu, 0u,
                              ((*W.tr)[W.fetch_pc].byte_pc != 0)
                                  ? (uint64_t)(*W.tr)[W.fetch_pc].byte_pc
                                  : ((uint64_t)W.fetch_pc * (uint64_t)(*W.tr)[W.fetch_pc].inst_bytes)) >> 6)
              : 0ull;
          while (!W.fetch_done && W.ibuf_cnt < ibuf_cap && fetched_bytes < 32) {
            advance_loop_ctrl_fetch(W);
            if (W.fetch_done) break;
            // Never fetch across a pending SIMT reconvergence point inside a 32B fetch packet
            if (W.simt_sp > 0 && W.fetch_pc >= W.simt_stk[W.simt_sp - 1].reconv_pc) break;
            const Inst& cur_f = (*W.tr)[W.fetch_pc];
            if (fetched_bytes > 0 && c_.sqc_en && !sqc_.empty()) {
              const uint64_t next_off = (cur_f.byte_pc != 0) ? (uint64_t)cur_f.byte_pc
                                                             : ((uint64_t)W.fetch_pc * (uint64_t)cur_f.inst_bytes);
              const uint64_t next_line = synthetic_va(cu, 0u, next_off) >> 6;
              if (next_line != pkt_line) break;
            }
            const int tail = (W.ibuf_head + W.ibuf_cnt) % Wave::kMaxIBuf;
            W.ibuf[tail] = Wave::IBufSlot{(uint32_t)W.fetch_pc, W.loop_addr_off, W.pending_fetch_phase, true};
            W.pending_fetch_phase = -1;
            ++W.ibuf_cnt;
            ++W.fetch_pc;
            fetched_bytes += (int)cur_f.inst_bytes;
            if (cur_f.op == OP_EXIT) { W.fetch_done = true; break; }
            if (cur_f.op == OP_BRANCH || cur_f.op == OP_CBRANCH) break;
            if (W.fetch_pc >= W.tr->size()) W.fetch_done = true;
          }
          W.fetch_ready_t = t + 1u;
          cp.fetch_rr = (lw + 1) % n;
          cu_did_fetch = true;
          break;
        }
        if (cu_did_wb || cp.oc_active > 0 || issued_vec || issued_nonvec || cu_did_fetch) {
          xcd_all_idle = false;
        }
      }

      // Exact zero-loss CU idle fast-skip across all alive CUs on this XCD when no WB, OC,
      // issue, or fetch progressed on cycle t. Computes the exact minimum timestamp at which
      // any wake/flip condition can change and preserves bit-exact per-SIMD stall histograms.
      if (xcd_all_idle && t + 2u < s1) {
        uint32_t min_wake = s1;
        auto bump_wake = [&](uint32_t ft) {
          if (ft > t && ft < min_wake) min_wake = ft;
        };
        for (int cu = cu0; cu < cu1 && min_wake > t + 2u; ++cu) {
          if (cu_alive_[cu] == 0) continue;
          const CuPipeState& cp = cu_pipe_[cu];
          for (const InflightWb& wb : cp.wb_q) bump_wake(wb.ready_t);
          if (c_.vmem_q_cap > 0) {
            for (uint32_t r : vmem_q_rel_[cu]) bump_wake(r);
          }
          if (c_.l1_mshr > 0) {
            for (uint32_t r : mshr_rel_[cu]) bump_wake(r);
          }
          for (int lw = 0; lw < n && min_wake > t + 2u; ++lw) {
            const int w = cu * n + lw;
            const Wave& W = waves_[w];
            if (W.done) continue;
            // Fetch wake condition
            if (!W.at_fence && !W.fetch_done && W.fetch_ready_t != INF32 && W.ibuf_cnt < ibuf_cap) {
              bump_wake(W.fetch_ready_t);
            }
            if (W.ibuf_cnt == 0) continue;
            if (W.barrier_ready > t) bump_wake(W.barrier_ready);
            if (W.nop_until > t) bump_wake(W.nop_until);
            if (W.ev_wait && W.ev_wake_t != INF32) bump_wake(W.ev_wake_t);
            const Wave::IBufSlot& slot = W.ibuf[W.ibuf_head];
            const Inst in_resolved = W.binding.active ? resolved_inst(W, slot.pc) : (*W.tr)[slot.pc];
            const Inst& in = in_resolved;
            // Register RAW wake times
            auto bump_raw = [&](int16_t base, uint8_t width, int src_idx) {
              if (base < 0 || width == 0) return;
              const int end_r = std::min((int)kRegs, (int)base + (int)width);
              for (int r = base; r < end_r; ++r) {
                uint32_t rt = W.reg_ready[r];
                if (rt == INF32) continue;
                int ex = wait_state_extra(W, (int16_t)r, in.op, src_idx);
                if (ex > 0) rt += (uint32_t)ex;
                bump_wake(rt);
              }
            };
            bump_raw(in.src0, eff_src_width(in, 0), 0);
            bump_raw(in.src1, eff_src_width(in, 1), 1);
            bump_raw(in.src2, eff_src_width(in, 2), 2);
            bump_raw(in.src3, eff_src_width(in, 3), 3);
            // Waitcnt / Exit / Fence / Claim group & lgkm completion times
            if (in.op == OP_WAITCNT || in.op == OP_EXIT || in.op == OP_FENCE ||
                in.op == OP_CLAIM_TICKET || in.op == OP_CLAIM_TILE) {
              for (size_t i = W.grp_head; i < W.groups.size(); ++i) {
                if (W.groups[i].remaining == 0 && W.groups[i].done != INF32) bump_wake(W.groups[i].done);
              }
              for (size_t i = W.lgkm_head; i < W.lgkm.size(); ++i) {
                if (W.lgkm[i] != INF32) bump_wake(W.lgkm[i]);
              }
            }
            // Functional-unit / issue-port free times
            const uint32_t lead = (uint32_t)oc_min_lead(W, in);
            const int simd = simd_of(cu, w);
            const size_t sl = (size_t)cu * (size_t)S + (size_t)simd;
            if (is_vector_issue_op(in.op)) {
              // On cycle t, vector ops on simd != active_simd are not eligible yet; if one is already
              // ready (STALL_NONE), wake at its next active_simd turn rather than skipping past it.
              if (simd != active_simd && check_ready_cycle(cu, w, in, t) == STALL_NONE) {
                const uint32_t dist = (uint32_t)((simd + S - active_simd) % S);
                bump_wake(t + dist);
              }
              bump_wake(cp.simd_issue_free[simd]);
              if (in.op == OP_MMA && mma_free_[sl] > lead) bump_wake(mma_free_[sl] - lead);
              if (in.op == OP_SFU && sfu_free_[sl] > lead) bump_wake(sfu_free_[sl] - lead);
              if (c_.mfma_coexec && valu_port_free_[sl] > lead) bump_wake(valu_port_free_[sl] - lead);
            } else if (in.op == OP_LDS || in.op == OP_LDS_ATOMIC) {
              if (smem_free_[cu] > lead) bump_wake(smem_free_[cu] - lead);
            } else if (is_vmem_op(in.op)) {
              if (vmem_free_[cu] > lead) bump_wake(vmem_free_[cu] - lead);
            }
          }
        }
        if (min_wake > t + 2u) {
          const uint32_t skip_span = (min_wake - 1u) - t;  // cycles [t+1, min_wake)
          const uint32_t q = skip_span / (uint32_t)S;
          const uint32_t rem = skip_span % (uint32_t)S;
          for (int cu = cu0; cu < cu1; ++cu) {
            if (cu_alive_[cu] == 0) continue;
            for (int s_idx = 0; s_idx < S; ++s_idx) {
              const uint32_t off = ((uint32_t)s_idx + (uint32_t)S - (uint32_t)((t + 1u) % (uint32_t)S)) % (uint32_t)S;
              const uint32_t cnt = q + (off < rem ? 1u : 0u);
              if (cnt == 0u) continue;
              const int last_s = last_[(size_t)cu * S + s_idx];
              int nc_s = 0;
              if (pol_ == SchedPolicy::GTO) {
                if (last_s % S == s_idx) cand[nc_s++] = last_s;
                for (int k = s_idx; k < n; k += S) if (k != last_s) cand[nc_s++] = k;
              } else {
                int m = 0; for (int k = s_idx; k < n; k += S) ++m;
                int start = (last_s % S == s_idx) ? (last_s - s_idx) / S + 1 : 0;
                for (int i = 0; i < m; ++i) cand[nc_s++] = s_idx + ((start + i) % m) * S;
              }
              bool any_p = false;
              for (int i = 0; i < nc_s; ++i) if (waves_[cu * n + cand[i]].prio > 0) any_p = true;
              if (any_p && nc_s > 1) {
                for (int i = 1; i < nc_s; ++i) {
                  int key = cand[i]; uint8_t kp = waves_[cu * n + key].prio; int j = i - 1;
                  while (j >= 0 && waves_[cu * n + cand[j]].prio < kp) { cand[j + 1] = cand[j]; --j; }
                  cand[j + 1] = key;
                }
              }
              StallReason fs = STALL_DONE;
              for (int i = 0; i < nc_s; ++i) {
                const Wave& W = waves_[cu * n + cand[i]];
                if (W.done) continue;
                if (W.ibuf_cnt == 0) {
                  if (!W.fetch_done) { fs = STALL_IFETCH; break; }
                  continue;
                }
                const Wave::IBufSlot& slot = W.ibuf[W.ibuf_head];
                const Inst in_resolved = W.binding.active ? resolved_inst(W, slot.pc) : (*W.tr)[slot.pc];
                const StallReason sr = check_ready_cycle(cu, cu * n + cand[i], in_resolved, t);
                if (sr != STALL_DONE) { fs = sr; break; }
              }
              if (fs != STALL_DONE) record_stall(X, fs, (uint64_t)cnt);
            }
          }
          t = min_wake - 1u;  // loop ++t lands exactly on min_wake
        }
      }
    }
  }

  void run_window_cdna(int x, uint32_t s0, uint32_t s1) {
    XCtx& X = ctx_[x];
    const int S = c_.simd_per_cu, n = c_.waves_per_cu;
    const int cu0 = x * c_.cu_per_xcd, cu1 = cu0 + c_.cu_per_xcd;
    int cand[256];
    for (uint32_t t = s0; t < s1; ++t) {
      if (X.alive == 0) break;
      const int simd = (int)(t % (uint32_t)S);
      for (int cu = cu0; cu < cu1; ++cu) {
        if (cu_alive_[cu] == 0) continue;
        int& last = last_[(size_t)cu * S + simd];
        int nc = 0;
        if (pol_ == SchedPolicy::GTO) {
          if (last % S == simd) cand[nc++] = last;
          for (int k = simd; k < n; k += S) if (k != last) cand[nc++] = k;
        } else {
          int m = 0; for (int k = simd; k < n; k += S) ++m;
          int start = (last % S == simd) ? (last - simd) / S + 1 : 0;
          for (int i = 0; i < m; ++i) cand[nc++] = simd + ((start + i) % m) * S;
        }
        // Advance zero-overhead hardware loop frames & apply native CDNA s_setprio priority order (stable)
        bool any_prio = false;
        for (int i = 0; i < nc; ++i) {
          Wave& Wc = waves_[cu * n + cand[i]];
          if (!Wc.done) advance_loop_ctrl(Wc);
          if (Wc.prio > 0) any_prio = true;
        }
        if (any_prio && nc > 1) {
          for (int i = 1; i < nc; ++i) {
            int key = cand[i];
            uint8_t kp = waves_[cu * n + key].prio;
            int j = i - 1;
            while (j >= 0 && waves_[cu * n + cand[j]].prio < kp) {
              cand[j + 1] = cand[j];
              --j;
            }
            cand[j + 1] = key;
          }
        }
        unsigned used = 0;
        bool first = true;
        StallReason first_stall = STALL_DONE;
        for (int i = 0; i < nc; ++i) {
          const int w = cu * n + cand[i];
          const StallReason sr = check_ready(cu, w, t);
          if (sr != STALL_NONE) {
            if (first_stall == STALL_DONE && sr != STALL_DONE) first_stall = sr;
            continue;
          }
          const unsigned bit = 1u << category((*waves_[w].tr)[waves_[w].pc].op);
          if (used & bit) continue;
          used |= bit;
          if (first) { last = cand[i]; first = false; }
          issue(X, x, cu, w, t);
          if (waves_[w].done) on_wave_done(X, cu, w, t);
        }
        if (first && first_stall != STALL_DONE) record_stall(X, first_stall);
      }
    }
  }

  // -------------------------------------------------------------- issue
  inline Inst resolved_inst(const Wave& W, size_t pc) const {
    Inst in = (*W.tr)[pc];
    const WaveBinding& wb = W.binding;
    if (!wb.active) return in;
    const uint64_t va_mask = (1ull << c_.gpu_shift) - 1ull;
    const uint8_t g = (W.tr_grps && pc < W.tr_grps->size()) ? (*W.tr_grps)[pc] : 255u;
    const bool is_ev_wait = (in.op == OP_CBRANCH && branch_mode(in.aux) == BR_EVENT);
    const bool is_sig_op = (inst_ext(W, in).has_explicit_signal != 0);
    if (is_ev_wait || is_sig_op) {
      if (wb.flag_off != 0) {
        in.addr = (in.addr & ~va_mask) | ((in.addr + wb.flag_off) & va_mask);
      }
    } else if (g < WaveBinding::kMaxGrps) {
      in.addr = (in.addr & ~va_mask) | ((in.addr + wb.offs[g]) & va_mask);
    }
    const bool is_mem_or_sdma =
        (in.op == OP_LD || in.op == OP_ST || in.op == OP_CP_ASYNC || in.op == OP_ATOMIC ||
         in.op == OP_SDMA || in.op == OP_SDMA_BCST || in.op == OP_SDMA_ATOMIC);
    if (is_mem_or_sdma) {
      if (g < WaveBinding::kMaxGrps && wb.grp_peers[g] >= 0) {
        in.addr = ((uint64_t)(uint32_t)wb.grp_peers[g] << c_.gpu_shift) | (in.addr & va_mask);
      } else if (wb.peer >= 0 && (in.addr & ~va_mask) == 0ull) {
        in.addr = ((uint64_t)(uint32_t)wb.peer << c_.gpu_shift) | (in.addr & va_mask);
      }
      if (g < WaveBinding::kMaxGrps && wb.grp_scale_x16[g] != 16u &&
          (in.op == OP_LD || in.op == OP_ST || in.op == OP_CP_ASYNC) && in.nlines > 0) {
        const uint64_t scaled = ((uint64_t)in.nlines * (uint64_t)wb.grp_scale_x16[g] + 8ull) >> 4;
        in.nlines = (uint16_t)std::max<uint64_t>(1ull, std::min<uint64_t>(65535ull, scaled));
      }
    }
    return in;
  }

  void issue(XCtx& X, int x, int cu, int w, uint32_t t) {
    Wave& W = waves_[w];
    X.cur_io_scale_x16 = W.io_scale_x16;
    if (W.pending_phase >= 0) {
      switch_wave_phase(X, cu, W, W.pending_phase, t);
      W.pending_phase = -1;
    }
    const uint32_t cur_pc = (uint32_t)W.pc;
    const Inst in_resolved = W.binding.active ? resolved_inst(W, W.pc++) : (*W.tr)[W.pc++];
    const Inst& in = in_resolved;
    ++X.S.insts;
    if (W.cur_phase >= 0) {
      PhaseSpan& ps = touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t);
      ++ps.insts;
    }
    auto clear_mfma_reg = [&](int16_t d) { W.clear_mfma_reg(d); };
    uint64_t eff_addr = va_fold_off(c_, in.addr, W.loop_addr_off);
    switch (in.op) {
      case OP_ALU: {
        ++X.S.valu_insts;
        const uint32_t rate_mult = (in.aux == ALU_QUARTER) ? 4u : ((in.aux == ALU_HALF) ? 2u : 1u);
        if (c_.mfma_coexec) {
          const size_t sl = mma_slot(cu, w);
          valu_port_free_[sl] = umax(valu_port_free_[sl], t + (uint32_t)c_.mfma_port_cyc * rate_mult);
        }
        if (in.dst >= 0) { W.reg_ready[in.dst] = t + (uint32_t)c_.alu_lat * rate_mult; clear_mfma_reg(in.dst); }
        break;
      }
      case OP_SALU:
        ++X.S.salu_insts;
        if (in.dst >= 0) { W.reg_ready[in.dst] = t + c_.salu_lat; clear_mfma_reg(in.dst); }
        break;
      case OP_SFU: {
        ++X.S.sfu_insts;
        const size_t sl = mma_slot(cu, w);
        sfu_free_[sl] = t + c_.sfu_interval;
        if (c_.mfma_coexec) valu_port_free_[sl] = umax(valu_port_free_[sl], t + (uint32_t)c_.sfu_interval);
        if (in.dst >= 0) { W.reg_ready[in.dst] = t + c_.sfu_lat; clear_mfma_reg(in.dst); }
        break;
      }
      case OP_SMEM: {
        ++X.S.smem_insts;
        const uint32_t r = t + c_.sl1_lat;
        if (in.dst >= 0) { W.reg_ready[in.dst] = r; clear_mfma_reg(in.dst); }
        if (c_.isa) W.lgkm.push_back(r);
        break;
      }
      case OP_MMA: {
        ++X.S.mfma_insts;
        if (c_.isa) {
          const int occ = mfma_cycles((int)in.aux, c_.cdna_gen);
          const size_t sl = mma_slot(cu, w);
          mma_free_[sl] = t + occ;
          if (c_.mfma_coexec) valu_port_free_[sl] = umax(valu_port_free_[sl], t + (uint32_t)c_.mfma_port_cyc);
          X.S.mfma_busy_cycles += (uint64_t)occ;
          if (W.cur_phase >= 0) {
            PhaseSpan& ps = touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t + (uint32_t)occ);
            ps.mfma_cyc += (uint64_t)occ;
          }
          const int mk = (int)in.aux % kNumMfma;
          if (mk == 0 || mk == 1) X.S.mfma_fp16_cyc += (uint64_t)occ;
          else if (mk == 2 || mk == 3 || mk == 13 || mk == 14) X.S.mfma_bf16_cyc += (uint64_t)occ;
          else if (mk == 4 || mk == 5 || mk == 11 || mk == 12) X.S.mfma_fp8_cyc += (uint64_t)occ;
          else if (mk == 9 || mk == 10) X.S.mfma_fp4_cyc += (uint64_t)occ;
          X.S.total_flops += mfma_flops((int)in.aux);
          if (in.dst >= 0) {
            int dep = c_.mfma_coexec ? c_.mfma_fwd_extra : c_.mfma_dep_extra;
            W.reg_ready[in.dst] = t + occ + dep;
            W.set_mfma_reg(in.dst);
          }
          break;
        }
        mma_free_[cu] = t + c_.mma_interval;
        X.S.mfma_busy_cycles += (uint64_t)c_.mma_interval;
        if (in.dst >= 0) { W.reg_ready[in.dst] = t + c_.mma_lat; clear_mfma_reg(in.dst); }
        break;
      }
      case OP_LDS: {
        ++X.S.lds_insts;
        const LdsWidth lw = (LdsWidth)((in.aux >> 16) & 3u);
        if (c_.isa) {
          uint32_t a[256];
          const int lanes = c_.wave_size < 256 ? c_.wave_size : 256;
          compute_lds_lane_addrs(in, a, lanes);
          int ideal = 2;
          const int cyc = lds_cycles_cdna3(a, lanes, c_.lds_banks, lw, &ideal);
          smem_free_[cu] = t + cyc;
          X.S.smem_conflict_cycles += (uint64_t)(cyc - ideal);
          const uint32_t r = t + c_.smem_lat + cyc - 1;
          if (in.dst >= 0) { W.reg_ready[in.dst] = r; clear_mfma_reg(in.dst); }
          W.lgkm.push_back(r);
          break;
        }
        uint32_t a[32];
        compute_lds_lane_addrs(in, a, 32);
        int deg = smem_conflict_degree(a);
        smem_free_[cu] = t + deg;
        X.S.smem_conflict_cycles += deg - 1;
        if (in.dst >= 0) { W.reg_ready[in.dst] = t + c_.smem_lat + deg - 1; clear_mfma_reg(in.dst); }
        break;
      }
      case OP_LDS_ATOMIC: {
        // Native CDNA3/CDNA4 LDS atomic RMW: 64B pair-SIMD port (16 atomic ALUs/CU) + RMW extra latency
        ++X.S.lds_insts;
        ++X.S.lds_atomic_insts;
        const LdsWidth lw = (LdsWidth)((in.aux >> 16) & 3u);
        if (c_.isa) {
          uint32_t a[256];
          const int lanes = c_.wave_size < 256 ? c_.wave_size : 256;
          compute_lds_lane_addrs(in, a, lanes);
          int ideal = 2;
          const int cyc = lds_cycles_cdna3(a, lanes, c_.lds_banks, lw, &ideal);
          const int occ = cyc * 2;  // 16 atomic ALUs/CU vs 32 read banks/CU (ROCm 7.14 / MI300A 7.62 TOPS)
          smem_free_[cu] = t + occ;
          X.S.smem_conflict_cycles += (uint64_t)(cyc - ideal);
          const uint32_t r = t + c_.smem_lat + c_.smem_atomic_extra + occ - 1;
          if (in.dst >= 0) { W.reg_ready[in.dst] = r; clear_mfma_reg(in.dst); }
          W.lgkm.push_back(r);
          break;
        }
        smem_free_[cu] = t + 2;
        if (in.dst >= 0) { W.reg_ready[in.dst] = t + c_.smem_lat + c_.smem_atomic_extra; clear_mfma_reg(in.dst); }
        break;
      }
      case OP_LD: {
        ++X.S.vmem_insts;
        clear_mfma_reg(in.dst);
        const int static_nl = in.nlines > 0 ? (int)in.nlines : 1;
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        const int nl = resolve_vmem_lines(W, X, in, cur_pc, eff_addr, static_nl, lstep, line_addrs, 64);
        const uint8_t flags = mem_flags(in.aux);
        const MemDomain dom = in.domain();
        const MemMtype mt = mem_mtype(flags);
        const bool bypass_l1 = (flags & (MEM_SC0 | MEM_SC1 | MEM_NT)) != 0 ||
                               mt == MTYPE_UC || mt == MTYPE_CC ||
                               dom == DOM_RDMA || dom == DOM_HOST;
        const int rcpl = (c_.l1_vgpr_cpl > 0 && in.dst >= 0) ? c_.l1_vgpr_cpl : c_.l1_cpl;
        if (c_.l1_cpl) vmem_free_[cu] = t + (uint32_t)(nl * c_.l1_cpl);
        if (c_.l1_vgpr_cpl > 0 && in.dst >= 0) vgpr_wb_free_[cu] = umax(vgpr_wb_free_[cu], t) + (uint32_t)(nl * c_.l1_vgpr_cpl);
        int g = -1;
        if (c_.isa || (nl > 1 && in.dst >= 0)) { g = (int)W.groups.size(); W.groups.push_back(Group{nl, 0, -1}); }
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          const uint32_t tl1 = t + (uint32_t)(i * rcpl);
          if (bypass_l1) {
            ++X.S.l1_bypass;
            int pid = new_pend(X, -1, 0);
            X.pends[pid].w.push_back(Waiter{w, in.dst, g});
            mshr_alloc(X, cu, pid, t);
            if (in.dst >= 0) W.reg_ready[in.dst] = INF32;
            push(X, x, cu, a_i, t, REQ_LD, pid, (uint32_t)i, tl1, flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), false, (uint8_t)dom, in.mclass());
          } else {
            load_line(X, x, cu, w, a_i, in.dst, g, t, (uint32_t)i, tl1, flags,
                      in.vc_class(), (uint8_t)dom, in.mclass());
          }
        }
        if (g >= 0) vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      case OP_ST: {
        ++X.S.vmem_insts;
        const InstExt& ex = inst_ext(W, in);
        const int static_nl = in.nlines > 0 ? (int)in.nlines : 1;
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        const int nl = resolve_vmem_lines(W, X, in, cur_pc, ex.has_explicit_signal ? in.addr : eff_addr, static_nl, lstep, line_addrs, 64);
        uint8_t flags = mem_flags(in.aux);
        if (lstep > 1u || mem_pattern(in.aux) == PAT_GATHER) flags |= MEM_PARTIAL;
        const int wcpl = c_.l1_wr_cpl > 0 ? c_.l1_wr_cpl : c_.l1_cpl;
        if (wcpl) vmem_free_[cu] = t + (uint32_t)(nl * wcpl);
        if (c_.isa) {
          int g = (int)W.groups.size();
          W.groups.push_back(Group{nl, 0, -1, true});
          for (int i = 0; i < nl; ++i) {
            const uint64_t a_i = line_addrs[i];
            l1_invalidate(cu, a_i);
            int pid = new_pend(X, -1, 0);
            X.pends[pid].w.push_back(Waiter{w, -1, g});
            if (ex.has_explicit_signal) {
              X.pends[pid].sig_mode = 1;
              X.pends[pid].sig_src_gpu = (int16_t)gpu_of_cu(c_, (uint32_t)cu);
              X.pends[pid].sig_addr = a_i;
              X.pends[pid].sig_val = ex.sdma_signal_val;
            }
            push(X, x, cu, a_i, t, REQ_ST, pid, (uint32_t)i, t + (uint32_t)(i * wcpl), flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), ex.has_explicit_signal != 0, (uint8_t)in.domain(), in.mclass());
          }
          vmem_q_attach(cu, W.groups[g], t);
          break;
        }
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          l1_invalidate(cu, a_i);
          int pid = -1;
          if (ex.has_explicit_signal) {
            pid = new_pend(X, -1, 0);
            X.pends[pid].sig_mode = 1;
            X.pends[pid].sig_src_gpu = (int16_t)gpu_of_cu(c_, (uint32_t)cu);
            X.pends[pid].sig_addr = a_i;
            X.pends[pid].sig_val = ex.sdma_signal_val;
          }
          push(X, x, cu, a_i, t, REQ_ST, pid, (uint32_t)i, t + (uint32_t)(i * wcpl), flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), ex.has_explicit_signal != 0, (uint8_t)in.domain(), in.mclass());
        }
        break;
      }
      case OP_ATOMIC: {
        ++X.S.vmem_insts;
        ++X.S.atomic_insts;
        clear_mfma_reg(in.dst);
        const InstExt& ex = inst_ext(W, in);
        const int static_nl = in.nlines > 0 ? (int)in.nlines : 1;
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        const int nl = resolve_vmem_lines(W, X, in, cur_pc, ex.has_explicit_signal ? in.addr : eff_addr, static_nl, lstep, line_addrs, 64);
        const uint8_t flags = mem_flags(in.aux);
        const int wcpl = c_.l1_wr_cpl > 0 ? c_.l1_wr_cpl : c_.l1_cpl;
        if (wcpl) vmem_free_[cu] = t + (uint32_t)(nl * wcpl);
        int g = -1;
        if (c_.isa || (nl > 1 && in.dst >= 0)) { g = (int)W.groups.size(); W.groups.push_back(Group{nl, 0, -1}); }
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          l1_invalidate(cu, a_i);
          ++X.S.l1_bypass;
          int pid = new_pend(X, -1, 0);
          X.pends[pid].w.push_back(Waiter{w, in.dst, g});
          if (ex.has_explicit_signal) {
            X.pends[pid].sig_mode = 2;
            X.pends[pid].sig_src_gpu = (int16_t)gpu_of_cu(c_, (uint32_t)cu);
            X.pends[pid].sig_addr = a_i;
            X.pends[pid].sig_val = ex.sdma_signal_val ? ex.sdma_signal_val : 1ull;
          }
          mshr_alloc(X, cu, pid, t);
          if (in.dst >= 0) W.reg_ready[in.dst] = INF32;
          push_atomic(X, x, cu, a_i, t, pid, (uint32_t)i, t + (uint32_t)(i * wcpl), flags, W, in);
        }
        if (g >= 0) vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      case OP_CP_ASYNC: {
        ++X.S.vmem_insts;
        const int static_nl = in.nlines > 0 ? (int)in.nlines : 1;
        const uint32_t lstep = mem_stride(in.aux);
        uint64_t line_addrs[64];
        const int nl = resolve_vmem_lines(W, X, in, cur_pc, eff_addr, static_nl, lstep, line_addrs, 64);
        const uint8_t flags = mem_flags(in.aux);
        const MemMtype mt = mem_mtype(flags);
        const bool bypass_l1 = !c_.cp_async_l1 || ((flags & (MEM_SC0 | MEM_SC1 | MEM_NT)) != 0) ||
                               mt == MTYPE_UC || mt == MTYPE_CC;
        int g = (int)W.groups.size();
        W.groups.push_back(Group{nl, 0, -1});
        for (int i = 0; i < nl; ++i) {
          const uint64_t a_i = line_addrs[i];
          const uint32_t tl1 = t + (uint32_t)(i * c_.l1_cpl);
          if (!bypass_l1) {
            load_line(X, x, cu, w, a_i, -1, g, t, (uint32_t)i, tl1, flags,
                      in.vc_class(), (uint8_t)in.domain(), in.mclass());
          } else {
            if (c_.cp_async_l1) ++X.S.l1_bypass;
            int pid = new_pend(X, -1, 0);
            X.pends[pid].w.push_back(Waiter{w, -1, g});
            mshr_alloc(X, cu, pid, t);
            push(X, x, cu, a_i, t, REQ_ASYNC, pid, (uint32_t)i, tl1, flags, 0u, false, false, 0u, 0xFF, 0, 0, false, in.vc_class(), false, (uint8_t)in.domain(), in.mclass());
          }
        }
        if (c_.l1_cpl) vmem_free_[cu] = t + (uint32_t)(nl * c_.l1_cpl);
        vmem_q_attach(cu, W.groups[g], t);
        break;
      }
      case OP_WAITCNT: {
        const uint32_t vm = in.aux & 0xFFu, lg = (in.aux >> 8) & 0xFFu, vs = (in.aux >> 16) & 0xFFu;
        if (vm != WAIT_NONE) {
          long need = (long)W.groups.size() - (long)vm;
          if (need > (long)W.grp_head) W.grp_head = (size_t)need;
        }
        if (vs != WAIT_NONE) {
        }
        if (lg != WAIT_NONE) {
          long need = (long)W.lgkm.size() - (long)lg;
          if (need > (long)W.lgkm_head) W.lgkm_head = (size_t)need;
        }
        break;
      }
      case OP_BARRIER: {
        ++X.S.barrier_insts;
        WgState& wg = wgs_[W.wg_idx];
        W.at_barrier = true;
        W.bar_wait_start_t = t;
        if (++wg.arrived >= wg.alive) {
          for (int k = 0; k < wg.size; ++k) {
            Wave& peer = waves_[wg.base_w + k];
            if (!peer.done) {
              if (lockstep_mode_ && peer.at_barrier && t > peer.bar_wait_start_t) {
                X.bar_wait_spans.push_back(EvWaitSpan{wg.kernel_idx, peer.bar_wait_start_t, t});
              }
              peer.at_barrier = false;
              peer.barrier_ready = t + 1;
            }
          }
          wg.arrived = 0;
        }
        break;
      }
      case OP_SETPRIO:
        W.prio = (uint8_t)(in.aux & 3u);
        break;
      case OP_NOP: {
        const uint32_t cyc = in.aux > 0 ? in.aux : 1u;
        W.nop_until = umax(W.nop_until, t + cyc);
        if (W.cur_phase >= 0) touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t + cyc);
        break;
      }
      case OP_BRANCH: {
        ++X.S.salu_insts;
        const uint32_t tgt = branch_target(in.aux);
        if (W.total_branches < kMaxDynBranches && tgt < W.tr->size()) {
          W.unwind_exited_loops(tgt);
          W.pc = tgt;
          ++W.total_branches;
          ++X.S.branches_taken;
        } else {
          ++X.S.branches_not_taken;
        }
        break;
      }
      case OP_CBRANCH: {
        ++X.S.salu_insts;
        const uint32_t tgt = branch_target(in.aux);
        const BranchMode mode = branch_mode(in.aux);
        if (mode == BR_EVENT) {
          const InstExt& ex = inst_ext(W, in);
          const bool unknown = signal_unknown_.count(in.addr) > 0;
          const bool sat = unknown || signal_cond(signal_peek(in.addr), ex.wait_val, ex.wait_op);
          if (sat) {
            ++X.S.branches_not_taken;
            break;
          }
          W.ev_wait = true;
          W.ev_wait_start_t = t;
          W.ev_pc = cur_pc;
          W.ev_tgt = tgt;
          W.ev_addr = in.addr;
          W.ev_val = ex.wait_val;
          W.ev_op = ex.wait_op;
          W.ev_poll = ex.wait_poll;
          W.ev_wake_t = (ex.wait_poll > 0) ? (t + (uint32_t)ex.wait_poll) : INF32;
          W.ev_deadline = (ex.wait_timeout > 0) ? (t + ex.wait_timeout) : INF32;
          ++X.S.ev_waits;
          if (!W.ev_queued) { W.ev_queued = true; X.new_waiters.push_back(w); }  // P0-1: dedup + deferred drain
          break;
        }
        CfgBranchState* st = W.get_br_state(cur_pc);
        bool taken = false;
        if (W.total_branches < kMaxDynBranches && tgt < W.tr->size()) {
          if (mode == BR_LOOP) {
            const uint32_t trip = (uint32_t)in.nlines;
            if (trip > 1u && (st->iters + 1u) < trip) {
              taken = true;
              ++st->iters;
              st->loop_tgt = tgt;
              st->loop_stride = in.addr;
              W.loop_addr_off += in.addr;
              if (m1_dom_loop_pc_ != INF32 && cur_pc == m1_dom_loop_pc_) {
                ++W.m1_loop_iters;
                W.m1_last_iter_t = t;
              }
            } else {
              W.loop_addr_off -= (uint64_t)st->iters * in.addr;
              st->iters = 0;
            }
          } else if (mode == BR_MASK) {
            taken = ((in.addr >> (st->execs & 63u)) & 1ull) != 0;
            ++st->execs;
          } else {
            const bool wg_uni = (in.exec_flags & EXEC_WG_UNIFORM) != 0;
            const uint64_t seed_hi = wg_uni ? (uint64_t)W.wg_seed : (uint64_t)W.wave_seed;
            const uint64_t pc_key = (wg_uni && in.byte_pc != 0u) ? (uint64_t)in.byte_pc : (uint64_t)cur_pc;
            const uint64_t h = splitmix64((seed_hi << 32) ^ (pc_key << 16) ^ (uint64_t)st->execs);
            ++st->execs;
            taken = (h % 10000ull) < (uint64_t)in.nlines;
          }
        }
        if (taken) {
          if (mode != BR_LOOP) W.unwind_exited_loops(tgt);
          W.pc = tgt;
          ++W.total_branches;
          ++X.S.branches_taken;
        } else {
          ++X.S.branches_not_taken;
        }
        break;
      }
      case OP_SDMA: {
        const InstExt& ex = inst_ext(W, in);
        const uint64_t sig_addr = resolved_sig_addr(W, ex.sdma_signal_addr);
        const uint64_t nbytes = (uint64_t)in.aux;
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const int raw_dst = (int)home_gpu(c_, in.addr);
        const int dst_gpu = c_.force_peer_local ? gpu : raw_dst;
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        emit_sdma_src_reads(X, (int)sx, cu, t, ex.sdma_src, nbytes, in.vc_class(), in.mclass());
        note_domain_stat(X, (uint8_t)in.domain(), nbytes);
        const bool has_sig = (sig_addr != 0) || (ex.has_explicit_signal != 0);
        ++X.S.sdma_ops;
        X.S.sdma_bytes += nbytes;
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_PUT, in.vc_class(), (uint8_t)(has_sig ? 1u : 0u),
                                       (int16_t)gpu, (int16_t)dst_gpu, -1, nbytes, in.addr,
                                       sig_addr, ex.sdma_signal_val});
        break;
      }
      case OP_SDMA_BCST: {
        const InstExt& ex = inst_ext(W, in);
        const uint64_t sig_addr = resolved_sig_addr(W, ex.sdma_signal_addr);
        const uint64_t nbytes = (uint64_t)in.aux;
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const int raw_d1 = (int)home_gpu(c_, in.addr);
        const int raw_d2 = (ex.peer_gpu2 >= 0) ? (int)ex.peer_gpu2 : (int)home_gpu(c_, ex.dst_addr2);
        const int d1 = c_.force_peer_local ? gpu : raw_d1;
        const int d2 = c_.force_peer_local ? gpu : raw_d2;
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        emit_sdma_src_reads(X, (int)sx, cu, t, ex.sdma_src, nbytes, in.vc_class(), in.mclass());
        note_domain_stat(X, (uint8_t)in.domain(), nbytes * 2ull);
        const bool has_sig = (sig_addr != 0) || (ex.has_explicit_signal != 0);
        ++X.S.sdma_ops;
        ++X.S.sdma_bcst_ops;
        X.S.sdma_bytes += nbytes * 2ull;
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_BCST, in.vc_class(), (uint8_t)(has_sig ? 1u : 0u),
                                       (int16_t)gpu, (int16_t)d1, (int16_t)d2, nbytes, in.addr,
                                       sig_addr, ex.sdma_signal_val});
        break;
      }
      case OP_SDMA_ATOMIC: {
        const InstExt& ex = inst_ext(W, in);
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const int raw_dst = (int)home_gpu(c_, in.addr);
        const int dst_gpu = c_.force_peer_local ? gpu : raw_dst;
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        ++X.S.sdma_ops;
        ++X.S.sdma_atomic_ops;
        X.S.sdma_bytes += 64ull;
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_ATOMIC, in.vc_class(), 1u,
                                       (int16_t)gpu, (int16_t)dst_gpu, -1, 64ull, in.addr,
                                       0ull, ex.sdma_signal_val});
        break;
      }
      case OP_SDMA_QUIET: {
        const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
        const uint32_t sx = (uint32_t)(cu / c_.cu_per_xcd);
        X.sdma_evs.push_back(SdmaEvent{t, sx, (uint32_t)cu, (uint32_t)w, (uint32_t)X.sdma_evs.size(),
                                       SDMA_EV_QUIET, 0u, 0u, (int16_t)gpu, -1, -1, 0ull, 0ull, 0ull, 0ull});
        W.at_fence = true;  // hold wave until drain_sdma_evs() commits cross-XCD SDMA ops
        break;
      }
      case OP_FENCE: {
        exec_fence(X, x, cu, w, W, in, t, false);
        break;
      }
      case OP_CLAIM_TICKET:
      case OP_CLAIM_TILE: {
        exec_claim(X, x, cu, w, W, cur_pc, in, t, false);
        break;
      }
      case OP_EXIT:
        if (W.cur_phase >= 0) touch_phase(X, (int)gpu_of_cu(c_, (uint32_t)cu), W.cur_phase, t);
        W.done = true; W.finish = t;
        break;
    }
  }

  static L1Line* cache_lookup_l1(L1Line* set, int ways, uint64_t tag, L1Line** victim) {
    for (int w = 0; w < ways; ++w)
      if (set[w].tag == tag) return &set[w];
    int vi_idle = -1, vi_any = 0;
    for (int w = 0; w < ways; ++w) {
      if (set[w].tag == NO_TAG && set[w].pend < 0) { *victim = &set[w]; return nullptr; }
      if (set[w].pend < 0 && (vi_idle < 0 || (set[w].last_use & USE_MASK) < (set[vi_idle].last_use & USE_MASK)))
        vi_idle = w;
      if ((set[w].last_use & USE_MASK) < (set[vi_any].last_use & USE_MASK))
        vi_any = w;
    }
    *victim = &set[vi_idle >= 0 ? vi_idle : vi_any];
    return nullptr;
  }

  void load_line(XCtx& X, int x, int cu, int w, uint64_t addr, int16_t dst, int g,
                 uint32_t t, uint32_t sub, uint32_t tl1, uint8_t flags = MEM_NONE,
                 uint8_t vc_class = 0u, uint8_t domain = DOM_LOCAL, uint8_t mem_class = MC_ACT) {
    Wave& W = waves_[w];
    const uint32_t t_eff = tl1 > t ? tl1 : t;
    const uint32_t u1_pen = (c_.utcl1_entries > 0) ? utcl1_lookup(X, cu, addr, t_eff) : 0u;
    uint64_t line = line_of(c_, addr);
    size_t set = (size_t)cu * c_.l1_sets + swizzle_set(line, c_.l1_sets, 8);
    L1Line* ways = &l1_[set * c_.l1_ways];
    L1Line* vic = nullptr;
    L1Line* h = cache_lookup_l1(ways, c_.l1_ways, line, &vic);
    if (h) {
      h->last_use = t;
      if (h->pend >= 0) {
        X.pends[h->pend].w.push_back(Waiter{w, dst, g, 1, false, false, t, true});
        if (dst >= 0) W.reg_ready[dst] = INF32;
      } else {
        uint32_t r = t_eff + u1_pen + c_.l1_lat;
        if (h->ready > r) r = h->ready;
        if (dst >= 0) {
          if (W.reg_ready[dst] != INF32 && r > W.reg_ready[dst]) W.reg_ready[dst] = r;
          else if (W.reg_ready[dst] == 0) W.reg_ready[dst] = r;
        }
        if (g >= 0) {
          --W.groups[g].remaining;
          if (r > W.groups[g].done) W.groups[g].done = r;
        }
        if (h->ready > t) ++X.S.l1_merge;
        else ++X.S.l1_hit;
      }
      return;
    }
    ++X.S.l1_miss;
    int pid = new_pend(X, (int)(vic - l1_.data()), line);
    X.pends[pid].w.push_back(Waiter{w, dst, g});
    mshr_alloc(X, cu, pid, t);
    vic->tag = line; vic->last_use = t; vic->ready = INF32; vic->pend = pid;
    if (dst >= 0) W.reg_ready[dst] = INF32;
    push(X, x, cu, addr, t, REQ_LD, pid, sub, tl1, flags, u1_pen, c_.utcl1_entries > 0,
         false, 0u, 0xFF, 0, 0, false, vc_class, false, domain, mem_class);
  }

  int new_pend(XCtx& X, int l1_idx, uint64_t tag) {
    int id;
    if (!X.freelist.empty()) { id = X.freelist.back(); X.freelist.pop_back(); }
    else { id = (int)X.pends.size(); X.pends.emplace_back(); }
    if (id >= (1 << 20)) {
      std::fprintf(stderr, "ERROR: per-XCD pending request pool exceeded 20-bit ctx_id limit (1048576)\n");
      std::exit(1);
    }
    X.pends[id].l1_idx = l1_idx; X.pends[id].tag = tag; X.pends[id].w.clear(); X.pends[id].mshr_cu = -1; X.pends[id].cache_kind = 0;
    X.pends[id].sig_mode = 0; X.pends[id].sig_src_gpu = -1; X.pends[id].sig_addr = 0; X.pends[id].sig_val = 0;
    X.pends[id].claim_kind = 0; X.pends[id].claim_wave = -1; X.pends[id].claim_xcd = 0;
    X.pends[id].claim_pc = 0; X.pends[id].claim_lbl0 = 0; X.pends[id].claim_lbl1 = 0; X.pends[id].claim_lbl2 = 0;
    X.pends[id].claim_limit = 0; X.pends[id].claim_stride = 0; X.pends[id].claim_xcd_stripe = 0; X.pends[id].claim_key = 0;
    return id;
  }

  void note_domain_stat(XCtx& X, uint8_t dom, uint64_t bytes) {
    if (dom == DOM_XGMI) { ++X.S.dom_xgmi_reqs; }
    else if (dom == DOM_RDMA) { ++X.S.dom_rdma_reqs; X.S.dom_rdma_bytes += bytes; }
    else if (dom == DOM_HOST) { ++X.S.dom_host_reqs; X.S.dom_host_bytes += bytes; }
  }

  // P0-1: inject fire-and-forget local L2/HBM reads for SDMA <src_addr> so concurrent compute
  // experiences authentic source-side HBM/IC bandwidth contention.
  void emit_sdma_src_reads(XCtx& X, int x, int cu, uint32_t t, uint64_t src_addr, uint64_t nbytes,
                           uint8_t vc_class, uint8_t mem_class = MC_KV_CACHE) {
    if (src_addr == 0ull || nbytes == 0ull || c_.zero_io_limit) return;
    const uint64_t line_sz = (uint64_t)std::max(1, c_.line_bytes);
    const uint64_t total_lines = (nbytes + line_sz - 1ull) / line_sz;
    const uint64_t n_inj = std::min<uint64_t>(total_lines, 64ull);
    const uint64_t va_mask = (c_.gpu_shift >= 64) ? ~0ull : ((1ull << c_.gpu_shift) - 1ull);
    const uint64_t local_gpu_bits = (uint64_t)gpu_of_cu(c_, (uint32_t)cu) << c_.gpu_shift;
    const uint64_t base_local = local_gpu_bits | (src_addr & va_mask);
    const uint16_t saved_scale = X.cur_io_scale_x16;
    const long long q = std::llround((double)total_lines * 16.0 / (double)std::max<uint64_t>(1ull, n_inj));
    X.cur_io_scale_x16 = (uint16_t)std::max<long long>(16, std::min<long long>(65535, q));
    for (uint64_t i = 0; i < n_inj; ++i) {
      const uint64_t off = (n_inj > 0) ? ((i * total_lines / n_inj) * line_sz) : 0ull;
      const uint64_t a_i = (base_local & ~va_mask) | ((base_local + off) & va_mask);
      push(X, x, cu, a_i, t, REQ_LD, -1, (uint32_t)i, t, (uint8_t)(MEM_NT | MEM_SC0),
           0u, false, false, 0u, 0xFF, 0, 0, false, vc_class, true, DOM_LOCAL, mem_class);
    }
    X.cur_io_scale_x16 = saved_scale;
    X.S.sdma_src_read_lines += total_lines;
    X.S.sdma_src_read_reqs += n_inj;
  }

  void push(XCtx& X, int x, int cu, uint64_t addr, uint32_t t, ReqKind k, int pid, uint32_t sub,
            uint32_t tl1 = 0, uint8_t flags = MEM_NONE, uint32_t pre_tlb_pen = 0, bool tlb_done = false,
            bool bypass_utcl1 = false, uint32_t src_tag = 0,
            uint8_t aop = 0xFF, uint8_t adtype = 0, uint8_t ascope = 0, bool aif = false,
            uint8_t vc_class = 0, bool defer_signal = false, uint8_t domain = DOM_AUTO,
            uint8_t mem_class = MC_ACT) {
    if (c_.force_peer_local) {
      const uint64_t va_mask = (1ull << c_.gpu_shift) - 1ull;
      addr = ((uint64_t)gpu_of_cu(c_, (uint32_t)cu) << c_.gpu_shift) | (addr & va_mask);
    }
    const uint32_t t_eff = tl1 > t ? tl1 : t;
    const uint32_t tlb_pen = c_.zero_io_limit ? 0u : (tlb_done ? pre_tlb_pen
        : ((!bypass_utcl1 && c_.utcl1_entries > 0) ? utcl1_lookup(X, cu, addr, t_eff) : tlb_lookup(X, addr, t_eff)));
    if (flags & MEM_NT) ++X.S.nt_reqs;
    if (domain != DOM_AUTO && domain != DOM_LOCAL) note_domain_stat(X, domain, (uint64_t)c_.line_bytes);
    MemReq r;
    r.addr = addr;
    // Lower 32 bits: [31:18]=cu (14b, max 16384 CUs), [17:16]=src_tag (0=VMEM, 1=sL1, 2=SQC), [15:0]=sub
    r.gseq = ((uint64_t)t << 32) | (((uint64_t)((uint32_t)cu & 0x3FFFu)) << 18) |
             (((uint64_t)(src_tag & 0x3u)) << 16) | (uint64_t)(sub & 0xFFFFu);
    r.dep = NO_TAG;
    const uint32_t l1_pen = (src_tag == 0u) ? (uint32_t)c_.l1_lat : 0u;
    r.t = t_eff + tlb_pen + l1_pen + (c_.zero_io_limit ? 0u : (uint32_t)c_.noc_lat);
    r.ctx_id = (pid >= 0) ? (((uint32_t)x << 20) | (uint32_t)pid) : NO_CTX;
    r.cu = (uint16_t)cu; r.kind = (uint8_t)k; r.stage = c_.zero_io_limit ? ST_DONE : ST_L2; r.level = c_.zero_io_limit ? 2 : 0;
    r.wb = 0; r.flags = flags; r.iod_rem = 0;
    r.vc_class = pack_vc_mclass(vc_class, mem_class);
    r.domain = domain;
    r.io_scale_x16 = (mem_class == MC_SYMM_FLAG) ? 16u : X.cur_io_scale_x16;
    r.arrive_t = 0;
    X.out.push_back(r);
    if (k == REQ_ST && !defer_signal) {
      SigWrite s;
      s.addr = addr;
      s.unknown = 1;  // legacy trace-driven store without explicit signal= value
      X.sig.push_back(s);
      ++X.S.signal_writes;
    }
    if (k == REQ_ATOMIC && aop != 0xFF && mem_) mem_->annotate_atomic(r.gseq, aop, adtype, ascope, aif);
  }

  // Atomic push with P2 metadata (scope downgrade on coarse-grained memory + IF atomic-unit flag).
  void push_atomic(XCtx& X, int x, int cu, uint64_t addr, uint32_t t, int pid, uint32_t sub,
                   uint32_t tl1, uint8_t flags, const Wave& W, const Inst& in) {
    const InstExt& ex = inst_ext(W, in);
    if (!ex.has_explicit_signal) note_mem_write(X, addr, W, in);
    const uint8_t scope = effective_atomic_scope(ex, X);
    const bool if_unit = atomic_if_unit(ex, scope, X);
    push(X, x, cu, addr, t, REQ_ATOMIC, pid, sub, tl1, flags, 0u, false, false, 0u,
         ex.atomic_op, ex.atomic_dtype, scope, if_unit, in.vc_class(), ex.has_explicit_signal != 0,
         (uint8_t)in.domain(), in.mclass());
  }

  void count_done(const Done& d, Stats& S) {
    if (d.level == 2) ++S.l2_hit; else if (d.level == 5) ++S.l2_merge;
    else if (d.level == 3) ++S.ic_hit; else ++S.hbm;
    if (d.level == 3 || d.level == 4) {
      if (d.iod_rem) ++S.iod_remote; else ++S.iod_local;
    }
    if (d.remote) ++S.remote;
    if (d.wb) ++S.l2_wb;
  }
  void apply_done(const Done& d, Stats& S) {
    count_done(d, S);
    if (d.ctx_id == NO_CTX) return;
    --inflight_cnt_;
    const int x_id = (int)(d.ctx_id >> 20);
    {
      const int g_id = x_id / c_.xcd_per_gpu;
      if (g_id >= 0 && g_id < (int)gpu_l2_hit_.size()) {
        if (lockstep_mode_ && g_id < (int)gpu_inflight_.size() && gpu_inflight_[g_id] > 0) --gpu_inflight_[g_id];
        if (d.level == 2) ++gpu_l2_hit_[g_id];
        else if (d.level == 3) ++gpu_ic_hit_[g_id];
        else if (d.level != 5) ++gpu_hbm_[g_id];
        if (d.remote) ++gpu_remote_[g_id];
      }
    }
    XCtx& X = ctx_[x_id];
    int pid = (int)(d.ctx_id & 0xFFFFFu);
    Pend& p = X.pends[pid];
    for (const Waiter& wt : p.w) {
      if (wt.is_l1_sec) {
        if (wt.req_t >= d.t) ++X.S.l1_hit;
        else ++X.S.l1_merge;
      }
      Wave& W = waves_[wt.wave];
      if (wt.dst == -2) {
        // SQC I-Cache miss returned
        W.fetch_ready_t = d.t;
        continue;
      }
      if (wt.is_lgkm) {
        if (wt.grp >= 0 && wt.grp < (int)W.lgkm.size()) W.lgkm[wt.grp] = d.t;
        if (wt.dst >= 0 && wt.dst < kRegs) {
          const int cu = wt.wave / c_.waves_per_cu;
          const int simd = simd_of(cu, wt.wave);
          CuPipeState& cp = cu_pipe_[cu];
          cp.wb_q.push_back(InflightWb{d.t, cp.wb_seq++, wt.wave, simd, wt.dst, wt.dst_w, 0, false});
        }
        continue;
      }
      Group* gp = nullptr;
      if (wt.grp >= 0 && wt.grp < (int)W.groups.size()) {
        gp = &W.groups[wt.grp];
        --gp->remaining;
        if (d.t > gp->done) gp->done = d.t;
      }
      if (wt.dst >= 0 && wt.dst < kRegs) {
        if (gp && gp->remaining > 0) {
          // still waiting on sibling lines
        } else {
          const uint32_t rdy = gp ? gp->done : d.t;
          if (c_.cycle_mode) {
            const int cu = wt.wave / c_.waves_per_cu;
            const int simd = simd_of(cu, wt.wave);
            CuPipeState& cp = cu_pipe_[cu];
            cp.wb_q.push_back(InflightWb{rdy, cp.wb_seq++, wt.wave, simd, wt.dst, wt.dst_w, 0, false});
          } else {
            W.reg_ready[wt.dst] = rdy;
          }
        }
      }
    }
    if (p.mshr_cu >= 0) { --mshr_busy_[p.mshr_cu]; mshr_rel_[p.mshr_cu].push_back(d.t); }
    if (p.l1_idx >= 0) {
      auto& arr = (p.cache_kind == 1) ? sqc_ : ((p.cache_kind == 2) ? sl1_ : l1_);
      L1Line& L = arr[p.l1_idx];
      if (L.tag == p.tag && L.pend == pid) { L.ready = d.t; L.pend = -1; }
    }
    // Causal signal delivery: for remote writes/atomics, the flag becomes visible to the receiver
    // at one-way destination commit cycle d.arrive_t (before return ACK ST_LINK); local signals use d.t.
    if (p.sig_mode != 0) {
      const uint32_t sig_t = (d.remote && d.arrive_t > 0u && d.arrive_t <= d.t) ? d.arrive_t : d.t;
      schedule_signal(sig_t, p.sig_addr, (p.sig_mode == 2) ? 1 : 0, p.sig_val, p.sig_src_gpu);
    }
    // Persistent kernel dynamic claiming (OP_CLAIM_TICKET / OP_CLAIM_TILE):
    // single-threaded arrival order determines the returned ticket / tile index.
    if (p.claim_kind != 0 && p.claim_wave >= 0 && p.claim_wave < nw_) {
      Wave& Wc = waves_[p.claim_wave];
      uint32_t next_pc = p.claim_pc + 1u;
      if (p.claim_kind == 1) {
        const uint64_t ticket = claim_counters_[p.claim_key]++;
        ++ev_stats_.tickets_claimed;
        if (ticket == 0) next_pc = p.claim_lbl0;
        else if (ticket <= (uint64_t)p.claim_limit) next_pc = p.claim_lbl1;
        else next_pc = p.claim_lbl2;
      } else {
        const uint64_t tile = claim_counters_[p.claim_key]++;
        ++ev_stats_.tiles_claimed;
        if (tile >= (uint64_t)p.claim_limit) {
          next_pc = p.claim_lbl0;  // done label
        } else {
          if (tile < routing_plan_.size() && routing_plan_[tile].weight_off > 0) {
            Wc.loop_addr_off = routing_plan_[tile].weight_off;
          } else {
            Wc.loop_addr_off = tile * (uint64_t)p.claim_stride;
          }
          next_pc = p.claim_pc + 1u;
        }
      }
      Wc.claim_wait = false;
      Wc.nop_until = umax(Wc.nop_until, d.t);
      if (c_.cycle_mode) {
        Wc.ibuf_cnt = 0;
        Wc.ibuf_head = 0;
        Wc.fetch_pc = next_pc;
        Wc.fetch_done = (Wc.tr == nullptr || next_pc >= Wc.tr->size());
        Wc.fetch_ready_t = d.t + (uint32_t)std::max(1, c_.branch_flush_lat);
      } else {
        Wc.pc = next_pc;
      }
    }
    p.w.clear();
    X.freelist.push_back(pid);
  }

  // ------------------------------------------------------------ P2 / P3-A: signals, events, SDMA
  struct SimEvent {
    uint32_t t = 0;
    uint64_t addr = 0;
    uint64_t val = 0;
    uint8_t mode = 0;  // 0 = SET (completion flag / store), 1 = ADD (atomic counter delta)
    int16_t src_gpu = -1;
  };
  struct SdmaEngine {
    uint32_t free_at = 0;
    uint64_t ops = 0, bytes = 0;
  };

  static bool signal_cond(uint64_t cur, uint64_t val, uint8_t op) {
    switch (op) {
      case WAIT_EQ: return cur == val;
      case WAIT_LE: return cur <= val;
      case WAIT_NE: return cur != val;
      default: return cur >= val;
    }
  }
  uint64_t signal_peek(uint64_t addr) const {
    auto it = signal_val_.find(addr);
    return it == signal_val_.end() ? 0ull : it->second;
  }
  // Store payload is unknown in a trace-driven model: waiters on `addr` are treated as satisfied.
  // Applied only from the single-threaded sections of `run()` (drain_sig_writes / process_events).
  void signal_write(uint64_t addr, uint8_t mode, uint64_t val, int16_t src_gpu = -1, uint32_t fire_t = 0) {
    if (mode == 1) {
      uint64_t& cur = signal_val_[addr];
      cur = (UINT64_MAX - cur < val) ? UINT64_MAX : (cur + val);
    } else {
      signal_val_[addr] = val;
    }
    signal_unknown_.erase(addr);
    signal_last_writer_[addr] = std::make_pair(src_gpu, fire_t);
    dirty_sig_addrs_.push_back(addr);
  }
  void schedule_signal(uint32_t t, uint64_t addr, uint8_t mode, uint64_t val, int16_t src_gpu = -1) {
    events_.push_back(SimEvent{t, addr, val, mode, src_gpu});
  }
  void register_waiter_index(int w) {
    const Wave& W = waves_[w];
    waiter_by_addr_[W.ev_addr].push_back(w);
    const uint32_t wt = std::min(W.ev_wake_t, W.ev_deadline);
    if (wt != INF32) {
      timed_waiters_.push_back(w);
      if (wt < next_waiter_timer_) next_waiter_timer_ = wt;
    }
  }
  void rebuild_timed_waiters() {
    uint32_t min_t = INF32;
    size_t keep = 0;
    for (size_t i = 0; i < timed_waiters_.size(); ++i) {
      const int w = timed_waiters_[i];
      const Wave& W = waves_[w];
      if (!W.ev_wait || W.done) continue;
      const uint32_t wt = std::min(W.ev_wake_t, W.ev_deadline);
      if (wt == INF32) continue;
      if (wt < min_t) min_t = wt;
      timed_waiters_[keep++] = w;
    }
    timed_waiters_.resize(keep);
    next_waiter_timer_ = min_t;
  }
  // P0-1: compact waiter bookkeeping. Waves register inside parallel windows into their XCD-local
  // `new_waiters`; this drains them into `waiters_` and `waiter_by_addr_` from the single-threaded
  // section. Semantics are identical to scanning all waves, with O(changed + due) wake cost.
  void refresh_waiters() {
    bool appended = false;
    for (auto& X : ctx_) {
      if (X.new_waiters.empty()) continue;
      for (int w : X.new_waiters) {
        Wave& W = waves_[w];
        if (!W.ev_wait || W.done) { W.ev_wait = false; W.ev_queued = false; continue; }
        waiters_.push_back(w);
        register_waiter_index(w);
        appended = true;
      }
      X.new_waiters.clear();
    }
    if (appended) {
      // Keep the historical ascending-wave iteration order.
      std::sort(waiters_.begin(), waiters_.end());
      waiters_.erase(std::unique(waiters_.begin(), waiters_.end()), waiters_.end());
    }
    if (waiters_.empty()) return;
    size_t keep = 0;
    bool dropped = false;
    for (size_t i = 0; i < waiters_.size(); ++i) {
      const int w = waiters_[i];
      Wave& W = waves_[w];
      if (W.done) { W.ev_wait = false; W.ev_queued = false; dropped = true; continue; }  // kernel relaunch / CTA reset
      if (!W.ev_wait) { W.ev_queued = false; dropped = true; continue; }                // already woken elsewhere
      waiters_[keep++] = w;
    }
    waiters_.resize(keep);
    if (dropped) rebuild_timed_waiters();
  }
  int count_event_waiters() const { return (int)waiters_.size(); }
  bool has_pending_events() const { return !events_.empty() || !waiters_.empty(); }
  uint32_t next_event_horizon(uint32_t now) const {
    uint32_t h = INF32;
    for (const auto& e : events_) if (e.t > now && e.t < h) h = e.t;
    for (int w : timed_waiters_) {
      const Wave& W = waves_[w];
      if (!W.ev_wait || W.done) continue;
      if (W.ev_wake_t > now && W.ev_wake_t < h) h = W.ev_wake_t;
      if (W.ev_deadline > now && W.ev_deadline < h) h = W.ev_deadline;
    }
    return h;
  }
  uint32_t exact_event_step(uint32_t cycle, uint32_t step, uint32_t next_launch_h = INF32) const {
    const uint32_t nh = std::min(next_event_horizon(cycle), next_launch_h);
    if (nh != INF32 && nh > cycle && (nh - cycle) < step) {
      return std::max<uint32_t>(1u, nh - cycle);
    }
    if (inflight_cnt_ == 0 && nh != INF32 && nh > cycle) {
      return step;
    }
    return std::min<uint32_t>(step, 64u);
  }
  // Fire due events and resume blocked waves via signal-changed + ev_addr index fast-path.
  void process_events(uint32_t now) {
    if (!events_.empty()) {
      auto ev_cmp = [](const SimEvent& a, const SimEvent& b) {
        return a.t != b.t ? a.t < b.t : a.addr < b.addr;
      };
      if (events_.size() > 1 && !std::is_sorted(events_.begin(), events_.end(), ev_cmp)) {
        std::sort(events_.begin(), events_.end(), ev_cmp);
      }
      size_t i = 0;
      for (; i < events_.size() && events_[i].t <= now; ++i) {
        signal_write(events_[i].addr, events_[i].mode, events_[i].val, events_[i].src_gpu, events_[i].t);
        ++ev_stats_.signal_writes;
      }
      if (i > 0) events_.erase(events_.begin(), events_.begin() + (long)i);
    }
    if (waiters_.empty()) {
      dirty_sig_addrs_.clear();
      return;
    }
    const bool timer_due = (next_waiter_timer_ != INF32 && now >= next_waiter_timer_);
    if (dirty_sig_addrs_.empty() && !timer_due) return;

    woken_buf_.clear();
    if (!dirty_sig_addrs_.empty()) {
      for (uint64_t addr : dirty_sig_addrs_) {
        auto it = waiter_by_addr_.find(addr);
        if (it == waiter_by_addr_.end()) continue;
        auto& vec = it->second;
        size_t keep_a = 0;
        for (size_t j = 0; j < vec.size(); ++j) {
          const int w = vec[j];
          if (!waves_[w].ev_wait || waves_[w].done) continue;
          vec[keep_a++] = w;
          woken_buf_.push_back(w);
        }
        if (keep_a == 0) waiter_by_addr_.erase(it);
        else vec.resize(keep_a);
      }
      dirty_sig_addrs_.clear();
    }
    if (timer_due) {
      for (int w : timed_waiters_) {
        const Wave& W = waves_[w];
        if (!W.ev_wait || W.done) continue;
        if ((W.ev_poll > 0 && now >= W.ev_wake_t) || (W.ev_deadline != INF32 && now >= W.ev_deadline)) {
          woken_buf_.push_back(w);
        }
      }
    }
    if (woken_buf_.empty()) {
      if (timer_due) rebuild_timed_waiters();
      return;
    }
    // Preserve strict ascending wave ID order for bit-exact wake flows & phase spans.
    if (woken_buf_.size() > 1) {
      std::sort(woken_buf_.begin(), woken_buf_.end());
      woken_buf_.erase(std::unique(woken_buf_.begin(), woken_buf_.end()), woken_buf_.end());
    }
    bool any_woken = false;
    for (int w : woken_buf_) {
      Wave& W = waves_[w];
      if (!W.ev_wait || W.done) { if (W.ev_wait && W.done) W.ev_wait = false; W.ev_queued = false; any_woken = true; continue; }
      const bool unknown = signal_unknown_.count(W.ev_addr) > 0;
      const bool sat = unknown || signal_cond(signal_peek(W.ev_addr), W.ev_val, W.ev_op);
      const bool timeout = !sat && W.ev_deadline != INF32 && now >= W.ev_deadline;
      const bool poll_due = !sat && W.ev_poll > 0 && now >= W.ev_wake_t;
      if (!sat && !timeout && !poll_due) continue;  // keep waiting
      const uint32_t next = (sat || timeout) ? (W.ev_pc + 1u) : W.ev_tgt;
      const uint32_t waited = (now > W.ev_wait_start_t) ? (now - W.ev_wait_start_t) : 1u;
      const int wx = (w / c_.waves_per_cu) / c_.cu_per_xcd;
      const int dst_gpu = wx / std::max(1, c_.xcd_per_gpu);
      const int k_id = wave_kernel_idx(W, dst_gpu);
      if (wx >= 0 && wx < (int)ctx_.size()) {
        ctx_[wx].S.stall_event += (uint64_t)waited;
        record_gpu_ev_wait_span(dst_gpu, k_id, W.ev_wait_start_t, now);
        if (W.cur_phase >= 0) {
          PhaseSpan& ps = touch_phase(ctx_[wx], dst_gpu, W.cur_phase, now);
          ps.ev_wait_cyc += (uint64_t)waited;
        }
      }
      if (sat) {
        auto wit = signal_last_writer_.find(W.ev_addr);
        if (wit != signal_last_writer_.end() && wit->second.first >= 0) {
          record_wake_flow(wit->second.first, dst_gpu, W.cur_phase, k_id,
                           W.ev_wait_start_t, wit->second.second, now, W.ev_addr);
        }
        ++ev_stats_.ev_wakes;
      }
      else if (timeout) ++ev_stats_.ev_timeouts;
      else ++ev_stats_.ev_polls;
      W.ev_wait = false;
      W.ev_queued = false;
      W.ev_wake_t = 0;
      W.ev_deadline = 0;
      any_woken = true;
      if (c_.cycle_mode) {
        W.ibuf_cnt = 0;
        W.ibuf_head = 0;
        W.fetch_pc = next;
        W.fetch_done = (next >= W.tr->size());
        W.fetch_ready_t = now + (uint32_t)std::max(1, c_.branch_flush_lat);
      } else {
        W.pc = next;
      }
    }
    if (any_woken) {
      size_t keep = 0;
      for (size_t i = 0; i < waiters_.size(); ++i) {
        const int w = waiters_[i];
        if (!waves_[w].ev_wait || waves_[w].done) continue;
        waiters_[keep++] = w;
      }
      waiters_.resize(keep);
      rebuild_timed_waiters();
    } else if (timer_due) {
      rebuild_timed_waiters();
    }
  }
  bool has_pending_lockstep_launches() const {
    if (!lockstep_mode_) return false;
    for (uint8_t f : lockstep_pending_launches_) if (f) return true;
    return false;
  }
  // Deadlock guard: all alive waves blocked on events with nothing scheduled to fire.
  bool force_wake_deadlock(uint32_t now) {
    if (has_pending_lockstep_launches()) return false;
    if (waiters_.empty() || !events_.empty()) return false;
    if (inflight_cnt_ > 0 || (mem_ && mem_->pending() > 0)) return false;
    int alive = 0;
    int blocked = 0;
    int n_ev = 0;
    int n_bar = 0;
    for (int w = 0; w < nw_; ++w) {
      const Wave& W = waves_[w];
      if (W.done) continue;
      ++alive;
      if (W.ev_wait && W.ev_deadline != INF32) return false;  // timeout armed: not a deadlock
      if (W.ev_wait) { ++blocked; ++n_ev; }
      else if (W.at_barrier) { ++blocked; ++n_bar; }
    }
    if (alive == 0 || blocked != alive) return false;
    std::fprintf(stderr, "DEADLOCK_GUARD: cycle=%u alive=%d ev_wait=%d at_barrier=%d (samples:", now, alive, n_ev, n_bar);
    int shown = 0;
    for (int w : waiters_) {
      const Wave& W = waves_[w];
      if (!W.ev_wait || W.done) continue;
      if (shown < 4) {
        const int wx = (w / c_.waves_per_cu) / c_.cu_per_xcd;
        const int dst_gpu = wx / std::max(1, c_.xcd_per_gpu);
        const int k_id = (W.wg_idx >= 0 && W.wg_idx < (int)wgs_.size() && wgs_[W.wg_idx].kernel_idx >= 0)
                             ? wgs_[W.wg_idx].kernel_idx
                             : ((lockstep_mode_ && dst_gpu < (int)gpu_cur_k_.size()) ? gpu_cur_k_[dst_gpu] : -1);
        std::fprintf(stderr, " [gpu=%d k=%d w=%d pc=%u addr=0x%llx cur=%llu need=%llu op=%u]",
                     dst_gpu, k_id, w, W.ev_pc, (unsigned long long)W.ev_addr,
                     (unsigned long long)signal_peek(W.ev_addr), (unsigned long long)W.ev_val, (unsigned)W.ev_op);
        ++shown;
      }
    }
    std::fprintf(stderr, ")\n");
    for (int w : waiters_) {
      Wave& W = waves_[w];
      if (!W.ev_wait || W.done) continue;
      const uint32_t next = W.ev_pc + 1u;
      const uint32_t waited = (now > W.ev_wait_start_t) ? (now - W.ev_wait_start_t) : 1u;
      const int wx = (w / c_.waves_per_cu) / c_.cu_per_xcd;
      const int dst_gpu = wx / std::max(1, c_.xcd_per_gpu);
      const int k_id = wave_kernel_idx(W, dst_gpu);
      if (wx >= 0 && wx < (int)ctx_.size()) {
        ctx_[wx].S.stall_event += (uint64_t)waited;
        record_gpu_ev_wait_span(dst_gpu, k_id, W.ev_wait_start_t, now);
        if (W.cur_phase >= 0) {
          PhaseSpan& ps = touch_phase(ctx_[wx], dst_gpu, W.cur_phase, now);
          ps.ev_wait_cyc += (uint64_t)waited;
        }
      }
      W.ev_wait = false;
      W.ev_queued = false;
      W.ev_wake_t = 0;
      W.ev_deadline = 0;
      ++ev_stats_.ev_timeouts;
      ++ev_stats_.deadlock_guard_wakes;
      if (c_.cycle_mode) {
        W.ibuf_cnt = 0;
        W.ibuf_head = 0;
        W.fetch_pc = next;
        W.fetch_done = (next >= W.tr->size());
        W.fetch_ready_t = now + (uint32_t)std::max(1, c_.branch_flush_lat);
      } else {
        W.pc = next;
      }
    }
    waiters_.clear();
    waiter_by_addr_.clear();
    timed_waiters_.clear();
    dirty_sig_addrs_.clear();
    next_waiter_timer_ = INF32;
    return true;
  }

  void exec_fence(XCtx& X, int x, int cu, int w, Wave& W, const Inst& in, uint32_t t, bool /*cycle_mode*/) {
    ++X.S.fence_insts;
    const uint8_t scope = (uint8_t)(in.aux & 0xFFu);
    const uint8_t sem = (uint8_t)((in.aux >> 8) & 0xFFu);
    if (sem & FENCE_ACQ) l1_invalidate_cu(cu);
    if (scope == FENCE_WG) {
      W.nop_until = umax(W.nop_until, t + 4u);
      return;
    }
    if (sem & FENCE_REL) {
      X.fences.push_back(FenceReq{w, x, cu, scope, t});
      W.at_fence = true;
    } else if (scope == FENCE_SYSTEM && !c_.zero_io_limit) {
      const uint32_t pen = (uint32_t)std::max(0, c_.coh_probe_lat);
      W.nop_until = umax(W.nop_until, t + pen);
    }
  }

  void exec_claim(XCtx& X, int x, int cu, int w, Wave& W, uint32_t cur_pc, const Inst& in, uint32_t t, bool cycle_mode) {
    X.cur_io_scale_x16 = W.io_scale_x16;
    const uint8_t kind = (in.op == OP_CLAIM_TICKET) ? 1 : 2;
    const uint8_t xcd_stripe = (uint8_t)((in.aux >> 16) & 1u);
    const uint64_t eff_addr = c_.force_peer_local
        ? (((uint64_t)gpu_of_cu(c_, (uint32_t)cu) << c_.gpu_shift) | (in.addr & ((1ull << c_.gpu_shift) - 1ull)))
        : in.addr;
    const uint64_t key = (kind == 2 && xcd_stripe)
        ? (eff_addr ^ ((uint64_t)(x + 1) << 56))
        : eff_addr;
    int pid = new_pend(X, -1, 0);
    X.pends[pid].claim_kind = kind;
    X.pends[pid].claim_wave = w;
    X.pends[pid].claim_xcd = x;
    X.pends[pid].claim_pc = cur_pc;
    const InstExt& ex = inst_ext(W, in);
    X.pends[pid].claim_lbl0 = ex.claim_lbl0;
    X.pends[pid].claim_lbl1 = ex.claim_lbl1;
    X.pends[pid].claim_lbl2 = ex.claim_lbl2;
    X.pends[pid].claim_limit = ex.claim_limit;
    X.pends[pid].claim_stride = ex.claim_stride;
    X.pends[pid].claim_xcd_stripe = xcd_stripe;
    X.pends[pid].claim_key = key;
    W.claim_wait = true;
    if (cycle_mode) {
      W.ibuf_cnt = 0;
      W.ibuf_head = 0;
      W.fetch_done = true;
    }
    ++X.S.atomic_insts;
    const uint8_t scope = effective_atomic_scope(ex, X);
    const bool if_unit = atomic_if_unit(ex, scope, X);
    push(X, x, cu, eff_addr, t, REQ_ATOMIC, pid, 0u, t, MEM_SC1, 0u, false, false, 0u,
         ex.atomic_op, ex.atomic_dtype, scope, if_unit, 0u, /*defer_signal=*/true,
         (uint8_t)in.domain(), in.has_explicit_mclass() ? in.mclass() : (uint8_t)MC_SYMM_FLAG);
  }

  void drain_fence_reqs(Stats& tot) {
    for (auto& X : ctx_) {
      if (X.fences.empty()) continue;
      for (const FenceReq& f : X.fences) {
        uint32_t flushed = 0;
        uint32_t done_t = f.t;
        if (mem_) done_t = mem_->flush_xcd_l2_dirty(f.xcd, f.t, flushed);
        if (f.scope == FENCE_SYSTEM && !c_.zero_io_limit) {
          done_t += (uint32_t)std::max(0, c_.coh_probe_lat);
        }
        tot.fence_wb_lines += flushed;
        if (done_t > f.t) {
          const uint64_t fcyc = (uint64_t)(done_t - f.t);
          if (f.xcd >= 0 && f.xcd < (int)ctx_.size()) {
            ctx_[f.xcd].S.stall_fence += fcyc;
          }
        }
        if (f.wave >= 0 && f.wave < nw_) {
          Wave& W = waves_[f.wave];
          if (done_t > f.t && W.cur_phase >= 0 && f.xcd >= 0 && f.xcd < (int)ctx_.size()) {
            PhaseSpan& ps = touch_phase(ctx_[f.xcd], (int)gpu_of_cu(c_, (uint32_t)f.cu), W.cur_phase, done_t);
            ps.fence_cyc += (uint64_t)(done_t - f.t);
          }
          W.at_fence = false;
          W.nop_until = umax(W.nop_until, done_t);
        }
      }
      X.fences.clear();
    }
  }

  double sdma_bw_gbs(bool remote) const {
    if (c_.sdma_bw_gbs > 0.0) return c_.sdma_bw_gbs;
    if (remote) {
      const double wire_eff = (double)c_.line_bytes / (double)std::max(c_.line_bytes, c_.xgmi_data_wire_bytes);
      return c_.xgmi_raw_gbs > 0.0 ? c_.xgmi_raw_gbs * wire_eff : 57.8;  // xGMI3 payload rate
    }
    const double eff_burst = (c_.hbm_burst_exact > 0.0) ? c_.hbm_burst_exact : (double)std::max(1, c_.hbm_burst);
    const double hbm = ((double)c_.hbm_channels * (double)c_.line_bytes * c_.freq_ghz) / eff_burst;
    return 0.25 * hbm;  // SDMA share of local HBM bandwidth (calibrate via --sdma-bw)
  }
  struct SdmaTiming { uint32_t end = 0, ctrl = 0, sched = 0, copy = 0, sync = 0; };
  SdmaTiming sdma_submit_staged(int gpu, uint32_t t, uint64_t nbytes, bool remote, int dst_gpu,
                                uint8_t vc_class = 1, bool has_signal = false) {
    // SDMA engine pool per GPU: pick earliest-free engine to model concurrent independent copies.
    std::lock_guard<std::mutex> lk(sdma_mu_);
    const int n_eng = std::max(1, c_.sdma_engines);
    const size_t total_eng = (size_t)std::max(1, c_.sim_gpus()) * (size_t)n_eng;
    if (sdma_.size() != total_eng) sdma_.assign(total_eng, SdmaEngine{});
    const int gi = std::min(std::max(0, gpu), std::max(1, c_.sim_gpus()) - 1);
    const size_t base = (size_t)gi * (size_t)n_eng;
    size_t best = base;
    for (int e = 1; e < n_eng; ++e) {
      if (sdma_[base + (size_t)e].free_at < sdma_[best].free_at) best = base + (size_t)e;
    }
    SdmaEngine& E = sdma_[best];
    SdmaTiming st;
    if (c_.zero_io_limit) {
      ++E.ops;
      E.bytes += nbytes;
      st.end = t;
      return st;
    }
    const uint32_t ctrl = (uint32_t)std::max(0, c_.sdma_ctrl_cyc);
    const uint32_t db = (uint32_t)std::max(0, c_.sdma_doorbell_cyc);
    const uint32_t tlb = (uint32_t)std::max(0, c_.sdma_tlb_cyc);
    const uint32_t sig = has_signal ? (uint32_t)std::max(0, c_.sdma_signal_cyc) : 0u;
    const uint32_t ready = t + ctrl + db;
    const uint32_t q_wait = (E.free_at > ready) ? (E.free_at - ready) : 0u;
    const uint32_t start = ready + q_wait;
    const double bpc = std::max(1e-9, sdma_bw_gbs(remote) / c_.freq_ghz);
    const uint32_t svc = (uint32_t)std::max(1.0, std::ceil((double)nbytes / bpc));
    uint32_t copy_end = start + tlb + svc;
    if (remote && mem_) {
      const uint64_t fd = mem_->fabric_submit((uint64_t)(start + tlb), gpu, dst_gpu, nbytes, (int)vc_class);
      if (fd > (uint64_t)copy_end) copy_end = (uint32_t)std::min<uint64_t>(fd, (uint64_t)INF32 - 1u);
    }
    const uint32_t end = copy_end + sig;
    E.free_at = end;
    ++E.ops;
    E.bytes += nbytes;
    st.end = end;
    st.ctrl = ctrl;
    st.sched = db + q_wait;
    st.copy = (copy_end > start) ? (copy_end - start) : 0u;
    st.sync = sig;
    return st;
  }
  uint32_t sdma_submit(int gpu, uint32_t t, uint64_t nbytes, bool remote, int dst_gpu, uint8_t vc_class = 1) {
    return sdma_submit_staged(gpu, t, nbytes, remote, dst_gpu, vc_class, false).end;
  }
  uint32_t sdma_free_at(int gpu) const {
    std::lock_guard<std::mutex> lk(sdma_mu_);
    if (sdma_.empty()) return 0u;
    const int n_eng = std::max(1, c_.sdma_engines);
    const int gi = std::min(std::max(0, gpu), std::max(1, c_.sim_gpus()) - 1);
    const size_t base = (size_t)gi * (size_t)n_eng;
    uint32_t mx = 0u;
    for (int e = 0; e < n_eng && (base + (size_t)e) < sdma_.size(); ++e) {
      if (sdma_[base + (size_t)e].free_at > mx) mx = sdma_[base + (size_t)e].free_at;
    }
    return mx;
  }

  // Effective atomic scope / Infinity-Fabric atomic-unit eligibility (P2).
  uint8_t effective_atomic_scope(const InstExt& ex, XCtx& X) {
    if (ex.atomic_scope != ASCOPE_SYSTEM) return ASCOPE_DEVICE;
    if (coarse_granularity_ || c_.granularity_coarse) {
      ++X.S.atomic_downgraded;  // coarse-grained memory: system scope downgrades to device scope
      return ASCOPE_DEVICE;
    }
    return ASCOPE_SYSTEM;
  }
  bool atomic_if_unit(const InstExt& ex, uint8_t scope, XCtx& X) {
    if (scope != ASCOPE_SYSTEM) return false;
    if (!atomic_if_supported(ex.atomic_op, ex.atomic_dtype)) {
      ++X.S.atomic_unsupported;
      if (!atomic_if_warned_flag().exchange(true)) {
        std::fprintf(stderr, "WARN: atomic op=%d dtype=%d is not supported by Infinity Fabric on MI300/MI350 "
                             "(int/bitwise, FP32 add, packed FP16/BF16 add, FP64 add/min/max); modelled as plain RMW\n",
                     (int)ex.atomic_op, (int)ex.atomic_dtype);
      }
      return false;
    }
    ++X.S.atomic_if_reqs;
    return true;
  }

  void note_mem_write(XCtx& X, uint64_t addr, const Wave& W, const Inst& in) {
    SigWrite s;
    s.addr = addr;
    s.t = 0;
    if (in.op == OP_ATOMIC) {
      const InstExt& ex = inst_ext(W, in);
      s.mode = 1;  // ADD counter delta
      s.val = ex.sdma_signal_val ? ex.sdma_signal_val : 1ull;
    } else {
      s.unknown = 1;  // store payload unknown in a trace-driven model
    }
    X.sig.push_back(s);
    ++X.S.signal_writes;
  }

  // Commit per-XCD buffered SDMA submissions/quiets in strict ascending (t, xcd, cu, wave, seq) order
  // after each parallel window barrier so multi-XCD same-GPU execution is bit-exact across thread counts.
  void drain_sdma_evs() {
    sdma_drain_buf_.clear();
    for (auto& X : ctx_) {
      if (X.sdma_evs.empty()) continue;
      sdma_drain_buf_.insert(sdma_drain_buf_.end(), X.sdma_evs.begin(), X.sdma_evs.end());
      X.sdma_evs.clear();
    }
    if (sdma_drain_buf_.empty()) return;
    if (sdma_drain_buf_.size() > 1) {
      std::sort(sdma_drain_buf_.begin(), sdma_drain_buf_.end(), [](const SdmaEvent& a, const SdmaEvent& b) {
        if (a.t != b.t) return a.t < b.t;
        if (a.xcd != b.xcd) return a.xcd < b.xcd;
        if (a.cu != b.cu) return a.cu < b.cu;
        if (a.wave != b.wave) return a.wave < b.wave;
        return a.seq < b.seq;
      });
    }
    for (const SdmaEvent& e : sdma_drain_buf_) {
      XCtx& X = ctx_[e.xcd];
      if (e.kind == SDMA_EV_PUT) {
        const SdmaTiming st = sdma_submit_staged((int)e.gpu, e.t, e.nbytes, e.dst1 != e.gpu,
                                                 (int)e.dst1, e.vc_class, e.has_sig != 0);
        X.S.sdma_ctrl_cycles += st.ctrl;
        X.S.sdma_sched_cycles += st.sched;
        X.S.sdma_copy_cycles += st.copy;
        X.S.sdma_sync_cycles += st.sync;
        if (e.sig_addr) X.sig.push_back(SigWrite{e.sig_addr, e.sig_val, st.end, 0, 0, e.gpu});
        X.sig.push_back(SigWrite{e.addr, e.sig_val ? e.sig_val : 1ull, st.end, 0, 0, e.gpu});
      } else if (e.kind == SDMA_EV_BCST) {
        const SdmaTiming st1 = sdma_submit_staged((int)e.gpu, e.t, e.nbytes, e.dst1 != e.gpu,
                                                  (int)e.dst1, e.vc_class, e.has_sig != 0);
        const SdmaTiming st2 = sdma_submit_staged((int)e.gpu, e.t, e.nbytes / 2 + (e.nbytes & 1), e.dst2 != e.gpu,
                                                  (int)e.dst2, e.vc_class, false);
        const uint32_t end_t = umax(st1.end, st2.end);
        X.S.sdma_ctrl_cycles += st1.ctrl;
        X.S.sdma_sched_cycles += st1.sched;
        X.S.sdma_copy_cycles += (uint64_t)umax(st1.copy, st2.copy);
        X.S.sdma_sync_cycles += st1.sync;
        if (e.sig_addr) X.sig.push_back(SigWrite{e.sig_addr, e.sig_val, end_t, 0, 0, e.gpu});
      } else if (e.kind == SDMA_EV_ATOMIC) {
        const SdmaTiming st = sdma_submit_staged((int)e.gpu, e.t, 64ull, e.dst1 != e.gpu,
                                                 (int)e.dst1, e.vc_class, true);
        X.S.sdma_ctrl_cycles += st.ctrl;
        X.S.sdma_sched_cycles += st.sched;
        X.S.sdma_copy_cycles += st.copy;
        X.S.sdma_sync_cycles += st.sync;
        X.sig.push_back(SigWrite{e.addr, e.sig_val ? e.sig_val : 1ull, st.end, 1, 0, e.gpu});
      } else if (e.kind == SDMA_EV_QUIET) {
        const uint32_t free_at = sdma_free_at((int)e.gpu);
        Wave& W = waves_[e.wave];
        W.at_fence = false;
        if (e.t < free_at) {
          W.nop_until = umax(W.nop_until, free_at);
          X.S.sdma_stall_cycles += (uint64_t)(free_at - e.t);
        }
      }
    }
  }

  // Apply deferred signal writes collected inside parallel per-XCD windows (single-threaded here).
  void drain_sig_writes() {
    for (auto& X : ctx_) {
      if (X.sig.empty()) continue;
      for (const SigWrite& s : X.sig) {
        if (s.unknown) {
          signal_unknown_[s.addr] = 1;
          dirty_sig_addrs_.push_back(s.addr);
          ++ev_stats_.signal_writes;
        } else {
          events_.push_back(SimEvent{s.t, s.addr, s.val, s.mode, s.src_gpu});
        }
      }
      X.sig.clear();
    }
  }

  static PhaseSpan& touch_phase(XCtx& X, int gpu, int pid, uint32_t t) {
    PhaseSpan& ps = X.phases[pid];
    ps.gpu = gpu;
    ps.phase_id = pid;
    if (t < ps.start_cycle) ps.start_cycle = t;
    if (t > ps.end_cycle) ps.end_cycle = t;
    return ps;
  }

  void switch_wave_phase(XCtx& X, int cu, Wave& W, int16_t new_phase, uint32_t t) {
    if (new_phase == W.cur_phase) return;
    const int gpu = (int)gpu_of_cu(c_, (uint32_t)cu);
    if (W.cur_phase >= 0) touch_phase(X, gpu, W.cur_phase, t);
    W.cur_phase = new_phase;
    if (new_phase >= 0) touch_phase(X, gpu, new_phase, t);
  }

  void record_wake_flow(int src_gpu, int dst_gpu, int phase_id, int kernel_idx,
                        uint32_t wait_start, uint32_t sig_t, uint32_t wake_t, uint64_t addr) {
    const uint64_t key = (((uint64_t)(uint32_t)(src_gpu + 1) & 0xFFull) << 48) |
                         (((uint64_t)(uint32_t)(dst_gpu + 1) & 0xFFull) << 40) |
                         (((uint64_t)(uint32_t)(phase_id + 1) & 0xFFFFull) << 24) |
                         ((uint64_t)(uint32_t)(kernel_idx + 1) & 0xFFFFFFull);
    auto it = wake_dedup_.find(key);
    if (it != wake_dedup_.end()) {
      WakeFlow& wf = wake_flows_[it->second];
      if (wait_start < wf.wait_start_cycle) wf.wait_start_cycle = wait_start;
      if (sig_t > wf.signal_cycle) wf.signal_cycle = sig_t;
      if (wake_t > wf.wake_cycle) wf.wake_cycle = wake_t;
      return;
    }
    if (wake_flows_.size() >= 2048) return;
    wake_dedup_[key] = wake_flows_.size();
    wake_flows_.push_back(WakeFlow{src_gpu, dst_gpu, phase_id, kernel_idx, wait_start, sig_t, wake_t, addr});
  }

  std::vector<PhaseSpan> merge_phases() const {
    std::unordered_map<uint64_t, PhaseSpan> merged;
    for (int x = 0; x < (int)ctx_.size(); ++x) {
      for (const auto& kv : ctx_[x].phases) {
        const PhaseSpan& p = kv.second;
        if (p.start_cycle == INF32) continue;
        const uint64_t key = ((uint64_t)(uint32_t)p.gpu << 32) | (uint32_t)p.phase_id;
        auto it = merged.find(key);
        if (it == merged.end()) {
          merged[key] = p;
        } else {
          PhaseSpan& dst = it->second;
          if (p.start_cycle < dst.start_cycle) dst.start_cycle = p.start_cycle;
          if (p.end_cycle > dst.end_cycle) dst.end_cycle = p.end_cycle;
          dst.insts += p.insts;
          dst.mfma_cyc += p.mfma_cyc;
          dst.ev_wait_cyc += p.ev_wait_cyc;
          dst.fence_cyc += p.fence_cyc;
          dst.vmcnt_cyc += p.vmcnt_cyc;
        }
      }
    }
    std::vector<PhaseSpan> out;
    out.reserve(merged.size());
    for (const auto& kv : merged) out.push_back(kv.second);
    std::sort(out.begin(), out.end(), [](const PhaseSpan& a, const PhaseSpan& b) {
      if (a.gpu != b.gpu) return a.gpu < b.gpu;
      if (a.start_cycle != b.start_cycle) return a.start_cycle < b.start_cycle;
      return a.phase_id < b.phase_id;
    });
    return out;
  }

  void reset_event_state() {
    signal_val_.clear();
    signal_unknown_.clear();
    signal_last_writer_.clear();
    claim_counters_.clear();
    events_.clear();
    waiters_.clear();
    waiter_by_addr_.clear();
    timed_waiters_.clear();
    dirty_sig_addrs_.clear();
    next_waiter_timer_ = INF32;
    sdma_drain_buf_.clear();
    for (auto& X : ctx_) {
      X.new_waiters.clear();
      X.sdma_evs.clear();
    }
    wake_flows_.clear();
    wake_dedup_.clear();
    sdma_.assign((size_t)std::max(1, c_.sim_gpus()) * (size_t)std::max(1, c_.sdma_engines), SdmaEngine{});
    const int ng = std::max(1, c_.sim_gpus());
    gpu_l2_hit_.assign((size_t)ng, 0ull);
    gpu_ic_hit_.assign((size_t)ng, 0ull);
    gpu_hbm_.assign((size_t)ng, 0ull);
    gpu_remote_.assign((size_t)ng, 0ull);
    coarse_granularity_ = false;
    ev_stats_ = Stats{};
  }

  Config c_;
  IMemBackend* mem_;
  SharedCycleClock* clock_ = nullptr;
  SchedPolicy pol_;
  bool grid_mode_ = false;
  bool lockstep_mode_ = false;
  bool multi_stream_mode_ = false;
  int nw_ = 0;
  int wg_size_ = 8;
  int wgs_per_cu_ = 1;
  int wgs_stride_ = 1;
  uint64_t inflight_cnt_ = 0;
  std::vector<const std::vector<Workgroup>*> lockstep_grids_;
  std::vector<uint32_t> grid_local_cta_ids_;
  std::vector<std::vector<uint32_t>> lockstep_local_cta_ids_;
  uint32_t spmd_cta_seed(int k_idx, int cta_id) const {
    if (cta_id < 0) return 0u;
    if (lockstep_mode_ && k_idx >= 0 && (size_t)k_idx < lockstep_local_cta_ids_.size()) {
      const auto& v = lockstep_local_cta_ids_[(size_t)k_idx];
      if ((size_t)cta_id < v.size()) return v[(size_t)cta_id];
    } else if (!lockstep_mode_ && (size_t)cta_id < grid_local_cta_ids_.size()) {
      return grid_local_cta_ids_[(size_t)cta_id];
    }
    return (uint32_t)cta_id;
  }
  int wave_kernel_idx(const Wave& W, int dst_gpu) const {
    if (!lockstep_mode_) return -1;
    if (W.wg_idx >= 0 && W.wg_idx < (int)wgs_.size() && wgs_[W.wg_idx].kernel_idx >= 0) {
      return wgs_[W.wg_idx].kernel_idx;
    }
    return (dst_gpu >= 0 && dst_gpu < (int)gpu_cur_k_.size()) ? gpu_cur_k_[dst_gpu] : -1;
  }
  std::vector<std::vector<EvWaitSpan>> gpu_ev_wait_spans_;
  void record_gpu_ev_wait_span(int dst_gpu, int k, uint32_t s, uint32_t e) {
    if (!lockstep_mode_ || dst_gpu < 0 || dst_gpu >= (int)gpu_ev_wait_spans_.size() || e <= s) return;
    gpu_ev_wait_spans_[(size_t)dst_gpu].push_back(EvWaitSpan{k, s, e});
  }
  uint64_t sum_gpu_ev_wait_wall(int g, int k, uint32_t k_start, uint32_t k_end,
                                uint32_t* out_first_s = nullptr, uint32_t* out_last_e = nullptr) {
    if (out_first_s) *out_first_s = 0u;
    if (out_last_e) *out_last_e = 0u;
    if (g < 0 || g >= (int)gpu_ev_wait_spans_.size() || k_end <= k_start) return 0ull;
    // Always drain consumed per-XCD lifetime and barrier spans for kernel `k` on GPU `g` so
    // memory stays bounded across long multi-layer runs.
    std::vector<std::pair<uint32_t, uint32_t>> life_ivs;
    std::vector<std::pair<uint32_t, uint32_t>> bar_ivs;
    const int x0 = g * c_.xcd_per_gpu;
    const int x1 = std::min((int)ctx_.size(), x0 + c_.xcd_per_gpu);
    for (int x = x0; x < x1; ++x) {
      auto drain_vec = [&](std::vector<EvWaitSpan>& vec, std::vector<std::pair<uint32_t, uint32_t>>& dst) {
        size_t keep = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
          if (vec[i].k == k || vec[i].k < 0) {
            const uint32_t a = std::max(k_start, vec[i].s);
            const uint32_t b = std::min(k_end, vec[i].e);
            if (b > a) dst.emplace_back(a, b);
          } else {
            vec[keep++] = vec[i];
          }
        }
        vec.resize(keep);
      };
      drain_vec(ctx_[x].wave_life_spans, life_ivs);
      drain_vec(ctx_[x].bar_wait_spans, bar_ivs);
    }
    auto& raw = gpu_ev_wait_spans_[(size_t)g];
    if (raw.empty()) return 0ull;
    std::vector<std::pair<uint32_t, uint32_t>> ev_ivs;
    ev_ivs.reserve(raw.size());
    size_t keep = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
      if (raw[i].k == k || raw[i].k < 0) {
        const uint32_t a = std::max(k_start, raw[i].s);
        const uint32_t b = std::min(k_end, raw[i].e);
        if (b > a) ev_ivs.emplace_back(a, b);
      } else {
        raw[keep++] = raw[i];
      }
    }
    raw.resize(keep);
    if (ev_ivs.empty()) return 0ull;
    // Measure GPU-level wall-clock sync stall across intervals where the GPU is genuinely stalled
    // on cross-GPU BR_EVENT synchronization: `ev_cnt > 0` AND super-majority of active waves
    // (`(ev_cnt + bar_cnt) >= 75% of alive`) are simultaneously blocked.
    // Properties:
    //   - Exactly 0 when no wave waits on BR_EVENT (compute kernels, last-arriving GPU).
    //   - Exactly 0 when only a minority of waves wait while other CTAs/waves actively execute
    //     overlapped compute/comm work (prevents false sync stalls on symmetric SPMD kernels).
    //   - Captures genuine 75%-100% GPU-stalled arrival-skew waits (instead of collapsing to 0
    //     if 1-2 straggler waves out of 64 finish slightly late).
    //   - Strictly bounded by (k_end - k_start).
    if (!life_ivs.empty()) {
      struct SweepEv {
        uint32_t t;
        int8_t d_alive;
        int8_t d_ev;
        int8_t d_bar;
      };
      std::vector<SweepEv> evs;
      evs.reserve((life_ivs.size() + ev_ivs.size() + bar_ivs.size()) * 2u);
      for (const auto& iv : life_ivs) {
        evs.push_back(SweepEv{iv.first, 1, 0, 0});
        evs.push_back(SweepEv{iv.second, -1, 0, 0});
      }
      for (const auto& iv : ev_ivs) {
        evs.push_back(SweepEv{iv.first, 0, 1, 0});
        evs.push_back(SweepEv{iv.second, 0, -1, 0});
      }
      for (const auto& iv : bar_ivs) {
        evs.push_back(SweepEv{iv.first, 0, 0, 1});
        evs.push_back(SweepEv{iv.second, 0, 0, -1});
      }
      std::sort(evs.begin(), evs.end(), [](const SweepEv& a, const SweepEv& b) { return a.t < b.t; });
      int alive = 0, ev_cnt = 0, bar_cnt = 0;
      uint32_t prev_t = evs[0].t;
      double total_weighted = 0.0;
      bool has_stall = false;
      uint32_t first_s = 0u, last_e = 0u;
      size_t idx = 0;
      while (idx < evs.size()) {
        const uint32_t cur_t = evs[idx].t;
        if (cur_t > prev_t && alive > 0 && ev_cnt > 0) {
          const int blocked = std::min(alive, ev_cnt + bar_cnt);
          if (blocked * 4 >= alive * 3) {
            const double dt = (double)(cur_t - prev_t);
            total_weighted += dt * ((double)blocked / (double)alive);
            if (!has_stall) {
              first_s = prev_t;
              has_stall = true;
            }
            last_e = cur_t;
          }
        }
        while (idx < evs.size() && evs[idx].t == cur_t) {
          alive += (int)evs[idx].d_alive;
          ev_cnt += (int)evs[idx].d_ev;
          bar_cnt += (int)evs[idx].d_bar;
          ++idx;
        }
        prev_t = cur_t;
      }
      const uint64_t total = (uint64_t)std::llround(total_weighted);
      if (total > 0ull && has_stall) {
        if (out_first_s) *out_first_s = first_s;
        if (out_last_e) *out_last_e = last_e;
      }
      return std::min<uint64_t>(total, (uint64_t)(k_end - k_start));
    }
    // Defensive fallback if no wave lifetime spans were captured: interval union of ev_ivs.
    std::sort(ev_ivs.begin(), ev_ivs.end());
    uint64_t total = 0;
    uint32_t cur_s = ev_ivs[0].first, cur_e = ev_ivs[0].second;
    const uint32_t first_s = cur_s;
    uint32_t last_e = cur_e;
    for (size_t i = 1; i < ev_ivs.size(); ++i) {
      if (ev_ivs[i].first <= cur_e) {
        if (ev_ivs[i].second > cur_e) cur_e = ev_ivs[i].second;
      } else {
        total += (uint64_t)(cur_e - cur_s);
        cur_s = ev_ivs[i].first;
        cur_e = ev_ivs[i].second;
      }
      if (cur_e > last_e) last_e = cur_e;
    }
    total += (uint64_t)(cur_e - cur_s);
    if (out_first_s) *out_first_s = first_s;
    if (out_last_e) *out_last_e = last_e;
    return std::min<uint64_t>(total, (uint64_t)(k_end - k_start));
  }
  std::vector<int> gpu_cur_k_, gpu_wg_size_, gpu_wgs_per_cu_, k_wgs_per_cu_ms_;
  std::vector<uint8_t> lockstep_pending_launches_;
  std::vector<uint64_t> gpu_inflight_, gpu_l2_hit_, gpu_ic_hit_, gpu_hbm_, gpu_remote_;
  std::vector<Wave> waves_;
  std::vector<WgState> wgs_;
  std::vector<Workgroup> grid_storage_;
  std::vector<std::vector<int>> xcd_queues_;
  std::vector<L1Line> l1_, sqc_, sl1_;
  std::vector<CacheLine> utcl1_;
  std::vector<uint32_t> mma_free_, sfu_free_, valu_port_free_, smem_free_, vmem_free_, vgpr_wb_free_, finish_;
  std::vector<int> mshr_busy_, cu_alive_;
  std::vector<uint32_t> cu_occ_used_;
  std::vector<std::vector<uint32_t>> mshr_rel_, vmem_q_rel_;
  std::vector<int> last_;
  std::vector<CuPipeState> cu_pipe_;
  std::vector<XCtx> ctx_;
  // P2 / P3-A state
  std::unordered_map<uint64_t, uint64_t> signal_val_;
  std::unordered_map<uint64_t, uint8_t> signal_unknown_;
  std::unordered_map<uint64_t, std::pair<int16_t, uint32_t>> signal_last_writer_;
  std::unordered_map<uint64_t, uint64_t> claim_counters_;
  std::vector<TilePlan> routing_plan_;
  std::vector<SimEvent> events_;
  // P0-1: compact list of waves currently blocked on an event wait (single-threaded view).
  std::vector<int> waiters_;
  // Signal-changed / ev_addr wakeup index fast-path (avoids scanning non-matching waiters).
  std::unordered_map<uint64_t, std::vector<int>> waiter_by_addr_;
  std::vector<int> timed_waiters_;
  std::vector<uint64_t> dirty_sig_addrs_;
  std::vector<int> woken_buf_;
  uint32_t next_waiter_timer_ = INF32;
  std::vector<SdmaEvent> sdma_drain_buf_;
  // P1-2: scratch buffers for counting sort of MemReq by gseq (cycle bucket + low-bit sort).
  std::vector<size_t> sort_scratch_;
  std::vector<MemReq> sort_tmp_;

  // P1-2: exact ascending-gseq order without full O(n log n) sort. Requests inside one window have
  // cycle = gseq >> 32 in a narrow range; bucket by cycle, then sort each small bucket by the low
  // 32 bits. Resulting permutation is identical to std::sort by gseq (keys are unique).
  void sort_reqs_by_gseq(std::vector<MemReq>& nr) {
    const size_t n = nr.size();
    if (n < 2) return;
    uint32_t tmin = INF32, tmax = 0;
    for (const auto& r : nr) {
      const uint32_t t = (uint32_t)(r.gseq >> 32);
      if (t < tmin) tmin = t;
      if (t > tmax) tmax = t;
    }
    const uint64_t span = (uint64_t)tmax - tmin + 1ull;
    if (span > 65536ull || n > (1ull << 22)) {
      std::sort(nr.begin(), nr.end(), [](const MemReq& a, const MemReq& b) { return a.gseq < b.gseq; });
      return;
    }
    sort_scratch_.assign((size_t)span + 1, 0);
    for (const auto& r : nr) ++sort_scratch_[(size_t)((uint32_t)(r.gseq >> 32) - tmin) + 1];
    for (size_t i = 1; i < sort_scratch_.size(); ++i) sort_scratch_[i] += sort_scratch_[i - 1];
    sort_tmp_.resize(n);
    for (const auto& r : nr) {
      const size_t b = (size_t)((uint32_t)(r.gseq >> 32) - tmin);
      sort_tmp_[sort_scratch_[b]++] = r;
    }
    size_t s = 0;
    while (s < n) {
      const uint32_t b = (uint32_t)(sort_tmp_[s].gseq >> 32);
      size_t e = s + 1;
      while (e < n && (uint32_t)(sort_tmp_[e].gseq >> 32) == b) ++e;
      if (e - s > 1) {
        std::sort(sort_tmp_.begin() + (long)s, sort_tmp_.begin() + (long)e,
                  [](const MemReq& a, const MemReq& b) { return a.gseq < b.gseq; });
      }
      s = e;
    }
    nr.swap(sort_tmp_);
  }
  std::vector<WakeFlow> wake_flows_;
  std::unordered_map<uint64_t, size_t> wake_dedup_;
  TimelineSnapshot timeline_snap_;
  std::vector<SdmaEngine> sdma_;
  mutable std::mutex sdma_mu_;  // guards sdma_ (per-GPU engines shared across XCD windows)
  bool coarse_granularity_ = false;
  Stats ev_stats_;
  // Layer 2 runtime state (strictly inactive unless --steady-early-stop / --fast-window is enabled)
  uint32_t m1_dom_loop_pc_ = INF32;
  uint32_t m1_dom_loop_trip_ = 0;
  bool m4_atomic_seen_ = false;

  std::string detect_comm_sync_reason_internal(bool is_multi_stream) const {
    if (c_.sim_gpus() > 1) return "multi_gpu";
    if (is_multi_stream) return "multi_stream";
    if (grid_mode_) return detect_comm_sync_reason(nullptr, &grid_storage_, c_, is_multi_stream);
    for (int i = 0; i < nw_; ++i) {
      if (!waves_[i].tr) continue;
      for (const auto& in : *waves_[i].tr) {
        std::string r = detect_inst_comm_sync(in, c_, true);
        if (!r.empty()) return r;
      }
    }
    return {};
  }

  bool detect_static_atomic_or_event_internal() const {
    if (grid_mode_) {
      for (const auto& wg : grid_storage_) {
        const size_t nw_g = wg.num_waves();
        for (size_t wi = 0; wi < nw_g; ++wi) {
          if (detect_static_atomic_or_event_insts(wg.wave_insts(wi))) return true;
        }
      }
      return false;
    }
    for (int i = 0; i < nw_; ++i) {
      if (waves_[i].tr && detect_static_atomic_or_event_insts(*waves_[i].tr)) return true;
    }
    return false;
  }

  bool m4_has_atomics() const {
    if (m4_atomic_seen_) return true;
    for (const auto& x : ctx_) {
      if (x.S.atomic_insts > 0 || x.S.sdma_atomic_ops > 0 ||
          x.S.tickets_claimed > 0 || x.S.tiles_claimed > 0) return true;
    }
    return false;
  }

  bool detect_dominant_loop(uint32_t& out_pc, uint32_t& out_trip) const {
    out_pc = INF32;
    out_trip = 0;
    bool first_wave = true;
    for (int i = 0; i < nw_; ++i) {
      if (waves_[i].done || !waves_[i].tr) continue;
      const auto& tr = *waves_[i].tr;
      uint32_t w_pc = INF32, w_trip = 0;
      uint32_t w_tgt = INF32;
      int loop_cnt = 0;
      for (uint32_t pc = 0; pc < (uint32_t)tr.size(); ++pc) {
        const Inst& in = tr[pc];
        if (in.op == OP_CBRANCH && branch_mode(in.aux) == BR_LOOP && in.nlines > 1) {
          ++loop_cnt;
          const uint32_t tgt = branch_target(in.aux);
          if (tgt <= pc && (in.nlines > w_trip || (in.nlines == w_trip && tgt < w_tgt))) {
            w_pc = pc;
            w_trip = (uint32_t)in.nlines;
            w_tgt = tgt;
          }
        }
      }
      if (loop_cnt == 0 || w_pc == INF32) return false;
      if (first_wave) {
        out_pc = w_pc;
        out_trip = w_trip;
        first_wave = false;
      } else if (w_pc != out_pc || w_trip != out_trip) {
        return false;
      }
    }
    return !first_wave && out_pc != INF32;
  }
};

}  // namespace hsim
